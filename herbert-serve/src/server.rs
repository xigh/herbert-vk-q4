//! llama-server's HTTP API, one slot, in front of whichever engine [`Loader`] gives: `POST /v1/chat/completions` (streamed as
//! SSE or not, tools, `chat_template_kwargs.enable_thinking`, `timings_per_token`, `stream_options.include_usage`),
//! `GET /props`, `GET /v1/models`, `GET /health`, `POST /apply-template`, `POST /tokenize`, `POST /models/load`,
//! `POST /models/unload`. herbert-vk-llama-serve's server, the engine left to the binary.
//!
//! The port opens first; the model loads after (MODEL_DIR), or on `POST /models/load {"model": DIR}`, and leaves on
//! `POST /models/unload` (the device's memory given back, the server still up). While it loads, `/health` answers 503
//! (`"status": "loading"`) and `/props` gives `model_state` and `loading` (stage, progress from 0 to 1, seconds), from
//! `herbert_chat::progress`, which the engine's load moves.
//!
//! Several models in one process, on one port (`--model M`, twice or more, for an engine whose [`Loader::several`] says
//! it can): they load one after the other, in the order given, each on a thread of its own. A request goes to the model
//! that serves its route (a chat model, an embedding model, a reranker: [`Roles`], told at the load), the one its
//! `model` names when several serve it, else the first loaded; `/v1/models` lists them all, `/health` answers `ok` once
//! every one is loaded, `/models/load` adds one and `/models/unload {"model": NAME}` removes one. With one model
//! (`MODEL_DIR`, or `--model` once) nothing changes: the routes, the answers, `/models/load` replacing the model.
//!
//! `--api-key-file F`: to face a network, every route but `/health` asks `Authorization: Bearer KEY` (llama-server's 401
//! otherwise), and `/models/load` and `/models/unload` are closed (403): a key holder may use the model, not swap it.

use crate::backend::Backend;
use crate::prefix::{fnv64, PrefixCache};
use crate::repetition::RepetitionGuard;
use crate::worker::{error_body, Job, Out, Worker, WorkerOptions};
use axum::extract::{Request, State};
use axum::http::{header, StatusCode};
use axum::response::sse::{Event, Sse};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use herbert_chat::{progress, Dialect, Family, Template};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tokenizers::Tokenizer;
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;

/// The options every engine's server takes.
pub struct ServeOptions {
    /// `--host H`: the address listened on (default 127.0.0.1, this machine only; `--host 0.0.0.0` for every interface).
    pub host: String,
    /// `--port P`: default 8000.
    pub port: u16,
    /// `--ctx N`: the positions of the context, the `n_ctx` of /props (default 32768).
    pub ctx: usize,
    /// `--alias NAME`: the model name the API reports (default: the directory's name).
    pub alias: Option<String>,
    /// `--log-dir DIR`: per request, the request, the rendered prompt, the raw output with its special tokens, the response.
    pub log_dir: Option<PathBuf>,
    /// `--prefix-cache DIR`, `--prefix-cache-files N` (default 8).
    pub prefix_dir: Option<PathBuf>,
    pub prefix_files: usize,
    /// `--keep-warm SECS` (default 0: never).
    pub keep_warm: Option<std::time::Duration>,
    /// `--side-slot N` (default 0: one state).
    pub side_slot: usize,
    /// `--image-tokens N`: the soft tokens of an image for a request that sends no `image_max_tokens` (the processor's
    /// `max_soft_tokens`: 70, 140, 280, 560 or 1120; `None`, 280 for Gemma 4 and its own for an engine that counts its
    /// soft tokens itself, which refuses any other).
    pub image_tokens: Option<usize>,
    /// `--presence-penalty P`: the presence penalty of a request that sends none (default 0).
    pub presence_penalty: f32,
    /// `--api-key-file F`: the key, F's first line (F readable by its owner only). Never printed.
    pub api_key: Option<String>,
    /// `--repetition off|on|NGRAM,WINDOW,SHARE[,DIGITS]`: the generation that goes round in circles stopped, `finish_reason`
    /// « repetition » (default on, [`RepetitionGuard::default`]).
    pub repetition: Option<RepetitionGuard>,
    /// Several models were given on the command line (`--model`, twice or more): they share the process, and an engine
    /// whose settings are per process gives them all the same.
    pub several: bool,
}

/// The usage of the options of [`ServeOptions`], for an engine's usage line.
pub const USAGE: &str = "[--model M|NAME=M]... [--host H] [--port P] [--ctx N] [--alias NAME] [--log-dir DIR] [--prefix-cache DIR] [--prefix-cache-files N] [--keep-warm SECS] [--side-slot N] [--image-tokens N] [--presence-penalty P] [--api-key-file F] [--repetition off|on|NGRAM,WINDOW,SHARE[,DIGITS]]";

/// A model on the device, ready to serve: its worker (run on the thread that loaded it), its template, tokenizer and `/props`.
pub struct Loaded {
    pub template: Arc<Template>,
    pub tokenizer: Arc<Tokenizer>,
    pub family: Family,
    pub props: Value,
    pub model: String,
    /// The routes it serves: where a request goes when the server holds several models.
    pub roles: Roles,
    pub run: Box<dyn FnOnce(std::sync::mpsc::Receiver<Job>)>,
}

/// The routes a model serves: the chat (and the raw completion), `/v1/embeddings`, `/v1/rerank`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Roles {
    pub chat: bool,
    pub embeddings: bool,
    pub rerank: bool,
    /// A d1 decision model of LiquidAI (`/v1/decide`).
    pub decide: bool,
}

impl Roles {
    fn names(&self) -> Vec<&'static str> {
        [(self.chat, "chat"), (self.embeddings, "embeddings"), (self.rerank, "rerank"), (self.decide, "decide")].into_iter().filter(|r| r.0).map(|r| r.1).collect()
    }
}

/// The bytes of a request body at most: a few images of [`crate::image::MAX_BYTES`] in base64.
pub const BODY_LIMIT: usize = 128 << 20;

/// What a binary gives the server: its engine.
pub trait Loader: Send + Sync + 'static {
    /// `/props`'s `build_info`: the crate, its version, the device's API.
    fn build_info(&self) -> String;
    /// Loads the checkpoint of `dir` with [`loaded`]; `alias` names the model when given.
    fn load(&self, dir: &Path, alias: Option<String>, o: &ServeOptions) -> Result<Loaded, String>;
    /// Whether the engine holds several models in one process (`--model`, twice or more; `/models/load` with `add`).
    /// `false` by default: one model, replaced by the next.
    fn several(&self) -> bool {
        false
    }
}

/// The template of a model that has none: rendering it is an error, which a chat request gets as a 400.
pub const NO_CHAT_TEMPLATE: &str = "{{ raise_exception('this model has no chat template: it serves /v1/embeddings or /v1/rerank') }}";

/// [`NO_CHAT_TEMPLATE`] of a d1 decision model, which serves `/v1/decide`.
pub const NO_CHAT_TEMPLATE_DECIDE: &str = "{{ raise_exception('this model has no chat template: it serves /v1/decide') }}";

/// The model of `dir` on `engine`, ready to serve: the tokenizer, the template and the family's tokens read from `dir`,
/// `/props` written, the prefix cache opened when `--prefix-cache` was given and the engine can write its K/V
/// (`engine_desc`: what else the K/V depends on, such as a subgroup forced), the worker built.
pub fn loaded<B: Backend>(engine: B, dir: &Path, alias: Option<String>, o: &ServeOptions, build_info: String, fingerprint: &'static str, engine_desc: String) -> Result<Loaded, String> {
    let family = Family::detect(dir);
    let model = alias.unwrap_or_else(|| dir.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| family.name().into()));
    let mut tokenizer = Tokenizer::from_file(herbert_chat::family::model_file(dir, "tokenizer.json")).map_err(|e| format!("tokenizer.json: {e}"))?;
    // A model without a chat template (an embedding model, a cross-encoder reranker) still loads: its template refuses
    // every chat request, and `/v1/embeddings` or `/v1/rerank` is what it serves.
    // A d1 decision model (`model_type` `d1_omni`, taken for Gemma by `Family::detect`, without a chat template) serves
    // `/v1/decide` only.
    let d1 = crate::decide::is_d1(dir);
    let mut chat = true;
    let template = Arc::new(match Template::load(dir, family) {
        Ok(t) => t,
        Err(e) => {
            let (routes, source) = if d1 { ("/v1/decide", NO_CHAT_TEMPLATE_DECIDE) } else { ("/v1/embeddings and /v1/rerank", NO_CHAT_TEMPLATE) };
            eprintln!("[serve] {}: {e}: no chat route; {routes} only", dir.display());
            chat = false;
            Template::from_source(source.into(), family).map_err(|e| e.to_string())?
        }
    });
    // An encoder without a chat template: the truncation of its `tokenizer.json` is not sentence-transformers' (arctic-
    // embed-l-v2.0 writes 512 there, its `max_seq_length` is 8 192): left out, an input past `--ctx` refused as before.
    // When its positions hold fewer tokens than `--ctx` (an XLM-RoBERTa of 514 positions: 512 tokens, multilingual-e5,
    // bge-reranker-base), its inputs are cut to them as sentence-transformers cuts them (`max_seq_length`, the special
    // tokens kept; a pair cut longest first), instead of a 400 for the whole request.
    if !chat {
        let cap = engine.capacity();
        let t = (cap < o.ctx).then(|| tokenizers::TruncationParams { max_length: cap, strategy: tokenizers::TruncationStrategy::LongestFirst, ..Default::default() });
        if let Some(old) = tokenizer.get_truncation().filter(|_| t.is_none()) {
            eprintln!("[serve] tokenizer.json cuts inputs to {} tokens: not done (sentence-transformers does not)", old.max_length);
        }
        if t.is_some() {
            eprintln!("[serve] the model holds {cap} tokens per input (--ctx {}): longer inputs cut to {cap}, longest first for a pair", o.ctx);
        }
        tokenizer.with_truncation(t).map_err(|e| format!("tokenizer: {e}"))?;
    }
    let tokenizer = Arc::new(tokenizer);
    // Its own tokenizer, without truncation: the cuts are `prompt.encode`'s.
    let decider = crate::decide::Decider::from_dir(dir, &tokenizer)?;
    if let Some(d) = &decider {
        eprintln!("[serve] d1 decision model: /v1/decide, {} positions (model {}, engine {})", d.max_length().min(engine.capacity()), d.max_length(), engine.capacity());
    }
    let dialect = Dialect::new(family, &tokenizer, &engine.eos()).map_err(|e| e.to_string())?;
    let n_ctx = engine.capacity();
    let (embeds, reranks) = (engine.embedding_dim().is_some(), engine.reranks());
    let wants = |given: bool, what: &str, can: bool| {
        if given && !can {
            eprintln!("[serve] {what}: not with this engine and this model, ignored");
        }
        given && can
    };
    let prefix = match (wants(o.prefix_dir.is_some(), "--prefix-cache", engine.kv_fingerprint().is_some()), &o.prefix_dir, engine.kv_fingerprint()) {
        (true, Some(d), Some(desc)) => {
            // What the K/V of a prefix depends on besides the engine's description: the template, the tokenizer, the
            // weights (names, sizes, times), what the engine adds.
            let mut files: Vec<String> = std::fs::read_dir(dir)
                .map(|rd| {
                    rd.flatten()
                        .filter(|e| e.file_name().to_string_lossy().ends_with(".safetensors"))
                        .map(|e| {
                            let m = e.metadata().ok();
                            let t = m.as_ref().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
                            format!("{} {} {t}", e.file_name().to_string_lossy(), m.map_or(0, |m| m.len()))
                        })
                        .collect()
                })
                .unwrap_or_default();
            files.sort();
            let fnv = |b: &[u8]| format!("{:016x}", fnv64(b));
            let extra = format!(
                "template {}; tokenizer {}; weights {files:?}; {engine_desc}",
                fnv(template.source.as_bytes()),
                std::fs::read(herbert_chat::family::model_file(dir, "tokenizer.json")).map(|b| fnv(&b)).unwrap_or_default(),
            );
            match PrefixCache::new(d, o.prefix_files, format!("prefix cache format 1; {desc}; {extra}")) {
                Ok(pc) => Some(pc),
                Err(e) => {
                    eprintln!("[prefix-cache] {}: {e}: no prefix cache", d.display());
                    None
                }
            }
        }
        _ => None,
    };
    let (bos, eos) = family.bos_eos();
    let props = json!({
        "build_info": build_info,
        "model_path": dir.display().to_string(),
        "model_alias": model,
        "model_state": "ready",
        "total_slots": 1,
        "default_generation_settings": { "n_ctx": n_ctx, "params": { "temperature": 0.8, "top_k": 40, "top_p": 0.95, "min_p": 0.05, "presence_penalty": o.presence_penalty, "frequency_penalty": 0.0, "repetition_stop": o.repetition.map(|g| g.to_string()) } },
        "chat_template": template.source,
        "bos_token": bos,
        "eos_token": eos,
        "modalities": { "vision": engine.vision().is_some(), "audio": engine.audio().is_some() },
        "embedding_dim": engine.embedding_dim(),
        // What `/v1/embeddings` takes beside text (EmbeddingGemma 2: images and recordings).
        "embedding_media": { "image": engine.embed_media_kinds().0, "audio": engine.embed_media_kinds().1 },
        // `/v1/decide` served (a d1 decision model).
        "decide": decider.is_some(),
    });
    let suppress = herbert_chat::sampler::suppressed_tokens(dir);
    if !suppress.is_empty() {
        let names: Vec<String> = suppress.iter().map(|&t| format!("{t} {}", tokenizer.id_to_token(t).unwrap_or_default())).collect();
        eprintln!("[serve] generation_config.json: never generated (suppress_tokens): {}", names.join(", "));
    }
    let wo = WorkerOptions { log_dir: o.log_dir.clone(), keep_warm: o.keep_warm, prefix, presence_default: o.presence_penalty, repetition: o.repetition, image_tokens: o.image_tokens, fingerprint, suppress };
    let mut worker = Worker::new(engine, tokenizer.clone(), template.clone(), dialect, model.clone(), wo);
    match crate::qwen3::head(dir)? {
        crate::qwen3::Head::Reranker(r) => worker.reranker = Some(r),
        crate::qwen3::Head::Embedding { instruction, .. } => worker.embed_instruction = instruction,
        crate::qwen3::Head::Lm => {}
    }
    worker.colbert = crate::colbert::ColBert::from_dir(dir, &tokenizer)?;
    // An embedding model or a reranker that ships a chat template (EmbeddingGemma 2, Qwen3-Reranker) is no chat model,
    // nor a d1 decision model (`/v1/decide`).
    let rerank = reranks || worker.reranker.is_some() || worker.colbert.is_some();
    let decide = decider.is_some();
    worker.decider = decider;
    let roles = Roles { chat: chat && !embeds && !rerank && !decide, embeddings: embeds, rerank, decide };
    Ok(Loaded { template, tokenizer, family, props, model, roles, run: Box::new(move |rx| worker.run(rx)) })
}

/// The command line: `[MODEL_DIR]`, then the options of [`ServeOptions`] and the engine's own, which `engine_flag` takes
/// (`Ok(false)`: not one of its own). On a bad line, the error and `usage` on stderr, exit status 1.
pub fn run<L: Loader>(usage: &str, engine_flag: impl FnMut(&str, &mut dyn FnMut() -> Result<String, String>) -> Result<bool, String>, make: impl FnOnce(&ServeOptions) -> Result<L, String>) {
    run_with(std::env::args().skip(1).collect(), usage, engine_flag, make)
}

/// [`run`] on a command line given (without the program's name): the engine may have rewritten it first (a model
/// downloaded, a service's arguments).
pub fn run_with<L: Loader>(args: Vec<String>, usage: &str, engine_flag: impl FnMut(&str, &mut dyn FnMut() -> Result<String, String>) -> Result<bool, String>, make: impl FnOnce(&ServeOptions) -> Result<L, String>) {
    if let Err(e) = start(&args, engine_flag, make) {
        eprintln!("error: {e}\nusage: {usage}");
        std::process::exit(1);
    }
}

fn start<L: Loader>(args: &[String], mut engine_flag: impl FnMut(&str, &mut dyn FnMut() -> Result<String, String>) -> Result<bool, String>, make: impl FnOnce(&ServeOptions) -> Result<L, String>) -> Result<(), String> {
    let mut it = args.iter().peekable();
    // The model is optional: without it the server starts empty and waits for `POST /models/load`.
    let mut specs: Vec<Spec> = it.next_if(|a| !a.starts_with("--")).map(|a| Spec { dir: PathBuf::from(a), alias: None }).into_iter().collect();
    let mut o = ServeOptions { host: "127.0.0.1".into(), port: 8000, ctx: 32768, alias: None, log_dir: None, prefix_dir: None, prefix_files: 8, keep_warm: None, side_slot: 0, image_tokens: None, presence_penalty: 0.0, api_key: None, repetition: Some(RepetitionGuard::default()), several: false };
    while let Some(flag) = it.next() {
        let mut value = || it.next().cloned().ok_or(format!("{flag} needs a value"));
        let num = |v: String| -> Result<u64, String> { v.parse().map_err(|e| format!("{flag}: {e}")) };
        match flag.as_str() {
            // One more model (`MODEL_DIR` is the first): a directory, or `NAME=DIR` to name it in the API.
            "--model" => specs.push(Spec::parse(&value()?)),
            "--host" => o.host = value()?,
            "--port" => o.port = num(value()?)? as u16,
            "--ctx" => o.ctx = num(value()?)? as usize,
            "--alias" => o.alias = Some(value()?),
            "--log-dir" => o.log_dir = Some(PathBuf::from(value()?)),
            "--prefix-cache" => o.prefix_dir = Some(PathBuf::from(value()?)),
            "--prefix-cache-files" => o.prefix_files = num(value()?)? as usize,
            "--side-slot" => o.side_slot = num(value()?)? as usize,
            "--keep-warm" => o.keep_warm = Some(std::time::Duration::from_secs(num(value()?)?)).filter(|d| !d.is_zero()),
            "--image-tokens" => {
                let n = num(value()?)? as usize;
                o.image_tokens = Some(n);
                if !crate::backend::IMAGE_BUDGETS.contains(&n) {
                    return Err(format!("{flag}: one of 70, 140, 280, 560, 1120"));
                }
            }
            "--presence-penalty" => o.presence_penalty = value()?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--api-key-file" => o.api_key = Some(read_key(&value()?)?),
            "--repetition" => o.repetition = RepetitionGuard::parse(&value()?)?,
            other => {
                if !engine_flag(other, &mut value)? {
                    return Err(format!("unknown option {other}"));
                }
            }
        }
    }
    if let Some(d) = &o.log_dir {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    // `--alias` names the first model, as it names the only one.
    if let Some(first) = specs.first_mut().filter(|s| s.alias.is_none()) {
        first.alias = o.alias.clone();
    }
    o.several = specs.len() > 1;
    let loader = make(&o)?;
    if o.several && !loader.several() {
        return Err(format!("{} models: this engine serves one model per process", specs.len()));
    }
    let app = Arc::new(App { next: AtomicU64::new(1), models: Mutex::new(Models { queue: specs.into(), ..Models::default() }), loader: Box::new(loader), o });
    let router = Router::new()
        .route("/health", get(health))
        .route("/props", get(props_route))
        .route("/models/load", post(load_route))
        .route("/models/unload", post(unload_route))
        .route("/v1/models", get(models))
        .route("/models", get(models))
        .route("/apply-template", post(apply_template))
        .route("/tokenize", post(tokenize))
        .route("/v1/chat/completions", post(chat))
        .route("/chat/completions", post(chat))
        // `prompt` instead of `messages`: the raw text completed (the answer has the shape of a chat completion).
        .route("/completion", post(chat))
        .route("/v1/completions", post(chat))
        // OpenAI's embeddings and llama-server's rerank (Jina's shape): one answer each, the engine's state used then reset.
        .route("/v1/embeddings", post(embeddings))
        .route("/embeddings", post(embeddings))
        .route("/v1/rerank", post(rerank))
        .route("/rerank", post(rerank))
        // A d1 decision model's `system_one`: named questions over one state, each a distribution over its options.
        .route("/v1/decide", post(decide))
        .route("/decide", post(decide))
        // A request carries its images as base64 (`image.rs`): axum's 2 MiB would refuse a photo.
        .layer(axum::extract::DefaultBodyLimit::max(BODY_LIMIT))
        // Outermost: a refused request reads no body and reaches no route.
        .layer(middleware::from_fn_with_state(app.clone(), guard))
        .with_state(app.clone());
    if app.o.api_key.is_some() {
        eprintln!("[serve] API key required on every route but /health; /models/load and /models/unload closed");
    }
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().map_err(|e| e.to_string())?;
    rt.block_on(async move {
        // The port first: /props and /health answer while the model loads.
        let (host, port) = (app.o.host.clone(), app.o.port);
        let listener = tokio::net::TcpListener::bind((host.as_str(), port)).await.map_err(|e| format!("bind {host}:{port}: {e}"))?;
        eprintln!("[serve] listening on http://{host}:{port}");
        // The models of the command line, one after the other in their order.
        start_queued(&app);
        axum::serve(listener, router).await.map_err(|e| e.to_string())
    })
}

/// A model being served: its worker's queue (taken to unload) and what the routes read.
struct Ready {
    jobs: Mutex<Option<std::sync::mpsc::Sender<Job>>>,
    template: Arc<Template>,
    tokenizer: Arc<Tokenizer>,
    family: Family,
    props: Value,
    model: String,
    roles: Roles,
}

/// A model to load: its directory and the name the API gives it (`None`: the directory's).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Spec {
    dir: PathBuf,
    alias: Option<String>,
}

impl Spec {
    /// `--model`'s value: a directory, or `NAME=DIR` (a path that exists is a directory, whatever it holds).
    fn parse(s: &str) -> Spec {
        match s.split_once('=') {
            Some((name, dir)) if !name.is_empty() && !dir.is_empty() && !Path::new(s).exists() => Spec { dir: PathBuf::from(dir), alias: Some(name.to_string()) },
            _ => Spec { dir: PathBuf::from(s), alias: None },
        }
    }
}

enum Phase {
    Loading,
    Ready(Arc<Ready>),
    Failed(String),
}

/// A model of the server, from the start of its load to its unload.
struct Slot {
    /// What tells it apart from the others for its engine thread.
    key: u64,
    dir: PathBuf,
    alias: Option<String>,
    state: Phase,
    /// The engine's thread: joined on unload, once the device memory is given back.
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Slot {
    /// The name the API gives it: the loaded model's, and before that the alias or the directory's name.
    fn name(&self) -> String {
        match &self.state {
            Phase::Ready(r) => r.model.clone(),
            _ => self.alias.clone().unwrap_or_else(|| self.dir.file_name().map_or_else(|| self.dir.display().to_string(), |n| n.to_string_lossy().to_string())),
        }
    }

    /// Whether `/models/unload`'s `model` names it: its name or its directory.
    fn is(&self, wanted: &str) -> bool {
        self.name() == wanted || self.dir == Path::new(wanted)
    }
}

/// The route of a request, for the choice of its model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Chat,
    Embeddings,
    Rerank,
    Decide,
    /// `/tokenize`, `/apply-template`: any model, the chat model unless the request names another.
    Any,
}

impl Role {
    fn of(self, r: &Roles) -> bool {
        match self {
            Role::Chat => r.chat,
            Role::Embeddings => r.embeddings,
            Role::Rerank => r.rerank,
            Role::Decide => r.decide,
            Role::Any => true,
        }
    }

    fn route(self) -> &'static str {
        match self {
            Role::Chat => "/v1/chat/completions",
            Role::Embeddings => "/v1/embeddings",
            Role::Rerank => "/v1/rerank",
            Role::Decide => "/v1/decide",
            Role::Any => "this route",
        }
    }
}

/// The models of the server in the order of their loads, and those of the command line that wait for theirs.
#[derive(Default)]
struct Models {
    slots: Vec<Slot>,
    queue: VecDeque<Spec>,
    keys: u64,
}

impl Models {
    /// More than one model, loaded or to load: the requests are routed, the answers of `/health` and `/props` list them.
    fn several(&self) -> bool {
        self.slots.len() + self.queue.len() > 1
    }

    /// The directory of the load in progress (one at a time), or of the next one between two loads.
    fn loading(&self) -> Option<&Path> {
        self.slots.iter().find(|s| matches!(s.state, Phase::Loading)).map(|s| s.dir.as_path()).or_else(|| self.queue.front().map(|q| q.dir.as_path()))
    }

    fn failed(&self) -> Option<(&Path, &str)> {
        self.slots.iter().find_map(|s| match &s.state {
            Phase::Failed(e) => Some((s.dir.as_path(), e.as_str())),
            _ => None,
        })
    }

    fn ready(&self) -> impl Iterator<Item = &Arc<Ready>> {
        self.slots.iter().filter_map(|s| match &s.state {
            Phase::Ready(r) => Some(r),
            _ => None,
        })
    }

    /// The model of a request on `role`'s route that names `wanted` (its `model`, if any). One model: that one, whatever
    /// the route (it answers what it does not serve itself). Several: the one named when it serves the route, else the
    /// first loaded that serves it (a client may send any name); `None` when none does.
    fn pick(&self, role: Role, wanted: Option<&str>) -> Option<Arc<Ready>> {
        if !self.several() {
            return self.ready().next().cloned();
        }
        let named = wanted.and_then(|w| self.ready().find(|r| r.model == w && role.of(&r.roles)));
        // `Role::Any` without a name: the chat model before the others.
        let first = || self.ready().find(|r| role.of(&r.roles) && (role != Role::Any || r.roles.chat)).or_else(|| self.ready().find(|r| role.of(&r.roles)));
        named.or_else(first).cloned()
    }

    /// One line per model, for `/health` and `/props` when there are several.
    fn summary(&self) -> Value {
        let slots = self.slots.iter().map(|s| match &s.state {
            Phase::Loading => json!({ "id": s.name(), "state": "loading" }),
            Phase::Ready(r) => json!({ "id": r.model, "state": "ready", "roles": r.roles.names() }),
            Phase::Failed(e) => json!({ "id": s.name(), "state": "error", "error": e }),
        });
        let queued = self.queue.iter().map(|q| json!({ "id": q.alias.clone().unwrap_or_else(|| q.dir.display().to_string()), "state": "queued" }));
        Value::Array(slots.chain(queued).collect())
    }

    /// `/health`: `None` once every model answers; before, the body of the 503. A load in progress comes first, then a
    /// load that failed.
    fn health(&self) -> Option<Value> {
        let mut body = match (self.loading(), self.failed()) {
            (Some(dir), _) => json!({ "status": "loading", "loading": loading(dir) }),
            (None, Some((dir, error))) => json!({ "status": "error", "model": dir.display().to_string(), "error": error }),
            (None, None) if self.slots.is_empty() => json!({ "status": "no_model" }),
            (None, None) => return None,
        };
        if self.several() {
            body["models"] = self.summary();
        }
        Some(body)
    }

    /// `/props`: llama-server's of the model once it is ready (several: of the chat model, or of the first, once none
    /// loads); before, `model_state` (`empty`, `loading`, `error`) and, while it loads, `loading`.
    fn props(&self, build_info: String) -> Value {
        let mut body = match (self.loading(), self.pick(Role::Any, None), self.failed()) {
            (Some(dir), _, _) => json!({ "build_info": build_info, "model_state": "loading", "loading": loading(dir) }),
            (None, Some(l), _) => l.props.clone(),
            (None, None, Some((dir, error))) => json!({ "build_info": build_info, "model_state": "error", "model_path": dir.display().to_string(), "error": error }),
            (None, None, None) => json!({ "build_info": build_info, "model_state": "empty" }),
        };
        if self.several() {
            body["models"] = self.summary();
        }
        body
    }

    /// Why a request cannot run: no model, a model loading, a load that failed.
    fn not_ready(&self) -> String {
        match (self.loading(), self.failed()) {
            (Some(_), _) => "Loading model".to_string(),
            (None, Some((_, error))) => format!("the model failed to load: {error}"),
            (None, None) => "no model loaded".to_string(),
        }
    }

    /// A slot for `spec`, its load to start.
    fn push(&mut self, spec: &Spec) -> u64 {
        self.keys += 1;
        self.slots.push(Slot { key: self.keys, dir: spec.dir.clone(), alias: spec.alias.clone(), state: Phase::Loading, thread: None });
        self.keys
    }

    /// The slots `which` says, taken out to be unloaded.
    fn take(&mut self, which: impl Fn(&Slot) -> bool) -> Vec<Slot> {
        let (out, kept) = std::mem::take(&mut self.slots).into_iter().partition(|s| which(s));
        self.slots = kept;
        out
    }
}

struct App {
    next: AtomicU64,
    models: Mutex<Models>,
    loader: Box<dyn Loader>,
    o: ServeOptions,
}

impl App {
    /// The model of a request (see [`Models::pick`]), or the answer that says why there is none: 503 before a model is
    /// ready, 400 when several are loaded and none serves the route.
    fn route(&self, role: Role, body: &Value) -> Result<Arc<Ready>, Response> {
        let models = self.models.lock().unwrap();
        if let Some(ready) = models.pick(role, body["model"].as_str()) {
            return Ok(ready);
        }
        if models.loading().is_none() && models.ready().next().is_some() {
            let names: Vec<&str> = models.ready().map(|r| r.model.as_str()).collect();
            return Err(error(400, error_body(400, "invalid_request_error", &format!("no loaded model serves {} (loaded: {})", role.route(), names.join(", ")))));
        }
        Err(error(503, error_body(503, "unavailable_error", &models.not_ready())))
    }

    fn not_ready(&self) -> Response {
        error(503, error_body(503, "unavailable_error", &self.models.lock().unwrap().not_ready()))
    }

    fn set(&self, key: u64, state: Phase) {
        if let Some(slot) = self.models.lock().unwrap().slots.iter_mut().find(|s| s.key == key) {
            slot.state = state;
        }
    }
}

/// Loads `spec`: the models before it are unloaded first, or, with `add`, only the one of the same name or directory.
/// One load at a time: refused while another is in progress.
fn start_load(app: &Arc<App>, spec: Spec, add: bool) -> Result<(), String> {
    let (key, previous) = {
        let mut models = app.models.lock().unwrap();
        if let Some(other) = models.loading() {
            return Err(format!("{} is loading", other.display()));
        }
        progress::begin();
        let name = Slot { key: 0, dir: spec.dir.clone(), alias: spec.alias.clone(), state: Phase::Loading, thread: None }.name();
        let previous = models.take(|s| !add || s.dir == spec.dir || s.name() == name);
        (models.push(&spec), previous)
    };
    previous.into_iter().for_each(unload);
    spawn_load(app, key, spec).inspect_err(|e| app.set(key, Phase::Failed(e.clone())))
}

/// The next model of the command line, if any and if no load is in progress.
fn start_queued(app: &Arc<App>) {
    let next = {
        let mut models = app.models.lock().unwrap();
        if models.slots.iter().any(|s| matches!(s.state, Phase::Loading)) {
            return;
        }
        models.queue.pop_front().map(|spec| {
            progress::begin();
            (models.push(&spec), spec)
        })
    };
    if let Some((key, spec)) = next {
        if let Err(e) = spawn_load(app, key, spec) {
            eprintln!("[serve] {e}");
            app.set(key, Phase::Failed(e));
        }
    }
}

/// Loads the model of slot `key` on a thread of its own, which then runs the model's worker.
fn spawn_load(app: &Arc<App>, key: u64, spec: Spec) -> Result<(), String> {
    let shared = app.clone();
    let app = app.clone();
    let thread = std::thread::Builder::new()
        .name("engine".into())
        .spawn(move || {
            let Spec { dir, alias } = spec;
            let (tx, rx) = std::sync::mpsc::channel::<Job>();
            match app.loader.load(&dir, alias, &app.o) {
                Ok(l) => {
                    if app.o.several {
                        eprintln!("[serve] {}: ready ({})", l.model, l.roles.names().join(", "));
                    }
                    let ready = Arc::new(Ready { jobs: Mutex::new(Some(tx)), template: l.template, tokenizer: l.tokenizer, family: l.family, props: l.props, model: l.model, roles: l.roles });
                    app.set(key, Phase::Ready(ready));
                    start_queued(&app);
                    (l.run)(rx);
                    eprintln!("[serve] {}: unloaded", dir.display());
                }
                Err(error) => {
                    eprintln!("[serve] {}: {error}", dir.display());
                    app.set(key, Phase::Failed(error));
                    start_queued(&app);
                }
            }
        })
        .map_err(|e| e.to_string())?;
    if let Some(slot) = shared.models.lock().unwrap().slots.iter_mut().find(|s| s.key == key) {
        slot.thread = Some(thread);
    }
    Ok(())
}

/// The worker's queue closed: it ends after its current request, and the engine, dropped with it, frees the device's memory.
fn unload(mut slot: Slot) {
    if let Phase::Ready(ready) = &slot.state {
        ready.jobs.lock().unwrap().take();
    }
    if let Some(thread) = slot.thread.take() {
        let _ = thread.join();
    }
}

/// The load in progress: its stage, the fraction done and the seconds spent.
fn loading(dir: &Path) -> Value {
    let p = progress::snapshot();
    json!({ "model": dir.display().to_string(), "stage": p.stage, "progress": p.fraction, "seconds": p.seconds })
}

/// `--api-key-file`'s key: the first line of the file, which only its owner may read (the key is never printed).
fn read_key(path: &str) -> Result<String, String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(path).map_err(|e| format!("--api-key-file {path}: {e}"))?.permissions().mode();
        if mode & 0o077 != 0 {
            return Err(format!("--api-key-file {path}: mode {:o}, readable by others: chmod 600 {path}", mode & 0o777));
        }
    }
    let text = std::fs::read_to_string(path).map_err(|e| format!("--api-key-file {path}: {e}"))?;
    let key = text.lines().next().unwrap_or("").trim().to_string();
    if key.len() < 16 {
        return Err(format!("--api-key-file {path}: a key of at least 16 characters on the first line"));
    }
    Ok(key)
}

/// The same answer for no key and a wrong one, compared in a time that does not depend on where they differ.
fn same_key(given: &[u8], key: &[u8]) -> bool {
    given.len() == key.len() && given.iter().zip(key).fold(0u8, |acc, (a, b)| acc | (a ^ b)) == 0
}

/// With `--api-key-file`: `/health` open, `/models/load` and `/models/unload` closed, the rest behind the key.
async fn guard(State(app): State<Arc<App>>, req: Request, next: Next) -> Response {
    let Some(key) = &app.o.api_key else { return next.run(req).await };
    let path = req.uri().path();
    if path == "/health" {
        return next.run(req).await;
    }
    if path == "/models/load" || path == "/models/unload" {
        let body = json!({"error": {"code": 403, "message": "loading and unloading are closed on this server", "type": "permission_error"}});
        return (StatusCode::FORBIDDEN, Json(body)).into_response();
    }
    let given = req.headers().get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer ")).unwrap_or("");
    if !same_key(given.as_bytes(), key.as_bytes()) {
        let body = json!({"error": {"code": 401, "message": "Invalid API Key", "type": "authentication_error"}});
        return (StatusCode::UNAUTHORIZED, Json(body)).into_response();
    }
    next.run(req).await
}

/// `ok` once the model answers (several: once every one does); 503 before, as llama-server while it loads, with how far
/// the load is.
async fn health(State(app): State<Arc<App>>) -> Response {
    match app.models.lock().unwrap().health() {
        None => Json(json!({ "status": "ok" })).into_response(),
        Some(body) => (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response(),
    }
}

/// llama-server's `/props` once the model is ready; before, `model_state` (`empty`, `loading`, `error`) and, while it
/// loads, `loading` (stage, progress from 0 to 1, seconds). Several models: the chat model's, and `models` lists them.
async fn props_route(State(app): State<Arc<App>>) -> Json<Value> {
    Json(app.models.lock().unwrap().props(app.loader.build_info()))
}

/// `{"model": "<directory>", "alias": "<name>"}`: load it, the current model unloaded first. Answers at once (202); `/props`
/// follows the load. `"add": true` keeps the models already loaded (the default when the server started with several),
/// for an engine that holds several.
async fn load_route(State(app): State<Arc<App>>, Json(body): Json<Value>) -> Response {
    let Some(dir) = body["model"].as_str().filter(|d| !d.is_empty()) else {
        return error(400, error_body(400, "invalid_request_error", "\"model\": the model's directory is required"));
    };
    let add = body["add"].as_bool().unwrap_or(app.o.several);
    if add && !app.loader.several() {
        return error(400, error_body(400, "invalid_request_error", "\"add\": this engine serves one model per process"));
    }
    // `--alias` names the model that replaces the others, not one more.
    let alias = body["alias"].as_str().map(str::to_owned).or_else(|| app.o.alias.clone().filter(|_| !add));
    let (app2, spec) = (app.clone(), Spec { dir: PathBuf::from(dir), alias });
    // Unloading the previous model joins its thread: off the async workers.
    match tokio::task::spawn_blocking(move || start_load(&app2, spec, add)).await {
        Ok(Ok(())) => (StatusCode::ACCEPTED, props_route(State(app)).await).into_response(),
        Ok(Err(e)) => error(409, error_body(409, "invalid_request_error", &e)),
        Err(e) => error(500, error_body(500, "server_error", &e.to_string())),
    }
}

/// The model leaves the device (and the host's memory): the server stays, empty, until the next `/models/load`. Several
/// models: `{"model": NAME}` unloads that one (its name or its directory), no name unloads them all.
async fn unload_route(State(app): State<Arc<App>>, body: axum::body::Bytes) -> Response {
    let named = serde_json::from_slice::<Value>(&body).ok().and_then(|v| v["model"].as_str().map(str::to_owned));
    let (previous, named) = {
        let mut models = app.models.lock().unwrap();
        // A load cannot be cut short: it goes on.
        if models.loading().is_some() {
            return error(409, error_body(409, "invalid_request_error", "a model is loading"));
        }
        // One model: it is the one unloaded, whatever the request says.
        match named.filter(|_| models.several()) {
            Some(name) => {
                let previous = models.take(|s| s.is(&name));
                if previous.is_empty() {
                    return error(404, error_body(404, "not_found_error", &format!("{name}: no such model")));
                }
                (previous, true)
            }
            None => (models.take(|_| true), false),
        }
    };
    let _ = tokio::task::spawn_blocking(move || previous.into_iter().for_each(unload)).await;
    if !named {
        return Json(json!({ "model_state": "empty" })).into_response();
    }
    let models = app.models.lock().unwrap();
    Json(json!({ "model_state": if models.slots.is_empty() { "empty" } else { "ready" }, "models": models.summary() })).into_response()
}

async fn models(State(app): State<Arc<App>>) -> Json<Value> {
    let data: Vec<Value> = app.models.lock().unwrap().ready().map(|l| json!({ "id": l.model, "object": "model", "owned_by": "herbert" })).collect();
    Json(json!({ "object": "list", "data": data }))
}

fn error(code: u16, body: Value) -> Response {
    (StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), Json(body)).into_response()
}

async fn apply_template(State(app): State<Arc<App>>, Json(body): Json<Value>) -> Response {
    let ready = match app.route(Role::Any, &body) {
        Ok(ready) => ready,
        Err(r) => return r,
    };
    // The request's `chat_template_kwargs`, as a chat request renders them (the family's default without any).
    let (kwargs, _) = crate::worker::template_kwargs(&body, ready.family, &ready.template.source);
    match ready.template.render_kwargs(&body["messages"], body.get("tools"), &kwargs, true) {
        Ok(prompt) => Json(json!({ "prompt": prompt })).into_response(),
        Err(e) => error(400, error_body(400, "invalid_request_error", &e.to_string())),
    }
}

async fn tokenize(State(app): State<Arc<App>>, Json(body): Json<Value>) -> Response {
    let ready = match app.route(Role::Any, &body) {
        Ok(ready) => ready,
        Err(r) => return r,
    };
    let content = body["content"].as_str().unwrap_or("");
    let special = body["add_special"].as_bool().unwrap_or(false);
    match ready.tokenizer.encode(content, special) {
        Ok(enc) => Json(json!({ "tokens": enc.get_ids() })).into_response(),
        Err(e) => error(400, error_body(400, "invalid_request_error", &e.to_string())),
    }
}

async fn embeddings(State(app): State<Arc<App>>, Json(mut body): Json<Value>) -> Response {
    body["__route"] = json!("embeddings");
    one_answer(app, Role::Embeddings, body).await
}

async fn rerank(State(app): State<Arc<App>>, Json(mut body): Json<Value>) -> Response {
    body["__route"] = json!("rerank");
    one_answer(app, Role::Rerank, body).await
}

async fn decide(State(app): State<Arc<App>>, Json(mut body): Json<Value>) -> Response {
    body["__route"] = json!("decide");
    one_answer(app, Role::Decide, body).await
}

/// A request answered by one message (no stream), through the worker like a chat.
async fn one_answer(app: Arc<App>, role: Role, body: Value) -> Response {
    let ready = match app.route(role, &body) {
        Ok(ready) => ready,
        Err(r) => return r,
    };
    let id = app.next.fetch_add(1, Ordering::Relaxed);
    let (tx, mut rx) = tokio::sync::mpsc::channel::<Out>(4);
    let sent = ready.jobs.lock().unwrap().as_ref().map(|j| j.send(Job { id, body, tx }).is_ok()).unwrap_or(false);
    if !sent {
        return app.not_ready();
    }
    match rx.recv().await {
        Some(Out::Message(v)) => Json(v).into_response(),
        Some(Out::Error(code, body)) => error(code, body),
        _ => error(500, error_body(500, "server_error", "no answer from the engine")),
    }
}

async fn chat(State(app): State<Arc<App>>, Json(body): Json<Value>) -> Response {
    let stream = body["stream"].as_bool().unwrap_or(false);
    let ready = match app.route(Role::Chat, &body) {
        Ok(ready) => ready,
        Err(r) => return r,
    };
    let id = app.next.fetch_add(1, Ordering::Relaxed);
    let (tx, mut rx) = tokio::sync::mpsc::channel::<Out>(256);
    let sent = ready.jobs.lock().unwrap().as_ref().map(|j| j.send(Job { id, body, tx }).is_ok()).unwrap_or(false);
    if !sent {
        return app.not_ready();
    }
    if !stream {
        return match rx.recv().await {
            Some(Out::Message(v)) => Json(v).into_response(),
            Some(Out::Error(code, body)) => error(code, body),
            _ => error(500, error_body(500, "server_error", "no answer from the engine")),
        };
    }
    // A request refused before the first chunk is an HTTP error, as llama-server does.
    let first = match rx.recv().await {
        Some(Out::Error(code, body)) => return error(code, body),
        Some(o) => o,
        None => return error(500, error_body(500, "server_error", "no answer from the engine")),
    };
    let events = tokio_stream::once(first).chain(ReceiverStream::new(rx)).map(|o| {
        Ok::<Event, Infallible>(match o {
            Out::Chunk(v) | Out::Message(v) => Event::default().data(v.to_string()),
            Out::Done => Event::default().data("[DONE]"),
            Out::Error(_, body) => Event::default().data(body.to_string()),
        })
    });
    let mut r = Sse::new(events).into_response();
    r.headers_mut().insert(header::CACHE_CONTROL, "no-cache".parse().unwrap());
    r
}

#[cfg(test)]
mod key_tests {
    use super::{read_key, same_key};

    #[test]
    fn same_key_only_for_the_same_bytes() {
        assert!(same_key(b"0123456789abcdef", b"0123456789abcdef"));
        assert!(!same_key(b"0123456789abcdeX", b"0123456789abcdef"));
        assert!(!same_key(b"0123456789abcde", b"0123456789abcdef"));
        assert!(!same_key(b"", b"0123456789abcdef"));
    }

    #[cfg(unix)]
    #[test]
    fn read_key_refuses_a_file_others_read_and_a_short_key() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("herbert-key-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("key");
        std::fs::write(&f, "0123456789abcdef0123\nsecond line\n").unwrap();
        std::fs::set_permissions(&f, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(read_key(f.to_str().unwrap()).unwrap_err().contains("chmod 600"));
        std::fs::set_permissions(&f, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(read_key(f.to_str().unwrap()).unwrap(), "0123456789abcdef0123");
        std::fs::write(&f, "short\n").unwrap();
        assert!(read_key(f.to_str().unwrap()).unwrap_err().contains("16 characters"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[cfg(test)]
mod several_tests {
    use super::*;

    fn ready(name: &str, roles: Roles) -> Arc<Ready> {
        let (tx, _) = std::sync::mpsc::channel::<Job>();
        Arc::new(Ready {
            jobs: Mutex::new(Some(tx)),
            template: Arc::new(Template::from_source(NO_CHAT_TEMPLATE.into(), Family::Gemma).unwrap()),
            tokenizer: Arc::new(Tokenizer::new(tokenizers::models::bpe::BPE::default())),
            family: Family::Gemma,
            props: json!({ "model_alias": name, "model_state": "ready" }),
            model: name.to_string(),
            roles,
        })
    }

    fn slot(key: u64, dir: &str, state: Phase) -> Slot {
        Slot { key, dir: PathBuf::from(dir), alias: None, state, thread: None }
    }

    const CHAT: Roles = Roles { chat: true, embeddings: false, rerank: false, decide: false };
    const EMBED: Roles = Roles { chat: false, embeddings: true, rerank: false, decide: false };
    const RERANK: Roles = Roles { chat: false, embeddings: false, rerank: true, decide: false };

    fn trio() -> Models {
        Models {
            slots: vec![
                slot(1, "/m/gemma", Phase::Ready(ready("gemma", CHAT))),
                slot(2, "/m/embed", Phase::Ready(ready("embed", EMBED))),
                slot(3, "/m/rerank", Phase::Ready(ready("rerank", RERANK))),
            ],
            ..Models::default()
        }
    }

    fn picked(m: &Models, role: Role, wanted: Option<&str>) -> Option<String> {
        m.pick(role, wanted).map(|r| r.model.clone())
    }

    #[test]
    fn a_model_is_a_directory_or_a_name_and_a_directory() {
        assert_eq!(Spec::parse("/m/gemma"), Spec { dir: "/m/gemma".into(), alias: None });
        assert_eq!(Spec::parse("org/name=/m/x"), Spec { dir: "/m/x".into(), alias: Some("org/name".into()) });
        assert_eq!(Spec::parse("=/m/x"), Spec { dir: "=/m/x".into(), alias: None });
        // A directory that exists is a directory, whatever its name holds.
        let dir = std::env::temp_dir().join(format!("herbert-spec-{}=x", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(Spec::parse(dir.to_str().unwrap()), Spec { dir: dir.clone(), alias: None });
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn one_model_takes_every_route_and_answers_as_before() {
        let m = Models { slots: vec![slot(1, "/m/embed", Phase::Ready(ready("embed", EMBED)))], ..Models::default() };
        for role in [Role::Chat, Role::Embeddings, Role::Rerank, Role::Any] {
            assert_eq!(picked(&m, role, None).as_deref(), Some("embed"));
            assert_eq!(picked(&m, role, Some("another")).as_deref(), Some("embed"));
        }
        assert_eq!(m.health(), None);
        assert_eq!(m.props("b".into()), json!({ "model_alias": "embed", "model_state": "ready" }));
        assert_eq!(Models::default().health(), Some(json!({ "status": "no_model" })));
        assert_eq!(Models::default().props("b".into()), json!({ "build_info": "b", "model_state": "empty" }));
        assert_eq!(Models::default().not_ready(), "no model loaded");
        let failed = Models { slots: vec![slot(1, "/m/x", Phase::Failed("no".into()))], ..Models::default() };
        assert_eq!(failed.health(), Some(json!({ "status": "error", "model": "/m/x", "error": "no" })));
        assert_eq!(failed.props("b".into()), json!({ "build_info": "b", "model_state": "error", "model_path": "/m/x", "error": "no" }));
        assert_eq!(failed.not_ready(), "the model failed to load: no");
        assert_eq!(picked(&failed, Role::Chat, None), None);
        let loading = Models { slots: vec![slot(1, "/m/x", Phase::Loading)], ..Models::default() };
        let h = loading.health().unwrap();
        assert_eq!((h["status"].as_str(), h["loading"]["model"].as_str(), h.get("models")), (Some("loading"), Some("/m/x"), None));
        let p = loading.props("b".into());
        assert_eq!((p["model_state"].as_str(), p["loading"]["model"].as_str(), p.get("models")), (Some("loading"), Some("/m/x"), None));
        assert_eq!(loading.not_ready(), "Loading model");
    }

    #[test]
    fn several_models_each_take_their_route() {
        let m = trio();
        assert_eq!(picked(&m, Role::Chat, None).as_deref(), Some("gemma"));
        assert_eq!(picked(&m, Role::Embeddings, None).as_deref(), Some("embed"));
        assert_eq!(picked(&m, Role::Rerank, None).as_deref(), Some("rerank"));
        // A name the server does not hold, or one of a model that does not serve the route: the route's model.
        assert_eq!(picked(&m, Role::Embeddings, Some("text-embedding-3-small")).as_deref(), Some("embed"));
        assert_eq!(picked(&m, Role::Embeddings, Some("gemma")).as_deref(), Some("embed"));
        // `/tokenize`, `/apply-template`: the chat model, or the one named.
        assert_eq!(picked(&m, Role::Any, None).as_deref(), Some("gemma"));
        assert_eq!(picked(&m, Role::Any, Some("rerank")).as_deref(), Some("rerank"));
        assert_eq!(m.health(), None);
        let p = m.props("b".into());
        assert_eq!(p["model_alias"], "gemma");
        assert_eq!(p["models"], json!([
            { "id": "gemma", "state": "ready", "roles": ["chat"] },
            { "id": "embed", "state": "ready", "roles": ["embeddings"] },
            { "id": "rerank", "state": "ready", "roles": ["rerank"] },
        ]));
    }

    #[test]
    fn the_model_named_is_taken_among_those_of_its_route() {
        let mut m = trio();
        m.slots.push(slot(4, "/m/embed2", Phase::Ready(ready("embed2", EMBED))));
        assert_eq!(picked(&m, Role::Embeddings, None).as_deref(), Some("embed"));
        assert_eq!(picked(&m, Role::Embeddings, Some("embed2")).as_deref(), Some("embed2"));
        // Without a chat model, no model for a chat; `/tokenize` takes the first.
        let no_chat = Models { slots: m.take(|s| s.key != 1), ..Models::default() };
        assert_eq!(picked(&no_chat, Role::Chat, None), None);
        assert_eq!(picked(&no_chat, Role::Any, None).as_deref(), Some("embed"));
    }

    #[test]
    fn health_waits_for_every_model() {
        // The first is ready, the second loads, the third waits.
        let mut m = Models {
            slots: vec![slot(1, "/m/gemma", Phase::Ready(ready("gemma", CHAT))), slot(2, "/m/embed", Phase::Loading)],
            queue: [Spec { dir: "/m/rerank".into(), alias: Some("org/rerank".into()) }].into(),
            keys: 2,
        };
        let h = m.health().unwrap();
        assert_eq!((h["status"].as_str(), h["loading"]["model"].as_str()), (Some("loading"), Some("/m/embed")));
        assert_eq!(h["models"], json!([
            { "id": "gemma", "state": "ready", "roles": ["chat"] },
            { "id": "embed", "state": "loading" },
            { "id": "org/rerank", "state": "queued" },
        ]));
        assert_eq!(m.props("b".into())["model_state"], "loading");
        // The chat model answers while the others load; the others' routes wait.
        assert_eq!(picked(&m, Role::Chat, None).as_deref(), Some("gemma"));
        assert_eq!(picked(&m, Role::Embeddings, None), None);
        assert_eq!(m.not_ready(), "Loading model");
        // Between two loads the next one of the queue is the load in progress.
        m.slots[1].state = Phase::Ready(ready("embed", EMBED));
        assert_eq!(m.health().unwrap()["loading"]["model"], "/m/rerank");
        // A load that failed: 503 with the error, the models that loaded still served.
        let spec = m.queue.pop_front().unwrap();
        let key = m.push(&spec);
        assert_eq!(key, 3);
        m.slots[2].state = Phase::Failed("no".into());
        let h = m.health().unwrap();
        assert_eq!((h["status"].as_str(), h["model"].as_str(), h["error"].as_str()), (Some("error"), Some("/m/rerank"), Some("no")));
        assert_eq!(h["models"][2], json!({ "id": "org/rerank", "state": "error", "error": "no" }));
        assert_eq!(m.props("b".into())["model_alias"], "gemma");
        // Unloaded by its name or its directory, the server is ready.
        assert!(m.slots[2].is("org/rerank") && m.slots[2].is("/m/rerank") && !m.slots[2].is("rerank"));
        assert_eq!(m.take(|s| s.is("org/rerank")).len(), 1);
        assert_eq!(m.health(), None);
    }

    struct One;
    impl Loader for One {
        fn build_info(&self) -> String {
            "one".into()
        }
        fn load(&self, _: &Path, _: Option<String>, _: &ServeOptions) -> Result<Loaded, String> {
            Err("not loaded".into())
        }
    }

    #[test]
    fn several_models_are_refused_by_an_engine_that_holds_one() {
        let args: Vec<String> = ["/m/a", "--model", "/m/b"].iter().map(|s| s.to_string()).collect();
        let e = start(&args, |_, _| Ok(false), |o| {
            assert!(o.several);
            Ok(One)
        })
        .unwrap_err();
        assert_eq!(e, "2 models: this engine serves one model per process");
    }
}
