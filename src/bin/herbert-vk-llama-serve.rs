//! herbert-vk-llama-serve [MODEL_DIR] [options]
//!
//! Gemma 4 and Qwen3.5 on Vulkan behind llama-server's HTTP API, one slot: herbert-serve's server (the routes, the load and
//! unload, the queue, the prefix reused, the answer streamed with its tool calls and thinking), on this crate's engines
//! (`serve/llama.rs`). Built with `--features serve`.
//!
//! The port opens first; the model loads after (MODEL_DIR), or on `POST /models/load {"model": DIR}`, and leaves on
//! `POST /models/unload` (the device's memory given back, the server still up). While it loads, `/health` answers 503
//! (`"status": "loading"`) and `/props` gives `model_state` and `loading` (stage, progress from 0 to 1, seconds).
//!
//! Qwen3.5 (`model_type` `qwen3_5`: Qwen3.5-*, Qwen3.8-27B) goes to its own engine: `<think>` into `reasoning_content`, its
//! `<tool_call>`s into `tool_calls`, thinking on unless `enable_thinking` is false; a request starts from the live state when
//! its prompt extends it, else from the longest snapshot of the DeltaNet states its prompt extends (`--snapshots`), each lane
//! keeping a conversation's K/V (`--lanes`), else from an empty conversation; `--prefix-cache` and `--side-slot` are Gemma's
//! only. EmbeddingGemma 2 (`embedding_gemma2`) goes to its encoder (`vk/gemma/embed.rs`): `/v1/embeddings` of text, images and
//! recordings, no chat. XLM-RoBERTa (`xlm-roberta`: BAAI/bge-m3, BAAI/bge-reranker-v2-m3) goes to its encoder (`vk/xlmr.rs`):
//! `/v1/embeddings` gives bge-m3's dense vector (the CLS, 1024 dimensions), `/v1/rerank` the reranker's logit, a request's inputs
//! through the layers together; no chat. `--ctx` caps the tokens of one input (at most 8192) and of a batch. The projections are
//! Q4_0 by default (`--tune emb.weights=q4`, alias `xlmr.weights`, the activations int8 per block of 32, `gemm.q4ax=1`),
//! 16-bit with `--tune emb.weights=16`; EmbeddingGemma 2 16-bit by default, Q4_0 with `emb.weights=4`; Qwen3-Embedding and
//! Qwen3-Reranker Q4_0 by default, 16-bit with `emb.weights=16`, a request's inputs in blocks (`encoder_tune`); `--tune xlmr.batch=N` caps the inputs of a batch (1: one by one); `HERBERT_VK_PROFILE=1` times the
//! kernels of each batch. Anything else is taken for Gemma 4.
//!
//!   --device D           nvidia | amd | intel | an index | part of the name
//!   --subgroup N         force the subgroup size every pipeline requires
//!   --tune KEY=VALUE     override a kernel parameter (repeatable; see vk/tuning.rs)
//!   --snapshots N        Qwen: DeltaNet snapshots kept for the prefix cache (default 12)
//!   --lanes N            Qwen: K/V caches of `--ctx` positions each (default 2): two conversations alternating on the
//!                        server (a client's side requests between its turns) each keep their prefix
//!   --host H             listen address (default 0.0.0.0)
//!   --port P             (default 8000)
//!   --ctx N              positions of the context, the `n_ctx` of /props (default 32768)
//!   --alias NAME         the model name the API reports (default: the directory's name)
//!   --log-dir DIR        per request: the request, the rendered prompt, the raw output with its special tokens, the response
//!   --q4-cache FILE      the Q4_0 copies of the projections read from FILE when it was written for this checkpoint, else
//!                        built from the bf16 weights and written to FILE (same bytes; see vk/q4cache.rs)
//!   --gemm-cache FILE    the prefill GEMMs `gemm.auto` picked, read from FILE when a load of the same executable, device,
//!                        driver, tuning and shapes measured them, else measured and added to FILE (see vk/gemmcache.rs)
//!   --prefix-cache DIR   the K/V of a request's stable prefix (the template over its system messages and tools alone) read
//!                        from DIR when a file of this executable, device, driver, model, tuning, capacity and template holds
//!                        it, else computed apart and written there (one file per prefix; the newest loaded at start; see
//!                        herbert-serve's prefix.rs). Use it with --gemm-cache: without, a load may pick other GEMMs, whose
//!                        files are then not read
//!   --prefix-cache-files N  the files DIR keeps, the least recently used removed (default 8)
//!   --keep-warm SECS     after SECS without a request, one token and a block of 2 rows through the model at the current
//!                        position, then back to it, the conversation's cache kept (Qwen: the DeltaNet's states copied aside
//!                        and back) (default 0: never); `[keep-warm]` on stderr
//!   --side-slot N        a second state kept aside, the first N positions of every K/V cache in host memory: a short request
//!                        that shares nothing with the conversation (an agent client's period agent) and the conversation each keep
//!                        their prefix (default 0: one state); `side:` lines on stderr
//!   --presence-penalty P the presence penalty of a request that sends none (default 0)
//!
//! Qwen's `weights.plan` keeps room on the device for the other lanes' K/V caches and the snapshots (`place.lanes`,
//! `place.snapshots`, set from `--lanes` and `--snapshots`; `--tune` still wins), the snapshots going to the host's memory first
//! when the model would not fit with them. The snapshots taken in a prompt fall on multiples of the engine's `block_align`
//! (32 with the tensor-core recurrence: its chunks; 1 with the row-by-row ones and token by token; `[engine] block_align` on
//! stderr), so that a prompt fed by segments gives the bits of one call: the same answers with and without snapshots. The
//! DeltaNet's recurrent state is kept in 16 bits (`--tune state=16bit`, the default), rounded on every chunk of 32 positions
//! (then `block_align` is 32 for both); `--tune state=f32` keeps it in f32, never rounded, snapshots twice the size.
//!
//! The logits are copied to the host after every step: requests sample with a temperature.
//! On stderr per request: the prompt, the prefix reused, the speeds, the end.

// Sous-système graphique : lancé par le service dans la session, le moteur
// n'ouvre pas de console. stderr reste celui que le parent a redirigé.
#![cfg_attr(windows, windows_subsystem = "windows")]

use herbert_chat::Family;
use herbert_serve::{Loaded, Loader, ServeOptions};
use herbert_vk::serve::llama::Qwen;
use herbert_vk::vk::engine::{Engine, Options};
use herbert_vk::vk::gemma::embed::EmbedEngine;
use herbert_vk::vk::gemma::GemmaEngine;
use herbert_vk::vk::xlmr::{self, XlmrEngine};
use std::path::{Path, PathBuf};

struct Vulkan {
    o: Options,
    snapshots: usize,
    lanes: usize,
}

impl Loader for Vulkan {
    fn build_info(&self) -> String {
        format!("herbert-vk-q4 {} (Vulkan)", env!("CARGO_PKG_VERSION"))
    }

    fn load(&self, model_dir: &Path, alias: Option<String>, so: &ServeOptions) -> Result<Loaded, String> {
        let dir = herbert_vk::model::resolve_model_dir(model_dir).map_err(|e| e.to_string())?;
        // What the K/V of a prefix depends on besides the engine's description (which holds the tuning the `--tune` options
        // left) and the template, tokenizer and weights herbert-serve adds: the subgroup forced.
        let desc = format!("subgroup {:?}", self.o.subgroup);
        // EmbeddingGemma 2 (`embedding_gemma2`): its encoder, `/v1/embeddings` only (text, images, recordings); `--ctx` capped
        // at its 8 192 positions.
        if EmbedEngine::detect(&dir) {
            let engine = EmbedEngine::load(&dir, &self.o).map_err(|e| e.to_string())?;
            eprintln!("[engine] EmbeddingGemma 2 loaded in {:.1} s, {} positions per input, vectors of {}", engine.load_seconds, engine.capacity(), engine.embedding_dim());
            let what = if engine.q4() { "Q4_0" } else { "16-bit" };
            return herbert_serve::loaded(engine, &dir, alias, so, self.build_info(), "herbert-vk-q4", format!("{desc}, {what}"));
        }
        // XLM-RoBERTa (bge-m3, bge-reranker-v2-m3): an encoder, for `/v1/embeddings` or `/v1/rerank`, no chat.
        if xlmr::is_xlmr(&dir) {
            let o = Options { capacity: so.ctx, tune: self.o.tune.clone(), dump_spv: self.o.dump_spv.clone(), device: self.o.device.clone(), q4_cache: None, gemm_cache: None, ..self.o };
            let engine = XlmrEngine::load(&dir, &o).map_err(|e| e.to_string())?;
            let what = format!("{:?}, {}", engine.c.kind, if engine.q4() { "Q4_0" } else { "16-bit" });
            return herbert_serve::loaded(engine, &dir, alias, so, self.build_info(), "herbert-vk-q4", format!("{desc}, {what}"));
        }
        // Qwen3.5, and the families the same engine serves (Qwen2.5, Qwen3, SmolLM3, Granite, Ministral 3, LFM2); Gemma 4 has its own.
        if Family::detect(&dir) != Family::Gemma {
            if so.side_slot > 0 {
                eprintln!("[serve] --side-slot: Gemma 4 only, ignored for Qwen3.5");
            }
            let head = herbert_serve::qwen3::head(&dir)?;
            // Qwen3-Embedding and Qwen3-Reranker: no conversation to keep (one lane, no snapshot), and the encoder's own
            // defaults: see `encoder_tune`.
            let encoder = !matches!(head, herbert_serve::qwen3::Head::Lm);
            let (lanes, snapshots) = if encoder { (1, 0) } else { (self.lanes, self.snapshots) };
            // `weights.plan` keeps room for what the server allocates after the load: the other lanes' K/V caches and the
            // snapshots; `--tune place.*` still wins.
            let mut tune = vec![format!("place.lanes={}", lanes - 1), format!("place.snapshots={snapshots}")];
            if encoder {
                tune.extend(encoder_tune(&self.o.tune, so.ctx)?);
            } else {
                tune.extend(self.o.tune.iter().cloned());
            }
            let o = Options { tune, dump_spv: self.o.dump_spv.clone(), device: self.o.device.clone(), q4_cache: self.o.q4_cache.clone(), gemm_cache: self.o.gemm_cache.clone(), ..self.o };
            let mut engine = Engine::load(&dir, &o).map_err(|e| e.to_string())?;
            engine.add_lanes(lanes - 1).map_err(|e| e.to_string())?;
            engine.set_hidden_only(encoder);
            if encoder {
                eprintln!("[engine] encoder: {}", if engine.batches_inputs() && !self.o.tune.iter().any(|t| t == "emb.batch=1") { format!("the inputs of a request by blocks of {} rows", engine.inputs_rows()) } else { "the inputs one by one".into() });
            }
            eprintln!("[engine] loaded in {:.1} s, n_ctx {}", engine.load_seconds, engine.capacity());
            eprintln!("[engine] block_align {}: the snapshots taken in a prompt cut to a multiple of it", engine.block_align());
            eprintln!("[engine] {}", head.describe());
            let one_by_one = encoder && self.o.tune.iter().any(|t| t == "emb.batch=1");
            return herbert_serve::loaded(Qwen { engine, snapshots, head, one_by_one }, &dir, alias, so, self.build_info(), "herbert-vk-q4", desc);
        }
        let mut engine = GemmaEngine::load(&dir, &self.o).map_err(|e| e.to_string())?;
        eprintln!("[engine] loaded in {:.1} s, n_ctx {}", engine.load_seconds, engine.capacity());
        match engine.side_enable(so.side_slot) {
            Ok(0) => {}
            Ok(bytes) => eprintln!("[engine] side state: {} positions, up to {:.1} MiB of host memory", so.side_slot, bytes as f64 / (1u64 << 20) as f64),
            Err(e) => return Err(e.to_string()),
        }
        herbert_serve::loaded(engine, &dir, alias, so, self.build_info(), "herbert-vk-q4", desc)
    }
}

/// The tuning of Qwen3-Embedding and Qwen3-Reranker, `tune` (the command line's) after these defaults, which it overrides:
/// the prefill's tensor-core attention (`sdpa.prefill=2`, with `sdpa.bk` the device's default, 32 on NVIDIA, where a chat takes
/// 16) and blocks of `prefill.block` rows up to the context, an input in one block. `emb.weights` is the encoders' common
/// name for the weights' format: `16` the 16-bit projections (`weights.q4=0`), `4` or `q4` the Q4_0 copies (the default).
fn encoder_tune(tune: &[String], ctx: usize) -> Result<Vec<String>, String> {
    let mut out = vec!["sdpa.prefill=2".to_string(), format!("prefill.block={}", ctx.clamp(64, 2048).div_ceil(64) * 64)];
    for t in tune {
        match t.split_once('=') {
            // `emb.batch`: 1 the inputs one by one (`Qwen::one_by_one`), else several in a block; not the engine's.
            Some(("emb.batch", _)) => {}
            Some(("emb.weights", v)) => match v {
                "16" | "f16" | "bf16" => out.push("weights.q4=0".into()),
                "4" | "q4" => out.push("weights.q4=1".into()),
                _ => return Err(format!("--tune {t}: 4 (q4) or 16")),
            },
            _ => out.push(t.clone()),
        }
    }
    Ok(out)
}

fn main() {
    // Qwen4 on Intel: the adaptive MTP on unless `--tune mtp.draft=0`.
    herbert_vk::vk::engine::set_mtp_default(true);
    let usage = format!("herbert-vk-llama-serve [MODEL_DIR] [--device D] [--subgroup N] [--tune KEY=VALUE]... [--snapshots N] [--lanes N] [--q4-cache FILE] [--gemm-cache FILE] {}", herbert_serve::USAGE);
    // The engine's options, filled by the command line, then taken by the loader (`--ctx` is herbert-serve's).
    let engine = std::cell::RefCell::new(Some(Options { device: None, subgroup: None, capacity: 32768, dump_spv: None, tune: Vec::new(), profile: false, logits: true, q4_cache: None, gemm_cache: None }));
    let (snapshots, lanes) = (std::cell::Cell::new(12), std::cell::Cell::new(2));
    herbert_serve::run(
        &usage,
        |flag, value| {
            let mut o = engine.borrow_mut();
            let o = o.as_mut().unwrap();
            match flag {
                "--device" => o.device = Some(value()?),
                "--subgroup" => o.subgroup = Some(value()?.parse().map_err(|e| format!("--subgroup: {e}"))?),
                "--tune" => o.tune.push(value()?),
                "--q4-cache" => o.q4_cache = Some(PathBuf::from(value()?)),
                "--gemm-cache" => o.gemm_cache = Some(PathBuf::from(value()?)),
                "--snapshots" => snapshots.set(value()?.parse().map_err(|e| format!("--snapshots: {e}"))?),
                "--lanes" => lanes.set(value()?.parse::<usize>().map_err(|e| format!("--lanes: {e}"))?.max(1)),
                _ => return Ok(false),
            }
            Ok(true)
        },
        |so| {
            let mut o = engine.take().unwrap();
            o.capacity = so.ctx;
            if so.prefix_dir.is_some() && o.gemm_cache.is_none() {
                eprintln!("[prefix-cache] warning: without --gemm-cache a load may pick other GEMMs than the load that wrote the files, which are then not read");
            }
            Ok(Vulkan { o, snapshots: snapshots.get(), lanes: lanes.get() })
        },
    );
}
