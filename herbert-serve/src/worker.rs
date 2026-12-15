//! The thread that owns the engine and answers the chat requests one at a time (one slot): the template over the request,
//! the prefix it shares with what the engine holds reused, the rest fed by the engine's prefill blocks, then sampling up to
//! an end of turn, a tool call or the budget, the answer split as it streams (`herbert_chat::Parser`) and sent as OpenAI
//! chunks or one message. herbert-vk-q4's two workers made one: Gemma's (`serve/llama/worker.rs`, from herbert-metal-q4's
//! server) and Qwen's (`serve/llama/qwen_worker.rs`, from herbert-cuda-q4's).
//!
//! What a request reuses depends on the engine's state:
//!
//! - one that cuts back to any position (K/V caches, [`Backend::can_truncate`]): the longest prefix shared with the previous
//!   request, cut to [`Backend::block_align`]. With a side state (`--side-slot`), a request that shares a longer prefix with
//!   the state kept aside swaps the two, and one that would discard most of the live state saves it first. With
//!   `--prefix-cache DIR` (`prefix.rs`), the K/V of the request's stable prefix (the system messages and the tools) is read
//!   from DIR instead of computed when a file holds it (the newest one is loaded at start), else computed apart and written
//!   there;
//! - one that cannot (DeltaNet's): the live state when the prompt extends the tokens it holds (a client sending the
//!   conversation back as it was generated), else the longest snapshot the prompt extends whose lane still holds its
//!   positions, else an empty conversation in the lane used least recently. An engine that keeps snapshots
//!   ([`Backend::snapshot_slots`], herbert-cuda-q4's) takes one before each of the last [`BOUNDARIES`] messages of a prompt
//!   (cut down to [`Backend::block_align`]) and one at the end of each answer: a client re-rendering the conversation (the template drops the previous turns'
//!   thinking, rewrites a tool call) shares the prompt up to the start of the last assistant message, and the snapshot taken
//!   there serves. Without snapshots, the live state or an empty conversation.
//!
//! An image (an `image_url` part, `image.rs`) takes the place of its `<|image|>` placeholder as the processor writes it:
//! `<|image>`, one position per soft token, `<image|>`. The tokens the server keeps for those positions are not the
//! placeholder's but keys made from the image's pixels ([`media_key`], above every token of a vocabulary): what is reused
//! from one request to the next is the same image at the same place, never another one; and a prefix reused is never cut
//! inside an image, which goes through the tower whole. Past an image, the cut to the query tiles counts from the image's end
//! ([`reuse_point`]): the text after it is fed from there.
//!
//! A recording (an `input_audio` part, `audio.rs`) takes the place of its `<|audio|>` placeholder the same way: `<|audio>`,
//! one position per soft token (keys made from its samples), `<audio|>`; its soft tokens are causal, fed whole by the
//! engine's tower ([`Backend::prefill_audio`]).
//!
//! A client that goes away (the channel of its answer closed) stops the request between two prefill blocks or two tokens:
//! what was fed stays, the next request finds it.
//!
//! Logs, on stderr per request: the prompt, the prefix reused, the speeds and the end; with `--log-dir`, the request, the
//! prompt, the raw output (special tokens included) and the response of each request in files of their own.

use crate::audio::{self, Recording};
use crate::backend::{Audio, Backend, Vision};
use crate::image::{self, Image};
use crate::prefix::PrefixCache;
use crate::repetition::{digit_mask, RepetitionGuard, RepetitionWatch};
use herbert_chat::sampler::{Sampler, Sampling, PENALTY_LAST_N};
use herbert_chat::toolcall::{tools_of, Constraint, Look, Phase, ToolChoice, Vocab};
use herbert_chat::{Dialect, Parser, Piece, Template};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokenizers::Tokenizer;
use tokio::sync::mpsc::Sender;

/// What the worker sends back for one request.
pub enum Out {
    /// One SSE chunk (`data: …`).
    Chunk(Value),
    /// The whole answer of a request that does not stream.
    Message(Value),
    /// The end of a stream (`data: [DONE]`).
    Done,
    /// An HTTP status and the error body (llama-server's shape).
    Error(u16, Value),
}

pub struct Job {
    pub id: u64,
    pub body: Value,
    pub tx: Sender<Out>,
}

/// Snapshots taken in a prompt: before its last `BOUNDARIES` messages.
pub const BOUNDARIES: usize = 3;

/// A snapshot of the engine: its slot, the lane whose K/V cache it goes with, the tokens it stands for, when it last served.
struct Snap {
    slot: usize,
    lane: usize,
    tokens: Vec<u32>,
    used: u64,
}

/// Which medium of the request a span of soft tokens is: the image or the recording of that index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Image(usize),
    Audio(usize),
}

/// The soft tokens of one medium in a prompt: where they start, how many, which image or recording of the request.
struct Span {
    start: usize,
    len: usize,
    kind: Kind,
    /// The RoPE positions the medium takes: `len`, but `max(rows, columns)` of a Qwen image's merged grid (its soft
    /// tokens turn by `(t, h, w)`, `get_rope_index`); the text after it is shifted back by the difference
    /// ([`Backend::set_rope_shift`]).
    rope: usize,
}

/// The RoPE shift of the text at `p`: the positions the media ending at or before `p` saved.
fn rope_shift_at(p: usize, spans: &[Span]) -> usize {
    spans.iter().filter(|s| s.start + s.len <= p).map(|s| s.len - s.rope).sum()
}

/// The token the server keeps for the soft token `i` of an image or a recording whose pixels or samples hash to `digest`:
/// above every token of a vocabulary (bit 31 set), different from one medium to the next.
fn media_key(digest: u64, i: usize) -> u32 {
    let mut z = digest ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    0x8000_0000 | (((z ^ (z >> 31)) as u32) & 0x7fff_ffff)
}

/// `p`, or the start of the image (or recording) it falls inside: a prefix reused ends before it or after it.
fn outside_images(p: usize, spans: &[Span]) -> usize {
    spans.iter().find(|s| s.start < p && p < s.start + s.len).map_or(p, |s| s.start)
}

/// Where a prefix of `p` tokens is reused from: cut to a multiple of `align` counted from the end of the last image before
/// it (the text after an image is fed from there the first time, so its blocks start on the same tiles), never inside an
/// image. Counted from 0, the cut fell inside the image whenever it ended past a multiple of `align` (the G5500's Radeon,
/// `sdpa.qt=2`, `align` 32): the whole image went through the tower again.
fn reuse_point(p: usize, align: usize, spans: &[Span]) -> usize {
    let seg = spans.iter().map(|s| s.start + s.len).filter(|&end| end <= p).max().unwrap_or(0);
    outside_images(p - (p - seg) % align, spans)
}

/// Each `<|image|>` placeholder of `ids` replaced by its image's group (`<|image>`, a key per soft token, `<image|>`), each
/// `<|audio|>` placeholder by its recording's (`<|audio>`, a key per soft token, `<audio|>`), the groups' tokens
/// (`image_tokens`, `audio_tokens`) the tokenizer's: the tokens and where the soft tokens of each medium are. Qwen's
/// template writes the image's opening and closing tokens itself (`<|vision_start|><|image_pad|><|vision_end|>`): its
/// `<|image_pad|>` is replaced by the keys alone (`image_tokens` without the two). `image_count`: the soft tokens of an
/// image and the RoPE positions they take.
fn expand_media(ids: Vec<u32>, image_tokens: Option<(Option<u32>, u32, Option<u32>)>, images: &[Image], image_count: &dyn Fn(&Image) -> Result<(usize, usize), String>, audio_tokens: Option<(u32, u32, u32)>, recordings: &[Recording], a: Option<Audio>) -> Result<(Vec<u32>, Vec<Span>), String> {
    let img = if images.is_empty() { None } else { Some(image_tokens.ok_or("the tokenizer has no <|image|> token")?) };
    let aud = if recordings.is_empty() { None } else { Some(audio_tokens.ok_or("the tokenizer has no <|audio|> token")?) };
    let count = |p: Option<u32>| p.map_or(0, |p| ids.iter().filter(|&&x| x == p).count());
    if count(img.map(|t| t.1)) != images.len() {
        return Err(format!("{} images for {} <|image|> placeholders in the prompt", images.len(), count(img.map(|t| t.1))));
    }
    if count(aud.map(|t| t.1)) != recordings.len() {
        return Err(format!("{} recordings for {} <|audio|> placeholders in the prompt", recordings.len(), count(aud.map(|t| t.1))));
    }
    let (mut out, mut spans) = (Vec::with_capacity(ids.len()), Vec::new());
    let (mut ni, mut na) = (0, 0);
    for t in ids {
        let (open, close, soft, rope, digest, kind) = match (img, aud) {
            (Some((boi, p, eoi)), _) if t == p => {
                let im = &images[ni];
                let (soft, rope) = image_count(im).map_err(|e| format!("image {ni}: {e}"))?;
                ni += 1;
                (boi, eoi, soft, rope, im.digest, Kind::Image(ni - 1))
            }
            (_, Some((boa, p, eoa))) if t == p => {
                let r = &recordings[na];
                let soft = a.ok_or("no audio tower")?.soft_tokens(r.wave.len());
                na += 1;
                (Some(boa), Some(eoa), soft, soft, r.digest, Kind::Audio(na - 1))
            }
            _ => {
                out.push(t);
                continue;
            }
        };
        out.extend(open);
        spans.push(Span { start: out.len(), len: soft, kind, rope });
        out.extend((0..soft).map(|i| media_key(digest, i)));
        out.extend(close);
    }
    Ok((out, spans))
}

/// A pin of the engine ([`Backend::pin`]): the tokens of the stable prefix it holds (empty: free), when it last served.
#[derive(Default)]
struct PinState {
    tokens: Vec<u32>,
    used: u64,
}

/// The pin a request of tokens `ids` starts from: the longest one `ids` extends (a token at least left to feed), when it
/// gives more than `have` (what the live state or a snapshot gives).
fn pin_to_take(pins: &[PinState], ids: &[u32], have: usize) -> Option<usize> {
    let fits = |t: &[u32]| !t.is_empty() && t.len() < ids.len() && ids.starts_with(t);
    pins.iter().enumerate().filter(|(_, p)| fits(&p.tokens) && p.tokens.len() > have).max_by_key(|(_, p)| p.tokens.len()).map(|(i, _)| i)
}

/// Where the stable prefix of a chat template that opens each message with `turn_start` (Qwen's `<|im_start|>`) ends: at
/// the opening of the message after its first `blocks` ones (the system messages, the tools in the first), when that is
/// at least [`PREFIX_MIN`] tokens and leaves a token to feed. Qwen's template refuses to render the system alone (« No
/// user query found in messages »), so the prefix is found in the request's own tokens.
fn turn_cut(ids: &[u32], turn_start: u32, blocks: usize) -> Option<usize> {
    if blocks == 0 {
        return None;
    }
    let p = ids.iter().enumerate().filter(|(_, &t)| t == turn_start).nth(blocks).map(|(i, _)| i)?;
    (p >= PREFIX_MIN && p < ids.len()).then_some(p)
}

/// The pin a new stable prefix takes: a free one, else the one used least recently.
fn pin_to_replace(pins: &[PinState]) -> usize {
    pins.iter().enumerate().min_by_key(|(_, p)| (!p.tokens.is_empty(), p.used)).map(|(i, _)| i).unwrap_or(0)
}

/// A lane of the engine: the tokens whose K/V its cache holds, position by position, and when it last served.
#[derive(Default)]
struct LaneState {
    kv: Vec<u32>,
    used: u64,
}

/// What a worker is given besides its engine.
pub struct WorkerOptions {
    pub log_dir: Option<PathBuf>,
    /// `--keep-warm SECS`: after this long without a request, [`Backend::keep_warm`], so that the system does not evict the
    /// buffers of a server that idles (on a laptop's Arc 140V, Windows empties the idle server's working set, and its first
    /// request after ten minutes blocked the GPU up to the TDR).
    pub keep_warm: Option<std::time::Duration>,
    /// `--prefix-cache DIR`: the K/V of the stable prefixes on disk.
    pub prefix: Option<PrefixCache>,
    /// `--presence-penalty`: the presence penalty of a request that sends none (llama-server's flag).
    pub presence_default: f32,
    /// `--repetition`: the rule that stops a generation going round in circles, or `None`.
    pub repetition: Option<RepetitionGuard>,
    /// `--image-tokens`: the budget of an image for a request without `image_max_tokens` (`None`: 280 for Gemma 4, its
    /// own for an engine that counts its soft tokens itself).
    pub image_tokens: Option<usize>,
    /// The `system_fingerprint` of the answers: the engine's crate.
    pub fingerprint: &'static str,
    /// Tokens never generated: `suppress_tokens` of the model's `generation_config.json` (Gemma 4 12B: `<audio|>`, `<image|>`).
    pub suppress: Vec<u32>,
}

pub struct Worker<B: Backend> {
    pub engine: B,
    pub tokenizer: Arc<Tokenizer>,
    pub template: Arc<Template>,
    pub dialect: Dialect,
    pub model: String,
    o: WorkerOptions,
    /// The tokens whose state the engine holds, in order.
    history: Vec<u32>,
    /// The tokens of the state the engine keeps aside (`--side-slot`), when it keeps one: a request that shares a longer
    /// prefix with it than with the live state swaps the two; a request that would discard most of the live state saves it
    /// first. an agent client's period agent and its conversation thus each keep their prefix.
    aside: Vec<u32>,
    /// A state that cannot be cut back: its snapshots, the engine's lanes, a clock for the least recently used.
    snaps: Vec<Snap>,
    lanes: Vec<LaneState>,
    /// The stable prefixes (tools and system) kept apart from the lanes ([`Backend::pin_slots`]): a lane given to another
    /// conversation (a sorting pass, the title) takes their snapshots with it, not these.
    pins: Vec<PinState>,
    clock: u64,
    /// The token that opens a message (Qwen's `<|im_start|>`): where the snapshots of a prompt are taken.
    turn_start: Option<u32>,
    /// Gemma 4's `<|image>`, `<|image|>` and `<image|>`, when the tokenizer has them.
    image_tokens: Option<(Option<u32>, u32, Option<u32>)>,
    /// Gemma 4's `<|audio>`, `<|audio|>` and `<audio|>`, when the tokenizer has them.
    audio_tokens: Option<(u32, u32, u32)>,
    /// Qwen3-Reranker: the pair in its prompt ([`crate::qwen3::Reranker::prompt`]) instead of the tokenizer's.
    pub reranker: Option<crate::qwen3::Reranker>,
    /// A late-interaction reranker (ColBERT): the query and the documents encoded apart, the score MaxSim.
    pub colbert: Option<crate::colbert::ColBert>,
    /// A d1 decision model (LiquidAI's d1-omni): `/v1/decide`'s questions made sequences, the head's logits made answers.
    pub decider: Option<crate::decide::Decider>,
    /// The tokens made of digits ([`digit_mask`]), read from the vocabulary at the first generation that watches.
    digits: Option<Arc<[bool]>>,
    /// Qwen3-VL-Embedding: its default instruction, each input of `/v1/embeddings` put in its chat template
    /// ([`crate::qwen3::vl_prompt`]).
    pub embed_instruction: Option<String>,
    /// The texts of the vocabulary's tokens, for the constraint of the tool calls: made at the first request with tools.
    vocab: Option<Arc<Vocab>>,
}

/// One answer's draws: the sampler, the constraint of its tool calls, its parser, the tokens drawn, the text held back
/// while it may still be a call written in text.
struct Gen<'c> {
    sampler: Sampler,
    cons: Option<Constraint<'c>>,
    parser: Parser,
    produced: Vec<u32>,
    held: Vec<Piece>,
    /// The index in `produced` where the answer (or what follows its last call) starts, its thinking left out.
    lead_at: usize,
    /// Whether the start of the answer was found to be text (or a call): no more looking until the next one.
    decided: bool,
    can_switch: bool,
    presence: f32,
    frequency: f32,
    /// `repetition_penalty` (1: none) and the tokens seen so far, each once (the prompt's, then the answer's as they come).
    repeat: f32,
    seen: Vec<u32>,
    seen_set: std::collections::HashSet<u32>,
    /// `ignore_eos`: the end-of-generation tokens masked, at every step (`true`: a draw that is not the argmax) or only
    /// when the best token is one of them.
    ignore_eos: Option<(Vec<u32>, bool)>,
    /// `think_*`: the id of `</think>` and the request's own sampling, taken up once that token is drawn (the sampler
    /// draws with the `think_*` knobs until then). `None`: one sampling for the whole answer.
    think: Option<(u32, Sampling)>,
}

/// The request's `chat_template_kwargs` for the template, and whether the answer thinks. Given as they are (`enable_thinking`,
/// Qwen4's `reasoning_effort` and `preserve_thinking`…); without `enable_thinking` nor `reasoning_effort`, `enable_thinking`
/// is the family's default, as before. `enable_thinking` is never added when `reasoning_effort` is given (Qwen4's template
/// refuses `enable_thinking: true` with `off`, and `false` with another effort), except for a template that knows no
/// `reasoning_effort` (Qwen3.6's): there `off` is `enable_thinking: false` and every other effort `true`, so that one client
/// serves both. The answer thinks by `enable_thinking` when given, else by `reasoning_effort != "off"`, else by the default.
pub fn template_kwargs(body: &Value, family: herbert_chat::Family, source: &str) -> (Value, bool) {
    let mut kw = body.get("chat_template_kwargs").and_then(Value::as_object).cloned().unwrap_or_default();
    let default = family.thinks_by_default();
    let enable = kw.get("enable_thinking").and_then(Value::as_bool);
    let effort = kw.get("reasoning_effort").and_then(Value::as_str).map(str::to_string);
    match (&effort, enable) {
        (None, None) => {
            kw.insert("enable_thinking".into(), json!(default));
        }
        (Some(e), None) if !source.contains("reasoning_effort") => {
            kw.insert("enable_thinking".into(), json!(e != "off"));
        }
        _ => {}
    }
    let thinking = enable.unwrap_or_else(|| effort.as_deref().map_or(default, |e| e != "off"));
    (Value::Object(kw), thinking)
}

/// `think_temperature`, `think_top_p`, `think_top_k`, `think_min_p` (herbert's): the sampling inside `<think>`, each one
/// absent the request's own, the same seed. `None` when none is given.
fn think_sampling(body: &Value, s: Sampling) -> Option<Sampling> {
    let given = ["think_temperature", "think_top_p", "think_top_k", "think_min_p"].iter().any(|k| body.get(*k).is_some_and(|v| !v.is_null()));
    given.then(|| Sampling {
        temperature: body["think_temperature"].as_f64().map_or(s.temperature, |v| v as f32),
        top_k: body["think_top_k"].as_u64().map_or(s.top_k, |v| v as usize),
        top_p: body["think_top_p"].as_f64().map_or(s.top_p, |v| v as f32),
        min_p: body["think_min_p"].as_f64().map_or(s.min_p, |v| v as f32),
        seed: s.seed,
    })
}

/// Whether the prompt ends inside an open `<think>` (the test of herbert-chat's `Parser::after_prompt`).
fn inside_think(ids: &[u32], open: u32, close: u32) -> bool {
    let tail = &ids[ids.len().saturating_sub(8)..];
    tail.iter().rposition(|&t| t == open).is_some_and(|o| !tail[o..].contains(&close))
}

/// After a token drawn: `</think>` drawn with `think_*` given, the request's own sampling from the next token on (the same
/// generator state, [`Sampler::retune`]).
fn after_draw(sampler: &mut Sampler, think: &mut Option<(u32, Sampling)>, t: u32) {
    if let Some((close, answer)) = *think {
        if t == close {
            sampler.retune(answer);
            *think = None;
        }
    }
}

fn round6(v: f32) -> f64 {
    (v as f64 * 1e6).round() / 1e6
}

impl Gen<'_> {
    /// The next token: drawn from the logits masked by the constraint, when the step is constrained.
    fn pick(&mut self, argmax: u32, logits: &[u16]) -> u32 {
        // `ignore_eos` first: the stops at −∞, the constraint then masks what is left.
        let unstopped;
        let (argmax, logits) = match &self.ignore_eos {
            Some((stops, always)) if *always || stops.contains(&argmax) => {
                unstopped = without_stops(logits, stops);
                (unstopped.0, &unstopped.1[..])
            }
            _ => (argmax, logits),
        };
        let recent = &self.produced[self.produced.len().saturating_sub(PENALTY_LAST_N)..];
        let (p, f, r) = (self.presence, self.frequency, self.repeat);
        let seen = &self.seen;
        let t = match self.cons.as_ref() {
            None => self.sampler.pick_with(argmax, logits, recent, p, f, r, seen),
            Some(c) => {
                let draw = |s: &mut Sampler, m: Option<(u32, Vec<u16>)>| match m {
                    Some((best, m)) => {
                        let t = s.pick_with(best, &m, recent, p, f, r, seen);
                        // A draw that lands past the last token kept by rounding: the best one.
                        if Constraint::masked_out(&m, t) { best } else { t }
                    }
                    None => s.pick_with(argmax, logits, recent, p, f, r, seen),
                };
                let t = draw(&mut self.sampler, c.mask(logits));
                if c.redraw(t) { draw(&mut self.sampler, c.mask_always(logits)) } else { t }
            }
        };
        if self.repeat != 1.0 && self.seen_set.insert(t) {
            self.seen.push(t);
        }
        after_draw(&mut self.sampler, &mut self.think, t);
        t
    }

    /// A token drawn (not a stop): the pieces of the answer to send now, and whether the answer is a call written in text
    /// to take back.
    fn take(&mut self, tok: &Tokenizer, t: u32) -> (Vec<Piece>, bool) {
        let pieces = self.parser.push(tok, t);
        let Some(c) = self.cons.as_mut() else { return (pieces, false) };
        c.push(t);
        if c.phase == Phase::Lead && c.content.is_empty() {
            self.lead_at = self.produced.len();
            self.decided = false;
        }
        if !self.can_switch || self.decided {
            return (pieces, false);
        }
        match c.look() {
            Look::Maybe => {
                self.held.extend(pieces);
                (Vec::new(), false)
            }
            Look::Yes => {
                self.decided = true;
                (Vec::new(), true)
            }
            Look::No => {
                self.decided = true;
                let mut out = std::mem::take(&mut self.held);
                out.extend(pieces);
                (out, false)
            }
        }
    }
}

/// Where the `k`-th piece of a prefill of `a..b` starts (the tokens fed when the engine asks before it), pieces of `rows`
/// tokens from `a`; `a` when the engine does not say how long its pieces are (`rows` 0).
fn piece_start(a: usize, b: usize, rows: usize, k: usize) -> usize {
    if rows == 0 { a } else { a.saturating_add(k.saturating_mul(rows)).min(b) }
}

/// llama-server's `prompt_progress` (a streamed request with `return_progress: true`): `total` the prompt's tokens,
/// `cache` those reused (the first count reported: the position the request's first prefill starts from), `processed`
/// those in the state (`cache` included), `time_ms` since the prompt's start. One count goes out once.
struct Progress {
    total: usize,
    cache: Option<usize>,
    last: Option<usize>,
}

impl Progress {
    fn new(total: usize) -> Progress {
        Progress { total, cache: None, last: None }
    }

    /// The object at `processed` tokens, `None` when that count already went out.
    fn at(&mut self, processed: usize, time_ms: f64) -> Option<Value> {
        let cache = *self.cache.get_or_insert(processed);
        if self.last == Some(processed) {
            return None;
        }
        self.last = Some(processed);
        Some(json!({ "total": self.total, "cache": cache, "processed": processed, "time_ms": time_ms }))
    }
}

/// A chunk of a streamed answer that carries the prompt's progress: an empty assistant delta, as llama-server sends it
/// (b122: `{"role": "assistant", "content": null}`).
fn progress_chunk(id: u64, created: u64, model: &str, fingerprint: &str, progress: Value) -> Value {
    json!({
        "id": format!("chatcmpl-herbert-{id}"), "object": "chat.completion.chunk", "created": created, "model": model, "system_fingerprint": fingerprint,
        "choices": [{ "index": 0, "delta": { "role": "assistant", "content": null }, "finish_reason": null }],
        "prompt_progress": progress,
    })
}

/// Fewer shared tokens than this are not worth a copy of the state.
const SIDE_MARGIN: usize = 64;

/// The fewest tokens of a stable prefix worth a file.
const PREFIX_MIN: usize = 64;

/// llama-server's `ignore_eos`: the logits with every end-of-generation token at −∞, and their greatest token, so that the
/// sampler picks the next best token instead of stopping.
fn without_stops(logits: &[u16], stops: &[u32]) -> (u32, Vec<u16>) {
    let mut l = logits.to_vec();
    let ninf = herbert_chat::half16::from_f32(f32::NEG_INFINITY);
    for &s in stops {
        if let Some(v) = l.get_mut(s as usize) {
            *v = ninf;
        }
    }
    let best = l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &v)| {
        let f = herbert_chat::half16::to_f32(v);
        if f > b.1 { (i, f) } else { b }
    });
    (best.0 as u32, l)
}

fn unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// The exit status of the server once the device is lost.
pub const DEVICE_LOST_EXIT: i32 = 3;

/// Whether a request's error comes from a lost device: the engine says so, or the error's message names it (Vulkan's
/// `ERROR_DEVICE_LOST`).
pub fn lost_device(engine_says: bool, body: &Value) -> bool {
    engine_says || body.pointer("/error/message").and_then(Value::as_str).is_some_and(|m| m.contains("DEVICE_LOST"))
}

/// The tokens a reranker reads for (`query`, `doc`): by default the tokenizer's pair (`<s> query </s></s> doc </s>`, the
/// cross-encoders'); a reranker that reads a prompt (Qwen3-Reranker) gets its own form here.
fn rerank_tokens(tok: &Tokenizer, reranker: Option<&crate::qwen3::Reranker>, query: &str, doc: &str) -> Result<Vec<u32>, String> {
    if let Some(r) = reranker {
        return r.prompt(tok, query, doc);
    }
    let e = tok.encode((query, doc), true).map_err(|e| format!("tokenizer: {e}"))?;
    Ok(e.get_ids().to_vec())
}

/// `f(0..n)` in order, spread over the host's threads when there are several inputs: the tokenizer of a request's inputs
/// (each `encode` on one thread, the inputs side by side).
fn map_threads<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get()).min(n.div_ceil(4));
    if threads <= 1 {
        return (0..n).map(f).collect();
    }
    let per = n.div_ceil(threads);
    let f = &f;
    std::thread::scope(|s| {
        let parts: Vec<_> = (0..n).step_by(per).map(|a| s.spawn(move || (a..(a + per).min(n)).map(f).collect::<Vec<T>>())).collect();
        parts.into_iter().flat_map(|p| p.join().expect("a tokenizer thread")).collect()
    })
}

pub fn error_body(code: u16, kind: &str, message: &str) -> Value {
    json!({ "error": { "code": code, "message": message, "type": kind } })
}

impl<B: Backend> Worker<B> {
    pub fn new(engine: B, tokenizer: Arc<Tokenizer>, template: Arc<Template>, dialect: Dialect, model: String, o: WorkerOptions) -> Worker<B> {
        let lanes = (0..engine.lanes()).map(|_| LaneState::default()).collect();
        let pins = (0..engine.pin_slots()).map(|_| PinState::default()).collect();
        let turn_start = tokenizer.token_to_id("<|im_start|>");
        let image_tokens = match (tokenizer.token_to_id("<|image>"), tokenizer.token_to_id("<|image|>"), tokenizer.token_to_id("<image|>")) {
            (Some(boi), Some(img), Some(eoi)) => Some((Some(boi), img, Some(eoi))),
            // LFM3-VL: `<|vision_start|><|image|><|vision_end|>` written by the template, the placeholder alone replaced.
            (None, Some(img), None) if tokenizer.token_to_id("<|vision_start|>").is_some() => Some((None, img, None)),
            // Qwen: the template writes `<|vision_start|>` and `<|vision_end|>` around the placeholder.
            _ => tokenizer.token_to_id("<|image_pad|>").map(|pad| (None, pad, None)),
        };
        let audio_tokens = match (tokenizer.token_to_id("<|audio>"), tokenizer.token_to_id("<|audio|>"), tokenizer.token_to_id("<audio|>")) {
            (Some(boa), Some(aud), Some(eoa)) => Some((boa, aud, eoa)),
            _ => None,
        };
        Worker { engine, tokenizer, template, dialect, model, o, history: Vec::new(), aside: Vec::new(), snaps: Vec::new(), lanes, pins, clock: 0, turn_start, image_tokens, audio_tokens, reranker: None, colbert: None, decider: None, digits: None, embed_instruction: None, vocab: None }
    }

    pub fn run(mut self, rx: std::sync::mpsc::Receiver<Job>) {
        if let Some(pc) = &self.o.prefix {
            let t = Instant::now();
            match pc.newest() {
                Some((tokens, kv, path)) => match self.engine.kv_load(tokens.len(), &kv) {
                    Ok(()) => {
                        eprintln!(
                            "[prefix-cache] {} tokens ({:.1} MiB) loaded from {} at start in {:.0} ms",
                            tokens.len(),
                            kv.len() as f64 / (1u64 << 20) as f64,
                            path.display(),
                            t.elapsed().as_secs_f64() * 1e3
                        );
                        self.history = tokens;
                    }
                    Err(e) => {
                        eprintln!("[prefix-cache] {}: {e}: not loaded", path.display());
                        let _ = self.engine.reset();
                    }
                },
                None => eprintln!("[prefix-cache] {}: no file of this executable, device, model and tuning yet", pc.dir().display()),
            }
        }
        eprintln!("[serve] worker ready · {} · capacity {}", self.dialect.describe(), self.engine.capacity());
        if self.engine.snapshot_slots() > 0 {
            eprintln!("[serve] {} lanes · {} snapshots of {:.1} MiB", self.engine.lanes(), self.engine.snapshot_slots(), self.engine.snapshot_bytes() as f64 / (1u64 << 20) as f64);
        }
        let mut warm_steps = 0u64;
        loop {
            let job = match self.o.keep_warm {
                Some(d) => match rx.recv_timeout(d) {
                    Ok(job) => job,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        warm_steps += 1;
                        let (pos, t) = (self.engine.pos(), Instant::now());
                        match self.engine.keep_warm() {
                            Ok(Some((step, rows, block))) => eprintln!(
                                "[keep-warm] step {warm_steps} at position {pos}: {:.1} ms (one token {:.1} ms, a block of {} rows {:.1} ms)",
                                t.elapsed().as_secs_f64() * 1e3,
                                step * 1e3,
                                rows,
                                block * 1e3
                            ),
                            Ok(None) => eprintln!("[keep-warm] step {warm_steps} at position {pos}: skipped, the context is full"),
                            Err(e) => {
                                eprintln!("[keep-warm] step {warm_steps} at position {pos} failed after {:.1} ms: {e}", t.elapsed().as_secs_f64() * 1e3);
                                if self.engine.device_lost() || e.contains("DEVICE_LOST") {
                                    Self::exit_lost();
                                }
                            }
                        }
                        continue;
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                },
                None => match rx.recv() {
                    Ok(job) => job,
                    Err(_) => break,
                },
            };
            let (id, tx) = (job.id, job.tx.clone());
            if let Err((code, body)) = self.answer(job) {
                eprintln!("[req {id}] error {code}: {body}");
                let lost = lost_device(self.engine.device_lost(), &body);
                let _ = tx.blocking_send(Out::Error(code, body));
                if lost {
                    Self::exit_lost();
                }
                if code >= 500 {
                    // A failed call may leave the state other than the tokens say (the CPU engine refuses to go on before a
                    // reset): the next request starts from an empty conversation.
                    if let Err(e) = self.engine.reset() {
                        eprintln!("[req {id}] reset after the error: {e}");
                    }
                    self.history.clear();
                }
            }
        }
    }

    /// Every later submission would fail as well (500 to every request): exit, so that the service that started the server
    /// (a service manager, Windows' scheduled task, systemd) starts it again; the error sent before has a moment to go out.
    fn exit_lost() -> ! {
        eprintln!("[serve] the device is lost (ERROR_DEVICE_LOST): exiting with status {DEVICE_LOST_EXIT}");
        std::thread::sleep(std::time::Duration::from_millis(500));
        std::process::exit(DEVICE_LOST_EXIT);
    }

    fn log_file(&self, id: u64, name: &str, data: &[u8]) {
        if let Some(d) = &self.o.log_dir {
            let _ = std::fs::write(d.join(format!("req-{id:05}.{name}")), data);
        }
    }

    /// The tokens of the request's stable prefix: the template over its leading system messages and its tools alone, when
    /// they begin the request's tokens (at least [`PREFIX_MIN`] of them, the last prompt token not among them), cut to a
    /// multiple of [`Backend::block_align`].
    fn stable_prefix(&self, messages: &Value, tools: Option<&Value>, kwargs: &Value, ids: &[u32]) -> Option<usize> {
        let system: Vec<Value> = messages.as_array()?.iter().take_while(|m| matches!(m["role"].as_str(), Some("system" | "developer"))).cloned().collect();
        let text = self.template.render_kwargs(&Value::Array(system), tools, kwargs, false).ok()?;
        let p = self.tokenizer.encode(text.as_str(), false).ok()?.get_ids().to_vec();
        let n = p.len() - p.len() % self.engine.block_align();
        (n >= PREFIX_MIN && p.len() < ids.len() && ids.starts_with(&p)).then_some(n)
    }

    /// `ids[from..to]` fed: the text by the engine's prefill blocks, each image or recording whole through its tower. The
    /// greedy token of the last token when it is text (0 after a medium), `None` when `stop` said so (the state then holds
    /// what was fed). `stop` gets the tokens of `ids` fed when it is asked (before each piece of the engine's prefill,
    /// [`Backend::prefill_piece`], and before each medium): the prompt's progress.
    #[allow(clippy::too_many_arguments)]
    /// `budget`: the soft tokens of an image at most (the processor's `max_soft_tokens`).
    fn feed(engine: &mut B, ids: &[u32], from: usize, to: usize, spans: &[Span], images: &[Image], budget: usize, recordings: &[Recording], stop: &mut dyn FnMut(usize) -> bool) -> Result<Option<u32>, String> {
        let rows = engine.prefill_piece();
        let text = |engine: &mut B, a: usize, b: usize, stop: &mut dyn FnMut(usize) -> bool| {
            let mut k = 0;
            engine.prefill_until(&ids[a..b], &mut || {
                let fed = piece_start(a, b, rows, k);
                k += 1;
                stop(fed)
            })
        };
        let (mut at, mut last) = (from, Some(0));
        for s in spans.iter().filter(|s| s.start + s.len > from && s.start < to) {
            if s.start < from || s.start + s.len > to {
                return Err(format!("the medium at positions {}..{} is cut by {from}..{to}", s.start, s.start + s.len));
            }
            if at < s.start {
                engine.set_rope_shift(rope_shift_at(at, spans))?;
                last = text(engine, at, s.start, stop)?;
                if last.is_none() {
                    return Ok(None);
                }
            }
            if stop(s.start) {
                return Ok(None);
            }
            engine.set_rope_shift(rope_shift_at(s.start, spans))?;
            match s.kind {
                Kind::Image(i) => {
                    let im = &images[i];
                    engine.prefill_image_at(&im.rgb, im.h, im.w, s.len, budget)?;
                }
                Kind::Audio(i) => engine.prefill_audio(&recordings[i].wave, s.len)?,
            }
            (at, last) = (s.start + s.len, Some(0));
        }
        // The text after the last medium, and the tokens generated after it, turn by its shift.
        engine.set_rope_shift(rope_shift_at(at, spans))?;
        if at < to {
            last = text(engine, at, to, stop)?;
        }
        Ok(last)
    }

    /// The engine's state given to an embedding or a rerank, then an empty conversation: what the cache held is gone.
    fn after_one_shot(&mut self) {
        if let Err(e) = self.engine.reset() {
            eprintln!("[serve] reset after an embedding or a rerank: {e}");
        }
        self.history.clear();
    }

    /// OpenAI's `/v1/embeddings`: `input` a string or an array of strings, each embedded apart ([`Backend::embed`]), cut to
    /// `dimensions` when asked (Matryoshka models: the first components) and normalized to length 1. The prefixes a model
    /// wants (EmbeddingGemma's `task: search result | query: `, Qwen3-Embedding's instruction) are the client's.
    /// Qwen3-VL-Embedding's instruction is the request's `instruction` (a string; the template's default without it), set
    /// in the system message of its chat template around each input ([`crate::qwen3::vl_prompt`]); another model refuses
    /// `instruction`.
    ///
    /// A model that takes media ([`Backend::embed_media_kinds`], EmbeddingGemma 2) takes an input as an array of the chats'
    /// content parts too (see [`embedding_inputs`]): its text parts joined, each image or recording at the place of its part
    /// (a `<|image|>` or `<|audio|>` placeholder), unless the text writes the placeholders itself (they are then taken in
    /// order), as the model's chat template does.
    fn embeddings(&mut self, job: Job) -> std::result::Result<(), (u16, Value)> {
        let (id, body, tx) = (job.id, job.body, job.tx);
        let bad = |m: String| (400u16, error_body(400, "invalid_request_error", &m));
        let internal = |m: String| (500u16, error_body(500, "server_error", &m));
        let Some(dim) = self.engine.embedding_dim() else { return Err(bad(format!("{}: this model gives no embedding", self.model))) };
        let mut inputs = embedding_inputs(&body["input"], self.engine.embed_media_kinds()).map_err(bad)?;
        match (&body["instruction"], &self.embed_instruction) {
            (Value::Null, None) => {}
            (Value::String(_), None) => return Err(bad(format!("instruction: {} takes no instruction (put it in the input)", self.model))),
            (Value::Null, Some(d)) => inputs.iter_mut().for_each(|x| x.text = crate::qwen3::vl_prompt(d, &x.text)),
            (Value::String(i), Some(d)) => {
                let i = if i.trim().is_empty() { d.as_str() } else { i.as_str() };
                inputs.iter_mut().for_each(|x| x.text = crate::qwen3::vl_prompt(i, &x.text));
            }
            (v, _) => return Err(bad(format!("instruction: a string, not {v}"))),
        }
        let keep = match body["dimensions"].as_u64() {
            None => dim,
            Some(d) if d as usize >= 1 && d as usize <= dim => d as usize,
            Some(d) => return Err(bad(format!("dimensions {d}: between 1 and {dim}"))),
        };
        let t = Instant::now();
        let (mut data, mut tokens) = (Vec::with_capacity(inputs.len()), 0usize);
        let unit = |mut v: Vec<f32>| {
            v.truncate(keep);
            let norm = v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
            if norm > 0.0 {
                v.iter_mut().for_each(|x| *x = (*x as f64 / norm) as f32);
            }
            v
        };
        let text_only = inputs.iter().all(|x| x.media.is_empty());
        let (mut t_tok, mut t_eng) = (0.0, 0.0);
        if text_only {
            // Text only: every input tokenized, then all given to the engine at once (`Backend::embed_batch`).
            let mut all = Vec::with_capacity(inputs.len());
            let tok = &self.tokenizer;
            let encoded = map_threads(inputs.len(), |i| tok.encode(inputs[i].text.as_str(), true).map(|e| e.get_ids().to_vec()));
            for (i, ids) in encoded.into_iter().enumerate() {
                let ids = ids.map_err(|e| internal(format!("tokenizer: {e}")))?;
                if ids.is_empty() || ids.len() > self.engine.capacity() {
                    return Err(bad(format!("input {i}: {} tokens, the context holds {}", ids.len(), self.engine.capacity())));
                }
                tokens += ids.len();
                all.push(ids);
            }
            let refs: Vec<&[u32]> = all.iter().map(Vec::as_slice).collect();
            t_tok = t.elapsed().as_secs_f64();
            let r = self.engine.embed_batch(&refs);
            t_eng = t.elapsed().as_secs_f64() - t_tok;
            self.after_one_shot();
            for (i, v) in r.map_err(internal)?.into_iter().enumerate() {
                data.push(json!({ "object": "embedding", "index": i, "embedding": short_f32s(&unit(v)) }));
            }
        }
        for (i, input) in inputs.iter().enumerate().filter(|_| !text_only) {
            let ids = self.tokenizer.encode(input.text.as_str(), true).map_err(|e| internal(format!("tokenizer: {e}")))?.get_ids().to_vec();
            if ids.is_empty() || ids.len() > self.engine.capacity() {
                self.after_one_shot();
                return Err(bad(format!("input {i}: {} tokens, the context holds {}", ids.len(), self.engine.capacity())));
            }
            tokens += ids.len();
            let media: Vec<crate::backend::Medium> = input.media.iter().map(|m| match m {
                InputMedium::Image(im) => crate::backend::Medium::Image(im),
                InputMedium::Audio(a) => crate::backend::Medium::Audio(a),
            }).collect();
            let r = self.engine.embed_media(&ids, &media);
            self.after_one_shot();
            let v = r.map_err(|e| if input.media.is_empty() { internal(e) } else { bad(format!("input {i}: {e}")) })?;
            data.push(json!({ "object": "embedding", "index": i, "embedding": short_f32s(&unit(v)) }));
        }
        let n_media: usize = inputs.iter().map(|x| x.media.len()).sum();
        let times = if text_only { format!(" (tokenizer {:.3} s, engine {:.3} s)", t_tok, t_eng) } else { String::new() };
        eprintln!("[req {id}] embeddings: {} inputs ({n_media} media), {tokens} tokens, {keep} of {dim} dimensions, {:.3} s{times}", inputs.len(), t.elapsed().as_secs_f64());
        let answer = json!({ "object": "list", "data": data, "model": self.model, "usage": { "prompt_tokens": tokens, "total_tokens": tokens } });
        let _ = tx.blocking_send(Out::Message(answer));
        Ok(())
    }

    /// llama-server's `/v1/rerank` (Jina's shape): `query`, `documents` (strings), `top_n`; the documents by relevance
    /// ([`Backend::score`]), highest first.
    fn rerank(&mut self, job: Job) -> std::result::Result<(), (u16, Value)> {
        let (id, body, tx) = (job.id, job.body, job.tx);
        let bad = |m: String| (400u16, error_body(400, "invalid_request_error", &m));
        let internal = |m: String| (500u16, error_body(500, "server_error", &m));
        let query = body["query"].as_str().ok_or_else(|| bad("query is required".into()))?.to_string();
        let docs: Vec<String> = match body["documents"].as_array() {
            Some(a) if !a.is_empty() && a.iter().all(Value::is_string) => a.iter().map(|v| v.as_str().unwrap_or_default().to_string()).collect(),
            _ => return Err(bad("documents must be a non-empty array of strings".into())),
        };
        let top_n = body["top_n"].as_u64().map_or(docs.len(), |n| (n as usize).min(docs.len()));
        if self.colbert.is_some() {
            return self.rerank_late(id, &query, &docs, top_n, tx);
        }
        let t = Instant::now();
        let (mut all, mut tokens) = (Vec::with_capacity(docs.len()), 0usize);
        let (tok, reranker) = (&*self.tokenizer, self.reranker.as_ref());
        let encoded = map_threads(docs.len(), |i| rerank_tokens(tok, reranker, &query, &docs[i]));
        for (i, ids) in encoded.into_iter().enumerate() {
            let ids = ids.map_err(internal)?;
            if ids.len() > self.engine.capacity() {
                return Err(bad(format!("document {i}: {} tokens with the query, the context holds {}", ids.len(), self.engine.capacity())));
            }
            tokens += ids.len();
            all.push(ids);
        }
        // Every pair given to the engine at once (`Backend::score_batch`: one by one unless the engine batches them).
        let refs: Vec<&[u32]> = all.iter().map(Vec::as_slice).collect();
        let t_tok = t.elapsed().as_secs_f64();
        let r = self.engine.score_batch(&refs);
        let t_eng = t.elapsed().as_secs_f64() - t_tok;
        self.after_one_shot();
        let mut scored: Vec<(usize, f32)> = r.map_err(internal)?.into_iter().enumerate().collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        let results: Vec<Value> = scored.iter().take(top_n).map(|(i, s)| json!({ "index": i, "relevance_score": s })).collect();
        eprintln!("[req {id}] rerank: {} documents, {tokens} tokens, {:.3} s (tokenizer {t_tok:.3} s, engine {t_eng:.3} s)", docs.len(), t.elapsed().as_secs_f64());
        let answer = json!({ "model": self.model, "object": "list", "results": results, "usage": { "prompt_tokens": tokens, "total_tokens": tokens } });
        let _ = tx.blocking_send(Out::Message(answer));
        Ok(())
    }

    /// [`Self::rerank`] of a late-interaction model ([`crate::colbert`]): the query once and every document, encoded apart
    /// in one call of the engine ([`Backend::token_vectors`]), each document's score MaxSim against the query, the same
    /// answer as the pair route's.
    fn rerank_late(&mut self, id: u64, query: &str, docs: &[String], top_n: usize, tx: Sender<Out>) -> std::result::Result<(), (u16, Value)> {
        let bad = |m: String| (400u16, error_body(400, "invalid_request_error", &m));
        let internal = |m: String| (500u16, error_body(500, "server_error", &m));
        let cb = self.colbert.as_ref().expect("a late-interaction model");
        let dim = self.engine.token_dim().ok_or_else(|| internal("the engine gives no token vectors".into()))?;
        let t = Instant::now();
        let q = cb.query(query).map_err(internal)?;
        let encoded = map_threads(docs.len(), |i| cb.document(&docs[i]));
        let mut inputs = vec![q];
        for (i, d) in encoded.into_iter().enumerate() {
            let d = d.map_err(internal)?;
            if d.ids.len() > self.engine.capacity() {
                return Err(bad(format!("document {i}: {} tokens, the context holds {}", d.ids.len(), self.engine.capacity())));
            }
            inputs.push(d);
        }
        let tokens: usize = inputs.iter().map(|x| x.ids.len()).sum();
        let refs: Vec<(&[u32], usize)> = inputs.iter().map(|x| (x.ids.as_slice(), x.keys)).collect();
        let t_tok = t.elapsed().as_secs_f64();
        let r = self.engine.token_vectors(&refs);
        let t_eng = t.elapsed().as_secs_f64() - t_tok;
        self.after_one_shot();
        let v = r.map_err(internal)?;
        let mut scored: Vec<(usize, f32)> = (1..v.len()).map(|i| (i - 1, crate::colbert::ColBert::maxsim(&v[0], &v[i], inputs[i].keep.as_deref(), dim))).collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        let results: Vec<Value> = scored.iter().take(top_n).map(|(i, s)| json!({ "index": i, "relevance_score": s })).collect();
        eprintln!("[req {id}] rerank (MaxSim): {} documents, {tokens} tokens, {:.3} s (tokenizer {t_tok:.3} s, engine {t_eng:.3} s)", docs.len(), t.elapsed().as_secs_f64());
        let answer = json!({ "model": self.model, "object": "list", "results": results, "usage": { "prompt_tokens": tokens, "total_tokens": tokens } });
        let _ = tx.blocking_send(Out::Message(answer));
        Ok(())
    }

    /// `/v1/decide`, a d1 decision model's `system_one` ([`crate::decide`]): `state` (a string, or any JSON value written as
    /// Python's `json.dumps` writes it) and `questions` (`{name: {type, instructions, criteria}}`); every question made a
    /// sequence over the state, all of them given to the engine at once ([`Backend::decide_batch`]), each answered as
    /// `prompt.answer` answers it, a noul's `probabilities` `{yes, no}` added. With `"debug": true`, each answer carries its
    /// `ids`, `markers`, raw `logits` and `temperature` too.
    fn decide(&mut self, job: Job) -> std::result::Result<(), (u16, Value)> {
        let (id, body, tx) = (job.id, job.body, job.tx);
        let bad = |m: String| (400u16, error_body(400, "invalid_request_error", &m));
        let internal = |m: String| (500u16, error_body(500, "server_error", &m));
        let Some(d) = self.decider.as_ref() else { return Err(bad("this model does not serve /v1/decide".into())) };
        let questions = match body["questions"].as_object() {
            Some(m) if !m.is_empty() => m,
            _ => return Err(bad("questions must be a non-empty object {name: question}".into())),
        };
        let debug = body["debug"].as_bool().unwrap_or(false);
        let t = Instant::now();
        // The model's positions or the engine's, the fewer.
        let max_len = d.max_length().min(self.engine.capacity());
        let mut qs = Vec::with_capacity(questions.len());
        for (name, q) in questions {
            qs.push((name.clone(), crate::decide::Question::from_value(q).map_err(|e| bad(format!("question {name:?}: {e}")))?));
        }
        let state = d.state_tokens(&body["state"]).map_err(internal)?;
        let mut seqs = Vec::with_capacity(qs.len());
        for (name, q) in &qs {
            seqs.push(d.encode(&state, q, max_len).map_err(|e| bad(format!("question {name:?}: {e}")))?);
        }
        let tokens: usize = seqs.iter().map(|(ids, _)| ids.len()).sum();
        let inputs: Vec<(&[u32], &[usize], usize)> = seqs.iter().zip(&qs).map(|((ids, m), (_, q))| (ids.as_slice(), m.as_slice(), q.kind.qtype())).collect();
        let t_tok = t.elapsed().as_secs_f64();
        let r = self.engine.decide_batch(&inputs);
        let t_eng = t.elapsed().as_secs_f64() - t_tok;
        self.after_one_shot();
        let logits = r.map_err(internal)?;
        if logits.len() != qs.len() {
            return Err(internal(format!("the engine answered {} of {} questions", logits.len(), qs.len())));
        }
        let d = self.decider.as_ref().expect("a d1 model");
        let mut answers = serde_json::Map::new();
        for (((name, q), z), (ids, markers)) in qs.iter().zip(&logits).zip(&seqs) {
            let p = d.probabilities(q, z).map_err(internal)?;
            let mut a = crate::decide::answer(q, &p);
            if debug {
                a["ids"] = json!(ids);
                a["markers"] = json!(markers);
                a["logits"] = json!(z);
                a["temperature"] = json!(d.temperature(q));
            }
            answers.insert(name.clone(), a);
        }
        eprintln!("[req {id}] decide: {} questions, {tokens} tokens (state {}, max {max_len}), {:.3} s (tokenizer {t_tok:.3} s, engine {t_eng:.3} s)", qs.len(), state.len(), t.elapsed().as_secs_f64());
        let answer = json!({ "model": self.model, "answers": answers, "usage": { "input_tokens": tokens, "output_tokens": 0 } });
        let _ = tx.blocking_send(Out::Message(answer));
        Ok(())
    }

    /// The current lane holds the tokens of the state, position by position: what was fed there since the state's
    /// beginning (positions past it written over, or not to be trusted).
    fn sync_lane(&mut self) {
        let l = self.engine.lane();
        self.lanes[l].kv.clone_from(&self.history);
    }

    /// Keep the live state as a snapshot of `history` (an identical one is only touched), the least recently used one
    /// given up when every slot is taken.
    fn snapshot(&mut self) -> Result<(), String> {
        let max = self.engine.snapshot_slots();
        if max == 0 {
            return Ok(());
        }
        self.sync_lane();
        self.clock += 1;
        let lane = self.engine.lane();
        // Snapshots whose lane has since been written over their positions serve no more.
        let lanes = &self.lanes;
        self.snaps.retain(|s| lanes[s.lane].kv.starts_with(&s.tokens));
        if let Some(s) = self.snaps.iter_mut().find(|s| s.lane == lane && s.tokens == self.history) {
            s.used = self.clock;
            return Ok(());
        }
        let i = if self.snaps.len() < max {
            let used: Vec<usize> = self.snaps.iter().map(|s| s.slot).collect();
            let slot = (0..max).find(|i| !used.contains(i)).unwrap_or(0);
            self.snaps.push(Snap { slot, lane, tokens: Vec::new(), used: 0 });
            self.snaps.len() - 1
        } else {
            self.snaps.iter().enumerate().min_by_key(|(_, s)| s.used).map(|(i, _)| i).unwrap_or(0)
        };
        self.engine.snapshot(self.snaps[i].slot)?;
        self.snaps[i].lane = lane;
        self.snaps[i].tokens = self.history.clone();
        self.snaps[i].used = self.clock;
        Ok(())
    }

    /// The live state, which holds `history` (a request's stable prefix), kept as a pin unless one holds it already (then
    /// only touched); the least recently used pin given up when every one is taken.
    fn pin_prefix(&mut self, id: u64) -> Result<(), String> {
        if self.pins.is_empty() {
            return Ok(());
        }
        self.clock += 1;
        if let Some(p) = self.pins.iter_mut().find(|p| p.tokens == self.history) {
            p.used = self.clock;
            return Ok(());
        }
        let i = pin_to_replace(&self.pins);
        let t = Instant::now();
        let bytes = self.engine.pin(i)?;
        eprintln!(
            "[req {id}] pin {i}: the stable prefix of {} tokens (tools and system) kept apart from the lanes, {:.1} MiB in {:.1} ms",
            self.history.len(),
            bytes as f64 / (1u64 << 20) as f64,
            t.elapsed().as_secs_f64() * 1e3
        );
        self.pins[i] = PinState { tokens: self.history.clone(), used: self.clock };
        Ok(())
    }

    /// A state that cannot be cut back, brought back inside what it holds: the longest snapshot of the current lane that
    /// `all` extends (the one taken at the end of the prompt) restored, the position it stands for returned; the caller
    /// feeds the rest of `all`.
    fn back_to(&mut self, all: &[u32]) -> Result<usize, String> {
        self.sync_lane();
        self.clock += 1;
        let lane = self.engine.lane();
        let kv = &self.lanes[lane].kv;
        let i = self
            .snaps
            .iter()
            .enumerate()
            .filter(|(_, s)| s.lane == lane && all.starts_with(&s.tokens) && kv.starts_with(&s.tokens))
            .max_by_key(|(_, s)| s.tokens.len())
            .map(|(i, _)| i)
            .ok_or("no snapshot of the start of the answer")?;
        self.snaps[i].used = self.clock;
        let (slot, n) = (self.snaps[i].slot, self.snaps[i].tokens.len());
        let pos = self.engine.restore(slot)?;
        if pos != n {
            return Err(format!("snapshot {slot} stands for {pos} positions, not {n}"));
        }
        Ok(pos)
    }

    /// A state that cannot be cut back: the longest one `ids` extends (at least one token left to feed), the live one, a
    /// snapshot whose lane still holds its positions, or an empty conversation in the lane used least recently (the current
    /// one when the request asks for no cache). How the prefix was found.
    fn rewind(&mut self, ids: &[u32], cache: bool) -> Result<String, String> {
        self.sync_lane();
        self.clock += 1;
        let cur = self.engine.lane();
        let fits = |t: &[u32]| t.len() < ids.len() && ids.starts_with(t);
        let live = cache && fits(&self.history);
        let best = if cache {
            self.snaps
                .iter()
                .enumerate()
                .filter(|(_, s)| fits(&s.tokens) && self.lanes[s.lane].kv.starts_with(&s.tokens))
                .max_by_key(|(_, s)| (s.tokens.len(), s.lane == cur))
                .map(|(i, s)| (i, s.tokens.len()))
        } else {
            None
        };
        // A pin longer than what the live state and the snapshots give: put back in the lane a new conversation would get.
        let have = best.map_or(0, |(_, n)| n).max(if live { self.history.len() } else { 0 });
        let pinned = if cache { pin_to_take(&self.pins, ids, have) } else { None };
        if let Some(i) = pinned {
            let lane = (0..self.lanes.len()).min_by_key(|&l| self.lanes[l].used).unwrap_or(0);
            self.engine.set_lane(lane)?;
            let n = self.pins[i].tokens.len();
            let pos = self.engine.unpin(i)?;
            if pos != n {
                return Err(format!("pin {i} stands for {pos} positions, not {n}"));
            }
            self.pins[i].used = self.clock;
            self.history = self.pins[i].tokens.clone();
            self.lanes[lane].used = self.clock;
            return Ok(format!("pin {i}, lane {lane}"));
        }
        let how = match best {
            Some((i, n)) if n > 0 && (!live || n > self.history.len()) => {
                self.snaps[i].used = self.clock;
                let (slot, lane) = (self.snaps[i].slot, self.snaps[i].lane);
                self.engine.set_lane(lane)?;
                let pos = self.engine.restore(slot)?;
                if pos != n {
                    return Err(format!("snapshot {slot} stands for {pos} positions, not {n}"));
                }
                self.history = self.snaps[i].tokens.clone();
                format!("snapshot, lane {lane}")
            }
            _ if live && !self.history.is_empty() => format!("live, lane {cur}"),
            _ => {
                let lane = if cache { (0..self.lanes.len()).min_by_key(|&l| self.lanes[l].used).unwrap_or(0) } else { cur };
                self.engine.set_lane(lane)?;
                self.engine.reset()?;
                self.history.clear();
                format!("{}, lane {lane}", if cache { "empty" } else { "cache_prompt false" })
            }
        };
        let lane = self.engine.lane();
        self.lanes[lane].used = self.clock;
        Ok(how)
    }

    fn answer(&mut self, job: Job) -> std::result::Result<(), (u16, Value)> {
        match job.body["__route"].as_str() {
            Some("embeddings") => return self.embeddings(job),
            Some("rerank") => return self.rerank(job),
            Some("decide") => return self.decide(job),
            _ => {}
        }
        let (id, body, tx) = (job.id, job.body, job.tx);
        let bad = |m: String| (400u16, error_body(400, "invalid_request_error", &m));
        let internal = |m: String| (500u16, error_body(500, "server_error", &m));
        self.log_file(id, "request.json", &serde_json::to_vec_pretty(&body).unwrap_or_default());
        // llama-server's `/completion`: `prompt` is the raw text, fed as it is (no template, no special token added).
        let raw = body.get("prompt").and_then(Value::as_str);
        let no_messages = json!([]);
        let messages = match raw {
            Some(_) => &no_messages,
            None => body.get("messages").filter(|m| m.is_array()).ok_or_else(|| bad("messages is required".into()))?,
        };
        // `n_probs`: the first candidates of each step, written to the request's log (`--log-dir`), `probs.json`.
        let n_probs = body["n_probs"].as_u64().unwrap_or(0) as usize;
        let tools = body.get("tools").filter(|t| t.as_array().is_some_and(|a| !a.is_empty()));
        let stream = body["stream"].as_bool().unwrap_or(false);
        let (kwargs, thinking) = template_kwargs(&body, self.dialect.family, &self.template.source);
        let per_token = body["timings_per_token"].as_bool().unwrap_or(false);
        let include_usage = body.pointer("/stream_options/include_usage").and_then(Value::as_bool).unwrap_or(false);
        let sampling = Sampling {
            temperature: body["temperature"].as_f64().unwrap_or(0.8) as f32,
            top_k: body["top_k"].as_u64().unwrap_or(40) as usize,
            top_p: body["top_p"].as_f64().unwrap_or(0.95) as f32,
            min_p: body["min_p"].as_f64().unwrap_or(0.05) as f32,
            seed: body["seed"].as_u64().unwrap_or_else(unix),
        };
        // `think_*`: inside `<think>` only (nothing when the answer does not think).
        let think_req = think_sampling(&body, sampling).filter(|_| thinking);
        let presence = body["presence_penalty"].as_f64().map(|v| v as f32).unwrap_or(self.o.presence_default);
        // Hugging Face's `repetition_penalty` (vLLM's name; llama-server's `repeat_penalty` read too), over the prompt's
        // and the answer's tokens as transformers does it, not llama-server's last 64: 1.0 (none) by default.
        let repeat = body["repetition_penalty"].as_f64().or_else(|| body["repeat_penalty"].as_f64()).unwrap_or(1.0) as f32;
        let frequency = body["frequency_penalty"].as_f64().unwrap_or(0.0) as f32;
        let max_tokens = body["max_tokens"].as_u64().or_else(|| body["max_completion_tokens"].as_u64()).or_else(|| body["n_predict"].as_u64()).unwrap_or(0) as usize;
        // llama-server's `cache_prompt` (default true): false feeds the whole prompt from an empty conversation.
        let cache = body["cache_prompt"].as_bool().unwrap_or(true);
        // llama-server's `ignore_eos` (default false): the end-of-generation tokens are never picked, the answer runs to
        // `max_tokens` (or the context). Greedy without penalties, the logits are copied only when their argmax is one of them.
        let ignore_eos = body["ignore_eos"].as_bool().unwrap_or(false);
        let mask_always = ignore_eos && (sampling.temperature > 0.0 || presence != 0.0 || frequency != 0.0);
        // `closed_choice` (herbert's): the answer is one of a few words, each one token, read from the logits of the first
        // step (a decision, no text generated); checked before anything is fed.
        let closed = match body.get("closed_choice") {
            None | Some(Value::Null) => None,
            Some(c) => {
                let encode = |w: &str| self.tokenizer.encode(w, false).map(|e| e.get_ids().to_vec()).unwrap_or_default();
                let words = closed_choice(c, encode).map_err(|m| bad(format!("{}: {m}", self.model)))?;
                let forced = tools.is_some() && matches!(ToolChoice::parse(body.get("tool_choice")), Ok(ToolChoice::Required | ToolChoice::Named(_)));
                if stream || forced {
                    return Err(bad(format!("{}: closed_choice answers in one message, without stream nor tool_choice \"required\"", self.model)));
                }
                Some(words)
            }
        };

        let mut prompt = match raw {
            Some(p) => p.to_string(),
            None => self.template.render_kwargs(messages, tools, &kwargs, true).map_err(|e| bad(e.to_string()))?,
        };
        // `closed_choice` with Gemma 4's thinking on: the model would open its channel first (the words then weigh
        // nothing, 0.001 of the distribution on the laptop): an empty channel, closed, ends the prompt, the decision
        // is read after it.
        if closed.is_some() && thinking && raw.is_none() && self.dialect.family == herbert_chat::Family::Gemma {
            prompt.push_str(CLOSED_THOUGHT);
        }
        self.log_file(id, "prompt.txt", prompt.as_bytes());
        let ids: Vec<u32> = self.tokenizer.encode(prompt.as_str(), false).map_err(|e| internal(format!("tokenizer: {e}")))?.get_ids().to_vec();
        let mut images = image::collect(messages).map_err(bad)?;
        // The image budget (the processor's `max_soft_tokens`): the request's `image_max_tokens`, else `--image-tokens`.
        let asked = body["image_max_tokens"].as_u64().map(|n| n as usize).or(self.o.image_tokens);
        let mut budget = asked.unwrap_or(280);
        for (i, im) in images.iter_mut().enumerate() {
            im.soft = self.engine.image_soft_tokens(im.h, im.w).transpose().map_err(|e| bad(format!("image {i}: {e}")))?;
        }
        let recordings = audio::collect(messages, self.engine.audio()).map_err(|e| bad(format!("{}: {e}", self.model)))?;
        let (ids, spans) = if images.is_empty() && recordings.is_empty() {
            (ids, Vec::new())
        } else {
            let v = self.engine.vision();
            if !images.is_empty() && v.is_none() {
                return Err(bad(format!("{}: this model reads no image", self.model)));
            }
            // An engine that counts an image's soft tokens itself (Qwen's, LFM3-VL's `smart_resize`) reads it at its own
            // budget only ([`Vision::max_soft`]): another one, the request's `image_max_tokens` or `--image-tokens`, is
            // refused, as the GPU engines refuse a budget not theirs.
            let own = images.first().is_some_and(|im| im.soft.is_some() || self.engine.image_tokens(im.h, im.w).is_some());
            if let Some(v) = v.filter(|_| !images.is_empty()) {
                if own {
                    if let Some(n) = asked.filter(|&n| n != v.max_soft) {
                        return Err(bad(format!("{}: image budget (image_max_tokens or --image-tokens): this model reads images at {} soft tokens only, not {n}", self.model, v.max_soft)));
                    }
                    budget = v.max_soft;
                } else {
                    if !crate::backend::IMAGE_BUDGETS.contains(&budget) {
                        return Err(bad(format!("image_max_tokens: one of 70, 140, 280, 560, 1120, not {budget}")));
                    }
                    if budget > v.max_soft {
                        return Err(bad(format!("{}: images at {budget} soft tokens, this model takes {} at most", self.model, v.max_soft)));
                    }
                    // The same image at another budget is other soft tokens: other keys (280, the default, keeps the keys
                    // of before the budget was chosen).
                    if budget != 280 {
                        for im in images.iter_mut() {
                            im.digest ^= (budget as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(17);
                        }
                    }
                }
            }
            let v = v.map(|v| Vision { max_soft: budget, ..v });
            let engine = &self.engine;
            let image_count = |im: &Image| -> Result<(usize, usize), String> {
                if let Some(n) = im.soft {
                    return Ok((n, n));
                }
                match engine.image_tokens(im.h, im.w) {
                    Some(r) => r,
                    None => image::soft_tokens(im.h, im.w, v.ok_or("no image tower")?).map(|n| (n, n)),
                }
            };
            expand_media(ids, self.image_tokens, &images, &image_count, self.audio_tokens, &recordings, self.engine.audio()).map_err(bad)?
        };
        let cap = self.engine.capacity();
        if ids.len() >= cap || ids.is_empty() {
            return Err((
                400,
                json!({ "error": { "code": 400, "type": "exceed_context_size_error", "message": format!("the request exceeds the available context size ({} tokens, n_ctx {cap})", ids.len()), "n_prompt_tokens": ids.len(), "n_ctx": cap } }),
            ));
        }
        let t_prompt = Instant::now();
        // `return_progress` (llama-server's, streamed answers only): a chunk with `prompt_progress` before each piece of
        // the prefill, the first at the tokens reused, the last at the whole prompt (sent once it is fed). Otherwise the
        // question asked between two pieces is only whether the client went away.
        let progress_on = stream && body["return_progress"].as_bool().unwrap_or(false);
        let mut progress = Progress::new(ids.len());
        let progress_created = unix();
        let (model_name, fingerprint) = (self.model.clone(), self.o.fingerprint);
        let mut report = |fed: usize| -> bool {
            if progress_on {
                if let Some(p) = progress.at(fed, t_prompt.elapsed().as_secs_f64() * 1e3) {
                    if tx.blocking_send(Out::Chunk(progress_chunk(id, progress_created, &model_name, fingerprint, p))).is_err() {
                        return true;
                    }
                }
            }
            tx.is_closed()
        };
        // What the request found in the cache, and what it computed for the prefix cache (`computed`, `from_disk`).
        let (mut from_disk, mut computed) = (0usize, 0usize);
        let (how, mut common): (String, usize);
        if self.engine.can_truncate() {
            how = "prefix".into();
            // The prefix shared with what the K/V cache holds; at least the last prompt token is fed again, for its logits.
            let shared = |h: &[u32]| if cache { h.iter().zip(&ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1) } else { 0 };
            common = shared(&self.history);
            // `--side-slot`: the state kept aside when it shares more with the request, the live one kept aside when the
            // request would discard most of it (herbert-metal-q4's rule).
            let slots = self.engine.side_slots();
            if slots > 0 {
                let valid = self.engine.side_valid();
                let aside = if valid { shared(&self.aside) } else { 0 };
                let t = Instant::now();
                if valid && aside > common + SIDE_MARGIN {
                    let r = self.engine.side_swap();
                    let bytes = r.map_err(|e| {
                        self.history.clear();
                        self.aside.clear();
                        internal(e)
                    })?;
                    std::mem::swap(&mut self.aside, &mut self.history);
                    common = aside;
                    eprintln!(
                        "[req {id}] side: swap, {aside} tokens of the state kept aside reused, the live one of {} tokens kept aside, {:.1} MiB in {:.0} ms",
                        self.aside.len(),
                        bytes as f64 / (1u64 << 20) as f64,
                        t.elapsed().as_secs_f64() * 1e3
                    );
                } else if self.history.len() > common + SIDE_MARGIN
                    && 2 * common < self.history.len()
                    && (!valid || self.history.len() >= self.aside.len())
                    && (self.history.len() <= slots || ids.len() < slots)
                {
                    // Another conversation: the live state would lose most of what it holds, saved first (unless what is aside
                    // is longer, or both the live state and the request run past the head, which would drop it at once).
                    let bytes = self.engine.side_save().map_err(internal)?;
                    self.aside.clone_from(&self.history);
                    eprintln!("[req {id}] side: save, the live state of {} tokens kept aside, {:.1} MiB in {:.0} ms", self.aside.len(), bytes as f64 / (1u64 << 20) as f64, t.elapsed().as_secs_f64() * 1e3);
                }
            }
            // The prompt's blocks start on the attention's query tiles: the same bytes whatever was reused.
            common = reuse_point(common, self.engine.block_align(), &spans);
            common = self.engine.truncate(common).map_err(internal)?;
            self.history.truncate(common);
            // `--prefix-cache`: the stable prefix read from disk, else computed apart and written there; a one-shot request
            // (no answer nor tool result in it: an agent client's period agent) writes there what it shares with the cache past its
            // stable prefix (the day's calendar); the longest file that begins the request read when the cache holds less of it.
            let stable = self.o.prefix.as_ref().and_then(|_| self.stable_prefix(messages, tools, &kwargs, &ids));
            if let (Some(pc), Some(p)) = (&self.o.prefix, stable) {
                if common >= p {
                    pc.used(&ids[..p]);
                }
                let one_shot = messages.as_array().is_some_and(|m| m.iter().all(|m| !matches!(m["role"].as_str(), Some("assistant" | "tool"))));
                if one_shot && common >= p + PREFIX_MIN {
                    if pc.has(&ids[..common]) {
                        pc.used(&ids[..common]);
                    } else {
                        let t = Instant::now();
                        match self.engine.kv_save(common) {
                            Ok(kv) => {
                                eprintln!("[prefix-cache] [req {id}] {common} tokens shared with the cache past the {p} of the stable prefix, K/V read back in {:.0} ms ({:.1} MiB), written by a thread", t.elapsed().as_secs_f64() * 1e3, kv.len() as f64 / (1u64 << 20) as f64);
                                drop(pc.store(ids[..common].to_vec(), kv));
                            }
                            Err(e) => eprintln!("[prefix-cache] [req {id}] the K/V could not be read back: {e}"),
                        }
                    }
                }
            }
            let best = self.o.prefix.as_ref().and_then(|pc| pc.best(&ids, common.max(stable.unwrap_or(0).saturating_sub(1))));
            if let Some(p) = best.or(stable.filter(|&p| common < p)) {
                let pc = self.o.prefix.as_ref().unwrap();
                let t = Instant::now();
                if let Some(kv) = pc.load(&ids[..p]) {
                    match self.engine.kv_load(p, &kv) {
                        Ok(()) => {
                            eprintln!(
                                "[prefix-cache] [req {id}] {p} tokens of the prefix ({:.1} MiB) read from {} in {:.0} ms",
                                kv.len() as f64 / (1u64 << 20) as f64,
                                pc.dir().display(),
                                t.elapsed().as_secs_f64() * 1e3
                            );
                            self.history = ids[..p].to_vec();
                            from_disk = p - common;
                            common = p;
                        }
                        Err(e) => {
                            eprintln!("[prefix-cache] [req {id}] {e}: the prefix is computed");
                            self.engine.truncate(0).map_err(internal)?;
                            self.history.clear();
                            common = 0;
                        }
                    }
                }
                if common < p {
                    let fed = Self::feed(&mut self.engine, &ids, common, p, &spans, &images, budget, &recordings, &mut report).map_err(internal)?;
                    let pos = self.engine.pos();
                    self.history.extend_from_slice(&ids[common..pos]);
                    if fed.is_none() {
                        eprintln!("[req {id}] the client went away during the prompt: {} of {} tokens fed in {:.2} s, cache now {pos} tokens", pos - common, ids.len() - common, t_prompt.elapsed().as_secs_f64());
                        return Ok(());
                    }
                    computed = p - common;
                    // A prefix computed on a device the driver reset would be written to the disk and read by the next lives.
                    self.engine.check_device().map_err(internal)?;
                    let t = Instant::now();
                    match self.engine.kv_save(p) {
                        Ok(kv) => {
                            eprintln!("[prefix-cache] [req {id}] {p} tokens of the prefix computed in {:.2} s, K/V read back in {:.0} ms ({:.1} MiB), written by a thread", t_prompt.elapsed().as_secs_f64(), t.elapsed().as_secs_f64() * 1e3, kv.len() as f64 / (1u64 << 20) as f64);
                            drop(pc.store(ids[..p].to_vec(), kv));
                        }
                        Err(e) => eprintln!("[prefix-cache] [req {id}] the K/V could not be read back: {e}"),
                    }
                    common = p;
                }
            }
        } else {
            how = self.rewind(&ids, cache).map_err(internal)?;
            common = self.history.len();
        }
        eprintln!(
            "[req {id}] {} messages, {} tools, thinking {thinking}{}{}, stream {stream}, temperature {} top_k {} top_p {} min_p {} presence {presence} frequency {frequency} repetition_penalty {repeat} seed {}, max_tokens {max_tokens} · prompt {} tokens, {common} reused from the cache ({how}), {} to feed",
            messages.as_array().map_or(0, Vec::len),
            tools.and_then(Value::as_array).map_or(0, Vec::len),
            kwargs.get("reasoning_effort").map_or(String::new(), |e| format!(" (effort {e})")),
            think_req.map_or(String::new(), |s| format!(" (think: temperature {} top_k {} top_p {} min_p {})", s.temperature, s.top_k, s.top_p, s.min_p)),
            sampling.temperature,
            sampling.top_k,
            sampling.top_p,
            sampling.min_p,
            sampling.seed,
            ids.len(),
            ids.len() - common
        );
        if !images.is_empty() {
            let fed: Vec<String> = spans.iter().filter(|s| s.start >= common).filter_map(|s| if let Kind::Image(i) = s.kind { Some(format!("{}×{} → {}", images[i].w, images[i].h, s.len)) } else { None }).collect();
            eprintln!("[req {id}] {} images, {} of them to feed (pixels → soft tokens): {}", images.len(), fed.len(), fed.join(", "));
        }
        if !recordings.is_empty() {
            let fed: Vec<String> = spans
                .iter()
                .filter(|s| s.start >= common)
                .filter_map(|s| if let Kind::Audio(i) = s.kind { Some(format!("{:.2} s at {} Hz → {}", recordings[i].seconds, recordings[i].rate, s.len)) } else { None })
                .collect();
            eprintln!("[req {id}] {} recordings, {} of them to feed (duration → soft tokens): {}", recordings.len(), fed.len(), fed.join(", "));
        }
        if from_disk > 0 || computed > 0 {
            eprintln!("[req {id}] of the {common} tokens of the cache: {from_disk} read from the disk, {computed} computed for it");
        }

        let mut start = common;
        // A state that cannot be cut back, with snapshots: the prompt by segments, a snapshot before each of its last messages.
        if !self.engine.can_truncate() && self.engine.snapshot_slots() > 0 {
            let mut cuts: Vec<usize> = match self.turn_start {
                Some(t) => (common + 1..ids.len()).filter(|&p| ids[p] == t).collect(),
                None => Vec::new(),
            };
            cuts = cuts.split_off(cuts.len().saturating_sub(BOUNDARIES));
            // Each cut down to a multiple of the engine's alignment: the prompt fed by segments then gives the bytes of one
            // call (a block that starts elsewhere changes them, herbert-jit-q4's SME2 kernels on the M5).
            let align = self.engine.block_align();
            cuts = cuts.into_iter().map(|c| reuse_point(c, align, &spans)).filter(|&c| c > start).collect();
            // The end of the stable prefix (tools and system, [`Worker::stable_prefix`]): always a cut, kept as a pin, so
            // that the next conversation with the same tools and system starts from it whatever the lanes went through.
            let pin_at = if self.pins.is_empty() {
                None
            } else {
                let blocks = messages.as_array().map_or(0, |m| m.iter().take_while(|m| matches!(m["role"].as_str(), Some("system" | "developer"))).count()).max(tools.is_some() as usize);
                let turns = self.turn_start.and_then(|t| turn_cut(&ids, t, blocks));
                self.stable_prefix(messages, tools, &kwargs, &ids).or(turns).map(|p| reuse_point(p, align, &spans))
            };
            match pin_at {
                Some(p) if p == start && self.history.len() == p => self.pin_prefix(id).map_err(internal)?,
                Some(p) if p > start => cuts.push(p),
                _ => {}
            }
            cuts.sort_unstable();
            cuts.dedup();
            for cut in cuts {
                let fed = Self::feed(&mut self.engine, &ids, start, cut, &spans, &images, budget, &recordings, &mut report).map_err(internal)?;
                let pos = self.engine.pos();
                self.history.extend_from_slice(&ids[start..pos]);
                if fed.is_none() {
                    eprintln!("[req {id}] the client went away during the prompt: {} of {} tokens fed in {:.2} s, cache now {pos} tokens", pos - common, ids.len() - common, t_prompt.elapsed().as_secs_f64());
                    return Ok(());
                }
                start = cut;
                self.snapshot().map_err(internal)?;
                if pin_at == Some(cut) {
                    self.pin_prefix(id).map_err(internal)?;
                }
            }
        }
        let Some(argmax) = Self::feed(&mut self.engine, &ids, start, ids.len(), &spans, &images, budget, &recordings, &mut report).map_err(internal)? else {
            let pos = self.engine.pos();
            self.history.extend_from_slice(&ids[start..pos]);
            eprintln!("[req {id}] the client went away during the prompt: {} of {} tokens fed in {:.2} s, cache now {pos} tokens", pos - start, ids.len() - start, t_prompt.elapsed().as_secs_f64());
            return Ok(());
        };
        self.history.extend_from_slice(&ids[start..]);
        // A submission the driver reset (Windows' TDR) can end without an error and leave garbage behind (2026-10-21:
        // `<turn|>` at once after 13.86 s, the loss only seen by the next request): checked before anything goes out, so that the
        // client gets the error (and tries again once the server is back) instead of an empty answer.
        self.engine.check_device().map_err(internal)?;
        // The whole prompt in the state: the last progress (`processed == total`), just before the first token.
        if progress_on && report(ids.len()) {
            return Ok(());
        }
        // What the request computed (the prefix computed for the cache included); `common`: what it did not.
        common -= computed;
        let prompt_s = t_prompt.elapsed().as_secs_f64();
        let prompt_n = ids.len() - common;

        let created = unix();
        let cid = format!("chatcmpl-herbert-{id}");
        let model = self.model.clone();
        let fingerprint = self.o.fingerprint;
        let chunk = |delta: Value, finish: Option<&str>, timings: Option<Value>| -> Value {
            let mut c = json!({ "id": cid, "object": "chat.completion.chunk", "created": created, "model": model, "system_fingerprint": fingerprint, "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }] });
            if let Some(t) = timings {
                c["timings"] = t;
            }
            c
        };
        let timings = |predicted_n: usize, predicted_s: f64| {
            json!({
                "cache_n": common, "prompt_n": prompt_n, "prompt_ms": prompt_s * 1e3, "prompt_per_token_ms": prompt_s * 1e3 / prompt_n.max(1) as f64, "prompt_per_second": prompt_n as f64 / prompt_s.max(1e-9),
                "predicted_n": predicted_n, "predicted_ms": predicted_s * 1e3, "predicted_per_token_ms": predicted_s * 1e3 / predicted_n.max(1) as f64, "predicted_per_second": predicted_n as f64 / predicted_s.max(1e-9),
            })
        };
        if stream && tx.blocking_send(Out::Chunk(chunk(json!({ "role": "assistant", "content": null }), None, None))).is_err() {
            return Ok(());
        }

        // The tool calls' constraint (herbert_chat::toolcall): the request's `tool_choice`, and `tool_constraint` (default
        // true) to turn it off. A request without tools is constrained as `none`: no call, and the start of its answer is
        // neither a thinking block it did not allow nor one written in letters (an agent client's last round, which takes the
        // tools away, after a tool response: `<think>The user is asking…</think>` in the content, g5500, 2026-11-14).
        let choice = if tools.is_some() { ToolChoice::parse(body.get("tool_choice")).map_err(bad)? } else { ToolChoice::None };
        let syntax = if body["tool_constraint"].as_bool().unwrap_or(true) { self.dialect.call_syntax(&self.template.source) } else { None };
        if syntax.is_some() && self.vocab.is_none() {
            let t = Instant::now();
            self.vocab = Some(Arc::new(Vocab::of(&self.tokenizer)));
            eprintln!("[tools] the vocabulary's texts for the constraint of the calls, in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        }
        let vocab = self.vocab.clone();
        let cons = match (&syntax, &vocab) {
            (Some(s), Some(v)) => Some(Constraint::new(s.as_ref(), v.as_ref(), tools_of(tools), choice.clone(), thinking, &ids)),
            _ => None,
        };
        let open = syntax.as_ref().map(|s| s.open());
        // A call written in text is taken back by cutting the state back to the start of the answer: a K/V cache cuts
        // itself; a state that cannot (DeltaNet's) goes back to a snapshot taken here, at the end of the prompt.
        let by_snapshot = !self.engine.can_truncate() && self.engine.snapshot_slots() > 0;
        let can_switch = cons.is_some() && (self.engine.can_truncate() || by_snapshot) && choice != ToolChoice::None;
        // That snapshot, when it is a new one: given up first once the answer is out, so that it does not push out the
        // snapshots of the prefixes (2026-11-14: run starts fed again in full after a constrained answer).
        let mut answer_snap: Option<Vec<u32>> = None;
        if can_switch && by_snapshot {
            let t = Instant::now();
            let lane = self.engine.lane();
            if !self.snaps.iter().any(|s| s.lane == lane && s.tokens == self.history) {
                answer_snap = Some(self.history.clone());
            }
            self.snapshot().map_err(internal)?;
            eprintln!("[req {id}] tools: the state at the start of the answer kept as a snapshot ({:.1} MiB in {:.1} ms), to take back a call written in text", self.engine.snapshot_bytes() as f64 / (1u64 << 20) as f64, t.elapsed().as_secs_f64() * 1e3);
        }
        // `think_*`: applied when the prompt ends inside an open `<think>`, until `</think>` is drawn.
        let think = match (think_req, self.tokenizer.token_to_id("<think>"), self.tokenizer.token_to_id("</think>")) {
            (Some(s), Some(open), Some(close)) if inside_think(&ids, open, close) => Some((s, close)),
            _ => None,
        };
        let greedy = sampling.is_greedy() && think.map_or(true, |(s, _)| s.is_greedy());
        self.engine.set_temperature(think.map_or(sampling.temperature, |(s, _)| s.temperature.max(sampling.temperature)));
        // Echoed in the answer (`herbert`): what was applied.
        let mut echo = serde_json::Map::new();
        if let Some((s, _)) = think {
            echo.insert("think_sampling".into(), json!({ "temperature": round6(s.temperature), "top_p": round6(s.top_p), "top_k": s.top_k, "min_p": round6(s.min_p) }));
        }
        if let Some(e) = kwargs.get("reasoning_effort") {
            echo.insert("reasoning_effort".into(), e.clone());
        }
        let mut g = Gen { sampler: Sampler::new(think.map_or(sampling, |(s, _)| s)).suppressing(self.o.suppress.clone()), think: think.map(|(_, c)| (c, sampling)), cons, parser: self.dialect.parser(&self.tokenizer, tools, &ids), produced: Vec::new(), held: Vec::new(), lead_at: 0, decided: false, can_switch, presence, frequency, repeat, seen: Vec::new(), seen_set: Default::default(), ignore_eos: ignore_eos.then(|| (self.dialect.stops.clone(), mask_always)) };
        // `repetition_penalty`: the prompt's tokens seen first.
        if repeat != 1.0 {
            for &t in &ids {
                if g.seen_set.insert(t) {
                    g.seen.push(t);
                }
            }
        }
        // Gemma 4 sometimes writes its call as text, without its tokens: read when it ends the turn (herbert-chat's
        // `textcall`), unless the request forbids calls (`tool_choice: "none"`) or `HERBERT_TEXT_CALLS=0`. With the
        // constraint, a call written in text at the start of the answer is taken back as a call before (the switch
        // below); this reading catches the ones written later, or without the constraint.
        let text_calls = tools.filter(|_| body["tool_choice"].as_str() != Some("none") && std::env::var("HERBERT_TEXT_CALLS").map_or(true, |v| v != "0"));
        if let Some(t) = text_calls {
            g.parser.recover_text_calls(t);
        }
        let (mut content, mut reasoning, mut calls) = (String::new(), String::new(), Vec::<Value>::new());
        let mut finish = "stop";
        let mut cancelled = false;
        // `--repetition`: the tokens watched as they are drawn; `repeated` once they go round in circles.
        let mut watch = self.o.repetition.map(|g| {
            // The digit tokens are only read from the vocabulary when the rule folds them (`DIGITS` > 0).
            let digits = (g.digits > 0).then(|| self.digits.get_or_insert_with(|| digit_mask(&self.tokenizer).into()).clone());
            let w = RepetitionWatch::new(g, digits);
            match self.dialect.call_markers() {
                Some((open, close)) => w.ignoring(open, close),
                None => w,
            }
        });
        let mut repeated = None;
        let mut switches = 0usize;
        // `closed_choice`: one step, its token not fed (the state stays the prompt's, the next request finds it whole).
        let room = if closed.is_some() { 1 } else if max_tokens == 0 { cap - ids.len() } else { max_tokens.min(cap - ids.len()) };
        let t_gen = Instant::now();
        let tok = self.tokenizer.clone();
        let stops = self.dialect.stops.clone();
        // One piece of the answer: kept for the final message, streamed when asked.
        let emit = |pieces: Vec<Piece>, n: usize, t: f64, content: &mut String, reasoning: &mut String, calls: &mut Vec<Value>| -> bool {
            for p in pieces {
                let delta = match p {
                    Piece::Content(s) => {
                        content.push_str(&s);
                        json!({ "content": s })
                    }
                    Piece::Reasoning(s) => {
                        reasoning.push_str(&s);
                        json!({ "reasoning_content": s })
                    }
                    Piece::ToolCall { name, arguments } => {
                        let call = json!({ "id": format!("call_{id}_{}", calls.len()), "type": "function", "function": { "name": name, "arguments": arguments } });
                        let mut d = call.clone();
                        d["index"] = json!(calls.len());
                        calls.push(call);
                        json!({ "tool_calls": [d] })
                    }
                    // Marked for the client: an id that starts with `call_recovered_` (kept by a client that rebuilds the
                    // answer from the stream) and `recovered_from_text: true`; `finish_reason` stays `tool_calls`.
                    Piece::RecoveredCall { name, arguments, text } => {
                        eprintln!("[req {id}] tool call recovered from text: {} → {name} {arguments}", text.trim());
                        let call = json!({ "id": format!("call_recovered_{id}_{}", calls.len()), "type": "function", "function": { "name": name, "arguments": arguments }, "recovered_from_text": true });
                        let mut d = call.clone();
                        d["index"] = json!(calls.len());
                        calls.push(call);
                        json!({ "tool_calls": [d] })
                    }
                };
                if stream && tx.blocking_send(Out::Chunk(chunk(delta, None, per_token.then(|| timings(n, t))))).is_err() {
                    return false;
                }
            }
            true
        };
        let mut probs: Vec<Value> = Vec::new();
        if n_probs > 0 {
            probs.push(top_candidates(self.engine.logits(), n_probs));
        }
        let mut decision = None;
        let first = match &closed {
            Some(words) => {
                let d = closed_pick(self.engine.logits(), words);
                eprintln!("[req {id}] closed_choice: « {} » ({})", d.word, d.probabilities.iter().map(|(w, p)| format!("{w} {p:.3}")).collect::<Vec<_>>().join(", "));
                let t = d.token;
                decision = Some(d);
                t
            }
            None => g.pick(argmax, self.engine.logits()),
        };
        g.produced.push(first);
        if let Some(w) = watch.as_mut() {
            w.push(first);
        }
        // `closed_choice`: the word is the whole answer, nothing parsed nor generated after it.
        let mut ended = decision.is_some() || stops.contains(&first);
        let mut switch = false;
        if !ended {
            let (pieces, sw) = g.take(&tok, first);
            switch = sw;
            if !switch && !emit(pieces, 1, t_gen.elapsed().as_secs_f64(), &mut content, &mut reasoning, &mut calls) {
                cancelled = true;
            }
        }
        // The token a segment starts with, and its index in `produced`: a call written in text is cut back to the start of
        // the answer, and the generation goes on from the opening token.
        let (mut seg_first, mut seg_base) = (first, 0usize);
        loop {
            if switch {
                switch = false;
                let at = g.lead_at;
                let keep = ids.len() + at;
                let mut all = ids.clone();
                all.extend_from_slice(&g.produced[..at]);
                let dropped = tok.decode(&g.produced[at..], false).unwrap_or_default();
                let t_back = Instant::now();
                let pos = if self.engine.can_truncate() { self.engine.truncate(keep).map_err(internal)? } else { self.back_to(&all).map_err(internal)? };
                self.history.truncate(pos);
                if pos < keep {
                    Self::feed(&mut self.engine, &all, pos, keep, &spans, &images, budget, &recordings, &mut |_| false).map_err(internal)?;
                }
                self.history = all.clone();
                g.produced.truncate(at);
                probs.truncate(at);
                let open = open.expect("a switch has a syntax");
                g.parser = self.dialect.parser(&self.tokenizer, tools, &all);
                if let Some(t) = text_calls {
                    g.parser.recover_text_calls(t);
                }
                let _ = g.parser.push(&tok, open);
                if let Some(c) = g.cons.as_mut() {
                    c.switch_to_call();
                }
                g.held.clear();
                g.decided = true;
                g.produced.push(open);
                // The forced opening seen by `--repetition` (which leaves a call's tokens out from it on) and by
                // `repetition_penalty`, as a drawn one would be.
                if let Some(w) = watch.as_mut() {
                    w.push(open);
                }
                if g.repeat != 1.0 && g.seen_set.insert(open) {
                    g.seen.push(open);
                }
                if n_probs > 0 {
                    probs.push(json!({ "forced": "the opening of a call, in place of a call written in text" }));
                }
                (seg_first, seg_base) = (open, at);
                switches += 1;
                eprintln!("[req {id}] tools: a call written in text ({dropped:?}) taken back, the call opened from token {at} of the answer (state back to {pos} of {keep} positions, {} fed again, {:.1} ms)", keep - pos, t_back.elapsed().as_secs_f64() * 1e3);
            }
            if ended || cancelled {
                break;
            }
            let steps = room.saturating_sub(g.produced.len());
            if steps == 0 {
                finish = "length";
                break;
            }
            let mut f = |argmax: u32, logits: &[u16]| {
                if tx.is_closed() {
                    cancelled = true;
                    return None;
                }
                if n_probs > 0 {
                    probs.push(top_candidates(logits, n_probs));
                }
                let t = g.pick(argmax, logits);
                g.produced.push(t);
                if stops.contains(&t) {
                    ended = true;
                    return None;
                }
                let (pieces, sw) = g.take(&tok, t);
                if sw {
                    switch = true;
                    return None;
                }
                if !emit(pieces, g.produced.len(), t_gen.elapsed().as_secs_f64(), &mut content, &mut reasoning, &mut calls) {
                    cancelled = true;
                    return None;
                }
                // Going round in circles: this token is the last, sent and kept like the others but not fed.
                if let Some(r) = watch.as_mut().and_then(|w| w.push(t)) {
                    repeated = Some(r);
                    ended = true;
                    return None;
                }
                Some(t)
            };
            let fed = if greedy { self.engine.generate_greedy(seg_first, steps, &mut f) } else { self.engine.generate(seg_first, steps, &mut f) }.map_err(internal)?;
            self.history.extend_from_slice(&g.produced[seg_base..seg_base + fed]);
            if !switch && !ended && !cancelled {
                finish = "length";
                break;
            }
        }
        let produced = std::mem::take(&mut g.produced);
        let held = std::mem::take(&mut g.held);
        emit(held, produced.len(), t_gen.elapsed().as_secs_f64(), &mut content, &mut reasoning, &mut calls);
        let mut parser = g.parser;
        let mut tail = parser.finish(&tok);
        if finish != "stop" || cancelled {
            // A turn cut short is not read as a call: its text goes out as written.
            for p in &mut tail {
                if let Piece::RecoveredCall { text, .. } = p {
                    *p = Piece::Content(std::mem::take(text));
                }
            }
        }
        emit(tail, produced.len(), t_gen.elapsed().as_secs_f64(), &mut content, &mut reasoning, &mut calls);
        // `closed_choice`: the word chosen, a whole answer (its one step is not a cut).
        if let (Some(d), false) = (&decision, cancelled) {
            finish = "stop";
            content = d.word.clone();
        }
        if !calls.is_empty() && finish == "stop" {
            finish = "tool_calls";
        }
        if let (Some(r), false) = (&repeated, cancelled) {
            // Not an answer: neither « stop » nor « tool_calls », whatever the parser made of the end.
            finish = "repetition";
            let g = self.o.repetition.unwrap_or_default();
            let unit = self.tokenizer.decode(&produced[produced.len().saturating_sub(r.period.min(48))..], false).unwrap_or_default();
            eprintln!(
                "[req {id}] repetition: {} of the last {} tokens repeat what was written {} tokens before (rule {g}), stopped at token {} after {:.2} s · « {} »",
                r.recycled,
                g.window,
                r.period,
                r.at,
                t_gen.elapsed().as_secs_f64(),
                unit.replace('\n', "⏎")
            );
        }
        if cancelled {
            finish = "cancelled";
        }
        let gen_s = t_gen.elapsed().as_secs_f64();
        // Tokens counted as llama-server counts them: the end-of-turn token is one of them.
        let predicted_n = produced.len();
        let usage = json!({ "prompt_tokens": ids.len(), "completion_tokens": predicted_n, "total_tokens": ids.len() + predicted_n, "prompt_tokens_details": { "cached_tokens": common } });
        let t_all = timings(predicted_n, gen_s);
        self.log_file(id, "raw.txt", self.tokenizer.decode(&produced, false).unwrap_or_default().as_bytes());
        if n_probs > 0 {
            let steps: Vec<Value> = probs.into_iter().zip(&produced).map(|(mut s, &t)| {
                s["chosen"] = json!(t);
                s["chosen_text"] = json!(self.tokenizer.decode(&[t], false).unwrap_or_default());
                if let Some(list) = s["top"].as_array_mut() {
                    for c in list {
                        let id = c["id"].as_u64().unwrap_or(0) as u32;
                        c["text"] = json!(self.tokenizer.decode(&[id], false).unwrap_or_default());
                    }
                }
                s
            }).collect();
            self.log_file(id, "probs.json", &serde_json::to_vec_pretty(&json!({ "prompt_ids": ids, "generated_ids": produced, "steps": steps })).unwrap_or_default());
        }
        // The same for the generation: an answer that does not stream gets the error instead; a stream ends on it.
        self.engine.check_device().map_err(internal)?;
        let answer = if stream {
            let mut last = chunk(json!({}), Some(finish), Some(t_all.clone()));
            if !echo.is_empty() {
                last["herbert"] = Value::Object(echo.clone());
            }
            let _ = tx.blocking_send(Out::Chunk(last));
            if include_usage {
                let _ = tx.blocking_send(Out::Chunk(json!({ "id": cid, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [], "usage": usage, "timings": t_all })));
            }
            let _ = tx.blocking_send(Out::Done);
            json!({ "streamed": true, "content": content, "reasoning_content": reasoning, "tool_calls": calls, "finish_reason": finish, "usage": usage, "timings": t_all })
        } else {
            let mut msg = json!({ "role": "assistant", "content": content });
            if let Some(d) = &decision {
                msg["closed_choice"] = d.to_json();
            }
            if !reasoning.is_empty() {
                msg["reasoning_content"] = json!(reasoning);
            }
            if !calls.is_empty() {
                msg["tool_calls"] = json!(calls);
            }
            let mut full = json!({ "id": cid, "object": "chat.completion", "created": created, "model": model, "system_fingerprint": fingerprint, "choices": [{ "index": 0, "message": msg, "finish_reason": finish }], "usage": usage, "timings": t_all });
            if !echo.is_empty() {
                full["herbert"] = Value::Object(echo.clone());
            }
            let _ = tx.blocking_send(Out::Message(full.clone()));
            full
        };
        self.log_file(id, "response.json", &serde_json::to_vec_pretty(&answer).unwrap_or_default());
        eprintln!(
            "[req {id}] {finish}: prompt {prompt_n} tokens in {prompt_s:.2} s ({:.1} tok/s), {predicted_n} generated in {gen_s:.2} s ({:.2} tok/s), {} tool calls ({}), content {} chars, reasoning {} chars · cache now {} tokens",
            prompt_n as f64 / prompt_s.max(1e-9),
            predicted_n as f64 / gen_s.max(1e-9),
            calls.len(),
            if syntax.is_some() { format!("constrained, tool_choice {choice:?}, {switches} written in text taken back") } else { "unconstrained".to_string() },
            content.len(),
            reasoning.len(),
            self.history.len()
        );
        if let Some(t) = answer_snap {
            if let Some(s) = self.snaps.iter_mut().find(|s| s.tokens == t) {
                s.used = 0;
            }
        }
        if !self.engine.can_truncate() {
            if let Err(e) = self.snapshot() {
                eprintln!("[req {id}] snapshot after the answer: {e}");
            }
        }
        Ok(())
    }
}


/// A medium of an embedding input, decoded.
enum InputMedium {
    Image(Image),
    /// A WAV file's bytes.
    Audio(Vec<u8>),
}

/// One input of `/v1/embeddings`: its text (the placeholders of its media in it) and its media in order.
struct EmbeddingInput {
    text: String,
    media: Vec<InputMedium>,
}

/// The inputs of `/v1/embeddings`. `input` is a string, an array of strings (OpenAI's), or, for a model that takes media
/// (`kinds`: images, recordings), one input written as an array of content parts, or an array of inputs each a string or
/// such an array. The parts are the chats': `{"type": "text", "text": …}`, `{"type": "image_url", "image_url": {"url":
/// "data:image/…;base64,…"}}` (or `"image"`), `{"type": "input_audio", "input_audio": {"data": base64, "format": "wav"}}`.
fn embedding_inputs(input: &Value, kinds: (bool, bool)) -> Result<Vec<EmbeddingInput>, String> {
    let parts_input = |parts: &[Value], at: usize| -> Result<EmbeddingInput, String> {
        let texts: String = parts.iter().filter(|p| p["type"] == "text").filter_map(|p| p["text"].as_str()).collect();
        // The template's rule: placeholders written in the text are the media's places; otherwise each part gives its own.
        let manual = ["<|image|>", "<|audio|>", "<|video|>"].iter().any(|m| texts.contains(m));
        let (mut text, mut media) = (String::new(), Vec::new());
        for (j, p) in parts.iter().enumerate() {
            match p["type"].as_str() {
                Some("text") => text.push_str(p["text"].as_str().ok_or(format!("input {at}, part {j}: text without a string"))?),
                Some("image_url" | "image") => {
                    if !kinds.0 {
                        return Err(format!("input {at}, part {j}: this model embeds no image"));
                    }
                    let url = p["image_url"]["url"].as_str().or_else(|| p["image_url"].as_str()).or_else(|| p["url"].as_str()).or_else(|| p["image"].as_str());
                    let url = url.ok_or(format!("input {at}, part {j}: no URL in the image part"))?;
                    media.push(InputMedium::Image(image::decode(url).map_err(|e| format!("input {at}, part {j}: {e}"))?));
                    if !manual {
                        text.push_str("<|image|>");
                    }
                }
                Some("input_audio") => {
                    if !kinds.1 {
                        return Err(format!("input {at}, part {j}: this model embeds no audio"));
                    }
                    let a = &p["input_audio"];
                    let format = a["format"].as_str().unwrap_or("wav");
                    if format != "wav" {
                        return Err(format!("input {at}, part {j}: audio format {format:?}, only wav is read"));
                    }
                    let data = a["data"].as_str().ok_or(format!("input {at}, part {j}: input_audio without data"))?;
                    if data.len() / 4 * 3 > image::MAX_BYTES {
                        return Err(format!("input {at}, part {j}: more than {} MiB", image::MAX_BYTES >> 20));
                    }
                    media.push(InputMedium::Audio(base64::decode(data.trim()).map_err(|e| format!("input {at}, part {j}: base64: {e}"))?));
                    if !manual {
                        text.push_str("<|audio|>");
                    }
                }
                other => return Err(format!("input {at}, part {j}: a part of type {other:?}")),
            }
        }
        Ok(EmbeddingInput { text, media })
    };
    let one = |v: &Value, at: usize| -> Result<EmbeddingInput, String> {
        match v {
            Value::String(s) => Ok(EmbeddingInput { text: s.clone(), media: Vec::new() }),
            Value::Array(parts) if !parts.is_empty() && parts.iter().all(Value::is_object) => parts_input(parts, at),
            _ => Err(format!("input {at}: a string or a non-empty array of content parts")),
        }
    };
    match input {
        Value::String(_) => Ok(vec![one(input, 0)?]),
        // An array of parts is one input; an array of strings or of arrays of parts, one input each.
        Value::Array(a) if !a.is_empty() && a.iter().all(Value::is_object) => Ok(vec![parts_input(a, 0)?]),
        Value::Array(a) if !a.is_empty() => a.iter().enumerate().map(|(i, v)| one(v, i)).collect(),
        _ => Err("input must be a string, an array of strings, or (a model that takes media) arrays of content parts".into()),
    }
}

/// Gemma 4's thinking channel, empty and closed, after which a `closed_choice` is read when thinking is on.
pub const CLOSED_THOUGHT: &str = "<|channel>thought\n<channel|>";

/// The words of a `closed_choice` and their tokens: an array of 2 to 16 distinct strings, each one token
/// (`encode`, without special tokens), the tokens distinct. Refused with a message otherwise.
pub fn closed_choice(choice: &Value, encode: impl Fn(&str) -> Vec<u32>) -> Result<Vec<(String, u32)>, String> {
    let list = choice.as_array().ok_or("closed_choice is an array of words")?;
    if list.len() < 2 || list.len() > 16 {
        return Err(format!("closed_choice takes 2 to 16 words, not {}", list.len()));
    }
    let mut words: Vec<(String, u32)> = Vec::new();
    for w in list {
        let w = w.as_str().ok_or("closed_choice is an array of words")?;
        let ids = encode(w);
        if ids.len() != 1 {
            return Err(format!("closed_choice: « {w} » is {} tokens, not one", ids.len()));
        }
        if words.iter().any(|(_, t)| *t == ids[0]) {
            return Err(format!("closed_choice: « {w} » is the token of another word"));
        }
        words.push((w.to_string(), ids[0]));
    }
    Ok(words)
}

/// What a `closed_choice` decided: the word whose token has the highest logit, the probabilities of the words among
/// themselves (softmax over their logits) and `mass`, their whole probability in the model's distribution (how much
/// the model wanted to answer by one of them at all).
#[derive(Debug, Clone, PartialEq)]
pub struct Decision {
    pub word: String,
    pub token: u32,
    pub probabilities: Vec<(String, f64)>,
    pub mass: f64,
}

impl Decision {
    pub fn to_json(&self) -> Value {
        let p: serde_json::Map<String, Value> = self.probabilities.iter().map(|(w, p)| (w.clone(), json!(p))).collect();
        let confidence = self.probabilities.iter().find(|(w, _)| *w == self.word).map_or(0.0, |(_, p)| *p);
        json!({ "choice": self.word, "confidence": confidence, "probabilities": p, "mass": self.mass })
    }
}

pub fn closed_pick(logits: &[u16], words: &[(String, u32)]) -> Decision {
    let f = |t: u32| logits.get(t as usize).map_or(f32::NEG_INFINITY, |&h| herbert_chat::half16::to_f32(h)) as f64;
    let max_all = logits.iter().map(|&h| herbert_chat::half16::to_f32(h)).fold(f32::NEG_INFINITY, f32::max) as f64;
    let all: f64 = logits.iter().map(|&h| (herbert_chat::half16::to_f32(h) as f64 - max_all).exp()).sum();
    let best = words.iter().max_by(|a, b| f(a.1).partial_cmp(&f(b.1)).unwrap_or(std::cmp::Ordering::Equal).then(b.1.cmp(&a.1))).expect("closed_choice has words");
    let max = f(best.1);
    let sum: f64 = words.iter().map(|w| (f(w.1) - max).exp()).sum();
    let probabilities = words.iter().map(|w| (w.0.clone(), (f(w.1) - max).exp() / sum)).collect();
    let mass = words.iter().map(|w| (f(w.1) - max_all).exp()).sum::<f64>() / all;
    Decision { word: best.0.clone(), token: best.1, probabilities, mass }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Vision;

    /// Qwen4's choice of effort (its `chat_template.jinja`, the lines that read `enable_thinking` and `reasoning_effort`),
    /// its system line and its generation prompt; the whole template below when `HERBERT_QWEN4_DIR` is set.
    const QWEN4_EFFORT: &str = "{%- set enable_thinking = enable_thinking | default(none) -%}\
{%- set reasoning_effort = reasoning_effort | default(none) -%}\
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}{{- raise_exception('Unexpected reasoning effort') -}}{%- endif -%}\
{%- if enable_thinking is none -%}{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}\
{%- elif enable_thinking -%}{%- if reasoning_effort == 'off' -%}{{- raise_exception('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.') -}}{%- endif -%}\
{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}\
{%- else -%}{%- if reasoning_effort is not none and reasoning_effort != 'off' -%}{{- raise_exception('Conflicting thinking settings: enable_thinking=false') -}}{%- endif -%}{%- set effort = 'off' -%}{%- endif -%}\
{{- '<|im_start|>system\\nReasoning effort is set to ' + effort + '.<|im_end|>\\n' -}}\
{%- for m in messages -%}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' -}}{%- endfor -%}\
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n<think>' -}}{%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}{%- endif -%}";

    /// Qwen3.6's thinking switch (no effort): `enable_thinking`, true unless given false.
    const QWEN36_THINK: &str = "{%- for m in messages -%}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' -}}{%- endfor -%}\
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- if enable_thinking is defined and enable_thinking is false -%}{{- '<think>\\n\\n</think>\\n\\n' -}}{%- else -%}{{- '<think>\\n' -}}{%- endif -%}{%- endif -%}";

    fn render_body(t: &Template, body: Value) -> (Result<String, String>, bool) {
        let (kw, thinking) = template_kwargs(&body, herbert_chat::Family::Qwen, &t.source);
        (t.render_kwargs(&json!([{"role": "user", "content": "x"}]), None, &kw, true).map_err(|e| e.to_string()), thinking)
    }

    fn qwen4_efforts(t: &Template) {
        for e in ["off", "low", "high", "xhigh"] {
            // Only `reasoning_effort`: no `enable_thinking` added, hence no « Conflicting thinking settings » (400).
            let (p, thinking) = render_body(t, json!({"chat_template_kwargs": {"reasoning_effort": e}}));
            let p = p.unwrap_or_else(|m| panic!("effort {e}: {m}"));
            assert!(p.contains(&format!("Reasoning effort is set to {e}.")), "{e}: {p}");
            assert!(p.ends_with(if e == "off" { "<|im_start|>assistant\n<think></think>" } else { "<|im_start|>assistant\n<think>" }), "{e}: {p}");
            assert_eq!(thinking, e != "off", "{e}");
        }
        // `enable_thinking` alone, as before: true is high, false off; nothing given, the family's default (high).
        let (p, thinking) = render_body(t, json!({"chat_template_kwargs": {"enable_thinking": false}}));
        assert!(p.unwrap().contains("set to off.") && !thinking);
        let (p, thinking) = render_body(t, json!({"chat_template_kwargs": {"enable_thinking": true}}));
        assert!(p.unwrap().contains("set to high.") && thinking);
        let (p, thinking) = render_body(t, json!({}));
        assert!(p.unwrap().contains("set to high.") && thinking);
        // Both, agreeing: fine; in conflict: the template's error (a 400 in `Worker::answer` and `/apply-template`).
        let (p, thinking) = render_body(t, json!({"chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "low"}}));
        assert!(p.unwrap().contains("set to low.") && thinking);
        let (p, _) = render_body(t, json!({"chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "off"}}));
        assert!(p.unwrap_err().contains("Conflicting thinking settings"));
    }

    #[test]
    fn reasoning_effort_reaches_qwen4s_template() {
        qwen4_efforts(&Template::from_source(QWEN4_EFFORT.to_string(), herbert_chat::Family::Qwen).unwrap());
    }

    /// The whole template of the checkpoint (`HERBERT_QWEN4_DIR`, its `tokenizer-compat/`); skipped without it.
    #[test]
    fn reasoning_effort_reaches_qwen4s_own_template() {
        let Some(dir) = std::env::var_os("HERBERT_QWEN4_DIR") else { return };
        let t = Template::load(std::path::Path::new(&dir), herbert_chat::Family::Qwen).unwrap();
        assert!(t.source.contains("reasoning_effort"));
        qwen4_efforts(&t);
        eprintln!("reasoning_effort_reaches_qwen4s_own_template: ran on {dir:?}");
    }

    /// A template without efforts (Qwen3.6's): `off` is `enable_thinking: false`, the others true.
    #[test]
    fn reasoning_effort_maps_onto_enable_thinking_without_efforts() {
        let check = |t: &Template| {
            for (e, end) in [("off", "<think>\n\n</think>\n\n"), ("low", "<think>\n"), ("high", "<think>\n"), ("xhigh", "<think>\n")] {
                let (p, thinking) = render_body(t, json!({"chat_template_kwargs": {"reasoning_effort": e}}));
                let p = p.unwrap();
                assert!(p.ends_with(&format!("<|im_start|>assistant\n{end}")), "{e}: {p:?}");
                assert_eq!(thinking, e != "off");
            }
            let (p, _) = render_body(t, json!({"chat_template_kwargs": {"enable_thinking": false}}));
            assert!(p.unwrap().ends_with("<think>\n\n</think>\n\n"));
            let (p, _) = render_body(t, json!({}));
            assert!(p.unwrap().ends_with("assistant\n<think>\n"));
        };
        check(&Template::from_source(QWEN36_THINK.to_string(), herbert_chat::Family::Qwen).unwrap());
        // Qwen3.6's own (`HERBERT_QWEN36_DIR`); skipped without it.
        if let Some(dir) = std::env::var_os("HERBERT_QWEN36_DIR") {
            let t = Template::load(std::path::Path::new(&dir), herbert_chat::Family::Qwen).unwrap();
            assert!(!t.source.contains("reasoning_effort"));
            check(&t);
            eprintln!("reasoning_effort_maps_onto_enable_thinking_without_efforts: ran on {dir:?}");
        }
    }

    #[test]
    fn think_knobs_are_read_with_the_requests_defaults() {
        let s = Sampling { temperature: 0.6, top_k: 20, top_p: 0.95, min_p: 0.0, seed: 4 };
        assert!(think_sampling(&json!({"temperature": 0.6}), s).is_none());
        assert!(think_sampling(&json!({"think_temperature": null}), s).is_none());
        let t = think_sampling(&json!({"think_temperature": 0.9}), s).unwrap();
        assert_eq!((t.temperature, t.top_k, t.top_p, t.min_p, t.seed), (0.9, 20, 0.95, 0.0, 4));
        let t = think_sampling(&json!({"think_top_k": 5, "think_min_p": 0.1}), s).unwrap();
        assert_eq!((t.temperature, t.top_k, t.min_p), (0.6, 5, 0.1));
        // Inside an open `<think>` (ids 7 open, 8 close).
        assert!(inside_think(&[1, 2, 3, 7], 7, 8));
        assert!(!inside_think(&[1, 7, 8], 7, 8));
        assert!(!inside_think(&[1, 2, 3], 7, 8));
    }

    /// The draws of an answer whose sampler is switched by [`after_draw`] (as [`Gen::pick`] does after each token).
    fn draws(rows: &[Vec<u16>], first: Sampling, mut think: Option<(u32, Sampling)>) -> Vec<u32> {
        let mut s = Sampler::new(first);
        rows.iter()
            .map(|r| {
                let am = (0..r.len()).max_by(|&a, &b| herbert_chat::half16::to_f32(r[a]).total_cmp(&herbert_chat::half16::to_f32(r[b])).then(b.cmp(&a))).unwrap() as u32;
                let t = s.choose(am, r);
                after_draw(&mut s, &mut think, t);
                t
            })
            .collect()
    }

    /// `think_*`: the same knobs as the request's give the same tokens as without them; the switch falls on the token after
    /// `</think>`, the generator going on (one seed, one sequence).
    #[test]
    fn think_sampling_switches_after_the_closing_token() {
        let h = herbert_chat::half16::from_f32;
        const CLOSE: u32 = 3;
        // Six rows that think (token 1 best, then `</think>` best at row 5), then twenty flat-ish rows of the answer.
        let mut rows: Vec<Vec<u16>> = (0..5).map(|_| (0..16).map(|i| h(if i == 1 { 5.0 } else { (i % 5) as f32 * 0.2 })).collect()).collect();
        rows.push((0..16).map(|i| h(if i == CLOSE as usize { 9.0 } else { 0.0 })).collect());
        // (`</think>` never drawn in them, so that the rows without it below stay greedy throughout.)
        rows.extend((0..20).map(|k| (0..16).map(|i| h(if i == CLOSE as usize { -20.0 } else { ((i * 7 + k) % 11) as f32 * 0.3 })).collect::<Vec<u16>>()));
        let answer = Sampling { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 5 };
        // Same knobs inside and after: the same tokens, bit for bit.
        assert_eq!(draws(&rows, answer, Some((CLOSE, answer))), draws(&rows, answer, None));
        // Greedy inside `<think>`, then the answer's sampling: the argmax up to `</think>` included, then exactly the draws
        // a fresh sampler of the answer makes (greedy draws do not move the generator).
        let greedy = Sampling { temperature: 0.0, ..answer };
        let got = draws(&rows, greedy, Some((CLOSE, answer)));
        assert_eq!(&got[..6], &[1, 1, 1, 1, 1, CLOSE]);
        let fresh = draws(&rows[6..], answer, None);
        assert_eq!(&got[6..], &fresh[..]);
        assert_ne!(&got[6..], &draws(&rows[6..], greedy, None)[..], "the answer must be drawn, not greedy");
        // Without `</think>` drawn, the thinking knobs stay (here greedy to the end).
        let no_close: Vec<Vec<u16>> = rows.iter().take(5).cloned().chain(rows[6..].iter().cloned()).collect();
        assert_eq!(draws(&no_close, greedy, Some((CLOSE, answer))), draws(&no_close, greedy, None));
        // 0.9 inside, 0.6 after, one seed: the answer goes on from the state the thinking left.
        let hot = Sampling { temperature: 0.9, ..answer };
        let cool = Sampling { temperature: 0.6, ..answer };
        let mut hot_rows: Vec<Vec<u16>> = (0..10).map(|k| (0..16).map(|i| h(((i * 5 + k) % 7) as f32 * 0.4)).collect()).collect();
        hot_rows.push(rows[5].clone());
        hot_rows.extend(rows[6..].iter().cloned());
        let got = draws(&hot_rows, hot, Some((CLOSE, cool)));
        let at = got.iter().position(|&t| t == CLOSE).unwrap();
        let mut by_hand = Sampler::new(hot);
        let mut want: Vec<u32> = Vec::new();
        for (i, r) in hot_rows.iter().enumerate() {
            want.push(by_hand.choose(0, r));
            if i == at {
                by_hand.retune(cool);
            }
        }
        assert_eq!(got, want);
    }

    /// `return_progress`: what a prompt of 3 399 tokens, 496 of them reused, fed by pieces of 512 (then the final count
    /// after the last piece) sends, as llama-server b122 does: the first at the cache, one per piece, the last at the
    /// total, each count once; the chunk an empty assistant delta with `prompt_progress` in integers.
    /// Pins: a request starts from the longest pin it extends, when the live state and the snapshots give less; a prompt
    /// that is the pin itself (nothing left to feed) or that diverges inside it does not take it; a new prefix takes a free
    /// pin, else the one used least recently.
    #[test]
    fn a_closed_choice_is_read_from_the_first_logits() {
        let encode = |w: &str| match w {
            "oui" => vec![5],
            "non" => vec![7],
            "Non" => vec![7],
            _ => vec![1, 2],
        };
        let words = closed_choice(&json!(["oui", "non"]), encode).unwrap();
        assert_eq!(words, vec![("oui".to_string(), 5), ("non".to_string(), 7)]);
        assert!(closed_choice(&json!(["oui"]), encode).unwrap_err().contains("2 to 16"));
        assert!(closed_choice(&json!(["oui", "peut-être"]), encode).unwrap_err().contains("not one"));
        assert!(closed_choice(&json!(["non", "Non"]), encode).unwrap_err().contains("another word"));
        assert!(closed_choice(&json!("oui"), encode).is_err());
        // Logits: token 3 is the model's favourite, 7 beats 5 by ln 3: « non » at 0.75 among the two.
        let h = |v: f32| herbert_chat::half16::from_f32(v);
        let mut logits = vec![h(-10.0); 10];
        logits[3] = h(4.0);
        logits[5] = h(1.0);
        logits[7] = h(1.0 + 3f32.ln());
        let d = closed_pick(&logits, &words);
        assert_eq!((d.word.as_str(), d.token), ("non", 7));
        assert!((d.probabilities[1].1 - 0.75).abs() < 1e-2, "{:?}", d.probabilities);
        assert!(d.mass > 0.0 && d.mass < 0.25, "{}", d.mass);
        assert_eq!(d.to_json()["choice"], json!("non"));
    }

    #[test]
    fn a_request_starts_from_the_longest_pin_it_extends() {
        let pin = |tokens: &[u32], used| PinState { tokens: tokens.to_vec(), used };
        let pins = [pin(&[1, 2, 3], 5), pin(&[1, 2, 3, 4, 5], 2), pin(&[], 0), pin(&[9, 9], 7)];
        assert_eq!(pin_to_take(&pins, &[1, 2, 3, 4, 5, 6], 0), Some(1));
        assert_eq!(pin_to_take(&pins, &[1, 2, 3, 4, 5, 6], 5), None);
        assert_eq!(pin_to_take(&pins, &[1, 2, 3, 4, 5], 0), Some(0));
        assert_eq!(pin_to_take(&pins, &[1, 2, 3, 7, 5, 6], 0), Some(0));
        assert_eq!(pin_to_take(&pins, &[1, 2, 3, 7, 5, 6], 3), None);
        assert_eq!(pin_to_take(&pins, &[8, 2, 3], 0), None);
        assert_eq!(pin_to_replace(&pins), 2);
        assert_eq!(pin_to_replace(&pins[..2]), 1);
        assert_eq!(pin_to_replace(&[pin(&[1], 3), pin(&[2], 1), pin(&[3], 2)]), 1);
        // The end of the stable prefix in a Qwen prompt (`<|im_start|>` = 7): the opening of the first user message.
        let mut ids = vec![7];
        ids.extend(100..199);
        ids.extend([7, 50, 51, 7, 60]);
        assert_eq!(turn_cut(&ids, 7, 1), Some(100));
        assert_eq!(turn_cut(&ids, 7, 2), Some(103));
        assert_eq!((turn_cut(&ids, 7, 0), turn_cut(&ids, 7, 3)), (None, None));
        assert_eq!(turn_cut(&[7, 1, 7, 2], 7, 1), None);
    }

    #[test]
    fn the_prompt_progress_goes_from_the_cache_to_the_total() {
        let (total, cache, rows) = (3399, 496, 512);
        let mut p = Progress::new(total);
        let mut sent = Vec::new();
        // Two calls of the prefill (a snapshot cut at 2 048), as the worker makes them on a DeltaNet state.
        for (a, b) in [(cache, 2048), (2048, total)] {
            let pieces = (b - a).div_ceil(rows);
            for k in 0..pieces {
                sent.extend(p.at(piece_start(a, b, rows, k), k as f64));
            }
        }
        sent.extend(p.at(total, 9606.0));
        sent.extend(p.at(total, 9607.0));
        let processed: Vec<u64> = sent.iter().map(|v| v["processed"].as_u64().unwrap()).collect();
        assert_eq!(processed, [496, 1008, 1520, 2032, 2048, 2560, 3072, 3399]);
        assert!(sent.iter().all(|v| v["total"].as_u64() == Some(3399) && v["cache"].as_u64() == Some(496) && v["time_ms"].is_f64()));
        let c = progress_chunk(7, 1, "m", "f", sent[0].clone());
        assert_eq!(c["choices"][0]["delta"], json!({ "role": "assistant", "content": null }));
        assert_eq!((c["object"].as_str(), c["prompt_progress"]["processed"].as_u64()), (Some("chat.completion.chunk"), Some(496)));
        // An engine that does not say how long its pieces are: the start of each call, then the end.
        assert_eq!((piece_start(10, 90, 0, 0), piece_start(10, 90, 0, 3)), (10, 10));
        assert_eq!(piece_start(10, 90, 64, 2), 90);
    }

    #[test]
    fn a_reused_prefix_ends_after_an_image_on_its_tiles() {
        // `<bos><|turn>user\n<|image>` then 264 soft tokens (5..269), `<image|>` and the question: 283 tokens.
        let spans = [Span { start: 5, len: 264, kind: Kind::Image(0), rope: 264 }];
        assert_eq!(reuse_point(282, 32, &spans), 269);
        assert_eq!(reuse_point(282, 16, &spans), 269);
        assert_eq!(reuse_point(310, 32, &spans), 301);
        // Inside the image (a state cut off in the middle of it): before it.
        assert_eq!(reuse_point(200, 32, &spans), 5);
        // No image: the tiles counted from 0, as before.
        assert_eq!(reuse_point(282, 32, &[]), 256);
    }

    /// An image and a recording in one prompt: each placeholder replaced by its group, the keys of its soft tokens its own
    /// (another recording, other keys), a prefix reused never cut inside the recording; a count that does not match the
    /// placeholders, or a recording for a model without the tokens, refused.
    #[test]
    fn a_recording_takes_its_placeholder_as_an_image_does() {
        let (it, at) = ((Some(10), 11, Some(12)), (20, 21, 22));
        let im = Image { rgb: vec![0; 768 * 768 * 3], h: 768, w: 768, digest: 7, soft: None };
        let rec = |digest, samples| Recording { wave: vec![0.0; samples], rate: 16_000, seconds: samples as f64 / 16_000.0, digest };
        let v = Vision { patch: 16, pool: 3, max_soft: 280 };
        let count = |im: &Image| image::soft_tokens(im.h, im.w, v).map(|n| (n, n));
        let none = |_: &Image| -> Result<(usize, usize), String> { Err("no image tower".into()) };
        // `<bos> <|image|> x <|audio|> y`: 1 s of audio, 25 soft tokens.
        let ids = vec![2, 11, 5, 21, 6];
        let (out, spans) = expand_media(ids.clone(), Some(it), std::slice::from_ref(&im), &count, Some(at), &[rec(9, 16_000)], Some(Audio::GEMMA4)).unwrap();
        assert_eq!(out.len(), 5 - 2 + 2 + 256 + 2 + 25);
        assert_eq!((spans[0].start, spans[0].len, spans[0].kind), (2, 256, Kind::Image(0)));
        assert_eq!((spans[1].start, spans[1].len, spans[1].kind), (2 + 256 + 3, 25, Kind::Audio(0)));
        assert_eq!((out[1], out[2 + 256], out[2 + 256 + 2], out[spans[1].start - 1], out[spans[1].start + 25]), (10, 12, 20, 20, 22));
        assert!(out[spans[1].start..spans[1].start + 25].iter().all(|&k| k & 0x8000_0000 != 0));
        let (other, _) = expand_media(ids.clone(), Some(it), std::slice::from_ref(&im), &count, Some(at), &[rec(8, 16_000)], Some(Audio::GEMMA4)).unwrap();
        assert_eq!(out[..spans[1].start], other[..spans[1].start]);
        assert_ne!(out[spans[1].start..spans[1].start + 25], other[spans[1].start..spans[1].start + 25]);
        assert_eq!(reuse_point(spans[1].start + 10, 1, &spans), spans[1].start);
        // A recording alone, two placeholders for one, a model without the audio tokens.
        let (alone, s) = expand_media(vec![2, 21, 5], Some(it), &[], &none, Some(at), &[rec(9, 48_000)], Some(Audio::GEMMA4)).unwrap();
        assert_eq!((alone.len(), s.len(), s[0].len), (3 - 1 + 2 + 75, 1, 75));
        assert!(expand_media(vec![2, 21, 21], Some(it), &[], &none, Some(at), &[rec(9, 16_000)], Some(Audio::GEMMA4)).is_err());
        assert!(expand_media(vec![2, 21], Some(it), &[], &none, None, &[rec(9, 16_000)], Some(Audio::GEMMA4)).is_err());
    }

    /// A chat request's `input_audio` part reaches the template as its `<|audio|>` and the worker as its recording.
    #[test]
    fn a_chat_recording_is_collected_in_order() {
        let tone: Vec<i16> = (0..8_000).map(|i| (i % 50) as i16 * 100).collect();
        let part = json!({"type": "input_audio", "input_audio": {"data": base64::encode(crate::audio::tests::wav16(&tone, 1, 16_000)), "format": "wav"}});
        let messages = json!([{"role": "user", "content": [{"type": "text", "text": "Transcris :"}, part.clone()]}, {"role": "assistant", "content": "…"}, {"role": "user", "content": [part]}]);
        let got = audio::collect(&messages, Some(Audio::GEMMA4)).unwrap();
        assert_eq!((got.len(), got[0].wave.len(), got[0].digest == got[1].digest), (2, 8_000, true));
        assert_eq!(Audio::GEMMA4.soft_tokens(got[0].wave.len()), 13);
    }

    #[test]
    fn device_lost_is_seen_in_the_error() {
        let lost = error_body(500, "server_error", "Backend error: queue_submit: ERROR_DEVICE_LOST");
        let other = error_body(500, "server_error", "Backend error: the conversation reached the 32768 reserved positions");
        assert!(lost_device(false, &lost));
        assert!(!lost_device(false, &other));
        assert!(lost_device(true, &other));
        assert!(!lost_device(false, &error_body(400, "invalid_request_error", "messages is required")));
    }

    /// `/v1/embeddings`' inputs: strings, an array of parts for one input, an array of inputs; the parts' placeholders
    /// written in order unless the text has its own; media refused by a model that takes none.
    #[test]
    fn embedding_inputs_are_read() {
        let mut png = Vec::new();
        ::image::RgbImage::from_fn(2, 2, |_, _| ::image::Rgb([1, 2, 3])).write_to(&mut std::io::Cursor::new(&mut png), ::image::ImageFormat::Png).unwrap();
        let url = format!("data:image/png;base64,{}", base64::encode(&png));
        let img = json!({"type": "image_url", "image_url": {"url": url}});
        let wav = json!({"type": "input_audio", "input_audio": {"data": base64::encode(b"RIFF....WAVE"), "format": "wav"}});
        let text = |t: &str| json!({"type": "text", "text": t});
        let one = embedding_inputs(&json!("a"), (false, false)).unwrap();
        assert_eq!((one.len(), one[0].text.as_str(), one[0].media.len()), (1, "a", 0));
        assert_eq!(embedding_inputs(&json!(["a", "b"]), (false, false)).unwrap().len(), 2);
        let parts = embedding_inputs(&json!([text("x "), img.clone(), text(" y"), wav.clone()]), (true, true)).unwrap();
        assert_eq!((parts.len(), parts[0].text.as_str(), parts[0].media.len()), (1, "x <|image|> y<|audio|>", 2));
        let manual = embedding_inputs(&json!([[text("<|audio|> puis <|image|>"), img.clone(), wav.clone()], "z"]), (true, true)).unwrap();
        assert_eq!((manual.len(), manual[0].text.as_str(), manual[1].text.as_str()), (2, "<|audio|> puis <|image|>", "z"));
        assert!(matches!(manual[0].media[0], InputMedium::Image(_)));
        assert!(embedding_inputs(&json!([img.clone()]), (false, true)).is_err());
        assert!(embedding_inputs(&json!([wav]), (true, false)).is_err());
        assert!(embedding_inputs(&json!([]), (true, true)).is_err());
        assert!(embedding_inputs(&json!(3), (true, true)).is_err());
    }
}

/// The `n` largest logits of a step (in the engine's 16-bit format, widened to f32) with their probability after the
/// softmax over the whole vocabulary (computed in f64), largest first; ties keep the lower id first.
fn top_candidates(logits: &[u16], n: usize) -> Value {
    let f: Vec<f32> = logits.iter().map(|&h| herbert_chat::half16::to_f32(h)).collect();
    let max = f.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = f.iter().map(|&v| ((v as f64) - max).exp()).sum();
    let mut order: Vec<usize> = (0..f.len()).collect();
    order.sort_by(|&a, &b| f[b].partial_cmp(&f[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    let top: Vec<Value> = order.iter().take(n).map(|&i| json!({ "id": i, "logit": f[i], "prob": ((f[i] as f64) - max).exp() / sum })).collect();
    json!({ "top": top })
}

/// A vector of f32 as JSON numbers written with the fewest digits that give back the same f32 (as `f32`'s `Display`:
/// 9 significant digits at most), not those of its f64 widening (17): the same values for a client that reads them as
/// f32, half the bytes of an embedding's answer (1.39 → 0.7 MB for 64 vectors of 1024).
fn short_f32s(v: &[f32]) -> Value {
    Value::Array(v.iter().map(|x| x.to_string().parse::<f64>().ok().and_then(serde_json::Number::from_f64).map_or(Value::Null, Value::Number)).collect())
}

#[cfg(test)]
mod short_f32s_tests {
    /// Every value read back as f32 is the one written, in at most as many bytes as its f64 widening takes.
    #[test]
    fn short_f32s_give_back_the_same_f32() {
        let v: Vec<f32> = (0..20000).map(|i| ((i as f32 * 0.7731).sin() * 0.05) / (1.0 + (i % 7) as f32)).chain([0.0, -0.0, 1.0, 1e-30, -3.4e38]).collect();
        let s = super::short_f32s(&v).to_string();
        let back: Vec<f64> = serde_json::from_str(&s).unwrap();
        assert!(v.iter().zip(&back).all(|(a, b)| *a == *b as f32));
        assert!(s.len() < serde_json::json!(v).to_string().len());
    }
}
