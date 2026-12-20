//! The engine: the model on the device, one decode step recorded once and
//! resubmitted for every token.
//!
//! What `load` does: reads the checkpoint, uploads the weights (the
//! projections of one input fused into one matrix: `[q | k | v]`,
//! `[qkv | z | a | b]` of the DeltaNet, `[gate | up]`), allocates every state
//! and activation once, emits and builds the pipelines with the `Tuning` of
//! the device, and records the step of one token as a list of operations: the
//! copy of `(token, position)` from the host, the embedding, every layer, the
//! head, the argmax, the copy back.
//!
//! The step is a list of [`Op`] before it is a command buffer: the same list is
//! recorded plainly, or with a GPU timestamp after every operation
//! (`--profile`), which gives the time of each kernel family per token.
//!
//! The prompt goes by blocks of `prefill.block` rows (`vk/prefill.rs`: GEMMs,
//! row kernels, the DeltaNet walking its rows in order), the head on the last
//! row only; with `prefill.block=1` it goes token by token through the decode
//! step.
//!
//! `qwen3_5_moe` (Qwen3.5/3.6-35B-A3B): a layer's MLP is the shared expert (the dense MLP's kernels, `down` into its own
//! buffer), the router (`mlp.gate`, 16-bit), the route, the `top_k` experts' gate·up and SwiGLU·down on their Q4_0 (or int8)
//! stacks, their sum and the shared expert gated by `σ(shared_expert_gate · xn)` added to the residual (`vk/moe_kernels.rs`);
//! the prefill's experts grouped by expert (each expert's rows read once a block).
//!
//! LFM2 (`lfm2`, `lfm2_moe`): a short conv layer in a DeltaNet's places, its projection `[B | C | x]` alone, one kernel between
//! it and `out_proj` (`kernels::sconv_step`, `prefill::sconv_rows`); `lfm2_moe`'s expert layers without a dense MLP nor a shared
//! expert, the route `moe_kernels::route_lfm` (sigmoid, a bias per expert), the experts' sum added by `moe_kernels::lfm_out`.
//!
//! LFM3 (`lfm3`): LFM2's layers, and attention layers with a sliding window (`sliding_attention`: their own RoPE table and
//! the attention kernels' `AttnShape::window`), a gate per query head after `[q | k | v]` in the projection (applied by the
//! attention kernels), the zero-tail partial RoPE of the other attention layers (frequencies of zero in their table), and the
//! sandwich norms: the mixer's and the MLP's outputs into `xn` (16 bits) then normed and added (`prefill::rmsnorm_add_rows`).

use super::context::{vk_err, Gpu};
use super::kernels as kn;
use super::gemma_rows_kernels as rk;
use super::memory::{Arena, Buffer, Place};
use super::pipeline::{Pipeline, Range};
use super::tuning::Tuning;
use super::prefill as pf;
use super::dntc;
use super::types::{AttnShape, DeltaShape, Emitted, Out, STATE_ARGMAX, STATE_ROWS};
use crate::core::bf16::{as_bytes, Bf16};

#[path = "qwen4_mtp.rs"]
mod qwen4_mtp;
#[path = "qwen4_kv_trial.rs"]
mod qwen4_kv_trial;
use crate::core::config::Config;
use crate::core::error::{HerbertError, Result};
use crate::model::Checkpoint;
use ash::vk;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;
use crate::spv::ACT_BYTES;

/// The output of the DeltaNet projection: f32, or bf16 with the `bf16`
/// feature (the activations the DeltaNet keeps between kernels).
/// Operations per command buffer of `prefill.pipe=3`.
const PIPE_OPS: usize = 32;
const ACT_OUT: Out = if crate::spv::ACT_BF16 { Out::Bf16 } else { Out::F32 };
/// Rows of [`Engine::keep_warm`]'s block (Gemma's [`crate::vk::gemma::KEEP_WARM_ROWS`]).
const KEEP_WARM_ROWS: usize = crate::vk::gemma::KEEP_WARM_ROWS;
/// The token [`Engine::keep_warm`] feeds: any one, the DeltaNet's states are put back after and its K/V is overwritten by the
/// next token fed.
const KEEP_WARM_TOKEN: u32 = 0;

/// The int8 GEMM tiles `gemm.auto` times (`gemm.s8k` digits; Gemma's candidates too).
const GEMM_TILES: [u32; 9] = [22222, 22242, 22442, 24242, 24442, 41442, 42242, 42442, 44242];

/// The tiles RADV loses the device on: the kernel's compute ring times out on the first block (RX 7900 XTX, Mesa 25.0.7,
/// Qwen3.8-27B's prefill, 27 October 2026: `ring comp_1.3.0 timeout`, then a GPU reset, for each of the three; the six others
/// ran, 22222 1 145 tok/s down to 41442 124). AMD's Windows driver refuses to build the same three.
const RADV_LOST_TILES: [u32; 3] = [24442, 42442, 44242];

/// The tiles `gemm.auto` may time on `gpu`: [`GEMM_TILES`] but [`RADV_LOST_TILES`] under RADV.
pub(crate) fn gemm_tiles(gpu: &Gpu) -> Vec<u32> {
    let radv = gpu.name.contains("RADV");
    GEMM_TILES.into_iter().filter(|t| !(radv && RADV_LOST_TILES.contains(t))).collect()
}

static MTP_DEFAULT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Qwen4 on Intel: the adaptive MTP on by default in the engines loaded after (`--tune mtp.draft=0` still turns it off).
pub fn set_mtp_default(on: bool) {
    MTP_DEFAULT.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub struct Options {
    pub device: Option<String>,
    pub subgroup: Option<u32>,
    /// Positions the KV cache holds: the ceiling of a conversation.
    pub capacity: usize,
    pub dump_spv: Option<PathBuf>,
    /// `key=value` overrides of the device's [`Tuning`].
    pub tune: Vec<String>,
    /// Time every operation of the step with GPU timestamps.
    pub profile: bool,
    /// The caller reads the logits (sampling, `HERBERT_VK_TOP`): copied back
    /// after every step whatever `copy.logits` says.
    pub logits: bool,
    /// Gemma: the file of the cache of the Q4_0 copies (`vk::q4cache`), read when it matches the checkpoint, written otherwise.
    pub q4_cache: Option<PathBuf>,
    /// Gemma: the file of the `gemm.auto` measurements (`vk::gemmcache`), read when it holds this load's, added to otherwise.
    pub gemm_cache: Option<PathBuf>,
}

enum Mixer {
    Attention { qkv: Buffer, q_norm: Buffer, k_norm: Buffer, o: Buffer, k_cache: Buffer, v_cache: Buffer },
    /// `ab`: under `weights.mix` bit 4, the key of the `a`·`b` rows' own int8 copy (their columns of `proj` computed again from it).
    Delta { proj: Buffer, conv_w: Buffer, a_log: Buffer, dt_bias: Buffer, norm: Buffer, out: Buffer, conv_state: Buffer, rec_state: Buffer, ab: Option<Buffer>, mamba: Option<MambaBufs> },
}

/// Mamba2 (Granite 4) in a DeltaNet's places: the conv's biases and the skip `D`, f32.
#[derive(Clone, Copy)]
struct MambaBufs {
    conv_b: Buffer,
    d: Buffer,
}

struct Layer {
    input_norm: Buffer,
    post_norm: Buffer,
    gate_up: Buffer,
    down: Buffer,
    mixer: Mixer,
    /// `gemm.pack`: the prefill's copies of `gate_up`, `down` and the mixer's
    /// two projections (`proj`/`out` or `qkv`/`o`), packed for its GEMM.
    packed: Option<[Buffer; 4]>,
    /// No position in this layer's attention (SmolLM3's `no_rope_layers` 0): the RoPE kernel of no rotated dimension.
    no_rope: bool,
    /// `qwen3_5_moe`: the sparse MLP (`gate_up`/`down` are then the shared expert's).
    moe: Option<MoeLayer>,
    /// LFM3's sliding attention: its RoPE table (`Weights::cos_l`) and its window.
    sliding: bool,
    /// LFM3's sandwich norms (`post_operator_norm`, `post_ffn_norm`): the mixer's and the MLP's outputs normed before the residual.
    post_mix: Option<Buffer>,
    post_mlp: Option<Buffer>,
    /// Qwen4: the gated mixers of the residual streams around the mixer and the MLP, and the PLE (`vk::qwen4`).
    q4: Option<super::qwen4::LayerHc>,
}

/// A layer's sparse MLP: the router (`[experts][hidden]`, 16-bit), the shared expert's gate (`[hidden]`, 16-bit), and the keys
/// of the two expert stacks' quantised copies (`[experts · 2 · inter][hidden]`, `[experts · hidden][inter]`; never uploaded
/// in 16 bits).
#[derive(Clone, Copy)]
struct MoeLayer {
    router: Buffer,
    shared_gate: Buffer,
    gate_up: Buffer,
    down: Buffer,
    /// `lfm2_moe`: the bias per expert of the route's choice (f32 `[experts]`); no shared expert then (`shared_gate` a
    /// placeholder, the layer's dense MLP absent).
    expert_bias: Option<Buffer>,
}

/// The sparse MLP's activations, for `rows` rows: the router's scores (`[rows][experts]`), the routes (`[rows][2 · top_k]`
/// words), the experts' lists (`moe_kernels::gather`, the prefill's), their gate·up (`[rows][top_k][2 · inter]`) and outputs
/// (`[rows][top_k][hidden]`), their sum and the shared expert's output (`[rows][hidden]`).
#[derive(Clone, Copy)]
struct MoeActs {
    scores: Buffer,
    route: Buffer,
    lists: Buffer,
    egu: Buffer,
    decode_h: Option<Buffer>,
    ey: Buffer,
    esum: Buffer,
    sout: Buffer,
    /// The grouped GEMM's scratch (`moe.seg`, [`SegKernels`]): the segments (`[experts]` offsets, `[experts]` counts), each
    /// pair's packed row, the packed inputs of gate·up and of down, the int8 activations and their scales.
    seg: Option<SegActs>,
}

#[derive(Clone, Copy)]
struct SegActs {
    segs: Buffer,
    pos: Buffer,
    xp: Buffer,
    hp: Buffer,
    xq: Buffer,
    xs: Buffer,
}

/// The block's experts as Gemma's batch runs them (`gemma/batch.rs`, `moe.seg`): each expert's (row, slot) pairs packed into a
/// segment (`moe_kernels::segments`, `pack_rows`), the int8 tensor-core GEMM over the segments against the Q4_0 stacks
/// (`gemm_q4_khr_seg`), the SwiGLU on the packed rows, the same for down, the outputs summed back through `pos`
/// (`combine_packed`, the arithmetic of `combine`).
#[derive(Clone, Copy)]
struct SegKernels {
    segments: usize,
    pack: usize,
    quant_gu: usize,
    gemm_gu: usize,
    groups_gu: (u32, u32, u32),
    swiglu: usize,
    quant_dn: usize,
    gemm_dn: usize,
    groups_dn: (u32, u32, u32),
    combine: usize,
    /// `moe.seg=2`: gate·up and down on f16 cooperative matrices against the Q4_0 stacks, no int8 quantiser: `(pipe, bm, bn)`.
    coop: Option<[(usize, u32, u32); 2]>,
    /// Optional companion for tiles with at most 16 or 32 rows.
    short: [Option<(usize, u32, u32)>; 2],
    /// P1: the same with `moe.segts`, for blocks of at most `prefill.smallm` rows.
    coop_small: Option<[(usize, u32, u32); 2]>,
}

/// The sparse MLP's pipelines: the shared expert's `down` into its buffer, the router, the route, the experts' gate·up and
/// SwiGLU·down, their sum, the block's end; the prefill's also the lists (`gather`).
struct MoeKernels {
    shared_down: usize,
    router: usize,
    route: usize,
    gather: Option<usize>,
    gate_up: usize,
    down: usize,
    combine: usize,
    out: usize,
    /// Qwen4's decode forms (`q4.eu*`, `q4.ed*`, `q4.sdcl`): the experts' gate·up and down, each with its groups an expert,
    /// and the shared expert's down with its groups.
    opt: Option<[(usize, u32); 3]>,
    /// `q4.sdfuse`: the shared expert's down computes the SwiGLU of `gu` (`Pre::SwiGlu`), no `swiglu` dispatched.
    sd_fuse: bool,
    /// `q4.outfuse`: `combine` and `qwen_out` in one kernel (`moe_kernels::qwen_out_combine`) and its groups.
    out_fused: Option<(usize, u32)>,
    /// `q4.edswiglu`: the experts' SwiGLU dispatched once (`moe_kernels::swiglu_slots`), their down on a plain input.
    ed_swiglu: Option<usize>,
    /// The prefill's grouped GEMM of the experts (`moe.seg`).
    seg: Option<SegKernels>,
}

/// Qwen4's QSA indexer of one attention layer ([`super::qsa_kernels`]): `index_qk_proj` (the key of its Q4_0 copy), the two
/// norms, the raw keys of the incomplete group (a state) and the compressed keys.
#[derive(Clone)]
struct QsaLayer {
    qk: Buffer,
    qn: Buffer,
    kn: Buffer,
    tail: Buffer,
    /// The current lane's compressed keys, and each lane's (they follow the lanes as the K/V caches do; the tail is a state,
    /// in the snapshots).
    ck: Buffer,
    ck_lanes: Vec<Buffer>,
}

/// Qwen4's QSA indexer, mounted when the capacity passes the dense positions: its layers (by their K cache), scratch, pipelines.
struct Qsa {
    shape: super::qsa_kernels::QsaShape,
    layers: HashMap<vk::Buffer, QsaLayer>,
    /// `qk` of the block's rows (16-bit `[rows][qk_width]`), the decode's query heads (f32), the scores, the positions seen,
    /// the attention's state over them, the gathered K and V (`[kv_head][seen][hd]`).
    iq: Buffer,
    scores: Buffer,
    sel: Buffer,
    state_g: Buffer,
    kg: Buffer,
    vg: Buffer,
    mv_qk: (usize, u32),
    gemm_qk: Option<(usize, u32, u32)>,
    keys: usize,
    tail: usize,
    query: usize,
    score: usize,
    select: usize,
    gather: usize,
    /// The decode attention over the gathered rows (its capacity the positions seen).
    sdpa: (usize, Option<usize>),
    /// `qsa.direct`: the split attention reading K and V through `sel` in the caches (`gemma_rows_kernels::sdpa_split_sel`),
    /// without the gather; its combine is `sdpa.1`.
    sdpa_sel: Option<usize>,
    groups_max: u32,
    seen: u32,
    /// Blocks past the dense positions (`qsa.rows`, default 1): each row's state (`[rows][4]`) and its pipeline.
    rows_state: usize,
    rstate: Buffer,
    batch: QsaBatch,
}

/// The rows of a block past the dense positions taken `rows` at a time by the indexer's kernels and the gather (their batch
/// forms), each row's attention then over its own gathered rows.
struct QsaBatch {
    rows: u32,
    query: usize,
    score: usize,
    select: usize,
    gather: usize,
    iq: Buffer,
    /// Each row's scores and partial sums of the split attention (`[rows][…]`), so that the rows' attentions run side by side.
    sc: Buffer,
    part: Buffer,
    scores: Buffer,
    sel: Buffer,
    state_g: Buffer,
    kg: Buffer,
    vg: Buffer,
    /// `qsa.fuse`: the rows' split attentions in one dispatch (through `sel` with `qsa.direct`, else over `kg`/`vg`) and their
    /// combines in another (`gemma_rows_kernels::SplitRows`, `kernels::sdpa_combine_rows`).
    fused: Option<(usize, usize)>,
    /// Query heads a workgroup of `fused`'s attention (`qsa.gq`, else `sdpa.gq`).
    fused_gq: u32,
}

/// Bytes of one row's scores of the split decode attention over `seen` positions.
fn qsa_sc_bytes(attn: AttnShape, seen: u32, splits: u32) -> u64 {
    (attn.heads * splits * rk::split_chunk(seen, splits)) as u64 * 4
}

/// Bytes of one row's partial sums of the split decode attention.
fn qsa_part_bytes(attn: AttnShape, splits: u32) -> u64 {
    (attn.heads * splits * (attn.head_dim + 2)) as u64 * 4
}

/// Qwen4's MTP weights: its layer, its last mixer of the streams, `fc_embedding` and `fc_hidden` (keys of their Q4_0 copies),
/// `pre_fc_norm_embedding` (`[hidden]`) and `pre_fc_norm_hidden` (`[hc · hidden]`).
struct MtpW {
    layer: Layer,
    mixer: super::qwen4::HcW,
    fc_e: Buffer,
    fc_h: Buffer,
    norm_e: Buffer,
    norm_h: Buffer,
}

/// Qwen4's MTP pipelines: the norm of the 8 192 values of the streams (`hc_pre` over one stream of `hc · hidden`), `fc_hidden`
/// into the f32 streams, the embedding's norm, `fc_embedding`, the head over the first `vocab` rows and its argmax.
#[derive(Clone, Copy)]
struct MtpK {
    norm_h: usize,
    fc_f32: (usize, u32),
    norm_e: usize,
    fc: (usize, u32),
    head: (usize, u32),
    arg1: usize,
    arg2: usize,
    vocab: u32,
    /// The block form over a prompt's rows: the norm of each row's 8 192 values (`hc_pre_rows`, one stream).
    norm_rows: usize,
}

/// One operation of a recorded step.
#[derive(Clone)]
enum Op {
    /// `(token, position, -, rows)` from the host buffer into the device state,
    /// and the `n` tokens of a prefill block.
    CopyIn { tokens: u32 },
    Dispatch { pipe: usize, ranges: Vec<Range>, groups: u32 },
    /// A dispatch without the barrier after it: the next one touches other memory and runs beside it (`q4.overlap`).
    Free { pipe: usize, ranges: Vec<Range>, groups: u32 },
    /// The state and the logits back to the host.
    CopyOut,
    /// Qwen4's MTP verification ([`qwen4_mtp`]): a row's `(token, position, -, rows)` from its host buffer `io` into its device
    /// `state`, then a barrier.
    RowIn { io: Buffer, state: Buffer },
    /// A row's state back to its `io`, and its logits to its host copy when the engine keeps the logits.
    RowOut { state: Buffer, io: Buffer, logits: Buffer, logits_host: Buffer },
    /// End of a submission: what follows goes in the next command buffer
    /// (a prefill block cut every `prefill.split` layers).
    Split,
    /// `size` bytes of `src` into `dst` (the perplexity's targets in, its terms out), then a barrier.
    Copy { src: Buffer, dst: Buffer, size: u64 },
    /// `weights.host_stage=1`: a host layer's copies into the device slot (after the previous layer's reads and copies), then a
    /// barrier.
    Stage { copies: Vec<(vk::Buffer, vk::Buffer, vk::BufferCopy)> },
}

/// The perplexity's buffers ([`Engine::score_block`]), for `prefill.block` rows: the rows' targets (host and device), every row's
/// logits (16-bit), and per row `(−log p(target), target is the argmax)` (device and host).
struct Score {
    target_host: Buffer,
    target: Buffer,
    logits: Buffer,
    out: Buffer,
    out_host: Buffer,
}

/// The weights on the device.
struct Weights {
    embed: Buffer,
    lm_head: Buffer,
    final_norm: Buffer,
    cos: Buffer,
    sin: Buffer,
    /// LFM3's sliding layers' RoPE table (their base, every pair); 16-byte placeholders otherwise.
    cos_l: Buffer,
    sin_l: Buffer,
    layers: Vec<Layer>,
    /// The Q4_0 (`weights.q4`) and int8 (`weights.q8`) copies of the matrices, by the 16-bit buffer they stand for:
    /// `(buffer, scales' offset)`, the layouts of `vk::quant`. The decode's matvecs read them (`Engine::qmode`).
    q4: HashMap<vk::Buffer, (Buffer, u64)>,
    q8: HashMap<vk::Buffer, (Buffer, u64)>,
    /// The Q4_0 copies by tiles of 64 columns and 64 of K (`gemm.tuile`), the same layout otherwise (data, scales' offset).
    q4t: HashMap<vk::Buffer, (Buffer, u64)>,
    expanded: HashMap<vk::Buffer, Buffer>,
    /// The matrices `weights.mix` keeps in int8 per block of 32 (their copy in `q8`) while the others are Q4_0.
    mixed: std::collections::HashSet<vk::Buffer>,
    mixed_rows: std::collections::HashSet<vk::Buffer>,
    /// Qwen4: the model's last mixer of the streams, which feeds the head (no final norm).
    hc_mixer: Option<super::qwen4::HcW>,
}

/// A matrix to quantise: its name (the cache's key), the 16-bit buffer it stands for (a 16-byte placeholder when the 16-bit
/// weights are not uploaded), its rows as the checkpoint's tensors joined along N (`None`: that many zero values, the DeltaNet
/// projection's padding), and its shape `n × k`.
struct QMat {
    name: String,
    key: Buffer,
    parts: Vec<(Option<String>, usize)>,
    n: usize,
    k: usize,
    /// Kept in int8 per block of 32 next to the Q4_0 copies of the others (`weights.mix`): its Q4_0 copy is built for the cache
    /// but not uploaded.
    int8: bool,
    row8: bool,
    /// Only an int8 copy, no Q4_0 one, not in the cache (`weights.mix` bit 4: the DeltaNet's `a`·`b` rows, also in `proj`).
    only8: bool,
    /// Its rows of zeros left out of the Q4 cache's fingerprint too (Qwen4's `[down; inject]`, padded for the block's GEMMs:
    /// the cache of the copies without the padding stays valid).
    pad_unkeyed: bool,
    /// Its copies in the host's memory, read by the device over the bus (`weights.embed_host`, `weights.host_layers`).
    host: bool,
}

/// Where the Q4_0 copies of `model_dir` are cached, next to the f16 cache (`~/.cache/herbert/<model>/`), unless `HERBERT_CACHE=0`
/// or `--q4-cache FILE` says otherwise.
fn q4_cache_path(model_dir: &Path, o: &Options) -> Option<PathBuf> {
    q4_cache_file(model_dir, o, "qwen35_q4_0_v1.hvkq4")
}

/// The autotune's cache (`vk::tunecache`): `autotune_v1.json` next to the Q4 cache, or, with `--q4-cache FILE`, `FILE.autotune.json`.
/// It must not be `FILE` itself: the JSON written over the Q4 copies made every load quantise again (a service passes
/// `--q4-cache`; 62 of the 81 s of an E4B load on the RX 9060 XT, 27 October 2026).
pub(crate) fn tune_cache_file(model_dir: &Path, o: &Options) -> Option<PathBuf> {
    match &o.q4_cache {
        Some(p) if p.as_os_str().is_empty() => None,
        Some(p) => {
            let mut f = p.as_os_str().to_owned();
            f.push(".autotune.json");
            Some(PathBuf::from(f))
        }
        None => q4_cache_file(model_dir, o, "autotune_v1.json"),
    }
}

/// The Q4 cache `file` of `model_dir` under `~/.cache/herbert/<model>/` (`$HERBERT_CACHE_DIR/<model>/` when set): `o.q4_cache`
/// when given (an empty path: no cache), none under `HERBERT_CACHE=0`. Qwen's and Gemma's.
pub(crate) fn q4_cache_file(model_dir: &Path, o: &Options, file: &str) -> Option<PathBuf> {
    if let Some(p) = &o.q4_cache {
        return (!p.as_os_str().is_empty()).then(|| p.clone());
    }
    if std::env::var("HERBERT_CACHE").map(|v| v.trim() == "0").unwrap_or(false) {
        return None;
    }
    let name = model_dir.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| "unknown".into());
    // `HERBERT_CACHE_DIR=DIR`: the caches under DIR/<model>/ (a disk with room for a large model's copies).
    if let Some(dir) = std::env::var_os("HERBERT_CACHE_DIR").filter(|d| !d.is_empty()) {
        return Some(PathBuf::from(dir).join(name).join(file));
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
    Some(PathBuf::from(home).join(".cache").join("herbert").join(name).join(file))
}

/// The Q4_0 copies (`want_q4`, read from the cache at `cache` when it was made for these matrices and this checkpoint, built and
/// written there otherwise) and the int8 ones (`q8_mode` 1 per block, 2 per row; built), by key buffer.
#[allow(clippy::type_complexity)]
type HostMatrix = (Vec<u8>, u64, f64, f64);
type HostSet = (String, HashMap<String, HostMatrix>);
thread_local! {
    static LAB_HOST: std::cell::RefCell<Option<HostSet>> = const { std::cell::RefCell::new(None) };
}

/// Share immutable, unpacked Q4 bytes during a sequential laboratory sweep.
/// The caller keeps a single checkpoint fixed throughout. No file is written.
/// Only host copies survive the destruction of each Vulkan device.
pub fn with_resident_q4<R>(f: impl FnOnce() -> R) -> R {
    struct Scope;
    impl Drop for Scope {
        fn drop(&mut self) { LAB_HOST.with(|v| { v.borrow_mut().take(); }); }
    }
    LAB_HOST.with(|v| {
        assert!(v.borrow().is_none());
        *v.borrow_mut() = Some(Default::default());
    });
    let _scope = Scope;
    f()
}

fn build_copies(arena: &mut Arena, gpu: &Gpu, ck: &Checkpoint, mats: &[QMat], want_q4: bool, q8_mode: u32, cache: Option<PathBuf>, tuiles: &[(usize, usize)], frag: u32, refine: bool, single: bool, expand:u32, expanded:&mut HashMap<vk::Buffer, Buffer>) -> Result<(HashMap<vk::Buffer, (Buffer, u64)>, HashMap<vk::Buffer, (Buffer, u64)>, HashMap<vk::Buffer, (Buffer, u64)>)> {
    let (mut w4, mut w8, mut w4t) = (HashMap::new(), HashMap::new(), HashMap::new());
    let expand_role = |m:&QMat| {
        let role=match m.name.split_once('.').map(|(_,role)|role) {
            Some("proj"|"out") => 2,
            Some("qkv"|"o") => 4,
            Some("gate_up"|"down") => 8,
            _ => 0,
        };
        role!=0 && (expand & (1|role))!=0
    };
    if !want_q4 && q8_mode == 0 {
        return Ok((w4, w8, w4t));
    }
    // The tensors of each matrix as the checkpoint has them: lent from the mapping (bf16 checkpoints) or converted.
    let mut raws: Vec<Vec<(String, std::borrow::Cow<'_, [u8]>)>> = Vec::with_capacity(mats.len());
    for m in mats {
        let mut v = Vec::with_capacity(m.parts.len());
        for (t, len) in &m.parts {
            v.push(match t {
                Some(t) => (t.clone(), ck.raw_bf16(t, *len)?),
                None => ("zeros".to_string(), std::borrow::Cow::Owned(vec![0u8; 2 * len])),
            });
        }
        raws.push(v);
    }
    // A matrix's rows in one slice: lent when it is one tensor, joined otherwise.
    fn joined<'a>(r: &'a [(String, std::borrow::Cow<'_, [u8]>)]) -> std::borrow::Cow<'a, [u8]> {
        if r.len() == 1 {
            std::borrow::Cow::Borrowed(&*r[0].1)
        } else {
            std::borrow::Cow::Owned(r.iter().map(|(_, b)| &**b).collect::<Vec<&[u8]>>().concat())
        }
    }
    if want_q4 {
        let t0 = Instant::now();
        // The rows of zeros a matrix ends with (the DeltaNet projection's `proj.pad`, which follows the GEMM's tile) are left out of
        // the quantisation and of the cache, a zero-length part of zeros in their place, and appended to the bytes (`pad_q4`):
        // one cache whatever the padding.
        let zero_rows = |m: &QMat| m.parts.iter().rev().take_while(|(t, _)| t.is_none()).map(|(_, len)| len / m.k).sum::<usize>();
        let lead = |m: &QMat, r: &[(String, std::borrow::Cow<'_, [u8]>)]| r.len() - m.parts.iter().rev().take_while(|(t, _)| t.is_none()).count();
        let sources: Vec<(String, Vec<(String, &[u8])>, usize, usize)> = mats
            .iter()
            .zip(&raws)
            .filter(|(m, _)| !m.only8)
            .map(|(m, r)| {
                let mut parts: Vec<(String, &[u8])> = r[..lead(m, r)].iter().map(|(t, b)| (t.clone(), &**b)).collect();
                if lead(m, r) < r.len() && !m.pad_unkeyed {
                    parts.push(("zeros".to_string(), &[]));
                }
                (m.name.clone(), parts, m.n - zero_rows(m), m.k)
            })
            .collect();
        // An adapted checkpoint (`model::adapt`): the adaptation's version in the fingerprint, a matrix of no bytes that only
        // names it, so that a cache of an earlier adaptation is stale; Qwen3.5's fingerprint unchanged.
        let quantizer = if refine { "Q36 Q4 clip8 ls5 v1" } else { super::q4cache::QUANTIZER };
        let cache = cache.map(|p| if refine { p.with_file_name(format!("{}.q36clip8ls5",p.file_name().unwrap().to_string_lossy())) } else { p });
        let resident = cache.is_none() && LAB_HOST.with(|v| v.borrow().is_some());
        // A sweep may cross the QSA threshold. Those ten optional projections
        // are always read anew, never included in the resident host set.
        let mut common = Vec::new();
        let fingerprint_sources = if resident {
            common.extend(sources.iter().filter(|(k, ..)| !k.ends_with(".qsa.qk")).cloned());
            &common
        } else { &sources };
        let fp = (resident || cache.is_some()).then(|| match ck.adaptation() {
            Some(v) => {
                let mut with = fingerprint_sources.clone();
                with.push((v.to_string(), Vec::new(), 0, 0));
                super::q4cache::fingerprint_for(quantizer, &with)
            }
            None => super::q4cache::fingerprint_for(quantizer, fingerprint_sources),
        });
        let mut host = if resident { LAB_HOST.with(|v| v.borrow_mut().take()) } else { None };
        if let Some((id, _)) = &mut host {
            let key = format!("{:?}/{}", ck.dir, fp.as_ref().unwrap());
            if !id.is_empty() && *id != key {
                return Err(HerbertError::Config("resident sweep changed checkpoint or quantizer".into()));
            }
            *id = key;
        }
        let opened = match (&cache, &fp) {
            (Some(path), Some(fp)) if path.exists() => match super::q4cache::Q4Cache::open_for(path, fp, quantizer) {
                Ok(Ok(c)) => Some(c),
                Ok(Err(why)) => {
                    eprintln!("[q4cache] {}: {why}: built again and rewritten", path.display());
                    None
                }
                Err(e) => {
                    eprintln!("[q4cache] {}: {e}: built again and rewritten", path.display());
                    None
                }
            },
            _ => None,
        };
        let mut writer = match (&cache, &opened) {
            (Some(path), None) => match path.parent().map(std::fs::create_dir_all).transpose().map_err(HerbertError::from).and_then(|_| super::q4cache::Writer::create(path)) {
                Ok(w) => Some(w),
                Err(e) => {
                    eprintln!("[q4cache] {}: {e}: not written", path.display());
                    None
                }
            },
            _ => None,
        };
        let (mut ss_w, mut ss_e, mut bytes_all, mut from_cache) = (0f64, 0f64, 0u64, 0usize);
        for (m, r) in mats.iter().zip(&raws).filter(|(m, _)| !m.only8) {
            let (zr, n) = (zero_rows(m), m.n - zero_rows(m));
            let place = if m.host { Place::Host } else { Place::Device };
            if m.int8 && !resident && cache.is_none() && single && m.name.contains(".experts.") {
                // In a one-shot hybrid load these stacks are used only in Q8.
                continue;
            }
            let expert_pack = frag % 20 >= 10 && m.name.contains(".experts.");
            let by_tiles = expert_pack || !m.host && m.n.is_multiple_of(64) && m.k.is_multiple_of(64) && tuiles.contains(&(m.k, m.n));
            let pack_up = |arena: &mut Arena, bytes: &[u8], so: u64| -> Result<(Buffer, u64)> {
                let (dl, sl) = (m.n * m.k / 2, m.n * m.k / 16);
                if expert_pack {
                    let all = super::q36_wmma::pack_mode(bytes, so as usize, m.n, m.k, frag < 20);
                    return Ok((arena.alloc_with(gpu, &all, Place::Device)?, so));
                }
                let (pw, ps) = super::probe::pack_q4_tiles(&bytes[..dl], &bytes[so as usize..so as usize + sl], m.n, m.k, 64, 2);
                let mut all = vec![0u8; bytes.len()];
                all[..dl].copy_from_slice(&pw);
                all[so as usize..so as usize + sl].copy_from_slice(&ps);
                Ok((arena.alloc_with(gpu, &all, Place::Device)?, so))
            };
            let mut tiles: Option<(Buffer, u64)> = None;
            let mut up = |arena: &mut Arena, bytes: &[u8], so: u64| -> Result<(Buffer, u64)> {
                if by_tiles {
                    tiles = Some(if zr == 0 {
                        pack_up(arena, bytes, so)?
                    } else {
                        let (padded, so) = super::quant::pad_q4(bytes, so, n, m.k, zr);
                        pack_up(arena, &padded, so)?
                    });
                }
                if expand_role(m) {
                    let mut half=super::quant::expand_q36(bytes,so,n,m.k,false);
                    half.resize(m.n*m.k,0);
                    expanded.insert(m.key.buf,arena.alloc_with(gpu,as_bytes(&half),Place::Device)?);
                }
                if single && expert_pack {
                    // Both maps are aliases. The arena owns this allocation once.
                    return Ok(tiles.expect("expert tile"));
                }
                if zr == 0 {
                    return Ok((arena.alloc_with(gpu, bytes, place)?, so));
                }
                let (padded, so) = super::quant::pad_q4(bytes, so, n, m.k, zr);
                Ok((arena.alloc_with(gpu, &padded, place)?, so))
            };
            let borrowed = host.as_ref().and_then(|(_, matrices)| matrices.get(&m.name))
                .map(|(bytes, so, sw, se)| (bytes.as_slice(), *so, *sw, *se));
            let qb = match borrowed.or_else(|| opened.as_ref().and_then(|c| c.get(&m.name, n, m.k))) {
                Some((bytes, so, sw, se)) => {
                    from_cache += 1;
                    (ss_w, ss_e, bytes_all) = (ss_w + sw, ss_e + se, bytes_all + bytes.len() as u64);
                    if m.int8 {
                        continue;
                    }
                    up(arena, bytes, so)?
                }
                None => {
                    let (bytes, so, sw, se) = super::quant::quantize_q4_fit(&joined(&r[..lead(m, r)]), n, m.k, refine);
                    (ss_w, ss_e, bytes_all) = (ss_w + sw, ss_e + se, bytes_all + bytes.len() as u64);
                    if let Some(w) = writer.as_mut() {
                        if let Err(e) = w.add(&m.name, n, m.k, so, sw, se, &bytes) {
                            eprintln!("[q4cache] {e}: not written");
                            writer.take().expect("writer").abandon();
                        }
                    }
                    let uploaded = if m.int8 { None } else { Some(up(arena, &bytes, so)?) };
                    if let Some((_, matrices)) = &mut host {
                        if !m.name.ends_with(".qsa.qk") { matrices.insert(m.name.clone(), (bytes, so, sw, se)); }
                    }
                    let Some(buf) = uploaded else { continue };
                    buf
                }
            };
            w4.insert(m.key.buf, qb);
            if let Some(t) = tiles {
                w4t.insert(m.key.buf, t);
            }
        }
        if resident { LAB_HOST.with(|v| *v.borrow_mut() = host); }
        let how = match (&cache, &opened) {
            _ if resident => format!("{from_cache} from resident host weights"),
            (Some(p), Some(_)) if from_cache == sources.len() => format!("read from {}", p.display()),
            (Some(p), Some(_)) => format!("{from_cache} read from {}, the others built,", p.display()),
            _ => "built".into(),
        };
        eprintln!("[q4] {} Q4_0 weight matrices ({} MiB) {how} in {:.1} s, relative RMS error {:.2e}", sources.len(), bytes_all >> 20, t0.elapsed().as_secs_f64(), (ss_e / ss_w.max(f64::MIN_POSITIVE)).sqrt());
        if let (Some(w), Some(fp), Some(path)) = (writer, &fp, &cache) {
            let t1 = Instant::now();
            match w.finish_for(fp, quantizer) {
                Ok(b) => eprintln!("[q4cache] {} written ({} MiB, fingerprint {fp}) in {:.1} s", path.display(), b >> 20, t1.elapsed().as_secs_f64()),
                Err(e) => eprintln!("[q4cache] {}: {e}: not written", path.display()),
            }
        }
    }
    if q8_mode != 0 || mats.iter().any(|m| m.int8) {
        let t0 = Instant::now();
        let (mut bytes_all, mut count) = (0u64, 0usize);
        // Keep only the dense companions of the resident Q4 set. A standalone
        // Q8 model can exceed the remaining host memory and bypasses this.
        let mut host8 = if want_q4 && expand == 0 { LAB_HOST.with(|v| v.borrow_mut().take()) } else { None };
        let mut hits=0;
        for (m, r) in mats.iter().zip(&raws) {
            // The matrices `weights.mix` keeps in int8: per block of 32, whatever `weights.q8` says of the others.
            let mode = if m.row8 { 2 } else if m.int8 { 1 } else { q8_mode };
            if mode == 0 {
                continue;
            }
            let key = format!("Q8/{mode}/{}/{}/{}",m.name,m.n,m.k);
            let reuse = !m.only8 && !m.name.contains(".experts.") && host8.is_some();
            if reuse {
                if let Some((bytes,so,_,_)) = host8.as_ref().and_then(|(_,store)|store.get(&key)) {
                    bytes_all += bytes.len() as u64;
                    count += 1;
                    hits += 1;
                    w8.insert(m.key.buf, (arena.alloc_with(gpu, bytes, if m.host { Place::Host } else { Place::Device })?, *so));
                    continue;
                }
            }
            let (bytes, so) = super::quant::quantize_q8(&super::quant::bf16_to_f16_parallel(&joined(r)), m.n, m.k, mode == 2);
            (bytes_all, count) = (bytes_all + bytes.len() as u64, count + 1);
            if single && frag < 20 && m.name.contains(".experts.") {
                let packed=super::qwen4_expert8::pack(&bytes,so as usize,m.n,m.k);
                let buf=arena.alloc_with(gpu,&packed,Place::Device)?;
                w8.insert(m.key.buf,(buf,so));
                w4t.insert(m.key.buf,(buf,so));
                continue;
            }
            if expand_role(m) {
                let half=super::quant::expand_q36(&bytes,so,m.n,m.k,true);
                expanded.insert(m.key.buf,arena.alloc_with(gpu,as_bytes(&half),Place::Device)?);
            }
            w8.insert(m.key.buf, (arena.alloc_with(gpu, &bytes, if m.host { Place::Host } else { Place::Device })?, so));
            if reuse {
                if let Some((_, store)) = &mut host8 {
                    store.insert(key,(bytes,so,0.,0.));
                }
            }
        }
        if host8.is_some() {
            eprintln!("[lab] {hits} resident Q8 matrices");
            LAB_HOST.with(|v| *v.borrow_mut() = host8);
        }
        eprintln!("[q8] {count} int8 weight matrices ({} MiB, {}) built in {:.1} s", bytes_all >> 20, if q8_mode == 2 { "per row" } else if mats.iter().any(|m| m.row8) { "row or block, see weights.row8" } else { "per block of 32" }, t0.elapsed().as_secs_f64());
    }
    if single {
        eprintln!("[q36] shared 16 x 32 layout for {} expert matrices",w4t.len());
    } else if !w4t.is_empty() {
        eprintln!("[q4] {} matrices again by tiles of {} ({} MiB)", w4t.len(), if frag % 20 >= 10 { "16 x 32" } else { "64 x 64" }, w4t.values().map(|v: &(Buffer, u64)| v.0.size).sum::<u64>() >> 20);
    }
    Ok((w4, w8, w4t))
}

/// Activations and scratch, sized for `rows` rows (the prefill block).
#[derive(Clone, Copy)]
struct Acts {
    state: Buffer,
    io: Buffer,
    tokens: Buffer,
    tokens_host: Buffer,
    x: Buffer,
    xn: Buffer,
    qkv: Buffer,
    scores: Buffer,
    attn_out: Buffer,
    sdpa_partial: Buffer,
    gu: Buffer,
    h: Buffer,
    proj: Buffer,
    gates: Buffer,
    dn_out: Buffer,
    dn_y: Buffer,
    /// The per-(chunk, head) operators of the two-pass chunked recurrence.
    dn_prep: Buffer,
    /// `rec.chunk=4`: the chunk operators (bf16) and `Γ_C` (f32) of every
    /// (chunk, value head) of a block.
    tc_mat: Buffer,
    tc_vec: Buffer,
    logits: Buffer,
    logits_host: Buffer,
    partial: Buffer,
    /// The quantised prefill GEMMs' activations: the block's rows in u8, and their scales.
    xq: Buffer,
    xs: Buffer,
    /// `weights.mix` bit 4: a block's `a`·`b` columns from their int8 copy (`[rows][ab_rows]`), before `dn_ab_scatter`.
    ab_out: Buffer,
    /// `qwen3_5_moe`.
    moe: Option<MoeActs>,
    /// `norm.fuse=1`: the other residual buffer (`[hidden]`), the decode's residual going from one to the other at each sandwich
    /// norm folded into a projection.
    xr: Buffer,
    /// Qwen4's.
    q4: Option<super::qwen4::Acts4>,
}

/// The pipelines of one decode step.
struct DecodeKernels {
    embed: usize,
    norm: usize,
    gate_up: usize,
    swiglu: usize,
    down: usize,
    qkv: usize,
    rope: usize,
    /// The RoPE kernel without rotation (`Layer::no_rope`), when a layer asks for it.
    rope_nope: Option<usize>,
    sdpa: (usize, Option<usize>),
    o: usize,
    delta: Option<[usize; 6]>,
    head: usize,
    arg1: usize,
    arg2: usize,
    /// With `fuse.norm`: the projections that compute their input's norm.
    fused_norm: Option<FusedNorm>,
    /// With `fuse.swiglu`: `down` computing the SwiGLU.
    down_swiglu: Option<usize>,
    /// With `fuse.dn`: conv + L2 + gates, and `out_proj` computing the gated norm.
    fused_dn: Option<(usize, usize)>,
    /// `weights.mix` bit 4: the `a`·`b` rows from their int8 copy, written over `proj`'s.
    ab: Option<usize>,
    /// `qwen3_5_moe`: the sparse MLP's.
    moe: Option<MoeKernels>,
    /// LFM3's.
    lfm3: Option<Lfm3Decode>,
    /// Qwen4's.
    q4: Option<super::qwen4::Kernels4>,
}

/// LFM3's decode pipelines: the sliding layers' attention (as `sdpa`), the products whose output is normed before the residual
/// (16 bits out, into `xn`): `o`, the short conv's `out_proj`, `down` (or `down` computing the SwiGLU), and the sandwich norm.
struct Lfm3Decode {
    sdpa_sw: (usize, Option<usize>),
    o_b: usize,
    out_b: Option<usize>,
    down_b: usize,
    down_swiglu_b: Option<usize>,
    norm_add: usize,
    /// `norm.fuse=1`: the fused-norm projections computing the pending sandwich norm first (`kernels::Pre::NormAdd`).
    fused_add: Option<FusedAdd>,
}

/// [`FusedNorm`]'s projections with the sandwich norm before their own (`norm.fuse=1`).
struct FusedAdd {
    qkv: usize,
    proj: Option<usize>,
    gate_up: usize,
    head: usize,
}

/// LFM3's prefill pipelines, as [`Lfm3Decode`]'s on the rows of a block (16-bit GEMMs; the quantised ones are in `q`).
struct Lfm3Prefill {
    sdpa_sw: usize,
    o_b: usize,
    out_b: Option<usize>,
    down_b: usize,
    norm_add: usize,
}

/// The decode attention's pipelines for `attn` (its window, if any): one group per head (`split` 0), or `split` slices with `gq`
/// query heads a workgroup (0: `kernels::sdpa_split`, else `gemma_rows_kernels::sdpa_split_gqs`), joined by `sdpa_combine`.
fn decode_sdpa(attn: AttnShape, sg: u32, split: u32, gq: u32) -> (Emitted, Option<Emitted>) {
    if split == 0 {
        (kn::sdpa_decode(attn, sg), None)
    } else if gq > 0 {
        (rk::sdpa_split_gqs(attn.heads, attn.kv_heads, attn.head_dim, attn.capacity, attn.window, split, gq, attn.q_stride(), attn.scale, sg), Some(kn::sdpa_combine(attn, sg, split)))
    } else {
        (kn::sdpa_split(attn, sg, split), Some(kn::sdpa_combine(attn, sg, split)))
    }
}

struct FusedNorm {
    qkv: usize,
    proj: Option<usize>,
    ab: Option<usize>,
    gate_up: usize,
    head: usize,
}

/// The pipelines of a prefill block.
struct PrefillKernels {
    embed: usize,
    norm: usize,
    gate_up: usize,
    swiglu: usize,
    down: usize,
    qkv: usize,
    rope: usize,
    /// The RoPE kernel without rotation (`Layer::no_rope`), when a layer asks for it.
    rope_nope: Option<usize>,
    sdpa: usize,
    o: usize,
    delta: Option<[usize; 6]>,
    /// With `rec.chunk=2`: the first pass of the two-pass chunked recurrence
    /// (the second is `delta[3]`).
    chunk_prep: Option<usize>,
    /// With `rec.chunk=4`: the chunk operators of the tensor-core recurrence
    /// (the state pass is `delta[3]`).
    tc_prep: Option<usize>,
    /// The quantised GEMMs of the projections (step 5), by `(k, n, block of at least 1 024 rows, format, output)`: empty when the
    /// prefill reads the 16-bit weights.
    q: Vec<((u32, u32, bool, u32, Out), QGemm)>,
    /// `gemm.tuile`: by `(k, n, least rows, output)`, the GEMM and which of its operands it reads by tiles.
    qt: Vec<((u32, u32, u32, Out), QGemm, pf::GemmMem)>,
    /// `gemm.coopq4=1`: the projections on 16-bit cooperative matrices against their Q4_0 copies (`prefill::gemm_coop_q4`, the
    /// weights dequantised into workgroup memory, no int8 quantiser), by `(k, n, output)`: `(pipe, bm, bn)`.
    cq: Vec<((u32, u32, Out), (usize, u32, u32))>,
    /// P1: the same with `gemm.coopq4ts`, for blocks of at most `prefill.smallm` rows (the shapes it takes).
    cq_small: Vec<((u32, u32, Out), (usize, u32, u32))>,
    /// P1(c): `gemm.coopq4ks=S` under `prefill.smallm`: by `(k, n, output)`, the GEMM over S slices of K into `split_pk`, its
    /// reduction, `(bm, bn, S)`.
    cq_split: Vec<((u32, u32, Out), (usize, usize, u32, u32, u32))>,
    split_pk: Option<Buffer>,
    /// `weights.mix` bit 4: `dn_ab_scatter`.
    ab_scatter: Option<usize>,
    /// `qwen3_5_moe`: the sparse MLP's (the shared expert's `down` and the router on the 16-bit GEMM).
    moe: Option<MoeKernels>,
    /// LFM3's.
    lfm3: Option<Lfm3Prefill>,
    /// Qwen4's.
    q4: Option<super::qwen4::Prefill4>,
}

/// The pipelines of a quantised prefill GEMM: the activations' quantiser and the GEMM, and the GEMM's tile.
#[derive(Clone, Copy)]
struct QGemm {
    quant: usize,
    gemm: usize,
    bm: u32,
    bn: u32,
}

/// The per-operation GPU times of a profiled step (decode) or block (prefill).
struct Profile {
    label: &'static str,
    pool: vk::QueryPool,
    /// Queries in `pool`: grown before a step that has more operations ([`Profile::ensure`]; a sparse block of Qwen4's QSA
    /// has many more than a dense one).
    cap: u32,
    /// The name of each timed operation, in order (the largest list: the last
    /// prefill block, the one with the head); it sizes the query pool.
    names: Vec<String>,
    /// Per name, the time of each step (summed over its operations), seconds.
    steps: HashMap<String, Vec<f64>>,
    totals: Vec<f64>,
    /// Host wall time of each step, submission to the last read.
    walls: Vec<f64>,
    /// Rows of each step (1 in decode).
    rows: Vec<usize>,
    calls: HashMap<String, usize>,
    /// Per step: its kind (`dense`, `sparse`) and per kernel, in the order first run, its time (seconds) and dispatches.
    each: Vec<(&'static str, Vec<(String, f64, usize)>)>,
    /// Experts a row (the segment GEMMs' rows, [`super::profwork`]).
    top_k: usize,
}

impl Profile {
    fn new(gpu: &Gpu, label: &'static str, names: Vec<String>) -> Result<Profile> {
        let cap = names.len() as u32 + 1;
        let pool = unsafe { gpu.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(cap), None) }
            .map_err(vk_err("create_query_pool"))?;
        Ok(Profile { label, pool, cap, names, steps: HashMap::new(), totals: Vec::new(), walls: Vec::new(), rows: Vec::new(), calls: HashMap::new(), each: Vec::new(), top_k: 0 })
    }

    /// A pool of at least `ops + 1` queries (the GPU idle): a step records a query after each of its operations.
    fn ensure(&mut self, gpu: &Gpu, ops: usize) -> Result<()> {
        if ops as u32 + 1 <= self.cap {
            return Ok(());
        }
        let cap = (ops as u32 + 1).max(self.cap * 2);
        let pool = unsafe { gpu.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(cap), None) }
            .map_err(vk_err("create_query_pool"))?;
        unsafe { gpu.device.destroy_query_pool(self.pool, None) };
        self.pool = pool;
        self.cap = cap;
        Ok(())
    }

    /// Read the timestamps of the step just run, whose operations are `names`
    /// (`None`: all of `self.names`); `kind` labels it in the per-step tables.
    fn collect(&mut self, gpu: &Gpu, wall: f64, rows: usize, names: Option<&[String]>, kind: &'static str) -> Result<()> {
        let names = names.map_or_else(|| self.names.clone(), |n| n.to_vec());
        if names.len() as u32 + 1 > self.cap {
            return Err(HerbertError::Backend(format!("profile {}: {} operations for {} queries", self.label, names.len(), self.cap)));
        }
        let mut t = vec![0u64; names.len() + 1];
        unsafe { gpu.device.get_query_pool_results(self.pool, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }
            .map_err(vk_err("get_query_pool_results"))?;
        let mut per: HashMap<&str, f64> = HashMap::new();
        let mut calls: HashMap<&str, usize> = HashMap::new();
        let mut order: Vec<&str> = Vec::new();
        for (i, name) in names.iter().enumerate() {
            if !per.contains_key(name.as_str()) {
                order.push(name.as_str());
            }
            *per.entry(name.as_str()).or_default() += gpu.stamp_seconds(t[i], t[i + 1]);
            *calls.entry(name.as_str()).or_default() += 1;
        }
        self.each.push((kind, order.iter().map(|&n| (n.to_string(), per[n], calls[n])).collect()));
        for (name, n) in calls {
            let c = self.calls.entry(name.to_string()).or_default();
            *c = (*c).max(n);
        }
        self.totals.push(gpu.stamp_seconds(t[0], t[names.len()]));
        self.walls.push(wall);
        self.rows.push(rows);
        for (name, v) in per {
            self.steps.entry(name.to_string()).or_default().push(v);
        }
        Ok(())
    }

    /// The per-step tables: the last step of each `(kind, rows)` (`HERBERT_VK_PROF_STEPS=all`: every step), its kernels
    /// ranked by time with what they read and compute against the G31's peaks ([`super::profwork`]), and the sum of the
    /// kernels against the step's GPU time.
    fn report_steps(&self) -> String {
        let all = std::env::var("HERBERT_VK_PROF_STEPS").is_ok_and(|v| v == "all");
        let mut picked: Vec<usize> = Vec::new();
        for i in 0..self.each.len() {
            if all {
                picked.push(i);
            } else if let Some(j) = picked.iter().position(|&j| self.each[j].0 == self.each[i].0 && self.rows[j] == self.rows[i]) {
                picked[j] = i;
            } else {
                picked.push(i);
            }
        }
        let mut out = String::new();
        for i in picked {
            let (kind, ks) = &self.each[i];
            let (rows, total) = (self.rows[i], self.totals[i]);
            let sum: f64 = ks.iter().map(|k| k.1).sum();
            let ops: usize = ks.iter().map(|k| k.2).sum();
            out.push_str(&format!(
                "[profile {} step {i}] {kind}, {rows} rows: GPU {:.1} µs ({:.1} rows/s), host wall {:.1} µs, {ops} operations, kernels sum {:.1} µs ({:+.2} % of the step)\n",
                self.label,
                total * 1e6,
                rows as f64 / total.max(1e-12),
                self.walls[i] * 1e6,
                sum * 1e6,
                100.0 * (sum - total) / total.max(1e-12)
            ));
            let mut ranked: Vec<&(String, f64, usize)> = ks.iter().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (name, t, calls) in ranked {
                out.push_str(&format!(
                    "[profile {} step {i}] {:>10.1} µs {:>5.1} %  ×{:<4} {:>8.1} µs each  {name}{}\n",
                    self.label,
                    t * 1e6,
                    100.0 * t / total.max(1e-12),
                    calls,
                    t * 1e6 / *calls as f64,
                    super::profwork::columns(name, rows, self.top_k, *calls, *t)
                ));
            }
        }
        out
    }

    fn report(&self) -> String {
        let med = |v: &[f64]| {
            let mut s = v.to_vec();
            s.sort_by(|a, b| a.total_cmp(b));
            s.get(s.len() / 2).copied().unwrap_or(0.0)
        };
        if self.totals.is_empty() {
            return String::new();
        }
        let total = med(&self.totals);
        let wall = med(&self.walls);
        let rows = self.rows.iter().sum::<usize>() as f64 / self.rows.len() as f64;
        let mut ranked: Vec<(&String, f64)> = self.steps.iter().map(|(n, v)| (n, med(v))).collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut out = format!(
            "[profile {}] {} steps of {:.0} rows on average · median GPU {:.1} µs ({:.1} rows/s), host wall {:.1} µs ({:.1} rows/s) · {} operations\n",
            self.label,
            self.totals.len(),
            rows,
            total * 1e6,
            rows / total.max(1e-12),
            wall * 1e6,
            rows / wall.max(1e-12),
            self.names.len()
        );
        if self.totals.len() <= 64 {
            let each: Vec<String> = (0..self.totals.len()).map(|i| format!("{}:{:.1}/{:.1}", self.rows[i], self.totals[i] * 1e3, self.walls[i] * 1e3)).collect();
            out.push_str(&format!("[profile {}] each step, rows:GPU ms/wall ms: {}\n", self.label, each.join(" ")));
        }
        // The work columns on the medians only when every step has the same rows (the decode, the verification).
        let uniform = self.rows.iter().all(|&r| r == self.rows[0]);
        for (name, t) in ranked {
            // The first step beside the median: what a cold start costs, per kernel.
            let first = self.steps.get(name).and_then(|v| v.first()).copied().unwrap_or(0.0);
            let calls = self.calls.get(name).copied().unwrap_or(0);
            out.push_str(&format!(
                "[profile {}] {:>10.1} µs {:>5.1} %  ×{:<3} {name}  (first step {:.1} µs){}\n",
                self.label,
                t * 1e6,
                100.0 * t / total.max(1e-12),
                calls,
                first * 1e6,
                if uniform { super::profwork::columns(name, self.rows[0], self.top_k, calls, t) } else { String::new() }
            ));
        }
        if !uniform || self.label.starts_with("prefill") {
            out.push_str(&self.report_steps());
        }
        out
    }
}

/// `weights.stream`: the decode's layers in the host's memory streamed into two device slots by the transfer queue. The step is
/// recorded in segments, each from a streamed layer to the next (the first from the embedding). The g-th streamed layer since
/// the load (streamed layer `i` of token `t`: `g = t·n + i`) goes into slot `g % 2`: with an odd number of them the two parities
/// of a token's first one take two recordings of the segments and the copies. Copy `g` waits until the segment that read `g − 2`
/// (the slot's former content) is done, which may be in the token before: the transfer queue fills a slot as soon as it is free,
/// across tokens. Segment `j ≥ 1` waits for its copy; the token's last segment signals the fence.
struct Stream {
    layers: Vec<usize>,
    slots: [Buffer; 2],
    /// The rank among the streamed layers of each streamed matrix, by the 16-bit buffer it stands for (its offset in a slot:
    /// `Engine::staged`).
    rank_of: HashMap<vk::Buffer, usize>,
    /// The parity of the token's first streamed layer the segments are being recorded for (`Engine::decode_ops` reads it).
    variant: usize,
    /// Per parity, the segments (one recording when `n` is even).
    segs: [Vec<vk::CommandBuffer>; 2],
    /// Per streamed layer and slot, its copies, on the transfer queue's pool.
    copies: Vec<[vk::CommandBuffer; 2]>,
    compute: vk::Semaphore,
    copy: vk::Semaphore,
    /// The last values signaled on the compute and copy timelines.
    kval: u64,
    cval: u64,
    /// Streamed layers submitted since the load (`g` of the next copy).
    g: u64,
    /// Per slot, the compute timeline's value once its content's reader is done; `None`: free.
    release: [Option<u64>; 2],
    /// The next token's copies already submitted (its first two): the copy timeline's values they signal.
    ahead: Vec<u64>,
}

pub struct Engine {
    gpu: Gpu,
    arena: Arena,
    pipes: Vec<Pipeline>,
    cb: vk::CommandBuffer,
    stream: Option<Stream>,
    w: Weights,
    a: Acts,
    kd: DecodeKernels,
    kp: Option<PrefillKernels>,
    /// The decode's matvec mode (`kn::matvec_pre_q`'s `q8`): 3..=5 Q4_0, 1/2 int8, 0 the 16-bit weights; and its rows per
    /// subgroup.
    qmode: u32,
    qrows: u32,
    /// The embedding read from its quantised copy (`embed_q`): the 16-bit table is not on the device.
    embed_q: bool,
    attn: AttnShape,
    delta: DeltaShape,
    config: Config,
    tuning: Tuning,
    capacity: usize,
    pos: usize,
    argmax: u32,
    logits_cpu: Vec<Bf16>,
    /// The states reset by [`Engine::reset`] besides the current lane's K/V caches: the step's state and the DeltaNet's.
    states: Vec<Buffer>,
    /// The DeltaNet's conv and recurrent states, layer by layer: what a snapshot keeps (the K/V caches are addressed by
    /// position and need none).
    delta_states: Vec<Buffer>,
    /// Per lane, the K/V caches of every attention layer `(k, v)` (lane 0's those of the load, the others [`Engine::add_lanes`]'):
    /// the current lane's are the layers' (`w.layers`), which the step and the blocks are recorded from.
    lanes: Vec<Vec<(Buffer, Buffer)>>,
    lane: usize,
    /// Snapshots of `delta_states` (one buffer each, the states end to end), allocated on first use, with the position each
    /// was taken at (`usize::MAX`: none yet).
    snaps: Vec<(Buffer, usize)>,
    /// [`Engine::keep_warm`]'s copy of `delta_states`, allocated on first use.
    warm: Option<Buffer>,
    profile: Option<Profile>,
    profile_prefill: Option<Profile>,
    /// Qwen4's QSA under `--profile`: the decode step past the dense positions (`cb_sparse`), timed on its own pool.
    profile_sparse: Option<Profile>,
    need_logits: bool,
    /// `HERBERT_VK_HOSTTIME`: the host's time per prefill block on stderr.
    host_time: bool,
    /// The last block ends with the final norm of its last row (`xn`, [`Engine::final_hidden`]): no head, no argmax (Qwen3's
    /// encoders, [`Engine::set_hidden_only`]).
    hidden_only: bool,
    /// [`Engine::prefill_inputs`]: the RoPE and attention pipelines that keep each input of a block to its own rows, and the
    /// rows' first positions (`[prefill.block]` u32), built on first use.
    seg: Option<(usize, usize, Buffer)>,
    /// The inputs' rows of the block being recorded by [`Engine::prefill_inputs`].
    seg_lens: Option<Vec<usize>>,
    /// The prefill's projections run the quantised GEMMs (`QSpec`); the perplexity's head too.
    qprefill: bool,
    /// `weights.host_stage=1`: the device slot a host layer's copies go into before its prefill GEMMs, the offset of each host
    /// matrix's copy there (by its key buffer), and per layer the copies `(source, offset)`.
    slot: Option<Buffer>,
    /// The autotune's cache (`vk::tunecache`): `$HERBERT_CACHE_DIR/<model>/autotune_v1.json`, none under `HERBERT_CACHE=0`.
    tune_cache: Option<PathBuf>,
    staged: HashMap<vk::Buffer, u64>,
    stage_ops: Vec<Vec<(Buffer, u64)>>,
    /// Allocated by the first [`Engine::score_block`].
    score: Option<Score>,
    pub load_seconds: f64,
    pub mount_seconds: f64,
    /// LFM3-VL: its vision tower ([`crate::vk::lfm3_vision`]), uploaded at the first image.
    lfm3_vision: Option<Lfm3Vision>,
    /// While an image's soft tokens are fed: the plain 16-bit embedding gather (`pf::embed_rows`) and the table it reads
    /// in place of the embedding, the block's tokens being rows of it ([`Engine::prefill_image`]).
    media: Option<(usize, Buffer)>,
    /// Qwen4: the n-gram rows of each PLE layer, gathered on the host each step into `Acts4::ple_e` (one PLE layer: one table).
    ngram: Vec<super::qwen4::Ngram>,
    /// The n-gram histories of each snapshot slot.
    ngram_snaps: Vec<Vec<(Vec<u32>, usize)>>,
    /// Qwen4's QSA indexer (capacity past the dense positions) and the decode step past them (the sparse attention).
    qsa: Option<Qsa>,
    cb_sparse: vk::CommandBuffer,
    /// Qwen4's MTP ([`qwen4_mtp`]): the verification's rows and their command buffers.
    mtp: Option<qwen4_mtp::Mtp>,
    /// Qwen4's MTP layer and its pipelines (`mtp.draft` > 0).
    mtp_w: Option<MtpW>,
    mtp_k: Option<MtpK>,
    /// The block being recorded is past the dense positions: its attention row by row over each row's selection.
    sparse_block: bool,
    /// [`Self::prefill_ops`] makes Qwen4's MTP layer's block over a prompt's rows (its K/V): see `qwen4_mtp`.
    mtp_block_mode: bool,
}

/// LFM3-VL's tower and where its checkpoint is.
struct Lfm3Vision {
    cfg: crate::vk::lfm3_vision::Lfm3VisionConfig,
    dir: PathBuf,
    tower: Option<crate::vk::lfm3_vision::Lfm3Tower>,
}

/// The pipelines, built once per distinct emitted module.
/// A quantised prefill GEMM `[k] → [n]` (the Q4 port's step 5): the rows of its input quantised to u8, then the int8 GEMM
/// against the matrix's Q4_0 copy (Gemma's [`Q4Gemm`](crate::vk::gemma::Q4Gemm)) or its per-row int8 copy (`gemm_u8_khr` on a
/// `gemm.s8k` tile, as Gemma's int8 arm).
enum QSpec {
    Q4(crate::vk::gemma::Q4Gemm),
    U8 { kd: u32, nn: u32, out: Out, sg: u32, tile: (u32, u32, u32, u32, u32, u32), bm: u32, bn: u32, mf: bool, int8: (u32, u32) },
}

impl QSpec {
    /// The kernel of the shape on blocks of at least 1 024 rows (`big`: the `gemm.s8k` tile) or fewer (`gemm.s8ksmall`), from
    /// the copies of format `fmt` (`matvec_pre_q`'s modes: 3..=5 Q4_0, 1 int8 per block of 32, both on `gemm_q4_khr`; 2 int8 per
    /// row, `gemm_u8_khr`); `None` where the device, the tuning or the tile does not take it. The int8 GEMMs store IEEE f16: the
    /// f16 build only.
    #[allow(clippy::too_many_arguments)]
    fn of(t: &Tuning, gpu: &Gpu, sg: u32, fmt: u32, kd: u32, nn: u32, big: bool, out: Out) -> Option<QSpec> {
        if !crate::core::half16::F16 || fmt == 0 {
            return None;
        }
        // The tile `gemm.auto` measured fastest for the shape on blocks of that class (512 rows: the small ones), if any.
        let picked;
        let t = match t.pick_for(kd, nn, if big { 1024 } else { 512 }) {
            Some(pick) if pick > 1 => {
                picked = {
                    let mut c = t.clone();
                    c.take_pick(big, pick);
                    c
                };
                &picked
            }
            _ => t,
        };
        if fmt != 2 {
            return crate::vk::gemma::Q4Gemm::new_any(t, gpu, sg, kd, nn, if big { 1024 } else { 64 }, fmt == 1).map(|p| QSpec::Q4(p.with_out(out)));
        }
        if !(t.gemm_s8 != 0 && gpu.int8_mm() && gpu.coopmat && (big || t.gemm_s8_small != 0)) {
            return None;
        }
        let kcfg = if big { t.gemm_s8_k } else { t.gemm_s8_ksmall };
        let d = |p: u32| (kcfg / 10u32.pow(p)) % 10;
        let (sgm, sgn, tm, tn, ks) = (d(4), d(3), d(2), d(1), d(0));
        let stages = if d(5) == 1 { 1 } else { 2 };
        let int8 = gpu.int8_tile?;
        let (bm, bn) = (sgm * tm * int8.0, sgn * tn * 16);
        let fits = kcfg != 0 && int8 != (8, 16) && 2 * int8.0 <= sg && nn.is_multiple_of(bn) && kd.is_multiple_of(32 * ks) && (bm * 2 * ks).is_multiple_of(sgm * sgn * sg);
        fits.then_some(QSpec::U8 { kd, nn, out, sg, tile: (sgm, sgn, tm, tn, ks, stages), bm, bn, mf: t.gemm_mfirst != 0, int8 })
    }

    fn quant(&self) -> Emitted {
        match self {
            QSpec::Q4(p) => p.quant(),
            QSpec::U8 { kd, sg, .. } => pf::quant_rows_u8(*kd, *sg),
        }
    }

    fn gemm(&self) -> Emitted {
        match self {
            QSpec::Q4(p) => p.gemm(),
            &QSpec::U8 { kd, nn, out, sg, tile: (sgm, sgn, tm, tn, ks, stages), mf, int8, .. } => pf::gemm_u8_khr(kd, nn, out, sg, sgm, sgn, tm, tn, ks, stages, mf, int8),
        }
    }

    /// The rows and columns of a group's tile.
    fn tile(&self) -> (u32, u32) {
        match self {
            QSpec::Q4(p) => p.tile(),
            &QSpec::U8 { bm, bn, .. } => (bm, bn),
        }
    }
}

/// `weights.host_layers` over `nl` layers: `N` or `last:N` the last N, `first:N`, `all`, or a list of layers and ranges
/// (`3,7,10-12`); empty, none.
pub(crate) fn host_layer_set(spec: &str, nl: usize) -> Result<Vec<bool>> {
    let mut v = vec![false; nl];
    let bad = || HerbertError::Config(format!("--tune weights.host_layers={spec}: N, last:N, first:N, all or a list of layers (3,7,10-12) over {nl}"));
    let num = |t: &str| t.trim().parse::<usize>().map_err(|_| bad());
    let spec = spec.trim();
    if spec.is_empty() {
        return Ok(v);
    }
    if spec == "all" {
        return Ok(vec![true; nl]);
    }
    if let Some(n) = spec.strip_prefix("first:") {
        v.iter_mut().take(num(n)?.min(nl)).for_each(|b| *b = true);
        return Ok(v);
    }
    if let Some(n) = spec.strip_prefix("last:").or_else(|| (!spec.contains(',') && !spec.contains('-')).then_some(spec)) {
        let n = num(n)?.min(nl);
        v.iter_mut().skip(nl - n).for_each(|b| *b = true);
        return Ok(v);
    }
    for part in spec.split(',') {
        let (a, b) = match part.split_once('-') {
            Some((a, b)) => (num(a)?, num(b)?),
            None => (num(part)?, num(part)?),
        };
        if a > b || b >= nl {
            return Err(bad());
        }
        v[a..=b].iter_mut().for_each(|x| *x = true);
    }
    Ok(v)
}

/// `weights.host_parts`: the projections of a host layer whose copies go there.
/// `experts`: the expert stacks of `qwen3_5_moe` (never staged nor streamed: a token's experts read in place over the bus).
fn host_part_set(spec: &str) -> Result<Vec<&'static str>> {
    const ALL: [&str; 9] = ["gate_up", "down", "qkv", "o", "proj", "out", "ab", EXPERTS[0], EXPERTS[1]];
    Ok(match spec.trim() {
        "all" | "" => ALL.to_vec(),
        "mlp" => vec!["gate_up", "down", EXPERTS[0], EXPERTS[1]],
        "experts" => EXPERTS.to_vec(),
        "mixer" => vec!["qkv", "o", "proj", "out", "ab"],
        list => list
            .split(',')
            .map(|t| ALL.iter().copied().find(|&a| a == t.trim()).ok_or_else(|| HerbertError::Config(format!("--tune weights.host_parts={spec}: all, mlp, mixer, experts or a list of {}", ALL.join(",")))))
            .collect::<Result<_>>()?,
    })
}

/// The parts (`weights.host_parts`) of a `qwen3_5_moe` layer's expert stacks.
const EXPERTS: [&str; 2] = ["experts.gate_up", "experts.down"];

/// The rows of the DeltaNet's `a`·`b` int8 copy (`weights.mix` bit 4): `2·nv` padded to the int8 GEMMs' widest tile.
fn ab_rows(delta: DeltaShape) -> u32 {
    (2 * delta.v_heads).div_ceil(128) * 128
}

/// The prefill's projections `(k, n, out, fmt)`: gate·up, down (and the shared expert's into its buffer), q·k·v, o, and the
/// DeltaNet's projection (padded) and output;
/// `fmt` the format of their copies (`QSpec::of`), int8 per block for the DeltaNet's output under `weights.mix` bit 2.
fn prefill_shapes(c: &Config, attn: AttnShape, delta: DeltaShape, has_delta: bool, fmt: u32, mix: u32, row8: u32) -> Vec<(u32, u32, Out, u32)> {
    let (h, i) = (c.hidden_size as u32, c.intermediate_size as u32);
    let dense = |bit: u32| if row8 & bit != 0 { 2 } else if mix & bit != 0 { 1 } else { fmt };
    let mut v = vec![(h, 2 * i, Out::Bf16, dense(64)), (i, h, Out::Residual, dense(64)), (h, attn.qkv_width(), Out::Bf16, dense(16)), (attn.out_width(), h, Out::Residual, dense(32))];
    // `qwen3_5_moe`: the shared expert's `down` into its own buffer.
    if c.moe.is_some() {
        v.push((i, h, Out::Bf16, dense(64)));
    }
    if has_delta {
        v.extend([(h, delta.proj_width(), ACT_OUT, dense(8)), (delta.value(), h, Out::Residual, dense(2))]);
        if mix & 4 != 0 && fmt >= 3 {
            v.push((h, ab_rows(delta), ACT_OUT, 1));
        }
    }
    // Qwen4: the mixers of the streams' `[down; inject]` (padded, `Qwen4::dn_rows`) and `up`, the PLE's `[key; value]`.
    if let Some(q) = &c.qwen4 {
        let (hh, lr) = ((q.hc * c.hidden_size) as u32, q.lowrank as u32);
        v.extend([(hh, q.dn_rows() as u32, Out::Bf16, dense(128)), (lr, hh, Out::Bf16, dense(128))]);
        if !q.ple_layers.is_empty() {
            v.push((q.ple_dim as u32, hh + h, Out::Bf16, dense(512)));
        }
    }
    // LFM3's sandwich norms: `o`, `down` and the short conv's `out_proj` into `xn` (16 bits), normed, then added.
    if c.sandwich_norm {
        for e in [(attn.out_width(), h, Out::Bf16, fmt), (i, h, Out::Bf16, fmt)] {
            if !v.contains(&e) {
                v.push(e);
            }
        }
        if has_delta {
            let e = (delta.value(), h, Out::Bf16, if mix & 2 != 0 { 1 } else { fmt });
            if !v.contains(&e) {
                v.push(e);
            }
        }
    }
    v
}

struct Pipes<'a> {
    gpu: &'a Gpu,
    list: Vec<Pipeline>,
    by_name: HashMap<String, usize>,
    dump: Option<PathBuf>,
    /// Time spent in the driver building the pipelines (the rest of the
    /// section is the emission of the SPIR-V).
    build: f64,
    words: usize,
}

impl Pipes<'_> {
    fn get(&mut self, e: Emitted) -> Result<usize> {
        if let Some(&i) = self.by_name.get(&e.name) {
            return Ok(i);
        }
        crate::spv::dump(self.dump.as_deref(), &e.name, &e.words);
        if let Some(dir) = self.dump.as_ref().filter(|_| std::env::var_os("Q4_REPLAY").is_some()) {
            std::fs::write(dir.join(format!("{}.layout",e.name)),format!("{} {} {}",e.bindings,e.subgroup,e.texel))?;
        }
        self.words += e.words.len();
        let built = Instant::now();
        if std::env::var_os("Q36_ISA").is_some() { eprintln!("[q36_isa] {}", e.name); }
        let p = Pipeline::new(self.gpu, &e)?;
        self.build += built.elapsed().as_secs_f64();
        self.list.push(p);
        self.by_name.insert(e.name, self.list.len() - 1);
        Ok(self.list.len() - 1)
    }
}

fn concat(parts: &[&[Bf16]]) -> Vec<Bf16> {
    let mut v = Vec::with_capacity(parts.iter().map(|p| p.len()).sum());
    for p in parts {
        v.extend_from_slice(p);
    }
    v
}

impl Engine {
    pub fn load(model_dir: &Path, o: &Options) -> Result<Engine> {
        let started = Instant::now();
        let gpu = Gpu::open(o.device.as_deref(), o.subgroup)?;
        eprintln!("[vulkan] {}", gpu.summary());
        // The model's width picks some defaults (the prefill block): its config first.
        let cfg = crate::core::config::Config::from_file(&model_dir.join("config.json"))?;
        let mut tuning = Tuning::for_device(&gpu, &o.tune, cfg.hidden_size as u32)?;
        // Qwen4: none of the fused projections (they read the residual as one stream of `hidden`; the fused gated norm has
        // no σ gate), no streamed layers; the prompt's blocks one submission each (`prefill.pipe=0`: the host writes a block's
        // n-gram rows into the one mapped buffer before it runs). `--tune prefill.block=1` reads the prompt token by token.
        if cfg.qwen4.is_some() {
            if tuning.weights_stream != 0 {
                return Err(HerbertError::Config(format!("--tune weights.stream: not for {}", cfg.model_type)));
            }
            tuning.fuse_norm = 0;
            tuning.norm_fuse = 0;
            tuning.fuse_dn = 0;
            tuning.prefill_pipe = 0;
        }
        // The recurrent state's format (`state`), before any kernel is emitted: the kernels that bind it, its buffers and the
        // snapshots follow.
        crate::spv::set_state_f32(tuning.state_f32 != 0);
        if tuning.moe_decode != 0 && (cfg.moe.is_none() || cfg.moe_lfm.is_some() || cfg.qwen4.is_some() || tuning.weights_q4 == 0) {
            return Err(HerbertError::Backend("moe.decode requires Qwen3.5/3.6 MoE Q4".into()));
        }
        crate::spv::set_q4_dot(if cfg.qwen4.is_some() || tuning.moe_decode != 0 { tuning.q4_dot } else { 0 });
        // The quantised copies replace the 16-bit weights on the device (`weights.drop`, default) once they are built.
        let drop16 = (tuning.weights_q4 != 0 || tuning.weights_q8 != 0) && tuning.weights_drop != 0;
        // The prefill's projections on the int8 GEMMs against those copies (Q4_0, else per-row int8) when every shape of the
        // blocks a prompt may run fits a tile, the DeltaNet's projection padded for it unless `proj.pad` is asked; else the
        // 16-bit GEMM, or the prompt token by token through the decode when the 16-bit weights are not uploaded.
        let q4 = tuning.weights_q4 != 0;
        let asked = |key: &str| o.tune.iter().any(|t| t.starts_with(key));
        // The format of the copies (`QSpec::of`); `weights.mix` keeps matrices in int8 next to the Q4_0 ones only.
        let fmt = if q4 { 3 } else { tuning.weights_q8 };
        // Full Q8 Qwen4 can use one scale per row for selected dense
        // projections. Keep the experts and the other matrices in Q8_0.
        // Preserve the usual no-Q4 behaviour for all existing profiles.
        let row_groups_q8 = !q4 && cfg.qwen4.is_some() && tuning.weights_q8 == 1
            && tuning.weights_ex8 == 3 && tuning.weights_row8 != 0
            && tuning.weights_row8 == tuning.weights_mix;
        if !q4 && !row_groups_q8 {
            tuning.weights_mix = 0;
        }
        // The Q4 GEMM's activations quantised per block of 32 (`gemm.q4ax`, as llama.cpp's q8_1), the default for Qwen
        // (2026-10-24; Gemma keeps its own): Qwen3.5-9B wikitext-2 8.8971 → 8.7912 (llama.cpp's pure Q4_0: 8.7555), prefill −15 %.
        // `gemm.q4ax=0` for the activations per row.
        if !asked("gemm.q4ax=") {
            tuning.gemm_q4_ax = 1;
        }
        // Intel (Arc 140V): the Q4 GEMM on subgroups of 16, tile 42222 (4 × 2 subgroups of 2 × 2 tiles of 8 × 16): the same bits as
        // 22222 on subgroups of 32, 1.40× faster (gate_up 4096×24576 at 1 024 rows: 13.9 → 19.4 % of the int8 peak, down 13.6 →
        // 18.6 %), no register spill (VK_KHR_pipeline_executable_properties) where 22222 → 2×4 tiles on 32 spilled 10-26 KiB
        // (2026-12-05). `gemm.q4sg=32` or a `gemm.s8*` key keeps the rest.
        if gpu.props.vendor_id == super::context::VENDOR_INTEL && !asked("gemm.q4sg=") && !tuning.gemm_s8_set {
            tuning.gemm_q4_sg = 16;
            tuning.gemm_s8_k = 42222;
            tuning.gemm_s8_ksmall = 42222;
        }
        // AMD: the decode attention over 32 slices of the positions (`sdpa.split`, 8 elsewhere): 4 KV heads × 8 slices left the
        // card's 32 CUs short of groups at long context. RX 9060 XT, Qwen3.5-9B Q4, decode tok/s at 4 096 / 16 384 / 40 000:
        // 59.0 / 48.4 / 35.9 → 60.9 / 53.8 / 44.0, the same text (16: 60.8 / 53.6 / 43.6, 64: 60.6 / 53.6 / 44.1, 128: 60.2 /
        // 52.5 / 39.3).
        if gpu.props.vendor_id == super::context::VENDOR_AMD && tuning.sdpa_split > 0 && !asked("sdpa.split=") {
            tuning.sdpa_split = 32;
        }
        // AMD: the 4 query heads of a KV head in one workgroup of the split decode attention (`sdpa.gq`, Gemma's `sdpa_split_gq`; 0
        // the former `sdpa_split`, each head re-reading its KV head's keys and values). RX 9060 XT, Qwen3.5-9B Q4, GFX capped, decode
        // tok/s at 4 096 / 16 384 / 40 000: 60.8 / 53.8 / 44.0 → 61.7 / 57.0 / 49.6, the same text (gq 1: 61.7 / 55.0 / 45.1, 2: 61.6 /
        // 55.9 / 47.1; gq 4 over 16 / 64 / 128 slices at 40 000: 49.6 / 49.2 / 48.8); llama.cpp Vulkan Q4_0: 57.4 / 53.5 / 47.0.
        if gpu.props.vendor_id == super::context::VENDOR_AMD && tuning.sdpa_split > 0 && !asked("sdpa.gq=") {
            let attn = AttnShape::from_config(&cfg, o.capacity.min(cfg.max_position_embeddings));
            if super::gemma_rows_kernels::sdpa_split_fits(attn.head_dim, tuning.wave) {
                tuning.sdpa_gq = attn.heads / attn.kv_heads;
            }
        }
        // AMD: the prefill by blocks of 1 024 rows on the small blocks' int8 GEMM tile (`gemm.s8k` = `gemm.s8ksmall`): the large
        // tile (42242, 128 × 128, two by four accumulators a subgroup) runs 5.7 times slower on the RX 9060 XT, as does any with
        // four on a side. Qwen3.5-9B Q4, GFX capped, prefill tok/s at 4 096 / 16 384 / 40 000: blocks of 256 2 500 / 2 329 / 2 039
        // → 1 024 2 606 / 2 424 / 2 121, the same text, +0.16 GiB on the device at 40 000 (512: 2 569 / 2 409 / 2 102; 2 048:
        // 2 605 / 2 428 / 2 108; 1 024 on 42222 2 552 / 2 377 / 2 065, on the former 42242 599 at 4 096).
        if gpu.props.vendor_id == super::context::VENDOR_AMD && fmt != 0 {
            if !asked("gemm.s8k=") {
                tuning.gemm_s8_k = tuning.gemm_s8_ksmall;
            }
            if !asked("prefill.block=") && tuning.prefill_block == 256 {
                tuning.prefill_block = 1024;
            }
        }
        // `qwen3_5_moe` on the SIMT GEMM (`prefill.split` 4): a layer a submission. Raphael iGPU (RADV), Qwen3.6-35B-A3B,
        // `weights.drop=0`, a prompt of 667 tokens, blocks of 1 024 rows: four layers a submission trip the amdgpu watchdog
        // (`ring comp timeout`, ERROR_DEVICE_LOST); one a submission 18.0 tok/s (blocks of 256 by four: 16.8; token by token: 10.2).
        if cfg.moe.is_some() && tuning.prefill_split > 1 && !asked("prefill.split=") {
            tuning.prefill_split = 1;
        }
        // Intel Xe2 (G31, 2026-12-07, decided on the measures): Qwen's MoE prefill (`qwen3_5_moe`, Qwen4) on the
        // 16-bit cooperative-matrix GEMM against the Q4_0 copies (`gemm.coopq4`, `prefill::gemm_coop_q4`: the int8 GEMM's
        // rescaling and spills held it to 3-9 TOPS), the block's experts on its segmented form (`moe.seg=2`), Qwen4's
        // `[down; inject]` over 4 slices of K (`q4.dnsplitk`), blocks of 2 048 rows cut every 5 layers (`prefill.split`, under the
        // xe job timeout). Qwen4-35B-A3B, p1k: 5.59 → 1.07 s (212 → 1 107 tok/s), decode unchanged; KLD against the prompt token
        // by token 0.0356 → 0.0240, PPL 10.4892 → 10.4505 (token by token 10.4187). AMD and NVIDIA keep theirs until measured.
        // Intel Xe2, Qwen4: the decode's configuration C3 of 04/12 (`bench/qwen4/DECODE.md`, the G31: ≈ 64 → 109 tok/s,
        // the same ids and logits as without any key), each key only when not asked; the decode attention's slices then as
        // C3's, not measured at load (`auto.decode` off unless asked).
        if gpu.props.vendor_id == super::context::VENDOR_INTEL && cfg.qwen4.is_some() && tuning.weights_q4 != 0 {
            const C3: [&str; 18] = ["sdpa.split=16", "sdpa.gq=1", "route.rank=2", "matvec.rows4=2", "q4.upcl=4", "q4.upfuse=2", "q4.preparts=8", "q4.edcl=2", "q4.outfuse=2", "q4.edswiglu=1", "q4.overlap=1", "q4.dnsplit=4", "q4.dnrows=1", "q4.dnexact=1", "q4.osplit=4", "q4.glu=3", "host.poll=1", "q4.pair=3"];
            let mut applied = Vec::new();
            for kv in C3 {
                let key = &kv[..=kv.find('=').expect("key=value")];
                if !asked(key) {
                    applied.push(kv.to_string());
                }
            }
            tuning.apply(&applied)?;
            if !asked("auto.decode=") {
                tuning.auto_decode = 0;
            }
            // A1 (plan G31): the sparse attention reads K and V through the selection in the caches (`qsa.direct=1`), without
            // `qsa_gather`'s copy: the same bits (ids and top-5 logits of p4k and p8k, 64/64 against the CPU JIT on p4k), prefill
            // p4k 779 → 854 tok/s, p8k 668 → 756, decode +1.5 % past 4 000 positions (G31, wiki 2026-12-10-g31-attention-qsa).
            // AMD and NVIDIA: not measured, 0 there.
            if !asked("qsa.direct=") {
                tuning.qsa_direct = 1;
            }
            // A2 (plan G31): a batch's sparse attentions in one dispatch and their combines in another (`qsa.fuse=1`): the same
            // bits, prefill p4k 854 → 970 tok/s, p8k 757 → 905 over A1 (the 19 490 dispatches of the p4k block become 1 220, and
            // the host's recording gaps between its segments go). AMD and NVIDIA: not measured, 0 there.
            if !asked("qsa.fuse=") {
                tuning.qsa_fuse = 1;
            }
            // Qwen4's adaptive MTP (2026-12-07) in the binaries that ask for it ([`set_mtp_default`]: herbert-vk-ids,
            // herbert-vk-llama-serve): `mtp.draft=1` unless asked (`mtp.draft=0`: nothing of it loaded); `mtp.vocab`, `mtp.probe`,
            // `mtp.inline`, `mtp.min` at their defaults (32 768, 32, 2, 64).
            if MTP_DEFAULT.load(std::sync::atomic::Ordering::Relaxed) && !asked("mtp.draft=") {
                tuning.mtp_draft = 1;
            }
        }
        if gpu.props.vendor_id == super::context::VENDOR_INTEL && cfg.moe.is_some() && cfg.moe_lfm.is_none() && tuning.weights_q4 != 0 {
            if !asked("moe.seg=") {
                tuning.moe_seg = 2;
            }
            if !asked("gemm.coopq4=") {
                tuning.gemm_coopq4 = 1;
            }
            if cfg.qwen4.is_some() && !asked("q4.dnsplitk=") {
                tuning.q4_dnsplitk = 4;
            }
            // P1 (plan G31): Qwen4's blocks of at most 128 rows on small tiles, the segments of experts 14112 and the projections
            // 14112 (one subgroup of 8 rows, 4 subgroups of 16 columns): the same bits (the perplexity's `.kld` and `.nll`
            // identical to the byte, blocks of 129 rows), 30 rows 115–116 → 85–88 ms, 8 rows ≈ 100 → 62–77, 64 rows 161 → 131,
            // 128 rows 214 → 201, p1k unchanged (G31). Not Gemma's default: its projections
            // on 14112 give other bits.
            if cfg.qwen4.is_some() && !asked("prefill.smallm=") {
                tuning.prefill_small_m = 128;
                if !asked("moe.segts=") {
                    tuning.moe_seg_tile_small = 14112;
                }
                if !asked("gemm.coopq4ts=") {
                    tuning.gemm_coopq4_tile_small = 14112;
                }
            }
            if !asked("prefill.block=") {
                tuning.prefill_block = 2048;
                if !asked("prefill.split=") {
                    tuning.prefill_split = 5;
                }
            }
        }
        // Qwen3, Qwen2.5, Granite 3 and 4, Ministral 3, SmolLM3, LFM2, LFM3: no output gate. Their prefill attention on the tensor
        // cores (`fatc::sdpa_tc`, `sdpa.prefill=2`, which reads Q without Qwen3.5's gate, takes the attention's scale, LFM3's window
        // and gate per head) wherever it runs, the blocks of the device (1 024 rows on the RTX 4080), 16 keys a step; else row by row
        // (`sdpa.prefill=0`, the decode's computation for each row, blocks of 64 rows: it keeps a row of scores per row and head
        // over the whole cache), which `--tune sdpa.prefill=0` asks for. The flash kernel (`sdpa.prefill=1`) is Qwen3.5's only
        // (heads of 256, gated). 16 keys a step: LFM3, RTX 4080, Q4, 774 tokens read at 15 520 tok/s against 15 365 with 32,
        // transformers f32's ids on the three prompts of the port (32: the second at its 0.013 tie).
        // Their DeltaNet's fused and sliced forms off (Mamba2's and LFM2's conv have their own row kernels).
        if !cfg.attn_output_gate {
            if asked("sdpa.prefill=") && tuning.sdpa_prefill == 1 {
                return Err(HerbertError::Config(format!("--tune sdpa.prefill=1: {} has the row-by-row (0) or tensor-core (2) prefill attention", cfg.model_type)));
            }
            let bk = if asked("sdpa.bk=") { tuning.sdpa_bk } else { 16 };
            let tc_fits = super::fatc::fits(&gpu, tuning.prefill_wave(&gpu)) && {
                let attn = AttnShape::from_config(&cfg, o.capacity.min(cfg.max_position_embeddings));
                let w = super::fatc::wave(&gpu);
                let lim = &gpu.props.limits;
                attn.head_dim.is_multiple_of(32)
                    && super::fatc::shared_bytes(attn, bk, tuning.sdpa_qt, w / 2) <= lim.max_compute_shared_memory_size
                    && attn.heads / attn.kv_heads * tuning.sdpa_qt * w <= lim.max_compute_work_group_invocations
            };
            if !asked("sdpa.prefill=") {
                tuning.sdpa_prefill = if tc_fits { 2 } else { 0 };
                if tc_fits {
                    tuning.sdpa_bk = bk;
                }
            } else if tuning.sdpa_prefill == 2 && !tc_fits {
                tuning.sdpa_prefill = 0;
            }
            if tuning.sdpa_prefill == 0 && !asked("prefill.block=") {
                tuning.prefill_block = tuning.prefill_block.min(64);
            }
            // Mamba2's prefill: its own kernels row after row (`prefill::mb_*_rows`), none of the DeltaNet's chunked forms; LFM2's
            // short conv likewise (`prefill::sconv_rows`).
            if cfg.mamba || cfg.short_conv {
                tuning.rec_chunk = 0;
                tuning.conv_cols = 0;
            }
            tuning.fuse_dn = 0;
            tuning.rec_slices = 0;
            tuning.weights_mix &= !4;
        }
        // The native four-stream graph already selects km.opt, and has its own SwiGLU
        // scratch. Only use the single-copy layout when all consumers agree.
        let four = cfg.qwen4.is_some();
        let four_35 = four && cfg.hidden_size == 2048 && cfg.intermediate_size == 512
            && cfg.moe.is_some_and(|m| m.num_experts == 256 && m.top_k == 8 && m.inter == 512);
        if tuning.weights_mix & !7 != 0 && (cfg.moe.is_none() || (four && !four_35) || cfg.moe_lfm.is_some() || tuning.weights_mix > (if four_35 { 1023 } else { 127 })) {
            return Err(HerbertError::Backend("extended weights.mix needs a compatible Qwen MoE model".into()));
        }
        if four && tuning.q4_dnsplit > 1 && tuning.matvec_wave != 0 {
            let waves = (128 / tuning.matvec_wave).max(1);
            if !waves.is_multiple_of(tuning.q4_dnsplit) || tuning.q4_dncl > 1 {
                return Err(HerbertError::Config(format!("q4.dnsplit must divide {waves} subgroups, with q4.dncl <= 1")));
            }
        }
        if tuning.weights_mix & 128 != 0 && (tuning.q4_dnsplitk > 1 || tuning.q4_upfuse != 0
            || tuning.q4_dnunroll != 0 || tuning.q4_dnact != 0 || tuning.q4_dnsplit > 0
            || tuning.q4_dncl != 0 || tuning.q4_upcl != 0 || tuning.q4_dnrows != 0 || tuning.q4_uprows != 0) {
            return Err(HerbertError::Backend("Qwen4 Q8 mixers require the plain HC projections".into()));
        }
        // The extra MTP layer uses the same Q4 routed stacks and the same
        // segmented path. Keep the 4-bit draft head and FC contract intact.
        let tiled_draft = four_35 && q4 && tuning.weights_q8 == 0
            && tuning.weights_mix == 0 && tuning.weights_ex8 == 0
            && tuning.moe_single == 2 && tuning.moe_frag == 14
            && tuning.moe_mfrag == 2 && tuning.moe_dfrag == 4
            && tuning.moe_direct == 3 && tuning.moe_grid == 3
            && tuning.moe_cold == 0 && tuning.mtp_draft == 1;
        if four && (tuning.weights_mix & !7 != 0 || tuning.moe_single != 0)
            && (tuning.q4_osplit > 1 || tuning.q4_psplit > 1 || tuning.q4_sgsplit > 1
                || tuning.q4_glu != 0 || tuning.q4_pair != 0 || tuning.q4_pf != 0
                || tuning.q4_dnfuse & 2 != 0 || (tuning.mtp_draft != 0 && !tiled_draft)) {
            return Err(HerbertError::Backend("Qwen4 mixed or tiled copies require format-aware projections".into()));
        }
        if tuning.moe_single != 0 && (tuning.moe_frag % 20 < 10 || (tuning.moe_decode == 0 && !four_35) || tuning.q4_edswiglu == 0
            || !matches!(tuning.moe_single,1|2|4) || !matches!(tuning.moe_wave,32|64) || !tuning.weights_host_layers.is_empty()) {
            return Err(HerbertError::Backend("moe.single needs tiled experts, native Qwen4-35B or moe.decode=1, and q4.edswiglu=1".into()));
        }
        // Preserve the Q4 embedding and cache. Expert stacks selected here
        // use the ordinary Q8_0 (32 values, one half scale) in both phases.
        // A fully Q8 checkpoint uses the same block-of-32 scales as the mixed
        // projections. Select the segmented kernels explicitly, leaving the
        // original grouped matvec path available for comparison.
        let four_int8 = four_35 && !q4 && tuning.weights_q8 == 1 && tuning.weights_ex8 == 3;
        let plain_experts = tuning.q4_eucl == 0 && tuning.q4_euunroll == 0 && tuning.q4_edcl == 0
            && tuning.q4_edunroll == 0 && tuning.q4_sdcl == 0 && tuning.q4_glu == 0
            && tuning.q4_pair == 0 && tuning.q4_pf == 0 && tuning.mtp_draft == 0;
        let striped8 = four_35 && tuning.weights_ex8 != 0 && tuning.moe_single > 0
            && tuning.moe_seg == 2 && tuning.moe_grid == 3 && tuning.moe_direct == 3
            && matches!(tuning.moe_frag,12|14) && tuning.moe_cold == 0;
        if tuning.weights_ex8 != 0 && (tuning.weights_ex8 > 3 || (!q4 && !four_int8)
            || (!striped8 && (tuning.moe_seg != 1 || tuning.moe_frag != 0))
            || tuning.moe_tilepack != 0 || tuning.q4_eusplit > 1
            || !matches!(tuning.moe_grid,2|3) || (four && !(four_35 && plain_experts)) || cfg.moe_lfm.is_some()
            || !cfg.moe.is_some_and(|m| m.num_experts == 256 && m.top_k == 8)) {
            return Err(HerbertError::Backend("weights.ex8 requires compatible compact experts and per-block Q8 scales".into()));
        }
        if tuning.weights_row8 != 0 && (tuning.weights_row8 & !250 != 0
            || tuning.weights_row8 & !tuning.weights_mix != 0 || !(q4 || (four_int8 && row_groups_q8)) || tuning.weights_expand != 0
            || tuning.weights_mix & 4 != 0 || !cfg.moe.is_some_and(|m| m.num_experts == 256 && m.top_k == 8)) {
            return Err(HerbertError::Backend("weights.row8 must be a dense subset of weights.mix, with no expansion or extra AB".into()));
        }
        if tuning.moe_tilepack != 0 && (tuning.moe_tilepack > 3 || tuning.moe_seg != 1 || tuning.moe_frag != 0
            || !(2..=3).contains(&tuning.moe_grid) || !q4 || tuning.weights_expand != 0 || !tuning.weights_host_layers.is_empty()
            || !cfg.moe.is_some_and(|m| m.num_experts == 256 && m.top_k == 8)) {
            return Err(HerbertError::Backend("moe.tilepack requires compact Q4 experts with weights resident".into()));
        }
        if (tuning.moe_combine != 0 || tuning.moe_routewave != 0) && (!crate::core::half16::F16
            || !matches!(tuning.moe_combine, 0|2|8) || !matches!(tuning.moe_routewave, 0|32|64)
            || cfg.hidden_size != 2048 || !cfg.moe.is_some_and(|m| m.num_experts == 256 && m.top_k == 8)
            || (tuning.moe_routewave != 0 && (!gpu.require_subgroup || !(gpu.min_subgroup..=gpu.max_subgroup).contains(&tuning.moe_routewave)))) {
            return Err(HerbertError::Backend("unsupported Q36 vector combine or routing subgroup".into()));
        }
        if tuning.moe_mfrag != 0 && (!matches!(tuning.moe_mfrag, 2|4|12|14)
            || !matches!(tuning.moe_frag, 11|12|14) || (tuning.moe_mfrag % 10) * (tuning.moe_frag % 10).max(tuning.moe_dfrag) > 8) {
            return Err(HerbertError::Backend("moe.mfrag requires packed half fragments with M*N <= 8".into()));
        }
        if tuning.moe_direct != 0 && (tuning.moe_direct > 3 || !matches!(tuning.moe_mfrag, 2|4)
            || cfg.hidden_size != 2048 || !cfg.moe.is_some_and(|m| m.inter == 512)
            || tuning.moe_direct & 2 != 0 && (tuning.moe_frag%2 != 0 || (tuning.moe_cold/10)%2 != 0)) {
            return Err(HerbertError::Backend("moe.direct needs Q36 adaptive M and even Gate+Up widths for SwiGLU".into()));
        }
        if tuning.moe_cold != 0 {
            let cutoff = tuning.moe_cold / 100 + 1;
            let widths = [(tuning.moe_cold / 10) % 10, tuning.moe_cold % 10];
            if !matches!(tuning.moe_mfrag, 2|4) || tuning.moe_cold >= 200
                || tuning.moe_mfrag <= cutoff || widths == [0,0]
                || widths.iter().any(|&v| !matches!(v, 0|1|2|4|8) || v * cutoff > 8) {
                return Err(HerbertError::Backend("moe.cold requires adaptive moe.mfrag and valid short widths".into()));
            }
        }
        if tuning.moe_dfrag != 0 && (tuning.moe_frag == 0 || !matches!(tuning.moe_dfrag, 1|2|4|8)
            || (tuning.moe_frag>=20 && tuning.moe_dfrag>4)) {
            return Err(HerbertError::Backend("moe.dfrag requires compatible register-fed experts".into()));
        }
        if tuning.moe_frag != 0 && (!matches!(tuning.moe_frag, 1|2|4|8|11|12|14|18|21|22|24|31|32|34)
            || !(2..=3).contains(&tuning.moe_grid) || tuning.moe_seg != (if tuning.moe_frag >= 20 {1} else {2}) || (!q4 && !striped8) || !crate::core::half16::F16
            || !gpu.name.contains("780M") || !gpu.name.contains("RADV") || (!tuning.gemm_tuiles.is_empty() && tuning.moe_single == 0)
            || !cfg.moe.is_some_and(|m| m.num_experts == 256 && m.top_k == 8) || tuning.prefill_block > 8191) {
            return Err(HerbertError::Backend("moe.frag needs 780M RADV, Qwen3.6 MoE, FP16, Q4, moe.grid=2/3 with moe.seg=2 (f16) or 1 (int8)".into()));
        }
        let mut qprefill = false;
        if tuning.prefill_block > 1 && fmt != 0 {
            let psg = tuning.prefill_wave(&gpu);
            let attn = AttnShape::from_config(&cfg, o.capacity.min(cfg.max_position_embeddings));
            let has_delta = (0..cfg.num_layers).any(|l| cfg.is_deltanet_layer(l));
            let bigs: &[bool] = if tuning.prefill_block >= 1024 { &[false, true] } else { &[false] };
            let pads = if o.tune.iter().any(|t| t.starts_with("proj.pad=")) { vec![tuning.proj_pad] } else { vec![tuning.proj_pad, 64, 128, 256] };
            for pad in pads {
                let delta = DeltaShape::from_config(&cfg).padded(pad);
                let attn = attn.padded(pad);
                let fits = prefill_shapes(&cfg, attn, delta, has_delta, fmt, tuning.weights_mix, tuning.weights_row8).iter().all(|&(k, n, out, f)| bigs.iter().all(|&big| QSpec::of(&tuning, &gpu, psg, f, k, n, big, out).is_some()));
                if fits {
                    tuning.proj_pad = pad;
                    qprefill = true;
                    break;
                }
            }
        }
        if qprefill {
            eprintln!(
                "[prefill] the projections on the int8 GEMM against the {} copies (proj.pad={}, gemm.q4ax={}, weights.mix={})",
                match fmt { 1 => "int8 per block", 2 => "int8 per row", _ => "Q4_0" },
                tuning.proj_pad,
                tuning.gemm_q4_ax,
                tuning.weights_mix
            );
            // The shapes `gemm.tuile` and `herbert-vk-probe --tuiles --shapes` take, as `K x N`.
            let attn = AttnShape::from_config(&cfg, o.capacity.min(cfg.max_position_embeddings)).padded(tuning.proj_pad);
            let delta = DeltaShape::from_config(&cfg).padded(tuning.proj_pad);
            let has_delta = (0..cfg.num_layers).any(|l| cfg.is_deltanet_layer(l));
            let mut shapes: Vec<String> = Vec::new();
            for (k, n, _, _) in prefill_shapes(&cfg, attn, delta, has_delta, fmt, tuning.weights_mix, tuning.weights_row8) {
                let s = format!("{k}x{n}");
                if !shapes.contains(&s) {
                    shapes.push(s);
                }
            }
            eprintln!("[prefill] GEMM shapes (K x N): {}", shapes.join(" "));
        } else if drop16 && tuning.prefill_block > 1 {
            eprintln!("[prefill] token by token: the 16-bit weights are not uploaded (weights.drop) and no quantised GEMM takes every projection");
            tuning.prefill_block = 1;
        }
        // Off NVIDIA, where the prefill runs at 32 (`prefill.sg`: AMD, whose default is 64), the prefill attention and the block's
        // recurrence on the tensor cores as NVIDIA's defaults have them, the attention with 16 keys a step where 32 do not fit the
        // workgroup memory (32 KiB on AMD). Set here, not in `Tuning::defaults`: Gemma reads `sdpa.bk` and `sdpa.qreg` for its own
        // kernels. RX 9060 XT, Qwen3.5-4B, prefill tok/s at 4 096 / 16 384 tokens: Q4 3 554 / 1 723 → 5 100 / 4 436 (attention);
        // the 16-bit path 1 618 / 1 156 → 1 895 / 1 985 (attention), 1 948 / 2 040 (and recurrence), the same text.
        // Intel's Xe2 (ANV: 8 × 16 × 16 matrices only) takes the attention in tiles of 8 rows at 16 lanes, the rest of the prefill
        // unchanged.
        if gpu.props.vendor_id != super::context::VENDOR_NVIDIA && tuning.prefill_block > 1 && super::fatc::fits(&gpu, tuning.prefill_wave(&gpu)) {
            let lim = gpu.props.limits.max_compute_shared_memory_size;
            let bks = if asked("sdpa.bk=") { vec![tuning.sdpa_bk] } else { vec![32, 16] };
            let tm = super::fatc::wave(&gpu) / 2;
            if !asked("sdpa.prefill=") && cfg.attn_output_gate {
                if let Some(bk) = bks.into_iter().find(|&bk| super::fatc::shared_bytes(AttnShape::QWEN35_0_8B, bk, tuning.sdpa_qt, tm) <= lim) {
                    tuning.sdpa_prefill = 2;
                    tuning.sdpa_bk = bk;
                    if !asked("sdpa.qreg=") {
                        tuning.sdpa_qreg = 1;
                    }
                }
            }
            if !asked("rec.chunk=") && !cfg.mamba && !cfg.short_conv && crate::spv::ACT_BF16 && gpu.coopmat_half_tiles.contains(&(16, 16, 16)) && tuning.prefill_wave(&gpu) == 32 && tuning.prefill_block.is_multiple_of(dntc::C) {
                tuning.rec_chunk = 4;
            }
            tuning.check(&gpu)?;
        }
        // Still set after this line: `weights.host_layers` by `weights.plan`.
        let mut tuning = tuning;
        eprintln!("[tuning] {}", tuning.summary());
        let mut arena = Arena::new(&gpu)?;
        eprintln!("[vulkan] {}", arena.describe(&gpu));
        // Without the 16-bit matrices on the device, no f16 cache of the checkpoint (18 GB for the 9B): its bf16 is read as it is.
        // Qwen4's MTP (`mtp.draft` > 0): its tensors read with the checkpoint's.
        let mtp_on = cfg.qwen4.is_some() && tuning.mtp_draft > 0;
        crate::model::set_mtp(mtp_on);
        let ck = Checkpoint::load_with(model_dir, !drop16)?;
        crate::model::set_mtp(false);
        drop(cfg);
        let c = ck.config.clone();
        eprintln!(
            "[loader] {} — hidden {}, {} layers, {} heads / {} kv × {}, intermediate {}, vocab {}, rotary {}, linear k {}×{} v {}×{}, tied head {}",
            c.model_type,
            c.hidden_size,
            c.num_layers,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.head_dim,
            c.intermediate_size,
            c.vocab_size,
            c.rotary_ndims,
            c.linear_num_key_heads,
            c.linear_key_head_dim,
            c.linear_num_value_heads,
            c.linear_value_head_dim,
            c.tie_word_embeddings
        );
        let (h, inter, vocab) = (c.hidden_size, c.intermediate_size, c.vocab_size);
        let mut cap = o.capacity.min(c.max_position_embeddings);
        // Qwen4's QSA: every position is visible up to `dense_positions`; beyond, its indexer selects the positions an attention
        // sees (`qsa`, default 1: mounted only when the capacity passes them; `qsa=0` keeps the former bound).
        let qsa_on = c.qwen4.as_ref().is_some_and(|q| cap > q.dense_positions() && tuning.qsa != 0);
        if let Some(q) = &c.qwen4 {
            if cap > q.dense_positions() && !qsa_on {
                eprintln!("[qwen4] {} positions reserved, not {cap}: past them the QSA indexer selects the positions an attention sees (qsa=0)", q.dense_positions());
                cap = q.dense_positions();
            }
            if qsa_on {
                eprintln!("[qwen4] QSA indexer mounted: {cap} positions, the attention sees all of the first {} then {} groups of {} and the current one", q.dense_positions(), q.budget / q.compress, q.compress);
            }
        }
        let cap = cap;
        use super::kv8::Layout;
        let kv_layout = match (tuning.kv_bits,tuning.kv_pair) {
            (16,0) => Layout::Fp16,
            (8,0) => Layout::Byte,
            (8,1) if gpu.float16 => Layout::Pair,
            _ => return Err(HerbertError::Config("kv.bits=16/8, kv.pair=1 requires KV8 and shaderFloat16".into())),
        };
        let compact = kv_layout.compact();
        let mut qsa_layers: HashMap<vk::Buffer, QsaLayer> = HashMap::new();
        let max_range = gpu.props.limits.max_storage_buffer_range as u64;
        let attn = AttnShape::from_config(&c, cap).padded(tuning.proj_pad);
        let delta = DeltaShape::from_config(&c).padded(tuning.proj_pad);
        let has_delta = (0..c.num_layers).any(|l| c.is_deltanet_layer(l));

        if compact {
            if !crate::core::half16::F16 || c.qwen4.is_none() || attn.head_dim != 256
                || c.no_rope.contains(&true) || !matches!(tuning.wave, 32 | 64)
                || !matches!(tuning.prefill_wave(&gpu), 32 | 64)
                || tuning.sdpa_prefill != 2 || tuning.sdpa_split == 0 || tuning.sdpa_gq == 0
                || (!asked("sdpa.split=") && !asked("sdpa.gq=") && tuning.auto_decode != 0)
            {
                return Err(HerbertError::Config("kv.bits=8 requires Qwen4 FP16 hd256, wave32/64, sdpa.prefill=2, explicit grouped split attention (sdpa.split=8 sdpa.gq=8 on mini)".into()));
            }
            if qsa_on && (tuning.qsa_direct == 0 || tuning.qsa_fuse == 0) {
                return Err(HerbertError::Config("kv.bits=8 past dense positions requires qsa.direct=1 qsa.fuse=1".into()));
            }
        }
        let cache_bytes_for = |width: usize| if compact { width as u64 / 256 * cap as u64 * 272 } else { width as u64 * cap as u64 * 2 };

        // ── weights ──
        let packs = tuning.gemm == 0 && tuning.simt == 3 && tuning.gemm_pack != 0 && tuning.prefill_block > 1;
        let bk = tuning.simt_k as usize;
        let weights_place = if tuning.weights_local != 0 { Place::DeviceOnly } else { Place::Device };
        let up = |arena: &mut Arena, data: &[u8]| -> Result<Buffer> {
            if data.len() as u64 > max_range {
                return Err(HerbertError::Backend(format!(
                    "a tensor of {} MiB exceeds maxStorageBufferRange ({} MiB)",
                    data.len() >> 20,
                    max_range >> 20
                )));
            }
            arena.alloc_with(&gpu, data, weights_place)
        };
        // Several tensors in one buffer, each written at its place (no host concatenation).
        let up_parts = |arena: &mut Arena, parts: &[&[Bf16]]| -> Result<Buffer> {
            let total: u64 = parts.iter().map(|p| std::mem::size_of_val(*p) as u64).sum();
            if total > max_range {
                return Err(HerbertError::Backend(format!("a tensor of {} MiB exceeds maxStorageBufferRange ({} MiB)", total >> 20, max_range >> 20)));
            }
            let b = arena.alloc(&gpu, total, weights_place)?;
            let mut off = 0u64;
            for p in parts {
                arena.upload(&gpu, b, off, as_bytes(p))?;
                off += std::mem::size_of_val(*p) as u64;
            }
            Ok(b)
        };
        // The quantised copies (`weights.q4` Q4_0, `weights.q8` int8: 1 per block of 32, 2 per row) of the matrices listed here,
        // built after the loop (`build_copies`); the 16-bit ones uploaded unless `drop16`, a 16-byte placeholder keying each then.
        let (want_q4, q8_mode) = (tuning.weights_q4 != 0, tuning.weights_q8);
        let mut qmats: Vec<QMat> = Vec::new();
        let qmat = |name: String, key: Buffer, parts: Vec<(Option<String>, usize)>, n: usize, k: usize| QMat { name, key, parts, n, k, int8: false, row8: false, only8: false, host: false, pad_unkeyed: false };
        let embed = if drop16 {
            arena.alloc(&gpu, 16, Place::Device)?
        } else {
            let embed_host = ck.bf16("embed_tokens", vocab * h)?;
            up(&mut arena, as_bytes(&embed_host))?
        };
        qmats.push(qmat("embed".into(), embed, vec![(Some("embed_tokens".into()), vocab * h)], vocab, h));
        let lm_head = if ck.has("lm_head") {
            let b = if drop16 { arena.alloc(&gpu, 16, Place::Device)? } else { up(&mut arena, as_bytes(&ck.bf16("lm_head", vocab * h)?))? };
            qmats.push(qmat("lm_head".into(), b, vec![(Some("lm_head".into()), vocab * h)], vocab, h));
            b
        } else if c.tie_word_embeddings {
            embed
        } else {
            return Err(HerbertError::ModelLoad("no lm_head and tie_word_embeddings is false".into()));
        };
        // The large matrices on the host only for their 16-bit upload: none when `drop16` (their bf16 is read by `build_copies`).
        let big = |key: &str, len: usize| -> Result<std::borrow::Cow<'_, [Bf16]>> { if drop16 { Ok(std::borrow::Cow::Borrowed(&[][..])) } else { ck.bf16(key, len) } };
        let final_norm = if c.qwen4.is_some() { arena.alloc(&gpu, 16, Place::Device)? } else { up(&mut arena, as_bytes(&ck.bf16("norm", h)?))? };
        // Qwen4: a gated mixer of the streams (`which` its prefix), its two matrices keyed for their quantised copies.
        let hcw = |arena: &mut Arena, qmats: &mut Vec<QMat>, which: &str, inject: bool| -> Result<super::qwen4::HcW> {
            let q = c.qwen4.as_ref().expect("qwen4");
            let (hc, lr) = (q.hc, q.lowrank);
            let hh = hc * h;
            let norm = up(arena, as_bytes(&ck.bf16(&format!("{which}.hc_norm.weight"), hh)?))?;
            let down_k = format!("{which}.input_mix_weight_down.weight");
            let inj_k = format!("{which}.block_inject_weight.weight");
            let up_k = format!("{which}.input_mix_weight_up.weight");
            // With the injection, zero rows after it up to `Qwen4::dn_rows` (the block's GEMM; the decode reads the first
            // `lowrank + hc`).
            let n_dn = if inject { q.dn_rows() } else { lr };
            let pad = vec![0; (n_dn - lr - if inject { hc } else { 0 }) * hh];
            let dn = if drop16 {
                arena.alloc(&gpu, 16, Place::Device)?
            } else if inject {
                up_parts(arena, &[&ck.bf16(&down_k, lr * hh)?, &ck.bf16(&inj_k, hc * hh)?, &pad])?
            } else {
                up(arena, as_bytes(&ck.bf16(&down_k, lr * hh)?))?
            };
            let mut parts = vec![(Some(down_k), lr * hh)];
            if inject {
                parts.push((Some(inj_k), hc * hh));
                parts.push((None, pad.len()));
            }
            qmats.push(QMat { pad_unkeyed: true, ..qmat(format!("{which}.dn"), dn, parts, n_dn, hh) });
            let upw = if drop16 { arena.alloc(&gpu, 16, Place::Device)? } else { up(arena, as_bytes(&ck.bf16(&up_k, hh * lr)?))? };
            qmats.push(qmat(format!("{which}.up"), upw, vec![(Some(up_k), hh * lr)], hh, lr));
            Ok(super::qwen4::HcW { norm, dn, up: upw })
        };
        let mut layers = Vec::with_capacity(c.num_layers);
        // Qwen4's MTP: its layer after the model's (an attention layer with experts, no PLE), named `mtp.<field>`.
        for l in 0..c.num_layers + mtp_on as usize {
            let mtp_l = l == c.num_layers;
            let p = |f: &str| if mtp_l { format!("mtp.{f}") } else { format!("{l}.{f}") };
            // Qwen4: no pre-norms (the mixers of the streams stand for them).
            let (input_norm, post_norm) = if c.qwen4.is_some() {
                let none = arena.alloc(&gpu, 16, Place::Device)?;
                (none, none)
            } else {
                (up(&mut arena, as_bytes(&ck.bf16(&p("input_layernorm.weight"), h)?))?, up(&mut arena, as_bytes(&ck.bf16(&p("post_attention_layernorm.weight"), h)?))?)
            };
            // `lfm2_moe`'s expert layers have no dense MLP (no shared expert): placeholders, no copies.
            let dense = c.moe_lfm.is_none() || !(mtp_l || c.is_moe_layer(l));
            let none: std::borrow::Cow<'_, [Bf16]> = std::borrow::Cow::Borrowed(&[][..]);
            let gate = if dense { big(&p("mlp.gate_proj.weight"), inter * h)? } else { none.clone() };
            let upw = if dense { big(&p("mlp.up_proj.weight"), inter * h)? } else { none.clone() };
            let gate_up = if drop16 || !dense { arena.alloc(&gpu, 16, Place::Device)? } else { up_parts(&mut arena, &[&gate, &upw])? };
            let down_host = if dense { big(&p("mlp.down_proj.weight"), h * inter)? } else { none };
            let down = if drop16 || !dense { arena.alloc(&gpu, 16, Place::Device)? } else { up(&mut arena, as_bytes(&down_host))? };
            if dense {
                qmats.push(qmat(p("gate_up"), gate_up, vec![(Some(p("mlp.gate_proj.weight")), inter * h), (Some(p("mlp.up_proj.weight")), inter * h)], 2 * inter, h));
                qmats.push(qmat(p("down"), down, vec![(Some(p("mlp.down_proj.weight")), h * inter)], h, inter));
            }
            // `gemm.pack`: (rows, K, host copy) of the four prefill projections.
            let mut pk: Vec<Buffer> = Vec::new();
            if packs && !dense {
                return Err(HerbertError::Config("--tune gemm.pack: not with lfm2_moe's expert layers".into()));
            }
            if packs {
                pk.push(up(&mut arena, as_bytes(&pf::pack_simt3(&concat(&[&gate, &upw]), 2 * inter, h, bk)))?);
                pk.push(up(&mut arena, as_bytes(&pf::pack_simt3(&down_host, h, inter, bk)))?);
            }
            drop((gate, upw, down_host));
            let mixer = if c.short_conv && (!mtp_l && c.is_deltanet_layer(l)) {
                // LFM2's short conv in the DeltaNet's places: `in_proj` `[B | C | x]` (padded) as the projection, the conv's
                // `[hidden][conv]` taps, `out_proj`; no recurrent state (a placeholder), the conv state the last `conv − 1`
                // values of `B·x` per channel, 16-bit.
                let (cd, value) = (delta.conv_dim() as usize, delta.value() as usize);
                let inp = big(&p("conv.in_proj.weight"), cd * h)?;
                let pad = vec![0; delta.pad as usize * h];
                let proj = if drop16 { arena.alloc(&gpu, 16, Place::Device)? } else { up_parts(&mut arena, &[&inp, &pad])? };
                qmats.push(qmat(p("proj"), proj, vec![(Some(p("conv.in_proj.weight")), cd * h), (None, delta.pad as usize * h)], delta.proj_width() as usize, h));
                if packs {
                    pk.push(up(&mut arena, as_bytes(&pf::pack_simt3(&concat(&[&inp, &pad]), delta.proj_width() as usize, h, bk)))?);
                }
                drop((inp, pad));
                let conv_w = up(&mut arena, as_bytes(&ck.bf16(&p("conv.conv.weight"), value * delta.conv as usize)?))?;
                let out_host = big(&p("conv.out_proj.weight"), h * value)?;
                let out = if drop16 { arena.alloc(&gpu, 16, Place::Device)? } else { up(&mut arena, as_bytes(&out_host))? };
                qmats.push(qmat(p("out"), out, vec![(Some(p("conv.out_proj.weight")), h * value)], h, value));
                if packs {
                    pk.push(up(&mut arena, as_bytes(&pf::pack_simt3(&out_host, h, value, bk)))?);
                }
                let none = arena.alloc(&gpu, 16, Place::Device)?;
                let conv_state = arena.alloc(&gpu, (delta.conv_state_len() as usize * 2) as u64, Place::Device)?;
                Mixer::Delta { proj, conv_w, a_log: none, dt_bias: none, norm: none, out, conv_state, rec_state: arena.alloc(&gpu, 16, Place::Device)?, ab: None, mamba: None }
            } else if !mtp_l && c.is_deltanet_layer(l) {
                let (key, value, nv) = (delta.key() as usize, delta.value() as usize, delta.v_heads as usize);
                let conv_dim = delta.conv_dim() as usize;
                let qkv = big(&p("linear_attn.in_proj_qkv.weight"), conv_dim * h)?;
                let z = big(&p("linear_attn.in_proj_z.weight"), value * h)?;
                let a = big(&p("linear_attn.in_proj_a.weight"), nv * h)?;
                let b = big(&p("linear_attn.in_proj_b.weight"), nv * h)?;
                let _ = key;
                let pad = vec![0; delta.pad as usize * h];
                let proj = if drop16 { arena.alloc(&gpu, 16, Place::Device)? } else { up_parts(&mut arena, &[&qkv, &z, &a, &b, &pad])? };
                qmats.push(qmat(
                    p("proj"),
                    proj,
                    vec![
                        (Some(p("linear_attn.in_proj_qkv.weight")), conv_dim * h),
                        (Some(p("linear_attn.in_proj_z.weight")), value * h),
                        (Some(p("linear_attn.in_proj_a.weight")), nv * h),
                        (Some(p("linear_attn.in_proj_b.weight")), nv * h),
                        (None, delta.pad as usize * h),
                    ],
                    delta.proj_width() as usize,
                    h,
                ));
                if packs {
                    pk.push(up(&mut arena, as_bytes(&pf::pack_simt3(&concat(&[&qkv, &z, &a, &b, &pad]), delta.proj_width() as usize, h, bk)))?);
                }
                drop((qkv, z, a, b, pad));
                // `weights.mix` bit 4: the `a`·`b` rows (the decay's and β's inputs) also in int8 per block of 32, their own copy.
                let ab = if want_q4 && tuning.weights_mix & 4 != 0 {
                    let key = arena.alloc(&gpu, 16, Place::Device)?;
                    let n = ab_rows(delta) as usize;
                    qmats.push(QMat {
                        name: p("ab"),
                        key,
                        parts: vec![
                            (Some(p("linear_attn.in_proj_a.weight")), nv * h),
                            (Some(p("linear_attn.in_proj_b.weight")), nv * h),
                            (None, (n - 2 * nv) * h),
                        ],
                        n,
                        k: h,
                        int8: true,
                        row8: false,
                        only8: true,
                        host: false,
                        pad_unkeyed: false,
                    });
                    Some(key)
                } else {
                    None
                };
                let conv_w = up(&mut arena, as_bytes(&ck.bf16(&p("linear_attn.conv1d.weight"), conv_dim * delta.conv as usize)?))?;
                let a_log = up(&mut arena, as_bytes(&ck.f32(&p("linear_attn.A_log"), nv)?))?;
                let dt_bias = up(&mut arena, as_bytes(&ck.f32(&p("linear_attn.dt_bias"), nv)?))?;
                let norm = up(&mut arena, as_bytes(&ck.bf16(&p("linear_attn.norm.weight"), if c.mamba { value } else { delta.v_dim as usize })?))?;
                let mamba = if c.mamba {
                    Some(MambaBufs {
                        conv_b: up(&mut arena, as_bytes(&ck.f32(&p("linear_attn.conv1d.bias"), conv_dim)?))?,
                        d: up(&mut arena, as_bytes(&ck.f32(&p("linear_attn.D"), nv)?))?,
                    })
                } else {
                    None
                };
                let out_host = big(&p("linear_attn.out_proj.weight"), h * value)?;
                let out = if drop16 { arena.alloc(&gpu, 16, Place::Device)? } else { up(&mut arena, as_bytes(&out_host))? };
                qmats.push(qmat(p("out"), out, vec![(Some(p("linear_attn.out_proj.weight")), h * value)], h, value));
                if packs {
                    pk.push(up(&mut arena, as_bytes(&pf::pack_simt3(&out_host, h, value, bk)))?);
                }
                let conv_state = arena.alloc(&gpu, (conv_dim * delta.conv as usize * ACT_BYTES) as u64, Place::Device)?;
                let rec_state = arena.alloc(&gpu, (delta.state_len() as usize * crate::spv::state_bytes()) as u64, Place::Device)?;
                Mixer::Delta { proj, conv_w, a_log, dt_bias, norm, out, conv_state, rec_state, ab, mamba }
            } else {
                let (qw, kvw) = (attn.q_width() as usize, attn.kv_width() as usize);
                let q = big(&p("self_attn.q_proj.weight"), qw * h)?;
                let k = big(&p("self_attn.k_proj.weight"), kvw * h)?;
                let v = big(&p("self_attn.v_proj.weight"), kvw * h)?;
                // LFM3: the gate per head (`gate_proj`, `heads` rows) after `[q | k | v]`, then the padding's zero rows.
                let (gw, padw) = (attn.gate_width() as usize, attn.pad as usize);
                let g = if gw > 0 { big(&p("self_attn.gate_proj.weight"), gw * h)? } else { std::borrow::Cow::Borrowed(&[][..]) };
                let zeros = vec![0; padw * h];
                let qkv = if drop16 { arena.alloc(&gpu, 16, Place::Device)? } else { up_parts(&mut arena, &[&q, &k, &v, &g, &zeros])? };
                let mut parts = vec![(Some(p("self_attn.q_proj.weight")), qw * h), (Some(p("self_attn.k_proj.weight")), kvw * h), (Some(p("self_attn.v_proj.weight")), kvw * h)];
                if gw > 0 {
                    parts.push((Some(p("self_attn.gate_proj.weight")), gw * h));
                }
                if padw > 0 {
                    parts.push((None, padw * h));
                }
                qmats.push(qmat(p("qkv"), qkv, parts, attn.qkv_width() as usize, h));
                if packs {
                    pk.push(up(&mut arena, as_bytes(&pf::pack_simt3(&concat(&[&q, &k, &v, &g, &zeros]), attn.qkv_width() as usize, h, bk)))?);
                }
                drop((g, zeros));
                // Without per-head norms the RoPE kernel reads the biases (`[q | k | v]`) in `q_norm`'s place, or nothing.
                let (q_norm, k_norm) = if c.qk_norm {
                    (up(&mut arena, as_bytes(&ck.bf16(&p("self_attn.q_norm.weight"), c.head_dim)?))?, up(&mut arena, as_bytes(&ck.bf16(&p("self_attn.k_norm.weight"), c.head_dim)?))?)
                } else if c.qkv_bias {
                    let b = up(&mut arena, as_bytes(&ck.bf16(&p("self_attn.qkv_bias"), qw + 2 * kvw)?))?;
                    (b, b)
                } else {
                    let none = arena.alloc(&gpu, 16, Place::Device)?;
                    (none, none)
                };
                let o_host = big(&p("self_attn.o_proj.weight"), h * attn.out_width() as usize)?;
                let o = if drop16 { arena.alloc(&gpu, 16, Place::Device)? } else { up(&mut arena, as_bytes(&o_host))? };
                qmats.push(qmat(p("o"), o, vec![(Some(p("self_attn.o_proj.weight")), h * attn.out_width() as usize)], h, attn.out_width() as usize));
                if packs {
                    pk.push(up(&mut arena, as_bytes(&pf::pack_simt3(&o_host, h, attn.out_width() as usize, bk)))?);
                }
                let cache_bytes = cache_bytes_for(kvw);
                if cache_bytes > max_range {
                    return Err(HerbertError::Config(format!("K/V buffer of {cache_bytes} bytes exceeds maxStorageBufferRange {max_range}")));
                }
                let k_cache = arena.alloc(&gpu, cache_bytes, Place::Device)?;
                let v_cache = arena.alloc(&gpu, cache_bytes, Place::Device)?;
                // Qwen4's QSA indexer: `index_qk_proj` (its Q4_0 copy keyed), its two norms, the raw keys of the incomplete group
                // (f32 `[compress][dim]`, a state) and the compressed keys (f32 `[capacity / compress][dim]`).
                if let (true, false, Some(q)) = (qsa_on, mtp_l, &c.qwen4) {
                    let (iw, id) = ((q.index_heads + 1) * q.index_dim, q.index_dim);
                    let key = p("self_attn.indexer.index_qk_proj.weight");
                    let qk = if drop16 { arena.alloc(&gpu, 16, Place::Device)? } else { up(&mut arena, as_bytes(&big(&key, iw * h)?))? };
                    qmats.push(qmat(p("qsa.qk"), qk, vec![(Some(key), iw * h)], iw, h));
                    let qn = up(&mut arena, as_bytes(&ck.bf16(&p("self_attn.indexer.q_layernorm.weight"), id)?))?;
                    let kn = up(&mut arena, as_bytes(&ck.bf16(&p("self_attn.indexer.k_layernorm.weight"), id)?))?;
                    let tail = arena.alloc(&gpu, (q.compress * id * 4) as u64, Place::Device)?;
                    let ckeys = arena.alloc(&gpu, ((cap / q.compress + 1) * id * 4) as u64, Place::Device)?;
                    qsa_layers.insert(k_cache.buf, QsaLayer { qk, qn, kn, tail, ck: ckeys, ck_lanes: vec![ckeys] });
                }
                Mixer::Attention { qkv, q_norm, k_norm, o, k_cache, v_cache }
            };
            let packed = if packs { Some([pk[0], pk[1], pk[2], pk[3]]) } else { None };
            // `qwen3_5_moe`: the router and the shared expert's gate in 16 bits; the expert stacks only as their quantised copies
            // (keys), from the stacked tensors or one per expert (`[gate_e; up_e]` for gate·up).
            let moe = match c.moe {
                Some(mc) if (mtp_l || c.is_moe_layer(l)) => {
                    if !want_q4 && q8_mode == 0 {
                        return Err(HerbertError::Config("the experts of qwen3_5_moe need their Q4_0 or int8 copies (weights.q4 or weights.q8)".into()));
                    }
                    let (e, mi) = (mc.num_experts, mc.inter);
                    let router = up(&mut arena, as_bytes(&ck.bf16(&p("mlp.gate.weight"), e * h)?))?;
                    let (shared_gate, expert_bias) = if c.moe_lfm.is_some() {
                        (arena.alloc(&gpu, 16, Place::Device)?, Some(up(&mut arena, as_bytes(&ck.f32(&p("mlp.expert_bias"), e)?))?))
                    } else {
                        (up(&mut arena, as_bytes(&ck.bf16(&p("mlp.shared_expert_gate.weight"), h)?))?, None)
                    };
                    let (gu_key, dn_key) = (arena.alloc(&gpu, 16, Place::Device)?, arena.alloc(&gpu, 16, Place::Device)?);
                    let (gu_parts, dn_parts): (Vec<(Option<String>, usize)>, Vec<(Option<String>, usize)>) = if ck.has(&p("mlp.experts.gate_up_proj")) {
                        (vec![(Some(p("mlp.experts.gate_up_proj")), e * 2 * mi * h)], vec![(Some(p("mlp.experts.down_proj")), e * h * mi)])
                    } else {
                        (
                            (0..e).flat_map(|x| [(Some(p(&format!("mlp.experts.{x}.gate_proj.weight"))), mi * h), (Some(p(&format!("mlp.experts.{x}.up_proj.weight"))), mi * h)]).collect(),
                            (0..e).map(|x| (Some(p(&format!("mlp.experts.{x}.down_proj.weight"))), h * mi)).collect(),
                        )
                    };
                    qmats.push(qmat(p("experts.gate_up"), gu_key, gu_parts, e * 2 * mi, h));
                    qmats.push(qmat(p("experts.down"), dn_key, dn_parts, e * h, mi));
                    Some(MoeLayer { router, shared_gate, gate_up: gu_key, down: dn_key, expert_bias })
                }
                _ => None,
            };
            let no_rope = c.no_rope.get(l).copied().unwrap_or(false);
            let (post_mix, post_mlp) = if c.sandwich_norm {
                (Some(up(&mut arena, as_bytes(&ck.bf16(&p("post_operator_norm.weight"), h)?))?), Some(up(&mut arena, as_bytes(&ck.bf16(&p("post_ffn_norm.weight"), h)?))?))
            } else {
                (None, None)
            };
            let q4 = match &c.qwen4 {
                Some(q) => {
                    let attn_hc = hcw(&mut arena, &mut qmats, &p("attn_hyper_connection"), true)?;
                    let mlp_hc = hcw(&mut arena, &mut qmats, &p("mlp_hyper_connection"), true)?;
                    let ple = if !mtp_l && q.ple_layers.contains(&l) {
                        let (hh, pd) = (q.hc * h, q.ple_dim);
                        let (kk, vk_) = (p("ple.key_proj.weight"), p("ple.value_proj.weight"));
                        let kv = if drop16 { arena.alloc(&gpu, 16, Place::Device)? } else { up_parts(&mut arena, &[&ck.bf16(&kk, hh * pd)?, &ck.bf16(&vk_, h * pd)?])? };
                        qmats.push(qmat(p("ple.kv"), kv, vec![(Some(kk), hh * pd), (Some(vk_), h * pd)], hh + h, pd));
                        let hist = (q.ple_conv - 1) * q.ngram;
                        Some(super::qwen4::PleW {
                            kv,
                            wk: up(&mut arena, as_bytes(&ck.bf16(&p("ple.norm_key.weight"), hh)?))?,
                            wq: up(&mut arena, as_bytes(&ck.bf16(&p("ple.norm_query.weight"), hh)?))?,
                            wc: up(&mut arena, as_bytes(&ck.bf16(&p("ple.norm_conv.weight"), hh)?))?,
                            conv_w: up(&mut arena, as_bytes(&ck.bf16(&p("ple.conv1d.weight"), hh * q.ple_conv)?))?,
                            state: arena.alloc(&gpu, (hh * hist * 4) as u64, Place::Device)?,
                        })
                    } else {
                        None
                    };
                    Some(super::qwen4::LayerHc { attn: attn_hc, mlp: mlp_hc, ple })
                }
                None => None,
            };
            layers.push(Layer { input_norm, post_norm, gate_up, down, mixer, packed, moe, no_rope, sliding: !mtp_l && c.is_sliding(l), post_mix, post_mlp, q4 });
        }
        let hc_mixer = if c.qwen4.is_some() { Some(hcw(&mut arena, &mut qmats, "hc_mixer", false)?) } else { None };
        // Qwen4's MTP: its layer (the last pushed), its last mixer, `fc_embedding`, `fc_hidden` (their Q4_0 copies keyed) and norms.
        let mtp_w = if mtp_on {
            let layer = layers.pop().expect("the MTP's layer");
            let mixer = hcw(&mut arena, &mut qmats, "mtp.hc_mixer", false)?;
            let mat = |arena: &mut Arena, qmats: &mut Vec<QMat>, name: &str| -> Result<Buffer> {
                let key = format!("mtp.{name}.weight");
                let b = if drop16 { arena.alloc(&gpu, 16, Place::Device)? } else { up(arena, as_bytes(&big(&key, h * h)?))? };
                qmats.push(qmat(format!("mtp.{name}"), b, vec![(Some(key), h * h)], h, h));
                Ok(b)
            };
            let fc_e = mat(&mut arena, &mut qmats, "fc_embedding")?;
            let fc_h = mat(&mut arena, &mut qmats, "fc_hidden")?;
            let q = c.qwen4.as_ref().expect("qwen4");
            let norm_e = up(&mut arena, as_bytes(&ck.bf16("mtp.pre_fc_norm_embedding.weight", h)?))?;
            let norm_h = up(&mut arena, as_bytes(&ck.bf16("mtp.pre_fc_norm_hidden.weight", q.hc * h)?))?;
            Some(MtpW { layer, mixer, fc_e, fc_h, norm_e, norm_h })
        } else {
            None
        };
        let ngram: Vec<super::qwen4::Ngram> = match &c.qwen4 {
            Some(q) => super::qwen4::open_tables(&ck.dir, &ck, q, vocab, &tuning.ple_ngram, tuning.ple_pread != 0)?,
            None => Vec::new(),
        };
        // `weights.mix`: the head (the embedding when tied) and the DeltaNet's output projections in int8 per block of 32.
        let head_name = if ck.has("lm_head") { "lm_head" } else { "embed" };
        for m in &mut qmats {
            let bit = if four && (m.name.contains("_hyper_connection.") || m.name.starts_with("hc_mixer.")) {
                128
            } else if four && m.name=="embed" {
                256
            } else if four && m.name.ends_with(".ple.kv") {
                512
            } else { match m.name.split_once('.').map(|(_, role)| role) {
                Some("out") => 2,
                Some("proj") => 8,
                Some("qkv") => 16,
                Some("o") => 32,
                Some("gate_up" | "down") => 64,
                _ => 0,
            }};
            m.row8 = tuning.weights_row8 & bit != 0;
            let routed8 = (tuning.weights_ex8 & 1 != 0 && m.name.ends_with(".experts.gate_up")) ||
                (tuning.weights_ex8 & 2 != 0 && m.name.ends_with(".experts.down"));
            m.int8 = m.only8 || routed8 || (row_groups_q8 && m.row8) || want_q4 && ((tuning.weights_mix & 1 != 0 && m.name == head_name)
                || (tuning.weights_mix & 2 != 0 && m.name.ends_with(".out")) || tuning.weights_mix & bit != 0);
        }
        // `weights.plan`: the fewest last layers in the host's memory that let the rest fit the device's budget (VK_EXT_memory_budget):
        // what the process uses already (the 16-bit small tensors, the K/V and the recurrent states), the copies of the other
        // layers and the head, a block's activations and, when some are in the host, the slot their prefill copies go into;
        // 2.5 % of the budget and 256 MiB kept free. A dense layer in the host is read over the bus every token (no cache helps):
        // the fewest is the fastest decode.
        let packed_expert = |m: &QMat| {
            (tuning.moe_tilepack & 1 != 0 && m.name.ends_with(".experts.gate_up")) ||
            (tuning.moe_tilepack & 2 != 0 && m.name.ends_with(".experts.down"))
        };
        if tuning.weights_plan != 0 && !asked("weights.host_layers=") && want_q4 && tuning.weights_q8 == 0 {
            // `gemm.tuile` with the weights or their scales by tiles: a second copy of the same size (`build_copies`).
            let tiled = |m: &QMat| packed_expert(m) || !m.int8 && m.n.is_multiple_of(64) && m.k.is_multiple_of(64) && tuning.gemm_tuiles.iter().any(|t| (t.0 as usize, t.1 as usize) == (m.k, m.n) && t.5 & 3 != 0);
            let bytes = |m: &QMat| -> u64 {
                let nk = (m.n * m.k) as u64;
                if m.row8 {
                    nk.next_multiple_of(256) + m.n as u64 * 8
                } else if m.int8 {
                    nk.next_multiple_of(256) + nk / 32 * 2
                } else {
                    ((nk / 2).next_multiple_of(256) + nk / 32 * 2) * if tiled(m) { 2 } else { 1 }
                }
            };
            let nl = c.num_layers;
            // Per layer, the bytes of each of its matrices (`weights.host_parts`' names).
            let mut per_part: Vec<HashMap<String, u64>> = vec![HashMap::new(); nl];
            let mut others = 0u64;
            for m in qmats.iter().filter(|m| !m.only8 || m.int8) {
                match m.name.split_once('.').and_then(|(l, part)| Some((l.parse::<usize>().ok()?, part))) {
                    Some((l, part)) => *per_part[l].entry(part.to_string()).or_default() += bytes(m),
                    None => others += bytes(m),
                }
            }
            let per_layer: Vec<u64> = per_part.iter().map(|p| p.values().sum()).collect();
            // Bytes a row of a block's activations takes (`Acts`), and those that do not follow the rows.
            let rows = tuning.prefill_block.max(1) as usize;
            let qk_max = 2 * inter.max(h).max(delta.value() as usize);
            let per_row = 4 + 4 * h + 2 * attn.qkv_width() as usize + 2 * attn.out_width() as usize + 6 * inter
                + if has_delta { (delta.proj_width() as usize + 2 * delta.v_heads as usize + delta.value() as usize) * ACT_BYTES + 2 * delta.value() as usize + delta.v_heads as usize * 64 } else { 0 }
                + qk_max + qk_max / 8;
            let per_row = per_row + c.moe.map_or(0, |m| 2 * m.num_experts + 8 * m.top_k + 4 * m.num_experts + 2 * m.top_k * (2 * m.inter + h) + 4 * h);
            // Qwen4: the streams (f32), their normed copy, `up`, `dn`, `u`, the second output, the PLE's projection, input,
            // `gv` and `gvn`.
            let per_row = per_row + c.qwen4.as_ref().map_or(0, |q| 8 * q.hc * h + 2 * (q.dn_rows() + q.lowrank + h + (q.hc + 1) * h + q.ple_dim) + if q.ple_layers.is_empty() { 0 } else { 8 * q.hc * h });
            let fixed = 2 * vocab + attn.heads as usize * cap * 4 + (64 << 20);
            let acts = (rows * per_row + fixed) as u64;
            let dev_heap = (0..gpu.mem_props.memory_heap_count as usize).filter(|&i| gpu.mem_props.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).max_by_key(|&i| gpu.mem_props.memory_heaps[i].size);
            let host_heap = (0..gpu.mem_props.memory_heap_count as usize).find(|&i| !gpu.mem_props.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL));
            let gib = |x: u64| x as f64 / (1u64 << 30) as f64;
            if let (Some(b), Some(dh), Some(hh)) = (gpu.memory_budget(), dev_heap, host_heap) {
                let (budget, usage) = b[dh];
                // What the server allocates after the load (`place.lanes`, `place.snapshots`): the other lanes' K/V caches, and
                // the snapshots of the DeltaNet's states unless they go to the host's memory, first when the layers would not
                // all fit with them on the device (herbert-cuda-q4's order: a request copies at most one each way).
                let kv_lane = (0..nl).filter(|&l| !c.is_deltanet_layer(l)).count() as u64 * 2 * cache_bytes_for(attn.kv_width() as usize);
                let snap = (0..nl).filter(|&l| c.is_deltanet_layer(l)).count() as u64 * (if delta.short { delta.conv_state_len() as usize * 2 + 16 } else { (delta.conv_dim() * delta.conv) as usize * ACT_BYTES + delta.state_len() as usize * crate::spv::state_bytes() }) as u64;
                let (lanes_b, snaps_b) = (tuning.place_lanes as u64 * kv_lane, tuning.place_snapshots as u64 * snap);
                let base = usage + others + acts + budget / 40 + (256 << 20);
                if snaps_b > 0 && tuning.snapshots_host == 0 && !asked("snapshots.host=") && base + lanes_b + snaps_b + per_layer.iter().sum::<u64>() > budget {
                    tuning.snapshots_host = 1;
                    eprintln!("[plan] {} snapshots of {:.1} MiB in the host's memory: the layers would not all fit with them", tuning.place_snapshots, snap as f64 / (1u64 << 20) as f64);
                }
                let server = lanes_b + if tuning.snapshots_host == 0 { snaps_b } else { 0 };
                let room = budget.saturating_sub(base + server);
                let host_room = (b[hh].0 * 9 / 10).saturating_sub(b[hh].1);
                // `weights.stream`: the n layers in the host spread over the model, the last one the model's last (the transfer
                // queue copies the next one while the layers between run; after the last streamed layer only the head runs
                // before the next token's copies), two slots; else the last n, one slot (the prefill's).
                let stream = tuning.weights_stream != 0 && gpu.xfer.is_some() && gpu.timeline;
                let chosen = |n: usize| -> Vec<usize> { if stream { (0..n).map(|i| nl - 1 - (n - 1 - i) * nl / n).collect() } else { (nl - n..nl).collect() } };
                // Which matrices of a chosen layer go to the host (`weights.host_parts`): the whole layer, its MLP or its gate·up
                // alone. The slots take the largest layer's share: the smaller the share, the less a slot costs the device, the
                // more layers it takes. The set read or copied over the bus least a token is kept.
                // `qwen3_5_moe`: the expert stacks alone too, read in place (a token reads its 8 experts of 256 there: 14 MiB a
                // layer of Qwen3.6-35B-A3B), never in a slot.
                let part_sets: Vec<&str> = if asked("weights.host_parts=") {
                    vec![tuning.weights_host_parts.as_str()]
                } else if c.moe.is_some() {
                    vec!["experts", "all", "mlp", "gate_up"]
                } else {
                    vec!["all", "mlp", "gate_up"]
                };
                let mut best: Option<(u64, String, usize, Vec<usize>)> = None;
                let mut line = String::new();
                for parts in part_sets {
                    let names = host_part_set(parts)?;
                    let share: Vec<u64> = per_part.iter().map(|p| names.iter().map(|&n| p.get(n).copied().unwrap_or(0)).sum()).collect();
                    let staged: Vec<u64> = per_part.iter().map(|p| names.iter().filter(|n| !EXPERTS.contains(n)).map(|&n| p.get(n).copied().unwrap_or(0)).sum()).collect();
                    let fits = |n: usize| {
                        let set = chosen(n);
                        let host: u64 = set.iter().map(|&l| share[l]).sum();
                        let dev: u64 = per_layer.iter().sum::<u64>() - host;
                        let slot = set.iter().map(|&l| staged[l]).max().unwrap_or(0) * if stream { 2 } else { 1 };
                        dev + slot <= room && host <= host_room
                    };
                    if let Some(n) = (0..=nl).find(|&n| fits(n)) {
                        let set = chosen(n);
                        let host: u64 = set.iter().map(|&l| share[l]).sum();
                        line.push_str(&format!(" {parts}: {n} layers, {:.2} GiB;", gib(host)));
                        if best.as_ref().is_none_or(|b| host < b.0) {
                            best = Some((host, parts.to_string(), n, set));
                        }
                    }
                }
                match best {
                    Some((host, parts, n, set)) => {
                        if n > 0 {
                            tuning.weights_host_layers = if stream { set.iter().map(|l| l.to_string()).collect::<Vec<_>>().join(",") } else { format!("last:{n}") };
                            tuning.weights_host_parts = parts.clone();
                        }
                        eprintln!(
                            "[plan] device budget {:.2} GiB ({:.2} used), the head and embedding {:.2}, a block's activations {:.2}, the server's lanes and snapshots {:.2}: {:.2} GiB for {nl} layers of {:.2} ->{line} kept {parts} of {n} layers in the host ({}; {:.2} GiB {} a token)",
                            gib(budget), gib(usage), gib(others), gib(acts), gib(server), gib(room), gib(per_layer.iter().sum::<u64>() / nl as u64),
                            if stream { format!("layers {set:?}, streamed into two slots") } else { "the last ones".into() },
                            gib(host),
                            if stream {
                                "copied over the bus"
                            } else if parts == "experts" {
                                "there, the routed experts' rows read over the bus"
                            } else {
                                "read over the bus"
                            }
                        );
                    }
                    None => eprintln!("[plan] no placement fits the device's {:.2} GiB and the host's {:.2} GiB left: the layers as asked", gib(room), gib(host_room)),
                }
            }
        }
        // The host's memory (`weights.embed_host`, `weights.host_layers`, `weights.host_parts`).
        let host_layers = host_layer_set(&tuning.weights_host_layers, c.num_layers)?;
        let host_parts = host_part_set(&tuning.weights_host_parts)?;
        if tuning.weights_embed_host != 0 && lm_head.buf == embed.buf {
            return Err(HerbertError::Config("--tune weights.embed_host=1: the head is tied to the embedding, it would be read over the bus every token".into()));
        }
        for m in &mut qmats {
            let layer_part = m.name.split_once('.').and_then(|(l, part)| Some((l.parse::<usize>().ok()?, part)));
            m.host = (tuning.weights_embed_host != 0 && m.name == "embed") || layer_part.is_some_and(|(l, part)| host_layers[l] && host_parts.contains(&part));
        }
        let host_mats: Vec<(usize, vk::Buffer)> = qmats.iter().filter(|m| m.host).filter_map(|m| Some((m.name.split_once('.')?.0.parse().ok()?, m.key.buf))).collect();
        let host_mats_any = !host_mats.is_empty();
        let mut tuile_shapes: Vec<(usize, usize)> = tuning.gemm_tuiles.iter().filter(|t| t.5 & 3 != 0).map(|t| (t.0 as usize, t.1 as usize)).collect();
        if tuning.moe_tilepack != 0 {
            if host_mats_any { return Err(HerbertError::Backend("moe.tilepack cannot use host weights".into())); }
            for m in qmats.iter().filter(|m| packed_expert(m)) {
                if !tuile_shapes.contains(&(m.k,m.n)) { tuile_shapes.push((m.k,m.n)); }
            }
        }
        let mut expanded=HashMap::new();
        if tuning.weights_expand != 0 && (tuning.gemm==0 || !want_q4 || q8_mode!=0 || c.qwen4.is_some() || !c.moe.is_some_and(|m|m.num_experts==256 && m.top_k==8)
            || !crate::core::half16::F16 || host_mats_any || (tuning.moe_frag%20>=10 && tuning.moe_single==0)) {
            return Err(HerbertError::Backend("weights.expand requires Qwen3.6 Q4 or mixed with resident experts and a single expert layout".into()));
        }
        let (w4, w8, w4t) = build_copies(&mut arena, &gpu, &ck, &qmats, want_q4, q8_mode, if !want_q4 { None } else if qsa_on || mtp_on { q4_cache_file(model_dir, o, &format!("qwen35_q4_0_v1{}{}.hvkq4", if qsa_on { ".qsa" } else { "" }, if mtp_on { ".mtp" } else { "" })) } else { q4_cache_path(model_dir, o) }, &tuile_shapes, tuning.moe_frag, tuning.weights_refine != 0, tuning.moe_single != 0, tuning.weights_expand, &mut expanded)?;
        if !expanded.is_empty() {eprintln!("[q36] {} projections reconstructed from quantized blocks, {} MiB", expanded.len(), expanded.values().map(|b|b.size).sum::<u64>()>>20);}
        let mixed_rows = qmats.iter().filter(|m| m.row8).map(|m| m.key.buf).collect();
        let mixed: std::collections::HashSet<vk::Buffer> = qmats.iter().filter(|m| m.int8).map(|m| m.key.buf).collect();
        drop(qmats);
        drop(ck);

        // RoPE tables of the reserved positions, f32 then rounded to bf16 once.
        let half = c.rotary_ndims / 2;
        // YaRN (Ministral 3): its frequencies, cos and sin multiplied by its `attention_factor`; no position (Granite 4 H):
        // every angle zero, the identity; LFM3's zero-tail partial RoPE: the pairs past `rope_pairs` at frequency zero (cos 1,
        // sin 0: `a·1 − b·0` is `a` exactly). `Config::inv_freq`.
        let rope_scale = c.yarn.map_or(1.0, |y| y.attention_factor as f32);
        let table = |inv_freq: &[f32]| -> (Vec<Bf16>, Vec<Bf16>) {
            let mut cos = Vec::with_capacity(cap * half);
            let mut sin = Vec::with_capacity(cap * half);
            for pos in 0..cap {
                for &f in inv_freq {
                    let angle = pos as f32 * f;
                    cos.push(crate::core::half16::from_f32(angle.cos() * rope_scale));
                    sin.push(crate::core::half16::from_f32(angle.sin() * rope_scale));
                }
            }
            (cos, sin)
        };
        let (cos, sin) = table(&c.inv_freq());
        let cos = up(&mut arena, as_bytes(&cos))?;
        let sin = up(&mut arena, as_bytes(&sin))?;
        // LFM3's sliding layers: their base, every pair rotated.
        let (cos_l, sin_l) = if c.sliding.contains(&true) {
            let inv: Vec<f32> = (0..half).map(|i| 1.0 / c.rope_theta_local.powf((2 * i) as f32 / c.rotary_ndims as f32)).collect();
            let (cl, sl) = table(&inv);
            (up(&mut arena, as_bytes(&cl))?, up(&mut arena, as_bytes(&sl))?)
        } else {
            (arena.alloc(&gpu, 16, Place::Device)?, arena.alloc(&gpu, 16, Place::Device)?)
        };
        let load_seconds = started.elapsed().as_secs_f64();
        let w = Weights { embed, lm_head, final_norm, cos, sin, cos_l, sin_l, layers, q4: w4, q8: w8, q4t: w4t, expanded, mixed, mixed_rows, hc_mixer };
        let has_ab = w.layers.iter().any(|l| matches!(l.mixer, Mixer::Delta { ab: Some(_), .. }));
        // The decode's `a`·`b` matvec writes into `proj` from column `a_at`: a storage buffer offset.
        let ab_align = gpu.props.limits.min_storage_buffer_offset_alignment;
        if has_ab && (delta.a_at() as u64 * ACT_BYTES as u64) % ab_align != 0 {
            return Err(HerbertError::Config(format!("--tune weights.mix bit 4: column {} of the DeltaNet projection is not at a multiple of the device's {ab_align}-byte storage offset alignment", delta.a_at())));
        }

        // ── activations and states, allocated once, for `rows` rows ──
        let mounted = Instant::now();
        let rows = tuning.prefill_block as usize;
        if rows > 1 && rows > cap {
            return Err(HerbertError::Config(format!("--tune prefill.block={rows} exceeds the {cap} reserved positions")));
        }
        let dev = |arena: &mut Arena, bytes: usize| arena.alloc(&gpu, bytes as u64, Place::Device);
        // `auto.decode` tries up to 64 slices: the scratch sized for them.
        // Not with layers in the host: their reads over the bus drown the attention's differences in the step it times (the 27B
        // with 24: 428 ms a step, ±0.5 % across the candidates, 57 s to measure).
        let autotuned = tuning.auto_decode != 0 && tuning.sdpa_split > 0 && !asked("sdpa.split=") && !asked("sdpa.gq=") && !o.profile && !host_mats_any;
        let splits = if autotuned { tuning.sdpa_split.max(64) } else { tuning.sdpa_split.max(1) } as usize;
        let qk_max = prefill_shapes(&c, attn, delta, has_delta, fmt, tuning.weights_mix, tuning.weights_row8).iter().map(|&(k, _, _, _)| k as usize).max().unwrap_or(h);
        let arg_groups = kn::argmax_groups(vocab as u32);
        let a = Acts {
            state: dev(&mut arena, 16)?,
            io: arena.alloc(&gpu, 16, Place::Host)?,
            tokens: dev(&mut arena, rows * 4)?,
            tokens_host: arena.alloc(&gpu, (rows * 4) as u64, Place::Host)?,
            x: dev(&mut arena, rows * h * 2)?,
            xn: dev(&mut arena, rows * h * 2)?,
            qkv: dev(&mut arena, rows * attn.qkv_width() as usize * 2)?,
            // One row for the decode attention; every row of a block only for the
            // row-by-row prefill attention (`sdpa.prefill=0`).
            // `sdpa.gq`: a row of `ceil(capacity / splits)` scores per head and slice.
            scores: dev(&mut arena, (if tuning.sdpa_prefill == 0 { rows } else { 1 } * attn.heads as usize * cap).max(attn.heads as usize * splits * rk::split_chunk(attn.capacity, splits as u32) as usize) * 4)?,
            attn_out: dev(&mut arena, rows * attn.out_width() as usize * 2)?,
            sdpa_partial: dev(&mut arena, attn.heads as usize * splits * (attn.head_dim as usize + 2) * 4)?,
            gu: dev(&mut arena, rows * 2 * inter * 2)?,
            h: dev(&mut arena, rows * inter * 2)?,
            proj: dev(&mut arena, if has_delta { rows * delta.proj_width() as usize * ACT_BYTES } else { 16 })?,
            gates: dev(&mut arena, if has_delta { rows * 2 * delta.v_heads as usize * ACT_BYTES } else { 16 })?,
            dn_out: dev(&mut arena, if has_delta { rows * delta.value() as usize * ACT_BYTES } else { 16 })?,
            dn_y: dev(&mut arena, if has_delta { rows * delta.value() as usize * 2 } else { 16 })?,
            dn_prep: dev(&mut arena, if has_delta { rows.div_ceil(16) * delta.v_heads as usize * pf::CHUNK_PREP as usize * 4 } else { 16 })?,
            tc_mat: dev(&mut arena, if has_delta && tuning.rec_chunk == 4 { rows.div_ceil(dntc::C as usize) * delta.v_heads as usize * dntc::mat_len(delta) as usize * 2 } else { 16 })?,
            tc_vec: dev(&mut arena, if has_delta && tuning.rec_chunk == 4 { rows.div_ceil(dntc::C as usize) * delta.v_heads as usize * 4 } else { 16 })?,
            logits: dev(&mut arena, vocab * 2)?,
            logits_host: arena.alloc(&gpu, (vocab * 2) as u64, Place::Host)?,
            partial: dev(&mut arena, arg_groups as usize * 8)?,
            // `gemm.tuile` by tiles of activations: whole tiles of rows, 128 at most.
            xq: dev(&mut arena, if qprefill { (rows + if tuning.gemm_tuiles.is_empty() { 0 } else { 128 }) * qk_max } else { 16 })?,
            xs: dev(&mut arena, if qprefill { (rows * 8).max(rows.next_multiple_of(16) * qk_max / 32 * 4) } else { 16 })?,
            ab_out: dev(&mut arena, if qprefill && has_ab { rows * ab_rows(delta) as usize * ACT_BYTES } else { 16 })?,
            xr: dev(&mut arena, if c.sandwich_norm { h * 2 } else { 16 })?,
            q4: match &c.qwen4 {
                Some(q) => {
                    // Row 0 the decode's; `rows` rows for a block.
                    let hh = q.hc * h;
                    let ple = !q.ple_layers.is_empty();
                    Some(super::qwen4::Acts4 {
                        hx: dev(&mut arena, rows * hh * 4)?,
                        hn: dev(&mut arena, rows * hh * 2)?,
                        y1: dev(&mut arena, rows * h * 2)?,
                        dn: dev(&mut arena, rows * q.dn_rows() * 2)?,
                        u: dev(&mut arena, rows * q.lowrank * 2)?,
                        up: dev(&mut arena, rows * hh * 2)?,
                        kv: dev(&mut arena, rows * (hh + h) * 2)?,
                        ple_e: arena.alloc(&gpu, (rows * q.ple_dim * 2) as u64, Place::Host)?,
                        gv: dev(&mut arena, if ple && rows > 1 { rows * hh * 4 } else { 16 })?,
                        gvn: dev(&mut arena, if ple && rows > 1 { rows * hh * 4 } else { 16 })?,
                        hx2: dev(&mut arena, if tuning.q4_preparts > 0 { hh * 4 } else { 16 })?,
                        eh: dev(&mut arena, match c.moe {
                            Some(mc) if tuning.q4_edswiglu != 0 => mc.top_k * mc.inter * 2,
                            _ => 16,
                        })?,
                        pk: dev(&mut arena, if tuning.q4_dnsplitk >= 2 && rows > 1 { tuning.q4_dnsplitk as usize * rows * q.dn_rows() * 4 } else { 16 })?,
                        iqk: dev(&mut arena, if qsa_on { rows.max(1) * (q.index_heads + 1) * q.index_dim * 2 } else { 16 })?,
                    })
                }
                None => None,
            },
            moe: match c.moe {
                Some(mc) => {
                    let (e, kk, mi) = (mc.num_experts, mc.top_k, mc.inter);
                    Some(MoeActs {
                        scores: dev(&mut arena, rows * e * 2)?,
                        route: dev(&mut arena, rows * 2 * kk * 4)?,
                        // Diagnostic only. Distinct slices retain exact routing counts until the fence.
                        lists: dev(&mut arena, if rows > 1 {
                            (e + e * rows) * 4 * if (std::env::var_os("Q36_ROUTES").is_some() || (o.profile && std::env::var_os("Q4_ROUTES_IN_PROFILE").is_some())) && e == 256 { c.num_layers } else { 1 }
                        } else { 16 })?,
                        decode_h: if tuning.moe_decode != 0 && tuning.q4_edswiglu != 0 {
                            Some(dev(&mut arena, kk * mi * 2)?)
                        } else { None },
                        egu: dev(&mut arena, rows * kk * 2 * mi * 2)?,
                        ey: dev(&mut arena, rows * kk * h * 2)?,
                        esum: dev(&mut arena, rows * h * 2)?,
                        sout: dev(&mut arena, rows * h * 2)?,
                        seg: if rows > 1 && tuning.moe_seg != 0 && c.moe_lfm.is_none() {
                            let n = rows * kk;
                            Some(SegActs {
                                // Up to one tile per pair plus one prefix per expert. An extra
                                // sentinel keeps binary prefix search in bounds.
                                segs: dev(&mut arena, if tuning.moe_grid == 0 { 2*e*4 } else { (3*e+2*n+1)*4 })?,
                                pos: dev(&mut arena, n * 4)?,
                                xp: dev(&mut arena, n * h * 2)?,
                                hp: dev(&mut arena, n * mi * 2)?,
                                xq: dev(&mut arena, n * h.max(mi))?,
                                xs: dev(&mut arena, (n * 8).max(n.next_multiple_of(16) * (h.max(mi) / 32) * 4))?,
                            })
                        } else {
                            None
                        },
                    })
                }
                None => None,
            },
        };
        let (mut delta_states, mut kv0) = (Vec::new(), Vec::new());
        for l in &w.layers {
            match l.mixer {
                Mixer::Attention { k_cache, v_cache, .. } => {
                    kv0.push((k_cache, v_cache));
                }
                Mixer::Delta { conv_state, rec_state, .. } => delta_states.extend([conv_state, rec_state]),
            }
            // Qwen4: the PLE conv's history, a state like the DeltaNet's (reset, snapshots).
            if let Some(ple) = l.q4.and_then(|q| q.ple) {
                delta_states.push(ple.state);
            }
        }
        // Qwen4's QSA: the raw keys of each attention layer's incomplete group, states like the DeltaNet's (reset, snapshots), after
        // the others (`state_parts` reads those by layer).
        for l in &w.layers {
            if let Mixer::Attention { k_cache, .. } = l.mixer {
                if let Some(ql) = qsa_layers.get(&k_cache.buf) {
                    delta_states.push(ql.tail);
                }
            }
        }
        let states: Vec<Buffer> = std::iter::once(a.state).chain(delta_states.iter().copied()).collect();
        eprintln!(
            "[vulkan] {:.2} GiB on the device, {:.1} MiB on the host, KV for {cap} positions, activations for {rows} rows",
            arena.device_bytes as f64 / (1u64 << 30) as f64,
            arena.host_bytes as f64 / (1u64 << 20) as f64
        );
        if has_delta && tuning.rec_slices > 0 {
            let (cols, slices) = (tuning.rec_cols, tuning.rec_slices);
            let wg = cols * slices;
            if cols == 0 || delta.v_dim % cols != 0 || delta.k_dim % slices != 0 || delta.k_dim / slices > 32 || wg > 1024 || wg % tuning.wave != 0 {
                return Err(HerbertError::Config(format!(
                    "--tune rec.cols={cols} rec.slices={slices}: cols must divide {}, slices divide {} with at most 32 rows each, cols·slices a multiple of the wave {} and at most 1024",
                    delta.v_dim, delta.k_dim, tuning.wave
                )));
            }
        }

        // ── pipelines, with the tuning of the device ──
        let (sg, mw, mr) = (tuning.wave, tuning.matvec_wave, tuning.matvec_rows);
        let ro = tuning.weights_ro;
        let section = Instant::now();
        let mut pipes = Pipes { gpu: &gpu, list: Vec::new(), by_name: HashMap::new(), dump: o.dump_spv.clone(), build: 0.0, words: 0 };
        let (h32, i32_) = (h as u32, inter as u32);
        // The decode reads the Q4_0 copies when there are, else the int8 ones, else the 16-bit weights; one mode for every role.
        let qmode = if !w.q4.is_empty() { 3 + tuning.weights_q4cvt.min(2) } else if !w.q8.is_empty() { tuning.weights_q8 } else { 0 };
        let qrows = if qmode >= 3 { tuning.matvec_rows_q4 } else { mr };
        // `weights.mix`: the head (and the embedding when tied) and the DeltaNet's output in int8 per block (mode 1).
        let mode_of = |b: Buffer| if w.mixed_rows.contains(&b.buf) { 2 } else if w.mixed.contains(&b.buf) { 1 } else { qmode };
        let dn_out = w.layers.iter().find_map(|l| if let Mixer::Delta { out, .. } = l.mixer { Some(out) } else { None });
        let (head_mode, embed_mode, out_mode) = (mode_of(w.lm_head), mode_of(w.embed), dn_out.map_or(qmode, mode_of));
        let expert_mode = |bit: u32| if tuning.weights_ex8 & bit != 0 { 1 } else { qmode };
        let dense_mode = |bit: u32| if tuning.weights_row8 & bit != 0 { 2 } else if tuning.weights_mix & bit != 0 { 1 } else { qmode };
        let mvm = |k: u32, n: u32, out: Out, pre: kn::Pre, mode: u32| match (mode, pre) {
            (0, kn::Pre::Plain) => kn::matvec_ro(k, n, out, mw, mr, ro),
            (0, pre) => kn::matvec_pre_ro(k, n, out, mw, mr, pre, ro),
            (mode, pre) => kn::matvec_pre_q(k, n, out, mw, qrows, pre, ro, mode),
        };
        let mv = |k: u32, n: u32, out: Out| mvm(k, n, out, kn::Pre::Plain, qmode);
        let mvp = |k: u32, n: u32, out: Out, pre: kn::Pre| mvm(k, n, out, pre, qmode);
        // Qwen3.5 stores its norms zero-centred, `(1 + w)`; the others `w`.
        let plus_one = c.norm_type == crate::core::config::NormType::GemmaRMSNorm;
        // LFM3's sandwich norms over `norm.parts` groups of whole `uvec4`s, or one.
        if !h32.is_multiple_of(8 * tuning.norm_parts) {
            tuning.norm_parts = 1;
        }
        let kd = DecodeKernels {
            embed: pipes.get(if drop16 { kn::embed_q(h32, sg, embed_mode) } else { kn::embed(h32, sg) })?,
            norm: pipes.get(kn::rmsnorm(h32, c.rms_norm_eps, plus_one, sg))?,
            gate_up: pipes.get(mvm(h32, 2 * i32_, Out::Bf16, kn::Pre::Plain, dense_mode(64)))?,
            swiglu: pipes.get(kn::swiglu(i32_, sg))?,
            down: pipes.get(mvm(i32_, h32, Out::Residual, kn::Pre::Plain, dense_mode(64)))?,
            qkv: pipes.get(mvm(h32, attn.qkv_width(), Out::Bf16, kn::Pre::Plain, dense_mode(16)))?,
            rope: pipes.get(kn::qk_rope_append_format(attn, sg, kv_layout))?,
            rope_nope: if c.no_rope.contains(&true) { Some(pipes.get(kn::qk_rope_append(AttnShape { rotary: 0, ..attn }, sg))?) } else { None },
            sdpa: {
                if tuning.sdpa_split > 0 && tuning.sdpa_gq > 0 {
                    let group = attn.heads / attn.kv_heads;
                    if !group.is_multiple_of(tuning.sdpa_gq) || !rk::sdpa_split_fits(attn.head_dim, sg) {
                        return Err(HerbertError::Config(format!("--tune sdpa.gq={}: must divide the {group} query heads of a KV head (head width {} on subgroup {sg})", tuning.sdpa_gq, attn.head_dim)));
                    }
                }
                let (p, cmb) = if compact {
                    (rk::sdpa_split_sel_format(attn.heads, attn.kv_heads, attn.head_dim, attn.capacity, attn.window, tuning.sdpa_split, tuning.sdpa_gq, attn.q_stride(), attn.scale, None, None, sg, kv_layout),
                     Some(kn::sdpa_combine(attn, sg, tuning.sdpa_split)))
                } else { decode_sdpa(attn, sg, tuning.sdpa_split, tuning.sdpa_gq) };
                (pipes.get(p)?, match cmb { Some(e) => Some(pipes.get(e)?), None => None })
            },
            o: pipes.get(mvm(attn.out_width(), h32, Out::Residual, kn::Pre::Plain, dense_mode(32)))?,
            // LFM2's short conv: the projection, the conv (`sconv_step`, in the four middle places), `out_proj`.
            delta: if has_delta && c.short_conv {
                let sc = pipes.get(kn::sconv_step(delta.value(), delta.conv, sg))?;
                Some([pipes.get(mvm(h32, delta.proj_width(), ACT_OUT, kn::Pre::Plain, dense_mode(8)))?, sc, sc, sc, sc, pipes.get(mvm(delta.value(), h32, Out::Residual, kn::Pre::Plain, out_mode))?])
            } else if has_delta {
                Some([
                    pipes.get(mvm(h32, delta.proj_width(), ACT_OUT, kn::Pre::Plain, dense_mode(8)))?,
                    pipes.get(if c.mamba { kn::mb_conv(delta, sg) } else { kn::dn_conv(delta, sg) })?,
                    pipes.get(if c.mamba { kn::mb_gates(delta, sg) } else { kn::dn_l2_gates(delta, sg) })?,
                    if c.mamba {
                        pipes.get(kn::mb_recurrence(delta, sg))?
                    } else if tuning.rec_slices == 0 {
                        pipes.get(kn::dn_recurrence(delta, sg))?
                    } else {
                        pipes.get(kn::dn_recurrence_sliced(delta, sg, tuning.rec_cols, tuning.rec_slices))?
                    },
                    pipes.get(if c.mamba { kn::mb_gated_norm(delta, sg) } else { kn::dn_gated_norm(delta, sg) })?,
                    pipes.get(mvm(delta.value(), h32, Out::Residual, kn::Pre::Plain, out_mode))?,
                ])
            } else {
                None
            },
            head: pipes.get(mvm(h32, vocab as u32, Out::Bf16, kn::Pre::Plain, head_mode))?,
            arg1: pipes.get(kn::argmax_partial(vocab as u32, sg))?,
            arg2: pipes.get(kn::argmax_final(arg_groups, sg))?,
            fused_norm: if tuning.fuse_norm != 0 {
                let pre = kn::Pre::Norm { eps: c.rms_norm_eps, plus_one };
                Some(FusedNorm {
                    qkv: pipes.get(mvm(h32, attn.qkv_width(), Out::Bf16, pre, dense_mode(16)))?,
                    proj: if has_delta { Some(pipes.get(mvm(h32, delta.proj_width(), ACT_OUT, pre, dense_mode(8)))?) } else { None },
                    ab: if has_ab { Some(pipes.get(mvm(h32, 2 * delta.v_heads, ACT_OUT, pre, 1))?) } else { None },
                    gate_up: pipes.get(mvm(h32, 2 * i32_, Out::Bf16, pre, dense_mode(64)))?,
                    head: pipes.get(mvm(h32, vocab as u32, Out::Bf16, pre, head_mode))?,
                })
            } else {
                None
            },
            fused_dn: if has_delta && tuning.fuse_dn != 0 {
                Some((
                    pipes.get(kn::dn_conv_l2_gates(delta, sg))?,
                    pipes.get(mvm(delta.value(), h32, Out::Residual, kn::Pre::GatedNorm { eps: c.rms_norm_eps, v_dim: delta.v_dim, z_at: delta.z_at(), sig: false }, out_mode))?,
                ))
            } else {
                None
            },
            down_swiglu: if tuning.fuse_swiglu != 0 { Some(pipes.get(mvp(i32_, h32, Out::Residual, kn::Pre::SwiGlu))?) } else { None },
            ab: if has_ab { Some(pipes.get(mvm(h32, 2 * delta.v_heads, ACT_OUT, kn::Pre::Plain, 1))?) } else { None },
            lfm3: if c.sandwich_norm || c.sliding.contains(&true) {
                let (p, cmb) = decode_sdpa(attn.windowed(c.sliding_window as u32), sg, tuning.sdpa_split, tuning.sdpa_gq);
                Some(Lfm3Decode {
                    sdpa_sw: (pipes.get(p)?, match cmb { Some(e) => Some(pipes.get(e)?), None => None }),
                    o_b: pipes.get(mv(attn.out_width(), h32, Out::Bf16))?,
                    out_b: if has_delta { Some(pipes.get(mvm(delta.value(), h32, Out::Bf16, kn::Pre::Plain, out_mode))?) } else { None },
                    down_b: pipes.get(mv(i32_, h32, Out::Bf16))?,
                    down_swiglu_b: if tuning.fuse_swiglu != 0 { Some(pipes.get(mvp(i32_, h32, Out::Bf16, kn::Pre::SwiGlu))?) } else { None },
                    norm_add: pipes.get(pf::rmsnorm_add_rows_p(h32, c.rms_norm_eps, plus_one, sg, tuning.norm_parts, tuning.norm_v4 != 0))?,
                    fused_add: if tuning.norm_fuse != 0 && tuning.fuse_norm != 0 && c.sandwich_norm && c.moe.is_none() {
                        let pre = kn::Pre::NormAdd { eps: c.rms_norm_eps, plus_one };
                        Some(FusedAdd {
                            qkv: pipes.get(mvp(h32, attn.qkv_width(), Out::Bf16, pre))?,
                            proj: if has_delta { Some(pipes.get(mvp(h32, delta.proj_width(), ACT_OUT, pre))?) } else { None },
                            gate_up: pipes.get(mvp(h32, 2 * i32_, Out::Bf16, pre))?,
                            head: pipes.get(mvm(h32, vocab as u32, Out::Bf16, pre, head_mode))?,
                        })
                    } else {
                        None
                    },
                })
            } else {
                None
            },
            q4: match &c.qwen4 {
                Some(q) => {
                    use super::qwen4_kernels as q4k;
                    let (hc, lr) = (q.hc as u32, q.lowrank as u32);
                    let (hh, eps) = (hc * h32, c.rms_norm_eps);
                    Some(super::qwen4::Kernels4 {
                        pre_init: pipes.get(q4k::hc_pre_impl(hc, h32, lr, eps, q4k::HcIn::Init, true, sg, None, tuning.q4_hcreg != 0))?,
                        pre_inj: pipes.get(q4k::hc_pre_impl(hc, h32, lr, eps, q4k::HcIn::Inject, true, sg, None, tuning.q4_hcreg != 0))?,
                        pre_inj_only: pipes.get(q4k::hc_pre(hc, h32, lr, eps, q4k::HcIn::Inject, false, sg))?,
                        pre_keep: pipes.get(q4k::hc_pre_impl(hc, h32, lr, eps, q4k::HcIn::Keep, true, sg, None, tuning.q4_hcreg != 0))?,
                        act: pipes.get(q4k::hc_act(hc, lr, sg))?,
                        mix: pipes.get(q4k::hc_mix(hc, h32, sg))?,
                        mv_dn: pipes.get(mvm(hh, lr + hc, Out::Bf16, kn::Pre::Plain, dense_mode(128)))?,
                        mv_dn_last: pipes.get(mvm(hh, lr, Out::Bf16, kn::Pre::Plain, dense_mode(128)))?,
                        mv_up: pipes.get(mvm(lr, hh, Out::Bf16, kn::Pre::Plain, dense_mode(128)))?,
                        mv_kv: pipes.get(mvm(q.ple_dim as u32, hh + h32, Out::Bf16, kn::Pre::Plain, dense_mode(512)))?,
                        ple: pipes.get(q4k::ple_streams(hc, h32, q.ple_conv as u32, q.ngram as u32, eps, sg))?,
                        dn_o: (0, 0),
                        dn_last_o: (0, 0),
                        up_o: (0, 0),
                        up_fuse: 0,
                        xs: None,
                        dn_cl: usize::MAX,
                        dn_outn: (usize::MAX, 0),
                        glu_s: (usize::MAX, 0),
                        glu_e: (usize::MAX, 0),
                        pair_a: usize::MAX,
                        pair_b: usize::MAX,
                        pf_up: [usize::MAX; 2],
                        pf_dn: [usize::MAX; 2],
                        pf_qkv: usize::MAX,
                        pf_proj: usize::MAX,
                        pf_groups: 0,
                        pre_split: if tuning.q4_preparts > 0 { (pipes.get(q4k::hc_pre_split(hc, h32, lr, eps, tuning.q4_preparts, sg))?, tuning.q4_preparts) } else { (usize::MAX, 0) },
                    })
                    .map(|mut k4| -> Result<_> {
                        // The decode's forms of the mixers' matvecs (`q4.*`), Q4_0 only; the default the pipelines above.
                        let t = &tuning;
                        let or = |v: u32| if v == 0 { qrows } else { v };
                        let dn_opt = kn::MvOpt {
                            cl: t.q4_dncl,
                            ksplit: t.q4_dnsplit,
                            mix: None,
                            unroll: t.q4_dnunroll,
                            exact: t.q4_dnexact != 0 && t.q4_dnsplit > 1,
                            act: if t.q4_dnact != 0 && qmode >= 3 && t.q4_upfuse & 1 == 0 { Some((hc, lr)) } else { None },
                            glu: None,
                            xsh: false,
                            ..Default::default()
                        };
                        let dn_rows = or(t.q4_dnrows);
                        let fuse = if qmode >= 3 { t.q4_upfuse & 3 } else { 0 };
                        let up_opt = kn::MvOpt { cl: t.q4_upcl, ksplit: 0, mix: if fuse & 2 != 0 { Some((hc, h32)) } else { None }, unroll: 0, exact: false, act: None, glu: None, xsh: fuse & 1 != 0 && t.q4_actsh != 0, ..Default::default() };
                        let up_rows = if fuse & 2 != 0 { hc } else { or(t.q4_uprows) };
                        let up_pre = if fuse & 1 != 0 { kn::Pre::HcAct { hc } } else { kn::Pre::Plain };
                        let mut q4o = |kd: u32, n: u32, rows: u32, pre: kn::Pre, opt: kn::MvOpt, dflt: usize| -> Result<(usize, u32)> {
                            if qmode < 3 || (rows == qrows && pre == kn::Pre::Plain && opt == kn::MvOpt::default()) {
                                Ok((dflt, kn::matvec_groups(n, mw, qrows)))
                            } else {
                                Ok((pipes.get(kn::matvec_pre_q_opt(kd, n, Out::Bf16, mw, rows, pre, ro, qmode, opt))?, kn::matvec_groups_opt(n, mw, rows, opt)))
                            }
                        };
                        k4.dn_o = q4o(hh, lr + hc, dn_rows, kn::Pre::Plain, dn_opt, k4.mv_dn)?;
                        k4.dn_last_o = q4o(hh, lr, dn_rows, kn::Pre::Plain, dn_opt, k4.mv_dn_last)?;
                        k4.up_o = q4o(lr, hh, up_rows, up_pre, up_opt, k4.mv_up)?;
                        k4.up_fuse = fuse | if dn_opt.act.is_some() { 4 } else { 0 };
                        // `q4.osplit`, `q4.psplit`, `q4.sgsplit`: K over subgroups, the same sums (`MvOpt::exact`).
                        let xo = |s: u32| kn::MvOpt { ksplit: s, exact: s > 1, ..kn::MvOpt::default() };
                        if qmode >= 3 && (t.q4_osplit > 1 || t.q4_psplit > 1 || t.q4_sgsplit > 1) {
                            let mut one = |kd: u32, n: u32, out: Out, s: u32| -> Result<(usize, u32)> {
                                let o = xo(s);
                                // `q4.orows` the output projections (K = the attention's or the DeltaNet's width), `q4.prows` those from `h`.
                                let rw = if kd == h32 { or(t.q4_prows) } else if n == h32 && kd != 2 * i32_ { or(t.q4_orows) } else { qrows };
                                Ok((pipes.get(kn::matvec_pre_q_opt(kd, n, out, mw, rw, kn::Pre::Plain, ro, qmode, o))?, kn::matvec_groups_opt(n, mw, rw, o)))
                            };
                            let has_attn = c.layer_types.contains(&crate::core::config::LayerType::FullAttention);
                            let dummy = (usize::MAX, 0);
                            k4.xs = Some([
                                if has_attn { one(attn.out_width(), h32, Out::Residual, t.q4_osplit)? } else { dummy },
                                if has_delta { one(delta.value(), h32, Out::Residual, t.q4_osplit)? } else { dummy },
                                if has_delta { one(h32, delta.proj_width(), ACT_OUT, t.q4_psplit)? } else { dummy },
                                if has_attn { one(h32, attn.qkv_width(), Out::Bf16, t.q4_psplit)? } else { dummy },
                                one(h32, 2 * i32_, Out::Bf16, t.q4_sgsplit)?,
                            ]);
                        }
                        // `q4.glu`: the SwiGLU in gate·up's epilogue.
                        if qmode >= 3 && t.q4_glu & 1 != 0 && t.q4_sdfuse == 0 {
                            let o = kn::MvOpt { glu: Some(i32_), ..kn::MvOpt::default() };
                            k4.glu_s = (pipes.get(kn::matvec_pre_q_opt(h32, 2 * i32_, Out::Bf16, mw, 2, kn::Pre::Plain, ro, qmode, o))?, kn::matvec_groups_opt(2 * i32_, mw, 2, o));
                        }
                        if let (Some(mc), true) = (c.moe, qmode >= 3 && t.q4_glu & 2 != 0 && t.q4_edswiglu != 0) {
                            let (kk, mi) = (mc.top_k as u32, mc.inter as u32);
                            let ex = kn::Experts { top_k: kk, sxs: 0, sxr: h32, grouped: None };
                            let o = kn::MvOpt { cl: t.q4_eucl, unroll: t.q4_euunroll, glu: Some(mi), ..kn::MvOpt::default() };
                            k4.glu_e = (pipes.get(kn::matvec_experts_q_opt(h32, 2 * mi, Out::Bf16, mw, 2, kn::Pre::Plain, ro, qmode, ex, o))?, kn::matvec_groups_opt(2 * mi, mw, 2, o));
                        }
                        // `q4.pair`: two matvecs a dispatch, each as its own kernel.
                        if let (Some(mc), true) = (c.moe, qmode >= 3 && t.q4_overlap != 0) {
                            let (e, kk, mi) = (mc.num_experts as u32, mc.top_k as u32, mc.inter as u32);
                            if t.q4_pair & 1 != 0 && k4.glu_s.0 != usize::MAX {
                                let a = kn::MvHalf::Ro { kdim: h32, n: e, out: Out::Bf16, rows: mr, ro, groups: kn::matvec_groups(e, mw, mr) };
                                let o = kn::MvOpt { glu: Some(i32_), ..kn::MvOpt::default() };
                                let b = kn::MvHalf::Q { kdim: h32, n: 2 * i32_, out: Out::Bf16, rows: 2, pre: kn::Pre::Plain, ro, q8: qmode, ex: None, opt: o, groups: k4.glu_s.1 };
                                k4.pair_a = pipes.get(kn::matvec_pair(a, b, mw))?;
                            }
                            if t.q4_pair & 2 != 0 && k4.glu_e.0 != usize::MAX {
                                let ex = kn::Experts { top_k: kk, sxs: 0, sxr: h32, grouped: None };
                                let o = kn::MvOpt { cl: t.q4_eucl, unroll: t.q4_euunroll, glu: Some(mi), ..kn::MvOpt::default() };
                                let a = kn::MvHalf::Q { kdim: h32, n: 2 * mi, out: Out::Bf16, rows: 2, pre: kn::Pre::Plain, ro, q8: qmode, ex: Some(ex), opt: o, groups: kk * k4.glu_e.1 };
                                let sd = kn::MvOpt { cl: t.q4_sdcl, ..kn::MvOpt::default() };
                                let b = kn::MvHalf::Q { kdim: i32_, n: h32, out: Out::Bf16, rows: qrows, pre: kn::Pre::Plain, ro, q8: qmode, ex: None, opt: sd, groups: kn::matvec_groups_opt(h32, mw, qrows, sd) };
                                k4.pair_b = pipes.get(kn::matvec_pair(a, b, mw))?;
                            }
                        }
                        // `q4.pf`: prefetches beside matvecs (the matvecs' kernels unchanged).
                        if qmode >= 3 && t.q4_pf != 0 {
                            let pg = if t.q4_pfg == 0 { 64 } else { t.q4_pfg };
                            let pu = if t.q4_pfu == 0 { 4 } else { t.q4_pfu };
                            k4.pf_groups = pg;
                            let nv = |n: u32, kd: u32| (n as u64 * kd as u64 * 9 / 256) as u32;
                            let has_attn = c.layer_types.contains(&crate::core::config::LayerType::FullAttention);
                            let targets = [
                                if has_attn { Some(nv(attn.qkv_width(), h32)) } else { None },
                                if has_delta { Some(nv(delta.proj_width(), h32)) } else { None },
                            ];
                            let dn_h = kn::MvHalf::Q { kdim: hh, n: lr + hc, out: Out::Bf16, rows: dn_rows, pre: kn::Pre::Plain, ro, q8: qmode, ex: None, opt: dn_opt, groups: k4.dn_o.1 };
                            let up_h = kn::MvHalf::Q { kdim: lr, n: hh, out: Out::Bf16, rows: up_rows, pre: up_pre, ro, q8: qmode, ex: None, opt: up_opt, groups: k4.up_o.1 };
                            for (i, tg) in targets.iter().enumerate() {
                                if let Some(n) = *tg {
                                    let pf = kn::MvHalf::Pf { nvec: n, groups: pg, unroll: pu };
                                    if t.q4_pf & 1 != 0 {
                                        k4.pf_up[i] = pipes.get(kn::matvec_pair(up_h, pf, mw))?;
                                    }
                                    if t.q4_pf & 2 != 0 {
                                        k4.pf_dn[i] = pipes.get(kn::matvec_pair(dn_h, pf, mw))?;
                                    }
                                }
                            }
                            if t.q4_pf & 4 != 0 {
                                let ph = |kd: u32, n: u32, out: Out| kn::MvHalf::Q { kdim: kd, n, out, rows: qrows, pre: kn::Pre::Plain, ro, q8: qmode, ex: None, opt: kn::MvOpt::default(), groups: kn::matvec_groups(n, mw, qrows) };
                                let pf_o = kn::MvHalf::Pf { nvec: nv(h32, attn.out_width()), groups: pg, unroll: pu };
                                if has_attn && t.q4_psplit <= 1 {
                                    k4.pf_qkv = pipes.get(kn::matvec_pair(ph(h32, attn.qkv_width(), Out::Bf16), pf_o, mw))?;
                                }
                                if has_delta && t.q4_psplit <= 1 && out_mode == qmode {
                                    let pf_out = kn::MvHalf::Pf { nvec: nv(h32, delta.value()), groups: pg, unroll: pu };
                                    k4.pf_proj = pipes.get(kn::matvec_pair(ph(h32, delta.proj_width(), ACT_OUT), pf_out, mw))?;
                                }
                            }
                        }
                        // `q4.dnfuse`: the DeltaNet's small kernels folded (the same bits).
                        if has_delta && !c.mamba && !c.short_conv {
                            if t.q4_dnfuse & 1 != 0 {
                                k4.dn_cl = pipes.get(kn::dn_conv_l2_gates(delta, sg))?;
                            }
                            if t.q4_dnfuse & 2 != 0 && qmode >= 3 {
                                let o = if t.q4_osplit > 1 { xo(t.q4_osplit) } else { kn::MvOpt::default() };
                                let pre = kn::Pre::GatedNorm { eps: c.rms_norm_eps, v_dim: delta.v_dim, z_at: delta.z_at(), sig: delta.gate_sigmoid };
                                k4.dn_outn = (pipes.get(kn::matvec_pre_q_opt(delta.value(), h32, Out::Residual, mw, qrows, pre, ro, qmode, o))?, kn::matvec_groups_opt(h32, mw, qrows, o));
                            }
                        }
                        Ok(k4)
                    })
                    .transpose()?
                }
                None => None,
            },
            moe: match c.moe {
                Some(mc) => {
                    let (e, kk, mi) = (mc.num_experts as u32, mc.top_k as u32, mc.inter as u32);
                    let ex = |sxs: u32, sxr: u32| kn::Experts { top_k: kk, sxs, sxr, grouped: None };
                    Some(MoeKernels {
                        shared_down: pipes.get(mvm(i32_, h32, Out::Bf16, kn::Pre::Plain, dense_mode(64)))?,
                        router: pipes.get(kn::matvec_ro(h32, e, Out::Bf16, mw, mr, ro))?,
                        route: pipes.get(match c.moe_lfm {
                            Some(lm) => super::moe_kernels::route_lfm(e, kk, mc.norm_topk_prob, lm.scale, sg),
                            None if tuning.route_rank == 2 && e.is_multiple_of(sg) => super::moe_kernels::route_qwen_sg(e, kk, mc.norm_topk_prob, sg),
                            None if tuning.route_rank != 0 => super::moe_kernels::route_qwen_rank(e, kk, mc.norm_topk_prob, sg),
                            None => super::moe_kernels::route_qwen(e, kk, mc.norm_topk_prob, sg),
                        })?,
                        gather: None,
                        gate_up: pipes.get(kn::matvec_experts_q(h32, 2 * mi, Out::Bf16, mw, qrows, kn::Pre::Plain, ro, expert_mode(1), ex(0, h32)))?,
                        down: pipes.get(kn::matvec_experts_q(mi, h32, Out::Bf16, mw, qrows, kn::Pre::SwiGlu, ro, expert_mode(2), ex(2 * mi, kk * 2 * mi)))?,
                        combine: pipes.get(super::moe_kernels::combine(h32, kk, sg))?,
                        out: pipes.get(if c.moe_lfm.is_some() { super::moe_kernels::lfm_out(h32, sg) } else { super::moe_kernels::qwen_out(h32, sg) })?,
                        opt: {
                            let t = &tuning;
                            let o = |cl: u32, unroll: u32| kn::MvOpt { cl, unroll, ..kn::MvOpt::default() };
                            let (eu, ed, sd) = (o(t.q4_eucl, t.q4_euunroll), o(t.q4_edcl, t.q4_edunroll), o(t.q4_sdcl, 0));
                            let eu = if t.q4_eusplit > 1 { kn::MvOpt { ksplit: t.q4_eusplit, exact: true, ..eu } } else { eu };
                            let sd_pre = if t.q4_sdfuse != 0 { kn::Pre::SwiGlu } else { kn::Pre::Plain };
                            let edr = if t.q4_edrows > 0 { t.q4_edrows } else { qrows };
                            if t.moe_single != 0 {
                                let pairs = t.moe_frag < 20;
                                Some([
                                    (pipes.get(super::q36_wmma::decode_layout(h32, 2 * mi, t.moe_wave, false, pairs, t.moe_single, t.weights_ex8 & 1 != 0))?, 2*mi/16),
                                    (pipes.get(super::q36_wmma::decode_layout(mi, h32, t.moe_wave, true, pairs, t.moe_single, t.weights_ex8 & 2 != 0))?, h32/16),
                                    (pipes.get(kn::matvec_pre_q_opt(i32_, h32, Out::Bf16, mw, qrows, sd_pre, ro, dense_mode(64), sd))?, kn::matvec_groups_opt(h32, mw, qrows, sd)),
                                ])
                            } else if (c.qwen4.is_some() || tuning.moe_decode != 0) && (qmode >= 3 || four_int8) && ((eu, ed, sd) != (kn::MvOpt::default(), kn::MvOpt::default(), kn::MvOpt::default()) || t.q4_sdfuse != 0 || t.q4_edswiglu != 0) {
                                Some([
                                    (pipes.get(kn::matvec_experts_q_opt(h32, 2 * mi, Out::Bf16, mw, qrows, kn::Pre::Plain, ro, expert_mode(1), ex(0, h32), eu))?, kn::matvec_groups_opt(2 * mi, mw, qrows, eu)),
                                    (
                                        pipes.get(if t.q4_edswiglu != 0 {
                                            kn::matvec_experts_q_opt(mi, h32, Out::Bf16, mw, edr, kn::Pre::Plain, ro, expert_mode(2), ex(mi, kk * mi), ed)
                                        } else {
                                            kn::matvec_experts_q_opt(mi, h32, Out::Bf16, mw, qrows, kn::Pre::SwiGlu, ro, expert_mode(2), ex(2 * mi, kk * 2 * mi), ed)
                                        })?,
                                        kn::matvec_groups_opt(h32, mw, if t.q4_edswiglu != 0 { edr } else { qrows }, ed),
                                    ),
                                    (pipes.get(kn::matvec_pre_q_opt(i32_, h32, Out::Bf16, mw, qrows, sd_pre, ro, dense_mode(64), sd))?, kn::matvec_groups_opt(h32, mw, qrows, sd)),
                                ])
                            } else {
                                None
                            }
                        },
                        sd_fuse: (c.qwen4.is_some() || tuning.moe_decode != 0) && (qmode >= 3 || four_int8) && tuning.q4_sdfuse != 0,
                        ed_swiglu: if (c.qwen4.is_some() || tuning.moe_decode != 0) && (qmode >= 3 || four_int8) && tuning.q4_edswiglu != 0 { Some(pipes.get(super::moe_kernels::swiglu_slots(mi, kk, sg))?) } else { None },
                        seg: None,
                        out_fused: if (c.qwen4.is_some() || tuning.moe_decode != 0) && c.moe_lfm.is_none() && tuning.q4_outfuse > 0 {
                            Some((pipes.get(super::moe_kernels::qwen_out_combine(h32, kk, tuning.q4_outfuse, sg))?, tuning.q4_outfuse))
                        } else {
                            None
                        },
                    })
                }
                None => None,
            },
        };
        let gemm = |pipes: &mut Pipes, kdim: u32, n: u32, out: Out| -> Result<usize> {
            if tuning.gemm >= 1 {
                pipes.get(pf::gemm_coop(kdim, n, out, tuning.gemm_wave, tuning.coop_for(kdim, n), rows as u32, crate::spv::COOP_HALF, tuning.gemm_mfirst != 0))
            } else {
                if tuning.simt == 3 {
                    pipes.get(pf::gemm_simt3(kdim, n, out, sg, tuning.simt_k, tuning.simt_r != 0, tuning.gemm_mfirst != 0, packs))
                } else {
                    if tuning.gemm_h16 > 0 {
                        pipes.get(pf::gemm_simt_h16(kdim, n, out, sg, tuning.gemm_h16, tuning.gemm_mfirst != 0))
                    } else {
                        pipes.get(pf::gemm_simt(kdim, n, out, sg, tuning.simt == 2, tuning.gemm_mfirst != 0))
                    }
                }
            }
        };
        let kp = if rows > 1 {
            // The prefill kernels at the prefill's subgroup size (`prefill.sg`): 32 on AMD, whose decode runs at 64.
            let psg = tuning.prefill_wave(&gpu);
            // The block recurrence needs the sliced layout; its default when the
            // decode keeps the first kernel.
            let (cols, slices) = if tuning.rec_chunk >= 1 && tuning.rec_pslices > 0 {
                (tuning.rec_pcols, tuning.rec_pslices)
            } else if tuning.rec_slices == 0 {
                (32, (256 / 32).max(psg / 32))
            } else {
                (tuning.rec_cols, tuning.rec_slices)
            };
            Some(PrefillKernels {
                embed: pipes.get(if drop16 { pf::embed_rows_q(h32, psg, embed_mode) } else { pf::embed_rows(h32, psg) })?,
                norm: pipes.get(pf::rmsnorm_rows(h32, c.rms_norm_eps, plus_one, psg))?,
                gate_up: gemm(&mut pipes, h32, 2 * i32_, Out::Bf16)?,
                swiglu: pipes.get(pf::swiglu_rows(i32_, psg))?,
                down: gemm(&mut pipes, i32_, h32, Out::Residual)?,
                qkv: gemm(&mut pipes, h32, attn.qkv_width(), Out::Bf16)?,
                rope: pipes.get(pf::qk_rope_append_rows_seg_format(attn, psg, false, kv_layout))?,
                rope_nope: if c.no_rope.contains(&true) { Some(pipes.get(pf::qk_rope_append_rows(AttnShape { rotary: 0, ..attn }, psg))?) } else { None },
                sdpa: if tuning.sdpa_prefill == 2 {
                    pipes.get(super::fatc::sdpa_tc_seg_format(attn, super::fatc::wave(&gpu), tuning.sdpa_bk, tuning.sdpa_qt, tuning.sdpa_qreg != 0, crate::spv::COOP_HALF, false, kv_layout))?
                } else if tuning.sdpa_prefill == 1 {
                    pipes.get(pf::sdpa_flash(attn, psg, tuning.sdpa_bq, tuning.sdpa_bk))?
                } else {
                    pipes.get(pf::sdpa_rows(attn, psg))?
                },
                o: gemm(&mut pipes, attn.out_width(), h32, Out::Residual)?,
                delta: if has_delta && c.short_conv {
                    let sc = pipes.get(pf::sconv_rows(delta.value(), delta.conv, delta.proj_width(), psg))?;
                    Some([gemm(&mut pipes, h32, delta.proj_width(), ACT_OUT)?, sc, sc, sc, sc, gemm(&mut pipes, delta.value(), h32, Out::Residual)?])
                } else if has_delta {
                    Some([
                        gemm(&mut pipes, h32, delta.proj_width(), ACT_OUT)?,
                        if c.mamba {
                            pipes.get(pf::mb_conv_rows(delta, psg))?
                        } else if tuning.conv_cols > 0 {
                            pipes.get(pf::dn_conv_seg(delta, psg, tuning.conv_cols))?
                        } else {
                            pipes.get(pf::dn_conv_rows(delta, psg))?
                        },
                        pipes.get(if c.mamba { pf::mb_gates_rows(delta, psg) } else { pf::dn_l2_gates_rows(delta, psg) })?,
                        if c.mamba {
                            pipes.get(pf::mb_recurrence_rows(delta, psg))?
                        } else if tuning.rec_chunk == 4 {
                            pipes.get(dntc::dn_tc_state(delta, psg, crate::spv::COOP_HALF))?
                        } else if tuning.rec_chunk == 1 {
                            pipes.get(pf::dn_recurrence_chunk(delta, psg, cols, slices))?
                        } else if tuning.rec_chunk == 2 {
                            pipes.get(pf::dn_chunk_apply(delta, psg, cols, slices))?
                        } else if tuning.rec_chunk == 3 && tuning.rec_stage > 0 {
                            pipes.get(pf::dn_recurrence_st(delta, psg, cols, slices, tuning.rec_stage))?
                        } else if tuning.rec_chunk == 3 {
                            pipes.get(pf::dn_recurrence_cl(delta, psg, cols, slices, tuning.rec_vec != 0, tuning.rec_pair != 0))?
                        } else {
                            pipes.get(pf::dn_recurrence_rows(delta, psg, cols, slices))?
                        },
                        pipes.get(if c.mamba { pf::mb_gated_norm_rows(delta, psg) } else { pf::dn_gated_norm_rows(delta, psg) })?,
                        gemm(&mut pipes, delta.value(), h32, Out::Residual)?,
                    ])
                } else {
                    None
                },
                chunk_prep: if has_delta && tuning.rec_chunk == 2 { Some(pipes.get(pf::dn_chunk_prep(delta, psg))?) } else { None },
                tc_prep: if has_delta && tuning.rec_chunk == 4 { Some(pipes.get(dntc::dn_tc_prep(delta, psg, crate::spv::COOP_HALF))?) } else { None },
                cq: {
                    let mut v = Vec::new();
                    if qprefill && tuning.gemm_coopq4 != 0 {
                        let csg = if gpu.coopmat_half_tiles.contains(&(16, 16, 16)) { 32 } else { 16 };
                        let (mt, nt, kt) = if csg == 32 { (16, 16, 16) } else { (8, 16, 16) };
                        let tile = |key: u32| {
                            let d = |p: u32| (key / 10u32.pow(p)) % 10;
                            pf::CoopTile { mt, nt, kt, sgm: d(4), sgn: d(3), tm: d(2), tn: d(1), stage: d(0), workgroup: false, tensor: false, direct: false }
                        };
                        for (kd, nn, out, f) in prefill_shapes(&c, attn, delta, has_delta, fmt, tuning.weights_mix, tuning.weights_row8) {
                            if f < 3 || v.iter().any(|(s, _)| *s == (kd, nn, out)) {
                                continue;
                            }
                            // The configured tile, else one of half its columns.
                            let pick = [tuning.gemm_coopq4_tile, 22222].into_iter().map(tile).find(|t| nn.is_multiple_of(t.block_n()) && kd.is_multiple_of(t.stage * t.kt));
                            if let Some(t) = pick {
                                v.push(((kd, nn, out), (pipes.get(pf::gemm_coop_q4(kd, nn, out, csg, t, 0, tuning.gemm_coopq4_mf != 0, tuning.moe_seg_unpack, 1))?, t.block_m(), t.block_n())));
                            }
                        }
                        // Qwen4's MTP over a prompt's rows: `fc_hidden` (f32 streams) and `fc_embedding`.
                        if mtp_w.is_some() {
                            let hd = h as u32;
                            for out in [Out::F32, Out::Bf16] {
                                if v.iter().any(|(s, _)| *s == (hd, hd, out)) {
                                    continue;
                                }
                                if let Some(t) = [tuning.gemm_coopq4_tile, 22222].into_iter().map(tile).find(|t| hd.is_multiple_of(t.block_n()) && hd.is_multiple_of(t.stage * t.kt)) {
                                    v.push(((hd, hd, out), (pipes.get(pf::gemm_coop_q4(hd, hd, out, csg, t, 0, tuning.gemm_coopq4_mf != 0, tuning.moe_seg_unpack, 1))?, t.block_m(), t.block_n())));
                                }
                            }
                        }
                    }
                    v
                },
                cq_split: {
                    let mut v = Vec::new();
                    let s = tuning.gemm_coopq4_split_small;
                    if qprefill && tuning.gemm_coopq4 != 0 && s >= 2 && tuning.prefill_small_m != 0 {
                        let csg = if gpu.coopmat_half_tiles.contains(&(16, 16, 16)) { 32 } else { 16 };
                        let (mt, nt, kt) = if csg == 32 { (16, 16, 16) } else { (8, 16, 16) };
                        let key = if tuning.gemm_coopq4_tile_small != 0 { tuning.gemm_coopq4_tile_small } else { tuning.gemm_coopq4_tile };
                        let d = |p: u32| (key / 10u32.pow(p)) % 10;
                        let t = pf::CoopTile { mt, nt, kt, sgm: d(4), sgn: d(3), tm: d(2), tn: d(1), stage: d(0), workgroup: false, tensor: false, direct: false };
                        for (kd, nn, out, f) in prefill_shapes(&c, attn, delta, has_delta, fmt, tuning.weights_mix, tuning.weights_row8) {
                            if f < 3 || v.iter().any(|(sh, _)| *sh == (kd, nn, out)) || !nn.is_multiple_of(t.block_n()) || !nn.is_multiple_of(8) || !kd.is_multiple_of(s * t.stage * t.kt) {
                                continue;
                            }
                            let g = pipes.get(pf::gemm_coop_q4(kd, nn, Out::F32, csg, t, 0, false, tuning.moe_seg_unpack, s))?;
                            let red = pipes.get(pf::gemm_splitk_reduce(nn, out, s))?;
                            v.push(((kd, nn, out), (g, red, t.block_m(), t.block_n(), s)));
                        }
                    }
                    v
                },
                split_pk: if qprefill && tuning.gemm_coopq4 != 0 && tuning.gemm_coopq4_split_small >= 2 && tuning.prefill_small_m != 0 {
                    let nmax = prefill_shapes(&c, attn, delta, has_delta, fmt, tuning.weights_mix, tuning.weights_row8).iter().map(|e| e.1).max().unwrap_or(0) as u64;
                    let rows_s = (tuning.prefill_small_m as u64).min(rows as u64);
                    Some(arena.alloc(&gpu, (tuning.gemm_coopq4_split_small as u64 * rows_s * nmax * 4).max(16), Place::Device)?)
                } else {
                    None
                },
                cq_small: {
                    let mut v = Vec::new();
                    if qprefill && tuning.gemm_coopq4 != 0 && tuning.gemm_coopq4_tile_small != 0 && tuning.prefill_small_m != 0 {
                        let csg = if gpu.coopmat_half_tiles.contains(&(16, 16, 16)) { 32 } else { 16 };
                        let (mt, nt, kt) = if csg == 32 { (16, 16, 16) } else { (8, 16, 16) };
                        let key = tuning.gemm_coopq4_tile_small;
                        let d = |p: u32| (key / 10u32.pow(p)) % 10;
                        let t = pf::CoopTile { mt, nt, kt, sgm: d(4), sgn: d(3), tm: d(2), tn: d(1), stage: d(0), workgroup: false, tensor: false, direct: false };
                        for (kd, nn, out, f) in prefill_shapes(&c, attn, delta, has_delta, fmt, tuning.weights_mix, tuning.weights_row8) {
                            if f < 3 || v.iter().any(|(s, _)| *s == (kd, nn, out)) || !nn.is_multiple_of(t.block_n()) || !kd.is_multiple_of(t.stage * t.kt) {
                                continue;
                            }
                            v.push(((kd, nn, out), (pipes.get(pf::gemm_coop_q4(kd, nn, out, csg, t, 0, tuning.gemm_coopq4_mf != 0, tuning.moe_seg_unpack, 1))?, t.block_m(), t.block_n())));
                        }
                    }
                    v
                },
                q: {
                    let mut q = Vec::new();
                    if qprefill {
                        let bigs: &[bool] = if tuning.prefill_block >= 1024 { &[false, true] } else { &[false] };
                        for (kd, nn, out, f) in prefill_shapes(&c, attn, delta, has_delta, fmt, tuning.weights_mix, tuning.weights_row8) {
                            for &big in bigs {
                                let spec = QSpec::of(&tuning, &gpu, psg, f, kd, nn, big, out).expect("checked at load");
                                let (bm, bn) = spec.tile();
                                q.push(((kd, nn, big, f, out), QGemm { quant: pipes.get(spec.quant())?, gemm: pipes.get(spec.gemm())?, bm, bn }));
                            }
                        }
                    }
                    q
                },
                qt: {
                    let mut qt = Vec::new();
                    if qprefill && qmode >= 3 {
                        for (kd, nn, out, f) in prefill_shapes(&c, attn, delta, has_delta, fmt, tuning.weights_mix, tuning.weights_row8) {
                            for &(tk, tn, min, key, order, bits) in tuning.gemm_tuiles.iter().filter(|t| (t.0, t.1) == (kd, nn) && f >= 3) {
                                let p = crate::vk::gemma::Q4Gemm::tuile(&tuning, &gpu, psg, kd, nn, out, key, order, bits)
                                    .ok_or_else(|| HerbertError::Config(format!("--tune gemm.tuile={tk},{tn},{min},{key},{order},{bits}: the tile does not take the shape")))?;
                                if bits & 3 != 0 && p.pack_shape() != (64, 2) {
                                    return Err(HerbertError::Config(format!("--tune gemm.tuile={tk},{tn},{min},{key}: packed weights need tiles of 64 columns and 64 of K")));
                                }
                                let (bm, bn) = p.tile();
                                let g = QGemm { quant: pipes.get(p.quant())?, gemm: pipes.get(p.gemm())?, bm, bn };
                                if !qt.iter().any(|e: &((u32, u32, u32, Out), QGemm, pf::GemmMem)| e.0 == (kd, nn, min, out)) {
                                    qt.push(((kd, nn, min, out), g, p.mem()));
                                }
                            }
                        }
                    }
                    qt
                },
                ab_scatter: if qprefill && has_ab { Some(pipes.get(pf::dn_ab_scatter(delta, ab_rows(delta), psg))?) } else { None },
                lfm3: if c.sandwich_norm || c.sliding.contains(&true) {
                    Some(Lfm3Prefill {
                        sdpa_sw: if tuning.sdpa_prefill == 2 {
                            pipes.get(super::fatc::sdpa_tc(attn.windowed(c.sliding_window as u32), super::fatc::wave(&gpu), tuning.sdpa_bk, tuning.sdpa_qt, tuning.sdpa_qreg != 0, crate::spv::COOP_HALF))?
                        } else {
                            pipes.get(pf::sdpa_rows(attn.windowed(c.sliding_window as u32), psg))?
                        },
                        o_b: gemm(&mut pipes, attn.out_width(), h32, Out::Bf16)?,
                        out_b: if has_delta { Some(gemm(&mut pipes, delta.value(), h32, Out::Bf16)?) } else { None },
                        down_b: gemm(&mut pipes, i32_, h32, Out::Bf16)?,
                        norm_add: pipes.get(pf::rmsnorm_add_rows(h32, c.rms_norm_eps, plus_one, psg))?,
                    })
                } else {
                    None
                },
                q4: match &c.qwen4 {
                    Some(q) => {
                        use super::qwen4_kernels as q4k;
                        let (hc, lr, dr) = (q.hc as u32, q.lowrank as u32, q.dn_rows() as u32);
                        let (hh, eps) = (hc * h32, c.rms_norm_eps);
                        // At the decode's subgroup size: its reductions, its sums. The 16-bit GEMMs only where the quantised ones do not take the mixers' matrices.
                        let g16 = |pipes: &mut Pipes, kd: u32, n: u32| -> Result<usize> { if qprefill { Ok(usize::MAX) } else { gemm(pipes, kd, n, Out::Bf16) } };
                        Some(super::qwen4::Prefill4 {
                            pre_init: pipes.get(q4k::hc_pre_impl(hc, h32, lr, eps, q4k::HcIn::Init, true, sg, Some(dr), tuning.q4_hcreg != 0))?,
                            pre_inj: pipes.get(q4k::hc_pre_impl(hc, h32, lr, eps, q4k::HcIn::Inject, true, sg, Some(dr), tuning.q4_hcreg != 0))?,
                            pre_inj_only: pipes.get(q4k::hc_pre_rows(hc, h32, lr, dr, eps, q4k::HcIn::Inject, false, sg))?,
                            pre_keep: pipes.get(q4k::hc_pre_impl(hc, h32, lr, eps, q4k::HcIn::Keep, true, sg, Some(dr), tuning.q4_hcreg != 0))?,
                            act: pipes.get(q4k::hc_act_rows(hc, lr, dr, sg))?,
                            mix: pipes.get(q4k::hc_mix_rows(hc, h32, sg))?,
                            ple_gate: pipes.get(q4k::ple_gate_rows(hc, h32, eps, sg))?,
                            ple_conv: pipes.get(q4k::ple_conv_rows(hc, h32, q.ple_conv as u32, q.ngram as u32, sg))?,
                            gemm_dn: g16(&mut pipes, hh, dr)?,
                            gemm_up: g16(&mut pipes, lr, hh)?,
                            gemm_kv: if q.ple_layers.is_empty() { usize::MAX } else { g16(&mut pipes, q.ple_dim as u32, hh + h32)? },
                            dn_splitk: match tuning.q4_dnsplitk {
                                s if s >= 2 && qprefill && tuning.gemm_coopq4 != 0 => {
                                    // The f16 Q4 GEMM over S slices of K: `quant` unused (usize::MAX).
                                    let csg = if gpu.coopmat_half_tiles.contains(&(16, 16, 16)) { 32 } else { 16 };
                                    let (mt, nt, kt) = if csg == 32 { (16, 16, 16) } else { (8, 16, 16) };
                                    let key = tuning.gemm_coopq4_tile;
                                    let dg = |p: u32| (key / 10u32.pow(p)) % 10;
                                    let t = pf::CoopTile { mt, nt, kt, sgm: dg(4), sgn: dg(3), tm: dg(2), tn: dg(1), stage: dg(0), workgroup: false, tensor: false, direct: false };
                                    if !dr.is_multiple_of(t.block_n()) || !hh.is_multiple_of(s * t.stage * t.kt) {
                                        return Err(HerbertError::Config(format!("--tune q4.dnsplitk={s}: the f16 GEMM's tile does not take {hh} x {dr}")));
                                    }
                                    Some((usize::MAX, pipes.get(pf::gemm_coop_q4(hh, dr, Out::F32, csg, t, 0, false, tuning.moe_seg_unpack, s))?, pipes.get(pf::gemm_splitk_reduce(dr, Out::Bf16, s))?, t.block_m(), t.block_n(), s))
                                }
                                s if s >= 2 && qprefill => {
                                    let big = tuning.prefill_block >= 1024;
                                    match crate::vk::gemma::Q4Gemm::new_any(&tuning, &gpu, psg, hh, dr, if big { 1024 } else { 64 }, false) {
                                        Some(g) if hh.is_multiple_of(s * 32 * g.pack_shape().1) => {
                                            let g = g.with_split(s);
                                            let (bm, bn) = g.tile();
                                            Some((pipes.get(g.quant())?, pipes.get(g.gemm())?, pipes.get(pf::gemm_splitk_reduce(dr, Out::Bf16, s))?, bm, bn, s))
                                        }
                                        _ => return Err(HerbertError::Config(format!("--tune q4.dnsplitk={s}: no int8 GEMM over {s} slices of K = {hh}"))),
                                    }
                                }
                                _ => None,
                            },
                        })
                    }
                    None => None,
                },
                // The experts grouped by expert (`Experts::grouped`, the lists of `gather`): each expert's rows read once a block.
                moe: match c.moe {
                    Some(mc) => {
                        let (e, kk, mi, st) = (mc.num_experts as u32, mc.top_k as u32, mc.inter as u32, rows as u32);
                        let ex = |sxs: u32, sxr: u32| kn::Experts { top_k: kk, sxs, sxr, grouped: Some((e, st)) };
                        Some(MoeKernels {
                            shared_down: gemm(&mut pipes, i32_, h32, Out::Bf16)?,
                            // The router is not packed (`gemm.pack`): the unpacked form of the same kernel then.
                            // A number of experts that is not a multiple of 16 (Granite 3.1 3B-A800M, 40): the SIMT GEMM, whose tiles
                            // take any `N`; the cooperative ones take whole tiles of columns.
                            router: if !e.is_multiple_of(16) {
                                pipes.get(pf::gemm_simt(h32, e, Out::Bf16, sg, tuning.simt == 2, tuning.gemm_mfirst != 0))?
                            } else if packs {
                                pipes.get(pf::gemm_simt3(h32, e, Out::Bf16, sg, tuning.simt_k, tuning.simt_r != 0, tuning.gemm_mfirst != 0, false))?
                            } else {
                                gemm(&mut pipes, h32, e, Out::Bf16)?
                            },
                            route: pipes.get(match c.moe_lfm {
                                Some(lm) => super::moe_kernels::route_lfm(e, kk, mc.norm_topk_prob, lm.scale, psg),
                                None if tuning.moe_routewave != 0 => super::moe_kernels::route_qwen_sg(e, kk, mc.norm_topk_prob, tuning.moe_routewave),
                                None if tuning.route_rank != 0 => super::moe_kernels::route_qwen_rank(e, kk, mc.norm_topk_prob, psg),
                                None => super::moe_kernels::route_qwen(e, kk, mc.norm_topk_prob, psg),
                            })?,
                            gather: Some(pipes.get(if tuning.moe_gather != 0 { super::moe_kernels::gather_parallel(e, kk, st, psg) }
                                else { super::moe_kernels::gather(e, kk, st, psg) })?),
                            gate_up: pipes.get(kn::matvec_experts_q(h32, 2 * mi, Out::Bf16, mw, qrows, kn::Pre::Plain, ro, expert_mode(1), ex(0, h32)))?,
                            down: pipes.get(kn::matvec_experts_q(mi, h32, Out::Bf16, mw, qrows, kn::Pre::SwiGlu, ro, expert_mode(2), ex(2 * mi, kk * 2 * mi)))?,
                            combine: pipes.get(super::moe_kernels::combine(h32, kk, psg))?,
                            out: pipes.get(if c.moe_lfm.is_some() { super::moe_kernels::lfm_out(h32, psg) } else { super::moe_kernels::qwen_out(h32, psg) })?,
                            sd_fuse: false,
                            out_fused: None,
                            ed_swiglu: None,
                            opt: None,
                            seg: if tuning.moe_seg != 0 && c.moe_lfm.is_none() && (qmode >= 3 || four_int8) {
                                let m = if tuning.moe_seg_big != 0 { 1024 } else { 64 };
                                let mut seg_tune = tuning.clone();
                                if tuning.moe_s8t != 0 {
                                    seg_tune.gemm_s8_ksmall = tuning.moe_s8t;
                                    seg_tune.gemm_s8_k = tuning.moe_s8t;
                                }
                                if tuning.moe_qax <= 2 { seg_tune.gemm_q4_ax = tuning.moe_qax; }
                                if tuning.moe_frag >= 20 { seg_tune.gemm_q4_ax = 1; }
                                let gu = crate::vk::gemma::Q4Gemm::new_any(&seg_tune, &gpu, psg, h32, 2 * mi, m, tuning.weights_ex8 & 1 != 0).map(|g| g.with_seg(e));
                                let dn = crate::vk::gemma::Q4Gemm::new_any(&seg_tune, &gpu, psg, mi, h32, m, tuning.weights_ex8 & 2 != 0).map(|g| g.with_seg(e));
                                if (tuning.moe_grid != 0 || tuning.moe_s8t != 0) && (gu.is_none() || dn.is_none()) {
                                    return Err(HerbertError::Backend("unsupported segmented tile".into()));
                                }
                                match (gu, dn) {
                                    (Some(gu), Some(dn)) => {
                                        let (gbm, gbn) = gu.tile();
                                        let (dbm, dbn) = dn.tile();
                                        let grid = tuning.moe_grid;
                                        if tuning.moe_pack > 3 || (tuning.moe_pack >= 2 &&
                                            (seg_tune.gemm_q4_ax != 1 || tuning.moe_seg != 1 || kk < 2 || !h32.is_multiple_of(256) || psg < 32)) {
                                            return Err(HerbertError::Backend("moe.pack=2/3 requires block32 INT8 experts and two or more slots".into()));
                                        }
                                        let compact8 = tuning.moe_seg == 1 && (2..=3).contains(&grid);
                                        if grid > 3 || (grid != 0 && ((!compact8 && tuning.moe_seg != 2) || (compact8 && dbm != gbm)
                                            || tuning.moe_seg_tile_small != 0 || !gpu.coopmat_half_tiles.contains(&(16,16,16))
                                            || (grid == 3 && (kk * st > 65535 || e > psg * psg)))) {
                                            return Err(HerbertError::Backend("incompatible moe.grid, moe.seg, tile or block".into()));
                                        }
                                        if (tuning.moe_tilepack & 1 != 0 && gu.pack_shape() != (64, 2))
                                            || (tuning.moe_tilepack & 2 != 0 && dn.pack_shape() != (64, 2)) {
                                            return Err(HerbertError::Backend("moe.tilepack requires 64x64 weight tiles".into()));
                                        }
                                        let tile_m = if tuning.moe_frag != 0 { 16 * (tuning.moe_mfrag % 10).max(1) } else if compact8 { gbm } else if grid > 0 {
                                            16 * (tuning.moe_seg_tile / 10000 % 10) * (tuning.moe_seg_tile / 100 % 10)
                                        } else { 0 };
                                        let reg8 = tuning.moe_frag >= 20;
                                        let tn = tuning.moe_frag % 10;
                                        let dtn = if tuning.moe_dfrag == 0 { tn } else { tuning.moe_dfrag };
                                        let packed = tuning.moe_frag >= 30;
                                        let flow = |kd: u32, nn: u32, tn: u32, split: i32| {
                                            let source = if kd == h32 && tuning.moe_direct & 1 != 0 { st } else { 0 };
                                            let fused = kd == h32 && tuning.moe_direct & 2 != 0;
                                            let wide = tuning.weights_ex8 & (if kd == h32 {1} else {2}) != 0;
                                            super::q36_wmma::flow_layout(kd,nn,e,tn,tuning.moe_mfrag,split,source,fused,wide)
                                        };
                                        Some(SegKernels {
                                            segments: pipes.get(if grid == 3 { super::moe_kernels::segments_scan(e, st, psg, tile_m) }
                                                else { super::moe_kernels::segments_tiled(e, st, psg, tile_m, grid == 2) })?,
                                            pack: pipes.get(match tuning.moe_pack {
                                                1 | 2 => super::moe_kernels::q36_pack_vec(h32, kk, psg, tuning.moe_pack == 2),
                                                3 => super::moe_kernels::q36_scatter(h32, kk, psg),
                                                _ => super::moe_kernels::pack_rows(h32, kk, psg),
                                            })?,
                                            quant_gu: pipes.get(gu.quant())?,
                                            gemm_gu: pipes.get(if reg8 { super::q36_wmma::int8(h32,2*mi,e,tn,packed) } else if tuning.moe_tilepack & 1 != 0 { gu.gemm_compact_tiled(true) } else if compact8 { gu.gemm_compact() } else { gu.gemm() })?,
                                            groups_gu: if reg8 { (2 * mi,16,16*tn) } else { (2 * mi, gbm, gbn) },
                                            swiglu: pipes.get(super::moe_kernels::swiglu_packed(mi, kk, psg))?,
                                            quant_dn: pipes.get(dn.quant())?,
                                            gemm_dn: pipes.get(if reg8 { super::q36_wmma::int8(mi,h32,e,dtn,packed) } else if tuning.moe_tilepack & 2 != 0 { dn.gemm_compact_tiled(true) } else if compact8 { dn.gemm_compact() } else { dn.gemm() })?,
                                            groups_dn: if reg8 { (h32,16,16*dtn) } else { (h32, dbm, dbn) },
                                            combine: pipes.get(if tuning.moe_combine == 0 {
                                                super::moe_kernels::combine_packed(h32, kk, psg)
                                            } else {
                                                super::moe_kernels::q36_combine(h32, kk, psg, tuning.moe_combine)
                                            })?,
                                            coop: if reg8 { None } else if tuning.moe_frag != 0 {
                                                let tn = tuning.moe_frag % 10;
                                                let g = |pipes: &mut Pipes, kd: u32, nn: u32, tn: u32| -> Result<(usize,u32,u32)> {
                                                    let cold = if kd == h32 { (tuning.moe_cold / 10) % 10 } else { tuning.moe_cold % 10 };
                                                    let em = if striped8 || (kd == h32 && tuning.moe_direct != 0) {
                                                        flow(kd,nn,tn,if cold == 0 { 0 } else { (tuning.moe_cold / 100 + 1) as i32 })
                                                    } else if cold != 0 {
                                                        super::q36_wmma::sliced(kd,nn,e,tn,tuning.moe_mfrag,(tuning.moe_cold / 100 + 1) as i32)
                                                    } else if tuning.moe_mfrag == 0 {
                                                        super::q36_wmma::experts(kd,nn,e,tn,tuning.moe_frag>=10)
                                                    } else {
                                                        super::q36_wmma::tall(kd,nn,e,tn,tuning.moe_mfrag)
                                                    };
                                                    Ok((pipes.get(em)?,tile_m,16*tn))
                                                };
                                                Some([g(&mut pipes,h32,2*mi,tn)?,g(&mut pipes,mi,h32,dtn)?])
                                            } else if tuning.moe_seg == 2 {
                                                let d = |p: u32| (tuning.moe_seg_tile / 10u32.pow(p)) % 10;
                                                let csg = if gpu.coopmat_half_tiles.contains(&(16, 16, 16)) { 32 } else { 16 };
                                                let (mt, nt, kt) = if csg == 32 { (16, 16, 16) } else { (8, 16, 16) };
                                                let t = pf::CoopTile { mt, nt, kt, sgm: d(4), sgn: d(3), tm: d(2), tn: d(1), stage: d(0), workgroup: false, tensor: false, direct: false };
                                                let g = |pipes: &mut Pipes, kd: u32, nn: u32| -> Result<(usize, u32, u32)> { Ok((pipes.get(pf::gemm_coop_q4_schedule(kd, nn, Out::Bf16, csg, t, e, false, tuning.moe_seg_unpack, 1, grid != 0, grid >= 2))?, t.block_m(), t.block_n())) };
                                                Some([g(&mut pipes, h32, 2 * mi)?, g(&mut pipes, mi, h32)?])
                                            } else {
                                                None
                                            },
                                            short: if tuning.moe_cold == 0 { [None; 2] } else {
                                                let cut = (tuning.moe_cold / 100 + 1) as i32;
                                                let mut short = [None; 2];
                                                for (index,kd,nn,width) in [(0,h32,2*mi,(tuning.moe_cold/10)%10),(1,mi,h32,tuning.moe_cold%10)] {
                                                    if width != 0 {
                                                        let em = flow(kd,nn,width,-cut);
                                                        short[index] = Some((pipes.get(em)?,tile_m,16*width));
                                                    }
                                                }
                                                short
                                            },
                                            coop_small: if tuning.moe_seg == 2 && tuning.moe_seg_tile_small != 0 && tuning.prefill_small_m != 0 {
                                                let d = |p: u32| (tuning.moe_seg_tile_small / 10u32.pow(p)) % 10;
                                                let csg = if gpu.coopmat_half_tiles.contains(&(16, 16, 16)) { 32 } else { 16 };
                                                let (mt, nt, kt) = if csg == 32 { (16, 16, 16) } else { (8, 16, 16) };
                                                let t = pf::CoopTile { mt, nt, kt, sgm: d(4), sgn: d(3), tm: d(2), tn: d(1), stage: d(0), workgroup: false, tensor: false, direct: false };
                                                let fits = (2 * mi).is_multiple_of(t.block_n()) && h32.is_multiple_of(t.block_n()) && h32.is_multiple_of(t.stage * t.kt) && mi.is_multiple_of(t.stage * t.kt);
                                                if fits {
                                                    let g = |pipes: &mut Pipes, kd: u32, nn: u32| -> Result<(usize, u32, u32)> { Ok((pipes.get(pf::gemm_coop_q4(kd, nn, Out::Bf16, csg, t, e, false, tuning.moe_seg_unpack, 1))?, t.block_m(), t.block_n())) };
                                                    Some([g(&mut pipes, h32, 2 * mi)?, g(&mut pipes, mi, h32)?])
                                                } else {
                                                    None
                                                }
                                            } else {
                                                None
                                            },
                                        })
                                    }
                                    _ => {
                                        eprintln!("[moe] moe.seg: no int8 GEMM tile for the experts on this device; the grouped matvecs");
                                        None
                                    }
                                }
                            } else {
                                None
                            },
                        })
                    }
                    None => None,
                },
            })
        } else {
            None
        };
        // Qwen4's QSA indexer: its pipelines and scratch.
        let qsa = match (&c.qwen4, qsa_on) {
            (Some(q), true) => {
                let shape = super::qsa_kernels::QsaShape { nq: q.index_heads as u32, hd: q.index_dim as u32, compress: q.compress as u32, budget: q.budget as u32, rotary: attn.rotary, eps: c.rms_norm_eps };
                let (iw, seen) = (shape.qk_width(), shape.seen());
                let groups_max = (cap as u32 / shape.compress).max(1);
                let packed = tuning.qsa_radix == 1;
                if tuning.qsa_radix > 1 || (packed && (!matches!(sg, 32 | 64)
                    || groups_max.div_ceil(1024) * sg > 65535)) {
                    return Err(HerbertError::Config("qsa.radix=1 needs wave32 or wave64 and at most 65535 groups per wave".into()));
                }
                let attn_g = AttnShape { capacity: seen, ..attn };
                // The gathered rows always on the grouped split kernel (gq ≥ 1): `kn::sdpa_split` (gq 0, NVIDIA's default) gave wrong
                // logits over them past 2 051 positions (RTX 4080 and the G31 under `sdpa.gq=0`, 2026-12-10; the kernel alone matched
                // the grouped one in the probe), the grouped kernel the JIT's ids on both.
                let (sp, sc) = decode_sdpa(attn_g, sg, tuning.sdpa_split, tuning.sdpa_gq.max(1));
                let csg = crate::vk::gemma::batch_tc_wave(&gpu);
                let gemm_qk = (!gpu.coopmat_half_tiles.is_empty())
                    .then(|| crate::vk::gemma::coop_q4_tile(&tuning, &gpu, h32, iw, u32::MAX))
                    .flatten()
                    .map(|ct| -> Result<(usize, u32, u32)> { Ok((pipes.get(pf::gemm_coop_q4(h32, iw, Out::Bf16, csg, ct, 0, tuning.gemm_coopq4_mf != 0, 0, 1))?, ct.block_m(), ct.block_n())) })
                    .transpose()?;
                let dev = |arena: &mut Arena, bytes: usize| arena.alloc(&gpu, (bytes as u64).max(16), Place::Device);
                // `qsa.direct` with the attention that reads through `sel` (split, `sdpa.gq`): the gathered copies are never read.
                let direct = tuning.qsa_direct != 0 && tuning.sdpa_split > 0 && tuning.sdpa_gq > 0;
                Some(Qsa {
                    shape,
                    layers: std::mem::take(&mut qsa_layers),
                    iq: dev(&mut arena, (shape.nq * shape.hd) as usize * 4)?,
                    scores: dev(&mut arena, groups_max as usize * 4)?,
                    sel: dev(&mut arena, (seen as usize + 16) * 4)?,
                    state_g: dev(&mut arena, 16)?,
                    // `qsa.direct`: no gathered copy (16 bytes, never read).
                    kg: dev(&mut arena, if direct { 0 } else { (attn.kv_heads * seen * attn.head_dim) as usize * 2 })?,
                    vg: dev(&mut arena, if direct { 0 } else { (attn.kv_heads * seen * attn.head_dim) as usize * 2 })?,
                    mv_qk: (pipes.get(kn::matvec_pre_q(h32, iw, Out::Bf16, mw, qrows, kn::Pre::Plain, ro, qmode))?, kn::matvec_groups(iw, mw, qrows)),
                    gemm_qk,
                    keys: pipes.get(super::qsa_kernels::qsa_keys(shape, sg))?,
                    tail: pipes.get(super::qsa_kernels::qsa_tail(shape, sg))?,
                    query: pipes.get(super::qsa_kernels::qsa_query(shape, sg, false))?,
                    score: pipes.get(super::qsa_kernels::qsa_score(shape, sg, None))?,
                    select: pipes.get(super::qsa_kernels::select_radix(shape, sg, None, packed))?,
                    gather: pipes.get(super::qsa_kernels::qsa_gather(attn.kv_heads, attn.head_dim, cap as u32, seen, sg, false))?,
                    batch: {
                        let rb = tuning.qsa_batch.max(1);
                        let kvb = (attn.kv_heads * seen * attn.head_dim) as usize * 2;
                        QsaBatch {
                            rows: rb,
                            query: pipes.get(super::qsa_kernels::qsa_query(shape, sg, true))?,
                            score: pipes.get(super::qsa_kernels::qsa_score(shape, sg, Some(groups_max)))?,
                            select: pipes.get(super::qsa_kernels::select_radix(shape, sg, Some(groups_max), packed))?,
                            gather: pipes.get(super::qsa_kernels::qsa_gather(attn.kv_heads, attn.head_dim, cap as u32, seen, sg, true))?,
                            iq: dev(&mut arena, rb as usize * (shape.nq * shape.hd) as usize * 4)?,
                            // For the most slices the decode attention may take (`auto.decode` tries up to 64).
                            sc: dev(&mut arena, rb as usize * qsa_sc_bytes(attn, seen, splits as u32) as usize)?,
                            part: dev(&mut arena, rb as usize * qsa_part_bytes(attn, splits as u32) as usize)?,
                            scores: dev(&mut arena, rb as usize * groups_max as usize * 4)?,
                            sel: dev(&mut arena, rb as usize * (seen as usize + 16) * 4)?,
                            state_g: dev(&mut arena, rb as usize * 16)?,
                            // Read by the rows' gather only: none with `qsa.direct` and `qsa.fuse` (without `qsa.fuse`, a device
                            // whose storage offsets cannot take a row's selection falls back on the copy).
                            kg: dev(&mut arena, if direct && tuning.qsa_fuse != 0 { 0 } else { rb as usize * kvb })?,
                            vg: dev(&mut arena, if direct && tuning.qsa_fuse != 0 { 0 } else { rb as usize * kvb })?,
                            fused: if tuning.qsa_fuse != 0 && tuning.sdpa_split > 0 && tuning.sdpa_gq > 0 {
                                let direct = (tuning.qsa_direct != 0).then_some(cap as u32);
                                let rows = rk::SplitRows { q_row: attn.qkv_width() };
                                let fgq = if tuning.qsa_gq > 0 { tuning.qsa_gq } else { tuning.sdpa_gq };
                                let p = pipes.get(rk::sdpa_split_sel_format(attn.heads, attn.kv_heads, attn.head_dim, seen, attn.window, tuning.sdpa_split, fgq, attn.q_stride(), attn.scale, direct, Some(rows), sg, kv_layout))?;
                                let c = pipes.get(kn::sdpa_combine_rows(attn_g, sg, tuning.sdpa_split, Some(rk::CombineRows { qkv_row: attn.qkv_width(), out_row: attn.out_width() })))?;
                                Some((p, c))
                            } else {
                                None
                            },
                            fused_gq: if tuning.qsa_gq > 0 { tuning.qsa_gq } else { tuning.sdpa_gq.max(1) },
                        }
                    },
                    sdpa: (pipes.get(sp)?, sc.map(|e| pipes.get(e)).transpose()?),
                    sdpa_sel: if tuning.qsa_direct != 0 && tuning.sdpa_split > 0 && tuning.sdpa_gq > 0 {
                        Some(pipes.get(rk::sdpa_split_sel_format(attn.heads, attn.kv_heads, attn.head_dim, seen, attn.window, tuning.sdpa_split, tuning.sdpa_gq, attn.q_stride(), attn.scale, Some(cap as u32), None, sg, kv_layout))?)
                    } else {
                        None
                    },
                    groups_max,
                    seen,
                    rows_state: pipes.get(super::qsa_kernels::qsa_rows_state(sg))?,
                    rstate: dev(&mut arena, rows.max(1) * 16)?,
                })
            }
            _ => None,
        };
        // Qwen4's MTP: its pipelines (the layer's own are the decode's).
        let mtp_k = match (&mtp_w, &c.qwen4) {
            (Some(_), Some(q)) => {
                let hh = (q.hc * h) as u32;
                let nm = tuning.mtp_vocab.min(vocab as u32).max(1);
                Some(MtpK {
                    norm_h: pipes.get(super::qwen4_kernels::hc_pre(1, hh, q.lowrank as u32, c.rms_norm_eps, super::qwen4_kernels::HcIn::Keep, true, sg))?,
                    fc_f32: (pipes.get(mvm(h32, h32, Out::F32, kn::Pre::Plain, qmode))?, kn::matvec_groups(h32, mw, qrows)),
                    norm_e: pipes.get(kn::rmsnorm(h32, c.rms_norm_eps, true, sg))?,
                    fc: (pipes.get(mvm(h32, h32, Out::Bf16, kn::Pre::Plain, qmode))?, kn::matvec_groups(h32, mw, qrows)),
                    head: (pipes.get(mvm(h32, nm, Out::Bf16, kn::Pre::Plain, head_mode))?, kn::matvec_groups(nm, mw, qrows)),
                    arg1: pipes.get(kn::argmax_partial(nm, sg))?,
                    arg2: pipes.get(kn::argmax_final(kn::argmax_groups(nm), sg))?,
                    vocab: nm,
                    norm_rows: pipes.get(super::qwen4_kernels::hc_pre_rows(1, hh, q.lowrank as u32, q.dn_rows() as u32, c.rms_norm_eps, super::qwen4_kernels::HcIn::Keep, true, sg))?,
                })
            }
            _ => None,
        };
        let Pipes { list: pipes, build, words, .. } = pipes;
        let total = section.elapsed().as_secs_f64();
        eprintln!(
            "[vulkan] {} pipelines emitted and built in {:.1} ms: SPIR-V emitted in {:.1} ms ({} KiB), built by the driver in {:.1} ms",
            pipes.len(),
            total * 1e3,
            (total - build) * 1e3,
            words * 4 / 1024,
            build * 1e3
        );

        // `weights.host_stage=1`: the slot, sized for the largest host layer; each layer's copies at 256-byte offsets.
        // The expert stacks stay where they are: the experts' kernels read only the routed experts' rows (`mvb`).
        let (mut staged, mut stage_ops) = (HashMap::new(), vec![Vec::new(); c.num_layers]);
        let experts: std::collections::HashSet<vk::Buffer> = w.layers.iter().filter_map(|l| l.moe).flat_map(|m| [m.gate_up.buf, m.down.buf]).collect();
        let mut slot_bytes = 0u64;
        if qprefill && tuning.weights_host_stage == 1 {
            for (l, ops) in stage_ops.iter_mut().enumerate() {
                let mut off = 0u64;
                for &(_, key) in host_mats.iter().filter(|&&(ml, key)| ml == l && !experts.contains(&key)) {
                    let &(qb, _) = if w.mixed.contains(&key) { w.q8.get(&key) } else if qmode >= 3 { w.q4.get(&key) } else { w.q8.get(&key) }.expect("a host matrix's copy");
                    staged.insert(key, off);
                    ops.push((qb, off));
                    off = (off + qb.size).next_multiple_of(256);
                }
                slot_bytes = slot_bytes.max(off);
            }
        }
        let slot = if slot_bytes > 0 { Some(arena.alloc(&gpu, slot_bytes, Place::Device)?) } else { None };
        let stream = match (tuning.weights_stream != 0 && gpu.xfer.is_some() && gpu.timeline && !o.profile, slot) {
            (true, Some(slot0)) => {
                let layers: Vec<usize> = (0..c.num_layers).filter(|&l| !stage_ops[l].is_empty()).collect();
                let slot1 = arena.alloc(&gpu, slot_bytes, Place::Device)?;
                let mut rank_of = HashMap::new();
                for (i, &l) in layers.iter().enumerate() {
                    for &(_, key) in host_mats.iter().filter(|&&(ml, key)| ml == l && !experts.contains(&key)) {
                        rank_of.insert(key, i);
                    }
                }
                let timeline = || -> Result<vk::Semaphore> {
                    let mut ti = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
                    unsafe { gpu.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ti), None) }.map_err(vk_err("create_semaphore"))
                };
                eprintln!("[stream] the decode streams layers {layers:?} into two device slots of {:.1} MiB on the transfer queue", slot_bytes as f64 / (1u64 << 20) as f64);
                Some(Stream {
                    layers,
                    slots: [slot0, slot1],
                    rank_of,
                    variant: 0,
                    segs: [Vec::new(), Vec::new()],
                    copies: Vec::new(),
                    compute: timeline()?,
                    copy: timeline()?,
                    kval: 0,
                    cval: 0,
                    g: 0,
                    release: [None, None],
                    ahead: Vec::new(),
                })
            }
            _ => None,
        };
        if !host_mats.is_empty() {
            eprintln!(
                "[host] {} matrices in the host's memory ({:.2} GiB there in all, {:.2} GiB on the device), the prefill {}",
                host_mats.len(),
                arena.host_bytes as f64 / (1u64 << 30) as f64,
                arena.device_bytes as f64 / (1u64 << 30) as f64,
                match slot {
                    Some(s) => format!("copying each layer's into a device slot of {:.1} MiB", s.size as f64 / (1u64 << 20) as f64),
                    None => "reading them in place".into(),
                }
            );
        }
        let need_logits = o.logits || tuning.copy_logits != 0;
        let lfm3_vision = {
            let dir = crate::model::resolve_model_dir(model_dir)?;
            crate::vk::lfm3_vision::Lfm3VisionConfig::of(&dir).filter(|_| c.model_type == "lfm3").map(|cfg| Lfm3Vision { cfg, dir, tower: None })
        };
        let mut engine = Engine {
            gpu,
            arena,
            pipes,
            cb: vk::CommandBuffer::null(),
            stream,
            w,
            a,
            kd,
            kp,
            qmode,
            qrows,
            embed_q: drop16,
            attn,
            delta,
            config: c,
            tuning,
            capacity: cap,
            pos: 0,
            argmax: 0,
            logits_cpu: vec![0; vocab],
            states,
            delta_states,
            lanes: vec![kv0],
            lane: 0,
            snaps: Vec::new(),
            warm: None,
            profile: None,
            profile_prefill: None,
            profile_sparse: None,
            need_logits,
            host_time: std::env::var_os("HERBERT_VK_HOSTTIME").is_some(),
            hidden_only: false,
            seg: None,
            seg_lens: None,
            qprefill,
            slot,
            tune_cache: tune_cache_file(model_dir, o),
            staged,
            stage_ops,
            score: None,
            load_seconds,
            mount_seconds: 0.0,
            lfm3_vision,
            media: None,
            ngram,
            ngram_snaps: Vec::new(),
            qsa,
            cb_sparse: vk::CommandBuffer::null(),
            mtp: None,
            mtp_w,
            mtp_k,
            sparse_block: false,
            mtp_block_mode: false,
        };
        if engine.config.qwen4.is_some() && std::env::var_os("HERBERT_VK_ROWMV").is_some() {
            eprintln!("[qwen4] HERBERT_VK_ROWMV={}: the block's projections as the decode's matvecs, row by row (storage offsets aligned on {} bytes)", std::env::var("HERBERT_VK_ROWMV").unwrap_or_default(), engine.gpu.props.limits.min_storage_buffer_offset_alignment);
        }
        let ops = engine.decode_ops();
        if o.profile {
            let names: Vec<String> = ops.iter().map(|op| engine.op_name(op)).collect();
            let top_k = engine.config.moe.map_or(0, |m| m.top_k);
            engine.profile = Some(Profile { top_k, ..Profile::new(&engine.gpu, "decode", names)? });
            if engine.kp.is_some() {
                let block = engine.prefill_ops(engine.tuning.prefill_block, true);
                let names: Vec<String> = block.iter().map(|op| engine.op_name(op)).collect();
                engine.profile_prefill = Some(Profile { top_k, ..Profile::new(&engine.gpu, "prefill", names)? });
            }
        }
        let decode_pool = engine.profile.as_ref().map(|p| p.pool);
        engine.record_decode(decode_pool)?;
        engine.record_stream_copies()?;
        engine.mount_seconds = mounted.elapsed().as_secs_f64();
        eprintln!("[vulkan] step of {} operations recorded{}", ops.len(), if o.profile { ", timed per operation" } else { "" });
        eprintln!("[memory] loaded: usage / budget {}", engine.gpu.budget_line());
        let (main_bytes, draft_bytes) = engine.kv_storage_bytes();
        eprintln!("[kv] bits={} capacity={} main={} draft={} bytes per lane (main only per token={})", engine.tuning.kv_bits, cap, main_bytes, draft_bytes, main_bytes / cap.max(1) as u64);
        if autotuned {
            engine.autotune_decode()?;
        }
        if qprefill && engine.tuning.gemm_auto != 0 && !engine.tuning.gemm_s8_set && !o.profile && engine.gpu.int8_tile.is_some() {
            engine.autotune_gemm()?;
        }
        // Qwen4's MTP: the verification of the known tokens and a draft (3 rows), and the MTP layer's step.
        if engine.mtp_w.is_some() {
            engine.mtp_verify_setup(3)?;
            engine.mtp_time_decode()?;
            eprintln!("[mtp] 1 draft a verification, rows of 3, the draft among the first {} tokens", engine.mtp_k.map_or(0, |k| k.vocab));
        }
        engine.reset()?;
        Ok(engine)
    }

    /// The quantised copy a matvec or a GEMM reads for `weight` and its format (`matvec_pre_q`'s mode): int8 per block of 32 for
    /// the matrices `weights.mix` keeps in int8, else the decode's (`qmode`); `None` on the 16-bit weights.
    fn copy_of(&self, weight: Buffer) -> Option<(u32, Buffer, u64)> {
        if self.w.mixed.contains(&weight.buf) {
            let &(qb, so) = self.w.q8.get(&weight.buf).expect("the int8 copy of a mixed matrix");
            return Some((if self.w.mixed_rows.contains(&weight.buf) { 2 } else { 1 }, qb, so));
        }
        let copies = match self.qmode {
            0 => return None,
            q if q >= 3 => &self.w.q4,
            _ => &self.w.q8,
        };
        let &(qb, so) = copies.get(&weight.buf).expect("a quantised copy of every matvec weight");
        Some((self.qmode, qb, so))
    }

    /// The operations of one decode step.
    /// The bindings of a decode matvec over `weight`: the quantised copy's data first and its scales after `rest` when the decode
    /// reads a copy (`qmode`), else the 16-bit weight.
    fn mvb(&self, weight: Buffer, rest: &[Range]) -> Vec<Range> {
        let mut v = Vec::with_capacity(rest.len() + 2);
        match self.copy_of(weight) {
            Some((_, qb, so)) => {
                // A streamed matrix: its copy in its slot (`weights.stream`).
                let (b, at) = match (&self.stream, self.staged.get(&weight.buf)) {
                    (Some(st), Some(&off)) if st.rank_of.contains_key(&weight.buf) => (st.slots[(st.variant + st.rank_of[&weight.buf]) % 2], off),
                    _ => (qb, 0),
                };
                v.push(Range::part(b, at, so));
                v.extend_from_slice(rest);
                v.push(Range::part(b, at + so, qb.size - so));
            }
            None => {
                v.push(Range::whole(weight));
                v.extend_from_slice(rest);
            }
        }
        v
    }

    fn decode_ops(&self) -> Vec<Op> {
        if self.config.qwen4.is_some() {
            return self.decode_ops_qwen4(false);
        }
        let (w, a, k, attn, delta) = (&self.w, &self.a, &self.kd, self.attn, self.delta);
        let (h32, i32_) = (self.config.hidden_size as u32, self.config.intermediate_size as u32);
        let vocab = self.config.vocab_size as u32;
        let mw = self.tuning.matvec_wave;
        let r = Range::whole;
        let mvg = |n: u32| kn::matvec_groups(n, mw, self.qrows);
        let mut ops = vec![Op::CopyIn { tokens: 0 }];
        // `d(SPLIT, ..)`: a segment of the streamed decode ends (`weights.stream`).
        const SPLIT: usize = usize::MAX;
        const FREE: usize = 1 << 40;
        let mut d = |pipe: usize, ranges: Vec<Range>, groups: u32| ops.push(if pipe == SPLIT { Op::Split }
            else if pipe & FREE != 0 { Op::Free { pipe: pipe & !FREE, ranges, groups } }
            else { Op::Dispatch { pipe, ranges, groups } });
        if self.embed_q {
            let (_, qb, so) = self.copy_of(w.embed).expect("the embedding's copy");
            d(k.embed, vec![r(a.state), Range::part(qb, 0, so), r(a.x), Range::part(qb, so, qb.size - so)], h32.div_ceil(256));
        } else {
            d(k.embed, vec![r(a.state), r(w.embed), r(a.x)], (h32 / 2).div_ceil(256));
        }
        let fused = k.fused_norm.as_ref();
        // `norm.fuse=1`: the sandwich norm pending (its weights), folded into the next fused-norm projection, which reads the
        // residual `res` and writes the new one into the other buffer.
        let fadd = if fused.is_some() { k.lfm3.as_ref().and_then(|k3| k3.fused_add.as_ref()) } else { None };
        let (mut res, mut pending): (Buffer, Option<Buffer>) = (a.x, None);
        let other = |b: Buffer| if b.buf == a.x.buf { a.xr } else { a.x };
        // The segment of a streamed layer starts at its first streamed matrix: at the layer's start when its mixer's are streamed,
        // else before its MLP (the mixer then runs under the copy).
        let streamed = |b: Buffer| self.stream.as_ref().is_some_and(|st| st.rank_of.contains_key(&b.buf));
        for l in w.layers.iter() {
            let mixer_streamed = match l.mixer {
                Mixer::Attention { qkv, o, .. } => streamed(qkv) || streamed(o),
                Mixer::Delta { proj, out, ab, .. } => streamed(proj) || streamed(out) || ab.is_some_and(streamed),
            };
            let mlp_streamed = !mixer_streamed && (streamed(l.gate_up) || streamed(l.down));
            if mixer_streamed {
                d(SPLIT, Vec::new(), 0);
            }
            if fused.is_none() {
                d(k.norm, vec![r(a.x), r(l.input_norm), r(a.xn)], 1);
            }
            match l.mixer {
                Mixer::Attention { qkv, q_norm, k_norm, o, k_cache, v_cache } => {
                    match (fused, fadd.zip(pending)) {
                        (Some(_), Some((fa, pw))) => {
                            let nr = other(res);
                            d(fa.qkv, self.mvb(qkv, &[r(res), r(a.qkv), r(l.input_norm), r(a.xn), r(pw), r(nr)]), mvg(attn.qkv_width()));
                            (res, pending) = (nr, None);
                        }
                        (Some(f), None) => d(f.qkv, self.mvb(qkv, &[r(res), r(a.qkv), r(l.input_norm)]), mvg(attn.qkv_width())),
                        (None, _) => d(k.qkv, self.mvb(qkv, &[r(a.xn), r(a.qkv)]), mvg(attn.qkv_width())),
                    }
                    // LFM3's sliding layers: their RoPE table and their windowed attention.
                    let (cos, sin) = if l.sliding { (w.cos_l, w.sin_l) } else { (w.cos, w.sin) };
                    d(
                        if l.no_rope { k.rope_nope.expect("the RoPE kernel without rotation") } else { k.rope },
                        vec![r(a.state), r(a.qkv), r(q_norm), r(k_norm), r(cos), r(sin), r(k_cache), r(v_cache)],
                        attn.heads + 2 * attn.kv_heads,
                    );
                    let sdpa = if l.sliding { k.lfm3.as_ref().expect("LFM3's pipelines").sdpa_sw } else { k.sdpa };
                    match sdpa {
                        (p, None) => d(p, vec![r(a.state), r(a.qkv), r(k_cache), r(v_cache), r(a.scores), r(a.attn_out)], attn.heads),
                        (p, Some(c)) if self.tuning.sdpa_gq > 0 => {
                            let b = vec![r(a.state), r(a.qkv), r(k_cache), r(v_cache), r(a.scores), r(a.sdpa_partial), r(k_cache), r(v_cache)];
                            d(p, b, attn.heads / self.tuning.sdpa_gq * self.tuning.sdpa_split);
                            d(c, vec![r(a.qkv), r(a.sdpa_partial), r(a.attn_out)], attn.heads);
                        }
                        (p, Some(c)) => {
                            d(p, vec![r(a.state), r(a.qkv), r(k_cache), r(v_cache), r(a.scores), r(a.sdpa_partial)], attn.heads * self.tuning.sdpa_split);
                            d(c, vec![r(a.qkv), r(a.sdpa_partial), r(a.attn_out)], attn.heads);
                        }
                    }
                    // LFM3's sandwich norm: `o` into `xn` (read by the projection already), normed, added.
                    match (l.post_mix, k.lfm3.as_ref()) {
                        (Some(pn), Some(k3)) => {
                            d(k3.o_b, self.mvb(o, &[r(a.attn_out), r(a.xn)]), mvg(h32));
                            if fadd.is_some() {
                                pending = Some(pn);
                            } else {
                                d(k3.norm_add, vec![r(a.xn), r(pn), r(a.x)], self.tuning.norm_parts);
                            }
                        }
                        _ => d(k.o, self.mvb(o, &[r(a.attn_out), r(a.x)]), mvg(h32)),
                    }
                }
                Mixer::Delta { proj: pw, conv_w, a_log, dt_bias, norm, out, conv_state, rec_state, ab, mamba } => {
                    let [p_proj, p_conv, p_l2, p_rec, p_gn, p_out] = k.delta.expect("DeltaNet pipelines");
                    match (fused, fadd.zip(pending)) {
                        (Some(_), Some((fa, pnw))) => {
                            let nr = other(res);
                            d(fa.proj.expect("fused DeltaNet projection"), self.mvb(pw, &[r(res), r(a.proj), r(l.input_norm), r(a.xn), r(pnw), r(nr)]), mvg(delta.proj_width()));
                            (res, pending) = (nr, None);
                        }
                        (Some(f), None) => d(f.proj.expect("fused DeltaNet projection"), self.mvb(pw, &[r(res), r(a.proj), r(l.input_norm)]), mvg(delta.proj_width())),
                        (None, _) => d(p_proj, self.mvb(pw, &[r(a.xn), r(a.proj)]), mvg(delta.proj_width())),
                    }
                    if let Some(abw) = ab {
                        let (nab, ab_at) = (2 * delta.v_heads, delta.a_at() as u64 * ACT_BYTES as u64);
                        let cols = Range::part(a.proj, ab_at, nab as u64 * ACT_BYTES as u64);
                        match fused {
                            Some(f) => d(f.ab.expect("fused a·b"), self.mvb(abw, &[r(a.x), cols, r(l.input_norm)]), mvg(nab)),
                            None => d(k.ab.expect("a·b"), self.mvb(abw, &[r(a.xn), cols]), mvg(nab)),
                        }
                    }
                    let rec_groups = if self.tuning.rec_slices == 0 { delta.v_heads } else { delta.v_heads * delta.v_dim / self.tuning.rec_cols };
                    if delta.short {
                        d(p_conv, vec![r(a.proj), r(conv_state), r(conv_w), r(a.dn_y)], delta.value().div_ceil(256));
                        match (l.post_mix, k.lfm3.as_ref().and_then(|k3| Some((k3.out_b?, k3.norm_add)))) {
                            (Some(pn), Some((out_b, norm_add))) => {
                                d(out_b, self.mvb(out, &[r(a.dn_y), r(a.xn)]), mvg(h32));
                                if fadd.is_some() {
                                    pending = Some(pn);
                                } else {
                                    d(norm_add, vec![r(a.xn), r(pn), r(a.x)], self.tuning.norm_parts);
                                }
                            }
                            _ => d(p_out, self.mvb(out, &[r(a.dn_y), r(a.x)]), mvg(h32)),
                        }
                    } else if let Some(mb) = mamba {
                        d(p_conv, vec![r(a.proj), r(conv_state), r(conv_w), r(mb.conv_b)], delta.conv_dim().div_ceil(256));
                        d(p_l2, vec![r(a.proj), r(a_log), r(dt_bias), r(a.gates)], 1);
                        d(p_rec, vec![r(a.proj), r(a.gates), r(rec_state), r(a.dn_out), r(mb.d)], delta.v_heads);
                        d(p_gn, vec![r(a.dn_out), r(a.proj), r(norm), r(a.dn_y)], 1);
                        d(p_out, self.mvb(out, &[r(a.dn_y), r(a.x)]), mvg(h32));
                    } else {
                    match k.fused_dn {
                        Some((p_cl, p_outn)) => {
                            d(p_cl, vec![r(a.proj), r(conv_state), r(conv_w), r(a_log), r(dt_bias), r(a.gates)], 2 * delta.k_heads + delta.v_heads + 1);
                            d(p_rec, vec![r(a.proj), r(a.gates), r(rec_state), r(a.dn_out)], rec_groups);
                            d(p_outn, self.mvb(out, &[r(a.dn_out), r(a.x), r(norm), r(a.proj)]), mvg(h32));
                        }
                        None => {
                            d(p_conv, vec![r(a.proj), r(conv_state), r(conv_w)], delta.conv_dim().div_ceil(256));
                            d(p_l2, vec![r(a.proj), r(a_log), r(dt_bias), r(a.gates)], 2 * delta.k_heads + 1);
                            d(p_rec, vec![r(a.proj), r(a.gates), r(rec_state), r(a.dn_out)], rec_groups);
                            d(p_gn, vec![r(a.dn_out), r(a.proj), r(norm), r(a.dn_y)], delta.v_heads);
                            d(p_out, self.mvb(out, &[r(a.dn_y), r(a.x)]), mvg(h32));
                        }
                    }
                    }
                }
            }
            if mlp_streamed {
                d(SPLIT, Vec::new(), 0);
            }
            // `qwen3_5_moe`: the shared expert on `xn` (the router reads it too), its `down` into `sout`; the router, the route,
            // the experts (one group a slot), their sum, then the block's end into the residual.
            if let (Some(m), Some(km), Some(am), Some(mc)) = (l.moe, k.moe.as_ref(), a.moe.as_ref(), self.config.moe) {
                let (e, kk, mi) = (mc.num_experts as u32, mc.top_k as u32, mc.inter as u32);
                d(k.norm, vec![r(a.x), r(l.post_norm), r(a.xn)], 1);
                if self.tuning.moe_decode != 0 {
                    let [(up, ug), (down, dg), (shared, sg)] = km.opt.unwrap_or([
                        (km.gate_up, mvg(2 * mi)), (km.down, mvg(h32)), (km.shared_down, mvg(h32))
                    ]);
                    let mut gu = self.mvb(m.gate_up, &[r(a.xn), r(am.egu)]);
                    gu.push(r(am.route));
                    let sh = if km.sd_fuse { a.gu } else { a.h };
                    let route_groups = kn::matvec_groups(e, mw, self.tuning.matvec_rows);
                    if self.tuning.q4_overlap != 0 && self.stream.is_none() {
                        // Each pair writes different buffers. The second dispatch closes the pair with a barrier.
                        d(km.router | FREE, vec![r(m.router), r(a.xn), r(am.scores)], route_groups);
                        d(k.gate_up, self.mvb(l.gate_up, &[r(a.xn), r(a.gu)]), mvg(2 * i32_));
                        if km.sd_fuse {
                            d(km.route, vec![r(am.scores), r(am.route)], 1);
                        } else {
                            d(km.route | FREE, vec![r(am.scores), r(am.route)], 1);
                            d(k.swiglu, vec![r(a.gu), r(a.h)], i32_.div_ceil(256));
                        }
                        d(up | FREE, gu, kk * ug);
                        d(shared, self.mvb(l.down, &[r(sh), r(am.sout)]), sg);
                    } else {
                        d(k.gate_up, self.mvb(l.gate_up, &[r(a.xn), r(a.gu)]), mvg(2 * i32_));
                        if !km.sd_fuse { d(k.swiglu, vec![r(a.gu), r(a.h)], i32_.div_ceil(256)); }
                        d(shared, self.mvb(l.down, &[r(sh), r(am.sout)]), sg);
                        d(km.router, vec![r(m.router), r(a.xn), r(am.scores)], route_groups);
                        d(km.route, vec![r(am.scores), r(am.route)], 1);
                        d(up, gu, kk * ug);
                    }
                    let h = if let Some(p) = km.ed_swiglu {
                        let tmp = am.decode_h.expect("one vector per routed expert");
                        d(p, vec![r(am.egu), r(tmp)], (kk * mi).div_ceil(256));
                        tmp
                    } else { am.egu };
                    let mut dn = self.mvb(m.down, &[r(h), r(am.ey)]);
                    dn.push(r(am.route));
                    d(down, dn, kk * dg);
                    if let Some((pipe, parts)) = km.out_fused {
                        d(pipe, vec![r(a.xn), r(m.shared_gate), r(am.ey), r(am.route), r(am.sout), r(a.x)], parts);
                    } else {
                        d(km.combine, vec![r(am.ey), r(am.route), r(am.esum)], h32.div_ceil(256));
                        d(km.out, vec![r(a.xn), r(m.shared_gate), r(am.esum), r(am.sout), r(a.x)], 1);
                    }
                    continue;
                }
                // `lfm2_moe`: no shared expert; the route reads the bias per expert.
                if m.expert_bias.is_none() {
                    d(k.gate_up, self.mvb(l.gate_up, &[r(a.xn), r(a.gu)]), mvg(2 * i32_));
                    d(k.swiglu, vec![r(a.gu), r(a.h)], i32_.div_ceil(256));
                    d(km.shared_down, self.mvb(l.down, &[r(a.h), r(am.sout)]), mvg(h32));
                }
                d(km.router, vec![r(m.router), r(a.xn), r(am.scores)], kn::matvec_groups(e, mw, self.tuning.matvec_rows));
                match m.expert_bias {
                    Some(b) => d(km.route, vec![r(am.scores), r(b), r(am.route)], 1),
                    None => d(km.route, vec![r(am.scores), r(am.route)], 1),
                }
                let mut gu = self.mvb(m.gate_up, &[r(a.xn), r(am.egu)]);
                gu.push(r(am.route));
                d(km.gate_up, gu, kk * mvg(2 * mi));
                let mut dn = self.mvb(m.down, &[r(am.egu), r(am.ey)]);
                dn.push(r(am.route));
                d(km.down, dn, kk * mvg(h32));
                d(km.combine, vec![r(am.ey), r(am.route), r(am.esum)], h32.div_ceil(256));
                match m.expert_bias {
                    Some(_) => d(km.out, vec![r(am.esum), r(a.x)], 1),
                    None => d(km.out, vec![r(a.xn), r(m.shared_gate), r(am.esum), r(am.sout), r(a.x)], 1),
                }
                continue;
            }
            match (fused, fadd.zip(pending)) {
                (Some(_), Some((fa, pw))) => {
                    let nr = other(res);
                    d(fa.gate_up, self.mvb(l.gate_up, &[r(res), r(a.gu), r(l.post_norm), r(a.xn), r(pw), r(nr)]), mvg(2 * i32_));
                    (res, pending) = (nr, None);
                }
                (Some(f), None) => d(f.gate_up, self.mvb(l.gate_up, &[r(res), r(a.gu), r(l.post_norm)]), mvg(2 * i32_)),
                (None, _) => {
                    d(k.norm, vec![r(a.x), r(l.post_norm), r(a.xn)], 1);
                    d(k.gate_up, self.mvb(l.gate_up, &[r(a.xn), r(a.gu)]), mvg(2 * i32_));
                }
            }
            // LFM3's sandwich norm: `down` into `xn` (read by `gate_up` already), normed, added.
            if let (Some(pn), Some(k3)) = (l.post_mlp, k.lfm3.as_ref()) {
                match k3.down_swiglu_b {
                    Some(p) => d(p, self.mvb(l.down, &[r(a.gu), r(a.xn)]), mvg(h32)),
                    None => {
                        d(k.swiglu, vec![r(a.gu), r(a.h)], i32_.div_ceil(256));
                        d(k3.down_b, self.mvb(l.down, &[r(a.h), r(a.xn)]), mvg(h32));
                    }
                }
                if fadd.is_some() {
                    pending = Some(pn);
                } else {
                    d(k3.norm_add, vec![r(a.xn), r(pn), r(a.x)], self.tuning.norm_parts);
                }
                continue;
            }
            match k.down_swiglu {
                Some(p) => d(p, self.mvb(l.down, &[r(a.gu), r(a.x)]), mvg(h32)),
                None => {
                    d(k.swiglu, vec![r(a.gu), r(a.h)], i32_.div_ceil(256));
                    d(k.down, self.mvb(l.down, &[r(a.h), r(a.x)]), mvg(h32));
                }
            }
        }
        match (fused, fadd.zip(pending)) {
            (Some(_), Some((fa, pw))) => d(fa.head, self.mvb(w.lm_head, &[r(res), r(a.logits), r(w.final_norm), r(a.xn), r(pw), r(other(res))]), mvg(vocab)),
            (Some(f), None) => d(f.head, self.mvb(w.lm_head, &[r(res), r(a.logits), r(w.final_norm)]), mvg(vocab)),
            (None, _) => {
                d(k.norm, vec![r(a.x), r(w.final_norm), r(a.xn)], 1);
                d(k.head, self.mvb(w.lm_head, &[r(a.xn), r(a.logits)]), mvg(vocab));
            }
        }
        d(k.arg1, vec![r(a.logits), r(a.partial)], kn::argmax_groups(vocab));
        d(k.arg2, vec![r(a.partial), r(a.state)], 1);
        ops.push(Op::CopyOut);
        ops
    }

    /// Qwen4's decode (`vk::qwen4`): the residual is `hc` streams (`Acts4::hx`, f32); each block (mixer, MLP) reads the input
    /// its gated mixer of the streams makes (`xn`) and adds its output into a zeroed buffer (`x` and `y1` in turn), which the
    /// next mixer of the streams injects. No fused projection, no streamed layer.
    /// `sparse`: the step past the dense positions, its attention over the positions the QSA indexer selects.
    fn decode_ops_qwen4(&self, sparse: bool) -> Vec<Op> {
        self.decode_ops_qwen4_on(&self.a, false, sparse)
    }

    /// The operations of one decode step of Qwen4 over the activations `a` (the engine's, or a row of the MTP's verification:
    /// `row`, its own state and host buffers, [`Op::RowIn`] and [`Op::RowOut`]).
    fn decode_ops_qwen4_on(&self, a: &Acts, row: bool, sparse: bool) -> Vec<Op> {
        self.decode_ops_qwen4_full(a, row, sparse, None).0
    }

    /// [`Self::decode_ops_qwen4_on`], and the buffer that holds the streams after the last injection (the MTP's `H`). `mtp`: the
    /// step of Qwen4's MTP layer instead of the model's: its input from the streams `H` at `mtp` (f32 `[hc][hidden]`) and the
    /// token in the state (`fc_hidden` of the streams' norm, `fc_embedding` of the embedding's norm added by the injection with
    /// logits of zero), its layer, its last mixer and the head over the first `mtp.vocab` rows.
    fn decode_ops_qwen4_full(&self, a: &Acts, row: bool, sparse: bool, mtp: Option<Buffer>) -> (Vec<Op>, Buffer) {
        let (w, k, attn, delta) = (&self.w, &self.kd, self.attn, self.delta);
        let q = self.config.qwen4.as_ref().expect("qwen4");
        let (a4, k4) = (a.q4.expect("Qwen4's activations"), k.q4.expect("Qwen4's kernels"));
        let (hc, lr) = (q.hc as u32, q.lowrank as u32);
        let h32 = self.config.hidden_size as u32;
        let i32_ = self.config.intermediate_size as u32;
        let vocab = self.config.vocab_size as u32;
        let mw = self.tuning.matvec_wave;
        let r = Range::whole;
        let mvg = |n: u32| kn::matvec_groups(n, mw, self.qrows);
        let mut ops = vec![if row { Op::RowIn { io: a.io, state: a.state } } else { Op::CopyIn { tokens: 0 } }];
        // `pipe | FREE`: no barrier after the dispatch (`q4.overlap`).
        const FREE: usize = 1 << 40;
        let mut d = |pipe: usize, ranges: Vec<Range>, groups: u32| {
            ops.push(if pipe & FREE != 0 { Op::Free { pipe: pipe & !FREE, ranges, groups } } else { Op::Dispatch { pipe, ranges, groups } })
        };
        let (mtp_w, mtp_k) = (self.mtp_w.as_ref(), self.mtp_k);
        let mut zero_dn = false;
        if let (Some(h_src), Some(mw_), Some(mk)) = (mtp, mtp_w, mtp_k) {
            // The streams' norm over their 8 192 values (y_cur: `up`, as wide), `fc_hidden` on each stream into the f32 streams.
            d(mk.norm_h, vec![r(h_src), r(mw_.norm_h), r(a4.hn), r(a.x), r(a4.dn), r(a4.up)], 1);
            let hb = h32 as u64;
            for st in 0..hc as u64 {
                d(mk.fc_f32.0, self.mvb(mw_.fc_h, &[Range::part(a4.hn, st * hb * 2, hb * 2), Range::part(a4.hx, st * hb * 4, hb * 4)]), mk.fc_f32.1);
            }
            zero_dn = true;
        }
        if self.embed_q {
            let (_, qb, so) = self.copy_of(w.embed).expect("the embedding's copy");
            d(k.embed, vec![r(a.state), Range::part(qb, 0, so), r(a.x), Range::part(qb, so, qb.size - so)], h32.div_ceil(256));
        } else {
            d(k.embed, vec![r(a.state), r(w.embed), r(a.x)], (h32 / 2).div_ceil(256));
        }
        if let (true, Some(mw_), Some(mk)) = (zero_dn, mtp_w, mtp_k) {
            // The embedding's norm, `fc_embedding` back into `x` (the first injection's `y_prev`).
            d(mk.norm_e, vec![r(a.x), r(mw_.norm_e), r(a.xn)], 1);
            d(mk.fc.0, self.mvb(mw_.fc_e, &[r(a.xn), r(a.x)]), mk.fc.1);
        }
        // The output buffers in turn: the embedding is in `x`, the first block writes `y1`.
        let ys = [a.x, a4.y1];
        let mut cur = 0usize;
        // The MTP: no first block's init, the injection of `x` with logits of zero (`dn` zeroed).
        let mut first = !zero_dn;
        // The first injection's logits: zeros (2·σ(0) = 1: `x` added to each stream) under the MTP.
        let mut dn_next = if zero_dn { self.mtp.as_ref().map(|m| m.zeros).expect("the MTP's zeros") } else { a4.dn };
        // The tail of a mixer of the streams: `dn`, `u`, `up`, the block's input into `xn`.
        // `pf`: the matrix to prefetch beside `[down; inject]` and `up` (`q4.pf`), and which pairs (0 `qkv`, 1 `proj`).
        let pf_of = |wt: Buffer| -> Vec<Range> {
            let (_, qb, _) = self.copy_of(wt).expect("a Q4_0 copy");
            vec![r(qb), r(a.partial)]
        };
        let tail = |d: &mut dyn FnMut(usize, Vec<Range>, u32), m: &super::qwen4::HcW, last: bool, pf: Option<(usize, Buffer)>| {
            let (pipe, groups) = if last { k4.dn_last_o } else { k4.dn_o };
            let mut b = self.mvb(m.dn, &[r(a4.hn), r(a4.dn)]);
            // Bit 2 (`q4.dnact`): `[down; inject]` writes `u` too.
            if k4.up_fuse & 4 != 0 {
                b.push(r(a4.u));
            }
            match pf {
                Some((i, wt)) if k4.pf_dn[i] != usize::MAX => {
                    b.extend(pf_of(wt));
                    d(k4.pf_dn[i], b, groups + k4.pf_groups);
                }
                _ => d(pipe, b, groups),
            }
            let (up_pipe, up_groups) = k4.up_o;
            // `q4.upfuse`: bit 0, `up` reads `dn` and computes `hc_act`; bit 1, it writes `xn` (`hc_mix`) from `hn`.
            let up_in = if k4.up_fuse & 1 != 0 { a4.dn } else if k4.up_fuse & 4 != 0 { a4.u } else {
                d(k4.act, vec![r(a4.dn), r(a4.u)], lr.div_ceil(256));
                a4.u
            };
            if k4.up_fuse & 2 != 0 {
                let mut b = self.mvb(m.up, &[r(up_in), r(a.xn)]);
                b.push(r(a4.hn));
                match pf {
                    Some((i, wt)) if k4.pf_up[i] != usize::MAX => {
                        b.extend(pf_of(wt));
                        d(k4.pf_up[i], b, up_groups + k4.pf_groups);
                    }
                    _ => d(up_pipe, b, up_groups),
                }
            } else {
                d(up_pipe, self.mvb(m.up, &[r(up_in), r(a4.up)]), up_groups);
                d(k4.mix, vec![r(a4.up), r(a4.hn), r(a.xn)], h32.div_ceil(256));
            }
        };
        // The streams: in `hx`, or (`q4.preparts`) in `hx` or `hx2` in turn, `hc_pre_split` reading one and writing the other.
        let mut hcur = a4.hx;
        let inject = |d: &mut dyn FnMut(usize, Vec<Range>, u32), hcur: &mut Buffer, norm: Buffer, yp: Buffer, yc: Buffer, dn: Buffer| match k4.pre_split {
            (pipe, parts) if parts > 0 => {
                let out = if hcur.buf == a4.hx.buf { a4.hx2 } else { a4.hx };
                d(pipe, vec![r(*hcur), r(norm), r(a4.hn), r(yp), r(dn), r(yc), r(out)], hc * parts);
                *hcur = out;
            }
            _ => d(k4.pre_inj, vec![r(*hcur), r(norm), r(a4.hn), r(yp), r(dn), r(yc)], hc),
        };
        let layers: Vec<&Layer> = match (mtp, mtp_w) {
            (Some(_), Some(mw_)) => vec![&mw_.layer],
            _ => w.layers.iter().collect(),
        };
        for l in layers {
            let lq = l.q4.expect("Qwen4's layer");
            // ── the mixer ──
            let (yp, yc) = (ys[cur], ys[1 - cur]);
            match lq.ple {
                Some(p) => {
                    let only = if first { k4.pre_init } else { k4.pre_inj_only };
                    // The update alone (`pre_init` norms too, harmlessly: the PLE re-norms after).
                    d(only, vec![r(hcur), r(lq.attn.norm), r(a4.hn), r(yp), r(a4.dn), r(yc)], hc);
                    d(k4.mv_kv, self.mvb(p.kv, &[r(a4.ple_e), r(a4.kv)]), mvg((hc + 1) * h32));
                    d(k4.ple, vec![r(hcur), r(a4.kv), r(p.wk), r(p.wq), r(p.wc), r(p.conv_w), r(p.state)], hc);
                    d(k4.pre_keep, vec![r(hcur), r(lq.attn.norm), r(a4.hn), r(yp), r(a4.dn), r(yc)], hc);
                }
                None if first => d(k4.pre_init, vec![r(hcur), r(lq.attn.norm), r(a4.hn), r(yp), r(a4.dn), r(yc)], hc),
                None => {
                    inject(&mut d, &mut hcur, lq.attn.norm, yp, yc, dn_next);
                    dn_next = a4.dn;
                }
            }
            first = false;
            let pf = match l.mixer {
                Mixer::Attention { qkv, .. } => Some((0, qkv)),
                Mixer::Delta { proj, .. } => Some((1, proj)),
            };
            tail(&mut d, &lq.attn, false, pf);
            match l.mixer {
                Mixer::Attention { qkv, q_norm, k_norm, o, k_cache, v_cache } => {
                    let (qkv_p, qkv_g) = k4.xs.map_or((k.qkv, mvg(attn.qkv_width())), |x| x[3]);
                    if k4.pf_qkv != usize::MAX {
                        let mut b = self.mvb(qkv, &[r(a.xn), r(a.qkv)]);
                        b.extend(pf_of(o));
                        d(k4.pf_qkv, b, mvg(attn.qkv_width()) + k4.pf_groups);
                    } else {
                        d(qkv_p, self.mvb(qkv, &[r(a.xn), r(a.qkv)]), qkv_g);
                    }
                    d(k.rope, vec![r(a.state), r(a.qkv), r(q_norm), r(k_norm), r(w.cos), r(w.sin), r(k_cache), r(v_cache)], attn.heads + 2 * attn.kv_heads);
                    // Qwen4's QSA indexer: its projection, the compressed keys of the group the step completes and the raw key into
                    // the tail; past the dense positions the query, the scores, the selection, the gather, and the attention over
                    // the gathered rows (its own state: the count of positions seen).
                    let (mut st, mut kc, mut vc, mut sdpa) = (a.state, k_cache, v_cache, k.sdpa);
                    // The gathered rows' attention is always grouped (see `decode_sdpa(attn_g, …)`).
                    let mut gq_eff = self.tuning.sdpa_gq;
                    let mut direct: Option<(usize, usize, Buffer)> = None;
                    if let Some((qs, ql)) = self.qsa.as_ref().and_then(|qs| qs.layers.get(&k_cache.buf).map(|ql| (qs, ql))) {
                        // The row's `qk` (its own under the MTP's verification) ; `keys` and `tail` touch different slots of the
                        // tail at one row, so no barrier between them (the verification keeps the rows' order over the pair).
                        let a4q = a.q4.expect("Qwen4's activations");
                        d(qs.mv_qk.0, self.mvb(ql.qk, &[r(a.xn), r(a4q.iqk)]), qs.mv_qk.1);
                        d(qs.keys | FREE, vec![r(a.state), r(a4q.iqk), r(ql.kn), r(w.cos), r(w.sin), r(ql.tail), r(ql.ck)], 1);
                        d(qs.tail, vec![r(a.state), r(a4q.iqk), r(ql.tail)], 1);
                        if sparse {
                            d(qs.query, vec![r(a.state), r(a4q.iqk), r(ql.qn), r(w.cos), r(w.sin), r(qs.iq)], qs.shape.nq);
                            d(qs.score, vec![r(a.state), r(qs.iq), r(ql.ck), r(qs.scores)], qs.groups_max.div_ceil(256));
                            d(qs.select, vec![r(a.state), r(qs.scores), r(qs.sel), r(qs.state_g)], 1);
                            if qs.sdpa_sel.is_none() {
                                d(qs.gather, vec![r(qs.state_g), r(qs.sel), r(k_cache), r(v_cache), r(qs.kg), r(qs.vg)], qs.seen);
                                (st, kc, vc) = (qs.state_g, qs.kg, qs.vg);
                            } else {
                                st = qs.state_g;
                                direct = Some((qs.sdpa_sel.unwrap(), qs.sdpa.1.expect("the split attention's combine"), qs.sel));
                            }
                            sdpa = qs.sdpa;
                            gq_eff = self.tuning.sdpa_gq.max(1);
                        }
                    }
                    let (a_state, k_cache, v_cache) = (st, kc, vc);
                    if let Some((p, c, sel)) = direct {
                        d(p, vec![r(a_state), r(a.qkv), r(k_cache), r(v_cache), r(a.scores), r(a.sdpa_partial), r(k_cache), r(v_cache), r(sel)], attn.heads / self.tuning.sdpa_gq * self.tuning.sdpa_split);
                        d(c, vec![r(a.qkv), r(a.sdpa_partial), r(a.attn_out)], attn.heads);
                    } else {
                    match sdpa {
                        (p, None) => d(p, vec![r(a_state), r(a.qkv), r(k_cache), r(v_cache), r(a.scores), r(a.attn_out)], attn.heads),
                        (p, Some(c)) if gq_eff > 0 => {
                            d(p, vec![r(a_state), r(a.qkv), r(k_cache), r(v_cache), r(a.scores), r(a.sdpa_partial), r(k_cache), r(v_cache)], attn.heads / gq_eff * self.tuning.sdpa_split);
                            d(c, vec![r(a.qkv), r(a.sdpa_partial), r(a.attn_out)], attn.heads);
                        }
                        (p, Some(c)) => {
                            d(p, vec![r(a_state), r(a.qkv), r(k_cache), r(v_cache), r(a.scores), r(a.sdpa_partial)], attn.heads * self.tuning.sdpa_split);
                            d(c, vec![r(a.qkv), r(a.sdpa_partial), r(a.attn_out)], attn.heads);
                        }
                    }
                    }
                    let (o_p, o_g) = k4.xs.map_or((k.o, mvg(h32)), |x| x[0]);
                    d(o_p, self.mvb(o, &[r(a.attn_out), r(yc)]), o_g);
                }
                Mixer::Delta { proj: pw, conv_w, a_log, dt_bias, norm, out, conv_state, rec_state, ab, .. } => {
                    let [p_proj, p_conv, p_l2, p_rec, p_gn, p_out] = k.delta.expect("DeltaNet pipelines");
                    let (p_proj, proj_g) = k4.xs.map_or((p_proj, mvg(delta.proj_width())), |x| x[2]);
                    let (p_out, out_g) = k4.xs.map_or((p_out, mvg(h32)), |x| x[1]);
                    if k4.pf_proj != usize::MAX {
                        let mut b = self.mvb(pw, &[r(a.xn), r(a.proj)]);
                        b.extend(pf_of(out));
                        d(k4.pf_proj, b, mvg(delta.proj_width()) + k4.pf_groups);
                    } else {
                        d(p_proj, self.mvb(pw, &[r(a.xn), r(a.proj)]), proj_g);
                    }
                    if let Some(abw) = ab {
                        let (nab, ab_at) = (2 * delta.v_heads, delta.a_at() as u64 * ACT_BYTES as u64);
                        let cols = Range::part(a.proj, ab_at, nab as u64 * ACT_BYTES as u64);
                        d(k.ab.expect("a·b"), self.mvb(abw, &[r(a.xn), cols]), mvg(nab));
                    }
                    let rec_groups = if self.tuning.rec_slices == 0 { delta.v_heads } else { delta.v_heads * delta.v_dim / self.tuning.rec_cols };
                    if k4.dn_cl != usize::MAX {
                        d(k4.dn_cl, vec![r(a.proj), r(conv_state), r(conv_w), r(a_log), r(dt_bias), r(a.gates)], 2 * delta.k_heads + delta.v_heads + 1);
                    } else {
                        d(p_conv, vec![r(a.proj), r(conv_state), r(conv_w)], delta.conv_dim().div_ceil(256));
                        d(p_l2, vec![r(a.proj), r(a_log), r(dt_bias), r(a.gates)], 2 * delta.k_heads + 1);
                    }
                    d(p_rec, vec![r(a.proj), r(a.gates), r(rec_state), r(a.dn_out)], rec_groups);
                    if k4.dn_outn.0 != usize::MAX {
                        d(k4.dn_outn.0, self.mvb(out, &[r(a.dn_out), r(yc), r(norm), r(a.proj)]), k4.dn_outn.1);
                    } else {
                        d(p_gn, vec![r(a.dn_out), r(a.proj), r(norm), r(a.dn_y)], delta.v_heads);
                        d(p_out, self.mvb(out, &[r(a.dn_y), r(yc)]), out_g);
                    }
                }
            }
            cur = 1 - cur;
            // ── the MLP ──
            let (yp, yc) = (ys[cur], ys[1 - cur]);
            inject(&mut d, &mut hcur, lq.mlp.norm, yp, yc, a4.dn);
            tail(&mut d, &lq.mlp, false, None);
            let (m, km, am, mc) = (l.moe.expect("Qwen4's experts"), k.moe.as_ref().expect("MoE pipelines"), a.moe.as_ref().expect("MoE buffers"), self.config.moe.expect("moe"));
            let (e, kk, mi) = (mc.num_experts as u32, mc.top_k as u32, mc.inter as u32);
            let [(gu_pipe, gu_g), (dn_pipe, dn_g), (sd_pipe, sd_g)] = km.opt.unwrap_or([(km.gate_up, mvg(2 * mi)), (km.down, mvg(h32)), (km.shared_down, mvg(h32))]);
            let sh_in = if km.sd_fuse { a.gu } else { a.h };
            let (sgu_p, sgu_g) = k4.xs.map_or((k.gate_up, mvg(2 * i32_)), |x| x[4]);
            // `q4.glu`: gate·up writes the SwiGLU (`h`, the experts' `eh`).
            let glu_s = k4.glu_s.0 != usize::MAX;
            let (sgu_p, sgu_g, sgu_out) = if glu_s { (k4.glu_s.0, k4.glu_s.1, a.h) } else { (sgu_p, sgu_g, a.gu) };
            let glu_e = k4.glu_e.0 != usize::MAX;
            let (gu_pipe, gu_g) = if glu_e { k4.glu_e } else { (gu_pipe, gu_g) };
            let mut gu = self.mvb(m.gate_up, &[r(a.xn), r(if glu_e { a4.eh } else { am.egu })]);
            gu.push(r(am.route));
            if self.tuning.q4_overlap != 0 {
                // The shared expert's chain beside the route's: each pair touches disjoint memory, one barrier after it.
                let rg = kn::matvec_groups(e, mw, self.tuning.matvec_rows);
                if k4.pair_a != usize::MAX {
                    let mut v = vec![r(m.router), r(a.xn), r(am.scores)];
                    v.extend(self.mvb(l.gate_up, &[r(a.xn), r(sgu_out)]));
                    d(k4.pair_a, v, rg + sgu_g);
                } else {
                    d(km.router | FREE, vec![r(m.router), r(a.xn), r(am.scores)], rg);
                    d(sgu_p, self.mvb(l.gate_up, &[r(a.xn), r(sgu_out)]), sgu_g);
                }
                if km.sd_fuse || glu_s {
                    d(km.route, vec![r(am.scores), r(am.route)], 1);
                } else {
                    d(km.route | FREE, vec![r(am.scores), r(am.route)], 1);
                    d(k.swiglu, vec![r(a.gu), r(a.h)], i32_.div_ceil(256));
                }
                if k4.pair_b != usize::MAX {
                    let mut v = gu;
                    v.extend(self.mvb(l.down, &[r(sh_in), r(am.sout)]));
                    d(k4.pair_b, v, kk * gu_g + sd_g);
                } else {
                    d(gu_pipe | FREE, gu, kk * gu_g);
                    d(sd_pipe, self.mvb(l.down, &[r(sh_in), r(am.sout)]), sd_g);
                }
            } else {
                d(sgu_p, self.mvb(l.gate_up, &[r(a.xn), r(sgu_out)]), sgu_g);
                if !km.sd_fuse && !glu_s {
                    d(k.swiglu, vec![r(a.gu), r(a.h)], i32_.div_ceil(256));
                }
                d(sd_pipe, self.mvb(l.down, &[r(sh_in), r(am.sout)]), sd_g);
                d(km.router, vec![r(m.router), r(a.xn), r(am.scores)], kn::matvec_groups(e, mw, self.tuning.matvec_rows));
                d(km.route, vec![r(am.scores), r(am.route)], 1);
                d(gu_pipe, gu, kk * gu_g);
            }
            let ein = match km.ed_swiglu {
                Some(_) if glu_e => a4.eh,
                Some(p) => {
                    d(p, vec![r(am.egu), r(a4.eh)], (kk * mi).div_ceil(256));
                    a4.eh
                }
                None => am.egu,
            };
            let mut dn = self.mvb(m.down, &[r(ein), r(am.ey)]);
            dn.push(r(am.route));
            d(dn_pipe, dn, kk * dn_g);
            match km.out_fused {
                Some((pipe, parts)) => d(pipe, vec![r(a.xn), r(m.shared_gate), r(am.ey), r(am.route), r(am.sout), r(yc)], parts),
                None => {
                    d(km.combine, vec![r(am.ey), r(am.route), r(am.esum)], h32.div_ceil(256));
                    d(km.out, vec![r(a.xn), r(m.shared_gate), r(am.esum), r(am.sout), r(yc)], 1);
                }
            }
            cur = 1 - cur;
        }
        // The model's last mixer of the streams (the MTP's under the MTP): the last MLP's output injected, the head's input into `xn`.
        let hm = match (mtp, mtp_w) {
            (Some(_), Some(mw_)) => mw_.mixer,
            _ => w.hc_mixer.expect("Qwen4's last mixer"),
        };
        let (yp, yc) = (ys[cur], ys[1 - cur]);
        inject(&mut d, &mut hcur, hm.norm, yp, yc, a4.dn);
        let streams = hcur;
        tail(&mut d, &hm, true, None);
        match (mtp, mtp_k) {
            (Some(_), Some(mk)) => {
                // The head over the first `mtp.vocab` rows of the Q4_0 copy (rows, then their scales).
                let (_, qb, so) = self.copy_of(w.lm_head).expect("the head's Q4_0 copy");
                let (nm, hb) = (mk.vocab as u64, h32 as u64);
                d(mk.head.0, vec![Range::part(qb, 0, nm * hb / 2), r(a.xn), r(a.logits), Range::part(qb, so, nm * hb / 32 * 2)], mk.head.1);
                d(mk.arg1, vec![r(a.logits), r(a.partial)], kn::argmax_groups(mk.vocab));
                d(mk.arg2, vec![r(a.partial), r(a.state)], 1);
            }
            _ => {
                d(k.head, self.mvb(w.lm_head, &[r(a.xn), r(a.logits)]), mvg(vocab));
                d(k.arg1, vec![r(a.logits), r(a.partial)], kn::argmax_groups(vocab));
                d(k.arg2, vec![r(a.partial), r(a.state)], 1);
            }
        }
        ops.push(if row { Op::RowOut { state: a.state, io: a.io, logits: a.logits, logits_host: a.logits_host } } else { Op::CopyOut });
        (ops, streams)
    }

    /// The operations of a prefill block of `m` rows; the head runs on the last
    /// row only, with the decode's kernels.
    fn prefill_ops(&self, m: u32, last: bool) -> Vec<Op> {
        let (w, a, k, kp, attn, delta) = (&self.w, &self.a, &self.kd, self.kp.as_ref().expect("prefill pipelines"), self.attn, self.delta);
        let (h32, i32_) = (self.config.hidden_size as u32, self.config.intermediate_size as u32);
        let vocab = self.config.vocab_size as u32;
        let mw = self.tuning.matvec_wave;
        let r = Range::whole;
        let gg = |kdim: u32, n: u32| if self.tuning.gemm >= 1 { pf::gemm_coop_groups(m, n, self.tuning.coop_for(kdim, n)) } else { pf::gemm_simt_groups(m, n) };
        // The bindings of a GEMM: the staged cooperative-matrix kernel reads X and
        // W a second time as `uvec4`.
        // The staged kernel of a shape `(K, N)` (its tile, `gemm.shapes`) reads
        // X and W a second time as `uvec4`.
        let staged = |kdim: u32, n: u32| self.tuning.gemm >= 1 && self.tuning.coop_for(kdim, n).stage > 0;
        let gr = |kdim: u32, n: u32, st: Buffer, wt: Buffer, x: Buffer, y: Buffer| {
            let mut v = vec![r(st), r(wt), r(x), r(y)];
            if staged(kdim, n) {
                v.extend([r(x), r(wt)]);
            }
            v
        };
        // A projection: its quantised GEMM (the input's rows quantised, then the int8 GEMM against the copy of `wt`, the
        // 16-bit weight that keys it) when the load mounted one, else the 16-bit GEMM `pipe` over `wp` (`wt` or its packed copy).
        let big = m >= 1024;
        #[allow(clippy::too_many_arguments)]
        // `HERBERT_VK_ROWMV=1` (Qwen4, a check): every projection of the block as the decode's matvec on each row, the block
        // then computing as the token-by-token decode does but for its attention, recurrence and conv (no int8 activations).
        // `HERBERT_VK_ROWMV=q4`: only the mixers' of the streams and the PLE's; `=base`: only the others (and the router).
        let rowmv_mode = if self.config.qwen4.is_some() { std::env::var("HERBERT_VK_ROWMV").ok() } else { None };
        let rowmv = rowmv_mode.is_some();
        let q4_shape = |kdim: u32, n: u32| {
            self.config.qwen4.as_ref().is_some_and(|q| {
                let (hh, h) = ((q.hc * self.config.hidden_size) as u32, h32);
                (kdim, n) == (hh, q.dn_rows() as u32) || (kdim, n) == (q.lowrank as u32, hh) || (kdim, n) == (q.ple_dim as u32, hh + h)
            })
        };
        let rowmv_for = |kdim: u32, n: u32| match rowmv_mode.as_deref() {
            None => false,
            Some("q4") => q4_shape(kdim, n),
            Some("base") => !q4_shape(kdim, n),
            Some(_) => true,
        };
        let mv_of = |kdim: u32, n: u32, out: Out| -> Option<(usize, u32)> {
            let (h, i) = (h32, i32_);
            let q = self.config.qwen4.as_ref()?;
            let k4 = k.q4?;
            let (hh, lr, dr) = ((q.hc as u32) * h, q.lowrank as u32, q.dn_rows() as u32);
            let dk = k.delta;
            Some(match (kdim, n, out) {
                (kd, nn, Out::Bf16) if kd == h && nn == attn.qkv_width() => (k.qkv, nn),
                (kd, nn, Out::Residual) if kd == attn.out_width() && nn == h => (k.o, nn),
                (kd, nn, o) if kd == h && nn == delta.proj_width() && o == ACT_OUT => (dk?[0], nn),
                (kd, nn, Out::Residual) if kd == delta.value() && nn == h => (dk?[5], nn),
                (kd, nn, Out::Bf16) if kd == h && nn == 2 * i => (k.gate_up, nn),
                (kd, nn, Out::Bf16) if kd == i && nn == h => (k.moe.as_ref()?.shared_down, nn),
                (kd, nn, Out::Bf16) if kd == hh && nn == dr => (k4.mv_dn, lr + q.hc as u32),
                (kd, nn, Out::Bf16) if kd == lr && nn == hh => (k4.mv_up, nn),
                (kd, nn, Out::Bf16) if kd == q.ple_dim as u32 && nn == hh + h => (k4.mv_kv, nn),
                _ => return None,
            })
        };
        let proj = |pipe: usize, kdim: u32, n: u32, out: Out, wt: Buffer, wp: Buffer, x: Buffer, y: Buffer| -> Vec<(usize, Vec<Range>, u32)> {
            if rowmv_for(kdim, n) {
                let (mvp, rows_out) = mv_of(kdim, n, out).unwrap_or_else(|| panic!("HERBERT_VK_ROWMV: no decode matvec for {kdim} x {n}"));
                let ob = if out == ACT_OUT && out != Out::Bf16 { ACT_BYTES as u64 } else { 2 };
                return (0..m as u64)
                    .map(|row| (mvp, self.mvb(wt, &[Range::part(x, row * kdim as u64 * 2, kdim as u64 * 2), Range::part(y, row * n as u64 * ob, n as u64 * ob)]), kn::matvec_groups(rows_out, mw, self.qrows)))
                    .collect();
            }
            if let Some(&reconstructed) = self.w.expanded.get(&wt.buf) {
                return vec![(pipe,gr(kdim,n,a.state,reconstructed,x,y),gg(kdim,n))];
            }
            let copy = self.copy_of(wt);
            // P1: a block of at most `prefill.smallm` rows on the small tile (`gemm.coopq4ts`) when it takes the shape.
            let small = self.tuning.prefill_small_m != 0 && m <= self.tuning.prefill_small_m;
            // P1(c): or over S slices of K (`gemm.coopq4ks`), the partials summed in order after.
            if let (true, Some((f, qb, so)), Some((_, (g, red, bm, bn, s))), Some(pk)) = (small, copy, kp.cq_split.iter().find(|e| e.0 == (kdim, n, out)), kp.split_pk) {
                if f >= 3 && !self.staged.contains_key(&wt.buf) {
                    return vec![
                        (*g, vec![r(a.state), Range::part(qb, 0, so), r(x), r(pk), Range::part(qb, so, qb.size - so)], s * m.div_ceil(*bm) * (n / bn)),
                        (*red, vec![r(a.state), r(pk), r(y)], (m * n / 8).div_ceil(256)),
                    ];
                }
            }
            let cq = small.then(|| kp.cq_small.iter().find(|e| e.0 == (kdim, n, out))).flatten().or_else(|| kp.cq.iter().find(|e| e.0 == (kdim, n, out)));
            if let (Some((f, qb, so)), Some((_, (cp, bm, bn)))) = (copy, cq) {
                if f >= 3 && !self.staged.contains_key(&wt.buf) {
                    return vec![(*cp, vec![r(a.state), Range::part(qb, 0, so), r(x), r(y), Range::part(qb, so, qb.size - so)], m.div_ceil(*bm) * (n / bn))];
                }
            }
            if let (Some((f, qb, so)), Some(e)) = (copy, kp.qt.iter().filter(|e| (e.0 .0, e.0 .1, e.0 .3) == (kdim, n, out) && e.0 .2 <= m).max_by_key(|e| e.0 .2)) {
                if f >= 3 && !self.staged.contains_key(&wt.buf) {
                    let (_, g, mem) = e;
                    let t = self.w.q4t.get(&wt.buf).copied();
                    let (wb, wo) = if mem.w { t.expect("the weights by tiles") } else { (qb, so) };
                    let (sb, sbo) = if mem.s { t.expect("the scales by tiles") } else { (qb, so) };
                    return vec![
                        (g.quant, vec![r(x), r(a.xq), r(a.xs)], m),
                        (g.gemm, vec![r(a.state), Range::part(wb, 0, wo), r(a.xq), r(y), r(a.xs), Range::part(sb, sbo, sb.size - sbo)], pf::gemm_u8_groups(m, n, g.bm, g.bn)),
                    ];
                }
            }
            // The GEMMs are keyed by format class: 3 for every Q4_0 mode (the matvec's 3..=5 differ only in how it widens nibbles).
            match copy.and_then(|(f, _, _)| kp.q.iter().find(|e| e.0 == (kdim, n, big, f.min(3), out))) {
                Some(&(_, g)) => {
                    let (_, qb, so) = copy.expect("copy");
                    // A host layer's copy staged in the device slot (`weights.host_stage=1`).
                    let (wb, wo) = match (self.slot, self.staged.get(&wt.buf)) {
                        (Some(slot), Some(&off)) => (slot, off),
                        _ => (qb, 0),
                    };
                    vec![
                        (g.quant, vec![r(x), r(a.xq), r(a.xs)], m),
                        (g.gemm, vec![r(a.state), Range::part(wb, wo, so), r(a.xq), r(y), r(a.xs), Range::part(wb, wo + so, qb.size - so)], pf::gemm_u8_groups(m, n, g.bm, g.bn)),
                    ]
                }
                None => vec![(pipe, gr(kdim, n, a.state, wp, x, y), gg(kdim, n))],
            }
        };
        let mut ops = vec![Op::CopyIn { tokens: m }];
        // `d(SPLIT, ..)` ends a submission; `d(STAGE, .., layer)` copies a host layer's matrices into the device slot.
        const SPLIT: usize = usize::MAX;
        const STAGE: usize = usize::MAX - 1;
        const PF_FREE: usize = 1 << 40;
        let mut d = |pipe: usize, ranges: Vec<Range>, groups: u32| {
            ops.push(match pipe {
                SPLIT => Op::Split,
                STAGE => {
                    let slot = self.slot.expect("the host slot");
                    Op::Stage { copies: self.stage_ops[groups as usize].iter().map(|&(src, off)| (src.buf, slot.buf, vk::BufferCopy { src_offset: 0, dst_offset: off, size: src.size })).collect() }
                }
                // `pipe | PF_FREE`: no barrier after (dispatches over disjoint memory, side by side).
                p if p & PF_FREE != 0 && p != SPLIT && p != STAGE => Op::Free { pipe: p & !PF_FREE, ranges, groups },
                _ => Op::Dispatch { pipe, ranges, groups },
            })
        };
        let mtp_mode = self.mtp_block_mode;
        if mtp_mode {
            // Qwen4's MTP over the block's rows: each row's streams `H` (the MTP's `hb`, f32 `[m][hc·h]`) normed over their
            // 8 192 values, `fc_hidden` on each stream (a GEMM of `hc·m` rows, its own state) into the f32 streams; the
            // embedding normed, `fc_embedding` into `x` (the first injection's, with logits of zero).
            let (mt, mw_, mk) = (self.mtp.as_ref().expect("mtp"), self.mtp_w.as_ref().expect("mtp"), self.mtp_k.expect("mtp"));
            let a4 = a.q4.expect("Qwen4's activations");
            let hc = self.config.qwen4.as_ref().map_or(1, |q| q.hc as u32);
            d(mk.norm_rows, vec![r(mt.hb), r(mw_.norm_h), r(a4.hn), r(a.x), r(a4.dn), r(a4.up)], m);
            let gemm = |out: Out| kp.cq.iter().find(|e| e.0 == (h32, h32, out)).map(|e| e.1).expect("the MTP's GEMMs");
            let (cp, bm, bn) = gemm(Out::F32);
            let (_, qb, so) = self.copy_of(mw_.fc_h).expect("fc_hidden's copy");
            d(cp, vec![r(mt.st4), Range::part(qb, 0, so), r(a4.hn), r(a4.hx), Range::part(qb, so, qb.size - so)], (hc * m).div_ceil(bm) * (h32 / bn));
            if self.embed_q {
                let (_, qe, se) = self.copy_of(w.embed).expect("the embedding's copy");
                d(kp.embed, vec![r(a.state), r(a.tokens), Range::part(qe, 0, se), r(a.x), Range::part(qe, se, qe.size - se)], (m * h32).div_ceil(256));
            } else {
                d(kp.embed, vec![r(a.state), r(a.tokens), r(w.embed), r(a.x)], (m * h32 / 2).div_ceil(256));
            }
            d(kp.norm, vec![r(a.x), r(mw_.norm_e), r(a.xn)], m);
            let (cp, bm, bn) = gemm(Out::Bf16);
            let (_, qb, so) = self.copy_of(mw_.fc_e).expect("fc_embedding's copy");
            d(cp, vec![r(a.state), Range::part(qb, 0, so), r(a.xn), r(a.x), Range::part(qb, so, qb.size - so)], m.div_ceil(bm) * (h32 / bn));
        } else if let Some((pipe, table)) = self.media {
            // An image's soft tokens: the block's tokens are rows of their table.
            d(pipe, vec![r(a.state), r(a.tokens), r(table), r(a.x)], (m * h32 / 2).div_ceil(256));
        } else if self.embed_q {
            let (_, qb, so) = self.copy_of(w.embed).expect("the embedding's copy");
            d(kp.embed, vec![r(a.state), r(a.tokens), Range::part(qb, 0, so), r(a.x), Range::part(qb, so, qb.size - so)], (m * h32).div_ceil(256));
        } else {
            d(kp.embed, vec![r(a.state), r(a.tokens), r(w.embed), r(a.x)], (m * h32 / 2).div_ceil(256));
        }
        let cols = if self.tuning.rec_chunk >= 1 && self.tuning.rec_pslices > 0 {
            self.tuning.rec_pcols
        } else if self.tuning.rec_slices == 0 {
            32
        } else {
            self.tuning.rec_cols
        };
        let split = self.tuning.prefill_split as usize;
        // Qwen4 (`vk::qwen4`, as `decode_ops_qwen4` row by row): no norms; before the mixer and the MLP, the gated mixer of the
        // streams makes the block's input `xn`; the mixer adds its output into `y1`, the MLP into `x` (zeroed by the mixers of
        // the streams), which the next mixer of the streams injects.
        let q4 = self.config.qwen4.as_ref().map(|q| (q, kp.q4.expect("Qwen4's prefill pipelines"), a.q4.expect("Qwen4's activations")));
        let q4_tail = |d: &mut dyn FnMut(usize, Vec<Range>, u32), hw: &super::qwen4::HcW| {
            let (q, p4, a4) = q4.expect("qwen4");
            let (hc, lr, dr) = (q.hc as u32, q.lowrank as u32, q.dn_rows() as u32);
            let hh = hc * h32;
            match (p4.dn_splitk, self.copy_of(hw.dn), rowmv) {
                (Some((usize::MAX, gemm, reduce, bm, bn, s)), Some((f, qb, so)), false) if f >= 3 => {
                    d(gemm, vec![r(a.state), Range::part(qb, 0, so), r(a4.hn), r(a4.pk), Range::part(qb, so, qb.size - so)], s * m.div_ceil(bm) * (dr / bn));
                    d(reduce, vec![r(a.state), r(a4.pk), r(a4.dn)], (m * dr / 8).div_ceil(256));
                }
                (Some((quant, gemm, reduce, bm, bn, s)), Some((f, qb, so)), false) if f >= 3 => {
                    d(quant, vec![r(a4.hn), r(a.xq), r(a.xs)], m);
                    d(gemm, vec![r(a.state), Range::part(qb, 0, so), r(a.xq), r(a4.pk), r(a.xs), Range::part(qb, so, qb.size - so)], s * pf::gemm_u8_groups(m, dr, bm, bn));
                    d(reduce, vec![r(a.state), r(a4.pk), r(a4.dn)], (m * dr / 8).div_ceil(256));
                }
                _ => {
                    for (p, rr, g) in proj(p4.gemm_dn, hh, dr, Out::Bf16, hw.dn, hw.dn, a4.hn, a4.dn) {
                        d(p, rr, g);
                    }
                }
            }
            d(p4.act, vec![r(a4.dn), r(a4.u)], m * lr.div_ceil(256));
            for (p, rr, g) in proj(p4.gemm_up, lr, hh, Out::Bf16, hw.up, hw.up, a4.u, a4.up) {
                d(p, rr, g);
            }
            d(p4.mix, vec![r(a4.up), r(a4.hn), r(a.xn)], m * h32.div_ceil(256));
        };
        // Where the mixer and the MLP add their outputs.
        let (res_mix, res_mlp) = match q4 {
            Some((_, _, a4)) => (a4.y1, a.x),
            None => (a.x, a.x),
        };
        let inspect = q4.is_some() && self.pos == 0 && m == 256 && !mtp_mode
            && std::env::var_os("Q4_LAYER_DIR").is_some();
        let layers: Vec<&Layer> = if mtp_mode { vec![&self.mtp_w.as_ref().expect("mtp").layer] } else { w.layers.iter().collect() };
        for (li, l) in layers.into_iter().enumerate() {
            if split > 0 && li > 0 && li % split == 0 {
                d(SPLIT, Vec::new(), 0);
            }
            if self.slot.is_some() && !self.stage_ops[li].is_empty() {
                d(STAGE, Vec::new(), li as u32);
            }
            if let Some((q, p4, a4)) = q4 {
                let lq = l.q4.expect("Qwen4's layer");
                let (hc, hh) = (q.hc as u32, q.hc as u32 * h32);
                let pre = |norm: Buffer| vec![r(a4.hx), r(norm), r(a4.hn), r(a.x), r(a4.dn), r(a4.y1)];
                match lq.ple {
                    Some(pw) => {
                        // The update alone (`pre_init` norms too, harmlessly), the PLE, the norm.
                        d(if li == 0 { p4.pre_init } else { p4.pre_inj_only }, pre(lq.attn.norm), m * hc);
                        if inspect && li > 0 { d(SPLIT, Vec::new(), 0); }
                        for (p, rr, g) in proj(p4.gemm_kv, q.ple_dim as u32, hh + h32, Out::Bf16, pw.kv, pw.kv, a4.ple_e, a4.kv) {
                            d(p, rr, g);
                        }
                        d(p4.ple_gate, vec![r(a4.hx), r(a4.kv), r(pw.wk), r(pw.wq), r(pw.wc), r(a4.gv), r(a4.gvn)], m * hc);
                        d(p4.ple_conv, vec![r(a.state), r(a4.hx), r(a4.gv), r(a4.gvn), r(pw.conv_w), r(pw.state)], hh.div_ceil(256));
                        d(p4.pre_keep, pre(lq.attn.norm), m * hc);
                    }
                    None if mtp_mode => {
                        let z = self.mtp.as_ref().expect("mtp").zrows;
                        d(p4.pre_inj, vec![r(a4.hx), r(lq.attn.norm), r(a4.hn), r(a.x), r(z), r(a4.y1)], m * hc);
                    }
                    None => d(if li == 0 { p4.pre_init } else { p4.pre_inj }, pre(lq.attn.norm), m * hc),
                }
                if inspect && li > 0 && lq.ple.is_none() { d(SPLIT, Vec::new(), 0); }
                q4_tail(&mut d, &lq.attn);
            } else {
                d(kp.norm, vec![r(a.x), r(l.input_norm), r(a.xn)], m);
            }
            // The prefill's packed copy of a weight when the loader made one.
            let pk = |i: usize, w: Buffer| l.packed.map_or(w, |p| p[i]);
            match l.mixer {
                Mixer::Attention { qkv, q_norm, k_norm, o, k_cache, v_cache } => {
                    for (p, rr, g) in proj(kp.qkv, h32, attn.qkv_width(), Out::Bf16, qkv, pk(2, qkv), a.xn, a.qkv) {
                        d(p, rr, g);
                    }
                    // Qwen4's QSA indexer over the block's rows (all before the dense positions' end): its projection, the
                    // compressed keys of the groups the block completes, the raw keys of its incomplete group into the tail.
                    if let Some((qs, ql)) = self.qsa.as_ref().and_then(|qs| qs.layers.get(&k_cache.buf).map(|ql| (qs, ql))) {
                        let a4q = a.q4.expect("Qwen4's activations");
                        let iw = qs.shape.qk_width();
                        match (qs.gemm_qk, self.copy_of(ql.qk)) {
                            (Some((gp, bm, bn)), Some((f, qb, so))) if f >= 3 => {
                                d(gp, vec![r(a.state), Range::part(qb, 0, so), r(a.xn), r(a4q.iqk), Range::part(qb, so, qb.size - so)], m.div_ceil(bm) * (iw / bn));
                            }
                            _ => {
                                for row in 0..m as u64 {
                                    d(qs.mv_qk.0, self.mvb(ql.qk, &[Range::part(a.xn, row * h32 as u64 * 2, h32 as u64 * 2), Range::part(a4q.iqk, row * iw as u64 * 2, iw as u64 * 2)]), qs.mv_qk.1);
                                }
                            }
                        }
                        d(qs.keys, vec![r(a.state), r(a4q.iqk), r(ql.kn), r(w.cos), r(w.sin), r(ql.tail), r(ql.ck)], m / qs.shape.compress + 1);
                        d(qs.tail, vec![r(a.state), r(a4q.iqk), r(ql.tail)], 1);
                    }
                    let seg = self.seg_lens.as_ref().and(self.seg);
                    if let Some((rope_seg, sdpa_seg, sb)) = seg {
                        d(rope_seg, vec![r(a.state), r(a.qkv), r(q_norm), r(k_norm), r(w.cos), r(w.sin), r(k_cache), r(v_cache), r(sb)], m * (attn.heads + 2 * attn.kv_heads));
                        d(sdpa_seg, vec![r(a.state), r(a.qkv), r(k_cache), r(v_cache), r(a.attn_out), r(sb)], super::fatc::groups(attn, m, self.tuning.sdpa_qt, super::fatc::wave(&self.gpu) / 2));
                    } else {
                    // LFM3's sliding layers: their RoPE table.
                    let (cos, sin) = if l.sliding { (w.cos_l, w.sin_l) } else { (w.cos, w.sin) };
                    d(
                        if l.no_rope { kp.rope_nope.expect("the RoPE kernel without rotation") } else { kp.rope },
                        vec![r(a.state), r(a.qkv), r(q_norm), r(k_norm), r(cos), r(sin), r(k_cache), r(v_cache)],
                        m * (attn.heads + 2 * attn.kv_heads),
                    );
                    }
                    // The MTP's block: its K/V written, nothing after.
                    if mtp_mode {
                        continue;
                    }
                    let qsa_rows = if self.sparse_block { self.qsa.as_ref().and_then(|qs| qs.layers.get(&k_cache.buf).map(|ql| (qs, ql))) } else { None };
                    if let Some((qs, ql)) = qsa_rows {
                        let a4q = a.q4.expect("Qwen4's activations");
                        // Past the dense positions: each row its query, scores, selection, gathered rows and the decode's attention
                        // over them (the rows' own states), the rows in order.
                        let iw = qs.shape.qk_width() as u64;
                        let (qw, ow) = (attn.qkv_width() as u64 * 2, attn.out_width() as u64 * 2);
                        d(qs.rows_state, vec![r(a.state), r(qs.rstate)], m.div_ceil(256));
                        let qb = &qs.batch;
                        let (nq, hd, seen) = (qs.shape.nq as u64, qs.shape.hd as u64, qs.seen as u64);
                        let kvb = attn.kv_heads as u64 * seen * attn.head_dim as u64 * 2;
                        let mut c0 = 0u64;
                        while c0 < m as u64 {
                            let n = (qb.rows as u64).min(m as u64 - c0);
                            let st = Range::part(qs.rstate, c0 * 16, n * 16);
                            let qkr = Range::part(a4q.iqk, c0 * iw * 2, n * iw * 2);
                            d(qb.query, vec![st, qkr, r(ql.qn), r(w.cos), r(w.sin), r(qb.iq)], n as u32 * qs.shape.nq);
                            d(qb.score, vec![st, r(qb.iq), r(ql.ck), r(qb.scores)], n as u32 * qs.groups_max.div_ceil(256));
                            d(qb.select, vec![st, r(qb.scores), r(qb.sel), r(qb.state_g)], n as u32);
                            // `qsa.direct`: each row's selection bound at its offset (`seen + 16` u32 apart), if the device allows it.
                            let direct_rows = qs.sdpa_sel.filter(|_| ((seen + 16) * 4).is_multiple_of(self.gpu.props.limits.min_storage_buffer_offset_alignment.max(1)));
                            if qs.sdpa_sel.is_none() || (direct_rows.is_none() && qb.fused.is_none()) {
                                d(qb.gather, vec![r(qb.state_g), r(qb.sel), r(k_cache), r(v_cache), r(qb.kg), r(qb.vg)], n as u32 * qs.seen);
                            }
                            let _ = (nq, hd);
                            // The rows' attentions side by side (each its scratch), one barrier after the last; then their combines.
                            let (scb, pb) = (qsa_sc_bytes(attn, qs.seen, self.tuning.sdpa_split.max(1)), qsa_part_bytes(attn, self.tuning.sdpa_split.max(1)));
                            if let Some((p, c)) = qb.fused {
                                // `qsa.fuse`: the batch's attentions in one dispatch, their combines in another.
                                let qkv_r = Range::part(a.qkv, c0 * qw, n * qw);
                                let out_r = Range::part(a.attn_out, c0 * ow, n * ow);
                                let (kk, vv) = if qs.sdpa_sel.is_some() { (r(k_cache), r(v_cache)) } else { (r(qb.kg), r(qb.vg)) };
                                let mut b = vec![r(qb.state_g), qkv_r, kk, vv, r(qb.sc), r(qb.part), kk, vv];
                                if qs.sdpa_sel.is_some() {
                                    b.push(r(qb.sel));
                                }
                                d(p, b, n as u32 * (attn.heads / qb.fused_gq * self.tuning.sdpa_split));
                                d(c, vec![qkv_r, r(qb.part), out_r], n as u32 * attn.heads);
                                c0 += n;
                                continue;
                            }
                            let mut combines = Vec::new();
                            for j in 0..n {
                                let row = c0 + j;
                                let free = if j + 1 < n { PF_FREE } else { 0 };
                                let sg_r = Range::part(qb.state_g, j * 16, 16);
                                let kg_r = Range::part(qb.kg, j * kvb, kvb);
                                let vg_r = Range::part(qb.vg, j * kvb, kvb);
                                let sc_r = Range::part(qb.sc, j * scb, scb);
                                let pt_r = Range::part(qb.part, j * pb, pb);
                                let qkv_r = Range::part(a.qkv, row * qw, qw);
                                let out_r = Range::part(a.attn_out, row * ow, ow);
                                if let (Some(p), Some(c)) = (direct_rows, qs.sdpa.1) {
                                    let sel_r = Range::part(qb.sel, j * (seen + 16) * 4, (seen + 16) * 4);
                                    d(p | free, vec![sg_r, qkv_r, r(k_cache), r(v_cache), sc_r, pt_r, r(k_cache), r(v_cache), sel_r], attn.heads / self.tuning.sdpa_gq * self.tuning.sdpa_split);
                                    combines.push((c, vec![qkv_r, pt_r, out_r]));
                                    continue;
                                }
                                let gq_g = self.tuning.sdpa_gq.max(1);
                                match qs.sdpa {
                                    (p, None) => d(p | free, vec![sg_r, qkv_r, kg_r, vg_r, sc_r, out_r], attn.heads),
                                    (p, Some(c)) if gq_g > 0 => {
                                        d(p | free, vec![sg_r, qkv_r, kg_r, vg_r, sc_r, pt_r, kg_r, vg_r], attn.heads / gq_g * self.tuning.sdpa_split);
                                        combines.push((c, vec![qkv_r, pt_r, out_r]));
                                    }
                                    (p, Some(c)) => {
                                        d(p | free, vec![sg_r, qkv_r, kg_r, vg_r, sc_r, pt_r], attn.heads * self.tuning.sdpa_split);
                                        combines.push((c, vec![qkv_r, pt_r, out_r]));
                                    }
                                }
                            }
                            let nc = combines.len();
                            for (j, (c, b)) in combines.into_iter().enumerate() {
                                d(c | if j + 1 < nc { PF_FREE } else { 0 }, b, attn.heads);
                            }
                            c0 += n;
                        }
                    } else if seg.is_some() {
                    } else if self.tuning.sdpa_prefill == 2 {
                        let sdpa = if l.sliding { kp.lfm3.as_ref().expect("LFM3's pipelines").sdpa_sw } else { kp.sdpa };
                        d(sdpa, vec![r(a.state), r(a.qkv), r(k_cache), r(v_cache), r(a.attn_out)], super::fatc::groups(attn, m, self.tuning.sdpa_qt, super::fatc::wave(&self.gpu) / 2));
                    } else if self.tuning.sdpa_prefill == 1 {
                        d(kp.sdpa, vec![r(a.state), r(a.qkv), r(k_cache), r(v_cache), r(a.attn_out)], m.div_ceil(self.tuning.sdpa_bq) * attn.heads);
                    } else {
                        let sdpa = if l.sliding { kp.lfm3.as_ref().expect("LFM3's pipelines").sdpa_sw } else { kp.sdpa };
                        d(sdpa, vec![r(a.state), r(a.qkv), r(k_cache), r(v_cache), r(a.scores), r(a.attn_out)], m * attn.heads);
                    }
                    // LFM3's sandwich norm: `o` into `xn`, normed, added.
                    match (l.post_mix, kp.lfm3.as_ref()) {
                        (Some(pn), Some(k3)) => {
                            for (p, rr, g) in proj(k3.o_b, attn.out_width(), h32, Out::Bf16, o, pk(3, o), a.attn_out, a.xn) {
                                d(p, rr, g);
                            }
                            d(k3.norm_add, vec![r(a.xn), r(pn), r(a.x)], m);
                        }
                        _ => {
                            for (p, rr, g) in proj(kp.o, attn.out_width(), h32, Out::Residual, o, pk(3, o), a.attn_out, res_mix) {
                                d(p, rr, g);
                            }
                        }
                    }
                }
                Mixer::Delta { proj: pw, conv_w, a_log, dt_bias, norm, out, conv_state, rec_state, ab, mamba } => {
                    let [p_proj, p_conv, p_l2, p_rec, p_gn, p_out] = kp.delta.expect("DeltaNet pipelines");
                    for (p, rr, g) in proj(p_proj, h32, delta.proj_width(), ACT_OUT, pw, pk(2, pw), a.xn, a.proj) {
                        d(p, rr, g);
                    }
                    if delta.short {
                        d(p_conv, vec![r(a.state), r(a.proj), r(conv_state), r(conv_w), r(a.dn_y)], delta.value().div_ceil(256));
                        match (l.post_mix, kp.lfm3.as_ref().and_then(|k3| Some((k3.out_b?, k3.norm_add)))) {
                            (Some(pn), Some((out_b, norm_add))) => {
                                for (p, rr, g) in proj(out_b, delta.value(), h32, Out::Bf16, out, pk(3, out), a.dn_y, a.xn) {
                                    d(p, rr, g);
                                }
                                d(norm_add, vec![r(a.xn), r(pn), r(a.x)], m);
                            }
                            _ => {
                                for (p, rr, g) in proj(p_out, delta.value(), h32, Out::Residual, out, pk(3, out), a.dn_y, a.x) {
                                    d(p, rr, g);
                                }
                            }
                        }
                    } else if let Some(mb) = mamba {
                        d(p_conv, vec![r(a.state), r(a.proj), r(conv_state), r(conv_w), r(mb.conv_b)], delta.conv_dim().div_ceil(256));
                        d(p_l2, vec![r(a.proj), r(a_log), r(dt_bias), r(a.gates)], m);
                        d(p_rec, vec![r(a.state), r(a.proj), r(a.gates), r(rec_state), r(a.dn_out), r(mb.d)], delta.v_heads);
                        d(p_gn, vec![r(a.dn_out), r(a.proj), r(norm), r(a.dn_y)], m);
                        for (p, rr, g) in proj(p_out, delta.value(), h32, Out::Residual, out, pk(3, out), a.dn_y, a.x) {
                            d(p, rr, g);
                        }
                    } else {
                    // `weights.mix` bit 4: the `a`·`b` columns again from their int8 copy, on the rows `proj`'s GEMM quantised.
                    if let (Some(abw), Some(scatter)) = (ab, kp.ab_scatter) {
                        let nab = ab_rows(delta);
                        let g = kp.q.iter().find(|e| e.0 == (h32, nab, big, 1, ACT_OUT)).expect("the a·b GEMM").1;
                        let (_, qb, so) = self.copy_of(abw).expect("the a·b copy");
                        let (wb, wo) = match (self.slot, self.staged.get(&abw.buf)) {
                            (Some(slot), Some(&off)) => (slot, off),
                            _ => (qb, 0),
                        };
                        d(g.gemm, vec![r(a.state), Range::part(wb, wo, so), r(a.xq), r(a.ab_out), r(a.xs), Range::part(wb, wo + so, qb.size - so)], pf::gemm_u8_groups(m, nab, g.bm, g.bn));
                        d(scatter, vec![r(a.ab_out), r(a.proj)], m);
                    }
                    d(p_conv, vec![r(a.state), r(a.proj), r(conv_state), r(conv_w)], if self.tuning.conv_cols > 0 { delta.conv_dim() / self.tuning.conv_cols } else { delta.conv_dim().div_ceil(256) });
                    d(p_l2, vec![r(a.proj), r(a_log), r(dt_bias), r(a.gates)], m * (2 * delta.k_heads + 1));
                    match (kp.tc_prep, kp.chunk_prep) {
                        (Some(prep), _) => {
                            d(prep, vec![r(a.state), r(a.proj), r(a.gates), r(a.tc_mat), r(a.tc_vec)], m.div_ceil(dntc::C) * delta.v_heads);
                            d(p_rec, vec![r(a.state), r(a.proj), r(a.tc_mat), r(a.tc_vec), r(rec_state), r(a.dn_out)], delta.v_heads * delta.v_dim / dntc::DVS);
                        }
                        (None, Some(prep)) => {
                            d(prep, vec![r(a.state), r(a.proj), r(a.gates), r(a.dn_prep)], m.div_ceil(16) * delta.v_heads);
                            d(p_rec, vec![r(a.state), r(a.proj), r(a.dn_prep), r(rec_state), r(a.dn_out)], delta.v_heads * delta.v_dim / cols);
                        }
                        (None, None) => d(p_rec, vec![r(a.state), r(a.proj), r(a.gates), r(rec_state), r(a.dn_out)], delta.v_heads * delta.v_dim / cols),
                    }
                    d(p_gn, vec![r(a.dn_out), r(a.proj), r(norm), r(a.dn_y)], m * delta.v_heads);
                    for (p, rr, g) in proj(p_out, delta.value(), h32, Out::Residual, out, pk(3, out), a.dn_y, res_mix) {
                        d(p, rr, g);
                    }
                    }
                }
            }
            if let Some((q, p4, a4)) = q4 {
                let lq = l.q4.expect("Qwen4's layer");
                d(p4.pre_inj, vec![r(a4.hx), r(lq.mlp.norm), r(a4.hn), r(a4.y1), r(a4.dn), r(a.x)], m * q.hc as u32);
                q4_tail(&mut d, &lq.mlp);
            } else {
                d(kp.norm, vec![r(a.x), r(l.post_norm), r(a.xn)], m);
            }
            // `lfm2_moe`'s expert layers: no dense MLP.
            let lfm_experts = l.moe.is_some_and(|mo| mo.expert_bias.is_some());
            if !lfm_experts {
                for (p, rr, g) in proj(kp.gate_up, h32, 2 * i32_, Out::Bf16, l.gate_up, pk(0, l.gate_up), a.xn, a.gu) {
                    d(p, rr, g);
                }
                d(kp.swiglu, vec![r(a.state), r(a.gu), r(a.h)], (m * i32_).div_ceil(256));
            }
            // `qwen3_5_moe`: the shared expert's `down` into `sout`; the router's scores on the 16-bit GEMM, the routes, the
            // experts' lists, the experts grouped by expert (a group per expert and rows), their sum, the block's end.
            if let (Some(mo), Some(km), Some(am), Some(mc)) = (l.moe, kp.moe.as_ref(), a.moe.as_ref(), self.config.moe) {
                let (e, mi) = (mc.num_experts as u32, mc.inter as u32);
                if !lfm_experts {
                    for (p, rr, g) in proj(km.shared_down, i32_, h32, Out::Bf16, l.down, pk(1, l.down), a.h, am.sout) {
                        d(p, rr, g);
                    }
                }
                if rowmv && rowmv_mode.as_deref() != Some("q4") {
                    let kr = k.moe.as_ref().expect("the decode's MoE pipelines").router;
                    for row in 0..m as u64 {
                        d(kr, vec![r(mo.router), Range::part(a.xn, row * h32 as u64 * 2, h32 as u64 * 2), Range::part(am.scores, row * e as u64 * 2, e as u64 * 2)], kn::matvec_groups(e, mw, self.tuning.matvec_rows));
                    }
                } else if e.is_multiple_of(16) {
                    d(km.router, gr(h32, e, a.state, mo.router, a.xn, am.scores), gg(h32, e));
                } else {
                    d(km.router, vec![r(a.state), r(mo.router), r(a.xn), r(am.scores)], pf::gemm_simt_groups(m, e));
                }
                match mo.expert_bias {
                    Some(b) => d(km.route, vec![r(am.scores), r(b), r(am.route)], m),
                    None => d(km.route, vec![r(am.scores), r(am.route)], m),
                }
                let size = (1 + self.tuning.prefill_block as u64) * e as u64 * 4;
                let list_slice = if e == 256 && am.lists.size >= size * self.config.num_layers as u64 {
                    Range::part(am.lists, li as u64 * size, size)
                } else { r(am.lists) };
                d(km.gather.expect("the prefill's gather"), vec![r(a.state), r(am.route), list_slice], if self.tuning.moe_gather == 0 { 1 } else { e });
                if let (Some(sk), Some(sa), false) = (km.seg, am.seg, rowmv) {
                    // The grouped int8 GEMM over the experts' segments (`moe.seg`, Gemma's batch form).
                    let kk = mc.top_k as u32;
                    let mk = m * kk;
                    let (_, gqb, gso) = self.copy_of(mo.gate_up).expect("the experts' Q4_0 copy");
                    let (_, dqb, dso) = self.copy_of(mo.down).expect("the experts' Q4_0 copy");
                    let ((gqb,gso),(dqb,dso)) = if self.tuning.moe_frag % 20 >= 10 {
                        (self.w.q4t[&mo.gate_up.buf],self.w.q4t[&mo.down.buf])
                    } else { ((gqb,gso),(dqb,dso)) };
                    let (gqb,gso) = if self.tuning.moe_tilepack & 1 != 0 { self.w.q4t[&mo.gate_up.buf] } else { (gqb,gso) };
                    let (dqb,dso) = if self.tuning.moe_tilepack & 2 != 0 { self.w.q4t[&mo.down.buf] } else { (dqb,dso) };
                    d(sk.segments, vec![list_slice, r(sa.segs), r(sa.pos)], 1);
                    let indirect = self.tuning.moe_direct & 1 != 0;
                    let fused = self.tuning.moe_direct & 2 != 0;
                    match self.tuning.moe_pack {
                        _ if indirect => {},
                        2 => {
                            // The old packed FP16 scratch holds the token-major bytes
                            // and the chunked scales, in disjoint aligned ranges.
                            let split = sa.xp.size / 2;
                            let bytes = Range::part(sa.xp, 0, split);
                            let scales = Range::part(sa.xp, split, split);
                            d(sk.quant_gu, vec![r(a.xn), bytes, scales], m);
                            d(sk.pack, vec![bytes, r(sa.pos), r(sa.xq), scales, r(sa.xs)], mk);
                        }
                        3 => d(sk.pack, vec![r(a.xn), r(sa.pos), r(sa.xq), r(sa.xs)], m),
                        _ => d(sk.pack, vec![r(a.xn), r(sa.pos), r(sa.xp)], mk),
                    }
                    let coop = if self.tuning.prefill_small_m != 0 && m <= self.tuning.prefill_small_m { sk.coop_small.or(sk.coop) } else { sk.coop };
                        // Sum ceil(c_i/bm) <= ceil(sum c_i/bm) + experts - 1.
                        let groups = |width: u32, bm: u32, bn: u32| {
                            if self.tuning.moe_grid == 0 { pf::gemm_seg_groups(e, m, width, bm, bn) }
                            else { (mk.div_ceil(bm) + e - 1) * (width/bn) }
                        };
                    if let Some([(pg, gbm, gbn), (pd, dbm, dbn)]) = coop {
                        let src = if indirect { list_slice } else { r(a.state) };
                        let gu_in = if indirect { r(a.xn) } else { r(sa.xp) };
                        let gu_out = if fused { r(sa.hp) } else { r(am.egu) };
                        if let Some((ps, sbm, sbn)) = sk.short[0] {
                            d(ps, vec![src, Range::part(gqb, 0, gso), gu_in, gu_out, Range::part(gqb, gso, gqb.size - gso), r(sa.segs)], groups(2 * mi, sbm, sbn));
                        }
                        d(pg, vec![src, Range::part(gqb, 0, gso), gu_in, gu_out, Range::part(gqb, gso, gqb.size - gso), r(sa.segs)], groups(2 * mi, gbm, gbn));
                        if !fused {
                            d(sk.swiglu, vec![r(a.state), r(am.egu), r(sa.hp)], (mk * mi).div_ceil(256));
                        }
                        if let Some((ps, sbm, sbn)) = sk.short[1] {
                            d(ps, vec![r(a.state), Range::part(dqb, 0, dso), r(sa.hp), r(am.ey), Range::part(dqb, dso, dqb.size - dso), r(sa.segs)], groups(h32, sbm, sbn));
                        }
                        d(pd, vec![r(a.state), Range::part(dqb, 0, dso), r(sa.hp), r(am.ey), Range::part(dqb, dso, dqb.size - dso), r(sa.segs)], groups(h32, dbm, dbn));
                        d(sk.combine, vec![r(am.ey), r(am.route), r(am.esum), r(sa.pos)], m * h32.div_ceil(256 * self.tuning.moe_combine.max(1)));
                    } else {
                    if self.tuning.moe_pack < 2 {
                        d(sk.quant_gu, vec![r(sa.xp), r(sa.xq), r(sa.xs)], mk);
                    }
                    let (n, bm, bn) = sk.groups_gu;
                    d(sk.gemm_gu, vec![r(a.state), Range::part(gqb, 0, gso), r(sa.xq), r(am.egu), r(sa.xs), Range::part(gqb, gso, gqb.size - gso), r(sa.segs)], groups(n, bm, bn));
                    d(sk.swiglu, vec![r(a.state), r(am.egu), r(sa.hp)], (mk * mi).div_ceil(256));
                    d(sk.quant_dn, vec![r(sa.hp), r(sa.xq), r(sa.xs)], mk);
                    let (n, bm, bn) = sk.groups_dn;
                    d(sk.gemm_dn, vec![r(a.state), Range::part(dqb, 0, dso), r(sa.xq), r(am.ey), r(sa.xs), Range::part(dqb, dso, dqb.size - dso), r(sa.segs)], groups(n, bm, bn));
                    d(sk.combine, vec![r(am.ey), r(am.route), r(am.esum), r(sa.pos)], m * h32.div_ceil(256 * self.tuning.moe_combine.max(1)));
                    }
                } else {
                    let mvg = |n: u32| kn::matvec_groups(n, mw, self.qrows);
                    let mut gu = self.mvb(mo.gate_up, &[r(a.xn), r(am.egu)]);
                    gu.push(list_slice);
                    d(km.gate_up, gu, e * mvg(2 * mi));
                    let mut dn = self.mvb(mo.down, &[r(am.egu), r(am.ey)]);
                    dn.push(list_slice);
                    d(km.down, dn, e * mvg(h32));
                    d(km.combine, vec![r(am.ey), r(am.route), r(am.esum)], m * h32.div_ceil(256));
                }
                match mo.expert_bias {
                    Some(_) => d(km.out, vec![r(am.esum), r(a.x)], m),
                    None => d(km.out, vec![r(a.xn), r(mo.shared_gate), r(am.esum), r(am.sout), r(res_mlp)], m),
                }
                continue;
            }
            // LFM3's sandwich norm: `down` into `xn` (read by `gate_up` already), normed, added.
            if let (Some(pn), Some(k3)) = (l.post_mlp, kp.lfm3.as_ref()) {
                for (p, rr, g) in proj(k3.down_b, i32_, h32, Out::Bf16, l.down, pk(1, l.down), a.h, a.xn) {
                    d(p, rr, g);
                }
                d(k3.norm_add, vec![r(a.xn), r(pn), r(a.x)], m);
                continue;
            }
            for (p, rr, g) in proj(kp.down, i32_, h32, Out::Residual, l.down, pk(1, l.down), a.h, a.x) {
                d(p, rr, g);
            }
        }
        // Qwen4's MTP: every row's streams after the last injection (its `H`, the MTP's input), the last row then normed as is.
        let mtp_rows = self.mtp_w.is_some() && q4.is_some() && !mtp_mode;
        if let (true, Some((_, p4, a4))) = (mtp_rows, q4) {
            let (hm, hc) = (w.hc_mixer.expect("Qwen4's last mixer"), self.config.qwen4.as_ref().map_or(0, |q| q.hc as u32));
            d(p4.pre_inj, vec![r(a4.hx), r(hm.norm), r(a4.hn), r(a.x), r(a4.dn), r(a4.y1)], m * hc);
        }
        // The last row of the prompt through the decode head; the blocks before
        // it only fill the caches and states.
        if let (true, Some(lens)) = (last, self.seg_lens.as_ref()) {
            // Each input's last row, normed into row `i` of `xn`.
            let mut end = 0u64;
            for (i, &n) in lens.iter().enumerate() {
                end += n as u64;
                let row = (end - 1) * h32 as u64 * 2;
                d(k.norm, vec![Range::part(a.x, row, h32 as u64 * 2), r(w.final_norm), Range::part(a.xn, i as u64 * h32 as u64 * 2, h32 as u64 * 2)], 1);
            }
        } else if let (true, Some((q, _, a4))) = (last, q4) {
            // Qwen4: the prompt's last row through the model's last mixer of the streams (the decode's kernels on that row),
            // then the head.
            let k4 = k.q4.expect("Qwen4's kernels");
            let hm = w.hc_mixer.expect("Qwen4's last mixer");
            let (hc, lr, dr) = (q.hc as u32, q.lowrank as u32, q.dn_rows() as u64);
            let (hh, row) = (hc as u64 * h32 as u64, m as u64 - 1);
            let mvg = |n: u32| kn::matvec_groups(n, mw, self.qrows);
            let hrow = |b: Buffer| Range::part(b, row * h32 as u64 * 2, h32 as u64 * 2);
            let pre = if mtp_rows { k4.pre_keep } else { k4.pre_inj };
            d(pre, vec![Range::part(a4.hx, row * hh * 4, hh * 4), r(hm.norm), r(a4.hn), hrow(a.x), Range::part(a4.dn, row * dr * 2, dr * 2), hrow(a4.y1)], hc);
            if inspect { d(SPLIT, Vec::new(), 0); }
            d(k4.mv_dn_last, self.mvb(hm.dn, &[r(a4.hn), r(a4.dn)]), mvg(lr));
            d(k4.act, vec![r(a4.dn), r(a4.u)], lr.div_ceil(256));
            d(k4.mv_up, self.mvb(hm.up, &[r(a4.u), r(a4.up)]), mvg(hc * h32));
            d(k4.mix, vec![r(a4.up), r(a4.hn), r(a.xn)], h32.div_ceil(256));
            if !self.hidden_only {
                d(k.head, self.mvb(w.lm_head, &[r(a.xn), r(a.logits)]), mvg(vocab));
                d(k.arg1, vec![r(a.logits), r(a.partial)], kn::argmax_groups(vocab));
                d(k.arg2, vec![r(a.partial), r(a.state)], 1);
            }
        } else if last {
            let row = (m as u64 - 1) * h32 as u64 * 2;
            d(k.norm, vec![Range::part(a.x, row, h32 as u64 * 2), r(w.final_norm), Range::part(a.xn, 0, h32 as u64 * 2)], 1);
            if !self.hidden_only {
                d(k.head, self.mvb(w.lm_head, &[r(a.xn), r(a.logits)]), kn::matvec_groups(vocab, mw, self.qrows));
                d(k.arg1, vec![r(a.logits), r(a.partial)], kn::argmax_groups(vocab));
                d(k.arg2, vec![r(a.partial), r(a.state)], 1);
            }
        }
        ops.push(Op::CopyOut);
        ops
    }

    fn op_name(&self, op: &Op) -> String {
        match op {
            Op::CopyIn { .. } => "copy_in".into(),
            Op::CopyOut => "copy_out".into(),
            Op::RowIn { .. } => "row_in".into(),
            Op::RowOut { .. } => "row_out".into(),
            Op::Split => "split".into(),
            Op::Copy { .. } => "copy".into(),
            Op::Stage { .. } => "host_stage".into(),
            Op::Dispatch { pipe, .. } | Op::Free { pipe, .. } => self.pipes[*pipe].name.clone(),
        }
    }

    /// Record the operations into a command buffer, with a timestamp after
    /// each one when `pool` is given: query `base + i + 1` after operation `i`.
    /// `first`: this is the first segment of the step — the pool is reset and
    /// query 0 written; a later segment writes, at its start, the query of the
    /// `Split` before it (the time between two submissions goes to `split`).
    /// `inline`: the block's tokens and position, written into the device's
    /// state and tokens by the command buffer itself (`prefill.pipe`) instead of
    /// copied from the host buffers, so blocks can be queued back to back.
    fn record(&self, ops: &[Op], reusable: bool, pool: Option<vk::QueryPool>, base: u32, first: bool, inline: Option<(&[u32], u32)>) -> Result<vk::CommandBuffer> {
        let gpu = &self.gpu;
        let cb = gpu.begin(!reusable)?;
        unsafe {
            if let Some(pool) = pool {
                if first {
                    let count = if reusable { ops.len() as u32 + 1 } else { self.profile_prefill.as_ref().map_or(0, |p| p.cap) };
                    gpu.device.cmd_reset_query_pool(cb, pool, 0, count);
                    gpu.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, pool, 0);
                } else {
                    gpu.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, pool, base);
                }
            }
        }
        for (i, op) in ops.iter().enumerate() {
            match op {
                Op::CopyIn { .. } if inline.is_some() => {
                    let (ids, pos) = inline.expect("inline block");
                    let m = ids.len();
                    let state = [ids[m - 1], pos, 0, m as u32];
                    // The previous block's kernels are done with the state and the tokens.
                    gpu.barrier(cb);
                    unsafe {
                        gpu.device.cmd_update_buffer(cb, self.a.state.buf, 0, crate::core::bf16::as_bytes(&state));
                        // vkCmdUpdateBuffer takes at most 65536 bytes.
                        for (n, part) in ids.chunks(16384).enumerate() {
                            gpu.device.cmd_update_buffer(cb, self.a.tokens.buf, n as u64 * 65536, crate::core::bf16::as_bytes(part));
                        }
                    }
                    gpu.barrier(cb);
                }
                Op::CopyIn { tokens } => {
                    unsafe {
                        gpu.device.cmd_copy_buffer(cb, self.a.io.buf, self.a.state.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 16 }]);
                        if *tokens > 0 {
                            let size = *tokens as u64 * 4;
                            gpu.device.cmd_copy_buffer(cb, self.a.tokens_host.buf, self.a.tokens.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size }]);
                        }
                    }
                    gpu.barrier(cb);
                }
                Op::RowIn { io, state } => {
                    unsafe { gpu.device.cmd_copy_buffer(cb, io.buf, state.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 16 }]) };
                    gpu.barrier(cb);
                }
                Op::RowOut { state, io, logits, logits_host } => {
                    unsafe {
                        gpu.device.cmd_copy_buffer(cb, state.buf, io.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 16 }]);
                        if self.need_logits {
                            gpu.device.cmd_copy_buffer(cb, logits.buf, logits_host.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: logits.size.min(logits_host.size) }]);
                        }
                    }
                    gpu.barrier_to_host(cb);
                }
                Op::Dispatch { pipe, ranges, groups } => self.pipes[*pipe].dispatch(gpu, cb, ranges, *groups),
                Op::Free { pipe, ranges, groups } => self.pipes[*pipe].dispatch_unordered(gpu, cb, ranges, *groups),
                Op::Split => {}
                Op::Copy { src, dst, size } => {
                    unsafe { gpu.device.cmd_copy_buffer(cb, src.buf, dst.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: *size }]) };
                    gpu.barrier(cb);
                }
                Op::Stage { copies } => {
                    // The slot's former contents read (shaders) and written (the previous copies) before it is written again.
                    let before = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
                    unsafe {
                        gpu.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[before], &[], &[]);
                        for (src, dst, region) in copies {
                            gpu.device.cmd_copy_buffer(cb, *src, *dst, &[*region]);
                        }
                    }
                    gpu.barrier(cb);
                }
                Op::CopyOut => {
                    unsafe {
                        gpu.device.cmd_copy_buffer(cb, self.a.state.buf, self.a.io.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 16 }]);
                        if self.need_logits {
                            gpu.device.cmd_copy_buffer(
                                cb,
                                self.a.logits.buf,
                                self.a.logits_host.buf,
                                &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: self.a.logits.size.min(self.a.logits_host.size) }],
                            );
                        }
                    }
                    gpu.barrier_to_host(cb);
                }
            }
            if let Some(pool) = pool {
                unsafe { gpu.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, base + i as u32 + 1) };
            }
        }
        gpu.end(cb)?;
        Ok(cb)
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn tuning(&self) -> &Tuning {
        &self.tuning
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Positions reserved for the conversation.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn device_summary(&self) -> String {
        self.gpu.summary()
    }

    /// Back to an empty conversation in the current lane: its KV caches and the DeltaNet states zeroed (the other lanes' caches
    /// left as they are).
    pub fn reset(&mut self) -> Result<()> {
        // Every fill in one submission (one wait, not one per buffer: 56 for Qwen3-0.6B's K/V caches).
        let bufs: Vec<vk::Buffer> = self.states.iter().map(|b| b.buf).chain(self.lanes[self.lane].iter().flat_map(|&(k, v)| [k.buf, v.buf])).collect();
        self.gpu.run_once(|cb| {
            for &b in &bufs {
                unsafe { self.gpu.device.cmd_fill_buffer(cb, b, 0, vk::WHOLE_SIZE, 0) };
            }
        })?;
        self.pos = 0;
        self.ngram.iter_mut().for_each(|n| n.reset());
        self.mtp_forget();
        Ok(())
    }

    /// Back to position 0 for a prompt fed from scratch, the K/V caches left as they are when the model has no DeltaNet state:
    /// the attention reads the positions before the row only, all written again by that prompt (Qwen3's encoders, an input
    /// after another). With a DeltaNet state, [`Engine::reset`].
    pub fn rewind(&mut self) -> Result<()> {
        if !self.delta_states.is_empty() {
            return self.reset();
        }
        self.pos = 0;
        Ok(())
    }

    /// Lanes beside the first: K/V caches of their own (`capacity` positions each, on the device), so that two conversations
    /// alternating on the engine keep their prefixes. The DeltaNet's state stays one: the caller restores the lane's own from
    /// a snapshot, or resets it, when it changes lanes.
    pub fn add_lanes(&mut self, n: usize) -> Result<()> {
        for _ in 0..n {
            let mut kv = Vec::new();
            for &(k, v) in &self.lanes[0] {
                let (kk, vv) = (self.arena.alloc(&self.gpu, k.size, Place::Device)?, self.arena.alloc(&self.gpu, v.size, Place::Device)?);
                self.arena.zero(&self.gpu, kk)?;
                self.arena.zero(&self.gpu, vv)?;
                kv.push((kk, vv));
            }
            self.lanes.push(kv);
            // Qwen4's QSA: the lane's compressed keys.
            if let Some(qs) = self.qsa.as_mut() {
                for ql in qs.layers.values_mut() {
                    let b = self.arena.alloc(&self.gpu, ql.ck.size, Place::Device)?;
                    self.arena.zero(&self.gpu, b)?;
                    ql.ck_lanes.push(b);
                }
            }
        }
        Ok(())
    }

    pub fn lanes(&self) -> usize {
        self.lanes.len()
    }

    pub fn lane(&self) -> usize {
        self.lane
    }

    /// Feed the next tokens in lane `l`: its K/V caches put in the layers and the step recorded again on them (the blocks are
    /// recorded from the layers as they run); the DeltaNet's state is left as it is.
    pub fn set_lane(&mut self, l: usize) -> Result<()> {
        if l >= self.lanes.len() {
            return Err(HerbertError::Backend(format!("lane {l} of {}", self.lanes.len())));
        }
        if l == self.lane {
            return Ok(());
        }
        // Qwen4's QSA: the indexer's layers (keyed by their K cache) in layer order before the caches change.
        let mut qsa_order: Vec<Option<QsaLayer>> = Vec::new();
        if let Some(qs) = self.qsa.as_mut() {
            for layer in &self.w.layers {
                if let Mixer::Attention { k_cache, .. } = layer.mixer {
                    qsa_order.push(qs.layers.remove(&k_cache.buf));
                }
            }
        }
        let mut caches = self.lanes[l].iter();
        for layer in &mut self.w.layers {
            if let Mixer::Attention { k_cache, v_cache, .. } = &mut layer.mixer {
                (*k_cache, *v_cache) = *caches.next().expect("a cache per attention layer");
            }
        }
        if let Some(qs) = self.qsa.as_mut() {
            let mut order = qsa_order.into_iter();
            for layer in &self.w.layers {
                if let Mixer::Attention { k_cache, .. } = layer.mixer {
                    if let Some(Some(mut ql)) = order.next() {
                        ql.ck = ql.ck_lanes[l];
                        qs.layers.insert(k_cache.buf, ql);
                    }
                }
            }
        }
        self.lane = l;
        let pool = self.profile.as_ref().map(|p| p.pool);
        self.record_decode(pool)?;
        // Qwen4's MTP: its verification reads the lane's caches.
        self.mtp_rerecord()
    }

    /// The bytes of one snapshot (the DeltaNet's conv and recurrent states).
    /// Snapshot slots allocated so far.
    pub(crate) fn snaps_len(&self) -> usize {
        self.snaps.len()
    }

    pub fn snapshot_bytes(&self) -> usize {
        self.delta_states.iter().map(|b| b.size as usize).sum()
    }

    /// `delta_states` copied into `to` end to end, or back from it (`back`), on the device.
    fn copy_states(&self, to: Buffer, back: bool) -> Result<()> {
        let gpu = &self.gpu;
        gpu.run_once(|cb| {
            gpu.barrier(cb);
            let mut at = 0;
            for b in &self.delta_states {
                let (src, dst, so, d) = if back { (to.buf, b.buf, at, 0) } else { (b.buf, to.buf, 0, at) };
                unsafe { gpu.device.cmd_copy_buffer(cb, src, dst, &[vk::BufferCopy { src_offset: so, dst_offset: d, size: b.size }]) };
                at += b.size;
            }
        })
    }

    /// A buffer of one snapshot: on the device, or in the host's memory under `snapshots.host=1` (copied over the bus).
    fn snapshot_buffer(&mut self) -> Result<Buffer> {
        let place = if self.tuning.snapshots_host != 0 { Place::Host } else { Place::Device };
        self.arena.alloc(&self.gpu, (self.snapshot_bytes() as u64).max(16), place)
    }

    /// Keep the DeltaNet states of the current position in snapshot `slot` (allocated on first use). With the K/V caches,
    /// addressed by position, that is the whole state of the conversation up to here: [`Engine::restore`] comes back to it,
    /// whatever was fed after, as long as the lane's caches were not written over its positions.
    pub fn snapshot(&mut self, slot: usize) -> Result<()> {
        while self.snaps.len() <= slot {
            let b = self.snapshot_buffer()?;
            self.snaps.push((b, usize::MAX));
        }
        self.copy_states(self.snaps[slot].0, false)?;
        self.snaps[slot].1 = self.pos;
        // Qwen4: the n-gram history goes with the states.
        if !self.ngram.is_empty() {
            while self.ngram_snaps.len() <= slot {
                self.ngram_snaps.push(Vec::new());
            }
            self.ngram_snaps[slot] = self.ngram.iter().map(|n| n.context()).collect();
        }
        Ok(())
    }

    /// Back to snapshot `slot`: its DeltaNet states and its position (the K/V caches past it are overwritten as tokens are
    /// fed). Returns the position.
    pub fn restore(&mut self, slot: usize) -> Result<usize> {
        let (b, pos) = match self.snaps.get(slot) {
            Some(&(b, pos)) if pos != usize::MAX => (b, pos),
            _ => return Err(HerbertError::Backend(format!("no snapshot in slot {slot}"))),
        };
        self.copy_states(b, true)?;
        self.pos = pos;
        self.mtp_forget();
        if let Some(ctx) = self.ngram_snaps.get(slot) {
            for (n, c) in self.ngram.iter_mut().zip(ctx) {
                n.set_context(c);
            }
        }
        Ok(pos)
    }

    /// Sizes of the current lane's Vulkan buffers and any MTP layer. Excludes independent QSA indexes and recurrent state.
    pub fn kv_storage_bytes(&self) -> (u64, u64) {
        let main = self.lanes[self.lane].iter().map(|(k, v)| k.size + v.size).sum();
        let draft = match self.mtp_w.as_ref().map(|m| &m.layer.mixer) {
            Some(Mixer::Attention { k_cache, v_cache, .. }) => k_cache.size + v_cache.size,
            _ => 0,
        };
        (main, draft)
    }

    /// One lane's main K/V buffer memory requirements and device-local
    /// usage/reservations in Herbert's entire arena, including padding.
    pub fn kv_device_bytes(&self) -> (u64, u64, u64) {
        let required = self.lanes[self.lane].iter().flat_map(|&(k,v)| [k,v]).map(|b| {
            // SAFETY: all buffers are bound and live until the arena is freed.
            unsafe { self.gpu.device.get_buffer_memory_requirements(b.buf) }.size
        }).sum();
        let (used,reserved)=self.arena.device_chunk_bytes(&self.gpu);
        (required,used,reserved)
    }

    /// The conversation's state, read back piece by piece: the DeltaNet's conv and recurrent states layer by layer (`conv L`,
    /// `rec L`), then the current lane's K and V caches (`k L`, `v L`), whole (the positions past `pos` are those
    /// [`Engine::reset`] zeroed). Two ways of feeding the same tokens compared bit for bit (the split prefill's proof).
    pub fn state_parts(&mut self) -> Result<Vec<(String, Vec<u8>)>> {
        let mut parts = Vec::new();
        let mut caches = self.lanes[self.lane].clone().into_iter();
        let layers: Vec<(usize, bool)> = self.w.layers.iter().enumerate().map(|(i, l)| (i, matches!(l.mixer, Mixer::Delta { .. }))).collect();
        let mut states = self.delta_states.clone().into_iter();
        for (i, delta) in layers {
            let named: Vec<(String, Buffer)> = if delta {
                let (c, r) = (states.next().expect("conv state"), states.next().expect("recurrent state"));
                vec![(format!("conv {i}"), c), (format!("rec {i}"), r)]
            } else {
                let (k, v) = caches.next().expect("a cache per attention layer");
                vec![(format!("k {i}"), k), (format!("v {i}"), v)]
            };
            for (name, b) in named {
                parts.push((name, self.arena.download_staged(&self.gpu, b, 0, b.size as usize)?));
            }
        }
        Ok(parts)
    }

    /// [`Gpu::check`]: `ERROR_DEVICE_LOST` when the device is lost, even if the submissions before returned no error.
    pub fn check_device(&self) -> Result<()> {
        self.gpu.check()
    }

    /// One token through every layer and the head at the current position, and with the block kernels one block of
    /// [`KEEP_WARM_ROWS`] rows from it too (the prefill's buffers and weight copies), then back to it: the DeltaNet's states
    /// copied aside before and back after, the K/V of the positions before it untouched (those written from it on are
    /// overwritten by the next tokens fed), the logits and the greedy token restored. It keeps every buffer of the engine in
    /// use while the server idles (`--keep-warm`), so that the system does not evict them. `None` when the context is too
    /// full for it; else the seconds of the step, the block's rows (0 without the block kernels) and its seconds.
    pub fn keep_warm(&mut self) -> Result<Option<(f64, usize, f64)>> {
        let p = self.pos;
        let rows = if self.kp.is_some() { KEEP_WARM_ROWS } else { 0 };
        if p + rows.max(1) >= self.capacity {
            return Ok(None);
        }
        if self.warm.is_none() {
            self.warm = Some(self.snapshot_buffer()?);
        }
        let warm = self.warm.expect("keep-warm's copy");
        self.stream_quiet()?;
        self.copy_states(warm, false)?;
        let (argmax, logits) = (self.argmax, self.logits_cpu.clone());
        let t = Instant::now();
        let r = self.step(KEEP_WARM_TOKEN);
        self.pos = p;
        let step_s = t.elapsed().as_secs_f64();
        let r = r.and_then(|_| {
            if rows == 0 {
                return Ok(());
            }
            self.stream_quiet()?;
            let b = self.block(&[KEEP_WARM_TOKEN; KEEP_WARM_ROWS], false);
            self.pos = p;
            b
        });
        let block_s = t.elapsed().as_secs_f64() - step_s;
        let back = self.copy_states(warm, true);
        (self.argmax, self.logits_cpu) = (argmax, logits);
        r.and(back).map(|_| Some((step_s, rows, block_s)))
    }

    /// The decode attention on `split` slices with `gq` query heads a workgroup (0: the former `sdpa_split`): its pipelines, the
    /// tuning, the step recorded again.
    fn set_decode_attention(&mut self, split: u32, gq: u32) -> Result<()> {
        let (attn, sg) = (self.attn, self.tuning.wave);
        let (p, c) = decode_sdpa(attn, sg, split, gq);
        let (p, c) = (self.pipe_of(p)?, self.pipe_of(c.expect("the split attention's combine"))?);
        self.kd.sdpa = (p, Some(c));
        // LFM3's sliding layers: the same slices over their window.
        if self.kd.lfm3.is_some() {
            let (p, c) = decode_sdpa(attn.windowed(self.config.sliding_window as u32), sg, split, gq);
            let (p, c) = (self.pipe_of(p)?, self.pipe_of(c.expect("the split attention's combine"))?);
            self.kd.lfm3.as_mut().expect("LFM3's pipelines").sdpa_sw = (p, Some(c));
        }
        // Qwen4's QSA: the attention over the gathered rows, the same slices.
        if let Some(seen) = self.qsa.as_ref().map(|q| q.seen) {
            let (p, c) = decode_sdpa(AttnShape { capacity: seen, ..attn }, sg, split, gq.max(1));
            let (p, c) = (self.pipe_of(p)?, c.map(|c| self.pipe_of(c)).transpose()?);
            self.qsa.as_mut().expect("qsa").sdpa = (p, c);
        }
        self.tuning.sdpa_split = split;
        self.tuning.sdpa_gq = gq;
        self.record_decode(None)
    }

    /// The decode step recorded: one command buffer, or under `weights.stream` one per segment (cut at the streamed layers).
    fn record_decode(&mut self, pool: Option<vk::QueryPool>) -> Result<()> {
        if let Some(n) = self.stream.as_ref().map(|st| st.layers.len()) {
            for v in 0..if n % 2 == 1 { 2 } else { 1 } {
                self.stream.as_mut().expect("stream").variant = v;
                let ops = self.decode_ops();
                let mut segs = Vec::new();
                for seg in ops.split(|op| matches!(op, Op::Split)) {
                    segs.push(self.record(seg, true, None, 0, true, None)?);
                }
                let old = std::mem::replace(&mut self.stream.as_mut().expect("stream").segs[v], segs);
                for cb in old {
                    self.gpu.free(cb);
                }
            }
        } else {
            let ops = self.decode_ops();
            let old = self.cb;
            self.cb = self.record(&ops, true, pool, 0, true, None)?;
            if old != vk::CommandBuffer::null() {
                self.gpu.free(old);
            }
            // Qwen4's QSA: the step past the dense positions.
            if self.qsa.is_some() {
                let ops = self.decode_ops_qwen4(true);
                let old = self.cb_sparse;
                // Under `--profile`, timed on a pool of its own (its operations are not the dense step's).
                if pool.is_some() {
                    let names: Vec<String> = ops.iter().map(|op| self.op_name(op)).collect();
                    match self.profile_sparse.as_mut() {
                        Some(p) => {
                            p.ensure(&self.gpu, names.len())?;
                            p.names = names;
                        }
                        None => {
                            let top_k = self.config.moe.map_or(0, |m| m.top_k);
                            self.profile_sparse = Some(Profile { top_k, ..Profile::new(&self.gpu, "decode sparse", names)? });
                        }
                    }
                }
                let spool = self.profile_sparse.as_ref().filter(|_| pool.is_some()).map(|p| p.pool);
                self.cb_sparse = self.record(&ops, true, spool, 0, true, None)?;
                if old != vk::CommandBuffer::null() {
                    self.gpu.free(old);
                }
            }
        }
        Ok(())
    }

    /// `weights.stream`: per streamed layer, the copies of its matrices into its slot, on the transfer queue's pool.
    fn record_stream_copies(&mut self) -> Result<()> {
        let (Some(st), Some(x)) = (self.stream.as_mut(), self.gpu.xfer.as_ref()) else { return Ok(()) };
        let d = &self.gpu.device;
        for &l in &st.layers {
            let mut pair = [vk::CommandBuffer::null(); 2];
            for (k, cb) in pair.iter_mut().enumerate() {
                *cb = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(x.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)) }
                    .map_err(vk_err("allocate_command_buffers"))?[0];
                unsafe {
                    d.begin_command_buffer(*cb, &vk::CommandBufferBeginInfo::default()).map_err(vk_err("begin_command_buffer"))?;
                    for &(src, off) in &self.stage_ops[l] {
                        d.cmd_copy_buffer(*cb, src.buf, st.slots[k].buf, &[vk::BufferCopy { src_offset: 0, dst_offset: off, size: src.size }]);
                    }
                    d.end_command_buffer(*cb).map_err(vk_err("end_command_buffer"))?;
                }
            }
            st.copies.push(pair);
        }
        Ok(())
    }

    /// One token of the streamed decode (`Stream`): the copies on the transfer queue, the segments on the compute queue, ordered
    /// by the two timelines, then the next token's first two copies (each waits for its slot's reader); waits for the fence.
    fn submit_stream(&mut self) -> Result<()> {
        let (gpu, st) = (&self.gpu, self.stream.as_mut().expect("stream"));
        let x = gpu.xfer.as_ref().expect("the transfer queue");
        let d = &gpu.device;
        let n = st.layers.len();
        let submit = |queue: vk::Queue, cb: vk::CommandBuffer, wait: Option<(vk::Semaphore, u64, vk::PipelineStageFlags)>, signal: (vk::Semaphore, u64), fence: vk::Fence| -> Result<()> {
            let cbs = [cb];
            let (ws, wv, wst) = match wait {
                Some((s, v, stage)) => (vec![s], vec![v], vec![stage]),
                None => (Vec::new(), Vec::new(), Vec::new()),
            };
            let (ss, sv) = ([signal.0], [signal.1]);
            let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wv).signal_semaphore_values(&sv);
            let info = vk::SubmitInfo::default().command_buffers(&cbs).wait_semaphores(&ws).wait_dst_stage_mask(&wst).signal_semaphores(&ss).push_next(&mut tsi);
            unsafe { d.queue_submit(queue, &[info], fence) }.map_err(vk_err("queue_submit"))
        };
        // Copy `g` (streamed layer `i` of the token whose segments start at `kbase`) into slot `g % 2`, once that slot's reader is
        // done; its reader is segment `i + 1`, which signals `kbase + i + 2`.
        let copy = |st: &mut Stream, i: usize, kbase: u64| -> Result<u64> {
            let slot = (st.g % 2) as usize;
            let wait = st.release[slot].map(|v| (st.compute, v, vk::PipelineStageFlags::TRANSFER));
            st.cval += 1;
            submit(x.queue, st.copies[i][slot], wait, (st.copy, st.cval), vk::Fence::null())?;
            st.release[slot] = Some(kbase + i as u64 + 2);
            st.g += 1;
            Ok(st.cval)
        };
        unsafe { d.reset_fences(&[gpu.fence]) }.map_err(vk_err("reset_fences"))?;
        let kbase = st.kval;
        // This token's first streamed layer's parity: the recording its segments take.
        let v = if n % 2 == 1 { ((st.g - st.ahead.len() as u64) % 2) as usize } else { 0 };
        let mut done = std::mem::take(&mut st.ahead);
        for i in done.len()..n {
            done.push(copy(st, i, kbase)?);
        }
        for j in 0..=n {
            let wait = (j >= 1).then(|| (st.copy, done[j - 1], vk::PipelineStageFlags::COMPUTE_SHADER));
            submit(gpu.queue, st.segs[v][j], wait, (st.compute, kbase + j as u64 + 1), if j == n { gpu.fence } else { vk::Fence::null() })?;
        }
        st.kval += n as u64 + 1;
        // The next token's first two copies: each starts once its slot's reader in this token is done (the last segment's
        // layers, the head and the sampling run under them). Whatever writes the slots first waits for them (`stream_quiet`).
        let next = st.kval;
        for i in 0..2.min(n) {
            let c = copy(st, i, next)?;
            st.ahead.push(c);
        }
        unsafe { d.wait_for_fences(&[gpu.fence], true, u64::MAX) }.map_err(vk_err("wait_for_fences"))?;
        Ok(())
    }

    /// `weights.stream`: wait for the copies submitted ahead before anything else writes the slots (the prefill's host layers go
    /// through slot 0) or the engine goes; the slots are then free and the next token copies them again from its first.
    fn stream_quiet(&mut self) -> Result<()> {
        if let Some(st) = self.stream.as_mut() {
            if let Some(&last) = st.ahead.last() {
                let (sems, vals) = ([st.copy], [last]);
                unsafe { self.gpu.device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals), u64::MAX) }.map_err(vk_err("wait_semaphores"))?;
                st.g -= st.ahead.len() as u64;
                st.ahead.clear();
            }
            st.release = [None, None];
        }
        Ok(())
    }

    /// The fastest of `reps` decode steps at position `pos` (the K/V there garbage: the attention's time does not follow the values),
    /// after two to warm.
    fn time_step(&mut self, pos: usize, reps: usize) -> Result<f64> {
        let io = self.a.io.ptr as *mut u32;
        let mut best = f64::MAX;
        for i in 0..reps + 2 {
            // SAFETY: the mapped coherent host buffer of 16 bytes; the GPU is idle.
            unsafe {
                io.write_volatile(1);
                io.add(1).write_volatile(pos as u32);
            }
            let t0 = Instant::now();
            self.gpu.submit_wait(self.cb)?;
            if i >= 2 {
                best = best.min(t0.elapsed().as_secs_f64());
            }
        }
        Ok(best)
    }

    /// `auto.decode`: the decode attention's slices and query heads a workgroup (`sdpa.split` 8 / 16 / 32 / 64 × `sdpa.gq` 0, 1, 2,
    /// the KV group) timed on a step at position `min(capacity − 2, 32 768)`, the fastest kept unless the current choice is within
    /// 1 %; the choice filed in the autotune's cache and read back by the next loads (the description: the executable, the
    /// device and its driver, the configuration, the capacity, the tuning but these two keys).
    fn autotune_decode(&mut self) -> Result<()> {
        let started = Instant::now();
        let p = &self.gpu.props;
        let mut base = self.tuning.clone();
        (base.sdpa_split, base.sdpa_gq) = (0, 0);
        let desc = crate::vk::gemmcache::executable().map(|exe| {
            format!(
                "qwen decode attention v1; executable {exe}; device {} · ids {:#06x}:{:#06x} · driver {:#x} · api {:#x} · pipeline cache {}; capacity {}; config {:?}; tuning {base:?}",
                self.gpu.summary(),
                p.vendor_id,
                p.device_id,
                p.driver_version,
                p.api_version,
                p.pipeline_cache_uuid.iter().map(|b| format!("{b:02x}")).collect::<String>(),
                self.capacity,
                self.config,
            )
        });
        let cache = self.tune_cache.clone().zip(desc);
        let pick = |tune: &[String], key: &str| tune.iter().find_map(|t| t.strip_prefix(key).and_then(|v| v.parse::<u32>().ok()));
        if let Some((path, desc)) = &cache {
            if let Some(tune) = crate::vk::tunecache::lookup(path, desc) {
                if let (Some(split), Some(gq)) = (pick(&tune, "sdpa.split="), pick(&tune, "sdpa.gq=")) {
                    self.set_decode_attention(split, gq)?;
                    eprintln!("[autotune] decode attention read from {} (key {}): sdpa.split={split} sdpa.gq={gq}", path.display(), crate::vk::tunecache::key(desc));
                    return Ok(());
                }
            }
        }
        let attn = self.attn;
        let group = attn.heads / attn.kv_heads;
        let fits = rk::sdpa_split_fits(attn.head_dim, self.tuning.wave);
        let mut gqs = vec![0u32];
        if fits {
            gqs.extend([1u32, 2, group].into_iter().filter(|&g| g <= group && group.is_multiple_of(g)));
            gqs.dedup();
        }
        let pos = (self.capacity.saturating_sub(2)).min(32768);
        let current = (self.tuning.sdpa_split, self.tuning.sdpa_gq);
        let mut times: Vec<((u32, u32), f64)> = Vec::new();
        for split in [8u32, 16, 32, 64] {
            for &gq in &gqs {
                self.set_decode_attention(split, gq)?;
                times.push(((split, gq), self.time_step(pos, 6)?));
            }
        }
        let t_cur = times.iter().find(|(c, _)| *c == current).map(|t| t.1).unwrap_or(f64::MAX);
        let &(best, t_best) = times.iter().min_by(|a, b| a.1.total_cmp(&b.1)).expect("candidates");
        let chosen = if t_best < t_cur * 0.99 { best } else { current };
        self.set_decode_attention(chosen.0, chosen.1)?;
        let line: String = times.iter().map(|((s, g), t)| format!(" {s}/{g}: {:.2} ms", t * 1e3)).collect();
        eprintln!("[autotune] decode attention at position {pos} (sdpa.split/sdpa.gq):{line} -> {}/{} ({:.1} s)", chosen.0, chosen.1, started.elapsed().as_secs_f64());
        if let Some((path, desc)) = &cache {
            let tune = vec![format!("sdpa.split={}", chosen.0), format!("sdpa.gq={}", chosen.1)];
            crate::vk::tunecache::store(path, desc, &tune, &format!("position {pos}:{line}"), started.elapsed().as_secs_f64());
        }
        Ok(())
    }

    /// The prefill's quantised projections: per shape `(K, N, format)`, one weight of it (the first layer's: the last layers are
    /// the ones `weights.host_layers` puts in the host), its input and output buffers.
    fn gemm_shapes(&self) -> Vec<((u32, u32, u32), Buffer, Buffer, Buffer, Out)> {
        let (h, i) = (self.config.hidden_size as u32, self.config.intermediate_size as u32);
        let (a, attn, delta) = (&self.a, self.attn, self.delta);
        let mut v: Vec<((u32, u32, u32), Buffer, Buffer, Buffer, Out)> = Vec::new();
        let mut add = |kd: u32, nn: u32, w: Buffer, x: Buffer, y: Buffer, out: Out| {
            if let Some((f, _, _)) = self.copy_of(w) {
                let key = (kd, nn, f.min(3));
                if !v.iter().any(|e| e.0 == key) {
                    v.push((key, w, x, y, out));
                }
            }
        };
        for l in &self.w.layers {
            // `lfm2_moe`'s expert layers have no dense MLP.
            if !l.moe.is_some_and(|m| m.expert_bias.is_some()) {
                add(h, 2 * i, l.gate_up, a.xn, a.gu, Out::Bf16);
                add(i, h, l.down, a.h, if l.post_mlp.is_some() { a.xn } else { a.x }, if l.post_mlp.is_some() { Out::Bf16 } else { Out::Residual });
            }
            match l.mixer {
                Mixer::Attention { qkv, o, .. } => {
                    add(h, attn.qkv_width(), qkv, a.xn, a.qkv, Out::Bf16);
                    add(attn.out_width(), h, o, a.attn_out, if l.post_mix.is_some() { a.xn } else { a.x }, if l.post_mix.is_some() { Out::Bf16 } else { Out::Residual });
                }
                Mixer::Delta { proj, out, ab, .. } => {
                    add(h, delta.proj_width(), proj, a.xn, a.proj, ACT_OUT);
                    add(delta.value(), h, out, a.dn_y, if l.post_mix.is_some() { a.xn } else { a.x }, if l.post_mix.is_some() { Out::Bf16 } else { Out::Residual });
                    if let Some(ab) = ab {
                        add(h, ab_rows(delta), ab, a.xn, a.ab_out, ACT_OUT);
                    }
                }
            }
            // Qwen4: the mixers of the streams and the PLE's projection.
            if let (Some(lq), Some(q), Some(a4)) = (l.q4, self.config.qwen4.as_ref(), a.q4) {
                let (hh, lr) = ((q.hc * self.config.hidden_size) as u32, q.lowrank as u32);
                add(hh, q.dn_rows() as u32, lq.attn.dn, a4.hn, a4.dn, Out::Bf16);
                add(lr, hh, lq.attn.up, a4.u, a4.up, Out::Bf16);
                if let Some(p) = lq.ple {
                    add(q.ple_dim as u32, hh + h, p.kv, a4.ple_e, a4.kv, Out::Bf16);
                }
            }
        }
        v
    }

    /// Seconds of one quantised GEMM `spec` of `w` on `m` rows of `x` into `y`: the rows quantised once, then `reps` GEMMs in one
    /// submission, timed by the host. `None` when the driver does not build its pipelines (the RX 9060 XT's refuses 24442 on
    /// the 9B's gate·up: `ERROR_INITIALIZATION_FAILED`).
    #[allow(clippy::too_many_arguments)]
    fn time_qgemm(&mut self, spec: &QSpec, w: Buffer, x: Buffer, y: Buffer, nn: u32, m: u32, reps: u32) -> Result<Option<f64>> {
        let (quant, gemm) = match (self.pipe_of(spec.quant()), self.pipe_of(spec.gemm())) {
            (Ok(q), Ok(g)) => (q, g),
            (Err(e), _) | (_, Err(e)) => {
                eprintln!("[autotune] prefill gemm: {e}: the tile left out");
                return Ok(None);
            }
        };
        let (bm, bn) = spec.tile();
        let (_, qb, so) = self.copy_of(w).expect("a quantised copy");
        let a = &self.a;
        let r = Range::whole;
        let gpu = &self.gpu;
        let cb = gpu.begin(true)?;
        let state = [0u32, 0, 0, m];
        unsafe { gpu.device.cmd_update_buffer(cb, a.state.buf, 0, crate::core::bf16::as_bytes(&state)) };
        gpu.barrier(cb);
        self.pipes[quant].dispatch(gpu, cb, &[r(x), r(a.xq), r(a.xs)], m);
        let ranges = [r(a.state), Range::part(qb, 0, so), r(a.xq), r(y), r(a.xs), Range::part(qb, so, qb.size - so)];
        gpu.end(cb)?;
        let run = gpu.submit_wait(cb);
        gpu.free(cb);
        run?;
        let cb = gpu.begin(true)?;
        for _ in 0..reps {
            self.pipes[gemm].dispatch(gpu, cb, &ranges, pf::gemm_u8_groups(m, nn, bm, bn));
        }
        gpu.end(cb)?;
        let t0 = Instant::now();
        let run = gpu.submit_wait(cb);
        let secs = t0.elapsed().as_secs_f64();
        gpu.free(cb);
        run?;
        Ok(Some(secs / reps as f64))
    }

    /// `gemm.auto` (default 1; off when a `gemm.s8*` key is given, or profiled): the prefill's int8 GEMM tile per projection
    /// shape, timed at load on a weight of that shape for blocks of 512 rows (the small blocks' class) and of 1 024 (the large
    /// ones', when `prefill.block` reaches it): every tile of [`gemm_tiles`] the shape takes, three rounds (the first sets the
    /// repetitions of a submission to about 2 ms and builds the pipelines), the fastest kept unless the default tile is within
    /// `gemm.automargin` percent; the picks then build the block's GEMMs (`QSpec::of`). Filed in the autotune's cache under the
    /// executable, the device and its driver, the configuration and the tuning (the picks and the host's layers aside); read
    /// back by the next loads.
    fn autotune_gemm(&mut self) -> Result<()> {
        let started = Instant::now();
        let p = &self.gpu.props;
        let base = Tuning { gemm_pick: Vec::new(), ..self.tuning.clone() };
        // The GEMMs do not follow the capacity nor which layers are in the host (their weights are timed on the device's).
        let desc_tuning = Tuning { weights_host_layers: String::new(), ..base.clone() };
        let desc = crate::vk::gemmcache::executable().map(|exe| {
            format!(
                "qwen prefill gemm v1; executable {exe}; device {} · ids {:#06x}:{:#06x} · driver {:#x} · api {:#x} · pipeline cache {}; config {:?}; tuning {desc_tuning:?}",
                self.gpu.summary(),
                p.vendor_id,
                p.device_id,
                p.driver_version,
                p.api_version,
                p.pipeline_cache_uuid.iter().map(|b| format!("{b:02x}")).collect::<String>(),
                self.config,
            )
        });
        let cache = self.tune_cache.clone().zip(desc);
        let parse = |tune: &[String]| -> Option<Vec<(u32, u32, u8, u32)>> {
            tune.iter()
                .map(|t| {
                    let v: Vec<u32> = t.strip_prefix("gemm.pick=")?.split(':').map(|x| x.parse().ok()).collect::<Option<_>>()?;
                    (v.len() == 4).then(|| (v[0], v[1], v[2] as u8, v[3]))
                })
                .collect()
        };
        let mut picks: Vec<(u32, u32, u8, u32)> = Vec::new();
        let mut line = String::new();
        let mut from_cache = false;
        if let Some((path, desc)) = &cache {
            if let Some(read) = crate::vk::tunecache::lookup(path, desc).as_deref().and_then(parse) {
                picks = read;
                from_cache = true;
                eprintln!("[autotune] prefill gemm read from {} (key {}): {} picks", path.display(), crate::vk::tunecache::key(desc), picks.len());
            }
        }
        let psg = self.tuning.prefill_wave(&self.gpu);
        let rows = self.tuning.prefill_block;
        // The large blocks first: the heaviest shape there times every tile (building a tile's pipelines costs the driver about
        // 1.5 s on the RX 9060 XT: every tile on every shape took 143 s on the 9B), the others its three fastest and the default.
        let classes: Vec<(u8, bool, u32)> = [(2u8, true, 1024u32), (1, false, 512u32.min(rows))].into_iter().filter(|&(_, big, m)| m >= 64 && (!big || rows >= 1024)).collect();
        if !from_cache {
            let mut shapes = self.gemm_shapes();
            shapes.sort_by_key(|s| std::cmp::Reverse(s.0 .0 as u64 * s.0 .1 as u64));
            // Tiles whose pipelines the driver did not build, and the tiles kept after the first shape.
            let (mut failed, mut keep): (Vec<u32>, Option<Vec<u32>>) = (Vec::new(), None);
            for &(class, big, m) in &classes {
                let default = if big { base.gemm_s8_k } else { base.gemm_s8_ksmall };
                for &((kd, nn, f), w, x, y, out) in &shapes {
                    let mut cands: Vec<(u32, QSpec)> = Vec::new();
                    for tile in gemm_tiles(&self.gpu).into_iter().chain([default]) {
                        if cands.iter().any(|c| c.0 == tile) || failed.contains(&tile) || keep.as_ref().is_some_and(|k| !k.contains(&tile) && tile != default) {
                            continue;
                        }
                        let mut t = base.clone();
                        t.take_pick(big, tile);
                        if let Some(spec) = QSpec::of(&t, &self.gpu, psg, f, kd, nn, big, out) {
                            cands.push((tile, spec));
                        }
                    }
                    // `None`: a tile whose pipelines the driver did not build.
                    let mut secs = vec![Some(f64::MAX); cands.len()];
                    let mut reps = 1u32;
                    for round in 0..3 {
                        for (ci, (_, spec)) in cands.iter().enumerate() {
                            let Some(best) = secs[ci] else { continue };
                            let Some(s) = self.time_qgemm(spec, w, x, y, nn, m, reps)? else {
                                secs[ci] = None;
                                failed.push(cands[ci].0);
                                continue;
                            };
                            if round == 0 {
                                reps = reps.max(((0.002 / s.max(1e-7)).ceil() as u32).clamp(1, 32));
                            } else {
                                secs[ci] = Some(best.min(s));
                            }
                        }
                    }
                    let secs: Vec<f64> = secs.into_iter().map(|s| s.unwrap_or(f64::MAX)).collect();
                    if keep.is_none() {
                        let mut order: Vec<usize> = (0..cands.len()).filter(|&ci| secs[ci] < f64::MAX).collect();
                        order.sort_by(|&a, &b| secs[a].total_cmp(&secs[b]));
                        keep = Some(order.iter().take(3).map(|&ci| cands[ci].0).collect());
                        let all: String = order.iter().map(|&ci| format!(" {} {:.3}", cands[ci].0, secs[ci] * 1e3)).collect();
                        eprintln!("[autotune] prefill gemm {kd}x{nn}, blocks of {m} rows, every tile (ms):{all}");
                    }
                    let Some(di) = cands.iter().position(|c| c.0 == default) else { continue };
                    let (bi, &sb) = secs.iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1)).expect("the default tile");
                    let margin = 1.0 - base.gemm_auto_margin as f64 / 100.0;
                    let pick = if sb < secs[di] * margin { cands[bi].0 } else { default };
                    picks.push((kd, nn, class, pick));
                    line.push_str(&format!(" {kd}x{nn}/{m}: {pick} ({} {:.3} / default {default} {:.3} ms)", cands[bi].0, sb * 1e3, secs[di] * 1e3));
                }
            }
        }
        self.tuning.gemm_pick = picks.clone();
        // The block's GEMMs again, from the picks.
        if let Some(mut kp) = self.kp.take() {
            let mut q = kp.q.clone();
            for ((kd, nn, big, f, out), g) in q.iter_mut() {
                let spec = QSpec::of(&self.tuning, &self.gpu, psg, *f, *kd, *nn, *big, *out).expect("a tile the shape takes");
                let (bm, bn) = spec.tile();
                *g = QGemm { quant: self.pipe_of(spec.quant())?, gemm: self.pipe_of(spec.gemm())?, bm, bn };
            }
            kp.q = q;
            self.kp = Some(kp);
        }
        if !from_cache {
            eprintln!("[autotune] prefill gemm:{line} ({:.1} s)", started.elapsed().as_secs_f64());
            if let Some((path, desc)) = &cache {
                let tune: Vec<String> = picks.iter().map(|&(k, n, c, p)| format!("gemm.pick={k}:{n}:{c}:{p}")).collect();
                crate::vk::tunecache::store(path, desc, &tune, &line, started.elapsed().as_secs_f64());
            }
        }
        Ok(())
    }

    /// One token through the whole model at the current position.
    fn step(&mut self, token: u32) -> Result<()> {
        if self.pos >= self.capacity {
            return Err(HerbertError::Backend(format!("the conversation reached the {} reserved positions", self.capacity)));
        }
        // Qwen4: the token's n-gram rows into the mapped buffer the PLE projection reads.
        if let (Some(a4), Some(ng)) = (self.a.q4, self.ngram.first_mut()) {
            let n = self.config.qwen4.as_ref().map_or(0, |q| q.ple_dim);
            if self.tuning.ngram_prefetch != 0 {
                ng.prefetch(&[token]);
            }
            // SAFETY: `ple_e` is a mapped, coherent buffer of `ple_dim` 16-bit values; the GPU is idle.
            let out = unsafe { std::slice::from_raw_parts_mut(a4.ple_e.ptr as *mut u16, n) };
            ng.feed(token, out);
        }
        let io = self.a.io.ptr as *mut u32;
        // SAFETY: `io` is a mapped, coherent buffer of 16 bytes; the GPU is idle.
        unsafe {
            io.write_volatile(token);
            io.add(1).write_volatile(self.pos as u32);
            io.add(STATE_ROWS as usize).write_volatile(1);
        }
        let started = Instant::now();
        // Qwen4's QSA: past the dense positions, the step whose attention sees the positions its indexer selects.
        let sparse = matches!((&self.config.qwen4, self.cb_sparse != vk::CommandBuffer::null()), (Some(q), true) if self.pos >= q.dense_positions());
        let cb = if sparse { self.cb_sparse } else { self.cb };
        if self.stream.is_some() {
            self.submit_stream()?;
        } else if self.tuning.host_poll != 0 {
            self.gpu.submit_poll(cb)?;
        } else {
            self.gpu.submit_wait(cb)?;
        }
        self.argmax = unsafe { io.add(STATE_ARGMAX as usize).read_volatile() };
        self.pos += 1;
        // Qwen4's MTP: this row's streams, in the decode's buffer, can start its drafts.
        if let Some(m) = self.mtp.as_mut() {
            m.step_pos = Some(self.pos - 1);
        }
        let prof = if sparse { self.profile_sparse.as_mut() } else { self.profile.as_mut() };
        if let Some(p) = prof {
            p.collect(&self.gpu, started.elapsed().as_secs_f64(), 1, None, if sparse { "sparse" } else { "dense" })?;
        }
        Ok(())
    }

    /// Forget the profiled steps so far (after a warm-up).
    pub fn clear_profile(&mut self) {
        for p in [&mut self.profile, &mut self.profile_prefill, &mut self.profile_sparse].into_iter().flatten() {
            p.each.clear();
            p.steps.clear();
            p.totals.clear();
            p.walls.clear();
            p.rows.clear();
            p.calls.clear();
        }
    }

    /// The profiles so far (prefill blocks, decode steps): per kernel, calls
    /// per step, median time per step and share of the median step, with the
    /// host's wall time beside the GPU's. `None` when not profiling.
    pub fn profile_report(&self) -> Option<String> {
        let d = self.profile.as_ref()?;
        let mut out = String::new();
        if let Some(p) = &self.profile_prefill {
            out.push_str(&p.report());
        }
        out.push_str(&d.report());
        if let Some(p) = &self.profile_sparse {
            out.push_str(&p.report());
        }
        Some(out)
    }

    fn read_logits(&mut self) {
        if !self.need_logits {
            return;
        }
        let n = self.logits_cpu.len();
        // SAFETY: the host buffer holds `vocab` bf16 written before the fence.
        unsafe { std::ptr::copy_nonoverlapping(self.a.logits_host.ptr as *const u16, self.logits_cpu.as_mut_ptr(), n) };
    }

    /// The positions a prompt may be cut at, its calls then giving the bits of one call (herbert-serve's snapshots are taken
    /// on them, `Backend::block_align`): the chunks of [`dntc::C`] rows, counted from position 0, that the block's recurrence
    /// rounds its state on (`rec.chunk=4` at the start of each chunk, `rec.chunk=3` after its last row), a call's blocks
    /// starting on them ([`Engine::block_rows`]), and with them the attention's tiles of queries and the GEMMs' rows (the
    /// rows of a block computed alike wherever it starts: RTX 4080, Qwen3.5-2B, a prompt of 2 000 tokens cut on any
    /// multiple of 32, the logits, the DeltaNet's states and the K/V of one call, bit for bit). With the state in f32
    /// (`state=f32`) nothing rounds it: the tensor-core recurrence still needs its chunks on those positions (32), the
    /// row-by-row ones (`rec.chunk=3`, `rec.chunk=0`) give the bits of one call cut anywhere (1; same probe, every cut of
    /// 300 tokens). 1 also token by token (the decode stores the state after every token), for the 16-bit state of
    /// `rec.chunk=0` (kept in f32 over the whole block, rounded where a call ends), and for blocks that are not a multiple of
    /// the chunk (`--tune prefill.block`).
    pub fn block_align(&self) -> usize {
        let rounds = match self.tuning.rec_chunk {
            4 => true,
            3 => self.tuning.rec_stage == 0 && !crate::spv::state_f32(),
            _ => false,
        };
        if self.kp.is_some() && rounds && self.tuning.prefill_block.is_multiple_of(dntc::C) {
            dntc::C as usize
        } else {
            1
        }
    }

    /// The rows of the blocks of a call of `n` tokens at the current position: `prefill.block` each, after a first one up to
    /// the next multiple of [`Engine::block_align`] when the call starts off it (a request that continues the live state where
    /// its answer ended), so that the blocks of every call start on the positions the state is rounded on.
    fn block_rows(&self, n: usize) -> Vec<usize> {
        // Qwen4's QSA: the blocks end at the dense positions' end; past it the prompt goes row by row through the decode's
        // sparse step (each row its own selection).
        if let (Some(q), true) = (&self.config.qwen4, self.qsa.is_some()) {
            let dense = q.dense_positions();
            let before = dense.saturating_sub(self.pos).min(n);
            let mut rows = if before > 0 { self.block_rows_plain(before) } else { Vec::new() };
            // Under `--profile` too: the block's query pool grows to its operations ([`Profile::ensure`]).
            if self.tuning.qsa_rows != 0 {
                // Past them, blocks again (`qsa.rows`), each row's attention over its own selection.
                let bs = (self.tuning.prefill_block as usize).max(1);
                let mut left = n - before;
                while left > 0 {
                    rows.push(left.min(bs));
                    left -= left.min(bs);
                }
            } else {
                rows.extend(std::iter::repeat_n(1, n - before));
            }
            return rows;
        }
        self.block_rows_plain(n)
    }

    fn block_rows_plain(&self, n: usize) -> Vec<usize> {
        let (a, bs) = (self.block_align(), (self.tuning.prefill_block as usize).max(1));
        let head = ((a - self.pos % a) % a).min(n);
        let mut rows = if head > 0 { vec![head] } else { Vec::new() };
        let mut left = n - head;
        while left > 0 {
            rows.push(left.min(bs));
            left -= left.min(bs);
        }
        rows
    }

    /// LFM3-VL's tower `(patch, merge, max soft tokens)`, `None` without one (or without the prefill's blocks, which feed its
    /// soft tokens).
    pub fn vision(&self) -> Option<(usize, usize, usize)> {
        let v = self.lfm3_vision.as_ref()?;
        (self.kp.is_some() && self.tuning.prefill_block > 1).then(|| (v.cfg.patch_size, v.cfg.merge, v.cfg.max_soft()))
    }

    /// LFM3-VL: the soft tokens of an `h × w` image (`smart_resize`), `None` for another model.
    pub fn image_soft_tokens(&self, h: usize, w: usize) -> Option<std::result::Result<usize, String>> {
        self.lfm3_vision.as_ref().map(|v| v.cfg.soft_tokens(h, w))
    }

    /// LFM3-VL's image (`rgb`: `h` rows of `w` pixels): through its tower and projector, the `soft` tokens fed at the
    /// current position as ordinary causal positions, by the prefill's blocks ([`Engine::block_rows`]) with the embedding
    /// gather reading their table. The tower is uploaded at the first image. `HERBERT_VK_FEATS=FILE` writes the soft
    /// tokens in f32, `HERBERT_VISION_TIMES=1` the times.
    pub fn prefill_image(&mut self, rgb: &[u8], h: usize, w: usize, soft: usize) -> Result<()> {
        if self.vision().is_none() {
            return Err(HerbertError::Backend("this checkpoint has no vision tower this engine serves (or no prefill blocks)".into()));
        }
        if self.pos + soft > self.capacity {
            return Err(HerbertError::Backend(format!("the conversation reached the {} reserved positions", self.capacity)));
        }
        self.stream_quiet()?;
        let psg = self.tuning.prefill_wave(&self.gpu);
        let hidden = self.config.hidden_size;
        let v = self.lfm3_vision.as_mut().expect("LFM3-VL");
        if v.tower.is_none() {
            v.tower = Some(crate::vk::lfm3_vision::Lfm3Tower::load(&self.gpu, &mut self.arena, &v.dir, v.cfg.clone(), hidden, psg)?);
        }
        let tower = v.tower.as_mut().expect("the tower");
        let (gw, gh, got, prep, tower_s) = tower.encode(&self.gpu, &self.tuning, rgb, h, w)?;
        if got != soft {
            return Err(HerbertError::Backend(format!("the tower made {got} soft tokens, the server counted {soft}")));
        }
        let table = tower.table;
        if let Some(path) = std::env::var_os("HERBERT_VK_FEATS") {
            let bytes = self.arena.download(&self.gpu, table, 0, got * hidden * 2)?;
            let f: Vec<u8> = bytes.chunks_exact(2).flat_map(|b| crate::core::half16::to_f32(u16::from_le_bytes([b[0], b[1]])).to_le_bytes()).collect();
            std::fs::write(path, f)?;
        }
        let t = Instant::now();
        let pipe = self.pipe_of(pf::embed_rows(hidden as u32, psg))?;
        self.media = Some((pipe, table));
        let rows: Vec<u32> = (0..got as u32).collect();
        let mut fed = Ok(());
        let mut at = 0;
        for r in self.block_rows(got) {
            fed = self.block(&rows[at..at + r], false);
            if fed.is_err() {
                break;
            }
            at += r;
        }
        self.media = None;
        fed?;
        if std::env::var_os("HERBERT_VISION_TIMES").is_some() {
            eprintln!(
                "[vision] {w}×{h} → {gw}×{gh} patches → {soft} soft tokens: preparation {:.1} ms, tower {:.1} ms, fed {:.1} ms",
                prep * 1e3,
                tower_s * 1e3,
                t.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(())
    }

    /// Append the tokens; the greedy token of the last one. By blocks of
    /// `prefill.block` rows ([`Engine::block_rows`]) when the block kernels are
    /// mounted, else one token at a time through the decode step.
    pub fn prefill(&mut self, ids: &[u32]) -> Result<u32> {
        // The blocks and rows of `prefill_until` (Qwen4: the n-gram rows read ahead, the QSA's sparse rows), never stopped.
        if !(self.kp.is_some() && self.tuning.prefill_pipe != 0 && self.profile_prefill.is_none()) {
            return self.prefill_until(ids, &mut || false).map(|t| t.expect("never stopped"));
        }
        self.stream_quiet()?;
        self.blocks_queued(ids, true)?;
        self.read_logits();
        Ok(self.argmax)
    }

    /// [`Engine::prefill`], `stop` asked before every block (every token without the block kernels): once it says so, `None`,
    /// the conversation then the positions fed until there. The blocks are those of [`Engine::prefill`]
    /// ([`Engine::block_rows`]), each submitted and waited on alone.
    pub fn prefill_until(&mut self, ids: &[u32], stop: &mut dyn FnMut() -> bool) -> Result<Option<u32>> {
        self.stream_quiet()?;
        // Qwen4: the whole prompt's n-gram rows asked of the disk at once (`ngram.prefetch`, default 1).
        if self.tuning.ngram_prefetch != 0 {
            if let Some(ng) = self.ngram.first() {
                ng.prefetch(ids);
            }
        }
        let rows = if self.kp.is_none() { vec![1; ids.len()] } else { self.block_rows(ids.len()) };
        let mut at = 0;
        for (i, &r) in rows.iter().enumerate() {
            if stop() {
                return Ok(None);
            }
            let block = &ids[at..at + r];
            at += r;
            // Qwen4's QSA: past the dense positions, the prompt's rows through the decode's sparse step.
            let sparse = self.qsa.is_some() && self.tuning.qsa_rows == 0 && self.config.qwen4.as_ref().is_some_and(|q| self.pos >= q.dense_positions());
            if self.kp.is_none() || sparse {
                let t = Instant::now();
                self.step(block[0])?;
                if sparse && std::env::var_os("HERBERT_VK_QSA_TIME").is_some() && (self.pos % 256 == 0) {
                    eprintln!("[qsa] prompt row at {}: {:.2} ms", self.pos, t.elapsed().as_secs_f64() * 1e3);
                }
            } else if self.tuning.prefill_pipe != 0 && self.profile_prefill.is_none() {
                self.blocks_queued(block, i + 1 == rows.len())?;
            } else {
                self.block(block, i + 1 == rows.len())?;
            }
        }
        self.read_logits();
        Ok(Some(self.argmax))
    }

    /// Every block of the prompt recorded first, each writing its own tokens
    /// and position into the device's buffers, then submitted at once and
    /// waited on once (`prefill.pipe=1`): no host round trip between blocks.
    /// A block split in segments (`prefill.split`) queues its segments too.
    /// The head runs on the last block when `last`.
    fn blocks_queued(&mut self, ids: &[u32], last: bool) -> Result<()> {
        if self.pos + ids.len() > self.capacity {
            return Err(HerbertError::Backend(format!("the conversation reached the {} reserved positions", self.capacity)));
        }
        let t0 = Instant::now();
        let rows = self.block_rows(ids.len());
        let n = rows.len();
        let mut cbs = Vec::new();
        let mut pos = self.pos;
        // `prefill.pipe=2`: each block submitted as soon as it is recorded, the
        // next one recorded while the GPU runs it; one fence, on the last.
        let eager = self.tuning.prefill_pipe == 2;
        let mut sent = 0;
        let mut run = Ok(());
        // `prefill.pipe=3`: the same by pieces of `PIPE_OPS` operations, so the
        // GPU starts after the first piece is recorded, not the first block.
        let piece = if self.tuning.prefill_pipe == 3 { PIPE_OPS } else { usize::MAX };
        let eager = eager || self.tuning.prefill_pipe == 3;
        let mut at = 0;
        for (i, &r) in rows.iter().enumerate() {
            let block = &ids[at..at + r];
            at += r;
            let ops = self.prefill_ops(block.len() as u32, last && i + 1 == n);
            for (s, segment) in ops.split(|op| matches!(op, Op::Split)).enumerate() {
                for (k, part) in segment.chunks(piece.min(segment.len().max(1))).enumerate() {
                    let inline = if s == 0 && k == 0 { Some((block, pos as u32)) } else { None };
                    cbs.push(self.record(part, false, None, 0, false, inline)?);
                    if eager && run.is_ok() && !(i + 1 == n && k + 1 == segment.len().div_ceil(piece.min(segment.len().max(1)))) {
                        run = self.gpu.submit(&cbs[sent..], false);
                        sent = cbs.len();
                    }
                }
            }
            pos += block.len();
        }
        let t1 = Instant::now();
        if run.is_ok() {
            run = self.gpu.submit(&cbs[sent..], true);
        }
        if run.is_err() {
            unsafe { self.gpu.device.device_wait_idle().ok() };
        }
        for &cb in &cbs {
            self.gpu.free(cb);
        }
        run?;
        if self.host_time {
            eprintln!("[host] {n} blocks queued, {} rows: record {:.3} ms, submit+wait {:.3} ms", ids.len(), (t1 - t0).as_secs_f64() * 1e3, t1.elapsed().as_secs_f64() * 1e3);
        }
        let io = self.a.io.ptr as *const u32;
        // SAFETY: the last block's CopyOut wrote the state into the coherent io buffer before the fence.
        self.argmax = unsafe { io.add(STATE_ARGMAX as usize).read_volatile() };
        self.pos = pos;
        Ok(())
    }

    /// One prefill block: its operations recorded, submitted, waited on; the
    /// head runs on the `last` one only.
    fn block(&mut self, ids: &[u32], last: bool) -> Result<()> {
        let m = ids.len();
        if self.pos + m > self.capacity {
            return Err(HerbertError::Backend(format!("the conversation reached the {} reserved positions", self.capacity)));
        }
        // Qwen4: each row's n-gram rows into the mapped buffer the PLE projection reads, the history moved over the block.
        if let (Some(a4), Some(ng)) = (self.a.q4, self.ngram.first_mut()) {
            let n = self.config.qwen4.as_ref().map_or(0, |q| q.ple_dim);
            // SAFETY: `ple_e` is a mapped, coherent buffer of `rows · ple_dim` 16-bit values (m ≤ rows); the GPU is idle.
            let out = unsafe { std::slice::from_raw_parts_mut(a4.ple_e.ptr as *mut u16, m * n) };
            // The block's rows copied by several threads (`ngram.threads`, default 32): a cold table's reads overlap.
            ng.feed_rows(ids, out, self.tuning.ngram_threads as usize);
        }
        self.sparse_block = self.qsa.is_some() && self.config.qwen4.as_ref().is_some_and(|q| self.pos >= q.dense_positions());
        let ops = self.prefill_ops(m as u32, last);
        self.sparse_block = false;
        let p0 = self.pos;
        self.run_ops(ids, ops)?;
        if let Some(am) = self.a.moe.filter(|_| std::env::var_os("Q36_ROUTES").is_some() || (self.profile_prefill.is_some() && std::env::var_os("Q4_ROUTES_IN_PROFILE").is_some())) {
            let stride = (self.tuning.prefill_block as usize + 1) * 256;
            if self.config.moe.is_some_and(|mc| mc.num_experts == 256) && am.lists.mapped()
                && am.lists.size as usize >= 4 * stride * self.config.num_layers {
                for l in 0..self.config.num_layers {
                    // SAFETY: mapped coherent memory after submit_wait, range checked above.
                    let counts = unsafe { std::slice::from_raw_parts((am.lists.ptr as *const u32).add(l*stride),256) };
                    eprintln!("[q36_routes] {p0} {m} {l} {counts:?}");
                }
            }
        }
        // Qwen4's MTP: its layer over the block's rows (its K/V), the last one left for the next token.
        if self.mtp_w.is_some() {
            self.mtp_block(ids, p0)?;
        }
        Ok(())
    }

    /// A block's operations `ops` over the tokens `ids` at the current position: the tokens and the position written, the
    /// segments recorded and submitted one by one, the position moved past the block.
    fn run_ops(&mut self, ids: &[u32], ops: Vec<Op>) -> Result<()> {
        let m = ids.len();
        let io = self.a.io.ptr as *mut u32;
        // SAFETY: mapped coherent host buffers sized for the block; the GPU is idle.
        unsafe {
            std::ptr::copy_nonoverlapping(ids.as_ptr(), self.a.tokens_host.ptr as *mut u32, m);
            io.write_volatile(ids[m - 1]);
            io.add(1).write_volatile(self.pos as u32);
            io.add(STATE_ROWS as usize).write_volatile(m as u32);
        }
        // Under `--profile`: a query after each operation, the pool grown to the block's (a sparse block has many more).
        let kind = if self.qsa.is_some() && self.config.qwen4.as_ref().is_some_and(|q| self.pos >= q.dense_positions()) { "sparse" } else { "dense" };
        if let Some(p) = self.profile_prefill.as_mut() {
            p.ensure(&self.gpu, ops.len())?;
        }
        let pool = self.profile_prefill.as_ref().map(|p| p.pool);
        let started = Instant::now();
        // One submission per segment (`prefill.split`): a long one can trip
        // the driver's watchdog (amdgpu: DEVICE_LOST).
        let mut base = 0u32;
        let (mut rec, mut run_t) = (0.0, 0.0);
        let trace = std::env::var_os("Q4_LAYER_DIR").filter(|_| self.a.q4.is_some() && self.pos == 0 && m == 256);
        if trace.is_some() && (self.tuning.prefill_split > 0 || self.config.num_layers != 40 || self.config.hidden_size != 2048) {
            return Err(HerbertError::Config("layer capture requires Qwen4 35B and prefill.split=0".into()));
        }
        for (n, segment) in ops.split(|op| matches!(op, Op::Split)).enumerate() {
            let t0 = Instant::now();
            let cb = self.record(segment, false, pool, base, n == 0, None)?;
            let t1 = Instant::now();
            let run = self.gpu.submit_wait(cb);
            rec += (t1 - t0).as_secs_f64();
            run_t += t1.elapsed().as_secs_f64();
            self.gpu.free(cb);
            run?;
            if let Some(dir) = &trace {
                if n < 40 {
                    let hx = self.a.q4.expect("Qwen4").hx;
                    let mut out = Vec::new();
                    for i in [0u64,1,16,127,255] {
                        if n == 39 && i != 255 { continue; }
                        out.extend(self.arena.download(&self.gpu,hx,i*8192*4,8192*4)?);
                    }
                    let file = PathBuf::from(dir).join(format!("layer{n}.f32"));
                    if !file.exists() { std::fs::write(file,out)?; }
                }
            }
            base += segment.len() as u32 + 1;
        }
        if self.host_time {
            eprintln!("[host] block of {m} rows: ops {:.3} ms, record {:.3} ms, submit+wait {:.3} ms", (started.elapsed().as_secs_f64() - rec - run_t) * 1e3, rec * 1e3, run_t * 1e3);
        }
        self.argmax = unsafe { io.add(STATE_ARGMAX as usize).read_volatile() };
        self.pos += m;
        if self.profile_prefill.is_some() {
            let names: Vec<String> = ops.iter().map(|op| self.op_name(op)).collect();
            let p = self.profile_prefill.as_mut().expect("prefill profile");
            p.collect(&self.gpu, started.elapsed().as_secs_f64(), m, Some(&names), kind)?;
        }
        Ok(())
    }

    /// A pipeline built after the load (the perplexity's), or the one already built under the same name.
    fn pipe_of(&mut self, e: Emitted) -> Result<usize> {
        if let Some(i) = self.pipes.iter().position(|p| p.name == e.name) {
            return Ok(i);
        }
        self.pipes.push(Pipeline::new(&self.gpu, &e)?);
        Ok(self.pipes.len() - 1)
    }

    /// The perplexity's terms of `ids` from position 0 (the states reset), by blocks of `prefill.block` rows: per row `r <
    /// len − 1`, `(−log p(ids[r + 1] | ids[..=r]), whether ids[r + 1] is the argmax)`. After each block's layers, the final norm
    /// over every row, the head (the quantised GEMM against the head's copy when the prefill runs them, else the 16-bit GEMM)
    /// into `[rows][vocab]` logits, and Gemma's `nll_rows` (no soft cap): what `llama-perplexity` scores.
    pub fn score_block(&mut self, ids: &[u32]) -> Result<Vec<(f32, bool)>> {
        self.stream_quiet()?;
        let n = ids.len();
        let rows = self.tuning.prefill_block as usize;
        if self.config.qwen4.is_some() {
            return Err(HerbertError::Backend("score_block: not written for Qwen4 (its last mixer of the streams, its n-gram rows)".into()));
        }
        if self.kp.is_none() || n < 2 || n > self.capacity {
            return Err(HerbertError::Backend(format!("score_block: {n} tokens, the batched prefill (prefill.block > 1) and at most {} positions", self.capacity)));
        }
        let (h, vocab) = (self.config.hidden_size as u32, self.config.vocab_size as u32);
        if self.score.is_none() {
            let (gpu, a) = (&self.gpu, &mut self.arena);
            self.score = Some(Score {
                target_host: a.alloc(gpu, rows as u64 * 4, Place::Host)?,
                target: a.alloc(gpu, rows as u64 * 4, Place::Device)?,
                logits: a.alloc(gpu, rows as u64 * vocab as u64 * 2, Place::Device)?,
                out: a.alloc(gpu, rows as u64 * 8, Place::Device)?,
                out_host: a.alloc(gpu, rows as u64 * 8, Place::Host)?,
            });
        }
        let psg = self.tuning.prefill_wave(&self.gpu);
        let norm = self.kp.as_ref().expect("prefill pipelines").norm;
        let nll = self.pipe_of(crate::vk::gemma_kernels::nll_rows(vocab, 0.0, psg))?;
        self.reset()?;
        let mut terms = Vec::with_capacity(n - 1);
        for (bi, block) in ids.chunks(rows).enumerate() {
            let (r0, m) = (bi * rows, block.len());
            let mm = m as u32;
            let sc = self.score.as_ref().expect("score");
            let (target_host, target, logits, out, out_host) = (sc.target_host, sc.target, sc.logits, sc.out, sc.out_host);
            // SAFETY: mapped coherent host buffer of `rows` words; the GPU is idle.
            unsafe {
                let tp = target_host.ptr as *mut u32;
                for r in 0..m {
                    tp.add(r).write_volatile(ids.get(r0 + r + 1).copied().unwrap_or(0));
                }
            }
            let (a, w) = (&self.a, &self.w);
            let (x, xn, xq, xs, state, final_norm, lm_head) = (a.x, a.xn, a.xq, a.xs, a.state, w.final_norm, w.lm_head);
            // The head: the quantised GEMM against the head's copy, or the 16-bit cooperative-matrix GEMM.
            let mut head = Vec::new();
            if self.qprefill {
                let (f, qb, so) = self.copy_of(lm_head).expect("the head's copy");
                let spec = QSpec::of(&self.tuning, &self.gpu, psg, f, h, vocab, m >= 1024, Out::Bf16)
                    .ok_or_else(|| HerbertError::Backend(format!("score_block: no quantised GEMM takes the head {h}x{vocab}")))?;
                let (bm, bn) = spec.tile();
                let (quant, gemm) = (spec.quant(), spec.gemm());
                let (quant, gemm) = (self.pipe_of(quant)?, self.pipe_of(gemm)?);
                head.push(Op::Dispatch { pipe: quant, ranges: vec![Range::whole(xn), Range::whole(xq), Range::whole(xs)], groups: mm });
                head.push(Op::Dispatch {
                    pipe: gemm,
                    ranges: vec![Range::whole(state), Range::part(qb, 0, so), Range::whole(xq), Range::whole(logits), Range::whole(xs), Range::part(qb, so, qb.size - so)],
                    groups: pf::gemm_u8_groups(mm, vocab, bm, bn),
                });
            } else if self.tuning.gemm >= 1 && !self.embed_q {
                let tile = self.tuning.coop_for(h, vocab);
                let e = pf::gemm_coop(h, vocab, Out::Bf16, self.tuning.gemm_wave, tile, rows as u32, crate::spv::COOP_HALF, self.tuning.gemm_mfirst != 0);
                let pipe = self.pipe_of(e)?;
                let mut ranges = vec![Range::whole(state), Range::whole(lm_head), Range::whole(xn), Range::whole(logits)];
                if tile.stage > 0 {
                    ranges.extend([Range::whole(xn), Range::whole(lm_head)]);
                }
                head.push(Op::Dispatch { pipe, ranges, groups: pf::gemm_coop_groups(mm, vocab, tile) });
            } else {
                return Err(HerbertError::Backend("score_block: the head needs the quantised GEMMs or the 16-bit cooperative-matrix GEMM (gemm >= 1)".into()));
            }
            let mut ops = self.prefill_ops(mm, false);
            let copy_out = ops.pop().expect("CopyOut");
            ops.push(Op::Copy { src: target_host, dst: target, size: m as u64 * 4 });
            ops.push(Op::Dispatch { pipe: norm, ranges: vec![Range::whole(x), Range::whole(final_norm), Range::whole(xn)], groups: mm });
            ops.extend(head);
            ops.push(Op::Dispatch { pipe: nll, ranges: vec![Range::whole(logits), Range::whole(target), Range::whole(out)], groups: mm });
            ops.push(Op::Copy { src: out, dst: out_host, size: m as u64 * 8 });
            ops.push(copy_out);
            self.run_ops(block, ops)?;
            // SAFETY: the block's copy wrote `2m` f32 before the fence.
            let v = unsafe { std::slice::from_raw_parts(out_host.ptr as *const f32, 2 * m) };
            for r in 0..m {
                if r0 + r + 1 < n {
                    terms.push((v[2 * r], v[2 * r + 1] > 0.5));
                }
            }
        }
        Ok(terms)
    }

    /// Decode from `first`: after each token the callback receives the argmax
    /// and the logits and returns the next token, or `None` to stop. At
    /// `max_steps` the callback's last token is not fed. Returns the tokens fed.
    pub fn generate(&mut self, first: u32, max_steps: usize, f: &mut dyn FnMut(u32, &[u16]) -> Result<Option<u32>>) -> Result<usize> {
        let mut token = first;
        let mut fed = 0;
        while fed < max_steps {
            self.step(token)?;
            fed += 1;
            self.read_logits();
            match f(self.argmax, &self.logits_cpu)? {
                Some(next) => token = next,
                None => break,
            }
        }
        Ok(fed)
    }

    /// The logits of the last step — zeros when the engine was loaded without
    /// [`Options::logits`] (greedy decoding reads only the argmax).
    pub fn logits(&self) -> &[u16] {
        &self.logits_cpu
    }

    /// The hidden state of the last position after the final norm (what the head reads: an embedding model's vector), in
    /// the 16-bit format: the last prefill block writes it at the start of `xn`. Not after the decode step, whose head may
    /// take the norm in (`fused_norm`): an error without the block kernels, which feed a prompt by decode steps.
    /// Prompts end with the final norm of their last row, not the head (an embedding model or a reranker read from
    /// [`Engine::final_hidden`]): the argmax and the logits of a prefill are then not computed.
    pub fn set_hidden_only(&mut self, on: bool) {
        self.hidden_only = on;
    }

    /// Whether [`Engine::prefill_inputs`] runs here: the tensor-core prefill attention without a DeltaNet, a block of rows.
    pub fn batches_inputs(&self) -> bool {
        self.kp.is_some() && self.delta_states.is_empty() && self.tuning.sdpa_prefill == 2 && !self.config.attn_output_gate && self.tuning.prefill_block > 1
    }

    /// The rows a block of [`Engine::prefill_inputs`] holds at most.
    pub fn inputs_rows(&self) -> usize {
        (self.tuning.prefill_block as usize).min(self.capacity)
    }

    /// Several inputs from position 0 in one block (their rows one after the other, `ids` their tokens, `lens` the rows of
    /// each, at most [`Engine::inputs_rows`] in all), each attending to its own rows and rotated at its own positions: the
    /// final norm of each input's last row (as [`Engine::final_hidden`] after [`Engine::prefill`] of that input alone, `xn`).
    /// The K/V caches are left as the block wrote them; the position back at 0.
    pub fn prefill_inputs(&mut self, ids: &[u32], lens: &[usize]) -> Result<Vec<Vec<u16>>> {
        if !self.batches_inputs() {
            return Err(HerbertError::Backend("prefill_inputs: the tensor-core prefill attention and no DeltaNet".into()));
        }
        let m = ids.len();
        if m == 0 || m > self.inputs_rows() || lens.iter().sum::<usize>() != m || lens.contains(&0) {
            return Err(HerbertError::Backend(format!("prefill_inputs: {m} rows, {} at most", self.inputs_rows())));
        }
        self.stream_quiet()?;
        if self.seg.is_none() {
            let attn = AttnShape::from_config(&self.config, self.capacity.min(self.config.max_position_embeddings));
            let psg = self.tuning.prefill_wave(&self.gpu);
            let rope = self.pipe_of(super::prefill::qk_rope_append_rows_seg(attn, psg, true))?;
            let sdpa = self.pipe_of(super::fatc::sdpa_tc_seg(attn, super::fatc::wave(&self.gpu), self.tuning.sdpa_bk, self.tuning.sdpa_qt, self.tuning.sdpa_qreg != 0, crate::spv::COOP_HALF, true))?;
            let sb = self.arena.alloc(&self.gpu, self.tuning.prefill_block as u64 * 4, Place::Device)?;
            self.seg = Some((rope, sdpa, sb));
        }
        let sb = self.seg.expect("seg").2;
        let mut first = Vec::with_capacity(m);
        let mut at = 0u32;
        for &n in lens {
            first.extend(std::iter::repeat_n(at, n));
            at += n as u32;
        }
        self.arena.upload(&self.gpu, sb, 0, crate::core::bf16::as_bytes(&first))?;
        self.pos = 0;
        self.seg_lens = Some(lens.to_vec());
        let ops = self.prefill_ops(m as u32, true);
        self.seg_lens = None;
        let ran = self.run_ops(ids, ops);
        self.pos = 0;
        ran?;
        let h = self.config.hidden_size;
        let bytes = self.arena.download_staged(&self.gpu, self.a.xn, 0, lens.len() * h * 2)?;
        Ok(bytes.chunks_exact(h * 2).map(|r| r.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()).collect())
    }

    pub fn final_hidden(&mut self) -> Result<Vec<u16>> {
        if self.kp.is_none() {
            return Err(HerbertError::Backend("the final hidden state needs the prefill's block kernels".into()));
        }
        let h = self.config.hidden_size;
        let bytes = self.arena.download(&self.gpu, self.a.xn, 0, h * 2)?;
        Ok(bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe { self.gpu.device.device_wait_idle().ok() };
        if let Some(t) = self.lfm3_vision.as_mut().and_then(|v| v.tower.as_mut()) {
            t.destroy(&self.gpu);
        }
        if self.cb != vk::CommandBuffer::null() {
            self.gpu.free(self.cb);
        }
        if self.cb_sparse != vk::CommandBuffer::null() {
            self.gpu.free(self.cb_sparse);
        }
        if let Some(m) = self.mtp.take() {
            m.free(&self.gpu);
        }
        if let Some(st) = self.stream.take() {
            for cb in st.segs.into_iter().flatten() {
                self.gpu.free(cb);
            }
            unsafe {
                if let Some(x) = self.gpu.xfer.as_ref() {
                    let copies: Vec<vk::CommandBuffer> = st.copies.iter().flatten().copied().collect();
                    if !copies.is_empty() {
                        self.gpu.device.free_command_buffers(x.pool, &copies);
                    }
                }
                self.gpu.device.destroy_semaphore(st.compute, None);
                self.gpu.device.destroy_semaphore(st.copy, None);
            }
        }
        for p in [&self.profile, &self.profile_prefill, &self.profile_sparse].into_iter().flatten() {
            unsafe { self.gpu.device.destroy_query_pool(p.pool, None) };
        }
        for p in &self.pipes {
            p.destroy(&self.gpu);
        }
        self.arena.destroy(&self.gpu);
    }
}

#[cfg(test)]
mod cache_file_tests {
    use super::*;

    fn options(q4_cache: Option<&str>) -> Options {
        Options { device: None, subgroup: None, capacity: 32768, dump_spv: None, tune: Vec::new(), profile: false, logits: true, q4_cache: q4_cache.map(PathBuf::from), gemm_cache: None }
    }

    #[test]
    fn the_autotune_never_writes_over_the_q4_cache() {
        let dir = Path::new("/models/gemma-4-E4B");
        let o = options(Some("/cache/gemma-e4b.q4"));
        let q4 = q4_cache_file(dir, &o, "gemma4_q4_0_v1.hvkq4").unwrap();
        let tune = tune_cache_file(dir, &o).unwrap();
        assert_ne!(q4, tune);
        assert_eq!(tune, PathBuf::from("/cache/gemma-e4b.q4.autotune.json"));
        assert_eq!(tune_cache_file(dir, &options(Some(""))), None);
    }
}
