//! Gemma-4 (E2B) on the device: the checkpoint uploaded, one decode step
//! recorded once and resubmitted for every token.
//!
//! The step is the plain, unfused sequence of the Hugging Face module — each
//! operation one dispatch — so that it can be read against `modeling_gemma4`
//! line by line and compared with it token by token; the prompt goes through
//! it token by token too. What it has that Qwen3.5 has not:
//! - the embedding scaled by `bf16(√hidden)`;
//! - four norms per layer, applied to the sub-layer outputs, plain `w·x̂`
//!   (not `1 + w`);
//! - per-head q/k norms with a weight, a v norm without one, RoPE per kind of
//!   layer (θ 1e4 on the whole head; θ 1e6 "proportional" on a quarter of the
//!   512-wide global heads), attention scale 1, a 512-position window on the
//!   sliding layers;
//! - the last 20 layers read the K/V of the last layer of their kind among the
//!   first 15 and have a double-wide MLP;
//! - the per-layer input branch: a second embedding table (looked up on the
//!   host, 4.7 GB of it stay in the mapping), a projection of the token's
//!   embedding, and per layer a gate/projection pair after the MLP;
//! - GeLU(tanh), a `layer_scalar` per layer, the logits soft-capped at 30.

use super::context::Gpu;
use super::engine::Options;
use super::gemma_kernels as gk;
use super::gemma_rows_kernels as rk;
use super::kernels as kn;
use super::moe_kernels as mk;
use super::memory::{Arena, Buffer, Place};
use super::pipeline::{Pipeline, Range};
use super::gemmcache;
use super::q4cache;
use super::quant::{quantize_q4, quantize_q8};
use super::tuning::Tuning;
use super::types::{Emitted, Out};
use crate::core::bf16::Bf16;
use crate::core::half16::{from_f32 as f32_to_half, to_f32 as half_to_f32};
use crate::core::error::{HerbertError, Result};
use crate::model::gemma::{GemmaCheckpoint, GemmaConfig, RopeKind, VisionConfig};
use ash::vk;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

mod audio;
pub(crate) mod batch;
/// EmbeddingGemma 2's encoder, on the same towers.
pub mod embed;
/// The Q4_0 GEMM's choice of kernel and tile, shared with the Qwen engine's prefill.
pub(crate) use batch::Q4Gemm;
pub(crate) use batch::{coop_q4_tile, tc_wave as batch_tc_wave};
mod vision;

/// A tower's linear (`raw` bf16 `[n][k]`) as Q4_0 on the device, registered by its f16 buffer in `map`; the sums of squares of
/// the weights and of the error are added to `ss`.
fn tower_q4(arena: &mut Arena, gpu: &Gpu, map: &mut HashMap<vk::Buffer, (Buffer, u64)>, f16: Buffer, raw: &[u8], n: usize, k: usize, ss: &mut (f64, f64)) -> Result<()> {
    let (bytes, so, sw, se) = quantize_q4(raw, n, k);
    ss.0 += sw;
    ss.1 += se;
    let qb = arena.alloc_with(gpu, &bytes, Place::Device)?;
    map.insert(f16.buf, (qb, so));
    Ok(())
}

struct GLayer {
    input_ln: Buffer,
    post_attn_ln: Buffer,
    pre_ff_ln: Buffer,
    post_ff_ln: Buffer,
    post_ple_ln: Buffer,
    layer_scalar: Buffer,
    /// `[q | k | v]` of a layer that produces K/V, `q` alone of one that shares.
    qkv: Buffer,
    q_norm: Buffer,
    k_norm: Option<Buffer>,
    o: Buffer,
    gate_up: Buffer,
    down: Buffer,
    ple_gate: Buffer,
    ple_proj: Buffer,
    /// The expert block (26B-A4B).
    pub(super) moe: Option<GMoe>,
}

/// A layer's expert block: `router.scale`, `router.per_expert_scale`, `router.proj` (16-bit, `[experts][hidden]`), the three norms
/// it adds, and the keys of the two expert stacks' copies (`[experts · 2 · inter][hidden]` and `[experts · hidden][inter]`, Q4_0
/// or int8 like the projections; no 16-bit copy).
#[derive(Clone, Copy)]
pub(super) struct GMoe {
    router_scale: Buffer,
    per_expert_scale: Buffer,
    router: Buffer,
    pre_ff_ln_2: Buffer,
    post_ff_ln_1: Buffer,
    post_ff_ln_2: Buffer,
    gate_up: Buffer,
    down: Buffer,
}

/// A layer's decode expert cache (`moe.cache`): the LRU's state (`moe_kernels::cache_state_words`) and the two pools on the device
/// (each the layout of its stack's copy over the slots, its scales at the offset).
#[derive(Clone, Copy)]
pub(super) struct ExpertCache {
    state: Buffer,
    gu_pool: (Buffer, u64),
    dn_pool: (Buffer, u64),
}

/// The expert block's views of one token: `h1` (the MLP's normed output, then the block's), the router's input and scores, the
/// route (`[2 · top_k]` words), the experts' gate·up (`[top_k][2 · inter]`) and outputs (`[top_k][hidden]`).
#[derive(Clone)]
struct MoeRows {
    h1: Range,
    xr: Range,
    scores: Range,
    route: Range,
    egu: Range,
    ey: Range,
    /// The experts' GeLU·up (`moe.gelu`, `[top_k][inter]`).
    eh: Range,
    /// The MLP's normed input when the norm is a kernel of its own (`moe.overlap` with `fuse.norm=0`).
    xm: Range,
    /// The route with the experts replaced by their cache slots (`moe.cache`).
    slot_route: Range,
    /// Two inputs quantised for `q4.dot=2` (`q4.pre`): words at 0, `(scale, Σq)` per block at 8192 bytes.
    qa: Range,
    qb: Range,
}

/// The words and the block scales of a [`MoeRows::qa`]-like buffer for an input of `n` values.
fn q8_parts(r: Range, n: usize) -> (Range, Range) {
    assert!(n <= 8192 && r.size >= 8192 + 2048, "q8_parts: {n} values");
    (Range { buf: r.buf, offset: r.offset, size: n as u64 }, Range { buf: r.buf, offset: r.offset + 8192, size: (n / 4) as u64 })
}


/// The views of the buffers one token (one row of an image block) works in.
#[derive(Clone)]
struct Rows {
    state: Range,
    x: Range,
    xn: Range,
    qkv: Range,
    q: Range,
    attn: Range,
    o_out: Range,
    gu: Range,
    hb: Range,
    pg: Range,
    ph: Range,
    ple_raw: Range,
    ple_proj: Range,
    ple_in: Range,
    /// The expert block's (26B-A4B; not the image block's rows).
    moe: Option<MoeRows>,
}

/// Rows of the largest image block: the soft tokens of one image.
pub const IMAGE_ROWS: usize = 280;
/// Bytes between two rows' states (a storage-buffer offset alignment's worth).
const STATE_STRIDE: u64 = 256;
/// Rows of [`GemmaEngine::keep_warm`]'s block: under the 16 a block needs to enter the pace, and few, since each row attends
/// to every position before it (Arc 140V, E4B: about 26 ms a row at the end of 32 768 positions).
pub const KEEP_WARM_ROWS: usize = 2;
/// Fewest text tokens the SIMT GEMM's devices (`prefill.split`) take as blocks; fewer go token by token. Raphael iGPU (RADV),
/// prompt tok/s, a block against token by token: E2B 26.2 / 16.2 at 38 tokens, 15.9 / 18.6 at 20; E4B 12.4–14.3 / 10.1 at 38,
/// 7.8 / 10.1 at 20; 12B 4.4 / 4.5 at 38, 2.6 / 4.1 at 20.
const SIMT_MIN_ROWS: usize = 32;
/// Seconds past which [`GemmaEngine::keep_warm`] runs no block from that position on: however few its rows, a block attends to
/// every position before them, one workgroup per row and head (RTX 4080: 17 ms at position 106, 60 ms at 21 515, for 2 rows
/// as for 8), and an idle step must stay small.
const KEEP_WARM_BLOCK_MAX: f64 = 0.1;
/// The token [`GemmaEngine::keep_warm`] feeds (`<bos>`); its K/V is overwritten by the next token fed.
const KEEP_WARM_TOKEN: u32 = 2;

/// The network: weights, caches, the pipelines built so far, and the methods
/// that record its operations over a set of [`Rows`].
/// `HERBERT_VK_PROFILE=1`: a GPU timestamp after every operation of the decode step, summed by kernel at exit.
struct Prof {
    pool: vk::QueryPool,
    names: Vec<String>,
    on: bool,
    /// Per operation of the step, its time in each step run (seconds).
    times: Vec<Vec<f64>>,
    /// The prefill blocks: the operations of the block being recorded, and per kernel the total time and count over all blocks.
    pf_on: bool,
    pf_names: Vec<String>,
    pf_total: HashMap<String, (f64, usize)>,
    pf_blocks: usize,
    pf_rows: usize,
    /// Per row count, the last block of that many rows: its kernels in the order first run, their time and dispatches (the
    /// per-block tables of the report, beside the totals that also sum the load's autotuning blocks).
    pf_each: Vec<(usize, Vec<(String, f64, usize)>)>,
    /// The head's operations (`cb_head`), timed after the step's when a step runs the head.
    head_names: Vec<String>,
    head_on: bool,
}

struct Net {
    /// The kinds of layer (head width, window) whose prefill attention kernel was named on the error stream (`[plan]`, once each).
    attn_told: Vec<(usize, u32)>,
    /// `HERBERT_VK_MOE_TRACE=FILE`: every layer's route copied to the host, the decode step's (`[layers][2 · top_k]` words) and a
    /// prefill block's (`[layers][rows][2 · top_k]`), appended to FILE after each step and block.
    moe_trace: Option<(Buffer, Option<Buffer>)>,
    /// `moe.cache`: per layer its decode expert cache (the layers whose experts are in the host's memory).
    expert_caches: Vec<Option<ExpertCache>>,
    prof: Option<Prof>,
    /// The next dispatches without the barrier after them (`moe.overlap`, `attn.overlap`): they touch disjoint memory, and the
    /// dispatch that closes the group keeps its barrier.
    unordered: bool,
    /// `norm.chain`: the previous layer's last kernel wrote this layer's input norm (or the final norm) into `xn`.
    xn_ready: bool,
    list: Vec<Pipeline>,
    by_key: HashMap<String, usize>,
    dump: Option<std::path::PathBuf>,
    c: GemmaConfig,
    cap: usize,
    sg: u32,
    /// The subgroup size of the prefill kernels (`prefill.sg`), and the suffix that keeps their pipelines apart from the decode's of the same name.
    pf_sg: u32,
    key_sfx: &'static str,
    eps: f32,
    tuning: Tuning,
    layers: Vec<GLayer>,
    caches: Vec<Option<(Buffer, Buffer)>>,
    /// `sdpa.vt`: the transposed copy of each cache layer's V (`[kv_head][hd][capacity]`), for the prefill's direct attention.
    vts: Vec<Option<Buffer>>,
    embed: Buffer,
    /// The embedding table cut by rows when it passes the bindings' range (`maxStorageBufferRange`; Intel's Windows driver
    /// stops at 1 023 MiB): each buffer and its rows, the first being `embed` (the key of its Q4 and int8 copies); empty when
    /// the table is one buffer.
    embed_split: Vec<(Buffer, usize)>,
    /// The int8 copies of the decode's weights, by their f16 buffer: the buffer (data, then the scales at the offset) and that offset.
    q8: HashMap<vk::Buffer, (Buffer, u64)>,
    /// The Q4_0 copies, keyed the same way (`weights.q4`); the decode reads them first.
    q4: HashMap<vk::Buffer, (Buffer, u64)>,
    /// The Q4_0 copies laid out by tiles of 64 columns and 64 of K (`gemm.tuile` with the weights or their scales), keyed
    /// the same way; the prefill's GEMM of a shape `gemm.tuile` names reads them.
    q4t: HashMap<vk::Buffer, (Buffer, u64)>,
    /// `q4.l2`: a second Q4_0 copy of the projections into the hidden size from a wider input (`o`, the MLP's `down`) in the
    /// interleaved layout 2 (`kernels::q4_interleave2`), read by the decode's plain matvecs; the prefill keeps the first.
    q4l2: HashMap<vk::Buffer, Buffer>,
    /// The prefill's quantised activations (`[rows][k]` bytes) and their `(scale, Σq)` per row.
    s8_x: Option<(Buffer, Buffer)>,
    /// The 16-bit copies of the projections are on the device (`weights.drop` did not leave them out).
    f16_kept: bool,
    /// The 16-bit copies laid out by `prefill::retile16` (`gemm.coopq4rt`): only `gemm.coopq4r` may read them then.
    w_tiled: bool,
    /// `HERBERT_Q4R_XASW=1` (measurement): X laid out by `prefill::retile_xasw` before each `gemm.coopq4r` GEMM (rows × the
    /// widest K, f16).
    x_asw: Option<Buffer>,
    /// `HERBERT_Q4R_XASWP=1` with `x_asw`: the norms and the GELU before a GEMM write that layout too (no `retile_xasw` pass).
    /// `x_asw_of` names the buffer and K `x_asw` holds the copy of; any other dispatch clears it.
    x_asw_prod: bool,
    x_asw_of: Option<(vk::Buffer, u32)>,
    final_norm: Buffer,
    ple_model_proj: Buffer,
    ple_proj_norm: Buffer,
    scores: Buffer,
    /// The slices of the split attention of one token (`sdpa.split`).
    partial: Buffer,
    /// The argmax of the logits on the device: the first pass's `(max, index)` per chunk, and the result (word 2).
    arg_partial: Buffer,
    arg_out: Buffer,
    image: Buffer,
    sliding_cos: Buffer,
    sliding_sin: Buffer,
    full_cos: Buffer,
    full_sin: Buffer,
}

fn whole(b: Buffer) -> Range {
    Range::whole(b)
}

fn part(b: Buffer, elems: usize, at: usize) -> Range {
    Range::part(b, (at * 2) as u64, (elems * 2) as u64)
}

fn sub(r: Range, elems: usize, at: usize) -> Range {
    assert!(((at + elems) * 2) as u64 <= r.size, "sub-range past the end");
    Range { buf: r.buf, offset: r.offset + (at * 2) as u64, size: (elems * 2) as u64 }
}

impl Net {
    fn get(&mut self, gpu: &Gpu, key: String, make: impl FnOnce() -> Emitted) -> Result<usize> {
        if let Some(&i) = self.by_key.get(&key) {
            return Ok(i);
        }
        let e = make();
        crate::spv::dump(self.dump.as_deref(), &e.name, &e.words);
        self.list.push(Pipeline::new(gpu, &e)?);
        self.by_key.insert(key, self.list.len() - 1);
        Ok(self.list.len() - 1)
    }

    fn run(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, mut key: String, make: impl FnOnce() -> Emitted, ranges: &[Range], groups: u32) -> Result<()> {
        key.push_str(self.key_sfx);
        self.x_asw_of = None;
        let i = self.get(gpu, key, make)?;
        if self.unordered {
            self.list[i].dispatch_unordered(gpu, cb, ranges, groups);
        } else {
            self.list[i].dispatch(gpu, cb, ranges, groups);
        }
        if let Some(p) = self.prof.as_mut().filter(|p| p.on) {
            p.names.push(self.list[i].name.clone());
            unsafe { gpu.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, p.pool, p.names.len() as u32) };
        } else if let Some(p) = self.prof.as_mut().filter(|p| p.head_on) {
            p.head_names.push(format!("head:{}", self.list[i].name));
            unsafe { gpu.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, p.pool, (p.names.len() + p.head_names.len()) as u32) };
        } else if let Some(p) = self.prof.as_mut().filter(|p| p.pf_on) {
            p.pf_names.push(self.list[i].name.clone());
            unsafe { gpu.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, p.pool, p.pf_names.len() as u32) };
        }
        Ok(())
    }

    /// The rows per subgroup of a Q4 matvec of `n` outputs: `rows`, halved while the matvec has fewer than `matvec.q4wg`
    /// workgroups.
    fn q4_rows(&self, rows: u32, n: usize) -> u32 {
        let want = self.tuning.matvec_q4_wg;
        let mut r = rows;
        while want > 0 && r > 1 && kn::matvec_groups(n as u32, self.sg, r) < want {
            r /= 2;
        }
        r
    }

    /// The `q4.*` options for a Q4_0 matvec with input `pre` (`dot` on plain inputs only); none for other weights.
    /// `q4.dot=4` picks per shape: 3 (each lane quantises its blocks) where the outputs are no more than K, else 1 (the
    /// workgroup's copy in workgroup memory).
    fn q4_opt(&self, pre: kn::Pre, q4: bool, k: usize, n: usize) -> kn::Q4Opt {
        if !q4 {
            return kn::Q4Opt::default();
        }
        let mut o = self.tuning.q4_opt;
        if o.dot == 4 {
            o.dot = if n <= k { 3 } else { 1 };
        }
        if pre != kn::Pre::Plain {
            o.dot = 0;
        }
        if matches!(pre, kn::Pre::GatedNorm { .. }) {
            return kn::Q4Opt::default();
        }
        o
    }

    /// `y = W·x`, bf16 out.
    fn mv(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, w: Buffer, x: Range, y: Range, k: usize, n: usize) -> Result<()> {
        let (sg, ro) = (self.sg, self.tuning.weights_ro);
        let rows = if self.q4.contains_key(&w.buf) { self.q4_rows(self.tuning.matvec_rows_q4, n) } else { self.tuning.matvec_rows };
        let (qm, q) = match self.q4.get(&w.buf) {
            Some(&q) => (3 + self.tuning.weights_q4cvt.min(2), Some(q)),
            None => (self.tuning.weights_q8, self.q8.get(&w.buf).copied()),
        };
        if let Some((qb, so)) = q {
            let (mut data, mut scales) = (Range::part(qb, 0, so), Range::part(qb, so, qb.size - so));
            let mut opt = self.q4_opt(kn::Pre::Plain, self.q4.contains_key(&w.buf), k, n);
            if let Some(&l2) = self.q4l2.get(&w.buf) {
                (data, scales, opt.layout) = (whole(l2), whole(l2), if self.tuning.q4_l2 == 3 { 3 } else { 2 });
            }
            return self.run(gpu, cb, format!("mvq{qm}_{k}x{n}_r{rows}{}", opt.tag()), || kn::g31::matvec_pre_q_opt(k as u32, n as u32, Out::Bf16, sg, rows, kn::Pre::Plain, ro, qm, opt), &[data, x, y, scales], kn::launch_groups(kn::matvec_q4_groups(n as u32, sg, rows, opt), opt));
        }
        if self.tuning.matvec_ksplit > 1 {
            let opt = kn::Q4Opt { ksplit: self.tuning.matvec_ksplit, ..kn::Q4Opt::default() };
            return self.run(gpu, cb, format!("mv_{k}x{n}_r{rows}{}", opt.tag()), || kn::g31::matvec_pre_q_opt(k as u32, n as u32, Out::Bf16, sg, rows, kn::Pre::Plain, ro, 0, opt), &[whole(w), x, y], kn::matvec_q4_groups(n as u32, sg, rows, opt));
        }
        self.run(gpu, cb, format!("mv_{k}x{n}"), || kn::matvec_ro(k as u32, n as u32, Out::Bf16, sg, rows, ro), &[whole(w), x, y], kn::matvec_groups(n as u32, sg, rows))
    }

    /// `y = W·pre(x)`: the projection with its input computed on the fly
    /// (`extra`: the norm's weights, or the up of a GeLU gate).
    #[allow(clippy::too_many_arguments)]
    fn mv_pre(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, w: Buffer, x: Range, y: Range, extra: Option<Range>, pre: kn::Pre, k: usize, n: usize) -> Result<()> {
        let (sg, ro) = (self.sg, self.tuning.weights_ro);
        let gelu = matches!(pre, kn::Pre::GeluMul | kn::Pre::GeluMulSep);
        let rows = match (self.q4.contains_key(&w.buf), gelu) {
            (true, true) => self.q4_rows(self.tuning.matvec_rows_gelu_q4, n),
            (true, false) => self.q4_rows(self.tuning.matvec_rows_q4, n),
            (false, true) => self.tuning.matvec_rows_gelu,
            (false, false) => self.tuning.matvec_rows,
        };
        let tag = match pre {
            kn::Pre::Norm { .. } => "n",
            kn::Pre::GeluMul => "g",
            kn::Pre::GeluMulSep => "s",
            _ => "x",
        };
        let (qm, q) = match self.q4.get(&w.buf) {
            Some(&q) => (3 + self.tuning.weights_q4cvt.min(2), Some(q)),
            None => (self.tuning.weights_q8, self.q8.get(&w.buf).copied()),
        };
        if let Some((qb, so)) = q {
            let mut ranges = vec![Range::part(qb, 0, so), x, y];
            ranges.extend(extra);
            ranges.push(Range::part(qb, so, qb.size - so));
            let opt = self.q4_opt(pre, self.q4.contains_key(&w.buf), k, n);
            return self.run(gpu, cb, format!("mvpq{qm}{tag}_{k}x{n}_r{rows}{}", opt.tag()), || kn::g31::matvec_pre_q_opt(k as u32, n as u32, Out::Bf16, sg, rows, pre, ro, qm, opt), &ranges, kn::launch_groups(kn::matvec_q4_groups(n as u32, sg, rows, opt), opt));
        }
        let mut ranges = vec![whole(w), x, y];
        ranges.extend(extra);
        self.run(gpu, cb, format!("mvp{tag}_{k}x{n}"), || kn::matvec_pre_ro(k as u32, n as u32, Out::Bf16, sg, rows, pre, ro), &ranges, kn::matvec_groups(n as u32, sg, rows))
    }

    /// A Q4_0 matvec on a plain input as one half of [`kn::g31::matvec_pair`] (its spec and ranges; `route` with `ex`, the decode's
    /// form; none where `w` has no Q4_0 copy), on an input quantised by its producer (`xq`: words and block scales, `q4.dot=2`) when given.
    #[allow(clippy::too_many_arguments)]
    fn q4_half_q(&self, w: Buffer, x: Range, y: Range, route: Option<(Range, kn::Experts)>, xq: Option<(Range, Range)>, k: usize, n: usize) -> Option<(kn::MvSpec, Vec<Range>)> {
        let &(qb, so) = self.q4.get(&w.buf)?;
        let rows = self.q4_rows(self.tuning.matvec_rows_q4, n);
        let qm = 3 + self.tuning.weights_q4cvt.min(2);
        let n_all = n * route.map_or(1, |(_, e)| e.top_k as usize);
        let mut opt = self.q4_opt(kn::Pre::Plain, true, k, n_all);
        if xq.is_some() {
            opt.dot = 2;
        }
        let spec = kn::MvSpec { kdim: k as u32, n: n as u32, out: Out::Bf16, rows, pre: kn::Pre::Plain, ro: self.tuning.weights_ro, q8: qm, ex: route.map(|(_, e)| e), opt };
        let (data, scales) = match self.q4l2.get(&w.buf) {
            Some(&l2) => {
                opt.layout = if self.tuning.q4_l2 == 3 { 3 } else { 2 };
                (whole(l2), whole(l2))
            }
            None => (Range::part(qb, 0, so), Range::part(qb, so, qb.size - so)),
        };
        let spec = kn::MvSpec { opt, ..spec };
        let mut ranges = vec![data, xq.map_or(x, |(words, _)| words), y, scales];
        ranges.extend(route.map(|(r, _)| r));
        ranges.extend(xq.map(|(_, ds)| ds));
        Some((spec, ranges))
    }

    /// `y = W·x` on `x` quantised by its producer (`q4.dot=2`), Q4_0 weights; `false` (nothing recorded) where `w` has none.
    fn mv_q(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, w: Buffer, x: Range, xq: (Range, Range), y: Range, k: usize, n: usize) -> Result<bool> {
        let Some((spec, ranges)) = self.q4_half_q(w, x, y, None, Some(xq), k, n) else {
            return Ok(false);
        };
        let sg = self.sg;
        let groups = kn::launch_groups(spec.groups(sg), spec.opt);
        self.run(gpu, cb, format!("mvq2_{k}x{n}_r{}{}_q{}_ro{}", spec.rows, spec.opt.tag(), spec.q8, spec.ro), || kn::g31::matvec_pre_q_opt(spec.kdim, spec.n, Out::Bf16, sg, spec.rows, kn::Pre::Plain, spec.ro, spec.q8, spec.opt), &ranges, groups)?;
        Ok(true)
    }

    /// The norm also writing its output quantised for `q4.dot=2` into `q` ([`kn::rmsnorm_q8`]).
    fn norm_q(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, x: Range, w: Buffer, y: Range, q: Range) -> Result<()> {
        let (h, eps, sg) = (self.c.hidden_size, self.eps, self.sg);
        let (words, ds) = q8_parts(q, h);
        self.run(gpu, cb, format!("norm_q8_{h}"), || kn::rmsnorm_q8(h as u32, eps, sg), &[x, whole(w), y, words, ds], 1)
    }

    /// `q4.pre` applies: the pairs on, the norms apart, Q4_0 weights; the scratch of the quantised inputs.
    fn pre_q(&self, w: &Rows) -> Option<(Range, Range)> {
        let on = self.tuning.q4_pre != 0 && self.tuning.moe_pair != 0 && self.tuning.fuse_norm == 0 && self.tuning.moe_gelu != 0 && !self.chain();
        on.then(|| w.moe.as_ref().map(|m| (m.qa, m.qb))).flatten()
    }

    /// Two Q4_0 matvecs in one dispatch ([`kn::g31::matvec_pair`]), each half's input quantised by its producer when given
    /// (`q4.dot=2`); `false` (nothing recorded) where either has no Q4_0 copy or their workgroups differ.
    #[allow(clippy::type_complexity)]
    fn mv_pair_q(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, a: (Buffer, Range, Range, Option<(Range, kn::Experts)>, usize, usize), qa: Option<(Range, Range)>, b: (Buffer, Range, Range, Option<(Range, kn::Experts)>, usize, usize), qb: Option<(Range, Range)>) -> Result<bool> {
        let (Some((sa, ra)), Some((sb, rb))) = (self.q4_half_q(a.0, a.1, a.2, a.3, qa, a.4, a.5), self.q4_half_q(b.0, b.1, b.2, b.3, qb, b.4, b.5)) else {
            return Ok(false);
        };
        if sa.opt.slots(self.sg) * sa.opt.ksplit != sb.opt.slots(self.sg) * sb.opt.ksplit {
            return Ok(false);
        }
        let sg = self.sg;
        let groups = kn::launch_groups(sa.groups(sg) + sb.groups(sg), sa.opt);
        let ranges: Vec<Range> = ra.into_iter().chain(rb).collect();
        let key = format!("pair_{}x{}_{}x{}_{:?}_{:?}_r{}_{}", sa.kdim, sa.n, sb.kdim, sb.n, sa.ex.map(|e| (e.top_k, e.sxs, e.sxr)), sb.ex.map(|e| (e.top_k, e.sxs, e.sxr)), sa.rows, sb.rows) + &sa.opt.tag() + "_" + &sb.opt.tag() + &format!("_q{}_ro{}", sa.q8, sa.ro);
        self.run(gpu, cb, key, || kn::g31::matvec_pair(sa, sb, sg), &ranges, groups)?;
        Ok(true)
    }

    /// The expert block's projection over the experts in `route` ([`kn::matvec_experts_q`]), on the copy keyed by `w`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mv_experts(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, w: Buffer, x: Range, y: Range, route: Range, pre: kn::Pre, ex: kn::Experts, k: usize, n: usize) -> Result<()> {
        self.mv_experts_on(gpu, cb, w, None, x, y, route, pre, ex, k, n)
    }

    /// [`Self::mv_experts`] on `pool` (an expert cache's Q4_0 pool, `route` then its slots) instead of `w`'s copy.
    #[allow(clippy::too_many_arguments)]
    fn mv_experts_on(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, w: Buffer, pool: Option<(Buffer, u64)>, x: Range, y: Range, route: Range, pre: kn::Pre, ex: kn::Experts, k: usize, n: usize) -> Result<()> {
        let (sg, ro) = (self.sg, self.tuning.weights_ro);
        let gelu = matches!(pre, kn::Pre::GeluMul);
        let (qm, q, rows) = match self.q4.get(&w.buf) {
            Some(&q) => (3 + self.tuning.weights_q4cvt.min(2), q, self.q4_rows(if gelu { self.tuning.matvec_rows_gelu_q4 } else { self.tuning.matvec_rows_q4 }, n)),
            None => (self.tuning.weights_q8, *self.q8.get(&w.buf).ok_or_else(|| HerbertError::Backend("the experts need their Q4_0 or int8 copies".into()))?, self.tuning.matvec_rows),
        };
        let (qb, so) = pool.unwrap_or(q);
        let tag = if gelu { "g" } else { "x" };
        // The options on the decode's form only (the prefill's grouped lists keep the kernel as it was).
        let opt = if ex.grouped.is_none() { self.q4_opt(pre, self.q4.contains_key(&w.buf), k, n * ex.top_k as usize) } else { kn::Q4Opt::default() };
        self.run(
            gpu,
            cb,
            format!("mvex{qm}{tag}_{k}x{n}_r{rows}_k{}s{}r{}{}{}", ex.top_k, ex.sxs, ex.sxr, ex.grouped.map_or(String::new(), |(e, st)| format!("_g{e}t{st}")), opt.tag()),
            || kn::g31::matvec_experts_q_opt(k as u32, n as u32, Out::Bf16, sg, rows, pre, ro, qm, ex, opt),
            &[Range::part(qb, 0, so), x, y, Range::part(qb, so, qb.size - so), route],
            // The decode's one row: a group per slot; grouped: a group per expert (`route` is then the lists).
            kn::launch_groups(ex.grouped.map_or(ex.top_k, |(e, _)| e) * kn::matvec_q4_groups(n as u32, sg, rows, opt), opt),
        )
    }

    fn norm(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, x: Range, w: Buffer, y: Range) -> Result<()> {
        let (h, eps, sg) = (self.c.hidden_size, self.eps, self.sg);
        self.run(gpu, cb, format!("norm_{h}"), || kn::rmsnorm(h as u32, eps, false, sg), &[x, whole(w), y], 1)
    }

    fn norm_add(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, a: Range, w: Buffer, x: Range, scalar: Option<Buffer>) -> Result<()> {
        let (h, eps, sg) = (self.c.hidden_size, self.eps, self.sg);
        let mut ranges = vec![a, whole(w), x];
        if let Some(s) = scalar {
            ranges.push(whole(s));
        }
        self.run(gpu, cb, format!("rn_add_{h}_{}", scalar.is_some()), || gk::rmsnorm_add(h as u32, eps, scalar.is_some(), sg), &ranges, 1)
    }

    /// The embedding of the token (or image row) in `state`, and the per-layer
    /// inputs of the token.
    fn pre(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, w: &Rows) -> Result<()> {
        let (h, nl, ple, sg, eps) = (self.c.hidden_size, self.c.num_layers, self.c.ple_dim, self.sg, self.eps);
        let scale = half_to_f32(f32_to_half((h as f32).sqrt()));
        let (embed, image) = (self.embed, self.image);
        if self.embed_split.is_empty() {
            self.run(gpu, cb, "embed".into(), || gk::embed_scaled(h as u32, scale, sg), &[w.state, whole(embed), w.x, whole(image)], (h as u32).div_ceil(256))?;
        } else {
            let parts: Vec<u32> = self.embed_split.iter().map(|&(_, r)| r as u32).collect();
            let mut ranges = vec![w.state, whole(embed), w.x, whole(image)];
            ranges.extend(self.embed_split[1..].iter().map(|&(b, _)| whole(b)));
            self.run(gpu, cb, "embed_split".into(), || gk::embed_scaled_split(h as u32, scale, sg, &parts), &ranges, (h as u32).div_ceil(256))?;
        }
        // The per-layer inputs (E2B, E4B): none on the 12B and larger.
        if ple == 0 {
            return Ok(());
        }
        let proj = self.ple_model_proj;
        self.mv(gpu, cb, proj, w.x, w.ple_proj, h, nl * ple)?;
        let pn = self.ple_proj_norm;
        self.run(gpu, cb, "ple_mix".into(), || gk::ple_mix(nl as u32, ple as u32, h as u32, eps, sg), &[w.ple_proj, w.ple_raw, whole(pn), w.ple_in], nl as u32)
    }

    /// Layer `l` up to the K/V write: norm, projections, head norms, RoPE.
    fn layer_a(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, l: usize, w: &Rows) -> Result<()> {
        let (c, cap, sg, eps) = (self.c.clone(), self.cap as u32, self.sg, self.eps);
        let hd = c.head_dim_of(l);
        let (qw, kw) = (c.num_heads * hd, c.kv_heads_of(l) * hd);
        let own_kv = c.kv_source(l) == l;
        let src = c.kv_source(l);
        // The value's columns: after the key's, or the key's own (`attention_k_eq_v` on a full layer).
        let v_at = if c.k_eq_v_of(l) { qw } else { qw + kw };
        let (kc, vc) = self.caches[src].expect("the source layer has a cache");
        let (cos, sin) = if c.sliding[l] { (self.sliding_cos, self.sliding_sin) } else { (self.full_cos, self.full_sin) };
        let (input_ln, qkv_w, q_norm, k_norm) = (self.layers[l].input_ln, self.layers[l].qkv, self.layers[l].q_norm, self.layers[l].k_norm);
        let width = c.qkv_width_of(l);
        if self.tuning.fuse_norm != 0 {
            let pre = kn::Pre::Norm { eps, plus_one: false };
            self.mv_pre(gpu, cb, qkv_w, w.x, sub(w.qkv, width, 0), Some(whole(input_ln)), pre, c.hidden_size, width)?;
        } else {
            let xn_ready = std::mem::take(&mut self.xn_ready);
            let pre = if xn_ready { None } else { self.pre_q(w) };
            if let Some((qa, _)) = pre {
                self.norm_q(gpu, cb, w.x, input_ln, w.xn, qa)?;
                if !self.mv_q(gpu, cb, qkv_w, w.xn, q8_parts(qa, c.hidden_size), sub(w.qkv, width, 0), c.hidden_size, width)? {
                    self.mv(gpu, cb, qkv_w, w.xn, sub(w.qkv, width, 0), c.hidden_size, width)?;
                }
            } else {
                if !xn_ready {
                    self.norm(gpu, cb, w.x, input_ln, w.xn)?;
                }
                self.mv(gpu, cb, qkv_w, w.xn, sub(w.qkv, width, 0), c.hidden_size, width)?;
            }
        }
        let heads = c.num_heads as u32;
        self.unordered = self.tuning.attn_overlap != 0 && own_kv;
        self.run(
            gpu,
            cb,
            format!("hn_{hd}_q_{heads}"),
            || gk::head_norm(heads, hd as u32, eps, true, gk::HeadOut::Rope, cap, sg),
            &[w.state, sub(w.qkv, qw, 0), whole(q_norm), whole(cos), whole(sin), w.q],
            heads,
        )?;
        if own_kv {
            let kvh = c.kv_heads_of(l) as u32;
            self.run(
                gpu,
                cb,
                format!("hn_{hd}_k_{kvh}_{src}"),
                || gk::head_norm(kvh, hd as u32, eps, true, gk::HeadOut::RopeCache, cap, sg),
                &[w.state, sub(w.qkv, kw, qw), whole(k_norm.expect("k_norm")), whole(cos), whole(sin), whole(kc)],
                kvh,
            )?;
            self.unordered = false;
            self.run(
                gpu,
                cb,
                format!("hn_{hd}_v_{kvh}"),
                || gk::head_norm(kvh, hd as u32, eps, false, gk::HeadOut::Cache, cap, sg),
                &[w.state, sub(w.qkv, kw, v_at), whole(vc)],
                kvh,
            )?;
        }
        Ok(())
    }

    /// The decode step of one token: the token's state and per-layer inputs copied to the device, the embedding, every layer.
    fn record_step(&mut self, gpu: &Gpu, b: &StepBufs) -> Result<vk::CommandBuffer> {
        let (h, ple, nl) = (self.c.hidden_size, self.c.ple_dim, self.c.num_layers);
        let rows = &b.rows;
        let cb = gpu.begin(false)?;
        unsafe {
            gpu.device.cmd_copy_buffer(cb, b.io.buf, b.state.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 16 }]);
            if ple > 0 {
                gpu.device.cmd_copy_buffer(cb, b.ple_host.buf, b.ple_raw.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: (nl * ple * 2) as u64 }]);
            }
        }
        gpu.barrier(cb);
        if let Some(p) = self.prof.as_ref() {
            unsafe {
                gpu.device.cmd_reset_query_pool(cb, p.pool, 0, 4096);
                gpu.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, p.pool, 0);
            }
        }
        self.xn_ready = false;
        self.pre(gpu, cb, rows)?;
        if let Some(d) = b.dbg {
            unsafe { gpu.device.cmd_copy_buffer(cb, rows.x.buf, d.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: (h * 2) as u64 }]) };
        }
        for l in 0..nl {
            self.layer_a(gpu, cb, l, rows)?;
            self.layer_b(gpu, cb, l, rows)?;
            if let Some(d) = b.dbg {
                gpu.barrier(cb);
                unsafe { gpu.device.cmd_copy_buffer(cb, rows.x.buf, d.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: ((l + 1) * h * 2) as u64, size: (h * 2) as u64 }]) };
            }
        }
        self.xn_ready = false;
        if let Some(p) = self.prof.as_mut() {
            p.on = false;
        }
        if b.dbg.is_some() {
            gpu.barrier_to_host(cb);
        }
        gpu.end(cb)?;
        Ok(cb)
    }

    /// Layer `l`'s decode attention at the state's position: `sdpa.split` slices (`sdpa.splitg` on the global layers) of `sdpa.gq`
    /// query heads a workgroup then their combination, or one kernel where the slices do not fit the heads.
    fn attention(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, l: usize, w: &Rows) -> Result<()> {
        self.attention_on(gpu, cb, l, w.state, w.q, w.attn)
    }

    /// [`Self::attention`] on the given state, query and output ranges: the decode's, or row 0 of a prefill block (the prompt's
    /// last row through the KV-shared layers, `prefill.last`).
    pub(crate) fn attention_on(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, l: usize, state: Range, q: Range, attn: Range) -> Result<()> {
        let (c, cap, sg) = (self.c.clone(), self.cap as u32, self.sg);
        let hd = c.head_dim_of(l);
        let src = c.kv_source(l);
        let (kc, vc) = self.caches[src].expect("the source layer has a cache");
        let window = if c.sliding[l] { c.sliding_window as u32 } else { 0 };
        let scores = self.scores;
        let (heads, kvh) = (c.num_heads as u32, c.kv_heads_of(l) as u32);
        // The global layers may take their own number of slices (`sdpa.splitg`): a 40 k position range wants more than a 512 window.
        let splits = if window == 0 && self.tuning.sdpa_splitg > 0 { self.tuning.sdpa_splitg } else { self.tuning.sdpa_split };
        let group = heads / kvh;
        let gq = if self.tuning.sdpa_gq == 0 { group } else { self.tuning.sdpa_gq.min(group) };
        if splits > 1 && rk::sdpa_split_fits(hd as u32, sg) {
            let partial = self.partial;
            self.run(
                gpu,
                cb,
                format!("sdpas_{hd}_{window}_{splits}_{gq}"),
                || rk::sdpa_split_gq(heads, kvh, hd as u32, cap, window, splits, gq, sg),
                &[state, q, whole(kc), whole(vc), whole(scores), whole(partial), whole(kc), whole(vc)],
                heads / gq * splits,
            )?;
            self.run(gpu, cb, format!("sdpac_{hd}_{splits}"), || rk::sdpa_combine(heads, hd as u32, splits, sg), &[whole(partial), attn], heads)?;
        } else {
            self.run(
                gpu,
                cb,
                format!("sdpa_{hd}_{window}"),
                || gk::sdpa(heads, kvh, hd as u32, cap, window, sg),
                &[state, q, whole(kc), whole(vc), whole(scores), attn],
                heads,
            )?;
        }
        Ok(())
    }

    /// Layer `l` from the attention on: attention, `o_proj`, the MLP, the
    /// per-layer input branch and the layer scalar.
    fn layer_b(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, l: usize, w: &Rows) -> Result<()> {
        self.attention(gpu, cb, l, w)?;
        let (c, sg) = (self.c.clone(), self.sg);
        let hd = c.head_dim_of(l);
        let qw = c.num_heads * hd;
        let (h, ple, inter) = (c.hidden_size, c.ple_dim, c.inter_of(l));
        let lw = &self.layers[l];
        let (o, post_attn, pre_ff, gate_up, down, post_ff) = (lw.o, lw.post_attn_ln, lw.pre_ff_ln, lw.gate_up, lw.down, lw.post_ff_ln);
        let (ple_gate, ple_proj, post_ple, scalar) = (lw.ple_gate, lw.ple_proj, lw.post_ple_ln, lw.layer_scalar);
        // q4.opre: the attention's output quantised by its own kernel (`q8_input`), `o` in `q4.dot=2`.
        let opre = if self.tuning.q4_opre != 0 && self.q4.contains_key(&o.buf) { w.moe.as_ref().map(|m| m.qa) } else { None };
        if let Some(qa) = opre {
            let (words, ds) = q8_parts(qa, qw);
            self.run(gpu, cb, format!("q8_input_{qw}"), || kn::q8_input(qw as u32, sg), &[sub(w.attn, qw, 0), words, ds], (qw as u32 / 8).div_ceil(128))?;
            self.mv_q(gpu, cb, o, sub(w.attn, qw, 0), (words, ds), w.o_out, qw, h)?;
        } else {
            self.mv(gpu, cb, o, sub(w.attn, qw, 0), w.o_out, qw, h)?;
        }
        if self.tuning.moe_overlap != 0 && self.moe_trace.is_none() && self.layers[l].moe.is_some() && self.expert_caches.get(l).copied().flatten().is_none() {
            if !self.chain() {
                self.norm_add(gpu, cb, w.o_out, post_attn, w.x, None)?;
            }
            return self.mlp_moe_overlap(gpu, cb, l, w);
        }
        self.norm_add(gpu, cb, w.o_out, post_attn, w.x, None)?;
        let eps = self.eps;
        if self.tuning.fuse_norm != 0 {
            let pre = kn::Pre::Norm { eps, plus_one: false };
            self.mv_pre(gpu, cb, gate_up, w.x, sub(w.gu, 2 * inter, 0), Some(whole(pre_ff)), pre, h, 2 * inter)?;
        } else {
            self.norm(gpu, cb, w.x, pre_ff, w.xn)?;
            self.mv(gpu, cb, gate_up, w.xn, sub(w.gu, 2 * inter, 0), h, 2 * inter)?;
        }
        let fuse_gelu = |net: &Self, w: Buffer| net.tuning.fuse_swiglu != 0 && (net.tuning.fuse_gelu_q4 != 0 || !net.q4.contains_key(&w.buf));
        if fuse_gelu(self, down) {
            self.mv_pre(gpu, cb, down, sub(w.gu, 2 * inter, 0), w.o_out, None, kn::Pre::GeluMul, inter, h)?;
        } else {
            self.run(gpu, cb, format!("gelu_f_{inter}"), || gk::gelu_mul(inter as u32, true, sg), &[sub(w.gu, 2 * inter, 0), sub(w.hb, inter, 0)], (inter as u32).div_ceil(256))?;
            self.mv(gpu, cb, down, sub(w.hb, inter, 0), w.o_out, inter, h)?;
        }
        // 26B-A4B: h1 = post_ff_ln_1(MLP); the route from the residual; the experts on pre_ff_ln_2(x), added up; h1 +=
        // post_ff_ln_2(experts); then h1 (not the MLP) through post_ff_ln into the residual.
        if let Some(m) = self.layers[l].moe {
            let mc = c.moe.expect("moe");
            let mr = w.moe.clone().ok_or_else(|| HerbertError::Backend("the expert block runs on a token's rows only (no image block)".into()))?;
            let (e, kk, mi) = (mc.num_experts, mc.top_k as u32, mc.inter);
            let eps = self.eps;
            self.norm(gpu, cb, w.o_out, m.post_ff_ln_1, mr.h1.clone())?;
            self.run(gpu, cb, format!("moe_rn_{h}"), || mk::router_norm(h as u32, eps, sg), &[w.x, whole(m.router_scale), mr.xr], 1)?;
            self.mv(gpu, cb, m.router, mr.xr, mr.scores, h, e)?;
            if self.tuning.moe_route != 0 {
                self.run(gpu, cb, format!("moe_route_{e}_{kk}_ranked"), || mk::route_ranked(e as u32, kk, sg), &[mr.scores, whole(m.per_expert_scale), mr.route], 1)?;
            } else {
                self.run(gpu, cb, format!("moe_route_{e}_{kk}"), || mk::route(e as u32, kk, sg), &[mr.scores, whole(m.per_expert_scale), mr.route], 1)?;
            }
            if let Some((t, _)) = self.moe_trace {
                let bytes = (2 * kk * 4) as u64;
                gpu.barrier(cb);
                unsafe { gpu.device.cmd_copy_buffer(cb, mr.route.buf, t.buf, &[vk::BufferCopy { src_offset: mr.route.offset, dst_offset: l as u64 * bytes, size: bytes }]) };
                gpu.barrier_to_host(cb);
            }
            self.norm(gpu, cb, w.x, m.pre_ff_ln_2, w.xn)?;
            let gu_ex = kn::Experts { top_k: kk, sxs: 0, sxr: h as u32, grouped: None };
            let dn_ex = kn::Experts { top_k: kk, sxs: 2 * mi as u32, sxr: kk * 2 * mi as u32, grouped: None };
            if let Some(ec) = self.expert_caches.get(l).copied().flatten() {
                // The cache: the LRU on the device, the misses copied into their slots, the experts read from the pool.
                let slots = self.tuning.moe_cache;
                let (&(gqb, gso), &(dqb, dso)) = (self.q4.get(&m.gate_up.buf).expect("q4"), self.q4.get(&m.down.buf).expect("q4"));
                self.run(gpu, cb, format!("moe_cu_{e}_{slots}_{kk}"), || mk::cache_update(e as u32, slots, kk, sg), &[mr.route, whole(ec.state), mr.slot_route], 1)?;
                let (h32, mi32) = (h as u32, mi as u32);
                let parts = [
                    (2 * mi32, h32 / 8, h32 / 64, (gso / 4) as u32, (ec.gu_pool.1 / 4) as u32),
                    (h32, mi32 / 8, mi32 / 64, (dso / 4) as u32, (ec.dn_pool.1 / 4) as u32),
                ];
                const GPM: u32 = 32;
                self.run(
                    gpu,
                    cb,
                    format!("moe_cf_{e}_{slots}_{kk}_{h}_{mi}"),
                    || mk::cache_fill(e as u32, slots, kk, parts, GPM, sg),
                    &[whole(ec.state), whole(gqb), whole(ec.gu_pool.0), whole(dqb), whole(ec.dn_pool.0)],
                    kk * GPM,
                )?;
                self.mv_experts_on(gpu, cb, m.gate_up, Some(ec.gu_pool), w.xn, mr.egu, mr.slot_route, kn::Pre::Plain, gu_ex, h, 2 * mi)?;
                self.mv_experts_on(gpu, cb, m.down, Some(ec.dn_pool), mr.egu, mr.ey, mr.slot_route, kn::Pre::GeluMul, dn_ex, mi, h)?;
            } else {
                self.mv_experts(gpu, cb, m.gate_up, w.xn, mr.egu, mr.route, kn::Pre::Plain, gu_ex, h, 2 * mi)?;
                self.experts_down(gpu, cb, m.down, &mr, kk, mi, h)?;
            }
            self.run(gpu, cb, format!("moe_combine_{h}_{kk}"), || mk::combine(h as u32, kk, sg), &[mr.ey, mr.route, w.o_out], (h as u32).div_ceil(256))?;
            self.norm_add(gpu, cb, w.o_out, m.post_ff_ln_2, mr.h1.clone(), None)?;
            return self.norm_add(gpu, cb, mr.h1, post_ff, w.x, Some(scalar));
        }
        if ple == 0 {
            // No per-layer input: the layer scalar on the MLP's residual.
            return self.norm_add(gpu, cb, w.o_out, post_ff, w.x, Some(scalar));
        }
        self.norm_add(gpu, cb, w.o_out, post_ff, w.x, None)?;
        self.mv(gpu, cb, ple_gate, w.x, w.pg, h, ple)?;
        if fuse_gelu(self, ple_proj) {
            self.mv_pre(gpu, cb, ple_proj, w.pg, w.o_out, Some(sub(w.ple_in, ple, l * ple)), kn::Pre::GeluMulSep, ple, h)?;
        } else {
            self.run(gpu, cb, format!("gelu_{ple}"), || gk::gelu_mul(ple as u32, false, sg), &[w.pg, sub(w.ple_in, ple, l * ple), w.ph], (ple as u32).div_ceil(256))?;
            self.mv(gpu, cb, ple_proj, w.ph, w.o_out, ple, h)?;
        }
        self.norm_add(gpu, cb, w.o_out, post_ple, w.x, Some(scalar))
    }

    /// `moe.overlap=1`: layer `l`'s MLP and expert block as [`Self::layer_b`] computes them, the dispatches that do not depend on
    /// each other in the same barrier interval (5 barriers instead of 10): the MLP's gate·up, the router's norm and the experts'
    /// input norm; the GeLU and the router; the MLP's down and the route; the MLP's output norm and the experts' gate·up.
    fn mlp_moe_overlap(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, l: usize, w: &Rows) -> Result<()> {
        let (c, sg, eps) = (self.c.clone(), self.sg, self.eps);
        let (h, inter) = (c.hidden_size, c.inter_of(l));
        let lw = &self.layers[l];
        let (pre_ff, gate_up, down, post_ff, scalar) = (lw.pre_ff_ln, lw.gate_up, lw.down, lw.post_ff_ln, lw.layer_scalar);
        let m = lw.moe.expect("moe");
        let mc = c.moe.expect("moe");
        let mr = w.moe.clone().ok_or_else(|| HerbertError::Backend("the expert block runs on a token's rows only (no image block)".into()))?;
        let (e, kk, mi) = (mc.num_experts, mc.top_k as u32, mc.inter);
        let fused_down = self.tuning.fuse_swiglu != 0 && (self.tuning.fuse_gelu_q4 != 0 || !self.q4.contains_key(&down.buf));
        let chain = self.chain();
        let chain_end = self.chain_end();
        let post_attn = lw.post_attn_ln;
        // The next layer's input norm; none after the last layer: the head is recorded apart and also follows the prefill's blocks.
        let next_w = (l + 1 < c.num_layers).then(|| self.layers[l + 1].input_ln);
        // q4.pre: the pairs' inputs quantised by their norms and GeLUs (`qa` the MLP's, `qb` the experts').
        let pre_q = if self.tuning.moe_pair != 0 && !fused_down { self.pre_q(w) } else { None };
        let r = (|| -> Result<()> {
            if chain {
                self.run(
                    gpu,
                    cb,
                    format!("attn_out_norms_{h}"),
                    || gk::attn_out_norms(h as u32, eps, sg),
                    &[w.o_out, whole(post_attn), w.x, whole(pre_ff), mr.xm.clone(), whole(m.pre_ff_ln_2), w.xn, whole(m.router_scale), mr.xr],
                    1,
                )?;
            }
            self.unordered = true;
            if chain {
            } else if self.tuning.fuse_norm != 0 {
                let pre = kn::Pre::Norm { eps, plus_one: false };
                self.mv_pre(gpu, cb, gate_up, w.x, sub(w.gu, 2 * inter, 0), Some(whole(pre_ff)), pre, h, 2 * inter)?;
            } else if let Some((qa, _)) = pre_q {
                self.norm_q(gpu, cb, w.x, pre_ff, mr.xm.clone(), qa)?;
            } else {
                // The norms first, together; then the MLP's gate·up beside the router.
                self.norm(gpu, cb, w.x, pre_ff, mr.xm.clone())?;
            }
            if !chain {
                self.run(gpu, cb, format!("moe_rn_{h}"), || mk::router_norm(h as u32, eps, sg), &[w.x, whole(m.router_scale), mr.xr], 1)?;
                self.unordered = false;
                if let Some((_, qb)) = pre_q {
                    self.norm_q(gpu, cb, w.x, m.pre_ff_ln_2, w.xn, qb)?;
                } else {
                    self.norm(gpu, cb, w.x, m.pre_ff_ln_2, w.xn)?;
                }
            }
            // moe.pair: the router, the route, then the projections two by two (one dispatch each pair).
            let pair = self.tuning.moe_pair != 0 && self.tuning.fuse_norm == 0 && self.tuning.moe_gelu != 0 && !fused_down && self.q4.contains_key(&gate_up.buf) && self.q4.contains_key(&down.buf);
            if pair {
                self.unordered = false;
                self.mv(gpu, cb, m.router, mr.xr, mr.scores, h, e)?;
                if self.tuning.moe_route != 0 {
                    self.run(gpu, cb, format!("moe_route_{e}_{kk}_ranked"), || mk::route_ranked(e as u32, kk, sg), &[mr.scores, whole(m.per_expert_scale), mr.route], 1)?;
                } else {
                    self.run(gpu, cb, format!("moe_route_{e}_{kk}"), || mk::route(e as u32, kk, sg), &[mr.scores, whole(m.per_expert_scale), mr.route], 1)?;
                }
                let gu_ex = kn::Experts { top_k: kk, sxs: 0, sxr: h as u32, grouped: None };
                let qx = pre_q.map(|(qa, qb)| (q8_parts(qa, h), q8_parts(qb, h)));
                let paired = self.mv_pair_q(gpu, cb, (gate_up, mr.xm.clone(), sub(w.gu, 2 * inter, 0), None, h, 2 * inter), qx.map(|q| q.0), (m.gate_up, w.xn, mr.egu, Some((mr.route, gu_ex)), h, 2 * mi), qx.map(|q| q.1))?;
                if !paired {
                    self.unordered = true;
                    self.mv(gpu, cb, gate_up, mr.xm.clone(), sub(w.gu, 2 * inter, 0), h, 2 * inter)?;
                    self.unordered = false;
                    self.mv_experts(gpu, cb, m.gate_up, w.xn, mr.egu, mr.route, kn::Pre::Plain, gu_ex, h, 2 * mi)?;
                }
                self.unordered = true;
                let ne = kk as usize * mi;
                if let Some((qa, qb)) = pre_q {
                    let (aw, ad) = q8_parts(qa, inter);
                    self.run(gpu, cb, format!("gelu_f_q8_{inter}"), || gk::gelu_mul_q8(inter as u32, sg), &[sub(w.gu, 2 * inter, 0), sub(w.hb, inter, 0), aw, ad], (inter as u32).div_ceil(256))?;
                    self.unordered = false;
                    let (bw, bd) = q8_parts(qb, ne);
                    self.run(gpu, cb, format!("moe_gelu_slots_q8_{kk}_{mi}"), || mk::gelu_slots_q8(kk, mi as u32, sg), &[mr.egu, mr.eh, bw, bd], (kk * mi as u32).div_ceil(256))?;
                } else {
                    self.run(gpu, cb, format!("gelu_f_{inter}"), || gk::gelu_mul(inter as u32, true, sg), &[sub(w.gu, 2 * inter, 0), sub(w.hb, inter, 0)], (inter as u32).div_ceil(256))?;
                    self.unordered = false;
                    self.run(gpu, cb, format!("moe_gelu_slots_{kk}_{mi}"), || mk::gelu_slots(kk, mi as u32, sg), &[mr.egu, mr.eh], (kk * mi as u32).div_ceil(256))?;
                }
                let dn_ex = kn::Experts { top_k: kk, sxs: mi as u32, sxr: kk * mi as u32, grouped: None };
                let qd = pre_q.map(|(qa, qb)| (q8_parts(qa, inter), q8_parts(qb, ne)));
                let paired = self.mv_pair_q(gpu, cb, (down, sub(w.hb, inter, 0), w.o_out, None, inter, h), qd.map(|q| q.0), (m.down, mr.eh, mr.ey, Some((mr.route, dn_ex)), mi, h), qd.map(|q| q.1))?;
                if !paired {
                    self.unordered = true;
                    self.mv(gpu, cb, down, sub(w.hb, inter, 0), w.o_out, inter, h)?;
                    self.unordered = false;
                    self.mv_experts(gpu, cb, m.down, mr.eh, mr.ey, mr.route, kn::Pre::Plain, dn_ex, mi, h)?;
                }
                self.norm(gpu, cb, w.o_out, m.post_ff_ln_1, mr.h1.clone())?;
                self.run(gpu, cb, format!("moe_combine_{h}_{kk}"), || mk::combine(h as u32, kk, sg), &[mr.ey, mr.route, w.o_out], (h as u32).div_ceil(256))?;
            }
            if pair {
            } else if self.tuning.fuse_norm == 0 {
                self.unordered = true;
                self.mv(gpu, cb, gate_up, mr.xm.clone(), sub(w.gu, 2 * inter, 0), h, 2 * inter)?;
                self.mv(gpu, cb, m.router, mr.xr, mr.scores, h, e)?;
                self.unordered = false;
                if !fused_down {
                    self.run(gpu, cb, format!("gelu_f_{inter}"), || gk::gelu_mul(inter as u32, true, sg), &[sub(w.gu, 2 * inter, 0), sub(w.hb, inter, 0)], (inter as u32).div_ceil(256))?;
                }
            }
            if !pair {
            if self.tuning.fuse_norm != 0 {
                if !fused_down {
                    self.unordered = true;
                    self.run(gpu, cb, format!("gelu_f_{inter}"), || gk::gelu_mul(inter as u32, true, sg), &[sub(w.gu, 2 * inter, 0), sub(w.hb, inter, 0)], (inter as u32).div_ceil(256))?;
                    self.unordered = false;
                }
                self.mv(gpu, cb, m.router, mr.xr, mr.scores, h, e)?;
            }
            self.unordered = true;
            if fused_down {
                self.mv_pre(gpu, cb, down, sub(w.gu, 2 * inter, 0), w.o_out, None, kn::Pre::GeluMul, inter, h)?;
            } else {
                self.mv(gpu, cb, down, sub(w.hb, inter, 0), w.o_out, inter, h)?;
            }
            self.unordered = false;
            if self.tuning.moe_route != 0 {
                self.run(gpu, cb, format!("moe_route_{e}_{kk}_ranked"), || mk::route_ranked(e as u32, kk, sg), &[mr.scores, whole(m.per_expert_scale), mr.route], 1)?;
            } else {
                self.run(gpu, cb, format!("moe_route_{e}_{kk}"), || mk::route(e as u32, kk, sg), &[mr.scores, whole(m.per_expert_scale), mr.route], 1)?;
            }
            self.unordered = true;
            self.norm(gpu, cb, w.o_out, m.post_ff_ln_1, mr.h1.clone())?;
            self.unordered = false;
            let gu_ex = kn::Experts { top_k: kk, sxs: 0, sxr: h as u32, grouped: None };
            self.mv_experts(gpu, cb, m.gate_up, w.xn, mr.egu, mr.route, kn::Pre::Plain, gu_ex, h, 2 * mi)?;
            self.experts_down(gpu, cb, m.down, &mr, kk, mi, h)?;
            self.run(gpu, cb, format!("moe_combine_{h}_{kk}"), || mk::combine(h as u32, kk, sg), &[mr.ey, mr.route, w.o_out], (h as u32).div_ceil(256))?;
            }
            if chain_end {
                let mut ranges = vec![w.o_out, whole(m.post_ff_ln_2), mr.h1.clone(), whole(post_ff), w.x, whole(scalar)];
                if let Some(nw) = next_w {
                    ranges.extend([whole(nw), w.xn]);
                }
                let next = next_w.is_some();
                self.run(gpu, cb, format!("layer_end_norms_{h}_{next}"), || gk::layer_end_norms(h as u32, eps, next, sg), &ranges, 1)?;
                self.xn_ready = next;
                return Ok(());
            }
            self.norm_add(gpu, cb, w.o_out, m.post_ff_ln_2, mr.h1.clone(), None)?;
            self.norm_add(gpu, cb, mr.h1, post_ff, w.x, Some(scalar))
        })();
        self.unordered = false;
        r
    }

    /// `norm.chain=1` (with `moe.overlap=1` and `fuse.norm=0`): the norms around the expert block in two kernels a layer.
    fn chain(&self) -> bool {
        self.tuning.norm_chain & 1 != 0 && self.tuning.fuse_norm == 0 && self.tuning.moe_overlap != 0
    }

    /// `norm.chain` bit 2: the layer's end in one kernel.
    fn chain_end(&self) -> bool {
        self.tuning.norm_chain & 2 != 0 && self.tuning.fuse_norm == 0 && self.tuning.moe_overlap != 0
    }

    /// The experts' `down` on their GeLU·up: computed by the matvec's subgroups, or once before it (`moe.gelu=1`).
    fn experts_down(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, down: Buffer, mr: &MoeRows, kk: u32, mi: usize, h: usize) -> Result<()> {
        if self.tuning.moe_gelu != 0 {
            let sg = self.sg;
            self.run(gpu, cb, format!("moe_gelu_slots_{kk}_{mi}"), || mk::gelu_slots(kk, mi as u32, sg), &[mr.egu, mr.eh], (kk * mi as u32).div_ceil(256))?;
            let ex = kn::Experts { top_k: kk, sxs: mi as u32, sxr: kk * mi as u32, grouped: None };
            return self.mv_experts(gpu, cb, down, mr.eh, mr.ey, mr.route, kn::Pre::Plain, ex, mi, h);
        }
        let ex = kn::Experts { top_k: kk, sxs: 2 * mi as u32, sxr: kk * 2 * mi as u32, grouped: None };
        self.mv_experts(gpu, cb, down, mr.egu, mr.ey, mr.route, kn::Pre::GeluMul, ex, mi, h)
    }

    fn head(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, w: &Rows, logits: Buffer) -> Result<()> {
        let (h, vocab, sg, cap_soft) = (self.c.hidden_size, self.c.vocab_size, self.sg, self.c.softcap);
        let (final_norm, embed) = (self.final_norm, self.embed);
        let quantised = self.q4.contains_key(&embed.buf) || self.q8.contains_key(&embed.buf);
        if !self.embed_split.is_empty() && !quantised {
            // The 16-bit table cut by rows: one matvec per part into its rows of the logits, every row computed as in one.
            let split = self.embed_split.clone();
            let fused = self.tuning.fuse_norm != 0;
            if !fused {
                self.norm(gpu, cb, w.x, final_norm, w.xn)?;
            }
            let mut at = 0;
            for (b, rows) in split {
                let y = sub(whole(logits), rows, at);
                if fused {
                    let pre = kn::Pre::Norm { eps: self.eps, plus_one: false };
                    self.mv_pre(gpu, cb, b, w.x, y, Some(whole(final_norm)), pre, h, rows)?;
                } else {
                    self.mv(gpu, cb, b, w.xn, y, h, rows)?;
                }
                at += rows;
            }
        } else if self.tuning.fuse_norm != 0 {
            let pre = kn::Pre::Norm { eps: self.eps, plus_one: false };
            self.mv_pre(gpu, cb, embed, w.x, whole(logits), Some(whole(final_norm)), pre, h, vocab)?;
        } else {
            if let Some((qa, _)) = self.pre_q(w) {
                self.norm_q(gpu, cb, w.x, final_norm, w.xn, qa)?;
                if !self.mv_q(gpu, cb, embed, w.xn, q8_parts(qa, h), whole(logits), h, vocab)? {
                    self.mv(gpu, cb, embed, w.xn, whole(logits), h, vocab)?;
                }
            } else {
                self.norm(gpu, cb, w.x, final_norm, w.xn)?;
                self.mv(gpu, cb, embed, w.xn, whole(logits), h, vocab)?;
            }
        }
        if cap_soft > 0.0 {
            self.run(gpu, cb, "softcap".into(), || gk::softcap(vocab as u32, cap_soft, sg), &[whole(logits)], (vocab as u32).div_ceil(256))?;
        }
        let (partial, out) = (self.arg_partial, self.arg_out);
        let groups = kn::argmax_groups(vocab as u32);
        self.run(gpu, cb, "arg1".into(), || kn::argmax_partial(vocab as u32, sg), &[whole(logits), whole(partial)], groups)?;
        self.run(gpu, cb, "arg2".into(), || kn::argmax_final(groups, sg), &[whole(partial), whole(out)], 1)?;
        Ok(())
    }
}

/// The passes through the layers' decode attention of a run of `auto.decode`'s timing ([`GemmaEngine::time_attention`]).
const ATTN_PASSES: usize = 4;

/// What the decode step is recorded from ([`Net::record_step`]).
struct StepBufs {
    rows: Rows,
    io: Buffer,
    state: Buffer,
    ple_host: Buffer,
    ple_raw: Buffer,
    /// `HERBERT_VK_DUMP`'s copies of the hidden state.
    dbg: Option<Buffer>,
}

/// The buffers of an image block of up to [`IMAGE_ROWS`] rows.
struct Block {
    rows: Vec<Rows>,
    state_host: Buffer,
    state_dev: Buffer,
    ple_host: Buffer,
    ple_dev: Buffer,
}

/// A second state kept aside (`--side-slot S`): the K/V of the first `S` positions of every cache (the head) and its position,
/// in host memory. A state of at most `S` positions lies wholly in the head; a longer one keeps the rest (positions `S..`) in
/// the engine's caches, whole as long as the live state writes no position `≥ S`: the first such write drops it
/// ([`GemmaEngine::fence`]). The server keeps there the short requests that share nothing with the conversation (an agent client's
/// period agent), or the conversation while they run (herbert-metal-q4's `--side-slot`).
struct Side {
    slots: usize,
    /// [`GemmaEngine::kv_save`]`(min(pos, slots))` of the state kept aside.
    kv: Vec<u8>,
    pos: usize,
    valid: bool,
}

pub struct GemmaEngine {
    gpu: Gpu,
    arena: Arena,
    net: Net,
    cb_step: vk::CommandBuffer,
    step_bufs: StepBufs,
    cb_head: vk::CommandBuffer,
    io: Buffer,
    ple_host: Buffer,
    logits_host: Buffer,
    argmax_host: Buffer,
    /// Whether the caller reads the logits (sampling, `HERBERT_VK_TOP`).
    want_logits: bool,
    /// The hidden state the head reads (the last row of a block is copied here).
    x_head: Buffer,
    block: Option<Block>,
    batch: Option<batch::Batch>,
    /// The perplexity's buffers (`score_block`), and whether the next block scores its rows.
    score: Option<batch::Score>,
    score_on: bool,
    /// The measured time of a prefill row (`prefill.budget`).
    pace: Option<batch::Pace>,
    /// Whether a block was cut below the rows asked for to stay within `prefill.budget`, and the longest submission, since reset.
    paced: bool,
    max_submit: f64,
    /// `HERBERT_VK_MOE_TRACE`'s file: records `[kind (0 decode, 1 prefill), rows, position, layers, top_k]` then the routes.
    moe_trace_file: Option<std::io::BufWriter<std::fs::File>>,
    /// The first position where [`Self::keep_warm`]'s block took more than [`KEEP_WARM_BLOCK_MAX`]: no block from it on.
    warm_far: usize,
    /// A second state kept aside (`--side-slot`, [`Self::side_enable`]), or none.
    side: Option<Side>,
    tower: Option<vision::Tower>,
    /// 12B's encoder-free vision embedder, in place of the tower.
    unified: Option<vision::Unified>,
    audio: Option<audio::AudioTower>,
    /// 12B's encoder-free audio embedder, in place of the tower.
    audio_unified: Option<audio::UnifiedAudio>,
    ck: GemmaCheckpoint,
    capacity: usize,
    pos: usize,
    argmax: u32,
    logits_cpu: Vec<Bf16>,
    dbg: Option<(Buffer, std::path::PathBuf)>,
    /// The thread of `load.touch`, joined before the mapping goes.
    touch: Option<std::thread::JoinHandle<()>>,
    /// The file of the `gemm.auto` measurements (`vk::gemmcache`).
    gemm_cache: Option<std::path::PathBuf>,
    /// The autotune's cache (`vk::tunecache`): `$HERBERT_CACHE_DIR/<model>/autotune_v1.json`, none under `HERBERT_CACHE=0`.
    tune_cache: Option<std::path::PathBuf>,
    /// `auto.sdpa`, unless `sdpa.qt` or `sdpa.hg` is given or the run is profiled.
    auto_sdpa: bool,
    pub load_seconds: f64,
}

/// The rows of each buffer of a `[rows][width]` 16-bit table whose bindings stop at `limit` bytes: one buffer when it fits,
/// else the fewest parts of equal rows, a multiple of 256 (a part's rows of the logits start 512-byte aligned), the last
/// one the rest.
fn split_rows(rows: usize, width: usize, limit: u64) -> Result<Vec<usize>> {
    let row_bytes = (width * 2) as u64;
    if rows as u64 * row_bytes <= limit {
        return Ok(vec![rows]);
    }
    let most = (limit / row_bytes) as usize / 256 * 256;
    if most == 0 {
        return Err(HerbertError::Backend(format!("256 rows of {width} exceed the bindings' range ({} MiB)", limit >> 20)));
    }
    let parts = rows.div_ceil(most);
    let each = rows.div_ceil(parts).next_multiple_of(256);
    let mut out = Vec::with_capacity(parts);
    let mut left = rows;
    while left > 0 {
        let r = each.min(left);
        out.push(r);
        left -= r;
    }
    Ok(out)
}

/// `cos`/`sin` bf16 tables `[capacity][head_dim / 2]` of one RoPE kind: the
/// `default` type rotates every pair; the `proportional` type rotates the first
/// `partial · head_dim / 2` pairs with exponents over the whole head width and
/// leaves the others still (frequency 0).
fn rope_tables(kind: RopeKind, head_dim: usize, capacity: usize, proportional: bool) -> (Vec<Bf16>, Vec<Bf16>) {
    let half = head_dim / 2;
    let angles = if proportional { (kind.partial * head_dim as f64 / 2.0) as usize } else { half };
    let inv: Vec<f32> = (0..half)
        .map(|i| if i < angles { (1.0 / kind.theta.powf(2.0 * i as f64 / head_dim as f64)) as f32 } else { 0.0 })
        .collect();
    let mut cos = Vec::with_capacity(capacity * half);
    let mut sin = Vec::with_capacity(capacity * half);
    for p in 0..capacity {
        for &f in &inv {
            let a = p as f32 * f;
            cos.push(f32_to_half(a.cos()));
            sin.push(f32_to_half(a.sin()));
        }
    }
    (cos, sin)
}

/// The projections of a Gemma layer `weights.host_parts` names (`all`, `mlp`, `attn`, or a list of them): `qkv` stands for the
/// layer's `qkv`, `qk` or `q` matrix.
fn gemma_host_parts(spec: &str) -> Result<Vec<&'static str>> {
    const ALL: [&str; 6] = ["qkv", "o", "gate_up", "down", "ple_gate", "ple_proj"];
    Ok(match spec.trim() {
        "all" => ALL.to_vec(),
        "mlp" => vec!["gate_up", "down"],
        "attn" | "mixer" => vec!["qkv", "o"],
        s => s
            .split(',')
            .map(|t| ALL.iter().copied().find(|&a| a == t.trim()).ok_or_else(|| HerbertError::Config(format!("--tune weights.host_parts={spec}: all, mlp, attn or a list of {}", ALL.join(",")))))
            .collect::<Result<_>>()?,
    })
}

/// `weights.plan` for Gemma (herbert-cuda-q4's `place`): the device's bytes estimated from the shapes before any is uploaded (the
/// quantised copies, the f16 ones kept, the embedding table, the K/V caches of `cap` positions, a prefill block's activations,
/// the decode's scratch, 384 MiB for the rest; 2.5 % of the budget and 256 MiB kept free, the 26B's `moe.plan` margin) against
/// the device-local heap's budget (`VK_EXT_memory_budget`). While they exceed it, in this order: the embedding table in the
/// host's memory (a row read over the bus a token: the head reads the quantised copy), the projections of the fewest last
/// layers (read whole over the bus every token, in place by the prefill's GEMM), the K/V caches of the fewest last layers.
/// `moe_planned`: `moe.plan` places the expert stacks after this (they count as in the host here, it fits them in what is left).
/// Sets `t`'s `weights.embed_host`, `weights.host_layers` and `weights.kv_host`; the line it returns says what.
fn plan_host(c: &GemmaConfig, t: &mut Tuning, gpu: &Gpu, cap: usize, drop_f16: bool, moe_planned: bool, asked: &dyn Fn(&str) -> bool) -> Option<String> {
    let (h, nl, vocab, ple) = (c.hidden_size, c.num_layers, c.vocab_size, c.ple_dim);
    let (q4, q8) = (t.weights_q4 != 0, t.weights_q8);
    let qb = |n: usize, k: usize| -> u64 {
        let nk = (n * k) as u64;
        let mut b = 0;
        if q4 {
            // `gemm.tuile` with the weights or their scales by tiles: a second copy of the same size.
            let tiled = n.is_multiple_of(64) && k.is_multiple_of(64) && t.gemm_tuiles.iter().any(|e| (e.0 as usize, e.1 as usize) == (k, n) && e.5 & 3 != 0);
            b += ((nk / 2).next_multiple_of(256) + nk / 32 * 2) * if tiled { 2 } else { 1 };
        }
        if q8 != 0 {
            b += nk.next_multiple_of(256) + if q8 == 2 { n as u64 * 8 } else { nk / 32 * 2 };
        }
        b
    };
    let experts_host = super::engine::host_layer_set(&t.weights_experts_host, nl).ok()?;
    let kv_asked = asked("weights.kv_host=");
    let kv_set = super::engine::host_layer_set(&t.weights_kv_host, nl).ok()?;
    let (mut dense, mut kv) = (Vec::with_capacity(nl), Vec::with_capacity(nl));
    let mut fixed = 0u64;
    for l in 0..nl {
        let hd = c.head_dim_of(l);
        let (qw, inter, qkvw) = (c.num_heads * hd, c.inter_of(l), c.qkv_width_of(l));
        let mut d = qb(qkvw, h) + qb(h, qw) + qb(2 * inter, h) + qb(h, inter);
        if ple > 0 {
            d += qb(ple, h) + qb(h, ple);
        }
        dense.push(d);
        if !drop_f16 {
            fixed += 2 * (h * qkvw + h * qw + 3 * h * inter + 2 * h * ple) as u64;
        }
        kv.push(if c.kv_source(l) == l { (2 * c.kv_heads_of(l) * cap * hd * 2) as u64 } else { 0 });
        fixed += (2 * (6 * h + 2 * hd) + 16) as u64;
        if let Some(m) = c.moe {
            fixed += (2 * (4 * h + m.num_experts + m.num_experts * h)) as u64;
            if !moe_planned && !experts_host[l] {
                fixed += qb(m.num_experts * 2 * m.inter, h) + qb(m.num_experts * h, m.inter);
            }
        }
    }
    let kv_fixed: u64 = (0..nl).filter(|&l| kv_asked && !kv_set[l]).map(|l| kv[l]).sum();
    // The head (the tied embedding's quantised copy), the per-layer model projection, the RoPE tables.
    fixed += qb(vocab, h) + (cap * (c.head_dim + c.global_head_dim) * 2) as u64;
    if ple > 0 {
        fixed += qb(nl * ple, h) + if drop_f16 { 0 } else { (2 * nl * ple * h) as u64 };
    }
    // The decode's scratch (the split attention's scores for up to 128 slices, the logits, an image's rows) and a prefill block.
    let max_hd = c.head_dim.max(c.global_head_dim);
    fixed += (c.num_heads * (cap + 128) * 4 + c.num_heads * 128 * (max_hd + 2) * 4 + 3 * vocab * 2 + IMAGE_ROWS * h * 2) as u64;
    let rows = if t.prefill_block > 1 { batch::block_rows(t.prefill_block) } else { 0 };
    let block = rows as u64 * batch::block_bytes_per_row(c, t, gpu, cap);
    fixed += block + (384u64 << 20);
    let table = (vocab * h * 2) as u64;
    let dev_heap = (0..gpu.mem_props.memory_heap_count as usize).filter(|&i| gpu.mem_props.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).max_by_key(|&i| gpu.mem_props.memory_heaps[i].size)?;
    let host_heap = (0..gpu.mem_props.memory_heap_count as usize).find(|&i| !gpu.mem_props.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))?;
    let b = gpu.memory_budget()?;
    let (budget, usage) = b[dev_heap];
    let room = budget.saturating_sub(usage + budget / 40 + (256 << 20));
    let host_room = (b[host_heap].0 * 9 / 10).saturating_sub(b[host_heap].1);
    let embed_asked = asked("weights.embed_host=");
    // The device's bytes with the table in the host or not, the projections of the last `nd` layers and the K/V of the last `nk`.
    let total = |eh: bool, nd: usize, nk: usize| -> u64 {
        let mut s = fixed + kv_fixed + if eh { 0 } else { table };
        for l in 0..nl {
            s += if l >= nl - nd { 0 } else { dense[l] };
            if !kv_asked {
                s += if l >= nl - nk { 0 } else { kv[l] };
            }
        }
        s
    };
    let gib = |x: u64| x as f64 / (1u64 << 30) as f64;
    let eh0 = t.weights_embed_host != 0;
    let need = total(eh0, 0, 0);
    let head = format!(
        "[plan] device budget {:.2} GiB ({:.2} used, {:.2} kept free): {:.2} GiB estimated (projections {:.2}, K/V of {cap} positions {:.2}, the embedding table {:.2}, a block of {rows} rows {:.2}, the rest {:.2})",
        gib(budget),
        gib(usage),
        gib(budget / 40 + (256 << 20)),
        gib(need),
        gib(dense.iter().sum()),
        gib(if kv_asked { kv_fixed } else { kv.iter().sum() }),
        gib(if eh0 { 0 } else { table }),
        gib(block),
        gib(fixed - block)
    );
    if need <= room {
        return Some(format!("{head} -> everything as asked on the device"));
    }
    let eh = eh0 || (!embed_asked && q4 | (q8 != 0));
    // By default (and `weights.plan=2`) the K/V caches before the projections: a sliding layer's attention reads its window's
    // positions only, a projection is read whole every token. 31B on the RTX 4080, same ids either way, prefill / decode
    // tok/s: 84 / 8.9 against 43 / 4.15 (a short question), 1 024 / 7.34 against 435 / 4.14 (653 tokens); the server at 32k
    // decodes at 9.01 against 1.61. `weights.plan=1` asked: the projections first.
    let (mut nd, mut nk) = (0, 0);
    let kv_first = t.weights_plan == 2 || (t.weights_plan == 1 && !asked("weights.plan="));
    if kv_first && !kv_asked {
        while nk < nl && total(eh, 0, nk) > room {
            nk += 1;
        }
        while nd < nl && total(eh, nd, nk) > room {
            nd += 1;
        }
    } else {
        while nd < nl && total(eh, nd, 0) > room {
            nd += 1;
        }
        while !kv_asked && nk < nl && total(eh, nd, nk) > room {
            nk += 1;
        }
    }
    let end = total(eh, nd, nk);
    let host = if eh && !eh0 { table } else { 0 } + (nl - nd..nl).map(|l| dense[l]).sum::<u64>() + (nl - nk..nl).map(|l| kv[l]).sum::<u64>();
    if end > room || host > host_room {
        return Some(format!("{head} -> no placement fits the device's {:.2} GiB and the host's {:.2} GiB left: the weights as asked", gib(room), gib(host_room)));
    }
    let mut what = Vec::new();
    if eh && !eh0 {
        t.weights_embed_host = 1;
        what.push(format!("the embedding table ({:.2} GiB, a row read over the bus a token)", gib(table)));
    }
    if nd > 0 {
        t.weights_host_layers = format!("last:{nd}");
        t.weights_host_parts = "all".into();
        what.push(format!("the projections of the last {nd} layers ({:.2} GiB, read over the bus every token)", gib((nl - nd..nl).map(|l| dense[l]).sum())));
    }
    if nk > 0 {
        t.weights_kv_host = format!("last:{nk}");
        what.push(format!("the K/V of the last {nk} layers ({:.2} GiB)", gib((nl - nk..nl).map(|l| kv[l]).sum())));
    }
    Some(format!("{head} -> in the host's memory: {}; {:.2} GiB on the device of {:.2}", what.join(", "), gib(end), gib(room)))
}

/// Gemma 4's decode level: `gemma.decode=` when asked, else `b` on Intel, else none (the keys alone). `exact`: the keys that keep
/// the bits of the kernels without them (G1); `p`: other float sums, `pair`: `p` with the experts' pair, `b`: the int8 dot
/// products (the presets in [`GemmaEngine::load`]).
fn decode_level<'a>(gpu: &Gpu, tune: &'a [String]) -> &'a str {
    if let Some(v) = tune.iter().rev().find_map(|t| t.strip_prefix("gemma.decode=")) {
        return v;
    }
    if gpu.props.vendor_id == super::context::VENDOR_INTEL { "b" } else { "" }
}

impl GemmaEngine {
    pub fn load(model_dir: &Path, o: &Options) -> Result<GemmaEngine> {
        let started = Instant::now();
        // The shares of a load of E4B on the RX 9060 XT: the device, the checkpoint's tensors, the Q4_0 copies (most of a first
        // load; a copy from the cache after), the pipelines, the autotune (`core::progress`, read by the server's /props).
        crate::core::progress::begin();
        crate::core::progress::stage("device", 0.0, 0.03);
        let mut gpu = Gpu::open(o.device.as_deref(), o.subgroup)?;
        // `gemma.decode` (see [`decode_level`]): the levels past `exact` run the decode on subgroups of 16, the device opened
        // again with them unless `--subgroup` was given.
        let level = decode_level(&gpu, &o.tune);
        if matches!(level, "p" | "pair" | "b") && o.subgroup.is_none() && gpu.subgroup != 16 && gpu.require_subgroup && (gpu.min_subgroup..=gpu.max_subgroup).contains(&16) {
            drop(gpu);
            gpu = Gpu::open(o.device.as_deref(), Some(16))?;
        }
        eprintln!("[vulkan] {}", gpu.summary());
        let mut arena = Arena::new(&gpu)?;
        eprintln!("[vulkan] {}", arena.describe(&gpu));
        crate::core::progress::stage("checkpoint", 0.03, 0.05);
        let ck = GemmaCheckpoint::load(model_dir)?;
        let c = ck.config.clone();
        eprintln!(
            "[loader] {} — hidden {}, {} layers ({} sharing K/V), {} heads / {} kv × {} (global {}), intermediate {}, per-layer input {}, vocab {}",
            c.model_type, c.hidden_size, c.num_layers, c.num_kv_shared_layers, c.num_heads, c.num_kv_heads, c.head_dim, c.global_head_dim, c.intermediate_size, c.ple_dim, c.vocab_size
        );
        let (h, vocab, ple, nl) = (c.hidden_size, c.vocab_size, c.ple_dim, c.num_layers);
        let cap = o.capacity.min(c.max_position_embeddings);
        let max_range = gpu.props.limits.max_storage_buffer_range as u64;
        let sg = gpu.subgroup;
        let mut tuning = Tuning::for_device(&gpu, &o.tune, h as u32)?;
        let pf_sg = match tuning.prefill_sg {
            0 if sg != 32 && gpu.coopmat && gpu.require_subgroup && (gpu.min_subgroup..=gpu.max_subgroup).contains(&32) => 32,
            0 => sg,
            n => n,
        };
        // The decode attention (4080, 40 k positions: 77 → 109 tok/s, 8 k: 109 → 118): 32 slices for the sliding layers, 64 for the
        // global ones, two query heads of the KV group per workgroup (their keys and values read once), unless asked otherwise.
        let asked = |key: &str| o.tune.iter().any(|t| t.starts_with(key));
        if tuning.sdpa_split == 8 && !asked("sdpa.split=") {
            tuning.sdpa_split = 32;
        }
        if tuning.sdpa_splitg == 0 && !asked("sdpa.splitg=") {
            tuning.sdpa_splitg = 64;
        }
        if tuning.sdpa_gq == 0 && !asked("sdpa.gq=") {
            tuning.sdpa_gq = 2;
        }
        // The SIMT GEMM's devices (no cooperative matrices; `Tuning::defaults` cuts their blocks every 4 layers): a layer a
        // submission, the pace's budget (`prefill.budget`, per submission) within amdgpu's timeout (`lockup_timeout`, 2 s on Linux
        // 7.0: past it the device is lost). Raphael iGPU (RADV), p5 (652 tokens) prefill tok/s: E4B 26.7 at blocks of 512 a layer
        // a submission, 25.2–26.2 at 64 by four; 12B 5.2 at 128 or 256 a layer a submission (512: lost), 2.1 at 16 by four, 4.0
        // token by token; E2B 104–107 either way.
        if tuning.prefill_split > 1 && !asked("prefill.split=") {
            tuning.prefill_split = 1;
        }
        if tuning.prefill_split > 0 && !asked("prefill.budget=") {
            tuning.prefill_budget = 1000;
        }
        let profiled = std::env::var_os("HERBERT_VK_PROFILE").is_some();
        let auto_decode = tuning.auto_decode != 0 && !asked("sdpa.split=") && !asked("sdpa.splitg=") && !asked("sdpa.gq=") && !o.profile && !profiled;
        let auto_sdpa = tuning.auto_sdpa != 0 && !asked("sdpa.qt=") && !asked("sdpa.hg=") && !o.profile && !profiled;
        // AMD, Q4: the small blocks' int8 tile for the large blocks too, without the GEMM autotune. The autotune already picks it
        // there (the large tile 42242 is 2.5x slower in `gemm_q4_khr` on the RX 9060 XT) but costs 7.7 s a load (27 s the first).
        // E2B, GFX capped, prefill tok/s at 4 096 / 16 384 / 40 000: autotune 8 413 / 5 108 / 2 952, this 8 375 / 5 093 / 2 927,
        // the same text, loaded in 37.4 → 29.6 s. The int8 copies keep the autotune (10 613 / 5 788 / 3 190 against 9 332 / 5 416 /
        // 3 077 on 42242, 7 944 / 4 968 / 2 898 on 22222).
        // AMD, the 12B and larger (no per-layer input): two tiles of 16 queries per group of the tensor-core prefill attention
        // (`sdpa.qt`; the full layers then take 4 query heads a workgroup). RX 9060 XT, GFX capped, 12B Q4 prefill tok/s at 4 096 /
        // 16 384: 1 771 / 1 220 → 1 814 / 1 312, the same text (qt 4: 1 784 / 1 295); E2B within ±1.7 %, left at 1.
        if gpu.props.vendor_id == super::context::VENDOR_AMD && c.ple_dim == 0 && !asked("sdpa.qt=") {
            tuning.sdpa_qt = 2;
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
        // Intel Xe2 (the G31, 2026-12-07): the prefill's Q4 projections and the 26B's expert segments on the 16-bit
        // cooperative-matrix GEMM against the Q4_0 copies (`gemm.coopq4`, `moe.seg=2`): 26B-A4B prefill at 664 / 1 540 / 4 490
        // tokens 889.8 / 810.3 / 686.5 → 1 080.9 / 955.2 / 774.3 tok/s; KLD against the prompt token by token 0.2907 → 0.0506,
        // top-1 73.2 → 90.1 %. AMD and NVIDIA keep theirs until measured.
        if gpu.props.vendor_id == super::context::VENDOR_INTEL && tuning.weights_q4 != 0 {
            if !asked("gemm.coopq4=") {
                tuning.gemm_coopq4 = 1;
            }
            if !asked("moe.seg=") {
                tuning.moe_seg = 2;
            }
        }
        // Intel (the G31, branch vk-g31-decode of 03–04/12/2026, ported 07/12): the decode's keys that keep the ids
        // of the kernels without them (the same sums in the same order), each unless asked: the experts' route found by every
        // invocation at once (`moe.route`, also the prefill's), the MLP's and the expert block's independent dispatches without
        // a barrier between them (`moe.overlap`), the head norms of q and k without the barrier after them (`attn.overlap`),
        // the experts' GeLU·up once before their `down` (`moe.gelu`), the norms' loops unrolled at emission (`norm.unroll`), two rows a subgroup in the Q4 matvecs (`matvec.rows4=2`).
        // 26B-A4B, 300 tokens: 61.0 → 77.2 tok/s with the first four, the same ids (b72a9c80); `norm.unroll` 111.6–112.7 →
        // 116.5–117.5 at the `q4.dot` level, the same ids as that level. The levels that change the ids (`fuse.norm=0`,
        // `--subgroup 16`, `weights.q4cvt=0`, `moe.pair`, `q4.dot`, `q4.pre`, `matvec.ksplit`, `norm.chain`, `q4.l2`) stay keys,
        // set by the `gemma.decode` levels below. Every level (Intel's default `b`, or one asked elsewhere) starts from these.
        if !level.is_empty() {
            if !asked("moe.route=") {
                tuning.moe_route = 1;
            }
            if !asked("moe.overlap=") {
                tuning.moe_overlap = 1;
            }
            if !asked("attn.overlap=") {
                tuning.attn_overlap = 1;
            }
            if !asked("moe.gelu=") {
                tuning.moe_gelu = 1;
            }
            if !asked("norm.unroll=") {
                tuning.norm_unroll = 1;
            }
            // Two rows a subgroup in the Q4 matvecs (`matvec.rows4=2`, 4 elsewhere) at the levels `exact` and `p`: the same ids at
            // every level, the perplexity's `.kld` and `.nll` identical to the byte at `exact`; 07/12, 2 passes each: exact 79.5–79.7
            // against 79.1–79.9 with 4 (79.0–79.3 → 79.9–80.6 in the first measure), p 102.8–103.3 against 98.9–99.6; `pair`
            // 106.9 against 107.9–108.2 and `b` 114.7 against 117.6–117.7 keep 4.
            if matches!(level, "exact" | "p") && !asked("matvec.rows4=") {
                tuning.matvec_rows_q4 = 2;
            }
        }
        // `gemma.decode` past `exact` (07/12/2026: the three levels kept, `b` the default on Intel), each key unless
        // asked: `p` the other float sums (`fuse.norm=0 weights.q4cvt=0`, subgroups of 16), `pair` with the experts' pair
        // (`moe.pair=1`, the bits of `p`), `b` the int8 dot products (`q4.dot=4 q4.pre=1 matvec.ksplit=8 q4.l2=3`). 26B-A4B on
        // the G31, 300 tokens: exact 79.0–80.6 tok/s, p 99.5–100.1, pair 107.7–107.9, b 116.3–117.6; KLD of the decode alone
        // against the exact one 0 / 0.0367 / 0.0367 / 0.0893, end to end against the prompt token by token 0.0506 / 0.0530 /
        // 0.0530 / 0.0698.
        if level != "exact" && !level.is_empty() {
            if !asked("fuse.norm=") {
                tuning.fuse_norm = 0;
            }
            if !asked("weights.q4cvt=") {
                tuning.weights_q4cvt = 0;
            }
        }
        if matches!(level, "pair" | "b") && !asked("moe.pair=") {
            tuning.moe_pair = 1;
        }
        if level == "b" {
            if !asked("q4.dot=") {
                tuning.q4_dot = 4;
                tuning.q4_opt.dot = 4;
            }
            if !asked("q4.pre=") {
                tuning.q4_pre = 1;
            }
            if !asked("matvec.ksplit=") {
                tuning.matvec_ksplit = 8;
            }
            if !asked("q4.l2=") {
                tuning.q4_l2 = 3;
            }
        }
        eprintln!("[gemma] decode level {} (gemma.decode), subgroups of {}", if level.is_empty() { "none" } else { level }, gpu.subgroup);
        crate::spv::set_unroll_norms(tuning.norm_unroll != 0);
        if gpu.props.vendor_id == super::context::VENDOR_AMD && tuning.weights_q4 != 0 && !asked("gemm.auto=") && !tuning.gemm_s8_set {
            tuning.gemm_auto = 0;
            tuning.gemm_s8_k = tuning.gemm_s8_ksmall;
        }
        let up = |arena: &mut Arena, data: &[u8]| -> Result<Buffer> {
            if data.len() as u64 > max_range {
                return Err(HerbertError::Backend(format!("a tensor of {} MiB exceeds maxStorageBufferRange ({} MiB)", data.len() >> 20, max_range >> 20)));
            }
            arena.alloc_with(&gpu, data, Place::Device)
        };
        let up_parts = |arena: &mut Arena, parts: &[&[u8]]| -> Result<Buffer> {
            let total: u64 = parts.iter().map(|p| p.len() as u64).sum();
            if total > max_range {
                return Err(HerbertError::Backend(format!("a tensor of {} MiB exceeds maxStorageBufferRange ({} MiB)", total >> 20, max_range >> 20)));
            }
            let b = arena.alloc(&gpu, total, Place::Device)?;
            let mut off = 0u64;
            for p in parts {
                arena.upload(&gpu, b, off, p)?;
                off += p.len() as u64;
            }
            Ok(b)
        };

        // The 16-bit copies of the projections, only when a kernel the tuning lets run reads them (`weights.drop=0` keeps them).
        let mut f16_reader = batch::f16_projections_read(&c, &tuning, &gpu, pf_sg, cap);
        // A prefill that would read them (the 16-bit GEMM, a device without int8 matrices) but whose copies do not fit the device
        // beside the quantised ones: the prompt token by token through the decode instead, which reads the quantised copies.
        // Gemma 4 31B on the Ryzen 9 9900X's integrated GPU (RADV, 63.5 GiB heap, no int8): 58 GiB of f16 copies and 16 GiB of
        // Q4_0 put the heap at 77 GiB and the first prefill block lost the device (4 November 2026); token by token, 22.6 GiB.
        if f16_reader.is_some() && (tuning.weights_q4 != 0 || tuning.weights_q8 != 0) && !asked("weights.drop=") && !asked("prefill.block=") {
            let mut proj = 0u64;
            for l in 0..nl {
                let (qw, inter) = (c.num_heads * c.head_dim_of(l), c.inter_of(l));
                proj += (h * c.qkv_width_of(l) + qw * h + 3 * h * inter + 2 * h * ple) as u64;
            }
            let experts = c.moe.map_or(0, |m| (nl * m.num_experts * 3 * m.inter * h) as u64);
            let per_weight = if tuning.weights_q4 != 0 { 0.5625 } else { 1.0625 };
            let quantised = ((proj + experts + (vocab * h) as u64) as f64 * per_weight) as u64;
            let need = 2 * proj + quantised + (2 * vocab * h) as u64 + (1u64 << 30);
            let heap = (0..gpu.mem_props.memory_heap_count as usize).filter(|&i| gpu.mem_props.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).max_by_key(|&i| gpu.mem_props.memory_heaps[i].size);
            let room = match (gpu.memory_budget(), heap) {
                (Some(b), Some(i)) => Some(b[i].0.saturating_sub(b[i].1)),
                (None, Some(i)) => Some(gpu.mem_props.memory_heaps[i].size),
                _ => None,
            };
            if let Some(room) = room.filter(|&r| need > r) {
                let gib = |x: u64| x as f64 / (1u64 << 30) as f64;
                eprintln!(
                    "[load] the f16 copies of the projections ({:.2} GiB) and the quantised ones ({:.2} GiB) do not fit the device's {:.2} GiB: the prompt token by token (prefill.block=1)",
                    gib(2 * proj),
                    gib(quantised),
                    gib(room)
                );
                tuning.prefill_block = 1;
                f16_reader = batch::f16_projections_read(&c, &tuning, &gpu, pf_sg, cap);
            }
        }
        let drop_f16 = tuning.weights_drop != 0 && f16_reader.is_none();
        match &f16_reader {
            None if drop_f16 => eprintln!("[load] the f16 copies of the projections are not uploaded: the decode and the prefill read their Q4_0 or int8 copies"),
            None => eprintln!("[load] the f16 copies of the projections are kept (weights.drop=0)"),
            Some(why) => eprintln!("[load] the f16 copies of the projections are kept: {why}"),
        }
        // `weights.plan`: what goes to the host's memory when the model does not fit the device (Gemma 4 31B on a 16 GB card).
        let moe_planned = c.moe.is_some() && tuning.moe_plan != 0 && !asked("weights.experts_host=") && !asked("moe.cache=") && tuning.weights_q4 != 0;
        if tuning.weights_plan != 0 && !asked("weights.host_layers=") && (tuning.weights_q4 != 0 || tuning.weights_q8 != 0) {
            if let Some(line) = plan_host(&c, &mut tuning, &gpu, cap, drop_f16, moe_planned, &asked) {
                eprintln!("{line}");
            }
        }
        let dense_host = super::engine::host_layer_set(&tuning.weights_host_layers, nl)?;
        let dense_parts = gemma_host_parts(&tuning.weights_host_parts)?;
        let kv_host = super::engine::host_layer_set(&tuning.weights_kv_host, nl)?;
        // A projection `layers.{l}.{part}` whose copies go to the host's memory (`weights.host_layers`, `weights.host_parts`).
        let dense_in_host = |name: &str| -> bool {
            name.strip_prefix("layers.").and_then(|r| r.split_once('.')).is_some_and(|(l, part)| {
                let part = if part == "qk" || part == "q" { "qkv" } else { part };
                dense_parts.contains(&part) && l.parse::<usize>().is_ok_and(|l| dense_host[l])
            })
        };
        // ── weights ──
        // The embedding table in as many buffers as the bindings' range asks (`weights.range` lowers it, for the tests).
        let range = if tuning.weights_range > 0 { max_range.min((tuning.weights_range as u64) << 20) } else { max_range };
        let embed_rows = split_rows(vocab, h, range)?;
        // `weights.embed_host`: the table in the host's memory, read over the bus a row a token (5.5 KiB on the 26B), when the head
        // reads its Q4_0 or int8 copy (else the head would read the whole table every token); 1.47 GiB of the device freed on
        // the 12B and larger (262 144 × 2 816 × 2 bytes).
        let embed_place = if tuning.weights_embed_host != 0 && (tuning.weights_q4 != 0 || tuning.weights_q8 != 0) { Place::Host } else { Place::Device };
        let (embed, embed_split) = {
            let table = ck.bytes("embed_tokens.weight", vocab * h)?;
            if embed_rows.len() == 1 {
                (arena.alloc_with(&gpu, &table, embed_place)?, Vec::new())
            } else {
                let mut split = Vec::with_capacity(embed_rows.len());
                let mut at = 0;
                for &rows in &embed_rows {
                    split.push((arena.alloc_with(&gpu, &table[at * h * 2..(at + rows) * h * 2], embed_place)?, rows));
                    at += rows;
                }
                eprintln!("[load] the embedding table ({} MiB) in {} buffers of {:?} rows: the bindings stop at {} MiB", table.len() >> 20, split.len(), embed_rows, range >> 20);
                (split[0].0, split)
            }
        };
        let final_norm = up(&mut arena, &ck.bytes("norm.weight", h)?)?;
        // The per-layer input branch (E2B, E4B; `hidden_size_per_layer_input` 0 on the 12B and larger: placeholders).
        let ple_model_proj = if drop_f16 || ple == 0 { arena.alloc(&gpu, 16, Place::Device)? } else { up(&mut arena, &ck.bytes("per_layer_model_projection.weight", nl * ple * h)?)? };
        let ple_proj_norm = if ple == 0 { arena.alloc(&gpu, 16, Place::Device)? } else { up(&mut arena, &ck.bytes("per_layer_projection_norm.weight", ple)?)? };
        let mut layers: Vec<GLayer> = Vec::with_capacity(nl);
        crate::core::progress::stage("weights", 0.05, 0.25);
        for l in 0..nl {
            crate::core::progress::step(l, nl);
            let p = |f: &str| format!("layers.{l}.{f}");
            let hd = c.head_dim_of(l);
            let (qw, kw) = (c.num_heads * hd, c.kv_heads_of(l) * hd);
            let inter = c.inter_of(l);
            let own_kv = c.kv_source(l) == l;
            let qkv = if drop_f16 {
                arena.alloc(&gpu, 16, Place::Device)?
            } else if own_kv && c.k_eq_v_of(l) {
                let q = ck.bytes(&p("self_attn.q_proj.weight"), qw * h)?;
                let k = ck.bytes(&p("self_attn.k_proj.weight"), kw * h)?;
                up_parts(&mut arena, &[&q, &k])?
            } else if own_kv {
                let q = ck.bytes(&p("self_attn.q_proj.weight"), qw * h)?;
                let k = ck.bytes(&p("self_attn.k_proj.weight"), kw * h)?;
                let v = ck.bytes(&p("self_attn.v_proj.weight"), kw * h)?;
                up_parts(&mut arena, &[&q, &k, &v])?
            } else {
                up(&mut arena, &ck.bytes(&p("self_attn.q_proj.weight"), qw * h)?)?
            };
            layers.push(GLayer {
                input_ln: up(&mut arena, &ck.bytes(&p("input_layernorm.weight"), h)?)?,
                post_attn_ln: up(&mut arena, &ck.bytes(&p("post_attention_layernorm.weight"), h)?)?,
                pre_ff_ln: up(&mut arena, &ck.bytes(&p("pre_feedforward_layernorm.weight"), h)?)?,
                post_ff_ln: up(&mut arena, &ck.bytes(&p("post_feedforward_layernorm.weight"), h)?)?,
                post_ple_ln: if ple == 0 { arena.alloc(&gpu, 16, Place::Device)? } else { up(&mut arena, &ck.bytes(&p("post_per_layer_input_norm.weight"), h)?)? },
                layer_scalar: up(&mut arena, &ck.bytes(&p("layer_scalar"), 1)?)?,
                qkv,
                q_norm: up(&mut arena, &ck.bytes(&p("self_attn.q_norm.weight"), hd)?)?,
                k_norm: if own_kv { Some(up(&mut arena, &ck.bytes(&p("self_attn.k_norm.weight"), hd)?)?) } else { None },
                o: if drop_f16 { arena.alloc(&gpu, 16, Place::Device)? } else { up(&mut arena, &ck.bytes(&p("self_attn.o_proj.weight"), h * qw)?)? },
                gate_up: if drop_f16 {
                    arena.alloc(&gpu, 16, Place::Device)?
                } else {
                    up_parts(&mut arena, &[&ck.bytes(&p("mlp.gate_proj.weight"), inter * h)?, &ck.bytes(&p("mlp.up_proj.weight"), inter * h)?])?
                },
                down: if drop_f16 { arena.alloc(&gpu, 16, Place::Device)? } else { up(&mut arena, &ck.bytes(&p("mlp.down_proj.weight"), h * inter)?)? },
                ple_gate: if drop_f16 || ple == 0 { arena.alloc(&gpu, 16, Place::Device)? } else { up(&mut arena, &ck.bytes(&p("per_layer_input_gate.weight"), ple * h)?)? },
                ple_proj: if drop_f16 || ple == 0 { arena.alloc(&gpu, 16, Place::Device)? } else { up(&mut arena, &ck.bytes(&p("per_layer_projection.weight"), h * ple)?)? },
                // 26B-A4B: the router and the norms in 16 bits; the expert stacks only as their quantised copies (keys).
                moe: match c.moe {
                    Some(mc) => {
                        if tuning.weights_q4 == 0 && tuning.weights_q8 == 0 {
                            return Err(HerbertError::Config("the expert block needs the Q4_0 or int8 copies (weights.q4 or weights.q8)".into()));
                        }
                        let e = mc.num_experts;
                        Some(GMoe {
                            router_scale: up(&mut arena, &ck.bytes(&p("router.scale"), h)?)?,
                            per_expert_scale: up(&mut arena, &ck.bytes(&p("router.per_expert_scale"), e)?)?,
                            router: up(&mut arena, &ck.bytes(&p("router.proj.weight"), e * h)?)?,
                            pre_ff_ln_2: up(&mut arena, &ck.bytes(&p("pre_feedforward_layernorm_2.weight"), h)?)?,
                            post_ff_ln_1: up(&mut arena, &ck.bytes(&p("post_feedforward_layernorm_1.weight"), h)?)?,
                            post_ff_ln_2: up(&mut arena, &ck.bytes(&p("post_feedforward_layernorm_2.weight"), h)?)?,
                            gate_up: arena.alloc(&gpu, 16, Place::Device)?,
                            down: arena.alloc(&gpu, 16, Place::Device)?,
                        })
                    }
                    None => None,
                },
            });
        }
        // The matrices: name, the f16 buffer the copy is registered by, the checkpoint's tensors it joins (rows), `n × k`.
        let mut mats: Vec<(String, Buffer, Vec<(String, usize)>, usize, usize)> = vec![
            ("embed_tokens".into(), embed, vec![("embed_tokens.weight".into(), vocab * h)], vocab, h),
        ];
        if ple > 0 {
            mats.push(("per_layer_model_projection".into(), ple_model_proj, vec![("per_layer_model_projection.weight".into(), nl * ple * h)], nl * ple, h));
        }
        for l in 0..nl {
            let p = |f: &str| format!("layers.{l}.{f}");
            let hd = c.head_dim_of(l);
            let (qw, kw) = (c.num_heads * hd, c.kv_heads_of(l) * hd);
            let inter = c.inter_of(l);
            let lw = &layers[l];
            if c.kv_source(l) == l && c.k_eq_v_of(l) {
                mats.push((p("qk"), lw.qkv, vec![(p("self_attn.q_proj.weight"), qw * h), (p("self_attn.k_proj.weight"), kw * h)], qw + kw, h));
            } else if c.kv_source(l) == l {
                mats.push((p("qkv"), lw.qkv, vec![(p("self_attn.q_proj.weight"), qw * h), (p("self_attn.k_proj.weight"), kw * h), (p("self_attn.v_proj.weight"), kw * h)], qw + 2 * kw, h));
            } else {
                mats.push((p("q"), lw.qkv, vec![(p("self_attn.q_proj.weight"), qw * h)], qw, h));
            }
            mats.push((p("o"), lw.o, vec![(p("self_attn.o_proj.weight"), h * qw)], h, qw));
            mats.push((p("gate_up"), lw.gate_up, vec![(p("mlp.gate_proj.weight"), inter * h), (p("mlp.up_proj.weight"), inter * h)], 2 * inter, h));
            mats.push((p("down"), lw.down, vec![(p("mlp.down_proj.weight"), h * inter)], h, inter));
            if ple > 0 {
                mats.push((p("ple_gate"), lw.ple_gate, vec![(p("per_layer_input_gate.weight"), ple * h)], ple, h));
                mats.push((p("ple_proj"), lw.ple_proj, vec![(p("per_layer_projection.weight"), h * ple)], h, ple));
            }
            if let (Some(m), Some(mc)) = (lw.moe, c.moe) {
                let (e, mi) = (mc.num_experts, mc.inter);
                mats.push((p("experts.gate_up"), m.gate_up, vec![(p("experts.gate_up_proj"), e * 2 * mi * h)], e * 2 * mi, h));
                mats.push((p("experts.down"), m.down, vec![(p("experts.down_proj"), e * h * mi)], e * h, mi));
            }
        }
        // `moe.plan`: where the expert stacks go, from what this machine has: the device's budget left after the rest of the model,
        // its K/V for the capacity and a prefill block of 1 024 rows, the host's budget; `moe_kernels::plan_experts`.
        if let (Some(mc), true) = (c.moe, tuning.moe_plan != 0 && !asked("weights.experts_host=") && !asked("moe.cache=") && tuning.weights_q4 != 0) {
            let q4_bytes = |n: usize, k: usize| ((n * k / 2) as u64).next_multiple_of(256) + (n * k / 32 * 2) as u64;
            let (mut experts, mut others) = (0u64, 0u64);
            for (name, _, _, n, k) in &mats {
                if name.contains(".experts.") {
                    experts += q4_bytes(*n, *k);
                } else if !dense_in_host(name) {
                    others += q4_bytes(*n, *k);
                }
            }
            let stack = experts / nl as u64;
            let kv: u64 = (0..nl).filter(|&l| c.kv_source(l) == l && !kv_host[l]).map(|l| (2 * c.kv_heads_of(l) * cap * c.head_dim_of(l) * 2) as u64).sum();
            let (e, kk) = (mc.num_experts, mc.top_k);
            let rows = 1024usize;
            let batch = rows as u64 * batch::block_bytes_per_row(&c, &tuning, &gpu, cap);
            let misc = 384u64 << 20;
            let dev_heap = (0..gpu.mem_props.memory_heap_count as usize).filter(|&i| gpu.mem_props.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).max_by_key(|&i| gpu.mem_props.memory_heaps[i].size);
            let host_heap = (0..gpu.mem_props.memory_heap_count as usize).find(|&i| !gpu.mem_props.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL));
            match (gpu.memory_budget(), dev_heap, host_heap) {
                (Some(b), Some(dh), Some(hh)) => {
                    let (budget, usage) = b[dh];
                    // The budget shrinks as the process fills the heap (RX 9060 XT on Windows: 15.06 GiB before the copies, 14.71 after;
                    // the rest of the model as estimated here before the block, 3.74 GiB, against 3.55 measured at 12, 22 and 22 stacks
                    // in the host with 64, 64 and 32 slots): 2.5 % of it and 256 MiB kept free.
                    let margin = budget / 40 + (256 << 20);
                    let room = budget.saturating_sub(usage + others + kv + batch + misc + margin);
                    // The host's memory the device maps: 90 % of its budget, less what is used (Windows, 32 GB: the 30 stacks of
                    // 0.40 GiB in the host, 12.21 GiB used of a budget of 15.19).
                    let host_room = (b[hh].0 * 9 / 10).saturating_sub(b[hh].1);
                    let w = tuning.moe_plan_w as f64 / 10.0;
                    match mk::plan_experts(nl as u32, e as u32, kk as u32, stack, room, host_room, rows as u32, w) {
                        Some((n, slots, dec, pre)) => {
                            tuning.weights_experts_host = format!("last:{n}");
                            tuning.moe_cache = if n > 0 { slots } else { 0 };
                            let gib = |x: u64| x as f64 / (1u64 << 30) as f64;
                            eprintln!(
                                "[moe] plan: device budget {:.2} GiB ({:.2} used), the rest of the model {:.2}, K/V {:.2}, a block of {rows} rows {:.2}: {:.2} GiB for {nl} stacks of {:.2} -> {n} in the host, {} slots a layer; the bus a generated token {:.1} MiB, a prompt token {:.1} MiB (weight {w})",
                                gib(budget), gib(usage), gib(others), gib(kv), gib(batch), gib(room), gib(stack), tuning.moe_cache, dec / (1u64 << 20) as f64, pre / (1u64 << 20) as f64
                            );
                        }
                        None => eprintln!("[moe] plan: no placement fits the device's {:.2} GiB and the host's {:.2} GiB left: the stacks as asked", room as f64 / (1u64 << 30) as f64, host_room as f64 / (1u64 << 30) as f64),
                    }
                }
                _ => eprintln!("[moe] plan: no VK_EXT_memory_budget: the stacks as asked"),
            }
        }
        // `weights.experts_host`: the expert stacks' copies of those layers in the host's memory (the decode reads them over the bus).
        let experts_host = super::engine::host_layer_set(&tuning.weights_experts_host, nl)?;
        let place_of = |name: &str| -> Place {
            let host = name.strip_prefix("layers.").and_then(|r| r.split_once('.')).is_some_and(|(l, part)| part.starts_with("experts.") && l.parse::<usize>().is_ok_and(|l| experts_host[l]));
            if host || dense_in_host(name) {
                Place::Host
            } else {
                Place::Device
            }
        };
        // The int8 copies of the decode's weights (`weights.q8`): the projections of every layer, the per-layer model projection and the
        // tied embedding as the head; built from the f16 values, or read back from their cache (`~/.cache/herbert/<model>/
        // gemma4_q8_{row,block}_v1.hvkq4`, beside the Q4 one; under `--q4-cache FILE`, `FILE.q8row` / `FILE.q8block`; none with
        // `HERBERT_CACHE=0`): the same bytes either way. 10.9 s a load for the E2B on the RX 9060 XT.
        let mut q8: HashMap<vk::Buffer, (Buffer, u64)> = HashMap::new();
        if tuning.weights_q8 != 0 {
            let t0 = Instant::now();
            let row_mode = tuning.weights_q8 == 2;
            let (quantizer, tag) = if row_mode { (q4cache::QUANTIZER_Q8_ROW, "row") } else { (q4cache::QUANTIZER_Q8_BLOCK, "block") };
            let path = match &o.q4_cache {
                Some(p) if p.as_os_str().is_empty() => None,
                Some(p) => {
                    let mut f = p.as_os_str().to_owned();
                    f.push(format!(".q8{tag}"));
                    Some(std::path::PathBuf::from(f))
                }
                None => super::engine::q4_cache_file(model_dir, o, &format!("gemma4_q8_{tag}_v1.hvkq4")),
            };
            let mut sources = Vec::with_capacity(mats.len());
            for (name, _, parts, n, k) in &mats {
                let mut raws = Vec::with_capacity(parts.len());
                for (t, len) in parts {
                    raws.push((t.clone(), ck.bytes_raw(t, *len)?));
                }
                sources.push((name.clone(), raws, *n, *k));
            }
            let fp = path.as_ref().map(|_| q4cache::fingerprint_for(quantizer, &sources));
            let cache = match (&path, &fp) {
                (Some(p), Some(fp)) if p.exists() => match q4cache::Q4Cache::open_for(p, fp, quantizer) {
                    Ok(Ok(cache)) => Some(cache),
                    Ok(Err(why)) => {
                        eprintln!("[q8cache] {}: {why}: built again and rewritten", p.display());
                        None
                    }
                    Err(e) => {
                        eprintln!("[q8cache] {}: {e}: built again and rewritten", p.display());
                        None
                    }
                },
                _ => None,
            };
            let mut writer = match (&path, &cache) {
                (Some(p), None) => match p.parent().map(std::fs::create_dir_all).transpose().map_err(HerbertError::from).and_then(|_| q4cache::Writer::create(p)) {
                    Ok(w) => Some(w),
                    Err(e) => {
                        eprintln!("[q8cache] {}: {e}: not written", p.display());
                        None
                    }
                },
                _ => None,
            };
            let (mut from_cache, mut bytes_all) = (0usize, 0u64);
            for (name, f16buf, parts, n, k) in &mats {
                let (n, k) = (*n, *k);
                let qb = if let Some((bytes, so, _, _)) = cache.as_ref().and_then(|c| c.get(name, n, k)) {
                    from_cache += 1;
                    bytes_all += bytes.len() as u64;
                    (arena.alloc_with(&gpu, bytes, place_of(name))?, so)
                } else {
                    let mut halves = Vec::with_capacity(parts.len());
                    for (t, len) in parts {
                        halves.push(ck.bytes(t, *len)?);
                    }
                    let joined: Vec<u8> = if halves.len() == 1 { Vec::new() } else { halves.iter().map(|h| &**h).collect::<Vec<&[u8]>>().concat() };
                    let src: &[u8] = if halves.len() == 1 { &halves[0] } else { &joined };
                    let (bytes, so) = quantize_q8(src, n, k, row_mode);
                    bytes_all += bytes.len() as u64;
                    if let Some(w) = writer.as_mut() {
                        if let Err(e) = w.add(name, n, k, so, 0.0, 0.0, &bytes) {
                            eprintln!("[q8cache] {}: {e}: not written", path.as_ref().unwrap().display());
                            writer.take().unwrap().abandon();
                        }
                    }
                    (arena.alloc_with(&gpu, &bytes, place_of(name))?, so)
                };
                q8.insert(f16buf.buf, qb);
            }
            let how = match &cache {
                Some(_) if from_cache == mats.len() => format!("read from {}", path.as_ref().unwrap().display()),
                Some(_) => format!("{from_cache} read from {}, the others built,", path.as_ref().unwrap().display()),
                None => "built".into(),
            };
            eprintln!("[q8] {} int8 weight matrices ({} MiB, per {tag}) {how} in {:.1} s", q8.len(), bytes_all >> 20, t0.elapsed().as_secs_f64());
            if let (Some(w), Some(fp), Some(p)) = (writer, &fp, &path) {
                let t1 = Instant::now();
                match w.finish_for(fp, quantizer) {
                    Ok(b) => eprintln!("[q8cache] {} written ({} MiB, fingerprint {fp}) in {:.1} s", p.display(), b >> 20, t1.elapsed().as_secs_f64()),
                    Err(e) => eprintln!("[q8cache] {}: {e}: not written", p.display()),
                }
            }
        }
        // The Q4_0 copies of the same matrices (`weights.q4`), from the bf16 values of the checkpoint, or read back from the cache
        // a previous load wrote (`--q4-cache`): the same bytes either way.
        let mut q4: HashMap<vk::Buffer, (Buffer, u64)> = HashMap::new();
        let mut q4t: HashMap<vk::Buffer, (Buffer, u64)> = HashMap::new();
        // `gemm.tuile`: the shapes whose weights (or scales) the prefill reads by tiles, a second copy each.
        let tiled = |n: usize, k: usize| n.is_multiple_of(64) && k.is_multiple_of(64) && tuning.gemm_tuiles.iter().any(|t| (t.0 as usize, t.1 as usize) == (k, n) && t.5 & 3 != 0);
        let pack = |arena: &mut Arena, bytes: &[u8], so: u64, n: usize, k: usize| -> Result<(Buffer, u64)> {
            let (dl, sl) = (n * k / 2, n * k / 16);
            let (pw, ps) = super::probe::pack_q4_tiles(&bytes[..dl], &bytes[so as usize..so as usize + sl], n, k, 64, 2);
            let mut all = vec![0u8; bytes.len()];
            all[..dl].copy_from_slice(&pw);
            all[so as usize..so as usize + sl].copy_from_slice(&ps);
            Ok((arena.alloc_with(&gpu, &all, Place::Device)?, so))
        };
        let mut q4l2: HashMap<vk::Buffer, Buffer> = HashMap::new();
        if tuning.weights_q4 != 0 {
            let t0 = Instant::now();
            // The tensors of each matrix as the checkpoint has them (mapped, not read: the cache's fingerprint samples them).
            let mut sources = Vec::with_capacity(mats.len());
            for (name, _, parts, n, k) in &mats {
                let mut raws = Vec::with_capacity(parts.len());
                for (t, len) in parts {
                    raws.push((t.clone(), ck.bytes_raw(t, *len)?));
                }
                sources.push((name.clone(), raws, *n, *k));
            }
            // The Q4 cache by default, as Qwen's (`~/.cache/herbert/<model>/gemma4_q4_0_v1.hvkq4`; `HERBERT_CACHE=0`, or an empty
            // `q4_cache`, for none): the copies were built at every load, 25 to 31 s for the E2B on the RX 9060 XT.
            let q4_path = super::engine::q4_cache_file(model_dir, o, "gemma4_q4_0_v1.hvkq4");
            let fp = q4_path.as_ref().map(|_| q4cache::fingerprint(&sources));
            let cache = match (&q4_path, &fp) {
                (Some(path), Some(fp)) if path.exists() => match q4cache::Q4Cache::open(path, fp) {
                    Ok(Ok(cache)) => Some(cache),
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
            let mut writer = match (&q4_path, &cache) {
                (Some(path), None) => match path.parent().map(std::fs::create_dir_all).transpose().map_err(HerbertError::from).and_then(|_| q4cache::Writer::create(path)) {
                    Ok(w) => Some(w),
                    Err(e) => {
                        eprintln!("[q4cache] {}: {e}: not written", path.display());
                        None
                    }
                },
                _ => None,
            };
            let (mut ss_w, mut ss_e, mut bytes_all, mut from_cache) = (0f64, 0f64, 0u64, 0usize);
            crate::core::progress::stage("q4", 0.25, 0.85);
            for (index, ((name, f16buf, _, n, k), (_, raws, _, _))) in mats.iter().zip(&sources).enumerate() {
                crate::core::progress::step(index, mats.len());
                let (n, k) = (*n, *k);
                let cached = cache.as_ref().and_then(|c| c.get(name, n, k));
                // q4.l2: the projections into the hidden size from a wider input, also interleaved (layout 2).
                let l2 = tuning.q4_l2 != 0 && n == h && k != h && k.is_multiple_of(32);
                let repack = |bytes: &[u8], so: u64| {
                    let (d, sc) = (&bytes[..n * k / 2], &bytes[so as usize..so as usize + n * k / 16]);
                    if tuning.q4_l2 == 3 { kn::q4_interleave3(d, sc, n, k) } else { kn::q4_interleave2(d, sc, n, k) }
                };
                let qb = if let Some((bytes, so, sw, se)) = cached {
                    from_cache += 1;
                    (ss_w, ss_e, bytes_all) = (ss_w + sw, ss_e + se, bytes_all + bytes.len() as u64);
                    if tiled(n, k) {
                        q4t.insert(f16buf.buf, pack(&mut arena, bytes, so, n, k)?);
                    }
                    if l2 {
                        q4l2.insert(f16buf.buf, arena.alloc_with(&gpu, &repack(bytes, so), place_of(name))?);
                    }
                    (arena.alloc_with(&gpu, bytes, place_of(name))?, so)
                } else {
                    let joined: Vec<u8> = if raws.len() == 1 { Vec::new() } else { raws.iter().map(|(_, r)| *r).collect::<Vec<&[u8]>>().concat() };
                    let src: &[u8] = if raws.len() == 1 { raws[0].1 } else { &joined };
                    let (bytes, so, sw, se) = quantize_q4(src, n, k);
                    (ss_w, ss_e, bytes_all) = (ss_w + sw, ss_e + se, bytes_all + bytes.len() as u64);
                    if let Some(w) = writer.as_mut() {
                        if let Err(e) = w.add(name, n, k, so, sw, se, &bytes) {
                            eprintln!("[q4cache] {}: {e}: not written", q4_path.as_ref().unwrap().display());
                            writer.take().unwrap().abandon();
                        }
                    }
                    if tiled(n, k) {
                        q4t.insert(f16buf.buf, pack(&mut arena, &bytes, so, n, k)?);
                    }
                    if l2 {
                        q4l2.insert(f16buf.buf, arena.alloc_with(&gpu, &repack(&bytes, so), place_of(name))?);
                    }
                    (arena.alloc_with(&gpu, &bytes, place_of(name))?, so)
                };
                q4.insert(f16buf.buf, qb);
            }
            {
                // The shapes `gemm.tuile` and `herbert-vk-probe --tuiles --shapes` take, as `K x N`.
                let mut shapes: Vec<String> = Vec::new();
                for (_, _, _, n, k) in &mats {
                    let s = format!("{k}x{n}");
                    if !shapes.contains(&s) {
                        shapes.push(s);
                    }
                }
                eprintln!("[q4] GEMM shapes (K x N): {}", shapes.join(" "));
            }
            if !q4t.is_empty() {
                eprintln!("[q4] {} matrices again by tiles of 64 x 64 ({} MiB)", q4t.len(), q4t.values().map(|v| v.0.size).sum::<u64>() >> 20);
            }
            let how = match &cache {
                Some(_) if from_cache == mats.len() => format!("read from {}", q4_path.as_ref().unwrap().display()),
                Some(_) => format!("{from_cache} read from {}, the others built,", q4_path.as_ref().unwrap().display()),
                None => "built".into(),
            };
            eprintln!(
                "[q4] {} Q4_0 weight matrices ({} MiB) {how} in {:.1} s, relative RMS error {:.2e}",
                q4.len(),
                bytes_all >> 20,
                t0.elapsed().as_secs_f64(),
                (ss_e / ss_w.max(f64::MIN_POSITIVE)).sqrt()
            );
            if let (Some(w), Some(fp)) = (writer, &fp) {
                let t1 = Instant::now();
                let path = q4_path.as_ref().unwrap();
                match w.finish(fp) {
                    Ok(b) => eprintln!("[q4cache] {} written ({} MiB, fingerprint {fp}) in {:.1} s", path.display(), b >> 20, t1.elapsed().as_secs_f64()),
                    Err(e) => eprintln!("[q4cache] {}: {e}: not written", path.display()),
                }
            }
        }
        // RoPE tables of the two kinds, and the K/V caches of the layers that produce them.
        crate::core::progress::stage("pipelines", 0.85, 0.9);
        let table = |arena: &mut Arena, v: &[Bf16]| arena.alloc_with(&gpu, crate::core::bf16::as_bytes(v), Place::Device);
        let (sc, ss) = rope_tables(c.sliding_rope, c.head_dim, cap, false);
        let (fc, fs) = rope_tables(c.full_rope, c.global_head_dim, cap, true);
        let (sliding_cos, sliding_sin) = (table(&mut arena, &sc)?, table(&mut arena, &ss)?);
        let (full_cos, full_sin) = (table(&mut arena, &fc)?, table(&mut arena, &fs)?);
        let mut caches: Vec<Option<(Buffer, Buffer)>> = Vec::with_capacity(nl);
        for l in 0..nl {
            if c.kv_source(l) == l {
                let bytes = (c.kv_heads_of(l) * cap * c.head_dim_of(l) * 2) as u64;
                // `weights.kv_host`: this layer's K/V in the host's memory, read and written there over the bus.
                let place = if kv_host[l] { Place::Host } else { Place::Device };
                caches.push(Some((arena.alloc(&gpu, bytes, place)?, arena.alloc(&gpu, bytes, place)?)));
            } else {
                caches.push(None);
            }
        }
        let mut vts: Vec<Option<Buffer>> = vec![None; nl];
        if tuning.sdpa_vt != 0 {
            for l in 0..nl {
                if c.kv_source(l) == l {
                    vts[l] = Some(arena.alloc(&gpu, (c.kv_heads_of(l) * cap * c.head_dim_of(l) * 2) as u64, Place::Device)?);
                }
            }
        }

        // ── activations ──
        let max_hd = c.head_dim.max(c.global_head_dim);
        let max_inter = (0..nl).map(|l| c.inter_of(l)).max().unwrap_or(0);
        let act = |arena: &mut Arena, n: usize| arena.alloc(&gpu, (n * 2) as u64, Place::Device);
        let state = arena.alloc(&gpu, 16, Place::Device)?;
        let io = arena.alloc(&gpu, 16, Place::Host)?;
        let ple_host = arena.alloc(&gpu, (nl * ple * 2) as u64, Place::Host)?;
        let ple_raw = act(&mut arena, nl * ple)?;
        // Split attention: `heads · splits` regions of `ceil(cap / splits)` scores.
        // `auto.decode` tries up to 128 slices: the scratch sized for them.
        let splits = if auto_decode { tuning.sdpa_split.max(tuning.sdpa_splitg).max(128) } else { tuning.sdpa_split.max(tuning.sdpa_splitg).max(1) } as usize;
        let scores = arena.alloc(&gpu, (c.num_heads * (cap + splits) * 4) as u64, Place::Device)?;
        let arg_partial = arena.alloc(&gpu, (kn::argmax_groups(vocab as u32) * 8) as u64, Place::Device)?;
        let arg_out = arena.alloc(&gpu, 16, Place::Device)?;
        let argmax_host = arena.alloc(&gpu, 16, Place::Host)?;
        let partial = arena.alloc(&gpu, (rk::split_scratch_words(c.num_heads as u32, splits as u32, max_hd as u32) * 4) as u64, Place::Device)?;
        let image = act(&mut arena, IMAGE_ROWS * h)?;
        let logits = act(&mut arena, vocab)?;
        let logits_host = arena.alloc(&gpu, (vocab * 2) as u64, Place::Host)?;
        let x_head = act(&mut arena, h)?;
        let rows = Rows {
            state: whole(state),
            x: whole(x_head),
            xn: whole(act(&mut arena, h)?),
            qkv: whole(act(&mut arena, c.max_qkv_width())?),
            q: whole(act(&mut arena, c.num_heads * max_hd)?),
            attn: whole(act(&mut arena, c.num_heads * max_hd)?),
            o_out: whole(act(&mut arena, h)?),
            gu: whole(act(&mut arena, 2 * max_inter)?),
            hb: whole(act(&mut arena, max_inter)?),
            pg: whole(act(&mut arena, ple)?),
            ph: whole(act(&mut arena, ple)?),
            ple_raw: whole(ple_raw),
            ple_proj: whole(act(&mut arena, nl * ple)?),
            ple_in: whole(act(&mut arena, nl * ple)?),
            moe: match c.moe {
                Some(mc) => Some(MoeRows {
                    h1: whole(act(&mut arena, h)?),
                    xr: whole(act(&mut arena, h)?),
                    scores: whole(act(&mut arena, mc.num_experts)?),
                    route: whole(act(&mut arena, 4 * mc.top_k)?),
                    egu: whole(act(&mut arena, mc.top_k * 2 * mc.inter)?),
                    ey: whole(act(&mut arena, mc.top_k * h)?),
                    eh: whole(act(&mut arena, mc.top_k * mc.inter)?),
                    xm: whole(act(&mut arena, h)?),
                    slot_route: whole(act(&mut arena, 4 * mc.top_k)?),
                    qa: whole(act(&mut arena, 8192)?),
                    qb: whole(act(&mut arena, 8192)?),
                }),
                None => None,
            },
        };

        // `moe.cache`: the decode's expert cache of each layer whose experts are in the host's memory (Q4_0 copies).
        let mut expert_caches: Vec<Option<ExpertCache>> = vec![None; nl];
        if let (Some(mc), true) = (c.moe, tuning.moe_cache > 0) {
            let (e, kk, mi, slots) = (mc.num_experts, mc.top_k, mc.inter, tuning.moe_cache as usize);
            if slots < kk || slots > e {
                return Err(HerbertError::Config(format!("--tune moe.cache={slots}: between top_k ({kk}) and the experts ({e})")));
            }
            for l in (0..nl).filter(|&l| experts_host[l]) {
                let m = layers[l].moe.expect("moe");
                if !(q4.contains_key(&m.gate_up.buf) && q4.contains_key(&m.down.buf)) {
                    return Err(HerbertError::Config("--tune moe.cache: the experts' Q4_0 copies (weights.q4)".into()));
                }
                let pool = |arena: &mut Arena, rows: usize, kd: usize| -> Result<(Buffer, u64)> {
                    let data = (slots * rows * kd / 2) as u64;
                    let so = data.next_multiple_of(256);
                    Ok((arena.alloc(&gpu, so + (slots * rows * kd / 32 * 2) as u64, Place::Device)?, so))
                };
                let gu_pool = pool(&mut arena, 2 * mi, h)?;
                let dn_pool = pool(&mut arena, h, mi)?;
                let words = mk::cache_state_words(e as u32, slots as u32, kk as u32) as usize;
                let mut st = vec![0u32; words];
                st[..e + slots].iter_mut().for_each(|w| *w = u32::MAX);
                let state = arena.alloc_with(&gpu, crate::core::bf16::as_bytes(&st), Place::Device)?;
                expert_caches[l] = Some(ExpertCache { state, gu_pool, dn_pool });
            }
            let n = expert_caches.iter().flatten().count();
            eprintln!("[moe] the decode's expert cache: {slots} slots in {n} layers, {:.2} GiB of pools", (n * slots * (2 * mi * h + h * mi) * 9 / 16) as f64 / (1u64 << 30) as f64);
        }
        let mut net = Net {
            attn_told: Vec::new(),
            expert_caches,
            list: Vec::new(),
            prof: None,
            unordered: false,
            xn_ready: false,
            moe_trace: match (c.moe, std::env::var_os("HERBERT_VK_MOE_TRACE")) {
                (Some(mc), Some(_)) => Some((arena.alloc(&gpu, (nl * 2 * mc.top_k * 4) as u64, Place::Host)?, None)),
                _ => None,
            },
            by_key: HashMap::new(),
            dump: o.dump_spv.clone(),
            c: c.clone(),
            cap,
            sg,
            pf_sg,
            key_sfx: "",
            eps: c.rms_norm_eps,
            tuning,
            layers,
            caches,
            vts,
            embed,
            embed_split,
            q8,
            q4,
            q4t,
            q4l2,
            s8_x: None,
            f16_kept: !drop_f16,
            w_tiled: false,
            x_asw: None,
            x_asw_prod: std::env::var("HERBERT_Q4R_XASWP").as_deref() == Ok("1"),
            x_asw_of: None,
            final_norm,
            ple_model_proj,
            ple_proj_norm,
            scores,
            partial,
            arg_partial,
            arg_out,
            image,
            sliding_cos,
            sliding_sin,
            full_cos,
            full_sin,
        };
        // ── the step: decode of one token, recorded once (again when the load's autotune changes its attention) ──
        // `HERBERT_VK_DUMP=path`: the hidden state after each layer is copied
        // aside; the file is written when the engine is dropped.
        let dump_path = std::env::var_os("HERBERT_VK_DUMP").map(std::path::PathBuf::from);
        let dbg = if dump_path.is_some() { Some(arena.alloc(&gpu, ((nl + 2) * h * 2) as u64, Place::Host)?) } else { None };
        if profiled {
            let pool = unsafe { gpu.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(4096), None) }
                .map_err(|e| HerbertError::Backend(format!("create_query_pool: {e}")))?;
            net.prof = Some(Prof { pool, names: Vec::new(), on: true, times: Vec::new(), pf_on: false, pf_names: Vec::new(), pf_total: HashMap::new(), pf_blocks: 0, pf_rows: 0, pf_each: Vec::new(), head_names: Vec::new(), head_on: false });
        }
        let step_bufs = StepBufs { rows: rows.clone(), io, state, ple_host, ple_raw, dbg };
        let cb_step = net.record_step(&gpu, &step_bufs)?;
        // The head, on the last token only.
        let cb_head = gpu.begin(false)?;
        if let Some(p) = net.prof.as_mut() {
            p.head_on = true;
        }
        net.head(&gpu, cb_head, &rows, logits)?;
        if let Some(p) = net.prof.as_mut() {
            p.head_on = false;
        }
        unsafe {
            if o.logits {
                gpu.device.cmd_copy_buffer(cb_head, logits.buf, logits_host.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: (vocab * 2) as u64 }]);
            }
            gpu.device.cmd_copy_buffer(cb_head, net.arg_out.buf, argmax_host.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 16 }]);
        }
        gpu.barrier_to_host(cb_head);
        gpu.end(cb_head)?;
        eprintln!("[engine] {} pipelines, {} KV caches, capacity {cap}", net.list.len(), net.caches.iter().flatten().count());
        eprintln!("[memory] loaded: usage / budget {}", gpu.budget_line());
        if arena.host_bytes > (64 << 20) {
            eprintln!("[host] {:.2} GiB in the host's memory read by the device over the bus, {:.2} GiB on the device", arena.host_bytes as f64 / (1u64 << 30) as f64, arena.device_bytes as f64 / (1u64 << 30) as f64);
        }
        let load_seconds = started.elapsed().as_secs_f64();
        let mut engine = GemmaEngine {
            gpu,
            arena,
            net,
            cb_step,
            step_bufs,
            cb_head,
            io,
            ple_host,
            logits_host,
            argmax_host,
            want_logits: o.logits,
            x_head,
            block: None,
            batch: None,
            score: None,
            score_on: false,
            pace: None,
            paced: false,
            max_submit: 0.0,
            moe_trace_file: match std::env::var_os("HERBERT_VK_MOE_TRACE") {
                Some(path) if c.moe.is_some() => Some(std::io::BufWriter::new(std::fs::File::create(path)?)),
                _ => None,
            },
            warm_far: usize::MAX,
            side: None,
            tower: None,
            unified: None,
            audio: None,
            audio_unified: None,
            ck,
            capacity: cap,
            pos: 0,
            argmax: 0,
            logits_cpu: vec![0; vocab],
            dbg: dbg.zip(dump_path),
            touch: None,
            gemm_cache: o.gemm_cache.clone(),
            tune_cache: super::engine::tune_cache_file(model_dir, o),
            auto_sdpa,
            load_seconds,
        };
        if engine.net.tuning.load_touch != 0 {
            if let Some((at, len)) = engine.ck.region("embed_tokens_per_layer.weight") {
                // SAFETY: the mapping lives as long as the engine, whose drop joins this thread first; the reads are of mapped bytes.
                engine.touch = Some(std::thread::spawn(move || {
                    let t0 = Instant::now();
                    let mut sum = 0u8;
                    for off in (0..len).step_by(4096) {
                        sum = sum.wrapping_add(unsafe { ((at + off) as *const u8).read_volatile() });
                    }
                    std::hint::black_box(sum);
                    eprintln!("[load] per-layer embeddings touched ({} MiB) in {:.2} s", len >> 20, t0.elapsed().as_secs_f64());
                }));
            }
        }
        crate::core::progress::stage("autotune", 0.9, 0.99);
        if auto_decode {
            engine.autotune_decode()?;
        }
        engine.autotune()?;
        if engine.net.tuning.prefill_prebuild != 0 && engine.batched() {
            let t0 = Instant::now();
            engine.prebuild()?;
            eprintln!("[load] prefill pipelines built in {:.3} s ({} pipelines)", t0.elapsed().as_secs_f64(), engine.net.list.len());
        }
        engine.load_seconds = started.elapsed().as_secs_f64();
        crate::core::progress::finish();
        Ok(engine)
    }

    pub fn config(&self) -> &GemmaConfig {
        &self.net.c
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    /// [`Gpu::check`]: `ERROR_DEVICE_LOST` when the device is lost, even if the submissions before returned no error.
    pub fn check_device(&self) -> Result<()> {
        self.gpu.check()
    }

    pub fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        Ok(())
    }

    /// Keep the first `pos` positions of the conversation and forget the
    /// rest: every layer's K/V cache is indexed by absolute position over the
    /// whole capacity (the sliding layers too), so what follows overwrites
    /// what was forgotten. The prefix a server request shares with the
    /// previous one is not computed again.
    pub fn truncate(&mut self, pos: usize) -> Result<()> {
        if pos > self.pos {
            return Err(HerbertError::Backend(format!("truncate to {pos} past the position {}", self.pos)));
        }
        self.pos = pos;
        Ok(())
    }

    /// One token through every layer and the head at the current position, and with the batched kernels one block of
    /// [`KEEP_WARM_ROWS`] rows from it too (the prefill's buffers and weight copies; none where the pace foretells more than half
    /// the prefill budget for them, nor from a position where one took more than [`KEEP_WARM_BLOCK_MAX`]), then back to it: the K/V of the
    /// positions before it untouched (those written from it on are overwritten by the next tokens fed), the logits and the
    /// greedy token restored. It keeps every buffer of the engine in use while the server idles (`--keep-warm`), so that the
    /// system does not evict them. `None` when the context is too full for it; else the seconds of the step, the block's rows
    /// (0 without the batched kernels) and its seconds.
    pub fn keep_warm(&mut self) -> Result<Option<(f64, usize, f64)>> {
        let p = self.pos;
        let rows = if self.batched() && p < self.warm_far { self.keep_warm_rows(KEEP_WARM_ROWS.min(self.text_block())) } else { 0 };
        if p + rows.max(1) >= self.capacity {
            return Ok(None);
        }
        let (argmax, logits, max_submit) = (self.argmax, self.logits_cpu.clone(), self.max_submit);
        let t = std::time::Instant::now();
        let r = self.step(KEEP_WARM_TOKEN, true);
        self.pos = p;
        let step_s = t.elapsed().as_secs_f64();
        let r = r.and_then(|_| {
            if rows == 0 {
                return Ok(());
            }
            let items = vec![(KEEP_WARM_TOKEN, KEEP_WARM_TOKEN); rows];
            self.log_block("keep-warm", rows);
            let b = self.run_block(&items, false, false);
            self.pos = p;
            b
        });
        (self.argmax, self.logits_cpu, self.max_submit) = (argmax, logits, max_submit);
        let block_s = t.elapsed().as_secs_f64() - step_s;
        if rows > 0 && block_s > KEEP_WARM_BLOCK_MAX {
            self.warm_far = self.warm_far.min(p);
        }
        r.map(|_| Some((step_s, rows, block_s)))
    }

    /// Positions reserved for the conversation.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The description of everything the K/V of a prefix depends on besides its tokens (`--prefix-cache`,
    /// herbert-serve's `prefix`): the executable's bytes (another build, other kernels), the device and its driver, the model's
    /// configuration, the tuning as the load left it (the GEMM picks of `gemm.auto` included) but for the sizes of the
    /// prefill blocks (`prefill.block`, `.chunk`, `.budget`, `.auto`: they cut the prompt into blocks, the bytes of a row's K/V
    /// do not follow from where a block starts; the pace moves them from one request to the next already), the capacity.
    /// `None` when the executable cannot be read.
    pub fn kv_fingerprint(&self) -> Option<String> {
        let exe = crate::vk::gemmcache::executable()?;
        let p = &self.gpu.props;
        let mut t = self.net.tuning.clone();
        (t.prefill_block, t.prefill_chunk, t.prefill_budget, t.prefill_auto, t.prefill_block_set) = (0, 0, 0, 0, false);
        Some(format!(
            "executable {exe}; device {} · ids {:#06x}:{:#06x} · driver {:#x} · api {:#x} · pipeline cache {}; f16 kept {}; batched {}; capacity {}; config {:?}; tuning {t:?}",
            self.gpu.summary(),
            p.vendor_id,
            p.device_id,
            p.driver_version,
            p.api_version,
            p.pipeline_cache_uuid.iter().map(|b| format!("{b:02x}")).collect::<String>(),
            self.net.f16_kept,
            self.batched(),
            self.capacity,
            self.net.c,
        ))
    }

    /// The pieces of the K/V caches positions `0..n` take, in order: per layer that has its own cache, K then V, per KV head,
    /// `(buffer, byte offset, bytes)` (a cache is `[kv_head][capacity][head_dim]` of 16-bit words).
    fn kv_pieces(&self, n: usize) -> Vec<(Buffer, u64, usize)> {
        let c = &self.net.c;
        let mut out = Vec::new();
        for (l, kv) in self.net.caches.iter().enumerate() {
            let Some((k, v)) = kv else { continue };
            let hd = c.head_dim_of(l);
            for b in [*k, *v] {
                for h in 0..c.kv_heads_of(l) {
                    out.push((b, (h * self.capacity * hd * 2) as u64, n * hd * 2));
                }
            }
        }
        out
    }

    /// The bytes of the K/V of positions `0..n` (every layer that has its own cache), as [`Self::kv_load`] takes them back.
    pub fn kv_save(&mut self, n: usize) -> Result<Vec<u8>> {
        if n > self.pos {
            return Err(HerbertError::Backend(format!("kv_save of {n} positions past the position {}", self.pos)));
        }
        let pieces = self.kv_pieces(n);
        let mut out = Vec::with_capacity(pieces.iter().map(|p| p.2).sum());
        // Through the staging buffer: a mapped device buffer read by the host directly (the BAR of a discrete GPU) is slow.
        // `HERBERT_VK_KV_DIRECT=1` reads it directly, to compare.
        let direct = std::env::var("HERBERT_VK_KV_DIRECT").is_ok_and(|v| v == "1");
        for (b, off, len) in pieces {
            let bytes = if direct { self.arena.download(&self.gpu, b, off, len)? } else { self.arena.download_staged(&self.gpu, b, off, len)? };
            out.extend_from_slice(&bytes);
        }
        Ok(out)
    }

    /// The bytes of [`Self::kv_save`]`(n)` of the bytes in it: the conversation is then those `n` positions (the logits are
    /// those of before: at least one token is fed before sampling).
    pub fn kv_load(&mut self, n: usize, bytes: &[u8]) -> Result<()> {
        if n >= self.capacity {
            return Err(HerbertError::Backend(format!("kv_load of {n} positions: the capacity is {}", self.capacity)));
        }
        let pieces = self.kv_pieces(n);
        let total: usize = pieces.iter().map(|p| p.2).sum();
        if total != bytes.len() {
            return Err(HerbertError::Backend(format!("kv_load of {n} positions: {} bytes, {total} expected", bytes.len())));
        }
        self.fence(n);
        self.pos = 0;
        let mut at = 0;
        for (b, off, len) in pieces {
            self.arena.upload(&self.gpu, b, off, &bytes[at..at + len])?;
            at += len;
        }
        self.pos = n;
        Ok(())
    }

    /// The positions a reused prefix is cut to a multiple of, so that the prompt's blocks start on the tensor-core attention's
    /// query tiles (`sdpatc`: [`crate::vk::fatc::QT`] · `sdpa.qt` rows): with the tiles cut elsewhere the bits of a row's
    /// attention differ (RTX 4080, E4B: the same request after 4 positions reused and from 0, other bytes at
    /// temperature 0; the SIMT attention gives the same ones), and a prefix read from the disk or kept aside would not give the
    /// bytes of the same prompt computed. 1 without the batched kernels.
    pub fn block_align(&self) -> usize {
        if self.batched() {
            (crate::vk::fatc::QT * self.net.tuning.sdpa_qt.max(1)) as usize
        } else {
            1
        }
    }

    /// Room for a second state kept aside, the first `slots` positions of every cache (less than the capacity):
    /// [`Self::side_save`], [`Self::side_swap`]. 0 removes it. The host bytes it may hold.
    pub fn side_enable(&mut self, slots: usize) -> Result<usize> {
        if slots == 0 {
            self.side = None;
            return Ok(0);
        }
        if slots >= self.capacity {
            return Err(HerbertError::Backend(format!("--side-slot {slots}: the capacity is {}", self.capacity)));
        }
        self.side = Some(Side { slots, kv: Vec::new(), pos: 0, valid: false });
        Ok(self.kv_bytes(slots))
    }

    /// The positions of the head a state kept aside holds (0: no side state).
    pub fn side_slots(&self) -> usize {
        self.side.as_ref().map_or(0, |s| s.slots)
    }

    /// A state is kept aside, whole.
    pub fn side_valid(&self) -> bool {
        self.side.as_ref().is_some_and(|s| s.valid)
    }

    /// The live state copied aside (its head; a longer state keeps the rest in the caches, behind the fence). What was kept
    /// aside is replaced. The bytes copied.
    pub fn side_save(&mut self) -> Result<usize> {
        let Some(slots) = self.side.as_ref().map(|s| s.slots) else { return Err(HerbertError::Backend("no side state (--side-slot)".into())) };
        let kv = self.kv_save(self.pos.min(slots))?;
        let n = kv.len();
        let side = self.side.as_mut().expect("checked");
        (side.kv, side.pos, side.valid) = (kv, self.pos, true);
        Ok(n)
    }

    /// The live state and the one kept aside exchanged: the K/V of the heads and the positions. The live state then writes
    /// past the head only at the cost of the one now aside, if that one is longer. The bytes copied both ways.
    pub fn side_swap(&mut self) -> Result<usize> {
        match &self.side {
            None => return Err(HerbertError::Backend("no side state (--side-slot)".into())),
            Some(s) if !s.valid => return Err(HerbertError::Backend("no state kept aside".into())),
            _ => {}
        }
        let slots = self.side.as_ref().expect("checked").slots;
        let live = self.kv_save(self.pos.min(slots))?;
        let side = self.side.take().expect("checked");
        let n = side.pos.min(slots);
        let mut at = 0;
        let r = (|| -> Result<()> {
            for (b, off, len) in self.kv_pieces(n) {
                self.arena.upload(&self.gpu, b, off, &side.kv[at..at + len])?;
                at += len;
            }
            Ok(())
        })();
        if let Err(e) = r {
            // The live head is partly overwritten: neither state is whole any more.
            self.pos = 0;
            self.side = Some(Side { slots, kv: Vec::new(), pos: 0, valid: false });
            return Err(e);
        }
        let bytes = live.len() + side.kv.len();
        let live_pos = std::mem::replace(&mut self.pos, side.pos);
        self.side = Some(Side { slots, kv: live, pos: live_pos, valid: true });
        Ok(bytes)
    }

    /// The live state is about to write positions below `to`: past the head, the rest of a longer state kept aside would be
    /// overwritten, that state is dropped.
    pub(crate) fn fence(&mut self, to: usize) {
        if let Some(s) = self.side.as_mut() {
            if s.valid && s.pos > s.slots && to > s.slots {
                s.valid = false;
                s.kv = Vec::new();
                eprintln!("[side] the live state reaches position {to}, past the {} positions of the head: the state of {} positions kept aside is dropped", s.slots, s.pos);
            }
        }
    }

    /// The bytes [`Self::kv_save`]`(n)` takes.
    pub fn kv_bytes(&self, n: usize) -> usize {
        self.kv_pieces(n).iter().map(|p| p.2).sum()
    }

    /// The decode attention on `split` slices (`splitg` on the global layers) of `gq` query heads a workgroup: the tuning, the
    /// step recorded again.
    fn set_decode_attention(&mut self, split: u32, splitg: u32, gq: u32) -> Result<()> {
        (self.net.tuning.sdpa_split, self.net.tuning.sdpa_splitg, self.net.tuning.sdpa_gq) = (split, splitg, gq);
        let cb = self.net.record_step(&self.gpu, &self.step_bufs)?;
        self.gpu.free(std::mem::replace(&mut self.cb_step, cb));
        Ok(())
    }

    /// The fastest of `reps` runs (after two to warm) of the decode attention of `layers` alone, summed over `positions` (the
    /// K/V and the queries there garbage: the attention's time does not follow the values; the MLP and the experts left out,
    /// whose reads of the host's memory would drown the differences). A run goes [`ATTN_PASSES`] times through the layers: one
    /// pass takes 0.5 to 5 ms, short enough that the submission's cost and the clock rising from idle weigh on it.
    fn time_attention(&mut self, layers: &[usize], positions: &[usize], reps: usize) -> Result<f64> {
        let cb = self.gpu.begin(false)?;
        unsafe { self.gpu.device.cmd_copy_buffer(cb, self.step_bufs.io.buf, self.step_bufs.state.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 16 }]) };
        self.gpu.barrier(cb);
        let rows = self.step_bufs.rows.clone();
        for _ in 0..ATTN_PASSES {
            for &l in layers {
                self.net.attention(&self.gpu, cb, l, &rows)?;
            }
        }
        self.gpu.end(cb)?;
        let mut total = 0.0;
        for &pos in positions {
            let mut best = f64::MAX;
            for i in 0..reps + 2 {
                // SAFETY: the mapped coherent host buffer of 16 bytes; the GPU is idle.
                unsafe {
                    let io = self.io.ptr as *mut u32;
                    io.write_volatile(0);
                    io.add(1).write_volatile(pos as u32);
                    io.add(2).write_volatile(0);
                    io.add(3).write_volatile(pos as u32 + 1);
                }
                let t0 = Instant::now();
                self.gpu.submit_wait(cb)?;
                if i >= 2 {
                    best = best.min(t0.elapsed().as_secs_f64());
                }
            }
            total += best / ATTN_PASSES as f64;
        }
        self.gpu.free(cb);
        Ok(total)
    }

    /// `auto.decode`: the decode attention's slices and query heads a workgroup, timed at load on the attention alone at
    /// positions `p / 2` and `p = min(capacity − 2, 32 768)`: per `sdpa.gq` (1, 2, 4 … up to the widest KV group), the fastest
    /// `sdpa.split` of 8 / 16 / 32 / 64 on the sliding layers and `sdpa.splitg` of 16 / 32 / 64 / 128 on the global ones; the
    /// fastest triple kept unless the current one is within 1 %. Filed in the autotune's cache (`vk::tunecache`) under the
    /// executable, the device and its driver, the configuration, the capacity and the tuning but these three keys, and read
    /// back by the next loads.
    fn autotune_decode(&mut self) -> Result<()> {
        let started = Instant::now();
        let p = &self.gpu.props;
        let mut base = self.net.tuning.clone();
        (base.sdpa_split, base.sdpa_splitg, base.sdpa_gq) = (0, 0, 0);
        let desc = crate::vk::gemmcache::executable().map(|exe| {
            format!(
                "gemma decode attention v1; executable {exe}; device {} · ids {:#06x}:{:#06x} · driver {:#x} · api {:#x} · pipeline cache {}; capacity {}; config {:?}; tuning {base:?}",
                self.gpu.summary(),
                p.vendor_id,
                p.device_id,
                p.driver_version,
                p.api_version,
                p.pipeline_cache_uuid.iter().map(|b| format!("{b:02x}")).collect::<String>(),
                self.capacity,
                self.net.c,
            )
        });
        let cache = self.tune_cache.clone().zip(desc);
        let pick = |tune: &[String], key: &str| tune.iter().find_map(|t| t.strip_prefix(key).and_then(|v| v.parse::<u32>().ok()));
        if let Some((path, desc)) = &cache {
            if let Some(tune) = crate::vk::tunecache::lookup(path, desc) {
                if let (Some(split), Some(splitg), Some(gq)) = (pick(&tune, "sdpa.split="), pick(&tune, "sdpa.splitg="), pick(&tune, "sdpa.gq=")) {
                    self.set_decode_attention(split, splitg, gq)?;
                    eprintln!("[autotune] decode attention read from {} (key {}): sdpa.split={split} sdpa.splitg={splitg} sdpa.gq={gq}", path.display(), crate::vk::tunecache::key(desc));
                    return Ok(());
                }
            }
        }
        let c = self.net.c.clone();
        let (nl, sg, heads) = (c.num_layers, self.net.sg, c.num_heads as u32);
        // The layers of each kind whose slices fit their heads (the others run the one kernel whatever the keys).
        let kinds: Vec<(bool, Vec<usize>)> = [true, false]
            .into_iter()
            .map(|sliding| (sliding, (0..nl).filter(|&l| c.sliding[l] == sliding && rk::sdpa_split_fits(c.head_dim_of(l) as u32, sg)).collect::<Vec<_>>()))
            .filter(|(_, ls)| !ls.is_empty())
            .collect();
        let group_of = |sliding: bool| kinds.iter().find(|k| k.0 == sliding).map(|k| heads / c.kv_heads_of(k.1[0]) as u32).unwrap_or(1);
        let widest = group_of(true).max(group_of(false));
        let gqs: Vec<u32> = std::iter::successors(Some(1u32), |&g| (g < widest).then_some(g * 2)).filter(|&g| g <= widest).collect();
        let far = self.capacity.saturating_sub(2).min(32768);
        let positions = [far / 2, far];
        let current = (self.net.tuning.sdpa_split, self.net.tuning.sdpa_splitg, self.net.tuning.sdpa_gq);
        // Per kind, per (slices, the query heads a workgroup the layers get): the time.
        let mut times: HashMap<(bool, u32, u32), f64> = HashMap::new();
        // The candidates: per kind, the slices × the query heads its layers get (a gq past the kind's group is the group).
        let mut cands: Vec<(usize, u32, u32)> = Vec::new();
        for (k, (sliding, _)) in kinds.iter().enumerate() {
            let splits: &[u32] = if *sliding { &[8, 16, 32, 64] } else { &[16, 32, 64, 128] };
            for &split in splits {
                for &gq in &gqs {
                    let c = (k, split, gq.min(group_of(*sliding)));
                    if !cands.contains(&c) {
                        cands.push(c);
                    }
                }
            }
        }
        // Two sweeps, the faster time of each candidate kept: the first runs with the clock still rising.
        for _ in 0..2 {
            for &(k, split, eff) in &cands {
                let (sliding, layers) = (kinds[k].0, kinds[k].1.clone());
                // The keys the attention reads; the step is recorded again once chosen.
                let t = &mut self.net.tuning;
                (t.sdpa_split, t.sdpa_splitg, t.sdpa_gq) = if sliding { (split, current.1, eff) } else { (current.0, split, eff) };
                let t = self.time_attention(&layers, &positions, 6)?;
                let e = times.entry((sliding, split, eff)).or_insert(f64::MAX);
                *e = e.min(t);
            }
        }
        let mut keys: Vec<_> = times.keys().copied().collect();
        keys.sort_by_key(|&(sliding, split, eff)| (!sliding, split, eff));
        let line: String = keys.iter().map(|k| format!(" {}{}/{}: {:.3} ms", if k.0 { "s" } else { "g" }, k.1, k.2, times[k] * 1e3)).collect();
        // A triple's time: each kind's at its slices and its query heads.
        let total = |split: u32, splitg: u32, gq: u32| -> f64 {
            kinds
                .iter()
                .map(|(sliding, _)| {
                    let n = if *sliding { split } else { splitg };
                    let eff = if gq == 0 { group_of(*sliding) } else { gq.min(group_of(*sliding)) };
                    times.get(&(*sliding, n, eff)).copied().unwrap_or(f64::MAX)
                })
                .sum()
        };
        let best_of = |sliding: bool, gq: u32| -> u32 {
            let splits: &[u32] = if sliding { &[8, 16, 32, 64] } else { &[16, 32, 64, 128] };
            let eff = gq.min(group_of(sliding));
            *splits.iter().min_by(|a, b| times.get(&(sliding, **a, eff)).unwrap_or(&f64::MAX).total_cmp(times.get(&(sliding, **b, eff)).unwrap_or(&f64::MAX))).expect("splits")
        };
        let t_cur = total(current.0, current.1, current.2);
        let (best, t_best) = gqs
            .iter()
            .map(|&gq| {
                let (s, g) = (if kinds.iter().any(|k| k.0) { best_of(true, gq) } else { current.0 }, if kinds.iter().any(|k| !k.0) { best_of(false, gq) } else { current.1 });
                ((s, g, gq), total(s, g, gq))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((current, t_cur));
        let chosen = if t_best < t_cur * 0.99 { best } else { current };
        self.set_decode_attention(chosen.0, chosen.1, chosen.2)?;
        eprintln!(
            "[autotune] decode attention at positions {} and {far} (s: sliding layers' sdpa.split, g: global layers' sdpa.splitg, / sdpa.gq):{line} -> split {} splitg {} gq {} ({:.3} ms against {:.3}; {:.1} s)",
            far / 2,
            chosen.0,
            chosen.1,
            chosen.2,
            total(chosen.0, chosen.1, chosen.2) * 1e3,
            t_cur * 1e3,
            started.elapsed().as_secs_f64()
        );
        if let Some((path, desc)) = &cache {
            let tune = vec![format!("sdpa.split={}", chosen.0), format!("sdpa.splitg={}", chosen.1), format!("sdpa.gq={}", chosen.2)];
            crate::vk::tunecache::store(path, desc, &tune, &format!("positions {} and {far}:{line}", far / 2), started.elapsed().as_secs_f64());
        }
        Ok(())
    }

    /// One token through the layers at the current position; with `head`, the
    /// Appends the routes the GPU just copied to the host (`HERBERT_VK_MOE_TRACE`): `kind` 0 the decode step's, 1 a prefill
    /// block's `rows` rows from position `pos`.
    pub(super) fn trace_routes(&mut self, kind: u32, rows: usize, pos: usize) -> Result<()> {
        use std::io::Write;
        let (Some(f), Some((step, blk)), Some(mc)) = (self.moe_trace_file.as_mut(), self.net.moe_trace, self.net.c.moe) else {
            return Ok(());
        };
        let nl = self.net.c.num_layers;
        let words = 2 * mc.top_k;
        let src = if kind == 0 { step } else { blk.expect("the block's trace") };
        // SAFETY: a mapped coherent host buffer the finished submission wrote (`[layers][rows][words]` words).
        let v = unsafe { std::slice::from_raw_parts(src.ptr as *const u32, nl * rows * words) };
        for w in [kind, rows as u32, pos as u32, nl as u32, mc.top_k as u32] {
            f.write_all(&w.to_le_bytes())?;
        }
        f.write_all(crate::core::bf16::as_bytes(v))?;
        f.flush()?;
        Ok(())
    }

    /// [`Self::trace_routes`] of a prefill block of `m` rows at `pos` (the block's trace holds `[layers][held rows][2 · top_k]`).
    pub(super) fn trace_block(&mut self, m: usize, pos: usize) -> Result<()> {
        use std::io::Write;
        let held = self.net.moe_trace.and_then(|(_, b)| b).map(|b| b.size as usize);
        let (Some(f), Some(bytes), Some(mc)) = (self.moe_trace_file.as_mut(), held, self.net.c.moe) else {
            return Ok(());
        };
        let blk = self.net.moe_trace.and_then(|(_, b)| b).expect("the block's trace");
        let nl = self.net.c.num_layers;
        let words = 2 * mc.top_k;
        let per_layer = bytes / 4 / nl;
        // SAFETY: a mapped coherent host buffer the finished submission wrote.
        let v = unsafe { std::slice::from_raw_parts(blk.ptr as *const u32, nl * per_layer) };
        for w in [1u32, m as u32, pos as u32, nl as u32, mc.top_k as u32] {
            f.write_all(&w.to_le_bytes())?;
        }
        for l in 0..nl {
            f.write_all(crate::core::bf16::as_bytes(&v[l * per_layer..l * per_layer + m * words]))?;
        }
        f.flush()?;
        Ok(())
    }

    /// logits and their argmax too.
    fn step(&mut self, token: u32, head: bool) -> Result<()> {
        if self.pos >= self.capacity {
            return Err(HerbertError::Backend(format!("the conversation reached the {} reserved positions", self.capacity)));
        }
        self.fence(self.pos + 1);
        let c = &self.net.c;
        let width = c.num_layers * c.ple_dim;
        let row = if width > 0 { self.ck.row("embed_tokens_per_layer.weight", token as usize, width)? } else { std::borrow::Cow::Borrowed(&[][..]) };
        // SAFETY: mapped coherent host buffers of 16 and `2 · width` bytes; the GPU is idle.
        unsafe {
            let io = self.io.ptr as *mut u32;
            io.write_volatile(token);
            io.add(1).write_volatile(self.pos as u32);
            io.add(2).write_volatile(0);
            io.add(3).write_volatile(self.pos as u32 + 1);
            std::ptr::copy_nonoverlapping(row.as_ptr(), self.ple_host.ptr, row.len());
        }
        if head {
            self.gpu.submit(&[self.cb_step, self.cb_head], true)?;
            self.read_head();
        } else {
            self.gpu.submit_wait(self.cb_step)?;
        }
        self.trace_routes(0, 1, self.pos)?;
        self.pos += 1;
        if let Some(p) = self.net.prof.as_mut() {
            // The head's stamps follow the step's when it ran.
            let n = p.names.len() + 1 + if head { p.head_names.len() } else { 0 };
            let mut t = vec![0u64; n];
            unsafe { self.gpu.device.get_query_pool_results(p.pool, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }
                .map_err(|e| HerbertError::Backend(format!("get_query_pool_results: {e}")))?;
            if p.times.is_empty() {
                p.times = vec![Vec::new(); p.names.len() + p.head_names.len()];
            }
            for i in 0..n - 1 {
                p.times[i].push(self.gpu.stamp_seconds(t[i], t[i + 1]));
            }
        }
        Ok(())
    }

    /// Rows `0..n` of the image buffer as `n` consecutive causal tokens (a
    /// recording's soft tokens).
    pub fn feed_audio_rows(&mut self, n: usize) -> Result<()> {
        if self.batched() {
            return self.feed_image_block(0, n, false, self.net.c.pad_token_id);
        }
        for r in 0..n {
            self.feed_image_row(r)?;
        }
        Ok(())
    }

    /// Append one row of the image buffer as a token (an audio soft token:
    /// the language model attends to them causally, one position each), with
    /// the padding token's per-layer inputs.
    pub fn feed_image_row(&mut self, row: usize) -> Result<()> {
        if self.batched() {
            return self.feed_image_block(row, 1, false, self.net.c.pad_token_id);
        }
        if row >= IMAGE_ROWS {
            return Err(HerbertError::Backend(format!("image row {row}: at most {IMAGE_ROWS}")));
        }
        if self.pos >= self.capacity {
            return Err(HerbertError::Backend(format!("the conversation reached the {} reserved positions", self.capacity)));
        }
        self.fence(self.pos + 1);
        let c = &self.net.c;
        let width = c.num_layers * c.ple_dim;
        let pad = if width > 0 { self.ck.row("embed_tokens_per_layer.weight", c.pad_token_id as usize, width)? } else { std::borrow::Cow::Borrowed(&[][..]) };
        // SAFETY: mapped coherent host buffers of 16 and `2 · width` bytes; the GPU is idle.
        unsafe {
            let io = self.io.ptr as *mut u32;
            io.write_volatile(0);
            io.add(1).write_volatile(self.pos as u32);
            io.add(2).write_volatile(row as u32 + 1);
            io.add(3).write_volatile(self.pos as u32 + 1);
            std::ptr::copy_nonoverlapping(pad.as_ptr(), self.ple_host.ptr, pad.len());
        }
        self.gpu.submit_wait(self.cb_step)?;
        self.pos += 1;
        Ok(())
    }

    fn read_head(&mut self) {
        // SAFETY: the head's copies wrote the argmax (and, when asked, `vocab`
        // logits) into mapped host buffers before the fence.
        unsafe {
            if self.want_logits {
                std::ptr::copy_nonoverlapping(self.logits_host.ptr as *const u16, self.logits_cpu.as_mut_ptr(), self.logits_cpu.len());
            }
            self.argmax = (self.argmax_host.ptr as *const u32).add(crate::vk::types::STATE_ARGMAX as usize).read_volatile();
        }
    }

    fn ensure_block(&mut self) -> Result<()> {
        if self.block.is_some() {
            return Ok(());
        }
        let (c, gpu) = (self.net.c.clone(), &self.gpu);
        let (h, ple, nl) = (c.hidden_size, c.ple_dim, c.num_layers);
        let n = IMAGE_ROWS;
        let max_hd = c.head_dim.max(c.global_head_dim);
        let max_inter = (0..nl).map(|l| c.inter_of(l)).max().unwrap_or(0);
        let qkv_w = c.max_qkv_width();
        let q_w = c.num_heads * max_hd;
        let a = &mut self.arena;
        let state_host = a.alloc(gpu, n as u64 * STATE_STRIDE, Place::Host)?;
        let state_dev = a.alloc(gpu, n as u64 * STATE_STRIDE, Place::Device)?;
        let ple_host = a.alloc(gpu, (n * nl * ple * 2) as u64, Place::Host)?;
        let ple_dev = a.alloc(gpu, (n * nl * ple * 2) as u64, Place::Device)?;
        let mk = |a: &mut Arena, per_row: usize| -> Result<Buffer> { a.alloc(gpu, (n * per_row * 2) as u64, Place::Device) };
        let x = mk(a, h)?;
        let xn = mk(a, h)?;
        let qkv = mk(a, qkv_w)?;
        let q = mk(a, q_w)?;
        let attn = mk(a, q_w)?;
        let o_out = mk(a, h)?;
        let gu = mk(a, 2 * max_inter)?;
        let hb = mk(a, max_inter)?;
        let pg = mk(a, ple)?;
        let ph = mk(a, ple)?;
        let ple_proj = mk(a, nl * ple)?;
        let ple_in = mk(a, nl * ple)?;
        let row = |b: Buffer, w: usize, i: usize| part(b, w, i * w);
        let rows = (0..n)
            .map(|i| Rows {
                state: Range { buf: state_dev.buf, offset: i as u64 * STATE_STRIDE, size: 16 },
                x: row(x, h, i),
                xn: row(xn, h, i),
                qkv: row(qkv, qkv_w, i),
                q: row(q, q_w, i),
                attn: row(attn, q_w, i),
                o_out: row(o_out, h, i),
                gu: row(gu, 2 * max_inter, i),
                hb: row(hb, max_inter, i),
                pg: row(pg, ple, i),
                ph: row(ph, ple, i),
                ple_raw: row(ple_dev, nl * ple, i),
                ple_proj: row(ple_proj, nl * ple, i),
                ple_in: row(ple_in, nl * ple, i),
                moe: None,
            })
            .collect();
        self.block = Some(Block { rows, state_host, state_dev, ple_host, ple_dev });
        Ok(())
    }

    /// The soft tokens of one image, already in the image buffer (rows
    /// `0..n`): appended as one block — every layer computes the K/V of the
    /// whole group before any of its tokens attends. The mask follows the text
    /// model's `use_bidirectional_attention`, as transformers'
    /// `create_masks_for_generate`: `"vision"` (12B, 26B A4B, 31B) lets the
    /// sliding layers show the group to itself, bidirectionally; `null` or
    /// absent (E2B, E4B) keeps every layer causal (llama.cpp's fix of the same
    /// mistake: #28318, #28335). `HERBERT_IMAGE_MASK=whole|causal` forces one
    /// or the other (a diagnostic).
    pub fn feed_image_rows(&mut self, n: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let whole = self.net.c.vision.as_ref().is_some_and(|v| v.bidirectional);
        eprintln!("[vision] image mask: {} ({n} soft tokens)", if whole { "whole" } else { "causal" });
        if self.batched() && n <= IMAGE_ROWS {
            return self.feed_image_block(0, n, whole, 0);
        }
        if n > IMAGE_ROWS {
            return Err(HerbertError::Backend(format!("{n} image tokens: at most {IMAGE_ROWS} per image")));
        }
        if self.pos + n > self.capacity {
            return Err(HerbertError::Backend(format!("the conversation reached the {} reserved positions", self.capacity)));
        }
        self.fence(self.pos + n);
        self.ensure_block()?;
        let c = self.net.c.clone();
        let width = c.num_layers * c.ple_dim;
        let pad = if width > 0 { self.ck.row("embed_tokens_per_layer.weight", 0, width)? } else { std::borrow::Cow::Borrowed(&[][..]) };
        let (p0, nl) = (self.pos, c.num_layers);
        let block = self.block.as_ref().expect("block");
        // SAFETY: mapped coherent host buffers sized for IMAGE_ROWS rows; the GPU is idle.
        unsafe {
            for i in 0..n {
                let st = block.state_host.ptr.add(i * STATE_STRIDE as usize) as *mut u32;
                st.write_volatile(0);
                st.add(1).write_volatile((p0 + i) as u32);
                st.add(2).write_volatile(i as u32 + 1);
                st.add(3).write_volatile((if whole { p0 + n } else { p0 + i + 1 }) as u32);
                std::ptr::copy_nonoverlapping(pad.as_ptr(), block.ple_host.ptr.add(i * pad.len()), pad.len());
            }
        }
        let gpu = &self.gpu;
        let cb = gpu.begin(true)?;
        unsafe {
            gpu.device.cmd_copy_buffer(cb, block.state_host.buf, block.state_dev.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: n as u64 * STATE_STRIDE }]);
            if width > 0 {
                gpu.device.cmd_copy_buffer(cb, block.ple_host.buf, block.ple_dev.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: (n * width * 2) as u64 }]);
            }
        }
        gpu.barrier(cb);
        let rows = &block.rows;
        let net = &mut self.net;
        let mut record = || -> Result<()> {
            for r in &rows[..n] {
                net.pre(gpu, cb, r)?;
            }
            for l in 0..nl {
                for r in &rows[..n] {
                    net.layer_a(gpu, cb, l, r)?;
                }
                for r in &rows[..n] {
                    net.layer_b(gpu, cb, l, r)?;
                }
            }
            Ok(())
        };
        let recorded = record();
        gpu.end(cb)?;
        let run = recorded.and_then(|_| gpu.submit_wait(cb));
        gpu.free(cb);
        run?;
        self.pos += n;
        Ok(())
    }

    /// Whether `n` text tokens go through the blocks: the batched kernels, unless their SIMT GEMM (`prefill.split`) would take
    /// them in a block under [`SIMT_MIN_ROWS`] rows, slower there than the decode's steps.
    fn text_batched(&self, n: usize) -> bool {
        self.batched() && !(self.net.tuning.prefill_split > 0 && n < SIMT_MIN_ROWS)
    }

    /// Append the tokens without computing logits.
    pub fn feed_tokens(&mut self, ids: &[u32]) -> Result<()> {
        if self.text_batched(ids.len()) {
            return self.feed_text_blocks(ids, false);
        }
        for &t in ids {
            self.step(t, false)?;
        }
        Ok(())
    }

    /// Append the tokens; the greedy token of the last one.
    pub fn prefill(&mut self, ids: &[u32]) -> Result<u32> {
        Ok(self.prefill_until(ids, &mut || false)?.expect("never stopped"))
    }

    /// [`Self::prefill`], `stop` asked before every block (every token without the batched kernels): once it says so, `None`,
    /// the conversation then the positions fed until there (their K/V whole).
    pub fn prefill_until(&mut self, ids: &[u32], stop: &mut dyn FnMut() -> bool) -> Result<Option<u32>> {
        if self.text_batched(ids.len()) && !ids.is_empty() {
            return Ok(self.feed_text_blocks_until(ids, true, stop)?.then_some(self.argmax));
        }
        for (i, &t) in ids.iter().enumerate() {
            if stop() {
                return Ok(None);
            }
            self.step(t, i + 1 == ids.len())?;
        }
        Ok(Some(self.argmax))
    }

    /// Decode from `first`; same contract as the Qwen engine's `generate`.
    pub fn generate(&mut self, first: u32, max_steps: usize, f: &mut dyn FnMut(u32, &[u16]) -> Result<Option<u32>>) -> Result<usize> {
        let mut token = first;
        let mut fed = 0;
        while fed < max_steps {
            self.step(token, true)?;
            fed += 1;
            match f(self.argmax, &self.logits_cpu)? {
                Some(next) => token = next,
                None => break,
            }
        }
        Ok(fed)
    }

    /// Run the head on the current last hidden state without feeding a token:
    /// used after an image block when the prompt ends on it.
    pub fn logits(&self) -> &[u16] {
        &self.logits_cpu
    }
}

impl Drop for GemmaEngine {
    fn drop(&mut self) {
        if let Some(t) = self.touch.take() {
            let _ = t.join();
        }
        if let Some((b, path)) = &self.dbg {
            let h = self.net.c.hidden_size;
            let n = (self.net.c.num_layers + 1) * h;
            // SAFETY: the host buffer holds (layers + 2) · hidden bf16, written before the last fence.
            let words = unsafe { std::slice::from_raw_parts(b.ptr as *const u16, n) };
            let f: Vec<f32> = words.iter().map(|&w| half_to_f32(w)).collect();
            let _ = std::fs::write(path, crate::core::bf16::as_bytes(&f));
        }
        if let Some(p) = &self.net.prof {
            if p.pf_blocks > 0 {
                let total: f64 = p.pf_total.values().map(|v| v.0).sum();
                let mut r: Vec<_> = p.pf_total.iter().collect();
                r.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
                eprintln!("[profile prefill] {} blocks, {} rows, GPU {:.1} ms ({:.0} rows/s)", p.pf_blocks, p.pf_rows, total * 1e3, p.pf_rows as f64 / total.max(1e-12));
                for (n, (t, c)) in r {
                    eprintln!("[profile prefill] {:>9.2} ms {:>5.1} %  ×{:<4} {:>8.1} µs each  {n}", t * 1e3, 100.0 * t / total.max(1e-12), c, t * 1e6 / *c as f64);
                }
                // The last block of each row count, with what each weight-bound kernel reads and computes (`profwork`).
                let top_k = self.net.c.moe.as_ref().map_or(0, |m| m.top_k);
                for (m, ks) in &p.pf_each {
                    let total: f64 = ks.iter().map(|k| k.1).sum();
                    eprintln!("[profile prefill block {m}] GPU {:.1} ms ({:.0} rows/s), {} operations", total * 1e3, *m as f64 / total.max(1e-12), ks.iter().map(|k| k.2).sum::<usize>());
                    let mut r: Vec<_> = ks.iter().collect();
                    r.sort_by(|a, b| b.1.total_cmp(&a.1));
                    for (n, t, c) in r {
                        eprintln!(
                            "[profile prefill block {m}] {:>9.2} ms {:>5.1} %  ×{:<4} {:>8.1} µs each  {n}{}",
                            t * 1e3,
                            100.0 * t / total.max(1e-12),
                            c,
                            t * 1e6 / *c as f64,
                            crate::vk::profwork::columns(n, *m, top_k, *c, *t)
                        );
                    }
                }
            }
            let med = |v: &[f64]| {
                let mut s = v.to_vec();
                s.sort_by(|a, b| a.total_cmp(b));
                s.get(s.len() / 2).copied().unwrap_or(0.0)
            };
            let mut by: HashMap<&str, (f64, usize)> = HashMap::new();
            let mut total = 0.0;
            for (n, v) in p.names.iter().chain(&p.head_names).zip(&p.times) {
                if v.is_empty() {
                    continue;
                }
                let m = med(v);
                total += m;
                let e = by.entry(n.as_str()).or_default();
                e.0 += m;
                e.1 += 1;
            }
            let mut r: Vec<_> = by.into_iter().collect();
            r.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
            eprintln!("[profile decode] {} operations, median GPU {:.1} µs per token ({} steps)", p.names.len(), total * 1e6, p.times.first().map_or(0, |v| v.len()));
            for (n, (t, c)) in r {
                let top_k = self.net.c.moe.as_ref().map_or(0, |m| m.top_k);
                let w = crate::vk::profwork::columns(n.strip_prefix("head:").unwrap_or(n), 1, top_k, c, t);
                eprintln!("[profile decode] {:>9.1} µs {:>5.1} %  ×{:<3} {:>7.2} µs each  {n}{w}", t * 1e6, 100.0 * t / total.max(1e-12), c, t * 1e6 / c as f64);
            }
        }
        unsafe { self.gpu.device.device_wait_idle().ok() };
        self.gpu.free(self.cb_step);
        self.gpu.free(self.cb_head);
        for p in &self.net.list {
            p.destroy(&self.gpu);
        }
        if let Some(t) = &self.tower {
            t.destroy(&self.gpu);
        }
        if let Some(u) = &self.unified {
            u.destroy(&self.gpu);
        }
        if let Some(t) = &self.audio {
            t.destroy(&self.gpu);
        }
        if let Some(u) = &self.audio_unified {
            u.destroy(&self.gpu);
        }
        self.arena.destroy(&self.gpu);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_rows_cover_the_table_within_the_range() {
        // Gemma-4 E4B's table on Intel's Windows driver: 1 280 MiB against 1 023.
        assert_eq!(split_rows(262_144, 2_560, 1_023 << 20).unwrap(), vec![131_072, 131_072]);
        // It fits: one buffer, the path of every other device.
        assert_eq!(split_rows(262_144, 2_560, 4_095 << 20).unwrap(), vec![262_144]);
        assert_eq!(split_rows(262_144, 1_536, 768 << 20).unwrap(), vec![262_144]);
        for (rows, width, limit) in [(262_144, 2_560, 256u64 << 20), (262_144, 1_536, 256 << 20), (262_145, 2_560, 1_023 << 20), (1_000, 64, 40_000)] {
            let parts = split_rows(rows, width, limit).unwrap();
            assert!(parts.len() > 1);
            assert_eq!(parts.iter().sum::<usize>(), rows);
            assert!(parts.iter().all(|&r| (r * width * 2) as u64 <= limit), "{parts:?}");
            assert!(parts[..parts.len() - 1].iter().all(|&r| r % 256 == 0 && r == parts[0]), "{parts:?}");
        }
        assert!(split_rows(1_000, 4_096, 1_000).is_err());
    }

    #[test]
    fn split_kernels_emit() {
        for parts in [vec![131_072u32, 131_072], vec![43_776, 43_776, 43_776, 43_776, 43_776, 43_264]] {
            let e = gk::embed_scaled_split(2_560, 50.5, 32, &parts);
            assert_eq!(e.bindings, 3 + parts.len() as u32);
            let r = rk::embed_rows_split(2_560, 50.5, 32, &parts);
            assert_eq!(r.bindings, 4 + parts.len() as u32);
        }
    }

    /// Greedy tokens and every logit of a prompt (batched prefill, then decode) under `tune`.
    fn run(model: &Path, tune: &[&str]) -> (Vec<u32>, Vec<Vec<u16>>) {
        run_cached(model, tune, None)
    }

    /// [`run`] with the Q4 cache at `cache`.
    fn run_cached(model: &Path, tune: &[&str], cache: Option<&Path>) -> (Vec<u32>, Vec<Vec<u16>>) {
        run_caches(model, tune, cache, None).0
    }

    /// [`run`] with the Q4 cache at `cache` and the `gemm.auto` cache at `gemm`; also the GEMMs picked.
    #[allow(clippy::type_complexity)]
    fn run_caches(model: &Path, tune: &[&str], cache: Option<&Path>, gemm: Option<&Path>) -> ((Vec<u32>, Vec<Vec<u16>>), Vec<(u32, u32, u8, u32)>) {
        let o = Options {
            device: std::env::var("HERBERT_VK_TEST_DEVICE").ok(),
            subgroup: None,
            capacity: 1024,
            dump_spv: None,
            tune: tune.iter().map(|s| s.to_string()).collect(),
            profile: false,
            logits: true,
            q4_cache: Some(cache.map_or_else(std::path::PathBuf::new, Path::to_path_buf)),
            gemm_cache: gemm.map(Path::to_path_buf),
        };
        let mut e = GemmaEngine::load(model, &o).expect("load");
        let picks = e.net.tuning.gemm_pick.clone();
        // Ids across the whole table, so that every part of a cut table is read; the image path is not taken.
        let ids: Vec<u32> = vec![2, 105, 2_364, 107, 818, 5_279, 529, 70_001, 131_071, 131_072, 199_999, 236_764, 262_143, 106, 107, 105, 4_368, 107];
        let first = e.prefill(&ids).expect("prefill");
        let (mut tokens, mut logits) = (vec![first], vec![e.logits().to_vec()]);
        e.generate(first, 24, &mut |t, l| {
            tokens.push(t);
            logits.push(l.to_vec());
            Ok(Some(t))
        })
        .expect("generate");
        // Token by token through the decode step too.
        e.reset().expect("reset");
        e.feed_tokens(&ids[..4]).expect("feed");
        for &t in &ids[4..] {
            e.generate(t, 1, &mut |t, l| {
                tokens.push(t);
                logits.push(l.to_vec());
                Ok(None)
            })
            .expect("step");
        }
        ((tokens, logits), picks)
    }

    /// The prefill attention by tiles of rows on the SIMT units (`sdpa.simt=1`, the largest tile; `sdpa.simt=8`) against a row
    /// a group (`sdpa.simt=0`), the tensor-core kernels off (`gemma.sdpa=0 sdpa.cm2=0`): a prompt of 700 tokens in blocks of
    /// 128 rows (past the sliding window of 512, a partial last block) then 8 tokens of decode give the same tokens and the same
    /// logits, bit for bit. Needs a device and a Gemma-4 checkpoint: `HERBERT_VK_TEST_MODEL=dir [HERBERT_VK_TEST_DEVICE=d]
    /// cargo test --release prefill_attention_tiles -- --nocapture`; fails without, unless `HERBERT_VK_TEST_NO_MODEL=1`.
    #[test]
    fn prefill_attention_tiles_same_outputs() {
        let Ok(model) = std::env::var("HERBERT_VK_TEST_MODEL") else {
            assert!(std::env::var_os("HERBERT_VK_TEST_NO_MODEL").is_some(), "HERBERT_VK_TEST_MODEL unset (HERBERT_VK_TEST_NO_MODEL=1 skips this test)");
            eprintln!("SKIPPED prefill_attention_tiles_same_outputs: HERBERT_VK_TEST_NO_MODEL set");
            return;
        };
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut ids: Vec<u32> = vec![2, 105, 2_364, 107];
        ids.extend((0..696).map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (1_000 + seed % 200_000) as u32
        }));
        let run = |simt: &str| -> (Vec<u32>, Vec<Vec<u16>>) {
            let tune = ["gemm.auto=0", "prefill.auto=0", "prefill.budget=0", "prefill.block=128", "auto.decode=0", "gemma.sdpa=0", "sdpa.cm2=0", simt];
            let o = Options {
                device: std::env::var("HERBERT_VK_TEST_DEVICE").ok(),
                subgroup: None,
                capacity: 1024,
                dump_spv: None,
                tune: tune.iter().map(|s| s.to_string()).collect(),
                profile: false,
                logits: true,
                q4_cache: Some(std::path::PathBuf::new()),
                gemm_cache: None,
            };
            let mut e = GemmaEngine::load(Path::new(&model), &o).expect("load");
            let first = e.prefill(&ids).expect("prefill");
            let (mut tokens, mut logits) = (vec![first], vec![e.logits().to_vec()]);
            e.generate(first, 8, &mut |t, l| {
                tokens.push(t);
                logits.push(l.to_vec());
                Ok(Some(t))
            })
            .expect("generate");
            (tokens, logits)
        };
        let (t0, l0) = run("sdpa.simt=0");
        for simt in ["sdpa.simt=1", "sdpa.simt=8"] {
            let (t1, l1) = run(simt);
            let same = l0.iter().zip(&l1).filter(|(a, b)| a == b).count();
            eprintln!("{simt}: tokens {t1:?} (rows: {t0:?}), {same} of {} logit rows identical", l0.len());
            assert_eq!(t0, t1, "tokens with {simt}");
            assert_eq!(same, l0.len(), "logits with {simt}");
        }
    }

    /// The embedding table cut into buffers (`weights.range=256`: 4 buffers for E2B, 6 for E4B) against one buffer, with the
    /// head on its Q4 copy (the default) and on the cut 16-bit table (`weights.q4=0`): the same tokens and the same logits, bit
    /// for bit. Needs a device and a Gemma-4 checkpoint: `HERBERT_VK_TEST_MODEL=dir [HERBERT_VK_TEST_DEVICE=d] cargo test
    /// --release embed_split -- --nocapture`; skipped otherwise.
    #[test]
    fn embed_split_same_outputs() {
        let Ok(model) = std::env::var("HERBERT_VK_TEST_MODEL") else {
            eprintln!("HERBERT_VK_TEST_MODEL unset: skipped");
            return;
        };
        let model = Path::new(&model);
        // The choices measured at load that change the bits are fixed, so that the two loads run the same kernels: the decode
        // attention's too (`auto.decode`): on a 4080, 16 slices beat 32 (the default) by 1.5 to 4 %, and when the gap falls
        // under the autotune's 1 % the 32 kept on some loads gives other logits.
        // `auto.sdpa=0` too: the prefill attention's tiles are measured at load, and on the Arc 140V two of them tie (27.0 ms),
        // so two loads could run different kernels.
        let fixed = ["gemm.auto=0", "prefill.auto=0", "prefill.budget=0", "prefill.block=128", "auto.decode=0", "auto.sdpa=0"];
        for extra in [&[][..], &["weights.q4=0"][..]] {
            let base: Vec<&str> = fixed.iter().chain(extra).copied().collect();
            let mut cut = base.clone();
            cut.push("weights.range=256");
            let (t1, l1) = run(model, &base);
            let (t2, l2) = run(model, &cut);
            eprintln!("{extra:?}: {} tokens {:?}", t1.len(), t1);
            assert_eq!(t1, t2, "tokens {extra:?}");
            assert_eq!(l1.len(), l2.len());
            for (i, (a, b)) in l1.iter().zip(&l2).enumerate() {
                assert!(a == b, "logits of step {i} differ {extra:?}");
            }
        }
    }

    /// A state kept aside (`--side-slot`) and brought back: a conversation longer than the head (its rest left in the caches)
    /// put aside while another one runs within the head, then continued, gives the logits of the same conversation run alone,
    /// bit for bit, and the other one continued after a second swap too; a write past the head drops the longer state. Needs a
    /// device and a Gemma-4 checkpoint: `HERBERT_VK_TEST_MODEL=dir cargo test --release side_state -- --nocapture`.
    #[test]
    fn side_state_same_outputs() {
        let Ok(model) = std::env::var("HERBERT_VK_TEST_MODEL") else {
            eprintln!("HERBERT_VK_TEST_MODEL unset: skipped");
            return;
        };
        let o = Options {
            device: std::env::var("HERBERT_VK_TEST_DEVICE").ok(),
            subgroup: None,
            capacity: 1024,
            dump_spv: None,
            tune: ["gemm.auto=0", "prefill.auto=0", "prefill.budget=0", "prefill.block=128"].iter().map(|s| s.to_string()).collect(),
            profile: false,
            logits: true,
            q4_cache: Some(std::path::PathBuf::new()),
            gemm_cache: None,
        };
        let mut e = GemmaEngine::load(Path::new(&model), &o).expect("load");
        let a: Vec<u32> = vec![2, 105, 2_364, 107, 818, 5_279, 529, 70_001, 131_071, 131_072, 199_999, 236_764, 262_143, 106, 107, 105, 4_368, 107];
        let (a2, b, b2): (Vec<u32>, Vec<u32>, Vec<u32>) = (vec![818, 5_279, 529, 106], vec![2, 105, 4_368, 107, 818, 236_764], vec![529, 107, 105]);
        let run = |e: &mut GemmaEngine, first: &[u32], then: &[u32]| -> Vec<Vec<u16>> {
            e.prefill(first).expect("prefill");
            e.prefill(then).expect("prefill");
            vec![e.logits().to_vec()]
        };
        // Alone.
        e.reset().unwrap();
        let ref_a = run(&mut e, &a, &a2);
        e.reset().unwrap();
        let ref_b = run(&mut e, &b, &b2);
        // A (18 positions, past a head of 16) aside while B runs, then A continued, then B continued.
        assert!(e.side_enable(16).expect("side") > 0);
        e.reset().unwrap();
        e.prefill(&a).expect("prefill");
        e.side_save().expect("save");
        e.reset().unwrap();
        e.prefill(&b).expect("prefill");
        e.side_swap().expect("swap");
        assert_eq!(e.pos(), a.len());
        e.prefill(&a2).expect("prefill");
        assert!(e.logits() == ref_a[0].as_slice(), "A continued after the swap");
        e.truncate(a.len()).unwrap();
        e.side_swap().expect("swap back");
        assert_eq!(e.pos(), b.len());
        e.prefill(&b2).expect("prefill");
        assert!(e.logits() == ref_b[0].as_slice(), "B continued after the second swap");
        assert!(e.side_valid(), "A aside, its rest untouched by B within the head");
        // B written past the head: A (longer than the head) dropped.
        e.prefill(&a).expect("prefill");
        assert!(!e.side_valid(), "a write past the head drops the longer state");
    }

    /// A prompt resumed from a reused prefix cut to [`GemmaEngine::block_align`] (what `herbert-vk-llama-serve` keeps of its
    /// cache) gives the logits of the same prompt computed from 0, bit for bit, the blocks then starting elsewhere than from 0;
    /// a cut off the tiles is only reported (the tensor-core attention's bits depend on where its query tiles begin). Needs a
    /// device and a Gemma-4 checkpoint: `HERBERT_VK_TEST_MODEL=dir cargo test --release aligned_resume -- --nocapture`.
    #[test]
    fn aligned_resume_same_outputs() {
        let Ok(model) = std::env::var("HERBERT_VK_TEST_MODEL") else {
            eprintln!("HERBERT_VK_TEST_MODEL unset: skipped");
            return;
        };
        let o = Options {
            device: std::env::var("HERBERT_VK_TEST_DEVICE").ok(),
            subgroup: None,
            capacity: 1024,
            dump_spv: None,
            tune: ["gemm.auto=0", "prefill.auto=0", "prefill.budget=0", "prefill.block=128"].iter().map(|s| s.to_string()).collect(),
            profile: false,
            logits: true,
            q4_cache: Some(std::path::PathBuf::new()),
            gemm_cache: None,
        };
        let mut e = GemmaEngine::load(Path::new(&model), &o).expect("load");
        let a = e.block_align();
        eprintln!("block_align {a}");
        let ids: Vec<u32> = (0..300u32).map(|i| 1_000 + i * 7_919 % 200_000).collect();
        e.reset().unwrap();
        e.prefill(&ids).expect("prefill");
        let reference = e.logits().to_vec();
        for (fed, cut) in [(200, 200 - 200 % a), (40, 40 - 40 % a), (299, 299 - 299 % a), (200, 196), (40, 37)] {
            e.reset().unwrap();
            e.prefill(&ids[..fed]).expect("prefill");
            e.truncate(cut).unwrap();
            e.prefill(&ids[cut..]).expect("prefill");
            let same = e.logits() == reference.as_slice();
            eprintln!("{fed} fed, cut to {cut}: {}", if same { "same logits" } else { "other logits" });
            if cut % a == 0 {
                assert!(same, "resumed at {cut} (fed {fed}): other logits than from 0");
            }
        }
    }

    /// The Q4 copies read back from the cache (`--q4-cache`) against built at load: the load that finds no file builds them and
    /// writes it, the next one reads it; the same tokens and the same logits, bit for bit, all three. Needs a device and a
    /// Gemma-4 checkpoint: `HERBERT_VK_TEST_MODEL=dir [HERBERT_VK_TEST_DEVICE=d] cargo test --release q4_cache -- --nocapture`.
    #[test]
    fn q4_cache_same_outputs() {
        let Ok(model) = std::env::var("HERBERT_VK_TEST_MODEL") else {
            eprintln!("HERBERT_VK_TEST_MODEL unset: skipped");
            return;
        };
        let model = Path::new(&model);
        // `auto.sdpa=0` too: the prefill attention's tiles are measured at load, and on the Arc 140V two of them tie (27.0 ms),
        // so two loads could run different kernels.
        let fixed = ["gemm.auto=0", "prefill.auto=0", "prefill.budget=0", "prefill.block=128", "auto.decode=0", "auto.sdpa=0"];
        let dir = std::env::temp_dir().join(format!("herbert-vk-q4cache-gpu-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cache = dir.join("q4.cache");
        let (t0, l0) = run(model, &fixed);
        let (t1, l1) = run_cached(model, &fixed, Some(&cache));
        assert!(cache.exists(), "the first load with the option writes the cache");
        let (t2, l2) = run_cached(model, &fixed, Some(&cache));
        eprintln!("{} tokens {:?}", t0.len(), t0);
        assert_eq!(t0, t1, "tokens, cache written");
        assert_eq!(t0, t2, "tokens, cache read");
        for (i, ((a, b), c)) in l0.iter().zip(&l1).zip(&l2).enumerate() {
            assert!(a == b && a == c, "logits of step {i} differ");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The prefill GEMMs read back from the `gemm.auto` cache (`--gemm-cache`) against measured: the load that finds no file
    /// measures and writes it, the next one reads the same picks; the same tokens and logits, bit for bit. Needs a device and
    /// a Gemma-4 checkpoint: `HERBERT_VK_TEST_MODEL=dir [HERBERT_VK_TEST_DEVICE=d] cargo test --release gemm_cache -- --nocapture`.
    #[test]
    fn gemm_cache_same_outputs() {
        let Ok(model) = std::env::var("HERBERT_VK_TEST_MODEL") else {
            eprintln!("HERBERT_VK_TEST_MODEL unset: skipped");
            return;
        };
        let model = Path::new(&model);
        // The decode attention fixed (`auto.decode=0`): its pick, timed at each load, enters the key of the GEMMs' file.
        let tune = ["prefill.auto=0", "prefill.budget=0", "auto.decode=0", "auto.sdpa=0"];
        let dir = std::env::temp_dir().join(format!("herbert-vk-gemmcache-gpu-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("gemm.json");
        let (a, pa) = run_caches(model, &tune, None, Some(&file));
        if pa.is_empty() && !file.exists() {
            // `gemm.auto` had no choice to make on this device (RX 9060 XT, Gemma 4 E2B: no class of rows to measure), so
            // nothing to cache: the file is written only for picks.
            eprintln!("gemm.auto measured nothing on this device: no file to write, nothing to compare");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        assert!(file.exists(), "the first load with the option writes the file");
        let (b, pb) = run_caches(model, &tune, None, Some(&file));
        eprintln!("picks {pa:?}");
        assert!(!pa.is_empty(), "gemm.auto measured nothing on this device: the test proves nothing");
        assert_eq!(pa, pb, "the picks read back");
        assert_eq!(a.0, b.0, "tokens");
        for (i, (x, y)) in a.1.iter().zip(&b.1).enumerate() {
            assert!(x == y, "logits of step {i} differ");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
