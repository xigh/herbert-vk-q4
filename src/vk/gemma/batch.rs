//! Gemma-4 over a block of rows at once: the prompt's tokens, the soft tokens
//! of an image (bidirectional on the sliding layers when the text model's
//! `use_bidirectional_attention` is `"vision"`, 12B's; causal otherwise, E2B
//! and E4B) or of a recording (causal). Every projection is a GEMM of the block against the weights read
//! once, where the one-token step reads them again for each row; the kernels
//! between are those of [`crate::vk::gemma_kernels`] over rows.
//!
//! `--tune prefill.block=1` keeps the one-token path (the reference of the
//! comparisons).

use super::*;
use crate::spv::COOP_HALF;
use crate::vk::gemma_kernels::HeadOut;
use crate::vk::gemma_rows_kernels as rk;
use crate::vk::prefill as pf;
use crate::vk::types::Out;

/// The most rows of a text block (`prefill.block` is clamped to it).
pub(super) const BLOCK_ROWS: usize = 4096;

/// Rows of the buffers of a block under `prefill.block = block`: a multiple of every GEMM row tile, and at least [`IMAGE_ROWS`].
pub(super) fn block_rows(block: u32) -> usize {
    (block as usize).clamp(2, BLOCK_ROWS).max(super::IMAGE_ROWS).next_multiple_of(64)
}

pub(super) struct Batch {
    state_host: Buffer,
    state: Buffer,
    tokens_host: Buffer,
    tokens: Buffer,
    ple_host: Buffer,
    ple_raw: Buffer,
    x: Buffer,
    xn: Buffer,
    qkv: Buffer,
    q: Buffer,
    attn: Buffer,
    o_out: Buffer,
    gu: Buffer,
    hb: Buffer,
    pg: Buffer,
    ph: Buffer,
    ple_proj: Buffer,
    ple_in: Buffer,
    scores: Buffer,
    /// `sdpa.g`: the two-pass attention's P (`[head][row][key]` f16), row factors (`[head][row][step of 16]` f32) and sums
    /// (`[head][row]` f32), for `held` rows (16 bytes each without the key).
    att_p: Buffer,
    att_c: Buffer,
    att_l: Buffer,
    held: u32,
    /// The f32 O the cm2 attention reports its f16 O into (`sdpa.cm2x` bit 512).
    o32: Buffer,
    /// The expert block's (26B-A4B): `h1`, the router's input and scores, the routes (`[rows][2 · top_k]` words), the experts'
    /// lists (`moe_kernels::gather`), their gate·up (`[rows][top_k][2 · inter]`) and outputs (`[rows][top_k][hidden]`).
    moe: Option<MoeBatch>,
}

#[derive(Clone)]
pub(super) struct MoeBatch {
    /// Pairs a list holds at most: an expert is chosen once a row, so the block's rows.
    stride: u32,
    h1: Buffer,
    xr: Buffer,
    scores: Buffer,
    route: Buffer,
    lists: Buffer,
    egu: Buffer,
    ey: Buffer,
    /// The grouped GEMM's: the segments (`[experts]` offsets, `[experts]` counts), each pair's packed row, the packed inputs
    /// (`[rows · top_k][hidden]`), the GeLU's (`[rows · top_k][inter]`), and their quantised bytes and scales.
    segs: Buffer,
    pos: Buffer,
    xp: Buffer,
    hp: Buffer,
    xq: Buffer,
    xs: Buffer,
}

/// The perplexity's buffers: the targets of the rows, the logits of the whole block (`[held rows][vocab]`), and per row
/// `(−log p(target), target is the argmax)`.
pub(super) struct Score {
    target_host: Buffer,
    target: Buffer,
    logits: Buffer,
    out: Buffer,
    out_host: Buffer,
}

/// The Q4_0 GEMM of `m` rows `[k] → [n]` under the tuning (`gemm.q4`, the `gemm.s8k`/`gemm.s8ksmall` tiles, `gemm.q4ax`,
/// `gemm.q4rs`, `gemm.q4abl`): the activations' quantiser, then `gemm_q4_khr`. `None` when the device or the tile does not
/// allow it. Shared by the text decoder and the towers.
pub(crate) struct Q4Gemm {
    kd: u32,
    nn: u32,
    out: Out,
    /// int8 weights per block of 32 instead of Q4_0 (`gemm_q4_khr`'s `w8`).
    w8: bool,
    sg: u32,
    kcfg: u32,
    tile: (u32, u32, u32, u32, u32, u32),
    bm: u32,
    bn: u32,
    mf: bool,
    mem: pf::GemmMem,
    abl: u32,
    rt: u32,
    kt: u32,
    /// Activations per row (0) or per block of `32·ax` (1, 2: `gemm.q4ax`).
    ax: u32,
    rs: u32,
    /// The expert block's grouped GEMM over that many segments (`gemm_q4_khr_seg`); 0: the plain GEMM.
    seg: u32,
}

impl Q4Gemm {
    pub(crate) fn new(t: &crate::vk::tuning::Tuning, gpu: &Gpu, sg: u32, kd: u32, nn: u32, m: u32) -> Option<Q4Gemm> {
        Q4Gemm::new_any(t, gpu, sg, kd, nn, m, false)
    }

    /// [`Q4Gemm::new`], against int8 weights per block of 32 when `w8` (`gemm.q4` does not gate those).
    pub(crate) fn new_any(t: &crate::vk::tuning::Tuning, gpu: &Gpu, sg: u32, kd: u32, nn: u32, m: u32, w8: bool) -> Option<Q4Gemm> {
        if !(t.gemm_s8 != 0 && gpu.int8_mm() && (w8 || t.gemm_q4 != 0) && (m >= 1024 || t.gemm_s8_small != 0)) {
            return None;
        }
        let (rt, kt) = gpu.int8_tile?;
        // `gemm.q4sg`: the GEMM's own subgroup size (the quantiser takes it too); a device that cannot require it keeps its own.
        let sg = if t.gemm_q4_sg != 0 && gpu.require_subgroup && (gpu.min_subgroup..=gpu.max_subgroup).contains(&t.gemm_q4_sg) { t.gemm_q4_sg } else { sg };
        let kcfg = if m >= 1024 { t.gemm_s8_k } else { t.gemm_s8_ksmall };
        let d = |p: u32| (kcfg / 10u32.pow(p)) % 10;
        let (sgm, sgn, tm, tn, ks) = (d(4), d(3), d(2), d(1), d(0));
        let stages = if d(5) == 1 { 1 } else { 2 };
        let (bm, bn) = (sgm * tm * rt, sgn * tn * 16);
        let wgs = sgm * sgn * sg;
        let fits = kcfg != 0 && (sg == 16 || sg == 32) && 2 * rt <= sg && wgs >= 64 && ks.is_multiple_of(2) && nn.is_multiple_of(bn) && kd.is_multiple_of(32 * ks) && (bm * 2 * ks).is_multiple_of(wgs) && bn * ks / 2 <= wgs && sgm * sgn * 80 + 64 <= (1 + (d(5) != 1) as u32) * (bm + bn) * (2 * ks + 1);
        let ax = if kd.is_multiple_of(256) { t.gemm_q4_ax.min(2) } else { 0 };
        fits.then_some(Q4Gemm { kd, nn, out: Out::Bf16, w8, sg, kcfg, tile: (sgm, sgn, tm, tn, ks, stages), bm, bn, mf: t.gemm_mfirst != 0, mem: pf::GemmMem { order: if w8 { 0 } else if t.gemm_order >= 1000 { (t.gemm_order - 1000) | pf::GemmMem::SERPENTINE } else { t.gemm_order }, ..Default::default() }, abl: t.gemm_q4_abl, rt, kt, ax, rs: t.gemm_q4_rs, seg: 0 })
    }

    /// The same GEMM writing `out` (the f16 store by default; Qwen adds `o`, `out` and `down` into the residual).
    pub(crate) fn with_out(self, out: Out) -> Q4Gemm {
        Q4Gemm { out, ..self }
    }

    /// The same GEMM over `split` slices of K (`GemmMem::split`): f32 partials `[split][m][n]` into binding 3, summed by
    /// `gemm_splitk_reduce`; groups `split ·` [`Q4Gemm::groups`].
    pub(crate) fn with_split(mut self, split: u32) -> Q4Gemm {
        self.mem.split = split;
        self
    }

    /// The same GEMM over `seg` segments (the expert block's grouped GEMM; binding 6 the segments).
    pub(crate) fn with_seg(self, seg: u32) -> Q4Gemm {
        Q4Gemm { seg, ..self }
    }

    /// Groups of the segmented GEMM for a block of `m` rows (a segment holds at most `m`).
    pub(crate) fn seg_groups(&self, m: u32) -> u32 {
        pf::gemm_seg_groups(self.seg, m, self.nn, self.bm, self.bn)
    }

    /// The rows of a block it holds and the columns of a group: `(bm, bn)`.
    pub(crate) fn tile(&self) -> (u32, u32) {
        (self.bm, self.bn)
    }

    /// The same GEMM on tile `key` (`gemm.s8k`'s digits), its groups in the order `order` (`gemm.order`'s values) and the operands
    /// `bits` (1 the weights, 2 their scales, 4 the activations) read by tiles. `None` where the tile does not take the shape.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tuile(t: &crate::vk::tuning::Tuning, gpu: &Gpu, sg: u32, kd: u32, nn: u32, out: Out, key: u32, order: u32, bits: u32) -> Option<Q4Gemm> {
        let mut t = t.clone();
        t.gemm_s8_k = key;
        t.gemm_order = order;
        let mut p = Q4Gemm::new_any(&t, gpu, sg, kd, nn, 1024, false)?;
        if p.ax != 1 {
            return None;
        }
        (p.mem.w, p.mem.s, p.mem.x) = (bits & 1 != 0, bits & 2 != 0, bits & 4 != 0);
        Some(p.with_out(out))
    }

    pub(crate) fn mem(&self) -> pf::GemmMem {
        self.mem
    }

    /// Columns of a tile and blocks of 32 a stage: what the packed weights are laid out for.
    pub(crate) fn pack_shape(&self) -> (u32, u32) {
        (self.bn, self.tile.4)
    }

    pub(crate) fn quant_key(&self) -> String {
        let pk = if self.ax == 1 && self.mem.x { format!("_pk{}x{}", self.bm, 32 * self.tile.4) } else { String::new() };
        format!("{}_{}{pk}", match self.ax { 0 => "qu8", 1 => "qb8", _ => "qb64" }, self.kd)
    }

    pub(crate) fn quant(&self) -> Emitted {
        // The quantiser's layout does not depend on the subgroup: at least 32 lanes (a block of 32 a subgroup), whatever the GEMM's.
        let sg = self.sg.max(32);
        if self.ax == 2 {
            pf::quant_blocks64_u8(self.kd, sg)
        } else if self.ax == 1 {
            pf::quant_blocks_u8_packed(self.kd, sg, if self.mem.x { self.bm } else { 0 }, if self.mem.x { 32 * self.tile.4 } else { 0 })
        } else {
            pf::quant_rows_u8(self.kd, sg)
        }
    }

    pub(crate) fn gemm_key(&self) -> String {
        format!("gq4k_{}x{}_{}_{}_{}_{}{}{}", self.kd, self.nn, self.kcfg, self.abl, self.ax, self.rs, match self.out {
            Out::Bf16 => "",
            Out::F32 => "_f32",
            Out::Residual => "_res",
        }, if self.w8 { "_w8" } else { "" }) + &self.mem.tag() + &if self.seg > 0 { format!("_seg{}", self.seg) } else { String::new() }
    }

    pub(crate) fn gemm(&self) -> Emitted {
        let (sgm, sgn, tm, tn, ks, stages) = self.tile;
        pf::gemm_q4_khr_mem(self.kd, self.nn, self.out, self.sg, sgm, sgn, tm, tn, ks, stages, self.mf, self.abl, (self.rt, self.kt), self.ax, self.rs, self.w8, self.seg, if self.seg > 0 { pf::GemmMem::default() } else { self.mem })
    }
    pub(crate) fn gemm_compact(&self) -> Emitted {
        self.gemm_compact_tiled(false)
    }

    pub(crate) fn gemm_compact_tiled(&self, packed: bool) -> Emitted {
        let (sgm, sgn, tm, tn, ks, stages) = self.tile;
        assert!(self.seg > 0);
        assert!(!packed || self.pack_shape() == (64, 2));
        let mem = pf::GemmMem { w: packed, s: packed, ..Default::default() };
        pf::gemm_q4_khr_mapped(self.kd, self.nn, self.out, self.sg, sgm, sgn, tm, tn, ks, stages, self.mf, self.abl,
            (self.rt, self.kt), self.ax, self.rs, self.w8, self.seg, mem, true)
    }


    pub(crate) fn groups(&self, m: u32) -> u32 {
        pf::gemm_u8_groups(m, self.nn, self.bm, self.bn)
    }
}

/// The tile of [`pf::gemm_coop_q4`] from its key (digits sgm, sgn, tm, tn, stage) on the device's half matrices.
pub(crate) fn coop_q4_tile_key(gpu: &Gpu, key: u32) -> pf::CoopTile {
    let (mt, nt, kt) = if tc_wave(gpu) == 32 { (16, 16, 16) } else { (8, 16, 16) };
    let d = |p: u32| (key / 10u32.pow(p)) % 10;
    pf::CoopTile { mt, nt, kt, sgm: d(4), sgn: d(3), tm: d(2), tn: d(1), stage: d(0), workgroup: false, tensor: false, direct: false }
}

/// `gemm.coopq4t`'s tile for `K × N`, else 22222's, when one takes the shape.
pub(crate) fn coop_q4_tile(t: &Tuning, gpu: &Gpu, kd: u32, nn: u32, m: u32) -> Option<pf::CoopTile> {
    [t.coopq4_tile_for(m), t.gemm_coopq4_tile, 22222].into_iter().map(|k| coop_q4_tile_key(gpu, k)).find(|ct| nn.is_multiple_of(ct.block_n()) && kd.is_multiple_of(ct.stage * ct.kt))
}

/// The scratch of the Q4 GEMM's activations for `rows` rows of at most `max_k`: the bytes, and the scales (two f32 a row, or one
/// per row and block of 32, the rows rounded up to 16: `prefill::ax_scales_len`).
pub(super) fn q4_scratch(arena: &mut Arena, gpu: &Gpu, rows: usize, max_k: usize) -> Result<(Buffer, Buffer)> {
    let (n, k) = (rows as u64, max_k as u64);
    Ok((arena.alloc(gpu, n * k, Place::Device)?, arena.alloc(gpu, (n * 8).max(n.next_multiple_of(16) * (k / 32) * 4), Place::Device)?))
}

/// The query heads per workgroup of the tensor-core attention to try, widest first: `sdpa.hg` (capped at the group), then
/// halved down to 1. The 12B's full layers (16 query heads on one KV head of 512) fit the RX 9060 XT's 32 KiB with 8.
fn head_groups(hg: u32, group: u32) -> impl Iterator<Item = u32> {
    let first = hg.min(group).max(1);
    std::iter::successors(Some(first), |&g| (g > 1).then_some(g / 2)).filter(move |&g| group.is_multiple_of(g))
}

/// [`GemmaEngine::score_rows_limit`] from the model, the tuning, the device and the positions reserved.
/// The subgroup the tensor-core prefill attention runs at: 32 on `16 × 16 × 16` half matrices (tiles of 16 rows), else 16 on
/// `8 × 16 × 16` ones (tiles of 8 rows: Intel's Xe2 under ANV offers no others).
pub(crate) fn tc_wave(gpu: &Gpu) -> u32 {
    if gpu.coopmat_half_tiles.contains(&(16, 16, 16)) {
        32
    } else {
        16
    }
}

/// Whether the tensor-core attention serves heads of `hd` as `block_layer` chooses: the configured tiles, else K and V in one tile
/// when no producer subgroup is asked for. When it does not, the scalar kernel needs the scores buffer.
pub(super) fn tc_attention_fits(c: &GemmaConfig, t: &Tuning, gpu: &Gpu, hd: usize) -> bool {
    let lim = gpu.props.limits.max_compute_shared_memory_size;
    // The K/V heads of the layers of that width: the full layers' own count on the 12B and larger (`num_global_key_value_heads`).
    let kvh = if hd == c.global_head_dim && hd != c.head_dim { c.num_global_kv_heads } else { c.num_kv_heads };
    let (heads, kvh) = (c.num_heads as u32, kvh as u32);
    let spec = if t.sdpa_spec_hd == 0 || t.sdpa_spec_hd == hd as u32 { t.sdpa_spec } else { 0 };
    let with = |alias: bool| {
        head_groups(t.sdpa_hg, heads / kvh).any(|hg| [t.sdpa_bk, 16].into_iter().any(|bk| crate::vk::gemma_fatc::shared_bytes(heads, kvh, hd as u32, bk, t.sdpa_qt, t.sdpa_direct != 0, hg, alias, t.sdpa_ds.max(1), tc_wave(gpu) / 2) <= lim))
    };
    t.gemma_sdpa != 0 && (with(t.sdpa_alias != 0 && spec == 0) || (spec == 0 && with(true)))
}

/// Device bytes a row of the block's buffers takes ([`GemmaEngine::ensure_batch`]'s allocations, the SIMT attention's scores when
/// the tensor-core attention does not serve the heads, the int8 scratch when the prefill quantizes its activations).
pub(super) fn block_bytes_per_row(c: &GemmaConfig, t: &Tuning, gpu: &Gpu, cap: usize) -> u64 {
    let (h, ple, nl) = (c.hidden_size, c.ple_dim, c.num_layers);
    let max_hd = c.head_dim.max(c.global_head_dim);
    let max_inter = (0..nl).map(|l| c.inter_of(l)).max().unwrap_or(0);
    let q_w = c.num_heads * max_hd;
    let mut b = 2 * (3 * nl * ple + 3 * h + c.max_qkv_width() + 2 * q_w + 3 * max_inter + 2 * ple) + 4;
    if gpu.coopmat2 && t.sdpa_cm2 != 0 && t.sdpa_cm2_x & 512 != 0 {
        b += q_w * 4;
    }
    if !(tc_attention_fits(c, t, gpu, c.head_dim) && tc_attention_fits(c, t, gpu, c.global_head_dim)) {
        b += c.num_heads * cap * 4;
    }
    if let Some(mc) = c.moe {
        let (e, kk, mi) = (mc.num_experts, mc.top_k, mc.inter);
        b += 2 * (2 * h + e) + 8 * kk + 4 * e + 2 * kk * 2 * mi + 2 * kk * h + 4 * kk + 2 * kk * h + 2 * kk * mi + kk * h + (kk * 8).max(kk.next_multiple_of(16) * (h / 32) * 4);
    }
    if t.gemm_s8 != 0 && gpu.int8_mm() {
        let max_k = h.max(max_inter).max(q_w);
        b += max_k + (8usize).max(max_k / 32 * 4);
    }
    b as u64
}

/// The tensor-core prefill attention's tile for heads of `hd` with `kvh` K/V heads: `(bk, hg, alias)`, the keys a step, the query
/// heads a workgroup and whether K and V share one tile; the widest head group (`sdpa.hg`, then halved) whose K/V tile and
/// per-head scratch fit the workgroup memory (16 keys a step when `sdpa.bk` do not: the 512-wide heads). When K and V do not fit
/// side by side (512-wide heads in 32 KiB, the RX 9060 XT on AMD's driver), they share one tile before the attention falls back
/// to the scalar kernel: same arithmetic (identical ids on the 4080), 3 to 13 times the prefill of the scalar kernel from 4 096
/// to 40 000 tokens there. `None`: the scalar kernel.
pub(super) fn tc_tile(c: &GemmaConfig, t: &Tuning, gpu: &Gpu, hd: usize, kvh: u32) -> Option<(u32, u32, bool)> {
    let lim = gpu.props.limits.max_compute_shared_memory_size;
    let heads = c.num_heads as u32;
    let direct = t.sdpa_direct != 0;
    let spec = if t.sdpa_spec_hd == 0 || t.sdpa_spec_hd == hd as u32 { t.sdpa_spec } else { 0 };
    let alias = t.sdpa_alias != 0 && spec == 0;
    let dsplit = t.sdpa_ds.max(1);
    let fits_hg = |alias| {
        head_groups(t.sdpa_hg, heads / kvh)
            .find_map(|hg| [t.sdpa_bk, 16].into_iter().find(|&bk| crate::vk::gemma_fatc::shared_bytes(heads, kvh, hd as u32, bk, t.sdpa_qt, direct, hg, alias, dsplit, tc_wave(gpu) / 2) <= lim).map(|bk| (bk, hg)))
    };
    let hg = fits_hg(alias).or_else(|| fits_hg(true)).map_or(t.sdpa_hg, |(_, hg)| hg);
    let fits = |alias| fits_hg(alias).filter(|&(_, g)| g == hg).map(|(bk, _)| bk);
    let (bk, alias) = match fits(alias) {
        None if !alias && spec == 0 => (fits(true), true),
        bk => (bk, alias),
    };
    bk.map(|bk| (bk, hg, alias))
}

pub(super) fn score_rows_limit_of(c: &GemmaConfig, t: &Tuning, gpu: &Gpu, cap: usize) -> usize {
    if tc_attention_fits(c, t, gpu, c.head_dim) && tc_attention_fits(c, t, gpu, c.global_head_dim) {
        return usize::MAX;
    }
    let per_row = (c.num_heads * cap * 4) as u64;
    let max_range = gpu.props.limits.max_storage_buffer_range as u64;
    ((max_range / per_row.max(1)) as usize) / 64 * 64
}

/// Why a kernel may read the 16-bit copies of the text decoder's projections under `t` (`None`: none does, they need not be
/// uploaded). Asked at load before any weight is: the decode reads a matrix's Q4_0 copy (`weights.q4`), else its int8 one
/// (`weights.q8`), else the 16-bit one; a prefill block runs [`gemm_kind_of`] on every projection shape, the fused gate·up+GELU
/// and PLE gate only where that is the 16-bit GEMM. The blocks a prompt may run: under 1 024 rows always (a prompt's last
/// block, the pace, an image), from 1 024 when the largest block (`prefill.block`, raised up to 4 096 by `prefill.auto`, cut by
/// the attention's scores as `ensure_batch` does) holds that many; the GEMM's choice changes only at 1 024 rows. `gemm.auto`
/// times the 16-bit GEMM only when its weights are kept: without them it picks among kernels this asked about.
pub(super) fn f16_projections_read(c: &GemmaConfig, t: &Tuning, gpu: &Gpu, sg: u32, cap: usize) -> Option<String> {
    if t.weights_q4 == 0 && t.weights_q8 == 0 {
        return Some("the decode reads them (weights.q4=0, weights.q8=0)".into());
    }
    if t.prefill_block <= 1 {
        return None;
    }
    let mut block = t.prefill_block;
    if t.prefill_auto != 0 && !t.prefill_block_set {
        block = block.max(4096);
    }
    let limit = score_rows_limit_of(c, t, gpu, cap);
    if block as usize > limit {
        block = limit.max(64) as u32;
    }
    let mut rows = vec![64u32];
    if block_rows(block) >= 1024 {
        rows.push(1024);
    }
    let (h, ple, nl) = (c.hidden_size, c.ple_dim, c.num_layers);
    let mut shapes = if ple > 0 { vec![(h, nl * ple)] } else { Vec::new() };
    for l in 0..nl {
        let qw = c.num_heads * c.head_dim_of(l);
        let inter = c.inter_of(l);
        shapes.extend([(h, c.qkv_width_of(l)), (qw, h), (h, 2 * inter), (inter, h)]);
        if ple > 0 {
            shapes.extend([(h, ple), (ple, h)]);
        }
    }
    let s8x = t.gemm_s8 != 0 && gpu.int8_mm();
    for &m in &rows {
        for &(k, n) in &shapes {
            if gemm_kind_of(t, gpu, sg, t.weights_q4 != 0, t.weights_q8 != 0, s8x, k as u32, n as u32, m) == GEMM_WIDE {
                return Some(format!("the prefill's {k}x{n} GEMM on blocks of {} 1 024 rows reads them", if m >= 1024 { "at least" } else { "under" }));
            }
        }
    }
    None
}

/// [`Net::gemm_kind`] from what it reads of the engine: `q4` / `q8`, whether `W` has a Q4_0 / int8 copy; `s8x`, whether the
/// block's quantised activations are allocated (`gemm.s8` on a device with int8 matrices). The load asks it, before any weight
/// is uploaded, whether a prefill GEMM may read the 16-bit projections ([`f16_projections_read`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_kind_of(t: &Tuning, gpu: &Gpu, sg: u32, q4: bool, q8: bool, s8x: bool, kd: u32, nn: u32, m: u32) -> u8 {
    if t.weights_q4 != 0 && q4 && s8x && Q4Gemm::new(t, gpu, sg, kd, nn, m).is_some() {
        return GEMM_Q4;
    }
    if t.gemm_s8 != 0 && gpu.int8_mm() && (gpu.coopmat2 || (gpu.coopmat && t.gemm_s8_k != 0)) && t.weights_q8 == 2 && (m >= 1024 || t.gemm_s8_small != 0) && q8 && s8x {
        let kcfg = if m >= 1024 { t.gemm_s8_k } else { t.gemm_s8_ksmall };
        if kcfg != 0 {
            let d = |p: u32| (kcfg / 10u32.pow(p)) % 10;
            let (sgm, sgn, tm, tn, ks) = (d(4), d(3), d(2), d(1), d(0));
            let tile = gpu.int8_tile.expect("int8_mm");
            let (bm, bn) = (sgm * tm * tile.0, sgn * tn * 16);
            if nn.is_multiple_of(bn) && kd.is_multiple_of(32 * ks) && 2 * tile.0 <= sg && (bm * 2 * ks).is_multiple_of(sgm * sgn * sg) {
                return GEMM_U8K;
            }
        }
        // Without workgroup-scope matrices, a tile the KHR GEMM cannot take falls back to the 16-bit GEMM.
        if gpu.coopmat2 {
            return GEMM_U8;
        }
    }
    GEMM_WIDE
}

impl Net {
    /// The kernel `gemm` runs for `W` (`w`, its 16-bit buffer) on a block of `m` rows under `t`: [`GEMM_Q4`] (the Q4_0 copy),
    /// [`GEMM_U8K`] (the int8 copy, a `gemm.s8k` tile), [`GEMM_U8`] (the int8 copy, the workgroup-scope kernel) or [`GEMM_WIDE`]
    /// (the 16-bit weights). The int8 kernels need the device's int8 matrices and a tile that takes the shape.
    pub(super) fn gemm_kind(&self, t: &Tuning, gpu: &Gpu, w: vk::Buffer, kd: u32, nn: u32, m: u32) -> u8 {
        gemm_kind_of(t, gpu, self.pf_sg, self.q4.contains_key(&w), self.q8.contains_key(&w), self.s8_x.is_some(), kd, nn, m)
    }

    /// Whether `gemm` runs the 16-bit weights for `W` on `m` rows, the measured pick taken: the fused kernels (gate·up and
    /// GELU, the PLE gate) read the 16-bit weights and run only then.
    fn wide_for(&self, gpu: &Gpu, w: vk::Buffer, kd: u32, nn: u32, m: u32) -> bool {
        let mut t = self.tuning.clone();
        if let Some(pick) = t.pick_for(kd, nn, m) {
            t.take_pick(m >= 1024, pick);
        }
        self.gemm_kind(&t, gpu, w, kd, nn, m) == GEMM_WIDE
    }

    /// `Y[m][n] = X[m][k]·Wᵀ`, bf16 out, over the block's buffers; the kernel measured at load for the shape when there is one
    /// (`gemm.auto`).
    #[allow(clippy::too_many_arguments)]
    fn gemm(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, st: Buffer, w: Buffer, x: Buffer, y: Buffer, kdim: usize, n: usize, m: u32) -> Result<()> {
        // `prefill.last=2`: a block of one row (the prompt's last row through the KV-shared layers) by the decode's matvec, which
        // reads W once with every lane busy, where a GEMM tile pads the row to its tile rows (other sums for that row).
        if m == 1 && self.tuning.prefill_last >= 2 {
            let sfx = std::mem::replace(&mut self.key_sfx, "");
            let r = self.mv(gpu, cb, w, whole(x), whole(y), kdim, n);
            self.key_sfx = sfx;
            return r;
        }
        let mut t = self.tuning.clone();
        let sg = self.pf_sg;
        let (kd, nn) = (kdim as u32, n as u32);
        if let Some(pick) = t.pick_for(kd, nn, m) {
            t.take_pick(m >= 1024, pick);
        }
        let held = block_rows(t.prefill_block) as u32;
        let kind = self.gemm_kind(&t, gpu, w.buf, kd, nn, m);
        // `gemm.coopq4=1`: the 16-bit cooperative-matrix GEMM against the Q4_0 copy, dequantised into workgroup memory (no int8
        // quantiser; Qwen4 on the G31: the int8 kernel's support instructions and spills, 2026-12-07).
        if kind == GEMM_Q4 && t.gemm_coopq4 != 0 && t.gemm_coopq4_r != 0 {
            let r = t.gemm_coopq4_r;
            let (sgm, sgn, tm, tn) = (r / 1000 % 10, r / 100 % 10, r / 10 % 10, r % 10);
            let rt = if tc_wave(gpu) == 16 { 8 } else { 16 };
            let (bm, bn) = (sgm * tm * rt, sgn * tn * 16);
            if kd % 32 == 0 && nn % bn == 0 && sgm * sgn * gpu.subgroup.max(16) <= 1024 {
                let &(qb, so) = self.q4.get(&w.buf).expect("q4");
                let csg = tc_wave(gpu);
                let mf = t.gemm_coopq4_mf != 0;
                // `gemm.coopq4rf=1` with the 16-bit copies kept (`weights.drop=0`): W staged as f16, no Q4 unpacking in the loop.
                let wf16 = t.gemm_coopq4_rf != 0 && self.f16_kept;
                let un = t.gemm_coopq4_ru;
                let ranges: Vec<Range> = if wf16 {
                    vec![whole(st), whole(w), whole(x), whole(y), whole(w)]
                } else if un == 3 {
                    vec![whole(st), Range::part(qb, 0, so), whole(x), whole(y), Range::part(qb, so, qb.size - so), Range::part(qb, 0, so)]
                } else {
                    vec![whole(st), Range::part(qb, 0, so), whole(x), whole(y), Range::part(qb, so, qb.size - so)]
                };
                // With super-tiles (`HERBERT_Q4R_GM`) the groups cover whole super-tiles: the row blocks rounded up to them.
                let gmv: u32 = match std::env::var("HERBERT_Q4R_GM").as_deref() { Ok("a") => if kd >= 8192 { 2 } else { 4 }, Ok(v) => v.parse().unwrap_or(0), Err(_) => 0 };
                let mblocks = if gmv > 1 { m.div_ceil(bm).div_ceil(gmv) * gmv } else { m.div_ceil(bm) };
                let wt = wf16 && t.gemm_coopq4_rt != 0 && self.w_tiled;
                // `HERBERT_Q4R_XASW=1`: X laid out for the A registers first (`prefill::retile_xasw`), the GEMM reading that copy.
                let mut ranges = ranges;
                let xa = if pf::q4r_xasw(rt, csg) { self.x_asw } else { None };
                if let Some(xa) = xa {
                    // A norm or the GELU just wrote this X in that layout too (`HERBERT_Q4R_XASWP`): no pass.
                    if self.x_asw_of != Some((x.buf, kd as u32)) {
                        let total = m.div_ceil(8) * kd;
                        self.run(gpu, cb, format!("rtxasw_{kd}"), || pf::retile_xasw(kd, csg), &[whole(st), whole(x), whole(xa)], total.div_ceil(256))?;
                    }
                    ranges[2] = whole(xa);
                }
                return self.run(gpu, cb, format!("gcq4r_{kd}x{nn}_{r}{}{}{}_u{un}{}", if mf { "m" } else { "" }, if wf16 { "f" } else { "" }, if wt { "t" } else { "" }, if xa.is_some() { "_xa" } else { "" }), || pf::gemm_coop_q4r_t(kd, nn, Out::Bf16, csg, rt, sgm, sgn, tm, tn, mf, wf16, un, wt), &ranges, mblocks * (nn / bn));
            }
        }
        if kind == GEMM_Q4 && t.gemm_coopq4 != 0 {
            if let Some(mut ct) = coop_q4_tile(&t, gpu, kd, nn, m) {
                ct.direct = t.gemm_coopq4_d != 0;
                let &(qb, so) = self.q4.get(&w.buf).expect("q4");
                let csg = tc_wave(gpu);
                let mf = t.gemm_coopq4_mf != 0;
                let ranges = [whole(st), Range::part(qb, 0, so), whole(x), whole(y), Range::part(qb, so, qb.size - so)];
                return self.run(gpu, cb, format!("gcq4_{kd}x{nn}_{}{}{}{}{}", ct.sgm * 10 + ct.sgn, ct.tm * 10 + ct.tn, ct.stage, if mf { "m" } else { "" }, if ct.direct { "d" } else { "" }), || pf::gemm_coop_q4(kd, nn, Out::Bf16, csg, ct, 0, mf, 0, 1), &ranges, m.div_ceil(ct.block_m()) * (nn / ct.block_n()));
            }
        }
        // Q4_0: the rows of `x` quantised, then the s8 GEMM against the weights widened in workgroup memory, a scale per 32.
        if kind == GEMM_Q4 {
            // `gemm.tuile`: the entry of this shape with the largest `MIN` at most `m`, when its tile takes the shape and the
            // copies it reads are there; otherwise the GEMM below, as without it.
            let tuile = self.tuning.gemm_tuiles.iter().filter(|e| (e.0, e.1) == (kd, nn) && e.2 <= m).max_by_key(|e| e.2).copied();
            if let Some((_, _, _, key, order, bits)) = tuile {
                let (&(qb, so), (xq, xs)) = (self.q4.get(&w.buf).expect("q4"), self.s8_x.expect("s8_x"));
                if let Some(p) = Q4Gemm::tuile(&self.tuning, gpu, sg, kd, nn, Out::Bf16, key, order, bits) {
                    let mem = p.mem();
                    let t4 = self.q4t.get(&w.buf).copied();
                    if (!mem.w && !mem.s) || (t4.is_some() && p.pack_shape() == (64, 2)) {
                        let (wb, wo) = if mem.w { t4.expect("the weights by tiles") } else { (qb, so) };
                        let (sb, sbo) = if mem.s { t4.expect("the scales by tiles") } else { (qb, so) };
                        self.run(gpu, cb, p.quant_key(), || p.quant(), &[whole(x), whole(xq), whole(xs)], m)?;
                        let ranges = [whole(st), Range::part(wb, 0, wo), whole(xq), whole(y), whole(xs), Range::part(sb, sbo, sb.size - sbo)];
                        return self.run(gpu, cb, p.gemm_key(), || p.gemm(), &ranges, p.groups(m));
                    }
                }
            }
            let (&(qb, so), (xq, xs), p) = (self.q4.get(&w.buf).expect("q4"), self.s8_x.expect("s8_x"), Q4Gemm::new(&t, gpu, sg, kd, nn, m).expect("fits"));
            self.run(gpu, cb, p.quant_key(), || p.quant(), &[whole(x), whole(xq), whole(xs)], m)?;
            let ranges = [whole(st), Range::part(qb, 0, so), whole(xq), whole(y), whole(xs), Range::part(qb, so, qb.size - so)];
            return self.run(gpu, cb, p.gemm_key(), || p.gemm(), &ranges, p.groups(m));
        }
        // Int8: the rows of `x` quantised, then the u8·u8 GEMM against the per-row int8 weights.
        if kind == GEMM_U8K || kind == GEMM_U8 {
            let (&(qb, so), (xq, xs)) = (self.q8.get(&w.buf).expect("q8"), self.s8_x.expect("s8_x"));
            self.run(gpu, cb, format!("qu8_{kd}"), || pf::quant_rows_u8(kd, sg), &[whole(x), whole(xq), whole(xs)], m)?;
            let ranges = [whole(st), crate::vk::pipeline::Range::part(qb, 0, so), whole(xq), whole(y), whole(xs), crate::vk::pipeline::Range::part(qb, so, qb.size - so)];
            let mf = t.gemm_mfirst != 0;
            if kind == GEMM_U8K {
                let kcfg = if m >= 1024 { t.gemm_s8_k } else { t.gemm_s8_ksmall };
                let d = |p: u32| (kcfg / 10u32.pow(p)) % 10;
                let (sgm, sgn, tm, tn, ks) = (d(4), d(3), d(2), d(1), d(0));
                let stages = if d(5) == 1 { 1 } else { 2 };
                let tile = gpu.int8_tile.expect("int8_mm");
                let (bm, bn) = (sgm * tm * tile.0, sgn * tn * 16);
                return self.run(gpu, cb, format!("gu8k_{kd}x{nn}_{kcfg}"), || pf::gemm_u8_khr(kd, nn, Out::Bf16, sg, sgm, sgn, tm, tn, ks, stages, mf, tile), &ranges, pf::gemm_u8_groups(m, nn, bm, bn));
            }
            let (bm, bn, wg, kt) = if m >= 1024 { (t.gemm_s8_bm, t.gemm_s8_bn, t.gemm_s8_wg, t.gemm_s8_kt) } else { (t.gemm_s8_sbm, t.gemm_s8_sbn, t.gemm_s8_wg, t.gemm_s8_kt) };
            return self.run(gpu, cb, format!("gu8_{kd}x{nn}_{bm}x{bn}x{kt}w{wg}"), || pf::gemm_u8(kd, nn, sg, bm, bn, kt, wg, mf), &ranges, pf::gemm_u8_groups(m, nn, bm, bn));
        }
        let coop = t.gemm >= 1;
        let tile = t.coop_for(kd, nn);
        let (key, groups) = if coop {
            (format!("gc_{kd}x{nn}"), pf::gemm_coop_groups(m, nn, tile))
        } else {
            (format!("gs_{kd}x{nn}"), pf::gemm_simt_groups(m, nn))
        };
        let mut ranges = vec![whole(st), whole(w), whole(x), whole(y)];
        if coop && tile.stage > 0 {
            ranges.extend([whole(x), whole(w)]);
        }
        self.run(
            gpu,
            cb,
            key,
            || {
                if coop {
                    pf::gemm_coop(kd, nn, Out::Bf16, t.gemm_wave, tile, held, COOP_HALF, t.gemm_mfirst != 0)
                } else if t.simt == 3 {
                    pf::gemm_simt3(kd, nn, Out::Bf16, sg, t.simt_k, t.simt_r != 0, t.gemm_mfirst != 0, false)
                } else {
                    pf::gemm_simt(kd, nn, Out::Bf16, sg, t.simt == 2, t.gemm_mfirst != 0)
                }
            },
            &ranges,
            groups,
        )
    }

    /// The gate/up projection and its activation in one kernel, `H[m][inter]`, when the tile allows it (`gemm.gelu`).
    #[allow(clippy::too_many_arguments)]
    fn gemm_gelu(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, st: Buffer, w: Buffer, x: Buffer, h_out: Buffer, kdim: usize, inter: usize, m: u32) -> Result<bool> {
        let t = self.tuning.clone();
        let (kd, it) = (kdim as u32, inter as u32);
        if !self.wide_for(gpu, w.buf, kd, 2 * it, m) {
            return Ok(false);
        }
        let held = block_rows(t.prefill_block) as u32;
        let mut tile = t.coop_for(kd, 2 * it);
        tile.nt = t.gelu_nt;
        let ok = t.gemm >= 1 && t.gemm_gelu != 0 && tile.workgroup && !tile.tensor && tile.tm == 1 && tile.tn == 1 && tile.stage == 0 && tile.nt >= 32 && it.is_multiple_of(tile.nt) && held.is_multiple_of(tile.mt) && kd.is_multiple_of(tile.kt);
        if !ok {
            return Ok(false);
        }
        let groups = pf::gemm_coop_gelu_groups(m, it, tile);
        self.run(
            gpu,
            cb,
            format!("gcg_{kd}x{it}"),
            || pf::gemm_coop_gelu(kd, it, t.gemm_wave, tile, held, COOP_HALF, t.gemm_mfirst != 0),
            &[whole(st), whole(w), whole(x), whole(h_out)],
            groups,
        )?;
        Ok(true)
    }

    /// `rows_norm_add` of `a` into `x` and the norm of the sum (`w2`) into `y`, one pass.
    #[allow(clippy::too_many_arguments)]
    fn rows_norm_add_norm(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, a: Buffer, w: Buffer, x: Buffer, scalar: Option<Buffer>, w2: Buffer, y: Buffer, m: u32) -> Result<()> {
        let (h, eps, sg) = (self.c.hidden_size, self.eps, self.pf_sg);
        let mut ranges = vec![whole(a), whole(w), whole(x)];
        if let Some(s) = scalar {
            ranges.push(whole(s));
        }
        ranges.extend([whole(w2), whole(y)]);
        let xa = self.x_asw.filter(|_| self.x_asw_prod);
        if let Some(xa) = xa {
            ranges.push(whole(xa));
        }
        let asw = xa.is_some();
        self.run(gpu, cb, format!("rn_add_norm_rows_{h}_{}{}", scalar.is_some(), if asw { "_asw" } else { "" }), || rk::rmsnorm_add_norm_rows_t(h as u32, eps, scalar.is_some(), sg, asw), &ranges, m)?;
        if asw {
            self.x_asw_of = Some((y.buf, h as u32));
        }
        Ok(())
    }

    fn rows_norm(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, st: Buffer, x: Buffer, w: Buffer, y: Buffer, m: u32) -> Result<()> {
        let (h, eps, sg) = (self.c.hidden_size, self.eps, self.pf_sg);
        let xa = self.x_asw.filter(|_| self.x_asw_prod);
        // `HERBERT_Q4R_XASWN=1`: 8 rows a workgroup, the layout written a vector at a time (`rmsnorm_rows_xasw`).
        if let (Some(xa), true) = (xa, std::env::var("HERBERT_Q4R_XASWN").as_deref() == Ok("1")) {
            self.run(gpu, cb, format!("rn_rows_xasw_{h}"), || pf::rmsnorm_rows_xasw(h as u32, eps, false, sg), &[whole(st), whole(x), whole(w), whole(y), whole(xa)], m.div_ceil(8))?;
            self.x_asw_of = Some((y.buf, h as u32));
            return Ok(());
        }
        let mut ranges = vec![whole(x), whole(w), whole(y)];
        if let Some(xa) = xa {
            ranges.push(whole(xa));
        }
        let asw = xa.is_some();
        self.run(gpu, cb, format!("rn_rows_{h}{}", if asw { "_asw" } else { "" }), || pf::rmsnorm_rows_t(h as u32, eps, false, sg, asw), &ranges, m)?;
        if asw {
            self.x_asw_of = Some((y.buf, h as u32));
        }
        Ok(())
    }

    fn rows_norm_add(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, a: Buffer, w: Buffer, x: Buffer, scalar: Option<Buffer>, m: u32) -> Result<()> {
        let (h, eps, sg) = (self.c.hidden_size, self.eps, self.pf_sg);
        let mut ranges = vec![whole(a), whole(w), whole(x)];
        if let Some(s) = scalar {
            ranges.push(whole(s));
        }
        self.run(gpu, cb, format!("rn_add_rows_{h}_{}", scalar.is_some()), || rk::rmsnorm_add_rows(h as u32, eps, scalar.is_some(), sg), &ranges, m)
    }

    /// The embeddings of the block and its per-layer inputs.
    fn block_pre(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, b: &Batch, m: u32) -> Result<()> {
        let (h, nl, ple, sg, eps) = (self.c.hidden_size, self.c.num_layers, self.c.ple_dim, self.pf_sg, self.eps);
        let scale = half_to_f32(f32_to_half((h as f32).sqrt()));
        let (embed, image, proj, pn) = (self.embed, self.image, self.ple_model_proj, self.ple_proj_norm);
        if self.embed_split.is_empty() {
            self.run(
                gpu,
                cb,
                "g_embed_rows".into(),
                || rk::embed_rows(h as u32, scale, sg),
                &[whole(b.state), whole(b.tokens), whole(embed), whole(image), whole(b.x)],
                (m * h as u32).div_ceil(256),
            )?;
        } else {
            let parts: Vec<u32> = self.embed_split.iter().map(|&(_, r)| r as u32).collect();
            let mut ranges = vec![whole(b.state), whole(b.tokens), whole(embed), whole(image), whole(b.x)];
            ranges.extend(self.embed_split[1..].iter().map(|&(t, _)| whole(t)));
            self.run(gpu, cb, "g_embed_rows_split".into(), || rk::embed_rows_split(h as u32, scale, sg, &parts), &ranges, (m * h as u32).div_ceil(256))?;
        }
        if ple == 0 {
            return Ok(());
        }
        self.gemm(gpu, cb, b.state, proj, b.x, b.ple_proj, h, nl * ple, m)?;
        self.run(gpu, cb, "ple_mix".into(), || gk::ple_mix(nl as u32, ple as u32, h as u32, eps, sg), &[whole(b.ple_proj), whole(b.ple_raw), whole(pn), whole(b.ple_in)], m * nl as u32)
    }

    /// Layer `l`'s attention over a block of `m` rows from the state's position: on `VK_NV_cooperative_matrix2` for its heads, the
    /// tensor-core kernel where its tiles fit ([`tc_tile`]), else the scalar one on the scores buffer.
    fn block_attention(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, l: usize, b: &Batch, m: u32) -> Result<()> {
        // The prompt's last row through the KV-shared layers (`prefill.last`): the decode's kernels split the visible positions
        // over parallel slices, where the block's kernel walks them in one group. They are built for the decode's subgroup, under
        // its keys (no `@pf`). `state[3]` holds the block's row count (1): the split kernel takes max(position + 1, state[3]), the
        // position + 1 here, as the decode's.
        if m == 1 && self.tuning.prefill_last != 0 && l >= self.c.first_shared() {
            let sfx = std::mem::replace(&mut self.key_sfx, "");
            let r = self.attention_on(gpu, cb, l, whole(b.state), whole(b.q), whole(b.attn));
            self.key_sfx = sfx;
            return r;
        }
        let (c, cap, sg) = (self.c.clone(), self.cap as u32, self.pf_sg);
        let hd = c.head_dim_of(l);
        let (kc, vc) = self.caches[c.kv_source(l)].expect("the source layer has a cache");
        let (heads, kvh) = (c.num_heads as u32, c.kv_heads_of(l) as u32);
        let v16_on = false;
        let window = if c.sliding[l] { c.sliding_window as u32 } else { 0 };
        // The tensor-core attention when the device has the matrices and the workgroup memory for its K and V tiles.
        let tile = tc_tile(&c, &self.tuning, gpu, hd, kvh);
        let (direct, lazy, prefetch) = (self.tuning.sdpa_direct != 0, self.tuning.sdpa_lazy != 0, self.tuning.sdpa_pre != 0);
        let spec = if self.tuning.sdpa_spec_hd == 0 || self.tuning.sdpa_spec_hd == hd as u32 { self.tuning.sdpa_spec } else { 0 };
        let dsplit = self.tuning.sdpa_ds.max(1);
        let pvo = self.tuning.sdpa_pvo != 0;
        let pvt = self.tuning.sdpa_pvt != 0 && dsplit == 1 && !direct;
        let s_acc16 = self.tuning.sdpa_s16 != 0 && gpu.coopmat_f16acc;
        let fine = self.tuning.sdpa_fine != 0;
        let cm2 = self.tuning.sdpa_cm2 != 0 && gpu.coopmat2 && kvh == 1 && (self.tuning.sdpa_cm2_hd == 0 || self.tuning.sdpa_cm2_hd == hd as u32);
        if cm2 {
            let (qp, bc, wg, xo, fl) = (self.tuning.sdpa_cm2, self.tuning.sdpa_cm2_bc, self.tuning.sdpa_cm2_wg, self.tuning.sdpa_cm2_x, self.tuning.sdpa_cm2_f);
            let binds = if xo & 512 != 0 && xo & 256 != 0 && fl > 0 {
                vec![whole(b.state), whole(b.q), whole(kc), whole(vc), whole(b.attn), whole(b.o32)]
            } else {
                vec![whole(b.state), whole(b.q), whole(kc), whole(vc), whole(b.attn)]
            };
            self.run(
                gpu,
                cb,
                format!("sdpacm2_{hd}_{window}"),
                || crate::vk::gemma_cm2::sdpa_cm2(heads, hd as u32, cap, window, sg, wg, qp, bc, COOP_HALF, xo, fl),
                &binds,
                crate::vk::gemma_cm2::groups(m, qp),
            )?;
        } else if let (true, Some((bk, hg, alias))) = (self.tuning.gemma_sdpa != 0 && m > self.tuning.sdpa_tc_min, tile) {
            let (qt, qreg) = (self.tuning.sdpa_qt, self.tuning.sdpa_qreg != 0);
            // Tiles of 8 rows (16 lanes) take none of the variants of 16-row tiles' (pvt, dsplit, spec).
            let wave = tc_wave(gpu);
            let (pvt, dsplit, spec) = if wave == 32 { (pvt, dsplit, spec) } else { (false, 1, 0) };
            // `sdpa.vt`: V read from its transposed copy, written here by the layer that owns the cache (its K and V of the
            // block just stored), before any layer reads it.
            let src = c.kv_source(l);
            let vt = match self.vts[src] {
                Some(vt) if direct && !pvt => Some(vt),
                _ => None,
            };
            if let (Some(vtb), true) = (vt, src == l) {
                let kvh_src = c.kv_heads_of(src) as u32;
                self.run(gpu, cb, format!("vtr_{hd}"), || crate::vk::gemma_fatc::v_transpose(kvh_src, hd as u32, cap, sg), &[whole(b.state), whole(vc), whole(vtb)], (kvh_src * hd as u32 * cap).div_ceil(256))?;
                gpu.barrier(cb);
            }
            let vbind = vt.map_or(whole(vc), whole);
            let dr_on = direct && dsplit == 1 && !pvt && spec == 0;
            let want = if self.tuning.sdpa_dr_hd == 0 || self.tuning.sdpa_dr_hd == hd as u32 { self.tuning.sdpa_dr } else { self.tuning.sdpa_dr_other };
            let dr = if dr_on && (hd as u32 / 16).is_multiple_of(want) && (hd as u32 / 16 / want).is_multiple_of(bk / 16) { want } else { 1 };
            // `sdpa.g`: S and the softmax once (pass 1), then the slices of P·V (pass 2) from the block's buffers.
            let g_on = self.tuning.sdpa_g != 0 && direct && dsplit == 1 && !pvt && spec == 0 && !fine && (self.tuning.sdpa_g_hd == 0 || self.tuning.sdpa_g_hd == hd as u32) && m <= b.held;
            if g_on {
                let held = b.held;
                let gb = [whole(b.state), whole(b.q), whole(kc), vbind, whole(b.attn), whole(b.att_p), whole(b.att_c), whole(b.att_l)];
                let ng = crate::vk::gemma_fatc::groups(heads, kvh, m, qt, hg, wave / 2);
                self.run(
                    gpu,
                    cb,
                    format!("sdpatc_{hd}_{window}_{hg}_q{qt}{}_g1", if vt.is_some() { "_vt" } else { "" }),
                    || crate::vk::gemma_fatc::sdpa_tc_vt(heads, kvh, hd as u32, cap, window, wave, bk, qt, qreg, COOP_HALF, COOP_HALF, direct, hg, lazy, prefetch, alias, fine, false, dsplit, v16_on, s_acc16, pvt, pvo, spec, vt.is_some(), 1, 1, held),
                    &gb,
                    ng,
                )?;
                gpu.barrier(cb);
                self.run(
                    gpu,
                    cb,
                    format!("sdpatc_{hd}_{window}_{hg}_q{qt}{}_dr{dr}_g2", if vt.is_some() { "_vt" } else { "" }),
                    || crate::vk::gemma_fatc::sdpa_tc_vt(heads, kvh, hd as u32, cap, window, wave, bk, qt, qreg, COOP_HALF, COOP_HALF, direct, hg, lazy, prefetch, alias, fine, false, dsplit, v16_on, s_acc16, pvt, pvo, spec, vt.is_some(), dr, 2, held),
                    &gb,
                    ng * dr,
                )?;
                self.tell_attention(hd, window, || format!("sdpa_tc in two passes (S once, P·V in {dr} slices)"));
                return Ok(());
            }
            self.run(
                gpu,
                cb,
                format!("sdpatc_{hd}_{window}_{hg}_q{qt}{}_dr{dr}", if vt.is_some() { "_vt" } else { "" }),
                || crate::vk::gemma_fatc::sdpa_tc_vt(heads, kvh, hd as u32, cap, window, wave, bk, qt, qreg, COOP_HALF, COOP_HALF, direct, hg, lazy, prefetch, alias, fine, false, dsplit, v16_on, s_acc16, pvt, pvo, spec, vt.is_some(), dr, 0, 0),
                &[whole(b.state), whole(b.q), whole(kc), vbind, whole(b.attn)],
                crate::vk::gemma_fatc::groups(heads, kvh, m, qt, hg, wave / 2) * dr,
            )?;
            self.tell_attention(hd, window, || format!("sdpa_tc (tensor cores, {} rows a tile, {hg} heads a group)", qt * wave / 2));
        } else {
            let ranges = [whole(b.state), whole(b.q), whole(kc), whole(vc), whole(b.scores), whole(b.attn), whole(kc)];
            let lim = gpu.props.limits.max_compute_shared_memory_size;
            let max = if self.tuning.sdpa_simt == 1 { 32 } else { self.tuning.sdpa_simt };
            let tq = if self.tuning.sdpa_simt == 0 { None } else { rk::sdpa_rows_tiles_rows(hd as u32, sg, lim, max) };
            if let Some(tq) = tq {
                self.run(
                    gpu,
                    cb,
                    format!("sdpart_{hd}_{window}_{tq}"),
                    || rk::sdpa_rows_tiles(heads, kvh, hd as u32, cap, window, tq, sg),
                    &ranges,
                    m.div_ceil(tq) * heads,
                )?;
                self.tell_attention(hd, window, || format!("sdpa_rows_tiles (tiles of {tq} rows, SIMT)"));
            } else {
                self.run(gpu, cb, format!("sdpar_{hd}_{window}"), || rk::sdpa_rows(heads, kvh, hd as u32, cap, window, sg), &ranges, m * heads)?;
                self.tell_attention(hd, window, || "sdpa_rows (one row a group)".into());
            }
        }
        if cm2 {
            self.tell_attention(hd, window, || "sdpa_cm2 (VK_NV_cooperative_matrix2)".into());
        }
        Ok(())
    }

    /// `[plan]`: the prefill attention kernel of the layers of head width `hd` and window `window`, once per kind.
    fn tell_attention(&mut self, hd: usize, window: u32, name: impl FnOnce() -> String) {
        if !self.attn_told.contains(&(hd, window)) {
            self.attn_told.push((hd, window));
            eprintln!("[plan] prefill attention of the layers of {hd}-wide heads{}: {}", if window > 0 { format!(", window {window}") } else { String::new() }, name());
        }
    }

    fn block_layer(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, l: usize, b: &Batch, m: u32) -> Result<()> {
        let (c, cap, sg, eps) = (self.c.clone(), self.cap as u32, self.pf_sg, self.eps);
        let hd = c.head_dim_of(l);
        let (qw, kw) = (c.num_heads * hd, c.kv_heads_of(l) * hd);
        let (h, ple, nl, inter) = (c.hidden_size, c.ple_dim, c.num_layers, c.inter_of(l));
        let src = c.kv_source(l);
        let own_kv = src == l;
        // The value's columns: after the key's, or the key's own (`attention_k_eq_v` on a full layer).
        let v_at = if c.k_eq_v_of(l) { qw } else { qw + kw };
        let (kc, vc) = self.caches[src].expect("the source layer has a cache");
        let (cos, sin) = if c.sliding[l] { (self.sliding_cos, self.sliding_sin) } else { (self.full_cos, self.full_sin) };
        let lw = &self.layers[l];
        let (input_ln, qkv_w, q_norm, k_norm, o, post_attn, pre_ff, gate_up, down, post_ff) =
            (lw.input_ln, lw.qkv, lw.q_norm, lw.k_norm, lw.o, lw.post_attn_ln, lw.pre_ff_ln, lw.gate_up, lw.down, lw.post_ff_ln);
        let (ple_gate, ple_proj, post_ple, scalar) = (lw.ple_gate, lw.ple_proj, lw.post_ple_ln, lw.layer_scalar);
        let width = c.qkv_width_of(l);
        let fuse = self.tuning.rows_fuse != 0;
        // The previous layer's last kernel already normed the row for this one.
        if !(fuse && l > 0) {
            self.rows_norm(gpu, cb, b.state, b.x, input_ln, b.xn, m)?;
        }
        self.gemm(gpu, cb, b.state, qkv_w, b.xn, b.qkv, h, width, m)?;
        let (heads, kvh) = (c.num_heads as u32, c.kv_heads_of(l) as u32);
        // The fused head norms read `[q | k | v]`: not a layer whose value is its key.
        if own_kv && fuse && !c.k_eq_v_of(l) {
            // The query, key and value head norms (RoPE, cache write) in one dispatch.
            self.run(
                gpu,
                cb,
                format!("hnqkv_{hd}_{heads}_{kvh}_{width}_{src}"),
                || rk::head_norm_qkv_rows(heads, kvh, hd as u32, width as u32, eps, cap, sg),
                &[whole(b.state), whole(b.qkv), whole(q_norm), whole(k_norm.expect("k_norm")), whole(cos), whole(sin), whole(b.q), whole(kc), whole(vc)],
                m * (heads + 2 * kvh),
            )?;
        } else {
            let q = rk::HeadRows { heads, hd: hd as u32, src_stride: width as u32, src_off: 0, dst_stride: qw as u32 };
            self.run(
                gpu,
                cb,
                format!("hnr_{hd}_{heads}_{width}_q"),
                || rk::head_norm_rows(q, eps, true, HeadOut::Rope, cap, sg),
                &[whole(b.state), whole(b.qkv), whole(q_norm), whole(cos), whole(sin), whole(b.q)],
                m * heads,
            )?;
            if own_kv {
                let k = rk::HeadRows { heads: kvh, hd: hd as u32, src_stride: width as u32, src_off: qw as u32, dst_stride: 0 };
                self.run(
                    gpu,
                    cb,
                    format!("hnr_{hd}_{kvh}_{width}_k_{src}"),
                    || rk::head_norm_rows(k, eps, true, HeadOut::RopeCache, cap, sg),
                    &[whole(b.state), whole(b.qkv), whole(k_norm.expect("k_norm")), whole(cos), whole(sin), whole(kc)],
                    m * kvh,
                )?;
                let v = rk::HeadRows { heads: kvh, hd: hd as u32, src_stride: width as u32, src_off: v_at as u32, dst_stride: 0 };
                self.run(
                    gpu,
                    cb,
                    format!("hnr_{hd}_{kvh}_{width}_v"),
                    || rk::head_norm_rows(v, eps, false, HeadOut::Cache, cap, sg),
                    &[whole(b.state), whole(b.qkv), whole(vc)],
                    m * kvh,
                )?;
            }
        }
        self.block_attention(gpu, cb, l, b, m)?;
        self.gemm(gpu, cb, b.state, o, b.attn, b.o_out, qw, h, m)?;
        if fuse {
            self.rows_norm_add_norm(gpu, cb, b.o_out, post_attn, b.x, None, pre_ff, b.xn, m)?;
        } else {
            self.rows_norm_add(gpu, cb, b.o_out, post_attn, b.x, None, m)?;
            self.rows_norm(gpu, cb, b.state, b.x, pre_ff, b.xn, m)?;
        }
        if !self.gemm_gelu(gpu, cb, b.state, gate_up, b.xn, b.hb, h, inter, m)? {
            self.gemm(gpu, cb, b.state, gate_up, b.xn, b.gu, h, 2 * inter, m)?;
            let g = rk::GeluRows { width: inter as u32, g_stride: 2 * inter as u32, u_stride: 2 * inter as u32, u_off: inter as u32, h_stride: inter as u32, fused: true };
            let xa = self.x_asw.filter(|_| self.x_asw_prod);
            let mut ranges = vec![whole(b.state), whole(b.gu), whole(b.hb)];
            if let Some(xa) = xa {
                ranges.push(whole(xa));
            }
            let asw = xa.is_some();
            // `HERBERT_Q4R_XASWG=1`: a thread per vector of that layout (`gelu_rows_xasw`); `=2` without `hb` (the down GEMM reads
            // the copy), except for a block of one row, which `prefill.last=2` gives to the matvec (it reads `hb`).
            let xg: u32 = std::env::var("HERBERT_Q4R_XASWG").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            if let (Some(xa), true) = (xa, xg > 0) {
                let plain = xg == 1 || m == 1;
                let groups = (m.div_ceil(8) * inter as u32).div_ceil(256);
                self.run(gpu, cb, format!("gelurx_f_{inter}_{plain}"), || rk::gelu_rows_xasw(g, sg, plain), &[whole(b.state), whole(b.gu), whole(b.hb), whole(xa)], groups)?;
            } else {
                self.run(gpu, cb, format!("gelur_f_{inter}{}", if asw { "_asw" } else { "" }), || rk::gelu_rows_t(g, sg, asw), &ranges, (m * inter as u32).div_ceil(256))?;
            }
            if asw {
                self.x_asw_of = Some((b.hb.buf, inter as u32));
            }
        }
        self.gemm(gpu, cb, b.state, down, b.hb, b.o_out, inter, h, m)?;
        // 26B-A4B: the expert block over the block's rows (see the decode's `layer_b`), grouped by expert: `gather` lists the
        // (row, slot) pairs of each expert, whose weights are then read once for all of them.
        if let (Some(mw), Some(mb), Some(mc)) = (self.layers[l].moe, b.moe.as_ref(), c.moe) {
            let (e, kk, mi) = (mc.num_experts, mc.top_k as u32, mc.inter);
            let stride = mb.stride;
            let (h1, xr, scores, route, lists, egu, ey) = (mb.h1, mb.xr, mb.scores, mb.route, mb.lists, mb.egu, mb.ey);
            let mb = mb.clone();
            self.rows_norm(gpu, cb, b.state, b.o_out, mw.post_ff_ln_1, h1, m)?;
            self.run(gpu, cb, format!("moe_rn_{h}_pf"), || crate::vk::moe_kernels::router_norm(h as u32, eps, sg), &[whole(b.x), whole(mw.router_scale), whole(xr)], m)?;
            self.gemm(gpu, cb, b.state, mw.router, xr, scores, h, e, m)?;
            if self.tuning.moe_route != 0 {
                self.run(gpu, cb, format!("moe_route_{e}_{kk}_ranked_pf"), || crate::vk::moe_kernels::route_ranked(e as u32, kk, sg), &[whole(scores), whole(mw.per_expert_scale), whole(route)], m)?;
            } else {
                self.run(gpu, cb, format!("moe_route_{e}_{kk}_pf"), || crate::vk::moe_kernels::route(e as u32, kk, sg), &[whole(scores), whole(mw.per_expert_scale), whole(route)], m)?;
            }
            if let Some((_, Some(t))) = self.moe_trace {
                let row = (2 * kk * 4) as u64;
                gpu.barrier(cb);
                unsafe { gpu.device.cmd_copy_buffer(cb, route.buf, t.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: (l as u64) * (mb.stride as u64) * row, size: m as u64 * row }]) };
                gpu.barrier_to_host(cb);
            }
            let gather_ranges = [whole(b.state), whole(route), whole(lists)];
            if std::env::var_os("HERBERT_G31_MOE_GATHER_PARALLEL").is_some() {
                self.run(gpu, cb, format!("moe_gather_parallel_{e}_{kk}_{stride}"), || crate::vk::moe_kernels::gather_parallel(e as u32, kk, stride, sg), &gather_ranges, e as u32)?;
            } else {
                self.run(gpu, cb, format!("moe_gather_{e}_{kk}_{stride}"), || crate::vk::moe_kernels::gather(e as u32, kk, stride, sg), &gather_ranges, 1)?;
            }
            self.rows_norm(gpu, cb, b.state, b.x, mw.pre_ff_ln_2, b.xn, m)?;
            // The grouped GEMM (Q4_0 copies, the tiles fitting): each expert's rows packed, the int8 GEMM over the segments.
            let t = self.tuning.clone();
            let specs = match (self.q4.get(&mw.gate_up.buf), self.q4.get(&mw.down.buf)) {
                (Some(&gq), Some(&dq)) => Q4Gemm::new(&t, gpu, sg, h as u32, 2 * mi as u32, 64).zip(Q4Gemm::new(&t, gpu, sg, mi as u32, h as u32, 64)).map(|(a, b)| (gq, dq, a.with_seg(e as u32), b.with_seg(e as u32))),
                _ => None,
            };
            // `moe.seg=2`: the segments on the 16-bit cooperative-matrix GEMM against the Q4_0 stacks (no int8 quantiser).
            // P1: a block of at most `prefill.smallm` rows on `moe.segts` when it takes the shapes.
            let fits = |ct: &pf::CoopTile| (2 * mi as u32).is_multiple_of(ct.block_n()) && (h as u32).is_multiple_of(ct.block_n()) && (mi as u32).is_multiple_of(ct.stage * ct.kt) && (h as u32).is_multiple_of(ct.stage * ct.kt);
            let seg_key = [t.seg_tile_for(m), t.moe_seg_tile].into_iter().find(|&k| fits(&coop_q4_tile_key(gpu, k))).unwrap_or(t.moe_seg_tile);
            let coop_seg = (t.moe_seg == 2).then(|| coop_q4_tile_key(gpu, seg_key)).filter(|ct| (2 * mi as u32).is_multiple_of(ct.block_n()) && (h as u32).is_multiple_of(ct.block_n()));
            if let (Some(ct), Some(&(gqb, gso)), Some(&(dqb, dso))) = (coop_seg, self.q4.get(&mw.gate_up.buf), self.q4.get(&mw.down.buf)) {
                let mk_ = m * kk;
                let compact = std::env::var_os("HERBERT_G31_MOE_COMPACT").is_some();
                let direct_map = compact && std::env::var_os("HERBERT_G31_MOE_DIRECT_MAP").is_some();
                let tile_m = if compact { ct.block_m() } else { 0 };
                let group_count = |width| {
                    if compact {
                        (mk_.div_ceil(ct.block_m()) + e as u32 - 1) * (width / ct.block_n())
                    } else {
                        pf::gemm_seg_groups(e as u32, m, width, ct.block_m(), ct.block_n())
                    }
                };
                let (segs, pos, xp, hp) = (mb.segs, mb.pos, mb.xp, mb.hp);
                let csg = tc_wave(gpu);
                let ee = e as u32;
                self.run(gpu, cb, format!("moe_segments_{e}_{stride}_{tile_m}_{direct_map}"), || crate::vk::moe_kernels::segments_tiled(e as u32, stride, sg, tile_m, direct_map), &[whole(lists), whole(segs), whole(pos)], 1)?;
                self.run(gpu, cb, format!("moe_pack_{h}_{kk}"), || crate::vk::moe_kernels::pack_rows(h as u32, kk, sg), &[whole(b.xn), whole(pos), whole(xp)], mk_)?;
                let ranges = [whole(b.state), Range::part(gqb, 0, gso), whole(xp), whole(egu), Range::part(gqb, gso, gqb.size - gso), whole(segs)];
                self.run(gpu, cb, format!("gcq4seg_{h}x{}_{}_{tile_m}", 2 * mi, seg_key), || pf::gemm_coop_q4_schedule(h as u32, 2 * mi as u32, Out::Bf16, csg, ct, ee, false, 0, 1, compact, direct_map), &ranges, group_count(2 * mi as u32))?;
                self.run(gpu, cb, format!("moe_gelu_packed_{mi}_{kk}"), || crate::vk::moe_kernels::gelu_packed(mi as u32, kk, sg), &[whole(b.state), whole(egu), whole(hp)], (mk_ * mi as u32).div_ceil(256))?;
                let ranges = [whole(b.state), Range::part(dqb, 0, dso), whole(hp), whole(ey), Range::part(dqb, dso, dqb.size - dso), whole(segs)];
                self.run(gpu, cb, format!("gcq4seg_{mi}x{h}_{}_{tile_m}_{direct_map}", seg_key), || pf::gemm_coop_q4_schedule(mi as u32, h as u32, Out::Bf16, csg, ct, ee, false, 0, 1, compact, direct_map), &ranges, group_count(h as u32))?;
                self.run(gpu, cb, format!("moe_combine_packed_{h}_{kk}"), || crate::vk::moe_kernels::combine_packed(h as u32, kk, sg), &[whole(ey), whole(route), whole(b.o_out), whole(pos)], m * (h as u32).div_ceil(256))?;
                self.rows_norm_add(gpu, cb, b.o_out, mw.post_ff_ln_2, h1, None, m)?;
                return if fuse && l + 1 < nl {
                    let next_ln = self.layers[l + 1].input_ln;
                    self.rows_norm_add_norm(gpu, cb, h1, post_ff, b.x, Some(scalar), next_ln, b.xn, m)
                } else {
                    self.rows_norm_add(gpu, cb, h1, post_ff, b.x, Some(scalar), m)
                };
            }
            if let Some(((gqb, gso), (dqb, dso), pg, pd)) = specs {
                let mk_ = m * kk;
                let (segs, pos, xp, hp, xq, xs) = (mb.segs, mb.pos, mb.xp, mb.hp, mb.xq, mb.xs);
                self.run(gpu, cb, format!("moe_segments_{e}_{stride}"), || crate::vk::moe_kernels::segments(e as u32, stride, sg), &[whole(lists), whole(segs), whole(pos)], 1)?;
                self.run(gpu, cb, format!("moe_pack_{h}_{kk}"), || crate::vk::moe_kernels::pack_rows(h as u32, kk, sg), &[whole(b.xn), whole(pos), whole(xp)], mk_)?;
                self.run(gpu, cb, pg.quant_key(), || pg.quant(), &[whole(xp), whole(xq), whole(xs)], mk_)?;
                let ranges = [whole(b.state), Range::part(gqb, 0, gso), whole(xq), whole(egu), whole(xs), Range::part(gqb, gso, gqb.size - gso), whole(segs)];
                self.run(gpu, cb, pg.gemm_key(), || pg.gemm(), &ranges, pg.seg_groups(m))?;
                self.run(gpu, cb, format!("moe_gelu_packed_{mi}_{kk}"), || crate::vk::moe_kernels::gelu_packed(mi as u32, kk, sg), &[whole(b.state), whole(egu), whole(hp)], (mk_ * mi as u32).div_ceil(256))?;
                self.run(gpu, cb, pd.quant_key(), || pd.quant(), &[whole(hp), whole(xq), whole(xs)], mk_)?;
                let ranges = [whole(b.state), Range::part(dqb, 0, dso), whole(xq), whole(ey), whole(xs), Range::part(dqb, dso, dqb.size - dso), whole(segs)];
                self.run(gpu, cb, pd.gemm_key(), || pd.gemm(), &ranges, pd.seg_groups(m))?;
                self.run(gpu, cb, format!("moe_combine_packed_{h}_{kk}"), || crate::vk::moe_kernels::combine_packed(h as u32, kk, sg), &[whole(ey), whole(route), whole(b.o_out), whole(pos)], m * (h as u32).div_ceil(256))?;
                self.rows_norm_add(gpu, cb, b.o_out, mw.post_ff_ln_2, h1, None, m)?;
                return if fuse && l + 1 < nl {
                    let next_ln = self.layers[l + 1].input_ln;
                    self.rows_norm_add_norm(gpu, cb, h1, post_ff, b.x, Some(scalar), next_ln, b.xn, m)
                } else {
                    self.rows_norm_add(gpu, cb, h1, post_ff, b.x, Some(scalar), m)
                };
            }
            let gu_ex = kn::Experts { top_k: kk, sxs: 0, sxr: h as u32, grouped: Some((e as u32, stride)) };
            self.mv_experts(gpu, cb, mw.gate_up, whole(b.xn), whole(egu), whole(lists), kn::Pre::Plain, gu_ex, h, 2 * mi)?;
            let dn_ex = kn::Experts { top_k: kk, sxs: 2 * mi as u32, sxr: kk * 2 * mi as u32, grouped: Some((e as u32, stride)) };
            self.mv_experts(gpu, cb, mw.down, whole(egu), whole(ey), whole(lists), kn::Pre::GeluMul, dn_ex, mi, h)?;
            self.run(gpu, cb, format!("moe_combine_{h}_{kk}_pf"), || crate::vk::moe_kernels::combine(h as u32, kk, sg), &[whole(ey), whole(route), whole(b.o_out)], m * (h as u32).div_ceil(256))?;
            self.rows_norm_add(gpu, cb, b.o_out, mw.post_ff_ln_2, h1, None, m)?;
            return if fuse && l + 1 < nl {
                let next_ln = self.layers[l + 1].input_ln;
                self.rows_norm_add_norm(gpu, cb, h1, post_ff, b.x, Some(scalar), next_ln, b.xn, m)
            } else {
                self.rows_norm_add(gpu, cb, h1, post_ff, b.x, Some(scalar), m)
            };
        }
        if ple == 0 {
            // No per-layer input: the layer scalar on the MLP's residual, the next layer's norm with it.
            return if fuse && l + 1 < nl {
                let next_ln = self.layers[l + 1].input_ln;
                self.rows_norm_add_norm(gpu, cb, b.o_out, post_ff, b.x, Some(scalar), next_ln, b.xn, m)
            } else {
                self.rows_norm_add(gpu, cb, b.o_out, post_ff, b.x, Some(scalar), m)
            };
        }
        let at = (l * ple * 2) as u64;
        let ple_l = Range::part(b.ple_in, at, b.ple_in.size - at);
        let t = self.tuning.clone();
        let mut tile = t.coop_for(h as u32, ple as u32);
        let held = block_rows(t.prefill_block) as u32;
        let gate_fused = t.gemm >= 1
            && self.wide_for(gpu, ple_gate.buf, h as u32, ple as u32, m)
            && t.gemm_gelu != 0
            && tile.workgroup
            && !tile.tensor
            && tile.tm == 1
            && tile.tn == 1
            && tile.stage == 0
            && (ple as u32).is_multiple_of(tile.nt)
            && held.is_multiple_of(tile.mt)
            && (h as u32).is_multiple_of(tile.kt);
        // The post-MLP residual add inside the gate's GEMM: one column tile of the whole `ple` width.
        let mut res_tile = tile;
        res_tile.nt = ple as u32;
        res_tile.direct = false;
        let res_fused = gate_fused
            && t.gate_res != 0
            && self.c.ple_dim % 16 == 0
            && res_tile.mt == 64
            && res_tile.sgm * res_tile.sgn == 8
            && t.gemm_wave == 32;
        if res_fused {
            let groups = held_groups(m, res_tile.mt);
            self.run(
                gpu,
                cb,
                format!("gcgateres_{h}x{ple}"),
                || pf::gemm_coop_gelu_gate_res(h as u32, ple as u32, (nl * ple) as u32, eps, t.gemm_wave, res_tile, held, COOP_HALF),
                &[whole(b.state), whole(ple_gate), whole(b.x), whole(b.o_out), whole(post_ff), ple_l, whole(b.ph)],
                groups,
            )?;
        } else if gate_fused {
            self.rows_norm_add(gpu, cb, b.o_out, post_ff, b.x, None, m)?;
            tile.direct = false;
            let groups = pf::gemm_coop_groups(m, ple as u32, tile);
            self.run(
                gpu,
                cb,
                format!("gcgate_{h}x{ple}"),
                || pf::gemm_coop_gelu_gate(h as u32, ple as u32, (nl * ple) as u32, t.gemm_wave, tile, held, COOP_HALF, t.gemm_mfirst != 0),
                &[whole(b.state), whole(ple_gate), whole(b.x), ple_l, whole(b.ph)],
                groups,
            )?;
        } else {
            self.rows_norm_add(gpu, cb, b.o_out, post_ff, b.x, None, m)?;
            self.gemm(gpu, cb, b.state, ple_gate, b.x, b.pg, h, ple, m)?;
            let g = rk::GeluRows { width: ple as u32, g_stride: ple as u32, u_stride: (nl * ple) as u32, u_off: 0, h_stride: ple as u32, fused: false };
            self.run(gpu, cb, format!("gelur_{ple}"), || rk::gelu_rows(g, sg), &[whole(b.state), whole(b.pg), ple_l, whole(b.ph)], (m * ple as u32).div_ceil(256))?;
        }
        self.gemm(gpu, cb, b.state, ple_proj, b.ph, b.o_out, ple, h, m)?;
        if fuse && l + 1 < nl {
            let next_ln = self.layers[l + 1].input_ln;
            self.rows_norm_add_norm(gpu, cb, b.o_out, post_ple, b.x, Some(scalar), next_ln, b.xn, m)
        } else {
            self.rows_norm_add(gpu, cb, b.o_out, post_ple, b.x, Some(scalar), m)?;
            if fuse {
                // The last layer: the next layer's norm is not there; nothing follows.
            }
            Ok(())
        }
    }
}

/// The measured time of a prefill row (`prefill.budget`): `r` seconds at position `at` (the last block's middle row), growing by
/// `slope` seconds per position; `r_min` the fastest row measured. `far`: the growth measured at load across the whole context
/// ([`GemmaEngine::autotune_pace_far`]), the line `(r, at, slope)` of a block of [`PACE_FAR_ROWS`] rows; when present it, not the
/// slope between two blocks, carries the time of a row to a position no block measured.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pace {
    r: f64,
    at: f64,
    slope: f64,
    r_min: f64,
    far: Option<(f64, f64, f64)>,
}

impl Pace {
    /// Rows of a block from position `pos` whose submission stays within `budget` seconds: the most whose rows, each at its own
    /// position, add up to the budget, at most `max`.
    /// The growth of a row's time per position.
    fn growth(&self) -> f64 {
        match self.far {
            Some((r, at, s)) => s * (self.r / (r + s * (self.at - at))).max(1.0),
            None => self.slope,
        }
    }

    /// The time of a row at `pos`, never under the fastest row measured.
    fn row_secs(&self, pos: usize) -> f64 {
        (self.r + self.growth() * (pos as f64 - self.at)).max(self.r_min)
    }

    /// The time foreseen for a block of `n` rows from `pos`, each row at its own position.
    fn block_secs(&self, pos: usize, n: usize) -> f64 {
        (0..n).map(|i| self.row_secs(pos + i)).sum()
    }

    fn rows(&self, pos: usize, budget: f64, max: usize) -> usize {
        // The growth per position: the one measured at load across the context when there is one, made steeper by as much as
        // the last block ran slower than that line foretold (a slower device); else the slope between the last two blocks.
        let slope = self.growth();
        let r0 = self.row_secs(pos);
        let n = if slope > 0.0 { ((r0 * r0 + 2.0 * slope * budget).sqrt() - r0) / slope } else { budget / r0 };
        // Multiples of 64 rows; under 64, of 16 (near the end of a long context a row can cost 20 ms and more).
        let n = n as usize;
        (if n >= 64 { n / 64 * 64 } else { n / 16 * 16 }).clamp(16.min(max), max)
    }
}

/// Rows of the blocks that measure the growth of a row's time with the position at load: few enough that one at the end of the
/// context stays far within any budget (Arc 140V, E4B, 32 768 positions: about 26 ms a row there, 0.9 s for the block).
const PACE_FAR_ROWS: usize = 32;

/// The kernels of a prefill GEMM ([`Net::gemm_kind`]).
pub(super) const GEMM_WIDE: u8 = 0;
pub(super) const GEMM_U8: u8 = 1;
pub(super) const GEMM_U8K: u8 = 2;
pub(super) const GEMM_Q4: u8 = 3;

fn held_groups(m: u32, mt: u32) -> u32 {
    m.div_ceil(mt)
}

impl GemmaEngine {
    /// Whether the blocks go through the batched kernels.
    pub(super) fn batched(&self) -> bool {
        self.net.tuning.prefill_block > 1
    }

    /// Most rows a block may hold so that the SIMT attention's scores (`rows · heads · capacity` f32) fit one storage-buffer binding
    /// (`maxStorageBufferRange`; one byte over and the kernel reads and writes through a wrapped range). `usize::MAX` when the
    /// tensor-core attention runs and the scores are not allocated.
    fn score_rows_limit(&self) -> usize {
        score_rows_limit_of(&self.net.c, &self.net.tuning, &self.gpu, self.net.cap)
    }

    /// Rows of one text block.
    pub(super) fn text_block(&self) -> usize {
        let t = &self.net.tuning;
        let rows = if t.prefill_chunk > 0 { t.prefill_chunk } else { t.prefill_block };
        (rows as usize).clamp(2, block_rows(t.prefill_block))
    }

    /// The measurements of the load: the block sizes the device's memory and the context allow (the buffers are allocated for the
    /// largest), the attention's tiles (`auto.sdpa`), the prefill GEMM of each shape on those buffers, then the block size.
    pub(super) fn autotune(&mut self) -> Result<()> {
        let cands = self.block_candidates();
        if let Some(&top) = cands.last() {
            self.net.tuning.prefill_block = top;
        }
        if self.auto_sdpa && self.batched() {
            self.ensure_batch()?;
            self.autotune_sdpa()?;
        }
        // The GEMMs at 128, 512 and 1 024 rows, the blocks, then the GEMMs of blocks from 2 048 rows at the size kept when larger
        // (a prompt of 1 000 tokens runs one block of about 1 040 rows: it keeps those measured at 1 024).
        self.autotune_gemm(true, Some(1024))?;
        self.autotune_block(&cands)?;
        let rows = self.text_block() as u32;
        if rows > 1024 {
            self.autotune_gemm(false, Some(rows))?;
        }
        // Without the blocks' measurement, one block of 128 rows measures the time of a row for `prefill.budget`; not on the SIMT
        // GEMM's devices (`prefill.split`) when `autotune_pace_far`'s blocks of 32 rows follow and set the pace (Raphael iGPU: the
        // 12B's block of 128 rows took 24 s of the load).
        let far_follows = self.net.tuning.prefill_split > 0 && self.capacity >= 1024 && self.text_block() >= PACE_FAR_ROWS;
        if self.batched() && self.net.tuning.prefill_budget > 0 && self.pace.is_none() && self.capacity >= 256 && !far_follows {
            let ids: Vec<u32> = (0..128).map(|i| 1000 + i).collect();
            self.pos = 0;
            self.feed_text_blocks(&ids, false)?;
            self.pos = 0;
            if let Some(p) = self.pace {
                eprintln!("[autotune] a row of the prefill {:.1} µs: blocks of up to {} rows within {} ms", p.r * 1e6, self.paced_rows(self.text_block()), self.net.tuning.prefill_budget);
            }
        }
        self.autotune_pace_far()?;
        self.paced = false;
        Ok(())
    }

    /// The growth of a row's time with the position, measured once at load for `prefill.budget`: a block of [`PACE_FAR_ROWS`]
    /// rows at position 0, then one ending at the context's last position (the attention reads every position before a row:
    /// at 11 000 positions a row of E4B on the Arc 140V costs 6 to 8 ms against 1.3 at 0). The blocks read keys and values no
    /// prompt wrote: only their time is kept, nothing they compute. A row's time growing faster than linearly with the
    /// position (measured on the Arc 140V), the line through the two blocks lies above it within the context: blocks sized on
    /// it stay within the budget wherever they start, after a long decode as well (which moves the position and measures nothing).
    fn autotune_pace_far(&mut self) -> Result<()> {
        let rows = PACE_FAR_ROWS;
        if !self.batched() || self.net.tuning.prefill_budget == 0 || self.capacity < 1024 || self.text_block() < rows {
            return Ok(());
        }
        let ids: Vec<u32> = (0..rows).map(|i| 1000 + i as u32).collect();
        let (saved, max_submit) = (self.pace, self.max_submit);
        let time = |e: &mut Self, at: usize| -> Result<f64> {
            e.pos = at;
            e.max_submit = 0.0;
            let items: Vec<(u32, u32)> = ids.iter().map(|&t| (t, t)).collect();
            e.run_block(&items, false, false)?;
            Ok(e.max_submit)
        };
        // Twice at 0, the first run pays for the pipelines of a block of this size.
        time(self, 0)?;
        let t0 = time(self, 0)?;
        let at = self.capacity - rows;
        let t1 = time(self, at)?;
        self.pos = 0;
        self.max_submit = max_submit;
        let slope = ((t1 - t0) / rows as f64 / at as f64).max(0.0);
        let far = (t0 / rows as f64, rows as f64 / 2.0, slope);
        self.pace = Some(match saved {
            Some(p) => Pace { far: Some(far), ..p },
            None => Pace { r: far.0, at: far.1, slope: 0.0, r_min: far.0, far: Some(far) },
        });
        eprintln!(
            "[autotune] a row of the prefill against the position (blocks of {rows}): {:.1} µs at 0, {:.1} µs at {at}: +{:.3} µs per position",
            t0 / rows as f64 * 1e6,
            t1 / rows as f64 * 1e6,
            slope * 1e6
        );
        Ok(())
    }

    /// The attention alone of `layers` over a block of `m` rows from position `pos`, summed over the layers, each the faster of
    /// two runs (the K/V and the queries there garbage: the attention's time does not follow the values); once the sum passes
    /// `cut` seconds, one run and no more layers, the rest extrapolated (a candidate that slow is not kept).
    fn time_block_attention(&mut self, layers: &[usize], m: usize, pos: usize, cut: f64) -> Result<f64> {
        let b = self.batch.as_ref().expect("the block's buffers");
        // SAFETY: the mapped coherent host buffer of 32 bytes; the GPU is idle.
        unsafe {
            let st = b.state_host.ptr as *mut u32;
            st.write_volatile(0);
            st.add(1).write_volatile(pos as u32);
            st.add(2).write_volatile(0);
            st.add(3).write_volatile(m as u32);
            st.add(4).write_volatile(0);
        }
        let gpu = &self.gpu;
        // One submission a layer: a slow candidate over every layer of a kind at once outlasted the xe driver's job timeout on
        // the Arc 140V (a block of 1 024 rows at 3 671: `Timedout job`, the device lost).
        let mut total = 0.0;
        for (i, &l) in layers.iter().enumerate() {
            let cb = gpu.begin(false)?;
            unsafe { gpu.device.cmd_copy_buffer(cb, b.state_host.buf, b.state.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 32 }]) };
            gpu.barrier(cb);
            self.net.key_sfx = if self.net.pf_sg != self.net.sg { "@pf" } else { "" };
            let recorded = self.net.block_attention(gpu, cb, l, b, m as u32);
            self.net.key_sfx = "";
            gpu.end(cb)?;
            let mut best = f64::MAX;
            // `HERBERT_VK_SDPA_TRACE`: a line before and after each submission, so that a lost device says which one it was.
            let trace = std::env::var_os("HERBERT_VK_SDPA_TRACE").is_some();
            let (qt, hg) = (self.net.tuning.sdpa_qt, self.net.tuning.sdpa_hg);
            let run = recorded.and_then(|_| {
                for _ in 0..2 {
                    if trace {
                        eprintln!("[sdpa-trace] {qt}/{hg} layer {l}, {m} rows at {pos}: submitted");
                    }
                    let t0 = std::time::Instant::now();
                    gpu.submit_wait(cb)?;
                    best = best.min(t0.elapsed().as_secs_f64());
                    if trace {
                        eprintln!("[sdpa-trace] {qt}/{hg} layer {l}, {m} rows at {pos}: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
                    }
                    if total + best > cut {
                        break;
                    }
                }
                Ok(())
            });
            gpu.free(cb);
            run?;
            total += best;
            // Past `cut` already: the rest of the layers taken at the same rate (that candidate is not kept).
            if total > cut {
                return Ok(total * layers.len() as f64 / (i + 1) as f64);
            }
        }
        Ok(total)
    }

    /// `auto.sdpa`: the tensor-core prefill attention's query tiles (`sdpa.qt` 1, 2, 4) and query heads a workgroup (`sdpa.hg` 64,
    /// 8, 4, 2, 1, each then narrowed to what fits, [`tc_tile`]) timed at load on the attention alone of a block of up to 1 024
    /// rows at position `min(capacity − rows − 1, 16 384)`, per kind of layer (head width, K/V heads, sliding or not; those on
    /// `VK_NV_cooperative_matrix2` or the scalar kernel left out, and the pairs that would move a kind between kernels); the
    /// fastest pair kept unless the current one is within 1 %. Filed in the autotune's cache under the executable, the device
    /// and its driver, the configuration, the capacity, the rows and the tuning but these two keys; read back by the next loads.
    fn autotune_sdpa(&mut self) -> Result<()> {
        let started = std::time::Instant::now();
        let (c, gpu) = (self.net.c.clone(), &self.gpu);
        let t0 = self.net.tuning.clone();
        if t0.gemma_sdpa == 0 {
            return Ok(());
        }
        let m = self.text_block().min(1024);
        let pos = self.capacity.saturating_sub(m + 1).min(16384);
        let coopmat2 = gpu.coopmat2;
        let cm2 = |hd: usize, kvh: u32| t0.sdpa_cm2 != 0 && coopmat2 && kvh == 1 && (t0.sdpa_cm2_hd == 0 || t0.sdpa_cm2_hd == hd as u32);
        // The kinds of layer the tensor-core kernel serves now: (head width, K/V heads, sliding) and their layers.
        let mut kinds: Vec<((usize, u32, bool), Vec<usize>)> = Vec::new();
        for l in 0..c.num_layers {
            let k = (c.head_dim_of(l), c.kv_heads_of(l) as u32, c.sliding[l]);
            if cm2(k.0, k.1) || tc_tile(&c, &t0, gpu, k.0, k.1).is_none() {
                continue;
            }
            match kinds.iter_mut().find(|e| e.0 == k) {
                Some(e) => e.1.push(l),
                None => kinds.push((k, vec![l])),
            }
        }
        if kinds.is_empty() || pos < m {
            return Ok(());
        }
        let p = &gpu.props;
        let mut base = t0.clone();
        (base.sdpa_qt, base.sdpa_hg) = (0, 0);
        let desc = crate::vk::gemmcache::executable().map(|exe| {
            format!(
                "gemma prefill attention v1; executable {exe}; device {} · ids {:#06x}:{:#06x} · driver {:#x} · api {:#x} · pipeline cache {}; capacity {}; rows {m}; config {:?}; tuning {base:?}",
                gpu.summary(),
                p.vendor_id,
                p.device_id,
                p.driver_version,
                p.api_version,
                p.pipeline_cache_uuid.iter().map(|b| format!("{b:02x}")).collect::<String>(),
                self.capacity,
                c,
            )
        });
        let cache = self.tune_cache.clone().zip(desc);
        let pick = |tune: &[String], key: &str| tune.iter().find_map(|t| t.strip_prefix(key).and_then(|v| v.parse::<u32>().ok()));
        if let Some((path, desc)) = &cache {
            if let Some(tune) = crate::vk::tunecache::lookup(path, desc) {
                if let (Some(qt), Some(hg)) = (pick(&tune, "sdpa.qt="), pick(&tune, "sdpa.hg=")) {
                    (self.net.tuning.sdpa_qt, self.net.tuning.sdpa_hg) = (qt, hg);
                    eprintln!("[autotune] prefill attention read from {} (key {}): sdpa.qt={qt} sdpa.hg={hg}", path.display(), crate::vk::tunecache::key(desc));
                    return Ok(());
                }
            }
        }
        // Per kind and tile `(qt, bk, hg, alias)`: the time.
        let mut times: HashMap<(usize, u32, (u32, u32, bool)), f64> = HashMap::new();
        // Per kind, the fastest so far (a run past 1.3 times it is not repeated); the first candidate's kinds run once to warm.
        let mut fastest = vec![f64::MAX; kinds.len()];
        for (_, layers) in kinds.clone() {
            self.time_block_attention(&layers, m, pos, 0.0)?;
        }
        let mut totals: Vec<((u32, u32), f64)> = Vec::new();
        let current = (t0.sdpa_qt, t0.sdpa_hg);
        let mut pairs = vec![current];
        for qt in [1u32, 2, 4] {
            for hg in [64u32, 8, 4, 2, 1] {
                if !pairs.contains(&(qt, hg)) {
                    pairs.push((qt, hg));
                }
            }
        }
        for &(qt, hg) in &pairs {
            let mut t = t0.clone();
            (t.sdpa_qt, t.sdpa_hg) = (qt, hg);
            let tiles: Option<Vec<(u32, u32, bool)>> = kinds.iter().map(|((hd, kvh, _), _)| tc_tile(&c, &t, &self.gpu, *hd, *kvh)).collect();
            // A layer on the scalar kernel stays there (its scores buffer, its time not measured).
            let moves = (0..c.num_layers).any(|l| {
                let (hd, kvh) = (c.head_dim_of(l), c.kv_heads_of(l) as u32);
                !cm2(hd, kvh) && tc_tile(&c, &t0, &self.gpu, hd, kvh).is_none() && tc_tile(&c, &t, &self.gpu, hd, kvh).is_some()
            });
            let (Some(tiles), false) = (tiles, moves) else {
                continue;
            };
            let mut total = 0.0;
            for (k, tile) in tiles.into_iter().enumerate() {
                let key = (k, qt, tile);
                if !times.contains_key(&key) {
                    self.net.tuning.sdpa_qt = qt;
                    self.net.tuning.sdpa_hg = hg;
                    let layers = kinds[k].1.clone();
                    // A layer's submission cannot be cut once sent: a tile far slower than the others (qt 1, hg 1 on the Arc
                    // 140V: 13 s against 0.64 for E2B's layers at 1 087) outlasts the xe driver's 5 s job timeout on one global
                    // layer at 7 167, the device lost. Timed first on one layer at position `m`, its time there scaled to `pos`
                    // by the keys a row reads (a sliding layer's stay under its window), it is not run at `pos` past the budget.
                    let budget = self.net.tuning.prefill_budget as f64 * 1e-3;
                    let r = if budget > 0.0 && pos > m {
                        let sliding = kinds[k].0 .2;
                        let near = self.time_block_attention(&layers[..1], m, m, f64::MAX);
                        let far = near.map(|t| if sliding { t } else { t * (pos + m) as f64 / (2 * m) as f64 });
                        match far {
                            Ok(f) if f > budget => {
                                eprintln!("[autotune] prefill attention {qt}/{hg}: a layer foreseen at {:.0} ms at {pos}, past prefill.budget, not run", f * 1e3);
                                Ok(f64::MAX)
                            }
                            Ok(_) => self.time_block_attention(&layers, m, pos, fastest[k] * 1.3),
                            Err(e) => Err(e),
                        }
                    } else {
                        self.time_block_attention(&layers, m, pos, fastest[k] * 1.3)
                    };
                    (self.net.tuning.sdpa_qt, self.net.tuning.sdpa_hg) = current;
                    let r = r?;
                    fastest[k] = fastest[k].min(r);
                    times.insert(key, r);
                }
                total += times[&key];
            }
            totals.push(((qt, hg), total));
        }
        let t_cur = totals.iter().find(|e| e.0 == current).map_or(f64::MAX, |e| e.1);
        let &(best, t_best) = totals.iter().min_by(|a, b| a.1.total_cmp(&b.1)).expect("the current pair");
        let chosen = if t_best < t_cur * 0.99 { best } else { current };
        (self.net.tuning.sdpa_qt, self.net.tuning.sdpa_hg) = chosen;
        let line: String = totals.iter().map(|((qt, hg), t)| format!(" {qt}/{hg}: {:.1} ms", t * 1e3)).collect();
        eprintln!(
            "[autotune] prefill attention, a block of {m} rows at {pos} (sdpa.qt/sdpa.hg):{line} -> {}/{} ({:.1} s)",
            chosen.0,
            chosen.1,
            started.elapsed().as_secs_f64()
        );
        if let Some((path, desc)) = &cache {
            let tune = vec![format!("sdpa.qt={}", chosen.0), format!("sdpa.hg={}", chosen.1)];
            crate::vk::tunecache::store(path, desc, &tune, &format!("a block of {m} rows at {pos}:{line}"), started.elapsed().as_secs_f64());
        }
        Ok(())
    }

    /// The block sizes `autotune_block` compares: those whose buffers fit the device's budget left (`VK_EXT_memory_budget`, 2.5 % and
    /// 256 MiB of it kept free: past it WDDM pages the device's memory out, the 26B's MoE placement fills it to that), else 80 % of
    /// its memory, and the attention's limits; none when `prefill.block` is given, `prefill.auto=0`, the engine is not batched or the
    /// context is under 1 024 positions.
    fn block_candidates(&self) -> Vec<u32> {
        let t = &self.net.tuning;
        if t.prefill_auto == 0 || t.prefill_block_set || !self.batched() {
            return Vec::new();
        }
        let per_row = block_bytes_per_row(&self.net.c, t, &self.gpu, self.net.cap);
        let heap = (0..self.gpu.mem_props.memory_heap_count as usize)
            .filter(|&i| self.gpu.mem_props.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .max_by_key(|&i| self.gpu.mem_props.memory_heaps[i].size);
        let (used, room) = match (self.gpu.memory_budget(), heap) {
            (Some(b), Some(i)) => (b[i].1, b[i].0.saturating_sub(b[i].0 / 40 + (256 << 20))),
            (_, Some(i)) => (self.arena.device_bytes, (self.gpu.mem_props.memory_heaps[i].size as f64 * 0.8) as u64),
            _ => (self.arena.device_bytes, 0),
        };
        let cands: Vec<u32> = [1024u32, 2048, 4096]
            .into_iter()
            .filter(|&r| r as usize <= BLOCK_ROWS.min(self.score_rows_limit()) && used + per_row * r as u64 <= room)
            .collect();
        if cands.is_empty() || self.capacity.saturating_sub(16) < 1024 {
            return Vec::new();
        }
        cands
    }

    /// Time a prompt of a few thousand tokens at each block size of `cands`, keep the fastest (the first prompt would otherwise
    /// pay for a guess). The blocks are paced by `prefill.budget` as any prompt's: a size the pace cut is not kept, nor any larger
    /// one tried; when the smallest is cut already, it stays the ceiling and the pace sets the rows.
    fn autotune_block(&mut self, cands: &[u32]) -> Result<()> {
        if cands.is_empty() {
            return Ok(());
        }
        // A layer a submission (`prefill.split`, the SIMT GEMM's devices): the block's size barely moves the prefill there (Raphael
        // iGPU, p5: E4B 26.4–26.8 tok/s from 64 to 512 rows, E2B 104–107 from 128 to 512) and the passes took 75 s of E2B's load.
        if self.net.tuning.prefill_split > 0 {
            self.net.tuning.prefill_chunk = cands[0];
            eprintln!("[autotune] prefill.block: {} (prefill.split={}: not measured, the pace cuts it)", cands[0], self.net.tuning.prefill_split);
            return Ok(());
        }
        if let [only] = cands {
            self.net.tuning.prefill_chunk = *only;
            eprintln!("[autotune] prefill.block: {only}, the one size the device's memory leaves room for");
            return Ok(());
        }
        let measured = 3072usize.min(self.capacity.saturating_sub(16));
        let ids: Vec<u32> = (0..measured).map(|i| 1000 + (i % 5000) as u32).collect();
        let mut best = (f64::MAX, cands[0]);
        let mut line = String::new();
        // One pass of 1 024 tokens at the first candidate: the pipelines built, the time of a row measured.
        self.net.tuning.prefill_chunk = cands[0];
        self.pos = 0;
        self.paced = false;
        self.max_submit = 0.0;
        self.feed_text_blocks(&ids[..1024], false)?;
        if self.paced {
            line.push_str(&format!(" {}: cut by the pace (a submission {:.0} ms)", cands[0], self.max_submit * 1e3));
        } else {
            for &cand in cands {
                self.net.tuning.prefill_chunk = cand;
                self.paced = false;
                self.max_submit = 0.0;
                let mut t_best = f64::MAX;
                for _ in 0..2 {
                    self.pos = 0;
                    let t0 = std::time::Instant::now();
                    self.feed_text_blocks(&ids, false)?;
                    t_best = t_best.min(t0.elapsed().as_secs_f64());
                }
                if self.paced {
                    line.push_str(&format!(" {cand}: cut by the pace"));
                    break;
                }
                line.push_str(&format!(" {cand}: {:.1} ms", t_best * 1e3));
                // Ties go to the smaller block (less memory in flight, the first row sooner).
                if t_best < best.0 * 0.99 {
                    best = (t_best, cand);
                }
            }
        }
        self.pos = 0;
        self.net.tuning.prefill_chunk = best.1;
        eprintln!("[autotune] prefill.block over {measured} tokens, submissions within {} ms:{line} -> {}", self.net.tuning.prefill_budget, best.1);
        Ok(())
    }

    /// The prefill GEMM of each projection shape, measured at load on the model's own weights and the block's buffers (`gemm.auto`).
    /// Per class of block ([`Tuning::rows_class`]: with `small`, 128 and 512 rows; `large`, the rows of the large blocks), each
    /// shape `(K, N)` is timed with the int8 tiles of `gemm_q4_khr` / `gemm_u8_khr` that take it on this device (the int8
    /// matrices the driver lists), the workgroup-scope u8 GEMM where the device has `VK_NV_cooperative_matrix2`, and the 16-bit
    /// GEMM when its weights are on the device; the fastest goes to [`Tuning::gemm_pick`]. Every tile runs on the two heaviest
    /// shapes; the others take the three best there and the default. The 16-bit GEMM is kept unless an int8 kernel beats it by more than 2 % (its
    /// error is the smaller one). Skipped when a `gemm.s8*` key is given, with `gemm.auto=0`, or without int8 prefill.
    fn autotune_gemm(&mut self, small: bool, large: Option<u32>) -> Result<()> {
        let base = self.net.tuning.clone();
        if base.gemm_auto == 0 || base.gemm_s8_set || !self.batched() || !base.int8_prefill(self.gpu.int8_mm()) || self.gpu.int8_tile.is_none() {
            return Ok(());
        }
        let base = Tuning { gemm_pick: Vec::new(), ..base };
        let kept = self.net.tuning.gemm_pick.clone();
        let started = std::time::Instant::now();
        self.ensure_batch()?;
        let c = self.net.c.clone();
        let (h, ple, nl) = (c.hidden_size, c.ple_dim, c.num_layers);
        // The shapes of a block's projections: a weight of each, and how many times a block runs it.
        let mut shapes: Vec<(usize, usize, Buffer, u32)> = Vec::new();
        let mut add = |k: usize, n: usize, w: Buffer| match shapes.iter_mut().find(|s| s.0 == k && s.1 == n) {
            Some(s) => s.3 += 1,
            None => shapes.push((k, n, w, 1)),
        };
        if ple > 0 {
            add(h, nl * ple, self.net.ple_model_proj);
        }
        for l in 0..nl {
            let qw = c.num_heads * c.head_dim_of(l);
            let lw = &self.net.layers[l];
            let inter = c.inter_of(l);
            add(h, c.qkv_width_of(l), lw.qkv);
            add(qw, h, lw.o);
            add(h, 2 * inter, lw.gate_up);
            add(inter, h, lw.down);
            if ple > 0 {
                add(h, ple, lw.ple_gate);
                add(ple, h, lw.ple_proj);
            }
        }
        let mut cands: Vec<u32> = crate::vk::engine::gemm_tiles(&self.gpu);
        if self.gpu.coopmat2 && base.weights_q8 == 2 {
            cands.push(1);
        }
        if self.net.f16_kept {
            cands.push(0);
        }
        let held = block_rows(base.prefill_block) as u32;
        let mut classes = Vec::new();
        if small && base.gemm_s8_small != 0 {
            classes.push((0u8, 128.min(held)));
            if held >= 512 {
                classes.push((1, 512));
            }
        }
        if let Some(m) = large.filter(|&m| m >= 1024 && m <= held) {
            classes.push((if m >= 2048 { 3 } else { 2 }, m));
        }
        if classes.is_empty() {
            return Ok(());
        }
        // The picks of the classes measured now replace theirs.
        let mut picks: Vec<(u32, u32, u8, u32)> = kept.iter().copied().filter(|p| !classes.iter().any(|c| c.0 == p.2)).collect();
        // `--gemm-cache`: the picks of a load that measured the same thing (`vk::gemmcache`).
        let cached = self.gemm_cache.clone().and_then(|path| {
            let Some(exe) = gemmcache::executable() else {
                eprintln!("[gemmcache] the executable could not be read: the cache is not used");
                return None;
            };
            let p = &self.gpu.props;
            let shapes_kn: Vec<(usize, usize, u32)> = shapes.iter().map(|s| (s.0, s.1, s.3)).collect();
            let desc = format!(
                "gemm.auto cache format 1; executable {exe}; device {} · ids {:#06x}:{:#06x} · driver {:#x} · api {:#x} · pipeline cache {}; f16 kept {}; shapes (K, N, count) {shapes_kn:?}; classes (class, rows) {classes:?}; candidates {cands:?}; tuning {base:?}",
                self.gpu.summary(),
                p.vendor_id,
                p.device_id,
                p.driver_version,
                p.api_version,
                p.pipeline_cache_uuid.iter().map(|b| format!("{b:02x}")).collect::<String>(),
                self.net.f16_kept,
            );
            Some((path, desc))
        });
        if let Some((path, desc)) = &cached {
            if let Some(read) = gemmcache::lookup(path, desc) {
                let line: String = read.iter().map(|&(k, n, class, pick)| format!(" {k}x{n}/{class}: {}", if pick == 0 { "f16".to_string() } else { pick.to_string() })).collect();
                eprintln!("[autotune] gemm read from {} (key {}), not measured:{line}", path.display(), gemmcache::key(desc));
                picks.extend(read);
                self.net.tuning = base;
                self.net.tuning.gemm_pick = picks;
                return Ok(());
            }
        }
        let measured_from = picks.len();
        for &(class, m) in &classes {
            let large = class >= 2;
            // Seconds per GEMM, by shape and candidate; `None` where the candidate does not take the shape.
            let mut secs: Vec<Vec<Option<f64>>> = vec![vec![None; cands.len()]; shapes.len()];
            for (si, &(k, n, w, _)) in shapes.iter().enumerate() {
                for (ci, &cand) in cands.iter().enumerate() {
                    let mut t = base.clone();
                    t.take_pick(large, cand);
                    let kind = self.net.gemm_kind(&t, &self.gpu, w.buf, k as u32, n as u32, m);
                    let ok = match cand {
                        0 => kind == GEMM_WIDE,
                        1 => kind == GEMM_U8,
                        _ => kind == GEMM_U8K || kind == GEMM_Q4,
                    };
                    if ok {
                        secs[si][ci] = Some(f64::MAX);
                    }
                }
            }
            // First every candidate on the two shapes that weigh most in a block (K·N times the count); the other shapes then
            // take the three int8 candidates closest to the best there, the default tile and the 16-bit GEMM (fewer pipelines).
            let default = if large { base.gemm_s8_k } else { base.gemm_s8_ksmall };
            let mut order: Vec<usize> = (0..shapes.len()).collect();
            order.sort_by_key(|&si| std::cmp::Reverse(shapes[si].0 * shapes[si].1 * shapes[si].3 as usize));
            let (heavy, rest) = order.split_at(2.min(order.len()));
            self.measure_gemms(&base, large, m, &shapes, &cands, heavy, &mut secs)?;
            // Each int8 candidate's mean time relative to the best on the heavy shapes it takes.
            let mut rank: Vec<(f64, usize)> = Vec::new();
            for (ci, &cand) in cands.iter().enumerate() {
                if cand == 0 {
                    continue;
                }
                let rel: Vec<f64> = heavy
                    .iter()
                    .filter_map(|&si| {
                        let best = secs[si].iter().flatten().fold(f64::MAX, |a, &b| a.min(b));
                        secs[si][ci].map(|s| s / best)
                    })
                    .collect();
                if !rel.is_empty() {
                    rank.push((rel.iter().sum::<f64>() / rel.len() as f64, ci));
                }
            }
            rank.sort_by(|a, b| a.0.total_cmp(&b.0));
            let keep: Vec<usize> = rank.iter().take(3).map(|r| r.1).collect();
            for &si in rest {
                for (ci, &cand) in cands.iter().enumerate() {
                    if cand != 0 && cand != default && !keep.contains(&ci) {
                        secs[si][ci] = None;
                    }
                }
            }
            self.measure_gemms(&base, large, m, &shapes, &cands, rest, &mut secs)?;
            self.net.tuning = base.clone();
            let (mut chosen, mut before) = (0.0, 0.0);
            let mut line = String::new();
            // The 16-bit GEMM within 2 % of the best int8 is kept (the smaller error); an int8 tile replaces what the defaults run
            // only when faster by more than `gemm.automargin` percent: a block of the defaults ran 1 % faster on the 4080 than the
            // tiles picked 0.6 % ahead each on its own.
            let margin = 1.0 - base.gemm_auto_margin as f64 / 100.0;
            for (si, &(k, n, _, count)) in shapes.iter().enumerate() {
                let int8 = cands.iter().enumerate().filter(|&(_, &c)| c != 0).filter_map(|(ci, &c)| secs[si][ci].map(|s| (s, c))).min_by(|a, b| a.0.total_cmp(&b.0));
                let wide = cands.iter().position(|&c| c == 0).and_then(|ci| secs[si][ci]);
                let Some((s8, c8)) = int8 else { continue };
                // What the defaults run: their tile where it takes the shape, the workgroup-scope kernel, the 16-bit GEMM otherwise.
                let at = |c: u32| cands.iter().position(|&x| x == c).and_then(|ci| secs[si][ci]);
                let (sd, pd) = match (at(default), at(1), wide) {
                    (Some(s), _, _) => (s, default),
                    (None, Some(s), _) => (s, 1),
                    (None, None, Some(s)) => (s, 0),
                    _ => (s8, c8),
                };
                let (s, pick) = match wide {
                    Some(sw) if sw <= s8 * 1.02 => (sw, 0),
                    _ => (s8, c8),
                };
                let (s, pick) = if pick == 0 || s < sd * margin { (s, pick) } else { (sd, pd) };
                picks.push((k as u32, n as u32, class, pick));
                chosen += s * count as f64;
                before += sd * count as f64;
                // `K×N: kept (best int8 tile and ms / defaults ms / f16 ms)`.
                line.push_str(&format!(" {k}x{n}: {} ({c8} {:.3} / default {:.3}", if pick == 0 { "f16".to_string() } else { pick.to_string() }, s8 * 1e3, sd * 1e3));
                if let Some(sw) = wide {
                    line.push_str(&format!(" / f16 {:.3}", sw * 1e3));
                }
                line.push_str(" ms)");
            }
            eprintln!(
                "[autotune] gemm, blocks of {m} rows:{line}; the block's GEMMs {:.2} ms, {:.2} ms with gemm.s8k{}={default}",
                chosen * 1e3,
                before * 1e3,
                if large { "" } else { "small" }
            );
        }
        let measured_s = started.elapsed().as_secs_f64();
        eprintln!("[autotune] gemm measured in {measured_s:.1} s");
        if let Some((path, desc)) = &cached {
            gemmcache::store(path, desc, &picks[measured_from..].to_vec(), measured_s);
        }
        self.net.tuning = base;
        self.net.tuning.gemm_pick = picks;
        Ok(())
    }

    /// Time the candidates of `secs` (`Some`) on the shapes `which`: the repetitions per submission set so that one lasts about
    /// 2 ms (that round also builds the pipelines), then two rounds over every candidate, the best of each into `secs`.
    #[allow(clippy::too_many_arguments)]
    fn measure_gemms(&mut self, base: &Tuning, large: bool, m: u32, shapes: &[(usize, usize, Buffer, u32)], cands: &[u32], which: &[usize], secs: &mut [Vec<Option<f64>>]) -> Result<()> {
        let mut reps = vec![1u32; shapes.len()];
        for round in 0..3 {
            for (ci, &cand) in cands.iter().enumerate() {
                self.net.tuning = base.clone();
                self.net.tuning.take_pick(large, cand);
                for &si in which {
                    let Some(best) = secs[si][ci] else { continue };
                    let (k, n, w, _) = shapes[si];
                    let s = self.time_gemm(m, k, n, w, reps[si])?;
                    if round == 0 {
                        reps[si] = reps[si].max(((0.002 / s.max(1e-7)).ceil() as u32).clamp(1, 32));
                    } else {
                        secs[si][ci] = Some(best.min(s));
                    }
                }
            }
        }
        self.net.tuning = base.clone();
        Ok(())
    }

    /// Seconds one prefill GEMM `(k, n)` of `w` takes on `m` rows of the block's buffers, under the current tuning: `reps` of them
    /// in one submission, timed by the host.
    fn time_gemm(&mut self, m: u32, k: usize, n: usize, w: Buffer, reps: u32) -> Result<f64> {
        let b = self.batch.as_ref().expect("batch");
        let (st_host, st, x, y) = (b.state_host, b.state, b.hb, b.gu);
        // SAFETY: the mapped coherent state of the block; the GPU is idle.
        unsafe {
            let p = st_host.ptr as *mut u32;
            for (i, v) in [0, 0, 0, m, 0].into_iter().enumerate() {
                p.add(i).write_volatile(v);
            }
        }
        let gpu = &self.gpu;
        let cb = gpu.begin(true)?;
        unsafe { gpu.device.cmd_copy_buffer(cb, st_host.buf, st.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 32 }]) };
        gpu.barrier(cb);
        let net = &mut self.net;
        net.key_sfx = if net.pf_sg != net.sg { "@pf" } else { "" };
        let mut record = || -> Result<()> {
            for _ in 0..reps {
                net.gemm(gpu, cb, st, w, x, y, k, n, m)?;
                gpu.barrier(cb);
            }
            Ok(())
        };
        let recorded = record();
        net.key_sfx = "";
        gpu.end(cb)?;
        let t0 = std::time::Instant::now();
        let run = recorded.and_then(|_| gpu.submit_wait(cb));
        let s = t0.elapsed().as_secs_f64();
        gpu.free(cb);
        run?;
        Ok(s / reps as f64)
    }

    /// Rows of the next text block: `max`, or fewer so that the block's submission stays within `prefill.budget` milliseconds (a
    /// driver ends a submission that runs too long, the process with it: 5 s on Intel's `xe`). The time of a row is measured on
    /// the blocks already run, as a line in the position (the attention's share grows with it): the last block's time at its
    /// middle row, and the slope from the block before; the next block's rows `n` are the most whose rows, each at its own
    /// position, add up to the budget. Before any block is measured, 128 rows.
    pub(super) fn paced_rows(&mut self, max: usize) -> usize {
        let budget = self.net.tuning.prefill_budget as f64 * 1e-3;
        if budget <= 0.0 {
            return max;
        }
        let Some(p) = self.pace else { return max.min(128) };
        let rows = p.rows(self.pos, budget, max);
        // The blocks start on the attention's query tiles (`block_align`, past 16 rows with `sdpa.qt=2`).
        let a = self.block_align();
        let rows = if rows >= a { rows - rows % a } else { rows };
        if rows < max {
            self.paced = true;
        }
        rows
    }

    /// One line on stderr before a block is submitted: its position, its rows and the time the pace foresees, so that a
    /// submission that never ends (a lost device) says where it was.
    pub(super) fn log_block(&self, what: &str, n: usize) {
        match self.pace {
            Some(p) => eprintln!("[{what}] block at {}: {n} rows, {:.0} ms foreseen", self.pos, p.block_secs(self.pos, n) * 1e3),
            None => eprintln!("[{what}] block at {}: {n} rows, nothing foreseen (no pace)", self.pos),
        }
    }

    /// Rows of [`GemmaEngine::keep_warm`]'s block at the current position: `want`, or 0 when the pace foretells that they would
    /// take more than half the prefill budget there (a submission the size of a prompt's block, which an idle step must not be).
    pub(super) fn keep_warm_rows(&self, want: usize) -> usize {
        let budget = self.net.tuning.prefill_budget as f64 * 1e-3;
        match self.pace {
            Some(p) if budget > 0.0 && p.row_secs(self.pos) * want as f64 > budget / 2.0 => 0,
            _ => want,
        }
    }

    /// Take a block's measured submission (`secs` for `m` rows from position `pos0`) into the pace (blocks of 16 rows and more).
    fn take_pace(&mut self, m: usize, pos0: usize, secs: f64) {
        if m < 16 {
            return;
        }
        let (r, at) = (secs / m as f64, pos0 as f64 + m as f64 / 2.0);
        self.pace = Some(match self.pace {
            None => Pace { r, at, slope: 0.0, r_min: r, far: None },
            // Further on: the slope between the two blocks; back at an earlier position (a new conversation), the slope kept.
            Some(p) => Pace { r, at, slope: if at > p.at + 32.0 { ((r - p.r) / (at - p.at)).max(0.0) } else { p.slope }, r_min: p.r_min.min(r), far: p.far },
        });
    }

    fn ensure_batch(&mut self) -> Result<()> {
        if self.batch.is_some() {
            return Ok(());
        }
        let limit = self.score_rows_limit();
        if self.net.tuning.prefill_block as usize > limit {
            let rows = limit.max(64) as u32;
            eprintln!("[prefill] block {} -> {rows} rows: the attention scores of {} positions would pass maxStorageBufferRange", self.net.tuning.prefill_block, self.net.cap);
            self.net.tuning.prefill_block = rows;
            self.net.tuning.prefill_chunk = self.net.tuning.prefill_chunk.min(rows);
        }
        let (c, gpu) = (self.net.c.clone(), &self.gpu);
        let (h, ple, nl, n) = (c.hidden_size, c.ple_dim, c.num_layers, block_rows(self.net.tuning.prefill_block));
        let max_hd = c.head_dim.max(c.global_head_dim);
        let max_inter = (0..nl).map(|l| c.inter_of(l)).max().unwrap_or(0);
        let qkv_w = c.max_qkv_width();
        let q_w = c.num_heads * max_hd;
        // The attention's scores are only read by the SIMT kernel, the fallback of the tensor-core one.
        let t = &self.net.tuning;
        let need_scores = !(tc_attention_fits(&c, t, gpu, c.head_dim) && tc_attention_fits(&c, t, gpu, c.global_head_dim));
        let a = &mut self.arena;
        let mk = |a: &mut Arena, per_row: usize| -> Result<Buffer> { a.alloc(gpu, (n * per_row * 2) as u64, Place::Device) };
        if std::env::var("HERBERT_Q4R_XASW").as_deref() == Ok("1") && self.net.x_asw.is_none() {
            self.net.x_asw = Some(mk(a, h.max(max_inter).max(q_w))?);
        }
        let b = Batch {
            state_host: a.alloc(gpu, 32, Place::Host)?,
            state: a.alloc(gpu, 32, Place::Device)?,
            tokens_host: a.alloc(gpu, (n * 4) as u64, Place::Host)?,
            tokens: a.alloc(gpu, (n * 4) as u64, Place::Device)?,
            ple_host: a.alloc(gpu, (n * nl * ple * 2) as u64, Place::Host)?,
            ple_raw: mk(a, nl * ple)?,
            x: mk(a, h)?,
            xn: mk(a, h)?,
            qkv: mk(a, qkv_w)?,
            q: mk(a, q_w)?,
            attn: mk(a, q_w)?,
            o_out: mk(a, h)?,
            gu: mk(a, 2 * max_inter)?,
            hb: mk(a, max_inter)?,
            pg: mk(a, ple)?,
            ph: mk(a, ple)?,
            ple_proj: mk(a, nl * ple)?,
            ple_in: mk(a, nl * ple)?,
            o32: a.alloc(gpu, if gpu.coopmat2 && self.net.tuning.sdpa_cm2 != 0 && self.net.tuning.sdpa_cm2_x & 512 != 0 { (n * q_w * 4) as u64 } else { 16 }, Place::Device)?,
            scores: a.alloc(gpu, if need_scores { (n * c.num_heads * self.net.cap * 4) as u64 } else { 16 }, Place::Device)?,
            att_p: a.alloc(gpu, if t.sdpa_g != 0 { (n * c.num_heads * self.net.cap * 2) as u64 } else { 16 }, Place::Device)?,
            att_c: a.alloc(gpu, if t.sdpa_g != 0 { (n * c.num_heads * (self.net.cap / 16) * 4) as u64 } else { 16 }, Place::Device)?,
            att_l: a.alloc(gpu, if t.sdpa_g != 0 { (n * c.num_heads * 4) as u64 } else { 16 }, Place::Device)?,
            held: n as u32,
            moe: match c.moe {
                Some(mc) => {
                    let (e, kk, mi) = (mc.num_experts, mc.top_k, mc.inter);
                    Some(MoeBatch {
                        stride: n as u32,
                        h1: mk(a, h)?,
                        xr: mk(a, h)?,
                        scores: mk(a, e)?,
                        route: a.alloc(gpu, (n * 2 * kk * 4) as u64, Place::Device)?,
                        lists: a.alloc(gpu, ((e + e * n) * 4) as u64, Place::Device)?,
                        egu: mk(a, kk * 2 * mi)?,
                        ey: mk(a, kk * h)?,
                        segs: a.alloc(gpu, ((3 * e + 2 * n * kk) * 4) as u64, Place::Device)?,
                        pos: a.alloc(gpu, (n * kk * 4) as u64, Place::Device)?,
                        xp: mk(a, kk * h)?,
                        hp: mk(a, kk * mi)?,
                        xq: a.alloc(gpu, (n * kk * h) as u64, Place::Device)?,
                        xs: a.alloc(gpu, ((n * kk * 8).max((n * kk).next_multiple_of(16) * (h / 32) * 4)) as u64, Place::Device)?,
                    })
                }
                None => None,
            },
        };
        if self.net.tuning.gemm_s8 != 0 && self.gpu.int8_mm() {
            let max_k = c.hidden_size.max(max_inter).max(q_w);
            // `gemm.tuile` by tiles of activations: whole tiles of rows, 128 at most.
            let pad = if self.net.tuning.gemm_tuiles.is_empty() { 0 } else { 128 };
            self.net.s8_x = Some(q4_scratch(&mut self.arena, &self.gpu, n + pad, max_k)?);
        }
        // `HERBERT_VK_MOE_TRACE`: the block's routes, `[layers][rows][2 · top_k]` words.
        if let (Some((_, blk)), Some(mc)) = (self.net.moe_trace.as_mut(), c.moe) {
            *blk = Some(self.arena.alloc(&self.gpu, (c.num_layers * n * 2 * mc.top_k * 4) as u64, Place::Host)?);
        }
        // `gemm.coopq4rt`: the 16-bit copies of the projections laid out once for `gemm.coopq4r` (blocks of its tile's columns and
        // steps of 16), in place through a scratch of the largest.
        let t = &self.net.tuning;
        if t.gemm_coopq4_r != 0 && t.gemm_coopq4_rf != 0 && t.gemm_coopq4_rt != 0 && self.net.f16_kept && !self.net.w_tiled {
            let r = t.gemm_coopq4_r;
            let bn = (r / 100 % 10) * (r % 10) * 16;
            let (h, ple, nl) = (c.hidden_size, c.ple_dim, c.num_layers);
            let mut mats: Vec<(Buffer, usize, usize)> = Vec::new();
            if ple > 0 {
                mats.push((self.net.ple_model_proj, h, nl * ple));
            }
            for l in 0..nl {
                let hd = c.head_dim_of(l);
                let (qw, kw) = (c.num_heads * hd, c.kv_heads_of(l) * hd);
                let own = c.kv_source(l) == l;
                let width = if own && c.k_eq_v_of(l) { qw + kw } else if own { qw + 2 * kw } else { qw };
                let lw = &self.net.layers[l];
                mats.push((lw.qkv, h, width));
                mats.push((lw.o, qw, h));
                mats.push((lw.gate_up, h, 2 * c.inter_of(l)));
                mats.push((lw.down, c.inter_of(l), h));
                if ple > 0 {
                    mats.push((lw.ple_gate, h, ple));
                    mats.push((lw.ple_proj, ple, h));
                }
            }
            let mats: Vec<_> = mats.into_iter().filter(|&(w, kd, nn)| nn % bn as usize == 0 && kd % 16 == 0 && w.size >= (kd * nn * 2) as u64).collect();
            let biggest = mats.iter().map(|&(_, kd, nn)| kd * nn * 2).max().unwrap_or(16) as u64;
            let tmp = self.arena.alloc(&self.gpu, biggest, Place::Device)?;
            let sg = self.net.sg;
            let mut pipes: std::collections::HashMap<(usize, usize), Pipeline> = std::collections::HashMap::new();
            for &(w, kd, nn) in &mats {
                if !pipes.contains_key(&(kd, nn)) {
                    pipes.insert((kd, nn), Pipeline::new(&self.gpu, &pf::retile16(nn as u32, kd as u32, bn, sg))?);
                }
                let p = &pipes[&(kd, nn)];
                let bytes = (kd * nn * 2) as u64;
                let gpu = &self.gpu;
                gpu.run_once(|cb| {
                    unsafe { gpu.device.cmd_copy_buffer(cb, w.buf, tmp.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: bytes }]) };
                    gpu.barrier(cb);
                    p.dispatch(gpu, cb, &[Range::part(tmp, 0, bytes), Range::part(w, 0, bytes)], (nn * kd / 8).div_ceil(256) as u32);
                })?;
            }
            for (_, p) in pipes {
                p.destroy(&self.gpu);
            }
            self.net.w_tiled = true;
            eprintln!("[load] {} 16-bit projections laid out by blocks of {bn} columns for gemm.coopq4r", mats.len());
        }
        self.batch = Some(b);
        eprintln!("[memory] the block's buffers for {n} rows allocated: usage / budget {}", self.gpu.budget_line());
        Ok(())
    }

    /// Append a block of rows: `items[r] = (token word, token whose per-layer
    /// row the row takes)`; a token word `IMAGE_FLAG | i` is row `i` of the
    /// image buffer. `bidirectional`: the sliding layers show every row of the
    /// block to every other (an image group). With `head`, the logits of the
    /// last row.
    pub(super) fn run_block(&mut self, items: &[(u32, u32)], bidirectional: bool, head: bool) -> Result<()> {
        let m = items.len();
        if m == 0 {
            return Ok(());
        }
        let t_start = std::time::Instant::now();
        let rows = block_rows(self.net.tuning.prefill_block);
        if m > rows {
            return Err(HerbertError::Backend(format!("a block of {m} rows: at most {rows}")));
        }
        if self.pos + m > self.capacity {
            return Err(HerbertError::Backend(format!("the conversation reached the {} reserved positions", self.capacity)));
        }
        self.fence(self.pos + m);
        self.ensure_batch()?;
        let c = self.net.c.clone();
        let (h, nl) = (c.hidden_size, c.num_layers);
        let width = nl * c.ple_dim;
        let b = self.batch.as_ref().expect("batch");
        let pos0 = self.pos;
        // SAFETY: mapped coherent host buffers sized for `block_rows` rows; the GPU is idle.
        unsafe {
            let st = b.state_host.ptr as *mut u32;
            st.write_volatile(0);
            st.add(1).write_volatile(pos0 as u32);
            st.add(2).write_volatile(0);
            st.add(3).write_volatile(m as u32);
            st.add(4).write_volatile(if bidirectional { (pos0 + m) as u32 } else { 0 });
            let tk = b.tokens_host.ptr as *mut u32;
            for (r, &(word, ple_token)) in items.iter().enumerate() {
                tk.add(r).write_volatile(word);
                if width > 0 {
                    let row = self.ck.row("embed_tokens_per_layer.weight", ple_token as usize, width)?;
                    std::ptr::copy_nonoverlapping(row.as_ptr(), b.ple_host.ptr.add(r * width * 2), row.len());
                }
            }
        }
        let score = if self.score_on { self.score.as_ref() } else { None };
        let t_gathered = t_start.elapsed();
        let gpu = &self.gpu;
        let mut cb = gpu.begin(true)?;
        unsafe {
            let copy = |src: Buffer, dst: Buffer, size: u64| {
                gpu.device.cmd_copy_buffer(cb, src.buf, dst.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size }]);
            };
            copy(b.state_host, b.state, 32);
            copy(b.tokens_host, b.tokens, (m * 4) as u64);
            if width > 0 {
                copy(b.ple_host, b.ple_raw, (m * width * 2) as u64);
            }
            if let Some(sc) = score {
                copy(sc.target_host, sc.target, (m * 4) as u64);
            }
        }
        gpu.barrier(cb);
        let dbg = self.dbg.as_ref().map(|(d, _)| *d);
        let net = &mut self.net;
        let mm = m as u32;
        let copy_last = |cb: vk::CommandBuffer, src: Buffer, dst: Buffer, at: u64| unsafe {
            gpu.device.cmd_copy_buffer(cb, src.buf, dst.buf, &[vk::BufferCopy { src_offset: ((m - 1) * h * 2) as u64, dst_offset: at, size: (h * 2) as u64 }]);
        };
        if let Some(p) = net.prof.as_mut() {
            unsafe {
                gpu.device.cmd_reset_query_pool(cb, p.pool, 0, 4096);
                gpu.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, p.pool, 0);
            }
            p.pf_names.clear();
            p.pf_on = true;
        }
        net.key_sfx = if net.pf_sg != net.sg { "@pf" } else { "" };
        // `prefill.shared`: the last num_kv_shared_layers layers (E2B 20 of 35, E4B 18 of 42) read an earlier layer's K/V and
        // write no cache: a block's rows go through the layers before them only, and when the head follows, the prompt's last
        // row goes through them alone (moved to row 0, the state at one row) before it, as MLX's lazy prefill computes and
        // herbert-metal-q4 8cd4385 does. Every row through every layer for the perplexity's scores and HERBERT_VK_DUMP.
        let upto = if c.num_kv_shared_layers > 0 && score.is_none() && dbg.is_none() && net.tuning.prefill_shared != 0 { c.first_shared() } else { nl };
        let ple_row = (nl * c.ple_dim * 2) as u64;
        // `prefill.split`: a submission every that many layers (0: the block in one). The amdgpu driver ends a submission past its
        // timeout and loses the device with it; the segments before the last are waited on here, the last one below. The pace
        // (`prefill.budget`) takes the longest submission.
        let split = net.tuning.prefill_split as usize;
        let mut longest = 0.0f64;
        let mut record = || -> Result<()> {
            net.block_pre(gpu, cb, b, mm)?;
            if let Some(d) = dbg {
                copy_last(cb, b.x, d, 0);
            }
            for l in 0..upto {
                if split > 0 && l > 0 && l % split == 0 {
                    gpu.end(cb)?;
                    let t0 = std::time::Instant::now();
                    let run = gpu.submit_wait(cb);
                    longest = longest.max(t0.elapsed().as_secs_f64());
                    // The next segment's buffer before the error, if any, goes up: the caller ends and frees `cb` either way.
                    let next = gpu.begin(true)?;
                    gpu.free(std::mem::replace(&mut cb, next));
                    gpu.barrier(cb);
                    run?;
                }
                net.block_layer(gpu, cb, l, b, mm)?;
                if let Some(d) = dbg {
                    copy_last(cb, b.x, d, ((l + 1) * h * 2) as u64);
                }
            }
            if upto == nl {
                copy_last(cb, b.x, self.x_head, 0);
            } else if head {
                // The last row's hidden state, its normed copy (the previous layer's last kernel norms it for the next) and
                // its per-layer inputs into row 0; the state at one row, from the last row's position.
                gpu.barrier(cb);
                let last = (m - 1) as u64;
                let state = [0u32, (pos0 + m - 1) as u32, 0, 1, 0];
                unsafe {
                    for (buf, row) in [(b.x, (h * 2) as u64), (b.xn, (h * 2) as u64), (b.ple_in, ple_row)] {
                        if row > 0 && last > 0 {
                            gpu.device.cmd_copy_buffer(cb, buf.buf, buf.buf, &[vk::BufferCopy { src_offset: last * row, dst_offset: 0, size: row }]);
                        }
                    }
                    gpu.device.cmd_update_buffer(cb, b.state.buf, 0, crate::core::bf16::as_bytes(&state));
                }
                gpu.barrier(cb);
                for l in upto..nl {
                    net.block_layer(gpu, cb, l, b, 1)?;
                }
                gpu.barrier(cb);
                unsafe { gpu.device.cmd_copy_buffer(cb, b.x.buf, self.x_head.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: (h * 2) as u64 }]) };
            }
            if let Some(sc) = score {
                // The head over every row: the final norm, the tied embedding (its Q4 or int8 copy when there is one), and the
                // soft cap with the log-sum-exp per row.
                let (fnorm, embed, vocab, cap_soft) = (net.final_norm, net.embed, net.c.vocab_size, net.c.softcap);
                if !net.embed_split.is_empty() && net.wide_for(gpu, embed.buf, h as u32, vocab as u32, mm) {
                    return Err(HerbertError::Backend("the scoring head reads the 16-bit embedding, cut into buffers here: it needs its Q4 or int8 copy".into()));
                }
                net.rows_norm(gpu, cb, b.state, b.x, fnorm, b.xn, mm)?;
                net.gemm(gpu, cb, b.state, embed, b.xn, sc.logits, h, vocab, mm)?;
                let sg = net.pf_sg;
                net.run(gpu, cb, format!("nll_{vocab}"), || gk::nll_rows(vocab as u32, cap_soft, sg), &[whole(sc.logits), whole(sc.target), whole(sc.out)], mm)?;
                gpu.barrier(cb);
                unsafe { gpu.device.cmd_copy_buffer(cb, sc.out.buf, sc.out_host.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: (m * 8) as u64 }]) };
            }
            Ok(())
        };
        let recorded = record();
        self.net.key_sfx = "";
        if let Some(p) = self.net.prof.as_mut() {
            p.pf_on = false;
        }
        if head || dbg.is_some() || score.is_some() {
            gpu.barrier_to_host(cb);
        }
        gpu.end(cb)?;
        let t_recorded = t_start.elapsed();
        let run = recorded.and_then(|_| if head { gpu.submit(&[cb, self.cb_head], true) } else { gpu.submit_wait(cb) });
        let submitted = (t_start.elapsed() - t_recorded).as_secs_f64().max(longest);
        gpu.free(cb);
        run?;
        self.max_submit = self.max_submit.max(submitted);
        self.take_pace(m, pos0, submitted);
        if self.moe_trace_file.is_some() {
            self.trace_block(m, pos0)?;
        }
        if let Some(p) = self.net.prof.as_mut() {
            let n = p.pf_names.len() + 1;
            let mut t = vec![0u64; n];
            unsafe { self.gpu.device.get_query_pool_results(p.pool, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }
                .map_err(|e| HerbertError::Backend(format!("get_query_pool_results: {e}")))?;
            let mut each: Vec<(String, f64, usize)> = Vec::new();
            for (i, name) in p.pf_names.iter().enumerate() {
                let dt = self.gpu.stamp_seconds(t[i], t[i + 1]);
                let e = p.pf_total.entry(name.clone()).or_default();
                e.0 += dt;
                e.1 += 1;
                match each.iter_mut().find(|k| k.0 == *name) {
                    Some(k) => {
                        k.1 += dt;
                        k.2 += 1;
                    }
                    None => each.push((name.clone(), dt, 1)),
                }
            }
            p.pf_each.retain(|b| b.0 != m);
            p.pf_each.push((m, each));
            p.pf_blocks += 1;
            p.pf_rows += m;
            let t_done = t_start.elapsed();
            eprintln!(
                "[profile host] block of {m} rows: rows gathered {:.2} ms, recorded {:.2} ms, submitted and waited {:.2} ms",
                t_gathered.as_secs_f64() * 1e3,
                (t_recorded - t_gathered).as_secs_f64() * 1e3,
                (t_done - t_recorded).as_secs_f64() * 1e3
            );
        }
        self.pos += m;
        if head {
            self.read_head();
        }
        Ok(())
    }

    /// The perplexity's terms of `ids` from position 0, one block: per row `r < len − 1`, `(−log p(ids[r + 1] | ids[..=r]), whether
    /// ids[r + 1] is the argmax)`. The cache is overwritten from position 0.
    pub fn score_block(&mut self, ids: &[u32]) -> Result<Vec<(f32, bool)>> {
        let m = ids.len();
        if !self.batched() || m < 2 || m > self.text_block() {
            return Err(HerbertError::Backend(format!("score_block: {m} tokens, a block holds 2 to {} (prefill.block > 1)", self.text_block())));
        }
        self.ensure_batch()?;
        if self.score.is_none() {
            let held = block_rows(self.net.tuning.prefill_block) as u64;
            let vocab = self.net.c.vocab_size as u64;
            let (gpu, a) = (&self.gpu, &mut self.arena);
            self.score = Some(Score {
                target_host: a.alloc(gpu, held * 4, Place::Host)?,
                target: a.alloc(gpu, held * 4, Place::Device)?,
                logits: a.alloc(gpu, held * vocab * 2, Place::Device)?,
                out: a.alloc(gpu, held * 8, Place::Device)?,
                out_host: a.alloc(gpu, held * 8, Place::Host)?,
            });
        }
        let sc = self.score.as_ref().expect("score");
        // SAFETY: mapped coherent host buffer of `held` words; the GPU is idle.
        unsafe {
            let tp = sc.target_host.ptr as *mut u32;
            for r in 0..m {
                tp.add(r).write_volatile(if r + 1 < m { ids[r + 1] } else { 0 });
            }
        }
        self.pos = 0;
        let items: Vec<(u32, u32)> = ids.iter().map(|&t| (t, t)).collect();
        self.score_on = true;
        let run = self.run_block(&items, false, false);
        self.score_on = false;
        run?;
        let sc = self.score.as_ref().expect("score");
        // SAFETY: the block's copy wrote `2m` f32 before the fence.
        let v = unsafe { std::slice::from_raw_parts(sc.out_host.ptr as *const f32, 2 * m) };
        Ok((0..m - 1).map(|r| (v[2 * r], v[2 * r + 1] > 0.5)).collect())
    }

    /// Build the prefill's pipelines: a block of each GEMM tile class (`gemm.s8ksmall` under 1 024 rows, `gemm.s8k` above)
    /// recorded into a command buffer that is never submitted.
    pub(super) fn prebuild(&mut self) -> Result<()> {
        self.ensure_batch()?;
        let rows = block_rows(self.net.tuning.prefill_block) as u32;
        let nl = self.net.c.num_layers;
        let b = self.batch.as_ref().expect("batch");
        let gpu = &self.gpu;
        let net = &mut self.net;
        net.key_sfx = if net.pf_sg != net.sg { "@pf" } else { "" };
        let mut sizes = vec![rows.min(512)];
        if rows >= 1024 {
            sizes.push(1024);
        }
        let mut out = Ok(());
        for m in sizes {
            let cb = gpu.begin(true)?;
            let mut record = || -> Result<()> {
                net.block_pre(gpu, cb, b, m)?;
                for l in 0..nl {
                    net.block_layer(gpu, cb, l, b, m)?;
                }
                Ok(())
            };
            out = out.and(record());
            let ended = gpu.end(cb);
            gpu.free(cb);
            out = out.and(ended);
        }
        net.key_sfx = "";
        out
    }

    /// Text tokens as blocks; with `head`, the greedy token of the last.
    pub(super) fn feed_text_blocks(&mut self, ids: &[u32], head: bool) -> Result<()> {
        self.feed_text_blocks_until(ids, head, &mut || false).map(|_| ())
    }

    /// [`Self::feed_text_blocks`], `stop` asked before every block: `false` once it said so (the blocks before it fed).
    pub(super) fn feed_text_blocks_until(&mut self, ids: &[u32], head: bool, stop: &mut dyn FnMut() -> bool) -> Result<bool> {
        let max = self.text_block();
        let mut at = 0;
        // The blocks as runs `(rows, count)`, logged when the pace cut one.
        let (mut runs, mut cut) = (Vec::<(usize, usize)>::new(), false);
        while at < ids.len() {
            let n = self.paced_rows(max).min(ids.len() - at);
            cut |= n < max.min(ids.len() - at);
            match runs.last_mut() {
                Some(r) if r.0 == n => r.1 += 1,
                _ => runs.push((n, 1)),
            }
            if stop() {
                return Ok(false);
            }
            self.log_block("prefill", n);
            let items: Vec<(u32, u32)> = ids[at..at + n].iter().map(|&t| (t, t)).collect();
            self.run_block(&items, false, head && at + n == ids.len())?;
            at += n;
        }
        if head && cut {
            let runs: Vec<String> = runs.iter().map(|&(r, c)| if c > 1 { format!("{r}×{c}") } else { r.to_string() }).collect();
            eprintln!("[prefill] blocks of {max} rows cut to stay within {} ms: {}", self.net.tuning.prefill_budget, runs.join(" "));
        }
        Ok(true)
    }

    /// Rows `start..start + n` of the image buffer as one block of soft tokens
    /// (`bidirectional`: the group of an image whose rows see one another,
    /// 12B's; otherwise causal, a recording's or an E2B or E4B image's), each
    /// row's per-layer inputs those of token `pad` (an image's: 0, a
    /// recording's: `pad_token_id`).
    pub(super) fn feed_image_block(&mut self, start: usize, n: usize, bidirectional: bool, pad: u32) -> Result<()> {
        let items: Vec<(u32, u32)> = (start..start + n).map(|r| (rk::IMAGE_FLAG | r as u32, pad)).collect();
        self.run_block(&items, bidirectional, false)
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    /// The Arc 140V's E4B (budget 1 000 ms, 2026-10-20): the load measured a row at 1.26 ms (128 rows at 0); a long
    /// decode then moved the position to 11 059 with nothing measured, and the next prompt's first block of 256 rows took 2.1 s
    /// (a row 8.3 ms there; Windows' TDR ends a submission past 2 s). With the growth measured at load (blocks of 32 rows: 2.9
    /// ms a row at 0, 26 ms at 32 736, about what the blocks measured there) the block is cut to fit the budget.
    #[test]
    fn a_block_far_from_the_last_measured_is_cut_by_the_growth_measured_at_load() {
        let at_end = 32768.0 - 32.0;
        let far = (2.9e-3, 16.0, (26e-3 - 2.9e-3) / at_end);
        let measured = |far| Pace { r: 1.26e-3, at: 64.0, slope: 0.0, r_min: 1.26e-3, far };
        // A row's time measured on the Arc 140V along a prompt (blocks of 64 to 256 rows): 1.4 ms at 0 up to 14.1 at 19 847.
        let row = |pos: f64| 1.4e-3 + 0.64e-6 * pos;
        let block = |pos: usize, n: usize| (0..n).map(|i| row((pos + i) as f64)).sum::<f64>();
        assert_eq!(measured(None).rows(11059, 1.0, 256), 256, "without it, the block of 2.1 s");
        for pos in [0, 4096, 11059, 19847, 32700] {
            let n = measured(Some(far)).rows(pos, 1.0, 256);
            assert!(block(pos, n) <= 1.0, "{n} rows at {pos}: {:.2} s", block(pos, n));
        }
        // Once a block ran there, its time sets the level: a device twice slower than at load cuts the blocks further.
        let slow = Pace { r: 2.0 * row(11100.0), at: 11100.0, slope: 0.0, r_min: 1.26e-3, far: Some(far) };
        let n = slow.rows(11200, 1.0, 256);
        assert!(2.0 * block(11200, n) <= 1.0, "{n} rows");
        assert!(n >= 16);
    }

    /// The keep-warm block's rows at the end of the Arc 140V's context (a row about 26 ms there) cost a fraction of the budget,
    /// and the pace foretells it: the guard of `keep_warm_rows` lets them through there, and stops them on a device twenty times slower.
    #[test]
    fn the_keep_warm_block_stays_far_within_the_budget() {
        let at_end = 32768.0 - 32.0;
        let far = (2.9e-3, 16.0, (26e-3 - 2.9e-3) / at_end);
        let p = Pace { r: 1.26e-3, at: 64.0, slope: 0.0, r_min: 1.26e-3, far: Some(far) };
        let rows = crate::vk::gemma::KEEP_WARM_ROWS as f64;
        let end = p.row_secs(32766) * rows;
        assert!(end < 0.1, "{:.0} ms", end * 1e3);
        let slow = Pace { r: 20.0 * p.row_secs(32000), at: 32000.0, ..p };
        assert!(slow.row_secs(32766) * rows > 0.5, "{:.0} ms", slow.row_secs(32766) * rows * 1e3);
    }
}
