//! Olala (`engines/OLALA.md`) on Vulkan, bf16: the load, the block forward (a prefill block of T rows, or the decode step
//! as a block of one row, same kernels), the states (Mamba-3 f32, the V layers' carries and K/V caches in bf16).
//!
//! Every 16-bit value is bf16 whatever the build's format (`olala_kernels`). The order of the dispatches follows the Metal
//! port's `block()` (`herbert-metal-q4/src/metal/olala.rs`). Not yet the tiled form of the Mamba recurrence: `m3_rec` walks
//! the rows of a block in order inside one dispatch (to port: Metal's `m3_gram` + `m3_chunk`, `m3_rec` kept as witness).

use super::context::Gpu;
use super::memory::{Arena, Buffer, Place};
use super::olala_kernels::{self as ok, Epi};
use super::pipeline::{Pipeline, Range};
use super::types::Emitted;
use crate::core::error::{HerbertError, Result};
use crate::core::olala::{OlalaConfig, OlalaMixer, Stored};
use ash::vk;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Options of the engine.
#[derive(Clone, Debug)]
pub struct OlalaOptions {
    /// Positions of the K/V cache (at most the attention window).
    pub capacity: usize,
    /// Rows of a prefill block.
    pub block: usize,
    /// Blocks of more than one row through the tiled GEMM; false: [`ok::linear`] for every block (the witness).
    pub gemm: bool,
    /// The Vulkan device (vendor, index or name substring; llvmpipe is never chosen).
    pub device: Option<String>,
    /// Blocks of more than one row through the chunked Mamba-3 recurrence ([`ok::m3_gram`] + [`ok::m3_chunk`]); false
    /// (`HERBERT_VK_OLALA_M3_REC=1`): [`ok::m3_rec`], row by row, the witness. A row alone always takes `m3_rec`.
    pub m3_chunked: bool,
    /// Blocks of more than one row through the GEMM: the experts by tiles of pairs grouped by expert ([`ok::moe_sort`] +
    /// [`ok::gemm_ex`]); false (`HERBERT_VK_OLALA_EX_LIN=1`): [`ok::linear`] per (pair, output), the witness.
    pub ex_grouped: bool,
    /// Pairs per tile of the grouped experts (`HERBERT_VK_OLALA_EX_ROWS`; [`ok::gemm_ex`]: 8, 16, 32 or 64).
    pub ex_rows: u32,
    /// The grouped experts through [`ok::gemm_ex`] (tiles of 64 outputs through workgroup memory,
    /// `HERBERT_VK_OLALA_EX_GEMM=1`) instead of [`ok::linear_ex`] (a subgroup per output, the per-pair witness's bits).
    pub ex_gemm: bool,
    /// Every SPIR-V module written to this directory before the pipelines are made.
    pub spv_dir: Option<PathBuf>,
    /// Layers per queue submission of a block of more than one row (`HERBERT_VK_OLALA_SUBMIT_LAYERS`; 0: the whole block in
    /// one). None: as many as fit in `submit_budget` by the last block's time per (layer, row), one layer before any
    /// measure. A row alone (the decode) is always one submission.
    pub submit_layers: Option<usize>,
    /// Seconds of GPU work a submission aims at (`HERBERT_VK_OLALA_SUBMIT_MS`, default 500): amdgpu's compute watchdog
    /// resets the device (`ERROR_DEVICE_LOST`) on a job of about 2 s, and a 256-row block of the 36 layers takes about 13 s
    /// on an iGPU (Raphael).
    pub submit_budget: f64,
    /// The candidates of [`Q4_CANDIDATES`] held in Q4_0 (`vk::quant::quantize_q4`, absmax-grid per block of 32 along k, an
    /// f16 scale), every other tensor as in bf16; activations stay bf16, sums f32.
    pub q4: bool,
    /// Candidates kept bf16 with `q4` (names of [`Q4_CANDIDATES`]; the binary puts [`Q4_PROTECT`] here unless `--q4-all`).
    pub keep16: Vec<String>,
    /// Weight families stored in signed Q8, including during prefill.
    pub q8: Vec<String>,
    /// Weights per f32 scale.
    pub q8_group: u32,
    /// Optional read-only full Q4 cache for mixed runs.
    pub q4_source: Option<PathBuf>,
    /// With `q4`: the Q4_0 bytes read from this file (`vk::q4cache`) when it holds them for this checkpoint and this set of
    /// matrices, else quantised at load and written there.
    pub q4_cache: Option<PathBuf>,
    /// The dense projections of a multi-row block (all but the f32 router) on bf16 cooperative matrices ([`ok::gemm_cm`],
    /// `wn` 16-column accumulators per subgroup) when the device offers bf16 16 × 16 × 16 tiles (`HERBERT_VK_OLALA_GEMM_CM=wn`,
    /// unset: 1; `0`: the SIMT [`ok::gemm_w`], the witness).
    pub gemm_cm: u32,
    /// Rows per segment of the chunked Mamba-3 recurrence of a multi-row block (`HERBERT_VK_OLALA_M3_SEG`, a multiple of 8;
    /// `0`: one segment, [`ok::m3_chunk`] alone): phase 1 ([`ok::m3_chunk_seg`] mode 1, every segment's own state side by
    /// side), [`ok::m3_seg_carry`], phase 3 (mode 3, the outputs). A block of at most one segment: `m3_chunk`. Unset (`None`):
    /// chosen from the device at load ([`m3_seg_for`]); the engine's copy holds the resolved value. Not the same bits.
    pub m3_seg: Option<u32>,
    /// The Gram matrices of the chunked recurrence from q and k staged as uvec4 ([`ok::m3_gram4`], same bits as
    /// [`ok::m3_gram`]; `HERBERT_VK_OLALA_M3_GRAM`: `1` [`ok::m3_gram`], any other value `m3_gram4`). Unset (`None`): chosen
    /// from the device at load ([`m3_gram4_for`]); the engine's copy holds the resolved value.
    pub m3_gram4: Option<bool>,
    /// The grouped experts of a multi-row block on bf16 cooperative matrices ([`ok::ex_cm`], tiles of 16 pairs) when the
    /// device offers bf16 16 × 16 × 16 tiles (`HERBERT_VK_OLALA_EX_CM`, unset 1; `0`: [`ok::linear_ex_w`]).
    pub ex_cm: bool,
    /// Rows per workgroup of the attention of a multi-row block, the keys and values read once for those rows × the query
    /// heads of a KV head ([`ok::tpa_attn_g`], same bits; `HERBERT_VK_OLALA_ATTN_TQ`, unset 2; `0`: [`ok::tpa_attn`] per (row, head)).
    /// Lowered until the workgroup memory fits.
    pub attn_tq: u32,
    /// The attention without a row of scores in workgroup memory ([`ok::tpa_fa`], keys in tiles of 256, same bits as
    /// [`ok::tpa_attn`]; `HERBERT_VK_OLALA_ATTN_FA`, unset 1): `0` the old kernels only (the cache limited by their
    /// workgroup memory), `1` blocks through `tpa_fa` and one row through `tpa_attn` while it fits, `2` one row too.
    pub attn_fa: u32,
    /// Rows per workgroup of [`ok::tpa_fa`] for a block (× the query heads of a KV head; `HERBERT_VK_OLALA_FA_TQ`, unset 2).
    pub fa_tq: u32,
    /// One row through split-K attention ([`ok::tpa_dec`] + [`ok::tpa_dec_c`]) with this many keys per split
    /// (`HERBERT_VK_OLALA_DEC_KT`, unset 256, 0: off), from `dec_min` positions on (`HERBERT_VK_OLALA_DEC_MIN`, unset 1024:
    /// shorter contexts keep the bits of [`ok::tpa_attn`]).
    pub dec_kt: u32,
    pub dec_min: usize,
    /// The cos and sin of the rotations (the Mamba-3 angles in [`ok::m3_qk`], θ of [`ok::geodesic`]) in software
    /// ([`ok::cos_sin`], a polynomial) instead of the driver's (`HERBERT_VK_OLALA_SOFT_TRIG`: `1` software, `0` driver).
    /// Unset (`None`): chosen at load by [`soft_trig_for`]; the engine's copy holds the resolved value. Not the same bits.
    pub soft_trig: Option<bool>,
}

/// The candidates of OLALA.md §6 for 4-bit weights, by the name before `.weight` (`experts` the experts' input matrix,
/// `output_experts` their output matrix), as herbert-metal-q4.
pub const Q4_CANDIDATES: [&str; 14] = ["in_proj", "in_proj_dyn", "c_q", "W_B_k", "W_B_v", "gate_proj", "mixer_proj", "down_proj", "up_proj", "experts", "output_experts", "fc_1", "fc_2", "lm_head"];
/// The candidates that read the outliers of OLALA.md §5: kept bf16 under `--q4`.
pub const Q4_PROTECT: [&str; 4] = ["mixer_proj", "fc_2", "output_experts", "up_proj"];

impl OlalaOptions {
    /// Whether the candidate `short` (`fc_2`) is held in Q4_0.
    pub fn is_q4(&self, short: &str) -> bool {
        self.q4 && !self.is_q8(short) && Q4_CANDIDATES.contains(&short) && !self.keep16.iter().any(|k| k == short)
    }

    pub fn is_q8(&self, short: &str) -> bool {
        self.q8.iter().any(|k| k == short)
    }

    pub fn q8_sites(&self) -> Result<HashSet<&'static str>> {
        if !matches!(self.q8_group, 16 | 32 | 64) {
            return Err(HerbertError::Config("olala: --q8-group expects 16, 32 or 64".into()));
        }
        for name in &self.q8 {
            if !Q4_CANDIDATES.contains(&name.as_str()) || self.keep16.contains(name) {
                return Err(HerbertError::Config(format!("olala: unknown or conflicting Q8 family {name}")));
            }
        }
        self.sites_by(|name| self.is_q8(name))
    }

    /// The projections (pipeline names) whose weights are Q4_0: `m_proj` (in_proj + in_proj_dyn), `v_proj` (its four
    /// candidates c_q, W_B_k, W_B_v, gate_proj; the rest of the V projection stays bf16, `v_proj16`), `m_out`/`v_out`
    /// (mixer_proj), `down`, `up`, `fc1`, `fc2`, `ex_in` (experts), `ex_out` (output_experts), `head` (lm_head).
    pub fn q4_sites(&self) -> Result<HashSet<&'static str>> {
        self.sites_by(|name| self.is_q4(name))
    }

    fn sites_by(&self, quantized: impl Fn(&str) -> bool) -> Result<HashSet<&'static str>> {
        let mut v = HashSet::new();
        let one = |a: &str, b: &str| -> Result<bool> {
            if quantized(a) != quantized(b) {
                return Err(HerbertError::Config(format!("olala: {a} and {b} share one matrix here: quantise both or neither")));
            }
            Ok(quantized(a))
        };
        if one("in_proj", "in_proj_dyn")? {
            v.insert("m_proj");
        }
        if one("c_q", "W_B_k")? & one("W_B_k", "W_B_v")? & one("W_B_v", "gate_proj")? {
            v.insert("v_proj");
        }
        if quantized("mixer_proj") {
            v.extend(["m_out", "v_out"]);
        }
        for (site, t) in [("down", "down_proj"), ("up", "up_proj"), ("fc1", "fc_1"), ("fc2", "fc_2"), ("ex_in", "experts"), ("ex_out", "output_experts"), ("head", "lm_head")] {
            if quantized(t) {
                v.insert(site);
            }
        }
        Ok(v)
    }
}

impl Default for OlalaOptions {
    fn default() -> Self {
        let on = |v: &str| std::env::var(v).is_ok_and(|x| x == "1");
        OlalaOptions { capacity: 4096, block: 256, gemm: true, device: Some("nvidia".into()), m3_chunked: !on("HERBERT_VK_OLALA_M3_REC"),
            ex_grouped: !on("HERBERT_VK_OLALA_EX_LIN"),
            ex_rows: std::env::var("HERBERT_VK_OLALA_EX_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(8),
            ex_gemm: on("HERBERT_VK_OLALA_EX_GEMM"),
            spv_dir: None,
            submit_layers: std::env::var("HERBERT_VK_OLALA_SUBMIT_LAYERS").ok().and_then(|v| v.parse().ok()),
            submit_budget: std::env::var("HERBERT_VK_OLALA_SUBMIT_MS").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(500.0) / 1e3,
            q4: false,
            keep16: Vec::new(),
            q4_cache: None,
            q8: Vec::new(),
            q8_group: 64,
            q4_source: None,
            gemm_cm: std::env::var("HERBERT_VK_OLALA_GEMM_CM").ok().and_then(|v| v.parse().ok()).unwrap_or(1),
            ex_cm: std::env::var("HERBERT_VK_OLALA_EX_CM").map_or(true, |v| v != "0"),
            attn_tq: std::env::var("HERBERT_VK_OLALA_ATTN_TQ").ok().and_then(|v| v.parse().ok()).unwrap_or(2),
            attn_fa: std::env::var("HERBERT_VK_OLALA_ATTN_FA").ok().and_then(|v| v.parse().ok()).unwrap_or(1),
            fa_tq: std::env::var("HERBERT_VK_OLALA_FA_TQ").ok().and_then(|v| v.parse().ok()).unwrap_or(2),
            dec_kt: std::env::var("HERBERT_VK_OLALA_DEC_KT").ok().and_then(|v| v.parse().ok()).unwrap_or(256),
            dec_min: std::env::var("HERBERT_VK_OLALA_DEC_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(1024),
            m3_seg: std::env::var("HERBERT_VK_OLALA_M3_SEG").ok().and_then(|v| v.parse::<u32>().ok()).map(|v| v / 8 * 8),
            m3_gram4: std::env::var("HERBERT_VK_OLALA_M3_GRAM").ok().map(|v| v != "1"),
            soft_trig: std::env::var("HERBERT_VK_OLALA_SOFT_TRIG").ok().map(|v| v != "0"),
        }
    }
}

/// [`OlalaOptions::m3_seg`] when `HERBERT_VK_OLALA_M3_SEG` is unset: 64 on a discrete GPU (RTX 4080: phases 1 and 3 over
/// segments of 64 rows beat one segment), 0 on an integrated GPU (Arc 140V, Lunar Lake: one segment, `m3_chunk` alone, is
/// faster, pp512 286 → 306 tok/s `--q4`, 296 → 315 bf16; Radeon of Renoir: 169 → 184, 166 → 180; journal
/// 2026-11-20-olala-optim-vk-prefill, `arc140v/`, `renoir/`). Not the same bits as the segments.
pub fn m3_seg_for(gpu: &Gpu) -> u32 {
    if gpu.props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU { 0 } else { 64 }
}

/// [`OlalaOptions::m3_gram4`] when `HERBERT_VK_OLALA_M3_GRAM` is unset: `m3_gram4` on a discrete GPU (RTX 4080: 13.4 → 6.0
/// ms), `m3_gram` on an integrated GPU (on top of one segment, Renoir pp512 184.4 → 187.3 `--q4`, 180.1 → 183.0 bf16; Arc
/// 140V 306.6 → 307.6, 314.3 → 316.8). Same bits either way.
pub fn m3_gram4_for(gpu: &Gpu) -> bool {
    gpu.props.device_type != vk::PhysicalDeviceType::INTEGRATED_GPU
}

/// The largest absolute error of the driver's sin or cos on [−π, π] that keeps them ([`soft_trig_for`]).
pub const SOFT_TRIG_BOUND: f64 = 1e-6;

/// Largest absolute errors against f64 on 16 384 points of [−π, π] (f32): the driver's sin and cos, then [`ok::cos_sin`]'s.
#[derive(Clone, Copy, Debug)]
pub struct TrigProbe {
    pub hw_sin: f64,
    pub hw_cos: f64,
    pub soft_sin: f64,
    pub soft_cos: f64,
}

/// Runs [`ok::trig_probe`] once on the device ([`TrigProbe`]).
pub fn trig_probe(gpu: &Gpu) -> Result<TrigProbe> {
    let n = 1usize << 14;
    let xs: Vec<f32> = (0..=n).map(|i| (-std::f64::consts::PI + std::f64::consts::TAU * i as f64 / n as f64) as f32).collect();
    let n = xs.len();
    let pipe = Pipeline::new(gpu, &ok::trig_probe(n as u32, gpu.subgroup))?;
    let mut arena = Arena::new(gpu)?;
    let run = (|| -> Result<Vec<f32>> {
        let bytes: Vec<u8> = xs.iter().flat_map(|x| x.to_le_bytes()).collect();
        let bx = arena.alloc(gpu, (bytes.len() as u64).next_multiple_of(16), Place::Host)?;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), bx.ptr, bytes.len()) };
        let by = arena.alloc(gpu, (16 * n as u64).next_multiple_of(16), Place::Host)?;
        gpu.run_once(|cb| {
            pipe.dispatch(gpu, cb, &[Range::whole(bx), Range::whole(by)], n.div_ceil(256) as u32);
            gpu.barrier_to_host(cb);
        })?;
        Ok(unsafe { std::slice::from_raw_parts(by.ptr as *const f32, 4 * n) }.to_vec())
    })();
    arena.destroy(gpu);
    pipe.destroy(gpu);
    let y = run?;
    let mut e = [0f64; 4];
    for (i, &x) in xs.iter().enumerate() {
        let (s, c) = (x as f64).sin_cos();
        for (j, r) in [s, c, s, c].into_iter().enumerate() {
            e[j] = e[j].max((y[4 * i + j] as f64 - r).abs());
        }
    }
    Ok(TrigProbe { hw_sin: e[0], hw_cos: e[1], soft_sin: e[2], soft_cos: e[3] })
}

/// [`OlalaOptions::soft_trig`] when `HERBERT_VK_OLALA_SOFT_TRIG` is unset: software when the driver's sin or cos is off
/// by more than [`SOFT_TRIG_BOUND`] somewhere on the probe's grid ([`trig_probe`]). The Arc 140V (ANV) gives 3.4e-5 (within
/// Vulkan's 2⁻¹¹, but `mamba3_chain_against_step` then misses its bound on S, 1.13e-3 against 1e-3; with the polynomial
/// 1.14e-4); the RTX 4080 3.8e-7, keeps the driver's and its bits (journal 2026-11-20-olala-optim-vk-prefill).
pub fn soft_trig_for(gpu: &Gpu) -> Result<(bool, TrigProbe)> {
    let p = trig_probe(gpu)?;
    Ok((p.hw_sin.max(p.hw_cos) > SOFT_TRIG_BOUND, p))
}

/// The projections: name, K, N, params slot, W f32, y f32, epilogue. Each gets `<name>_lin` and `<name>_gemm`.
fn sites(c: &OlalaConfig) -> Vec<(&'static str, usize, usize, u32, bool, bool, Epi)> {
    let (d, m, a, e) = (c.hidden_size, c.mamba, c.attn, c.moe);
    vec![
        ("m_proj", d, ok::m_proj_width(c), 0, false, false, Epi::None),
        ("m_out", m.inner(), d, 0, false, false, Epi::None),
        ("v_proj", d, ok::v_layout(c).width, 0, false, false, Epi::None),
        ("v_out", a.signal_heads * a.head_dim, d, 0, false, false, Epi::None),
        ("router", d, e.experts, 0, true, true, Epi::None),
        ("down", d, e.latent, 0, false, false, Epi::None),
        ("up", e.latent, d, 0, false, false, Epi::None),
        ("fc1", d, e.shared_inter, 0, false, false, Epi::Relu2),
        ("fc2", e.shared_inter, d, 0, false, false, Epi::None),
    ]
}

/// Every kernel of the engine for this config, cache of `cap` positions and subgroup `sg`.
/// `q4`: the projections with Q4_0 weights ([`OlalaOptions::q4_sites`]); empty, the bf16 engine's modules unchanged.
#[allow(clippy::too_many_arguments)]
pub fn kernels(c: &OlalaConfig, cap: u32, tmax: u32, rt: u32, ex_gemm: bool, sg: u32, q4: &HashSet<&'static str>, cm: u32, seg: u32, excm: bool, at: AttnPlan, gram4: bool, soft: bool) -> Vec<(String, Emitted)> {
    kernels_mixed(c, cap, tmax, rt, ex_gemm, sg, q4, cm, seg, excm, at, gram4, soft, &HashSet::new(), 64, false)
}

pub(super) fn cm16_h16_for(gpu: &Gpu) -> bool {
    gpu.float16 && gpu.coopmat_half_tiles.contains(&(16, 16, 16)) && [16, 32, 64].contains(&gpu.subgroup)
}

// q4 is the union of packed sites. The precision is fixed when generating SPIR-V.
#[allow(clippy::too_many_arguments)]
fn kernels_mixed(c: &OlalaConfig, cap: u32, tmax: u32, rt: u32, ex_gemm: bool, sg: u32, q4: &HashSet<&'static str>, cm: u32, seg: u32, excm: bool, at: AttnPlan, gram4: bool, soft: bool, q8: &HashSet<&'static str>, q8_group: u32, cmh: bool) -> Vec<(String, Emitted)> {
    let g8 = |site: &str| if q8.contains(site) { q8_group } else { 0 };
    let (d, e) = (c.hidden_size as u32, c.moe);
    assert!(!(ex_gemm && (q4.contains("ex_in") || q4.contains("ex_out"))), "olala: gemm_ex has no Q4 form (HERBERT_VK_OLALA_EX_GEMM=1 with Q4 experts)");
    let mut v: Vec<(String, Emitted)> = Vec::new();
    for (name, kk, n, slot, wf, yf, epi) in sites(c) {
        if name == "v_proj" && q4.contains("v_proj") {
            // Two matrices into the same row: the candidates (Q4) at columns [0, ak), the rest (bf16) at [ak, width).
            let (nq, wd) = (ok::v_layout(c).ak as u32, n as u32);
            let (k32, ld) = (kk as u32, Some((wd, 0)));
            v.push(("v_proj_lin".into(), ok::linear_w_mixed(k32, nq, slot, false, false, epi, None, Some(1), ld, sg, g8("v_proj"))));
            v.push(("v_proj_gemm".into(), if cm > 0 { if cmh { ok::gemm_cm_h_mixed(k32, nq, slot, false, epi, true, ld, cm, sg, g8("v_proj")) } else { ok::gemm_cm(k32, nq, slot, false, epi, true, ld, cm, sg) } } else { ok::gemm_w_mixed(k32, nq, slot, false, false, epi, true, ld, sg, g8("v_proj")) }));
            let ld = Some((wd, nq));
            v.push(("v_proj16_lin".into(), ok::linear_w_mixed(k32, wd - nq, slot, false, false, epi, None, None, ld, sg, 0)));
            v.push(("v_proj16_gemm".into(), if cm > 0 { if cmh { ok::gemm_cm_h_mixed(k32, wd - nq, slot, false, epi, false, ld, cm, sg, 0) } else { ok::gemm_cm(k32, wd - nq, slot, false, epi, false, ld, cm, sg) } } else { ok::gemm_w_mixed(k32, wd - nq, slot, false, false, epi, false, ld, sg, 0) }));
            continue;
        }
        let q = q4.contains(name);
        v.push((format!("{name}_lin"), ok::linear_w_mixed(kk as u32, n as u32, slot, wf, yf, epi, None, q.then_some(1), None, sg, g8(name))));
        if cm > 0 && !wf {
            v.push((format!("{name}_gemm"), if cmh { ok::gemm_cm_h_mixed(kk as u32, n as u32, slot, yf, epi, q, None, cm, sg, g8(name)) } else { ok::gemm_cm(kk as u32, n as u32, slot, yf, epi, q, None, cm, sg) }));
        } else {
            v.push((format!("{name}_gemm"), ok::gemm_w_mixed(kk as u32, n as u32, slot, wf, yf, epi, q, None, sg, g8(name))));
        }
    }
    let a = c.attn;
    let (qi, qo) = (q4.contains("ex_in"), q4.contains("ex_out"));
    let ne = e.experts as u32;
    v.push(("ex_in".into(), ok::linear_w_mixed(e.latent as u32, e.inter as u32, 2, false, false, Epi::Relu2, Some(e.top_k as u32), qi.then_some(ne), None, sg, g8("ex_in"))));
    v.push(("ex_out".into(), ok::linear_w_mixed(e.inter as u32, e.latent as u32, 2, false, false, Epi::None, Some(1), qo.then_some(ne), None, sg, g8("ex_out"))));
    v.push(("moe_sort".into(), ok::moe_sort(c, tmax, rt, sg)));
    if excm {
        // HERBERT_VK_OLALA_SORT_Q: unset or 1, ok::moe_sort_q (several invocations per expert, the same table); 0: ok::moe_sort.
        let sq = std::env::var("HERBERT_VK_OLALA_SORT_Q").map_or(true, |v| v != "0");
        v.push(("moe_sort16".into(), if sq { ok::moe_sort_q(c, tmax, ok::EX_CM_RT, sg) } else { ok::moe_sort(c, tmax, ok::EX_CM_RT, sg) }));
        v.push(("ex_in_c".into(), if cmh { ok::ex_cm_h_mixed(c, e.latent as u32, e.inter as u32, tmax, Epi::Relu2, e.top_k as u32, qi, sg, g8("ex_in")) } else { ok::ex_cm(c, e.latent as u32, e.inter as u32, tmax, Epi::Relu2, e.top_k as u32, qi, sg) }));
        v.push(("ex_out_c".into(), if cmh { ok::ex_cm_h_mixed(c, e.inter as u32, e.latent as u32, tmax, Epi::None, 1, qo, sg, g8("ex_out")) } else { ok::ex_cm(c, e.inter as u32, e.latent as u32, tmax, Epi::None, 1, qo, sg) }));
    }
    if ex_gemm {
        v.push(("ex_in_g".into(), ok::gemm_ex(c, e.latent as u32, e.inter as u32, tmax, rt, Epi::Relu2, e.top_k as u32, sg)));
        v.push(("ex_out_g".into(), ok::gemm_ex(c, e.inter as u32, e.latent as u32, tmax, rt, Epi::None, 1, sg)));
    } else {
        v.push(("ex_in_g".into(), ok::linear_ex_w_mixed(c, e.latent as u32, e.inter as u32, tmax, rt, Epi::Relu2, e.top_k as u32, qi, sg, g8("ex_in"))));
        v.push(("ex_out_g".into(), ok::linear_ex_w_mixed(c, e.inter as u32, e.latent as u32, tmax, rt, Epi::None, 1, qo, sg, g8("ex_out"))));
    }
    v.push(("head".into(), ok::linear_w_mixed(d, c.vocab_size as u32, 3, false, true, Epi::None, None, q4.contains("head").then_some(1), None, sg, g8("head"))));
    v.push(("embed".into(), ok::embed(d, sg)));
    v.push(("geo".into(), ok::geodesic(d, sg, soft)));
    v.push(("add".into(), ok::add(d, sg)));
    v.push(("carry".into(), ok::copy_words((a.kv_heads * a.head_dim) as u32, sg)));
    v.push(("dump".into(), ok::copy_rows(d / 2, sg)));
    v.push(("m3_scan".into(), ok::m3_scan(c, sg)));
    v.push(("m3_qk".into(), ok::m3_qk(c, sg, soft)));
    v.push(("m3_rec".into(), ok::m3_rec(c, sg)));
    // OlalaOptions::m3_gram4: q and k of the chunk in workgroup memory as uvec4 (ok::m3_gram4, same bits); false: ok::m3_gram.
    v.push(("m3_gram".into(), if gram4 { ok::m3_gram4(c, tmax, sg) } else { ok::m3_gram(c, tmax, sg) }));
    v.push(("m3_chunk".into(), ok::m3_chunk(c, tmax, sg)));
    v.push(("m3_carry".into(), ok::m3_carry(c, sg)));
    if seg > 0 {
        v.push(("m3_ph1".into(), ok::m3_chunk_seg(c, tmax, sg, 1, seg)));
        v.push(("m3_ph3".into(), ok::m3_chunk_seg(c, tmax, sg, 3, seg)));
        v.push(("m3_segc".into(), ok::m3_seg_carry(c, seg, sg)));
    }
    v.push(("tpa_raw".into(), ok::tpa_raw(c, sg)));
    v.push(("tpa_kq".into(), ok::tpa_kq(c, sg)));
    if at.old {
        v.push(("tpa_attn".into(), ok::tpa_attn(c, cap, sg)));
    }
    if at.atq > 0 {
        v.push(("tpa_attn_g".into(), ok::tpa_attn_g(c, cap, at.atq, sg)));
    }
    if at.fa_tq > 0 {
        v.push(("tpa_fa".into(), ok::tpa_fa(c, at.fa_tq, c.attn.group() as u32, at.v4, sg)));
    }
    if at.fa_dec {
        v.push(("tpa_fa1".into(), ok::tpa_fa(c, 1, 1, at.v4, sg)));
    }
    if at.cm {
        v.push(("tpa_fa_cm".into(), ok::tpa_fa_cm(c, sg)));
    }
    if at.fo_min > 0 && at.fa_tq > 0 {
        v.push(("tpa_fo".into(), ok::tpa_fo(c, at.fa_tq, c.attn.group() as u32, at.v4, sg)));
    }
    if at.dec_kt > 0 {
        let maxs = cap.div_ceil(at.dec_kt);
        v.push(("tpa_dec".into(), ok::tpa_dec(c, at.dec_kt, maxs, at.v4, sg)));
        v.push(("tpa_dec_c".into(), ok::tpa_dec_c(c, at.dec_kt, maxs, sg)));
    }
    v.push(("tpa_out".into(), ok::tpa_out(c, sg)));
    v.push(("moe_route".into(), ok::moe_route(c, sg)));
    v.push(("moe_combine".into(), ok::moe_combine(c, sg)));
    v
}

struct MLayer {
    proj: Buffer,
    bnw: Buffer,
    cnw: Buffer,
    bbias: Buffer,
    cbias: Buffer,
    mx: Buffer,
    mz: Buffer,
    mo: Buffer,
    d: Buffer,
    dt_bias: Buffer,
    s: Buffer,
    th: Buffer,
    kst: Buffer,
    xst: Buffer,
}

struct VLayer {
    proj: Buffer,
    /// With Q4: the V projection's bf16 part (columns `[ak, width)`), `proj` its four Q4 candidates.
    proj16: Option<Buffer>,
    qnw: Buffer,
    knw: Buffer,
    scaler: Buffer,
    kc: Buffer,
    vc: Buffer,
    carry: Buffer,
}

enum Mixer {
    M(MLayer),
    V(VLayer),
}

struct Layer {
    mixer: Mixer,
    mixer_proj: Buffer,
    gate: Buffer,
    ebias: Buffer,
    down: Buffer,
    up: Buffer,
    w_in: Buffer,
    w_out: Buffer,
    fc1: Buffer,
    fc2: Buffer,
}

struct Scratch {
    params: Buffer,
    ids: Buffer,
    h: Buffer,
    y: Buffer,
    proj: Buffer,
    th: Buffer,
    sc: Buffer,
    kb: Buffer,
    qb: Buffer,
    gw: Buffer,
    /// [`OlalaOptions::m3_seg`]: the segments' states f32 `[seg][H][P][N]` and decays f32 `[seg][H]`.
    lseg: Buffer,
    pseg: Buffer,
    etab: Buffer,
    mo: Buffer,
    raw: Buffer,
    q: Buffer,
    o: Buffer,
    /// [`ok::tpa_dec`]'s partials f32 `[QH][splits][HD + 2]`.
    dpart: Buffer,
    score: Buffer,
    rids: Buffer,
    rp: Buffer,
    x0: Buffer,
    hid: Buffer,
    eo: Buffer,
    r: Buffer,
    rup: Buffer,
    sh1: Buffer,
    sh2: Buffer,
    logits: Buffer,
}

pub struct OlalaEngine {
    pub cfg: OlalaConfig,
    pub opts: OlalaOptions,
    gpu: Gpu,
    arena: Arena,
    pipes: HashMap<String, Pipeline>,
    layers: Vec<Layer>,
    embedding: Buffer,
    lm_head: Buffer,
    geo: Buffer,
    s: Scratch,
    states: Vec<Buffer>,
    align: u64,
    pub pos: usize,
    dump: Option<Buffer>,
    dump_rows: usize,
    /// Wall seconds of the submitted blocks (submit to fence).
    pub gpu_seconds: f64,
    pub load_seconds: f64,
    /// Wall seconds per (layer, row) of the last block of more than one row: sizes the submissions of the next.
    layer_row_seconds: Option<f64>,
    /// Queue submissions of the blocks so far.
    pub submits: usize,
    /// `HERBERT_VK_OLALA_PROFILE=1`: a GPU timestamp after every dispatch of a multi-row block, summed per kernel name and
    /// printed after the block.
    prof: Option<Prof>,
    /// [`OlalaOptions::gemm_cm`] as resolved on the device (0: SIMT).
    cm: u32,
    /// [`OlalaOptions::ex_cm`] as resolved on the device.
    excm: bool,
    /// The attention kernels as resolved on the device.
    atq: AttnPlan,
}

/// The attention kernels of an engine, from [`OlalaOptions::attn_fa`], [`OlalaOptions::attn_tq`] and the workgroup memory.
#[derive(Clone, Copy)]
pub struct AttnPlan {
    /// q in workgroup memory and the keys read as uvec4 in [`ok::tpa_fa`] / [`ok::tpa_dec`] (same bits;
    /// `HERBERT_VK_OLALA_FA_V4`, unset 1).
    pub v4: ok::FaQ,
    /// A block through [`ok::tpa_attn_g`] with this many rows (0: not emitted).
    pub atq: u32,
    /// A block through [`ok::tpa_fa`] with this many rows (0: not emitted).
    pub fa_tq: u32,
    /// One row through [`ok::tpa_fa`] (1 row, 1 head), else [`ok::tpa_attn`].
    pub fa_dec: bool,
    /// [`ok::tpa_attn`] emitted (fits the workgroup memory).
    pub old: bool,
    /// One row through [`ok::tpa_dec`] with this many keys per split (0: not emitted).
    pub dec_kt: u32,
    /// Blocks reaching past `fo_min` positions through [`ok::tpa_fo`] (one pass, online softmax;
    /// `HERBERT_VK_OLALA_FA_ONLINE`, unset 1, `0`: [`ok::tpa_fa`] always; `HERBERT_VK_OLALA_FO_MIN` unset 1024: blocks
    /// within the first 1024 positions keep the bits of [`ok::tpa_attn`]). 0: off.
    pub fo_min: usize,
    /// A block through [`ok::tpa_fa_cm`] (bf16 cooperative matrices for q·kᵀ; `HERBERT_VK_OLALA_FA_CM=1`).
    pub cm: bool,
}

/// Per-dispatch GPU timestamps of a block (`HERBERT_VK_OLALA_PROFILE=1`).
struct Prof {
    pool: vk::QueryPool,
    cap: u32,
}

const PROF_CAP: u32 = 4096;

/// Bytes rounded up to 16 (the kernels read 16-bit buffers by `uvec4`), at least 16.
fn r16b(n: usize) -> u64 {
    (n.max(16) as u64).next_multiple_of(16)
}

impl OlalaEngine {
    pub fn gpu_summary(&self) -> String {
        format!("{} · {}", self.gpu.summary(), self.gpu.budget_line())
    }

    pub fn load(dir: &Path, opts: &OlalaOptions) -> Result<OlalaEngine> {
        let t0 = std::time::Instant::now();
        let root: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
        let cfg = OlalaConfig::from_root(&root)?;
        eprintln!("[olala] {}", cfg.summary());
        if opts.capacity > cfg.attn.window {
            return Err(HerbertError::Config(format!("olala: a cache of {} positions past the window {}", opts.capacity, cfg.attn.window)));
        }
        let file = std::fs::File::open(dir.join("model.safetensors"))?;
        // SAFETY: the checkpoint is not written while the engine reads it.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        let st = safetensors::SafeTensors::deserialize(&map)?;
        let f32_names: HashSet<String> = cfg.tensors().into_iter().filter(|t| t.stored == Stored::F32).map(|t| t.name).collect();
        let held: Vec<(String, String, Vec<usize>)> = st
            .tensors()
            .into_iter()
            .map(|(n, v)| {
                let dt = format!("{:?}", v.dtype());
                let dt = if dt == "BF16" && f32_names.contains(&n) { "F32".to_string() } else { dt };
                (n, dt, v.shape().to_vec())
            })
            .collect();
        cfg.check_tensors(held.iter().map(|(n, d, s)| (n.as_str(), d.as_str(), s.as_slice())))?;
        let gpu = Gpu::open(opts.device.as_deref(), None)?;
        let (seg, seg_from) = match opts.m3_seg { Some(v) => (v, "HERBERT_VK_OLALA_M3_SEG"), None => (m3_seg_for(&gpu), "chosen for the device") };
        let (gram4, gram_from) = match opts.m3_gram4 { Some(v) => (v, "HERBERT_VK_OLALA_M3_GRAM"), None => (m3_gram4_for(&gpu), "chosen for the device") };
        let soft = match opts.soft_trig {
            Some(v) => {
                eprintln!("[olala] cos/sin of the rotations: {} (HERBERT_VK_OLALA_SOFT_TRIG)", if v { "software polynomial" } else { "driver" });
                v
            }
            None => {
                let (v, p) = soft_trig_for(&gpu)?;
                eprintln!(
                    "[olala] cos/sin of the rotations: {} (driver max abs on [-pi, pi] sin {:.2e} cos {:.2e}, bound {SOFT_TRIG_BOUND:.0e}; polynomial sin {:.2e} cos {:.2e}; HERBERT_VK_OLALA_SOFT_TRIG=0/1)",
                    if v { "software polynomial" } else { "driver" },
                    p.hw_sin, p.hw_cos, p.soft_sin, p.soft_cos
                );
                v
            }
        };
        let opts = &OlalaOptions { m3_seg: Some(seg), m3_gram4: Some(gram4), soft_trig: Some(soft), ..opts.clone() };
        eprintln!("[gpu] {} · bf16 coopmat tiles {:?}", gpu.summary(), gpu.coopmat_bf16_tiles);
        eprintln!("[gpu] {}", gpu.budget_line());
        let sg = gpu.subgroup;
        let lim = gpu.props.limits;
        let align = lim.min_storage_buffer_offset_alignment.max(4);
        let shared = ok::tpa_attn_floats(opts.capacity as u32, cfg.attn.head_dim as u32) as u64 * 4;
        let old_fits = shared <= lim.max_compute_shared_memory_size as u64;
        if !old_fits && opts.attn_fa == 0 {
            return Err(HerbertError::Backend(format!(
                "olala: tpa_attn needs {shared} bytes of workgroup memory for {} positions, the device has {}",
                opts.capacity, lim.max_compute_shared_memory_size
            )));
        }
        let msh = ok::m3_chunk_shared(&cfg);
        if msh > lim.max_compute_shared_memory_size as u64 {
            return Err(HerbertError::Backend(format!("olala: m3_chunk needs {msh} bytes of workgroup memory, the device has {}", lim.max_compute_shared_memory_size)));
        }
        eprintln!("[olala] experts in prefill: {}", if opts.ex_grouped { format!("grouped by expert, tiles of {} pairs (moe_sort + {})", opts.ex_rows, if opts.ex_gemm { "gemm_ex" } else { "linear_ex" }) } else { "linear per (pair, output) (HERBERT_VK_OLALA_EX_LIN=1)".into() });
        let q8s = opts.q8_sites()?;
        let mut q4s = opts.q4_sites()?;
        q4s.extend(q8s.iter().copied());
        let cmh = !q8s.is_empty() && std::env::var("HERBERT_VK_OLALA_Q8_CM").as_deref() == Ok("1");
        if cmh && (opts.q8_group < 32 || !cm16_h16_for(&gpu)) {
            return Err(HerbertError::Config("Q8_CM requires group 32 or 64 and f16 16x16x16 cooperative matrices".into()));
        }
        if opts.ex_gemm && (q4s.contains("ex_in") || q4s.contains("ex_out")) {
            return Err(HerbertError::Config("olala: HERBERT_VK_OLALA_EX_GEMM=1 (gemm_ex) has no Q4 form; Q4 experts go through linear_ex".into()));
        }
        let cm = if cmh { 1 } else if q8s.is_empty() && gpu.coopmat_bf16_tiles.contains(&(16, 16, 16)) { opts.gemm_cm } else { 0 };
        let excm = opts.ex_cm && opts.ex_grouped && !opts.ex_gemm && (cmh || q8s.is_empty() && gpu.coopmat_bf16_tiles.contains(&(16, 16, 16)));
        eprintln!("[olala] grouped experts of a block: {}", if excm && cmh { "scaled f16 cooperative matrices" } else if excm { "bf16 cooperative matrices (ex_cm, tiles of 16 pairs; HERBERT_VK_OLALA_EX_CM=0: linear_ex)" } else { "linear_ex / gemm_ex" });
        eprintln!(
            "[olala] dense projections of a block: {}",
            if cmh { "scaled f16 cooperative matrices".into() } else if cm > 0 { format!("bf16 cooperative matrices 16x16x16, tiles of 64 x {} (gemm_cm; HERBERT_VK_OLALA_GEMM_CM=0: SIMT gemm_w)", ok::gemm_cm_bn(cm)) } else { "SIMT gemm_w, tiles of 64 x 64".into() }
        );
        let smax = lim.max_compute_shared_memory_size as u64;
        let v4 = if std::env::var("HERBERT_VK_OLALA_FA_V4").map(|v| v == "0").unwrap_or(false) { ok::FaQ::Scalar } else { ok::FaQ::V4 };
        let mut atq = AttnPlan { v4, atq: 0, fa_tq: 0, old: old_fits, fa_dec: opts.attn_fa >= 2 || (opts.attn_fa == 1 && !old_fits), dec_kt: 0, cm: false, fo_min: 0 };
        if opts.attn_fa == 0 {
            atq.atq = opts.attn_tq;
            while atq.atq > 0 && ok::tpa_attn_g_floats(&cfg, opts.capacity as u32, atq.atq) as u64 * 4 > smax {
                atq.atq -= 1;
            }
        } else {
            atq.fa_tq = opts.fa_tq.max(1);
            while atq.fa_tq > 1 && ok::tpa_fa_floats(&cfg, atq.fa_tq, cfg.attn.group() as u32) as u64 * 4 > smax {
                atq.fa_tq -= 1;
            }
            if atq.fa_dec {
                atq.old = false;
            }
        }
        atq.dec_kt = opts.dec_kt.min(256);
        if opts.attn_fa > 0 && std::env::var("HERBERT_VK_OLALA_FA_ONLINE").map(|v| v != "0").unwrap_or(true) {
            atq.fo_min = std::env::var("HERBERT_VK_OLALA_FO_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(1024).max(1);
            eprintln!("[olala] attention of a block reaching past {} positions: tpa_fo, one pass (online softmax; HERBERT_VK_OLALA_FA_ONLINE, HERBERT_VK_OLALA_FO_MIN)", atq.fo_min);
        }
        atq.cm = opts.attn_fa > 0
            && std::env::var("HERBERT_VK_OLALA_FA_CM").map(|v| v == "1").unwrap_or(false)
            && gpu.coopmat_bf16_tiles.contains(&(16, 16, 16))
            && 16 % cfg.attn.group() == 0
            && ok::tpa_fa_cm_bytes(&cfg) <= smax;
        let grp = cfg.attn.group();
        let block_attn = if atq.cm {
            format!("tpa_fa_cm, {} rows × {grp} query heads per workgroup, q·kᵀ on bf16 cooperative matrices, keys in tiles of 256 (HERBERT_VK_OLALA_FA_CM)", 16 / grp)
        } else if atq.fa_tq > 0 {
            format!("tpa_fa, {} rows × {grp} query heads per workgroup, keys in tiles of 256 (HERBERT_VK_OLALA_ATTN_FA, HERBERT_VK_OLALA_FA_TQ)", atq.fa_tq)
        } else if atq.atq > 0 {
            format!("tpa_attn_g, {} rows × {grp} query heads per workgroup (HERBERT_VK_OLALA_ATTN_TQ)", atq.atq)
        } else {
            "tpa_attn, a workgroup per (row, head)".into()
        };
        eprintln!("[olala] attention of a block: {block_attn}; of one row: {}", if atq.fa_dec { "tpa_fa, a workgroup per head" } else { "tpa_attn, a workgroup per head" });
        if atq.dec_kt > 0 {
            eprintln!("[olala] attention of one row from {} positions: split-K, {} keys per split (tpa_dec + tpa_dec_c; HERBERT_VK_OLALA_DEC_KT, HERBERT_VK_OLALA_DEC_MIN)", opts.dec_min, atq.dec_kt);
        }
        let emitted = kernels_mixed(&cfg, opts.capacity as u32, opts.block.max(1) as u32, opts.ex_rows, opts.ex_gemm, sg, &q4s, cm, seg, excm, atq, gram4, soft, &q8s, opts.q8_group, cmh);
        eprintln!("[olala] M recurrence: {}", if opts.m3_chunked { "chunked (m3_gram + m3_chunk) for blocks > 1 row" } else { "m3_rec, row by row (HERBERT_VK_OLALA_M3_REC=1)" });
        eprintln!("[olala] M recurrence segments: {} ({seg_from})", if seg > 0 { format!("{seg} rows (m3_ph1 + m3_segc + m3_ph3)") } else { "none, m3_chunk alone".into() });
        eprintln!("[olala] M recurrence Gram matrices: {} ({gram_from})", if gram4 { "m3_gram4, q and k as uvec4" } else { "m3_gram" });
        if let Some(d) = &opts.spv_dir {
            for (_, e) in &emitted {
                crate::spv::dump(Some(d), &e.name, &e.words);
            }
            eprintln!("[olala] {} modules written to {}", emitted.len(), d.display());
        }
        let mut pipes = HashMap::new();
        for (n, e) in &emitted {
            pipes.insert(n.clone(), Pipeline::new(&gpu, e)?);
        }
        let mut arena = Arena::new(&gpu)?;
        let bytes = |name: &str| -> Result<std::borrow::Cow<'_, [u8]>> {
            let v = st.tensor(name).map_err(|e| HerbertError::ModelLoad(format!("{name}: {e}")))?;
            if f32_names.contains(name) && v.dtype() == safetensors::Dtype::BF16 {
                return Ok(std::borrow::Cow::Owned(
                    v.data().chunks_exact(2).flat_map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16).to_le_bytes()).collect(),
                ));
            }
            Ok(std::borrow::Cow::Borrowed(v.data()))
        };
        let scalar = |name: &str| -> Result<f32> {
            let b = bytes(name)?;
            Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        // The tensors `names` one after the other in one device buffer.
        let buf = |arena: &mut Arena, names: &[&str]| -> Result<Buffer> {
            let parts: Vec<std::borrow::Cow<'_, [u8]>> = names.iter().map(|n| bytes(n)).collect::<Result<_>>()?;
            let total: usize = parts.iter().map(|p| p.len()).sum();
            let b = arena.alloc(&gpu, r16b(total), Place::DeviceOnly)?;
            let mut off = 0u64;
            for p in &parts {
                arena.upload(&gpu, b, off, p)?;
                off += p.len() as u64;
            }
            Ok(b)
        };
        let zeros = |arena: &mut Arena, n: usize| arena.alloc(&gpu, r16b(n), Place::DeviceOnly);
        // Q4_0: the candidates held in 4 bits, each concatenation of tensors (one projection) quantised as one `[rows][K]`
        // matrix (`quantize_q4` works per row: the same bytes as each tensor alone, one scales' offset), from the cache when
        // it holds it.
        let short = |n: &str| -> String {
            let s = n.strip_suffix(".weight").unwrap_or(n);
            s.rsplit('.').next().unwrap_or(s).to_string()
        };
        if opts.q4_source.is_some() && opts.q4_cache.is_some() {
            return Err(HerbertError::Config("choose --q4-source or --q4-cache".into()));
        }
        let source = opts.q4_source.is_some();
        let mut q4names: Vec<String> = held.iter().map(|(n, _, _)| n.clone()).filter(|n| if source { Q4_CANDIDATES.contains(&short(n).as_str()) } else { opts.is_q4(&short(n)) }).collect();
        q4names.sort();
        let (mut q4cache, mut q4writer, mut q4fp) = (None, None, String::new());
        if let (true, Some(path)) = (!q4names.is_empty(), opts.q4_source.as_ref().or(opts.q4_cache.as_ref())) {
            let raws: Vec<std::borrow::Cow<'_, [u8]>> = q4names.iter().map(|n| bytes(n)).collect::<Result<_>>()?;
            let mats: Vec<(String, Vec<(String, &[u8])>, usize, usize)> = q4names.iter().zip(&raws).map(|(n, r)| (n.clone(), vec![(n.clone(), &r[..])], 0, 0)).collect();
            q4fp = super::q4cache::fingerprint(&mats);
            match if path.exists() { super::q4cache::Q4Cache::open(path, &q4fp)? } else { Err("absent".to_string()) } {
                Ok(c) => {
                    eprintln!("[olala] Q4 cache {}: {} matrices", path.display(), c.len());
                    q4cache = Some(c);
                }
                Err(why) if source => return Err(HerbertError::ModelLoad(format!("--q4-source: {why}"))),
                Err(why) => {
                    eprintln!("[olala] Q4 cache {}: {why}; quantising at load, then writing it", path.display());
                    q4writer = Some(super::q4cache::Writer::create(path)?);
                }
            }
        }
        let q4writer = std::cell::RefCell::new(q4writer);
        // (matrices, read from the cache, Σw², Σ(w − Q(w))², seconds quantising)
        let q4stats = std::cell::RefCell::new((0usize, 0usize, 0f64, 0f64, 0f64));
        let q4fams = std::cell::RefCell::new(std::collections::BTreeMap::<String, (f64, f64)>::new());
        let q8bytes = std::cell::Cell::new(0usize);
        let q4bytes = std::cell::Cell::new(0usize);
        let qbuf = |arena: &mut Arena, names: &[&str]| -> Result<Buffer> {
            let key = names.join("+");
            let k = *st.tensor(names[0]).map_err(|e| HerbertError::ModelLoad(format!("{}: {e}", names[0])))?.shape().last().unwrap_or(&0);
            let parts: Vec<std::borrow::Cow<'_, [u8]>> = names.iter().map(|n| bytes(n)).collect::<Result<_>>()?;
            if opts.is_q8(&short(names[0])) {
                let group = opts.q8_group as usize;
                if !k.is_multiple_of(group) || names.iter().any(|n| f32_names.contains(*n) || !opts.is_q8(&short(n))) {
                    return Err(HerbertError::ModelLoad(format!("olala: invalid Q8 matrix {key}, k={k}")));
                }
                let raw: std::borrow::Cow<'_, [u8]> = if parts.len() == 1 {
                    std::borrow::Cow::Borrowed(&parts[0])
                } else {
                    std::borrow::Cow::Owned(parts.concat())
                };
                let data = super::quant::quantize_olala_q8(&raw, group);
                q8bytes.set(q8bytes.get() + data.len());
                let b = arena.alloc(&gpu, r16b(data.len()), Place::DeviceOnly)?;
                arena.upload(&gpu, b, 0, &data)?;
                return Ok(b);
            }
            for n in names {
                if f32_names.contains(*n) || !opts.is_q4(&short(n)) {
                    return Err(HerbertError::ModelLoad(format!("olala: {n} is no bf16 Q4 candidate")));
                }
            }
            let total: usize = parts.iter().map(|p| p.len()).sum();
            let rows = total / 2 / k;
            let mut stt = q4stats.borrow_mut();
            let (data, so, ssw, sse) = match q4cache.as_ref().and_then(|c: &super::q4cache::Q4Cache| c.get(&key, rows, k)) {
                Some((b, so, w, e)) => {
                    stt.1 += 1;
                    (std::borrow::Cow::Borrowed(b), so, w, e)
                }
                None if source => return Err(HerbertError::ModelLoad(format!("--q4-source missing matrix {key}"))),
                None => {
                    let t = std::time::Instant::now();
                    let raw: Vec<u8> = parts.iter().flat_map(|p| p.iter().copied()).collect();
                    let (b, so, w, e) = super::quant::quantize_q4(&raw, rows, k);
                    stt.4 += t.elapsed().as_secs_f64();
                    if let Some(wr) = q4writer.borrow_mut().as_mut() {
                        wr.add(&key, rows, k, so, w, e, &b)?;
                    }
                    (std::borrow::Cow::Owned(b), so, w, e)
                }
            };
            q4bytes.set(q4bytes.get() + data.len());
            assert_eq!(so, ok::q4_so_words(rows, k) as u64 * 4, "olala: {key}: scales at {so}");
            stt.0 += 1;
            stt.2 += ssw;
            stt.3 += sse;
            let mut f = q4fams.borrow_mut();
            let fam = f.entry(names.iter().map(|n| short(n)).collect::<Vec<_>>().join("+")).or_default();
            fam.0 += ssw;
            fam.1 += sse;
            let b = arena.alloc(&gpu, r16b(data.len()), Place::DeviceOnly)?;
            arena.upload(&gpu, b, 0, &data)?;
            Ok(b)
        };
        // bf16 as the checkpoint, or Q4_0 when `q`.
        let wbuf = |arena: &mut Arena, names: &[&str], q: bool| if q { qbuf(arena, names) } else { buf(arena, names) };
        let (m, a) = (cfg.mamba, cfg.attn);
        let mut layers = Vec::new();
        let mut geo = vec![0u8; cfg.layers.len() * 2 * 256];
        let mut states = Vec::new();
        for (l, kind) in cfg.layers.iter().enumerate() {
            let n = |s: &str| format!("model.layers.{l}.{s}");
            for (w, g) in ["geodesic_mixer", "geodesic_mlp"].iter().enumerate() {
                let v = [scalar(&n(&format!("{g}.scale")))?, scalar(&n(&format!("{g}.bias")))?, (l + 1) as f32, 0.0];
                let at = (l * 2 + w) * 256;
                for (i, x) in v.iter().enumerate() {
                    geo[at + i * 4..at + i * 4 + 4].copy_from_slice(&x.to_le_bytes());
                }
            }
            let one = |arena: &mut Arena, s: &str| buf(arena, &[&n(s)]);
            let mixer = match kind {
                OlalaMixer::Mamba3 => {
                    let x = MLayer {
                        proj: wbuf(&mut arena, &[&n("mixer.in_proj.weight"), &n("mixer.in_proj_dyn.weight")], q4s.contains("m_proj"))?,
                        bnw: one(&mut arena, "mixer.B_norm.norm.weight")?,
                        cnw: one(&mut arena, "mixer.C_norm.norm.weight")?,
                        bbias: one(&mut arena, "mixer.B_bias")?,
                        cbias: one(&mut arena, "mixer.C_bias")?,
                        mx: one(&mut arena, "mixer.in_proj_mimo_x")?,
                        mz: one(&mut arena, "mixer.in_proj_mimo_z")?,
                        mo: one(&mut arena, "mixer.out_proj_mimo")?,
                        d: one(&mut arena, "mixer.D")?,
                        dt_bias: one(&mut arena, "mixer.dt_bias")?,
                        s: zeros(&mut arena, m.heads * m.head_dim * m.d_state * 4)?,
                        th: zeros(&mut arena, m.heads * m.angles * 4)?,
                        kst: zeros(&mut arena, m.heads * m.rank * m.d_state * 4)?,
                        xst: zeros(&mut arena, m.heads * m.head_dim * 4)?,
                    };
                    states.extend([x.s, x.th, x.kst, x.xst]);
                    Mixer::M(x)
                }
                OlalaMixer::Attention => {
                    // `ok::v_layout`'s order: the four Q4 candidates, then the matrices that stay bf16.
                    let names = [
                        "mixer.c_q.weight",
                        "mixer.W_B_k.weight",
                        "mixer.W_B_v.weight",
                        "gate_proj.weight",
                        "mixer.W_A_k.weight",
                        "mixer.W_A_v.weight",
                        "mixer.shift_proj_k.weight",
                        "mixer.shift_proj_v.weight",
                        "mixer.lambda_proj.weight",
                    ];
                    let names: Vec<String> = names.iter().map(|s| n(s)).collect();
                    let refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
                    // 256 rows past the capacity: tpa_fa_cm reads whole tiles of 16 keys (zeros, never used).
                    let kv = (opts.capacity + 256) * a.kv_heads * a.head_dim * 2;
                    let vq = q4s.contains("v_proj");
                    let x = VLayer {
                        proj: if vq { qbuf(&mut arena, &refs[..4])? } else { buf(&mut arena, &refs)? },
                        proj16: if vq { Some(buf(&mut arena, &refs[4..])?) } else { None },
                        qnw: one(&mut arena, "mixer.q_norm.norm.weight")?,
                        knw: one(&mut arena, "mixer.k_norm.norm.weight")?,
                        scaler: one(&mut arena, "mixer.softmax_scaler")?,
                        kc: zeros(&mut arena, kv)?,
                        vc: zeros(&mut arena, kv)?,
                        carry: zeros(&mut arena, 2 * a.kv_heads * a.head_dim * 2)?,
                    };
                    states.push(x.carry);
                    Mixer::V(x)
                }
            };
            layers.push(Layer {
                mixer,
                mixer_proj: wbuf(&mut arena, &[&n("mixer_proj.weight")], q4s.contains("m_out"))?,
                gate: one(&mut arena, "mlp.moe_gate.weight")?,
                ebias: one(&mut arena, "mlp.expert_bias")?,
                down: wbuf(&mut arena, &[&n("mlp.down_proj.weight")], q4s.contains("down"))?,
                up: wbuf(&mut arena, &[&n("mlp.up_proj.weight")], q4s.contains("up"))?,
                w_in: wbuf(&mut arena, &[&n("mlp.experts.experts.weight")], q4s.contains("ex_in"))?,
                w_out: wbuf(&mut arena, &[&n("mlp.experts.output_experts.weight")], q4s.contains("ex_out"))?,
                fc1: wbuf(&mut arena, &[&n("mlp.shared_experts.fc_1.weight")], q4s.contains("fc1"))?,
                fc2: wbuf(&mut arena, &[&n("mlp.shared_experts.fc_2.weight")], q4s.contains("fc2"))?,
            });
        }
        let embedding = buf(&mut arena, &["model.embedding.weight"])?;
        let lm_head = wbuf(&mut arena, &["lm_head.weight"], q4s.contains("head"))?;
        eprintln!("[olala] packed bytes Q4={} Q8={} group={} families={:?}", q4bytes.get(), q8bytes.get(), opts.q8_group, opts.q8);
        if q4bytes.get() > 0 {
            let (nm, from_cache, ssw, sse, secs) = *q4stats.borrow();
            let kept: Vec<&str> = Q4_CANDIDATES.iter().copied().filter(|c| !opts.is_q4(c) && !opts.is_q8(c)).collect();
            eprintln!(
                "[olala] Q4_0: {nm} matrices ({from_cache} from the cache, {} quantised in {secs:.1} s), ‖W − Q(W)‖/‖W‖ {:.4}; kept bf16 among the candidates: {}",
                nm - from_cache,
                (sse / ssw).sqrt(),
                if kept.is_empty() { "none".to_string() } else { kept.join(", ") }
            );
            for (fam, (w, e)) in q4fams.borrow().iter() {
                eprintln!("[olala] Q4_0 {fam}: ‖W − Q(W)‖/‖W‖ {:.4}", (e / w).sqrt());
            }
            if let Some(wr) = q4writer.borrow_mut().take() {
                let bytes = wr.finish(&q4fp)?;
                eprintln!("[olala] Q4 cache written: {bytes} bytes");
            }
        }
        let geo = arena.alloc_with(&gpu, &geo, Place::DeviceOnly)?;
        drop(map);
        let s = Self::scratch(&gpu, &mut arena, &cfg, opts)?;
        let load_seconds = t0.elapsed().as_secs_f64();
        eprintln!("[olala] {:.2} GiB on the device, loaded in {load_seconds:.1} s; {}", arena.device_bytes as f64 / (1u64 << 30) as f64, gpu.budget_line());
        let mut e = OlalaEngine { cfg, opts: opts.clone(), gpu, arena, pipes, layers, embedding, lm_head, geo, s, states, align, pos: 0, dump: None, dump_rows: 0, gpu_seconds: 0.0, load_seconds, layer_row_seconds: None, submits: 0, prof: None, cm, excm, atq };
        if std::env::var("HERBERT_VK_OLALA_PROFILE").is_ok_and(|v| v == "1") {
            let pool = unsafe {
                e.gpu.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(PROF_CAP), None)
            }
            .map_err(|r| HerbertError::Backend(format!("olala: create_query_pool: {r}")))?;
            e.prof = Some(Prof { pool, cap: PROF_CAP });
            eprintln!("[olala] profile: a GPU timestamp after every dispatch of a multi-row block (HERBERT_VK_OLALA_PROFILE=1)");
        }
        e.reset()?;
        Ok(e)
    }

    fn scratch(gpu: &Gpu, arena: &mut Arena, c: &OlalaConfig, o: &OlalaOptions) -> Result<Scratch> {
        let t = o.block.max(1);
        let (d, m, a, e) = (c.hidden_size, c.mamba, c.attn, c.moe);
        let vl = ok::v_layout(c);
        let mut dev = |n: usize| arena.alloc(gpu, r16b(n), Place::DeviceOnly);
        let s = Scratch {
            params: Buffer { buf: vk::Buffer::null(), size: 0, ptr: std::ptr::null_mut() },
            ids: Buffer { buf: vk::Buffer::null(), size: 0, ptr: std::ptr::null_mut() },
            logits: Buffer { buf: vk::Buffer::null(), size: 0, ptr: std::ptr::null_mut() },
            h: dev(t * d * 2)?,
            y: dev(t * d * 2)?,
            proj: dev(t * ok::m_proj_width(c).max(vl.width) * 2)?,
            th: dev(t * m.heads * m.angles * 4)?,
            sc: dev(t * m.heads * 4 * 4)?,
            kb: dev(t * m.heads * m.rank * m.d_state * 4)?,
            qb: dev(t * m.heads * m.rank * m.d_state * 4)?,
            gw: dev(ok::m3_gram_floats(c, t as u32) * 4)?,
            lseg: dev(if o.m3_seg.unwrap_or(0) > 0 { t.div_ceil(o.m3_seg.unwrap_or(0) as usize) * m.heads * m.head_dim * m.d_state * 4 } else { 16 })?,
            pseg: dev(if o.m3_seg.unwrap_or(0) > 0 { t.div_ceil(o.m3_seg.unwrap_or(0) as usize) * m.heads * 4 } else { 16 })?,
            etab: dev(ok::ex_table_words(c, t as u32, o.ex_rows).max(ok::ex_table_words(c, t as u32, ok::EX_CM_RT)) * 4)?,
            mo: dev(t * m.inner().max(a.signal_heads * a.head_dim) * 2)?,
            raw: dev((t + 1) * 2 * a.kv_heads * a.head_dim * 2)?,
            q: dev(t * a.q_heads * a.head_dim * 2)?,
            o: dev(t * a.q_heads * a.head_dim * 2)?,
            dpart: dev(if o.dec_kt > 0 { a.q_heads * o.capacity.div_ceil(o.dec_kt.min(256) as usize) * ok::tpa_dec_stride(c) as usize * 4 } else { 16 })?,
            score: dev(t * e.experts * 4)?,
            rids: dev(t * e.top_k * 4)?,
            rp: dev(t * e.top_k * 4)?,
            x0: dev(t * e.latent * 2)?,
            hid: dev(t * e.top_k * e.inter * 2)?,
            eo: dev(t * e.top_k * e.latent * 2)?,
            r: dev(t * e.latent * 2)?,
            rup: dev(t * d * 2)?,
            sh1: dev(t * e.shared_inter * 2)?,
            sh2: dev(t * d * 2)?,
        };
        Ok(Scratch {
            params: arena.alloc(gpu, 16, Place::Host)?,
            ids: arena.alloc(gpu, r16b(t * 4), Place::Host)?,
            logits: arena.alloc(gpu, r16b(c.vocab_size * 4), Place::Host)?,
            ..s
        })
    }

    /// Zero the states (S, θ, k', x', the V carries), position 0.
    pub fn reset(&mut self) -> Result<()> {
        let g = &self.gpu;
        let st = &self.states;
        g.run_once(|cb| {
            for b in st {
                unsafe { g.device.cmd_fill_buffer(cb, b.buf, 0, vk::WHOLE_SIZE, 0) };
            }
        })?;
        self.pos = 0;
        Ok(())
    }

    /// Keep the hidden state of every row after each block (and the embedding), `rows` rows: `[blocks + 1][rows][d]` bf16.
    pub fn keep_hidden(&mut self, rows: usize) -> Result<()> {
        let n = (self.cfg.layers.len() + 1) * rows * self.cfg.hidden_size * 2;
        self.dump = Some(self.arena.alloc(&self.gpu, r16b(n), Place::Host)?);
        self.dump_rows = rows;
        Ok(())
    }

    /// The hidden states kept by [`Self::keep_hidden`], f32 `[blocks + 1][rows][d]`.
    pub fn hidden(&self) -> Vec<f32> {
        let b = self.dump.expect("keep_hidden first");
        let n = (self.cfg.layers.len() + 1) * self.dump_rows * self.cfg.hidden_size;
        // SAFETY: the buffer is mapped and holds n bf16; the device is idle.
        let v = unsafe { std::slice::from_raw_parts(b.ptr as *const u16, n) };
        v.iter().map(|&x| f32::from_bits((x as u32) << 16)).collect()
    }

    /// Runs `ids` from the current position in blocks of at most `block` rows; the logits (f32) of the last row.
    pub fn forward(&mut self, ids: &[u32]) -> Result<&[f32]> {
        if self.pos + ids.len() > self.opts.capacity {
            return Err(HerbertError::Backend(format!("olala: position {} past the capacity {}", self.pos + ids.len(), self.opts.capacity)));
        }
        for chunk in ids.chunks(self.opts.block.max(1)) {
            self.block(chunk)?;
        }
        // SAFETY: mapped, vocab f32, the device idle.
        Ok(unsafe { std::slice::from_raw_parts(self.s.logits.ptr as *const f32, self.cfg.vocab_size) })
    }

    fn part(&self, b: Buffer, off: u64, size: u64) -> Range {
        assert!(off.is_multiple_of(self.align), "olala: offset {off} not a multiple of the device's {} bytes", self.align);
        Range::part(b, off, size)
    }

    fn block(&mut self, ids: &[u32]) -> Result<()> {
        let t = ids.len();
        let (c, s) = (&self.cfg, &self.s);
        let (d, m, a, e) = (c.hidden_size, c.mamba, c.attn, c.moe);
        // SAFETY: mapped host buffers, the device idle between blocks.
        unsafe {
            let w = s.params.ptr as *mut u32;
            *w = t as u32;
            *w.add(1) = self.pos as u32;
            *w.add(2) = (t * e.top_k) as u32;
            *w.add(3) = 1;
            std::ptr::copy_nonoverlapping(ids.as_ptr(), s.ids.ptr as *mut u32, t);
        }
        let g = &self.gpu;
        let p = &self.pipes;
        let w = Range::whole;
        let tt = t as u32;
        let gemm = self.opts.gemm && t > 1;
        // Layers per submission: the GPU runs the block as several jobs, back to back (no wait between them; each dispatch
        // ends on a barrier, which holds across command buffers of the queue), so that none outlasts a driver's watchdog.
        let nl = self.layers.len();
        let per = if t == 1 {
            nl
        } else {
            match self.opts.submit_layers {
                Some(0) => nl,
                Some(n) => n,
                None => match self.layer_row_seconds {
                    Some(sec) => ((self.opts.submit_budget / (sec * t as f64)) as usize).max(1),
                    None => 1,
                },
            }
        };
        let mut done_cbs = Vec::new();
        let mut t_first = None;
        let cb = std::cell::Cell::new(g.begin(true)?);
        let prof = if t > 1 { self.prof.as_ref() } else { None };
        let stamps = std::cell::RefCell::new(Vec::<String>::new());
        if let Some(pr) = prof {
            unsafe {
                g.device.cmd_reset_query_pool(cb.get(), pr.pool, 0, pr.cap);
                g.device.cmd_write_timestamp(cb.get(), vk::PipelineStageFlags::BOTTOM_OF_PIPE, pr.pool, 0);
            }
        }
        let run = |name: &str, r: &[Range], groups: u32| {
            p[name].dispatch(g, cb.get(), r, groups);
            if let Some(pr) = prof {
                let mut st = stamps.borrow_mut();
                if (st.len() as u32) + 1 < pr.cap {
                    st.push(name.to_string());
                    unsafe { g.device.cmd_write_timestamp(cb.get(), vk::PipelineStageFlags::BOTTOM_OF_PIPE, pr.pool, st.len() as u32) };
                }
            }
        };
        let lin = |name: &str, n: usize, wt: Buffer, x: Range, y: Range| {
            if gemm {
                let groups = if self.cm > 0 && name != "router" { ok::gemm_cm_groups(n as u32, tt, self.cm) } else { ok::gemm_groups(n as u32, tt) };
                run(&format!("{name}_gemm"), &[w(s.params), x, w(wt), y], groups);
            } else {
                run(&format!("{name}_lin"), &[w(s.params), x, w(wt), y], ok::linear_groups(n as u32, tt));
            }
        };
        let dump_at = |slot: usize| {
            if let Some(db) = self.dump {
                let rows = self.dump_rows;
                if self.pos + t <= rows {
                    let row = (d * 2) as u64;
                    let off = (slot * rows + self.pos) as u64 * row;
                    run("dump", &[w(s.params), self.part(s.h, 0, t as u64 * row), self.part(db, off, t as u64 * row)], (tt * d as u32 / 2).div_ceil(256));
                }
            }
        };
        run("embed", &[w(s.params), w(s.ids), w(self.embedding), w(s.h)], tt);
        dump_at(0);
        for (l, layer) in self.layers.iter().enumerate() {
            match &layer.mixer {
                Mixer::M(x) => {
                    lin("m_proj", ok::m_proj_width(c), x.proj, w(s.h), w(s.proj));
                    run("m3_scan", &[w(s.params), w(s.proj), w(x.dt_bias), w(x.th), w(s.th), w(s.sc)], m.heads as u32);
                    run("m3_qk", &[w(s.params), w(s.proj), w(s.th), w(x.bnw), w(x.cnw), w(x.bbias), w(x.cbias), w(s.kb), w(s.qb)], (m.heads * t) as u32);
                    if t > 1 && self.opts.m3_chunked {
                        run("m3_gram", &[w(s.params), w(s.sc), w(s.kb), w(s.qb), w(s.gw)], m.heads as u32 * ok::m3_chunks(tt));
                        let seg = self.opts.m3_seg.unwrap_or(0);
                        let base = [w(s.params), w(s.proj), w(s.sc), w(s.kb), w(s.qb), w(x.mx), w(x.mz), w(x.mo), w(x.d), w(x.s), w(x.kst), w(x.xst), w(s.mo), w(s.gw)];
                        let wg = (m.heads * m.head_dim) as u32 / ok::m3_pg();
                        if seg > 0 && tt > seg {
                            let mut r = base.to_vec();
                            r.extend([w(s.lseg), w(s.pseg)]);
                            let ns = tt.div_ceil(seg);
                            run("m3_ph1", &r, wg * ns);
                            run("m3_segc", &[w(s.params), w(x.s), w(s.lseg), w(s.pseg)], ((m.heads * m.head_dim * m.d_state) as u32).div_ceil(256));
                            run("m3_ph3", &r, wg * ns);
                        } else {
                            run("m3_chunk", &base, wg);
                        }
                    } else {
                        run(
                            "m3_rec",
                            &[w(s.params), w(s.proj), w(s.sc), w(s.kb), w(s.qb), w(x.mx), w(x.mz), w(x.mo), w(x.d), w(x.s), w(x.kst), w(x.xst), w(s.mo)],
                            (m.heads * m.head_dim / 8) as u32,
                        );
                    }
                    run("m3_carry", &[w(s.params), w(s.proj), w(s.kb), w(x.kst), w(x.xst)], m.heads as u32);
                    lin("m_out", d, layer.mixer_proj, w(s.mo), w(s.y));
                }
                Mixer::V(x) => {
                    let cw = (a.kv_heads * a.head_dim * 4) as u64;
                    let words = (a.kv_heads * a.head_dim) as u32;
                    let vl = ok::v_layout(c);
                    match x.proj16 {
                        Some(p16) => {
                            lin("v_proj", vl.ak, x.proj, w(s.h), w(s.proj));
                            lin("v_proj16", vl.width - vl.ak, p16, w(s.h), w(s.proj));
                        }
                        None => lin("v_proj", vl.width, x.proj, w(s.h), w(s.proj)),
                    }
                    run("carry", &[w(x.carry), self.part(s.raw, 0, cw)], words.div_ceil(256));
                    run("tpa_raw", &[w(s.params), w(s.proj), w(s.raw)], tt);
                    run("carry", &[self.part(s.raw, t as u64 * cw, cw), w(x.carry)], words.div_ceil(256));
                    run("tpa_kq", &[w(s.params), w(s.proj), w(s.raw), w(x.qnw), w(x.knw), w(x.scaler), w(x.kc), w(x.vc), w(s.q)], tt);
                    if self.atq.dec_kt > 0 && tt == 1 && self.pos + 1 >= self.opts.dec_min {
                        let ns = (self.pos as u32 + 1).div_ceil(self.atq.dec_kt);
                        run("tpa_dec", &[w(s.params), w(s.q), w(x.kc), w(x.vc), w(s.dpart)], ns * a.kv_heads as u32);
                        run("tpa_dec_c", &[w(s.params), w(s.dpart), w(s.o)], a.q_heads as u32);
                    } else if self.atq.cm && tt > 1 {
                        let rows = 16 / a.group() as u32;
                        run("tpa_fa_cm", &[w(s.params), w(s.q), w(x.kc), w(x.vc), w(s.o), w(s.q)], tt.div_ceil(rows) * a.kv_heads as u32);
                    } else if self.atq.fa_tq > 0 && tt > 1 && self.atq.fo_min > 0 && self.pos + t > self.atq.fo_min {
                        run("tpa_fo", &[w(s.params), w(s.q), w(x.kc), w(x.vc), w(s.o)], tt.div_ceil(self.atq.fa_tq) * a.kv_heads as u32);
                    } else if self.atq.fa_tq > 0 && tt > 1 {
                        run("tpa_fa", &[w(s.params), w(s.q), w(x.kc), w(x.vc), w(s.o)], tt.div_ceil(self.atq.fa_tq) * a.kv_heads as u32);
                    } else if self.atq.atq > 0 && tt > 1 {
                        run("tpa_attn_g", &[w(s.params), w(s.q), w(x.kc), w(x.vc), w(s.o)], tt.div_ceil(self.atq.atq) * a.kv_heads as u32);
                    } else if self.atq.fa_dec || !self.atq.old {
                        run("tpa_fa1", &[w(s.params), w(s.q), w(x.kc), w(x.vc), w(s.o)], tt * a.q_heads as u32);
                    } else {
                        run("tpa_attn", &[w(s.params), w(s.q), w(x.kc), w(x.vc), w(s.o)], tt * a.q_heads as u32);
                    }
                    run("tpa_out", &[w(s.params), w(s.proj), w(s.o), w(s.mo)], tt);
                    lin("v_out", d, layer.mixer_proj, w(s.mo), w(s.y));
                }
            }
            let geo = |which: usize| self.part(self.geo, ((l * 2 + which) * 256) as u64, 16);
            run("geo", &[w(s.params), w(s.h), w(s.y), geo(0)], tt);
            lin("router", e.experts, layer.gate, w(s.h), w(s.score));
            run("moe_route", &[w(s.params), w(s.score), w(layer.ebias), w(s.rids), w(s.rp)], tt);
            lin("down", e.latent, layer.down, w(s.h), w(s.x0));
            let pairs = tt * e.top_k as u32;
            if gemm && self.excm {
                let tiles = ok::ex_tiles_max(pairs, e.experts as u32, ok::EX_CM_RT);
                run("moe_sort16", &[w(s.params), w(s.rids), w(s.etab)], 1);
                run("ex_in_c", &[w(s.params), w(s.x0), w(layer.w_in), w(s.hid), w(s.etab)], tiles * (e.inter as u32).div_ceil(64));
                run("ex_out_c", &[w(s.params), w(s.hid), w(layer.w_out), w(s.eo), w(s.etab)], tiles * (e.latent as u32).div_ceil(64));
            } else if gemm && self.opts.ex_grouped {
                let tiles = ok::ex_tiles_max(pairs, e.experts as u32, self.opts.ex_rows);
                run("moe_sort", &[w(s.params), w(s.rids), w(s.etab)], 1);
                let nt = |n: usize| if self.opts.ex_gemm { (n as u32).div_ceil(ok::GT) } else { (n as u32).div_ceil(ok::LIN_ROWS) };
                run("ex_in_g", &[w(s.params), w(s.x0), w(layer.w_in), w(s.hid), w(s.etab)], tiles * nt(e.inter));
                run("ex_out_g", &[w(s.params), w(s.hid), w(layer.w_out), w(s.eo), w(s.etab)], tiles * nt(e.latent));
            } else {
                run("ex_in", &[w(s.params), w(s.x0), w(layer.w_in), w(s.hid), w(s.rids)], ok::linear_groups(e.inter as u32, pairs));
                run("ex_out", &[w(s.params), w(s.hid), w(layer.w_out), w(s.eo), w(s.rids)], ok::linear_groups(e.latent as u32, pairs));
            }
            run("moe_combine", &[w(s.params), w(s.rids), w(s.rp), w(s.eo), w(s.r)], tt);
            lin("up", d, layer.up, w(s.r), w(s.rup));
            lin("fc1", e.shared_inter, layer.fc1, w(s.h), w(s.sh1));
            lin("fc2", d, layer.fc2, w(s.sh1), w(s.sh2));
            run("add", &[w(s.params), w(s.sh2), w(s.rup), w(s.y)], (tt * d as u32).div_ceil(256));
            run("geo", &[w(s.params), w(s.h), w(s.y), geo(1)], tt);
            dump_at(l + 1);
            if (l + 1) % per == 0 && l + 1 < nl {
                g.end(cb.get())?;
                t_first.get_or_insert_with(std::time::Instant::now);
                g.submit(&[cb.get()], false)?;
                done_cbs.push(cb.get());
                cb.set(g.begin(true)?);
            }
        }
        let cb = cb.get();
        let last = self.part(s.h, ((t - 1) * d * 2) as u64, (d * 2) as u64);
        run("head", &[w(s.params), last, w(self.lm_head), w(s.logits)], ok::linear_groups(c.vocab_size as u32, 1));
        g.barrier_to_host(cb);
        g.end(cb)?;
        let t0 = t_first.unwrap_or_else(std::time::Instant::now);
        let r = g.submit_wait(cb);
        let elapsed = t0.elapsed().as_secs_f64();
        g.free(cb);
        for c in done_cbs.iter().copied() {
            g.free(c);
        }
        r?;
        if let Some(pr) = prof {
            let names = stamps.borrow();
            let mut ts = vec![0u64; names.len() + 1];
            unsafe { g.device.get_query_pool_results(pr.pool, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }
                .map_err(|r| HerbertError::Backend(format!("olala: get_query_pool_results: {r}")))?;
            let mut acc: Vec<(String, f64, u32)> = Vec::new();
            for (i, n) in names.iter().enumerate() {
                let dt = g.stamp_seconds(ts[i], ts[i + 1]);
                match acc.iter_mut().find(|a| &a.0 == n) {
                    Some(a) => {
                        a.1 += dt;
                        a.2 += 1;
                    }
                    None => acc.push((n.clone(), dt, 1)),
                }
            }
            let total: f64 = acc.iter().map(|a| a.1).sum();
            acc.sort_by(|a, b| b.1.total_cmp(&a.1));
            eprintln!("[prof] block of {t} rows: GPU {:.3} ms over {} dispatches", total * 1e3, names.len());
            for (n, sec, k) in &acc {
                eprintln!("[prof] {n:<14} {:8.3} ms {:5.1} % x{k}", sec * 1e3, 100.0 * sec / total);
            }
        }
        self.submits += done_cbs.len() + 1;
        self.gpu_seconds += elapsed;
        if t > 1 {
            self.layer_row_seconds = Some(elapsed / (nl * t) as f64);
        }
        self.pos += t;
        Ok(())
    }
}

impl Drop for OlalaEngine {
    fn drop(&mut self) {
        unsafe { self.gpu.device.device_wait_idle().ok() };
        for p in self.pipes.values() {
            p.destroy(&self.gpu);
        }
        if let Some(pr) = &self.prof {
            unsafe { self.gpu.device.destroy_query_pool(pr.pool, None) };
        }
        self.arena.destroy(&self.gpu);
    }
}
