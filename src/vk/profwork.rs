//! `--profile`: what a timed kernel moves and computes, read from its pipeline's name, beside the G31's measured peaks.
//!
//! Only the weight-bound kernels are estimated: the prefill's GEMMs (`gemm_coop_q4_KxN…`, `gemm_coop_KxN…`, `gemm_q4khr…`)
//! and the decode's matvecs (`matvec_…_KxN…`, `pair_…__…`). Bytes are the weights read once per dispatch (Q4_0: 18 bytes
//! per 32 values, the 16-bit copies 2 bytes a value; `exE` matvecs read E experts' slices; a segment GEMM reads at most
//! `min(experts, rows · top_k)` experts); useful operations are `2 · m · K · N` (a segment GEMM: `m · top_k` rows), the rows
//! a dense GEMM pads its last row tile with (`block_m` from the tile in the name) counted apart. Activations, scales of
//! the 16-bit copies and the output are not counted: the GB/s are a lower bound of what the kernel moves.
//!
//! Peaks of the Intel Battlemage G31 (Mesa 26.0.8): `herbert-vk-probe --peak` 174.0 int8 TOPS and 86.5 f16 TFLOPS;
//! read bandwidth 589.5 GB/s, reached only past ≈ 25 MB a dispatch: [`read_peak`] interpolates the read sweep of
//! `2026-12-03-vk-g31-q4-matvec/q4/sweep*.log` (best of the group counts, per size) on the logarithm of the size.

/// Read bandwidth of the G31 past ≈ 25 MB a dispatch (`bw-vk.log`), GB/s.
pub const READ_PEAK: f64 = 589.5;
/// f16 → f32 cooperative matrices (`herbert-vk-probe --peak`), TFLOPS.
pub const F16_PEAK: f64 = 86.5;
/// int8 cooperative matrices, TOPS.
pub const I8_PEAK: f64 = 174.0;

/// `(MiB read by one dispatch, best GB/s)` of the read sweep (Q4_0 matrices of the probe's shapes).
const SWEEP: [(f64, f64); 13] = [
    (0.193, 76.0),
    (1.063, 260.0),
    (2.127, 363.0),
    (3.19, 414.0),
    (4.25, 453.0),
    (6.38, 491.0),
    (8.5, 513.0),
    (12.375, 534.0),
    (13.92, 536.0),
    (24.75, 551.0),
    (36.9, 564.0),
    (99.0, 577.0),
    (396.0, 588.0),
];

/// The best read bandwidth measured for a dispatch reading `bytes`, GB/s (log-linear between the sweep's sizes).
pub fn read_peak(bytes: f64) -> f64 {
    let mib = bytes / 1048576.0;
    if mib <= SWEEP[0].0 {
        return SWEEP[0].1 * mib / SWEEP[0].0;
    }
    for w in SWEEP.windows(2) {
        let ((a, ga), (b, gb)) = (w[0], w[1]);
        if mib <= b {
            let t = (mib.ln() - a.ln()) / (b.ln() - a.ln());
            return ga + t * (gb - ga);
        }
    }
    READ_PEAK
}

/// What one dispatch of a kernel reads and computes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Work {
    /// Weight bytes read.
    pub bytes: f64,
    /// Useful operations (multiply and add counted apart), 0 for a matvec.
    pub ops: f64,
    /// Operations on the rows a dense GEMM's last row tile pads with.
    pub pad_ops: f64,
    /// An int8 GEMM (its peak is [`I8_PEAK`]), else f16.
    pub int8: bool,
}

/// The first `KxN` of a name.
fn dims(name: &str) -> Option<(f64, f64)> {
    name.split('_').find_map(|t| {
        let (a, b) = t.split_once('x')?;
        Some((a.parse::<u32>().ok()? as f64, b.parse::<u32>().ok()? as f64))
    })
}

/// The number after `tag` in one of the name's `_` fields (`ex8` → 8).
fn field(name: &str, tag: &str) -> Option<u32> {
    name.split('_').find_map(|t| {
        let rest = t.strip_prefix(tag)?;
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        digits.parse().ok()
    })
}

/// The rows of a cooperative GEMM's row tile: `t{mt}x{nt}x{kt}_{a}x{b}_{c}x{d}` → `mt · a · c`.
fn block_m(name: &str) -> Option<f64> {
    let f: Vec<&str> = name.split('_').collect();
    let i = f.iter().position(|t| t.starts_with('t') && t[1..].split('x').count() == 3 && t[1..].split('x').all(|d| d.parse::<u32>().is_ok()))?;
    let mt: f64 = f[i][1..].split('x').next()?.parse().ok()?;
    let a = f.get(i + 1)?.split_once('x')?.0.parse::<f64>().ok()?;
    let c = f.get(i + 2)?.split_once('x')?.0.parse::<f64>().ok()?;
    Some(mt * a * c)
}

/// The work of one dispatch of the kernel `name` over a step of `rows` rows (`top_k` experts a row), `None` for a kernel
/// that is not a weight-bound GEMM or matvec.
pub fn work(name: &str, rows: usize, top_k: usize) -> Option<Work> {
    // The MTP verification's matvecs over R rows (`rowsR_…`, `MvOpt.inputs`): the weights read once for the R rows.
    if let Some(rest) = name.strip_prefix("rows") {
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Some(inner) = rest[digits.len()..].strip_prefix('_').filter(|_| !digits.is_empty()) {
            return work(inner, rows, top_k);
        }
    }
    if let Some(rest) = name.strip_prefix("pair_") {
        let (a, b) = rest.split_once("__")?;
        let (wa, wb) = (work(a, rows, top_k), work(b, rows, top_k));
        if wa.is_none() && wb.is_none() {
            return None;
        }
        let (wa, wb) = (wa.unwrap_or_default(), wb.unwrap_or_default());
        return Some(Work { bytes: wa.bytes + wb.bytes, ops: wa.ops + wb.ops, pad_ops: wa.pad_ops + wb.pad_ops, int8: false });
    }
    let (k, n) = dims(name)?;
    let q4 = k * n * 18.0 / 32.0;
    let m = rows as f64;
    if name.starts_with("gemm_") {
        let q = name.starts_with("gemm_coop_q4") || name.starts_with("gemm_q4");
        let int8 = name.starts_with("gemm_q4khr") || name.starts_with("gemm_q4_khr") || name.starts_with("gemm_u8");
        let per = if q { q4 } else { k * n * 2.0 };
        if let Some(experts) = field(name, "seg").filter(|&e| e > 0) {
            let pairs = m * top_k as f64;
            return Some(Work { bytes: per * pairs.min(experts as f64), ops: 2.0 * pairs * k * n, pad_ops: 0.0, int8 });
        }
        let pad = block_m(name).map_or(0.0, |bm| (m / bm).ceil() * bm - m);
        return Some(Work { bytes: per, ops: 2.0 * m * k * n, pad_ops: 2.0 * pad * k * n, int8 });
    }
    if name.starts_with("matvec") {
        let per = if name.contains("_q4m") || name.contains("_q4_") { q4 } else { k * n * 2.0 };
        let e = field(name, "ex").unwrap_or(1) as f64;
        return Some(Work { bytes: per * e, ops: 0.0, pad_ops: 0.0, int8: false });
    }
    None
}

/// The columns `--profile` prints after a kernel's line: `calls` dispatches of `name` took `secs` in a step of `rows` rows.
pub fn columns(name: &str, rows: usize, top_k: usize, calls: usize, secs: f64) -> String {
    let Some(w) = work(name, rows, top_k) else { return String::new() };
    if secs <= 0.0 || calls == 0 {
        return String::new();
    }
    let per = secs / calls as f64;
    let gbs = w.bytes / per / 1e9;
    let at = read_peak(w.bytes);
    let mut s = format!("  | {:.2} MB {:>6.1} GB/s = {:>5.1} % of {:.0} (peak at its size), {:>4.1} % of {READ_PEAK}", w.bytes / 1e6, gbs, 100.0 * gbs / at, at, 100.0 * gbs / READ_PEAK);
    if w.ops > 0.0 {
        let t = w.ops / per / 1e12;
        let peak = if w.int8 { I8_PEAK } else { F16_PEAK };
        s.push_str(&format!(" | {:.2} {} = {:.2} % of {peak}", t, if w.int8 { "TOPS" } else { "TFLOPS" }, 100.0 * t / peak));
        if w.pad_ops > 0.0 {
            s.push_str(&format!(" (+{:.0} % on padded rows)", 100.0 * w.pad_ops / w.ops));
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        let w = work("gemm_coop_q4_2048x12352_h_t8x16x16_2x2_2x2_st2_u0_sg16", 30, 8).unwrap();
        assert_eq!(w.bytes, 2048.0 * 12352.0 * 18.0 / 32.0);
        assert_eq!(w.ops, 2.0 * 30.0 * 2048.0 * 12352.0);
        assert_eq!(w.pad_ops, 2.0 * 2.0 * 2048.0 * 12352.0);
        let s = work("gemm_coop_q4_2048x1024_h_t8x16x16_2x2_2x4_st2_seg256_u0_sg16", 30, 8).unwrap();
        assert_eq!(s.bytes, 240.0 * 2048.0 * 1024.0 * 18.0 / 32.0);
        let s = work("gemm_coop_q4_2048x1024_h_t8x16x16_2x2_2x4_st2_seg256_u0_sg16", 1184, 8).unwrap();
        assert_eq!(s.bytes, 256.0 * 2048.0 * 1024.0 * 18.0 / 32.0);
        let p = work("pair_matvec_plain_2048x1024_bf16_r2_q4m_ex8s0r2048_glu__matvec_plain_512x2048_bf16_r2_q4m_sg32", 1, 8).unwrap();
        assert_eq!(p.bytes, (8.0 * 2048.0 * 1024.0 + 512.0 * 2048.0) * 18.0 / 32.0);
        let r = work("pair_matvec_2048x256_bf16_r1__matvec_plain_2048x1024_bf16_r2_q4m_glu_sg32", 1, 8).unwrap();
        assert_eq!(r.bytes, 2048.0 * 256.0 * 2.0 + 2048.0 * 1024.0 * 18.0 / 32.0);
        assert!(work("dn_recurrence_k16v32_c16s16_sg32", 1, 8).is_none());
        let v = work("rows2_matvec_plain_2048x12352_bf16_r2_q4m_sg32", 2, 8).unwrap();
        assert_eq!(v.bytes, 2048.0 * 12352.0 * 18.0 / 32.0);
        assert!(work("rows_x", 2, 8).is_none());
        assert!((read_peak(12.375 * 1048576.0) - 534.0).abs() < 1e-9);
        assert!(read_peak(1e9) == READ_PEAK);
    }
}
