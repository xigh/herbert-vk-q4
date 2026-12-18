//! Unit tests of the Olala kernels (`olala_kernels`) against a CPU f64 reference, on the device named by
//! `HERBERT_VK_DEVICE` (default `nvidia`; never llvmpipe). Run with `--test-threads=1`.

use super::context::Gpu;
use super::memory::{Arena, Buffer, Place};
use super::olala_kernels::{self as ok, Epi};
use super::pipeline::{Pipeline, Range};

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

fn rb(f: f64) -> u16 {
    half::bf16::from_f64(f).to_bits()
}
fn bf(h: u16) -> f64 {
    f32::from_bits((h as u32) << 16) as f64
}

struct H {
    gpu: Gpu,
    arena: Arena,
}

impl H {
    /// The device of `HERBERT_VK_DEVICE` (NVIDIA by default); `None`, the test skipped, where there is none (as the other
    /// tests that need a device or a model).
    fn new() -> Option<H> {
        let dev = std::env::var("HERBERT_VK_DEVICE").unwrap_or_else(|_| "nvidia".into());
        let gpu = match Gpu::open(Some(&dev), None) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("SKIPPED: no Vulkan device {dev:?} ({e}); HERBERT_VK_DEVICE picks another");
                return None;
            }
        };
        eprintln!("[gpu] {}", gpu.summary());
        let arena = Arena::new(&gpu).unwrap();
        Some(H { gpu, arena })
    }
    fn up(&mut self, bytes: &[u8]) -> Buffer {
        let b = self.arena.alloc(&self.gpu, (bytes.len().max(16) as u64).next_multiple_of(16), Place::Host).unwrap();
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), b.ptr, bytes.len()) };
        b
    }
    fn up16(&mut self, v: &[u16]) -> Buffer {
        self.up(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }
    fn upf(&mut self, v: &[f32]) -> Buffer {
        self.up(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }
    fn upu(&mut self, v: &[u32]) -> Buffer {
        self.up(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }
    fn run(&mut self, e: &super::types::Emitted, b: &[Buffer], groups: u32) {
        let p = Pipeline::new(&self.gpu, e).unwrap();
        let r: Vec<Range> = b.iter().map(|&x| Range::whole(x)).collect();
        let g = &self.gpu;
        g.run_once(|cb| {
            p.dispatch(g, cb, &r, groups);
            g.barrier_to_host(cb);
        })
        .unwrap();
        p.destroy(g);
    }
    fn down16(b: Buffer, n: usize) -> Vec<f64> {
        unsafe { std::slice::from_raw_parts(b.ptr as *const u16, n) }.iter().map(|&x| bf(x)).collect()
    }
    fn downf(b: Buffer, n: usize) -> Vec<f64> {
        unsafe { std::slice::from_raw_parts(b.ptr as *const f32, n) }.iter().map(|&x| x as f64).collect()
    }
}

impl Drop for H {
    fn drop(&mut self) {
        self.arena.destroy(&self.gpu);
    }
}

/// `linear` and `gemm` (bf16 out, f32 out, ReLU²) against Σ in f64, inputs with outliers of 1e14 and 1e9 in a few columns
/// (OLALA.md §5): each output within one bf16 step plus f32 accumulation (2⁻²⁰ of Σ|x·w|).
#[test]
fn linear_and_gemm_against_f64() {
    let Some(mut h) = H::new() else { return };
    let sg = h.gpu.subgroup;
    let mut r = Rng(7);
    for &(t, k, n) in &[(37usize, 64usize, 96usize), (1, 1536, 200), (70, 384, 130)] {
        let mut x: Vec<u16> = (0..t * k).map(|_| rb(r.f())).collect();
        for row in 0..t {
            x[row * k + 3] = rb(1e14 * r.f());
            x[row * k + (k / 2)] = rb(1e9 * r.f());
        }
        let wv: Vec<u16> = (0..n * k).map(|_| rb(0.05 * r.f())).collect();
        let (mut want, mut mag) = (vec![0f64; t * n], vec![0f64; t * n]);
        for i in 0..t {
            for j in 0..n {
                for q in 0..k {
                    let p = bf(x[i * k + q]) * bf(wv[j * k + q]);
                    want[i * n + j] += p;
                    mag[i * n + j] += p.abs();
                }
            }
        }
        let prm = h.upu(&[t as u32, 0, 0, 1]);
        let xb = h.up16(&x);
        let wb = h.up16(&wv);
        let cm = h.gpu.coopmat_bf16_tiles.contains(&(16, 16, 16));
        for epi in [Epi::None, Epi::Relu2] {
            for var in 0..5u32 {
                let tiled = var > 0;
                if (tiled && k % 16 != 0) || (var > 1 && (!cm || k % 32 != 0)) {
                    continue;
                }
                let yb = h.up16(&vec![0u16; t * n]);
                let (e, g) = match var {
                    0 => (ok::linear(k as u32, n as u32, 0, false, false, epi, None, sg), ok::linear_groups(n as u32, t as u32)),
                    1 => (ok::gemm(k as u32, n as u32, 0, false, false, epi, sg), ok::gemm_groups(n as u32, t as u32)),
                    v => {
                        let wn = 1 << (v - 2);
                        (ok::gemm_cm(k as u32, n as u32, 0, false, epi, false, None, wn, sg), ok::gemm_cm_groups(n as u32, t as u32, wn))
                    }
                };
                h.run(&e, &[prm, xb, wb, yb], g);
                let got = H::down16(yb, t * n);
                let mut worst = 0f64;
                for i in 0..t * n {
                    let w = match epi {
                        Epi::None => want[i],
                        Epi::Relu2 => bf(rb(want[i])).max(0.0).powi(2),
                    };
                    let m = match epi {
                        Epi::None => mag[i],
                        Epi::Relu2 => (2.0 * want[i].abs() + mag[i] * 2f64.powi(-20)) * mag[i],
                    };
                    // ReLU²: a bf16 step of the value before the square (up to 2⁻⁷ of it) is up to 2⁻⁶ of the square, plus its own
                    // rounding (half a step, 2⁻⁸).
                    let rel = if epi == Epi::Relu2 { 5.0 * 2f64.powi(-8) } else { 2f64.powi(-8) };
                    let tol = w.abs() * rel + m * 2f64.powi(-20) + 1e-30;
                    worst = worst.max((got[i] - w).abs() / tol);
                }
                eprintln!("[linear] t {t} k {k} n {n} {epi:?} {}: worst error / tolerance {worst:.3}", ["linear", "gemm", "gemm_cm1", "gemm_cm2", "gemm_cm4"][var as usize]);
                assert!(worst <= 1.0, "t {t} k {k} n {n} {epi:?} variant {var}: {worst}");
            }
        }
        // f32 weights and output (the router)
        let wf: Vec<f32> = wv.iter().map(|&v| bf(v) as f32).collect();
        let wfb = h.upf(&wf);
        for tiled in [false, true] {
            let yb = h.upf(&vec![0f32; t * n]);
            let (e, g) = if tiled {
                (ok::gemm(k as u32, n as u32, 0, true, true, Epi::None, sg), ok::gemm_groups(n as u32, t as u32))
            } else {
                (ok::linear(k as u32, n as u32, 0, true, true, Epi::None, None, sg), ok::linear_groups(n as u32, t as u32))
            };
            h.run(&e, &[prm, xb, wfb, yb], g);
            let got = H::downf(yb, t * n);
            let worst = (0..t * n).map(|i| (got[i] - want[i]).abs() / (mag[i] * 2f64.powi(-20) + 1e-30)).fold(0f64, f64::max);
            eprintln!("[linear] t {t} k {k} n {n} f32 {}: worst error / tolerance {worst:.3}", if tiled { "gemm" } else { "linear" });
            assert!(worst <= 1.0, "f32 tiled {tiled}: {worst}");
        }
    }
}

/// `moe_route` against the CPU: the top k of sigmoid + bias (ties to the lower id), `p = bf16(s / Σ s · scaling)`.
#[test]
fn route_against_cpu() {
    let Some(mut h) = H::new() else { return };
    let sg = h.gpu.subgroup;
    let Some(c) = test_config() else { return };
    let (ne, kk, t) = (c.moe.experts, c.moe.top_k, 23usize);
    let mut r = Rng(3);
    let logits: Vec<f32> = (0..t * ne).map(|_| (4.0 * r.f()) as f32).collect();
    let mut bias: Vec<f32> = (0..ne).map(|_| (0.5 * r.f()) as f32).collect();
    bias[5] = bias[6]; // a tie candidate
    let prm = h.upu(&[t as u32, 0, (t * kk) as u32, 1]);
    let lb = h.upf(&logits);
    let bb = h.upf(&bias);
    let ib = h.upu(&vec![0u32; t * kk]);
    let pb = h.upf(&vec![0f32; t * kk]);
    h.run(&ok::moe_route(&c, sg), &[prm, lb, bb, ib, pb], t as u32);
    let ids = unsafe { std::slice::from_raw_parts(ib.ptr as *const u32, t * kk) }.to_vec();
    let ps = H::downf(pb, t * kk);
    for i in 0..t {
        let s: Vec<f64> = (0..ne).map(|j| 1.0 / (1.0 + (-(logits[i * ne + j] as f64)).exp())).collect();
        let mut order: Vec<usize> = (0..ne).collect();
        order.sort_by(|&a, &b| ((s[b] as f32 + bias[b]) as f64).total_cmp(&((s[a] as f32 + bias[a]) as f64)).then(a.cmp(&b)));
        let top = &order[..kk];
        let sum: f64 = top.iter().map(|&j| s[j]).sum();
        let mut got: Vec<(u32, f64)> = (0..kk).map(|q| (ids[i * kk + q], ps[i * kk + q])).collect();
        got.sort_by_key(|x| x.0);
        let mut want: Vec<(u32, f64)> = top.iter().map(|&j| (j as u32, bf(rb(s[j] / (sum + 1e-20) * c.moe.scaling as f64)))).collect();
        want.sort_by_key(|x| x.0);
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.0, w.0, "row {i}: ids {got:?} vs {want:?}");
            assert!((g.1 - w.1).abs() <= w.1.abs() * 2f64.powi(-7), "row {i}: p {got:?} vs {want:?}");
        }
    }
    eprintln!("[route] {t} rows, {ne} experts, top {kk}: ids equal, p within a bf16 step");
}

fn test_config() -> Option<crate::core::olala::OlalaConfig> {
    // OLALA_TINY_CONFIG, or else <home>/olala/tiny-mmvm/config.json (HOME, or USERPROFILE on Windows).
    let path = std::env::var("OLALA_TINY_CONFIG").ok().map(std::path::PathBuf::from).or_else(|| {
        std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(|h| std::path::PathBuf::from(h).join("olala").join("tiny-mmvm").join("config.json"))
    });
    // Skipped, as the tests that need a model, when the tiny model is not there.
    let Some(path) = path else {
        eprintln!("SKIPPED: no HOME nor USERPROFILE to look for <home>/olala/tiny-mmvm; set OLALA_TINY_CONFIG");
        return None;
    };
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("SKIPPED: tiny Olala config {}: {e} (set OLALA_TINY_CONFIG to the tiny model's config.json)", path.display());
            return None;
        }
    };
    Some(crate::core::olala::OlalaConfig::from_json(&text).unwrap())
}

fn real_dims() -> crate::core::olala::OlalaConfig {
    use crate::core::olala::*;
    OlalaConfig {
        vocab_size: 1000,
        hidden_size: 1536,
        layers: vec![OlalaMixer::Mamba3, OlalaMixer::Attention],
        eps: 1e-6,
        mamba: Mamba3Shape { heads: 48, head_dim: 64, d_state: 128, rank: 4, angles: 32 },
        attn: TpaShape { q_heads: 48, signal_heads: 36, kv_heads: 12, head_dim: 128, rank: 4, softcap: 150.0, window: 32768, gate_bias: 1.15 },
        moe: OlalaMoe { experts: 256, top_k: 6, latent: 384, inter: 768, shared_inter: 1536, scaling: 2.45 },
        bos_token_id: 0,
        eos_token_id: 0,
        max_position_embeddings: 100000,
    }
}
fn r16(f: f64) -> f64 {
    bf(rb(f))
}
fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
fn softplus(x: f64) -> f64 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}
fn rnd(r: &mut Rng, n: usize, s: f64) -> Vec<f64> {
    (0..n).map(|_| r.f() * s).collect()
}
fn rnd16(r: &mut Rng, n: usize, s: f64) -> Vec<u16> {
    (0..n).map(|_| rb(r.f() * s)).collect()
}
fn f32s(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}
/// Worst |a − b| / max(|b|, floor).
fn worst(a: &[f64], b: &[f64], floor: f64) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs() / y.abs().max(floor)).fold(0.0, f64::max)
}

/// The Mamba-3 chain (`m3_scan`, `m3_qk`, then `m3_rec` or `m3_gram` + `m3_chunk`, then `m3_carry`) over 37 tokens cut
/// in blocks of 37, 16 + 16 + 5, 1 × 37 and 8 + 1 + 20 + 8, against the f64 decode step of OLALA.md §2.4 (Metal's
/// test): y, S, k', θ (modulo 2π) and x'. Both recurrences carry the same k' and x' bit for bit (the same `m3_carry`);
/// the chunked one gives the same bits for 37 and 16 + 16 + 5 (same chunk edges).
#[test]
fn mamba3_chain_against_step() {
    let Some(mut hh) = H::new() else { return };
    let sg = hh.gpu.subgroup;
    let c = real_dims();
    let m = c.mamba;
    let (h, p, n, r, a) = (m.heads, m.head_dim, m.d_state, m.rank, m.angles);
    let (w, ldp) = (m.per_head(), ok::m_proj_width(&c));
    let total = 37;
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let mut proj = rnd16(&mut rng, total * ldp, 1.0);
    for t in 0..total {
        for j in 0..h {
            let row = t * ldp + j * w;
            proj[row + 2 * p] = rb(rng.f() * 2.0 - 2.0);
            proj[row + 2 * p + 1] = rb(rng.f() * 2.0);
            proj[row + 2 * p + 2] = rb(rng.f() * 3.0);
        }
    }
    let dt_bias = rnd(&mut rng, h, 0.5);
    let bnw = rnd16(&mut rng, n, 0.2);
    let cnw = rnd16(&mut rng, n, 0.2);
    let bbias = rnd(&mut rng, h * r * n, 0.3);
    let cbias = rnd(&mut rng, h * r * n, 0.3);
    let mx = rnd(&mut rng, h * r * p, 1.0);
    let mz = rnd(&mut rng, h * r * p, 1.0);
    let mo = rnd(&mut rng, h * r * p, 0.5);
    let dd = rnd(&mut rng, h, 1.0);
    // the device holds these in f32: the reference starts from the same values
    let q32 = |v: Vec<f64>| -> Vec<f64> { v.iter().map(|&x| x as f32 as f64).collect() };
    let (dt_bias, bbias, cbias, mx, mz, mo, dd) = (q32(dt_bias), q32(bbias), q32(cbias), q32(mx), q32(mz), q32(mo), q32(dd));
    let s0 = q32(rnd(&mut rng, h * p * n, 0.1));
    let th0 = q32(rnd(&mut rng, h * a, 3.0));
    let k0 = q32(rnd(&mut rng, h * r * n, 1.0));
    let x0: Vec<f64> = rnd16(&mut rng, h * p, 1.0).iter().map(|&x| bf(x)).collect();

    let (mut s, mut th, mut kp, mut xp) = (s0.clone(), th0.clone(), k0.clone(), x0.clone());
    let mut y_ref = vec![0.0; total * h * p];
    let rms = |v: &[f64], wgt: &[u16]| -> Vec<f64> {
        let ms = v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64;
        v.iter().zip(wgt).map(|(x, wv)| r16(r16(x / (ms + c.eps as f64).sqrt()) * r16(1.0 + bf(*wv)))).collect()
    };
    for t in 0..total {
        let row = &proj[t * ldp..(t + 1) * ldp];
        let dynv = &row[m.in_proj_rows()..];
        let bvec: Vec<Vec<f64>> = (0..r).map(|q| rms(&dynv[q * n..(q + 1) * n].iter().map(|&x| bf(x)).collect::<Vec<_>>(), &bnw)).collect();
        let cvec: Vec<Vec<f64>> = (0..r).map(|q| rms(&dynv[(r + q) * n..(r + q + 1) * n].iter().map(|&x| bf(x)).collect::<Vec<_>>(), &cnw)).collect();
        for j in 0..h {
            let hw = &row[j * w..(j + 1) * w];
            let dt = softplus(bf(hw[2 * p]) + dt_bias[j]);
            let al = (softplus(bf(hw[2 * p + 1])).max(1e-4) * -dt).exp();
            let tr = sig(bf(hw[2 * p + 2]));
            let (gam, bet) = (tr * dt, (1.0 - tr) * dt * al);
            for i in 0..a {
                th[j * a + i] += std::f64::consts::PI * bf(dynv[2 * r * n + i]).tanh() * dt;
            }
            let rot = |v: &mut Vec<f64>| {
                for i in 0..a {
                    let (cs, sn) = (th[j * a + i].cos(), th[j * a + i].sin());
                    let (u0, u1) = (v[i], v[i + n / 2]);
                    v[i] = u0 * cs - u1 * sn;
                    v[i + n / 2] = u0 * sn + u1 * cs;
                }
            };
            let mut kk = vec![vec![0.0; n]; r];
            let mut qq = vec![vec![0.0; n]; r];
            for q in 0..r {
                kk[q] = (0..n).map(|i| bvec[q][i] + bbias[(j * r + q) * n + i]).collect();
                qq[q] = (0..n).map(|i| cvec[q][i] + cbias[(j * r + q) * n + i]).collect();
                rot(&mut kk[q]);
                rot(&mut qq[q]);
            }
            let xs: Vec<f64> = (0..p).map(|i| bf(hw[p + i])).collect();
            for pi in 0..p {
                for ni in 0..n {
                    let (mut u, mut up) = (0.0, 0.0);
                    for q in 0..r {
                        u += kk[q][ni] * xs[pi] * mx[(j * r + q) * p + pi];
                        up += kp[(j * r + q) * n + ni] * xp[j * p + pi] * mx[(j * r + q) * p + pi];
                    }
                    let at = (j * p + pi) * n + ni;
                    s[at] = al * s[at] + bet * up + gam * u;
                }
            }
            for pi in 0..p {
                let mut yv = 0.0;
                for q in 0..r {
                    let v = xs[pi] * mx[(j * r + q) * p + pi];
                    let mut o = (0..n).map(|ni| s[(j * p + pi) * n + ni] * qq[q][ni]).sum::<f64>() + dd[j] * v;
                    let z = bf(hw[pi]) * mz[(j * r + q) * p + pi];
                    o *= z * sig(z);
                    yv += mo[(j * r + q) * p + pi] * o;
                }
                y_ref[t * h * p + j * p + pi] = yv;
            }
            for q in 0..r {
                kp[(j * r + q) * n..(j * r + q + 1) * n].copy_from_slice(&kk[q]);
            }
            xp[j * p..(j + 1) * p].copy_from_slice(&xs);
        }
    }

    let tm = 64u32;
    // the cos/sin the engine would choose for this device (OlalaOptions::soft_trig)
    let (soft, tp) = super::olala::soft_trig_for(&hh.gpu).unwrap();
    eprintln!("[m3] soft trig {soft} ({tp:?})");
    let pipes: Vec<Pipeline> = [
        ok::m3_scan(&c, sg),
        ok::m3_qk(&c, sg, soft),
        ok::m3_rec(&c, sg),
        ok::m3_gram(&c, tm, sg),
        ok::m3_chunk(&c, tm, sg),
        ok::m3_carry(&c, sg),
        ok::m3_chunk_seg(&c, tm, sg, 1, 8),
        ok::m3_chunk_seg(&c, tm, sg, 3, 8),
        ok::m3_seg_carry(&c, 8, sg),
        ok::m3_chunk_seg(&c, tm, sg, 1, 16),
        ok::m3_chunk_seg(&c, tm, sg, 3, 16),
        ok::m3_seg_carry(&c, 16, sg),
    ]
        .iter()
        .map(|e| Pipeline::new(&hh.gpu, e).unwrap())
        .collect();
    let (b_dtb, b_bnw, b_cnw, b_bb, b_cb) = (hh.upf(&f32s(&dt_bias)), hh.up16(&bnw), hh.up16(&cnw), hh.upf(&f32s(&bbias)), hh.upf(&f32s(&cbias)));
    let (b_mx, b_mz, b_mo, b_d) = (hh.upf(&f32s(&mx)), hh.upf(&f32s(&mz)), hh.upf(&f32s(&mo)), hh.upf(&f32s(&dd)));
    let tmu = tm as usize;
    let params = hh.upu(&[0, 0, 0, 1]);
    let pr = hh.up16(&vec![0u16; tmu * ldp]);
    let thb = hh.upf(&vec![0f32; tmu * h * a]);
    let sc = hh.upf(&vec![0f32; tmu * h * 4]);
    let kb = hh.upf(&vec![0f32; tmu * h * r * n]);
    let qb = hh.upf(&vec![0f32; tmu * h * r * n]);
    let yb = hh.up16(&vec![0u16; tmu * h * p]);
    let gw = hh.upf(&vec![0f32; ok::m3_gram_floats(&c, tm)]);
    let lseg = hh.upf(&vec![0f32; (tmu / 8) * h * p * n]);
    let pseg = hh.upf(&vec![0f32; (tmu / 8) * h]);
    let mut kept: Vec<(u32, Vec<usize>, Vec<f64>, Vec<f32>, Vec<f32>, Vec<f32>)> = Vec::new();
    // mode 0: m3_rec; 1: m3_chunk; 2, 3: segments of 8, 16 rows (phase 1, m3_seg_carry, phase 3)
    for mode in 0..4u32 {
        let chunked = mode > 0;
        for split in [vec![37], vec![16, 16, 5], vec![1; 37], vec![8, 1, 20, 8]] {
            let (b_s, b_th, b_k, b_x) = (hh.upf(&f32s(&s0)), hh.upf(&f32s(&th0)), hh.upf(&f32s(&k0)), hh.upf(&f32s(&x0)));
            let mut y = Vec::new();
            let mut t0 = 0;
            for &tb in &split {
                unsafe {
                    std::ptr::copy_nonoverlapping([tb as u32, t0 as u32, 0, 1].as_ptr(), params.ptr as *mut u32, 4);
                    std::ptr::copy_nonoverlapping(proj[t0 * ldp..].as_ptr(), pr.ptr as *mut u16, tb * ldp);
                }
                let wb = Range::whole;
                let g = &hh.gpu;
                g.run_once(|cb| {
                    pipes[0].dispatch(g, cb, &[wb(params), wb(pr), wb(b_dtb), wb(b_th), wb(thb), wb(sc)], h as u32);
                    pipes[1].dispatch(g, cb, &[wb(params), wb(pr), wb(thb), wb(b_bnw), wb(b_cnw), wb(b_bb), wb(b_cb), wb(kb), wb(qb)], (h * tb) as u32);
                    if chunked {
                        pipes[3].dispatch(g, cb, &[wb(params), wb(sc), wb(kb), wb(qb), wb(gw)], h as u32 * ok::m3_chunks(tb as u32));
                        let base = [wb(params), wb(pr), wb(sc), wb(kb), wb(qb), wb(b_mx), wb(b_mz), wb(b_mo), wb(b_d), wb(b_s), wb(b_k), wb(b_x), wb(yb), wb(gw)];
                        let wg = (h * p) as u32 / ok::m3_pg();
                        if mode == 1 {
                            pipes[4].dispatch(g, cb, &base, wg);
                        } else {
                            let (seg, pi) = if mode == 2 { (8u32, 6) } else { (16, 9) };
                            let mut rr = base.to_vec();
                            rr.extend([wb(lseg), wb(pseg)]);
                            let ns = (tb as u32).div_ceil(seg);
                            pipes[pi].dispatch(g, cb, &rr, wg * ns);
                            pipes[pi + 2].dispatch(g, cb, &[wb(params), wb(b_s), wb(lseg), wb(pseg)], ((h * p * n) as u32).div_ceil(256));
                            pipes[pi + 1].dispatch(g, cb, &rr, wg * ns);
                        }
                    } else {
                        pipes[2].dispatch(g, cb, &[wb(params), wb(pr), wb(sc), wb(kb), wb(qb), wb(b_mx), wb(b_mz), wb(b_mo), wb(b_d), wb(b_s), wb(b_k), wb(b_x), wb(yb)], (h * p / 8) as u32);
                    }
                    pipes[5].dispatch(g, cb, &[wb(params), wb(pr), wb(kb), wb(b_k), wb(b_x)], h as u32);
                    g.barrier_to_host(cb);
                })
                .unwrap();
                y.extend(H::down16(yb, tb * h * p));
                t0 += tb;
            }
            let ey = worst(&y, &y_ref, 1e-2);
            let sv = H::downf(b_s, h * p * n);
            let es = worst(&sv, &s, 1e-2);
            let kv = H::downf(b_k, h * r * n);
            let ek = worst(&kv, &kp, 1e-2);
            let tg = H::downf(b_th, h * a);
            let et = tg
                .iter()
                .zip(&th)
                .map(|(x, y)| {
                    let d = (x - y).rem_euclid(std::f64::consts::TAU);
                    d.min(std::f64::consts::TAU - d)
                })
                .fold(0.0, f64::max);
            let xv = H::downf(b_x, h * p);
            let ex = worst(&xv, &xp, 1e-2);
            let ek_abs = kv.iter().zip(&kp).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
            eprintln!(
                "[m3] {} blocks {split:?}: y {ey:.2e}, S {es:.2e}, k' {ek:.2e} (abs {ek_abs:.2e}), θ {et:.2e} rad, x' {ex:.2e} (relative, floor 1e-2)",
                ["rec", "chunked", "seg8", "seg16"][mode as usize]
            );
            assert!(ey < 2e-2 && es < 1e-3 && ek < 1e-3 && et < 1e-4 && ex == 0.0, "{chunked} blocks {split:?}");
            let f = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<f32>>();
            kept.push((mode, split.clone(), y, f(&sv), f(&kv), f(&xv)));
        }
    }
    // k' and x' the same bits whatever the recurrence and the split (θ, k from m3_scan / m3_qk, x from proj)
    for e in &kept[1..] {
        assert!(e.4 == kept[0].4 && e.5 == kept[0].5, "k'/x' differ: {} {:?}", e.0, e.1);
    }
    // the chunked path: same chunk edges, same bits
    let c37 = kept.iter().find(|e| e.0 == 1 && e.1 == vec![37]).unwrap();
    let c16 = kept.iter().find(|e| e.0 == 1 && e.1 == vec![16, 16, 5]).unwrap();
    assert!(c37.2 == c16.2 && c37.3 == c16.3, "chunked 37 vs 16+16+5: y or S differ");
    for sm in [2u32, 3] {
        let s37 = kept.iter().find(|e| e.0 == sm && e.1 == vec![37]).unwrap();
        eprintln!("[m3] seg{} vs chunked (37): y {:.2e}, S {:.2e}", 8 << (sm - 2), worst(&s37.2, &c37.2, 1e-2), worst(&s37.3.iter().map(|&v| v as f64).collect::<Vec<_>>(), &c37.3.iter().map(|&v| v as f64).collect::<Vec<_>>(), 1e-2));
    }
    let rec37 = kept.iter().find(|e| e.0 == 0 && e.1 == vec![37]).unwrap();
    let ry = worst(&c37.2, &rec37.2, 1e-2);
    eprintln!("[m3] chunked vs rec (37): y {ry:.2e}; k'/x' bit-identical across both recurrences and all splits; chunked 37 ≡ 16+16+5");
    for p in pipes {
        p.destroy(&hh.gpu);
    }
}

/// The experts by tiles of pairs grouped by expert (`moe_sort` + `gemm_ex`, tiles of 8, 16, 32, 64 pairs), the real
/// shapes (ex_in 384 → 768 ReLU², x row = pair / top_k; ex_out 768 → 384): every pair's output **bit-identical** to the
/// plain `gemm` of its expert over the same rows (same sum order), whatever the pairs' order; and within a bf16 step
/// (ReLU²: five) plus 4·√K·2⁻²⁴ of Σ|x·w| (f32 accumulation as a random walk: the outlier sits at k = 5, so every later
/// addition rounds at its scale) of the f64 sum. Case A: 70 tokens, 12 experts, one with 40 pairs, one with 16, one
/// with 17, the rest random; case B: 256 pairs, each expert once.
#[test]
fn experts_grouped_against_gemm_and_f64() {
    let Some(mut hh) = H::new() else { return };
    let sg = hh.gpu.subgroup;
    let c = real_dims();
    let (ne, kk) = (c.moe.experts, c.moe.top_k);
    let mut rng = Rng(77);
    for (case, t) in [("A", 70usize), ("B", 256 / kk + 1)] {
        let pairs = t * kk;
        let ids: Vec<u32> = if case == "A" {
            let set = [3u32, 5, 7, 11, 40, 41, 100, 128, 200, 254, 255, 0];
            (0..pairs)
                .map(|i| match i {
                    _ if i % 7 == 0 && i / 7 < 40 => 3,
                    _ if i % 11 == 1 && i / 11 < 16 => 5,
                    _ if i % 13 == 2 && i / 13 < 17 => 7,
                    _ => set[3 + (((rng.f() + 1.0) * 4.5) as usize).min(8)],
                })
                .collect()
        } else {
            (0..pairs).map(|i| ((i * 37) % ne) as u32).collect()
        };
        let used: std::collections::BTreeSet<u32> = ids.iter().copied().collect();
        for (stage, kd, n, epi, xdiv) in [("in", c.moe.latent, c.moe.inter, Epi::Relu2, kk), ("out", c.moe.inter, c.moe.latent, Epi::None, 1)] {
            let xrows = pairs / xdiv;
            let mut x: Vec<u16> = (0..xrows * kd).map(|_| rb(rng.f())).collect();
            x[5] = rb(3e13);
            x[kd + 9] = rb(-2e9);
            let wts: Vec<u16> = (0..ne * n * kd).map(|_| rb(rng.f() * 0.1)).collect();
            let xb = hh.up16(&x);
            let wb = hh.up16(&wts);
            let prm = hh.upu(&[t as u32, 0, pairs as u32, 1]);
            let ib = hh.upu(&ids);
            // the reference bits: plain gemm of each used expert over the pairs' rows
            let xe: Vec<u16> = (0..pairs).flat_map(|i| x[(i / xdiv) * kd..(i / xdiv + 1) * kd].to_vec()).collect();
            let xeb = hh.up16(&xe);
            let pg = hh.upu(&[pairs as u32, 0, 0, 1]);
            let gm = ok::gemm(kd as u32, n as u32, 0, false, false, epi, sg);
            let mut want = vec![0u16; pairs * n];
            for &e in &used {
                let we = hh.up16(&wts[e as usize * n * kd..(e as usize + 1) * n * kd]);
                let yb = hh.up16(&vec![0u16; pairs * n]);
                hh.run(&gm, &[pg, xeb, we, yb], ok::gemm_groups(n as u32, pairs as u32));
                let got = unsafe { std::slice::from_raw_parts(yb.ptr as *const u16, pairs * n) };
                for i in 0..pairs {
                    if ids[i] == e {
                        want[i * n..(i + 1) * n].copy_from_slice(&got[i * n..(i + 1) * n]);
                    }
                }
            }
            // linear_ex: the bits of the per-pair witness (linear with experts)
            {
                let wit = hh.up16(&vec![0u16; pairs * n]);
                hh.run(&ok::linear(kd as u32, n as u32, 2, false, false, epi, Some(xdiv as u32), sg), &[prm, xb, wb, wit, ib], ok::linear_groups(n as u32, pairs as u32));
                let wv = unsafe { std::slice::from_raw_parts(wit.ptr as *const u16, pairs * n) }.to_vec();
                for rt in [1u32, 4, 8, 16] {
                    let tab = hh.upu(&vec![0u32; ok::ex_table_words(&c, t as u32, rt)]);
                    let yb = hh.up16(&vec![0u16; pairs * n]);
                    hh.run(&ok::moe_sort(&c, t as u32, rt, sg), &[prm, ib, tab], 1);
                    let tiles = ok::ex_tiles_max(pairs as u32, ne as u32, rt);
                    hh.run(&ok::linear_ex(&c, kd as u32, n as u32, t as u32, rt, epi, xdiv as u32, sg), &[prm, xb, wb, yb, tab], tiles * (n as u32).div_ceil(ok::LIN_ROWS));
                    let got = unsafe { std::slice::from_raw_parts(yb.ptr as *const u16, pairs * n) };
                    let same = got.iter().zip(&wv).filter(|(a, b)| a == b).count();
                    eprintln!("[experts] case {case} {stage} linear_ex tiles of {rt}: {same}/{} outputs bit-identical to the per-pair linear", pairs * n);
                    assert_eq!(same, pairs * n, "linear_ex case {case} {stage} rt {rt}");
                }
            }
            for rt in [8u32, 16, 32, 64] {
                let tab = hh.upu(&vec![0u32; ok::ex_table_words(&c, t as u32, rt)]);
                let yb = hh.up16(&vec![0u16; pairs * n]);
                hh.run(&ok::moe_sort(&c, t as u32, rt, sg), &[prm, ib, tab], 1);
                let tiles = ok::ex_tiles_max(pairs as u32, ne as u32, rt);
                hh.run(&ok::gemm_ex(&c, kd as u32, n as u32, t as u32, rt, epi, xdiv as u32, sg), &[prm, xb, wb, yb, tab], tiles * (n as u32).div_ceil(ok::GT));
                let got = unsafe { std::slice::from_raw_parts(yb.ptr as *const u16, pairs * n) }.to_vec();
                let ntiles = unsafe { *(tab.ptr as *const u32) };
                let same = got.iter().zip(&want).filter(|(a, b)| a == b).count();
                // f64
                let mut worst_r = 0f64;
                for i in 0..pairs {
                    let e = ids[i] as usize;
                    let xr = &x[(i / xdiv) * kd..(i / xdiv + 1) * kd];
                    for o in 0..n {
                        let wr = &wts[(e * n + o) * kd..(e * n + o + 1) * kd];
                        let (mut s, mut a) = (0f64, 0f64);
                        for q in 0..kd {
                            s += bf(xr[q]) * bf(wr[q]);
                            a += (bf(xr[q]) * bf(wr[q])).abs();
                        }
                        let (r, steps) = match epi {
                            Epi::Relu2 => {
                                let v = r16(s).max(0.0);
                                (r16(v * v), 5.0)
                            }
                            Epi::None => (s, 1.0), // the unrounded sum: one half step of rounding
                        };
                        // a half bf16 step is at most 2⁻⁸ of the value
                        let tol = steps * r.abs() * 2f64.powi(-8) + a * (kd as f64).sqrt() * 2f64.powi(-22) * if steps > 1.0 { 2.0 * s.abs().max(1e-30) } else { 1.0 } + 1e-30;
                        worst_r = worst_r.max((bf(got[i * n + o]) - r).abs() / tol);
                    }
                }
                eprintln!("[experts] case {case} {stage} {kd}→{n} tiles of {rt}: {ntiles} tiles, {} experts; {same}/{} outputs bit-identical to gemm; worst/tol vs f64 {worst_r:.2}", used.len(), pairs * n);
                assert_eq!(same, pairs * n, "case {case} {stage} rt {rt}");
                assert!(worst_r <= 1.0, "case {case} {stage} rt {rt}: {worst_r}");
            }
        }
    }
}

/// Weight `(r, q)` of `vk::quant::quantize_q4`'s bytes of a `[rows][k]` matrix (scales at byte `so`): `d·q` in f64.
fn q4_at(b: &[u8], so: usize, k: usize, r: usize, q: usize) -> f64 {
    let blk = r * (k / 32) + q / 32;
    let i = q % 32;
    let c = i % 8;
    let byte = b[16 * blk + 4 * (i / 8) + c % 4];
    let nib = if c >= 4 { byte >> 4 } else { byte & 15 };
    let qv = ((nib ^ 8) as i32) - 8;
    let d = half::f16::from_bits(u16::from_le_bytes([b[so + 2 * blk], b[so + 2 * blk + 1]])).to_f64();
    d * qv as f64
}

/// The Q4_0 projections (`linear_w`, `gemm_w`, `linear_ex_w` with `q4`) on Olala's shapes against Σ in f64 over the
/// dequantised weights, x bf16 with outliers of 1e14 and 1e9 (OLALA.md §5): each output within one bf16 step (ReLU²: five)
/// plus f32 accumulation (2⁻²⁰ of Σ|x·w|), as the bf16 test. The V projection's split (Q4 columns `[0, n1)` then bf16
/// `[n1, n)` of the same row, `yw`) once per shape. The experts: Q4 `linear_ex_w` (tiles of 1, 4, 8, 16 pairs) bit-identical
/// to the per-pair Q4 `linear_w`, and that within the bound of f64.
#[test]
fn q4_against_f64() {
    let Some(mut h) = H::new() else { return };
    let sg = h.gpu.subgroup;
    let mut r = Rng(11);
    let tol = |w: f64, m: f64, epi: Epi| w.abs() * if epi == Epi::Relu2 { 5.0 * 2f64.powi(-8) } else { 2f64.powi(-8) } + m * 2f64.powi(-20) + 1e-30;
    let refv = |want: f64, mag: f64, epi: Epi| match epi {
        Epi::None => (want, mag),
        Epi::Relu2 => (bf(rb(want)).max(0.0).powi(2), (2.0 * want.abs() + mag * 2f64.powi(-20)) * mag),
    };
    for &(t, k, n) in &[(37usize, 1536usize, 200usize), (1, 1536, 200), (70, 384, 130), (45, 3072, 96), (1, 768, 384)] {
        let mut x: Vec<u16> = (0..t * k).map(|_| rb(r.f())).collect();
        for row in 0..t {
            x[row * k + 3] = rb(1e14 * r.f());
            x[row * k + (k / 2)] = rb(1e9 * r.f());
        }
        let wv: Vec<u16> = (0..n * k).map(|_| rb(0.05 * r.f() * (1.0 + 4.0 * (r.f() > 0.98) as u8 as f64))).collect();
        let raw: Vec<u8> = wv.iter().flat_map(|v| v.to_le_bytes()).collect();
        let n1 = n * 2 / 3;
        let (qb, so, ssw, sse) = crate::vk::quant::quantize_q4(&raw, n, k);
        let (qb1, so1, _, _) = crate::vk::quant::quantize_q4(&raw[..2 * n1 * k], n1, k);
        let wq = |r: usize, q: usize| q4_at(&qb, so as usize, k, r, q);
        let (mut want, mut mag) = (vec![0f64; t * n], vec![0f64; t * n]);
        // the split's reference: Q4 rows [0, n1), bf16 rows [n1, n)
        let (mut want2, mut mag2) = (vec![0f64; t * n], vec![0f64; t * n]);
        for i in 0..t {
            for j in 0..n {
                for q in 0..k {
                    let p = bf(x[i * k + q]) * wq(j, q);
                    want[i * n + j] += p;
                    mag[i * n + j] += p.abs();
                    let p2 = if j < n1 { bf(x[i * k + q]) * q4_at(&qb1, so1 as usize, k, j, q) } else { bf(x[i * k + q]) * bf(wv[j * k + q]) };
                    want2[i * n + j] += p2;
                    mag2[i * n + j] += p2.abs();
                }
            }
        }
        eprintln!("[q4] k {k} n {n}: ‖W − Q(W)‖/‖W‖ {:.4}", (sse / ssw).sqrt());
        let prm = h.upu(&[t as u32, 0, 0, 1]);
        let xb = h.up16(&x);
        let wb = h.up(&qb);
        let wb1 = h.up(&qb1);
        let wb2 = h.up16(&wv[n1 * k..]);
        let cmok = h.gpu.coopmat_bf16_tiles.contains(&(16, 16, 16));
        for epi in [Epi::None, Epi::Relu2] {
            for var in 0..4u32 {
                let tiled = var > 0;
                if var > 1 && !cmok {
                    continue;
                }
                let cm = if var > 1 { 1 << (2 * (var - 2)) } else { 0 };
                let yb = h.up16(&vec![0u16; t * n]);
                let (e, g) = if cm > 0 {
                    (ok::gemm_cm(k as u32, n as u32, 0, false, epi, true, None, cm, sg), ok::gemm_cm_groups(n as u32, t as u32, cm))
                } else if tiled {
                    (ok::gemm_w(k as u32, n as u32, 0, false, false, epi, true, None, sg), ok::gemm_groups(n as u32, t as u32))
                } else {
                    (ok::linear_w(k as u32, n as u32, 0, false, false, epi, None, Some(1), None, sg), ok::linear_groups(n as u32, t as u32))
                };
                h.run(&e, &[prm, xb, wb, yb], g);
                let got = H::down16(yb, t * n);
                let worst = (0..t * n).map(|i| {
                    let (w, m) = refv(want[i], mag[i], epi);
                    (got[i] - w).abs() / tol(w, m, epi)
                }).fold(0f64, f64::max);
                // the split: two dispatches into one row of n
                let ys = h.up16(&vec![0xFFFFu16; t * n]);
                let (e1, e2, g1, g2) = if cm > 0 {
                    (
                        ok::gemm_cm(k as u32, n1 as u32, 0, false, epi, true, Some((n as u32, 0)), cm, sg),
                        ok::gemm_cm(k as u32, (n - n1) as u32, 0, false, epi, false, Some((n as u32, n1 as u32)), cm, sg),
                        ok::gemm_cm_groups(n1 as u32, t as u32, cm),
                        ok::gemm_cm_groups((n - n1) as u32, t as u32, cm),
                    )
                } else if tiled {
                    (
                        ok::gemm_w(k as u32, n1 as u32, 0, false, false, epi, true, Some((n as u32, 0)), sg),
                        ok::gemm_w(k as u32, (n - n1) as u32, 0, false, false, epi, false, Some((n as u32, n1 as u32)), sg),
                        ok::gemm_groups(n1 as u32, t as u32),
                        ok::gemm_groups((n - n1) as u32, t as u32),
                    )
                } else {
                    (
                        ok::linear_w(k as u32, n1 as u32, 0, false, false, epi, None, Some(1), Some((n as u32, 0)), sg),
                        ok::linear_w(k as u32, (n - n1) as u32, 0, false, false, epi, None, None, Some((n as u32, n1 as u32)), sg),
                        ok::linear_groups(n1 as u32, t as u32),
                        ok::linear_groups((n - n1) as u32, t as u32),
                    )
                };
                h.run(&e1, &[prm, xb, wb1, ys], g1);
                h.run(&e2, &[prm, xb, wb2, ys], g2);
                let got2 = H::down16(ys, t * n);
                let worst2 = (0..t * n).map(|i| {
                    let (w, m) = refv(want2[i], mag2[i], epi);
                    (got2[i] - w).abs() / tol(w, m, epi)
                }).fold(0f64, f64::max);
                eprintln!("[q4] t {t} k {k} n {n} {epi:?} {}: worst error / tolerance {worst:.3}; split at {n1}: {worst2:.3}", ["linear", "gemm", "gemm_cm1", "gemm_cm4"][var as usize]);
                assert!(worst <= 1.0 && worst2 <= 1.0, "q4 t {t} k {k} n {n} {epi:?} variant {var}: {worst} {worst2}");
            }
        }
    }
    // experts, real shapes
    let c = real_dims();
    let (ne, kk) = (c.moe.experts, c.moe.top_k);
    for (case, t) in [("A", 70usize), ("B", 256 / kk + 1)] {
        let pairs = t * kk;
        let ids: Vec<u32> = if case == "A" { (0..pairs).map(|i| [3u32, 5, 7, 11, 40, 200, 255][(i * 5 + i / 3) % 7]).collect() } else { (0..pairs).map(|i| ((i * 37) % ne) as u32).collect() };
        for (stage, kd, n, epi, xdiv) in [("in", c.moe.latent, c.moe.inter, Epi::Relu2, kk), ("out", c.moe.inter, c.moe.latent, Epi::None, 1)] {
            let xrows = pairs / xdiv;
            let mut x: Vec<u16> = (0..xrows * kd).map(|_| rb(r.f())).collect();
            x[5] = rb(3e13);
            x[kd + 9] = rb(-2e9);
            let raw: Vec<u8> = (0..ne * n * kd).flat_map(|_| rb(r.f() * 0.1).to_le_bytes()).collect();
            let (qb, so, _, _) = crate::vk::quant::quantize_q4(&raw, ne * n, kd);
            let xb = h.up16(&x);
            let wb = h.up(&qb);
            let prm = h.upu(&[t as u32, 0, pairs as u32, 1]);
            let ib = h.upu(&ids);
            let wit = h.up16(&vec![0u16; pairs * n]);
            h.run(&ok::linear_w(kd as u32, n as u32, 2, false, false, epi, Some(xdiv as u32), Some(ne as u32), None, sg), &[prm, xb, wb, wit, ib], ok::linear_groups(n as u32, pairs as u32));
            let wv = unsafe { std::slice::from_raw_parts(wit.ptr as *const u16, pairs * n) }.to_vec();
            let mut worst = 0f64;
            for i in 0..pairs {
                let e = ids[i] as usize;
                for o in 0..n {
                    let (mut s, mut a) = (0f64, 0f64);
                    for q in 0..kd {
                        let p = bf(x[(i / xdiv) * kd + q]) * q4_at(&qb, so as usize, kd, e * n + o, q);
                        s += p;
                        a += p.abs();
                    }
                    let (w, m) = refv(s, a, epi);
                    worst = worst.max((bf(wv[i * n + o]) - w).abs() / tol(w, m, epi));
                }
            }
            for rt in [1u32, 4, 8, 16] {
                let tab = h.upu(&vec![0u32; ok::ex_table_words(&c, t as u32, rt)]);
                let yb = h.up16(&vec![0u16; pairs * n]);
                h.run(&ok::moe_sort(&c, t as u32, rt, sg), &[prm, ib, tab], 1);
                let tiles = ok::ex_tiles_max(pairs as u32, ne as u32, rt);
                h.run(&ok::linear_ex_w(&c, kd as u32, n as u32, t as u32, rt, epi, xdiv as u32, true, sg), &[prm, xb, wb, yb, tab], tiles * (n as u32).div_ceil(ok::LIN_ROWS));
                let got = unsafe { std::slice::from_raw_parts(yb.ptr as *const u16, pairs * n) };
                let same = got.iter().zip(&wv).filter(|(a, b)| a == b).count();
                eprintln!("[q4 experts] case {case} {stage} {kd}→{n} tiles of {rt}: {same}/{} bit-identical to the per-pair Q4 linear; per-pair worst/tol vs f64 {worst:.3}", pairs * n);
                assert_eq!(same, pairs * n, "q4 linear_ex case {case} {stage} rt {rt}");
            }
            if h.gpu.coopmat_bf16_tiles.contains(&(16, 16, 16)) {
                // ex_cm: tiles of 16 pairs on bf16 cooperative matrices (hi + lo), against f64
                let rt = ok::EX_CM_RT;
                let tab = h.upu(&vec![0u32; ok::ex_table_words(&c, t as u32, rt)]);
                let yb = h.up16(&vec![0xFFFFu16; pairs * n]);
                h.run(&ok::moe_sort(&c, t as u32, rt, sg), &[prm, ib, tab], 1);
                let tiles = ok::ex_tiles_max(pairs as u32, ne as u32, rt);
                h.run(&ok::ex_cm(&c, kd as u32, n as u32, t as u32, epi, xdiv as u32, true, sg), &[prm, xb, wb, yb, tab], tiles * (n as u32).div_ceil(64));
                let got = H::down16(yb, pairs * n);
                let mut wc = 0f64;
                for i in 0..pairs {
                    let e = ids[i] as usize;
                    for o in 0..n {
                        let (mut s, mut a) = (0f64, 0f64);
                        for q in 0..kd {
                            let p = bf(x[(i / xdiv) * kd + q]) * q4_at(&qb, so as usize, kd, e * n + o, q);
                            s += p;
                            a += p.abs();
                        }
                        let (w, m) = refv(s, a, epi);
                        wc = wc.max((got[i * n + o] - w).abs() / tol(w, m, epi));
                    }
                }
                let same = got.iter().zip(&wv).filter(|(a, b)| bf(**b) == **a).count();
                eprintln!("[q4 experts] case {case} {stage} {kd}→{n} ex_cm: worst/tol vs f64 {wc:.3}; {same}/{} equal to the per-pair Q4 linear", pairs * n);
                assert!(wc <= 1.0, "q4 ex_cm case {case} {stage}: {wc}");
            }
            assert!(worst <= 1.0, "q4 experts case {case} {stage}: {worst}");
        }
    }
}

/// Exactly representable Q8 weights so that a single addressing/sign/scale
/// error breaks equality with the same reduction tree on BF16 weights.
#[test]
fn q8_dense_and_experts_exact_grid() {
    let Some(mut h) = H::new() else { return };
    let sg = h.gpu.subgroup;
    let c = real_dims();
    let (ne, kk) = (c.moe.experts, c.moe.top_k);
    let (t, k, n) = (17usize, 384usize, 33usize);
    let m = t * kk;
    let mut rng = Rng(87);
    let mut x: Vec<_> = (0..t * k).map(|_| rb(rng.f())).collect();
    x[31] = rb(1e14);
    x[k + 61] = rb(-1e9);
    let xb = h.up16(&x);
    let prm = h.upu(&[t as u32, 0, m as u32, 1]);
    let ib = h.upu(&(0..m).map(|i| ((i * 51 + 255) % ne) as u32).collect::<Vec<_>>());
    let rt = 8;
    let tab = h.upu(&vec![0; ok::ex_table_words(&c, t as u32, rt)]);
    h.run(&ok::moe_sort(&c, t as u32, rt, sg), &[prm, ib, tab], 1);
    let (ku, nu, tu) = (k as u32, n as u32, t as u32);
    for g in [16, 32, 64] {
        let w: Vec<u16> = (0..ne * n * k).map(|i| {
            let code = if i % g == 0 { -127.0 } else { (rng.f() * 127.).round() };
            rb(code * 2f64.powi((i / g % 8) as i32 - 11))
        }).collect();
        let raw: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let bf = h.up16(&w);
        let q = h.up(&super::quant::quantize_olala_q8(&raw, g));
        let qd = h.up(&super::quant::quantize_olala_q8(&raw[..2 * n * k], g));
        let g = g as u32;
        for tiled in [false, true] {
            let y = h.upf(&vec![f32::NAN; n * t]);
            let z = h.upf(&vec![f32::NAN; n * t]);
            for (gb, weights, output) in [(0, bf, y), (g, qd, z)] {
                let (shader, groups) = if tiled {
                    (ok::gemm_w_mixed(ku, nu, 0, false, true, Epi::None, gb != 0, None, sg, gb), ok::gemm_groups(nu, tu))
                } else {
                    (ok::linear_w_mixed(ku, nu, 0, false, true, Epi::None, None, (gb != 0).then_some(1), None, sg, gb), ok::linear_groups(nu, tu))
                };
                h.run(&shader, &[prm, xb, weights, output], groups);
            }
            assert_eq!(H::downf(y, n * t), H::downf(z, n * t), "dense g{g} tiled {tiled}");
        }
        let y = h.up16(&vec![0xffff; n * m]);
        let z = h.up16(&vec![0xffff; n * m]);
        let u = h.up16(&vec![0xffff; n * m]);
        for (gb, weights, output) in [(0, bf, y), (g, q, z)] {
            let shader = ok::linear_w_mixed(ku, nu, 2, false, false, Epi::None, Some(kk as u32), (gb != 0).then_some(ne as u32), None, sg, gb);
            h.run(&shader, &[prm, xb, weights, output, ib], ok::linear_groups(nu, m as u32));
        }
        let shader = ok::linear_ex_w_mixed(&c, ku, nu, tu, rt, Epi::None, kk as u32, true, sg, g);
        h.run(&shader, &[prm, xb, q, u, tab], ok::ex_tiles_max(m as u32, ne as u32, rt) * nu.div_ceil(ok::LIN_ROWS));
        assert_eq!(H::down16(y, n * m), H::down16(z, n * m));
        assert_eq!(H::down16(y, n * m), H::down16(u, n * m));
    }
}

#[test]
fn q8_family_consistency() {
    let mut o = super::olala::OlalaOptions::default();
    for family in ["in_proj", "gate_proj", "W_B_k", "W_B_v", "invalid"] {
        o.q8 = vec![family.into()];
        assert!(o.q8_sites().is_err());
    }
    o.q4 = true;
    o.q8 = vec!["experts".into(), "lm_head".into()];
    assert_eq!(o.q8_sites().unwrap(), ["ex_in", "head"].into_iter().collect());
    assert!(o.q4_sites().unwrap().is_disjoint(&o.q8_sites().unwrap()));
    o.keep16 = vec!["experts".into()];
    assert!(o.q8_sites().is_err());
}

/// Integer-valued rows with exact Q8 scales 1/2/4/8. All partial sums
/// fit in the f32 significand. SIMT is exact here. The RDNA3 matrix
/// operation may differ even here, so also check against the exact CPU
/// sum using the existing gemm_cm_h_scale_cases error bound.
#[test]
fn q8_cooperative_exact_grid() {
    let Some(mut h) = H::new() else { return };
    if !super::olala::cm16_h16_for(&h.gpu) { eprintln!("SKIPPED: no suitable f16 cooperative tile"); return; }
    let sg = h.gpu.subgroup;
    let c = real_dims();
    let (ne, kk) = (c.moe.experts, c.moe.top_k);
    let (t, k, n) = (35usize, 384usize, 70usize);
    let (tu, ku, nu) = (t as u32, k as u32, n as u32);
    let m = t * kk;
    let rt = ok::EX_CM_RT;
    let mut rng = Rng(51);
    let x: Vec<_> = (0..t * k).map(|_| rb((rng.f() * 5.).round())).collect();
    let xb = h.up16(&x);
    let prm = h.upu(&[tu, 0, m as u32, 1]);
    let ids = (0..m).map(|i| [3, 5, 255, 0, 7, 81][i % 6]).collect::<Vec<_>>();
    let ib = h.upu(&ids);
    let tab = h.upu(&vec![0; ok::ex_table_words(&c, tu, rt)]);
    h.run(&ok::moe_sort(&c, tu, rt, sg), &[prm, ib, tab], 1);
    for g in [32, 64] {
        let w: Vec<u16> = (0..ne * n * k).map(|i| {
            let code = if i % g == 0 { 127. } else { (rng.f() * 127.).round() };
            rb(code * 2f64.powi((i / g % 4) as i32))
        }).collect();
        let raw: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let bfbuf = h.up16(&w);
        let q = h.up(&super::quant::quantize_olala_q8(&raw, g));
        let qd = h.up(&super::quant::quantize_olala_q8(&raw[..2 * n * k], g));
        let y = h.upf(&vec![f32::NAN; n * t]);
        let z = h.upf(&vec![f32::NAN; n * t]);
        h.run(&ok::linear(ku, nu, 0, false, true, Epi::None, None, sg), &[prm, xb, bfbuf, y], ok::linear_groups(nu, tu));
        h.run(&ok::gemm_cm_h_mixed(ku, nu, 0, true, Epi::None, true, None, 1, sg, g as u32), &[prm, xb, qd, z], ok::gemm_cm_groups(nu, tu, 1));
        let check = |simt: Vec<f64>, cm: Vec<f64>, experts: bool| {
            let mut max_err = 0f64;
            let mut mismatches = 0;
            let mut max_norm = 0f64;
            for (i, (&a, &b)) in simt.iter().zip(&cm).enumerate() {
                let row = i / n;
                let (r, e) = if experts { (row / kk, ids[row] as usize) } else { (row, 0) };
                let (mut sum, mut mag) = (0i64, 0i64);
                for j in 0..k {
                    let p = bf(x[r*k+j]) as i64 * bf(w[(e*n+i%n)*k+j]) as i64;
                    sum += p;
                    mag += p.abs();
                }
                let want = sum as f64;
                assert_eq!(a, if experts { bf(rb(want)) } else { want });
                let tol = (mag as f64) * 2f64.powi(-20) + if experts { want.abs() * 2f64.powi(-8) } else { 0.0 };
                assert!((b-want).abs() <= tol, "g{g}, experts={experts}, i={i}, want={want}, got={b}, tol={tol}");
                max_norm = max_norm.max((b-want).abs() / (mag as f64).max(1.0));
                max_err = max_err.max((a-b).abs());
                mismatches += usize::from(a != b);
            }
            eprintln!("[q8cm] g={g} experts={experts} mismatches={mismatches}/{} max_vs_simt={max_err} max_error_over_sum_abs={max_norm}", simt.len());
        };
        check(H::downf(y, n * t), H::downf(z, n * t), false);
        let y = h.up16(&vec![0xffff; n * m]);
        let z = h.up16(&vec![0xffff; n * m]);
        h.run(&ok::linear(ku, nu, 2, false, false, Epi::None, Some(kk as u32), sg), &[prm, xb, bfbuf, y, ib], ok::linear_groups(nu, m as u32));
        let shader = ok::ex_cm_h_mixed(&c, ku, nu, tu, Epi::None, kk as u32, true, sg, g as u32);
        h.run(&shader, &[prm, xb, q, z, tab], ok::ex_tiles_max(m as u32, ne as u32, rt) * nu.div_ceil(64));
        check(H::down16(y, n * m), H::down16(z, n * m), true);
    }
}
