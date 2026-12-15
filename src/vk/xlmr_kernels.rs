//! The kernels XLM-RoBERTa's encoder adds (`vk/xlmr.rs`: bge-m3, bge-reranker-v2-m3), emitted as SPIR-V: the biases of the
//! projections and the split of `q | k | v` (the attention's `1/√hd` folded into `q`), the exact GeLU (`erf`, transformers'
//! `gelu`), the residual add followed by the LayerNorm of a post-norm layer. The projections are the prefill's GEMMs with f32
//! outputs, the attention the tensor-core one of the vision tower (`gemma_fatc::sdpa_tc` with `full`).
//!
//! The residual stream stays in f32 from one layer to the next; what a GEMM or the attention reads is in the engine's 16-bit
//! format (f16 by default), rounded once where it is written. The rows of the block are word 3 of the state words (the GEMMs'),
//! so that one pipeline serves every block.

use super::kernels::done;
use super::types::{Emitted, STATE_ROWS};
use crate::spv::{Elem, Kernel};
use rspirv::spirv::Word;

const WG: u32 = 256;

/// `q[r] = h16((y[r][0..w] + b)·scale)`, `k[r]`, `v[r]` (`y[r][w..2w]`, `y[r][2w..3w]` plus their biases) rounded to the
/// 16-bit format, each `[rows][w]` (`[row][head][hd]`, the layout of the tensor-core attention's `full` mode), `w = heads·hd`.
/// `scale` is the attention's `1/√hd` (a power of two for bge-m3's 64: exact), the attention's own scale being 1. Bindings
/// `state, y (f32 [rows][3w]), b (f32 [3w]), q, k, v`; groups `ceil(rows·3w / 256)`.
pub fn qkv_split(w: u32, scale: f32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let st = k.buffer(0, Elem::U32);
    let y = k.buffer(1, Elem::F32);
    let b = k.buffer(2, Elem::F32);
    let q = k.buffer(3, Elem::U16);
    let kk = k.buffer(4, Elem::U16);
    let v = k.buffer(5, Elem::U16);
    let i = k.global_id();
    let ri = k.u(STATE_ROWS);
    let rows = k.ld(st, ri);
    let w3 = k.u(3 * w);
    let total = k.imul(rows, w3);
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let r = k.udiv(i, w3);
        let c = k.umod(i, w3);
        let x = k.ld(y, i);
        let bv = k.ld(b, c);
        let x = k.fadd(x, bv);
        let wc = k.u(w);
        let which = k.udiv(c, wc);
        let j = k.umod(c, wc);
        let at = k.imul(r, wc);
        let at = k.iadd(at, j);
        let zero = k.u(0);
        let one = k.u(1);
        let is_q = k.ieq(which, zero);
        k.if_(is_q, |k| {
            let s = k.f(scale);
            let xs = k.fmul(x, s);
            let h = k.f_to_half(xs);
            k.st(q, at, h);
        });
        let is_k = k.ieq(which, one);
        k.if_(is_k, |k| {
            let h = k.f_to_half(x);
            k.st(kk, at, h);
        });
        let two = k.u(2);
        let is_v = k.ieq(which, two);
        k.if_(is_v, |k| {
            let h = k.f_to_half(x);
            k.st(v, at, h);
        });
    });
    done(format!("x_qkv_split_{w}"), k, 6)
}

/// `erfc(z)` to about 1.2·10⁻⁷ relative (Numerical Recipes' `erfcc`, Chebyshev, as the CUDA engine's): `t·exp(−z² + P(t))`,
/// `t = 1/(1 + |z|/2)`, `2 − that` for `z < 0`.
fn erfc(k: &mut Kernel, z: Word) -> Word {
    const C: [f32; 10] = [-1.265_512_2, 1.000_023_7, 0.374_091_96, 0.096_784_18, -0.186_288_06, 0.278_868_07, -1.135_203_98, 1.488_515_87, -0.822_152_23, 0.170_872_77];
    let nz = k.fneg(z);
    let a = k.fmax(z, nz);
    let half = k.f(0.5);
    let one = k.f(1.0);
    let d = k.fma(a, half, one);
    let t = k.fdiv(one, d);
    let mut p = k.f(C[9]);
    for &c in C[..9].iter().rev() {
        let cc = k.f(c);
        p = k.fma(p, t, cc);
    }
    let zz = k.fmul(z, z);
    let e = k.fsub(p, zz);
    let e = k.exp(e);
    let ans = k.fmul(t, e);
    let zero = k.f(0.0);
    let neg = k.fgt(zero, z);
    let two = k.f(2.0);
    let other = k.fsub(two, ans);
    k.select_f(neg, other, ans)
}

/// `g[r] = h16(gelu(u[r] + b))`, the exact GeLU `½·x·erfc(−x/√2)` (transformers' `gelu`). Bindings `state, u (f32 [rows][n]),
/// b (f32 [n]), g ([rows][n])`; groups `ceil(rows·n / 256)`.
pub fn bias_gelu(n: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let st = k.buffer(0, Elem::U32);
    let u = k.buffer(1, Elem::F32);
    let b = k.buffer(2, Elem::F32);
    let g = k.buffer(3, Elem::U16);
    let i = k.global_id();
    let ri = k.u(STATE_ROWS);
    let rows = k.ld(st, ri);
    let nc = k.u(n);
    let total = k.imul(rows, nc);
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let c = k.umod(i, nc);
        let x = k.ld(u, i);
        let bv = k.ld(b, c);
        let x = k.fadd(x, bv);
        let s = k.f(-std::f32::consts::FRAC_1_SQRT_2);
        let z = k.fmul(x, s);
        let e = erfc(k, z);
        let half = k.f(0.5);
        let hx = k.fmul(x, half);
        let y = k.fmul(hx, e);
        let h = k.f_to_half(y);
        k.st(g, i, h);
    });
    done(format!("x_bias_gelu_{n}"), k, 4)
}

/// The residual add and the LayerNorm of a post-norm layer: `v = t[r] + b + h[r]` (f32), `h[r] = (v − μ)/√(σ² + eps)·γ + β`
/// (f32, the next residual) and `x[r] = h16(h[r])` (the next GEMM's input). The mean first, then the variance around it, as
/// `torch.layer_norm`. Also the embeddings' LayerNorm: `t` the rows of the word table, `b` the token type's row, `h` the
/// positions' rows. Bindings `t (f32 [rows][d]), b, gamma, beta (f32 [d]), h (f32 [rows][d]), x ([rows][d])`; one group per
/// row, `d` a multiple of 256.
pub fn add_ln(d: u32, eps: f32, sg: u32) -> Emitted {
    assert!(d.is_multiple_of(WG), "LayerNorm of {d}: a multiple of {WG}");
    let per = d / WG;
    let mut k = Kernel::new(WG, sg);
    let t = k.buffer(0, Elem::F32);
    let b = k.buffer(1, Elem::F32);
    let gamma = k.buffer(2, Elem::F32);
    let beta = k.buffer(3, Elem::F32);
    let h = k.buffer(4, Elem::F32);
    let x = k.buffer(5, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let row = k.flat_group();
    let lid = k.local_id();
    let dc = k.u(d);
    let base = k.imul(row, dc);
    let mut v = Vec::with_capacity(per as usize);
    let mut cols = Vec::with_capacity(per as usize);
    let mut sum = k.f(0.0);
    for e in 0..per {
        let off = k.u(e * WG);
        let c = k.iadd(lid, off);
        let at = k.iadd(base, c);
        let tv = k.ld(t, at);
        let bv = k.ld(b, c);
        let hv = k.ld(h, at);
        let s = k.fadd(tv, bv);
        let s = k.fadd(s, hv);
        sum = k.fadd(sum, s);
        v.push(s);
        cols.push((c, at));
    }
    let total = k.wg_reduce(sum, scratch, false);
    let inv_d = k.f(1.0 / d as f32);
    let mean = k.fmul(total, inv_d);
    k.barrier();
    let mut sq = k.f(0.0);
    let mut dv = Vec::with_capacity(per as usize);
    for &s in &v {
        let c = k.fsub(s, mean);
        sq = k.fma(c, c, sq);
        dv.push(c);
    }
    let total = k.wg_reduce(sq, scratch, false);
    let var = k.fmul(total, inv_d);
    let e = k.f(eps);
    let var = k.fadd(var, e);
    let r = k.sqrt(var);
    let one = k.f(1.0);
    let inv = k.fdiv(one, r);
    for (&c, &(col, at)) in dv.iter().zip(&cols) {
        let gv = k.ld(gamma, col);
        let bt = k.ld(beta, col);
        let n = k.fmul(c, inv);
        let y = k.fma(n, gv, bt);
        k.st(h, at, y);
        let o = k.f_to_half(y);
        k.st(x, at, o);
    }
    done(format!("x_add_ln_{d}"), k, 6)
}
