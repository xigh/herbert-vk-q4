//! The kernels of the LFM3-VL vision tower that Gemma's ([`super::gemma_vision_kernels`]) and the prefill's do not
//! cover: the gated depthwise 3 × 3 convolution of its `conv` layers, and the projector's bias. Same rounding rules as
//! the other kernels: f32 inside an operation, the engine's 16-bit format at its output. The rows come from the state
//! words (`state[STATE_ROWS]`), so one pipeline serves every image.

use super::kernels::done;
use super::types::{Emitted, STATE_ROWS};
use crate::spv::{Elem, Kernel};

const WG: u32 = 256;

/// The convolution's gate: `g[r][c] = h16(B[r][c]·x[r][c])`, `B` and `x` the first and last thirds of the rows of
/// `in_proj`'s output `[rows][3·d]` (`B | C | x`). Bindings `state, bcx, g ([rows][d])`; groups `ceil(rows·d / 256)`.
pub fn conv_gate(d: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let st = k.buffer(0, Elem::U32);
    let bcx = k.buffer(1, Elem::U16);
    let g = k.buffer(2, Elem::U16);
    let i = k.global_id();
    let ri = k.u(STATE_ROWS);
    let rows = k.ld(st, ri);
    let dc = k.u(d);
    let total = k.imul(rows, dc);
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let r = k.udiv(i, dc);
        let c = k.umod(i, dc);
        let d3 = k.u(3 * d);
        let base = k.imul(r, d3);
        let bat = k.iadd(base, c);
        let two_d = k.u(2 * d);
        let xat = k.iadd(bat, two_d);
        let bh = k.ld(bcx, bat);
        let xh = k.ld(bcx, xat);
        let b = k.half_to_f(bh);
        let x = k.half_to_f(xh);
        let y = k.fmul(b, x);
        let h = k.f_to_half(y);
        k.st(g, i, h);
    });
    done(format!("l3v_conv_gate_{d}"), k, 3)
}

/// The depthwise 3 × 3 convolution and its output gate: `y[r][c] = h16(C[r][c]·h16(Σ_t w[t][c]·g[n_t(r)][c]))`, the
/// nine taps in order (an FMA each, f32), `n_t(r)` the row of the patch's neighbour `t` (`[rows][9]` u32, raster order
/// of the 3 × 3 window; `u32::MAX` outside the grid: no term), `w` the kernel transposed `[9][d]`, `C` the middle third
/// of `in_proj`'s rows. Bindings `state, g, bcx, neighbours, w, y ([rows][d])`; groups `ceil(rows·d / 256)`.
pub fn conv_dw(d: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let st = k.buffer(0, Elem::U32);
    let g = k.buffer(1, Elem::U16);
    let bcx = k.buffer(2, Elem::U16);
    let nb = k.buffer(3, Elem::U32);
    let w = k.buffer(4, Elem::U16);
    let y = k.buffer(5, Elem::U16);
    let i = k.global_id();
    let ri = k.u(STATE_ROWS);
    let rows = k.ld(st, ri);
    let dc = k.u(d);
    let total = k.imul(rows, dc);
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let r = k.udiv(i, dc);
        let c = k.umod(i, dc);
        let nine = k.u(9);
        let nbase = k.imul(r, nine);
        let zero = k.f(0.0);
        let acc = k.var_f32(zero);
        let none = k.u(u32::MAX);
        for t in 0..9 {
            let tc = k.u(t);
            let at = k.iadd(nbase, tc);
            let n = k.ld(nb, at);
            let some = k.ine(n, none);
            k.if_(some, |k| {
                let nrow = k.imul(n, dc);
                let gat = k.iadd(nrow, c);
                let gh = k.ld(g, gat);
                let gv = k.half_to_f(gh);
                let toff = k.u(t * d);
                let wat = k.iadd(toff, c);
                let wh = k.ld(w, wat);
                let wv = k.half_to_f(wh);
                let a = k.get(acc);
                let s = k.fma(wv, gv, a);
                k.set(acc, s);
            });
        }
        let a = k.get(acc);
        let conv = k.round_half(a);
        let d3 = k.u(3 * d);
        let base = k.imul(r, d3);
        let cat = k.iadd(base, dc);
        let cat = k.iadd(cat, c);
        let ch = k.ld(bcx, cat);
        let cv = k.half_to_f(ch);
        let o = k.fmul(cv, conv);
        let h = k.f_to_half(o);
        k.st(y, i, h);
    });
    done(format!("l3v_conv_dw_{d}"), k, 6)
}

/// The projector's last bias: `y[r][c] = h16(u[r][c] + b[c])`, `u` the GEMM's f32 output. Bindings `state, u (f32
/// [rows][n]), b (f32 [n]), y ([rows][n])`; groups `ceil(rows·n / 256)`.
pub fn bias_rows(n: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let st = k.buffer(0, Elem::U32);
    let u = k.buffer(1, Elem::F32);
    let b = k.buffer(2, Elem::F32);
    let y = k.buffer(3, Elem::U16);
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
        let s = k.fadd(x, bv);
        let h = k.f_to_half(s);
        k.st(y, i, h);
    });
    done(format!("l3v_bias_rows_{n}"), k, 4)
}
