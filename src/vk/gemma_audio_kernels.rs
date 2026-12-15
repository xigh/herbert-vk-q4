//! The kernels of the Gemma-4 audio tower that the vision tower's do not
//! cover: the two strided convolutions with their LayerNorm, the Conformer's
//! norms, activations and light convolution, and the chunked local attention
//! with relative positions. Same rounding rules as the others: f32 inside an
//! operation, bf16 at its output (the reference module runs in bf16 and keeps
//! the attention's scores, softmax and weighted sum in f32).

use super::dntc::zero_unless;
use super::kernels::done;
use super::types::Emitted;
use crate::spv::{CoopElem, Elem, Kernel};

const WG: u32 = 256;

/// `y[t'][f'][c] = relu(LayerNorm_c(bf16(Σ w[c][kt][kf] · x[2t'+kt−1][2f'+kf−1])))`:
/// the first subsampling layer, one input channel, 128 output channels, a
/// 3 × 3 kernel at stride 2 with one zero of padding, mean-centred norm with a
/// weight and no bias. One group per output position, one invocation per
/// channel. Bindings `x [t_in][128], w [128][9], norm [128], y [t_out][64][128]`.
pub fn conv0(t_in: u32, eps: f32, sg: u32) -> Emitted {
    const CH: u32 = 128;
    const FIN: u32 = 128;
    const FOUT: u32 = 64;
    let mut k = Kernel::new(WG, sg);
    let x = k.buffer(0, Elem::U16);
    let w = k.buffer(1, Elem::U16);
    let nw = k.buffer(2, Elem::U16);
    let y = k.buffer(3, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let g = k.flat_group();
    let lid = k.local_id();
    let fo = k.u(FOUT);
    let tp = k.udiv(g, fo);
    let fp = k.umod(g, fo);
    let chc = k.u(CH);
    let active = k.ult(lid, chc);
    let zero = k.f(0.0);
    let acc = k.var_f32(zero);
    k.if_(active, |k| {
        let two = k.u(2);
        let t2 = k.imul(tp, two);
        let f2 = k.imul(fp, two);
        let tin = k.u(t_in);
        let fin = k.u(FIN);
        let one = k.u(1);
        for kt in 0..3 {
            for kf in 0..3 {
                let ktc = k.u(kt);
                let kfc = k.u(kf);
                let tt = k.iadd(t2, ktc);
                let tm = k.isub(tt, one);
                let ff = k.iadd(f2, kfc);
                let fm = k.isub(ff, one);
                let v1 = k.ult(tm, tin);
                let v2 = k.ult(fm, fin);
                let ok = k.land(v1, v2);
                k.if_(ok, |k| {
                    let r = k.imul(tm, fin);
                    let at = k.iadd(r, fm);
                    let xh = k.ld(x, at);
                    let xv = k.half_to_f(xh);
                    let nine = k.u(9);
                    let wb = k.imul(lid, nine);
                    let tap = k.u(kt * 3 + kf);
                    let wa = k.iadd(wb, tap);
                    let wh = k.ld(w, wa);
                    let wv = k.half_to_f(wh);
                    let a = k.get(acc);
                    let a = k.fma(xv, wv, a);
                    k.set(acc, a);
                });
            }
        }
    });
    let a = k.get(acc);
    let v = k.round_half(a);
    let v = k.select_f(active, v, zero);
    let s = k.wg_reduce(v, scratch, false);
    let inv_n = k.f(1.0 / CH as f32);
    let mean = k.fmul(s, inv_n);
    let d = k.fsub(v, mean);
    let d = k.select_f(active, d, zero);
    let dd = k.fmul(d, d);
    let ss = k.wg_reduce(dd, scratch, false);
    let var = k.fmul(ss, inv_n);
    let e = k.f(eps);
    let var = k.fadd(var, e);
    let r = k.sqrt(var);
    let one = k.f(1.0);
    let inv = k.fdiv(one, r);
    k.if_(active, |k| {
        let wh = k.ld(nw, lid);
        let wf = k.half_to_f(wh);
        let n = k.fmul(d, inv);
        let n = k.fmul(n, wf);
        let z = k.f(0.0);
        let n = k.fmax(n, z);
        let b = k.f_to_half(n);
        let base = k.imul(g, chc);
        let at = k.iadd(base, lid);
        k.st(y, at, b);
    });
    done(format!("a_conv0_t{t_in}"), k, 4)
}

/// The second subsampling layer: 128 → 32 channels over the 64 mel bins left,
/// stride 2 each way, same norm and ReLU. One group per output position; the
/// 256 invocations are 32 channels × 8 slices of 16 input channels, summed
/// through shared memory. Bindings `x [t_in][64][128], w [32][128][9],
/// norm [32], y [t_out][32][32]` (the `[t_out][1024]` the projection reads).
pub fn conv1(t_in: u32, eps: f32, sg: u32) -> Emitted {
    const CIN: u32 = 128;
    const COUT: u32 = 32;
    const FIN: u32 = 64;
    const FOUT: u32 = 32;
    const SLICE: u32 = 16;
    let mut k = Kernel::new(WG, sg);
    let x = k.buffer(0, Elem::U16);
    let w = k.buffer(1, Elem::U16);
    let nw = k.buffer(2, Elem::U16);
    let y = k.buffer(3, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let part = k.shared(WG, true);
    let g = k.flat_group();
    let lid = k.local_id();
    let fo = k.u(FOUT);
    let tp = k.udiv(g, fo);
    let fp = k.umod(g, fo);
    let mask = k.u(COUT - 1);
    let co = k.and(lid, mask);
    let five = k.u(5);
    let slice = k.shr(lid, five);
    let slice_c = k.u(SLICE);
    let ci0 = k.imul(slice, slice_c);
    let ci1 = k.iadd(ci0, slice_c);
    let zero = k.f(0.0);
    let acc = k.var_f32(zero);
    let two = k.u(2);
    let t2 = k.imul(tp, two);
    let f2 = k.imul(fp, two);
    let tin = k.u(t_in);
    let fin = k.u(FIN);
    let one = k.u(1);
    let cin = k.u(CIN);
    let taps = k.u(CIN * 9);
    let wrow = k.imul(co, taps);
    for kt in 0..3 {
        for kf in 0..3 {
            let ktc = k.u(kt);
            let kfc = k.u(kf);
            let tt = k.iadd(t2, ktc);
            let tm = k.isub(tt, one);
            let ff = k.iadd(f2, kfc);
            let fm = k.isub(ff, one);
            let v1 = k.ult(tm, tin);
            let v2 = k.ult(fm, fin);
            let ok = k.land(v1, v2);
            k.if_(ok, |k| {
                let r = k.imul(tm, fin);
                let r = k.iadd(r, fm);
                let xrow = k.imul(r, cin);
                let tap = k.u(kt * 3 + kf);
                let nine = k.u(9);
                k.for_(ci0, ci1, one, |k, ci| {
                    let xa = k.iadd(xrow, ci);
                    let xh = k.ld(x, xa);
                    let xv = k.half_to_f(xh);
                    let c9 = k.imul(ci, nine);
                    let wa = k.iadd(wrow, c9);
                    let wa = k.iadd(wa, tap);
                    let wh = k.ld(w, wa);
                    let wv = k.half_to_f(wh);
                    let a = k.get(acc);
                    let a = k.fma(xv, wv, a);
                    k.set(acc, a);
                });
            });
        }
    }
    let a = k.get(acc);
    k.sst(part, lid, a);
    k.barrier();
    let coc = k.u(COUT);
    let active = k.ult(lid, coc);
    let sum = k.var_f32(zero);
    k.if_(active, |k| {
        let eight = k.u(8);
        let z = k.u(0);
        k.for_(z, eight, one, |k, s| {
            let sh = k.u(5);
            let off = k.shl(s, sh);
            let at = k.iadd(off, lid);
            let p = k.sld(part, at);
            let c = k.get(sum);
            let c = k.fadd(c, p);
            k.set(sum, c);
        });
    });
    let t = k.get(sum);
    let v = k.round_half(t);
    let v = k.select_f(active, v, zero);
    let s = k.wg_reduce(v, scratch, false);
    let inv_n = k.f(1.0 / COUT as f32);
    let mean = k.fmul(s, inv_n);
    let d = k.fsub(v, mean);
    let d = k.select_f(active, d, zero);
    let dd = k.fmul(d, d);
    let ss = k.wg_reduce(dd, scratch, false);
    let var = k.fmul(ss, inv_n);
    let e = k.f(eps);
    let var = k.fadd(var, e);
    let r = k.sqrt(var);
    let onef = k.f(1.0);
    let inv = k.fdiv(onef, r);
    k.if_(active, |k| {
        let wh = k.ld(nw, lid);
        let wf = k.half_to_f(wh);
        let n = k.fmul(d, inv);
        let n = k.fmul(n, wf);
        let z = k.f(0.0);
        let n = k.fmax(n, z);
        let b = k.f_to_half(n);
        let base = k.imul(g, coc);
        let at = k.iadd(base, lid);
        k.st(y, at, b);
    });
    done(format!("a_conv1_t{t_in}"), k, 4)
}

/// RMSNorm of each row of `x` after a clamp to `±clip`, with the weight:
/// `n = bf16(x̂·w)`; with `silu`, `n = bf16(n·σ(n))`; with `res`,
/// `y = bf16(r + bf16(scale·n))`, else `y = n`. One group per row. Bindings
/// `x, w, [r], y`.
pub fn norm(d: u32, eps: f32, clip: f32, res: bool, scale: f32, silu: bool, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let x = k.buffer(0, Elem::U16);
    let w = k.buffer(1, Elem::U16);
    let (r, y) = if res {
        let r = k.buffer(2, Elem::U16);
        (Some(r), k.buffer(3, Elem::U16))
    } else {
        (None, k.buffer(2, Elem::U16))
    };
    let scratch = k.shared(k.subgroups() + 1, true);
    let row = k.flat_group();
    let lid = k.local_id();
    let (dn, step) = (k.u(d), k.u(WG));
    let base = k.imul(row, dn);
    let (lo, hi) = (k.f(-clip), k.f(clip));
    let zero = k.f(0.0);
    let acc = k.var_f32(zero);
    k.for_(lid, dn, step, |k, i| {
        let at = k.iadd(base, i);
        let h = k.ld(x, at);
        let v = k.half_to_f(h);
        let v = k.fmin(v, hi);
        let v = k.fmax(v, lo);
        let c = k.get(acc);
        let n = k.fma(v, v, c);
        k.set(acc, n);
    });
    let c = k.get(acc);
    let ss = k.wg_reduce(c, scratch, false);
    let inv_d = k.f(1.0 / d as f32);
    let m = k.fmul(ss, inv_d);
    let e = k.f(eps);
    let m = k.fadd(m, e);
    let rt = k.sqrt(m);
    let one = k.f(1.0);
    let inv = k.fdiv(one, rt);
    k.for_(lid, dn, step, |k, i| {
        let at = k.iadd(base, i);
        let h = k.ld(x, at);
        let v = k.half_to_f(h);
        let v = k.fmin(v, hi);
        let v = k.fmax(v, lo);
        let wh = k.ld(w, i);
        let wf = k.half_to_f(wh);
        let n = k.fmul(v, inv);
        let n = k.fmul(n, wf);
        let mut n = k.round_half(n);
        if silu {
            let s = k.sigmoid(n);
            n = k.fmul(n, s);
            n = k.round_half(n);
        }
        let out = if let Some(r) = r {
            let mut s = n;
            if scale != 1.0 {
                let sc = k.f(scale);
                s = k.fmul(n, sc);
                s = k.round_half(s);
            }
            let rh = k.ld(r, at);
            let rf = k.half_to_f(rh);
            k.fadd(rf, s)
        } else {
            n
        };
        let b = k.f_to_half(out);
        k.st(y, at, b);
    });
    let tag = format!("a_norm_{d}_c{}_r{}_s{}_{}", clip.to_bits(), res as u8, scale.to_bits(), silu as u8);
    done(tag, k, if res { 4 } else { 3 })
}

/// `y = bf16(x·σ(x))`. Bindings `x, y`; groups `ceil(n / 256)`.
pub fn silu(n: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let x = k.buffer(0, Elem::U16);
    let y = k.buffer(1, Elem::U16);
    let i = k.global_id();
    let total = k.u(n);
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let h = k.ld(x, i);
        let v = k.half_to_f(h);
        let s = k.sigmoid(v);
        let o = k.fmul(v, s);
        let b = k.f_to_half(o);
        k.st(y, i, b);
    });
    done(format!("a_silu_{n}"), k, 2)
}

/// `z = bf16(a + b)`. Bindings `a, b, z`; groups `ceil(n / 256)`.
pub fn add(n: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let a = k.buffer(0, Elem::U16);
    let b = k.buffer(1, Elem::U16);
    let z = k.buffer(2, Elem::U16);
    let i = k.global_id();
    let total = k.u(n);
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let ah = k.ld(a, i);
        let bh = k.ld(b, i);
        let av = k.half_to_f(ah);
        let bv = k.half_to_f(bh);
        let s = k.fadd(av, bv);
        let o = k.f_to_half(s);
        k.st(z, i, o);
    });
    done(format!("a_add_{n}"), k, 3)
}

/// The light convolution's core: `glu` of the `[t][2c]` projection (first
/// half × σ(second half), one rounding), a causal depthwise convolution of
/// `taps` taps, rounded to bf16 and clamped to `±clip`. Bindings `s [t][2c],
/// w [c][taps], y [t][c]`; groups `ceil(t·c / 256)`.
pub fn glu_dwconv(t: u32, c: u32, taps: u32, clip: f32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let s = k.buffer(0, Elem::U16);
    let w = k.buffer(1, Elem::U16);
    let y = k.buffer(2, Elem::U16);
    let i = k.global_id();
    let total = k.u(t * c);
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let cc = k.u(c);
        let tt = k.udiv(i, cc);
        let ch = k.umod(i, cc);
        let two_c = k.u(2 * c);
        let zero = k.f(0.0);
        let acc = k.var_f32(zero);
        let wbase = k.u(taps);
        let wrow = k.imul(ch, wbase);
        let tn = k.u(t);
        for j in 0..taps {
            // Input frame t − (taps − 1) + j; before the start it is zero.
            let back = k.u(taps - 1 - j);
            let src = k.isub(tt, back);
            let ok = k.ult(src, tn);
            k.if_(ok, |k| {
                let row = k.imul(src, two_c);
                let a_at = k.iadd(row, ch);
                let b_at = k.iadd(a_at, cc);
                let ah = k.ld(s, a_at);
                let bh = k.ld(s, b_at);
                let av = k.half_to_f(ah);
                let bv = k.half_to_f(bh);
                let gate = k.sigmoid(bv);
                let g = k.fmul(av, gate);
                let g = k.round_half(g);
                let jj = k.u(j);
                let wa = k.iadd(wrow, jj);
                let wh = k.ld(w, wa);
                let wf = k.half_to_f(wh);
                let a = k.get(acc);
                let a = k.fma(g, wf, a);
                k.set(acc, a);
            });
        }
        let a = k.get(acc);
        let a = k.round_half(a);
        let (lo, hi) = (k.f(-clip), k.f(clip));
        let a = k.fmin(a, hi);
        let a = k.fmax(a, lo);
        let b = k.f_to_half(a);
        k.st(y, i, b);
    });
    done(format!("a_glu_dw_{t}x{c}k{taps}"), k, 3)
}

/// Chunked local attention of one head per group, one query per group: the
/// `window` keys `t − a` (`a = 0..window`) with the relative term
/// `q · relk[window − a]`, both scaled as the reference does (`q·q_scale·
/// softplus(per_dim_scale)`, `k·k_scale`), soft-capped, softmaxed and summed
/// in f32, rounded to bf16 at the output. The block/context bookkeeping of
/// the reference reduces to exactly that window. Bindings `q, k, v [t][h·hd],
/// relk [window + 1][h·hd], softplus [hd], out [t][h·hd]`; groups `t·h`.
#[allow(clippy::too_many_arguments)]
pub fn attention(heads: u32, hd: u32, window: u32, q_scale: f32, k_scale: f32, cap: f32, sg: u32) -> Emitted {
    assert!(window <= WG && hd <= WG);
    let mut k = Kernel::new(WG, sg);
    k.precise = true;
    let q = k.buffer(0, Elem::U16);
    let kk = k.buffer(1, Elem::U16);
    let v = k.buffer(2, Elem::U16);
    let relk = k.buffer(3, Elem::U16);
    let sp = k.buffer(4, Elem::U16);
    let out = k.buffer(5, Elem::U16);
    let qs = k.shared(hd, true);
    let sc = k.shared(window, true);
    let g = k.flat_group();
    let lid = k.local_id();
    let hc = k.u(heads);
    let tq = k.udiv(g, hc);
    let head = k.umod(g, hc);
    let (hdc, wn) = (k.u(hd), k.u(window));
    let width = k.u(heads * hd);
    let hoff = k.imul(head, hdc);
    let base = k.imul(tq, width);
    let base = k.iadd(base, hoff);
    let in_hd = k.ult(lid, hdc);
    k.if_(in_hd, |k| {
        let at = k.iadd(base, lid);
        let h = k.ld(q, at);
        let f = k.half_to_f(h);
        let s = k.f(q_scale);
        let f = k.fmul(f, s);
        let ph = k.ld(sp, lid);
        let pf = k.half_to_f(ph);
        let f = k.fmul(f, pf);
        k.sst(qs, lid, f);
    });
    k.barrier();
    let in_w = k.ult(lid, wn);
    k.if_(in_w, |k| {
        let a = lid;
        let behind = k.ult(tq, a);
        let valid = k.b_not(behind);
        k.if_else(
            valid,
            |k| {
                let key = k.isub(tq, a);
                let krow = k.imul(key, width);
                let krow = k.iadd(krow, hoff);
                let rp = k.isub(wn, a);
                let rrow = k.imul(rp, width);
                let rrow = k.iadd(rrow, hoff);
                let zero = k.f(0.0);
                let ac = k.var_f32(zero);
                let bd = k.var_f32(zero);
                let z = k.u(0);
                let one = k.u(1);
                k.for_(z, hdc, one, |k, d| {
                    let qv = k.sld(qs, d);
                    let ka = k.iadd(krow, d);
                    let kh = k.ld(kk, ka);
                    let kf = k.half_to_f(kh);
                    let ra = k.iadd(rrow, d);
                    let rh = k.ld(relk, ra);
                    let rf = k.half_to_f(rh);
                    let c = k.get(ac);
                    let c = k.fma(qv, kf, c);
                    k.set(ac, c);
                    let b = k.get(bd);
                    let b = k.fma(qv, rf, b);
                    k.set(bd, b);
                });
                let c = k.get(ac);
                let ks = k.f(k_scale);
                let c = k.fmul(c, ks);
                let b = k.get(bd);
                let l = k.fadd(c, b);
                let inv_cap = k.f(1.0 / cap);
                let l = k.fmul(l, inv_cap);
                // tanh(x) = 1 − 2 / (e^{2x} + 1)
                let two = k.f(2.0);
                let l2 = k.fmul(l, two);
                let e = k.exp(l2);
                let onef = k.f(1.0);
                let den = k.fadd(e, onef);
                let q2 = k.fdiv(two, den);
                let th = k.fsub(onef, q2);
                let capf = k.f(cap);
                let l = k.fmul(th, capf);
                k.sst(sc, a, l);
            },
            |k| {
                let neg = k.f(-1e30);
                k.sst(sc, a, neg);
            },
        );
    });
    k.barrier();
    let neg = k.f(-1e30);
    let mx = k.var_f32(neg);
    for a in 0..window {
        let ac = k.u(a);
        let s = k.sld(sc, ac);
        let m = k.get(mx);
        let m = k.fmax(m, s);
        k.set(mx, m);
    }
    let m = k.get(mx);
    let zero = k.f(0.0);
    let sum = k.var_f32(zero);
    for a in 0..window {
        let ac = k.u(a);
        let s = k.sld(sc, ac);
        let d = k.fsub(s, m);
        let e = k.exp(d);
        let c = k.get(sum);
        let c = k.fadd(c, e);
        k.set(sum, c);
    }
    let total = k.get(sum);
    let onef = k.f(1.0);
    let inv = k.fdiv(onef, total);
    k.if_(in_hd, |k| {
        let zero = k.f(0.0);
        let acc = k.var_f32(zero);
        for a in 0..window {
            let ac = k.u(a);
            let behind = k.ult(tq, ac);
            let valid = k.b_not(behind);
            k.if_(valid, |k| {
                let s = k.sld(sc, ac);
                let d = k.fsub(s, m);
                let e = k.exp(d);
                let wgt = k.fmul(e, inv);
                let key = k.isub(tq, ac);
                let vrow = k.imul(key, width);
                let vrow = k.iadd(vrow, hoff);
                let va = k.iadd(vrow, lid);
                let vh = k.ld(v, va);
                let vf = k.half_to_f(vh);
                let c = k.get(acc);
                let c = k.fma(wgt, vf, c);
                k.set(acc, c);
            });
        }
        let o = k.get(acc);
        let b = k.f_to_half(o);
        let at = k.iadd(base, lid);
        k.st(out, at, b);
    });
    done(format!("a_attn_h{heads}d{hd}w{window}"), k, 6)
}

/// The soft cap of [`attention`]'s logits, `cap · tanh(l / cap)` as `cap · (1 − 2 / (e^{2l/cap} + 1))`: the same operations in
/// every attention of the tower, so that the tiled kernels round as the row one.
fn soft_cap(k: &mut Kernel, l: rspirv::spirv::Word, cap: f32) -> rspirv::spirv::Word {
    let inv_cap = k.f(1.0 / cap);
    let l = k.fmul(l, inv_cap);
    let two = k.f(2.0);
    let l2 = k.fmul(l, two);
    let e = k.exp(l2);
    let onef = k.f(1.0);
    let den = k.fadd(e, onef);
    let q2 = k.fdiv(two, den);
    let th = k.fsub(onef, q2);
    let capf = k.f(cap);
    k.fmul(th, capf)
}

/// Workgroup memory of [`attention_tiles`], bytes, for tiles of `tq` queries.
pub fn attention_tiles_bytes(hd: u32, window: u32, tq: u32) -> u32 {
    let nk = tq + window - 1;
    4 * (tq * hd + 2 * nk * hd + (window + 1) * hd + tq * window + 2 * tq)
}

/// The largest tile of queries (32, 16, 8 or 4) whose [`attention_tiles`] fits `limit` bytes of workgroup memory.
pub fn attention_tiles_rows(hd: u32, window: u32, limit: u32) -> Option<u32> {
    [32, 16, 8, 4].into_iter().find(|&tq| attention_tiles_bytes(hd, window, tq) <= limit)
}

/// [`attention`] by tiles of `tq` queries of one head per group: the group stages its queries (scaled), the `tq + window − 1`
/// keys and values they see and the relative keys in workgroup memory once, then computes each score, each softmax and each
/// output element with the operations of [`attention`] in its order (the same bits). Bindings those of [`attention`], then
/// `st` (u32, the tokens at `[3]`); groups `⌈t / tq⌉ · heads`.
#[allow(clippy::too_many_arguments)]
pub fn attention_tiles(heads: u32, hd: u32, window: u32, tq: u32, q_scale: f32, k_scale: f32, cap: f32, sg: u32) -> Emitted {
    assert!(window >= 1 && tq >= 1);
    let nk = tq + window - 1;
    let mut k = Kernel::new(WG, sg);
    k.precise = true;
    let q = k.buffer(0, Elem::U16);
    let kk = k.buffer(1, Elem::U16);
    let v = k.buffer(2, Elem::U16);
    let relk = k.buffer(3, Elem::U16);
    let sp = k.buffer(4, Elem::U16);
    let out = k.buffer(5, Elem::U16);
    let st = k.buffer(6, Elem::U32);
    let qs = k.shared(tq * hd, true);
    let ks = k.shared(nk * hd, true);
    let vs = k.shared(nk * hd, true);
    let rs = k.shared((window + 1) * hd, true);
    let sc = k.shared(tq * window, true);
    let mxs = k.shared(tq, true);
    let invs = k.shared(tq, true);
    let t = {
        let i = k.u(3);
        k.ld(st, i)
    };
    let g = k.flat_group();
    let lid = k.local_id();
    let hc = k.u(heads);
    let tile = k.udiv(g, hc);
    let head = k.umod(g, hc);
    let (hdc, wn, wgc) = (k.u(hd), k.u(window), k.u(WG));
    let width = k.u(heads * hd);
    let hoff = k.imul(head, hdc);
    let tqc = k.u(tq);
    let t0 = k.imul(tile, tqc);
    let zero_u = k.u(0);
    let one_u = k.u(1);
    let w1 = k.u(window - 1);
    let zero_f = k.f(0.0);
    // Queries: `q · q_scale · softplus`, zero past the tokens.
    let total = k.u(tq * hd);
    k.for_(lid, total, wgc, |k, e| {
        let i = k.udiv(e, hdc);
        let d = k.umod(e, hdc);
        let p = k.iadd(t0, i);
        let inside = k.ult(p, t);
        let p = k.select_u(inside, p, zero_u);
        let at = k.imul(p, width);
        let at = k.iadd(at, hoff);
        let at = k.iadd(at, d);
        let h = k.ld(q, at);
        let f = k.half_to_f(h);
        let s = k.f(q_scale);
        let f = k.fmul(f, s);
        let ph = k.ld(sp, d);
        let pf = k.half_to_f(ph);
        let f = k.fmul(f, pf);
        let f = k.select_f(inside, f, zero_f);
        k.sst(qs, e, f);
    });
    // Keys and values: entry `j` is position `t0 + j − (window − 1)`, zero before 0 and past the tokens.
    let total = k.u(nk * hd);
    k.for_(lid, total, wgc, |k, e| {
        let j = k.udiv(e, hdc);
        let d = k.umod(e, hdc);
        let pj = k.iadd(t0, j);
        let under = k.ult(pj, w1);
        let p = k.isub(pj, w1);
        let before = k.ult(p, t);
        let inside = k.b_not(under);
        let inside = k.land(inside, before);
        let p = k.select_u(inside, p, zero_u);
        let at = k.imul(p, width);
        let at = k.iadd(at, hoff);
        let at = k.iadd(at, d);
        let kh = k.ld(kk, at);
        let kf = k.half_to_f(kh);
        let kf = k.select_f(inside, kf, zero_f);
        k.sst(ks, e, kf);
        let vh = k.ld(v, at);
        let vf = k.half_to_f(vh);
        let vf = k.select_f(inside, vf, zero_f);
        k.sst(vs, e, vf);
    });
    let total = k.u((window + 1) * hd);
    k.for_(lid, total, wgc, |k, e| {
        let r = k.udiv(e, hdc);
        let d = k.umod(e, hdc);
        let at = k.imul(r, width);
        let at = k.iadd(at, hoff);
        let at = k.iadd(at, d);
        let h = k.ld(relk, at);
        let f = k.half_to_f(h);
        k.sst(rs, e, f);
    });
    k.barrier();
    // Scores, one (query, key) a thread: query `i` and key `t0 + i − a`, entry `i + window − 1 − a`.
    let total = k.u(tq * window);
    k.for_(lid, total, wgc, |k, e| {
        let i = k.udiv(e, wn);
        let a = k.umod(e, wn);
        let tqp = k.iadd(t0, i);
        let behind = k.ult(tqp, a);
        let valid = k.b_not(behind);
        k.if_else(
            valid,
            |k| {
                let j = k.iadd(i, w1);
                let j = k.isub(j, a);
                let kb = k.imul(j, hdc);
                let rp = k.isub(wn, a);
                let rb = k.imul(rp, hdc);
                let qb = k.imul(i, hdc);
                let ac = k.var_f32(zero_f);
                let bd = k.var_f32(zero_f);
                k.for_(zero_u, hdc, one_u, |k, d| {
                    let qa = k.iadd(qb, d);
                    let qv = k.sld(qs, qa);
                    let ka = k.iadd(kb, d);
                    let kf = k.sld(ks, ka);
                    let ra = k.iadd(rb, d);
                    let rf = k.sld(rs, ra);
                    let c = k.get(ac);
                    let c = k.fma(qv, kf, c);
                    k.set(ac, c);
                    let b = k.get(bd);
                    let b = k.fma(qv, rf, b);
                    k.set(bd, b);
                });
                let c = k.get(ac);
                let ksc = k.f(k_scale);
                let c = k.fmul(c, ksc);
                let b = k.get(bd);
                let l = k.fadd(c, b);
                let l = soft_cap(k, l, cap);
                k.sst(sc, e, l);
            },
            |k| {
                let neg = k.f(-1e30);
                k.sst(sc, e, neg);
            },
        );
    });
    k.barrier();
    // The softmax of each query, in the order of [`attention`].
    let in_tq = k.ult(lid, tqc);
    k.if_(in_tq, |k| {
        let row = k.imul(lid, wn);
        let neg = k.f(-1e30);
        let mx = k.var_f32(neg);
        for a in 0..window {
            let ac = k.u(a);
            let at = k.iadd(row, ac);
            let s = k.sld(sc, at);
            let m = k.get(mx);
            let m = k.fmax(m, s);
            k.set(mx, m);
        }
        let m = k.get(mx);
        let sum = k.var_f32(zero_f);
        for a in 0..window {
            let ac = k.u(a);
            let at = k.iadd(row, ac);
            let s = k.sld(sc, at);
            let d = k.fsub(s, m);
            let e = k.exp(d);
            let c = k.get(sum);
            let c = k.fadd(c, e);
            k.set(sum, c);
        }
        let total = k.get(sum);
        let onef = k.f(1.0);
        let inv = k.fdiv(onef, total);
        k.sst(mxs, lid, m);
        k.sst(invs, lid, inv);
    });
    k.barrier();
    // Outputs, one (query, dimension) a thread.
    let total = k.u(tq * hd);
    k.for_(lid, total, wgc, |k, e| {
        let i = k.udiv(e, hdc);
        let d = k.umod(e, hdc);
        let tqp = k.iadd(t0, i);
        let inside = k.ult(tqp, t);
        k.if_(inside, |k| {
            let m = k.sld(mxs, i);
            let inv = k.sld(invs, i);
            let row = k.imul(i, wn);
            let acc = k.var_f32(zero_f);
            for a in 0..window {
                let ac = k.u(a);
                let behind = k.ult(tqp, ac);
                let valid = k.b_not(behind);
                k.if_(valid, |k| {
                    let at = k.iadd(row, ac);
                    let s = k.sld(sc, at);
                    let dd = k.fsub(s, m);
                    let ex = k.exp(dd);
                    let wgt = k.fmul(ex, inv);
                    let j = k.iadd(i, w1);
                    let j = k.isub(j, ac);
                    let va = k.imul(j, hdc);
                    let va = k.iadd(va, d);
                    let vf = k.sld(vs, va);
                    let c = k.get(acc);
                    let c = k.fma(wgt, vf, c);
                    k.set(acc, c);
                });
            }
            let o = k.get(acc);
            let b = k.f_to_half(o);
            let at = k.imul(tqp, width);
            let at = k.iadd(at, hoff);
            let at = k.iadd(at, d);
            k.st(out, at, b);
        });
    });
    done(format!("a_attn_tiles_h{heads}d{hd}w{window}q{tq}"), k, 7)
}

/// Eight f32 as two `uvec4` of 16-bit values, `hi = half(x)` and `lo = half(x − hi)`: `hi + lo` keeps about twice the bits of
/// one, so that a product on the tensor cores taken as `hi·b + lo·b` loses next to nothing to the rounding of `x`.
fn split_pack(k: &mut Kernel, x: &[rspirv::spirv::Word]) -> (rspirv::spirv::Word, rspirv::spirv::Word) {
    assert_eq!(x.len(), 8);
    let s16 = k.u(16);
    let (mut hi, mut lo) = (Vec::with_capacity(8), Vec::with_capacity(8));
    for &v in x {
        let h = k.f_to_half(v);
        let back = k.half_to_f(h);
        let r = k.fsub(v, back);
        hi.push(h);
        lo.push(k.f_to_half(r));
    }
    let mut pack = |b: &[rspirv::spirv::Word]| {
        let w: Vec<_> = (0..4)
            .map(|i| {
                let up = k.shl(b[2 * i + 1], s16);
                k.or(b[2 * i], up)
            })
            .collect();
        k.uvec4([w[0], w[1], w[2], w[3]])
    };
    (pack(&hi), pack(&lo))
}

/// Whether [`attention_tc`] serves the shape: tiles of 16 queries on 16 × 16 × 16 matrices at 32 lanes, a window within 16.
pub fn attention_tc_fits(hd: u32, window: u32, sg: u32) -> bool {
    sg == 32 && (1..=16).contains(&window) && hd.is_multiple_of(32)
}

/// Workgroup memory of [`attention_tc`], bytes.
pub fn attention_tc_bytes(hd: u32) -> u32 {
    let rs = hd / 8 + 1;
    16 * (2 * 16 * rs + 2 * 32 * rs + 16 * rs + 2 * 16 * 5) + 4 * (16 * 32 + 16 * 16)
}

/// [`attention`] on the tensor cores: one subgroup of 32 lanes per (tile of 16 queries, head). The tile's queries (scaled in
/// f32, kept as two 16-bit halves, [`split_pack`]), its 32 keys and values (positions `t0 − 16 … t0 + 15`, zero outside the
/// tokens) and the `window + 1` relative keys (padded to 16) are staged in workgroup memory; `S = Q·Kᵀ` (16 × 32) and `B = Q·Rᵀ`
/// (16 × 16) as cooperative matrices with f32 accumulators, each the sum of the two halves' products; each row's band of
/// `window` keys is taken from them by its two lanes (logit `k_scale·S + B[window − a]`, soft cap, softmax in f32), `P = e / Σe`
/// written back as a 16 × 32 matrix (zero off the band), again as two halves, and `O = P·V` (16 × hd), rounded to 16 bits at
/// the output. With one 16-bit Q and P instead of two, the tower's soft tokens moved by up to 4e-3 in cosine on a 10 s
/// recording; with the halves (`halves`) the attention is within an output rounding of the row kernel. Bindings those of [`attention_tiles`]
/// (`k`, `v` and `relk` read as `uvec4`); groups `⌈t / 16⌉ · heads`.
#[allow(clippy::too_many_arguments)]
pub fn attention_tc(heads: u32, hd: u32, window: u32, q_scale: f32, k_scale: f32, cap: f32, elem: CoopElem, halves: bool) -> Emitted {
    let sg = 32;
    assert!(attention_tc_fits(hd, window, sg), "hd {hd}, window {window}");
    const TM: u32 = 16;
    const NK: u32 = 32;
    let cells = hd / 8;
    let rs = cells + 1;
    let pr = NK / 8 + 1;
    let mut k = Kernel::new(sg, sg);
    let q = k.buffer(0, Elem::U16);
    let k4 = k.buffer(1, Elem::UVec4);
    let v4 = k.buffer(2, Elem::UVec4);
    let r4 = k.buffer(3, Elem::UVec4);
    let sp = k.buffer(4, Elem::U16);
    let out = k.buffer(5, Elem::U16);
    let st = k.buffer(6, Elem::U32);
    let qsh = k.shared_vec4(TM * rs);
    let qlo = k.shared_vec4(TM * rs);
    let plo = k.shared_vec4(TM * pr);
    let ksh = k.shared_vec4(NK * rs);
    let vsh = k.shared_vec4(NK * rs);
    let rsh = k.shared_vec4(TM * rs);
    let psh = k.shared_vec4(TM * pr);
    let ssc = k.shared(TM * NK, true);
    let bsc = k.shared(TM * 16, true);
    let t = {
        let i = k.u(3);
        k.ld(st, i)
    };
    let g = k.flat_group();
    let lane = k.lane();
    let hc = k.u(heads);
    let tile = k.udiv(g, hc);
    let head = k.umod(g, hc);
    let width = k.u(heads * hd);
    let hdc = k.u(hd);
    let hoff = k.imul(head, hdc);
    let width4 = k.u(heads * cells);
    let cellsc = k.u(cells);
    let hoff4 = k.imul(head, cellsc);
    let tmc = k.u(TM);
    let t0 = k.imul(tile, tmc);
    let zero_u = k.u(0);
    let one_u = k.u(1);
    let s16 = k.u(16);
    let rsc = k.u(rs);
    let lanes = k.u(sg);
    let zero_f = k.f(0.0);
    // a. Q, 8 dimensions a cell: `q · q_scale · softplus` rounded to 16 bits, zero past the tokens.
    let total = k.u(TM * cells);
    k.for_(lane, total, lanes, |k, e| {
        let r = k.udiv(e, cellsc);
        let c = k.umod(e, cellsc);
        let p = k.iadd(t0, r);
        let inside = k.ult(p, t);
        let p = k.select_u(inside, p, zero_u);
        let at = k.imul(p, width);
        let at = k.iadd(at, hoff);
        let eight = k.u(8);
        let d0 = k.imul(c, eight);
        let at = k.iadd(at, d0);
        let vals: Vec<_> = (0..8)
            .map(|x| {
                let xc = k.u(x);
                let a = k.iadd(at, xc);
                let h = k.ld(q, a);
                let f = k.half_to_f(h);
                let s = k.f(q_scale);
                let f = k.fmul(f, s);
                let d = k.iadd(d0, xc);
                let ph = k.ld(sp, d);
                let pf = k.half_to_f(ph);
                let f = k.fmul(f, pf);
                k.select_f(inside, f, zero_f)
            })
            .collect();
        let (hi, lo) = split_pack(k, &vals);
        let sa = k.imul(r, rsc);
        let sa = k.iadd(sa, c);
        k.sst(qsh, sa, hi);
        k.sst(qlo, sa, lo);
    });
    // K and V: entry `j` is position `t0 + j − 16`.
    let total = k.u(NK * cells);
    k.for_(lane, total, lanes, |k, e| {
        let j = k.udiv(e, cellsc);
        let c = k.umod(e, cellsc);
        let pj = k.iadd(t0, j);
        let under = k.ult(pj, s16);
        let p = k.isub(pj, s16);
        let before = k.ult(p, t);
        let inside = k.b_not(under);
        let inside = k.land(inside, before);
        let p = k.select_u(inside, p, zero_u);
        let at = k.imul(p, width4);
        let at = k.iadd(at, hoff4);
        let at = k.iadd(at, c);
        let kv = k.ld(k4, at);
        let kv = zero_unless(k, inside, kv);
        let vv = k.ld(v4, at);
        let vv = zero_unless(k, inside, vv);
        let sa = k.imul(j, rsc);
        let sa = k.iadd(sa, c);
        k.sst(ksh, sa, kv);
        k.sst(vsh, sa, vv);
    });
    // The relative keys, rows `0 ..= window`, zero after.
    let total = k.u(16 * cells);
    k.for_(lane, total, lanes, |k, e| {
        let r = k.udiv(e, cellsc);
        let c = k.umod(e, cellsc);
        let lim = k.u(window + 1);
        let inside = k.ult(r, lim);
        let rr = k.select_u(inside, r, zero_u);
        let at = k.imul(rr, width4);
        let at = k.iadd(at, hoff4);
        let at = k.iadd(at, c);
        let rv = k.ld(r4, at);
        let rv = zero_unless(k, inside, rv);
        let sa = k.imul(r, rsc);
        let sa = k.iadd(sa, c);
        k.sst(rsh, sa, rv);
    });
    k.barrier();
    // b. S = Q·Kᵀ (16 × 32) and B = Q·Rᵀ (16 × 16), f32.
    let ta = k.coopmat_type(elem, TM, 16, 0);
    let tb = k.coopmat_type(elem, 16, 16, 1);
    let tc = k.coopmat_type(CoopElem::F32, TM, 16, 2);
    let zero_acc = k.coopmat_zero(tc);
    let mut sacc = [zero_acc; 2];
    let mut bacc = zero_acc;
    for d in 0..hd / 16 {
        let qa = k.u(d * 2);
        let ah = k.coop_load_shared(ta, qsh, qa, false, rs);
        let al = halves.then(|| k.coop_load_shared(ta, qlo, qa, false, rs));
        for (j, acc) in sacc.iter_mut().enumerate() {
            let bi = k.u(j as u32 * 16 * rs + d * 2);
            let b = k.coop_load_shared(tb, ksh, bi, true, rs);
            if let Some(al) = al {
                *acc = k.coop_muladd(tc, al, b, *acc);
            }
            *acc = k.coop_muladd(tc, ah, b, *acc);
        }
        let bi = k.u(d * 2);
        let b = k.coop_load_shared(tb, rsh, bi, true, rs);
        if let Some(al) = al {
            bacc = k.coop_muladd(tc, al, b, bacc);
        }
        bacc = k.coop_muladd(tc, ah, b, bacc);
    }
    for (j, acc) in sacc.iter().enumerate() {
        let at = k.u(j as u32 * 16);
        k.coop_store_shared(ssc, at, *acc, NK);
    }
    k.coop_store_shared(bsc, zero_u, bacc, 16);
    k.barrier();
    // c. The band of the lane's row (two lanes a row): its half of the `window` keys `t0 + lr − a`, entry `16 + lr − a`.
    let lr = k.shr(lane, one_u);
    let half = k.and(lane, one_u);
    let tqp = k.iadd(t0, lr);
    let per = window.div_ceil(2);
    let perc = k.u(per);
    let a0 = k.imul(half, perc);
    let nkc = k.u(NK);
    let srow = k.imul(lr, nkc);
    let brow = k.imul(lr, s16);
    let wn = k.u(window);
    let neg = k.f(-1e30);
    let mut ls = Vec::with_capacity(per as usize);
    let mut mx = neg;
    for x in 0..per {
        let xc = k.u(x);
        let a = k.iadd(a0, xc);
        let in_w = k.ult(a, wn);
        let a = k.select_u(in_w, a, zero_u);
        let j = k.iadd(s16, lr);
        let j = k.isub(j, a);
        let at = k.iadd(srow, j);
        let s = k.sld(ssc, at);
        let ksc = k.f(k_scale);
        let c = k.fmul(s, ksc);
        let ri = k.isub(wn, a);
        let at = k.iadd(brow, ri);
        let b = k.sld(bsc, at);
        let l = k.fadd(c, b);
        let l = soft_cap(&mut k, l, cap);
        let behind = k.ult(tqp, a);
        let valid = k.b_not(behind);
        let l = k.select_f(valid, l, neg);
        let l = k.select_f(in_w, l, neg);
        mx = k.fmax(mx, l);
        ls.push((l, in_w, j));
    }
    let m = k.sg_fmax_clustered(mx, 2);
    let mut sum = zero_f;
    let mut es = Vec::with_capacity(per as usize);
    for &(l, in_w, _) in &ls {
        let d = k.fsub(l, m);
        let e = k.exp(d);
        let e = k.select_f(in_w, e, zero_f);
        sum = k.fadd(sum, e);
        es.push(e);
    }
    let sum = k.sg_fadd_clustered(sum, 2);
    let onef = k.f(1.0);
    let inv = k.fdiv(onef, sum);
    // Every lane has read its S before its half row is zeroed, and zeroed before the band is written.
    k.barrier();
    let hoffs = k.imul(half, s16);
    let hrow = k.iadd(srow, hoffs);
    for x in 0..16 {
        let xc = k.u(x);
        let at = k.iadd(hrow, xc);
        k.sst(ssc, at, zero_f);
    }
    k.barrier();
    for (x, &(_, in_w, j)) in ls.iter().enumerate() {
        let p = k.fmul(es[x], inv);
        k.if_(in_w, |k| {
            let at = k.iadd(srow, j);
            k.sst(ssc, at, p);
        });
    }
    k.barrier();
    let ps: Vec<_> = (0..16)
        .map(|x| {
            let xc = k.u(x);
            let at = k.iadd(hrow, xc);
            k.sld(ssc, at)
        })
        .collect();
    let prc = k.u(pr);
    let pa = k.imul(lr, prc);
    let two = k.u(2);
    let ho = k.imul(half, two);
    let pa = k.iadd(pa, ho);
    for u in 0..2 {
        let (hi, lo) = split_pack(&mut k, &ps[u * 8..u * 8 + 8]);
        let uc = k.u(u as u32);
        let at = k.iadd(pa, uc);
        k.sst(psh, at, hi);
        k.sst(plo, at, lo);
    }
    k.barrier();
    // d. O = P·V (P as its two halves), two 16-column tiles at a time through the scratch, then out.
    let mut pm = Vec::new();
    for j in 0..NK / 16 {
        let at = k.u(j * 2);
        if halves {
            pm.push((j, k.coop_load_shared(ta, plo, at, false, pr)));
        }
        pm.push((j, k.coop_load_shared(ta, psh, at, false, pr)));
    }
    let row_in = k.ult(tqp, t);
    let ob = k.imul(tqp, width);
    let ob = k.iadd(ob, hoff);
    for n0 in (0..hd / 16).step_by(2) {
        for n in n0..n0 + 2 {
            let mut o = zero_acc;
            for &(j, p) in &pm {
                let bi = k.u(j * 16 * rs + n * 2);
                let b = k.coop_load_shared(tb, vsh, bi, false, rs);
                o = k.coop_muladd(tc, p, b, o);
            }
            let at = k.u((n - n0) * 16);
            k.coop_store_shared(ssc, at, o, NK);
        }
        k.barrier();
        k.if_(row_in, |k| {
            let dn = k.u(n0 * 16);
            let d0 = k.iadd(dn, hoffs);
            for x in 0..16 {
                let xc = k.u(x);
                let at = k.iadd(hrow, xc);
                let o = k.sld(ssc, at);
                let b = k.f_to_half(o);
                let d = k.iadd(d0, xc);
                let oa = k.iadd(ob, d);
                k.st(out, oa, b);
            }
        });
        k.barrier();
    }
    done(format!("a_attn_tc_h{heads}d{hd}w{window}{}{}", if elem == CoopElem::F16 { "_f16" } else { "" }, if halves { "" } else { "_one" }), k, 7)
}

/// The log-mel features of a 16 kHz waveform: group `t` is frame `t` (a 320-sample window every 160 samples, the first half-frame zeros
/// before the recording, the window and the 512-point DFT folded into `tab_c`/`tab_s` `[257][320]`, the HTK mel filters `[257][128]`):
/// `out[t][m] = bf16(ln(Σ_b |X_t[b]| · fb[b][m] + 0.001))`. What `chat::audio::log_mel` does on the host (f64 FFT), in f32 and one
/// kernel. Bindings `wave (f32), meta (u32: [samples]), tab_c, tab_s, fb (f32), out (bf16 [frames][128])`; groups = frames.
pub fn log_mel(sg: u32) -> Emitted {
    const FRAME: u32 = 320;
    const HOP: u32 = 160;
    const PAD: u32 = 160;
    const BINS: u32 = 257;
    const MELS: u32 = 128;
    let mut k = Kernel::new(WG, sg);
    let wave = k.buffer(0, Elem::F32);
    let meta = k.buffer(1, Elem::U32);
    let tab_c = k.buffer(2, Elem::F32);
    let tab_s = k.buffer(3, Elem::F32);
    let fb = k.buffer(4, Elem::F32);
    let out = k.buffer(5, Elem::U16);
    let xs = k.shared(FRAME, true);
    let mag = k.shared(BINS, true);
    let t = k.flat_group();
    let lid = k.local_id();
    let zero_u = k.u(0);
    let one_u = k.u(1);
    let step = k.u(WG);
    let samples = k.ld(meta, zero_u);
    let hop = k.u(HOP);
    let pad = k.u(PAD);
    let frame_c = k.u(FRAME);
    let base = k.imul(t, hop);
    let zero = k.f(0.0);
    // The frame's samples into workgroup memory (zeros before the recording and past its end).
    k.for_(lid, frame_c, step, |k, n| {
        let i = k.iadd(base, n);
        let after_pad = k.ult(i, pad);
        let idx = k.isub(i, pad);
        let before_end = k.ult(idx, samples);
        let not_pad = k.b_not(after_pad);
        let valid = k.land(not_pad, before_end);
        let safe = k.select_u(valid, idx, zero_u);
        let v = k.ld(wave, safe);
        let v = k.select_f(valid, v, zero);
        k.sst(xs, n, v);
    });
    k.barrier();
    // The magnitude of every bin: a direct DFT of the windowed frame.
    let bins_c = k.u(BINS);
    k.for_(lid, bins_c, step, |k, b| {
        let row = k.imul(b, frame_c);
        let re = k.var_f32(zero);
        let im = k.var_f32(zero);
        k.for_(zero_u, frame_c, one_u, |k, n| {
            let x = k.sld(xs, n);
            let at = k.iadd(row, n);
            let c = k.ld(tab_c, at);
            let s = k.ld(tab_s, at);
            let r = k.get(re);
            let r = k.fma(x, c, r);
            k.set(re, r);
            let i = k.get(im);
            let i = k.fma(x, s, i);
            k.set(im, i);
        });
        let r = k.get(re);
        let i = k.get(im);
        let rr = k.fmul(r, r);
        let m2 = k.fma(i, i, rr);
        let m = k.sqrt(m2);
        k.sst(mag, b, m);
    });
    k.barrier();
    // The mel filters, then ln(. + 0.001) rounded to bf16.
    let mels_c = k.u(MELS);
    let eps = k.f(0.001);
    k.for_(lid, mels_c, step, |k, m| {
        let acc = k.var_f32(zero);
        k.for_(zero_u, bins_c, one_u, |k, b| {
            let v = k.sld(mag, b);
            let row = k.imul(b, mels_c);
            let at = k.iadd(row, m);
            let w = k.ld(fb, at);
            let a = k.get(acc);
            let a = k.fma(v, w, a);
            k.set(acc, a);
        });
        let s = k.get(acc);
        let s = k.fadd(s, eps);
        let l = k.log(s);
        let b = k.f_to_half(l);
        let orow = k.imul(t, mels_c);
        let at = k.iadd(orow, m);
        k.st(out, at, b);
    });
    done("a_log_mel".to_string(), k, 6)
}

/// The windowed-sinc resampling of `chat::audio::resample` on the device, one thread per output sample: `out[n] = Σ_i x[i] · sinc(π·d·c)
/// · c · hann(d / half)` over the `2 · half` taps around `t = n · from / to`, with `d = i − t`. The position is kept as an integer part and
/// a remainder of the reduced ratio `from / to`, so the f32 arithmetic stays on small numbers. Bindings `src (f32), meta (u32: [n_src, n_out]),
/// out (f32)`; groups = `⌈n_out / 256⌉`; `from`, `to` are coprime and `n_out · from` fits in u32 (the host checks).
pub fn resample(from: u32, to: u32, sg: u32) -> Emitted {
    let cutoff = (to as f64 / from as f64).min(1.0);
    let half = (16.0 / cutoff).ceil() as u32;
    let mut k = Kernel::new(WG, sg);
    let src = k.buffer(0, Elem::F32);
    let meta = k.buffer(1, Elem::U32);
    let out = k.buffer(2, Elem::F32);
    let g = k.flat_group();
    let lid = k.local_id();
    let wg = k.u(WG);
    let base = k.imul(g, wg);
    let n = k.iadd(base, lid);
    let zero_u = k.u(0);
    let one_u = k.u(1);
    let n_src = k.ld(meta, zero_u);
    let n_out = k.ld(meta, one_u);
    let live = k.ult(n, n_out);
    k.if_(live, |k| {
        let fromc = k.u(from);
        let toc = k.u(to);
        let pos = k.imul(n, fromc);
        let c = k.udiv(pos, toc);
        let r = k.umod(pos, toc);
        // frac = r / to, the distance of t above the sample c.
        let rf = k.u2f(r);
        let tof = k.f(to as f32);
        let frac = k.fdiv(rf, tof);
        let zero = k.f(0.0);
        let acc = k.var_f32(zero);
        let taps = k.u(2 * half);
        let first = k.f(1.0 - half as f32);
        let pi = k.f(std::f32::consts::PI);
        let cut = k.f(cutoff as f32);
        let inv_half = k.f(1.0 / half as f32);
        let hf = k.f(0.5);
        let one = k.f(1.0);
        let c1 = k.iadd(c, one_u);
        let hc = k.u(half);
        let c1h = k.isub(c1, hc);
        k.for_(zero_u, taps, one_u, |k, j| {
            // i = c + 1 − half + j; below 0 it wraps past n_src and is skipped.
            let i = k.iadd(c1h, j);
            let ok = k.ult(i, n_src);
            let jf = k.u2f(j);
            let d0 = k.fadd(jf, first);
            let d = k.fsub(d0, frac);
            let ang = k.fmul(pi, d);
            let w = k.fmul(ang, inv_half);
            let cw = k.cos(w);
            let win = k.fma(hf, cw, hf);
            let a = k.fmul(ang, cut);
            let sa = k.sin(a);
            // sinc(a) = sin(a) / a, 1 at 0.
            let tiny = k.f(1e-6);
            let na = k.fneg(a);
            let abs_a = k.fmax(a, na);
            let at_zero = k.fgt(tiny, abs_a);
            let q = k.fdiv(sa, a);
            let sinc = k.select_f(at_zero, one, q);
            let safe = k.select_u(ok, i, zero_u);
            let x = k.ld(src, safe);
            let x = k.select_f(ok, x, zero);
            let t1 = k.fmul(x, sinc);
            let t2 = k.fmul(t1, cut);
            let cur = k.get(acc);
            let nxt = k.fma(t2, win, cur);
            k.set(acc, nxt);
        });
        let v = k.get(acc);
        k.st(out, n, v);
    });
    done(format!("a_resample_{from}_{to}"), k, 3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::half16::{from_f32 as f32_to_half, to_f32 as half_to_f32};
    use crate::vk::context::Gpu;
    use crate::vk::memory::{Arena, Place};
    use crate::vk::pipeline::{Pipeline, Range};

    /// The tiled attentions against [`attention`] on the tower's shape (8 heads of 128, a window of 12, its scales and cap), over
    /// recordings shorter than the window, on a tile's edges and with a partial last tile: [`attention_tiles`] gives the same
    /// bits, [`attention_tc`] (where the device has the matrices) the same within the rounding of Q and P to 16 bits; none
    /// writes the rows past the tokens. Needs a Vulkan device (`HERBERT_VK_TEST_DEVICE=d` to pick one): `cargo test --release
    /// audio_attention -- --nocapture`. Without one it fails, unless `HERBERT_VK_TEST_NO_DEVICE=1` says to skip it.
    #[test]
    fn audio_attention_tiles_match_the_rows() {
        let gpu = match Gpu::open(std::env::var("HERBERT_VK_TEST_DEVICE").ok().as_deref(), None) {
            Ok(g) => g,
            Err(e) if std::env::var_os("HERBERT_VK_TEST_NO_DEVICE").is_some() => {
                eprintln!("SKIPPED audio_attention_tiles_match_the_rows: no Vulkan device ({e})");
                return;
            }
            Err(e) => panic!("no Vulkan device ({e}); HERBERT_VK_TEST_NO_DEVICE=1 skips this test"),
        };
        let mut arena = Arena::new(&gpu).expect("arena");
        let (heads, hd, window) = (8u32, 128u32, 12u32);
        let q_scale = ((hd as f64).powf(-0.5) / std::f64::consts::LN_2) as f32;
        let k_scale = ((1.0 + std::f64::consts::E).ln() / std::f64::consts::LN_2) as f32;
        let cap = 50.0f32;
        let width = (heads * hd) as usize;
        let max_t = 450usize;
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = |s: f32| -> u16 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            // Roughly normal: the sum of four uniforms, centred.
            let u: f32 = (0..4).map(|i| ((seed >> (16 * i)) & 0xffff) as f32 / 65535.0).sum::<f32>() - 2.0;
            f32_to_half(u * s)
        };
        // Queries and keys large enough that some logits reach the cap, and a heavy row (the tower's activations reach hundreds).
        let mut qv: Vec<u16> = (0..max_t * width).map(|_| rnd(3.0)).collect();
        let kv: Vec<u16> = (0..max_t * width).map(|_| rnd(3.0)).collect();
        let vv: Vec<u16> = (0..max_t * width).map(|_| rnd(1.0)).collect();
        let rv: Vec<u16> = (0..(window as usize + 1) * width).map(|_| rnd(1.0)).collect();
        let spv: Vec<u16> = (0..hd).map(|i| f32_to_half(0.5 + (i % 7) as f32 * 0.15)).collect();
        for x in &mut qv[141 * width..142 * width] {
            *x = f32_to_half(half_to_f32(*x) * 40.0);
        }
        let bytes = |v: &[u16]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let mk = |arena: &mut Arena, v: &[u16]| arena.alloc_with(&gpu, &bytes(v), Place::Device).expect("buffer");
        let (qb, kb, vb, rb, sb) = (mk(&mut arena, &qv), mk(&mut arena, &kv), mk(&mut arena, &vv), mk(&mut arena, &rv), mk(&mut arena, &spv));
        let ob = arena.alloc(&gpu, (max_t * width * 2) as u64, Place::Device).expect("out");
        let st = arena.alloc(&gpu, 16, Place::Device).expect("st");
        let sentinel = vec![0x7fc1u16; max_t * width];
        let sg = gpu.subgroup;
        let limit = gpu.props.limits.max_compute_shared_memory_size;
        // Every tile of queries the device's workgroup memory holds (the engine takes the largest), down to 4.
        let tqs: Vec<u32> = [32u32, 16, 8, 4].into_iter().filter(|&tq| attention_tiles_bytes(hd, window, tq) <= limit).collect();
        assert!(!tqs.is_empty(), "no tile fits {limit} bytes");
        let tc = attention_tc_fits(hd, window, 32) && gpu.coopmat_half_tiles.contains(&(16, 16, 16)) && attention_tc_bytes(hd) <= limit;
        let row = Pipeline::new(&gpu, &attention(heads, hd, window, q_scale, k_scale, cap, sg)).expect("rows");
        let tiles: Vec<_> = tqs.iter().map(|&tq| (tq, Pipeline::new(&gpu, &attention_tiles(heads, hd, window, tq, q_scale, k_scale, cap, sg)).expect("tiles"))).collect();
        // The tensor cores with Q and P as two halves (within two output roundings), and in one 16-bit value (reported, and
        // within eight: Q's and P's own rounding).
        let tcs: Vec<_> = if tc {
            [(true, 2.0f32), (false, 8.0)]
                .into_iter()
                .map(|(halves, bound)| (halves, bound, Pipeline::new(&gpu, &attention_tc(heads, hd, window, q_scale, k_scale, cap, crate::spv::COOP_HALF, halves)).expect("tc")))
                .collect()
        } else {
            Vec::new()
        };
        // One rounding of the output: the tensor cores sum in another order, so their result may land on the next 16-bit value.
        let ulp = if crate::core::half16::F16 { 2f32.powi(-10) } else { 2f32.powi(-7) };
        eprintln!("{} · tiles of {tqs:?} · tensor cores: {tc}", gpu.summary());
        let run = |arena: &mut Arena, p: &Pipeline, t: usize, groups: u32, with_st: bool| -> Vec<u16> {
            arena.upload(&gpu, ob, 0, &bytes(&sentinel)).expect("upload");
            arena.upload(&gpu, st, 0, &[0u32, 0, 0, t as u32].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()).expect("upload");
            let all = [Range::whole(qb), Range::whole(kb), Range::whole(vb), Range::whole(rb), Range::whole(sb), Range::whole(ob), Range::whole(st)];
            let ranges = if with_st { &all[..] } else { &all[..6] };
            gpu.run_once(|cb| p.dispatch(&gpu, cb, ranges, groups)).expect("run");
            let b = arena.download(&gpu, ob, 0, max_t * width * 2).expect("download");
            b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
        };
        for t in [1usize, 2, 5, 11, 12, 13, 15, 16, 17, 31, 32, 33, 100, 255, 425, 449] {
            let r = run(&mut arena, &row, t, (t * heads as usize) as u32, false);
            assert!(r[t * width..].iter().all(|&x| x == 0x7fc1), "rows wrote past {t}");
            let diff = |a: &[u16]| -> (f32, f32, usize) {
                let (mut worst, mut big, mut at) = (0f32, 0f32, 0);
                for (i, (&x, &y)) in r[..t * width].iter().zip(&a[..t * width]).enumerate() {
                    let (x, y) = (half_to_f32(x), half_to_f32(y));
                    assert!(y.is_finite(), "{t} tokens: element {i} is {y}");
                    big = big.max(x.abs());
                    if (x - y).abs() > worst {
                        (worst, at) = ((x - y).abs(), i);
                    }
                }
                (worst, big, at)
            };
            let mut line = format!("t {t:3}:");
            let mut big = 0f32;
            for (tq, p) in &tiles {
                let a = run(&mut arena, p, t, (t.div_ceil(*tq as usize) * heads as usize) as u32, true);
                assert!(a[t * width..].iter().all(|&x| x == 0x7fc1), "tiles of {tq} wrote past {t}");
                let (dt, b, _) = diff(&a);
                big = b;
                line += &format!(" tiles of {tq} max |Δ| {dt:.1e},");
                assert_eq!(dt, 0.0, "{t} tokens: the tiles of {tq} differ from the rows by {dt}");
            }
            for (halves, bound, p) in &tcs {
                let c = run(&mut arena, p, t, (t.div_ceil(16) * heads as usize) as u32, true);
                assert!(c[t * width..].iter().all(|&x| x == 0x7fc1), "tensor cores wrote past {t}");
                let (dc, _, at) = diff(&c);
                line += &format!(" tensor cores ({}) max |Δ| {dc:.3e} (row {}),", if *halves { "halves" } else { "one" }, at / width);
                assert!(dc <= bound * ulp * big.max(1.0), "{t} tokens: the tensor cores (halves {halves}) differ from the rows by {dc} (max |o| {big})");
            }
            eprintln!("{line} max |o| {big:.3}");
        }
        row.destroy(&gpu);
        for (_, p) in &tiles {
            p.destroy(&gpu);
        }
        for (_, _, p) in &tcs {
            p.destroy(&gpu);
        }
        arena.destroy(&gpu);
    }
}
