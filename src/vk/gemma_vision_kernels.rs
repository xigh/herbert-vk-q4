//! The kernels of the Gemma-4 vision tower: a batch of rows (the patches of
//! one image) goes through every operation at once. Same rounding rules as
//! the text kernels: f32 inside an operation, bf16 at its output.

use super::kernels::done;
use super::types::Emitted;
use crate::spv::{Buf, Elem, Kernel, Shared};
use rspirv::spirv::Word;

const WG: u32 = 256;

fn clamp(k: &mut Kernel, v: Word, lo: Word, hi: Word) -> Word {
    let a = k.fmin(v, hi);
    k.fmax(a, lo)
}

/// `Y[r][o] = clamp(bf16(Σ_k W[o][k]·clamp(X[r][k])))` for `R` rows: each
/// subgroup computes `OUTS` consecutive outputs of one row, consecutive
/// subgroups taking consecutive rows (so concurrent subgroups share the
/// weights). `clip` binds four bf16, `[in_min, in_max, out_min, out_max]`.
/// Bindings `W (uvec4), X (uvec4), Y, [clip]`.
pub fn rows_matmul(kdim: u32, n: u32, rows: u32, clip: bool, sg: u32) -> Emitted {
    rows_matmul_bias(kdim, n, rows, clip, false, sg)
}

/// [`rows_matmul`] with, when `bias`, a bf16 `[n]` bias added to the f32 sum
/// before the one rounding: binding `W, X, Y, [clip], [bias]`.
pub fn rows_matmul_bias(kdim: u32, n: u32, rows: u32, clip: bool, bias: bool, sg: u32) -> Emitted {
    rows_matmul_out(kdim, n, rows, clip, bias, false, sg)
}

/// [`rows_matmul_bias`], with `f32_out` the sum (and bias) stored in f32, not rounded.
pub fn rows_matmul_out(kdim: u32, n: u32, rows: u32, clip: bool, bias: bool, f32_out: bool, sg: u32) -> Emitted {
    const OUTS: u32 = 4;
    assert!(kdim.is_multiple_of(8));
    let g = (128 / sg).max(1);
    let mut k = Kernel::new(g * sg, sg);
    let w = k.buffer(0, Elem::UVec4);
    let x = k.buffer(1, Elem::UVec4);
    let y = k.buffer(2, if f32_out { Elem::F32 } else { Elem::U16 });
    let cl = if clip { Some(k.buffer(3, Elem::U16)) } else { None };
    let bs = if bias { Some(k.buffer(if clip { 4 } else { 3 }, Elem::U16)) } else { None };
    let group = k.flat_group();
    let sgid = k.subgroup_id();
    let gc = k.u(g);
    let base = k.imul(group, gc);
    let slot = k.iadd(base, sgid);
    let rowsc = k.u(rows);
    let blocks = n.div_ceil(OUTS);
    let total = k.u(blocks * rows);
    let inside = k.ult(slot, total);
    k.if_(inside, |k| {
        let ob = k.udiv(slot, rowsc);
        let r = k.umod(slot, rowsc);
        let outs = k.u(OUTS);
        let o0 = k.imul(ob, outs);
        let nn = k.u(n);
        let chunks = k.u(kdim / 8);
        let last = k.u(n - 1);
        let (mut lo, mut hi) = (None, None);
        if let Some(cl) = cl {
            let z = k.u(0);
            let one = k.u(1);
            let imin = k.ld(cl, z);
            let imax = k.ld(cl, one);
            lo = Some(k.half_to_f(imin));
            hi = Some(k.half_to_f(imax));
        }
        let bases: Vec<_> = (0..OUTS)
            .map(|j| {
                let jj = k.u(j);
                let o = k.iadd(o0, jj);
                let lt = k.ult(o, nn);
                let o = k.select_u(lt, o, last);
                k.imul(o, chunks)
            })
            .collect();
        let xbase = k.imul(r, chunks);
        let lane = k.lane();
        let step = k.u(sg);
        let zero = k.f(0.0);
        let accs: Vec<_> = (0..OUTS).map(|_| k.var_f32(zero)).collect();
        k.for_(lane, chunks, step, |k, c| {
            let at = k.iadd(xbase, c);
            let xv = k.ld(x, at);
            let xs: Vec<_> = (0..4)
                .map(|i| {
                    let xx = k.comp(xv, i);
                    let (mut a, mut b) = (k.lo_f(xx), k.hi_f(xx));
                    if let (Some(lo), Some(hi)) = (lo, hi) {
                        a = clamp(k, a, lo, hi);
                        b = clamp(k, b, lo, hi);
                    }
                    (a, b)
                })
                .collect();
            for j in 0..OUTS as usize {
                let wat = k.iadd(bases[j], c);
                let wv = k.ld(w, wat);
                let mut a = k.get(accs[j]);
                for (i, &(xl, xh)) in xs.iter().enumerate() {
                    let ww = k.comp(wv, i as u32);
                    let wl = k.lo_f(ww);
                    a = k.fma(wl, xl, a);
                    let wh = k.hi_f(ww);
                    a = k.fma(wh, xh, a);
                }
                k.set(accs[j], a);
            }
        });
        let zero_u = k.u(0);
        let first = k.ieq(lane, zero_u);
        let (mut olo, mut ohi) = (None, None);
        if let Some(cl) = cl {
            let two = k.u(2);
            let three = k.u(3);
            let a = k.ld(cl, two);
            let b = k.ld(cl, three);
            olo = Some(k.half_to_f(a));
            ohi = Some(k.half_to_f(b));
        }
        let row_base = k.imul(r, nn);
        for j in 0..OUTS {
            let a = k.get(accs[j as usize]);
            let mut sum = k.sg_fadd(a);
            let jj = k.u(j);
            let o = k.iadd(o0, jj);
            let in_n = k.ult(o, nn);
            let write = k.land(first, in_n);
            k.if_(write, |k| {
                if let Some(bs) = bs {
                    let bh = k.ld(bs, o);
                    let bf = k.half_to_f(bh);
                    sum = k.fadd(sum, bf);
                }
                let at = k.iadd(row_base, o);
                if f32_out {
                    k.st(y, at, sum);
                } else {
                    let mut v = k.round_half(sum);
                    if let (Some(lo), Some(hi)) = (olo, ohi) {
                        v = clamp(k, v, lo, hi);
                    }
                    let b = k.f_to_half(v);
                    k.st(y, at, b);
                }
            });
        }
    });
    done(format!("v_matmul_{kdim}x{n}_r{rows}{}{}{}", if clip { "_clip" } else { "" }, if bias { "_bias" } else { "" }, if f32_out { "_f32" } else { "" }), k, 3 + clip as u32 + bias as u32)
}

/// RMSNorm of each row of `d`: `y = bf16(x̂·w)` (`with_w`) or `bf16(x̂)`, or,
/// with `add`, `x = bf16(x + bf16(x̂(a)·w))` in place. One group per row.
/// Bindings: `x, [w], y` or `a, w, x`.
pub fn rows_rmsnorm(d: u32, eps: f32, with_w: bool, add: bool, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let a = k.buffer(0, Elem::U16);
    let mut b = 1;
    let w = if with_w {
        b += 1;
        Some(k.buffer(1, Elem::U16))
    } else {
        None
    };
    let y = k.buffer(b, Elem::U16);
    b += 1;
    let scratch = k.shared(k.subgroups() + 1, true);
    let row = k.flat_group();
    let lid = k.local_id();
    let (dn, step) = (k.u(d), k.u(WG));
    let base = k.imul(row, dn);
    let zero = k.f(0.0);
    let acc = k.var_f32(zero);
    k.for_(lid, dn, step, |k, i| {
        let at = k.iadd(base, i);
        let h = k.ld(a, at);
        let v = k.half_to_f(h);
        let c = k.get(acc);
        let n = k.fma(v, v, c);
        k.set(acc, n);
    });
    let c = k.get(acc);
    let ss = k.wg_reduce(c, scratch, false);
    let inv_d = k.f(1.0 / d as f32);
    let e = k.f(eps);
    let m = k.fmul(ss, inv_d);
    let m = k.fadd(m, e);
    let r = k.sqrt(m);
    let one = k.f(1.0);
    let inv = k.fdiv(one, r);
    k.for_(lid, dn, step, |k, i| {
        let at = k.iadd(base, i);
        let h = k.ld(a, at);
        let v = k.half_to_f(h);
        let mut n = k.fmul(v, inv);
        if let Some(w) = w {
            let wh = k.ld(w, i);
            let wf = k.half_to_f(wh);
            n = k.fmul(n, wf);
        }
        let out = if add {
            let nb = k.round_half(n);
            let xh = k.ld(y, at);
            let xf = k.half_to_f(xh);
            k.fadd(xf, nb)
        } else {
            n
        };
        let bf = k.f_to_half(out);
        k.st(y, at, bf);
    });
    done(format!("v_rmsnorm_{d}{}{}", if with_w { "_w" } else { "" }, if add { "_add" } else { "" }), k, b)
}

/// Per-head RMSNorm (with the weight `[hd]`, or none) and, with `rope`, the
/// 2-D RoPE of the patches, in place on `t` `[rows][heads·hd]`: the head's
/// `hd` channels are two chunks (x, y) rotated as `rotate_half` each, with the
/// bf16 `cos`/`sin` `[rows][hd/2]` (`[x freqs | y freqs]`). One group per
/// (row, head). Bindings `t, [w], [cos, sin]`.
pub fn vision_head_norm(heads: u32, hd: u32, eps: f32, with_w: bool, rope: bool, sg: u32) -> Emitted {
    head_norm(heads, hd, eps, with_w, rope, false, sg)
}

/// LFM3-VL's head norm and axial RoPE: [`vision_head_norm`] with the weight, then `rotate_half` over the whole head (pairs
/// `(i, i + hd/2)`, the angle of pair `i` the `i`-th of the row's `[hd/2]` table: the patch row's frequencies, then its
/// column's), each output `x·cos ± y·sin` in f32 and rounded once (`apply_rotary_pos_emb_vision`). Bindings `t, w, cos, sin`.
pub fn vision_head_norm_axial(heads: u32, hd: u32, eps: f32, sg: u32) -> Emitted {
    head_norm(heads, hd, eps, true, true, true, sg)
}

fn head_norm(heads: u32, hd: u32, eps: f32, with_w: bool, rope: bool, whole: bool, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let t = k.buffer(0, Elem::U16);
    let mut b = 1;
    let w = if with_w {
        b += 1;
        Some(k.buffer(1, Elem::U16))
    } else {
        None
    };
    let tables = if rope {
        let c = k.buffer(b, Elem::U16);
        let s = k.buffer(b + 1, Elem::U16);
        b += 2;
        Some((c, s))
    } else {
        None
    };
    let scratch = k.shared(k.subgroups() + 1, true);
    let normed = k.shared(hd, true);
    let g = k.flat_group();
    let lid = k.local_id();
    let hc = k.u(heads);
    let row = k.udiv(g, hc);
    let (hdc, step) = (k.u(hd), k.u(WG));
    let base = k.imul(g, hdc);
    let zero = k.f(0.0);
    let acc = k.var_f32(zero);
    k.for_(lid, hdc, step, |k, d| {
        let at = k.iadd(base, d);
        let v = k.ld(t, at);
        let f = k.half_to_f(v);
        let c = k.get(acc);
        let n = k.fma(f, f, c);
        k.set(acc, n);
    });
    let c = k.get(acc);
    let ss = k.wg_reduce(c, scratch, false);
    let inv_d = k.f(1.0 / hd as f32);
    let e = k.f(eps);
    let m = k.fmul(ss, inv_d);
    let m = k.fadd(m, e);
    let r = k.sqrt(m);
    let one = k.f(1.0);
    let inv = k.fdiv(one, r);
    k.for_(lid, hdc, step, |k, d| {
        let at = k.iadd(base, d);
        let v = k.ld(t, at);
        let f = k.half_to_f(v);
        let mut n = k.fmul(f, inv);
        if let Some(w) = w {
            let wh = k.ld(w, d);
            let wf = k.half_to_f(wh);
            n = k.fmul(n, wf);
        }
        if rope {
            let n = k.round_half(n);
            k.sst(normed, d, n);
        } else {
            let bf = k.f_to_half(n);
            k.st(t, at, bf);
        }
    });
    if let Some((cos, sin)) = tables {
        k.barrier();
        // Channels of one spatial dimension (Gemma), or the whole head (LFM3-VL).
        let chunk = if whole { hd } else { hd / 2 };
        let quarter = chunk / 2;
        let pairs = k.u(hd / 2);
        let (qc, cc) = (k.u(quarter), k.u(chunk));
        k.for_(lid, pairs, step, |k, i| {
            let ci = k.udiv(i, qc);
            let j = k.umod(i, qc);
            let cbase = k.imul(ci, cc);
            let lo_i = k.iadd(cbase, j);
            let hi_i = k.iadd(lo_i, qc);
            let lo = k.sld(normed, lo_i);
            let hi = k.sld(normed, hi_i);
            let trow = k.imul(row, pairs);
            let at = k.iadd(trow, i);
            let ch = k.ld(cos, at);
            let sh = k.ld(sin, at);
            let c = k.half_to_f(ch);
            let s = k.half_to_f(sh);
            let round = |k: &mut Kernel, v: Word| if whole { v } else { k.round_half(v) };
            let lc = k.fmul(lo, c);
            let lc = round(k, lc);
            let hc2 = k.fmul(hi, c);
            let hc2 = round(k, hc2);
            let hs = k.fmul(hi, s);
            let hs = round(k, hs);
            let ls = k.fmul(lo, s);
            let ls = round(k, ls);
            let first = k.fsub(lc, hs);
            let second = k.fadd(hc2, ls);
            let (a, bb) = (k.f_to_half(first), k.f_to_half(second));
            let oa = k.iadd(base, lo_i);
            let ob = k.iadd(base, hi_i);
            k.st(t, oa, a);
            k.st(t, ob, bb);
        });
    }
    done(format!("v_head_norm_{heads}x{hd}{}{}{}", if with_w { "_w" } else { "" }, if rope { "_rope" } else { "" }, if whole { "_whole" } else { "" }), k, b)
}

/// Bidirectional attention over `rows` patches, scale 1: one group per
/// (row, head); `q`, `k`, `v`, `out` are `[rows][heads·hd]`; `scores` holds a
/// row of `rows` f32 per group. Bindings `q, k, v, scores, out`.
pub fn attention(rows: u32, heads: u32, hd: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let q = k.buffer(0, Elem::U16);
    let kk = k.buffer(1, Elem::U16);
    let v = k.buffer(2, Elem::U16);
    let scores = k.buffer(3, Elem::F32);
    k.coherent(scores);
    let out = k.buffer(4, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let qs = k.shared(hd, true);
    let g = k.flat_group();
    let lid = k.local_id();
    let hc = k.u(heads);
    let row = k.udiv(g, hc);
    let head = k.umod(g, hc);
    let (hdc, step) = (k.u(hd), k.u(WG));
    let width = k.u(heads * hd);
    let rowc = k.u(rows);
    let hoff = k.imul(head, hdc);
    let qbase = k.imul(row, width);
    let qbase = k.iadd(qbase, hoff);
    k.for_(lid, hdc, step, |k, d| {
        let at = k.iadd(qbase, d);
        let h = k.ld(q, at);
        let f = k.half_to_f(h);
        k.sst(qs, d, f);
    });
    k.barrier();
    let srow = k.imul(g, rowc);
    let neg = k.f(f32::MIN);
    let local_max = k.var_f32(neg);
    k.for_(lid, rowc, step, |k, t| {
        let kb = k.imul(t, width);
        let kb = k.iadd(kb, hoff);
        let zero = k.f(0.0);
        let dot = k.var_f32(zero);
        let z = k.u(0);
        let one = k.u(1);
        k.for_(z, hdc, one, |k, d| {
            let at = k.iadd(kb, d);
            let h = k.ld(kk, at);
            let f = k.half_to_f(h);
            let qv = k.sld(qs, d);
            let a = k.get(dot);
            let a = k.fma(qv, f, a);
            k.set(dot, a);
        });
        let sc = k.get(dot);
        let at = k.iadd(srow, t);
        k.st(scores, at, sc);
        let m = k.get(local_max);
        let m = k.fmax(m, sc);
        k.set(local_max, m);
    });
    let m = k.get(local_max);
    let mx = k.wg_reduce(m, scratch, true);
    let zero = k.f(0.0);
    let local_sum = k.var_f32(zero);
    k.for_(lid, rowc, step, |k, t| {
        let at = k.iadd(srow, t);
        let sc = k.ld(scores, at);
        let d = k.fsub(sc, mx);
        let e = k.exp(d);
        k.st(scores, at, e);
        let a = k.get(local_sum);
        let a = k.fadd(a, e);
        k.set(local_sum, a);
    });
    let ls = k.get(local_sum);
    let total = k.wg_reduce(ls, scratch, false);
    let one = k.f(1.0);
    let inv = k.fdiv(one, total);
    k.for_(lid, hdc, step, |k, d| {
        let zero = k.f(0.0);
        let acc = k.var_f32(zero);
        let z = k.u(0);
        let one_u = k.u(1);
        k.for_(z, rowc, one_u, |k, t| {
            let at = k.iadd(srow, t);
            let e = k.ld(scores, at);
            let pw = k.fmul(e, inv);
            let vb = k.imul(t, width);
            let vb = k.iadd(vb, hoff);
            let vat = k.iadd(vb, d);
            let vh = k.ld(v, vat);
            let vf = k.half_to_f(vh);
            let a = k.get(acc);
            let a = k.fma(pw, vf, a);
            k.set(acc, a);
        });
        let o = k.get(acc);
        let b = k.f_to_half(o);
        let oat = k.iadd(qbase, d);
        k.st(out, oat, b);
    });
    done(format!("v_attn_r{rows}h{heads}d{hd}"), k, 5)
}

/// `y[i] = clamp(x[i], clip[2·w], clip[2·w + 1])` over `total` elements: the
/// input clamp (`w = 0`) or the output clamp (`w = 1`) of a clipped linear,
/// for the projections that go through the GEMM. `x` and `y` may be one buffer.
/// Bindings `x, y, clip`; groups `ceil(total / 256)`.
pub fn clamp_copy(total: u32, which: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let x = k.buffer(0, Elem::U16);
    let y = k.buffer(1, Elem::U16);
    let cl = k.buffer(2, Elem::U16);
    let i = k.global_id();
    let n = k.u(total);
    let inside = k.ult(i, n);
    k.if_(inside, |k| {
        let a = k.u(2 * which);
        let b = k.u(2 * which + 1);
        let lo = k.ld(cl, a);
        let hi = k.ld(cl, b);
        let lo = k.half_to_f(lo);
        let hi = k.half_to_f(hi);
        let h = k.ld(x, i);
        let v = k.half_to_f(h);
        let c = clamp(k, v, lo, hi);
        let o = k.f_to_half(c);
        k.st(y, i, o);
    });
    done(format!("v_clamp_{total}_{which}"), k, 3)
}

/// Whether [`attention_fast`] serves this head width on this subgroup size.
pub fn attention_fast_fits(hd: u32, sg: u32) -> bool {
    let chunks = hd / 8;
    hd.is_multiple_of(8) && WG.is_multiple_of(hd) && if chunks <= sg { chunks.is_power_of_two() && sg.is_multiple_of(chunks) } else { chunks.is_multiple_of(sg) }
}

/// [`attention`] with the lanes of a subgroup on neighbouring chunks of a key
/// row (read as `uvec4`, the query held in registers) instead of one lane per
/// key, and the weighted sum of the values split over `WG / hd` slices of the
/// keys. Bindings `q, k, v, scores, out, k (uvec4)`; groups `rows · heads`.
pub fn attention_fast(rows: u32, heads: u32, hd: u32, sg: u32) -> Emitted {
    assert!(attention_fast_fits(hd, sg));
    let mut k = Kernel::new(WG, sg);
    let q = k.buffer(0, Elem::U16);
    let _kk = k.buffer(1, Elem::U16);
    let v = k.buffer(2, Elem::U16);
    let scores = k.buffer(3, Elem::F32);
    k.coherent(scores);
    let out = k.buffer(4, Elem::U16);
    let k4 = k.buffer(5, Elem::UVec4);
    let scratch = k.shared(k.subgroups() + 1, true);
    let chunks = hd / 8;
    let lanes = chunks.min(sg);
    let per_lane = chunks / lanes;
    let per_sg = sg / lanes;
    let slices = WG / hd;
    let part = k.shared(slices * hd, true);
    let g = k.flat_group();
    let lid = k.local_id();
    let hc = k.u(heads);
    let row = k.udiv(g, hc);
    let head = k.umod(g, hc);
    let (hdc, step) = (k.u(hd), k.u(WG));
    let width = k.u(heads * hd);
    let rowc = k.u(rows);
    let hoff = k.imul(head, hdc);
    let qbase = k.imul(row, width);
    let qbase = k.iadd(qbase, hoff);
    let srow = k.imul(g, rowc);
    // Scores: `per_sg` keys per subgroup at a time, `lanes` lanes on each.
    let lane = k.lane();
    let sgid = k.subgroup_id();
    let lanes_c = k.u(lanes);
    let slot = k.udiv(lane, lanes_c);
    let sub = k.umod(lane, lanes_c);
    let mut q_regs: Vec<Vec<rspirv::spirv::Word>> = Vec::new();
    for j in 0..per_lane {
        let jc = k.u(j * lanes);
        let c = k.iadd(sub, jc);
        let eight = k.u(8);
        let c8 = k.imul(c, eight);
        let mut vals = Vec::new();
        for i in 0..8 {
            let ic = k.u(i);
            let e = k.iadd(c8, ic);
            let at = k.iadd(qbase, e);
            let h = k.ld(q, at);
            vals.push(k.half_to_f(h));
        }
        q_regs.push(vals);
    }
    let neg = k.f(f32::MIN);
    let local_max = k.var_f32(neg);
    let per_sg_c = k.u(per_sg);
    let nsg_keys = k.u(k.subgroups() * per_sg);
    let first = k.imul(sgid, per_sg_c);
    let last_key = k.u(rows - 1);
    let zero_u = k.u(0);
    let writer = k.ieq(sub, zero_u);
    let width8 = k.u(heads * hd / 8);
    let hoff8 = {
        let eight = k.u(8);
        k.udiv(hoff, eight)
    };
    k.for_(first, rowc, nsg_keys, |k, t0| {
        let t = k.iadd(t0, slot);
        let valid = k.ult(t, rowc);
        let tc = k.select_u(valid, t, last_key);
        let kb = k.imul(tc, width8);
        let kb = k.iadd(kb, hoff8);
        let mut a = k.f(0.0);
        for j in 0..per_lane as usize {
            let jc = k.u(j as u32 * lanes);
            let c = k.iadd(sub, jc);
            let at = k.iadd(kb, c);
            let wv = k.ld(k4, at);
            for i in 0..4u32 {
                let ww = k.comp(wv, i);
                let lo = k.lo_f(ww);
                let hi = k.hi_f(ww);
                a = k.fma(lo, q_regs[j][2 * i as usize], a);
                a = k.fma(hi, q_regs[j][2 * i as usize + 1], a);
            }
        }
        let sc = if lanes > 1 { k.sg_fadd_clustered(a, lanes) } else { a };
        let ok = k.land(writer, valid);
        let at = k.iadd(srow, t);
        k.if_(ok, |k| k.st(scores, at, sc));
        let m = k.get(local_max);
        let cand = k.fmax(m, sc);
        let m = k.select_f(valid, cand, m);
        k.set(local_max, m);
    });
    let m = k.get(local_max);
    let mx = k.wg_reduce(m, scratch, true);
    let zero = k.f(0.0);
    let local_sum = k.var_f32(zero);
    k.for_(lid, rowc, step, |k, t| {
        let at = k.iadd(srow, t);
        let sc = k.ld(scores, at);
        let d = k.fsub(sc, mx);
        let e = k.exp(d);
        k.st(scores, at, e);
        let a = k.get(local_sum);
        let a = k.fadd(a, e);
        k.set(local_sum, a);
    });
    let ls = k.get(local_sum);
    let total = k.wg_reduce(ls, scratch, false);
    let one = k.f(1.0);
    let inv = k.fdiv(one, total);
    // Weighted sum: thread `lid` takes channel `lid % hd`, keys `lid / hd` modulo `slices`.
    let d = k.umod(lid, hdc);
    let sl = k.udiv(lid, hdc);
    let slices_c = k.u(slices);
    let acc = k.var_f32(zero);
    k.for_(sl, rowc, slices_c, |k, t| {
        let at = k.iadd(srow, t);
        let e = k.ld(scores, at);
        let pw = k.fmul(e, inv);
        let vb = k.imul(t, width);
        let vb = k.iadd(vb, hoff);
        let vat = k.iadd(vb, d);
        let vh = k.ld(v, vat);
        let vf = k.half_to_f(vh);
        let a = k.get(acc);
        let a = k.fma(pw, vf, a);
        k.set(acc, a);
    });
    let a = k.get(acc);
    k.sst(part, lid, a);
    k.barrier();
    let inside = k.ult(lid, hdc);
    k.if_(inside, |k| {
        let mut sum = k.sld(part, lid);
        for s in 1..slices {
            let off = k.u(s * hd);
            let at = k.iadd(lid, off);
            let p = k.sld(part, at);
            sum = k.fadd(sum, p);
        }
        let b = k.f_to_half(sum);
        let oat = k.iadd(qbase, lid);
        k.st(out, oat, b);
    });
    done(format!("v_attn_fast_r{rows}h{heads}d{hd}"), k, 6)
}

/// [`attention_fast`] in one pass over tiles of [`WG`] keys with an online
/// softmax: the tile's scores stay in workgroup memory, no `rows`-wide row of
/// scores goes through global memory. Bindings `q, k, v, out, k (uvec4)`;
/// groups `rows · heads`.
pub fn attention_flash(rows: u32, heads: u32, hd: u32, sg: u32) -> Emitted {
    assert!(attention_fast_fits(hd, sg));
    let mut k = Kernel::new(WG, sg);
    let q = k.buffer(0, Elem::U16);
    let _kk = k.buffer(1, Elem::U16);
    let v = k.buffer(2, Elem::U16);
    let out = k.buffer(3, Elem::U16);
    let k4 = k.buffer(4, Elem::UVec4);
    let scratch = k.shared(k.subgroups() + 1, true);
    let chunks = hd / 8;
    let lanes = chunks.min(sg);
    let per_lane = chunks / lanes;
    let per_sg = sg / lanes;
    let slices = WG / hd;
    let tile = k.shared(WG, true);
    let part = k.shared(slices * hd, true);
    let g = k.flat_group();
    let lid = k.local_id();
    let hc = k.u(heads);
    let row = k.udiv(g, hc);
    let head = k.umod(g, hc);
    let hdc = k.u(hd);
    let width = k.u(heads * hd);
    let rowc = k.u(rows);
    let hoff = k.imul(head, hdc);
    let qbase = k.imul(row, width);
    let qbase = k.iadd(qbase, hoff);
    let lane = k.lane();
    let sgid = k.subgroup_id();
    let lanes_c = k.u(lanes);
    let slot = k.udiv(lane, lanes_c);
    let sub = k.umod(lane, lanes_c);
    let mut q_regs: Vec<Vec<rspirv::spirv::Word>> = Vec::new();
    for j in 0..per_lane {
        let jc = k.u(j * lanes);
        let c = k.iadd(sub, jc);
        let eight = k.u(8);
        let c8 = k.imul(c, eight);
        let mut vals = Vec::new();
        for i in 0..8 {
            let ic = k.u(i);
            let e = k.iadd(c8, ic);
            let at = k.iadd(qbase, e);
            let h = k.ld(q, at);
            vals.push(k.half_to_f(h));
        }
        q_regs.push(vals);
    }
    let width8 = k.u(heads * hd / 8);
    let hoff8 = {
        let eight = k.u(8);
        k.udiv(hoff, eight)
    };
    let last_key = k.u(rows - 1);
    let zero_u = k.u(0);
    let writer = k.ieq(sub, zero_u);
    let per_sg_c = k.u(per_sg);
    let nsg_keys = k.u(k.subgroups() * per_sg);
    let first = k.imul(sgid, per_sg_c);
    let tile_c = k.u(WG);
    let neg = k.f(f32::MIN);
    let zero = k.f(0.0);
    let run_max = k.var_f32(neg);
    let run_sum = k.var_f32(zero);
    let wgd_c = k.u(hd);
    let dd = k.umod(lid, wgd_c);
    let sl = k.udiv(lid, wgd_c);
    let slices_c = k.u(slices);
    let acc = k.var_f32(zero);
    let step_tile = k.u(WG);
    let zero_t = k.u(0);
    k.for_(zero_t, rowc, step_tile, |k, t0| {
        // The scores of the tile's keys, a subgroup on `per_sg` keys at a time.
        k.for_(first, tile_c, nsg_keys, |k, kk| {
            let rel = k.iadd(kk, slot);
            let t = k.iadd(t0, rel);
            let valid = k.ult(t, rowc);
            let tc = k.select_u(valid, t, last_key);
            let kb = k.imul(tc, width8);
            let kb = k.iadd(kb, hoff8);
            let mut a = k.f(0.0);
            for j in 0..per_lane as usize {
                let jc = k.u(j as u32 * lanes);
                let c = k.iadd(sub, jc);
                let at = k.iadd(kb, c);
                let wv = k.ld(k4, at);
                for i in 0..4u32 {
                    let ww = k.comp(wv, i);
                    let lo = k.lo_f(ww);
                    let hi = k.hi_f(ww);
                    a = k.fma(lo, q_regs[j][2 * i as usize], a);
                    a = k.fma(hi, q_regs[j][2 * i as usize + 1], a);
                }
            }
            let sc = if lanes > 1 { k.sg_fadd_clustered(a, lanes) } else { a };
            let sc = k.select_f(valid, sc, neg);
            k.if_(writer, |k| k.sst(tile, rel, sc));
        });
        k.barrier();
        let mine = k.sld(tile, lid);
        let tmax = k.wg_reduce(mine, scratch, true);
        let old = k.get(run_max);
        let new = k.fmax(old, tmax);
        let dm = k.fsub(old, new);
        let scale = k.exp(dm);
        let e = {
            let d = k.fsub(mine, new);
            k.exp(d)
        };
        // Past the last key `mine` is MIN and `e` underflows to 0.
        k.sst(tile, lid, e);
        let ls = k.get(run_sum);
        let ls = k.fma(ls, scale, e);
        k.set(run_sum, ls);
        k.set(run_max, new);
        k.barrier();
        // The tile's weighted values: channel `dd`, keys `sl` modulo `slices`.
        let a = k.get(acc);
        let a = k.fmul(a, scale);
        k.set(acc, a);
        k.for_(sl, tile_c, slices_c, |k, rel| {
            let t = k.iadd(t0, rel);
            let valid = k.ult(t, rowc);
            let tc = k.select_u(valid, t, last_key);
            let p = k.sld(tile, rel);
            let vb = k.imul(tc, width);
            let vb = k.iadd(vb, hoff);
            let vat = k.iadd(vb, dd);
            let vh = k.ld(v, vat);
            let vf = k.half_to_f(vh);
            let a = k.get(acc);
            let a = k.fma(p, vf, a);
            k.set(acc, a);
        });
        k.barrier();
    });
    let ls = k.get(run_sum);
    let total = k.wg_reduce(ls, scratch, false);
    let one = k.f(1.0);
    let inv = k.fdiv(one, total);
    let a = k.get(acc);
    k.sst(part, lid, a);
    k.barrier();
    let inside = k.ult(lid, wgd_c);
    k.if_(inside, |k| {
        let mut sum = k.sld(part, lid);
        for s in 1..slices {
            let off = k.u(s * hd);
            let at = k.iadd(lid, off);
            let p = k.sld(part, at);
            sum = k.fadd(sum, p);
        }
        let o = k.fmul(sum, inv);
        let b = k.f_to_half(o);
        let oat = k.iadd(qbase, lid);
        k.st(out, oat, b);
    });
    done(format!("v_attn_flash_r{rows}h{heads}d{hd}"), k, 5)
}

/// `h[r] = bf16(h[r] + bf16(table[0][x] + table[1][y]))` in place, `(x, y)`
/// from `pos` `[rows][2]` u32. Bindings `h, pos, table`; groups
/// `ceil(rows·hidden / 256)`.
pub fn add_positions(rows: u32, hidden: u32, table_len: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let h = k.buffer(0, Elem::U16);
    let pos = k.buffer(1, Elem::U32);
    let tab = k.buffer(2, Elem::U16);
    let i = k.global_id();
    let total = k.u(rows * hidden);
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let hc = k.u(hidden);
        let r = k.udiv(i, hc);
        let c = k.umod(i, hc);
        let two = k.u(2);
        let pr = k.imul(r, two);
        let px = k.ld(pos, pr);
        let one = k.u(1);
        let pr1 = k.iadd(pr, one);
        let py = k.ld(pos, pr1);
        let tl = k.u(table_len);
        let xi = k.imul(px, hc);
        let xi = k.iadd(xi, c);
        let yo = k.iadd(tl, py);
        let yi = k.imul(yo, hc);
        let yi = k.iadd(yi, c);
        let xh = k.ld(tab, xi);
        let yh = k.ld(tab, yi);
        let xf = k.half_to_f(xh);
        let yf = k.half_to_f(yh);
        let s = k.fadd(xf, yf);
        let s = k.round_half(s);
        let hh = k.ld(h, i);
        let hf = k.half_to_f(hh);
        let o = k.fadd(hf, s);
        let b = k.f_to_half(o);
        k.st(h, i, b);
    });
    done(format!("v_add_pos_{rows}x{hidden}"), k, 3)
}

/// Average pooling of `k × k` patches of a `patch_w`-wide grid, then the
/// multiplication by `scale` (`√hidden`) in bf16: `out[o][c]`. Bindings
/// `h, out`; groups `ceil(cells·hidden / 256)`.
pub fn pool(patch_w: u32, cells_w: u32, cells: u32, kernel: u32, hidden: u32, scale: f32, sg: u32) -> Emitted {
    pool_std(patch_w, cells_w, cells, kernel, hidden, scale, false, sg)
}

/// [`pool`], with `std` the pooled mean standardized as transformers ≥ 5.20's `Gemma4VisionModel` with `standardize` (Gemma 4
/// 26B-A4B; herbert-jit-q4's `ElemOp::Standardize`): the mean rounded to 16 bits, then `(x · scale − std_bias) · std_scale` in
/// f32 (`scale` the f32 of √hidden), one rounding. Bindings `h, out[, std_bias, std_scale]`.
#[allow(clippy::too_many_arguments)]
pub fn pool_std(patch_w: u32, cells_w: u32, cells: u32, kernel: u32, hidden: u32, scale: f32, std: bool, sg: u32) -> Emitted {
    let mut kn = Kernel::new(WG, sg);
    let h = kn.buffer(0, Elem::U16);
    let out = kn.buffer(1, Elem::U16);
    let sb = std.then(|| (kn.buffer(2, Elem::U16), kn.buffer(3, Elem::U16)));
    let i = kn.global_id();
    let total = kn.u(cells * hidden);
    let inside = kn.ult(i, total);
    kn.if_(inside, |k| {
        let hc = k.u(hidden);
        let o = k.udiv(i, hc);
        let c = k.umod(i, hc);
        let cw = k.u(cells_w);
        let cy = k.udiv(o, cw);
        let cx = k.umod(o, cw);
        let kc = k.u(kernel);
        let y0 = k.imul(cy, kc);
        let x0 = k.imul(cx, kc);
        let inv = k.f(1.0 / (kernel * kernel) as f32);
        let zero = k.f(0.0);
        let acc = k.var_f32(zero);
        let pw = k.u(patch_w);
        for dy in 0..kernel {
            for dx in 0..kernel {
                let dyc = k.u(dy);
                let dxc = k.u(dx);
                let y = k.iadd(y0, dyc);
                let x = k.iadd(x0, dxc);
                let p = k.imul(y, pw);
                let p = k.iadd(p, x);
                let pi = k.imul(p, hc);
                let pi = k.iadd(pi, c);
                let hh = k.ld(h, pi);
                let f = k.half_to_f(hh);
                let a = k.get(acc);
                let a = k.fma(f, inv, a);
                k.set(acc, a);
            }
        }
        let a = k.get(acc);
        let a = k.round_half(a);
        let s = k.f(scale);
        let mut r = k.fmul(a, s);
        if let Some((bb, cc)) = sb {
            let bh = k.ld(bb, c);
            let bf = k.half_to_f(bh);
            let ch = k.ld(cc, c);
            let cf = k.half_to_f(ch);
            let d = k.fsub(r, bf);
            r = k.fmul(d, cf);
        }
        let b = k.f_to_half(r);
        k.st(out, i, b);
    });
    done(format!("v_pool_{patch_w}_{cells}{}", if std { "_std" } else { "" }), kn, if std { 4 } else { 2 })
}

/// The 2-D RoPE tables of the vision tower on the device: entry `e` of `[row][dim][i]` (`dim` 0/1 the x/y position, `i` over `n_inv`
/// frequencies) is `ctab`/`stab` `[position][i]` at `positions[row][dim]`: the small `[position][frequency]` tables are made on the host
/// (so the values are the host loop's, bit for bit), the device only copies them out to every row.
/// Bindings `positions (u32 [rows][2]), ctab, stab (bf16 [position][n_inv]), cos, sin (bf16)`; groups = `⌈rows · 2 · n_inv / 256⌉`.
pub fn rope_tables(rows: u32, n_inv: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let pos = k.buffer(0, Elem::U32);
    let ctab = k.buffer(1, Elem::U16);
    let stab = k.buffer(2, Elem::U16);
    let cos = k.buffer(3, Elem::U16);
    let sin = k.buffer(4, Elem::U16);
    let g = k.flat_group();
    let lid = k.local_id();
    let wg = k.u(WG);
    let base = k.imul(g, wg);
    let e = k.iadd(base, lid);
    let total = k.u(rows * 2 * n_inv);
    let live = k.ult(e, total);
    k.if_(live, |k| {
        let per_row = k.u(2 * n_inv);
        let ninv = k.u(n_inv);
        let row = k.udiv(e, per_row);
        let rem = k.umod(e, per_row);
        let dim = k.udiv(rem, ninv);
        let i = k.umod(rem, ninv);
        let two = k.u(2);
        let r2 = k.imul(row, two);
        let pi = k.iadd(r2, dim);
        let p = k.ld(pos, pi);
        let pn = k.imul(p, ninv);
        let at = k.iadd(pn, i);
        let c = k.ld(ctab, at);
        let s = k.ld(stab, at);
        k.st(cos, e, c);
        k.st(sin, e, s);
    });
    done(format!("v_rope_{rows}_{n_inv}"), k, 5)
}

/// The LayerNorm of one row held in registers (`v[e]` at column `cols[e]`), as `torch.layer_norm`: the mean first, then
/// the variance around it, `(v − μ)/√(σ² + eps)·w + b` rounded to bf16 (the values back as f32).
#[allow(clippy::too_many_arguments)]
fn layer_norm_regs(k: &mut Kernel, v: &[Word], cols: &[Word], d: u32, eps: f32, w: Buf, b: Buf, scratch: Shared) -> Vec<Word> {
    let mut sum = k.f(0.0);
    for &x in v {
        sum = k.fadd(sum, x);
    }
    let total = k.wg_reduce(sum, scratch, false);
    let inv_d = k.f(1.0 / d as f32);
    let mean = k.fmul(total, inv_d);
    let mut sq = k.f(0.0);
    let mut dv = Vec::with_capacity(v.len());
    for &x in v {
        let c = k.fsub(x, mean);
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
    dv.iter()
        .zip(cols)
        .map(|(&c, &col)| {
            let wh = k.ld(w, col);
            let wf = k.half_to_f(wh);
            let bh = k.ld(b, col);
            let bf = k.half_to_f(bh);
            let n = k.fmul(c, inv);
            let y = k.fma(n, wf, bf);
            k.round_bf16(y)
        })
        .collect()
}

/// 12B's encoder-free embedder, its first LayerNorm (over the raw pixels of a patch): `y[r] = h16(bf16(LN(x[r])·w + b))`,
/// the bf16 module's value (at most a few hundred) in the 16-bit format of the GEMM after it. Bindings `x, w, b, y` (16-bit,
/// rows of `d`); one group per row, `d` a multiple of 256.
pub fn rows_layer_norm(d: u32, eps: f32, sg: u32) -> Emitted {
    assert!(d.is_multiple_of(WG), "LayerNorm of {d}: a multiple of {WG}");
    let mut k = Kernel::new(WG, sg);
    let x = k.buffer(0, Elem::U16);
    let w = k.buffer(1, Elem::U16);
    let b = k.buffer(2, Elem::U16);
    let y = k.buffer(3, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let row = k.flat_group();
    let lid = k.local_id();
    let dc = k.u(d);
    let base = k.imul(row, dc);
    let (mut v, mut cols, mut ats) = (Vec::new(), Vec::new(), Vec::new());
    for e in 0..d / WG {
        let off = k.u(e * WG);
        let c = k.iadd(lid, off);
        let at = k.iadd(base, c);
        let h = k.ld(x, at);
        v.push(k.half_to_f(h));
        cols.push(c);
        ats.push(at);
    }
    let n = layer_norm_regs(&mut k, &v, &cols, d, eps, w, b, scratch);
    for (&o, &at) in n.iter().zip(&ats) {
        let h = k.f_to_half(o);
        k.st(y, at, h);
    }
    done(format!("v_layer_norm_{d}"), k, 4)
}

/// 12B's encoder-free embedder after its dense: per patch `r` at `(x, y) = (r mod gw, r / gw)`, `t = bf16(dense[r] + bias)`,
/// `t = LN₂(t)`, `t = bf16(t + bf16(table[x][0] + table[y][1]))`, `t = LN₃(t)`, then the embedder's norm without weight
/// `y[r] = h16(t/√(mean(t²) + eps_rms))`. Each step is rounded to bf16 as the bf16 module does (herbert-cuda-q4's
/// `unified_rows`), whatever the engine's format: the dense's outputs pass 10⁵ on dark patches, beyond f16. Bindings
/// `meta (u32 [gw]), dense (f32 [rows][d]), bias, ln2_w, ln2_b, table ([posemb][2][d]), ln3_w, ln3_b, y`; one group per
/// row, `d` a multiple of 256.
pub fn unified_rows(d: u32, eps_ln: f32, eps_rms: f32, sg: u32) -> Emitted {
    assert!(d.is_multiple_of(WG), "rows of {d}: a multiple of {WG}");
    let mut k = Kernel::new(WG, sg);
    let meta = k.buffer(0, Elem::U32);
    let dense = k.buffer(1, Elem::F32);
    let bias = k.buffer(2, Elem::U16);
    let ln2_w = k.buffer(3, Elem::U16);
    let ln2_b = k.buffer(4, Elem::U16);
    let table = k.buffer(5, Elem::U16);
    let ln3_w = k.buffer(6, Elem::U16);
    let ln3_b = k.buffer(7, Elem::U16);
    let y = k.buffer(8, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let row = k.flat_group();
    let lid = k.local_id();
    let zero = k.u(0);
    let gw = k.ld(meta, zero);
    let px = k.umod(row, gw);
    let py = k.udiv(row, gw);
    let dc = k.u(d);
    let d2 = k.u(2 * d);
    let xrow = k.imul(px, d2);
    let yrow = k.imul(py, d2);
    let yrow = k.iadd(yrow, dc);
    let base = k.imul(row, dc);
    let (mut v, mut cols, mut ats) = (Vec::new(), Vec::new(), Vec::new());
    for e in 0..d / WG {
        let off = k.u(e * WG);
        let c = k.iadd(lid, off);
        let at = k.iadd(base, c);
        let raw = k.ld(dense, at);
        let bh = k.ld(bias, c);
        let bf = k.half_to_f(bh);
        let s = k.fadd(raw, bf);
        v.push(k.round_bf16(s));
        cols.push(c);
        ats.push(at);
    }
    let t = layer_norm_regs(&mut k, &v, &cols, d, eps_ln, ln2_w, ln2_b, scratch);
    let t: Vec<Word> = t
        .iter()
        .zip(&cols)
        .map(|(&tv, &c)| {
            let xi = k.iadd(xrow, c);
            let yi = k.iadd(yrow, c);
            let xh = k.ld(table, xi);
            let yh = k.ld(table, yi);
            let xf = k.half_to_f(xh);
            let yf = k.half_to_f(yh);
            let p = k.fadd(xf, yf);
            let p = k.round_bf16(p);
            let s = k.fadd(tv, p);
            k.round_bf16(s)
        })
        .collect();
    let t = layer_norm_regs(&mut k, &t, &cols, d, eps_ln, ln3_w, ln3_b, scratch);
    let mut ss = k.f(0.0);
    for &tv in &t {
        ss = k.fma(tv, tv, ss);
    }
    let total = k.wg_reduce(ss, scratch, false);
    let inv_d = k.f(1.0 / d as f32);
    let m = k.fmul(total, inv_d);
    let e = k.f(eps_rms);
    let m = k.fadd(m, e);
    let r = k.sqrt(m);
    let one = k.f(1.0);
    let inv = k.fdiv(one, r);
    for (&tv, &at) in t.iter().zip(&ats) {
        let n = k.fmul(tv, inv);
        let h = k.f_to_half(n);
        k.st(y, at, h);
    }
    done(format!("v_unified_rows_{d}"), k, 9)
}
