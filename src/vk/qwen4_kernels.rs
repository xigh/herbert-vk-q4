//! Qwen4's kernels (`qwen4_moe`, transformers' `modeling_qwen4_moe.py`): the gated mixers of the residual streams
//! (`Qwen4MoeTextGatedResidual`) and the n-gram embedding's layer (`Qwen4MoeTextPLELayer`).
//!
//! The residual is `hc` streams of `h` in f32 (`hx`, `[hc][h]`). Around each block (mixer or MLP):
//! - [`hc_pre`]: the previous block's output `y_prev` injected into each stream (`hx_s += inj_s · y_prev`, `inj` read from the
//!   previous mixer's `dn`), or the embedding copied into every stream (the first); then each stream normed,
//!   `hn_s = (1 + w_s) · rms(hx_s)`, and `y_cur` (the block's output, which its projections add into) zeroed;
//! - the matvec `dn = [down; inject] · hn` (`lowrank + hc` rows of `hc·h`), [`hc_act`] `u = silu(dn[..lowrank] / hc)`, the
//!   matvec `up = W_up · u` (`hc·h` rows of `lowrank`);
//! - [`hc_mix`]: the block's input `xn = Σ_s σ(up_s) · hn_s / hc`.
//!
//! `inj_s = 2 · σ(dn[lowrank + s] / hc)`. The model's last mixer has no injection rows: its `xn` feeds the head.
//!
//! Numerical contract, the engine's: 16-bit values in memory between kernels (the streams in f32), f32 inside a kernel.

use super::kernels::done;
use super::types::Emitted;
use crate::spv::{Elem, Kernel};

/// What [`hc_pre`] does to the streams before it norms them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HcIn {
    /// `hx_s = y_prev` for every stream (the embedding, the first block).
    Init,
    /// `hx_s += 2·σ(dn[lowrank + s] / hc) · y_prev` (the previous block's output).
    Inject,
    /// The streams as they are.
    Keep,
}

/// The streams' update and norm. Bindings `hx (f32 [hc][h]), w (16-bit [hc][h]), hn (16-bit [hc][h]), y_prev (16-bit [h]),
/// dn (16-bit, the previous mixer's), y_cur (16-bit [h])`; groups `hc`, one a stream. With `norm` false, only the update (the
/// PLE layer runs between it and the norm): `hn` and `y_cur` untouched.
pub fn hc_pre(hc: u32, h: u32, lowrank: u32, eps: f32, input: HcIn, norm: bool, sg: u32) -> Emitted {
    hc_pre_impl(hc, h, lowrank, eps, input, norm, sg, None, false)
}

/// [`hc_pre`] over the rows of a prefill block: `hx (f32 [rows][hc][h])`, `hn (16-bit [rows][hc][h])`, `y_prev` and `y_cur`
/// (16-bit `[rows][h]`), `dn` rows of `dn_stride` values; `w` the same for every row. Groups `rows · hc`, one a (row, stream):
/// the decode's sums in the decode's order, row by row.
#[allow(clippy::too_many_arguments)]
pub fn hc_pre_rows(hc: u32, h: u32, lowrank: u32, dn_stride: u32, eps: f32, input: HcIn, norm: bool, sg: u32) -> Emitted {
    hc_pre_impl(hc, h, lowrank, eps, input, norm, sg, Some(dn_stride), false)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn hc_pre_impl(hc: u32, h: u32, lowrank: u32, eps: f32, input: HcIn, norm: bool, sg: u32, rows: Option<u32>, retain: bool) -> Emitted {
    assert!(h.is_multiple_of(hc), "h = {h} is not a multiple of hc = {hc}");
    let wg = 256;
    let mut k = Kernel::new(wg, sg);
    let hx = k.buffer(0, Elem::F32);
    let w = k.buffer(1, Elem::U16);
    let hn = k.buffer(2, Elem::U16);
    let y_prev = k.buffer(3, Elem::U16);
    let dn = k.buffer(4, Elem::U16);
    let y_cur = k.buffer(5, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    // Rows: the group is (row, stream); `base` the (row, stream)'s first value, `s` the stream (the weights'), `yb` the row's
    // first value of `y_prev` and `y_cur`, `db` its first of `dn`.
    let g = k.flat_group();
    let lid = k.local_id();
    let (hn_c, step) = (k.u(h), k.u(wg));
    let base = k.imul(g, hn_c);
    let (s, yb, db) = match rows {
        None => (g, None, None),
        Some(stride) => {
            let hcc = k.u(hc);
            let row = k.udiv(g, hcc);
            let s = k.umod(g, hcc);
            let yb = k.imul(row, hn_c);
            let st = k.u(stride);
            let db = k.imul(row, st);
            (s, Some(yb), Some(db))
        }
    };
    let wbase = if rows.is_some() { k.imul(s, hn_c) } else { base };
    // The injection's weight of this stream.
    let inj = if input == HcIn::Inject {
        let lr = k.u(lowrank);
        let at = k.iadd(lr, s);
        let at = match db {
            Some(db) => k.iadd(db, at),
            None => at,
        };
        let d = k.ld(dn, at);
        let d = k.half_to_f(d);
        let inv = k.f(1.0 / hc as f32);
        let d = k.fmul(d, inv);
        let sgm = k.sigmoid(d);
        let two = k.f(2.0);
        Some(k.fmul(sgm, two))
    } else {
        None
    };
    let reg = retain && norm && h == 2048 && hc == 4;
    let update = |k: &mut Kernel, i| {
        let at = k.iadd(base, i);
        let v = match input {
            HcIn::Keep => k.ld(hx, at),
            HcIn::Init => {
                let yi = match yb {
                    Some(yb) => k.iadd(yb, i),
                    None => i,
                };
                let yh = k.ld(y_prev, yi);
                let v = k.half_to_f(yh);
                k.st(hx, at, v);
                v
            }
            HcIn::Inject => {
                let x = k.ld(hx, at);
                let yi = match yb {
                    Some(yb) => k.iadd(yb, i),
                    None => i,
                };
                let yh = k.ld(y_prev, yi);
                let yv = k.half_to_f(yh);
                let v = k.fma(inj.expect("inject weight"), yv, x);
                k.st(hx, at, v);
                v
            }
        };
        (at,v)
    };
    let zero = k.u(0);
    let zero_f = k.f(0.0);
    let mut keep = Vec::new();
    let sum = if reg {
        // Preserve the lane sequence and FP32 FMA chain, retaining the eight
        // residuals across the workgroup reduction for the normalization.
        let mut acc = zero_f;
        for j in 0..8 {
            let offset = k.u(j * wg);
            let i = k.iadd(lid, offset);
            let (at,v) = update(&mut k,i);
            acc = k.fma(v,v,acc);
            keep.push((at,i,v));
        }
        acc
    } else {
        let acc = k.var_f32(zero_f);
        k.for_(lid, hn_c, step, |k, i| {
            let (_,v) = update(k,i);
            if norm {
                let a = k.get(acc);
                let sq = k.fma(v,v,a);
                k.set(acc,sq);
            }
        });
        k.get(acc)
    };
    if norm {
        let ss = k.wg_reduce(sum, scratch, false);
        let inv_d = k.f(1.0 / h as f32);
        let e = k.f(eps);
        let m = k.fmul(ss, inv_d);
        let m = k.fadd(m, e);
        let r = k.sqrt(m);
        let one = k.f(1.0);
        let inv = k.fdiv(one, r);
        let normalize = |k: &mut Kernel, at, i, v| {
            let wi = if rows.is_some() { k.iadd(wbase,i) } else { at };
            let wh = k.ld(w, wi);
            let wf = k.half_to_f(wh);
            let wf = k.fadd(wf,one);
            let n = k.fmul(v,inv);
            let o = k.fmul(n,wf);
            let b = k.f_to_half(o);
            k.st(hn,at,b);
        };
        if reg {
            for (at,i,v) in keep {
                normalize(&mut k,at,i,v);
            }
        } else {
            k.for_(lid, hn_c, step, |k, i| {
                let at = k.iadd(base,i);
                let v = k.ld(hx,at);
                normalize(k,at,i,v);
            });
        }
        let part = k.u(h/hc);
        let from = k.imul(s,part);
        let from = if let Some(yb) = yb { k.iadd(yb,from) } else { from };
        let lo = k.iadd(from,lid);
        if reg {
            let hi = k.iadd(lo,step);
            k.st(y_cur,lo,zero);
            k.st(y_cur,hi,zero);
        } else {
            let to = k.iadd(from,part);
            k.for_(lo,to,step,|k,i| k.st(y_cur,i,zero));
        }
    }
    let suffix = if reg { "_reg8" } else { "" };
    let tag = match input {
        HcIn::Init => "init",
        HcIn::Inject => "inj",
        HcIn::Keep => "keep",
    };
    let rows_tag = rows.map_or(String::new(), |st| format!("_rows{st}"));
    done(format!("hc_pre_{hc}x{h}_r{lowrank}_{tag}{}{rows_tag}{suffix}", if norm { "" } else { "_nonorm" }), k, 6)
}

/// [`hc_pre`] with `HcIn::Inject` and the norm over `parts` groups a stream (`q4.preparts`): each group sums the squares of
/// the whole stream (the same lanes, order and reduction as [`hc_pre`]: the same bits), then writes its part of the updated
/// stream, of `hn` and of the zeroed `y_cur`. The streams read from `hx_in` and written to `hx_out` (the others read them
/// all). Bindings `hx_in (f32 [hc][h]), w, hn, y_prev, dn, y_cur, hx_out (f32 [hc][h])`; groups `hc · parts`.
pub fn hc_pre_split(hc: u32, h: u32, lowrank: u32, eps: f32, parts: u32, sg: u32) -> Emitted {
    let wg = 256;
    assert!(h.is_multiple_of(hc * parts) && parts >= 1, "h = {h}: parts of the streams and of their quarters of y");
    let mut k = Kernel::new(wg, sg);
    let hx = k.buffer(0, Elem::F32);
    let w = k.buffer(1, Elem::U16);
    let hn = k.buffer(2, Elem::U16);
    let y_prev = k.buffer(3, Elem::U16);
    let dn = k.buffer(4, Elem::U16);
    let y_cur = k.buffer(5, Elem::U16);
    let hx_out = k.buffer(6, Elem::F32);
    let scratch = k.shared(k.subgroups() + 1, true);
    let g = k.flat_group();
    let pc = k.u(parts);
    let s = k.udiv(g, pc);
    let p = k.umod(g, pc);
    let lid = k.local_id();
    let (hn_c, step) = (k.u(h), k.u(wg));
    let base = k.imul(s, hn_c);
    let inj = {
        let lr = k.u(lowrank);
        let at = k.iadd(lr, s);
        let d = k.ld(dn, at);
        let d = k.half_to_f(d);
        let inv = k.f(1.0 / hc as f32);
        let d = k.fmul(d, inv);
        let sgm = k.sigmoid(d);
        let two = k.f(2.0);
        k.fmul(sgm, two)
    };
    let upd = |k: &mut Kernel, i: rspirv::spirv::Word| {
        let at = k.iadd(base, i);
        let x = k.ld(hx, at);
        let yh = k.ld(y_prev, i);
        let yv = k.half_to_f(yh);
        (at, k.fma(inj, yv, x))
    };
    let zero_f = k.f(0.0);
    let acc = k.var_f32(zero_f);
    k.for_(lid, hn_c, step, |k, i| {
        let (_, v) = upd(k, i);
        let a = k.get(acc);
        let sq = k.fma(v, v, a);
        k.set(acc, sq);
    });
    let a = k.get(acc);
    let ss = k.wg_reduce(a, scratch, false);
    let inv_d = k.f(1.0 / h as f32);
    let e = k.f(eps);
    let m = k.fmul(ss, inv_d);
    let m = k.fadd(m, e);
    let r = k.sqrt(m);
    let one = k.f(1.0);
    let inv = k.fdiv(one, r);
    // This group's part of the stream.
    let part = k.u(h / parts);
    let from = k.imul(p, part);
    let lf = k.iadd(from, lid);
    let to = k.iadd(from, part);
    k.for_(lf, to, step, |k, i| {
        let (at, v) = upd(k, i);
        k.st(hx_out, at, v);
        let wh = k.ld(w, at);
        let wf = k.half_to_f(wh);
        let one = k.f(1.0);
        let wf = k.fadd(wf, one);
        let n = k.fmul(v, inv);
        let o = k.fmul(n, wf);
        let b = k.f_to_half(o);
        k.st(hn, at, b);
    });
    // `y_cur` zeroed: the stream's quarter, this group's part of it.
    let zero = k.u(0);
    let q = k.u(h / hc / parts);
    let qs = k.u(h / hc);
    let from = k.imul(s, qs);
    let fp = k.imul(p, q);
    let from = k.iadd(from, fp);
    let lf = k.iadd(from, lid);
    let to = k.iadd(from, q);
    k.for_(lf, to, step, |k, i| k.st(y_cur, i, zero));
    done(format!("hc_pre_split_{hc}x{h}_r{lowrank}_p{parts}"), k, 7)
}

/// `u = silu(dn[..lowrank] / hc)`. Bindings `dn (16-bit), u (16-bit [lowrank])`; groups `ceil(lowrank / 256)`.
pub fn hc_act(hc: u32, lowrank: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(256, sg);
    let dn = k.buffer(0, Elem::U16);
    let u = k.buffer(1, Elem::U16);
    let i = k.global_id();
    let n = k.u(lowrank);
    let inside = k.ult(i, n);
    k.if_(inside, |k| {
        let d = k.ld(dn, i);
        let d = k.half_to_f(d);
        let inv = k.f(1.0 / hc as f32);
        let d = k.fmul(d, inv);
        let s = k.sigmoid(d);
        let o = k.fmul(d, s);
        let b = k.f_to_half(o);
        k.st(u, i, b);
    });
    done(format!("hc_act_{hc}_r{lowrank}"), k, 2)
}

/// The block's input: `xn[i] = Σ_s σ(up[s·h + i]) · hn[s·h + i] / hc`. Bindings `up (16-bit [hc][h]), hn (16-bit [hc][h]),
/// xn (16-bit [h])`; groups `ceil(h / 256)`.
pub fn hc_mix(hc: u32, h: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(256, sg);
    let up = k.buffer(0, Elem::U16);
    let hn = k.buffer(1, Elem::U16);
    let xn = k.buffer(2, Elem::U16);
    let i = k.global_id();
    let hc_n = k.u(h);
    let inside = k.ult(i, hc_n);
    k.if_(inside, |k| {
        let zero = k.f(0.0);
        let mut acc = zero;
        for s in 0..hc {
            let off = k.u(s * h);
            let at = k.iadd(off, i);
            let uh = k.ld(up, at);
            let uf = k.half_to_f(uh);
            let g = k.sigmoid(uf);
            let nh = k.ld(hn, at);
            let nf = k.half_to_f(nh);
            acc = k.fma(g, nf, acc);
        }
        let inv = k.f(1.0 / hc as f32);
        let o = k.fmul(acc, inv);
        let b = k.f_to_half(o);
        k.st(xn, i, b);
    });
    done(format!("hc_mix_{hc}x{h}"), k, 3)
}

/// The PLE layer on the streams, after the matvec `kv = [key_proj; value_proj] · e` (`hc·h` key rows, then `h` value rows):
/// per stream `s`, `kn = (1 + wk_s)·rms(kv_s)`, `qn = (1 + wq_s)·rms(hx_s)`, `g = kn·qn / √h`, `g = sign(g)·√max(|g|, 1e-6)`,
/// `gv = σ(g)·v`, `gvn = (1 + wc_s)·rms(gv)`, the depthwise conv of `taps` taps at dilation `dil` over each channel's `gvn`
/// (its last `(taps − 1)·dil` values in `state`, oldest first), `hx_s += gv + silu(conv)`.
/// Bindings `hx (f32 [hc][h]), kv (16-bit [(hc + 1)·h]), wk, wq, wc (16-bit [hc][h]), conv_w (16-bit [hc·h][taps]),
/// state (f32 [hc·h][(taps − 1)·dil])`; groups `hc`.
#[allow(clippy::too_many_arguments)]
pub fn ple_streams(hc: u32, h: u32, taps: u32, dil: u32, eps: f32, sg: u32) -> Emitted {
    let wg = 256;
    let hist = (taps - 1) * dil;
    let mut k = Kernel::new(wg, sg);
    let hx = k.buffer(0, Elem::F32);
    let kv = k.buffer(1, Elem::U16);
    let wk = k.buffer(2, Elem::U16);
    let wq = k.buffer(3, Elem::U16);
    let wc = k.buffer(4, Elem::U16);
    let cw = k.buffer(5, Elem::U16);
    let st = k.buffer(6, Elem::F32);
    let sc1 = k.shared(k.subgroups() + 1, true);
    let sc2 = k.shared(k.subgroups() + 1, true);
    let sc3 = k.shared(k.subgroups() + 1, true);
    let sc4 = k.shared(k.subgroups() + 1, true);
    let s = k.flat_group();
    let lid = k.local_id();
    let (hn_c, step) = (k.u(h), k.u(wg));
    let base = k.imul(s, hn_c);
    let vbase = k.u(hc * h);
    let zero_f = k.f(0.0);
    let inv_d = k.f(1.0 / h as f32);
    let e = k.f(eps);
    let one = k.f(1.0);
    // Pass 1: Σk², Σq².
    let akk = k.var_f32(zero_f);
    let aqq = k.var_f32(zero_f);
    k.for_(lid, hn_c, step, |k, i| {
        let at = k.iadd(base, i);
        let kh = k.ld(kv, at);
        let kf = k.half_to_f(kh);
        let q = k.ld(hx, at);
        let a = k.get(akk);
        let a = k.fma(kf, kf, a);
        k.set(akk, a);
        let b = k.get(aqq);
        let b = k.fma(q, q, b);
        k.set(aqq, b);
    });
    let a = k.get(akk);
    let skk = k.wg_reduce(a, sc1, false);
    let b = k.get(aqq);
    let sqq = k.wg_reduce(b, sc2, false);
    let inv_of = |k: &mut Kernel, ss| {
        let m = k.fmul(ss, inv_d);
        let m = k.fadd(m, e);
        let r = k.sqrt(m);
        k.fdiv(one, r)
    };
    let ik = inv_of(&mut k, skk);
    let iq = inv_of(&mut k, sqq);
    // Pass 2: Σ kn·qn.
    let adot = k.var_f32(zero_f);
    k.for_(lid, hn_c, step, |k, i| {
        let at = k.iadd(base, i);
        let kh = k.ld(kv, at);
        let kf = k.half_to_f(kh);
        let wkh = k.ld(wk, at);
        let wkf = k.half_to_f(wkh);
        let wkf = k.fadd(wkf, one);
        let kn = k.fmul(kf, ik);
        let kn = k.fmul(kn, wkf);
        let q = k.ld(hx, at);
        let wqh = k.ld(wq, at);
        let wqf = k.half_to_f(wqh);
        let wqf = k.fadd(wqf, one);
        let qn = k.fmul(q, iq);
        let qn = k.fmul(qn, wqf);
        let a = k.get(adot);
        let a = k.fma(kn, qn, a);
        k.set(adot, a);
    });
    let a = k.get(adot);
    let dot = k.wg_reduce(a, sc3, false);
    let inv_sqrt_h = k.f(1.0 / (h as f32).sqrt());
    let g = k.fmul(dot, inv_sqrt_h);
    let ag = k.fabs(g);
    let floor = k.f(1e-6);
    let ag = k.fmax(ag, floor);
    let rg = k.sqrt(ag);
    let neg = k.fneg(rg);
    let is_neg = k.fgt(zero_f, g);
    let pos = k.fgt(g, zero_f);
    // sign(0) = 0.
    let sgn = k.select_f(pos, rg, zero_f);
    let g = k.select_f(is_neg, neg, sgn);
    let gate = k.sigmoid(g);
    // Pass 3: Σ gv² (gv = σ(g)·v).
    let agv = k.var_f32(zero_f);
    k.for_(lid, hn_c, step, |k, i| {
        let vi = k.iadd(vbase, i);
        let vh = k.ld(kv, vi);
        let vf = k.half_to_f(vh);
        let gv = k.fmul(gate, vf);
        let a = k.get(agv);
        let a = k.fma(gv, gv, a);
        k.set(agv, a);
    });
    let a = k.get(agv);
    let sgv = k.wg_reduce(a, sc4, false);
    let igv = inv_of(&mut k, sgv);
    // Pass 4: the conv over each channel's history, the streams updated, the history shifted.
    let taps_c = k.u(taps);
    let hist_c = k.u(hist);
    k.for_(lid, hn_c, step, |k, i| {
        let at = k.iadd(base, i);
        let vi = k.iadd(vbase, i);
        let vh = k.ld(kv, vi);
        let vf = k.half_to_f(vh);
        let gv = k.fmul(gate, vf);
        let wch = k.ld(wc, at);
        let wcf = k.half_to_f(wch);
        let wcf = k.fadd(wcf, one);
        let gvn = k.fmul(gv, igv);
        let gvn = k.fmul(gvn, wcf);
        // Tap j (0..taps) reads the input `(taps − 1 − j)·dil` steps back: the current one for the last.
        let wbase = k.imul(at, taps_c);
        let sbase = k.imul(at, hist_c);
        let last = k.u(taps - 1);
        let wl = k.iadd(wbase, last);
        let wlh = k.ld(cw, wl);
        let wlf = k.half_to_f(wlh);
        let mut conv = k.fmul(wlf, gvn);
        for j in 0..taps - 1 {
            let back = (taps - 1 - j) * dil;
            let slot = k.u(hist - back);
            let si = k.iadd(sbase, slot);
            let xv = k.ld(st, si);
            let wj = k.u(j);
            let wi = k.iadd(wbase, wj);
            let wh = k.ld(cw, wi);
            let wf = k.half_to_f(wh);
            conv = k.fma(wf, xv, conv);
        }
        let sgm = k.sigmoid(conv);
        let act = k.fmul(conv, sgm);
        let x = k.ld(hx, at);
        let x = k.fadd(x, gv);
        let x = k.fadd(x, act);
        k.st(hx, at, x);
        for j in 0..hist - 1 {
            let from = k.u(j + 1);
            let fi = k.iadd(sbase, from);
            let v = k.ld(st, fi);
            let to = k.u(j);
            let ti = k.iadd(sbase, to);
            k.st(st, ti, v);
        }
        let lastslot = k.u(hist - 1);
        let li = k.iadd(sbase, lastslot);
        k.st(st, li, gvn);
    });
    done(format!("ple_streams_{hc}x{h}_t{taps}d{dil}"), k, 7)
}

/// [`hc_act`] over the rows of a block: row `r`'s `dn` at `r · dn_stride`, its `u` at `r · lowrank`. Groups
/// `rows · ceil(lowrank / 256)`.
pub fn hc_act_rows(hc: u32, lowrank: u32, dn_stride: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(256, sg);
    let dn = k.buffer(0, Elem::U16);
    let u = k.buffer(1, Elem::U16);
    let g = k.flat_group();
    let gpr = k.u(lowrank.div_ceil(256));
    let row = k.udiv(g, gpr);
    let part = k.umod(g, gpr);
    let wg = k.u(256);
    let from = k.imul(part, wg);
    let lid = k.local_id();
    let j = k.iadd(from, lid);
    let n = k.u(lowrank);
    let inside = k.ult(j, n);
    k.if_(inside, |k| {
        let st = k.u(dn_stride);
        let db = k.imul(row, st);
        let di = k.iadd(db, j);
        let d = k.ld(dn, di);
        let d = k.half_to_f(d);
        let inv = k.f(1.0 / hc as f32);
        let d = k.fmul(d, inv);
        let s = k.sigmoid(d);
        let o = k.fmul(d, s);
        let b = k.f_to_half(o);
        let ub = k.imul(row, n);
        let ui = k.iadd(ub, j);
        k.st(u, ui, b);
    });
    done(format!("hc_act_rows_{hc}_r{lowrank}_s{dn_stride}"), k, 2)
}

/// [`hc_mix`] over the rows of a block: `up` and `hn` `[rows][hc][h]`, `xn` `[rows][h]`. Groups `rows · ceil(h / 256)`.
pub fn hc_mix_rows(hc: u32, h: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(256, sg);
    let up = k.buffer(0, Elem::U16);
    let hn = k.buffer(1, Elem::U16);
    let xn = k.buffer(2, Elem::U16);
    let g = k.flat_group();
    let gpr = k.u(h.div_ceil(256));
    let row = k.udiv(g, gpr);
    let part = k.umod(g, gpr);
    let wg = k.u(256);
    let from = k.imul(part, wg);
    let lid = k.local_id();
    let i = k.iadd(from, lid);
    let hcn = k.u(h);
    let inside = k.ult(i, hcn);
    k.if_(inside, |k| {
        let rs = k.u(hc * h);
        let rb = k.imul(row, rs);
        let zero = k.f(0.0);
        let mut acc = zero;
        for s in 0..hc {
            let off = k.u(s * h);
            let at = k.iadd(off, i);
            let at = k.iadd(rb, at);
            let uh = k.ld(up, at);
            let uf = k.half_to_f(uh);
            let g = k.sigmoid(uf);
            let nh = k.ld(hn, at);
            let nf = k.half_to_f(nh);
            acc = k.fma(g, nf, acc);
        }
        let inv = k.f(1.0 / hc as f32);
        let o = k.fmul(acc, inv);
        let b = k.f_to_half(o);
        let xb = k.imul(row, hcn);
        let xi = k.iadd(xb, i);
        k.st(xn, xi, b);
    });
    done(format!("hc_mix_rows_{hc}x{h}"), k, 3)
}

/// The first half of [`ple_streams`] over the rows of a block, rows independent: per (row, stream) the gate and the conv's
/// input, `gv = σ(g)·v` and `gvn = (1 + wc_s)·rms(gv)` into f32 `[rows][hc][h]` buffers ([`ple_conv_rows`] does the rest).
/// The decode's passes and sums. Bindings `hx (f32 [rows][hc][h]), kv (16-bit [rows][(hc + 1)·h]), wk, wq, wc (16-bit
/// [hc][h]), gv, gvn (f32 [rows][hc][h])`; groups `rows · hc`.
pub fn ple_gate_rows(hc: u32, h: u32, eps: f32, sg: u32) -> Emitted {
    let wg = 256;
    let mut k = Kernel::new(wg, sg);
    let hx = k.buffer(0, Elem::F32);
    let kv = k.buffer(1, Elem::U16);
    let wk = k.buffer(2, Elem::U16);
    let wq = k.buffer(3, Elem::U16);
    let wc = k.buffer(4, Elem::U16);
    let gvb = k.buffer(5, Elem::F32);
    let gvnb = k.buffer(6, Elem::F32);
    let sc1 = k.shared(k.subgroups() + 1, true);
    let sc2 = k.shared(k.subgroups() + 1, true);
    let sc3 = k.shared(k.subgroups() + 1, true);
    let sc4 = k.shared(k.subgroups() + 1, true);
    let g = k.flat_group();
    let hcc = k.u(hc);
    let row = k.udiv(g, hcc);
    let s = k.umod(g, hcc);
    let lid = k.local_id();
    let (hn_c, step) = (k.u(h), k.u(wg));
    // `base`: the (row, stream) in `hx`, `gv`, `gvn`; `wb` the stream in the weights; `kb` the row's key of the stream, `vb`
    // the row's value.
    let base = k.imul(g, hn_c);
    let wb = k.imul(s, hn_c);
    let kvw = k.u((hc + 1) * h);
    let rkv = k.imul(row, kvw);
    let kb = k.iadd(rkv, wb);
    let vo = k.u(hc * h);
    let vb = k.iadd(rkv, vo);
    let zero_f = k.f(0.0);
    let inv_d = k.f(1.0 / h as f32);
    let e = k.f(eps);
    let one = k.f(1.0);
    let akk = k.var_f32(zero_f);
    let aqq = k.var_f32(zero_f);
    k.for_(lid, hn_c, step, |k, i| {
        let at = k.iadd(base, i);
        let ki = k.iadd(kb, i);
        let kh = k.ld(kv, ki);
        let kf = k.half_to_f(kh);
        let q = k.ld(hx, at);
        let a = k.get(akk);
        let a = k.fma(kf, kf, a);
        k.set(akk, a);
        let b = k.get(aqq);
        let b = k.fma(q, q, b);
        k.set(aqq, b);
    });
    let a = k.get(akk);
    let skk = k.wg_reduce(a, sc1, false);
    let b = k.get(aqq);
    let sqq = k.wg_reduce(b, sc2, false);
    let inv_of = |k: &mut Kernel, ss| {
        let m = k.fmul(ss, inv_d);
        let m = k.fadd(m, e);
        let r = k.sqrt(m);
        k.fdiv(one, r)
    };
    let ik = inv_of(&mut k, skk);
    let iq = inv_of(&mut k, sqq);
    let adot = k.var_f32(zero_f);
    k.for_(lid, hn_c, step, |k, i| {
        let at = k.iadd(base, i);
        let wi = k.iadd(wb, i);
        let ki = k.iadd(kb, i);
        let kh = k.ld(kv, ki);
        let kf = k.half_to_f(kh);
        let wkh = k.ld(wk, wi);
        let wkf = k.half_to_f(wkh);
        let wkf = k.fadd(wkf, one);
        let kn = k.fmul(kf, ik);
        let kn = k.fmul(kn, wkf);
        let q = k.ld(hx, at);
        let wqh = k.ld(wq, wi);
        let wqf = k.half_to_f(wqh);
        let wqf = k.fadd(wqf, one);
        let qn = k.fmul(q, iq);
        let qn = k.fmul(qn, wqf);
        let a = k.get(adot);
        let a = k.fma(kn, qn, a);
        k.set(adot, a);
    });
    let a = k.get(adot);
    let dot = k.wg_reduce(a, sc3, false);
    let inv_sqrt_h = k.f(1.0 / (h as f32).sqrt());
    let gg = k.fmul(dot, inv_sqrt_h);
    let ag = k.fabs(gg);
    let floor = k.f(1e-6);
    let ag = k.fmax(ag, floor);
    let rg = k.sqrt(ag);
    let neg = k.fneg(rg);
    let is_neg = k.fgt(zero_f, gg);
    let pos = k.fgt(gg, zero_f);
    let sgn = k.select_f(pos, rg, zero_f);
    let gg = k.select_f(is_neg, neg, sgn);
    let gate = k.sigmoid(gg);
    let agv = k.var_f32(zero_f);
    k.for_(lid, hn_c, step, |k, i| {
        let vi = k.iadd(vb, i);
        let vh = k.ld(kv, vi);
        let vf = k.half_to_f(vh);
        let gv = k.fmul(gate, vf);
        let a = k.get(agv);
        let a = k.fma(gv, gv, a);
        k.set(agv, a);
    });
    let a = k.get(agv);
    let sgv = k.wg_reduce(a, sc4, false);
    let igv = inv_of(&mut k, sgv);
    k.for_(lid, hn_c, step, |k, i| {
        let at = k.iadd(base, i);
        let wi = k.iadd(wb, i);
        let vi = k.iadd(vb, i);
        let vh = k.ld(kv, vi);
        let vf = k.half_to_f(vh);
        let gv = k.fmul(gate, vf);
        let wch = k.ld(wc, wi);
        let wcf = k.half_to_f(wch);
        let wcf = k.fadd(wcf, one);
        let gvn = k.fmul(gv, igv);
        let gvn = k.fmul(gvn, wcf);
        k.st(gvb, at, gv);
        k.st(gvnb, at, gvn);
    });
    done(format!("ple_gate_rows_{hc}x{h}"), k, 7)
}

/// The second half of [`ple_streams`] over the rows of a block, in order: per channel `c` of `hc·h`, the dilated conv of each
/// row's `gvn` over the rows before it in the block or, before the block, the history `state` (its last `(taps − 1)·dil`
/// values, oldest first), `hx += gv + silu(conv)`; then the history moved past the block (the decode's after as many tokens).
/// The decode's products in the decode's order. Bindings `state (u32, the rows), hx (f32 [rows][hc·h]), gv, gvn (f32
/// [rows][hc·h]), conv_w (16-bit [hc·h][taps]), hist (f32 [hc·h][(taps − 1)·dil])`; groups `hc·h / 256`.
pub fn ple_conv_rows(hc: u32, h: u32, taps: u32, dil: u32, sg: u32) -> Emitted {
    let hist = (taps - 1) * dil;
    let mut k = Kernel::new(256, sg);
    let state = k.buffer(0, Elem::U32);
    let hx = k.buffer(1, Elem::F32);
    let gvb = k.buffer(2, Elem::F32);
    let gvnb = k.buffer(3, Elem::F32);
    let cw = k.buffer(4, Elem::U16);
    let st = k.buffer(5, Elem::F32);
    let ri = k.u(super::types::STATE_ROWS);
    let m = k.ld(state, ri);
    let c = k.global_id();
    let ch = k.u(hc * h);
    let inside = k.ult(c, ch);
    k.if_(inside, |k| {
        let taps_c = k.u(taps);
        let hist_c = k.u(hist);
        let wbase = k.imul(c, taps_c);
        let sbase = k.imul(c, hist_c);
        let mut ws = Vec::new();
        for j in 0..taps {
            let jc = k.u(j);
            let wi = k.iadd(wbase, jc);
            let wh = k.ld(cw, wi);
            ws.push(k.half_to_f(wh));
        }
        let zero = k.u(0);
        let one = k.u(1);
        k.for_(zero, m, one, |k, r| {
            let rr = k.imul(r, ch);
            let at = k.iadd(rr, c);
            let gvn = k.ld(gvnb, at);
            let mut conv = k.fmul(ws[taps as usize - 1], gvn);
            for j in 0..taps - 1 {
                let back = (taps - 1 - j) * dil;
                let bc = k.u(back);
                // Row `r − back` of the block, or slot `hist − back + r` of the history.
                let before = k.ult(r, bc);
                let xv = k.var_f32(gvn);
                k.if_else(
                    before,
                    |k| {
                        let hb = k.u(hist - back);
                        let slot = k.iadd(hb, r);
                        let si = k.iadd(sbase, slot);
                        let v = k.ld(st, si);
                        k.set(xv, v);
                    },
                    |k| {
                        let pr = k.isub(r, bc);
                        let pb = k.imul(pr, ch);
                        let pi = k.iadd(pb, c);
                        let v = k.ld(gvnb, pi);
                        k.set(xv, v);
                    },
                );
                let xv = k.get(xv);
                conv = k.fma(ws[j as usize], xv, conv);
            }
            let sgm = k.sigmoid(conv);
            let act = k.fmul(conv, sgm);
            let gv = k.ld(gvb, at);
            let x = k.ld(hx, at);
            let x = k.fadd(x, gv);
            let x = k.fadd(x, act);
            k.st(hx, at, x);
        });
        // The history after the block: slot `j` is `hist − j` rows before the end, row `m − hist + j` of the block, or, when
        // the block is shorter, the old slot `j + m` (read before slot `j + m` is written: ascending `j`).
        for j in 0..hist {
            let jc = k.u(j);
            let hb = k.u(hist - j);
            let in_block = k.ult(hb, m);
            let in_block = {
                let eq = k.ieq(hb, m);
                k.lor(in_block, eq)
            };
            let z0 = k.f(0.0);
            let v = k.var_f32(z0);
            k.if_else(
                in_block,
                |k| {
                    let r = k.isub(m, hb);
                    let rb = k.imul(r, ch);
                    let pi = k.iadd(rb, c);
                    let x = k.ld(gvnb, pi);
                    k.set(v, x);
                },
                |k| {
                    let from = k.iadd(jc, m);
                    let si = k.iadd(sbase, from);
                    let x = k.ld(st, si);
                    k.set(v, x);
                },
            );
            let to = k.iadd(sbase, jc);
            let x = k.get(v);
            k.st(st, to, x);
        }
    });
    done(format!("ple_conv_rows_{hc}x{h}_t{taps}d{dil}"), k, 6)
}
