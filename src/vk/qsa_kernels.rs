//! Qwen4's QSA indexer (`Qwen4MoeTextQSAIndexer`, transformers' `modeling_qwen4_moe.py`; herbert-jit-q4's `qsa.rs` and
//! `bench/qwen4/QSA.md`): past `budget + compress − 1` positions an attention layer sees only the `budget / compress` groups of
//! `compress` positions its indexer scores best, and the incomplete group of the current position.
//!
//! Per attention layer, on the layer's input `xn`: `qk = index_qk_proj · xn` (`nq` query heads of `hd`, then one key of
//! `hd`). Each query head `(1 + w_q)·rms`, then the RoPE of its position on the first `rotary` dims (the attention's tables,
//! pairs `(i, i + rotary/2)`). The raw keys of a group of `compress` positions are averaged (`((k0 + k1) + k2) + k3`, × 1/4,
//! rounded to the engine's 16-bit format as transformers' `.to(k.dtype)`), `(1 + w_k)·rms`, the RoPE of the group's first
//! position: the group's compressed key. Score of a complete group `g < (p + 1)/compress`: `Σ_h relu(q_h · k_g) / √hd`. The
//! `budget/compress` best groups are kept, at equal scores the lowest first, then the incomplete group's positions.
//!
//! Numerical contract: f32 sums (no f64 on Xe2: no bit identity with the CPU's f64 norms), 16-bit roundings where the
//! reference rounds to its dtype.

use super::kernels::done;
use super::types::{Emitted, STATE_ROWS};
use crate::spv::{Elem, Kernel};

/// The geometry: `nq` query heads and one key of `hd`, `compress` positions a group, `rotary` dims rotated, the `budget`.
#[derive(Clone, Copy, Debug)]
pub struct QsaShape {
    pub nq: u32,
    pub hd: u32,
    pub compress: u32,
    pub budget: u32,
    pub rotary: u32,
    pub eps: f32,
}

impl QsaShape {
    /// Values a row of `qk` holds.
    pub fn qk_width(&self) -> u32 {
        (self.nq + 1) * self.hd
    }
    /// Groups kept.
    pub fn kept(&self) -> u32 {
        self.budget / self.compress
    }
    /// Positions an attention sees at most: the kept groups, then the incomplete one.
    pub fn seen(&self) -> u32 {
        self.budget + self.compress - 1
    }
}

const WG: u32 = 256;

/// `(1 + w)·rms(x)` of the workgroup's `hd` lanes (lane `d` holds `x_d`), rounded to 16 bits, then the RoPE of position `p`
/// on the first `rotary` lanes (`cos`/`sin` 16-bit `[positions][rotary/2]`), rounded again; `row` a shared array of `hd` f32.
#[allow(clippy::too_many_arguments)]
fn norm_rope(k: &mut Kernel, x: u32, w: crate::spv::Buf, cos: crate::spv::Buf, sin: crate::spv::Buf, p: u32, lid: u32, row: crate::spv::Shared, scratch: crate::spv::Shared, s: QsaShape) -> u32 {
    let x2 = k.fmul(x, x);
    let ss = k.wg_reduce(x2, scratch, false);
    let inv_d = k.f(1.0 / s.hd as f32);
    let e = k.f(s.eps);
    let m = k.fmul(ss, inv_d);
    let m = k.fadd(m, e);
    let r = k.sqrt(m);
    let one = k.f(1.0);
    let inv = k.fdiv(one, r);
    let wh = k.ld(w, lid);
    let wf = k.half_to_f(wh);
    let wf = k.fadd(wf, one);
    let n = k.fmul(x, inv);
    let y = k.fmul(n, wf);
    let y = k.round_half(y);
    k.sst(row, lid, y);
    k.barrier();
    let half = s.rotary / 2;
    let rot = k.u(s.rotary);
    let hc = k.u(half);
    let in_rot = k.ult(lid, rot);
    let out = k.var_f32(y);
    k.if_(in_rot, |k| {
        let first = k.ult(lid, hc);
        let j_hi = k.isub(lid, hc);
        let j = k.select_u(first, lid, j_hi);
        let ph = k.imul(p, hc);
        let t = k.iadd(ph, j);
        let ch = k.ld(cos, t);
        let sh = k.ld(sin, t);
        let c = k.half_to_f(ch);
        let sn = k.half_to_f(sh);
        let a = k.sld(row, j);
        let jb = k.iadd(j, hc);
        let b = k.sld(row, jb);
        let ac = k.fmul(a, c);
        let bs = k.fmul(b, sn);
        let lo = k.fsub(ac, bs);
        let as_ = k.fmul(a, sn);
        let bc = k.fmul(b, c);
        let hi = k.fadd(as_, bc);
        let r = k.select_f(first, lo, hi);
        k.set(out, r);
    });
    let o = k.get(out);
    // The row is read again by the next use of `row`.
    k.barrier();
    k.round_half(o)
}

/// The compressed keys of the groups that complete within the block (`m` rows from `state[STATE_ROWS]`, first position
/// `state[1]`): group `g` completes at position `compress·g + compress − 1`; its raw keys are the block's rows (`qk`, 16-bit
/// `[m][qk_width]`, the key after the `nq` query heads) or, for positions before the block, `tail` (f32 `[compress][hd]`, slot
/// `position mod compress`). Bindings `state, qk, k_norm (16-bit [hd]), cos, sin, tail, ck (f32 [groups][hd])`; groups
/// `m / compress + 1` (one per group that may complete), `hd` invocations each.
pub fn qsa_keys(s: QsaShape, sg: u32) -> Emitted {
    let hd = s.hd;
    let mut k = Kernel::new(hd, sg);
    let state = k.buffer(0, Elem::U32);
    let qk = k.buffer(1, Elem::U16);
    let kw = k.buffer(2, Elem::U16);
    let cos = k.buffer(3, Elem::U16);
    let sin = k.buffer(4, Elem::U16);
    let tail = k.buffer(5, Elem::F32);
    let ck = k.buffer(6, Elem::F32);
    let scratch = k.shared(k.subgroups() + 1, true);
    let row = k.shared(hd, true);
    let lid = k.local_id();
    let i = k.flat_group();
    let one = k.u(1);
    let p0 = k.ld(state, one);
    let ri = k.u(STATE_ROWS);
    let m = k.ld(state, ri);
    let cc = k.u(s.compress);
    let g0 = k.udiv(p0, cc);
    let end = k.iadd(p0, m);
    let g1 = k.udiv(end, cc);
    let ng = k.isub(g1, g0);
    let inside = k.ult(i, ng);
    let (t1, f0) = (k.u(1), k.u(0));
    let keep = k.select_u(inside, t1, f0);
    let gone = k.ieq(keep, f0);
    k.return_if(gone);
    let g = k.iadd(g0, i);
    let first = k.imul(g, cc);
    let qw = k.u(s.qk_width());
    let koff = k.u(s.nq * hd);
    let hdc = k.u(hd);
    let mut acc: Option<u32> = None;
    for j in 0..s.compress {
        let jc = k.u(j);
        let q = k.iadd(first, jc);
        let before = k.ult(q, p0);
        let z0 = k.f(0.0);
        let v = k.var_f32(z0);
        k.if_else(
            before,
            |k| {
                let slot = k.umod(q, cc);
                let at = k.imul(slot, hdc);
                let at = k.iadd(at, lid);
                let x = k.ld(tail, at);
                k.set(v, x);
            },
            |k| {
                let r = k.isub(q, p0);
                let at = k.imul(r, qw);
                let at = k.iadd(at, koff);
                let at = k.iadd(at, lid);
                let h = k.ld(qk, at);
                let x = k.half_to_f(h);
                k.set(v, x);
            },
        );
        let x = k.get(v);
        acc = Some(match acc {
            None => x,
            Some(a) => k.fadd(a, x),
        });
    }
    let quarter = k.f(1.0 / s.compress as f32);
    let mean = k.fmul(acc.expect("compress ≥ 1"), quarter);
    let mean = k.round_half(mean);
    let y = norm_rope(&mut k, mean, kw, cos, sin, first, lid, row, scratch, s);
    let at = k.imul(g, hdc);
    let at = k.iadd(at, lid);
    k.st(ck, at, y);
    done(format!("qsa_keys_q{}d{}c{}r{}", s.nq, hd, s.compress, s.rotary), k, 7)
}

/// The raw keys of the block's rows past its last complete group into `tail` (slot `position mod compress`), after
/// [`qsa_keys`] read the slots it needed. Bindings `state, qk, tail`; one group of `hd` invocations.
pub fn qsa_tail(s: QsaShape, sg: u32) -> Emitted {
    let hd = s.hd;
    let mut k = Kernel::new(hd, sg);
    let state = k.buffer(0, Elem::U32);
    let qk = k.buffer(1, Elem::U16);
    let tail = k.buffer(2, Elem::F32);
    let lid = k.local_id();
    let one = k.u(1);
    let p0 = k.ld(state, one);
    let ri = k.u(STATE_ROWS);
    let m = k.ld(state, ri);
    let cc = k.u(s.compress);
    let end = k.iadd(p0, m);
    let gend = k.udiv(end, cc);
    let from = k.imul(gend, cc);
    // The rows from max(p0, from) to end.
    let lt = k.ult(from, p0);
    let start = k.select_u(lt, p0, from);
    let qw = k.u(s.qk_width());
    let koff = k.u(s.nq * hd);
    let hdc = k.u(hd);
    k.for_(start, end, one, |k, q| {
        let r = k.isub(q, p0);
        let at = k.imul(r, qw);
        let at = k.iadd(at, koff);
        let at = k.iadd(at, lid);
        let h = k.ld(qk, at);
        let x = k.half_to_f(h);
        let slot = k.umod(q, cc);
        let o = k.imul(slot, hdc);
        let o = k.iadd(o, lid);
        k.st(tail, o, x);
    });
    done(format!("qsa_tail_q{}d{}c{}", s.nq, hd, s.compress), k, 3)
}

/// The query heads of the decode's row (row 0 of `qk`, position `state[1]`): `(1 + w_q)·rms`, RoPE, into `iq` (f32
/// `[nq][hd]`). Bindings `state, qk, q_norm, cos, sin, iq`; groups `nq`, `hd` invocations each.
///
/// `batch`: the rows of a block, each with its state (`state` `[rows][4]`, [`qsa_rows_state`]): groups `rows · nq`, row `g / nq`
/// reading row `g / nq` of `qk` and writing `iq` `[rows][nq][hd]`.
pub fn qsa_query(s: QsaShape, sg: u32, batch: bool) -> Emitted {
    let hd = s.hd;
    let mut k = Kernel::new(hd, sg);
    let state = k.buffer(0, Elem::U32);
    let qk = k.buffer(1, Elem::U16);
    let qw = k.buffer(2, Elem::U16);
    let cos = k.buffer(3, Elem::U16);
    let sin = k.buffer(4, Elem::U16);
    let iq = k.buffer(5, Elem::F32);
    let scratch = k.shared(k.subgroups() + 1, true);
    let row = k.shared(hd, true);
    let lid = k.local_id();
    let g = k.flat_group();
    let nqc = k.u(s.nq);
    let (rw, h) = if batch { (k.udiv(g, nqc), k.umod(g, nqc)) } else { (k.u(0), g) };
    let four = k.u(4);
    let one = k.u(1);
    let sa = k.imul(rw, four);
    let sa = k.iadd(sa, one);
    let p = k.ld(state, sa);
    let hdc = k.u(hd);
    let iwc = k.u(s.qk_width());
    let src = k.imul(rw, iwc);
    let ho = k.imul(h, hdc);
    let src = k.iadd(src, ho);
    let src = k.iadd(src, lid);
    let x = k.ld(qk, src);
    let x = k.half_to_f(x);
    let y = norm_rope(&mut k, x, qw, cos, sin, p, lid, row, scratch, s);
    let nqhd = k.u(s.nq * hd);
    let dst = k.imul(rw, nqhd);
    let dst = k.iadd(dst, ho);
    let dst = k.iadd(dst, lid);
    k.st(iq, dst, y);
    done(format!("qsa_query_q{}d{}r{}{}", s.nq, hd, s.rotary, if batch { "_b" } else { "" }), k, 6)
}

/// The scores of the complete groups `g < (state[1] + 1) / compress`: `Σ_h relu(iq_h · ck_g) / √hd` (relu by a select: never
/// −0, the scores' bits then order as the values). Bindings `state, iq, ck, scores (f32)`; groups `ceil(groups / 256)` for the
/// most groups the capacity holds.
///
/// `batch` (`gmax` the groups a row's scores hold): groups `rows · ceil(gmax / 256)`, row `g / ceil(gmax / 256)`, its state,
/// query heads and scores (`[rows][gmax]`).
pub fn qsa_score(s: QsaShape, sg: u32, batch: Option<u32>) -> Emitted {
    let hd = s.hd;
    let mut k = Kernel::new(WG, sg);
    let state = k.buffer(0, Elem::U32);
    let iq = k.buffer(1, Elem::F32);
    let ck = k.buffer(2, Elem::F32);
    let sc = k.buffer(3, Elem::F32);
    let qs = k.shared(s.nq * hd, true);
    let lid = k.local_id();
    let fg = k.flat_group();
    let (rw, g) = match batch {
        Some(gmax) => {
            let per = k.u(gmax.div_ceil(WG));
            let rw = k.udiv(fg, per);
            let gi = k.umod(fg, per);
            let wgc = k.u(WG);
            let g = k.imul(gi, wgc);
            (rw, k.iadd(g, lid))
        }
        None => (k.u(0), k.global_id()),
    };
    let n = k.u(s.nq * hd);
    let qbase = k.imul(rw, n);
    let wgc = k.u(WG);
    k.for_(lid, n, wgc, |k, i| {
        let at = k.iadd(qbase, i);
        let v = k.ld(iq, at);
        k.sst(qs, i, v);
    });
    k.barrier();
    let one = k.u(1);
    let four = k.u(4);
    let sa = k.imul(rw, four);
    let sa = k.iadd(sa, one);
    let p = k.ld(state, sa);
    let gm = k.u(batch.unwrap_or(0));
    let sbase = k.imul(rw, gm);
    let p1 = k.iadd(p, one);
    let cc = k.u(s.compress);
    let groups = k.udiv(p1, cc);
    let inside = k.ult(g, groups);
    k.if_(inside, |k| {
        let hdc = k.u(hd);
        let base = k.imul(g, hdc);
        let zero = k.f(0.0);
        let mut total = zero;
        for h in 0..s.nq {
            let acc = k.var_f32(zero);
            let z = k.u(0);
            let one = k.u(1);
            k.for_(z, hdc, one, |k, d| {
                let at = k.iadd(base, d);
                let kv = k.ld(ck, at);
                let qo = k.u(h * hd);
                let qi = k.iadd(qo, d);
                let qv = k.sld(qs, qi);
                let a = k.get(acc);
                let a = k.fma(qv, kv, a);
                k.set(acc, a);
            });
            let a = k.get(acc);
            let pos = k.fgt(a, zero);
            let r = k.select_f(pos, a, zero);
            total = k.fadd(total, r);
        }
        let inv = k.f(1.0 / (hd as f32).sqrt());
        let v = k.fmul(total, inv);
        let at = k.iadd(sbase, g);
        k.st(sc, at, v);
    });
    done(format!("qsa_score_q{}d{}c{}{}", s.nq, hd, s.compress, batch.map_or(String::new(), |g| format!("_b{g}"))), k, 4)
}

/// The positions the attention sees (`sel`, u32, increasing) and `state_g` (the state with `[1] = count − 1`), from the
/// scores of the complete groups: while they number at most `kept`, every position up to `state[1]`; past it, the `kept` best
/// groups (the threshold's bits found by bisection, 31 counting passes; at the threshold the lowest groups first, by one
/// invocation in order), then the incomplete group. Bindings `state, scores, sel, state_g`; one group of 1 024 invocations.
///
/// `batch` (`gmax` as [`qsa_score`]'s): groups `rows`, row `g` its state, scores row, positions `[rows][seen + 16]` and
/// `state_g` `[rows][4]`.
pub fn qsa_select(s: QsaShape, sg: u32, batch: Option<u32>) -> Emitted {
    select_radix(s, sg, batch, false)
}

/// Alternate nibble search for 32- and 64-lane waves. The caller checks
/// that a subgroup's strided share fits in each packed 16-bit counter.
pub(super) fn select_radix(s: QsaShape, sg: u32, batch: Option<u32>, packed: bool) -> Emitted {
    assert!(!packed || matches!(sg, 32 | 64));
    let wg = 1024u32;
    let mut k = Kernel::new(wg, sg);
    let state = k.buffer(0, Elem::U32);
    let sc = k.buffer(1, Elem::F32);
    let sel = k.buffer(2, Elem::U32);
    let sg_out = k.buffer(3, Elem::U32);
    let scratch = k.shared(k.subgroups() + 1, true);
    let kept_sh = k.shared(s.kept(), false);
    let scan_sh = k.shared(k.subgroups() + 1, false);
    let cand_sh = k.shared((if packed { 8 } else { 16 }) * k.subgroups() + 16, !packed);
    let lid = k.local_id();
    let one = k.u(1);
    let zero_u = k.u(0);
    let rw = if batch.is_some() { k.flat_group() } else { k.u(0) };
    let four = k.u(4);
    let s0 = k.imul(rw, four);
    let s1 = k.iadd(s0, one);
    let p = k.ld(state, s1);
    let gm = k.u(batch.unwrap_or(0));
    let sbase = k.imul(rw, gm);
    let seen16 = k.u(s.seen() + 16);
    let selbase = k.imul(rw, seen16);
    let p1 = k.iadd(p, one);
    let cc = k.u(s.compress);
    let groups = k.udiv(p1, cc);
    let kept = k.u(s.kept());
    let wgc = k.u(wg);
    let zero_f = k.f(0.0);
    // Counts of the scores at or above `t` (bits), summed in f32 (exact below 2^24).
    let count_ge = |k: &mut Kernel, t: u32| -> u32 {
        let c = k.var_f32(zero_f);
        k.for_(lid, groups, wgc, |k, g| {
            let ga = k.iadd(sbase, g);
            let v = k.ld(sc, ga);
            let b = k.f_to_bits(v);
            let ge = k.ult(b, t);
            let one_f = k.f(1.0);
            let add = k.select_f(ge, zero_f, one_f);
            let a = k.get(c);
            let a = k.fadd(a, add);
            k.set(c, a);
        });
        let a = k.get(c);
        k.wg_reduce(a, scratch, false)
    };
    let ans = k.var_u32(zero_u);
    let is_sparse = k.ult(kept, groups);
    k.if_(is_sparse, |k| {
        let kept_f = k.f(s.kept() as f32);
        // The threshold's bits four at a time (8 passes): the counts at the 15 candidates of the next nibble together, each
        // summed over the subgroup in registers, then over the subgroups by one invocation per candidate.
        let nsg = k.subgroups();
        let sgid = k.subgroup_id();
        let lane = k.lane();
        if packed {
            // Packed unsigned comparisons. Both halves are reduced within
            // a wave, then split BEFORE summing across waves.
            let eight = k.u(8);
            let sixteen = k.u(16);
            let mask = k.u(65535);
            let high = k.u(65536);
            let fifteen = k.u(15);
            let last = k.u(28);
            let votes = k.u(8 * nsg);
            let waves = k.u(nsg);
            let two = k.u(2);
            let first = k.ieq(lane, zero_u);
            k.for_(zero_u, eight, one, |k, pass| {
                let step = k.imul(pass, four);
                let shift = k.isub(last, step);
                let a = k.get(ans);
                let prefix = k.shr(a, shift);
                let cands: Vec<_> = (1..=15).map(|j| {
                    let ix = k.u(j);
                    k.or(prefix, ix)
                }).collect();
                let sums: Vec<_> = (0..8).map(|_| k.var_u32(zero_u)).collect();
                k.for_(lid, groups, wgc, |k, g| {
                    let at = k.iadd(sbase, g);
                    let x = k.ld(sc, at);
                    let x = k.f_to_bits(x);
                    let x = k.shr(x, shift);
                    for (j, &acc) in sums.iter().enumerate() {
                        let lo = k.ult(x, cands[2*j]);
                        let mut add = k.select_u(lo, zero_u, one);
                        if j < 7 {
                            let hi = k.ult(x, cands[2*j+1]);
                            let hi = k.select_u(hi, zero_u, high);
                            add = k.or(add, hi);
                        }
                        let v = k.get(acc);
                        let v = k.iadd(v, add);
                        k.set(acc, v);
                    }
                });
                for (j, &acc) in sums.iter().enumerate() {
                    let v = k.get(acc);
                    let v = k.sg_sum_u32(v, false);
                    let col = k.u(j as u32 * nsg);
                    let at = k.iadd(col, sgid);
                    k.if_(first, |k| k.sst(cand_sh, at, v));
                }
                k.barrier();
                // One wave per candidate. Extra lanes and waves cast zero.
                let mine = k.ult(sgid, fifteen);
                k.if_(mine, |k| {
                    let pair = k.udiv(sgid, two);
                    let base = k.imul(pair, waves);
                    let col = k.umod(lane, waves);
                    let at = k.iadd(base, col);
                    let v = k.sld(cand_sh, at);
                    let odd = k.and(sgid, one);
                    let offset = k.imul(odd, sixteen);
                    let v = k.shr(v, offset);
                    let v = k.and(v, mask);
                    let valid = k.ult(lane, waves);
                    let v = k.select_u(valid, v, zero_u);
                    let total = k.sg_sum_u32(v, false);
                    let below = k.ult(total, kept);
                    let vote = k.select_u(below, zero_u, one);
                    let at = k.iadd(votes, sgid);
                    k.if_(first, |k| k.sst(cand_sh, at, vote));
                });
                k.barrier();
                let valid = k.ult(lane, fifteen);
                let i = k.select_u(valid, lane, zero_u);
                let at = k.iadd(votes, i);
                let v = k.sld(cand_sh, at);
                let v = k.select_u(valid, v, zero_u);
                // Candidate counts are monotonic. The number of successes
                // is the digit of the largest passing candidate.
                let digit = k.sg_sum_u32(v, false);
                let bits = k.shl(digit, shift);
                let next = k.or(a, bits);
                k.set(ans, next);
                // The next pass writes a disjoint region until the first
                // barrier. The last pass also uses disjoint scan storage.
            });
        } else {
            for shift in (0..8u32).rev().map(|i| 4 * i) {
                let a = k.get(ans);
                let cands: Vec<u32> = (1..16u32).map(|j| {
                    let jc = k.u(j << shift);
                    k.or(a, jc)
                }).collect();
                let cnt: Vec<_> = (0..15).map(|_| k.var_f32(zero_f)).collect();
                k.for_(lid, groups, wgc, |k, g| {
                    let ga = k.iadd(sbase, g);
                    let v = k.ld(sc, ga);
                    let b = k.f_to_bits(v);
                    let one_f = k.f(1.0);
                    for j in 0..15 {
                        let below = k.ult(b, cands[j]);
                        let add = k.select_f(below, zero_f, one_f);
                        let c = k.get(cnt[j]);
                        let c = k.fadd(c, add);
                        k.set(cnt[j], c);
                    }
                });
                let first_lane = k.ieq(lane, zero_u);
                for j in 0..15u32 {
                    let c = k.get(cnt[j as usize]);
                    let r = k.sg_fadd(c);
                    let at = k.u(j * nsg);
                    let at = k.iadd(at, sgid);
                    k.if_(first_lane, |k| k.sst(cand_sh, at, r));
                }
                k.barrier();
                let fifteen = k.u(15);
                let mine = k.ult(lid, fifteen);
                k.if_(mine, |k| {
                    let acc = k.var_f32(zero_f);
                    let nc = k.u(nsg);
                    let one = k.u(1);
                    let base = k.imul(lid, nc);
                    k.for_(zero_u, nc, one, |k, q| {
                        let at = k.iadd(base, q);
                        let x = k.sld(cand_sh, at);
                        let y = k.get(acc);
                        let y = k.fadd(y, x);
                        k.set(acc, y);
                    });
                    let y = k.get(acc);
                    let at = k.u(15 * nsg);
                    let at = k.iadd(at, lid);
                    k.sst(cand_sh, at, y);
                });
                k.barrier();
                // The largest candidate whose count reaches `kept` (the counts fall as the candidates grow).
                let mut na = a;
                for j in 0..15u32 {
                    let at = k.u(15 * nsg + j);
                    let c = k.sld(cand_sh, at);
                    let enough = k.fgt(c, kept_f);
                    let eq = k.feq(c, kept_f);
                    let ok = k.lor(enough, eq);
                    na = k.select_u(ok, cands[j as usize], na);
                }
                k.set(ans, na);
                k.barrier();
            }
        }
        // The kept groups in order: above the threshold, then at it while room remains (the lowest first), by chunks of the
        // workgroup's width, each lane's place an exclusive prefix count over the chunk.
        let t = k.get(ans);
        let t1 = k.iadd(t, one);
        let above = count_ge(k, t1);
        let above_u = k.f2u(above);
        let need_eq = k.isub(kept, above_u);
        let eq_base = k.var_u32(zero_u);
        let kept_base = k.var_u32(zero_u);
        k.for_(zero_u, groups, wgc, |k, c0| {
            let g = k.iadd(c0, lid);
            let valid = k.ult(g, groups);
            let gs = k.select_u(valid, g, zero_u);
            let ga = k.iadd(sbase, gs);
            let v = k.ld(sc, ga);
            let b = k.f_to_bits(v);
            let gt = k.ult(t, b);
            let gt = k.land(valid, gt);
            let at_t = k.ieq(b, t);
            let at_t = k.land(valid, at_t);
            let one = k.u(1);
            let eq_u = k.select_u(at_t, one, zero_u);
            let (eq_ex, eq_tot) = wg_excl_scan(k, eq_u, scan_sh);
            let eb = k.get(eq_base);
            let eq_rank = k.iadd(eb, eq_ex);
            let room = k.ult(eq_rank, need_eq);
            let take_eq = k.land(at_t, room);
            let take = k.lor(gt, take_eq);
            let take_u = k.select_u(take, one, zero_u);
            let (tk_ex, tk_tot) = wg_excl_scan(k, take_u, scan_sh);
            let kb = k.get(kept_base);
            let idx = k.iadd(kb, tk_ex);
            k.if_(take, |k| k.sst(kept_sh, idx, g));
            let eb2 = k.iadd(eb, eq_tot);
            k.set(eq_base, eb2);
            let kb2 = k.iadd(kb, tk_tot);
            k.set(kept_base, kb2);
        });
        k.barrier();
    });
    // The positions: sparse, the kept groups' then the incomplete group's; dense, 0..=p.
    let last_full = k.imul(groups, cc);
    let tail_n = k.isub(p1, last_full);
    let kept_pos = k.imul(kept, cc);
    let sparse_count = k.iadd(kept_pos, tail_n);
    let count = k.select_u(is_sparse, sparse_count, p1);
    k.for_(lid, count, wgc, |k, i| {
        let in_kept = k.ult(i, kept_pos);
        let kp = k.land(is_sparse, in_kept);
        let v = k.var_u32(i);
        k.if_(is_sparse, |k| {
            k.if_else(
                kp,
                |k| {
                    let gi = k.udiv(i, cc);
                    let j = k.umod(i, cc);
                    let g = k.sld(kept_sh, gi);
                    let q = k.imul(g, cc);
                    let q = k.iadd(q, j);
                    k.set(v, q);
                },
                |k| {
                    let r = k.isub(i, kept_pos);
                    let q = k.iadd(last_full, r);
                    k.set(v, q);
                },
            );
        });
        let q = k.get(v);
        let at = k.iadd(selbase, i);
        k.st(sel, at, q);
    });
    let first = k.ieq(lid, zero_u);
    k.if_(first, |k| {
        for w in 0..4u32 {
            let wc = k.u(w);
            let at = k.iadd(s0, wc);
            let x = k.ld(state, at);
            let x = if w == 1 { k.isub(count, one) } else { x };
            k.st(sg_out, at, x);
        }
    });
    let tag = if packed { "_packed" } else { "" };
    done(format!("qsa_select{tag}_k{}c{}{}", s.kept(), s.compress, batch.map_or(String::new(), |g| format!("_b{g}"))), k, 4)
}

/// The K and V rows of the selected positions (`sel`, `state_g[1] + 1` of them) out of the caches (`[kv_head][capacity][hd]`
/// 16-bit) into `kg` and `vg` (`[kv_head][seen][hd]`), so that the decode's attention runs over them unchanged. Bindings
/// `state_g, sel, k_cache, v_cache, kg, vg`; groups `seen`, `hd` invocations each.
///
/// `batch`: groups `rows · seen`, row `g / seen` its `state_g` row, positions row (`seen + 16` apart) and `kg`/`vg` row
/// (`kv_heads · seen · hd` apart).
pub fn qsa_gather(kv_heads: u32, hd: u32, capacity: u32, seen: u32, sg: u32, batch: bool) -> Emitted {
    let mut k = Kernel::new(hd, sg);
    let st = k.buffer(0, Elem::U32);
    let sel = k.buffer(1, Elem::U32);
    let kc = k.buffer(2, Elem::U16);
    let vc = k.buffer(3, Elem::U16);
    let kg = k.buffer(4, Elem::U16);
    let vg = k.buffer(5, Elem::U16);
    let fg = k.flat_group();
    let seenc = k.u(seen);
    let (rw, i) = if batch { (k.udiv(fg, seenc), k.umod(fg, seenc)) } else { (k.u(0), fg) };
    let lid = k.local_id();
    let one = k.u(1);
    let four = k.u(4);
    let sa = k.imul(rw, four);
    let sa = k.iadd(sa, one);
    let c1 = k.ld(st, sa);
    let count = k.iadd(c1, one);
    let inside = k.ult(i, count);
    let s16 = k.u(seen + 16);
    let selb = k.imul(rw, s16);
    let rowkv = k.u(kv_heads * seen * hd);
    let gb = k.imul(rw, rowkv);
    k.if_(inside, |k| {
        let si = k.iadd(selb, i);
        let q = k.ld(sel, si);
        let hdc = k.u(hd);
        for h in 0..kv_heads {
            let src = k.u(h * capacity * hd);
            let qo = k.imul(q, hdc);
            let src = k.iadd(src, qo);
            let src = k.iadd(src, lid);
            let dst = k.u(h * seen * hd);
            let dst = k.iadd(dst, gb);
            let io = k.imul(i, hdc);
            let dst = k.iadd(dst, io);
            let dst = k.iadd(dst, lid);
            let kv = k.ld(kc, src);
            k.st(kg, dst, kv);
            let vv = k.ld(vc, src);
            k.st(vg, dst, vv);
        }
    });
    done(format!("qsa_gather_kv{kv_heads}d{hd}c{capacity}s{seen}{}", if batch { "_b" } else { "" }), k, 6)
}

/// Per row of a block past the dense positions: a state of its own (`[token, position, 0, 1]`, position `state[1] + r`), so that
/// the decode's kernels of the indexer and attention run on that row. Bindings `state, rstate (u32 [rows][4])`; groups
/// `ceil(rows / 256)`.
pub fn qsa_rows_state(sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let state = k.buffer(0, Elem::U32);
    let rs = k.buffer(1, Elem::U32);
    let r = k.global_id();
    let ri = k.u(STATE_ROWS);
    let m = k.ld(state, ri);
    let inside = k.ult(r, m);
    k.if_(inside, |k| {
        let z = k.u(0);
        let one = k.u(1);
        let tok = k.ld(state, z);
        let p0 = k.ld(state, one);
        let p = k.iadd(p0, r);
        let four = k.u(4);
        let b = k.imul(r, four);
        k.st(rs, b, tok);
        let b1 = k.iadd(b, one);
        k.st(rs, b1, p);
        let two = k.u(2);
        let b2 = k.iadd(b, two);
        k.st(rs, b2, z);
        let three = k.u(3);
        let b3 = k.iadd(b, three);
        k.st(rs, b3, one);
    });
    done("qsa_rows_state".to_string(), k, 2)
}

/// Exclusive prefix sum of one `u32` per invocation over the workgroup, in invocation order, and the total; `sh` holds
/// `subgroups() + 1` u32. Every invocation must take part.
fn wg_excl_scan(k: &mut Kernel, v: u32, sh: crate::spv::Shared) -> (u32, u32) {
    let inc = k.sg_iscan(v);
    let ex_sg = k.isub(inc, v);
    let n = k.subgroups();
    let lane = k.lane();
    let sgid = k.subgroup_id();
    let last = k.u(k.subgroup() - 1);
    let is_last = k.ieq(lane, last);
    k.if_(is_last, |k| k.sst(sh, sgid, inc));
    k.barrier();
    let zero = k.u(0);
    let acc = k.var_u32(zero);
    let total = k.var_u32(zero);
    let one = k.u(1);
    let nc = k.u(n);
    k.for_(zero, nc, one, |k, j| {
        let t = k.sld(sh, j);
        let before = k.ult(j, sgid);
        let a = k.get(acc);
        let add = k.select_u(before, t, zero);
        let a = k.iadd(a, add);
        k.set(acc, a);
        let tt = k.get(total);
        let tt = k.iadd(tt, t);
        k.set(total, tt);
    });
    k.barrier();
    let a = k.get(acc);
    (k.iadd(a, ex_sg), k.get(total))
}

#[test]
fn qwen4_radix_variants() {
    let shape = QsaShape { nq: 4, hd: 128, compress: 4, budget: 2048, rotary: 64, eps: 1e-6 };
    let mut names = std::collections::BTreeSet::new();
    for wave in [32, 64] {
        for batch in [None, Some(2048), Some(65536)] {
            for packed in [false, true] {
                let m = select_radix(shape, wave, batch, packed);
                assert_eq!(m.words.first(), Some(&0x07230203));
                assert!(names.insert(m.name.clone()));
                if let Some(dir) = std::env::var_os("Q4_VALIDATE_DIR") {
                    std::fs::create_dir_all(&dir).unwrap();
                    let bytes: Vec<u8> = m.words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    let file = std::path::Path::new(&dir).join(format!("{}.spv", m.name));
                    std::fs::write(file, bytes).unwrap();
                }
            }
        }
    }
    assert_eq!(names.len(), 12);
}
