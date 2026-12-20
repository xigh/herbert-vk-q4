//! The kernels of Gemma 4 26B-A4B's expert block (`Gemma4TextRouter`, `Gemma4TextExperts` of `modeling_gemma4`), emitted as
//! SPIR-V, rounding where herbert-cuda-q4's `cuda/moe_kernels.rs` does (in this build's 16-bit format, f16, where it rounds to
//! bf16):
//! - the router's input: the weightless RMSNorm of the residual (one rounding), times `router.scale` (rounded), times
//!   `hidden^-½` (rounded);
//! - the router's scores: `router.proj` (16-bit) by the engine's matvec / GEMM, f32 sums, one rounding;
//! - the route: the softmax of the 16-bit scores in f32, the `top_k` best (the lowest expert on a tie), each divided by their
//!   sum (taken from the best down) and multiplied by `per_expert_scale`; written in increasing expert order;
//! - the experts' projections: [`super::kernels::matvec_experts_q`];
//! - the combination: `index_add_` into a zero vector, expert by expert, each `h(h(y)·w)` added and rounded.
//!
//! Every kernel takes the rows of a prefill block through its groups (the decode step is the block of one row).
//!
//! Qwen3.5/3.6-35B-A3B's (`Qwen3_5MoeSparseMoeBlock`, herbert-metal-q4's `route_qwen` and `moe_out`, herbert-cuda-q4's
//! `route_qwen` and `qwen_moe_out`): the router's scores `mlp.gate · xn` (16-bit, the engine's matvec / GEMM), [`route_qwen`]
//! (no per-expert scale, the weights rounded to 16 bits), the experts by [`super::kernels::matvec_experts_q`] (SwiGLU before
//! `down`), [`combine`], then [`qwen_out`]: the shared expert gated by `σ(shared_expert_gate · xn)` and the residual add.

use super::kernels::done;
use super::types::Emitted;
use crate::spv::{Elem, Kernel};

const WG: u32 = 256;

/// `y = h(h(h(x·inv)·scale)·root)` per row, `inv = 1/√(Σx²/d + ε)`, `root = d^-½`. Bindings `x, scale, y` (16-bit); groups
/// `rows`.
pub fn router_norm(d: u32, eps: f32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let x = k.buffer(0, Elem::U16);
    let w = k.buffer(1, Elem::U16);
    let y = k.buffer(2, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let row = k.flat_group();
    let lid = k.local_id();
    let (dc, _step) = (k.u(d), k.u(WG));
    let base = k.imul(row, dc);
    let zero = k.f(0.0);
    let acc = k.var_f32(zero);
    k.norm_for(lid, d, WG, |k, i| {
        let at = k.iadd(base, i);
        let h = k.ld(x, at);
        let v = k.half_to_f(h);
        let a = k.get(acc);
        let a = k.fma(v, v, a);
        k.set(acc, a);
    });
    let a = k.get(acc);
    let total = k.wg_reduce(a, scratch, false);
    let inv_d = k.f(1.0 / d as f32);
    let e = k.f(eps);
    let m = k.fmul(total, inv_d);
    let m = k.fadd(m, e);
    let r = k.sqrt(m);
    let one = k.f(1.0);
    let inv = k.fdiv(one, r);
    let root = k.f((d as f64).powf(-0.5) as f32);
    k.norm_for(lid, d, WG, |k, i| {
        let at = k.iadd(base, i);
        let h = k.ld(x, at);
        let v = k.half_to_f(h);
        let n = k.fmul(v, inv);
        let n = k.round_half(n);
        let wh = k.ld(w, i);
        let wf = k.half_to_f(wh);
        let t = k.fmul(n, wf);
        let t = k.round_half(t);
        let o = k.fmul(t, root);
        let ob = k.f_to_half(o);
        k.st(y, at, ob);
    });
    done(format!("moe_router_norm_{d}{}", Kernel::norm_tag(d, WG)), k, 3)
}

/// The route of each row from its 16-bit scores `[experts]` (see the module): `route[r][0..top_k]` the experts in increasing
/// order, `route[r][top_k..2·top_k]` their weights (f32 bits) in the same order. Bindings `scores, per_expert_scale, route`;
/// groups `rows` of `experts` invocations.
pub fn route(experts: u32, top_k: u32, sg: u32) -> Emitted {
    assert!(experts.is_multiple_of(sg) && top_k >= 1 && top_k <= experts && experts <= 1024 && top_k <= 16);
    let mut k = Kernel::new(experts, sg);
    let scores = k.buffer(0, Elem::U16);
    let pes = k.buffer(1, Elem::U16);
    let out = k.buffer(2, Elem::U32);
    let scratch = k.shared(k.subgroups() + 1, true);
    let probs = k.shared(experts, true);
    let row = k.flat_group();
    let tid = k.local_id();
    let ec = k.u(experts);
    let sb = k.imul(row, ec);
    let sa = k.iadd(sb, tid);
    let sh = k.ld(scores, sa);
    let s = k.half_to_f(sh);
    let mx = k.wg_reduce(s, scratch, true);
    let dlt = k.fsub(s, mx);
    let ex = k.exp(dlt);
    let sum = k.wg_reduce(ex, scratch, false);
    let p = k.fdiv(ex, sum);
    k.sst(probs, tid, p);
    k.barrier();
    // One invocation picks the `top_k` best (the lowest expert on a tie) and writes the route.
    let zero_u = k.u(0);
    let first = k.ieq(tid, zero_u);
    k.if_(first, |k| {
        let mut chosen = Vec::new();
        let mut vals = Vec::new();
        for _ in 0..top_k {
            let m2 = k.f(-2.0);
            let best = k.var_f32(m2);
            let z = k.u(0);
            let idx = k.var_u32(z);
            let (z0, one) = (k.u(0), k.u(1));
            k.for_(z0, ec, one, |k, e| {
                let v = k.sld(probs, e);
                let b = k.get(best);
                let gt = k.fgt(v, b);
                let nb = k.select_f(gt, v, b);
                k.set(best, nb);
                let i = k.get(idx);
                let ni = k.select_u(gt, e, i);
                k.set(idx, ni);
            });
            let i = k.get(idx);
            let gone = k.f(-1.0);
            k.sst(probs, i, gone);
            chosen.push(i);
            vals.push(k.get(best));
        }
        // Their sum from the best down, then each weight at its rank among the chosen (how many are lower).
        let mut total = vals[0];
        for &v in &vals[1..] {
            total = k.fadd(total, v);
        }
        let two_k = k.u(2 * top_k);
        let ob = k.imul(row, two_k);
        for i in 0..top_k as usize {
            let w = k.fdiv(vals[i], total);
            let ph = k.ld(pes, chosen[i]);
            let pf = k.half_to_f(ph);
            let w = k.fmul(w, pf);
            let mut rank = k.u(0);
            for j in 0..top_k as usize {
                if j != i {
                    let lt = k.ult(chosen[j], chosen[i]);
                    let one = k.u(1);
                    let r1 = k.iadd(rank, one);
                    rank = k.select_u(lt, r1, rank);
                }
            }
            let ea = k.iadd(ob, rank);
            k.st(out, ea, chosen[i]);
            let kc = k.u(top_k);
            let wa = k.iadd(ea, kc);
            let wb = k.f_to_bits(w);
            k.st(out, wa, wb);
        }
    });
    done(format!("moe_route_{experts}_k{top_k}"), k, 3)
}

/// [`route`] with the `top_k` best found by every invocation at once (`moe.route=1`): each one counts the experts that beat its
/// own (a higher probability, or the same one at a lower expert, as [`route`]'s scan keeps the first), and the `top_k` with a
/// count below `top_k` write themselves at that rank. Invocation 0 then writes the route from those ranks exactly as [`route`]
/// does (the same sum, best down, the same weights): the same bits, without its `top_k` scans of the experts by one invocation
/// (Intel G31, Gemma 4 26B A4B: 88 µs a layer).
pub fn route_ranked(experts: u32, top_k: u32, sg: u32) -> Emitted {
    assert!(experts.is_multiple_of(sg) && top_k >= 1 && top_k <= experts && experts <= 1024 && top_k <= 16);
    let mut k = Kernel::new(experts, sg);
    let scores = k.buffer(0, Elem::U16);
    let pes = k.buffer(1, Elem::U16);
    let out = k.buffer(2, Elem::U32);
    let scratch = k.shared(k.subgroups() + 1, true);
    let probs = k.shared(experts, true);
    let sel_e = k.shared(top_k, false);
    let sel_v = k.shared(top_k, true);
    let row = k.flat_group();
    let tid = k.local_id();
    let ec = k.u(experts);
    let sb = k.imul(row, ec);
    let sa = k.iadd(sb, tid);
    let sh = k.ld(scores, sa);
    let s = k.half_to_f(sh);
    let mx = k.wg_reduce(s, scratch, true);
    let dlt = k.fsub(s, mx);
    let ex = k.exp(dlt);
    let sum = k.wg_reduce(ex, scratch, false);
    let p = k.fdiv(ex, sum);
    k.sst(probs, tid, p);
    k.barrier();
    let z = k.u(0);
    let rank = k.var_u32(z);
    let (z0, one) = (k.u(0), k.u(1));
    k.for_(z0, ec, one, |k, e| {
        let v = k.sld(probs, e);
        let gt = k.fgt(v, p);
        let eq = k.feq(v, p);
        let lo = k.ult(e, tid);
        let tie = k.land(eq, lo);
        let beats = k.lor(gt, tie);
        let r = k.get(rank);
        let one = k.u(1);
        let r1 = k.iadd(r, one);
        let nr = k.select_u(beats, r1, r);
        k.set(rank, nr);
    });
    let r = k.get(rank);
    let kc = k.u(top_k);
    let inn = k.ult(r, kc);
    k.if_(inn, |k| {
        k.sst(sel_e, r, tid);
        k.sst(sel_v, r, p);
    });
    k.barrier();
    let zero_u = k.u(0);
    let first = k.ieq(tid, zero_u);
    k.if_(first, |k| {
        let mut chosen = Vec::new();
        let mut vals = Vec::new();
        for i in 0..top_k {
            let iw = k.u(i);
            chosen.push(k.sld(sel_e, iw));
            vals.push(k.sld(sel_v, iw));
        }
        let mut total = vals[0];
        for &v in &vals[1..] {
            total = k.fadd(total, v);
        }
        let two_k = k.u(2 * top_k);
        let ob = k.imul(row, two_k);
        for i in 0..top_k as usize {
            let w = k.fdiv(vals[i], total);
            let ph = k.ld(pes, chosen[i]);
            let pf = k.half_to_f(ph);
            let w = k.fmul(w, pf);
            let mut rank = k.u(0);
            for j in 0..top_k as usize {
                if j != i {
                    let lt = k.ult(chosen[j], chosen[i]);
                    let one = k.u(1);
                    let r1 = k.iadd(rank, one);
                    rank = k.select_u(lt, r1, rank);
                }
            }
            let ea = k.iadd(ob, rank);
            k.st(out, ea, chosen[i]);
            let kc = k.u(top_k);
            let wa = k.iadd(ea, kc);
            let wb = k.f_to_bits(w);
            k.st(out, wa, wb);
        }
    });
    done(format!("moe_route_{experts}_k{top_k}_ranked"), k, 3)
}

/// The route of `Qwen3_5MoeTopKRouter` from each row's 16-bit scores `[experts]`: their softmax in f32, the `top_k` best (the
/// lowest expert on a tie), divided by their sum (from the best down) when `norm`, then rounded to the 16-bit format (the
/// module's `.to(router_logits.dtype)`); written as [`route`] writes it, in increasing expert order. Bindings `scores, route`;
/// groups `rows` of `experts` invocations.
/// [`route_qwen`] by ranks (`route.rank=1`): one invocation an expert counts the experts whose probability beats its own
/// (greater, or equal at a lower index: `route_qwen`'s strict `>` scan keeps the lower index on a tie), keeps its expert when
/// that count is below `top_k`, and writes it at its place among the chosen in index order (the count of chosen at a lower
/// index), its weight divided by the chosen probabilities' sum taken in rank order (the scan's order): the same bits as
/// [`route_qwen`]. Bindings and output as [`route_qwen`].
pub fn route_qwen_rank(experts: u32, top_k: u32, norm: bool, sg: u32) -> Emitted {
    assert!(top_k >= 1 && top_k <= experts && experts <= 1024 && top_k <= 16);
    let ragged = !experts.is_multiple_of(sg);
    let mut k = Kernel::new(experts.next_multiple_of(sg), sg);
    let scores = k.buffer(0, Elem::U16);
    let out = k.buffer(1, Elem::U32);
    let scratch = k.shared(k.subgroups() + 1, true);
    let probs = k.shared(experts, true);
    let sel = k.shared(experts, true);
    let top = k.shared(top_k, true);
    let row = k.flat_group();
    let tid = k.local_id();
    let ec = k.u(experts);
    let inside = k.ult(tid, ec);
    let sb = k.imul(row, ec);
    let sa = k.iadd(sb, tid);
    let ninf = k.f(f32::NEG_INFINITY);
    let sv = k.var_f32(ninf);
    k.if_(inside, |k| {
        let sh = k.ld(scores, sa);
        let x = k.half_to_f(sh);
        k.set(sv, x);
    });
    let s = k.get(sv);
    let mx = k.wg_reduce(s, scratch, true);
    let dlt = k.fsub(s, mx);
    let ex = k.exp(dlt);
    let sum = k.wg_reduce(ex, scratch, false);
    let p = k.fdiv(ex, sum);
    k.if_(inside, |k| k.sst(probs, tid, p));
    k.barrier();
    // The rank: experts that beat this one.
    let z = k.u(0);
    let rank = k.var_u32(z);
    let one = k.u(1);
    k.if_(inside, |k| {
        let z0 = k.u(0);
        k.for_(z0, ec, one, |k, j| {
            let q = k.sld(probs, j);
            let gt = k.fgt(q, p);
            let eq = k.feq(q, p);
            let lower = k.ult(j, tid);
            let tie = k.land(eq, lower);
            let beats = k.lor(gt, tie);
            let r = k.get(rank);
            let r1 = k.iadd(r, one);
            let nr = k.select_u(beats, r1, r);
            k.set(rank, nr);
        });
    });
    let r = k.get(rank);
    let kc = k.u(top_k);
    let below = k.ult(r, kc);
    let chosen = k.land(inside, below);
    let onef = k.f(1.0);
    let zf = k.f(0.0);
    let flag = k.select_f(chosen, onef, zf);
    k.if_(inside, |k| k.sst(sel, tid, flag));
    // The chosen probabilities at their ranks, summed in rank order (the largest first) as `route_qwen` sums them: the same
    // total to the bit.
    k.if_(chosen, |k| k.sst(top, r, p));
    k.barrier();
    let z2 = k.u(0);
    let mut total = k.sld(top, z2);
    for i in 1..top_k {
        let ii = k.u(i);
        let v = k.sld(top, ii);
        total = k.fadd(total, v);
    }
    k.if_(chosen, |k| {
        // Its place among the chosen, in index order.
        let z1 = k.u(0);
        let slot = k.var_u32(z1);
        let one = k.u(1);
        let half = k.f(0.5);
        k.for_(z1, tid, one, |k, j| {
            let f = k.sld(sel, j);
            let is = k.fgt(f, half);
            let c = k.get(slot);
            let c1 = k.iadd(c, one);
            let nc = k.select_u(is, c1, c);
            k.set(slot, nc);
        });
        let w = if norm { k.fdiv(p, total) } else { p };
        let w = k.round_half(w);
        let two_k = k.u(2 * top_k);
        let ob = k.imul(row, two_k);
        let sl = k.get(slot);
        let ea = k.iadd(ob, sl);
        k.st(out, ea, tid);
        let kc = k.u(top_k);
        let wa = k.iadd(ea, kc);
        let wb = k.f_to_bits(w);
        k.st(out, wa, wb);
    });
    let _ = ragged;
    done(format!("moe_route_qwen_rank_{experts}_k{top_k}{}", if norm { "" } else { "_nonorm" }), k, 2)
}

/// [`route_qwen_rank`] by one subgroup (`route.rank=2`): lane `l` holds experts `j·sg + l` (`j` < `experts / sg`), the layout of
/// the subgroups of [`route_qwen_rank`], so the max, the sum (each `j`'s subgroup sum, folded in order of `j` as
/// [`Kernel::wg_reduce`] folds the subgroups') and the probabilities are the same bits; then `top_k` passes, each the best
/// remaining (the lowest expert on a tie) by a subgroup max and a subgroup min of the indices, no barrier. The chosen in rank
/// order summed as the others sum them, written in increasing expert order. Groups `rows`, one subgroup each.
pub fn route_qwen_sg(experts: u32, top_k: u32, norm: bool, sg: u32) -> Emitted {
    assert!(top_k >= 1 && top_k <= experts && experts.is_multiple_of(sg) && top_k <= 16);
    let per = experts / sg;
    let mut k = Kernel::new(sg, sg);
    let scores = k.buffer(0, Elem::U16);
    let out = k.buffer(1, Elem::U32);
    let row = k.flat_group();
    let lane = k.lane();
    let ec = k.u(experts);
    let sb = k.imul(row, ec);
    let idx: Vec<_> = (0..per)
        .map(|j| {
            let o = k.u(j * sg);
            k.iadd(o, lane)
        })
        .collect();
    let s: Vec<_> = idx
        .iter()
        .map(|&e| {
            let a = k.iadd(sb, e);
            let h = k.ld(scores, a);
            k.half_to_f(h)
        })
        .collect();
    // The max (order free), then each `j`'s subgroup sum, folded in order.
    let mut m = s[0];
    for &v in &s[1..] {
        m = k.fmax(m, v);
    }
    let mx = k.sg_fmax(m);
    let ex: Vec<_> = s
        .iter()
        .map(|&v| {
            let d = k.fsub(v, mx);
            k.exp(d)
        })
        .collect();
    let mut sum = k.sg_fadd(ex[0]);
    for &e in &ex[1..] {
        let p = k.sg_fadd(e);
        sum = k.fadd(sum, p);
    }
    let p: Vec<_> = ex.iter().map(|&e| k.fdiv(e, sum)).collect();
    // The passes: the lane's best remaining (the lowest of its experts on a tie: `j` ascending, strictly greater), the
    // subgroup's best value, the lowest expert holding it; that one taken out (−1).
    let neg = k.f(-1.0);
    let vals: Vec<_> = p.iter().map(|&v| k.var_f32(v)).collect();
    let mut chosen = Vec::new();
    let mut probs = Vec::new();
    for _ in 0..top_k {
        let v0 = k.get(vals[0]);
        let mut best = v0;
        let mut bi = idx[0];
        for j in 1..per as usize {
            let v = k.get(vals[j]);
            let gt = k.fgt(v, best);
            best = k.select_f(gt, v, best);
            bi = k.select_u(gt, idx[j], bi);
        }
        let top = k.sg_fmax(best);
        let is = k.feq(best, top);
        let none = k.u(u32::MAX);
        let cand = k.select_u(is, bi, none);
        let e = k.sg_umin(cand);
        for j in 0..per as usize {
            let hit = k.ieq(idx[j], e);
            let v = k.get(vals[j]);
            let nv = k.select_f(hit, neg, v);
            k.set(vals[j], nv);
        }
        chosen.push(e);
        probs.push(top);
    }
    let mut total = probs[0];
    for &v in &probs[1..] {
        total = k.fadd(total, v);
    }
    // Lane `i` < `top_k` writes the chosen of rank `i` at its place in expert order.
    let two_k = k.u(2 * top_k);
    let ob = k.imul(row, two_k);
    let one = k.u(1);
    let zero = k.u(0);
    for i in 0..top_k as usize {
        let ic = k.u(i as u32);
        let mine = k.ieq(lane, ic);
        let mut slot = zero;
        for j in 0..top_k as usize {
            if j != i {
                let lt = k.ult(chosen[j], chosen[i]);
                let c1 = k.iadd(slot, one);
                slot = k.select_u(lt, c1, slot);
            }
        }
        let (e, pv) = (chosen[i], probs[i]);
        k.if_(mine, |k| {
            let w = if norm { k.fdiv(pv, total) } else { pv };
            let w = k.round_half(w);
            let ea = k.iadd(ob, slot);
            k.st(out, ea, e);
            let kc = k.u(top_k);
            let wa = k.iadd(ea, kc);
            let wb = k.f_to_bits(w);
            k.st(out, wa, wb);
        });
    }
    done(format!("moe_route_qwen_sg_{experts}_k{top_k}{}", if norm { "" } else { "_nonorm" }), k, 2)
}

pub fn route_qwen(experts: u32, top_k: u32, norm: bool, sg: u32) -> Emitted {
    assert!(top_k >= 1 && top_k <= experts && experts <= 1024 && top_k <= 16);
    // Whole subgroups for the workgroup's reductions (Granite 3.1 3B-A800M's 40 experts: 64 invocations, the last 24 idle);
    // the invocations past the experts count as a score of −∞ (nothing in the max, zero in the sum) and store no
    // probability. The guards only when the count is not a multiple of the subgroup: the same SPIR-V as before when it is.
    let ragged = !experts.is_multiple_of(sg);
    let mut k = Kernel::new(experts.next_multiple_of(sg), sg);
    let scores = k.buffer(0, Elem::U16);
    let out = k.buffer(1, Elem::U32);
    let scratch = k.shared(k.subgroups() + 1, true);
    let probs = k.shared(experts, true);
    let row = k.flat_group();
    let tid = k.local_id();
    let ec = k.u(experts);
    let sb = k.imul(row, ec);
    let sa = k.iadd(sb, tid);
    let s = if ragged {
        let inside = k.ult(tid, ec);
        let ninf = k.f(f32::NEG_INFINITY);
        let v = k.var_f32(ninf);
        k.if_(inside, |k| {
            let sh = k.ld(scores, sa);
            let x = k.half_to_f(sh);
            k.set(v, x);
        });
        k.get(v)
    } else {
        let sh = k.ld(scores, sa);
        k.half_to_f(sh)
    };
    let mx = k.wg_reduce(s, scratch, true);
    let dlt = k.fsub(s, mx);
    let ex = k.exp(dlt);
    let sum = k.wg_reduce(ex, scratch, false);
    let p = k.fdiv(ex, sum);
    if ragged {
        let inside = k.ult(tid, ec);
        k.if_(inside, |k| k.sst(probs, tid, p));
    } else {
        k.sst(probs, tid, p);
    }
    k.barrier();
    let zero_u = k.u(0);
    let first = k.ieq(tid, zero_u);
    k.if_(first, |k| {
        let mut chosen = Vec::new();
        let mut vals = Vec::new();
        for _ in 0..top_k {
            let m2 = k.f(-2.0);
            let best = k.var_f32(m2);
            let z = k.u(0);
            let idx = k.var_u32(z);
            let (z0, one) = (k.u(0), k.u(1));
            k.for_(z0, ec, one, |k, e| {
                let v = k.sld(probs, e);
                let b = k.get(best);
                let gt = k.fgt(v, b);
                let nb = k.select_f(gt, v, b);
                k.set(best, nb);
                let i = k.get(idx);
                let ni = k.select_u(gt, e, i);
                k.set(idx, ni);
            });
            let i = k.get(idx);
            let gone = k.f(-1.0);
            k.sst(probs, i, gone);
            chosen.push(i);
            vals.push(k.get(best));
        }
        let mut total = vals[0];
        for &v in &vals[1..] {
            total = k.fadd(total, v);
        }
        let two_k = k.u(2 * top_k);
        let ob = k.imul(row, two_k);
        for i in 0..top_k as usize {
            let w = if norm { k.fdiv(vals[i], total) } else { vals[i] };
            let w = k.round_half(w);
            let mut rank = k.u(0);
            for j in 0..top_k as usize {
                if j != i {
                    let lt = k.ult(chosen[j], chosen[i]);
                    let one = k.u(1);
                    let r1 = k.iadd(rank, one);
                    rank = k.select_u(lt, r1, rank);
                }
            }
            let ea = k.iadd(ob, rank);
            k.st(out, ea, chosen[i]);
            let kc = k.u(top_k);
            let wa = k.iadd(ea, kc);
            let wb = k.f_to_bits(w);
            k.st(out, wa, wb);
        }
    });
    done(format!("moe_route_qwen_{experts}_k{top_k}{}", if norm { "" } else { "_nonorm" }), k, 2)
}

/// The end of `Qwen3_5MoeSparseMoeBlock` and the residual add, per row: `g = h(σ(h(gate · xn)))`,
/// `x = h(x + h(experts + h(g · shared)))` (`h` the 16-bit rounding). Bindings `xn, gate ([d]), experts, shared, x` (16-bit,
/// `[rows][d]` but the gate); groups `rows`.
/// [`combine`] then [`qwen_out`] in one kernel over `parts` groups (`q4.outfuse`, the decode's one row): each group computes
/// the shared expert's gate as [`qwen_out`] does (the same lanes and reduction: the same bits), then for its part of the `d`
/// values the experts' sum as [`combine`] (rounded as it stores it) and the residual add. Bindings `xn, gate_w, y (the
/// experts' outputs), route, shared, x`; groups `parts`.
pub fn qwen_out_combine(d: u32, top_k: u32, parts: u32, sg: u32) -> Emitted {
    assert!(d.is_multiple_of(parts));
    let mut k = Kernel::new(WG, sg);
    let xn = k.buffer(0, Elem::U16);
    let gw = k.buffer(1, Elem::U16);
    let y = k.buffer(2, Elem::U16);
    let route = k.buffer(3, Elem::U32);
    let sh = k.buffer(4, Elem::U16);
    let x = k.buffer(5, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let p = k.flat_group();
    let lid = k.local_id();
    let (dc, step) = (k.u(d), k.u(WG));
    let zero = k.f(0.0);
    let acc = k.var_f32(zero);
    k.for_(lid, dc, step, |k, i| {
        let h = k.ld(xn, i);
        let v = k.half_to_f(h);
        let wh = k.ld(gw, i);
        let wf = k.half_to_f(wh);
        let a = k.get(acc);
        let a = k.fma(v, wf, a);
        k.set(acc, a);
    });
    let a = k.get(acc);
    let dot = k.wg_reduce(a, scratch, false);
    let logit = k.round_half(dot);
    let g = k.sigmoid(logit);
    let g = k.round_half(g);
    let part = k.u(d / parts);
    let from = k.imul(p, part);
    let lf = k.iadd(from, lid);
    let to = k.iadd(from, part);
    k.for_(lf, to, step, |k, i| {
        let mut e = k.f(0.0);
        for s in 0..top_k {
            let off = k.u(s * d);
            let at = k.iadd(off, i);
            let yh = k.ld(y, at);
            let yf = k.half_to_f(yh);
            let wo = k.u(top_k + s);
            let wb = k.ld(route, wo);
            let wf = k.bits_to_f(wb);
            let c = k.fmul(yf, wf);
            let c = k.round_half(c);
            let a = k.fadd(e, c);
            e = k.round_half(a);
        }
        let shh = k.ld(sh, i);
        let sf = k.half_to_f(shh);
        let s = k.fmul(g, sf);
        let s = k.round_half(s);
        let o = k.fadd(e, s);
        let o = k.round_half(o);
        let xh = k.ld(x, i);
        let xf = k.half_to_f(xh);
        let yv = k.fadd(xf, o);
        let yb = k.f_to_half(yv);
        k.st(x, i, yb);
    });
    done(format!("moe_qwen_out_combine_{d}_k{top_k}_p{parts}"), k, 6)
}

/// The experts' SwiGLU once for their `down` (`q4.edswiglu`): slot `s`'s `[gate (n) | up (n)]` at `s · 2n` into `h` at `s · n`,
/// `h = h16(g·σ(g)·u)` as `kernels::swiglu` and `Pre::SwiGlu`. Bindings `gu, h` (16-bit); groups `ceil(slots · n / 256)`.
pub fn swiglu_slots(n: u32, slots: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let gu = k.buffer(0, Elem::U16);
    let h = k.buffer(1, Elem::U16);
    let i = k.global_id();
    let total = k.u(slots * n);
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let nn = k.u(n);
        let r = k.udiv(i, nn);
        let c = k.umod(i, nn);
        let two_n = k.u(2 * n);
        let base = k.imul(r, two_n);
        let gi = k.iadd(base, c);
        let ui = k.iadd(gi, nn);
        let gh = k.ld(gu, gi);
        let uh = k.ld(gu, ui);
        let g = k.half_to_f(gh);
        let u = k.half_to_f(uh);
        let s = k.sigmoid(g);
        let gs = k.fmul(g, s);
        let o = k.fmul(gs, u);
        let b = k.f_to_half(o);
        k.st(h, i, b);
    });
    done(format!("swiglu_slots_{n}x{slots}"), k, 2)
}

pub fn qwen_out(d: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let xn = k.buffer(0, Elem::U16);
    let gw = k.buffer(1, Elem::U16);
    let ex = k.buffer(2, Elem::U16);
    let sh = k.buffer(3, Elem::U16);
    let x = k.buffer(4, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let row = k.flat_group();
    let lid = k.local_id();
    let (dc, step) = (k.u(d), k.u(WG));
    let base = k.imul(row, dc);
    let zero = k.f(0.0);
    let acc = k.var_f32(zero);
    k.for_(lid, dc, step, |k, i| {
        let at = k.iadd(base, i);
        let h = k.ld(xn, at);
        let v = k.half_to_f(h);
        let wh = k.ld(gw, i);
        let wf = k.half_to_f(wh);
        let a = k.get(acc);
        let a = k.fma(v, wf, a);
        k.set(acc, a);
    });
    let a = k.get(acc);
    let dot = k.wg_reduce(a, scratch, false);
    let logit = k.round_half(dot);
    let g = k.sigmoid(logit);
    let g = k.round_half(g);
    k.for_(lid, dc, step, |k, i| {
        let at = k.iadd(base, i);
        let shh = k.ld(sh, at);
        let sf = k.half_to_f(shh);
        let s = k.fmul(g, sf);
        let s = k.round_half(s);
        let eh = k.ld(ex, at);
        let ef = k.half_to_f(eh);
        let o = k.fadd(ef, s);
        let o = k.round_half(o);
        let xh = k.ld(x, at);
        let xf = k.half_to_f(xh);
        let y = k.fadd(xf, o);
        let yb = k.f_to_half(y);
        k.st(x, at, yb);
    });
    done(format!("moe_qwen_out_{d}"), k, 5)
}

/// The experts' `h = bf16(bf16(gelu(g)) · u)` of the decode's `top_k` slots (`[top_k][gate (inter) | up (inter)]` in, `[top_k][inter]`
/// out), computed once for the `down` matvec (`moe.gelu=1`) instead of by each of its subgroups. Bindings `gate_up, h`; groups
/// `ceil(top_k · inter / 256)`.
pub fn gelu_slots(top_k: u32, inter: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let gu = k.buffer(0, Elem::U16);
    let h = k.buffer(1, Elem::U16);
    let i = k.global_id();
    let total = k.u(top_k * inter);
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let n = k.u(inter);
        let slot = k.udiv(i, n);
        let c = k.umod(i, n);
        let two_n = k.u(2 * inter);
        let gb = k.imul(slot, two_n);
        let gi = k.iadd(gb, c);
        let ui = k.iadd(gi, n);
        let gh = k.ld(gu, gi);
        let uh = k.ld(gu, ui);
        let gf = k.half_to_f(gh);
        let uf = k.half_to_f(uh);
        let a = super::gemma_kernels::gelu(k, gf);
        let a = k.round_half(a);
        let o = k.fmul(a, uf);
        let b = k.f_to_half(o);
        k.st(h, i, b);
    });
    done(format!("moe_gelu_slots_{top_k}x{inter}"), k, 2)
}

/// [`gelu_slots`] that also writes `h` quantised for a `q4.dot=2` matvec (`kernels::q8_epilogue`): the same `h`. Bindings
/// `gate_up, h, xq, ds`; groups `ceil(top_k · inter / 256)`; `inter` a multiple of 32.
pub fn gelu_slots_q8(top_k: u32, inter: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let gu = k.buffer(0, Elem::U16);
    let h = k.buffer(1, Elem::U16);
    let xq = k.buffer(2, Elem::U32);
    let ds = k.buffer(3, Elem::F32);
    let ysh = k.shared(WG, true);
    let i = k.global_id();
    let lid = k.local_id();
    let total = k.u(top_k * inter);
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let n = k.u(inter);
        let slot = k.udiv(i, n);
        let c = k.umod(i, n);
        let two_n = k.u(2 * inter);
        let gb = k.imul(slot, two_n);
        let gi = k.iadd(gb, c);
        let ui = k.iadd(gi, n);
        let gh = k.ld(gu, gi);
        let uh = k.ld(gu, ui);
        let gf = k.half_to_f(gh);
        let uf = k.half_to_f(uh);
        let a = super::gemma_kernels::gelu(k, gf);
        let a = k.round_half(a);
        let o = k.fmul(a, uf);
        let b = k.f_to_half(o);
        k.st(h, i, b);
        let back = k.half_to_f(b);
        k.sst(ysh, lid, back);
    });
    let grp = k.flat_group();
    let wgc = k.u(WG);
    let first = k.imul(grp, wgc);
    super::kernels::g31::q8_epilogue(&mut k, ysh, WG, first, top_k * inter, xq, ds);
    done(format!("moe_gelu_slots_q8_{top_k}x{inter}"), k, 4)
}

/// The experts' outputs `Y[r][s]` (`[top_k][d]` per row) added up as `index_add_` into a zero vector, in the route's
/// (increasing expert) order: `acc = h(acc + h(Y·w))`. Bindings `Y, route, out` (16-bit, words, 16-bit); groups
/// `rows · ceil(d / 256)`.
pub fn combine(d: u32, top_k: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let y = k.buffer(0, Elem::U16);
    let route = k.buffer(1, Elem::U32);
    let out = k.buffer(2, Elem::U16);
    let g = k.flat_group();
    let per = k.u(d.div_ceil(WG));
    let row = k.udiv(g, per);
    let b = k.umod(g, per);
    let lid = k.local_id();
    let wgc = k.u(WG);
    let i = k.imul(b, wgc);
    let i = k.iadd(i, lid);
    let dc = k.u(d);
    let inside = k.ult(i, dc);
    k.if_(inside, |k| {
        let kd = k.u(top_k * d);
        let yr = k.imul(row, kd);
        let two_k = k.u(2 * top_k);
        let rr = k.imul(row, two_k);
        let mut acc = k.f(0.0);
        for s in 0..top_k {
            let off = k.u(s * d);
            let at = k.iadd(yr, off);
            let at = k.iadd(at, i);
            let yh = k.ld(y, at);
            let yf = k.half_to_f(yh);
            let wo = k.u(top_k + s);
            let wa = k.iadd(rr, wo);
            let wb = k.ld(route, wa);
            let wf = k.bits_to_f(wb);
            let c = k.fmul(yf, wf);
            let c = k.round_half(c);
            let a = k.fadd(acc, c);
            acc = k.round_half(a);
        }
        let ob = k.imul(row, dc);
        let oa = k.iadd(ob, i);
        let oh = k.f_to_half(acc);
        k.st(out, oa, oh);
    });
    done(format!("moe_combine_{d}_k{top_k}"), k, 3)
}

/// The experts' lists of a block (rows from `state`'s [`STATE_ROWS`](super::types::STATE_ROWS)) from their routes: `lists[e]` the
/// number of (row, slot) pairs that chose expert `e`, then at `experts + e·stride` those pairs (`row·top_k + slot`, increasing).
/// Bindings `state, routes, lists`; one group of `experts` invocations.
pub fn gather(experts: u32, top_k: u32, stride: u32, sg: u32) -> Emitted {
    // Whole subgroups; the invocations past the experts (a count not a multiple of the subgroup) write no count.
    let ragged = !experts.is_multiple_of(sg);
    let mut k = Kernel::new(experts.next_multiple_of(sg), sg);
    let state = k.buffer(0, Elem::U32);
    let routes = k.buffer(1, Elem::U32);
    let lists = k.buffer(2, Elem::U32);
    let e = k.local_id();
    let ri = k.u(super::types::STATE_ROWS);
    let m = k.ld(state, ri);
    let z = k.u(0);
    let count = k.var_u32(z);
    let ec = k.u(experts);
    let sc = k.u(stride);
    let lb = k.imul(e, sc);
    let lb = k.iadd(ec, lb);
    let one = k.u(1);
    k.for_(z, m, one, |k, r| {
        let two_k = k.u(2 * top_k);
        let rb = k.imul(r, two_k);
        for s in 0..top_k {
            let sc_ = k.u(s);
            let at = k.iadd(rb, sc_);
            let chosen = k.ld(routes, at);
            let hit = k.ieq(chosen, e);
            k.if_(hit, |k| {
                let kk = k.u(top_k);
                let pair = k.imul(r, kk);
                let pair = k.iadd(pair, sc_);
                let c = k.get(count);
                let dst = k.iadd(lb, c);
                k.st(lists, dst, pair);
                let one = k.u(1);
                let c1 = k.iadd(c, one);
                k.set(count, c1);
            });
        }
    });
    let c = k.get(count);
    if ragged {
        let inside = k.ult(e, ec);
        k.if_(inside, |k| k.st(lists, e, c));
    } else {
        k.st(lists, e, c);
    }
    done(format!("moe_gather_{experts}_k{top_k}_s{stride}"), k, 3)
}

/// Gather one expert per workgroup, in input order. Each subgroup scans
/// consecutive route pairs and gives the matching lanes stable write positions.
pub fn gather_parallel(experts: u32, top_k: u32, stride: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(sg, sg);
    let state = k.buffer(0, Elem::U32);
    let routes = k.buffer(1, Elem::U32);
    let lists = k.buffer(2, Elem::U32);
    let e = k.flat_group();
    let lane = k.lane();
    let ri = k.u(super::types::STATE_ROWS);
    let rows = k.ld(state, ri);
    let kk = k.u(top_k);
    let pairs = k.imul(rows, kk);
    let ec = k.u(experts);
    let stride = k.u(stride);
    let offset = k.imul(e, stride);
    let offset = k.iadd(ec, offset);
    let step = k.u(sg);
    let last = k.u(sg - 1);
    let zero = k.u(0);
    let one = k.u(1);
    let count = k.var_u32(zero);
    k.for_(zero, pairs, step, |k, first| {
        let pair = k.iadd(first, lane);
        let valid = k.ult(pair, pairs);
        let safe = k.select_u(valid, pair, zero);
        let row = k.udiv(safe, kk);
        let slot = k.umod(safe, kk);
        let route = k.imul(row, kk);
        let two = k.u(2);
        let route = k.imul(route, two);
        let at = k.iadd(route, slot);
        let chosen = k.ld(routes, at);
        let chosen = k.select_u(valid, chosen, ec);
        let hit = k.ieq(chosen, e);
        let add = k.select_u(hit, one, zero);
        let rank = k.sg_iscan(add);
        let before = k.get(count);
        k.if_(hit, |k| {
            let at = k.iadd(offset, before);
            let at = k.iadd(at, rank);
            let at = k.isub(at, one);
            k.st(lists, at, pair);
        });
        let hits = k.sg_shuffle(rank, last);
        let after = k.iadd(before, hits);
        k.set(count, after);
    });
    let count = k.get(count);
    let first = k.ieq(lane, zero);
    k.if_(first, |k| k.st(lists, e, count));
    done(format!("moe_gather_parallel_{experts}_k{top_k}_s{stride}"), k, 3)
}

/// The segments of the grouped GEMM from [`gather`]'s lists: `segs[e]` the first packed row of expert `e` (the counts before it),
/// `segs[experts + e]` its count, and `pos[pair]` the packed row of each (row, slot) pair (`segs[e] + its rank in e's list`).
/// Bindings `lists, segs, pos`; one group of `experts` invocations.
pub fn segments(experts: u32, stride: u32, sg: u32) -> Emitted {
    segments_tiled(experts, stride, sg, 0, false)
}

/// With a nonzero tile height, append the inclusive tile-count prefix for every expert.
pub fn segments_tiled(experts: u32, stride: u32, sg: u32, tile_m: u32, direct_map: bool) -> Emitted {
    assert!(experts.is_multiple_of(sg));
    let mut k = Kernel::new(experts, sg);
    let lists = k.buffer(0, Elem::U32);
    let segs = k.buffer(1, Elem::U32);
    let pos = k.buffer(2, Elem::U32);
    let offs = k.shared(experts, false);
    let e = k.local_id();
    let cnt = k.ld(lists, e);
    let zero = k.u(0);
    let first = k.ieq(e, zero);
    k.sst(offs, e, cnt);
    k.barrier();
    // The exclusive prefix of the counts, by the first invocation (128 additions).
    k.if_(first, |k| {
        let z = k.u(0);
        let acc = k.var_u32(z);
        let (z0, one, ec) = (k.u(0), k.u(1), k.u(experts));
        let tiled = (tile_m != 0).then(|| k.var_u32(z));
        k.for_(z0, ec, one, |k, i| {
            let c = k.sld(offs, i);
            let a = k.get(acc);
            k.sst(offs, i, a);
            let a2 = k.iadd(a, c);
            k.set(acc, a2);
            if let Some(tiled) = tiled {
                let extra = k.u(tile_m - 1);
                let rounded = k.iadd(c, extra);
                let tile = k.u(tile_m);
                let count = k.udiv(rounded, tile);
                let prefix = k.get(tiled);
                let prefix = k.iadd(prefix, count);
                k.set(tiled, prefix);
                let base = k.u(2 * experts);
                let index = k.iadd(base, i);
                k.st(segs, index, prefix);
            }
        });
    });
    k.barrier();
    let off = k.sld(offs, e);
    k.st(segs, e, off);
    let ec = k.u(experts);
    let ci = k.iadd(ec, e);
    k.st(segs, ci, cnt);
    if direct_map {
        let base = k.u(2 * experts);
        let prefix_index = k.iadd(base, e);
        let end = k.ld(segs, prefix_index);
        let one = k.u(1);
        let first = k.ieq(e, zero);
        let previous = k.isub(e, one);
        let previous = k.select_u(first, zero, previous);
        let previous_at = k.iadd(base, previous);
        let previous = k.ld(segs, previous_at);
        let begin = k.select_u(first, zero, previous);
        let map = k.u(3 * experts);
        let two = k.u(2);
        k.for_(begin, end, one, |k, tile| {
            let at = k.imul(tile, two);
            let at = k.iadd(map, at);
            k.st(segs, at, e);
            let row_at = k.iadd(at, one);
            let row_tile = k.isub(tile, begin);
            k.st(segs, row_at, row_tile);
        });
    }
    let sc = k.u(stride);
    let lb = k.imul(e, sc);
    let lb = k.iadd(ec, lb);
    let (z0, one) = (k.u(0), k.u(1));
    k.for_(z0, cnt, one, |k, p| {
        let at = k.iadd(lb, p);
        let pair = k.ld(lists, at);
        let row = k.iadd(off, p);
        k.st(pos, pair, row);
    });
    done(format!("moe_segments_{experts}_s{stride}"), k, 3)
}

/// The experts' input rows packed by segment: `xp[pos[pair]] = x[pair / top_k]`, `d` 16-bit values a row. Bindings `x, pos,
/// xp`; groups `rows · top_k`.
pub fn pack_rows(d: u32, top_k: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let x = k.buffer(0, Elem::U16);
    let pos = k.buffer(1, Elem::U32);
    let xp = k.buffer(2, Elem::U16);
    let pair = k.flat_group();
    let lid = k.local_id();
    let kk = k.u(top_k);
    let row = k.udiv(pair, kk);
    let dst = k.ld(pos, pair);
    let (dc, step) = (k.u(d), k.u(WG));
    let sb = k.imul(row, dc);
    let db = k.imul(dst, dc);
    k.for_(lid, dc, step, |k, i| {
        let a = k.iadd(sb, i);
        let v = k.ld(x, a);
        let b = k.iadd(db, i);
        k.st(xp, b, v);
    });
    done(format!("moe_pack_{d}_k{top_k}"), k, 3)
}

/// `h[r][j] = h(h(gelu(g[r][j]))·u[r][j])` over the packed rows (`[g | u]` of `2·inter` each), `rows · top_k` of them (`rows` from
/// `state`). Bindings `state, gu, h`; groups `ceil(rows · top_k · inter / 256)` for the block's largest.
pub fn gelu_packed(inter: u32, top_k: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let state = k.buffer(0, Elem::U32);
    let gu = k.buffer(1, Elem::U16);
    let h = k.buffer(2, Elem::U16);
    let i = k.global_id();
    let ri = k.u(super::types::STATE_ROWS);
    let m = k.ld(state, ri);
    let per = k.u(top_k * inter);
    let total = k.imul(m, per);
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let ic = k.u(inter);
        let r = k.udiv(i, ic);
        let j = k.umod(i, ic);
        let two = k.u(2 * inter);
        let gb = k.imul(r, two);
        let ga = k.iadd(gb, j);
        let ua = k.iadd(ga, ic);
        let gh = k.ld(gu, ga);
        let uh = k.ld(gu, ua);
        let gf = k.half_to_f(gh);
        let uf = k.half_to_f(uh);
        let a = super::gemma_kernels::gelu(k, gf);
        let a = k.round_half(a);
        let o = k.fmul(a, uf);
        let oh = k.f_to_half(o);
        k.st(h, i, oh);
    });
    done(format!("moe_gelu_packed_{inter}_k{top_k}"), k, 3)
}

/// Qwen's SwiGLU over the packed rows of the grouped GEMM (`[g | u]` of `2·inter` each), `rows · top_k` of them (`rows` from
/// `state`): `h = h16(g·σ(g)·u)`, the arithmetic of [`swiglu_slots`] and `Pre::SwiGlu`. Bindings `state, gu, h`; groups
/// `ceil(rows · top_k · inter / 256)` for the block's largest.
pub fn swiglu_packed(inter: u32, top_k: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let state = k.buffer(0, Elem::U32);
    let gu = k.buffer(1, Elem::U16);
    let h = k.buffer(2, Elem::U16);
    let i = k.global_id();
    let ri = k.u(super::types::STATE_ROWS);
    let m = k.ld(state, ri);
    let per = k.u(top_k * inter);
    let total = k.imul(m, per);
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let ic = k.u(inter);
        let r = k.udiv(i, ic);
        let j = k.umod(i, ic);
        let two = k.u(2 * inter);
        let gb = k.imul(r, two);
        let ga = k.iadd(gb, j);
        let ua = k.iadd(ga, ic);
        let gh = k.ld(gu, ga);
        let uh = k.ld(gu, ua);
        let g = k.half_to_f(gh);
        let u = k.half_to_f(uh);
        let s = k.sigmoid(g);
        let gs = k.fmul(g, s);
        let o = k.fmul(gs, u);
        let b = k.f_to_half(o);
        k.st(h, i, b);
    });
    done(format!("moe_swiglu_packed_{inter}_k{top_k}"), k, 3)
}

/// [`combine`] reading the experts' outputs through `pos` (the packed rows of the grouped GEMM): `Y` at `pos[r·top_k + s]`.
/// Bindings `Y, route, out, pos`; groups `rows · ceil(d / 256)`.
pub fn combine_packed(d: u32, top_k: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let y = k.buffer(0, Elem::U16);
    let route = k.buffer(1, Elem::U32);
    let out = k.buffer(2, Elem::U16);
    let pos = k.buffer(3, Elem::U32);
    let g = k.flat_group();
    let per = k.u(d.div_ceil(WG));
    let row = k.udiv(g, per);
    let b = k.umod(g, per);
    let lid = k.local_id();
    let wgc = k.u(WG);
    let i = k.imul(b, wgc);
    let i = k.iadd(i, lid);
    let dc = k.u(d);
    let inside = k.ult(i, dc);
    k.if_(inside, |k| {
        let two_k = k.u(2 * top_k);
        let rr = k.imul(row, two_k);
        let kk = k.u(top_k);
        let pb = k.imul(row, kk);
        let mut acc = k.f(0.0);
        for s in 0..top_k {
            let sc = k.u(s);
            let pi = k.iadd(pb, sc);
            let prow = k.ld(pos, pi);
            let at = k.imul(prow, dc);
            let at = k.iadd(at, i);
            let yh = k.ld(y, at);
            let yf = k.half_to_f(yh);
            let wo = k.u(top_k + s);
            let wa = k.iadd(rr, wo);
            let wb = k.ld(route, wa);
            let wf = k.bits_to_f(wb);
            let c = k.fmul(yf, wf);
            let c = k.round_half(c);
            let a = k.fadd(acc, c);
            acc = k.round_half(a);
        }
        let ob = k.imul(row, dc);
        let oa = k.iadd(ob, i);
        let oh = k.f_to_half(acc);
        k.st(out, oa, oh);
    });
    done(format!("moe_combine_packed_{d}_k{top_k}"), k, 4)
}

/// The words of an expert cache's state ([`cache_update`]): `slot_of[experts]` (an expert's slot, `!0` when absent), then
/// `expert_of[slots]` (`!0` when free), `stamp[slots]`, the clock, and the misses (`count`, then `top_k` pairs `(expert, slot)`).
pub fn cache_state_words(experts: u32, slots: u32, top_k: u32) -> u32 {
    cache_misses_at(experts, slots) + 1 + 2 * top_k
}

/// Where the misses' count sits in the state: after `slot_of`, `expert_of`, `stamp` and the clock.
fn cache_misses_at(experts: u32, slots: u32) -> u32 {
    experts + 2 * slots + 1
}

/// The decode's expert cache of one layer , on the device: for each expert of the step's
/// route, a hit refreshes its slot's stamp, a miss takes the least recently used slot no expert of this step holds (its
/// former expert evicted) and is listed for [`cache_fill`]. Writes `slot_route` (the route with each expert replaced by its
/// slot, the weights kept). Bindings `route, state, slot_route`; one group.
pub fn cache_update(experts: u32, slots: u32, top_k: u32, sg: u32) -> Emitted {
    assert!(slots >= top_k);
    let mut k = Kernel::new(sg, sg);
    let route = k.buffer(0, Elem::U32);
    let st = k.buffer(1, Elem::U32);
    let out = k.buffer(2, Elem::U32);
    let tid = k.local_id();
    let zero = k.u(0);
    let first = k.ieq(tid, zero);
    let (o_slot, o_exp, o_stamp, o_clock) = (0u32, experts, experts + slots, experts + 2 * slots);
    let o_miss = cache_misses_at(experts, slots);
    assert_eq!(o_miss, o_clock + 1);
    k.if_(first, |k| {
        let cl = k.u(o_clock);
        let clock = k.ld(st, cl);
        let one = k.u(1);
        let clock = k.iadd(clock, one);
        k.st(st, cl, clock);
        let z = k.u(0);
        let misses = k.var_u32(z);
        let none = k.u(u32::MAX);
        for s in 0..top_k {
            let sc = k.u(s);
            let e = k.ld(route, sc);
            let os = k.u(o_slot);
            let sa = k.iadd(os, e);
            let slot = k.ld(st, sa);
            let hit = k.ine(slot, none);
            let chosen = k.var_u32(slot);
            k.if_else(
                hit,
                |k| {
                    let ta = k.u(o_stamp);
                    let ta = k.iadd(ta, slot);
                    k.st(st, ta, clock);
                },
                |k| {
                    // The least recently used slot whose stamp is older than this step (free slots hold 0).
                    let big = k.u(u32::MAX);
                    let best = k.var_u32(big);
                    let bz = k.u(0);
                    let bi = k.var_u32(bz);
                    let (z0, one, sl) = (k.u(0), k.u(1), k.u(slots));
                    k.for_(z0, sl, one, |k, j| {
                        let ta = k.u(o_stamp);
                        let ta = k.iadd(ta, j);
                        let t = k.ld(st, ta);
                        let b = k.get(best);
                        let older = k.ult(t, b);
                        let fresh = k.ult(t, clock);
                        let take = k.land(older, fresh);
                        let nb = k.select_u(take, t, b);
                        k.set(best, nb);
                        let i = k.get(bi);
                        let ni = k.select_u(take, j, i);
                        k.set(bi, ni);
                    });
                    let j = k.get(bi);
                    let ea = k.u(o_exp);
                    let ea = k.iadd(ea, j);
                    let old = k.ld(st, ea);
                    let had = k.ine(old, none);
                    k.if_(had, |k| {
                        let oa = k.u(o_slot);
                        let oa = k.iadd(oa, old);
                        let none = k.u(u32::MAX);
                        k.st(st, oa, none);
                    });
                    k.st(st, ea, e);
                    let sa2 = k.u(o_slot);
                    let sa2 = k.iadd(sa2, e);
                    k.st(st, sa2, j);
                    let ta = k.u(o_stamp);
                    let ta = k.iadd(ta, j);
                    k.st(st, ta, clock);
                    let m = k.get(misses);
                    let two = k.u(2);
                    let ma = k.imul(m, two);
                    let base = k.u(o_miss + 1);
                    let ma = k.iadd(base, ma);
                    k.st(st, ma, e);
                    let one = k.u(1);
                    let ma1 = k.iadd(ma, one);
                    k.st(st, ma1, j);
                    let m1 = k.iadd(m, one);
                    k.set(misses, m1);
                    k.set(chosen, j);
                },
            );
            let j = k.get(chosen);
            k.st(out, sc, j);
            let wo = k.u(top_k + s);
            let w = k.ld(route, wo);
            k.st(out, wo, w);
        }
        let m = k.get(misses);
        let mc = k.u(o_miss);
        k.st(st, mc, m);
    });
    done(format!("moe_cache_update_{experts}_c{slots}_k{top_k}"), k, 3)
}

/// The copies of [`cache_update`]'s misses into the device pool: each miss's rows of the two stacks (Q4_0 or int8 copies:
/// the data, then the scales at their offset) from the host's stack (`[experts · n][k]`) to its slot of the pool (the same
/// layout over `slots`). `parts`: per stack `(rows a expert, data words a row, scale words a row, the stack's scale offset in
/// words, the pool's)`. Bindings `state, gate_up stack, gate_up pool, down stack, down pool` (words); groups
/// `top_k · groups_per_miss`.
pub fn cache_fill(experts: u32, slots: u32, top_k: u32, parts: [(u32, u32, u32, u32, u32); 2], groups_per_miss: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let st = k.buffer(0, Elem::U32);
    let bufs = [(k.buffer(1, Elem::U32), k.buffer(2, Elem::U32)), (k.buffer(3, Elem::U32), k.buffer(4, Elem::U32))];
    let g = k.flat_group();
    let lid = k.local_id();
    let gpm = k.u(groups_per_miss);
    let mi = k.udiv(g, gpm);
    let part = k.umod(g, gpm);
    let o_miss = cache_misses_at(experts, slots);
    let mc = k.u(o_miss);
    let count = k.ld(st, mc);
    let live = k.ult(mi, count);
    k.if_(live, |k| {
        let two = k.u(2);
        let pa = k.imul(mi, two);
        let base = k.u(o_miss + 1);
        let pa = k.iadd(base, pa);
        let e = k.ld(st, pa);
        let one = k.u(1);
        let pa1 = k.iadd(pa, one);
        let slot = k.ld(st, pa1);
        let wgc = k.u(WG);
        let start = k.imul(part, wgc);
        let start = k.iadd(start, lid);
        let stride = k.u(groups_per_miss * WG);
        for (i, &(rows, dw, sw, sso, pso)) in parts.iter().enumerate() {
            let (src, dst) = bufs[i];
            for (words, src_base, dst_base) in [(rows * dw, 0u32, 0u32), (rows * sw, sso, pso)] {
                let wc = k.u(words);
                let se = k.imul(e, wc);
                let sb = k.u(src_base);
                let se = k.iadd(se, sb);
                let ds = k.imul(slot, wc);
                let db = k.u(dst_base);
                let ds = k.iadd(ds, db);
                k.for_(start, wc, stride, |k, w| {
                    let a = k.iadd(se, w);
                    let v = k.ld(src, a);
                    let b = k.iadd(ds, w);
                    k.st(dst, b, v);
                });
            }
        }
    });
    let _ = top_k;
    done(format!("moe_cache_fill_{experts}_c{slots}_{}_{}_{}_{}_{}_{}_{}_{}_{}_{}_g{groups_per_miss}", parts[0].0, parts[0].1, parts[0].2, parts[0].3, parts[0].4, parts[1].0, parts[1].1, parts[1].2, parts[1].3, parts[1].4), k, 5)
}

/// The LRU's hit rate of a layer's expert cache by its slots, from the routes of three prompts on Gemma 4 26B-A4B (:
/// a French summary, an English code question, a French chat; their mean): linear between the measured points.
pub fn lru_hit_rate(slots: u32, experts: u32) -> f64 {
    // (slots out of 128 experts, hit rate), top 8.
    const CURVE: [(f64, f64); 8] = [(0.0, 0.0), (8.0, 0.335), (16.0, 0.608), (32.0, 0.807), (48.0, 0.902), (64.0, 0.952), (96.0, 0.986), (128.0, 1.0)];
    let x = slots as f64 * 128.0 / experts.max(1) as f64;
    for w in CURVE.windows(2) {
        let ((x0, y0), (x1, y1)) = (w[0], w[1]);
        if x <= x1 {
            return y0 + (y1 - y0) * (x - x0).max(0.0) / (x1 - x0);
        }
    }
    1.0
}

/// The placement of the expert stacks (decided per machine, e.g. experts_host=last:12 with moe.cache=64,
/// la quantité de vram, la vitesse du pcie »): `layers` stacks of `stack` bytes (`experts` experts, `top_k` a token), `room`
/// bytes of the device's budget left for them, `host_room` of the host's; each candidate `n` of stacks in the host memory gives
/// the pools of those layers the room the others leave (`slots` each, at most every expert), and costs the bus a generated
/// token `n · top_k · (1 − hit(slots)) · stack / experts` bytes (the misses), and a prompt token `n · stack / rows` (the
/// prefill reads the host's stacks once a block of `rows`), weighted by `prompt_weight` (prompt tokens per generated one). The
/// cheapest that fits, ties to the fewest stacks in the host: `(n, slots, bus bytes a generated token, a prompt token)`;
/// `None` when none fits.
#[allow(clippy::too_many_arguments)]
pub fn plan_experts(layers: u32, experts: u32, top_k: u32, stack: u64, room: u64, host_room: u64, rows: u32, prompt_weight: f64) -> Option<(u32, u32, f64, f64)> {
    let per_expert = stack / experts as u64;
    let mut best: Option<(u32, u32, f64, f64, f64)> = None;
    for n in 0..=layers {
        let on_device = (layers - n) as u64 * stack;
        if on_device > room || n as u64 * stack > host_room {
            continue;
        }
        let slots = if n == 0 { 0 } else { (((room - on_device) / (n as u64 * per_expert)) as u32).min(experts) };
        if n > 0 && slots > 0 && slots < top_k {
            continue;
        }
        let miss = if n == 0 { 0.0 } else { 1.0 - lru_hit_rate(slots, experts) };
        let decode = n as f64 * top_k as f64 * miss * per_expert as f64;
        let prefill = n as f64 * stack as f64 / rows.max(1) as f64;
        let cost = decode + prompt_weight * prefill;
        if best.is_none_or(|b| cost < b.4 * 0.999) {
            best = Some((n, slots, decode, prefill, cost));
        }
    }
    best.map(|b| (b.0, b.1, b.2, b.3))
}

// ── LiquidAI's `lfm2_moe` (herbert-metal-q4's `route_lfm` and `moe_add`) ─────

/// The route of `Lfm2MoeSparseMoeBlock.route_tokens_to_experts` from each row's 16-bit scores `[experts]`: `s = h(σ(score))`
/// per expert, the `top_k` best of `s + bias` (f32, the lowest expert on a tie), their `s` divided by `h(h(Σs) + 1e-6)`
/// when `norm` (the sum in f32 from the best down, rounded), times `scale`, each step rounded to the 16-bit format (`h`) as
/// the module's bf16 tensors are; written as [`route`] writes it, in increasing expert order. Bindings `scores, bias (f32
/// [experts]), route`; groups `rows` of `experts` invocations (rounded up to whole subgroups, the ones past the experts
/// never chosen).
pub fn route_lfm(experts: u32, top_k: u32, norm: bool, scale: f32, sg: u32) -> Emitted {
    assert!(top_k >= 1 && top_k <= experts && experts <= 1024 && top_k <= 16);
    let ragged = !experts.is_multiple_of(sg);
    let mut k = Kernel::new(experts.next_multiple_of(sg), sg);
    let scores = k.buffer(0, Elem::U16);
    let bias = k.buffer(1, Elem::F32);
    let out = k.buffer(2, Elem::U32);
    let sig = k.shared(experts, true);
    let choice = k.shared(experts, true);
    let row = k.flat_group();
    let tid = k.local_id();
    let ec = k.u(experts);
    let store = |k: &mut Kernel| {
        let sb = k.imul(row, ec);
        let sa = k.iadd(sb, tid);
        let sh = k.ld(scores, sa);
        let sf = k.half_to_f(sh);
        let sgm = k.sigmoid(sf);
        let sv = k.round_half(sgm);
        k.sst(sig, tid, sv);
        let b = k.ld(bias, tid);
        let cv = k.fadd(sv, b);
        k.sst(choice, tid, cv);
    };
    if ragged {
        let inside = k.ult(tid, ec);
        k.if_(inside, store);
    } else {
        store(&mut k);
    }
    k.barrier();
    let zero_u = k.u(0);
    let first = k.ieq(tid, zero_u);
    k.if_(first, |k| {
        let mut chosen = Vec::new();
        let mut vals = Vec::new();
        for _ in 0..top_k {
            let lowest = k.f(f32::MIN);
            let best = k.var_f32(lowest);
            let z = k.u(0);
            let idx = k.var_u32(z);
            let (z0, one) = (k.u(0), k.u(1));
            k.for_(z0, ec, one, |k, e| {
                let v = k.sld(choice, e);
                let b = k.get(best);
                let gt = k.fgt(v, b);
                let nb = k.select_f(gt, v, b);
                k.set(best, nb);
                let i = k.get(idx);
                let ni = k.select_u(gt, e, i);
                k.set(idx, ni);
            });
            let i = k.get(idx);
            let gone = k.f(-f32::MAX);
            k.sst(choice, i, gone);
            chosen.push(i);
            vals.push(k.sld(sig, i));
        }
        let den = if norm {
            let mut total = vals[0];
            for &v in &vals[1..] {
                total = k.fadd(total, v);
            }
            let total = k.round_half(total);
            let eps = k.f(1e-6);
            let d = k.fadd(total, eps);
            Some(k.round_half(d))
        } else {
            None
        };
        let two_k = k.u(2 * top_k);
        let ob = k.imul(row, two_k);
        for i in 0..top_k as usize {
            let w = match den {
                Some(d) => {
                    let w = k.fdiv(vals[i], d);
                    k.round_half(w)
                }
                None => vals[i],
            };
            let w = if scale != 1.0 {
                let sc = k.f(scale);
                let w = k.fmul(w, sc);
                k.round_half(w)
            } else {
                w
            };
            let mut rank = k.u(0);
            for j in 0..top_k as usize {
                if j != i {
                    let lt = k.ult(chosen[j], chosen[i]);
                    let one = k.u(1);
                    let r1 = k.iadd(rank, one);
                    rank = k.select_u(lt, r1, rank);
                }
            }
            let ea = k.iadd(ob, rank);
            k.st(out, ea, chosen[i]);
            let kc = k.u(top_k);
            let wa = k.iadd(ea, kc);
            let wb = k.f_to_bits(w);
            k.st(out, wa, wb);
        }
    });
    let tag = format!("{}{}", if norm { "" } else { "_nonorm" }, if scale != 1.0 { format!("_s{:08x}", scale.to_bits()) } else { String::new() });
    done(format!("moe_route_lfm_{experts}_k{top_k}{tag}"), k, 3)
}

/// The end of an expert block without a shared expert (`lfm2_moe`) and the residual add, per row: `x = h(x + experts)`.
/// Bindings `experts, x` (16-bit `[rows][d]`); groups `rows`.
pub fn lfm_out(d: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let ex = k.buffer(0, Elem::U16);
    let x = k.buffer(1, Elem::U16);
    let row = k.flat_group();
    let lid = k.local_id();
    let (dc, step) = (k.u(d), k.u(WG));
    let base = k.imul(row, dc);
    k.for_(lid, dc, step, |k, i| {
        let at = k.iadd(base, i);
        let eh = k.ld(ex, at);
        let ef = k.half_to_f(eh);
        let xh = k.ld(x, at);
        let xf = k.half_to_f(xh);
        let y = k.fadd(xf, ef);
        let yh = k.f_to_half(y);
        k.st(x, at, yh);
    });
    done(format!("moe_lfm_out_{d}"), k, 2)
}

#[cfg(test)]
mod tests {
    /// [`route_qwen_rank`] against [`route_qwen`] on the device: 256 experts, top 8, rows of random scores and rows with
    /// many equal scores (16-bit logits collide), the same experts at the same places and the same weights.
    /// Needs a Vulkan device (`HERBERT_VK_TEST_NO_DEVICE=1` skips it): `cargo test --release route_rank -- --nocapture`.
    #[test]
    fn route_rank_matches_the_scan() {
        use crate::vk::context::Gpu;
        use crate::vk::memory::{Arena, Place};
        use crate::vk::pipeline::{Pipeline, Range};
        let gpu = match Gpu::open(std::env::var("HERBERT_VK_TEST_DEVICE").ok().as_deref(), None) {
            Ok(g) => g,
            Err(e) if std::env::var_os("HERBERT_VK_TEST_NO_DEVICE").is_some() => {
                eprintln!("SKIPPED route_rank_matches_the_scan: no Vulkan device ({e})");
                return;
            }
            Err(e) => panic!("no Vulkan device ({e}); HERBERT_VK_TEST_NO_DEVICE=1 skips this test"),
        };
        let (e, k, rows) = (256u32, 8u32, 64usize);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 11) as f32 / (1u64 << 53) as f32 * 8.0 - 4.0 };
        let mut sc: Vec<u16> = Vec::new();
        for r in 0..rows {
            for _ in 0..e {
                let v = rnd();
                // Every other row on a coarse grid: many ties.
                let v = if r % 2 == 1 { (v * 2.0).round() / 2.0 } else { v };
                sc.push(crate::core::half16::from_f32(v));
            }
        }
        let mut arena = Arena::new(&gpu).expect("arena");
        let sb = arena.alloc_with(&gpu, &sc.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>(), Place::Device).expect("scores");
        let ob = arena.alloc(&gpu, (rows * 2 * k as usize * 4) as u64, Place::Device).expect("out");
        let run = |arena: &mut Arena, em: &Emitted| -> Vec<u32> {
            let p = Pipeline::new(&gpu, em).expect("pipeline");
            gpu.run_once(|cb| p.dispatch(&gpu, cb, &[Range::whole(sb), Range::whole(ob)], rows as u32)).expect("run");
            let b = arena.download(&gpu, ob, 0, rows * 2 * k as usize * 4).expect("download");
            p.destroy(&gpu);
            b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        };
        let mut bad = 0;
        // A fixed-width device (e.g. NVIDIA) cannot create an SG16 pipeline.
        // Include the selected width even when neither optional width is available.
        let mut widths = vec![gpu.subgroup];
        for sg in [16u32, 32] {
            if gpu.require_subgroup && (gpu.min_subgroup..=gpu.max_subgroup).contains(&sg) && sg != gpu.subgroup {
                widths.push(sg);
            }
        }
        for sg in widths {
            eprintln!("subgroup {sg}");
            let a = run(&mut arena, &route_qwen(e, k, true, sg));
            for (name, em) in [("rank", route_qwen_rank(e, k, true, sg)), ("sg", route_qwen_sg(e, k, true, sg))] {
                let b = run(&mut arena, &em);
                for r in 0..rows {
                    let (x, y) = (&a[r * 16..r * 16 + 16], &b[r * 16..r * 16 + 16]);
                    if x[..8] != y[..8] {
                        eprintln!("row {r}: DIFFERENT EXPERTS");
                    }
                    if x != y {
                        bad += 1;
                        if bad <= 4 {
                            eprintln!("row {r}: scan ids {:?} w {:?}", &x[..8], x[8..].iter().map(|w| f32::from_bits(*w)).collect::<Vec<_>>());
                            eprintln!("row {r}: {name} ids {:?} w {:?}", &y[..8], y[8..].iter().map(|w| f32::from_bits(*w)).collect::<Vec<_>>());
                        }
                    }
                }
            }
        }
        arena.destroy(&gpu);
        assert_eq!(bad, 0, "{bad} of {rows} rows differ");
    }

    use super::*;

    #[test]
    fn the_hit_rate_follows_the_measured_curve() {
        assert_eq!(lru_hit_rate(0, 128), 0.0);
        assert!((lru_hit_rate(32, 128) - 0.807).abs() < 1e-9);
        assert!((lru_hit_rate(40, 128) - (0.807 + 0.902) / 2.0).abs() < 1e-9);
        assert_eq!(lru_hit_rate(128, 128), 1.0);
    }

    #[test]
    fn the_plan_keeps_every_stack_on_the_device_when_they_fit_and_trades_stacks_for_slots_when_not() {
        let (stack, gib) = (428u64 << 20, 1u64 << 30);
        // Room for every stack: none in the host.
        assert_eq!(plan_experts(30, 128, 8, stack, 13 * gib, 15 * gib, 1024, 1.0).map(|p| (p.0, p.1)), Some((0, 0)));
        // Room for 26 stacks and a little: some in the host, their pools as large as the rest allows.
        let (n, slots, _, _) = plan_experts(30, 128, 8, stack, 11 * gib, 15 * gib, 1024, 1.0).expect("a plan");
        assert!(n >= 4 && slots >= 8, "{n} {slots}");
        // The prompt's weight moves stacks back to the device: fewer in the host than for the decode alone.
        let (nd, _, _, _) = plan_experts(30, 128, 8, stack, 10 * gib, 15 * gib, 1024, 0.0).expect("a plan");
        let (np, _, _, _) = plan_experts(30, 128, 8, stack, 10 * gib, 15 * gib, 1024, 8.0).expect("a plan");
        assert!(np <= nd, "{np} {nd}");
        // No host room: no plan when the device cannot hold them.
        assert_eq!(plan_experts(30, 128, 8, stack, 10 * gib, 0, 1024, 1.0), None);
    }
}

/// Two simultaneous exclusive scans. Low 16 bits count rows, high 16 bits
/// count tiles. One wave per contiguous slice, no storage-buffer readback.
pub fn segments_scan(experts: u32, stride: u32, sg: u32, tile_m: u32) -> Emitted {
    assert!(experts.is_multiple_of(sg) && experts / sg <= sg && tile_m != 0);
    // Qwen3.6 takes eight routes. The two counts must not carry into each other.
    assert!(stride <= 8191);
    let mut k = Kernel::new(experts, sg);
    let lists = k.buffer(0, Elem::U32);
    let segs = k.buffer(1, Elem::U32);
    let pos = k.buffer(2, Elem::U32);
    let sums = k.shared(experts / sg, false);
    let sid = k.subgroup_id();
    let lane = k.lane();
    let wave = k.u(sg);
    let base = k.imul(sid, wave);
    let e = k.iadd(base, lane);
    let cnt = k.ld(lists, e);
    let zero = k.u(0);
    let one = k.u(1);
    let extra = k.u(tile_m-1);
    let bm = k.u(tile_m);
    let plus = k.iadd(cnt, extra);
    let tiles = k.udiv(plus,bm);
    let pack = k.u(65536);
    let high = k.imul(tiles,pack);
    let val = k.iadd(cnt,high);
    let prefix = k.sg_sum_u32(val,true);
    let end = k.iadd(prefix,val);
    let last = k.u(sg-1);
    let write = k.ieq(lane,last);
    k.if_(write, |k| k.sst(sums,sid,end));
    k.barrier_slm();
    let mut total = prefix;
    for i in 0..experts/sg-1 {
        let ix = k.u(i);
        let earlier = k.ult(ix,sid);
        let s = k.sld(sums,ix);
        let v = k.select_u(earlier,s,zero);
        total = k.iadd(total,v);
    }
    let off = k.umod(total,pack);
    let begin = k.udiv(total,pack);
    let finish = k.iadd(begin,tiles);
    let ec = k.u(experts);
    let ci = k.iadd(e,ec);
    let ti = k.iadd(ci,ec);
    k.st(segs,e,off);
    k.st(segs,ci,cnt);
    k.st(segs,ti,finish);
    let map = k.u(3 * experts);
    let two = k.u(2);
    k.for_(begin,finish,one,|k,t|{
        let at = k.imul(t,two);
        let at = k.iadd(map,at);
        let next = k.iadd(at,one);
        let row = k.isub(t,begin);
        k.st(segs,at,e);
        k.st(segs,next,row);
    });
    let sc = k.u(stride);
    let lb = k.imul(e,sc);
    let lb = k.iadd(ec,lb);
    k.for_(zero,cnt,one,|k,p|{
        let at=k.iadd(lb,p);
        let pair=k.ld(lists,at);
        let row=k.iadd(off,p);
        k.st(pos,pair,row);
    });
    done(format!("moe_scan_{experts}_s{stride}_t{tile_m}"), k, 3)
}

/// A group per (token, expert) pair. Copy eight halfs or sixteen bytes per lane.
/// The blockwise scale layout remains [row/16][block][row%16].
pub fn q36_pack_vec(d: u32, top_k: u32, sg: u32, bytes: bool) -> Emitted {
    let wg = 128;
    let mut k = Kernel::new(wg, sg);
    let x = k.buffer(0, Elem::UVec4);
    let pos = k.buffer(1, Elem::U32);
    let xp = k.buffer(2, Elem::UVec4);
    let scales = bytes.then(|| (k.buffer(3, Elem::F32), k.buffer(4, Elem::F32)));
    let pair = k.flat_group();
    let lid = k.local_id();
    let kk = k.u(top_k);
    let row = k.udiv(pair, kk);
    let dst = k.ld(pos, pair);
    let dc = k.u(d / if bytes { 16 } else { 8 });
    let step = k.u(wg);
    let sb = k.imul(row, dc);
    let db = k.imul(dst, dc);
    k.for_(lid, dc, step, |k, i| {
        let a = k.iadd(sb, i);
        let v = k.ld(x, a);
        let b = k.iadd(db, i);
        k.st(xp, b, v);
    });
    if let Some((xs, out)) = scales {
        let blocks = k.u(d / 32);
        let c16 = k.u(16);
        let scale = |k: &mut Kernel, r| {
            let chunk = k.udiv(r, c16);
            let start = k.imul(chunk, blocks);
            let start = k.imul(start, c16);
            let inner = k.umod(r, c16);
            k.iadd(start, inner)
        };
        let src = scale(&mut k, row);
        let dst = scale(&mut k, dst);
        k.for_(lid, blocks, step, |k, b| {
            let b16 = k.imul(b, c16);
            let a = k.iadd(src, b16);
            let v = k.ld(xs, a);
            let b = k.iadd(dst, b16);
            k.st(out, b, v);
        });
    }
    done(format!("q36_pack_v_{}_k{top_k}_{d}", if bytes { 8 } else { 16 }), k, if bytes { 5 } else { 3 })
}

/// Quantize a token once and scatter to all of its experts in one dispatch.
/// The expression and rounding match quant_blocks_u8 exactly.
pub fn q36_scatter(d: u32, top_k: u32, sg: u32) -> Emitted {
    assert!(sg >= 32 && d.is_multiple_of(WG));
    let mut k = Kernel::new(WG, sg);
    let x = k.buffer(0, Elem::U16);
    let pos = k.buffer(1, Elem::U32);
    let xq = k.buffer(2, Elem::U8);
    let xs = k.buffer(3, Elem::F32);
    let row = k.flat_group();
    let lid = k.local_id();
    let dc = k.u(d);
    let step = k.u(WG);
    let base = k.imul(row, dc);
    let kk = k.u(top_k);
    let pair = k.imul(row, kk);
    let c16 = k.u(16);
    let c32 = k.u(32);
    let c0 = k.u(0);
    let lane = k.umod(lid, c32);
    let first = k.ieq(lane, c0);
    let stride = k.u(d / 2);
    let mut targets = Vec::new();
    for slot in 0..top_k {
        let s = k.u(slot);
        let a = k.iadd(pair, s);
        let r = k.ld(pos, a);
        let chunk = k.udiv(r, c16);
        let outer = k.imul(chunk, stride);
        let inner = k.umod(r, c16);
        targets.push((k.imul(r, dc), k.iadd(outer, inner)));
    }
    let tiny = k.f(1e-30);
    let c127 = k.f(127.0);
    let half = k.f(128.5);
    k.for_(lid, dc, step, |k, i| {
        let at = k.iadd(base, i);
        let h = k.ld(x, at);
        let f = k.half_to_f(h);
        let nf = k.fneg(f);
        let a = k.fmax(f, nf);
        let m = if sg == 32 { k.sg_fmax(a) } else { k.sg_fmax_clustered(a, 32) };
        let m2 = k.fmax(m, tiny);
        let inv = k.fdiv(c127, m2);
        let sc = k.fma(f, inv, half);
        let byte = k.f2u(sc);
        for &(dst, _) in &targets {
            let at = k.iadd(dst, i);
            k.st(xq, at, byte);
        }
        k.if_(first, |k| {
            let b = k.udiv(i, c32);
            let b16 = k.imul(b, c16);
            let scale = k.fdiv(m, c127);
            for &(_, dst) in &targets {
                let at = k.iadd(dst, b16);
                k.st(xs, at, scale);
            }
        });
    });
    done(format!("q36_scatter_{d}_k{top_k}"), k, 4)
}

/// Weighted sum over the packed rows, two FP16 values per arithmetic
/// instruction. Every product and every partial sum keeps its own rounding.
/// Input probabilities have already been rounded to half by route_qwen.
pub fn q36_combine(d: u32, top_k: u32, sg: u32, width: u32) -> Emitted {
    assert!(matches!(width, 2 | 8) && d.is_multiple_of(WG * width));
    let mut k = Kernel::new(WG, sg);
    let elem = if width == 8 { Elem::UVec4 } else { Elem::U32 };
    let y = k.buffer(0, elem);
    let route = k.buffer(1, Elem::U32);
    let out = k.buffer(2, elem);
    let pos = k.buffer(3, Elem::U32);
    let g = k.flat_group();
    let per = k.u(d / (WG * width));
    let row = k.udiv(g, per);
    let b = k.umod(g, per);
    let lid = k.local_id();
    let wgc = k.u(WG);
    let i = k.imul(b, wgc);
    let i = k.iadd(i, lid);
    let dc = k.u(d / width);
    let kk = k.u(top_k);
    let two_k = k.u(2 * top_k);
    let base = k.imul(row, two_k);
    let pb = k.imul(row, kk);
    let sixteen = k.u(16);
    let mut acc = [k.h2_zero(); 4];
    for s in 0..top_k {
        let sc = k.u(s);
        let pi = k.iadd(pb, sc);
        let prow = k.ld(pos, pi);
        let at = k.imul(prow, dc);
        let at = k.iadd(at, i);
        let value = k.ld(y, at);
        let wo = k.u(top_k + s);
        let wa = k.iadd(base, wo);
        let wb = k.ld(route, wa);
        let wf = k.bits_to_f(wb);
        let h = k.f_to_half(wf);
        let hi = k.shl(h, sixteen);
        let pair = k.or(h, hi);
        let w = k.h2_from_bits(pair);
        for j in 0..width / 2 {
            let v = if width == 2 { value } else { k.comp(value, j) };
            let v = k.h2_from_bits(v);
            let prod = k.h2_mul(v, w);
            let prod = k.no_contract(prod);
            acc[j as usize] = k.h2_add_rounded(acc[j as usize], prod);
        }
    }
    let base = k.imul(row, dc);
    let at = k.iadd(base, i);
    let value = if width == 2 { k.h2_bits(acc[0]) } else {
        let words = acc.map(|v| k.h2_bits(v));
        k.uvec4(words)
    };
    k.st(out, at, value);
    done(format!("q36_combine_{d}_k{top_k}_v{width}"), k, 4)
}
