//! Split a single query's key range across eight warps, then merge online softmax states.
use super::{kernels::done, types::Emitted};
use crate::spv::{Elem, Kernel};

pub fn attention(sliding: bool) -> Emitted {
    const WARPS: u32 = 8;
    let mut k = Kernel::new(32 * WARPS, 32);
    let query = k.buffer(0, Elem::F32);
    let keys = k.buffer(1, Elem::F32);
    let values = k.buffer(2, Elem::F32);
    let sinks = k.buffer(3, Elem::F32);
    let output = k.buffer(4, Elem::F32);
    let state = k.buffer(5, Elem::U32);
    let scratch = k.shared(66 * WARPS, true);
    let head = k.flat_group();
    let warp = k.subgroup_id();
    let lane = k.lane();
    let zero = k.u(0);
    let one = k.u(1);
    let warps = k.u(WARPS);
    let dim = k.u(64);
    let stride = k.u(66);
    let first_warp = k.ieq(warp, zero);
    let first_lane = k.ieq(lane, zero);
    let pos = k.ld(state, zero);
    let end = k.iadd(pos, one);
    let first = if sliding {
        let span = k.u(128);
        let short = k.ult(end, span);
        let from = k.isub(end, span);
        k.select_u(short, zero, from)
    } else {
        zero
    };
    let start = k.iadd(first, warp);
    let row = k.imul(head, dim);
    let half = k.u(32);
    let offsets = [lane, k.iadd(lane, half)];
    let indices = offsets.map(|d| k.iadd(row, d));
    let q = indices.map(|i| k.ld(query, i));
    let heads = k.u(8);
    let kv = k.udiv(head, heads);
    let sink = k.ld(sinks, head);
    let z = k.f(0.);
    let unit = k.f(1.);
    // Use the sink as a shared lower bound but count it only in warp 0.
    let initial = k.select_f(first_warp, unit, z);
    let max = k.var_f32(sink);
    let denom = k.var_f32(initial);
    let partial = [k.var_f32(z), k.var_f32(z)];
    let scale = k.f(0.125);
    k.for_(start, end, warps, |k, t| {
        let slot = k.imul(t, heads);
        let slot = k.iadd(slot, kv);
        let base = k.imul(slot, dim);
        let at = offsets.map(|v| k.iadd(base, v));
        let key = at.map(|idx| k.ld(keys, idx));
        let dot = k.fmul(key[0], q[0]);
        let dot = k.fma(key[1], q[1], dot);
        let dot = k.sg_fadd(dot);
        let score = k.fmul(dot, scale);
        let old = k.get(max);
        let next = k.fmax(old, score);
        let change = k.fsub(old, next);
        let keep = k.exp(change);
        let logit = k.fsub(score, next);
        let prob = k.exp(logit);
        k.set(max, next);
        let d = k.get(denom);
        let d = k.fma(d, keep, prob);
        k.set(denom, d);
        for j in 0..2 {
            let v = k.ld(values, at[j]);
            let prior = k.get(partial[j]);
            let prior = k.fmul(prior, keep);
            let sum = k.fma(v, prob, prior);
            k.set(partial[j], sum);
        }
    });
    let base = k.imul(warp, stride);
    k.if_(first_lane, |k| {
        let m = k.get(max);
        let d = k.get(denom);
        let at = k.iadd(base, dim);
        k.sst(scratch, at, m);
        let at = k.iadd(at, one);
        k.sst(scratch, at, d);
    });
    for j in 0..2 {
        let at = k.iadd(base, offsets[j]);
        let v = k.get(partial[j]);
        k.sst(scratch, at, v);
    }
    k.shared_barrier();
    k.if_(first_warp, |k| {
        let mut m = sink;
        for i in 0..WARPS {
            let at = k.u(i * 66 + 64);
            let local = k.sld(scratch, at);
            m = k.fmax(m, local);
        }
        let mut d = z;
        let mut sums = [z; 2];
        for i in 0..WARPS {
            let at = k.u(i * 66 + 64);
            let local = k.sld(scratch, at);
            let delta = k.fsub(local, m);
            let weight = k.exp(delta);
            let at = k.iadd(at, one);
            let local = k.sld(scratch, at);
            d = k.fma(local, weight, d);
            for j in 0..2 {
                let base = k.u(i * 66);
                let idx = k.iadd(base, offsets[j]);
                let v = k.sld(scratch, idx);
                sums[j] = k.fma(v, weight, sums[j]);
            }
        }
        for j in 0..2 {
            let v = k.fdiv(sums[j], d);
            k.st(output, indices[j], v);
        }
    });
    done(format!("gpt_oss_split_attention_{sliding}"), k, 6)
}
