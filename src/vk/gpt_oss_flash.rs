//! Single-pass 16-query attention for the first 256 positions. The causal
//! mask and the normalization sink are applied to the scores before PV.
use super::{kernels::done, types::Emitted};
use crate::spv::{CoopElem, Elem, Kernel};

pub fn pack() -> Emitted {
    let mut k = Kernel::new(128, 32);
    let inputs = [0, 1, 2].map(|i| k.buffer(i, Elem::F32));
    let out = k.buffer(3, Elem::U16);
    let i = k.global_id();
    let x = k.ld(inputs[0], i);
    let x = k.f_to_f16_hw(x);
    k.st(out, i, x);
    let n = k.u(256 * 512);
    let valid = k.ult(i, n);
    k.if_(valid, |k| {
        for j in 0..2 {
            let start = k.u(256 * (4096 + j * 512));
            let at = k.iadd(start, i);
            let x = k.ld(inputs[1 + j as usize], i);
            let x = k.f_to_f16_hw(x);
            k.st(out, at, x);
        }
    });
    done("gpt_oss_flash_pack", k, 4)
}

pub fn attention(sliding: bool) -> Emitted {
    let mut k = Kernel::new(256, 32);
    k.vulkan_memory_model();
    let input = k.buffer(0, Elem::U16);
    let sinks = k.buffer(1, Elem::F32);
    let out = k.buffer(2, Elem::F32);
    let scores = k.shared(16 * 256, true);
    let probs = k.shared(16 * 128, false);
    let ta = k.coopmat_type(CoopElem::F16, 16, 16, 0);
    let tb = k.coopmat_type(CoopElem::F16, 16, 16, 1);
    let tc = k.coopmat_type(CoopElem::F32, 16, 16, 2);
    let group = k.flat_group();
    let warp = k.subgroup_id();
    let thread = k.local_id();
    let heads = k.u(64);
    let ratio = k.u(8);
    let head = k.umod(group, heads);
    let kv = k.udiv(head, ratio);
    let kv = k.imul(kv, heads);
    let tile = k.udiv(group, heads);
    let sixteen = k.u(16);
    let q0 = k.imul(tile, sixteen);
    let q_pitch = k.u(4096);
    let q_base = k.imul(q0, q_pitch);
    let d = k.imul(head, heads);
    let q_base = k.iadd(q_base, d);
    let k_base = k.u(256 * 4096);
    let k_base = k.iadd(k_base, kv);
    let v_base = k.u(256 * (4096 + 512));
    let v_base = k.iadd(v_base, kv);
    let zero = k.coopmat_zero(tc);
    let queries = [0, 16, 32, 48].map(|d| {
        let d = k.u(d);
        let at = k.iadd(q_base, d);
        k.coop_load(ta, input, at, false, 4096)
    });
    for half in 0..2 {
        let shift = k.u(half * 8);
        let chunk = k.iadd(warp, shift);
        let col = k.imul(chunk, sixteen);
        let stride = k.u(512);
        let base = k.imul(col, stride);
        let base = k.iadd(k_base, base);
        let mut acc = zero;
        for (j, &query) in queries.iter().enumerate() {
            let off = k.u(j as u32 * 16);
            let at = k.iadd(base, off);
            let key = k.coop_load(tb, input, at, true, 512);
            acc = k.coop_muladd(tc, query, key, acc);
        }
        k.coop_store_shared(scores, col, acc, 256);
    }
    k.shared_barrier();
    // Two independent query rows per warp, sixteen keys per lane.
    let row = k.udiv(thread, sixteen);
    let lane = k.umod(thread, sixteen);
    let two = k.u(2);
    let pair = k.imul(lane, two);
    let pitch = k.u(256);
    let start = k.imul(row, pitch);
    let pos = k.iadd(q0, row);
    let end = k.u(1);
    let end = k.iadd(pos, end);
    let scale = k.f(0.125);
    let neg = k.f(-1.0e30);
    let sink = k.ld(sinks, head);
    let mut max = sink;
    let values = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| {
        [0, 1].map(|j| {
            let offset = k.u(i * 32 + j);
            let col = k.iadd(pair, offset);
            let at = k.iadd(start, col);
            let score = k.sld(scores, at);
            let score = k.fmul(score, scale);
            let mut ok = k.ult(col, end);
            if sliding {
                let window = k.u(128);
                let limit = k.iadd(col, window);
                let inside = k.ult(pos, limit);
                ok = k.land(ok, inside);
            }
            let score = k.select_f(ok, score, neg);
            max = k.fmax(max, score);
            score
        })
    });
    let max = k.sg_fmax_clustered(max, 16);
    let mut total = k.f(0.);
    let weights = values.map(|pair| {
        pair.map(|score| {
            let v = k.fsub(score, max);
            let v = k.exp(v);
            total = k.fadd(total, v);
            v
        })
    });
    let total = k.sg_fadd_clustered(total, 16);
    let delta = k.fsub(sink, max);
    let extra = k.exp(delta);
    let total = k.fadd(total, extra);
    let one = k.f(1.);
    let inv = k.fdiv(one, total);
    let first = k.udiv(start, two);
    let first = k.iadd(first, lane);
    for (i, pair) in weights.iter().enumerate() {
        let lo = k.fmul(pair[0], inv);
        let hi = k.fmul(pair[1], inv);
        let packed = k.pack_half2(lo, hi);
        let offset = k.u(i as u32 * 16);
        let at = k.iadd(first, offset);
        k.sst(probs, at, packed);
    }
    k.shared_barrier();
    let four = k.u(4);
    let live = k.ult(warp, four);
    k.if_(live, |k| {
        let col = k.imul(warp, sixteen);
        let base = k.iadd(v_base, col);
        let mut acc = zero;
        for j in 0..16 {
            let off = k.u(j * 8);
            let p = k.coop_load_shared(ta, probs, off, false, 128);
            let off = k.u(j * 16 * 512);
            let at = k.iadd(base, off);
            let v = k.coop_load(tb, input, at, false, 512);
            acc = k.coop_muladd(tc, p, v, acc);
        }
        let at = k.iadd(q_base, col);
        k.coop_store(out, at, acc, 4096);
    });
    done(format!("gpt_oss_flash_{sliding}"), k, 3)
}
