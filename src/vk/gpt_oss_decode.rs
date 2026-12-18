//! Single-token GPT-OSS experts, following llama.cpp CUDA's MXFP4 × Q8_1
//! MMVQ arithmetic. The checkpoint uses adjacent E2M1 nibbles, so we arrange
//! the activation bytes once, before traversing all the rows of an expert.

use super::{kernels::done, types::Emitted};
use crate::{
    model::gpt_oss::WIDTH,
    spv::{Buf, Elem, Kernel},
};
use rspirv::spirv::Word;

const CHANNELS: u32 = WIDTH as u32;
const BLOCKS: u32 = CHANNELS / 32;

/// Dispatch 90 groups for gate/up or 4 × 90 for down. Binding 0 is the F32
/// input. Binding 1 receives three planes of 16 bytes per block, shared by
/// all rows. Two planes contain the s8 values and the last holds the FP16
/// scale. Symmetric MXFP4 has no zero point, so Q8_1's scaled sum is unused.
pub fn pack(subgroup: u32) -> Emitted {
    let mut k = Kernel::new(subgroup.max(32), subgroup);
    let input = k.buffer(0, Elem::F32);
    let output = k.buffer(1, Elem::U8);
    let block = k.flat_group();
    let local = k.local_id();
    let mask = k.u(31);
    let lane = k.and(local, mask);
    let width = k.u(32);
    let base = k.imul(block, width);
    let at = k.iadd(base, lane);
    let x = k.ld(input, at);
    let neg = k.fneg(x);
    let mag = k.fmax(x, neg);
    let scratch = k.shared(k.subgroups() + 1, true);
    let max = k.wg_reduce(mag, scratch, true);
    let limit = k.f(127.);
    let d = k.fdiv(max, limit);
    let zero_f = k.f(0.);
    let one_f = k.f(1.);
    let all_zero = k.feq(max, zero_f);
    let denom = k.select_f(all_zero, one_f, d);
    let count = k.u(BLOCKS);
    let row = k.udiv(block, count);
    let col = k.umod(block, count);
    let pitch = k.u(3 * BLOCKS);
    let first = k.imul(row, pitch);
    let plane = k.iadd(first, col);
    let four = k.u(4);
    let base = k.shl(plane, four);
    // A wave64 duplicates the inputs for the reduction, but writes once.
    let active = k.ult(local, width);
    k.if_(active, |k| {
        // quantize_q8_1 uses roundf(x / d), including ties away from zero.
        // Comparing the fraction avoids rounding 0.49999997 + 0.5 to 1.
        let scaled = k.fdiv(mag, denom);
        let int = k.f2u(scaled);
        let whole = k.u2f(int);
        let frac = k.fsub(scaled, whole);
        let half = k.f(0.5);
        let below = k.fgt(half, frac);
        let one = k.u(1);
        let next = k.iadd(int, one);
        let q = k.select_u(below, int, next);
        let zero = k.u(0);
        let minus = k.isub(zero, q);
        let negative = k.fgt(zero_f, x);
        let signed = k.select_u(negative, minus, q);

        // Match each weight word's low four nibbles, then its high four.
        // Within a group of eight the order is 0,2,4,6,1,3,5,7.
        let eight = k.u(8);
        let group = k.udiv(lane, eight);
        let three = k.u(3);
        let pair = k.shr(lane, one);
        let pair = k.and(pair, three);
        let odd = k.and(lane, one);
        let parity = k.imul(odd, four);
        let within = k.iadd(parity, pair);
        let offset = k.imul(group, eight);
        let offset = k.iadd(offset, within);
        let sixteen = k.u(16);
        let other = k.udiv(offset, sixteen);
        let stride = k.u(16 * BLOCKS);
        let other = k.imul(other, stride);
        let offset = k.umod(offset, sixteen);
        let at = k.iadd(base, other);
        let at = k.iadd(at, offset);
        k.st(output, at, signed);

        let first = k.ult(lane, sixteen);
        k.if_(first, |k| {
            let header = k.u(32 * BLOCKS);
            let at = k.iadd(base, header);
            let at = k.iadd(at, lane);
            // Write the entire aligned record. Only the low half of the
            // first word is needed by the projection.
            let d16 = k.f_to_f16_hw(d);
            let byte = k.and(lane, three);
            let shift = k.shl(byte, three);
            let value = k.shr(d16, shift);
            let first_word = k.ult(lane, four);
            let value = k.select_u(first_word, value, zero);
            k.st(output, at, value);
        });
    });
    done("gpt_oss_decode_mmvq_pack", k, 2)
}

/// Expand eight E2M1 values to two words of signed bytes. All magnitudes
/// fit in four bits. Use a guard bit per byte for conditional negation so
/// that negative zero cannot carry into its neighbour.
pub(super) fn expand(k: &mut Kernel, codes: Word) -> [Word; 2] {
    let seven = k.u(0x7777_7777);
    let one = k.u(0x1111_1111);
    let high = k.u(0x4444_4444);
    let sign = k.u(0x8888_8888);
    let two = k.u(2);
    let three = k.u(3);
    let four = k.u(4);
    let fifteen = k.u(15);
    // m + (m >= 4 ? m & 3 : 0) + (m == 7 ? 2 : 0).
    let m = k.and(codes, seven);
    let top = k.and(m, high);
    let top = k.shr(top, two);
    let mask = k.imul(top, three);
    let extra = k.and(mask, m);
    let inc = k.iadd(m, one);
    let carry = k.and(inc, sign);
    let bonus = k.shr(carry, two);
    let level = k.iadd(m, extra);
    let level = k.iadd(level, bonus);
    let neg = k.and(codes, sign);
    let neg = k.shr(neg, three);
    let mask = k.imul(neg, fifteen);
    let flipped = k.xor(level, mask);
    let nibble = k.u(0x0f0f_0f0f);
    let guard = k.u(0x8080_8080);
    let high_value = k.shr(flipped, four);
    let high_mask = k.shr(mask, four);
    [(flipped, mask), (high_value, high_mask)].map(|(value, mask)| {
        let value = k.and(value, nibble);
        let value = k.or(value, guard);
        let mask = k.and(mask, nibble);
        let value = k.isub(value, mask);
        k.xor(value, guard)
    })
}

/// One full 32-element dot in signed integer arithmetic. The largest
/// possible magnitude is 32 × 12 × 127 = 48,768.
fn block_dot(k: &mut Kernel, weights: Word, x: [Word; 2]) -> Word {
    let mut acc = k.u(0);
    for j in 0..4 {
        let codes = k.comp(weights, j);
        for (i, w) in expand(k, codes).into_iter().enumerate() {
            let q = k.comp(x[(j / 2) as usize], (j % 2) * 2 + i as u32);
            let partial = k.sdot4x8(w, q);
            acc = k.iadd(acc, partial);
        }
    }
    k.s2f(acc)
}

/// One exponent byte per 32 weights, including odd rows whose first
/// exponent lives in the high half of a word. Return E8M0 × 0.5 to undo
/// the doubling in `expand`.
fn weight_scale(k: &mut Kernel, scales: Buf, block: Word) -> Word {
    let two = k.u(2);
    let three = k.u(3);
    let word = k.shr(block, two);
    let data = k.ld(scales, word);
    let byte = k.and(block, three);
    let shift = k.shl(byte, three);
    let shifted = k.shr(data, shift);
    let mask = k.u(255);
    let e = k.and(shifted, mask);
    let zero = k.u(0);
    let tiny = k.ieq(e, zero);
    let exp = k.u(23);
    let normal = k.shl(e, exp);
    let subnormal = k.u(0x0040_0000);
    let bits = k.select_u(tiny, subnormal, normal);
    let scale = k.bits_to_f(bits);
    let half = k.f(0.5);
    k.fmul(scale, half)
}

fn swiglu(k: &mut Kernel, gate: Word, up: Word) -> Word {
    let upper = k.f(7.);
    let lower = k.f(-7.);
    let gate = k.fmin(gate, upper);
    let up = k.fmax(up, lower);
    let up = k.fmin(up, upper);
    let alpha = k.f(-1.702);
    let scaled = k.fmul(gate, alpha);
    let exp = k.exp(scaled);
    let one = k.f(1.);
    let denom = k.fadd(one, exp);
    let silu = k.fdiv(gate, denom);
    let up = k.fadd(up, one);
    k.fmul(silu, up)
}

/// Dispatch four routes × output width / rows_per_group. Each subgroup
/// produces one output. Bindings are the MXFP4 weights, E8M0 scales,
/// packed input, F32 bias, F32 output and expert IDs, like project_routed.
/// Gate/up can emit 5760 interleaved rows or fuse SwiGLU into 2880 rows.
/// Down reads one input per route and always emits 2880 rows.
pub fn project(gate: bool, subgroup: u32, rows_per_group: u32, fused: bool) -> Emitted {
    assert!(matches!(rows_per_group, 1 | 2 | 4 | 8));
    let paired = gate && fused;
    let rows = if gate { 2 * CHANNELS } else { CHANNELS };
    let outputs = if paired { CHANNELS } else { rows };
    assert_eq!(outputs % rows_per_group, 0);
    let mut k = Kernel::new(subgroup * rows_per_group, subgroup);
    let weights = k.buffer(0, Elem::UVec4);
    let scales = k.buffer(1, Elem::U32);
    let input = k.buffer(2, Elem::UVec4);
    let bias = k.buffer(3, Elem::F32);
    let output = k.buffer(4, Elem::F32);
    let ids = k.buffer(5, Elem::U32);

    let group = k.flat_group();
    let step = k.u(rows_per_group);
    let first = k.imul(group, step);
    let sg = k.subgroup_id();
    let index = k.iadd(first, sg);
    let width = k.u(outputs);
    let slot = k.udiv(index, width);
    let row = k.umod(index, width);
    let expert = k.ld(ids, slot);
    let first = k.imul(expert, width);
    let row = k.iadd(first, row);
    let zero = k.u(0);
    let one = k.u(1);
    let row = if paired { k.shl(row, one) } else { row };
    let blocks = k.u(BLOCKS);
    let stride = k.u(3 * BLOCKS);
    let x_base = if gate { zero } else { k.imul(slot, stride) };
    let base = k.imul(row, blocks);
    let lane = k.lane();
    let step = k.u(subgroup);
    let init = k.f(0.);
    let acc = k.var_f32(init);
    let up = paired.then(|| k.var_f32(init));
    k.for_(lane, blocks, step, |k, b| {
        // Each plane spans consecutive lanes. Gate and up reuse both
        // activation vectors and the scale without a second global load.
        let x0 = k.iadd(x_base, b);
        let x1 = k.iadd(x0, blocks);
        let ds = k.iadd(x1, blocks);
        let x = [k.ld(input, x0), k.ld(input, x1)];
        let ds = k.ld(input, ds);
        let ds = k.comp(ds, 0);
        let d = k.ieee_f16(ds, false);
        let block = k.iadd(base, b);
        let project = |k: &mut Kernel, block, acc| {
            let w = k.ld(weights, block);
            let s = weight_scale(k, scales, block);
            let scale = k.fmul(s, d);
            let dot = block_dot(k, w, x);
            let prior = k.get(acc);
            let sum = k.fma(dot, scale, prior);
            k.set(acc, sum);
        };
        project(k, block, acc);
        if let Some(up) = up {
            let block = k.iadd(block, blocks);
            project(k, block, up);
        }
    });
    let sum = k.get(acc);
    let sum = k.sg_fadd(sum);
    let up = up.map(|v| {
        let sum = k.get(v);
        k.sg_fadd(sum)
    });
    let first = k.ieq(lane, zero);
    k.if_(first, |k| {
        let b = k.ld(bias, row);
        let sum = k.fadd(sum, b);
        let value = if let Some(up) = up {
            let next = k.iadd(row, one);
            let b = k.ld(bias, next);
            let up = k.fadd(up, b);
            swiglu(k, sum, up)
        } else {
            sum
        };
        k.st(output, index, value);
    });
    done(
        format!("gpt_oss_decode_mmvq_gate{gate}_fused{paired}_r{rows_per_group}"),
        k,
        6,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use rspirv::{dr::load_words, spirv::Op};

    #[test]
    fn mmvq_converts_only_complete_signed_blocks() {
        for sg in [16, 32, 64] {
            let pack = pack(sg);
            assert_eq!(pack.bindings, 2);
            load_words(&pack.words).unwrap();
            for (gate, fused, dots) in [(true, true, 2), (true, false, 1), (false, false, 1)] {
                let shader = project(gate, sg, 4, fused);
                assert_eq!(shader.bindings, 6);
                let module = load_words(&shader.words).unwrap();
                let mut partials = 0;
                let mut conversions = 0;
                for inst in module.all_inst_iter() {
                    match inst.class.opcode {
                        Op::SDot => partials += 1,
                        Op::ConvertSToF => {
                            assert_eq!(partials, 8);
                            partials = 0;
                            conversions += 1;
                        }
                        _ => {}
                    }
                }
                assert_eq!(conversions, dots);
                assert_eq!(partials, 0);
            }
        }
    }
}
