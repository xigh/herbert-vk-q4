//! Native persistent K/V for Qwen4. A row is 256 contiguous biased i8
//! values and eight FP16 scales. The 272-byte stride preserves 16B alignment.
//! The halfword stores have one owner each. Readers take the same logical
//! eight-value index as the FP16 uvec4 path, including noncontiguous QSA rows.
use crate::spv::{Buf, Kernel};
use rspirv::spirv::Word;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Layout {
    Fp16,
    Byte,
    Pair,
}

impl Layout {
    pub(super) fn compact(self) -> bool {
        self != Self::Fp16
    }
    pub(super) fn suffix(self) -> &'static str {
        match self {
            Self::Fp16 => "",
            Self::Byte => "_kv8",
            Self::Pair => "_kv8p",
        }
    }
}

pub(super) fn append(k: &mut Kernel, dst: Buf, index: Word, half: Word, layout: Layout) {
    // All 256 invocations enter together, one head per group. A wave64
    // contains two independent blocks. Keep zero rows representable.
    let x = k.half_to_f(half);
    let abs = k.fabs(x);
    let peak = if k.subgroup() == 32 {
        k.sg_fmax(abs)
    } else {
        k.sg_fmax_clustered(abs, 32)
    };
    let limit = k.f(127.);
    let scale = k.fdiv(peak, limit);
    let bits = k.f_to_f16_fast(scale);
    let d = k.half_to_f(bits);
    let zero = k.f(0.);
    let one = k.f(1.);
    let nonzero = k.fgt(d, zero);
    let safe = k.select_f(nonzero, d, one);
    let m = k.fdiv(abs, safe);
    let h = k.f(0.5);
    let rounded = k.fadd(m, h);
    let clipped = k.fmin(rounded, limit);
    let mag = k.f2u(clipped);
    let bias = k.u(127);
    let plus = k.iadd(bias, mag);
    let minus = k.isub(bias, mag);
    let neg = k.fgt(zero, x);
    let byte = k.select_u(neg, minus, plus);
    let lane = k.lane();
    let u1 = k.u(1);
    // Group [x0,x2,x1,x3] so each pair of low bytes is adjacent in channel order.
    let distance = k.u(if layout == Layout::Pair { 2 } else { 1 });
    let odd = k.or(lane, distance);
    let neighbour = k.sg_shuffle(byte, odd);
    let eight = k.u(8);
    let high = k.shl(neighbour, eight);
    let pair = k.or(byte, high);
    let row = k.shr(index, eight);
    let stride = k.u(136);
    let base = k.imul(row, stride);
    let mask = k.u(255);
    let col = k.and(index, mask);
    let u0 = k.u(0);
    let low = k.and(col, distance);
    let writer = k.ieq(low, u0);
    k.if_(writer, |k| {
        let c = k.shr(col, u1);
        let c = if layout == Layout::Pair {
            let extra = k.and(col, u1);
            k.or(c, extra)
        } else {
            c
        };
        let at = k.iadd(base, c);
        k.st(dst, at, pair);
    });
    let bmask = k.u(31);
    let sub = k.and(col, bmask);
    let first = k.ieq(sub, u0);
    k.if_(first, |k| {
        let shift = k.u(5);
        let block = k.shr(col, shift);
        let off = k.u(128);
        let start = k.iadd(base, off);
        let at = k.iadd(start, block);
        k.st(dst, at, bits);
    });
}

/// Expand eight channels to a register uvec4. The cooperative path writes
/// this to its existing LDS tile. Split attention consumes it immediately.
pub(super) fn load(k: &mut Kernel, src: Buf, chunk: Word, layout: Layout) -> Word {
    if !layout.compact() {
        return k.ld(src, chunk);
    }
    let five = k.u(5);
    let row = k.shr(chunk, five);
    let step = k.u(68);
    let base = k.imul(row, step);
    let mask = k.u(31);
    let c = k.and(chunk, mask);
    let one = k.u(1);
    let offset = k.shl(c, one);
    let a = k.iadd(base, offset);
    let b = k.iadd(a, one);
    let words = [k.ld(src, a), k.ld(src, b)];
    let scale0 = k.u(64);
    let three = k.u(3);
    let s = k.shr(c, three);
    let si = k.iadd(base, scale0);
    let si = k.iadd(si, s);
    let scales = k.ld(src, si);
    let four = k.u(4);
    let upper = k.and(c, four);
    let two = k.u(2);
    let shift = k.shl(upper, two);
    let scale = k.shr(scales, shift);
    if layout == Layout::Pair {
        // Binary16 numbers in [1024, 2048) have unit spacing. Inject
        // the biased byte as the fraction and subtract 1024 + 127.
        let mask = k.u(0x00ff_00ff);
        let exp = k.u(0x6400_6400);
        let bias = k.u(0x647f_647f);
        let bias = k.h2_from_bits(bias);
        let d = k.half_to_f(scale);
        let d = k.pack_half2(d, d);
        let d = k.h2_from_bits(d);
        let eight = k.u(8);
        let mut pairs = [0; 4];
        for (i, pair) in pairs.iter_mut().enumerate() {
            let w = words[i / 2];
            let w = if i % 2 == 0 { w } else { k.shr(w, eight) };
            let bytes = k.and(w, mask);
            let xy = k.or(bytes, exp);
            let xy = k.h2_from_bits(xy);
            let q = k.h2_sub(xy, bias);
            let v = k.h2_mul(q, d);
            let v = k.h2_finite(v);
            *pair = k.h2_bits(v);
        }
        return k.uvec4(pairs);
    }
    let d = k.half_to_f(scale);
    let mask = k.u(255);
    let bias = k.f(127.);
    let min = k.f(-65504.);
    let max = k.f(65504.);
    let mut pairs = [0; 4];
    for (i, pair) in pairs.iter_mut().enumerate() {
        let mut v = [0; 2];
        for (j, out) in v.iter_mut().enumerate() {
            let sh = k.u((16 * (i % 2) + 8 * j) as u32);
            let word = k.shr(words[i / 2], sh);
            let code = k.and(word, mask);
            let q = k.u2f(code);
            let q = k.fsub(q, bias);
            let value = k.fmul(q, d);
            let value = k.fmin(value, max);
            *out = k.fmax(value, min);
        }
        // RADV may lower PackHalf2x16 to v_cvt_pk_rtz_f16_f32.
        // Match the round-to-nearest reference even for a fractional product.
        let lo = k.f_to_f16_fast(v[0]);
        let hi = k.f_to_f16_fast(v[1]);
        let sixteen = k.u(16);
        let hi = k.shl(hi, sixteen);
        *pair = k.or(lo, hi);
    }
    k.uvec4(pairs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{
        bf16::as_bytes,
        half16::{from_f32, to_f32},
    };
    use crate::spv::Elem;
    use crate::vk::{
        context::Gpu,
        kernels::done,
        memory::{Arena, Place},
        pipeline::{Pipeline, Range},
        types::Emitted,
    };

    fn codec(sg: u32, encode: bool, layout: Layout) -> Emitted {
        let n = if encode { 256 } else { 32 };
        let mut k = Kernel::new(n.max(sg), sg);
        let src = k.buffer(0, if encode { Elem::U16 } else { Elem::U32 });
        let dst = k.buffer(1, if encode { Elem::U16 } else { Elem::UVec4 });
        let g = k.flat_group();
        let stride = k.u(n.max(sg));
        let base = k.imul(g, stride);
        let lid = k.local_id();
        let i = k.iadd(base, lid);
        if encode {
            let v = k.ld(src, i);
            append(&mut k, dst, i, v, layout);
        } else {
            let v = load(&mut k, src, i, layout);
            k.st(dst, i, v);
        }
        done(
            format!(
                "kv8{}_{}",
                layout.suffix(),
                if encode { "pack" } else { "read" }
            ),
            k,
            2,
        )
    }

    #[test]
    fn kv8_emit() {
        for (sg, layout) in [
            (32, Layout::Byte),
            (64, Layout::Byte),
            (32, Layout::Pair),
            (64, Layout::Pair),
        ] {
            for encode in [true, false] {
                let module = codec(sg, encode, layout);
                assert!(module.words.len() > 64);
                if let Some(dir) = std::env::var_os("KV8_DUMP") {
                    crate::spv::dump(
                        Some(std::path::Path::new(&dir)),
                        &module.name,
                        &module.words,
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a reserved Radeon with wave32/64"]
    fn kv8_radeon() {
        let gpu = Gpu::open(None, None).unwrap();
        let mut arena = Arena::new(&gpu).unwrap();
        // Exercise all scales from zero to the largest finite FP16 value.
        let rows = 256;
        let mut seed = 0x613bf9u32;
        let raw: Vec<u16> = (0..rows * 256)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let scale = match i / 32 {
                    0 => 0.,
                    1 => 65504.,
                    2 => 0.00000006,
                    3 => 127.,
                    b => 2.0_f32.powi((b % 37) as i32 - 21),
                };
                let t = if i % 32 == 0 {
                    1.0
                } else if i / 32 == 3 {
                    (i % 32) as f32 / 127. - 0.5
                } else {
                    (seed as i32 as f32) / 2147483648.
                };
                from_f32(t * scale)
            })
            .collect();
        let bytes = rows * 272;
        let input = arena
            .alloc_with(&gpu, as_bytes(&raw), Place::Device)
            .unwrap();
        let packed = arena.alloc(&gpu, bytes as u64, Place::Device).unwrap();
        let result = arena
            .alloc(&gpu, (raw.len() * 2) as u64, Place::Device)
            .unwrap();
        let mut first = None;
        for (sg, layout) in [
            (32, Layout::Byte),
            (64, Layout::Byte),
            (32, Layout::Pair),
            (64, Layout::Pair),
        ] {
            arena.zero(&gpu, packed).unwrap();
            arena.zero(&gpu, result).unwrap();
            for (enc, src, dst, groups) in [
                (true, input, packed, rows),
                (false, packed, result, rows * 32 / sg as usize),
            ] {
                let p = Pipeline::new(&gpu, &codec(sg, enc, layout)).unwrap();
                gpu.run_once(|cb| {
                    p.dispatch(
                        &gpu,
                        cb,
                        &[Range::whole(src), Range::whole(dst)],
                        groups as u32,
                    )
                })
                .unwrap();
                p.destroy(&gpu);
            }
            let data = arena.download(&gpu, packed, 0, bytes).unwrap();
            let read = arena.download(&gpu, result, 0, raw.len() * 2).unwrap();
            let mut data = data;
            if layout == Layout::Pair {
                for row in data.chunks_exact_mut(272) {
                    for quad in row[..256].chunks_exact_mut(4) {
                        quad.swap(1, 2);
                    }
                }
            }
            if let Some(ref previous) = first {
                assert!(previous == &data);
            } else {
                first = Some(data.clone());
            }
            let mut ties = 0;
            for (row, block) in data.chunks_exact(272).enumerate() {
                for b in 0..8 {
                    let si = 256 + 2 * b;
                    let scale = u16::from_le_bytes([block[si], block[si + 1]]);
                    let start = row * 256 + 32 * b;
                    let max = raw[start..start + 32]
                        .iter()
                        .map(|&x| to_f32(x).abs())
                        .fold(0., f32::max);
                    assert_eq!(scale, from_f32(max / 127.), "row {row} block {b}");
                    let d = to_f32(scale);
                    for i in 0..32 {
                        let j = start + i;
                        let v = to_f32(raw[j]);
                        let x = if d > 0. { v / d } else { 0. };
                        let code = block[32 * b + i] as i32 - 127;
                        assert!((-127..=127).contains(&code));
                        let expected = x.round().clamp(-127., 127.) as i32;
                        if code != expected {
                            assert!((code as f32 - x).abs() <= 0.50003, "{j}: {code} at {x}");
                            ties += 1;
                        }
                        let actual = u16::from_le_bytes([read[2 * j], read[2 * j + 1]]);
                        assert_eq!(
                            actual,
                            from_f32((code as f32 * d).clamp(-65504., 65504.)),
                            "read {j}"
                        );
                    }
                }
            }
            println!(
                "wave={sg}{} values={} scales={} bytes={bytes} rounding_ties={ties}",
                layout.suffix(),
                raw.len(),
                raw.len() / 32
            );
        }
        arena.destroy(&gpu);
    }
}

/// Compare all readers to the FP16 path on exactly the same numerical
/// input. The reference cache below is constructed independently on CPU.
#[test]
#[ignore = "requires a reserved Radeon with WMMA"]
fn kv8_attention_radeon() {
    use crate::core::{bf16::as_bytes, half16::from_f32};
    use crate::vk::{
        context::Gpu,
        fatc, gemma_rows_kernels as rk,
        memory::{Arena, Place},
        pipeline::{Pipeline, Range},
        types::AttnShape,
    };
    let gpu = Gpu::open(None, None).unwrap();
    let mut arena = Arena::new(&gpu).unwrap();
    let shape = AttnShape {
        heads: 16,
        capacity: 128,
        ..AttnShape::QWEN35_0_8B
    };
    let mut upload = |data: &[u8]| arena.alloc_with(&gpu, data, Place::Device).unwrap();
    let mut cache = |seed: usize| {
        let mut packed = vec![];
        let mut expected = vec![];
        for r in 0..256 {
            let mut scales = vec![];
            for b in 0..8 {
                let d = ((r + b * 7 + seed) % 16) as f32 / 2048.;
                scales.push(from_f32(d));
                for j in 0..32 {
                    let x = ((r * 17 + j * 31 + j * r + seed + b * 23) % 255) as i32 - 127;
                    packed.push((x + 127) as u8);
                    expected.push(from_f32(x as f32 * d));
                }
            }
            packed.extend_from_slice(as_bytes(&scales));
        }
        let basic = upload(&packed);
        for row in packed.chunks_exact_mut(272) {
            for quad in row[..256].chunks_exact_mut(4) {
                quad.swap(1, 2);
            }
        }
        [upload(as_bytes(&expected)), basic, upload(&packed)]
    };
    let keys = cache(5);
    let values = cache(38);
    let q: Vec<_> = (0..32 * shape.qkv_width())
        .map(|i| from_f32(((i * 97 % 113) as f32 - 50.) / 64.))
        .collect();
    let q = upload(as_bytes(&q));
    let state = upload(as_bytes(&[0u32, 81, 0, 23, 0, 68, 0, 1, 0, 79, 0, 1]));
    let selection: Vec<u32> = (0..3 * (128 + 16)).map(|i| (i * 47 + 21) % 128).collect();
    let sel = upload(as_bytes(&selection));
    let sc = upload(&vec![0u8; 3 * 16 * 128 * 4]);
    let pt = upload(&vec![0u8; 3 * 16 * 8 * 258 * 4]);
    let out = upload(&vec![0u8; 32 * 16 * 256 * 2]);
    for mode in ["dense", "direct", "batch", "wmma"] {
        let mut reference = None;
        for (i, layout) in [Layout::Fp16, Layout::Byte, Layout::Pair]
            .into_iter()
            .enumerate()
        {
            let (kc, vc) = (keys[i], values[i]);
            let (shader, buffers, groups, output, n) = if mode == "wmma" {
                let e = fatc::sdpa_tc_seg_format(
                    shape,
                    32,
                    16,
                    1,
                    false,
                    crate::spv::COOP_HALF,
                    false,
                    layout,
                );
                (
                    e,
                    vec![state, q, kc, vc, out],
                    fatc::groups(shape, 23, 1, 16),
                    out,
                    23 * 16 * 256 * 2,
                )
            } else {
                let mut bindings = vec![state, q, kc, vc, sc, pt, kc, vc];
                let rows = if mode == "batch" { 3 } else { 1 };
                let direct = mode != "dense";
                if direct {
                    bindings.push(sel);
                }
                let e = rk::sdpa_split_sel_format(
                    16,
                    2,
                    256,
                    128,
                    0,
                    8,
                    8,
                    shape.q_stride(),
                    shape.scale,
                    direct.then_some(128),
                    (rows > 1).then_some(rk::SplitRows {
                        q_row: shape.qkv_width(),
                    }),
                    64,
                    layout,
                );
                (e, bindings, 16 * rows, pt, rows as usize * 16 * 8 * 258 * 4)
            };
            let ranges = buffers.into_iter().map(Range::whole).collect::<Vec<_>>();
            arena.zero(&gpu, output).unwrap();
            let p = Pipeline::new(&gpu, &shader).unwrap();
            gpu.run_once(|cb| p.dispatch(&gpu, cb, &ranges, groups))
                .unwrap();
            p.destroy(&gpu);
            let result = arena.download(&gpu, output, 0, n).unwrap();
            assert!(result.iter().any(|&v| v != 0));
            if let Some(ref first) = reference {
                let first: &Vec<u8> = first;
                let diff = first.iter().zip(&result).filter(|(x, y)| x != y).count();
                println!(
                    "{mode}{} {n} bytes, {diff} differing bytes",
                    layout.suffix()
                );
                assert_eq!(diff, 0);
            } else {
                reference = Some(result);
            }
        }
    }
    arena.destroy(&gpu);
}
