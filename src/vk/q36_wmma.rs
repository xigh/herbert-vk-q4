//! Optional register-fed 16x16 WMMA for RADV gfx11 (Mesa 25.0.7).
//! This deliberately depends on RADV's A/B layout. A lane owns one row of X
//! and one column of W, duplicated in the second half of a wave32. C holds
//! rows lane/16 + 2*i, column lane%16. See radv_nir_lower_cooperative_matrix.c.
//! We retain the generic path on all drivers. Slots past the last token of
//! an expert read a clamped row, then skip the stores. No cross-expert read.
use super::{kernels::done, types::Emitted};
use crate::spv::{CoopElem, Elem, Kernel};
use rspirv::spirv::Word;

/// One word goes from pairs (0,4),(1,5),(2,6),(3,7) to pairs of halves
/// (0,1),(2,3),(4,5),(6,7). Pre-bias int4 for packed half conversion.
pub fn permute(q: u32) -> u32 {
    let mut out = 0;
    for i in 0..8 {
        let v = (q >> (8 * (i % 4) + 4 * (i / 4))) & 15;
        out |= (v ^ 8) << (16 * (i % 2) + 4 * (i / 2));
    }
    out
}

/// Weights and scales ordered [N/16,K/32,16]. One 256-byte run per wave,
/// no changes to the Q4 cache or to the decode copy.
pub fn pack(src: &[u8], so: usize, n: usize, k: usize) -> Vec<u8> {
    pack_mode(src, so, n, k, true)
}
pub fn pack_mode(src: &[u8], so: usize, n: usize, k: usize, pairs: bool) -> Vec<u8> {
    use rayon::prelude::*;
    assert!(n % 16 == 0 && k % 32 == 0 && so >= n * k / 2 && src.len() >= so + n * k / 16);
    let mut dst = vec![0u8; src.len()];
    let (w, s) = dst.split_at_mut(so);
    w[..n * k / 2]
        .par_chunks_mut(k * 8)
        .zip(s[..n * k / 16].par_chunks_mut(k))
        .enumerate()
        .for_each(|(t, (w, s))| {
            for kb in 0..k / 32 {
                for j in 0..16 {
                    let from = (16 * t + j) * (k / 32) + kb;
                    let to = 16 * kb + j;
                    for l in 0..4 {
                        let x = 16 * from + 4 * l;
                        let y = 16 * to + 4 * l;
                        let v = u32::from_le_bytes(src[x..x + 4].try_into().unwrap());
                        w[y..y + 4]
                            .copy_from_slice(&(if pairs { permute(v) } else { v }).to_le_bytes());
                    }
                    s[2 * to..2 * to + 2].copy_from_slice(&src[so + 2 * from..so + 2 * from + 2]);
                }
            }
        });
    dst
}

fn fragment(k: &mut Kernel, ty: Word, q: Word, d: Word, part: u32, packed: bool) -> Word {
    let mask = k.u(0x000f000f);
    let bias = k.u(if packed { 0x64006400 } else { 0x64086408 });
    let off = k.u(0x64086408);
    let off = k.h2_from_bits(off);
    let mut words = Vec::new();
    for j in 0..2 {
        let word = k.comp(q, 2 * part + j);
        for i in 0..4 {
            let sh = k.u(if packed {
                4 * i
            } else {
                (i % 2) * 8 + (i / 2) * 4
            });
            let bits = k.shr(word, sh);
            let bits = k.and(bits, mask);
            let bits = k.xor(bits, bias);
            let half = k.h2_from_bits(bits);
            let half = k.h2_sub(half, off);
            let half = k.h2_mul(half, d);
            words.push(k.h2_bits(half));
        }
    }
    k.coop_from_words(ty, &words)
}

pub fn experts(kdim: u32, n: u32, e: u32, tn: u32, packed: bool) -> Emitted {
    experts_layout(kdim, n, e, tn, packed, packed)
}

/// Independently select the addressing and nibble order for the replay.
pub fn experts_layout(kdim: u32, n: u32, e: u32, tn: u32, packed: bool, pairs: bool) -> Emitted {
    assert!(matches!(tn, 1 | 2 | 4 | 8) && n % (16 * tn) == 0 && kdim % 32 == 0);
    let mut k = Kernel::new(32, 32);
    let _state = k.buffer(0, Elem::U32);
    let w = k.buffer(1, Elem::UVec4);
    let x = k.buffer(2, Elem::UVec4);
    let y = k.buffer(3, Elem::U16);
    let scales = k.buffer(4, Elem::U16);
    let segs = k.buffer(5, Elem::U32);
    let ta = k.coopmat_type(CoopElem::F16, 16, 16, 0);
    let tb = k.coopmat_type(CoopElem::F16, 16, 16, 1);
    let tc = k.coopmat_type(CoopElem::F32, 16, 16, 2);
    let g = k.flat_group();
    let lane = k.lane();
    let (zero, one, two, sixteen) = (k.u(0), k.u(1), k.u(2), k.u(16));
    let nt = k.u(n / (16 * tn));
    let tile = k.udiv(g, nt);
    let gn = k.umod(g, nt);
    let last = k.u(3 * e - 1);
    let total = k.ld(segs, last);
    let ok = k.ult(tile, total);
    let outside = k.select_u(ok, zero, one);
    let outside = k.ieq(outside, one);
    k.return_if(outside);
    let map = k.u(3 * e);
    let idx = k.imul(tile, two);
    let idx = k.iadd(idx, map);
    let expert = k.ld(segs, idx);
    let idx = k.iadd(idx, one);
    let mt = k.ld(segs, idx);
    let ec = k.u(e);
    let cnt = k.iadd(expert, ec);
    let cnt = k.ld(segs, cnt);
    let start = k.ld(segs, expert);
    let end = k.iadd(start, cnt);
    let r = k.imul(mt, sixteen);
    let r = k.iadd(start, r);
    let inner = k.umod(lane, sixteen);
    let xrow = k.iadd(r, inner);
    let in_range = k.ult(xrow, end);
    let xrow = k.select_u(in_range, xrow, start);
    let xs = k.u(kdim / 8);
    let xbase = k.imul(xrow, xs);
    let bn = k.u(16 * tn);
    let col = k.imul(gn, bn);
    let nn = k.u(n);
    let base = k.imul(expert, nn);
    let col0 = k.iadd(base, col);
    let kb = k.u(kdim / 32);
    let wbase = if packed {
        let p = k.imul(col0, kb);
        k.iadd(p, inner)
    } else {
        let p = k.iadd(col0, inner);
        k.imul(p, kb)
    };
    let init = k.coopmat_zero(tc);
    let acc: Vec<_> = (0..tn).map(|_| k.var_of(tc, init)).collect();
    let four = k.u(4);
    k.for_(zero, kb, one, |k, b| {
        let xo = k.imul(b, four);
        let xo = k.iadd(xo, xbase);
        let wo = if packed { k.imul(b, sixteen) } else { b };
        let wo = k.iadd(wo, wbase);
        let xs: Vec<_> = (0..4)
            .map(|i| {
                let v = k.u(i);
                let ptr = k.iadd(xo, v);
                k.ld(x, ptr)
            })
            .collect();
        let raw: Vec<_> = (0..tn)
            .map(|j| {
                let step = k.u(j * 16 * (kdim / 32));
                let ptr = k.iadd(wo, step);
                (k.ld(w, ptr), k.ld(scales, ptr))
            })
            .collect();
        for part in 0..2 {
            let mut words = Vec::new();
            for ix in 0..2 {
                let v = xs[2 * part as usize + ix];
                let a = k.comp(v, 0);
                let b = k.comp(v, 1);
                let c = k.comp(v, 2);
                let d = k.comp(v, 3);
                if pairs {
                    words.extend([a, b, c, d]);
                } else {
                    // Same K permutation as the unmodified nibble pairs.
                    for (l, h) in [(a, b), (c, d)] {
                        let m = k.u(65535);
                        let lo = k.and(l, m);
                        let hi = k.shl(h, sixteen);
                        words.push(k.or(lo, hi));
                        let lo = k.shr(l, sixteen);
                        let m = k.u(0xffff0000);
                        let hi = k.and(h, m);
                        words.push(k.or(lo, hi));
                    }
                }
            }
            let a = k.coop_from_words(ta, &words);
            for (j, &(q, d)) in raw.iter().enumerate() {
                let hi = k.shl(d, sixteen);
                let dd = k.or(d, hi);
                let dd = k.h2_from_bits(dd);
                let b = fragment(k, tb, q, dd, part, pairs);
                let sum = k.get(acc[j]);
                let sum = k.coop_muladd(tc, a, b, sum);
                k.set(acc[j], sum);
            }
        }
    });
    let row = k.udiv(lane, sixteen);
    let row = k.iadd(row, r);
    let c = k.iadd(col, inner);
    let res: Vec<_> = acc.into_iter().map(|v| k.get(v)).collect();
    for i in 0..8 {
        let ri = k.u(2 * i);
        let ri = k.iadd(ri, row);
        let valid = k.ult(ri, end);
        k.if_(valid, |k| {
            let at = k.imul(ri, nn);
            let at = k.iadd(at, c);
            for (j, &v) in res.iter().enumerate() {
                let off = k.u(16 * j as u32);
                let dst = k.iadd(at, off);
                let f = k.coop_elem_f32(v, i);
                let h = k.f_to_half(f);
                k.st(y, dst, h);
            }
        });
    }
    done(
        format!("q36_reg_{kdim}x{n}_t{tn}_pack{}{}_sg32", packed as u32, if pairs == packed { "" } else { "_swap" }),
        k,
        6,
    )
}

#[test]
fn tile_permutation() {
    let (n, k) = (32, 96);
    let count = n * k / 32;
    let mut s = vec![0u8; count * 18];
    for (i, b) in s.iter_mut().enumerate() {
        *b = (i * 127 + i / 3) as u8;
    }
    let dst = pack(&s, count * 16, n, k);
    for r in 0..n {
        for b in 0..k / 32 {
            let i = r * k / 32 + b;
            let j = (r / 16 * k / 32 + b) * 16 + r % 16;
            for x in 0..32 {
                let a = (s[16 * i + x / 8 * 4 + x % 4] >> (x / 4 % 2 * 4)) & 15;
                let z = (dst[16 * j + x / 8 * 4 + x % 2 * 2 + x % 8 / 4] >> (x / 2 % 2 * 4)) & 15;
                assert_eq!(a ^ 8, z);
            }
            assert_eq!(
                s[16 * count + 2 * i..16 * count + 2 * i + 2],
                dst[16 * count + 2 * j..16 * count + 2 * j + 2]
            );
        }
    }
}

/// 16 x (16*tn) wave32 tile, signed INT8 WMMA with one conversion
/// and a scale product per 32 useful MACs. No LDS or barriers.
pub fn int8(kdim: u32, n: u32, e: u32, tn: u32, packed: bool) -> Emitted {
    assert!(matches!(tn, 1 | 2 | 4) && n % (16 * tn) == 0 && kdim % 32 == 0);
    let mut k = Kernel::new(32, 32);
    let _state = k.buffer(0, Elem::U32);
    let w = k.buffer(1, Elem::UVec4);
    let x = k.buffer(2, Elem::UVec4);
    let y = k.buffer(3, Elem::U16);
    let xs = k.buffer(4, Elem::F32);
    let scales = k.buffer(5, Elem::U16);
    let segs = k.buffer(6, Elem::U32);
    let ta = k.coopmat_type(CoopElem::U8, 16, 16, 0);
    let tb = k.coopmat_type(CoopElem::U8, 16, 16, 1);
    let tc = k.coopmat_type(CoopElem::U32, 16, 16, 2);
    let g = k.flat_group();
    let lane = k.lane();
    let (zero, one, two, sixteen) = (k.u(0), k.u(1), k.u(2), k.u(16));
    let nt = k.u(n / (16 * tn));
    let tile = k.udiv(g, nt);
    let gn = k.umod(g, nt);
    let last = k.u(3 * e - 1);
    let total = k.ld(segs, last);
    let ok = k.ult(tile, total);
    let outside = k.select_u(ok, zero, one);
    let outside = k.ieq(outside, one);
    k.return_if(outside);
    let map = k.u(3 * e);
    let idx = k.imul(tile, two);
    let idx = k.iadd(idx, map);
    let expert = k.ld(segs, idx);
    let idx = k.iadd(idx, one);
    let mt = k.ld(segs, idx);
    let ec = k.u(e);
    let cnt = k.iadd(expert, ec);
    let cnt = k.ld(segs, cnt);
    let start = k.ld(segs, expert);
    let end = k.iadd(start, cnt);
    let r = k.imul(mt, sixteen);
    let r = k.iadd(start, r);
    let inner = k.umod(lane, sixteen);
    let xrow = k.iadd(r, inner);
    let in_range = k.ult(xrow, end);
    let xrow = k.select_u(in_range, xrow, start);
    let stride = k.u(kdim / 16);
    let xbase = k.imul(xrow, stride);
    let bn = k.u(16 * tn);
    let col = k.imul(gn, bn);
    let nn = k.u(n);
    let base = k.imul(expert, nn);
    let col0 = k.iadd(base, col);
    let kb = k.u(kdim / 32);
    let wbase = if packed {
        let p = k.imul(col0, kb);
        k.iadd(p, inner)
    } else {
        let p = k.iadd(col0, inner);
        k.imul(p, kb)
    };
    let chunk = k.udiv(xrow, sixteen);
    let sub = k.umod(xrow, sixteen);
    let step = k.u(kdim / 2);
    let sb = k.imul(chunk, step);
    let sb = k.iadd(sb, sub);
    let bias = k.u(0x80808080);
    let flip = k.u(0x08080808);
    let mask = k.u(0x0f0f0f0f);
    let center = k.u(0x78787878);
    let four = k.u(4);
    let half = k.udiv(lane, sixteen);
    let init = k.f(0.);
    let acc: Vec<_> = (0..8 * tn).map(|_| k.var_f32(init)).collect();
    // Historical W01 used a floating zero as the sole constituent of
    // OpConstantComposite for the U32 accumulator. Keep that experiment
    // reproducible, but use an explicitly typed null in conformant modules.
    let iz = if std::env::var_os("Q36_LEGACY_INT_ZERO").is_some() {
        k.coopmat_zero(tc)
    } else {
        k.coopmat_null(tc)
    };
    k.for_(zero, kb, one, |k, b| {
        let xo = k.imul(b, two);
        let xo = k.iadd(xo, xbase);
        let wo = if packed { k.imul(b, sixteen) } else { b };
        let wo = k.iadd(wo, wbase);
        let x1 = k.iadd(xo, one);
        let xq = [k.ld(x, xo), k.ld(x, x1)];
        let ptr = k.imul(b, sixteen);
        let ptr = k.iadd(sb, ptr);
        let sx = k.ld(xs, ptr);
        let sx = k.f_to_bits(sx);
        let mut a = [0u32; 2];
        for i in 0..2 {
            let mut words = [0; 4];
            for j in 0..4 {
                let v = k.comp(xq[i], j as u32);
                words[j] = k.xor(v, bias);
            }
            a[i] = k.coop_from_bytes(ta, words);
        }
        let mut sxrow = [0u32; 8];
        for (i, s) in sxrow.iter_mut().enumerate() {
            let d = k.u(2 * i as u32);
            let d = k.iadd(half, d);
            let bits = k.sg_shuffle(sx, d);
            *s = k.bits_to_f(bits);
        }
        for j in 0..tn as usize {
            let step = k.u(j as u32 * 16 * kdim / 32);
            let ptr = k.iadd(wo, step);
            let q = k.ld(w, ptr);
            let d = k.ld(scales, ptr);
            let d = k.ieee_f16(d, false);
            let mut sum = iz;
            for part in 0..2 {
                let mut bytes = [0; 4];
                for u in 0..2 {
                    let v = k.comp(q, (part * 2 + u) as u32);
                    let hi = k.shr(v, four);
                    for (i, nibble) in [v, hi].into_iter().enumerate() {
                        let x = k.and(nibble, mask);
                        let x = k.xor(x, flip);
                        let x = k.iadd(x, center);
                        bytes[2 * u + i] = k.xor(x, bias);
                    }
                }
                let b = k.coop_from_bytes(tb, bytes);
                sum = k.coop_muladd_signed(tc, a[part], b, sum);
            }
            for i in 0..8 {
                let v = k.coop_elem_u32(sum, i as u32);
                let v = k.s2f(v);
                let scale = k.fmul(d, sxrow[i]);
                let old = k.get(acc[j * 8 + i]);
                let next = k.fma(v, scale, old);
                k.set(acc[j * 8 + i], next);
            }
        }
    });
    let row = k.iadd(half, r);
    let c = k.iadd(col, inner);
    for i in 0..8 {
        let ri = k.u(2 * i);
        let ri = k.iadd(ri, row);
        let valid = k.ult(ri, end);
        k.if_(valid, |k| {
            let at = k.imul(ri, nn);
            let at = k.iadd(at, c);
            for j in 0..tn {
                let off = k.u(16 * j);
                let dst = k.iadd(at, off);
                let f = k.get(acc[(j * 8 + i) as usize]);
                let h = k.f_to_half(f);
                k.st(y, dst, h);
            }
        });
    }
    done(
        format!("q36_reg8_{kdim}x{n}_t{tn}_pack{}_sg32", packed as u32),
        k,
        7,
    )
}

/// Single interleaved weight copy for both steps. A wave covers 16
/// outputs; its half-waves cover disjoint groups of 32 K values. Each
/// memory transaction spans contiguous rows inside the tile.
pub fn decode(kdim: u32, n: u32, sg: u32, down: bool, pairs: bool, split: u32) -> Emitted {
    decode_layout(kdim,n,sg,down,pairs,split,false)
}

pub(super) fn decode_layout(kdim:u32,n:u32,sg:u32,down:bool,pairs:bool,split:u32,wide:bool)->Emitted {
    assert!(!wide || pairs);
    assert!(matches!(sg, 32 | 64) && n % 16 == 0 && kdim % (32 * (sg / 16)) == 0);
    let mut k = Kernel::new(sg, sg);
    let w = k.buffer(0, Elem::UVec4);
    let x = k.buffer(1, Elem::UVec4);
    let y = k.buffer(2, Elem::U16);
    let scales = k.buffer(3, Elem::U16);
    let route = k.buffer(4, Elem::U32);
    let g = k.flat_group();
    let lane = k.lane();
    let stride = k.u(n / 16);
    let slot = k.udiv(g, stride);
    let tile = k.umod(g, stride);
    let id = k.ld(route, slot);
    let s = k.imul(id, stride);
    let t = k.iadd(s, tile);
    let sixteen = k.u(16);
    let mb = k.u(kdim / 2);
    let wb = k.imul(t, mb);
    let col = k.umod(lane, sixteen);
    let sub = k.udiv(lane, sixteen);
    let wz = k.iadd(wb, col);
    let step = k.u(sg / 16);
    let steps = k.u(kdim / 32);
    let vs = k.u(if down { kdim / 8 } else { 0 });
    let x0 = k.imul(slot, vs);
    let four = k.u(4);
    let m = k.u(if wide {0x00ff00ff} else {0xf000f});
    let magic = k.u(if pairs { 0x64006400 } else { 0x64086408 });
    let bias = k.u(if wide {0x64806480} else {0x64086408});
    let bias = k.h2_from_bits(bias);
    let init = k.f(0.);
    let sum = k.var_f32(init);
    k.for_(sub, steps, step, |k, b| {
        let u = k.imul(b, sixteen);
        let at = k.iadd(wz, u);
        let ix=if wide {super::qwen4_expert8::strip(k,at)} else {at};
        let q = k.ld(w, ix);
        let q1=if wide {let ix=k.iadd(ix,sixteen); k.ld(w,ix)} else {q};
        let scale = k.ld(scales, at);
        let d = k.ieee_f16(scale, false);
        let xi = k.imul(b, four);
        let xi = k.iadd(x0, xi);
        let input: Vec<_> = (0..4)
            .map(|p| {
                let p = k.u(p);
                let at = k.iadd(xi, p);
                k.ld(x, at)
            })
            .collect();
        let mut acc = vec![init; split as usize];
        for i in 0..4u32 {

            let xv = input[i as usize];
            for j in 0..4u32 {
                let word = if wide {
                    k.comp(if i<2 {q} else {q1},(i%2)*2+j/2)
                } else { k.comp(q,i) };
                let shift = k.u(if wide { (j%2)*8 } else if pairs {
                    j * 4
                } else {
                    (j % 2) * 8 + (j / 2) * 4
                });
                let v = k.shr(word, shift);
                let v = k.and(v, m);
                let v = k.xor(v, magic);
                let v = k.h2_from_bits(v);
                let v = k.h2_sub(v, bias);
                let (qa, qb) = k.h2_to_f(v);
                let (a, b) = if pairs {
                    let x2 = k.comp(xv, j);
                    (k.lo_f(x2), k.hi_f(x2))
                } else {
                    let u = k.comp(xv, 2 * (j / 2));
                    let v = k.comp(xv, 2 * (j / 2) + 1);
                    if j % 2 == 0 {
                        (k.lo_f(u), k.lo_f(v))
                    } else {
                        (k.hi_f(u), k.hi_f(v))
                    }
                };
                let s = (j % split) as usize;
                acc[s] = k.fma(a, qa, acc[s]);
                acc[s] = k.fma(b, qb, acc[s]);
            }
        }
        let mut dot = acc[0];
        for &v in &acc[1..] {
            dot = k.fadd(dot, v);
        }
        let total = k.get(sum);
        let total = k.fma(dot, d, total);
        k.set(sum, total);
    });
    let mut total = k.get(sum);
    for shift in [16u32, 32].into_iter().take(if sg == 32 { 1 } else { 2 }) {
        let s = k.u(shift);
        let src = k.xor(lane, s);
        let bits = k.f_to_bits(total);
        let other = k.sg_shuffle(bits, src);
        let other = k.bits_to_f(other);
        total = k.fadd(total, other);
    }
    let first = k.ult(lane, sixteen);
    k.if_(first, |k| {
        let p = k.imul(g, sixteen);
        let at = k.iadd(p, col);
        let v = k.f_to_half(total);
        k.st(y, at, v);
    });
    done(
        format!("{}_packed_mv_{kdim}x{n}_p{}_a{split}_sg{sg}", if wide {"q4w8"} else {"q36"}, pairs as u32),
        k,
        5,
    )
}

/// CPU-only emission smoke test. Q36_VALIDATE_DIR optionally keeps the
/// complete matrix of modules for offline spirv-val and spirv-dis.
#[test]
fn q36_validate_fragments() {
    let dir = std::env::var_os("Q36_VALIDATE_DIR").map(std::path::PathBuf::from);
    if let Some(p) = &dir {
        std::fs::create_dir_all(p).unwrap();
    }
    let mut names = std::collections::BTreeSet::new();
    let mut check = |m: Emitted| {
        assert_eq!(m.words.first(), Some(&0x07230203));
        assert!(names.insert(m.name.clone()), "duplicate {}", m.name);
        if let Some(p) = &dir {
            let bytes: Vec<u8> = m.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(p.join(format!("{}.spv", m.name)), bytes).unwrap();
        }
    };
    for (kd, n, down) in [(2048, 1024, false), (512, 2048, true)] {
        for packed in [false, true] {
            for width in [1, 2, 4, 8] {
                for pairs in [false, true] {
                    check(experts_layout(kd, n, 256, width, packed, pairs));
                }
                if width < 8 {
                    check(int8(kd, n, 256, width, packed));
                }
            }
            for wave in [32, 64] {
                for split in [1, 2, 4] {
                    check(decode(kd, n, wave, down, packed, split));
                }
            }
        }
    }
    for wave in [32, 64] {
        for bytes in [false, true] {
            check(super::moe_kernels::q36_pack_vec(2048, 8, wave, bytes));
        }
        check(super::moe_kernels::q36_scatter(2048, 8, wave));
    }
    assert_eq!(names.len(), 74);
}

/// A wave consumes one 16-column weight fragment per column tile and
/// shares it across one, two or four 16-row activation fragments. Tile
/// selection uses only subgroup-uniform values, before entering WMMA.
pub fn tall(kd: u32, n: u32, experts: u32, tn: u32, mode: u32) -> Emitted {
    sliced(kd, n, experts, tn, mode, 0)
}

/// Split on segment remainder, not on total per expert. The two dispatches
/// use the same segment map. A final short tile after a full one must be
/// handled only once. The sign selects the short (-) or long (+) kernel,
/// the magnitude is the split point in fragments (1 or 2).
pub fn sliced(kd: u32, n: u32, experts: u32, tn: u32, mode: u32, split: i32) -> Emitted {
    flow(kd, n, experts, tn, mode, split, 0, false)
}

/// Gate+Up may read normalised input in the original token order using
/// lists at binding zero. The packed variant never reads that binding.
/// Pair halves of the output tile to compute SwiGLU in the same wave.
pub fn flow(kd: u32, n: u32, experts: u32, tn: u32, mode: u32, split: i32, source: u32, fused: bool) -> Emitted {
    flow_layout(kd,n,experts,tn,mode,split,source,fused,false)
}

pub(super) fn flow_layout(kd:u32,n:u32,experts:u32,tn:u32,mode:u32,split:i32,source:u32,fused:bool,wide:bool)->Emitted {
    assert!((source == 0 && !fused) || (kd == 2048 && n == 1024 && experts == 256));
    assert!(!fused || tn.is_multiple_of(2));
    let out_n = if fused { n/2 } else { n };
    let out_tn = if fused { tn/2 } else { tn };
    let tm = mode % 10;
    assert!(matches!(mode, 2 | 4 | 12 | 14));
    assert!(split == 0 || (mode < 10 && split.unsigned_abs() < tm && split.unsigned_abs() <= 2));
    let max_height = if split < 0 { split.unsigned_abs() } else { tm };
    assert!(max_height * tn <= 8 && n.is_multiple_of(16 * tn) && kd.is_multiple_of(32));
    let mut k = Kernel::new(32, 32);
    let lists = k.buffer(0, Elem::U32);
    let w = k.buffer(1, Elem::UVec4);
    let x = k.buffer(2, Elem::UVec4);
    let y = k.buffer(3, Elem::U16);
    let scales = k.buffer(4, Elem::U16);
    let segs = k.buffer(5, Elem::U32);
    let ta = k.coopmat_type(CoopElem::F16, 16, 16, 0);
    let tb = k.coopmat_type(CoopElem::F16, 16, 16, 1);
    let tc = k.coopmat_type(CoopElem::F32, 16, 16, 2);
    let (z, one, two, four, sixteen) = (k.u(0), k.u(1), k.u(2), k.u(4), k.u(16));
    let g = k.flat_group();
    let nt = k.u(n / (16 * tn));
    let tile = k.udiv(g, nt);
    let last = k.u(3 * experts - 1);
    let total = k.ld(segs, last);
    let live = k.ult(tile, total);
    let outside = k.select_u(live, z, one);
    let outside = k.ieq(outside, one);
    k.return_if(outside);
    let map = k.u(3 * experts);
    let ix = k.imul(tile, two);
    let ix = k.iadd(ix, map);
    let id = k.ld(segs, ix);
    let ix = k.iadd(ix, one);
    let block = k.ld(segs, ix);
    let ec = k.u(experts);
    let count = k.iadd(id, ec);
    let count = k.ld(segs, count);
    let start = k.ld(segs, id);
    let end = k.iadd(start, count);
    let bm = k.u(16 * tm);
    let row = k.imul(block, bm);
    let row = k.iadd(start, row);
    let bn = k.u(16 * out_tn);
    let gn = k.umod(g, nt);
    let col = k.imul(gn, bn);
    let nn = k.u(n);
    let ydim = k.u(out_n);
    let lane = k.lane();
    let inner = k.umod(lane, sixteen);
    let odd = k.udiv(lane, sixteen);
    let ycol = k.iadd(col, inner);
    let kb = k.u(kd / 32);
    let wb = k.imul(id, nn);
    let wb = k.iadd(wb, col);
    let wb = k.imul(wb, kb);
    let wb = k.iadd(wb, inner);
    let stride = k.u(kd / 8);
    let init = k.coopmat_zero(tc);
    let body = |k: &mut Kernel, height: u32| {
        let xb: Vec<_> = (0..height).map(|h| {
            let off = k.u(16 * h);
            let r = k.iadd(row, off);
            let r = k.iadd(r, inner);
            let valid = k.ult(r, end);
            let r = k.select_u(valid, r, start);
            let r = if source == 0 {
                r
            } else {
                // lists[expert_count + id * source + rank] = token * 8 + slot
                let rank = k.isub(r, start);
                let pitch = k.u(source);
                let base = k.imul(id, pitch);
                let base = k.iadd(ec, base);
                let loc = k.iadd(base, rank);
                let pair = k.ld(lists, loc);
                let eight = k.u(8);
                k.udiv(pair, eight)
            };
            k.imul(r, stride)
        }).collect();
        let sums: Vec<_> = (0..height * tn).map(|_| k.var_of(tc, init)).collect();
        k.for_(z, kb, one, |k, b| {
            let wo = k.imul(b, sixteen);
            let wo = k.iadd(wo, wb);
            let raw: Vec<_> = (0..tn).map(|j| {
                let step = k.u(((j % out_tn) * 16 + (j / out_tn) * out_n) * (kd / 32));
                let at = k.iadd(wo, step);
                let ix=if wide {super::qwen4_expert8::strip(k,at)} else {at};
                let q=k.ld(w,ix);
                let q1=if wide {let ix=k.iadd(ix,sixteen); k.ld(w,ix)} else {q};
                (q,q1,k.ld(scales,at))
            }).collect();
            let xo = k.imul(b, four);
            for part in 0..2 {
                let a: Vec<_> = xb.iter().map(|&base| {
                    let p = k.iadd(base, xo);
                    let mut words = Vec::with_capacity(8);
                    for i in 0..2 {
                        let j = k.u(2 * part + i);
                        let at = k.iadd(p, j);
                        let u = k.ld(x, at);
                        for l in 0..4 {
                            words.push(k.comp(u, l));
                        }
                    }
                    k.coop_from_words(ta, &words)
                }).collect();
                for (j, &(q, q1, d)) in raw.iter().enumerate() {
                    let hi = k.shl(d, sixteen);
                    let dd = k.or(d, hi);
                    let dd = k.h2_from_bits(dd);
                    let right = if wide {
                        super::qwen4_expert8::fragment(k,tb,if part==0 {q} else {q1},dd)
                    } else {fragment(k,tb,q,dd,part,true)};
                    for (h, &left) in a.iter().enumerate() {
                        let v = sums[h * tn as usize + j];
                        let sum = k.get(v);
                        let sum = k.coop_muladd(tc, left, right, sum);
                        k.set(v, sum);
                    }
                }
            }
        });
        let result: Vec<_> = sums.iter().map(|&v| k.get(v)).collect();
        let yrow = k.iadd(row, odd);
        for h in 0..height {
            for i in 0..8 {
                let r = k.u(h * 16 + 2 * i);
                let r = k.iadd(r, yrow);
                let valid = k.ult(r, end);
                k.if_(valid, |k| {
                    let a = k.imul(r, ydim);
                    let a = k.iadd(a, ycol);
                    for j in 0..out_tn {
                        let off = k.u(16 * j);
                        let dst = k.iadd(a, off);
                        let f = k.coop_elem_f32(result[(h * tn + j) as usize], i);
                        let val = k.f_to_half(f);
                        let val = if fused {
                            // Preserve both FP16 round trips of swiglu_packed.
                            let u = k.coop_elem_f32(result[(h * tn + j + out_tn) as usize], i);
                            let u = k.f_to_half(u);
                            let u = k.half_to_f(u);
                            let g = k.half_to_f(val);
                            let s = k.sigmoid(g);
                            let gs = k.fmul(g, s);
                            let o = k.fmul(gs, u);
                            k.f_to_half(o)
                        } else { val };
                        k.st(y, dst, val);
                    }
                });
            }
        }
    };
    if split != 0 {
        let bound = k.u(16 * split.unsigned_abs());
        let next = k.iadd(row, bound);
        let more = k.ult(next, end);
        if split < 0 {
            k.return_if(more);
        } else {
            let short = k.select_u(more, z, one);
            let short = k.ieq(short, one);
            k.return_if(short);
        }
        match (tm, split) {
            (_, -1) => body(&mut k, 1),
            (2, 1) => body(&mut k, 2),
            (4, 2) => body(&mut k, 4),
            (4, -2) => {
                let next = k.iadd(row, sixteen);
                let more = k.ult(next, end);
                k.if_else(more, |k| body(k, 2), |k| body(k, 1));
            }
            (4, 1) => {
                let step = k.u(32);
                let next = k.iadd(row, step);
                let many = k.ult(next, end);
                k.if_else(many, |k| body(k, 4), |k| body(k, 2));
            }
            _ => unreachable!(),
        }
    } else if mode >= 10 {
        body(&mut k, tm);
    } else {
        let next = k.iadd(row, sixteen);
        let more = k.ult(next, end);
        k.if_else(more, |k| {
            if tm == 2 {
                body(k, 2);
            } else {
                let step = k.u(32);
                let r = k.iadd(row, step);
                let many = k.ult(r, end);
                k.if_else(many, |k| body(k, 4), |k| body(k, 2));
            }
        }, |k| body(k, 1));
    }
    let suffix = match split {
        0 => String::new(),
        v if v < 0 => format!("_short{}", -v),
        v => format!("_long{v}"),
    };
    let source_tag = if source == 0 { String::new() } else { format!("_src{source}") };
    let activation = if fused { "_silu" } else { "" };
    let variant=if wide {"q4w8"} else {"q36"};
    done(format!("{variant}_tall_{kd}x{n}_m{mode}_n{tn}{suffix}{source_tag}{activation}"), k, 6)
}

#[test]
fn q36_validate_fragments_tall() {
    let dir = std::env::var_os("Q36_VALIDATE_DIR").map(std::path::PathBuf::from);
    if let Some(p) = &dir {
        std::fs::create_dir_all(p).unwrap();
    }
    let mut count = 0;
    for (kd, n) in [(2048, 1024), (512, 2048)] {
        for mode in [2, 4, 12, 14] {
            for width in [1, 2, 4] {
                if width * (mode % 10) > 8 { continue; }
                let m = tall(kd, n, 256, width, mode);
                assert_eq!(m.words.first(), Some(&0x07230203));
                if let Some(p) = &dir {
                    let bytes: Vec<u8> = m.words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    std::fs::write(p.join(format!("{}.spv", m.name)), bytes).unwrap();
                }
                count += 1;
            }
        }
    }
    assert_eq!(count, 20);
}


#[test]
fn q36_validate_fragments_sliced() {
    let dir = std::env::var_os("Q36_VALIDATE_DIR").map(std::path::PathBuf::from);
    if let Some(p) = &dir {
        std::fs::create_dir_all(p).unwrap();
    }
    let mut count = 0;
    for (kd, n) in [(2048, 1024), (512, 2048)] {
        for (tm, split) in [(2, 1i32), (4, 1), (4, 2)] {
            for sign in [-1, 1] {
                for width in [1, 2, 4, 8] {
                    let height = if sign < 0 { split as u32 } else { tm };
                    if width * height > 8 { continue; }
                    let m = sliced(kd, n, 256, width, tm, sign * split);
                    assert_eq!(m.words.first(), Some(&0x07230203));
                    if let Some(p) = &dir {
                        let bytes: Vec<u8> = m.words.iter().flat_map(|w| w.to_le_bytes()).collect();
                        std::fs::write(p.join(format!("{}.spv", m.name)), bytes).unwrap();
                    }
                    count += 1;
                }
            }
        }
    }
    assert_eq!(count, 36);
}


#[test]
fn q36_validate_fragments_flow() {
    let dir = std::env::var_os("Q36_VALIDATE_DIR").map(std::path::PathBuf::from);
    if let Some(p) = &dir { std::fs::create_dir_all(p).unwrap(); }
    for (tm, width) in [(2, 4), (4, 2)] {
        for (src, fused) in [(256, false), (0, true), (256, true)] {
            let m = flow(2048, 1024, 256, width, tm, 0, src, fused);
            assert_eq!(m.words.first(), Some(&0x07230203));
            if let Some(p) = &dir {
                let bytes: Vec<u8> = m.words.iter().flat_map(|w| w.to_le_bytes()).collect();
                std::fs::write(p.join(format!("{}.spv", m.name)), bytes).unwrap();
            }
        }
        let mut columns = vec![0; 1024];
        for tile in 0..1024 / (16 * width) {
            for j in 0..width {
                let start = tile * 8 * width + (j % (width/2))*16 + (j / (width/2))*512;
                for i in start..start+16 { columns[i as usize] += 1; }
            }
        }
        assert!(columns.iter().all(|n| *n == 1));
    }
}
