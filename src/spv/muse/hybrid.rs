//! Row-major affine groups of 32. Small fragments are expanded in registers
//! for decode, and directly to workgroup memory in the cooperative GEMM.
use super::super::*;
fn add(k: &mut Kernel, x: Word, n: u32) -> Word {
    let c = k.u(n);
    k.iadd(x, c)
}
fn mul(k: &mut Kernel, x: Word, n: u32) -> Word {
    let c = k.u(n);
    k.imul(x, c)
}
fn fragment(k: &mut Kernel, w: Buf, base: Word, quarter: Word, bits: u32) -> [Word; 8] {
    let packed = k.ld(w, base);
    let scale = k.ieee_f16(packed, false);
    let min = k.ieee_f16(packed, true);
    let word = mul(k, quarter, bits / 4);
    let start = k.iadd(base, word);
    let mut res = [0; 8];
    let mask = k.u((1 << bits) - 1);
    let mut v = 0;
    for i in 0..8 {
        if i * bits % 32 == 0 {
            let at = add(k, start, 1 + i * bits / 32);
            v = k.ld(w, at);
        }
        let offset = k.u(i * bits % 32);
        let q = k.shr(v, offset);
        let q = k.and(q, mask);
        let q = k.u2f(q);
        res[i as usize] = k.fma(q, scale, min);
    }
    res
}
fn half8(k: &mut Kernel, v: [Word; 8]) -> Word {
    let packed = std::array::from_fn(|i| k.pack_half2(v[2 * i], v[2 * i + 1]));
    k.uvec4(packed)
}

pub(crate) fn emit(bits: u32, depth: u32, mv: bool) -> Vec<Word> {
    variant(bits, depth, mv, false)
}
pub(crate) fn variant(bits: u32, depth: u32, mv: bool, prepack: bool) -> Vec<Word> {
    layout(bits, depth, mv, prepack, 0)
}
pub(crate) fn layout(bits: u32, depth: u32, mv: bool, prepack: bool, stripe: u32) -> Vec<Word> {
    assert!(matches!(bits, 4 | 8) && depth > 0 && depth % 256 == 0);
    let mut k = Kernel::new(128, 32);
    let x = k.buffer(0, if prepack { Elem::UVec4 } else { Elem::F32 });
    let w = k.buffer(1, Elem::U32);
    let y = k.buffer(3, Elem::F32);
    k.nonwritable(x);
    k.nonwritable(w);
    let zero = k.u(0);
    let one = k.u(1);
    let four = k.u(4);
    let words = bits + 1;
    let sg = k.subgroup_id();
    if mv {
        let lane = k.lane();
        let tile = k.group_id(0);
        let col = mul(&mut k, tile, 4);
        let col = k.iadd(col, sg);
        let start = if stripe == 0 {
            mul(&mut k, col, depth / 32)
        } else {
            // Gate and Up views start 64 rows apart and alternate every 128 rows.
            let span = k.u(64);
            let block = k.udiv(col, span);
            let row = k.umod(col, span);
            let base = mul(&mut k, block, 128 * depth / 32);
            let off = mul(&mut k, row, stripe / 32);
            k.iadd(base, off)
        };
        let group = k.udiv(lane, four);
        let quarter = k.umod(lane, four);
        let origin = k.iadd(start, group);
        let ix = mul(&mut k, lane, 8);
        let z = k.f(0.);
        let sum = k.var_f32(z);
        let end = k.u(depth / 256);
        k.for_(zero, end, one, |k, t| {
            let step = mul(k, t, if stripe == 256 { 1024 } else { 8 });
            let block = k.iadd(origin, step);
            let base = mul(k, block, words);
            let weights = fragment(k, w, base, quarter, bits);
            let row = mul(k, t, 256);
            let src = k.iadd(row, ix);
            let mut s = k.get(sum);
            for (j, v) in weights.into_iter().enumerate() {
                let at = add(k, src, j as u32);
                let a = k.ld(x, at);
                s = k.fma(a, v, s);
            }
            k.set(sum, s);
        });
        let s = k.get(sum);
        let s = k.sg_fadd(s);
        let first = k.ieq(lane, zero);
        k.if_(first, |k| k.st(y, col, s));
    } else {
        k.vulkan_memory_model();
        let a = k.coopmat_type(CoopElem::F16, 16, 16, 0);
        let b = k.coopmat_type(CoopElem::F16, 16, 16, 1);
        let f = k.coopmat_type(CoopElem::F32, 16, 16, 2);
        let lhs = k.shared_vec4(128 * 5);
        let rhs = k.shared_vec4(128 * 5);
        let z = k.coopmat_zero(f);
        let acc: Vec<_> = (0..16).map(|_| k.var_of(f, z)).collect();
        let tid = k.local_id();
        let quarter = k.umod(tid, four);
        let local = k.udiv(tid, four);
        let line = mul(&mut k, local, 5);
        let slot = k.iadd(line, quarter);
        let tx = k.group_id(0);
        let ty = k.group_id(1);
        let row = mul(&mut k, tx, 128);
        let col = mul(&mut k, ty, 128);
        let inrow = k.iadd(row, local);
        let wrow = k.iadd(col, local);
        let ix = mul(&mut k, inrow, depth);
        let part = mul(&mut k, quarter, 8);
        let ix = k.iadd(ix, part);
        let iw = mul(&mut k, wrow, depth / 32);
        let two = k.u(2);
        let r = k.udiv(sg, two);
        let c = k.umod(sg, two);
        let row16 = mul(&mut k, r, 320);
        let col16 = mul(&mut k, c, 320);
        let end = k.u(depth / 32);
        k.for_(zero, end, one, |k, t| {
            let step = mul(k, t, 32);
            let first = k.iadd(ix, step);
            let current = k.iadd(iw, t);
            for j in 0..4 {
                let base = add(k, current, j * depth);
                let base = mul(k, base, words);
                let v = fragment(k, w, base, quarter, bits);
                let packed = half8(k, v);
                let at = add(k, slot, j * 160);
                k.sst(rhs, at, packed);
                let packed = if prepack {
                    let two = k.u(2);
                    let block = k.udiv(t, two);
                    let rem = k.umod(t, two);
                    let lo = mul(k, block, 2048);
                    let hi = mul(k, rem, 4);
                    let line = mul(k, inrow, 8);
                    let addr = k.iadd(lo, line);
                    let addr = k.iadd(addr, hi);
                    let addr = k.iadd(addr, quarter);
                    let addr = add(k, addr, j * 256);
                    k.ld(x, addr)
                } else {
                    let input = std::array::from_fn(|i| {
                        let off = add(k, first, j * 32 * depth + i as u32);
                        k.ld(x, off)
                    });
                    half8(k, input)
                };
                k.sst(lhs, at, packed);
            }
            k.shared_barrier();
            for half in [0, 2] {
                let right: [Word; 4] = std::array::from_fn(|i| {
                    let at = add(k, col16, i as u32 * 80 + half);
                    k.coop_load_shared(b, rhs, at, true, 5)
                });
                for i in 0..4 {
                    let at = add(k, row16, i * 80 + half);
                    let left = k.coop_load_shared(a, lhs, at, false, 5);
                    for (j, &v) in right.iter().enumerate() {
                        let dst = acc[i as usize * 4 + j];
                        let prev = k.get(dst);
                        let prod = k.coop_muladd(f, left, v, prev);
                        k.set(dst, prod);
                    }
                }
            }
            k.shared_barrier();
        });
        let width = k.num_groups(1);
        let width = mul(&mut k, width, 128);
        let dr = mul(&mut k, r, 64);
        let dc = mul(&mut k, c, 64);
        let r = k.iadd(row, dr);
        let c = k.iadd(col, dc);
        for i in 0..4 {
            let row = add(&mut k, r, 16 * i);
            let row = k.imul(row, width);
            let start = k.iadd(row, c);
            for j in 0..4 {
                let dst = add(&mut k, start, 16 * j);
                let ptr = k.buf_ptr(y, dst);
                let v = k.get(acc[(4 * i + j) as usize]);
                k.b.cooperative_matrix_store_khr(ptr, v, zero, Some(width), None, [])
                    .unwrap();
            }
        }
    }
    k.finish()
}
