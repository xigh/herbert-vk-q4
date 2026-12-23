//! Experimental GFX11 register tiles, no GLSL. X and W can be striped independently.
use super::super::*;
use crate::model::muse::{FF, H};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Tile {
    pub m: u32,
    pub n: u32,
    pub x: u32,
    pub w: u32,
    pub ahead: bool,
    pub shared: u8,
    pub carry: u8,
}
impl Tile {
    pub fn parse(name: &str) -> Self {
        let [mode, m, n] = *<&[u8; 3]>::try_from(name.as_bytes()).unwrap();
        let m = (m - b'0') as u32;
        let n = (n - b'0') as u32;
        assert!(matches!(m, 2 | 4 | 8) && matches!(n, 2 | 4 | 8) && m * n <= 16);
        assert!(b"dwprxqabcegkst".contains(&mode));
        let shared = match mode {
            b'a' | b'e' => 1,
            b'b' | b'c' => 2,
            b'g' => 3,
            _ => 0,
        };
        if shared != 0 {
            assert_eq!((m, n), (4, 4));
        }
        Self {
            m,
            n,
            shared,
            carry: match mode {
                b'k' | b's' => 2,
                b't' => 1,
                _ => 0,
            },
            x: if matches!(mode, b'x' | b'q' | b'c' | b's') {
                16
            } else {
                64
            },
            w: if matches!(mode, b'd' | b'p' | b'b' | b'c' | b'g' | b'e') {
                64
            } else {
                16
            },
            ahead: matches!(mode, b'p' | b'r' | b'x'),
        }
    }
    pub fn grid(self, pair: bool) -> (u32, u32) {
        if self.shared != 0 {
            return (1, if pair { FF / 64 } else { H / 128 });
        }
        (16 / self.m, (if pair { FF * 2 } else { H }) / (16 * self.n))
    }
}
fn mul(k: &mut Kernel, x: Word, n: u32) -> Word {
    let c = k.u(n);
    k.imul(x, c)
}
fn add(k: &mut Kernel, x: Word, n: u32) -> Word {
    let c = k.u(n);
    k.iadd(x, c)
}
struct Operand {
    buf: Buf,
    base: Word,
    stripe: u32,
    ty: Word,
    width: u32,
    count: u32,
    pair: bool,
}
impl Operand {
    // All addresses in uvec4 units. One 16x16 matrix is 32 such vectors.
    fn read(&self, k: &mut Kernel, t: Word) -> Vec<Word> {
        let stride = self.stripe / 8;
        let blocks = k.u(self.stripe / 16);
        let slab = k.udiv(t, blocks);
        let frac = k.umod(t, blocks);
        let outer = mul(k, slab, self.width * stride);
        let inner = mul(k, frac, 2);
        let addr = k.iadd(self.base, outer);
        let addr = k.iadd(addr, inner);
        (0..self.count)
            .map(|j| {
                let row = if self.pair {
                    j % (self.count / 2) * 16 + j / (self.count / 2) * 64
                } else {
                    j * 16
                };
                let ptr = add(k, addr, row * stride);
                k.coop_load(self.ty, self.buf, ptr, self.width == 128, stride)
            })
            .collect()
    }
}
fn product(k: &mut Kernel, f: Word, acc: &[Var], a: &[Word], b: &[Word]) {
    for (i, &lhs) in a.iter().enumerate() {
        for (j, &rhs) in b.iter().enumerate() {
            let v = acc[i * b.len() + j];
            let prev = k.get(v);
            let next = k.coop_muladd(f, lhs, rhs, prev);
            k.set(v, next);
        }
    }
}
pub(crate) fn emit(tile: Tile, pair: bool) -> Vec<Word> {
    let depth = if pair { H } else { FF };
    let mut k = Kernel::new(if tile.shared == 0 { 32 } else { 256 }, 32);
    k.vulkan_memory_model();
    let x = k.buffer(0, Elem::UVec4);
    let w = k.buffer(1, Elem::UVec4);
    k.nonwritable(x);
    k.nonwritable(w);
    let y = k.buffer(3, if pair { Elem::UVec4 } else { Elem::F32 });
    let a = k.coopmat_type(CoopElem::F16, 16, 16, 0);
    let b = k.coopmat_type(CoopElem::F16, 16, 16, 1);
    let f = k.coopmat_type(CoopElem::F32, 16, 16, 2);
    let zero = k.u(0);
    let one = k.u(1);
    let two = k.u(2);
    let z = k.coopmat_zero(f);
    let acc: Vec<_> = (0..tile.m * tile.n).map(|_| k.var_of(f, z)).collect();
    let gx = k.group_id(0);
    let gy = k.group_id(1);
    let (gx, gy) = if tile.shared != 0 {
        let sg = k.subgroup_id();
        let sr = k.udiv(sg, two);
        let sc = k.umod(sg, two);
        let first = mul(&mut k, gy, 2);
        (sr, k.iadd(first, sc))
    } else {
        (gx, gy)
    };
    let per = k.u(8 / tile.n);
    let group = k.udiv(gy, per);
    let chunk = k.umod(gy, per);
    let r = mul(&mut k, gx, tile.m * 16);
    let c = mul(&mut k, chunk, tile.n * if pair { 8 } else { 16 });
    let wb = mul(&mut k, group, depth * 16);
    let wc = mul(&mut k, c, tile.w / 8);
    let left = Operand {
        buf: x,
        base: mul(&mut k, r, tile.x / 8),
        stripe: tile.x,
        ty: a,
        width: 256,
        count: tile.m,
        pair: false,
    };
    let right = Operand {
        buf: w,
        base: k.iadd(wb, wc),
        stripe: tile.w,
        ty: b,
        width: 128,
        count: tile.n,
        pair,
    };
    let end = k.u(depth / 16);
    if tile.shared != 0 {
        let lane = k.local_id();
        let mut stage = Vec::new();
        for (index, op, base, first) in [(1, &left, zero, r), (2, &right, wb, c)] {
            if tile.shared & index == 0 {
                stage.push(None);
                continue;
            }
            let pitch = k.u(8);
            let pad = k.udiv(lane, pitch);
            let local = k.iadd(lane, pad);
            let addr = k.iadd(base, lane);
            let rows = op.width;
            let lds = k.shared_vec4(rows * 9);
            let start = mul(&mut k, first, 9);
            let mut carry = Vec::new();
            for j in 0..rows / 32 {
                let ptr = add(&mut k, addr, j * 256);
                let value = k.ld(op.buf, ptr);
                carry.push(k.var_uvec4(value));
            }
            stage.push(Some((lds, local, addr, start, carry)));
        }
        let four = k.u(4);
        k.for_(zero, end, four, |k, t| {
            let next = k.iadd(t, four);
            let valid = k.ult(next, end);
            let next = k.select_u(valid, next, zero);
            for (lds, local, _, _, carry) in stage.iter().flatten() {
                for (i, &v) in carry.iter().enumerate() {
                    let ptr = add(k, *local, i as u32 * 32 * 9);
                    let value = k.get(v);
                    k.sst(*lds, ptr, value);
                }
            }
            k.shared_barrier();
            for (shared, op) in stage.iter().zip([&left, &right]) {
                if let Some((_, _, addr, _, carry)) = shared {
                    let delta = mul(k, next, op.width * 2);
                    let first = k.iadd(*addr, delta);
                    for (i, &v) in carry.iter().enumerate() {
                        let ptr = add(k, first, i as u32 * 256);
                        let value = k.ld(op.buf, ptr);
                        k.set(v, value);
                    }
                }
            }
            for z in 0..4 {
                let u = add(k, t, z);
                let read = |k: &mut Kernel, idx: usize, op: &Operand| {
                    if let Some((lds, _, _, start, _)) = &stage[idx] {
                        (0..4)
                            .map(|j| {
                                let line = if op.pair {
                                    j % 2 * 16 + j / 2 * 64
                                } else {
                                    j * 16
                                };
                                let ptr = add(k, *start, line * 9 + z * 2);
                                k.coop_load_shared(op.ty, *lds, ptr, idx == 1, 9)
                            })
                            .collect::<Vec<_>>()
                    } else {
                        op.read(k, u)
                    }
                };
                let lhs = read(k, 0, &left);
                let rhs = read(k, 1, &right);
                product(k, f, &acc, &lhs, &rhs);
            }
            k.shared_barrier();
        });
    } else if tile.carry != 0 {
        // Keep only one operand live across the loop boundary.
        let (early, late) = if tile.carry == 2 {
            (&right, &left)
        } else {
            (&left, &right)
        };
        let regs: Vec<_> = early
            .read(&mut k, zero)
            .into_iter()
            .map(|v| k.var_of(early.ty, v))
            .collect();
        let four = k.u(4);
        k.for_(zero, end, four, |k, t| {
            let mut active: Vec<_> = regs.iter().map(|&v| k.get(v)).collect();
            for z in 0..4 {
                let u = add(k, t, z);
                let next = add(k, t, z + 1);
                let next = if z == 3 {
                    let more = k.ult(next, end);
                    k.select_u(more, next, zero)
                } else {
                    next
                };
                let now = late.read(k, u);
                let pending = early.read(k, next);
                if tile.carry == 2 {
                    product(k, f, &acc, &now, &active);
                } else {
                    product(k, f, &acc, &active, &now);
                }
                active = pending;
            }
            for (&reg, value) in regs.iter().zip(active) {
                k.set(reg, value);
            }
        });
    } else if tile.ahead {
        // Loop-carried fragments. The last prefetch stays in bounds.
        let mut regs = Vec::new();
        for (op, ty) in [(&left, a), (&right, b)] {
            for v in op.read(&mut k, zero) {
                regs.push(k.var_of(ty, v));
            }
        }
        k.for_(zero, end, two, |k, t| {
            let odd = k.iadd(t, one);
            let successor = k.iadd(t, two);
            let valid = k.ult(successor, end);
            let next = k.select_u(valid, successor, zero);
            let la = left.read(k, odd);
            let rb = right.read(k, odd);
            let saved: Vec<_> = regs.iter().map(|&v| k.get(v)).collect();
            let (lhs, rhs) = saved.split_at(tile.m as usize);
            product(k, f, &acc, lhs, rhs);
            let mut upcoming = left.read(k, next);
            upcoming.extend(right.read(k, next));
            for (&reg, value) in regs.iter().zip(upcoming) {
                k.set(reg, value);
            }
            product(k, f, &acc, &la, &rb);
        });
    } else {
        let four = k.u(4);
        k.for_(zero, end, four, |k, t| {
            for j in 0..4 {
                let u = add(k, t, j);
                let lhs = left.read(k, u);
                let rhs = right.read(k, u);
                product(k, f, &acc, &lhs, &rhs);
            }
        });
    }
    // Same rounding and packed SwiGLU output as the joint64 path.
    if pair {
        let h = k.coopmat_type(CoopElem::F16, 16, 16, 2);
        let unity = k.f(1.);
        let first = mul(&mut k, group, 256);
        let row = k.iadd(first, r);
        let base = mul(&mut k, row, 8);
        let eight = k.u(8);
        let col = k.udiv(c, eight);
        let base = k.iadd(base, col);
        for i in 0..tile.m {
            for j in 0..tile.n / 2 {
                let gate = k.get(acc[(i * tile.n + j) as usize]);
                let up = k.get(acc[(i * tile.n + j + tile.n / 2) as usize]);
                let mut out = gate;
                for l in 0..8 {
                    let v = k.coop_elem_f32(gate, l);
                    let u = k.coop_elem_f32(up, l);
                    let t = k.fmul(v, u);
                    let neg = k.fneg(v);
                    let e = k.exp(neg);
                    let denom = k.fadd(unity, e);
                    let result = k.fdiv(t, denom);
                    out = k.b.composite_insert(f, None, result, out, [l]).unwrap();
                }
                let half = k.coop_convert(h, out);
                let dst = add(&mut k, base, i * 128 + j * 2);
                k.coop_store(y, dst, half, 8);
            }
        }
    } else {
        let width = k.u(H);
        let col = mul(&mut k, gy, tile.n * 16);
        let row = mul(&mut k, r, H);
        let base = k.iadd(col, row);
        for i in 0..tile.m {
            for j in 0..tile.n {
                let value = k.get(acc[(i * tile.n + j) as usize]);
                let dst = add(&mut k, base, i * 16 * H + j * 16);
                let ptr = k.buf_ptr(y, dst);
                k.b.cooperative_matrix_store_khr(ptr, value, zero, Some(width), None, [])
                    .unwrap();
            }
        }
    }
    k.finish()
}
