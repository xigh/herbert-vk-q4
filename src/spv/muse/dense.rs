//! Joint64 FP16. One workgroup owns a full 256 x 128 output panel.
//! Specialization is limited to these four fixed Muse descriptor layouts.
use super::super::*;
use crate::model::muse::{FF, H};

fn offset(k: &mut Kernel, x: Word, n: u32) -> Word {
    let c = k.u(n);
    k.iadd(x, c)
}
fn scale(k: &mut Kernel, x: Word, n: u32) -> Word {
    let c = k.u(n);
    k.imul(x, c)
}

// Each lane carries a fraction of a K=64 slice into the next iteration.
// Striped readers still write LDS with a nine-vector pitch per row.
struct Stream {
    src: Buf,
    tile: Shared,
    global: Word,
    local: Word,
    pitch: u32,
    regs: Vec<Var>,
}
impl Stream {
    fn new(k: &mut Kernel, src: Buf, base: Word, lane: Word, pitch: u32, count: u32) -> Self {
        let tile = k.shared_vec4(count * 32 * 9);
        let p = k.u(pitch);
        let strip = k.udiv(lane, p);
        let start = scale(k, strip, pitch * count);
        let within = k.umod(lane, p);
        let index = k.iadd(start, within);
        let eight = k.u(8);
        let pad = k.udiv(index, eight);
        let local = k.iadd(index, pad);
        let global = k.iadd(base, index);
        let regs = (0..count)
            .map(|i| {
                let at = offset(k, global, i * pitch);
                let v = k.ld(src, at);
                k.var_uvec4(v)
            })
            .collect();
        Self {
            src,
            tile,
            global,
            local,
            pitch,
            regs,
        }
    }
    fn deposit(&self, k: &mut Kernel) {
        for (i, &v) in self.regs.iter().enumerate() {
            let at = offset(k, self.local, i as u32 * self.pitch / 8 * 9);
            let x = k.get(v);
            k.sst(self.tile, at, x);
        }
    }
    fn advance(&self, k: &mut Kernel, next: Word) {
        let delta = scale(k, next, self.regs.len() as u32 * 4);
        let addr = k.iadd(self.global, delta);
        for (i, &v) in self.regs.iter().enumerate() {
            let at = offset(k, addr, i as u32 * self.pitch);
            let x = k.ld(self.src, at);
            k.set(v, x);
        }
    }
}

pub(super) fn emit(name: &str) -> Option<Vec<Word>> {
    let depth = match name {
        "body_gate1" | "tip_q_main" => H,
        "rows_down12" => FF,
        "tip_o_main" => 4096,
        _ => return None,
    };
    let pair = name == "body_gate1";
    let wide = name == "tip_q_main";
    let mut k = Kernel::new(256, 32);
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
    let n = k.u(16);
    let arr = k.b.type_array(f, n);
    let acc = k.var(arr);
    let p = k.ptr(spirv::StorageClass::Function, f);
    let cell = |k: &mut Kernel, i| Var {
        ty: f,
        var: k.b.access_chain(p, None, acc.var, [i]).unwrap(),
    };
    k.for_(zero, n, one, |k, i| {
        let v = cell(k, i);
        let z = k.coopmat_zero(f);
        k.set(v, z);
    });
    let group = k.group_id(1);
    let lane = k.local_id();
    let sg = k.subgroup_id();
    let sr = k.udiv(sg, two);
    let sc = k.umod(sg, two);
    let r = scale(&mut k, sr, 64);
    let c = scale(&mut k, sc, 64);
    let row_base = scale(&mut k, r, 9);
    let col_base = scale(&mut k, sc, if pair { 32 * 9 } else { 64 * 9 });
    let weights = scale(&mut k, group, depth * 16);
    let left = Stream::new(&mut k, x, zero, lane, if pair { 32 } else { 256 }, 8);
    let right = Stream::new(&mut k, w, weights, lane, if pair { 16 } else { 256 }, 4);
    let end = k.u(depth);
    let step = k.u(128);
    k.for_(zero, end, step, |k, outer| {
        for delta in [64, 128] {
            let at = offset(k, outer, delta);
            let next = if delta == 128 {
                let more = k.ult(at, end);
                k.select_u(more, at, zero)
            } else {
                at
            };
            left.deposit(k);
            right.deposit(k);
            right.advance(k, next);
            k.shared_barrier();
            left.advance(k, next);
            let mut lhs = [0; 16];
            let mut rhs = [0; 16];
            // Fetch operands ahead of first use. K order within a sum is fixed.
            for slot in 0..64usize {
                for q in 0..16usize {
                    let z = q / 4;
                    let j = q % 4;
                    if (16 * z + 4 * j).saturating_sub(1) == slot {
                        let addr = offset(k, row_base, (j * 16 * 9 + z * 2) as u32);
                        lhs[q] = k.coop_load_shared(a, left.tile, addr, false, 9);
                    }
                    if (16 * z + j).saturating_sub(if pair { 3 } else { 2 }) == slot {
                        let col = if pair {
                            j % 2 * 16 + j / 2 * 64
                        } else {
                            j * 16
                        };
                        let addr = offset(k, col_base, (col * 9 + z * 2) as u32);
                        rhs[q] = k.coop_load_shared(b, right.tile, addr, true, 9);
                    }
                }
                let ij = k.u((slot % 16) as u32);
                let dest = cell(k, ij);
                let prev = k.get(dest);
                let product = k.coop_muladd(f, lhs[slot / 4], rhs[slot / 16 * 4 + slot % 4], prev);
                k.set(dest, product);
            }
            k.shared_barrier();
        }
    });
    if pair {
        let h = k.coopmat_type(CoopElem::F16, 16, 16, 2);
        let unity = k.f(1.);
        let panel = scale(&mut k, group, 256);
        let row = k.iadd(panel, r);
        let start = scale(&mut k, row, 8);
        let sub = scale(&mut k, sc, 4);
        let base = k.iadd(start, sub);
        for i in 0..4 {
            for j in 0..2 {
                let ig = k.u(4 * i + j);
                let iu = k.u(4 * i + j + 2);
                let g = cell(&mut k, ig);
                let u = cell(&mut k, iu);
                let gate = k.get(g);
                let up = k.get(u);
                let mut out = gate;
                for l in 0..8 {
                    let v = k.coop_elem_f32(gate, l);
                    let multiplier = k.coop_elem_f32(up, l);
                    let t = k.fmul(v, multiplier);
                    let neg = k.fneg(v);
                    let e = k.exp(neg);
                    let d = k.fadd(unity, e);
                    let product = k.fdiv(t, d);
                    out = k.b.composite_insert(f, None, product, out, [l]).unwrap();
                }
                let half = k.coop_convert(h, out);
                let dst = offset(&mut k, base, i * 128 + j * 2);
                k.coop_store(y, dst, half, 8);
            }
        }
    } else {
        let col = scale(&mut k, group, 128);
        let (width, start) = if wide {
            let limit = k.u(8192);
            let big = k.ult(col, limit);
            let q = k.u(4096);
            let kv = k.u(256);
            let width = k.select_u(big, q, kv);
            let panel = k.udiv(col, width);
            let first = k.imul(panel, width);
            let local = k.isub(col, first);
            let base = scale(&mut k, first, 256);
            (width, k.iadd(base, local))
        } else {
            (k.u(H), col)
        };
        let base = k.iadd(start, c);
        for i in 0..4 {
            let row = offset(&mut k, r, i * 16);
            let delta = k.imul(row, width);
            let first = k.iadd(base, delta);
            for j in 0..4 {
                let idx = k.u(i * 4 + j);
                let v = cell(&mut k, idx);
                let value = k.get(v);
                let dst = offset(&mut k, first, j * 16);
                let ptr = k.buf_ptr(y, dst);
                k.b.cooperative_matrix_store_khr(ptr, value, zero, Some(width), None, [])
                    .unwrap();
            }
        }
    }
    Some(k.finish())
}
