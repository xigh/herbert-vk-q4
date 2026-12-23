//! H48 affine, FP16 reference and compressed weight panels. One workgroup owns a full 256 x 128 output panel.
//! Specialization is limited to these four fixed Muse descriptor layouts.
use super::super::*;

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

#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Path {
    Dense,
    Row,
    Tiled,
    Half,
    Early,
    Short,
    Join,
    Wide,
    Stripe,
    Cross,
}
struct Codes {
    other: Option<(Buf, Word)>,
    src: Buf,
    tile: Shared,
    local: Word,
    global: Word,
    stride: u32,
    bits: u32,
    path: Path,
    regs: Vec<Var>,
}
impl Codes {
    fn new(
        k: &mut Kernel,
        src: Buf,
        group: Word,
        lane: Word,
        depth: u32,
        bits: u32,
        path: Path,
        other: Option<Buf>,
    ) -> Self {
        let tile = k.shared_vec4(128 * 9);
        let two = k.u(2);
        let row = k.udiv(lane, two);
        let pos = scale(k, lane, 4);
        let local = k.iadd(pos, row);
        let (block, row, other) = if let Some(up) = other {
            assert_eq!(path, Path::Row);
            let half = k.u(64);
            let gate = k.ult(row, half);
            (
                scale(k, group, 2 * depth * (bits + 1)),
                k.umod(row, half),
                Some((up, gate)),
            )
        } else {
            (scale(k, group, 4 * depth * (bits + 1)), row, None)
        };
        let (global, stride) = if matches!(
            path,
            Path::Row | Path::Join | Path::Stripe | Path::Cross | Path::Wide
        ) {
            let at = scale(k, row, if path == Path::Stripe { 8 } else { depth / 32 });
            let half = k.umod(lane, two);
            let at = k.iadd(at, half);
            let off = scale(k, at, bits + 1);
            (k.iadd(block, off), 2 * (bits + 1))
        } else {
            (k.iadd(block, lane), 256 * (bits + 1))
        };
        let zero = k.u(0);
        let regs = (0..=bits).map(|_| k.var_u32(zero)).collect();
        let data = Self {
            other,
            src,
            tile,
            global,
            local,
            bits,
            path,
            stride,
            regs,
        };
        data.load(k, global);
        data
    }
    fn load(&self, k: &mut Kernel, base: Word) {
        let fetch = |k: &mut Kernel, src: Buf| {
            for (i, &v) in self.regs.iter().enumerate() {
                let at = offset(
                    k,
                    base,
                    i as u32
                        * if matches!(
                            self.path,
                            Path::Row | Path::Join | Path::Stripe | Path::Cross | Path::Wide
                        ) {
                            1
                        } else {
                            256
                        },
                );
                let data = k.ld(src, at);
                k.set(v, data);
            }
        };
        if let Some((up, gate)) = self.other {
            k.if_else(gate, |k| fetch(k, self.src), |k| fetch(k, up));
        } else {
            fetch(k, self.src);
        }
    }
    fn advance(&self, k: &mut Kernel, next: Word) {
        let size = k.u(64);
        let t = k.udiv(next, size);
        let delta = if self.path == Path::Stripe {
            let four = k.u(4);
            let block = k.udiv(t, four);
            let intra = k.umod(t, four);
            let off = scale(k, block, 4 * 128);
            let off = k.iadd(off, intra);
            scale(k, off, self.stride)
        } else {
            scale(k, t, self.stride)
        };
        let base = k.iadd(self.global, delta);
        self.load(k, base);
    }
    fn deposit(&self, k: &mut Kernel) {
        let meta = k.get(self.regs[0]);
        let step = k.ieee_f16(meta, false);
        let bias = k.ieee_f16(meta, true);
        let mask = k.u((1 << self.bits) - 1);
        let half = matches!(self.path, Path::Half | Path::Early | Path::Short);
        let h = if half {
            let ab = k.h2_from_bits(meta);
            let ty = k.h2_type();
            let step = k.b.vector_shuffle(ty, None, ab, ab, [0, 0]).unwrap();
            let bias = k.b.vector_shuffle(ty, None, ab, ab, [1, 1]).unwrap();
            let magic = k.u(0x64006400);
            let base = k.h2_from_bits(magic);
            Some((step, bias, magic, base))
        } else {
            None
        };
        for j in 0..4 {
            let out = std::array::from_fn(|i| {
                let first = j * 8 + 2 * i as u32;
                let v = k.get(self.regs[(1 + first * self.bits / 32) as usize]);
                let bit = k.u(first * self.bits % 32);
                if let Some((step, bias, magic, base)) = h {
                    // A mantissa of q at exponent 10 represents exactly 1024 + q.
                    let q = k.shr(v, bit);
                    let shift = k.u(16 - self.bits);
                    let upper = k.shl(q, shift);
                    let low = k.and(q, mask);
                    let q = k.or(upper, low);
                    let m = k.u(((1 << self.bits) - 1) * 65537);
                    let q = k.and(q, m);
                    let raw = k.or(q, magic);
                    let raw = k.h2_from_bits(raw);
                    let x = k.h2_sub(raw, base);
                    let pair = k.h2_fma(x, step, bias);
                    k.b.bitcast(k.ty_u32(), None, pair).unwrap()
                } else {
                    let mut code = |off| {
                        let s = k.u((first + off) * self.bits % 32);
                        let v = k.shr(v, s);
                        let v = k.and(v, mask);
                        let x = k.u2f(v);
                        k.fma(x, step, bias)
                    };
                    let a = code(0u32);
                    let b = code(1u32);
                    k.pack_half2(a, b)
                }
            });
            let vec = k.uvec4(out);
            let slot = offset(k, self.local, j);
            k.sst(self.tile, slot, vec);
        }
    }
}
enum Weight {
    F(Stream),
    Q(Codes),
}
impl Weight {
    fn deposit(&self, k: &mut Kernel) {
        match self {
            Self::F(s) => s.deposit(k),
            Self::Q(s) => s.deposit(k),
        }
    }
    fn advance(&self, k: &mut Kernel, next: Word) {
        match self {
            Self::F(s) => s.advance(k, next),
            Self::Q(s) => s.advance(k, next),
        }
    }
    fn tile(&self) -> Shared {
        match self {
            Self::F(s) => s.tile,
            Self::Q(s) => s.tile,
        }
    }
}

#[cfg(test)]
pub(crate) fn emit(depth: u32, bits: u32, path: Path, pair: bool) -> Vec<Word> {
    scheduled(depth, bits, path, pair, 0)
}
// (activation pitch in uvec4, lhs lead, rhs lead, load order,
//  transpose accumulator visitation, swap subgroup axes).
pub(crate) const SCHEDULES: [(u32, usize, usize, u8, bool, bool); 21] = [
    (0, 1, 0, 0, false, false),
    (32, 1, 3, 0, false, false),
    (16, 1, 3, 0, false, false),
    (256, 1, 3, 0, false, false),
    (64, 1, 3, 0, false, false),
    (128, 1, 3, 0, false, false),
    (32, 0, 0, 0, false, false),
    (32, 2, 4, 0, false, false),
    (32, 3, 1, 0, true, false),
    (32, 1, 3, 1, false, false),
    (32, 1, 3, 2, false, false),
    (32, 1, 3, 3, false, false),
    (32, 1, 3, 4, false, false),
    (32, 1, 3, 5, false, false),
    (32, 1, 3, 0, false, true),
    (256, 1, 2, 0, false, true),
    (32, 0, 0, 0, true, true),
    (256, 3, 1, 2, true, false),
    (64, 2, 4, 3, false, true),
    (16, 1, 2, 2, false, false),
    (256, 1, 3, 5, false, true),
];
pub(crate) fn scheduled(depth: u32, bits: u32, path: Path, pair: bool, index: usize) -> Vec<Word> {
    let (pitch, la, lb, order, transpose, swap) = SCHEDULES[index];
    let lb = if index == 0 {
        if pair {
            3
        } else {
            2
        }
    } else {
        lb
    };
    let mut k = Kernel::new(256, 32);
    k.vulkan_memory_model();
    let x = k.buffer(0, Elem::UVec4);
    let w = k.buffer(
        1,
        if path == Path::Dense {
            Elem::UVec4
        } else {
            Elem::U32
        },
    );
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
    let (sr, sc) = if swap {
        let four = k.u(4);
        (k.umod(sg, four), k.udiv(sg, four))
    } else {
        (sr, sc)
    };
    let r = scale(&mut k, sr, 64);
    let c = scale(&mut k, sc, 64);
    let row_base = scale(&mut k, r, 9);
    let col_base = scale(&mut k, sc, if pair { 32 * 9 } else { 64 * 9 });
    let weights = scale(&mut k, group, depth * 16);
    let left = Stream::new(
        &mut k,
        x,
        zero,
        lane,
        if pitch != 0 {
            pitch
        } else if path == Path::Cross {
            16
        } else if pair {
            32
        } else {
            256
        },
        8,
    );
    let right = if path == Path::Dense {
        Weight::F(Stream::new(&mut k, w, weights, lane, 256, 4))
    } else {
        let up = (pair && path == Path::Row).then(|| {
            let up = k.buffer(2, Elem::U32);
            k.nonwritable(up);
            up
        });
        Weight::Q(Codes::new(&mut k, w, group, lane, depth, bits, path, up))
    };
    let end = k.u(depth);
    let unroll = if path == Path::Short { 64 } else { 128 };
    let step = k.u(unroll);
    k.for_(zero, end, step, |k, outer| {
        for delta in (64..=unroll).step_by(64) {
            let at = offset(k, outer, delta);
            let next = if delta == unroll {
                let more = k.ult(at, end);
                k.select_u(more, at, zero)
            } else {
                at
            };
            if order >= 3 {
                right.deposit(k);
            }
            if order == 4 {
                right.advance(k, next);
            }
            left.deposit(k);
            if order == 1 || matches!(path, Path::Early | Path::Cross) {
                left.advance(k, next);
            }
            if order < 3 {
                right.deposit(k);
            }
            if order != 4 && order != 2 && order != 5 {
                right.advance(k, next);
            }
            k.shared_barrier();
            if order == 2 {
                right.advance(k, next);
            }
            if order != 1 && !matches!(path, Path::Early | Path::Cross) {
                left.advance(k, next);
            }
            if order == 5 {
                right.advance(k, next);
            }
            let mut lhs = [0; 16];
            let mut rhs = [0; 16];
            // Fetch operands ahead of first use. K order within a sum is fixed.
            for slot in 0..64usize {
                for q in 0..16usize {
                    let z = q / 4;
                    let j = q % 4;
                    if (16 * z + if transpose { j } else { 4 * j }).saturating_sub(la) == slot {
                        let addr = offset(k, row_base, (j * 16 * 9 + z * 2) as u32);
                        lhs[q] = k.coop_load_shared(a, left.tile, addr, false, 9);
                    }
                    if (16 * z + if transpose { 4 * j } else { j }).saturating_sub(lb) == slot {
                        let col = if pair {
                            j % 2 * 16 + j / 2 * 64
                        } else {
                            j * 16
                        };
                        let addr = offset(k, col_base, (col * 9 + z * 2) as u32);
                        rhs[q] = k.coop_load_shared(b, right.tile(), addr, true, 9);
                    }
                }
                let slot = if transpose {
                    slot / 16 * 16 + slot % 4 * 4 + (slot / 4) % 4
                } else {
                    slot
                };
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
        let (width, start) = if path == Path::Wide {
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
            let panels = k.num_groups(1);
            (scale(&mut k, panels, 128), col)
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
    k.finish()
}

// Matched controls for the arithmetic throughput with resident operands.
// Each wave executes 8192 products. Store all accumulators for verification.
#[cfg(test)]
pub(crate) fn peak(integer: bool, chains: u32) -> Vec<Word> {
    assert!([1, 4, 8].contains(&chains));
    let mut k = Kernel::new(32, 32);
    k.vulkan_memory_model();
    let x = k.buffer(0, Elem::UVec4);
    let w = k.buffer(1, Elem::UVec4);
    k.nonwritable(x);
    k.nonwritable(w);
    let out = k.buffer(3, if integer { Elem::U32 } else { Elem::F32 });
    let ab = if integer { CoopElem::U8 } else { CoopElem::F16 };
    let acc = if integer {
        CoopElem::U32
    } else {
        CoopElem::F32
    };
    let a = k.coopmat_type(ab, 16, 16, 0);
    let b = k.coopmat_type(ab, 16, 16, 1);
    let f = k.coopmat_type(acc, 16, 16, 2);
    let zero = k.u(0);
    let one = k.u(1);
    let end = k.u(128);
    let stride = if integer { 1 } else { 2 };
    let lhs = k.coop_load(a, x, zero, false, stride);
    let rhs = k.coop_load(b, w, zero, true, stride);
    let accum: Vec<_> = (0..chains)
        .map(|i| {
            let init = k.coopmat_fill(f, acc, i as f32);
            k.var_of(f, init)
        })
        .collect();
    k.for_(zero, end, one, |k, _| {
        for i in 0..64 {
            let v = accum[(i % chains) as usize];
            let prev = k.get(v);
            let value = if integer {
                k.coop_muladd_signed(f, lhs, rhs, prev)
            } else {
                k.coop_muladd(f, lhs, rhs, prev)
            };
            k.set(v, value);
        }
    });
    let group = k.group_id(0);
    let base = scale(&mut k, group, 256 * chains);
    for (i, &v) in accum.iter().enumerate() {
        let ptr = offset(&mut k, base, i as u32 * 256);
        let value = k.get(v);
        k.coop_store(out, ptr, value, 16);
    }
    k.finish()
}
