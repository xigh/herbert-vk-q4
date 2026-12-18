//! Keep the 30 image blocks in VRAM. Only the initial and final hidden
//! states and one table of 2D rotations cross the bus on a warm pass.
use super::{
    vision::{tiled, HEAD, ROWS, TOKENS, WIDTH},
    *,
};
use crate::model::nemochonk::vision::rotation;

fn norm(sg: u32) -> Emitted {
    let mut k = Kernel::new(256, sg);
    let x = k.buffer(0, Elem::F32);
    let gain = k.buffer(1, Elem::U32);
    let y = k.buffer(2, Elem::F32);
    let scratch = k.shared(256 / sg + 1, true);
    let tid = k.local_id();
    let patch = k.group_id(0);
    let n = k.u(WIDTH);
    let base = k.imul(patch, n);
    let mut sum = k.f(0.);
    let shift = k.u(16);
    let mask = k.u(0xffff0000);
    let one = k.u(1);
    let mut vals = Vec::new();
    for j in 0..4 {
        let off = k.u(256 * j);
        let at = k.iadd(tid, off);
        let pair = k.ld(gain, at);
        let lo = k.shl(pair, shift);
        let hi = k.and(pair, mask);
        let idx = k.iadd(at, at);
        let a = k.iadd(base, idx);
        let b = k.iadd(a, one);
        for (i, g) in [(a, lo), (b, hi)] {
            let v = k.ld(x, i);
            sum = k.fma(v, v, sum);
            vals.push((i, v, k.bits_to_f(g)));
        }
    }
    let sum = k.wg_reduce(sum, scratch, false);
    let inv = k.f(1. / WIDTH as f32);
    let eps = k.f(1e-5);
    let ms = k.fma(sum, inv, eps);
    let scale = k.rsqrt(ms);
    for (i, v, g) in vals {
        let t = k.fmul(v, scale);
        let z = k.fmul(t, g);
        k.st(y, i, z);
    }
    done("nano_vision_rms", k, 3)
}

fn rotate(sg: u32) -> Emitted {
    let mut k = Kernel::new(256, sg);
    let [q, key, table] = [0, 1, 2].map(|i| k.buffer(i, Elem::F32));
    let pair = k.global_id();
    let at = k.iadd(pair, pair);
    let one = k.u(1);
    let next = k.iadd(at, one);
    let hd = k.u(HEAD);
    let width = k.u(WIDTH);
    let patch = k.udiv(at, width);
    let ch = k.umod(at, hd);
    let base = k.imul(patch, hd);
    let i = k.iadd(base, ch);
    let j = k.iadd(i, one);
    let s = k.ld(table, i);
    let c = k.ld(table, j);
    for buf in [q, key] {
        let a = k.ld(buf, at);
        let b = k.ld(buf, next);
        let ac = k.fmul(a, c);
        let bs = k.fmul(b, s);
        let bc = k.fmul(b, c);
        let a_s = k.fmul(a, s);
        let u = k.fsub(ac, bs);
        let v = k.fadd(a_s, bc);
        k.st(buf, at, u);
        k.st(buf, next, v);
    }
    done("nano_vision_rope", k, 3)
}

fn combine(sg: u32, gate: bool) -> Emitted {
    let mut k = Kernel::new(256, sg);
    let a = k.buffer(0, Elem::F32);
    let b = k.buffer(1, Elem::F32);
    let i = k.global_id();
    let x = k.ld(a, i);
    let y = k.ld(b, i);
    let z = if gate {
        let neg = k.fneg(x);
        let e = k.exp(neg);
        let one = k.f(1.);
        let d = k.fadd(one, e);
        let silu = k.fdiv(x, d);
        k.fmul(silu, y)
    } else {
        k.fadd(x, y)
    };
    k.st(a, i, z);
    done(format!("nano_vision_combine_{gate}"), k, 2)
}

struct Scratch<'a>(&'a Gpu, Arena);
impl Drop for Scratch<'_> {
    fn drop(&mut self) {
        self.1.destroy(self.0)
    }
}
struct Buffers<'a> {
    scratch: Scratch<'a>,
    memory: [Buffer; 9],
}
impl<'a> Buffers<'a> {
    fn new(gpu: &'a Gpu, bytes: u64) -> Result<Self> {
        let mut scratch = Scratch(gpu, Arena::new(gpu)?);
        let arena = &mut scratch.1;
        let memory = [
            arena.alloc(gpu, bytes, Place::Device)?,
            arena.alloc(gpu, bytes * HEAD as u64 / WIDTH as u64, Place::Device)?,
            arena.alloc(gpu, bytes, Place::DeviceOnly)?,
            arena.alloc(gpu, bytes, Place::DeviceOnly)?,
            arena.alloc(gpu, bytes, Place::DeviceOnly)?,
            arena.alloc(gpu, bytes, Place::DeviceOnly)?,
            arena.alloc(gpu, 3 * bytes, Place::DeviceOnly)?,
            arena.alloc(gpu, 3 * bytes, Place::DeviceOnly)?,
            arena.alloc(gpu, bytes, Place::Host)?,
        ];
        Ok(Self { scratch, memory })
    }
}
pub(super) struct Stack<'a> {
    reuse: bool,
    buffers: Option<Buffers<'a>>,
    gpu: &'a Gpu,
    pipes: Vec<Pipeline>,
}
impl Drop for Stack<'_> {
    fn drop(&mut self) {
        for p in &self.pipes {
            p.destroy(self.gpu)
        }
    }
}
fn as_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}
impl<'a> Stack<'a> {
    pub(super) fn new(gpu: &'a Gpu, reuse: bool) -> Result<Self> {
        let sg = gpu.subgroup;
        let mut this = Self {
            gpu,
            pipes: Vec::new(),
            reuse,
            buffers: None,
        };
        for e in [
            norm(sg),
            rotate(sg),
            combine(sg, false),
            combine(sg, true),
            tiled(WIDTH, sg),
            tiled(3 * WIDTH, sg),
        ] {
            this.pipes.push(Pipeline::new(gpu, &e)?);
        }
        Ok(this)
    }
    pub(super) fn run(
        &mut self,
        stream: &mut Stream<'_>,
        attn: &Pipeline,
        model: &Checkpoint,
        x: &mut [f32],
        nx: usize,
    ) -> Result<bool> {
        if !std::ptr::eq(stream.model, model)
            || x.is_empty()
            || nx == 0
            || nx > 110
            || x.len() % (nx * WIDTH as usize) != 0
            || x.len() > 12100 * WIDTH as usize
        {
            return Err("invalid visual hidden state".into());
        }
        let gpu = self.gpu;
        let n = (x.len() / WIDTH as usize) as u32;
        let padded = n.div_ceil(TOKENS) * TOKENS;
        let bytes = (padded * WIDTH * 4) as u64;
        if bytes * 3 > gpu.props.limits.max_storage_buffer_range as u64 || !stream.mx.is_empty() {
            return Ok(false);
        }
        let mut weights = Vec::with_capacity(30);
        for i in 0..30 {
            let mut row = Vec::with_capacity(9);
            for w in model.vision_weights(i)? {
                row.push(stream.resident(w)?.0);
            }
            weights.push(row);
        }
        let mut once;
        let buffers = if self.reuse {
            if self
                .buffers
                .as_ref()
                .is_none_or(|b| b.memory[0].size < bytes)
            {
                // One 1024-patch workspace covers images up to 448x448.
                self.buffers = Some(Buffers::new(gpu, bytes.max(1024 * WIDTH as u64 * 4))?);
            }
            self.buffers.as_mut().unwrap()
        } else {
            once = Buffers::new(gpu, bytes)?;
            &mut once
        };
        let [state, table, a, q, key, v, gate, up, output] = buffers.memory;
        let arena = &mut buffers.scratch.1;
        arena.upload(gpu, state, 0, as_bytes(x))?;
        let actual = std::mem::size_of_val(x) as u64;
        if actual < bytes {
            arena.upload(gpu, state, actual, &vec![0; (bytes - actual) as usize])?
        }
        let mut angles = Vec::with_capacity(n as usize * HEAD as usize);
        for i in 0..n as usize {
            for j in 0..HEAD as usize / 2 {
                let (s, c) = rotation(i, j, nx);
                angles.extend([s, c]);
            }
        }
        arena.upload(gpu, table, 0, as_bytes(&angles))?;
        let [norm, rope, residual, silu, mm, down] = &self.pipes[..] else {
            unreachable!()
        };
        gpu.run_once(|cb| {
            let project = |pipe: &Pipeline, w, input, out, rows| {
                pipe.dispatch_grid(
                    gpu,
                    cb,
                    &[w, input, out].map(Range::whole),
                    rows / ROWS,
                    padded / TOKENS,
                );
            };
            for w in &weights {
                norm.dispatch_grid(gpu, cb, &[state, w[0], a].map(Range::whole), padded, 1);
                for (j, buf) in [q, key, v].into_iter().enumerate() {
                    project(mm, w[j + 1], a, buf, WIDTH);
                }
                // Padded patches participate only in pointwise operations.
                // Neither the query nor the key domain contains padding.
                rope.dispatch_grid(gpu, cb, &[q, key, table].map(Range::whole), WIDTH / 512, n);
                attn.dispatch_grid(gpu, cb, &[q, key, v, a].map(Range::whole), WIDTH / HEAD, n);
                project(mm, w[4], a, q, WIDTH);
                residual.dispatch_grid(gpu, cb, &[state, q].map(Range::whole), WIDTH / 256, padded);
                norm.dispatch_grid(gpu, cb, &[state, w[5], a].map(Range::whole), padded, 1);
                project(mm, w[6], a, gate, 3 * WIDTH);
                project(mm, w[7], a, up, 3 * WIDTH);
                silu.dispatch_grid(
                    gpu,
                    cb,
                    &[gate, up].map(Range::whole),
                    3 * WIDTH / 256,
                    padded,
                );
                project(down, w[8], gate, q, WIDTH);
                residual.dispatch_grid(gpu, cb, &[state, q].map(Range::whole), WIDTH / 256, padded);
            }
            let region = ash::vk::BufferCopy::default().size(actual);
            unsafe {
                gpu.device
                    .cmd_copy_buffer(cb, state.buf, output.buf, &[region])
            };
            gpu.barrier_to_host(cb);
        })?;
        // A host-coherent copy of exactly the unpadded state, after the fence.
        unsafe { std::ptr::copy_nonoverlapping(output.ptr.cast::<f32>(), x.as_mut_ptr(), x.len()) }
        stream.stats.dispatches += 30 * 14;
        stream.stats.vectors += 30 * 7 * n as usize;
        Ok(true)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stack_emits() {
        for sg in [32, 64] {
            assert_eq!(norm(sg).bindings, 3);
            assert_eq!(rotate(sg).bindings, 3);
            for gate in [false, true] {
                assert_eq!(combine(sg, gate).bindings, 2)
            }
        }
    }
}
