//! Optional Pixtral paths. Only the image encoder sees this backend.
use super::*;

pub(super) const HEAD: u32 = 128;
pub(super) const WIDTH: u32 = 2048;
const KEYS: u32 = 512;

// One workgroup per (patch, head). Each subgroup evaluates one key at
// a time. Only one tile of logits lives in shared memory. The running
// maximum rescales both the numerator and denominator between tiles.
fn attention(sg: u32, grouped: bool) -> Emitted {
    let mut k = Kernel::new(HEAD, sg);
    let [q, key, v, out] = [0, 1, 2, 3].map(|i| k.buffer(i, Elem::F32));
    let scores = k.shared(KEYS, true);
    let scratch = k.shared(HEAD / sg + 1, true);
    let lane = k.lane();
    let tid = k.local_id();
    let warp = k.subgroup_id();
    let patches = k.num_groups(1);
    let hd = k.u(HEAD);
    let width = k.u(WIDTH);
    // Keep the grid shape identical. Consecutive groups can either
    // process all heads of one query or reuse the same head's K/V.
    let group = k.flat_group();
    let (h, base) = if grouped {
        let head = k.udiv(group, patches);
        let patch = k.umod(group, patches);
        let h = k.imul(head, hd);
        let row = k.imul(patch, width);
        (h, k.iadd(row, h))
    } else {
        let heads = k.group_id(0);
        (k.imul(heads, hd), k.imul(group, hd))
    };
    let query = (0..HEAD / sg)
        .map(|j| {
            let off = k.u(j * sg);
            let off = k.iadd(off, lane);
            let at = k.iadd(base, off);
            let x = k.ld(q, at);
            let d = k.iadd(h, off);
            (x, d)
        })
        .collect::<Vec<_>>();
    let zero = k.u(0);
    let one = k.u(1);
    let tile = k.u(KEYS);
    let warps = k.u(HEAD / sg);
    let first = k.ieq(lane, zero);
    let scale = k.f((HEAD as f32).sqrt().recip());
    let z = k.f(0.);
    let neg = k.f(-f32::MAX);
    let peak = k.var_f32(neg);
    let denom = k.var_f32(z);
    let num = k.var_f32(z);
    let channel = k.iadd(h, tid);
    k.for_(zero, patches, tile, |k, start| {
        let left = k.isub(patches, start);
        let tail = k.ult(left, tile);
        let n = k.select_u(tail, left, tile);
        let begin = k.imul(start, width);
        let maximum = k.var_f32(neg);
        k.for_(warp, n, warps, |k, j| {
            let row = k.imul(j, width);
            let row = k.iadd(begin, row);
            let mut s = z;
            for &(a, d) in &query {
                let at = k.iadd(row, d);
                let b = k.ld(key, at);
                s = k.fma(a, b, s);
            }
            let s = k.sg_fadd(s);
            let s = k.fmul(s, scale);
            let m = k.get(maximum);
            let m = k.fmax(m, s);
            k.set(maximum, m);
            k.if_(first, |k| k.sst(scores, j, s));
        });
        let m = k.get(maximum);
        let m = k.wg_reduce(m, scratch, true);
        let old = k.get(peak);
        let m = k.fmax(old, m);
        let diff = k.fsub(old, m);
        let correction = k.exp(diff);
        k.set(peak, m);
        let partial = k.var_f32(z);
        k.for_(tid, n, hd, |k, j| {
            let s = k.sld(scores, j);
            let s = k.fsub(s, m);
            let a = k.exp(s);
            k.sst(scores, j, a);
            let d = k.get(partial);
            let d = k.fadd(d, a);
            k.set(partial, d);
        });
        let d = k.get(partial);
        let d = k.wg_reduce(d, scratch, false);
        let prior = k.get(denom);
        let d = k.fma(prior, correction, d);
        k.set(denom, d);
        let prior = k.get(num);
        let prior = k.fmul(prior, correction);
        k.set(num, prior);
        let at = k.iadd(begin, channel);
        k.for_(zero, n, one, |k, j| {
            let row = k.imul(j, width);
            let idx = k.iadd(at, row);
            let value = k.ld(v, idx);
            let prob = k.sld(scores, j);
            let a = k.get(num);
            let a = k.fma(prob, value, a);
            k.set(num, a);
        });
        k.shared_barrier();
    });
    let a = k.get(num);
    let d = k.get(denom);
    let y = k.fdiv(a, d);
    let at = k.iadd(base, tid);
    k.st(out, at, y);
    done(format!("nano_vision_attention_{grouped}"), k, 4)
}

struct Workspace<'a> {
    gpu: &'a Gpu,
    arena: Arena,
    buffers: [Buffer; 4],
}
impl<'a> Workspace<'a> {
    fn new(gpu: &'a Gpu, size: u64) -> Result<Self> {
        let mut arena = Arena::new(gpu)?;
        let result = (|| -> Result<_> {
            Ok([
                arena.alloc(gpu, size, Place::Device)?,
                arena.alloc(gpu, size, Place::Device)?,
                arena.alloc(gpu, size, Place::Device)?,
                arena.alloc(gpu, size, Place::Host)?,
            ])
        })();
        match result {
            Ok(buffers) => Ok(Self {
                gpu,
                arena,
                buffers,
            }),
            Err(err) => {
                arena.destroy(gpu);
                Err(err)
            }
        }
    }
}
impl Drop for Workspace<'_> {
    fn drop(&mut self) {
        self.arena.destroy(self.gpu);
    }
}

pub struct Vision<'s, 'a> {
    stream: &'s mut Stream<'a>,
    attn: Option<Pipeline>,
    tiles: Option<Tiles>,
    stack: Option<resident::Stack<'a>>,
    workspace: Option<Workspace<'a>>,
}
impl<'a> Stream<'a> {
    pub fn vision(&mut self, mode: &str) -> Result<Vision<'_, 'a>> {
        let tiles = if matches!(mode, "tiled" | "dense" | "resident" | "cached" | "grouped") {
            Some(Tiles::new(self)?)
        } else {
            None
        };
        let stack = if matches!(mode, "resident" | "cached" | "grouped") {
            Some(resident::Stack::new(
                self.gpu,
                matches!(mode, "cached" | "grouped"),
            )?)
        } else {
            None
        };
        let attn = match mode {
            "ref" | "dense" => None,
            "attention" | "tiled" | "resident" | "cached" | "grouped"
                if matches!(self.gpu.subgroup, 32 | 64) =>
            {
                Some(Pipeline::new(
                    self.gpu,
                    &attention(self.gpu.subgroup, mode == "grouped"),
                )?)
            }
            _ => return Err(format!("unsupported vision mode {mode} or subgroup").into()),
        };
        Ok(Vision {
            stream: self,
            attn,
            tiles,
            stack,
            workspace: None,
        })
    }
}
impl Drop for Vision<'_, '_> {
    fn drop(&mut self) {
        if let Some(t) = &self.tiles {
            for p in t.pipes.values() {
                p.destroy(self.stream.gpu)
            }
        }
        if let Some(p) = &self.attn {
            p.destroy(self.stream.gpu)
        }
    }
}
impl Backend for Vision<'_, '_> {
    fn project(&mut self, w: Matrix<'_>, x: &[f32]) -> Result<Vec<f32>> {
        self.stream.project(w, x)
    }
    fn batch(&mut self, w: Matrix<'_>, x: &[f32]) -> Result<Vec<f32>> {
        if let Some(t) = &mut self.tiles {
            return t.run(self.stream, w, x);
        }
        self.stream.batch(w, x)
    }
    fn vision_stack(&mut self, model: &Checkpoint, x: &mut [f32], nx: usize) -> Result<bool> {
        match (&mut self.stack, &self.attn) {
            (Some(stack), Some(attn)) => stack.run(self.stream, attn, model, x, nx),
            _ => Ok(false),
        }
    }
    fn vision_attention(&mut self, q: &[f32], k: &[f32], v: &[f32]) -> Result<Vec<f32>> {
        let Some(pipe) = &self.attn else {
            return self.stream.vision_attention(q, k, v);
        };
        let gpu = self.stream.gpu;
        let n = q.len() / WIDTH as usize;
        if !(1..=12100).contains(&n)
            || q.len() != n * WIDTH as usize
            || q.len() != k.len()
            || q.len() != v.len()
        {
            return Err("invalid vision QKV".into());
        }
        let size = std::mem::size_of_val(q) as u64;
        if self
            .workspace
            .as_ref()
            .is_none_or(|w| w.buffers[0].size < size)
        {
            self.workspace = Some(Workspace::new(gpu, size)?);
        }
        let ws = self.workspace.as_mut().unwrap();
        for (src, buf) in [q, k, v].into_iter().zip(ws.buffers) {
            // FP32 storage buffers use the same byte layout as the input.
            let bytes =
                unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), size as usize) };
            ws.arena.upload(gpu, buf, 0, bytes)?;
        }
        let ranges = ws.buffers.map(Range::whole);
        gpu.run_once(|cb| {
            pipe.dispatch_grid(gpu, cb, &ranges, WIDTH / HEAD, n as u32);
            gpu.barrier_to_host(cb);
        })?;
        self.stream.stats.dispatches += 1;
        // The last buffer is coherent host memory. The fence completed above.
        Ok(
            unsafe { std::slice::from_raw_parts(ws.buffers[3].ptr.cast::<f32>(), q.len()) }
                .to_vec(),
        )
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn attention_emits() {
        for sg in [32, 64] {
            for grouped in [false, true] {
                assert_eq!(attention(sg, grouped).bindings, 4);
            }
            for cols in [588, 2048, 3072, 6144, 8192] {
                assert_eq!(tiled(cols, sg).bindings, 3)
            }
        }
    }
}
impl Vision<'_, '_> {
    pub fn stats(&self) -> &Stats {
        &self.stream.stats
    }
}

pub(super) const ROWS: u32 = 4;
pub(super) const TOKENS: u32 = 8;
const BATCH: usize = 256;

// A subgroup reuses each BF16 pair for eight patches and each FP32 pair
// for four output channels. Reduction order matches dense_grid.
pub(super) fn tiled(cols: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(sg, sg);
    let weights = k.buffer(0, Elem::U32);
    let x = k.buffer(1, Elem::F32);
    let y = k.buffer(2, Elem::F32);
    let r = k.u(ROWS);
    let t = k.u(TOKENS);
    let gx = k.num_groups(0);
    let rows = k.imul(gx, r);
    let row = k.group_id(0);
    let row = k.imul(row, r);
    let patch = k.group_id(1);
    let patch = k.imul(patch, t);
    let width = k.u(cols);
    let stride = k.u(cols / 2);
    let w0 = k.imul(row, stride);
    let x0 = k.imul(patch, width);
    let y0 = k.imul(patch, rows);
    let y0 = k.iadd(y0, row);
    let lane = k.lane();
    let step = k.u(sg);
    let zero = k.f(0.);
    let one = k.u(1);
    let shift = k.u(16);
    let mask = k.u(0xffff0000);
    let acc = std::array::from_fn::<_, { TOKENS as usize }, _>(|_| {
        std::array::from_fn::<_, { ROWS as usize }, _>(|_| k.var_f32(zero))
    });
    k.for_(lane, stride, step, |k, j| {
        let at = k.iadd(w0, j);
        let pairs = std::array::from_fn::<_, { ROWS as usize }, _>(|d| {
            let off = k.u(d as u32 * cols / 2);
            let idx = k.iadd(at, off);
            let pair = k.ld(weights, idx);
            let lo = k.shl(pair, shift);
            let hi = k.and(pair, mask);
            (k.bits_to_f(lo), k.bits_to_f(hi))
        });
        let two = k.iadd(j, j);
        let at = k.iadd(x0, two);
        for (i, sums) in acc.iter().enumerate() {
            let off = k.u(i as u32 * cols);
            let a = k.iadd(at, off);
            let b = k.iadd(a, one);
            let xa = k.ld(x, a);
            let xb = k.ld(x, b);
            for (&sum, &(lo, hi)) in sums.iter().zip(&pairs) {
                let val = k.get(sum);
                let val = k.fma(lo, xa, val);
                let val = k.fma(hi, xb, val);
                k.set(sum, val);
            }
        }
    });
    let z = k.u(0);
    let first = k.ieq(lane, z);
    for (i, sums) in acc.iter().enumerate() {
        let ii = k.u(i as u32);
        let off = k.imul(ii, rows);
        let at = k.iadd(y0, off);
        let vals = sums.map(|var| {
            let a = k.get(var);
            k.sg_fadd(a)
        });
        k.if_(first, |k| {
            for (j, a) in vals.into_iter().enumerate() {
                let jj = k.u(j as u32);
                let addr = k.iadd(at, jj);
                k.st(y, addr, a);
            }
        });
    }
    done(format!("nano_vision_tile_{cols}"), k, 3)
}
struct Tiles {
    pipes: HashMap<usize, Pipeline>,
    src: Buffer,
    x: Buffer,
    y: Buffer,
}
impl Tiles {
    fn new(stream: &mut Stream<'_>) -> Result<Self> {
        let size = (BATCH * 8192 * 4) as u64;
        let [src, x, y] = if let Some(buffers) = stream.vision_io {
            buffers
        } else {
            let gpu = stream.gpu;
            let buffers = [
                stream.arena.alloc(gpu, size, Place::Host)?,
                stream.arena.alloc(gpu, size, Place::DeviceOnly)?,
                stream.arena.alloc(gpu, size, Place::Host)?,
            ];
            stream.vision_io = Some(buffers);
            buffers
        };
        Ok(Self {
            pipes: HashMap::new(),
            src,
            x,
            y,
        })
    }
    fn run(&mut self, stream: &mut Stream<'_>, w: Matrix<'_>, x: &[f32]) -> Result<Vec<f32>> {
        let gpu = stream.gpu;
        if x.is_empty() || w.cols == 0 || x.len() % w.cols != 0 {
            return Err("invalid vision batch".into());
        }
        if w.cols > 8192
            || w.rows > 8192
            || w.rows % ROWS as usize != 0
            || w.cols % 2 != 0
            || w.scales.is_some()
            || stream.mx.contains_key(&(w.weights.as_ptr() as usize))
        {
            return stream.batch(w, x);
        }
        let (weights, _) = stream.resident(w)?;
        if let std::collections::hash_map::Entry::Vacant(slot) = self.pipes.entry(w.cols) {
            slot.insert(Pipeline::new(gpu, &tiled(w.cols as u32, gpu.subgroup))?);
        }
        let pipe = &self.pipes[&w.cols];
        let ranges = [weights, self.x, self.y].map(Range::whole);
        let mut y = Vec::with_capacity(x.len() / w.cols * w.rows);
        for src in x.chunks(BATCH * w.cols) {
            let n = src.len() / w.cols;
            let groups = (n as u32).div_ceil(TOKENS);
            let padded = (groups * TOKENS) as usize * w.cols;
            // Host mappings are BATCH x 8192. Padded patches have independent outputs.
            unsafe {
                let p = self.src.ptr.cast::<f32>();
                std::ptr::copy_nonoverlapping(src.as_ptr(), p, src.len());
                std::ptr::write_bytes(p.add(src.len()), 0, padded - src.len());
            }
            gpu.run_once(|cb| {
                let region = ash::vk::BufferCopy::default().size((padded * 4) as u64);
                unsafe {
                    gpu.device
                        .cmd_copy_buffer(cb, self.src.buf, self.x.buf, &[region])
                };
                gpu.barrier(cb);
                pipe.dispatch_grid(gpu, cb, &ranges, w.rows as u32 / ROWS, groups);
                gpu.barrier_to_host(cb);
            })?;
            let result =
                unsafe { std::slice::from_raw_parts(self.y.ptr.cast::<f32>(), n * w.rows) };
            y.extend_from_slice(result);
            stream.stats.dispatches += 1;
            stream.stats.vectors += n;
        }
        Ok(y)
    }
}
