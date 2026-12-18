//! Optional text schedules. Preserve the reference router,
//! slot order and tensor formats. The default cache policy is LRU.
use super::*;
use crate::model::nemochonk::{activate, ExpertGroups, HIDDEN, LATENT};

const ROUTES: usize = 10;
const MAX_SLOTS: usize = 1024;
#[derive(Default)]
pub(super) struct Text {
    group: bool,
    pub(super) pack: bool,
    gpu_act: bool,
    pub(super) staged: bool,
    pub(super) overlap: bool,
    wide: bool,
    pub(super) weighted: bool,
    pub(super) decay: bool,
    dual: bool,
    pub(super) memo: bool,
    pooled: bool,
    upload_pool: Option<std::sync::Arc<rayon::ThreadPool>>,
    window: bool,
    pub(super) chain: bool,
    local_io: Option<[Buffer; 2]>,
    dense_io: Option<[Buffer; 2]>,
    tiles: HashMap<(usize, bool, usize), Pipeline>,
    fused: Option<(Buffer, Pipeline)>,
    pub(super) poll: bool,
    io: Option<[Buffer; 2]>,
    pipes: HashMap<usize, Pipeline>,
}
impl Text {
    pub(super) fn select(&mut self, mode: &str) -> Result<()> {
        if !matches!(
            mode,
            "ref"
                | "poll"
                | "group"
                | "group-poll"
                | "packed"
                | "fused"
                | "fused-poll"
                | "staged"
                | "staged-gpu"
                | "packed-poll"
                | "staged-wait"
                | "staged-gpu-wait"
                | "overlap"
                | "overlap-gpu"
                | "wide"
                | "wide-gpu"
                | "weighted-gpu"
                | "chain-gpu"
                | "chain-weighted-gpu"
                | "window-gpu"
                | "window-lru-gpu"
                | "window-weighted"
                | "window-decay-gpu"
                | "window-dual-gpu"
                | "window-decay-dual-gpu"
                | "window-checked-gpu"
                | "window-pool-gpu"
                | "window-combo-gpu"
                | "window-fast-gpu"
        ) {
            return Err(format!("unknown --text-mode {mode}").into());
        }
        self.window = mode.starts_with("window-");
        self.decay = mode.starts_with("window-decay-") || mode == "window-fast-gpu";
        self.memo = matches!(
            mode,
            "window-checked-gpu" | "window-combo-gpu" | "window-fast-gpu"
        );
        self.pooled = matches!(
            mode,
            "window-pool-gpu" | "window-combo-gpu" | "window-fast-gpu"
        );
        self.dual = mode.ends_with("-dual-gpu");
        self.chain = mode.starts_with("chain-") || (self.window && mode.ends_with("-gpu"));
        self.weighted = mode.ends_with("weighted-gpu") || (self.window && mode != "window-lru-gpu");
        self.wide = self.chain || self.weighted || mode.starts_with("wide");
        self.overlap = self.wide || mode.starts_with("overlap");
        self.staged = self.overlap || mode.starts_with("staged");
        self.gpu_act = self.chain
            || self.weighted
            || mode.starts_with("fused")
            || mode.starts_with("staged-gpu")
            || matches!(mode, "overlap-gpu" | "wide-gpu");
        self.pack = self.gpu_act || self.staged || mode.starts_with("packed");
        self.group = self.pack || mode.starts_with("group");
        self.poll = mode.ends_with("poll") || (self.staged && !mode.ends_with("wait"));
        Ok(())
    }
    fn token_limit(&self) -> usize {
        if self.window {
            512
        } else {
            MAX_SLOTS / ROUTES
        }
    }
    pub(super) fn destroy(&self, gpu: &Gpu) {
        if let Some((_, pipe)) = &self.fused {
            pipe.destroy(gpu)
        }
        for pipe in self.pipes.values().chain(self.tiles.values()) {
            pipe.destroy(gpu)
        }
    }
}

pub(super) fn submit(
    gpu: &Gpu,
    poll: bool,
    record: impl FnOnce(ash::vk::CommandBuffer),
) -> Result<()> {
    if !poll {
        return Ok(gpu.run_once(record)?);
    }
    let cb = gpu.begin(true)?;
    record(cb);
    let status = gpu.end(cb).and_then(|_| gpu.submit_poll(cb));
    gpu.free(cb);
    Ok(status?)
}

// Scoped worker only. Destinations are disjoint HOST_COHERENT mappings
// in the live Stream arena. The worker joins before the first GPU read.
// No other thread accesses the reserved slots while it is copying.
struct Mapped(*mut u8);
unsafe impl Send for Mapped {}
impl Mapped {
    fn write(self, bytes: &[u8]) {
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.0, bytes.len()) }
    }
}
struct Job {
    start: usize,
    count: usize,
    up: [Buffer; 2],
    down: [Buffer; 2],
}
fn slice(buf: Buffer, job: &Job, width: usize) -> Range {
    Range::part(
        buf,
        (job.start * width * 4) as u64,
        (job.count * width * 4) as u64,
    )
}

impl Stream<'_> {
    pub(super) fn grouped_experts(
        &mut self,
        model: &Checkpoint,
        p: &str,
        groups: &ExpertGroups,
        latent: &[f32],
        slots: &mut [f32],
        mixer: Option<&mut crate::model::nemochonk::engine::Mixer<'_>>,
    ) -> Result<bool> {
        // W1/W2 must remain live until the last dispatch. The number of
        // matrices in this group fits the cache. LRU protects them by
        // recency, weighted replacement explicitly reserves them below.
        if !self.text.group
            || groups.len() * 2 > self.capacity
            || latent.len() > self.text.token_limit() * LATENT
        {
            return Ok(false);
        }
        let n = latent.len() / LATENT;
        let count = n * ROUTES;
        if !std::ptr::eq(model, self.model)
            || n == 0
            || latent.len() != n * LATENT
            || slots.len() != count * LATENT
            || groups.values().map(Vec::len).sum::<usize>() != count
            || groups.values().any(|rows| {
                rows.is_empty()
                    || rows.len() > n
                    || rows.iter().any(|&(t, j, _)| t >= n || j >= ROUTES)
            })
        {
            return Err("invalid grouped expert batch".into());
        }
        let load = Instant::now();
        if self.profile_routes {
            self.profile.routes.push((
                p.to_string(),
                n,
                groups.iter().map(|(id, rows)| (*id, rows.len())).collect(),
            ));
        }
        let mut jobs = Vec::with_capacity(groups.len());
        let mut start = 0;
        let concurrent = self.overlap_enabled() && mixer.is_some();
        // Create the worker before any cache entries are reserved. The
        // in-place scope keeps the Vulkan context on the calling thread.
        let pool = if concurrent && self.text.pooled {
            if self.text.upload_pool.is_none() {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .thread_name(|_| "nano-upload".into())
                    .build()?;
                self.text.upload_pool = Some(std::sync::Arc::new(pool));
            }
            self.text.upload_pool.clone()
        } else {
            None
        };
        let mut copies = Vec::new();
        // Queue only this layer's cache misses. No expert can be evicted
        // during planning or by the dense-only mixer. Even an invalid later
        // tensor must not leave an earlier cache entry uninitialized.
        let matrices = groups
            .iter()
            .map(|(e, rows)| -> Result<_> {
                let name = format!("{p}.experts.{e}");
                Ok((
                    rows.len(),
                    [
                        model.expert(&format!("{name}.w1"), HIDDEN, LATENT)?,
                        model.expert(&format!("{name}.w2"), LATENT, HIDDEN)?,
                    ],
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let weighted = self.text.weighted;
        let token_end = self.text.decay.then(|| {
            let end = self.layer_tokens.entry(p.to_owned()).or_default();
            *end += n as u64;
            *end
        });
        // A hit later in the same layer must not be evicted to make room
        // for an earlier miss. Exclude all requested keys from victim selection.
        if weighted {
            for (_, pair) in &matrices {
                for w in pair {
                    if let Some((rank, _, _)) = self.experts.get(&(w.weights.as_ptr() as usize)) {
                        self.order.remove(rank);
                    }
                }
            }
        }
        let planned = (|| -> Result<()> {
            for &(uses, [up, down]) in &matrices {
                let mut reserve = |w| {
                    let request = weighted.then(|| match token_end {
                        Some(end) => Reservation::Tokens { end, n, uses },
                        None => Reservation::Frequency(uses),
                    });
                    self.resident_with(w, request, |arena, gpu, buffer, data| {
                        if !concurrent {
                            return Ok(arena.upload(gpu, buffer, 0, data)?);
                        }
                        if !buffer.mapped() || buffer.size < data.len() as u64 {
                            return Err("invalid mapped expert".into());
                        }
                        copies.push((Mapped(buffer.ptr), data));
                        Ok(())
                    })
                };
                let (w1, s1) = reserve(up)?;
                let (w2, s2) = reserve(down)?;
                jobs.push(Job {
                    start,
                    count: uses,
                    up: [w1, s1.unwrap()],
                    down: [w2, s2.unwrap()],
                });
                start += uses;
            }
            Ok(())
        })();
        if weighted {
            for (_, pair) in &matrices {
                for w in pair {
                    let key = w.weights.as_ptr() as usize;
                    if let Some((rank, _, _)) = self.experts.get(&key) {
                        self.order.insert(*rank, key);
                    }
                }
            }
            debug_assert_eq!(self.order.len(), self.experts.len());
        }
        self.profile.expert_load_ns += load.elapsed().as_nanos() as u64;
        if !copies.is_empty() {
            // Copies come in pairs (weight, scales). Split only on a matrix
            // boundary so both CPU workers handle similar byte counts.
            let second = if self.text.dual && copies.len() >= 8 {
                copies.split_off(2 * (copies.len() / 4))
            } else {
                Vec::new()
            };
            let (mixed, copy_ns, overlap_ns) = if let Some(pool) = pool {
                debug_assert!(second.is_empty());
                let clock = Instant::now();
                let mut span = None;
                let times = &mut span;
                let (mixed, after) = pool.in_place_scope(|scope| {
                    scope.spawn(move |_| {
                        let start = clock.elapsed();
                        for (dst, src) in copies {
                            dst.write(src);
                        }
                        *times = Some((start, clock.elapsed()));
                    });
                    let mixed = if planned.is_ok() {
                        mixer.unwrap().run(self)
                    } else {
                        Ok(())
                    };
                    (mixed, clock.elapsed())
                });
                let (a, b) = span.expect("scoped upload must finish before Vulkan reads");
                (
                    mixed,
                    (b - a).as_nanos() as u64,
                    b.min(after).saturating_sub(a).as_nanos() as u64,
                )
            } else {
                std::thread::scope(|scope| {
                    let clock = Instant::now();
                    let upload = move |batch: Vec<(Mapped, &[u8])>| {
                        let start = clock.elapsed();
                        for (dst, src) in batch {
                            dst.write(src)
                        }
                        (start, clock.elapsed())
                    };
                    let worker = scope.spawn(move || upload(copies));
                    let other = (!second.is_empty()).then(|| scope.spawn(move || upload(second)));
                    let before = clock.elapsed();
                    let result = if planned.is_ok() {
                        mixer.unwrap().run(self)
                    } else {
                        Ok(())
                    };
                    let after = clock.elapsed();
                    let (mut a, mut b) = worker.join().expect("mapped expert upload failed");
                    if let Some(other) = other {
                        let (c, d) = other.join().expect("second mapped expert upload failed");
                        a = a.min(c);
                        b = b.max(d);
                    }
                    (
                        result,
                        (b - a).as_nanos() as u64,
                        b.min(after).saturating_sub(a.max(before)).as_nanos() as u64,
                    )
                })
            };
            self.profile.expert_load_ns += copy_ns;
            self.profile.overlapped_ns += overlap_ns;
            mixed?;
        }
        planned?;
        // Reserve once for the complete routing window. Slice only the work
        // buffers, never split a single expert across launches. A rank appears
        // at most once per token per expert. The CPU still sums in rank order.
        let routes = groups.values().flatten().copied().collect::<Vec<_>>();
        let mut at = 0;
        while at < jobs.len() {
            let (len, used) = job_prefix(jobs[at..].iter().map(|j| j.count));
            if len == 0 {
                return Err("expert exceeds scratch capacity".into());
            }
            let start = jobs[at].start;
            let block = &mut jobs[at..at + len];
            for job in &mut *block {
                job.start -= start;
            }
            self.run_jobs(block, &routes[start..start + used], latent, slots)?;
            at += len;
        }
        Ok(true)
    }

    fn run_jobs(
        &mut self,
        jobs: &[Job],
        routes: &[(usize, usize, f32)],
        latent: &[f32],
        slots: &mut [f32],
    ) -> Result<()> {
        let gpu = self.gpu;
        let count = routes.len();
        let run = Instant::now();
        if self.text.io.is_none() {
            self.text.io = Some([
                self.arena
                    .alloc(gpu, (MAX_SLOTS * LATENT * 4) as u64, Place::Host)?,
                self.arena
                    .alloc(gpu, (MAX_SLOTS * HIDDEN * 4) as u64, Place::Host)?,
            ]);
        }
        let [z, host] = self.text.io.unwrap();
        if self.text.gpu_act && self.text.fused.is_none() {
            self.text.fused = Some((
                self.arena
                    .alloc(gpu, (MAX_SLOTS * HIDDEN * 4) as u64, Place::DeviceOnly)?,
                Pipeline::new(gpu, &activation(gpu.subgroup))?,
            ));
        }
        let h = if self.text.gpu_act {
            self.text.fused.as_ref().unwrap().0
        } else {
            host
        };
        for (cols, rows) in [(LATENT, HIDDEN), (HIDDEN, LATENT)] {
            if let std::collections::hash_map::Entry::Vacant(slot) = self.text.pipes.entry(cols) {
                slot.insert(Pipeline::new(
                    gpu,
                    &project_nano(cols, rows as u32, gpu.subgroup),
                )?);
            }
        }
        // Both buffers are host coherent. Access only the populated prefix
        // and never retain a live slice across a GPU submission.
        {
            let input =
                unsafe { std::slice::from_raw_parts_mut(z.ptr.cast::<f32>(), count * LATENT) };
            for (dst, &(t, _, _)) in input.chunks_exact_mut(LATENT).zip(routes.iter()) {
                dst.copy_from_slice(&latent[t * LATENT..(t + 1) * LATENT]);
            }
        }
        let up = &self.text.pipes[&LATENT];
        let down = &self.text.pipes[&HIDDEN];
        if self.text.staged && self.text.local_io.is_none() {
            self.text.local_io = Some([
                self.arena
                    .alloc(gpu, (MAX_SLOTS * LATENT * 4) as u64, Place::DeviceOnly)?,
                self.arena
                    .alloc(gpu, (MAX_SLOTS * HIDDEN * 4) as u64, Place::DeviceOnly)?,
            ]);
        }
        let staged = self.text.staged;
        let [z_src, h_src] = if staged {
            self.text.local_io.unwrap()
        } else {
            [z, h]
        };
        let h_src = if self.text.gpu_act { h } else { h_src };
        let upload = |cb, from: Buffer, to: Buffer, width: usize| {
            let region = ash::vk::BufferCopy::default().size((count * width * 4) as u64);
            unsafe { gpu.device.cmd_copy_buffer(cb, from.buf, to.buf, &[region]) };
            gpu.barrier(cb);
        };
        let first = |cb| {
            if staged {
                upload(cb, z, z_src, LATENT)
            }
            for j in jobs {
                let [w, s] = j.up;
                up.dispatch_independent(
                    gpu,
                    cb,
                    &[
                        w.into(),
                        s.into(),
                        slice(z_src, j, LATENT),
                        self.zeros.into(),
                        slice(h, j, HIDDEN),
                    ],
                    HIDDEN as u32 / 4,
                    j.count as u32,
                );
                if !staged {
                    gpu.barrier(cb);
                }
            }
            if staged {
                gpu.barrier(cb);
            }
        };
        let second = |cb| {
            if staged && !self.text.gpu_act {
                upload(cb, h, h_src, HIDDEN)
            }
            for j in jobs {
                let [w, s] = j.down;
                down.dispatch_independent(
                    gpu,
                    cb,
                    &[
                        w.into(),
                        s.into(),
                        slice(h_src, j, HIDDEN),
                        self.zeros.into(),
                        slice(z, j, LATENT),
                    ],
                    LATENT as u32 / 4,
                    j.count as u32,
                );
                if !staged {
                    gpu.barrier(cb);
                }
            }
            gpu.barrier_to_host(cb);
        };
        if self.text.gpu_act {
            let act = &self.text.fused.as_ref().unwrap().1;
            submit(gpu, self.text.poll, |cb| {
                first(cb);
                act.dispatch_grid(gpu, cb, &[h.into()], (HIDDEN / 256) as u32, count as u32);
                second(cb);
            })?;
        } else {
            submit(gpu, self.text.poll, |cb| {
                first(cb);
                gpu.barrier_to_host(cb)
            })?;
            let values =
                unsafe { std::slice::from_raw_parts_mut(h.ptr.cast::<f32>(), count * HIDDEN) };
            if staged && values.len() >= 256 * 1024 {
                let piece = values.len().div_ceil(6);
                std::thread::scope(|scope| {
                    for chunk in values.chunks_mut(piece) {
                        scope.spawn(|| activate(chunk));
                    }
                });
            } else {
                activate(values)
            }
            submit(gpu, self.text.poll, second)?;
        }
        let output = unsafe { std::slice::from_raw_parts(z.ptr.cast::<f32>(), count * LATENT) };
        for (src, &(t, j, w)) in output.chunks_exact(LATENT).zip(routes.iter()) {
            let at = (t * ROUTES + j) * LATENT;
            for (dst, a) in slots[at..at + LATENT].iter_mut().zip(src) {
                *dst = w * a
            }
        }
        self.profile.expert_run_ns += run.elapsed().as_nanos() as u64;
        self.profile.expert_submits += if self.text.gpu_act { 1 } else { 2 };
        if self.text.gpu_act {
            self.profile.dispatches += 1;
            self.stats.dispatches += 1;
        }
        self.profile.dispatches += 2 * jobs.len();
        self.stats.dispatches += 2 * jobs.len();
        self.stats.vectors += 2 * count;
        Ok(())
    }
}

fn job_prefix(counts: impl Iterator<Item = usize>) -> (usize, usize) {
    let (mut length, mut slots) = (0, 0);
    for count in counts {
        if slots + count > MAX_SLOTS {
            break;
        }
        slots += count;
        length += 1;
    }
    (length, slots)
}

fn activation(sg: u32) -> Emitted {
    let mut k = Kernel::new(256, sg);
    let h = k.buffer(0, Elem::F32);
    let i = k.global_id();
    let x = k.ld(h, i);
    let inv = k.f(1. / 16.);
    let x = k.fmul(x, inv);
    let x = k.tanh(x);
    let zero = k.f(0.);
    let x = k.fmax(x, zero);
    let scale = k.f(16.);
    let a = k.fmul(x, scale);
    let y = k.fmul(a, a);
    k.st(h, i, y);
    done("nano_expert_activation", k, 1)
}

impl Stream<'_> {
    pub(super) fn parallel_dense(
        &mut self,
        ms: &[Matrix<'_>],
        x: &[f32],
    ) -> Result<Option<Vec<Vec<f32>>>> {
        if !self.text.pack || ms.is_empty() || !self.mx.is_empty() {
            return Ok(None);
        }
        let cols = ms[0].cols;
        if cols == 0
            || cols > MAX_WIDTH
            || cols % 2 != 0
            || x.is_empty()
            || x.len() % cols != 0
            || ms.iter().any(|m| {
                m.cols != cols
                    || m.scales.is_some()
                    || m.rows == 0
                    || m.rows > MAX_WIDTH
                    || m.rows % 4 != 0
            })
        {
            return Ok(None);
        }
        let n = x.len() / cols;
        if n > TILE {
            if !self.text.wide
                || n > self.text.token_limit()
                || ms.iter().map(|m| m.rows).sum::<usize>() > 24576
            {
                return Ok(None);
            }
            // Keep the larger MoE routing window intact. Dense operations
            // still fit the original 32-row mappings. Projection order
            // within each returned matrix remains token-major.
            let mut rows = ms
                .iter()
                .map(|m| Vec::with_capacity(n * m.rows))
                .collect::<Vec<_>>();
            for chunk in x.chunks(TILE * cols) {
                let parts = self
                    .parallel_dense(ms, chunk)?
                    .ok_or("unsupported dense tile")?;
                for (dst, src) in rows.iter_mut().zip(parts) {
                    dst.extend(src)
                }
            }
            return Ok(Some(rows));
        }
        let tiled = n >= 8;
        let padded = if tiled {
            n.next_multiple_of(vision::TOKENS as usize)
        } else {
            n
        };
        let gpu = self.gpu;
        let alignment = gpu.props.limits.min_storage_buffer_offset_alignment as usize;
        let mut size = 0;
        let mut offsets = Vec::with_capacity(ms.len());
        for m in ms {
            offsets.push(size);
            size += (m.rows * padded * 4).next_multiple_of(alignment);
            if size > 4 << 20 {
                return Ok(None);
            }
        }
        let load = Instant::now();
        let weights = ms
            .iter()
            .map(|&m| self.resident(m).map(|p| p.0))
            .collect::<Result<Vec<_>>>()?;
        self.profile.dense_load_ns += load.elapsed().as_nanos() as u64;
        let run = Instant::now();
        if self.text.dense_io.is_none() {
            self.text.dense_io = Some([
                self.arena
                    .alloc(gpu, (TILE * MAX_WIDTH * 4) as u64, Place::DeviceOnly)?,
                self.arena.alloc(gpu, 4 << 20, Place::Host)?,
            ]);
        }
        let [input, output] = self.text.dense_io.unwrap();
        let share = if self.share_dense && (2..=4).contains(&n) && !tiled {
            n
        } else {
            1
        };
        let key = (cols, tiled, share);
        if let std::collections::hash_map::Entry::Vacant(slot) = self.text.tiles.entry(key) {
            let shader = if share > 1 {
                dense_shared(cols as u32, gpu.subgroup, share)
            } else if tiled {
                vision::tiled(cols as u32, gpu.subgroup)
            } else {
                dense_grid(cols as u32, gpu.subgroup, true)
            };
            slot.insert(Pipeline::new(gpu, &shader)?);
        }
        let pipe = &self.text.tiles[&key];
        // Padded inputs fit the standard TILE x MAX_WIDTH mapping. Each
        // projection has its own aligned, non-overlapping output range.
        unsafe {
            let dst = self.input.ptr.cast::<f32>();
            std::ptr::copy_nonoverlapping(x.as_ptr(), dst, x.len());
            std::ptr::write_bytes(dst.add(x.len()), 0, (padded - n) * cols);
        }
        let local = tiled || self.text.staged;
        let src = if local { input } else { self.input };
        submit(gpu, self.text.poll, |cb| {
            if local {
                let region = ash::vk::BufferCopy::default().size((padded * cols * 4) as u64);
                unsafe {
                    gpu.device
                        .cmd_copy_buffer(cb, self.input.buf, input.buf, &[region])
                };
                gpu.barrier(cb);
            }
            for ((m, &buf), &offset) in ms.iter().zip(&weights).zip(&offsets) {
                let dst = Range::part(output, offset as u64, (m.rows * padded * 4) as u64);
                let dims = if tiled {
                    (m.rows as u32 / vision::ROWS, padded as u32 / vision::TOKENS)
                } else {
                    (m.rows as u32, (n / share) as u32)
                };
                pipe.dispatch_independent(gpu, cb, &[buf.into(), src.into(), dst], dims.0, dims.1);
                if !self.text.staged {
                    gpu.barrier(cb)
                }
            }
            gpu.barrier_to_host(cb);
        })?;
        let result = ms
            .iter()
            .zip(offsets)
            .map(|(m, offset)| {
                unsafe {
                    std::slice::from_raw_parts(output.ptr.add(offset).cast::<f32>(), m.rows * n)
                }
                .to_vec()
            })
            .collect();
        let nanos = run.elapsed().as_nanos() as u64;
        if self.profile_routes {
            let entry = self
                .profile
                .dense_shapes
                .entry(format!(
                    "{}x{:?}",
                    cols,
                    ms.iter().map(|m| m.rows).collect::<Vec<_>>()
                ))
                .or_default();
            entry.0 += 1;
            entry.1 += nanos;
        }
        self.profile.dense_run_ns += nanos;
        self.profile.dense_submits += 1;
        self.profile.dispatches += ms.len();
        self.stats.dispatches += ms.len();
        self.stats.vectors += ms.len() * n;
        Ok(Some(result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn text_modes() {
        let mut t = Text::default();
        for m in ["overlap", "overlap-gpu", "wide", "wide-gpu"] {
            t.select(m).unwrap();
            assert!(t.group && t.pack && t.staged && t.poll && t.overlap);
            assert_eq!(t.gpu_act, m.ends_with("-gpu"));
            assert_eq!(t.wide, m.starts_with("wide"));
        }
        t.select("ref").unwrap();
        assert!(!t.group && !t.pack && !t.staged && !t.poll && !t.overlap && !t.wide && !t.gpu_act);
        assert!(t.select("unknown").is_err());
    }
    #[test]
    fn scratch_boundaries() {
        assert_eq!(job_prefix([512, 512, 1].into_iter()), (2, 1024));
        assert_eq!(job_prefix([510, 511, 4].into_iter()), (2, 1021));
        assert_eq!(job_prefix([1025].into_iter()), (0, 0));
        let mut t = Text::default();
        for m in ["window-gpu", "window-lru-gpu", "window-weighted"] {
            t.select(m).unwrap();
            assert_eq!(t.token_limit(), 512);
            assert!(t.gpu_act && t.wide && t.group);
            assert_eq!(t.weighted, m != "window-lru-gpu");
            assert_eq!(t.chain, m != "window-weighted");
        }
        t.select("wide-gpu").unwrap();
        assert_eq!(t.token_limit(), 102);
        assert!(!t.weighted && !t.chain);
    }
    #[test]
    fn priority_decay() {
        let mut usage = Usage::default();
        assert_eq!(usage.touch(1, 3072, 16), (1 + 7 * 1536, 1));
        assert_eq!(usage.touch(3073, 3072, 1), (3073 + 4 * 1536, 3073));
        assert_eq!(usage.touch(20000, 3072, 1), (20000, 20000));
    }
    #[test]
    fn token_priority() {
        let mut u = TokenUsage::default();
        let (rank, _) = u.touch(192, 192, 16, 1);
        assert_eq!(f64::from_bits(rank), 192.0);
        let (rank, tick) = u.touch(200, 1, 1, 2);
        assert_eq!(tick, 2);
        assert_eq!(u.score, 1.5);
        assert!(f64::from_bits(rank) > 200.);
        assert!(TokenUsage::default().touch(192, 192, 1, 1).0 < rank);
        let mut t = Text::default();
        for mode in [
            "window-decay-gpu",
            "window-dual-gpu",
            "window-decay-dual-gpu",
            "window-gpu",
        ] {
            t.select(mode).unwrap();
            assert!(t.chain && t.weighted && t.gpu_act && t.window && t.overlap);
            assert_eq!(t.decay, mode.contains("decay"));
            assert_eq!(t.dual, mode.contains("dual"));
        }
    }
    #[test]
    fn upload_modes_are_independent() {
        let mut t = Text::default();
        for (m, decay, memo, pool) in [
            ("window-fast-gpu", true, true, true),
            ("window-combo-gpu", false, true, true),
            ("window-pool-gpu", false, false, true),
            ("window-checked-gpu", false, true, false),
            ("window-gpu", false, false, false),
        ] {
            t.select(m).unwrap();
            assert_eq!((t.decay, t.memo, t.pooled), (decay, memo, pool));
            assert!(t.chain && t.weighted && t.gpu_act && !t.dual);
        }
    }
    #[test]
    fn activation_layout() {
        for sg in [32, 64] {
            for n in 2..=4 {
                assert_eq!(dense_shared(4096, sg, n).bindings, 3);
            }
            assert_eq!(activation(sg).bindings, 1)
        }
        assert_eq!((HIDDEN * 4) % 256, 0);
        assert_eq!((LATENT * 4) % 256, 0);
    }
}

impl Stream<'_> {
    // At most 128 padded tokens per dispatch. The input pair fits TILE*MAX_WIDTH
    // and both outputs fit the 4 MiB return mapping. No intermediate
    // activation crosses PCIe.
    pub(super) fn dense_chain(
        &mut self,
        up: Matrix<'_>,
        down: Matrix<'_>,
        x: &[f32],
        extra: Option<(Matrix<'_>, &[f32])>,
    ) -> Result<Option<Vec<f32>>> {
        use crate::model::nemochonk::DIM;
        let width = up.rows;
        let n = x.len() / DIM;
        if !self.chain_enabled()
            || n == 0
            || n > self.text.token_limit()
            || x.len() != n * DIM
            || up.cols != DIM
            || !matches!(width, 4096 | 12288)
            || down.rows != DIM
            || down.cols != width
            || up.scales.is_some()
            || down.scales.is_some()
            || extra.is_some_and(|(m, a)| {
                m.rows != DIM || m.cols != LATENT || m.scales.is_some() || a.len() != n * LATENT
            })
        {
            return Ok(None);
        }
        if n > 128 {
            let mut y = Vec::with_capacity(x.len());
            for (i, chunk) in x.chunks(128 * DIM).enumerate() {
                let side = extra.map(|(w, a)| {
                    let start = i * 128 * LATENT;
                    (w, &a[start..start + chunk.len() / DIM * LATENT])
                });
                y.extend(
                    self.dense_chain(up, down, chunk, side)?
                        .ok_or("invalid FFN slice")?,
                );
            }
            return Ok(Some(y));
        }
        let gpu = self.gpu;
        let tiled = n >= vision::TOKENS as usize;
        let padded = if tiled {
            n.next_multiple_of(vision::TOKENS as usize)
        } else {
            n
        };
        let pitch = padded * DIM;
        let length = pitch + if extra.is_some() { padded * LATENT } else { 0 };
        if length > TILE * MAX_WIDTH
            || 2 * pitch * 4 > 4 << 20
            || width * padded > MAX_SLOTS * HIDDEN
        {
            return Ok(None);
        }
        let load = Instant::now();
        let other = if let Some((w, _)) = extra {
            Some(self.resident(w)?.0)
        } else {
            None
        };
        let w1 = self.resident(up)?.0;
        let w2 = self.resident(down)?.0;
        self.profile.dense_load_ns += load.elapsed().as_nanos() as u64;
        let run = Instant::now();
        if self.text.dense_io.is_none() {
            self.text.dense_io = Some([
                self.arena
                    .alloc(gpu, (TILE * MAX_WIDTH * 4) as u64, Place::DeviceOnly)?,
                self.arena.alloc(gpu, 4 << 20, Place::Host)?,
            ]);
        }
        if self.text.fused.is_none() {
            self.text.fused = Some((
                self.arena
                    .alloc(gpu, (MAX_SLOTS * HIDDEN * 4) as u64, Place::DeviceOnly)?,
                Pipeline::new(gpu, &activation(gpu.subgroup))?,
            ));
        }
        let share = if self.share_dense && (2..=4).contains(&n) && !tiled {
            n
        } else {
            1
        };
        for cols in [DIM, width, LATENT] {
            if let std::collections::hash_map::Entry::Vacant(slot) =
                self.text.tiles.entry((cols, tiled, share))
            {
                let shader = if share > 1 {
                    dense_shared(cols as u32, gpu.subgroup, share)
                } else if tiled {
                    vision::tiled(cols as u32, gpu.subgroup)
                } else {
                    dense_grid(cols as u32, gpu.subgroup, true)
                };
                slot.insert(Pipeline::new(gpu, &shader)?);
            }
        }
        let [input, output] = self.text.dense_io.unwrap();
        let &(h, ref act) = self.text.fused.as_ref().unwrap();
        // Submit only after initializing every padded float. Both branches
        // use the same token count, but have different input dimensions.
        unsafe {
            let dst = self.input.ptr.cast::<f32>();
            std::ptr::copy_nonoverlapping(x.as_ptr(), dst, x.len());
            std::ptr::write_bytes(dst.add(x.len()), 0, pitch - x.len());
            if let Some((_, a)) = extra {
                std::ptr::copy_nonoverlapping(a.as_ptr(), dst.add(pitch), a.len());
                std::ptr::write_bytes(dst.add(pitch + a.len()), 0, padded * LATENT - a.len());
            }
        }
        let bytes = (pitch * 4) as u64;
        submit(gpu, self.text.poll, |cb| {
            let region = ash::vk::BufferCopy::default().size((length * 4) as u64);
            unsafe {
                gpu.device
                    .cmd_copy_buffer(cb, self.input.buf, input.buf, &[region])
            };
            gpu.barrier(cb);
            let dispatch = |cols: usize, rows: usize, w: Buffer, src: Range, dst: Range| {
                let pipe = &self.text.tiles[&(cols, tiled, share)];
                let (gx, gy) = if tiled {
                    (rows as u32 / vision::ROWS, padded as u32 / vision::TOKENS)
                } else {
                    (rows as u32, (n / share) as u32)
                };
                pipe.dispatch_independent(gpu, cb, &[w.into(), src, dst], gx, gy);
            };
            dispatch(DIM, width, w1, Range::part(input, 0, bytes), h.into());
            if let Some(w) = other {
                dispatch(
                    LATENT,
                    DIM,
                    w,
                    Range::part(input, bytes, (padded * LATENT * 4) as u64),
                    Range::part(output, bytes, bytes),
                );
            }
            gpu.barrier(cb);
            act.dispatch_grid(gpu, cb, &[h.into()], (width / 256) as u32, padded as u32);
            dispatch(width, DIM, w2, h.into(), Range::part(output, 0, bytes));
            gpu.barrier_to_host(cb);
        })?;
        let results = unsafe {
            std::slice::from_raw_parts(
                output.ptr.cast::<f32>(),
                if other.is_some() { 2 * pitch } else { pitch },
            )
        };
        let mut y = results[..x.len()].to_vec();
        if other.is_some() {
            for (dst, &v) in y.iter_mut().zip(&results[pitch..]) {
                *dst += v
            }
        }
        let calls = 3 + usize::from(other.is_some());
        self.stats.dispatches += calls;
        self.stats.vectors += n * (calls - 1);
        self.profile.dispatches += calls;
        self.profile.dense_submits += 1;
        self.profile.dense_run_ns += run.elapsed().as_nanos() as u64;
        Ok(Some(y))
    }
}
