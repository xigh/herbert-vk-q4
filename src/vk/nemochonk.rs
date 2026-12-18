//! Correctness path. Binary weights remain packed. One host round trip per
//! projection lets the probe isolate the two FFN branches.
mod resident;
mod text;
pub mod vision;
use super::{
    context::Gpu,
    gpt_oss::project_nano,
    kernels::done,
    memory::{Arena, Place},
    pipeline::{Pipeline, Range},
    types::Emitted,
};
use crate::{
    model::nemochonk::{Backend, Matrix, Result},
    spv::{Elem, Kernel},
};

fn dense(cols: u32, sg: u32) -> Emitted {
    dense_grid(cols, sg, false)
}

// For 2..4 tokens, a subgroup reads each BF16 pair once, retaining one
// accumulator per token. Same FMA and reduction order as dense_grid.
fn dense_shared(cols: u32, sg: u32, n: usize) -> Emitted {
    assert!((2..=4).contains(&n));
    let mut k = Kernel::new(sg, sg);
    let weights = k.buffer(0, Elem::U32);
    let x = k.buffer(1, Elem::F32);
    let y = k.buffer(2, Elem::F32);
    let row = k.group_id(0);
    let rows = k.num_groups(0);
    let lane = k.lane();
    let stride = k.u(cols / 2);
    let start = k.imul(row, stride);
    let step = k.u(sg);
    let zero = k.f(0.);
    let acc = (0..n).map(|_| k.var_f32(zero)).collect::<Vec<_>>();
    k.for_(lane, stride, step, |k, j| {
        let offset = k.iadd(start, j);
        let pair = k.ld(weights, offset);
        let shift = k.u(16);
        let lo = k.shl(pair, shift);
        let mask = k.u(0xffff0000);
        let hi = k.and(pair, mask);
        let lo = k.bits_to_f(lo);
        let hi = k.bits_to_f(hi);
        let a = k.iadd(j, j);
        for (t, &sum) in acc.iter().enumerate() {
            let base = k.u(t as u32 * cols);
            let offset = k.iadd(base, a);
            let one = k.u(1);
            let b = k.iadd(offset, one);
            let xa = k.ld(x, offset);
            let xb = k.ld(x, b);
            let old = k.get(sum);
            let v = k.fma(lo, xa, old);
            let v = k.fma(hi, xb, v);
            k.set(sum, v);
        }
    });
    let zero = k.u(0);
    let first = k.ieq(lane, zero);
    for (t, &sum) in acc.iter().enumerate() {
        let part = k.get(sum);
        let total = k.sg_fadd(part);
        let token = k.u(t as u32);
        let base = k.imul(token, rows);
        let dst = k.iadd(base, row);
        k.if_(first, |k| k.st(y, dst, total));
    }
    done(format!("nano_share_{cols}_{n}"), k, 3)
}
fn dense_grid(cols: u32, sg: u32, batch: bool) -> Emitted {
    let mut k = Kernel::new(sg, sg);
    let weights = k.buffer(0, Elem::U32);
    let x = k.buffer(1, Elem::F32);
    let y = k.buffer(2, Elem::F32);
    let row = if batch { k.group_id(0) } else { k.flat_group() };
    let vector = k.group_id(1);
    let width = k.u(cols);
    let base = k.imul(vector, width);
    let lane = k.lane();
    let stride = k.u(cols / 2);
    let start = k.imul(row, stride);
    let step = k.u(sg);
    let zero = k.f(0.);
    let acc = k.var_f32(zero);
    k.for_(lane, stride, step, |k, j| {
        let offset = k.iadd(start, j);
        let pair = k.ld(weights, offset);
        let shift = k.u(16);
        let lo = k.shl(pair, shift);
        let mask = k.u(0xffff0000);
        let hi = k.and(pair, mask);
        let lo = k.bits_to_f(lo);
        let hi = k.bits_to_f(hi);
        let a = k.iadd(j, j);
        let a = if batch { k.iadd(base, a) } else { a };
        let one = k.u(1);
        let b = k.iadd(a, one);
        let xa = k.ld(x, a);
        let xb = k.ld(x, b);
        let old = k.get(acc);
        let sum = k.fma(lo, xa, old);
        let sum = k.fma(hi, xb, sum);
        k.set(acc, sum);
    });
    let partial = k.get(acc);
    let total = k.sg_fadd(partial);
    let zero = k.u(0);
    let first = k.ieq(lane, zero);
    let dst = if batch { k.flat_group() } else { row };
    k.if_(first, |k| k.st(y, dst, total));
    done(format!("nano_bf16_{cols}"), k, 3)
}

pub struct Vulkan<'a> {
    gpu: &'a Gpu,
}

impl<'a> Vulkan<'a> {
    pub fn new(gpu: &'a Gpu) -> Self {
        Self { gpu }
    }
}

impl Backend for Vulkan<'_> {
    fn project(&mut self, w: Matrix<'_>, x: &[f32]) -> Result<Vec<f32>> {
        let gpu = self.gpu;
        if x.len() != w.cols || w.scales.is_some_and(|s| s.contains(&255)) {
            return Err("invalid Nano projection input or scale".into());
        }
        let mut arena = Arena::new(gpu)?;
        let result = (|| -> Result<Vec<f32>> {
            let bytes: Vec<_> = x.iter().flat_map(|f| f.to_le_bytes()).collect();
            let input = arena.alloc_with(gpu, &bytes, Place::Device)?;
            let output = arena.alloc(gpu, (4 * w.rows) as u64, Place::Device)?;
            let weights = arena.alloc_with(gpu, w.weights, Place::Device)?;
            let rows = w.rows as u32;
            let (shader, buffers, groups) = if let Some(scales) = w.scales {
                let s = arena.alloc_with(gpu, scales, Place::Device)?;
                let bias = arena.alloc_with(gpu, &vec![0; 4 * w.rows], Place::Device)?;
                (
                    project_nano(w.cols, rows, gpu.subgroup),
                    vec![weights, s, input, bias, output],
                    rows / 4,
                )
            } else {
                (
                    dense(w.cols as u32, gpu.subgroup),
                    vec![weights, input, output],
                    rows,
                )
            };
            let ranges = buffers.into_iter().map(Range::whole).collect::<Vec<_>>();
            let pipe = Pipeline::new(gpu, &shader)?;
            let run = gpu.run_once(|cb| pipe.dispatch(gpu, cb, &ranges, groups));
            pipe.destroy(gpu);
            run?;
            let data = arena.download(gpu, output, 0, w.rows * 4)?;
            Ok(data
                .chunks_exact(4)
                .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
                .collect())
        })();
        arena.destroy(gpu);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projections_emit() {
        for sg in [32, 64] {
            for n in [768, 3072, 4096, 12288] {
                assert_eq!(dense(n, sg).bindings, 3)
            }
            for (n, m) in [(768, 4096), (4096, 768)] {
                assert_eq!(project_nano(n, m, sg).bindings, 5)
            }
        }
    }
}

use super::memory::Buffer;
use crate::model::nemochonk::Checkpoint;
use std::collections::{BTreeMap, HashMap};

const TILE: usize = 32;
const MAX_WIDTH: usize = 16384;
const CODES: usize = 4096 * 768 / 2;

use std::time::Instant;

#[derive(Default, Debug, serde::Serialize)]
pub struct Profile {
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub routes: Vec<(String, usize, Vec<(usize, usize)>)>,
    pub dense_shapes: BTreeMap<String, (usize, u64)>,
    pub dense_load_ns: u64,
    pub expert_load_ns: u64,
    pub scale_checks: usize,
    pub scale_reuses: usize,
    pub overlapped_ns: u64,
    pub early_ns: u64,
    pub dense_run_ns: u64,
    pub expert_run_ns: u64,
    pub dense_submits: usize,
    pub expert_submits: usize,
    pub expert_upload: usize,
    pub hits: usize,
    pub misses: usize,
    pub gdp_ns: u64,
    pub attention_ns: u64,
    pub moe_ns: u64,
    pub ffn_ns: u64,
    pub dispatches: usize,
}

#[derive(Default, Debug)]
pub struct Stats {
    pub dense_bytes: usize,
    pub expert_bytes: usize,
    pub hits: usize,
    pub misses: usize,
    pub dispatches: usize,
    pub vectors: usize,
}

// Secondary key makes ties deterministic. LRU uses (tick,tick). The
// frequency variant ages counts after every cache capacity of accesses.
type Priority = (u64, u64);

#[derive(Clone, Copy)]
enum Reservation {
    Frequency(usize),
    Tokens { end: u64, n: usize, uses: usize },
}

// Each MoE layer sees the same sequence length, but widely different
// numbers of distinct experts. Use token time, not the order of the uploads.
#[derive(Default)]
struct TokenUsage {
    score: f64,
    last: u64,
}
impl TokenUsage {
    fn touch(&mut self, end: u64, n: usize, uses: usize, tick: u64) -> Priority {
        const HALF: f64 = 8.0;
        const MASS: f64 = 12.0;
        let weight = uses as f64 * (MASS / n as f64).min(1.0);
        self.score = weight + self.score * (-((end - self.last) as f64) / HALF).exp2();
        self.last = end;
        // log2 of the exponentially weighted sum plus a common offset.
        // This order stays valid between touches, so no heap-wide decay.
        let rank = end as f64 + HALF * self.score.log2();
        debug_assert!(rank.is_finite() && rank > 0.0);
        (rank.to_bits(), tick)
    }
}
#[derive(Default)]
struct Usage {
    count: u64,
    last: u64,
}
impl Usage {
    fn touch(&mut self, now: u64, cap: u64, uses: usize) -> Priority {
        let decay = ((now - self.last) / cap).min(4);
        self.count = ((self.count >> decay) + uses as u64).min(8);
        self.last = now;
        (now + (self.count - 1) * (cap / 2), now)
    }
}

/// Dense matrices stay resident. The bounded MXFP4 cache is keyed by
/// the mapped address. Holding the model for this lifetime prevents address reuse.
pub struct Stream<'a> {
    gpu: &'a Gpu,
    model: &'a Checkpoint,
    arena: Arena,
    input: Buffer,
    output: Buffer,
    zeros: Buffer,
    vision_io: Option<[Buffer; 3]>,
    dense: HashMap<usize, Buffer>,
    experts: HashMap<usize, (Priority, Buffer, Buffer)>,
    usage: HashMap<usize, Usage>,
    token_usage: HashMap<usize, TokenUsage>,
    layer_tokens: HashMap<String, u64>,
    checked_scales: std::collections::HashSet<usize>,
    order: BTreeMap<Priority, usize>,
    capacity: usize,
    mx: HashMap<usize, &'a [u8]>,
    pipelines: HashMap<(usize, bool), Pipeline>,
    tick: u64,
    pub stats: Stats,
    pub profile: Profile,
    pub profile_routes: bool,
    pub share_dense: bool,
    text: text::Text,
}
impl<'a> Stream<'a> {
    pub fn new(gpu: &'a Gpu, model: &'a Checkpoint, slots: usize) -> Result<Self> {
        if slots == 0 {
            return Err("expert cache requires at least one slot".into());
        }
        let mut arena = Arena::new(gpu)?;
        let size = (TILE * MAX_WIDTH * 4) as u64;
        let buffers = (|| -> Result<_> {
            Ok((
                arena.alloc(gpu, size, Place::Host)?,
                arena.alloc(gpu, size, Place::Host)?,
                arena.alloc_with(gpu, &vec![0; 4096 * 4], Place::Device)?,
            ))
        })();
        let (input, output, zeros) = match buffers {
            Ok(b) => b,
            Err(e) => {
                arena.destroy(gpu);
                return Err(e);
            }
        };
        Ok(Self {
            gpu,
            model,
            arena,
            input,
            output,
            zeros,
            vision_io: None,
            dense: HashMap::new(),
            experts: HashMap::new(),
            usage: HashMap::new(),
            token_usage: HashMap::new(),
            layer_tokens: HashMap::new(),
            checked_scales: Default::default(),
            order: BTreeMap::new(),
            capacity: slots,
            mx: HashMap::new(),
            pipelines: HashMap::new(),
            tick: 0,
            stats: Stats::default(),
            profile: Profile::default(),
            profile_routes: false,
            share_dense: false,
            text: text::Text::default(),
        })
    }

    pub fn take_profile(&mut self) -> Profile {
        std::mem::take(&mut self.profile)
    }
    pub fn set_text_mode(&mut self, mode: &str) -> Result<()> {
        let was_weighted = self.text.weighted;
        let was_decay = self.text.decay;
        self.text.select(mode)?;
        if was_decay != self.text.decay {
            self.layer_tokens.clear();
            self.token_usage.clear();
        }
        // A Stream can serve multiple sessions. LRU must start from actual
        // access timestamps if an earlier session used frequency bonuses.
        if (was_weighted && !self.text.weighted) || was_decay != self.text.decay {
            self.order.clear();
            for (&key, (rank, _, _)) in &mut self.experts {
                *rank = (rank.1, rank.1);
                self.order.insert(*rank, key);
            }
        }
        Ok(())
    }
    pub fn with_mxfp8(mut self) -> Result<Self> {
        if !self.dense.is_empty() {
            return Err("select MXFP8 before first projection".into());
        }
        self.mx = self.model.mx_scales()?;
        Ok(self)
    }

    fn resident(&mut self, w: Matrix<'_>) -> Result<(Buffer, Option<Buffer>)> {
        self.resident_with(w, None, |arena, gpu, dst, data| {
            Ok(arena.upload(gpu, dst, 0, data)?)
        })
    }
    fn resident_with<'m>(
        &mut self,
        w: Matrix<'m>,
        reserved: Option<Reservation>,
        mut upload: impl FnMut(&mut Arena, &Gpu, Buffer, &'m [u8]) -> Result<()>,
    ) -> Result<(Buffer, Option<Buffer>)> {
        if !self.model.owns(w.weights) {
            return Err("matrix from another checkpoint".into());
        }
        let key = w.weights.as_ptr() as usize;
        let Some(s) = w.scales else {
            if let Some(&b) = self.dense.get(&key) {
                return Ok((b, None));
            }
            let packed;
            let bytes = if let Some(scales) = self.mx.get(&key) {
                packed = crate::model::nemochonk::fp8::quantize_weights(w.weights, scales)?;
                &packed[..]
            } else {
                w.weights
            };
            let b = self.arena.alloc_with(self.gpu, bytes, Place::Device)?;
            self.dense.insert(key, b);
            self.stats.dense_bytes += w.weights.len();
            return Ok((b, None));
        };
        self.tick += 1;
        let rank = match reserved {
            Some(Reservation::Frequency(uses)) => {
                self.usage
                    .entry(key)
                    .or_default()
                    .touch(self.tick, self.capacity as u64, uses)
            }
            Some(Reservation::Tokens { end, n, uses }) => self
                .token_usage
                .entry(key)
                .or_default()
                .touch(end, n, uses, self.tick),
            None => (self.tick, self.tick),
        };
        if let Some((old, b, e)) = self.experts.get_mut(&key) {
            self.order.remove(old);
            *old = rank;
            if reserved.is_none() {
                self.order.insert(rank, key);
            }
            self.stats.hits += 1;
            self.profile.hits += 1;
            return Ok((*b, Some(*e)));
        }
        if w.weights.len() != CODES || s.len() != CODES / 16 {
            return Err("invalid MXFP4 expert".into());
        }
        // Check a scale tensor once only when its immutable mapping outlives
        // this stream. Invalid tensors never enter the validated set.
        let remember = self.text.memo && self.model.owns(s);
        let scale_key = s.as_ptr() as usize;
        if remember && self.checked_scales.contains(&scale_key) {
            self.profile.scale_reuses += 1;
        } else {
            self.profile.scale_checks += 1;
            if s.contains(&255) {
                return Err("invalid MXFP4 expert".into());
            }
            if remember {
                self.checked_scales.insert(scale_key);
            }
        }
        let (b, e) = if self.experts.len() < self.capacity {
            (
                self.arena.alloc(self.gpu, CODES as u64, Place::Device)?,
                self.arena
                    .alloc(self.gpu, (CODES / 16) as u64, Place::Device)?,
            )
        } else {
            let (_, victim) = self
                .order
                .pop_first()
                .ok_or("no unreserved expert buffer")?;
            let (_, b, e) = self.experts.remove(&victim).unwrap();
            (b, e)
        };
        // The previous dispatch completed before its buffers can be reused.
        upload(&mut self.arena, self.gpu, b, w.weights)?;
        upload(&mut self.arena, self.gpu, e, s)?;
        self.stats.misses += 1;
        self.profile.misses += 1;
        self.profile.expert_upload += w.weights.len() + s.len();
        self.stats.expert_bytes += w.weights.len() + s.len();
        self.experts.insert(key, (rank, b, e));
        if reserved.is_none() {
            self.order.insert(rank, key);
        }
        Ok((b, Some(e)))
    }
}
impl Drop for Stream<'_> {
    fn drop(&mut self) {
        for pipe in self.pipelines.values() {
            pipe.destroy(self.gpu)
        }
        self.text.destroy(self.gpu);
        self.arena.destroy(self.gpu);
    }
}
impl Backend for Stream<'_> {
    fn chain_enabled(&self) -> bool {
        self.text.chain && self.mx.is_empty()
    }
    fn chain(
        &mut self,
        up: Matrix<'_>,
        down: Matrix<'_>,
        x: &[f32],
        extra: Option<(Matrix<'_>, &[f32])>,
    ) -> Result<Option<Vec<f32>>> {
        self.dense_chain(up, down, x, extra)
    }
    fn parallel_enabled(&self) -> bool {
        self.text.pack
    }
    fn parallel(&mut self, ms: &[Matrix<'_>], x: &[f32]) -> Result<Option<Vec<Vec<f32>>>> {
        self.parallel_dense(ms, x)
    }
    fn overlap_enabled(&self) -> bool {
        self.text.overlap && self.arena.device_mapped()
    }
    fn expert_slots(
        &mut self,
        model: &Checkpoint,
        p: &str,
        groups: &crate::model::nemochonk::ExpertGroups,
        latent: &[f32],
        slots: &mut [f32],
        mixer: Option<&mut crate::model::nemochonk::engine::Mixer<'_>>,
    ) -> Result<bool> {
        self.grouped_experts(model, p, groups, latent, slots, mixer)
    }
    fn record_stage(&mut self, stage: &str, ns: u64) {
        match stage {
            "gdp" => self.profile.gdp_ns += ns,
            "attention" => self.profile.attention_ns += ns,
            "moe" => self.profile.moe_ns += ns,
            "early" => self.profile.early_ns += ns,
            "ffn" => self.profile.ffn_ns += ns,
            _ => {}
        }
    }
    fn project(&mut self, w: Matrix<'_>, x: &[f32]) -> Result<Vec<f32>> {
        if x.len() != w.cols {
            return Err("invalid vector".into());
        }
        self.batch(w, x)
    }
    fn batch(&mut self, w: Matrix<'_>, x: &[f32]) -> Result<Vec<f32>> {
        if w.cols > MAX_WIDTH
            || w.rows > MAX_WIDTH
            || w.cols % 2 != 0
            || x.is_empty()
            || x.len() % w.cols != 0
        {
            return Err("invalid Nano matrix batch".into());
        }
        if self.text.pack && w.scales.is_none() && (self.text.staged || x.len() >= 8 * w.cols) {
            if let Some(mut out) = self.parallel_dense(&[w], x)? {
                return Ok(out.remove(0));
            }
        }
        let load = Instant::now();
        let (weights, scales) = self.resident(w)?;
        let ns = load.elapsed().as_nanos() as u64;
        if scales.is_some() {
            self.profile.expert_load_ns += ns
        } else {
            self.profile.dense_load_ns += ns
        }
        let start = Instant::now();
        let quantized;
        let x = if self.mx.contains_key(&(w.weights.as_ptr() as usize)) {
            quantized = crate::model::nemochonk::fp8::quantize_activations(x);
            &quantized[..]
        } else {
            x
        };
        let gpu = self.gpu;
        let key = (w.cols, scales.is_some());
        if let std::collections::hash_map::Entry::Vacant(slot) = self.pipelines.entry(key) {
            let mut shader = if scales.is_some() {
                project_nano(w.cols, w.rows as u32, gpu.subgroup)
            } else {
                dense_grid(w.cols as u32, gpu.subgroup, true)
            };
            shader.name = format!("nano_stream_{}_{}", w.cols, scales.is_some());
            slot.insert(Pipeline::new(gpu, &shader)?);
        }
        let pipe = &self.pipelines[&key];
        let buffers = if let Some(s) = scales {
            vec![weights, s, self.input, self.zeros, self.output]
        } else {
            vec![weights, self.input, self.output]
        };
        let ranges = buffers.into_iter().map(Range::whole).collect::<Vec<_>>();
        let mut y = vec![0f32; x.len() / w.cols * w.rows];
        for (src, dst) in x.chunks(TILE * w.cols).zip(y.chunks_mut(TILE * w.rows)) {
            let n = (src.len() / w.cols) as u32;
            // Host-coherent mappings. Each copy is bounded by TILE * MAX_WIDTH.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), self.input.ptr.cast::<f32>(), src.len())
            }
            text::submit(gpu, self.text.poll, |cb| {
                let gx = if scales.is_some() { w.rows / 4 } else { w.rows };
                pipe.dispatch_grid(gpu, cb, &ranges, gx as u32, n);
                gpu.barrier_to_host(cb);
            })?;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.output.ptr.cast::<f32>(),
                    dst.as_mut_ptr(),
                    dst.len(),
                )
            }
            self.stats.dispatches += 1;
            self.profile.dispatches += 1;
            if scales.is_some() {
                self.profile.expert_submits += 1
            } else {
                self.profile.dense_submits += 1
            }
            self.stats.vectors += n as usize;
        }
        let ns = start.elapsed().as_nanos() as u64;
        if scales.is_some() {
            self.profile.expert_run_ns += ns
        } else {
            self.profile.dense_run_ns += ns
        }
        Ok(y)
    }
}
