//! Native Muse Glimmer Vulkan engine. The vision tower is released before
//! the decoder is loaded, so both can use the same GPU memory on a 64 GiB APU.
use super::{
    context::Gpu,
    memory::{Arena, Buffer, Place},
    pipeline::{Pipeline, Range},
    types::Emitted,
};
use crate::{
    core::error::{HerbertError, Result},
    model::muse::*,
};
use ash::vk;
use std::{
    collections::HashMap,
    io::Write,
    process::{Command, Stdio},
};

mod body;
mod boost;
#[cfg(test)]
mod catalogue;
#[cfg(test)]
mod ceiling;
#[cfg(test)]
mod down_probe;
#[cfg(test)]
mod edges;
mod extra;
mod finish;
mod flow;
mod hybrid;
mod issue;
#[cfg(test)]
mod latency;
mod lds;
mod panel;
#[cfg(test)]
mod persistent;
#[cfg(test)]
mod phase;
mod prefill;
#[cfg(test)]
mod registers;
#[cfg(test)]
mod sequence;
mod side;
#[cfg(test)]
mod staged;
#[cfg(test)]
mod structure;
mod text;
mod tiles;
mod timing;
mod tune;
mod vision;
#[cfg(test)]
mod wave;
mod weights;
pub use text::Decoder;
pub use vision::{encode, Frame};
use weights::Storage;

fn bytes(v: &[f32]) -> &[u8] {
    // f32 is plain data with no padding. The supported Vulkan hosts are LE.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}
fn floats(v: Vec<u8>) -> Vec<f32> {
    v.chunks_exact(4)
        .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
        .collect()
}
fn bf16(p: &[u8]) -> f32 {
    f32::from_bits((u16::from_le_bytes([p[0], p[1]]) as u32) << 16)
}

struct Device<'g> {
    gpu: &'g Gpu,
    arena: Arena,
    kernels: HashMap<&'static str, Pipeline>,
    device_limit: u64,
    tile: Option<prefill::Tile>,
    flow: flow::Flow,
    packed_x: Option<Buffer>,
    residual: Option<Buffer>,
    blocked: bool,
    joint: bool,
    parallel_load: bool,
    kv_f32: bool,
    storage: Storage,
    loaded_words: usize,
}

impl Drop for Device<'_> {
    fn drop(&mut self) {
        for p in self.kernels.values() {
            p.destroy(self.gpu);
        }
        self.arena.destroy(self.gpu);
    }
}

impl<'g> Device<'g> {
    #[cfg(test)]
    fn new(gpu: &'g Gpu, vision: bool) -> Result<Self> {
        Self::with_format(gpu, vision, false)
    }

    #[cfg(test)]
    fn with_format(gpu: &'g Gpu, vision: bool, kv_f32: bool) -> Result<Self> {
        Self::with_storage(gpu, vision, kv_f32, Storage::Bf16)
    }

    fn with_storage(gpu: &'g Gpu, vision: bool, kv_f32: bool, storage: Storage) -> Result<Self> {
        let local = gpu.mem_props.memory_heaps[..gpu.mem_props.memory_heap_count as usize]
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .max()
            .unwrap_or(0);
        let mut d = Self {
            gpu,
            arena: Arena::new(gpu)?,
            kernels: HashMap::new(),
            device_limit: local / 100 * 90,
            tile: None,
            flow: flow::Flow::default(),
            packed_x: None,
            residual: None,
            blocked: false,
            joint: false,
            parallel_load: false,
            kv_f32,
            storage,
            loaded_words: 0,
        };
        let variant: &[&str] = if vision {
            &["VISION"][..]
        } else if kv_f32 {
            &["KV_F32"]
        } else {
            &[]
        };
        d.compile("norm", include_str!("norm.comp"), 4, &[])?;
        d.compile("element", include_str!("element.comp"), 2, &[])?;
        d.compile("heads", include_str!("heads.comp"), 5, variant)?;
        d.compile("attention", include_str!("attention.comp"), 5, variant)?;
        let linear = include_str!("linear.comp");
        d.compile("mm", linear, 4, &[])?;
        d.compile("mv", linear, 4, &["MV"])?;
        if !vision {
            d.compile("mm4", linear, 4, &["Q4"])?;
            d.compile("mv4", linear, 4, &["MV", "Q4"])?;
        }
        Ok(d)
    }
    fn compile(
        &mut self,
        name: &'static str,
        source: &str,
        bindings: u32,
        defines: &[&str],
    ) -> Result<()> {
        // Multiple prefill variants on the same device share auxiliary kernels.
        if self.kernels.contains_key(name) {
            return Ok(());
        }
        let half = self.storage != Storage::Bf16;
        let backend = backend()?;
        let words = if backend == "glsl" {
            self.reference_module(name, source, defines)?
        } else {
            crate::spv::muse::emit(name, bindings, defines, half, backend).ok_or_else(|| {
                HerbertError::Backend(format!(
                    "missing Herbert Muse module {name}/{bindings} {defines:?}, half={half}"
                ))
            })?
        };
        #[cfg(test)]
        catalogue::record(name, bindings, defines, half, &words)?;
        #[cfg(test)]
        let words = if let Some(mode) = defines.iter().find(|v| v.starts_with("ISSUE_")) {
            phase::group(&words, mode)?
        } else {
            words
        };
        let e = Emitted {
            texel: 0,
            name: format!("muse-{name}"),
            words,
            bindings,
            subgroup: 32,
        };
        let range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(20);
        self.kernels
            .insert(name, Pipeline::with_push_constants(self.gpu, &e, &[range])?);
        Ok(())
    }

    // Dynamic legacy shaders can be expensive to construct. Native
    // presets need only the name, descriptor count and specialization.
    fn generated(
        &mut self,
        name: &'static str,
        bindings: u32,
        defines: &[&str],
        source: impl FnOnce() -> String,
    ) -> Result<()> {
        if self.kernels.contains_key(name) {
            return Ok(());
        }
        if backend()? == "glsl" {
            self.compile(name, &source(), bindings, defines)
        } else {
            self.compile(name, "", bindings, defines)
        }
    }

    fn reference_module(&self, name: &str, source: &str, defines: &[&str]) -> Result<Vec<u32>> {
        let mut cmd = Command::new("glslc");
        cmd.args([
            "--target-env=vulkan1.2",
            "-fshader-stage=compute",
            "-O",
            "-o",
            "-",
            "-",
        ]);
        for key in defines {
            cmd.arg(format!("-D{key}"));
        }
        if self.storage != Storage::Bf16 {
            cmd.arg("-DHALF_W");
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| HerbertError::Backend(format!("glslc: {e}")))?;
        child.stdin.take().unwrap().write_all(source.as_bytes())?;
        let out = child.wait_with_output()?;
        if !out.status.success() {
            return Err(HerbertError::Backend(format!(
                "glslc {name}: {}",
                String::from_utf8_lossy(&out.stderr)
            )));
        }
        Ok(ash::util::read_spv(&mut std::io::Cursor::new(out.stdout))?)
    }
    fn scratch(&mut self, rows: u32, width: u32) -> Result<Buffer> {
        self.arena.alloc(
            self.gpu,
            u64::from(rows) * u64::from(width) * 4,
            Place::Device,
        )
    }
    fn upload(&mut self, data: &[u8]) -> Result<Buffer> {
        if data.len() > self.gpu.props.limits.max_storage_buffer_range as usize {
            return Err(HerbertError::Backend(
                "weight exceeds maxStorageBufferRange".into(),
            ));
        }
        let gpu = self.gpu;
        if self.arena.device_bytes + data.len() as u64 > self.device_limit {
            if let Some((ty, _)) = self
                .arena
                .host_types(gpu)
                .into_iter()
                .max_by_key(|(_, cached)| *cached)
            {
                let b = self
                    .arena
                    .alloc_typed(gpu, data.len() as u64, ty, Place::Host)?;
                self.arena.upload(gpu, b, 0, data)?;
                return Ok(b);
            }
        }
        self.arena.alloc_with(gpu, data, Place::Device)
    }
    fn weight(&mut self, cp: &Checkpoint, name: &str) -> Result<Buffer> {
        let data = self.load_words(cp.tensor(name).0)?;
        self.upload(&data)
    }
    fn linear(
        &mut self,
        cp: &Checkpoint,
        name: &str,
        n: u32,
        k: u32,
        bias: bool,
    ) -> Result<Linear> {
        let (data, q4) = cp.tensor(&format!("{name}.weight"));
        if q4 && self.kernels.contains_key("h4m4096") {
            if bias || n % 128 != 0 || k % 256 != 0 || self.blocked {
                return Err(HerbertError::Config("unsupported affine projection".into()));
            }
            return Ok(Linear {
                w: self.upload(data)?.into(),
                b: None,
                n,
                k,
                q4,
            });
        }
        let prepared = self.load_words(data)?;
        let data = prepared.as_ref();
        let w = if self.blocked {
            if q4 || n % 128 != 0 || k % 64 != 0 || bias {
                return Err(HerbertError::Config(
                    "unsupported blocked Muse projection".into(),
                ));
            }
            if self.parallel_load {
                self.upload(&prefill::parallel_blocks(data, k as usize, n as usize))?
            } else {
                self.upload(&prefill::reorder(data, k as usize, n as usize, 128, 64))?
            }
        } else {
            self.upload(data)?
        };
        let b = if bias {
            Some(self.weight(cp, &format!("{name}.bias"))?)
        } else {
            None
        };
        Ok(Linear {
            w: w.into(),
            b,
            n,
            k,
            q4,
        })
    }
    fn run(
        &self,
        cb: vk::CommandBuffer,
        name: &str,
        args: &[Range],
        grid: (u32, u32),
        params: &[u32],
    ) {
        self.run_independent(cb, name, args, grid, params);
        self.gpu.barrier(cb);
    }
    // Independent dispatches may share read-only inputs. Callers must
    // issue a compute barrier before reading or reusing any output.
    fn run_independent(
        &self,
        cb: vk::CommandBuffer,
        name: &str,
        args: &[Range],
        grid: (u32, u32),
        params: &[u32],
    ) {
        let p = &self.kernels[name];
        let mut data = [0u8; 20];
        for (dst, value) in data.chunks_exact_mut(4).zip(params) {
            dst.copy_from_slice(&value.to_le_bytes());
        }
        unsafe {
            self.gpu.device.cmd_push_constants(
                cb,
                p.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &data,
            );
        }
        p.dispatch_independent(self.gpu, cb, args, grid.0, grid.1);
    }
    fn norm(
        &self,
        cb: vk::CommandBuffer,
        rows: u32,
        width: u32,
        mode: u32,
        x: Buffer,
        w: Buffer,
        b: Buffer,
        y: Buffer,
    ) {
        self.run(
            cb,
            "norm",
            &[x.into(), w.into(), b.into(), y.into()],
            (rows, 1),
            &[width, mode],
        )
    }
    fn element(
        &self,
        cb: vk::CommandBuffer,
        rows: u32,
        width: u32,
        op: u32,
        x: Buffer,
        z: Buffer,
        grid_width: u32,
    ) {
        self.run(
            cb,
            "element",
            &[x.into(), z.into()],
            (width.div_ceil(256), rows),
            &[grid_width, op, width],
        )
    }
    // Bound the number of Q/K pairs per submission on long prompts and large images.
    fn attention(
        &self,
        cb: &mut vk::CommandBuffer,
        buffers: &[Range],
        heads: u32,
        rows: u32,
        params: [u32; 4],
    ) -> Result<()> {
        self.attention_kernel("attention", cb, buffers, heads, rows, params)
    }

    fn attention_kernel(
        &self,
        kernel: &str,
        cb: &mut vk::CommandBuffer,
        buffers: &[Range],
        heads: u32,
        rows: u32,
        params: [u32; 4],
    ) -> Result<()> {
        let [pos, cap, window, width] = params;
        let keys = match (width != 0, window != 0) {
            (true, true) => cap.min(1024),
            (true, false) => cap,
            (false, true) => (pos + rows).min(2048),
            (false, false) => pos + rows,
        };
        let step = (1_048_576 / keys).max(1);
        for first in (0..rows).step_by(step as usize) {
            if first != 0 {
                self.finish(*cb)?;
                *cb = self.gpu.begin(true)?;
            }
            self.run(
                *cb,
                kernel,
                buffers,
                (heads, step.min(rows - first)),
                &[pos, cap, window, width, first],
            );
        }
        Ok(())
    }

    fn finish(&self, cb: vk::CommandBuffer) -> Result<()> {
        self.gpu.end(cb)?;
        self.gpu.submit_wait(cb)?;
        self.gpu.free(cb);
        Ok(())
    }
}

fn backend() -> Result<&'static str> {
    #[cfg(test)]
    if let Some(selected) = catalogue::SELECT.get() {
        return Ok(selected);
    }
    match std::env::var("MUSE_BACKEND").as_deref() {
        Ok("glsl") => Ok("glsl"),
        Ok("herbert") => Ok("herbert"),
        Ok("manual") => Ok("manual"),
        Ok("schedule") => Ok("schedule"),
        // Historical test-only shaders include arbitrary sweeps built in GLSL.
        Err(std::env::VarError::NotPresent) => Ok(if cfg!(test) { "glsl" } else { "herbert" }),
        _ => Err(HerbertError::Config(
            "MUSE_BACKEND must be herbert, manual, schedule or glsl".into(),
        )),
    }
}

struct Linear {
    w: Range,
    b: Option<Buffer>,
    n: u32,
    k: u32,
    q4: bool,
}
impl Linear {
    fn apply(
        &self,
        d: &Device,
        cb: vk::CommandBuffer,
        m: u32,
        x: impl Into<Range>,
        y: impl Into<Range>,
        gelu: bool,
    ) {
        let y = y.into();
        if self.q4 && self.n == FF && m == 1 {
            if let Some(mode) = d.flow.boost.filter(|v| v.stripe() != 0) {
                let bits = if self.w.size <= self.n as u64 * self.k as u64 / 32 * 40 {
                    4
                } else {
                    8
                };
                d.run(
                    cb,
                    mode.mv(bits),
                    &[x.into(), self.w, self.w, y],
                    (self.n / 4, 1),
                    &[],
                );
                return;
            }
        }
        if self.q4 && d.kernels.contains_key("h4m4096") {
            let bits = if self.w.size == (self.n as u64 * self.k as u64 / 32) * 20 {
                4
            } else {
                8
            };
            let grid = if m == 1 {
                (self.n / 4, 1)
            } else {
                (m.div_ceil(128), self.n / 128)
            };
            d.run(
                cb,
                hybrid::key(bits, self.k, m == 1),
                &[x.into(), self.w, self.w, y],
                grid,
                &[],
            );
            return;
        }
        if m > 1 && !self.q4 && self.b.is_none() && !gelu {
            let tile = d.tile.map(|tile| tile.for_projection(self.n, self.k));
            if let Some((name, grid)) = tile.and_then(|tile| tile.dispatch(m, self.n, self.k, &y)) {
                let mut src = x.into();
                let mut extra = self.w;
                if let Some(depth) = tile.and_then(|tile| tile.pack_depth()) {
                    let a = d
                        .packed_x
                        .expect("packed input allocated during tile selection");
                    if tile.unwrap().corrected() {
                        extra = d.residual.expect("split activation scratch").into();
                        d.run(
                            cb,
                            tile.unwrap().split_kernel(),
                            &[src, a.into(), extra],
                            (self.k / 2, 1),
                            &[m, self.k, depth],
                        );
                    } else {
                        d.run(
                            cb,
                            "pack_input",
                            &[src, a.into()],
                            (self.k / 2, 1),
                            &[m, self.k, depth],
                        );
                    }
                    src = a.into();
                }
                // In stage256n the O projection still packs its own input.
                let name = if d.flow.stream && self.n == H && self.k == 4096 {
                    if let Some(plan) = d.flow.tiles.out {
                        plan.dispatch(d, cb, &[src, self.w, extra, y], [m, self.n, self.k]);
                        return;
                    }
                    d.flow.out_kernel()
                } else {
                    name
                };
                d.run(
                    cb,
                    name,
                    &[src, self.w, extra, y],
                    grid,
                    &[m, self.n, self.k],
                );
                return;
            }
        }
        // The two halves of the output head are always row-major.
        let name = match (m == 1, self.q4) {
            (true, false) if d.joint && self.n == FF => "mv_joint",
            (false, false) if d.joint && self.n == FF => "mm_joint",
            (true, false) if d.blocked && self.n != VOCAB / 2 => "mv_block",
            (false, false) if d.blocked && self.n != VOCAB / 2 => "mm_block",
            (true, true) => "mv4",
            (true, false) => "mv",
            (false, true) => "mm4",
            _ => "mm",
        };
        let grid = if m == 1 {
            (self.n / 4, 1)
        } else {
            (self.n / 32, m.div_ceil(32))
        };
        d.run(
            cb,
            name,
            &[x.into(), self.w, self.b.map_or(self.w, Range::whole), y],
            grid,
            &[m, self.n, self.k, self.b.is_some() as u32, gelu as u32],
        );
    }
}

#[cfg(test)]
mod tests;
