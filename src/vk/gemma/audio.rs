//! The Gemma-4 audio tower on the device: the log-mel frames of one recording
//! through two strided convolutions, a projection, twelve Conformer layers
//! (two half-step feed-forwards around a chunked local attention with
//! relative positions and a light convolution) and the output projection,
//! then the embedder's norm; the projection into the language model's space
//! is done per block of rows as they are fed.
//!
//! The processor pads the recording and masks the padding; here only the real
//! frames exist, which is what the masked reference sees (the convolutions'
//! zero padding at the end is the same zeros).

use super::*;
use crate::model::gemma::AudioConfig;
use crate::vk::gemma_audio_kernels as akn;
use crate::vk::gemma_vision_kernels as vkn;

/// Mel frames of the longest recording (30 s), and the soft tokens it makes.
const MAX_FRAMES: usize = 3000;
#[allow(dead_code)]
const MAX_TOKENS: usize = 750;
/// Rows of the activation buffers: a multiple of the GEMM's row tile (it clamps its loads to them).
const MAX_ROWS: usize = 768;

struct Lin {
    w: Buffer,
    clip: Option<Buffer>,
}

/// The kernel of the Conformer's local attention (`audio.attn`, [`crate::vk::tuning::Tuning::audio_attn`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AudioAttn {
    /// One query of one head per group ([`akn::attention`]).
    Rows,
    /// Tiles of that many queries of one head per group, K and V shared in workgroup memory ([`akn::attention_tiles`]).
    Tiles(u32),
    /// Tiles of 16 queries on the tensor cores ([`akn::attention_tc`]).
    Tc { halves: bool },
}

impl AudioAttn {
    /// The kernel for `tuning.audio_attn` on `gpu`: the tensor cores where the device has 16 × 16 × 16 matrices at 32 lanes, else the
    /// SIMT tiles, else (or with 0) the rows.
    pub(crate) fn choose(tuning: &Tuning, gpu: &Gpu, hd: u32, window: u32, sg: u32) -> AudioAttn {
        let limit = gpu.props.limits.max_compute_shared_memory_size;
        if tuning.audio_attn >= 2
            && akn::attention_tc_fits(hd, window, sg)
            && gpu.coopmat_half_tiles.contains(&(16, 16, 16))
            && akn::attention_tc_bytes(hd) <= limit
        {
            return AudioAttn::Tc { halves: tuning.audio_attn != 3 };
        }
        match akn::attention_tiles_rows(hd, window, limit) {
            Some(tq) if tuning.audio_attn >= 1 => AudioAttn::Tiles(tq),
            _ => AudioAttn::Rows,
        }
    }

    pub(crate) fn name(self) -> String {
        match self {
            AudioAttn::Rows => "a_attn (one query a group)".into(),
            AudioAttn::Tiles(tq) => format!("a_attn_tiles (tiles of {tq} queries, SIMT)"),
            AudioAttn::Tc { halves } => format!("a_attn_tc (tiles of 16 queries, tensor cores, Q and P {})", if halves { "as two 16-bit halves" } else { "in one 16-bit value" }),
        }
    }
}

struct Ffn {
    pre: Buffer,
    post: Buffer,
    l1: Lin,
    l2: Lin,
}

struct ALayer {
    ff: [Ffn; 2],
    norm_pre_attn: Buffer,
    norm_post_attn: Buffer,
    norm_out: Buffer,
    q: Lin,
    k: Lin,
    v: Lin,
    post: Lin,
    rel_k: Buffer,
    /// `bf16(softplus(per_dim_scale))`.
    softplus: Buffer,
    conv_pre: Buffer,
    conv_start: Lin,
    conv_dw: Buffer,
    conv_norm: Buffer,
    conv_end: Lin,
}

#[derive(Clone, Copy)]
struct Bufs {
    feats: Buffer,
    c0: Buffer,
    h: Buffer,
    h2: Buffer,
    xn: Buffer,
    wide: Buffer,
    wide2: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn: Buffer,
    tmp: Buffer,
    relk: Buffer,
    proj: Buffer,
    /// The embedder's norm of the output, `[tokens][output_proj_dims]`.
    normed: Buffer,
    /// The clamped copy of a projection's input, and the GEMMs' state words (the rows).
    xc: Buffer,
    st: Buffer,
    /// The waveform (f32), its sample count, and the log-mel kernel's tables (`window·cos`, `window·sin`, the mel filters).
    wave: Buffer,
    meta: Buffer,
    tab_c: Buffer,
    tab_s: Buffer,
    fb: Buffer,
}

pub(super) struct AudioTower {
    cfg: AudioConfig,
    layers: Vec<ALayer>,
    conv0_w: Buffer,
    conv0_n: Buffer,
    conv1_w: Buffer,
    conv1_n: Buffer,
    input_proj: Buffer,
    out_w: Buffer,
    out_b: Buffer,
    embed_proj: Buffer,
    /// `[window + 1][hidden]` sinusoids, positions `window … 0`.
    pos: Buffer,
    list: Vec<Pipeline>,
    by_key: HashMap<String, usize>,
    bufs: Option<Bufs>,
    /// Soft tokens of the recording encoded last.
    pub(super) tokens: usize,
    tuning: Tuning,
    /// Rows the GEMMs' state words hold (the encode's tokens): a matmul over another row count is the SIMT one.
    gemm_rows: usize,
    prof: Option<(vk::QueryPool, Vec<String>)>,
    /// The log-mel kernel's tables are on the device.
    tables_up: bool,
    /// The samples at the file's own rate, and the resampling's `[n_src, n_out]` (allocated at the first use).
    native: Option<(Buffer, Buffer)>,
    /// The Q4_0 copies of the linears (`weights.q4tower` bit 1), by their f16 buffer, the activations' scratch, and the
    /// prefill's subgroup size.
    q4: HashMap<vk::Buffer, (Buffer, u64)>,
    s8: Option<(Buffer, Buffer)>,
    pf_sg: u32,
    /// The attention's kernel was named on the error stream (once).
    attn_told: bool,
}

impl AudioTower {
    pub(super) fn destroy(&self, gpu: &Gpu) {
        for p in &self.list {
            p.destroy(gpu);
        }
    }

    fn run(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, key: String, make: impl FnOnce() -> Emitted, ranges: &[Range], groups: u32) -> Result<()> {
        let i = match self.by_key.get(&key) {
            Some(&i) => i,
            None => {
                self.list.push(Pipeline::new(gpu, &make())?);
                self.by_key.insert(key, self.list.len() - 1);
                self.list.len() - 1
            }
        };
        self.list[i].dispatch(gpu, cb, ranges, groups);
        if let Some((pool, names)) = self.prof.as_mut() {
            let name = self.by_key.iter().find(|(_, &v)| v == i).map(|(k, _)| k.clone()).unwrap_or_default();
            names.push(name);
            if names.len() < 1024 {
                gpu.barrier(cb);
                unsafe { gpu.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *pool, names.len() as u32) };
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn matmul(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, l: &Lin, bias: Option<Buffer>, x: Range, y: Range, k: usize, n: usize, rows: usize, sg: u32) -> Result<()> {
        // The tensor-core GEMM for the long projections of the encode (a clipped linear: clamp the input into a copy, the output in place).
        if self.tuning.prefill_block > 1 && self.tuning.gemm >= 1 && bias.is_none() && n % 64 == 0 && k % 64 == 0 && rows == self.gemm_rows && rows >= 64 && rows <= MAX_ROWS {
            if let Some(b) = self.bufs {
                let input = if let Some(c) = l.clip {
                    let total = (rows * k) as u32;
                    self.run(gpu, cb, format!("aclampi_{total}"), || vkn::clamp_copy(total, 0, sg), &[x, whole(b.xc), whole(c)], total.div_ceil(256))?;
                    whole(b.xc)
                } else {
                    x
                };
                if let (Some(&(qb, so)), Some((xq, xs)), Some(p)) = (self.q4.get(&l.w.buf), self.s8, super::batch::Q4Gemm::new(&self.tuning, gpu, self.pf_sg, k as u32, n as u32, rows as u32)) {
                    let m = rows as u32;
                    self.run(gpu, cb, format!("a{}", p.quant_key()), || p.quant(), &[input, whole(xq), whole(xs)], m)?;
                    let ranges = [whole(b.st), Range::part(qb, 0, so), whole(xq), y, whole(xs), Range::part(qb, so, qb.size - so)];
                    self.run(gpu, cb, format!("a{}", p.gemm_key()), || p.gemm(), &ranges, p.groups(m))?;
                    if let Some(c) = l.clip {
                        let total = (rows * n) as u32;
                        self.run(gpu, cb, format!("aclampo_{total}"), || vkn::clamp_copy(total, 1, sg), &[y, y, whole(c)], total.div_ceil(256))?;
                    }
                    return Ok(());
                }
                let tile = self.tuning.coop_for(k as u32, n as u32);
                let (kd, nn, m) = (k as u32, n as u32, rows as u32);
                let t = self.tuning.clone();
                let groups = crate::vk::prefill::gemm_coop_groups(m, nn, tile);
                let mut ranges = vec![whole(b.st), whole(l.w), input, y];
                if tile.stage > 0 {
                    ranges.extend([input, whole(l.w)]);
                }
                self.run(
                    gpu,
                    cb,
                    format!("agc_{kd}x{nn}"),
                    || crate::vk::prefill::gemm_coop(kd, nn, crate::vk::types::Out::Bf16, t.gemm_wave, tile, MAX_ROWS as u32, crate::spv::COOP_HALF, t.gemm_mfirst != 0),
                    &ranges,
                    groups,
                )?;
                if let Some(c) = l.clip {
                    let total = (rows * n) as u32;
                    self.run(gpu, cb, format!("aclampo_{total}"), || vkn::clamp_copy(total, 1, sg), &[y, y, whole(c)], total.div_ceil(256))?;
                }
                return Ok(());
            }
        }
        let g = (128 / sg).max(1);
        let slots = n.div_ceil(4) * rows;
        let mut ranges = vec![whole(l.w), x, y];
        if let Some(c) = l.clip {
            ranges.push(whole(c));
        }
        if let Some(b) = bias {
            ranges.push(whole(b));
        }
        self.run(
            gpu,
            cb,
            format!("amm_{k}x{n}_{rows}_{}_{}", l.clip.is_some(), bias.is_some()),
            || vkn::rows_matmul_bias(k as u32, n as u32, rows as u32, l.clip.is_some(), bias.is_some(), sg),
            &ranges,
            (slots as u32).div_ceil(g),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn norm(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, x: Buffer, w: Buffer, res: Option<Buffer>, y: Buffer, d: usize, rows: usize, eps: f32, clip: f32, scale: f32, silu: bool, sg: u32) -> Result<()> {
        let mut ranges = vec![whole(x), whole(w)];
        if let Some(r) = res {
            ranges.push(whole(r));
        }
        ranges.push(whole(y));
        self.run(
            gpu,
            cb,
            format!("anorm_{d}_{}_{}_{}_{}", clip.to_bits(), res.is_some(), scale.to_bits(), silu),
            || akn::norm(d as u32, eps, clip, res.is_some(), scale, silu, sg),
            &ranges,
            rows as u32,
        )
    }
}

/// 12B's encoder-free audio embedder (`Gemma4UnifiedMultimodalEmbedder` over raw chunks): per chunk of `samples` 16 kHz
/// samples (rounded to bf16 as transformers casts them, then to the engine's 16-bit format), the norm without weight
/// ([`akn::norm`] with a weight of ones), then the projection into the language model's width ([`vkn::rows_matmul`]), into
/// the image buffer.
pub(super) struct UnifiedAudio {
    samples: usize,
    eps: f32,
    proj: Buffer,
    ones: Buffer,
    x: Buffer,
    normed: Buffer,
    list: Vec<Pipeline>,
    by_key: HashMap<String, usize>,
}

impl UnifiedAudio {
    fn load(gpu: &Gpu, arena: &mut Arena, ck: &GemmaCheckpoint, cfg: &crate::model::gemma::UnifiedAudio, hidden: usize) -> Result<UnifiedAudio> {
        let d = cfg.samples;
        let proj = arena.alloc_with(gpu, &ck.bytes_full("model.embed_audio.embedding_projection.weight", hidden * d)?, Place::Device)?;
        let ones: Vec<u16> = vec![crate::core::half16::from_f32(1.0); d];
        let ones = arena.alloc_with(gpu, crate::core::bf16::as_bytes(&ones), Place::Device)?;
        let x = arena.alloc(gpu, (IMAGE_ROWS * d * 2) as u64, Place::Device)?;
        let normed = arena.alloc(gpu, (IMAGE_ROWS * d * 2) as u64, Place::Device)?;
        eprintln!("[audio] encoder-free embedder: chunks of {d} samples, {:.1} MiB of weights", (hidden * d * 2) as f64 / (1u64 << 20) as f64);
        Ok(UnifiedAudio { samples: d, eps: cfg.eps, proj, ones, x, normed, list: Vec::new(), by_key: HashMap::new() })
    }

    pub(super) fn destroy(&self, gpu: &Gpu) {
        for p in &self.list {
            p.destroy(gpu);
        }
    }

    fn run(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, key: String, make: impl FnOnce() -> Emitted, ranges: &[Range], groups: u32) -> Result<()> {
        let i = match self.by_key.get(&key) {
            Some(&i) => i,
            None => {
                self.list.push(Pipeline::new(gpu, &make())?);
                self.by_key.insert(key, self.list.len() - 1);
                self.list.len() - 1
            }
        };
        self.list[i].dispatch(gpu, cb, ranges, groups);
        Ok(())
    }

    /// The `n` chunks of `wave` from chunk `start` (the last one zero-padded) as soft tokens, in `image` (rows `0..n`).
    #[allow(clippy::too_many_arguments)]
    fn encode(&mut self, gpu: &Gpu, arena: &mut Arena, sg: u32, hidden: usize, image: Buffer, wave: &[f32], start: usize, n: usize) -> Result<()> {
        let d = self.samples;
        let chunk: Vec<u16> = (0..n * d)
            .map(|j| {
                let s = wave.get(start * d + j).copied().unwrap_or(0.0);
                crate::core::half16::from_f32(crate::core::bf16::bf16_to_f32(crate::core::bf16::f32_to_bf16(s)))
            })
            .collect();
        arena.upload(gpu, self.x, 0, crate::core::bf16::as_bytes(&chunk))?;
        let (x, ones, normed, proj, eps) = (self.x, self.ones, self.normed, self.proj, self.eps);
        let cb = gpu.begin(true)?;
        let recorded = (|| -> Result<()> {
            self.run(gpu, cb, format!("unorm_{d}"), || akn::norm(d as u32, eps, f32::MAX, false, 1.0, false, sg), &[part(x, n * d, 0), whole(ones), part(normed, n * d, 0)], n as u32)?;
            let g = (128 / sg).max(1);
            let slots = hidden.div_ceil(4) * n;
            self.run(
                gpu,
                cb,
                format!("umm_{d}x{hidden}_{n}"),
                || vkn::rows_matmul(d as u32, hidden as u32, n as u32, false, sg),
                &[whole(proj), part(normed, n * d, 0), part(image, n * hidden, 0)],
                (slots as u32).div_ceil(g),
            )
        })();
        gpu.end(cb)?;
        let run = recorded.and_then(|_| gpu.submit_wait(cb));
        gpu.free(cb);
        run
    }
}

impl GemmaEngine {
    /// Whether the checkpoint hears recordings: an audio tower (E2B, E4B) or 12B's encoder-free embedder.
    pub fn has_audio(&self) -> bool {
        self.net.c.audio.is_some() || self.net.c.audio_unified.is_some()
    }

    /// 12B: the recording's chunks through the encoder-free embedder, by blocks of [`IMAGE_ROWS`] into the image buffer, each
    /// block fed as causal tokens; `dump` gets their rows (f32) when asked. The count of soft tokens.
    pub fn prefill_audio_unified(&mut self, wave: &[f32], mut dump: Option<&mut Vec<f32>>) -> Result<usize> {
        let cfg = self.net.c.audio_unified.clone().ok_or_else(|| HerbertError::Config("this checkpoint has no encoder-free audio embedder".into()))?;
        let hidden = self.net.c.hidden_size;
        if self.audio_unified.is_none() {
            self.audio_unified = Some(UnifiedAudio::load(&self.gpu, &mut self.arena, &self.ck, &cfg, hidden)?);
        }
        let soft = wave.len().div_ceil(cfg.samples);
        let mut done = 0;
        while done < soft {
            let n = (soft - done).min(IMAGE_ROWS);
            let (sg, image) = (self.net.sg, self.net.image);
            self.audio_unified.as_mut().expect("embedder").encode(&self.gpu, &mut self.arena, sg, hidden, image, wave, done, n)?;
            if let Some(d) = dump.as_deref_mut() {
                d.extend(self.image_rows_f32(n)?);
            }
            self.feed_audio_rows(n)?;
            done += n;
        }
        Ok(soft)
    }

    fn ensure_audio(&mut self) -> Result<()> {
        if self.audio.is_some() {
            return Ok(());
        }
        let cfg = self.net.c.audio.clone().ok_or_else(|| HerbertError::Config("this checkpoint has no audio tower".into()))?;
        self.audio = Some(AudioTower::load(&self.gpu, &mut self.arena, &self.ck, cfg, self.net.c.hidden_size, &self.net.tuning, self.net.pf_sg)?);
        Ok(())
    }

    /// The soft tokens of one recording: `features` `[frames][128]` bf16 (the
    /// log-mel frames). The normed encoder output stays in the tower, to be
    /// projected block by block with [`Self::audio_rows_to_image`]; the count
    /// of soft tokens comes back.
    pub fn encode_audio(&mut self, features: &[Bf16], frames: usize) -> Result<usize> {
        self.encode_audio_from(Some(features), None, None, frames)
    }

    /// [`Self::encode_audio`] from the 16 kHz waveform: the log-mel features are made on the device.
    pub fn encode_audio_wave(&mut self, wave: &[f32], frames: usize) -> Result<usize> {
        self.encode_audio_from(None, Some(wave), None, frames)
    }

    /// [`Self::encode_audio_wave`] from the samples at the file's own rate (`from / to` towards 16 kHz, reduced): the device resamples
    /// the first `n_out` samples, then makes the log-mel features.
    pub fn encode_audio_native(&mut self, native: &[f32], from: u32, to: u32, n_out: usize, frames: usize) -> Result<usize> {
        self.encode_audio_from(None, None, Some((native, from, to, n_out)), frames)
    }

    fn encode_audio_from(&mut self, features: Option<&[Bf16]>, wave: Option<&[f32]>, native: Option<(&[f32], u32, u32, usize)>, frames: usize) -> Result<usize> {
        self.ensure_audio()?;
        let tower = self.audio.as_mut().expect("tower");
        tower.encode(&self.gpu, &mut self.arena, self.net.sg, features, wave, native, frames)
    }

    /// Rows `start .. start + n` of the encoded recording, projected into the
    /// language model's space, in the image buffer (rows `0..n`).
    pub fn audio_rows_to_image(&mut self, start: usize, n: usize) -> Result<()> {
        let tower = self.audio.as_mut().ok_or_else(|| HerbertError::Backend("no audio encoded".into()))?;
        tower.project(&self.gpu, self.net.sg, self.net.c.hidden_size, self.net.image, start, n)
    }

    /// The image buffer's first `n` rows as f32 (what the language model is fed).
    pub fn image_rows_f32(&mut self, n: usize) -> Result<Vec<f32>> {
        let hidden = self.net.c.hidden_size;
        let bytes = self.arena.download(&self.gpu, self.net.image, 0, n * hidden * 2)?;
        Ok(bytes.chunks_exact(2).map(|b| half_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect())
    }
}

impl AudioTower {
    /// The tower of `cfg` on the device, its embedder projecting into the language model's `hidden` (Gemma 4's engine, and
    /// EmbeddingGemma 2's encoder).
    pub(super) fn load(gpu: &Gpu, arena: &mut Arena, ck: &GemmaCheckpoint, cfg: AudioConfig, hidden: usize, tuning: &Tuning, pf_sg: u32) -> Result<AudioTower> {
        if cfg.context_right != 0 {
            return Err(HerbertError::Config("audio `attention_context_right` is not served by this engine".into()));
        }
        let h = cfg.hidden_size;
        let window = cfg.context_left - 1;
        let up = |arena: &mut Arena, name: &str, len: usize| -> Result<Buffer> { arena.alloc_with(gpu, &ck.bytes_full(name, len)?, Place::Device) };
        let p = "model.audio_tower.";
        let [c0, c1] = cfg.conv_channels;
        let conv0_w = up(arena, &format!("{p}subsample_conv_projection.layer0.conv.weight"), c0 * 9)?;
        let conv0_n = up(arena, &format!("{p}subsample_conv_projection.layer0.norm.weight"), c0)?;
        let conv1_w = up(arena, &format!("{p}subsample_conv_projection.layer1.conv.weight"), c1 * c0 * 9)?;
        let conv1_n = up(arena, &format!("{p}subsample_conv_projection.layer1.norm.weight"), c1)?;
        let input_proj = up(arena, &format!("{p}subsample_conv_projection.input_proj_linear.weight"), h * (c0 / 4) * c1)?;
        let out_w = up(arena, &format!("{p}output_proj.weight"), cfg.output_proj_dims * h)?;
        let out_b = up(arena, &format!("{p}output_proj.bias"), cfg.output_proj_dims)?;
        let embed_proj = up(arena, "model.embed_audio.embedding_projection.weight", hidden * cfg.output_proj_dims)?;

        // Sinusoids of the relative positions `window … 0`, `[sin… | cos…]`, in f32 then bf16.
        let half = h / 2;
        let incr = (10000f64.ln() / (half.max(2) - 1) as f64) as f32;
        let inv: Vec<f32> = (0..half).map(|i| (-(i as f32) * incr).exp()).collect();
        let mut pos = Vec::with_capacity((window + 1) * h);
        for p_id in (0..=window).rev() {
            let t: Vec<f32> = inv.iter().map(|f| p_id as f32 * f).collect();
            pos.extend(t.iter().map(|a| f32_to_half(a.sin())));
            pos.extend(t.iter().map(|a| f32_to_half(a.cos())));
        }
        let pos = arena.alloc_with(gpu, crate::core::bf16::as_bytes(&pos), Place::Device)?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let p = format!("{p}layers.{l}.");
            let lin = |arena: &mut Arena, name: &str, rows: usize, cols: usize| -> Result<Lin> {
                let w = up(arena, &format!("{p}{name}.linear.weight"), rows * cols)?;
                if !cfg.clipped_linears {
                    return Ok(Lin { w, clip: None });
                }
                let mut four = Vec::with_capacity(8);
                for s in ["input_min", "input_max", "output_min", "output_max"] {
                    four.extend_from_slice(&ck.bytes_full(&format!("{p}{name}.{s}"), 1)?);
                }
                Ok(Lin { w, clip: Some(arena.alloc_with(gpu, &four, Place::Device)?) })
            };
            let ffn = |arena: &mut Arena, n: &str| -> Result<Ffn> {
                Ok(Ffn {
                    pre: up(arena, &format!("{p}{n}.pre_layer_norm.weight"), h)?,
                    post: up(arena, &format!("{p}{n}.post_layer_norm.weight"), h)?,
                    l1: lin(arena, &format!("{n}.ffw_layer_1"), 4 * h, h)?,
                    l2: lin(arena, &format!("{n}.ffw_layer_2"), h, 4 * h)?,
                })
            };
            let hd = h / cfg.num_heads;
            let scale_bytes = ck.bytes_full(&format!("{p}self_attn.per_dim_scale"), hd)?;
            let softplus: Vec<Bf16> = scale_bytes
                .chunks_exact(2)
                .map(|b| {
                    let x = half_to_f32(u16::from_le_bytes([b[0], b[1]]));
                    f32_to_half(if x > 20.0 { x } else { x.exp().ln_1p() })
                })
                .collect();
            let softplus = arena.alloc_with(gpu, crate::core::bf16::as_bytes(&softplus), Place::Device)?;
            layers.push(ALayer {
                ff: [ffn(arena, "feed_forward1")?, ffn(arena, "feed_forward2")?],
                norm_pre_attn: up(arena, &format!("{p}norm_pre_attn.weight"), h)?,
                norm_post_attn: up(arena, &format!("{p}norm_post_attn.weight"), h)?,
                norm_out: up(arena, &format!("{p}norm_out.weight"), h)?,
                q: lin(arena, "self_attn.q_proj", h, h)?,
                k: lin(arena, "self_attn.k_proj", h, h)?,
                v: lin(arena, "self_attn.v_proj", h, h)?,
                post: lin(arena, "self_attn.post", h, h)?,
                rel_k: up(arena, &format!("{p}self_attn.relative_k_proj.weight"), h * h)?,
                softplus,
                conv_pre: up(arena, &format!("{p}lconv1d.pre_layer_norm.weight"), h)?,
                conv_start: lin(arena, "lconv1d.linear_start", 2 * h, h)?,
                conv_dw: up(arena, &format!("{p}lconv1d.depthwise_conv1d.weight"), h * cfg.conv_kernel_size)?,
                conv_norm: up(arena, &format!("{p}lconv1d.conv_norm.weight"), h)?,
                conv_end: lin(arena, "lconv1d.linear_end", h, h)?,
            });
        }
        // The Conformer's linears in Q4_0 (`weights.q4tower` bit 1): they sit on the checkpoint's 4-bit grid.
        let mut q4 = HashMap::new();
        let mut s8 = None;
        if tuning.weights_q4_tower & 1 != 0 && gpu.int8_mm() {
            let t0 = Instant::now();
            let mut ss = (0f64, 0f64);
            for (l, layer) in layers.iter().enumerate() {
                let p = format!("{p}layers.{l}.");
                let mut lins: Vec<(&Lin, String, usize, usize)> = Vec::new();
                for (f, n) in layer.ff.iter().zip(["feed_forward1", "feed_forward2"]) {
                    lins.push((&f.l1, format!("{n}.ffw_layer_1"), 4 * h, h));
                    lins.push((&f.l2, format!("{n}.ffw_layer_2"), h, 4 * h));
                }
                for (lin, n) in [(&layer.q, "self_attn.q_proj"), (&layer.k, "self_attn.k_proj"), (&layer.v, "self_attn.v_proj"), (&layer.post, "self_attn.post"), (&layer.conv_end, "lconv1d.linear_end")] {
                    lins.push((lin, n.to_string(), h, h));
                }
                lins.push((&layer.conv_start, "lconv1d.linear_start".to_string(), 2 * h, h));
                for (lin, name, n, kk) in lins {
                    let raw = ck.bytes_raw_full(&format!("{p}{name}.linear.weight"), n * kk)?;
                    tower_q4(arena, gpu, &mut q4, lin.w, raw, n, kk, &mut ss)?;
                }
            }
            s8 = Some(super::batch::q4_scratch(arena, gpu, MAX_ROWS, 4 * h)?);
            eprintln!("[q4] audio: {} Q4_0 matrices in {:.1} s, relative RMS error {:.2e}", q4.len(), t0.elapsed().as_secs_f64(), (ss.1 / ss.0.max(f64::MIN_POSITIVE)).sqrt());
        }
        Ok(AudioTower {
            cfg,
            layers,
            conv0_w,
            conv0_n,
            conv1_w,
            conv1_n,
            input_proj,
            out_w,
            out_b,
            embed_proj,
            pos,
            list: Vec::new(),
            by_key: HashMap::new(),
            bufs: None,
            tokens: 0,
            prof: None,
            tables_up: false,
            native: None,
            tuning: tuning.clone(),
            gemm_rows: 0,
            q4,
            s8,
            attn_told: false,
            pf_sg,
        })
    }

    /// [`GemmaEngine::encode_audio`]'s work: one recording through the tower (from its features, its 16 kHz waveform or its
    /// samples at their own rate), the normed output kept for [`AudioTower::project`]; the count of soft tokens.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode(&mut self, gpu: &Gpu, arena: &mut Arena, sg: u32, features: Option<&[Bf16]>, wave: Option<&[f32]>, native: Option<(&[f32], u32, u32, usize)>, frames: usize) -> Result<usize> {
        let tower = self;
        let cfg = tower.cfg.clone();
        let mels = 128;
        let given = features.map_or(frames * mels, |f| f.len());
        if given != frames * mels || frames == 0 || frames > MAX_FRAMES {
            return Err(HerbertError::Backend(format!("{frames} audio frames of {given} values: 1..={MAX_FRAMES} frames of {mels}")));
        }
        let t0 = frames.div_ceil(2);
        let t = t0.div_ceil(2);
        let h = cfg.hidden_size;
        let heads = cfg.num_heads;
        let hd = h / heads;
        let window = cfg.context_left - 1;
        let [c0, c1] = cfg.conv_channels;
        if tower.bufs.is_none() {
            let mut b = |n: usize| arena.alloc(gpu, (n * 2) as u64, Place::Device);
            tower.bufs = Some(Bufs {
                feats: b(MAX_FRAMES * mels)?,
                c0: b(MAX_FRAMES.div_ceil(2) * (mels / 2) * c0)?,
                h: b(MAX_ROWS * h)?,
                h2: b(MAX_ROWS * h)?,
                xn: b(MAX_ROWS * h)?,
                wide: b(MAX_ROWS * 4 * h)?,
                wide2: b(MAX_ROWS * 4 * h)?,
                q: b(MAX_ROWS * h)?,
                k: b(MAX_ROWS * h)?,
                v: b(MAX_ROWS * h)?,
                attn: b(MAX_ROWS * h)?,
                tmp: b(MAX_ROWS * h)?,
                relk: b((window + 1) * h)?,
                proj: b(MAX_ROWS * cfg.output_proj_dims)?,
                normed: b(MAX_ROWS * cfg.output_proj_dims)?,
                xc: b(MAX_ROWS * 4 * h)?,
                st: b(8)?,
                wave: b(2 * 480_000)?,
                meta: b(8)?,
                tab_c: b(2 * 257 * 320)?,
                tab_s: b(2 * 257 * 320)?,
                fb: b(2 * 257 * 128)?,
            });
        }
        let tb = *tower.bufs.as_ref().expect("bufs");
        let log_mel = wave.is_some() || native.is_some();
        let mut resample: Option<(u32, u32, usize, Buffer, Buffer)> = None;
        if let Some((x, from, to, n_out)) = native {
            if tower.native.is_none() {
                let src = arena.alloc(gpu, 4 * crate::chat::audio::MAX_NATIVE as u64, Place::Device)?;
                let m = arena.alloc(gpu, 16, Place::Device)?;
                tower.native = Some((src, m));
            }
            let (src, m) = tower.native.expect("native");
            arena.upload(gpu, src, 0, crate::core::bf16::as_bytes(x))?;
            arena.upload(gpu, m, 0, &[x.len() as u32, n_out as u32].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())?;
            arena.upload(gpu, tb.meta, 0, &(n_out as u32).to_le_bytes())?;
            resample = Some((from, to, n_out, src, m));
            if !tower.tables_up {
                let (c, s, f) = crate::chat::audio::device_tables();
                arena.upload(gpu, tb.tab_c, 0, crate::core::bf16::as_bytes(&c))?;
                arena.upload(gpu, tb.tab_s, 0, crate::core::bf16::as_bytes(&s))?;
                arena.upload(gpu, tb.fb, 0, crate::core::bf16::as_bytes(&f))?;
                tower.tables_up = true;
            }
        }
        if let Some(features) = features {
            arena.upload(gpu, tb.feats, 0, crate::core::bf16::as_bytes(features))?;
        }
        if let Some(wave) = wave {
            arena.upload(gpu, tb.wave, 0, crate::core::bf16::as_bytes(wave))?;
            arena.upload(gpu, tb.meta, 0, &(wave.len() as u32).to_le_bytes())?;
            if !tower.tables_up {
                let (c, s, f) = crate::chat::audio::device_tables();
                arena.upload(gpu, tb.tab_c, 0, crate::core::bf16::as_bytes(&c))?;
                arena.upload(gpu, tb.tab_s, 0, crate::core::bf16::as_bytes(&s))?;
                arena.upload(gpu, tb.fb, 0, crate::core::bf16::as_bytes(&f))?;
                tower.tables_up = true;
            }
        }
        arena.upload(gpu, tb.st, 0, &[0u32, 0, 0, t as u32].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())?;
        tower.gemm_rows = t;
        let attn = AudioAttn::choose(&tower.tuning, gpu, hd as u32, window as u32, sg);
        if !tower.attn_told {
            tower.attn_told = true;
            eprintln!("[plan] audio tower: local attention {} ({} layers, {heads} heads of {hd}, window {window})", attn.name(), cfg.num_layers);
        }
        // `HERBERT_VK_AUDIO_STOP=n[.k]`: stop before layer n, or after step k of it
        // (1 first feed-forward, 2 attention, 3 light convolution, 4 second feed-forward).
        let stop_env = std::env::var("HERBERT_VK_AUDIO_STOP").ok();
        let (stop, sub): (Option<usize>, Option<usize>) = match stop_env.as_deref().map(|s| s.split_once('.')) {
            Some(Some((a, b))) => (a.parse().ok(), b.parse().ok()),
            Some(None) => (stop_env.as_deref().and_then(|s| s.parse().ok()), None),
            None => (None, None),
        };

        let eps = cfg.rms_norm_eps;
        let gc = cfg.gradient_clipping.min(1e10);
        let (mut cur, mut other) = (tb.h, tb.h2);
        // The buffer a debugging stop leaves to dump, with its row width.
        let mut tap: Option<(Buffer, usize)> = None;
        let cb = gpu.begin(true)?;
        if std::env::var_os("HERBERT_VK_PROFILE").is_some() {
            if tower.prof.is_none() {
                let pool = unsafe { gpu.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(1024), None) }
                    .map_err(|e| HerbertError::Backend(format!("create_query_pool: {e}")))?;
                tower.prof = Some((pool, Vec::new()));
            }
            if let Some((pool, names)) = tower.prof.as_mut() {
                names.clear();
                unsafe {
                    gpu.device.cmd_reset_query_pool(cb, *pool, 0, 1024);
                    gpu.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, *pool, 0);
                }
            }
        }
        let mut record = || -> Result<()> {
            let (w0, n0, w1, n1) = (tower.conv0_w, tower.conv0_n, tower.conv1_w, tower.conv1_n);
            if let Some((from, to, n_out, src, m)) = resample {
                tower.run(
                    gpu,
                    cb,
                    format!("aresample_{from}_{to}"),
                    || akn::resample(from, to, sg),
                    &[whole(src), whole(m), whole(tb.wave)],
                    n_out.div_ceil(256) as u32,
                )?;
            }
            if log_mel {
                tower.run(
                    gpu,
                    cb,
                    "alogmel".into(),
                    || akn::log_mel(sg),
                    &[whole(tb.wave), whole(tb.meta), whole(tb.tab_c), whole(tb.tab_s), whole(tb.fb), whole(tb.feats)],
                    frames as u32,
                )?;
            }
            tower.run(
                gpu,
                cb,
                format!("aconv0_{frames}"),
                || akn::conv0(frames as u32, eps, sg),
                &[whole(tb.feats), whole(w0), whole(n0), whole(tb.c0)],
                (t0 * (mels / 2)) as u32,
            )?;
            tower.run(
                gpu,
                cb,
                format!("aconv1_{t0}"),
                || akn::conv1(t0 as u32, eps, sg),
                &[whole(tb.c0), whole(w1), whole(n1), whole(cur)],
                (t * (mels / 4)) as u32,
            )?;
            // [t][32 · 32] → [t][hidden].
            let ip = Lin { w: tower.input_proj, clip: None };
            tower.matmul(gpu, cb, &ip, None, whole(cur), whole(other), (c0 / 4) * c1, h, t, sg)?;
            std::mem::swap(&mut cur, &mut other);
            let pos = tower.pos;
            for l in 0..cfg.num_layers {
                if stop == Some(l) && sub.is_none() {
                    return Ok(());
                }
                let at_sub = |k: usize| stop == Some(l) && sub == Some(k);
                // Relative keys of this layer: the sinusoids through `relative_k_proj`.
                let rk = Lin { w: tower.layers[l].rel_k, clip: None };
                tower.matmul(gpu, cb, &rk, None, whole(pos), whole(tb.relk), h, h, window + 1, sg)?;
                for f in 0..2 {
                    let (pre, post, l1w, l1c, l2w, l2c) = {
                        let ff = &tower.layers[l].ff[f];
                        (ff.pre, ff.post, ff.l1.w, ff.l1.clip, ff.l2.w, ff.l2.clip)
                    };
                    tower.norm(gpu, cb, cur, pre, None, tb.xn, h, t, eps, gc, 1.0, false, sg)?;
                    tower.matmul(gpu, cb, &Lin { w: l1w, clip: l1c }, None, whole(tb.xn), whole(tb.wide), h, 4 * h, t, sg)?;
                    let n = (t * 4 * h) as u32;
                    tower.run(gpu, cb, format!("asilu_{n}"), || akn::silu(n, sg), &[whole(tb.wide), whole(tb.wide2)], n.div_ceil(256))?;
                    tower.matmul(gpu, cb, &Lin { w: l2w, clip: l2c }, None, whole(tb.wide2), whole(tb.tmp), 4 * h, h, t, sg)?;
                    tower.norm(gpu, cb, tb.tmp, post, Some(cur), other, h, t, eps, gc, cfg.residual_weight, false, sg)?;
                    std::mem::swap(&mut cur, &mut other);
                    if at_sub(1 + 3 * f) {
                        return Ok(());
                    }
                    if f == 0 {
                        // Between the two half-step feed-forwards: attention, then the light convolution.
                        let (npre, npost, qw, qc, kw, kc, vw, vc, pw, pc, sp) = {
                            let a = &tower.layers[l];
                            (a.norm_pre_attn, a.norm_post_attn, a.q.w, a.q.clip, a.k.w, a.k.clip, a.v.w, a.v.clip, a.post.w, a.post.clip, a.softplus)
                        };
                        tower.norm(gpu, cb, cur, npre, None, tb.xn, h, t, eps, gc, 1.0, false, sg)?;
                        tower.matmul(gpu, cb, &Lin { w: qw, clip: qc }, None, whole(tb.xn), whole(tb.q), h, h, t, sg)?;
                        tower.matmul(gpu, cb, &Lin { w: kw, clip: kc }, None, whole(tb.xn), whole(tb.k), h, h, t, sg)?;
                        tower.matmul(gpu, cb, &Lin { w: vw, clip: vc }, None, whole(tb.xn), whole(tb.v), h, h, t, sg)?;
                        let q_scale = ((hd as f64).powf(-0.5) / std::f64::consts::LN_2) as f32;
                        let k_scale = ((1.0 + std::f64::consts::E).ln() / std::f64::consts::LN_2) as f32;
                        let cap = cfg.logit_cap;
                        let (hu, du, wu) = (heads as u32, hd as u32, window as u32);
                        let ranges = [whole(tb.q), whole(tb.k), whole(tb.v), whole(tb.relk), whole(sp), whole(tb.attn), whole(tb.st)];
                        match attn {
                            AudioAttn::Tc { halves } => tower.run(
                                gpu,
                                cb,
                                format!("aattntc_{heads}_{hd}_{window}_{halves}"),
                                || akn::attention_tc(hu, du, wu, q_scale, k_scale, cap, crate::spv::COOP_HALF, halves),
                                &ranges,
                                (t.div_ceil(16) * heads) as u32,
                            )?,
                            AudioAttn::Tiles(tq) => tower.run(
                                gpu,
                                cb,
                                format!("aattnt_{heads}_{hd}_{window}_{tq}"),
                                || akn::attention_tiles(hu, du, wu, tq, q_scale, k_scale, cap, sg),
                                &ranges,
                                (t.div_ceil(tq as usize) * heads) as u32,
                            )?,
                            AudioAttn::Rows => tower.run(
                                gpu,
                                cb,
                                format!("aattn_{heads}_{hd}_{window}"),
                                || akn::attention(hu, du, wu, q_scale, k_scale, cap, sg),
                                &ranges[..6],
                                (t * heads) as u32,
                            )?,
                        }
                        tower.matmul(gpu, cb, &Lin { w: pw, clip: pc }, None, whole(tb.attn), whole(tb.tmp), h, h, t, sg)?;
                        tower.norm(gpu, cb, tb.tmp, npost, Some(cur), other, h, t, eps, gc, 1.0, false, sg)?;
                        std::mem::swap(&mut cur, &mut other);
                        if at_sub(2) {
                            return Ok(());
                        }

                        let (cpre, sw, sc, dw, cn, ew, ec) = {
                            let a = &tower.layers[l];
                            (a.conv_pre, a.conv_start.w, a.conv_start.clip, a.conv_dw, a.conv_norm, a.conv_end.w, a.conv_end.clip)
                        };
                        tower.norm(gpu, cb, cur, cpre, None, tb.xn, h, t, eps, f32::MAX, 1.0, false, sg)?;
                        tower.matmul(gpu, cb, &Lin { w: sw, clip: sc }, None, whole(tb.xn), whole(tb.wide), h, 2 * h, t, sg)?;
                        if at_sub(5) {
                            tap = Some((tb.wide, 2 * h));
                            return Ok(());
                        }
                        let taps = cfg.conv_kernel_size as u32;
                        let n = (t * h) as u32;
                        tower.run(
                            gpu,
                            cb,
                            format!("aglu_{t}_{h}_{taps}"),
                            || akn::glu_dwconv(t as u32, h as u32, taps, gc, sg),
                            &[whole(tb.wide), whole(dw), whole(tb.tmp)],
                            n.div_ceil(256),
                        )?;
                        if at_sub(6) {
                            tap = Some((tb.tmp, h));
                            return Ok(());
                        }
                        tower.norm(gpu, cb, tb.tmp, cn, None, tb.xn, h, t, eps, f32::MAX, 1.0, true, sg)?;
                        if at_sub(7) {
                            tap = Some((tb.xn, h));
                            return Ok(());
                        }
                        tower.matmul(gpu, cb, &Lin { w: ew, clip: ec }, None, whole(tb.xn), whole(tb.tmp), h, h, t, sg)?;
                        tower.run(gpu, cb, format!("aadd_{n}"), || akn::add(n, sg), &[whole(tb.tmp), whole(cur), whole(other)], n.div_ceil(256))?;
                        std::mem::swap(&mut cur, &mut other);
                        if at_sub(3) {
                            return Ok(());
                        }
                    }
                }
                let no = tower.layers[l].norm_out;
                tower.norm(gpu, cb, cur, no, None, other, h, t, eps, gc, 1.0, false, sg)?;
                std::mem::swap(&mut cur, &mut other);
            }
            if stop == Some(cfg.num_layers) && sub.is_none() {
                return Ok(());
            }
            let out = Lin { w: tower.out_w, clip: None };
            let ob = tower.out_b;
            let od = cfg.output_proj_dims;
            tower.matmul(gpu, cb, &out, Some(ob), whole(cur), whole(tb.proj), h, od, t, sg)?;
            // The embedder's norm (no weight); its projection is applied block by block.
            tower.run(
                gpu,
                cb,
                format!("aembnorm_{od}"),
                || vkn::rows_rmsnorm(od as u32, eps, false, false, sg),
                &[whole(tb.proj), whole(tb.normed)],
                t as u32,
            )
        };
        let recorded = record();
        gpu.end(cb)?;
        let run = recorded.and_then(|_| gpu.submit_wait(cb));
        gpu.free(cb);
        run?;
        if let Some((pool, names)) = tower.prof.as_ref() {
            let n = names.len().min(1023) + 1;
            let mut t = vec![0u64; n];
            unsafe { gpu.device.get_query_pool_results(*pool, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }
                .map_err(|e| HerbertError::Backend(format!("get_query_pool_results: {e}")))?;
            let mut by: HashMap<String, (f64, usize)> = HashMap::new();
            for (i, name) in names.iter().take(n - 1).enumerate() {
                let e = by.entry(name.clone()).or_default();
                e.0 += gpu.stamp_seconds(t[i], t[i + 1]);
                e.1 += 1;
            }
            let total: f64 = by.values().map(|v| v.0).sum();
            let mut rows_: Vec<_> = by.into_iter().collect();
            rows_.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
            eprintln!("[profile audio] {} dispatches, {frames} frames, GPU {:.2} ms", names.len(), total * 1e3);
            for (k, (s, c)) in rows_.iter().take(14) {
                eprintln!("[profile audio] {:8.2} ms {:5.1} %  ×{c:<4} {:8.1} µs each  {k}", s * 1e3, 100.0 * s / total, s * 1e6 / *c as f64);
            }
        }
        // `HERBERT_VK_AUDIO_STOP=n`: stop before layer n (0: after the subsampling) and dump the state as f32.
        if let (Some(_), Some(path)) = (stop, std::env::var_os("HERBERT_VK_FEATS")) {
            let (dump, width) = tap.unwrap_or((cur, h));
            let bytes = arena.download(gpu, dump, 0, t * width * 2)?;
            let f: Vec<f32> = bytes.chunks_exact(2).map(|b| half_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect();
            std::fs::write(path, crate::core::bf16::as_bytes(&f))?;
        }
        tower.tokens = t;
        Ok(t)
    }

    /// Rows `start .. start + n` of the encoded recording, projected into the language model's `hidden`, in `image` (rows
    /// `0..n`).
    pub(super) fn project(&mut self, gpu: &Gpu, sg: u32, hidden: usize, image: Buffer, start: usize, n: usize) -> Result<()> {
        let tower = self;
        if start + n > tower.tokens || n > IMAGE_ROWS {
            return Err(HerbertError::Backend(format!("audio rows {start}..{} of {} (at most {IMAGE_ROWS} at once)", start + n, tower.tokens)));
        }
        let od = tower.cfg.output_proj_dims;
        let tb = *tower.bufs.as_ref().expect("bufs");
        let x = part(tb.normed, n * od, start * od);
        let y = part(image, n * hidden, 0);
        let ep = Lin { w: tower.embed_proj, clip: None };
        let cb = gpu.begin(true)?;
        let recorded = tower.matmul(gpu, cb, &ep, None, x, y, od, hidden, n, sg);
        gpu.end(cb)?;
        let run = recorded.and_then(|_| gpu.submit_wait(cb));
        gpu.free(cb);
        run
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vk::engine::Options;

    /// The soft tokens of the whole tower with each attention (`audio.attn=0` the rows, 1 the SIMT tiles, 2 the tensor cores) on a
    /// synthetic recording of 10.3 s (a partial last tile): the tiles give the rows' bits. The tensor cores' attention is within
    /// an output rounding of the rows' (`gemma_audio_kernels`' test), but the tower amplifies such a rounding on some tokens (on
    /// this recording, one 16-bit Q and P gave 0.9958 at worst, the two halves, four times closer at the kernel, 0.9755: the
    /// worst token is chance), so the mean cosine per token is asserted and the worst one reported. Needs a device and a Gemma-4
    /// checkpoint with an audio tower: `HERBERT_VK_TEST_MODEL=dir [HERBERT_VK_TEST_DEVICE=d] cargo test --release
    /// audio_tower_attention -- --nocapture`; fails without it, unless `HERBERT_VK_TEST_NO_MODEL=1` says to skip it.
    #[test]
    fn audio_tower_attention_tiles_match_the_rows() {
        let Ok(model) = std::env::var("HERBERT_VK_TEST_MODEL") else {
            assert!(std::env::var_os("HERBERT_VK_TEST_NO_MODEL").is_some(), "HERBERT_VK_TEST_MODEL unset (HERBERT_VK_TEST_NO_MODEL=1 skips this test)");
            eprintln!("SKIPPED audio_tower_attention_tiles_match_the_rows: HERBERT_VK_TEST_NO_MODEL set");
            return;
        };
        let wave: Vec<f32> = (0..165_000)
            .map(|i| {
                let s = i as f32 / 16_000.0;
                let env = 0.5 + 0.5 * (std::f32::consts::TAU * 3.1 * s).sin();
                let f = 180.0 + 90.0 * (std::f32::consts::TAU * 0.7 * s).sin();
                let n = ((i as u32).wrapping_mul(2_654_435_761) >> 16) as f32 / 65_536.0 - 0.5;
                0.3 * env * (std::f32::consts::TAU * f * s).sin() + 0.2 * env * (std::f32::consts::TAU * 2.3 * f * s).sin() + 0.02 * n
            })
            .collect();
        let frames = (wave.len() + 160 - 321) / 160 + 1;
        let soft = |mode: u32| -> (Vec<f32>, AudioAttn, usize) {
            let o = Options {
                device: std::env::var("HERBERT_VK_TEST_DEVICE").ok(),
                subgroup: None,
                capacity: 1024,
                dump_spv: None,
                tune: vec![format!("audio.attn={mode}")],
                profile: false,
                logits: true,
                q4_cache: Some(std::path::PathBuf::new()),
                gemm_cache: None,
            };
            let mut e = GemmaEngine::load(Path::new(&model), &o).expect("load");
            let t = e.encode_audio_wave(&wave, frames).expect("encode");
            let cfg = e.net.c.audio.clone().expect("an audio tower");
            let hd = (cfg.hidden_size / cfg.num_heads) as u32;
            let attn = AudioAttn::choose(&e.net.tuning, &e.gpu, hd, (cfg.context_left - 1) as u32, e.net.sg);
            let mut out = Vec::new();
            for s in (0..t).step_by(IMAGE_ROWS) {
                let n = IMAGE_ROWS.min(t - s);
                e.audio_rows_to_image(s, n).expect("project");
                out.extend(e.image_rows_f32(n).expect("rows"));
            }
            (out, attn, t)
        };
        let (rows, a0, t) = soft(0);
        assert_eq!(a0, AudioAttn::Rows);
        assert!(t > 16 && t % 16 != 0, "{t} soft tokens");
        let hidden = rows.len() / t;
        for mode in [1, 2, 3] {
            let (got, attn, _) = soft(mode);
            assert_eq!(got.len(), rows.len());
            let (mut worst, mut at, mut sum, mut under) = (1f64, 0, 0f64, 0);
            for (i, (a, b)) in rows.chunks(hidden).zip(got.chunks(hidden)).enumerate() {
                let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
                let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum();
                let nb: f64 = b.iter().map(|&x| (x as f64).powi(2)).sum();
                let c = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
                if c < worst {
                    (worst, at) = (c, i);
                }
                under += (c < 0.999) as usize;
                sum += c;
            }
            let same = rows == got;
            let mean = sum / t as f64;
            eprintln!("{t} tokens, audio.attn={mode} ({}): bit for bit {same}, cosine per token {mean:.7} on average, {worst:.7} at worst (token {at}), {under} tokens under 0.999", attn.name());
            match attn {
                AudioAttn::Tiles(_) => assert!(same, "the tiles differ from the rows"),
                AudioAttn::Tc { .. } => assert!(mean > 0.999, "the tensor cores: mean cosine {mean}"),
                AudioAttn::Rows => panic!("audio.attn={mode} took the rows"),
            }
        }
    }
}
