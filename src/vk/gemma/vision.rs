//! The Gemma-4 vision tower on the device: the patches of one image through
//! 16 bidirectional layers at once, pooled 3 × 3, normalized and projected
//! into the language model's space, left in the engine's image buffer.
//!
//! The processor pads every image to 2520 patches and masks the padding; here
//! only the real patches exist — the attention and the pooling see exactly
//! what the masked reference sees.
//!
//! 12B (`gemma4_unified_vision`) has no tower: its encoder-free embedder ([`Unified`]) takes each 48 × 48 patch (the 3 × 3
//! groups of 16-pixel patches merged, one soft token each, values in `[0, 1]`) through a LayerNorm, a linear with bias, a
//! LayerNorm, the factorized positions and a LayerNorm, then the same embedder (herbert-cuda-q4's reading); its soft tokens
//! are fed the same way.

use super::*;
use crate::vk::gemma_vision_kernels as vkn;
use crate::vk::prefill as pf;

/// Rows of the patch buffers and of the soft-token buffers, rounded up to a
/// row tile of the GEMM (which clamps its loads to them).
const PATCH_ROWS_UP: usize = (IMAGE_ROWS * 9).div_ceil(64) * 64;
const IMAGE_ROWS_UP: usize = IMAGE_ROWS.div_ceil(64) * 64;

struct VLayer {
    input_ln: Buffer,
    post_attn_ln: Buffer,
    pre_ff_ln: Buffer,
    post_ff_ln: Buffer,
    q_norm: Buffer,
    k_norm: Buffer,
    /// `q, k, v, o, gate, up, down`: weight and its `[in_min, in_max, out_min, out_max]`.
    lin: [(Buffer, Option<Buffer>); 7],
}

#[derive(Clone, Copy)]
struct Bufs {
    patches: Buffer,
    positions: Buffer,
    ctab: Buffer,
    stab: Buffer,
    cos: Buffer,
    sin: Buffer,
    h: Buffer,
    xn: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn: Buffer,
    o_out: Buffer,
    gate: Buffer,
    up: Buffer,
    hh: Buffer,
    mlp: Buffer,
    scores: Buffer,
    pooled: Buffer,
    pooled_n: Buffer,
    /// The clamped copy of a projection's input (clipped linears through the GEMM).
    xc: Buffer,
    /// The state words of the GEMMs: the rows of the patches, the rows of the soft tokens.
    st_rows: Buffer,
    st_soft: Buffer,
}

use crate::chat::image::{DEVICE_MAX_H as DEV_MAX_H, DEVICE_MAX_T as DEV_MAX_TW, DEVICE_MAX_W as DEV_MAX_W};

#[derive(Clone, Copy)]
struct DevBufs {
    rgb: Buffer,
    mid: Buffer,
    xmin: Buffer,
    xlen: Buffer,
    xk: Buffer,
    ymin: Buffer,
    ylen: Buffer,
    yk: Buffer,
    lut: Buffer,
    meta_h: Buffer,
    meta_v: Buffer,
}

impl DevBufs {
    /// The buffers of the on-device resize, `lut` the 16-bit value of each 8-bit pixel value.
    fn new(gpu: &Gpu, arena: &mut Arena, lut: &[u16]) -> Result<DevBufs> {
        let mut b = |bytes: usize| arena.alloc(gpu, bytes as u64, Place::Device);
        let taps = crate::vk::gemma_rows_kernels::RESIZE_TAPS as usize;
        let d = DevBufs {
            rgb: b(DEV_MAX_H * DEV_MAX_W * 3)?,
            mid: b(DEV_MAX_H * DEV_MAX_TW * 3 * 2)?,
            xmin: b(DEV_MAX_TW * 4)?,
            xlen: b(DEV_MAX_TW * 4)?,
            xk: b(DEV_MAX_TW * taps * 4)?,
            ymin: b(DEV_MAX_TW * 4)?,
            ylen: b(DEV_MAX_TW * 4)?,
            yk: b(DEV_MAX_TW * taps * 4)?,
            lut: b(256 * 2)?,
            meta_h: b(16)?,
            meta_v: b(16)?,
        };
        arena.upload(gpu, d.lut, 0, crate::core::bf16::as_bytes(lut))?;
        Ok(d)
    }

    /// The image's own bytes and the resize's tables, for `rows` patches on a `grid_w`-wide grid.
    fn upload(&self, gpu: &Gpu, arena: &mut Arena, img: &crate::chat::image::DeviceImage, grid_w: usize, rows: usize) -> Result<()> {
        let d = self;
        let taps = crate::vk::gemma_rows_kernels::RESIZE_TAPS as usize;
        let (xmin, xlen, xk) = crate::chat::image::device_taps(img.w, img.tw, taps).ok_or_else(|| HerbertError::Backend("a resize tap list too long for the device".into()))?;
        let (ymin, ylen, yk) = crate::chat::image::device_taps(img.h, img.th, taps).ok_or_else(|| HerbertError::Backend("a resize tap list too long for the device".into()))?;
        let mut bytes = img.rgb.clone();
        bytes.resize(bytes.len().div_ceil(4) * 4, 0);
        arena.upload(gpu, d.rgb, 0, &bytes)?;
        for (buf, v) in [(d.xmin, &xmin), (d.xlen, &xlen), (d.xk, &xk), (d.ymin, &ymin), (d.ylen, &ylen), (d.yk, &yk)] {
            arena.upload(gpu, buf, 0, crate::core::bf16::as_bytes(v))?;
        }
        arena.upload(gpu, d.meta_h, 0, &[img.h as u32, img.w as u32, img.tw as u32].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())?;
        arena.upload(gpu, d.meta_v, 0, &[img.tw as u32, grid_w as u32, rows as u32].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())?;
        Ok(())
    }
}

/// Positions the device's RoPE gather tables hold (a larger grid takes the host loop).
const ROPE_POSITIONS: usize = 1024;

pub(super) struct Tower {
    cfg: VisionConfig,
    layers: Vec<VLayer>,
    input_proj: Buffer,
    pos_table: Buffer,
    embed_proj: Buffer,
    /// `standardize`: `std_bias`, `std_scale` (16-bit, `hidden` each).
    std: Option<(Buffer, Buffer)>,
    list: Vec<Pipeline>,
    by_key: HashMap<String, usize>,
    bufs: Option<Bufs>,
    /// Rows of the patch buffers at the last encode (a matmul over any other row count is over the soft tokens).
    patch_rows: usize,
    /// The buffers of the on-device resize (made at the first device image).
    dev: Option<DevBufs>,
    /// `HERBERT_VK_PROFILE=1`: a GPU timestamp after every dispatch of an encode, a table per kernel after it.
    prof: Option<(vk::QueryPool, Vec<String>)>,
    /// The Q4_0 copies of the linears (`weights.q4tower` bit 2), by their f16 buffer, the activations' scratch, and the
    /// prefill's subgroup size (the Q4 GEMM's).
    q4: HashMap<vk::Buffer, (Buffer, u64)>,
    s8: Option<(Buffer, Buffer)>,
    pf_sg: u32,
}

impl Tower {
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
    fn matmul(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, tuning: &Tuning, w: Buffer, clip: Option<Buffer>, x: Buffer, y: Buffer, k: usize, n: usize, rows: usize, sg: u32) -> Result<()> {
        let b = *self.bufs.as_ref().expect("bufs");
        if tuning.prefill_block > 1 && n % 64 == 0 && k % 64 == 0 {
            // GEMM: the clipped linears clamp their input into a copy and their output in place.
            let patches = rows == self.patch_rows;
            let q4 = match (self.q4.get(&w.buf), self.s8, batch::Q4Gemm::new(tuning, gpu, self.pf_sg, k as u32, n as u32, rows as u32)) {
                (Some(&q), Some(s), Some(p)) => Some((q, s, p)),
                _ => None,
            };
            let (st, held) = if patches { (b.st_rows, PATCH_ROWS_UP) } else { (b.st_soft, IMAGE_ROWS_UP) };
            let input = if let Some(c) = clip {
                // Over every row the buffer holds, so one kernel serves every image shape (the rows past the image are never read).
                let total = (held * k) as u32;
                self.run(gpu, cb, format!("vclampi_{total}"), || vkn::clamp_copy(total, 0, sg), &[whole(x), whole(b.xc), whole(c)], total.div_ceil(256))?;
                b.xc
            } else {
                x
            };
            if let Some(((qb, so), (xq, xs), p)) = q4 {
                let m = rows as u32;
                self.run(gpu, cb, format!("v{}", p.quant_key()), || p.quant(), &[whole(input), whole(xq), whole(xs)], m)?;
                let ranges = [whole(st), Range::part(qb, 0, so), whole(xq), whole(y), whole(xs), Range::part(qb, so, qb.size - so)];
                self.run(gpu, cb, format!("v{}", p.gemm_key()), || p.gemm(), &ranges, p.groups(m))?;
                if let Some(c) = clip {
                    let total = (held * n) as u32;
                    self.run(gpu, cb, format!("vclampo_{total}"), || vkn::clamp_copy(total, 1, sg), &[whole(y), whole(y), whole(c)], total.div_ceil(256))?;
                }
                return Ok(());
            }
            let coop = tuning.gemm >= 1;
            let tile = tuning.coop_for(k as u32, n as u32);
            let (kd, nn, m) = (k as u32, n as u32, rows as u32);
            let (key, groups) = if coop { (format!("vgc_{kd}x{nn}_{held}"), pf::gemm_coop_groups(m, nn, tile)) } else { (format!("vgs_{kd}x{nn}"), pf::gemm_simt_groups(m, nn)) };
            let mut ranges = vec![whole(st), whole(w), whole(input), whole(y)];
            if coop && tile.stage > 0 {
                ranges.extend([whole(input), whole(w)]);
            }
            let t = tuning.clone();
            self.run(
                gpu,
                cb,
                key,
                || {
                    if coop {
                        pf::gemm_coop(kd, nn, Out::Bf16, t.gemm_wave, tile, held as u32, crate::spv::COOP_HALF, t.gemm_mfirst != 0)
                    } else if t.simt == 3 {
                        pf::gemm_simt3(kd, nn, Out::Bf16, sg, t.simt_k, t.simt_r != 0, t.gemm_mfirst != 0, false)
                    } else {
                        pf::gemm_simt(kd, nn, Out::Bf16, sg, t.simt == 2, t.gemm_mfirst != 0)
                    }
                },
                &ranges,
                groups,
            )?;
            if let Some(c) = clip {
                let total = (held * n) as u32;
                self.run(gpu, cb, format!("vclampo_{total}"), || vkn::clamp_copy(total, 1, sg), &[whole(y), whole(y), whole(c)], total.div_ceil(256))?;
            }
            return Ok(());
        }
        let g = (128 / sg).max(1);
        let slots = n.div_ceil(4) * rows;
        let mut ranges = vec![whole(w), whole(x), whole(y)];
        if let Some(c) = clip {
            ranges.push(whole(c));
        }
        self.run(
            gpu,
            cb,
            format!("vmm_{k}x{n}_{rows}_{}", clip.is_some()),
            || vkn::rows_matmul(k as u32, n as u32, rows as u32, clip.is_some(), sg),
            &ranges,
            (slots as u32).div_ceil(g),
        )
    }
}

impl GemmaEngine {
    pub fn has_vision(&self) -> bool {
        self.net.c.vision.is_some()
    }

    fn ensure_tower(&mut self) -> Result<()> {
        if self.tower.is_some() || self.unified.is_some() {
            return Ok(());
        }
        let cfg = self.net.c.vision.clone().ok_or_else(|| HerbertError::Config("this checkpoint has no vision tower".into()))?;
        if cfg.unified {
            self.unified = Some(Unified::load(&self.gpu, &mut self.arena, &self.ck, cfg, self.net.c.hidden_size, self.net.pf_sg)?);
        } else {
            self.tower = Some(Tower::load(&self.gpu, &mut self.arena, &self.ck, cfg, self.net.c.hidden_size, &self.net.tuning, self.net.pf_sg)?);
        }
        Ok(())
    }

    /// The soft tokens of one image as `chat::image::prepare_for` made it for this checkpoint (the tower's patches, or 12B's
    /// merged ones for its encoder-free embedder; on the host or left to the device): the features in the image buffer, the
    /// count of soft tokens back.
    pub fn encode_prepared(&mut self, p: &crate::chat::image::Prepared) -> Result<usize> {
        if !p.merged {
            return match &p.device {
                Some(d) => self.encode_image_device(d, p.grid_w, p.grid_h),
                None => self.encode_image(&p.patches, p.grid_w, p.grid_h),
            };
        }
        self.ensure_tower()?;
        let u = self.unified.as_mut().ok_or_else(|| HerbertError::Backend("merged patches for a checkpoint with a vision tower".into()))?;
        let patches = if p.device.is_some() { None } else { Some(&p.patches[..]) };
        u.encode(&self.gpu, &mut self.arena, self.net.sg, self.net.c.hidden_size, self.net.image, &self.net.tuning, patches, p.device.as_ref(), p.grid_w, p.grid_h)
    }

    /// The soft tokens of one image: `patches` `[rows][3·patch²]` bf16 (already
    /// `2·(p − ½)`), `positions` the `(x, y)` of each patch on a `grid_w ×
    /// grid_h` grid in row-major order. The features land in the image
    /// buffer; the count of soft tokens comes back.
    pub fn encode_image(&mut self, patches: &[Bf16], grid_w: usize, grid_h: usize) -> Result<usize> {
        self.encode_image_with(Some(patches), None, grid_w, grid_h)
    }

    /// [`Self::encode_image`] of an image the device resizes and cuts (Pillow's 8-bit bicubic, exactly; `chat::image::prepare_device`
    /// keeps the images that do not fit on the host).
    pub fn encode_image_device(&mut self, img: &crate::chat::image::DeviceImage, grid_w: usize, grid_h: usize) -> Result<usize> {
        self.encode_image_with(None, Some(img), grid_w, grid_h)
    }

    fn encode_image_with(&mut self, patches: Option<&[Bf16]>, device: Option<&crate::chat::image::DeviceImage>, grid_w: usize, grid_h: usize) -> Result<usize> {
        self.ensure_tower()?;
        let tower = self.tower.as_mut().ok_or_else(|| HerbertError::Backend("this checkpoint's images go through `encode_prepared` (merged patches)".into()))?;
        tower.encode(&self.gpu, &mut self.arena, self.net.sg, self.net.c.hidden_size, self.net.image, &self.net.tuning, patches, device, grid_w, grid_h)
    }
}

impl Tower {
    /// The tower of `cfg` on the device, its embedder projecting into the language model's `hidden` (Gemma 4's engine, and
    /// EmbeddingGemma 2's encoder).
    pub(super) fn load(gpu: &Gpu, arena: &mut Arena, ck: &GemmaCheckpoint, cfg: VisionConfig, hidden: usize, tuning: &Tuning, pf_sg: u32) -> Result<Tower> {
        if cfg.unified {
            return Err(HerbertError::Config("an encoder-free vision embedder has no tower".into()));
        }
        let (h, inter) = (cfg.hidden_size, cfg.intermediate_size);
        let qw = cfg.num_heads * cfg.head_dim;
        let kw = cfg.num_kv_heads * cfg.head_dim;
        let up = |arena: &mut Arena, name: &str, len: usize| -> Result<Buffer> { arena.alloc_with(gpu, &ck.bytes_full(name, len)?, Place::Device) };
        let input_proj = up(arena, "model.vision_tower.patch_embedder.input_proj.weight", h * 3 * cfg.patch_size * cfg.patch_size)?;
        let pos_table = up(arena, "model.vision_tower.patch_embedder.position_embedding_table", 2 * cfg.position_embedding_size * h)?;
        let embed_proj = up(arena, "model.embed_vision.embedding_projection.weight", hidden * h)?;
        // `standardize` (26B-A4B): the pooled soft tokens `(x · √hidden − std_bias) · std_scale` (`pool_std`).
        let std = if cfg.standardize { Some((up(arena, "model.vision_tower.std_bias", h)?, up(arena, "model.vision_tower.std_scale", h)?)) } else { None };
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let p = format!("model.vision_tower.encoder.layers.{l}.");
            let linear = |arena: &mut Arena, name: &str, rows: usize, cols: usize| -> Result<(Buffer, Option<Buffer>)> {
                let w = up(arena, &format!("{p}{name}.linear.weight"), rows * cols)?;
                if !cfg.clipped_linears {
                    return Ok((w, None));
                }
                let mut four = Vec::with_capacity(8);
                for s in ["input_min", "input_max", "output_min", "output_max"] {
                    four.extend_from_slice(&ck.bytes_full(&format!("{p}{name}.{s}"), 1)?);
                }
                Ok((w, Some(arena.alloc_with(gpu, &four, Place::Device)?)))
            };
            let lin = [
                linear(arena, "self_attn.q_proj", qw, h)?,
                linear(arena, "self_attn.k_proj", kw, h)?,
                linear(arena, "self_attn.v_proj", kw, h)?,
                linear(arena, "self_attn.o_proj", h, qw)?,
                linear(arena, "mlp.gate_proj", inter, h)?,
                linear(arena, "mlp.up_proj", inter, h)?,
                linear(arena, "mlp.down_proj", h, inter)?,
            ];
            layers.push(VLayer {
                input_ln: up(arena, &format!("{p}input_layernorm.weight"), h)?,
                post_attn_ln: up(arena, &format!("{p}post_attention_layernorm.weight"), h)?,
                pre_ff_ln: up(arena, &format!("{p}pre_feedforward_layernorm.weight"), h)?,
                post_ff_ln: up(arena, &format!("{p}post_feedforward_layernorm.weight"), h)?,
                q_norm: up(arena, &format!("{p}self_attn.q_norm.weight"), cfg.head_dim)?,
                k_norm: up(arena, &format!("{p}self_attn.k_norm.weight"), cfg.head_dim)?,
                lin,
            });
        }
        // The linears in Q4_0 (`weights.q4tower` bit 2): the vision tower's are not on a 4-bit grid, the quantiser's error is real.
        let mut q4 = HashMap::new();
        let mut s8 = None;
        if tuning.weights_q4_tower & 2 != 0 && gpu.int8_mm() {
            let t0 = Instant::now();
            let mut ss = (0f64, 0f64);
            let names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"];
            let shapes = [(qw, h), (kw, h), (kw, h), (h, qw), (inter, h), (inter, h), (h, inter)];
            for (l, layer) in layers.iter().enumerate() {
                for i in 0..7 {
                    let (n, kk) = shapes[i];
                    let raw = ck.bytes_raw_full(&format!("model.vision_tower.encoder.layers.{l}.{}.linear.weight", names[i]), n * kk)?;
                    tower_q4(arena, gpu, &mut q4, layer.lin[i].0, raw, n, kk, &mut ss)?;
                }
            }
            s8 = Some(batch::q4_scratch(arena, gpu, PATCH_ROWS_UP, h.max(inter).max(qw))?);
            eprintln!("[q4] vision: {} Q4_0 matrices in {:.1} s, relative RMS error {:.2e}", q4.len(), t0.elapsed().as_secs_f64(), (ss.1 / ss.0.max(f64::MIN_POSITIVE)).sqrt());
        }
        Ok(Tower { cfg, layers, input_proj, pos_table, embed_proj, std, list: Vec::new(), by_key: HashMap::new(), bufs: None, patch_rows: 0, dev: None, prof: None, q4, s8, pf_sg })
    }

    /// [`GemmaEngine::encode_image`]'s work: the features of the image into `image` (`[soft][hidden]`), the count of soft tokens.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode(&mut self, gpu: &Gpu, arena: &mut Arena, sg: u32, hidden: usize, image: Buffer, tuning: &Tuning, patches: Option<&[Bf16]>, device: Option<&crate::chat::image::DeviceImage>, grid_w: usize, grid_h: usize) -> Result<usize> {
        let tuning = tuning.clone();
        let tower = self;
        let cfg = tower.cfg.clone();
        let (h, inter, heads, hd) = (cfg.hidden_size, cfg.intermediate_size, cfg.num_heads, cfg.head_dim);
        let k = cfg.pooling_kernel_size;
        let rows = grid_w * grid_h;
        let pix = 3 * cfg.patch_size * cfg.patch_size;
        if patches.is_some_and(|p| p.len() != rows * pix) || grid_w % k != 0 || grid_h % k != 0 {
            return Err(HerbertError::Backend(format!("image of {grid_w}×{grid_h} patches does not fit the {k}×{k} pooling")));
        }
        let soft = rows / (k * k);
        if soft > IMAGE_ROWS {
            return Err(HerbertError::Backend(format!("{soft} soft tokens: at most {IMAGE_ROWS} per image")));
        }
        let max_rows = IMAGE_ROWS * k * k;
        let max_rows = max_rows.div_ceil(64) * 64;
        let soft_up = IMAGE_ROWS_UP;
        if tower.bufs.is_none() {
            let mut b = |n: usize, bytes: usize| arena.alloc(gpu, (n * bytes) as u64, Place::Device);
            let wide = cfg.num_heads * cfg.head_dim;
            tower.bufs = Some(Bufs {
                patches: b(max_rows * pix, 2)?,
                positions: b(max_rows * 2, 4)?,
                ctab: b(ROPE_POSITIONS * 32, 2)?,
                stab: b(ROPE_POSITIONS * 32, 2)?,
                cos: b(max_rows * hd / 2, 2)?,
                sin: b(max_rows * hd / 2, 2)?,
                h: b(max_rows * h, 2)?,
                xn: b(max_rows * h, 2)?,
                q: b(max_rows * wide, 2)?,
                k: b(max_rows * wide, 2)?,
                v: b(max_rows * wide, 2)?,
                attn: b(max_rows * wide, 2)?,
                o_out: b(max_rows * h, 2)?,
                gate: b(max_rows * inter, 2)?,
                up: b(max_rows * inter, 2)?,
                hh: b(max_rows * inter, 2)?,
                mlp: b(max_rows * h, 2)?,
                scores: b(max_rows * heads * max_rows, 4)?,
                pooled: b(soft_up * h, 2)?,
                pooled_n: b(soft_up * h, 2)?,
                xc: b(max_rows * h.max(inter).max(wide), 2)?,
                st_rows: b(8, 4)?,
                st_soft: b(4, 4)?,
            });
        }
        let tb = *tower.bufs.as_ref().expect("bufs");
        // Host side: positions and the RoPE tables of every patch.
        let mut positions = Vec::with_capacity(max_rows * 2);
        for y in 0..grid_h {
            for x in 0..grid_w {
                positions.extend_from_slice(&[x as u32, y as u32]);
            }
        }
        // The rows past the image take position (0, 0): `vpos` runs over all the rows of the buffer, one kernel for every grid shape.
        positions.resize(max_rows * 2, 0);
        let t_rope = std::time::Instant::now();
        let spatial = hd / 2;
        let inv: Vec<f32> = (0..spatial / 2).map(|i| (1.0 / cfg.rope_theta.powf(2.0 * i as f64 / spatial as f64)) as f32).collect();
        // The tables are made on the device from the positions and the frequencies, unless `HERBERT_VISION_CPU_ROPE` is set.
        let max_pos = positions.iter().copied().max().unwrap_or(0) as usize;
        let cpu_rope = std::env::var_os("HERBERT_VISION_CPU_ROPE").is_some() || max_pos >= ROPE_POSITIONS || inv.len() > 32;
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        if cpu_rope {
            cos.reserve(rows * hd / 2);
            sin.reserve(rows * hd / 2);
            for p in positions.chunks(2) {
                for dim in 0..2 {
                    for &f in &inv {
                        let a = p[dim] as f32 * f;
                        cos.push(f32_to_half(a.cos()));
                        sin.push(f32_to_half(a.sin()));
                    }
                }
            }
        }
        if std::env::var_os("HERBERT_VK_TIMES").is_some() {
            eprintln!("[vision] rope tables {:.3} ms ({} rows)", t_rope.elapsed().as_secs_f64() * 1e3, rows);
        }
        tower.patch_rows = rows;
        arena.upload(gpu, tb.st_rows, 0, &[0u32, 0, 0, rows as u32].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())?;
        arena.upload(gpu, tb.st_soft, 0, &[0u32, 0, 0, soft as u32].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())?;
        if let Some(patches) = patches {
            arena.upload(gpu, tb.patches, 0, crate::core::bf16::as_bytes(patches))?;
        }
        // The image's own bytes and the resize's tables, for the two kernels that make the patches on the device.
        let mut dev: Option<(DevBufs, usize, usize, usize, usize)> = None;
        if let Some(img) = device {
            let d = match tower.dev {
                Some(d) => d,
                None => {
                    let d = DevBufs::new(gpu, arena, &crate::chat::image::pixel_lut())?;
                    tower.dev = Some(d);
                    d
                }
            };
            d.upload(gpu, arena, img, grid_w, rows)?;
            dev = Some((d, img.h, img.tw, rows, cfg.patch_size));
        }
        arena.upload(gpu, tb.positions, 0, crate::core::bf16::as_bytes(&positions))?;
        if cpu_rope {
            arena.upload(gpu, tb.cos, 0, crate::core::bf16::as_bytes(&cos))?;
            arena.upload(gpu, tb.sin, 0, crate::core::bf16::as_bytes(&sin))?;
        } else {
            // `[position][frequency]`, the host loop's values.
            let (mut ct, mut st) = (Vec::with_capacity((max_pos + 1) * inv.len()), Vec::with_capacity((max_pos + 1) * inv.len()));
            for p in 0..=max_pos {
                for &f in &inv {
                    let a = p as u32 as f32 * f;
                    ct.push(f32_to_half(a.cos()));
                    st.push(f32_to_half(a.sin()));
                }
            }
            arena.upload(gpu, tb.ctab, 0, crate::core::bf16::as_bytes(&ct))?;
            arena.upload(gpu, tb.stab, 0, crate::core::bf16::as_bytes(&st))?;
        }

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
        let eps = cfg.rms_norm_eps;
        let mut record = || -> Result<()> {
            if !cpu_rope {
                let n_inv = inv.len() as u32;
                tower.run(
                    gpu,
                    cb,
                    format!("vrope_{max_rows}_{n_inv}"),
                    || vkn::rope_tables(max_rows as u32, n_inv, sg),
                    &[whole(tb.positions), whole(tb.ctab), whole(tb.stab), whole(tb.cos), whole(tb.sin)],
                    (max_rows as u32 * 2 * n_inv).div_ceil(256),
                )?;
            }
            if let Some((d, ih, tw, nrows, patch)) = dev {
                tower.run(
                    gpu,
                    cb,
                    "vimgh".into(),
                    || crate::vk::gemma_rows_kernels::image_resize_h(sg),
                    &[whole(d.meta_h), whole(d.rgb), whole(d.xmin), whole(d.xlen), whole(d.xk), whole(d.mid)],
                    ((ih * tw * 3) as u32).div_ceil(256),
                )?;
                tower.run(
                    gpu,
                    cb,
                    format!("vimgv_{patch}"),
                    || crate::vk::gemma_rows_kernels::image_resize_v_patchify(patch as u32, sg),
                    &[whole(d.meta_v), whole(d.mid), whole(d.ymin), whole(d.ylen), whole(d.yk), whole(d.lut), whole(tb.patches)],
                    ((nrows * patch * patch * 3) as u32).div_ceil(256),
                )?;
            }
            tower.matmul(gpu, cb, &tuning, tower.input_proj, None, tb.patches, tb.h, pix, h, rows, sg)?;
            let (pt, ts) = (tower.pos_table, cfg.position_embedding_size as u32);
            tower.run(
                gpu,
                cb,
                format!("vpos_{max_rows}"),
                || vkn::add_positions(max_rows as u32, h as u32, ts, sg),
                &[whole(tb.h), whole(tb.positions), whole(pt)],
                ((max_rows * h) as u32).div_ceil(256),
            )?;
            for l in 0..cfg.num_layers {
                let (input_ln, post_attn, pre_ff, post_ff, q_norm, k_norm) = {
                    let w = &tower.layers[l];
                    (w.input_ln, w.post_attn_ln, w.pre_ff_ln, w.post_ff_ln, w.q_norm, w.k_norm)
                };
                let lin = tower.layers[l].lin;
                let norm = |tower: &mut Tower, w: Buffer, x: Buffer, y: Buffer, add: bool| -> Result<()> {
                    tower.run(
                        gpu,
                        cb,
                        format!("vnorm_{h}_{add}"),
                        || vkn::rows_rmsnorm(h as u32, eps, true, add, sg),
                        &[whole(x), whole(w), whole(y)],
                        rows as u32,
                    )
                };
                norm(tower, input_ln, tb.h, tb.xn, false)?;
                for (i, dst) in [(0usize, tb.q), (1, tb.k), (2, tb.v)] {
                    let n = if i == 0 { heads * hd } else { cfg.num_kv_heads * hd };
                    tower.matmul(gpu, cb, &tuning, lin[i].0, lin[i].1, tb.xn, dst, h, n, rows, sg)?;
                }
                for (dst, w, rope) in [(tb.q, Some(q_norm), true), (tb.k, Some(k_norm), true), (tb.v, None, false)] {
                    let mut ranges = vec![whole(dst)];
                    if let Some(w) = w {
                        ranges.push(whole(w));
                    }
                    if rope {
                        ranges.push(whole(tb.cos));
                        ranges.push(whole(tb.sin));
                    }
                    tower.run(
                        gpu,
                        cb,
                        format!("vhn_{}_{}", w.is_some(), rope),
                        || vkn::vision_head_norm(heads as u32, hd as u32, eps, w.is_some(), rope, sg),
                        &ranges,
                        (rows * heads) as u32,
                    )?;
                }
                let use_tc = tuning.gemma_sdpa != 0
                    && sg == 32
                    && tuning.vision_tc != 0
                    && tuning.gemm >= 1
                    && heads == cfg.num_kv_heads
                    && crate::vk::gemma_fatc::shared_bytes(heads as u32, heads as u32, hd as u32, 32, 4, false, 1, false, 1, 16) <= gpu.props.limits.max_compute_shared_memory_size;
                if use_tc {
                    // The tensor-core attention of the text layers, over the tower's layout and with no mask.
                    let (qt, qreg) = (tuning.vision_qt.max(1), true);
                    tower.run(
                        gpu,
                        cb,
                        format!("vattntc_{heads}_{hd}_{qt}"),
                        || crate::vk::gemma_fatc::sdpa_tc(heads as u32, heads as u32, hd as u32, rows as u32, 0, sg, 32, qt, qreg, crate::spv::COOP_HALF, crate::spv::COOP_HALF, false, 1, false, false, false, false, true, 1, false, false, false, false, 0),
                        &[whole(tb.st_rows), whole(tb.q), whole(tb.k), whole(tb.v), whole(tb.attn)],
                        crate::vk::gemma_fatc::groups(heads as u32, heads as u32, rows as u32, qt, 1, 16),
                    )?;
                } else if vkn::attention_fast_fits(hd as u32, sg) {
                    tower.run(
                        gpu,
                        cb,
                        format!("vattnf_{rows}"),
                        || vkn::attention_flash(rows as u32, heads as u32, hd as u32, sg),
                        &[whole(tb.q), whole(tb.k), whole(tb.v), whole(tb.attn), whole(tb.k)],
                        (rows * heads) as u32,
                    )?;
                } else {
                    tower.run(
                        gpu,
                        cb,
                        format!("vattn_{rows}"),
                        || vkn::attention(rows as u32, heads as u32, hd as u32, sg),
                        &[whole(tb.q), whole(tb.k), whole(tb.v), whole(tb.scores), whole(tb.attn)],
                        (rows * heads) as u32,
                    )?;
                }
                tower.matmul(gpu, cb, &tuning, lin[3].0, lin[3].1, tb.attn, tb.o_out, heads * hd, h, rows, sg)?;
                norm(tower, post_attn, tb.o_out, tb.h, true)?;
                norm(tower, pre_ff, tb.h, tb.xn, false)?;
                tower.matmul(gpu, cb, &tuning, lin[4].0, lin[4].1, tb.xn, tb.gate, h, inter, rows, sg)?;
                tower.matmul(gpu, cb, &tuning, lin[5].0, lin[5].1, tb.xn, tb.up, h, inter, rows, sg)?;
                let n = (max_rows * inter) as u32;
                tower.run(gpu, cb, format!("vgelu_{n}"), || gk::gelu_mul(n, false, sg), &[whole(tb.gate), whole(tb.up), whole(tb.hh)], n.div_ceil(256))?;
                tower.matmul(gpu, cb, &tuning, lin[6].0, lin[6].1, tb.hh, tb.mlp, inter, h, rows, sg)?;
                norm(tower, post_ff, tb.mlp, tb.h, true)?;
            }
            // `√hidden` as the reference's 16-bit scalar; with `standardize` the f32 of the double (herbert-jit-q4's vision).
            let std = tower.std;
            let scale = if std.is_some() { (h as f64).sqrt() as f32 } else { half_to_f32(f32_to_half((h as f32).sqrt())) };
            let mut ranges = vec![whole(tb.h), whole(tb.pooled)];
            if let Some((sb, sc)) = std {
                ranges.extend([whole(sb), whole(sc)]);
            }
            tower.run(
                gpu,
                cb,
                format!("vpool_{grid_w}_{soft}{}", if std.is_some() { "_std" } else { "" }),
                || vkn::pool_std(grid_w as u32, (grid_w / k) as u32, soft as u32, k as u32, h as u32, scale, std.is_some(), sg),
                &ranges,
                ((soft * h) as u32).div_ceil(256),
            )?;
            // The embedder: a norm without weight, then the projection.
            tower.run(
                gpu,
                cb,
                format!("vembnorm_{h}"),
                || vkn::rows_rmsnorm(h as u32, eps, false, false, sg),
                &[whole(tb.pooled), whole(tb.pooled_n)],
                soft as u32,
            )?;
            let ep = tower.embed_proj;
            tower.matmul(gpu, cb, &tuning, ep, None, tb.pooled_n, image, h, hidden, soft, sg)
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
            eprintln!("[profile vision] {} dispatches, {rows} patches, GPU {:.2} ms", names.len(), total * 1e3);
            for (k, (s, c)) in rows_.iter().take(14) {
                eprintln!("[profile vision] {:8.2} ms {:5.1} %  ×{c:<4} {:8.1} µs each  {k}", s * 1e3, 100.0 * s / total, s * 1e6 / *c as f64);
            }
        }
        // `HERBERT_VK_FEATS=path`: the features as f32, to compare with a reference.
        if let Some(path) = std::env::var_os("HERBERT_VK_FEATS") {
            let bytes = arena.download(gpu, image, 0, soft * hidden * 2)?;
            let f: Vec<f32> = bytes.chunks_exact(2).map(|b| half_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect();
            std::fs::write(path, crate::core::bf16::as_bytes(&f))?;
        }
        Ok(soft)
    }
}

/// `nn.LayerNorm`'s default.
const LN_EPS: f32 = 1e-5;

/// 12B's encoder-free embedder (`Gemma4UnifiedVisionEmbedder`): per 48 × 48 patch, `LN₁ → dense (+ bias) → LN₂ → + positions →
/// LN₃`, then the embedder (a norm without weight, the projection into the language model's width). The linears are the
/// prefill's 16-bit GEMM (the dense's output f32, its bias added before the rounding), or the row kernels without prefill
/// blocks. Between the dense and the embedder's norm every value is rounded to bf16 as the module does, never to f16: the
/// dense's outputs on dark patches pass 10⁵ (108 032 on `puce.png`), beyond f16's 65 504. The weights are uploaded at the
/// first image.
pub(super) struct Unified {
    cfg: VisionConfig,
    ln1: (Buffer, Buffer),
    dense: Buffer,
    dense_b: Buffer,
    ln2: (Buffer, Buffer),
    pos: Buffer,
    ln3: (Buffer, Buffer),
    proj: Buffer,
    patches: Buffer,
    xn: Buffer,
    /// The dense's output in f32, without its bias.
    dense_out: Buffer,
    rows: Buffer,
    /// The GEMMs' state words (the rows in word 3), and `[grid_w]` for the positions.
    st: Buffer,
    meta: Buffer,
    dev: Option<DevBufs>,
    list: Vec<Pipeline>,
    by_key: HashMap<String, usize>,
    pf_sg: u32,
}

impl Unified {
    pub(super) fn destroy(&self, gpu: &Gpu) {
        for p in &self.list {
            p.destroy(gpu);
        }
    }

    fn load(gpu: &Gpu, arena: &mut Arena, ck: &GemmaCheckpoint, cfg: VisionConfig, lm_hidden: usize, pf_sg: u32) -> Result<Unified> {
        let d = cfg.hidden_size;
        let side = cfg.patch_size * cfg.pooling_kernel_size;
        let pix = 3 * side * side;
        if d % 256 != 0 || pix % 256 != 0 {
            return Err(HerbertError::Config(format!("an encoder-free embedder of {d} over patches of {pix} values: not served by this engine")));
        }
        let t0 = Instant::now();
        let up = |arena: &mut Arena, name: &str, len: usize| -> Result<Buffer> { arena.alloc_with(gpu, &ck.bytes_full(name, len)?, Place::Device) };
        let e = |name: &str| format!("model.vision_embedder.{name}");
        let ln1 = (up(arena, &e("patch_ln1.weight"), pix)?, up(arena, &e("patch_ln1.bias"), pix)?);
        let dense = up(arena, &e("patch_dense.weight"), d * pix)?;
        let dense_b = up(arena, &e("patch_dense.bias"), d)?;
        let ln2 = (up(arena, &e("patch_ln2.weight"), d)?, up(arena, &e("patch_ln2.bias"), d)?);
        let pos = up(arena, &e("pos_embedding"), cfg.mm_posemb_size * 2 * d)?;
        let ln3 = (up(arena, &e("pos_norm.weight"), d)?, up(arena, &e("pos_norm.bias"), d)?);
        let proj = up(arena, "model.embed_vision.embedding_projection.weight", lm_hidden * d)?;
        let weights = (pix * 3 + d * pix + d * 5 + cfg.mm_posemb_size * 2 * d + lm_hidden * d) * 2;
        let mut b = |bytes: usize| arena.alloc(gpu, bytes as u64, Place::Device);
        let r = IMAGE_ROWS_UP;
        let (patches, xn, dense_out, rows, st, meta) = (b(r * pix * 2)?, b(r * pix * 2)?, b(r * d * 4)?, b(r * d * 2)?, b(16)?, b(16)?);
        eprintln!(
            "[vision] encoder-free embedder: patches of {side}×{side}, width {d}; {:.0} MiB of weights, in {:.2} s",
            weights as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64()
        );
        Ok(Unified { cfg, ln1, dense, dense_b, ln2, pos, ln3, proj, patches, xn, dense_out, rows, st, meta, dev: None, list: Vec::new(), by_key: HashMap::new(), pf_sg })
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

    /// `y[rows][n] = x[rows][k]·wᵀ` through the prefill's GEMM (`out`: f32 or the 16-bit format), the rows from the state
    /// words; `false` when the GEMM does not serve it (no prefill blocks, or a shape off its tiles).
    #[allow(clippy::too_many_arguments)]
    fn gemm(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, tuning: &Tuning, w: Buffer, x: Buffer, y: Buffer, k: usize, n: usize, rows: usize, out: Out) -> Result<bool> {
        if tuning.prefill_block <= 1 || n % 64 != 0 || k % 64 != 0 {
            return Ok(false);
        }
        let (kd, nn, m, held) = (k as u32, n as u32, rows as u32, IMAGE_ROWS_UP as u32);
        let coop = tuning.gemm >= 1;
        let tile = tuning.coop_for(kd, nn);
        let o = if out == Out::F32 { "f32" } else { "h" };
        let (key, groups) = if coop { (format!("ugc_{kd}x{nn}_{o}"), pf::gemm_coop_groups(m, nn, tile)) } else { (format!("ugs_{kd}x{nn}_{o}"), pf::gemm_simt_groups(m, nn)) };
        let mut ranges = vec![whole(self.st), whole(w), whole(x), whole(y)];
        if coop && tile.stage > 0 {
            ranges.extend([whole(x), whole(w)]);
        }
        let (t, sg) = (tuning.clone(), self.pf_sg);
        self.run(
            gpu,
            cb,
            key,
            || {
                if coop {
                    pf::gemm_coop(kd, nn, out, t.gemm_wave, tile, held, crate::spv::COOP_HALF, t.gemm_mfirst != 0)
                } else if t.simt == 3 {
                    pf::gemm_simt3(kd, nn, out, sg, t.simt_k, t.simt_r != 0, t.gemm_mfirst != 0, false)
                } else {
                    pf::gemm_simt(kd, nn, out, sg, t.simt == 2, t.gemm_mfirst != 0)
                }
            },
            &ranges,
            groups,
        )?;
        Ok(true)
    }

    /// `patches` `[soft][3·side²]` in `[0, 1]` (or `device`, resized and cut on the device), on a `grid_w × grid_h` grid of
    /// merged patches in raster order; the soft tokens in `image` (`[soft][hidden]`), their count back.
    #[allow(clippy::too_many_arguments)]
    fn encode(&mut self, gpu: &Gpu, arena: &mut Arena, sg: u32, hidden: usize, image: Buffer, tuning: &Tuning, patches: Option<&[Bf16]>, device: Option<&crate::chat::image::DeviceImage>, grid_w: usize, grid_h: usize) -> Result<usize> {
        let d = self.cfg.hidden_size;
        let side = self.cfg.patch_size * self.cfg.pooling_kernel_size;
        let pix = 3 * side * side;
        let soft = grid_w * grid_h;
        if patches.is_some_and(|p| p.len() != soft * pix) || (patches.is_none() && device.is_none()) {
            return Err(HerbertError::Backend(format!("{grid_w}×{grid_h} patches of {side}×{side}: not the values given")));
        }
        if soft == 0 || soft > IMAGE_ROWS || grid_w > self.cfg.mm_posemb_size || grid_h > self.cfg.mm_posemb_size {
            return Err(HerbertError::Backend(format!("{soft} soft tokens: between 1 and {IMAGE_ROWS} per image")));
        }
        let t0 = Instant::now();
        arena.upload(gpu, self.st, 0, &[0u32, 0, 0, soft as u32].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())?;
        arena.upload(gpu, self.meta, 0, &(grid_w as u32).to_le_bytes())?;
        if let Some(p) = patches {
            arena.upload(gpu, self.patches, 0, crate::core::bf16::as_bytes(p))?;
        }
        let mut dev = None;
        if let Some(img) = device {
            let dv = match self.dev {
                Some(dv) => dv,
                None => {
                    let dv = DevBufs::new(gpu, arena, &crate::chat::image::pixel_lut_unit())?;
                    self.dev = Some(dv);
                    dv
                }
            };
            dv.upload(gpu, arena, img, grid_w, soft)?;
            dev = Some((dv, img.h, img.tw));
        }
        let tuning = tuning.clone();
        let (eps_rms, m) = (self.cfg.rms_norm_eps, soft as u32);
        let cb = gpu.begin(true)?;
        let mut record = || -> Result<()> {
            if let Some((dv, ih, tw)) = dev {
                self.run(
                    gpu,
                    cb,
                    "uimgh".into(),
                    || crate::vk::gemma_rows_kernels::image_resize_h(sg),
                    &[whole(dv.meta_h), whole(dv.rgb), whole(dv.xmin), whole(dv.xlen), whole(dv.xk), whole(dv.mid)],
                    ((ih * tw * 3) as u32).div_ceil(256),
                )?;
                self.run(
                    gpu,
                    cb,
                    format!("uimgv_{side}"),
                    || crate::vk::gemma_rows_kernels::image_resize_v_patchify(side as u32, sg),
                    &[whole(dv.meta_v), whole(dv.mid), whole(dv.ymin), whole(dv.ylen), whole(dv.yk), whole(dv.lut), whole(self.patches)],
                    ((soft * pix) as u32).div_ceil(256),
                )?;
            }
            let (p, xn, dout, rows) = (self.patches, self.xn, self.dense_out, self.rows);
            let (ln1, ln2, ln3, dense, dense_b, pos, proj, meta) = (self.ln1, self.ln2, self.ln3, self.dense, self.dense_b, self.pos, self.proj, self.meta);
            self.run(gpu, cb, format!("uln_{pix}"), || vkn::rows_layer_norm(pix as u32, LN_EPS, sg), &[whole(p), whole(ln1.0), whole(ln1.1), whole(xn)], m)?;
            if !self.gemm(gpu, cb, &tuning, dense, xn, dout, pix, d, soft, Out::F32)? {
                let g = (128 / sg).max(1);
                let slots = (d.div_ceil(4) * soft) as u32;
                self.run(
                    gpu,
                    cb,
                    format!("umm_{pix}x{d}_{soft}_f32"),
                    || vkn::rows_matmul_out(pix as u32, d as u32, soft as u32, false, false, true, sg),
                    &[whole(dense), whole(xn), whole(dout)],
                    slots.div_ceil(g),
                )?;
            }
            self.run(
                gpu,
                cb,
                format!("urows_{d}"),
                || vkn::unified_rows(d as u32, LN_EPS, eps_rms, sg),
                &[whole(meta), whole(dout), whole(dense_b), whole(ln2.0), whole(ln2.1), whole(pos), whole(ln3.0), whole(ln3.1), whole(rows)],
                m,
            )?;
            if !self.gemm(gpu, cb, &tuning, proj, rows, image, d, hidden, soft, Out::Bf16)? {
                let g = (128 / sg).max(1);
                let slots = (hidden.div_ceil(4) * soft) as u32;
                self.run(
                    gpu,
                    cb,
                    format!("umm_{d}x{hidden}_{soft}"),
                    || vkn::rows_matmul(d as u32, hidden as u32, soft as u32, false, sg),
                    &[whole(proj), whole(rows), whole(image)],
                    slots.div_ceil(g),
                )?;
            }
            Ok(())
        };
        let recorded = record();
        gpu.end(cb)?;
        let run = recorded.and_then(|_| gpu.submit_wait(cb));
        gpu.free(cb);
        run?;
        if std::env::var_os("HERBERT_VK_TIMES").is_some() {
            eprintln!("[vision] {grid_w}×{grid_h} patches of {side}×{side}, {soft} soft tokens: the embedder in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
        // `HERBERT_VK_FEATS=path`: the features as f32, to compare with a reference.
        if let Some(path) = std::env::var_os("HERBERT_VK_FEATS") {
            let bytes = arena.download(gpu, image, 0, soft * hidden * 2)?;
            let f: Vec<f32> = bytes.chunks_exact(2).map(|b| half_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect();
            std::fs::write(path, crate::core::bf16::as_bytes(&f))?;
        }
        Ok(soft)
    }
}
