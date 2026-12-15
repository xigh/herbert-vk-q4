//! The LFM3-VL vision tower (LFM3-VL-2B, `lfm3_vl_vision`) and its projector on the device, for the engine that serves
//! LFM3's text ([`super::engine::Engine`]): the image prepared on the host as `Lfm3VlImageProcessor` does (herbert-chat's
//! `lfm3_image`: `smart_resize`, torchvision's antialiased bicubic on the bytes, equal to the bit), then every layer over
//! all the patches of the image at once, in the engine's 16-bit format (the tower's weights as Gemma 4's tower takes
//! them: 16-bit, no quantised copy). The soft tokens land in [`Lfm3Tower::table`], which the text engine feeds as
//! ordinary causal positions ([`super::engine::Engine::prefill_image`]).
//!
//! The patches are in **merge-block order** (the `2 × 2` patches of one language token consecutive, the blocks in raster
//! order), as the processor writes them. A layer (`Lfm3VlVisionLayer`): `h += op(norm(h))`, `h += w2(silu(w1(norm(h)))
//! · w3(norm(h)))`, `op` the attention (16 query heads over 8 K/V heads, every patch sees every other, `head_dim^-½`;
//! the head norm then `rotate_half` over the whole head, the row's angles for the first quarter, the column's for the
//! next) or the gated depthwise 3 × 3 convolution (`B, C, x = in_proj(x)`, `out_proj(C · conv(B · x))`, zero outside
//! the grid). The patch embedding (no bias) is followed by an RMS norm; the projector is a LayerNorm per patch, then the
//! `merge²` consecutive rows read as one, `linear_1` + bias, the exact GeLU, `linear_2` + bias.
//!
//! The kernels: the prefill's tiled GEMM for every linear (the residual adds in its epilogue, `Out::Residual`), Gemma's
//! row norms, head norm (its axial variant) and tiled attention (the tensor-core one of the text layers where the device
//! has it, else the flash one; the K/V heads repeated in the weights, the scale `1/8` folded into the query norm's
//! weight: exact, a power of two), the prefill's SwiGLU (w1 and w3 one matrix), XLM-R's LayerNorm and exact GeLU, and
//! two of this tower's ([`super::lfm3_vision_kernels`]): the convolution and the last bias. One submission per layer:
//! a long one trips the drivers' watchdogs (amdgpu, Windows' TDR).

use super::context::Gpu;
use super::gemma_vision_kernels as vkn;
use super::lfm3_vision_kernels as lk;
use super::memory::{Arena, Buffer, Place};
use super::pipeline::{Pipeline, Range};
use super::prefill as pf;
use super::tuning::Tuning;
use super::types::{Emitted, Out};
use crate::core::bf16::{bf16_to_f32, f32_to_bf16};
use crate::core::error::{HerbertError, Result};
use crate::core::half16;
use ash::vk;
use herbert_chat::lfm3_image::{resize_bicubic_aa, smart_resize};
use memmap2::Mmap;
use safetensors::SafeTensors;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

/// The tower's buffers grow by this many patches.
const ROWS_STEP: usize = 4096;

fn whole(b: Buffer) -> Range {
    Range::whole(b)
}

/// The tower and the processor of `config.json` and `processor_config.json`.
#[derive(Clone, Debug)]
pub struct Lfm3VisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub temporal: usize,
    pub merge: usize,
    pub rope_theta: f64,
    pub norm_eps: f32,
    /// `"full_attention"` (true) or `"conv"` (false), per layer.
    pub attention: Vec<bool>,
    pub proj_hidden: usize,
    pub proj_eps: f32,
    /// The processor's `shortest_edge` and `longest_edge`: the pixels of a resized image, at least and at most.
    pub min_pixels: usize,
    pub max_pixels: usize,
}

impl Lfm3VisionConfig {
    /// The tower of `dir` when it is an LFM3-VL checkpoint this engine serves (herbert-jit-q4's reading).
    pub fn of(dir: &Path) -> Option<Lfm3VisionConfig> {
        let root: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).ok()?).ok()?;
        if root.get("model_type").and_then(|t| t.as_str()) != Some("lfm3_vl") {
            return None;
        }
        let v = root.get("vision_config")?;
        if v.get("model_type").and_then(|t| t.as_str()) != Some("lfm3_vl_vision") {
            return None;
        }
        let u = |o: &serde_json::Value, key: &str| o.get(key).and_then(serde_json::Value::as_u64).map(|n| n as usize);
        let hidden = u(v, "hidden_size")?;
        let heads = u(v, "num_attention_heads")?;
        let attention: Vec<bool> = v.get("layer_types")?.as_array()?.iter().map(|t| t.as_str() == Some("full_attention")).collect();
        let size = std::fs::read(dir.join("processor_config.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
            .and_then(|p| p.get("image_processor").and_then(|i| i.get("size")).cloned());
        let edge = |key: &str, default: usize| size.as_ref().and_then(|s| u(s, key)).unwrap_or(default);
        let c = Lfm3VisionConfig {
            hidden_size: hidden,
            intermediate_size: u(v, "intermediate_size")?,
            num_heads: heads,
            num_kv_heads: u(v, "num_key_value_heads")?,
            head_dim: hidden / heads,
            patch_size: u(v, "patch_size")?,
            temporal: u(v, "temporal_patch_size")?,
            merge: u(v, "spatial_merge_size")?,
            rope_theta: v.get("rope_parameters").and_then(|r| r.get("rope_theta")).and_then(serde_json::Value::as_f64).unwrap_or(1e6),
            norm_eps: v.get("norm_eps").and_then(serde_json::Value::as_f64).unwrap_or(1e-5) as f32,
            attention,
            proj_hidden: u(&root, "projector_hidden_size")?,
            proj_eps: root.get("projector_layer_norm_eps").and_then(serde_json::Value::as_f64).unwrap_or(1e-6) as f32,
            min_pixels: edge("shortest_edge", 65_536),
            max_pixels: edge("longest_edge", 16_777_216),
        };
        // The kernels' shapes: the GEMMs' tiles (multiples of 64), the LayerNorm's rows (of 256), the head norm's
        // scale folded exactly (a power of two), the convolution 3 × 3.
        let served = c.merge == 2
            && u(v, "conv_kernel_size") == Some(3)
            && c.head_dim.is_power_of_two()
            && c.head_dim.is_multiple_of(32)
            && c.num_kv_heads > 0
            && c.num_heads.is_multiple_of(c.num_kv_heads)
            && c.hidden_size.is_multiple_of(256)
            && c.intermediate_size.is_multiple_of(64)
            && c.proj_hidden.is_multiple_of(64)
            && (3 * c.temporal * c.patch_size * c.patch_size).is_multiple_of(64)
            && u(&root, "downsample_factor") == Some(c.merge)
            && root.get("projector_bias").and_then(serde_json::Value::as_bool).unwrap_or(true)
            && root.get("projector_hidden_act").and_then(|a| a.as_str()) == Some("gelu")
            && c.attention.len() == u(v, "num_hidden_layers")?;
        served.then_some(c)
    }

    fn factor(&self) -> usize {
        self.patch_size * self.merge
    }

    /// `smart_resize`: the size the processor resizes an `h × w` image to.
    pub fn target_size(&self, h: usize, w: usize) -> std::result::Result<(usize, usize), String> {
        smart_resize(h, w, self.factor(), self.min_pixels, self.max_pixels)
    }

    /// The language tokens of an `h × w` image.
    pub fn soft_tokens(&self, h: usize, w: usize) -> std::result::Result<usize, String> {
        let (th, tw) = self.target_size(h, w)?;
        Ok((th / self.factor()) * (tw / self.factor()))
    }

    /// Language tokens of one image at most.
    pub fn max_soft(&self) -> usize {
        self.max_pixels / (self.factor() * self.factor())
    }
}

/// The tower's tensors (`model.vision_tower.`, `model.multi_modal_projector.`), mapped.
struct Tensors {
    maps: Vec<Mmap>,
    entries: HashMap<String, (usize, usize, usize)>,
}

impl Tensors {
    fn open(dir: &Path) -> Result<Tensors> {
        let index = dir.join("model.safetensors.index.json");
        let mut shards: Vec<String> = if index.exists() {
            let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&index)?)?;
            v.get("weight_map").and_then(|m| m.as_object()).map(|m| m.values().filter_map(|s| s.as_str().map(String::from)).collect()).unwrap_or_default()
        } else {
            vec!["model.safetensors".into()]
        };
        shards.sort();
        shards.dedup();
        let (mut maps, mut entries) = (Vec::new(), HashMap::new());
        for shard in &shards {
            let file = std::fs::File::open(dir.join(shard)).map_err(|e| HerbertError::ModelLoad(format!("{shard}: {e}")))?;
            // SAFETY: read-only mapping of a file nobody modifies meanwhile.
            let mapped = unsafe { Mmap::map(&file) }.map_err(|e| HerbertError::ModelLoad(format!("{shard}: {e}")))?;
            let base = mapped.as_ptr() as usize;
            {
                let st = SafeTensors::deserialize(&mapped[..]).map_err(|e| HerbertError::ModelLoad(format!("{shard}: {e}")))?;
                for (name, view) in st.tensors() {
                    if !(name.starts_with("model.vision_tower.") || name.starts_with("model.multi_modal_projector.")) {
                        continue;
                    }
                    if view.dtype() != safetensors::Dtype::BF16 {
                        return Err(HerbertError::ModelLoad(format!("{name}: {:?}, bf16 expected", view.dtype())));
                    }
                    let data = view.data();
                    entries.insert(name, (maps.len(), data.as_ptr() as usize - base, data.len()));
                }
            }
            maps.push(mapped);
        }
        Ok(Tensors { maps, entries })
    }

    /// The bf16 values of `name` (under `model.`), checked against `len`, as f32.
    fn f32(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let full = format!("model.{name}");
        let &(m, off, bytes) = self.entries.get(&full).ok_or_else(|| HerbertError::ModelLoad(format!("vision: {full} missing")))?;
        if bytes != 2 * len {
            return Err(HerbertError::ModelLoad(format!("vision: {full} has {} values, {len} expected", bytes / 2)));
        }
        Ok(self.maps[m][off..off + bytes].chunks_exact(2).map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)).collect())
    }
}

/// Values in the engine's 16-bit format, as bytes.
fn h16(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| half16::from_f32(x).to_le_bytes()).collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

enum Op {
    /// `q` (16-bit, `[heads·hd][h]`), `k` and `v` (their heads repeated to the query heads'), `out`; the head norms (the
    /// query's times `hd^-½`).
    Attention { q: Buffer, k: Buffer, v: Buffer, out: Buffer, q_norm: Buffer, k_norm: Buffer },
    /// `in_proj` (`[3h][h]`), the kernel transposed (`[9][h]`), `out_proj`.
    Conv { in_proj: Buffer, kernel: Buffer, out: Buffer },
}

struct Layer {
    operator_norm: Buffer,
    ffn_norm: Buffer,
    op: Op,
    /// `[w1; w3]` (`[2·inter][h]`) and `w2`.
    gate_up: Buffer,
    down: Buffer,
}

/// The activations of an image of `rows` patches at most, in an arena of their own (dropped when a larger image comes).
#[derive(Clone, Copy)]
struct Acts {
    rows: usize,
    patches: Buffer,
    cos: Buffer,
    sin: Buffer,
    nb: Buffer,
    h: Buffer,
    xn: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn: Buffer,
    bcx: Buffer,
    gu: Buffer,
    mid: Buffer,
    st_rows: Buffer,
    st_soft: Buffer,
}

pub struct Lfm3Tower {
    pub cfg: Lfm3VisionConfig,
    out_hidden: usize,
    layers: Vec<Layer>,
    patchifier: Buffer,
    embedding_norm: Buffer,
    ln_w: Buffer,
    ln_b: Buffer,
    linear_1: Buffer,
    bias_1: Buffer,
    linear_2: Buffer,
    bias_2: Buffer,
    /// `[max_soft][out_hidden]`: the soft tokens of the last image, in the engine's 16-bit format.
    pub table: Buffer,
    acts: Option<(Arena, Acts)>,
    list: Vec<Pipeline>,
    by_key: HashMap<String, usize>,
    sg: u32,
}

impl Lfm3Tower {
    /// The tower and the projector of `dir` uploaded (16-bit), for soft tokens of `out_hidden` values; the kernels at the
    /// subgroup size `sg` (the prefill's).
    pub fn load(gpu: &Gpu, arena: &mut Arena, dir: &Path, cfg: Lfm3VisionConfig, out_hidden: usize, sg: u32) -> Result<Lfm3Tower> {
        let t0 = Instant::now();
        let t = Tensors::open(dir)?;
        let (h, hd, inter) = (cfg.hidden_size, cfg.head_dim, cfg.intermediate_size);
        let (nh, nkv) = (cfg.num_heads, cfg.num_kv_heads);
        let (qd, kvd) = (nh * hd, nkv * hd);
        let pix = 3 * cfg.temporal * cfg.patch_size * cfg.patch_size;
        let m2 = cfg.merge * cfg.merge;
        let mut up16 = |v: &[f32]| arena.alloc_with(gpu, &h16(v), Place::Device);
        let patchifier = up16(&t.f32("vision_tower.patchifier.weight", h * pix)?)?;
        let embedding_norm = up16(&t.f32("vision_tower.embedding_norm.weight", h)?)?;
        // The K/V heads repeated to the query heads (`repeat_kv`): query head `j` reads K/V head `j / (nh / nkv)`.
        let repeat = |w: Vec<f32>| -> Vec<f32> {
            let rep = nh / nkv;
            let mut out = Vec::with_capacity(qd * h);
            for j in 0..nh {
                out.extend_from_slice(&w[(j / rep) * hd * h..(j / rep + 1) * hd * h]);
            }
            out
        };
        let scale = 1.0 / (hd as f32).sqrt();
        let mut layers = Vec::with_capacity(cfg.attention.len());
        for (l, &attention) in cfg.attention.iter().enumerate() {
            let p = format!("vision_tower.layers.{l}.");
            let op = if attention {
                let q_norm: Vec<f32> = t.f32(&format!("{p}self_attn.q_layernorm.weight"), hd)?.iter().map(|&x| x * scale).collect();
                Op::Attention {
                    q: up16(&t.f32(&format!("{p}self_attn.q_proj.weight"), qd * h)?)?,
                    k: up16(&repeat(t.f32(&format!("{p}self_attn.k_proj.weight"), kvd * h)?))?,
                    v: up16(&repeat(t.f32(&format!("{p}self_attn.v_proj.weight"), kvd * h)?))?,
                    out: up16(&t.f32(&format!("{p}self_attn.out_proj.weight"), h * qd)?)?,
                    q_norm: up16(&q_norm)?,
                    k_norm: up16(&t.f32(&format!("{p}self_attn.k_layernorm.weight"), hd)?)?,
                }
            } else {
                // `[hidden][1][3][3]` → `[9][hidden]`.
                let k = t.f32(&format!("{p}conv.spatial_conv.weight"), h * 9)?;
                let mut kt = vec![0f32; 9 * h];
                for c in 0..h {
                    for tap in 0..9 {
                        kt[tap * h + c] = k[c * 9 + tap];
                    }
                }
                Op::Conv {
                    in_proj: up16(&t.f32(&format!("{p}conv.in_proj.weight"), 3 * h * h)?)?,
                    kernel: up16(&kt)?,
                    out: up16(&t.f32(&format!("{p}conv.out_proj.weight"), h * h)?)?,
                }
            };
            let mut gate_up = t.f32(&format!("{p}feed_forward.w1.weight"), inter * h)?;
            gate_up.extend(t.f32(&format!("{p}feed_forward.w3.weight"), inter * h)?);
            layers.push(Layer {
                operator_norm: up16(&t.f32(&format!("{p}operator_norm.weight"), h)?)?,
                ffn_norm: up16(&t.f32(&format!("{p}ffn_norm.weight"), h)?)?,
                op,
                gate_up: up16(&gate_up)?,
                down: up16(&t.f32(&format!("{p}feed_forward.w2.weight"), h * inter)?)?,
            });
        }
        let ph = cfg.proj_hidden;
        let ln_w = up16(&t.f32("multi_modal_projector.layer_norm.weight", h)?)?;
        let ln_b = up16(&t.f32("multi_modal_projector.layer_norm.bias", h)?)?;
        let linear_1 = up16(&t.f32("multi_modal_projector.linear_1.weight", ph * m2 * h)?)?;
        let linear_2 = up16(&t.f32("multi_modal_projector.linear_2.weight", out_hidden * ph)?)?;
        let bias_1 = arena.alloc_with(gpu, &f32_bytes(&t.f32("multi_modal_projector.linear_1.bias", ph)?), Place::Device)?;
        let bias_2 = arena.alloc_with(gpu, &f32_bytes(&t.f32("multi_modal_projector.linear_2.bias", out_hidden)?), Place::Device)?;
        let table = arena.alloc(gpu, (cfg.max_soft() * out_hidden * 2) as u64, Place::Device)?;
        eprintln!("[vision] LFM3 tower and projector uploaded in {:.2} s ({} layers, 16-bit)", t0.elapsed().as_secs_f64(), layers.len());
        Ok(Lfm3Tower {
            cfg,
            out_hidden,
            layers,
            patchifier,
            embedding_norm,
            ln_w,
            ln_b,
            linear_1,
            bias_1,
            linear_2,
            bias_2,
            table,
            acts: None,
            list: Vec::new(),
            by_key: HashMap::new(),
            sg,
        })
    }

    pub fn destroy(&mut self, gpu: &Gpu) {
        for p in &self.list {
            p.destroy(gpu);
        }
        if let Some((mut arena, _)) = self.acts.take() {
            arena.destroy(gpu);
        }
    }

    /// Rows of the table.
    pub fn max_tokens(&self) -> usize {
        self.cfg.max_soft()
    }

    /// The activations for `rows` patches at least (a multiple of 256: the projector's rows, a quarter, stay on the
    /// GEMM's tiles of 64).
    fn ensure(&mut self, gpu: &Gpu, rows: usize) -> Result<Acts> {
        if let Some((_, a)) = self.acts.as_ref().filter(|(_, a)| a.rows >= rows) {
            return Ok(*a);
        }
        if let Some((mut arena, _)) = self.acts.take() {
            arena.destroy(gpu);
        }
        let t0 = Instant::now();
        let m2 = self.cfg.merge * self.cfg.merge;
        let max = (self.cfg.max_soft() * m2).next_multiple_of(256);
        let r = rows.next_multiple_of(ROWS_STEP).min(max).max(rows.next_multiple_of(256));
        let c = &self.cfg;
        let (h, inter, wide) = (c.hidden_size, c.intermediate_size, c.num_heads * c.head_dim);
        let pix = 3 * c.temporal * c.patch_size * c.patch_size;
        let mut arena = Arena::new(gpu)?;
        let mut b = |n: usize| arena.alloc(gpu, n as u64, Place::Device);
        // The projector's f32 GEMM outputs over `gu` (`[r/4][proj_hidden]` f32 ≤ `[r][2·inter]` 16-bit) and `bcx`.
        let ph = c.proj_hidden;
        let acts = Acts {
            rows: r,
            patches: b(r * pix * 2)?,
            cos: b(r * c.head_dim)?,
            sin: b(r * c.head_dim)?,
            nb: b(r * 9 * 4)?,
            h: b(r * h * 2)?,
            xn: b(r * h * 2)?,
            q: b(r * wide * 2)?,
            k: b(r * wide * 2)?,
            v: b(r * wide * 2)?,
            attn: b(r * wide * 2)?,
            bcx: b((r * 3 * h * 2).max(r / m2 * self.out_hidden * 4))?,
            gu: b((r * 2 * inter * 2).max(r / m2 * ph * 4))?,
            mid: b((r * inter * 2).max(r / m2 * ph * 2))?,
            st_rows: b(16)?,
            st_soft: b(16)?,
        };
        eprintln!("[vision] LFM3 activations for {r} patches in {:.1} ms: {}", t0.elapsed().as_secs_f64() * 1e3, arena.describe(gpu));
        self.acts = Some((arena, acts));
        Ok(acts)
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

    /// `y[rows][n] (out) x[rows][k]·wᵀ` through the prefill's tiled GEMM, the rows from `st`, `held` the rows `x` holds.
    #[allow(clippy::too_many_arguments)]
    fn gemm(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, t: &Tuning, st: Buffer, w: Buffer, x: Buffer, y: Buffer, k: usize, n: usize, rows: usize, held: usize, out: Out) -> Result<()> {
        if n % 64 != 0 || k % 64 != 0 {
            return Err(HerbertError::Backend(format!("vision: a {k} → {n} projection off the GEMM's tiles")));
        }
        let (kd, nn, m) = (k as u32, n as u32, rows as u32);
        let coop = t.gemm >= 1;
        let tile = t.coop_for(kd, nn);
        let o = match out {
            Out::F32 => "f32",
            Out::Residual => "res",
            _ => "h",
        };
        let (key, groups) = if coop { (format!("l3gc_{kd}x{nn}_{o}_{held}"), pf::gemm_coop_groups(m, nn, tile)) } else { (format!("l3gs_{kd}x{nn}_{o}"), pf::gemm_simt_groups(m, nn)) };
        let mut ranges = vec![whole(st), whole(w), whole(x), whole(y)];
        if coop && tile.stage > 0 {
            ranges.extend([whole(x), whole(w)]);
        }
        let (tt, sg) = (t.clone(), self.sg);
        self.run(
            gpu,
            cb,
            key,
            || {
                if coop {
                    pf::gemm_coop(kd, nn, out, tt.gemm_wave, tile, held as u32, crate::spv::COOP_HALF, tt.gemm_mfirst != 0)
                } else if tt.simt == 3 {
                    pf::gemm_simt3(kd, nn, out, sg, tt.simt_k, tt.simt_r != 0, tt.gemm_mfirst != 0, false)
                } else {
                    pf::gemm_simt(kd, nn, out, sg, tt.simt == 2, tt.gemm_mfirst != 0)
                }
            },
            &ranges,
            groups,
        )
    }

    /// The patches, their RoPE tables and their neighbours, on the host: `img` the resized image (`gh × gw` patches).
    fn prepare(&self, img: &[u8], gw: usize, gh: usize) -> (Vec<u16>, Vec<u16>, Vec<u16>, Vec<u32>) {
        let c = &self.cfg;
        let (patch, merge, temporal) = (c.patch_size, c.merge, c.temporal);
        let tw = gw * patch;
        let rows = gw * gh;
        let pix = 3 * temporal * patch * patch;
        // `(v − 127.5)/127.5` in f32 then bf16, as the processor's tensor (exact in f16 too).
        let lut: Vec<u16> = (0..256u32).map(|v| half16::from_f32(bf16_to_f32(f32_to_bf16((v as f32 - 127.5) / 127.5)))).collect();
        let (half, quarter) = (c.head_dim / 2, c.head_dim / 4);
        // `1 / θ^(arange(0, hd/2, 2) / (hd/2))`, in f32 as torch.
        let inv: Vec<f32> = (0..quarter).map(|i| 1.0 / (c.rope_theta as f32).powf((2 * i) as f32 / half as f32)).collect();
        let (bw, m2) = (gw / merge, merge * merge);
        let row_of = |py: usize, px: usize| ((py / merge) * bw + px / merge) * m2 + (py % merge) * merge + px % merge;
        let plane = patch * patch;
        let mut patches = vec![0u16; rows * pix];
        let (mut cos, mut sin) = (vec![0u16; rows * half], vec![0u16; rows * half]);
        let mut nb = vec![u32::MAX; rows * 9];
        let mut row = 0;
        for by in 0..gh / merge {
            for bx in 0..bw {
                for dy in 0..merge {
                    for dx in 0..merge {
                        let (py, px) = (by * merge + dy, bx * merge + dx);
                        let dst = &mut patches[row * pix..(row + 1) * pix];
                        for y in 0..patch {
                            let at = ((py * patch + y) * tw + px * patch) * 3;
                            for x in 0..patch {
                                for ch in 0..3 {
                                    let v = lut[img[at + x * 3 + ch] as usize];
                                    for f in 0..temporal {
                                        dst[(ch * temporal + f) * plane + y * patch + x] = v;
                                    }
                                }
                            }
                        }
                        for (axis, pos) in [py, px].into_iter().enumerate() {
                            for (i, &f) in inv.iter().enumerate() {
                                let a = pos as f32 * f;
                                let at = row * half + axis * quarter + i;
                                cos[at] = half16::from_f32(a.cos());
                                sin[at] = half16::from_f32(a.sin());
                            }
                        }
                        for tap in 0..9 {
                            let (ny, nx) = ((py + tap / 3) as isize - 1, (px + tap % 3) as isize - 1);
                            if ny >= 0 && nx >= 0 && (ny as usize) < gh && (nx as usize) < gw {
                                nb[row * 9 + tap] = row_of(ny as usize, nx as usize) as u32;
                            }
                        }
                        row += 1;
                    }
                }
            }
        }
        (patches, cos, sin, nb)
    }

    /// The image (`rgb`: `h` rows of `w` pixels) prepared and through the tower and the projector: its soft tokens in
    /// [`Self::table`]. `(grid_w, grid_h, soft tokens, seconds of the preparation, seconds of the tower)`.
    pub fn encode(&mut self, gpu: &Gpu, tuning: &Tuning, rgb: &[u8], h: usize, w: usize) -> Result<(usize, usize, usize, f64, f64)> {
        let t0 = Instant::now();
        if rgb.len() != h * w * 3 {
            return Err(HerbertError::Backend(format!("an image of {w} × {h} pixels in {} bytes", rgb.len())));
        }
        if tuning.prefill_block <= 1 {
            return Err(HerbertError::Backend("vision: the tower runs on the prefill's GEMMs (prefill.block > 1)".into()));
        }
        let c = self.cfg.clone();
        let (th, tw) = c.target_size(h, w).map_err(HerbertError::Backend)?;
        let (patch, merge) = (c.patch_size, c.merge);
        let (gw, gh) = (tw / patch, th / patch);
        let rows = gw * gh;
        let m2 = merge * merge;
        let soft = rows / m2;
        if soft > c.max_soft() {
            return Err(HerbertError::Backend(format!("an image of {gw} × {gh} patches does not fit the tower")));
        }
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
        let resized = if th == h && tw == w { rgb.to_vec() } else { resize_bicubic_aa(rgb, h, w, th, tw, threads) };
        let (patches, cos, sin, nb) = self.prepare(&resized, gw, gh);
        let a = self.ensure(gpu, rows)?;
        let up = |arena: &mut Arena, b: Buffer, bytes: &[u8]| arena.upload(gpu, b, 0, bytes);
        {
            let arena = &mut self.acts.as_mut().expect("activations").0;
            up(arena, a.patches, crate::core::bf16::as_bytes(&patches))?;
            up(arena, a.cos, crate::core::bf16::as_bytes(&cos))?;
            up(arena, a.sin, crate::core::bf16::as_bytes(&sin))?;
            up(arena, a.nb, &nb.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            up(arena, a.st_rows, &[0u32, 0, 0, rows as u32].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            up(arena, a.st_soft, &[0u32, 0, 0, soft as u32].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        }
        // `HERBERT_VISION_PATCHES=FILE`: the patches as the tower reads them, in f32 (the processor's `pixel_values`).
        if let Some(path) = std::env::var_os("HERBERT_VISION_PATCHES") {
            let f: Vec<u8> = patches.iter().flat_map(|&v| half16::to_f32(v).to_le_bytes()).collect();
            std::fs::write(path, f)?;
        }
        let t1 = Instant::now();
        let (hs, hd, nh, inter, eps) = (c.hidden_size, c.head_dim, c.num_heads, c.intermediate_size, c.norm_eps);
        let wide = nh * hd;
        let pix = 3 * c.temporal * patch * patch;
        let sg = self.sg;
        let r = a.rows;
        let elems = |n: usize| ((rows * n) as u32).div_ceil(256);
        let use_tc = tuning.gemma_sdpa != 0
            && sg == 32
            && tuning.vision_tc != 0
            && tuning.gemm >= 1
            && crate::vk::gemma_fatc::shared_bytes(nh as u32, nh as u32, hd as u32, 32, tuning.vision_qt.max(1), false, 1, false, 1, 16) <= gpu.props.limits.max_compute_shared_memory_size;
        if !use_tc && !vkn::attention_fast_fits(hd as u32, sg) {
            return Err(HerbertError::Backend(format!("vision: no attention kernel for head_dim {hd} at subgroup {sg}")));
        }
        let profile = std::env::var_os("HERBERT_VISION_TIMES").is_some();
        let mut times = Vec::new();
        // One submission per stage: the patch embedding, each layer, the projector.
        for stage in 0..c.attention.len() + 2 {
            let ts = Instant::now();
            let cb = gpu.begin(true)?;
            let recorded = (|| -> Result<()> {
                let norm = |tw: &mut Self, w: Buffer, x: Buffer, y: Buffer| -> Result<()> {
                    tw.run(gpu, cb, format!("vnorm_{hs}_false"), || vkn::rows_rmsnorm(hs as u32, eps, true, false, sg), &[whole(x), whole(w), whole(y)], rows as u32)
                };
                if stage == 0 {
                    self.gemm(gpu, cb, tuning, a.st_rows, self.patchifier, a.patches, a.xn, pix, hs, rows, r, Out::Bf16)?;
                    let en = self.embedding_norm;
                    return norm(self, en, a.xn, a.h);
                }
                if stage == c.attention.len() + 1 {
                    // The projector: LayerNorm, then `merge²` rows as one.
                    let (lw, lb) = (self.ln_w, self.ln_b);
                    self.run(gpu, cb, format!("vln_{hs}"), || vkn::rows_layer_norm(hs as u32, c.proj_eps, sg), &[whole(a.h), whole(lw), whole(lb), whole(a.xn)], rows as u32)?;
                    let ph = c.proj_hidden;
                    let (l1, b1, l2, b2, table, oh) = (self.linear_1, self.bias_1, self.linear_2, self.bias_2, self.table, self.out_hidden);
                    self.gemm(gpu, cb, tuning, a.st_soft, l1, a.xn, a.gu, m2 * hs, ph, soft, r / m2, Out::F32)?;
                    self.run(gpu, cb, format!("x_bias_gelu_{ph}"), || crate::vk::xlmr_kernels::bias_gelu(ph as u32, sg), &[whole(a.st_soft), whole(a.gu), whole(b1), whole(a.mid)], ((soft * ph) as u32).div_ceil(256))?;
                    self.gemm(gpu, cb, tuning, a.st_soft, l2, a.mid, a.bcx, ph, oh, soft, r / m2, Out::F32)?;
                    return self.run(gpu, cb, format!("l3v_bias_{oh}"), || lk::bias_rows(oh as u32, sg), &[whole(a.st_soft), whole(a.bcx), whole(b2), whole(table)], ((soft * oh) as u32).div_ceil(256));
                }
                let l = stage - 1;
                let (on, fnorm, gate_up, down) = (self.layers[l].operator_norm, self.layers[l].ffn_norm, self.layers[l].gate_up, self.layers[l].down);
                norm(self, on, a.h, a.xn)?;
                match self.layers[l].op {
                    Op::Attention { q, k, v, out, q_norm, k_norm } => {
                        for (wt, dst) in [(q, a.q), (k, a.k), (v, a.v)] {
                            self.gemm(gpu, cb, tuning, a.st_rows, wt, a.xn, dst, hs, wide, rows, r, Out::Bf16)?;
                        }
                        for (dst, wn) in [(a.q, q_norm), (a.k, k_norm)] {
                            self.run(gpu, cb, format!("vhn_axial_{nh}_{hd}"), || vkn::vision_head_norm_axial(nh as u32, hd as u32, eps, sg), &[whole(dst), whole(wn), whole(a.cos), whole(a.sin)], (rows * nh) as u32)?;
                        }
                        if use_tc {
                            let qt = tuning.vision_qt.max(1);
                            self.run(
                                gpu,
                                cb,
                                format!("vattntc_{nh}_{hd}_{qt}"),
                                || crate::vk::gemma_fatc::sdpa_tc(nh as u32, nh as u32, hd as u32, rows as u32, 0, sg, 32, qt, true, crate::spv::COOP_HALF, crate::spv::COOP_HALF, false, 1, false, false, false, false, true, 1, false, false, false, false, 0),
                                &[whole(a.st_rows), whole(a.q), whole(a.k), whole(a.v), whole(a.attn)],
                                crate::vk::gemma_fatc::groups(nh as u32, nh as u32, rows as u32, qt, 1, 16),
                            )?;
                        } else {
                            self.run(gpu, cb, format!("vattnf_{rows}"), || vkn::attention_flash(rows as u32, nh as u32, hd as u32, sg), &[whole(a.q), whole(a.k), whole(a.v), whole(a.attn), whole(a.k)], (rows * nh) as u32)?;
                        }
                        self.gemm(gpu, cb, tuning, a.st_rows, out, a.attn, a.h, wide, hs, rows, r, Out::Residual)?;
                    }
                    Op::Conv { in_proj, kernel, out } => {
                        self.gemm(gpu, cb, tuning, a.st_rows, in_proj, a.xn, a.bcx, hs, 3 * hs, rows, r, Out::Bf16)?;
                        self.run(gpu, cb, format!("l3v_conv_gate_{hs}"), || lk::conv_gate(hs as u32, sg), &[whole(a.st_rows), whole(a.bcx), whole(a.q)], elems(hs))?;
                        self.run(gpu, cb, format!("l3v_conv_dw_{hs}"), || lk::conv_dw(hs as u32, sg), &[whole(a.st_rows), whole(a.q), whole(a.bcx), whole(a.nb), whole(kernel), whole(a.xn)], elems(hs))?;
                        self.gemm(gpu, cb, tuning, a.st_rows, out, a.xn, a.h, hs, hs, rows, r, Out::Residual)?;
                    }
                }
                norm(self, fnorm, a.h, a.xn)?;
                self.gemm(gpu, cb, tuning, a.st_rows, gate_up, a.xn, a.gu, hs, 2 * inter, rows, r, Out::Bf16)?;
                self.run(gpu, cb, format!("swiglu_rows_{inter}"), || pf::swiglu_rows(inter as u32, sg), &[whole(a.st_rows), whole(a.gu), whole(a.mid)], elems(inter))?;
                self.gemm(gpu, cb, tuning, a.st_rows, down, a.mid, a.h, inter, hs, rows, r, Out::Residual)
            })();
            gpu.end(cb)?;
            let run = recorded.and_then(|_| gpu.submit_wait(cb));
            gpu.free(cb);
            run?;
            if profile {
                times.push(ts.elapsed().as_secs_f64());
            }
            // `HERBERT_VISION_LAYERS=DIR`: the residual stream after each stage, f32 (`h_<stage>.f32`).
            if let Some(dir) = std::env::var_os("HERBERT_VISION_LAYERS") {
                if stage <= c.attention.len() {
                    let arena = &mut self.acts.as_mut().expect("activations").0;
                    let bytes = arena.download(gpu, a.h, 0, rows * hs * 2)?;
                    let f: Vec<u8> = bytes.chunks_exact(2).flat_map(|b| half16::to_f32(u16::from_le_bytes([b[0], b[1]])).to_le_bytes()).collect();
                    std::fs::write(Path::new(&dir).join(format!("h_{stage:02}.f32")), f)?;
                }
            }
        }
        if profile {
            let s: Vec<String> = times.iter().map(|t| format!("{:.1}", t * 1e3)).collect();
            eprintln!("[vision] LFM3 tower, {rows} patches, ms per submission (embedding, layers, projector): {}", s.join(" "));
        }
        Ok((gw, gh, soft, (t1 - t0).as_secs_f64(), t1.elapsed().as_secs_f64()))
    }
}
