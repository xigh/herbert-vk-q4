//! EmbeddingGemma 2 on the device: the encoder of `modeling_embedding_gemma2`, one input at a time, all its rows through
//! every layer in one submission; no K/V cache, no head.
//!
//! What it has that Gemma 4's decoder has not:
//! - bidirectional attention on every layer, the sliding layers seeing the keys within 512 positions on either side
//!   (`|q − k| ≤ 512`, transformers' bidirectional sliding mask), the full layers every key;
//! - 4 query heads over 2 K/V heads of 256 on the sliding layers, over 1 K/V head of 512 on the full ones, RoPE on the
//!   whole head (θ 1e4 and 1e6), q/k norms with a weight, a v norm without, scale 1;
//! - a per-layer input made of the projection alone ("projection-only PLE": no second embedding table): layer `l` reads
//!   `rms(hidden^-½ · W_l · x₀)`, `x₀` the input embeddings (the media's soft tokens at their positions), and adds
//!   `rms(P_l · (gelu(G_l · h) ⊙ ple_l))` after its MLP, then multiplies by its `layer_scalar`;
//! - after the last layer the final norm, then `embedding_projection` (512 → 768): done on the host in f32 after the mean
//!   over the rows (the projection is linear: projecting each row then averaging is the same vector), which is
//!   sentence-transformers' pooling (`mean`, the prompt and the special tokens included). The server normalizes.
//!
//! The images and the recordings go through Gemma 4's towers (`vision.rs`, `audio.rs`: `gemma4_vision`, `gemma4_audio`, the same
//! code in transformers), their 16-bit linears (not Q4: the checkpoint's weights are not on a 4-bit grid), their soft tokens
//! read back and written into `x₀` in place of the `<|image|>` or `<|audio|>` placeholder, between `<|image>`/`<image|>`
//! (`<|audio>`/`<audio|>`), as the processor expands it.

use super::*;
use crate::chat::{audio as caudio, image as cimage};
use crate::vk::embgemma_kernels as ek;
use crate::vk::gemma_vision_kernels as vkn;
use crate::vk::prefill as pf;

/// The positions an input holds at most: the model's context.
pub const EMBED_CONTEXT: usize = 8192;

/// The inputs of one batch at most (`--tune emb.batch=N` lowers it; 1 is one by one).
pub const MAX_INPUTS: usize = 256;

/// The rows of a batch by default (`--tune emb.rows=N`), whatever `--ctx` caps an input at.
pub const BATCH_ROWS: usize = 8192;

/// A projection's weights: 16-bit, or Q4_0 (the data, then its scales at the offset).
#[derive(Clone, Copy)]
enum W {
    Half(Buffer),
    Q4(Buffer, u64),
}

struct ELayer {
    input_ln: Buffer,
    post_attn_ln: Buffer,
    pre_ff_ln: Buffer,
    post_ff_ln: Buffer,
    post_ple_ln: Buffer,
    layer_scalar: Buffer,
    q: W,
    k: W,
    v: W,
    o: W,
    q_norm: Buffer,
    k_norm: Buffer,
    gate: W,
    up: W,
    down: W,
    ple_gate: W,
    ple_proj: W,
    /// Rows `l·512 .. (l + 1)·512` of `ple.per_layer_model_projection`.
    ple_model: W,
}

#[derive(Clone, Copy)]
struct EBufs {
    st: Buffer,
    x0: Buffer,
    h: Buffer,
    xn: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn: Buffer,
    o: Buffer,
    gate: Buffer,
    up: Buffer,
    hh: Buffer,
    praw: Buffer,
    ple: Buffer,
    pg: Buffer,
    pm: Buffer,
    /// The soft tokens of one image (or of a block of a recording), projected by the tower's embedder.
    media: Buffer,
    /// The RoPE tables' rows of a batch's inputs, each from its position 0 (`cos`, `sin` of the sliding layers, of the full
    /// ones).
    rope: [Buffer; 4],
    /// The Q4 GEMM's scratch: the activations' bytes and scales.
    xq: Option<(Buffer, Buffer)>,
    /// The last layer's rows copied to the host's (cached) memory at the end of the submission: the host reads a mapped device
    /// buffer without its cache, far slower (5 MB a batch: about 0.1 s).
    out: Buffer,
}

/// One medium of an input, in the order of its placeholder.
pub enum Medium<'a> {
    /// `h` rows of `w` RGB pixels.
    Image { rgb: &'a [u8], h: usize, w: usize },
    /// A mono waveform and its rate (resampled to 16 kHz here).
    Audio { wave: &'a [f32], rate: usize },
}

pub struct EmbedEngine {
    gpu: Gpu,
    arena: Arena,
    ck: GemmaCheckpoint,
    c: GemmaConfig,
    tuning: Tuning,
    sg: u32,
    pf_sg: u32,
    /// Rows of the buffers (the GEMMs clamp their loads to them): those of a batch.
    held: usize,
    /// The positions of one input.
    cap: usize,
    /// The inputs of a batch at most (`emb.batch`).
    max_inputs: usize,
    /// The state words' stride (the storage buffers' offset alignment).
    stride: u64,
    /// The projections in Q4_0 (`emb.weights=4`).
    q4: bool,
    layers: Vec<ELayer>,
    ple_norm: Buffer,
    sliding_cos: Buffer,
    sliding_sin: Buffer,
    full_cos: Buffer,
    full_sin: Buffer,
    b: EBufs,
    list: Vec<Pipeline>,
    by_key: HashMap<String, usize>,
    /// The final norm's weight and `embedding_projection` (`[768][512]`), in f32 on the host.
    final_norm: Vec<f32>,
    proj: Vec<f32>,
    tower: Option<vision::Tower>,
    audio: Option<audio::AudioTower>,
    /// `HERBERT_VK_PROFILE=1`: a GPU timestamp after every dispatch of an input's layers, a table per kernel after it.
    prof: Option<(vk::QueryPool, Vec<String>)>,
    pub load_seconds: f64,
}

fn bf16s_to_f32(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(2).map(|b| crate::core::bf16::bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect()
}

/// The 16-bit `cos`/`sin` `[position][hd/2]` of `theta` for `cap` positions, as transformers computes them in f32.
fn rope_1d(theta: f64, hd: usize, cap: usize) -> (Vec<Bf16>, Vec<Bf16>) {
    let inv: Vec<f32> = (0..hd / 2).map(|i| (1.0 / theta.powf((2 * i) as f64 / hd as f64)) as f32).collect();
    let (mut c, mut s) = (Vec::with_capacity(cap * hd / 2), Vec::with_capacity(cap * hd / 2));
    for p in 0..cap {
        for &f in &inv {
            let a = p as f32 * f;
            c.push(f32_to_half((a as f64).cos() as f32));
            s.push(f32_to_half((a as f64).sin() as f32));
        }
    }
    (c, s)
}

impl EmbedEngine {
    /// Whether `dir` holds an EmbeddingGemma 2 checkpoint.
    pub fn detect(dir: &Path) -> bool {
        let v: serde_json::Value = std::fs::read(dir.join("config.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        v["model_type"].as_str() == Some("embedding_gemma2")
    }

    pub fn load(model_dir: &Path, o: &Options) -> Result<EmbedEngine> {
        let started = Instant::now();
        crate::core::progress::begin();
        crate::core::progress::stage("device", 0.0, 0.1);
        let gpu = Gpu::open(o.device.as_deref(), o.subgroup)?;
        eprintln!("[vulkan] {}", gpu.summary());
        let mut arena = Arena::new(&gpu)?;
        crate::core::progress::stage("checkpoint", 0.1, 0.2);
        let ck = GemmaCheckpoint::load(model_dir)?;
        let c = ck.config.clone();
        if c.embedding_dim == 0 {
            return Err(HerbertError::Config("not an EmbeddingGemma 2 checkpoint (no embedding_dim)".into()));
        }
        if c.num_kv_shared_layers != 0 || c.moe.is_some() || c.double_wide_mlp || c.ple_dim != c.hidden_size {
            return Err(HerbertError::Config("an EmbeddingGemma 2 geometry this engine does not serve (shared K/V, experts, a per-layer input other than the hidden size)".into()));
        }
        let (h, inter, heads) = (c.hidden_size, c.intermediate_size, c.num_heads);
        eprintln!(
            "[loader] {} — hidden {}, {} layers, {} heads / {} kv × {} (full: {} kv × {}), intermediate {}, window {}, projection {} → {}",
            c.model_type, h, c.num_layers, heads, c.num_kv_heads, c.head_dim, c.num_global_kv_heads, c.global_head_dim, inter, c.sliding_window, h, c.embedding_dim
        );
        let cap = o.capacity.clamp(1, EMBED_CONTEXT);
        // This encoder's options; the rest goes to the engine's tuning. `emb.weights`: `16` (the default) or `4`/`q4`, the
        // projections in Q4_0 (quantised at load from the checkpoint's bf16, activations int8 per block of 32); `emb.rows` the
        // rows of a batch; `emb.batch` its inputs.
        let (mut q4, mut rows_asked, mut max_inputs) = (false, None, MAX_INPUTS);
        let mut tune = Vec::new();
        for t in &o.tune {
            match t.split_once('=') {
                Some(("emb.weights", v)) => {
                    q4 = match v {
                        "4" | "q4" => true,
                        "16" | "f16" | "bf16" => false,
                        _ => return Err(HerbertError::Config(format!("--tune {t}: 4 (q4) or 16"))),
                    }
                }
                Some(("emb.rows", v)) => rows_asked = Some(v.parse::<usize>().ok().filter(|&n| n >= 64).ok_or_else(|| HerbertError::Config(format!("--tune {t}: 64 rows or more")))?),
                Some(("emb.batch", v)) => max_inputs = v.parse::<usize>().ok().filter(|n| (1..=MAX_INPUTS).contains(n)).ok_or_else(|| HerbertError::Config(format!("--tune {t}: 1 to {MAX_INPUTS}")))?,
                _ => tune.push(t.clone()),
            }
        }
        if q4 && !tune.iter().any(|t| t.starts_with("gemm.q4ax=")) {
            tune.insert(0, "gemm.q4ax=1".into());
        }
        // NVIDIA: the Q4 GEMM's blocks of 1 024 rows and more on the 22242 tile (RTX 4080, 64 passages of the common bench a
        // request, two interleaved pairs: 187.0 ms against 189.0 with 42242; 44222 196, 24242 187, 42222 198).
        if q4 && gpu.props.vendor_id == crate::vk::context::VENDOR_NVIDIA && !tune.iter().any(|t| t.starts_with("gemm.s8k=")) {
            tune.insert(0, "gemm.s8k=22242".into());
        }
        let held = rows_asked.unwrap_or(BATCH_ROWS).max(cap).div_ceil(64) * 64;
        let sg = gpu.subgroup;
        let mut tuning = Tuning::for_device(&gpu, &tune, h as u32)?;
        // The towers' linears stay 16-bit: EmbeddingGemma 2's weights are not on a 4-bit grid.
        if !o.tune.iter().any(|t| t.starts_with("weights.q4tower=")) {
            tuning.weights_q4_tower = 0;
        }
        let pf_sg = match tuning.prefill_sg {
            0 if sg != 32 && gpu.coopmat && gpu.require_subgroup && (gpu.min_subgroup..=gpu.max_subgroup).contains(&32) => 32,
            0 => sg,
            n => n,
        };
        // Q4_0 when the device runs the Q4 GEMM on every shape, small blocks and large.
        let qw0 = (0..c.num_layers).map(|l| heads * c.head_dim_of(l)).max().unwrap_or(0);
        let shapes = (0..c.num_layers).flat_map(|l| {
            let (hd, kvh) = (c.head_dim_of(l), c.kv_heads_of(l));
            [(h, heads * hd), (h, kvh * hd), (heads * hd, h), (h, inter), (inter, h), (h, c.ple_dim), (c.ple_dim, h)]
        });
        if q4 && !shapes.clone().all(|(k, n)| [64u32, 1024].iter().all(|&m| batch::Q4Gemm::new(&tuning, &gpu, pf_sg, k as u32, n as u32, m).is_some())) {
            eprintln!("[embed] the Q4 GEMM does not run here (int8 matrices: {}, gemm.s8 {}, gemm.q4 {}): 16-bit weights", gpu.int8_mm(), tuning.gemm_s8, tuning.gemm_q4);
            q4 = false;
        }
        let up = |arena: &mut Arena, name: &str, len: usize| -> Result<Buffer> { arena.alloc_with(&gpu, &ck.bytes(name, len)?, Place::Device) };
        let mut qerr = (0f64, 0f64);
        // A projection `[n][k]` from the checkpoint's bf16 bits: Q4_0, or the engine's 16-bit format.
        let mut proj_w = |arena: &mut Arena, raw: &[u8], n: usize, k: usize| -> Result<W> {
            if q4 {
                let (bytes, so, sw, se) = quantize_q4(raw, n, k);
                qerr.0 += sw;
                qerr.1 += se;
                Ok(W::Q4(arena.alloc_with(&gpu, &bytes, Place::Device)?, so))
            } else {
                let half: Vec<u8> = raw.chunks_exact(2).flat_map(|b| f32_to_half(crate::core::bf16::bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))).to_le_bytes()).collect();
                Ok(W::Half(arena.alloc_with(&gpu, &half, Place::Device)?))
            }
        };
        let ple_all = ck.bytes_raw("ple.per_layer_model_projection.weight", c.num_layers * c.ple_dim * h)?;
        let ple_norm = up(&mut arena, "ple.per_layer_projection_norm.weight", c.ple_dim)?;
        let mut layers = Vec::with_capacity(c.num_layers);
        for l in 0..c.num_layers {
            crate::core::progress::stage("weights", 0.2 + 0.7 * l as f32 / c.num_layers as f32, 0.2 + 0.7 * (l + 1) as f32 / c.num_layers as f32);
            let p = format!("layers.{l}.");
            let (hd, kvh) = (c.head_dim_of(l), c.kv_heads_of(l));
            let w = |arena: &mut Arena, n: &str, len: usize| up(arena, &format!("{p}{n}"), len);
            let mut pw = |arena: &mut Arena, name: &str, n: usize, k: usize| -> Result<W> { proj_w(arena, ck.bytes_raw(&format!("{p}{name}"), n * k)?, n, k) };
            let mut scalar = ck.bytes(&format!("{p}layer_scalar"), 1)?.to_vec();
            scalar.resize(4, 0);
            let pd = c.ple_dim;
            layers.push(ELayer {
                input_ln: w(&mut arena, "input_layernorm.weight", h)?,
                post_attn_ln: w(&mut arena, "post_attention_layernorm.weight", h)?,
                pre_ff_ln: w(&mut arena, "pre_feedforward_layernorm.weight", h)?,
                post_ff_ln: w(&mut arena, "post_feedforward_layernorm.weight", h)?,
                post_ple_ln: w(&mut arena, "ple_block.post_per_layer_input_norm.weight", h)?,
                layer_scalar: arena.alloc_with(&gpu, &scalar, Place::Device)?,
                q: pw(&mut arena, "self_attn.q_proj.weight", heads * hd, h)?,
                k: pw(&mut arena, "self_attn.k_proj.weight", kvh * hd, h)?,
                v: pw(&mut arena, "self_attn.v_proj.weight", kvh * hd, h)?,
                o: pw(&mut arena, "self_attn.o_proj.weight", h, heads * hd)?,
                q_norm: w(&mut arena, "self_attn.q_norm.weight", hd)?,
                k_norm: w(&mut arena, "self_attn.k_norm.weight", hd)?,
                gate: pw(&mut arena, "mlp.gate_proj.weight", inter, h)?,
                up: pw(&mut arena, "mlp.up_proj.weight", inter, h)?,
                down: pw(&mut arena, "mlp.down_proj.weight", h, inter)?,
                ple_gate: pw(&mut arena, "ple_block.per_layer_input_gate.weight", pd, h)?,
                ple_proj: pw(&mut arena, "ple_block.per_layer_projection.weight", h, pd)?,
                ple_model: proj_w(&mut arena, &ple_all[2 * l * pd * h..2 * (l + 1) * pd * h], pd, h)?,
            });
        }
        let (sc, ss) = rope_1d(c.sliding_rope.theta, c.head_dim, cap);
        let (fc, fs) = rope_1d(c.full_rope.theta, c.global_head_dim, cap);
        let sliding_cos = arena.alloc_with(&gpu, crate::core::bf16::as_bytes(&sc), Place::Device)?;
        let sliding_sin = arena.alloc_with(&gpu, crate::core::bf16::as_bytes(&ss), Place::Device)?;
        let full_cos = arena.alloc_with(&gpu, crate::core::bf16::as_bytes(&fc), Place::Device)?;
        let full_sin = arena.alloc_with(&gpu, crate::core::bf16::as_bytes(&fs), Place::Device)?;
        let final_norm = bf16s_to_f32(ck.bytes_raw("norm.weight", h)?);
        let proj = bf16s_to_f32(ck.bytes_raw("embedding_projection.weight", c.embedding_dim * h)?);
        let qw = qw0;
        let kw = c.max_kv_width();
        let stride = gpu.props.limits.min_storage_buffer_offset_alignment.max(64);
        let xq = if q4 { Some(batch::q4_scratch(&mut arena, &gpu, held, inter.max(heads * c.global_head_dim).max(h))?) } else { None };
        let mut a = |n: usize| arena.alloc(&gpu, (n * 2) as u64, Place::Device);
        let b = EBufs {
            // The state words, a slot each (`[_, position 0, _, rows, visible]`): the batch's, then each input's.
            st: a((1 + MAX_INPUTS) * stride as usize / 2)?,
            x0: a(held * h)?,
            h: a(held * h)?,
            xn: a(held * h)?,
            q: a(held * qw)?,
            k: a(held * kw)?,
            v: a(held * kw)?,
            attn: a(held * qw)?,
            o: a(held * h)?,
            gate: a(held * inter)?,
            up: a(held * inter)?,
            hh: a(held * inter)?,
            praw: a(held * c.ple_dim)?,
            ple: a(held * c.ple_dim)?,
            pg: a(held * c.ple_dim)?,
            pm: a(held * c.ple_dim)?,
            media: a(IMAGE_ROWS.div_ceil(64) * 64 * h)?,
            rope: [a(held * c.head_dim / 2)?, a(held * c.head_dim / 2)?, a(held * c.global_head_dim / 2)?, a(held * c.global_head_dim / 2)?],
            xq,
            out: arena.alloc(&gpu, (held * h * 2) as u64, Place::Host)?,
        };
        if b.out.ptr.is_null() {
            return Err(HerbertError::Backend("the output buffer in the host's memory is not mapped".into()));
        }
        if q4 {
            eprintln!("[embed] projections Q4_0 (relative RMS error {:.2e}, activations int8 {})", (qerr.1 / qerr.0.max(f64::MIN_POSITIVE)).sqrt(), if tuning.gemm_q4_ax != 0 { "per block of 32" } else { "per row" });
        }
        eprintln!("[embed] batches of {held} rows and {max_inputs} inputs at most, {cap} positions an input");
        crate::core::progress::stage("ready", 0.9, 1.0);
        let load_seconds = started.elapsed().as_secs_f64();
        eprintln!("[vulkan] {}", arena.describe(&gpu));
        Ok(EmbedEngine {
            gpu,
            arena,
            ck,
            c,
            tuning,
            sg,
            pf_sg,
            held,
            cap,
            max_inputs,
            stride,
            q4,
            layers,
            ple_norm,
            sliding_cos,
            sliding_sin,
            full_cos,
            full_sin,
            b,
            list: Vec::new(),
            by_key: HashMap::new(),
            final_norm,
            proj,
            tower: None,
            audio: None,
            prof: None,
            load_seconds,
        })
    }

    pub fn config(&self) -> &GemmaConfig {
        &self.c
    }

    /// The positions of one input at most.
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Whether the projections are Q4_0.
    pub fn q4(&self) -> bool {
        self.q4
    }

    pub fn embedding_dim(&self) -> usize {
        self.c.embedding_dim
    }

    fn run(&mut self, cb: vk::CommandBuffer, key: String, make: impl FnOnce() -> Emitted, ranges: &[Range], groups: u32) -> Result<()> {
        self.run_ordered(cb, key, make, ranges, groups, true)
    }

    /// [`Self::run`], the barrier after the dispatch left out unless `barrier` (dispatches on disjoint memory side by side).
    fn run_ordered(&mut self, cb: vk::CommandBuffer, key: String, make: impl FnOnce() -> Emitted, ranges: &[Range], groups: u32, barrier: bool) -> Result<()> {
        let i = match self.by_key.get(&key) {
            Some(&i) => i,
            None => {
                self.list.push(Pipeline::new(&self.gpu, &make())?);
                self.by_key.insert(key, self.list.len() - 1);
                self.list.len() - 1
            }
        };
        // Profiled, every dispatch is followed by its barrier (the time of each kernel alone).
        if barrier || self.prof.is_some() {
            self.list[i].dispatch(&self.gpu, cb, ranges, groups);
        } else {
            self.list[i].dispatch_unordered(&self.gpu, cb, ranges, groups);
        }
        if let Some((pool, names)) = self.prof.as_mut() {
            if names.len() < 2047 {
                names.push(self.by_key.iter().find(|(_, &v)| v == i).map(|(k, _)| k.clone()).unwrap_or_default());
                unsafe { self.gpu.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *pool, names.len() as u32) };
            }
        }
        Ok(())
    }

    /// `y[rows][n] = x[rows][k]·wᵀ` through the prefill's GEMM (the cooperative matrices when the tuning has them), or the Q4
    /// GEMM (the rows of `x` quantised first), the rows read from the state words.
    fn matmul(&mut self, cb: vk::CommandBuffer, w: W, x: Buffer, y: Buffer, k: usize, n: usize, rows: usize) -> Result<()> {
        let w = match w {
            W::Half(b) => b,
            W::Q4(qb, so) => {
                let m = rows as u32;
                let p = batch::Q4Gemm::new(&self.tuning, &self.gpu, self.pf_sg, k as u32, n as u32, m).ok_or_else(|| HerbertError::Backend(format!("the Q4 GEMM {k} × {n} on {rows} rows")))?;
                let (xq, xs) = self.b.xq.expect("the Q4 scratch");
                self.run(cb, format!("e{}", p.quant_key()), || p.quant(), &[whole(x), whole(xq), whole(xs)], m)?;
                let ranges = [whole(self.b.st), Range::part(qb, 0, so), whole(xq), whole(y), whole(xs), Range::part(qb, so, qb.size - so)];
                return self.run(cb, format!("e{}", p.gemm_key()), || p.gemm(), &ranges, p.groups(m));
            }
        };
        let t = self.tuning.clone();
        let (sg, held, st) = (self.pf_sg, self.held as u32, self.b.st);
        if t.prefill_block <= 1 || n % 64 != 0 || k % 64 != 0 {
            return Err(HerbertError::Backend(format!("EmbeddingGemma 2 needs the prefill's GEMM ({k} × {n}, prefill.block {})", t.prefill_block)));
        }
        let coop = t.gemm >= 1;
        let tile = t.coop_for(k as u32, n as u32);
        let (kd, nn, m) = (k as u32, n as u32, rows as u32);
        let (key, groups) = if coop { (format!("egc_{kd}x{nn}_{held}"), pf::gemm_coop_groups(m, nn, tile)) } else { (format!("egs_{kd}x{nn}"), pf::gemm_simt_groups(m, nn)) };
        let mut ranges = vec![whole(st), whole(w), whole(x), whole(y)];
        if coop && tile.stage > 0 {
            ranges.extend([whole(x), whole(w)]);
        }
        self.run(
            cb,
            key,
            || {
                if coop {
                    pf::gemm_coop(kd, nn, Out::Bf16, t.gemm_wave, tile, held, crate::spv::COOP_HALF, t.gemm_mfirst != 0)
                } else if t.simt == 3 {
                    pf::gemm_simt3(kd, nn, Out::Bf16, sg, t.simt_k, t.simt_r != 0, t.gemm_mfirst != 0, false)
                } else {
                    pf::gemm_simt(kd, nn, Out::Bf16, sg, t.simt == 2, t.gemm_mfirst != 0)
                }
            },
            &ranges,
            groups,
        )
    }

    /// The soft tokens of one image, projected into the language model's space: `[soft][hidden]` in the engine's 16-bit format.
    fn image_rows(&mut self, rgb: &[u8], h: usize, w: usize) -> Result<Vec<u16>> {
        let v = self.c.vision.clone().ok_or_else(|| HerbertError::Backend("this checkpoint has no vision tower".into()))?;
        if self.tower.is_none() {
            let t0 = Instant::now();
            self.tower = Some(vision::Tower::load(&self.gpu, &mut self.arena, &self.ck, v.clone(), self.c.hidden_size, &self.tuning, self.pf_sg)?);
            eprintln!("[embed] vision tower loaded in {:.2} s", t0.elapsed().as_secs_f64());
        }
        let t0 = Instant::now();
        let p = cimage::prepare_device_rgb(rgb.to_vec(), h, w, v.patch_size, v.pooling_kernel_size, IMAGE_ROWS)?;
        let t_prep = t0.elapsed().as_secs_f64();
        let hidden = self.c.hidden_size;
        let tower = self.tower.as_mut().expect("tower");
        let soft = match &p.device {
            Some(d) => tower.encode(&self.gpu, &mut self.arena, self.sg, hidden, self.b.media, &self.tuning, None, Some(d), p.grid_w, p.grid_h)?,
            None => tower.encode(&self.gpu, &mut self.arena, self.sg, hidden, self.b.media, &self.tuning, Some(&p.patches), None, p.grid_w, p.grid_h)?,
        };
        let t_tower = t0.elapsed().as_secs_f64() - t_prep;
        let bytes = self.arena.download_staged(&self.gpu, self.b.media, 0, soft * hidden * 2)?;
        if std::env::var_os("HERBERT_VK_TIMES").is_some() {
            eprintln!("[embed] image {w}×{h}: preparation {:.1} ms, tower {:.1} ms, read back {:.1} ms ({soft} soft tokens)", t_prep * 1e3, t_tower * 1e3, (t0.elapsed().as_secs_f64() - t_prep - t_tower) * 1e3);
        }
        Ok(bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect())
    }

    /// The soft tokens of one recording (mono, `rate` Hz), projected into the language model's space.
    fn audio_rows(&mut self, wave: &[f32], rate: usize) -> Result<Vec<u16>> {
        let a = self.c.audio.clone().ok_or_else(|| HerbertError::Backend("this checkpoint has no audio tower".into()))?;
        if self.audio.is_none() {
            let t0 = Instant::now();
            self.audio = Some(audio::AudioTower::load(&self.gpu, &mut self.arena, &self.ck, a, self.c.hidden_size, &self.tuning, self.pf_sg)?);
            eprintln!("[embed] audio tower loaded in {:.2} s", t0.elapsed().as_secs_f64());
        }
        // To 16 kHz as close as found to sentence-transformers' reading (librosa's soxr), not the chat's shorter filter.
        let t_rs = Instant::now();
        let wave = caudio::resample_kaiser_best(wave, rate, caudio::SAMPLE_RATE);
        let t_rs = t_rs.elapsed().as_secs_f64();
        let t_tower = Instant::now();
        if wave.len() > caudio::MAX_SAMPLES {
            return Err(HerbertError::Backend(format!(
                "{:.1} s of audio: this engine's audio tower takes {} s at most",
                wave.len() as f64 / caudio::SAMPLE_RATE as f64,
                caudio::MAX_SAMPLES / caudio::SAMPLE_RATE
            )));
        }
        let hidden = self.c.hidden_size;
        let tower = self.audio.as_mut().expect("tower");
        // The log-mel frames on the device, as Gemma 4's chat makes them, unless `HERBERT_AUDIO_CPU_MEL` asks for the host's.
        let t = if std::env::var_os("HERBERT_AUDIO_CPU_MEL").is_some() {
            let p = caudio::log_mel(&wave)?;
            tower.encode(&self.gpu, &mut self.arena, self.sg, Some(&p.features), None, None, p.frames)?
        } else {
            let pad = 160;
            if wave.len() + pad < 321 {
                return Err(HerbertError::Backend("the recording is too short: under 20 ms".into()));
            }
            let frames = (wave.len() + pad - 321) / 160 + 1;
            tower.encode(&self.gpu, &mut self.arena, self.sg, None, Some(&wave), None, frames)?
        };
        let mut out = Vec::with_capacity(t * hidden);
        let mut at = 0;
        while at < t {
            let n = (t - at).min(IMAGE_ROWS);
            tower.project(&self.gpu, self.sg, hidden, self.b.media, at, n)?;
            let bytes = self.arena.download_staged(&self.gpu, self.b.media, 0, n * hidden * 2)?;
            out.extend(bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])));
            at += n;
        }
        if std::env::var_os("HERBERT_VK_TIMES").is_some() {
            eprintln!("[embed] audio of {:.2} s at {rate} Hz: resampling {:.1} ms, tower and projection {:.1} ms ({t} soft tokens)", wave.len() as f64 / caudio::SAMPLE_RATE as f64, t_rs * 1e3, t_tower.elapsed().as_secs_f64() * 1e3);
        }
        Ok(out)
    }

    /// The vector of one input, pooled (the mean over its rows) and projected, not normalized: `ids` its tokens (`<bos>` …
    /// `<eos>` as the tokenizer writes them), each `<|image|>` or `<|audio|>` placeholder taken by the next medium of its kind
    /// in `media` and expanded as the processor does (`<|image>`, its soft tokens, `<image|>`).
    pub fn embed(&mut self, ids: &[u32], media: &[Medium]) -> Result<Vec<f32>> {
        let hidden = self.c.hidden_size;
        let (img_id, aud_id) = (self.c.vision.as_ref().map(|v| v.image_token_id), self.c.audio.as_ref().map(|a| a.audio_token_id));
        let (mut images, mut audios) = (media.iter().filter(|m| matches!(m, Medium::Image { .. })), media.iter().filter(|m| matches!(m, Medium::Audio { .. })));
        let n_img = ids.iter().filter(|&&t| Some(t) == img_id).count();
        let n_aud = ids.iter().filter(|&&t| Some(t) == aud_id).count();
        if n_img != images.clone().count() || n_aud != audios.clone().count() {
            return Err(HerbertError::Backend(format!(
                "{n_img} <|image|> and {n_aud} <|audio|> placeholders for {} images and {} recordings",
                images.clone().count(),
                audios.clone().count()
            )));
        }
        // The input embeddings, row by row: a token's row of the table times √hidden, or a medium's soft token as the tower
        // made it.
        let scale = (hidden as f32).sqrt();
        let mut x0: Vec<u16> = Vec::with_capacity(ids.len() * hidden);
        let token = |x0: &mut Vec<u16>, ck: &GemmaCheckpoint, id: u32| -> Result<()> {
            let raw = ck.row("embed_tokens.weight", id as usize, hidden)?;
            x0.extend(raw.chunks_exact(2).map(|b| f32_to_half(crate::core::bf16::bf16_to_f32(u16::from_le_bytes([b[0], b[1]])) * scale)));
            Ok(())
        };
        for &id in ids {
            if Some(id) == img_id {
                let Some(Medium::Image { rgb, h, w }) = images.next() else { unreachable!() };
                let v = self.c.vision.clone().expect("vision");
                let rows = self.image_rows(rgb, *h, *w)?;
                token(&mut x0, &self.ck, v.boi_token_id)?;
                x0.extend_from_slice(&rows);
                token(&mut x0, &self.ck, v.eoi_token_id)?;
            } else if Some(id) == aud_id {
                let Some(Medium::Audio { wave, rate }) = audios.next() else { unreachable!() };
                let a = self.c.audio.clone().expect("audio");
                let rows = self.audio_rows(wave, *rate)?;
                token(&mut x0, &self.ck, a.boa_token_id)?;
                x0.extend_from_slice(&rows);
                token(&mut x0, &self.ck, a.eoa_token_id)?;
            } else {
                token(&mut x0, &self.ck, id)?;
            }
            if x0.len() > self.cap * hidden {
                return Err(HerbertError::Backend(format!("more than {} positions", self.cap)));
            }
        }
        let rows = x0.len() / hidden;
        if rows == 0 {
            return Err(HerbertError::Backend("an empty input".into()));
        }
        let t0 = Instant::now();
        let v = self.forward(&x0, &[rows])?.remove(0);
        if std::env::var_os("HERBERT_VK_TIMES").is_some() && !media.is_empty() {
            eprintln!("[embed] the layers over {rows} rows: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(v)
    }

    /// [`Self::embed`] of several inputs of text, in order: their rows one after the other in batches of at most the buffers'
    /// rows and `emb.batch` inputs, each input attending to its own rows only (a batch gives the vectors of the inputs taken
    /// one by one).
    pub fn embed_batch(&mut self, inputs: &[&[u32]]) -> Result<Vec<Vec<f32>>> {
        let hidden = self.c.hidden_size;
        let scale = (hidden as f32).sqrt();
        let media = [self.c.vision.as_ref().map(|v| v.image_token_id), self.c.audio.as_ref().map(|a| a.audio_token_id)];
        let mut out = Vec::with_capacity(inputs.len());
        let mut i = 0;
        while i < inputs.len() {
            let (mut rows, mut j) = (0, i);
            while j < inputs.len() && j - i < self.max_inputs {
                let m = inputs[j].len();
                if m == 0 || m > self.cap {
                    return Err(HerbertError::Backend(format!("input {j}: {m} tokens, between 1 and {}", self.cap)));
                }
                if let Some(t) = inputs[j].iter().find(|&&t| media.contains(&Some(t))) {
                    return Err(HerbertError::Backend(format!("input {j}: the placeholder {t} without its medium")));
                }
                if rows + m > self.held {
                    break;
                }
                rows += m;
                j += 1;
            }
            let mut x0: Vec<u16> = Vec::with_capacity(rows * hidden);
            for &id in inputs[i..j].iter().flat_map(|x| x.iter()) {
                let raw = self.ck.row("embed_tokens.weight", id as usize, hidden)?;
                x0.extend(raw.chunks_exact(2).map(|b| f32_to_half(crate::core::bf16::bf16_to_f32(u16::from_le_bytes([b[0], b[1]])) * scale)));
            }
            let lens: Vec<usize> = inputs[i..j].iter().map(|x| x.len()).collect();
            out.extend(self.forward(&x0, &lens)?);
            i = j;
        }
        Ok(out)
    }

    /// The layers over `x0` (`[rows][hidden]`, 16-bit: the inputs of `lens` rows each, one after the other), then for each
    /// input the final norm, the mean and the projection on the host.
    fn forward(&mut self, x0: &[u16], lens: &[usize]) -> Result<Vec<Vec<f32>>> {
        let c = self.c.clone();
        let (h, inter, heads, eps, pd) = (c.hidden_size, c.intermediate_size, c.num_heads as u32, c.rms_norm_eps, c.ple_dim);
        let b = self.b;
        let sg = self.sg;
        let held = self.held;
        let rows: usize = lens.iter().sum();
        let n = lens.len();
        let offs: Vec<usize> = lens.iter().scan(0, |a, &x| {
            let o = *a;
            *a += x;
            Some(o)
        }).collect();
        self.arena.upload(&self.gpu, b.x0, 0, crate::core::bf16::as_bytes(x0))?;
        self.arena.upload(&self.gpu, b.h, 0, crate::core::bf16::as_bytes(x0))?;
        // The state words: the block's (slot 0), each input's (slot 1 + i).
        let stride = self.stride;
        let words = |rows: usize| -> Vec<u32> {
            let mut w = vec![0u32; (stride / 4) as usize];
            w[3] = rows as u32;
            w
        };
        let mut st = words(rows);
        for &m in lens {
            st.extend(words(m));
        }
        self.arena.upload(&self.gpu, b.st, 0, crate::core::bf16::as_bytes(&st))?;
        let st_of = |slot: usize| Range::part(b.st, slot as u64 * stride, stride);
        let r = rows as u32;
        let cb = self.gpu.begin(true)?;
        // One input reads the RoPE tables from its position 0 as they are; a batch has each input's rows copied from them.
        let tables = if n == 1 {
            [self.sliding_cos, self.sliding_sin, self.full_cos, self.full_sin]
        } else {
            let src = [self.sliding_cos, self.sliding_sin, self.full_cos, self.full_sin];
            for (t, (&s, &d)) in src.iter().zip(&b.rope).enumerate() {
                let row = (if t < 2 { c.head_dim } else { c.global_head_dim }) as u64;
                let regions: Vec<vk::BufferCopy> = lens.iter().zip(&offs).map(|(&m, &o)| vk::BufferCopy { src_offset: 0, dst_offset: o as u64 * row, size: m as u64 * row }).collect();
                unsafe { self.gpu.device.cmd_copy_buffer(cb, s.buf, d.buf, &regions) };
            }
            self.gpu.barrier(cb);
            b.rope
        };
        if std::env::var_os("HERBERT_VK_PROFILE").is_some() {
            if self.prof.is_none() {
                let pool = unsafe { self.gpu.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2048), None) }
                    .map_err(|e| HerbertError::Backend(format!("create_query_pool: {e}")))?;
                self.prof = Some((pool, Vec::new()));
            }
            if let Some((pool, names)) = self.prof.as_mut() {
                names.clear();
                unsafe {
                    self.gpu.device.cmd_reset_query_pool(cb, *pool, 0, 2048);
                    self.gpu.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, *pool, 0);
                }
            }
        }
        let record = |e: &mut EmbedEngine| -> Result<()> {
            let norm = |e: &mut EmbedEngine, x: Buffer, w: Buffer, y: Buffer, add: bool| -> Result<()> {
                // `x, w, y`; with `add`, `y += rms(x)·w`.
                e.run(cb, format!("enorm_{h}_{add}"), || vkn::rows_rmsnorm(h as u32, eps, true, add, sg), &[whole(x), whole(w), whole(y)], r)
            };
            let gelu_mul = |e: &mut EmbedEngine, g: Buffer, u: Buffer, out: Buffer, width: usize| -> Result<()> {
                let n = (held * width) as u32;
                e.run(cb, format!("egelu_{n}"), || gk::gelu_mul(n, false, sg), &[whole(g), whole(u), whole(out)], ((rows * width) as u32).div_ceil(256))
            };
            for l in 0..c.num_layers {
                let w = &e.layers[l];
                let (input_ln, post_attn, pre_ff, post_ff, post_ple, scalar) = (w.input_ln, w.post_attn_ln, w.pre_ff_ln, w.post_ff_ln, w.post_ple_ln, w.layer_scalar);
                let (wq, wk, wv, wo, qn, kn) = (w.q, w.k, w.v, w.o, w.q_norm, w.k_norm);
                let (wg, wu, wd, pgw, ppw, pmw) = (w.gate, w.up, w.down, w.ple_gate, w.ple_proj, w.ple_model);
                let (hd, kvh) = (c.head_dim_of(l), c.kv_heads_of(l));
                let (cos, sin, window) = if c.sliding[l] { (tables[0], tables[1], c.sliding_window as u32) } else { (tables[2], tables[3], 0) };
                // Attention.
                norm(e, b.h, input_ln, b.xn, false)?;
                e.matmul(cb, wq, b.xn, b.q, h, heads as usize * hd, rows)?;
                e.matmul(cb, wk, b.xn, b.k, h, kvh * hd, rows)?;
                e.matmul(cb, wv, b.xn, b.v, h, kvh * hd, rows)?;
                let hdu = hd as u32;
                e.run(cb, format!("ehn_{heads}_{hd}_qr"), || ek::head_norm_rope(heads, hdu, eps, true, true, sg), &[whole(b.q), whole(qn), whole(cos), whole(sin)], r * heads)?;
                let kh = kvh as u32;
                e.run(cb, format!("ehn_{kh}_{hd}_kr"), || ek::head_norm_rope(kh, hdu, eps, true, true, sg), &[whole(b.k), whole(kn), whole(cos), whole(sin)], r * kh)?;
                e.run(cb, format!("ehn_{kh}_{hd}_v"), || ek::head_norm_rope(kh, hdu, eps, false, false, sg), &[whole(b.v)], r * kh)?;
                // The tensor-core attention of the vision tower (`full`: bidirectional, `[row][kv head][hd]`), with the window
                // of the sliding layers when it hides something; else (`HERBERT_EMBED_SIMPLE_ATTN`, a device without
                // cooperative matrices) the online-softmax one.
                // The largest steps of keys (32, then 16) and the most query tiles per group (`vision.qt`, then fewer) whose
                // tiles fit the workgroup memory: the heads of 512 of the full layers take smaller ones.
                let t = &e.tuning;
                let limit = e.gpu.props.limits.max_compute_shared_memory_size;
                let fit = [32u32, 16].into_iter().flat_map(|bk| [t.vision_qt.max(1), 2, 1].into_iter().map(move |q| (bk, q))).find(|&(bk, q)| {
                    (bk * hdu / 8) % (q * 32) == 0 && crate::vk::gemma_fatc::shared_bytes(heads, kh, hdu, bk, q, false, 1, false, 1, 16) <= limit
                });
                let tc = std::env::var_os("HERBERT_EMBED_SIMPLE_ATTN").is_none() && t.gemma_sdpa != 0 && sg == 32 && t.gemm >= 1 && fit.is_some();
                // Without the tensor cores: by tiles of rows on the SIMT units (`sdpa.simt`, the bits of a row a group).
                let max = if t.sdpa_simt == 1 { 16 } else { t.sdpa_simt };
                let tiles = if t.sdpa_simt == 0 { None } else { ek::attention_tiles_rows(hdu, sg, limit, max) };
                // Each input over its own rows (its state words, its buffers bound at its first row), side by side, one
                // barrier after the last.
                let (qrow, kvrow) = ((heads as usize * hd * 2) as u64, (kvh * hd * 2) as u64);
                for (i, (&m, &o)) in lens.iter().zip(&offs).enumerate() {
                    let part = |buf: Buffer, row: u64| Range::part(buf, o as u64 * row, buf.size - o as u64 * row);
                    let ranges = [if n == 1 { whole(b.st) } else { st_of(1 + i) }, part(b.q, qrow), part(b.k, kvrow), part(b.v, kvrow), part(b.attn, qrow)];
                    let (mu, last) = (m as u32, i + 1 == n);
                    let window = if m <= window as usize + 1 { 0 } else { window };
                    if tc {
                        let (bk, qt) = fit.unwrap_or((32, 1));
                        let cap = held as u32;
                        e.run_ordered(
                            cb,
                            format!("eattntc_{heads}_{kh}_{hd}_{bk}_{qt}_{window}"),
                            || crate::vk::gemma_fatc::sdpa_tc(heads, kh, hdu, cap, window, sg, bk, qt, true, crate::spv::COOP_HALF, crate::spv::COOP_HALF, false, 1, false, false, false, false, true, 1, false, false, false, false, 0),
                            &ranges,
                            crate::vk::gemma_fatc::groups(heads, kh, mu, qt, 1, 16),
                            last,
                        )?;
                    } else if let Some(tq) = tiles {
                        e.run_ordered(cb, format!("eattnt_{heads}_{kh}_{hd}_{window}_{tq}"), || ek::attention_tiles(heads, kh, hdu, window, tq, sg), &ranges, mu.div_ceil(tq) * heads, last)?;
                    } else {
                        e.run_ordered(cb, format!("eattn_{heads}_{kh}_{hd}_{window}"), || ek::attention(heads, kh, hdu, window, sg), &ranges, mu * heads, last)?;
                    }
                }
                e.matmul(cb, wo, b.attn, b.o, heads as usize * hd, h, rows)?;
                norm(e, b.o, post_attn, b.h, true)?;
                // MLP.
                norm(e, b.h, pre_ff, b.xn, false)?;
                e.matmul(cb, wg, b.xn, b.gate, h, inter, rows)?;
                e.matmul(cb, wu, b.xn, b.up, h, inter, rows)?;
                gelu_mul(e, b.gate, b.up, b.hh, inter)?;
                e.matmul(cb, wd, b.hh, b.o, inter, h, rows)?;
                norm(e, b.o, post_ff, b.h, true)?;
                // The per-layer input: its own slice of the projection of x₀, normed, gating the layer's bottleneck.
                e.matmul(cb, pmw, b.x0, b.praw, h, pd, rows)?;
                let pn = e.ple_norm;
                let scale = 1.0 / (h as f32).sqrt();
                e.run(cb, format!("eplenorm_{pd}"), || ek::rows_rmsnorm_scaled(pd as u32, eps, scale, sg), &[whole(b.praw), whole(pn), whole(b.ple)], r)?;
                e.matmul(cb, pgw, b.h, b.pg, h, pd, rows)?;
                gelu_mul(e, b.pg, b.ple, b.pm, pd)?;
                e.matmul(cb, ppw, b.pm, b.o, pd, h, rows)?;
                e.run(cb, format!("enas_{h}"), || ek::rows_norm_add_scale(h as u32, eps, sg), &[whole(b.o), whole(post_ple), whole(b.h), whole(scalar)], r)?;
            }
            Ok(())
        };
        let recorded = record(self);
        if recorded.is_ok() {
            self.gpu.barrier(cb);
            unsafe { self.gpu.device.cmd_copy_buffer(cb, b.h.buf, b.out.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: (rows * h * 2) as u64 }]) };
            self.gpu.barrier_to_host(cb);
        }
        self.gpu.end(cb)?;
        let ran = recorded.and_then(|_| self.gpu.submit_wait(cb));
        self.gpu.free(cb);
        ran?;
        if let Some((pool, names)) = self.prof.as_ref() {
            let n = names.len() + 1;
            let mut t = vec![0u64; n];
            unsafe { self.gpu.device.get_query_pool_results(*pool, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }
                .map_err(|e| HerbertError::Backend(format!("get_query_pool_results: {e}")))?;
            let mut by: HashMap<String, (f64, usize)> = HashMap::new();
            for (i, name) in names.iter().enumerate() {
                let e = by.entry(name.clone()).or_default();
                e.0 += self.gpu.stamp_seconds(t[i], t[i + 1]);
                e.1 += 1;
            }
            let total: f64 = by.values().map(|v| v.0).sum();
            let mut list: Vec<_> = by.into_iter().collect();
            list.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
            eprintln!("[profile embed] {} dispatches, {rows} rows, GPU {:.2} ms", names.len(), total * 1e3);
            for (k, (s, c)) in list.iter().take(16) {
                eprintln!("[profile embed] {:8.2} ms {:5.1} %  ×{c:<4} {:8.1} µs each  {k}", s * 1e3, 100.0 * s / total, s * 1e6 / *c as f64);
            }
        }
        // SAFETY: `out` is mapped, `held · hidden` 16-bit values, written by the submission waited on above.
        let bytes = unsafe { std::slice::from_raw_parts(b.out.ptr as *const u8, rows * h * 2) };
        lens.iter().zip(&offs).map(|(&m, &o)| self.pool(&bytes[o * h * 2..(o + m) * h * 2], m)).collect()
    }

    /// The vector of an input from its last layer's rows (`bytes`, `rows` of 16-bit values): the final norm of each row in f32,
    /// the mean of the rows, the projection.
    fn pool(&self, bytes: &[u8], rows: usize) -> Result<Vec<f32>> {
        let (h, eps) = (self.c.hidden_size, self.c.rms_norm_eps);
        let mut mean = vec![0f64; h];
        let mut bad = 0usize;
        for row in bytes.chunks_exact(2 * h) {
            let x: Vec<f32> = row.chunks_exact(2).map(|b| half_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect();
            bad += x.iter().filter(|v| !v.is_finite()).count();
            let ms = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / h as f64;
            let inv = 1.0 / (ms + eps as f64).sqrt();
            for (i, v) in x.iter().enumerate() {
                mean[i] += *v as f64 * inv * self.final_norm[i] as f64;
            }
        }
        if bad > 0 {
            return Err(HerbertError::Backend(format!("{bad} values of the last layer are not finite (the engine's 16-bit format: {})", crate::core::half16::NAME)));
        }
        mean.iter_mut().for_each(|v| *v /= rows as f64);
        let out: Vec<f32> = self.proj.chunks_exact(h).map(|w| w.iter().zip(&mean).map(|(a, b)| *a as f64 * b).sum::<f64>() as f32).collect();
        Ok(out)
    }
}

impl Drop for EmbedEngine {
    fn drop(&mut self) {
        unsafe { self.gpu.device.device_wait_idle().ok() };
        if let Some((pool, _)) = self.prof.take() {
            unsafe { self.gpu.device.destroy_query_pool(pool, None) };
        }
        for p in &self.list {
            p.destroy(&self.gpu);
        }
        if let Some(t) = &self.tower {
            t.destroy(&self.gpu);
        }
        if let Some(t) = &self.audio {
            t.destroy(&self.gpu);
        }
        self.arena.destroy(&self.gpu);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The encoder's attention by tiles of rows on the SIMT units (`sdpa.simt=1`, the largest tile; `sdpa.simt=2`) against a
    /// row a group (`sdpa.simt=0`), the tensor-core kernel off (`gemma.sdpa=0`): two inputs of 700 tokens (past the sliding window of 512) and 37 side by side
    /// give the same embeddings, bit for bit. Needs a device and an EmbeddingGemma 2 checkpoint:
    /// `HERBERT_VK_TEST_EMBED=dir [HERBERT_VK_TEST_DEVICE=d] cargo test --release encoder_attention_tiles -- --nocapture`;
    /// fails without, unless `HERBERT_VK_TEST_NO_MODEL=1`.
    #[test]
    fn embedding_gemma_attention_tiles_same_outputs() {
        let Ok(model) = std::env::var("HERBERT_VK_TEST_EMBED") else {
            assert!(std::env::var_os("HERBERT_VK_TEST_NO_MODEL").is_some(), "HERBERT_VK_TEST_EMBED unset (HERBERT_VK_TEST_NO_MODEL=1 skips this test)");
            eprintln!("SKIPPED embedding_gemma_attention_tiles_same_outputs: HERBERT_VK_TEST_NO_MODEL set");
            return;
        };
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut ids = |n: usize| -> Vec<u32> {
            let mut v = vec![2u32];
            v.extend((0..n - 2).map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (1_000 + seed % 200_000) as u32
            }));
            v.push(1);
            v
        };
        let (a, b) = (ids(700), ids(37));
        let run = |simt: &str| -> Vec<Vec<f32>> {
            let tune = ["gemm.auto=0", "prefill.auto=0", "gemma.sdpa=0", simt];
            let o = Options {
                device: std::env::var("HERBERT_VK_TEST_DEVICE").ok(),
                subgroup: None,
                capacity: 1024,
                dump_spv: None,
                tune: tune.iter().map(|s| s.to_string()).collect(),
                profile: false,
                logits: false,
                q4_cache: Some(std::path::PathBuf::new()),
                gemm_cache: None,
            };
            let mut e = EmbedEngine::load(Path::new(&model), &o).expect("load");
            e.embed_batch(&[&a, &b]).expect("embed")
        };
        let r = run("sdpa.simt=0");
        for simt in ["sdpa.simt=1", "sdpa.simt=2"] {
            let t = run(simt);
            let same = r.iter().zip(&t).filter(|(x, y)| x.iter().map(|f| f.to_bits()).eq(y.iter().map(|f| f.to_bits()))).count();
            eprintln!("{simt}: {same} of {} embeddings identical (first values {:?} / {:?})", r.len(), &t[0][..3], &r[0][..3]);
            assert_eq!(same, r.len(), "embeddings with {simt}");
        }
    }
}
