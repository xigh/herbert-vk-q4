//! XLM-RoBERTa's encoder on the Vulkan engine: BAAI/bge-m3 (`XLMRobertaModel`, the dense vector: the first token's hidden
//! state, 1024 dimensions) and BAAI/bge-reranker-v2-m3 (`XLMRobertaForSequenceClassification`, one logit), as transformers'
//! `modeling_xlm_roberta.py` computes them, for herbert-serve's `/v1/embeddings` and `/v1/rerank`. The CUDA engine's
//! `cuda/xlmr.rs` on this engine's kernels.
//!
//! Several inputs go through the layers together (a request's inputs, as many as fit [`XlmrEngine::capacity`] rows and
//! [`MAX_INPUTS`]): their rows one after the other in one block, the GEMMs and the row kernels over the whole block, the
//! attention once per input over its own rows (the tensor-core attention of the vision tower, `full`: bidirectional, no mask,
//! its buffers bound at the input's first row), one submission. The rows of an input are those of one input alone: a batch
//! gives the vectors of the inputs taken one by one.
//!
//! The embeddings: the input's rows of the word table copied by the host from the checkpoint's mapping (its 250 002 rows stay
//! there) into a buffer in the host's memory, f32, the positions' rows (`r + padding_idx + 1`,
//! `create_position_ids_from_input_ids` of an unpadded input) copied on the device from its table, then
//! `h = LayerNorm(word + position + token_type[0])`, the word rows read over the bus. Then each of the layers, post-norm:
//!
//! `y = x·W_qkvᵀ` (one GEMM, f32 out), `q = h16((y_q + b_q)/√hd)`, `k`, `v` = `h16(y + b)`; the attention, `a` 16-bit;
//! `h = LayerNorm(a·W_oᵀ + b_o + h)`, `x = h16(h)`; `g = h16(gelu(x·W_1ᵀ + b_1))` (the exact GeLU);
//! `h = LayerNorm(g·W_2ᵀ + b_2 + h)`, `x = h16(h)`. The last layer goes on with the CLS rows alone after its attention
//! (copied apart).
//!
//! The residual `h` stays f32 from layer to layer; `h16` is the engine's 16-bit format (f16 by default). The weights: Q4_0
//! by default (`--tune xlmr.weights=q4`: the checkpoint's f32 weights rounded to bf16, then quantised at load by the Gemma
//! engine's quantiser; the GEMM's activations quantised to int8 per block of 32 along K, `gemm.q4ax=1` the default here, or
//! per row, `gemm.q4ax=0`), else 16-bit (`xlmr.weights=16`, the cooperative-matrix GEMM, f32 accumulators). A device without
//! int8 matrices takes the 16-bit ones. Against sentence-transformers in f32, 200 passages of the RAG bench: cosine 0.947 on
//! average in Q4_0 (the weights' grid: 0.948 read back into the 16-bit GEMM), 0.999998 in 16-bit.
//!
//! bge-m3's vector is row 0 of the last `h` (its `1_Pooling` is `cls`); the server normalizes it. The reranker's head on the
//! host in f32 (`RobertaClassificationHead`: `out_proj(tanh(dense(h[0])))`), its logit the score (sentence-transformers'
//! `CrossEncoder.predict` gives its sigmoid). At most `max_position_embeddings − padding_idx − 1` tokens an input (8192).
//! The sparse and ColBERT heads of bge-m3 (`sparse_linear.pt`, `colbert_linear.pt`) are not read.

use super::context::Gpu;
use super::engine::Options;
use super::gemma::batch::Q4Gemm;
use super::memory::{Arena, Buffer, Place};
use super::pipeline::{Pipeline, Range};
use super::prefill as pf;
use super::quant::quantize_q4;
use super::tuning::Tuning;
use super::types::{Emitted, Out};
use super::xlmr_kernels as xk;
use crate::core::bf16::{as_bytes, f32_to_bf16};
use crate::core::error::{HerbertError, Result};
use crate::core::half16::from_f32 as f32_to_half;
use ash::vk;
use memmap2::Mmap;
use safetensors::SafeTensors;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

/// The inputs of one batch at most (the state words of each, the CLS rows of the last layer).
pub const MAX_INPUTS: usize = 256;


fn whole(b: Buffer) -> Range {
    Range::whole(b)
}

/// What the checkpoint is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `XLMRobertaModel`: the first token's hidden state (bge-m3's dense vector).
    Embedding,
    /// `XLMRobertaForSequenceClassification` with one label: a logit (a cross-encoder reranker).
    Reranker,
}

/// The fields of `config.json` the encoder reads.
#[derive(Clone, Debug)]
pub struct XlmrConfig {
    pub kind: Kind,
    pub hidden: usize,
    pub heads: usize,
    pub layers: usize,
    pub inter: usize,
    pub eps: f32,
    pub max_positions: usize,
    pub padding_idx: usize,
    pub vocab: usize,
}

/// Whether `dir`'s `config.json` is an XLM-RoBERTa (`model_type` `xlm-roberta`, or an `XLMRoberta…` architecture).
pub fn is_xlmr(dir: &Path) -> bool {
    let Ok(v) = std::fs::read(dir.join("config.json")).map_err(|_| ()).and_then(|b| serde_json::from_slice::<Value>(&b).map_err(|_| ())) else { return false };
    v["model_type"].as_str() == Some("xlm-roberta") || v["architectures"].as_array().is_some_and(|a| a.iter().any(|x| x.as_str().is_some_and(|s| s.starts_with("XLMRoberta"))))
}

impl XlmrConfig {
    pub fn from_dir(dir: &Path) -> Result<XlmrConfig> {
        let v: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
        let n = |key: &str| v[key].as_u64().map(|x| x as usize).ok_or_else(|| HerbertError::Config(format!("config.json: no {key}")));
        let arch: Vec<&str> = v["architectures"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
        let kind = if arch.contains(&"XLMRobertaForSequenceClassification") {
            let labels = v["id2label"].as_object().map_or(v["num_labels"].as_u64().unwrap_or(2) as usize, |o| o.len());
            if labels != 1 {
                return Err(HerbertError::Config(format!("a sequence classifier of {labels} labels: a reranker has one")));
            }
            Kind::Reranker
        } else if arch.is_empty() || arch.contains(&"XLMRobertaModel") {
            Kind::Embedding
        } else {
            return Err(HerbertError::Config(format!("architectures {arch:?}: XLMRobertaModel (embedding) or XLMRobertaForSequenceClassification (reranker)")));
        };
        if let Some(a) = v["hidden_act"].as_str().filter(|a| *a != "gelu") {
            return Err(HerbertError::Config(format!("hidden_act {a:?}: the encoder computes gelu")));
        }
        if let Some(p) = v["position_embedding_type"].as_str().filter(|p| *p != "absolute") {
            return Err(HerbertError::Config(format!("position_embedding_type {p:?}: the encoder computes absolute")));
        }
        Ok(XlmrConfig {
            kind,
            hidden: n("hidden_size")?,
            heads: n("num_attention_heads")?,
            layers: n("num_hidden_layers")?,
            inter: n("intermediate_size")?,
            eps: v["layer_norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            max_positions: n("max_position_embeddings")?,
            padding_idx: v["pad_token_id"].as_u64().unwrap_or(1) as usize,
            vocab: n("vocab_size")?,
        })
    }

    /// The tokens of one input at most: the positions past the padding's.
    pub fn max_tokens(&self) -> usize {
        self.max_positions - self.padding_idx - 1
    }
}

/// The checkpoint's tensors, mapped: read as f32 when taken, under the base model's names (`roberta.` dropped).
struct Tensors {
    maps: Vec<Mmap>,
    at: HashMap<String, (usize, usize, usize, safetensors::Dtype, Vec<usize>)>,
}

impl Tensors {
    fn open(dir: &Path) -> Result<Tensors> {
        let index = dir.join("model.safetensors.index.json");
        let shards: Vec<String> = if index.exists() {
            let v: Value = serde_json::from_slice(&std::fs::read(&index)?)?;
            let mut s: Vec<String> = v["weight_map"].as_object().map(|o| o.values().filter_map(Value::as_str).map(String::from).collect()).unwrap_or_default();
            s.sort();
            s.dedup();
            s
        } else {
            vec!["model.safetensors".into()]
        };
        let (mut maps, mut at) = (Vec::new(), HashMap::new());
        for shard in &shards {
            let file = std::fs::File::open(dir.join(shard)).map_err(|e| HerbertError::ModelLoad(format!("{shard}: {e}")))?;
            // SAFETY: read-only mapping of a file nobody modifies meanwhile.
            let mapped = unsafe { Mmap::map(&file) }.map_err(|e| HerbertError::ModelLoad(format!("{shard}: {e}")))?;
            let st = SafeTensors::deserialize(&mapped[..])?;
            for (name, view) in st.tensors() {
                let start = view.data().as_ptr() as usize - mapped.as_ptr() as usize;
                let key = name.strip_prefix("roberta.").unwrap_or(&name).to_string();
                at.insert(key, (maps.len(), start, start + view.data().len(), view.dtype(), view.shape().to_vec()));
            }
            drop(st);
            maps.push(mapped);
        }
        Ok(Tensors { maps, at })
    }

    /// Elements `from..from + len` of `name` (row-major) in f32, checked against its size.
    fn range(&self, name: &str, from: usize, len: usize) -> Result<Vec<f32>> {
        let (shard, start, end, dtype, _) = self.at.get(name).ok_or_else(|| HerbertError::ModelLoad(format!("missing tensor {name}")))?;
        let size = match dtype {
            safetensors::Dtype::F32 => 4,
            safetensors::Dtype::F16 | safetensors::Dtype::BF16 => 2,
            d => return Err(HerbertError::ModelLoad(format!("{name}: dtype {d:?}"))),
        };
        if (from + len) * size > end - start {
            return Err(HerbertError::ModelLoad(format!("{name}: {} elements, {} asked", (end - start) / size, from + len)));
        }
        let b = &self.maps[*shard][start + from * size..start + (from + len) * size];
        Ok(match dtype {
            safetensors::Dtype::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            safetensors::Dtype::F16 => b.chunks_exact(2).map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect(),
            _ => b.chunks_exact(2).map(|c| crate::core::bf16::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        })
    }

    /// [`Tensors::range`] written into `out` (`len` f32), a plain copy when the tensor is f32.
    fn range_into(&self, name: &str, from: usize, out: &mut [f32]) -> Result<()> {
        let len = out.len();
        match self.at.get(name) {
            Some((shard, start, end, safetensors::Dtype::F32, _)) if (from + len) * 4 <= end - start => {
                let b = &self.maps[*shard][start + from * 4..start + (from + len) * 4];
                // SAFETY: `out` holds `len` f32, `b` the `4·len` bytes of as many little-endian f32.
                unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), out.as_mut_ptr() as *mut u8, 4 * len) };
                Ok(())
            }
            _ => {
                out.copy_from_slice(&self.range(name, from, len)?);
                Ok(())
            }
        }
    }

    /// The whole of `name`, which must hold `len` elements.
    fn full(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let n: usize = self.at.get(name).map(|e| e.4.iter().product()).unwrap_or(0);
        if n != len {
            return Err(HerbertError::ModelLoad(format!("{name}: {n} elements, {len} expected")));
        }
        self.range(name, 0, len)
    }
}

/// Weight `at` (row-major) back from the Q4_0 bytes of [`quantize_q4`] (`so` the scales' offset), as the kernels read it.
fn q4_at(bytes: &[u8], so: usize, at: usize) -> f32 {
    let (blk, t) = (at / 32, at % 32);
    let byte = bytes[16 * blk + 4 * (t / 8) + t % 4];
    let nib = if t % 8 >= 4 { byte >> 4 } else { byte & 15 } as i32;
    let q = if nib >= 8 { nib - 16 } else { nib };
    q as f32 * crate::core::half16::to_f32(u16::from_le_bytes([bytes[so + 2 * blk], bytes[so + 2 * blk + 1]]))
}

/// A projection's weights on the device: 16-bit `[out][in]`, or their Q4_0 copy (its bytes, the scales' offset).
#[derive(Clone, Copy)]
enum W {
    Half(Buffer),
    Q4(Buffer, u64),
}

/// One layer's weights: the matrices, the f32 vectors.
struct Layer {
    w_qkv: W,
    b_qkv: Buffer,
    w_o: W,
    b_o: Buffer,
    ln1_g: Buffer,
    ln1_b: Buffer,
    w_1: W,
    b_1: Buffer,
    w_2: W,
    b_2: Buffer,
    ln2_g: Buffer,
    ln2_b: Buffer,
}

/// The buffers of a block of up to `held` rows.
#[derive(Clone, Copy)]
struct Bufs {
    /// The state words: the block's (`[_, _, _, rows]`), the CLS rows', then each input's (`[_, _, _, rows, rows]`), `stride`
    /// bytes apart.
    st: Buffer,
    /// The residual, f32 `[held][hidden]`, and the CLS rows' of the last layer.
    h: Buffer,
    hc: Buffer,
    /// The GEMMs' 16-bit input, `[held][hidden]`.
    x: Buffer,
    /// The GEMMs' f32 output, `[held][max(3·hidden, inter)]`.
    y: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    /// The attention's output, and the CLS rows' of the last layer.
    attn: Buffer,
    ac: Buffer,
    /// The MLP's 16-bit activation, `[held][inter]`.
    g: Buffer,
    /// The Q4 GEMM's quantised activations and their scales.
    xq: Option<(Buffer, Buffer)>,
    /// The rows of the word table of a batch, f32 `[held][hidden]`, in the host's memory (the host writes them, the
    /// embeddings' LayerNorm reads them over the bus).
    words: Buffer,
    /// The CLS rows of the last layer read back, in the host's (cached) memory.
    out: Buffer,
}

/// The reranker's head, on the host in f32.
struct Head {
    dense_w: Vec<f32>,
    dense_b: Vec<f32>,
    out_w: Vec<f32>,
    out_b: f32,
}

pub struct XlmrEngine {
    pub c: XlmrConfig,
    gpu: Gpu,
    arena: Arena,
    t: Tensors,
    tuning: Tuning,
    sg: u32,
    pf_sg: u32,
    /// Rows of the block's buffers (a multiple of 64), and the tokens of one input at most.
    held: usize,
    cap: usize,
    /// The position table (`[max_positions][hidden]`), the token type's row and the embeddings' LayerNorm, f32 on the device.
    positions: Buffer,
    token_type: Buffer,
    emb_ln: (Buffer, Buffer),
    layers: Vec<Layer>,
    b: Bufs,
    stride: u64,
    head: Option<Head>,
    q4: bool,
    /// The inputs of one batch at most (`--tune xlmr.batch=N`, default [`MAX_INPUTS`]; 1: one by one).
    max_inputs: usize,
    list: Vec<Pipeline>,
    by_key: HashMap<String, usize>,
    /// `HERBERT_VK_PROFILE=1`: a GPU timestamp after every dispatch of a batch, a table per kernel after it.
    prof: Option<(vk::QueryPool, Vec<String>)>,
    pub load_seconds: f64,
    /// The tokens and inputs encoded so far, and the batches.
    pub tokens: usize,
    pub inputs: usize,
    pub batches: usize,
}

impl XlmrEngine {
    pub fn load(dir: &Path, o: &Options) -> Result<XlmrEngine> {
        let t0 = Instant::now();
        crate::core::progress::begin();
        crate::core::progress::stage("device", 0.0, 0.1);
        let c = XlmrConfig::from_dir(dir)?;
        let (h, heads, inter) = (c.hidden, c.heads, c.inter);
        let hd = h / heads;
        if h % heads != 0 || hd % 32 != 0 || h % 256 != 0 || inter % 256 != 0 {
            return Err(HerbertError::Config(format!("hidden {h}, {heads} heads, MLP {inter}: not served by this encoder")));
        }
        // `xlmr.weights` is this encoder's; the rest goes to the engine's tuning. The Q4 GEMM's activations per block of 32 by
        // default (`gemm.q4ax`) unless the command line says otherwise.
        let (mut q4, mut q4sim) = (true, false);
        // The projections in Q4_0 (`xlmr.q4roles`, of `qkv,o,up,down`; all by default): the others 16-bit, for a measurement.
        let mut roles = [true; 4];
        let mut max_inputs = MAX_INPUTS;
        let mut tune = Vec::new();
        for t in &o.tune {
            match t.split_once('=') {
                // `emb.weights`: the encoders' common name (Qwen3, EmbeddingGemma 2, XLM-RoBERTa), `xlmr.weights` its alias.
                Some(("xlmr.weights" | "emb.weights", v)) => {
                    q4 = match v {
                        "q4" | "4" => true,
                        "16" | "f16" | "bf16" => false,
                        // The Q4_0 weights read back and kept 16-bit (the 16-bit GEMM): the quantiser's error without the
                        // int8 activations, for a measurement.
                        "q4sim" => {
                            q4sim = true;
                            false
                        }
                        _ => return Err(HerbertError::Config(format!("--tune {t}: q4 or 16"))),
                    }
                }
                Some(("xlmr.q4roles", v)) => {
                    roles = [false; 4];
                    for r in v.split(',').filter(|r| !r.is_empty()) {
                        let i = ["qkv", "o", "up", "down"].iter().position(|x| *x == r).ok_or_else(|| HerbertError::Config(format!("--tune {t}: qkv, o, up, down")))?;
                        roles[i] = true;
                    }
                }
                Some(("xlmr.batch", v)) => max_inputs = v.parse::<usize>().ok().filter(|n| (1..=MAX_INPUTS).contains(n)).ok_or_else(|| HerbertError::Config(format!("--tune {t}: 1 to {MAX_INPUTS}")))?,
                _ => tune.push(t.clone()),
            }
        }
        if !tune.iter().any(|t| t.starts_with("gemm.q4ax=")) {
            tune.insert(0, "gemm.q4ax=1".into());
        }
        let gpu = Gpu::open(o.device.as_deref(), o.subgroup)?;
        eprintln!("[vulkan] {}", gpu.summary());
        // AMD (RX 9060 XT, Windows): the Q4 GEMM's blocks of 1 024 rows and more on 2 × 2 subgroups of 2 × 2 tiles (200 passages
        // of the bench: 2.12 s against 5.91 with the default 42242, 2.63 with the 16-bit GEMM; 24222 2.28, 42222 2.37, 44222 2.41;
        // 44224's pipeline is refused by the driver). The RTX 4080 keeps 42242 (2.18 s against 2.29 for 22222).
        if gpu.props.vendor_id == super::context::VENDOR_AMD && !tune.iter().any(|t| t.starts_with("gemm.s8k=")) {
            tune.insert(0, "gemm.s8k=22222".into());
        }
        // NVIDIA: the blocks of 1 024 rows and more on 2 × 2 subgroups of 2 × 4 tiles (RTX 4080, bge-m3 Q4, 64 passages of the
        // common bench a request, two interleaved pairs: 217.5 ms against 220.5 with 42242; 44222 243, 24242 229, 42222 260,
        // 42442 486, 24222 244).
        if gpu.props.vendor_id == super::context::VENDOR_NVIDIA && !tune.iter().any(|t| t.starts_with("gemm.s8k=")) {
            tune.insert(0, "gemm.s8k=22242".into());
        }
        let mut arena = Arena::new(&gpu)?;
        let tuning = Tuning::for_device(&gpu, &tune, h as u32)?;
        let sg = gpu.subgroup;
        // The prefill's subgroup: the lanes of the device's half matrices, 32 on 16 × 16 × 16 ones (a device of 64 that offers 32,
        // the RX 9060 XT), 16 on the 8 × 16 × 16 ones of ANV on Xe2 (the G31: its attention on the tensor cores at 16 lanes, bge-m3
        // 220 texts 18.4 → 5.4 s against the SIMT one, cosine min 0.99993 to sentence-transformers').
        let wave = if gpu.coopmat_half_tiles.contains(&(16, 16, 16)) { 32 } else { 16 };
        let pf_sg = match tuning.prefill_sg {
            0 if sg != wave && gpu.coopmat && gpu.require_subgroup && (gpu.min_subgroup..=gpu.max_subgroup).contains(&wave) => wave,
            0 => sg,
            n => n,
        };
        let cap = o.capacity.min(c.max_tokens()).max(1);
        // The rows of a batch: `--ctx`'s. Batches of 8 192 rows at `--ctx 2048` (a `xlmr.rows` tried): bge-m3 Q4, 2 048 passages
        // of the common bench by requests of 64, client on another host, 258.7 passages/s against 261.4, 290 MiB more on the device.
        let held = cap.div_ceil(64) * 64;
        // Q4_0 when the device runs the Q4 GEMM on every shape, small blocks and large.
        let shapes = [(h, 3 * h), (h, h), (h, inter), (inter, h)];
        if q4 && !shapes.iter().all(|&(k, n)| [64u32, 1024].iter().all(|&m| Q4Gemm::new(&tuning, &gpu, pf_sg, k as u32, n as u32, m).is_some())) {
            eprintln!("[xlmr] the Q4 GEMM does not run here (int8 matrices: {}, gemm.s8 {}, gemm.q4 {}): 16-bit weights", gpu.int8_mm(), tuning.gemm_s8, tuning.gemm_q4);
            q4 = false;
        }
        if !q4 && (tuning.gemm == 0 || h % 64 != 0) {
            eprintln!("[xlmr] the 16-bit GEMM on the vector units (gemm {})", tuning.gemm);
        }
        let t = Tensors::open(dir)?;
        let up_f32 = |arena: &mut Arena, v: &[f32]| arena.alloc_with(&gpu, as_bytes(v), Place::Device);
        let mut ss = (0f64, 0f64);
        let mut weight = |arena: &mut Arena, role: usize, v: &[f32], n: usize, k: usize| -> Result<W> {
            if q4 && roles[role] {
                let raw: Vec<u16> = v.iter().map(|&x| f32_to_bf16(x)).collect();
                let (bytes, so, sw, se) = quantize_q4(as_bytes(&raw), n, k);
                ss.0 += sw;
                ss.1 += se;
                Ok(W::Q4(arena.alloc_with(&gpu, &bytes, Place::Device)?, so))
            } else if q4sim && roles[role] {
                let raw: Vec<u16> = v.iter().map(|&x| f32_to_bf16(x)).collect();
                let (bytes, so, sw, se) = quantize_q4(as_bytes(&raw), n, k);
                ss.0 += sw;
                ss.1 += se;
                let half: Vec<u16> = (0..n * k).map(|at| f32_to_half(q4_at(&bytes, so as usize, at))).collect();
                Ok(W::Half(arena.alloc_with(&gpu, as_bytes(&half), Place::Device)?))
            } else {
                let half: Vec<u16> = v.iter().map(|&x| f32_to_half(x)).collect();
                Ok(W::Half(arena.alloc_with(&gpu, as_bytes(&half), Place::Device)?))
            }
        };
        let mut layers = Vec::with_capacity(c.layers);
        for l in 0..c.layers {
            crate::core::progress::stage("weights", 0.1 + 0.85 * l as f32 / c.layers as f32, 0.1 + 0.85 * (l + 1) as f32 / c.layers as f32);
            let p = format!("encoder.layer.{l}.");
            let f = |name: &str, len: usize| t.full(&format!("{p}{name}"), len);
            let mut wqkv = f("attention.self.query.weight", h * h)?;
            wqkv.extend(f("attention.self.key.weight", h * h)?);
            wqkv.extend(f("attention.self.value.weight", h * h)?);
            let mut bqkv = f("attention.self.query.bias", h)?;
            bqkv.extend(f("attention.self.key.bias", h)?);
            bqkv.extend(f("attention.self.value.bias", h)?);
            let a = &mut arena;
            layers.push(Layer {
                w_qkv: weight(a, 0, &wqkv, 3 * h, h)?,
                b_qkv: up_f32(a, &bqkv)?,
                w_o: weight(a, 1, &f("attention.output.dense.weight", h * h)?, h, h)?,
                b_o: up_f32(a, &f("attention.output.dense.bias", h)?)?,
                ln1_g: up_f32(a, &f("attention.output.LayerNorm.weight", h)?)?,
                ln1_b: up_f32(a, &f("attention.output.LayerNorm.bias", h)?)?,
                w_1: weight(a, 2, &f("intermediate.dense.weight", inter * h)?, inter, h)?,
                b_1: up_f32(a, &f("intermediate.dense.bias", inter)?)?,
                w_2: weight(a, 3, &f("output.dense.weight", h * inter)?, h, inter)?,
                b_2: up_f32(a, &f("output.dense.bias", h)?)?,
                ln2_g: up_f32(a, &f("output.LayerNorm.weight", h)?)?,
                ln2_b: up_f32(a, &f("output.LayerNorm.bias", h)?)?,
            });
        }
        let weights = arena.device_bytes;
        let positions = up_f32(&mut arena, &t.full("embeddings.position_embeddings.weight", c.max_positions * h)?)?;
        let token_type = up_f32(&mut arena, &t.range("embeddings.token_type_embeddings.weight", 0, h)?)?;
        let emb_ln = (up_f32(&mut arena, &t.full("embeddings.LayerNorm.weight", h)?)?, up_f32(&mut arena, &t.full("embeddings.LayerNorm.bias", h)?)?);
        let head = match c.kind {
            Kind::Embedding => None,
            Kind::Reranker => Some(Head {
                dense_w: t.full("classifier.dense.weight", h * h)?,
                dense_b: t.full("classifier.dense.bias", h)?,
                out_w: t.full("classifier.out_proj.weight", h)?,
                out_b: t.full("classifier.out_proj.bias", 1)?[0],
            }),
        };
        let stride = gpu.props.limits.min_storage_buffer_offset_alignment.max(64);
        let rows = held as u64;
        let mut a = |n: u64| arena.alloc(&gpu, n, Place::Device);
        let wide = (3 * h).max(inter) as u64;
        let (hh, ii) = (h as u64, inter as u64);
        let b = Bufs {
            st: a((2 + MAX_INPUTS as u64) * stride)?,
            h: a(rows * hh * 4)?,
            hc: a(rows * hh * 4)?,
            x: a(rows * hh * 2)?,
            y: a(rows * wide * 4)?,
            q: a(rows * hh * 2)?,
            k: a(rows * hh * 2)?,
            v: a(rows * hh * 2)?,
            attn: a(rows * hh * 2)?,
            ac: a(rows * hh * 2)?,
            g: a(rows * ii * 2)?,
            xq: if q4 && roles.iter().any(|&r| r) { Some((a(rows * ii)?, a((rows * 8).max(rows.next_multiple_of(16) * (ii / 32) * 4))?)) } else { None },
            words: arena.alloc(&gpu, rows * hh * 4, Place::Host)?,
            out: arena.alloc(&gpu, MAX_INPUTS as u64 * hh * 4, Place::Host)?,
        };
        if b.words.ptr.is_null() || b.out.ptr.is_null() {
            return Err(HerbertError::Backend("the words' buffer in the host's memory is not mapped".into()));
        }
        let load_seconds = t0.elapsed().as_secs_f64();
        let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
        eprintln!(
            "[xlmr] {:?}: {} layers, hidden {h}, {heads} heads of {hd}, MLP {inter}; weights {}{}, {:.0} MiB; {:.0} MiB of buffers for {held} rows and {max_inputs} inputs a batch, {cap} tokens an input; the word table ({} rows) stays mapped on the host; loaded in {load_seconds:.1} s",
            c.kind,
            c.layers,
            if q4 { "Q4_0" } else if q4sim { "Q4_0 read back to 16 bits" } else { crate::core::half16::NAME },
            if q4 || q4sim { format!(" (relative RMS error {:.2e}, activations int8 {})", (ss.1 / ss.0.max(f64::MIN_POSITIVE)).sqrt(), if tuning.gemm_q4_ax != 0 { "per block of 32" } else { "per row" }) } else { String::new() },
            mib(weights),
            mib(arena.device_bytes - weights),
            c.vocab
        );
        if (q4 || q4sim) && roles != [true; 4] {
            let kept: Vec<&str> = ["qkv", "o", "up", "down"].iter().zip(roles).filter(|(_, r)| !r).map(|(n, _)| *n).collect();
            eprintln!("[xlmr] 16-bit projections kept: {}", kept.join(", "));
        }
        eprintln!("[vulkan] {}", arena.describe(&gpu));
        crate::core::progress::stage("ready", 0.95, 1.0);
        Ok(XlmrEngine {
            c,
            gpu,
            arena,
            t,
            tuning,
            sg,
            pf_sg,
            held,
            cap,
            positions,
            token_type,
            emb_ln,
            layers,
            b,
            stride,
            head,
            q4,
            max_inputs,
            list: Vec::new(),
            by_key: HashMap::new(),
            prof: None,
            load_seconds,
            tokens: 0,
            inputs: 0,
            batches: 0,
        })
    }

    /// The tokens of one input at most.
    pub fn capacity(&self) -> usize {
        self.cap
    }

    pub fn check_device(&self) -> Result<()> {
        self.gpu.check()
    }

    /// The embedding model's vector (not normalized), `None` for a reranker.
    pub fn embedding_dim(&self) -> Option<usize> {
        (self.c.kind == Kind::Embedding).then_some(self.c.hidden)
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
            if names.len() < 4095 {
                names.push(self.list[i].name.clone());
                unsafe { self.gpu.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *pool, names.len() as u32) };
            }
        }
        Ok(())
    }

    /// `y[rows][n] = x[rows][k]·wᵀ` in f32, the rows read from `st`: the Q4 GEMM (the rows of `x` quantised first), or the
    /// 16-bit one (cooperative matrices when the tuning has them).
    #[allow(clippy::too_many_arguments)]
    fn matmul(&mut self, cb: vk::CommandBuffer, st: Range, w: W, x: Buffer, y: Buffer, k: usize, n: usize, rows: usize) -> Result<()> {
        let (kd, nn, m) = (k as u32, n as u32, rows as u32);
        match w {
            W::Q4(qb, so) => {
                let p = Q4Gemm::new(&self.tuning, &self.gpu, self.pf_sg, kd, nn, m).ok_or_else(|| HerbertError::Backend(format!("the Q4 GEMM {k} × {n} on {rows} rows")))?.with_out(Out::F32);
                let (xq, xs) = self.b.xq.expect("q4 scratch");
                self.run(cb, format!("x{}", p.quant_key()), || p.quant(), &[whole(x), whole(xq), whole(xs)], m)?;
                let ranges = [st, Range::part(qb, 0, so), whole(xq), whole(y), whole(xs), Range::part(qb, so, qb.size - so)];
                self.run(cb, format!("x{}", p.gemm_key()), || p.gemm(), &ranges, p.groups(m))
            }
            W::Half(wb) => {
                let t = self.tuning.clone();
                let (sg, held) = (self.pf_sg, self.held as u32);
                let coop = t.gemm >= 1;
                let tile = t.coop_for(kd, nn);
                let (key, groups) = if coop { (format!("xgc_{kd}x{nn}_{held}"), pf::gemm_coop_groups(m, nn, tile)) } else { (format!("xgs_{kd}x{nn}"), pf::gemm_simt_groups(m, nn)) };
                let mut ranges = vec![st, whole(wb), whole(x), whole(y)];
                if coop && tile.stage > 0 {
                    ranges.extend([whole(x), whole(wb)]);
                }
                self.run(
                    cb,
                    key,
                    || {
                        if coop {
                            pf::gemm_coop(kd, nn, Out::F32, t.gemm_wave, tile, held, crate::spv::COOP_HALF, t.gemm_mfirst != 0)
                        } else {
                            pf::gemm_simt(kd, nn, Out::F32, sg, t.simt == 2, t.gemm_mfirst != 0)
                        }
                    },
                    &ranges,
                    groups,
                )
            }
        }
    }

    /// The last layer's hidden state of the first token (`<s>`, the CLS) of each input, f32: `inputs` the tokens of each,
    /// special tokens included. Inputs go by batches of at most [`Self::capacity`] rows and [`MAX_INPUTS`] inputs.
    pub fn encode_cls(&mut self, inputs: &[&[u32]]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(inputs.len());
        let mut i = 0;
        while i < inputs.len() {
            let (mut rows, mut j) = (0, i);
            while j < inputs.len() && j - i < self.max_inputs {
                let m = inputs[j].len();
                if m == 0 || m > self.cap {
                    return Err(HerbertError::Backend(format!("input {j}: {m} tokens, between 1 and {}", self.cap)));
                }
                if rows + m > self.held {
                    break;
                }
                rows += m;
                j += 1;
            }
            out.extend(self.batch(&inputs[i..j])?);
            i = j;
        }
        Ok(out)
    }

    /// One batch through the layers: the CLS rows of `inputs`, whose rows fit the block.
    fn batch(&mut self, inputs: &[&[u32]]) -> Result<Vec<Vec<f32>>> {
        let c = self.c.clone();
        let (h, inter, heads) = (c.hidden, c.inter, c.heads as u32);
        let hd = (h / c.heads) as u32;
        let n = inputs.len();
        let offs: Vec<usize> = inputs.iter().scan(0, |a, x| {
            let o = *a;
            *a += x.len();
            Some(o)
        }).collect();
        let total: usize = inputs.iter().map(|x| x.len()).sum();
        let b = self.b;
        // The rows of the word table, f32, written by the host into `words`; the positions' rows copied on the device into `h`
        // (`padding_idx + 1 ..` for each input); then `h = LayerNorm(words + type + h)`.
        let t_host = Instant::now();
        // SAFETY: `words` is mapped, `held · hidden` f32, and the device reads it only after this write (the submission).
        let dst = unsafe { std::slice::from_raw_parts_mut(b.words.ptr as *mut f32, self.held * h) };
        for (r, &id) in inputs.iter().flat_map(|x| x.iter()).enumerate() {
            if id as usize >= c.vocab {
                return Err(HerbertError::Backend(format!("token {id} past the vocabulary of {}", c.vocab)));
            }
            self.t.range_into("embeddings.word_embeddings.weight", id as usize * h, &mut dst[r * h..(r + 1) * h])?;
        }
        // The state words: the block's, the CLS rows', each input's.
        let words_of = |rows: usize| -> Vec<u32> {
            let mut w = vec![0u32; (self.stride / 4) as usize];
            w[3] = rows as u32;
            w[4] = rows as u32;
            w
        };
        let mut st = words_of(total);
        st.extend(words_of(n));
        for x in inputs {
            st.extend(words_of(x.len()));
        }
        self.arena.upload(&self.gpu, b.st, 0, as_bytes(&st))?;
        let stride = self.stride;
        let st_of = |slot: usize| Range::part(b.st, slot as u64 * stride, stride);
        let (st_all, st_cls) = (st_of(0), st_of(1));
        let cb = self.gpu.begin(true)?;
        if std::env::var_os("HERBERT_VK_PROFILE").is_some() {
            if self.prof.is_none() {
                let pool = unsafe { self.gpu.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(4096), None) }
                    .map_err(|e| HerbertError::Backend(format!("create_query_pool: {e}")))?;
                self.prof = Some((pool, Vec::new()));
            }
            if let Some((pool, names)) = self.prof.as_mut() {
                names.clear();
                unsafe {
                    self.gpu.device.cmd_reset_query_pool(cb, *pool, 0, 4096);
                    self.gpu.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, *pool, 0);
                }
            }
        }
        let record = |e: &mut XlmrEngine| -> Result<()> {
            let (eps, sg) = (c.eps, e.sg);
            let hu = h as u32;
            let ln = |e: &mut XlmrEngine, t: Buffer, bias: Buffer, g: Buffer, beta: Buffer, res: Buffer, rows: usize| -> Result<()> {
                e.run(cb, format!("xln_{hu}"), || xk::add_ln(hu, eps, sg), &[whole(t), whole(bias), whole(g), whole(beta), whole(res), whole(b.x)], rows as u32)
            };
            let row32 = (h * 4) as u64;
            let first = (c.padding_idx + 1) as u64 * row32;
            let regions: Vec<vk::BufferCopy> = inputs.iter().zip(&offs).map(|(x, &o)| vk::BufferCopy { src_offset: first, dst_offset: o as u64 * row32, size: x.len() as u64 * row32 }).collect();
            unsafe { e.gpu.device.cmd_copy_buffer(cb, e.positions.buf, b.h.buf, &regions) };
            e.gpu.barrier(cb);
            ln(e, b.words, e.token_type, e.emb_ln.0, e.emb_ln.1, b.h, total)?;
            // The tensor-core attention of the vision tower (`full`), the largest steps of keys and query tiles a group whose
            // tiles fit the workgroup memory; else (a device without cooperative matrices) the online-softmax one.
            let t = &e.tuning;
            let limit = e.gpu.props.limits.max_compute_shared_memory_size;
            // The query tiles are `tsg / 2` rows (`sdpa_tc`'s `tm`): 16 at 32 lanes on 16 × 16 × 16 matrices, 8 at 16 lanes on the
            // 8 × 16 × 16 ones (ANV on Xe2), as Gemma's prefill attention (`batch::tc_wave`).
            let tsg = e.pf_sg;
            let tm = tsg / 2;
            let fit = [32u32, 16].into_iter().flat_map(|bk| [t.vision_qt.max(1), 2, 1].into_iter().map(move |q| (bk, q))).find(|&(bk, q)| {
                (bk * hd / 8) % (q * tsg) == 0 && crate::vk::gemma_fatc::shared_bytes(heads, heads, hd, bk, q, false, 1, false, 1, tm) <= limit
            });
            // At the lanes of the device's matrices (the prefill's subgroup): 32 on 16 × 16 × 16 ones (32 on a device of 64 that offers
            // it, the RX 9060 XT), 16 on the 8 × 16 × 16 ones ANV offers on Xe2 (`prefill.sg=16`); else the online-softmax one. At 32
            // lanes without 16 × 16 × 16 matrices the G31 gave vectors at cosine 0.19 to sentence-transformers' on every input longer
            // than a tile (2026-12-11).
            let wave = if e.gpu.coopmat_half_tiles.contains(&(16, 16, 16)) { 32 } else { 16 };
            let tc = t.gemma_sdpa != 0 && tsg == wave && t.gemm >= 1 && e.gpu.coopmat && fit.is_some();
            // Without the tensor cores: by tiles of rows on the SIMT units (`sdpa.simt`, the bits of a row a group).
            let max = if t.sdpa_simt == 1 { 16 } else { t.sdpa_simt };
            let tiles = if t.sdpa_simt == 0 { None } else { crate::vk::embgemma_kernels::attention_tiles_rows(hd, sg, e.gpu.props.limits.max_compute_shared_memory_size, max) };
            let last = e.layers.len() - 1;
            for li in 0..e.layers.len() {
                let l = &e.layers[li];
                let (w_qkv, b_qkv, w_o, b_o, ln1_g, ln1_b, w_1, b_1, w_2, b_2, ln2_g, ln2_b) = (l.w_qkv, l.b_qkv, l.w_o, l.b_o, l.ln1_g, l.ln1_b, l.w_1, l.b_1, l.w_2, l.b_2, l.ln2_g, l.ln2_b);
                e.matmul(cb, st_all, w_qkv, b.x, b.y, h, 3 * h, total)?;
                let w3 = 3 * hu;
                let scale = 1.0 / (hd as f32).sqrt();
                e.run(cb, format!("xsplit_{hu}"), || xk::qkv_split(hu, scale, sg), &[st_all, whole(b.y), whole(b_qkv), whole(b.q), whole(b.k), whole(b.v)], (total as u32 * w3).div_ceil(256))?;
                for (i, x) in inputs.iter().enumerate() {
                    let off = (offs[i] * h * 2) as u64;
                    let part = |buf: Buffer| Range::part(buf, off, buf.size - off);
                    let ranges = [st_of(2 + i), part(b.q), part(b.k), part(b.v), part(b.attn)];
                    let m = x.len() as u32;
                    // The inputs' attentions side by side (disjoint rows), the barrier after the last.
                    let barrier = i + 1 == n;
                    if tc {
                        let (bk, qt) = fit.unwrap_or((32, 1));
                        let held = e.held as u32;
                        e.run_ordered(
                            cb,
                            format!("xattntc_{heads}_{hd}_{bk}_{qt}"),
                            || crate::vk::gemma_fatc::sdpa_tc(heads, heads, hd, held, 0, tsg, bk, qt, true, crate::spv::COOP_HALF, crate::spv::COOP_HALF, false, 1, false, false, false, false, true, 1, false, false, false, false, 0),
                            &ranges,
                            crate::vk::gemma_fatc::groups(heads, heads, m, qt, 1, tm),
                            barrier,
                        )?;
                    } else if let Some(tq) = tiles {
                        e.run_ordered(cb, format!("xattnt_{heads}_{hd}_{tq}"), || crate::vk::embgemma_kernels::attention_tiles(heads, heads, hd, 0, tq, sg), &ranges, m.div_ceil(tq) * heads, barrier)?;
                    } else {
                        e.run_ordered(cb, format!("xattn_{heads}_{hd}"), || crate::vk::embgemma_kernels::attention(heads, heads, hd, 0, sg), &ranges, m * heads, barrier)?;
                    }
                }
                // After the last layer's attention, only the CLS rows go on: copied apart, then the rest of the layer on them.
                let (a_in, res, stx, rows) = if li == last {
                    let (row16, row32) = ((h * 2) as u64, (h * 4) as u64);
                    let r16: Vec<vk::BufferCopy> = offs.iter().enumerate().map(|(i, &o)| vk::BufferCopy { src_offset: o as u64 * row16, dst_offset: i as u64 * row16, size: row16 }).collect();
                    let r32: Vec<vk::BufferCopy> = offs.iter().enumerate().map(|(i, &o)| vk::BufferCopy { src_offset: o as u64 * row32, dst_offset: i as u64 * row32, size: row32 }).collect();
                    unsafe {
                        e.gpu.device.cmd_copy_buffer(cb, b.attn.buf, b.ac.buf, &r16);
                        e.gpu.device.cmd_copy_buffer(cb, b.h.buf, b.hc.buf, &r32);
                    }
                    e.gpu.barrier(cb);
                    (b.ac, b.hc, st_cls, n)
                } else {
                    (b.attn, b.h, st_all, total)
                };
                e.matmul(cb, stx, w_o, a_in, b.y, h, h, rows)?;
                ln(e, b.y, b_o, ln1_g, ln1_b, res, rows)?;
                e.matmul(cb, stx, w_1, b.x, b.y, h, inter, rows)?;
                let iu = inter as u32;
                e.run(cb, format!("xgelu_{iu}"), || xk::bias_gelu(iu, sg), &[stx, whole(b.y), whole(b_1), whole(b.g)], (rows as u32 * iu).div_ceil(256))?;
                e.matmul(cb, stx, w_2, b.g, b.y, inter, h, rows)?;
                ln(e, b.y, b_2, ln2_g, ln2_b, res, rows)?;
            }
            Ok(())
        };
        let recorded = record(self);
        // The CLS rows to the host's (cached) memory in the same submission: the host reads a mapped device buffer without its
        // cache.
        if recorded.is_ok() {
            self.gpu.barrier(cb);
            unsafe { self.gpu.device.cmd_copy_buffer(cb, b.hc.buf, b.out.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: (n * h * 4) as u64 }]) };
            self.gpu.barrier_to_host(cb);
        }
        self.gpu.end(cb)?;
        let (host_s, t_run) = (t_host.elapsed().as_secs_f64(), Instant::now());
        let ran = recorded.and_then(|_| self.gpu.submit_wait(cb));
        let run_s = t_run.elapsed().as_secs_f64();
        self.gpu.free(cb);
        ran?;
        if let Some((pool, names)) = self.prof.as_ref() {
            let k = names.len() + 1;
            let mut ts = vec![0u64; k];
            unsafe { self.gpu.device.get_query_pool_results(*pool, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }
                .map_err(|e| HerbertError::Backend(format!("get_query_pool_results: {e}")))?;
            let mut by: HashMap<String, (f64, usize)> = HashMap::new();
            for (i, name) in names.iter().enumerate() {
                let e = by.entry(name.clone()).or_default();
                e.0 += self.gpu.stamp_seconds(ts[i], ts[i + 1]);
                e.1 += 1;
            }
            let all: f64 = by.values().map(|v| v.0).sum();
            let mut list: Vec<_> = by.into_iter().collect();
            list.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
            eprintln!("[profile xlmr] {} dispatches, {n} inputs, {total} rows, GPU {:.2} ms; host {:.2} ms (the words, the recording), submission to the end {:.2} ms", names.len(), all * 1e3, host_s * 1e3, run_s * 1e3);
            for (k, (s, c)) in list.iter().take(16) {
                eprintln!("[profile xlmr] {:8.2} ms {:5.1} %  ×{c:<5} {:8.1} µs each  {k}", s * 1e3, 100.0 * s / all, s * 1e6 / *c as f64);
            }
        }
        // SAFETY: `out` is mapped, `MAX_INPUTS · hidden` f32, written by the submission waited on above.
        let bytes = unsafe { std::slice::from_raw_parts(b.out.ptr as *const u8, n * h * 4) };
        let cls: Vec<Vec<f32>> = bytes.chunks_exact(h * 4).map(|r| r.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()).collect();
        if let Some(i) = cls.iter().position(|v| v.iter().any(|x| !x.is_finite())) {
            return Err(HerbertError::Backend(format!("input {i}: the last layer holds values that are not finite")));
        }
        self.tokens += total;
        self.inputs += n;
        self.batches += 1;
        Ok(cls)
    }

    /// The reranker's logit of the CLS row of a pair.
    fn head_logit(&self, cls: &[f32]) -> Result<f32> {
        let hd = self.head.as_ref().ok_or_else(|| HerbertError::Backend("this model is not a reranker".into()))?;
        let n = cls.len();
        let mut logit = hd.out_b as f64;
        for o in 0..n {
            let w = &hd.dense_w[o * n..][..n];
            let s = w.iter().zip(cls).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() + hd.dense_b[o] as f64;
            logit += s.tanh() * hd.out_w[o] as f64;
        }
        Ok(logit as f32)
    }

    /// The reranker's logits of the pairs whose tokens are `inputs`.
    pub fn scores(&mut self, inputs: &[&[u32]]) -> Result<Vec<f32>> {
        if self.head.is_none() {
            return Err(HerbertError::Backend("this model is not a reranker".into()));
        }
        let cls = self.encode_cls(inputs)?;
        cls.iter().map(|v| self.head_logit(v)).collect()
    }

    /// Whether the projections are Q4_0.
    pub fn q4(&self) -> bool {
        self.q4
    }
}

impl Drop for XlmrEngine {
    fn drop(&mut self) {
        unsafe { self.gpu.device.device_wait_idle().ok() };
        if let Some((pool, _)) = self.prof.take() {
            unsafe { self.gpu.device.destroy_query_pool(pool, None) };
        }
        for p in &self.list {
            p.destroy(&self.gpu);
        }
        self.arena.destroy(&self.gpu);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The encoder's attention by tiles of rows on the SIMT units (`sdpa.simt=1`, the largest tile; `sdpa.simt=2`) against a
    /// row a group (`sdpa.simt=0`), the tensor-core kernel off (`gemma.sdpa=0`): two inputs of 600 and 37 tokens side by side
    /// give the same CLS vectors, bit for bit. Needs a device and a checkpoint (bge-m3 or bge-reranker-v2-m3):
    /// `HERBERT_VK_TEST_XLMR=dir [HERBERT_VK_TEST_DEVICE=d] cargo test --release encoder_attention_tiles -- --nocapture`;
    /// fails without, unless `HERBERT_VK_TEST_NO_MODEL=1`.
    #[test]
    fn xlmr_encoder_attention_tiles_same_outputs() {
        let Ok(model) = std::env::var("HERBERT_VK_TEST_XLMR") else {
            assert!(std::env::var_os("HERBERT_VK_TEST_NO_MODEL").is_some(), "HERBERT_VK_TEST_XLMR unset (HERBERT_VK_TEST_NO_MODEL=1 skips this test)");
            eprintln!("SKIPPED xlmr_encoder_attention_tiles_same_outputs: HERBERT_VK_TEST_NO_MODEL set");
            return;
        };
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut ids = |n: usize| -> Vec<u32> {
            let mut v = vec![0u32];
            v.extend((0..n - 2).map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (5 + seed % 30_000) as u32
            }));
            v.push(2);
            v
        };
        let (a, b) = (ids(600), ids(37));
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
            let mut e = XlmrEngine::load(Path::new(&model), &o).expect("load");
            e.encode_cls(&[&a, &b]).expect("encode")
        };
        let r = run("sdpa.simt=0");
        for simt in ["sdpa.simt=1", "sdpa.simt=2"] {
            let t = run(simt);
            let same = r.iter().zip(&t).filter(|(x, y)| x.iter().map(|f| f.to_bits()).eq(y.iter().map(|f| f.to_bits()))).count();
            eprintln!("{simt}: {same} of {} CLS vectors identical (first values {:?} / {:?})", r.len(), &t[0][..3], &r[0][..3]);
            assert_eq!(same, r.len(), "CLS vectors with {simt}");
        }
    }
}
