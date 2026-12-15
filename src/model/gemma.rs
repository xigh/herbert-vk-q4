//! The Gemma-4 text checkpoint (E2B), read in place; EmbeddingGemma 2's (`embedding_gemma2`) as well, its encoder read as
//! the same geometry (`per_layer_config` gives the full layers' heads, `embedding_dim` the projection after the final norm)
//! and its names, written without `model.`, kept under it.
//!
//! What enters: the model directory (`config.json` with its `text_config`, one
//! or several `*.safetensors`). What comes out: the [`GemmaConfig`] and the
//! bytes of every tensor of the language model (and of the vision tower, `model.vision_tower.`, `model.embed_vision.`, 12B's
//! encoder-free `model.vision_embedder.`) by its full name
//! (`model.language_model.layers.3.self_attn.q_proj.weight`), lent from the
//! mappings. The audio tower is never touched. Every tensor the engine uses is
//! bf16 in the checkpoint: another dtype is refused by name. In the f16 build
//! the bytes come back converted to f16 (rounded to nearest even, as the other
//! loader does), a value beyond 65 504 becoming infinity.

use crate::core::error::{HerbertError, Result};
use crate::core::half16;
use memmap2::Mmap;
use safetensors::SafeTensors;
use serde_json::Value;
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// RoPE of one kind of layer: base, and how much of the head rotates.
#[derive(Debug, Clone, Copy)]
pub struct RopeKind {
    pub theta: f64,
    pub partial: f64,
}

/// The vision tower and its embedder (`vision_config`), when the checkpoint has one.
#[derive(Debug, Clone)]
pub struct VisionConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub patch_size: usize,
    pub pooling_kernel_size: usize,
    pub position_embedding_size: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f32,
    pub clipped_linears: bool,
    pub standardize: bool,
    /// 12B's encoder-free embedder (`gemma4_unified_vision`): no tower, every `patch·pooling`-wide patch through a
    /// LayerNorm, a linear with bias, a LayerNorm, the factorized positions (`mm_posemb_size` per axis) and a LayerNorm,
    /// then the embedder; `hidden_size` is `mm_embed_dim`, the tower's geometry (layers, heads, MLP) 0.
    pub unified: bool,
    pub mm_posemb_size: usize,
    /// `<|image|>`, `<|image>`, `<image|>`.
    pub image_token_id: u32,
    pub boi_token_id: u32,
    pub eoi_token_id: u32,
    /// The text model's `use_bidirectional_attention == "vision"` (12B, 26B A4B, 31B): the soft tokens of an image see
    /// one another whole on the sliding layers. Absent or `null` (E2B, E4B): they are causal on every layer, as
    /// transformers' `create_masks_for_generate` (llama.cpp's fix of the same mistake: #28318, #28335).
    pub bidirectional: bool,
}

/// 12B's encoder-free audio (`gemma4_unified_audio`): no tower; each chunk of `samples` raw 16 kHz samples (the last one
/// zero-padded) is one soft token, through a norm without weight (`eps`) and `model.embed_audio.embedding_projection`
/// (`Gemma4UnifiedMultimodalEmbedder`).
#[derive(Clone, Debug, PartialEq)]
pub struct UnifiedAudio {
    pub samples: usize,
    pub eps: f32,
}

/// The audio tower (`audio_config`): a Conformer of chunked local attention
/// behind two strided convolutions, and the ids of its three tokens.
#[derive(Debug, Clone)]
pub struct AudioConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub output_proj_dims: usize,
    pub chunk_size: usize,
    pub context_left: usize,
    pub context_right: usize,
    pub conv_kernel_size: usize,
    pub conv_channels: [usize; 2],
    pub logit_cap: f32,
    pub residual_weight: f32,
    pub gradient_clipping: f32,
    pub rms_norm_eps: f32,
    pub clipped_linears: bool,
    /// `<|audio|>`, `<|audio>`, `<audio|>`.
    pub audio_token_id: u32,
    pub boa_token_id: u32,
    pub eoa_token_id: u32,
}

/// 26B-A4B's expert block (`enable_moe_block`): next to the dense MLP, `num_experts` GeGLU experts of `inter` rows, the
/// `top_k` best of the router's softmax applied to each token (herbert-cuda-q4's reading).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeConfig {
    pub num_experts: usize,
    pub top_k: usize,
    pub inter: usize,
}

#[derive(Debug, Clone)]
pub struct GemmaConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    /// K/V heads of the full-attention layers (`num_global_key_value_heads`, the 12B: 1; `num_key_value_heads` when absent).
    pub num_global_kv_heads: usize,
    /// `attention_k_eq_v`: on the full-attention layers the checkpoint has no `v_proj`, the value is the key's raw projection.
    pub k_eq_v: bool,
    /// Head width of the sliding layers.
    pub head_dim: usize,
    /// Head width of the full-attention layers.
    pub global_head_dim: usize,
    pub intermediate_size: usize,
    /// `hidden_size_per_layer_input`: width of the per-layer input branch.
    pub ple_dim: usize,
    pub rms_norm_eps: f32,
    pub softcap: f32,
    pub sliding_window: usize,
    /// One flag per layer: sliding window (true) or full attention.
    pub sliding: Vec<bool>,
    /// The last `num_kv_shared_layers` layers read the K/V of an earlier layer.
    pub num_kv_shared_layers: usize,
    pub double_wide_mlp: bool,
    /// The expert block (26B-A4B), `None` for the dense models.
    pub moe: Option<MoeConfig>,
    pub sliding_rope: RopeKind,
    pub full_rope: RopeKind,
    pub max_position_embeddings: usize,
    pub eos: Vec<u32>,
    pub pad_token_id: u32,
    pub vision: Option<VisionConfig>,
    pub audio: Option<AudioConfig>,
    /// 12B's encoder-free audio, in place of the tower.
    pub audio_unified: Option<UnifiedAudio>,
    /// EmbeddingGemma 2: the width of `embedding_projection` (512 → 768) after the final norm; 0 for a generative model.
    pub embedding_dim: usize,
}

impl GemmaConfig {
    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_json(&std::fs::read_to_string(path)?)
    }

    pub fn from_json(content: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(content).map_err(|e| HerbertError::Config(format!("config.json: {e}")))?;
        let t = root.get("text_config").unwrap_or(&root);
        let missing = |key: &str| HerbertError::Config(format!("config.json: missing {key}"));
        let uz = |key: &str| t.get(key).and_then(Value::as_u64).map(|n| n as usize).ok_or_else(|| missing(key));
        let model_type = t.get("model_type").and_then(Value::as_str).ok_or_else(|| missing("model_type"))?.to_string();
        if !model_type.starts_with("gemma4") && model_type != "embedding_gemma2_text" {
            return Err(HerbertError::Config(format!("model_type {model_type:?}: not a gemma4 text model")));
        }
        // EmbeddingGemma 2 writes the full layers' heads in `per_layer_config` (by layer, `"05"`: `head_dim`, `num_key_value_heads`):
        // the first full layer's, which every full layer must share; a sliding layer there is refused.
        let mut per_full: Option<(usize, usize)> = None;
        if let Some(plc) = t.get("per_layer_config").and_then(Value::as_object) {
            let types = t.get("layer_types").and_then(Value::as_array).cloned().unwrap_or_default();
            for (key, v) in plc {
                let l: usize = key.parse().map_err(|_| HerbertError::Config(format!("per_layer_config: layer {key:?}")))?;
                if types.get(l).and_then(Value::as_str) != Some("full_attention") {
                    return Err(HerbertError::Config(format!("per_layer_config: layer {l} is not a full-attention layer")));
                }
                let hd = v.get("head_dim").and_then(Value::as_u64).ok_or_else(|| missing("per_layer_config head_dim"))? as usize;
                let kv = v.get("num_key_value_heads").and_then(Value::as_u64).ok_or_else(|| missing("per_layer_config num_key_value_heads"))? as usize;
                match per_full {
                    Some(p) if p != (hd, kv) => return Err(HerbertError::Config("per_layer_config: full layers of different heads".into())),
                    _ => per_full = Some((hd, kv)),
                }
            }
        }
        let moe = if t.get("enable_moe_block").and_then(Value::as_bool).unwrap_or(false) {
            Some(MoeConfig { num_experts: uz("num_experts")?, top_k: uz("top_k_experts")?, inter: uz("moe_intermediate_size")? })
        } else {
            None
        };
        let num_layers = uz("num_hidden_layers")?;
        let sliding: Vec<bool> = t
            .get("layer_types")
            .and_then(Value::as_array)
            .ok_or_else(|| missing("layer_types"))?
            .iter()
            .map(|v| match v.as_str() {
                Some("sliding_attention") => Ok(true),
                Some("full_attention") => Ok(false),
                other => Err(HerbertError::Config(format!("config.json: layer_types holds {other:?}"))),
            })
            .collect::<Result<_>>()?;
        if sliding.len() != num_layers {
            return Err(HerbertError::Config("layer_types does not have one entry per layer".into()));
        }
        let rope = |kind: &str| -> Result<RopeKind> {
            let r = t.get("rope_parameters").and_then(|r| r.get(kind)).ok_or_else(|| missing("rope_parameters"))?;
            Ok(RopeKind {
                theta: r.get("rope_theta").and_then(Value::as_f64).ok_or_else(|| missing("rope_theta"))?,
                partial: r.get("partial_rotary_factor").and_then(Value::as_f64).unwrap_or(1.0),
            })
        };
        let eos = match root.get("eos_token_id").or_else(|| t.get("eos_token_id")) {
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).map(|n| n as u32).collect(),
            Some(v) => v.as_u64().map(|n| vec![n as u32]).unwrap_or_default(),
            None => Vec::new(),
        };
        // The unified towers of the 12B (`gemma4_unified_vision`, `gemma4_unified_audio`) have another layout: the vision
        // embedder is read apart (encoder-free), the audio left unparsed (herbert-cuda-q4's reading).
        let unified = |v: &Value| v.get("model_type").and_then(Value::as_str).unwrap_or("").starts_with("gemma4_unified");
        let tower = |key: &str| root.get(key).filter(|v| v.is_object() && !unified(v));
        let id = |key: &str| root.get(key).and_then(Value::as_u64).map(|n| n as u32).ok_or_else(|| missing(key));
        let unified_vision = root.get("vision_config").filter(|v| v.is_object() && unified(v)).map(|v| -> Result<VisionConfig> {
            let u = |key: &str| v.get(key).and_then(Value::as_u64).map(|n| n as usize).ok_or_else(|| missing(key));
            let dim = u("mm_embed_dim")?;
            if u("output_proj_dims")? != dim {
                return Err(HerbertError::Config("vision_config: output_proj_dims differs from mm_embed_dim".into()));
            }
            Ok(VisionConfig {
                hidden_size: dim,
                num_layers: 0,
                num_heads: 0,
                num_kv_heads: 0,
                head_dim: 0,
                intermediate_size: 0,
                patch_size: u("patch_size")?,
                pooling_kernel_size: u("pooling_kernel_size")?,
                position_embedding_size: 0,
                rope_theta: 0.0,
                rms_norm_eps: v.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
                clipped_linears: false,
                standardize: false,
                unified: true,
                mm_posemb_size: u("mm_posemb_size")?,
                image_token_id: id("image_token_id")?,
                boi_token_id: id("boi_token_id")?,
                eoi_token_id: id("eoi_token_id")?,
                bidirectional: bidirectional_images(&root),
            })
        });
        let vision = tower("vision_config").map(|v| -> Result<VisionConfig> {
            let u = |key: &str| v.get(key).and_then(Value::as_u64).map(|n| n as usize).ok_or_else(|| missing(key));
            Ok(VisionConfig {
                hidden_size: u("hidden_size")?,
                num_layers: u("num_hidden_layers")?,
                num_heads: u("num_attention_heads")?,
                num_kv_heads: u("num_key_value_heads")?,
                head_dim: u("head_dim")?,
                intermediate_size: u("intermediate_size")?,
                patch_size: u("patch_size")?,
                pooling_kernel_size: u("pooling_kernel_size")?,
                position_embedding_size: u("position_embedding_size")?,
                rope_theta: v.get("rope_parameters").and_then(|r| r.get("rope_theta")).and_then(Value::as_f64).ok_or_else(|| missing("vision rope_theta"))?,
                rms_norm_eps: v.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
                clipped_linears: v.get("use_clipped_linears").and_then(Value::as_bool).unwrap_or(false),
                standardize: v.get("standardize").and_then(Value::as_bool).unwrap_or(false),
                unified: false,
                mm_posemb_size: 0,
                image_token_id: id("image_token_id")?,
                boi_token_id: id("boi_token_id")?,
                eoi_token_id: id("eoi_token_id")?,
                bidirectional: bidirectional_images(&root),
            })
        });
        let vision = match vision.or(unified_vision) {
            Some(v) => Some(v?),
            None => None,
        };
        let audio = tower("audio_config").map(|a| -> Result<AudioConfig> {
            let u = |key: &str| a.get(key).and_then(Value::as_u64).map(|n| n as usize).ok_or_else(|| missing(key));
            let fl = |key: &str| a.get(key).and_then(Value::as_f64).map(|n| n as f32).ok_or_else(|| missing(key));
            // EmbeddingGemma 2 names the last one `eoa_token_index`.
            let id = |key: &str| root.get(key).or_else(|| root.get(key.replace("_id", "_index").as_str())).and_then(Value::as_u64).map(|n| n as u32).ok_or_else(|| missing(key));
            let ch = a.get("subsampling_conv_channels").and_then(Value::as_array).ok_or_else(|| missing("subsampling_conv_channels"))?;
            let ch = |i: usize| ch.get(i).and_then(Value::as_u64).map(|n| n as usize).ok_or_else(|| missing("subsampling_conv_channels"));
            Ok(AudioConfig {
                hidden_size: u("hidden_size")?,
                num_layers: u("num_hidden_layers")?,
                num_heads: u("num_attention_heads")?,
                output_proj_dims: u("output_proj_dims")?,
                chunk_size: u("attention_chunk_size")?,
                context_left: u("attention_context_left")?,
                context_right: u("attention_context_right")?,
                conv_kernel_size: u("conv_kernel_size")?,
                conv_channels: [ch(0)?, ch(1)?],
                logit_cap: fl("attention_logit_cap")?,
                residual_weight: fl("residual_weight")?,
                gradient_clipping: fl("gradient_clipping")?,
                rms_norm_eps: a.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
                clipped_linears: a.get("use_clipped_linears").and_then(Value::as_bool).unwrap_or(false),
                audio_token_id: id("audio_token_id")?,
                boa_token_id: id("boa_token_id")?,
                eoa_token_id: id("eoa_token_id")?,
            })
        });
        let audio = match audio {
            Some(a) => Some(a?),
            None => None,
        };
        let audio_unified = root
            .get("audio_config")
            .filter(|a| a.get("model_type").and_then(Value::as_str) == Some("gemma4_unified_audio"))
            .map(|a| UnifiedAudio {
                samples: a.get("audio_embed_dim").and_then(Value::as_u64).unwrap_or(640) as usize,
                eps: a.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            });
        let c = GemmaConfig {
            audio,
            audio_unified,
            pad_token_id: t.get("pad_token_id").and_then(Value::as_u64).unwrap_or(0) as u32,
            vision,
            model_type,
            vocab_size: uz("vocab_size")?,
            hidden_size: uz("hidden_size")?,
            num_layers,
            num_heads: uz("num_attention_heads")?,
            num_kv_heads: uz("num_key_value_heads")?,
            num_global_kv_heads: match per_full {
                Some((_, kv)) => kv,
                None => t.get("num_global_key_value_heads").and_then(Value::as_u64).map(|n| n as usize).unwrap_or(uz("num_key_value_heads")?),
            },
            k_eq_v: t.get("attention_k_eq_v").and_then(Value::as_bool).unwrap_or(false),
            head_dim: uz("head_dim")?,
            global_head_dim: match per_full {
                Some((hd, _)) => hd,
                None => t.get("global_head_dim").and_then(Value::as_u64).map(|n| n as usize).unwrap_or(uz("head_dim")?),
            },
            intermediate_size: uz("intermediate_size")?,
            ple_dim: t.get("hidden_size_per_layer_input").and_then(Value::as_u64).unwrap_or(0) as usize,
            rms_norm_eps: t.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            softcap: t.get("final_logit_softcapping").and_then(Value::as_f64).unwrap_or(0.0) as f32,
            sliding_window: uz("sliding_window")?,
            sliding,
            num_kv_shared_layers: t.get("num_kv_shared_layers").and_then(Value::as_u64).unwrap_or(0) as usize,
            double_wide_mlp: t.get("use_double_wide_mlp").and_then(Value::as_bool).unwrap_or(false),
            moe,
            sliding_rope: rope("sliding_attention")?,
            full_rope: rope("full_attention")?,
            max_position_embeddings: uz("max_position_embeddings")?,
            eos,
            embedding_dim: if model_type_is_embedding(t) { uz("embedding_dim")? } else { 0 },
        };
        if c.num_kv_heads == 0
            || c.num_global_kv_heads == 0
            || !c.num_heads.is_multiple_of(c.num_kv_heads)
            || !c.num_heads.is_multiple_of(c.num_global_kv_heads)
            || c.num_kv_shared_layers >= c.num_layers
            || c.moe.is_some_and(|m| m.top_k == 0 || m.top_k > m.num_experts || m.num_experts > 1024 || m.top_k > 16)
        {
            return Err(HerbertError::Config("inconsistent head counts or shared layers".into()));
        }
        Ok(c)
    }

    /// Width of the heads of layer `l`.
    pub fn head_dim_of(&self, l: usize) -> usize {
        if self.sliding[l] {
            self.head_dim
        } else {
            self.global_head_dim
        }
    }

    /// K/V heads of layer `l`.
    pub fn kv_heads_of(&self, l: usize) -> usize {
        if self.sliding[l] {
            self.num_kv_heads
        } else {
            self.num_global_kv_heads
        }
    }

    /// Layer `l`'s value is its raw key (`attention_k_eq_v`, full-attention layers only).
    pub fn k_eq_v_of(&self, l: usize) -> bool {
        self.k_eq_v && !self.sliding[l]
    }

    /// Width of layer `l`'s fused projection: `[q | k | v]`, `[q | k]` when the value is the key, `q` alone when the layer
    /// reads another's K/V.
    pub fn qkv_width_of(&self, l: usize) -> usize {
        let hd = self.head_dim_of(l);
        let (qw, kw) = (self.num_heads * hd, self.kv_heads_of(l) * hd);
        if self.kv_source(l) != l {
            qw
        } else if self.k_eq_v_of(l) {
            qw + kw
        } else {
            qw + 2 * kw
        }
    }

    /// The widest fused projection of any layer.
    pub fn max_qkv_width(&self) -> usize {
        (0..self.num_layers).map(|l| self.qkv_width_of(l)).max().unwrap_or(0)
    }

    /// The widest K/V of any layer (heads × width).
    pub fn max_kv_width(&self) -> usize {
        (0..self.num_layers).map(|l| self.kv_heads_of(l) * self.head_dim_of(l)).max().unwrap_or(0)
    }

    /// The first layer that reads another layer's K/V.
    pub fn first_shared(&self) -> usize {
        self.num_layers - self.num_kv_shared_layers
    }

    /// The layer whose K/V cache layer `l` uses: itself, or the last
    /// non-shared layer of its own kind.
    pub fn kv_source(&self, l: usize) -> usize {
        let first = self.first_shared();
        if l < first || self.num_kv_shared_layers == 0 {
            return l;
        }
        (0..first).rev().find(|&s| self.sliding[s] == self.sliding[l]).expect("a non-shared layer of the same kind")
    }

    /// Rows of the MLP of layer `l`.
    pub fn inter_of(&self, l: usize) -> usize {
        if self.double_wide_mlp && self.num_kv_shared_layers > 0 && l >= self.first_shared() {
            2 * self.intermediate_size
        } else {
            self.intermediate_size
        }
    }
}

/// The text configuration of an EmbeddingGemma 2 checkpoint.
fn model_type_is_embedding(t: &Value) -> bool {
    t.get("model_type").and_then(Value::as_str) == Some("embedding_gemma2_text")
}

struct Entry {
    map: usize,
    offset: usize,
    bytes: usize,
}

pub struct GemmaCheckpoint {
    pub dir: PathBuf,
    pub config: GemmaConfig,
    maps: Vec<Mmap>,
    entries: HashMap<String, Entry>,
}

/// The checkpoint's bf16 bytes in the engine's 16-bit format: as they are in the
/// bf16 build, converted to f16 in the other.
fn convert(src: &[u8]) -> Cow<'_, [u8]> {
    if !half16::F16 {
        return Cow::Borrowed(src);
    }
    let mut out = Vec::with_capacity(src.len());
    for c in src.chunks_exact(2) {
        let v = crate::core::bf16::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
        out.extend_from_slice(&half16::from_f32(v).to_le_bytes());
    }
    Cow::Owned(out)
}

const PREFIX: &str = "model.language_model.";
/// What is read: the language model, the vision and audio towers, their embedders.
const KEPT: [&str; 6] = ["model.language_model.", "model.vision_tower.", "model.embed_vision.", "model.vision_embedder.", "model.audio_tower.", "model.embed_audio."];

/// A tensor's name as the engine asks for it: EmbeddingGemma 2 writes `language_model.…`, `vision_tower.…` without the
/// `model.` of Gemma 4, kept under it.
fn kept_name(name: &str) -> Option<String> {
    if KEPT.iter().any(|p| name.starts_with(p)) {
        return Some(name.to_string());
    }
    let full = format!("model.{name}");
    KEPT.iter().any(|p| full.starts_with(p)).then_some(full)
}

impl GemmaCheckpoint {
    pub fn load(model_dir: &Path) -> Result<GemmaCheckpoint> {
        let dir = super::resolve_model_dir(model_dir)?;
        let config = GemmaConfig::from_file(&dir.join("config.json"))?;
        let index_path = dir.join("model.safetensors.index.json");
        let mut shards: Vec<String> = if index_path.exists() {
            #[derive(serde::Deserialize)]
            struct Index {
                weight_map: HashMap<String, String>,
            }
            let index: Index = serde_json::from_slice(&std::fs::read(&index_path)?)?;
            let mut v: Vec<String> = index.weight_map.values().cloned().collect();
            v.sort();
            v.dedup();
            v
        } else {
            vec!["model.safetensors".to_string()]
        };
        shards.dedup();
        let mut maps = Vec::new();
        let mut entries = HashMap::new();
        for shard in &shards {
            let file = std::fs::File::open(dir.join(shard)).map_err(|e| HerbertError::ModelLoad(format!("{shard}: {e}")))?;
            // SAFETY: read-only mapping of a file nobody modifies meanwhile.
            let mapped = unsafe { Mmap::map(&file) }.map_err(|e| HerbertError::ModelLoad(format!("{shard}: {e}")))?;
            let base = mapped.as_ptr() as usize;
            {
                let st = SafeTensors::deserialize(&mapped[..])?;
                for (name, view) in st.tensors() {
                    let Some(name) = kept_name(&name) else { continue };
                    if view.dtype() != safetensors::Dtype::BF16 {
                        return Err(HerbertError::ModelLoad(format!("{name}: {:?}, bf16 expected", view.dtype())));
                    }
                    let data = view.data();
                    entries.insert(name.to_string(), Entry { map: maps.len(), offset: data.as_ptr() as usize - base, bytes: data.len() });
                }
            }
            maps.push(mapped);
        }
        Ok(GemmaCheckpoint { dir, config, maps, entries })
    }

    /// The bytes (bf16, little-endian) of a tensor, by its name under
    /// `model.language_model.`, checked against `len` elements.
    pub fn bytes(&self, name: &str, len: usize) -> Result<Cow<'_, [u8]>> {
        self.bytes_full(&format!("{PREFIX}{name}"), len)
    }

    /// The same by the full name (`model.vision_tower.…`).
    pub fn bytes_full(&self, name: &str, len: usize) -> Result<Cow<'_, [u8]>> {
        let e = self.entries.get(name).ok_or_else(|| HerbertError::ModelLoad(format!("missing tensor {name}")))?;
        if e.bytes != 2 * len {
            return Err(HerbertError::ModelLoad(format!("{name}: {} elements, {len} expected", e.bytes / 2)));
        }
        Ok(convert(&self.maps[e.map][e.offset..e.offset + e.bytes]))
    }

    /// The tensor as the checkpoint stores it (bf16), not converted: the int4 quantiser reads the exact values.
    pub fn bytes_raw(&self, name: &str, len: usize) -> Result<&[u8]> {
        let e = self.entries.get(&format!("{PREFIX}{name}")).ok_or_else(|| HerbertError::ModelLoad(format!("missing tensor {name}")))?;
        if e.bytes != 2 * len {
            return Err(HerbertError::ModelLoad(format!("{name}: {} elements, {len} expected", e.bytes / 2)));
        }
        Ok(&self.maps[e.map][e.offset..e.offset + e.bytes])
    }

    /// The same by the full name (`model.vision_tower.…`), not converted.
    pub fn bytes_raw_full(&self, name: &str, len: usize) -> Result<&[u8]> {
        let e = self.entries.get(name).ok_or_else(|| HerbertError::ModelLoad(format!("missing tensor {name}")))?;
        if e.bytes != 2 * len {
            return Err(HerbertError::ModelLoad(format!("{name}: {} elements, {len} expected", e.bytes / 2)));
        }
        Ok(&self.maps[e.map][e.offset..e.offset + e.bytes])
    }

    /// Where a tensor (by its name under `model.language_model.`) sits in its mapping: the address and the byte count.
    pub fn region(&self, name: &str) -> Option<(usize, usize)> {
        let e = self.entries.get(&format!("{PREFIX}{name}"))?;
        Some((self.maps[e.map].as_ptr() as usize + e.offset, e.bytes))
    }

    pub fn has_full(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// Row `row` of a `[rows][width]` table, as the checkpoint has it (bf16): the GPU widens it, no conversion on the host per token.
    pub fn row(&self, name: &str, row: usize, width: usize) -> Result<Cow<'_, [u8]>> {
        let e = self.entries.get(&format!("{PREFIX}{name}")).ok_or_else(|| HerbertError::ModelLoad(format!("missing tensor {name}")))?;
        let (lo, hi) = (2 * row * width, 2 * (row + 1) * width);
        if hi > e.bytes {
            return Err(HerbertError::ModelLoad(format!("{name}: row {row} past the end")));
        }
        Ok(Cow::Borrowed(&self.maps[e.map][e.offset + lo..e.offset + hi]))
    }
}

/// Whether the soft tokens of an image see one another whole on the sliding layers: the configuration's
/// `use_bidirectional_attention` (`text_config`, or the root of a text-only configuration) equal to `"vision"`, as
/// herbert-jit-q4's. `HERBERT_IMAGE_MASK=whole` or `causal` overrides it (a diagnostic).
pub fn bidirectional_images(root: &Value) -> bool {
    match std::env::var("HERBERT_IMAGE_MASK").as_deref() {
        Ok("whole") => return true,
        Ok("causal") => return false,
        _ => {}
    }
    let key = |v: &Value| v.get("use_bidirectional_attention").and_then(Value::as_str).map(str::to_owned);
    // The text model's own configuration when there is one (its `null` stays `null`), else the root.
    key(root.get("text_config").unwrap_or(root)).as_deref() == Some("vision")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The mask of an image's soft tokens follows `use_bidirectional_attention` as transformers does: only `"vision"`
    /// lets them see one another (12B, 26B A4B, 31B); `null` or absent (E2B, E4B) keeps them causal on every layer.
    #[test]
    fn image_rows_are_causal_unless_the_configuration_says_vision() {
        if std::env::var_os("HERBERT_IMAGE_MASK").is_some() {
            return;
        }
        let of = |s: &str| bidirectional_images(&serde_json::from_str(s).unwrap());
        assert!(!of(r#"{"text_config": {"use_bidirectional_attention": null}}"#));
        assert!(!of(r#"{"text_config": {}}"#));
        assert!(!of(r#"{"text_config": {"use_bidirectional_attention": "all"}}"#));
        assert!(of(r#"{"text_config": {"use_bidirectional_attention": "vision"}}"#));
        assert!(of(r#"{"use_bidirectional_attention": "vision"}"#));
        assert!(!of(r#"{"use_bidirectional_attention": "vision", "text_config": {"use_bidirectional_attention": null}}"#));
    }

    /// The text configuration of a Gemma-4 checkpoint, every layer `sliding` except each sixth, with the given extra keys
    /// (herbert-cuda-q4's test).
    fn config(extra: &str, towers: &str) -> String {
        let types: Vec<&str> = (0..12).map(|l| if l % 6 == 5 { "\"full_attention\"" } else { "\"sliding_attention\"" }).collect();
        format!(
            r#"{{"eos_token_id": [1, 106], {towers}
              "text_config": {{"model_type": "gemma4_unified_text", "vocab_size": 262144, "hidden_size": 3840,
                "num_hidden_layers": 12, "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 256,
                "global_head_dim": 512, "intermediate_size": 15360, "sliding_window": 1024,
                "max_position_embeddings": 262144, "final_logit_softcapping": 30.0, "layer_types": [{}],
                "rope_parameters": {{"full_attention": {{"partial_rotary_factor": 0.25, "rope_theta": 1000000.0}},
                                    "sliding_attention": {{"rope_theta": 10000.0}}}} {extra}}}}}"#,
            types.join(", ")
        )
    }

    /// 12B: no per-layer branch, 1 K/V head of 512 on the full layers, the value is the key there.
    #[test]
    fn the_12b_geometry_is_read() {
        let towers = r#""vision_config": {"model_type": "gemma4_unified_vision", "mm_embed_dim": 3840, "output_proj_dims": 3840, "mm_posemb_size": 1120, "patch_size": 16, "pooling_kernel_size": 3},
                        "image_token_id": 258880, "boi_token_id": 255999, "eoi_token_id": 258882,
                        "audio_config": {"model_type": "gemma4_unified_audio", "audio_embed_dim": 640},"#;
        let extra = r#", "attention_k_eq_v": true, "num_global_key_value_heads": 1, "hidden_size_per_layer_input": 0, "num_kv_shared_layers": 0"#;
        let c = GemmaConfig::from_json(&config(extra, towers)).expect("the 12B configuration");
        let v = c.vision.as_ref().expect("the encoder-free vision embedder");
        assert!(v.unified && v.num_layers == 0 && (v.hidden_size, v.mm_posemb_size, v.patch_size, v.pooling_kernel_size) == (3840, 1120, 16, 3));
        assert!(c.audio.is_none(), "the unified audio is left unparsed");
        assert_eq!(c.audio_unified, Some(UnifiedAudio { samples: 640, eps: 1e-6 }));
        assert_eq!((c.ple_dim, c.num_kv_shared_layers, c.sliding_window), (0, 0, 1024));
        assert_eq!((c.kv_heads_of(0), c.kv_heads_of(5)), (8, 1));
        assert_eq!((c.k_eq_v_of(0), c.k_eq_v_of(5)), (false, true));
        // Sliding: [q 16·256 | k 8·256 | v 8·256]; full: [q 16·512 | k 1·512], no v.
        assert_eq!((c.qkv_width_of(0), c.qkv_width_of(5)), (4096 + 2 * 2048, 8192 + 512));
        assert_eq!((c.max_qkv_width(), c.max_kv_width()), (8704, 2048));
        assert!((0..12).all(|l| c.kv_source(l) == l));
    }

    /// Without `num_global_key_value_heads` (E2B, E4B) the full layers keep `num_key_value_heads`, and without
    /// `attention_k_eq_v` every layer has its v.
    #[test]
    fn without_the_12b_keys_the_full_layers_keep_their_value() {
        let c = GemmaConfig::from_json(&config(r#", "hidden_size_per_layer_input": 256"#, "")).expect("an E4B-like configuration");
        assert_eq!((c.num_global_kv_heads, c.k_eq_v, c.ple_dim), (8, false, 256));
        assert_eq!(c.qkv_width_of(5), 8192 + 2 * 8 * 512);
    }

    /// EmbeddingGemma 2: the full layers' heads from `per_layer_config`, the projection's width, the towers' ids (the last
    /// one named `eoa_token_index`).
    #[test]
    fn the_embedding_gemma_2_geometry_is_read() {
        let types: Vec<&str> = (0..12).map(|l| if l % 6 == 5 { "\"full_attention\"" } else { "\"sliding_attention\"" }).collect();
        let json = format!(
            r#"{{"model_type": "embedding_gemma2", "audio_token_id": 258881, "boa_token_id": 256000, "eoa_token_index": 258883,
              "audio_config": {{"model_type": "gemma4_audio", "hidden_size": 1024, "num_hidden_layers": 12, "num_attention_heads": 8,
                "output_proj_dims": 1536, "attention_chunk_size": 12, "attention_context_left": 13, "attention_context_right": 0,
                "conv_kernel_size": 5, "subsampling_conv_channels": [128, 32], "attention_logit_cap": 50.0, "residual_weight": 0.5,
                "gradient_clipping": 1e10}},
              "text_config": {{"model_type": "embedding_gemma2_text", "vocab_size": 262144, "hidden_size": 512, "embedding_dim": 768,
                "num_hidden_layers": 12, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 256,
                "hidden_size_per_layer_input": 512, "intermediate_size": 2048, "sliding_window": 512,
                "max_position_embeddings": 262144, "layer_types": [{}],
                "per_layer_config": {{"05": {{"head_dim": 512, "num_key_value_heads": 1}}, "11": {{"head_dim": 512, "num_key_value_heads": 1}}}},
                "rope_parameters": {{"full_attention": {{"rope_theta": 1000000.0}}, "sliding_attention": {{"rope_theta": 10000.0}}}}}}}}"#,
            types.join(", ")
        );
        let c = GemmaConfig::from_json(&json).expect("the EmbeddingGemma 2 configuration");
        assert_eq!((c.embedding_dim, c.ple_dim, c.softcap, c.num_kv_shared_layers), (768, 512, 0.0, 0));
        assert_eq!((c.head_dim_of(0), c.kv_heads_of(0), c.head_dim_of(5), c.kv_heads_of(5)), (256, 2, 512, 1));
        assert_eq!((c.full_rope.partial, c.qkv_width_of(5)), (1.0, 2048 + 2 * 512));
        let a = c.audio.expect("the audio tower");
        assert_eq!((a.audio_token_id, a.boa_token_id, a.eoa_token_id), (258881, 256000, 258883));
        // A sliding layer in `per_layer_config` is refused.
        assert!(GemmaConfig::from_json(&json.replace("\"05\"", "\"04\"")).is_err());
    }

    /// 26B-A4B: the expert block read next to the 12B geometry (2 K/V heads of 512 on the full layers); without its keys the
    /// block is refused.
    #[test]
    fn the_26b_expert_block_is_read() {
        let extra = r#", "attention_k_eq_v": true, "num_global_key_value_heads": 2, "hidden_size_per_layer_input": 0,
                       "enable_moe_block": true, "num_experts": 128, "top_k_experts": 8, "moe_intermediate_size": 704"#;
        let c = GemmaConfig::from_json(&config(extra, "")).expect("the 26B-A4B configuration");
        assert_eq!(c.moe, Some(MoeConfig { num_experts: 128, top_k: 8, inter: 704 }));
        assert_eq!((c.kv_heads_of(0), c.kv_heads_of(5)), (8, 2));
        assert_eq!(c.qkv_width_of(5), 8192 + 2 * 512);
        assert!(GemmaConfig::from_json(&config(r#", "enable_moe_block": true"#, "")).is_err());
        assert!(GemmaConfig::from_json(&config(r#", "enable_moe_block": true, "num_experts": 4, "top_k_experts": 8, "moe_intermediate_size": 64"#, "")).is_err());
        assert_eq!(GemmaConfig::from_json(&config("", "")).expect("dense").moe, None);
    }
}
