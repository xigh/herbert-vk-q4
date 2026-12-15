//! The model's `config.json`, read into the numbers the engine needs.
//!
//! What enters: the JSON of a Qwen3.5 text checkpoint (`model_type` `qwen3_5`
//! or `qwen3_5_text`, the fields possibly nested under `text_config`).
//! What comes out: one flat [`Config`]. Any other model type is refused by
//! name: the emitters below are compiled for this architecture and nothing
//! else.
//!
//! What Qwen3.5-4B declares, and what each number drives:
//! - `hidden_size` 2560, `num_hidden_layers` 32, `intermediate_size` 9216;
//! - `num_attention_heads` 16, `num_key_value_heads` 4, `head_dim` 256:
//!   the attention layers, grouped-query (four query heads per KV head);
//! - `layer_types` or `full_attention_interval` 4: which layers are full
//!   attention (every fourth) and which are GatedDeltaNet;
//! - `linear_num_key_heads` 16, `linear_num_value_heads` 32,
//!   `linear_key_head_dim` 128, `linear_value_head_dim` 128,
//!   `linear_conv_kernel_dim` 4: the GatedDeltaNet mixer;
//! - `rope_parameters.partial_rotary_factor` 0.25 on `head_dim` 256: RoPE
//!   rotates 64 dimensions of each head, `rope_theta` 1e7;
//! - `attn_output_gate`: `q_proj` carries `[Q; gate]` and the attention output
//!   is multiplied by `sigmoid(gate)`;
//! - `rms_norm_eps`, and the norms are zero-centred: `(1 + w) · rms(x)`.
//!
//! `qwen3_5_moe` (Qwen3.5/3.6-35B-A3B, `qwen3_5_moe_text` under `text_config`): every layer's MLP is a sparse block,
//! `num_experts` SwiGLU experts of `moe_intermediate_size`, `num_experts_per_tok` a token, and a shared SwiGLU expert of
//! `shared_expert_intermediate_size` gated by `sigmoid(shared_expert_gate·x)` ([`QwenMoe`]); `intermediate_size` is then the
//! shared expert's, which the engine runs as its dense MLP (herbert-metal-q4's and herbert-cuda-q4's `core/config.rs`).
//!
//! `lfm2` and `lfm2_moe` (LiquidAI's LFM2, LFM2.5, LFM2-8B-A1B, LFM2-24B-A2B): [`Config::from_lfm2`]; the short convs in the
//! DeltaNet's places ([`Config::short_conv`]), the experts without a shared one ([`LfmMoe`]). `lfm3` (LFM3-1.7B) by the same
//! reader: its `conv` layers (`conv_L_cache` 7), `sliding_attention` layers ([`Config::sliding`], their window and base),
//! the zero-tail partial RoPE of the `full_attention` layers ([`Config::rope_pairs`]), the gate per head
//! ([`Config::head_gate`]) and the sandwich norms ([`Config::sandwich_norm`]).

use crate::core::error::{HerbertError, Result};
use serde_json::Value;
use std::path::Path;

/// How a norm weight is applied. Qwen3.5 stores every norm weight zero-centred
/// (`GemmaRMSNorm`): the kernel computes `(1 + w) · rms(x)`, not `w · rms(x)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormType {
    RMSNorm,
    GemmaRMSNorm,
}

/// What a layer's mixer is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerType {
    FullAttention,
    LinearAttention,
}

/// The sparse MLP of `qwen3_5_moe` (`Qwen3_5MoeSparseMoeBlock`): the router's softmax over `num_experts`, the `top_k`
/// best, divided by their sum when `norm_topk_prob` (the module's default and Qwen3.5/3.6's), experts of `inter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QwenMoe {
    pub num_experts: usize,
    pub top_k: usize,
    pub inter: usize,
    pub norm_topk_prob: bool,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub norm_type: NormType,
    pub rope_theta: f32,
    /// Dimensions of each head rotated by RoPE: `head_dim · partial_rotary_factor`.
    pub rotary_ndims: usize,
    /// Positions the RoPE tables cover: the model's context ceiling.
    pub max_position_embeddings: usize,
    /// The language head is the embedding table.
    pub tie_word_embeddings: bool,
    /// The activation of the MLP and of the DeltaNet conv; `silu` is what the
    /// kernels emit.
    pub hidden_act: String,
    /// `q_proj` is `[Q; gate]` and the attention output is gated by `sigmoid(gate)`.
    pub attn_output_gate: bool,
    /// The mixer of each layer, in order.
    pub layer_types: Vec<LayerType>,
    // ── the GatedDeltaNet mixer ──
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    /// `qwen3_5_moe`: the sparse MLP of every layer (none for a dense model).
    pub moe: Option<QwenMoe>,
    /// Each query and key head RMS-normed before the RoPE (Qwen3.5).
    pub qk_norm: bool,
    /// `q_proj`, `k_proj`, `v_proj` have biases (Qwen2.5).
    pub qkv_bias: bool,
    /// The scale of the attention scores when it is not `1/√head_dim` (Granite's `attention_multiplier`).
    pub attn_scale: Option<f32>,
    /// Granite's multipliers, folded into the weights at load (`model::adapt`).
    pub granite: Option<GraniteConfig>,
    /// YaRN's RoPE (Ministral 3).
    pub yarn: Option<Yarn>,
    /// No position in the attention (Granite 4 H): RoPE tables of the identity.
    pub nope: bool,
    /// The linear layers are Mamba2 (Granite 4), in the DeltaNet's places (`model::adapt` lays their tensors out as the
    /// DeltaNet's: `[C | B | x]`, `z`, `dt` in `a`, zeros in `b`).
    pub mamba: bool,
    /// The dense MLP is a stand-in of zeros (Granite 3's mixture has no shared expert): `model::adapt` writes it.
    pub zero_shared: bool,
    /// The per-head norms are `w · rms(x)` (Qwen3), not Qwen3.5's `(1 + w) · rms(x)`.
    pub qk_norm_plain: bool,
    /// Per layer, no position in that layer's attention (SmolLM3, `no_rope_layers` 0); empty when every layer has it.
    pub no_rope: Vec<bool>,
    /// The linear layers are LFM2's gated short convolutions (`conv`), in the DeltaNet's places: `in_proj` `[B | C | x]` as
    /// `[q | k | v]` (one key head and one value head of `hidden_size`), no `z`, `a`, `b`; the conv's `conv_L_cache` taps.
    pub short_conv: bool,
    /// `lfm2_moe`'s experts (LiquidAI's): none of the first `num_dense_layers` layers, which keep the dense MLP.
    pub moe_lfm: Option<LfmMoe>,
    // ── LFM3 ──
    /// Per layer, an attention with a sliding window (`sliding_attention`); empty when no layer has one.
    pub sliding: Vec<bool>,
    /// Their window: each query attends to its own position and the `sliding_window − 1` before.
    pub sliding_window: usize,
    /// Their RoPE base (every pair rotated).
    pub rope_theta_local: f32,
    /// The pairs the other attention layers rotate, at the frequencies of the whole head (`θ^(−2i/rotary_ndims)`), the pairs
    /// after them left as they are (LFM3's zero-tail partial RoPE: `partial_rotary_factor · head_dim / 2`); 0 for all of
    /// `rotary_ndims / 2`.
    pub rope_pairs: usize,
    /// A sigmoid gate per query head on the attention's output, from its own projection of the layer's input
    /// (`self_attn.gate_proj`, `num_attention_heads` rows, fused after `[q | k | v]`): `o = h(o · h(σ(g)))`.
    pub head_gate: bool,
    /// Sandwich norms: the mixer's and the MLP's outputs RMS-normed (`post_operator_norm`, `post_ffn_norm`) before they are
    /// added to the residual.
    pub sandwich_norm: bool,
    /// `qwen4_moe` (Qwen4-35B-A3B) and `qwen4_exp` (Qwen3.8-Flash-Next): `qwen3_5_moe` with four residual streams and their
    /// gated mixers in place of the pre-norms, the hashed n-gram embedding (PLE) of some layers, a sigmoid output gate on the
    /// DeltaNet, and the QSA attention ([`Qwen4`]).
    pub qwen4: Option<Qwen4>,
    /// The DeltaNet's gated norm multiplies by `σ(z)` (Qwen4's `output_gate_type` `sigmoid`), not `silu(z)`.
    pub dn_gate_sigmoid: bool,
}

/// What Qwen4 adds to `qwen3_5_moe` (transformers' `modeling_qwen4_moe.py`).
///
/// - Residual: `hc` streams of `hidden_size` (the embedding repeated). Before each mixer and each MLP a gated mixer
///   (`Qwen4MoeTextGatedResidual`): `hn = (1 + w)·rms(x)` per stream, `u = silu(down·hn / hc)`, `m = σ(up·u)`,
///   the block's input `Σ_s m_s·hn_s / hc`, its output `y` injected into each stream with `2·σ(inject·hn / hc)_s`. The model
///   ends on one without the injection, which feeds the head (no final norm).
/// - PLE on `ple_layers` (0-indexed; the checkpoint's `ple_layer_ids` are 1-indexed): `ngram − 1` orders × `heads_per_ngram`
///   hashed rows of `ple_dim / heads` each, keys per stream and one value, a gate per stream, a depthwise conv of
///   `ple_conv` taps at dilation `ngram` over the four streams, all added to the streams.
/// - QSA: every position visible while the complete blocks of `compress` tokens number at most `budget / compress`, i.e. up to
///   `budget + compress − 1` positions; beyond, the indexer selects (not implemented: the engine refuses those positions).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4 {
    pub hc: usize,
    pub lowrank: usize,
    pub ple_layers: Vec<usize>,
    pub ple_dim: usize,
    pub ple_conv: usize,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    /// The token that starts a new n-gram segment and pads the history (`eos_token_id`, the first when a list).
    pub eos: u32,
    pub budget: usize,
    pub compress: usize,
    /// The indexer's query heads and their width (`indexer_n_heads`, `indexer_head_dim`; one key head).
    pub index_heads: usize,
    pub index_dim: usize,
}

impl Qwen4 {
    /// The positions the attention sees whole without the QSA indexer.
    pub fn dense_positions(&self) -> usize {
        self.budget + self.compress - 1
    }

    /// The rows of a mixer's `[down; inject]` copy: `lowrank + hc` padded with zero rows to a multiple of 128 (the block
    /// prefill's GEMMs take whole tiles of columns; a row of its output then starts on a 256-byte boundary).
    pub fn dn_rows(&self) -> usize {
        (self.lowrank + self.hc).next_multiple_of(128)
    }
}

/// LiquidAI's expert block (`Lfm2MoeSparseMoeBlock`): a sigmoid route chosen with a bias per expert (`expert_bias`), its
/// weights divided by their sum when [`QwenMoe::norm_topk_prob`], times `routed_scaling_factor`; no shared expert, the
/// experts' sum added to the residual. The first `dense_layers` layers have the dense MLP (`intermediate_size`).
#[derive(Debug, Clone, Copy)]
pub struct LfmMoe {
    pub dense_layers: usize,
    pub scale: f32,
}

/// Granite's four multipliers: `embedding_multiplier` into the embedding table, `residual_multiplier` into every
/// projection that ends on the residual (`o_proj`, the MLP's and the experts' `down`, Mamba's `out_proj`),
/// `1/logits_scaling` into the language head, each product rounded once to bf16; `attention_multiplier` the scale.
#[derive(Debug, Clone, Copy)]
pub struct GraniteConfig {
    pub embedding_multiplier: f32,
    pub residual_multiplier: f32,
    pub logits_scaling: f32,
}

/// YaRN (`rope_type` `yarn`), as transformers' `_compute_yarn_parameters` (herbert-jit-q4's `core/config.rs`).
#[derive(Debug, Clone, Copy)]
pub struct Yarn {
    pub factor: f64,
    pub original_max_position_embeddings: usize,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub attention_factor: f64,
    pub truncate: bool,
}

impl Yarn {
    /// The inverse frequencies of the `rotary_ndims / 2` pairs.
    pub fn inv_freq(&self, theta: f32, rotary_ndims: usize) -> Vec<f32> {
        let dim = rotary_ndims as f64;
        let correction = |rotations: f64| dim * (self.original_max_position_embeddings as f64 / (rotations * 2.0 * std::f64::consts::PI)).ln() / (2.0 * (theta as f64).ln());
        let (mut low, mut high) = (correction(self.beta_fast), correction(self.beta_slow));
        if self.truncate {
            (low, high) = (low.floor(), high.ceil());
        }
        let (low, mut high) = (low.max(0.0), high.min(dim - 1.0));
        if low == high {
            high += 0.001;
        }
        (0..rotary_ndims / 2)
            .map(|i| {
                let pos_freq = theta.powf((2 * i) as f32 / rotary_ndims as f32);
                let extrapolation = 1.0 / pos_freq;
                let interpolation = 1.0 / (self.factor as f32 * pos_freq);
                let ramp = (((i as f32) - low as f32) / (high - low) as f32).clamp(0.0, 1.0);
                let keep = 1.0 - ramp;
                interpolation * (1.0 - keep) + extrapolation * keep
            })
            .collect()
    }
}

/// The width of the zero shared expert a mixture without one runs as its dense MLP.
pub const ZERO_SHARED_WIDTH: usize = 256;

impl Config {
    /// Reads `config.json`.
    pub fn from_file(path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(path)?;
        Self::from_json(&content)
    }

    /// Parses the JSON text. The text fields may sit at the top level or under
    /// `text_config` (the multimodal packaging of Qwen3.5); the top level wins
    /// for `tie_word_embeddings` when both are present, as Hugging Face does.
    pub fn from_json(content: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(content).map_err(|e| HerbertError::Config(format!("config.json: {e}")))?;
        let text = root.get("text_config").unwrap_or(&root);
        let field = |key: &str| text.get(key).or_else(|| root.get(key));
        let missing = |key: &str| HerbertError::Config(format!("config.json: missing {key}"));
        let usize_of = |key: &str| -> Result<usize> {
            field(key).and_then(Value::as_u64).map(|n| n as usize).ok_or_else(|| missing(key))
        };
        let model_type = field("model_type").and_then(Value::as_str).ok_or_else(|| missing("model_type"))?.to_string();
        if matches!(model_type.as_str(), "qwen2" | "qwen3" | "smollm3" | "granite" | "granitemoe" | "granitemoehybrid" | "ministral3") {
            return Self::from_other(&root, text, model_type);
        }
        if matches!(model_type.as_str(), "lfm2" | "lfm2_moe" | "lfm3") {
            // LFM3-VL (`lfm3_vl`): the language model's fields under `text_config`.
            return Self::from_lfm2(text, model_type);
        }
        if model_type == "olala" {
            // Olala has an engine of its own (`vk::olala::OlalaEngine`, which reads its `OlalaConfig`): nothing of this
            // Config describes it. The configuration is checked here so that the error names it.
            let olala = crate::core::olala::OlalaConfig::from_root(&root)?;
            return Err(HerbertError::Config(format!("olala ({}): served by vk::olala::OlalaEngine (herbert-vk-olala), not by the Qwen engine", olala.summary())));
        }
        if !["qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text", "qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"].contains(&model_type.as_str()) {
            return Err(HerbertError::Config(format!(
                "model_type {model_type:?}: this engine serves qwen3_5, qwen3_5_moe, qwen4_moe and qwen4_exp (text), qwen2, qwen3, smollm3, granite, granitemoe, granitemoehybrid, ministral3, lfm2, lfm2_moe, lfm3"
            )));
        }
        let is_qwen4 = model_type.starts_with("qwen4");
        let qwen4 = if is_qwen4 {
            let eos = match field("eos_token_id") {
                Some(Value::Array(a)) => a.first().and_then(Value::as_u64),
                Some(v) => v.as_u64(),
                None => None,
            }
            .ok_or_else(|| missing("eos_token_id"))? as u32;
            let ple_layers: Vec<usize> = field("ple_layer_ids")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_u64).map(|i| i as usize).collect())
                .unwrap_or_default();
            if ple_layers.contains(&0) {
                return Err(HerbertError::Config("config.json: ple_layer_ids are 1-indexed, 0 is not a layer".into()));
            }
            Some(Qwen4 {
                hc: usize_of("hc_count")?,
                lowrank: usize_of("hc_lowrank")?,
                ple_layers: ple_layers.iter().map(|i| i - 1).collect(),
                ple_dim: usize_of("ple_embed_dim").or_else(|_| usize_of("hidden_size"))?,
                ple_conv: usize_of("ple_conv_kernel_size").unwrap_or(4),
                ngram: usize_of("ngram_size").unwrap_or(3),
                heads_per_ngram: usize_of("heads_per_ngram").unwrap_or(8),
                eos,
                budget: usize_of("indexer_budget")?,
                compress: usize_of("indexer_compress_ratio")?,
                index_heads: usize_of("indexer_n_heads").unwrap_or(4),
                index_dim: usize_of("indexer_head_dim").unwrap_or(128),
            })
        } else {
            None
        };
        // The DeltaNet's output gate: `output_gate_type` (Qwen4: sigmoid), else the hidden activation.
        let dn_gate = field("output_gate_type").and_then(Value::as_str).unwrap_or("silu");
        if !matches!(dn_gate, "silu" | "sigmoid") {
            return Err(HerbertError::Config(format!("config.json: output_gate_type {dn_gate:?} (silu or sigmoid)")));
        }
        let moe = if model_type.starts_with("qwen3_5_moe") || is_qwen4 {
            Some(QwenMoe {
                num_experts: usize_of("num_experts")?,
                top_k: usize_of("num_experts_per_tok")?,
                inter: usize_of("moe_intermediate_size")?,
                norm_topk_prob: field("norm_topk_prob").and_then(Value::as_bool).unwrap_or(true),
            })
        } else {
            None
        };
        let head_dim = usize_of("head_dim")?;
        let num_layers = usize_of("num_hidden_layers")?;
        // RoPE: `rope_parameters` on Qwen3.5, the flat keys on older packagings.
        let rope = field("rope_parameters");
        let rope_field = |key: &str| rope.and_then(|r| r.get(key)).or_else(|| field(key)).and_then(Value::as_f64);
        let rope_theta = rope_field("rope_theta").ok_or_else(|| missing("rope_theta"))? as f32;
        let partial_rotary_factor = rope_field("partial_rotary_factor").unwrap_or(1.0);
        let rotary_ndims = (head_dim as f64 * partial_rotary_factor).round() as usize;
        // Which layer is which mixer: the explicit list, or every `interval`-th layer is attention.
        let layer_types: Vec<LayerType> = match field("layer_types").and_then(Value::as_array) {
            Some(list) => list
                .iter()
                .map(|v| match v.as_str() {
                    Some("full_attention") => Ok(LayerType::FullAttention),
                    Some("linear_attention") => Ok(LayerType::LinearAttention),
                    other => Err(HerbertError::Config(format!("config.json: layer_types holds {other:?}"))),
                })
                .collect::<Result<_>>()?,
            None => {
                let interval = usize_of("full_attention_interval").unwrap_or(1).max(1);
                (0..num_layers)
                    .map(|l| if (l + 1) % interval == 0 { LayerType::FullAttention } else { LayerType::LinearAttention })
                    .collect()
            }
        };
        let has_linear = layer_types.contains(&LayerType::LinearAttention);
        let linear = |key: &str| -> Result<usize> { if has_linear { usize_of(key) } else { Ok(0) } };
        let config = Config {
            model_type,
            vocab_size: usize_of("vocab_size")?,
            hidden_size: usize_of("hidden_size")?,
            num_layers,
            num_attention_heads: usize_of("num_attention_heads")?,
            num_key_value_heads: usize_of("num_key_value_heads")?,
            head_dim,
            intermediate_size: if moe.is_some() { usize_of("shared_expert_intermediate_size")? } else { usize_of("intermediate_size")? },
            rms_norm_eps: field("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            norm_type: NormType::GemmaRMSNorm,
            rope_theta,
            rotary_ndims,
            max_position_embeddings: usize_of("max_position_embeddings")?,
            tie_word_embeddings: root
                .get("tie_word_embeddings")
                .or_else(|| text.get("tie_word_embeddings"))
                .and_then(Value::as_bool)
                .unwrap_or(false),
            hidden_act: field("hidden_act").and_then(Value::as_str).unwrap_or("silu").to_string(),
            // Qwen4's `q_proj` always carries the gate.
            attn_output_gate: is_qwen4 || field("attn_output_gate").and_then(Value::as_bool).unwrap_or(false),
            layer_types,
            linear_num_key_heads: linear("linear_num_key_heads")?,
            linear_num_value_heads: linear("linear_num_value_heads")?,
            linear_key_head_dim: linear("linear_key_head_dim")?,
            linear_value_head_dim: linear("linear_value_head_dim")?,
            linear_conv_kernel_dim: linear("linear_conv_kernel_dim")?,
            moe,
            qk_norm: true,
            qkv_bias: false,
            attn_scale: None,
            granite: None,
            yarn: None,
            nope: false,
            mamba: false,
            zero_shared: false,
            qk_norm_plain: false,
            no_rope: Vec::new(),
            short_conv: false,
            moe_lfm: None,
            sliding: Vec::new(),
            sliding_window: 0,
            rope_theta_local: 0.0,
            rope_pairs: 0,
            head_gate: false,
            sandwich_norm: false,
            dn_gate_sigmoid: dn_gate == "sigmoid",
            qwen4,
        };
        config.validate()?;
        Ok(config)
    }

    /// Qwen2.5 (`qwen2`), Granite 3 and 4 (`granite`, `granitemoe`, `granitemoehybrid`), Ministral 3 (`ministral3`):
    /// attention without the output gate, nor per-head norms, the norms `w · rms(x)`, the whole head rotated. Each read
    /// as herbert-jit-q4 reads it (`core/config.rs`).
    fn from_other(root: &Value, text: &Value, model_type: String) -> Result<Self> {
        let field = |key: &str| text.get(key).or_else(|| root.get(key));
        let missing = |key: &str| HerbertError::Config(format!("config.json: missing {key}"));
        let usize_of = |key: &str| -> Result<usize> { field(key).and_then(Value::as_u64).map(|n| n as usize).ok_or_else(|| missing(key)) };
        let f32_of = |key: &str, default: f64| field(key).and_then(Value::as_f64).unwrap_or(default) as f32;
        let refuse = |what: String| Err(HerbertError::Config(format!("config.json: {model_type} {what} is not served")));
        let granite = model_type.starts_with("granite");
        if field("attention_bias").and_then(Value::as_bool) == Some(true) || field("mlp_bias").and_then(Value::as_bool) == Some(true) {
            return refuse("with attention_bias or mlp_bias".into());
        }
        if matches!(model_type.as_str(), "qwen2" | "qwen3" | "smollm3") && field("use_sliding_window").and_then(Value::as_bool) == Some(true) {
            return refuse("with use_sliding_window".into());
        }
        if model_type == "ministral3" && field("sliding_window").and_then(Value::as_u64).is_some() {
            return refuse("with a sliding window".into());
        }
        let hidden_size = usize_of("hidden_size")?;
        let num_attention_heads = usize_of("num_attention_heads")?;
        let head_dim = if granite { hidden_size / num_attention_heads.max(1) } else { usize_of("head_dim").unwrap_or(hidden_size / num_attention_heads.max(1)) };
        let num_layers = usize_of("num_hidden_layers")?;
        let rope = field("rope_parameters").or_else(|| field("rope_scaling")).filter(|v| v.is_object());
        let rope_theta = field("rope_theta").and_then(Value::as_f64).or_else(|| rope.and_then(|r| r.get("rope_theta")).and_then(Value::as_f64)).unwrap_or(10000.0);
        let mut max_position_embeddings = usize_of("max_position_embeddings")?;
        // Ministral 3: YaRN; the queries' factor of `llama_4_scaling_beta` is exactly 1 below the pretraining context, where
        // the positions are bounded while the engine does not emit it.
        let yarn = match rope.and_then(|r| r.get("rope_type")).and_then(Value::as_str) {
            Some("yarn") => {
                let r = rope.expect("rope");
                let rf = |k: &str| r.get(k).and_then(Value::as_f64);
                let factor = rf("factor").ok_or_else(|| missing("rope_parameters.factor"))?;
                let original = r.get("original_max_position_embeddings").and_then(Value::as_u64).ok_or_else(|| missing("rope_parameters.original_max_position_embeddings"))? as usize;
                let mscale = |scale: f64, m: f64| if scale <= 1.0 { 1.0 } else { 0.1 * m * scale.ln() + 1.0 };
                let attention_factor = match (rf("attention_factor"), rf("mscale"), rf("mscale_all_dim")) {
                    (Some(a), _, _) => a,
                    (None, Some(m), Some(all)) if m != 0.0 && all != 0.0 => mscale(factor, m) / mscale(factor, all),
                    _ => mscale(factor, 1.0),
                };
                if rf("llama_4_scaling_beta").unwrap_or(0.0) != 0.0 {
                    max_position_embeddings = max_position_embeddings.min(original);
                }
                Some(Yarn {
                    factor,
                    original_max_position_embeddings: original,
                    beta_fast: rf("beta_fast").filter(|&b| b != 0.0).unwrap_or(32.0),
                    beta_slow: rf("beta_slow").filter(|&b| b != 0.0).unwrap_or(1.0),
                    attention_factor,
                    truncate: r.get("truncate").and_then(Value::as_bool).unwrap_or(true),
                })
            }
            None | Some("default") => None,
            Some(other) => return refuse(format!("with rope_type {other:?}")),
        };
        let layer_types: Vec<LayerType> = match (model_type.as_str(), field("layer_types").and_then(Value::as_array)) {
            ("granitemoehybrid", Some(list)) => list
                .iter()
                .map(|v| match v.as_str() {
                    Some("attention") => Ok(LayerType::FullAttention),
                    Some("mamba") => Ok(LayerType::LinearAttention),
                    other => Err(HerbertError::Config(format!("config.json: layer_types holds {other:?}"))),
                })
                .collect::<Result<_>>()?,
            _ => vec![LayerType::FullAttention; num_layers],
        };
        let mamba = layer_types.contains(&LayerType::LinearAttention);
        // SmolLM3: `no_rope_layers[l]` is 1 where the layer rotates, 0 where it has no position.
        let no_rope: Vec<bool> = field("no_rope_layers").and_then(Value::as_array).map(|l| l.iter().map(|v| v.as_u64() == Some(0)).collect()).unwrap_or_default();
        if !no_rope.is_empty() && no_rope.len() != num_layers {
            return refuse("whose no_rope_layers does not have one entry per layer".into());
        }
        let ml = |key: &str| -> Result<usize> { if mamba { usize_of(key) } else { Ok(0) } };
        if mamba {
            if field("mamba_proj_bias").and_then(Value::as_bool) == Some(true) || field("mamba_conv_bias").and_then(Value::as_bool) == Some(false) {
                return refuse("with mamba_proj_bias or without mamba_conv_bias".into());
            }
            if usize_of("mamba_expand")? * hidden_size != usize_of("mamba_n_heads")? * usize_of("mamba_d_head")? {
                return refuse("whose mamba_n_heads · mamba_d_head is not mamba_expand · hidden_size".into());
            }
        }
        // The MLP: the dense one, the shared one beside the experts, or a stand-in of zeros (Granite 3's mixture).
        let experts = match model_type.as_str() {
            "granitemoe" | "granitemoehybrid" => usize_of("num_local_experts").unwrap_or(0),
            _ => 0,
        };
        let (intermediate_size, zero_shared) = match model_type.as_str() {
            "granitemoe" => (ZERO_SHARED_WIDTH, true),
            "granitemoehybrid" => (usize_of("shared_intermediate_size")?, false),
            _ => (usize_of("intermediate_size")?, false),
        };
        let moe = (experts > 0).then(|| -> Result<QwenMoe> {
            Ok(QwenMoe { num_experts: experts, top_k: usize_of("num_experts_per_tok")?, inter: usize_of("intermediate_size")?, norm_topk_prob: true })
        }).transpose()?;
        let config = Config {
            vocab_size: usize_of("vocab_size")?,
            hidden_size,
            num_layers,
            num_attention_heads,
            num_key_value_heads: usize_of("num_key_value_heads")?,
            head_dim,
            intermediate_size,
            rms_norm_eps: f32_of("rms_norm_eps", 1e-6),
            norm_type: NormType::RMSNorm,
            rope_theta: rope_theta as f32,
            rotary_ndims: head_dim,
            max_position_embeddings,
            tie_word_embeddings: text.get("tie_word_embeddings").or_else(|| root.get("tie_word_embeddings")).and_then(Value::as_bool).unwrap_or(false),
            hidden_act: field("hidden_act").and_then(Value::as_str).unwrap_or("silu").to_string(),
            attn_output_gate: false,
            layer_types,
            linear_num_key_heads: ml("mamba_n_groups")?,
            linear_num_value_heads: ml("mamba_n_heads")?,
            linear_key_head_dim: ml("mamba_d_state")?,
            linear_value_head_dim: ml("mamba_d_head")?,
            linear_conv_kernel_dim: ml("mamba_d_conv")?,
            moe,
            // Qwen3 (Chocolatine 2): per-head norms `w · rms(x)`; SmolLM3: none.
            qk_norm: model_type == "qwen3",
            qkv_bias: model_type == "qwen2",
            attn_scale: if granite { Some(f32_of("attention_multiplier", 1.0 / (head_dim as f64).sqrt())) } else { None },
            granite: granite.then(|| GraniteConfig {
                embedding_multiplier: f32_of("embedding_multiplier", 1.0),
                residual_multiplier: f32_of("residual_multiplier", 1.0),
                logits_scaling: f32_of("logits_scaling", 1.0),
            }),
            yarn,
            nope: field("position_embedding_type").and_then(Value::as_str) == Some("nope"),
            mamba,
            zero_shared,
            qk_norm_plain: model_type == "qwen3",
            no_rope,
            short_conv: false,
            moe_lfm: None,
            sliding: Vec::new(),
            sliding_window: 0,
            rope_theta_local: 0.0,
            rope_pairs: 0,
            head_gate: false,
            sandwich_norm: false,
            model_type,
            qwen4: None,
            dn_gate_sigmoid: false,
        };
        config.validate()?;
        Ok(config)
    }

    /// LiquidAI's LFM2 / LFM2.5 (`lfm2`) and its experts (`lfm2_moe`), as herbert-metal-q4's `from_lfm2` reads them: `conv`
    /// and `full_attention` layers (`layer_types`, or `full_attn_idxs`), the norms `w · rms(x)`, the attention without gate
    /// nor bias, its heads normed by `w · rms(x)` (`q_layernorm`, `k_layernorm`), the whole head rotated; a SwiGLU MLP of
    /// `block_ff_dim` adjusted as `Lfm2MLP` does (`block_auto_adjust_ff_dim`: two thirds, the multiplier, rounded up to
    /// `block_multiple_of`). The short conv sits in the DeltaNet's places ([`Config::short_conv`]); the final norm is the
    /// checkpoint's `embedding_norm`, the head the embedding unless `tie_embedding` is false.
    fn from_lfm2(root: &Value, model_type: String) -> Result<Self> {
        let field = |key: &str| root.get(key);
        let missing = |key: &str| HerbertError::Config(format!("config.json: missing {key}"));
        let usize_of = |key: &str| -> Result<usize> { field(key).and_then(Value::as_u64).map(|n| n as usize).ok_or_else(|| missing(key)) };
        if field("conv_bias").and_then(Value::as_bool) == Some(true) {
            return Err(HerbertError::Config(format!("config.json: {model_type} with conv_bias is not served")));
        }
        let hidden_size = usize_of("hidden_size")?;
        let num_attention_heads = usize_of("num_attention_heads")?;
        let num_layers = usize_of("num_hidden_layers")?;
        let head_dim = field("head_dim").and_then(Value::as_u64).map(|n| n as usize).unwrap_or(hidden_size / num_attention_heads.max(1));
        // LFM3: `rope_parameters` per layer type (`full_attention`, `sliding_attention`).
        let rp = field("rope_parameters");
        let full_rp = rp.and_then(|r| r.get("full_attention")).or(rp);
        let rope_theta = full_rp.and_then(|r| r.get("rope_theta")).or_else(|| field("rope_theta")).and_then(Value::as_f64).ok_or_else(|| missing("rope_theta"))?;
        let partial = full_rp.and_then(|r| r.get("partial_rotary_factor")).and_then(Value::as_f64).unwrap_or(1.0);
        let rope_theta_local = rp.and_then(|r| r.get("sliding_attention")).and_then(|r| r.get("rope_theta")).and_then(Value::as_f64).unwrap_or(rope_theta);
        let lfm3 = model_type == "lfm3";
        for (key, t) in [("full_attention", full_rp), ("sliding_attention", rp.and_then(|r| r.get("sliding_attention")))] {
            if let Some(kind) = t.and_then(|r| r.get("rope_type")).and_then(Value::as_str).filter(|&k| k != "default") {
                return Err(HerbertError::Config(format!("config.json: {model_type} with the {key} rope_type {kind:?} is not served")));
            }
        }
        let lfm_moe = model_type == "lfm2_moe";
        let mut inter = field("block_ff_dim").or_else(|| field("intermediate_size")).and_then(Value::as_u64).ok_or_else(|| missing("block_ff_dim"))? as usize;
        if field("block_auto_adjust_ff_dim").and_then(Value::as_bool).unwrap_or(false) {
            inter = 2 * inter / 3;
            if let Some(m) = field("block_ffn_dim_multiplier").and_then(Value::as_f64) {
                inter = (m * inter as f64) as usize;
            }
            let mult = usize_of("block_multiple_of")?.max(1);
            inter = mult * inter.div_ceil(mult);
        }
        let moe = lfm_moe.then(|| -> Result<QwenMoe> {
            Ok(QwenMoe {
                num_experts: usize_of("num_experts")?,
                top_k: usize_of("num_experts_per_tok")?,
                inter: usize_of("moe_intermediate_size")?,
                norm_topk_prob: field("norm_topk_prob").and_then(Value::as_bool).unwrap_or(true),
            })
        }).transpose()?;
        if lfm_moe && field("use_expert_bias").and_then(Value::as_bool) == Some(false) {
            return Err(HerbertError::Config("config.json: lfm2_moe without use_expert_bias is not served".into()));
        }
        let layer_types: Vec<LayerType> = match field("layer_types").and_then(Value::as_array) {
            Some(list) => list
                .iter()
                .map(|v| match v.as_str() {
                    Some("full_attention") | Some("sliding_attention") => Ok(LayerType::FullAttention),
                    Some("conv") => Ok(LayerType::LinearAttention),
                    other => Err(HerbertError::Config(format!("config.json: layer_types holds {other:?}"))),
                })
                .collect::<Result<_>>()?,
            None => {
                let full: Vec<u64> = field("full_attn_idxs").and_then(Value::as_array).ok_or_else(|| missing("layer_types"))?.iter().filter_map(Value::as_u64).collect();
                (0..num_layers as u64).map(|l| if full.contains(&l) { LayerType::FullAttention } else { LayerType::LinearAttention }).collect()
            }
        };
        let has_conv = layer_types.contains(&LayerType::LinearAttention);
        let conv = |v: usize| if has_conv { v } else { 0 };
        let sliding: Vec<bool> = field("layer_types").and_then(Value::as_array).map(|l| l.iter().map(|v| v.as_str() == Some("sliding_attention")).collect()).unwrap_or_default();
        let sliding_window = field("sliding_window").and_then(Value::as_u64).unwrap_or(0) as usize;
        if sliding.contains(&true) && sliding_window == 0 {
            return Err(HerbertError::Config(format!("config.json: {model_type} has sliding_attention layers but no sliding_window")));
        }
        let sliding = if sliding.contains(&true) { sliding } else { Vec::new() };
        let config = Config {
            vocab_size: usize_of("vocab_size")?,
            hidden_size,
            num_layers,
            num_attention_heads,
            num_key_value_heads: usize_of("num_key_value_heads")?,
            head_dim,
            intermediate_size: inter,
            rms_norm_eps: field("norm_eps").or_else(|| field("block_norm_eps")).and_then(Value::as_f64).unwrap_or(1e-5) as f32,
            norm_type: NormType::RMSNorm,
            rope_theta: rope_theta as f32,
            rotary_ndims: head_dim,
            max_position_embeddings: usize_of("max_position_embeddings")?,
            tie_word_embeddings: field("tie_embedding").or_else(|| field("tie_word_embeddings")).and_then(Value::as_bool).unwrap_or(true),
            hidden_act: "silu".into(),
            attn_output_gate: false,
            layer_types,
            linear_num_key_heads: conv(1),
            linear_num_value_heads: conv(1),
            linear_key_head_dim: conv(hidden_size),
            linear_value_head_dim: conv(hidden_size),
            linear_conv_kernel_dim: if has_conv { usize_of("conv_L_cache")? } else { 0 },
            moe,
            qk_norm: true,
            qkv_bias: false,
            attn_scale: None,
            granite: None,
            yarn: None,
            nope: false,
            mamba: false,
            zero_shared: false,
            qk_norm_plain: true,
            no_rope: Vec::new(),
            short_conv: has_conv,
            moe_lfm: lfm_moe.then(|| LfmMoe {
                dense_layers: field("num_dense_layers").and_then(Value::as_u64).unwrap_or(0) as usize,
                scale: field("routed_scaling_factor").and_then(Value::as_f64).unwrap_or(1.0) as f32,
            }),
            sliding,
            sliding_window,
            rope_theta_local: rope_theta_local as f32,
            rope_pairs: if partial < 1.0 { (partial * head_dim as f64) as usize / 2 } else { 0 },
            head_gate: lfm3,
            sandwich_norm: field("use_sandwich_norm").and_then(Value::as_bool).unwrap_or(false),
            qwen4: None,
            dn_gate_sigmoid: false,
            model_type,
        };
        config.validate()?;
        Ok(config)
    }

    /// Has layer `l` an expert block (every layer of a mixture; past the dense layers of `lfm2_moe`)?
    pub fn is_moe_layer(&self, l: usize) -> bool {
        self.moe.is_some() && self.moe_lfm.is_none_or(|m| l >= m.dense_layers)
    }

    /// Is layer `l` an attention with a sliding window (LFM3's `sliding_attention`)?
    pub fn is_sliding(&self, l: usize) -> bool {
        self.sliding.get(l).copied().unwrap_or(false)
    }

    /// The inverse frequencies of the `rotary_ndims / 2` pairs of a layer that is not sliding: YaRN's (Ministral 3), zeros
    /// with no position (Granite 4 H), the progression of the whole head otherwise, the pairs past [`Config::rope_pairs`]
    /// at zero (cos 1, sin 0: left as they are).
    pub fn inv_freq(&self) -> Vec<f32> {
        let half = self.rotary_ndims / 2;
        match &self.yarn {
            _ if self.nope => vec![0.0; half],
            Some(y) => y.inv_freq(self.rope_theta, self.rotary_ndims),
            None => {
                let pairs = if self.rope_pairs > 0 { self.rope_pairs } else { half };
                (0..half).map(|i| if i < pairs { 1.0 / self.rope_theta.powf((2 * i) as f32 / self.rotary_ndims as f32) } else { 0.0 }).collect()
            }
        }
    }

    /// Is layer `l` a GatedDeltaNet layer?
    pub fn is_deltanet_layer(&self, l: usize) -> bool {
        self.layer_types.get(l) == Some(&LayerType::LinearAttention)
    }

    /// Rows of `q_proj` without the gate: `num_attention_heads · head_dim`.
    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    /// Rows of `k_proj` and `v_proj`: `num_key_value_heads · head_dim`.
    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    fn validate(&self) -> Result<()> {
        let refuse = |what: &str| Err(HerbertError::Config(format!("config.json: {what}")));
        if self.hidden_size == 0 || self.num_layers == 0 || self.vocab_size == 0 || self.intermediate_size == 0 {
            return refuse("a dimension is zero");
        }
        if self.layer_types.len() != self.num_layers {
            return refuse("layer_types does not have one entry per layer");
        }
        if self.num_attention_heads == 0 || self.num_key_value_heads == 0 || !self.num_attention_heads.is_multiple_of(self.num_key_value_heads) {
            return refuse("num_attention_heads must be a positive multiple of num_key_value_heads");
        }
        if self.head_dim == 0 || self.rotary_ndims == 0 || self.rotary_ndims > self.head_dim {
            return refuse("rotary_ndims must lie in 1..=head_dim");
        }
        if self.layer_types.contains(&LayerType::LinearAttention)
            && (self.linear_num_key_heads == 0
                || self.linear_num_value_heads == 0
                || !self.linear_num_value_heads.is_multiple_of(self.linear_num_key_heads)
                || self.linear_key_head_dim == 0
                || self.linear_value_head_dim == 0
                || self.linear_conv_kernel_dim == 0)
        {
            return refuse("the linear_* fields of the GatedDeltaNet mixer are missing or inconsistent");
        }
        // The route's kernel: one group of `num_experts` invocations rounded up to whole subgroups (at most 1 024), `top_k` ≤ 16;
        // a multiple of 4 experts (Granite 3.1 3B-A800M: 40).
        if self.moe.is_some_and(|m| m.top_k == 0 || m.top_k > m.num_experts || m.top_k > 16 || m.num_experts > 1024 || !m.num_experts.is_multiple_of(4) || m.inter == 0 || !m.inter.is_multiple_of(32)) {
            return refuse("the experts of qwen3_5_moe are inconsistent (or not what the route's kernel takes)");
        }
        // LFM2's short conv: its taps in registers (`conv_L_cache` 3 on every LFM2).
        if self.short_conv && !(2..=8).contains(&self.linear_conv_kernel_dim) {
            return refuse("conv_L_cache must lie in 2..=8");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// LFM3-1.7B's `config.json` (LiquidAI, transformers 5.12.1), its layer list shortened to its first eight layers.
    const LFM3: &str = r#"{
        "architectures": ["Lfm3ForCausalLM"], "model_type": "lfm3", "conv_L_cache": 7, "conv_bias": false, "head_dim": 128,
        "hidden_size": 2048, "intermediate_size": 7680, "max_position_embeddings": 262144, "norm_eps": 1e-05,
        "num_attention_heads": 16, "num_hidden_layers": 8, "num_key_value_heads": 4, "sliding_window": 256,
        "tie_word_embeddings": true, "use_sandwich_norm": true, "vocab_size": 128000,
        "layer_types": ["conv", "conv", "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv"],
        "rope_parameters": {
            "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
            "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}
        }
    }"#;

    #[test]
    fn lfm3_reads_its_three_layer_kinds_and_its_rope() {
        let c = Config::from_json(LFM3).expect("lfm3");
        assert_eq!(c.model_type, "lfm3");
        assert!(c.short_conv && c.head_gate && c.sandwich_norm && c.qk_norm && c.qk_norm_plain && c.tie_word_embeddings);
        assert_eq!((c.linear_conv_kernel_dim, c.intermediate_size, c.rotary_ndims), (7, 7680, 128));
        assert_eq!(c.layer_types.iter().filter(|&&t| t == LayerType::FullAttention).count(), 3);
        assert_eq!(c.sliding, vec![false, false, false, false, true, false, false, false]);
        assert_eq!((c.sliding_window, c.rope_theta, c.rope_theta_local, c.rope_pairs), (256, 1e6, 1e4, 32));
        // The zero-tail partial RoPE: 32 pairs at the frequencies of the whole head, 32 left as they are.
        let f = c.inv_freq();
        assert_eq!(f.len(), 64);
        assert_eq!(f[0], 1.0);
        assert_eq!(f[1], 1.0 / 1e6f32.powf(2.0 / 128.0));
        assert!(f[31] > 0.0 && f[32..].iter().all(|&x| x == 0.0));
    }

    #[test]
    fn lfm3_attention_shape_has_the_gate_padding_and_window() {
        use crate::vk::types::AttnShape;
        let c = Config::from_json(LFM3).expect("lfm3");
        let a = AttnShape::from_config(&c, 4096);
        // `[q | k | v | gate]`: 2048 + 2 · 512 + 16.
        assert_eq!((a.gate_at(), a.qkv_width()), (3072, 3088));
        let p = a.padded(64);
        assert_eq!((p.pad, p.qkv_width()), (48, 3136));
        assert_eq!(a.padded(128).qkv_width(), 3200);
        assert_eq!(a.windowed(256).window, 256);
        assert_ne!(a.tag(), p.tag());
        // Without the gate (LFM2) the projection is never padded.
        let lfm2 = Config::from_json(&LFM3.replace("\"lfm3\"", "\"lfm2\"")).expect("lfm2");
        assert_eq!(AttnShape::from_config(&lfm2, 4096).padded(64).qkv_width(), 3072);
    }
}
