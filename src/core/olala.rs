//! Olala (`model_type` `olala`, OVHai LLM's Olala-v1.0-mini-7A1B): the checkpoint's `config.json` read and checked,
//! and the tensors the checkpoint must hold. The contract of the port is `engines/OLALA.md`; this module is its §3
//! and §4. The same file sits in herbert-jit-q4 and herbert-metal-q4 (`src/core/olala.rs`).
//!
//! What enters: the JSON of the checkpoint. Every switch of `configuration_olala.py` that changes the computation is
//! checked against the value of the released checkpoint and refused by name otherwise, as the Hugging Face module
//! itself refuses what it no longer implements (`_check_supported_config`). What comes out: [`OlalaConfig`], the
//! numbers the kernels need, and [`OlalaConfig::tensors`], the name, format and shape of every tensor, which
//! [`OlalaConfig::check_tensors`] compares with a safetensors header.

use crate::core::error::{HerbertError, Result};
use serde_json::Value;

/// The mixer of a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OlalaMixer {
    /// `M`: Mamba-3 MIMO (`OlalaMamba3MimoFast`).
    Mamba3,
    /// `V`: differential tensor-product attention (`OlalaDifferentialTensorProductAttentionV2`).
    Attention,
}

/// The Mamba-3 MIMO mixer (`OLALA.md` §2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mamba3Shape {
    /// Heads: `2 · hidden_size / mamba_headdim` (48).
    pub heads: usize,
    /// `mamba_headdim` (64).
    pub head_dim: usize,
    /// `mamba_d_state` (128).
    pub d_state: usize,
    /// `mamba_mimo_dim` (4).
    pub rank: usize,
    /// Rotated pairs per head: `d_state / 2` made even, halved (32).
    pub angles: usize,
}

impl Mamba3Shape {
    /// `heads · head_dim` (3072): the width of `x`, `z` and of the mixer's output.
    pub fn inner(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Values of `in_proj` per head: `z | x | dt | A | trap` (131).
    pub fn per_head(&self) -> usize {
        2 * self.head_dim + 3
    }

    /// Rows of `in_proj` (6288).
    pub fn in_proj_rows(&self) -> usize {
        self.heads * self.per_head()
    }

    /// Rows of `in_proj_dyn`: `B[rank][d_state] | C[rank][d_state] | angles` (1056).
    pub fn dyn_rows(&self) -> usize {
        2 * self.rank * self.d_state + self.angles
    }
}

/// The attention mixer (`OLALA.md` §2.5).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TpaShape {
    /// Query heads (`num_attention_heads`, 48).
    pub q_heads: usize,
    /// Signal heads (`num_signal_heads_diff`, 36): the width of the output, `signal_heads · head_dim`.
    pub signal_heads: usize,
    /// Noise heads = KV heads (12); query heads `4g … 4g + 3` read KV head `g`, the last of them is the noise.
    pub kv_heads: usize,
    /// `head_dim` (128).
    pub head_dim: usize,
    /// `tpa_rank` (4).
    pub rank: usize,
    /// `softcap_attn` (150).
    pub softcap: f32,
    /// `slw_wsize` (32768): key `j` is seen by query `i` when `j ≥ i − window`, and the scalable-softmax factor is
    /// `ln(min(pos + 1, window))`.
    pub window: usize,
    /// The bias added to the output gate before the SiLU (1.15, `zero_centered_gate`).
    pub gate_bias: f32,
}

impl TpaShape {
    /// Query heads per KV head (4): `snr + 1`.
    pub fn group(&self) -> usize {
        self.q_heads / self.kv_heads
    }

    /// Signal heads per KV head (3).
    pub fn snr(&self) -> usize {
        self.signal_heads / self.kv_heads
    }

    /// The scale of `q·kᵀ`: `1 / head_dim` (`use_completed_p`).
    pub fn scale(&self) -> f32 {
        1.0 / self.head_dim as f32
    }
}

/// The mixture of experts of every block (`OLALA.md` §2.6).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OlalaMoe {
    /// `moe_num_routed_experts` (256).
    pub experts: usize,
    /// `moe_num_active_experts` (6).
    pub top_k: usize,
    /// `moe_routed_input_dim` (384): the experts read `down_proj·x`, and `up_proj` maps their sum back.
    pub latent: usize,
    /// `moe_routed_intermediate_size` (768).
    pub inter: usize,
    /// `moe_shared_intermediate_size` (1536).
    pub shared_inter: usize,
    /// `moe_routed_scaling_factor` (2.45).
    pub scaling: f32,
}

/// What a tensor of the checkpoint is stored as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stored {
    Bf16,
    F32,
}

impl Stored {
    fn name(self) -> &'static str {
        match self {
            Stored::Bf16 => "BF16",
            Stored::F32 => "F32",
        }
    }
}

/// One tensor the checkpoint must hold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OlalaTensor {
    pub name: String,
    pub stored: Stored,
    /// Empty for the 0-dim scalars of the geodesic residuals.
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct OlalaConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    /// The mixer of each block, in order (`layers_config`).
    pub layers: Vec<OlalaMixer>,
    /// `norm_epsilon` (1e-6), every RMSNorm (B, C, q, k), all zero-centred: `(1 + w) · rms(x)`.
    pub eps: f32,
    pub mamba: Mamba3Shape,
    pub attn: TpaShape,
    pub moe: OlalaMoe,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub max_position_embeddings: usize,
}

/// The released value of each switch that changes the computation (`configuration_olala.py` and `config.json` of HF
/// commit `b40f816`, 2026-11-19), then what a key absent from the file means: the `OlalaConfig.__init__` default
/// (`Some`; refused when it differs from the released value), or `None` for the keys the class does not declare
/// (they must be present). The released file holds them all.
const BOOLS: &[(&str, bool, Option<bool>)] = &[
    ("moe", true, Some(false)),
    ("cosnet", false, Some(false)),
    ("geodesic_update", true, Some(false)),
    ("final_norm", false, Some(true)),
    ("normalize_embeddings", false, Some(false)),
    ("normalize_embeddings_ngpt", true, Some(false)),
    ("normalize_lm_head", false, Some(false)),
    ("logits_scaling_ngpt", false, Some(false)),
    ("zero_centered_gamma", true, Some(false)),
    ("zero_centered_gate", true, Some(false)),
    ("gate_attn", true, Some(false)),
    ("mixer_gn", false, Some(true)),
    ("token_shift_attn", true, Some(false)),
    ("token_conv1d_attn", false, Some(false)),
    ("qk_norm", true, Some(true)),
    ("scalable_softmax", true, Some(true)),
    ("use_completed_p", true, Some(false)),
    ("xsa", false, Some(false)),
    ("mamba3_remove_conv", true, Some(true)),
    ("mamba3_postgate_norm", false, Some(false)),
    ("mamba3_is_id_rms", true, None),
    ("mamba3_rope", true, None),
    ("use_value_embedding", false, Some(false)),
    ("ngram_embeddings", false, None),
    ("patch_level_training", false, Some(false)),
    ("vwn", false, None),
    ("resformer", false, None),
    ("layer_norm_scaling", false, Some(false)),
    ("moe_shared_expert_gate", false, Some(false)),
    ("tie_lm_head", false, Some(false)),
    ("tie_word_embeddings", false, Some(false)),
    ("complete_slw", false, Some(false)),
];

/// Every default of these in `OlalaConfig.__init__` is the released value.
const STRS: &[(&str, &str)] =
    &[("normalization_type", "rmsnorm"), ("gate_type", "elementwise"), ("gate_act", "silu"), ("rope_type", ""), ("mlp_type", "simple")];

/// Keys that only exist on pruned or otherwise modified checkpoints; any of them present is refused.
const ABSENT: &[&str] = &["skip_moe_layers", "skip_mixer_layers", "layer_idx_map"];

impl OlalaConfig {
    /// Reads and checks the top-level JSON object of `config.json`.
    pub fn from_root(root: &Value) -> Result<Self> {
        let no = |what: String| HerbertError::Config(format!("config.json: olala {what} is not served (engines/OLALA.md §4)"));
        let refuse = |what: String| -> Result<Self> { Err(no(what)) };
        let missing = |key: &str| HerbertError::Config(format!("config.json: olala, missing {key}"));
        let usize_of = |key: &str| -> Result<usize> { root.get(key).and_then(Value::as_u64).map(|n| n as usize).ok_or_else(|| missing(key)) };
        let f64_of = |key: &str| -> Result<f64> { root.get(key).and_then(Value::as_f64).ok_or_else(|| missing(key)) };

        if root.get("model_type").and_then(Value::as_str) != Some("olala") {
            return Err(HerbertError::Config("config.json: model_type is not olala".into()));
        }
        for &(key, released, default) in BOOLS {
            let value = match root.get(key) {
                Some(v) => v.as_bool().ok_or_else(|| HerbertError::Config(format!("config.json: olala {key} is not a boolean")))?,
                None => match default {
                    Some(d) => d,
                    None => return Err(missing(key)),
                },
            };
            if value != released {
                return refuse(format!("with {key} = {value}"));
            }
        }
        for &(key, released) in STRS {
            let value = root.get(key).and_then(Value::as_str).unwrap_or(released);
            if value != released {
                return refuse(format!("with {key} = {value:?}"));
            }
        }
        for &key in ABSENT {
            if root.get(key).is_some_and(|v| !v.is_null() && v.as_array().is_none_or(|a| !a.is_empty())) {
                return refuse(format!("with {key}"));
            }
        }
        if root.get("rope_theta").and_then(Value::as_f64).unwrap_or(0.0) > 0.0 {
            return refuse("with a RoPE (rope_theta > 0)".into());
        }
        if root.get("layers_mlp_config").and_then(Value::as_str).is_some_and(|s| s.chars().any(|c| c != 'm')) {
            return refuse("with dense MLP blocks (layers_mlp_config holds 'd')".into());
        }
        if root.get("layers_ve_config").and_then(Value::as_str).is_some_and(|s| s.contains('1')) {
            return refuse("with value embeddings".into());
        }
        if root.get("artificial_seq_len").and_then(Value::as_u64).unwrap_or(0) != 0 {
            return refuse("with artificial_seq_len".into());
        }

        let layers_config = root.get("layers_config").and_then(Value::as_str).ok_or_else(|| missing("layers_config"))?;
        let layers = layers_config
            .chars()
            .map(|c| match c {
                'M' => Ok(OlalaMixer::Mamba3),
                'V' => Ok(OlalaMixer::Attention),
                other => Err(no(format!("with layer type {other:?} in layers_config"))),
            })
            .collect::<Result<Vec<_>>>()?;
        if let Some(n) = root.get("num_hidden_layers").and_then(Value::as_u64) {
            if n as usize != layers.len() {
                return refuse(format!("whose num_hidden_layers {n} is not the length of layers_config ({})", layers.len()));
            }
        }

        let hidden_size = usize_of("hidden_size")?;
        let head_dim_m = usize_of("mamba_headdim")?;
        let d_state = usize_of("mamba_d_state")?;
        if usize_of("mamba_ngroups")? != 1 {
            return refuse("with mamba_ngroups other than 1".into());
        }
        if usize_of("expand_factor")? != 2 {
            return refuse("with expand_factor other than 2 (the module's d_inner is 2·hidden_size)".into());
        }
        if (2 * hidden_size) % head_dim_m != 0 {
            return refuse("whose 2·hidden_size is not a multiple of mamba_headdim".into());
        }
        let mut split = d_state / 2;
        split -= split % 2;
        let mamba = Mamba3Shape { heads: 2 * hidden_size / head_dim_m, head_dim: head_dim_m, d_state, rank: usize_of("mamba_mimo_dim")?, angles: split / 2 };

        let q_heads = usize_of("num_attention_heads")?;
        let signal_heads = match root.get("num_signal_heads_diff").and_then(Value::as_u64) {
            Some(n) if n > 0 => n as usize,
            _ => q_heads / 2,
        };
        let kv_heads = q_heads - signal_heads.min(q_heads);
        if kv_heads == 0 || signal_heads % kv_heads != 0 {
            return refuse(format!("with {signal_heads} signal heads out of {q_heads} (signal must be a multiple of noise)"));
        }
        let attn = TpaShape {
            q_heads,
            signal_heads,
            kv_heads,
            head_dim: usize_of("head_dim")?,
            rank: usize_of("tpa_rank")?,
            softcap: f64_of("softcap_attn")? as f32,
            window: usize_of("slw_wsize")?,
            gate_bias: 1.15,
        };
        if attn.softcap <= 0.0 {
            return refuse("without the attention softcap".into());
        }
        if attn.window == 0 {
            return refuse("without slw_wsize".into());
        }

        let latent = usize_of("moe_routed_input_dim")?;
        if latent == 0 {
            return refuse("without the latent MoE (moe_routed_input_dim 0)".into());
        }
        let moe = OlalaMoe {
            experts: usize_of("moe_num_routed_experts")?,
            top_k: usize_of("moe_num_active_experts")?,
            latent,
            inter: usize_of("moe_routed_intermediate_size")?,
            shared_inter: usize_of("moe_shared_intermediate_size")?,
            scaling: f64_of("moe_routed_scaling_factor")? as f32,
        };
        if moe.shared_inter == 0 {
            return refuse("without the shared expert".into());
        }
        if moe.top_k == 0 || moe.top_k > moe.experts {
            return refuse(format!("with {} experts per token out of {}", moe.top_k, moe.experts));
        }

        Ok(OlalaConfig {
            vocab_size: usize_of("vocab_size")?,
            hidden_size,
            layers,
            eps: root.get("norm_epsilon").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            mamba,
            attn,
            moe,
            bos_token_id: usize_of("bos_token_id")? as u32,
            eos_token_id: usize_of("eos_token_id")? as u32,
            max_position_embeddings: usize_of("max_position_embeddings")?,
        })
    }

    /// Parses `config.json`'s text.
    pub fn from_json(content: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(content).map_err(|e| HerbertError::Config(format!("config.json: {e}")))?;
        Self::from_root(&root)
    }

    /// One line for the logs.
    pub fn summary(&self) -> String {
        let m = self.layers.iter().filter(|&&l| l == OlalaMixer::Mamba3).count();
        format!(
            "{} blocks ({m} Mamba-3 MIMO {}×{} state {} rank {}, {} attention {}q/{}kv×{} rank {}), {} experts top {} latent {}→{}, shared {}, d {}",
            self.layers.len(),
            self.mamba.heads,
            self.mamba.head_dim,
            self.mamba.d_state,
            self.mamba.rank,
            self.layers.len() - m,
            self.attn.q_heads,
            self.attn.kv_heads,
            self.attn.head_dim,
            self.attn.rank,
            self.moe.experts,
            self.moe.top_k,
            self.moe.latent,
            self.moe.inter,
            self.moe.shared_inter,
            self.hidden_size
        )
    }

    /// Every tensor of the checkpoint, in layer order (`OLALA.md` §3).
    pub fn tensors(&self) -> Vec<OlalaTensor> {
        let d = self.hidden_size;
        let (m, a, e) = (self.mamba, self.attn, self.moe);
        let mut out = Vec::new();
        let mut push = |name: String, stored: Stored, shape: &[usize]| out.push(OlalaTensor { name, stored, shape: shape.to_vec() });
        push("model.embedding.weight".into(), Stored::Bf16, &[self.vocab_size, d]);
        push("lm_head.weight".into(), Stored::Bf16, &[self.vocab_size, d]);
        for (l, mixer) in self.layers.iter().enumerate() {
            let p = format!("model.layers.{l}.");
            for g in ["geodesic_mixer", "geodesic_mlp"] {
                for s in ["scale", "bias", "prosres_scalar"] {
                    push(format!("{p}{g}.{s}"), Stored::F32, &[]);
                }
            }
            match mixer {
                OlalaMixer::Mamba3 => {
                    push(format!("{p}mixer.in_proj.weight"), Stored::Bf16, &[m.in_proj_rows(), d]);
                    push(format!("{p}mixer.in_proj_dyn.weight"), Stored::Bf16, &[m.dyn_rows(), d]);
                    push(format!("{p}mixer.B_norm.norm.weight"), Stored::Bf16, &[m.d_state]);
                    push(format!("{p}mixer.C_norm.norm.weight"), Stored::Bf16, &[m.d_state]);
                    push(format!("{p}mixer.B_bias"), Stored::F32, &[m.heads, m.rank, m.d_state]);
                    push(format!("{p}mixer.C_bias"), Stored::F32, &[m.heads, m.rank, m.d_state]);
                    for s in ["in_proj_mimo_x", "in_proj_mimo_z", "out_proj_mimo"] {
                        push(format!("{p}mixer.{s}"), Stored::F32, &[m.heads, m.rank, m.head_dim]);
                    }
                    push(format!("{p}mixer.D"), Stored::F32, &[m.heads]);
                    push(format!("{p}mixer.dt_bias"), Stored::F32, &[m.heads]);
                    push(format!("{p}mixer_proj.weight"), Stored::Bf16, &[d, m.inner()]);
                }
                OlalaMixer::Attention => {
                    push(format!("{p}mixer.c_q.weight"), Stored::Bf16, &[a.q_heads * a.head_dim, d]);
                    push(format!("{p}mixer.W_A_k.weight"), Stored::Bf16, &[a.kv_heads * a.rank, d]);
                    push(format!("{p}mixer.W_A_v.weight"), Stored::Bf16, &[a.kv_heads * a.rank, d]);
                    push(format!("{p}mixer.W_B_k.weight"), Stored::Bf16, &[a.rank * a.head_dim, d]);
                    push(format!("{p}mixer.W_B_v.weight"), Stored::Bf16, &[a.rank * a.head_dim, d]);
                    for s in ["shift_proj_k", "shift_proj_v", "lambda_proj"] {
                        push(format!("{p}mixer.{s}.weight"), Stored::Bf16, &[a.kv_heads, d]);
                    }
                    push(format!("{p}mixer.q_norm.norm.weight"), Stored::Bf16, &[a.head_dim]);
                    push(format!("{p}mixer.k_norm.norm.weight"), Stored::Bf16, &[a.head_dim]);
                    push(format!("{p}mixer.softmax_scaler"), Stored::F32, &[a.q_heads]);
                    push(format!("{p}gate_proj.weight"), Stored::Bf16, &[a.signal_heads * a.head_dim, d]);
                    push(format!("{p}mixer_proj.weight"), Stored::Bf16, &[d, a.signal_heads * a.head_dim]);
                }
            }
            push(format!("{p}mlp.moe_gate.weight"), Stored::F32, &[e.experts, d]);
            push(format!("{p}mlp.expert_bias"), Stored::F32, &[e.experts]);
            push(format!("{p}mlp.down_proj.weight"), Stored::Bf16, &[e.latent, d]);
            push(format!("{p}mlp.up_proj.weight"), Stored::Bf16, &[d, e.latent]);
            push(format!("{p}mlp.experts.experts.weight"), Stored::Bf16, &[e.experts, e.inter, e.latent]);
            push(format!("{p}mlp.experts.output_experts.weight"), Stored::Bf16, &[e.experts, e.latent, e.inter]);
            push(format!("{p}mlp.shared_experts.fc_1.weight"), Stored::Bf16, &[e.shared_inter, d]);
            push(format!("{p}mlp.shared_experts.fc_2.weight"), Stored::Bf16, &[d, e.shared_inter]);
        }
        out
    }

    /// Compares [`Self::tensors`] with what a checkpoint holds (`dtype` and `shape` per name, as a safetensors header
    /// gives them): the first missing, extra, mis-typed or mis-shaped tensor is named.
    pub fn check_tensors<'a>(&self, held: impl IntoIterator<Item = (&'a str, &'a str, &'a [usize])>) -> Result<()> {
        let mut held: std::collections::BTreeMap<&str, (&str, &[usize])> = held.into_iter().map(|(n, t, s)| (n, (t, s))).collect();
        let bad = |what: String| Err(HerbertError::Config(format!("olala checkpoint: {what}")));
        // A checkpoint saved entirely in bf16 (the small random test models: every F32 tensor of the release stored
        // BF16) is accepted, its values widened exactly; a mix of the two is refused.
        let all_bf16 = self.tensors().iter().all(|t| held.get(t.name.as_str()).is_some_and(|h| h.0 == "BF16"));
        for t in self.tensors() {
            match held.remove(t.name.as_str()) {
                None => return bad(format!("missing {}", t.name)),
                Some((dtype, shape)) => {
                    if dtype != t.stored.name() && !all_bf16 {
                        return bad(format!("{} is {dtype}, expected {}", t.name, t.stored.name()));
                    }
                    if shape != t.shape.as_slice() {
                        return bad(format!("{} has shape {shape:?}, expected {:?}", t.name, t.shape));
                    }
                }
            }
        }
        match held.keys().next() {
            Some(extra) => bad(format!("unexpected tensor {extra}")),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `config.json` of Olala-v1.0-mini-7A1B (HF commit `b40f816`, 2026-11-19), the keys this module reads or checks.
    const RELEASED: &str = r#"{"architectures":["OlalaForCausalLM"],"model_type":"olala","artificial_seq_len":0,"bos_token_id":151643,
        "complete_slw":false,"cosnet":false,"eos_token_id":151645,"expand_factor":2,"final_norm":false,"gate_act":"silu",
        "gate_attn":true,"gate_before_norm":true,"gate_type":"elementwise","geodesic_update":true,"head_dim":128,
        "hidden_size":1536,"layer_norm_scaling":false,"layers_config":"MMMMVMMMMVMMMMVMMMMVMMMMVMMMMVMMMMVM",
        "layers_mlp_config":"","layers_ve_config":"","logits_scaling_ngpt":false,"mamba3_is_id_rms":true,
        "mamba3_postgate_norm":false,"mamba3_remove_conv":true,"mamba3_rope":true,"mamba_d_state":128,"mamba_headdim":64,
        "mamba_mimo_dim":4,"mamba_ngroups":1,"max_position_embeddings":100000,"mixer_gn":false,"mlp_type":"simple","moe":true,
        "moe_num_active_experts":6,"moe_num_routed_experts":256,"moe_routed_input_dim":384,"moe_routed_intermediate_size":768,
        "moe_routed_scaling_factor":2.45,"moe_shared_expert_gate":false,"moe_shared_intermediate_size":1536,
        "ngram_embeddings":false,"norm_epsilon":1e-06,"normalization_type":"rmsnorm","normalize_embeddings":false,
        "normalize_embeddings_ngpt":true,"normalize_lm_head":false,"num_attention_heads":48,"num_hidden_layers":36,
        "num_key_value_heads":0,"num_signal_heads_diff":36,"patch_level_training":false,"qk_norm":true,"resformer":false,
        "rope_theta":0.0,"rope_type":"","scalable_softmax":true,"slw_wsize":32768,"softcap_attn":150.0,"tie_lm_head":false,
        "tie_word_embeddings":false,"token_conv1d_attn":false,"token_shift_attn":true,"tpa_rank":4,"use_completed_p":true,
        "use_value_embedding":false,"vocab_size":151936,"vwn":false,"xsa":false,"zero_centered_gamma":true,"zero_centered_gate":true}"#;

    #[test]
    fn released_config_reads() {
        let c = OlalaConfig::from_json(RELEASED).unwrap();
        assert_eq!(c.layers.len(), 36);
        assert_eq!(c.layers.iter().filter(|&&l| l == OlalaMixer::Attention).count(), 7);
        assert_eq!((0..36).filter(|&l| c.layers[l] == OlalaMixer::Attention).collect::<Vec<_>>(), vec![4, 9, 14, 19, 24, 29, 34]);
        assert_eq!(c.mamba, Mamba3Shape { heads: 48, head_dim: 64, d_state: 128, rank: 4, angles: 32 });
        assert_eq!((c.mamba.in_proj_rows(), c.mamba.dyn_rows(), c.mamba.inner()), (6288, 1056, 3072));
        assert_eq!((c.attn.q_heads, c.attn.signal_heads, c.attn.kv_heads, c.attn.group(), c.attn.snr()), (48, 36, 12, 4, 3));
        assert_eq!((c.attn.head_dim, c.attn.rank, c.attn.window), (128, 4, 32768));
        assert_eq!(c.attn.softcap, 150.0);
        assert_eq!((c.moe.experts, c.moe.top_k, c.moe.latent, c.moe.inter, c.moe.shared_inter), (256, 6, 384, 768, 1536));
        assert_eq!(c.moe.scaling, 2.45);
        assert_eq!((c.bos_token_id, c.eos_token_id, c.vocab_size), (151643, 151645, 151936));
        // 2 + 36 · (6 geodesic + 8 MoE) + 29 · 12 Mamba + 7 · 13 attention = 945, the count of the released file.
        assert_eq!(c.tensors().len(), 945);
    }

    #[test]
    fn other_values_are_refused_by_name() {
        for (key, value) in [("cosnet", "true"), ("geodesic_update", "false"), ("xsa", "true"), ("rope_theta", "10000.0"), ("gate_type", "\"headwise\"")] {
            let text = RELEASED.replacen(&format!("\"{key}\":"), &format!("\"{key}\":{value},\"_was_{key}\":"), 1);
            let err = OlalaConfig::from_json(&text).unwrap_err().to_string();
            assert!(err.contains(key) || err.contains("RoPE"), "{key}: {err}");
        }
        let text = RELEASED.replace("MMMMVMMMMVMMMMVMMMMVMMMMVMMMMVMMMMVM", "MMMMVMMMMVMMMMVMMMMVMMMMVMMMMVMMMMVg");
        assert!(OlalaConfig::from_json(&text).is_err());
        let text = RELEASED.replace("\"model_type\":\"olala\",", "\"model_type\":\"olala\",\"skip_moe_layers\":[3],");
        assert!(OlalaConfig::from_json(&text).unwrap_err().to_string().contains("skip_moe_layers"));
    }

    #[test]
    fn check_tensors_names_the_first_fault() {
        let c = OlalaConfig::from_json(RELEASED).unwrap();
        let all = c.tensors();
        let dtype = |t: &OlalaTensor| t.stored.name();
        assert!(c.check_tensors(all.iter().map(|t| (t.name.as_str(), dtype(t), t.shape.as_slice()))).is_ok());
        let err = c.check_tensors(all.iter().skip(1).map(|t| (t.name.as_str(), dtype(t), t.shape.as_slice()))).unwrap_err().to_string();
        assert!(err.contains("missing model.embedding.weight"), "{err}");
        let err = c
            .check_tensors(all.iter().map(|t| (t.name.as_str(), if t.name.ends_with("moe_gate.weight") { "BF16" } else { dtype(t) }, t.shape.as_slice())))
            .unwrap_err()
            .to_string();
        assert!(err.contains("moe_gate.weight is BF16, expected F32"), "{err}");
    }
}
