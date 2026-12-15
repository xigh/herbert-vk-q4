//! The checkpoints that are not Qwen3.5, laid out as the engine reads Qwen3.5's (herbert-jit-q4's `model/loader.rs` does
//! the same at its load): new tensors written into anonymous mappings under the names the engine asks for, so that the
//! upload, the quantised copies and their cache see them as any other tensor.
//!
//! - Qwen2.5: the three biases of `q_proj`, `k_proj`, `v_proj` side by side, `{l}.self_attn.qkv_bias` (`[q | k | v]`, the
//!   layout of the ungated projection).
//! - Granite: the multipliers folded, each product rounded once to bf16: `embedding_multiplier` into the embedding table,
//!   `1/logits_scaling` into the head (a copy of the table taken before when tied), `residual_multiplier` into `o_proj`,
//!   the MLP's `down`, the experts' `down` and Mamba's `out_proj`.
//! - Granite's experts: the router and the stacked experts under the names of `qwen3_5_moe`; the shared MLP
//!   (`shared_mlp.input_linear` `[gate; up]`, `output_linear`) as the dense MLP. Beside experts it is the expert block's
//!   shared expert, whose gate `σ(shared_gate · x)` is here `σ(0) = ½` exactly (a gate of zeros), its `down` doubled,
//!   exactly. Granite 3's mixture, without a shared expert: a shared expert of zeros, `ZERO_SHARED_WIDTH` wide.
//! - Mamba2 (Granite 4 H) in the DeltaNet's places: `in_proj` `[z; x B C; dt]` split into `in_proj_qkv` (the channels
//!   reordered to `[C | B | x]`, so that C, B, x sit where q, k, v do), `in_proj_z`, `in_proj_a` (the step) and
//!   `in_proj_b` (zeros, unused); the conv's weights and biases reordered the same way; `A_log`, `dt_bias`, `D` in f32;
//!   the norm over the whole width; `out_proj`.

use super::{Checkpoint, Entry, Kind, Mapping};
use crate::core::bf16::{bf16_to_f32, f32_to_bf16};
use crate::core::config::{Config, ZERO_SHARED_WIDTH};
use crate::core::error::{HerbertError, Result};
use memmap2::MmapMut;

/// What the adaptation writes, in the fingerprint of the quantised copies' cache (`vk::engine::build_copies`): bumped whenever
/// this module changes the bytes of a tensor, so that a cache built from an earlier adaptation is found stale and rebuilt.
/// Qwen3.5's checkpoints, read as they are, keep their fingerprint.
pub const ADAPT_VERSION: &str = "adapt: qwen2 biases, granite folds and experts, mamba2 [C|B|x]; v1";

/// The conv channel the reordered channel `c` comes from: `[x | B | C]` → `[C | B | x]`.
fn mamba_channel(c: usize, key: usize, value: usize) -> usize {
    if c < key {
        value + key + c
    } else if c < 2 * key {
        value + c - key
    } else {
        c - 2 * key
    }
}

impl Checkpoint {
    /// The version of the adaptation this checkpoint went through, `None` for Qwen3.5's (read as they are).
    pub fn adaptation(&self) -> Option<&'static str> {
        (!self.config.model_type.starts_with("qwen3_5")).then_some(ADAPT_VERSION)
    }

    /// A tensor as bf16 bits, from the checkpoint's own bytes.
    fn bits(&self, key: &str) -> Result<Vec<u16>> {
        let e = self.entry(key)?;
        let n = e.elements();
        let b = self.raw_bf16(key, n)?;
        Ok(b.chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect())
    }

    fn put_bytes(&mut self, key: &str, shape: Vec<usize>, bytes: &[u8], kind: Kind, keep_f32: bool) -> Result<()> {
        let mut m = MmapMut::map_anon(bytes.len().max(1)).map_err(|e| HerbertError::ModelLoad(format!("{key}: {e}")))?;
        m[..bytes.len()].copy_from_slice(bytes);
        let map = self.maps.len();
        self.maps.push(Mapping::Anon(m));
        let raw_only = key.contains(".mlp.experts.");
        self.entries.insert(key.to_string(), Entry { shape, map, offset: 0, bytes: bytes.len(), kind, keep_f32, raw_only, raw: (map, 0, kind) });
        Ok(())
    }

    /// A bf16 tensor written under `key`.
    fn put(&mut self, key: &str, shape: Vec<usize>, data: &[u16]) -> Result<()> {
        let bytes: Vec<u8> = data.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.put_bytes(key, shape, &bytes, Kind::Bf16, false)
    }

    /// An f32 tensor written under `key`.
    fn put_f32(&mut self, key: &str, data: &[f32]) -> Result<()> {
        let bytes: Vec<u8> = data.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.put_bytes(key, vec![data.len()], &bytes, Kind::F32, true)
    }

    /// `key` ← `bf16(w · s)` (or `w / s`), each product rounded once.
    fn fold(&mut self, key: &str, s: f32, divide: bool) -> Result<()> {
        if (s == 1.0) || !self.has(key) {
            return Ok(());
        }
        let shape = self.entry(key)?.shape.clone();
        let data: Vec<u16> = self.bits(key)?.into_iter().map(|w| f32_to_bf16(if divide { bf16_to_f32(w) / s } else { bf16_to_f32(w) * s })).collect();
        self.put(key, shape, &data)
    }

    fn rename(&mut self, from: &str, to: &str) -> Result<()> {
        let e = self.entries.remove(from).ok_or_else(|| HerbertError::ModelLoad(format!("missing tensor {from}")))?;
        self.entries.insert(to.to_string(), e);
        Ok(())
    }

    /// Lay a checkpoint that is not Qwen3.5 out as Qwen3.5's (the module's header).
    pub(crate) fn adapt(&mut self) -> Result<()> {
        let c: Config = self.config.clone();
        let h = c.hidden_size;
        for l in 0..c.num_layers {
            let p = |f: &str| format!("{l}.{f}");
            if c.qkv_bias {
                let mut b = self.bits(&p("self_attn.q_proj.bias"))?;
                b.extend(self.bits(&p("self_attn.k_proj.bias"))?);
                b.extend(self.bits(&p("self_attn.v_proj.bias"))?);
                self.put(&p("self_attn.qkv_bias"), vec![b.len()], &b)?;
            }
            // The shared MLP (Granite 4) as the dense MLP.
            if self.has(&p("shared_mlp.input_linear.weight")) {
                let gu = self.bits(&p("shared_mlp.input_linear.weight"))?;
                let inter = gu.len() / 2 / h;
                self.put(&p("mlp.gate_proj.weight"), vec![inter, h], &gu[..inter * h])?;
                self.put(&p("mlp.up_proj.weight"), vec![inter, h], &gu[inter * h..])?;
                self.rename(&p("shared_mlp.output_linear.weight"), &p("mlp.down_proj.weight"))?;
                self.entries.remove(&p("shared_mlp.input_linear.weight"));
            }
            if c.zero_shared {
                let z = vec![0u16; ZERO_SHARED_WIDTH * h];
                self.put(&p("mlp.gate_proj.weight"), vec![ZERO_SHARED_WIDTH, h], &z)?;
                self.put(&p("mlp.up_proj.weight"), vec![ZERO_SHARED_WIDTH, h], &z)?;
                self.put(&p("mlp.down_proj.weight"), vec![h, ZERO_SHARED_WIDTH], &z)?;
            }
            if c.granite.is_some() && c.moe.is_some() {
                self.put(&p("mlp.shared_expert_gate.weight"), vec![h], &vec![0u16; h])?;
                if !c.zero_shared {
                    self.fold(&p("mlp.down_proj.weight"), 2.0, false)?;
                }
            }
            if c.mamba && c.is_deltanet_layer(l) {
                let (key, value, nv, ck) = (
                    c.linear_num_key_heads * c.linear_key_head_dim,
                    c.linear_num_value_heads * c.linear_value_head_dim,
                    c.linear_num_value_heads,
                    c.linear_conv_kernel_dim,
                );
                let conv = 2 * key + value;
                let w = self.bits(&p("mamba.in_proj.weight"))?;
                if w.len() != (value + conv + nv) * h {
                    return Err(HerbertError::ModelLoad(format!("layer {l}: mamba.in_proj of {} values, not {}", w.len(), (value + conv + nv) * h)));
                }
                let xbc: Vec<u16> = (0..conv).flat_map(|ch| {
                    let o = value + mamba_channel(ch, key, value);
                    w[o * h..(o + 1) * h].to_vec()
                }).collect();
                self.put(&p("linear_attn.in_proj_z.weight"), vec![value, h], &w[..value * h])?;
                self.put(&p("linear_attn.in_proj_qkv.weight"), vec![conv, h], &xbc)?;
                self.put(&p("linear_attn.in_proj_a.weight"), vec![nv, h], &w[(value + conv) * h..])?;
                self.put(&p("linear_attn.in_proj_b.weight"), vec![nv, h], &vec![0u16; nv * h])?;
                self.entries.remove(&p("mamba.in_proj.weight"));
                let cw = self.bits(&p("mamba.conv1d.weight"))?;
                let cb = self.f32(&p("mamba.conv1d.bias"), conv)?;
                let cw: Vec<u16> = (0..conv).flat_map(|ch| {
                    let o = mamba_channel(ch, key, value);
                    cw[o * ck..(o + 1) * ck].to_vec()
                }).collect();
                let cb: Vec<f32> = (0..conv).map(|ch| cb[mamba_channel(ch, key, value)]).collect();
                self.put(&p("linear_attn.conv1d.weight"), vec![conv, 1, ck], &cw)?;
                self.put_f32(&p("linear_attn.conv1d.bias"), &cb)?;
                for (from, to) in [("mamba.A_log", "linear_attn.A_log"), ("mamba.dt_bias", "linear_attn.dt_bias"), ("mamba.D", "linear_attn.D")] {
                    let v = self.f32(&p(from), nv)?;
                    self.put_f32(&p(to), &v)?;
                    self.entries.remove(&p(from));
                }
                self.rename(&p("mamba.norm.weight"), &p("linear_attn.norm.weight"))?;
                self.rename(&p("mamba.out_proj.weight"), &p("linear_attn.out_proj.weight"))?;
                for f in ["mamba.conv1d.weight", "mamba.conv1d.bias"] {
                    self.entries.remove(&p(f));
                }
            }
            if let Some(g) = c.granite {
                for f in ["self_attn.o_proj.weight", "mlp.down_proj.weight", "mlp.experts.down_proj", "linear_attn.out_proj.weight"] {
                    if !(c.zero_shared && f == "mlp.down_proj.weight") {
                        self.fold(&p(f), g.residual_multiplier, false)?;
                    }
                }
            }
        }
        if let Some(g) = c.granite {
            if !self.has("lm_head") && (g.logits_scaling != 1.0 || g.embedding_multiplier != 1.0) {
                let e = self.bits("embed_tokens")?;
                self.put("lm_head", vec![c.vocab_size, h], &e)?;
            }
            self.fold("lm_head", g.logits_scaling, true)?;
            self.fold("embed_tokens", g.embedding_multiplier, false)?;
        }
        Ok(())
    }
}
