//! The definitions the kernels, the engine and the probe share: the layout of
//! the decode state, what an emitter returns, the output modes of a
//! projection, and the geometry of the two kinds of layer — built from the
//! model's `Config` in one place.

use crate::core::config::Config;

/// The decode state (`state` buffer, `u32`): the token fed, its position (the
/// first row's in a prefill block), the argmax of the logits, the rows of the
/// block.
pub const STATE_TOKEN: u32 = 0;
pub const STATE_POS: u32 = 1;
pub const STATE_ARGMAX: u32 = 2;
/// Rows of the prefill block being run (1 in decode).
pub const STATE_ROWS: u32 = 3;

/// An emitted module: its name (one pipeline per distinct name), its words,
/// its storage bindings in binding order, the subgroup size it was written for
/// (the pipeline requires it).
pub struct Emitted {
    pub name: String,
    pub words: Vec<u32>,
    pub bindings: u32,
    pub subgroup: u32,
    /// The bindings that are uniform texel buffers (bit `i`: binding `i`), read through the sampler's format conversion
    /// ([`crate::spv::Kernel::texel_buffer`]); the others are storage buffers.
    pub texel: u32,
}

/// Where a projection writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Out {
    /// `y[n] = bf16(acc)`.
    Bf16,
    /// `y[n] = acc` in f32.
    F32,
    /// `y[n] = bf16(y[n] + bf16(acc))`: the projection and the residual add.
    Residual,
}

/// Geometry of an attention layer.
#[derive(Clone, Copy, Debug)]
pub struct AttnShape {
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub rotary: u32,
    /// Positions the KV cache holds.
    pub capacity: u32,
    pub eps: f32,
    /// `q_proj` carries `[Q_h | gate_h]` per head and the output is gated by `σ(gate)` (Qwen3.5); otherwise Q alone.
    pub gated: bool,
    /// Each query and key head RMS-normed by `(1 + w)` before the RoPE (Qwen3.5).
    pub qk_norm: bool,
    /// `q_proj`, `k_proj`, `v_proj` have biases (Qwen2.5), added before the RoPE and the cache, one bf16 rounding.
    pub bias: bool,
    /// The scale of the scores: `1/√head_dim`, or Granite's `attention_multiplier`.
    pub scale: f32,
    /// The per-head norms `(1 + w) · rms(x)` (Qwen3.5) rather than `w · rms(x)` (Qwen3).
    pub qk_plus_one: bool,
    /// LFM3's gate per query head: its `heads` values after `[q | k | v]` in each row of the projection, the attention's
    /// output of head `h` multiplied by `h(σ(g_h))`.
    pub head_gate: bool,
    /// Columns of zero weights at the end of the projection's rows, so its width is a multiple of the GEMM tile (`proj.pad`,
    /// with LFM3's gate only).
    pub pad: u32,
    /// A sliding window (LFM3's `sliding_attention`): each query sees its own position and the `window − 1` before; 0: all.
    pub window: u32,
}

impl AttnShape {
    /// Qwen3.5-0.8B with 4096 positions, for the offline emission.
    pub const QWEN35_0_8B: AttnShape = AttnShape { heads: 8, kv_heads: 2, head_dim: 256, rotary: 64, capacity: 4096, eps: 1e-6, gated: true, qk_norm: true, bias: false, scale: 0.0625, qk_plus_one: true, head_gate: false, pad: 0, window: 0 };

    /// The Qwen3.5 attention (gated, per-head norms, `1/√head_dim`), what the prefill's kernels serve.
    pub fn is_qwen35(&self) -> bool {
        self.gated && self.qk_norm && self.qk_plus_one && !self.bias && self.scale == 1.0 / (self.head_dim as f32).sqrt()
    }

    /// What tells the emitted kernels of a non-Qwen3.5 attention apart, for their names.
    pub fn tag(&self) -> String {
        if self.is_qwen35() {
            String::new()
        } else {
            let lfm3 = if self.head_gate || self.pad > 0 || self.window > 0 { format!("_hg{}p{}w{}", u8::from(self.head_gate), self.pad, self.window) } else { String::new() };
            format!("_g{}n{}{}b{}s{:08x}r{}{lfm3}", u8::from(self.gated), u8::from(self.qk_norm), if self.qk_plus_one { "" } else { "w" }, u8::from(self.bias), self.scale.to_bits(), self.rotary)
        }
    }

    /// Elements from one query head to the next in `q_proj`'s output.
    pub fn q_stride(&self) -> u32 {
        if self.gated { 2 * self.head_dim } else { self.head_dim }
    }

    pub fn from_config(c: &Config, capacity: usize) -> AttnShape {
        AttnShape {
            heads: c.num_attention_heads as u32,
            kv_heads: c.num_key_value_heads as u32,
            head_dim: c.head_dim as u32,
            rotary: c.rotary_ndims as u32,
            capacity: capacity as u32,
            eps: c.rms_norm_eps,
            gated: c.attn_output_gate,
            qk_norm: c.qk_norm,
            bias: c.qkv_bias,
            scale: c.attn_scale.unwrap_or(1.0 / (c.head_dim as f32).sqrt()),
            qk_plus_one: !c.qk_norm_plain,
            head_gate: c.head_gate,
            pad: 0,
            window: 0,
        }
    }

    /// The same, the projection's width rounded up to a multiple of `m` (0 or 1: as is) when it has LFM3's gate (the others
    /// are multiples of the head already).
    pub fn padded(self, m: u32) -> AttnShape {
        let raw = self.q_width() + 2 * self.kv_width() + self.gate_width();
        let pad = if self.head_gate && m > 1 { raw.div_ceil(m) * m - raw } else { 0 };
        AttnShape { pad, ..self }
    }

    /// The same with a sliding window of `window` positions.
    pub fn windowed(self, window: u32) -> AttnShape {
        AttnShape { window, ..self }
    }

    /// LFM3's gate columns: `heads` after `[q | k | v]`, none otherwise.
    pub fn gate_width(&self) -> u32 {
        if self.head_gate { self.heads } else { 0 }
    }

    /// The column of head 0's gate (LFM3) in a row of the projection.
    pub fn gate_at(&self) -> u32 {
        self.q_width() + 2 * self.kv_width()
    }

    /// Width of `q_proj`'s output: Q and its gate, interleaved per head as the
    /// checkpoint stores them, `[Q_h (hd) | gate_h (hd)]`; Q alone without the gate.
    pub fn q_width(&self) -> u32 {
        self.heads * self.q_stride()
    }
    pub fn kv_width(&self) -> u32 {
        self.kv_heads * self.head_dim
    }
    /// Width of the fused `[q | k | v]` projection (LFM3: `[q | k | v | gate | padding]`).
    pub fn qkv_width(&self) -> u32 {
        self.q_width() + 2 * self.kv_width() + self.gate_width() + self.pad
    }
    /// Width of the attention output, the input of `o_proj`.
    pub fn out_width(&self) -> u32 {
        self.heads * self.head_dim
    }
}

/// Geometry of a GatedDeltaNet layer. The fused projection writes f32
/// `[q (nk·dk) | k (nk·dk) | v (nv·dv) | z (nv·dv) | a (nv) | b (nv)]`.
#[derive(Clone, Copy, Debug)]
pub struct DeltaShape {
    pub k_heads: u32,
    pub v_heads: u32,
    pub k_dim: u32,
    pub v_dim: u32,
    pub conv: u32,
    pub eps: f32,
    /// Columns of zero weights after `b`, so the projection's width is a
    /// multiple of the GEMM tile (`proj.pad`); its rows stride is the padded width.
    pub pad: u32,
    /// LFM2's gated short conv in the DeltaNet's places: the projection is `[B | C | x]` alone (`[q | k | v]`, one head
    /// of `hidden` each), no `z`, `a`, `b`, no recurrent state.
    pub short: bool,
    /// The gated norm multiplies by `σ(z)` (Qwen4's `output_gate_type` `sigmoid`), not `silu(z)`.
    pub gate_sigmoid: bool,
}

impl DeltaShape {
    /// Qwen3.5-0.8B, for the offline emission.
    pub const QWEN35_0_8B: DeltaShape = DeltaShape { k_heads: 16, v_heads: 16, k_dim: 128, v_dim: 128, conv: 4, eps: 1e-6, pad: 0, short: false, gate_sigmoid: false };

    pub fn from_config(c: &Config) -> DeltaShape {
        DeltaShape {
            k_heads: c.linear_num_key_heads as u32,
            v_heads: c.linear_num_value_heads as u32,
            k_dim: c.linear_key_head_dim as u32,
            v_dim: c.linear_value_head_dim as u32,
            conv: c.linear_conv_kernel_dim as u32,
            eps: c.rms_norm_eps,
            pad: 0,
            short: c.short_conv,
            gate_sigmoid: c.dn_gate_sigmoid,
        }
    }

    /// The same, the projection's width rounded up to a multiple of `m` (0 or 1: as is).
    pub fn padded(self, m: u32) -> DeltaShape {
        let raw = if self.short { self.conv_dim() } else { self.b_at() + self.v_heads };
        let pad = if m > 1 { raw.div_ceil(m) * m - raw } else { 0 };
        DeltaShape { pad, ..self }
    }

    pub fn key(&self) -> u32 {
        self.k_heads * self.k_dim
    }
    pub fn value(&self) -> u32 {
        self.v_heads * self.v_dim
    }
    /// Channels of the causal conv: `[q | k | v]`.
    pub fn conv_dim(&self) -> u32 {
        2 * self.key() + self.value()
    }
    pub fn z_at(&self) -> u32 {
        self.conv_dim()
    }
    pub fn a_at(&self) -> u32 {
        self.z_at() + self.value()
    }
    pub fn b_at(&self) -> u32 {
        self.a_at() + self.v_heads
    }
    /// Width of the fused projection, with its padding.
    pub fn proj_width(&self) -> u32 {
        if self.short {
            return self.conv_dim() + self.pad;
        }
        self.b_at() + self.v_heads + self.pad
    }
    /// f32 elements of the recurrent state of the layer: `[nv][dk][dv]`; none for LFM2's short conv.
    pub fn state_len(&self) -> u32 {
        if self.short {
            return 0;
        }
        self.v_heads * self.k_dim * self.v_dim
    }
    /// The elements of the conv state: `[conv_dim][conv]` (activations), LFM2's `[hidden][conv − 1]` (16-bit `B·x`).
    pub fn conv_state_len(&self) -> u32 {
        if self.short {
            return self.value() * (self.conv - 1);
        }
        self.conv_dim() * self.conv
    }
}
