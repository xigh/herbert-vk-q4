//! The emitted kernels of one decode step (M = 1), in the order of a layer.
//!
//! Numerical contract, the CPU engine's: bf16 in memory, f32 inside a kernel,
//! one rounding to nearest even at the output. bf16 buffers are addressed one
//! element at a time (`U16`) or by 16 bytes (`UVec4`, eight bf16) — the same
//! buffer may be bound both ways.
//!
//! The shapes, the output modes and the layout of the decode state are in
//! `types.rs`.
//!
//! Every dimension is a constant of the module; each emitter returns the words
//! and the number of storage bindings, in binding order.

use super::types::{AttnShape, DeltaShape, Emitted, Out, STATE_ARGMAX, STATE_POS, STATE_TOKEN};
use crate::spv::{Buf, Elem, Kernel, Shared};
use rspirv::spirv::Word;

/// The quantised matvec of the G31 decode work (`vk-g31-decode`, 03–04/12/2026): its options ([`Q4Opt`]: `q4.*` keys of
/// Gemma's decode), its pairs ([`g31::matvec_pair`]) and the interleaved Q4_0 layouts. Gemma's decode emits through it;
/// Qwen4's matvecs ([`MvOpt`]) stay on [`matvec_q_impl`] of this file.
pub mod g31;
pub use g31::{launch_groups, matvec_q4_groups, matvec_q4_opt, q4_interleave, q4_interleave2, q4_interleave3, q4_interleaved_row, q4_l2_row, q4_l3_row, q8_input, rmsnorm_q8, MvSpec, Q4Opt};

/// The module, named with its subgroup size: two waves of one kernel are two pipelines.
/// A kernel that keeps the DeltaNet's recurrent state in f32 where the activations are 16 bits takes `_sf32` too.
pub(crate) fn done(name: impl Into<String>, k: Kernel, bindings: u32) -> Emitted {
    let subgroup = k.subgroup();
    let sf32 = if k.binds_state_f32() { "_sf32" } else { "" };
    let texel = k.texel_mask();
    Emitted { name: format!("{}{sf32}_sg{subgroup}", name.into()), words: k.finish(), bindings, subgroup, texel }
}

/// Subgroups per workgroup for the row-per-subgroup kernels: 128 invocations.
fn rows_per_group(sg: u32) -> u32 {
    (128 / sg).max(1)
}

/// The position of the token fed.
pub(crate) fn pos(k: &mut Kernel, state: Buf) -> rspirv::spirv::Word {
    let i = k.u(STATE_POS);
    k.ld(state, i)
}

/// The first position a query sees: `len − window` when the window (LFM3's sliding layers) is shorter than the `len` causal
/// positions, else 0.
pub(crate) fn window_start(k: &mut Kernel, len: Word, window: u32) -> Word {
    if window == 0 {
        return k.u(0);
    }
    let wc = k.u(window);
    let over = k.ult(wc, len);
    let sub = k.isub(len, wc);
    let z = k.u(0);
    k.select_u(over, sub, z)
}

/// LFM3's gate per head on the attention's output `o` (already rounded): `h(o · h(σ(g)))`, `g` the 16-bit value at `at` in `qkv`.
pub(crate) fn head_gate_of(k: &mut Kernel, qkv: Buf, at: Word, o: Word) -> Word {
    let gh = k.ld(qkv, at);
    let gf = k.half_to_f(gh);
    let sg = k.sigmoid(gf);
    let sg = k.round_half(sg);
    let r = k.fmul(o, sg);
    k.f_to_half(r)
}

// ── embedding ────────────────────────────────────────────────────────────────

/// `x = embed[token]`: bindings `state, table (u32 pairs), x (u32 pairs)`;
/// groups `ceil(hidden / 2 / 256)`.
pub fn embed(hidden: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(256, sg);
    let state = k.buffer(0, Elem::U32);
    let table = k.buffer(1, Elem::U32);
    let x = k.buffer(2, Elem::U32);
    let words = hidden / 2;
    let i = k.global_id();
    let n = k.u(words);
    let inside = k.ult(i, n);
    k.if_(inside, |k| {
        let t = k.u(STATE_TOKEN);
        let token = k.ld(state, t);
        let row = k.imul(token, n);
        let at = k.iadd(row, i);
        let v = k.ld(table, at);
        k.st(x, i, v);
    });
    done(format!("embed_{hidden}"), k, 3)
}

/// [`embed`] from a quantised table (`vk::quant`'s layouts, `q8` as in [`matvec_pre_q`]): `q8 >= 3` Q4_0 (a block of 32 in
/// one `uvec4`, byte `b` of word `i` holding weight `8i + b` low and `8i + 4 + b` high, an f16 scale per block), `1` int8 per
/// block of 32 (offset binary, f16 scales), `2` int8 per row (offset binary, `(f32 scale, f32 Σq)` per row). The row of the
/// token dequantised to the engine's 16-bit format. Bindings `state, data (u32), x (16-bit), scales (u32)`; one invocation per
/// element, groups `hidden.div_ceil(256)`.
pub fn embed_q(hidden: u32, sg: u32, q8: u32) -> Emitted {
    assert!(hidden.is_multiple_of(32) && (1..=5).contains(&q8), "embed_q: hidden {hidden}, mode {q8}");
    let mut k = Kernel::new(256, sg);
    let state = k.buffer(0, Elem::U32);
    let data = k.buffer(1, Elem::U32);
    let x = k.buffer(2, Elem::U16);
    let scales = k.buffer(3, Elem::U32);
    let i = k.global_id();
    let n = k.u(hidden);
    let inside = k.ult(i, n);
    k.if_(inside, |k| {
        let t = k.u(STATE_TOKEN);
        let token = k.ld(state, t);
        let row = k.imul(token, n);
        let j = k.iadd(row, i);
        let v = embed_q_value(k, data, scales, token, j, q8);
        let h = k.f_to_half(v);
        k.st(x, i, h);
    });
    done(format!("embed_q{q8}_{hidden}"), k, 4)
}

/// Element `j` of a quantised embedding table (in `token`'s row), as f32: the dequantisation of [`embed_q`], shared with the
/// prefill's [`crate::vk::prefill::embed_rows_q`].
pub(crate) fn embed_q_value(k: &mut Kernel, data: Buf, scales: Buf, token: rspirv::spirv::Word, j: rspirv::spirv::Word, q8: u32) -> rspirv::spirv::Word {
    let five = k.u(5);
    let blk = k.shr(j, five);
    // the f16 scale of block `blk`, two per word
    let f16_scale = |k: &mut Kernel| {
        let one = k.u(1);
        let at = k.shr(blk, one);
        let w = k.ld(scales, at);
        let odd = k.and(blk, one);
        let zero = k.u(0);
        let is_lo = k.ieq(odd, zero);
        let (lo, hi) = (k.ieee_f16(w, false), k.ieee_f16(w, true));
        k.select_f(is_lo, lo, hi)
    };
    if q8 >= 3 {
        let c31 = k.u(31);
        let tt = k.and(j, c31);
        let (three, two, c7, c8, c15) = (k.u(3), k.u(2), k.u(7), k.u(8), k.u(15));
        let word_in = k.shr(tt, three);
        let base = k.shl(blk, two);
        let at = k.iadd(base, word_in);
        let word = k.ld(data, at);
        let byte = k.and(tt, three);
        let in8 = k.and(tt, c7);
        let hi = k.shr(in8, two);
        let nib_shift = k.shl(hi, two);
        let byte_shift = k.shl(byte, three);
        let sh = k.iadd(byte_shift, nib_shift);
        let raw = k.shr(word, sh);
        let nib = k.and(raw, c15);
        let off = k.xor(nib, c8);
        let qf = k.u2f(off);
        let eight = k.f(8.0);
        let q = k.fsub(qf, eight);
        let d = f16_scale(k);
        k.fmul(d, q)
    } else {
        let (two, three, c255) = (k.u(2), k.u(3), k.u(255));
        let at = k.shr(j, two);
        let word = k.ld(data, at);
        let byte = k.and(j, three);
        let sh = k.shl(byte, three);
        let raw = k.shr(word, sh);
        let u = k.and(raw, c255);
        let uf = k.u2f(u);
        let c128 = k.f(128.0);
        let q = k.fsub(uf, c128);
        let d = if q8 == 2 {
            let one = k.u(1);
            let at = k.shl(token, one);
            let bits = k.ld(scales, at);
            k.bits_to_f(bits)
        } else {
            f16_scale(k)
        };
        k.fmul(d, q)
    }
}

// ── norms ────────────────────────────────────────────────────────────────────

/// RMSNorm of one vector of `d`: `y = bf16((x·inv)·(1 + w))` (`plus_one`, the
/// Gemma convention of every Qwen3.5 norm) or `·w`, `inv = 1/√(Σx²/d + ε)`.
/// Bindings `x, w, y` (bf16); one group.
pub fn rmsnorm(d: u32, eps: f32, plus_one: bool, sg: u32) -> Emitted {
    let wg = 256;
    let mut k = Kernel::new(wg, sg);
    let x = k.buffer(0, Elem::U16);
    let w = k.buffer(1, Elem::U16);
    let y = k.buffer(2, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let lid = k.local_id();
    let (_dn, _step) = (k.u(d), k.u(wg));
    let zero_f = k.f(0.0);
    let acc = k.var_f32(zero_f);
    k.norm_for(lid, d, wg, |k, i| {
        let h = k.ld(x, i);
        let v = k.half_to_f(h);
        let a = k.get(acc);
        let s = k.fma(v, v, a);
        k.set(acc, s);
    });
    let a = k.get(acc);
    let ss = k.wg_reduce(a, scratch, false);
    let inv_d = k.f(1.0 / d as f32);
    let e = k.f(eps);
    let m = k.fmul(ss, inv_d);
    let m = k.fadd(m, e);
    let r = k.sqrt(m);
    let one = k.f(1.0);
    let inv = k.fdiv(one, r);
    k.norm_for(lid, d, wg, |k, i| {
        let h = k.ld(x, i);
        let v = k.half_to_f(h);
        let wh = k.ld(w, i);
        let mut wf = k.half_to_f(wh);
        if plus_one {
            let one = k.f(1.0);
            wf = k.fadd(wf, one);
        }
        let n = k.fmul(v, inv);
        let o = k.fmul(n, wf);
        let b = k.f_to_half(o);
        k.st(y, i, b);
    });
    done(format!("rmsnorm_{d}{}{}", if plus_one { "_p1" } else { "" }, Kernel::norm_tag(d, wg)), k, 3)
}

// ── projections ──────────────────────────────────────────────────────────────

/// `y = W·x`, `W` `[n][k]` bf16 row-major, `x` `[k]` bf16, f32 accumulation.
/// Each subgroup reduces `rows` consecutive rows of `W`, sharing the loads of
/// `x`; the lanes stride over `k` by 8 bf16 (16 bytes). Bindings `W (uvec4),
/// x (uvec4), y`; groups [`matvec_groups`].
pub fn matvec(kdim: u32, n: u32, out: Out, sg: u32, rows: u32) -> Emitted {
    matvec_ro(kdim, n, out, sg, rows, 0)
}

/// [`matvec`] with hints on the weights (`weights.ro`): bit 0, the weights and
/// `x` declared read only; bit 1, the weights read `Nontemporal`.
pub fn matvec_ro(kdim: u32, n: u32, out: Out, sg: u32, rows: u32, ro: u32) -> Emitted {
    let mut k = Kernel::new(rows_per_group(sg) * sg, sg);
    let (name, bindings) = matvec_ro_emit(&mut k, 0, None, kdim, n, out, sg, rows, ro);
    remember(done(name, k, bindings), vec![MvHalf::Ro { kdim, n, out, rows, ro, groups: 0 }], sg)
}

/// The matvecs emitted so far, by module name: their halves and subgroup ([`matvec_rows`]).
static RECIPES: std::sync::Mutex<Option<std::collections::HashMap<String, (Vec<MvHalf>, u32)>>> = std::sync::Mutex::new(None);

fn remember(e: Emitted, halves: Vec<MvHalf>, sg: u32) -> Emitted {
    if let Ok(mut m) = RECIPES.lock() {
        m.get_or_insert_with(Default::default).insert(e.name.clone(), (halves, sg));
    }
    e
}

/// The matvec module `name` (a [`matvec_ro`], [`matvec_pre_q_opt`], [`matvec_experts_q_opt`] or [`matvec_pair`] emitted before)
/// over `rows` inputs in one dispatch (the MTP's verification): each workgroup runs the module's body once per row, its own
/// bindings for each (row `r`'s at `r ·` the module's), the same group; each row's sums as the module's to the bit, the
/// weights a row after the first reads from the caches (not read non-temporally). `None` if `name` is not such a module or
/// the bindings pass `max_bindings`.
/// `share`: the forms whose weights are read once for the rows, bits: 1 plain, 2 a split of K, 4 clusters or an epilogue (mix,
/// glu, act); the others run their body once a row.
pub fn matvec_rows(name: &str, rows: u32, max_bindings: u32, share: u32) -> Option<Emitted> {
    let (halves, sg) = RECIPES.lock().ok()?.as_ref()?.get(name)?.clone();
    let cached = |h: MvHalf| match h {
        MvHalf::Ro { kdim, n, out, rows, ro, groups } => MvHalf::Ro { kdim, n, out, rows, ro: ro & 1, groups },
        MvHalf::Q { kdim, n, out, rows, pre, ro, q8, ex, opt, groups } => MvHalf::Q { kdim, n, out, rows, pre, ro: ro & 1, q8, ex, opt, groups },
        pf => pf,
    };
    let halves: Vec<MvHalf> = halves.into_iter().map(cached).collect();
    let emit = |k: &mut Kernel, h: MvHalf, b0: u32, g: Word| -> (String, u32) {
        match h {
            MvHalf::Ro { kdim, n, out, rows, ro, .. } => matvec_ro_emit(k, b0, Some(g), kdim, n, out, sg, rows, ro),
            MvHalf::Q { kdim, n, out, rows, pre, ro, q8, ex, opt, .. } => matvec_q_emit(k, b0, Some(g), kdim, n, out, sg, rows, pre, ro, q8, ex, opt),
            MvHalf::Pf { nvec, groups, unroll } => prefetch_emit(k, b0, g, nvec, groups, unroll),
        }
    };
    let binds: Vec<u32> = halves
        .iter()
        .map(|&h| {
            let mut probe = Kernel::new(rows_per_group(sg) * sg, sg);
            let g0 = probe.flat_group();
            emit(&mut probe, h, 0, g0).1
        })
        .collect();
    let per_row: u32 = binds.iter().sum();
    if per_row * rows > max_bindings {
        return None;
    }
    let mut k = Kernel::new(rows_per_group(sg) * sg, sg);
    let group = k.flat_group();
    let base = name.strip_suffix(&format!("_sg{sg}")).unwrap_or(name).to_string();
    // A Q4_0 matvec on a plain or hc_act input: its weights read once for the rows (`MvOpt::inputs`); the others once a row.
    let shared = |h: MvHalf| match h {
        MvHalf::Q { kdim, n, out, rows: rr, pre, ro, q8, ex: None, opt, groups }
            if matches!(pre, Pre::Plain | Pre::HcAct { .. })
                && matches!(q8, 3..=5)
                && !opt.xsh
                && crate::spv::q4_dot() != 3
                && share & if opt.ksplit > 1 { 2 } else if opt.cl > 1 || opt.mix.is_some() || opt.glu.is_some() || opt.act.is_some() { 4 } else { 1 } != 0 =>
        {
            Some(MvHalf::Q { kdim, n, out, rows: rr, pre, ro, q8, ex: None, opt: MvOpt { inputs: rows, istride: per_row, ..opt }, groups })
        }
        _ => None,
    };
    let rows_of = |k: &mut Kernel, h: MvHalf, b0: u32, g: Word| match shared(h) {
        Some(m) => {
            emit(k, m, b0, g);
        }
        _ => {
            for r in 0..rows {
                emit(k, h, r * per_row + b0, g);
            }
        }
    };
    match halves.as_slice() {
        [h] => rows_of(&mut k, *h, 0, group),
        [a, b] => {
            let ga = k.u(a.groups());
            let in_a = k.ult(group, ga);
            let (a, b, ba) = (*a, *b, binds[0]);
            k.if_else(
                in_a,
                |k| rows_of(k, a, 0, group),
                |k| {
                    let gb = k.isub(group, ga);
                    rows_of(k, b, ba, gb);
                },
            );
        }
        _ => return None,
    }
    Some(done(format!("rows{rows}_{base}"), k, per_row * rows))
}

/// The body of [`matvec_ro`] into `k`: its bindings from `b0`, its group `group_in` (the workgroup's when `None`); returns
/// its name and bindings (a half of [`matvec_pair`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn matvec_ro_emit(k: &mut Kernel, b0: u32, group_in: Option<Word>, kdim: u32, n: u32, out: Out, sg: u32, rows: u32, ro: u32) -> (String, u32) {
    assert!(kdim.is_multiple_of(8), "K = {kdim} is not a multiple of 8");
    let g = rows_per_group(sg);
    let w = k.buffer(b0 + 0, Elem::UVec4);
    let x = k.buffer(b0 + 1, Elem::UVec4);
    let y = k.buffer(b0 + 2, if out == Out::F32 { Elem::F32 } else { Elem::U16 });
    if ro & 1 != 0 {
        k.readonly(w);
        k.readonly(x);
    }
    if ro & 2 != 0 {
        k.nontemporal(w);
    }
    let group = match group_in {
        Some(g) => g,
        None => k.flat_group(),
    };
    let sgid = k.subgroup_id();
    let gc = k.u(g);
    let base = k.imul(group, gc);
    let slot = k.iadd(base, sgid);
    let rc = k.u(rows);
    let row0 = k.imul(slot, rc);
    let nn = k.u(n);
    let inside = k.ult(row0, nn);
    k.if_(inside, |k| {
        let chunks = k.u(kdim / 8);
        let last = k.u(n - 1);
        // Rows past the end read the last row and are not written.
        let bases: Vec<_> = (0..rows)
            .map(|r| {
                let rr = k.u(r);
                let row = k.iadd(row0, rr);
                let lt = k.ult(row, nn);
                let row = k.select_u(lt, row, last);
                k.imul(row, chunks)
            })
            .collect();
        let lane = k.lane();
        let step = k.u(sg);
        let zero = k.f(0.0);
        let accs: Vec<_> = (0..rows).map(|_| k.var_f32(zero)).collect();
        k.for_(lane, chunks, step, |k, c| {
            let xv = k.ld(x, c);
            let xs: Vec<_> = (0..4)
                .map(|i| {
                    let xx = k.comp(xv, i);
                    (k.lo_f(xx), k.hi_f(xx))
                })
                .collect();
            for r in 0..rows as usize {
                let at = k.iadd(bases[r], c);
                let wv = k.ld(w, at);
                let mut a = k.get(accs[r]);
                for (i, &(xl, xh)) in xs.iter().enumerate() {
                    let ww = k.comp(wv, i as u32);
                    let wl = k.lo_f(ww);
                    a = k.fma(wl, xl, a);
                    let wh = k.hi_f(ww);
                    a = k.fma(wh, xh, a);
                }
                k.set(accs[r], a);
            }
        });
        let zero_u = k.u(0);
        let first = k.ieq(lane, zero_u);
        for r in 0..rows {
            let a = k.get(accs[r as usize]);
            let sum = k.sg_fadd(a);
            let rr = k.u(r);
            let row = k.iadd(row0, rr);
            let in_n = k.ult(row, nn);
            let write = k.land(first, in_n);
            k.if_(write, |k| match out {
                Out::F32 => k.st(y, row, sum),
                Out::Bf16 => {
                    let b = k.f_to_half(sum);
                    k.st(y, row, b);
                }
                Out::Residual => {
                    let r = k.round_half(sum);
                    let old = k.ld(y, row);
                    let of = k.half_to_f(old);
                    let s = k.fadd(of, r);
                    let b = k.f_to_half(s);
                    k.st(y, row, b);
                }
            });
        }
    });
    let tag = match out {
        Out::Bf16 => "bf16",
        Out::F32 => "f32",
        Out::Residual => "res",
    };
    (format!("matvec_{kdim}x{n}_{tag}_r{rows}{}", match ro { 0 => "", 1 => "_ro", 2 => "_nt", _ => "_ront" }), 3)
}

/// What a fused matvec computes from its input before the product.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pre {
    /// `x` as it is (the q8 matvec has no plain kernel of its own).
    Plain,
    /// RMSNorm of `x` with the weights bound at 3: each group computes `inv`
    /// over the whole vector, then `x̂ = bf16((x·inv)·(1 + w))` (`plus_one`) or
    /// `·w`, as the norm kernel writes it.
    Norm { eps: f32, plus_one: bool },
    /// LFM3's sandwich norm folded into the next projection's norm: `x` the residual, `a` the sublayer's output (`uvec4`) at 4,
    /// its post norm's weights (`uvec4`) at 5, the new residual (16-bit) written at 6 by group 0; each group computes
    /// `x' = h(x + h(rms(a)·w_post))` (kept in workgroup memory), then `x̂ = h(rms(x')·w)` with `w` at 3 as [`Pre::Norm`].
    NormAdd { eps: f32, plus_one: bool },
    /// `h = bf16(g·σ(g)·u)` from `[gate (k) | up (k)]` bound as `x`.
    SwiGlu,
    /// `h = bf16(bf16(gelu(g)) · u)` (GeLU, tanh form) from `[gate (k) | up (k)]` bound as `x`.
    GeluMul,
    /// The same with the up apart: `x` the gate, `u` (`k` bf16) bound at 3.
    GeluMulSep,
    /// The gated RMSNorm of the DeltaNet output: `x` the f32 output of the
    /// recurrence (`[nv][dv]`, bound as `uvec4` of f32 bits), the norm weight
    /// (`[dv]` bf16) bound at 3, the f32 projection (`z` at `z_at`) at 4;
    /// `x̂ = bf16(((x·inv)·w)·silu(z))`, `inv` per head over `dv`; `sig`: the gate `σ(z)` (Qwen4, `dn_gated_norm`'s `_sig`).
    GatedNorm { eps: f32, v_dim: u32, z_at: u32, sig: bool },
    /// Qwen4's `hc_act` on `x` (the mixer's `dn`, 16-bit): `x̂ = h(silu(x / hc))`.
    HcAct { hc: u32 },
}

/// [`matvec`] with its input computed on the fly (`Pre`): the norm before a
/// projection, the SwiGLU before `down`, one dispatch and one barrier less.
/// Bindings `W, x (uvec4), y` and, for `Norm`, `norm_w (uvec4)`.
pub fn matvec_pre(kdim: u32, n: u32, out: Out, sg: u32, rows: u32, pre: Pre) -> Emitted {
    matvec_pre_ro(kdim, n, out, sg, rows, pre, 0)
}

/// [`matvec_pre`] with the hints of [`matvec_ro`] on the weights.
pub fn matvec_pre_ro(kdim: u32, n: u32, out: Out, sg: u32, rows: u32, pre: Pre, ro: u32) -> Emitted {
    matvec_pre_q(kdim, n, out, sg, rows, pre, ro, 0)
}

/// [`matvec_pre_ro`] with `q8`: `W` is `[n][k]` offset-binary int8 (`q + 128`, two `u32` per eight weights) at binding 0 and its
/// scales (`f16`, one per 32 weights of a row, `[n][k/32]`) at the binding after the others. `q8 = 3` is Q4_0: `W` is `[n][k/2]`
/// bytes, a block of 32 weights in one `uvec4` (two's complement nibbles, byte `b` of word `i` holding weight `8i + b` low and
/// `8i + 4 + b` high: `quantize_q4` in `gemma.rs`), the f16 scales as in mode 1. Modes 4 and 5 read the same Q4_0 and differ in
/// how a nibble becomes an f32: 3 `u2f` (then `− 8·Σx` per block), 4 `n | 0x4B000000` read as f32 minus `2^23 + 8`, 5 two
/// nibbles at a time as f16 (`| 0x64006400`, minus 1032 in packed f16) widened.
#[allow(clippy::too_many_arguments)]
pub fn matvec_pre_q(kdim: u32, n: u32, out: Out, sg: u32, rows: u32, pre: Pre, ro: u32, q8: u32) -> Emitted {
    matvec_q_impl(kdim, n, out, sg, rows, pre, ro, q8, None, MvOpt::default())
}

/// The layout options of the decode's quantised matvec (Qwen4's mixers of the streams; `q4.*` tuning keys). The default is
/// the kernel as it was.
/// - `cl`: clusters of `sg / cl` lanes per subgroup, each on its own `rows` rows, K strided over the cluster and summed by a
///   clustered reduction (short rows: `up`'s K = 256 is 8 `uvec4` of Q4_0, a quarter of a subgroup of 32);
/// - `ksplit`: subgroups sharing a slot's rows, each over an interleaved part of K, their sums added in workgroup memory in
///   order of the parts (more workgroups for few long rows: `[down; inject]`, 260 rows of K = 8192);
/// - `mix`: `(hc, h)`, Qwen4's `hc_mix` in the epilogue: `rows = hc` rows `i, h + i, …` a slot (`n = hc·h`), the sums rounded
///   to 16 bits as `up` is stored, `xn[i] = Σ_s σ(up_s)·hn_s / hc` written at `y` (`h` values), `up` not written; `hn` (16-bit
///   `[hc][h]`) at the binding after the scales. Groups [`matvec_groups_opt`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct MvOpt {
    pub cl: u32,
    pub ksplit: u32,
    pub mix: Option<(u32, u32)>,
    /// Iterations of K a pass of a lane, their loads issued first (0, 1: the loop as it was; the same sums).
    pub unroll: u32,
    /// `(hc, lowrank)`: Qwen4's `hc_act` in the epilogue of `[down; inject]` (`Out::Bf16`): the rows below `lowrank` also
    /// write `u = h(silu(dn / hc))` at the binding after the scales.
    pub act: Option<(u32, u32)>,
    /// With `ksplit`: the sums of the kernel without it, to the bit (each block's product and scale through workgroup memory,
    /// each lane's chain then made in order; K a multiple of `32 · sg`).
    pub exact: bool,
    /// `half`: the SwiGLU in the epilogue of a `[gate (half); up (half)]` projection (`rows = 2`: a slot's rows `j` and
    /// `half + j`), `h[j] = h(g·σ(g)·u)` from the sums stored to 16 bits (`swiglu`'s, `swiglu_slots`' arithmetic) written at
    /// `y` (`half` values a slot of the experts), the gate and up not written.
    pub glu: Option<u32>,
    /// `Pre::HcAct` computed once a workgroup into workgroup memory (K values), then read from there.
    pub xsh: bool,
    /// Inputs sharing the weights (0, 1: one), input `t`'s bindings at `t · istride` (only the first's weights read).
    pub inputs: u32,
    pub istride: u32,
}

impl MvOpt {
    pub fn tag(&self) -> String {
        let mut t = String::new();
        if self.cl > 1 {
            t += &format!("_c{}", self.cl);
        }
        if self.ksplit > 1 {
            t += &format!("_s{}", self.ksplit);
        }
        if let Some((hc, _)) = self.mix {
            t += &format!("_mix{hc}");
        }
        if self.unroll > 1 {
            t += &format!("_u{}", self.unroll);
        }
        if self.exact {
            t += "_x";
        }
        if let Some((hc, _)) = self.act {
            t += &format!("_act{hc}");
        }
        if self.glu.is_some() {
            t += "_glu";
        }
        if self.xsh {
            t += "_xsh";
        }
        if self.inputs > 1 {
            t += &format!("_in{}b{}", self.inputs, self.istride);
        }
        t
    }
    /// Row slots of a workgroup.
    pub fn slots(&self, sg: u32) -> u32 {
        (rows_per_group(sg) / self.ksplit.max(1)).max(1) * self.cl.max(1)
    }
}

/// [`matvec_pre_q`] with [`MvOpt`].
#[allow(clippy::too_many_arguments)]
pub fn matvec_pre_q_opt(kdim: u32, n: u32, out: Out, sg: u32, rows: u32, pre: Pre, ro: u32, q8: u32, opt: MvOpt) -> Emitted {
    matvec_q_impl(kdim, n, out, sg, rows, pre, ro, q8, None, opt)
}

/// The groups of [`matvec_pre_q_opt`].
pub fn matvec_groups_opt(n: u32, sg: u32, rows: u32, opt: MvOpt) -> u32 {
    match opt.mix {
        Some((hc, h)) => {
            assert_eq!((rows, n), (hc, hc * h), "mix: hc rows a slot");
            h.div_ceil(opt.slots(sg))
        }
        None if opt.glu.is_some() => {
            assert_eq!((rows, n), (2, 2 * opt.glu.unwrap_or(0)), "glu: 2 rows a slot, n = 2·half");
            (n / 2).div_ceil(opt.slots(sg))
        }
        None => n.div_ceil(opt.slots(sg) * rows),
    }
}

/// The expert block's projections (Gemma 4 26B-A4B, Qwen3.5/3.6-35B-A3B: `Pre::SwiGlu` before `down`): [`matvec_pre_q`] over the `top_k` experts each row chose, the weights
/// the `[experts · n][k]` stack (an expert's rows from `route[row][slot] · n`), the input of slot `s` of row `r` at
/// `r · sxr + s · sxs` (values; `sxs` 0: every slot reads the row's), the output at `(r · top_k + s) · n`. `route` (one more
/// binding after the scales) is `[rows][2 · top_k]` words, the experts then their weights. Groups
/// `rows · top_k ·` [`matvec_groups`]`(n)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Experts {
    pub top_k: u32,
    pub sxs: u32,
    pub sxr: u32,
    /// The prefill's grouped form `(experts, stride)`: a group per expert and rows, its weights applied to every (row, slot)
    /// pair of its list (`moe_kernels::gather`), each expert read once a block; the binding is the lists, the groups `experts ·`
    /// [`matvec_groups`]`(n)`.
    pub grouped: Option<(u32, u32)>,
}

/// [`matvec_experts_q`] with [`MvOpt`] (`cl`, `unroll`); groups `rows · top_k ·` [`matvec_groups_opt`]`(n)`.
#[allow(clippy::too_many_arguments)]
pub fn matvec_experts_q_opt(kdim: u32, n: u32, out: Out, sg: u32, rows: u32, pre: Pre, ro: u32, q8: u32, ex: Experts, opt: MvOpt) -> Emitted {
    assert!(q8 != 0 && matches!(pre, Pre::Plain | Pre::GeluMul | Pre::SwiGlu) && ex.sxs.is_multiple_of(8) && ex.sxr.is_multiple_of(8), "experts: quantised weights, a plain, GeLU·up or SwiGLU input on 8-aligned rows");
    matvec_q_impl(kdim, n, out, sg, rows, pre, ro, q8, Some(ex), opt)
}

#[allow(clippy::too_many_arguments)]
pub fn matvec_experts_q(kdim: u32, n: u32, out: Out, sg: u32, rows: u32, pre: Pre, ro: u32, q8: u32, ex: Experts) -> Emitted {
    assert!(q8 != 0 && matches!(pre, Pre::Plain | Pre::GeluMul | Pre::SwiGlu) && ex.sxs.is_multiple_of(8) && ex.sxr.is_multiple_of(8), "experts: quantised weights, a plain, GeLU·up or SwiGLU input on 8-aligned rows");
    matvec_q_impl(kdim, n, out, sg, rows, pre, ro, q8, Some(ex), MvOpt::default())
}

#[allow(clippy::too_many_arguments)]
fn matvec_q_impl(kdim: u32, n: u32, out: Out, sg: u32, rows: u32, pre: Pre, ro: u32, q8: u32, ex: Option<Experts>, opt: MvOpt) -> Emitted {
    let mut k = Kernel::new(rows_per_group(sg) * sg, sg);
    let (name, bindings) = matvec_q_emit(&mut k, 0, None, kdim, n, out, sg, rows, pre, ro, q8, ex, opt);
    remember(done(name, k, bindings), vec![MvHalf::Q { kdim, n, out, rows, pre, ro, q8, ex, opt, groups: 0 }], sg)
}

/// The body of [`matvec_q_impl`] into `k`: its bindings from `b0`, its group `group_in`; returns its name and bindings.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matvec_q_emit(k: &mut Kernel, b0: u32, group_in: Option<Word>, kdim: u32, n: u32, out: Out, sg: u32, rows: u32, pre: Pre, ro: u32, q8: u32, ex: Option<Experts>, opt: MvOpt) -> (String, u32) {
    assert!(kdim.is_multiple_of(8), "K = {kdim} is not a multiple of 8");
    let (cl, split) = (opt.cl.max(1), opt.ksplit.max(1));
    assert!(
        opt == MvOpt::default()
            || (matches!(q8, 3..=5) && (cl == 1 || split == 1) && sg.is_multiple_of(cl) && rows_per_group(sg).is_multiple_of(split) && ex.is_none_or(|e| e.grouped.is_none() && (split == 1 || opt.exact) && opt.mix.is_none())),
        "MvOpt: Q4_0, clusters or a split of K; the experts' decode form, without mix (a split only exact)"
    );
    // Lanes on a slot's rows.
    let lpr = sg / cl;
    assert!(!opt.exact || (split > 1 && cl == 1 && opt.unroll <= 1 && matches!(q8, 3..=5) && (kdim / 32).is_multiple_of(sg)), "exact: a split of K, whole iterations of every lane");
    assert!(q8 == 0 || kdim.is_multiple_of(32), "q8/q4: K = {kdim} is not a multiple of 32");
    let g = rows_per_group(sg);
    let wg = g * sg;
    let w = k.buffer(b0 + 0, Elem::UVec4);
    let x = k.buffer(b0 + 1, Elem::UVec4);
    let y = k.buffer(b0 + 2, if out == Out::F32 { Elem::F32 } else { Elem::U16 });
    // `inputs`: the same weights over several inputs (the MTP's verification rows), input `t`'s bindings at `t · istride`,
    // only the first's weights and scales read; each input's sums those of the kernel on it alone.
    let nin = opt.inputs.max(1);
    assert!(nin == 1 || (ex.is_none() && matches!(pre, Pre::Plain | Pre::HcAct { .. }) && !opt.xsh && matches!(q8, 3..=5) && opt.istride > 0), "inputs: Q4_0, a plain or hc_act input, not the experts");
    let x_in: Vec<Buf> = (0..nin).map(|t| if t == 0 { x } else { k.buffer(b0 + t * opt.istride + 1, Elem::UVec4) }).collect();
    let y_in: Vec<Buf> = (0..nin).map(|t| if t == 0 { y } else { k.buffer(b0 + t * opt.istride + 2, if out == Out::F32 { Elem::F32 } else { Elem::U16 }) }).collect();
    if ro & 1 != 0 {
        k.readonly(w);
    }
    if ro & 2 != 0 {
        k.nontemporal(w);
    }
    let nw = if matches!(pre, Pre::Norm { .. } | Pre::NormAdd { .. } | Pre::GatedNorm { .. } | Pre::GeluMulSep) { Some(k.buffer(b0 + 3, Elem::UVec4)) } else { None };
    let zp = if matches!(pre, Pre::GatedNorm { .. }) { Some(k.buffer(b0 + 4, Elem::UVec4)) } else { None };
    let na = if matches!(pre, Pre::NormAdd { .. }) { Some((k.buffer(b0 + 4, Elem::UVec4), k.buffer(b0 + 5, Elem::UVec4), k.buffer(b0 + 6, Elem::U16))) } else { None };
    let base_bindings = match pre {
        Pre::Norm { .. } => 4,
        Pre::NormAdd { .. } => 7,
        Pre::GatedNorm { .. } => 5,
        Pre::GeluMulSep => 4,
        Pre::SwiGlu | Pre::GeluMul | Pre::Plain | Pre::HcAct { .. } => 3,
    };
    let q4 = matches!(q8, 3..=5);
    // `q4.dot=3`: int8 dot products on a plain Q4_0 input (modes 3, 4).
    let dotq = crate::spv::q4_dot() == 3 && pre == Pre::Plain && matches!(q8, 3 | 4) && nin == 1;
    // Modes 1 and 3–5: f16 scales `[n][k/32]`; mode 2: f32 `[n][2]` (scale, Σq) of the row.
    let scales = match q8 {
        1 | 3..=5 => Some(k.buffer(b0 + base_bindings, Elem::U16)),
        2 => Some(k.buffer(b0 + base_bindings, Elem::F32)),
        _ => None,
    };
    // The route, or the experts' lists (grouped: `lists[e]` the pairs of expert `e`, then at `experts + e · stride` the pairs
    // `row · top_k + slot`).
    let route = ex.map(|_| k.buffer(b0 + base_bindings + 1, Elem::U32));
    // mix: the streams' `hn`.
    let hnb = opt.mix.map(|_| k.buffer(b0 + base_bindings + 1, Elem::U16));
    let hnb_in: Vec<Option<Buf>> = (0..nin).map(|t| if t == 0 { hnb } else { opt.mix.map(|_| k.buffer(b0 + t * opt.istride + base_bindings + 1, Elem::U16)) }).collect();
    // act: Qwen4's `u` (16-bit `[lowrank]`).
    let ub = opt.act.map(|_| k.buffer(b0 + base_bindings + 1, Elem::U16));
    let ub_in: Vec<Option<Buf>> = (0..nin).map(|t| if t == 0 { ub } else { opt.act.map(|_| k.buffer(b0 + t * opt.istride + base_bindings + 1, Elem::U16)) }).collect();
    let nblk = if q8 == 2 { 1 } else { kdim / 32 };
    // Weights per `uvec4`: 8 f16, 16 int8, 32 int4.
    let per_vec = match q8 {
        0 => 8,
        3..=5 => 32,
        _ => 16,
    };
    let chunks = k.u(kdim / 8);
    // The norm's `inv`, by the whole group, before the rows split.
    // LFM3: the new residual `x'` of the whole vector in workgroup memory, and the norm's `inv` over it.
    let xnew = if let (Pre::NormAdd { eps, plus_one }, Some((av, pw, xr))) = (pre, na) {
        let scratch = k.shared(k.subgroups() + 1, true);
        let xs_sh = k.shared(kdim, true);
        let lid = k.local_id();
        let step = k.u(wg);
        let zero = k.f(0.0);
        let acc = k.var_f32(zero);
        k.for_(lid, chunks, step, |k, c| {
            let v = k.ld(av, c);
            let mut a = k.get(acc);
            for i in 0..4 {
                let vv = k.comp(v, i);
                let lo = k.lo_f(vv);
                a = k.fma(lo, lo, a);
                let hi = k.hi_f(vv);
                a = k.fma(hi, hi, a);
            }
            k.set(acc, a);
        });
        let a = k.get(acc);
        let ss = k.wg_reduce(a, scratch, false);
        let inv_d = k.f(1.0 / kdim as f32);
        let e = k.f(eps);
        let m = k.fmul(ss, inv_d);
        let m = k.fadd(m, e);
        let r = k.sqrt(m);
        let one = k.f(1.0);
        let inv_a = k.fdiv(one, r);
        let g0 = k.flat_group();
        let zero_u = k.u(0);
        let writer = k.ieq(g0, zero_u);
        let acc2 = k.var_f32(zero);
        k.for_(lid, chunks, step, |k, c| {
            let xv = k.ld(x, c);
            let v = k.ld(av, c);
            let wv = k.ld(pw, c);
            let eight = k.u(8);
            let e0 = k.imul(c, eight);
            let mut s2 = k.get(acc2);
            for i in 0..4u32 {
                let xx = k.comp(xv, i);
                let vv = k.comp(v, i);
                let ww = k.comp(wv, i);
                for (h, (xf, (af, wf))) in [(k.lo_f(xx), (k.lo_f(vv), k.lo_f(ww))), (k.hi_f(xx), (k.hi_f(vv), k.hi_f(ww)))].into_iter().enumerate() {
                    let wf = if plus_one {
                        let one = k.f(1.0);
                        k.fadd(wf, one)
                    } else {
                        wf
                    };
                    let nrm = k.fmul(af, inv_a);
                    let o = k.fmul(nrm, wf);
                    let o = k.round_half(o);
                    let sum = k.fadd(xf, o);
                    let xn_ = k.round_half(sum);
                    s2 = k.fma(xn_, xn_, s2);
                    let jc = k.u(2 * i + h as u32);
                    let at = k.iadd(e0, jc);
                    k.sst(xs_sh, at, xn_);
                    k.if_(writer, |k| {
                        let b = k.f_to_half(xn_);
                        k.st(xr, at, b);
                    });
                }
            }
            k.set(acc2, s2);
        });
        let a2 = k.get(acc2);
        let ss2 = k.wg_reduce(a2, scratch, false);
        let m2 = k.fmul(ss2, inv_d);
        let m2 = k.fadd(m2, e);
        let r2 = k.sqrt(m2);
        let inv2 = k.fdiv(one, r2);
        k.barrier();
        Some((xs_sh, inv2))
    } else {
        None
    };
    let inv = if let Pre::Norm { eps, .. } = pre {
        let scratch = k.shared(k.subgroups() + 1, true);
        let lid = k.local_id();
        let step = k.u(wg);
        let zero = k.f(0.0);
        let acc = k.var_f32(zero);
        k.for_(lid, chunks, step, |k, c| {
            let xv = k.ld(x, c);
            let mut a = k.get(acc);
            for i in 0..4 {
                let xx = k.comp(xv, i);
                let lo = k.lo_f(xx);
                a = k.fma(lo, lo, a);
                let hi = k.hi_f(xx);
                a = k.fma(hi, hi, a);
            }
            k.set(acc, a);
        });
        let a = k.get(acc);
        let ss = k.wg_reduce(a, scratch, false);
        let inv_d = k.f(1.0 / kdim as f32);
        let e = k.f(eps);
        let m = k.fmul(ss, inv_d);
        let m = k.fadd(m, e);
        let r = k.sqrt(m);
        let one = k.f(1.0);
        Some(k.fdiv(one, r))
    } else {
        None
    };
    // The gated norm's `inv` of every head, in workgroup memory: invocation `t`
    // sums the squares of element `t` of each head (the group is `dv` wide),
    // the subgroups reduce, slot 0 of each head folds the partials.
    let head_inv = if let Pre::GatedNorm { eps, v_dim, .. } = pre {
        assert_eq!(v_dim, wg, "the group is one value head wide");
        let nh = kdim / v_dim;
        let subs = k.subgroups();
        let part = k.shared(subs * nh, true);
        let invs = k.shared(nh, true);
        let lid = k.local_id();
        let sgid = k.subgroup_id();
        let lane = k.lane();
        let zero_u = k.u(0);
        let first_lane = k.ieq(lane, zero_u);
        for hh in 0..nh {
            // Element `hh·dv + t` of the recurrence's output: four f32 per
            // `uvec4`, or eight bf16 with the `bf16` feature.
            let e = k.u(hh * v_dim);
            let e = k.iadd(e, lid);
            let per = k.u(if crate::spv::ACT_BF16 { 8 } else { 4 });
            let q4 = k.udiv(e, per);
            let lane4 = k.umod(e, per);
            let lane4 = if crate::spv::ACT_BF16 {
                let one = k.u(1);
                k.shr(lane4, one)
            } else {
                lane4
            };
            let v4 = k.ld(x, q4);
            let c0 = k.comp(v4, 0);
            let c1 = k.comp(v4, 1);
            let c2 = k.comp(v4, 2);
            let c3 = k.comp(v4, 3);
            let one = k.u(1);
            let two = k.u(2);
            let is1 = k.ieq(lane4, one);
            let is2 = k.ieq(lane4, two);
            let three = k.u(3);
            let is3 = k.ieq(lane4, three);
            let b = k.select_u(is1, c1, c0);
            let b = k.select_u(is2, c2, b);
            let b = k.select_u(is3, c3, b);
            let xv = if crate::spv::ACT_BF16 {
                let odd = k.and(e, one);
                let is_hi = k.ieq(odd, one);
                let lo = k.lo_f(b);
                let hi = k.hi_f(b);
                k.select_f(is_hi, hi, lo)
            } else {
                k.bits_to_f(b)
            };
            let x2 = k.fmul(xv, xv);
            let r = k.sg_fadd(x2);
            let slot = k.u(hh * subs);
            let slot = k.iadd(slot, sgid);
            k.if_(first_lane, |k| k.sst(part, slot, r));
        }
        k.barrier();
        let nhc = k.u(nh);
        let is_head = k.ult(lid, nhc);
        k.if_(is_head, |k| {
            let subsc = k.u(subs);
            let b = k.imul(lid, subsc);
            let mut acc = k.f(0.0);
            for q in 0..subs {
                let qc = k.u(q);
                let at = k.iadd(b, qc);
                let p = k.sld(part, at);
                acc = k.fadd(acc, p);
            }
            let inv_d = k.f(1.0 / v_dim as f32);
            let e = k.f(eps);
            let m = k.fmul(acc, inv_d);
            let m = k.fadd(m, e);
            let r = k.sqrt(m);
            let one = k.f(1.0);
            let inv = k.fdiv(one, r);
            k.sst(invs, lid, inv);
        });
        k.barrier();
        Some(invs)
    } else {
        None
    };
    // xsh: the input's `hc_act` once a workgroup, into workgroup memory.
    let xsh = if let (true, Pre::HcAct { hc }) = (opt.xsh, pre) {
        assert!(ex.is_none(), "xsh: not the experts");
        let sh = k.shared(kdim, true);
        let lid = k.local_id();
        let step = k.u(wg);
        k.for_(lid, chunks, step, |k, c| {
            let xv = k.ld(x, c);
            let inv = k.f(1.0 / hc as f32);
            let eight = k.u(8);
            let e0 = k.imul(c, eight);
            for i in 0..4u32 {
                let xx = k.comp(xv, i);
                for (h, d) in [k.lo_f(xx), k.hi_f(xx)].into_iter().enumerate() {
                    let d = k.fmul(d, inv);
                    let sg_ = k.sigmoid(d);
                    let o = k.fmul(d, sg_);
                    let o = k.round_half(o);
                    let jc = k.u(2 * i + h as u32);
                    let at = k.iadd(e0, jc);
                    k.sst(sh, at, o);
                }
            }
        });
        k.barrier();
        Some(sh)
    } else {
        assert!(!opt.xsh, "xsh: Pre::HcAct only");
        None
    };
    let group = match group_in {
        Some(g) => g,
        None => k.flat_group(),
    };
    // Experts: the group's slot and row, its expert from the route, the offsets of its rows, input and output.
    let (group, ex_at, grouped) = match (ex, route) {
        (Some(e), Some(lists)) if e.grouped.is_some() => {
            // Grouped: the group's expert and rows; the pairs that chose it, read in the loop below.
            let (experts, stride) = e.grouped.expect("grouped");
            let gps = k.u(n.div_ceil(g * rows));
            let gi = k.umod(group, gps);
            let expert = k.udiv(group, gps);
            let nc = k.u(n);
            let w_row = k.imul(expert, nc);
            let count = k.ld(lists, expert);
            let ec = k.u(experts);
            let sc = k.u(stride);
            let lb = k.imul(expert, sc);
            let lb = k.iadd(ec, lb);
            let _ = experts;
            (gi, None, Some((e, lists, w_row, count, lb)))
        }
        (Some(e), Some(rt)) => {
            let gps = k.u(n.div_ceil(opt.slots(sg) * rows));
            let gi = k.umod(group, gps);
            let sm = k.udiv(group, gps);
            let kk = k.u(e.top_k);
            let slot_s = k.umod(sm, kk);
            let row_m = k.udiv(sm, kk);
            let two_k = k.u(2 * e.top_k);
            let ra = k.imul(row_m, two_k);
            let ra = k.iadd(ra, slot_s);
            let expert = k.ld(rt, ra);
            let nc = k.u(n);
            let w_row = k.imul(expert, nc);
            let sxr = k.u(e.sxr / 8);
            let sxs = k.u(e.sxs / 8);
            let xo = k.imul(row_m, sxr);
            let xs_ = k.imul(slot_s, sxs);
            let x_off = k.iadd(xo, xs_);
            let rk_ = k.imul(row_m, kk);
            let y_slot = k.iadd(rk_, slot_s);
            let nyc = k.u(opt.glu.unwrap_or(n));
            let y_off = k.imul(y_slot, nyc);
            (gi, Some((w_row, x_off, y_off)), None)
        }
        _ => (group, None, None),
    };
    // The expert's rows in the stack: the route's (per group) or the grouped expert's.
    let w_row_of = ex_at.map(|(w, _, _)| w).or(grouped.map(|(_, _, w, _, _)| w));
    let sgid = k.subgroup_id();
    // ksplit: subgroup `sgid` takes slot `sgid / split` of the group, part `sgid % split` of K; clusters: slot `s`'s cluster
    // `c` takes slot `s · cl + c`.
    let (sl, kpart) = if split > 1 {
        let spc = k.u(split);
        (k.udiv(sgid, spc), Some(k.umod(sgid, spc)))
    } else {
        (sgid, None)
    };
    let gc = k.u(g / split);
    let base = k.imul(group, gc);
    let slot = k.iadd(base, sl);
    let slot = if cl > 1 {
        let lane0 = k.lane();
        let lc = k.u(lpr);
        let cluster = k.udiv(lane0, lc);
        let clc = k.u(cl);
        let s2 = k.imul(slot, clc);
        k.iadd(s2, cluster)
    } else {
        slot
    };
    let rc = k.u(rows);
    // mix: the slot's rows `slot + r·h`.
    let (row0, rstep) = match (opt.mix, opt.glu) {
        (Some((_, h)), _) => (slot, h),
        (None, Some(half)) => {
            assert_eq!((rows, n), (2, 2 * half), "glu: 2 rows a slot, n = 2·half");
            (slot, half)
        }
        (None, None) => (k.imul(slot, rc), 1),
    };
    let nn = k.u(n);
    let inside = k.ult(row0, nn);
    let mix_inside = opt.mix.map(|(_, h)| {
        let hcn = k.u(h);
        k.ult(slot, hcn)
    });
    // The rows' work for one input: once, or (grouped) for each pair that chose the group's expert.
    let body = |k: &mut Kernel, ex_at: Option<(rspirv::spirv::Word, rspirv::spirv::Word, rspirv::spirv::Word)>| {
        // ksplit: every invocation reaches the barrier of the sums (the rows clamped, the stores checked).
        let gate = |k: &mut Kernel, f: &mut dyn FnMut(&mut Kernel)| if split > 1 { f(k) } else { k.if_(inside, |k| f(k)) };
        gate(k, &mut |k: &mut Kernel| {
            let last = k.u(n - 1);
            let bases: Vec<_> = (0..rows)
                .map(|r| {
                    let rr = k.u(r * rstep);
                    let row = k.iadd(row0, rr);
                    let lt = k.ult(row, nn);
                    let row = k.select_u(lt, row, last);
                    let row = match w_row_of {
                        Some(w_row) => k.iadd(row, w_row),
                        None => row,
                    };
                    let cv = k.u(kdim / per_vec);
                    k.imul(row, cv)
                })
                .collect();
            let last_row_c = last;
            let sbases: Vec<_> = (0..rows)
                .map(|r| {
                    let rr = k.u(r * rstep);
                    let row = k.iadd(row0, rr);
                    let lt = k.ult(row, nn);
                    let row = k.select_u(lt, row, last);
                    let row = match w_row_of {
                        Some(w_row) => k.iadd(row, w_row),
                        None => row,
                    };
                    let nb = k.u(nblk);
                    k.imul(row, nb)
                })
                .collect();
            let lane = k.lane();
            // Clusters: a lane's place in its cluster; ksplit: the part's first chunk.
            let lane = if cl > 1 {
                let lc = k.u(lpr);
                k.umod(lane, lc)
            } else {
                lane
            };
            let start = match kpart {
                Some(kp) => {
                    let sgc = k.u(sg);
                    let o = k.imul(kp, sgc);
                    k.iadd(lane, o)
                }
                None => lane,
            };
            let zero = k.f(0.0);
            let accs_t: Vec<Vec<_>> = (0..nin).map(|_| (0..rows).map(|_| k.var_f32(zero)).collect()).collect();
            let accs = accs_t[0].clone();
            let accx = k.var_f32(zero);
            // exact: each block's `p` and scale in workgroup memory at `[slot][row][iteration][lane]`, the lane's chain of
            // `fma(scale, p, acc)` then made in the order of the iterations by every subgroup of the slot (the kernel's sums).
            let n_it = kdim / per_vec / sg;
            let xbuf_t: Vec<_> = (0..nin)
                .map(|_| {
                    if opt.exact {
                        let len = (g / split) * rows * n_it * sg;
                        Some((k.shared(len, true), k.shared(len, true)))
                    } else {
                        None
                    }
                })
                .collect();
            let xat = |k: &mut Kernel, r: u32, it: rspirv::spirv::Word| {
                let rb = k.u(rows);
                let sr = k.imul(sl, rb);
                let rr = k.u(r);
                let sr = k.iadd(sr, rr);
                let nit = k.u(n_it);
                let b = k.imul(sr, nit);
                let b = k.iadd(b, it);
                let sgc = k.u(sg);
                let b = k.imul(b, sgc);
                k.iadd(b, lane)
            };
            // q8: two chunks of eight weights (one `uvec4` of 16 bytes) per iteration of a lane; q4: four.
            let loop_chunks = k.u(kdim / per_vec);
            // unroll: `unroll` iterations a pass, their weights' and scales' loads first, the later ones masked past K (the same
            // sums in the same order).
            let unroll = opt.unroll.max(1);
            let ustep = k.u(lpr * split * unroll);
            k.for_(start, loop_chunks, ustep, |k, c0| {
              let pass: Vec<_> = (0..unroll)
                  .map(|u| {
                      let (c_iter, valid) = if u == 0 {
                          (c0, None)
                      } else {
                          let o = k.u(u * lpr * split);
                          let c = k.iadd(c0, o);
                          let v = k.ult(c, loop_chunks);
                          (k.select_u(v, c, c0), Some(v))
                      };
                      let (pw, ps): (Vec<_>, Vec<_>) = if unroll > 1 {
                          (0..rows as usize)
                              .map(|r| {
                                  let at = k.iadd(bases[r], c_iter);
                                  let wv = k.ld(w, at);
                                  let si = k.iadd(sbases[r], c_iter);
                                  let sv = k.ld(scales.expect("unroll: Q4_0"), si);
                                  (wv, sv)
                              })
                              .unzip()
                      } else {
                          (Vec::new(), Vec::new())
                      };
                      (c_iter, valid, pw, ps)
                  })
                  .collect();
              for (c_iter, valid, pw, ps) in pass {
              let subs = per_vec / 8;
              let mut xs_all_t: Vec<Vec<Vec<rspirv::spirv::Word>>> = Vec::new();
              for &x in &x_in {
              let mut xs_all: Vec<Vec<rspirv::spirv::Word>> = Vec::new();
              for sub in 0..subs {
                let c = if subs > 1 {
                    let nsub = k.u(subs);
                    let c2 = k.imul(c_iter, nsub);
                    let s1 = k.u(sub);
                    k.iadd(c2, s1)
                } else {
                    c_iter
                };
                // The eight input values of this chunk, computed.
                // The input chunk's index: past the slot's row of inputs for the experts.
                let cx = match ex_at {
                    Some((_, x_off, _)) => k.iadd(c, x_off),
                    None => c,
                };
                let xs: Vec<_> = match pre {
                    Pre::Plain => {
                        let xv = k.ld(x, cx);
                        let mut v = Vec::with_capacity(8);
                        for i in 0..4 {
                            let xx = k.comp(xv, i);
                            v.push(k.lo_f(xx));
                            v.push(k.hi_f(xx));
                        }
                        v
                    }
                    Pre::HcAct { .. } if xsh.is_some() => {
                        let sh = xsh.expect("xsh");
                        let eight = k.u(8);
                        let e0 = k.imul(cx, eight);
                        (0..8u32)
                            .map(|j| {
                                let jc = k.u(j);
                                let at = k.iadd(e0, jc);
                                k.sld(sh, at)
                            })
                            .collect()
                    }
                    Pre::HcAct { hc } => {
                        let xv = k.ld(x, cx);
                        let inv = k.f(1.0 / hc as f32);
                        let mut v = Vec::with_capacity(8);
                        for i in 0..4 {
                            let xx = k.comp(xv, i);
                            for d in [k.lo_f(xx), k.hi_f(xx)] {
                                let d = k.fmul(d, inv);
                                let sg_ = k.sigmoid(d);
                                let o = k.fmul(d, sg_);
                                v.push(k.round_half(o));
                            }
                        }
                        v
                    }
                    Pre::Norm { plus_one, .. } => {
                        let xv = k.ld(x, c);
                        let wv = k.ld(nw.unwrap(), c);
                        let inv = inv.unwrap();
                        let mut v = Vec::with_capacity(8);
                        for i in 0..4 {
                            let xx = k.comp(xv, i);
                            let ww = k.comp(wv, i);
                            for (xf, wf) in [(k.lo_f(xx), k.lo_f(ww)), (k.hi_f(xx), k.hi_f(ww))] {
                                let wf = if plus_one {
                                    let one = k.f(1.0);
                                    k.fadd(wf, one)
                                } else {
                                    wf
                                };
                                let nrm = k.fmul(xf, inv);
                                let o = k.fmul(nrm, wf);
                                v.push(k.round_half(o));
                            }
                        }
                        v
                    }
                    Pre::NormAdd { plus_one, .. } => {
                        let (xs_sh, inv) = xnew.unwrap();
                        let wv = k.ld(nw.unwrap(), c);
                        let eight = k.u(8);
                        let e0 = k.imul(c, eight);
                        let mut v = Vec::with_capacity(8);
                        for i in 0..4u32 {
                            let ww = k.comp(wv, i);
                            for (h, wf) in [k.lo_f(ww), k.hi_f(ww)].into_iter().enumerate() {
                                let wf = if plus_one {
                                    let one = k.f(1.0);
                                    k.fadd(wf, one)
                                } else {
                                    wf
                                };
                                let jc = k.u(2 * i + h as u32);
                                let at = k.iadd(e0, jc);
                                let xf = k.sld(xs_sh, at);
                                let nrm = k.fmul(xf, inv);
                                let o = k.fmul(nrm, wf);
                                v.push(k.round_half(o));
                            }
                        }
                        v
                    }
                    Pre::GatedNorm { v_dim, z_at, sig, .. } => {
                        // Chunk `c` = eight values of `x` and of `z`: two `uvec4` of
                        // f32 each, or one of bf16 with the `bf16` feature.
                        let (xa, xb, za, zb) = if crate::spv::ACT_BF16 {
                            let xa = k.ld(x, c);
                            let z8 = k.u(z_at / 8);
                            let zi = k.iadd(z8, c);
                            let za = k.ld(zp.unwrap(), zi);
                            (xa, xa, za, za)
                        } else {
                            let two = k.u(2);
                            let c2 = k.imul(c, two);
                            let one = k.u(1);
                            let c21 = k.iadd(c2, one);
                            let xa = k.ld(x, c2);
                            let xb = k.ld(x, c21);
                            let z4 = k.u(z_at / 4);
                            let za_i = k.iadd(z4, c2);
                            let zb_i = k.iadd(za_i, one);
                            let za = k.ld(zp.unwrap(), za_i);
                            let zb = k.ld(zp.unwrap(), zb_i);
                            (xa, xb, za, zb)
                        };
                        let eight = k.u(8);
                        let e0 = k.imul(c, eight);
                        let vdc = k.u(v_dim);
                        let hh = k.udiv(e0, vdc);
                        let inv = k.sld(head_inv.unwrap(), hh);
                        let per_head = k.u(v_dim / 8);
                        let wc = k.umod(c, per_head);
                        let wv = k.ld(nw.unwrap(), wc);
                        let mut v = Vec::with_capacity(8);
                        for i in 0..8u32 {
                            let (xf, zf) = if crate::spv::ACT_BF16 {
                                let xw = k.comp(xa, i / 2);
                                let zw = k.comp(za, i / 2);
                                if i % 2 == 0 {
                                    (k.lo_f(xw), k.lo_f(zw))
                                } else {
                                    (k.hi_f(xw), k.hi_f(zw))
                                }
                            } else {
                                let (src, zsrc, comp) = if i < 4 { (xa, za, i) } else { (xb, zb, i - 4) };
                                let xb_ = k.comp(src, comp);
                                let zb_ = k.comp(zsrc, comp);
                                (k.bits_to_f(xb_), k.bits_to_f(zb_))
                            };
                            let ww = k.comp(wv, i / 2);
                            let wf = if i % 2 == 0 { k.lo_f(ww) } else { k.hi_f(ww) };
                            let nrm = k.fmul(xf, inv);
                            let nrm = k.fmul(nrm, wf);
                            let sz = k.sigmoid(zf);
                            let silu = if sig { sz } else { k.fmul(zf, sz) };
                            let o = k.fmul(nrm, silu);
                            v.push(k.round_half(o));
                        }
                        v
                    }
                    Pre::GeluMul | Pre::GeluMulSep => {
                        let gv = k.ld(x, cx);
                        let uv = if pre == Pre::GeluMul {
                            let half = k.u(kdim / 8);
                            let uc = k.iadd(cx, half);
                            k.ld(x, uc)
                        } else {
                            k.ld(nw.unwrap(), c)
                        };
                        let mut v = Vec::with_capacity(8);
                        for i in 0..4 {
                            let gg = k.comp(gv, i);
                            let uu = k.comp(uv, i);
                            for (gf, uf) in [(k.lo_f(gg), k.lo_f(uu)), (k.hi_f(gg), k.hi_f(uu))] {
                                let a = crate::vk::gemma_kernels::gelu(k, gf);
                                let a = k.round_half(a);
                                let o = k.fmul(a, uf);
                                v.push(k.round_half(o));
                            }
                        }
                        v
                    }
                    Pre::SwiGlu => {
                        let gv = k.ld(x, cx);
                        let half = k.u(kdim / 8);
                        let uc = k.iadd(cx, half);
                        let uv = k.ld(x, uc);
                        let mut v = Vec::with_capacity(8);
                        for i in 0..4 {
                            let gg = k.comp(gv, i);
                            let uu = k.comp(uv, i);
                            for (gf, uf) in [(k.lo_f(gg), k.lo_f(uu)), (k.hi_f(gg), k.hi_f(uu))] {
                                let sgm = k.sigmoid(gf);
                                let gs = k.fmul(gf, sgm);
                                let o = k.fmul(gs, uf);
                                v.push(k.round_half(o));
                            }
                        }
                        v
                    }
                };
                xs_all.push(xs);
              }
              xs_all_t.push(xs_all);
              }
              let xs_all = xs_all_t[0].clone();
                if let Some(sc) = scales {
                    // q8: eight offset-binary bytes (two words) and the scale; Σ(u·x) − 128·Σx, times the scale (per block of 32 here,
                    // per row at the end in mode 2).
                    // Σx for the offset (not needed when the nibbles become `q` themselves: q4 modes 4 and 5).
                    let mut sumx_t = Vec::with_capacity(nin as usize);
                    for xa in &xs_all_t {
                        let mut sumx = k.f(0.0);
                        if q8 < 4 {
                            for xs in xa {
                                for &xf in xs {
                                    sumx = k.fadd(sumx, xf);
                                }
                            }
                        }
                        sumx_t.push(sumx);
                    }
                    let sumx = sumx_t[0];
                    if q8 == 2 {
                        let a = k.get(accx);
                        let a = k.fadd(a, sumx);
                        k.set(accx, a);
                    }
                    let (bits, offset) = if q4 { (4u32, 8.0) } else { (8u32, 128.0) };
                    let c_off = k.f(offset);
                    let bias_t: Vec<_> = sumx_t.iter().map(|&sx| k.fmul(c_off, sx)).collect();
                    let one = k.u(1);
                    let mask = k.u((1 << bits) - 1);
                    // 16 elements per iteration: a block of 32 is two iterations (int8), one (int4).
                    let blk = if q4 { c_iter } else { k.shr(c_iter, one) };
                    let per_word = 32 / bits as usize;
                    // q4: the nibbles flipped to offset binary (`q + 8`), word by word.
                    let flip = k.u(0x8888_8888);
                    // q4.dot=3: the block's 32 inputs quantised to int8 here (scale amax/127, rounded to even), eight words and Σq,
                    // shared by the rows.
                    let xdot = if dotq {
                        let v: Vec<_> = xs_all.iter().flatten().copied().collect();
                        let mut amax = k.f(0.0);
                        for &e in &v {
                            let a = k.fabs(e);
                            amax = k.fmax(amax, a);
                        }
                        let c127 = k.f(127.0);
                        let zf = k.f(0.0);
                        let d = k.fdiv(amax, c127);
                        let pos = k.fgt(amax, zf);
                        let inv = k.fdiv(c127, amax);
                        let inv = k.select_f(pos, inv, zf);
                        let cff = k.u(0xFF);
                        let mut sumq = k.f(0.0);
                        let mut xw = Vec::with_capacity(8);
                        for t in 0..8usize {
                            let mut word = k.u(0);
                            for e in 0..4usize {
                                let xs = k.fmul(v[4 * t + e], inv);
                                let qf = k.round_even(xs);
                                sumq = k.fadd(sumq, qf);
                                let qi = k.f2s(qf);
                                let qb = k.and(qi, cff);
                                let qb = if e == 0 {
                                    qb
                                } else {
                                    let sh = k.u(8 * e as u32);
                                    k.shl(qb, sh)
                                };
                                word = k.or(word, qb);
                            }
                            xw.push(word);
                        }
                        Some((xw, d, sumq))
                    } else {
                        None
                    };
                    for r in 0..rows as usize {
                        let wv = if unroll > 1 {
                            pw[r]
                        } else {
                            let at = k.iadd(bases[r], c_iter);
                            k.ld(w, at)
                        };
                        let words: Vec<_> = (0..4)
                            .map(|i| {
                                let wd = k.comp(wv, i);
                                if q4 {
                                    k.xor(wd, flip)
                                } else {
                                    wd
                                }
                            })
                            .collect();
                        let z0 = k.f(0.0);
                        let mut p_t = vec![z0; nin as usize];
                        if let Some((xw, xdv, xsv)) = &xdot {
                            // Σ (q + 8)·xq over the block by packed dot products, minus 8·Σxq, times the input's scale.
                            let m = k.u(0x0F0F_0F0F);
                            let four = k.u(4);
                            let mut si: Option<rspirv::spirv::Word> = None;
                            for (i, &wd) in words.iter().enumerate() {
                                let lo = k.and(wd, m);
                                let hs = k.shr(wd, four);
                                let hi = k.and(hs, m);
                                let a = k.su_dot4(xw[2 * i], lo);
                                let b = k.su_dot4(xw[2 * i + 1], hi);
                                let ab = k.iadd(a, b);
                                si = Some(match si { None => ab, Some(s0) => k.iadd(s0, ab) });
                            }
                            let sf_ = k.s2f(si.expect("four words"));
                            let c8 = k.f(8.0);
                            let b8 = k.fmul(c8, *xsv);
                            let d_ = k.fsub(sf_, b8);
                            p_t[0] = k.fmul(d_, *xdv);
                        } else if q8 == 5 {
                            // Nibbles `j` and `j + 4` of a word (16 bits apart) as an f16 pair `1024 + n`, minus 1032: `q` exactly.
                            let m2 = k.u(0x000F_000F);
                            let mag = k.u(0x6400_6400);
                            let c1032 = k.u(0x6408_6408);
                            let c1032 = k.h2_from_bits(c1032);
                            for (wi, &word) in words.iter().enumerate() {
                                for j in 0..4u32 {
                                    let t = if j == 0 {
                                        word
                                    } else {
                                        let sh = k.u(4 * j);
                                        k.shr(word, sh)
                                    };
                                    let t = k.and(t, m2);
                                    let t = k.or(t, mag);
                                    let h = k.h2_from_bits(t);
                                    let h = k.h2_sub(h, c1032);
                                    let (qa, qb) = k.h2_to_f(h);
                                    for (jj, qf) in [(j, qa), (j + 4, qb)] {
                                        let xi = 8 * wi + (jj as usize >> 1) + 4 * (jj as usize & 1);
                                        for (t, xa) in xs_all_t.iter().enumerate() {
                                            p_t[t] = k.fma(qf, xa[xi / 8][xi % 8], p_t[t]);
                                        }
                                    }
                                }
                            }
                        }
                        let magic = k.u(0x4B00_0000);
                        let magic_f = k.f(8_388_616.0);
                        for i in 0..if q8 == 5 || dotq { 0 } else { per_vec as usize } {
                            let word = words[i / per_word];
                            let j = (i % per_word) as u32;
                            // The input element of nibble `j` of word `i / 8` (q4), of byte `j` (q8).
                            let xi = if q4 { 8 * (i / 8) + (j as usize >> 1) + 4 * (j as usize & 1) } else { i };
                            let byte = if j == 0 {
                                k.and(word, mask)
                            } else {
                                let sh = k.u(bits * j);
                                let t = k.shr(word, sh);
                                if j as usize == per_word - 1 {
                                    t
                                } else {
                                    k.and(t, mask)
                                }
                            };
                            let wf = if q8 == 4 {
                                let b = k.or(byte, magic);
                                let f = k.bits_to_f(b);
                                k.fsub(f, magic_f)
                            } else {
                                k.u2f(byte)
                            };
                            for (t, xa) in xs_all_t.iter().enumerate() {
                                p_t[t] = k.fma(wf, xa[xi / 8][xi % 8], p_t[t]);
                            }
                        }
                        if q8 == 2 {
                            // Σ(u·x) only: the bias and the scale at the end of the row.
                            let a = k.get(accs[r]);
                            let a = k.fadd(a, p_t[0]);
                            k.set(accs[r], a);
                        } else {
                            let sv = if unroll > 1 {
                                ps[r]
                            } else {
                                let si = k.iadd(sbases[r], blk);
                                k.ld(sc, si)
                            };
                            let sf = k.half_to_f(sv);
                            for t in 0..nin as usize {
                                let p = p_t[t];
                                let p = if q8 < 4 && !dotq { k.fsub(p, bias_t[t]) } else { p };
                                if let Some((pb, sb)) = xbuf_t[t] {
                                    let sgc = k.u(sg);
                                    let it = k.udiv(c_iter, sgc);
                                    let at = xat(k, r as u32, it);
                                    k.sst(pb, at, p);
                                    k.sst(sb, at, sf);
                                } else {
                                    let acc = accs_t[t][r];
                                    let a0 = k.get(acc);
                                    let a = k.fma(sf, p, a0);
                                    let a = match valid {
                                        Some(v) => k.select_f(v, a, a0),
                                        None => a,
                                    };
                                    k.set(acc, a);
                                }
                            }
                        }
                    }
                } else {
                    let xs = &xs_all[0];
                    for r in 0..rows as usize {
                        let at = k.iadd(bases[r], c_iter);
                        let wv = k.ld(w, at);
                        let mut a = k.get(accs[r]);
                        for i in 0..4 {
                            let ww = k.comp(wv, i as u32);
                            let wl = k.lo_f(ww);
                            a = k.fma(wl, xs[2 * i], a);
                            let wh = k.hi_f(ww);
                            a = k.fma(wh, xs[2 * i + 1], a);
                        }
                        k.set(accs[r], a);
                    }
                }
              }
            });
            let zero_u = k.u(0);
            let first = k.ieq(lane, zero_u);
            let sx_all = if q8 == 2 {
                let a = k.get(accx);
                Some(k.sg_fadd(a))
            } else {
                None
            };
            let first_all = first;
            for t in 0..nin as usize {
            let (first, accs, xbuf, y, hnb, ub) = (first_all, accs_t[t].clone(), xbuf_t[t], y_in[t], hnb_in[t], ub_in[t]);
            // exact: the chains in the order of the iterations from workgroup memory.
            if let Some((pb, sb)) = xbuf {
                k.barrier();
                for r in 0..rows as usize {
                    let mut a = k.f(0.0);
                    for it in 0..n_it {
                        let itc = k.u(it);
                        let at = xat(k, r as u32, itc);
                        let p = k.sld(pb, at);
                        let sf = k.sld(sb, at);
                        a = k.fma(sf, p, a);
                    }
                    k.set(accs[r], a);
                }
            }
            // The rows' sums: the subgroup's, the cluster's, or (ksplit) the parts' added in workgroup memory in order.
            let mut sums: Vec<_> = (0..rows as usize)
                .map(|r| {
                    let a = k.get(accs[r]);
                    if cl > 1 { k.sg_fadd_clustered(a, lpr) } else { k.sg_fadd(a) }
                })
                .collect();
            let first = if let (true, Some(kp)) = (opt.exact, kpart) {
                let z = k.u(0);
                let lead = k.ieq(kp, z);
                k.land(first, lead)
            } else if let Some(kp) = kpart {
                let part = k.shared(g * rows, true);
                let rcn = k.u(rows);
                let pb = k.imul(sgid, rcn);
                for (r, &sm) in sums.iter().enumerate() {
                    let rr = k.u(r as u32);
                    let at = k.iadd(pb, rr);
                    k.if_(first, |k| k.sst(part, at, sm));
                }
                k.barrier();
                let spc = k.u(split * rows);
                let sb = k.imul(sl, spc);
                for (r, sm) in sums.iter_mut().enumerate() {
                    let mut acc: Option<rspirv::spirv::Word> = None;
                    for q in 0..split {
                        let o = k.u(q * rows + r as u32);
                        let at = k.iadd(sb, o);
                        let v = k.sld(part, at);
                        acc = Some(match acc {
                            None => v,
                            Some(a) => k.fadd(a, v),
                        });
                    }
                    *sm = acc.expect("split ≥ 2");
                }
                let z = k.u(0);
                let lead = k.ieq(kp, z);
                k.land(first, lead)
            } else {
                first
            };
            // glu: `h[slot]` from the slot's gate and up, rounded as stored.
            if let Some(half) = opt.glu {
                let hcn = k.u(half);
                let gi = k.ult(slot, hcn);
                let write = k.land(first, gi);
                let at = match ex_at {
                    Some((_, _, y_off)) => k.iadd(slot, y_off),
                    None => slot,
                };
                let (gs_, us_) = (sums[0], sums[1]);
                k.if_(write, |k| {
                    let gh = k.f_to_half(gs_);
                    let uh = k.f_to_half(us_);
                    let g = k.half_to_f(gh);
                    let u = k.half_to_f(uh);
                    let s = k.sigmoid(g);
                    let gs = k.fmul(g, s);
                    let o = k.fmul(gs, u);
                    let b = k.f_to_half(o);
                    k.st(y, at, b);
                });
                continue;
            }
            // mix: `xn[slot]` from the slot's `hc` rows, `up` not written.
            if let (Some((hc, h)), Some(hnb), Some(mi)) = (opt.mix, hnb, mix_inside) {
                let write = k.land(first, mi);
                k.if_(write, |k| {
                    let mut acc = k.f(0.0);
                    for (s_, &sm) in sums.iter().enumerate() {
                        let uf = k.round_half(sm);
                        let gg = k.sigmoid(uf);
                        let off = k.u(s_ as u32 * h);
                        let at = k.iadd(off, slot);
                        let nh = k.ld(hnb, at);
                        let nf = k.half_to_f(nh);
                        acc = k.fma(gg, nf, acc);
                    }
                    let inv = k.f(1.0 / hc as f32);
                    let o = k.fmul(acc, inv);
                    let b = k.f_to_half(o);
                    k.st(y, slot, b);
                });
                continue;
            }
            for r in 0..rows {
                let sum = sums[r as usize];
                let rr = k.u(r * rstep);
                let row = k.iadd(row0, rr);
                let sum = if let (2, Some(sx), Some(sc)) = (q8, sx_all, scales) {
                    // result = scale · (Σ(u·x) − 128·Σx)
                    let two = k.u(2);
                    let lt = k.ult(row, nn);
                    let rowc = k.select_u(lt, row, last_row_c);
                    let at = k.imul(rowc, two);
                    let sf = k.ld(sc, at);
                    let c128 = k.f(128.0);
                    let b = k.fmul(c128, sx);
                    let d = k.fsub(sum, b);
                    k.fmul(sf, d)
                } else {
                    sum
                };
                let in_n = k.ult(row, nn);
                let write = k.land(first, in_n);
                let row = match ex_at {
                    Some((_, _, y_off)) => k.iadd(row, y_off),
                    None => row,
                };
                k.if_(write, |k| match out {
                    Out::F32 => k.st(y, row, sum),
                    Out::Bf16 => {
                        let b = k.f_to_half(sum);
                        k.st(y, row, b);
                        // act: `u = h(silu(dn / hc))` of the rows below `lowrank`, from the value stored (`hc_act`'s).
                        if let (Some((hc, lr)), Some(ub)) = (opt.act, ub) {
                            let lrc = k.u(lr);
                            let low = k.ult(row, lrc);
                            k.if_(low, |k| {
                                let d = k.half_to_f(b);
                                let inv = k.f(1.0 / hc as f32);
                                let d = k.fmul(d, inv);
                                let s = k.sigmoid(d);
                                let o = k.fmul(d, s);
                                let ob = k.f_to_half(o);
                                k.st(ub, row, ob);
                            });
                        }
                    }
                    Out::Residual => {
                        let r = k.round_half(sum);
                        let old = k.ld(y, row);
                        let of = k.half_to_f(old);
                        let s = k.fadd(of, r);
                        let b = k.f_to_half(s);
                        k.st(y, row, b);
                    }
                });
            }
            }
        });
    };
    match grouped {
        None => body(k, ex_at),
        Some((e, lists, w_row, count, lb)) => {
            let (z, one) = (k.u(0), k.u(1));
            k.for_(z, count, one, |k, pi| {
                let at = k.iadd(lb, pi);
                let pair = k.ld(lists, at);
                let kk = k.u(e.top_k);
                let row_m = k.udiv(pair, kk);
                let slot_s = k.umod(pair, kk);
                let sxr = k.u(e.sxr / 8);
                let sxs = k.u(e.sxs / 8);
                let xo = k.imul(row_m, sxr);
                let xs_ = k.imul(slot_s, sxs);
                let x_off = k.iadd(xo, xs_);
                let nc = k.u(n);
                let y_off = k.imul(pair, nc);
                body(k, Some((w_row, x_off, y_off)));
            });
        }
    }
    let tag = match out {
        Out::Bf16 => "bf16",
        Out::F32 => "f32",
        Out::Residual => "res",
    };
    let pre_tag = match pre {
        Pre::Norm { plus_one: true, .. } => "norm_p1",
        Pre::Norm { plus_one: false, .. } => "norm",
        Pre::NormAdd { plus_one: true, .. } => "normadd_p1",
        Pre::NormAdd { plus_one: false, .. } => "normadd",
        Pre::SwiGlu => "swiglu",
        Pre::GeluMul => "gelumul",
        Pre::GeluMulSep => "gelumuls",
        Pre::GatedNorm { sig: false, .. } => "gnorm",
        Pre::GatedNorm { sig: true, .. } => "gnorm_sig",
        Pre::Plain => "plain",
        Pre::HcAct { .. } => "hcact",
    };
    let ex_tag = format!("{}{}", ex.map_or(String::new(), |e| format!("_ex{}s{}r{}{}", e.top_k, e.sxs, e.sxr, e.grouped.map_or(String::new(), |(x, st)| format!("g{x}t{st}")))), opt.tag());
    assert!(opt.act.is_none() || (opt.mix.is_none() && ex.is_none() && out == Out::Bf16), "act: a plain matvec to 16 bits");
    let bindings = base_bindings + (q8 != 0) as u32 + ex.is_some() as u32 + opt.mix.is_some() as u32 + opt.act.is_some() as u32;
    let ex_tag = if dotq { format!("{ex_tag}_i3") } else { ex_tag };
    (format!("matvec_{pre_tag}_{kdim}x{n}_{tag}_r{rows}{}{}{ex_tag}", match ro { 0 => "", 1 => "_ro", 2 => "_nt", _ => "_ront" }, match q8 { 0 => "", 1 => "_q8", 3 => "_q4", 4 => "_q4m", 5 => "_q4h", _ => "_q8r" }), bindings)
}

/// One half of [`matvec_pair`]: a 16-bit [`matvec_ro`] or a quantised [`matvec_q_impl`] form, and its groups.
#[derive(Clone, Copy, Debug)]
pub enum MvHalf {
    Ro { kdim: u32, n: u32, out: Out, rows: u32, ro: u32, groups: u32 },
    Q { kdim: u32, n: u32, out: Out, rows: u32, pre: Pre, ro: u32, q8: u32, ex: Option<Experts>, opt: MvOpt, groups: u32 },
    /// A prefetch: `groups` workgroups read the first `nvec` `uvec4` of binding 0 (into the caches, for a later kernel), XOR
    /// them, and write the XOR at binding 1 only if it equals a constant (never in practice; the loads kept). Each lane
    /// `unroll` loads a pass.
    Pf { nvec: u32, groups: u32, unroll: u32 },
}

impl MvHalf {
    pub fn groups(&self) -> u32 {
        match *self {
            MvHalf::Ro { groups, .. } | MvHalf::Q { groups, .. } | MvHalf::Pf { groups, .. } => groups,
        }
    }
}

/// Two independent matvecs in one dispatch (`moe.pair` of vk-g31-decode): groups `[0, a.groups())` compute `a` exactly as its
/// own kernel, the next `b.groups()` compute `b`; bindings `a`'s then `b`'s. One workgroup size (128 lanes / `sg`).
pub fn matvec_pair(a: MvHalf, b: MvHalf, sg: u32) -> Emitted {
    let mut k = Kernel::new(rows_per_group(sg) * sg, sg);
    let group = k.flat_group();
    let ga = k.u(a.groups());
    let emit = |k: &mut Kernel, h: MvHalf, b0: u32, g: Word| -> (String, u32) {
        match h {
            MvHalf::Ro { kdim, n, out, rows, ro, .. } => matvec_ro_emit(k, b0, Some(g), kdim, n, out, sg, rows, ro),
            MvHalf::Q { kdim, n, out, rows, pre, ro, q8, ex, opt, .. } => matvec_q_emit(k, b0, Some(g), kdim, n, out, sg, rows, pre, ro, q8, ex, opt),
            MvHalf::Pf { nvec, groups, unroll } => prefetch_emit(k, b0, g, nvec, groups, unroll),
        }
    };
    let in_a = k.ult(group, ga);
    let (mut na, mut nb, mut ba, mut bb) = (String::new(), String::new(), 0, 0);
    // `b`'s bindings follow `a`'s: emitted in that order, `a` first to know its count.
    let a_bind = {
        let mut probe = Kernel::new(rows_per_group(sg) * sg, sg);
        let g0 = probe.flat_group();
        emit(&mut probe, a, 0, g0).1
    };
    k.if_else(
        in_a,
        |k| (na, ba) = emit(k, a, 0, group),
        |k| {
            let gb = k.isub(group, ga);
            (nb, bb) = emit(k, b, a_bind, gb);
        },
    );
    assert_eq!(ba, a_bind);
    remember(done(format!("pair_{na}__{nb}"), k, ba + bb), vec![a, b], sg)
}

/// The body of [`MvHalf::Pf`].
fn prefetch_emit(k: &mut Kernel, b0: u32, g: Word, nvec: u32, groups: u32, unroll: u32) -> (String, u32) {
    let src = k.buffer(b0, Elem::UVec4);
    let dst = k.buffer(b0 + 1, Elem::U32);
    let wg = k.local_size();
    let lid = k.local_id();
    let wgc = k.u(wg);
    let gb = k.imul(g, wgc);
    let start = k.iadd(gb, lid);
    let lanes = groups * wg;
    let unroll = unroll.max(1);
    let zero = k.u(0);
    let acc = k.var_u32(zero);
    let end = k.u(nvec);
    let step = k.u(lanes * unroll);
    let last = k.u(nvec - 1);
    k.for_(start, end, step, |k, i0| {
        let vs: Vec<_> = (0..unroll)
            .map(|u| {
                let o = k.u(u * lanes);
                let i = k.iadd(i0, o);
                let ok = k.ult(i, end);
                let i = k.select_u(ok, i, last);
                k.ld(src, i)
            })
            .collect();
        let mut a = k.get(acc);
        for v in vs {
            for c in 0..4 {
                let w = k.comp(v, c);
                a = k.xor(a, w);
            }
        }
        k.set(acc, a);
    });
    let a = k.get(acc);
    let magic = k.u(0x5EED_F00D);
    let hit = k.ieq(a, magic);
    k.if_(hit, |k| {
        let z = k.u(0);
        k.st(dst, z, a);
    });
    (format!("pf{nvec}g{groups}u{unroll}"), 2)
}

pub fn matvec_groups(n: u32, sg: u32, rows: u32) -> u32 {
    n.div_ceil(rows_per_group(sg) * rows)
}

// ── full attention ───────────────────────────────────────────────────────────

/// Head norms, partial RoPE and the KV append, one group per head: groups
/// `heads` (Q, in place), `kv_heads` (K, into the cache), `kv_heads` (V, copied
/// into the cache). Per head: `y = bf16((x·inv)·(1+w))`, then on the first
/// `rotary` dims the pairs `(i, i + rotary/2)` rotate, `a' = a·c − b·s`,
/// `b' = a·s + b·c`, with the bf16 tables of the position.
/// Bindings `state, qkv, q_norm, k_norm, cos, sin, k_cache, v_cache`.
/// Qwen3.5's per-head RMS norm of the lane's value `x`: `bf16((x·inv)·(1 + w))`, `w` the query or key norm.
#[allow(clippy::too_many_arguments)]
fn qk_norm_of(k: &mut Kernel, x: Word, qn: Buf, kn: Buf, is_q: Word, lid: Word, scratch: Shared, hd: u32, eps: f32, plus_one: bool) -> Word {
    let x2 = k.fmul(x, x);
    let ss = k.wg_reduce(x2, scratch, false);
    let inv_d = k.f(1.0 / hd as f32);
    let e = k.f(eps);
    let m = k.fmul(ss, inv_d);
    let m = k.fadd(m, e);
    let r = k.sqrt(m);
    let one = k.f(1.0);
    let inv = k.fdiv(one, r);
    let wq = k.ld(qn, lid);
    let wk = k.ld(kn, lid);
    let wh = k.select_u(is_q, wq, wk);
    let wf = k.half_to_f(wh);
    let wf = if plus_one { k.fadd(wf, one) } else { wf };
    let n = k.fmul(x, inv);
    let y = k.fmul(n, wf);
    k.round_half(y)
}

pub fn qk_rope_append(s: AttnShape, sg: u32) -> Emitted {
    qk_rope_append_format(s, sg, super::kv8::Layout::Fp16)
}

pub(super) fn qk_rope_append_format(s: AttnShape, sg: u32, layout: super::kv8::Layout) -> Emitted {
    let hd = s.head_dim;
    let half = s.rotary / 2;
    let mut k = Kernel::new(hd, sg);
    let state = k.buffer(0, Elem::U32);
    let qkv = k.buffer(1, Elem::U16);
    let qn = k.buffer(2, Elem::U16);
    let kn = k.buffer(3, Elem::U16);
    let cos = k.buffer(4, Elem::U16);
    let sin = k.buffer(5, Elem::U16);
    let kc = k.buffer(6, Elem::U16);
    let vc = k.buffer(7, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let row = k.shared(hd, true);
    let g = k.flat_group();
    let lid = k.local_id();
    let p = pos(&mut k, state);
    let heads = k.u(s.heads);
    let is_q = k.ult(g, heads);
    let hk = k.u(s.heads + s.kv_heads);
    let is_qk = k.ult(g, hk);
    let hdc = k.u(hd);
    let cap_hd = k.u(s.capacity * hd);
    k.if_else(
        is_qk,
        |k| {
            // Q head g, or K head g − heads.
            let qw = k.u(s.q_width());
            let q_stride = k.u(s.q_stride());
            let kvh = k.isub(g, heads);
            let q_at = k.imul(g, q_stride);
            let kv_at = k.imul(kvh, hdc);
            let k_at = k.iadd(qw, kv_at);
            let src = k.select_u(is_q, q_at, k_at);
            let at = k.iadd(src, lid);
            let h = k.ld(qkv, at);
            let x = k.half_to_f(h);
            // Qwen2.5: the bias of the projection (`[q | k | v]` biases bound in place of `q_norm`, the layout of the ungated
            // projection), one bf16 rounding.
            let x = if s.bias {
                let bh = k.ld(qn, at);
                let bf = k.half_to_f(bh);
                let y = k.fadd(x, bf);
                k.round_half(y)
            } else {
                x
            };
            let y = if s.qk_norm { qk_norm_of(k, x, qn, kn, is_q, lid, scratch, hd, s.eps, s.qk_plus_one) } else { x };
            k.sst(row, lid, y);
            k.barrier();
            let rot = k.u(s.rotary);
            let hc = k.u(half);
            let in_rot = k.ult(lid, rot);
            let out = k.var_f32(y);
            k.if_(in_rot, |k| {
                let first = k.ult(lid, hc);
                let j_hi = k.isub(lid, hc);
                let j = k.select_u(first, lid, j_hi);
                let ph = k.imul(p, hc);
                let t = k.iadd(ph, j);
                let ch = k.ld(cos, t);
                let sh = k.ld(sin, t);
                let c = k.half_to_f(ch);
                let sn = k.half_to_f(sh);
                let a = k.sld(row, j);
                let jb = k.iadd(j, hc);
                let b = k.sld(row, jb);
                // first half: a·c − b·s ; second half: a·s + b·c
                let ac = k.fmul(a, c);
                let bs = k.fmul(b, sn);
                let lo = k.fsub(ac, bs);
                let as_ = k.fmul(a, sn);
                let bc = k.fmul(b, c);
                let hi = k.fadd(as_, bc);
                let r = k.select_f(first, lo, hi);
                k.set(out, r);
            });
            let o = k.get(out);
            let b = k.f_to_half(o);
            k.if_else(
                is_q,
                |k| k.st(qkv, at, b),
                |k| {
                    let base = k.imul(kvh, cap_hd);
                    let pr = k.imul(p, hdc);
                    let a = k.iadd(base, pr);
                    let a = k.iadd(a, lid);
                    if layout.compact() { super::kv8::append(k, kc, a, b, layout); } else { k.st(kc, a, b); }
                },
            );
        },
        |k| {
            // V head g − heads − kv_heads: copied as is.
            let vh = k.isub(g, hk);
            let vbase = k.u(s.q_width() + s.kv_width());
            let off = k.imul(vh, hdc);
            let src = k.iadd(vbase, off);
            let src = k.iadd(src, lid);
            let v = k.ld(qkv, src);
            let v = if s.bias {
                let bh = k.ld(qn, src);
                let vf = k.half_to_f(v);
                let bf = k.half_to_f(bh);
                let y = k.fadd(vf, bf);
                k.f_to_half(y)
            } else {
                v
            };
            let base = k.imul(vh, cap_hd);
            let pr = k.imul(p, hdc);
            let a = k.iadd(base, pr);
            let a = k.iadd(a, lid);
            if layout.compact() { super::kv8::append(k, vc, a, v, layout); } else { k.st(vc, a, v); }
        },
    );
    let suffix = layout.suffix();
    done(format!("qk_rope_append_h{}kv{}d{}{}{suffix}", s.heads, s.kv_heads, hd, s.tag()), k, 8)
}

/// Decode attention, one group per query head, over the `pos + 1` cached keys.
/// Scores `q·k / √hd` in f32 (a scratch row per head), softmax max-subtracted,
/// `p = e / Σe`, `o = Σ p·v`, rounded to bf16, then the output gate
/// `bf16(o·σ(gate))`. Bindings `state, qkv, k_cache, v_cache, scores, out`.
pub fn sdpa_decode(s: AttnShape, sg: u32) -> Emitted {
    let hd = s.head_dim;
    let wg = 256;
    let mut k = Kernel::new(wg, sg);
    let state = k.buffer(0, Elem::U32);
    let qkv = k.buffer(1, Elem::U16);
    let kc = k.buffer(2, Elem::U16);
    let vc = k.buffer(3, Elem::U16);
    let scores = k.buffer(4, Elem::F32);
    k.coherent(scores);
    let out = k.buffer(5, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let qs = k.shared(hd, true);
    let h = k.flat_group();
    let lid = k.local_id();
    let p = pos(&mut k, state);
    let one_u = k.u(1);
    let len = k.iadd(p, one_u);
    // LFM3's sliding layers: from `len − window`; without a window the module is the one it was before LFM3, word for word.
    let start = (s.window > 0).then(|| window_start(&mut k, len, s.window));
    let group = k.u(s.heads / s.kv_heads);
    let kvh = k.udiv(h, group);
    let hdc = k.u(hd);
    let q_stride = k.u(s.q_stride());
    let q_base = k.imul(h, q_stride);
    let step = k.u(wg);
    // q of the head into workgroup memory.
    k.for_(lid, hdc, step, |k, d| {
        let at = k.iadd(q_base, d);
        let qh = k.ld(qkv, at);
        let q = k.half_to_f(qh);
        k.sst(qs, d, q);
    });
    k.barrier();
    let cap = k.u(s.capacity);
    let cap_hd = k.u(s.capacity * hd);
    let k_base = k.imul(kvh, cap_hd);
    let row_base = k.imul(h, cap);
    let scale = k.f(s.scale);
    let neg = k.f(f32::MIN);
    let local_max = k.var_f32(neg);
    let first = match start {
        Some(st) => k.iadd(st, lid),
        None => lid,
    };
    k.for_(first, len, step, |k, t| {
        let tr = k.imul(t, hdc);
        let kr = k.iadd(k_base, tr);
        let zero = k.f(0.0);
        let dot = k.var_f32(zero);
        let zero_u = k.u(0);
        let one = k.u(1);
        k.for_(zero_u, hdc, one, |k, d| {
            let at = k.iadd(kr, d);
            let kh = k.ld(kc, at);
            let kf = k.half_to_f(kh);
            let q = k.sld(qs, d);
            let a = k.get(dot);
            let a = k.fma(q, kf, a);
            k.set(dot, a);
        });
        let dv = k.get(dot);
        let sc = k.fmul(dv, scale);
        let at = k.iadd(row_base, t);
        k.st(scores, at, sc);
        let m = k.get(local_max);
        let m = k.fmax(m, sc);
        k.set(local_max, m);
    });
    let m = k.get(local_max);
    let mx = k.wg_reduce(m, scratch, true);
    let zero = k.f(0.0);
    let local_sum = k.var_f32(zero);
    k.for_(first, len, step, |k, t| {
        let at = k.iadd(row_base, t);
        let sc = k.ld(scores, at);
        let d = k.fsub(sc, mx);
        let e = k.exp(d);
        k.st(scores, at, e);
        let a = k.get(local_sum);
        let a = k.fadd(a, e);
        k.set(local_sum, a);
    });
    let ls = k.get(local_sum);
    let total = k.wg_reduce(ls, scratch, false);
    let one = k.f(1.0);
    let inv = k.fdiv(one, total);
    k.for_(lid, hdc, step, |k, d| {
        let zero = k.f(0.0);
        let acc = k.var_f32(zero);
        let zero_u = k.u(0);
        let one_u = k.u(1);
        k.for_(start.unwrap_or(zero_u), len, one_u, |k, t| {
            let at = k.iadd(row_base, t);
            let e = k.ld(scores, at);
            let pw = k.fmul(e, inv);
            let tr = k.imul(t, hdc);
            let vr = k.iadd(k_base, tr);
            let vat = k.iadd(vr, d);
            let vh = k.ld(vc, vat);
            let vf = k.half_to_f(vh);
            let a = k.get(acc);
            let a = k.fma(pw, vf, a);
            k.set(acc, a);
        });
        let o = k.get(acc);
        let o = k.round_half(o);
        let b = if s.gated {
            let gate_at = k.iadd(q_base, hdc);
            let gate_at = k.iadd(gate_at, d);
            let gh = k.ld(qkv, gate_at);
            let gf = k.half_to_f(gh);
            let sg_ = k.sigmoid(gf);
            let r = k.fmul(o, sg_);
            k.f_to_half(r)
        } else if s.head_gate {
            let g0 = k.u(s.gate_at());
            let gat = k.iadd(g0, h);
            head_gate_of(k, qkv, gat, o)
        } else {
            k.f_to_half(o)
        };
        let ob = k.imul(h, hdc);
        let oat = k.iadd(ob, d);
        k.st(out, oat, b);
    });
    done(format!("sdpa_decode_h{}kv{}d{}{}", s.heads, s.kv_heads, hd, s.tag()), k, 6)
}

// ── MLP ──────────────────────────────────────────────────────────────────────

/// `h = bf16(g·σ(g)·u)` over the fused `[gate (n) | up (n)]`.
/// Bindings `gate_up, h`; groups `ceil(n / 256)`.
pub fn swiglu(n: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(256, sg);
    let gu = k.buffer(0, Elem::U16);
    let h = k.buffer(1, Elem::U16);
    let i = k.global_id();
    let nn = k.u(n);
    let inside = k.ult(i, nn);
    k.if_(inside, |k| {
        let gh = k.ld(gu, i);
        let ui = k.iadd(i, nn);
        let uh = k.ld(gu, ui);
        let g = k.half_to_f(gh);
        let u = k.half_to_f(uh);
        let s = k.sigmoid(g);
        let gs = k.fmul(g, s);
        let o = k.fmul(gs, u);
        let b = k.f_to_half(o);
        k.st(h, i, b);
    });
    done(format!("swiglu_{n}"), k, 2)
}

// ── GatedDeltaNet ────────────────────────────────────────────────────────────

/// Causal depthwise conv + SiLU, in place on the `[q | k | v]` channels. The
/// state of a channel holds its last `conv` inputs, the current one last;
/// `y = silu(Σ_j state[j]·w[j])`. Bindings `proj (f32), conv_state (f32),
/// conv_w (bf16 [ch][conv])`; groups `ceil(conv_dim / 256)`.
pub fn dn_conv(s: DeltaShape, sg: u32) -> Emitted {
    let kk = s.conv;
    let mut k = Kernel::new(256, sg);
    let proj = k.buffer(0, Elem::Act);
    let st = k.buffer(1, Elem::Act);
    let w = k.buffer(2, Elem::U16);
    let c = k.global_id();
    let ch = k.u(s.conv_dim());
    let inside = k.ult(c, ch);
    k.if_(inside, |k| {
        let kc = k.u(kk);
        let base = k.imul(c, kc);
        let x = k.ld(proj, c);
        let zero = k.f(0.0);
        let mut acc = zero;
        let mut shifted = Vec::new();
        for j in 0..kk {
            let v = if j + 1 < kk {
                let jn = k.u(j + 1);
                let at = k.iadd(base, jn);
                k.ld(st, at)
            } else {
                x
            };
            shifted.push(v);
        }
        for (j, &v) in shifted.iter().enumerate() {
            let jc = k.u(j as u32);
            let at = k.iadd(base, jc);
            k.st(st, at, v);
            let wh = k.ld(w, at);
            let wf = k.half_to_f(wh);
            acc = k.fma(v, wf, acc);
        }
        let sgm = k.sigmoid(acc);
        let y = k.fmul(acc, sgm);
        k.st(proj, c, y);
    });
    done(format!("dn_conv_{}x{kk}", s.conv_dim()), k, 3)
}

/// The causal conv, the L2 norms and the gates of one decode step in one
/// dispatch: groups `2·k_heads` (a q or k head: conv of its `dk` channels, then
/// the L2 norm), `v_heads` (the conv of a value head's `dv` channels), and one
/// for the gates — the computations of [`dn_conv`] and [`dn_l2_gates`].
/// Bindings `proj, conv_state, conv_w, a_log, dt_bias, gates`; groups
/// `2·k_heads + v_heads + 1`.
pub fn dn_conv_l2_gates(s: DeltaShape, sg: u32) -> Emitted {
    let (dk, dv, kk) = (s.k_dim, s.v_dim, s.conv);
    assert_eq!(dk, dv, "one invocation per channel of a head");
    let mut k = Kernel::new(dk, sg);
    let proj = k.buffer(0, Elem::Act);
    let st = k.buffer(1, Elem::Act);
    let w = k.buffer(2, Elem::U16);
    let a_log = k.buffer(3, Elem::F32);
    let dt_bias = k.buffer(4, Elem::F32);
    let gates = k.buffer(5, Elem::Act);
    let scratch = k.shared(k.subgroups() + 1, true);
    let g = k.flat_group();
    let lid = k.local_id();
    let heads = k.u(2 * s.k_heads);
    let conv_groups = k.u(2 * s.k_heads + s.v_heads);
    let is_conv = k.ult(g, conv_groups);
    let dkc = k.u(dk);
    k.if_else(
        is_conv,
        |k| {
            // Channel: q/k heads first (g < 2nk), then the value heads.
            let gb = k.imul(g, dkc);
            let c = k.iadd(gb, lid);
            let kc = k.u(kk);
            let base = k.imul(c, kc);
            let x = k.ld(proj, c);
            let zero = k.f(0.0);
            let mut acc = zero;
            let mut shifted = Vec::new();
            for j in 0..kk {
                let v = if j + 1 < kk {
                    let jn = k.u(j + 1);
                    let at = k.iadd(base, jn);
                    k.ld(st, at)
                } else {
                    x
                };
                shifted.push(v);
            }
            for (j, &v) in shifted.iter().enumerate() {
                let jc = k.u(j as u32);
                let at = k.iadd(base, jc);
                k.st(st, at, v);
                let wh = k.ld(w, at);
                let wf = k.half_to_f(wh);
                acc = k.fma(v, wf, acc);
            }
            let sgm = k.sigmoid(acc);
            let y = k.fmul(acc, sgm);
            let is_qk = k.ult(g, heads);
            // The L2 norm over a q or k head (the reduction is uniform per group).
            k.if_else(
                is_qk,
                |k| {
                    let y2 = k.fmul(y, y);
                    let ss = k.wg_reduce(y2, scratch, false);
                    let e = k.f(1e-6);
                    let m = k.fadd(ss, e);
                    let r = k.sqrt(m);
                    let one = k.f(1.0);
                    let inv = k.fdiv(one, r);
                    let o = k.fmul(y, inv);
                    k.st(proj, c, o);
                },
                |k| k.st(proj, c, y),
            );
        },
        |k| {
            let nv = k.u(s.v_heads);
            k.for_(lid, nv, dkc, |k, i| {
                let a_at = k.u(s.a_at());
                let b_at = k.u(s.b_at());
                let ai = k.iadd(a_at, i);
                let bi = k.iadd(b_at, i);
                let a = k.ld(proj, ai);
                let b = k.ld(proj, bi);
                let beta = k.sigmoid(b);
                let bias = k.ld(dt_bias, i);
                let x = k.fadd(a, bias);
                let ex = k.exp(x);
                let one = k.f(1.0);
                let l = k.fadd(one, ex);
                let sp = k.log(l);
                let twenty = k.f(20.0);
                let big = k.fgt(x, twenty);
                let dt = k.select_f(big, x, sp);
                let al = k.ld(a_log, i);
                let ea = k.exp(al);
                let prod = k.fmul(ea, dt);
                let neg = k.fneg(prod);
                // With the `bf16` feature the gates hold g = log(decay) (vLLM keeps g, not
                // the decay: near 1 a bf16 decay is off by 2⁻⁹, a bf16 g by 2⁻⁹·|g|).
                let decay = if crate::spv::ACT_BF16 { neg } else { k.exp(neg) };
                k.st(gates, i, beta);
                let di = k.iadd(i, nv);
                k.st(gates, di, decay);
            });
        },
    );
    done(format!("dn_conv_l2_gates_k{}v{}", s.k_heads, s.v_heads), k, 6)
}

/// L2 norm of every q and k head, in place, `x · 1/√(Σx² + 1e-6)`; and the
/// gates `β = σ(b)`, `decay = exp(−exp(A_log)·softplus(a + dt_bias))`
/// (softplus(x) = x past 20). Groups `2·k_heads + 1`, the last one for the
/// gates. Bindings `proj, a_log (f32), dt_bias (f32), gates (f32 [β | decay])`.
pub fn dn_l2_gates(s: DeltaShape, sg: u32) -> Emitted {
    let dk = s.k_dim;
    let mut k = Kernel::new(dk, sg);
    let proj = k.buffer(0, Elem::Act);
    let a_log = k.buffer(1, Elem::F32);
    let dt_bias = k.buffer(2, Elem::F32);
    let gates = k.buffer(3, Elem::Act);
    let scratch = k.shared(k.subgroups() + 1, true);
    let g = k.flat_group();
    let lid = k.local_id();
    let heads = k.u(2 * s.k_heads);
    let is_head = k.ult(g, heads);
    k.if_else(
        is_head,
        |k| {
            let dkc = k.u(dk);
            let base = k.imul(g, dkc);
            let at = k.iadd(base, lid);
            let x = k.ld(proj, at);
            let x2 = k.fmul(x, x);
            let ss = k.wg_reduce(x2, scratch, false);
            let e = k.f(1e-6);
            let m = k.fadd(ss, e);
            let r = k.sqrt(m);
            let one = k.f(1.0);
            let inv = k.fdiv(one, r);
            let y = k.fmul(x, inv);
            k.st(proj, at, y);
        },
        |k| {
            let nv = k.u(s.v_heads);
            let step = k.u(dk);
            k.for_(lid, nv, step, |k, i| {
                let a_at = k.u(s.a_at());
                let b_at = k.u(s.b_at());
                let ai = k.iadd(a_at, i);
                let bi = k.iadd(b_at, i);
                let a = k.ld(proj, ai);
                let b = k.ld(proj, bi);
                let beta = k.sigmoid(b);
                let bias = k.ld(dt_bias, i);
                let x = k.fadd(a, bias);
                let ex = k.exp(x);
                let one = k.f(1.0);
                let l = k.fadd(one, ex);
                let sp = k.log(l);
                let twenty = k.f(20.0);
                let big = k.fgt(x, twenty);
                let dt = k.select_f(big, x, sp);
                let al = k.ld(a_log, i);
                let ea = k.exp(al);
                let prod = k.fmul(ea, dt);
                let neg = k.fneg(prod);
                // With the `bf16` feature the gates hold g = log(decay) (vLLM keeps g, not
                // the decay: near 1 a bf16 decay is off by 2⁻⁹, a bf16 g by 2⁻⁹·|g|).
                let decay = if crate::spv::ACT_BF16 { neg } else { k.exp(neg) };
                k.st(gates, i, beta);
                let di = k.iadd(i, nv);
                k.st(gates, di, decay);
            });
        },
    );
    done(format!("dn_l2_gates_k{}v{}", s.k_heads, s.v_heads), k, 4)
}

/// The gated delta rule, one group per value head, one invocation per value
/// column `j`; the state `S[h]` is `[dk][dv]` f32. In the CPU engine's order:
/// `s *= decay; kv = Σ s·k; δ = (v − kv)·β; s += k⊗δ; o = Σ s·(q·scale)`.
/// Bindings `proj, gates, state, out (f32 [nv·dv])`; groups `v_heads`.
pub fn dn_recurrence(s: DeltaShape, sg: u32) -> Emitted {
    let (dk, dv) = (s.k_dim, s.v_dim);
    let mut k = Kernel::new(dv, sg);
    let proj = k.buffer(0, Elem::Act);
    let gates = k.buffer(1, Elem::Act);
    let state = k.buffer(2, Elem::State);
    let out = k.buffer(3, Elem::Act);
    let qs = k.shared(dk, true);
    let ks = k.shared(dk, true);
    let h = k.flat_group();
    let j = k.local_id();
    let ratio = k.u(s.v_heads / s.k_heads);
    let kh = k.udiv(h, ratio);
    let dkc = k.u(dk);
    let dvc = k.u(dv);
    let key = k.u(s.key());
    let scale = k.f(1.0 / (dk as f32).sqrt());
    let step = k.u(dv);
    k.for_(j, dkc, step, |k, i| {
        let qb = k.imul(kh, dkc);
        let qa = k.iadd(qb, i);
        let q = k.ld(proj, qa);
        let q = k.fmul(q, scale);
        k.sst(qs, i, q);
        let ka = k.iadd(qa, key);
        let kv = k.ld(proj, ka);
        k.sst(ks, i, kv);
    });
    k.barrier();
    let beta = k.ld(gates, h);
    let nv = k.u(s.v_heads);
    let di = k.iadd(h, nv);
    let decay = k.ld(gates, di);
        let decay = if crate::spv::ACT_BF16 { k.exp(decay) } else { decay };
    let v_at = k.u(2 * s.key());
    let hv = k.imul(h, dvc);
    let vi = k.iadd(v_at, hv);
    let vi = k.iadd(vi, j);
    let v = k.ld(proj, vi);
    let sbase = k.u(dk * dv);
    let sbase = k.imul(h, sbase);
    let sbase = k.iadd(sbase, j);
    let zero = k.f(0.0);
    let kv = k.var_f32(zero);
    let zero_u = k.u(0);
    let one_u = k.u(1);
    k.for_(zero_u, dkc, one_u, |k, d| {
        let off = k.imul(d, dvc);
        let at = k.iadd(sbase, off);
        let sv = k.ld(state, at);
        let sv = k.fmul(sv, decay);
        k.st(state, at, sv);
        let kd = k.sld(ks, d);
        let a = k.get(kv);
        let a = k.fma(sv, kd, a);
        k.set(kv, a);
    });
    let kvv = k.get(kv);
    let diff = k.fsub(v, kvv);
    let delta = k.fmul(diff, beta);
    let o = k.var_f32(zero);
    k.for_(zero_u, dkc, one_u, |k, d| {
        let off = k.imul(d, dvc);
        let at = k.iadd(sbase, off);
        let sv = k.ld(state, at);
        let kd = k.sld(ks, d);
        let sv = k.fma(kd, delta, sv);
        k.st(state, at, sv);
        let qd = k.sld(qs, d);
        let a = k.get(o);
        let a = k.fma(sv, qd, a);
        k.set(o, a);
    });
    let ov = k.get(o);
    let oi = k.iadd(hv, j);
    k.st(out, oi, ov);
    done(format!("dn_recurrence_k{}v{}", s.k_heads, s.v_heads), k, 4)
}

/// The gated delta rule with the reduction over `dk` shared: a group holds
/// `cols` value columns of one head, `slices` invocations per column, each
/// owning `dk / slices` rows of the state. The rows are loaded once into
/// registers, decayed, used for `kv`, updated with `k⊗δ` and stored once; the
/// partial sums of `kv` and of `o` are folded per column by slice 0, in slice
/// order. Same bindings as [`dn_recurrence`]; groups `v_heads · dv / cols`.
pub fn dn_recurrence_sliced(s: DeltaShape, sg: u32, cols: u32, slices: u32) -> Emitted {
    let (dk, dv) = (s.k_dim, s.v_dim);
    assert!(dv.is_multiple_of(cols) && dk.is_multiple_of(slices), "cols {cols} / slices {slices} do not divide {dv} / {dk}");
    let rows = dk / slices;
    assert!(rows <= 32, "{rows} state rows per invocation: raise slices");
    let wg = cols * slices;
    let mut k = Kernel::new(wg, sg);
    let proj = k.buffer(0, Elem::Act);
    let gates = k.buffer(1, Elem::Act);
    let state = k.buffer(2, Elem::State);
    let out = k.buffer(3, Elem::Act);
    let qs = k.shared(dk, true);
    let ks = k.shared(dk, true);
    let red = k.shared(wg, true);
    let deltas = k.shared(cols, true);
    let g = k.flat_group();
    let t = k.local_id();
    let blocks = k.u(dv / cols);
    let h = k.udiv(g, blocks);
    let cb = k.umod(g, blocks);
    let colsc = k.u(cols);
    let jl = k.umod(t, colsc);
    let sl = k.udiv(t, colsc);
    let cb_base = k.imul(cb, colsc);
    let j = k.iadd(cb_base, jl);
    let ratio = k.u(s.v_heads / s.k_heads);
    let kh = k.udiv(h, ratio);
    let dkc = k.u(dk);
    let dvc = k.u(dv);
    let key = k.u(s.key());
    let scale = k.f(1.0 / (dk as f32).sqrt());
    let step = k.u(wg);
    k.for_(t, dkc, step, |k, i| {
        let qb = k.imul(kh, dkc);
        let qa = k.iadd(qb, i);
        let q = k.ld(proj, qa);
        let q = k.fmul(q, scale);
        k.sst(qs, i, q);
        let ka = k.iadd(qa, key);
        let kv = k.ld(proj, ka);
        k.sst(ks, i, kv);
    });
    k.barrier();
    let beta = k.ld(gates, h);
    let nv = k.u(s.v_heads);
    let di = k.iadd(h, nv);
    let decay = k.ld(gates, di);
        let decay = if crate::spv::ACT_BF16 { k.exp(decay) } else { decay };
    // This invocation's rows: kd = sl·rows + r.
    let rowsc = k.u(rows);
    let kd0 = k.imul(sl, rowsc);
    let hs = k.u(dk * dv);
    let hbase = k.imul(h, hs);
    let row0 = k.imul(kd0, dvc);
    let base = k.iadd(hbase, row0);
    let base = k.iadd(base, j);
    let mut addrs = Vec::with_capacity(rows as usize);
    let mut svals = Vec::with_capacity(rows as usize);
    let mut kds = Vec::with_capacity(rows as usize);
    let zero = k.f(0.0);
    let mut acc = zero;
    for r in 0..rows {
        let off = k.u(r * dv);
        let at = k.iadd(base, off);
        let sv = k.ld(state, at);
        let sv = k.fmul(sv, decay);
        let rr = k.u(r);
        let kd = k.iadd(kd0, rr);
        let kk = k.sld(ks, kd);
        acc = k.fma(sv, kk, acc);
        addrs.push(at);
        svals.push(sv);
        kds.push(kd);
    }
    let rs = k.imul(sl, colsc);
    let ri = k.iadd(rs, jl);
    k.sst(red, ri, acc);
    k.barrier();
    let zero_u = k.u(0);
    let first = k.ieq(sl, zero_u);
    let v_at = k.u(2 * s.key());
    let hv = k.imul(h, dvc);
    k.if_(first, |k| {
        let mut kv = k.sld(red, jl);
        for x in 1..slices {
            let o = k.u(x * cols);
            let at = k.iadd(o, jl);
            let p = k.sld(red, at);
            kv = k.fadd(kv, p);
        }
        let vi = k.iadd(v_at, hv);
        let vi = k.iadd(vi, j);
        let v = k.ld(proj, vi);
        let diff = k.fsub(v, kv);
        let d = k.fmul(diff, beta);
        k.sst(deltas, jl, d);
    });
    k.barrier();
    let delta = k.sld(deltas, jl);
    let mut o = zero;
    for r in 0..rows as usize {
        let kk = k.sld(ks, kds[r]);
        let sv = k.fma(kk, delta, svals[r]);
        k.st(state, addrs[r], sv);
        let qq = k.sld(qs, kds[r]);
        o = k.fma(sv, qq, o);
    }
    k.sst(red, ri, o);
    k.barrier();
    k.if_(first, |k| {
        let mut sum = k.sld(red, jl);
        for x in 1..slices {
            let off = k.u(x * cols);
            let at = k.iadd(off, jl);
            let p = k.sld(red, at);
            sum = k.fadd(sum, p);
        }
        let oi = k.iadd(hv, j);
        k.st(out, oi, sum);
    });
    done(format!("dn_recurrence_k{}v{}_c{cols}s{slices}", s.k_heads, s.v_heads), k, 4)
}

/// Split-K decode attention, first pass: `splits` groups per query head, each
/// over its share of the `pos + 1` positions. Scores by one subgroup per
/// position (the lanes split `head_dim`, coalesced reads of K), softmax
/// partials (max `m`, sum `l`) and the unnormalized `Σ e·v` per dimension, in
/// f32. Bindings `state, qkv, k_cache, v_cache, scores, partial`; groups
/// `heads · splits`. `partial` = `[heads·splits][hd]` sums, then
/// `[heads·splits][2]` (m, l).
pub fn sdpa_split(s: AttnShape, sg: u32, splits: u32) -> Emitted {
    let hd = s.head_dim;
    let wg = 256;
    assert!(hd.is_multiple_of(sg), "head_dim {hd} over subgroup {sg}");
    let dpl = hd / sg;
    let mut k = Kernel::new(wg, sg);
    let state = k.buffer(0, Elem::U32);
    let qkv = k.buffer(1, Elem::U16);
    let kc = k.buffer(2, Elem::U16);
    let vc = k.buffer(3, Elem::U16);
    let scores = k.buffer(4, Elem::F32);
    k.coherent(scores);
    let partial = k.buffer(5, Elem::F32);
    let scratch = k.shared(k.subgroups() + 1, true);
    let g = k.flat_group();
    let spc = k.u(splits);
    let h = k.udiv(g, spc);
    let sp = k.umod(g, spc);
    let lid = k.local_id();
    let lane = k.lane();
    let sgid = k.subgroup_id();
    let p = pos(&mut k, state);
    let one_u = k.u(1);
    let len = k.iadd(p, one_u);
    // The window's positions `[start, len)` cut in `splits` slices (LFM3's sliding layers); without a window the module is the one
    // it was before LFM3, word for word.
    let (t0, chunk) = if s.window > 0 {
        let start = window_start(&mut k, len, s.window);
        let span = k.isub(len, start);
        let sm1 = k.u(splits - 1);
        let lp = k.iadd(span, sm1);
        let chunk = k.udiv(lp, spc);
        let off = k.imul(sp, chunk);
        (k.iadd(start, off), chunk)
    } else {
        let sm1 = k.u(splits - 1);
        let lp = k.iadd(len, sm1);
        let chunk = k.udiv(lp, spc);
        (k.imul(sp, chunk), chunk)
    };
    let t1 = k.iadd(t0, chunk);
    let short = k.ult(len, t1);
    let t1 = k.select_u(short, len, t1);
    let grp = k.u(s.heads / s.kv_heads);
    let kvh = k.udiv(h, grp);
    let hdc = k.u(hd);
    let q_stride = k.u(s.q_stride());
    let q_base = k.imul(h, q_stride);
    let dplc = k.u(dpl);
    let lane_d = k.imul(lane, dplc);
    let qv: Vec<_> = (0..dpl)
        .map(|e| {
            let ec = k.u(e);
            let d = k.iadd(lane_d, ec);
            let at = k.iadd(q_base, d);
            let qh = k.ld(qkv, at);
            k.half_to_f(qh)
        })
        .collect();
    let cap = k.u(s.capacity);
    let cap_hd = k.u(s.capacity * hd);
    let k_base = k.imul(kvh, cap_hd);
    let row_base = k.imul(h, cap);
    let scale = k.f(s.scale);
    let neg = k.f(f32::MIN);
    let local_max = k.var_f32(neg);
    let ngc = k.u(k.subgroups());
    let first_t = k.iadd(t0, sgid);
    k.for_(first_t, t1, ngc, |k, t| {
        let tr = k.imul(t, hdc);
        let kr = k.iadd(k_base, tr);
        let kr = k.iadd(kr, lane_d);
        let zero = k.f(0.0);
        let mut dot = zero;
        for (e, &q) in qv.iter().enumerate() {
            let ec = k.u(e as u32);
            let at = k.iadd(kr, ec);
            let kh = k.ld(kc, at);
            let kf = k.half_to_f(kh);
            dot = k.fma(q, kf, dot);
        }
        let sum = k.sg_fadd(dot);
        let sc = k.fmul(sum, scale);
        let zero_u = k.u(0);
        let first = k.ieq(lane, zero_u);
        let at = k.iadd(row_base, t);
        k.if_(first, |k| k.st(scores, at, sc));
        let m = k.get(local_max);
        let m = k.fmax(m, sc);
        k.set(local_max, m);
    });
    let m = k.get(local_max);
    let mx = k.wg_reduce(m, scratch, true);
    let zero = k.f(0.0);
    let local_sum = k.var_f32(zero);
    let step = k.u(wg);
    let tl = k.iadd(t0, lid);
    k.for_(tl, t1, step, |k, t| {
        let at = k.iadd(row_base, t);
        let sc = k.ld(scores, at);
        let d = k.fsub(sc, mx);
        let e = k.exp(d);
        k.st(scores, at, e);
        let a = k.get(local_sum);
        let a = k.fadd(a, e);
        k.set(local_sum, a);
    });
    let ls = k.get(local_sum);
    let total = k.wg_reduce(ls, scratch, false);
    let slot = k.imul(h, spc);
    let slot = k.iadd(slot, sp);
    k.for_(lid, hdc, step, |k, d| {
        let zero = k.f(0.0);
        let acc = k.var_f32(zero);
        k.for_(t0, t1, one_u, |k, t| {
            let at = k.iadd(row_base, t);
            let e = k.ld(scores, at);
            let tr = k.imul(t, hdc);
            let vr = k.iadd(k_base, tr);
            let vat = k.iadd(vr, d);
            let vh = k.ld(vc, vat);
            let vf = k.half_to_f(vh);
            let a = k.get(acc);
            let a = k.fma(e, vf, a);
            k.set(acc, a);
        });
        let a = k.get(acc);
        let ob = k.imul(slot, hdc);
        let oat = k.iadd(ob, d);
        k.st(partial, oat, a);
    });
    let zero_u = k.u(0);
    let first = k.ieq(lid, zero_u);
    k.if_(first, |k| {
        let ml0 = k.u(s.heads * splits * hd);
        let two = k.u(2);
        let at = k.imul(slot, two);
        let at = k.iadd(ml0, at);
        k.st(partial, at, mx);
        let at1 = k.iadd(at, one_u);
        k.st(partial, at1, total);
    });
    done(format!("sdpa_split_h{}kv{}d{}_s{splits}{}", s.heads, s.kv_heads, hd, s.tag()), k, 6)
}

/// Split-K decode attention, second pass, one group per head: the partials
/// rescaled to the global max, `o = Σ e^(m_i−M)·o_i / Σ e^(m_i−M)·l_i`, rounded
/// to bf16, then the output gate `bf16(o·σ(gate))`. Bindings `qkv, partial,
/// out`; groups `heads`.
pub fn sdpa_combine(s: AttnShape, sg: u32, splits: u32) -> Emitted {
    sdpa_combine_rows(s, sg, splits, None)
}

/// [`sdpa_combine`] over the rows of a batch with `batch` (Qwen4's QSA rows, `qsa.fuse`): groups `rows · heads`, row `g / heads`
/// its `qkv` row, partial sums (`heads · splits · (hd + 2)` apart, `gemma_rows_kernels::sdpa_split_sel`'s rows) and output row.
/// Per row the same work as [`sdpa_combine`]'s.
pub fn sdpa_combine_rows(s: AttnShape, sg: u32, splits: u32, batch: Option<super::gemma_rows_kernels::CombineRows>) -> Emitted {
    let hd = s.head_dim;
    let wg = 256;
    let mut k = Kernel::new(wg, sg);
    let qkv = k.buffer(0, Elem::U16);
    let partial = k.buffer(1, Elem::F32);
    let out = k.buffer(2, Elem::U16);
    let h = k.flat_group();
    let lid = k.local_id();
    // `batch`: the row and its offsets (none for one row: the SPIR-V of one row is as before).
    let (h, offs) = match batch {
        Some(b) => {
            let hc = k.u(s.heads);
            let row = k.udiv(h, hc);
            let h = k.umod(h, hc);
            let mut o = |stride: u32| {
                let c = k.u(stride);
                k.imul(row, c)
            };
            let offs = (o(b.qkv_row), o(s.heads * splits * (hd + 2)), o(b.out_row));
            (h, Some(offs))
        }
        None => (h, None),
    };
    let add = |k: &mut Kernel, a: Word, i: usize| match offs {
        Some(o) => k.iadd(a, [o.0, o.1, o.2][i]),
        None => a,
    };
    let hdc = k.u(hd);
    let step = k.u(wg);
    let ml0 = s.heads * splits * hd;
    let ms: Vec<_> = (0..splits)
        .map(|i| {
            let sc = k.u(splits);
            let slot = k.imul(h, sc);
            let ic = k.u(i);
            let slot = k.iadd(slot, ic);
            let two = k.u(2);
            let at = k.imul(slot, two);
            let base = k.u(ml0);
            let at = k.iadd(base, at);
            let at = add(&mut k, at, 1);
            let m = k.ld(partial, at);
            let one = k.u(1);
            let at1 = k.iadd(at, one);
            let l = k.ld(partial, at1);
            (slot, m, l)
        })
        .collect();
    let mut mx = ms[0].1;
    for &(_, m, _) in &ms[1..] {
        mx = k.fmax(mx, m);
    }
    let zero = k.f(0.0);
    let mut den = zero;
    let mut ws = Vec::new();
    for &(_, m, l) in &ms {
        let d = k.fsub(m, mx);
        let w = k.exp(d);
        den = k.fma(w, l, den);
        ws.push(w);
    }
    let one = k.f(1.0);
    let inv = k.fdiv(one, den);
    k.for_(lid, hdc, step, |k, d| {
        let zero = k.f(0.0);
        let mut num = zero;
        for (i, &(slot, _, _)) in ms.iter().enumerate() {
            let ob = k.imul(slot, hdc);
            let at = k.iadd(ob, d);
            let at = add(k, at, 1);
            let o = k.ld(partial, at);
            num = k.fma(ws[i], o, num);
        }
        let o = k.fmul(num, inv);
        let o = k.round_half(o);
        let b = if s.gated {
            let two_hd = k.u(2 * hd);
            let q_base = k.imul(h, two_hd);
            let gate_at = k.iadd(q_base, hdc);
            let gate_at = k.iadd(gate_at, d);
            let gate_at = add(k, gate_at, 0);
            let gh = k.ld(qkv, gate_at);
            let gf = k.half_to_f(gh);
            let sgm = k.sigmoid(gf);
            let r = k.fmul(o, sgm);
            k.f_to_half(r)
        } else if s.head_gate {
            let g0 = k.u(s.gate_at());
            let gat = k.iadd(g0, h);
            let gat = add(k, gat, 0);
            head_gate_of(k, qkv, gat, o)
        } else {
            k.f_to_half(o)
        };
        let obase = k.imul(h, hdc);
        let oat = k.iadd(obase, d);
        let oat = add(k, oat, 2);
        k.st(out, oat, b);
    });
    let rows = batch.map_or(String::new(), |b| format!("_rows{}_{}", b.qkv_row, b.out_row));
    done(format!("sdpa_combine_h{}d{}_s{splits}{}{rows}", s.heads, hd, s.tag()), k, 3)
}

/// Gated RMSNorm per value head: `y = bf16(((x·inv)·w)·silu(z))`,
/// `inv = 1/√(Σx²/dv + ε)`, `w` plain (not `1 + w`). Bindings `out (f32),
/// proj (f32, z), w (bf16 [dv]), y (bf16 [nv·dv])`; groups `v_heads`.
pub fn dn_gated_norm(s: DeltaShape, sg: u32) -> Emitted {
    let dv = s.v_dim;
    let mut k = Kernel::new(dv, sg);
    let out = k.buffer(0, Elem::Act);
    let proj = k.buffer(1, Elem::Act);
    let w = k.buffer(2, Elem::U16);
    let y = k.buffer(3, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let h = k.flat_group();
    let j = k.local_id();
    let dvc = k.u(dv);
    let hv = k.imul(h, dvc);
    let at = k.iadd(hv, j);
    let x = k.ld(out, at);
    let x2 = k.fmul(x, x);
    let ss = k.wg_reduce(x2, scratch, false);
    let inv_d = k.f(1.0 / dv as f32);
    let e = k.f(s.eps);
    let m = k.fmul(ss, inv_d);
    let m = k.fadd(m, e);
    let r = k.sqrt(m);
    let one = k.f(1.0);
    let inv = k.fdiv(one, r);
    let wh = k.ld(w, j);
    let wf = k.half_to_f(wh);
    let z_at = k.u(s.z_at());
    let zi = k.iadd(z_at, at);
    let z = k.ld(proj, zi);
    let sz = k.sigmoid(z);
    // Qwen4: `σ(z)`; else `silu(z)`.
    let gate = if s.gate_sigmoid { sz } else { k.fmul(z, sz) };
    let n = k.fmul(x, inv);
    let n = k.fmul(n, wf);
    let o = k.fmul(n, gate);
    let b = k.f_to_half(o);
    k.st(y, at, b);
    done(format!("dn_gated_norm_v{}{}", s.v_heads, if s.gate_sigmoid { "_sig" } else { "" }), k, 4)
}

// ── head ─────────────────────────────────────────────────────────────────────

/// Elements of the logits each argmax group scans.
pub const ARGMAX_CHUNK: u32 = 4096;

/// First pass: each group finds the largest logit of its chunk and its first
/// index. Bindings `logits (bf16), partial (u32 [2·groups])`; groups
/// `ceil(n / ARGMAX_CHUNK)`.
pub fn argmax_partial(n: u32, sg: u32) -> Emitted {
    let wg = 256;
    let mut k = Kernel::new(wg, sg);
    let logits = k.buffer(0, Elem::U16);
    let partial = k.buffer(1, Elem::U32);
    let fscratch = k.shared(k.subgroups() + 1, true);
    let uscratch = k.shared(k.subgroups() + 1, false);
    let g = k.flat_group();
    let lid = k.local_id();
    let chunk = k.u(ARGMAX_CHUNK);
    let first_i = k.imul(g, chunk);
    let start = k.iadd(first_i, lid);
    let end = k.iadd(first_i, chunk);
    let nn = k.u(n);
    let lt = k.ult(end, nn);
    let end = k.select_u(lt, end, nn);
    let step = k.u(wg);
    let neg = k.f(f32::NEG_INFINITY);
    let best = k.var_f32(neg);
    let none = k.u(u32::MAX);
    let best_i = k.var_u32(none);
    k.for_(start, end, step, |k, i| {
        let h = k.ld(logits, i);
        let v = k.half_to_f(h);
        let b = k.get(best);
        let better = k.fgt(v, b);
        k.if_(better, |k| {
            k.set(best, v);
            k.set(best_i, i);
        });
    });
    let b = k.get(best);
    let m = k.wg_reduce(b, fscratch, true);
    let bi = k.get(best_i);
    let is_max = k.feq(b, m);
    let cand = k.select_u(is_max, bi, none);
    let idx = k.wg_umin(cand, uscratch);
    let zero = k.u(0);
    let first = k.ieq(lid, zero);
    k.if_(first, |k| {
        let two = k.u(2);
        let at = k.imul(g, two);
        let mb = k.f_to_bits(m);
        k.st(partial, at, mb);
        let one = k.u(1);
        let at1 = k.iadd(at, one);
        k.st(partial, at1, idx);
    });
    done(format!("argmax_partial_{n}"), k, 2)
}

/// Second pass, one group: the best of the partials (first index on a tie),
/// into `state[ARGMAX]`. Bindings `partial, state`.
pub fn argmax_final(groups: u32, sg: u32) -> Emitted {
    let wg = 256;
    let mut k = Kernel::new(wg, sg);
    let partial = k.buffer(0, Elem::U32);
    let state = k.buffer(1, Elem::U32);
    let fscratch = k.shared(k.subgroups() + 1, true);
    let uscratch = k.shared(k.subgroups() + 1, false);
    let lid = k.local_id();
    let gc = k.u(groups);
    let step = k.u(wg);
    let neg = k.f(f32::NEG_INFINITY);
    let best = k.var_f32(neg);
    let none = k.u(u32::MAX);
    let best_i = k.var_u32(none);
    k.for_(lid, gc, step, |k, g| {
        let two = k.u(2);
        let at = k.imul(g, two);
        let vb = k.ld(partial, at);
        let v = k.bits_to_f(vb);
        let one = k.u(1);
        let at1 = k.iadd(at, one);
        let i = k.ld(partial, at1);
        let b = k.get(best);
        let better = k.fgt(v, b);
        k.if_(better, |k| {
            k.set(best, v);
            k.set(best_i, i);
        });
    });
    let b = k.get(best);
    let m = k.wg_reduce(b, fscratch, true);
    let bi = k.get(best_i);
    let is_max = k.feq(b, m);
    let cand = k.select_u(is_max, bi, none);
    let idx = k.wg_umin(cand, uscratch);
    let zero = k.u(0);
    let first = k.ieq(lid, zero);
    k.if_(first, |k| {
        let at = k.u(STATE_ARGMAX);
        k.st(state, at, idx);
    });
    done(format!("argmax_final_{groups}"), k, 2)
}

pub fn argmax_groups(n: u32) -> u32 {
    n.div_ceil(ARGMAX_CHUNK)
}

/// Every kernel of a model at Qwen3.5-0.8B's shapes, for an offline check of
/// the emitted modules (`spirv-val`) without a device.
pub fn all_of_0_8b(sg: u32) -> Vec<Emitted> {
    let attn = AttnShape::QWEN35_0_8B;
    let delta = DeltaShape::QWEN35_0_8B;
    let (h, i, vocab) = (1024, 3584, 248320);
    vec![
        selftest(sg),
        embed(h, sg),
        rmsnorm(h, 1e-6, true, sg),
        matvec(h, 2 * i, Out::Bf16, sg, 1),
        swiglu(i, sg),
        matvec(i, h, Out::Residual, sg, 1),
        matvec(h, attn.qkv_width(), Out::Bf16, sg, 2),
        qk_rope_append(attn, sg),
        sdpa_decode(attn, sg),
        matvec(attn.heads * attn.head_dim, h, Out::Residual, sg, 2),
        matvec(h, delta.proj_width(), Out::F32, sg, 4),
        dn_conv(delta, sg),
        dn_l2_gates(delta, sg),
        dn_recurrence(delta, sg),
        dn_recurrence_sliced(delta, sg, 32, 8),
        sdpa_split(attn, sg, 8),
        sdpa_combine(attn, sg, 8),
        dn_gated_norm(delta, sg),
        matvec(delta.value(), h, Out::Residual, sg, 4),
        matvec(h, vocab, Out::Bf16, sg, 1),
        matvec_ro(h, vocab, Out::Bf16, sg, 1, 1),
        matvec_ro(2048, h, Out::Residual, sg, 1, 2),
        matvec_pre_ro(h, 2 * i, Out::Bf16, sg, 1, Pre::Norm { eps: 1e-6, plus_one: true }, 3),
        matvec_pre(h, 2 * i, Out::Bf16, sg, 1, Pre::Norm { eps: 1e-6, plus_one: true }),
        matvec_pre(i, h, Out::Residual, sg, 2, Pre::SwiGlu),
        dn_conv_l2_gates(delta, sg),
        matvec_pre(delta.value(), h, Out::Residual, sg, 1, Pre::GatedNorm { eps: 1e-6, v_dim: 128, z_at: delta.z_at(), sig: false }),
        argmax_partial(vocab, sg),
        argmax_final(argmax_groups(vocab), sg),
    ]
}

// ── test kernel ──────────────────────────────────────────────────────────────

/// `out[i] = 2·in[i] + 1` and the workgroup sums of `in` into `sums[group]`:
/// the first emitted module, to check the emitter, the subgroup and workgroup
/// reductions on a device. Bindings `in (f32), out (f32), sums (f32)`.
/// The engine's 16-bit conversions, as every kernel emits them: word `i < words`
/// of binding 0 holds two 16-bit values, widened to f32 into binding 1 (low then
/// high); value `i` of binding 2 (f32) is rounded to the 16-bit format into
/// binding 3 (low 16 bits of a u32). Checked by the probe against the host's
/// `half16`, exhaustively for the widening.
pub fn half_selftest(words: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(256, sg);
    let packed = k.buffer(0, Elem::U32);
    let widened = k.buffer(1, Elem::F32);
    let floats = k.buffer(2, Elem::F32);
    let rounded = k.buffer(3, Elem::U32);
    let i = k.global_id();
    let wc = k.u(words);
    let in_words = k.ult(i, wc);
    k.if_(in_words, |k| {
        let w = k.ld(packed, i);
        let lo = k.lo_f(w);
        let hi = k.hi_f(w);
        let two = k.u(2);
        let at = k.imul(i, two);
        k.st(widened, at, lo);
        let one = k.u(1);
        let at1 = k.iadd(at, one);
        k.st(widened, at1, hi);
    });
    let x = k.ld(floats, i);
    let h = k.f_to_half(x);
    k.st(rounded, i, h);
    done("half_selftest", k, 4)
}

pub fn selftest(sg: u32) -> Emitted {
    let wg = 256;
    let mut k = Kernel::new(wg, sg);
    let input = k.buffer(0, Elem::F32);
    let out = k.buffer(1, Elem::F32);
    let sums = k.buffer(2, Elem::F32);
    let scratch = k.shared(k.subgroups() + 1, true);
    let i = k.global_id();
    let x = k.ld(input, i);
    let two = k.f(2.0);
    let one = k.f(1.0);
    let y = k.fma(x, two, one);
    k.st(out, i, y);
    let s = k.wg_reduce(x, scratch, false);
    let lid = k.local_id();
    let zero = k.u(0);
    let first = k.ieq(lid, zero);
    let g = k.flat_group();
    k.if_(first, |k| k.st(sums, g, s));
    done("selftest", k, 3)
}

// ── Mamba2 (Granite 4), in the DeltaNet's places ─────────────────────────────
//
// The fused projection holds `[C | B | x | z | dt | zeros]` in the DeltaNet's columns `[q | k | v | z | a | b]`
// (`model::adapt` reorders the conv's channels). The order of the operations is herbert-jit-q4's.

/// The causal conv of the `conv_dim` channels with their biases, then SiLU, as [`dn_conv`]. Bindings `proj, conv_state,
/// w, bias (f32)`; groups `ceil(conv_dim / 256)`.
pub fn mb_conv(s: DeltaShape, sg: u32) -> Emitted {
    let kk = s.conv;
    let mut k = Kernel::new(256, sg);
    let proj = k.buffer(0, Elem::Act);
    let st = k.buffer(1, Elem::Act);
    let w = k.buffer(2, Elem::U16);
    let bias = k.buffer(3, Elem::F32);
    let c = k.global_id();
    let ch = k.u(s.conv_dim());
    let inside = k.ult(c, ch);
    k.if_(inside, |k| {
        let kc = k.u(kk);
        let base = k.imul(c, kc);
        let x = k.ld(proj, c);
        let zero = k.f(0.0);
        let mut acc = zero;
        let mut shifted = Vec::new();
        for j in 0..kk {
            let v = if j + 1 < kk {
                let jn = k.u(j + 1);
                let at = k.iadd(base, jn);
                k.ld(st, at)
            } else {
                x
            };
            shifted.push(v);
        }
        for (j, &v) in shifted.iter().enumerate() {
            let jc = k.u(j as u32);
            let at = k.iadd(base, jc);
            k.st(st, at, v);
            let wh = k.ld(w, at);
            let wf = k.half_to_f(wh);
            let p = k.fmul(wf, v);
            acc = k.fadd(acc, p);
        }
        let b = k.ld(bias, c);
        let acc = k.fadd(acc, b);
        let sgm = k.sigmoid(acc);
        let y = k.fmul(acc, sgm);
        k.st(proj, c, y);
    });
    done(format!("mb_conv_{}x{kk}", s.conv_dim()), k, 4)
}

/// The step `dt = softplus(a + dt_bias)` (`a` itself above twenty) into the gates' first half, and its decay
/// `exp(−exp(a_log)·dt)` into the second (its log with the `bf16` feature, as [`dn_l2_gates`]). Bindings
/// `proj, a_log, dt_bias, gates`; one group.
pub fn mb_gates(s: DeltaShape, sg: u32) -> Emitted {
    let wg = 256;
    let mut k = Kernel::new(wg, sg);
    let proj = k.buffer(0, Elem::Act);
    let a_log = k.buffer(1, Elem::F32);
    let dt_bias = k.buffer(2, Elem::F32);
    let gates = k.buffer(3, Elem::Act);
    let lid = k.local_id();
    let nv = k.u(s.v_heads);
    let step = k.u(wg);
    k.for_(lid, nv, step, |k, i| {
        let a_at = k.u(s.a_at());
        let ai = k.iadd(a_at, i);
        let a = k.ld(proj, ai);
        let bias = k.ld(dt_bias, i);
        let x = k.fadd(a, bias);
        let ex = k.exp(x);
        let one = k.f(1.0);
        let l = k.fadd(one, ex);
        let sp = k.log(l);
        let twenty = k.f(20.0);
        let big = k.fgt(x, twenty);
        let dt = k.select_f(big, x, sp);
        let al = k.ld(a_log, i);
        let ea = k.exp(al);
        let neg = k.fneg(ea);
        let prod = k.fmul(neg, dt);
        let decay = if crate::spv::ACT_BF16 { prod } else { k.exp(prod) };
        k.st(gates, i, dt);
        let di = k.iadd(i, nv);
        k.st(gates, di, decay);
    });
    done(format!("mb_gates_v{}", s.v_heads), k, 4)
}

/// The recurrence of one head (a group, one invocation a value lane), without the delta rule: for each `kd`,
/// `s ← s·decay + (B[kd]·dt)·x`, `y += s·C[kd]`; then `y += x·D[head]`. Bindings `proj, gates, state, out, d (f32)`;
/// groups `v_heads`.
pub fn mb_recurrence(s: DeltaShape, sg: u32) -> Emitted {
    let (dk, dv) = (s.k_dim, s.v_dim);
    let mut k = Kernel::new(dv, sg);
    let proj = k.buffer(0, Elem::Act);
    let gates = k.buffer(1, Elem::Act);
    let state = k.buffer(2, Elem::State);
    let out = k.buffer(3, Elem::Act);
    let dskip = k.buffer(4, Elem::F32);
    let cs = k.shared(dk, true);
    let bs = k.shared(dk, true);
    let h = k.flat_group();
    let j = k.local_id();
    let ratio = k.u(s.v_heads / s.k_heads);
    let kh = k.udiv(h, ratio);
    let dkc = k.u(dk);
    let dvc = k.u(dv);
    let key = k.u(s.key());
    let step = k.u(dv);
    let dt = k.ld(gates, h);
    k.for_(j, dkc, step, |k, i| {
        let cb = k.imul(kh, dkc);
        let ca = k.iadd(cb, i);
        let c = k.ld(proj, ca);
        k.sst(cs, i, c);
        let ba = k.iadd(ca, key);
        let b = k.ld(proj, ba);
        let db = k.fmul(b, dt);
        k.sst(bs, i, db);
    });
    k.barrier();
    let nv = k.u(s.v_heads);
    let di = k.iadd(h, nv);
    let decay = k.ld(gates, di);
    let decay = if crate::spv::ACT_BF16 { k.exp(decay) } else { decay };
    let x_at = k.u(2 * s.key());
    let hv = k.imul(h, dvc);
    let xi = k.iadd(x_at, hv);
    let xi = k.iadd(xi, j);
    let x = k.ld(proj, xi);
    let sbase = k.u(dk * dv);
    let sbase = k.imul(h, sbase);
    let sbase = k.iadd(sbase, j);
    let zero = k.f(0.0);
    let o = k.var_f32(zero);
    let zero_u = k.u(0);
    let one_u = k.u(1);
    k.for_(zero_u, dkc, one_u, |k, d| {
        let off = k.imul(d, dvc);
        let at = k.iadd(sbase, off);
        let sv = k.ld(state, at);
        let sv = k.fmul(sv, decay);
        let db = k.sld(bs, d);
        let p = k.fmul(db, x);
        let sv = k.fadd(sv, p);
        k.st(state, at, sv);
        let c = k.sld(cs, d);
        let a = k.get(o);
        let a = k.fma(sv, c, a);
        k.set(o, a);
    });
    let ov = k.get(o);
    let dh = k.ld(dskip, h);
    let ov = k.fma(x, dh, ov);
    let oi = k.iadd(hv, j);
    k.st(out, oi, ov);
    done(format!("mb_recurrence_k{}v{}", s.k_heads, s.v_heads), k, 5)
}

/// The gated norm over the whole row (`GraniteMoeHybridRMSNormGated`): `g = y · silu(z)`, `inv = 1/√(Σg²/width + ε)`,
/// `bf16(w · (g · inv))`. Bindings `out (y), proj (z), w (bf16 [width]), y (bf16)`; one group.
pub fn mb_gated_norm(s: DeltaShape, sg: u32) -> Emitted {
    let width = s.value();
    let wg = 256;
    let mut k = Kernel::new(wg, sg);
    let out = k.buffer(0, Elem::Act);
    let proj = k.buffer(1, Elem::Act);
    let w = k.buffer(2, Elem::U16);
    let y = k.buffer(3, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let lid = k.local_id();
    let n = k.u(width);
    let step = k.u(wg);
    let z_at = k.u(s.z_at());
    let gated = |k: &mut Kernel, i: Word| {
        let x = k.ld(out, i);
        let zi = k.iadd(z_at, i);
        let z = k.ld(proj, zi);
        let sz = k.sigmoid(z);
        let silu = k.fmul(z, sz);
        k.fmul(x, silu)
    };
    let zero = k.f(0.0);
    let local = k.var_f32(zero);
    k.for_(lid, n, step, |k, i| {
        let g = gated(k, i);
        let g2 = k.fmul(g, g);
        let a = k.get(local);
        let a = k.fadd(a, g2);
        k.set(local, a);
    });
    let ls = k.get(local);
    let ss = k.wg_reduce(ls, scratch, false);
    let inv_d = k.f(1.0 / width as f32);
    let e = k.f(s.eps);
    let m = k.fmul(ss, inv_d);
    let m = k.fadd(m, e);
    let r = k.sqrt(m);
    let one = k.f(1.0);
    let inv = k.fdiv(one, r);
    k.for_(lid, n, step, |k, i| {
        let g = gated(k, i);
        let gn = k.fmul(g, inv);
        let wh = k.ld(w, i);
        let wf = k.half_to_f(wh);
        let o = k.fmul(wf, gn);
        let b = k.f_to_half(o);
        k.st(y, i, b);
    });
    done(format!("mb_gated_norm_{width}"), k, 4)
}

// ── LFM2's gated short conv, in the DeltaNet's places ────────────────────────
//
// The projection holds `[B | C | x]` (`h` each) in the DeltaNet's `[q | k | v]` columns; herbert-metal-q4's `sconv_step`,
// mlx-lm's `ShortConv`, transformers' `Lfm2ShortConv.slow_forward`.

/// One decode step of LFM2's short conv: for channel `c`, `bx = h(B·x)`, the `l` taps over the conv state (the `l − 1`
/// previous `bx`, oldest first) then `bx`, summed in f32 in that order, `y = h(C·h(Σ w·v))` (`h` the 16-bit rounding); the
/// state shifted by one with `bx` last. Bindings `proj (act), conv_state (16-bit [h][l − 1]), conv_w (16-bit [h][l]), y
/// (16-bit [h])`; groups `ceil(h / 256)`.
pub fn sconv_step(h: u32, l: u32, sg: u32) -> Emitted {
    assert!(l >= 2);
    let mut k = Kernel::new(256, sg);
    let proj = k.buffer(0, Elem::Act);
    let st = k.buffer(1, Elem::U16);
    let w = k.buffer(2, Elem::U16);
    let y = k.buffer(3, Elem::U16);
    let c = k.global_id();
    let hc = k.u(h);
    let inside = k.ult(c, hc);
    k.if_(inside, |k| {
        let bf = k.ld(proj, c);
        let ca = k.iadd(c, hc);
        let cf = k.ld(proj, ca);
        let h2 = k.u(2 * h);
        let xa = k.iadd(c, h2);
        let xf = k.ld(proj, xa);
        let bx = k.fmul(bf, xf);
        let bxh = k.f_to_half(bx);
        let bxr = k.half_to_f(bxh);
        let lm = k.u(l - 1);
        let sbase = k.imul(c, lm);
        let lc = k.u(l);
        let wbase = k.imul(c, lc);
        let mut taps = Vec::new();
        for j in 0..l - 1 {
            let jc = k.u(j);
            let at = k.iadd(sbase, jc);
            taps.push(k.ld(st, at));
        }
        let mut acc = k.f(0.0);
        for j in 0..l {
            let v = if j + 1 < l { k.half_to_f(taps[j as usize]) } else { bxr };
            let jc = k.u(j);
            let at = k.iadd(wbase, jc);
            let wh = k.ld(w, at);
            let wf = k.half_to_f(wh);
            acc = k.fma(v, wf, acc);
        }
        for j in 0..l - 1 {
            let v = if j + 2 < l { taps[j as usize + 1] } else { bxh };
            let jc = k.u(j);
            let at = k.iadd(sbase, jc);
            k.st(st, at, v);
        }
        let conv = k.round_half(acc);
        let yv = k.fmul(cf, conv);
        let yh = k.f_to_half(yv);
        k.st(y, c, yh);
    });
    done(format!("sconv_step_{h}x{l}"), k, 4)
}
