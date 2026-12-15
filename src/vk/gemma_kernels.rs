//! The kernels Gemma-4 adds to the Qwen3.5 set: the embedding scaled in bf16,
//! the norm followed by the residual add, the per-head norm with RoPE and the
//! K/V cache write, the attention with a sliding window and a scale of 1, the
//! GeLU(tanh) gate, the per-layer input branch, the logit soft cap.
//!
//! Every kernel rounds to bf16 where the Hugging Face module does, so that a
//! step reproduces the reference operation by operation: a norm computes in
//! f32 and rounds once at its output; a product of two bf16 tensors rounds at
//! each op. The projections are the Qwen3.5 `matvec`.

use super::kernels::{done, pos};
use super::types::Emitted;
use crate::spv::{Elem, Kernel};

const WG: u32 = 256;

/// `x = bf16(table[token] · scale)`, `scale` itself a bf16 (the reference
/// multiplies a bf16 embedding by `bf16(√hidden)`); or, when `state[2]` is
/// `r + 1`, row `r` of the image features, as they are. Bindings
/// `state, table, x, image`.
pub fn embed_scaled(hidden: u32, scale: f32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let state = k.buffer(0, Elem::U32);
    let table = k.buffer(1, Elem::U16);
    let x = k.buffer(2, Elem::U16);
    let image = k.buffer(3, Elem::U16);
    let i = k.global_id();
    let n = k.u(hidden);
    let inside = k.ult(i, n);
    k.if_(inside, |k| {
        let t = k.u(crate::vk::types::STATE_TOKEN);
        let token = k.ld(state, t);
        let row = k.imul(token, n);
        let at = k.iadd(row, i);
        let h = k.ld(table, at);
        let f = k.half_to_f(h);
        let s = k.f(scale);
        let o = k.fmul(f, s);
        let b = k.f_to_half(o);
        let two = k.u(2);
        let flag = k.ld(state, two);
        let zero = k.u(0);
        let is_zero = k.ieq(flag, zero);
        let is_image = k.b_not(is_zero);
        let one = k.u(1);
        let r = k.isub(flag, one);
        let r = k.select_u(is_image, r, zero);
        let rr = k.imul(r, n);
        let iat = k.iadd(rr, i);
        let ih = k.ld(image, iat);
        let out = k.select_u(is_image, ih, b);
        k.st(x, i, out);
    });
    done(format!("g_embed_{hidden}"), k, 4)
}

/// The row of `table[token]` from a table cut by rows into buffers of `parts[p]` rows each (the whole table passes
/// `maxStorageBufferRange`, Intel's Windows driver: 1 023 MiB): every part is read at its clamped row and the part that holds
/// the token is kept; the arithmetic is [`embed_scaled`]'s. Bindings `state, table₀, x, image, table₁, …`.
pub fn embed_scaled_split(hidden: u32, scale: f32, sg: u32, parts: &[u32]) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let state = k.buffer(0, Elem::U32);
    let first = k.buffer(1, Elem::U16);
    let x = k.buffer(2, Elem::U16);
    let image = k.buffer(3, Elem::U16);
    let mut tables = vec![first];
    for p in 1..parts.len() {
        tables.push(k.buffer(3 + p as u32, Elem::U16));
    }
    let i = k.global_id();
    let n = k.u(hidden);
    let inside = k.ult(i, n);
    k.if_(inside, |k| {
        let t = k.u(crate::vk::types::STATE_TOKEN);
        let token = k.ld(state, t);
        let h = split_row(k, &tables, parts, token, n, i);
        let f = k.half_to_f(h);
        let s = k.f(scale);
        let o = k.fmul(f, s);
        let b = k.f_to_half(o);
        let two = k.u(2);
        let flag = k.ld(state, two);
        let zero = k.u(0);
        let is_zero = k.ieq(flag, zero);
        let is_image = k.b_not(is_zero);
        let one = k.u(1);
        let r = k.isub(flag, one);
        let r = k.select_u(is_image, r, zero);
        let rr = k.imul(r, n);
        let iat = k.iadd(rr, i);
        let ih = k.ld(image, iat);
        let out = k.select_u(is_image, ih, b);
        k.st(x, i, out);
    });
    let sizes: Vec<String> = parts.iter().map(|p| p.to_string()).collect();
    done(format!("g_embed_{hidden}_split_{}", sizes.join("_")), k, 3 + parts.len() as u32)
}

/// Element `col` of row `token` of a table cut by rows into `tables` of `parts[p]` rows: each part read at the row clamped to
/// it (row 0 outside), the value of the part that holds the row selected.
pub(crate) fn split_row(k: &mut Kernel, tables: &[crate::spv::Buf], parts: &[u32], token: u32, n: u32, col: u32) -> u32 {
    let zero = k.u(0);
    let mut base = 0u32;
    let mut value = None;
    for (p, &rows) in parts.iter().enumerate() {
        let b = k.u(base);
        let local = k.isub(token, b);
        let count = k.u(rows);
        let held = k.ult(local, count);
        let row = k.select_u(held, local, zero);
        let at = k.imul(row, n);
        let at = k.iadd(at, col);
        let v = k.ld(tables[p], at);
        value = Some(match value {
            None => v,
            Some(prev) => k.select_u(held, v, prev),
        });
        base += rows;
    }
    value.expect("at least one part")
}

/// `x = bf16(x + bf16(rmsnorm(a)·w))`, then `x = bf16(x · s)` with `scalar`.
/// Bindings `a, w, x` and, with `scalar`, `s` (one bf16); one group.
pub fn rmsnorm_add(d: u32, eps: f32, scalar: bool, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let a = k.buffer(0, Elem::U16);
    let w = k.buffer(1, Elem::U16);
    let x = k.buffer(2, Elem::U16);
    let s = if scalar { Some(k.buffer(3, Elem::U16)) } else { None };
    let scratch = k.shared(k.subgroups() + 1, true);
    let lid = k.local_id();
    let (_dn, _step) = (k.u(d), k.u(WG));
    let zero = k.f(0.0);
    let acc = k.var_f32(zero);
    k.norm_for(lid, d, WG, |k, i| {
        let h = k.ld(a, i);
        let v = k.half_to_f(h);
        let c = k.get(acc);
        let n = k.fma(v, v, c);
        k.set(acc, n);
    });
    let c = k.get(acc);
    let ss = k.wg_reduce(c, scratch, false);
    let inv_d = k.f(1.0 / d as f32);
    let e = k.f(eps);
    let m = k.fmul(ss, inv_d);
    let m = k.fadd(m, e);
    let r = k.sqrt(m);
    let one = k.f(1.0);
    let inv = k.fdiv(one, r);
    k.norm_for(lid, d, WG, |k, i| {
        let h = k.ld(a, i);
        let v = k.half_to_f(h);
        let wh = k.ld(w, i);
        let wf = k.half_to_f(wh);
        let n = k.fmul(v, inv);
        let o = k.fmul(n, wf);
        let y = k.round_half(o);
        let xh = k.ld(x, i);
        let xf = k.half_to_f(xh);
        let sum = k.fadd(xf, y);
        let mut out = k.round_half(sum);
        if let Some(s) = s {
            let z = k.u(0);
            let sh = k.ld(s, z);
            let sf = k.half_to_f(sh);
            out = k.fmul(out, sf);
        }
        let b = k.f_to_half(out);
        k.st(x, i, b);
    });
    done(format!("g_rmsnorm_add_{d}{}{}", if scalar { "_s" } else { "" }, Kernel::norm_tag(d, WG)), k, if scalar { 4 } else { 3 })
}

/// What a head norm does after the norm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadOut {
    /// RoPE, written at `[head][0..hd]` of `dst` (the query).
    Rope,
    /// RoPE, written into a K/V cache `[kv_head][capacity][hd]` at the position.
    RopeCache,
    /// No RoPE, into a cache (the value: a norm without weight).
    Cache,
}

/// RMSNorm per head over `hd` (with the weight `[hd]`, or none), RoPE as
/// `rotate_half` with the bf16 `cos`/`sin` tables `[capacity][hd/2]`, and the
/// cache write. One group per head. Bindings `state, src, [w], [cos, sin], dst`.
pub fn head_norm(heads: u32, hd: u32, eps: f32, with_w: bool, out: HeadOut, capacity: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let state = k.buffer(0, Elem::U32);
    let src = k.buffer(1, Elem::U16);
    let mut b = 2;
    let w = if with_w {
        b += 1;
        Some(k.buffer(b - 1, Elem::U16))
    } else {
        None
    };
    let rope = out != HeadOut::Cache;
    let tables = if rope {
        let c = k.buffer(b, Elem::U16);
        let s = k.buffer(b + 1, Elem::U16);
        b += 2;
        Some((c, s))
    } else {
        None
    };
    let dst = k.buffer(b, Elem::U16);
    b += 1;
    let scratch = k.shared(k.subgroups() + 1, true);
    let normed = k.shared(hd, true);
    let h = k.flat_group();
    let lid = k.local_id();
    let p = pos(&mut k, state);
    let (hdc, step) = (k.u(hd), k.u(WG));
    let base = k.imul(h, hdc);
    let zero = k.f(0.0);
    let acc = k.var_f32(zero);
    k.for_(lid, hdc, step, |k, d| {
        let at = k.iadd(base, d);
        let v = k.ld(src, at);
        let f = k.half_to_f(v);
        let c = k.get(acc);
        let n = k.fma(f, f, c);
        k.set(acc, n);
    });
    let c = k.get(acc);
    let ss = k.wg_reduce(c, scratch, false);
    let inv_d = k.f(1.0 / hd as f32);
    let e = k.f(eps);
    let m = k.fmul(ss, inv_d);
    let m = k.fadd(m, e);
    let r = k.sqrt(m);
    let one = k.f(1.0);
    let inv = k.fdiv(one, r);
    // The destination of element `d` of this head.
    let cap_hd = k.u(capacity * hd);
    let cache_at = |k: &mut Kernel, d: rspirv::spirv::Word| {
        let head_base = k.imul(h, cap_hd);
        let row = k.imul(p, hdc);
        let t = k.iadd(head_base, row);
        k.iadd(t, d)
    };
    k.for_(lid, hdc, step, |k, d| {
        let at = k.iadd(base, d);
        let v = k.ld(src, at);
        let f = k.half_to_f(v);
        let mut n = k.fmul(f, inv);
        if let Some(w) = w {
            let wh = k.ld(w, d);
            let wf = k.half_to_f(wh);
            n = k.fmul(n, wf);
        }
        if rope {
            let n = k.round_half(n);
            k.sst(normed, d, n);
        } else {
            let bf = k.f_to_half(n);
            let to = cache_at(k, d);
            k.st(dst, to, bf);
        }
    });
    if let Some((cos, sin)) = tables {
        k.barrier();
        let half = hd / 2;
        let halfc = k.u(half);
        k.for_(lid, halfc, step, |k, i| {
            let lo = k.sld(normed, i);
            let ih = k.iadd(i, halfc);
            let hi = k.sld(normed, ih);
            let row = k.imul(p, halfc);
            let at = k.iadd(row, i);
            let ch = k.ld(cos, at);
            let sh = k.ld(sin, at);
            let c = k.half_to_f(ch);
            let s = k.half_to_f(sh);
            // rotate_half(x) = [-x2, x1]; x·cos + rotate_half(x)·sin, each product rounded.
            let lc = k.fmul(lo, c);
            let lc = k.round_half(lc);
            let hc = k.fmul(hi, c);
            let hc = k.round_half(hc);
            let hs = k.fmul(hi, s);
            let hs = k.round_half(hs);
            let ls = k.fmul(lo, s);
            let ls = k.round_half(ls);
            let first = k.fsub(lc, hs);
            let second = k.fadd(hc, ls);
            let (a, bb) = (k.f_to_half(first), k.f_to_half(second));
            let (ia, ib) = if out == HeadOut::Rope {
                let o = k.iadd(base, i);
                let o2 = k.iadd(base, ih);
                (o, o2)
            } else {
                (cache_at(k, i), cache_at(k, ih))
            };
            k.st(dst, ia, a);
            k.st(dst, ib, bb);
        });
    }
    let _ = heads;
    done(format!("g_head_norm_{hd}_{}{}_c{capacity}", if with_w { "w" } else { "n" }, match out { HeadOut::Rope => "q", HeadOut::RopeCache => "k", HeadOut::Cache => "v" }), k, b)
}

/// Decode attention of one token, scale 1 (the norms carry the scale), the
/// last `window` positions only when `window > 0`. K/V caches
/// `[kv_head][capacity][hd]`. One group per query head. Bindings
/// `state, q, k_cache, v_cache, scores (f32), out`.
pub fn sdpa(heads: u32, kv_heads: u32, hd: u32, capacity: u32, window: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let state = k.buffer(0, Elem::U32);
    let q = k.buffer(1, Elem::U16);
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
    let causal = k.iadd(p, one_u);
    // A sliding layer lets the tokens of an image see their whole group
    // (`state[3]`, the end of the visible range); a full layer stays causal.
    let len = if window > 0 {
        let three = k.u(3);
        let vis = k.ld(state, three);
        let lt = k.ult(causal, vis);
        k.select_u(lt, vis, causal)
    } else {
        causal
    };
    let start = if window > 0 {
        let wc = k.u(window);
        let over = k.ult(wc, causal);
        let s = k.isub(causal, wc);
        let z = k.u(0);
        k.select_u(over, s, z)
    } else {
        k.u(0)
    };
    let group = k.u(heads / kv_heads);
    let kvh = k.udiv(h, group);
    let hdc = k.u(hd);
    let q_base = k.imul(h, hdc);
    let step = k.u(WG);
    k.for_(lid, hdc, step, |k, d| {
        let at = k.iadd(q_base, d);
        let qh = k.ld(q, at);
        let qf = k.half_to_f(qh);
        k.sst(qs, d, qf);
    });
    k.barrier();
    let cap = k.u(capacity);
    let cap_hd = k.u(capacity * hd);
    let kv_base = k.imul(kvh, cap_hd);
    let row_base = k.imul(h, cap);
    let neg = k.f(f32::MIN);
    let local_max = k.var_f32(neg);
    let begin = k.iadd(start, lid);
    k.for_(begin, len, step, |k, t| {
        let tr = k.imul(t, hdc);
        let kr = k.iadd(kv_base, tr);
        let zero = k.f(0.0);
        let dot = k.var_f32(zero);
        let zero_u = k.u(0);
        let one = k.u(1);
        k.for_(zero_u, hdc, one, |k, d| {
            let at = k.iadd(kr, d);
            let kh = k.ld(kc, at);
            let kf = k.half_to_f(kh);
            let qv = k.sld(qs, d);
            let a = k.get(dot);
            let a = k.fma(qv, kf, a);
            k.set(dot, a);
        });
        let sc = k.get(dot);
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
    k.for_(begin, len, step, |k, t| {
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
        k.for_(start, len, one_u, |k, t| {
            let at = k.iadd(row_base, t);
            let e = k.ld(scores, at);
            let pw = k.fmul(e, inv);
            let tr = k.imul(t, hdc);
            let vr = k.iadd(kv_base, tr);
            let vat = k.iadd(vr, d);
            let vh = k.ld(vc, vat);
            let vf = k.half_to_f(vh);
            let a = k.get(acc);
            let a = k.fma(pw, vf, a);
            k.set(acc, a);
        });
        let o = k.get(acc);
        let b = k.f_to_half(o);
        let oat = k.iadd(q_base, d);
        k.st(out, oat, b);
    });
    done(format!("g_sdpa_h{heads}kv{kv_heads}d{hd}c{capacity}w{window}"), k, 6)
}

/// `gelu(x)` (tanh form) in f32: `x·σ(2·√(2/π)·(x + 0.044715·x³))`.
pub(crate) fn gelu(k: &mut Kernel, x: rspirv::spirv::Word) -> rspirv::spirv::Word {
    let x2 = k.fmul(x, x);
    let c = k.f(0.044715);
    let one = k.f(1.0);
    let t = k.fma(c, x2, one);
    let inner = k.fmul(x, t);
    let two_k = k.f(2.0 * 0.797_884_560_802_865_4);
    let u = k.fmul(inner, two_k);
    let s = k.sigmoid(u);
    k.fmul(x, s)
}

/// `h = bf16(bf16(gelu(g)) · u)`: over the fused `[gate (n) | up (n)]` bound
/// as one buffer (`fused`), or with `u` bound apart. Bindings `gate_up, h` or
/// `g, u, h`; groups `ceil(n / 256)`.
pub fn gelu_mul(n: u32, fused: bool, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let g = k.buffer(0, Elem::U16);
    let u = if fused { g } else { k.buffer(1, Elem::U16) };
    let h = k.buffer(if fused { 1 } else { 2 }, Elem::U16);
    let i = k.global_id();
    let nn = k.u(n);
    let inside = k.ult(i, nn);
    k.if_(inside, |k| {
        let gh = k.ld(g, i);
        let ui = if fused { k.iadd(i, nn) } else { i };
        let uh = k.ld(u, ui);
        let gf = k.half_to_f(gh);
        let uf = k.half_to_f(uh);
        let a = gelu(k, gf);
        let a = k.round_half(a);
        let o = k.fmul(a, uf);
        let b = k.f_to_half(o);
        k.st(h, i, b);
    });
    done(format!("g_gelu_mul_{n}{}", if fused { "_f" } else { "" }), k, if fused { 2 } else { 3 })
}

/// [`gelu_mul`] (fused) that also writes `h` quantised for a `q4.dot=2` matvec (`kernels::q8_epilogue`): the same `h`.
/// Bindings `gate_up, h, xq, ds`; groups `ceil(n / 256)`; `n` a multiple of 32.
pub fn gelu_mul_q8(n: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let g = k.buffer(0, Elem::U16);
    let h = k.buffer(1, Elem::U16);
    let xq = k.buffer(2, Elem::U32);
    let ds = k.buffer(3, Elem::F32);
    let ysh = k.shared(WG, true);
    let i = k.global_id();
    let lid = k.local_id();
    let nn = k.u(n);
    let inside = k.ult(i, nn);
    k.if_(inside, |k| {
        let gh = k.ld(g, i);
        let ui = k.iadd(i, nn);
        let uh = k.ld(g, ui);
        let gf = k.half_to_f(gh);
        let uf = k.half_to_f(uh);
        let a = gelu(k, gf);
        let a = k.round_half(a);
        let o = k.fmul(a, uf);
        let b = k.f_to_half(o);
        k.st(h, i, b);
        let back = k.half_to_f(b);
        k.sst(ysh, lid, back);
    });
    let grp = k.flat_group();
    let wgc = k.u(WG);
    let first = k.imul(grp, wgc);
    super::kernels::g31::q8_epilogue(&mut k, ysh, WG, first, n, xq, ds);
    done(format!("g_gelu_mul_q8_{n}"), k, 4)
}

/// The per-layer inputs of one token, from the projection of its embedding
/// (`proj`, `[layers][d]`) and the raw row of the per-layer table (`raw`):
/// `out = bf16((rmsnorm(bf16(proj·hidden^-½))·w + bf16(raw·√d)) · 2^-½)`, the
/// norm per layer slice of `d`; `raw` is bf16 as the checkpoint has it. One group per layer. Bindings `proj, raw, w, out`.
pub fn ple_mix(layers: u32, d: u32, hidden: u32, eps: f32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let proj = k.buffer(0, Elem::U16);
    let raw = k.buffer(1, Elem::U16);
    let w = k.buffer(2, Elem::U16);
    let out = k.buffer(3, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let l = k.flat_group();
    let lid = k.local_id();
    let (dn, step) = (k.u(d), k.u(WG));
    let base = k.imul(l, dn);
    let scale = k.f(1.0 / (hidden as f32).sqrt());
    let zero = k.f(0.0);
    let acc = k.var_f32(zero);
    k.for_(lid, dn, step, |k, i| {
        let at = k.iadd(base, i);
        let h = k.ld(proj, at);
        let f = k.half_to_f(h);
        let s = k.fmul(f, scale);
        let p = k.round_half(s);
        let c = k.get(acc);
        let n = k.fma(p, p, c);
        k.set(acc, n);
    });
    let c = k.get(acc);
    let ss = k.wg_reduce(c, scratch, false);
    let inv_d = k.f(1.0 / d as f32);
    let e = k.f(eps);
    let m = k.fmul(ss, inv_d);
    let m = k.fadd(m, e);
    let r = k.sqrt(m);
    let one = k.f(1.0);
    let inv = k.fdiv(one, r);
    let raw_scale = k.f((d as f32).sqrt());
    let half_sqrt = k.f(std::f32::consts::FRAC_1_SQRT_2);
    k.for_(lid, dn, step, |k, i| {
        let at = k.iadd(base, i);
        let h = k.ld(proj, at);
        let f = k.half_to_f(h);
        let s = k.fmul(f, scale);
        let p = k.round_half(s);
        let wh = k.ld(w, i);
        let wf = k.half_to_f(wh);
        let n = k.fmul(p, inv);
        let n = k.fmul(n, wf);
        let n = k.round_half(n);
        // The table's row as the checkpoint has it: bf16, whatever the engine's 16-bit format.
        let rh = k.ld(raw, at);
        let s16 = k.u(16);
        let rw = k.shl(rh, s16);
        let rf = k.bits_to_f(rw);
        let rs = k.fmul(rf, raw_scale);
        let rs = k.round_half(rs);
        let sum = k.fadd(n, rs);
        let sum = k.round_half(sum);
        let o = k.fmul(sum, half_sqrt);
        let b = k.f_to_half(o);
        k.st(out, at, b);
    });
    done(format!("g_ple_mix_{layers}x{d}"), k, 4)
}

/// `tanh` from `exp`: `1 − 2/(e^{2x} + 1)`, exact at both ends.
fn tanh(k: &mut Kernel, x: rspirv::spirv::Word) -> rspirv::spirv::Word {
    let two = k.f(2.0);
    let x2 = k.fmul(x, two);
    let e = k.exp(x2);
    let one = k.f(1.0);
    let d = k.fadd(e, one);
    let q = k.fdiv(two, d);
    k.fsub(one, q)
}

/// The perplexity's term of each row of a block of logits: one group per row of `logits` (`[m][n]` 16-bit, before the soft cap),
/// `z = cap · tanh(l / cap)` in f32 (no rounding: what `llama-perplexity` scores), and
/// `out[2r] = log Σ e^z − z[target[r]]`, `out[2r + 1] = 1` when the target holds the largest `z`. Bindings `logits, target (u32
/// [m]), out (f32 [m][2])`; groups `m`.
pub fn nll_rows(n: u32, cap: f32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let l = k.buffer(0, Elem::U16);
    let target = k.buffer(1, Elem::U32);
    let out = k.buffer(2, Elem::F32);
    let row = k.flat_group();
    let t = k.local_id();
    let nn = k.u(n);
    let base = k.imul(row, nn);
    let step = k.u(WG);
    let s_max = k.shared(k.subgroups() + 1, true);
    let s_sum = k.shared(k.subgroups() + 1, true);
    let z_of = |k: &mut Kernel, i: rspirv::spirv::Word| {
        let at = k.iadd(base, i);
        let h = k.ld(l, at);
        let f = k.half_to_f(h);
        if cap > 0.0 {
            let c = k.f(cap);
            let d = k.fdiv(f, c);
            let th = tanh(k, d);
            k.fmul(th, c)
        } else {
            f
        }
    };
    let lo = k.f(-3.0e38);
    let vmax = k.var_f32(lo);
    k.for_(t, nn, step, |k, i| {
        let z = z_of(k, i);
        let m = k.get(vmax);
        let m = k.fmax(m, z);
        k.set(vmax, m);
    });
    let m = k.get(vmax);
    let mx = k.wg_reduce(m, s_max, true);
    let zero = k.f(0.0);
    let vsum = k.var_f32(zero);
    k.for_(t, nn, step, |k, i| {
        let z = z_of(k, i);
        let d = k.fsub(z, mx);
        let e = k.exp(d);
        let s = k.get(vsum);
        let s = k.fadd(s, e);
        k.set(vsum, s);
    });
    let s = k.get(vsum);
    let total = k.wg_reduce(s, s_sum, false);
    let zero_u = k.u(0);
    let first = k.ieq(t, zero_u);
    k.if_(first, |k| {
        let tg = k.ld(target, row);
        let zt = z_of(k, tg);
        let lg = k.log(total);
        let lse = k.fadd(mx, lg);
        let nll = k.fsub(lse, zt);
        let two = k.u(2);
        let at = k.imul(row, two);
        k.st(out, at, nll);
        let below = k.fgt(mx, zt);
        let one_f = k.f(1.0);
        let top = k.select_f(below, zero, one_f);
        let one = k.u(1);
        let at1 = k.iadd(at, one);
        k.st(out, at1, top);
    });
    done(format!("g_nll_rows_{n}"), k, 3)
}

/// In place `l = bf16(cap · bf16(tanh(bf16(l / cap))))`. Binding `logits`;
/// groups `ceil(n / 256)`.
pub fn softcap(n: u32, cap: f32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let l = k.buffer(0, Elem::U16);
    let i = k.global_id();
    let nn = k.u(n);
    let inside = k.ult(i, nn);
    k.if_(inside, |k| {
        let h = k.ld(l, i);
        let f = k.half_to_f(h);
        let c = k.f(cap);
        let d = k.fdiv(f, c);
        let d = k.round_half(d);
        let t = tanh(k, d);
        let t = k.round_half(t);
        let o = k.fmul(t, c);
        let b = k.f_to_half(o);
        k.st(l, i, b);
    });
    done(format!("g_softcap_{n}"), k, 1)
}

/// `inv = 1 / sqrt(mean(v²) + eps)` of a vector whose squares `acc` each invocation summed over its elements (`i = lid + 256·j`),
/// reduced over the group as [`rmsnorm`](super::kernels::rmsnorm) and [`rmsnorm_add`] do it (the same bits).
fn chain_inv(k: &mut Kernel, acc: rspirv::spirv::Word, scratch: crate::spv::Shared, d: u32, eps: f32) -> rspirv::spirv::Word {
    let ss = k.wg_reduce(acc, scratch, false);
    let inv_d = k.f(1.0 / d as f32);
    let e = k.f(eps);
    let m = k.fmul(ss, inv_d);
    let m = k.fadd(m, e);
    let r = k.sqrt(m);
    let one = k.f(1.0);
    k.fdiv(one, r)
}

/// `norm.chain=1`, after the attention's `o_proj` of the 26B A4B: in one group, what [`rmsnorm_add`] (`x += bf16(norm(a)·w_attn)`)
/// then three norms of the new `x` write: the MLP's input `xm` ([`rmsnorm`](super::kernels::rmsnorm) by `w_ff`), the experts' `xn`
/// (by `w_ff2`) and the router's `xr` ([`router_norm`](super::moe_kernels::router_norm) by `w_r`). Each invocation keeps the
/// elements it wrote, the sums of squares in the same order: the same bits as the four kernels. Bindings
/// `a, w_attn, x, w_ff, xm, w_ff2, xn, w_r, xr`; one group.
pub fn attn_out_norms(d: u32, eps: f32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let a = k.buffer(0, Elem::U16);
    let w_attn = k.buffer(1, Elem::U16);
    let x = k.buffer(2, Elem::U16);
    let w_ff = k.buffer(3, Elem::U16);
    let xm = k.buffer(4, Elem::U16);
    let w_ff2 = k.buffer(5, Elem::U16);
    let xn = k.buffer(6, Elem::U16);
    let w_r = k.buffer(7, Elem::U16);
    let xr = k.buffer(8, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let lid = k.local_id();
    let (dn, step) = (k.u(d), k.u(WG));
    let zero = k.f(0.0);
    let acc = k.var_f32(zero);
    k.for_(lid, dn, step, |k, i| {
        let h = k.ld(a, i);
        let v = k.half_to_f(h);
        let c = k.get(acc);
        let n = k.fma(v, v, c);
        k.set(acc, n);
    });
    let c = k.get(acc);
    let inv = chain_inv(&mut k, c, scratch, d, eps);
    let acc2 = k.var_f32(zero);
    k.for_(lid, dn, step, |k, i| {
        let h = k.ld(a, i);
        let v = k.half_to_f(h);
        let wh = k.ld(w_attn, i);
        let wf = k.half_to_f(wh);
        let n = k.fmul(v, inv);
        let o = k.fmul(n, wf);
        let y = k.round_half(o);
        let xh = k.ld(x, i);
        let xf = k.half_to_f(xh);
        let sum = k.fadd(xf, y);
        let out = k.round_half(sum);
        let b = k.f_to_half(out);
        k.st(x, i, b);
        let back = k.half_to_f(b);
        let c2 = k.get(acc2);
        let n2 = k.fma(back, back, c2);
        k.set(acc2, n2);
    });
    let c2 = k.get(acc2);
    let inv2 = chain_inv(&mut k, c2, scratch, d, eps);
    let root = k.f((d as f64).powf(-0.5) as f32);
    k.for_(lid, dn, step, |k, i| {
        let xh = k.ld(x, i);
        let v = k.half_to_f(xh);
        let n = k.fmul(v, inv2);
        for (wb, yb) in [(w_ff, xm), (w_ff2, xn)] {
            let wh = k.ld(wb, i);
            let wf = k.half_to_f(wh);
            let o = k.fmul(n, wf);
            let b = k.f_to_half(o);
            k.st(yb, i, b);
        }
        let nr = k.round_half(n);
        let wh = k.ld(w_r, i);
        let wf = k.half_to_f(wh);
        let t = k.fmul(nr, wf);
        let t = k.round_half(t);
        let o = k.fmul(t, root);
        let ob = k.f_to_half(o);
        k.st(xr, i, ob);
    });
    done(format!("g_attn_out_norms_{d}"), k, 9)
}

/// `norm.chain=1`, the end of a 26B A4B layer: in one group, [`rmsnorm_add`] `h1 += bf16(norm(a)·w_ff2)`, then [`rmsnorm_add`]
/// with the layer scalar `x = bf16(x + bf16(norm(h1)·w_post)) · s`, then (`next`) [`rmsnorm`](super::kernels::rmsnorm) of the
/// new `x` by `w_next` into `xn` (the next layer's input norm, or the final norm before the head). The same bits as the three
/// kernels. Bindings `a, w_ff2, h1, w_post, x, s` then `w_next, xn`; one group.
pub fn layer_end_norms(d: u32, eps: f32, next: bool, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let a = k.buffer(0, Elem::U16);
    let w_ff2 = k.buffer(1, Elem::U16);
    let h1 = k.buffer(2, Elem::U16);
    let w_post = k.buffer(3, Elem::U16);
    let x = k.buffer(4, Elem::U16);
    let s = k.buffer(5, Elem::U16);
    let nx = if next { Some((k.buffer(6, Elem::U16), k.buffer(7, Elem::U16))) } else { None };
    let scratch = k.shared(k.subgroups() + 1, true);
    let lid = k.local_id();
    let (dn, step) = (k.u(d), k.u(WG));
    let zero = k.f(0.0);
    let acc = k.var_f32(zero);
    k.for_(lid, dn, step, |k, i| {
        let h = k.ld(a, i);
        let v = k.half_to_f(h);
        let c = k.get(acc);
        let n = k.fma(v, v, c);
        k.set(acc, n);
    });
    let c = k.get(acc);
    let inv = chain_inv(&mut k, c, scratch, d, eps);
    let acc2 = k.var_f32(zero);
    k.for_(lid, dn, step, |k, i| {
        let h = k.ld(a, i);
        let v = k.half_to_f(h);
        let wh = k.ld(w_ff2, i);
        let wf = k.half_to_f(wh);
        let n = k.fmul(v, inv);
        let o = k.fmul(n, wf);
        let y = k.round_half(o);
        let hh = k.ld(h1, i);
        let hf = k.half_to_f(hh);
        let sum = k.fadd(hf, y);
        let out = k.round_half(sum);
        let b = k.f_to_half(out);
        k.st(h1, i, b);
        let back = k.half_to_f(b);
        let c2 = k.get(acc2);
        let n2 = k.fma(back, back, c2);
        k.set(acc2, n2);
    });
    let c2 = k.get(acc2);
    let inv2 = chain_inv(&mut k, c2, scratch, d, eps);
    let z = k.u(0);
    let sh = k.ld(s, z);
    let sf = k.half_to_f(sh);
    let acc3 = k.var_f32(zero);
    k.for_(lid, dn, step, |k, i| {
        let hh = k.ld(h1, i);
        let v = k.half_to_f(hh);
        let wh = k.ld(w_post, i);
        let wf = k.half_to_f(wh);
        let n = k.fmul(v, inv2);
        let o = k.fmul(n, wf);
        let y = k.round_half(o);
        let xh = k.ld(x, i);
        let xf = k.half_to_f(xh);
        let sum = k.fadd(xf, y);
        let out = k.round_half(sum);
        let out = k.fmul(out, sf);
        let b = k.f_to_half(out);
        k.st(x, i, b);
        let back = k.half_to_f(b);
        let c3 = k.get(acc3);
        let n3 = k.fma(back, back, c3);
        k.set(acc3, n3);
    });
    if let Some((w_next, xn)) = nx {
        let c3 = k.get(acc3);
        let inv3 = chain_inv(&mut k, c3, scratch, d, eps);
        k.for_(lid, dn, step, |k, i| {
            let xh = k.ld(x, i);
            let v = k.half_to_f(xh);
            let wh = k.ld(w_next, i);
            let wf = k.half_to_f(wh);
            let n = k.fmul(v, inv3);
            let o = k.fmul(n, wf);
            let b = k.f_to_half(o);
            k.st(xn, i, b);
        });
    }
    done(format!("g_layer_end_norms_{d}{}", if next { "_n" } else { "" }), k, if next { 8 } else { 6 })
}
