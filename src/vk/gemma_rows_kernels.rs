//! The Gemma-4 kernels of a block of `m` rows at once (the batched prefill, the
//! image and audio blocks): the same arithmetic and the same roundings as the
//! one-token kernels of [`super::gemma_kernels`], over rows laid out
//! `[row][width]`. The projections are the GEMMs of [`super::prefill`].
//!
//! The block's `state` (`u32`): `[1]` the position of row 0, `[3]` the rows,
//! `[4]` the end of the range a sliding layer shows every row of the block
//! (an image block's group sees itself whole; `0` for causal rows).

use super::kernels::{done, pos};
use super::types::{Emitted, STATE_POS, STATE_ROWS};
use crate::spv::{Elem, Kernel};
use rspirv::spirv::Word;

const WG: u32 = 256;
/// Word of the block state holding the end of the bidirectionally visible range.
pub const STATE_VISIBLE: u32 = 4;
/// Flag of a token word: the row is row `t - IMAGE_FLAG` of the image buffer.
pub const IMAGE_FLAG: u32 = 0x8000_0000;

/// `x[r] = bf16(table[tokens[r]] · scale)`, or the row `t − IMAGE_FLAG` of the
/// image features as they are when `tokens[r] ≥ IMAGE_FLAG`. Bindings `state,
/// tokens (u32), table, image, x`; groups `ceil(m · hidden / 256)`.
pub fn embed_rows(hidden: u32, scale: f32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let state = k.buffer(0, Elem::U32);
    let tokens = k.buffer(1, Elem::U32);
    let table = k.buffer(2, Elem::U16);
    let image = k.buffer(3, Elem::U16);
    let x = k.buffer(4, Elem::U16);
    let rows_at = k.u(STATE_ROWS);
    let m = k.ld(state, rows_at);
    let n = k.u(hidden);
    let total = k.imul(m, n);
    let i = k.global_id();
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let r = k.udiv(i, n);
        let c = k.umod(i, n);
        let t = k.ld(tokens, r);
        let limit = k.u(IMAGE_FLAG - 1);
        let is_image = k.ult(limit, t);
        let zero = k.u(0);
        let flag = k.u(IMAGE_FLAG);
        let ir = k.isub(t, flag);
        let ir = k.select_u(is_image, ir, zero);
        let tok = k.select_u(is_image, zero, t);
        let tr = k.imul(tok, n);
        let at = k.iadd(tr, c);
        let h = k.ld(table, at);
        let f = k.half_to_f(h);
        let s = k.f(scale);
        let o = k.fmul(f, s);
        let b = k.f_to_half(o);
        let rr = k.imul(ir, n);
        let iat = k.iadd(rr, c);
        let ih = k.ld(image, iat);
        let out = k.select_u(is_image, ih, b);
        k.st(x, i, out);
    });
    done(format!("g_embed_rows_{hidden}"), k, 5)
}

/// [`embed_rows`] from a table cut by rows into buffers of `parts[p]` rows (see
/// [`super::gemma_kernels::embed_scaled_split`]). Bindings `state, tokens, table₀, image, x, table₁, …`.
pub fn embed_rows_split(hidden: u32, scale: f32, sg: u32, parts: &[u32]) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let state = k.buffer(0, Elem::U32);
    let tokens = k.buffer(1, Elem::U32);
    let first = k.buffer(2, Elem::U16);
    let image = k.buffer(3, Elem::U16);
    let x = k.buffer(4, Elem::U16);
    let mut tables = vec![first];
    for p in 1..parts.len() {
        tables.push(k.buffer(4 + p as u32, Elem::U16));
    }
    let rows_at = k.u(STATE_ROWS);
    let m = k.ld(state, rows_at);
    let n = k.u(hidden);
    let total = k.imul(m, n);
    let i = k.global_id();
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let r = k.udiv(i, n);
        let c = k.umod(i, n);
        let t = k.ld(tokens, r);
        let limit = k.u(IMAGE_FLAG - 1);
        let is_image = k.ult(limit, t);
        let zero = k.u(0);
        let flag = k.u(IMAGE_FLAG);
        let ir = k.isub(t, flag);
        let ir = k.select_u(is_image, ir, zero);
        let tok = k.select_u(is_image, zero, t);
        let h = super::gemma_kernels::split_row(k, &tables, parts, tok, n, c);
        let f = k.half_to_f(h);
        let s = k.f(scale);
        let o = k.fmul(f, s);
        let b = k.f_to_half(o);
        let rr = k.imul(ir, n);
        let iat = k.iadd(rr, c);
        let ih = k.ld(image, iat);
        let out = k.select_u(is_image, ih, b);
        k.st(x, i, out);
    });
    let sizes: Vec<String> = parts.iter().map(|p| p.to_string()).collect();
    done(format!("g_embed_rows_{hidden}_split_{}", sizes.join("_")), k, 4 + parts.len() as u32)
}

/// [`super::gemma_kernels::rmsnorm_add`] of each row: `x[r] = bf16(x[r] +
/// bf16(rmsnorm(a[r])·w))`, then `· s` with `scalar`. Bindings `a, w, x[, s]`;
/// groups `m`.
pub fn rmsnorm_add_rows(d: u32, eps: f32, scalar: bool, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let a = k.buffer(0, Elem::U16);
    let w = k.buffer(1, Elem::U16);
    let x = k.buffer(2, Elem::U16);
    let s = if scalar { Some(k.buffer(3, Elem::U16)) } else { None };
    let scratch = k.shared(k.subgroups() + 1, true);
    let row = k.flat_group();
    let lid = k.local_id();
    let (dn, step) = (k.u(d), k.u(WG));
    let base = k.imul(row, dn);
    let zero = k.f(0.0);
    let acc = k.var_f32(zero);
    k.for_(lid, dn, step, |k, i| {
        let at = k.iadd(base, i);
        let h = k.ld(a, at);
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
    k.for_(lid, dn, step, |k, i| {
        let at = k.iadd(base, i);
        let h = k.ld(a, at);
        let v = k.half_to_f(h);
        let wh = k.ld(w, i);
        let wf = k.half_to_f(wh);
        let n = k.fmul(v, inv);
        let o = k.fmul(n, wf);
        let y = k.round_half(o);
        let xh = k.ld(x, at);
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
        k.st(x, at, b);
    });
    done(format!("g_rmsnorm_add_rows_{d}{}", if scalar { "_s" } else { "" }), k, if scalar { 4 } else { 3 })
}

/// [`rmsnorm_add_rows`] and then the next norm of the sum in one pass over the row: `x[r] = bf16(x[r] + bf16(rmsnorm(a[r])·w))` (`· s` with
/// `scalar`), `y[r] = bf16(rmsnorm(x[r])·w2)`. Bindings `a, w, x[, s], w2, y`; groups `m`.
pub fn rmsnorm_add_norm_rows(d: u32, eps: f32, scalar: bool, sg: u32) -> Emitted {
    rmsnorm_add_norm_rows_t(d, eps, scalar, sg, false)
}

/// [`rmsnorm_add_norm_rows`], with `asw` also `y` in the A-register order of the coop GEMM (`prefill::asw_at`, `HERBERT_Q4R_XASW`):
/// one more binding after `y`.
pub fn rmsnorm_add_norm_rows_t(d: u32, eps: f32, scalar: bool, sg: u32, asw: bool) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let a = k.buffer(0, Elem::U16);
    let w = k.buffer(1, Elem::U16);
    let x = k.buffer(2, Elem::U16);
    let s = if scalar { Some(k.buffer(3, Elem::U16)) } else { None };
    let w2 = k.buffer(if scalar { 4 } else { 3 }, Elem::U16);
    let y = k.buffer(if scalar { 5 } else { 4 }, Elem::U16);
    let ya = asw.then(|| k.buffer(if scalar { 6 } else { 5 }, Elem::U16));
    let scratch1 = k.shared(k.subgroups() + 1, true);
    let scratch2 = k.shared(k.subgroups() + 1, true);
    let held = k.shared(d, true);
    let row = k.flat_group();
    let lid = k.local_id();
    let (dn, step) = (k.u(d), k.u(WG));
    let base = k.imul(row, dn);
    let zero = k.f(0.0);
    let acc = k.var_f32(zero);
    k.for_(lid, dn, step, |k, i| {
        let at = k.iadd(base, i);
        let h = k.ld(a, at);
        let v = k.half_to_f(h);
        let c = k.get(acc);
        let n = k.fma(v, v, c);
        k.set(acc, n);
    });
    let c = k.get(acc);
    let ss = k.wg_reduce(c, scratch1, false);
    let inv_d = k.f(1.0 / d as f32);
    let e = k.f(eps);
    let m = k.fmul(ss, inv_d);
    let m = k.fadd(m, e);
    let r = k.sqrt(m);
    let one = k.f(1.0);
    let inv = k.fdiv(one, r);
    let acc2 = k.var_f32(zero);
    k.for_(lid, dn, step, |k, i| {
        let at = k.iadd(base, i);
        let h = k.ld(a, at);
        let v = k.half_to_f(h);
        let wh = k.ld(w, i);
        let wf = k.half_to_f(wh);
        let n = k.fmul(v, inv);
        let o = k.fmul(n, wf);
        let yv = k.round_half(o);
        let xh = k.ld(x, at);
        let xf = k.half_to_f(xh);
        let sum = k.fadd(xf, yv);
        let mut out = k.round_half(sum);
        if let Some(s) = s {
            let z = k.u(0);
            let sh = k.ld(s, z);
            let sf = k.half_to_f(sh);
            out = k.fmul(out, sf);
        }
        let b = k.f_to_half(out);
        k.st(x, at, b);
        // What the next kernel would read back: the stored bf16.
        let back = k.half_to_f(b);
        k.sst(held, i, back);
        let c = k.get(acc2);
        let n = k.fma(back, back, c);
        k.set(acc2, n);
    });
    let c = k.get(acc2);
    let ss = k.wg_reduce(c, scratch2, false);
    let m = k.fmul(ss, inv_d);
    let m = k.fadd(m, e);
    let r = k.sqrt(m);
    let inv2 = k.fdiv(one, r);
    k.barrier();
    k.for_(lid, dn, step, |k, i| {
        let at = k.iadd(base, i);
        let v = k.sld(held, i);
        let wh = k.ld(w2, i);
        let wf = k.half_to_f(wh);
        let n = k.fmul(v, inv2);
        let o = k.fmul(n, wf);
        let b = k.f_to_half(o);
        k.st(y, at, b);
        if let Some(ya) = ya {
            let ai = super::prefill::asw_at(k, row, i, d);
            k.st(ya, ai, b);
        }
    });
    let nb = if scalar { 6 } else { 5 } + asw as u32;
    done(format!("g_rmsnorm_add_norm_rows_{d}{}{}", if scalar { "_s" } else { "" }, if asw { "_asw" } else { "" }), k, nb)
}

/// Number of coefficient slots a resize tap table holds per output index (taps up to `2 · ceil(2 · scale) + 1`).
pub const RESIZE_TAPS: u32 = 64;

/// Pillow's 8-bit bicubic resize, horizontal pass of an RGB image, in exact integer arithmetic: `mid[y][x][c] = clip8((2^21 + Σ_j
/// src[y][xmin[x] + j][c] · k[x][j]) >> 22)`. `src` is the image's bytes packed in `u32` words. Bindings `meta (u32: [h, w, tw]), src,
/// xmin, xlen, xk (i32 as u32, [tw][RESIZE_TAPS]), mid (u16 [h][tw][3])`; groups `ceil(h · tw · 3 / 256)`.
pub fn image_resize_h(sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let meta = k.buffer(0, Elem::U32);
    let src = k.buffer(1, Elem::U32);
    let xmin = k.buffer(2, Elem::U32);
    let xlen = k.buffer(3, Elem::U32);
    let xk = k.buffer(4, Elem::U32);
    let mid = k.buffer(5, Elem::U16);
    let i = k.global_id();
    let zero_u = k.u(0);
    let one_u = k.u(1);
    let two_u = k.u(2);
    let h = k.ld(meta, zero_u);
    let w = k.ld(meta, one_u);
    let tw = k.ld(meta, two_u);
    let three = k.u(3);
    let total = {
        let a = k.imul(h, tw);
        k.imul(a, three)
    };
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let c = k.umod(i, three);
        let px = k.udiv(i, three);
        let x = k.umod(px, tw);
        let y = k.udiv(px, tw);
        let base = k.ld(xmin, x);
        let n = k.ld(xlen, x);
        let taps = k.u(RESIZE_TAPS);
        let kb = k.imul(x, taps);
        let yw = k.imul(y, w);
        let round = k.u(1 << 21);
        let acc = k.var_u32(round);
        k.for_(zero_u, n, one_u, |k, j| {
            let xi = k.iadd(base, j);
            let at = k.iadd(yw, xi);
            let at = k.imul(at, three);
            let at = k.iadd(at, c);
            let word = k.shr(at, two_u);
            let wv = k.ld(src, word);
            let sh = {
                let m = k.and(at, three);
                let eight = k.u(3);
                k.shl(m, eight)
            };
            let b = k.shr(wv, sh);
            let ff = k.u(255);
            let b = k.and(b, ff);
            let kat = k.iadd(kb, j);
            let kv = k.ld(xk, kat);
            let p = k.imul(b, kv);
            let a = k.get(acc);
            let a = k.iadd(a, p);
            k.set(acc, a);
        });
        let a = k.get(acc);
        let v = clip8_u32(k, a);
        k.st(mid, i, v);
    });
    done("g_img_resize_h".to_string(), k, 6)
}

/// `clip8(acc >> 22)` of a two's complement `i32` held in a `u32`.
fn clip8_u32(k: &mut Kernel, acc: rspirv::spirv::Word) -> rspirv::spirv::Word {
    let sign = k.u(0x8000_0000);
    let nonneg = k.ult(acc, sign);
    let s22 = k.u(22);
    let v = k.shr(acc, s22);
    let c255 = k.u(255);
    let small = k.ult(v, c255);
    let v = k.select_u(small, v, c255);
    let z = k.u(0);
    k.select_u(nonneg, v, z)
}

/// The vertical pass of the same resize fused with the patchify and the `2·(v/255 − ½)` rescale (a 256-entry table of the 16-bit
/// values): `patches[r][(y·patch + x)·3 + c]` for the patch `r` of a `gw`-wide grid. Bindings `meta (u32: [tw, gw, rows]), mid, ymin,
/// ylen, yk (i32 as u32, [th][RESIZE_TAPS]), lut (u16 [256]), patches (u16)`; groups `ceil(rows · patch² · 3 / 256)`.
pub fn image_resize_v_patchify(patch: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let meta = k.buffer(0, Elem::U32);
    let mid = k.buffer(1, Elem::U16);
    let ymin = k.buffer(2, Elem::U32);
    let ylen = k.buffer(3, Elem::U32);
    let yk = k.buffer(4, Elem::U32);
    let lut = k.buffer(5, Elem::U16);
    let out = k.buffer(6, Elem::U16);
    let i = k.global_id();
    let zero_u = k.u(0);
    let one_u = k.u(1);
    let two_u = k.u(2);
    let tw = k.ld(meta, zero_u);
    let gw = k.ld(meta, one_u);
    let rows = k.ld(meta, two_u);
    let per = k.u(patch * patch * 3);
    let total = k.imul(rows, per);
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let r = k.udiv(i, per);
        let t = k.umod(i, per);
        let three = k.u(3);
        let c = k.umod(t, three);
        let p = k.udiv(t, three);
        let pc = k.u(patch);
        let y = k.udiv(p, pc);
        let x = k.umod(p, pc);
        let py = k.udiv(r, gw);
        let px = k.umod(r, gw);
        let yy = {
            let a = k.imul(py, pc);
            k.iadd(a, y)
        };
        let xx = {
            let a = k.imul(px, pc);
            k.iadd(a, x)
        };
        let base = k.ld(ymin, yy);
        let n = k.ld(ylen, yy);
        let taps = k.u(RESIZE_TAPS);
        let kb = k.imul(yy, taps);
        let round = k.u(1 << 21);
        let acc = k.var_u32(round);
        k.for_(zero_u, n, one_u, |k, j| {
            let yi = k.iadd(base, j);
            let at = k.imul(yi, tw);
            let at = k.iadd(at, xx);
            let at = k.imul(at, three);
            let at = k.iadd(at, c);
            let b = k.ld(mid, at);
            let kat = k.iadd(kb, j);
            let kv = k.ld(yk, kat);
            let pr = k.imul(b, kv);
            let a = k.get(acc);
            let a = k.iadd(a, pr);
            k.set(acc, a);
        });
        let a = k.get(acc);
        let v = clip8_u32(k, a);
        let o = k.ld(lut, v);
        k.st(out, i, o);
    });
    done(format!("g_img_resize_v_{patch}"), k, 7)
}

/// Where a head norm of rows reads and writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadRows {
    pub heads: u32,
    pub hd: u32,
    /// Elements between two rows of the source, and the offset of the head 0 in a row.
    pub src_stride: u32,
    pub src_off: u32,
    /// Elements between two rows of the destination of a query (`Rope`).
    pub dst_stride: u32,
}

/// [`head_norm_rows`] of the query (`Rope`), the key (`RopeCache`) and the value (`Cache`, no weight) of a layer that owns its KV in one
/// dispatch: group `g` of `m · (heads + 2·kv_heads)` is, in row `g / per`, the query head `j`, the key head `j - heads` or the value head
/// `j - heads - kv_heads` of `j = g % per`. `src` rows hold `[q | k | v]` of `width` elements. Bindings `state, src, q_w, k_w, cos, sin, q_dst,
/// k_cache, v_cache`.
#[allow(clippy::too_many_arguments)]
pub fn head_norm_qkv_rows(heads: u32, kv_heads: u32, hd: u32, width: u32, eps: f32, capacity: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let state = k.buffer(0, Elem::U32);
    let src = k.buffer(1, Elem::U16);
    let q_w = k.buffer(2, Elem::U16);
    let k_w = k.buffer(3, Elem::U16);
    let cos = k.buffer(4, Elem::U16);
    let sin = k.buffer(5, Elem::U16);
    let q_dst = k.buffer(6, Elem::U16);
    let k_cache = k.buffer(7, Elem::U16);
    let v_cache = k.buffer(8, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let normed = k.shared(hd, true);
    let g = k.flat_group();
    let lid = k.local_id();
    let pos0 = pos(&mut k, state);
    let per = heads + 2 * kv_heads;
    let per_c = k.u(per);
    let row = k.udiv(g, per_c);
    let j = k.umod(g, per_c);
    let p = k.iadd(pos0, row);
    let (hdc, step) = (k.u(hd), k.u(WG));
    let width_c = k.u(width);
    let row_base = k.imul(row, width_c);
    let qw = heads * hd;
    let kw = kv_heads * hd;
    let cap_hd = k.u(capacity * hd);
    // kind: 0 query, 1 key, 2 value; `h` the head within it.
    let body = |k: &mut Kernel, kind: u32, h: rspirv::spirv::Word| {
        let off = match kind {
            0 => 0,
            1 => qw,
            _ => qw + kw,
        };
        let offc = k.u(off);
        let hb = k.imul(h, hdc);
        let base = k.iadd(row_base, offc);
        let base = k.iadd(base, hb);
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
        let cache_at = |k: &mut Kernel, d: rspirv::spirv::Word| {
            let head_base = k.imul(h, cap_hd);
            let rw = k.imul(p, hdc);
            let t = k.iadd(head_base, rw);
            k.iadd(t, d)
        };
        let dst_c = k.u(qw);
        let q_base = {
            let a = k.imul(row, dst_c);
            k.iadd(a, hb)
        };
        let rope = kind != 2;
        k.for_(lid, hdc, step, |k, d| {
            let at = k.iadd(base, d);
            let v = k.ld(src, at);
            let f = k.half_to_f(v);
            let mut n = k.fmul(f, inv);
            if kind != 2 {
                let w = if kind == 0 { q_w } else { k_w };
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
                k.st(v_cache, to, bf);
            }
        });
        if rope {
            k.barrier();
            let half = hd / 2;
            let halfc = k.u(half);
            k.for_(lid, halfc, step, |k, i| {
                let lo = k.sld(normed, i);
                let ih = k.iadd(i, halfc);
                let hi = k.sld(normed, ih);
                let rw = k.imul(p, halfc);
                let at = k.iadd(rw, i);
                let ch = k.ld(cos, at);
                let sh = k.ld(sin, at);
                let c = k.half_to_f(ch);
                let sn = k.half_to_f(sh);
                let lc = k.fmul(lo, c);
                let lc = k.round_half(lc);
                let hc = k.fmul(hi, c);
                let hc = k.round_half(hc);
                let hs = k.fmul(hi, sn);
                let hs = k.round_half(hs);
                let ls = k.fmul(lo, sn);
                let ls = k.round_half(ls);
                let first = k.fsub(lc, hs);
                let second = k.fadd(hc, ls);
                let (a, bb) = (k.f_to_half(first), k.f_to_half(second));
                if kind == 0 {
                    let o = k.iadd(q_base, i);
                    let o2 = k.iadd(q_base, ih);
                    k.st(q_dst, o, a);
                    k.st(q_dst, o2, bb);
                } else {
                    let ia = cache_at(k, i);
                    let ib = cache_at(k, ih);
                    k.st(k_cache, ia, a);
                    k.st(k_cache, ib, bb);
                }
            });
        }
    };
    let heads_c = k.u(heads);
    let kv_c = k.u(heads + kv_heads);
    let is_q = k.ult(j, heads_c);
    k.if_else(
        is_q,
        |k| body(k, 0, j),
        |k| {
            let is_k = k.ult(j, kv_c);
            k.if_else(
                is_k,
                |k| {
                    let h = k.isub(j, heads_c);
                    body(k, 1, h)
                },
                |k| {
                    let h = k.isub(j, kv_c);
                    body(k, 2, h)
                },
            );
        },
    );
    done(format!("g_head_norm_qkv_rows_{hd}x{heads}x{kv_heads}_{width}_c{capacity}"), k, 9)
}

/// [`super::gemma_kernels::head_norm`] of every head of every row: groups
/// `m · heads`, group `g` the head `g % heads` of row `g / heads`, at position
/// `state[1] + row`. Bindings as the one-token kernel.
pub fn head_norm_rows(s: HeadRows, eps: f32, with_w: bool, out: super::gemma_kernels::HeadOut, capacity: u32, sg: u32) -> Emitted {
    use super::gemma_kernels::HeadOut;
    let hd = s.hd;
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
        let sn = k.buffer(b + 1, Elem::U16);
        b += 2;
        Some((c, sn))
    } else {
        None
    };
    let dst = k.buffer(b, Elem::U16);
    b += 1;
    let scratch = k.shared(k.subgroups() + 1, true);
    let normed = k.shared(hd, true);
    let g = k.flat_group();
    let lid = k.local_id();
    let pos0 = pos(&mut k, state);
    let heads_c = k.u(s.heads);
    let row = k.udiv(g, heads_c);
    let h = k.umod(g, heads_c);
    let p = k.iadd(pos0, row);
    let (hdc, step) = (k.u(hd), k.u(WG));
    let ss_c = k.u(s.src_stride);
    let so_c = k.u(s.src_off);
    let rb = k.imul(row, ss_c);
    let rb = k.iadd(rb, so_c);
    let hb = k.imul(h, hdc);
    let base = k.iadd(rb, hb);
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
    let cap_hd = k.u(capacity * hd);
    let cache_at = |k: &mut Kernel, d: rspirv::spirv::Word| {
        let head_base = k.imul(h, cap_hd);
        let rw = k.imul(p, hdc);
        let t = k.iadd(head_base, rw);
        k.iadd(t, d)
    };
    // The query's destination: `[row][head][hd]` at `dst_stride` per row.
    let dst_c = k.u(s.dst_stride);
    let q_base = {
        let a = k.imul(row, dst_c);
        k.iadd(a, hb)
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
            let rw = k.imul(p, halfc);
            let at = k.iadd(rw, i);
            let ch = k.ld(cos, at);
            let sh = k.ld(sin, at);
            let c = k.half_to_f(ch);
            let sn = k.half_to_f(sh);
            let lc = k.fmul(lo, c);
            let lc = k.round_half(lc);
            let hc = k.fmul(hi, c);
            let hc = k.round_half(hc);
            let hs = k.fmul(hi, sn);
            let hs = k.round_half(hs);
            let ls = k.fmul(lo, sn);
            let ls = k.round_half(ls);
            let first = k.fsub(lc, hs);
            let second = k.fadd(hc, ls);
            let (a, bb) = (k.f_to_half(first), k.f_to_half(second));
            let (ia, ib) = if out == HeadOut::Rope {
                let o = k.iadd(q_base, i);
                let o2 = k.iadd(q_base, ih);
                (o, o2)
            } else {
                (cache_at(k, i), cache_at(k, ih))
            };
            k.st(dst, ia, a);
            k.st(dst, ib, bb);
        });
    }
    done(
        format!(
            "g_head_norm_rows_{hd}x{}_{}_{}_{}_{}{}_c{capacity}",
            s.heads,
            s.src_stride,
            s.src_off,
            s.dst_stride,
            if with_w { "w" } else { "n" },
            match out { HeadOut::Rope => "q", HeadOut::RopeCache => "k", HeadOut::Cache => "v" }
        ),
        k,
        b,
    )
}

/// [`super::gemma_kernels::sdpa`] of every query head of every row: groups
/// `m · heads`, row `g / heads` at position `state[1] + row`; the keys of the
/// block are in the cache already. A sliding layer shows a row everything up to
/// `state[4]` when that is past its causal end. `q` and `out` are `[row][heads
/// · hd]`; the scores `[m · heads][capacity]`. Bindings `state, q, k_cache,
/// v_cache, scores (f32), out`.
pub fn sdpa_rows(heads: u32, kv_heads: u32, hd: u32, capacity: u32, window: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let state = k.buffer(0, Elem::U32);
    let q = k.buffer(1, Elem::U16);
    let _kc = k.buffer(2, Elem::U16);
    let vc = k.buffer(3, Elem::U16);
    let scores = k.buffer(4, Elem::F32);
    k.coherent(scores);
    let out = k.buffer(5, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let kc4 = k.buffer(6, Elem::UVec4);
    let g = k.flat_group();
    let lid = k.local_id();
    let pos0 = pos(&mut k, state);
    let heads_c = k.u(heads);
    let row = k.udiv(g, heads_c);
    let h = k.umod(g, heads_c);
    let p = k.iadd(pos0, row);
    let one_u = k.u(1);
    let causal = k.iadd(p, one_u);
    let len = if window > 0 {
        let at = k.u(STATE_VISIBLE);
        let vis = k.ld(state, at);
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
    let width = k.u(heads * hd);
    let rbase = k.imul(row, width);
    let hbase = k.imul(h, hdc);
    let q_base = k.iadd(rbase, hbase);
    let step = k.u(WG);
    // The scores: one subgroup per key, its lanes splitting the 8-wide chunks of
    // the head (the key row is read coalesced as `uvec4`), the query held in
    // registers.
    let chunks = hd / 8;
    let per_lane = chunks.div_ceil(sg);
    let lane = k.lane();
    let sgid = k.subgroup_id();
    let nsg = k.u(k.subgroups());
    let last_chunk = k.u(chunks - 1);
    let chunks_c = k.u(chunks);
    let mut q_regs: Vec<Vec<rspirv::spirv::Word>> = Vec::new();
    let mut chunk_ids: Vec<rspirv::spirv::Word> = Vec::new();
    for j in 0..per_lane {
        let jc = k.u(j * sg);
        let c = k.iadd(lane, jc);
        let valid = k.ult(c, chunks_c);
        let cc = k.select_u(valid, c, last_chunk);
        let eight = k.u(8);
        let c8 = k.imul(cc, eight);
        let zero_f = k.f(0.0);
        let mut vals = Vec::new();
        for i in 0..8 {
            let ic = k.u(i);
            let e = k.iadd(c8, ic);
            let at = k.iadd(q_base, e);
            let qh = k.ld(q, at);
            let qf = k.half_to_f(qh);
            vals.push(k.select_f(valid, qf, zero_f));
        }
        q_regs.push(vals);
        chunk_ids.push(cc);
    }
    let cap = k.u(capacity);
    let kv_base4 = {
        let per_head = k.u(capacity * chunks);
        k.imul(kvh, per_head)
    };
    let cap_hd = k.u(capacity * hd);
    let kv_base = k.imul(kvh, cap_hd);
    let row_base = k.imul(g, cap);
    let neg = k.f(f32::MIN);
    let local_max = k.var_f32(neg);
    let begin = k.iadd(start, lid);
    let first_t = k.iadd(start, sgid);
    let zero_u = k.u(0);
    let is_lane0 = k.ieq(lane, zero_u);
    k.for_(first_t, len, nsg, |k, t| {
        let tr = k.imul(t, chunks_c);
        let kr = k.iadd(kv_base4, tr);
        let zero = k.f(0.0);
        let mut a = zero;
        for j in 0..per_lane as usize {
            let at = k.iadd(kr, chunk_ids[j]);
            let wv = k.ld(kc4, at);
            for i in 0..4u32 {
                let ww = k.comp(wv, i);
                let lo = k.lo_f(ww);
                let hi = k.hi_f(ww);
                a = k.fma(lo, q_regs[j][2 * i as usize], a);
                a = k.fma(hi, q_regs[j][2 * i as usize + 1], a);
            }
        }
        let sc = k.sg_fadd(a);
        let at = k.iadd(row_base, t);
        k.if_(is_lane0, |k| k.st(scores, at, sc));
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
    done(format!("g_sdpa_rows_h{heads}kv{kv_heads}d{hd}c{capacity}w{window}"), k, 7)
}

/// Keys whose weights [`sdpa_rows_tiles`] stages at once for `P·V`.
const PV_KEYS: u32 = 64;

/// Workgroup memory of [`sdpa_rows_tiles`], bytes, for tiles of `tq` rows.
pub fn sdpa_rows_tiles_bytes(hd: u32, tq: u32, sg: u32) -> u32 {
    4 * (tq * hd + tq * PV_KEYS + WG / sg + 1 + 4 * tq)
}

/// The largest tile of rows (32, 16, 8 or 4, at most `max`) whose [`sdpa_rows_tiles`] fits `limit` bytes of workgroup memory.
pub fn sdpa_rows_tiles_rows(hd: u32, sg: u32, limit: u32, max: u32) -> Option<u32> {
    [32, 16, 8, 4].into_iter().find(|&tq| tq <= max && sdpa_rows_tiles_bytes(hd, tq, sg) <= limit)
}

/// [`sdpa_rows`] by tiles of `tq` rows of one head per group (the devices without cooperative matrices): the tile's queries
/// staged once in workgroup memory, each key row read once for the whole tile (one subgroup a key, its lanes on the 8-wide
/// chunks of the head as in [`sdpa_rows`], one dot product per row that sees the key), each value element read once for the
/// whole tile (the weights of [`PV_KEYS`] keys staged for every row). Every score, softmax and output element is the
/// operation of [`sdpa_rows`] in its order: the dot product with the same lanes on the same chunks (same subgroup sum), the
/// exponentials summed by the same lanes from the row's first key, the values accumulated from that key up: the same bits.
/// Same bindings and scores buffer as [`sdpa_rows`] (rows `[3]` of `state`); groups `⌈m / tq⌉ · heads`.
pub fn sdpa_rows_tiles(heads: u32, kv_heads: u32, hd: u32, capacity: u32, window: u32, tq: u32, sg: u32) -> Emitted {
    assert!(tq >= 1 && hd.is_multiple_of(8));
    let mut k = Kernel::new(WG, sg);
    let state = k.buffer(0, Elem::U32);
    let q = k.buffer(1, Elem::U16);
    let _kc = k.buffer(2, Elem::U16);
    let vc = k.buffer(3, Elem::U16);
    let scores = k.buffer(4, Elem::F32);
    k.coherent(scores);
    let out = k.buffer(5, Elem::U16);
    let kc4 = k.buffer(6, Elem::UVec4);
    let scratch = k.shared(k.subgroups() + 1, true);
    let qs = k.shared(tq * hd, true);
    let ps = k.shared(tq * PV_KEYS, true);
    let starts_s = k.shared(tq, false);
    let lens_s = k.shared(tq, false);
    let bases_s = k.shared(tq, false);
    let invs_s = k.shared(tq, true);
    let g = k.flat_group();
    let lid = k.local_id();
    let pos0 = pos(&mut k, state);
    let m = {
        let at = k.u(STATE_ROWS);
        k.ld(state, at)
    };
    let heads_c = k.u(heads);
    let tile = k.udiv(g, heads_c);
    let h = k.umod(g, heads_c);
    let tqc = k.u(tq);
    let r0 = k.imul(tile, tqc);
    let (zero_u, one_u) = (k.u(0), k.u(1));
    let zero_f = k.f(0.0);
    let vis = if window > 0 {
        let at = k.u(STATE_VISIBLE);
        Some(k.ld(state, at))
    } else {
        None
    };
    let cap = k.u(capacity);
    let hdc = k.u(hd);
    let width = k.u(heads * hd);
    let hbase = k.imul(h, hdc);
    // Per row of the tile: whether it is a row of the block, its first key and its end (`sdpa_rows`' `start` and `len`; a
    // row past the block sees nothing), its row of scores.
    let (mut lives, mut starts, mut lens, mut bases, mut qbases) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut hi = zero_u;
    for i in 0..tq {
        let ic = k.u(i);
        let row = k.iadd(r0, ic);
        let live = k.ult(row, m);
        let p = k.iadd(pos0, row);
        let causal = k.iadd(p, one_u);
        let len = match vis {
            Some(vis) => {
                let lt = k.ult(causal, vis);
                k.select_u(lt, vis, causal)
            }
            None => causal,
        };
        let start = if window > 0 {
            let wc = k.u(window);
            let over = k.ult(wc, causal);
            let s = k.isub(causal, wc);
            k.select_u(over, s, zero_u)
        } else {
            zero_u
        };
        let len = k.select_u(live, len, start);
        let rh = k.imul(row, heads_c);
        let rh = k.iadd(rh, h);
        let rb = k.imul(rh, cap);
        let rb = k.select_u(live, rb, zero_u);
        let qb = k.imul(row, width);
        let qb = k.iadd(qb, hbase);
        let below = k.ult(hi, len);
        hi = k.select_u(below, len, hi);
        lives.push(live);
        starts.push(start);
        lens.push(len);
        bases.push(rb);
        qbases.push(qb);
    }
    let lo = starts[0];
    let is_first = k.ieq(lid, zero_u);
    {
        let (starts, lens, bases) = (&starts, &lens, &bases);
        k.if_(is_first, |k| {
            for i in 0..tq as usize {
                let ic = k.u(i as u32);
                k.sst(starts_s, ic, starts[i]);
                k.sst(lens_s, ic, lens[i]);
                k.sst(bases_s, ic, bases[i]);
            }
        });
    }
    // The tile's queries as f32 (a row past the block reads row r0 and is never used).
    let total = k.u(tq * hd);
    let wgc = k.u(WG);
    k.for_(lid, total, wgc, |k, e| {
        let i = k.udiv(e, hdc);
        let d = k.umod(e, hdc);
        let row = k.iadd(r0, i);
        let inside = k.ult(row, m);
        let row = k.select_u(inside, row, r0);
        let at = k.imul(row, width);
        let at = k.iadd(at, hbase);
        let at = k.iadd(at, d);
        let qh = k.ld(q, at);
        let qf = k.half_to_f(qh);
        k.sst(qs, e, qf);
    });
    k.barrier();
    let group = k.u(heads / kv_heads);
    let kvh = k.udiv(h, group);
    // The scores: one subgroup per key (keys `lo + sgid` by the subgroups' count), its lanes on the head's 8-wide chunks
    // (`sdpa_rows`' lanes and zeros), one dot product per row of the tile that sees the key.
    let chunks = hd / 8;
    let per_lane = chunks.div_ceil(sg);
    let lane = k.lane();
    let sgid = k.subgroup_id();
    let nsg = k.u(k.subgroups());
    let last_chunk = k.u(chunks - 1);
    let chunks_c = k.u(chunks);
    let mut chunk_ids = Vec::new();
    let mut valids = Vec::new();
    let mut qoffs = Vec::new();
    for j in 0..per_lane {
        let jc = k.u(j * sg);
        let c = k.iadd(lane, jc);
        let valid = k.ult(c, chunks_c);
        let cc = k.select_u(valid, c, last_chunk);
        let eight = k.u(8);
        qoffs.push(k.imul(cc, eight));
        chunk_ids.push(cc);
        valids.push(valid);
    }
    let kv_base4 = {
        let per_head = k.u(capacity * chunks);
        k.imul(kvh, per_head)
    };
    let cap_hd = k.u(capacity * hd);
    let kv_base = k.imul(kvh, cap_hd);
    let neg = k.f(f32::MIN);
    let maxes: Vec<_> = (0..tq).map(|_| k.var_f32(neg)).collect();
    let is_lane0 = k.ieq(lane, zero_u);
    let first_t = k.iadd(lo, sgid);
    {
        let (starts, lens, bases, maxes) = (&starts, &lens, &bases, &maxes);
        let (chunk_ids, qoffs, valids) = (&chunk_ids, &qoffs, &valids);
        k.for_(first_t, hi, nsg, |k, t| {
            let tr = k.imul(t, chunks_c);
            let kr = k.iadd(kv_base4, tr);
            let mut kf = Vec::new();
            for &cid in chunk_ids.iter() {
                let at = k.iadd(kr, cid);
                let wv = k.ld(kc4, at);
                for i in 0..4u32 {
                    let ww = k.comp(wv, i);
                    kf.push(k.lo_f(ww));
                    kf.push(k.hi_f(ww));
                }
            }
            for i in 0..tq as usize {
                let before = k.ult(t, starts[i]);
                let after = k.b_not(before);
                let inside = k.ult(t, lens[i]);
                let sees = k.land(after, inside);
                let base = bases[i];
                let mxv = maxes[i];
                let kf = &kf;
                k.if_(sees, |k| {
                    let mut a = k.f(0.0);
                    for j in 0..per_lane as usize {
                        for e in 0..8u32 {
                            let off = k.u(i as u32 * hd + e);
                            let at = k.iadd(qoffs[j], off);
                            let qv = k.sld(qs, at);
                            let zero = k.f(0.0);
                            let qv = k.select_f(valids[j], qv, zero);
                            a = k.fma(kf[j * 8 + e as usize], qv, a);
                        }
                    }
                    let sc = k.sg_fadd(a);
                    let at = k.iadd(base, t);
                    k.if_(is_lane0, |k| k.st(scores, at, sc));
                    let mx = k.get(mxv);
                    let mx = k.fmax(mx, sc);
                    k.set(mxv, mx);
                });
            }
        });
    }
    // Per row: the maximum, the exponentials and their sum (the lanes of `sdpa_rows` from the row's first key).
    let mut mxs = Vec::new();
    for v in &maxes {
        let m = k.get(*v);
        mxs.push(k.wg_reduce(m, scratch, true));
    }
    for i in 0..tq as usize {
        let local_sum = k.var_f32(zero_f);
        let begin = k.iadd(starts[i], lid);
        let (base, mx) = (bases[i], mxs[i]);
        k.for_(begin, lens[i], wgc, |k, t| {
            let at = k.iadd(base, t);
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
        let ic = k.u(i as u32);
        k.if_(is_first, |k| k.sst(invs_s, ic, inv));
    }
    // P·V: the weights `e · inv` of `PV_KEYS` keys staged for every row, then each lane on its channels of every row, the keys
    // in order from the row's first.
    let dslots = hd.div_ceil(WG);
    let accs: Vec<Vec<_>> = (0..tq).map(|_| (0..dslots).map(|_| k.var_f32(zero_f)).collect()).collect();
    let pvc = k.u(PV_KEYS);
    {
        let (accs, starts, lens) = (&accs, &starts, &lens);
        k.for_(lo, hi, pvc, |k, t0| {
            k.barrier();
            let total = k.u(tq * PV_KEYS);
            let wgc = k.u(WG);
            k.for_(lid, total, wgc, |k, e| {
                let pvc = k.u(PV_KEYS);
                let i = k.udiv(e, pvc);
                let j = k.umod(e, pvc);
                let t = k.iadd(t0, j);
                let s = k.sld(starts_s, i);
                let l = k.sld(lens_s, i);
                let before = k.ult(t, s);
                let after = k.b_not(before);
                let inside = k.ult(t, l);
                let sees = k.land(after, inside);
                let b = k.sld(bases_s, i);
                let at = k.iadd(b, t);
                let z = k.u(0);
                let at = k.select_u(sees, at, z);
                let sc = k.ld(scores, at);
                let inv = k.sld(invs_s, i);
                let pw = k.fmul(sc, inv);
                let zero = k.f(0.0);
                let pw = k.select_f(sees, pw, zero);
                k.sst(ps, e, pw);
            });
            k.barrier();
            let left = k.isub(hi, t0);
            let pvc = k.u(PV_KEYS);
            let short = k.ult(left, pvc);
            let n = k.select_u(short, left, pvc);
            let z = k.u(0);
            let one = k.u(1);
            k.for_(z, n, one, |k, jk| {
                let t = k.iadd(t0, jk);
                let tr = k.imul(t, hdc);
                let vr = k.iadd(kv_base, tr);
                for (dj, _) in (0..dslots).enumerate() {
                    let off = k.u(dj as u32 * WG);
                    let d = k.iadd(lid, off);
                    let ok = k.ult(d, hdc);
                    let z = k.u(0);
                    let ds = k.select_u(ok, d, z);
                    let vat = k.iadd(vr, ds);
                    let vh = k.ld(vc, vat);
                    let vf = k.half_to_f(vh);
                    for i in 0..tq as usize {
                        let before = k.ult(t, starts[i]);
                        let after = k.b_not(before);
                        let inside = k.ult(t, lens[i]);
                        let sees = k.land(after, inside);
                        let off = k.u(i as u32 * PV_KEYS);
                        let at = k.iadd(off, jk);
                        let pw = k.sld(ps, at);
                        let a = k.get(accs[i][dj]);
                        let f = k.fma(pw, vf, a);
                        let a = k.select_f(sees, f, a);
                        k.set(accs[i][dj], a);
                    }
                }
            });
        });
    }
    for i in 0..tq as usize {
        for dj in 0..dslots as usize {
            let off = k.u(dj as u32 * WG);
            let d = k.iadd(lid, off);
            let ok = k.ult(d, hdc);
            let ok = k.land(ok, lives[i]);
            let qb = qbases[i];
            let acc = accs[i][dj];
            k.if_(ok, |k| {
                let o = k.get(acc);
                let b = k.f_to_half(o);
                let at = k.iadd(qb, d);
                k.st(out, at, b);
            });
        }
    }
    done(format!("g_sdpa_rows_tiles_h{heads}kv{kv_heads}d{hd}c{capacity}w{window}q{tq}"), k, 7)
}

/// The geometry of [`gelu_rows`]: `width` columns of each row; element `c` of
/// row `r` of the gate at `r · g_stride + c`, of the up at `r · u_stride + u_off
/// + c`, of the output at `r · h_stride + c`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeluRows {
    pub width: u32,
    pub g_stride: u32,
    pub u_stride: u32,
    pub u_off: u32,
    pub h_stride: u32,
    /// The up in the gate's buffer (the fused `[gate | up]` rows).
    pub fused: bool,
}

/// `h = bf16(bf16(gelu(g)) · u)` of every row. Bindings `state, g, h` (fused)
/// or `state, g, u, h`; groups `ceil(m · width / 256)`.
pub fn gelu_rows(s: GeluRows, sg: u32) -> Emitted {
    gelu_rows_t(s, sg, false)
}

/// [`gelu_rows`], with `asw` also `h` in the A-register order of the coop GEMM over `K = width` (`prefill::asw_at`,
/// `HERBERT_Q4R_XASW`): one more binding after `h`.
pub fn gelu_rows_t(s: GeluRows, sg: u32, asw: bool) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let state = k.buffer(0, Elem::U32);
    let g = k.buffer(1, Elem::U16);
    let u = if s.fused { g } else { k.buffer(2, Elem::U16) };
    let h = k.buffer(if s.fused { 2 } else { 3 }, Elem::U16);
    let ha = asw.then(|| k.buffer(if s.fused { 3 } else { 4 }, Elem::U16));
    let rows_at = k.u(STATE_ROWS);
    let m = k.ld(state, rows_at);
    let n = k.u(s.width);
    let total = k.imul(m, n);
    let i = k.global_id();
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let r = k.udiv(i, n);
        let c = k.umod(i, n);
        let gs = k.u(s.g_stride);
        let us = k.u(s.u_stride);
        let uo = k.u(s.u_off);
        let hs = k.u(s.h_stride);
        let gr = k.imul(r, gs);
        let gi = k.iadd(gr, c);
        let ur = k.imul(r, us);
        let ur = k.iadd(ur, uo);
        let ui = k.iadd(ur, c);
        let hr = k.imul(r, hs);
        let hi = k.iadd(hr, c);
        let gh = k.ld(g, gi);
        let uh = k.ld(u, ui);
        let gf = k.half_to_f(gh);
        let uf = k.half_to_f(uh);
        let a = super::gemma_kernels::gelu(k, gf);
        let a = k.round_half(a);
        let o = k.fmul(a, uf);
        let b = k.f_to_half(o);
        k.st(h, hi, b);
        if let Some(ha) = ha {
            let ai = super::prefill::asw_at(k, r, c, s.width);
            k.st(ha, ai, b);
        }
    });
    done(
        format!(
            "g_gelu_rows_{}_{}_{}_{}_{}{}{}",
            s.width,
            s.g_stride,
            s.u_stride,
            s.u_off,
            s.h_stride,
            if s.fused { "_f" } else { "" },
            if asw { "_asw" } else { "" }
        ),
        k,
        if s.fused { 3 } else { 4 } + asw as u32,
    )
}

/// [`gelu_rows`] of the fused `[gate | up]` rows computed one `uvec4` of the coop GEMM's A-register order at a time
/// (`prefill::retile_xasw`'s layout over `K = width`, `HERBERT_Q4R_XASWG`): a thread reads the two columns of the four rows its
/// vector holds, writes the vector whole, and with `plain` the rows' pairs of `h` too (rows past the end: the last row's values,
/// as `retile_xasw`, `h` not written there). Bindings `state, gu (u32), h (u32), ha (uvec4)`; groups `ceil(ceil(m / 8) · width / 256)`.
pub fn gelu_rows_xasw(s: GeluRows, sg: u32, plain: bool) -> Emitted {
    assert!(s.fused && s.width % 16 == 0 && s.g_stride % 2 == 0 && s.u_stride % 2 == 0 && s.u_off % 2 == 0 && s.h_stride % 2 == 0);
    let mut k = Kernel::new(WG, sg);
    let state = k.buffer(0, Elem::U32);
    let g = k.buffer(1, Elem::U32);
    let h = k.buffer(2, Elem::U32);
    let ha = k.buffer(3, Elem::UVec4);
    let rows_at = k.u(STATE_ROWS);
    let m = k.ld(state, rows_at);
    let o = k.global_id();
    let seven = k.u(7);
    let e8 = k.u(8);
    let mf = k.iadd(m, seven);
    let mf = k.udiv(mf, e8);
    let per = k.u(s.width);
    let total = k.imul(mf, per);
    let inside = k.ult(o, total);
    k.if_(inside, |k| {
        let s16 = k.u(16);
        let l = k.umod(o, s16);
        let q = k.udiv(o, s16);
        let steps = k.u(s.width / 16);
        let st = k.umod(q, steps);
        let f = k.udiv(q, steps);
        let one = k.u(1);
        let last = k.isub(m, one);
        let three = k.u(3);
        let hi = k.shr(l, three);
        let lo = k.and(l, seven);
        let r0 = k.shl(f, three);
        let r0 = k.iadd(r0, hi);
        let col = k.shl(st, three);
        let col = k.iadd(col, lo);
        let (gs, us, uo, hs) = (k.u(s.g_stride / 2), k.u(s.u_stride / 2), k.u(s.u_off / 2), k.u(s.h_stride / 2));
        let mask = k.u(0xffff);
        let w: Vec<Word> = (0..4u32)
            .map(|i| {
                let r = k.u(2 * i);
                let r = k.iadd(r0, r);
                let over = k.ult(last, r);
                let rc = k.select_u(over, last, r);
                let gi = k.imul(rc, gs);
                let gi = k.iadd(gi, col);
                let ui = k.imul(rc, us);
                let ui = k.iadd(ui, uo);
                let ui = k.iadd(ui, col);
                let gw = k.ld(g, gi);
                let uw = k.ld(g, ui);
                let halves: Vec<Word> = (0..2u32)
                    .map(|j| {
                        let (gh, uh) = if j == 0 {
                            (k.and(gw, mask), k.and(uw, mask))
                        } else {
                            (k.shr(gw, s16), k.shr(uw, s16))
                        };
                        let gf = k.half_to_f(gh);
                        let uf = k.half_to_f(uh);
                        let a = super::gemma_kernels::gelu(k, gf);
                        let a = k.round_half(a);
                        let o = k.fmul(a, uf);
                        k.f_to_half(o)
                    })
                    .collect();
                let hi = k.shl(halves[1], s16);
                let word = k.or(halves[0], hi);
                if plain {
                    let real = k.ult(r, m);
                    k.if_(real, |k| {
                        let hi_ = k.imul(rc, hs);
                        let hi_ = k.iadd(hi_, col);
                        k.st(h, hi_, word);
                    });
                }
                word
            })
            .collect();
        let v = k.uvec4([w[0], w[1], w[2], w[3]]);
        k.st(ha, o, v);
    });
    done(
        format!("g_gelu_rows_xasw_{}_{}_{}_{}_{}{}", s.width, s.g_stride, s.u_stride, s.u_off, s.h_stride, if plain { "" } else { "_nh" }),
        k,
        4,
    )
}

/// The scratch `f32` words of [`sdpa_split`] for `heads` heads and `splits`
/// splits: the partial sums `[heads · splits][hd]`, then `(max, sum)` pairs.
pub fn split_scratch_words(heads: u32, splits: u32, hd: u32) -> u32 {
    heads * splits * (hd + 2)
}

/// Positions of one split of the scores: `ceil(capacity / splits)`.
pub fn split_chunk(capacity: u32, splits: u32) -> u32 {
    capacity.div_ceil(splits)
}

/// Whether [`sdpa_split`] serves a head width on this subgroup size.
pub fn sdpa_split_fits(hd: u32, sg: u32) -> bool {
    let chunks = hd / 8;
    let lanes_ok = if chunks <= sg { chunks.is_power_of_two() && sg.is_multiple_of(chunks) } else { chunks.is_multiple_of(sg) };
    let threads_ok = if hd >= WG { hd.is_multiple_of(WG) } else { WG.is_multiple_of(hd) };
    hd.is_multiple_of(8) && lanes_ok && threads_ok
}

/// Decode attention of one token, over `splits` slices of the visible
/// positions: group `g = head · splits + split` computes its slice's scores
/// (a subgroup per key, lanes on neighbouring chunks of the key row, the
/// query in registers), their local softmax statistics and the weighted sum of
/// the values; [`sdpa_combine`] joins the slices. Same masks as
/// [`super::gemma_kernels::sdpa`] (`state[1]` the position, `state[3]` the end
/// of the range a sliding layer shows). Bindings `state, q, k_cache (u16),
/// v_cache, scores (f32), partial (f32), k_cache (uvec4)`; groups `heads ·
/// splits`.
pub fn sdpa_split(heads: u32, kv_heads: u32, hd: u32, capacity: u32, window: u32, splits: u32, sg: u32) -> Emitted {
    sdpa_split_gq(heads, kv_heads, hd, capacity, window, splits, 1, sg)
}

/// [`sdpa_split`] with `gq` query heads of a KV head's group per workgroup: the keys and values are read once for the `gq` heads (each
/// head its own scores, running statistics and accumulators). Group `g = (head / gq) · splits + split`; `gq == 1` is [`sdpa_split`]. The
/// partial layout and [`sdpa_combine`] are unchanged. Groups `heads / gq · splits`.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_split_gq(heads: u32, kv_heads: u32, hd: u32, capacity: u32, window: u32, splits: u32, gq: u32, sg: u32) -> Emitted {
    sdpa_split_gqs(heads, kv_heads, hd, capacity, window, splits, gq, hd, 1.0, sg)
}

/// [`sdpa_split_gq`] with the query rows `q_stride` 16-bit values apart (Qwen3.5's `qkv` interleaves each head's query and gate:
/// `2 · hd`) and the scores multiplied by `scale` (Qwen3.5: `1/√hd`; Gemma 4's are not scaled); `q_stride == hd`, `scale == 1` is
/// [`sdpa_split_gq`].
#[allow(clippy::too_many_arguments)]
pub fn sdpa_split_gqs(heads: u32, kv_heads: u32, hd: u32, capacity: u32, window: u32, splits: u32, gq: u32, q_stride: u32, scale: f32, sg: u32) -> Emitted {
    sdpa_split_sel(heads, kv_heads, hd, capacity, window, splits, gq, q_stride, scale, None, None, sg)
}

/// The rows of a batch in one dispatch ([`sdpa_split_sel`]'s `batch`, Qwen4's QSA rows, `qsa.batch1`): groups `rows · heads / gq ·
/// splits`, row `g / (heads / gq · splits)`; each row its state (`[rows][4]`), its query row (`q_row` 16-bit values apart), its
/// scores and partial sums (one row's worth apart), its selection (`capacity + 16` apart) or gathered K/V (`kv_heads · capacity ·
/// hd` apart). Per row the same work in the same order as one dispatch per row.
#[derive(Clone, Copy, Debug)]
pub struct SplitRows {
    pub q_row: u32,
}

/// The joined rows of a batch ([`sdpa_combine`] for the gated rows of Qwen, `kernels::sdpa_combine`'s `batch`): groups `rows ·
/// heads`, each row its `qkv` row, partial sums and output row.
#[derive(Clone, Copy, Debug)]
pub struct CombineRows {
    pub qkv_row: u32,
    pub out_row: u32,
}

/// [`sdpa_split_gqs`] over positions chosen by a selection (Qwen4's QSA, `qsa.direct`): with `sel = Some(cache)`, the
/// `capacity` positions the state shows are indices into `sel` (binding 8, `u32`), and key or value `t` is row `sel[t]` of
/// caches of `cache` rows (`[kv_head][cache][hd]`), read where they are instead of out of a gathered copy: the same values in
/// the same order as over `qsa_kernels::qsa_gather`'s rows, so the same sums. Bindings [`sdpa_split_gqs`]'s then `sel`.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_split_sel(heads: u32, kv_heads: u32, hd: u32, capacity: u32, window: u32, splits: u32, gq: u32, q_stride: u32, scale: f32, sel: Option<u32>, batch: Option<SplitRows>, sg: u32) -> Emitted {
    sdpa_split_sel_format(heads, kv_heads, hd, capacity, window, splits, gq, q_stride, scale, sel, batch, sg, super::kv8::Layout::Fp16)
}

pub(super) fn sdpa_split_sel_format(heads: u32, kv_heads: u32, hd: u32, capacity: u32, window: u32, splits: u32, gq: u32, q_stride: u32, scale: f32, sel: Option<u32>, batch: Option<SplitRows>, sg: u32, layout: super::kv8::Layout) -> Emitted {
    assert!(sdpa_split_fits(hd, sg));
    assert!(gq >= 1 && (heads / kv_heads).is_multiple_of(gq), "{gq} heads a group of {}", heads / kv_heads);
    let mut k = Kernel::new(WG, sg);
    let state = k.buffer(0, Elem::U32);
    let q = k.buffer(1, Elem::U16);
    let _kc = k.buffer(2, Elem::U16);
    let _vc = k.buffer(3, Elem::U16);
    let scores = k.buffer(4, Elem::F32);
    k.coherent(scores);
    let partial = k.buffer(5, Elem::F32);
    let kc4 = k.buffer(6, if layout.compact() { Elem::U32 } else { Elem::UVec4 });
    let vc4 = k.buffer(7, if layout.compact() { Elem::U32 } else { Elem::UVec4 });
    let scratch = k.shared(k.subgroups() + 1, true);
    let chunks = hd / 8;
    let lanes = chunks.min(sg);
    let per_lane = chunks / lanes;
    let per_sg = sg / lanes;
    // The values: a thread takes one 8-channel chunk of the row and every `vslices`-th key.
    assert!(WG.is_multiple_of(chunks), "{chunks} chunks in a workgroup of {WG}");
    let vslices = WG / chunks;
    let dper = hd.div_ceil(WG);
    let part = k.shared(vslices * hd, true);
    let g = k.flat_group();
    let lid = k.local_id();
    let splits_c = k.u(splits);
    // `batch`: the row of the group and its offsets into the per-row buffers (0 for one row).
    let per_row = heads / gq * splits;
    let score_row = heads * splits * split_chunk(capacity, splits);
    let part_row = heads * splits * (hd + 2);
    let (row, g) = match batch {
        Some(_) => {
            let pr = k.u(per_row);
            (Some(k.udiv(g, pr)), k.umod(g, pr))
        }
        None => (None, g),
    };
    // `row · stride` (none for one row: the SPIR-V of one row is the kernel's as before).
    let row_off = |k: &mut Kernel, stride: u32| {
        row.filter(|_| stride > 0).map(|r| {
            let c = k.u(stride);
            k.imul(r, c)
        })
    };
    let add = |k: &mut Kernel, a: rspirv::spirv::Word, off: Option<rspirv::spirv::Word>| match off {
        Some(o) => k.iadd(a, o),
        None => a,
    };
    let st_off = row_off(&mut k, 4);
    let q_off = row_off(&mut k, batch.map_or(0, |b| b.q_row));
    let sc_off = row_off(&mut k, score_row);
    let pt_off = row_off(&mut k, part_row);
    let sel_off = row_off(&mut k, capacity + 16);
    let kv_off4 = row_off(&mut k, if sel.is_some() { 0 } else { kv_heads * capacity * (hd / 8) });
    let hg = k.udiv(g, splits_c);
    let s = k.umod(g, splits_c);
    let gq_c = k.u(gq);
    let h0 = k.imul(hg, gq_c);
    let p = {
        let at = k.u(STATE_POS);
        let at = add(&mut k, at, st_off);
        k.ld(state, at)
    };
    let one_u = k.u(1);
    let causal = k.iadd(p, one_u);
    let len = if window > 0 {
        let at = k.u(3);
        let at = add(&mut k, at, st_off);
        let vis = k.ld(state, at);
        let lt = k.ult(causal, vis);
        k.select_u(lt, vis, causal)
    } else {
        causal
    };
    let start = if window > 0 {
        let wc = k.u(window);
        let over = k.ult(wc, causal);
        let sub = k.isub(causal, wc);
        let z = k.u(0);
        k.select_u(over, sub, z)
    } else {
        k.u(0)
    };
    // This split's positions `[lo, hi)`.
    let span = k.isub(len, start);
    let sm1 = k.u(splits - 1);
    let rounded = k.iadd(span, sm1);
    let chunk = k.udiv(rounded, splits_c);
    let off = k.imul(s, chunk);
    let lo = k.iadd(start, off);
    let hi_raw = k.iadd(lo, chunk);
    let hi_lt = k.ult(hi_raw, len);
    let hi = k.select_u(hi_lt, hi_raw, len);
    let lo_ok = k.ult(lo, len);
    let hi = k.select_u(lo_ok, hi, lo);
    let group = k.u(heads / kv_heads);
    let kvh = k.udiv(h0, group);
    let hdc = k.u(hd);
    let lane = k.lane();
    let sgid = k.subgroup_id();
    let lanes_c = k.u(lanes);
    let slot = k.udiv(lane, lanes_c);
    let sub_lane = k.umod(lane, lanes_c);
    // q_regs[head of the group][chunk of the lane][8 values]
    let mut q_regs: Vec<Vec<Vec<rspirv::spirv::Word>>> = Vec::new();
    let q_stride_c = k.u(q_stride);
    for hh in 0..gq {
        let hhc = k.u(hh);
        let hidx = k.iadd(h0, hhc);
        let q_base = k.imul(hidx, q_stride_c);
        let q_base = add(&mut k, q_base, q_off);
        let mut per_chunk = Vec::new();
        for j in 0..per_lane {
            let jc = k.u(j * lanes);
            let c = k.iadd(sub_lane, jc);
            let eight = k.u(8);
            let c8 = k.imul(c, eight);
            let mut vals = Vec::new();
            for i in 0..8 {
                let ic = k.u(i);
                let e = k.iadd(c8, ic);
                let at = k.iadd(q_base, e);
                let qh = k.ld(q, at);
                vals.push(k.half_to_f(qh));
            }
            per_chunk.push(vals);
        }
        q_regs.push(per_chunk);
    }
    let chunks_c = k.u(chunks);
    let rows_kv = sel.unwrap_or(capacity);
    let kv_base4 = {
        let per_head = k.u(rows_kv * chunks);
        let b = k.imul(kvh, per_head);
        add(&mut k, b, kv_off4)
    };
    // The cache row of position `t`: `sel[t]` over a selection, else `t`.
    let selb = sel.map(|_| k.buffer(8, Elem::U32));
    let row_of = |k: &mut Kernel, t: rspirv::spirv::Word| match selb {
        Some(b) => {
            let at = add(k, t, sel_off);
            k.ld(b, at)
        }
        None => t,
    };
    let score_cap = k.u(split_chunk(capacity, splits));
    // Row of scores of head `hh` of the group: `(head · splits + split) · score_cap`.
    let row_bases: Vec<_> = (0..gq)
        .map(|hh| {
            let hhc = k.u(hh);
            let hidx = k.iadd(h0, hhc);
            let hs = k.imul(hidx, splits_c);
            let gi = k.iadd(hs, s);
            let b = k.imul(gi, score_cap);
            add(&mut k, b, sc_off)
        })
        .collect();
    let neg = k.f(f32::MIN);
    let local_max: Vec<_> = (0..gq).map(|_| k.var_f32(neg)).collect();
    let per_sg_c = k.u(per_sg);
    let nsg_keys = k.u(k.subgroups() * per_sg);
    let first = {
        let a = k.imul(sgid, per_sg_c);
        k.iadd(lo, a)
    };
    let last_key = k.isub(hi, one_u);
    let zero_u = k.u(0);
    let writer = k.ieq(sub_lane, zero_u);
    k.for_(first, hi, nsg_keys, |k, t0| {
        let t = k.iadd(t0, slot);
        let valid = k.ult(t, hi);
        let tc = k.select_u(valid, t, last_key);
        let tc = row_of(k, tc);
        let kb = k.imul(tc, chunks_c);
        let kb = k.iadd(kv_base4, kb);
        let mut acc: Vec<_> = (0..gq).map(|_| k.f(0.0)).collect();
        for j in 0..per_lane as usize {
            let jc = k.u(j as u32 * lanes);
            let c = k.iadd(sub_lane, jc);
            let at = k.iadd(kb, c);
            let wv = super::kv8::load(k, kc4, at, layout);
            for i in 0..4u32 {
                let ww = k.comp(wv, i);
                let lo_f = k.lo_f(ww);
                let hi_f = k.hi_f(ww);
                for hh in 0..gq as usize {
                    acc[hh] = k.fma(lo_f, q_regs[hh][j][2 * i as usize], acc[hh]);
                    acc[hh] = k.fma(hi_f, q_regs[hh][j][2 * i as usize + 1], acc[hh]);
                }
            }
        }
        for hh in 0..gq as usize {
            let sc = if lanes > 1 { k.sg_fadd_clustered(acc[hh], lanes) } else { acc[hh] };
            let sc = if scale != 1.0 {
                let f = k.f(scale);
                k.fmul(sc, f)
            } else {
                sc
            };
            let ok = k.land(writer, valid);
            let rel = k.isub(t, lo);
            let at = k.iadd(row_bases[hh], rel);
            k.if_(ok, |k| k.st(scores, at, sc));
            let m = k.get(local_max[hh]);
            let cand = k.fmax(m, sc);
            let m = k.select_f(valid, cand, m);
            k.set(local_max[hh], m);
        }
    });
    let n_here = k.isub(hi, lo);
    let step = k.u(WG);
    let zero = k.f(0.0);
    let mut mxs = Vec::new();
    let mut totals = Vec::new();
    for hh in 0..gq as usize {
        let m = k.get(local_max[hh]);
        let mx = k.wg_reduce(m, scratch, true);
        let local_sum = k.var_f32(zero);
        let row_base = row_bases[hh];
        k.for_(lid, n_here, step, |k, r| {
            let at = k.iadd(row_base, r);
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
        mxs.push(mx);
        totals.push(total);
    }
    // Weighted sum of the values, one accumulator per head and channel of the thread's chunk.
    let chunks_v = k.u(chunks);
    let cidx = k.umod(lid, chunks_v);
    let sl = k.udiv(lid, chunks_v);
    let vslices_c = k.u(vslices);
    let kv_base_v = {
        let per_head = k.u(rows_kv * chunks);
        let b = k.imul(kvh, per_head);
        add(&mut k, b, kv_off4)
    };
    let out_bases: Vec<_> = (0..gq)
        .map(|hh| {
            let hhc = k.u(hh);
            let hidx = k.iadd(h0, hhc);
            let hs = k.imul(hidx, splits_c);
            let gi = k.iadd(hs, s);
            let b = k.imul(gi, hdc);
            add(&mut k, b, pt_off)
        })
        .collect();
    let accs: Vec<Vec<_>> = (0..gq).map(|_| (0..8).map(|_| k.var_f32(zero)).collect()).collect();
    k.for_(sl, n_here, vslices_c, |k, rel| {
        let t = k.iadd(lo, rel);
        let t = row_of(k, t);
        let row = k.imul(t, chunks_v);
        let row = k.iadd(kv_base_v, row);
        let at = k.iadd(row, cidx);
        let wv = super::kv8::load(k, vc4, at, layout);
        let mut vals = Vec::with_capacity(8);
        for i in 0..4u32 {
            let ww = k.comp(wv, i);
            vals.push(k.lo_f(ww));
            vals.push(k.hi_f(ww));
        }
        for hh in 0..gq as usize {
            let sat = k.iadd(row_bases[hh], rel);
            let e = k.ld(scores, sat);
            for (ch, &v) in vals.iter().enumerate() {
                let a = k.get(accs[hh][ch]);
                let a = k.fma(e, v, a);
                k.set(accs[hh][ch], a);
            }
        }
    });
    let eight_c = k.u(8);
    let c8 = k.imul(cidx, eight_c);
    let hd_c = k.u(hd);
    let slot_base = k.imul(sl, hd_c);
    let slot_base = k.iadd(slot_base, c8);
    for hh in 0..gq as usize {
        for ch in 0..8u32 {
            let a = k.get(accs[hh][ch as usize]);
            let chc = k.u(ch);
            let at = k.iadd(slot_base, chc);
            k.sst(part, at, a);
        }
        k.barrier();
        for r in 0..dper {
            let rc = k.u(r * WG);
            let d = k.iadd(lid, rc);
            let inside = k.ult(d, hd_c);
            k.if_(inside, |k| {
                let mut sum = k.sld(part, d);
                for sidx in 1..vslices {
                    let o = k.u(sidx * hd);
                    let at = k.iadd(d, o);
                    let pv = k.sld(part, at);
                    sum = k.fadd(sum, pv);
                }
                let at = k.iadd(out_bases[hh], d);
                k.st(partial, at, sum);
            });
        }
        k.barrier();
    }
    // `(max, sum)` of the slice after all the partial vectors.
    let zero_u2 = k.u(0);
    let first_thread = k.ieq(lid, zero_u2);
    k.if_(first_thread, |k| {
        let n_vec = k.u(heads * splits * hd);
        let two = k.u(2);
        for hh in 0..gq as usize {
            let hhc = k.u(hh as u32);
            let hidx = k.iadd(h0, hhc);
            let hs = k.imul(hidx, splits_c);
            let gi = k.iadd(hs, s);
            let go = k.imul(gi, two);
            let at = k.iadd(n_vec, go);
            let at = add(k, at, pt_off);
            k.st(partial, at, mxs[hh]);
            let one = k.u(1);
            let at2 = k.iadd(at, one);
            k.st(partial, at2, totals[hh]);
        }
    });
    let qs = if q_stride != hd { format!("_qs{q_stride}") } else { String::new() };
    let qs = if scale != 1.0 { format!("{qs}_sc{:08x}", scale.to_bits()) } else { qs };
    let qs = match sel {
        Some(c) => format!("{qs}_sel{c}"),
        None => qs,
    };
    let qs = match batch {
        Some(b) => format!("{qs}_rows{}", b.q_row),
        None => qs,
    };
    let suffix = layout.suffix();
    done(format!("g_sdpa_split_h{heads}kv{kv_heads}d{hd}c{capacity}w{window}s{splits}v8{}{qs}{suffix}", if gq > 1 { format!("_gq{gq}") } else { String::new() }), k, if sel.is_some() { 9 } else { 8 })
}

/// Joins the slices of [`sdpa_split`]: `out[head][d] = Σ_s e^{m_s − M} a_s[d] /
/// Σ_s e^{m_s − M} l_s`. One group per head. Bindings `partial, out (bf16)`.
pub fn sdpa_combine(heads: u32, hd: u32, splits: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let partial = k.buffer(0, Elem::F32);
    let out = k.buffer(1, Elem::U16);
    let h = k.flat_group();
    let lid = k.local_id();
    let hdc = k.u(hd);
    let base_ml = k.u(heads * splits * hd);
    let neg = k.f(f32::MIN);
    let mut ms = Vec::new();
    let mut ls = Vec::new();
    let splits_c = k.u(splits);
    let two = k.u(2);
    let one = k.u(1);
    for s in 0..splits {
        let sc = k.u(s);
        let hs = k.imul(h, splits_c);
        let g = k.iadd(hs, sc);
        let go = k.imul(g, two);
        let at = k.iadd(base_ml, go);
        let m = k.ld(partial, at);
        let at1 = k.iadd(at, one);
        let l = k.ld(partial, at1);
        ms.push(m);
        ls.push(l);
    }
    let mut mx = neg;
    for &m in &ms {
        mx = k.fmax(mx, m);
    }
    let mut den = k.f(0.0);
    let mut ws = Vec::new();
    for s in 0..splits as usize {
        let d = k.fsub(ms[s], mx);
        let w = k.exp(d);
        let lw = k.fmul(w, ls[s]);
        den = k.fadd(den, lw);
        ws.push(w);
    }
    let inv = {
        let o = k.f(1.0);
        k.fdiv(o, den)
    };
    let step = k.u(WG);
    k.for_(lid, hdc, step, |k, d| {
        let mut acc = k.f(0.0);
        for s in 0..splits {
            let sc = k.u(s);
            let hs = k.imul(h, splits_c);
            let g = k.iadd(hs, sc);
            let go = k.imul(g, hdc);
            let at = k.iadd(go, d);
            let a = k.ld(partial, at);
            acc = k.fma(ws[s as usize], a, acc);
        }
        let o = k.fmul(acc, inv);
        let b = k.f_to_half(o);
        let oat = k.imul(h, hdc);
        let oat = k.iadd(oat, d);
        k.st(out, oat, b);
    });
    done(format!("g_sdpa_combine_h{heads}d{hd}s{splits}"), k, 2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::half16::{from_f32 as f32_to_half, to_f32 as half_to_f32};
    use crate::vk::context::Gpu;
    use crate::vk::memory::{Arena, Place};
    use crate::vk::pipeline::{Pipeline, Range};

    /// [`sdpa_rows_tiles`] against [`sdpa_rows`] on Gemma 4's shapes (8 heads of 256 over one K/V head with a window, of 512
    /// without), a K/V head shared by four query heads, a short window that cuts every row, and an image block that sees past its
    /// causal end (`state[4]`): blocks of one row, on a tile's edges, with a partial last tile, at position 0 and further on.
    /// Every tile the device's workgroup memory holds gives the same bits as the rows, and none writes a row past the block.
    /// Needs a Vulkan device (`HERBERT_VK_TEST_DEVICE=d` to pick one): `cargo test --release sdpa_rows_tiles -- --nocapture`.
    /// Without one it fails, unless `HERBERT_VK_TEST_NO_DEVICE=1` says to skip it.
    #[test]
    fn sdpa_rows_tiles_match_the_rows() {
        let gpu = match Gpu::open(std::env::var("HERBERT_VK_TEST_DEVICE").ok().as_deref(), None) {
            Ok(g) => g,
            Err(e) if std::env::var_os("HERBERT_VK_TEST_NO_DEVICE").is_some() => {
                eprintln!("SKIPPED sdpa_rows_tiles_match_the_rows: no Vulkan device ({e})");
                return;
            }
            Err(e) => panic!("no Vulkan device ({e}); HERBERT_VK_TEST_NO_DEVICE=1 skips this test"),
        };
        let sg = gpu.subgroup;
        let limit = gpu.props.limits.max_compute_shared_memory_size;
        eprintln!("{} · subgroup {sg} · workgroup memory {limit}", gpu.summary());
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = |s: f32| -> u16 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let u: f32 = (0..4).map(|i| ((seed >> (16 * i)) & 0xffff) as f32 / 65535.0).sum::<f32>() - 2.0;
            f32_to_half(u * s)
        };
        let bytes16 = |v: &[u16]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let words = |v: &[u32]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let cap = 1024u32;
        type Case = (u32, u32, u32, u32, &'static [(u32, u32, u32)]);
        // (heads, kv heads, head width, window, [(position of row 0, rows, visible end)]).
        let cases: [Case; 5] = [
            (8, 1, 256, 512, &[(0, 1, 0), (0, 3, 0), (0, 31, 0), (0, 32, 0), (0, 33, 0), (0, 333, 0), (600, 77, 0), (900, 124, 0)]),
            (8, 1, 512, 0, &[(0, 1, 0), (0, 17, 0), (0, 64, 0), (0, 300, 0), (700, 9, 0), (700, 250, 0)]),
            (8, 2, 128, 0, &[(0, 5, 0), (0, 129, 0), (400, 100, 0)]),
            (8, 1, 256, 40, &[(0, 100, 0), (37, 70, 0), (500, 33, 0)]),
            (8, 1, 256, 40, &[(10, 60, 70), (100, 280, 380), (0, 16, 16)]),
        ];
        let mut arena = Arena::new(&gpu).expect("arena");
        for (heads, kvh, hd, window, runs) in cases {
            let tqs: Vec<u32> = [32u32, 16, 8, 4].into_iter().filter(|&tq| sdpa_rows_tiles_bytes(hd, tq, sg) <= limit).collect();
            assert!(!tqs.is_empty(), "no tile fits {limit} bytes");
            let max_m = runs.iter().map(|r| r.1).max().unwrap() as usize;
            let width = (heads * hd) as usize;
            let qv: Vec<u16> = (0..max_m * width).map(|_| rnd(1.0)).collect();
            let kv: Vec<u16> = (0..(kvh * cap * hd) as usize).map(|_| rnd(1.0)).collect();
            let vv: Vec<u16> = (0..(kvh * cap * hd) as usize).map(|_| rnd(1.0)).collect();
            let qb = arena.alloc_with(&gpu, &bytes16(&qv), Place::Device).expect("q");
            let kb = arena.alloc_with(&gpu, &bytes16(&kv), Place::Device).expect("k");
            let vb = arena.alloc_with(&gpu, &bytes16(&vv), Place::Device).expect("v");
            let sb = arena.alloc(&gpu, (max_m * heads as usize * cap as usize * 4) as u64, Place::Device).expect("scores");
            let ob = arena.alloc(&gpu, (max_m * width * 2) as u64, Place::Device).expect("out");
            let st = arena.alloc(&gpu, 32, Place::Device).expect("state");
            let sentinel = vec![0x7fc1u16; max_m * width];
            let row = Pipeline::new(&gpu, &sdpa_rows(heads, kvh, hd, cap, window, sg)).expect("rows");
            let tiles: Vec<_> = tqs.iter().map(|&tq| (tq, Pipeline::new(&gpu, &sdpa_rows_tiles(heads, kvh, hd, cap, window, tq, sg)).expect("tiles"))).collect();
            let run = |arena: &mut Arena, p: &Pipeline, pos: u32, m: u32, vis: u32, groups: u32| -> Vec<u16> {
                arena.upload(&gpu, ob, 0, &bytes16(&sentinel)).expect("upload");
                arena.upload(&gpu, st, 0, &words(&[0, pos, 0, m, vis, 0, 0, 0])).expect("upload");
                let ranges = [Range::whole(st), Range::whole(qb), Range::whole(kb), Range::whole(vb), Range::whole(sb), Range::whole(ob), Range::whole(kb)];
                gpu.run_once(|cb| p.dispatch(&gpu, cb, &ranges, groups)).expect("run");
                let b = arena.download(&gpu, ob, 0, max_m * width * 2).expect("download");
                b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
            };
            for &(pos, m, vis) in runs {
                let r = run(&mut arena, &row, pos, m, vis, m * heads);
                let n = m as usize * width;
                assert!(r[n..].iter().all(|&x| x == 0x7fc1), "rows wrote past {m}");
                assert!(r[..n].iter().all(|&x| half_to_f32(x).is_finite()), "rows: not finite");
                let mut line = format!("h{heads} kv{kvh} d{hd} w{window} pos {pos} m {m} vis {vis}:");
                for (tq, p) in &tiles {
                    let a = run(&mut arena, p, pos, m, vis, m.div_ceil(*tq) * heads);
                    assert!(a[n..].iter().all(|&x| x == 0x7fc1), "tiles of {tq} wrote past {m} rows");
                    let differ = r[..n].iter().zip(&a[..n]).filter(|(x, y)| x != y).count();
                    let worst = r[..n].iter().zip(&a[..n]).map(|(&x, &y)| (half_to_f32(x) - half_to_f32(y)).abs()).fold(0f32, f32::max);
                    line += &format!(" tiles of {tq}: {differ} differ (max |Δ| {worst:.1e});");
                    assert_eq!(differ, 0, "{line}");
                }
                eprintln!("{line}");
            }
            row.destroy(&gpu);
            for (_, p) in &tiles {
                p.destroy(&gpu);
            }
        }
        arena.destroy(&gpu);
    }
}
