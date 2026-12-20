//! The emitted kernels of a prefill block: `m` rows of the prompt at once
//! (`m ≤ prefill.block`, read from `state[ROWS]`, the first row's position from
//! `state[POS]`). Same numerical contract as the decode kernels, which are left
//! untouched: one rounding to nearest even at the output of each kernel.
//!
//! The projections are a GEMM `Y[m][N] = X[m][K]·Wᵀ` (`W` `[N][K]`, the
//! checkpoint's layout); the DeltaNet conv and recurrence walk the rows in
//! order inside the kernel, their state held in registers for the whole block.

use super::kernels::{done, pos};
use super::types::{AttnShape, DeltaShape, Emitted, Out, STATE_ROWS};
use crate::spv::{Buf, CoopElem, Elem, Kernel, COOP_HALF};
use rspirv::spirv::Word;

fn rows(k: &mut Kernel, state: Buf) -> Word {
    let i = k.u(STATE_ROWS);
    k.ld(state, i)
}

/// The output tile `(gm, gn)` of group `g` in a GEMM of `m` rows (tiles of
/// `bm`) and `n_tiles` column tiles. `m_first`: consecutive groups walk the
/// row tiles of one column tile, so a tile of `W` serves every row tile while
/// it is in the cache; otherwise they walk the column tiles of one row tile,
/// and each row tile reads all of `W` again.
fn tile_of(k: &mut Kernel, g: Word, m: Word, bm: u32, n_tiles: u32, m_first: bool) -> (Word, Word) {
    if m_first {
        let round = k.u(bm - 1);
        let bmc = k.u(bm);
        let mm = k.iadd(m, round);
        let mb = k.udiv(mm, bmc);
        (k.umod(g, mb), k.udiv(g, mb))
    } else {
        let nb = k.u(n_tiles);
        (k.udiv(g, nb), k.umod(g, nb))
    }
}

/// `x[r] = embed[tokens[r]]` for the `m` rows. Bindings `state, tokens (u32),
/// table (u32 pairs), x (u32 pairs)`; groups `ceil(m · hidden / 2 / 256)`.
pub fn embed_rows(hidden: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(256, sg);
    let state = k.buffer(0, Elem::U32);
    let tokens = k.buffer(1, Elem::U32);
    let table = k.buffer(2, Elem::U32);
    let x = k.buffer(3, Elem::U32);
    let words = k.u(hidden / 2);
    let m = rows(&mut k, state);
    let total = k.imul(m, words);
    let i = k.global_id();
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let r = k.udiv(i, words);
        let c = k.umod(i, words);
        let token = k.ld(tokens, r);
        let at = k.imul(token, words);
        let at = k.iadd(at, c);
        let v = k.ld(table, at);
        k.st(x, i, v);
    });
    done(format!("embed_rows_{hidden}"), k, 4)
}

/// [`embed_rows`] from a quantised table ([`crate::vk::kernels::embed_q`]'s modes `q8`): the `m` rows dequantised to the
/// engine's 16-bit format. Bindings `state, tokens (u32), data (u32), x (16-bit), scales (u32)`; one invocation per element,
/// groups `ceil(m · hidden / 256)`.
pub fn embed_rows_q(hidden: u32, sg: u32, q8: u32) -> Emitted {
    assert!(hidden.is_multiple_of(32) && (1..=5).contains(&q8), "embed_rows_q: hidden {hidden}, mode {q8}");
    let mut k = Kernel::new(256, sg);
    let state = k.buffer(0, Elem::U32);
    let tokens = k.buffer(1, Elem::U32);
    let data = k.buffer(2, Elem::U32);
    let x = k.buffer(3, Elem::U16);
    let scales = k.buffer(4, Elem::U32);
    let n = k.u(hidden);
    let m = rows(&mut k, state);
    let total = k.imul(m, n);
    let i = k.global_id();
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let r = k.udiv(i, n);
        let c = k.umod(i, n);
        let token = k.ld(tokens, r);
        let row = k.imul(token, n);
        let j = k.iadd(row, c);
        let v = crate::vk::kernels::embed_q_value(k, data, scales, token, j, q8);
        let h = k.f_to_half(v);
        k.st(x, i, h);
    });
    done(format!("embed_rows_q{q8}_{hidden}"), k, 5)
}

/// RMSNorm of each row, one group per row. Bindings `x, w, y` (bf16); groups `m`.
pub fn rmsnorm_rows(d: u32, eps: f32, plus_one: bool, sg: u32) -> Emitted {
    rmsnorm_rows_t(d, eps, plus_one, sg, false)
}

/// The index, in halves, of element `(r, col)` of an f16 `[rows][kdim]` X laid out as [`retile_xasw`] does (`HERBERT_Q4R_XASW`):
/// vector `((r / 8) · kdim / 16 + col / 16) · 16 + (r % 2) · 8 + (col / 2) % 8`, word `(r % 8) / 2`, half `col % 2`.
pub fn asw_at(k: &mut Kernel, r: Word, col: Word, kdim: u32) -> Word {
    let three = k.u(3);
    let one = k.u(1);
    let seven = k.u(7);
    let four = k.u(4);
    let f = k.shr(r, three);
    let steps = k.u(kdim / 16);
    let v = k.imul(f, steps);
    let st = k.shr(col, four);
    let v = k.iadd(v, st);
    let v = k.shl(v, four);
    let rl = k.and(r, one);
    let rl = k.shl(rl, three);
    let v = k.iadd(v, rl);
    let c = k.shr(col, one);
    let c = k.and(c, seven);
    let v = k.iadd(v, c);
    let v = k.shl(v, three);
    let i = k.and(r, seven);
    let i = k.shr(i, one);
    let i = k.shl(i, one);
    let v = k.iadd(v, i);
    let h = k.and(col, one);
    k.iadd(v, h)
}

/// [`rmsnorm_rows`]; `asw`: the output also written into binding 3 in the order of [`asw_at`] (`d` as K).
pub fn rmsnorm_rows_t(d: u32, eps: f32, plus_one: bool, sg: u32, asw: bool) -> Emitted {
    let wg = 256;
    let mut k = Kernel::new(wg, sg);
    let x = k.buffer(0, Elem::U16);
    let w = k.buffer(1, Elem::U16);
    let y = k.buffer(2, Elem::U16);
    let ya = asw.then(|| k.buffer(3, Elem::U16));
    let scratch = k.shared(k.subgroups() + 1, true);
    let row = k.flat_group();
    let dc = k.u(d);
    let base = k.imul(row, dc);
    let lid = k.local_id();
    let step = k.u(wg);
    let zero = k.f(0.0);
    let acc = k.var_f32(zero);
    k.for_(lid, dc, step, |k, i| {
        let at = k.iadd(base, i);
        let h = k.ld(x, at);
        let v = k.half_to_f(h);
        let a = k.get(acc);
        let s = k.fma(v, v, a);
        k.set(acc, s);
    });
    let a = k.get(acc);
    let ss = k.wg_reduce(a, scratch, false);
    let inv_d = k.f(1.0 / d as f32);
    let e = k.f(eps);
    let mm = k.fmul(ss, inv_d);
    let mm = k.fadd(mm, e);
    let r = k.sqrt(mm);
    let one = k.f(1.0);
    let inv = k.fdiv(one, r);
    k.for_(lid, dc, step, |k, i| {
        let at = k.iadd(base, i);
        let h = k.ld(x, at);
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
        k.st(y, at, b);
        if let Some(ya) = ya {
            let ai = asw_at(k, row, i, d);
            k.st(ya, ai, b);
        }
    });
    done(format!("rmsnorm_rows_{d}{}{}", if plus_one { "_p1" } else { "" }, if asw { "_asw" } else { "" }), k, if asw { 4 } else { 3 })
}

/// [`rmsnorm_rows`] of 8 rows a workgroup, `y` also written one `uvec4` of the coop GEMM's A-register order at a time
/// (`retile_xasw`'s layout over `K = d`, `HERBERT_Q4R_XASWN`): each row's sum of squares as [`rmsnorm_rows`] (the same threads,
/// the same order: the same bits), then a thread per vector of the 8 rows. Rows past the end: the last row's values in the
/// vector, `y` not written there. Bindings `state, x (u32), w (u32), y (u32), ya (uvec4)`; groups `ceil(m / 8)`.
pub fn rmsnorm_rows_xasw(d: u32, eps: f32, plus_one: bool, sg: u32) -> Emitted {
    assert!(d % 16 == 0);
    let wg = 256;
    let mut k = Kernel::new(wg, sg);
    let state = k.buffer(0, Elem::U32);
    let x = k.buffer(1, Elem::U32);
    let w = k.buffer(2, Elem::U32);
    let y = k.buffer(3, Elem::U32);
    let ya = k.buffer(4, Elem::UVec4);
    let scratch: Vec<_> = (0..8).map(|_| k.shared(k.subgroups() + 1, true)).collect();
    let m = rows(&mut k, state);
    let one_u = k.u(1);
    let last = k.isub(m, one_u);
    let f = k.flat_group();
    let three = k.u(3);
    let r0 = k.shl(f, three);
    let dw = k.u(d / 2);
    let lid = k.local_id();
    let step = k.u(wg);
    let dc = k.u(d);
    let mask = k.u(0xffff);
    let s16 = k.u(16);
    let row_of = |k: &mut Kernel, j: Word| {
        let r = k.iadd(r0, j);
        let over = k.ult(last, r);
        (r, k.select_u(over, last, r))
    };
    let inv: Vec<Word> = (0..8u32)
        .map(|j| {
            let jj = k.u(j);
            let (_, rc) = row_of(&mut k, jj);
            let base = k.imul(rc, dc);
            let zero = k.f(0.0);
            let acc = k.var_f32(zero);
            k.for_(lid, dc, step, |k, i| {
                // The half at `base + i` from its dword.
                let at = k.iadd(base, i);
                let wi = k.shr(at, one_u);
                let ww = k.ld(x, wi);
                let odd = k.and(at, one_u);
                let sh = k.imul(odd, s16);
                let hv = k.shr(ww, sh);
                let hv = k.and(hv, mask);
                let v = k.half_to_f(hv);
                let a = k.get(acc);
                let s = k.fma(v, v, a);
                k.set(acc, s);
            });
            let a = k.get(acc);
            let ss = k.wg_reduce(a, scratch[j as usize], false);
            let inv_d = k.f(1.0 / d as f32);
            let e = k.f(eps);
            let mm = k.fmul(ss, inv_d);
            let mm = k.fadd(mm, e);
            let r = k.sqrt(mm);
            let one = k.f(1.0);
            k.fdiv(one, r)
        })
        .collect();
    k.for_(lid, dc, step, |k, o| {
        let l = k.umod(o, s16);
        let st = k.udiv(o, s16);
        let seven = k.u(7);
        let hi = k.shr(l, three);
        let lo = k.and(l, seven);
        let col = k.shl(st, three);
        let col = k.iadd(col, lo);
        let wwd = k.ld(w, col);
        let hi_is = k.ieq(hi, one_u);
        let words: Vec<Word> = (0..4u32)
            .map(|i| {
                let two_i = k.u(2 * i);
                let j = k.iadd(two_i, hi);
                let (r, rc) = row_of(k, j);
                let iv = k.select_f(hi_is, inv[2 * i as usize + 1], inv[2 * i as usize]);
                let at = k.imul(rc, dw);
                let at = k.iadd(at, col);
                let xw = k.ld(x, at);
                let halves: Vec<Word> = (0..2u32)
                    .map(|q| {
                        let (xh, wh) = if q == 0 { (k.and(xw, mask), k.and(wwd, mask)) } else { (k.shr(xw, s16), k.shr(wwd, s16)) };
                        let v = k.half_to_f(xh);
                        let mut wf = k.half_to_f(wh);
                        if plus_one {
                            let one = k.f(1.0);
                            wf = k.fadd(wf, one);
                        }
                        let n = k.fmul(v, iv);
                        let o = k.fmul(n, wf);
                        k.f_to_half(o)
                    })
                    .collect();
                let h1 = k.shl(halves[1], s16);
                let word = k.or(halves[0], h1);
                let real = k.ult(r, m);
                k.if_(real, |k| k.st(y, at, word));
                word
            })
            .collect();
        let fo = k.imul(f, dc);
        let ai = k.iadd(fo, o);
        let v = k.uvec4([words[0], words[1], words[2], words[3]]);
        k.st(ya, ai, v);
    });
    done(format!("rmsnorm_rows_xasw_{d}{}", if plus_one { "_p1" } else { "" }), k, 5)
}

/// [`rmsnorm_rows`]'s norm of `a` added to the residual `x`: `x = h(x + h(rms(a)·w))` (LFM3's sandwich norms: the mixer's
/// and the MLP's outputs normed, then added). Bindings `a, w, x`; groups `m` (1 for the decode).
pub fn rmsnorm_add_rows(d: u32, eps: f32, plus_one: bool, sg: u32) -> Emitted {
    rmsnorm_add_rows_p(d, eps, plus_one, sg, 1, false)
}

/// [`rmsnorm_add_rows`] over `parts` groups a row (`norm.parts`): each computes the whole row's sum of squares, then writes its
/// `d / parts` elements; `vec4`: `a` and `w` read eight 16-bit values at a time (bindings 0 and 1 as `uvec4`). Groups
/// `m · parts`; `parts` 1 without `vec4` is [`rmsnorm_add_rows`].
pub fn rmsnorm_add_rows_p(d: u32, eps: f32, plus_one: bool, sg: u32, parts: u32, vec4: bool) -> Emitted {
    if parts > 1 || vec4 {
        return rmsnorm_add_rows_split(d, eps, plus_one, sg, parts, vec4);
    }
    let wg = 256;
    let mut k = Kernel::new(wg, sg);
    let a = k.buffer(0, Elem::U16);
    let w = k.buffer(1, Elem::U16);
    let x = k.buffer(2, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let row = k.flat_group();
    let dc = k.u(d);
    let base = k.imul(row, dc);
    let lid = k.local_id();
    let step = k.u(wg);
    let zero = k.f(0.0);
    let acc = k.var_f32(zero);
    k.for_(lid, dc, step, |k, i| {
        let at = k.iadd(base, i);
        let h = k.ld(a, at);
        let v = k.half_to_f(h);
        let s = k.get(acc);
        let s = k.fma(v, v, s);
        k.set(acc, s);
    });
    let s = k.get(acc);
    let ss = k.wg_reduce(s, scratch, false);
    let inv_d = k.f(1.0 / d as f32);
    let e = k.f(eps);
    let mm = k.fmul(ss, inv_d);
    let mm = k.fadd(mm, e);
    let r = k.sqrt(mm);
    let one = k.f(1.0);
    let inv = k.fdiv(one, r);
    k.for_(lid, dc, step, |k, i| {
        let at = k.iadd(base, i);
        let h = k.ld(a, at);
        let v = k.half_to_f(h);
        let wh = k.ld(w, i);
        let mut wf = k.half_to_f(wh);
        if plus_one {
            let one = k.f(1.0);
            wf = k.fadd(wf, one);
        }
        let n = k.fmul(v, inv);
        let o = k.fmul(n, wf);
        let o = k.round_half(o);
        let xh = k.ld(x, at);
        let xf = k.half_to_f(xh);
        let sum = k.fadd(xf, o);
        let b = k.f_to_half(sum);
        k.st(x, at, b);
    });
    done(format!("rmsnorm_add_rows_{d}{}", if plus_one { "_p1" } else { "" }), k, 3)
}

fn rmsnorm_add_rows_split(d: u32, eps: f32, plus_one: bool, sg: u32, parts: u32, vec4: bool) -> Emitted {
    assert!(d.is_multiple_of(8 * parts), "{d} over {parts} parts of whole uvec4");
    let wg = 256;
    let mut k = Kernel::new(wg, sg);
    let av = if vec4 { k.buffer(0, Elem::UVec4) } else { k.buffer(0, Elem::U16) };
    let wv = if vec4 { k.buffer(1, Elem::UVec4) } else { k.buffer(1, Elem::U16) };
    let x = k.buffer(2, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let g = k.flat_group();
    let pc = k.u(parts);
    let row = k.udiv(g, pc);
    let part = k.umod(g, pc);
    let dc = k.u(d);
    let base = k.imul(row, dc);
    let lid = k.local_id();
    let step = k.u(wg);
    let zero = k.f(0.0);
    let acc = k.var_f32(zero);
    if vec4 {
        let chunks = k.u(d / 8);
        let eight = k.u(8);
        let base8 = k.udiv(base, eight);
        k.for_(lid, chunks, step, |k, c| {
            let at = k.iadd(base8, c);
            let v4 = k.ld(av, at);
            let mut s = k.get(acc);
            for i in 0..4 {
                let ww = k.comp(v4, i);
                let lo = k.lo_f(ww);
                s = k.fma(lo, lo, s);
                let hi = k.hi_f(ww);
                s = k.fma(hi, hi, s);
            }
            k.set(acc, s);
        });
    } else {
        k.for_(lid, dc, step, |k, i| {
            let at = k.iadd(base, i);
            let h = k.ld(av, at);
            let v = k.half_to_f(h);
            let s = k.get(acc);
            let s = k.fma(v, v, s);
            k.set(acc, s);
        });
    }
    let s = k.get(acc);
    let ss = k.wg_reduce(s, scratch, false);
    let inv_d = k.f(1.0 / d as f32);
    let e = k.f(eps);
    let mm = k.fmul(ss, inv_d);
    let mm = k.fadd(mm, e);
    let r = k.sqrt(mm);
    let one = k.f(1.0);
    let inv = k.fdiv(one, r);
    let per = d / parts;
    let perc = k.u(per);
    let p0 = k.imul(part, perc);
    let add = |k: &mut Kernel, i: rspirv::spirv::Word, v: rspirv::spirv::Word, wf: rspirv::spirv::Word| {
        let wf = if plus_one {
            let one = k.f(1.0);
            k.fadd(wf, one)
        } else {
            wf
        };
        let n = k.fmul(v, inv);
        let o = k.fmul(n, wf);
        let o = k.round_half(o);
        let at = k.iadd(base, i);
        let xh = k.ld(x, at);
        let xf = k.half_to_f(xh);
        let sum = k.fadd(xf, o);
        let b = k.f_to_half(sum);
        k.st(x, at, b);
    };
    if vec4 {
        let eight = k.u(8);
        let c0 = k.udiv(p0, eight);
        let cn = k.u(per / 8);
        let c1 = k.iadd(c0, cn);
        let first = k.iadd(c0, lid);
        let base8 = k.udiv(base, eight);
        k.for_(first, c1, step, |k, c| {
            let at = k.iadd(base8, c);
            let v4 = k.ld(av, at);
            let w4 = k.ld(wv, c);
            let e0 = k.imul(c, eight);
            for j in 0..4u32 {
                let vw = k.comp(v4, j);
                let ww = k.comp(w4, j);
                for (h, (v, wf)) in [(k.lo_f(vw), k.lo_f(ww)), (k.hi_f(vw), k.hi_f(ww))].into_iter().enumerate() {
                    let jc = k.u(2 * j + h as u32);
                    let i = k.iadd(e0, jc);
                    add(k, i, v, wf);
                }
            }
        });
    } else {
        let p1 = k.iadd(p0, perc);
        let first = k.iadd(p0, lid);
        k.for_(first, p1, step, |k, i| {
            let at = k.iadd(base, i);
            let h = k.ld(av, at);
            let v = k.half_to_f(h);
            let wh = k.ld(wv, i);
            let wf = k.half_to_f(wh);
            add(k, i, v, wf);
        });
    }
    done(format!("rmsnorm_add_rows_{d}{}_x{parts}{}", if plus_one { "_p1" } else { "" }, if vec4 { "_v4" } else { "" }), k, 3)
}

/// Tile of the SIMT GEMM: 64 × 64 outputs per group of 256 invocations, each
/// 4 × 4, `K` walked by 16 through workgroup memory.
const GT: u32 = 64;
const GK: u32 = 16;

/// `Y[m][N] = X[m][K]·Wᵀ` on the vector units: the tile of `X` and of `W` staged
/// in workgroup memory as f32, 4 × 4 accumulators per invocation, the output
/// rounded once (or added to the residual, or kept f32) as [`Out`] says.
///
/// `v2`: the staged tiles stored `K`-major and each invocation on rows
/// `ty + 16·i`, columns `tx + 16·j` — neighbouring lanes read neighbouring
/// words; the first layout (rows `4·ty + i`, columns `4·tx + j`, tiles
/// row-major) has 16 lanes on one bank for every read of `W`.
/// Bindings `state, W (bf16), X (bf16), Y`; groups [`gemm_simt_groups`].
pub fn gemm_simt(kdim: u32, n: u32, out: Out, sg: u32, v2: bool, m_first: bool) -> Emitted {
    assert!(kdim.is_multiple_of(GK), "K = {kdim} is not a multiple of {GK}");
    let wg = 256;
    let mut k = Kernel::new(wg, sg);
    let state = k.buffer(0, Elem::U32);
    let w = k.buffer(1, Elem::U16);
    let x = k.buffer(2, Elem::U16);
    let y = k.buffer(3, if out == Out::F32 { Elem::F32 } else { Elem::U16 });
    let a_s = k.shared(GT * GK, true);
    let b_s = k.shared(GT * GK, true);
    let m = rows(&mut k, state);
    let g = k.flat_group();
    let (gm, gn) = tile_of(&mut k, g, m, GT, n.div_ceil(GT), m_first);
    let tile = k.u(GT);
    let m0 = k.imul(gm, tile);
    let n0 = k.imul(gn, tile);
    let lid = k.local_id();
    let sixteen = k.u(16);
    let tx = k.umod(lid, sixteen);
    let ty = k.udiv(lid, sixteen);
    let kc = k.u(kdim);
    let nc = k.u(n);
    let gk = k.u(GK);
    let four = k.u(4);
    let zero = k.f(0.0);
    let accs: Vec<_> = (0..16).map(|_| k.var_f32(zero)).collect();
    let zero_u = k.u(0);
    k.for_(zero_u, kc, gk, |k, k0| {
        // Stage: 1024 elements of each tile, four per invocation.
        for q in 0..4 {
            let qc = k.u(q);
            let e = k.imul(lid, four);
            let e = k.iadd(e, qc);
            let r = k.udiv(e, gk);
            let kk = k.umod(e, gk);
            let col = k.iadd(k0, kk);
            // X tile
            let row = k.iadd(m0, r);
            let in_m = k.ult(row, m);
            let xr = k.imul(row, kc);
            let xa = k.iadd(xr, col);
            let zero = k.f(0.0);
            let xv = k.var_f32(zero);
            k.if_(in_m, |k| {
                let h = k.ld(x, xa);
                let f = k.half_to_f(h);
                k.set(xv, f);
            });
            let xf = k.get(xv);
            let sa = if v2 {
                let gtc = k.u(GT);
                let t = k.imul(kk, gtc);
                k.iadd(t, r)
            } else {
                e
            };
            k.sst(a_s, sa, xf);
            // W tile
            let nn = k.iadd(n0, r);
            let in_n = k.ult(nn, nc);
            let wr = k.imul(nn, kc);
            let wa = k.iadd(wr, col);
            let wv = k.var_f32(zero);
            k.if_(in_n, |k| {
                let h = k.ld(w, wa);
                let f = k.half_to_f(h);
                k.set(wv, f);
            });
            let wf = k.get(wv);
            let sb = if v2 {
                let gtc = k.u(GT);
                let t = k.imul(kk, gtc);
                k.iadd(t, r)
            } else {
                e
            };
            k.sst(b_s, sb, wf);
        }
        k.barrier();
        for kk in 0..GK {
            let kkc = k.u(kk);
            let a: Vec<_> = (0..4)
                .map(|i| {
                    let at = if v2 {
                        let base = k.u(kk * GT + 16 * i);
                        k.iadd(base, ty)
                    } else {
                        let r = k.imul(ty, four);
                        let ic = k.u(i);
                        let r = k.iadd(r, ic);
                        let at = k.imul(r, gk);
                        k.iadd(at, kkc)
                    };
                    k.sld(a_s, at)
                })
                .collect();
            let b: Vec<_> = (0..4)
                .map(|j| {
                    let at = if v2 {
                        let base = k.u(kk * GT + 16 * j);
                        k.iadd(base, tx)
                    } else {
                        let c = k.imul(tx, four);
                        let jc = k.u(j);
                        let c = k.iadd(c, jc);
                        let at = k.imul(c, gk);
                        k.iadd(at, kkc)
                    };
                    k.sld(b_s, at)
                })
                .collect();
            for i in 0..4 {
                for j in 0..4 {
                    let v = accs[i * 4 + j];
                    let acc = k.get(v);
                    let acc = k.fma(a[i], b[j], acc);
                    k.set(v, acc);
                }
            }
        }
        k.barrier();
    });
    for i in 0..4u32 {
        for j in 0..4u32 {
            let (r, c) = if v2 {
                let ic = k.u(16 * i);
                let jc = k.u(16 * j);
                (k.iadd(ty, ic), k.iadd(tx, jc))
            } else {
                let r = k.imul(ty, four);
                let ic = k.u(i);
                let c = k.imul(tx, four);
                let jc = k.u(j);
                (k.iadd(r, ic), k.iadd(c, jc))
            };
            let row = k.iadd(m0, r);
            let col = k.iadd(n0, c);
            let in_m = k.ult(row, m);
            let in_n = k.ult(col, nc);
            let inside = k.land(in_m, in_n);
            let acc = k.get(accs[(i * 4 + j) as usize]);
            k.if_(inside, |k| {
                let yr = k.imul(row, nc);
                let at = k.iadd(yr, col);
                match out {
                    Out::F32 => k.st(y, at, acc),
                    Out::Bf16 => {
                        let b = k.f_to_half(acc);
                        k.st(y, at, b);
                    }
                    Out::Residual => {
                        let r = k.round_half(acc);
                        let old = k.ld(y, at);
                        let of = k.half_to_f(old);
                        let s = k.fadd(of, r);
                        let b = k.f_to_half(s);
                        k.st(y, at, b);
                    }
                }
            });
        }
    }
    let tag = match out {
        Out::Bf16 => "bf16",
        Out::F32 => "f32",
        Out::Residual => "res",
    };
    done(format!("gemm_simt_{kdim}x{n}_{tag}{}{}", if v2 { "_v2" } else { "" }, if m_first { "_mf" } else { "" }), k, 4)
}

/// [`gemm_simt`] (layout `v2`) computed in packed f16 (`gemm.h16`, feature
/// `f16`, devices with `shaderFloat16`): the tiles of `X` and `W` staged as
/// pairs of f16 along `K` (one `u32` per pair, no widening), each of the 4 × 4
/// outputs of an invocation accumulated in an `f16vec2` — one fused
/// multiply-add for two steps of `K`, `v_pk_fma_f16` on AMD — and added to its
/// f32 accumulator every `flush` tiles of 16 (`flush` · 16 products summed in
/// f16 per half before they reach f32), and at the end. The output as
/// [`gemm_simt`]. The f32 contract of the accumulators no longer holds inside a
/// flush: the tokens say what it costs. Bindings and groups as [`gemm_simt`].
pub fn gemm_simt_h16(kdim: u32, n: u32, out: Out, sg: u32, flush: u32, m_first: bool) -> Emitted {
    assert!(kdim.is_multiple_of(GK), "K = {kdim} is not a multiple of {GK}");
    assert!(flush >= 1);
    let wg = 256;
    let hk = GK / 2;
    let mut k = Kernel::new(wg, sg);
    let state = k.buffer(0, Elem::U32);
    let w = k.buffer(1, Elem::U16);
    let x = k.buffer(2, Elem::U16);
    let y = k.buffer(3, if out == Out::F32 { Elem::F32 } else { Elem::U16 });
    // Pairs along K, K-major: a_s[kp · 64 + r] holds X[m0 + r][k0 + 2kp, 2kp + 1].
    let a_s = k.shared(GT * hk, false);
    let b_s = k.shared(GT * hk, false);
    let m = rows(&mut k, state);
    let g = k.flat_group();
    let (gm, gn) = tile_of(&mut k, g, m, GT, n.div_ceil(GT), m_first);
    let tile = k.u(GT);
    let m0 = k.imul(gm, tile);
    let n0 = k.imul(gn, tile);
    let lid = k.local_id();
    let sixteen = k.u(16);
    let tx = k.umod(lid, sixteen);
    let ty = k.udiv(lid, sixteen);
    let kc = k.u(kdim);
    let nc = k.u(n);
    let gk = k.u(GK);
    let four = k.u(4);
    let one = k.u(1);
    let two = k.u(2);
    let zero = k.f(0.0);
    let zero_u = k.u(0);
    let hz = k.h2_zero();
    let accs: Vec<_> = (0..16).map(|_| k.var_f32(zero)).collect();
    let hacc: Vec<_> = (0..16).map(|_| k.var_h2(hz)).collect();
    let tiles = k.var_u32(zero_u);
    let flush_c = k.u(flush);
    let do_flush = |k: &mut Kernel| {
        for q in 0..16 {
            let h = k.get(hacc[q]);
            let s = k.h2_sum_f(h);
            let a = k.get(accs[q]);
            let a = k.fadd(a, s);
            k.set(accs[q], a);
            let hz = k.h2_zero();
            k.set(hacc[q], hz);
        }
    };
    k.for_(zero_u, kc, gk, |k, k0| {
        // Stage: each invocation packs two pairs of X and two of W.
        for q in [0u32, 2] {
            let qc = k.u(q);
            let e = k.imul(lid, four);
            let e = k.iadd(e, qc);
            let r = k.udiv(e, gk);
            let kk = k.umod(e, gk);
            let col = k.iadd(k0, kk);
            let kp = k.udiv(kk, two);
            let gtc = k.u(GT);
            let sa = k.imul(kp, gtc);
            let sa = k.iadd(sa, r);
            for (buf, base, limit, sh) in [(x, m0, m, a_s), (w, n0, nc, b_s)] {
                let row = k.iadd(base, r);
                let inside = k.ult(row, limit);
                let at = k.imul(row, kc);
                let at = k.iadd(at, col);
                let pv = k.var_u32(zero_u);
                k.if_(inside, |k| {
                    let lo = k.ld(buf, at);
                    let at1 = k.iadd(at, one);
                    let hi = k.ld(buf, at1);
                    let s16 = k.u(16);
                    let hi = k.shl(hi, s16);
                    let word = k.or(lo, hi);
                    k.set(pv, word);
                });
                let word = k.get(pv);
                k.sst(sh, sa, word);
            }
        }
        k.barrier();
        for kp in 0..hk {
            let a: Vec<_> = (0..4)
                .map(|i| {
                    let base = k.u(kp * GT + 16 * i);
                    let at = k.iadd(base, ty);
                    let wv = k.sld(a_s, at);
                    k.h2_from_bits(wv)
                })
                .collect();
            let b: Vec<_> = (0..4)
                .map(|j| {
                    let base = k.u(kp * GT + 16 * j);
                    let at = k.iadd(base, tx);
                    let wv = k.sld(b_s, at);
                    k.h2_from_bits(wv)
                })
                .collect();
            for i in 0..4 {
                for j in 0..4 {
                    let v = hacc[i * 4 + j];
                    let acc = k.get(v);
                    let acc = k.h2_fma(a[i], b[j], acc);
                    k.set(v, acc);
                }
            }
        }
        k.barrier();
        let t = k.get(tiles);
        let t = k.iadd(t, one);
        k.set(tiles, t);
        if flush == 1 {
            do_flush(k);
        } else {
            let rem = k.umod(t, flush_c);
            let due = k.ieq(rem, zero_u);
            k.if_(due, |k| do_flush(k));
        }
    });
    if flush > 1 {
        do_flush(&mut k);
    }
    for i in 0..4u32 {
        for j in 0..4u32 {
            let ic = k.u(16 * i);
            let jc = k.u(16 * j);
            let r = k.iadd(ty, ic);
            let c = k.iadd(tx, jc);
            let row = k.iadd(m0, r);
            let col = k.iadd(n0, c);
            let in_m = k.ult(row, m);
            let in_n = k.ult(col, nc);
            let inside = k.land(in_m, in_n);
            let acc = k.get(accs[(i * 4 + j) as usize]);
            k.if_(inside, |k| {
                let yr = k.imul(row, nc);
                let at = k.iadd(yr, col);
                match out {
                    Out::F32 => k.st(y, at, acc),
                    Out::Bf16 => {
                        let b = k.f_to_half(acc);
                        k.st(y, at, b);
                    }
                    Out::Residual => {
                        let r = k.round_half(acc);
                        let old = k.ld(y, at);
                        let of = k.half_to_f(old);
                        let s = k.fadd(of, r);
                        let b = k.f_to_half(s);
                        k.st(y, at, b);
                    }
                }
            });
        }
    }
    let tag = match out {
        Out::Bf16 => "bf16",
        Out::F32 => "f32",
        Out::Residual => "res",
    };
    done(format!("gemm_simt_h16_{kdim}x{n}_{tag}_f{flush}{}", if m_first { "_mf" } else { "" }), k, 4)
}

pub fn gemm_simt_groups(m: u32, n: u32) -> u32 {
    m.div_ceil(GT) * n.div_ceil(GT)
}

/// The SIMT GEMM with fewer, wider reads (`gemm.simt=3`), same 64 × 64 tile
/// and groups as [`gemm_simt`]: 128 invocations, each 8 rows of `W` × 4 rows of
/// `X` (32 accumulators); `W` and `X` read eight bf16 at a time (`uvec4`),
/// staged in workgroup memory as f32 `K`-major in `uvec4` cells, so a step of
/// `K` is three 16-byte reads for 32 FMA (the first kernels: eight 4-byte
/// reads for 16). `bk`: the `K` depth staged between two barriers (16 or 32).
/// `rows_first`: neighbouring invocations stage neighbouring rows (their
/// writes to workgroup memory on distinct banks, their reads from global
/// memory 16 bytes per row); otherwise the `bk / 8` invocations of one row are
/// neighbours (reads of `2·bk` contiguous bytes, writes `bk / 8` to a bank).
/// `packed`: `W` in the layout of [`pack_simt3`] — each staged tile one
/// contiguous block already `K`-major, read by neighbouring invocations and
/// stored as whole cells.
/// Rows of the tiles past `m` or `n` read a valid row instead and their
/// outputs are not stored.
/// Bindings `state, W (bf16), X (bf16), Y`; groups [`gemm_simt_groups`].
pub fn gemm_simt3(kdim: u32, n: u32, out: Out, sg: u32, bk: u32, rows_first: bool, m_first: bool, packed: bool) -> Emitted {
    const T: u32 = 128;
    const RW: u32 = 8;
    const RX: u32 = 4;
    assert!(bk % 8 == 0 && T % (bk / 8) == 0, "bk = {bk}");
    assert!(kdim.is_multiple_of(bk), "K = {kdim} is not a multiple of {bk}");
    let mut k = Kernel::new(T, sg);
    let state = k.buffer(0, Elem::U32);
    let w = k.buffer(1, Elem::UVec4);
    let x = k.buffer(2, Elem::UVec4);
    let y = k.buffer(3, if out == Out::F32 { Elem::F32 } else { Elem::U16 });
    // `[bk][64]` f32 each, four per cell.
    let cells = GT / 4;
    let sw = k.shared_vec4(bk * cells);
    let sx = k.shared_vec4(bk * cells);
    let m = rows(&mut k, state);
    let g = k.flat_group();
    let (gm, gn) = tile_of(&mut k, g, m, GT, n.div_ceil(GT), m_first);
    let tile = k.u(GT);
    let m0 = k.imul(gm, tile);
    let n0 = k.imul(gn, tile);
    let lid = k.local_id();
    let tws = k.u(GT / RW);
    let tw = k.umod(lid, tws);
    let tx = k.udiv(lid, tws);
    // Staging: `bk / 8` invocations per row, each one `uvec4`.
    let cpr = bk / 8;
    let per_pass = T / cpr;
    let (lr, lc) = if rows_first {
        let ppc = k.u(per_pass);
        (k.umod(lid, ppc), k.udiv(lid, ppc))
    } else {
        let cprc = k.u(cpr);
        (k.udiv(lid, cprc), k.umod(lid, cprc))
    };
    let one = k.u(1);
    let m_last = k.isub(m, one);
    let n_last = k.u(n - 1);
    let kq = k.u(kdim / 8);
    let kblocks = k.u(kdim / bk);
    let four = k.u(4);
    let cells_c = k.u(cells);
    let zero = k.f(0.0);
    let accs: Vec<_> = (0..RW * RX).map(|_| k.var_f32(zero)).collect();
    // Within a staged row: element `8·lc + e` of the `bk`, cell `(8·lc + e)·16 + r/4`.
    let eight = k.u(8);
    let lc8 = k.imul(lc, eight);
    let lc_cells = k.imul(lc8, cells_c);
    let zero_u = k.u(0);
    let kend = k.u(kdim / 8);
    let kstep = k.u(bk / 8);
    k.for_(zero_u, kend, kstep, |k, k0q| {
        for p in 0..GT / per_pass {
            let pc = k.u(p * per_pass);
            let r = k.iadd(lr, pc);
            let rq = k.udiv(r, four);
            let rc = k.umod(r, four);
            let cell0 = k.iadd(lc_cells, rq);
            let sources = if packed { vec![(x, sx, m0, m_last)] } else { vec![(w, sw, n0, n_last), (x, sx, m0, m_last)] };
            for (src, sh, origin, last) in sources {
                let row = k.iadd(origin, r);
                let inside = k.ult(row, last);
                let row = k.select_u(inside, row, last);
                let at = k.imul(row, kq);
                let at = k.iadd(at, k0q);
                let at = k.iadd(at, lc);
                let v = k.ld(src, at);
                for c in 0..4u32 {
                    let word = k.comp(v, c);
                    for (h, f) in [(0u32, k.lo_f(word)), (1, k.hi_f(word))] {
                        let off = k.u((2 * c + h) * cells);
                        let cell = k.iadd(cell0, off);
                        let bits = k.f_to_bits(f);
                        k.sst_comp(sh, cell, rc, bits);
                    }
                }
            }
        }
        if packed {
            // The block `(gn, k0 / bk)`: `bk` rows of 64 bf16, eight per `uvec4`.
            let per_block = 8 * bk;
            let kstep8 = k.u(bk / 8);
            let kblk = k.udiv(k0q, kstep8);
            let bt = k.imul(gn, kblocks);
            let bt = k.iadd(bt, kblk);
            let pbc = k.u(per_block);
            let base = k.imul(bt, pbc);
            for p in 0..per_block / T {
                let pc = k.u(p * T);
                let q = k.iadd(lid, pc);
                let at = k.iadd(base, q);
                let v = k.ld(w, at);
                // Element `kk·64 + r8 + e`: cells `kk·16 + r8/4` and the next.
                let half = k.u(2);
                let cell = k.imul(q, half);
                let mut bits = Vec::with_capacity(8);
                for c in 0..4 {
                    let word = k.comp(v, c);
                    bits.push(k.lo_bits(word));
                    bits.push(k.hi_bits(word));
                }
                let lo = k.uvec4([bits[0], bits[1], bits[2], bits[3]]);
                let hi = k.uvec4([bits[4], bits[5], bits[6], bits[7]]);
                k.sst(sw, cell, lo);
                let cell1 = k.iadd(cell, one);
                k.sst(sw, cell1, hi);
            }
        }
        k.barrier();
        let cells_per_tw = k.u(RW / 4);
        let tw2 = k.imul(tw, cells_per_tw);
        for kk in 0..bk {
            let base = k.u(kk * cells);
            let wat = k.iadd(base, tw2);
            let mut wf = Vec::with_capacity(RW as usize);
            for q in 0..RW / 4 {
                let qc = k.u(q);
                let at = k.iadd(wat, qc);
                let v = k.sld(sw, at);
                for c in 0..4 {
                    let u = k.comp(v, c);
                    wf.push(k.bits_to_f(u));
                }
            }
            let xat = k.iadd(base, tx);
            let v = k.sld(sx, xat);
            let xf: Vec<_> = (0..RX)
                .map(|c| {
                    let u = k.comp(v, c);
                    k.bits_to_f(u)
                })
                .collect();
            for j in 0..RX as usize {
                for i in 0..RW as usize {
                    let acc = accs[j * RW as usize + i];
                    let a = k.get(acc);
                    let s = k.fma(wf[i], xf[j], a);
                    k.set(acc, s);
                }
            }
        }
        k.barrier();
    });
    let nc = k.u(n);
    let rwc = k.u(RW);
    let rxc = k.u(RX);
    let col0 = k.imul(tw, rwc);
    let col0 = k.iadd(n0, col0);
    let row0 = k.imul(tx, rxc);
    let row0 = k.iadd(m0, row0);
    for j in 0..RX {
        let jc = k.u(j);
        let row = k.iadd(row0, jc);
        let in_m = k.ult(row, m);
        let yr = k.imul(row, nc);
        for i in 0..RW {
            let ic = k.u(i);
            let col = k.iadd(col0, ic);
            let in_n = k.ult(col, nc);
            let inside = k.land(in_m, in_n);
            let acc = k.get(accs[(j * RW + i) as usize]);
            k.if_(inside, |k| {
                let at = k.iadd(yr, col);
                match out {
                    Out::F32 => k.st(y, at, acc),
                    Out::Bf16 => {
                        let b = k.f_to_half(acc);
                        k.st(y, at, b);
                    }
                    Out::Residual => {
                        let r = k.round_half(acc);
                        let old = k.ld(y, at);
                        let of = k.half_to_f(old);
                        let s = k.fadd(of, r);
                        let b = k.f_to_half(s);
                        k.st(y, at, b);
                    }
                }
            });
        }
    }
    let tag = match out {
        Out::Bf16 => "bf16",
        Out::F32 => "f32",
        Out::Residual => "res",
    };
    done(format!("gemm_simt_{kdim}x{n}_{tag}_v3k{bk}{}{}{}", if rows_first { "r" } else { "" }, if m_first { "_mf" } else { "" }, if packed { "_pk" } else { "" }), k, 4)
}

/// `W` (`[n][k]` bf16) in the layout of [`gemm_simt3`] with `packed`: tiles of
/// 64 rows × `bk`, tile `(n / 64, k / bk)` at `((n/64)·(k/bk) + k/bk)·64·bk`,
/// `K`-major inside (`kk·64 + r`); rows past `n` are zeros.
pub fn pack_simt3(w: &[u16], n: usize, k: usize, bk: usize) -> Vec<u16> {
    let t = GT as usize;
    let nt = n.div_ceil(t);
    let kb = k / bk;
    let mut out = vec![0u16; nt * t * k];
    for i in 0..nt {
        for b in 0..kb {
            let base = (i * kb + b) * t * bk;
            for kk in 0..bk {
                for r in 0..t {
                    let row = i * t + r;
                    if row < n {
                        out[base + kk * t + r] = w[row * k + b * bk + kk];
                    }
                }
            }
        }
    }
    out
}

/// Geometry of the cooperative-matrix GEMM: the matrix tile `mt × nt × kt`,
/// `tm × tn` tiles per subgroup, `sgm × sgn` subgroups per group. With
/// `workgroup` (`VK_NV_cooperative_matrix2`) the matrices are of workgroup
/// scope: every subgroup works on the same `tm × tn` tiles, which may then be
/// large (flexible dimensions), and the group holds `tm·mt × tn·nt` outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoopTile {
    pub mt: u32,
    pub nt: u32,
    pub kt: u32,
    pub tm: u32,
    pub tn: u32,
    pub sgm: u32,
    pub sgn: u32,
    pub workgroup: bool,
    /// `0`: each subgroup loads its tiles from global memory; `n`: the group
    /// stages `n·kt` columns of `X` and `W` in workgroup memory first.
    pub stage: u32,
    /// Workgroup scope only: the tiles loaded through tensor layouts
    /// (`SPV_NV_tensor_addressing`), `W` through a transposing view, the edges
    /// read as zero by the layout.
    pub tensor: bool,
    /// The epilogue straight from the accumulators to `Y` (converted, the
    /// residual added matrix by matrix), no output tile in workgroup memory;
    /// rows past `m` of the last row tile are written too (`gemm.direct`).
    pub direct: bool,
}

impl CoopTile {
    pub fn block_m(&self) -> u32 {
        if self.workgroup { self.tm * self.mt } else { self.sgm * self.tm * self.mt }
    }
    pub fn block_n(&self) -> u32 {
        if self.workgroup { self.tn * self.nt } else { self.sgn * self.tn * self.nt }
    }
}

/// `Y[m][N] = X[m][K]·Wᵀ` on the matrix units (`VK_KHR_cooperative_matrix`,
/// bf16 × bf16 → f32): `X` read as `A` row-major, `W` (`[N][K]`) as `B`
/// column-major, both with stride `K`. A tile index past the rows held
/// (`rows_held`) or past `N` is clamped for the loads and never written. The
/// accumulators go through workgroup memory for the epilogue of [`Out`].
/// Bindings `state, W (bf16), X (bf16), Y`, and with `stage` the same `X` and
/// `W` again as `uvec4`; groups [`gemm_coop_groups`].
pub fn gemm_coop(kdim: u32, n: u32, out: Out, sg: u32, t: CoopTile, rows_held: u32, elem: CoopElem, m_first: bool) -> Emitted {
    assert!(
        kdim.is_multiple_of(t.kt) && (t.tensor || (n.is_multiple_of(t.nt) && rows_held.is_multiple_of(t.mt))) && rows_held >= t.mt,
        "K {kdim}, N {n}, rows {rows_held} against tile {t:?}"
    );
    let (bm, bn) = (t.block_m(), t.block_n());
    let wg = t.sgm * t.sgn * sg;
    let mut k = Kernel::new(wg, sg);
    let state = k.buffer(0, Elem::U32);
    let w = k.buffer(1, Elem::U16);
    let x = k.buffer(2, Elem::U16);
    let y = k.buffer(3, if out == Out::F32 { Elem::F32 } else { Elem::U16 });
    let c_tile = if t.direct { None } else { Some(k.shared(bm * bn, true)) };
    let ta = k.coopmat_type_scoped(elem, t.mt, t.kt, 0, t.workgroup);
    let tb = k.coopmat_type_scoped(elem, t.kt, t.nt, 1, t.workgroup);
    let tc = k.coopmat_type_scoped(CoopElem::F32, t.mt, t.nt, 2, t.workgroup);
    let m = rows(&mut k, state);
    let g = k.flat_group();
    let (gm, gn) = tile_of(&mut k, g, m, bm, n.div_ceil(bn), m_first);
    let bmc = k.u(bm);
    let bnc = k.u(bn);
    let m0 = k.imul(gm, bmc);
    let n0 = k.imul(gn, bnc);
    // Subgroup scope: each subgroup its own tiles; workgroup scope: all the same.
    let (lr0, lc0) = if t.workgroup {
        let z = k.u(0);
        (z, z)
    } else {
        let sgid = k.subgroup_id();
        let sgnc = k.u(t.sgn);
        let sm = k.udiv(sgid, sgnc);
        let sn = k.umod(sgid, sgnc);
        let sub_m = k.u(t.tm * t.mt);
        let sub_n = k.u(t.tn * t.nt);
        (k.imul(sm, sub_m), k.imul(sn, sub_n))
    };
    let row0 = k.iadd(m0, lr0);
    let col0 = k.iadd(n0, lc0);
    let kc = k.u(kdim);
    let nc_all = k.u(n);
    // Clamped first row / column of each tile, for the loads.
    let last_row = k.u(rows_held - t.mt);
    let last_col = k.u(n - t.nt);
    let a_at: Vec<_> = (0..t.tm)
        .map(|i| {
            let off = k.u(i * t.mt);
            let r = k.iadd(row0, off);
            let over = k.ult(last_row, r);
            let r = k.select_u(over, last_row, r);
            k.imul(r, kc)
        })
        .collect();
    let b_at: Vec<_> = (0..t.tn)
        .map(|j| {
            let off = k.u(j * t.nt);
            let c = k.iadd(col0, off);
            let over = k.ult(last_col, c);
            let c = k.select_u(over, last_col, c);
            k.imul(c, kc)
        })
        .collect();
    let zero = k.coopmat_zero(tc);
    let accs: Vec<_> = (0..t.tm * t.tn).map(|_| k.var_of(tc, zero)).collect();
    let zero_u = k.u(0);
    let wg = t.sgm * t.sgn * sg;
    if t.tensor {
        assert!(t.workgroup && t.tm == 1 && t.tn == 1 && t.stage == 0, "tensor addressing: one workgroup-scope tile, not staged");
        let lt = k.tensor_layout_type();
        let vt = k.tensor_view_transpose_type();
        let rows_c = k.u(rows_held);
        let la = k.tensor_layout(lt, rows_c, kc);
        let lb = k.tensor_layout(lt, nc_all, kc);
        let view = k.tensor_view(vt);
        let a_init = k.coopmat_null(ta);
        let b_init = k.coopmat_null(tb);
        let mtc = k.u(t.mt);
        let ntc = k.u(t.nt);
        let ktc = k.u(t.kt);
        k.for_(zero_u, kc, ktc, |k, k0| {
            let sa = k.tensor_slice(lt, la, m0, mtc, k0, ktc);
            let a = k.coop_load_tensor(ta, x, a_init, sa, None);
            let sb = k.tensor_slice(lt, lb, n0, ntc, k0, ktc);
            let b = k.coop_load_tensor(tb, w, b_init, sb, Some(view));
            let v = accs[0];
            let c = k.get(v);
            let c = k.coop_muladd(tc, a, b, c);
            k.set(v, c);
        });
    } else if t.stage == 0 {
        let ktc = k.u(t.kt);
        k.for_(zero_u, kc, ktc, |k, k0| {
            let a: Vec<_> = a_at
                .iter()
                .map(|&at| {
                    let at = k.iadd(at, k0);
                    k.coop_load(ta, x, at, false, kdim)
                })
                .collect();
            let b: Vec<_> = b_at
                .iter()
                .map(|&at| {
                    let at = k.iadd(at, k0);
                    k.coop_load(tb, w, at, true, kdim)
                })
                .collect();
            for i in 0..t.tm as usize {
                for j in 0..t.tn as usize {
                    let v = accs[i * t.tn as usize + j];
                    let c = k.get(v);
                    let c = k.coop_muladd(tc, a[i], b[j], c);
                    k.set(v, c);
                }
            }
        });
    } else {
        // Stage `bk` columns of the group's rows of X and W in workgroup memory,
        // eight bf16 per `uvec4`, one spare `uvec4` per row against bank conflicts.
        let bk = t.stage * t.kt;
        assert!(bk.is_multiple_of(8) && t.kt.is_multiple_of(8) && kdim.is_multiple_of(bk), "stage {bk} against K {kdim}");
        let vpr = bk / 8;
        let stride = vpr + 1;
        let a_s = k.shared_vec4(bm * stride);
        let b_s = k.shared_vec4(bn * stride);
        let x4 = k.buffer(4, Elem::UVec4);
        let w4 = k.buffer(5, Elem::UVec4);
        let kv = k.u(kdim / 8);
        let vprc = k.u(vpr);
        let stc = k.u(stride);
        let bkc = k.u(bk);
        let lid = k.local_id();
        let wgc = k.u(wg);
        let total = k.u((bm + bn) * vpr);
        let a_total = k.u(bm * vpr);
        let last_row_c = k.u(rows_held - 1);
        let last_col_c = k.u(n - 1);
        let eight = k.u(8);
        k.for_(zero_u, kc, bkc, |k, k0| {
            let k0v = k.udiv(k0, eight);
            k.for_(lid, total, wgc, |k, e| {
                let is_a = k.ult(e, a_total);
                k.if_else(
                    is_a,
                    |k| {
                        let r = k.udiv(e, vprc);
                        let c = k.umod(e, vprc);
                        let row = k.iadd(m0, r);
                        let over = k.ult(last_row_c, row);
                        let row = k.select_u(over, last_row_c, row);
                        let at = k.imul(row, kv);
                        let at = k.iadd(at, k0v);
                        let at = k.iadd(at, c);
                        let v = k.ld(x4, at);
                        let sa = k.imul(r, stc);
                        let sa = k.iadd(sa, c);
                        k.sst(a_s, sa, v);
                    },
                    |k| {
                        let eb = k.isub(e, a_total);
                        let r = k.udiv(eb, vprc);
                        let c = k.umod(eb, vprc);
                        let col = k.iadd(n0, r);
                        let over = k.ult(last_col_c, col);
                        let col = k.select_u(over, last_col_c, col);
                        let at = k.imul(col, kv);
                        let at = k.iadd(at, k0v);
                        let at = k.iadd(at, c);
                        let v = k.ld(w4, at);
                        let sb = k.imul(r, stc);
                        let sb = k.iadd(sb, c);
                        k.sst(b_s, sb, v);
                    },
                );
            });
            k.barrier();
            for kk in 0..t.stage {
                let koff = k.u(kk * t.kt / 8);
                let a: Vec<_> = (0..t.tm)
                    .map(|i| {
                        let r = k.u(i * t.mt);
                        let r = k.iadd(lr0, r);
                        let at = k.imul(r, stc);
                        let at = k.iadd(at, koff);
                        k.coop_load_shared(ta, a_s, at, false, stride)
                    })
                    .collect();
                let b: Vec<_> = (0..t.tn)
                    .map(|j| {
                        let c = k.u(j * t.nt);
                        let c = k.iadd(lc0, c);
                        let at = k.imul(c, stc);
                        let at = k.iadd(at, koff);
                        k.coop_load_shared(tb, b_s, at, true, stride)
                    })
                    .collect();
                for i in 0..t.tm as usize {
                    for j in 0..t.tn as usize {
                        let v = accs[i * t.tn as usize + j];
                        let c = k.get(v);
                        let c = k.coop_muladd(tc, a[i], b[j], c);
                        k.set(v, c);
                    }
                }
            }
            k.barrier();
        });
    }
    if let Some(c_tile) = c_tile {
        for i in 0..t.tm {
            for j in 0..t.tn {
                let c = k.get(accs[(i * t.tn + j) as usize]);
                let r = k.u(i * t.mt);
                let r = k.iadd(lr0, r);
                let cc = k.u(j * t.nt);
                let cc = k.iadd(lc0, cc);
                let at = k.imul(r, bnc);
                let at = k.iadd(at, cc);
                k.coop_store_shared(c_tile, at, c, bn);
            }
        }
        k.barrier();
    } else {
        // The same roundings as below, matrix by matrix: bf16(acc), or
        // bf16(y + bf16(acc)) for the residual.
        let tcb = k.coopmat_type_scoped(elem, t.mt, t.nt, 2, t.workgroup);
        for i in 0..t.tm {
            for j in 0..t.tn {
                let c = k.get(accs[(i * t.tn + j) as usize]);
                let r = k.u(i * t.mt);
                let r = k.iadd(row0, r);
                let cc = k.u(j * t.nt);
                let cc = k.iadd(col0, cc);
                let at = k.imul(r, nc_all);
                let at = k.iadd(at, cc);
                match out {
                    Out::F32 => k.coop_store(y, at, c, n),
                    Out::Bf16 => {
                        let b = k.coop_convert(tcb, c);
                        k.coop_store(y, at, b, n);
                    }
                    Out::Residual => {
                        let rb = k.coop_convert(tcb, c);
                        let rf = k.coop_convert(tc, rb);
                        let old = k.coop_load(tcb, y, at, false, n);
                        let of = k.coop_convert(tc, old);
                        let sum = k.coop_add(tc, of, rf);
                        let b = k.coop_convert(tcb, sum);
                        k.coop_store(y, at, b, n);
                    }
                }
            }
        }
    }
    let lid = k.local_id();
    let total = k.u(bm * bn);
    let step = k.u(wg);
    let nc = k.u(n);
    // The output tile from workgroup memory (unless `direct`).
    if let Some(c_tile) = c_tile {
        k.for_(lid, total, step, |k, e| {
            let r = k.udiv(e, bnc);
            let c = k.umod(e, bnc);
            let row = k.iadd(m0, r);
            let col = k.iadd(n0, c);
            let in_m = k.ult(row, m);
            let in_n = k.ult(col, nc);
            let inside = k.land(in_m, in_n);
            k.if_(inside, |k| {
                let acc = k.sld(c_tile, e);
                let yr = k.imul(row, nc);
                let at = k.iadd(yr, col);
                match out {
                    Out::F32 => k.st(y, at, acc),
                    Out::Bf16 => {
                        let b = k.f_to_half(acc);
                        k.st(y, at, b);
                    }
                    Out::Residual => {
                        let r = k.round_half(acc);
                        let old = k.ld(y, at);
                        let of = k.half_to_f(old);
                        let s = k.fadd(of, r);
                        let b = k.f_to_half(s);
                        k.st(y, at, b);
                    }
                }
            });
        });
    }
    let tag = match out {
        Out::Bf16 => "bf16",
        Out::F32 => "f32",
        Out::Residual => "res",
    };
    done(
        format!(
            "gemm_coop_{kdim}x{n}_{tag}_t{}x{}x{}_{}x{}_{}x{}{}{}{}{}{}",
            t.mt,
            t.nt,
            t.kt,
            t.tm,
            t.tn,
            t.sgm,
            t.sgn,
            if t.workgroup { if t.tensor { "_wgt" } else { "_wg" } } else { "" },
            if t.stage > 0 { format!("_st{}", t.stage) } else { String::new() },
            if elem == CoopElem::F16 { "_f16" } else { "" },
            if m_first { "_mf" } else { "" },
            if t.direct { "_d" } else { "" }
        ),
        k,
        if t.stage > 0 { 6 } else { 4 },
    )
}

/// Workgroup memory of [`gemm_coop`]: the f32 output tile, and the staged
/// tiles of X and W.
pub fn gemm_coop_shared_bytes(t: CoopTile) -> u32 {
    let (bm, bn) = (t.block_m(), t.block_n());
    let staged = if t.stage > 0 { (bm + bn) * (t.stage * t.kt / 8 + 1) * 16 } else { 0 };
    if t.direct { staged } else { bm * bn * 4 + staged }
}

pub fn gemm_coop_groups(m: u32, n: u32, t: CoopTile) -> u32 {
    m.div_ceil(t.block_m()) * n.div_ceil(t.block_n())
}

/// The gate/up projection of a Gemma MLP and its activation in one kernel: `[G | U] = X·Wᵀ` with `W` `[2·inter][K]` (gate rows, then up
/// rows), `H[m][inter] = h(h(gelu(h(G))) · h(U))` (`h` the 16-bit format): the roundings of the projection stored, then of
/// [`super::gemma_rows_kernels::gelu_rows`]. A workgroup-scope tile of `t.mt` rows × `t.nt` columns of both halves: two accumulators, the
/// same `X` fragment, the gate's and the up's rows of `W`; the epilogue through workgroup memory. Bindings `state, W, X, H`; groups
/// [`gemm_coop_gelu_groups`].
pub fn gemm_coop_gelu(kdim: u32, inter: u32, sg: u32, t: CoopTile, rows_held: u32, elem: CoopElem, m_first: bool) -> Emitted {
    assert!(
        t.workgroup && !t.tensor && t.tm == 1 && t.tn == 1 && t.stage == 0 && kdim.is_multiple_of(t.kt) && inter.is_multiple_of(t.nt) && rows_held.is_multiple_of(t.mt) && rows_held >= t.mt,
        "K {kdim}, inter {inter}, rows {rows_held} against tile {t:?}"
    );
    let (bm, bn) = (t.mt, t.nt);
    let wg = t.sgm * t.sgn * sg;
    let mut k = Kernel::new(wg, sg);
    let state = k.buffer(0, Elem::U32);
    let w = k.buffer(1, Elem::U16);
    let x = k.buffer(2, Elem::U16);
    let h = k.buffer(3, Elem::U16);
    let c_g = k.shared(bm * bn, true);
    let c_u = k.shared(bm * bn, true);
    let ta = k.coopmat_type_scoped(elem, t.mt, t.kt, 0, true);
    let tb = k.coopmat_type_scoped(elem, t.kt, t.nt, 1, true);
    let tc = k.coopmat_type_scoped(CoopElem::F32, t.mt, t.nt, 2, true);
    let m = rows(&mut k, state);
    let g = k.flat_group();
    let (gm, gn) = tile_of(&mut k, g, m, bm, inter / bn, m_first);
    let bmc = k.u(bm);
    let bnc = k.u(bn);
    let m0 = k.imul(gm, bmc);
    let n0 = k.imul(gn, bnc);
    let kc = k.u(kdim);
    let last_row = k.u(rows_held - t.mt);
    let r = {
        let over = k.ult(last_row, m0);
        k.select_u(over, last_row, m0)
    };
    let a_at = k.imul(r, kc);
    let g_at = k.imul(n0, kc);
    let up_rows = k.u(inter);
    let u_row0 = k.iadd(n0, up_rows);
    let u_at = k.imul(u_row0, kc);
    let zero = k.coopmat_zero(tc);
    let acc_g = k.var_of(tc, zero);
    let acc_u = k.var_of(tc, zero);
    let zero_u = k.u(0);
    let ktc = k.u(t.kt);
    k.for_(zero_u, kc, ktc, |k, k0| {
        let aa = k.iadd(a_at, k0);
        let a = k.coop_load(ta, x, aa, false, kdim);
        let ga = k.iadd(g_at, k0);
        let bg = k.coop_load(tb, w, ga, true, kdim);
        let ua = k.iadd(u_at, k0);
        let bu = k.coop_load(tb, w, ua, true, kdim);
        let c = k.get(acc_g);
        let c = k.coop_muladd(tc, a, bg, c);
        k.set(acc_g, c);
        let c = k.get(acc_u);
        let c = k.coop_muladd(tc, a, bu, c);
        k.set(acc_u, c);
    });
    let cg = k.get(acc_g);
    let cu = k.get(acc_u);
    k.coop_store_shared(c_g, zero_u, cg, bn);
    k.coop_store_shared(c_u, zero_u, cu, bn);
    k.barrier();
    let lid = k.local_id();
    let total = k.u(bm * bn);
    let step = k.u(wg);
    let inter_c = k.u(inter);
    k.for_(lid, total, step, |k, e| {
        let r = k.udiv(e, bnc);
        let c = k.umod(e, bnc);
        let row = k.iadd(m0, r);
        let inside = k.ult(row, m);
        k.if_(inside, |k| {
            let gv = k.sld(c_g, e);
            let uv = k.sld(c_u, e);
            let gv = k.round_half(gv);
            let uv = k.round_half(uv);
            let a = super::gemma_kernels::gelu(k, gv);
            let a = k.round_half(a);
            let o = k.fmul(a, uv);
            let b = k.f_to_half(o);
            let col = k.iadd(n0, c);
            let hr = k.imul(row, inter_c);
            let at = k.iadd(hr, col);
            k.st(h, at, b);
        });
    });
    done(format!("gemm_coop_gelu_{kdim}x{inter}_t{}x{}x{}_{}x{}_wg{}", t.mt, t.nt, t.kt, t.sgm, t.sgn, if m_first { "_mf" } else { "" }), k, 4)
}

/// The per-layer gate of a Gemma layer and its activation in one kernel: `G = X·Wᵀ` (`W` `[n][K]`), `H[m][n] = bf16(bf16(gelu(bf16(G))) · U[r][c])`
/// with `U` read at `r · u_stride + c` (the layer's slice of the per-layer inputs): [`super::gemma_rows_kernels::gelu_rows`] after
/// [`gemm_coop`] in one pass, the epilogue through workgroup memory. Bindings `state, W, X, U, H`; groups [`gemm_coop_groups`].
#[allow(clippy::too_many_arguments)]
pub fn gemm_coop_gelu_gate(kdim: u32, n: u32, u_stride: u32, sg: u32, t: CoopTile, rows_held: u32, elem: CoopElem, m_first: bool) -> Emitted {
    assert!(
        t.workgroup && !t.tensor && t.tm == 1 && t.tn == 1 && t.stage == 0 && kdim.is_multiple_of(t.kt) && n.is_multiple_of(t.nt) && rows_held.is_multiple_of(t.mt) && rows_held >= t.mt,
        "K {kdim}, N {n}, rows {rows_held} against tile {t:?}"
    );
    let (bm, bn) = (t.mt, t.nt);
    let wg = t.sgm * t.sgn * sg;
    let mut k = Kernel::new(wg, sg);
    let state = k.buffer(0, Elem::U32);
    let w = k.buffer(1, Elem::U16);
    let x = k.buffer(2, Elem::U16);
    let u = k.buffer(3, Elem::U16);
    let h = k.buffer(4, Elem::U16);
    let c_tile = k.shared(bm * bn, true);
    let ta = k.coopmat_type_scoped(elem, t.mt, t.kt, 0, true);
    let tb = k.coopmat_type_scoped(elem, t.kt, t.nt, 1, true);
    let tc = k.coopmat_type_scoped(CoopElem::F32, t.mt, t.nt, 2, true);
    let m = rows(&mut k, state);
    let g = k.flat_group();
    let (gm, gn) = tile_of(&mut k, g, m, bm, n / bn, m_first);
    let bmc = k.u(bm);
    let bnc = k.u(bn);
    let m0 = k.imul(gm, bmc);
    let n0 = k.imul(gn, bnc);
    let kc = k.u(kdim);
    let last_row = k.u(rows_held - t.mt);
    let r = {
        let over = k.ult(last_row, m0);
        k.select_u(over, last_row, m0)
    };
    let a_at = k.imul(r, kc);
    let b_at = k.imul(n0, kc);
    let zero = k.coopmat_zero(tc);
    let acc = k.var_of(tc, zero);
    let zero_u = k.u(0);
    let ktc = k.u(t.kt);
    k.for_(zero_u, kc, ktc, |k, k0| {
        let aa = k.iadd(a_at, k0);
        let a = k.coop_load(ta, x, aa, false, kdim);
        let ba = k.iadd(b_at, k0);
        let b = k.coop_load(tb, w, ba, true, kdim);
        let c = k.get(acc);
        let c = k.coop_muladd(tc, a, b, c);
        k.set(acc, c);
    });
    let c = k.get(acc);
    k.coop_store_shared(c_tile, zero_u, c, bn);
    k.barrier();
    let lid = k.local_id();
    let total = k.u(bm * bn);
    let step = k.u(wg);
    let n_c = k.u(n);
    let us = k.u(u_stride);
    k.for_(lid, total, step, |k, e| {
        let r = k.udiv(e, bnc);
        let c = k.umod(e, bnc);
        let row = k.iadd(m0, r);
        let inside = k.ult(row, m);
        k.if_(inside, |k| {
            let gv = k.sld(c_tile, e);
            let gv = k.round_half(gv);
            let a = super::gemma_kernels::gelu(k, gv);
            let a = k.round_half(a);
            let col = k.iadd(n0, c);
            let ur = k.imul(row, us);
            let ui = k.iadd(ur, col);
            let uh = k.ld(u, ui);
            let uf = k.half_to_f(uh);
            let o = k.fmul(a, uf);
            let b = k.f_to_half(o);
            let hr = k.imul(row, n_c);
            let at = k.iadd(hr, col);
            k.st(h, at, b);
        });
    });
    done(format!("gemm_coop_gelu_gate_{kdim}x{n}_t{}x{}x{}_{}x{}_wg{}", t.mt, t.nt, t.kt, t.sgm, t.sgn, if m_first { "_mf" } else { "" }), k, 5)
}

/// [`rmsnorm_add_rows`](super::gemma_rows_kernels::rmsnorm_add_rows) of a layer's MLP output and the per-layer gate [`gemm_coop_gelu_gate`] in one
/// kernel: `x' = bf16(x + bf16(rmsnorm(o)·w))` is built tile by tile in workgroup memory as the `A` operand (and written back to `x` by the
/// workgroup's row tile), `H = bf16(bf16(gelu(bf16(x'·Wᵀ))) · U)`. One column tile (`t.nt == n`) so that `o` is read once. Bindings `state, W,
/// x (uvec4, read and written), o (uvec4), w (uvec4), U, H`; groups `rows / mt`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_coop_gelu_gate_res(kdim: u32, n: u32, u_stride: u32, eps: f32, sg: u32, t: CoopTile, rows_held: u32, elem: CoopElem) -> Emitted {
    assert!(
        t.workgroup && !t.tensor && t.tm == 1 && t.tn == 1 && t.stage == 0 && t.nt == n && kdim.is_multiple_of(t.kt) && t.kt.is_multiple_of(8) && rows_held.is_multiple_of(t.mt) && rows_held >= t.mt,
        "K {kdim}, N {n}, rows {rows_held} against tile {t:?}"
    );
    let (bm, bn) = (t.mt, t.nt);
    let wg = t.sgm * t.sgn * sg;
    let mut k = Kernel::new(wg, sg);
    let state = k.buffer(0, Elem::U32);
    let w = k.buffer(1, Elem::U16);
    let x = k.buffer(2, Elem::UVec4);
    let o = k.buffer(3, Elem::UVec4);
    let nw = k.buffer(4, Elem::UVec4);
    let u = k.buffer(5, Elem::U16);
    let h = k.buffer(6, Elem::U16);
    let c_tile = k.shared(bm * bn, true);
    let vpr = t.kt / 8;
    let stride = vpr + 1;
    let a_s = k.shared_vec4(bm * stride);
    let invs = k.shared(bm, true);
    let ta = k.coopmat_type_scoped(elem, t.mt, t.kt, 0, true);
    let tb = k.coopmat_type_scoped(elem, t.kt, t.nt, 1, true);
    let tc = k.coopmat_type_scoped(CoopElem::F32, t.mt, t.nt, 2, true);
    let m = rows(&mut k, state);
    let m0 = {
        let g = k.flat_group();
        let bmc = k.u(bm);
        k.imul(g, bmc)
    };
    let lid = k.local_id();
    let sgid = k.subgroup_id();
    let lane = k.lane();
    let kv = k.u(kdim / 8);
    let last_row = k.u(rows_held - 1);
    let one = k.f(1.0);
    let inv_d = k.f(1.0 / kdim as f32);
    let e = k.f(eps);
    // 1. 1/rms of the MLP output of each row of the tile: a subgroup takes bm / subgroups rows.
    let per_sg = bm / (t.sgm * t.sgn);
    for i in 0..per_sg {
        let sgn_c = k.u(per_sg);
        let r0 = k.imul(sgid, sgn_c);
        let ic = k.u(i);
        let r = k.iadd(r0, ic);
        let row = k.iadd(m0, r);
        let over = k.ult(last_row, row);
        let row = k.select_u(over, last_row, row);
        let rb = k.imul(row, kv);
        let zero = k.f(0.0);
        let acc = k.var_f32(zero);
        let sgc = k.u(sg);
        k.for_(lane, kv, sgc, |k, c| {
            let at = k.iadd(rb, c);
            let v = k.ld(o, at);
            for wi in 0..4 {
                let word = k.comp(v, wi);
                let lo = k.lo_f(word);
                let hi = k.hi_f(word);
                let a = k.get(acc);
                let a = k.fma(lo, lo, a);
                let a = k.fma(hi, hi, a);
                k.set(acc, a);
            }
        });
        let s = k.get(acc);
        let ss = k.sg_fadd(s);
        let mean = k.fmul(ss, inv_d);
        let mean = k.fadd(mean, e);
        let rt = k.sqrt(mean);
        let inv = k.fdiv(one, rt);
        let is0 = {
            let z = k.u(1);
            k.ult(lane, z)
        };
        k.if_(is0, |k| k.sst(invs, r, inv));
    }
    k.barrier();
    // 2. The K loop: A built in workgroup memory, B straight from W.
    let zero_c = k.coopmat_zero(tc);
    let acc = k.var_of(tc, zero_c);
    let zero_u = k.u(0);
    let ktc = k.u(t.kt);
    let kc = k.u(kdim);
    let vprc = k.u(vpr);
    let stc = k.u(stride);
    let wgc = k.u(wg);
    let tot = k.u(bm * vpr);
    let b_at = zero_u;
    let first_col_tile = true;
    k.for_(zero_u, kc, ktc, |k, k0| {
        let k0v = {
            let eight = k.u(8);
            k.udiv(k0, eight)
        };
        k.for_(lid, tot, wgc, |k, v| {
            let r = k.udiv(v, vprc);
            let c = k.umod(v, vprc);
            let row = k.iadd(m0, r);
            let over = k.ult(last_row, row);
            let rowc = k.select_u(over, last_row, row);
            let at = k.imul(rowc, kv);
            let at = k.iadd(at, k0v);
            let at = k.iadd(at, c);
            let xv = k.ld(x, at);
            let ov = k.ld(o, at);
            let wv_at = k.iadd(k0v, c);
            let wv = k.ld(nw, wv_at);
            let inv = k.sld(invs, r);
            let mut words = Vec::new();
            for wi in 0..4 {
                let xw = k.comp(xv, wi);
                let ow = k.comp(ov, wi);
                let ww = k.comp(wv, wi);
                let mut outs = Vec::new();
                for half in 0..2 {
                    let (xf, of, wf) = if half == 0 { (k.lo_f(xw), k.lo_f(ow), k.lo_f(ww)) } else { (k.hi_f(xw), k.hi_f(ow), k.hi_f(ww)) };
                    let nrm = k.fmul(of, inv);
                    let sc = k.fmul(nrm, wf);
                    let y = k.round_half(sc);
                    let sum = k.fadd(xf, y);
                    outs.push(k.f_to_half(sum));
                }
                let s16 = k.u(16);
                let hi = k.shl(outs[1], s16);
                words.push(k.or(outs[0], hi));
            }
            let packed = k.uvec4([words[0], words[1], words[2], words[3]]);
            let sa = k.imul(r, stc);
            let sa = k.iadd(sa, c);
            k.sst(a_s, sa, packed);
            // The tile's rows take the new residual with them.
            let inside = k.ult(row, m);
            k.if_(inside, |k| k.st(x, at, packed));
        });
        k.barrier();
        let a = k.coop_load_shared(ta, a_s, zero_u, false, stride);
        let ba = k.iadd(b_at, k0);
        let _ = first_col_tile;
        let b = k.coop_load(tb, w, ba, true, kdim);
        let c = k.get(acc);
        let c = k.coop_muladd(tc, a, b, c);
        k.set(acc, c);
        k.barrier();
    });
    let c = k.get(acc);
    k.coop_store_shared(c_tile, zero_u, c, bn);
    k.barrier();
    let total = k.u(bm * bn);
    let bnc = k.u(bn);
    let n_c = k.u(n);
    let us = k.u(u_stride);
    k.for_(lid, total, wgc, |k, e| {
        let r = k.udiv(e, bnc);
        let col = k.umod(e, bnc);
        let row = k.iadd(m0, r);
        let inside = k.ult(row, m);
        k.if_(inside, |k| {
            let gv = k.sld(c_tile, e);
            let gv = k.round_half(gv);
            let a = super::gemma_kernels::gelu(k, gv);
            let a = k.round_half(a);
            let ur = k.imul(row, us);
            let ui = k.iadd(ur, col);
            let uh = k.ld(u, ui);
            let uf = k.half_to_f(uh);
            let o2 = k.fmul(a, uf);
            let b = k.f_to_half(o2);
            let hr = k.imul(row, n_c);
            let at = k.iadd(hr, col);
            k.st(h, at, b);
        });
    });
    done(format!("gemm_coop_gelu_gate_res_{kdim}x{n}_t{}x{}x{}_{}x{}", t.mt, t.nt, t.kt, t.sgm, t.sgn), k, 7)
}

/// Groups of [`gemm_coop_gelu`] for `m` rows.
pub fn gemm_coop_gelu_groups(m: u32, inter: u32, t: CoopTile) -> u32 {
    m.div_ceil(t.mt) * (inter / t.nt)
}

/// Head norms, partial RoPE and the KV append of every row: groups
/// `m · (heads + 2·kv_heads)`, row `g / (heads + 2·kv_heads)` at position
/// `pos + row`. Same bindings as the decode kernel.
pub fn qk_rope_append_rows(s: AttnShape, sg: u32) -> Emitted {
    qk_rope_append_rows_seg(s, sg, false)
}

/// [`qk_rope_append_rows`], with `seg` the block's rows several inputs one after the other (binding 8, `[m]` u32: the
/// position of the first row of the row's input): the row rotated at its position in its input, `pos + row − seg[row]`, its K
/// and V still appended at `pos + row` (Qwen3's encoders, a batch of inputs in one block; [`super::fatc::sdpa_tc`] with `seg`
/// keeps each row to its input's keys).
pub fn qk_rope_append_rows_seg(s: AttnShape, sg: u32, seg: bool) -> Emitted {
    qk_rope_append_rows_seg_format(s, sg, seg, super::kv8::Layout::Fp16)
}

pub(super) fn qk_rope_append_rows_seg_format(s: AttnShape, sg: u32, seg: bool, layout: super::kv8::Layout) -> Emitted {
    let hd = s.head_dim;
    let half = s.rotary / 2;
    let per = s.heads + 2 * s.kv_heads;
    let mut k = Kernel::new(hd, sg);
    let state = k.buffer(0, Elem::U32);
    let qkv = k.buffer(1, Elem::U16);
    let qn = k.buffer(2, Elem::U16);
    let kn = k.buffer(3, Elem::U16);
    let cos = k.buffer(4, Elem::U16);
    let sin = k.buffer(5, Elem::U16);
    let kc = k.buffer(6, Elem::U16);
    let vc = k.buffer(7, Elem::U16);
    let segb = if seg { Some(k.buffer(8, Elem::U32)) } else { None };
    let scratch = k.shared(k.subgroups() + 1, true);
    let rowbuf = k.shared(hd, true);
    let gg = k.flat_group();
    let perc = k.u(per);
    let row = k.udiv(gg, perc);
    let g = k.umod(gg, perc);
    let lid = k.local_id();
    let p0 = pos(&mut k, state);
    let p = k.iadd(p0, row);
    // The rotation's position: the row's in its input.
    let prot = match segb {
        Some(sb) => {
            let first = k.ld(sb, row);
            k.isub(p, first)
        }
        None => p,
    };
    let widthc = k.u(s.qkv_width());
    let rbase = k.imul(row, widthc);
    let heads = k.u(s.heads);
    let is_q = k.ult(g, heads);
    let hk = k.u(s.heads + s.kv_heads);
    let is_qk = k.ult(g, hk);
    let hdc = k.u(hd);
    let cap_hd = k.u(s.capacity * hd);
    k.if_else(
        is_qk,
        |k| {
            let qw = k.u(s.q_width());
            let q_stride = k.u(s.q_stride());
            let kvh = k.isub(g, heads);
            let q_at = k.imul(g, q_stride);
            let kv_at = k.imul(kvh, hdc);
            let k_at = k.iadd(qw, kv_at);
            let col = k.select_u(is_q, q_at, k_at);
            let col = k.iadd(col, lid);
            let at = k.iadd(rbase, col);
            let h = k.ld(qkv, at);
            let x = k.half_to_f(h);
            // Qwen2.5's biases (`[q | k | v]` in `q_norm`'s place), one bf16 rounding; Qwen3.5's per-head norms.
            let x = if s.bias {
                let bh = k.ld(qn, col);
                let bf = k.half_to_f(bh);
                let y = k.fadd(x, bf);
                k.round_half(y)
            } else {
                x
            };
            let yv = if s.qk_norm {
                let x2 = k.fmul(x, x);
                let ss = k.wg_reduce(x2, scratch, false);
                let inv_d = k.f(1.0 / hd as f32);
                let e = k.f(s.eps);
                let mm = k.fmul(ss, inv_d);
                let mm = k.fadd(mm, e);
                let r = k.sqrt(mm);
                let one = k.f(1.0);
                let inv = k.fdiv(one, r);
                let wq = k.ld(qn, lid);
                let wk = k.ld(kn, lid);
                let wh = k.select_u(is_q, wq, wk);
                let wf = k.half_to_f(wh);
                let wf = if s.qk_plus_one { k.fadd(wf, one) } else { wf };
                let n = k.fmul(x, inv);
                let yv = k.fmul(n, wf);
                k.round_half(yv)
            } else {
                x
            };
            k.sst(rowbuf, lid, yv);
            k.barrier();
            let rot = k.u(s.rotary);
            let hc = k.u(half);
            let in_rot = k.ult(lid, rot);
            let outv = k.var_f32(yv);
            k.if_(in_rot, |k| {
                let first = k.ult(lid, hc);
                let j_hi = k.isub(lid, hc);
                let j = k.select_u(first, lid, j_hi);
                let ph = k.imul(prot, hc);
                let t = k.iadd(ph, j);
                let ch = k.ld(cos, t);
                let sh = k.ld(sin, t);
                let c = k.half_to_f(ch);
                let sn = k.half_to_f(sh);
                let a = k.sld(rowbuf, j);
                let jb = k.iadd(j, hc);
                let b = k.sld(rowbuf, jb);
                let ac = k.fmul(a, c);
                let bs = k.fmul(b, sn);
                let lo = k.fsub(ac, bs);
                let as_ = k.fmul(a, sn);
                let bc = k.fmul(b, c);
                let hi = k.fadd(as_, bc);
                let r = k.select_f(first, lo, hi);
                k.set(outv, r);
            });
            let o = k.get(outv);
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
            let vh = k.isub(g, hk);
            let vbase = k.u(s.q_width() + s.kv_width());
            let off = k.imul(vh, hdc);
            let col = k.iadd(vbase, off);
            let col = k.iadd(col, lid);
            let src = k.iadd(rbase, col);
            let v = k.ld(qkv, src);
            let v = if s.bias {
                let bh = k.ld(qn, col);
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
    done(format!("qk_rope_append_rows_h{}kv{}d{}{}{}{suffix}", s.heads, s.kv_heads, hd, s.tag(), if seg { "_seg" } else { "" }), k, if seg { 9 } else { 8 })
}

/// Causal attention of every row, one group per (row, head) over the
/// `pos + row + 1` cached keys — the decode kernel's computation, row by row,
/// with its output gate. Bindings `state, qkv, k_cache, v_cache, scores
/// ([m][heads][capacity] f32), out`; groups `m · heads`.
pub fn sdpa_rows(s: AttnShape, sg: u32) -> Emitted {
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
    let gg = k.flat_group();
    let headsc = k.u(s.heads);
    let row = k.udiv(gg, headsc);
    let h = k.umod(gg, headsc);
    let lid = k.local_id();
    let p0 = pos(&mut k, state);
    let p = k.iadd(p0, row);
    let one_u = k.u(1);
    let len = k.iadd(p, one_u);
    // LFM3's sliding layers: the last `window` positions; without a window the module is the one it was before LFM3, word for word.
    let start = (s.window > 0).then(|| super::kernels::window_start(&mut k, len, s.window));
    let group = k.u(s.heads / s.kv_heads);
    let kvh = k.udiv(h, group);
    let hdc = k.u(hd);
    let q_stride = k.u(s.q_stride());
    let widthc = k.u(s.qkv_width());
    let rbase = k.imul(row, widthc);
    let q_base = k.imul(h, q_stride);
    let q_base = k.iadd(rbase, q_base);
    let step = k.u(wg);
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
    let row_base = k.imul(gg, cap);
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
    let out_w = k.u(s.out_width());
    let obase = k.imul(row, out_w);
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
            let sgm = k.sigmoid(gf);
            let r = k.fmul(o, sgm);
            k.f_to_half(r)
        } else if s.head_gate {
            let g0 = k.u(s.gate_at());
            let gat = k.iadd(rbase, g0);
            let gat = k.iadd(gat, h);
            super::kernels::head_gate_of(k, qkv, gat, o)
        } else {
            k.f_to_half(o)
        };
        let hb = k.imul(h, hdc);
        let oat = k.iadd(obase, hb);
        let oat = k.iadd(oat, d);
        k.st(out, oat, b);
    });
    done(format!("sdpa_rows_h{}kv{}d{}{}", s.heads, s.kv_heads, hd, s.tag()), k, 6)
}

/// Causal attention of the block by tiles of `bq` queries ("flash"): one group
/// per (query tile, head), 256 invocations, one dimension of the head each
/// (`head_dim` = 256). The tile's queries are staged in workgroup memory; the
/// keys up to the tile's last position are walked by tiles of `bk`, staged
/// (bf16 pairs, one spare word per row against bank conflicts); scores
/// `q·k/√hd`, masked past each query's position, then an online softmax per
/// query (running max and sum, the accumulators rescaled), the values of the
/// tile staged the same way and accumulated in registers. Output as
/// [`sdpa_rows`]: `bf16(o/l)`, then the gate. Bindings `state, qkv, k_cache
/// (u32 pairs), v_cache (u32 pairs), out`; groups `ceil(m / bq) · heads`.
pub fn sdpa_flash(s: AttnShape, sg: u32, bq: u32, bk: u32) -> Emitted {
    let hd = s.head_dim;
    let wg = 256;
    assert_eq!(hd, wg, "one invocation per dimension of a {hd}-wide head");
    assert!((bq * bk).is_multiple_of(wg) && bq <= wg, "bq {bq} × bk {bk}");
    let per = bq * bk / wg;
    let half = hd / 2;
    let stride = half + 1;
    let mut k = Kernel::new(wg, sg);
    let state = k.buffer(0, Elem::U32);
    let qkv = k.buffer(1, Elem::U16);
    let kc = k.buffer(2, Elem::U32);
    let vc = k.buffer(3, Elem::U32);
    let out = k.buffer(4, Elem::U16);
    let qs = k.shared(bq * hd, true);
    let kv = k.shared(bk * stride, false);
    let sp = k.shared(bq * bk, true);
    let mrow = k.shared(bq, true);
    let lrow = k.shared(bq, true);
    let corr = k.shared(bq, true);
    let m = rows(&mut k, state);
    let p0 = pos(&mut k, state);
    let gg = k.flat_group();
    let headsc = k.u(s.heads);
    let h = k.umod(gg, headsc);
    let qt = k.udiv(gg, headsc);
    let bqc = k.u(bq);
    let r0 = k.imul(qt, bqc);
    let t = k.local_id();
    let hdc = k.u(hd);
    let widthc = k.u(s.qkv_width());
    let two_hd = k.u(2 * hd);
    let hq = k.imul(h, two_hd);
    let group = k.u(s.heads / s.kv_heads);
    let kvh = k.udiv(h, group);
    let cap = k.u(s.capacity);
    let cap_m1 = k.u(s.capacity - 1);
    let halfc = k.u(half);
    let kv_base = k.u(s.capacity * half);
    let kv_base = k.imul(kvh, kv_base);
    let stc = k.u(stride);
    let wgc = k.u(wg);
    let zero_u = k.u(0);
    let one_u = k.u(1);
    let neg = k.f(f32::MIN);
    let zero_f = k.f(0.0);
    // The rows of this tile, and the keys they see: up to the last row's position.
    let left = k.isub(m, r0);
    let short = k.ult(left, bqc);
    let rows_here = k.select_u(short, left, bqc);
    let last = k.iadd(p0, r0);
    let kv_end = k.iadd(last, rows_here);
    let _ = cap;
    // Stage the queries (zero past the block).
    let qn = k.u(bq * hd);
    k.for_(t, qn, wgc, |k, e| {
        let i = k.udiv(e, hdc);
        let d = k.umod(e, hdc);
        let row = k.iadd(r0, i);
        let inside = k.ult(row, m);
        let qv = k.var_f32(zero_f);
        k.if_(inside, |k| {
            let at = k.imul(row, widthc);
            let at = k.iadd(at, hq);
            let at = k.iadd(at, d);
            let qh = k.ld(qkv, at);
            let q = k.half_to_f(qh);
            k.set(qv, q);
        });
        let q = k.get(qv);
        k.sst(qs, e, q);
    });
    let is_row = k.ult(t, bqc);
    k.if_(is_row, |k| {
        k.sst(mrow, t, neg);
        k.sst(lrow, t, zero_f);
    });
    let accs: Vec<_> = (0..bq).map(|_| k.var_f32(zero_f)).collect();
    k.barrier();
    let scale = k.f(1.0 / (hd as f32).sqrt());
    let bkc = k.u(bk);
    let tile_words = k.u(bk * half);
    // Stage one tile of K or V: `bk` rows of `hd` bf16 at `k0`.
    let stage = |k: &mut Kernel, src: Buf, k0: rspirv::spirv::Word| {
        k.for_(t, tile_words, wgc, |k, e| {
            let j = k.udiv(e, halfc);
            let w = k.umod(e, halfc);
            let kp = k.iadd(k0, j);
            let over = k.ult(cap_m1, kp);
            let kp = k.select_u(over, cap_m1, kp);
            let at = k.imul(kp, halfc);
            let at = k.iadd(kv_base, at);
            let at = k.iadd(at, w);
            let v = k.ld(src, at);
            let sa = k.imul(j, stc);
            let sa = k.iadd(sa, w);
            k.sst(kv, sa, v);
        });
    };
    k.for_(zero_u, kv_end, bkc, |k, k0| {
        stage(k, kc, k0);
        k.barrier();
        // Scores: invocation t computes `per` of the bq × bk.
        for x in 0..per {
            let xc = k.u(x * wg);
            let e = k.iadd(t, xc);
            let i = k.udiv(e, bkc);
            let j = k.umod(e, bkc);
            let qrow = k.imul(i, hdc);
            let krow = k.imul(j, stc);
            let dot = k.var_f32(zero_f);
            k.for_(zero_u, halfc, one_u, |k, w| {
                let kw_at = k.iadd(krow, w);
                let kw = k.sld(kv, kw_at);
                let two = k.u(2);
                let d0 = k.imul(w, two);
                let qa = k.iadd(qrow, d0);
                let q0 = k.sld(qs, qa);
                let qa1 = k.iadd(qa, one_u);
                let q1 = k.sld(qs, qa1);
                let lo = k.lo_f(kw);
                let hi = k.hi_f(kw);
                let a = k.get(dot);
                let a = k.fma(q0, lo, a);
                let a = k.fma(q1, hi, a);
                k.set(dot, a);
            });
            let dv = k.get(dot);
            let sc = k.fmul(dv, scale);
            // Valid: the key is at or before the query's position, the row in the block.
            let kp = k.iadd(k0, j);
            let qp = k.iadd(last, i);
            let after = k.ult(qp, kp);
            let row = k.iadd(r0, i);
            let in_m = k.ult(row, m);
            let not_after = k.b_not(after);
            let valid = k.land(not_after, in_m);
            let v = k.select_f(valid, sc, neg);
            k.sst(sp, e, v);
        }
        k.barrier();
        // Online softmax, one invocation per query row.
        k.if_(is_row, |k| {
            let base = k.imul(t, bkc);
            let mo = k.sld(mrow, t);
            let mx = k.var_f32(mo);
            k.for_(zero_u, bkc, one_u, |k, j| {
                let at = k.iadd(base, j);
                let v = k.sld(sp, at);
                let a = k.get(mx);
                let a = k.fmax(a, v);
                k.set(mx, a);
            });
            let mn = k.get(mx);
            let dlt = k.fsub(mo, mn);
            let c = k.exp(dlt);
            let sum = k.var_f32(zero_f);
            k.for_(zero_u, bkc, one_u, |k, j| {
                let at = k.iadd(base, j);
                let v = k.sld(sp, at);
                let dd = k.fsub(v, mn);
                let e = k.exp(dd);
                k.sst(sp, at, e);
                let a = k.get(sum);
                let a = k.fadd(a, e);
                k.set(sum, a);
            });
            let lo = k.sld(lrow, t);
            let sm = k.get(sum);
            let l = k.fma(lo, c, sm);
            k.sst(lrow, t, l);
            k.sst(mrow, t, mn);
            k.sst(corr, t, c);
        });
        k.barrier();
        stage(k, vc, k0);
        k.barrier();
        // Accumulate P·V for this invocation's dimension.
        let w = k.shr(t, one_u);
        let odd = k.and(t, one_u);
        let is_odd = k.ieq(odd, one_u);
        for (i, acc) in accs.iter().enumerate() {
            let ic = k.u(i as u32);
            let c = k.sld(corr, ic);
            let a0 = k.get(*acc);
            let a0 = k.fmul(a0, c);
            let av = k.var_f32(a0);
            let pbase = k.u(i as u32 * bk);
            k.for_(zero_u, bkc, one_u, |k, j| {
                let pa = k.iadd(pbase, j);
                let p = k.sld(sp, pa);
                let va = k.imul(j, stc);
                let va = k.iadd(va, w);
                let vw = k.sld(kv, va);
                let lo = k.lo_f(vw);
                let hi = k.hi_f(vw);
                let vf = k.select_f(is_odd, hi, lo);
                let a = k.get(av);
                let a = k.fma(p, vf, a);
                k.set(av, a);
            });
            let a = k.get(av);
            k.set(*acc, a);
        }
        // K/V and the scores are overwritten by the next tile.
        k.barrier();
    });
    // Out: bf16(o / l), then the gate.
    let out_w = k.u(s.out_width());
    for (i, acc) in accs.iter().enumerate() {
        let ic = k.u(i as u32);
        let row = k.iadd(r0, ic);
        let inside = k.ult(row, m);
        let a = k.get(*acc);
        k.if_(inside, |k| {
            let l = k.sld(lrow, ic);
            let o = k.fdiv(a, l);
            let o = k.round_half(o);
            let at = k.imul(row, widthc);
            let at = k.iadd(at, hq);
            let at = k.iadd(at, hdc);
            let at = k.iadd(at, t);
            let gh = k.ld(qkv, at);
            let gf = k.half_to_f(gh);
            let sgm = k.sigmoid(gf);
            let r = k.fmul(o, sgm);
            let b = k.f_to_half(r);
            let ob = k.imul(row, out_w);
            let hb = k.imul(h, hdc);
            let oat = k.iadd(ob, hb);
            let oat = k.iadd(oat, t);
            k.st(out, oat, b);
        });
    }
    done(format!("sdpa_flash_h{}kv{}d{}_q{bq}k{bk}", s.heads, s.kv_heads, hd), k, 5)
}

/// `h = bf16(g·σ(g)·u)` for every row of `[gate (n) | up (n)]`. Bindings
/// `state, gate_up, h`; groups `ceil(m · n / 256)`.
pub fn swiglu_rows(n: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(256, sg);
    let state = k.buffer(0, Elem::U32);
    let gu = k.buffer(1, Elem::U16);
    let h = k.buffer(2, Elem::U16);
    let m = rows(&mut k, state);
    let nn = k.u(n);
    let total = k.imul(m, nn);
    let i = k.global_id();
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let r = k.udiv(i, nn);
        let c = k.umod(i, nn);
        let two_n = k.u(2 * n);
        let base = k.imul(r, two_n);
        let gi = k.iadd(base, c);
        let ui = k.iadd(gi, nn);
        let gh = k.ld(gu, gi);
        let uh = k.ld(gu, ui);
        let g = k.half_to_f(gh);
        let u = k.half_to_f(uh);
        let s = k.sigmoid(g);
        let gs = k.fmul(g, s);
        let o = k.fmul(gs, u);
        let b = k.f_to_half(o);
        k.st(h, i, b);
    });
    done(format!("swiglu_rows_{n}"), k, 3)
}

/// Causal conv + SiLU over the rows, in order: one invocation per channel, the
/// channel's state in registers for the block. Bindings `state, proj (f32
/// [m][proj_width]), conv_state, conv_w`; groups `ceil(conv_dim / 256)`.
pub fn dn_conv_rows(s: DeltaShape, sg: u32) -> Emitted {
    let kk = s.conv;
    let mut k = Kernel::new(256, sg);
    let state = k.buffer(0, Elem::U32);
    let proj = k.buffer(1, Elem::Act);
    let st = k.buffer(2, Elem::Act);
    let w = k.buffer(3, Elem::U16);
    let m = rows(&mut k, state);
    let c = k.global_id();
    let ch = k.u(s.conv_dim());
    let inside = k.ult(c, ch);
    k.if_(inside, |k| {
        let kc = k.u(kk);
        let base = k.imul(c, kc);
        let mut ws = Vec::new();
        let mut regs = Vec::new();
        for j in 0..kk {
            let jc = k.u(j);
            let at = k.iadd(base, jc);
            let wh = k.ld(w, at);
            ws.push(k.half_to_f(wh));
            let v = k.ld(st, at);
            regs.push(k.var_f32(v));
        }
        let pw = k.u(s.proj_width());
        let zero = k.u(0);
        let one = k.u(1);
        k.for_(zero, m, one, |k, t| {
            let tr = k.imul(t, pw);
            let at = k.iadd(tr, c);
            let x = k.ld(proj, at);
            for j in 0..(kk - 1) as usize {
                let nxt = k.get(regs[j + 1]);
                k.set(regs[j], nxt);
            }
            k.set(regs[kk as usize - 1], x);
            let zero = k.f(0.0);
            let mut acc = zero;
            for j in 0..kk as usize {
                let v = k.get(regs[j]);
                acc = k.fma(v, ws[j], acc);
            }
            let sgm = k.sigmoid(acc);
            let y = k.fmul(acc, sgm);
            k.st(proj, at, y);
        });
        for j in 0..kk {
            let jc = k.u(j);
            let at = k.iadd(base, jc);
            let v = k.get(regs[j as usize]);
            k.st(st, at, v);
        }
    });
    done(format!("dn_conv_rows_{}x{kk}", s.conv_dim()), k, 4)
}

/// [`dn_conv_rows`] with the block's rows cut into `256 / cols` segments:
/// one invocation per (channel, segment), `cols` consecutive channels per
/// group. Each invocation first reads the `conv − 1` inputs before its
/// segment (rows of the block, or the conv state before the first row), the
/// group meets, then it walks its segment in order in place as
/// [`dn_conv_rows`]; the segment holding the last row writes the state back.
/// Same sums in the same order. Bindings as [`dn_conv_rows`]; groups
/// `conv_dim / cols`.
pub fn dn_conv_seg(s: DeltaShape, sg: u32, cols: u32) -> Emitted {
    let kk = s.conv;
    let wg = 256;
    assert!(wg % cols == 0 && s.conv_dim().is_multiple_of(cols), "conv.cols {cols}");
    let segs = wg / cols;
    let mut k = Kernel::new(wg, sg);
    let state = k.buffer(0, Elem::U32);
    let proj = k.buffer(1, Elem::Act);
    let st = k.buffer(2, Elem::Act);
    let w = k.buffer(3, Elem::U16);
    let m = rows(&mut k, state);
    let t = k.local_id();
    let colsc = k.u(cols);
    let lc = k.umod(t, colsc);
    let seg = k.udiv(t, colsc);
    let g = k.flat_group();
    let c = k.imul(g, colsc);
    let c = k.iadd(c, lc);
    let kc = k.u(kk);
    let base = k.imul(c, kc);
    let pw = k.u(s.proj_width());
    let zero = k.u(0);
    let one = k.u(1);
    // Rows per segment, and this segment's.
    let segc = k.u(segs);
    let sm1 = k.u(segs - 1);
    let len = k.iadd(m, sm1);
    let len = k.udiv(len, segc);
    let r0 = k.imul(seg, len);
    let r1 = k.iadd(r0, len);
    let past = k.ult(m, r1);
    let r1 = k.select_u(past, m, r1);
    let active = k.ult(r0, m);
    // The window before the segment: x[r0 − kk + j], from the block or the state.
    let mut ws = Vec::new();
    let mut regs = Vec::new();
    for j in 0..kk {
        let jc = k.u(j);
        let wa = k.iadd(base, jc);
        let wh = k.ld(w, wa);
        ws.push(k.half_to_f(wh));
        let back = k.u(kk - j);
        let after = k.ult(r0, back);
        let from_block = k.b_not(after);
        let zf = k.f(0.0);
        let v = k.var_f32(zf);
        // A segment past the block reads nothing (it has no row).
        k.if_(active, |k| {
            k.if_else(
            from_block,
            |k| {
                let r = k.isub(r0, back);
                let at = k.imul(r, pw);
                let at = k.iadd(at, c);
                let x = k.ld(proj, at);
                k.set(v, x);
            },
            |k| {
                // x[r0 − back] with r0 − back < 0: state entry kk + r0 − back.
                let at = k.iadd(base, kc);
                let at = k.iadd(at, r0);
                let at = k.isub(at, back);
                let x = k.ld(st, at);
                k.set(v, x);
            },
            );
        });
        let x = k.get(v);
        regs.push(k.var_f32(x));
    }
    // Every window is read before any segment overwrites its rows.
    k.barrier();
    k.for_(r0, r1, one, |k, t| {
        let tr = k.imul(t, pw);
        let at = k.iadd(tr, c);
        let x = k.ld(proj, at);
        for j in 0..(kk - 1) as usize {
            let nxt = k.get(regs[j + 1]);
            k.set(regs[j], nxt);
        }
        k.set(regs[kk as usize - 1], x);
        let zf = k.f(0.0);
        let mut acc = zf;
        for j in 0..kk as usize {
            let v = k.get(regs[j]);
            acc = k.fma(v, ws[j], acc);
        }
        let sgm = k.sigmoid(acc);
        let y = k.fmul(acc, sgm);
        k.st(proj, at, y);
    });
    // The segment holding the last row: its window is the new state.
    let last = k.isub(m, one);
    let ge = k.ult(last, r0);
    let ge = k.b_not(ge);
    let lt = k.ult(last, r1);
    let mine = k.land(ge, lt);
    let _ = zero;
    k.if_(mine, |k| {
        for j in 0..kk {
            let jc = k.u(j);
            let at = k.iadd(base, jc);
            let v = k.get(regs[j as usize]);
            k.st(st, at, v);
        }
    });
    done(format!("dn_conv_seg_{}x{kk}_c{cols}", s.conv_dim()), k, 4)
}

/// `weights.mix` bit 4: the DeltaNet's `a`·`b` columns of a block's rows, computed apart (`[m][nab]`, the int8 GEMM's padded
/// width), written over the fused projection's (`proj[row][a_at..a_at + 2·nv]`). Bindings `ab, proj` (the activations' format:
/// f32 words, or bf16 halves under `ACT_BF16`); groups `m`.
pub fn dn_ab_scatter(s: DeltaShape, nab: u32, sg: u32) -> Emitted {
    let width = 2 * s.v_heads;
    let wg = width.div_ceil(64) * 64;
    let el = if crate::spv::ACT_BF16 { Elem::U16 } else { Elem::U32 };
    let mut k = Kernel::new(wg, sg);
    let ab = k.buffer(0, el);
    let proj = k.buffer(1, el);
    let row = k.flat_group();
    let j = k.local_id();
    let wc = k.u(width);
    let inside = k.ult(j, wc);
    k.if_(inside, |k| {
        let nabc = k.u(nab);
        let src = k.imul(row, nabc);
        let src = k.iadd(src, j);
        let v = k.ld(ab, src);
        let pw = k.u(s.proj_width());
        let dst = k.imul(row, pw);
        let at = k.u(s.a_at());
        let dst = k.iadd(dst, at);
        let dst = k.iadd(dst, j);
        k.st(proj, dst, v);
    });
    done(format!("dn_ab_scatter_v{}_p{}_n{nab}", s.v_heads, s.proj_width()), k, 2)
}

/// L2 norms of the q and k heads and the gates, for every row: groups
/// `m · (2·k_heads + 1)`. Bindings `proj, a_log, dt_bias, gates ([m][β | decay])`.
pub fn dn_l2_gates_rows(s: DeltaShape, sg: u32) -> Emitted {
    let dk = s.k_dim;
    let per = 2 * s.k_heads + 1;
    let mut k = Kernel::new(dk, sg);
    let proj = k.buffer(0, Elem::Act);
    let a_log = k.buffer(1, Elem::F32);
    let dt_bias = k.buffer(2, Elem::F32);
    let gates = k.buffer(3, Elem::Act);
    let scratch = k.shared(k.subgroups() + 1, true);
    let gg = k.flat_group();
    let perc = k.u(per);
    let row = k.udiv(gg, perc);
    let g = k.umod(gg, perc);
    let pw = k.u(s.proj_width());
    let rbase = k.imul(row, pw);
    let lid = k.local_id();
    let heads = k.u(2 * s.k_heads);
    let is_head = k.ult(g, heads);
    k.if_else(
        is_head,
        |k| {
            let dkc = k.u(dk);
            let base = k.imul(g, dkc);
            let base = k.iadd(rbase, base);
            let at = k.iadd(base, lid);
            let x = k.ld(proj, at);
            let x2 = k.fmul(x, x);
            let ss = k.wg_reduce(x2, scratch, false);
            let e = k.f(1e-6);
            let mm = k.fadd(ss, e);
            let r = k.sqrt(mm);
            let one = k.f(1.0);
            let inv = k.fdiv(one, r);
            let y = k.fmul(x, inv);
            k.st(proj, at, y);
        },
        |k| {
            let nv = k.u(s.v_heads);
            let two_nv = k.u(2 * s.v_heads);
            let gbase = k.imul(row, two_nv);
            let step = k.u(dk);
            k.for_(lid, nv, step, |k, i| {
                let a_at = k.u(s.a_at());
                let b_at = k.u(s.b_at());
                let ai = k.iadd(a_at, i);
                let ai = k.iadd(rbase, ai);
                let bi = k.iadd(b_at, i);
                let bi = k.iadd(rbase, bi);
                let a = k.ld(proj, ai);
                let b = k.ld(proj, bi);
                let beta = k.sigmoid(b);
                let bias = k.ld(dt_bias, i);
                let xx = k.fadd(a, bias);
                let ex = k.exp(xx);
                let one = k.f(1.0);
                let l = k.fadd(one, ex);
                let sp = k.log(l);
                let twenty = k.f(20.0);
                let big = k.fgt(xx, twenty);
                let dt = k.select_f(big, xx, sp);
                let al = k.ld(a_log, i);
                let ea = k.exp(al);
                let prod = k.fmul(ea, dt);
                let neg = k.fneg(prod);
                // With the `bf16` feature the gates hold g = log(decay) (vLLM keeps g, not
                // the decay: near 1 a bf16 decay is off by 2⁻⁹, a bf16 g by 2⁻⁹·|g|).
                let decay = if crate::spv::ACT_BF16 { neg } else { k.exp(neg) };
                let gi = k.iadd(gbase, i);
                k.st(gates, gi, beta);
                let di = k.iadd(gi, nv);
                k.st(gates, di, decay);
            });
        },
    );
    done(format!("dn_l2_gates_rows_k{}v{}", s.k_heads, s.v_heads), k, 4)
}

/// The gated delta rule over the rows of the block, in order, the state of the
/// group's columns held in registers from the first row to the last: `cols`
/// columns of one head per group, `slices` invocations per column (the
/// [`super::kernels::dn_recurrence_sliced`] layout). Bindings `state, proj,
/// gates, rec_state, out (f32 [m][nv·dv])`; groups `v_heads · dv / cols`.
pub fn dn_recurrence_rows(s: DeltaShape, sg: u32, cols: u32, slices: u32) -> Emitted {
    let (dk, dv) = (s.k_dim, s.v_dim);
    assert!(dv.is_multiple_of(cols) && dk.is_multiple_of(slices), "cols {cols} / slices {slices} do not divide {dv} / {dk}");
    let nrows = dk / slices;
    assert!(nrows <= 32, "{nrows} state rows per invocation: raise slices");
    let wg = cols * slices;
    let mut k = Kernel::new(wg, sg);
    let st = k.buffer(0, Elem::U32);
    let proj = k.buffer(1, Elem::Act);
    let gates = k.buffer(2, Elem::Act);
    let state = k.buffer(3, Elem::State);
    let out = k.buffer(4, Elem::Act);
    let qs = k.shared(dk, true);
    let ks = k.shared(dk, true);
    let red = k.shared(wg, true);
    let deltas = k.shared(cols, true);
    let m = rows(&mut k, st);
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
    let pw = k.u(s.proj_width());
    let nv = k.u(s.v_heads);
    let two_nv = k.u(2 * s.v_heads);
    let value = k.u(s.value());
    let scale = k.f(1.0 / (dk as f32).sqrt());
    let step = k.u(wg);
    let rowsc = k.u(nrows);
    let kd0 = k.imul(sl, rowsc);
    let hs = k.u(dk * dv);
    let hbase = k.imul(h, hs);
    let row0 = k.imul(kd0, dvc);
    let base = k.iadd(hbase, row0);
    let base = k.iadd(base, j);
    let mut addrs = Vec::new();
    let mut regs = Vec::new();
    let mut kds = Vec::new();
    for r in 0..nrows {
        let off = k.u(r * dv);
        let at = k.iadd(base, off);
        let sv = k.ld(state, at);
        regs.push(k.var_f32(sv));
        addrs.push(at);
        let rr = k.u(r);
        kds.push(k.iadd(kd0, rr));
    }
    let rs = k.imul(sl, colsc);
    let ri = k.iadd(rs, jl);
    let zero_u = k.u(0);
    let one_u = k.u(1);
    let first = k.ieq(sl, zero_u);
    let v_at = k.u(2 * s.key());
    let hv = k.imul(h, dvc);
    k.for_(zero_u, m, one_u, |k, row| {
        let rbase = k.imul(row, pw);
        k.for_(t, dkc, step, |k, i| {
            let qb = k.imul(kh, dkc);
            let qa = k.iadd(qb, i);
            let qa = k.iadd(rbase, qa);
            let q = k.ld(proj, qa);
            let q = k.fmul(q, scale);
            k.sst(qs, i, q);
            let ka = k.iadd(qa, key);
            let kv = k.ld(proj, ka);
            k.sst(ks, i, kv);
        });
        k.barrier();
        let gb = k.imul(row, two_nv);
        let bi = k.iadd(gb, h);
        let beta = k.ld(gates, bi);
        let di = k.iadd(bi, nv);
        let decay = k.ld(gates, di);
        let decay = if crate::spv::ACT_BF16 { k.exp(decay) } else { decay };
        let zero = k.f(0.0);
        let mut acc = zero;
        let mut svals = Vec::new();
        for r in 0..nrows as usize {
            let sv = k.get(regs[r]);
            let sv = k.fmul(sv, decay);
            let kk = k.sld(ks, kds[r]);
            acc = k.fma(sv, kk, acc);
            svals.push(sv);
        }
        k.sst(red, ri, acc);
        k.barrier();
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
            let vi = k.iadd(rbase, vi);
            let v = k.ld(proj, vi);
            let diff = k.fsub(v, kv);
            let d = k.fmul(diff, beta);
            k.sst(deltas, jl, d);
        });
        k.barrier();
        let delta = k.sld(deltas, jl);
        let mut o = zero;
        for r in 0..nrows as usize {
            let kk = k.sld(ks, kds[r]);
            let sv = k.fma(kk, delta, svals[r]);
            k.set(regs[r], sv);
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
            let ob = k.imul(row, value);
            let oi = k.iadd(ob, hv);
            let oi = k.iadd(oi, j);
            k.st(out, oi, sum);
        });
        // q, k and the partials are overwritten by the next row.
        k.barrier();
    });
    for r in 0..nrows as usize {
        let v = k.get(regs[r]);
        k.st(state, addrs[r], v);
    }
    done(format!("dn_recurrence_rows_k{}v{}_c{cols}s{slices}", s.k_heads, s.v_heads), k, 5)
}

/// The gated delta rule over the rows of the block by chunks of 16 positions,
/// in the WY form (the CPU engine's `deltanet_chunk.rs`, in this engine's order:
/// the state decays before it is read). For a chunk from the state `S₀`, with
/// the decays `a_t`, the gates `β_t`, `γ_t = a_0⋯a_t`, `r_ts = a_{s+1}⋯a_t`:
///
/// ```text
/// A_ts = β_t·r_ts·(k_t·k_s)  (s < t)      T = (I + A)⁻¹ (forward substitution)
/// Δ    = T·diag(β)·V − T·diag(β·γ)·(K·S₀)
/// O    = diag(γ)·Q̃·S₀ + M·Δ               M_ts = r_ts·(q̃_t·k_s)  (s ≤ t), q̃ = q/√dk
/// S    = γ_15·S₀ + Σ_t r_15,t·k_t·Δ_tᵀ
/// ```
///
/// A group holds `cols` value columns of one head, `slices` invocations per
/// column on consecutive lanes (`dk / slices` state rows each, in registers for
/// the whole block); `K·S₀` and `Q̃·S₀` are reduced over the slices by a
/// clustered subgroup sum. Rows past the block get `β = 0`, `a = 1` and zero
/// inputs. Other sums than the sequential kernel: judged at the tokens.
/// Bindings as [`dn_recurrence_rows`]; groups `v_heads · dv / cols`.
pub fn dn_recurrence_chunk(s: DeltaShape, sg: u32, cols: u32, slices: u32) -> Emitted {
    const C: u32 = 16;
    let (dk, dv) = (s.k_dim, s.v_dim);
    assert!(dv.is_multiple_of(cols) && dk.is_multiple_of(slices) && sg.is_multiple_of(slices), "cols {cols} / slices {slices} / wave {sg}");
    let nrows = dk / slices;
    let wg = cols * slices;
    assert!(wg.is_multiple_of(sg) && wg >= C, "group of {wg}");
    let mut k = Kernel::new(wg, sg);
    let st = k.buffer(0, Elem::U32);
    let proj = k.buffer(1, Elem::F32);
    let gates = k.buffer(2, Elem::F32);
    let state = k.buffer(3, Elem::F32);
    let out = k.buffer(4, Elem::F32);
    let qs = k.shared(C * dk, true);
    let ks = k.shared(C * dk, true);
    let vs = k.shared(C * cols, true);
    let beta_s = k.shared(C, true);
    let dec_s = k.shared(C, true);
    let gam_s = k.shared(C, true);
    let kk_s = k.shared(C * C, true);
    let qk_s = k.shared(C * C, true);
    let a_s = k.shared(C * C, true);
    let m_s = k.shared(C * C, true);
    let t_s = k.shared(C * C, true);
    let m = rows(&mut k, st);
    let g = k.flat_group();
    let t = k.local_id();
    let blocks = k.u(dv / cols);
    let h = k.udiv(g, blocks);
    let cb = k.umod(g, blocks);
    let slc = k.u(slices);
    // Slices of a column on consecutive lanes.
    let jl = k.udiv(t, slc);
    let sl = k.umod(t, slc);
    let colsc = k.u(cols);
    let cb_base = k.imul(cb, colsc);
    let j = k.iadd(cb_base, jl);
    let ratio = k.u(s.v_heads / s.k_heads);
    let kh = k.udiv(h, ratio);
    let dkc = k.u(dk);
    let dvc = k.u(dv);
    let key = k.u(s.key());
    let pw = k.u(s.proj_width());
    let nv = k.u(s.v_heads);
    let two_nv = k.u(2 * s.v_heads);
    let value = k.u(s.value());
    let scale = k.f(1.0 / (dk as f32).sqrt());
    let wgc = k.u(wg);
    let cc = k.u(C);
    let zero_u = k.u(0);
    let zero = k.f(0.0);
    let one = k.f(1.0);
    let rowsc = k.u(nrows);
    let kd0 = k.imul(sl, rowsc);
    let hs = k.u(dk * dv);
    let hbase = k.imul(h, hs);
    let row0 = k.imul(kd0, dvc);
    let base = k.iadd(hbase, row0);
    let base = k.iadd(base, j);
    let mut addrs = Vec::new();
    let mut regs = Vec::new();
    for r in 0..nrows {
        let off = k.u(r * dv);
        let at = k.iadd(base, off);
        let sv = k.ld(state, at);
        regs.push(k.var_f32(sv));
        addrs.push(at);
    }
    let v_at = k.u(2 * s.key());
    let hv = k.imul(h, dvc);
    let first_slice = k.ieq(sl, zero_u);
    k.for_(zero_u, m, cc, |k, c0| {
        // 1. Stage the chunk: q̃, k (dk each), v (this group's columns), β, a.
        let qk_n = k.u(C * dk);
        k.for_(t, qk_n, wgc, |k, e| {
            let ti = k.udiv(e, dkc);
            let d = k.umod(e, dkc);
            let row = k.iadd(c0, ti);
            let inside = k.ult(row, m);
            let qv = k.var_f32(zero);
            let kv = k.var_f32(zero);
            k.if_(inside, |k| {
                let rb = k.imul(row, pw);
                let qb = k.imul(kh, dkc);
                let qa = k.iadd(rb, qb);
                let qa = k.iadd(qa, d);
                let q = k.ld(proj, qa);
                let q = k.fmul(q, scale);
                k.set(qv, q);
                let ka = k.iadd(qa, key);
                let kx = k.ld(proj, ka);
                k.set(kv, kx);
            });
            let q = k.get(qv);
            k.sst(qs, e, q);
            let kx = k.get(kv);
            k.sst(ks, e, kx);
        });
        let v_n = k.u(C * cols);
        k.for_(t, v_n, wgc, |k, e| {
            let ti = k.udiv(e, colsc);
            let c = k.umod(e, colsc);
            let row = k.iadd(c0, ti);
            let inside = k.ult(row, m);
            let vv = k.var_f32(zero);
            k.if_(inside, |k| {
                let rb = k.imul(row, pw);
                let va = k.iadd(rb, v_at);
                let va = k.iadd(va, hv);
                let va = k.iadd(va, cb_base);
                let va = k.iadd(va, c);
                let x = k.ld(proj, va);
                k.set(vv, x);
            });
            let x = k.get(vv);
            k.sst(vs, e, x);
        });
        let is_t = k.ult(t, cc);
        k.if_(is_t, |k| {
            let row = k.iadd(c0, t);
            let inside = k.ult(row, m);
            let bv = k.var_f32(zero);
            let av = k.var_f32(one);
            k.if_(inside, |k| {
                let gb = k.imul(row, two_nv);
                let bi = k.iadd(gb, h);
                let b = k.ld(gates, bi);
                k.set(bv, b);
                let di = k.iadd(bi, nv);
                let a = k.ld(gates, di);
                k.set(av, a);
            });
            let b = k.get(bv);
            k.sst(beta_s, t, b);
            let a = k.get(av);
            k.sst(dec_s, t, a);
        });
        k.barrier();
        // 2. K·Kᵀ and Q̃·Kᵀ (C × C), γ by one invocation.
        let cc2 = k.u(C * C);
        k.for_(t, cc2, wgc, |k, e| {
            let ti = k.udiv(e, cc);
            let si = k.umod(e, cc);
            let tb = k.imul(ti, dkc);
            let sb = k.imul(si, dkc);
            let one_u = k.u(1);
            let a1 = k.var_f32(zero);
            let a2 = k.var_f32(zero);
            k.for_(zero_u, dkc, one_u, |k, d| {
                let ka = k.iadd(sb, d);
                let kx = k.sld(ks, ka);
                let ta = k.iadd(tb, d);
                let kt = k.sld(ks, ta);
                let qt = k.sld(qs, ta);
                let x = k.get(a1);
                let x = k.fma(kt, kx, x);
                k.set(a1, x);
                let y = k.get(a2);
                let y = k.fma(qt, kx, y);
                k.set(a2, y);
            });
            let x = k.get(a1);
            k.sst(kk_s, e, x);
            let y = k.get(a2);
            k.sst(qk_s, e, y);
        });
        let t0 = k.ieq(t, zero_u);
        k.if_(t0, |k| {
            let mut gm = one;
            for u in 0..C {
                let uc = k.u(u);
                let a = k.sld(dec_s, uc);
                gm = k.fmul(gm, a);
                k.sst(gam_s, uc, gm);
            }
        });
        k.barrier();
        // 3. A and M, with r_ts = a_{s+1}⋯a_t as a product.
        k.for_(t, cc2, wgc, |k, e| {
            let ti = k.udiv(e, cc);
            let si = k.umod(e, cc);
            let one_u = k.u(1);
            let rv = k.var_f32(one);
            let s1 = k.iadd(si, one_u);
            let t1 = k.iadd(ti, one_u);
            k.for_(s1, t1, one_u, |k, u| {
                let a = k.sld(dec_s, u);
                let x = k.get(rv);
                let x = k.fmul(x, a);
                k.set(rv, x);
            });
            let r = k.get(rv);
            let lower = k.ult(si, ti);
            let s_le_t = k.ult(si, t1);
            let b = k.sld(beta_s, ti);
            let kk = k.sld(kk_s, e);
            let av = k.fmul(b, r);
            let av = k.fmul(av, kk);
            let av = k.select_f(lower, av, zero);
            k.sst(a_s, e, av);
            let qk = k.sld(qk_s, e);
            let mv = k.fmul(r, qk);
            let mv = k.select_f(s_le_t, mv, zero);
            k.sst(m_s, e, mv);
        });
        k.barrier();
        // 4. T = (I + A)⁻¹, one invocation per column, rows in order.
        k.if_(is_t, |k| {
            for ti in 0..C {
                let mut acc = zero;
                let tic = k.u(ti);
                let diag = k.ieq(t, tic);
                let e0 = k.select_f(diag, one, zero);
                for jj in 0..ti {
                    let ai = k.u(ti * C + jj);
                    let a = k.sld(a_s, ai);
                    let tj = k.u(jj * C);
                    let tj = k.iadd(tj, t);
                    let tv = k.sld(t_s, tj);
                    acc = k.fma(a, tv, acc);
                }
                let v = k.fsub(e0, acc);
                let at = k.u(ti * C);
                let at = k.iadd(at, t);
                k.sst(t_s, at, v);
            }
        });
        k.barrier();
        // 5. K·S₀ and Q̃·S₀ for this column, reduced over the slices.
        let mut ks0 = Vec::new();
        let mut qs0 = Vec::new();
        for ti in 0..C {
            let rb = k.u(ti * dk);
            let rb = k.iadd(rb, kd0);
            let mut pk = zero;
            let mut pq = zero;
            for (r, reg) in regs.iter().enumerate() {
                let rc = k.u(r as u32);
                let at = k.iadd(rb, rc);
                let kx = k.sld(ks, at);
                let qx = k.sld(qs, at);
                let sv = k.get(*reg);
                pk = k.fma(kx, sv, pk);
                pq = k.fma(qx, sv, pq);
            }
            ks0.push(k.sg_fadd_clustered(pk, slices));
            qs0.push(k.sg_fadd_clustered(pq, slices));
        }
        // 6. Δ_t = Σ_s T_ts·β_s·(v_s − γ_s·(K·S₀)_s).
        let mut us = Vec::new();
        for si in 0..C {
            let sc = k.u(si);
            let b = k.sld(beta_s, sc);
            let gm = k.sld(gam_s, sc);
            let va = k.u(si * cols);
            let va = k.iadd(va, jl);
            let v = k.sld(vs, va);
            let gk = k.fmul(gm, ks0[si as usize]);
            let d = k.fsub(v, gk);
            us.push(k.fmul(b, d));
        }
        let mut deltas = Vec::new();
        for ti in 0..C {
            let mut acc = zero;
            for si in 0..=ti {
                let ta = k.u(ti * C + si);
                let tv = k.sld(t_s, ta);
                acc = k.fma(tv, us[si as usize], acc);
            }
            deltas.push(acc);
        }
        // 7. O_t = γ_t·(Q̃·S₀)_t + Σ_{s≤t} M_ts·Δ_s, written by slice 0.
        for ti in 0..C {
            let tc = k.u(ti);
            let gm = k.sld(gam_s, tc);
            let mut o = k.fmul(gm, qs0[ti as usize]);
            for si in 0..=ti {
                let ma = k.u(ti * C + si);
                let mv = k.sld(m_s, ma);
                o = k.fma(mv, deltas[si as usize], o);
            }
            let row = k.iadd(c0, tc);
            let inside = k.ult(row, m);
            let write = k.land(inside, first_slice);
            k.if_(write, |k| {
                let ob = k.imul(row, value);
                let oi = k.iadd(ob, hv);
                let oi = k.iadd(oi, j);
                k.st(out, oi, o);
            });
        }
        // 8. S = γ_15·S + Σ_t r_15,t·k_t·Δ_t.
        let last = k.u(C - 1);
        let g15 = k.sld(gam_s, last);
        // r_15,t = γ_15 / γ_t would divide; the product of the decays after t.
        let mut rl = Vec::with_capacity(C as usize);
        let mut acc_r = one;
        let mut rev = Vec::new();
        for ti in (0..C).rev() {
            rev.push(acc_r);
            let tc = k.u(ti);
            let a = k.sld(dec_s, tc);
            acc_r = k.fmul(acc_r, a);
        }
        for ti in 0..C {
            rl.push(rev[(C - 1 - ti) as usize]);
        }
        for (r, reg) in regs.iter().enumerate() {
            let sv = k.get(*reg);
            let mut acc = k.fmul(g15, sv);
            for ti in 0..C {
                let ka = k.u(ti * dk + r as u32);
                let ka = k.iadd(ka, kd0);
                let kx = k.sld(ks, ka);
                let w = k.fmul(rl[ti as usize], kx);
                acc = k.fma(w, deltas[ti as usize], acc);
            }
            k.set(*reg, acc);
        }
        // The shared tiles are overwritten by the next chunk.
        k.barrier();
    });
    for (r, reg) in regs.iter().enumerate() {
        let v = k.get(*reg);
        k.st(state, addrs[r], v);
    }
    done(format!("dn_recurrence_chunk_k{}v{}_c{cols}s{slices}", s.k_heads, s.v_heads), k, 5)
}

/// The gated delta rule over the rows of the block without a barrier: the
/// `slices` invocations of a column on consecutive lanes, each with
/// `dk / slices` state rows in registers, reading its own rows of `q` and `k`
/// from memory; `kv` and `o` reduced over the slices by clustered subgroup
/// sums, `δ` computed by every slice of the column, `o` written by slice 0.
/// `vec`: the slice's rows of `q` and `k` read four floats at a time (`proj`
/// bound a second time as `uvec4`), same sums in the same order.
/// `pair`: `o` of a row reduced with `kv` of the next one (both read the state
/// the row left), so a row's path holds one clustered sum instead of two;
/// same sums in the same order.
/// Bindings as [`dn_recurrence_rows`]; groups `v_heads · dv / cols`.
pub fn dn_recurrence_cl(s: DeltaShape, sg: u32, cols: u32, slices: u32, vec: bool, pair: bool) -> Emitted {
    let (dk, dv) = (s.k_dim, s.v_dim);
    assert!(dv.is_multiple_of(cols) && dk.is_multiple_of(slices) && sg.is_multiple_of(slices), "cols {cols} / slices {slices} / wave {sg}");
    let nrows = dk / slices;
    let wg = cols * slices;
    assert!(wg.is_multiple_of(sg), "group of {wg}");
    let mut k = Kernel::new(wg, sg);
    let st = k.buffer(0, Elem::U32);
    let proj = k.buffer(1, Elem::Act);
    let gates = k.buffer(2, Elem::Act);
    let state = k.buffer(3, Elem::State);
    let out = k.buffer(4, Elem::Act);
    // `proj` again, four floats per element (aligned: the row width, the key
    // offset and each slice's first row are multiples of 4).
    // Floats per `uvec4`: 4 f32, or 8 bf16 with the `bf16` feature.
    let per4: u32 = if crate::spv::ACT_BF16 { 8 } else { 4 };
    let vec = vec && nrows.is_multiple_of(per4) && s.proj_width().is_multiple_of(per4) && s.key().is_multiple_of(per4) && dk.is_multiple_of(per4);
    let proj4 = if vec { Some(k.buffer(1, Elem::UVec4)) } else { None };
    let m = rows(&mut k, st);
    let pos0 = pos(&mut k, st);
    let g = k.flat_group();
    let t = k.local_id();
    let blocks = k.u(dv / cols);
    let h = k.udiv(g, blocks);
    let cb = k.umod(g, blocks);
    let slc = k.u(slices);
    let jl = k.udiv(t, slc);
    let sl = k.umod(t, slc);
    let colsc = k.u(cols);
    let cb_base = k.imul(cb, colsc);
    let j = k.iadd(cb_base, jl);
    let ratio = k.u(s.v_heads / s.k_heads);
    let kh = k.udiv(h, ratio);
    let dkc = k.u(dk);
    let dvc = k.u(dv);
    let key = k.u(s.key());
    let pw = k.u(s.proj_width());
    let nv = k.u(s.v_heads);
    let two_nv = k.u(2 * s.v_heads);
    let value = k.u(s.value());
    let scale = k.f(1.0 / (dk as f32).sqrt());
    let zero_u = k.u(0);
    let one_u = k.u(1);
    let zero = k.f(0.0);
    let rowsc = k.u(nrows);
    let kd0 = k.imul(sl, rowsc);
    let hs = k.u(dk * dv);
    let hbase = k.imul(h, hs);
    let row0 = k.imul(kd0, dvc);
    let base = k.iadd(hbase, row0);
    let base = k.iadd(base, j);
    let mut addrs = Vec::new();
    let mut regs = Vec::new();
    for r in 0..nrows {
        let off = k.u(r * dv);
        let at = k.iadd(base, off);
        let sv = k.ld(state, at);
        regs.push(k.var_f32(sv));
        addrs.push(at);
    }
    let v_at = k.u(2 * s.key());
    let hv = k.imul(h, dvc);
    let first_slice = k.ieq(sl, zero_u);
    let qoff = k.imul(kh, dkc);
    let qoff = k.iadd(qoff, kd0);
    // The inputs of a row: its k and q rows (this invocation's slice), v of the
    // column, β and the decay. Those of the next row are loaded while the
    // current one is reduced (the loop carries them).
    let last_row = k.isub(m, one_u);
    let load = |k: &mut Kernel, row: rspirv::spirv::Word| -> (Vec<rspirv::spirv::Word>, Vec<rspirv::spirv::Word>, rspirv::spirv::Word, rspirv::spirv::Word, rspirv::spirv::Word) {
        let rb = k.imul(row, pw);
        let qa = k.iadd(rb, qoff);
        let ka = k.iadd(qa, key);
        let mut kx = Vec::with_capacity(nrows as usize);
        let mut qx = Vec::with_capacity(nrows as usize);
        if let Some(p4) = proj4 {
            let sh = k.u(per4.trailing_zeros());
            let ka4 = k.shr(ka, sh);
            let qa4 = k.shr(qa, sh);
            // The floats of one `uvec4`, in order.
            let unpack = |k: &mut Kernel, v: rspirv::spirv::Word| -> Vec<rspirv::spirv::Word> {
                let mut f = Vec::with_capacity(per4 as usize);
                for e in 0..4 {
                    let u = k.comp(v, e);
                    if crate::spv::ACT_BF16 {
                        f.push(k.lo_f(u));
                        f.push(k.hi_f(u));
                    } else {
                        f.push(k.bits_to_f(u));
                    }
                }
                f
            };
            for c in 0..nrows / per4 {
                let cc = k.u(c);
                let at = k.iadd(ka4, cc);
                let v = k.ld(p4, at);
                kx.extend(unpack(k, v));
                let at = k.iadd(qa4, cc);
                let v = k.ld(p4, at);
                for q in unpack(k, v) {
                    qx.push(k.fmul(q, scale));
                }
            }
        } else {
            for r in 0..nrows {
                let rc = k.u(r);
                let at = k.iadd(ka, rc);
                kx.push(k.ld(proj, at));
                let at = k.iadd(qa, rc);
                let q = k.ld(proj, at);
                qx.push(k.fmul(q, scale));
            }
        }
        let vi = k.iadd(rb, v_at);
        let vi = k.iadd(vi, hv);
        let vi = k.iadd(vi, j);
        let v = k.ld(proj, vi);
        let gb = k.imul(row, two_nv);
        let bi = k.iadd(gb, h);
        let beta = k.ld(gates, bi);
        let di = k.iadd(bi, nv);
        let decay = k.ld(gates, di);
        let decay = if crate::spv::ACT_BF16 { k.exp(decay) } else { decay };
        (kx, qx, v, beta, decay)
    };
    let (k0, q0, v0, b0, d0) = load(&mut k, zero_u);
    let kvar: Vec<_> = k0.iter().map(|&x| k.var_f32(x)).collect();
    let qvar: Vec<_> = q0.iter().map(|&x| k.var_f32(x)).collect();
    let vvar = k.var_f32(v0);
    let bvar = k.var_f32(b0);
    let dvar = k.var_f32(d0);
    // `pair`: the scaled q of the previous row, its `o` still to reduce.
    let qprev: Vec<_> = q0.iter().map(|&x| k.var_f32(x)).collect();
    k.for_(zero_u, m, one_u, |k, row| {
        let kx: Vec<_> = kvar.iter().map(|&v| k.get(v)).collect();
        let qx: Vec<_> = qvar.iter().map(|&v| k.get(v)).collect();
        let v = k.get(vvar);
        let beta = k.get(bvar);
        let decay = k.get(dvar);
        // Next row's inputs (the last row reloads itself).
        let nxt = k.iadd(row, one_u);
        let past = k.ult(last_row, nxt);
        let nxt = k.select_u(past, last_row, nxt);
        let (nk, nq, nvv, nb, nd) = load(k, nxt);
        let mut sv = Vec::with_capacity(nrows as usize);
        let mut acc = zero;
        let mut acc_o = zero;
        for r in 0..nrows as usize {
            let x0 = k.get(regs[r]);
            if pair {
                let qp = k.get(qprev[r]);
                acc_o = k.fma(x0, qp, acc_o);
            }
            let x = k.fmul(x0, decay);
            acc = k.fma(x, kx[r], acc);
            sv.push(x);
        }
        let kv = k.sg_fadd_clustered(acc, slices);
        if pair {
            // `o` of the previous row, from the state it left.
            let o = k.sg_fadd_clustered(acc_o, slices);
            let started = k.ult(zero_u, row);
            let write = k.land(first_slice, started);
            k.if_(write, |k| {
                let prev = k.isub(row, one_u);
                let ob = k.imul(prev, value);
                let oi = k.iadd(ob, hv);
                let oi = k.iadd(oi, j);
                k.st(out, oi, o);
            });
        }
        let diff = k.fsub(v, kv);
        let delta = k.fmul(diff, beta);
        let mut o = zero;
        for r in 0..nrows as usize {
            let nsv = k.fma(kx[r], delta, sv[r]);
            k.set(regs[r], nsv);
            if !pair {
                o = k.fma(nsv, qx[r], o);
            }
        }
        // A state stored in 16 bits is rounded to them after a row whose position ends a chunk of
        // [`crate::vk::dntc::C`] rows (counted from position 0), as when a call ends there: a prompt fed in calls cut on
        // those positions gives the bits of one call (the tensor-core recurrence's state continues from its 16 bits at
        // each chunk). An f32 one is the registers' wherever a call ends: never rounded.
        if !crate::spv::state_f32() {
            let p1 = k.iadd(pos0, row);
            let p1 = k.iadd(p1, one_u);
            let cc = k.u(crate::vk::dntc::C);
            let r = k.umod(p1, cc);
            let at_chunk = k.ieq(r, zero_u);
            k.if_(at_chunk, |k| {
                for reg in &regs {
                    let x = k.get(*reg);
                    let x = k.round_half(x);
                    k.set(*reg, x);
                }
            });
        }
        if pair {
            for (var, &q) in qprev.iter().zip(qx.iter()) {
                k.set(*var, q);
            }
        } else {
            let o = k.sg_fadd_clustered(o, slices);
            k.if_(first_slice, |k| {
                let ob = k.imul(row, value);
                let oi = k.iadd(ob, hv);
                let oi = k.iadd(oi, j);
                k.st(out, oi, o);
            });
        }
        for (var, x) in kvar.iter().zip(nk) {
            k.set(*var, x);
        }
        for (var, x) in qvar.iter().zip(nq) {
            k.set(*var, x);
        }
        k.set(vvar, nvv);
        k.set(bvar, nb);
        k.set(dvar, nd);
    });
    if pair {
        // `o` of the last row.
        let mut o = zero;
        for r in 0..nrows as usize {
            let x = k.get(regs[r]);
            let q = k.get(qprev[r]);
            o = k.fma(x, q, o);
        }
        let o = k.sg_fadd_clustered(o, slices);
        k.if_(first_slice, |k| {
            let ob = k.imul(last_row, value);
            let oi = k.iadd(ob, hv);
            let oi = k.iadd(oi, j);
            k.st(out, oi, o);
        });
    }
    for (r, reg) in regs.iter().enumerate() {
        let v = k.get(*reg);
        k.st(state, addrs[r], v);
    }
    done(format!("dn_recurrence_cl_k{}v{}_c{cols}s{slices}{}{}", s.k_heads, s.v_heads, if vec { "_v4" } else { "" }, if pair { "_pair" } else { "" }), k, 5)
}

/// [`dn_recurrence_cl`] with its inputs staged `c` rows at a time: the group
/// loads the rows of `q` and `k` of its key head, `v` of its columns, β and the
/// decay of the next `c` rows into registers (`uvec4` reads, every invocation
/// a share) while it runs the current `c` rows from workgroup memory, so the
/// latency of global memory is paid once per `c` rows instead of once per row.
/// Same sums in the same order as [`dn_recurrence_cl`].
/// Bindings as [`dn_recurrence_rows`]; groups `v_heads · dv / cols`.
pub fn dn_recurrence_st(s: DeltaShape, sg: u32, cols: u32, slices: u32, c: u32) -> Emitted {
    let (dk, dv) = (s.k_dim, s.v_dim);
    assert!(dv.is_multiple_of(cols) && dk.is_multiple_of(slices) && sg.is_multiple_of(slices), "cols {cols} / slices {slices} / wave {sg}");
    let nrows = dk / slices;
    let wg = cols * slices;
    assert!(wg.is_multiple_of(sg), "group of {wg}");
    let q4 = dk / 4;
    assert!(
        nrows.is_multiple_of(4) && s.proj_width().is_multiple_of(4) && s.key().is_multiple_of(4) && (c * q4).is_multiple_of(wg) && 2 * c <= wg,
        "staging {c} rows with a group of {wg}"
    );
    let mut k = Kernel::new(wg, sg);
    let st = k.buffer(0, Elem::U32);
    let proj = k.buffer(1, Elem::F32);
    let proj4 = k.buffer(1, Elem::UVec4);
    let gates = k.buffer(2, Elem::F32);
    let state = k.buffer(3, Elem::F32);
    let out = k.buffer(4, Elem::F32);
    let sq = k.shared_vec4(c * q4);
    let sk = k.shared_vec4(c * q4);
    let svs = k.shared(c * cols, true);
    let sbd = k.shared(2 * c, true);
    let m = rows(&mut k, st);
    let g = k.flat_group();
    let t = k.local_id();
    let blocks = k.u(dv / cols);
    let h = k.udiv(g, blocks);
    let cb = k.umod(g, blocks);
    let slc = k.u(slices);
    let jl = k.udiv(t, slc);
    let sl = k.umod(t, slc);
    let colsc = k.u(cols);
    let cb_base = k.imul(cb, colsc);
    let j = k.iadd(cb_base, jl);
    let ratio = k.u(s.v_heads / s.k_heads);
    let kh = k.udiv(h, ratio);
    let dvc = k.u(dv);
    let pw = k.u(s.proj_width());
    let pw4 = k.u(s.proj_width() / 4);
    let nv = k.u(s.v_heads);
    let two_nv = k.u(2 * s.v_heads);
    let value = k.u(s.value());
    let scale = k.f(1.0 / (dk as f32).sqrt());
    let zero_u = k.u(0);
    let one_u = k.u(1);
    let zero = k.f(0.0);
    let rowsc = k.u(nrows);
    let kd0 = k.imul(sl, rowsc);
    let hs = k.u(dk * dv);
    let hbase = k.imul(h, hs);
    let row0 = k.imul(kd0, dvc);
    let base = k.iadd(hbase, row0);
    let base = k.iadd(base, j);
    let mut addrs = Vec::new();
    let mut regs = Vec::new();
    for r in 0..nrows {
        let off = k.u(r * dv);
        let at = k.iadd(base, off);
        let sv = k.ld(state, at);
        regs.push(k.var_f32(sv));
        addrs.push(at);
    }
    let hv = k.imul(h, dvc);
    let first_slice = k.ieq(sl, zero_u);
    let last_row = k.isub(m, one_u);
    let cc = k.u(c);
    // This invocation's share of a stage: cells `t + i·wg` of the q and k
    // tiles (`c` rows × `dk/4` cells), entries `t + i·wg` of the v tile (`c`
    // rows × `cols`), and β (t < c) or the decay (c ≤ t < 2c).
    let q4c = k.u(q4);
    let qk_off = k.imul(kh, q4c);
    let key4 = k.u(s.key() / 4);
    let n_qk = c * q4 / wg;
    let n_v = (c * cols).div_ceil(wg);
    let v_at = k.u(2 * s.key());
    let v_base = k.iadd(v_at, hv);
    let v_base = k.iadd(v_base, cb_base);
    let row_of = |k: &mut Kernel, c0: rspirv::spirv::Word, tt: rspirv::spirv::Word| {
        let r = k.iadd(c0, tt);
        let past = k.ult(last_row, r);
        k.select_u(past, last_row, r)
    };
    let is_decay = k.ult(t, cc);
    let is_decay = k.b_not(is_decay);
    let bd_t = {
        let tm = k.isub(t, cc);
        k.select_u(is_decay, tm, t)
    };
    let bd_t = {
        let lim = k.isub(cc, one_u);
        let past = k.ult(lim, bd_t);
        k.select_u(past, lim, bd_t)
    };
    let fetch = |k: &mut Kernel, c0: rspirv::spirv::Word| -> Vec<rspirv::spirv::Word> {
        let mut vals = Vec::new();
        for i in 0..n_qk {
            let ic = k.u(i * wg);
            let idx = k.iadd(t, ic);
            let tt = k.udiv(idx, q4c);
            let cell = k.umod(idx, q4c);
            let r = row_of(k, c0, tt);
            let ra = k.imul(r, pw4);
            let ra = k.iadd(ra, qk_off);
            let qa = k.iadd(ra, cell);
            vals.push(k.ld(proj4, qa));
            let ka = k.iadd(qa, key4);
            vals.push(k.ld(proj4, ka));
        }
        for i in 0..n_v {
            let ic = k.u(i * wg);
            let idx = k.iadd(t, ic);
            let lim = k.u(c * cols - 1);
            let past = k.ult(lim, idx);
            let idx = k.select_u(past, lim, idx);
            let tt = k.udiv(idx, colsc);
            let jj = k.umod(idx, colsc);
            let r = row_of(k, c0, tt);
            let ra = k.imul(r, pw);
            let va = k.iadd(ra, v_base);
            let va = k.iadd(va, jj);
            vals.push(k.ld(proj, va));
        }
        let r = row_of(k, c0, bd_t);
        let gb = k.imul(r, two_nv);
        let gi = k.iadd(gb, h);
        let off = k.select_u(is_decay, nv, zero_u);
        let gi = k.iadd(gi, off);
        vals.push(k.ld(gates, gi));
        vals
    };
    let first = fetch(&mut k, zero_u);
    let mut vars = Vec::new();
    let mut is_vec = Vec::new();
    for (n, v) in first.iter().enumerate() {
        let vec = n < 2 * n_qk as usize;
        vars.push(if vec { k.var_uvec4(*v) } else { k.var_f32(*v) });
        is_vec.push(vec);
    }
    let two_c = k.u(2 * c);
    let in_bd = k.ult(t, two_c);
    let two = k.u(2);
    let kd4 = k.shr(kd0, two);
    k.for_(zero_u, m, cc, |k, c0| {
        // The previous stage is read by everyone before it is overwritten.
        k.barrier();
        let mut n = 0usize;
        for i in 0..n_qk {
            let ic = k.u(i * wg);
            let idx = k.iadd(t, ic);
            let qv = k.get(vars[n]);
            let mut sc = Vec::with_capacity(4);
            for e in 0..4 {
                let u = k.comp(qv, e);
                let f = k.bits_to_f(u);
                let f = k.fmul(f, scale);
                sc.push(k.f_to_bits(f));
            }
            let qs = k.uvec4([sc[0], sc[1], sc[2], sc[3]]);
            k.sst(sq, idx, qs);
            let kv = k.get(vars[n + 1]);
            k.sst(sk, idx, kv);
            n += 2;
        }
        for i in 0..n_v {
            let ic = k.u(i * wg);
            let idx = k.iadd(t, ic);
            let lim = k.u(c * cols);
            let inside = k.ult(idx, lim);
            let v = k.get(vars[n]);
            k.if_(inside, |k| k.sst(svs, idx, v));
            n += 1;
        }
        let bd = k.get(vars[n]);
        k.if_(in_bd, |k| k.sst(sbd, t, bd));
        k.barrier();
        // The next stage's inputs, in flight while this one runs.
        let nxt = k.iadd(c0, cc);
        let next = fetch(k, nxt);
        for (var, v) in vars.iter().zip(next) {
            k.set(*var, v);
        }
        let left = k.isub(m, c0);
        let short = k.ult(left, cc);
        let count = k.select_u(short, left, cc);
        k.for_(zero_u, count, one_u, |k, tt| {
            let rb = k.imul(tt, q4c);
            let cell0 = k.iadd(rb, kd4);
            let mut kx = Vec::with_capacity(nrows as usize);
            let mut qx = Vec::with_capacity(nrows as usize);
            for c4 in 0..nrows / 4 {
                let o = k.u(c4);
                let at = k.iadd(cell0, o);
                let kv = k.sld(sk, at);
                let qv = k.sld(sq, at);
                for e in 0..4 {
                    let u = k.comp(kv, e);
                    kx.push(k.bits_to_f(u));
                    let u = k.comp(qv, e);
                    qx.push(k.bits_to_f(u));
                }
            }
            let vi = k.imul(tt, colsc);
            let vi = k.iadd(vi, jl);
            let v = k.sld(svs, vi);
            let beta = k.sld(sbd, tt);
            let di = k.iadd(tt, cc);
            let decay = k.sld(sbd, di);
            let mut sv = Vec::with_capacity(nrows as usize);
            let mut acc = zero;
            for r in 0..nrows as usize {
                let x = k.get(regs[r]);
                let x = k.fmul(x, decay);
                acc = k.fma(x, kx[r], acc);
                sv.push(x);
            }
            let kvs = k.sg_fadd_clustered(acc, slices);
            let diff = k.fsub(v, kvs);
            let delta = k.fmul(diff, beta);
            let mut o = zero;
            for r in 0..nrows as usize {
                let nsv = k.fma(kx[r], delta, sv[r]);
                k.set(regs[r], nsv);
                o = k.fma(nsv, qx[r], o);
            }
            let o = k.sg_fadd_clustered(o, slices);
            k.if_(first_slice, |k| {
                let row = k.iadd(c0, tt);
                let ob = k.imul(row, value);
                let oi = k.iadd(ob, hv);
                let oi = k.iadd(oi, j);
                k.st(out, oi, o);
            });
        });
    });
    for (r, reg) in regs.iter().enumerate() {
        let v = k.get(*reg);
        k.st(state, addrs[r], v);
    }
    done(format!("dn_recurrence_st_k{}v{}_c{cols}s{slices}_r{c}", s.k_heads, s.v_heads), k, 5)
}

/// Floats of one (chunk, value head) in the scratch of the two-pass chunked
/// recurrence: `W1 = T·diag(β)`, `W2 = T·diag(β·γ)`, `M` (16 × 16 each), `γ`
/// and `r_15,t` (16 each).
pub const CHUNK_PREP: u32 = 3 * 256 + 2 * 16;

/// First pass of the two-pass chunked recurrence: one group per (chunk of 16
/// rows, value head), one invocation per (t, s): `k_t·k_s`, `q̃_t·k_s`, `r_ts`,
/// `A`, `M`, then `T = (I + A)⁻¹` by 16 invocations (rows in order), written as
/// `W1`, `W2`, `M`, `γ`, `r_15,·` (see [`dn_recurrence_chunk`]). Bindings
/// `state, proj, gates, prep (f32)`; groups `ceil(m / 16) · v_heads`.
pub fn dn_chunk_prep(s: DeltaShape, sg: u32) -> Emitted {
    const C: u32 = 16;
    let dk = s.k_dim;
    let wg = C * C;
    let mut k = Kernel::new(wg, sg);
    let st = k.buffer(0, Elem::U32);
    let proj = k.buffer(1, Elem::F32);
    let gates = k.buffer(2, Elem::F32);
    let prep = k.buffer(3, Elem::F32);
    let qs = k.shared(C * dk, true);
    let ks = k.shared(C * dk, true);
    let beta_s = k.shared(C, true);
    let dec_s = k.shared(C, true);
    let a_s = k.shared(C * C, true);
    let t_s = k.shared(C * C, true);
    let m = rows(&mut k, st);
    let gg = k.flat_group();
    let nvc = k.u(s.v_heads);
    let h = k.umod(gg, nvc);
    let ch = k.udiv(gg, nvc);
    let cc = k.u(C);
    let c0 = k.imul(ch, cc);
    let t = k.local_id();
    let ratio = k.u(s.v_heads / s.k_heads);
    let kh = k.udiv(h, ratio);
    let dkc = k.u(dk);
    let key = k.u(s.key());
    let pw = k.u(s.proj_width());
    let two_nv = k.u(2 * s.v_heads);
    let scale = k.f(1.0 / (dk as f32).sqrt());
    let wgc = k.u(wg);
    let zero_u = k.u(0);
    let one_u = k.u(1);
    let zero = k.f(0.0);
    let one = k.f(1.0);
    let qk_n = k.u(C * dk);
    k.for_(t, qk_n, wgc, |k, e| {
        let ti = k.udiv(e, dkc);
        let d = k.umod(e, dkc);
        let row = k.iadd(c0, ti);
        let inside = k.ult(row, m);
        let qv = k.var_f32(zero);
        let kv = k.var_f32(zero);
        k.if_(inside, |k| {
            let rb = k.imul(row, pw);
            let qb = k.imul(kh, dkc);
            let qa = k.iadd(rb, qb);
            let qa = k.iadd(qa, d);
            let q = k.ld(proj, qa);
            let q = k.fmul(q, scale);
            k.set(qv, q);
            let ka = k.iadd(qa, key);
            let kx = k.ld(proj, ka);
            k.set(kv, kx);
        });
        let q = k.get(qv);
        k.sst(qs, e, q);
        let kx = k.get(kv);
        k.sst(ks, e, kx);
    });
    let is_t = k.ult(t, cc);
    k.if_(is_t, |k| {
        let row = k.iadd(c0, t);
        let inside = k.ult(row, m);
        let bv = k.var_f32(zero);
        let av = k.var_f32(one);
        k.if_(inside, |k| {
            let gb = k.imul(row, two_nv);
            let bi = k.iadd(gb, h);
            let b = k.ld(gates, bi);
            k.set(bv, b);
            let nv = k.u(s.v_heads);
            let di = k.iadd(bi, nv);
            let a = k.ld(gates, di);
            k.set(av, a);
        });
        let b = k.get(bv);
        k.sst(beta_s, t, b);
        let a = k.get(av);
        k.sst(dec_s, t, a);
    });
    k.barrier();
    // One (t, s) per invocation.
    let ti = k.udiv(t, cc);
    let si = k.umod(t, cc);
    let tb = k.imul(ti, dkc);
    let sb = k.imul(si, dkc);
    let a1 = k.var_f32(zero);
    let a2 = k.var_f32(zero);
    k.for_(zero_u, dkc, one_u, |k, d| {
        let ka = k.iadd(sb, d);
        let kx = k.sld(ks, ka);
        let ta = k.iadd(tb, d);
        let kt = k.sld(ks, ta);
        let qt = k.sld(qs, ta);
        let x = k.get(a1);
        let x = k.fma(kt, kx, x);
        k.set(a1, x);
        let y = k.get(a2);
        let y = k.fma(qt, kx, y);
        k.set(a2, y);
    });
    let rv = k.var_f32(one);
    let s1 = k.iadd(si, one_u);
    let t1 = k.iadd(ti, one_u);
    k.for_(s1, t1, one_u, |k, u| {
        let a = k.sld(dec_s, u);
        let x = k.get(rv);
        let x = k.fmul(x, a);
        k.set(rv, x);
    });
    let r = k.get(rv);
    let lower = k.ult(si, ti);
    let s_le_t = k.ult(si, t1);
    let b = k.sld(beta_s, ti);
    let kk = k.get(a1);
    let av = k.fmul(b, r);
    let av = k.fmul(av, kk);
    let av = k.select_f(lower, av, zero);
    k.sst(a_s, t, av);
    let qk = k.get(a2);
    let mv = k.fmul(r, qk);
    let mv = k.select_f(s_le_t, mv, zero);
    let prep_size = k.u(CHUNK_PREP);
    let slot = k.imul(ch, nvc);
    let slot = k.iadd(slot, h);
    let pbase = k.imul(slot, prep_size);
    let m_at = k.u(2 * C * C);
    let m_at = k.iadd(pbase, m_at);
    let m_at = k.iadd(m_at, t);
    k.st(prep, m_at, mv);
    k.barrier();
    k.if_(is_t, |k| {
        for ti in 0..C {
            let mut acc = zero;
            let tic = k.u(ti);
            let diag = k.ieq(t, tic);
            let e0 = k.select_f(diag, one, zero);
            for jj in 0..ti {
                let ai = k.u(ti * C + jj);
                let a = k.sld(a_s, ai);
                let tj = k.u(jj * C);
                let tj = k.iadd(tj, t);
                let tv = k.sld(t_s, tj);
                acc = k.fma(a, tv, acc);
            }
            let v = k.fsub(e0, acc);
            let at = k.u(ti * C);
            let at = k.iadd(at, t);
            k.sst(t_s, at, v);
        }
    });
    let t0 = k.ieq(t, zero_u);
    k.if_(t0, |k| {
        // γ_t and r_15,t.
        let mut gm = one;
        for u in 0..C {
            let uc = k.u(u);
            let a = k.sld(dec_s, uc);
            gm = k.fmul(gm, a);
            let at = k.u(3 * C * C + u);
            let at = k.iadd(pbase, at);
            k.st(prep, at, gm);
        }
        let mut acc = one;
        for u in (0..C).rev() {
            let at = k.u(3 * C * C + C + u);
            let at = k.iadd(pbase, at);
            k.st(prep, at, acc);
            let uc = k.u(u);
            let a = k.sld(dec_s, uc);
            acc = k.fmul(acc, a);
        }
    });
    k.barrier();
    // W1 = T·diag(β), W2 = T·diag(β·γ): γ_s recomputed as a product.
    let tv = k.sld(t_s, t);
    let bs = k.sld(beta_s, si);
    let w1 = k.fmul(tv, bs);
    let gv = k.var_f32(one);
    k.for_(zero_u, s1, one_u, |k, u| {
        let a = k.sld(dec_s, u);
        let x = k.get(gv);
        let x = k.fmul(x, a);
        k.set(gv, x);
    });
    let gs = k.get(gv);
    let w2 = k.fmul(w1, gs);
    let w1_at = k.iadd(pbase, t);
    k.st(prep, w1_at, w1);
    let off = k.u(C * C);
    let w2_at = k.iadd(w1_at, off);
    k.st(prep, w2_at, w2);
    done(format!("dn_chunk_prep_k{}v{}", s.k_heads, s.v_heads), k, 4)
}

/// Second pass of the two-pass chunked recurrence: one group per (value head,
/// block of `cols` columns), the chunks in order, the state in registers;
/// per chunk `K·S₀`, `Q̃·S₀` (clustered sums over the slices), `Δ = W1·V −
/// W2·(K·S₀)`, `O = diag(γ)·Q̃·S₀ + M·Δ`, `S = γ_15·S + Σ_t r_15,t·k_t·Δ_t`.
/// Bindings `state, proj, prep, rec_state, out`; groups `v_heads · dv / cols`.
pub fn dn_chunk_apply(s: DeltaShape, sg: u32, cols: u32, slices: u32) -> Emitted {
    const C: u32 = 16;
    let (dk, dv) = (s.k_dim, s.v_dim);
    assert!(dv.is_multiple_of(cols) && dk.is_multiple_of(slices) && sg.is_multiple_of(slices), "cols {cols} / slices {slices} / wave {sg}");
    let nrows = dk / slices;
    let wg = cols * slices;
    let mut k = Kernel::new(wg, sg);
    let st = k.buffer(0, Elem::U32);
    let proj = k.buffer(1, Elem::F32);
    let prep = k.buffer(2, Elem::F32);
    let state = k.buffer(3, Elem::F32);
    let out = k.buffer(4, Elem::F32);
    let qs = k.shared(C * dk, true);
    let ks = k.shared(C * dk, true);
    let vs = k.shared(C * cols, true);
    let pp = k.shared(CHUNK_PREP, true);
    let m = rows(&mut k, st);
    let g = k.flat_group();
    let t = k.local_id();
    let blocks = k.u(dv / cols);
    let h = k.udiv(g, blocks);
    let cb = k.umod(g, blocks);
    let slc = k.u(slices);
    let jl = k.udiv(t, slc);
    let sl = k.umod(t, slc);
    let colsc = k.u(cols);
    let cb_base = k.imul(cb, colsc);
    let j = k.iadd(cb_base, jl);
    let ratio = k.u(s.v_heads / s.k_heads);
    let kh = k.udiv(h, ratio);
    let dkc = k.u(dk);
    let dvc = k.u(dv);
    let key = k.u(s.key());
    let pw = k.u(s.proj_width());
    let nvc = k.u(s.v_heads);
    let value = k.u(s.value());
    let scale = k.f(1.0 / (dk as f32).sqrt());
    let wgc = k.u(wg);
    let cc = k.u(C);
    let zero_u = k.u(0);
    let zero = k.f(0.0);
    let rowsc = k.u(nrows);
    let kd0 = k.imul(sl, rowsc);
    let hs = k.u(dk * dv);
    let hbase = k.imul(h, hs);
    let row0 = k.imul(kd0, dvc);
    let base = k.iadd(hbase, row0);
    let base = k.iadd(base, j);
    let mut addrs = Vec::new();
    let mut regs = Vec::new();
    for r in 0..nrows {
        let off = k.u(r * dv);
        let at = k.iadd(base, off);
        let sv = k.ld(state, at);
        regs.push(k.var_f32(sv));
        addrs.push(at);
    }
    let v_at = k.u(2 * s.key());
    let hv = k.imul(h, dvc);
    let first_slice = k.ieq(sl, zero_u);
    let prep_size = k.u(CHUNK_PREP);
    k.for_(zero_u, m, cc, |k, c0| {
        let qk_n = k.u(C * dk);
        k.for_(t, qk_n, wgc, |k, e| {
            let ti = k.udiv(e, dkc);
            let d = k.umod(e, dkc);
            let row = k.iadd(c0, ti);
            let inside = k.ult(row, m);
            let qv = k.var_f32(zero);
            let kv = k.var_f32(zero);
            k.if_(inside, |k| {
                let rb = k.imul(row, pw);
                let qb = k.imul(kh, dkc);
                let qa = k.iadd(rb, qb);
                let qa = k.iadd(qa, d);
                let q = k.ld(proj, qa);
                let q = k.fmul(q, scale);
                k.set(qv, q);
                let ka = k.iadd(qa, key);
                let kx = k.ld(proj, ka);
                k.set(kv, kx);
            });
            let q = k.get(qv);
            k.sst(qs, e, q);
            let kx = k.get(kv);
            k.sst(ks, e, kx);
        });
        let v_n = k.u(C * cols);
        k.for_(t, v_n, wgc, |k, e| {
            let ti = k.udiv(e, colsc);
            let c = k.umod(e, colsc);
            let row = k.iadd(c0, ti);
            let inside = k.ult(row, m);
            let vv = k.var_f32(zero);
            k.if_(inside, |k| {
                let rb = k.imul(row, pw);
                let va = k.iadd(rb, v_at);
                let va = k.iadd(va, hv);
                let va = k.iadd(va, cb_base);
                let va = k.iadd(va, c);
                let x = k.ld(proj, va);
                k.set(vv, x);
            });
            let x = k.get(vv);
            k.sst(vs, e, x);
        });
        let ch = k.udiv(c0, cc);
        let slot = k.imul(ch, nvc);
        let slot = k.iadd(slot, h);
        let pbase = k.imul(slot, prep_size);
        k.for_(t, prep_size, wgc, |k, e| {
            let at = k.iadd(pbase, e);
            let x = k.ld(prep, at);
            k.sst(pp, e, x);
        });
        k.barrier();
        let mut ks0 = Vec::new();
        let mut qs0 = Vec::new();
        for ti in 0..C {
            let rb = k.u(ti * dk);
            let rb = k.iadd(rb, kd0);
            let mut pk = zero;
            let mut pq = zero;
            for (r, reg) in regs.iter().enumerate() {
                let rc = k.u(r as u32);
                let at = k.iadd(rb, rc);
                let kx = k.sld(ks, at);
                let qx = k.sld(qs, at);
                let sv = k.get(*reg);
                pk = k.fma(kx, sv, pk);
                pq = k.fma(qx, sv, pq);
            }
            ks0.push(k.sg_fadd_clustered(pk, slices));
            qs0.push(k.sg_fadd_clustered(pq, slices));
        }
        let vals: Vec<_> = (0..C)
            .map(|si| {
                let va = k.u(si * cols);
                let va = k.iadd(va, jl);
                k.sld(vs, va)
            })
            .collect();
        let mut deltas = Vec::new();
        for ti in 0..C {
            let mut acc = zero;
            for si in 0..=ti {
                let w1 = k.u(ti * C + si);
                let w1 = k.sld(pp, w1);
                let w2 = k.u(C * C + ti * C + si);
                let w2 = k.sld(pp, w2);
                acc = k.fma(w1, vals[si as usize], acc);
                let neg = k.fmul(w2, ks0[si as usize]);
                acc = k.fsub(acc, neg);
            }
            deltas.push(acc);
        }
        for ti in 0..C {
            let ga = k.u(3 * C * C + ti);
            let gm = k.sld(pp, ga);
            let mut o = k.fmul(gm, qs0[ti as usize]);
            for si in 0..=ti {
                let ma = k.u(2 * C * C + ti * C + si);
                let mv = k.sld(pp, ma);
                o = k.fma(mv, deltas[si as usize], o);
            }
            let tc = k.u(ti);
            let row = k.iadd(c0, tc);
            let inside = k.ult(row, m);
            let write = k.land(inside, first_slice);
            k.if_(write, |k| {
                let ob = k.imul(row, value);
                let oi = k.iadd(ob, hv);
                let oi = k.iadd(oi, j);
                k.st(out, oi, o);
            });
        }
        let g15 = k.u(3 * C * C + C - 1);
        let g15 = k.sld(pp, g15);
        let rl: Vec<_> = (0..C)
            .map(|ti| {
                let at = k.u(3 * C * C + C + ti);
                k.sld(pp, at)
            })
            .collect();
        for (r, reg) in regs.iter().enumerate() {
            let sv = k.get(*reg);
            let mut acc = k.fmul(g15, sv);
            for ti in 0..C {
                let ka = k.u(ti * dk + r as u32);
                let ka = k.iadd(ka, kd0);
                let kx = k.sld(ks, ka);
                let w = k.fmul(rl[ti as usize], kx);
                acc = k.fma(w, deltas[ti as usize], acc);
            }
            k.set(*reg, acc);
        }
        k.barrier();
    });
    for (r, reg) in regs.iter().enumerate() {
        let v = k.get(*reg);
        k.st(state, addrs[r], v);
    }
    done(format!("dn_chunk_apply_k{}v{}_c{cols}s{slices}", s.k_heads, s.v_heads), k, 5)
}

/// Gated RMSNorm of every (row, value head): groups `m · v_heads`. Bindings
/// `out (f32 [m][nv·dv]), proj (f32, z), w, y (bf16 [m][nv·dv])`.
pub fn dn_gated_norm_rows(s: DeltaShape, sg: u32) -> Emitted {
    let dv = s.v_dim;
    let mut k = Kernel::new(dv, sg);
    let out = k.buffer(0, Elem::Act);
    let proj = k.buffer(1, Elem::Act);
    let w = k.buffer(2, Elem::U16);
    let y = k.buffer(3, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let gg = k.flat_group();
    let nvc = k.u(s.v_heads);
    let row = k.udiv(gg, nvc);
    let j = k.local_id();
    let dvc = k.u(dv);
    // `gg · dv + j` is the element of (row, head) in `[m][nv·dv]`.
    let hv = k.imul(gg, dvc);
    let at = k.iadd(hv, j);
    let x = k.ld(out, at);
    let x2 = k.fmul(x, x);
    let ss = k.wg_reduce(x2, scratch, false);
    let inv_d = k.f(1.0 / dv as f32);
    let e = k.f(s.eps);
    let mm = k.fmul(ss, inv_d);
    let mm = k.fadd(mm, e);
    let r = k.sqrt(mm);
    let one = k.f(1.0);
    let inv = k.fdiv(one, r);
    let wh = k.ld(w, j);
    let wf = k.half_to_f(wh);
    let pw = k.u(s.proj_width());
    let value = k.u(s.value());
    let rb = k.imul(row, pw);
    let z_at = k.u(s.z_at());
    let rv = k.imul(row, value);
    let in_row = k.isub(at, rv);
    let zi = k.iadd(rb, z_at);
    let zi = k.iadd(zi, in_row);
    let z = k.ld(proj, zi);
    let sz = k.sigmoid(z);
    // Qwen4: `σ(z)`; else `silu(z)`.
    let gate = if s.gate_sigmoid { sz } else { k.fmul(z, sz) };
    let n = k.fmul(x, inv);
    let n = k.fmul(n, wf);
    let o = k.fmul(n, gate);
    let b = k.f_to_half(o);
    k.st(y, at, b);
    done(format!("dn_gated_norm_rows_v{}{}", s.v_heads, if s.gate_sigmoid { "_sig" } else { "" }), k, 4)
}

/// Every prefill kernel at Qwen3.5-0.8B's shapes, for `spirv-val`.
pub fn all_of_0_8b(sg: u32) -> Vec<Emitted> {
    let attn = AttnShape::QWEN35_0_8B;
    let delta = DeltaShape::QWEN35_0_8B;
    let (h, i) = (1024, 3584);
    let mut all = vec![
        embed_rows(h, sg),
        rmsnorm_rows(h, 1e-6, true, sg),
        gemm_simt(h, 2 * i, Out::Bf16, sg, false, false),
        gemm_simt(i, h, Out::Residual, sg, false, false),
        gemm_simt(h, delta.proj_width(), Out::F32, sg, false, false),
        gemm_simt(h, 2 * i, Out::Bf16, sg, true, false),
        gemm_simt(i, h, Out::Residual, sg, true, false),
        gemm_simt3(h, 2 * i, Out::Bf16, sg, 32, false, true, false),
        gemm_simt3(h, 2 * i, Out::Bf16, sg, 16, true, true, true),
        gemm_simt3(i, h, Out::Residual, sg, 16, true, true, true),
        gemm_simt3(h, delta.proj_width(), Out::F32, sg, 32, true, true, true),
        qk_rope_append_rows(attn, sg),
        sdpa_rows(attn, sg),
        sdpa_flash(attn, sg, 16, 32),
        swiglu_rows(i, sg),
        dn_conv_rows(delta, sg),
        dn_conv_seg(delta, sg, 32),
        dn_conv_seg(delta, sg, 64),
        dn_l2_gates_rows(delta, sg),
        dn_recurrence_rows(delta, sg, 32, 8),
        dn_recurrence_chunk(delta, sg, 32, 8),
        dn_chunk_prep(delta, sg),
        dn_recurrence_cl(delta, sg, 32, 8, false, false),
        dn_recurrence_cl(delta, sg, 64, 4, true, false),
        dn_recurrence_cl(delta, sg, 16, 16, true, true),
        dn_recurrence_cl(delta, sg, 32, 8, false, true),
        dn_recurrence_st(delta, sg, 16, 16, 32),
        dn_recurrence_st(delta, sg, 8, 16, 16),
        dn_chunk_apply(delta, sg, 32, 8),
        dn_gated_norm_rows(delta, sg),
        gemm_coop(h, 2 * i, Out::Bf16, sg, CoopTile { mt: 16, nt: 16, kt: 16, tm: 2, tn: 2, sgm: 2, sgn: 2, workgroup: false, stage: 0, tensor: false, direct: false }, 128, crate::spv::COOP_HALF, false),
        gemm_coop(h, 2 * i, Out::Bf16, sg, CoopTile { mt: 16, nt: 16, kt: 16, tm: 2, tn: 2, sgm: 2, sgn: 2, workgroup: false, stage: 0, tensor: false, direct: false }, 128, CoopElem::F16, false),
        gemm_coop(h, delta.proj_width(), Out::F32, sg, CoopTile { mt: 8, nt: 16, kt: 16, tm: 2, tn: 2, sgm: 2, sgn: 2, workgroup: false, stage: 0, tensor: false, direct: false }, 128, CoopElem::F16, false),
        gemm_coop(i, h, Out::Residual, sg, CoopTile { mt: 16, nt: 16, kt: 16, tm: 2, tn: 2, sgm: 2, sgn: 2, workgroup: false, stage: 0, tensor: false, direct: false }, 128, CoopElem::F16, false),
        gemm_coop(h, 2 * i, Out::Bf16, sg, CoopTile { mt: 64, nt: 64, kt: 16, tm: 1, tn: 1, sgm: 256 / sg, sgn: 1, workgroup: true, stage: 0, tensor: false, direct: false }, 128, CoopElem::F16, false),
        gemm_coop(h, delta.proj_width(), Out::F32, sg, CoopTile { mt: 64, nt: 32, kt: 16, tm: 1, tn: 1, sgm: 256 / sg, sgn: 1, workgroup: true, stage: 0, tensor: false, direct: false }, 128, CoopElem::F16, false),
        gemm_coop(h, 2 * i, Out::Bf16, sg, CoopTile { mt: 16, nt: 16, kt: 16, tm: 2, tn: 2, sgm: 2, sgn: 2, workgroup: false, stage: 2, tensor: false, direct: false }, 128, CoopElem::F16, false),
        gemm_coop(i, h, Out::Residual, sg, CoopTile { mt: 64, nt: 64, kt: 16, tm: 1, tn: 1, sgm: 256 / sg, sgn: 1, workgroup: true, stage: 2, tensor: false, direct: false }, 128, CoopElem::F16, false),
        gemm_coop(h, delta.proj_width(), Out::F32, sg, CoopTile { mt: 64, nt: 64, kt: 16, tm: 1, tn: 1, sgm: 256 / sg, sgn: 1, workgroup: true, stage: 0, tensor: true, direct: false }, 128, CoopElem::F16, false),
    ];
    // The direct epilogue (`gemm.direct`), bf16 output and residual, up to 128 × 128.
    for (kd, n, out, mt, nt) in [(h, 2 * i, Out::Bf16, 64, 64), (i, h, Out::Residual, 32, 64), (h, 2 * i, Out::Bf16, 128, 128), (h, delta.proj_width(), Out::F32, 64, 32)] {
        let t = CoopTile { mt, nt, kt: 64, tm: 1, tn: 1, sgm: 256 / sg, sgn: 1, workgroup: true, stage: 0, tensor: false, direct: true };
        all.push(gemm_coop(kd, n, out, sg, t, 1024, CoopElem::F16, true));
    }
    if sg == 32 {
        all.push(super::fatc::sdpa_tc(attn, sg, 32, 1, false, CoopElem::F16));
        all.push(super::fatc::sdpa_tc(attn, sg, 16, 1, false, CoopElem::F16));
        all.push(super::fatc::sdpa_tc(attn, sg, 32, 1, true, CoopElem::F16));
        all.push(super::fatc::sdpa_tc(attn, sg, 16, 2, false, CoopElem::F16));
        all.push(super::fatc::sdpa_tc(attn, sg, 16, 2, true, CoopElem::F16));
    } else if sg == 16 {
        // Tiles of 8 rows (Intel's Xe2).
        all.push(super::fatc::sdpa_tc(attn, sg, 32, 1, true, CoopElem::F16));
        all.push(super::fatc::sdpa_tc(attn, sg, 16, 2, false, CoopElem::F16));
    }
    if crate::spv::ACT_BF16 {
        all.push(super::dntc::dn_tc_prep(delta, sg, CoopElem::F16));
        all.push(super::dntc::dn_tc_state(delta, sg, CoopElem::F16));
    }
    all
}

// ── int8: the activations' quantiser and the u8·u8 GEMM ──────────────────────

/// One group per row of `x` (`[m][k]` f16): `u = round(x · 127/max|x|) + 128` as a byte into `xq` (`[m][k]`), and per row
/// `xs[2r] = max|x|/127`, `xs[2r + 1] = Σ(u − 128)` (f32), for [`gemm_u8`]'s correction. Bindings `x, xq, xs`; groups `m`.
pub fn quant_rows_u8(kdim: u32, sg: u32) -> Emitted {
    let wg = 256u32;
    let mut k = Kernel::new(wg, sg);
    let x = k.buffer(0, Elem::U16);
    let xq = k.buffer(1, Elem::U8);
    let xs = k.buffer(2, Elem::F32);
    let row = k.flat_group();
    let t = k.local_id();
    let kc = k.u(kdim);
    let base = k.imul(row, kc);
    let s_max = k.shared(k.subgroups() + 1, true);
    let s_sum = k.shared(k.subgroups() + 1, true);
    let step = k.u(wg);
    let zero = k.f(0.0);
    let amax = k.var_f32(zero);
    k.for_(t, kc, step, |k, i| {
        let at = k.iadd(base, i);
        let v = k.ld(x, at);
        let f = k.half_to_f(v);
        let nf = k.fneg(f);
        let a = k.fmax(f, nf);
        let m = k.get(amax);
        let m = k.fmax(m, a);
        k.set(amax, m);
    });
    let a = k.get(amax);
    let m = k.wg_reduce(a, s_max, true);
    let tiny = k.f(1e-30);
    let m2 = k.fmax(m, tiny);
    let c127 = k.f(127.0);
    let inv = k.fdiv(c127, m2);
    let half = k.f(128.5);
    let c128 = k.f(128.0);
    let qsum = k.var_f32(zero);
    k.for_(t, kc, step, |k, i| {
        let at = k.iadd(base, i);
        let v = k.ld(x, at);
        let f = k.half_to_f(v);
        let sc = k.fma(f, inv, half);
        let u = k.f2u(sc);
        k.st(xq, at, u);
        let uf = k.u2f(u);
        let q = k.fsub(uf, c128);
        let s = k.get(qsum);
        let s = k.fadd(s, q);
        k.set(qsum, s);
    });
    let sq = k.get(qsum);
    let total = k.wg_reduce(sq, s_sum, false);
    let zero_u = k.u(0);
    let first = k.ieq(t, zero_u);
    k.if_(first, |k| {
        let two = k.u(2);
        let at = k.imul(row, two);
        let scale = k.fdiv(m, c127);
        k.st(xs, at, scale);
        let one = k.u(1);
        let at1 = k.iadd(at, one);
        k.st(xs, at1, total);
    });
    done(format!("quant_u8_{kdim}"), k, 3)
}

/// Where [`quant_blocks_u8`] puts the scale of row `r`, block `b` (of `kq = k/32`) in `xs`: chunks of 16 rows, block-major
/// inside a chunk. For tests and for sizing (`ax_scales_len`).
pub fn ax_scale_at(r: usize, b: usize, kq: usize) -> usize {
    (r / 16) * 16 * kq + 16 * b + r % 16
}

/// The f32 of `xs` [`quant_blocks_u8`] writes for `rows` rows of `k`: `rows` rounded up to 16.
pub fn ax_scales_len(rows: usize, k: usize) -> usize {
    rows.next_multiple_of(16) * (k / 32)
}

/// One group per row of `x` (`[m][k]` f16), as [`quant_rows_u8`] but a scale per block of 32 along `k` (llama.cpp's q8_1):
/// `u = round(x · 127/max|x_block|) + 128` as a byte into `xq` (`[m][k]`), `max|x_block|/127` (f32) into `xs` by chunks of 16
/// rows, block-major inside a chunk: row `r`, block `b` at [`ax_scale_at`] (`(r/16)·16·k/32 + 16·b + r%16`), so the 16 rows of a
/// block are 64 contiguous bytes (the GEMM's stage reads them in one go); `xs` holds `ceil(m/16)·16·k/32` f32. The 32 values of a
/// block are 32 consecutive invocations (a cluster of the subgroup). Bindings `x, xq, xs`; groups `m`.
pub fn quant_blocks_u8(kdim: u32, sg: u32) -> Emitted {
    quant_blocks_u8_packed(kdim, sg, 0, 0)
}

/// [`quant_blocks_u8`] writing its bytes as `[ceil(m/bm)][k/bk][bm][bk]` ([`GemmMem::x`]; `bm` 0: `[m][k]`).
pub fn quant_blocks_u8_packed(kdim: u32, sg: u32, bm: u32, bk: u32) -> Emitted {
    let wg = 256u32;
    assert!(kdim.is_multiple_of(wg) && sg >= 32, "quant_blocks_u8: K {kdim}, subgroup {sg}");
    let mut k = Kernel::new(wg, sg);
    let x = k.buffer(0, Elem::U16);
    let xq = k.buffer(1, Elem::U8);
    let xs = k.buffer(2, Elem::F32);
    let row = k.flat_group();
    let t = k.local_id();
    let kc = k.u(kdim);
    let base = k.imul(row, kc);
    let sbase = {
        let four = k.u(4);
        let chunk = k.shr(row, four);
        let cw = k.u(16 * (kdim / 32));
        let cb = k.imul(chunk, cw);
        let m15 = k.u(15);
        let rr = k.and(row, m15);
        k.iadd(cb, rr)
    };
    let step = k.u(wg);
    let tiny = k.f(1e-30);
    let c127 = k.f(127.0);
    let half = k.f(128.5);
    let m31 = k.u(31);
    let lane32 = k.and(t, m31);
    let zero_u = k.u(0);
    let first = k.ieq(lane32, zero_u);
    let five = k.u(5);
    k.for_(t, kc, step, |k, i| {
        let at = k.iadd(base, i);
        let v = k.ld(x, at);
        let f = k.half_to_f(v);
        let nf = k.fneg(f);
        let a = k.fmax(f, nf);
        let m = if sg == 32 { k.sg_fmax(a) } else { k.sg_fmax_clustered(a, 32) };
        let m2 = k.fmax(m, tiny);
        let inv = k.fdiv(c127, m2);
        let sc = k.fma(f, inv, half);
        let u = k.f2u(sc);
        let at = if bm == 0 {
            at
        } else {
            // Row tile · (bm · k) + K step · (bm · bk) + row in the tile · bk + byte in the step.
            let bmc = k.u(bm);
            let bkc = k.u(bk);
            let rt = k.udiv(row, bmc);
            let rr = k.umod(row, bmc);
            let ks = k.udiv(i, bkc);
            let kr = k.umod(i, bkc);
            let a = k.u(bm * kdim);
            let a = k.imul(rt, a);
            let b = k.u(bm * bk);
            let b = k.imul(ks, b);
            let c = k.imul(rr, bkc);
            let ab = k.iadd(a, b);
            let abc = k.iadd(ab, c);
            k.iadd(abc, kr)
        };
        k.st(xq, at, u);
        k.if_(first, |k| {
            let b = k.shr(i, five);
            let sixteen = k.u(16);
            let b16 = k.imul(b, sixteen);
            let sa = k.iadd(sbase, b16);
            let s = k.fdiv(m, c127);
            k.st(xs, sa, s);
        });
    });
    done(if bm == 0 { format!("quant_b8_{kdim}") } else { format!("quant_b8_{kdim}_pk{bm}x{bk}") }, k, 3)
}

/// [`quant_blocks_u8`] with a scale per block of 64 along `k`: each invocation quantises two consecutive values, a cluster of
/// 32 invocations a block. `xs` by chunks of 16 rows as [`quant_blocks_u8`] with `k/64` blocks a row
/// (`(r/16)·16·k/64 + 16·b + r%16`). Bindings `x, xq, xs`; groups `m`.
pub fn quant_blocks64_u8(kdim: u32, sg: u32) -> Emitted {
    let wg = 256u32;
    assert!(kdim.is_multiple_of(64) && sg >= 32, "quant_blocks64_u8: K {kdim}, subgroup {sg}");
    let mut k = Kernel::new(wg, sg);
    let x = k.buffer(0, Elem::U16);
    let xq = k.buffer(1, Elem::U8);
    let xs = k.buffer(2, Elem::F32);
    let row = k.flat_group();
    let t = k.local_id();
    let kc = k.u(kdim);
    let base = k.imul(row, kc);
    let sbase = {
        let four = k.u(4);
        let chunk = k.shr(row, four);
        let cw = k.u(16 * (kdim / 64));
        let cb = k.imul(chunk, cw);
        let m15 = k.u(15);
        let rr = k.and(row, m15);
        k.iadd(cb, rr)
    };
    let pairs = k.u(kdim / 2);
    let step = k.u(wg);
    let tiny = k.f(1e-30);
    let c127 = k.f(127.0);
    let half = k.f(128.5);
    let m31 = k.u(31);
    let lane32 = k.and(t, m31);
    let zero_u = k.u(0);
    let first = k.ieq(lane32, zero_u);
    let one = k.u(1);
    let five = k.u(5);
    let sixteen = k.u(16);
    k.for_(t, pairs, step, |k, p| {
        let i0 = k.shl(p, one);
        let at0 = k.iadd(base, i0);
        let at1 = k.iadd(at0, one);
        let f0 = {
            let v = k.ld(x, at0);
            k.half_to_f(v)
        };
        let f1 = {
            let v = k.ld(x, at1);
            k.half_to_f(v)
        };
        let n0 = k.fneg(f0);
        let a0 = k.fmax(f0, n0);
        let n1 = k.fneg(f1);
        let a1 = k.fmax(f1, n1);
        let a = k.fmax(a0, a1);
        let m = if sg == 32 { k.sg_fmax(a) } else { k.sg_fmax_clustered(a, 32) };
        let m2 = k.fmax(m, tiny);
        let inv = k.fdiv(c127, m2);
        let s0 = k.fma(f0, inv, half);
        let u0 = k.f2u(s0);
        k.st(xq, at0, u0);
        let s1 = k.fma(f1, inv, half);
        let u1 = k.f2u(s1);
        k.st(xq, at1, u1);
        k.if_(first, |k| {
            let b = k.shr(p, five);
            let b16 = k.imul(b, sixteen);
            let sa = k.iadd(sbase, b16);
            let s = k.fdiv(m, c127);
            k.st(xs, sa, s);
        });
    });
    done(format!("quant_b64_{kdim}"), k, 3)
}

/// `Y[m][n] = f16(sx[m]·sw[n]·Σₖ q(x)·q(w))` with `x` and `W` offset-binary bytes (`q + 128`) and the correction of the offset
/// `acc − 128·(Σq(x) + Σq(w)) − 128²·K`: `u8·u8 → u32` workgroup-scope matrices, tensor addressing, `W` through the transposing view.
/// Bindings `state, w (u8 [n][k]), xq (u8 [m][k]), y (f16 [m][n]), xs (f32 [m][2]), ws (f32 [n][2])`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_u8(kdim: u32, n: u32, sg: u32, bm: u32, bn: u32, kt: u32, wg: u32, m_first: bool) -> Emitted {
    assert!(kdim.is_multiple_of(kt) && bm.is_multiple_of(32) && bn.is_multiple_of(32) && kt.is_multiple_of(32), "u8 GEMM: K {kdim}, tile {bm}x{bn}x{kt}");
    let mut k = Kernel::new(wg, sg);
    let state = k.buffer(0, Elem::U32);
    let w = k.buffer(1, Elem::U8);
    let xq = k.buffer(2, Elem::U8);
    let y = k.buffer(3, Elem::U16);
    let xs = k.buffer(4, Elem::F32);
    let ws = k.buffer(5, Elem::F32);
    let ta = k.coopmat_type_scoped(CoopElem::U8, bm, kt, 0, true);
    let tb = k.coopmat_type_scoped(CoopElem::U8, kt, bn, 1, true);
    let tc = k.coopmat_type_scoped(CoopElem::U32, bm, bn, 2, true);
    let tf = k.coopmat_type_scoped(CoopElem::F32, bm, bn, 2, true);
    let th = k.coopmat_type_scoped(COOP_HALF, bm, bn, 2, true);
    let m = rows(&mut k, state);
    let g = k.flat_group();
    let (gm, gn) = tile_of(&mut k, g, m, bm, n.div_ceil(bn), m_first);
    let bmc = k.u(bm);
    let bnc = k.u(bn);
    let m0 = k.imul(gm, bmc);
    let n0 = k.imul(gn, bnc);
    let kc = k.u(kdim);
    let nc = k.u(n);
    let ktc = k.u(kt);
    let lt = k.tensor_layout_type();
    let vt = k.tensor_view_transpose_type();
    let view = k.tensor_view(vt);
    let la = k.tensor_layout(lt, m, kc);
    let lb = k.tensor_layout(lt, nc, kc);
    let a_init = k.coopmat_null(ta);
    let b_init = k.coopmat_null(tb);
    let zero_c = k.coopmat_fill(tc, CoopElem::U32, 0.0);
    let acc = k.var_of(tc, zero_c);
    let zero_u = k.u(0);
    k.for_(zero_u, kc, ktc, |k, k0| {
        let sa = k.tensor_slice(lt, la, m0, bmc, k0, ktc);
        let a = k.coop_load_tensor_at(ta, xq, zero_u, a_init, sa, None);
        let sb = k.tensor_slice(lt, lb, n0, bnc, k0, ktc);
        let b = k.coop_load_tensor_at(tb, w, zero_u, b_init, sb, Some(view));
        let c = k.get(acc);
        let c = k.coop_muladd(tc, a, b, c);
        k.set(acc, c);
    });
    let u32t = k.ty_u32();
    let f32t = k.ty_f32();
    let k_bias = (16384.0f64 * kdim as f64) as f32;
    let scale_fn = k.helper_fn(10, f32t, &[u32t, u32t, f32t, u32t, u32t], |k, p| {
        let (row, col, e, rm0, cn0) = (p[0], p[1], p[2], p[3], p[4]);
        let r = k.iadd(rm0, row);
        let c = k.iadd(cn0, col);
        let two = k.u(2);
        let one = k.u(1);
        let ri = k.imul(r, two);
        let ri1 = k.iadd(ri, one);
        let ci = k.imul(c, two);
        let ci1 = k.iadd(ci, one);
        let sx = k.ld(xs, ri);
        let sxs = k.ld(xs, ri1);
        let sw = k.ld(ws, ci);
        let sws = k.ld(ws, ci1);
        let sum = k.fadd(sxs, sws);
        let c128 = k.f(128.0);
        let corr = k.fmul(c128, sum);
        let kb = k.f(k_bias);
        let d = k.fsub(e, corr);
        let d = k.fsub(d, kb);
        let s = k.fmul(sx, sw);
        k.fmul(s, d)
    });
    let c = k.get(acc);
    let cf = k.coop_u2f(tf, c);
    let cf = k.coop_per_element(tf, cf, scale_fn, &[m0, n0]);
    let ch = k.coop_convert(th, cf);
    let ly = k.tensor_layout(lt, m, nc);
    let so = k.tensor_slice(lt, ly, m0, bmc, n0, bnc);
    k.coop_store_tensor(y, zero_u, ch, so, None);
    done(format!("gemm_u8_{kdim}x{n}_t{bm}x{bn}x{kt}_w{wg}{}", if m_first { "_mf" } else { "" }), k, 6)
}

/// [`gemm_u8`] on subgroup-scope matrices (`VK_KHR_cooperative_matrix`, u8 16×32 · 32×16 → u32) with the tiles staged in workgroup
/// memory by hand: the group holds `bm = sgm·tm·16` rows × `bn = sgn·tn·16` columns, a subgroup `tm × tn` tiles of 16×16; `32·ks`
/// bytes of K per stage, two stages, the next stage's global loads (`uvec4`) in flight while the current one multiplies. Same
/// bindings as [`gemm_u8`] with `w` and `xq` read as `uvec4`; groups [`gemm_u8_groups`] of `bm × bn`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_u8_khr(kdim: u32, n: u32, out: Out, sg: u32, sgm: u32, sgn: u32, tm: u32, tn: u32, ks: u32, stages: u32, m_first: bool, tile: (u32, u32)) -> Emitted {
    let (rt, kt) = tile;
    let k16 = kt == 16;
    let (bm, bn) = (sgm * tm * rt, sgn * tn * 16);
    let wg = sgm * sgn * sg;
    let bk = 32 * ks;
    let vpr = bk / 16;
    let stride = vpr + 1;
    assert!(kdim.is_multiple_of(bk) && n.is_multiple_of(bn) && (bm * vpr).is_multiple_of(wg) && 2 * rt <= sg && (rt, kt) != (8, 16), "u8 KHR GEMM: K {kdim}, N {n}, tile {bm}x{bn}x{bk}, wg {wg}, int8 tile {rt}x{kt}");
    let mut k = Kernel::new(wg, sg);
    let state = k.buffer(0, Elem::U32);
    let w4 = k.buffer(1, Elem::UVec4);
    let x4 = k.buffer(2, Elem::UVec4);
    let y = k.buffer(3, Elem::UVec4);
    let xs = k.buffer(4, Elem::F32);
    let ws = k.buffer(5, Elem::F32);
    let a_words = bm * stride;
    let b_words = bn * stride;
    let stage_words = a_words + b_words;
    let sh = k.shared_vec4(stages * stage_words);
    assert!(sgm * sgn * 80 <= stages * stage_words && (stages == 1 || stages == 2));
    // The device's int8 tile, `rt` rows × `kt` of K (`Gpu::int8_tile`): 16 × 32 on NVIDIA; 16 × 16 on RADV, two products per 32
    // bytes of K (`k16`); 8 × 32 on ANV (Xe2), tiles of 8 rows.
    let ta = k.coopmat_type_scoped(CoopElem::U8, rt, kt, 0, false);
    let tb = k.coopmat_type_scoped(CoopElem::U8, kt, 16, 1, false);
    let tc = k.coopmat_type_scoped(CoopElem::U32, rt, 16, 2, false);
    let m = rows(&mut k, state);
    let g = k.flat_group();
    let (gm, gn) = tile_of(&mut k, g, m, bm, n / bn, m_first);
    let bmc = k.u(bm);
    let bnc = k.u(bn);
    let m0 = k.imul(gm, bmc);
    let n0 = k.imul(gn, bnc);
    let lid = k.local_id();
    let sgid = k.subgroup_id();
    let sgnc = k.u(sgn);
    let sm = k.udiv(sgid, sgnc);
    let sn = k.umod(sgid, sgnc);
    let lr0 = {
        let c = k.u(tm * rt);
        k.imul(sm, c)
    };
    let lc0 = {
        let c = k.u(tn * 16);
        k.imul(sn, c)
    };
    let kv = k.u(kdim / 16);
    let one_c = k.u(1);
    let last_row = k.isub(m, one_c);
    let vprc = k.u(vpr);
    // Per global load: its source row base (in uvec4), the column in the stage, and its destination in the stage.
    let a_loads = bm * vpr / wg;
    let b_loads = (bn * vpr).div_ceil(wg);
    let wgc = k.u(wg);
    let mut loads = Vec::new();
    for i in 0..a_loads + b_loads {
        let is_a = i < a_loads;
        let off = k.u(i * wg);
        let e = k.iadd(lid, off);
        let e = if is_a {
            e
        } else {
            // Threads past the end of B repeat its last element (the same bytes to the same place).
            let sub = k.u(a_loads * wg);
            let e = k.isub(e, sub);
            let last = k.u(bn * vpr - 1);
            let over = k.ult(last, e);
            k.select_u(over, last, e)
        };
        let r = k.udiv(e, vprc);
        let c = k.umod(e, vprc);
        let (row, lim) = if is_a { (k.iadd(m0, r), last_row) } else { (k.iadd(n0, r), k.u(n - 1)) };
        let over = k.ult(lim, row);
        let row = k.select_u(over, lim, row);
        let at = k.imul(row, kv);
        let at = k.iadd(at, c);
        let stc = k.u(stride);
        let dst = k.imul(r, stc);
        let dst = k.iadd(dst, c);
        let dst = if is_a { dst } else { let o = k.u(a_words); k.iadd(dst, o) };
        loads.push((is_a, at, dst));
    }
    let _ = wgc;
    let sign_bits = k.u(0x8080_8080);
    let flip = |k: &mut Kernel, v: Word| {
        let c: Vec<Word> = (0..4).map(|i| { let x = k.comp(v, i); k.xor(x, sign_bits) }).collect();
        k.uvec4([c[0], c[1], c[2], c[3]])
    };
    let zero_u = k.u(0);
    let zero_v = k.uvec4([zero_u; 4]);
    let regs: Vec<_> = loads.iter().map(|_| k.var_uvec4(zero_v)).collect();
    let zero_c = k.coopmat_fill(tc, CoopElem::U32, 0.0);
    let accs: Vec<_> = (0..tm * tn).map(|_| k.var_of(tc, zero_c)).collect();
    // Prologue: stage 0.
    for (idx, &(is_a, at, dst)) in loads.iter().enumerate() {
        let v = if is_a { k.ld(x4, at) } else { k.ld(w4, at) };
        let _ = idx;
        let v = flip(&mut k, v);
        k.sst(sh, dst, v);
    }
    k.barrier();
    let kc = k.u(kdim);
    let bkc = k.u(bk);
    let last_k0 = k.u(kdim - bk);
    let stage_c = k.u(stage_words);
    let stc = k.u(stride);
    let sixteen = k.u(16);
    let sg_a = k.imul(lr0, stc);
    let sg_b = k.imul(lc0, stc);
    let b_base = k.u(a_words);
    let it_var = k.var_u32(zero_u);
    k.for_(zero_u, kc, bkc, |k, k0| {
        let it = k.get(it_var);
        let one = k.u(1);
        let two_c = k.u(2);
        let cur = if stages == 2 { k.umod(it, two_c) } else { zero_u };
        let nxt = if stages == 2 { k.isub(one, cur) } else { zero_u };
        let it1 = k.iadd(it, one);
        k.set(it_var, it1);
        // Prefetch the next stage (the last one re-reads itself: harmless).
        let k1 = k.iadd(k0, bkc);
        let over = k.ult(last_k0, k1);
        let k1 = k.select_u(over, last_k0, k1);
        let k1v = k.udiv(k1, sixteen);
        for (idx, &(is_a, at, _)) in loads.iter().enumerate() {
            let at = k.iadd(at, k1v);
            let v = if is_a { k.ld(x4, at) } else { k.ld(w4, at) };
            k.set(regs[idx], v);
        }
        let cur_off = k.imul(cur, stage_c);
        // All the fragments of the stage first, then the multiplications: the loads run ahead of the matrix units.
        let steps = if k16 { ks * 2 } else { ks };
        let frags: Vec<(Vec<Word>, Vec<Word>)> = (0..steps)
            .map(|kk| {
                let koff = k.u(if k16 { kk } else { kk * 2 });
                let a: Vec<_> = (0..tm)
                    .map(|i| {
                        let r = k.u(i * rt);
                        let r = k.imul(r, stc);
                        let at = k.iadd(sg_a, r);
                        let at = k.iadd(at, cur_off);
                        let at = k.iadd(at, koff);
                        k.coop_load_shared(ta, sh, at, false, stride)
                    })
                    .collect();
                let b: Vec<_> = (0..tn)
                    .map(|j| {
                        let c = k.u(j * 16);
                        let c = k.imul(c, stc);
                        let at = k.iadd(sg_b, c);
                        let at = k.iadd(at, cur_off);
                        let at = k.iadd(at, b_base);
                        let at = k.iadd(at, koff);
                        k.coop_load_shared(tb, sh, at, true, stride)
                    })
                    .collect();
                (a, b)
            })
            .collect();
        for (a, b) in &frags {
            for i in 0..tm as usize {
                for j in 0..tn as usize {
                    let v = accs[i * tn as usize + j];
                    let c = k.get(v);
                    let c = k.coop_muladd_signed(tc, a[i], b[j], c);
                    k.set(v, c);
                }
            }
        }
        if stages == 1 {
            k.barrier();
        }
        let nxt_off = k.imul(nxt, stage_c);
        for (idx, &(_, _, dst)) in loads.iter().enumerate() {
            let at = k.iadd(dst, nxt_off);
            let v = k.get(regs[idx]);
            let v = flip(k, v);
            k.sst(sh, at, v);
        }
        k.barrier();
    });
    // Epilogue: each tile through the subgroup's scratch (rows padded to 20 words), then a lane below `2·rt` owns row `lane % rt`
    // and eight columns, corrected, scaled and stored as one `uvec4` of f16.
    let lane = k.lane();
    let scr_base = {
        let c = k.u(16 * 5);
        k.imul(sgid, c)
    };
    let two = k.u(2);
    let one = k.u(1);
    let rt_c = k.u(rt);
    let eight_c = k.u(8);
    let lrow = k.umod(lane, rt_c);
    let lhalf = k.udiv(lane, rt_c);
    let lcol = k.imul(lhalf, eight_c);
    let two_rt = k.u(2 * rt);
    let lane_on = k.ult(lane, two_rt);
    let n8 = k.u(n / 8);
    for i in 0..tm {
        for j in 0..tn {
            let c = k.get(accs[(i * tn + j) as usize]);
            k.coop_store_shared(sh, scr_base, c, 5);
            k.sg_barrier();
            let mut col_scale = Vec::new();
            {
                let co = k.u(j * 16);
                let col = k.iadd(n0, lc0);
                let col = k.iadd(col, co);
                let col = k.iadd(col, lcol);
                for c in 0..8u32 {
                    let cc = k.u(c);
                    let col = k.iadd(col, cc);
                    let ci = k.imul(col, two);
                    let sw = k.ld(ws, ci);
                    col_scale.push(sw);
                }
            }
            let ro = k.u(i * rt);
            let row = k.iadd(m0, lr0);
            let row = k.iadd(row, ro);
            let row = k.iadd(row, lrow);
            let inside = k.ult(row, m);
            let inside = if 2 * rt < sg { k.land(inside, lane_on) } else { inside };
            k.if_(inside, |k| {
                let ri = k.imul(row, two);
                let sx = k.ld(xs, ri);
                let five = k.u(5);
                let at0 = k.imul(lrow, five);
                let at0 = k.iadd(at0, scr_base);
                let lh2 = k.imul(lhalf, two);
                let at0 = k.iadd(at0, lh2);
                let v0 = k.sld(sh, at0);
                let at1 = k.iadd(at0, one);
                let v1 = k.sld(sh, at1);
                let vs: Vec<Word> = (0..8usize)
                    .map(|c| {
                        let acc = k.comp(if c < 4 { v0 } else { v1 }, (c % 4) as u32);
                        let d = k.s2f(acc);
                        let sw = col_scale[c];
                        let s = k.fmul(sx, sw);
                        k.fmul(s, d)
                    })
                    .collect();
                let yr = k.imul(row, n8);
                let co = k.u(j * 2);
                let cb = k.udiv(lc0, eight_c);
                let n08 = k.udiv(n0, eight_c);
                let cb = k.iadd(cb, n08);
                let cb = k.iadd(cb, co);
                let cb = k.iadd(cb, lhalf);
                let at = k.iadd(yr, cb);
                store8(k, y, out, at, &vs);
            });
            k.sg_barrier();
        }
    }
    done(format!("gemm_u8khr_{kdim}x{n}_{sgm}x{sgn}_{tm}x{tn}_k{ks}s{stages}_r{rt}{}{}", if m_first { "_mf" } else { "" }, out_tag(out)), k, 6)
}

/// [`gemm_u8_khr`] against Q4_0 weights (`quantize_q4` in `gemma.rs`): `w` is `[n][k/2]` bytes, a block of 32 weights in one
/// `uvec4` of two's complement nibbles, widened to s8 on the way into workgroup memory; `ws` the f16 scales `[n][k/32]`, read
/// as `u32` pairs into an f32 array of the stage. Each tile keeps an s32 accumulator started at `0x4B400000`, the f32 bits of
/// 1.5·2^23: after every 32-wide K step its elements read as f32 are `1.5·2^23 + V` exactly (`|V| < 2^22`: a block sums at most
/// 32·128·8, the accumulator restarts every 64 blocks), and the difference with the previous step is the block's sum, exact,
/// rescaled by the block's scales (a matrix of the accumulator's type loaded with a row stride of 0: every row the same 16
/// columns, so its elements line up with the tile's) into f32 accumulators held as scalars, two FP operations an element. The
/// epilogue learns where each element sits from a matrix of indices. `Y = f16(sx · Σ_b d_b·Σ q(x)·q(w))`. Bindings `state, w (uvec4), xq (uvec4), y (uvec4), xs (f32 [m][2]), ws (u32)`; groups
/// [`gemm_u8_groups`] of `bm × bn`. `abl` (measurement only, wrong results): bit 1 accumulates the s32 tiles over K without
/// any rescale, bit 2 takes the scale 1 instead of reading the stage's scales; bit 16 (right results) starts every block's tile
/// at `0x4B400000` instead of chaining them; with `ax` (wrong results too), bit 32 rescales by the weights' scale alone (the
/// activations' scales neither read from the stage nor multiplied in), bit 64 leaves the activations' scales out of the stage
/// (no global load nor store; the rescale reads what the stage holds), bit 128 multiplies the weights' scale by itself instead of
/// by the activations' (the multiplication kept, the activations' scales not read from the stage). Right results: bit 256 walks
/// a block's tiles row tile by row tile (`j` inner) instead of column tile by column tile; with `ax`, bit 512 reads the
/// activations' scales from the stage at each tile instead of once per (block, row tile). `k16`: two 16 × 16 × 16 products per block, as [`gemm_u8_khr`] (RADV). `ax`: the
/// activations of [`quant_blocks_u8`], `xs` an f32 scale per row and block (chunks of 16 rows, [`ax_scale_at`]) staged beside the weights' and loaded as a
/// column-major matrix of stride 0 (every column the same 16 rows), multiplied into the block's scale; the epilogue scales nothing.
/// `rs`, how a block's tile is rescaled: 0 element by element, `bits(t) − bits(prev)` in f32 then an FMA; 1 element by element,
/// `t − prev` in integers converted to f32, then an FMA; 2 on whole matrices: `t − prev` an integer matrix converted to an f32
/// accumulator matrix, times the matrix of scales, added to an f32 accumulator matrix per tile; 3 every block's tile started at
/// `0x4B400000` (no chain), its element `F` read as f32 and rescaled by the weights' scale `d` in one FMA, `F·d − 1.5·2^23·d`
/// (`1.5·2^23·d` exact in f32: `d` comes from an f16, its significand has 11 bits; kept beside `d` in the stage), that is
/// `S·d` rounded once, then with `ax` an FMA by the activations' scale into the accumulator (else an add): two operations an
/// element with or without `ax` (0 and 1 take three with `ax`). `w8`: the weights are int8 per
/// block of 32 instead (`quantize_q8` without row scales: `[n][k]` offset-binary bytes, two `uvec4` a block, the same f16 scales
/// `[n][k/32]`), flipped to s8 on the way into workgroup memory; a block then sums up to 32·128·127 < 2^19 and the chained
/// accumulators restart every 4 blocks (`|V| < 2^22`).
#[allow(clippy::too_many_arguments)]
pub fn gemm_q4_khr(kdim: u32, n: u32, out: Out, sg: u32, sgm: u32, sgn: u32, tm: u32, tn: u32, ks: u32, stages: u32, m_first: bool, abl: u32, tile: (u32, u32), ax: u32, rs: u32, w8: bool) -> Emitted {
    gemm_q4_khr_seg(kdim, n, out, sg, sgm, sgn, tm, tn, ks, stages, m_first, abl, tile, ax, rs, w8, 0)
}

/// Groups of [`gemm_q4_khr_seg`] over `experts` segments of at most `m` rows each.
pub fn gemm_seg_groups(experts: u32, m: u32, n: u32, bm: u32, bn: u32) -> u32 {
    experts * m.div_ceil(bm) * (n / bn)
}

/// [`gemm_q4_khr`] over `seg` segments (the expert block's grouped GEMM, `seg` experts; 0: the plain GEMM): binding 6 holds
/// `[seg]` row offsets then `[seg]` row counts; segment `e`'s rows of X and Y start at its offset, its weights at row `e · n` of
/// the `[seg · n][k]` stack. Group `g` takes segment `g / (ceil(m / bm) · n / bn)` (`m` the block's rows, a segment holds at most
/// that many), its row and column tile after; the tiles past a segment's rows leave at once.
#[allow(clippy::too_many_arguments)]
pub fn gemm_q4_khr_seg(kdim: u32, n: u32, out: Out, sg: u32, sgm: u32, sgn: u32, tm: u32, tn: u32, ks: u32, stages: u32, m_first: bool, abl: u32, tile: (u32, u32), ax: u32, rs: u32, w8: bool, seg: u32) -> Emitted {
    gemm_q4_khr_mem(kdim, n, out, sg, sgm, sgn, tm, tn, ks, stages, m_first, abl, tile, ax, rs, w8, seg, GemmMem::default())
}

/// Where the Q4 GEMM finds its operands in device memory, and the order its groups walk the output tiles
/// ([`gemm_q4_khr_mem`]). A tile is what one stage of one group reads: every packed operand's stage is one contiguous run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GemmMem {
    /// `W` as `[n/bn][k/bk][bn][ks]` `uvec4` (the nibbles as `quantize_q4` has them) instead of `[n][k/32]`.
    pub w: bool,
    /// The weights' scales as `[n/bn][k/bk][bn][ks/2]` `u32` instead of `[n][k/64]`.
    pub s: bool,
    /// The activations as `[ceil(m/bm)][k/bk][bm][bk/16]` `uvec4` instead of `[m][k/16]` (rows past `m` allocated, never stored).
    pub x: bool,
    /// 0: `m_first` decides. `g ≥ 1`: `g` row tiles of a column tile, then the next column tile, the rows by bands of `g`
    /// (`g = 1`: column tiles first). Bit 16 (`1 << 16`): every other column tile walked backwards (serpentine).
    pub order: u32,
    /// Split-K: 0 or 1 none; `S ≥ 2` the K range cut in `S` equal slices, group `g` taking slice `g / T` (`T` the output
    /// tiles), its f32 partial sums stored `[S][m][n]` in binding 3 (whatever `out`), summed by [`gemm_splitk_reduce`].
    pub split: u32,
}

impl GemmMem {
    pub const SERPENTINE: u32 = 1 << 16;
    pub fn tag(&self) -> String {
        let mut t = String::new();
        for (on, c) in [(self.w, "w"), (self.s, "s"), (self.x, "x")] {
            if on {
                t += c;
            }
        }
        if !t.is_empty() {
            t = format!("_pk{t}");
        }
        if self.order != 0 {
            t += &format!("_g{}{}", self.order & 0xFFFF, if self.order & Self::SERPENTINE != 0 { "z" } else { "" });
        }
        if self.split > 1 {
            t += &format!("_sk{}", self.split);
        }
        t
    }
}

/// [`tile_of`] by bands of `order & 0xFFFF` row tiles (the last band may be shorter).
fn tile_banded(k: &mut Kernel, g: Word, m: Word, bm: u32, n_tiles: u32, order: u32) -> (Word, Word) {
    let band = order & 0xFFFF;
    let bmc = k.u(bm);
    let bm1 = k.u(bm - 1);
    let mt = k.iadd(m, bm1);
    let mb = k.udiv(mt, bmc);
    let per = k.u(band * n_tiles);
    let bi = k.udiv(g, per);
    let rem = k.umod(g, per);
    let bandc = k.u(band);
    let first = k.imul(bi, bandc);
    let left = k.isub(mb, first);
    let short = k.ult(left, bandc);
    let h = k.select_u(short, left, bandc);
    let gn = k.udiv(rem, h);
    let i = k.umod(rem, h);
    let i = if order & GemmMem::SERPENTINE != 0 {
        let one = k.u(1);
        let zero = k.u(0);
        let odd = k.and(gn, one);
        let even = k.ieq(odd, zero);
        let h1 = k.isub(h, one);
        let back = k.isub(h1, i);
        k.select_u(even, i, back)
    } else {
        i
    };
    (k.iadd(first, i), gn)
}

/// [`gemm_q4_khr_seg`] with its operands laid out as `mem` says. Packed operands exclude `seg` and int8 weights.
#[allow(clippy::too_many_arguments)]
pub fn gemm_q4_khr_mem(kdim: u32, n: u32, out: Out, sg: u32, sgm: u32, sgn: u32, tm: u32, tn: u32, ks: u32, stages: u32, m_first: bool, abl: u32, tile: (u32, u32), ax: u32, rs: u32, w8: bool, seg: u32, mem: GemmMem) -> Emitted {
    gemm_q4_khr_mapped(kdim,n,out,sg,sgm,sgn,tm,tn,ks,stages,m_first,abl,tile,ax,rs,w8,seg,mem,false)
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q4_khr_mapped(kdim: u32, n: u32, out: Out, sg: u32, sgm: u32, sgn: u32, tm: u32, tn: u32, ks: u32, stages: u32, m_first: bool, abl: u32, tile: (u32, u32), ax: u32, rs: u32, w8: bool, seg: u32, mem: GemmMem, mapped: bool) -> Emitted {
    // Only the weight rows (wn0, including the expert) are tiled.
    // The activation row offsets need not be multiples of the M tile.
    let tiled_seg = mapped && mem.w && mem.s && !mem.x && mem.order == 0 && mem.split == 0;
    assert!(mem == GemmMem::default() || (!w8 && (seg == 0 || tiled_seg)), "q4 KHR GEMM: invalid segmented memory layout");
    let split = mem.split.max(1);
    assert!(kdim.is_multiple_of(split * 32 * ks), "q4 KHR GEMM: K {kdim} in {split} slices of whole stages");
    let klen = kdim / split;
    // `ax`: 0 the activations per row, else per block of `32·ax` (1 or 2; the blocks of 32 of a group of `ax` summed with
    // their weights' scales, then the group's activation scale once).
    let axg = ax.max(1);
    let ax = ax != 0;
    assert!(axg <= 2 && ks.is_multiple_of(axg), "q4 KHR GEMM: activations per {} with {ks} blocks a stage", 32 * axg);
    let xks = ks / axg;
    let (rt, kt) = tile;
    let k16 = kt == 16;
    let (bm, bn) = (sgm * tm * rt, sgn * tn * 16);
    let wg = sgm * sgn * sg;
    let bk = 32 * ks;
    let vpr = bk / 16;
    let stride = vpr + 1;
    let per_lane = rt * 16 / sg;
    assert!((sg == 16 || sg == 32) && 2 * rt <= sg && wg >= 64 && (rt, kt) != (8, 16) && ks.is_multiple_of(2) && kdim.is_multiple_of(bk) && n.is_multiple_of(bn) && (bm * vpr).is_multiple_of(wg) && bn * ks / 2 <= wg, "q4 KHR GEMM: K {kdim}, N {n}, tile {bm}x{bn}x{bk}, wg {wg}, sg {sg}, int8 tile {rt}x{kt}");
    let mut k = Kernel::new(wg, sg);
    let state = k.buffer(0, Elem::U32);
    let w4 = k.buffer(1, Elem::UVec4);
    let x4 = k.buffer(2, Elem::UVec4);
    let y = k.buffer(3, Elem::UVec4);
    let xs = k.buffer(4, Elem::F32);
    let ws = k.buffer(5, Elem::U32);
    let a_words = bm * stride;
    let b_words = bn * stride;
    let stage_words = a_words + b_words;
    let sh = k.shared_vec4(stages * stage_words);
    let scs = k.shared(stages * ks * bn, true);
    // `rs` 3: `−1.5·2^23·d` of each weights' scale, laid out as `scs`.
    let ncs = if rs == 3 { Some(k.shared(stages * ks * bn, true)) } else { None };
    let xsc = if ax { Some(k.shared(stages * xks * bm, true)) } else { None };
    assert!(sgm * sgn * 80 + 64 <= stages * stage_words && (stages == 1 || stages == 2));
    let ta = k.coopmat_type_scoped(CoopElem::U8, rt, kt, 0, false);
    let tb = k.coopmat_type_scoped(CoopElem::U8, kt, 16, 1, false);
    let tc = k.coopmat_type_scoped(CoopElem::U32, rt, 16, 2, false);
    let tf = k.coopmat_type_scoped(CoopElem::F32, rt, 16, 2, false);
    let segs = if seg > 0 { Some(k.buffer(6, Elem::U32)) } else { None };
    let m = rows(&mut k, state);
    let g = k.flat_group();
    // Split-K: the slice, then the output tile within it (each slice walks the tiles in the order of the plain GEMM).
    let (g, sp) = if split > 1 {
        let bmc = k.u(bm);
        let bm1 = k.u(bm - 1);
        let mt = k.iadd(m, bm1);
        let mt = k.udiv(mt, bmc);
        let nt = k.u(n / bn);
        let t = k.imul(mt, nt);
        let sp = k.udiv(g, t);
        (k.umod(g, t), Some(sp))
    } else {
        (g, None)
    };
    let (m, m0, n0, wn0) = match segs {
        None => {
            let (gm, gn) = if mem.order & 0xFFFF != 0 { tile_banded(&mut k, g, m, bm, n / bn, mem.order) } else { tile_of(&mut k, g, m, bm, n / bn, m_first) };
            let bmc = k.u(bm);
            let bnc = k.u(bn);
            let m0 = k.imul(gm, bmc);
            let n0 = k.imul(gn, bnc);
            (m, m0, n0, n0)
        }
        Some(sb) if mapped => {
            // The row tile table is shared between Gate+Up and Down.
            let nt = k.u(n / bn);
            let tile = k.udiv(g, nt);
            let gn = k.umod(g, nt);
            let last = k.u(3 * seg - 1);
            let total = k.ld(sb, last);
            let valid = k.ult(tile, total);
            let zero = k.u(0);
            let one = k.u(1);
            let outside = k.select_u(valid, zero, one);
            let gone = k.ieq(outside, one);
            k.return_if(gone);
            let table = k.u(3 * seg);
            let two = k.u(2);
            let pair = k.imul(tile, two);
            let at = k.iadd(pair, table);
            let e = k.ld(sb, at);
            let next = k.iadd(at, one);
            let gm = k.ld(sb, next);
            let off = k.ld(sb, e);
            let sc = k.u(seg);
            let ci = k.iadd(sc, e);
            let count = k.ld(sb, ci);
            let end = k.iadd(off, count);
            let bm0 = k.u(bm);
            let bn0 = k.u(bn);
            let r = k.imul(gm, bm0);
            let m0 = k.iadd(off, r);
            let n0 = k.imul(gn, bn0);
            let nc = k.u(n);
            let w = k.imul(e, nc);
            let wn0 = k.iadd(w, n0);
            (end, m0, n0, wn0)
        }
        Some(sb) => {
            // Segment, row tile, column tile; the rows absolute in the packed X and Y, the weights' rows past the segment's expert.
            let bmc = k.u(bm);
            let bnc = k.u(bn);
            let bm1 = k.u(bm - 1);
            let mt = k.iadd(m, bm1);
            let mt = k.udiv(mt, bmc);
            let nt = k.u(n / bn);
            let per = k.imul(mt, nt);
            let e = k.udiv(g, per);
            let rem = k.umod(g, per);
            let gm = k.udiv(rem, nt);
            let gn = k.umod(rem, nt);
            let off = k.ld(sb, e);
            let sc = k.u(seg);
            let ci = k.iadd(sc, e);
            let cnt = k.ld(sb, ci);
            let r0 = k.imul(gm, bmc);
            let inside = k.ult(r0, cnt);
            let (t, f) = (k.u(1), k.u(0));
            let keep = k.select_u(inside, t, f);
            let gone = k.ieq(keep, f);
            k.return_if(gone);
            let end = k.iadd(off, cnt);
            let m0 = k.iadd(off, r0);
            let n0 = k.imul(gn, bnc);
            let nc = k.u(n);
            let wr = k.imul(e, nc);
            let wn0 = k.iadd(wr, n0);
            (end, m0, n0, wn0)
        }
    };
    let lid = k.local_id();
    let sgid = k.subgroup_id();
    let sgnc = k.u(sgn);
    let sm = k.udiv(sgid, sgnc);
    let sn = k.umod(sgid, sgnc);
    let lr0 = {
        let c = k.u(tm * rt);
        k.imul(sm, c)
    };
    let lc0 = {
        let c = k.u(tn * 16);
        k.imul(sn, c)
    };
    let zero_u = k.u(0);
    let kv = k.u(kdim / 16);
    let kq = k.u(kdim / 32);
    let kw = k.u(kdim / 64);
    let one_c = k.u(1);
    let last_row = k.isub(m, one_c);
    let vprc = k.u(vpr);
    let ksc = k.u(ks);
    let kshc = k.u(ks / 2);
    // The global loads of a stage: A (`uvec4` of activation bytes), B (`uvec4` of 32 nibbles, two `uvec4` of s8 in the stage),
    // S (`u32`, two f16 scales).
    #[derive(Clone, Copy, PartialEq)]
    enum L {
        A,
        B,
        B8,
        S,
        X,
    }
    let a_loads = bm * vpr / wg;
    // Q4_0: one `uvec4` a column and block; int8 (`w8`): two, each a load of its own (`L::B8`, `bn · 2ks` of them).
    let b_elems = if w8 { bn * vpr } else { bn * ks };
    let b_loads = b_elems.div_ceil(wg);
    let mut loads = Vec::new();
    for i in 0..a_loads + b_loads {
        let kind = if i < a_loads { L::A } else if w8 { L::B8 } else { L::B };
        let off = k.u(i * wg);
        let e = k.iadd(lid, off);
        if kind == L::A {
            let r = k.udiv(e, vprc);
            let c = k.umod(e, vprc);
            let row = k.iadd(m0, r);
            let over = k.ult(last_row, row);
            let row = k.select_u(over, last_row, row);
            let at = k.imul(row, kv);
            let at = k.iadd(at, c);
            let at = if mem.x {
                // `m0` is a multiple of `bm`: the tile's first stage at `m0 · k/16`, its elements in a run.
                let base = k.imul(m0, kv);
                k.iadd(base, e)
            } else {
                at
            };
            let stc = k.u(stride);
            let dst = k.imul(r, stc);
            let dst = k.iadd(dst, c);
            loads.push((kind, at, dst));
        } else if kind == L::B8 {
            // Threads past the end of B repeat its last element; `uvec4` `c` of row `r` of the stage, `c` of the row's K step.
            let sub = k.u(a_loads * wg);
            let e = k.isub(e, sub);
            let last = k.u(b_elems - 1);
            let over = k.ult(last, e);
            let e = k.select_u(over, last, e);
            let r = k.udiv(e, vprc);
            let c = k.umod(e, vprc);
            let row = k.iadd(wn0, r);
            let at = k.imul(row, kv);
            let at = k.iadd(at, c);
            let stc = k.u(stride);
            let dst = k.imul(r, stc);
            let dst = k.iadd(dst, c);
            let ao = k.u(a_words);
            let dst = k.iadd(dst, ao);
            loads.push((kind, at, dst));
        } else {
            // Threads past the end of B repeat its last element (the same bytes to the same place).
            let sub = k.u(a_loads * wg);
            let e = k.isub(e, sub);
            let last = k.u(bn * ks - 1);
            let over = k.ult(last, e);
            let e = k.select_u(over, last, e);
            let r = k.udiv(e, ksc);
            let c = k.umod(e, ksc);
            let row = k.iadd(wn0, r);
            let at = k.imul(row, kq);
            let at = k.iadd(at, c);
            let at = if mem.w {
                let base = k.imul(wn0, kq);
                k.iadd(base, e)
            } else {
                at
            };
            let stc = k.u(stride);
            let dst = k.imul(r, stc);
            let two = k.u(2);
            let c2 = k.imul(c, two);
            let dst = k.iadd(dst, c2);
            let ao = k.u(a_words);
            let dst = k.iadd(dst, ao);
            loads.push((kind, at, dst));
        }
    }
    {
        // One `u32` (two scales) per column and pair of blocks; invocations past the end repeat the last.
        let last = k.u(bn * ks / 2 - 1);
        let over = k.ult(last, lid);
        let e = k.select_u(over, last, lid);
        let r = k.udiv(e, kshc);
        let c = k.umod(e, kshc);
        let row = k.iadd(wn0, r);
        let at = k.imul(row, kw);
        let at = k.iadd(at, c);
        let at = if mem.s {
            let base = k.imul(wn0, kw);
            k.iadd(base, e)
        } else {
            at
        };
        // The f32 of block `2c` at `2c·bn + r`, of block `2c + 1` one `bn` further.
        let two_bn = k.u(2 * bn);
        let dst = k.imul(c, two_bn);
        let dst = k.iadd(dst, r);
        loads.push((L::S, at, dst));
    }
    if ax && abl & 64 == 0 {
        // The activations' scales of the stage: `bm` rows × `ks` blocks, row `r` of block `c` at `c·bm + r`; consecutive
        // invocations take consecutive rows of a chunk of 16 (64 contiguous bytes of `xs`, [`ax_scale_at`]), then the chunk's
        // next block, then the next chunk. Invocations past the end repeat the last, rows past `m` read the last row.
        for i in 0..(bm * xks).div_ceil(wg) {
            let off = k.u(i * wg);
            let e = k.iadd(lid, off);
            let last = k.u(bm * xks - 1);
            let over = k.ult(last, e);
            let e = k.select_u(over, last, e);
            let per_chunk = k.u(16 * xks);
            let chunk = k.udiv(e, per_chunk);
            let within = k.umod(e, per_chunk);
            let sixteen = k.u(16);
            let c = k.udiv(within, sixteen);
            let rr = k.umod(within, sixteen);
            let r = k.imul(chunk, sixteen);
            let r = k.iadd(r, rr);
            let row = k.iadd(m0, r);
            let over = k.ult(last_row, row);
            let row = k.select_u(over, last_row, row);
            let four = k.u(4);
            let rch = k.shr(row, four);
            let cw = k.u(16 * (kdim / (32 * axg)));
            let at = k.imul(rch, cw);
            let m15 = k.u(15);
            let rlo = k.and(row, m15);
            let at = k.iadd(at, rlo);
            let c16 = k.imul(c, sixteen);
            let at = k.iadd(at, c16);
            let bmc2 = k.u(bm);
            let dst = k.imul(c, bmc2);
            let dst = k.iadd(dst, r);
            loads.push((L::X, at, dst));
        }
    }
    // Split-K: every load starts at its slice's first stage, the same steps as the loop's prefetch below.
    if let Some(sp) = sp {
        let kl = k.u(klen);
        let kb = k.imul(sp, kl);
        let bmc = k.u(bm);
        let bnc = k.u(bn);
        let c16 = k.u(16);
        let c32 = k.u(32);
        let c64 = k.u(64);
        let ka = k.udiv(kb, c16);
        let ka = if mem.x { k.imul(ka, bmc) } else { ka };
        let kq_ = k.udiv(kb, c32);
        let kq_ = if mem.w { k.imul(kq_, bnc) } else { kq_ };
        let ks_ = k.udiv(kb, c64);
        let ks_ = if mem.s { k.imul(ks_, bnc) } else { ks_ };
        let kx = {
            let g = k.u(32 * axg);
            let b = k.udiv(kb, g);
            k.imul(b, c16)
        };
        for l in loads.iter_mut() {
            let step = match l.0 {
                L::A | L::B8 => ka,
                L::B => kq_,
                L::X => kx,
                L::S => ks_,
            };
            l.1 = k.iadd(l.1, step);
        }
    }
    let m0f = k.u(0x0F0F_0F0F);
    let m08 = k.u(0x0808_0808);
    let c1e = k.u(0x1E);
    let four_c = k.u(4);
    let sign_bits = k.u(0x8080_8080);
    let bnc_s = k.u(bn);
    let ks_bn = k.u(ks * bn);
    let ks_bm = k.u(xks * bm);
    let neg_magic = k.f(-12_582_912.0);
    // Writes a loaded value into stage `off` (in `uvec4` of `sh`; `soff` in f32 of `scs`, `xoff` in f32 of `xsc`).
    let put = |k: &mut Kernel, kind: L, v: Word, dst: Word, off: Word, soff: Word, xoff: Word| match kind {
        L::A | L::B8 => {
            let c: Vec<Word> = (0..4)
                .map(|i| {
                    let x = k.comp(v, i);
                    k.xor(x, sign_bits)
                })
                .collect();
            let c = k.uvec4([c[0], c[1], c[2], c[3]]);
            let at = k.iadd(dst, off);
            k.sst(sh, at, c);
        }
        L::B => {
            // Each word: four weights in the low nibbles, four in the high ones; a nibble's sign bit spread over its byte.
            let mut out = Vec::with_capacity(8);
            for i in 0..4 {
                let wd = k.comp(v, i);
                let lo = k.and(wd, m0f);
                let t = k.shr(wd, four_c);
                let hi = k.and(t, m0f);
                for x in [lo, hi] {
                    let sb = k.and(x, m08);
                    let sb = k.imul(sb, c1e);
                    out.push(k.or(x, sb));
                }
            }
            let v0 = k.uvec4([out[0], out[1], out[2], out[3]]);
            let v1 = k.uvec4([out[4], out[5], out[6], out[7]]);
            let at = k.iadd(dst, off);
            k.sst(sh, at, v0);
            let at1 = k.iadd(at, one_c);
            k.sst(sh, at1, v1);
        }
        L::S => {
            let lo = k.half_to_f(v);
            let sixteen = k.u(16);
            let hw = k.shr(v, sixteen);
            let hi = k.half_to_f(hw);
            let at = k.iadd(dst, soff);
            k.sst(scs, at, lo);
            let at1 = k.iadd(at, bnc_s);
            k.sst(scs, at1, hi);
            if let Some(ncs) = ncs {
                let nlo = k.fmul(lo, neg_magic);
                let nhi = k.fmul(hi, neg_magic);
                k.sst(ncs, at, nlo);
                k.sst(ncs, at1, nhi);
            }
        }
        L::X => {
            let at = k.iadd(dst, xoff);
            k.sst(xsc.expect("ax"), at, v);
        }
    };
    let zero_v = k.uvec4([zero_u; 4]);
    let zero_f0 = k.f(0.0);
    let regs: Vec<_> = loads
        .iter()
        .map(|&(kind, _, _)| match kind {
            L::S => k.var_u32(zero_u),
            L::X => k.var_f32(zero_f0),
            _ => k.var_uvec4(zero_v),
        })
        .collect();
    let zero_c = k.coopmat_fill(tc, CoopElem::U32, 0.0);
    // `0x4B400000`, the f32 bits of 1.5·2^23 (exact as an f32 constant).
    let magic_c = k.coopmat_fill(tc, CoopElem::U32, 1_262_485_504.0);
    let zero_f = k.f(0.0);
    let accs: Vec<_> = (0..tm * tn * per_lane).map(|_| k.var_f32(zero_f)).collect();
    let iaccs: Vec<_> = if abl & 1 != 0 { (0..tm * tn).map(|_| k.var_of(tc, zero_c)).collect() } else { Vec::new() };
    let chains: Vec<_> = (0..tm * tn).map(|_| k.var_of(tc, magic_c)).collect();
    let zero_mf = k.coopmat_fill(tf, CoopElem::F32, 0.0);
    let maccs: Vec<_> = if rs == 2 { (0..tm * tn).map(|_| k.var_of(tf, zero_mf)).collect() } else { Vec::new() };
    // The chained accumulators restart every 64 blocks (Q4_0: a block sums at most 32·128·8), every 4 with int8 weights.
    let restart = ((if w8 { 4 } else { 64 }) / ks).max(1);
    let ld_of = |k: &mut Kernel, kind: L, at: Word| match kind {
        L::A => k.ld(x4, at),
        L::B | L::B8 => k.ld(w4, at),
        L::S => k.ld(ws, at),
        L::X => k.ld(xs, at),
    };
    // Prologue: stage 0.
    for &(kind, at, dst) in &loads {
        let v = ld_of(&mut k, kind, at);
        put(&mut k, kind, v, dst, zero_u, zero_u, zero_u);
    }
    k.barrier();
    let kc = k.u(klen);
    let bkc = k.u(bk);
    let last_k0 = k.u(klen - bk);
    let stage_c = k.u(stage_words);
    let stc = k.u(stride);
    let sixteen = k.u(16);
    let thirty_two = k.u(32);
    let sixty_four = k.u(64);
    let sg_a = k.imul(lr0, stc);
    let sg_b = k.imul(lc0, stc);
    let b_base = k.u(a_words);
    let magic_f = k.f(12_582_912.0);
    let it_var = k.var_u32(zero_u);
    k.for_(zero_u, kc, bkc, |k, k0| {
        let it = k.get(it_var);
        let one = k.u(1);
        let two_c = k.u(2);
        let cur = if stages == 2 { k.umod(it, two_c) } else { zero_u };
        let nxt = if stages == 2 { k.isub(one, cur) } else { zero_u };
        let it1 = k.iadd(it, one);
        k.set(it_var, it1);
        if abl & 16 == 0 {
            let rc = k.u(restart);
            let ph = k.umod(it, rc);
            let at0 = k.ieq(ph, zero_u);
            k.if_(at0, |k| {
                for &c in &chains {
                    k.set(c, magic_c);
                }
            });
        }
        // Prefetch the next stage (the last one re-reads itself: harmless).
        let k1 = k.iadd(k0, bkc);
        let over = k.ult(last_k0, k1);
        let k1 = k.select_u(over, last_k0, k1);
        let k1a = k.udiv(k1, sixteen);
        let k1b = k.udiv(k1, thirty_two);
        let k1s = k.udiv(k1, sixty_four);
        let (k1a, k1b, k1s) = {
            let bmc = k.u(bm);
            let bnc = k.u(bn);
            (
                if mem.x { k.imul(k1a, bmc) } else { k1a },
                if mem.w { k.imul(k1b, bnc) } else { k1b },
                if mem.s { k.imul(k1s, bnc) } else { k1s },
            )
        };
        let k1x = {
            let g = k.u(32 * axg);
            let b = k.udiv(k1, g);
            k.imul(b, sixteen)
        };
        for (idx, &(kind, at, _)) in loads.iter().enumerate() {
            let step = match kind {
                L::A | L::B8 => k1a,
                L::B => k1b,
                L::X => k1x,
                L::S => k1s,
            };
            let at = k.iadd(at, step);
            let v = ld_of(k, kind, at);
            k.set(regs[idx], v);
        }
        let cur_off = k.imul(cur, stage_c);
        let cur_soff = k.imul(cur, ks_bn);
        let cur_xoff = k.imul(cur, ks_bm);
        // Per block, its one product (or two with `k16`) as fragments of A and B.
        let subs = if k16 { 2 } else { 1 };
        let frags: Vec<Vec<(Vec<Word>, Vec<Word>)>> = (0..ks)
            .map(|kk| {
                (0..subs)
                    .map(|h| {
                let koff = k.u(kk * 2 + h);
                let a: Vec<_> = (0..tm)
                    .map(|i| {
                        let r = k.u(i * rt);
                        let r = k.imul(r, stc);
                        let at = k.iadd(sg_a, r);
                        let at = k.iadd(at, cur_off);
                        let at = k.iadd(at, koff);
                        k.coop_load_shared(ta, sh, at, false, stride)
                    })
                    .collect();
                let b: Vec<_> = (0..tn)
                    .map(|j| {
                        let c = k.u(j * 16);
                        let c = k.imul(c, stc);
                        let at = k.iadd(sg_b, c);
                        let at = k.iadd(at, cur_off);
                        let at = k.iadd(at, b_base);
                        let at = k.iadd(at, koff);
                        k.coop_load_shared(tb, sh, at, true, stride)
                    })
                    .collect();
                (a, b)
                    })
                    .collect()
            })
            .collect();
        // The s32 tiles of the K blocks: `abl` bit 4 issues every multiplication of a block before its rescales, bit 8 every
        // multiplication of the stage first; by default each tile is rescaled right after its multiplication.
        let mut pending: Vec<(usize, usize, usize, Word, Option<Word>)> = Vec::new();
        // The scales of a (block, column tile) are loaded once in the stage.
        let mut dms: std::collections::HashMap<(usize, usize), Vec<Word>> = std::collections::HashMap::new();
        // With `ax`, the activations' scales of a (block, row tile), once in the stage too.
        let mut dxs: std::collections::HashMap<(usize, usize), Vec<Word>> = std::collections::HashMap::new();
        // With `rs` 3, the `−1.5·2^23·d` of a (block, column tile), once in the stage.
        let mut dns: std::collections::HashMap<(usize, usize), Vec<Word>> = std::collections::HashMap::new();
        // With `axg` 2, a tile's sum over the blocks of its group so far (`Σ (block sum) · d`), per element.
        let mut us: std::collections::HashMap<(usize, usize), Vec<Word>> = std::collections::HashMap::new();
        let rescale = |k: &mut Kernel, pend: &mut Vec<(usize, usize, usize, Word, Option<Word>)>, dms: &mut std::collections::HashMap<(usize, usize), Vec<Word>>, dxs: &mut std::collections::HashMap<(usize, usize), Vec<Word>>, dns: &mut std::collections::HashMap<(usize, usize), Vec<Word>>, us: &mut std::collections::HashMap<(usize, usize), Vec<Word>>| {
            for (kk, i, j, t, prev) in pend.drain(..) {
                if rs == 2 {
                    let so = k.u(kk as u32 * bn + j as u32 * 16);
                    let so = k.iadd(so, cur_soff);
                    let so = k.iadd(so, lc0);
                    let mut sm = k.coop_load_shared(tf, scs, so, false, 0);
                    if let Some(xsc) = xsc {
                        let xo = k.u((kk as u32 / axg) * bm + i as u32 * rt);
                        let xo = k.iadd(xo, cur_xoff);
                        let xo = k.iadd(xo, lr0);
                        let xm = k.coop_load_shared(tf, xsc, xo, true, 0);
                        sm = k.coop_mul(tf, sm, xm);
                    }
                    let d = k.coop_isub(tc, t, prev.unwrap_or(magic_c));
                    let df = k.coop_s2f(tf, d);
                    let p = k.coop_mul(tf, df, sm);
                    let mv = maccs[i * tn as usize + j];
                    let a0 = k.get(mv);
                    let a1 = k.coop_add(tf, a0, p);
                    k.set(mv, a1);
                    continue;
                }
                if abl & 512 != 0 {
                    dxs.remove(&(kk / axg as usize, i));
                }
                let xv = xsc.filter(|_| abl & 160 == 0).map(|xsc| {
                    dxs.entry((kk / axg as usize, i))
                        .or_insert_with(|| {
                            // The block's scales of the tile's `rt` rows, every column the same (column-major, stride 0).
                            let so = k.u((kk as u32 / axg) * bm + i as u32 * rt);
                            let so = k.iadd(so, cur_xoff);
                            let so = k.iadd(so, lr0);
                            let dm = k.coop_load_shared(tc, xsc, so, true, 0);
                            (0..per_lane)
                                .map(|e| {
                                    let v = k.coop_elem_u32(dm, e);
                                    k.bits_to_f(v)
                                })
                                .collect()
                        })
                        .clone()
                });
                let sv = dms
                    .entry((kk, j))
                    .or_insert_with(|| {
                        if abl & 2 != 0 {
                            return (0..per_lane).map(|_| k.f(1.0)).collect();
                        }
                        // The block's scales of the tile's 16 columns, every row the same (stride 0): element `e` is its column's.
                        let so = k.u(kk as u32 * bn + j as u32 * 16);
                        let so = k.iadd(so, cur_soff);
                        let so = k.iadd(so, lc0);
                        let dm = k.coop_load_shared(tc, scs, so, false, 0);
                        (0..per_lane)
                            .map(|e| {
                                let v = k.coop_elem_u32(dm, e);
                                k.bits_to_f(v)
                            })
                            .collect()
                    })
                    .clone();
                let nv = ncs.map(|ncs| {
                    dns.entry((kk, j))
                        .or_insert_with(|| {
                            let so = k.u(kk as u32 * bn + j as u32 * 16);
                            let so = k.iadd(so, cur_soff);
                            let so = k.iadd(so, lc0);
                            let dm = k.coop_load_shared(tc, ncs, so, false, 0);
                            (0..per_lane)
                                .map(|e| {
                                    let v = k.coop_elem_u32(dm, e);
                                    k.bits_to_f(v)
                                })
                                .collect()
                        })
                        .clone()
                });
                for e in 0..per_lane as usize {
                    let v = k.coop_elem_u32(t, e as u32);
                    let first = kk % axg as usize == 0;
                    let last = kk % axg as usize == axg as usize - 1;
                    if let Some(nv) = &nv {
                        let fv = k.bits_to_f(v);
                        let g = k.fma(fv, sv[e], nv[e]);
                        let g = if first { g } else { k.fadd(us[&(i, j)][e], g) };
                        if !last {
                            us.entry((i, j)).or_insert_with(|| vec![g; per_lane as usize])[e] = g;
                            continue;
                        }
                        let acc = accs[(i * tn as usize + j) * per_lane as usize + e];
                        let a0 = k.get(acc);
                        let a1 = match &xv {
                            Some(xv) => k.fma(g, xv[e], a0),
                            None => k.fadd(a0, g),
                        };
                        k.set(acc, a1);
                        continue;
                    }
                    let f = if rs == 1 {
                        let pv = match prev {
                            Some(p) => k.coop_elem_u32(p, e as u32),
                            None => k.u(0x4B40_0000),
                        };
                        let d = k.isub(v, pv);
                        k.s2f(d)
                    } else {
                        k.bits_to_f(v)
                    };
                    let f = if rs == 1 {
                        f
                    } else {
                        match prev {
                        Some(p) => {
                            let pv = k.coop_elem_u32(p, e as u32);
                            let pf = k.bits_to_f(pv);
                            k.fsub(f, pf)
                        }
                        None => k.fsub(f, magic_f),
                        }
                    };
                    if axg > 1 {
                        let u = if first { k.fmul(f, sv[e]) } else { k.fma(f, sv[e], us[&(i, j)][e]) };
                        if !last {
                            us.entry((i, j)).or_insert_with(|| vec![u; per_lane as usize])[e] = u;
                            continue;
                        }
                        let acc = accs[(i * tn as usize + j) * per_lane as usize + e];
                        let a0 = k.get(acc);
                        let a1 = match &xv {
                            Some(xv) => k.fma(u, xv[e], a0),
                            None => k.fadd(a0, u),
                        };
                        k.set(acc, a1);
                        continue;
                    }
                    let acc = accs[(i * tn as usize + j) * per_lane as usize + e];
                    let a0 = k.get(acc);
                    let s = match &xv {
                        Some(xv) => k.fmul(sv[e], xv[e]),
                        None if ax && abl & 128 != 0 => k.fmul(sv[e], sv[e]),
                        None => sv[e],
                    };
                    let a1 = k.fma(f, s, a0);
                    k.set(acc, a1);
                }
            }
        };
        let mul = |k: &mut Kernel, fr: &[(Vec<Word>, Vec<Word>)], i: usize, j: usize, c: Word| fr.iter().fold(c, |c, (a, b)| k.coop_muladd_signed(tc, a[i], b[j], c));
        for (kk, fr) in frags.iter().enumerate() {
            if abl & 1 != 0 {
                for i in 0..tm as usize {
                    for j in 0..tn as usize {
                        let v = iaccs[i * tn as usize + j];
                        let c = k.get(v);
                        let c = mul(k, fr, i, j, c);
                        k.set(v, c);
                    }
                }
                continue;
            }
            let order: Vec<(usize, usize)> = if abl & 256 != 0 {
                (0..tm as usize).flat_map(|i| (0..tn as usize).map(move |j| (i, j))).collect()
            } else {
                (0..tn as usize).flat_map(|j| (0..tm as usize).map(move |i| (i, j))).collect()
            };
            // With activations per 64 (`axg` 2), a tile's blocks of the stage one after the other (their sum held until the
            // group's last block), so the tiles run (row tile, column tile) outer, block inner: emitted once, at `kk` 0.
            let seq: Vec<(usize, usize, usize)> = if axg == 1 {
                order.iter().map(|&(i, j)| (kk, i, j)).collect()
            } else if kk == 0 {
                order.iter().flat_map(|&(i, j)| (0..ks as usize).map(move |b| (b, i, j))).collect()
            } else {
                Vec::new()
            };
            for (kk, i, j) in seq {
                let fr = &frags[kk];
                {
                    if abl & 16 != 0 || rs == 3 {
                        let t = mul(k, fr, i, j, magic_c);
                        pending.push((kk, i, j, t, None));
                    } else {
                        let ch = chains[i * tn as usize + j];
                        let prev = k.get(ch);
                        let t = mul(k, fr, i, j, prev);
                        k.set(ch, t);
                        pending.push((kk, i, j, t, Some(prev)));
                    }
                    if abl & 12 == 0 {
                        rescale(k, &mut pending, &mut dms, &mut dxs, &mut dns, &mut us);
                    }
                }
            }
            if abl & 4 != 0 {
                rescale(k, &mut pending, &mut dms, &mut dxs, &mut dns, &mut us);
            }
        }
        rescale(k, &mut pending, &mut dms, &mut dxs, &mut dns, &mut us);
        if stages == 1 {
            k.barrier();
        }
        let nxt_off = k.imul(nxt, stage_c);
        let nxt_soff = k.imul(nxt, ks_bn);
        let nxt_xoff = k.imul(nxt, ks_bm);
        for (idx, &(kind, _, dst)) in loads.iter().enumerate() {
            let v = k.get(regs[idx]);
            put(k, kind, v, dst, nxt_off, nxt_soff, nxt_xoff);
        }
        k.barrier();
    });
    // Epilogue: each tile's f32 into the subgroup's scratch (rows padded to 20 words) at the elements' places, then a lane below
    // `2·rt` owns row `lane % rt` and eight columns, scaled by the row's `sx` and stored as one `uvec4` of f16.
    let lane = k.lane();
    let scr_base = {
        let c = k.u(16 * 5);
        k.imul(sgid, c)
    };
    let two = k.u(2);
    let one = k.u(1);
    let five = k.u(5);
    let rt_c = k.u(rt);
    let eight_c = k.u(8);
    let lrow = k.umod(lane, rt_c);
    let lhalf = k.udiv(lane, rt_c);
    let two_rt = k.u(2 * rt);
    let lane_on = k.ult(lane, two_rt);
    let n8 = k.u(n / 8);
    let three = k.u(3);
    // Where this invocation's accumulator elements sit: a 16×16 matrix of `16·row + col` past the scratch, loaded (its first `rt`
    // rows) and read back.
    let (rows_e, cols_e) = {
        let tbl = k.u(sgm * sgn * 80);
        let c64 = k.u(64);
        let is_t = k.ult(lid, c64);
        k.if_(is_t, |k| {
            let four = k.u(4);
            let sixteen = k.u(16);
            let r = k.udiv(lid, four);
            let c = k.umod(lid, four);
            let b = k.imul(r, sixteen);
            let c4 = k.imul(c, four);
            let b = k.iadd(b, c4);
            let v: Vec<_> = (0..4)
                .map(|i| {
                    let ic = k.u(i);
                    k.iadd(b, ic)
                })
                .collect();
            let v = k.uvec4([v[0], v[1], v[2], v[3]]);
            let at = k.iadd(tbl, lid);
            k.sst(sh, at, v);
        });
        k.barrier();
        let idx = k.coop_load_shared(tc, sh, tbl, false, 4);
        let m15 = k.u(15);
        let four = k.u(4);
        let mut rs = Vec::new();
        let mut cs = Vec::new();
        for e in 0..per_lane {
            let v = k.coop_elem_u32(idx, e);
            rs.push(k.shr(v, four));
            cs.push(k.and(v, m15));
        }
        (rs, cs)
    };
    let e_at: Vec<(Word, Word)> = (0..per_lane as usize)
        .map(|e| {
            let r = k.imul(rows_e[e], five);
            let q = k.shr(cols_e[e], two);
            let at = k.iadd(r, q);
            let at = k.iadd(at, scr_base);
            let comp = k.and(cols_e[e], three);
            (at, comp)
        })
        .collect();
    for i in 0..tm {
        for j in 0..tn {
            let ic = if abl & 1 != 0 { Some(k.get(iaccs[(i * tn + j) as usize])) } else { None };
            for e in 0..per_lane as usize {
                let a = if let Some(ic) = ic {
                    let v = k.coop_elem_u32(ic, e as u32);
                    k.s2f(v)
                } else if rs == 2 {
                    let mv = k.get(maccs[(i * tn + j) as usize]);
                    k.coop_elem_f32(mv, e as u32)
                } else {
                    let acc = accs[((i * tn + j) * per_lane) as usize + e];
                    k.get(acc)
                };
                let bits = k.f_to_bits(a);
                k.sst_comp(sh, e_at[e].0, e_at[e].1, bits);
            }
            k.sg_barrier();
            let ro = k.u(i * rt);
            let row = k.iadd(m0, lr0);
            let row = k.iadd(row, ro);
            let row = k.iadd(row, lrow);
            let inside = k.ult(row, m);
            let inside = if 2 * rt < sg { k.land(inside, lane_on) } else { inside };
            k.if_(inside, |k| {
                let sx = if ax {
                    k.f(1.0)
                } else {
                    let ri = k.imul(row, two);
                    k.ld(xs, ri)
                };
                let at0 = k.imul(lrow, five);
                let at0 = k.iadd(at0, scr_base);
                let lh2 = k.imul(lhalf, two);
                let at0 = k.iadd(at0, lh2);
                let v0 = k.sld(sh, at0);
                let at1 = k.iadd(at0, one);
                let v1 = k.sld(sh, at1);
                let vs: Vec<Word> = (0..8usize)
                    .map(|c| {
                        let acc = k.comp(if c < 4 { v0 } else { v1 }, (c % 4) as u32);
                        let d = k.bits_to_f(acc);
                        k.fmul(sx, d)
                    })
                    .collect();
                let yr = k.imul(row, n8);
                let co = k.u(j * 2);
                let cb = k.udiv(lc0, eight_c);
                let n08 = k.udiv(n0, eight_c);
                let cb = k.iadd(cb, n08);
                let cb = k.iadd(cb, co);
                let cb = k.iadd(cb, lhalf);
                let at = k.iadd(yr, cb);
                match sp {
                    // The slice's partial sums, f32, at `[sp][m][n]`.
                    Some(sp) => {
                        let pm = k.imul(sp, m);
                        let pm = k.imul(pm, n8);
                        let at = k.iadd(at, pm);
                        store8(k, y, Out::F32, at, &vs);
                    }
                    None => store8(k, y, out, at, &vs),
                }
            });
            k.sg_barrier();
        }
    }
    let tag = format!("{}{}{}{}{}", if w8 { "_w8" } else { "" }, if !ax { String::new() } else if axg == 1 { "_ax".into() } else { format!("_ax{}", 32 * axg) }, if rs != 0 { format!("_rs{rs}") } else { String::new() }, if abl != 0 { format!("_abl{abl}") } else { String::new() }, out_tag(out));
    let tag = if mapped { format!("{tag}_seg{seg}_map") } else if seg > 0 { format!("{tag}_seg{seg}") } else { tag };
    done(format!("gemm_q4khr_{kdim}x{n}_{sgm}x{sgn}_{tm}x{tn}_k{ks}s{stages}_r{rt}{}{tag}", if m_first { "_mf" } else { "" }) + &mem.tag(), k, 6 + (seg > 0) as u32)
}

/// The sum of a split-K GEMM's `split` partial f32 outputs `[split][m][n]` (binding 1, `uvec4`), slice 0 first then each
/// next one added in order, stored as `out` into binding 2 (`[m][n/8]` `uvec4` of halves, `[m][n/4]` with [`Out::F32`]).
/// Bindings `state, partial, y`; one invocation per eight outputs, groups `ceil(m · n / 8 / 256)`.
pub fn gemm_splitk_reduce(n: u32, out: Out, split: u32) -> Emitted {
    assert!(split >= 2 && n.is_multiple_of(8));
    // No subgroup operation: 32 lanes, which every device of the engine offers (Intel's Xe2 has no 64).
    let mut k = Kernel::new(256, 32);
    let state = k.buffer(0, Elem::U32);
    let p = k.buffer(1, Elem::UVec4);
    let y = k.buffer(2, Elem::UVec4);
    let m = rows(&mut k, state);
    let t = k.global_id();
    let n8 = k.u(n / 8);
    let total = k.imul(m, n8);
    let inside = k.ult(t, total);
    k.if_(inside, |k| {
        let two = k.u(2);
        let one = k.u(1);
        let mut acc: Vec<Word> = Vec::new();
        for s in 0..split {
            let sc = k.u(s);
            let o = k.imul(sc, total);
            let at = k.iadd(o, t);
            let a0 = k.imul(at, two);
            let a1 = k.iadd(a0, one);
            let v0 = k.ld(p, a0);
            let v1 = k.ld(p, a1);
            for c in 0..8u32 {
                let w = k.comp(if c < 4 { v0 } else { v1 }, c % 4);
                let f = k.bits_to_f(w);
                if s == 0 {
                    acc.push(f);
                } else {
                    acc[c as usize] = k.fadd(acc[c as usize], f);
                }
            }
        }
        store8(k, y, out, t, &acc);
    });
    done(format!("gemm_splitk_reduce_{n}_s{split}{}", out_tag(out)), k, 3)
}

/// The name suffix of an int8 GEMM's output (none for the f16 store, the names Gemma's kernels always had).
fn out_tag(out: Out) -> &'static str {
    match out {
        Out::Bf16 => "",
        Out::F32 => "_f32",
        Out::Residual => "_res",
    }
}

/// The int8 GEMMs' store of eight consecutive outputs `vs` of a row, `at` their `uvec4` of eight halves in `y` (`[m][n/8]`):
/// [`Out::Bf16`] packs them as f16 pairs (the store these kernels always had: IEEE f16, the f16 build's 16-bit format);
/// [`Out::Residual`] adds them into the 16-bit values there with the roundings of [`gemm_coop`], `h(y + h(acc))`; [`Out::F32`]
/// writes the f32 as two `uvec4` (`y` is then `[m][n/4]`).
fn store8(k: &mut Kernel, y: Buf, out: Out, at: Word, vs: &[Word]) {
    match out {
        Out::Bf16 => {
            let w: Vec<Word> = (0..4).map(|p| k.pack_half2(vs[2 * p], vs[2 * p + 1])).collect();
            let packed = k.uvec4([w[0], w[1], w[2], w[3]]);
            k.st(y, at, packed);
        }
        Out::Residual => {
            let old = k.ld(y, at);
            let sixteen = k.u(16);
            let mut w = Vec::with_capacity(4);
            for p in 0..4 {
                let ow = k.comp(old, p as u32);
                let olds = [k.lo_f(ow), k.hi_f(ow)];
                let mut h = [0; 2];
                for q in 0..2 {
                    let r = k.round_half(vs[2 * p + q]);
                    let sum = k.fadd(olds[q], r);
                    h[q] = k.f_to_half(sum);
                }
                let hi = k.shl(h[1], sixteen);
                w.push(k.or(h[0], hi));
            }
            let packed = k.uvec4([w[0], w[1], w[2], w[3]]);
            k.st(y, at, packed);
        }
        Out::F32 => {
            let two = k.u(2);
            let one = k.u(1);
            let a0 = k.imul(at, two);
            let a1 = k.iadd(a0, one);
            let b: Vec<Word> = vs.iter().map(|&v| k.f_to_bits(v)).collect();
            let v0 = k.uvec4([b[0], b[1], b[2], b[3]]);
            let v1 = k.uvec4([b[4], b[5], b[6], b[7]]);
            k.st(y, a0, v0);
            k.st(y, a1, v1);
        }
    }
}

/// Groups of [`gemm_u8`].
pub fn gemm_u8_groups(m: u32, n: u32, bm: u32, bn: u32) -> u32 {
    m.div_ceil(bm) * n.div_ceil(bn)
}

// ── Mamba2 (Granite 4) over the rows of a block ──────────────────────────────
//
// The decode's kernels (`kernels::mb_*`) row after row: the same operations, in the same order.

/// The causal conv with its biases over the rows, in order, then SiLU: one invocation per channel, its state in
/// registers for the block. Bindings `state, proj ([m][proj_width]), conv_state, conv_w, bias (f32)`; groups
/// `ceil(conv_dim / 256)`.
pub fn mb_conv_rows(s: DeltaShape, sg: u32) -> Emitted {
    let kk = s.conv;
    let mut k = Kernel::new(256, sg);
    let state = k.buffer(0, Elem::U32);
    let proj = k.buffer(1, Elem::Act);
    let st = k.buffer(2, Elem::Act);
    let w = k.buffer(3, Elem::U16);
    let bias = k.buffer(4, Elem::F32);
    let m = rows(&mut k, state);
    let c = k.global_id();
    let ch = k.u(s.conv_dim());
    let inside = k.ult(c, ch);
    k.if_(inside, |k| {
        let kc = k.u(kk);
        let base = k.imul(c, kc);
        let mut ws = Vec::new();
        let mut regs = Vec::new();
        for j in 0..kk {
            let jc = k.u(j);
            let at = k.iadd(base, jc);
            let wh = k.ld(w, at);
            ws.push(k.half_to_f(wh));
            let v = k.ld(st, at);
            regs.push(k.var_f32(v));
        }
        let b = k.ld(bias, c);
        let pw = k.u(s.proj_width());
        let zero = k.u(0);
        let one = k.u(1);
        k.for_(zero, m, one, |k, t| {
            let tr = k.imul(t, pw);
            let at = k.iadd(tr, c);
            let x = k.ld(proj, at);
            for j in 0..(kk - 1) as usize {
                let nxt = k.get(regs[j + 1]);
                k.set(regs[j], nxt);
            }
            k.set(regs[kk as usize - 1], x);
            let zero = k.f(0.0);
            let mut acc = zero;
            for j in 0..kk as usize {
                let v = k.get(regs[j]);
                let p = k.fmul(ws[j], v);
                acc = k.fadd(acc, p);
            }
            let acc = k.fadd(acc, b);
            let sgm = k.sigmoid(acc);
            let y = k.fmul(acc, sgm);
            k.st(proj, at, y);
        });
        for (j, &r) in regs.iter().enumerate() {
            let jc = k.u(j as u32);
            let at = k.iadd(base, jc);
            let v = k.get(r);
            k.st(st, at, v);
        }
    });
    done(format!("mb_conv_rows_{}x{kk}", s.conv_dim()), k, 5)
}

/// The step and its decay of every row (`kernels::mb_gates`): one group a row. Bindings `proj, a_log, dt_bias, gates
/// ([m][2·nv])`; groups `m`.
pub fn mb_gates_rows(s: DeltaShape, sg: u32) -> Emitted {
    let wg = 256;
    let mut k = Kernel::new(wg, sg);
    let proj = k.buffer(0, Elem::Act);
    let a_log = k.buffer(1, Elem::F32);
    let dt_bias = k.buffer(2, Elem::F32);
    let gates = k.buffer(3, Elem::Act);
    let row = k.flat_group();
    let lid = k.local_id();
    let pw = k.u(s.proj_width());
    let rbase = k.imul(row, pw);
    let two_nv = k.u(2 * s.v_heads);
    let gbase = k.imul(row, two_nv);
    let nv = k.u(s.v_heads);
    let step = k.u(wg);
    k.for_(lid, nv, step, |k, i| {
        let a_at = k.u(s.a_at());
        let ai = k.iadd(a_at, i);
        let ai = k.iadd(rbase, ai);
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
        let gi = k.iadd(gbase, i);
        k.st(gates, gi, dt);
        let di = k.iadd(gi, nv);
        k.st(gates, di, decay);
    });
    done(format!("mb_gates_rows_v{}", s.v_heads), k, 4)
}

/// The recurrence of one head over the rows, in order (`kernels::mb_recurrence` each row). Bindings `state, proj, gates,
/// rec_state, out ([m][value]), d (f32)`; groups `v_heads`.
pub fn mb_recurrence_rows(s: DeltaShape, sg: u32) -> Emitted {
    let (dk, dv) = (s.k_dim, s.v_dim);
    let mut k = Kernel::new(dv, sg);
    let state = k.buffer(0, Elem::U32);
    let proj = k.buffer(1, Elem::Act);
    let gates = k.buffer(2, Elem::Act);
    let st = k.buffer(3, Elem::State);
    let out = k.buffer(4, Elem::Act);
    let dskip = k.buffer(5, Elem::F32);
    let cs = k.shared(dk, true);
    let bs = k.shared(dk, true);
    let m = rows(&mut k, state);
    let h = k.flat_group();
    let j = k.local_id();
    let ratio = k.u(s.v_heads / s.k_heads);
    let kh = k.udiv(h, ratio);
    let dkc = k.u(dk);
    let dvc = k.u(dv);
    let key = k.u(s.key());
    let pw = k.u(s.proj_width());
    let value = k.u(s.value());
    let two_nv = k.u(2 * s.v_heads);
    let nv = k.u(s.v_heads);
    let dh = k.ld(dskip, h);
    let sbase = k.u(dk * dv);
    let sbase = k.imul(h, sbase);
    let sbase = k.iadd(sbase, j);
    let hv = k.imul(h, dvc);
    let zero_u = k.u(0);
    let one_u = k.u(1);
    k.for_(zero_u, m, one_u, |k, t| {
        let rbase = k.imul(t, pw);
        let gbase = k.imul(t, two_nv);
        let gi = k.iadd(gbase, h);
        let dt = k.ld(gates, gi);
        let di = k.iadd(gi, nv);
        let decay = k.ld(gates, di);
        let decay = if crate::spv::ACT_BF16 { k.exp(decay) } else { decay };
        k.barrier();
        let step = k.u(dv);
        k.for_(j, dkc, step, |k, i| {
            let cb = k.imul(kh, dkc);
            let ca = k.iadd(cb, i);
            let ca = k.iadd(rbase, ca);
            let c = k.ld(proj, ca);
            k.sst(cs, i, c);
            let ba = k.iadd(ca, key);
            let b = k.ld(proj, ba);
            let db = k.fmul(b, dt);
            k.sst(bs, i, db);
        });
        k.barrier();
        let x_at = k.u(2 * s.key());
        let xi = k.iadd(rbase, x_at);
        let xi = k.iadd(xi, hv);
        let xi = k.iadd(xi, j);
        let x = k.ld(proj, xi);
        let zero = k.f(0.0);
        let o = k.var_f32(zero);
        let zero_u = k.u(0);
        let one_u = k.u(1);
        k.for_(zero_u, dkc, one_u, |k, d| {
            let off = k.imul(d, dvc);
            let at = k.iadd(sbase, off);
            let sv = k.ld(st, at);
            let sv = k.fmul(sv, decay);
            let db = k.sld(bs, d);
            let p = k.fmul(db, x);
            let sv = k.fadd(sv, p);
            k.st(st, at, sv);
            let c = k.sld(cs, d);
            let a = k.get(o);
            let a = k.fma(sv, c, a);
            k.set(o, a);
        });
        let ov = k.get(o);
        let ov = k.fma(x, dh, ov);
        let ob = k.imul(t, value);
        let oi = k.iadd(ob, hv);
        let oi = k.iadd(oi, j);
        k.st(out, oi, ov);
    });
    done(format!("mb_recurrence_rows_k{}v{}", s.k_heads, s.v_heads), k, 6)
}

/// The gated norm over the whole row (`kernels::mb_gated_norm`), one group a row. Bindings `out ([m][value]), proj,
/// w, y ([m][value] bf16)`; groups `m`.
pub fn mb_gated_norm_rows(s: DeltaShape, sg: u32) -> Emitted {
    let width = s.value();
    let wg = 256;
    let mut k = Kernel::new(wg, sg);
    let out = k.buffer(0, Elem::Act);
    let proj = k.buffer(1, Elem::Act);
    let w = k.buffer(2, Elem::U16);
    let y = k.buffer(3, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let row = k.flat_group();
    let lid = k.local_id();
    let n = k.u(width);
    let step = k.u(wg);
    let pw = k.u(s.proj_width());
    let rb = k.imul(row, pw);
    let z_at = k.u(s.z_at());
    let zb = k.iadd(rb, z_at);
    let ob = k.imul(row, n);
    let gated = |k: &mut Kernel, i: Word| {
        let oi = k.iadd(ob, i);
        let x = k.ld(out, oi);
        let zi = k.iadd(zb, i);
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
    let mm = k.fmul(ss, inv_d);
    let mm = k.fadd(mm, e);
    let r = k.sqrt(mm);
    let one = k.f(1.0);
    let inv = k.fdiv(one, r);
    k.for_(lid, n, step, |k, i| {
        let g = gated(k, i);
        let gn = k.fmul(g, inv);
        let wh = k.ld(w, i);
        let wf = k.half_to_f(wh);
        let o = k.fmul(wf, gn);
        let b = k.f_to_half(o);
        let oi = k.iadd(ob, i);
        k.st(y, oi, b);
    });
    done(format!("mb_gated_norm_rows_{width}"), k, 4)
}

// ── LFM2's gated short conv over the rows of a block ─────────────────────────

/// [`super::kernels::sconv_step`] row after row, in order: one invocation per channel, the `l − 1` previous `bx` in
/// registers for the block. `pw` is the projection's row stride (`3h` and its padding, `DeltaShape::proj_width`). Bindings
/// `state, proj (act [m][pw]), conv_state (16-bit [h][l − 1]), conv_w (16-bit [h][l]), y (16-bit [m][h])`; groups
/// `ceil(h / 256)`.
pub fn sconv_rows(h: u32, l: u32, pw: u32, sg: u32) -> Emitted {
    assert!(l >= 2 && pw >= 3 * h);
    let mut k = Kernel::new(256, sg);
    let state = k.buffer(0, Elem::U32);
    let proj = k.buffer(1, Elem::Act);
    let st = k.buffer(2, Elem::U16);
    let w = k.buffer(3, Elem::U16);
    let y = k.buffer(4, Elem::U16);
    let m = rows(&mut k, state);
    let c = k.global_id();
    let hc = k.u(h);
    let inside = k.ult(c, hc);
    k.if_(inside, |k| {
        let lm = k.u(l - 1);
        let sbase = k.imul(c, lm);
        let lc = k.u(l);
        let wbase = k.imul(c, lc);
        let mut ws = Vec::new();
        for j in 0..l {
            let jc = k.u(j);
            let at = k.iadd(wbase, jc);
            let wh = k.ld(w, at);
            ws.push(k.half_to_f(wh));
        }
        let mut regs = Vec::new();
        for j in 0..l - 1 {
            let jc = k.u(j);
            let at = k.iadd(sbase, jc);
            let v = k.ld(st, at);
            let vf = k.half_to_f(v);
            regs.push(k.var_f32(vf));
        }
        let pwc = k.u(pw);
        let h2 = k.u(2 * h);
        let zero = k.u(0);
        let one = k.u(1);
        k.for_(zero, m, one, |k, t| {
            let tr = k.imul(t, pwc);
            let ba = k.iadd(tr, c);
            let bf = k.ld(proj, ba);
            let ca = k.iadd(ba, hc);
            let cf = k.ld(proj, ca);
            let xa = k.iadd(ba, h2);
            let xf = k.ld(proj, xa);
            let bx = k.fmul(bf, xf);
            let bxr = k.round_half(bx);
            let mut acc = k.f(0.0);
            for j in 0..l as usize {
                let v = if j + 1 < l as usize { k.get(regs[j]) } else { bxr };
                acc = k.fma(v, ws[j], acc);
            }
            for j in 0..(l - 1) as usize {
                let v = if j + 2 < l as usize { k.get(regs[j + 1]) } else { bxr };
                k.set(regs[j], v);
            }
            let conv = k.round_half(acc);
            let yv = k.fmul(cf, conv);
            let yh = k.f_to_half(yv);
            let ya = k.imul(t, hc);
            let ya = k.iadd(ya, c);
            k.st(y, ya, yh);
        });
        for j in 0..l - 1 {
            let jc = k.u(j);
            let at = k.iadd(sbase, jc);
            let v = k.get(regs[j as usize]);
            let vh = k.f_to_half(v);
            k.st(st, at, vh);
        }
    });
    done(format!("sconv_rows_{h}x{l}_p{pw}"), k, 5)
}

/// `Y = X·Wᵀ` on 16-bit cooperative matrices (f32 accumulation) against Q4_0 weights, dequantised on their way into workgroup
/// memory: each staged weight is `h(d·q)` (`d` the block's f16 scale, `q` its two's complement nibble; `h` the engine's 16-bit
/// format), the activations `X` the engine's 16-bit rows as they are (no int8 quantiser: Xe2's int8 GEMM is held by its
/// rescaling, the matrix units' f16 rate is half the int8 one). The geometry of [`gemm_coop`] staged (`t.stage · t.kt` columns of
/// K a stage, a multiple of 32: whole Q4_0 blocks). `seg > 0`: the expert block's grouped GEMM over `seg` segments, as
/// [`gemm_q4_khr_seg`] (binding 5 `[seg]` row offsets then `[seg]` counts, the weights of segment `e` from row `e · n`).
/// Bindings `state, W (uvec4 data), X (uvec4), Y, W's scales (u16)` [, segs]; groups [`gemm_coop_groups`] or
/// [`gemm_seg_groups`] with `(block_m, block_n)`.
///
/// `unpack`: how a weight word (8 nibbles) becomes 16-bit values: 0 nibble by nibble (shift, mask, sign, convert, scale, pack);
/// 1 (f16 builds) SWAR: the word's four low and four high nibbles masked at once, two bytes a dword spread into `0x6400 | n`
/// (the f16 `1024 + n`), then `(v − 1032)·d` on `f16vec2` (exact difference, one rounding of the product: the bits of mode 0);
/// 2 a table of 256 words in workgroup memory, byte → the f16 pair of its two signed nibbles, one load a byte,
/// widened, scaled, packed (the bits of mode 0); 3 the sampler: `W` bound as a uniform texel buffer of `R4G4B4A4_UNORM_PACK16`
/// (a texel is two bytes, its four nibbles `n/15` in f32), `n = round(15·t)`, `q = n − 16` when `n ≥ 8` (the nibbles are two's
/// complement) and `q·d` (the bits of mode 0).
/// `split ≥ 2` (not with `seg`): split-K, group `g` on slice `g / T` of K (`T` the output tiles), its f32 partials stored
/// `[split][m][n]` into `Y` (`out` must be [`Out::F32`]), summed by [`gemm_splitk_reduce`].
pub fn gemm_coop_q4(kdim: u32, n: u32, out: Out, sg: u32, t: CoopTile, seg: u32, m_first: bool, unpack: u32, split: u32) -> Emitted {
    gemm_coop_q4_schedule(kdim, n, out, sg, t, seg, m_first, unpack, split, false, false)
}

pub fn gemm_coop_q4_schedule(kdim: u32, n: u32, out: Out, sg: u32, t: CoopTile, seg: u32, m_first: bool, unpack: u32, split: u32, compact: bool, direct_map: bool) -> Emitted {
    let split = split.max(1);
    assert!(split == 1 || (seg == 0 && out == Out::F32 && kdim.is_multiple_of(split * t.stage * t.kt)), "gemm_coop_q4: split-K {split}");
    let bk = t.stage * t.kt;
    assert!(!t.workgroup && !t.tensor && t.stage > 0 && bk.is_multiple_of(32) && kdim.is_multiple_of(bk) && n.is_multiple_of(t.block_n()), "gemm_coop_q4: K {kdim}, N {n}, tile {t:?}");
    let (bm, bn) = (t.block_m(), t.block_n());
    let wg = t.sgm * t.sgn * sg;
    let elem = COOP_HALF;
    let mut k = Kernel::new(wg, sg);
    let state = k.buffer(0, Elem::U32);
    // unpack 3: W through the sampler (binding 1 a texel buffer); else its words.
    let wt = if unpack == 3 { Some(k.texel_buffer(1)) } else { None };
    let wd = if unpack == 3 { None } else { Some(k.buffer(1, Elem::UVec4)) };
    let x4 = k.buffer(2, Elem::UVec4);
    let y = k.buffer(3, if out == Out::F32 { Elem::F32 } else { Elem::U16 });
    let ws = k.buffer(4, Elem::U16);
    let segs = if seg > 0 { Some(k.buffer(5, Elem::U32)) } else { None };
    // `t.direct`: the accumulators stored straight to Y (no output tile in workgroup memory); not for segments nor split-K.
    let direct = t.direct && seg == 0 && split == 1;
    let c_tile = if direct { None } else { Some(k.shared(bm * bn, true)) };
    let ta = k.coopmat_type_scoped(elem, t.mt, t.kt, 0, false);
    let tb = k.coopmat_type_scoped(elem, t.kt, t.nt, 1, false);
    let tc = k.coopmat_type_scoped(CoopElem::F32, t.mt, t.nt, 2, false);
    let m = rows(&mut k, state);
    let g = k.flat_group();
    let bmc = k.u(bm);
    let bnc = k.u(bn);
    // Split-K: the slice, then the output tile within it.
    let (g, sp) = if split > 1 {
        let bm1 = k.u(bm - 1);
        let mt = k.iadd(m, bm1);
        let mt = k.udiv(mt, bmc);
        let nt = k.u(n / bn);
        let tt = k.imul(mt, nt);
        let sp = k.udiv(g, tt);
        (k.umod(g, tt), Some(sp))
    } else {
        (g, None)
    };
    // `end`: one past the last valid row of X and Y; `m0` the tile's first row; `wn0` the first row of W.
    let (end, m0, n0, wn0) = match segs {
        None => {
            let (gm, gn) = tile_of(&mut k, g, m, bm, n / bn, m_first);
            let m0 = k.imul(gm, bmc);
            let n0 = k.imul(gn, bnc);
            (m, m0, n0, n0)
        }
        Some(sb) if compact => {
            let nt = k.u(n / bn);
            let tile = k.udiv(g, nt);
            let gn = k.umod(g, nt);
            let base = k.u(2 * seg);
            let last = k.u(3 * seg - 1);
            let total = k.ld(sb, last);
            let inside = k.ult(tile, total);
            let one = k.u(1);
            let zero = k.u(0);
            let outside = k.select_u(inside, zero, one);
            let outside = k.ieq(outside, one);
            k.return_if(outside);

            let (e, gm) = if direct_map {
                let map = k.u(3 * seg);
                let two = k.u(2);
                let at = k.imul(tile, two);
                let at = k.iadd(map, at);
                let e = k.ld(sb, at);
                let row_at = k.iadd(at, one);
                (e, k.ld(sb, row_at))
            } else {
            // First expert whose inclusive tile prefix exceeds this tile.
            let zero = k.u(0);
            let ec = k.u(seg);
            let one = k.u(1);
            let two = k.u(2);
            let lo = k.var_u32(zero);
            let hi = k.var_u32(ec);
            let levels = k.u(seg.ilog2() + 1);
            k.for_(zero, levels, one, |k, _| {
                let lower = k.get(lo);
                let upper = k.get(hi);
                let sum = k.iadd(lower, upper);
                let mid = k.udiv(sum, two);
                let index = k.iadd(base, mid);
                let prefix = k.ld(sb, index);
                let left = k.ult(tile, prefix);
                let next_mid = k.iadd(mid, one);
                let lower = k.select_u(left, lower, next_mid);
                let upper = k.select_u(left, mid, upper);
                k.set(lo, lower);
                k.set(hi, upper);
            });
            let e = k.get(lo);
            let first = k.ieq(e, zero);
            let prev_e = k.isub(e, one);
            let prev_e = k.select_u(first, zero, prev_e);
            let prev_at = k.iadd(base, prev_e);
            let prev = k.ld(sb, prev_at);
            let prev = k.select_u(first, zero, prev);

            (e, k.isub(tile, prev))
            };
            let ec = k.u(seg);
            let off = k.ld(sb, e);
            let ci = k.iadd(ec, e);
            let count = k.ld(sb, ci);
            let end = k.iadd(off, count);
            let r0 = k.imul(gm, bmc);
            let m0 = k.iadd(off, r0);
            let n0 = k.imul(gn, bnc);
            let nc = k.u(n);
            let wr = k.imul(e, nc);
            let wn0 = k.iadd(wr, n0);
            (end, m0, n0, wn0)
        }
        Some(sb) => {
            let bm1 = k.u(bm - 1);
            let mt = k.iadd(m, bm1);
            let mt = k.udiv(mt, bmc);
            let nt = k.u(n / bn);
            let per = k.imul(mt, nt);
            let e = k.udiv(g, per);
            let rem = k.umod(g, per);
            let gm = k.udiv(rem, nt);
            let gn = k.umod(rem, nt);
            let off = k.ld(sb, e);
            let sc = k.u(seg);
            let ci = k.iadd(sc, e);
            let cnt = k.ld(sb, ci);
            let r0 = k.imul(gm, bmc);
            let inside = k.ult(r0, cnt);
            let (t1, f0) = (k.u(1), k.u(0));
            let keep = k.select_u(inside, t1, f0);
            let gone = k.ieq(keep, f0);
            k.return_if(gone);
            let end = k.iadd(off, cnt);
            let m0 = k.iadd(off, r0);
            let n0 = k.imul(gn, bnc);
            let nc = k.u(n);
            let wr = k.imul(e, nc);
            let wn0 = k.iadd(wr, n0);
            (end, m0, n0, wn0)
        }
    };
    let sgid = k.subgroup_id();
    let sgnc = k.u(t.sgn);
    let sm = k.udiv(sgid, sgnc);
    let sn = k.umod(sgid, sgnc);
    let sub_m = k.u(t.tm * t.mt);
    let sub_n = k.u(t.tn * t.nt);
    let lr0 = k.imul(sm, sub_m);
    let lc0 = k.imul(sn, sub_n);
    let zero = k.coopmat_zero(tc);
    let accs: Vec<_> = (0..t.tm * t.tn).map(|_| k.var_of(tc, zero)).collect();
    let zero_u = k.u(0);
    // Staged: `bk` columns of the tile's rows of X (eight 16-bit values a `uvec4`) and of its columns of W, one spare `uvec4`
    // a row against bank conflicts.
    let vpr = bk / 8;
    let stride = vpr + 1;
    let a_s = k.shared_vec4(bm * stride);
    let b_s = k.shared_vec4(bn * stride);
    let kv = k.u(kdim / 8);
    let kb = k.u(kdim / 32);
    let vprc = k.u(vpr);
    let bpc = bk / 32;
    let bpcc = k.u(bpc);
    let stc = k.u(stride);
    let bkc = k.u(bk);
    let lid = k.local_id();
    let wgc = k.u(wg);
    let a_total = k.u(bm * vpr);
    let total = k.u(bm * vpr + bn * bpc);
    let one = k.u(1);
    let last_row = k.isub(end, one);
    let last_col = k.u(n - 1);
    let eight = k.u(8);
    let thirty_two = k.u(32);
    let four = k.u(4);
    // unpack 4: a 16-entry table in the subgroup's lanes, lane l holding the f32 bits of its two's complement nibble's value.
    let shuf = if unpack == 4 {
        assert!(sg >= 16 && (bm * vpr).is_multiple_of(wg) && (bn * (bk / 32)).is_multiple_of(wg), "gemm_coop_q4 unpack 4: whole passes of the group");
        let lane = k.lane();
        let m15 = k.u(15);
        let n = k.and(lane, m15);
        let n = k.xor(n, eight);
        let n = k.isub(n, eight);
        let f = k.s2f(n);
        Some(k.f_to_bits(f))
    } else {
        None
    };
    // unpack 2: the byte table, filled by the group once.
    let lut = if unpack == 2 {
        let lut = k.shared(256, false);
        let n256 = k.u(256);
        k.for_(lid, n256, wgc, |k, i| {
            let m15 = k.u(15);
            // Two's complement nibbles (`quantize_q4`): q = (n ^ 8) − 8.
            let lo = k.and(i, m15);
            let lo = k.xor(lo, eight);
            let lo = k.isub(lo, eight);
            let hi = k.shr(i, four);
            let hi = k.xor(hi, eight);
            let hi = k.isub(hi, eight);
            let lf = k.s2f(lo);
            let hf = k.s2f(hi);
            let v = k.pack_half2(lf, hf);
            k.sst(lut, i, v);
        });
        k.barrier();
        Some(lut)
    } else {
        None
    };
    // The K range of the group's slice, in `uvec4` of X.
    let (kv0, kv1) = match sp {
        Some(sp) => {
            let kl = k.u(kdim / 8 / split);
            let a = k.imul(sp, kl);
            (a, k.iadd(a, kl))
        }
        None => (zero_u, kv),
    };
    k.for_(kv0, kv1, vprc, |k, k0v| {
        // k0v: the stage's first `uvec4` of a row of X (its first column / 8).
        let a_part = |k: &mut Kernel, e: Word| {
                    let r = k.udiv(e, vprc);
                    let c = k.umod(e, vprc);
                    let row = k.iadd(m0, r);
                    let over = k.ult(last_row, row);
                    let row = k.select_u(over, last_row, row);
                    let at = k.imul(row, kv);
                    let at = k.iadd(at, k0v);
                    let at = k.iadd(at, c);
                    let v = k.ld(x4, at);
                    let sa = k.imul(r, stc);
                    let sa = k.iadd(sa, c);
                    k.sst(a_s, sa, v);
        };
        let b_part = |k: &mut Kernel, eb: Word| {
                    // A Q4_0 block of a column of W: its 32 weights into four `uvec4` of the stage.
                    let col = k.udiv(eb, bpcc);
                    let blk = k.umod(eb, bpcc);
                    let cg = k.iadd(n0, col);
                    let over = k.ult(last_col, cg);
                    let cg = k.select_u(over, last_col, cg);
                    let wrow = k.isub(cg, n0);
                    let wrow = k.iadd(wn0, wrow);
                    let k0b = k.udiv(k0v, four);
                    let bi = k.imul(wrow, kb);
                    let bi = k.iadd(bi, k0b);
                    let bi = k.iadd(bi, blk);
                    let q = match wd {
                        Some(w) => k.ld(w, bi),
                        None => k.u(0),
                    };
                    let dh = k.ld(ws, bi);
                    let d = k.ieee_f16(dh, false);
                    let base = k.imul(col, stc);
                    let bo = k.imul(blk, four);
                    let base = k.iadd(base, bo);
                    let m15 = k.u(15);
                    if let Some(tab) = shuf {
                        for i in 0..4u32 {
                            let word = k.comp(q, i);
                            let vals: Vec<Word> = (0..8u32)
                                .map(|c| {
                                    let sh = k.u(8 * (c % 4) + 4 * (c / 4));
                                    let v = k.shr(word, sh);
                                    let v = k.and(v, m15);
                                    let f = k.sg_shuffle(tab, v);
                                    let f = k.bits_to_f(f);
                                    k.fmul(f, d)
                                })
                                .collect();
                            let packed: Vec<Word> = (0..4).map(|p| pack16(k, vals[2 * p], vals[2 * p + 1])).collect();
                            let v4 = k.uvec4([packed[0], packed[1], packed[2], packed[3]]);
                            let ic = k.u(i);
                            let at = k.iadd(base, ic);
                            k.sst(b_s, at, v4);
                        }
                    } else if let Some(tv) = wt {
                        // Texel j of the block: bytes 2(j mod 2), +1 of word j/2: (R, G, B, A) = weights (b+5, b+1, b+4, b) of the word.
                        let c15 = k.f(15.0);
                        let c8m = k.f(7.5);
                        let c16 = k.f(16.0);
                        let eight_t = k.u(8);
                        let tb = k.imul(bi, eight_t);
                        for i in 0..4u32 {
                            let mut vals = vec![0; 8];
                            for h in 0..2u32 {
                                let j = k.u(2 * i + h);
                                let ti = k.iadd(tb, j);
                                let t = k.texel_fetch(tv, ti);
                                let b = 2 * h as usize;
                                for (c, wi) in [(0u32, b + 5), (1, b + 1), (2, b + 4), (3, b)] {
                                    let f = k.fcomp(t, c);
                                    let f = k.fmul(f, c15);
                                    let n = k.round_even(f);
                                    // Two's complement nibble: q = n − 16 when n ≥ 8.
                                    let big = k.fgt(n, c8m);
                                    let nm = k.fsub(n, c16);
                                    let f = k.select_f(big, nm, n);
                                    vals[wi] = k.fmul(f, d);
                                }
                            }
                            let packed: Vec<Word> = (0..4).map(|p| pack16(k, vals[2 * p], vals[2 * p + 1])).collect();
                            let v4 = k.uvec4([packed[0], packed[1], packed[2], packed[3]]);
                            let ic = k.u(i);
                            let at = k.iadd(base, ic);
                            k.sst(b_s, at, v4);
                        }
                    } else if let Some(lut) = lut {
                        let ff = k.u(0xFF);
                        for i in 0..4u32 {
                            let word = k.comp(q, i);
                            let mut vals = vec![0; 8];
                            for b in 0..4u32 {
                                let sh = k.u(8 * b);
                                let by = k.shr(word, sh);
                                let by = k.and(by, ff);
                                let e2 = k.sld(lut, by);
                                let fl = k.ieee_f16(e2, false);
                                let fh = k.ieee_f16(e2, true);
                                vals[b as usize] = k.fmul(fl, d);
                                vals[4 + b as usize] = k.fmul(fh, d);
                            }
                            let packed: Vec<Word> = (0..4).map(|p| pack16(k, vals[2 * p], vals[2 * p + 1])).collect();
                            let v4 = k.uvec4([packed[0], packed[1], packed[2], packed[3]]);
                            let ic = k.u(i);
                            let at = k.iadd(base, ic);
                            k.sst(b_s, at, v4);
                        }
                    } else if unpack == 1 && crate::core::half16::F16 {
                        // d as (d, d) and 1032 as (1032, 1032) in f16.
                        let sixteen = k.u(16);
                        let dl = k.u(0xFFFF);
                        let dh = k.and(dh, dl);
                        let dd = k.shl(dh, sixteen);
                        let dd = k.or(dd, dh);
                        let d2 = k.h2_from_bits(dd);
                        let c1032 = k.u(0x6408_6408);
                        let c2 = k.h2_from_bits(c1032);
                        let (mask, magic, lo8, hi8, four_c) = (k.u(0x0F0F_0F0F), k.u(0x6400_6400), k.u(0xFF), k.u(0x00FF_0000), k.u(4));
                        let eight_c = k.u(8);
                        for i in 0..4u32 {
                            let word = k.comp(q, i);
                            // Two's complement nibbles: n ^ 8 is the offset-binary q + 8, four at a time.
                            let x8 = k.u(0x0808_0808);
                            let lo = k.and(word, mask);
                            let lo = k.xor(lo, x8);
                            let hi = k.shr(word, four_c);
                            let hi = k.and(hi, mask);
                            let hi = k.xor(hi, x8);
                            // Bytes b0..b3 of `x` into (b0, b1) and (b2, b3) f16 pairs `0x6400 | b`.
                            let mut pairs = Vec::with_capacity(4);
                            for x in [lo, hi] {
                                let a0 = k.and(x, lo8);
                                let a1 = k.shl(x, eight_c);
                                let a1 = k.and(a1, hi8);
                                let p01 = k.or(a0, a1);
                                let b0 = k.shr(x, sixteen);
                                let b0 = k.and(b0, lo8);
                                let b1 = k.shr(x, eight_c);
                                let b1 = k.and(b1, hi8);
                                let p23 = k.or(b0, b1);
                                for p in [p01, p23] {
                                    let p = k.or(p, magic);
                                    let v = k.h2_from_bits(p);
                                    let qv = k.h2_sub(v, c2);
                                    let w2 = k.h2_mul(qv, d2);
                                    pairs.push(k.h2_bits(w2));
                                }
                            }
                            // Weights 8i + 0..3 are the low nibbles (pairs 0, 1), 8i + 4..7 the high ones (pairs 2, 3).
                            let v4 = k.uvec4([pairs[0], pairs[1], pairs[2], pairs[3]]);
                            let ic = k.u(i);
                            let at = k.iadd(base, ic);
                            k.sst(b_s, at, v4);
                        }
                    } else if unpack == 9 {
                    // Measurement only (probe): the raw words stored, no unpacking (wrong values): the staging's cost without it.
                    for i in 0..4u32 {
                        let ic = k.u(i);
                        let at = k.iadd(base, ic);
                        k.sst(b_s, at, q);
                    }
                    } else {
                    for i in 0..4u32 {
                        let word = k.comp(q, i);
                        let vals: Vec<Word> = (0..8u32)
                            .map(|c| {
                                let sh = k.u(8 * (c % 4) + 4 * (c / 4));
                                let v = k.shr(word, sh);
                                let v = k.and(v, m15);
                                let v = k.xor(v, eight);
                                let v = k.isub(v, eight);
                                let f = k.s2f(v);
                                k.fmul(f, d)
                            })
                            .collect();
                        let packed: Vec<Word> = (0..4).map(|p| pack16(k, vals[2 * p], vals[2 * p + 1])).collect();
                        let v4 = k.uvec4([packed[0], packed[1], packed[2], packed[3]]);
                        let ic = k.u(i);
                        let at = k.iadd(base, ic);
                        k.sst(b_s, at, v4);
                    }
                    }
        };
        if unpack == 4 {
            // Uniform loops (no lane outside a branch): the A and B parts apart, each a whole number of passes of the group.
            k.for_(lid, a_total, wgc, |k, e| a_part(k, e));
            let b_total = k.u(bn * bpc);
            k.for_(lid, b_total, wgc, |k, e| b_part(k, e));
        } else {
            k.for_(lid, total, wgc, |k, e| {
                let is_a = k.ult(e, a_total);
                k.if_else(is_a, |k| a_part(k, e), |k| {
                    let eb = k.isub(e, a_total);
                    b_part(k, eb)
                });
            });
        }
        k.barrier();
        for kk in 0..t.stage {
            let koff = k.u(kk * t.kt / 8);
            let a: Vec<_> = (0..t.tm)
                .map(|i| {
                    let r = k.u(i * t.mt);
                    let r = k.iadd(lr0, r);
                    let at = k.imul(r, stc);
                    let at = k.iadd(at, koff);
                    k.coop_load_shared(ta, a_s, at, false, stride)
                })
                .collect();
            // Each B fragment loaded just before its column of products (one B live at a time: the 8-accumulator tiles fit the
            // registers of Xe2 at SIMD16 without spills, 2026-12-10); the same products in the same order per accumulator.
            for j in 0..t.tn as usize {
                let c = k.u(j as u32 * t.nt);
                let c = k.iadd(lc0, c);
                let at = k.imul(c, stc);
                let at = k.iadd(at, koff);
                let bj = k.coop_load_shared(tb, b_s, at, true, stride);
                for i in 0..t.tm as usize {
                    let v = accs[i * t.tn as usize + j];
                    let c = k.get(v);
                    let c = k.coop_muladd(tc, a[i], bj, c);
                    k.set(v, c);
                }
            }
        }
        k.barrier();
    });
    let _ = (thirty_two, bkc);
    if direct {
        // Matrix by matrix, the same roundings as the tile's epilogue: half(acc), or half(y + half(acc)) for the residual; the
        // rows past `end` of the last row tile are written too (the block's buffers hold them).
        let tcb = k.coopmat_type_scoped(elem, t.mt, t.nt, 2, false);
        let row0 = k.iadd(m0, lr0);
        let col0 = k.iadd(n0, lc0);
        let nc_all = k.u(n);
        for i in 0..t.tm {
            for j in 0..t.tn {
                let c = k.get(accs[(i * t.tn + j) as usize]);
                let r = k.u(i * t.mt);
                let r = k.iadd(row0, r);
                let cc = k.u(j * t.nt);
                let cc = k.iadd(col0, cc);
                let at = k.imul(r, nc_all);
                let at = k.iadd(at, cc);
                match out {
                    Out::F32 => k.coop_store(y, at, c, n),
                    Out::Bf16 => {
                        let b = k.coop_convert(tcb, c);
                        k.coop_store(y, at, b, n);
                    }
                    Out::Residual => {
                        let rb = k.coop_convert(tcb, c);
                        let rf = k.coop_convert(tc, rb);
                        let old = k.coop_load(tcb, y, at, false, n);
                        let of = k.coop_convert(tc, old);
                        let sum = k.coop_add(tc, of, rf);
                        let b = k.coop_convert(tcb, sum);
                        k.coop_store(y, at, b, n);
                    }
                }
            }
        }
    }
    if let Some(c_tile) = c_tile {
    for i in 0..t.tm {
        for j in 0..t.tn {
            let c = k.get(accs[(i * t.tn + j) as usize]);
            let r = k.u(i * t.mt);
            let r = k.iadd(lr0, r);
            let cc = k.u(j * t.nt);
            let cc = k.iadd(lc0, cc);
            let at = k.imul(r, bnc);
            let at = k.iadd(at, cc);
            k.coop_store_shared(c_tile, at, c, bn);
        }
    }
    k.barrier();
    let tot = k.u(bm * bn);
    let nc = k.u(n);
    k.for_(lid, tot, wgc, |k, e| {
        let r = k.udiv(e, bnc);
        let c = k.umod(e, bnc);
        let row = k.iadd(m0, r);
        let col = k.iadd(n0, c);
        let in_m = k.ult(row, end);
        let in_n = k.ult(col, nc);
        let inside = k.land(in_m, in_n);
        k.if_(inside, |k| {
            let acc = k.sld(c_tile, e);
            let yr = k.imul(row, nc);
            let at = k.iadd(yr, col);
            let at = match sp {
                Some(sp) => {
                    let mn = k.imul(end, nc);
                    let o = k.imul(sp, mn);
                    k.iadd(o, at)
                }
                None => at,
            };
            match out {
                Out::F32 => k.st(y, at, acc),
                Out::Bf16 => {
                    let b = k.f_to_half(acc);
                    k.st(y, at, b);
                }
                Out::Residual => {
                    let r = k.round_half(acc);
                    let old = k.ld(y, at);
                    let of = k.half_to_f(old);
                    let s = k.fadd(of, r);
                    let b = k.f_to_half(s);
                    k.st(y, at, b);
                }
            }
        });
    });
    }
    let tag = match out {
        Out::Bf16 => "h",
        Out::F32 => "f32",
        Out::Residual => "res",
    };
    done(
        format!("gemm_coop_q4_{kdim}x{n}_{tag}_t{}x{}x{}_{}x{}_{}x{}_st{}{}{}_u{unpack}{}", t.mt, t.nt, t.kt, t.tm, t.tn, t.sgm, t.sgn, t.stage, if seg > 0 { format!("_seg{seg}") } else { String::new() }, if m_first { "_mf" } else { "" }, if split > 1 { format!("_sk{split}") } else { String::new() }) + if direct { "_d" } else { "" } + if compact { "_compact" } else { "" } + if direct_map { "_map" } else { "" },
        k,
        if seg > 0 { 6 } else { 5 },
    )
}

/// Two f32 as the engine's 16-bit format, `lo` in the low half of the word: f16 by the hardware's conversion (`packHalf2x16`,
/// one instruction for both; Xe2's ISA showed the emitter's exact rounding as compare-select sequences), bf16 as before.
/// [`gemm_coop_q4`] in the shape that keeps 8 f32 accumulators in ANV's 128 registers at SIMD16 (`gemm.coopq4r`, 2026-12-10,
/// probe `--gemm16` on the Arc 140V: 8.8 → 11.5 TFLOPS at 2 048 × 2 560 → 20 480, Fable's revue 4): steps of 16 of K (one product
/// sub-step a step: no two sub-steps' fragments live together), two buffers of workgroup memory turned so that a step is
/// barrier, the next step's vectors (loaded a step ahead, the Q4 half blocks raw) stored, the step after loaded, this step's
/// products, with nothing between the last product and the back edge; the loop's bound read through the state (a constant bound
/// lets NIR rotate the loop, each accumulator then living twice). A workgroup of `sgm × sgn` subgroups, `tm × tn` accumulators
/// of 8 × 16 each (`rt` × 16 rows on other devices); the epilogue straight to Y. The same products in the same order of K as
/// [`gemm_coop_q4`]'s per accumulator. Bindings and groups those of [`gemm_coop_q4`] (no segments, no split-K).
#[allow(clippy::too_many_arguments)]
pub fn gemm_coop_q4r(kdim: u32, n: u32, out: Out, sg: u32, rt: u32, sgm: u32, sgn: u32, tm: u32, tn: u32, m_first: bool, wf16: bool, unpack: u32) -> Emitted {
    gemm_coop_q4r_t(kdim, n, out, sg, rt, sgm, sgn, tm, tn, m_first, wf16, unpack, false)
}

/// [`gemm_coop_q4r`] with `wtile` (`gemm.coopq4rt`, `wf16` only): the 16-bit W laid out by [`retile16`] for blocks of
/// `sgn · tn · 16` rows (`[n / bn][kdim / 16][bn][16]`): a step's block of W is contiguous (probe `--gemm16`: +7 %).
#[allow(clippy::too_many_arguments)]
pub fn gemm_coop_q4r_t(kdim: u32, n: u32, out: Out, sg: u32, rt: u32, sgm: u32, sgn: u32, tm: u32, tn: u32, m_first: bool, wf16: bool, unpack: u32, wtile: bool) -> Emitted {
    let wtile = wtile && wf16;
    // `unpack` (Q4 only): 0 a lane unpacks a column's half block (16 weights), 1 a quarter block (8 weights, two lanes a column:
    // every lane busy), 3 the quarter block through the sampler (binding 1 an `R4G4B4A4_UNORM_PACK16` texel buffer: the nibbles
    // come back as floats, fetched a step ahead).
    let unpack = if wf16 { 0 } else { unpack };
    // `HERBERT_Q4R_SLMBAR=1` (measurement): the step's barrier for workgroup memory only (Y is written after the loop).
    let slmbar = std::env::var("HERBERT_Q4R_SLMBAR").as_deref() == Ok("1");
    // `HERBERT_Q4R_ASW=1` (measurement, B6): X kept in workgroup memory in the order of ANV's A registers (8 × 16 f16 at 16
    // lanes: lane `l`'s four words are rows `l / 8 + 2i`, word column `l % 8`), a fragment as 16 consecutive vec4: a lane reads
    // it in one vec4 instead of four scattered words, the staging stores X word by word (probe `--gemm16`: 13.4 → 14.2 TFLOPS).
    let asw = std::env::var("HERBERT_Q4R_ASW").as_deref() == Ok("1") && rt == 8 && sg == 16 && crate::core::half16::F16;
    // `HERBERT_Q4R_XASW=1` (measurement, with asw): X given already in that order by [`retile_xasw`] (`[rows / 8][kdim / 16][16]`
    // vectors): a lane loads the vector it stores, one `uvec4` store instead of four words (probe `--gemm16`: +3.5 %).
    let xasw = q4r_xasw(rt, sg);
    // `HERBERT_Q4R_FENCE=1` (measurement, Intel): `OpMemoryBarrier(Subgroup, AcquireRelease | ImageMemory)` in a kernel without
    // images, a scheduling barrier for ANV's compiler (no message), at the places of `HERBERT_Q4R_FPOS` (mask, default 1: between
    // the step's global loads and its products; 8: between the products of two columns of B). Probe `--gemm16` with XASW and the f16
    // epilogue: 16.0 -> 17.4 TFLOPS (Mesa's top-down schedule otherwise moves the next step's loads after the products).
    let fence_on = std::env::var("HERBERT_Q4R_FENCE").as_deref() == Ok("1");
    let fpos: u32 = std::env::var("HERBERT_Q4R_FPOS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let fence = move |k: &mut Kernel, at: u32| {
        if fence_on && fpos & at != 0 {
            k.memory_barrier_raw(3, 0x8 | 0x800);
        }
    };
    let (bm, bn) = (sgm * tm * rt, sgn * tn * 16);
    assert!(kdim.is_multiple_of(32) && n.is_multiple_of(bn), "gemm_coop_q4r: K {kdim}, N {n}, block {bm}x{bn}");
    let wg = sgm * sgn * sg;
    let elem = COOP_HALF;
    let mut k = Kernel::new(wg, sg);
    let state = k.buffer(0, Elem::U32);
    // `wf16`: W as its 16-bit copy (`[n][kdim]` f16, staged as X is), binding 4 unused; else the Q4_0 copy's words.
    let wt = (unpack == 3).then(|| k.texel_buffer(1));
    let wq = if unpack == 3 { k.buffer(5, Elem::U32) } else { k.buffer(1, if wf16 { Elem::UVec4 } else { Elem::U32 }) };
    let x4 = k.buffer(2, Elem::UVec4);
    let y = k.buffer(3, if out == Out::F32 { Elem::F32 } else { Elem::U16 });
    let ws = k.buffer(4, Elem::U16);
    let ta = k.coopmat_type_scoped(elem, rt, 16, 0, false);
    let tb = k.coopmat_type_scoped(elem, 16, 16, 1, false);
    let tc = k.coopmat_type_scoped(CoopElem::F32, rt, 16, 2, false);
    let m = rows(&mut k, state);
    let g = k.flat_group();
    let bmc = k.u(bm);
    let bnc = k.u(bn);
    // `HERBERT_Q4R_GM=g` (measurement): super-tiles of `g` row blocks over every column block (a W block used `g` times in a
    // row while the super-tile's X stays in the cache: probe `--gemm16`, +9 % at g 4 on the Arc 140V); else `tile_of`.
    // `a`: 2 when K ≥ 8 192 (a row block of X past 2 MiB), else 4 (probe: down 2048 × 10 240 → 2 560 best at 2, gate_up at 4).
    let sgm_env: u32 = match std::env::var("HERBERT_Q4R_GM").as_deref() { Ok("a") => if kdim >= 8192 { 2 } else { 4 }, Ok(v) => v.parse().unwrap_or(0), Err(_) => 0 };
    let (gm, gn) = if sgm_env > 1 {
        // Row blocks counted from the rows at run time; the last super-tile may be partial (its missing blocks' groups idle).
        let bm1 = k.u(bm - 1);
        let mt = k.iadd(m, bm1);
        let mt = k.udiv(mt, bmc);
        let per = k.u(sgm_env * (n / bn));
        let sup = k.udiv(g, per);
        let rem = k.umod(g, per);
        let gmc = k.u(sgm_env);
        let mi = k.umod(rem, gmc);
        let gn = k.udiv(rem, gmc);
        let gm = k.imul(sup, gmc);
        let gm = k.iadd(gm, mi);
        let over = k.ult(gm, mt);
        let t1 = k.u(1);
        let f0 = k.u(0);
        let keep = k.select_u(over, t1, f0);
        let gone = k.ieq(keep, f0);
        k.return_if(gone);
        (gm, gn)
    } else {
        tile_of(&mut k, g, m, bm, n / bn, m_first)
    };
    let m0 = k.imul(gm, bmc);
    let n0 = k.imul(gn, bnc);
    let sgid = k.subgroup_id();
    let sgnc = k.u(sgn);
    let sm = k.udiv(sgid, sgnc);
    let sn = k.umod(sgid, sgnc);
    let lr0 = { let c = k.u(tm * rt); k.imul(sm, c) };
    let lc0 = { let c = k.u(tn * 16); k.imul(sn, c) };
    let zero = k.coopmat_zero(tc);
    let accs: Vec<_> = (0..tm * tn).map(|_| k.var_of(tc, zero)).collect();
    // A row of a step: 16 halves = 2 `uvec4`, plus one spare against bank conflicts; two buffers of `tile` vectors.
    let rs = 3u32;
    let tile = (bm + bn) * rs;
    let sh = k.shared_vec4(2 * tile);
    let rsc = k.u(rs);
    let lid = k.local_id();
    let lane = k.lane();
    let one = k.u(1);
    let zero_u = k.u(0);
    let last_row = k.isub(m, one);
    let last_col = k.u(n - 1);
    let kv = k.u(kdim / 8);
    let kb = k.u(kdim / 32);
    let (na, nb) = ((bm * 2).div_ceil(wg), if wf16 || unpack > 0 { (bn * 2).div_ceil(wg) } else { bn.div_ceil(wg) });
    // The raw vectors of step `k0` (in K): A as `uvec4` of X, B as (the two words of the Q4 half block, its scale) per column.
    #[derive(Clone, Copy)]
    enum Raw {
        A(Word, Word),
        // A vector of X for the A-register order: (vec4 index · 4 + component of its first word, value).
        S(Word, Word),
        B(Word, Word, Word, Word),
        // A quarter block: (SLM index, word, scale) or (SLM index, the 8 nibbles as floats from the sampler, scale).
        Q(Word, Word, Word),
        T(Word, [Word; 8], Word),
    }
    let load = |k: &mut Kernel, k0: Word| -> Vec<Raw> {
        let mut v = Vec::new();
        let eight = k.u(8);
        let k8 = k.udiv(k0, eight);
        for i in 0..na {
            let ic = k.u(i * wg);
            let e = k.iadd(lid, ic);
            let e = if (i + 1) * wg > bm * 2 { let l = k.u(bm * 2 - 1); let lt = k.ult(e, l); k.select_u(lt, e, l) } else { e };
            if xasw {
                // Slot e: fragment m0 / 8 + e / 16 (the last of the rows at most), step k0 / 16, lane e % 16.
                let s16_ = k.u(16);
                let f = k.udiv(e, s16_);
                let l = k.umod(e, s16_);
                let e8 = k.u(8);
                let fb = k.udiv(m0, e8);
                let fg = k.iadd(fb, f);
                let fl = k.udiv(last_row, e8);
                let over = k.ult(fl, fg);
                let fg = k.select_u(over, fl, fg);
                let steps = k.u(kdim / 16);
                let at = k.imul(fg, steps);
                let st = k.udiv(k0, s16_);
                let at = k.iadd(at, st);
                let at = k.imul(at, s16_);
                let at = k.iadd(at, l);
                let val = k.ld(x4, at);
                v.push(Raw::A(e, val));
                continue;
            }
            let two = k.u(2);
            let r = k.udiv(e, two);
            let c = k.umod(e, two);
            let row = k.iadd(m0, r);
            let over = k.ult(last_row, row);
            let row = k.select_u(over, last_row, row);
            let at = k.imul(row, kv);
            let at = k.iadd(at, k8);
            let at = k.iadd(at, c);
            let val = k.ld(x4, at);
            if asw {
                // Row r, vec c: fragment r / 8, lanes (r % 2) 8 + 4 c + e, component (r % 8) / 2.
                let three = k.u(3);
                let f = k.shr(r, three);
                let s16_ = k.u(16);
                let base = k.imul(f, s16_);
                let rl = k.and(r, one);
                let e8 = k.u(8);
                let rl = k.imul(rl, e8);
                let base = k.iadd(base, rl);
                let e4 = k.u(4);
                let cl = k.imul(c, e4);
                let base = k.iadd(base, cl);
                let base = k.imul(base, e4);
                let seven = k.u(7);
                let ci = k.and(r, seven);
                let ci = k.shr(ci, one);
                v.push(Raw::S(k.iadd(base, ci), val));
                continue;
            }
            let sa = k.imul(r, rsc);
            let sa = k.iadd(sa, c);
            v.push(Raw::A(sa, val));
        }
        if wf16 {
            for i in 0..nb {
                let ic = k.u(i * wg);
                let e = k.iadd(lid, ic);
                let e = if (i + 1) * wg > bn * 2 { let l = k.u(bn * 2 - 1); let lt = k.ult(e, l); k.select_u(lt, e, l) } else { e };
                let two = k.u(2);
                let col = k.udiv(e, two);
                let c = k.umod(e, two);
                let at = if wtile {
                    // ((n0 / bn) · (kdim / 16) + k0 / 16) · bn · 2 + e: the step's block, its vectors in order.
                    let bnc_ = k.u(bn);
                    let nbk = k.udiv(n0, bnc_);
                    let steps = k.u(kdim / 16);
                    let t_ = k.imul(nbk, steps);
                    let s16_ = k.u(16);
                    let st = k.udiv(k0, s16_);
                    let t_ = k.iadd(t_, st);
                    let per = k.u(bn * 2);
                    let t_ = k.imul(t_, per);
                    k.iadd(t_, e)
                } else {
                    let cg = k.iadd(n0, col);
                    let over = k.ult(last_col, cg);
                    let cg = k.select_u(over, last_col, cg);
                    let at = k.imul(cg, kv);
                    let at = k.iadd(at, k8);
                    k.iadd(at, c)
                };
                let val = k.ld(wq, at);
                let sa = { let b = k.u(bm); let r = k.iadd(col, b); k.imul(r, rsc) };
                let sa = k.iadd(sa, c);
                v.push(Raw::A(sa, val));
            }
            return v;
        }
        let t32 = k.u(32);
        let kblk = k.udiv(k0, t32);
        let s16 = k.u(16);
        let h = k.udiv(k0, s16);
        let h = k.and(h, one);
        let two = k.u(2);
        let hw = k.imul(h, two);
        if unpack > 0 {
            for i in 0..nb {
                let ic = k.u(i * wg);
                let e = k.iadd(lid, ic);
                let e = if (i + 1) * wg > bn * 2 { let l = k.u(bn * 2 - 1); let lt = k.ult(e, l); k.select_u(lt, e, l) } else { e };
                let col = k.udiv(e, two);
                let part = k.umod(e, two);
                let cg = k.iadd(n0, col);
                let over = k.ult(last_col, cg);
                let cg = k.select_u(over, last_col, cg);
                let bi = k.imul(cg, kb);
                let bi = k.iadd(bi, kblk);
                let four = k.u(4);
                let wi = k.imul(bi, four);
                let wi = k.iadd(wi, hw);
                let wi = k.iadd(wi, part);
                let dh = k.ld(ws, bi);
                let sa = { let b = k.u(bm); let r = k.iadd(col, b); k.imul(r, rsc) };
                let sa = k.iadd(sa, part);
                if let Some(tv) = wt {
                    // Word w of the block is texels 2w, 2w + 1; texel (R, G, B, A) = weights (b + 5, b + 1, b + 4, b), b = 2 · (texel & 1).
                    let mut f = [0; 8];
                    for hh in 0..2u32 {
                        let ti = k.imul(wi, two);
                        let hc = k.u(hh);
                        let ti = k.iadd(ti, hc);
                        let t = k.texel_fetch(tv, ti);
                        let b = 2 * hh as usize;
                        // `HERBERT_TEX_PERM` (measurement): 1 the components reversed (A, B, G, R).
                        let perm = std::env::var("HERBERT_TEX_PERM").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
                        let map = if perm == 1 { [(3u32, b + 5), (2, b + 1), (1, b + 4), (0, b)] } else { [(0u32, b + 5), (1, b + 1), (2, b + 4), (3, b)] };
                        for (c, wix) in map {
                            f[wix] = k.fcomp(t, c);
                        }
                    }
                    v.push(Raw::T(sa, f, dh));
                } else {
                    let w = k.ld(wq, wi);
                    v.push(Raw::Q(sa, w, dh));
                }
            }
            return v;
        }
        for i in 0..nb {
            let ic = k.u(i * wg);
            let col = k.iadd(lid, ic);
            let col = if (i + 1) * wg > bn { let l = k.u(bn - 1); let lt = k.ult(col, l); k.select_u(lt, col, l) } else { col };
            let cg = k.iadd(n0, col);
            let over = k.ult(last_col, cg);
            let cg = k.select_u(over, last_col, cg);
            let bi = k.imul(cg, kb);
            let bi = k.iadd(bi, kblk);
            let four = k.u(4);
            let wi = k.imul(bi, four);
            let wi = k.iadd(wi, hw);
            let w0 = k.ld(wq, wi);
            let wi1 = k.iadd(wi, one);
            let w1 = k.ld(wq, wi1);
            let dh = k.ld(ws, bi);
            let sa = { let b = k.u(bm); let r = k.iadd(col, b); k.imul(r, rsc) };
            v.push(Raw::B(sa, w0, w1, dh));
        }
        v
    };
    let store = |k: &mut Kernel, v: &[Raw], buf: Word| {
        let eight = k.u(8);
        let m15 = k.u(15);
        for r in v {
            match *r {
                Raw::A(sa, val) => {
                    let at = k.iadd(sa, buf);
                    k.sst(sh, at, val);
                }
                Raw::S(code, val) => {
                    let two = k.u(2);
                    let three = k.u(3);
                    let q = k.shr(code, two);
                    let q = k.iadd(q, buf);
                    let ci = k.and(code, three);
                    for e in 0..4u32 {
                        let w_ = k.comp(val, e);
                        let ec = k.u(e);
                        let qi = k.iadd(q, ec);
                        k.sst_comp(sh, qi, ci, w_);
                    }
                }
                Raw::Q(sa, word, dh) => {
                    let d = k.ieee_f16(dh, false);
                    let vals: Vec<Word> = (0..8u32)
                        .map(|c| {
                            let s_ = k.u(8 * (c % 4) + 4 * (c / 4));
                            let x = k.shr(word, s_);
                            let x = k.and(x, m15);
                            let x = k.xor(x, eight);
                            let x = k.isub(x, eight);
                            let f = k.s2f(x);
                            k.fmul(f, d)
                        })
                        .collect();
                    let packed: Vec<Word> = (0..4).map(|p| pack16(k, vals[2 * p], vals[2 * p + 1])).collect();
                    let v4 = k.uvec4([packed[0], packed[1], packed[2], packed[3]]);
                    let at = k.iadd(sa, buf);
                    k.sst(sh, at, v4);
                }
                Raw::T(sa, f, dh) => {
                    let d = k.ieee_f16(dh, false);
                    let c15 = k.f(15.0);
                    let c8m = k.f(7.5);
                    let c16 = k.f(16.0);
                    let vals: Vec<Word> = f
                        .iter()
                        .map(|&x| {
                            let x = k.fmul(x, c15);
                            let nn = k.round_even(x);
                            let big = k.fgt(nn, c8m);
                            let nm = k.fsub(nn, c16);
                            let q = k.select_f(big, nm, nn);
                            k.fmul(q, d)
                        })
                        .collect();
                    let packed: Vec<Word> = (0..4).map(|p| pack16(k, vals[2 * p], vals[2 * p + 1])).collect();
                    let v4 = k.uvec4([packed[0], packed[1], packed[2], packed[3]]);
                    let at = k.iadd(sa, buf);
                    k.sst(sh, at, v4);
                }
                Raw::B(sa, w0, w1, dh) => {
                    let d = k.ieee_f16(dh, false);
                    for (i, word) in [w0, w1].into_iter().enumerate() {
                        let vals: Vec<Word> = (0..8u32)
                            .map(|c| {
                                let s_ = k.u(8 * (c % 4) + 4 * (c / 4));
                                let x = k.shr(word, s_);
                                let x = k.and(x, m15);
                                let x = k.xor(x, eight);
                                let x = k.isub(x, eight);
                                let f = k.s2f(x);
                                k.fmul(f, d)
                            })
                            .collect();
                        let packed: Vec<Word> = (0..4).map(|p| pack16(k, vals[2 * p], vals[2 * p + 1])).collect();
                        let v4 = k.uvec4([packed[0], packed[1], packed[2], packed[3]]);
                        let ic = k.u(i as u32);
                        let at = k.iadd(sa, ic);
                        let at = k.iadd(at, buf);
                        k.sst(sh, at, v4);
                    }
                }
            }
        }
    };
    let compute = |k: &mut Kernel, buf: Word| {
        let a: Vec<_> = (0..tm)
            .map(|i| {
                let r = { let c = k.u(i * rt); k.iadd(lr0, c) };
                if asw {
                    // Fragment r / 8: 16 vec4 from (r / 8) · 16, this lane's at + lane.
                    let at = k.shl(r, one);
                    let at = k.iadd(at, lane);
                    let at = k.iadd(at, buf);
                    let q = k.sld(sh, at);
                    let ws_: Vec<_> = (0..4).map(|e| k.comp(q, e)).collect();
                    return k.coop_from_words(ta, &ws_);
                }
                let at = k.imul(r, rsc);
                let at = k.iadd(at, buf);
                k.coop_load_shared(ta, sh, at, false, rs)
            })
            .collect();
        for j in 0..tn as usize {
            if j > 0 {
                fence(k, 8);
            }
            let c = { let cc = k.u(bm + j as u32 * 16); k.iadd(lc0, cc) };
            let at = k.imul(c, rsc);
            let at = k.iadd(at, buf);
            let bj = k.coop_load_shared(tb, sh, at, true, rs);
            for i in 0..tm as usize {
                let v = accs[i * tn as usize + j];
                let c = k.get(v);
                let c = k.coop_muladd(tc, a[i], bj, c);
                k.set(v, c);
            }
        }
    };
    // The loop's bound kdim, read through the rows (m < 2^30): not a constant for NIR.
    let kd_dyn = {
        let s30 = k.u(30);
        let hi = k.shr(m, s30);
        let kc = k.u(kdim);
        k.iadd(kc, hi)
    };
    let s16c = k.u(16);
    let tilec = k.u(tile);
    let first = load(&mut k, zero_u);
    store(&mut k, &first, zero_u);
    let ahead = load(&mut k, s16c);
    // The raw words held across a step in function variables (vectors and scalars, not matrices).
    let mut vars = Vec::new();
    for r in &ahead {
        match *r {
            Raw::A(_, v) | Raw::S(_, v) => vars.push(vec![k.var_uvec4(v)]),
            Raw::B(_, w0, w1, dh) => vars.push(vec![k.var_u32(w0), k.var_u32(w1), k.var_u32(dh)]),
            Raw::Q(_, w, dh) => vars.push(vec![k.var_u32(w), k.var_u32(dh)]),
            Raw::T(_, f, dh) => {
                let mut vs: Vec<_> = f.iter().map(|&x| k.var_f32(x)).collect();
                vs.push(k.var_u32(dh));
                vars.push(vs);
            }
        }
    }
    k.for_(zero_u, kd_dyn, s16c, |k, k0| {
        if slmbar { k.barrier_slm() } else { k.barrier() };
        let s = k.udiv(k0, s16c);
        let cur = k.and(s, one);
        let buf = k.imul(cur, tilec);
        let nxt = k.isub(one, cur);
        let nbuf = k.imul(nxt, tilec);
        let held: Vec<Raw> = ahead
            .iter()
            .zip(&vars)
            .map(|(r, vs)| match *r {
                Raw::A(sa, _) => Raw::A(sa, k.get(vs[0])),
                Raw::S(sa, _) => Raw::S(sa, k.get(vs[0])),
                Raw::B(sa, _, _, _) => Raw::B(sa, k.get(vs[0]), k.get(vs[1]), k.get(vs[2])),
                Raw::Q(sa, _, _) => Raw::Q(sa, k.get(vs[0]), k.get(vs[1])),
                Raw::T(sa, _, _) => {
                    let mut f = [0; 8];
                    for (i, x) in f.iter_mut().enumerate() {
                        *x = k.get(vs[i]);
                    }
                    Raw::T(sa, f, k.get(vs[8]))
                }
            })
            .collect();
        store(k, &held, nbuf);
        let t32 = k.u(32);
        let k2 = k.iadd(k0, t32);
        let last = k.u(kdim - 16);
        let lt = k.ult(k2, kd_dyn);
        let k2 = k.select_u(lt, k2, last);
        let v = load(k, k2);
        for (r, vs) in v.iter().zip(&vars) {
            match *r {
                Raw::A(_, val) | Raw::S(_, val) => k.set(vs[0], val),
                Raw::B(_, w0, w1, dh) => {
                    k.set(vs[0], w0);
                    k.set(vs[1], w1);
                    k.set(vs[2], dh);
                }
                Raw::Q(_, w, dh) => {
                    k.set(vs[0], w);
                    k.set(vs[1], dh);
                }
                Raw::T(_, f, dh) => {
                    for (i, &x) in f.iter().enumerate() {
                        k.set(vs[i], x);
                    }
                    k.set(vs[8], dh);
                }
            }
        }
        fence(k, 1);
        compute(k, buf);
    });
    // The epilogue of `gemm_coop_q4`'s `direct`: matrix by matrix, half(acc) or half(y + half(acc)); rows past the end written too.
    let tcb = k.coopmat_type_scoped(elem, rt, 16, 2, false);
    let row0 = k.iadd(m0, lr0);
    let col0 = k.iadd(n0, lc0);
    let nc_all = k.u(n);
    for i in 0..tm {
        for j in 0..tn {
            let c = k.get(accs[(i * tn + j) as usize]);
            let r = { let rr = k.u(i * rt); k.iadd(row0, rr) };
            let cc = { let x = k.u(j * 16); k.iadd(col0, x) };
            let at = k.imul(r, nc_all);
            let at = k.iadd(at, cc);
            match out {
                Out::F32 => k.coop_store(y, at, c, n),
                Out::Bf16 => {
                    let b = k.coop_convert(tcb, c);
                    k.coop_store(y, at, b, n);
                }
                Out::Residual => {
                    let rb = k.coop_convert(tcb, c);
                    let rf = k.coop_convert(tc, rb);
                    let old = k.coop_load(tcb, y, at, false, n);
                    let of = k.coop_convert(tc, old);
                    let sum = k.coop_add(tc, of, rf);
                    let b = k.coop_convert(tcb, sum);
                    k.coop_store(y, at, b, n);
                }
            }
        }
    }
    let tag = match out {
        Out::Bf16 => "h",
        Out::F32 => "f32",
        Out::Residual => "res",
    };
    done(format!("gemm_coop_q4r_{kdim}x{n}_{tag}_{sgm}{sgn}{tm}{tn}{}{}", if m_first { "_mf" } else { "" }, if wf16 { if wtile { "_w16t".to_string() } else { "_w16".to_string() } } else if unpack > 0 { format!("_u{unpack}") } else { String::new() } + if slmbar { "_sb" } else { "" } + if asw { "_asw" } else { "" } + if xasw { "_xasw" } else { "" } + &if fence_on { format!("_f{fpos}") } else { String::new() } + &if sgm_env > 1 { format!("_gm{sgm_env}") } else { String::new() }), k, if unpack == 3 { 6 } else { 5 })
}

/// `HERBERT_Q4R_ASW=1 HERBERT_Q4R_XASW=1` where [`gemm_coop_q4r_t`] takes X in the order of ANV's A registers (rt 8, 16 lanes, f16).
pub fn q4r_xasw(rt: u32, sg: u32) -> bool {
    std::env::var("HERBERT_Q4R_ASW").as_deref() == Ok("1") && std::env::var("HERBERT_Q4R_XASW").as_deref() == Ok("1") && rt == 8 && sg == 16 && crate::core::half16::F16
}

/// X `[rows][kdim]` f16 (binding 1, words) laid out for [`gemm_coop_q4r_t`]'s `xasw` into binding 2: vector `(f · kdim / 16 + st) · 16
/// + l` holds, word i, row `8 f + 2 i + l / 8` (the last row past the end), halves `16 st + 2 (l % 8)` and the next (ANV's A
/// register order of an 8 × 16 fragment at 16 lanes). Rows from binding 0; groups `ceil(ceil(rows / 8) · kdim / 256)`.
pub fn retile_xasw(kdim: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(256, sg);
    let state = k.buffer(0, Elem::U32);
    let x = k.buffer(1, Elem::U32);
    let xa = k.buffer(2, Elem::UVec4);
    let m = rows(&mut k, state);
    let o = k.global_id();
    let seven = k.u(7);
    let e8 = k.u(8);
    let mf = k.iadd(m, seven);
    let mf = k.udiv(mf, e8);
    let per = k.u(kdim);
    let total = k.imul(mf, per);
    let inside = k.ult(o, total);
    k.if_(inside, |k| {
        let s16 = k.u(16);
        let l = k.umod(o, s16);
        let q = k.udiv(o, s16);
        let steps = k.u(kdim / 16);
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
        let kw = k.u(kdim / 2);
        let w: Vec<Word> = (0..4u32).map(|i| {
            let r = k.u(2 * i);
            let r = k.iadd(r0, r);
            let over = k.ult(last, r);
            let r = k.select_u(over, last, r);
            let at = k.imul(r, kw);
            let at = k.iadd(at, col);
            k.ld(x, at)
        }).collect();
        let v = k.uvec4([w[0], w[1], w[2], w[3]]);
        k.st(xa, o, v);
    });
    done(format!("retile_xasw_{kdim}"), k, 3)
}

/// The 16-bit W `[n][kdim]` laid out for [`gemm_coop_q4r_t`]'s `wtile`: `[n / bn][kdim / 16][bn][16]`, from `src` (binding 0) into
/// `dst` (binding 1), a `uvec4` (8 values) an invocation. Groups `ceil(n · kdim / 8 / 256)`.
pub fn retile16(n: u32, kdim: u32, bn: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(256, sg);
    let src = k.buffer(0, Elem::UVec4);
    let dst = k.buffer(1, Elem::UVec4);
    let o = k.global_id();
    let total = k.u(n * kdim / 8);
    let inside = k.ult(o, total);
    k.if_(inside, |k| {
        let two = k.u(2);
        let c2 = k.umod(o, two);
        let q = k.udiv(o, two);
        let bnc = k.u(bn);
        let r = k.umod(q, bnc);
        let q = k.udiv(q, bnc);
        let steps = k.u(kdim / 16);
        let st = k.umod(q, steps);
        let nb = k.udiv(q, steps);
        let row = k.imul(nb, bnc);
        let row = k.iadd(row, r);
        let kv = k.u(kdim / 8);
        let at = k.imul(row, kv);
        let st2 = k.imul(st, two);
        let at = k.iadd(at, st2);
        let at = k.iadd(at, c2);
        let v = k.ld(src, at);
        k.st(dst, o, v);
    });
    done(format!("retile16_{n}x{kdim}_b{bn}"), k, 2)
}

fn pack16(k: &mut Kernel, lo: Word, hi: Word) -> Word {
    if crate::core::half16::F16 {
        return k.pack_half2(lo, hi);
    }
    let a = k.f_to_half(lo);
    let b = k.f_to_half(hi);
    let s = k.u(16);
    let b = k.shl(b, s);
    k.or(a, b)
}
