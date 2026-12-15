//! Gemma's causal attention of a prefill block on `VK_NV_cooperative_matrix2`: the whole workgroup holds the matrices
//! (`Q` as `Br × hd`, `Kᵀ` as `hd × Bc`, `V` as `Bc × hd`, `S`, `P` and `O` in registers), K and V come through tensor
//! loads straight from the cache, the row maximum and the rescale factor are matrix reductions and `exp` a per-element
//! operation: no workgroup memory written by hand, no `S → P` round trip (the schema of llama.cpp's `flash_attn_cm2`).
//!
//! One group per tile of `qp` query positions of the one KV head: its `Br = qp · heads` rows are (position, head) pairs
//! (`row = position · heads + head`, which is how `q` and `out` lie: `[position][heads · hd]` is `[position · heads +
//! head][hd]`). Bindings as [`super::gemma_fatc::sdpa_tc`]: `state, q, k_cache, v_cache, out`; groups [`groups`].

use super::kernels::{done, pos};
use super::gemma_rows_kernels::STATE_VISIBLE;
use super::types::{Emitted, STATE_ROWS};
use crate::spv::{CoopElem, Elem, Kernel};

/// Groups for a block of `m` rows.
pub fn groups(m: u32, qp: u32) -> u32 {
    m.div_ceil(qp)
}

/// `elem` is the 16-bit format of Q, K, V, P and the output. One KV head (`heads` queries over it).
#[allow(clippy::too_many_arguments)]
pub fn sdpa_cm2(heads: u32, hd: u32, capacity: u32, window: u32, sg: u32, wg: u32, qp: u32, bc: u32, elem: CoopElem, opts: u32, flush: u32) -> Emitted {
    let (lazy, interior) = (opts & 1 != 0, opts & 2 != 0);
    // Ablations (the output is wrong): 4 no K load and Q·Kᵀ, 8 no V load and P·V, 16 no softmax (P = S).
    // 64: S accumulated in f16 matrices, 128: the row sum by a reduction of P (no matrix of ones).
    // 256: O accumulated in f16 matrices (half the registers: twice the rows a group can hold).
    // 512 (with 256): every `flush` steps O (f16) is added into an f32 O kept in a global scratch (binding 5), at the maximum of
    // that moment: the f16 sum covers `flush` steps only.
    let (s16, sum_red, o16) = (opts & 64 != 0, opts & 128 != 0, opts & 256 != 0);
    let flushing = o16 && opts & 512 != 0 && flush > 0;
    let (no_k, no_pv, no_soft, no_loop) = (opts & 4 != 0, opts & 8 != 0, opts & 16 != 0, opts & 32 != 0);
    let br = qp * heads;
    assert!(wg.is_multiple_of(sg) && br.is_multiple_of(16) && bc.is_multiple_of(16) && hd.is_multiple_of(16), "cm2: Br {br}, Bc {bc}, hd {hd}");
    let mut k = Kernel::new(wg, sg);
    let st = k.buffer(0, Elem::U32);
    let q = k.buffer(1, Elem::U16);
    let kc = k.buffer(2, Elem::U16);
    let vc = k.buffer(3, Elem::U16);
    let out = k.buffer(4, Elem::U16);
    let o32 = if flushing { Some(k.buffer(5, Elem::F32)) } else { None };

    let m = {
        let i = k.u(STATE_ROWS);
        k.ld(st, i)
    };
    let p0 = pos(&mut k, st);
    let vis = {
        let i = k.u(STATE_VISIBLE);
        k.ld(st, i)
    };
    let zero_u = k.u(0);
    let one_u = k.u(1);
    let qpc = k.u(qp);
    let heads_c = k.u(heads);
    let hd_c = k.u(hd);
    let bc_c = k.u(bc);
    // The tile: `qp` positions from `r0` of the block.
    let gid = k.flat_group();
    let r0 = k.imul(gid, qpc);
    let left = k.isub(m, r0);
    let short = k.ult(left, qpc);
    let rows_here = k.select_u(short, left, qpc);
    let gpos = k.iadd(p0, r0);
    let causal_end = k.iadd(gpos, rows_here);
    // The keys the tile's rows see: from the window of its first row to the end of its last (or `state[4]`).
    let (kv_end, kv_start) = if window > 0 {
        let lt = k.ult(causal_end, vis);
        let end = k.select_u(lt, vis, causal_end);
        let wc = k.u(window);
        let first = k.iadd(gpos, one_u);
        let over = k.ult(wc, first);
        let s = k.isub(first, wc);
        let start = k.select_u(over, s, zero_u);
        let al = k.u(!(bc - 1));
        let start = k.and(start, al);
        (end, start)
    } else {
        (causal_end, zero_u)
    };

    // Types.
    let ta = k.coopmat_type_scoped(elem, br, hd, 0, true);
    let tkt = k.coopmat_type_scoped(elem, hd, bc, 1, true);
    let tv = k.coopmat_type_scoped(elem, bc, hd, 1, true);
    let tpa = k.coopmat_type_scoped(elem, br, bc, 0, true);
    let tone = k.coopmat_type_scoped(elem, bc, bc, 1, true);
    let ts = k.coopmat_type_scoped(CoopElem::F32, br, bc, 2, true);
    let to = k.coopmat_type_scoped(CoopElem::F32, br, hd, 2, true);
    let to16 = k.coopmat_type_scoped(CoopElem::F16, br, hd, 2, true);
    let ts16 = k.coopmat_type_scoped(elem, br, bc, 2, true);
    let zero_s16 = k.coopmat_fill(ts16, elem, 0.0);
    let tout = k.coopmat_type_scoped(elem, br, hd, 2, true);
    let lt = k.tensor_layout_type();
    let vt = k.tensor_view_transpose_type();
    let view = k.tensor_view(vt);

    // Q: rows `r0 · heads` on, `Br` of them (a layout over `m · heads` rows: the rows past the block read as 0).
    let mh = k.imul(m, heads_c);
    let lq = k.tensor_layout(lt, mh, hd_c);
    let brc = k.u(br);
    let q0 = k.imul(r0, heads_c);
    let qa_init = k.coopmat_null(ta);
    let sq = k.tensor_slice(lt, lq, q0, brc, zero_u, hd_c);
    let qa = k.coop_load_tensor_at(ta, q, zero_u, qa_init, sq, None);
    // K and V as `[key][hd]`, as many rows as the keys the tile sees (the keys past them read as 0).
    let lk = k.tensor_layout(lt, kv_end, hd_c);

    let zero_s = k.coopmat_zero(ts);
    let zero_o = if o16 { k.coopmat_fill(to16, CoopElem::F16, 0.0) } else { k.coopmat_zero(to) };
    let tov = if o16 { to16 } else { to };
    let neg = f32::MIN / 2.0;
    let m_init = k.coopmat_fill(ts, CoopElem::F32, neg);
    let ones = k.coopmat_fill(tone, elem, 1.0);
    let mvar = k.var_of(ts, m_init);
    let lvar = k.var_of(ts, zero_s);
    let ovar = k.var_of(tov, zero_o);
    let kt_init = k.coopmat_null(tkt);
    let mflush = k.var_of(ts, m_init);
    let cnt = k.var_u32(zero_u);
    let nflush = k.var_u32(zero_u);
    let zero_o16 = k.coopmat_fill(to16, CoopElem::F16, 0.0);
    let lo32 = k.tensor_layout(lt, mh, hd_c);
    let o32_init = k.coopmat_null(to);
    let v_init = k.coopmat_null(tv);

    // The scalar functions the reductions and per-element operations call.
    let u32t = k.ty_u32();
    let f32t = k.ty_f32();
    let max2 = k.helper_fn(1, f32t, &[f32t, f32t], |k, p| k.fmax(p[0], p[1]));
    let smear = k.helper_fn(2, f32t, &[f32t, f32t], |_, p| p[0]);
    let exp_e = k.helper_fn(3, f32t, &[u32t, u32t, f32t], |k, p| k.exp(p[2]));
    let max_e = k.helper_fn(4, f32t, &[u32t, u32t, f32t, f32t], |k, p| k.fmax(p[2], p[3]));
    // (row, col, S, k0, first position of the tile, positions the tile has, state[4]) → S or "no key".
    let mask = k.helper_fn(5, f32t, &[u32t, u32t, f32t, u32t, u32t, u32t, u32t], |k, p| {
        let (row, col, e, k0, qfirst, mrem, vis) = (p[0], p[1], p[2], p[3], p[4], p[5], p[6]);
        let hc = k.u(heads);
        let ps = k.udiv(row, hc);
        let qpos = k.iadd(qfirst, ps);
        let kp = k.iadd(k0, col);
        let one = k.u(1);
        let causal = k.iadd(qpos, one);
        let (hi, lo) = if window > 0 {
            let lt = k.ult(causal, vis);
            let hi = k.select_u(lt, vis, causal);
            let wc = k.u(window);
            let over = k.ult(wc, causal);
            let s = k.isub(causal, wc);
            let z = k.u(0);
            (hi, k.select_u(over, s, z))
        } else {
            (causal, k.u(0))
        };
        let in_rows = k.ult(ps, mrem);
        let below = k.ult(kp, hi);
        let before = k.ult(kp, lo);
        let seen = k.b_not(before);
        let ok = k.land(below, seen);
        let ok = k.land(ok, in_rows);
        let n = k.f(neg);
        k.select_f(ok, e, n)
    });

    // 32: no key tile at all (the floor of what is not the loop).
    let kv_end = if no_loop { kv_start } else { kv_end };
    k.for_(kv_start, kv_end, bc_c, |k, k0| {
        let sk = k.tensor_slice(lt, lk, k0, bc_c, zero_u, hd_c);
        let s = if no_k {
            zero_s
        } else {
            let kt = k.coop_load_tensor_at(tkt, kc, zero_u, kt_init, sk, Some(view));
            if s16 {
                let a = k.coop_muladd(ts16, qa, kt, zero_s16);
                k.coop_convert(ts, a)
            } else {
                k.coop_muladd(ts, qa, kt, zero_s)
            }
        };
        if no_soft {
            let pa = k.coop_convert(tpa, s);
            let sv = k.tensor_slice(lt, lk, k0, bc_c, zero_u, hd_c);
            let v = k.coop_load_tensor_at(tv, vc, zero_u, v_init, sv, None);
            let o = k.get(ovar);
            let o = if no_pv { o } else { k.coop_muladd(to, pa, v, o) };
            k.set(ovar, o);
            return;
        }
        let s = if interior {
            // Whole tile visible to every row (no padding row, the keys before the first row, and past the window of the last)
            // needs no mask.
            let end = k.iadd(k0, bc_c);
            let g1 = k.iadd(gpos, one_u);
            let after = k.ult(g1, end);
            let before = k.b_not(after);
            let short = k.ult(rows_here, qpc);
            let full = k.b_not(short);
            let ok = k.land(before, full);
            let ok = if window > 0 {
                let lastq = k.iadd(gpos, qpc);
                let wc = k.u(window);
                let over = k.ult(wc, lastq);
                let lo = k.isub(lastq, wc);
                let lo = k.select_u(over, lo, zero_u);
                let late = k.ult(k0, lo);
                let inside = k.b_not(late);
                k.land(ok, inside)
            } else {
                ok
            };
            let sv = k.var_of(ts, s);
            let edge = k.b_not(ok);
            k.if_(edge, |k| {
                let s = k.get(sv);
                let s = k.coop_per_element(ts, s, mask, &[k0, gpos, rows_here, vis]);
                k.set(sv, s);
            });
            k.get(sv)
        } else {
            k.coop_per_element(ts, s, mask, &[k0, gpos, rows_here, vis])
        };
        let rowmax = k.coop_reduce(ts, s, true, false, max2);
        let mold = k.get(mvar);
        let mnew = k.coop_per_element(ts, rowmax, max_e, &[mold]);
        k.set(mvar, mnew);
        let sm = k.coop_sub(ts, s, mnew);
        let p = k.coop_per_element(ts, sm, exp_e, &[]);
        let dm = k.coop_sub(ts, mold, mnew);
        let em = k.coop_per_element(ts, dm, exp_e, &[]);
        let pa = k.coop_convert(tpa, p);
        let rowsum = if sum_red {
            let sumf = k.helper_fn(6, f32t, &[f32t, f32t], |k, p| k.fadd(p[0], p[1]));
            k.coop_reduce(ts, p, true, false, sumf)
        } else {
            k.coop_muladd(ts, pa, ones, zero_s)
        };
        let l = k.get(lvar);
        let l = k.coop_mul(ts, em, l);
        let l = k.coop_add(ts, l, rowsum);
        k.set(lvar, l);
        if lazy {
            // O is rescaled only when a maximum moved (any row of the group).
            let up = k.coop_sub(ts, mnew, mold);
            let any = k.coop_reduce(ts, up, true, true, max2);
            let moved = k.coop_first(ts, any);
            let zero_f = k.f(0.0);
            let moved = k.fgt(moved, zero_f);
            k.if_(moved, |k| {
                let emd = if o16 {
                    let e16 = k.coop_convert(ts16, em);
                    k.coop_reduce(to16, e16, true, false, smear)
                } else {
                    k.coop_reduce(to, em, true, false, smear)
                };
                let o = k.get(ovar);
                let o = k.coop_mul(tov, o, emd);
                k.set(ovar, o);
            });
        } else {
            let emd = if o16 {
                let e16 = k.coop_convert(ts16, em);
                k.coop_reduce(to16, e16, true, false, smear)
            } else {
                k.coop_reduce(to, em, true, false, smear)
            };
            let o = k.get(ovar);
            let o = k.coop_mul(tov, o, emd);
            k.set(ovar, o);
        }
        let o = k.get(ovar);
        let o = if no_pv {
            o
        } else {
            let sv = k.tensor_slice(lt, lk, k0, bc_c, zero_u, hd_c);
            let v = k.coop_load_tensor_at(tv, vc, zero_u, v_init, sv, None);
            k.coop_muladd(tov, pa, v, o)
        };
        k.set(ovar, o);
        if let (true, Some(o32)) = (flushing, o32) {
            let c = k.get(cnt);
            let c1 = k.iadd(c, one_u);
            k.set(cnt, c1);
            let fc = k.u(flush);
            let due = k.ieq(c1, fc);
            k.if_(due, |k| {
                let mcur = k.get(mvar);
                let mf = k.get(mflush);
                let part = k.get(ovar);
                let part = k.coop_convert(to, part);
                let nfv = k.get(nflush);
                let first = k.ieq(nfv, zero_u);
                let so32 = k.tensor_slice(lt, lo32, q0, brc, zero_u, hd_c);
                k.if_else(
                    first,
                    |k| k.coop_store_tensor(o32, zero_u, part, so32, None),
                    |k| {
                        k.barrier();
                        let old = k.coop_load_tensor_at(to, o32, zero_u, o32_init, so32, None);
                        let d = k.coop_sub(ts, mf, mcur);
                        let f = k.coop_per_element(ts, d, exp_e, &[]);
                        let fd = k.coop_reduce(to, f, true, false, smear);
                        let old = k.coop_mul(to, old, fd);
                        let nw = k.coop_add(to, old, part);
                        k.coop_store_tensor(o32, zero_u, nw, so32, None);
                    },
                );
                k.barrier();
                k.set(mflush, mcur);
                k.set(ovar, zero_o16);
                k.set(cnt, zero_u);
                let n1 = k.iadd(nfv, one_u);
                k.set(nflush, n1);
            });
        }
    });

    let l = k.get(lvar);
    let ld = k.coop_reduce(to, l, true, false, smear);
    let o = k.get(ovar);
    // With flushing, the steps since the last flush join the f32 O at the final maximum.
    let o = if let (true, Some(o32)) = (flushing, o32) {
        let part = k.coop_convert(to, o);
        let acc = k.var_of(to, part);
        let nfv = k.get(nflush);
        let any = k.ult(zero_u, nfv);
        k.if_(any, |k| {
            k.barrier();
            let so32 = k.tensor_slice(lt, lo32, q0, brc, zero_u, hd_c);
            let old = k.coop_load_tensor_at(to, o32, zero_u, o32_init, so32, None);
            let mcur = k.get(mvar);
            let mf = k.get(mflush);
            let d = k.coop_sub(ts, mf, mcur);
            let f = k.coop_per_element(ts, d, exp_e, &[]);
            let fd = k.coop_reduce(to, f, true, false, smear);
            let old = k.coop_mul(to, old, fd);
            let part = k.get(acc);
            let nw = k.coop_add(to, old, part);
            k.set(acc, nw);
        });
        k.get(acc)
    } else {
        o
    };
    let o16 = o16 && !flushing;
    let od = if o16 {
        let ld16 = k.coop_convert(to16, ld);
        let o = k.coop_div(to16, o, ld16);
        if elem == CoopElem::F16 { o } else { k.coop_convert(tout, o) }
    } else {
        let o = k.coop_div(to, o, ld);
        k.coop_convert(tout, o)
    };
    let lo = k.tensor_layout(lt, mh, hd_c);
    let so = k.tensor_slice(lt, lo, q0, brc, zero_u, hd_c);
    k.coop_store_tensor(out, zero_u, od, so, None);
    done(format!("g_sdpa_cm2_h{heads}d{hd}c{capacity}w{window}_q{qp}b{bc}w{wg}o{opts}f{flush}"), k, if flushing { 6 } else { 5 })
}
