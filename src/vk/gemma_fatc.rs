//! Gemma's causal attention of a prefill block on the tensor cores: the online
//! softmax of [`super::fatc::sdpa_tc`] (`S = Q·Kᵀ` and `O += P·V` as 16 × 16 × 16
//! cooperative matrices, f32 accumulators), with what Gemma needs beside it: no
//! softmax scale (the heads are normed), a sliding window that skips the tiles
//! before it, a bidirectional group (`state[4]`, the sliding layers show a row
//! everything up to it), `q` and `out` as `[row][heads · hd]` with no gate, and
//! the cache laid out `[kv head][position][hd]`. With `full` (the vision tower,
//! EmbeddingGemma 2's encoder) the attention is bidirectional over the block's
//! rows, K and V laid out `[row][kv head][hd]`, and a `window` shows each row
//! the keys within `window` positions on either side.
//!
//! One group per (tile of `tm` · `qtiles` query positions, KV head), one
//! subgroup per query head of the KV head's group and per tile; the subgroups
//! share the K and V tiles staged in workgroup memory. `tm`, the rows of a
//! tile, is half the subgroup (two lanes a row in the softmax): 16 at 32 lanes,
//! 8 at 16 lanes on the `8 × 16 × 16` matrices of Intel's Xe2 (ANV offers no
//! others), Q, P, S and O then `8 × 16` tiles and K and V `16 × 16` ones.

use super::dntc::zero_unless;
use super::gemma_rows_kernels::STATE_VISIBLE;
use super::kernels::{done, pos};
use super::types::{Emitted, STATE_ROWS};
use crate::spv::{CoopElem, Elem, Kernel};

const T16: u32 = 16;

/// Workgroup memory, bytes: K and V tiles, and per subgroup S (f32) and P (16-bit), for tiles of `tm` rows.
#[allow(clippy::too_many_arguments)]
pub fn shared_bytes(heads: u32, kv_heads: u32, hd: u32, bk: u32, qtiles: u32, direct: bool, hg: u32, alias: bool, dsplit: u32, tm: u32) -> u32 {
    let g = hg.min(heads / kv_heads);
    let rs = hd / 8 + 1;
    let pr = bk / 8 + 1;
    let tiles = if direct { 0 } else if alias { bk * rs * 16 } else { 2 * bk * rs * 16 };
    // S per (head, tile); with `dsplit` a private 16 × 16 f32 scratch and P per subgroup of the split.
    let own = if dsplit > 1 { g * qtiles * dsplit * 256 * 4 } else { 0 };
    tiles + g * qtiles * (tm * bk * 4 + dsplit * tm * pr * 16) + own
}

/// Groups for a block of `m` rows, tiles of `tm` rows.
pub fn groups(heads: u32, kv_heads: u32, m: u32, qtiles: u32, hg: u32, tm: u32) -> u32 {
    m.div_ceil(tm * qtiles) * kv_heads * ((heads / kv_heads) / hg.min(heads / kv_heads))
}

/// With `direct` the K and V fragments are loaded from the cache into the matrices as they are used (no staging in workgroup memory, no
/// barrier of the workgroup; needs `pv == elem`).
///
/// `elem` is the type of Q and K (the cache's), `pv` the type of P and V in `O += P·V`: with `pv` f16 over a bf16 cache the V rows are widened
/// to f16 as they are staged (exact in range) and P keeps 11 bits instead of 8. Bindings `state, q, k_cache (as uvec4), v_cache (as uvec4),
/// out`; groups [`groups`].
#[allow(clippy::too_many_arguments)]
pub fn sdpa_tc(heads: u32, kv_heads: u32, hd: u32, capacity: u32, window: u32, sg: u32, bk: u32, qtiles: u32, qreg: bool, elem: CoopElem, pv: CoopElem, direct: bool, hg: u32, lazy: bool, prefetch: bool, alias: bool, fine: bool, full: bool, dsplit: u32, v16: bool, s_f16: bool, pvt: bool, pvo: bool, spec: u32) -> Emitted {
    sdpa_tc_vt(heads, kv_heads, hd, capacity, window, sg, bk, qtiles, qreg, elem, pv, direct, hg, lazy, prefetch, alias, fine, full, dsplit, v16, s_f16, pvt, pvo, spec, false, 1, 0, 0)
}

/// [`sdpa_tc`] with `vt` (`sdpa.vt`, needs `direct`): binding 3 is the transposed copy of the V cache ([`v_transpose`]'s,
/// `[kv_head][position / 16][hd][position % 16]`), whose B fragments of `O += P·V` load column-major as K's do (ANV: two vector loads a lane instead
/// of one 16-bit load per value). The same products in the same order as over the V cache: the same sums.
///
/// `dr` (`sdpa.dr`, direct only): the output channels of a pair in `dr` slices, each its own workgroup (the groups × `dr`, the slice
/// the fastest): every slice computes S and the softmax whole, in the same order (the same P), and `O += P·V` for its `hd / dr`
/// channels only, so `hd / 16 / dr` accumulators live instead of `hd / 16` (d512: 32 of 8 registers each against ANV's 128 at
/// SIMD16). The same sums; S computed `dr` times.
///
/// `split` (`sdpa.g`, direct only): the attention in two dispatches over the same pairs and steps. Pass 1 (`split` 1) computes S and
/// the softmax once and writes, for the block's rows (`held` of them), P (f16, `[head][row][key]`, binding 5), each step's row
/// factor (`[head][row][step]`, binding 6) and the final sum l (`[head][row]`, binding 7), no O; pass 2 (`split` 2, with `dr`)
/// replays `O = diag(factor)·O + P·V` step by step from them and writes bf16(O / l). The same values in the same order: the
/// same sums, without S computed again by each slice.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_tc_vt(heads: u32, kv_heads: u32, hd: u32, capacity: u32, window: u32, sg: u32, bk: u32, qtiles: u32, qreg: bool, elem: CoopElem, pv: CoopElem, direct: bool, hg: u32, lazy: bool, prefetch: bool, alias: bool, fine: bool, full: bool, dsplit: u32, v16: bool, s_f16: bool, pvt: bool, pvo: bool, spec: u32, vt: bool, dr: u32, split: u32, held: u32) -> Emitted {
    assert!(split == 0 || (direct && dsplit == 1 && !pvt && spec == 0 && !fine && !full && held > 0 && (split == 2 || dr == 1)), "split {split}: direct, one subgroup a pair, pass 1 without dr");
    // Experimental global-attention layouts. Both preserve the same FP16 probabilities.
    let global_split = window == 0 && split != 0;
    let direct_probability_store = global_split && std::env::var_os("HERBERT_G31_SDPA_DIRECT_P").is_some();
    let tiled_probabilities = global_split && std::env::var_os("HERBERT_G31_SDPA_TILED_P").is_some();
    assert!(!vt || (direct && !full && !pvt), "vt: the direct path over the transposed V cache");
    assert!(dr == 1 || (direct && dsplit == 1 && !pvt && spec == 0 && (hd / T16).is_multiple_of(dr) && (hd / T16 / dr).is_multiple_of(bk / T16)), "dr {dr}: direct, whole output tile groups a slice");
    // `spec` producer subgroups beside the consumers: K and V in two tiles, V(j) loaded while S(j) is computed, K(j+1) while
    // softmax and P·V run (no copy-async on Vulkan: the overlap is the one of different subgroups).
    let alias = alias && spec == 0;
    let fine = fine && spec == 0;
    let gall = heads / kv_heads;
    let g = hg.min(gall);
    assert!(gall % g == 0, "{g} heads a group of {gall}");
    let ng = gall / g;
    assert!(dsplit == 1 || (dsplit == 2 && (bk / T16) % dsplit == 0 && (hd / T16) % dsplit == 0 && !direct && !lazy && !prefetch), "dsplit {dsplit}");
    let nc = g * qtiles * dsplit;
    let wg_c = nc * sg;
    let wg = wg_c + spec * sg;
    let cells = hd / 8;
    let tm = sg / 2;
    assert!(sg == 16 || sg == 32, "wave {sg}");
    assert!(tm == T16 || (!pvt && dsplit == 1 && spec == 0), "tiles of {tm} rows: no pvt, dsplit or spec");
    assert!((bk == 16 || bk == 32) && hd.is_multiple_of(32) && (direct || (bk * cells).is_multiple_of(wg_c)), "wave {sg}, bk {bk}, hd {hd}, {g} heads per KV head");
    assert!(spec == 0 || (!direct && !prefetch && dsplit == 1 && !fine && (bk * cells).is_multiple_of(spec * sg)), "spec {spec}: staged, one subgroup per pair, no fine");
    assert!(!direct || (pv == elem && capacity.is_multiple_of(bk)), "direct: P and V as Q and K, a capacity of whole steps");
    assert!(!full || !direct, "full: the vision layout, staged");
    assert!(!pvt || (dsplit == 1 && !direct && !prefetch), "pvt: O^T = V^T·P^T, one subgroup a pair, staged");
    // One K tile shared across the query-head subgroups in the global score pass.
    // These dimensions fit within the G31's 48 KiB workgroup-memory limit.
    let staged_keys = split == 1 && window == 0 && hd == 512 && bk == 32 && qtiles == 1
        && g <= 8 && sg == 16 && std::env::var_os("HERBERT_G31_SDPA_STAGE_K").is_some();
    let mut k = Kernel::new(wg, sg);
    let st = k.buffer(0, Elem::U32);
    let q = k.buffer(1, Elem::U16);
    let kc4 = k.buffer(2, if direct && !staged_keys { Elem::U16 } else { Elem::UVec4 });
    let vc4 = k.buffer(3, if direct { Elem::U16 } else { Elem::UVec4 });
    let out = k.buffer(4, Elem::U16);
    // `split`: P, the row factors and l between the two passes.
    let gbufs = (split > 0).then(|| (k.buffer(5, if split == 1 { Elem::UVec4 } else { Elem::U16 }), k.buffer(6, Elem::F32), k.buffer(7, Elem::F32)));
    let rs = cells + 1;
    let (kbuf, vbuf) = if direct {
        (k.shared_vec4(if staged_keys { bk * rs } else { 1 }), k.shared_vec4(1))
    } else if alias {
        let b = k.shared_vec4(bk * rs);
        (b, b)
    } else {
        (k.shared_vec4(bk * rs), k.shared_vec4(bk * rs))
    };
    let sl = tm * bk;
    let sscr = k.shared(g * qtiles * sl, true);
    let pr = bk / 8 + 1;
    let pscr = k.shared_vec4(g * qtiles * dsplit * tm * pr);
    // With `dsplit`: a private 16 × 16 scratch per subgroup for the row factors and the output tiles.
    let oscr = if dsplit > 1 { Some(k.shared(g * qtiles * dsplit * 256, true)) } else { None };
    let m = {
        let i = k.u(STATE_ROWS);
        k.ld(st, i)
    };
    let p0 = pos(&mut k, st);
    let vis = {
        let i = k.u(STATE_VISIBLE);
        k.ld(st, i)
    };
    let gid = k.flat_group();
    let drc = k.u(dr);
    let slice = k.umod(gid, drc);
    let gid = k.udiv(gid, drc);
    let kvc = k.u(kv_heads);
    let kvh = k.umod(gid, kvc);
    let rest = k.udiv(gid, kvc);
    let ngc = k.u(ng);
    let gh = k.umod(rest, ngc);
    let qt = k.udiv(rest, ngc);
    let qtc = k.u(tm);
    let gtc = k.u(tm * qtiles);
    let g0 = k.imul(qt, gtc);
    let t = k.local_id();
    let sgid = k.subgroup_id();
    let lane = k.lane();
    let zero_u = k.u(0);
    let one_u = k.u(1);
    let gc = k.u(g);
    // Subgroups of a (head, tile) pair take a half of the output channels each (`dp`).
    let gq_c = k.u(g * qtiles);
    let pair = k.umod(sgid, gq_c);
    let dp = k.udiv(sgid, gq_c);
    let hs = k.umod(pair, gc);
    let ptile = k.udiv(pair, gc);
    let po = k.imul(ptile, qtc);
    let r0 = k.iadd(g0, po);
    let gallc = k.u(gall);
    let h = k.imul(kvh, gallc);
    let hb = k.imul(gh, gc);
    let h = k.iadd(h, hb);
    let h = k.iadd(h, hs);
    let hdc = k.u(hd);
    let widthc = k.u(heads * hd);
    // The keys of the group's rows: from the window of its first row to the end of its last (or `state[4]`).
    let left = k.isub(m, g0);
    let short = k.ult(left, gtc);
    let rows_here = k.select_u(short, left, gtc);
    let gpos = k.iadd(p0, g0);
    let causal_end = k.iadd(gpos, rows_here);
    let first_pos = k.iadd(p0, r0);
    let all_end = k.iadd(p0, m);
    let (kv_end, kv_start) = if full && window > 0 {
        // `full` with a window: bidirectional, from the first row's `window` keys before it to the last row's `window` after it
        // (EmbeddingGemma 2's sliding layers, `|q − k| ≤ window`).
        let wc = k.u(window);
        let over = k.ult(wc, gpos);
        let s = k.isub(gpos, wc);
        let start = k.select_u(over, s, zero_u);
        let e = k.iadd(causal_end, wc);
        let lt = k.ult(e, all_end);
        let end = k.select_u(lt, e, all_end);
        (end, start)
    } else if full {
        (all_end, zero_u)
    } else if window > 0 {
        let lt = k.ult(causal_end, vis);
        let end = k.select_u(lt, vis, causal_end);
        let wc = k.u(window);
        let first = k.iadd(gpos, one_u);
        let over = k.ult(wc, first);
        let s = k.isub(first, wc);
        let start = k.select_u(over, s, zero_u);
        (end, start)
    } else {
        (causal_end, zero_u)
    };
    // Direct fragments read whole steps: start on a step boundary (the row's own range masks what is before it).
    let kv_start = if direct {
        let m = k.u(!(bk - 1));
        k.and(kv_start, m)
    } else {
        kv_start
    };
    // This lane's row of the tile and half of the keys of a step.
    let lr = k.shr(lane, one_u);
    let half = k.and(lane, one_u);
    let row = k.iadd(r0, lr);
    let row_in = k.ult(row, m);
    let qpos = k.iadd(first_pos, lr);
    let causal = k.iadd(qpos, one_u);
    // The row's own visible range [lo, hi).
    let (hi, lo) = if full && window > 0 {
        let wc = k.u(window);
        let over = k.ult(wc, qpos);
        let s = k.isub(qpos, wc);
        let lo = k.select_u(over, s, zero_u);
        let e = k.iadd(causal, wc);
        let lt = k.ult(e, all_end);
        let hi = k.select_u(lt, e, all_end);
        (hi, lo)
    } else if full {
        (all_end, zero_u)
    } else if window > 0 {
        let lt = k.ult(causal, vis);
        let hi = k.select_u(lt, vis, causal);
        let wc = k.u(window);
        let over = k.ult(wc, causal);
        let s = k.isub(causal, wc);
        let lo = k.select_u(over, s, zero_u);
        (hi, lo)
    } else {
        (causal, zero_u)
    };
    let cpl = bk / 2;
    let cplc = k.u(cpl);
    let c0 = k.imul(half, cplc);
    let slc = k.u(sl);
    let sbase = k.imul(pair, slc);
    let o256 = k.u(256);
    let obase = k.imul(sgid, o256);
    let pqc = k.u(tm * pr);
    let pbase = k.imul(sgid, pqc);
    let hq = k.imul(h, hdc);
    let qbase = k.imul(r0, widthc);
    let qbase = k.iadd(qbase, hq);
    let ta = k.coopmat_type(elem, tm, T16, 0);
    let tb = k.coopmat_type(elem, T16, T16, 1);
    let tpa = k.coopmat_type(pv, tm, T16, 0);
    let tpb = k.coopmat_type(pv, T16, T16, 1);
    let tc = k.coopmat_type(CoopElem::F32, tm, T16, 2);
    let zero_acc = k.coopmat_zero(tc);
    let n_own = if split == 1 { 0 } else { hd / T16 / dsplit / dr };
    let o_vars: Vec<_> = (0..n_own).map(|_| k.var_of(tc, zero_acc)).collect();
    let own_n0 = {
        let c = k.u(n_own);
        k.imul(dp, c)
    };
    // `dr`: this workgroup's slice of the output channels, in 16-channel tiles (0 without).
    let dr_n0 = {
        let c = k.u(n_own);
        k.imul(slice, c)
    };
    let q_vars: Option<Vec<_>> = (qreg && split != 2).then(|| {
        (0..hd / T16)
            .map(|d| {
                let dq = k.u(d * T16);
                let qa = k.iadd(qbase, dq);
                let a = k.coop_load(ta, q, qa, false, heads * hd);
                k.var_of(ta, a)
            })
            .collect()
    });
    let neg = k.f(f32::MIN);
    let zero_f = k.f(0.0);
    let mvar = k.var_f32(neg);
    let lvar = k.var_f32(zero_f);
    let cellsc = k.u(cells);
    // `full`: K and V as the vision tower leaves them, `[row][head][hd]`: a head starts `cells` in, a position is `kv_heads · cells` on.
    let kvb = if full { k.u(cells) } else { k.u(capacity * cells) };
    let kvb = k.imul(kvh, kvb);
    let posc = k.u(if full { kv_heads * cells } else { cells });
    let kvbe = k.u(capacity * hd);
    let kvbe = k.imul(kvh, kvbe);
    let rsc = k.u(rs);
    let bkc = k.u(bk);
    let prc = k.u(pr);
    let s16 = k.u(16);
    let row_factor = |k: &mut Kernel, v: rspirv::spirv::Word| {
        let (fscr, fbase) = match oscr {
            Some(o) => (o, obase),
            None => (sscr, sbase),
        };
        let at = k.imul(lr, s16);
        let eight = k.u(8);
        let ho = k.imul(half, eight);
        let at = k.iadd(at, ho);
        let at = k.iadd(at, fbase);
        for i in 0..8 {
            let ic = k.u(i);
            let a = k.iadd(at, ic);
            k.sst(fscr, a, v);
        }
        k.sg_barrier();
        // With `pvt` the accumulators are O^T (channels × rows): the factor is per column, the matrix loaded column-major.
        let c = k.coop_load_shared(tc, fscr, fbase, pvt, T16);
        k.sg_barrier();
        c
    };
    // The K and V rows of the step at `k0` (zero past the keys of the group), as (staging address, K, V) per word of the thread.
    let load_tile_g = |k: &mut Kernel, k0: rspirv::spirv::Word, part: u32, t: rspirv::spirv::Word, wg: u32| -> Vec<(rspirv::spirv::Word, rspirv::spirv::Word, rspirv::spirv::Word)> {
        let mut v = Vec::new();
        for x in 0..if direct && !staged_keys { 0 } else { (bk * cells) / wg } {
            let xc = k.u(x * wg);
            let e = k.iadd(t, xc);
            let j = k.udiv(e, cellsc);
            let c = k.umod(e, cellsc);
            let kp = k.iadd(k0, j);
            let ok = k.ult(kp, kv_end);
            let kp = k.select_u(ok, kp, zero_u);
            let at = k.imul(kp, posc);
            let at = k.iadd(at, kvb);
            let at = k.iadd(at, c);
            // `part`: 0 both, 1 only K (V is a copy of it), 2 only V (so is K).
            let (kv, vv) = match part {
                1 => {
                    let kv = k.ld(kc4, at);
                    let kv = zero_unless(k, ok, kv);
                    (kv, kv)
                }
                2 => {
                    let vv = k.ld(vc4, at);
                    let vv = zero_unless(k, ok, vv);
                    (vv, vv)
                }
                _ => {
                    let kv = k.ld(kc4, at);
                    let kv = zero_unless(k, ok, kv);
                    let vv = k.ld(vc4, at);
                    let vv = zero_unless(k, ok, vv);
                    (kv, vv)
                }
            };
            // bf16 → f16, word by word (the high half through its own widening).
            let vv = if pv != elem && !v16 {
                let ws: Vec<_> = (0..4)
                    .map(|i| {
                        let w = k.comp(vv, i);
                        let lo = k.lo_f(w);
                        let hi = k.hi_f(w);
                        let lo = k.f_to_f16_fast(lo);
                        let hi = k.f_to_f16_fast(hi);
                        let s16 = k.u(16);
                        let hi = k.shl(hi, s16);
                        k.or(lo, hi)
                    })
                    .collect();
                k.uvec4([ws[0], ws[1], ws[2], ws[3]])
            } else {
                vv
            };
            let sa = k.imul(j, rsc);
            let sa = k.iadd(sa, c);
            v.push((sa, kv, vv));
        }
        v
    };
    let store_tile = |k: &mut Kernel, v: &[(rspirv::spirv::Word, rspirv::spirv::Word, rspirv::spirv::Word)], part: u32| {
        for &(sa, kv, vv) in v {
            if part != 2 {
                k.sst(kbuf, sa, kv);
            }
            if part != 1 {
                k.sst(vbuf, sa, vv);
            }
        }
    };
    let load_tile = |k: &mut Kernel, k0: rspirv::spirv::Word, part: u32| load_tile_g(k, k0, part, t, wg_c);
    let alias = alias && !direct && !prefetch;
    let prefetch = prefetch && !direct;
    // The producer subgroups: the last `spec`, their lane within them, and the consumers' test.
    let is_cons = {
        let c = k.u(nc);
        k.ult(sgid, c)
    };
    let tp = {
        let c = k.u(wg_c);
        k.isub(t, c)
    };
    let wgp = spec * sg;
    // With `prefetch` the loads of the next step are issued before the computation of this one and stored after it.
    if prefetch {
        let first = load_tile(&mut k, kv_start, 0);
        store_tile(&mut k, &first, 0);
        k.barrier();
    }
    let body = |k: &mut Kernel, k0: rspirv::spirv::Word, phase: u32| {
        let next = if staged_keys {
            let keys = load_tile(k, k0, 1);
            store_tile(k, &keys, 1);
            k.barrier();
            None
        } else if prefetch {
            let n0 = k.iadd(k0, bkc);
            Some(load_tile(k, n0, 0))
        } else if alias {
            // K alone in the shared tile; V follows it once S is out.
            let t = load_tile(k, k0, 1);
            store_tile(k, &t, 1);
            None
        } else if spec > 0 {
            None
        } else {
            let t = load_tile(k, k0, 0);
            store_tile(k, &t, 0);
            None
        };
        if !direct && !prefetch && spec == 0 {
            k.barrier();
        }
        let kbase = {
            let o = k.imul(k0, hdc);
            k.iadd(kvbe, o)
        };
        let half_live = if fine && bk == 32 && dsplit == 1 {
            let h16 = k.u(16);
            let h0 = k.iadd(k0, h16);
            Some(k.ult(h0, kv_end))
        } else {
            None
        };
        if phase != 2 && split != 2 {
        // b. S = Q·Kᵀ, tm × bk, into the subgroup's scratch. With `fine` the second 16-key half of a 32-key step is left out when
        // the group's last key is before it (its columns are masked: `P` is 0 there whatever `S` holds).
        // `s_f16` (f16 engine): S accumulated in f16 matrices (twice the tensor rate on a GeForce), widened to f32 for the softmax.
        let s_half = s_f16 && elem == CoopElem::F16;
        let (tcs, zero_s) = if s_half {
            let t = k.coopmat_type(CoopElem::F16, tm, T16, 2);
            // A zero of the f16 accumulator type by conversion (the f32 zero constant would not be of its component type).
            let z = k.coop_convert(t, zero_acc);
            (t, z)
        } else {
            (tc, zero_acc)
        };
        let svars: Vec<_> = (0..bk / T16).map(|_| k.var_of(tcs, zero_s)).collect();
        // With `dsplit` a subgroup takes `bk / 16 / dsplit` of the key tiles, the other subgroup of the pair the rest.
        let kt_own = (bk / T16 / dsplit) as usize;
        let kt0 = {
            let c = k.u(kt_own as u32);
            k.imul(dp, c)
        };
        let s_body = |k: &mut Kernel, nj: usize| {
            for d in 0..hd / T16 {
                let a = match &q_vars {
                    Some(v) => k.get(v[d as usize]),
                    None => {
                        let dq = k.u(d * T16);
                        let qa = k.iadd(qbase, dq);
                        k.coop_load(ta, q, qa, false, heads * hd)
                    }
                };
                for (j, &sv) in svars.iter().enumerate().take(nj) {
                    // The key tile `j` of the subgroup: `kt0 + j` (columns of K in the staged tile).
                    let b = if dsplit > 1 {
                        let jt = k.u(j as u32);
                        let jt = k.iadd(kt0, jt);
                        let t16 = k.u(T16 * rs);
                        let jrow = k.imul(jt, t16);
                        let dcol = k.u(d * 2);
                        let bi = k.iadd(jrow, dcol);
                        k.coop_load_shared(tb, kbuf, bi, true, rs)
                    } else if direct && !staged_keys {
                        let o = k.u(j as u32 * T16 * hd + d * T16);
                        let at = k.iadd(kbase, o);
                        k.coop_load(tb, kc4, at, true, hd)
                    } else {
                        let bi = k.u(j as u32 * T16 * rs + d * 2);
                        k.coop_load_shared(tb, kbuf, bi, true, rs)
                    };
                    let acc = k.get(sv);
                    let acc = k.coop_muladd(tcs, a, b, acc);
                    k.set(sv, acc);
                }
            }
        };
        match half_live {
            Some(c) => k.if_else(c, |k| s_body(k, 2), |k| s_body(k, 1)),
            None => s_body(k, kt_own),
        }
        for (j, &sv) in svars.iter().enumerate().take(kt_own) {
            let acc = k.get(sv);
            let acc = if s_half { k.coop_convert(tc, acc) } else { acc };
            let jt = k.u(j as u32 * T16);
            let cols = {
                let c = k.u(kt_own as u32 * T16);
                k.imul(dp, c)
            };
            let jo = k.iadd(cols, jt);
            let at = k.iadd(sbase, jo);
            k.coop_store_shared(sscr, at, acc, bk);
        }
        if dsplit > 1 {
            // The other half of S is the pair's other subgroup's.
            k.barrier();
        } else {
            k.sg_barrier();
        }
        }
        if alias {
            // Every subgroup has read K: V takes its place.
            k.barrier();
            let t = load_tile(k, k0, 2);
            store_tile(k, &t, 2);
        }
        if phase != 1 {
        // `split`: the row (head, row of the block) and this step's index in the pass buffers.
        let hrow = {
            let hc = k.u(held);
            let x = k.imul(h, hc);
            k.iadd(x, row)
        };
        let step_ix = {
            let nst = k.u(capacity / bk);
            let x = k.imul(hrow, nst);
            let st = k.udiv(k0, bkc);
            k.iadd(x, st)
        };
        let (corr, moved) = if split == 2 {
            // Pass 2: this step's row factor as pass 1 computed it (1 on the rows past the block's: no NaN from what they hold).
            let (_, cg, _) = gbufs.expect("split buffers");
            let c = k.ld(cg, step_ix);
            let one = k.f(1.0);
            let corr = k.select_f(row_in, c, one);
            let moved = {
                let up = k.fgt(one, corr);
                let none = k.f(0.0);
                let up = k.select_f(up, one, none);
                let any = k.sg_fmax(up);
                let half = k.f(0.5);
                k.fgt(any, half)
            };
            (corr, moved)
        } else {
        // c. The softmax of the lane's half row.
        let rb = k.imul(lr, bkc);
        let rb = k.iadd(rb, sbase);
        let rb = k.iadd(rb, c0);
        let kc0 = k.iadd(k0, c0);
        let mut vals = Vec::with_capacity(cpl as usize);
        let mut mx = neg;
        for c in 0..cpl {
            let cc = k.u(c);
            let at = k.iadd(rb, cc);
            let v = k.sld(sscr, at);
            let kp = k.iadd(kc0, cc);
            let past = k.ult(kp, hi);
            let before = k.ult(kp, lo);
            let seen = k.b_not(before);
            let valid = k.land(past, seen);
            let valid = k.land(valid, row_in);
            let v = k.select_f(valid, v, neg);
            mx = k.fmax(mx, v);
            vals.push(v);
        }
        let mx = k.sg_fmax_clustered(mx, 2);
        let m_old = k.get(mvar);
        let m_new = k.fmax(m_old, mx);
        let dm = k.fsub(m_old, m_new);
        let corr = k.exp(dm);
        let mut sum = zero_f;
        let mut bits = Vec::with_capacity(cpl as usize);
        for v in vals {
            let d = k.fsub(v, m_new);
            let p = k.exp(d);
            sum = k.fadd(sum, p);
            bits.push(if pv == CoopElem::F16 { k.f_to_f16_fast(p) } else { k.f_to_half(p) });
        }
        let sum = k.sg_fadd_clustered(sum, 2);
        let l_old = k.get(lvar);
        let l = k.fma(l_old, corr, sum);
        k.set(lvar, l);
        k.set(mvar, m_new);
        let pa = k.imul(lr, prc);
        let pa = k.iadd(pa, pbase);
        let cpl8 = k.u(cpl / 8);
        let ho = k.imul(half, cpl8);
        let pa = k.iadd(pa, ho);
        let packed: Vec<_> = (0..cpl / 8)
            .map(|u| {
                let words: Vec<_> = (0..4)
                    .map(|w| {
                        let lo = bits[(u * 8 + 2 * w) as usize];
                        let hi = bits[(u * 8 + 2 * w + 1) as usize];
                        let hi = k.shl(hi, s16);
                        k.or(lo, hi)
                    })
                    .collect();
                k.uvec4([words[0], words[1], words[2], words[3]])
            })
            .collect();
        if !direct_probability_store || split != 1 {
            for (u, &v) in packed.iter().enumerate() {
                let uc = k.u(u as u32);
                let at = k.iadd(pa, uc);
                k.sst(pscr, at, v);
            }
        }
        k.sg_barrier();
        if split == 1 {
            // Pass 1: the lane's half row of P and this step's factor.
            let (pgb, cg, _) = gbufs.expect("split buffers");
            k.if_(row_in, |k| {
                let capc = k.u(capacity);
                let base = if tiled_probabilities {
                    // [head][key step][query row][key within step].
                    let head_stride = k.u(held * capacity);
                    let head = k.imul(h, head_stride);
                    let held_const = k.u(held);
                    let step = k.imul(k0, held_const);
                    let query = k.imul(row, bkc);
                    let at = k.iadd(head, step);
                    let at = k.iadd(at, query);
                    k.iadd(at, c0)
                } else {
                    let at = k.imul(hrow, capc);
                    k.iadd(at, kc0)
                };
                let eight = k.u(8);
                let base = k.udiv(base, eight);
                for (u, &v) in packed.iter().enumerate() {
                    let uc = k.u(u as u32);
                    let v = if direct_probability_store {
                        v
                    } else {
                        let at = k.iadd(pa, uc);
                        k.sld(pscr, at)
                    };
                    let at = k.iadd(base, uc);
                    k.st(pgb, at, v);
                }
                let first = k.ieq(half, zero_u);
                k.if_(first, |k| k.st(cg, step_ix, corr));
            });
        }
        // d. O = diag(corr)·O + P·V; the rescale only when a row's maximum moved (a subgroup-wide test: whole matrices).
        let moved = {
            let up = k.fgt(m_new, m_old);
            let one = k.f(1.0);
            let none = k.f(0.0);
            let up = k.select_f(up, one, none);
            let any = k.sg_fmax(up);
            let half = k.f(0.5);
            k.fgt(any, half)
        };
        (corr, moved)
        };
        if split != 1 {
        if lazy {
            k.if_(moved, |k| {
                let cm = row_factor(k, corr);
                for &ov in &o_vars {
                    let o = k.get(ov);
                    let o = k.coop_mul(tc, o, cm);
                    k.set(ov, o);
                }
            });
        }
        if alias {
            k.barrier();
        }
        let cm_all = if lazy { None } else { Some(row_factor(k, corr)) };
        let pv_body = |k: &mut Kernel, nj: u32| {
            let pm: Vec<_> = (0..nj)
                .map(|j| {
                    let at = k.u(j * 2);
                    let at = k.iadd(pbase, at);
                    // O = P·V, or with `pvt` O^T = V^T·P^T: P as the column-major B, V as the column-major A, both read the way K^T is.
                    if let (2, Some((pgb, _, _))) = (split, gbufs) {
                        // Pass 2: P of the tile's rows `r0 ..` and keys `k0 + 16 j ..` as pass 1 wrote it.
                        let (at, stride) = if tiled_probabilities {
                            let head_stride = k.u(held * capacity);
                            let head = k.imul(h, head_stride);
                            let held_const = k.u(held);
                            let step = k.imul(k0, held_const);
                            let query = k.imul(r0, bkc);
                            let at = k.iadd(head, step);
                            (k.iadd(at, query), bk)
                        } else {
                            let hc = k.u(held);
                            let x = k.imul(h, hc);
                            let x = k.iadd(x, r0);
                            let capc = k.u(capacity);
                            let x = k.imul(x, capc);
                            (k.iadd(x, k0), capacity)
                        };
                        let jo = k.u(j * T16);
                        let at = k.iadd(at, jo);
                        k.coop_load(tpa, pgb, at, false, stride)
                    } else if pvt {
                        k.coop_load_shared(tpb, pscr, at, true, pr)
                    } else {
                        k.coop_load_shared(tpa, pscr, at, false, pr)
                    }
                })
                .collect();
            // With `pvo` the key tiles are the outer loop: the 32 accumulators of one pass are independent `mma`s, where the
            // n-outer order chains the two `mma` of a tile on one accumulator.
            let order: Vec<(usize, usize)> = if pvo {
                (0..pm.len()).flat_map(|j| (0..o_vars.len()).map(move |n| (j, n))).collect()
            } else {
                (0..o_vars.len()).flat_map(|n| (0..pm.len()).map(move |j| (j, n))).collect()
            };
            let mut os: Vec<rspirv::spirv::Word> = o_vars
                .iter()
                .map(|&ov| {
                    let o = k.get(ov);
                    match cm_all {
                        Some(cm) => k.coop_mul(tc, o, cm),
                        None => o,
                    }
                })
                .collect();
            for (j, n) in order {
                let p = pm[j];
                let o = os[n];
                if pvt {
                    let own = k.u(n as u32 * 2);
                    let nn0 = k.u(2);
                    let nn0 = k.imul(own_n0, nn0);
                    let col = k.iadd(nn0, own);
                    let row0 = k.u(j as u32 * T16 * rs);
                    let bi = k.iadd(row0, col);
                    let a = k.coop_load_shared(tpa, vbuf, bi, true, rs);
                    os[n] = k.coop_muladd(tc, a, p, o);
                    continue;
                }
                let b = if vt {
                    // VT[kvh][position / 16][channel][position % 16]: the fragment of keys `k0 + 16 j ..` and channels `16 n ..` is
                    // 256 contiguous values, column-major with a stride of 16 (`k0` a multiple of 16: the same offset as the cache's).
                    let o = k.u(j as u32 * T16 * hd + n as u32 * T16 * T16);
                    let at = k.iadd(kbase, o);
                    let c256 = k.u(T16 * T16);
                    let so = k.imul(dr_n0, c256);
                    let at = k.iadd(at, so);
                    k.coop_load(tpb, vc4, at, true, T16)
                } else if direct {
                    let o = k.u(j as u32 * T16 * hd + n as u32 * T16);
                    let at = k.iadd(kbase, o);
                    let c16 = k.u(T16);
                    let so = k.imul(dr_n0, c16);
                    let at = k.iadd(at, so);
                    k.coop_load(tpb, vc4, at, false, hd)
                } else {
                    let nn = k.u(n as u32 * 2);
                    let nn0 = k.u(2);
                    let nn0 = k.imul(own_n0, nn0);
                    let col = k.iadd(nn0, nn);
                    let row0 = k.u(j as u32 * T16 * rs);
                    let bi = k.iadd(row0, col);
                    k.coop_load_shared(tpb, vbuf, bi, false, rs)
                };
                os[n] = k.coop_muladd(tc, p, b, o);
            }
            for (n, &ov) in o_vars.iter().enumerate() {
                k.set(ov, os[n]);
            }
        };
        match half_live {
            Some(c) => k.if_else(c, |k| pv_body(k, 2), |k| pv_body(k, 1)),
            None => pv_body(k, bk / T16),
        }
        }
        }
        if phase != 0 {
        } else if let Some(next) = next {
            k.barrier();
            store_tile(k, &next, 0);
            k.barrier();
        } else if !direct || staged_keys {
            k.barrier();
        } else {
            k.sg_barrier();
        }
    };
    if spec == 0 {
        k.for_(kv_start, kv_end, bkc, |k, k0| body(k, k0, 0));
    } else {
        // K of the first step by the producers, then per step: S(j) | V(j), barrier, softmax and P·V(j) | K(j+1), barrier.
        let is_prod = k.b_not(is_cons);
        k.if_(is_prod, |k| {
            let first = load_tile_g(k, kv_start, 1, tp, wgp);
            store_tile(k, &first, 1);
        });
        k.barrier();
        k.for_(kv_start, kv_end, bkc, |k, k0| {
            k.if_else(
                is_cons,
                |k| body(k, k0, 1),
                |k| {
                    let v = load_tile_g(k, k0, 2, tp, wgp);
                    store_tile(k, &v, 2);
                },
            );
            k.barrier();
            k.if_else(
                is_cons,
                |k| body(k, k0, 2),
                |k| {
                    let n0 = k.iadd(k0, bkc);
                    let more = k.ult(n0, kv_end);
                    k.if_(more, |k| {
                        let kt = load_tile_g(k, n0, 1, tp, wgp);
                        store_tile(k, &kt, 1);
                    });
                },
            );
            k.barrier();
        });
    }
    let post = |k: &mut Kernel| {
    let hrow = {
        let hc = k.u(held.max(1));
        let x = k.imul(h, hc);
        k.iadd(x, row)
    };
    if let (1, Some((_, _, lg))) = (split, gbufs) {
        // Pass 1: the rows' sums for pass 2, no output.
        let l = k.get(lvar);
        let first = k.ieq(half, zero_u);
        let w = k.land(first, row_in);
        k.if_(w, |k| k.st(lg, hrow, l));
        return;
    }
    // Out: bf16(o / l), bk / 16 tiles at a time through the scratch.
    let l = match (split, gbufs) {
        (2, Some((_, _, lg))) => {
            let v = k.ld(lg, hrow);
            let one = k.f(1.0);
            k.select_f(row_in, v, one)
        }
        _ => k.get(lvar),
    };
    let one_f = k.f(1.0);
    let inv = k.fdiv(one_f, l);
    let cm = row_factor(k, inv);
    let outs: Vec<_> = o_vars
        .iter()
        .map(|&ov| {
            let o = k.get(ov);
            k.coop_mul(tc, o, cm)
        })
        .collect();
    let ob = k.imul(row, widthc);
    let ob = k.iadd(ob, hq);
    let per = (bk / T16) as usize;
    if pvt {
        // O^T tiles (channels × rows) one at a time through the subgroup's S scratch: lane (row `lr`, half of the channels).
        let eight_c = k.u(8);
        let ho = k.imul(half, eight_c);
        for (n, o) in outs.iter().enumerate() {
            k.coop_store_shared(sscr, sbase, *o, T16);
            k.sg_barrier();
            k.if_(row_in, |k| {
                for i in 0..8 {
                    let ic = k.u(i);
                    let d_in = k.iadd(ho, ic);
                    let rowoff = k.imul(d_in, s16);
                    let at = k.iadd(rowoff, lr);
                    let at = k.iadd(at, sbase);
                    let v = k.sld(sscr, at);
                    let b = k.f_to_half(v);
                    let ncol = k.u(n as u32 * T16);
                    let d = k.iadd(ncol, d_in);
                    let oa = k.iadd(ob, d);
                    k.st(out, oa, b);
                }
            });
            k.sg_barrier();
        }
    }
    if let Some(oscr) = oscr {
        // Each output tile of the subgroup through its private 16 × 16 scratch: lane (row `lr`, half of the columns).
        let eight_c = k.u(8);
        let ho = k.imul(half, eight_c);
        for (n, o) in outs.iter().enumerate() {
            k.coop_store_shared(oscr, obase, *o, T16);
            k.sg_barrier();
            k.if_(row_in, |k| {
                let rb = k.imul(lr, s16);
                let rb = k.iadd(rb, obase);
                let rb = k.iadd(rb, ho);
                let ncol = {
                    let c = k.u(n as u32 * T16);
                    let t = k.u(n_own * T16);
                    let off = k.imul(dp, t);
                    let x = k.iadd(off, c);
                    k.iadd(x, ho)
                };
                for i in 0..8 {
                    let ic = k.u(i);
                    let at = k.iadd(rb, ic);
                    let v = k.sld(oscr, at);
                    let b = k.f_to_half(v);
                    let d = k.iadd(ncol, ic);
                    let oa = k.iadd(ob, d);
                    k.st(out, oa, b);
                }
            });
            k.sg_barrier();
        }
    }
    for (grp, tiles) in outs.chunks(per).enumerate().filter(|_| oscr.is_none() && !pvt) {
        for (j, o) in tiles.iter().enumerate() {
            let jo = k.u(j as u32 * T16);
            let at = k.iadd(sbase, jo);
            k.coop_store_shared(sscr, at, *o, bk);
        }
        k.sg_barrier();
        k.if_(row_in, |k| {
            let rb = k.imul(lr, bkc);
            let rb = k.iadd(rb, sbase);
            let rb = k.iadd(rb, c0);
            let dg = k.u(grp as u32 * bk);
            let d0 = k.iadd(dg, c0);
            let c16 = k.u(T16);
            let so = k.imul(dr_n0, c16);
            let d0 = k.iadd(d0, so);
            for c in 0..cpl {
                let cc = k.u(c);
                let at = k.iadd(rb, cc);
                let o = k.sld(sscr, at);
                let b = k.f_to_half(o);
                let d = k.iadd(d0, cc);
                let oa = k.iadd(ob, d);
                k.st(out, oa, b);
            }
        });
        k.sg_barrier();
    }
    };
    if spec == 0 {
        post(&mut k);
    } else {
        k.if_(is_cons, post);
    }
    let tag = format!("{}{}{}{}{}{}{}{}{}{}{}{}", if pvo { "_pvo" } else { "" }, if pvt { "_pvt" } else { "" }, if s_f16 && elem == CoopElem::F16 { "_s16" } else { "" }, if dsplit > 1 { "_ds2" } else { "" }, if fine && bk == 32 { "_fine" } else { "" }, if prefetch { "_pre" } else { "" }, if lazy { "_lz" } else { "" }, if g < gall { format!("_hg{g}") } else { String::new() }, if direct { "_dir" } else { "" }, if qtiles > 1 { format!("_q{qtiles}") } else { String::new() }, if qreg { "_qr" } else { "" }, if spec > 0 { format!("_sp{spec}") } else { String::new() }) + if tm != T16 { "_m8" } else { "" } + if vt { "_vt" } else { "" } + &if dr > 1 { format!("_dr{dr}") } else { String::new() } + &if split > 0 { format!("_g{split}r{held}") } else { String::new() };
    let tag = tag
        + if direct_probability_store { "_pdirect" } else { "" }
        + if tiled_probabilities { "_ptiled" } else { "" }
        + if staged_keys { "_kstaged" } else { "" };
    done(format!("g_sdpa_tc_h{heads}kv{kv_heads}d{hd}c{capacity}w{window}_k{bk}{tag}{}", if elem == CoopElem::F16 { "_f16" } else if pv == CoopElem::F16 { "_pv16" } else { "" }), k, if split > 0 { 8 } else { 5 })
}

/// The transposed copy of a V cache for [`sdpa_tc_vt`]: `vt[h][p / 16][c][p % 16] = v[h][p][c]` for the positions `p < state[1] +
/// state[3]` (the block's end), and zeros from there to the end rounded up to 32 (the direct attention reads whole steps of keys and
/// gives them P = 0: zeros there, never whatever the memory held). Blocks of 16 positions, so that a 16 × 16 fragment is 512
/// contiguous bytes (a stride of `capacity` put each lane of a fragment on its own page: slower than the cache's rows on the Arc
/// 140V). Each KV head `capacity · hd` values in both. An invocation a value, in the copy's order (the writes contiguous).
/// Bindings `state, v_cache (u16), vt (u16)`; groups `ceil(kv_heads · hd · capacity / 256)`.
pub fn v_transpose(kv_heads: u32, hd: u32, capacity: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(256, sg);
    let state = k.buffer(0, Elem::U32);
    let v = k.buffer(1, Elem::U16);
    let vt = k.buffer(2, Elem::U16);
    let i = k.global_id();
    let total = k.u(kv_heads * hd * capacity);
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let capc = k.u(capacity);
        let s16 = k.u(16);
        let blk = k.u(16 * hd);
        let hdc = k.u(hd);
        let pi = k.umod(i, s16);
        let c = k.udiv(i, s16);
        let c = k.umod(c, hdc);
        let pb = k.udiv(i, blk);
        let nb = k.u(capacity / 16);
        let h = k.udiv(pb, nb);
        let pb = k.umod(pb, nb);
        let p = k.imul(pb, s16);
        let p = k.iadd(p, pi);
        let at_pos = k.u(super::types::STATE_POS);
        let pos0 = k.ld(state, at_pos);
        let at_rows = k.u(STATE_ROWS);
        let rows = k.ld(state, at_rows);
        let end = k.iadd(pos0, rows);
        let r31 = k.u(31);
        let up = k.iadd(end, r31);
        let mask = k.u(!31u32);
        let up = k.and(up, mask);
        let touched = k.ult(p, up);
        k.if_(touched, |k| {
            let live = k.ult(p, end);
            let zero = k.u(0);
            let tmp = k.var_u32(zero);
            k.if_(live, |k| {
                let hp = k.imul(h, capc);
                let hp = k.iadd(hp, p);
                let src = k.imul(hp, hdc);
                let src = k.iadd(src, c);
                let x = k.ld(v, src);
                k.set(tmp, x);
            });
            let x = k.get(tmp);
            k.st(vt, i, x);
        });
    });
    done(format!("g_v_transpose_kv{kv_heads}d{hd}c{capacity}"), k, 3)
}
