//! Causal attention of a prefill block on the tensor cores (`sdpa.prefill=2`):
//! the online softmax of FlashAttention, `S = Q·Kᵀ` and `O += P·V` as 16 × 16
//! × 16 cooperative matrices, bf16 operands and f32 accumulators.
//!
//! One group per (tile of `tm` query positions, KV head), one subgroup per
//! query head of the KV head's group (GQA): the subgroups share the K and V
//! tiles staged in workgroup memory. A subgroup holds its `tm × head_dim`
//! output in accumulators. `tm`, the rows of a tile, is half the subgroup (two
//! lanes a row in the softmax): 16 at 32 lanes, 8 at 16 lanes on the
//! `8 × 16 × 16` matrices of Intel's Xe2 (ANV offers no others), Q, S, P and O
//! then `8 × 16` tiles, K and V `16 × 16` ones. Per tile of `bk` keys: S into workgroup memory,
//! the softmax by its lanes (two per row: running max and sum, masked past
//! the row's position), P back as bf16, the per-row correction
//! `exp(m_old − m_new)` broadcast along the rows of a 16 × 16 matrix and
//! applied to the accumulators element by element, then `P·V`. Output as
//! [`super::prefill::sdpa_rows`]: `bf16(o / l)`, then the gate (Qwen3.5's, or LFM3's per head). LFM3's sliding layers: the keys
//! of a row's window only (`AttnShape::window`), the steps from the group's first row's window.

use super::dntc::zero_unless;
use super::kernels::{done, pos};
use super::context::Gpu;
use super::types::{AttnShape, Emitted, STATE_ROWS};
use crate::spv::{CoopElem, Elem, Kernel};

/// Query positions per subgroup at 32 lanes: one tile of rows (8 at 16 lanes, [`wave`]).
pub const QT: u32 = 16;
/// The hardware tile, 16 × 16 × 16.
const T16: u32 = 16;

/// The subgroup size of [`sdpa_tc`] on `gpu`: 32 with 16 × 16 × 16 matrices,
/// else 16 (tiles of 8 rows on 8 × 16 × 16 ones).
pub fn wave(gpu: &Gpu) -> u32 {
    if gpu.coopmat_half_tiles.contains(&(16, 16, 16)) {
        32
    } else {
        16
    }
}

/// Whether [`sdpa_tc`] runs on `gpu` with the prefill's subgroups of `prefill_wave`: 16 × 16 × 16 matrices at 32 lanes, or 8 × 16 × 16
/// ones with subgroups of 16 the pipeline can require.
pub fn fits(gpu: &Gpu, prefill_wave: u32) -> bool {
    (gpu.coopmat_half_tiles.contains(&(16, 16, 16)) && prefill_wave == 32)
        || (gpu.coopmat_half_tiles.contains(&(8, 16, 16)) && gpu.require_subgroup && (gpu.min_subgroup..=gpu.max_subgroup).contains(&16))
}

/// Workgroup memory of [`sdpa_tc`], bytes: K and V tiles, and per subgroup
/// S (f32) and P (bf16), for tiles of `tm` rows.
pub fn shared_bytes(s: AttnShape, bk: u32, qtiles: u32, tm: u32) -> u32 {
    let g = s.heads / s.kv_heads;
    let rs = s.head_dim / 8 + 1;
    let pr = bk / 8 + 1;
    2 * bk * rs * 16 + g * qtiles * (tm * bk * 4 + tm * pr * 16)
}

/// Groups of [`sdpa_tc`] for a block of `m` rows, tiles of `tm` rows.
pub fn groups(s: AttnShape, m: u32, qtiles: u32, tm: u32) -> u32 {
    m.div_ceil(tm * qtiles) * s.kv_heads
}

/// The attention of the block (module doc); `bk` keys per step (16 or 32);
/// `qtiles` tiles of `tm` = `sg` / 2 positions per group (`sdpa.qt`: the K and V tiles
/// shared by `qtiles · heads/kv_heads` subgroups); `qreg`: the subgroup's Q
/// fragments loaded once into registers (`sdpa.qreg`), else from `qkv` at
/// every step; `elem` bf16 (`F16` only for a `spirv-val` without bf16
/// matrices). Bindings `state, qkv, k_cache (as uvec4), v_cache (as uvec4),
/// out`; groups [`groups`].
pub fn sdpa_tc(s: AttnShape, sg: u32, bk: u32, qtiles: u32, qreg: bool, elem: CoopElem) -> Emitted {
    sdpa_tc_seg(s, sg, bk, qtiles, qreg, elem, false)
}

/// [`sdpa_tc`], with `seg` the block's rows several inputs one after the other (binding 5, `[m]` u32: the position of the
/// first row of the row's input, as [`super::prefill::qk_rope_append_rows_seg`] reads it): each row attends to its input's
/// keys only, from that position to its own; the steps of keys start at the group's first row's input.
pub fn sdpa_tc_seg(s: AttnShape, sg: u32, bk: u32, qtiles: u32, qreg: bool, elem: CoopElem, seg: bool) -> Emitted {
    sdpa_tc_seg_format(s, sg, bk, qtiles, qreg, elem, seg, super::kv8::Layout::Fp16)
}

pub(super) fn sdpa_tc_seg_format(s: AttnShape, sg: u32, bk: u32, qtiles: u32, qreg: bool, elem: CoopElem, seg: bool, layout: super::kv8::Layout) -> Emitted {
    let hd = s.head_dim;
    let g = s.heads / s.kv_heads;
    let wg = g * qtiles * sg;
    let cells = hd / 8;
    let tm = sg / 2;
    assert!((sg == 16 || sg == 32) && (bk == 16 || bk == 32) && hd.is_multiple_of(32), "wave {sg}, bk {bk}, hd {hd}, {g} heads per KV head");
    let mut k = Kernel::new(wg, sg);
    let st = k.buffer(0, Elem::U32);
    let qkv = k.buffer(1, Elem::U16);
    let kc4 = k.buffer(2, if layout.compact() { Elem::U32 } else { Elem::UVec4 });
    let vc4 = k.buffer(3, if layout.compact() { Elem::U32 } else { Elem::UVec4 });
    let out = k.buffer(4, Elem::U16);
    let segb = if seg { Some(k.buffer(5, Elem::U32)) } else { None };
    let rs = cells + 1; // uvec4 per staged row of K or V, one spare against bank conflicts
    let kbuf = k.shared_vec4(bk * rs);
    let vbuf = k.shared_vec4(bk * rs);
    let sl = tm * bk;
    let sscr = k.shared(g * qtiles * sl, true);
    let pr = bk / 8 + 1;
    let pscr = k.shared_vec4(g * qtiles * tm * pr);
    let m = {
        let i = k.u(STATE_ROWS);
        k.ld(st, i)
    };
    let p0 = pos(&mut k, st);
    let gid = k.flat_group();
    let kvc = k.u(s.kv_heads);
    let kvh = k.umod(gid, kvc);
    let qt = k.udiv(gid, kvc);
    let qtc = k.u(tm);
    let gtc = k.u(tm * qtiles);
    let g0 = k.imul(qt, gtc);
    let t = k.local_id();
    let sgid = k.subgroup_id();
    let lane = k.lane();
    let zero_u = k.u(0);
    let one_u = k.u(1);
    let gc = k.u(g);
    // Subgroup: head `sgid % g` of the KV head's group, position tile `sgid / g`.
    let hs = k.umod(sgid, gc);
    let ptile = k.udiv(sgid, gc);
    let po = k.imul(ptile, qtc);
    let r0 = k.iadd(g0, po);
    let h = k.imul(kvh, gc);
    let h = k.iadd(h, hs);
    let hdc = k.u(hd);
    let widthc = k.u(s.qkv_width());
    // Q of head `h` in `qkv`'s row: `[Q_h | gate_h]` per head when gated (Qwen3.5), `Q_h` alone without the gate (Qwen3).
    let qstride = k.u(s.q_stride());
    let hq = k.imul(h, qstride);
    // The keys the group's rows see (the same for all its subgroups).
    let left = k.isub(m, g0);
    let short = k.ult(left, gtc);
    let rows_here = k.select_u(short, left, gtc);
    let gpos = k.iadd(p0, g0);
    let kv_end = k.iadd(gpos, rows_here);
    let first_pos = k.iadd(p0, r0);
    // This lane's row of the tile and half of the keys of a step.
    let lr = k.shr(lane, one_u);
    let half = k.and(lane, one_u);
    let row = k.iadd(r0, lr);
    let row_in = k.ult(row, m);
    let qpos = k.iadd(first_pos, lr);
    // With `seg`: the first key of the lane's row (its input's first position; the block's last row's past the block), and
    // the first step of the group (its first row's input's, on a multiple of `bk`).
    let (lo, kv_from) = match segb {
        Some(sb) => {
            let last = k.isub(m, one_u);
            let rr = k.select_u(row_in, row, last);
            let lo = k.ld(sb, rr);
            let g_in = k.ult(g0, m);
            let gr = k.select_u(g_in, g0, last);
            let f = k.ld(sb, gr);
            let mask = k.u(!(bk - 1));
            (Some(lo), k.and(f, mask))
        }
        None => (None, zero_u),
    };
    // LFM3's sliding layers: the lane's row sees its last `window` positions, `[qpos + 1 − window, qpos]`; the group's steps start
    // at its first row's first key, on a multiple of `bk`.
    let (lo, kv_from) = if s.window > 0 {
        assert!(!seg, "a window and segments");
        let wc = k.u(s.window);
        let q1 = k.iadd(qpos, one_u);
        let over = k.ult(wc, q1);
        let sub = k.isub(q1, wc);
        let lo_w = k.select_u(over, sub, zero_u);
        let g1 = k.iadd(gpos, one_u);
        let gover = k.ult(wc, g1);
        let gsub = k.isub(g1, wc);
        let gf = k.select_u(gover, gsub, zero_u);
        let mask = k.u(!(bk - 1));
        (Some(lo_w), k.and(gf, mask))
    } else {
        (lo, kv_from)
    };
    let cpl = bk / 2;
    let cplc = k.u(cpl);
    let c0 = k.imul(half, cplc);
    // Subgroup scratch bases.
    let slc = k.u(sl);
    let sbase = k.imul(sgid, slc);
    let pqc = k.u(tm * pr);
    let pbase = k.imul(sgid, pqc);
    let qbase = k.imul(r0, widthc);
    let qbase = k.iadd(qbase, hq);
    let ta = k.coopmat_type(elem, tm, T16, 0);
    let tb = k.coopmat_type(elem, T16, T16, 1);
    let tc = k.coopmat_type(CoopElem::F32, tm, T16, 2);
    let zero_acc = k.coopmat_zero(tc);
    let o_vars: Vec<_> = (0..hd / T16).map(|_| k.var_of(tc, zero_acc)).collect();
    let q_vars: Option<Vec<_>> = qreg.then(|| {
        (0..hd / T16)
            .map(|d| {
                let dq = k.u(d * T16);
                let qa = k.iadd(qbase, dq);
                let a = k.coop_load(ta, qkv, qa, false, s.qkv_width());
                k.var_of(ta, a)
            })
            .collect()
    });
    let neg = k.f(f32::MIN);
    let zero_f = k.f(0.0);
    let mvar = k.var_f32(neg);
    let lvar = k.var_f32(zero_f);
    // Qwen3.5's `1/√head_dim` as it always was; another attention's own scale (`AttnShape::scale`).
    let scale = k.f(if s.gated { 1.0 / (hd as f32).sqrt() } else { s.scale });
    let cellsc = k.u(cells);
    let kvb = k.u(s.capacity * cells);
    let kvb = k.imul(kvh, kvb);
    let rsc = k.u(rs);
    let bkc = k.u(bk);
    let prc = k.u(pr);
    let s16 = k.u(16);
    // `sscr` of this subgroup, a tm × 16 f32 matrix whose row r is `v` of the
    // lane pair of row r: the per-row factor as a matrix of the accumulators' type.
    let row_factor = |k: &mut Kernel, v: rspirv::spirv::Word| {
        let at = k.imul(lr, s16);
        let eight = k.u(8);
        let ho = k.imul(half, eight);
        let at = k.iadd(at, ho);
        let at = k.iadd(at, sbase);
        for i in 0..8 {
            let ic = k.u(i);
            let a = k.iadd(at, ic);
            k.sst(sscr, a, v);
        }
        k.sg_barrier();
        let c = k.coop_load_shared(tc, sscr, sbase, false, T16);
        // Everyone has its matrix before the scratch is written again.
        k.sg_barrier();
        c
    };
    k.for_(kv_from, kv_end, bkc, |k, k0| {
        // a. The K and V rows of the step (zero past the keys of the tile); the last pass guarded when the workgroup does not
        // divide the step's cells (6 query heads a KV head, Qwen3.8-27B: 192 threads for 512 or 1 024 cells).
        let total = bk * cells;
        for x in 0..total.div_ceil(wg) {
            let xc = k.u(x * wg);
            let e = k.iadd(t, xc);
            let stage = |k: &mut Kernel| {
                let j = k.udiv(e, cellsc);
                let c = k.umod(e, cellsc);
                let kp = k.iadd(k0, j);
                let ok = k.ult(kp, kv_end);
                let kp = k.select_u(ok, kp, zero_u);
                let at = k.imul(kp, cellsc);
                let at = k.iadd(at, kvb);
                let at = k.iadd(at, c);
                let kv = super::kv8::load(k, kc4, at, layout);
                let kv = zero_unless(k, ok, kv);
                let vv = super::kv8::load(k, vc4, at, layout);
                let vv = zero_unless(k, ok, vv);
                let sa = k.imul(j, rsc);
                let sa = k.iadd(sa, c);
                k.sst(kbuf, sa, kv);
                k.sst(vbuf, sa, vv);
            };
            if (x + 1) * wg <= total {
                stage(k);
            } else {
                let lim = k.u(total);
                let inside = k.ult(e, lim);
                k.if_(inside, stage);
            }
        }
        k.barrier();
        // b. S = Q·Kᵀ, tm × bk, into the subgroup's scratch.
        let mut sacc: Vec<_> = (0..bk / T16).map(|_| zero_acc).collect();
        for d in 0..hd / T16 {
            let a = match &q_vars {
                Some(v) => k.get(v[d as usize]),
                None => {
                    let dq = k.u(d * T16);
                    let qa = k.iadd(qbase, dq);
                    k.coop_load(ta, qkv, qa, false, s.qkv_width())
                }
            };
            for (j, acc) in sacc.iter_mut().enumerate() {
                let bi = k.u(j as u32 * T16 * rs + d * 2);
                let b = k.coop_load_shared(tb, kbuf, bi, true, rs);
                *acc = k.coop_muladd(tc, a, b, *acc);
            }
        }
        for (j, acc) in sacc.iter().enumerate() {
            let jo = k.u(j as u32 * T16);
            let at = k.iadd(sbase, jo);
            k.coop_store_shared(sscr, at, *acc, bk);
        }
        k.sg_barrier();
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
            let v = k.fmul(v, scale);
            let kp = k.iadd(kc0, cc);
            let after = k.ult(qpos, kp);
            let before = k.b_not(after);
            let valid = k.land(before, row_in);
            let valid = match lo {
                Some(lo) => {
                    let under = k.ult(kp, lo);
                    let inside = k.b_not(under);
                    k.land(valid, inside)
                }
                None => valid,
            };
            let v = k.select_f(valid, v, neg);
            mx = k.fmax(mx, v);
            vals.push((v, valid));
        }
        let mx = k.sg_fmax_clustered(mx, 2);
        let m_old = k.get(mvar);
        let m_new = k.fmax(m_old, mx);
        let dm = k.fsub(m_old, m_new);
        let corr = k.exp(dm);
        let mut sum = zero_f;
        let mut bits = Vec::with_capacity(cpl as usize);
        for (v, valid) in vals {
            let d = k.fsub(v, m_new);
            let p = k.exp(d);
            // With `seg`, a step can hold none of a row's keys (an input after the group's first): nothing, not exp(0).
            // With a window likewise: a step can be past a row's window start.
            let p = if seg || s.window > 0 { k.select_f(valid, p, zero_f) } else { p };
            sum = k.fadd(sum, p);
            bits.push(k.f_to_half(p));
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
        for u in 0..cpl / 8 {
            let words: Vec<_> = (0..4)
                .map(|w| {
                    let lo = bits[(u * 8 + 2 * w) as usize];
                    let hi = bits[(u * 8 + 2 * w + 1) as usize];
                    let hi = k.shl(hi, s16);
                    k.or(lo, hi)
                })
                .collect();
            let v = k.uvec4([words[0], words[1], words[2], words[3]]);
            let uc = k.u(u);
            let at = k.iadd(pa, uc);
            k.sst(pscr, at, v);
        }
        // Every lane has read its S before the scratch takes the correction.
        k.sg_barrier();
        // d. O = diag(corr)·O + P·V.
        let cm = row_factor(k, corr);
        let pm: Vec<_> = (0..bk / T16)
            .map(|j| {
                let at = k.u(j * 2);
                let at = k.iadd(pbase, at);
                k.coop_load_shared(ta, pscr, at, false, pr)
            })
            .collect();
        for (n, &ov) in o_vars.iter().enumerate() {
            let o = k.get(ov);
            let mut o = k.coop_mul(tc, o, cm);
            for (j, &p) in pm.iter().enumerate() {
                let bi = k.u(j as u32 * T16 * rs + n as u32 * 2);
                let b = k.coop_load_shared(tb, vbuf, bi, false, rs);
                o = k.coop_muladd(tc, p, b, o);
            }
            k.set(ov, o);
        }
        // K, V, S and P are overwritten by the next step.
        k.barrier();
    });
    // Out: bf16(o / l), then the gate; bk / 16 tiles at a time through the scratch.
    let l = k.get(lvar);
    let one_f = k.f(1.0);
    let inv = k.fdiv(one_f, l);
    let cm = row_factor(&mut k, inv);
    let outs: Vec<_> = o_vars
        .iter()
        .map(|&ov| {
            let o = k.get(ov);
            k.coop_mul(tc, o, cm)
        })
        .collect();
    let out_w = k.u(s.out_width());
    let ob = k.imul(row, out_w);
    let hb = k.imul(h, hdc);
    let ob = k.iadd(ob, hb);
    let gb = k.imul(row, widthc);
    let gb = k.iadd(gb, hq);
    let gb = k.iadd(gb, hdc);
    let per = (bk / T16) as usize;
    for (grp, tiles) in outs.chunks(per).enumerate() {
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
            for c in 0..cpl {
                let cc = k.u(c);
                let at = k.iadd(rb, cc);
                let o = k.sld(sscr, at);
                let o = k.round_half(o);
                let d = k.iadd(d0, cc);
                let b = if s.gated {
                    let ga = k.iadd(gb, d);
                    let gh = k.ld(qkv, ga);
                    let gf = k.half_to_f(gh);
                    let sgm = k.sigmoid(gf);
                    let r = k.fmul(o, sgm);
                    k.f_to_half(r)
                } else if s.head_gate {
                    // LFM3's gate per head, after `[q | k | v]` in the row.
                    let ga = k.imul(row, widthc);
                    let g0c = k.u(s.gate_at());
                    let ga = k.iadd(ga, g0c);
                    let ga = k.iadd(ga, h);
                    super::kernels::head_gate_of(k, qkv, ga, o)
                } else {
                    k.f_to_half(o)
                };
                let oa = k.iadd(ob, d);
                k.st(out, oa, b);
            }
        });
        k.sg_barrier();
    }
    let tag = format!("{}{}", if qtiles > 1 { format!("_q{qtiles}") } else { String::new() }, if qreg { "_qr" } else { "" }) + if tm != T16 { "_m8" } else { "" };
    let suffix = layout.suffix();
    done(format!("sdpa_tc_h{}kv{}d{}_k{bk}{tag}{}{}{}{suffix}", s.heads, s.kv_heads, hd, if s.gated { String::new() } else { s.tag() }, if elem == CoopElem::F16 { "_f16" } else { "" }, if seg { "_seg" } else { "" }), k, if seg { 6 } else { 5 })
}
