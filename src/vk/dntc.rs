//! The gated delta rule of a prefill block on the tensor cores (`rec.chunk=4`,
//! the `bf16` feature): the chunked form of FLA (vLLM's kernels), chunks of
//! `C` rows, bf16 operands and f32 accumulators.
//!
//! With `G_t = Σ_{i≤t} g_i` (g = log decay, cumulated from the chunk's first
//! row), `Γ_t = exp(G_t)` and the state `S0` (`[dk][dv]`) at the chunk's start:
//! `A_ts = β_t·exp(G_t−G_s)·(k_t·k_s)` for `s < t`, `T = (I + A)⁻¹`;
//! `Δ = T·diag(β)·V − T·diag(β·Γ)·K·S0`;
//! `O = scale·diag(Γ)·Q·S0 + (scale·exp(G_t−G_s)·(q_t·k_s))_{s≤t}·Δ`;
//! `S = Γ_C·S0 + (diag(Γ_C/Γ)·K)ᵀ·Δ` — the row-by-row recurrence
//! (`s *= decay; δ = β(v − sᵀk); s += kδᵀ; o = sᵀq·scale`) summed by chunks.
//!
//! [`dn_tc_prep`] computes, per (chunk, value head), what depends on q, k, β
//! and g only, into a scratch: `T·diag(β)`, `P` (the masked, decayed, scaled
//! `Q·Kᵀ`), `W = T·diag(β·Γ)·K`, `scale·diag(Γ)·Q`, `diag(Γ_C/Γ)·K` (bf16) and
//! `Γ_C` (f32). [`dn_tc_state`] walks the chunks of the block in order per
//! (value head, slice of `DVS` columns), the slice of the state held in f32
//! accumulators from the first chunk to the last; a state stored in 16 bits
//! restarts from them at each chunk, an f32 one (`--tune state=f32`,
//! [`crate::spv::state_f32`]) is loaded and stored as the accumulators are.

use super::kernels::done;
use super::types::{DeltaShape, Emitted, STATE_ROWS};
use crate::spv::{Buf, CoopElem, Elem, Kernel};
use rspirv::spirv::Word;

/// Rows of a chunk.
pub const C: u32 = 32;
/// Columns of the state per group of [`dn_tc_state`].
pub const DVS: u32 = 32;
/// Invocations per group: four subgroups of 32.
const WG: u32 = 128;
/// The hardware tile, 16 × 16 × 16.
const T16: u32 = 16;

/// bf16 elements of the scratch of one (chunk, value head):
/// `Tβ, TβΓ, P` (`C × C`), `W, QΓ, KD` (`C × dk`).
pub fn mat_len(s: DeltaShape) -> u32 {
    3 * C * C + 3 * C * s.k_dim
}
const OFF_TB: u32 = 0;
const OFF_TBG: u32 = C * C;
const OFF_P: u32 = 2 * C * C;
fn off_w(_s: DeltaShape) -> u32 {
    3 * C * C
}
fn off_qg(s: DeltaShape) -> u32 {
    3 * C * C + C * s.k_dim
}
fn off_kd(s: DeltaShape) -> u32 {
    3 * C * C + 2 * C * s.k_dim
}

fn rows(k: &mut Kernel, state: Buf) -> Word {
    let i = k.u(STATE_ROWS);
    k.ld(state, i)
}

/// The eight bf16 of a `uvec4` as f32.
fn unpack8(k: &mut Kernel, v: Word) -> Vec<Word> {
    let mut f = Vec::with_capacity(8);
    for e in 0..4 {
        let u = k.comp(v, e);
        f.push(k.lo_f(u));
        f.push(k.hi_f(u));
    }
    f
}

/// A `uvec4`, or zero when `keep` is false.
pub(crate) fn zero_unless(k: &mut Kernel, keep: Word, v: Word) -> Word {
    let z = k.u(0);
    let c: Vec<Word> = (0..4)
        .map(|e| {
            let x = k.comp(v, e);
            k.select_u(keep, x, z)
        })
        .collect();
    k.uvec4([c[0], c[1], c[2], c[3]])
}

/// Per (chunk, value head): the chunk's operators (module doc); `elem` bf16
/// (`F16` only for a `spirv-val` without bf16 matrices). Bindings
/// `state, proj (bf16, as uvec4), gates (bf16 [β | g]), mat (bf16 scratch),
/// vec (f32 scratch, Γ_C)`; groups `ceil(m / C) · v_heads`.
pub fn dn_tc_prep(s: DeltaShape, sg: u32, elem: CoopElem) -> Emitted {
    let (dk, nv) = (s.k_dim, s.v_heads);
    assert!(crate::spv::ACT_BF16, "the tensor-core recurrence needs the bf16 feature");
    assert!(sg == 32 && dk.is_multiple_of(T16) && s.proj_width().is_multiple_of(8) && s.key().is_multiple_of(8), "wave {sg}, dk {dk}");
    let mut k = Kernel::new(WG, sg);
    let st = k.buffer(0, Elem::U32);
    let proj4 = k.buffer(1, Elem::UVec4);
    let gates = k.buffer(2, Elem::Act);
    let mat = k.buffer(3, Elem::U16);
    let vecb = k.buffer(4, Elem::F32);
    // The scratch is written and read back by the group across barriers.
    k.coherent(mat);
    let rs = dk / 8 + 1; // uvec4 per staged row of K or Q, one spare against bank conflicts
    let kq = k.shared_vec4(2 * C * rs);
    let kk_s = k.shared(C * C, true);
    let qk_s = k.shared(C * C, true);
    let t_s = k.shared(C * C, true);
    let beta_s = k.shared(C, true);
    let g_s = k.shared(C, true);
    let m = rows(&mut k, st);
    let g = k.flat_group();
    let nvc = k.u(nv);
    let cidx = k.udiv(g, nvc);
    let h = k.umod(g, nvc);
    let ratio = k.u(s.v_heads / s.k_heads);
    let kh = k.udiv(h, ratio);
    let cc = k.u(C);
    let r0 = k.imul(cidx, cc);
    let t = k.local_id();
    let zero_u = k.u(0);
    let one_u = k.u(1);
    let zero = k.f(0.0);
    let scale = k.f(1.0 / (dk as f32).sqrt());
    let mlen = k.u(mat_len(s));
    let gbase = k.imul(g, mlen);
    // 1. K and Q rows of the chunk into workgroup memory (zero past m).
    let cpr = dk / 8;
    let cprc = k.u(cpr);
    let rsc = k.u(rs);
    let pw8 = k.u(s.proj_width() / 8);
    let key8 = k.u(s.key() / 8);
    let dk8 = k.u(dk / 8);
    let qoff = k.imul(kh, dk8);
    let qbase_sh = k.u(C * rs);
    for i in 0..(C * cpr).div_ceil(WG) {
        let ic = k.u(i * WG);
        let idx = k.iadd(t, ic);
        let lim = k.u(C * cpr);
        let in_tile = k.ult(idx, lim);
        k.if_(in_tile, |k| {
            let row = k.udiv(idx, cprc);
            let cell = k.umod(idx, cprc);
            let grow = k.iadd(r0, row);
            let inside = k.ult(grow, m);
            let last = k.isub(m, one_u);
            let rr = k.select_u(inside, grow, last);
            let ra = k.imul(rr, pw8);
            let qa = k.iadd(ra, qoff);
            let qa = k.iadd(qa, cell);
            let ka = k.iadd(qa, key8);
            let qv = k.ld(proj4, qa);
            let kv = k.ld(proj4, ka);
            let qv = zero_unless(k, inside, qv);
            let kv = zero_unless(k, inside, kv);
            let sa = k.imul(row, rsc);
            let sa = k.iadd(sa, cell);
            k.sst(kq, sa, kv);
            let sq = k.iadd(sa, qbase_sh);
            k.sst(kq, sq, qv);
        });
    }
    // 2. β and g of the chunk's rows (zero past m).
    let two_nv = k.u(2 * nv);
    let in_c = k.ult(t, cc);
    k.if_(in_c, |k| {
        let grow = k.iadd(r0, t);
        let inside = k.ult(grow, m);
        let last = k.isub(m, one_u);
        let rr = k.select_u(inside, grow, last);
        let gi = k.imul(rr, two_nv);
        let gi = k.iadd(gi, h);
        let beta = k.ld(gates, gi);
        let di = k.iadd(gi, nvc);
        let gl = k.ld(gates, di);
        let beta = k.select_f(inside, beta, zero);
        let gl = k.select_f(inside, gl, zero);
        k.sst(beta_s, t, beta);
        k.sst(g_s, t, gl);
    });
    k.barrier();
    // 3. G, cumulated over the chunk (one invocation).
    let first = k.ieq(t, zero_u);
    k.if_(first, |k| {
        let mut acc = k.f(0.0);
        for i in 0..C {
            let ic = k.u(i);
            let x = k.sld(g_s, ic);
            acc = k.fadd(acc, x);
            k.sst(g_s, ic, acc);
        }
    });
    k.barrier();
    // 4. K·Kᵀ and Q·Kᵀ, one 16 × 16 tile of each per subgroup.
    let ta = k.coopmat_type(elem, T16, T16, 0);
    let tb = k.coopmat_type(elem, T16, T16, 1);
    let tc = k.coopmat_type(CoopElem::F32, T16, T16, 2);
    let tcb = k.coopmat_type(elem, T16, T16, 2);
    let sgid = k.subgroup_id();
    let two = k.u(2);
    let ti = k.udiv(sgid, two);
    let tj = k.umod(sgid, two);
    let t16 = k.u(T16);
    let ti16 = k.imul(ti, t16);
    let tj16 = k.imul(tj, t16);
    let a_row = k.imul(ti16, rsc);
    let b_col = k.imul(tj16, rsc);
    let mut acc_kk = k.coopmat_zero(tc);
    let mut acc_qk = k.coopmat_zero(tc);
    for kk in 0..dk / T16 {
        let off = k.u(kk * 2);
        let ai = k.iadd(a_row, off);
        let a_k = k.coop_load_shared(ta, kq, ai, false, rs);
        let aqi = k.iadd(ai, qbase_sh);
        let a_q = k.coop_load_shared(ta, kq, aqi, false, rs);
        let bi = k.iadd(b_col, off);
        let b = k.coop_load_shared(tb, kq, bi, true, rs);
        acc_kk = k.coop_muladd(tc, a_k, b, acc_kk);
        acc_qk = k.coop_muladd(tc, a_q, b, acc_qk);
    }
    let out_at = k.imul(ti16, cc);
    let out_at = k.iadd(out_at, tj16);
    k.coop_store_shared(kk_s, out_at, acc_kk, C);
    k.coop_store_shared(qk_s, out_at, acc_qk, C);
    k.barrier();
    // 5. A (into kk_s), P (scratch), T = I to start.
    let tb_at = k.u(OFF_TB);
    let tbg_at = k.u(OFF_TBG);
    let p_at = k.u(OFF_P);
    for i in 0..(C * C) / WG {
        let ic = k.u(i * WG);
        let e = k.iadd(t, ic);
        let r = k.udiv(e, cc);
        let c = k.umod(e, cc);
        let gr = k.sld(g_s, r);
        let gc = k.sld(g_s, c);
        let dg = k.fsub(gr, gc);
        let f = k.exp(dg);
        let below = k.ult(c, r);
        let diag = k.ieq(c, r);
        let upto = k.lor(below, diag);
        let br = k.sld(beta_s, r);
        let kkv = k.sld(kk_s, e);
        let a = k.fmul(br, f);
        let a = k.fmul(a, kkv);
        let a = k.select_f(below, a, zero);
        k.sst(kk_s, e, a);
        let qkv = k.sld(qk_s, e);
        let p = k.fmul(scale, f);
        let p = k.fmul(p, qkv);
        let p = k.select_f(upto, p, zero);
        let pb = k.f_to_half(p);
        let pi = k.iadd(gbase, p_at);
        let pi = k.iadd(pi, e);
        k.st(mat, pi, pb);
        let one = k.f(1.0);
        let tv = k.select_f(diag, one, zero);
        k.sst(t_s, e, tv);
    }
    k.barrier();
    // 6. T = (I + A)⁻¹ by forward substitution, a row at a time.
    for r in 1..C {
        let rc = k.u(r);
        let col = k.ult(t, rc);
        k.if_(col, |k| {
            let rb = k.u(r * C);
            let mut acc = k.f(0.0);
            for s2 in 0..r {
                let ai = k.u(r * C + s2);
                let a = k.sld(kk_s, ai);
                let ti_ = k.u(s2 * C);
                let ti_ = k.iadd(ti_, t);
                let tv = k.sld(t_s, ti_);
                acc = k.fma(a, tv, acc);
            }
            let neg = k.fneg(acc);
            let at = k.iadd(rb, t);
            k.sst(t_s, at, neg);
        });
        k.barrier();
    }
    // 7. Tβ and TβΓ into the scratch.
    for i in 0..(C * C) / WG {
        let ic = k.u(i * WG);
        let e = k.iadd(t, ic);
        let c = k.umod(e, cc);
        let tv = k.sld(t_s, e);
        let bc = k.sld(beta_s, c);
        let tbv = k.fmul(tv, bc);
        let gc = k.sld(g_s, c);
        let gam = k.exp(gc);
        let tbgv = k.fmul(tbv, gam);
        let x = k.f_to_half(tbv);
        let at = k.iadd(gbase, tb_at);
        let at = k.iadd(at, e);
        k.st(mat, at, x);
        let x = k.f_to_half(tbgv);
        let at = k.iadd(gbase, tbg_at);
        let at = k.iadd(at, e);
        k.st(mat, at, x);
    }
    k.barrier();
    // 8. W = TβΓ·K, C × dk: four 16 × 16 tiles per subgroup.
    let w_at = k.u(off_w(s));
    let dkc = k.u(dk);
    let tiles_per = (dk / T16) / 2;
    let tpc = k.u(tiles_per);
    for q in 0..tiles_per {
        let qc = k.u(q);
        let tjn = k.imul(tj, tpc);
        let tjn = k.iadd(tjn, qc);
        let col16 = k.imul(tjn, t16);
        let mut acc = k.coopmat_zero(tc);
        for kk in 0..C / T16 {
            let ai = k.imul(ti16, cc);
            let ko = k.u(kk * T16);
            let ai = k.iadd(ai, ko);
            let ai = k.iadd(ai, tbg_at);
            let ai = k.iadd(ai, gbase);
            let a = k.coop_load(ta, mat, ai, false, C);
            let br = k.u(kk * T16 * rs);
            let bc8 = k.imul(tjn, two);
            let bi = k.iadd(br, bc8);
            let b = k.coop_load_shared(tb, kq, bi, false, rs);
            acc = k.coop_muladd(tc, a, b, acc);
        }
        let wb = k.coop_convert(tcb, acc);
        let wi = k.imul(ti16, dkc);
        let wi = k.iadd(wi, col16);
        let wi = k.iadd(wi, w_at);
        let wi = k.iadd(wi, gbase);
        k.coop_store(mat, wi, wb, dk);
    }
    // 9. QΓ·scale and KD = diag(Γ_C/Γ)·K, eight elements per staged cell.
    let qg_at = k.u(off_qg(s));
    let kd_at = k.u(off_kd(s));
    let lastc = k.u(C - 1);
    let glast = k.sld(g_s, lastc);
    for i in 0..(C * cpr).div_ceil(WG) {
        let ic = k.u(i * WG);
        let idx = k.iadd(t, ic);
        let lim = k.u(C * cpr);
        let in_tile = k.ult(idx, lim);
        k.if_(in_tile, |k| {
            let row = k.udiv(idx, cprc);
            let cell = k.umod(idx, cprc);
            let sa = k.imul(row, rsc);
            let sa = k.iadd(sa, cell);
            let kv = k.sld(kq, sa);
            let sq = k.iadd(sa, qbase_sh);
            let qv = k.sld(kq, sq);
            let gr = k.sld(g_s, row);
            let eg = k.exp(gr);
            let qs = k.fmul(eg, scale);
            let dg = k.fsub(glast, gr);
            let ks = k.exp(dg);
            let eight = k.u(8);
            let col0 = k.imul(cell, eight);
            let rb = k.imul(row, dkc);
            let rb = k.iadd(rb, col0);
            let rb = k.iadd(rb, gbase);
            let qf = unpack8(k, qv);
            let kf = unpack8(k, kv);
            for e in 0..8 {
                let ec = k.u(e);
                let at = k.iadd(rb, ec);
                let x = k.fmul(qf[e as usize], qs);
                let x = k.f_to_half(x);
                let a1 = k.iadd(at, qg_at);
                k.st(mat, a1, x);
                let y = k.fmul(kf[e as usize], ks);
                let y = k.f_to_half(y);
                let a2 = k.iadd(at, kd_at);
                k.st(mat, a2, y);
            }
        });
    }
    // 10. Γ_C.
    k.if_(first, |k| {
        let gamma = k.exp(glast);
        k.st(vecb, g, gamma);
    });
    done(format!("dn_tc_prep_k{}v{}_c{C}{}", s.k_heads, s.v_heads, if elem == CoopElem::F16 { "_f16" } else { "" }), k, 5)
}

/// Per (value head, slice of [`DVS`] columns): the chunks of the block in
/// order, the slice of the state in f32 accumulators (module doc). Bindings
/// `state, proj (bf16, as uvec4), mat, vec, rec_state (bf16 or f32
/// [nv][dk][dv]), out (bf16 [m][nv·dv])`; groups `v_heads · dv / DVS`.
pub fn dn_tc_state(s: DeltaShape, sg: u32, elem: CoopElem) -> Emitted {
    let (dk, dv, nv) = (s.k_dim, s.v_dim, s.v_heads);
    assert!(crate::spv::ACT_BF16, "the tensor-core recurrence needs the bf16 feature");
    assert!(sg == 32 && dk == 4 * 2 * T16 && dv.is_multiple_of(DVS) && DVS == 2 * T16, "wave {sg}, dk {dk}, dv {dv}");
    let mut k = Kernel::new(WG, sg);
    let st = k.buffer(0, Elem::U32);
    let proj4 = k.buffer(1, Elem::UVec4);
    let mat = k.buffer(2, Elem::U16);
    let vecb = k.buffer(3, Elem::F32);
    let state = k.buffer(4, Elem::State);
    let sf32 = crate::spv::state_f32();
    let out = k.buffer(5, Elem::U16);
    let rv = DVS / 8 + 1;
    let sbuf = k.shared_vec4(dk * rv);
    let dbuf = k.shared_vec4(C * rv);
    let vbuf = k.shared_vec4(C * rv);
    let m = rows(&mut k, st);
    let g = k.flat_group();
    let slices = k.u(dv / DVS);
    let h = k.udiv(g, slices);
    let cs = k.umod(g, slices);
    let dvsc = k.u(DVS);
    let c0 = k.imul(cs, dvsc);
    let t = k.local_id();
    let zero_u = k.u(0);
    let one_u = k.u(1);
    let sgid = k.subgroup_id();
    let two = k.u(2);
    let t16 = k.u(T16);
    let rvc = k.u(rv);
    let cc = k.u(C);
    let dvc = k.u(dv);
    let dkc = k.u(dk);
    let nvc = k.u(nv);
    let ta = k.coopmat_type(elem, T16, T16, 0);
    let tb = k.coopmat_type(elem, T16, T16, 1);
    let tc = k.coopmat_type(CoopElem::F32, T16, T16, 2);
    let tcb = k.coopmat_type(elem, T16, T16, 2);
    // This subgroup's tiles of the state: rows 2·sgid and 2·sgid + 1 (of 16), both columns.
    let hs = k.u(dk * dv);
    let hbase = k.imul(h, hs);
    let mut s_vars = Vec::new();
    let mut s_at = Vec::new();
    for rr in 0..2u32 {
        for cl in 0..2u32 {
            let rrc = k.u(rr);
            let tr = k.imul(sgid, two);
            let tr = k.iadd(tr, rrc);
            let row16 = k.imul(tr, t16);
            let idx = k.imul(row16, dvc);
            let idx = k.iadd(idx, hbase);
            let idx = k.iadd(idx, c0);
            let co = k.u(cl * T16);
            let idx = k.iadd(idx, co);
            let sf = if sf32 {
                k.coop_load(tc, state, idx, false, dv)
            } else {
                let sb16 = k.coop_load(tcb, state, idx, false, dv);
                k.coop_convert(tc, sb16)
            };
            s_vars.push(k.var_of(tc, sf));
            s_at.push((idx, row16, cl));
        }
    }
    let ti = k.udiv(sgid, two);
    let tj = k.umod(sgid, two);
    let ti16 = k.imul(ti, t16);
    let tj2 = k.imul(tj, two);
    let tj16 = k.imul(tj, t16);
    let mlen = k.u(mat_len(s));
    let tb_at = k.u(OFF_TB);
    let p_at = k.u(OFF_P);
    let w_at = k.u(off_w(s));
    let qg_at = k.u(off_qg(s));
    let kd_at = k.u(off_kd(s));
    let pw8 = k.u(s.proj_width() / 8);
    let v8 = k.u((2 * s.key()) / 8);
    let dv8 = k.u(dv / 8);
    let hv8 = k.imul(h, dv8);
    let eight = k.u(8);
    let c08 = k.udiv(c0, eight);
    let value = k.u(s.value());
    let hv = k.imul(h, dvc);
    let chunks = {
        let cm = k.u(C - 1);
        let mm = k.iadd(m, cm);
        k.udiv(mm, cc)
    };
    k.for_(zero_u, chunks, one_u, |k, ci| {
        let cn = k.imul(ci, nvc);
        let cn = k.iadd(cn, h);
        let base = k.imul(cn, mlen);
        let r0 = k.imul(ci, cc);
        // a. The state's slice (bf16) and V's into workgroup memory.
        for (n, &(_, row16, cl)) in s_at.iter().enumerate() {
            let sv = k.get(s_vars[n]);
            let sb16 = k.coop_convert(tcb, sv);
            let at = k.imul(row16, rvc);
            let co = k.u(cl * 2);
            let at = k.iadd(at, co);
            k.coop_store_shared(sbuf, at, sb16, rv);
        }
        {
            let cpr = DVS / 8;
            let cprc = k.u(cpr);
            let lim = k.u(C * cpr);
            let in_tile = k.ult(t, lim);
            k.if_(in_tile, |k| {
                let row = k.udiv(t, cprc);
                let cell = k.umod(t, cprc);
                let grow = k.iadd(r0, row);
                let inside = k.ult(grow, m);
                let last = k.isub(m, one_u);
                let rr = k.select_u(inside, grow, last);
                let ra = k.imul(rr, pw8);
                let va = k.iadd(ra, v8);
                let va = k.iadd(va, hv8);
                let va = k.iadd(va, c08);
                let va = k.iadd(va, cell);
                let v = k.ld(proj4, va);
                let v = zero_unless(k, inside, v);
                let sa = k.imul(row, rvc);
                let sa = k.iadd(sa, cell);
                k.sst(vbuf, sa, v);
            });
        }
        k.barrier();
        // A state stored in 16 bits continues from them as staged, as it does from the buffer after a call that ended on
        // this chunk: a prompt fed in calls cut on chunks gives the bits of one call. Read back from the workgroup memory,
        // not converted twice (a pair of conversions the driver may remove). An f32 one goes on in the accumulators, as it
        // does from the buffer.
        if !sf32 {
            for (n, &(_, row16, cl)) in s_at.iter().enumerate() {
                let at = k.imul(row16, rvc);
                let co = k.u(cl * 2);
                let at = k.iadd(at, co);
                let sb16 = k.coop_load_shared(tcb, sbuf, at, false, rv);
                let sf = k.coop_convert(tc, sb16);
                k.set(s_vars[n], sf);
            }
        }
        // b. Δ = Tβ·V − W·S0, one 16 × 16 tile per subgroup, into dbuf.
        let mut acc_u = k.coopmat_zero(tc);
        for kk in 0..C / T16 {
            let ai = k.imul(ti16, cc);
            let ko = k.u(kk * T16);
            let ai = k.iadd(ai, ko);
            let ai = k.iadd(ai, tb_at);
            let ai = k.iadd(ai, base);
            let a = k.coop_load(ta, mat, ai, false, C);
            let bi = k.u(kk * T16 * rv);
            let bi = k.iadd(bi, tj2);
            let b = k.coop_load_shared(tb, vbuf, bi, false, rv);
            acc_u = k.coop_muladd(tc, a, b, acc_u);
        }
        let mut acc_w = k.coopmat_zero(tc);
        for kk in 0..dk / T16 {
            let ai = k.imul(ti16, dkc);
            let ko = k.u(kk * T16);
            let ai = k.iadd(ai, ko);
            let ai = k.iadd(ai, w_at);
            let ai = k.iadd(ai, base);
            let a = k.coop_load(ta, mat, ai, false, dk);
            let bi = k.u(kk * T16 * rv);
            let bi = k.iadd(bi, tj2);
            let b = k.coop_load_shared(tb, sbuf, bi, false, rv);
            acc_w = k.coop_muladd(tc, a, b, acc_w);
        }
        let delta = k.coop_sub(tc, acc_u, acc_w);
        let d16 = k.coop_convert(tcb, delta);
        let di = k.imul(ti16, rvc);
        let di = k.iadd(di, tj2);
        k.coop_store_shared(dbuf, di, d16, rv);
        k.barrier();
        // c. O = QΓ·S0 + P·Δ.
        let mut acc_o = k.coopmat_zero(tc);
        for kk in 0..dk / T16 {
            let ai = k.imul(ti16, dkc);
            let ko = k.u(kk * T16);
            let ai = k.iadd(ai, ko);
            let ai = k.iadd(ai, qg_at);
            let ai = k.iadd(ai, base);
            let a = k.coop_load(ta, mat, ai, false, dk);
            let bi = k.u(kk * T16 * rv);
            let bi = k.iadd(bi, tj2);
            let b = k.coop_load_shared(tb, sbuf, bi, false, rv);
            acc_o = k.coop_muladd(tc, a, b, acc_o);
        }
        for kk in 0..C / T16 {
            let ai = k.imul(ti16, cc);
            let ko = k.u(kk * T16);
            let ai = k.iadd(ai, ko);
            let ai = k.iadd(ai, p_at);
            let ai = k.iadd(ai, base);
            let a = k.coop_load(ta, mat, ai, false, C);
            let bi = k.u(kk * T16 * rv);
            let bi = k.iadd(bi, tj2);
            let b = k.coop_load_shared(tb, dbuf, bi, false, rv);
            acc_o = k.coop_muladd(tc, a, b, acc_o);
        }
        let o16 = k.coop_convert(tcb, acc_o);
        let orow = k.iadd(r0, ti16);
        let oi = k.imul(orow, value);
        let oi = k.iadd(oi, hv);
        let oi = k.iadd(oi, c0);
        let oi = k.iadd(oi, tj16);
        k.coop_store(out, oi, o16, s.value());
        // d. S = Γ_C·S0 + KDᵀ·Δ.
        let gamma = k.ld(vecb, cn);
        for (n, &(_, row16, cl)) in s_at.iter().enumerate() {
            let sv = k.get(s_vars[n]);
            let mut acc = k.coop_scale(tc, sv, gamma);
            for kk in 0..C / T16 {
                let ai = k.u(kk * T16 * dk);
                let ai = k.iadd(ai, row16);
                let ai = k.iadd(ai, kd_at);
                let ai = k.iadd(ai, base);
                let a = k.coop_load(ta, mat, ai, true, dk);
                let bi = k.u(kk * T16 * rv + cl * 2);
                let b = k.coop_load_shared(tb, dbuf, bi, false, rv);
                acc = k.coop_muladd(tc, a, b, acc);
            }
            k.set(s_vars[n], acc);
        }
        // The next chunk overwrites sbuf, dbuf and vbuf.
        k.barrier();
    });
    for (n, &(idx, _, _)) in s_at.iter().enumerate() {
        let sv = k.get(s_vars[n]);
        let sv = if sf32 { sv } else { k.coop_convert(tcb, sv) };
        k.coop_store(state, idx, sv, dv);
    }
    done(format!("dn_tc_state_k{}v{}_c{C}d{DVS}{}", s.k_heads, s.v_heads, if elem == CoopElem::F16 { "_f16" } else { "" }), k, 6)
}
