//! The kernels of EmbeddingGemma 2's encoder (`gemma/embed.rs`) that Gemma 4's do not have: the rows of one input go
//! through every operation at once, their count read from the state words (`[_, _, _, rows]`, the GEMMs'), so that one
//! pipeline serves every length. Same rounding rules as the other kernels: f32 inside an operation, the engine's 16-bit
//! format at its output.

use super::kernels::done;
use super::types::Emitted;
use crate::spv::{Elem, Kernel, Shared};
use rspirv::spirv::Word;

const WG: u32 = 256;

/// Per-head RMSNorm (with the weight `[hd]`, or none) and, with `rope`, the 1-D RoPE of the text (`rotate_half` over the
/// whole head), in place on `t` `[rows][heads·hd]`, with the 16-bit `cos`/`sin` `[position][hd/2]`, the position being the
/// row. One group per (row, head). Bindings `t, [w], [cos, sin]`.
pub fn head_norm_rope(heads: u32, hd: u32, eps: f32, with_w: bool, rope: bool, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let t = k.buffer(0, Elem::U16);
    let mut b = 1;
    let w = if with_w {
        b += 1;
        Some(k.buffer(1, Elem::U16))
    } else {
        None
    };
    let tables = if rope {
        let c = k.buffer(b, Elem::U16);
        let s = k.buffer(b + 1, Elem::U16);
        b += 2;
        Some((c, s))
    } else {
        None
    };
    let scratch = k.shared(k.subgroups() + 1, true);
    let normed = k.shared(hd, true);
    let g = k.flat_group();
    let lid = k.local_id();
    let hc = k.u(heads);
    let row = k.udiv(g, hc);
    let (hdc, step) = (k.u(hd), k.u(WG));
    let base = k.imul(g, hdc);
    let zero = k.f(0.0);
    let acc = k.var_f32(zero);
    k.for_(lid, hdc, step, |k, d| {
        let at = k.iadd(base, d);
        let v = k.ld(t, at);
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
    k.for_(lid, hdc, step, |k, d| {
        let at = k.iadd(base, d);
        let v = k.ld(t, at);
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
            let o = k.f_to_half(n);
            k.st(t, at, o);
        }
    });
    if let Some((cos, sin)) = tables {
        k.barrier();
        let half = k.u(hd / 2);
        k.for_(lid, half, step, |k, i| {
            let hi_i = k.iadd(i, half);
            let lo = k.sld(normed, i);
            let hi = k.sld(normed, hi_i);
            let trow = k.imul(row, half);
            let at = k.iadd(trow, i);
            let ch = k.ld(cos, at);
            let sh = k.ld(sin, at);
            let c = k.half_to_f(ch);
            let s = k.half_to_f(sh);
            // q·cos + rotate_half(q)·sin, each product rounded as the reference's.
            let lc = k.fmul(lo, c);
            let lc = k.round_half(lc);
            let hs = k.fmul(hi, s);
            let hs = k.round_half(hs);
            let hc2 = k.fmul(hi, c);
            let hc2 = k.round_half(hc2);
            let ls = k.fmul(lo, s);
            let ls = k.round_half(ls);
            let first = k.fsub(lc, hs);
            let second = k.fadd(hc2, ls);
            let (a, bb) = (k.f_to_half(first), k.f_to_half(second));
            let oa = k.iadd(base, i);
            let ob = k.iadd(base, hi_i);
            k.st(t, oa, a);
            k.st(t, ob, bb);
        });
    }
    done(format!("e_head_norm_{heads}x{hd}{}{}", if with_w { "_w" } else { "" }, if rope { "_rope" } else { "" }), k, b)
}

/// Bidirectional attention of one input, scale 1, the keys within `window` positions of the query on either side
/// (`|q − k| ≤ window`; 0: all of them), `heads` query heads over `kv_heads` K/V heads (the query head `h` reads K/V head
/// `h / (heads / kv_heads)`). One group per (row, head), one pass over tiles of 256 keys with an online softmax: each lane
/// scores one key of the tile, the tile's weights stay in workgroup memory, each lane accumulates `hd / 256` channels.
/// `q`, `out` `[rows][heads·hd]`, `k`, `v` `[rows][kv_heads·hd]`; the rows are word 3 of `state`. Bindings
/// `state, q, k, v, out`; groups `rows · heads`.
pub fn attention(heads: u32, kv_heads: u32, hd: u32, window: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let st = k.buffer(0, Elem::U32);
    let q = k.buffer(1, Elem::U16);
    let kk = k.buffer(2, Elem::U16);
    let v = k.buffer(3, Elem::U16);
    let out = k.buffer(4, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let qs = k.shared(hd, true);
    let ps = k.shared(WG, true);
    let slots = hd.div_ceil(WG);
    let g = k.flat_group();
    let lid = k.local_id();
    let three = k.u(3);
    let rows = k.ld(st, three);
    let hc = k.u(heads);
    let row = k.udiv(g, hc);
    let head = k.umod(g, hc);
    let group = k.u(heads / kv_heads);
    let kvh = k.udiv(head, group);
    let (hdc, step) = (k.u(hd), k.u(WG));
    let qwidth = k.u(heads * hd);
    let kwidth = k.u(kv_heads * hd);
    let qoff = k.imul(head, hdc);
    let qbase = k.imul(row, qwidth);
    let qbase = k.iadd(qbase, qoff);
    let koff = k.imul(kvh, hdc);
    k.for_(lid, hdc, step, |k, d| {
        let at = k.iadd(qbase, d);
        let h = k.ld(q, at);
        let f = k.half_to_f(h);
        k.sst(qs, d, f);
    });
    k.barrier();
    // The keys `lo .. hi` the query sees.
    let (lo, hi) = if window == 0 {
        (k.u(0), rows)
    } else {
        let w = k.u(window);
        let above = k.ult(w, row);
        let from = k.isub(row, w);
        let z = k.u(0);
        let lo = k.select_u(above, from, z);
        let w1 = k.u(window + 1);
        let to = k.iadd(row, w1);
        let past = k.ult(rows, to);
        let hi = k.select_u(past, rows, to);
        (lo, hi)
    };
    let neg = k.f(f32::MIN);
    let run_max = k.var_f32(neg);
    let zero = k.f(0.0);
    let run_sum = k.var_f32(zero);
    let accs: Vec<_> = (0..slots).map(|_| k.var_f32(zero)).collect();
    k.for_(lo, hi, step, |k, tile| {
        // This lane's key: its score, or the lowest value past the keys seen.
        let key = k.iadd(tile, lid);
        let inside = k.ult(key, hi);
        let neg = k.f(f32::MIN);
        let score = k.var_f32(neg);
        k.if_(inside, |k| {
            let kb = k.imul(key, kwidth);
            let kb = k.iadd(kb, koff);
            let zero = k.f(0.0);
            let dot = k.var_f32(zero);
            let z = k.u(0);
            let one = k.u(1);
            k.for_(z, hdc, one, |k, d| {
                let at = k.iadd(kb, d);
                let h = k.ld(kk, at);
                let f = k.half_to_f(h);
                let qv = k.sld(qs, d);
                let a = k.get(dot);
                let a = k.fma(qv, f, a);
                k.set(dot, a);
            });
            let s = k.get(dot);
            k.set(score, s);
        });
        let s = k.get(score);
        let tmax = k.wg_reduce(s, scratch, true);
        let old = k.get(run_max);
        let new = k.fmax(old, tmax);
        let d_old = k.fsub(old, new);
        let corr = k.exp(d_old);
        let d = k.fsub(s, new);
        let p = k.exp(d);
        let zero = k.f(0.0);
        let p = k.select_f(inside, p, zero);
        k.sst(ps, lid, p);
        let tsum = k.wg_reduce(p, scratch, false);
        let sum = k.get(run_sum);
        let sum = k.fma(sum, corr, tsum);
        k.set(run_sum, sum);
        k.set(run_max, new);
        k.barrier();
        // Σ p·v over the tile's keys, each lane on its channels.
        let left = k.isub(hi, tile);
        let wgc = k.u(WG);
        let short = k.ult(left, wgc);
        let n = k.select_u(short, left, wgc);
        for (j, acc) in accs.iter().enumerate() {
            let jo = k.u(j as u32 * WG);
            let d = k.iadd(lid, jo);
            let ok = k.ult(d, hdc);
            k.if_(ok, |k| {
                let a0 = k.get(*acc);
                let a0 = k.fmul(a0, corr);
                let a = k.var_f32(a0);
                let z = k.u(0);
                let one = k.u(1);
                let vb = k.iadd(koff, d);
                k.for_(z, n, one, |k, t| {
                    let key = k.iadd(tile, t);
                    let at = k.imul(key, kwidth);
                    let at = k.iadd(at, vb);
                    let vh = k.ld(v, at);
                    let vf = k.half_to_f(vh);
                    let pw = k.sld(ps, t);
                    let c = k.get(a);
                    let c = k.fma(pw, vf, c);
                    k.set(a, c);
                });
                let r = k.get(a);
                k.set(*acc, r);
            });
        }
        k.barrier();
    });
    let sum = k.get(run_sum);
    let one = k.f(1.0);
    let inv = k.fdiv(one, sum);
    for (j, acc) in accs.iter().enumerate() {
        let jo = k.u(j as u32 * WG);
        let d = k.iadd(lid, jo);
        let ok = k.ult(d, hdc);
        k.if_(ok, |k| {
            let a = k.get(*acc);
            let o = k.fmul(a, inv);
            let b = k.f_to_half(o);
            let at = k.iadd(qbase, d);
            k.st(out, at, b);
        });
    }
    done(format!("e_attn_h{heads}kv{kv_heads}d{hd}w{window}"), k, 5)
}

/// Channels of the keys [`attention_tiles`] stages at once in workgroup memory.
const KEY_CHANNELS: u32 = 8;

/// Workgroup memory of [`attention_tiles`], bytes, for tiles of `tq` rows.
pub fn attention_tiles_bytes(hd: u32, tq: u32, sg: u32) -> u32 {
    4 * (tq * hd + tq * WG + (WG + tq - 1) * KEY_CHANNELS + tq * (WG / sg + 1))
}

/// The largest tile of rows (16, 8, 4 or 2, at most `max`) whose [`attention_tiles`] fits `limit` bytes of workgroup memory.
pub fn attention_tiles_rows(hd: u32, sg: u32, limit: u32, max: u32) -> Option<u32> {
    [16, 8, 4, 2].into_iter().find(|&tq| tq <= max && hd.is_multiple_of(KEY_CHANNELS) && attention_tiles_bytes(hd, tq, sg) <= limit)
}

/// The workgroup reductions of [`Kernel::wg_reduce`] of several values at once, with the same tree for each (the subgroup's,
/// then the subgroups' partials folded in order by one lane): the same bits, two barriers for all of them.
fn wg_reduce_many(k: &mut Kernel, vals: &[Word], scratch: Shared, max: bool) -> Vec<Word> {
    let rs: Vec<Word> = vals.iter().map(|&v| if max { k.sg_fmax(v) } else { k.sg_fadd(v) }).collect();
    let g = k.subgroups();
    if g == 1 {
        return rs;
    }
    let lane = k.lane();
    let sgid = k.subgroup_id();
    let zero = k.u(0);
    let first_lane = k.ieq(lane, zero);
    k.if_(first_lane, |k| {
        for (j, &r) in rs.iter().enumerate() {
            let base = k.u(j as u32 * (g + 1));
            let at = k.iadd(base, sgid);
            k.sst(scratch, at, r);
        }
    });
    k.barrier();
    let lid = k.local_id();
    for j in 0..vals.len() as u32 {
        let jc = k.u(j);
        let mine = k.ieq(lid, jc);
        k.if_(mine, |k| {
            let base = k.u(j * (g + 1));
            let acc = k.sld(scratch, base);
            let acc_v = k.var_f32(acc);
            let one = k.u(1);
            let end = k.u(g);
            k.for_(one, end, one, |k, i| {
                let a = k.get(acc_v);
                let at = k.iadd(base, i);
                let p = k.sld(scratch, at);
                let s = if max { k.fmax(a, p) } else { k.fadd(a, p) };
                k.set(acc_v, s);
            });
            let a = k.get(acc_v);
            let slot = k.u(j * (g + 1) + g);
            k.sst(scratch, slot, a);
        });
    }
    k.barrier();
    (0..vals.len() as u32)
        .map(|j| {
            let slot = k.u(j * (g + 1) + g);
            k.sld(scratch, slot)
        })
        .collect()
}

/// [`attention`] by tiles of `tq` rows of one head per group (the devices without cooperative matrices): the tile's queries
/// staged once, each key read once for the whole tile (its channels staged by [`KEY_CHANNELS`] for the `tq + 255` keys the
/// rows' tiles of 256 cover, a row's tile starting at its own first key), each value element read once for the whole tile.
/// Every score, softmax and output element is the operation of [`attention`] in its order: each lane on the same key of each
/// row's tile, the dot product over the channels in order, the maximum and the sum by the same workgroup reduction, the values
/// accumulated over the tile's keys in order: the same bits. Same bindings as [`attention`]; groups `⌈rows / tq⌉ · heads`.
pub fn attention_tiles(heads: u32, kv_heads: u32, hd: u32, window: u32, tq: u32, sg: u32) -> Emitted {
    assert!(tq >= 1 && hd.is_multiple_of(KEY_CHANNELS));
    let mut k = Kernel::new(WG, sg);
    let st = k.buffer(0, Elem::U32);
    let q = k.buffer(1, Elem::U16);
    let kk = k.buffer(2, Elem::U16);
    let v = k.buffer(3, Elem::U16);
    let out = k.buffer(4, Elem::U16);
    let span = WG + tq - 1;
    let scratch = k.shared(tq * (k.subgroups() + 1), true);
    let qs = k.shared(tq * hd, true);
    let ps = k.shared(tq * WG, true);
    let ks = k.shared(span * KEY_CHANNELS, true);
    let slots = hd.div_ceil(WG);
    let g = k.flat_group();
    let lid = k.local_id();
    let three = k.u(3);
    let rows = k.ld(st, three);
    let hc = k.u(heads);
    let tile_i = k.udiv(g, hc);
    let head = k.umod(g, hc);
    let tqc = k.u(tq);
    let r0 = k.imul(tile_i, tqc);
    let group = k.u(heads / kv_heads);
    let kvh = k.udiv(head, group);
    let (hdc, step) = (k.u(hd), k.u(WG));
    let qwidth = k.u(heads * hd);
    let kwidth = k.u(kv_heads * hd);
    let qoff = k.imul(head, hdc);
    let koff = k.imul(kvh, hdc);
    let zero_u = k.u(0);
    let umax = |k: &mut Kernel, a: Word, b: Word| {
        let lt = k.ult(a, b);
        k.select_u(lt, b, a)
    };
    // Each row of the tile: valid, the base of its query, the keys `lo .. hi` it sees (none past the input's rows).
    let mut valid = Vec::new();
    let mut qbase = Vec::new();
    let mut lo = Vec::new();
    let mut spans = Vec::new();
    for j in 0..tq {
        let jc = k.u(j);
        let row = k.iadd(r0, jc);
        let ok = k.ult(row, rows);
        let qb = k.imul(row, qwidth);
        let qb = k.iadd(qb, qoff);
        let (l, h) = if window == 0 {
            (k.u(0), rows)
        } else {
            let w = k.u(window);
            let above = k.ult(w, row);
            let from = k.isub(row, w);
            let z = k.u(0);
            let l = k.select_u(above, from, z);
            let w1 = k.u(window + 1);
            let to = k.iadd(row, w1);
            let past = k.ult(rows, to);
            let h = k.select_u(past, rows, to);
            (l, h)
        };
        let sp = k.isub(h, l);
        let sp = k.select_u(ok, sp, zero_u);
        valid.push(ok);
        qbase.push(qb);
        lo.push(l);
        spans.push(sp);
    }
    // The rows' first keys from the tile's first row's (they only grow along the tile), and the longest span.
    let lo0 = lo[0];
    let dl: Vec<Word> = lo.iter().map(|&l| k.isub(l, lo0)).collect();
    let mut span_max = spans[0];
    for &s in &spans[1..] {
        span_max = umax(&mut k, span_max, s);
    }
    for j in 0..tq {
        let ok = valid[j as usize];
        let qb = qbase[j as usize];
        k.for_(lid, hdc, step, |k, d| {
            let z = k.f(0.0);
            let f = k.var_f32(z);
            k.if_(ok, |k| {
                let at = k.iadd(qb, d);
                let h = k.ld(q, at);
                let x = k.half_to_f(h);
                k.set(f, x);
            });
            let base = k.u(j * hd);
            let at = k.iadd(base, d);
            let x = k.get(f);
            k.sst(qs, at, x);
        });
    }
    k.barrier();
    let neg = k.f(f32::MIN);
    let zero = k.f(0.0);
    let run_max: Vec<_> = (0..tq).map(|_| k.var_f32(neg)).collect();
    let run_sum: Vec<_> = (0..tq).map(|_| k.var_f32(zero)).collect();
    let accs: Vec<Vec<_>> = (0..tq).map(|_| (0..slots).map(|_| k.var_f32(zero)).collect()).collect();
    let kch = k.u(KEY_CHANNELS);
    k.for_(zero_u, span_max, step, |k, t| {
        let kb0 = k.iadd(lo0, t);
        // The dot products of each row with its key of this tile (lane `lid`: key `lo_j + t + lid`, staged at `dl_j + lid`).
        let zero = k.f(0.0);
        let dots: Vec<_> = (0..tq).map(|_| k.var_f32(zero)).collect();
        k.for_(zero_u, hdc, kch, |k, c| {
            k.barrier();
            let total = k.u(span * KEY_CHANNELS);
            k.for_(lid, total, step, |k, i| {
                let kc = k.u(KEY_CHANNELS);
                let u = k.udiv(i, kc);
                let dd = k.umod(i, kc);
                let key = k.iadd(kb0, u);
                let inside = k.ult(key, rows);
                let z = k.f(0.0);
                let f = k.var_f32(z);
                k.if_(inside, |k| {
                    let at = k.imul(key, kwidth);
                    let at = k.iadd(at, koff);
                    let at = k.iadd(at, c);
                    let at = k.iadd(at, dd);
                    let h = k.ld(kk, at);
                    let x = k.half_to_f(h);
                    k.set(f, x);
                });
                let x = k.get(f);
                k.sst(ks, i, x);
            });
            k.barrier();
            for j in 0..tq as usize {
                let u = k.iadd(dl[j], lid);
                let kc = k.u(KEY_CHANNELS);
                let srow = k.imul(u, kc);
                let qrow = k.u(j as u32 * hd);
                let qrow = k.iadd(qrow, c);
                for dd in 0..KEY_CHANNELS {
                    let ddc = k.u(dd);
                    let sa = k.iadd(srow, ddc);
                    let kv = k.sld(ks, sa);
                    let qa = k.iadd(qrow, ddc);
                    let qv = k.sld(qs, qa);
                    let a = k.get(dots[j]);
                    let a = k.fma(qv, kv, a);
                    k.set(dots[j], a);
                }
            }
        });
        // Scores, then the online softmax of each row, its weights staged.
        let mut active = Vec::new();
        let mut inside = Vec::new();
        let mut scores = Vec::new();
        for j in 0..tq as usize {
            let act = k.ult(t, spans[j]);
            let rel = k.iadd(t, lid);
            let ins = k.ult(rel, spans[j]);
            let d = k.get(dots[j]);
            let neg = k.f(f32::MIN);
            let s = k.select_f(ins, d, neg);
            active.push(act);
            inside.push(ins);
            scores.push(s);
        }
        let tmax = wg_reduce_many(k, &scores, scratch, true);
        let mut corrs = Vec::new();
        let mut ps_v = Vec::new();
        for j in 0..tq as usize {
            let old = k.get(run_max[j]);
            let new = k.fmax(old, tmax[j]);
            let d_old = k.fsub(old, new);
            let corr = k.exp(d_old);
            let d = k.fsub(scores[j], new);
            let p = k.exp(d);
            let zero = k.f(0.0);
            let p = k.select_f(inside[j], p, zero);
            let base = k.u(j as u32 * WG);
            let at = k.iadd(base, lid);
            k.sst(ps, at, p);
            let nm = k.select_f(active[j], new, old);
            k.set(run_max[j], nm);
            corrs.push(corr);
            ps_v.push(p);
        }
        let tsum = wg_reduce_many(k, &ps_v, scratch, false);
        let mut ns = Vec::new();
        for j in 0..tq as usize {
            let sum = k.get(run_sum[j]);
            let ns_ = k.fma(sum, corrs[j], tsum[j]);
            let ns_ = k.select_f(active[j], ns_, sum);
            k.set(run_sum[j], ns_);
            // This tile's keys of the row: `min(span − t, 256)`, none when inactive.
            let left = k.isub(spans[j], t);
            let wgc = k.u(WG);
            let short = k.ult(left, wgc);
            let n = k.select_u(short, left, wgc);
            let n = k.select_u(active[j], n, zero_u);
            ns.push(n);
        }
        // The staged keys any row of the tile uses this time.
        let mut uend = k.iadd(dl[0], ns[0]);
        for j in 1..tq as usize {
            let e = k.iadd(dl[j], ns[j]);
            uend = umax(k, uend, e);
        }
        // Σ p·v over each row's keys of the tile, in order, each lane on its channels, each value read once.
        for s in 0..slots {
            let so = k.u(s * WG);
            let d = k.iadd(lid, so);
            let ok = k.ult(d, hdc);
            k.if_(ok, |k| {
                let avs: Vec<_> = (0..tq as usize)
                    .map(|j| {
                        let a0 = k.get(accs[j][s as usize]);
                        let a1 = k.fmul(a0, corrs[j]);
                        let a = k.select_f(active[j], a1, a0);
                        k.var_f32(a)
                    })
                    .collect();
                let vb = k.iadd(koff, d);
                let one = k.u(1);
                k.for_(zero_u, uend, one, |k, u| {
                    let key = k.iadd(kb0, u);
                    let at = k.imul(key, kwidth);
                    let at = k.iadd(at, vb);
                    let vh = k.ld(v, at);
                    let vf = k.half_to_f(vh);
                    for j in 0..tq as usize {
                        // The row's key `u − dl_j` of its tile, when `dl_j ≤ u < dl_j + n_j`.
                        let tt = k.isub(u, dl[j]);
                        let lo_ok = k.ult(u, dl[j]);
                        let lo_ok = k.b_not(lo_ok);
                        let hi_ok = k.ult(tt, ns[j]);
                        let use_ = k.land(lo_ok, hi_ok);
                        let z = k.u(0);
                        let tt = k.select_u(use_, tt, z);
                        let base = k.u(j as u32 * WG);
                        let pa = k.iadd(base, tt);
                        let pw = k.sld(ps, pa);
                        let c = k.get(avs[j]);
                        let c1 = k.fma(pw, vf, c);
                        let c2 = k.select_f(use_, c1, c);
                        k.set(avs[j], c2);
                    }
                });
                for j in 0..tq as usize {
                    let r = k.get(avs[j]);
                    k.set(accs[j][s as usize], r);
                }
            });
        }
        k.barrier();
    });
    for j in 0..tq as usize {
        let sum = k.get(run_sum[j]);
        let one = k.f(1.0);
        let inv = k.fdiv(one, sum);
        for s in 0..slots {
            let so = k.u(s * WG);
            let d = k.iadd(lid, so);
            let okd = k.ult(d, hdc);
            let ok = k.land(okd, valid[j]);
            k.if_(ok, |k| {
                let a = k.get(accs[j][s as usize]);
                let o = k.fmul(a, inv);
                let b = k.f_to_half(o);
                let at = k.iadd(qbase[j], d);
                k.st(out, at, b);
            });
        }
    }
    done(format!("e_attn_tiles_h{heads}kv{kv_heads}d{hd}w{window}q{tq}"), k, 5)
}

/// RMSNorm of each row of `x` scaled first: `y = bf16(rms(s·x)·w)` (the per-layer input's norm over the projection of the
/// embeddings times `hidden^-½`). One group per row. Bindings `x, w, y`.
pub fn rows_rmsnorm_scaled(d: u32, eps: f32, scale: f32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let x = k.buffer(0, Elem::U16);
    let w = k.buffer(1, Elem::U16);
    let y = k.buffer(2, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let row = k.flat_group();
    let lid = k.local_id();
    let (dn, step) = (k.u(d), k.u(WG));
    let base = k.imul(row, dn);
    let sc = k.f(scale);
    let zero = k.f(0.0);
    let acc = k.var_f32(zero);
    k.for_(lid, dn, step, |k, i| {
        let at = k.iadd(base, i);
        let h = k.ld(x, at);
        let v = k.half_to_f(h);
        let v = k.fmul(v, sc);
        let v = k.round_half(v);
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
        let h = k.ld(x, at);
        let v = k.half_to_f(h);
        let v = k.fmul(v, sc);
        let v = k.round_half(v);
        let n = k.fmul(v, inv);
        let wh = k.ld(w, i);
        let wf = k.half_to_f(wh);
        let n = k.fmul(n, wf);
        let o = k.f_to_half(n);
        k.st(y, at, o);
    });
    done(format!("e_rmsnorm_scaled_{d}"), k, 3)
}

/// The end of a layer: `x = bf16(bf16(x + bf16(rms(a)·w)) · s)`, `s` the layer's `layer_scalar` (one 16-bit value). One group
/// per row. Bindings `a, w, x, s`.
pub fn rows_norm_add_scale(d: u32, eps: f32, sg: u32) -> Emitted {
    let mut k = Kernel::new(WG, sg);
    let a = k.buffer(0, Elem::U16);
    let w = k.buffer(1, Elem::U16);
    let x = k.buffer(2, Elem::U16);
    let sb = k.buffer(3, Elem::U16);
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
    let z = k.u(0);
    let sh = k.ld(sb, z);
    let s = k.half_to_f(sh);
    k.for_(lid, dn, step, |k, i| {
        let at = k.iadd(base, i);
        let h = k.ld(a, at);
        let v = k.half_to_f(h);
        let n = k.fmul(v, inv);
        let wh = k.ld(w, i);
        let wf = k.half_to_f(wh);
        let n = k.fmul(n, wf);
        let n = k.round_half(n);
        let xh = k.ld(x, at);
        let xf = k.half_to_f(xh);
        let sum = k.fadd(xf, n);
        let sum = k.round_half(sum);
        let o = k.fmul(sum, s);
        let o = k.f_to_half(o);
        k.st(x, at, o);
    });
    done(format!("e_norm_add_scale_{d}"), k, 4)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::half16::{from_f32 as f32_to_half, to_f32 as half_to_f32};
    use crate::vk::context::Gpu;
    use crate::vk::memory::{Arena, Place};
    use crate::vk::pipeline::{Pipeline, Range};

    /// [`attention_tiles`] against [`attention`] on the encoders' shapes (bge-m3 and its reranker: 16 heads of 64, all keys;
    /// EmbeddingGemma 2: one K/V head under 8 query heads of 256, all keys or a window of 512, and short windows that cut
    /// every row), inputs of one row, on a tile's edges, with a partial last tile, longer than a tile of 256 keys: every tile
    /// the device's workgroup memory holds gives the same bits, and none writes a row past the input. Needs a Vulkan device
    /// (`HERBERT_VK_TEST_DEVICE=d`): `cargo test --release attention_tiles -- --nocapture`; fails without one, unless
    /// `HERBERT_VK_TEST_NO_DEVICE=1` says to skip it.
    #[test]
    fn attention_tiles_match_the_rows() {
        let gpu = match Gpu::open(std::env::var("HERBERT_VK_TEST_DEVICE").ok().as_deref(), None) {
            Ok(g) => g,
            Err(e) if std::env::var_os("HERBERT_VK_TEST_NO_DEVICE").is_some() => {
                eprintln!("SKIPPED attention_tiles_match_the_rows: no Vulkan device ({e})");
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
        // (heads, kv heads, head width, window, [rows]).
        type Case = (u32, u32, u32, u32, &'static [u32]);
        let cases: [Case; 6] = [
            (16, 16, 64, 0, &[1, 2, 15, 16, 17, 100, 257, 600]),
            (8, 1, 256, 0, &[1, 7, 33, 300, 520]),
            (8, 1, 256, 512, &[514, 700, 1100]),
            (8, 1, 256, 5, &[1, 6, 7, 40, 301]),
            (8, 2, 128, 20, &[30, 290]),
            (4, 1, 512, 0, &[3, 130]),
        ];
        let mut arena = Arena::new(&gpu).expect("arena");
        for (heads, kvh, hd, window, runs) in cases {
            let tqs: Vec<u32> = [16u32, 8, 4, 2].into_iter().filter(|&tq| attention_tiles_bytes(hd, tq, sg) <= limit).collect();
            assert!(!tqs.is_empty(), "no tile fits {limit} bytes");
            let max_m = *runs.iter().max().unwrap() as usize;
            let width = (heads * hd) as usize;
            let kwidth = (kvh * hd) as usize;
            // Sharp scores (q, k in ±4) so that the softmax is not flat.
            let qv: Vec<u16> = (0..max_m * width).map(|_| rnd(2.0)).collect();
            let kv: Vec<u16> = (0..max_m * kwidth).map(|_| rnd(2.0)).collect();
            let vv: Vec<u16> = (0..max_m * kwidth).map(|_| rnd(1.0)).collect();
            let qb = arena.alloc_with(&gpu, &bytes16(&qv), Place::Device).expect("q");
            let kb = arena.alloc_with(&gpu, &bytes16(&kv), Place::Device).expect("k");
            let vb = arena.alloc_with(&gpu, &bytes16(&vv), Place::Device).expect("v");
            let ob = arena.alloc(&gpu, (max_m * width * 2) as u64, Place::Device).expect("out");
            let st = arena.alloc(&gpu, 32, Place::Device).expect("state");
            let sentinel = vec![0x7fc1u16; max_m * width];
            let row = Pipeline::new(&gpu, &attention(heads, kvh, hd, window, sg)).expect("rows");
            let tiles: Vec<_> = tqs.iter().map(|&tq| (tq, Pipeline::new(&gpu, &attention_tiles(heads, kvh, hd, window, tq, sg)).expect("tiles"))).collect();
            let run = |arena: &mut Arena, p: &Pipeline, m: u32, groups: u32| -> Vec<u16> {
                arena.upload(&gpu, ob, 0, &bytes16(&sentinel)).expect("upload");
                arena.upload(&gpu, st, 0, &words(&[0, 0, 0, m, 0, 0, 0, 0])).expect("upload");
                let ranges = [Range::whole(st), Range::whole(qb), Range::whole(kb), Range::whole(vb), Range::whole(ob)];
                gpu.run_once(|cb| p.dispatch(&gpu, cb, &ranges, groups)).expect("run");
                let b = arena.download(&gpu, ob, 0, max_m * width * 2).expect("download");
                b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
            };
            for &m in runs {
                let r = run(&mut arena, &row, m, m * heads);
                let n = m as usize * width;
                assert!(r[n..].iter().all(|&x| x == 0x7fc1), "rows wrote past {m}");
                assert!(r[..n].iter().all(|&x| half_to_f32(x).is_finite()), "rows: not finite");
                let mut line = format!("h{heads} kv{kvh} d{hd} w{window} m {m}:");
                for (tq, p) in &tiles {
                    let a = run(&mut arena, p, m, m.div_ceil(*tq) * heads);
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
