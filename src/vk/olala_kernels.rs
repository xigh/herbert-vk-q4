//! The kernels of Olala (`engines/OLALA.md`, `vk/olala.rs`), emitted as SPIR-V.
//!
//! Every 16-bit value here is **bf16, whatever the engine's 16-bit format** (the default build's format is f16, which
//! does not hold Olala's activations: outliers up to ~1e14, OLALA.md §5): loaded by a shift ([`bf`]), rounded to nearest
//! even by [`Kernel::round_bf16`] ([`rb`], [`r16`]); none of `f_to_half`, `half_to_f`, `Elem::Act` is used. The rounding
//! points are those of the HF module, as the Metal port (`herbert-metal-q4/src/metal/olala_kernels.rs`) placed them.
//!
//! The rows of a block are word 0 of `params` (`[T, pos, T·top_k, 1]`), so one pipeline serves every block size: a block of
//! one row is the decode step, same kernels. The Mamba-3 recurrence ([`m3_rec`]) runs the rows of a block in order inside
//! one dispatch, a subgroup per (head, column p of the state), its row of S in registers; the projections run by tiles of
//! 64 rows × 64 outputs ([`gemm`], SIMT, f32 accumulation) or one subgroup per output ([`linear`], the decode step).

use super::kernels::done;
use super::types::Emitted;
use crate::core::olala::OlalaConfig;
use crate::spv::{Buf, Elem, Kernel, Shared, Var};
use rspirv::spirv::Word;

/// Rows (and outputs) of a tile of [`gemm`].
pub const GT: u32 = 64;
/// Outputs per workgroup of [`linear`] (one subgroup each).
pub const LIN_ROWS: u32 = 4;

/// The bf16 in the low 16 bits of `h`, widened exactly.
pub fn bf(k: &mut Kernel, h: Word) -> Word {
    let s = k.u(16);
    let w = k.shl(h, s);
    k.bits_to_f(w)
}

/// The bf16 in the high 16 bits of `w`.
fn bf_hi(k: &mut Kernel, w: Word) -> Word {
    let m = k.u(0xffff_0000);
    let x = k.and(w, m);
    k.bits_to_f(x)
}

/// f32 → bf16 bits (nearest even) in the low 16 bits.
pub fn rb(k: &mut Kernel, f: Word) -> Word {
    let r = k.round_bf16(f);
    let b = k.f_to_bits(r);
    let s = k.u(16);
    k.shr(b, s)
}

/// f32 → bf16 → f32.
pub fn r16(k: &mut Kernel, f: Word) -> Word {
    k.round_bf16(f)
}

/// `σ(x)·x`.
fn silu(k: &mut Kernel, x: Word) -> Word {
    let s = k.sigmoid(x);
    k.fmul(x, s)
}

/// `log(1 + e^x)` (torch's threshold: `x` above 20), `log1p` by its series under 1e-2.
fn softplus(k: &mut Kernel, x: Word) -> Word {
    let e = k.exp(x);
    let one = k.f(1.0);
    let u = k.fadd(one, e);
    let l = k.log(u);
    // e − e²/2 + e³/3 − e⁴/4
    let c4 = k.f(-0.25);
    let c3 = k.f(1.0 / 3.0);
    let c2 = k.f(-0.5);
    let p = k.fma(c4, e, c3);
    let p = k.fma(p, e, c2);
    let p = k.fma(p, e, one);
    let ser = k.fmul(p, e);
    let small = k.f(1e-2);
    let is_small = k.fgt(small, e);
    let l = k.select_f(is_small, ser, l);
    let big = k.f(20.0);
    let is_big = k.fgt(x, big);
    k.select_f(is_big, x, l)
}

/// `tanh(x)` through `e^{−2|x|}`, its series under 1e-2.
fn tanh(k: &mut Kernel, x: Word) -> Word {
    let nx = k.fneg(x);
    let a = k.fmax(x, nx);
    let m2 = k.f(-2.0);
    let t = k.fmul(a, m2);
    let e = k.exp(t);
    let one = k.f(1.0);
    let num = k.fsub(one, e);
    let den = k.fadd(one, e);
    let big = k.fdiv(num, den);
    let a2 = k.fmul(a, a);
    let c = k.f(-1.0 / 3.0);
    let s = k.fma(a2, c, one);
    let ser = k.fmul(a, s);
    let small = k.f(1e-2);
    let is_small = k.fgt(small, a);
    let r = k.select_f(is_small, ser, big);
    let zero = k.f(0.0);
    let neg = k.fgt(zero, x);
    let nr = k.fneg(r);
    k.select_f(neg, nr, r)
}

/// `a ≥ b` in u32.
fn uge(k: &mut Kernel, a: Word, b: Word) -> Word {
    let lt = k.ult(a, b);
    k.b_not(lt)
}

/// A function-scope f32 accumulator per entry.
fn vars(k: &mut Kernel, n: usize) -> Vec<Var> {
    (0..n)
        .map(|_| {
            let z = k.f(0.0);
            k.var_f32(z)
        })
        .collect()
}

/// `v += x` for an f32 variable.
fn add_to(k: &mut Kernel, v: Var, x: Word) {
    let a = k.get(v);
    let s = k.fadd(a, x);
    k.set(v, s);
}

/// Unit-normed embedding rows: `h = bf16(e / max(bf16(‖e‖), 1e-12))`. Bindings `params, ids (u32 [T]), embedding (bf16
/// [V][d]), h (bf16 [T][d])`; groups T.
pub fn embed(d: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(256, sg);
    let p = k.buffer(0, Elem::U32);
    let ids = k.buffer(1, Elem::U32);
    let e = k.buffer(2, Elem::U16);
    let h = k.buffer(3, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let t = k.flat_group();
    let z = k.u(0);
    let tn = k.ld(p, z);
    let out = uge(&mut k, t, tn);
    k.return_if(out);
    let lid = k.local_id();
    let id = k.ld(ids, t);
    let dc = k.u(d);
    let base = k.imul(id, dc);
    let obase = k.imul(t, dc);
    let step = k.u(256);
    let acc = vars(&mut k, 1)[0];
    k.for_(lid, dc, step, |k, i| {
        let at = k.iadd(base, i);
        let w = k.ld(e, at);
        let v = bf(k, w);
        let a = k.get(acc);
        let s = k.fma(v, v, a);
        k.set(acc, s);
    });
    let s = k.get(acc);
    let s = k.wg_reduce(s, scratch, false);
    let n = k.sqrt(s);
    let n = r16(&mut k, n);
    let eps = k.f(1e-12);
    let n = k.fmax(n, eps);
    k.for_(lid, dc, step, |k, i| {
        let at = k.iadd(base, i);
        let w = k.ld(e, at);
        let v = bf(k, w);
        let y = k.fdiv(v, n);
        let y = rb(k, y);
        let o = k.iadd(obase, i);
        k.st(h, o, y);
    });
    done(format!("ol_embed_{d}"), k, 4)
}

/// The epilogue of [`linear`] and [`gemm`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Epi {
    /// `bf16(y)`, or `y` when the output is f32.
    None,
    /// `bf16(bf16(relu(bf16(y)))²)`.
    Relu2,
}

/// The u32 word where the scales of a Q4_0 matrix of `rows` rows of `kdim` begin: `vk::quant::quantize_q4`'s layout,
/// `[data (rows·K/2 bytes, padded to 256)][scales (rows·K/32 f16)]`.
pub fn q4_so_words(rows: usize, kdim: usize) -> u32 {
    ((rows * kdim / 2).next_multiple_of(256) / 4) as u32
}

/// The f16 scale of Q4_0 block `bi` (row·K/32 + block along k) of `w` (u32 words, scales at word `so`), widened exactly
/// to f32 (`ieee_f16`: the scale is an IEEE f16 whatever the build's 16-bit format; only weights pass through it).
fn q4_scale(k: &mut Kernel, w: crate::spv::Buf, so: u32, bi: Word) -> Word {
    let one = k.u(1);
    let wi = k.shr(bi, one);
    let soc = k.u(so);
    let wi = k.iadd(soc, wi);
    let word = k.ld(w, wi);
    let par = k.and(bi, one);
    let sixteen = k.u(16);
    let sh = k.imul(par, sixteen);
    let h = k.shr(word, sh);
    k.ieee_f16(h, false)
}

/// The weight held by the nibble at bit `shift` of the Q4_0 data word `word` (a two's complement `q` in [-8, 7]) times its
/// block's scale `d`, in f32: `d·q` is exact (11 + 4 bits).
fn q4_val(k: &mut Kernel, word: Word, shift: Word, d: Word) -> Word {
    let v = k.shr(word, shift);
    let m = k.u(15);
    let v = k.and(v, m);
    let eight = k.u(8);
    let v = k.xor(v, eight);
    let v = k.isub(v, eight);
    let f = k.s2f(v);
    k.fmul(f, d)
}

/// The eight weights of Q4_0 data word `wa` (k = 8·(wa mod K/8) … + 7 of its row; byte `b` holds `8i + b` low and
/// `8i + 4 + b` high), element order, as f32.
fn q4_word8(k: &mut Kernel, w: crate::spv::Buf, so: u32, wa: Word) -> Vec<Word> {
    let word = k.ld(w, wa);
    let two = k.u(2);
    let bi = k.shr(wa, two);
    let d = q4_scale(k, w, so, bi);
    (0..8u32)
        .map(|c| {
            let sh = k.u(8 * (c % 4) + 4 * (c / 4));
            q4_val(k, word, sh, d)
        })
        .collect()
}


/// Four or eight signed bytes from a contiguous Q8 matrix. `at` is a
/// multiple of count, so even the last read stays in one scale group.
fn q8_values(k: &mut Kernel, w: crate::spv::Buf, at: Word, n: u32, group: u32, count: u32) -> Vec<Word> {
    let d = q8_scale(k, w, at, n, group);
    q8_codes(k, w, at, count).into_iter().map(|f| k.fmul(f, d)).collect()
}

fn q8_scale(k: &mut Kernel, w: crate::spv::Buf, at: Word, n: u32, group: u32) -> Word {
    let shift = k.u(group.trailing_zeros());
    let bi = k.shr(at, shift);
    let base = k.u(n / 4);
    let offset = k.iadd(base, bi);
    let bits = k.ld(w, offset);
    k.bits_to_f(bits)
}

fn q8_codes(k: &mut Kernel, w: crate::spv::Buf, at: Word, count: u32) -> Vec<Word> {
    let two = k.u(2);
    let start = k.shr(at, two);
    let mask = k.u(255);
    let sign = k.u(128);
    let mut vals = Vec::with_capacity(count as usize);
    for j in 0..count / 4 {
        let off = k.u(j);
        let addr = k.iadd(start, off);
        let word = k.ld(w, addr);
        for i in 0..4 {
            let sh = k.u(i * 8);
            let v = k.shr(word, sh);
            let v = k.and(v, mask);
            let v = k.xor(v, sign);
            let v = k.isub(v, sign);
            let f = k.s2f(v);
            vals.push(f);
        }
    }
    vals
}

/// Each i8 code is exactly representable in f16. Keep the f32 scale
/// outside the two 16-wide cooperative products of this K=32 step.
fn q8_codes_f16(k: &mut Kernel, w: crate::spv::Buf, wa: Word) -> Word {
    let three = k.u(3);
    let at = k.shl(wa, three);
    let q = q8_codes(k, w, at, 8);
    let packed = std::array::from_fn(|i| k.pack_half2(q[2 * i], q[2 * i + 1]));
    k.uvec4(packed)
}

fn epilogue(k: &mut Kernel, y: crate::spv::Buf, at: Word, s: Word, y_f32: bool, epi: Epi) {
    match (y_f32, epi) {
        (true, Epi::None) => k.st(y, at, s),
        (false, Epi::None) => {
            let h = rb(k, s);
            k.st(y, at, h);
        }
        (false, Epi::Relu2) => {
            let r = r16(k, s);
            let z = k.f(0.0);
            let r = k.fmax(r, z);
            let sq = k.fmul(r, r);
            let h = rb(k, sq);
            k.st(y, at, h);
        }
        (true, Epi::Relu2) => panic!("ReLU² into an f32 output"),
    }
}

/// `y[m][n] = Σ_k x[m][k]·W[n][k]` over the rows `m < params[slot]`, f32 accumulation, a subgroup per output (each lane
/// eight consecutive k at a time, then the subgroup's sum). `w_f32`: W f32 (the router), else bf16; `y_f32`: y f32.
/// `experts = Some(xdiv)`: row m's weights are expert `ids[m]`'s `[N][K]` (binding 4) and its input is row `m / xdiv`.
/// Bindings `params, x (bf16 [rows][K]), W, y (, ids)`; groups `⌈N / LIN_ROWS⌉ · rows`.
#[allow(clippy::too_many_arguments)]
pub fn linear(kdim: u32, n: u32, slot: u32, w_f32: bool, y_f32: bool, epi: Epi, experts: Option<u32>, sg: u32) -> Emitted {
    linear_w(kdim, n, slot, w_f32, y_f32, epi, experts, None, None, sg)
}

/// [`linear`] with Q4_0 weights (`q4 = Some(experts)`: `vk::quant::quantize_q4`'s bytes of the `[E·N][K]` matrix, E = 1
/// without experts; dequantised to `d·q` in f32, then the same sums) and/or an output window (`yw = Some((ld, y0))`: output
/// `nn` of row m at `m·ld + y0 + nn`, a slice of a wider row). x stays bf16, the sums f32.
#[allow(clippy::too_many_arguments)]
pub fn linear_w(kdim: u32, n: u32, slot: u32, w_f32: bool, y_f32: bool, epi: Epi, experts: Option<u32>, q4: Option<u32>, yw: Option<(u32, u32)>, sg: u32) -> Emitted {
    linear_w_mixed(kdim, n, slot, w_f32, y_f32, epi, experts, q4, yw, sg, 0)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn linear_w_mixed(kdim: u32, n: u32, slot: u32, w_f32: bool, y_f32: bool, epi: Epi, experts: Option<u32>, q4: Option<u32>, yw: Option<(u32, u32)>, sg: u32, g8: u32) -> Emitted {
    assert!(kdim.is_multiple_of(8), "linear: K = {kdim} is not a multiple of 8");
    assert!(q4.is_none() || (kdim.is_multiple_of(32) && !w_f32), "linear: Q4 needs K = {kdim} a multiple of 32 and 16-bit weights");
    let so = q4.map(|ne| q4_so_words(ne as usize * n as usize, kdim as usize));
    let mut k = Kernel::new(LIN_ROWS * sg, sg);
    let p = k.buffer(0, Elem::U32);
    let x = k.buffer(1, Elem::UVec4);
    let w = k.buffer(2, if w_f32 { Elem::F32 } else if q4.is_some() { Elem::U32 } else { Elem::UVec4 });
    let y = k.buffer(3, if y_f32 { Elem::F32 } else { Elem::U16 });
    let ids = experts.map(|_| k.buffer(4, Elem::U32));
    let g = k.flat_group();
    let nb = k.u(n.div_ceil(LIN_ROWS));
    let m = k.udiv(g, nb);
    let blk = k.umod(g, nb);
    let sl = k.u(slot);
    let rows = k.ld(p, sl);
    let out = uge(&mut k, m, rows);
    k.return_if(out);
    let sgid = k.subgroup_id();
    let lr = k.u(LIN_ROWS);
    let nn = k.imul(blk, lr);
    let nn = k.iadd(nn, sgid);
    let nc = k.u(n);
    let live = k.ult(nn, nc);
    k.if_(live, |k| {
        let lane = k.lane();
        let k8 = k.u(kdim / 8);
        let xrow = match experts {
            Some(d) => {
                let dc = k.u(d);
                k.udiv(m, dc)
            }
            None => m,
        };
        let xbase = k.imul(xrow, k8);
        // W in units of 8 values (uvec4) for bf16, of single floats for f32.
        let wrow = match ids {
            Some(ib) => {
                let e = k.ld(ib, m);
                let per = k.u(n * kdim / 8);
                let eb = k.imul(e, per);
                let r = k.imul(nn, k8);
                k.iadd(eb, r)
            }
            None => k.imul(nn, k8),
        };
        let acc = vars(k, 1)[0];
        let sgc = k.u(sg);
        k.for_(lane, k8, sgc, |k, j| {
            let xa = k.iadd(xbase, j);
            let xv = k.ld(x, xa);
            let mut xs = Vec::with_capacity(8);
            for c in 0..4 {
                let wd = k.comp(xv, c);
                let lo = bf(k, wd);
                let hi = bf_hi(k, wd);
                xs.push(lo);
                xs.push(hi);
            }
            let mut ws = Vec::with_capacity(8);
            if w_f32 {
                let e8 = k.u(8);
                let b = k.iadd(wrow, j);
                let b = k.imul(b, e8);
                for c in 0..8 {
                    let o = k.u(c);
                    let at = k.iadd(b, o);
                    ws.push(k.ld(w, at));
                }
            } else if let Some(so) = so {
                let wa = k.iadd(wrow, j);
                ws = if g8 != 0 {
                    let three = k.u(3);
                    let at = k.shl(wa, three);
                    q8_values(k, w, at, q4.unwrap() * n * kdim, g8, 8)
                } else {
                    q4_word8(k, w, so, wa)
                };
            } else {
                let wa = k.iadd(wrow, j);
                let wv = k.ld(w, wa);
                for c in 0..4 {
                    let wd = k.comp(wv, c);
                    let lo = bf(k, wd);
                    let hi = bf_hi(k, wd);
                    ws.push(lo);
                    ws.push(hi);
                }
            }
            let mut a = k.get(acc);
            for c in 0..8 {
                a = k.fma(ws[c], xs[c], a);
            }
            k.set(acc, a);
        });
        let a = k.get(acc);
        let s = k.sg_fadd(a);
        let zero = k.u(0);
        let first = k.ieq(lane, zero);
        k.if_(first, |k| {
            let at = match yw {
                Some((ld, y0)) => {
                    let ldc = k.u(ld);
                    let at = k.imul(m, ldc);
                    let y0c = k.u(y0);
                    let at = k.iadd(at, y0c);
                    k.iadd(at, nn)
                }
                None => {
                    let at = k.imul(m, nc);
                    k.iadd(at, nn)
                }
            };
            epilogue(k, y, at, s, y_f32, epi);
        });
    });
    let name = format!(
        "ol_lin_{kdim}x{n}_s{slot}{}{}{}{}{}{}",
        if w_f32 { "_wf" } else { "" },
        if y_f32 { "_yf" } else { "" },
        if epi == Epi::Relu2 { "_relu2" } else { "" },
        experts.map_or(String::new(), |d| format!("_ex{d}")),
        if g8 != 0 { "_q8" } else if q4.is_some() { "_q4" } else { "" },
        yw.map_or(String::new(), |(ld, y0)| format!("_ld{ld}o{y0}"))
    );
    done(name, k, if experts.is_some() { 5 } else { 4 })
}

/// Groups of [`linear`] for `rows` rows.
pub fn linear_groups(n: u32, rows: u32) -> u32 {
    n.div_ceil(LIN_ROWS) * rows
}

/// [`linear`] by tiles: a workgroup of 256 per tile of [`GT`] rows × [`GT`] outputs, K by steps of 16 through workgroup
/// memory (widened to f32), each invocation 4 × 4 outputs (rows `ty + 16i`, outputs `tx + 16j`), each output's sum over
/// k in order by `fma`. Bindings `params, x (bf16 [rows][K]), W, y`; groups `⌈rows / GT⌉ · ⌈N / GT⌉`.
pub fn gemm(kdim: u32, n: u32, slot: u32, w_f32: bool, y_f32: bool, epi: Epi, sg: u32) -> Emitted {
    gemm_w(kdim, n, slot, w_f32, y_f32, epi, false, None, sg)
}

/// [`gemm`] with Q4_0 weights (`q4`: `vk::quant::quantize_q4`'s bytes of `[N][K]`, each staged value `d·q` in f32) and/or
/// an output window (`yw`, as [`linear_w`]). x stays bf16, the sums f32, the same order.
#[allow(clippy::too_many_arguments)]
pub fn gemm_w(kdim: u32, n: u32, slot: u32, w_f32: bool, y_f32: bool, epi: Epi, q4: bool, yw: Option<(u32, u32)>, sg: u32) -> Emitted {
    gemm_w_mixed(kdim, n, slot, w_f32, y_f32, epi, q4, yw, sg, 0)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_w_mixed(kdim: u32, n: u32, slot: u32, w_f32: bool, y_f32: bool, epi: Epi, q4: bool, yw: Option<(u32, u32)>, sg: u32, g8: u32) -> Emitted {
    assert!(kdim.is_multiple_of(16), "gemm: K = {kdim} is not a multiple of 16");
    assert!(!q4 || (kdim.is_multiple_of(32) && !w_f32), "gemm: Q4 needs K = {kdim} a multiple of 32 and 16-bit weights");
    let so = q4.then(|| q4_so_words(n as usize, kdim as usize));
    let mut k = Kernel::new(256, sg);
    let p = k.buffer(0, Elem::U32);
    let x = k.buffer(1, Elem::U32);
    let w = k.buffer(2, if w_f32 { Elem::F32 } else { Elem::U32 });
    let y = k.buffer(3, if y_f32 { Elem::F32 } else { Elem::U16 });
    let a_s = k.shared(16 * GT, true);
    let b_s = k.shared(16 * GT, true);
    let g = k.flat_group();
    let nt = k.u(n.div_ceil(GT));
    let mt = k.udiv(g, nt);
    let ntile = k.umod(g, nt);
    let sl = k.u(slot);
    let rows = k.ld(p, sl);
    let gt = k.u(GT);
    let m0 = k.imul(mt, gt);
    let out = uge(&mut k, m0, rows);
    k.return_if(out);
    let n0 = k.imul(ntile, gt);
    let lid = k.local_id();
    let four = k.u(4);
    let lr = k.udiv(lid, four);
    let lc = k.umod(lid, four);
    let lc = k.imul(lc, four);
    let xr = k.iadd(m0, lr);
    let wr = k.iadd(n0, lr);
    let xin = k.ult(xr, rows);
    let nc = k.u(n);
    let win = k.ult(wr, nc);
    let sixteen = k.u(16);
    let tx = k.umod(lid, sixteen);
    let ty = k.udiv(lid, sixteen);
    let acc = vars(&mut k, 16);
    let kc = k.u(kdim);
    let zero = k.u(0);
    k.for_(zero, kc, sixteen, |k, k0| {
        // x: four values of row lr at k0 + lc (two words), zeros past the rows.
        let col = k.iadd(k0, lc);
        let xv = vars(k, 4);
        k.if_(xin, |k| {
            let kcc = k.u(kdim);
            let at = k.imul(xr, kcc);
            let at = k.iadd(at, col);
            let one = k.u(1);
            let wa = k.shr(at, one);
            let w0 = k.ld(x, wa);
            let wb = k.iadd(wa, one);
            let w1 = k.ld(x, wb);
            let v = [bf(k, w0), bf_hi(k, w0), bf(k, w1), bf_hi(k, w1)];
            for (i, &vv) in v.iter().enumerate() {
                k.set(xv[i], vv);
            }
        });
        let wv = vars(k, 4);
        k.if_(win, |k| {
            let kcc = k.u(kdim);
            let at = k.imul(wr, kcc);
            let at = k.iadd(at, col);
            if w_f32 {
                for (i, &v) in wv.iter().enumerate() {
                    let o = k.u(i as u32);
                    let a = k.iadd(at, o);
                    let f = k.ld(w, a);
                    k.set(v, f);
                }
            } else if g8 != 0 {
                for (&v, f) in wv.iter().zip(q8_values(k, w, at, n * kdim, g8, 4)) {
                    k.set(v, f);
                }
            } else if let Some(so) = so {
                // The four values at `col` (a multiple of 4): bytes 0..3 of data word `at / 8`, their low nibbles when
                // `col mod 8 = 0`, high when 4; the block's scale `at / 32`.
                let three = k.u(3);
                let wa = k.shr(at, three);
                let word = k.ld(w, wa);
                let five = k.u(5);
                let bi = k.shr(at, five);
                let dsc = q4_scale(k, w, so, bi);
                let seven = k.u(7);
                let hs = k.and(at, seven);
                for (i, &v) in wv.iter().enumerate() {
                    let o = k.u(8 * i as u32);
                    let sh = k.iadd(hs, o);
                    let f = q4_val(k, word, sh, dsc);
                    k.set(v, f);
                }
            } else {
                let one = k.u(1);
                let wa = k.shr(at, one);
                let w0 = k.ld(w, wa);
                let wb = k.iadd(wa, one);
                let w1 = k.ld(w, wb);
                let v = [bf(k, w0), bf_hi(k, w0), bf(k, w1), bf_hi(k, w1)];
                for (i, &vv) in v.iter().enumerate() {
                    k.set(wv[i], vv);
                }
            }
        });
        for i in 0..4u32 {
            let kk = k.u(i);
            let kk = k.iadd(lc, kk);
            let gtc = k.u(GT);
            let at = k.imul(kk, gtc);
            let at = k.iadd(at, lr);
            let a = k.get(xv[i as usize]);
            k.sst(a_s, at, a);
            let b = k.get(wv[i as usize]);
            k.sst(b_s, at, b);
        }
        k.barrier();
        for kk in 0..16u32 {
            let base = k.u(kk * GT);
            let mut av = Vec::with_capacity(4);
            let mut bv = Vec::with_capacity(4);
            for i in 0..4u32 {
                let o = k.u(16 * i);
                let at = k.iadd(base, ty);
                let at = k.iadd(at, o);
                av.push(k.sld(a_s, at));
                let bt = k.iadd(base, tx);
                let bt = k.iadd(bt, o);
                bv.push(k.sld(b_s, bt));
            }
            for i in 0..4 {
                for j in 0..4 {
                    let c = k.get(acc[i * 4 + j]);
                    let s = k.fma(av[i], bv[j], c);
                    k.set(acc[i * 4 + j], s);
                }
            }
        }
        k.barrier();
    });
    for i in 0..4u32 {
        for j in 0..4u32 {
            let oi = k.u(16 * i);
            let row = k.iadd(m0, ty);
            let row = k.iadd(row, oi);
            let oj = k.u(16 * j);
            let col = k.iadd(n0, tx);
            let col = k.iadd(col, oj);
            let r_in = k.ult(row, rows);
            let c_in = k.ult(col, nc);
            let both = k.land(r_in, c_in);
            let s = k.get(acc[(i * 4 + j) as usize]);
            k.if_(both, |k| {
                let at = match yw {
                    Some((ld, y0)) => {
                        let ldc = k.u(ld);
                        let at = k.imul(row, ldc);
                        let y0c = k.u(y0);
                        let at = k.iadd(at, y0c);
                        k.iadd(at, col)
                    }
                    None => {
                        let at = k.imul(row, nc);
                        k.iadd(at, col)
                    }
                };
                epilogue(k, y, at, s, y_f32, epi);
            });
        }
    }
    let name = format!(
        "ol_gemm_{kdim}x{n}_s{slot}{}{}{}{}{}",
        if w_f32 { "_wf" } else { "" },
        if y_f32 { "_yf" } else { "" },
        if epi == Epi::Relu2 { "_relu2" } else { "" },
        if g8 != 0 { "_q8" } else if q4 { "_q4" } else { "" },
        yw.map_or(String::new(), |(ld, y0)| format!("_ld{ld}o{y0}"))
    );
    done(name, k, 4)
}

/// Rows of a tile of [`gemm_cm`] (outputs: [`gemm_cm_bn`]).
pub const CM_BM: u32 = 64;

/// Outputs of a tile of [`gemm_cm`] for `wn` 16-column accumulators per subgroup along n (2 subgroups along n).
pub fn gemm_cm_bn(wn: u32) -> u32 {
    32 * wn
}

/// Groups of [`gemm_cm`].
pub fn gemm_cm_groups(n: u32, rows: u32, wn: u32) -> u32 {
    rows.div_ceil(CM_BM) * n.div_ceil(gemm_cm_bn(wn))
}

/// [`gemm_w`] on bf16 cooperative matrices (`VK_KHR_shader_bfloat16`, 16 × 16 × 16, f32 accumulation): x bf16 exact, bf16
/// weights exact; Q4 weights `d·q` (≤ 14 significant bits) split into hi = bf16(d·q) and lo = d·q − hi (exact in bf16), two
/// products, so every product is exact and only the order of the f32 sums differs from [`gemm_w`]. A workgroup of four
/// subgroups computes 64 rows × 32·`wn` outputs (each subgroup 32 rows × 16·`wn`), K by steps of 32 through workgroup memory
/// (rows of x and W as `uvec4`, zero past the rows and outputs); the accumulators go through workgroup memory to the guarded
/// epilogue of [`gemm_w`] (bf16 rounding, ReLU², output window). Bindings and `params` as [`gemm_w`] (16-bit weights only).
#[allow(clippy::too_many_arguments)]
pub fn gemm_cm(kdim: u32, n: u32, slot: u32, y_f32: bool, epi: Epi, q4: bool, yw: Option<(u32, u32)>, wn: u32, sg: u32) -> Emitted {
    use crate::spv::CoopElem;
    assert!(kdim.is_multiple_of(32), "gemm_cm: K = {kdim} is not a multiple of 32");
    let so = q4.then(|| q4_so_words(n as usize, kdim as usize));
    let threads = 4 * sg;
    let bn = gemm_cm_bn(wn);
    let mut k = Kernel::new(threads, sg);
    let p = k.buffer(0, Elem::U32);
    let x = k.buffer(1, Elem::UVec4);
    let w = k.buffer(2, if q4 { Elem::U32 } else { Elem::UVec4 });
    let y = k.buffer(3, if y_f32 { Elem::F32 } else { Elem::U16 });
    // rows of 32 bf16 = 4 uvec4, padded to 5 (bank spread)
    let rs = 5u32;
    let a_s = k.shared_vec4(CM_BM * rs);
    let b_s = k.shared_vec4(bn * rs);
    let bl_s = q4.then(|| k.shared_vec4(bn * rs));
    let cs = bn + 4;
    let c_s = k.shared(CM_BM * cs, true);
    let g = k.flat_group();
    let nt = k.u(n.div_ceil(bn));
    let mt = k.udiv(g, nt);
    let ntile = k.umod(g, nt);
    let sl = k.u(slot);
    let rows = k.ld(p, sl);
    let bmc = k.u(CM_BM);
    let m0 = k.imul(mt, bmc);
    let out = uge(&mut k, m0, rows);
    k.return_if(out);
    let bnc = k.u(bn);
    let n0 = k.imul(ntile, bnc);
    let lid = k.local_id();
    let sgid = k.subgroup_id();
    let one = k.u(1);
    let two = k.u(2);
    let four = k.u(4);
    let zero = k.u(0);
    let wm = k.shr(sgid, one);
    let wnn = k.and(sgid, one);
    let nc = k.u(n);
    let k8 = k.u(kdim / 8);
    let rsc = k.u(rs);
    let ta = k.coopmat_type(CoopElem::Bf16, 16, 16, 0);
    let tb = k.coopmat_type(CoopElem::Bf16, 16, 16, 1);
    let tc = k.coopmat_type(CoopElem::F32, 16, 16, 2);
    let z = k.coopmat_zero(tc);
    let acc: Vec<Var> = (0..2 * wn).map(|_| k.var_of(tc, z)).collect();
    let kc = k.u(kdim);
    let step = k.u(32);
    let zv = k.uvec4([zero; 4]);
    k.for_(zero, kc, step, |k, k0| {
        let cst = k.u(3);
        let k08 = k.shr(k0, cst);
        // x: 64 rows × 4 uvec4
        for i in 0..(CM_BM * 4).div_ceil(threads) {
            let e = k.u(i * threads);
            let e = k.iadd(lid, e);
            let lim = k.u(CM_BM * 4);
            let ok_e = k.ult(e, lim);
            k.if_(ok_e, |k| {
                let r = k.shr(e, two);
                let cst = k.u(3);
                let c = k.and(e, cst);
                let row = k.iadd(m0, r);
                let inr = k.ult(row, rows);
                let v = k.var_uvec4(zv);
                k.if_(inr, |k| {
                    let at = k.imul(row, k8);
                    let at = k.iadd(at, k08);
                    let at = k.iadd(at, c);
                    let xv = k.ld(x, at);
                    k.set(v, xv);
                });
                let sa = k.imul(r, rsc);
                let sa = k.iadd(sa, c);
                let vv = k.get(v);
                k.sst(a_s, sa, vv);
            });
        }
        // W: bn rows (outputs) × 4 uvec4
        for i in 0..(bn * 4).div_ceil(threads) {
            let e = k.u(i * threads);
            let e = k.iadd(lid, e);
            let lim = k.u(bn * 4);
            let ok_e = k.ult(e, lim);
            k.if_(ok_e, |k| {
                let r = k.shr(e, two);
                let cst = k.u(3);
                let c = k.and(e, cst);
                let col = k.iadd(n0, r);
                let inn = k.ult(col, nc);
                let v = k.var_uvec4(zv);
                let vl = bl_s.map(|_| k.var_uvec4(zv));
                k.if_(inn, |k| {
                    let at = k.imul(col, k8);
                    let at = k.iadd(at, k08);
                    let at = k.iadd(at, c);
                    match so {
                        None => {
                            let wv = k.ld(w, at);
                            k.set(v, wv);
                        }
                        Some(so) => {
                            let f = q4_word8(k, w, so, at);
                            let mut hi = Vec::with_capacity(8);
                            let mut lo = Vec::with_capacity(8);
                            for &fv in &f {
                                let h = r16(k, fv);
                                let l = k.fsub(fv, h);
                                hi.push(k.f_to_bits(h));
                                let l = r16(k, l);
                                lo.push(k.f_to_bits(l));
                            }
                            let pack = |k: &mut Kernel, b: &[Word]| {
                                let sixteen = k.u(16);
                                let mask = k.u(0xffff_0000);
                                let c: Vec<Word> = (0..4)
                                    .map(|j| {
                                        let a = k.shr(b[2 * j], sixteen);
                                        let h = k.and(b[2 * j + 1], mask);
                                        k.or(a, h)
                                    })
                                    .collect();
                                k.uvec4([c[0], c[1], c[2], c[3]])
                            };
                            let hv = pack(k, &hi);
                            k.set(v, hv);
                            let lv = pack(k, &lo);
                            k.set(vl.unwrap(), lv);
                        }
                    }
                });
                let sa = k.imul(r, rsc);
                let sa = k.iadd(sa, c);
                let vv = k.get(v);
                k.sst(b_s, sa, vv);
                if let (Some(bl), Some(vl)) = (bl_s, vl) {
                    let lv = k.get(vl);
                    k.sst(bl, sa, lv);
                }
            });
        }
        k.barrier();
        for kk in 0..2u32 {
            let ko = k.u(kk * 2);
            let a: Vec<Word> = (0..2u32)
                .map(|i| {
                    let cst = k.u(32);
                    let r = k.imul(wm, cst);
                    let cst = k.u(16 * i);
                    let r = k.iadd(r, cst);
                    let at = k.imul(r, rsc);
                    let at = k.iadd(at, ko);
                    k.coop_load_shared(ta, a_s, at, false, rs)
                })
                .collect();
            for j in 0..wn {
                let cst = k.u(16 * wn);
                let r = k.imul(wnn, cst);
                let cst = k.u(16 * j);
                let r = k.iadd(r, cst);
                let at = k.imul(r, rsc);
                let at = k.iadd(at, ko);
                let b = k.coop_load_shared(tb, b_s, at, true, rs);
                let bl = bl_s.map(|bl| k.coop_load_shared(tb, bl, at, true, rs));
                for (i, &av) in a.iter().enumerate() {
                    let v = acc[i * wn as usize + j as usize];
                    let mut cv = k.get(v);
                    if let Some(bl) = bl {
                        cv = k.coop_muladd(tc, av, bl, cv);
                    }
                    cv = k.coop_muladd(tc, av, b, cv);
                    k.set(v, cv);
                }
            }
        }
        k.barrier();
    });
    let csc = k.u(cs);
    for i in 0..2u32 {
        for j in 0..wn {
            let cst = k.u(32);
            let r = k.imul(wm, cst);
            let cst = k.u(16 * i);
            let r = k.iadd(r, cst);
            let cst = k.u(16 * wn);
            let c = k.imul(wnn, cst);
            let cst = k.u(16 * j);
            let c = k.iadd(c, cst);
            let at = k.imul(r, csc);
            let at = k.iadd(at, c);
            let v = k.get(acc[(i * wn + j) as usize]);
            k.coop_store_shared(c_s, at, v, cs);
        }
    }
    k.barrier();
    let total = k.u(CM_BM * bn);
    let tc_ = k.u(threads);
    k.for_(lid, total, tc_, |k, e| {
        let r = k.udiv(e, bnc);
        let c = k.umod(e, bnc);
        let row = k.iadd(m0, r);
        let col = k.iadd(n0, c);
        let r_in = k.ult(row, rows);
        let c_in = k.ult(col, nc);
        let both = k.land(r_in, c_in);
        k.if_(both, |k| {
            let sa = k.imul(r, csc);
            let sa = k.iadd(sa, c);
            let s = k.sld(c_s, sa);
            let at = match yw {
                Some((ld, y0)) => {
                    let ldc = k.u(ld);
                    let at = k.imul(row, ldc);
                    let y0c = k.u(y0);
                    let at = k.iadd(at, y0c);
                    k.iadd(at, col)
                }
                None => {
                    let at = k.imul(row, nc);
                    k.iadd(at, col)
                }
            };
            epilogue(k, y, at, s, y_f32, epi);
        });
    });
    let _ = four;
    let name = format!(
        "ol_gemm_cm{wn}_{kdim}x{n}_s{slot}{}{}{}{}",
        if y_f32 { "_yf" } else { "" },
        if epi == Epi::Relu2 { "_relu2" } else { "" },
        if q4 { "_q4" } else { "" },
        yw.map_or(String::new(), |(ld, y0)| format!("_ld{ld}o{y0}"))
    );
    done(name, k, 4)
}

/// Groups of [`gemm`] for `rows` rows.
pub fn gemm_groups(n: u32, rows: u32) -> u32 {
    rows.div_ceil(GT) * n.div_ceil(GT)
}

/// cos and sin of `x` (OlalaOptions::soft_trig): `true`, in software: `x` brought into [−π, π] by x − 2π·round(x / 2π)
/// (2π in two parts, by fma; nothing moves inside [−π, π]), |x| folded into [0, π/2] by π − |x| (π in two parts: the
/// first subtraction is exact), then the Taylor polynomials of sin to u¹¹ and of cos to u¹² (Horner, fma; truncation
/// under 6e-8 at π/2), the signs put back. `false`: GLSL.std.450 Cos and Sin of the driver. The Vulkan spec allows the
/// driver 2⁻¹¹ absolute on [−π, π]: the Arc 140V (ANV) gives 3.4e-5, the RTX 4080 3.8e-7 ([`super::olala::trig_probe`]).
pub fn cos_sin(k: &mut Kernel, x: Word, soft: bool) -> (Word, Word) {
    if !soft {
        let c = k.cos(x);
        let s = k.sin(x);
        return (c, s);
    }
    use std::f64::consts::{FRAC_PI_2, PI, TAU};
    let inv = k.f((1.0 / TAU) as f32);
    let nq = k.fmul(x, inv);
    let nq = k.round_even(nq);
    let nq = k.fneg(nq);
    let thi = k.f(TAU as f32);
    let tlo = k.f((TAU - TAU as f32 as f64) as f32);
    let r = k.fma(nq, thi, x);
    let r = k.fma(nq, tlo, r);
    let a = k.fabs(r);
    let hp = k.f(FRAC_PI_2 as f32);
    let far = k.fgt(a, hp);
    let phi = k.f(PI as f32);
    let plo = k.f((PI - PI as f32 as f64) as f32);
    let b = k.fsub(phi, a);
    let b = k.fadd(b, plo);
    let u = k.select_f(far, b, a);
    let u2 = k.fmul(u, u);
    let fact = |n: u32| (1..=n).map(|i| i as f64).product::<f64>();
    let mut ps = k.f((-1.0 / fact(11)) as f32);
    for n in [9u32, 7, 5, 3] {
        let sg = if n % 4 == 1 { 1.0 } else { -1.0 };
        let cc = k.f((sg / fact(n)) as f32);
        ps = k.fma(ps, u2, cc);
    }
    let pu = k.fmul(ps, u2);
    let sn = k.fma(pu, u, u);
    let mut pc = k.f((1.0 / fact(12)) as f32);
    for n in [10u32, 8, 6, 4, 2] {
        let sg = if n % 4 == 0 { 1.0 } else { -1.0 };
        let cc = k.f((sg / fact(n)) as f32);
        pc = k.fma(pc, u2, cc);
    }
    let one = k.f(1.0);
    let cs = k.fma(pc, u2, one);
    let ncs = k.fneg(cs);
    let cs = k.select_f(far, ncs, cs);
    let zf = k.f(0.0);
    let neg = k.fgt(zf, r);
    let nsn = k.fneg(sn);
    let sn = k.select_f(neg, nsn, sn);
    (cs, sn)
}

/// The probe of [`super::olala::trig_probe`]: y[4i..4i + 4] = the driver's sin and cos of x[i], then [`cos_sin`]'s
/// software sin and cos. Bindings `x, y`; groups ⌈n/256⌉.
pub fn trig_probe(n: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(256, sg);
    let x = k.buffer(0, Elem::F32);
    let y = k.buffer(1, Elem::F32);
    let i = k.global_id();
    let nc = k.u(n);
    let inside = k.ult(i, nc);
    k.if_(inside, |k| {
        let v = k.ld(x, i);
        let (hc, hs) = cos_sin(k, v, false);
        let (sc, ss) = cos_sin(k, v, true);
        let four = k.u(4);
        let o = k.imul(i, four);
        for (j, w) in [hs, hc, ss, sc].into_iter().enumerate() {
            let jc = k.u(j as u32);
            let oj = k.iadd(o, jc);
            k.st(y, oj, w);
        }
    });
    done(format!("ol_trig_probe_{n}"), k, 2)
}

/// The geodesic residual (OLALA.md §2.3) in place on `x`, with the bf16 roundings of the HF module (the products, the
/// reductions, `c`, the tangent, `u`, `R`, `u·R` bf16; `θ` and the combination f32), as the Metal port. Bindings `params,
/// x (bf16 [T][d], in/out), g (bf16 [T][d]), geo (f32: scale, bias, l + 1)`; groups T.
pub fn geodesic(d: u32, sg: u32, soft: bool) -> Emitted {
    let mut k = Kernel::new(256, sg);
    let p = k.buffer(0, Elem::U32);
    let x = k.buffer(1, Elem::U16);
    let gb = k.buffer(2, Elem::U16);
    let geo = k.buffer(3, Elem::F32);
    let scratch = k.shared(k.subgroups() + 1, true);
    let t = k.flat_group();
    let z = k.u(0);
    let tn = k.ld(p, z);
    let out = uge(&mut k, t, tn);
    k.return_if(out);
    let lid = k.local_id();
    let dc = k.u(d);
    let base = k.imul(t, dc);
    let step = k.u(256);
    let a = vars(&mut k, 3);
    k.for_(lid, dc, step, |k, i| {
        let at = k.iadd(base, i);
        let xw = k.ld(x, at);
        let xv = bf(k, xw);
        let gw = k.ld(gb, at);
        let gv = bf(k, gw);
        let xx = k.fmul(xv, xv);
        let xx = r16(k, xx);
        add_to(k, a[0], xx);
        let xg = k.fmul(xv, gv);
        let xg = r16(k, xg);
        add_to(k, a[1], xg);
        let s2 = k.get(a[2]);
        let s2 = k.fma(xv, xv, s2);
        k.set(a[2], s2);
    });
    let sxx = k.get(a[0]);
    let sxx = k.wg_reduce(sxx, scratch, false);
    let sxg = k.get(a[1]);
    let sxg = k.wg_reduce(sxg, scratch, false);
    let sx2 = k.get(a[2]);
    let sx2 = k.wg_reduce(sx2, scratch, false);
    let sxx = r16(&mut k, sxx);
    let e12 = k.f(1e-12);
    let nx2 = k.fmax(sxx, e12);
    let nx2 = r16(&mut k, nx2);
    let sxg = r16(&mut k, sxg);
    let c = k.fdiv(sxg, nx2);
    let c = r16(&mut k, c);
    let tangent = |k: &mut Kernel, i: Word| -> (Word, Word, Word) {
        let at = k.iadd(base, i);
        let xw = k.ld(x, at);
        let xv = bf(k, xw);
        let gw = k.ld(gb, at);
        let gv = bf(k, gw);
        let cx = k.fmul(c, xv);
        let cx = r16(k, cx);
        let gr = k.fsub(gv, cx);
        (at, xv, r16(k, gr))
    };
    let st = vars(&mut k, 1)[0];
    k.for_(lid, dc, step, |k, i| {
        let (_, _, gr) = tangent(k, i);
        let s = k.get(st);
        let s = k.fma(gr, gr, s);
        k.set(st, s);
    });
    let stt = k.get(st);
    let stt = k.wg_reduce(stt, scratch, false);
    let ts = k.sqrt(stt);
    let ts = r16(&mut k, ts);
    let e8 = k.f(1e-8);
    let ts = k.fmax(ts, e8);
    let ts = r16(&mut k, ts);
    let rr = k.sqrt(sx2);
    let rr = r16(&mut k, rr);
    let e6 = k.f(1e-6);
    let rr = k.fmax(rr, e6);
    let rr = r16(&mut k, rr);
    let th = k.fdiv(ts, rr);
    let th = r16(&mut k, th);
    let q = k.f(std::f32::consts::FRAC_PI_4);
    let th = k.fmin(th, q);
    let th = r16(&mut k, th);
    let i0 = k.u(0);
    let i1 = k.u(1);
    let i2 = k.u(2);
    let sc = k.ld(geo, i0);
    let bi = k.ld(geo, i1);
    let l1 = k.ld(geo, i2);
    let th = k.fma(th, sc, bi);
    let th = k.fdiv(th, l1);
    let th = k.fmin(th, q);
    let (ct, sn) = cos_sin(&mut k, th, soft);
    k.for_(lid, dc, step, |k, i| {
        let (at, xv, gr) = tangent(k, i);
        let u = k.fdiv(gr, ts);
        let u = r16(k, u);
        let ur = k.fmul(u, rr);
        let ur = r16(k, ur);
        let a = k.fmul(xv, ct);
        let b = k.fmul(ur, sn);
        let o = k.fadd(a, b);
        let o = rb(k, o);
        k.st(x, at, o);
    });
    done(format!("ol_geodesic_{d}{}", if soft { "_st" } else { "" }), k, 4)
}

/// `y = bf16(a + b)` over `params[0] · d` values. Bindings `params, a, b, y`; groups `⌈T·d / 256⌉`.
pub fn add(d: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(256, sg);
    let p = k.buffer(0, Elem::U32);
    let a = k.buffer(1, Elem::U16);
    let b = k.buffer(2, Elem::U16);
    let y = k.buffer(3, Elem::U16);
    let i = k.global_id();
    let z = k.u(0);
    let tn = k.ld(p, z);
    let dc = k.u(d);
    let total = k.imul(tn, dc);
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let av = k.ld(a, i);
        let av = bf(k, av);
        let bv = k.ld(b, i);
        let bv = bf(k, bv);
        let s = k.fadd(av, bv);
        let s = rb(k, s);
        k.st(y, i, s);
    });
    done(format!("ol_add_{d}"), k, 4)
}

/// `dst[i] = src[i]` for `i < n` words. Bindings `src, dst`; groups `⌈n / 256⌉`.
pub fn copy_words(n: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(256, sg);
    let s = k.buffer(0, Elem::U32);
    let d = k.buffer(1, Elem::U32);
    let i = k.global_id();
    let nc = k.u(n);
    let inside = k.ult(i, nc);
    k.if_(inside, |k| {
        let v = k.ld(s, i);
        k.st(d, i, v);
    });
    done(format!("ol_copy_{n}"), k, 2)
}

/// The rows of `params[0]` × `w` words copied. Bindings `params, src, dst`; groups `⌈T·w / 256⌉`.
pub fn copy_rows(w: u32, sg: u32) -> Emitted {
    let mut k = Kernel::new(256, sg);
    let p = k.buffer(0, Elem::U32);
    let s = k.buffer(1, Elem::U32);
    let d = k.buffer(2, Elem::U32);
    let i = k.global_id();
    let z = k.u(0);
    let tn = k.ld(p, z);
    let wc = k.u(w);
    let total = k.imul(tn, wc);
    let inside = k.ult(i, total);
    k.if_(inside, |k| {
        let v = k.ld(s, i);
        k.st(d, i, v);
    });
    done(format!("ol_copy_rows_{w}"), k, 3)
}

/// The width of a row of the concatenated projection of an M layer: `in_proj` (`H · (2P + 3)`) then `in_proj_dyn`.
pub fn m_proj_width(c: &OlalaConfig) -> usize {
    c.mamba.in_proj_rows() + c.mamba.dyn_rows()
}

/// The offsets of the concatenated projection of a V layer: `c_q | W_A_k | W_A_v | W_B_k | W_B_v | shift_proj_k |
/// shift_proj_v | lambda_proj | gate_proj`.
#[derive(Clone, Copy, Debug)]
pub struct VLayout {
    pub q: usize,
    pub ak: usize,
    pub av: usize,
    pub bk: usize,
    pub bv: usize,
    pub shk: usize,
    pub shv: usize,
    pub lam: usize,
    pub gate: usize,
    pub width: usize,
}

pub fn v_layout(c: &OlalaConfig) -> VLayout {
    let a = &c.attn;
    // The four candidates of 4-bit weights (OLALA.md §6: c_q, W_B_k, W_B_v, gate_proj) first, then the matrices that stay
    // bf16 (W_A_k, W_A_v, shift_proj_k, shift_proj_v, lambda_proj): with Q4 the projection is two matrices, columns
    // `[0, ak)` and `[ak, width)` of the same row.
    let q = 0;
    let bk = q + a.q_heads * a.head_dim;
    let bv = bk + a.rank * a.head_dim;
    let gate = bv + a.rank * a.head_dim;
    let ak = gate + a.signal_heads * a.head_dim;
    let av = ak + a.kv_heads * a.rank;
    let shk = av + a.kv_heads * a.rank;
    let shv = shk + a.kv_heads;
    let lam = shv + a.kv_heads;
    let width = lam + a.kv_heads;
    VLayout { q, ak, av, bk, bv, shk, shv, lam, gate, width }
}

/// The scalars of each (token, head) of an M layer and the angle scan: `dt = softplus(dt_raw + dt_bias)`, `a =
/// min(−softplus(A_raw), −1e-4)`, `trap = sigmoid(trap_raw)` (f32); `sc[t][h] = (a·dt, trap·dt, (1 − trap)·dt, dt)`;
/// `θ_i ← θ_i + π·tanh(ang_i)·dt`, wrapped to [−π, π] every token, each token's angles into `th`, the last into the state.
/// Bindings `params, proj (bf16 [T][LDP]), dt_bias (f32 [H]), θ state (f32 [H][A]), th (f32 [T][H][A]), sc (f32
/// [T][H][4])`; groups H, a subgroup, a lane per angle.
pub fn m3_scan(c: &OlalaConfig, sg: u32) -> Emitted {
    let m = &c.mamba;
    assert!(m.angles as u32 <= sg, "m3_scan: {} angles in a subgroup of {sg}", m.angles);
    let (hh, pp, w, a_n, ldp, dynoff) = (m.heads as u32, m.head_dim as u32, m.per_head() as u32, m.angles as u32, m_proj_width(c) as u32, (m.in_proj_rows() + 2 * m.rank * m.d_state) as u32);
    let mut k = Kernel::new(sg, sg);
    let p = k.buffer(0, Elem::U32);
    let proj = k.buffer(1, Elem::U16);
    let dtb = k.buffer(2, Elem::F32);
    let ths = k.buffer(3, Elem::F32);
    let tho = k.buffer(4, Elem::F32);
    let sc = k.buffer(5, Elem::F32);
    let h = k.flat_group();
    let i = k.lane();
    let ac = k.u(a_n);
    let live = k.ult(i, ac);
    let si = k.imul(h, ac);
    let si = k.iadd(si, i);
    let th = vars(&mut k, 1)[0];
    k.if_(live, |k| {
        let v = k.ld(ths, si);
        k.set(th, v);
    });
    let z = k.u(0);
    let tn = k.ld(p, z);
    let one = k.u(1);
    k.for_(z, tn, one, |k, t| {
        let ldc = k.u(ldp);
        let row = k.imul(t, ldc);
        let hw = k.u(w);
        let hb = k.imul(h, hw);
        let hb = k.iadd(row, hb);
        let o = k.u(2 * pp);
        let a0 = k.iadd(hb, o);
        let dtr = k.ld(proj, a0);
        let dtr = bf(k, dtr);
        let db = k.ld(dtb, h);
        let x = k.fadd(dtr, db);
        let dt = softplus(k, x);
        let a1 = k.iadd(a0, one);
        let ar = k.ld(proj, a1);
        let ar = bf(k, ar);
        let sp = softplus(k, ar);
        let a = k.fneg(sp);
        let fl = k.f(-1e-4);
        let a = k.fmin(a, fl);
        let a2 = k.iadd(a1, one);
        let tr = k.ld(proj, a2);
        let tr = bf(k, tr);
        let trap = k.sigmoid(tr);
        let zero = k.u(0);
        let first = k.ieq(i, zero);
        k.if_(first, |k| {
            let hc = k.u(hh);
            let at = k.imul(t, hc);
            let at = k.iadd(at, h);
            let four = k.u(4);
            let at = k.imul(at, four);
            let ad = k.fmul(a, dt);
            k.st(sc, at, ad);
            let one = k.u(1);
            let at1 = k.iadd(at, one);
            let g = k.fmul(trap, dt);
            k.st(sc, at1, g);
            let at2 = k.iadd(at1, one);
            let onef = k.f(1.0);
            let nt = k.fsub(onef, trap);
            let dl = k.fmul(nt, dt);
            k.st(sc, at2, dl);
            let at3 = k.iadd(at2, one);
            k.st(sc, at3, dt);
        });
        k.if_(live, |k| {
            let dc = k.u(dynoff);
            let aa = k.iadd(row, dc);
            let aa = k.iadd(aa, i);
            let ang = k.ld(proj, aa);
            let ang = bf(k, ang);
            let tt = tanh(k, ang);
            let pi = k.f(std::f32::consts::PI);
            let inc = k.fmul(pi, tt);
            let inc = k.fmul(inc, dt);
            let cur = k.get(th);
            let v = k.fadd(cur, inc);
            // wrap: v − 2π·round(v / 2π), round by a conversion of v/2π + 0.5 + 1024 (|v| stays small)
            let inv = k.f(1.0 / std::f32::consts::TAU);
            let q = k.fmul(v, inv);
            let off = k.f(1024.5);
            let q = k.fadd(q, off);
            let qi = k.f2u(q);
            let qf = k.u2f(qi);
            let o1 = k.f(1024.0);
            let r = k.fsub(qf, o1);
            let tau = k.f(std::f32::consts::TAU);
            let nr = k.fneg(r);
            let v = k.fma(nr, tau, v);
            k.set(th, v);
            let hc = k.u(hh);
            let at = k.imul(t, hc);
            let at = k.iadd(at, h);
            let at = k.imul(at, ac);
            let at = k.iadd(at, i);
            k.st(tho, at, v);
        });
    });
    k.if_(live, |k| {
        let v = k.get(th);
        k.st(ths, si, v);
    });
    done("ol_m3_scan", k, 6)
}

/// k and q of each (token, head, rank) of an M layer: `B_r`, `C_r` normed (`bf16(bf16(B·rsqrt(mean(B²) + eps))·bf16(1 +
/// w))`), plus the head's bias (f32), rotated by the head's angles (pairs `(i, i + N/2)`, `i < A`). Bindings `params, proj,
/// th, B_norm w (bf16 [N]), C_norm w, B_bias (f32 [H][R][N]), C_bias, kb (f32 [T][H][R][N]), qb`; groups `H · T`, an
/// invocation per state column.
pub fn m3_qk(c: &OlalaConfig, sg: u32, soft: bool) -> Emitted {
    let m = &c.mamba;
    let (hh, nn, rr, a_n, ldp, ino) = (m.heads as u32, m.d_state as u32, m.rank as u32, m.angles as u32, m_proj_width(c) as u32, m.in_proj_rows() as u32);
    let wg = nn.next_multiple_of(sg).max(sg);
    let half = nn / 2;
    let mut k = Kernel::new(wg, sg);
    let p = k.buffer(0, Elem::U32);
    let proj = k.buffer(1, Elem::U16);
    let thb = k.buffer(2, Elem::F32);
    let bw = k.buffer(3, Elem::U16);
    let cw = k.buffer(4, Elem::U16);
    let bb = k.buffer(5, Elem::F32);
    let cb = k.buffer(6, Elem::F32);
    let kb = k.buffer(7, Elem::F32);
    let qb = k.buffer(8, Elem::F32);
    let scratch = k.shared(k.subgroups() + 1, true);
    let kv = k.shared(rr * nn, true);
    let qv = k.shared(rr * nn, true);
    let g = k.flat_group();
    let hc = k.u(hh);
    let h = k.umod(g, hc);
    let t = k.udiv(g, hc);
    let z = k.u(0);
    let tn = k.ld(p, z);
    let out = uge(&mut k, t, tn);
    k.return_if(out);
    let n = k.local_id();
    let ncc = k.u(nn);
    let inr = k.ult(n, ncc);
    let ldc = k.u(ldp);
    let row = k.imul(t, ldc);
    let ic = k.u(ino);
    let row = k.iadd(row, ic);
    let nsafe = k.select_u(inr, n, z);
    let wb = k.ld(bw, nsafe);
    let wb = bf(&mut k, wb);
    let one = k.f(1.0);
    let wb = k.fadd(one, wb);
    let wb = r16(&mut k, wb);
    let wc = k.ld(cw, nsafe);
    let wc = bf(&mut k, wc);
    let wc = k.fadd(one, wc);
    let wc = r16(&mut k, wc);
    let inv_n = k.f(1.0 / nn as f32);
    let eps = k.f(c.eps);
    let zf = k.f(0.0);
    for r in 0..rr {
        for (which, (src_off, w, bias, dst)) in [(r * nn, wb, bb, kv), ((rr + r) * nn, wc, cb, qv)].into_iter().enumerate() {
            let _ = which;
            let o = k.u(src_off);
            let at = k.iadd(row, o);
            let at = k.iadd(at, nsafe);
            let v = k.ld(proj, at);
            let v = bf(&mut k, v);
            let v = k.select_f(inr, v, zf);
            let sq = k.fmul(v, v);
            let s = k.wg_reduce(sq, scratch, false);
            let mean = k.fmul(s, inv_n);
            let me = k.fadd(mean, eps);
            let rs = k.rsqrt(me);
            let nv = k.fmul(v, rs);
            let nv = r16(&mut k, nv);
            let nv = k.fmul(nv, w);
            let nv = r16(&mut k, nv);
            k.if_(inr, |k| {
                let rc = k.u(rr);
                let hb = k.imul(h, rc);
                let rcc = k.u(r);
                let hb = k.iadd(hb, rcc);
                let hb = k.imul(hb, ncc);
                let hb = k.iadd(hb, n);
                let bv = k.ld(bias, hb);
                let val = k.fadd(nv, bv);
                let sa = k.u(r * nn);
                let sa = k.iadd(sa, n);
                k.sst(dst, sa, val);
            });
        }
    }
    k.barrier();
    k.if_(inr, |k| {
        let ac = k.u(a_n);
        let hfc = k.u(half);
        let lo = k.ult(n, ac);
        let ge_h = uge(k, n, hfc);
        let top = k.iadd(hfc, ac);
        let lt_t = k.ult(n, top);
        let hi = k.land(ge_h, lt_t);
        let idx_hi = k.isub(n, hfc);
        let ai = k.select_u(hi, idx_hi, n);
        let rot = k.lor(lo, hi);
        let ai = k.select_u(rot, ai, z);
        let tb = k.imul(t, hc);
        let tb = k.iadd(tb, h);
        let tb = k.imul(tb, ac);
        let tb = k.iadd(tb, ai);
        let ang = k.ld(thb, tb);
        let (cs, sn) = cos_sin(k, ang, soft);
        let onef = k.f(1.0);
        let zf = k.f(0.0);
        let cs = k.select_f(rot, cs, onef);
        let sn = k.select_f(rot, sn, zf);
        let partner_hi = k.iadd(n, hfc);
        let partner = k.select_u(lo, partner_hi, idx_hi);
        let partner = k.select_u(rot, partner, n);
        for r in 0..rr {
            for (src, dst) in [(kv, kb), (qv, qb)] {
                let o = k.u(r * nn);
                let a_own = k.iadd(o, n);
                let own = k.sld(src, a_own);
                let a_p = k.iadd(o, partner);
                let oth = k.sld(src, a_p);
                // lo: own·cos − partner·sin; hi: partner·sin + own·cos
                let oc = k.fmul(own, cs);
                let ps = k.fmul(oth, sn);
                let lo_v = k.fsub(oc, ps);
                let hi_v = k.fadd(ps, oc);
                let v = k.select_f(lo, lo_v, hi_v);
                let v = k.select_f(rot, v, own);
                let rc = k.u(rr);
                let at = k.imul(t, hc);
                let at = k.iadd(at, h);
                let at = k.imul(at, rc);
                let rcc = k.u(r);
                let at = k.iadd(at, rcc);
                let at = k.imul(at, ncc);
                let at = k.iadd(at, n);
                k.st(dst, at, v);
            }
        }
    });
    done(if soft { "ol_m3_qk_st" } else { "ol_m3_qk" }, k, 9)
}

/// The Mamba-3 MIMO recurrence of an M layer over the T rows of a block, in order (OLALA.md §2.4): per row,
/// `S ← α·(S + δ·Σ_r k'_r ⊗ v'_r) + γ·Σ_r k_r ⊗ v_r` (`α = e^{a·dt}`, k' and v' the previous row's k and `x·mimo_x`, the
/// state's k' and x' for the first row), `o_r = S·q_r + D·v_r`, `o_r *= silu(z·mimo_z_r)`, `y = bf16(Σ_r mimo_o_r·o_r)`.
/// A subgroup per (head, column p), lane l holding `S[p][l + 32j]`. A block of one row is the decode step: the same carry.
/// Bindings `params, proj, sc, kb, qb, mimo_x (f32 [H][R][P]), mimo_z, mimo_o, D (f32 [H]), S (f32 [H][P][N]), k' (f32
/// [H][R][N]), x' (f32 [H][P]), y (bf16 [T][H·P])`; groups `H·P / 8`, eight subgroups each.
pub fn m3_rec(c: &OlalaConfig, sg: u32) -> Emitted {
    let m = &c.mamba;
    let (hh, pp, nn, rr, w, ldp) = (m.heads as u32, m.head_dim as u32, m.d_state as u32, m.rank as u32, m.per_head() as u32, m_proj_width(c) as u32);
    const SGS: u32 = 8;
    assert!(pp.is_multiple_of(SGS), "m3_rec: P = {pp}");
    let nj = nn.div_ceil(sg);
    let mut k = Kernel::new(SGS * sg, sg);
    let prm = k.buffer(0, Elem::U32);
    let proj = k.buffer(1, Elem::U16);
    let sc = k.buffer(2, Elem::F32);
    let kb = k.buffer(3, Elem::F32);
    let qb = k.buffer(4, Elem::F32);
    let mxb = k.buffer(5, Elem::F32);
    let mzb = k.buffer(6, Elem::F32);
    let mob = k.buffer(7, Elem::F32);
    let db = k.buffer(8, Elem::F32);
    let sb = k.buffer(9, Elem::F32);
    let kst = k.buffer(10, Elem::F32);
    let xst = k.buffer(11, Elem::F32);
    let y = k.buffer(12, Elem::U16);
    let g = k.flat_group();
    let per = k.u(pp / SGS);
    let h = k.udiv(g, per);
    let pb = k.umod(g, per);
    let sgsc = k.u(SGS);
    let p = k.imul(pb, sgsc);
    let sgid = k.subgroup_id();
    let p = k.iadd(p, sgid);
    let lane = k.lane();
    let pc = k.u(pp);
    let nc = k.u(nn);
    let rc = k.u(rr);
    let hc = k.u(hh);
    let z = k.u(0);
    // columns of this lane, clamped (the lanes past N hold zeros and add nothing)
    let mut cols = Vec::new();
    let mut live = Vec::new();
    for j in 0..nj {
        let o = k.u(j * sg);
        let n = k.iadd(lane, o);
        let l = k.ult(n, nc);
        cols.push(k.select_u(l, n, z));
        live.push(l);
    }
    let zf = k.f(0.0);
    let hp = k.imul(h, pc);
    let hp = k.iadd(hp, p);
    let sbase = k.imul(hp, nc);
    let s: Vec<Var> = (0..nj as usize)
        .map(|j| {
            let at = k.iadd(sbase, cols[j]);
            let v = k.ld(sb, at);
            let v = k.select_f(live[j], v, zf);
            k.var_f32(v)
        })
        .collect();
    let mut mx = Vec::new();
    let mut mz = Vec::new();
    let mut mo = Vec::new();
    for r in 0..rr {
        let hr = k.imul(h, rc);
        let rcc = k.u(r);
        let hr = k.iadd(hr, rcc);
        let at = k.imul(hr, pc);
        let at = k.iadd(at, p);
        mx.push(k.ld(mxb, at));
        mz.push(k.ld(mzb, at));
        mo.push(k.ld(mob, at));
    }
    let dh = k.ld(db, h);
    let tn = k.ld(prm, z);
    let one = k.u(1);
    let ldc = k.u(ldp);
    let wc = k.u(w);
    let hw = k.imul(h, wc);
    k.for_(z, tn, one, |k, t| {
        let sat = k.imul(t, hc);
        let sat = k.iadd(sat, h);
        let four = k.u(4);
        let sat = k.imul(sat, four);
        let ad = k.ld(sc, sat);
        let one = k.u(1);
        let s1 = k.iadd(sat, one);
        let gm = k.ld(sc, s1);
        let s2 = k.iadd(s1, one);
        let dl = k.ld(sc, s2);
        let alpha = k.exp(ad);
        let row = k.imul(t, ldc);
        let row = k.iadd(row, hw);
        let xa = k.iadd(row, pc);
        let xa = k.iadd(xa, p);
        let xv = k.ld(proj, xa);
        let xv = bf(k, xv);
        let za = k.iadd(row, p);
        let zv = k.ld(proj, za);
        let zv = bf(k, zv);
        // the previous row's x and k: of this block, or the state's
        let xpv = k.var_f32(zf);
        let kp: Vec<Vec<Var>> = (0..rr).map(|_| vars(k, nj as usize)).collect();
        let zero = k.u(0);
        let first = k.ieq(t, zero);
        k.if_else(
            first,
            |k| {
                let v = k.ld(xst, hp);
                k.set(xpv, v);
                for r in 0..rr as usize {
                    for j in 0..nj as usize {
                        let rcc = k.u(r as u32);
                        let at = k.imul(h, rc);
                        let at = k.iadd(at, rcc);
                        let at = k.imul(at, nc);
                        let at = k.iadd(at, cols[j]);
                        let v = k.ld(kst, at);
                        k.set(kp[r][j], v);
                    }
                }
            },
            |k| {
                let one = k.u(1);
                let tp = k.isub(t, one);
                let row = k.imul(tp, ldc);
                let row = k.iadd(row, hw);
                let xa = k.iadd(row, pc);
                let xa = k.iadd(xa, p);
                let v = k.ld(proj, xa);
                let v = bf(k, v);
                k.set(xpv, v);
                for r in 0..rr as usize {
                    for j in 0..nj as usize {
                        let rcc = k.u(r as u32);
                        let at = k.imul(tp, hc);
                        let at = k.iadd(at, h);
                        let at = k.imul(at, rc);
                        let at = k.iadd(at, rcc);
                        let at = k.imul(at, nc);
                        let at = k.iadd(at, cols[j]);
                        let v = k.ld(kb, at);
                        k.set(kp[r][j], v);
                    }
                }
            },
        );
        let xp = k.get(xpv);
        let vcur: Vec<Word> = (0..rr as usize).map(|r| k.fmul(xv, mx[r])).collect();
        let vprev: Vec<Word> = (0..rr as usize).map(|r| k.fmul(xp, mx[r])).collect();
        let kbase = k.imul(t, hc);
        let kbase = k.iadd(kbase, h);
        let kbase = k.imul(kbase, rc);
        for j in 0..nj as usize {
            let mut up = zf;
            let mut uc = zf;
            for r in 0..rr as usize {
                let kpv = k.get(kp[r][j]);
                up = k.fma(kpv, vprev[r], up);
                let rcc = k.u(r as u32);
                let at = k.iadd(kbase, rcc);
                let at = k.imul(at, nc);
                let at = k.iadd(at, cols[j]);
                let kv = k.ld(kb, at);
                uc = k.fma(kv, vcur[r], uc);
            }
            let sv = k.get(s[j]);
            let a = k.fma(dl, up, sv);
            let a = k.fmul(alpha, a);
            let a = k.fma(gm, uc, a);
            let a = k.select_f(live[j], a, zf);
            k.set(s[j], a);
        }
        let mut yv = zf;
        for r in 0..rr as usize {
            let mut part = zf;
            for j in 0..nj as usize {
                let rcc = k.u(r as u32);
                let at = k.iadd(kbase, rcc);
                let at = k.imul(at, nc);
                let at = k.iadd(at, cols[j]);
                let q = k.ld(qb, at);
                let sv = k.get(s[j]);
                part = k.fma(sv, q, part);
            }
            let o = k.sg_fadd(part);
            let o = k.fma(dh, vcur[r], o);
            let gz = k.fmul(zv, mz[r]);
            let gz = silu(k, gz);
            let o = k.fmul(o, gz);
            yv = k.fma(mo[r], o, yv);
        }
        let zero = k.u(0);
        let l0 = k.ieq(lane, zero);
        k.if_(l0, |k| {
            let wd = k.u(hh * pp);
            let at = k.imul(t, wd);
            let at = k.iadd(at, hp);
            let hb = rb(k, yv);
            k.st(y, at, hb);
        });
    });
    for j in 0..nj as usize {
        let v = k.get(s[j]);
        let at = k.iadd(sbase, cols[j]);
        k.if_(live[j], |k| k.st(sb, at, v));
    }
    done("ol_m3_rec", k, 13)
}

/// After [`m3_rec`]: the k of the block's last row into the k' state, its x into x'. Bindings `params, proj, kb, k' (f32
/// [H][R][N]), x' (f32 [H][P])`; groups H.
pub fn m3_carry(c: &OlalaConfig, sg: u32) -> Emitted {
    let m = &c.mamba;
    let (hh, pp, nn, rr, w, ldp) = (m.heads as u32, m.head_dim as u32, m.d_state as u32, m.rank as u32, m.per_head() as u32, m_proj_width(c) as u32);
    let mut k = Kernel::new(128, sg);
    let prm = k.buffer(0, Elem::U32);
    let proj = k.buffer(1, Elem::U16);
    let kb = k.buffer(2, Elem::F32);
    let kst = k.buffer(3, Elem::F32);
    let xst = k.buffer(4, Elem::F32);
    let h = k.flat_group();
    let z = k.u(0);
    let tn = k.ld(prm, z);
    let none = k.ieq(tn, z);
    k.return_if(none);
    let one = k.u(1);
    let last = k.isub(tn, one);
    let lid = k.local_id();
    let step = k.u(128);
    let rn = k.u(rr * nn);
    k.for_(lid, rn, step, |k, i| {
        let hc = k.u(hh);
        let at = k.imul(last, hc);
        let at = k.iadd(at, h);
        let at = k.imul(at, rn);
        let at = k.iadd(at, i);
        let v = k.ld(kb, at);
        let d = k.imul(h, rn);
        let d = k.iadd(d, i);
        k.st(kst, d, v);
    });
    let pc = k.u(pp);
    k.for_(lid, pc, step, |k, i| {
        let ldc = k.u(ldp);
        let wc = k.u(w);
        let at = k.imul(last, ldc);
        let hw = k.imul(h, wc);
        let at = k.iadd(at, hw);
        let at = k.iadd(at, pc);
        let at = k.iadd(at, i);
        let v = k.ld(proj, at);
        let v = bf(k, v);
        let d = k.imul(h, pc);
        let d = k.iadd(d, i);
        k.st(xst, d, v);
    });
    done("ol_m3_carry", k, 5)
}

/// Tokens per chunk of the chunked Mamba-3 recurrence ([`m3_gram`], [`m3_chunk`]), as Metal's.
pub const M3_CHUNK: u32 = 8;
/// Columns `p` of a head per workgroup of [`m3_chunk`] (the state's columns are independent).
pub const M3_PG: u32 = 64;

/// Columns p per workgroup of [`m3_chunk`]: `HERBERT_VK_OLALA_M3_PG` (16, 32 or 64), default [`M3_PG`]. Same sums in the same
/// order whatever the value (a thread's work does not depend on it): the bits do not change.
pub fn m3_pg() -> u32 {
    std::env::var("HERBERT_VK_OLALA_M3_PG").ok().and_then(|v| v.parse().ok()).filter(|v| [8u32, 16, 32, 64].contains(v)).unwrap_or(M3_PG)
}

/// The chunks of a block of `t` rows.
pub fn m3_chunks(t: u32) -> u32 {
    t.div_ceil(M3_CHUNK)
}

/// Floats of `gw` for blocks of at most `tmax` rows: `[H][⌈tmax / C⌉][C·R][C·R]`.
pub fn m3_gram_floats(c: &OlalaConfig, tmax: u32) -> usize {
    let cr = M3_CHUNK as usize * c.mamba.rank;
    c.mamba.heads * m3_chunks(tmax) as usize * cr * cr
}

/// Workgroup bytes of [`m3_chunk`].
pub fn m3_chunk_shared(c: &OlalaConfig) -> u64 {
    let m = &c.mamba;
    let cr = (M3_CHUNK as usize * m.rank) as u64;
    4 * (cr * m3_pg() as u64 + cr * (m.d_state as u64 + 16) + cr * cr + 4 * M3_CHUNK as u64)
}

fn umin(k: &mut Kernel, a: Word, b: Word) -> Word {
    let l = k.ult(a, b);
    k.select_u(l, a, b)
}

/// Thread 0: `cs[s] = Σ_{u ≤ s} a·dt` from the chunk's first token, `gm[s] = γ`, `dl[s] = δ` for `s < nc`.
fn m3_cs(k: &mut Kernel, tid: Word, sc: crate::spv::Buf, t0: Word, nc: Word, h: Word, hh: u32, cs: crate::spv::Shared, gm: crate::spv::Shared, dl: crate::spv::Shared) {
    let z = k.u(0);
    let first = k.ieq(tid, z);
    k.if_(first, |k| {
        let zf = k.f(0.0);
        let acc = k.var_f32(zf);
        let one = k.u(1);
        k.for_(z, nc, one, |k, s| {
            let hc = k.u(hh);
            let at = k.iadd(t0, s);
            let at = k.imul(at, hc);
            let at = k.iadd(at, h);
            let four = k.u(4);
            let at = k.imul(at, four);
            let a = k.ld(sc, at);
            let one = k.u(1);
            let a1 = k.iadd(at, one);
            let g = k.ld(sc, a1);
            let a2 = k.iadd(a1, one);
            let d = k.ld(sc, a2);
            let v = k.get(acc);
            let v = k.fadd(v, a);
            k.set(acc, v);
            k.sst(cs, s, v);
            k.sst(gm, s, g);
            k.sst(dl, s, d);
        });
    });
}

/// `exp(cs[t] − cs[s])·(γ_s + δ_{s+1}·[s < t])` (shared cs, gm, dl).
fn m3_weight(k: &mut Kernel, t: Word, s: Word, cs: crate::spv::Shared, gm: crate::spv::Shared, dl: crate::spv::Shared) -> Word {
    let ct = k.sld(cs, t);
    let cv = k.sld(cs, s);
    let e = k.fsub(ct, cv);
    let e = k.exp(e);
    let lt = k.ult(s, t);
    let one = k.u(1);
    let s1 = k.iadd(s, one);
    let s1 = k.select_u(lt, s1, s);
    let d = k.sld(dl, s1);
    let zf = k.f(0.0);
    let d = k.select_f(lt, d, zf);
    let g = k.sld(gm, s);
    let g = k.fadd(g, d);
    k.fmul(e, g)
}

/// The weighted Gram of every chunk of an M layer's block (Metal's `m3_gram`), all chunks at once (no state in it):
/// `gw[h][c][a][b] = exp(cs_t − cs_s)·(γ_s + δ_{s+1}·[s < t])·(q_{t,r}·k_{s,r'})` for `a = t·R + r`, `b = s·R + r'`,
/// `s ≤ t < nc` (zero elsewhere), `cs` the chunk's running sum of `a·dt` from its first token, the dot product over the
/// state's columns in order (`fma`). Bindings `params, sc, kb, qb (f32 [T][H][R][N]), gw (f32 [H][⌈tmax/C⌉][CR][CR])`;
/// groups `H·⌈T / C⌉`, a thread per entry, the chunk's k in workgroup memory (rows padded by one value).
pub fn m3_gram(c: &OlalaConfig, tmax: u32, sg: u32) -> Emitted {
    let m = &c.mamba;
    let (hh, nn, rr) = (m.heads as u32, m.d_state as u32, m.rank as u32);
    let cr = M3_CHUNK * rr;
    let th = cr * cr;
    assert!(th <= 1024 && th.is_multiple_of(sg), "m3_gram: {th} threads");
    let nch = m3_chunks(tmax);
    let np = nn + 1;
    let mut k = Kernel::new(th, sg);
    let prm = k.buffer(0, Elem::U32);
    let sc = k.buffer(1, Elem::F32);
    let kb = k.buffer(2, Elem::F32);
    let qb = k.buffer(3, Elem::F32);
    let gw = k.buffer(4, Elem::F32);
    let ks = k.shared(cr * np, true);
    let cs = k.shared(M3_CHUNK, true);
    let gm = k.shared(M3_CHUNK, true);
    let dl = k.shared(M3_CHUNK, true);
    let z = k.u(0);
    let tn = k.ld(prm, z);
    let cc = k.u(M3_CHUNK);
    let cm1 = k.u(M3_CHUNK - 1);
    let tc = k.iadd(tn, cm1);
    let nct = k.udiv(tc, cc);
    let g = k.flat_group();
    let h = k.udiv(g, nct);
    let ch = k.umod(g, nct);
    let hc = k.u(hh);
    let out = uge(&mut k, h, hc);
    k.return_if(out);
    let t0 = k.imul(ch, cc);
    let rest = k.isub(tn, t0);
    let nc = umin(&mut k, rest, cc);
    let tid = k.local_id();
    m3_cs(&mut k, tid, sc, t0, nc, h, hh, cs, gm, dl);
    let rn = k.u(rr * nn);
    let lim = k.imul(nc, rn);
    let step = k.u(th);
    k.for_(tid, lim, step, |k, i| {
        let ncc = k.u(nn);
        let row = k.udiv(i, ncc);
        let n = k.umod(i, ncc);
        let rc = k.u(rr);
        let s = k.udiv(row, rc);
        let r2 = k.umod(row, rc);
        let hc = k.u(hh);
        let at = k.iadd(t0, s);
        let at = k.imul(at, hc);
        let at = k.iadd(at, h);
        let at = k.imul(at, rc);
        let at = k.iadd(at, r2);
        let at = k.imul(at, ncc);
        let at = k.iadd(at, n);
        let v = k.ld(kb, at);
        let npc = k.u(np);
        let d = k.imul(row, npc);
        let d = k.iadd(d, n);
        k.sst(ks, d, v);
    });
    k.barrier();
    let crc = k.u(cr);
    let rc = k.u(rr);
    let a = k.udiv(tid, crc);
    let b = k.umod(tid, crc);
    let t = k.udiv(a, rc);
    let r = k.umod(a, rc);
    let s = k.udiv(b, rc);
    let zf = k.f(0.0);
    let v = k.var_f32(zf);
    let tin = k.ult(t, nc);
    let one = k.u(1);
    let t1 = k.iadd(t, one);
    let sin = k.ult(s, t1);
    let live = k.land(tin, sin);
    k.if_(live, |k| {
        let hc = k.u(hh);
        let ncc = k.u(nn);
        let qa = k.iadd(t0, t);
        let qa = k.imul(qa, hc);
        let qa = k.iadd(qa, h);
        let qa = k.imul(qa, rc);
        let qa = k.iadd(qa, r);
        let qa = k.imul(qa, ncc);
        let npc = k.u(np);
        let ka = k.imul(b, npc);
        let zf = k.f(0.0);
        let dt = k.var_f32(zf);
        let z = k.u(0);
        let one = k.u(1);
        k.for_(z, ncc, one, |k, j| {
            let qi = k.iadd(qa, j);
            let q = k.ld(qb, qi);
            let ki = k.iadd(ka, j);
            let kv = k.sld(ks, ki);
            let d = k.get(dt);
            let d = k.fma(q, kv, d);
            k.set(dt, d);
        });
        let wt = m3_weight(k, t, s, cs, gm, dl);
        let d = k.get(dt);
        let x = k.fmul(wt, d);
        k.set(v, x);
    });
    let nchc = k.u(nch);
    let at = k.imul(h, nchc);
    let at = k.iadd(at, ch);
    let at = k.imul(at, crc);
    let at = k.iadd(at, a);
    let at = k.imul(at, crc);
    let at = k.iadd(at, b);
    let x = k.get(v);
    k.st(gw, at, x);
    done(format!("ol_m3_gram_t{tmax}"), k, 5)
}

/// [`m3_gram`] with the chunk's q and k both in workgroup memory as `uvec4` (k rows padded by one `uvec4` against bank
/// conflicts, q read by a whole subgroup at once) and the dot product unrolled four values per load: the same `fma`s
/// in the same order, same bits.
pub fn m3_gram4(c: &OlalaConfig, tmax: u32, sg: u32) -> Emitted {
    let m = &c.mamba;
    let (hh, nn, rr) = (m.heads as u32, m.d_state as u32, m.rank as u32);
    let cr = M3_CHUNK * rr;
    let th = cr * cr;
    assert!(th <= 1024 && th.is_multiple_of(sg) && nn % 4 == 0, "m3_gram4: {th} threads, N {nn}");
    let nch = m3_chunks(tmax);
    let n4 = nn / 4;
    let kp = n4 + 1;
    let mut k = Kernel::new(th, sg);
    let prm = k.buffer(0, Elem::U32);
    let sc = k.buffer(1, Elem::F32);
    let kb = k.buffer(2, Elem::F32);
    let qb = k.buffer(3, Elem::F32);
    let gw = k.buffer(4, Elem::F32);
    let ks = k.shared_vec4(cr * kp);
    let qs = k.shared_vec4(cr * n4);
    let cs = k.shared(M3_CHUNK, true);
    let gm = k.shared(M3_CHUNK, true);
    let dl = k.shared(M3_CHUNK, true);
    let z = k.u(0);
    let tn = k.ld(prm, z);
    let cc = k.u(M3_CHUNK);
    let cm1 = k.u(M3_CHUNK - 1);
    let tc = k.iadd(tn, cm1);
    let nct = k.udiv(tc, cc);
    let g = k.flat_group();
    let h = k.udiv(g, nct);
    let ch = k.umod(g, nct);
    let hc = k.u(hh);
    let out = uge(&mut k, h, hc);
    k.return_if(out);
    let t0 = k.imul(ch, cc);
    let rest = k.isub(tn, t0);
    let nc = umin(&mut k, rest, cc);
    let tid = k.local_id();
    m3_cs(&mut k, tid, sc, t0, nc, h, hh, cs, gm, dl);
    let rn = k.u(rr * nn);
    let lim = k.imul(nc, rn);
    let step = k.u(th);
    k.for_(tid, lim, step, |k, i| {
        let ncc = k.u(nn);
        let row = k.udiv(i, ncc);
        let n = k.umod(i, ncc);
        let rc = k.u(rr);
        let s = k.udiv(row, rc);
        let r2 = k.umod(row, rc);
        let hc = k.u(hh);
        let at = k.iadd(t0, s);
        let at = k.imul(at, hc);
        let at = k.iadd(at, h);
        let at = k.imul(at, rc);
        let at = k.iadd(at, r2);
        let at = k.imul(at, ncc);
        let at = k.iadd(at, n);
        let kv = k.ld(kb, at);
        let qv = k.ld(qb, at);
        let four = k.u(4);
        let n4c = k.udiv(n, four);
        let nc4 = k.umod(n, four);
        let kpc = k.u(kp);
        let d = k.imul(row, kpc);
        let d = k.iadd(d, n4c);
        let kvb = k.f_to_bits(kv);
        k.sst_comp(ks, d, nc4, kvb);
        let n4u = k.u(n4);
        let d = k.imul(row, n4u);
        let d = k.iadd(d, n4c);
        let qvb = k.f_to_bits(qv);
        k.sst_comp(qs, d, nc4, qvb);
    });
    k.barrier();
    let crc = k.u(cr);
    let rc = k.u(rr);
    let a = k.udiv(tid, crc);
    let b = k.umod(tid, crc);
    let t = k.udiv(a, rc);
    let s = k.udiv(b, rc);
    let zf = k.f(0.0);
    let v = k.var_f32(zf);
    let tin = k.ult(t, nc);
    let one = k.u(1);
    let t1 = k.iadd(t, one);
    let sin = k.ult(s, t1);
    let live = k.land(tin, sin);
    k.if_(live, |k| {
        let n4u = k.u(n4);
        let qa = k.imul(a, n4u);
        let kpc = k.u(kp);
        let ka = k.imul(b, kpc);
        let mut d = k.f(0.0);
        for jq in 0..n4 {
            let o = k.u(jq);
            let qi = k.iadd(qa, o);
            let q4v = k.sld(qs, qi);
            let ki = k.iadd(ka, o);
            let k4v = k.sld(ks, ki);
            for cpt in 0..4 {
                let qw = k.comp(q4v, cpt);
                let q = k.bits_to_f(qw);
                let kw = k.comp(k4v, cpt);
                let kv = k.bits_to_f(kw);
                d = k.fma(q, kv, d);
            }
        }
        let wt = m3_weight(k, t, s, cs, gm, dl);
        let x = k.fmul(wt, d);
        k.set(v, x);
    });
    let nchc = k.u(nch);
    let at = k.imul(h, nchc);
    let at = k.iadd(at, ch);
    let at = k.imul(at, crc);
    let at = k.iadd(at, a);
    let at = k.imul(at, crc);
    let at = k.iadd(at, b);
    let x = k.get(v);
    k.st(gw, at, x);
    done(format!("ol_m3_gram4_t{tmax}"), k, 5)
}

/// The Mamba-3 MIMO recurrence of an M layer over the T rows of a block by chunks of [`M3_CHUNK`] tokens (Metal's
/// `m3_chunk`): per chunk, the previous row's trapezoid term folded into the state (`S += δ_{t0}·Σ_r k'_r ⊗ v'_r`), then
/// `o_{t,r} = e^{cs_t}·S·q_{t,r} + Σ_{b ≤ (t+1)R} gw[t·R + r][b]·v_b + D·v_{t,r}`, gate, `y = bf16(Σ_r mimo_o_r·o_r)`,
/// and `S ← e^{cs_last}·S + Σ_b w_b·v_b ⊗ k_b`. A thread per (column p, rank quarter q of the state's columns n), its
/// N/4 values of S in registers; the quarters of one p are four consecutive lanes (`sg_fadd_clustered(·, 4)`). k' and x'
/// are read, never written: [`m3_carry`] writes them after, as after [`m3_rec`]. Bindings `params, proj, sc, kb, qb,
/// mimo_x, mimo_z, mimo_o, D, S, k', x', y (bf16 [T][H·P]), gw` ([`m3_gram`]); groups `H·P / M3_PG`.
pub fn m3_chunk(c: &OlalaConfig, tmax: u32, sg: u32) -> Emitted {
    m3_chunk_seg(c, tmax, sg, 0, 0)
}

/// [`m3_chunk`] by segments of `seg` rows (a multiple of [`M3_CHUNK`]), all segments side by side (groups
/// `⌈tmax/seg⌉ · H·P / pg`, segment = group / (H·P / pg)). `mode` 1 (phase 1): the segment's own state from zero (no outputs),
/// written to `L[seg]` (binding 14, f32 `[seg][H][P][N]`), and its decay `Π_chunks e^{cs_last}` to `Pd[seg][h]` (binding 15);
/// [`m3_seg_carry`] then turns `L[seg]` into the segment's incoming state; `mode` 3 (phase 3): the segment from `L[seg]`
/// with its outputs, the last segment writing S. `mode` 0: [`m3_chunk`] itself (one segment, 14 bindings).
pub fn m3_chunk_seg(c: &OlalaConfig, tmax: u32, sg: u32, mode: u32, seg: u32) -> Emitted {
    assert!(mode == 0 || (seg.is_multiple_of(M3_CHUNK) && seg > 0), "m3_chunk_seg: segment of {seg} rows");
    let m = &c.mamba;
    let (hh, pp, nn, rr, w, ldp) = (m.heads as u32, m.head_dim as u32, m.d_state as u32, m.rank as u32, m.per_head() as u32, m_proj_width(c) as u32);
    assert_eq!(rr, 4, "m3_chunk: a rank per quarter of the threads (R = 4)");
    assert!(nn.is_multiple_of(16) && pp.is_multiple_of(m3_pg()) && sg.is_multiple_of(4), "m3_chunk: N = {nn}, P = {pp}, sg = {sg}");
    let (pg, cc, cr) = (m3_pg(), M3_CHUNK, M3_CHUNK * rr);
    let th = pg * 4;
    let nq = nn / 4;
    let nch = m3_chunks(tmax);
    let mut k = Kernel::new(th, sg);
    let prm = k.buffer(0, Elem::U32);
    let proj = k.buffer(1, Elem::U16);
    let sc = k.buffer(2, Elem::F32);
    let kb = k.buffer(3, Elem::F32);
    let qb = k.buffer(4, Elem::F32);
    let mxb = k.buffer(5, Elem::F32);
    let mzb = k.buffer(6, Elem::F32);
    let mob = k.buffer(7, Elem::F32);
    let db = k.buffer(8, Elem::F32);
    let sb = k.buffer(9, Elem::F32);
    let kst = k.buffer(10, Elem::F32);
    let xst = k.buffer(11, Elem::F32);
    let y = k.buffer(12, Elem::U16);
    let gwb = k.buffer(13, Elem::F32);
    // measurement only (wrong results): HERBERT_VK_OLALA_M3_DBG bits 1 = no output loop, 2 = no state update, 4 = no fold,
    // 8 = no staging of v/q/k/Gram, 16 = no m3_cs
    let dbg: u32 = std::env::var("HERBERT_VK_OLALA_M3_DBG").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    // HERBERT_VK_OLALA_M3_GU=1: the Gram-weighted sum of the outputs unrolled over the chunk's columns (same bits).
    let gu = std::env::var("HERBERT_VK_OLALA_M3_GU").is_ok_and(|v| v == "1");
    let segb = (mode != 0).then(|| (k.buffer(14, Elem::F32), k.buffer(15, Elem::F32)));
    let vs = k.shared(cr * pg, true);
    // q or k of the chunk, f32 read as `uvec4`: row `b` (= s·R + r), quarter q's j-th value at float `b·4·(NQ + 4) + q·(NQ +
    // 4) + j` (four floats a load; the quarters 4 banks apart: no conflict)
    let qs = nq + 4;
    let qk = k.shared_vec4(cr * qs);
    let gs = k.shared(cr * cr, true);
    let cs = k.shared(cc, true);
    let gm = k.shared(cc, true);
    let dl = k.shared(cc, true);
    let wl = k.shared(cc, true);
    let g = k.flat_group();
    let z = k.u(0);
    let tn = k.ld(prm, z);
    let hpg = k.u(hh * (pp / pg));
    let sidx = if mode == 0 { z } else { k.udiv(g, hpg) };
    let g = if mode == 0 { g } else { k.umod(g, hpg) };
    let segc = k.u(seg);
    let tstart = k.imul(sidx, segc);
    if mode != 0 {
        let past = uge(&mut k, tstart, tn);
        k.return_if(past);
    }
    let tend = if mode == 0 {
        tn
    } else {
        let e = k.iadd(tstart, segc);
        umin(&mut k, e, tn)
    };
    let npg = k.u(pp / pg);
    let h = k.udiv(g, npg);
    let pb = k.umod(g, npg);
    let sgid = k.subgroup_id();
    let sgc = k.u(sg);
    let tid = k.imul(sgid, sgc);
    let lane = k.lane();
    let tid = k.iadd(tid, lane);
    let two = k.u(2);
    let pl = k.shr(tid, two);
    let three = k.u(3);
    let q4 = k.and(tid, three);
    let pgc = k.u(pg);
    let pcol0 = k.imul(pb, pgc);
    let p = k.iadd(pcol0, pl);
    let pc = k.u(pp);
    let nc_ = k.u(nn);
    let rc = k.u(rr);
    let hc = k.u(hh);
    let nqc = k.u(nq);
    let n0 = k.imul(q4, nqc);
    let hp = k.imul(h, pc);
    let hp = k.iadd(hp, p);
    let sbase = k.imul(hp, nc_);
    let sbase = k.iadd(sbase, n0);
    let lbase = match segb {
        Some(_) => {
            let st = k.u(hh * pp * nn);
            let o = k.imul(sidx, st);
            k.iadd(o, sbase)
        }
        None => sbase,
    };
    let s: Vec<Var> = (0..nq)
        .map(|j| match (mode, segb) {
            (1, _) => {
                let zf = k.f(0.0);
                k.var_f32(zf)
            }
            (3, Some((lb, _))) => {
                let o = k.u(j);
                let at = k.iadd(lbase, o);
                let v = k.ld(lb, at);
                k.var_f32(v)
            }
            _ => {
                let o = k.u(j);
                let at = k.iadd(sbase, o);
                let v = k.ld(sb, at);
                k.var_f32(v)
            }
        })
        .collect();
    let onef = k.f(1.0);
    let pr = k.var_f32(onef);
    let mut mx = Vec::new();
    for r in 0..rr {
        let rcc = k.u(r);
        let at = k.imul(h, rc);
        let at = k.iadd(at, rcc);
        let at = k.imul(at, pc);
        let at = k.iadd(at, p);
        mx.push(k.ld(mxb, at));
    }
    let hq = k.imul(h, rc);
    let hq = k.iadd(hq, q4);
    let hq = k.imul(hq, pc);
    let hq = k.iadd(hq, p);
    let mz = k.ld(mzb, hq);
    let mo = k.ld(mob, hq);
    let dh = k.ld(db, h);
    let ldc = k.u(ldp);
    let wc = k.u(w);
    let hw = k.imul(h, wc);
    let thc = k.u(th);
    let ccc = k.u(cc);
    // fold: S[j] += (δ·(x'·mx_r))·k'_r[n0 + j], r in order; `kat(k, r)` the index of k'_r[n0] in `buf`
    let fold = |k: &mut Kernel, buf: crate::spv::Buf, kat: &dyn Fn(&mut Kernel, u32) -> Word, xp: Word, d0: Word| {
        for r in 0..rr {
            let xm = k.fmul(xp, mx[r as usize]);
            let dv = k.fmul(d0, xm);
            let base = kat(k, r);
            for j in 0..nq {
                let o = k.u(j);
                let at = k.iadd(base, o);
                let kv = k.ld(buf, at);
                let sv = k.get(s[j as usize]);
                let sv = k.fma(dv, kv, sv);
                k.set(s[j as usize], sv);
            }
        }
    };
    // the chunk's rows of `src` ([T][H][R][N]) into `qk`, n at `(n % NQ)·4 + n / NQ` of its row (a quarter's j-th value
    // at 4j + q: no bank conflict)
    let stage = |k: &mut Kernel, src: crate::spv::Buf, t0: Word, nc: Word| {
        let rn = k.u(rr * nn);
        let lim = k.imul(nc, rn);
        k.for_(tid, lim, thc, |k, i| {
            let ncc = k.u(nn);
            let row = k.udiv(i, ncc);
            let n = k.umod(i, ncc);
            let rc = k.u(rr);
            let s_ = k.udiv(row, rc);
            let r2 = k.umod(row, rc);
            let hc = k.u(hh);
            let at = k.iadd(t0, s_);
            let at = k.imul(at, hc);
            let at = k.iadd(at, h);
            let at = k.imul(at, rc);
            let at = k.iadd(at, r2);
            let at = k.imul(at, ncc);
            let at = k.iadd(at, n);
            let v = k.ld(src, at);
            let nqc = k.u(nq);
            let lo = k.umod(n, nqc);
            let hi = k.udiv(n, nqc);
            let qsc = k.u(qs);
            let d = k.imul(hi, qsc);
            let d = k.iadd(d, lo);
            let rsz = k.u(4 * qs);
            let rb_ = k.imul(row, rsz);
            let d = k.iadd(d, rb_);
            let two = k.u(2);
            let d4 = k.shr(d, two);
            let three = k.u(3);
            let dc = k.and(d, three);
            let vb = k.f_to_bits(v);
            k.sst_comp(qk, d4, dc, vb);
        });
    };
    k.for_(tstart, tend, ccc, |k, t0| {
        let rest = k.isub(tend, t0);
        let nc = umin(k, rest, ccc);
        if dbg & 16 == 0 {
            m3_cs(k, tid, sc, t0, nc, h, hh, cs, gm, dl);
        }
        let at = k.imul(t0, hc);
        let at = k.iadd(at, h);
        let four = k.u(4);
        let at = k.imul(at, four);
        let two = k.u(2);
        let at = k.iadd(at, two);
        let d0 = k.ld(sc, at);
        let first = k.ieq(t0, z);
        if dbg & 4 == 0 { k.if_else(
            first,
            |k| {
                let xp = k.ld(xst, hp);
                let kat = |k: &mut Kernel, r: u32| {
                    let rcc = k.u(r);
                    let at = k.imul(h, rc);
                    let at = k.iadd(at, rcc);
                    let at = k.imul(at, nc_);
                    k.iadd(at, n0)
                };
                fold(k, kst, &kat, xp, d0);
            },
            |k| {
                let one = k.u(1);
                let tp = k.isub(t0, one);
                let row = k.imul(tp, ldc);
                let row = k.iadd(row, hw);
                let xa = k.iadd(row, pc);
                let xa = k.iadd(xa, p);
                let xp = k.ld(proj, xa);
                let xp = bf(k, xp);
                let kat = |k: &mut Kernel, r: u32| {
                    let rcc = k.u(r);
                    let at = k.imul(tp, hc);
                    let at = k.iadd(at, h);
                    let at = k.imul(at, rc);
                    let at = k.iadd(at, rcc);
                    let at = k.imul(at, nc_);
                    k.iadd(at, n0)
                };
                fold(k, kb, &kat, xp, d0);
            },
        ); }
        // v_b = x_s·mx_r for b = s·R + r, the group's columns
        let rp = k.u(rr * pg);
        let lim = k.imul(nc, rp);
        let lim = if dbg & 8 != 0 { z } else { lim };
        k.for_(tid, lim, thc, |k, i| {
            let rpc = k.u(rr * pg);
            let s_ = k.udiv(i, rpc);
            let pgc = k.u(pg);
            let r = k.udiv(i, pgc);
            let rc = k.u(rr);
            let r = k.umod(r, rc);
            let q = k.umod(i, pgc);
            let col = k.iadd(pcol0, q);
            let row = k.iadd(t0, s_);
            let row = k.imul(row, ldc);
            let row = k.iadd(row, hw);
            let xa = k.iadd(row, pc);
            let xa = k.iadd(xa, col);
            let xv = k.ld(proj, xa);
            let xv = bf(k, xv);
            let ma = k.imul(h, rc);
            let ma = k.iadd(ma, r);
            let ma = k.imul(ma, pc);
            let ma = k.iadd(ma, col);
            let mv = k.ld(mxb, ma);
            let v = k.fmul(xv, mv);
            k.sst(vs, i, v);
        });
        if mode != 1 && dbg & 8 == 0 {
            stage(k, qb, t0, nc);
        }
        let crr = k.u(cr * cr);
        let nchc = k.u(nch);
        let gb = k.imul(h, nchc);
        let ch = k.udiv(t0, ccc);
        let gb = k.iadd(gb, ch);
        let gb = k.imul(gb, crr);
        if mode != 1 {
            k.for_(tid, crr, thc, |k, i| {
                let at = k.iadd(gb, i);
                let v = k.ld(gwb, at);
                k.sst(gs, i, v);
            });
        }
        k.barrier();
        let one = k.u(1);
        let last = k.isub(nc, one);
        let lw = k.ult(tid, nc);
        k.if_(lw, |k| {
            let v = m3_weight(k, last, tid, cs, gm, dl);
            k.sst(wl, tid, v);
        });
        k.barrier();
        let nout = if mode == 1 || dbg & 1 != 0 { z } else { nc };
        k.for_(z, nout, one, |k, t| {
            let zf = k.f(0.0);
            let ct = k.sld(cs, t);
            let et = k.exp(ct);
            let mut os = zf;
            for r in 0..rr {
                let mut part = zf;
                let rcc = k.u(r);
                let qrow = k.imul(t, rc);
                let qrow = k.iadd(qrow, rcc);
                let qsr = k.u(qs);
                let qrow = k.imul(qrow, qsr);
                let qq = k.u(qs / 4);
                let qo = k.imul(q4, qq);
                let qrow = k.iadd(qrow, qo);
                for jj in 0..nq / 4 {
                    let o = k.u(jj);
                    let at = k.iadd(qrow, o);
                    let q4v = k.sld(qk, at);
                    for c in 0..4u32 {
                        let qb_ = k.comp(q4v, c);
                        let qv = k.bits_to_f(qb_);
                        let sv = k.get(s[(4 * jj + c) as usize]);
                        part = k.fma(sv, qv, part);
                    }
                }
                let part = k.sg_fadd_clustered(part, 4);
                let v = k.fmul(et, part);
                let me = k.ieq(q4, rcc);
                os = k.select_f(me, v, os);
            }
            let a = k.imul(t, rc);
            let a = k.iadd(a, q4);
            let crc = k.u(cr);
            let arow = k.imul(a, crc);
            let acc = k.var_f32(zf);
            let t1 = k.iadd(t, one);
            let nb = k.imul(t1, rc);
            if gu {
                // Unrolled at emission over the chunk's CR columns, the ones past (t+1)·R kept out by a select: the
                // loads of every b can issue before the chain of fma, the same fma in the same order.
                for bi in 0..cr {
                    let bc = k.u(bi);
                    let gi = k.iadd(arow, bc);
                    let gv = k.sld(gs, gi);
                    let vi = k.u(bi * pg);
                    let vi = k.iadd(vi, pl);
                    let vv = k.sld(vs, vi);
                    let x0 = k.get(acc);
                    let x1 = k.fma(gv, vv, x0);
                    let live = k.ult(bc, nb);
                    let x = k.select_f(live, x1, x0);
                    k.set(acc, x);
                }
            } else {
                k.for_(z, nb, one, |k, b| {
                    let gi = k.iadd(arow, b);
                    let gv = k.sld(gs, gi);
                    let pgc = k.u(pg);
                    let vi = k.imul(b, pgc);
                    let vi = k.iadd(vi, pl);
                    let vv = k.sld(vs, vi);
                    let x = k.get(acc);
                    let x = k.fma(gv, vv, x);
                    k.set(acc, x);
                });
            }
            let pgc = k.u(pg);
            let va = k.imul(a, pgc);
            let va = k.iadd(va, pl);
            let vv = k.sld(vs, va);
            let ac = k.get(acc);
            let ot = k.fadd(os, ac);
            let dv = k.fmul(dh, vv);
            let ot = k.fadd(ot, dv);
            let row = k.iadd(t0, t);
            let za = k.imul(row, ldc);
            let za = k.iadd(za, hw);
            let za = k.iadd(za, p);
            let zv = k.ld(proj, za);
            let zv = bf(k, zv);
            let gz = k.fmul(zv, mz);
            let gz = silu(k, gz);
            let ot = k.fmul(ot, gz);
            let yv = k.fmul(mo, ot);
            let yv = k.sg_fadd_clustered(yv, 4);
            let q0 = k.ieq(q4, z);
            k.if_(q0, |k| {
                let wd = k.u(hh * pp);
                let at = k.imul(row, wd);
                let at = k.iadd(at, hp);
                let hb = rb(k, yv);
                k.st(y, at, hb);
            });
        });
        k.barrier();
        if dbg & 8 == 0 {
            stage(k, kb, t0, nc);
        }
        k.barrier();
        let cl = k.sld(cs, last);
        let el = k.exp(cl);
        let pv = k.get(pr);
        let pv = k.fmul(pv, el);
        k.set(pr, pv);
        for j in 0..nq as usize {
            let v = k.get(s[j]);
            let v = k.fmul(v, el);
            k.set(s[j], v);
        }
        let nb = k.imul(nc, rc);
        let nb = if dbg & 2 != 0 { z } else { nb };
        k.for_(z, nb, one, |k, b| {
            let rc = k.u(rr);
            let sidx = k.udiv(b, rc);
            let wv = k.sld(wl, sidx);
            let pgc = k.u(pg);
            let vi = k.imul(b, pgc);
            let vi = k.iadd(vi, pl);
            let vv = k.sld(vs, vi);
            let cf = k.fmul(wv, vv);
            let qsr = k.u(qs);
            let kr = k.imul(b, qsr);
            let qq = k.u(qs / 4);
            let qo = k.imul(q4, qq);
            let kr = k.iadd(kr, qo);
            for jj in 0..nq / 4 {
                let o = k.u(jj);
                let at = k.iadd(kr, o);
                let k4v = k.sld(qk, at);
                for c in 0..4u32 {
                    let kb_ = k.comp(k4v, c);
                    let kv = k.bits_to_f(kb_);
                    let j = (4 * jj + c) as usize;
                    let sv = k.get(s[j]);
                    let sv = k.fma(cf, kv, sv);
                    k.set(s[j], sv);
                }
            }
        });
        k.barrier();
    });
    let store = |k: &mut Kernel, buf: crate::spv::Buf, base: Word| {
        for j in 0..nq {
            let v = k.get(s[j as usize]);
            let o = k.u(j);
            let at = k.iadd(base, o);
            k.st(buf, at, v);
        }
    };
    match (mode, segb) {
        (1, Some((lb, pdb))) => {
            store(&mut k, lb, lbase);
            let t0 = k.ieq(tid, z);
            let p0 = k.ieq(pb, z);
            let both = k.land(t0, p0);
            k.if_(both, |k| {
                let hcc = k.u(hh);
                let at = k.imul(sidx, hcc);
                let at = k.iadd(at, h);
                let v = k.get(pr);
                k.st(pdb, at, v);
            });
        }
        (3, _) => {
            let lastseg = k.ieq(tend, tn);
            k.if_(lastseg, |k| store(k, sb, sbase));
        }
        _ => store(&mut k, sb, sbase),
    }
    let _ = pr;
    if mode == 0 {
        done(format!("ol_m3_chunk_t{tmax}_pg{pg}"), k, 14)
    } else {
        done(format!("ol_m3_chunk_t{tmax}_pg{pg}_m{mode}s{seg}"), k, 16)
    }
}

/// Segments of [`m3_chunk_seg`]: per state value (h, p, n), in segment order, `L[s] ← S_in(s)` and
/// `S_in(s+1) = Pd[s][h]·S_in(s) + L[s]` from `S_in(0) = S`. Bindings `params, S, L, Pd`; groups `⌈H·P·N / 256⌉`.
pub fn m3_seg_carry(c: &OlalaConfig, seg: u32, sg: u32) -> Emitted {
    let m = &c.mamba;
    let (hh, pp, nn) = (m.heads as u32, m.head_dim as u32, m.d_state as u32);
    let mut k = Kernel::new(256, sg);
    let prm = k.buffer(0, Elem::U32);
    let sb = k.buffer(1, Elem::F32);
    let lb = k.buffer(2, Elem::F32);
    let pdb = k.buffer(3, Elem::F32);
    let g = k.flat_group();
    let c256 = k.u(256);
    let i = k.imul(g, c256);
    let lid = k.local_id();
    let i = k.iadd(i, lid);
    let tot = k.u(hh * pp * nn);
    let out = uge(&mut k, i, tot);
    k.return_if(out);
    let z = k.u(0);
    let tn = k.ld(prm, z);
    let segc = k.u(seg);
    let nseg = k.iadd(tn, segc);
    let one = k.u(1);
    let nseg = k.isub(nseg, one);
    let nseg = k.udiv(nseg, segc);
    let pn = k.u(pp * nn);
    let h = k.udiv(i, pn);
    let v0 = k.ld(sb, i);
    let cur = k.var_f32(v0);
    k.for_(z, nseg, one, |k, sx| {
        let at = k.imul(sx, tot);
        let at = k.iadd(at, i);
        let l = k.ld(lb, at);
        let cv = k.get(cur);
        k.st(lb, at, cv);
        let hcc = k.u(hh);
        let pa = k.imul(sx, hcc);
        let pa = k.iadd(pa, h);
        let pd = k.ld(pdb, pa);
        let nv = k.fma(pd, cv, l);
        k.set(cur, nv);
    });
    done(format!("ol_m3_seg_carry_s{seg}"), k, 4)
}

/// The raw k and v of each row of a V layer: `k[g] = bf16(bf16(Σ_r Ak[g][r]·Bk[r]) / rank)`, v alike. Bindings `params,
/// vproj (bf16 [T][LDV]), raw (bf16 [T + 1][2][KV][HD], row 0 the carry, row t + 1 written)`; groups T.
pub fn tpa_raw(c: &OlalaConfig, sg: u32) -> Emitted {
    let a = &c.attn;
    let vl = v_layout(c);
    let (hd, kvh, tr) = (a.head_dim as u32, a.kv_heads as u32, a.rank as u32);
    let mut k = Kernel::new(hd.next_multiple_of(sg), sg);
    let prm = k.buffer(0, Elem::U32);
    let vp = k.buffer(1, Elem::U16);
    let raw = k.buffer(2, Elem::U16);
    let t = k.flat_group();
    let z = k.u(0);
    let tn = k.ld(prm, z);
    let out = uge(&mut k, t, tn);
    k.return_if(out);
    let d = k.local_id();
    let hdc = k.u(hd);
    let inr = k.ult(d, hdc);
    k.if_(inr, |k| {
        let ldv = k.u(vl.width as u32);
        let row = k.imul(t, ldv);
        let one = k.u(1);
        let t1 = k.iadd(t, one);
        let ob = k.u(2 * kvh * hd);
        let ob = k.imul(t1, ob);
        for g in 0..kvh {
            for (which, (oa, obb)) in [(vl.ak, vl.bk), (vl.av, vl.bv)].into_iter().enumerate() {
                let mut s = k.f(0.0);
                for r in 0..tr {
                    let ia = k.u((oa as u32) + g * tr + r);
                    let ia = k.iadd(row, ia);
                    let av = k.ld(vp, ia);
                    let av = bf(k, av);
                    let ib = k.u(obb as u32 + r * hd);
                    let ib = k.iadd(row, ib);
                    let ib = k.iadd(ib, d);
                    let bv = k.ld(vp, ib);
                    let bv = bf(k, bv);
                    s = k.fma(av, bv, s);
                }
                let s = r16(k, s);
                let rf = k.f(tr as f32);
                let s = k.fdiv(s, rf);
                let s = rb(k, s);
                let o = k.u((which as u32 * kvh + g) * hd);
                let at = k.iadd(ob, o);
                let at = k.iadd(at, d);
                k.st(raw, at, s);
            }
        }
    });
    done("ol_tpa_raw", k, 3)
}

/// The token shift, the norms and the cache of a V layer, per row t at position `pos = params[1] + t` (as the Metal port's
/// `tpa_kq`): `α = bf16(sigmoid(shift))` (0 at position 0), `k̃ = α·k_prev + (1 − α)·k` in bf16 steps, `k̃` normed per head,
/// `k̃` and `ṽ` into the cache at `pos`; q normed per head, then `bf16(q·(scaler[h]·ln(min(pos + 1, window))))`. Bindings
/// `params, vproj, raw, q_norm w, k_norm w, scaler (f32 [QH]), kcache (bf16 [CAP][KV][HD]), vcache, q (bf16 [T][QH][HD])`;
/// groups T.
pub fn tpa_kq(c: &OlalaConfig, sg: u32) -> Emitted {
    let a = &c.attn;
    let vl = v_layout(c);
    let (hd, kvh, qh) = (a.head_dim as u32, a.kv_heads as u32, a.q_heads as u32);
    let mut k = Kernel::new(hd.next_multiple_of(sg), sg);
    let prm = k.buffer(0, Elem::U32);
    let vp = k.buffer(1, Elem::U16);
    let raw = k.buffer(2, Elem::U16);
    let qnw = k.buffer(3, Elem::U16);
    let knw = k.buffer(4, Elem::U16);
    let scl = k.buffer(5, Elem::F32);
    let kc = k.buffer(6, Elem::U16);
    let vc = k.buffer(7, Elem::U16);
    let qo = k.buffer(8, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let t = k.flat_group();
    let z = k.u(0);
    let tn = k.ld(prm, z);
    let out = uge(&mut k, t, tn);
    k.return_if(out);
    let d = k.local_id();
    let hdc = k.u(hd);
    let inr = k.ult(d, hdc);
    let ds = k.select_u(inr, d, z);
    let one_u = k.u(1);
    let p0 = k.ld(prm, one_u);
    let pos = k.iadd(p0, t);
    let at0 = k.ieq(pos, z);
    let ldv = k.u(vl.width as u32);
    let row = k.imul(t, ldv);
    let rw = k.u(2 * kvh * hd);
    let prev = k.imul(t, rw);
    let cur = k.iadd(prev, rw);
    let onef = k.f(1.0);
    let zf = k.f(0.0);
    let wk = k.ld(knw, ds);
    let wk = bf(&mut k, wk);
    let wk = k.fadd(onef, wk);
    let wk = r16(&mut k, wk);
    let wq = k.ld(qnw, ds);
    let wq = bf(&mut k, wq);
    let wq = k.fadd(onef, wq);
    let wq = r16(&mut k, wq);
    let inv = k.f(1.0 / hd as f32);
    let eps = k.f(c.eps);
    for g in 0..kvh {
        let mut kv = [zf; 2];
        for (which, off) in [vl.shk, vl.shv].into_iter().enumerate() {
            let o = k.u(off as u32 + g);
            let at = k.iadd(row, o);
            let s = k.ld(vp, at);
            let s = bf(&mut k, s);
            let al = k.sigmoid(s);
            let al = r16(&mut k, al);
            let al = k.select_f(at0, zf, al);
            let o = k.u((which as u32 * kvh + g) * hd);
            let pa = k.iadd(prev, o);
            let pa = k.iadd(pa, ds);
            let pv = k.ld(raw, pa);
            let pv = bf(&mut k, pv);
            let ca = k.iadd(cur, o);
            let ca = k.iadd(ca, ds);
            let cv = k.ld(raw, ca);
            let cv = bf(&mut k, cv);
            let a1 = k.fmul(al, pv);
            let a1 = r16(&mut k, a1);
            let om = k.fsub(onef, al);
            let om = r16(&mut k, om);
            let a2 = k.fmul(om, cv);
            let a2 = r16(&mut k, a2);
            let s = k.fadd(a1, a2);
            let s = r16(&mut k, s);
            kv[which] = k.select_f(inr, s, zf);
        }
        let sq = k.fmul(kv[0], kv[0]);
        let ss = k.wg_reduce(sq, scratch, false);
        let mean = k.fmul(ss, inv);
        let me = k.fadd(mean, eps);
        let rs = k.rsqrt(me);
        let kn = k.fmul(kv[0], rs);
        let kn = r16(&mut k, kn);
        let kn = k.fmul(kn, wk);
        let kn = rb(&mut k, kn);
        let vb = rb(&mut k, kv[1]);
        k.if_(inr, |k| {
            let kvc = k.u(kvh);
            let at = k.imul(pos, kvc);
            let gc = k.u(g);
            let at = k.iadd(at, gc);
            let at = k.imul(at, hdc);
            let at = k.iadd(at, d);
            k.st(kc, at, kn);
            k.st(vc, at, vb);
        });
    }
    let win = k.u(a.window as u32);
    let p1 = k.iadd(pos, one_u);
    let lt = k.ult(p1, win);
    let pm = k.select_u(lt, p1, win);
    let pf = k.u2f(pm);
    let lf = k.log(pf);
    for hq in 0..qh {
        let o = k.u(vl.q as u32 + hq * hd);
        let at = k.iadd(row, o);
        let at = k.iadd(at, ds);
        let q = k.ld(vp, at);
        let q = bf(&mut k, q);
        let q = k.select_f(inr, q, zf);
        let sq = k.fmul(q, q);
        let ss = k.wg_reduce(sq, scratch, false);
        let mean = k.fmul(ss, inv);
        let me = k.fadd(mean, eps);
        let rs = k.rsqrt(me);
        let qn = k.fmul(q, rs);
        let qn = r16(&mut k, qn);
        let qn = k.fmul(qn, wq);
        let qn = r16(&mut k, qn);
        let hqc = k.u(hq);
        let sv = k.ld(scl, hqc);
        let f = k.fmul(sv, lf);
        let qv = k.fmul(qn, f);
        let qv = rb(&mut k, qv);
        k.if_(inr, |k| {
            let qhc = k.u(qh);
            let at = k.imul(t, qhc);
            let at = k.iadd(at, hqc);
            let at = k.imul(at, hdc);
            let at = k.iadd(at, d);
            k.st(qo, at, qv);
        });
    }
    done("ol_tpa_kq", k, 9)
}

/// Shared floats of [`tpa_attn`] for a cache of `cap` positions.
pub fn tpa_attn_floats(cap: u32, hd: u32) -> u32 {
    cap + hd + 256 + 16
}

/// The attention of a V layer: a workgroup of 256 per (row t, query head), keys `0 ≤ j ≤ pos` (`pos = params[1] + t`,
/// `cap ≤ window`): `s = cap_s·tanh((q·k̃_j)·scale / cap_s)` into workgroup memory, `p = e^{s − max}`, `o = bf16(Σ_j p_j·ṽ_j
/// / Σ p)` (f32). Query head i reads KV head `i / GRP`. Bindings `params, q, kcache, vcache, o (bf16 [T][QH][HD])`; groups
/// `T · QH`.
pub fn tpa_attn(c: &OlalaConfig, cap: u32, sg: u32) -> Emitted {
    let a = &c.attn;
    let (hd, kvh, qh, grp) = (a.head_dim as u32, a.kv_heads as u32, a.q_heads as u32, a.group() as u32);
    assert!(256 % hd == 0 && hd % 2 == 0, "tpa_attn: head_dim {hd}");
    assert!(cap as usize <= a.window, "tpa_attn: a cache of {cap} past the window {}", a.window);
    let slices = 256 / hd;
    let mut k = Kernel::new(256, sg);
    let prm = k.buffer(0, Elem::U32);
    let qb = k.buffer(1, Elem::U16);
    let kc = k.buffer(2, Elem::U32);
    let vc = k.buffer(3, Elem::U16);
    let ob = k.buffer(4, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let ss = k.shared(cap, true);
    let qs = k.shared(hd, true);
    let part = k.shared(256, true);
    let g = k.flat_group();
    let qhc = k.u(qh);
    let hq = k.umod(g, qhc);
    let t = k.udiv(g, qhc);
    let z = k.u(0);
    let tn = k.ld(prm, z);
    let out = uge(&mut k, t, tn);
    k.return_if(out);
    let one = k.u(1);
    let p0 = k.ld(prm, one);
    let pos = k.iadd(p0, t);
    let np = k.iadd(pos, one);
    let grc = k.u(grp);
    let kvi = k.udiv(hq, grc);
    let lid = k.local_id();
    let hdc = k.u(hd);
    let qbase = k.imul(t, qhc);
    let qbase = k.iadd(qbase, hq);
    let qbase = k.imul(qbase, hdc);
    let lq = k.ult(lid, hdc);
    k.if_(lq, |k| {
        let at = k.iadd(qbase, lid);
        let v = k.ld(qb, at);
        let v = bf(k, v);
        k.sst(qs, lid, v);
    });
    k.barrier();
    let step = k.u(256);
    let ninf = k.f(f32::NEG_INFINITY);
    let mx = k.var_f32(ninf);
    let kvc = k.u(kvh);
    let scale = k.f(a.scale());
    let capf = k.f(a.softcap);
    let icap = k.f(1.0 / a.softcap);
    k.for_(lid, np, step, |k, j| {
        let at = k.imul(j, kvc);
        let at = k.iadd(at, kvi);
        let hw = k.u(hd / 2);
        let at = k.imul(at, hw);
        let mut s = k.f(0.0);
        for i in 0..hd / 2 {
            let o = k.u(i);
            let a = k.iadd(at, o);
            let w = k.ld(kc, a);
            let lo = bf(k, w);
            let hi = bf_hi(k, w);
            let i0 = k.u(2 * i);
            let q0 = k.sld(qs, i0);
            let i1 = k.u(2 * i + 1);
            let q1 = k.sld(qs, i1);
            s = k.fma(q0, lo, s);
            s = k.fma(q1, hi, s);
        }
        let s = k.fmul(s, scale);
        let u = k.fmul(s, icap);
        let u = tanh(k, u);
        let s = k.fmul(capf, u);
        k.sst(ss, j, s);
        let m = k.get(mx);
        let m = k.fmax(m, s);
        k.set(mx, m);
    });
    let m = k.get(mx);
    let m = k.wg_reduce(m, scratch, true);
    let sm = vars(&mut k, 1)[0];
    k.for_(lid, np, step, |k, j| {
        let s = k.sld(ss, j);
        let d = k.fsub(s, m);
        let e = k.exp(d);
        k.sst(ss, j, e);
        add_to(k, sm, e);
    });
    let l = k.get(sm);
    let l = k.wg_reduce(l, scratch, false);
    let d = k.umod(lid, hdc);
    let sl = k.udiv(lid, hdc);
    let acc = vars(&mut k, 1)[0];
    let slc = k.u(slices);
    k.for_(sl, np, slc, |k, j| {
        let pj = k.sld(ss, j);
        let at = k.imul(j, kvc);
        let at = k.iadd(at, kvi);
        let at = k.imul(at, hdc);
        let at = k.iadd(at, d);
        let v = k.ld(vc, at);
        let v = bf(k, v);
        let a = k.get(acc);
        let a = k.fma(pj, v, a);
        k.set(acc, a);
    });
    let a = k.get(acc);
    k.sst(part, lid, a);
    k.barrier();
    k.if_(lq, |k| {
        let mut s = k.sld(part, lid);
        for i in 1..slices {
            let o = k.u(i * hd);
            let at = k.iadd(lid, o);
            let v = k.sld(part, at);
            s = k.fadd(s, v);
        }
        let o = k.fdiv(s, l);
        let o = rb(k, o);
        let at = k.iadd(qbase, lid);
        k.st(ob, at, o);
    });
    done(format!("ol_tpa_attn_c{cap}"), k, 5)
}

/// Shared floats of [`tpa_attn_g`] for a cache of `cap` positions and `tq` rows per workgroup.
pub fn tpa_attn_g_floats(c: &OlalaConfig, cap: u32, tq: u32) -> u32 {
    let a = &c.attn;
    let nq = tq * a.group() as u32;
    nq * (cap + a.head_dim as u32 + 256 + 1) + 16
}

/// [`tpa_attn`] with the keys and values read once for `tq` rows × the `GRP` query heads of a KV head: a workgroup of
/// 256 per (tile of `tq` rows, KV head). Each query keeps [`tpa_attn`]'s thread → key mapping and its order of every sum
/// (scores, max, `Σ p`, `Σ p·ṽ` by slices then the slices in order): same bits. Groups `ceil(T / tq) · KVH`.
pub fn tpa_attn_g(c: &OlalaConfig, cap: u32, tq: u32, sg: u32) -> Emitted {
    let a = &c.attn;
    let (hd, kvh, qh, grp) = (a.head_dim as u32, a.kv_heads as u32, a.q_heads as u32, a.group() as u32);
    assert!(256 % hd == 0 && hd % 2 == 0, "tpa_attn_g: head_dim {hd}");
    assert!(cap as usize <= a.window, "tpa_attn_g: a cache of {cap} past the window {}", a.window);
    let slices = 256 / hd;
    let nq = tq * grp;
    let mut k = Kernel::new(256, sg);
    let prm = k.buffer(0, Elem::U32);
    let qb = k.buffer(1, Elem::U16);
    let kc = k.buffer(2, Elem::U32);
    let vc = k.buffer(3, Elem::U16);
    let ob = k.buffer(4, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    let ss = k.shared(nq * cap, true);
    let qs = k.shared(nq * hd, true);
    let part = k.shared(nq * 256, true);
    let lsh = k.shared(nq, true);
    let g = k.flat_group();
    let kvc = k.u(kvh);
    let kvi = k.umod(g, kvc);
    let tile = k.udiv(g, kvc);
    let tqc = k.u(tq);
    let t0 = k.imul(tile, tqc);
    let z = k.u(0);
    let tn = k.ld(prm, z);
    let out = uge(&mut k, t0, tn);
    k.return_if(out);
    let one = k.u(1);
    let p0 = k.ld(prm, one);
    let lid = k.local_id();
    let hdc = k.u(hd);
    let qhc = k.u(qh);
    let step = k.u(256);
    // Query n = r·GRP + s: row t0 + r, head GRP·kvi + s; np[n] = p0 + t0 + r + 1 for a row < tn, else 0.
    let mut nps = Vec::new();
    let mut qbase = Vec::new();
    for r in 0..tq {
        let rc = k.u(r);
        let t = k.iadd(t0, rc);
        let valid = k.ult(t, tn);
        let pos = k.iadd(p0, t);
        let np = k.iadd(pos, one);
        let np = k.select_u(valid, np, z);
        for s in 0..grp {
            let gc = k.u(grp);
            let hq = k.imul(kvi, gc);
            let sc = k.u(s);
            let hq = k.iadd(hq, sc);
            let qb0 = k.imul(t, qhc);
            let qb0 = k.iadd(qb0, hq);
            let qb0 = k.imul(qb0, hdc);
            nps.push(np);
            qbase.push(qb0);
        }
    }
    let lq = k.ult(lid, hdc);
    for n in 0..nq as usize {
        let valid = k.ult(z, nps[n]);
        let c1 = k.land(lq, valid);
        let qb0 = qbase[n];
        k.if_(c1, |k| {
            let at = k.iadd(qb0, lid);
            let v = k.ld(qb, at);
            let v = bf(k, v);
            let o = k.u(n as u32 * hd);
            let si = k.iadd(lid, o);
            k.sst(qs, si, v);
        });
    }
    k.barrier();
    let ninf = k.f(f32::NEG_INFINITY);
    let mxs: Vec<Var> = (0..nq).map(|_| k.var_f32(ninf)).collect();
    let scale = k.f(a.scale());
    let capf = k.f(a.softcap);
    let icap = k.f(1.0 / a.softcap);
    let mut npmax = nps[0];
    for n in 1..nq as usize {
        let l = k.ult(npmax, nps[n]);
        npmax = k.select_u(l, nps[n], npmax);
    }
    k.for_(lid, npmax, step, |k, j| {
        let at = k.imul(j, kvc);
        let at = k.iadd(at, kvi);
        let hw = k.u(hd / 2);
        let at = k.imul(at, hw);
        let mut s: Vec<Word> = (0..nq).map(|_| k.f(0.0)).collect();
        for i in 0..hd / 2 {
            let o = k.u(i);
            let ad = k.iadd(at, o);
            let w = k.ld(kc, ad);
            let lo = bf(k, w);
            let hi = bf_hi(k, w);
            for n in 0..nq as usize {
                let i0 = k.u(n as u32 * hd + 2 * i);
                let q0 = k.sld(qs, i0);
                let i1 = k.u(n as u32 * hd + 2 * i + 1);
                let q1 = k.sld(qs, i1);
                s[n] = k.fma(q0, lo, s[n]);
                s[n] = k.fma(q1, hi, s[n]);
            }
        }
        for n in 0..nq as usize {
            let sv = k.fmul(s[n], scale);
            let u = k.fmul(sv, icap);
            let u = tanh(k, u);
            let sv = k.fmul(capf, u);
            let valid = k.ult(j, nps[n]);
            let mx = mxs[n];
            k.if_(valid, |k| {
                let o = k.u(n as u32 * cap);
                let si = k.iadd(j, o);
                k.sst(ss, si, sv);
                let m = k.get(mx);
                let m = k.fmax(m, sv);
                k.set(mx, m);
            });
        }
    });
    let mut ms = Vec::new();
    for n in 0..nq as usize {
        let m = k.get(mxs[n]);
        ms.push(k.wg_reduce(m, scratch, true));
    }
    let sms = vars(&mut k, nq as usize);
    for n in 0..nq as usize {
        let (m, sm) = (ms[n], sms[n]);
        k.for_(lid, nps[n], step, |k, j| {
            let o = k.u(n as u32 * cap);
            let si = k.iadd(j, o);
            let s = k.sld(ss, si);
            let d = k.fsub(s, m);
            let e = k.exp(d);
            k.sst(ss, si, e);
            add_to(k, sm, e);
        });
    }
    for n in 0..nq as usize {
        let l = k.get(sms[n]);
        let l = k.wg_reduce(l, scratch, false);
        let zz = k.u(0);
        let first = k.ieq(lid, zz);
        k.if_(first, |k| {
            let nc = k.u(n as u32);
            k.sst(lsh, nc, l);
        });
    }
    let d = k.umod(lid, hdc);
    let sl = k.udiv(lid, hdc);
    let accs = vars(&mut k, nq as usize);
    let slc = k.u(slices);
    k.for_(sl, npmax, slc, |k, j| {
        let at = k.imul(j, kvc);
        let at = k.iadd(at, kvi);
        let at = k.imul(at, hdc);
        let at = k.iadd(at, d);
        let v = k.ld(vc, at);
        let v = bf(k, v);
        for n in 0..nq as usize {
            let o = k.u(n as u32 * cap);
            let si = k.iadd(j, o);
            let pj = k.sld(ss, si);
            let a0 = k.get(accs[n]);
            let a1 = k.fma(pj, v, a0);
            let valid = k.ult(j, nps[n]);
            let a2 = k.select_f(valid, a1, a0);
            k.set(accs[n], a2);
        }
    });
    for n in 0..nq as usize {
        let a0 = k.get(accs[n]);
        let o = k.u(n as u32 * 256);
        let pi = k.iadd(lid, o);
        k.sst(part, pi, a0);
    }
    k.barrier();
    for n in 0..nq as usize {
        let valid = k.ult(z, nps[n]);
        let c1 = k.land(lq, valid);
        let qb0 = qbase[n];
        k.if_(c1, |k| {
            let o = k.u(n as u32 * 256);
            let pi = k.iadd(lid, o);
            let mut s = k.sld(part, pi);
            for i in 1..slices {
                let o = k.u(n as u32 * 256 + i * hd);
                let at = k.iadd(lid, o);
                let v = k.sld(part, at);
                s = k.fadd(s, v);
            }
            let nc = k.u(n as u32);
            let l = k.sld(lsh, nc);
            let o = k.fdiv(s, l);
            let o = rb(k, o);
            let at = k.iadd(qb0, lid);
            k.st(ob, at, o);
        });
    }
    done(format!("ol_tpa_attn_g_c{cap}_q{tq}"), k, 5)
}

/// Shared floats of [`tpa_fa`] for `tq` rows × `hg` query heads per workgroup (no term in the cache's length).
pub fn tpa_fa_floats(c: &OlalaConfig, tq: u32, hg: u32) -> u32 {
    let nq = tq * hg;
    nq * (c.attn.head_dim as u32 + 2 * 256 + 1) + 16 + 64
}

/// The scores of key `j` (row `j·KVH + kvi` of `kc`) against the `nq` queries of `qs`: the order of [`tpa_attn`]
/// (`Σ_d` by fma in pairs, `·scale`, `cap·tanh(·/cap)`), each result NoContraction.
/// With `v4` (`FaQ::V4`), `kc` is bound as uvec4 and `qs` is a [`Kernel::shared_vec4`] array of f32 bits: the same
/// products in the same order, a quarter of the loads.
#[derive(Clone, Copy, PartialEq)]
pub enum FaQ {
    Scalar,
    V4,
}

fn fa_q_store(k: &mut Kernel, qs: Shared, v4: FaQ, n: u32, hd: u32, lid: Word, v: Word) {
    if v4 == FaQ::V4 {
        let b = k.f_to_bits(v);
        let four = k.u(4);
        let i = k.udiv(lid, four);
        let o = k.u(n * hd / 4);
        let i = k.iadd(i, o);
        let cc = k.umod(lid, four);
        k.sst_comp(qs, i, cc, b);
    } else {
        let o = k.u(n * hd);
        let si = k.iadd(lid, o);
        k.sst(qs, si, v);
    }
}

fn fa_q_shared(k: &mut Kernel, v4: FaQ, nq: u32, hd: u32) -> Shared {
    if v4 == FaQ::V4 { k.shared_vec4(nq * hd / 4) } else { k.shared(nq * hd, true) }
}

fn fa_scores(k: &mut Kernel, kc: Buf, qs: Shared, j: Word, kvh: u32, kvi: Word, hd: u32, nq: u32, a: &crate::core::olala::TpaShape, v4: FaQ) -> Vec<Word> {
    let kvc = k.u(kvh);
    let at = k.imul(j, kvc);
    let at = k.iadd(at, kvi);
    let hw = k.u(if v4 == FaQ::V4 { hd / 8 } else { hd / 2 });
    let at = k.imul(at, hw);
    let mut s: Vec<Word> = (0..nq).map(|_| k.f(0.0)).collect();
    if v4 == FaQ::V4 {
        for i4 in 0..hd / 8 {
            let o = k.u(i4);
            let ad = k.iadd(at, o);
            let w4 = k.ld(kc, ad);
            let mut qv = Vec::new();
            for n in 0..nq {
                let i0 = k.u(n * hd / 4 + 2 * i4);
                let i1 = k.u(n * hd / 4 + 2 * i4 + 1);
                qv.push([k.sld(qs, i0), k.sld(qs, i1)]);
            }
            for c in 0..4u32 {
                let w = k.comp(w4, c);
                let lo = bf(k, w);
                let hi = bf_hi(k, w);
                for n in 0..nq as usize {
                    let q0 = k.comp(qv[n][(c / 2) as usize], (2 * c) % 4);
                    let q0 = k.bits_to_f(q0);
                    let q1 = k.comp(qv[n][(c / 2) as usize], (2 * c + 1) % 4);
                    let q1 = k.bits_to_f(q1);
                    s[n] = k.fma(q0, lo, s[n]);
                    s[n] = k.fma(q1, hi, s[n]);
                }
            }
        }
    }
    for i in 0..if v4 == FaQ::V4 { 0 } else { hd / 2 } {
        let o = k.u(i);
        let ad = k.iadd(at, o);
        let w = k.ld(kc, ad);
        let lo = bf(k, w);
        let hi = bf_hi(k, w);
        for n in 0..nq as usize {
            let i0 = k.u(n as u32 * hd + 2 * i);
            let q0 = k.sld(qs, i0);
            let i1 = k.u(n as u32 * hd + 2 * i + 1);
            let q1 = k.sld(qs, i1);
            s[n] = k.fma(q0, lo, s[n]);
            s[n] = k.fma(q1, hi, s[n]);
        }
    }
    let scale = k.f(a.scale());
    let capf = k.f(a.softcap);
    let icap = k.f(1.0 / a.softcap);
    s.into_iter()
        .map(|sn| {
            let sv = k.fmul(sn, scale);
            let sv = k.no_contract(sv);
            let u = k.fmul(sv, icap);
            let u = k.no_contract(u);
            let u = tanh(k, u);
            let r = k.fmul(capf, u);
            k.no_contract(r)
        })
        .collect()
}

/// [`tpa_attn`] / [`tpa_attn_g`] without a row of scores in workgroup memory: a workgroup of 256 per (tile of `tq` rows,
/// block of `hg` query heads of one KV head), the keys in tiles of 256. Pass 1: the scores, their max. Pass 2, per
/// tile: the scores again (same instructions), `e = e^{s − max}` into workgroup memory and into each thread's `Σ e`
/// (thread `lid` takes keys `lid + 256·i` in order, as [`tpa_attn`]), then `Σ e·ṽ` by (slice, dimension) over the
/// tile's keys in order (slice `sl` takes keys `sl + slices·i`, as [`tpa_attn`]). Same order of every sum: same bits
/// as [`tpa_attn`]. Workgroup memory independent of the cache's length. Groups `ceil(T / tq) · QH / hg`.
pub fn tpa_fa(c: &OlalaConfig, tq: u32, hg: u32, v4: FaQ, sg: u32) -> Emitted {
    tpa_fa_x(c, tq, hg, v4, false, sg)
}

/// [`tpa_fa`] in one pass over the keys (online softmax): per tile the scores go to workgroup memory, subgroup `n`
/// takes the max of query `n`'s 256, every thread rescales its `Σ e` and its `Σ e·ṽ` by `e^{m_old − m_new}` and
/// computes `e = e^{s − m_new}`. q·kᵀ once instead of twice; not the bits of [`tpa_attn`] (the rescalings).
pub fn tpa_fo(c: &OlalaConfig, tq: u32, hg: u32, v4: FaQ, sg: u32) -> Emitted {
    tpa_fa_x(c, tq, hg, v4, true, sg)
}

fn tpa_fa_x(c: &OlalaConfig, tq: u32, hg: u32, v4: FaQ, online: bool, sg: u32) -> Emitted {
    let a = &c.attn;
    let (hd, kvh, qh, grp) = (a.head_dim as u32, a.kv_heads as u32, a.q_heads as u32, a.group() as u32);
    assert!(256 % hd == 0 && hd % 2 == 0, "tpa_fa: head_dim {hd}");
    assert!(hg > 0 && grp % hg == 0, "tpa_fa: {hg} heads per workgroup, group {grp}");
    let slices = 256 / hd;
    let nq = tq * hg;
    let nh = qh / hg;
    let mut k = Kernel::new(256, sg);
    let prm = k.buffer(0, Elem::U32);
    let qb = k.buffer(1, Elem::U16);
    let kc = k.buffer(2, if v4 == FaQ::V4 { Elem::UVec4 } else { Elem::U32 });
    let vc = k.buffer(3, Elem::U16);
    let ob = k.buffer(4, Elem::U16);
    let scratch = k.shared(k.subgroups() + 1, true);
    // e of key jj for query n: es[n·256 + jj], or with V4 (nq a multiple of 4) es[jj·nq/4 + n/4].comp(n % 4).
    let e4 = v4 == FaQ::V4 && nq % 4 == 0;
    let es = if e4 { k.shared_vec4(256 * nq / 4) } else { k.shared(nq * 256, true) };
    let qs = fa_q_shared(&mut k, v4, nq, hd);
    let part = k.shared(nq * 256, true);
    let lsh = k.shared(nq, true);
    let g = k.flat_group();
    let nhc = k.u(nh);
    let hb = k.umod(g, nhc);
    let tile = k.udiv(g, nhc);
    let tqc = k.u(tq);
    let t0 = k.imul(tile, tqc);
    let z = k.u(0);
    let tn = k.ld(prm, z);
    let out = uge(&mut k, t0, tn);
    k.return_if(out);
    let one = k.u(1);
    let p0 = k.ld(prm, one);
    let lid = k.local_id();
    let hdc = k.u(hd);
    let qhc = k.u(qh);
    let step = k.u(256);
    let hgc = k.u(hg);
    let hq0 = k.imul(hb, hgc);
    let grc = k.u(grp);
    let kvi = k.udiv(hq0, grc);
    // Query n = r·hg + s: row t0 + r, head hq0 + s; np[n] = p0 + t0 + r + 1 for a row < tn, else 0.
    let mut nps = Vec::new();
    let mut qbase = Vec::new();
    for r in 0..tq {
        let rc = k.u(r);
        let t = k.iadd(t0, rc);
        let valid = k.ult(t, tn);
        let pos = k.iadd(p0, t);
        let np = k.iadd(pos, one);
        let np = k.select_u(valid, np, z);
        for s in 0..hg {
            let sc = k.u(s);
            let hq = k.iadd(hq0, sc);
            let qb0 = k.imul(t, qhc);
            let qb0 = k.iadd(qb0, hq);
            let qb0 = k.imul(qb0, hdc);
            nps.push(np);
            qbase.push(qb0);
        }
    }
    let lq = k.ult(lid, hdc);
    for n in 0..nq as usize {
        let valid = k.ult(z, nps[n]);
        let c1 = k.land(lq, valid);
        let qb0 = qbase[n];
        k.if_(c1, |k| {
            let at = k.iadd(qb0, lid);
            let v = k.ld(qb, at);
            let v = bf(k, v);
            fa_q_store(k, qs, v4, n as u32, hd, lid, v);
        });
    }
    k.barrier();
    let ninf = k.f(f32::NEG_INFINITY);
    let mxs: Vec<Var> = (0..nq).map(|_| k.var_f32(ninf)).collect();
    let mut npmax = nps[0];
    for n in 1..nq as usize {
        let l = k.ult(npmax, nps[n]);
        npmax = k.select_u(l, nps[n], npmax);
    }
    let mut ms = Vec::new();
    if !online {
        k.for_(lid, npmax, step, |k, j| {
            let s = fa_scores(k, kc, qs, j, kvh, kvi, hd, nq, a, v4);
            for n in 0..nq as usize {
                let valid = k.ult(j, nps[n]);
                let mx = mxs[n];
                let sv = s[n];
                k.if_(valid, |k| {
                    let m = k.get(mx);
                    let m = k.fmax(m, sv);
                    k.set(mx, m);
                });
            }
        });
        for n in 0..nq as usize {
            let m = k.get(mxs[n]);
            ms.push(k.wg_reduce(m, scratch, true));
        }
    }
    let nsub = k.subgroups();
    let sgid = k.subgroup_id();
    let lane = k.lane();
    let sms = vars(&mut k, nq as usize);
    let accs = vars(&mut k, nq as usize);
    let d = k.umod(lid, hdc);
    let sl = k.udiv(lid, hdc);
    let slc = k.u(slices);
    let fz = k.f(0.0);
    k.for_(z, npmax, step, |k, kb| {
        let j = k.iadd(kb, lid);
        let inr = k.ult(j, npmax);
        let mut alphas = Vec::new();
        if online {
            // Scores of the tile (−∞ where not seen) to part[n·256 + lid]; subgroup n → max to lsh[n].
            let svs: Vec<Var> = (0..nq).map(|_| k.var_f32(ninf)).collect();
            k.if_(inr, |k| {
                let s = fa_scores(k, kc, qs, j, kvh, kvi, hd, nq, a, v4);
                for n in 0..nq as usize {
                    let valid = k.ult(j, nps[n]);
                    let sv = k.select_f(valid, s[n], ninf);
                    k.set(svs[n], sv);
                }
            });
            for n in 0..nq as usize {
                let sv = k.get(svs[n]);
                let o = k.u(n as u32 * 256);
                let si = k.iadd(lid, o);
                k.sst(part, si, sv);
            }
            k.barrier();
            for n0 in (0..nq).step_by(nsub as usize) {
                let n0c = k.u(n0);
                let n = k.iadd(sgid, n0c);
                let nqc = k.u(nq);
                let has = k.ult(n, nqc);
                k.if_(has, |k| {
                    let mv = k.var_f32(ninf);
                    let sgc = k.u(sg);
                    let base = k.imul(n, step);
                    let st = k.iadd(base, lane);
                    let en = k.iadd(base, step);
                    k.for_(st, en, sgc, |k, i| {
                        let x = k.sld(part, i);
                        let m0 = k.get(mv);
                        let m1 = k.fmax(m0, x);
                        k.set(mv, m1);
                    });
                    let m = k.get(mv);
                    let m = k.sg_fmax(m);
                    let zz = k.u(0);
                    let l0 = k.ieq(lane, zz);
                    k.if_(l0, |k| k.sst(lsh, n, m));
                });
            }
            k.barrier();
            ms.clear();
            for n in 0..nq as usize {
                let nc = k.u(n as u32);
                let tmx = k.sld(lsh, nc);
                let m_old = k.get(mxs[n]);
                let m_new = k.fmax(m_old, tmx);
                let live = k.fgt(m_new, ninf);
                let d0 = k.fsub(m_old, m_new);
                let al = k.exp(d0);
                let onef = k.f(1.0);
                let al = k.select_f(live, al, onef);
                k.set(mxs[n], m_new);
                let sm0 = k.get(sms[n]);
                let sm1 = k.fmul(sm0, al);
                k.set(sms[n], sm1);
                alphas.push(al);
                ms.push(m_new);
            }
        }
        k.if_(inr, |k| {
            let s: Vec<Word> = if online {
                (0..nq).map(|n| {
                    let o = k.u(n * 256);
                    let si = k.iadd(lid, o);
                    k.sld(part, si)
                }).collect()
            } else {
                fa_scores(k, kc, qs, j, kvh, kvi, hd, nq, a, v4)
            };
            for n in 0..nq as usize {
                let valid = k.ult(j, nps[n]);
                let dd = k.fsub(s[n], ms[n]);
                let dd = k.no_contract(dd);
                let e = k.exp(dd);
                let e = k.select_f(valid, e, fz);
                if e4 {
                    let w = k.u(nq / 4);
                    let si = k.imul(lid, w);
                    let o = k.u(n as u32 / 4);
                    let si = k.iadd(si, o);
                    let cc = k.u(n as u32 % 4);
                    let b = k.f_to_bits(e);
                    k.sst_comp(es, si, cc, b);
                } else {
                    let o = k.u(n as u32 * 256);
                    let si = k.iadd(lid, o);
                    k.sst(es, si, e);
                }
                let sm = sms[n];
                k.if_(valid, |k| add_to(k, sm, e));
            }
        });
        k.barrier();
        if online {
            for n in 0..nq as usize {
                let a0 = k.get(accs[n]);
                let a1 = k.fmul(a0, alphas[n]);
                k.set(accs[n], a1);
            }
        }
        let rem = k.isub(npmax, kb);
        let lt = k.ult(rem, step);
        let lim = k.select_u(lt, rem, step);
        k.for_(sl, lim, slc, |k, jj| {
            let j = k.iadd(kb, jj);
            let kvc = k.u(kvh);
            let at = k.imul(j, kvc);
            let at = k.iadd(at, kvi);
            let at = k.imul(at, hdc);
            let at = k.iadd(at, d);
            let v = k.ld(vc, at);
            let v = bf(k, v);
            let mut e4w = Vec::new();
            if e4 {
                let w = k.u(nq / 4);
                let b = k.imul(jj, w);
                for gq in 0..nq / 4 {
                    let o = k.u(gq);
                    let si = k.iadd(b, o);
                    e4w.push(k.sld(es, si));
                }
            }
            for n in 0..nq as usize {
                let pj = if e4 {
                    let c = k.comp(e4w[n / 4], n as u32 % 4);
                    k.bits_to_f(c)
                } else {
                    let o = k.u(n as u32 * 256);
                    let si = k.iadd(jj, o);
                    k.sld(es, si)
                };
                let a0 = k.get(accs[n]);
                let a1 = k.fma(pj, v, a0);
                let valid = k.ult(j, nps[n]);
                let a2 = k.select_f(valid, a1, a0);
                k.set(accs[n], a2);
            }
        });
        k.barrier();
    });
    for n in 0..nq as usize {
        let l = k.get(sms[n]);
        let l = k.wg_reduce(l, scratch, false);
        let zz = k.u(0);
        let first = k.ieq(lid, zz);
        k.if_(first, |k| {
            let nc = k.u(n as u32);
            k.sst(lsh, nc, l);
        });
    }
    for n in 0..nq as usize {
        let a0 = k.get(accs[n]);
        let o = k.u(n as u32 * 256);
        let pi = k.iadd(lid, o);
        k.sst(part, pi, a0);
    }
    k.barrier();
    for n in 0..nq as usize {
        let valid = k.ult(z, nps[n]);
        let c1 = k.land(lq, valid);
        let qb0 = qbase[n];
        k.if_(c1, |k| {
            let o = k.u(n as u32 * 256);
            let pi = k.iadd(lid, o);
            let mut s = k.sld(part, pi);
            for i in 1..slices {
                let o = k.u(n as u32 * 256 + i * hd);
                let at = k.iadd(lid, o);
                let v = k.sld(part, at);
                s = k.fadd(s, v);
            }
            let nc = k.u(n as u32);
            let l = k.sld(lsh, nc);
            let o = k.fdiv(s, l);
            let o = rb(k, o);
            let at = k.iadd(qb0, lid);
            k.st(ob, at, o);
        });
    }
    done(format!("ol_tpa_f{}_q{tq}_h{hg}{}", if online { "o" } else { "a" }, if v4 == FaQ::V4 { "_v4" } else { "" }), k, 5)
}

/// Shared bytes of [`tpa_fa_cm`].
pub fn tpa_fa_cm_bytes(c: &OlalaConfig) -> u64 {
    let hd = c.attn.head_dim as u64;
    (16 * 256 * 4) * 2 + 16 * hd * 2 + 16 * 4 + 64 * 4
}

/// [`tpa_fa`] with `q·kᵀ` on bf16 cooperative matrices 16 × 16 × 16 (f32 accumulation): a workgroup of 256 per (tile
/// of `16 / GRP` rows, KV head), its 16 queries (rows × the GRP query heads) one 16-row matrix. Per tile of 256 keys,
/// each subgroup multiplies the queries by its 256 / subgroups keys (read straight from the cache as uvec4; the cache is
/// padded by 256 rows) into a 16 × 256 f32 tile in workgroup memory; then the scores (`·scale`, `cap·tanh(·/cap)`),
/// max, `e`, `Σ e` and `Σ e·ṽ` as [`tpa_fa`] (f32, same thread → key mapping). Not the bits of [`tpa_attn`]: the
/// order of the 128 products of a score is the cooperative matrices'. Groups `ceil(T / (16 / GRP)) · KVH`. Bindings
/// `params, q (bf16), kcache, vcache, o, q again (as uvec4)`.
pub fn tpa_fa_cm(c: &OlalaConfig, sg: u32) -> Emitted {
    use crate::spv::CoopElem;
    let a = &c.attn;
    let (hd, kvh, qh, grp) = (a.head_dim as u32, a.kv_heads as u32, a.q_heads as u32, a.group() as u32);
    assert!(16 % grp == 0 && hd % 16 == 0 && 256 % hd == 0, "tpa_fa_cm: group {grp}, head_dim {hd}");
    let tq = 16 / grp;
    let nq = 16u32;
    let slices = 256 / hd;
    let mut k = Kernel::new(256, sg);
    let nsub = k.subgroups();
    assert!(nsub <= 16 && 256 % (nsub * 16) == 0, "tpa_fa_cm: {nsub} subgroups");
    let kps = 256 / nsub;
    let prm = k.buffer(0, Elem::U32);
    let _qb = k.buffer(1, Elem::U16);
    let kc = k.buffer(2, Elem::UVec4);
    let vc = k.buffer(3, Elem::U16);
    let ob = k.buffer(4, Elem::U16);
    let q4b = k.buffer(5, Elem::UVec4);
    let scratch = k.shared(k.subgroups() + 1, true);
    let st = k.shared(nq * 256, true);
    let es = k.shared_vec4(256 * nq / 4);
    let qs = k.shared_vec4(nq * hd / 8);
    let lsh = k.shared(nq, true);
    let ta = k.coopmat_type(CoopElem::Bf16, 16, 16, 0);
    let tb = k.coopmat_type(CoopElem::Bf16, 16, 16, 1);
    let tcm = k.coopmat_type(CoopElem::F32, 16, 16, 2);
    let g = k.flat_group();
    let kvc = k.u(kvh);
    let kvi = k.umod(g, kvc);
    let tile = k.udiv(g, kvc);
    let tqc = k.u(tq);
    let t0 = k.imul(tile, tqc);
    let z = k.u(0);
    let tn = k.ld(prm, z);
    let out = uge(&mut k, t0, tn);
    k.return_if(out);
    let one = k.u(1);
    let p0 = k.ld(prm, one);
    let lid = k.local_id();
    let hdc = k.u(hd);
    let qhc = k.u(qh);
    let step = k.u(256);
    let grc = k.u(grp);
    let hq0 = k.imul(kvi, grc);
    let mut nps = Vec::new();
    let mut qbase = Vec::new();
    for r in 0..tq {
        let rc = k.u(r);
        let t = k.iadd(t0, rc);
        let valid = k.ult(t, tn);
        let pos = k.iadd(p0, t);
        let np = k.iadd(pos, one);
        let np = k.select_u(valid, np, z);
        for s in 0..grp {
            let sc = k.u(s);
            let hq = k.iadd(hq0, sc);
            let qb0 = k.imul(t, qhc);
            let qb0 = k.iadd(qb0, hq);
            let qb0 = k.imul(qb0, hdc);
            nps.push(np);
            qbase.push(qb0);
        }
    }
    // q: thread lid < 16·HD/8 copies uvec4 c = lid % (HD/8) of query n = lid / (HD/8) (zeros past the rows).
    let w8 = hd / 8;
    let nq8 = k.u(nq * w8);
    let lqq = k.ult(lid, nq8);
    k.if_(lqq, |k| {
        let w8c = k.u(w8);
        let n = k.udiv(lid, w8c);
        let cc = k.umod(lid, w8c);
        let gc = k.u(grp);
        let r = k.udiv(n, gc);
        let sidx = k.umod(n, gc);
        let t = k.iadd(t0, r);
        let valid = k.ult(t, tn);
        let hq = k.iadd(hq0, sidx);
        let at = k.imul(t, qhc);
        let at = k.iadd(at, hq);
        let at = k.imul(at, w8c);
        let at = k.iadd(at, cc);
        let zc = k.u(0);
        let at = k.select_u(valid, at, zc);
        let v = k.ld(q4b, at);
        let cs: Vec<Word> = (0..4).map(|i| {
            let x = k.comp(v, i);
            k.select_u(valid, x, zc)
        }).collect();
        let v = k.uvec4([cs[0], cs[1], cs[2], cs[3]]);
        k.sst(qs, lid, v);
    });
    k.barrier();
    let mut npmax = nps[0];
    for n in 1..nq as usize {
        let l = k.ult(npmax, nps[n]);
        npmax = k.select_u(l, nps[n], npmax);
    }
    let sgid = k.subgroup_id();
    let scale = k.f(a.scale());
    let capf = k.f(a.softcap);
    let icap = k.f(1.0 / a.softcap);
    // The 16 × 256 raw dot products of keys kb … kb + 255 into st[n·256 + key], then this thread's column (key kb + lid)
    // as scores.
    let tile_scores = |k: &mut Kernel, kb: Word| -> Vec<Word> {
        let kpsc = k.u(kps);
        let col0 = k.imul(sgid, kpsc);
        for tt in 0..kps / 16 {
            let o = k.u(tt * 16);
            let col = k.iadd(col0, o);
            let key0 = k.iadd(kb, col);
            let rowk = k.imul(key0, kvc);
            let rowk = k.iadd(rowk, kvi);
            let w8c = k.u(w8);
            let rowk = k.imul(rowk, w8c);
            let mut acc = k.coopmat_zero(tcm);
            for kk in 0..hd / 16 {
                let ai = k.u(kk * 2);
                let am = k.coop_load_shared(ta, qs, ai, false, w8);
                let o2 = k.u(kk * 2);
                let bi = k.iadd(rowk, o2);
                let bm = k.coop_load(tb, kc, bi, true, kvh * w8);
                acc = k.coop_muladd(tcm, am, bm, acc);
            }
            k.coop_store_shared(st, col, acc, 256);
        }
        k.barrier();
        let mut v = Vec::new();
        for n in 0..nq {
            let o = k.u(n * 256);
            let si = k.iadd(lid, o);
            let x = k.sld(st, si);
            let sv = k.fmul(x, scale);
            let sv = k.no_contract(sv);
            let u = k.fmul(sv, icap);
            let u = k.no_contract(u);
            let u = tanh(k, u);
            let r = k.fmul(capf, u);
            v.push(k.no_contract(r));
        }
        k.barrier();
        v
    };
    let ninf = k.f(f32::NEG_INFINITY);
    let mxs: Vec<Var> = (0..nq).map(|_| k.var_f32(ninf)).collect();
    k.for_(z, npmax, step, |k, kb| {
        let s = tile_scores(k, kb);
        let j = k.iadd(kb, lid);
        for n in 0..nq as usize {
            let valid = k.ult(j, nps[n]);
            let mx = mxs[n];
            let sv = s[n];
            k.if_(valid, |k| {
                let m = k.get(mx);
                let m = k.fmax(m, sv);
                k.set(mx, m);
            });
        }
    });
    let mut ms = Vec::new();
    for n in 0..nq as usize {
        let m = k.get(mxs[n]);
        ms.push(k.wg_reduce(m, scratch, true));
    }
    let sms = vars(&mut k, nq as usize);
    let accs = vars(&mut k, nq as usize);
    let d = k.umod(lid, hdc);
    let sl = k.udiv(lid, hdc);
    let slc = k.u(slices);
    let fz = k.f(0.0);
    k.for_(z, npmax, step, |k, kb| {
        let s = tile_scores(k, kb);
        let j = k.iadd(kb, lid);
        for n in 0..nq as usize {
            let valid = k.ult(j, nps[n]);
            let dd = k.fsub(s[n], ms[n]);
            let dd = k.no_contract(dd);
            let e = k.exp(dd);
            let e = k.select_f(valid, e, fz);
            let w = k.u(nq / 4);
            let si = k.imul(lid, w);
            let o = k.u(n as u32 / 4);
            let si = k.iadd(si, o);
            let cc = k.u(n as u32 % 4);
            let b = k.f_to_bits(e);
            k.sst_comp(es, si, cc, b);
            let sm = sms[n];
            k.if_(valid, |k| add_to(k, sm, e));
        }
        k.barrier();
        let rem = k.isub(npmax, kb);
        let lt = k.ult(rem, step);
        let lim = k.select_u(lt, rem, step);
        k.for_(sl, lim, slc, |k, jj| {
            let j = k.iadd(kb, jj);
            let at = k.imul(j, kvc);
            let at = k.iadd(at, kvi);
            let at = k.imul(at, hdc);
            let at = k.iadd(at, d);
            let v = k.ld(vc, at);
            let v = bf(k, v);
            let w = k.u(nq / 4);
            let b = k.imul(jj, w);
            let mut e4w = Vec::new();
            for gq in 0..nq / 4 {
                let o = k.u(gq);
                let si = k.iadd(b, o);
                e4w.push(k.sld(es, si));
            }
            for n in 0..nq as usize {
                let c = k.comp(e4w[n / 4], n as u32 % 4);
                let pj = k.bits_to_f(c);
                let a0 = k.get(accs[n]);
                let a1 = k.fma(pj, v, a0);
                let valid = k.ult(j, nps[n]);
                let a2 = k.select_f(valid, a1, a0);
                k.set(accs[n], a2);
            }
        });
        k.barrier();
    });
    for n in 0..nq as usize {
        let l = k.get(sms[n]);
        let l = k.wg_reduce(l, scratch, false);
        let zz = k.u(0);
        let first = k.ieq(lid, zz);
        k.if_(first, |k| {
            let nc = k.u(n as u32);
            k.sst(lsh, nc, l);
        });
    }
    // The partial sums of the slices in st (free now).
    for n in 0..nq as usize {
        let a0 = k.get(accs[n]);
        let o = k.u(n as u32 * 256);
        let pi = k.iadd(lid, o);
        k.sst(st, pi, a0);
    }
    k.barrier();
    let lq = k.ult(lid, hdc);
    for n in 0..nq as usize {
        let valid = k.ult(z, nps[n]);
        let c1 = k.land(lq, valid);
        let qb0 = qbase[n];
        k.if_(c1, |k| {
            let o = k.u(n as u32 * 256);
            let pi = k.iadd(lid, o);
            let mut s = k.sld(st, pi);
            for i in 1..slices {
                let o = k.u(n as u32 * 256 + i * hd);
                let at = k.iadd(lid, o);
                let v = k.sld(st, at);
                s = k.fadd(s, v);
            }
            let nc = k.u(n as u32);
            let l = k.sld(lsh, nc);
            let o = k.fdiv(s, l);
            let o = rb(k, o);
            let at = k.iadd(qb0, lid);
            k.st(ob, at, o);
        });
    }
    done("ol_tpa_fa_cm", k, 6)
}

/// Floats per (query head, split) of the partials of [`tpa_dec`]: `m`, `l`, then `Σ e·ṽ` over `head_dim`.
pub fn tpa_dec_stride(c: &OlalaConfig) -> u32 {
    c.attn.head_dim as u32 + 2
}

/// Split-K attention of one row (flash-decoding): a workgroup of 256 per (split of `kt` keys, KV head), its `GRP` query
/// heads together (K/V read once per KV head). Keys `[sp·kt, min(np, (sp + 1)·kt))`, `np = params[1] + 1`: scores as
/// [`tpa_attn`], `m = max`, `e = e^{s − m}`, `l = Σ e`, `acc = Σ e·ṽ` (two slices of keys, then the slices) into
/// `part[(hq·maxs + sp)·(HD + 2)]` (`m`, `l`, `acc`; f32). [`tpa_dec_c`] combines the splits in order. Not the bits of
/// [`tpa_attn`] (another order of the sums). Bindings `params, q, kcache, vcache, part`; groups `ceil(np / kt) · KVH`.
pub fn tpa_dec(c: &OlalaConfig, kt: u32, maxs: u32, v4: FaQ, sg: u32) -> Emitted {
    let a = &c.attn;
    let (hd, kvh, grp) = (a.head_dim as u32, a.kv_heads as u32, a.group() as u32);
    assert!(256 % hd == 0 && hd % 2 == 0 && kt <= 256 && kt > 0, "tpa_dec: head_dim {hd}, {kt} keys per split");
    let slices = 256 / hd;
    let nq = grp;
    let stride = hd + 2;
    let mut k = Kernel::new(256, sg);
    let prm = k.buffer(0, Elem::U32);
    let qb = k.buffer(1, Elem::U16);
    let kc = k.buffer(2, if v4 == FaQ::V4 { Elem::UVec4 } else { Elem::U32 });
    let vc = k.buffer(3, Elem::U16);
    let pb = k.buffer(4, Elem::F32);
    let scratch = k.shared(k.subgroups() + 1, true);
    let es = k.shared(nq * 256, true);
    let qs = fa_q_shared(&mut k, v4, nq, hd);
    let part = k.shared(nq * 256, true);
    let g = k.flat_group();
    let kvc = k.u(kvh);
    let kvi = k.umod(g, kvc);
    let sp = k.udiv(g, kvc);
    let one = k.u(1);
    let p0 = k.ld(prm, one);
    let np = k.iadd(p0, one);
    let ktc = k.u(kt);
    let j0 = k.imul(sp, ktc);
    let lid = k.local_id();
    let hdc = k.u(hd);
    let grc = k.u(grp);
    let hq0 = k.imul(kvi, grc);
    let lq = k.ult(lid, hdc);
    for n in 0..nq {
        k.if_(lq, |k| {
            let nc = k.u(n);
            let hq = k.iadd(hq0, nc);
            let at = k.imul(hq, hdc);
            let at = k.iadd(at, lid);
            let v = k.ld(qb, at);
            let v = bf(k, v);
            fa_q_store(k, qs, v4, n, hd, lid, v);
        });
    }
    k.barrier();
    let j = k.iadd(j0, lid);
    let in_np = k.ult(j, np);
    let in_kt = k.ult(lid, ktc);
    let valid = k.land(in_np, in_kt);
    let ninf = k.f(f32::NEG_INFINITY);
    let fz = k.f(0.0);
    let svars: Vec<Var> = (0..nq).map(|_| k.var_f32(ninf)).collect();
    k.if_(valid, |k| {
        let s = fa_scores(k, kc, qs, j, kvh, kvi, hd, nq, a, v4);
        for n in 0..nq as usize {
            k.set(svars[n], s[n]);
        }
    });
    let mut ms = Vec::new();
    let mut ls = Vec::new();
    for n in 0..nq as usize {
        let sv = k.get(svars[n]);
        let m = k.wg_reduce(sv, scratch, true);
        let dd = k.fsub(sv, m);
        let e = k.exp(dd);
        let e = k.select_f(valid, e, fz);
        let o = k.u(n as u32 * 256);
        let si = k.iadd(lid, o);
        k.sst(es, si, e);
        let l = k.wg_reduce(e, scratch, false);
        ms.push(m);
        ls.push(l);
    }
    k.barrier();
    let d = k.umod(lid, hdc);
    let sl = k.udiv(lid, hdc);
    let slc = k.u(slices);
    let rem = k.isub(np, j0);
    let lt = k.ult(rem, ktc);
    let lim = k.select_u(lt, rem, ktc);
    let accs = vars(&mut k, nq as usize);
    k.for_(sl, lim, slc, |k, jj| {
        let jk = k.iadd(j0, jj);
        let at = k.imul(jk, kvc);
        let at = k.iadd(at, kvi);
        let at = k.imul(at, hdc);
        let at = k.iadd(at, d);
        let v = k.ld(vc, at);
        let v = bf(k, v);
        for n in 0..nq as usize {
            let o = k.u(n as u32 * 256);
            let si = k.iadd(jj, o);
            let pj = k.sld(es, si);
            let a0 = k.get(accs[n]);
            let a1 = k.fma(pj, v, a0);
            k.set(accs[n], a1);
        }
    });
    for n in 0..nq as usize {
        let a0 = k.get(accs[n]);
        let o = k.u(n as u32 * 256);
        let pi = k.iadd(lid, o);
        k.sst(part, pi, a0);
    }
    k.barrier();
    let maxc = k.u(maxs);
    let stc = k.u(stride);
    let two = k.u(2);
    for n in 0..nq as usize {
        let nc = k.u(n as u32);
        let hq = k.iadd(hq0, nc);
        let base = k.imul(hq, maxc);
        let base = k.iadd(base, sp);
        let base = k.imul(base, stc);
        let (m, l) = (ms[n], ls[n]);
        k.if_(lq, |k| {
            let o = k.u(n as u32 * 256);
            let pi = k.iadd(lid, o);
            let mut s = k.sld(part, pi);
            for i in 1..slices {
                let o = k.u(n as u32 * 256 + i * hd);
                let at = k.iadd(lid, o);
                let v = k.sld(part, at);
                s = k.fadd(s, v);
            }
            let at = k.iadd(base, two);
            let at = k.iadd(at, lid);
            k.st(pb, at, s);
        });
        let zz = k.u(0);
        let first = k.ieq(lid, zz);
        k.if_(first, |k| {
            k.st(pb, base, m);
            let at = k.iadd(base, one);
            k.st(pb, at, l);
        });
    }
    done(format!("ol_tpa_dec_k{kt}_s{maxs}{}", if v4 == FaQ::V4 { "_v4" } else { "" }), k, 5)
}

/// The combine of [`tpa_dec`]: a workgroup of 256 per query head, thread `d < HD`: `M = max_s m_s`, then over the
/// splits in order `L += l_s·e^{m_s − M}`, `o += acc_s[d]·e^{m_s − M}`; `o = bf16(o / L)`. Bindings `params, part, o`;
/// groups `QH`.
pub fn tpa_dec_c(c: &OlalaConfig, kt: u32, maxs: u32, sg: u32) -> Emitted {
    let a = &c.attn;
    let hd = a.head_dim as u32;
    let stride = hd + 2;
    let mut k = Kernel::new(256, sg);
    let prm = k.buffer(0, Elem::U32);
    let pb = k.buffer(1, Elem::F32);
    let ob = k.buffer(2, Elem::U16);
    let hq = k.flat_group();
    let lid = k.local_id();
    let hdc = k.u(hd);
    let past = uge(&mut k, lid, hdc);
    k.return_if(past);
    let one = k.u(1);
    let p0 = k.ld(prm, one);
    let np = k.iadd(p0, one);
    let ktm = k.u(kt - 1);
    let nsp = k.iadd(np, ktm);
    let ktc = k.u(kt);
    let nsp = k.udiv(nsp, ktc);
    let maxc = k.u(maxs);
    let stc = k.u(stride);
    let base = k.imul(hq, maxc);
    let base = k.imul(base, stc);
    let z = k.u(0);
    let ninf = k.f(f32::NEG_INFINITY);
    let mv = k.var_f32(ninf);
    k.for_(z, nsp, one, |k, s| {
        let at = k.imul(s, stc);
        let at = k.iadd(base, at);
        let m = k.ld(pb, at);
        let m0 = k.get(mv);
        let m1 = k.fmax(m0, m);
        k.set(mv, m1);
    });
    let mm = k.get(mv);
    let lv = vars(&mut k, 1)[0];
    let ov = vars(&mut k, 1)[0];
    k.for_(z, nsp, one, |k, s| {
        let at = k.imul(s, stc);
        let at = k.iadd(base, at);
        let m = k.ld(pb, at);
        let dd = k.fsub(m, mm);
        let w = k.exp(dd);
        let a1 = k.iadd(at, one);
        let l = k.ld(pb, a1);
        let l0 = k.get(lv);
        let l1 = k.fma(l, w, l0);
        k.set(lv, l1);
        let two = k.u(2);
        let a2 = k.iadd(at, two);
        let a2 = k.iadd(a2, lid);
        let x = k.ld(pb, a2);
        let o0 = k.get(ov);
        let o1 = k.fma(x, w, o0);
        k.set(ov, o1);
    });
    let o = k.get(ov);
    let l = k.get(lv);
    let o = k.fdiv(o, l);
    let o = rb(&mut k, o);
    let at = k.imul(hq, hdc);
    let at = k.iadd(at, lid);
    k.st(ob, at, o);
    done(format!("ol_tpa_dec_c_k{kt}_s{maxs}"), k, 3)
}

/// The differential heads and the gate of a V layer: `λ = bf16(sigmoid(lambda))`, `out[g][s] = bf16(o[GRP·g + s] −
/// bf16(λ·o[GRP·g + SNR]))`, `out *= bf16(silu(bf16(gate + bias)))`. Bindings `params, vproj, o, out (bf16 [T][SH·HD])`;
/// groups T.
pub fn tpa_out(c: &OlalaConfig, sg: u32) -> Emitted {
    let a = &c.attn;
    let vl = v_layout(c);
    let (hd, kvh, qh, grp, snr) = (a.head_dim as u32, a.kv_heads as u32, a.q_heads as u32, a.group() as u32, a.snr() as u32);
    let mut k = Kernel::new(256, sg);
    let prm = k.buffer(0, Elem::U32);
    let vp = k.buffer(1, Elem::U16);
    let ob = k.buffer(2, Elem::U16);
    let out = k.buffer(3, Elem::U16);
    let t = k.flat_group();
    let z = k.u(0);
    let tn = k.ld(prm, z);
    let o = uge(&mut k, t, tn);
    k.return_if(o);
    let lid = k.local_id();
    let total = k.u(kvh * snr * hd);
    let step = k.u(256);
    k.for_(lid, total, step, |k, e| {
        let shd = k.u(snr * hd);
        let g = k.udiv(e, shd);
        let hdc = k.u(hd);
        let s = k.udiv(e, hdc);
        let snc = k.u(snr);
        let s = k.umod(s, snc);
        let d = k.umod(e, hdc);
        let ldv = k.u(vl.width as u32);
        let row = k.imul(t, ldv);
        let lo = k.u(vl.lam as u32);
        let la = k.iadd(row, lo);
        let la = k.iadd(la, g);
        let lam = k.ld(vp, la);
        let lam = bf(k, lam);
        let lam = k.sigmoid(lam);
        let lam = r16(k, lam);
        let grc = k.u(grp);
        let qhc = k.u(qh);
        let hb = k.imul(g, grc);
        let hs = k.iadd(hb, s);
        let hn = k.iadd(hb, snc);
        let tb = k.imul(t, qhc);
        let a1 = k.iadd(tb, hs);
        let a1 = k.imul(a1, hdc);
        let a1 = k.iadd(a1, d);
        let os = k.ld(ob, a1);
        let os = bf(k, os);
        let a2 = k.iadd(tb, hn);
        let a2 = k.imul(a2, hdc);
        let a2 = k.iadd(a2, d);
        let on = k.ld(ob, a2);
        let on = bf(k, on);
        let ln = k.fmul(lam, on);
        let ln = r16(k, ln);
        let v = k.fsub(os, ln);
        let v = r16(k, v);
        let go = k.u(vl.gate as u32);
        let ga = k.iadd(row, go);
        let ga = k.iadd(ga, e);
        let gt = k.ld(vp, ga);
        let gt = bf(k, gt);
        let gb = k.f(a.gate_bias);
        let gt = k.fadd(gt, gb);
        let gt = r16(k, gt);
        let sg_ = silu(k, gt);
        let sg_ = r16(k, sg_);
        let r = k.fmul(v, sg_);
        let r = rb(k, r);
        let oa = k.imul(t, total);
        let oa = k.iadd(oa, e);
        k.st(out, oa, r);
    });
    done("ol_tpa_out", k, 4)
}

/// The router's choice (OLALA.md §2.6), per row: `s = sigmoid(logit)`, the top k of `s + expert_bias` (ties to the lower
/// id), `p = bf16(s / (Σ s + 1e-20) · scaling)`. Bindings `params, logits (f32 [T][E]), expert_bias (f32 [E]), ids (u32
/// [T][k]), p (f32 [T][k])`; groups T, an invocation per expert.
pub fn moe_route(c: &OlalaConfig, sg: u32) -> Emitted {
    let (e, kk) = (c.moe.experts as u32, c.moe.top_k as u32);
    let wg = e.next_multiple_of(sg).max(sg);
    assert!(wg <= 1024 && kk <= 32);
    let nsg = wg / sg;
    let mut k = Kernel::new(wg, sg);
    let prm = k.buffer(0, Elem::U32);
    let lg = k.buffer(1, Elem::F32);
    let eb = k.buffer(2, Elem::F32);
    let ids = k.buffer(3, Elem::U32);
    let pb = k.buffer(4, Elem::F32);
    let ss = k.shared(wg, true);
    let bv = k.shared(nsg, true);
    let bi = k.shared(nsg, false);
    let top = k.shared(kk, false);
    let t = k.flat_group();
    let z = k.u(0);
    let tn = k.ld(prm, z);
    let o = uge(&mut k, t, tn);
    k.return_if(o);
    let ex = k.local_id();
    let ec = k.u(e);
    let live = k.ult(ex, ec);
    let exs = k.select_u(live, ex, z);
    let at = k.imul(t, ec);
    let at = k.iadd(at, exs);
    let l = k.ld(lg, at);
    let s = k.sigmoid(l);
    k.sst(ss, ex, s);
    let b = k.ld(eb, exs);
    let sel = k.fadd(s, b);
    let ninf = k.f(f32::NEG_INFINITY);
    let sel = k.select_f(live, sel, ninf);
    let selv = k.var_f32(sel);
    let lane = k.lane();
    let sgid = k.subgroup_id();
    for j in 0..kk {
        let cur = k.get(selv);
        let mv = k.sg_fmax(cur);
        let is = k.feq(cur, mv);
        let none = k.u(u32::MAX);
        let cand = k.select_u(is, ex, none);
        let ci = k.sg_umin(cand);
        let l0 = k.ieq(lane, z);
        k.if_(l0, |k| {
            k.sst(bv, sgid, mv);
            k.sst(bi, sgid, ci);
        });
        k.barrier();
        let first = k.ieq(ex, z);
        k.if_(first, |k| {
            let z = k.u(0);
            let bm0 = k.sld(bv, z);
            let bx0 = k.sld(bi, z);
            let bm = k.var_f32(bm0);
            let bx = k.var_u32(bx0);
            for i in 1..nsg {
                let ic = k.u(i);
                let v = k.sld(bv, ic);
                let x = k.sld(bi, ic);
                let m = k.get(bm);
                let xx = k.get(bx);
                let gt = k.fgt(v, m);
                let eq = k.feq(v, m);
                let lt = k.ult(x, xx);
                let tie = k.land(eq, lt);
                let take = k.lor(gt, tie);
                let nm = k.select_f(take, v, m);
                let nx = k.select_u(take, x, xx);
                k.set(bm, nm);
                k.set(bx, nx);
            }
            let jc = k.u(j);
            let x = k.get(bx);
            k.sst(top, jc, x);
        });
        k.barrier();
        let jc = k.u(j);
        let tj = k.sld(top, jc);
        let hit = k.ieq(ex, tj);
        let cur = k.get(selv);
        let nv = k.select_f(hit, ninf, cur);
        k.set(selv, nv);
    }
    let first = k.ieq(ex, z);
    k.if_(first, |k| {
        let mut sum = k.f(0.0);
        let mut sv = Vec::new();
        for j in 0..kk {
            let jc = k.u(j);
            let x = k.sld(top, jc);
            let s = k.sld(ss, x);
            sum = k.fadd(sum, s);
            sv.push((x, s));
        }
        let eps = k.f(1e-20);
        let den = k.fadd(sum, eps);
        let scf = k.f(c.moe.scaling);
        let kc = k.u(kk);
        let base = k.imul(t, kc);
        for (j, (x, s)) in sv.into_iter().enumerate() {
            let p = k.fdiv(s, den);
            let p = k.fmul(p, scf);
            let p = r16(k, p);
            let jc = k.u(j as u32);
            let at = k.iadd(base, jc);
            k.st(ids, at, x);
            k.st(pb, at, p);
        }
    });
    done(format!("ol_moe_route_{e}x{kk}"), k, 5)
}

/// The experts' outputs weighted and summed in increasing expert id (`index_add_` in f32), rounded once: `r = bf16(Σ
/// p_k·e_k)`. Bindings `params, ids, p, e (bf16 [T][k][latent]), r (bf16 [T][latent])`; groups T.
pub fn moe_combine(c: &OlalaConfig, sg: u32) -> Emitted {
    let (kk, lat) = (c.moe.top_k as u32, c.moe.latent as u32);
    let mut k = Kernel::new(128, sg);
    let prm = k.buffer(0, Elem::U32);
    let ids = k.buffer(1, Elem::U32);
    let pb = k.buffer(2, Elem::F32);
    let eo = k.buffer(3, Elem::U16);
    let r = k.buffer(4, Elem::U16);
    let ord = k.shared(kk, false);
    let t = k.flat_group();
    let z = k.u(0);
    let tn = k.ld(prm, z);
    let o = uge(&mut k, t, tn);
    k.return_if(o);
    let lid = k.local_id();
    let kc = k.u(kk);
    let base = k.imul(t, kc);
    let first = k.ieq(lid, z);
    k.if_(first, |k| {
        let idv: Vec<Word> = (0..kk)
            .map(|j| {
                let jc = k.u(j);
                let at = k.iadd(base, jc);
                k.ld(ids, at)
            })
            .collect();
        for a in 0..kk as usize {
            let mut rank = k.u(0);
            for b in 0..kk as usize {
                if a != b {
                    let lt = k.ult(idv[b], idv[a]);
                    let one = k.u(1);
                    let zero = k.u(0);
                    let inc = k.select_u(lt, one, zero);
                    rank = k.iadd(rank, inc);
                }
            }
            let ac = k.u(a as u32);
            k.sst(ord, rank, ac);
        }
    });
    k.barrier();
    let lc = k.u(lat);
    let step = k.u(128);
    k.for_(lid, lc, step, |k, i| {
        let mut acc = k.f(0.0);
        for j in 0..kk {
            let jc = k.u(j);
            let s = k.sld(ord, jc);
            let at = k.iadd(base, s);
            let p = k.ld(pb, at);
            let ea = k.imul(at, lc);
            let ea = k.iadd(ea, i);
            let ev = k.ld(eo, ea);
            let ev = bf(k, ev);
            acc = k.fma(ev, p, acc);
        }
        let ra = k.imul(t, lc);
        let ra = k.iadd(ra, i);
        let h = rb(k, acc);
        k.st(r, ra, h);
    });
    done(format!("ol_moe_combine_{kk}x{lat}"), k, 5)
}

/// Tiles of [`moe_sort`] for `pairs` (token, expert) pairs over `e` experts, `rt` rows a tile: each expert's rows
/// cut in tiles of `rt`, at most one partial tile per expert.
pub fn ex_tiles_max(pairs: u32, e: u32, rt: u32) -> u32 {
    pairs.min(e + pairs.div_ceil(rt)).max(1)
}

/// u32 words of the expert table for blocks of at most `tmax` rows: `[ntiles, (expert, start, rows) × tiles max,
/// order (pairs)]`.
pub fn ex_table_words(c: &OlalaConfig, tmax: u32, rt: u32) -> usize {
    let pairs = tmax * c.moe.top_k as u32;
    1 + 3 * ex_tiles_max(pairs, c.moe.experts as u32, rt) as usize + pairs as usize
}

/// The (token, expert) pairs of a block grouped by expert for [`gemm_ex`] (Metal's `moe_sort`): one workgroup; the
/// pairs' ids into workgroup memory, each expert's count (an invocation per expert, the pairs in order), then
/// invocation 0 lays the experts end to end in increasing id and cuts each into tiles of `rt` rows, then each expert's
/// pairs are written in increasing pair index (stable). Bindings `params (pairs = word 2), ids (u32 [pairs]), table`
/// ([`ex_table_words`]); one group.
pub fn moe_sort(c: &OlalaConfig, tmax: u32, rt: u32, sg: u32) -> Emitted {
    let (ne, kk) = (c.moe.experts as u32, c.moe.top_k as u32);
    let pmax = tmax * kk;
    let ord = 1 + 3 * ex_tiles_max(pmax, ne, rt);
    const TH: u32 = 256;
    let mut k = Kernel::new(TH, sg);
    let prm = k.buffer(0, Elem::U32);
    let ids = k.buffer(1, Elem::U32);
    let tab = k.buffer(2, Elem::U32);
    let is = k.shared(pmax, false);
    let cnt = k.shared(ne, false);
    let off = k.shared(ne, false);
    let two = k.u(2);
    let np = k.ld(prm, two);
    let lid = k.local_id();
    let step = k.u(TH);
    k.for_(lid, np, step, |k, i| {
        let v = k.ld(ids, i);
        k.sst(is, i, v);
    });
    k.barrier();
    let nec = k.u(ne);
    let z = k.u(0);
    let one = k.u(1);
    k.for_(lid, nec, step, |k, e| {
        let c = k.var_u32(z);
        k.for_(z, np, one, |k, i| {
            let v = k.sld(is, i);
            let m = k.ieq(v, e);
            let x = k.get(c);
            let x1 = k.iadd(x, one);
            let x = k.select_u(m, x1, x);
            k.set(c, x);
        });
        let x = k.get(c);
        k.sst(cnt, e, x);
    });
    k.barrier();
    let first = k.ieq(lid, z);
    k.if_(first, |k| {
        let o = k.var_u32(z);
        let nt = k.var_u32(z);
        k.for_(z, nec, one, |k, e| {
            let c = k.sld(cnt, e);
            let ov = k.get(o);
            k.sst(off, e, ov);
            let rtc = k.u(rt);
            k.for_(z, c, rtc, |k, s0| {
                let t = k.get(nt);
                let three = k.u(3);
                let at = k.imul(t, three);
                let at = k.iadd(at, one);
                k.st(tab, at, e);
                let a1 = k.iadd(at, one);
                let st = k.iadd(ov, s0);
                k.st(tab, a1, st);
                let a2 = k.iadd(a1, one);
                let rest = k.isub(c, s0);
                let rows = umin(k, rest, rtc);
                k.st(tab, a2, rows);
                let t1 = k.iadd(t, one);
                k.set(nt, t1);
            });
            let ov = k.iadd(ov, c);
            k.set(o, ov);
        });
        let t = k.get(nt);
        k.st(tab, z, t);
    });
    k.barrier();
    let ordc = k.u(ord);
    k.for_(lid, nec, step, |k, e| {
        let o = k.sld(off, e);
        let base = k.iadd(ordc, o);
        let j = k.var_u32(z);
        k.for_(z, np, one, |k, i| {
            let v = k.sld(is, i);
            let m = k.ieq(v, e);
            k.if_(m, |k| {
                let jv = k.get(j);
                let at = k.iadd(base, jv);
                k.st(tab, at, i);
                let j1 = k.iadd(jv, one);
                k.set(j, j1);
            });
        });
    });
    done(format!("ol_moe_sort_t{tmax}_r{rt}_{ne}x{kk}"), k, 3)
}

/// [`moe_sort`] with `Q = 1024 / E` invocations per expert (a workgroup of `E·Q`), each scanning one contiguous range
/// of the pairs four ids per load: counts per (range, expert), invocation 0 the same table, then each range's pairs of
/// its expert written after those of the earlier ranges. The same table word for word. Bindings and groups as
/// [`moe_sort`].
pub fn moe_sort_q(c: &OlalaConfig, tmax: u32, rt: u32, sg: u32) -> Emitted {
    let (ne, kk) = (c.moe.experts as u32, c.moe.top_k as u32);
    let pmax = tmax * kk;
    let ord = 1 + 3 * ex_tiles_max(pmax, ne, rt);
    let nq = (1024 / ne).max(1);
    let th = ne * nq;
    assert!(th <= 1024 && th.is_multiple_of(sg), "moe_sort_q: {ne} experts");
    let p4 = pmax.div_ceil(4 * nq) * nq;
    let mut k = Kernel::new(th, sg);
    let prm = k.buffer(0, Elem::U32);
    let ids = k.buffer(1, Elem::U32);
    let tab = k.buffer(2, Elem::U32);
    let is = k.shared_vec4(p4);
    let cq = k.shared(ne * nq, false);
    let off = k.shared(ne * nq, false);
    let two = k.u(2);
    let np = k.ld(prm, two);
    let lid = k.local_id();
    let step = k.u(th);
    let lim = k.u(p4 * 4);
    let z = k.u(0);
    let one = k.u(1);
    k.for_(lid, lim, step, |k, i| {
        let inr = k.ult(i, np);
        let sent = k.u(u32::MAX);
        let v = k.var_u32(sent);
        k.if_(inr, |k| {
            let x = k.ld(ids, i);
            k.set(v, x);
        });
        let x = k.get(v);
        let four = k.u(4);
        let i4 = k.udiv(i, four);
        let ic = k.umod(i, four);
        k.sst_comp(is, i4, ic, x);
    });
    k.barrier();
    let nec = k.u(ne);
    let e = k.umod(lid, nec);
    let q = k.udiv(lid, nec);
    let lq = k.u(p4 / nq);
    let v0 = k.imul(q, lq);
    let v1 = k.iadd(v0, lq);
    let cnt = k.var_u32(z);
    k.for_(v0, v1, one, |k, i4| {
        let w = k.sld(is, i4);
        for cpt in 0..4 {
            let id = k.comp(w, cpt);
            let m = k.ieq(id, e);
            let x = k.get(cnt);
            let x1 = k.iadd(x, one);
            let x = k.select_u(m, x1, x);
            k.set(cnt, x);
        }
    });
    let x = k.get(cnt);
    k.sst(cq, lid, x);
    k.barrier();
    let first = k.ieq(lid, z);
    k.if_(first, |k| {
        let o = k.var_u32(z);
        let nt = k.var_u32(z);
        k.for_(z, nec, one, |k, e| {
            let ov = k.get(o);
            // Each range's start inside the expert's run, then the expert's count.
            let c = k.var_u32(z);
            for qq in 0..nq {
                let at = k.u(qq * ne);
                let at = k.iadd(at, e);
                let cv = k.get(c);
                let st = k.iadd(ov, cv);
                k.sst(off, at, st);
                let n = k.sld(cq, at);
                let cv = k.iadd(cv, n);
                k.set(c, cv);
            }
            let c = k.get(c);
            let rtc = k.u(rt);
            k.for_(z, c, rtc, |k, s0| {
                let t = k.get(nt);
                let three = k.u(3);
                let at = k.imul(t, three);
                let at = k.iadd(at, one);
                k.st(tab, at, e);
                let a1 = k.iadd(at, one);
                let st = k.iadd(ov, s0);
                k.st(tab, a1, st);
                let a2 = k.iadd(a1, one);
                let rest = k.isub(c, s0);
                let rows = umin(k, rest, rtc);
                k.st(tab, a2, rows);
                let t1 = k.iadd(t, one);
                k.set(nt, t1);
            });
            let ov = k.iadd(ov, c);
            k.set(o, ov);
        });
        let t = k.get(nt);
        k.st(tab, z, t);
    });
    k.barrier();
    let ordc = k.u(ord);
    let o = k.sld(off, lid);
    let base = k.iadd(ordc, o);
    let j = k.var_u32(base);
    k.for_(v0, v1, one, |k, i4| {
        let w = k.sld(is, i4);
        for cpt in 0..4 {
            let id = k.comp(w, cpt);
            let m = k.ieq(id, e);
            k.if_(m, |k| {
                let four = k.u(4);
                let i = k.imul(i4, four);
                let cc = k.u(cpt);
                let i = k.iadd(i, cc);
                let jv = k.get(j);
                k.st(tab, jv, i);
                let one = k.u(1);
                let j1 = k.iadd(jv, one);
                k.set(j, j1);
            });
        }
    });
    done(format!("ol_moe_sort_q_t{tmax}_r{rt}_{ne}x{kk}"), k, 3)
}

/// The experts' projections of a block by tiles, the pairs grouped by expert ([`moe_sort`]): a workgroup of 256 per
/// tile of `rt` pairs of one expert × 64 outputs, K by steps of 16 through workgroup memory (widened to f32), each
/// output's sum over k in order by `fma` (as [`gemm`]); pair `i`'s input is row `i / xdiv` of x, its output row `i`
/// of y. W bf16 `[E][N][K]`. Bindings `params, x (bf16), W, y (bf16 [pairs][N]), table`; groups `tiles max · ⌈N / 64⌉`
/// ([`ex_tiles_max`]), the groups past the table's tiles return.
#[allow(clippy::too_many_arguments)]
pub fn gemm_ex(c: &OlalaConfig, kdim: u32, n: u32, tmax: u32, rt: u32, epi: Epi, xdiv: u32, sg: u32) -> Emitted {
    assert!(kdim.is_multiple_of(16), "gemm_ex: K = {kdim} is not a multiple of 16");
    assert!(matches!(rt, 8 | 16 | 32 | 64), "gemm_ex: {rt} rows a tile");
    let (ne, kk) = (c.moe.experts as u32, c.moe.top_k as u32);
    let ord = 1 + 3 * ex_tiles_max(tmax * kk, ne, rt);
    let rth = rt.min(16);
    let cth = 256 / rth;
    let ri = rt / rth;
    let cj = GT / cth;
    let mut k = Kernel::new(256, sg);
    let _p = k.buffer(0, Elem::U32);
    let x = k.buffer(1, Elem::U32);
    let w = k.buffer(2, Elem::U32);
    let y = k.buffer(3, Elem::U16);
    let tab = k.buffer(4, Elem::U32);
    let a_s = k.shared(16 * rt, true);
    let b_s = k.shared(16 * GT, true);
    let g = k.flat_group();
    let nt = k.u(n.div_ceil(GT));
    let mt = k.udiv(g, nt);
    let ntile = k.umod(g, nt);
    let z = k.u(0);
    let ntl = k.ld(tab, z);
    let out = uge(&mut k, mt, ntl);
    k.return_if(out);
    let three = k.u(3);
    let one = k.u(1);
    let te = k.imul(mt, three);
    let te = k.iadd(te, one);
    let e = k.ld(tab, te);
    let te1 = k.iadd(te, one);
    let start = k.ld(tab, te1);
    let te2 = k.iadd(te1, one);
    let rows = k.ld(tab, te2);
    let ordc = k.u(ord);
    let obase = k.iadd(ordc, start);
    let gt = k.u(GT);
    let n0 = k.imul(ntile, gt);
    let lid = k.local_id();
    let four = k.u(4);
    let lr = k.udiv(lid, four);
    let lc = k.umod(lid, four);
    let lc = k.imul(lc, four);
    // x: invocations lr < rt load row lr of the tile (its pair's input row)
    let rtc = k.u(rt);
    let xl = k.ult(lr, rtc);
    let xr_in = k.ult(lr, rows);
    let xin = k.land(xl, xr_in);
    let lr_c = k.select_u(xin, lr, z);
    let oa = k.iadd(obase, lr_c);
    let pair = k.ld(tab, oa);
    let xd = k.u(xdiv);
    let xrow = k.udiv(pair, xd);
    let wr = k.iadd(n0, lr);
    let nc = k.u(n);
    let win = k.ult(wr, nc);
    let enk = k.u(n * kdim);
    let wbase = k.imul(e, enk);
    let cthc = k.u(cth);
    let tx = k.umod(lid, cthc);
    let ty = k.udiv(lid, cthc);
    let acc = vars(&mut k, (ri * cj) as usize);
    let kc = k.u(kdim);
    let sixteen = k.u(16);
    k.for_(z, kc, sixteen, |k, k0| {
        let col = k.iadd(k0, lc);
        let xv = vars(k, 4);
        k.if_(xin, |k| {
            let kcc = k.u(kdim);
            let at = k.imul(xrow, kcc);
            let at = k.iadd(at, col);
            let one = k.u(1);
            let wa = k.shr(at, one);
            let w0 = k.ld(x, wa);
            let wb = k.iadd(wa, one);
            let w1 = k.ld(x, wb);
            let v = [bf(k, w0), bf_hi(k, w0), bf(k, w1), bf_hi(k, w1)];
            for (i, &vv) in v.iter().enumerate() {
                k.set(xv[i], vv);
            }
        });
        let wv = vars(k, 4);
        k.if_(win, |k| {
            let kcc = k.u(kdim);
            let at = k.imul(wr, kcc);
            let at = k.iadd(at, col);
            let at = k.iadd(at, wbase);
            let one = k.u(1);
            let wa = k.shr(at, one);
            let w0 = k.ld(w, wa);
            let wb = k.iadd(wa, one);
            let w1 = k.ld(w, wb);
            let v = [bf(k, w0), bf_hi(k, w0), bf(k, w1), bf_hi(k, w1)];
            for (i, &vv) in v.iter().enumerate() {
                k.set(wv[i], vv);
            }
        });
        k.if_(xl, |k| {
            for i in 0..4u32 {
                let kk = k.u(i);
                let kk = k.iadd(lc, kk);
                let rtc = k.u(rt);
                let at = k.imul(kk, rtc);
                let at = k.iadd(at, lr);
                let a = k.get(xv[i as usize]);
                k.sst(a_s, at, a);
            }
        });
        for i in 0..4u32 {
            let kk = k.u(i);
            let kk = k.iadd(lc, kk);
            let gtc = k.u(GT);
            let at = k.imul(kk, gtc);
            let at = k.iadd(at, lr);
            let b = k.get(wv[i as usize]);
            k.sst(b_s, at, b);
        }
        k.barrier();
        for kq in 0..16u32 {
            let mut av = Vec::new();
            let mut bv = Vec::new();
            for i in 0..ri {
                let o = k.u(kq * rt + rth * i);
                let at = k.iadd(ty, o);
                av.push(k.sld(a_s, at));
            }
            for j in 0..cj {
                let o = k.u(kq * GT + cth * j);
                let at = k.iadd(tx, o);
                bv.push(k.sld(b_s, at));
            }
            for i in 0..ri as usize {
                for j in 0..cj as usize {
                    let c = k.get(acc[i * cj as usize + j]);
                    let s = k.fma(av[i], bv[j], c);
                    k.set(acc[i * cj as usize + j], s);
                }
            }
        }
        k.barrier();
    });
    for i in 0..ri {
        let oi = k.u(rth * i);
        let row = k.iadd(ty, oi);
        let r_in = k.ult(row, rows);
        let row_c = k.select_u(r_in, row, z);
        let oa = k.iadd(obase, row_c);
        let pr = k.ld(tab, oa);
        for j in 0..cj {
            let oj = k.u(cth * j);
            let col = k.iadd(n0, tx);
            let col = k.iadd(col, oj);
            let c_in = k.ult(col, nc);
            let both = k.land(r_in, c_in);
            let s = k.get(acc[(i * cj + j) as usize]);
            k.if_(both, |k| {
                let at = k.imul(pr, nc);
                let at = k.iadd(at, col);
                epilogue(k, y, at, s, false, epi);
            });
        }
    }
    let name = format!("ol_gemm_ex_{kdim}x{n}_t{tmax}_r{rt}_x{xdiv}{}", if epi == Epi::Relu2 { "_relu2" } else { "" });
    done(name, k, 5)
}

/// The experts of a block as [`linear`] with the pairs grouped by expert ([`moe_sort`]): a subgroup per (tile of `rt`
/// pairs of one expert, output), each lane's eight weights loaded once (`uvec4`) for the tile's `rt` rows, then a
/// subgroup sum per row. The same sums in the same order as [`linear`] with `experts` (the per-pair witness): the same
/// bits, the weights read once per tile instead of once per pair. Bindings `params, x (bf16), W (bf16 [E][N][K]), y (bf16
/// [pairs][N]), table`; groups `tiles max · ⌈N / LIN_ROWS⌉`.
#[allow(clippy::too_many_arguments)]
pub fn linear_ex(c: &OlalaConfig, kdim: u32, n: u32, tmax: u32, rt: u32, epi: Epi, xdiv: u32, sg: u32) -> Emitted {
    linear_ex_w(c, kdim, n, tmax, rt, epi, xdiv, false, sg)
}

/// Pairs per tile of [`ex_cm`] (the cooperative matrix's 16 rows): its [`moe_sort`] table is built with this `rt`.
pub const EX_CM_RT: u32 = 16;

/// The grouped experts on bf16 cooperative matrices (as [`gemm_cm`]): a workgroup of four subgroups per (tile of up to 16
/// pairs of one expert, [`moe_sort`] with `rt` = [`EX_CM_RT`], 64 outputs), each subgroup 16 outputs; the tile's x rows
/// gathered into workgroup memory (zeros past its rows), K by 32; Q4 weights `d·q` as hi + lo bf16 (exact), bf16 weights
/// exact; f32 accumulation; the accumulators through workgroup memory to the guarded epilogue (bf16, ReLU²) of each pair's
/// row. Bindings as [`linear_ex_w`]; groups `tiles max · ⌈N / 64⌉`.
#[allow(clippy::too_many_arguments)]
pub fn ex_cm(c: &OlalaConfig, kdim: u32, n: u32, tmax: u32, epi: Epi, xdiv: u32, q4: bool, sg: u32) -> Emitted {
    use crate::spv::CoopElem;
    assert!(kdim.is_multiple_of(32), "ex_cm: K = {kdim} is not a multiple of 32");
    let rt = EX_CM_RT;
    let (ne, kk) = (c.moe.experts as u32, c.moe.top_k as u32);
    let so = q4.then(|| q4_so_words(ne as usize * n as usize, kdim as usize));
    let ord = 1 + 3 * ex_tiles_max(tmax * kk, ne, rt);
    let threads = 4 * sg;
    let bn = 64u32;
    let mut k = Kernel::new(threads, sg);
    let _p = k.buffer(0, Elem::U32);
    let x = k.buffer(1, Elem::UVec4);
    let w = k.buffer(2, if q4 { Elem::U32 } else { Elem::UVec4 });
    let y = k.buffer(3, Elem::U16);
    let tab = k.buffer(4, Elem::U32);
    let rs = 5u32;
    let a_s = k.shared_vec4(rt * rs);
    let b_s = k.shared_vec4(bn * rs);
    let bl_s = q4.then(|| k.shared_vec4(bn * rs));
    let cs = bn + 4;
    let c_s = k.shared(rt * cs, true);
    let pr_s = k.shared(rt, false);
    let g = k.flat_group();
    let nb = k.u(n.div_ceil(bn));
    let mt = k.udiv(g, nb);
    let blk = k.umod(g, nb);
    let z = k.u(0);
    let ntl = k.ld(tab, z);
    let out = uge(&mut k, mt, ntl);
    k.return_if(out);
    let three = k.u(3);
    let one = k.u(1);
    let two = k.u(2);
    let te = k.imul(mt, three);
    let te = k.iadd(te, one);
    let e = k.ld(tab, te);
    let te1 = k.iadd(te, one);
    let start = k.ld(tab, te1);
    let te2 = k.iadd(te1, one);
    let rows = k.ld(tab, te2);
    let ordc = k.u(ord);
    let obase = k.iadd(ordc, start);
    let lid = k.local_id();
    let sgid = k.subgroup_id();
    let bnc = k.u(bn);
    let n0 = k.imul(blk, bnc);
    let nc = k.u(n);
    let k8 = k.u(kdim / 8);
    let rsc = k.u(rs);
    // the tile's pairs
    let rtc = k.u(rt);
    let isp = k.ult(lid, rtc);
    k.if_(isp, |k| {
        let inr = k.ult(lid, rows);
        let rcl = k.select_u(inr, lid, z);
        let at = k.iadd(obase, rcl);
        let pr = k.ld(tab, at);
        k.sst(pr_s, lid, pr);
    });
    k.barrier();
    let ta = k.coopmat_type(CoopElem::Bf16, 16, 16, 0);
    let tb = k.coopmat_type(CoopElem::Bf16, 16, 16, 1);
    let tc = k.coopmat_type(CoopElem::F32, 16, 16, 2);
    let zc = k.coopmat_zero(tc);
    let acc = k.var_of(tc, zc);
    let kc = k.u(kdim);
    let step = k.u(32);
    let zv = k.uvec4([z; 4]);
    let per = k.u(n);
    let erow = k.imul(e, per);
    k.for_(z, kc, step, |k, k0| {
        let c3 = k.u(3);
        let k08 = k.shr(k0, c3);
        // x: the tile's rows × 4 uvec4
        let lim = k.u(rt * 4);
        let ok_e = k.ult(lid, lim);
        k.if_(ok_e, |k| {
            let r = k.shr(lid, two);
            let c3 = k.u(3);
            let c = k.and(lid, c3);
            let inr = k.ult(r, rows);
            let v = k.var_uvec4(zv);
            k.if_(inr, |k| {
                let pr = k.sld(pr_s, r);
                let xd = k.u(xdiv);
                let xr = k.udiv(pr, xd);
                let at = k.imul(xr, k8);
                let at = k.iadd(at, k08);
                let at = k.iadd(at, c);
                let xv = k.ld(x, at);
                k.set(v, xv);
            });
            let sa = k.imul(r, rsc);
            let sa = k.iadd(sa, c);
            let vv = k.get(v);
            k.sst(a_s, sa, vv);
        });
        for i in 0..(bn * 4).div_ceil(threads) {
            let ei = k.u(i * threads);
            let ei = k.iadd(lid, ei);
            let lim = k.u(bn * 4);
            let ok_e = k.ult(ei, lim);
            k.if_(ok_e, |k| {
                let r = k.shr(ei, two);
                let c3 = k.u(3);
                let c = k.and(ei, c3);
                let col = k.iadd(n0, r);
                let inn = k.ult(col, nc);
                let v = k.var_uvec4(zv);
                let vl = bl_s.map(|_| k.var_uvec4(zv));
                k.if_(inn, |k| {
                    let wr = k.iadd(erow, col);
                    let at = k.imul(wr, k8);
                    let at = k.iadd(at, k08);
                    let at = k.iadd(at, c);
                    match so {
                        None => {
                            let wv = k.ld(w, at);
                            k.set(v, wv);
                        }
                        Some(so) => {
                            let f = q4_word8(k, w, so, at);
                            let (hv, lv) = split_hi_lo(k, &f);
                            k.set(v, hv);
                            k.set(vl.unwrap(), lv);
                        }
                    }
                });
                let sa = k.imul(r, rsc);
                let sa = k.iadd(sa, c);
                let vv = k.get(v);
                k.sst(b_s, sa, vv);
                if let (Some(bl), Some(vl)) = (bl_s, vl) {
                    let lv = k.get(vl);
                    k.sst(bl, sa, lv);
                }
            });
        }
        k.barrier();
        for kk2 in 0..2u32 {
            let ko = k.u(kk2 * 2);
            let a = k.coop_load_shared(ta, a_s, ko, false, rs);
            let c16 = k.u(16);
            let r = k.imul(sgid, c16);
            let at = k.imul(r, rsc);
            let at = k.iadd(at, ko);
            let b = k.coop_load_shared(tb, b_s, at, true, rs);
            let mut cv = k.get(acc);
            if let Some(bl) = bl_s {
                let blv = k.coop_load_shared(tb, bl, at, true, rs);
                cv = k.coop_muladd(tc, a, blv, cv);
            }
            cv = k.coop_muladd(tc, a, b, cv);
            k.set(acc, cv);
        }
        k.barrier();
    });
    let c16 = k.u(16);
    let col0 = k.imul(sgid, c16);
    let v = k.get(acc);
    k.coop_store_shared(c_s, col0, v, cs);
    k.barrier();
    let total = k.u(rt * bn);
    let tcc = k.u(threads);
    let csc = k.u(cs);
    k.for_(lid, total, tcc, |k, ei| {
        let r = k.udiv(ei, bnc);
        let cc = k.umod(ei, bnc);
        let col = k.iadd(n0, cc);
        let r_in = k.ult(r, rows);
        let c_in = k.ult(col, nc);
        let both = k.land(r_in, c_in);
        k.if_(both, |k| {
            let sa = k.imul(r, csc);
            let sa = k.iadd(sa, cc);
            let s = k.sld(c_s, sa);
            let pr = k.sld(pr_s, r);
            let at = k.imul(pr, nc);
            let at = k.iadd(at, col);
            epilogue(k, y, at, s, false, epi);
        });
    });
    done(format!("ol_ex_cm_{kdim}x{n}_t{tmax}{}{}_x{xdiv}", if epi == Epi::Relu2 { "_relu2" } else { "" }, if q4 { "_q4" } else { "" }), k, 5)
}

/// Eight f32 weights `d·q` (≤ 14 significant bits) as two `uvec4` of bf16: hi = bf16(v), lo = v − hi (exact).
fn split_hi_lo(k: &mut Kernel, f: &[Word]) -> (Word, Word) {
    let mut hi = Vec::with_capacity(8);
    let mut lo = Vec::with_capacity(8);
    for &fv in f {
        let h = r16(k, fv);
        let l = k.fsub(fv, h);
        hi.push(k.f_to_bits(h));
        let l = r16(k, l);
        lo.push(k.f_to_bits(l));
    }
    let pack = |k: &mut Kernel, b: &[Word]| {
        let sixteen = k.u(16);
        let mask = k.u(0xffff_0000);
        let c: Vec<Word> = (0..4)
            .map(|j| {
                let a = k.shr(b[2 * j], sixteen);
                let h = k.and(b[2 * j + 1], mask);
                k.or(a, h)
            })
            .collect();
        k.uvec4([c[0], c[1], c[2], c[3]])
    };
    let hv = pack(k, &hi);
    let lv = pack(k, &lo);
    (hv, lv)
}

/// [`linear_ex`] with Q4_0 weights when `q4` (`vk::quant::quantize_q4`'s bytes of the `[E·N][K]` matrix): the same bits as
/// [`linear_w`] with Q4 per pair.
#[allow(clippy::too_many_arguments)]
pub fn linear_ex_w(c: &OlalaConfig, kdim: u32, n: u32, tmax: u32, rt: u32, epi: Epi, xdiv: u32, q4: bool, sg: u32) -> Emitted {
    linear_ex_w_mixed(c, kdim, n, tmax, rt, epi, xdiv, q4, sg, 0)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn linear_ex_w_mixed(c: &OlalaConfig, kdim: u32, n: u32, tmax: u32, rt: u32, epi: Epi, xdiv: u32, q4: bool, sg: u32, g8: u32) -> Emitted {
    assert!(kdim.is_multiple_of(8), "linear_ex: K = {kdim} is not a multiple of 8");
    assert!(!q4 || kdim.is_multiple_of(32), "linear_ex: Q4 needs K = {kdim} a multiple of 32");
    let (ne, kk) = (c.moe.experts as u32, c.moe.top_k as u32);
    let so = q4.then(|| q4_so_words(ne as usize * n as usize, kdim as usize));
    let ord = 1 + 3 * ex_tiles_max(tmax * kk, ne, rt);
    let mut k = Kernel::new(LIN_ROWS * sg, sg);
    let _p = k.buffer(0, Elem::U32);
    let x = k.buffer(1, Elem::UVec4);
    let w = k.buffer(2, if q4 { Elem::U32 } else { Elem::UVec4 });
    let y = k.buffer(3, Elem::U16);
    let tab = k.buffer(4, Elem::U32);
    let g = k.flat_group();
    let nb = k.u(n.div_ceil(LIN_ROWS));
    let mt = k.udiv(g, nb);
    let blk = k.umod(g, nb);
    let z = k.u(0);
    let ntl = k.ld(tab, z);
    let out = uge(&mut k, mt, ntl);
    k.return_if(out);
    let three = k.u(3);
    let one = k.u(1);
    let te = k.imul(mt, three);
    let te = k.iadd(te, one);
    let e = k.ld(tab, te);
    let te1 = k.iadd(te, one);
    let start = k.ld(tab, te1);
    let te2 = k.iadd(te1, one);
    let rows = k.ld(tab, te2);
    let ordc = k.u(ord);
    let obase = k.iadd(ordc, start);
    let sgid = k.subgroup_id();
    let lr = k.u(LIN_ROWS);
    let nn = k.imul(blk, lr);
    let nn = k.iadd(nn, sgid);
    let nc = k.u(n);
    let live = k.ult(nn, nc);
    let k8 = k.u(kdim / 8);
    // each row's pair (clamped to the tile's first past its rows) and x base
    let mut pairs = Vec::new();
    let mut xbase = Vec::new();
    let mut rin = Vec::new();
    for r in 0..rt {
        let rc = k.u(r);
        let inr = k.ult(rc, rows);
        let rcl = k.select_u(inr, rc, z);
        let at = k.iadd(obase, rcl);
        let pr = k.ld(tab, at);
        let xd = k.u(xdiv);
        let xr = k.udiv(pr, xd);
        xbase.push(k.imul(xr, k8));
        pairs.push(pr);
        rin.push(inr);
    }
    k.if_(live, |k| {
        let lane = k.lane();
        let per = k.u(n * kdim / 8);
        let eb = k.imul(e, per);
        let wr = k.imul(nn, k8);
        let wrow = k.iadd(eb, wr);
        let acc = vars(k, rt as usize);
        let sgc = k.u(sg);
        k.for_(lane, k8, sgc, |k, j| {
            let wa = k.iadd(wrow, j);
            let ws = match so {
                Some(_) if g8 != 0 => {
                    let three = k.u(3);
                    let at = k.shl(wa, three);
                    q8_values(k, w, at, ne * n * kdim, g8, 8)
                }
                Some(so) => q4_word8(k, w, so, wa),
                None => {
                    let wv = k.ld(w, wa);
                    let mut ws = Vec::with_capacity(8);
                    for c in 0..4 {
                        let wd = k.comp(wv, c);
                        let lo = bf(k, wd);
                        let hi = bf_hi(k, wd);
                        ws.push(lo);
                        ws.push(hi);
                    }
                    ws
                }
            };
            for r in 0..rt as usize {
                let xa = k.iadd(xbase[r], j);
                let xv = k.ld(x, xa);
                let mut a = k.get(acc[r]);
                for c in 0..4 {
                    let wd = k.comp(xv, c);
                    let lo = bf(k, wd);
                    let hi = bf_hi(k, wd);
                    a = k.fma(ws[2 * c as usize], lo, a);
                    a = k.fma(ws[2 * c as usize + 1], hi, a);
                }
                k.set(acc[r], a);
            }
        });
        let zero = k.u(0);
        let first = k.ieq(lane, zero);
        for r in 0..rt as usize {
            let a = k.get(acc[r]);
            let s = k.sg_fadd(a);
            let wr = k.land(first, rin[r]);
            k.if_(wr, |k| {
                let at = k.imul(pairs[r], nc);
                let at = k.iadd(at, nn);
                epilogue(k, y, at, s, false, epi);
            });
        }
    });
    let name = format!("ol_lin_ex_{kdim}x{n}_t{tmax}_r{rt}_x{xdiv}{}{}", if epi == Epi::Relu2 { "_relu2" } else { "" }, if g8 != 0 { "_q8" } else if q4 { "_q4" } else { "" });
    done(name, k, 5)
}

fn h16_step_scale(k: &mut Kernel, xv: Word) -> (Word, Word) {
    let mut m = k.u(0);
    for q in 0..4 {
        let wd = k.comp(xv, q);
        let m7 = k.u(0x7fff);
        let lo = k.and(wd, m7);
        let sixteen = k.u(16);
        let hi = k.shr(wd, sixteen);
        let hi = k.and(hi, m7);
        for h in [lo, hi] {
            let gt = k.ult(m, h);
            m = k.select_u(gt, h, m);
        }
    }
    let sixteen = k.u(16);
    let mb = k.shl(m, sixteen);
    let mf = k.bits_to_f(mb);
    let gm = k.sg_fmax_clustered(mf, 4);
    let gb = k.f_to_bits(gm);
    let c23 = k.u(23);
    let ex = k.shr(gb, c23);
    let ff = k.u(0xff);
    let ex = k.and(ex, ff);
    let c15 = k.u(15);
    let small = k.ult(ex, c15);
    let ex = k.select_u(small, c15, ex);
    let c268 = k.u(268);
    let es = k.isub(c268, ex);
    let c254 = k.u(254);
    let ei = k.isub(c254, es);
    let sb = k.shl(es, c23);
    let ib = k.shl(ei, c23);
    (k.bits_to_f(sb), k.bits_to_f(ib))
}

fn bf16x8_to_f16(k: &mut Kernel, v: Word, s: Option<Word>) -> Word {
    let sixteen = k.u(16);
    let mask = k.u(0xffff_0000);
    let w: Vec<Word> = (0..4)
        .map(|q| {
            let wd = k.comp(v, q);
            let lo = k.shl(wd, sixteen);
            let hi = k.and(wd, mask);
            let mut lo = k.bits_to_f(lo);
            let mut hi = k.bits_to_f(hi);
            if let Some(s) = s {
                lo = k.fmul(lo, s);
                hi = k.fmul(hi, s);
            }
            k.pack_half2(lo, hi)
        })
        .collect();
    k.uvec4([w[0], w[1], w[2], w[3]])
}

fn q4_codes_f16(k: &mut Kernel, word: Word) -> Word {
    let qb: Vec<Word> = (0..8u32)
        .map(|cc| {
            let sh = k.u(8 * (cc % 4) + 4 * (cc / 4));
            let q = k.shr(word, sh);
            let m = k.u(15);
            let q = k.and(q, m);
            let eight = k.u(8);
            let q = k.xor(q, eight);
            let q = k.isub(q, eight);
            k.s2f(q)
        })
        .collect();
    let cw: Vec<Word> = (0..4).map(|j| k.pack_half2(qb[2 * j], qb[2 * j + 1])).collect();
    k.uvec4([cw[0], cw[1], cw[2], cw[3]])
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_cm_h_mixed(kdim: u32, n: u32, slot: u32, y_f32: bool, epi: Epi, q4: bool, yw: Option<(u32, u32)>, wn: u32, sg: u32, g8: u32) -> Emitted {
    assert!(g8 == 0 || (q4 && matches!(g8, 32 | 64)));
    use crate::spv::CoopElem;
    assert!(kdim.is_multiple_of(32), "gemm_cm_h: K = {kdim} is not a multiple of 32");
    let so = q4.then(|| q4_so_words(n as usize, kdim as usize));
    let threads = 4 * sg;
    assert!(sg.is_multiple_of(4) && (CM_BM * 4).is_multiple_of(threads), "gemm_cm_h: subgroup {sg}");
    let bn = gemm_cm_bn(wn);
    let mut k = Kernel::new(threads, sg);
    let p = k.buffer(0, Elem::U32);
    let x = k.buffer(1, Elem::UVec4);
    let w = k.buffer(2, if q4 { Elem::U32 } else { Elem::UVec4 });
    let y = k.buffer(3, if y_f32 { Elem::F32 } else { Elem::U16 });
    let rs = 5u32;
    let a_s = k.shared_vec4(CM_BM * rs);
    let b_s = k.shared_vec4(bn * rs);
    // the inverse power of two of each row for this step, replicated over 16 columns (row-major, stride 16)
    let ivm_s = k.shared(CM_BM * 16, true);
    // Q4: the block scale of each output, replicated over the 16 rows of an accumulator (row-major, stride bn)
    let ds_s = q4.then(|| k.shared(16 * bn, true));
    let cs = bn + 4;
    let c_s = k.shared(CM_BM * cs, true);
    let g = k.flat_group();
    let nt = k.u(n.div_ceil(bn));
    let mt = k.udiv(g, nt);
    let ntile = k.umod(g, nt);
    let sl = k.u(slot);
    let rows = k.ld(p, sl);
    let bmc = k.u(CM_BM);
    let m0 = k.imul(mt, bmc);
    let out = uge(&mut k, m0, rows);
    k.return_if(out);
    let bnc = k.u(bn);
    let n0 = k.imul(ntile, bnc);
    let lid = k.local_id();
    let sgid = k.subgroup_id();
    let one = k.u(1);
    let two = k.u(2);
    let zero = k.u(0);
    let wm = k.shr(sgid, one);
    let wnn = k.and(sgid, one);
    let c32 = k.u(32);
    let rbase = k.imul(wm, c32);
    let c16wn = k.u(16 * wn);
    let cbase = k.imul(wnn, c16wn);
    let nc = k.u(n);
    let k8 = k.u(kdim / 8);
    let rsc = k.u(rs);
    let ta = k.coopmat_type(CoopElem::F16, 16, 16, 0);
    let tb = k.coopmat_type(CoopElem::F16, 16, 16, 1);
    let tc = k.coopmat_type(CoopElem::F32, 16, 16, 2);
    let z = k.coopmat_zero(tc);
    let acc: Vec<Var> = (0..2 * wn).map(|_| k.var_of(tc, z)).collect();
    let kc = k.u(kdim);
    let step = k.u(32);
    let zv = k.uvec4([zero; 4]);
    k.for_(zero, kc, step, |k, k0| {
        let cst = k.u(3);
        let k08 = k.shr(k0, cst);
        // x: 64 rows × 4 uvec4; the four lanes of a row (consecutive) share the largest |x| of its 32
        for i in 0..(CM_BM * 4) / threads {
            let e = k.u(i * threads);
            let e = k.iadd(lid, e);
            let r = k.shr(e, two);
            let cst = k.u(3);
            let c = k.and(e, cst);
            let row = k.iadd(m0, r);
            let inr = k.ult(row, rows);
            let v = k.var_uvec4(zv);
            k.if_(inr, |k| {
                let at = k.imul(row, k8);
                let at = k.iadd(at, k08);
                let at = k.iadd(at, c);
                let xv = k.ld(x, at);
                k.set(v, xv);
            });
            let xv = k.get(v);
            let (sf, ivf) = h16_step_scale(k, xv);
            let hv = bf16x8_to_f16(k, xv, Some(sf));
            let sa = k.imul(r, rsc);
            let sa = k.iadd(sa, c);
            k.sst(a_s, sa, hv);
            let c16 = k.u(16);
            let ia = k.imul(r, c16);
            let c4 = k.u(4);
            let cc = k.imul(c, c4);
            let ia = k.iadd(ia, cc);
            for q in 0..4u32 {
                let o = k.u(q);
                let o = k.iadd(ia, o);
                k.sst(ivm_s, o, ivf);
            }
        }
        // W: bn rows (outputs) × 4 uvec4
        for i in 0..(bn * 4).div_ceil(threads) {
            let e = k.u(i * threads);
            let e = k.iadd(lid, e);
            let lim = k.u(bn * 4);
            let ok_e = k.ult(e, lim);
            k.if_(ok_e, |k| {
                let r = k.shr(e, two);
                let cst = k.u(3);
                let c = k.and(e, cst);
                let col = k.iadd(n0, r);
                let inn = k.ult(col, nc);
                let v = k.var_uvec4(zv);
                k.if_(inn, |k| {
                    let at = k.imul(col, k8);
                    let at = k.iadd(at, k08);
                    let at = k.iadd(at, c);
                    let hv = if g8 != 0 {
                        q8_codes_f16(k, w, at)
                    } else {
                        let wv = k.ld(w, at);
                        if q4 { q4_codes_f16(k, wv) } else { bf16x8_to_f16(k, wv, None) }
                    };
                    k.set(v, hv);
                });
                let sa = k.imul(r, rsc);
                let sa = k.iadd(sa, c);
                let vv = k.get(v);
                k.sst(b_s, sa, vv);
                if let (Some(ds), Some(so)) = (ds_s, so) {
                    // the first word of the block writes its scale (0 past the outputs)
                    let first = k.ieq(c, zero);
                    k.if_(first, |k| {
                        let fz = k.f(0.0);
                        let dv = k.var_f32(fz);
                        k.if_(inn, |k| {
                            let at = k.imul(col, k8);
                            let at = k.iadd(at, k08);
                            let d = if g8 != 0 {
                                let three = k.u(3);
                                let first = k.shl(at, three);
                                q8_scale(k, w, first, n * kdim, g8)
                            } else {
                                let two_ = k.u(2);
                                let bi = k.shr(at, two_);
                                q4_scale(k, w, so, bi)
                            };
                            k.set(dv, d);
                        });
                        let d = k.get(dv);
                        for q in 0..16u32 {
                            let o = k.u(q * bn);
                            let o = k.iadd(o, r);
                            k.sst(ds, o, d);
                        }
                    });
                }
            });
        }
        k.barrier();
        let blk: Vec<Var> = (0..2 * wn).map(|_| k.var_of(tc, z)).collect();
        for kk in 0..2u32 {
            let ko = k.u(kk * 2);
            let a: Vec<Word> = (0..2u32)
                .map(|i| {
                    let cst = k.u(16 * i);
                    let r = k.iadd(rbase, cst);
                    let at = k.imul(r, rsc);
                    let at = k.iadd(at, ko);
                    k.coop_load_shared(ta, a_s, at, false, rs)
                })
                .collect();
            for j in 0..wn {
                let cst = k.u(16 * j);
                let r = k.iadd(cbase, cst);
                let at = k.imul(r, rsc);
                let at = k.iadd(at, ko);
                let b = k.coop_load_shared(tb, b_s, at, true, rs);
                for (i, &av) in a.iter().enumerate() {
                    let v = blk[i * wn as usize + j as usize];
                    let cv = k.get(v);
                    let cv = k.coop_muladd(tc, av, b, cv);
                    k.set(v, cv);
                }
            }
        }
        let ivs: Vec<Word> = (0..2u32)
            .map(|i| {
                let cst = k.u(16 * i);
                let r = k.iadd(rbase, cst);
                let c16 = k.u(16);
                let at = k.imul(r, c16);
                k.coop_load_shared(tc, ivm_s, at, false, 16)
            })
            .collect();
        for j in 0..wn {
            let dm = ds_s.map(|ds| {
                let cst = k.u(16 * j);
                let at = k.iadd(cbase, cst);
                k.coop_load_shared(tc, ds, at, false, bn)
            });
            for (i, &iv) in ivs.iter().enumerate() {
                let ix = i * wn as usize + j as usize;
                let mut p = k.get(blk[ix]);
                if let Some(dm) = dm {
                    p = k.coop_mul(tc, p, dm);
                }
                p = k.coop_mul(tc, p, iv);
                let av = k.get(acc[ix]);
                let s = k.coop_add(tc, av, p);
                k.set(acc[ix], s);
            }
        }
        k.barrier();
    });
    let csc = k.u(cs);
    for i in 0..2u32 {
        for j in 0..wn {
            let cst = k.u(16 * i);
            let r = k.iadd(rbase, cst);
            let cst = k.u(16 * j);
            let c = k.iadd(cbase, cst);
            let at = k.imul(r, csc);
            let at = k.iadd(at, c);
            let v = k.get(acc[(i * wn + j) as usize]);
            k.coop_store_shared(c_s, at, v, cs);
        }
    }
    k.barrier();
    let total = k.u(CM_BM * bn);
    let tc_ = k.u(threads);
    k.for_(lid, total, tc_, |k, e| {
        let r = k.udiv(e, bnc);
        let c = k.umod(e, bnc);
        let row = k.iadd(m0, r);
        let col = k.iadd(n0, c);
        let r_in = k.ult(row, rows);
        let c_in = k.ult(col, nc);
        let both = k.land(r_in, c_in);
        k.if_(both, |k| {
            let sa = k.imul(r, csc);
            let sa = k.iadd(sa, c);
            let s = k.sld(c_s, sa);
            let at = match yw {
                Some((ld, y0)) => {
                    let ldc = k.u(ld);
                    let at = k.imul(row, ldc);
                    let y0c = k.u(y0);
                    let at = k.iadd(at, y0c);
                    k.iadd(at, col)
                }
                None => {
                    let at = k.imul(row, nc);
                    k.iadd(at, col)
                }
            };
            epilogue(k, y, at, s, y_f32, epi);
        });
    });
    let name = format!(
        "ol_gemm_cmh{wn}_{kdim}x{n}_s{slot}{}{}{}{}",
        if y_f32 { "_yf" } else { "" },
        if epi == Epi::Relu2 { "_relu2" } else { "" },
        if g8 != 0 { "_q8s" } else if q4 { "_q4s" } else { "" },
        yw.map_or(String::new(), |(ld, y0)| format!("_ld{ld}o{y0}"))
    );
    done(name, k, 4)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn ex_cm_h_mixed(c: &OlalaConfig, kdim: u32, n: u32, tmax: u32, epi: Epi, xdiv: u32, q4: bool, sg: u32, g8: u32) -> Emitted {
    assert!(g8 == 0 || (q4 && matches!(g8, 32 | 64)));
    use crate::spv::CoopElem;
    assert!(kdim.is_multiple_of(32), "ex_cm_h: K = {kdim} is not a multiple of 32");
    assert!(4 * sg >= 64 && sg.is_multiple_of(4), "ex_cm_h: subgroup {sg}");
    let rt = EX_CM_RT;
    let (ne, kk) = (c.moe.experts as u32, c.moe.top_k as u32);
    let so = q4.then(|| q4_so_words(ne as usize * n as usize, kdim as usize));
    let ord = 1 + 3 * ex_tiles_max(tmax * kk, ne, rt);
    let threads = 4 * sg;
    let bn = 64u32;
    let mut k = Kernel::new(threads, sg);
    let _p = k.buffer(0, Elem::U32);
    let x = k.buffer(1, Elem::UVec4);
    let w = k.buffer(2, if q4 { Elem::U32 } else { Elem::UVec4 });
    let y = k.buffer(3, Elem::U16);
    let tab = k.buffer(4, Elem::U32);
    let rs = 5u32;
    let a_s = k.shared_vec4(rt * rs);
    let b_s = k.shared_vec4(bn * rs);
    let ivm_s = k.shared(rt * 16, true);
    let ds_s = q4.then(|| k.shared(16 * bn, true));
    let cs = bn + 4;
    let c_s = k.shared(rt * cs, true);
    let pr_s = k.shared(rt, false);
    let g = k.flat_group();
    let nb = k.u(n.div_ceil(bn));
    let mt = k.udiv(g, nb);
    let blk = k.umod(g, nb);
    let z = k.u(0);
    let ntl = k.ld(tab, z);
    let out = uge(&mut k, mt, ntl);
    k.return_if(out);
    let three = k.u(3);
    let one = k.u(1);
    let two = k.u(2);
    let te = k.imul(mt, three);
    let te = k.iadd(te, one);
    let e = k.ld(tab, te);
    let te1 = k.iadd(te, one);
    let start = k.ld(tab, te1);
    let te2 = k.iadd(te1, one);
    let rows = k.ld(tab, te2);
    let ordc = k.u(ord);
    let obase = k.iadd(ordc, start);
    let lid = k.local_id();
    let sgid = k.subgroup_id();
    let bnc = k.u(bn);
    let n0 = k.imul(blk, bnc);
    let nc = k.u(n);
    let k8 = k.u(kdim / 8);
    let rsc = k.u(rs);
    // the tile's pairs
    let rtc = k.u(rt);
    let isp = k.ult(lid, rtc);
    k.if_(isp, |k| {
        let inr = k.ult(lid, rows);
        let rcl = k.select_u(inr, lid, z);
        let at = k.iadd(obase, rcl);
        let pr = k.ld(tab, at);
        k.sst(pr_s, lid, pr);
    });
    k.barrier();
    let ta = k.coopmat_type(CoopElem::F16, 16, 16, 0);
    let tb = k.coopmat_type(CoopElem::F16, 16, 16, 1);
    let tc = k.coopmat_type(CoopElem::F32, 16, 16, 2);
    let zc = k.coopmat_zero(tc);
    let acc = k.var_of(tc, zc);
    let kc = k.u(kdim);
    let step = k.u(32);
    let zv = k.uvec4([z; 4]);
    let per = k.u(n);
    let erow = k.imul(e, per);
    let c16 = k.u(16);
    let col0 = k.imul(sgid, c16);
    k.for_(z, kc, step, |k, k0| {
        let c3 = k.u(3);
        let k08 = k.shr(k0, c3);
        // x: the tile's rows × 4 uvec4 (lanes 0..64, four consecutive per row; the other lanes hold zeros), scaled
        let lim = k.u(rt * 4);
        let ok_e = k.ult(lid, lim);
        let r = k.shr(lid, two);
        let c = k.and(lid, c3);
        let inr = k.ult(r, rows);
        let inr = k.land(ok_e, inr);
        let v = k.var_uvec4(zv);
        k.if_(inr, |k| {
            let pr = k.sld(pr_s, r);
            let xd = k.u(xdiv);
            let xr = k.udiv(pr, xd);
            let at = k.imul(xr, k8);
            let at = k.iadd(at, k08);
            let at = k.iadd(at, c);
            let xv = k.ld(x, at);
            k.set(v, xv);
        });
        let xv = k.get(v);
        let (sf, ivf) = h16_step_scale(k, xv);
        let hv = bf16x8_to_f16(k, xv, Some(sf));
        k.if_(ok_e, |k| {
            let sa = k.imul(r, rsc);
            let sa = k.iadd(sa, c);
            k.sst(a_s, sa, hv);
            let ia = k.imul(r, c16);
            let c4 = k.u(4);
            let cc = k.imul(c, c4);
            let ia = k.iadd(ia, cc);
            for q in 0..4u32 {
                let o = k.u(q);
                let o = k.iadd(ia, o);
                k.sst(ivm_s, o, ivf);
            }
        });
        for i in 0..(bn * 4).div_ceil(threads) {
            let ei = k.u(i * threads);
            let ei = k.iadd(lid, ei);
            let lim = k.u(bn * 4);
            let ok_e = k.ult(ei, lim);
            k.if_(ok_e, |k| {
                let r = k.shr(ei, two);
                let c3 = k.u(3);
                let c = k.and(ei, c3);
                let col = k.iadd(n0, r);
                let inn = k.ult(col, nc);
                let v = k.var_uvec4(zv);
                let wr = k.iadd(erow, col);
                k.if_(inn, |k| {
                    let at = k.imul(wr, k8);
                    let at = k.iadd(at, k08);
                    let at = k.iadd(at, c);
                    let hv = if g8 != 0 {
                        q8_codes_f16(k, w, at)
                    } else {
                        let wv = k.ld(w, at);
                        if q4 { q4_codes_f16(k, wv) } else { bf16x8_to_f16(k, wv, None) }
                    };
                    k.set(v, hv);
                });
                let sa = k.imul(r, rsc);
                let sa = k.iadd(sa, c);
                let vv = k.get(v);
                k.sst(b_s, sa, vv);
                if let (Some(ds), Some(so)) = (ds_s, so) {
                    let first = k.ieq(c, z);
                    k.if_(first, |k| {
                        let fz = k.f(0.0);
                        let dv = k.var_f32(fz);
                        k.if_(inn, |k| {
                            let at = k.imul(wr, k8);
                            let at = k.iadd(at, k08);
                            let d = if g8 != 0 {
                                let three = k.u(3);
                                let first = k.shl(at, three);
                                q8_scale(k, w, first, ne * n * kdim, g8)
                            } else {
                                let two_ = k.u(2);
                                let bi = k.shr(at, two_);
                                q4_scale(k, w, so, bi)
                            };
                            k.set(dv, d);
                        });
                        let d = k.get(dv);
                        for q in 0..16u32 {
                            let o = k.u(q * bn);
                            let o = k.iadd(o, r);
                            k.sst(ds, o, d);
                        }
                    });
                }
            });
        }
        k.barrier();
        let blkv = k.var_of(tc, zc);
        for kk2 in 0..2u32 {
            let ko = k.u(kk2 * 2);
            let a = k.coop_load_shared(ta, a_s, ko, false, rs);
            let at = k.imul(col0, rsc);
            let at = k.iadd(at, ko);
            let b = k.coop_load_shared(tb, b_s, at, true, rs);
            let cv = k.get(blkv);
            let cv = k.coop_muladd(tc, a, b, cv);
            k.set(blkv, cv);
        }
        let iv = k.coop_load_shared(tc, ivm_s, z, false, 16);
        let mut p = k.get(blkv);
        if let Some(ds) = ds_s {
            let dm = k.coop_load_shared(tc, ds, col0, false, bn);
            p = k.coop_mul(tc, p, dm);
        }
        p = k.coop_mul(tc, p, iv);
        let av = k.get(acc);
        let s = k.coop_add(tc, av, p);
        k.set(acc, s);
        k.barrier();
    });
    let v = k.get(acc);
    k.coop_store_shared(c_s, col0, v, cs);
    k.barrier();
    let total = k.u(rt * bn);
    let tcc = k.u(threads);
    let csc = k.u(cs);
    k.for_(lid, total, tcc, |k, ei| {
        let r = k.udiv(ei, bnc);
        let cc = k.umod(ei, bnc);
        let col = k.iadd(n0, cc);
        let r_in = k.ult(r, rows);
        let c_in = k.ult(col, nc);
        let both = k.land(r_in, c_in);
        k.if_(both, |k| {
            let sa = k.imul(r, csc);
            let sa = k.iadd(sa, cc);
            let s = k.sld(c_s, sa);
            let pr = k.sld(pr_s, r);
            let at = k.imul(pr, nc);
            let at = k.iadd(at, col);
            epilogue(k, y, at, s, false, epi);
        });
    });
    done(format!("ol_ex_cmh_{kdim}x{n}_t{tmax}{}{}_x{xdiv}", if epi == Epi::Relu2 { "_relu2" } else { "" }, if g8 != 0 { "_q8s" } else if q4 { "_q4s" } else { "" }), k, 5)
}
