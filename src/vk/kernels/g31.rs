//! The G31 decode work's quantised matvec (branch `vk-g31-decode`, 03–04/12/2026, ported into `qwen4-vk-prefill`): its
//! options [`Q4Opt`], its pairs, the int8 input of `q4.dot`, the interleaved Q4_0 layouts. Its `matvec_q_impl` and
//! `matvec_q_emit` are that branch's; with [`Q4Opt::default`] they emit the kernel as it was before the options.

use super::*;
use super::super::types::{Emitted, Out};
use crate::spv::{Elem, Kernel};
use rspirv::spirv::Word;

/// Options of the quantised matvec (`q4.*` tuning keys; the default is the kernel as it was).
/// - `wg`: invocations per workgroup (0: 128);
/// - `unroll`: iterations of the K loop per pass of a lane, in one block (the later ones masked past K), so the loads of all
///   are issued before the arithmetic (1: the loop as it was; the same sums in the same order);
/// - `ksplit`: subgroups that share a group's rows, each over a slice of K, their sums added in workgroup memory (1: one
///   subgroup per rows; the sums then differ).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4Opt {
    pub wg: u32,
    pub unroll: u32,
    pub ksplit: u32,
    /// The input quantised to int8 per block of 32 (scale `max|x| / 127`), the weights' nibbles against it by packed integer
    /// dot products (`OpSUDot`): what llama.cpp's MMVQ does; the sums differ. 1: once per workgroup into workgroup memory
    /// (a barrier); 3: each lane its own blocks, in registers (the same bits as 1). The engine's 4 picks per shape.
    pub dot: u32,
    /// Diagnostic: the weights and scales read, almost no arithmetic (the result is wrong): the ceiling of the access pattern.
    pub dry: u32,
    /// At most this many workgroups launched, each looping over the groups of the matvec (0: one workgroup a group).
    pub persist: u32,
    /// The Q4_0 weights' layout: 0 the data `[n][k/2]` then the scales `[n][k/32]`; 1 interleaved ([`q4_interleave`]): per
    /// row, superblocks of a `uvec4` of eight f16 scales then the eight blocks they scale (the last superblock maybe shorter),
    /// so a block's scale comes with the cache lines of its data. The scales' binding is then unused.
    pub layout: u32,
}

impl Default for Q4Opt {
    fn default() -> Self {
        Q4Opt { wg: 0, unroll: 1, ksplit: 1, dot: 0, dry: 0, persist: 0, layout: 0 }
    }
}

impl Q4Opt {
    pub fn is_default(&self) -> bool {
        *self == Q4Opt::default()
    }
    /// The part of a kernel's name: empty for the default.
    pub fn tag(&self) -> String {
        let mut t = String::new();
        if self.wg != 0 && self.wg != 128 {
            t += &format!("_w{}", self.wg);
        }
        if self.unroll > 1 {
            t += &format!("_u{}", self.unroll);
        }
        if self.ksplit > 1 {
            t += &format!("_s{}", self.ksplit);
        }
        if self.dot > 0 {
            t += &format!("_i{}", self.dot);
        }
        if self.dry > 0 {
            t += &format!("_dry{}", self.dry);
        }
        if self.persist > 0 {
            t += &format!("_p{}", self.persist);
        }
        if self.layout > 0 {
            t += &format!("_l{}", self.layout);
        }
        t
    }
    /// `w256/u2/s2` style: any of `w<invocations>`, `u<unroll>`, `s<ksplit>`, separated by `/`.
    pub fn parse(s: &str) -> Q4Opt {
        let mut o = Q4Opt::default();
        for f in s.split('/').filter(|f| !f.is_empty()) {
            let (key, v) = f.split_at(1);
            let v: u32 = v.parse().expect("q4 option value");
            match key {
                "w" => o.wg = v,
                "u" => o.unroll = v.max(1),
                "s" => o.ksplit = v.max(1),
                "i" => o.dot = v,
                "d" => o.dry = v,
                "p" => o.persist = v,
                "l" => o.layout = v,
                _ => panic!("q4 option {f}"),
            }
        }
        o
    }
    fn invocations(&self) -> u32 {
        if self.wg == 0 { 128 } else { self.wg }
    }
    /// Row slots (each `rows` rows) per workgroup.
    pub fn slots(&self, sg: u32) -> u32 {
        (self.invocations() / sg / self.ksplit).max(1)
    }
}

/// [`matvec_pre_q`] on a plain input with [`Q4Opt`]: the bench's entry.
pub fn matvec_q4_opt(kdim: u32, n: u32, out: Out, sg: u32, rows: u32, q8: u32, opt: Q4Opt) -> Emitted {
    matvec_q_impl(kdim, n, out, sg, rows, Pre::Plain, 0, q8, None, opt)
}

/// [`matvec_pre_q`] with [`Q4Opt`].
#[allow(clippy::too_many_arguments)]
pub fn matvec_pre_q_opt(kdim: u32, n: u32, out: Out, sg: u32, rows: u32, pre: Pre, ro: u32, q8: u32, opt: Q4Opt) -> Emitted {
    matvec_q_impl(kdim, n, out, sg, rows, pre, ro, q8, None, opt)
}

/// [`matvec_experts_q`] with [`Q4Opt`].
#[allow(clippy::too_many_arguments)]
pub fn matvec_experts_q_opt(kdim: u32, n: u32, out: Out, sg: u32, rows: u32, pre: Pre, ro: u32, q8: u32, ex: Experts, opt: Q4Opt) -> Emitted {
    assert!(q8 != 0 && ex.grouped.is_none() || opt.ksplit == 1, "experts with options: the decode's form");
    matvec_q_impl(kdim, n, out, sg, rows, pre, ro, q8, Some(ex), opt)
}

/// The epilogue of a kernel that writes a 16-bit vector a `q4.dot=2` matvec reads: the values it wrote (as the matvec reads
/// them, widened from 16 bits) are in `ysh` (`local` of them, element `first + i` of the vector at `i`), quantised as
/// [`q8_input`] into `xq` (words) and `ds` (`(scale, Σq)` per block), the elements past `total` left out. A barrier first:
/// every invocation of the group reaches it. `first` and `local` multiples of 32.
pub(crate) fn q8_epilogue(k: &mut Kernel, ysh: crate::spv::Shared, local: u32, first: Word, total: u32, xq: crate::spv::Buf, ds: crate::spv::Buf) {
    assert!(local.is_multiple_of(32), "q8_epilogue: {local} values");
    k.barrier();
    let wg = k.local_size();
    assert!(wg.is_multiple_of(4) && k.subgroup() >= 4, "q8_epilogue: clusters of four lanes");
    let lid = k.local_id();
    let chunks = local / 8;
    let three = k.u(3);
    let first_c = k.shr(first, three);
    for j in 0..chunks.div_ceil(wg) {
        let off = k.u(j * wg);
        let c = k.iadd(lid, off);
        let cn = k.u(chunks);
        let in_local = k.ult(c, cn);
        let gc = k.iadd(first_c, c);
        let tot_c = k.u(total / 8);
        let in_total = k.ult(gc, tot_c);
        let ok = k.land(in_local, in_total);
        let lastc = k.u(chunks - 1);
        let cc = k.select_u(in_local, c, lastc);
        let e8 = k.u(8);
        let b0 = k.imul(cc, e8);
        let mut v = Vec::with_capacity(8);
        for t in 0..8u32 {
            let tc = k.u(t);
            let at = k.iadd(b0, tc);
            v.push(k.sld(ysh, at));
        }
        let mut amax = k.f(0.0);
        for &e in &v {
            let a = k.fabs(e);
            amax = k.fmax(amax, a);
        }
        let amax = k.sg_fmax_clustered(amax, 4);
        let c127 = k.f(127.0);
        let zf = k.f(0.0);
        let d = k.fdiv(amax, c127);
        let pos = k.fgt(amax, zf);
        let inv = k.fdiv(c127, amax);
        let inv = k.select_f(pos, inv, zf);
        let cff = k.u(0xFF);
        let mut sumq = k.f(0.0);
        let mut words = Vec::with_capacity(2);
        for t in 0..2usize {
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
            words.push(word);
        }
        let sumq = k.sg_fadd_clustered(sumq, 4);
        k.if_(ok, |k| {
            let two = k.u(2);
            let wb = k.imul(gc, two);
            for (t, &wd) in words.iter().enumerate() {
                let tc = k.u(t as u32);
                let at = k.iadd(wb, tc);
                k.st(xq, at, wd);
            }
            let three = k.u(3);
            let lead = k.and(gc, three);
            let z = k.u(0);
            let is_lead = k.ieq(lead, z);
            k.if_(is_lead, |k| {
                let b = k.shr(gc, two);
                let at = k.imul(b, two);
                k.st(ds, at, d);
                let one = k.u(1);
                let at1 = k.iadd(at, one);
                k.st(ds, at1, sumq);
            });
        });
    }
}

/// [`rmsnorm`] (not `plus_one`) that also writes its output quantised for a `q4.dot=2` matvec ([`q8_epilogue`]): the same
/// output, bindings `x, w, y, xq, ds`.
pub fn rmsnorm_q8(d: u32, eps: f32, sg: u32) -> Emitted {
    let wg = 256;
    let mut k = Kernel::new(wg, sg);
    let x = k.buffer(0, Elem::U16);
    let w = k.buffer(1, Elem::U16);
    let y = k.buffer(2, Elem::U16);
    let xq = k.buffer(3, Elem::U32);
    let ds = k.buffer(4, Elem::F32);
    let scratch = k.shared(k.subgroups() + 1, true);
    let ysh = k.shared(d, true);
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
        let wf = k.half_to_f(wh);
        let n = k.fmul(v, inv);
        let o = k.fmul(n, wf);
        let b = k.f_to_half(o);
        k.st(y, i, b);
        let back = k.half_to_f(b);
        k.sst(ysh, i, back);
    });
    let z = k.u(0);
    q8_epilogue(&mut k, ysh, d, z, d, xq, ds);
    done(format!("rmsnorm_q8_{d}{}", Kernel::norm_tag(d, wg)), k, 5)
}

/// The input of `q4.dot=2` quantised once: `len` 16-bit values (a multiple of 32) to int8 per block of 32, scale
/// `max|x| / 127`, `q = round_even(x · 127 / max)` (the matvec's own quantisation, the same bits). Bindings `x` (`uvec4`), `xq`
/// (`uvec4`: a block's eight words at `2b, 2b + 1`), `ds` (f32: `(scale, Σq)` of block `b` at `2b, 2b + 1`); a `uvec4` of input
/// an invocation, the four of a block clustered; groups `(len / 8).div_ceil(128)`.
pub fn q8_input(len: u32, sg: u32) -> Emitted {
    assert!(len.is_multiple_of(32) && sg >= 4, "q8_input: {len} values, subgroup {sg}");
    let mut k = Kernel::new(128, sg);
    let x = k.buffer(0, Elem::UVec4);
    let xq = k.buffer(1, Elem::U32);
    let ds = k.buffer(2, Elem::F32);
    let c = k.global_id();
    let nch = k.u(len / 8);
    let ok = k.ult(c, nch);
    let lastc = k.u(len / 8 - 1);
    let cc = k.select_u(ok, c, lastc);
    let xv = k.ld(x, cc);
    let mut v = Vec::with_capacity(8);
    for i in 0..4 {
        let xx = k.comp(xv, i);
        v.push(k.lo_f(xx));
        v.push(k.hi_f(xx));
    }
    let mut amax = k.f(0.0);
    for &e in &v {
        let a = k.fabs(e);
        amax = k.fmax(amax, a);
    }
    let amax = k.sg_fmax_clustered(amax, 4);
    let c127 = k.f(127.0);
    let zf = k.f(0.0);
    let d = k.fdiv(amax, c127);
    let pos = k.fgt(amax, zf);
    let inv = k.fdiv(c127, amax);
    let inv = k.select_f(pos, inv, zf);
    let cff = k.u(0xFF);
    let mut sumq = k.f(0.0);
    let mut words = Vec::with_capacity(2);
    for t in 0..2usize {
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
        words.push(word);
    }
    let sumq = k.sg_fadd_clustered(sumq, 4);
    k.if_(ok, |k| {
        let two = k.u(2);
        let wb = k.imul(c, two);
        for (t, &wd) in words.iter().enumerate() {
            let tc = k.u(t as u32);
            let at = k.iadd(wb, tc);
            k.st(xq, at, wd);
        }
        let three = k.u(3);
        let lead = k.and(c, three);
        let z = k.u(0);
        let is_lead = k.ieq(lead, z);
        k.if_(is_lead, |k| {
            let b = k.shr(c, two);
            let at = k.imul(b, two);
            k.st(ds, at, d);
            let one = k.u(1);
            let at1 = k.iadd(at, one);
            k.st(ds, at1, sumq);
        });
    });
    done(format!("q8_input_{len}"), k, 3)
}

/// The `uvec4`s of a row of `k` weights in [`Q4Opt::layout`] 1: a header per eight blocks, then the blocks.
pub fn q4_interleaved_row(k: usize) -> usize {
    let nb = k / 32;
    nb.div_ceil(8) + nb
}

/// The `uvec4`s of a row of `k` weights in [`Q4Opt::layout`] 2: superblocks of 32 blocks (512 bytes) then their 32 f16
/// scales (64 bytes), the last superblock its blocks then their scales (rounded up to 16 bytes), the row padded to 64 bytes.
pub fn q4_l2_row(k: usize) -> usize {
    let nb = k / 32;
    let (full, tail) = (nb / 32, nb % 32);
    let v = full * 36 + tail + (tail * 2).div_ceil(16);
    v.next_multiple_of(4)
}

/// The `uvec4`s of a row of `k` weights in [`Q4Opt::layout`] 3: its data then its f16 scales, padded to 64 bytes.
pub fn q4_l3_row(k: usize) -> usize {
    (k / 2 + k / 16).div_ceil(64) * 4
}

/// [`q4_interleave`] into [`Q4Opt::layout`] 3.
pub fn q4_interleave3(data: &[u8], scales: &[u8], n: usize, k: usize) -> Vec<u8> {
    let row = q4_l3_row(k) * 16;
    let mut out = vec![0u8; n * row];
    for r in 0..n {
        out[r * row..r * row + k / 2].copy_from_slice(&data[r * k / 2..(r + 1) * k / 2]);
        out[r * row + k / 2..r * row + k / 2 + k / 16].copy_from_slice(&scales[r * k / 16..(r + 1) * k / 16]);
    }
    out
}

/// [`q4_interleave`] into [`Q4Opt::layout`] 2.
pub fn q4_interleave2(data: &[u8], scales: &[u8], n: usize, k: usize) -> Vec<u8> {
    let nb = k / 32;
    let row = q4_l2_row(k) * 16;
    let mut out = vec![0u8; n * row];
    for r in 0..n {
        let o = &mut out[r * row..(r + 1) * row];
        let mut at = 0;
        for sb in 0..nb.div_ceil(32) {
            let blocks = (nb - 32 * sb).min(32);
            for i in 0..blocks {
                let d = (r * nb + 32 * sb + i) * 16;
                o[at..at + 16].copy_from_slice(&data[d..d + 16]);
                at += 16;
            }
            for i in 0..blocks {
                let s = (r * nb + 32 * sb + i) * 2;
                o[at + 2 * i..at + 2 * i + 2].copy_from_slice(&scales[s..s + 2]);
            }
            at += (blocks * 2).div_ceil(16) * 16;
        }
    }
    out
}

/// Q4_0 weights `[n][k/2]` and their f16 scales `[n][k/32]` (as bytes) into [`Q4Opt::layout`] 1: per row, for each eight
/// blocks a `uvec4` of their eight scales (zero past the row's last block) then the blocks.
pub fn q4_interleave(data: &[u8], scales: &[u8], n: usize, k: usize) -> Vec<u8> {
    let nb = k / 32;
    let row = q4_interleaved_row(k) * 16;
    let mut out = vec![0u8; n * row];
    for r in 0..n {
        let o = &mut out[r * row..(r + 1) * row];
        let mut at = 0;
        for sb in 0..nb.div_ceil(8) {
            let blocks = (nb - 8 * sb).min(8);
            for i in 0..blocks {
                let s = (r * nb + 8 * sb + i) * 2;
                o[at + 2 * i..at + 2 * i + 2].copy_from_slice(&scales[s..s + 2]);
            }
            at += 16;
            for i in 0..blocks {
                let d = (r * nb + 8 * sb + i) * 16;
                o[at..at + 16].copy_from_slice(&data[d..d + 16]);
                at += 16;
            }
        }
    }
    out
}

/// The workgroups to launch for `logical` groups of a matvec: all, or at most `persist` that loop over them.
pub fn launch_groups(logical: u32, opt: Q4Opt) -> u32 {
    if opt.persist > 0 { logical.min(opt.persist) } else { logical }
}

/// The groups of a quantised matvec of `n` outputs with [`Q4Opt`].
pub fn matvec_q4_groups(n: u32, sg: u32, rows: u32, opt: Q4Opt) -> u32 {
    n.div_ceil(opt.slots(sg) * rows)
}

#[allow(clippy::too_many_arguments)]
fn matvec_q_impl(kdim: u32, n: u32, out: Out, sg: u32, rows: u32, pre: Pre, ro: u32, q8: u32, ex: Option<Experts>, opt: Q4Opt) -> Emitted {
    let mut k = Kernel::new(matvec_q_wg(sg, opt), sg);
    let spec = MvSpec { kdim, n, out, rows, pre, ro, q8, ex, opt };
    let mut nb = (String::new(), 0);
    if opt.persist > 0 {
        // persist: the launched workgroups loop over the logical groups.
        let group = k.flat_group();
        let total = k.u(spec.groups(sg));
        let step = k.u(opt.persist);
        k.for_(group, total, step, |k, vg| {
            nb = matvec_q_emit(k, 0, Some(vg), spec);
            // the workgroup memory of one pass read before the next one writes it
            if opt.dot == 1 || opt.ksplit > 1 {
                k.barrier();
            }
        });
    } else {
        // the group read where the kernel always read it: the same SPIR-V as before the options
        nb = matvec_q_emit(&mut k, 0, None, spec);
    }
    done(nb.0, k, nb.1)
}

/// The invocations of a quantised matvec's workgroup.
fn matvec_q_wg(sg: u32, opt: Q4Opt) -> u32 {
    let g = if opt.is_default() { rows_per_group(sg) } else { opt.slots(sg) };
    g * sg * opt.ksplit
}

/// One matvec of [`matvec_pair`]: the arguments of [`matvec_experts_q_opt`] (`ex` none: [`matvec_pre_q_opt`]).
#[derive(Clone, Copy, Debug)]
pub struct MvSpec {
    pub kdim: u32,
    pub n: u32,
    pub out: Out,
    pub rows: u32,
    pub pre: Pre,
    pub ro: u32,
    pub q8: u32,
    pub ex: Option<Experts>,
    pub opt: Q4Opt,
}

impl MvSpec {
    /// Its bindings, in order: those of the kernel alone.
    pub fn bindings(&self) -> u32 {
        let base = match self.pre {
            Pre::Norm { .. } => 4,
            Pre::NormAdd { .. } => 7,
            Pre::GatedNorm { .. } => 5,
            Pre::GeluMulSep => 4,
            Pre::SwiGlu | Pre::GeluMul | Pre::Plain => 3,
            Pre::HcAct { .. } => unreachable!("Pre::HcAct is Qwen4's, on kernels::matvec_q_impl"),
        };
        base + (self.q8 != 0) as u32 + self.ex.is_some() as u32 + (self.opt.dot == 2) as u32
    }
    /// Its groups: those of the kernel alone.
    pub fn groups(&self, sg: u32) -> u32 {
        let g = matvec_q4_groups(self.n, sg, self.rows, self.opt);
        match self.ex {
            Some(e) => e.grouped.map_or(e.top_k, |(x, _)| x) * g,
            None => g,
        }
    }
}

/// Two matvecs in one dispatch (the device runs one dispatch at a time: one larger read instead of two small ones): groups
/// `[0, a.groups)` compute `a`, the next `b.groups` compute `b`, each as alone (the same sums, the same bits). Bindings `a`'s
/// then `b`'s; the same workgroup size.
pub fn matvec_pair(a: MvSpec, b: MvSpec, sg: u32) -> Emitted {
    let wg = matvec_q_wg(sg, a.opt);
    assert_eq!(wg, matvec_q_wg(sg, b.opt), "matvec_pair: one workgroup size");
    let mut k = Kernel::new(wg, sg);
    let group = k.flat_group();
    let ga = k.u(a.groups(sg));
    let mut na = String::new();
    let mut nb = String::new();
    let mut half = |k: &mut Kernel, vg: rspirv::spirv::Word| {
        let in_a = k.ult(vg, ga);
        k.if_else(
            in_a,
            |k| {
                na = matvec_q_emit(k, 0, Some(vg), a).0;
            },
            |k| {
                let gb = k.isub(vg, ga);
                nb = matvec_q_emit(k, a.bindings(), Some(gb), b).0;
            },
        );
    };
    // persist (`a`'s): the launched workgroups loop over both matvecs' groups.
    let persist = a.opt.persist;
    if persist > 0 {
        let total = k.u(a.groups(sg) + b.groups(sg));
        let step = k.u(persist);
        let slm = |o: Q4Opt| o.dot == 1 || o.ksplit > 1;
        let fence = slm(a.opt) || slm(b.opt);
        k.for_(group, total, step, |k, vg| {
            half(k, vg);
            if fence {
                k.barrier();
            }
        });
    } else {
        half(&mut k, group);
    }
    done(format!("pair_{na}_{nb}"), k, a.bindings() + b.bindings())
}

/// The body of a quantised (or 16-bit) matvec into `k`: its bindings from `b0`, its group `group_in`; returns its name and
/// its bindings.
fn matvec_q_emit(k: &mut Kernel, b0: u32, group_in: Option<rspirv::spirv::Word>, spec: MvSpec) -> (String, u32) {
    let MvSpec { kdim, n, out, rows, pre, ro, q8, ex, opt } = spec;
    // Qwen4's inputs (its hc_act, its gate's σ) live on kernels::matvec_q_impl only.
    assert!(!matches!(pre, Pre::HcAct { .. } | Pre::GatedNorm { sig: true, .. }), "g31 matvec: Qwen4's Pre forms are not emitted here");
    assert!(kdim.is_multiple_of(8), "K = {kdim} is not a multiple of 8");
    assert!(q8 == 0 || kdim.is_multiple_of(32), "q8/q4: K = {kdim} is not a multiple of 32");
    assert!(
        opt.is_default() || (q8 != 0 && q8 != 2) || (q8 == 0 && opt.dot == 0 && opt.dry == 0 && opt.unroll == 1),
        "Q4Opt: the block-scaled modes, or ksplit and wg on 16-bit weights"
    );
    assert!(opt.ksplit == 1 || ex.is_none_or(|e| e.grouped.is_none()), "ksplit: not the grouped prefill");
    let split = opt.ksplit;
    let unroll = opt.unroll;
    let (dot, dry) = (opt.dot > 0, opt.dry > 0);
    assert!(!dot || (pre == Pre::Plain && matches!(q8, 3..=5)), "q4.dot: a plain input on Q4_0");
    // The groups whose every invocation reaches a barrier inside the rows' work (ksplit's sums, dot's input).
    // dot 1: the input quantised once per workgroup into workgroup memory (a barrier); 3: each lane quantises the blocks it
    // reads itself, in registers (no workgroup memory, no barrier: the work repeated by each subgroup).
    let lane_quant = opt.dot == 3;
    let uniform = split > 1 || (dot && !lane_quant && opt.dot != 2);
    // `g`: row slots per workgroup (each `rows` rows), `split` subgroups each.
    let sg = k.subgroup();
    let g = if opt.is_default() { rows_per_group(sg) } else { opt.slots(sg) };
    let wg = g * sg * split;
    assert_eq!(wg, k.local_size(), "the workgroup of the matvec");
    let w = k.buffer(b0, Elem::UVec4);
    let x = k.buffer(b0 + 1, Elem::UVec4);
    let y = k.buffer(b0 + 2, if out == Out::F32 { Elem::F32 } else { Elem::U16 });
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
        Pre::SwiGlu | Pre::GeluMul | Pre::Plain => 3,
        Pre::HcAct { .. } => unreachable!("Pre::HcAct is Qwen4's, on kernels::matvec_q_impl"),
    };
    let q4 = matches!(q8, 3..=5);
    // Modes 1 and 3–5: f16 scales `[n][k/32]`; mode 2: f32 `[n][2]` (scale, Σq) of the row.
    let scales = match q8 {
        1 | 3..=5 => Some(k.buffer(b0 + base_bindings, Elem::U16)),
        2 => Some(k.buffer(b0 + base_bindings, Elem::F32)),
        _ => None,
    };
    // The route, or the experts' lists (grouped: `lists[e]` the pairs of expert `e`, then at `experts + e · stride` the pairs
    // `row · top_k + slot`).
    let route = ex.map(|_| k.buffer(b0 + base_bindings + 1, Elem::U32));
    // dot 2: `x` is the input already quantised (`q8_input`): a block's eight words of int8 at `uvec4`s `2b, 2b + 1`, and at
    // the binding after the others its `(scale, Σq)` as two f32.
    let xpre = opt.dot == 2;
    let xds = if xpre { Some(k.buffer(b0 + base_bindings + 1 + ex.is_some() as u32, Elem::F32)) } else { None };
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
        let g0 = group_in.unwrap_or_else(|| k.flat_group());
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
    let group = group_in.unwrap_or_else(|| k.flat_group());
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
            let gps = k.u(n.div_ceil(g * rows));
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
            let y_off = k.imul(y_slot, nc);
            (gi, Some((w_row, x_off, y_off)), None)
        }
        _ => (group, None, None),
    };
    // The expert's rows in the stack: the route's (per group) or the grouped expert's.
    let w_row_of = ex_at.map(|(w, _, _)| w).or(grouped.map(|(_, _, w, _, _)| w));
    let sgid = k.subgroup_id();
    let gc = k.u(g);
    let base = k.imul(group, gc);
    // ksplit: subgroup `sgid` takes slot `sgid / split` of the group, part `sgid % split` of K.
    let (sl, kpart) = if split > 1 {
        let spc = k.u(split);
        (k.udiv(sgid, spc), Some(k.umod(sgid, spc)))
    } else {
        (sgid, None)
    };
    let slot = k.iadd(base, sl);
    let rc = k.u(rows);
    let row0 = k.imul(slot, rc);
    let nn = k.u(n);
    let inside = k.ult(row0, nn);
    // The rows' work for one input: once, or (grouped) for each pair that chose the group's expert.
    let body = |k: &mut Kernel, ex_at: Option<(rspirv::spirv::Word, rspirv::spirv::Word, rspirv::spirv::Word)>| {
        // ksplit: every subgroup reaches the barrier of the sums, the rows clamped, the stores checked.
        let gate = |k: &mut Kernel, f: &mut dyn FnMut(&mut Kernel)| if uniform { f(k) } else { k.if_(inside, |k| f(k)) };
        gate(k, &mut |k: &mut Kernel| {
            // dot: the input (the slot's row for the experts) quantised to int8 per block of 32 by the workgroup: `xq` four
            // bytes a word, `xd` the block's scale, `xsum` Σq of the block.
            let xquant = if dot && !lane_quant && opt.dot != 2 {
                let nbx = kdim / 32;
                let xq = k.shared(kdim / 4, false);
                let xd = k.shared(nbx, true);
                let xsum = k.shared(nbx, true);
                let lid = k.local_id();
                // A `uvec4` (eight values) a lane, the four lanes of a block (consecutive) reduce its max and Σq clustered.
                let nch = k.u(kdim / 8);
                let wg4 = wg.next_multiple_of(4);
                assert_eq!(wg4, wg, "q4.dot: the workgroup a multiple of 4");
                let rounds = (kdim / 8).div_ceil(wg);
                for j in 0..rounds {
                    let off = k.u(j * wg);
                    let c = k.iadd(lid, off);
                    let ok = k.ult(c, nch);
                    let lastc = k.u(kdim / 8 - 1);
                    let cc = k.select_u(ok, c, lastc);
                    let cx = match ex_at {
                        Some((_, x_off, _)) => k.iadd(cc, x_off),
                        None => cc,
                    };
                    let xv = k.ld(x, cx);
                    let mut v = Vec::with_capacity(8);
                    for i in 0..4 {
                        let xx = k.comp(xv, i);
                        v.push(k.lo_f(xx));
                        v.push(k.hi_f(xx));
                    }
                    let mut amax = k.f(0.0);
                    for &e in &v {
                        let a = k.fabs(e);
                        amax = k.fmax(amax, a);
                    }
                    // the lanes past K (a whole cluster of them: K is a multiple of 32) count nothing
                    let zf = k.f(0.0);
                    let amax = k.select_f(ok, amax, zf);
                    let amax = k.sg_fmax_clustered(amax, 4);
                    let c127 = k.f(127.0);
                    let d = k.fdiv(amax, c127);
                    let pos = k.fgt(amax, zf);
                    let inv = k.fdiv(c127, amax);
                    let inv = k.select_f(pos, inv, zf);
                    let mut sumq = k.f(0.0);
                    let two = k.u(2);
                    let wb = k.imul(c, two);
                    let cff = k.u(0xFF);
                    let mut words = Vec::with_capacity(2);
                    for t in 0..2u32 {
                        let mut word = k.u(0);
                        for e in 0..4u32 {
                            let xs = k.fmul(v[(4 * t + e) as usize], inv);
                            let qf = k.round_even(xs);
                            sumq = k.fadd(sumq, qf);
                            let qi = k.f2s(qf);
                            let qb = k.and(qi, cff);
                            let qb = if e == 0 {
                                qb
                            } else {
                                let sh = k.u(8 * e);
                                k.shl(qb, sh)
                            };
                            word = k.or(word, qb);
                        }
                        words.push(word);
                    }
                    let sumq = k.sg_fadd_clustered(sumq, 4);
                    k.if_(ok, |k| {
                        for (t, &wd) in words.iter().enumerate() {
                            let tc = k.u(t as u32);
                            let at = k.iadd(wb, tc);
                            k.sst(xq, at, wd);
                        }
                        let three = k.u(3);
                        let lead = k.and(c, three);
                        let z = k.u(0);
                        let is_lead = k.ieq(lead, z);
                        k.if_(is_lead, |k| {
                            let b = k.shr(c, two);
                            k.sst(xd, b, d);
                            k.sst(xsum, b, sumq);
                        });
                    });
                }
                k.barrier();
                Some((xq, xd, xsum))
            } else {
                None
            };
            let last = k.u(n - 1);
            let bases: Vec<_> = (0..rows)
                .map(|r| {
                    let rr = k.u(r);
                    let row = k.iadd(row0, rr);
                    let lt = k.ult(row, nn);
                    let row = k.select_u(lt, row, last);
                    let row = match w_row_of {
                        Some(w_row) => k.iadd(row, w_row),
                        None => row,
                    };
                    let cv = k.u(match opt.layout {
                        1 => q4_interleaved_row(kdim as usize) as u32,
                        2 => q4_l2_row(kdim as usize) as u32,
                        3 => q4_l3_row(kdim as usize) as u32,
                        _ => kdim / per_vec,
                    });
                    k.imul(row, cv)
                })
                .collect();
            let last_row_c = last;
            let sbases: Vec<_> = (0..rows)
                .map(|r| {
                    let rr = k.u(r);
                    let row = k.iadd(row0, rr);
                    let lt = k.ult(row, nn);
                    let row = k.select_u(lt, row, last);
                    let row = match w_row_of {
                        Some(w_row) => k.iadd(row, w_row),
                        None => row,
                    };
                    // layout 2: the row's first u16 (its scales found from there)
                    // layout 3: the row's scales after its data (u16 index)
                    let nb = k.u(match opt.layout {
                        2 => q4_l2_row(kdim as usize) as u32 * 8,
                        3 => q4_l3_row(kdim as usize) as u32 * 8,
                        _ => nblk,
                    });
                    let base = k.imul(row, nb);
                    if opt.layout == 3 {
                        let d = k.u(kdim / 4);
                        k.iadd(base, d)
                    } else {
                        base
                    }
                })
                .collect();
            let lane = k.lane();
            let step = k.u(sg * split * unroll);
            let zero = k.f(0.0);
            let accs: Vec<_> = (0..rows).map(|_| k.var_f32(zero)).collect();
            let accx = k.var_f32(zero);
            // q8: two chunks of eight weights (one `uvec4` of 16 bytes) per iteration of a lane; q4: four.
            let loop_chunks = k.u(kdim / per_vec);
            let start = if split > 1 {
                let sgc = k.u(sg);
                let o = k.imul(kpart.expect("ksplit"), sgc);
                k.iadd(lane, o)
            } else {
                lane
            };
            k.for_(start, loop_chunks, step, |k, c_first| {
             for u in 0..unroll {
              // unroll: pass `u` of the lane, past K clamped to the last chunk and its scale zeroed.
              let (c_iter, valid) = if u == 0 {
                  (c_first, None)
              } else {
                  let du = k.u(u * sg * split);
                  let cu = k.iadd(c_first, du);
                  let ok = k.ult(cu, loop_chunks);
                  let lastc = k.u(kdim / per_vec - 1);
                  (k.select_u(ok, cu, lastc), Some(ok))
              };
              let subs = if dot || dry { 0 } else { per_vec / 8 };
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
                    Pre::GatedNorm { v_dim, z_at, .. } => {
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
                            let silu = k.fmul(zf, sz);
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
                    Pre::HcAct { .. } => unreachable!(),
                };
                xs_all.push(xs);
              }
                if let Some(sc) = scales {
                    // q8: eight offset-binary bytes (two words) and the scale; Σ(u·x) − 128·Σx, times the scale (per block of 32 here,
                    // per row at the end in mode 2).
                    // Σx for the offset (not needed when the nibbles become `q` themselves: q4 modes 4 and 5).
                    let mut sumx = k.f(0.0);
                    if q8 < 4 {
                        for xs in &xs_all {
                            for &xf in xs {
                                sumx = k.fadd(sumx, xf);
                            }
                        }
                    }
                    if q8 == 2 {
                        let a = k.get(accx);
                        let a = k.fadd(a, sumx);
                        k.set(accx, a);
                    }
                    let (bits, offset) = if q4 { (4u32, 8.0) } else { (8u32, 128.0) };
                    let c_off = k.f(offset);
                    let bias = k.fmul(c_off, sumx);
                    let one = k.u(1);
                    let mask = k.u((1 << bits) - 1);
                    // 16 elements per iteration: a block of 32 is two iterations (int8), one (int4).
                    let blk = if q4 { c_iter } else { k.shr(c_iter, one) };
                    let per_word = 32 / bits as usize;
                    // q4: the nibbles flipped to offset binary (`q + 8`), word by word.
                    let flip = k.u(0x8888_8888);
                    // dot: the block's eight words of int8 input, its scale and Σq, shared by the rows.
                    let xblk = if let Some(xds) = xds {
                        // dot 2: the block's words and `(scale, Σq)` from the quantised input (past the slot's for the experts).
                        let blk_x = match ex_at {
                            Some((_, x_off, _)) => {
                                let two = k.u(2);
                                let xb = k.shr(x_off, two);
                                k.iadd(c_iter, xb)
                            }
                            None => c_iter,
                        };
                        let two = k.u(2);
                        let v0i = k.imul(blk_x, two);
                        let one = k.u(1);
                        let v1i = k.iadd(v0i, one);
                        let v0 = k.ld(x, v0i);
                        let v1 = k.ld(x, v1i);
                        let mut xw = Vec::with_capacity(8);
                        for v in [v0, v1] {
                            for i in 0..4 {
                                xw.push(k.comp(v, i));
                            }
                        }
                        let d = k.ld(xds, v0i);
                        let sq = k.ld(xds, v1i);
                        Some((xw, d, sq))
                    } else if lane_quant {
                        // The block's 32 inputs (four `uvec4`) quantised here: max, scale, eight words, Σq.
                        let four = k.u(4);
                        let c0 = k.imul(c_iter, four);
                        let c0 = match ex_at {
                            Some((_, x_off, _)) => k.iadd(c0, x_off),
                            None => c0,
                        };
                        let mut v = Vec::with_capacity(32);
                        for j in 0..4u32 {
                            let jj = k.u(j);
                            let at = k.iadd(c0, jj);
                            let xv = k.ld(x, at);
                            for i in 0..4 {
                                let xx = k.comp(xv, i);
                                v.push(k.lo_f(xx));
                                v.push(k.hi_f(xx));
                            }
                        }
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
                        xquant.map(|(xq, xd, xsum)| {
                            let eight = k.u(8);
                            let wb = k.imul(c_iter, eight);
                            let xw: Vec<_> = (0..8u32).map(|t| {
                                let tc = k.u(t);
                                let at = k.iadd(wb, tc);
                                k.sld(xq, at)
                            }).collect();
                            (xw, k.sld(xd, c_iter), k.sld(xsum, c_iter))
                        })
                    };
                    // layout 1: block `b` at `uvec4` `b + b / 8 + 1` of its row, its superblock's scales at `9 · (b / 8)`.
                    let il = if opt.layout == 1 {
                        let three = k.u(3);
                        let sb = k.shr(c_iter, three);
                        let one = k.u(1);
                        let off = k.iadd(c_iter, sb);
                        let off = k.iadd(off, one);
                        let nine = k.u(9);
                        let hdr = k.imul(sb, nine);
                        let seven = k.u(7);
                        let i8 = k.and(c_iter, seven);
                        let comp = k.shr(i8, one);
                        let odd = k.and(i8, one);
                        let is_hi = k.ieq(odd, one);
                        Some((off, hdr, comp, is_hi))
                    } else {
                        None
                    };
                    // layout 2: block `b` at `uvec4` `36 · (b / 32) + b % 32`; its scale the u16 `8 · (36 · (b / 32) + blocks) + b % 32`,
                    // `blocks` 32, or the last superblock's count.
                    let l2 = if opt.layout == 2 {
                        let five = k.u(5);
                        let sb = k.shr(c_iter, five);
                        let c31 = k.u(31);
                        let j = k.and(c_iter, c31);
                        let c36 = k.u(36);
                        let sb36 = k.imul(sb, c36);
                        let off = k.iadd(sb36, j);
                        let full = k.u(nblk / 32);
                        let is_full = k.ult(sb, full);
                        let c32 = k.u(32);
                        let tail = k.u(nblk % 32);
                        let cnt = k.select_u(is_full, c32, tail);
                        let sv = k.iadd(sb36, cnt);
                        let eight = k.u(8);
                        let sv = k.imul(sv, eight);
                        let sidx = k.iadd(sv, j);
                        Some((off, sidx))
                    } else {
                        None
                    };
                    let mut il_scale: Vec<Option<rspirv::spirv::Word>> = vec![None; rows as usize];
                    for r in 0..rows as usize {
                        let at = match il {
                            Some((off, hdr, comp, is_hi)) => {
                                let h_at = k.iadd(bases[r], hdr);
                                let hv = k.ld(w, h_at);
                                // the component `comp` of the header, its low or high f16
                                let c0 = k.comp(hv, 0);
                                let c1 = k.comp(hv, 1);
                                let c2 = k.comp(hv, 2);
                                let c3 = k.comp(hv, 3);
                                let one = k.u(1);
                                let two = k.u(2);
                                let three = k.u(3);
                                let e1 = k.ieq(comp, one);
                                let e2 = k.ieq(comp, two);
                                let e3 = k.ieq(comp, three);
                                let wd = k.select_u(e1, c1, c0);
                                let wd = k.select_u(e2, c2, wd);
                                let wd = k.select_u(e3, c3, wd);
                                let lo = k.ieee_f16(wd, false);
                                let hi = k.ieee_f16(wd, true);
                                il_scale[r] = Some(k.select_f(is_hi, hi, lo));
                                k.iadd(bases[r], off)
                            }
                            None => match l2 {
                                Some((off, sidx)) => {
                                    let si = k.iadd(sbases[r], sidx);
                                    let sv = k.ld(sc, si);
                                    il_scale[r] = Some(k.half_to_f(sv));
                                    k.iadd(bases[r], off)
                                }
                                None => k.iadd(bases[r], c_iter),
                            },
                        };
                        let wv = k.ld(w, at);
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
                        let mut p = k.f(0.0);
                        if let Some((xw, xdv, xsv)) = &xblk {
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
                            p = k.fmul(d_, *xdv);
                        } else if dry {
                            let a = k.xor(words[0], words[1]);
                            let b = k.xor(words[2], words[3]);
                            let ab = k.xor(a, b);
                            let m = k.u(0x3F7F_FFFF);
                            let ab = k.and(ab, m);
                            p = k.bits_to_f(ab);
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
                                        p = k.fma(qf, xs_all[xi / 8][xi % 8], p);
                                    }
                                }
                            }
                        }
                        let magic = k.u(0x4B00_0000);
                        let magic_f = k.f(8_388_616.0);
                        for i in 0..if q8 == 5 || dot || dry { 0 } else { per_vec as usize } {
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
                            p = k.fma(wf, xs_all[xi / 8][xi % 8], p);
                        }
                        if q8 == 2 {
                            // Σ(u·x) only: the bias and the scale at the end of the row.
                            let a = k.get(accs[r]);
                            let a = k.fadd(a, p);
                            k.set(accs[r], a);
                        } else {
                            let p = if q8 < 4 && !dot && !dry { k.fsub(p, bias) } else { p };
                            // dry 2: not even the scales (the ceiling of the weights' stream alone)
                            let sf = if opt.dry >= 2 {
                                k.f(1.0)
                            } else if let Some(sv) = il_scale[r] {
                                sv
                            } else {
                                let si = k.iadd(sbases[r], blk);
                                let sv = k.ld(sc, si);
                                k.half_to_f(sv)
                            };
                            let sf = match valid {
                                Some(ok) => {
                                    let z = k.f(0.0);
                                    k.select_f(ok, sf, z)
                                }
                                None => sf,
                            };
                            let a = k.get(accs[r]);
                            let a = k.fma(sf, p, a);
                            k.set(accs[r], a);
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
            // The rows' sums: the subgroup's, or (ksplit) the parts of K added in workgroup memory.
            // ksplit: the subgroups' sums first, then added in workgroup memory; else each row's in the loop of the stores
            // below (the order the kernel always had).
            let mut sums: Vec<rspirv::spirv::Word> = if split > 1 {
                (0..rows as usize).map(|r| {
                    let a = k.get(accs[r]);
                    k.sg_fadd(a)
                }).collect()
            } else {
                Vec::new()
            };
            if split > 1 {
                let part = k.shared(g * split * rows, true);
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
                        acc = Some(match acc { None => v, Some(a) => k.fadd(a, v) });
                    }
                    *sm = acc.expect("split ≥ 2");
                }
            }
            let first = if split > 1 {
                let z = k.u(0);
                let lead = k.ieq(kpart.expect("ksplit"), z);
                k.land(first, lead)
            } else {
                first
            };
            let sx_all = if q8 == 2 {
                let a = k.get(accx);
                Some(k.sg_fadd(a))
            } else {
                None
            };
            for r in 0..rows {
                let sum = if split > 1 {
                    sums[r as usize]
                } else {
                    let a = k.get(accs[r as usize]);
                    k.sg_fadd(a)
                };
                let rr = k.u(r);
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
        Pre::GatedNorm { .. } => "gnorm",
        Pre::Plain => "plain",
        Pre::HcAct { .. } => unreachable!(),
    };
    let bindings = base_bindings + (q8 != 0) as u32 + ex.is_some() as u32 + xpre as u32;
    let ex_tag = ex.map_or(String::new(), |e| format!("_ex{}s{}r{}{}", e.top_k, e.sxs, e.sxr, e.grouped.map_or(String::new(), |(x, st)| format!("g{x}t{st}"))));
    (format!("matvec_{pre_tag}_{kdim}x{n}_{tag}_r{rows}{}{}{ex_tag}", match ro { 0 => "", 1 => "_ro", 2 => "_nt", _ => "_ront" }, match q8 { 0 => "", 1 => "_q8", 3 => "_q4", 4 => "_q4m", 5 => "_q4h", _ => "_q8r" }) + &opt.tag(), bindings)
}
