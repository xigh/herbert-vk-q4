//! Dense attention projections for complete 32-token tiles.
use super::{kernels::done, types::Emitted};
use crate::spv::{CoopElem, Elem, Kernel};

pub fn pack(sg: u32) -> Emitted {
    pack_rows(sg, 0)
}

/// Reserve unused BF16 elements between 4096-wide O inputs without changing
/// the number of active columns, the source tensor or the reduction order.
pub(super) fn pack_rows(sg: u32, pad: u32) -> Emitted {
    let mut k = Kernel::new(128, sg);
    let x = k.buffer(0, Elem::F32);
    let y = k.buffer(1, Elem::U16);
    let g = k.flat_group();
    let wg = k.u(128);
    let base = k.imul(g, wg);
    let lane = k.local_id();
    let i = k.iadd(base, lane);
    let v = k.ld(x, i);
    let bits = k.f_to_bits(v);
    let shift = k.u(16);
    let hi = k.shr(bits, shift);
    let one = k.u(1);
    let odd = k.and(hi, one);
    let half = k.u(0x7fff);
    let bias = k.iadd(half, odd);
    let rounded = k.iadd(bits, bias);
    let value = k.shr(rounded, shift);
    let dst = if pad == 0 {
        i
    } else {
        let width = k.u(4096);
        let row = k.udiv(i, width);
        let padding = k.u(pad);
        let offset = k.imul(row, padding);
        k.iadd(i, offset)
    };
    k.st(y, dst, value);
    done("gpt_oss_pack_bf16", k, 2)
}

/// Each subgroup reuses both halves of each operand across four accumulators.
/// Groups cover 32 tokens x 32 channels. The host falls back on partial tiles.
pub fn project(width: u32, rows: u32, residual: bool, sg: u32) -> Emitted {
    project_tiled(width, rows, residual, sg, 32, 32)
}

pub fn project_tiled(
    width: u32,
    rows: u32,
    residual: bool,
    sg: u32,
    msize: u32,
    nsize: u32,
) -> Emitted {
    project_strided(width, rows, residual, sg, msize, nsize, [0, 0])
}

pub(super) fn project_strided(
    width: u32,
    rows: u32,
    residual: bool,
    sg: u32,
    msize: u32,
    nsize: u32,
    pad: [u32; 2],
) -> Emitted {
    let [x_stride, w_stride] = pad.map(|p| width + p);
    assert!(matches!(msize, 32 | 64) && matches!(nsize, 32 | 64));
    assert!(rows.is_multiple_of(nsize) && width.is_multiple_of(16));
    let nr = (nsize / 16) as usize;
    let mr = (msize / 16) as usize;
    let mut k = Kernel::new(sg, sg);
    k.vulkan_memory_model();
    let weights = k.buffer(0, Elem::U16);
    let inputs = k.buffer(1, Elem::U16);
    let output = k.buffer(2, Elem::F32);
    let bias = k.buffer(3, Elem::F32);
    let skip = residual.then(|| k.buffer(4, Elem::F32));
    if std::env::var("GPT_OSS_VK_READ_ONLY").as_deref() == Ok("1") {
        for buf in [weights, inputs, bias].into_iter().chain(skip) {
            k.readonly(buf);
        }
    }
    let a = k.coopmat_type(CoopElem::Bf16, 16, 16, 0);
    let b = k.coopmat_type(CoopElem::Bf16, 16, 16, 1);
    let c = k.coopmat_type(CoopElem::F32, 16, 16, 2);
    let g = k.flat_group();
    let ntiles = k.u(rows / nsize);
    let tile_m = k.udiv(g, ntiles);
    let tile_n = k.umod(g, ntiles);
    let tile = k.u(msize);
    let m0 = k.imul(tile_m, tile);
    let tile = k.u(nsize);
    let n0 = k.imul(tile_n, tile);
    let step = k.u(16);
    let mut tile_offsets = |start, count: usize| {
        (0..count)
            .map(|i| {
                let dim = k.u(i as u32 * 16);
                k.iadd(start, dim)
            })
            .collect::<Vec<_>>()
    };
    let m = tile_offsets(m0, mr);
    let n = tile_offsets(n0, nr);
    let dim = k.u(width);
    let stride = k.u(rows);
    let x_pitch = k.u(x_stride);
    let w_pitch = k.u(w_stride);
    let x_base = m.iter().map(|&v| k.imul(v, x_pitch)).collect::<Vec<_>>();
    let w_base = n.iter().map(|&v| k.imul(v, w_pitch)).collect::<Vec<_>>();
    let zero = k.coopmat_zero(c);
    let sums = (0..mr * nr).map(|_| k.var_of(c, zero)).collect::<Vec<_>>();
    let start = k.u(0);
    k.for_(start, dim, step, |k, base| {
        let x = x_base
            .iter()
            .map(|&v| {
                let at = k.iadd(v, base);
                k.coop_load(a, inputs, at, false, x_stride)
            })
            .collect::<Vec<_>>();
        let w = w_base
            .iter()
            .map(|&v| {
                let at = k.iadd(v, base);
                k.coop_load(b, weights, at, true, w_stride)
            })
            .collect::<Vec<_>>();
        for i in 0..mr * nr {
            let sum = k.get(sums[i]);
            let sum = k.coop_muladd(c, x[i / nr], w[i % nr], sum);
            k.set(sums[i], sum);
        }
    });
    let offsets = n
        .iter()
        .map(|&at| k.coop_load(c, bias, at, false, 0))
        .collect::<Vec<_>>();
    for i in 0..mr * nr {
        let row = k.imul(m[i / nr], stride);
        let at = k.iadd(row, n[i % nr]);
        let sum = k.get(sums[i]);
        let mut result = k.coop_add(c, sum, offsets[i % nr]);
        if let Some(skip) = skip {
            let value = k.coop_load(c, skip, at, false, rows);
            result = k.coop_add(c, result, value);
        }
        k.coop_store(output, at, result, rows);
    }
    done(
        format!("gpt_oss_dense_mma_{width}_{rows}_{msize}x{nsize}"),
        k,
        4 + u32::from(residual),
    )
}
