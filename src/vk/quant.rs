//! The weights' quantisers, shared by the Gemma and Qwen3.5 engines: Q4_0 from the checkpoint's bf16 bits, int8 (per block of
//! 32 or per row) from f16 halves. Their layouts are what the Q4 and int8 matvecs (`kernels.rs`) and GEMMs (`prefill.rs`) read.

use crate::core::half16::{from_f32 as f32_to_half, to_f32 as half_to_f32};

/// `raw` (`[n][k]` bf16 bits, as the checkpoint has them) as Q4_0: per block of 32 along `k`, `w ≈ d·q` with `q` in `[-8, 7]`
/// stored as a two's complement nibble and `d` an f16. A block is one `uvec4`; byte `b` of its word `i` holds weight `8i + b` in
/// its low nibble and `8i + 4 + b` in its high one, so that `word & 0x0F0F0F0F` and `(word >> 4) & 0x0F0F0F0F` are four
/// consecutive weights each, one per byte (the prefill GEMM widens them to s8 that way).
/// `d` is the one of the 15 candidates `m / c` (`m` the signed value of largest magnitude, `c` in `-8..=7`, `c ≠ 0`) that
/// reconstructs the block with the least squared error: a QAT checkpoint (`…-qat-q4_0-unquantized`) sits on such a grid and
/// comes back exactly, up to the f16 rounding of `d`. The bytes `[data (n·k/2, padded to 256)][scales (n·k/32 f16)]`, the
/// scales' offset, and the sums of squares of the weights and of the error.
pub(crate) fn quantize_q4(raw: &[u8], n: usize, k: usize) -> (Vec<u8>, u64, f64, f64) {
    assert!(k % 32 == 0 && raw.len() == 2 * n * k, "q4: {n}x{k}, {} bytes", raw.len());
    let nk2 = n * k / 2;
    let so = (nk2 as u64).next_multiple_of(256);
    let nblk = k / 32;
    let mut out = vec![0u8; so as usize + n * nblk * 2];
    let (data, scales) = out.split_at_mut(so as usize);
    let threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(32);
    let per = n.div_ceil(threads);
    let mut sums = Vec::new();
    std::thread::scope(|s| {
        let (mut d, mut sc) = (&mut data[..nk2], &mut scales[..]);
        let mut handles = Vec::new();
        for t in 0..threads {
            let r0 = t * per;
            if r0 >= n {
                break;
            }
            let r1 = ((t + 1) * per).min(n);
            let (dh, dr) = d.split_at_mut((r1 - r0) * k / 2);
            d = dr;
            let (sh, sr) = sc.split_at_mut((r1 - r0) * nblk * 2);
            sc = sr;
            let src = &raw[2 * r0 * k..2 * r1 * k];
            handles.push(s.spawn(move || {
                let (mut ss_w, mut ss_e) = (0f64, 0f64);
                let mut w = [0f32; 32];
                let mut q = [0u8; 32];
                let mut best_q = [0u8; 32];
                for blk in 0..(r1 - r0) * nblk {
                    let off = 64 * blk;
                    let mut m = 0f32;
                    for (i, wi) in w.iter_mut().enumerate() {
                        *wi = crate::core::bf16::bf16_to_f32(u16::from_le_bytes([src[off + 2 * i], src[off + 2 * i + 1]]));
                        if wi.abs() > m.abs() {
                            m = *wi;
                        }
                        ss_w += (*wi as f64) * (*wi as f64);
                    }
                    let (mut best_e, mut best_d) = (f64::INFINITY, 0u16);
                    if m != 0.0 {
                        for c in [-8i32, 7, -7, 6, -6, 5, -5, 4, -4, 3, -3, 2, -2, 1, -1] {
                            let dh16 = f32_to_half(m / c as f32);
                            let dq = half_to_f32(dh16);
                            if dq == 0.0 || !dq.is_finite() {
                                continue;
                            }
                            let inv = 1.0 / dq;
                            let mut e = 0f64;
                            for (i, wi) in w.iter().enumerate() {
                                let qi = (wi * inv).round().clamp(-8.0, 7.0);
                                q[i] = (qi as i32 + 8) as u8;
                                let r = (*wi - dq * qi) as f64;
                                e += r * r;
                            }
                            if e < best_e {
                                (best_e, best_d) = (e, dh16);
                                best_q = q;
                            }
                        }
                    } else {
                        (best_e, best_q) = (0.0, [8u8; 32]);
                    }
                    if !best_e.is_finite() {
                        // Every candidate scale rounds to 0 in f16: the block reads as zeros.
                        (best_e, best_q) = (w.iter().map(|&v| (v as f64) * (v as f64)).sum(), [8u8; 32]);
                    }
                    ss_e += best_e;
                    for i in 0..4 {
                        for b in 0..4 {
                            dh[16 * blk + 4 * i + b] = ((best_q[8 * i + b] ^ 8) & 15) | (((best_q[8 * i + 4 + b] ^ 8) & 15) << 4);
                        }
                    }
                    sh[2 * blk..2 * blk + 2].copy_from_slice(&best_d.to_le_bytes());
                }
                (ss_w, ss_e)
            }));
        }
        sums = handles.into_iter().map(|h| h.join().expect("q4 quantiser thread")).collect();
    });
    let (ss_w, ss_e) = sums.iter().fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
    (out, so, ss_w, ss_e)
}

/// `halves` (`[n][k]` f16 bits) as offset-binary int8 (`q + 128`) in blocks of 32 along `k` with an f16 scale each
/// (`max|w| / 127`): the bytes `[data (n·k, padded to 256)][scales (n·k/32 f16)]` and the scales' offset.
pub(crate) fn quantize_q8(halves: &[u8], n: usize, k: usize, row_scale: bool) -> (Vec<u8>, u64) {
    assert!(k % 32 == 0 && halves.len() == 2 * n * k, "q8: {n}x{k}, {} bytes", halves.len());
    let nk = n * k;
    let so = (nk as u64).next_multiple_of(256);
    let nblk = k / 32;
    // Per row: one f32 scale and the f32 sum of the signed values (the u8·u8 GEMM's correction), 8 bytes a row.
    let scale_bytes = if row_scale { n * 8 } else { n * nblk * 2 };
    let mut out = vec![0u8; so as usize + scale_bytes];
    let (data, scales) = out.split_at_mut(so as usize);
    let threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(32);
    let per = n.div_ceil(threads);
    std::thread::scope(|s| {
        let (mut d, mut sc) = (&mut data[..nk], &mut scales[..]);
        for t in 0..threads {
            let r0 = t * per;
            if r0 >= n {
                break;
            }
            let r1 = ((t + 1) * per).min(n);
            let (dh, dr) = d.split_at_mut((r1 - r0) * k);
            d = dr;
            let (sh, sr) = sc.split_at_mut(if row_scale { (r1 - r0) * 8 } else { (r1 - r0) * nblk * 2 });
            sc = sr;
            let src = &halves[2 * r0 * k..2 * r1 * k];
            s.spawn(move || {
                if row_scale {
                    for r in 0..r1 - r0 {
                        let off = 2 * r * k;
                        let mut amax = 0f32;
                        for i in 0..k {
                            amax = amax.max(half_to_f32(u16::from_le_bytes([src[off + 2 * i], src[off + 2 * i + 1]])).abs());
                        }
                        let scale = amax / 127.0;
                        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                        let mut sum = 0i64;
                        for i in 0..k {
                            let wv = half_to_f32(u16::from_le_bytes([src[off + 2 * i], src[off + 2 * i + 1]]));
                            let q = (wv * inv).round().clamp(-127.0, 127.0) as i32;
                            dh[r * k + i] = (q + 128) as u8;
                            sum += q as i64;
                        }
                        sh[8 * r..8 * r + 4].copy_from_slice(&scale.to_le_bytes());
                        sh[8 * r + 4..8 * r + 8].copy_from_slice(&(sum as f32).to_le_bytes());
                    }
                    return;
                }
                for r in 0..r1 - r0 {
                    for b in 0..nblk {
                        let off = 2 * (r * k + b * 32);
                        let mut w = [0f32; 32];
                        let mut amax = 0f32;
                        for (i, wi) in w.iter_mut().enumerate() {
                            *wi = half_to_f32(u16::from_le_bytes([src[off + 2 * i], src[off + 2 * i + 1]]));
                            amax = amax.max(wi.abs());
                        }
                        let dh16 = f32_to_half(amax / 127.0);
                        let dq = half_to_f32(dh16);
                        let inv = if dq > 0.0 { 1.0 / dq } else { 0.0 };
                        for (i, wi) in w.iter().enumerate() {
                            let q = (wi * inv).round().clamp(-127.0, 127.0) as i32;
                            dh[r * k + b * 32 + i] = (q + 128) as u8;
                        }
                        let at = 2 * (r * nblk + b);
                        sh[at..at + 2].copy_from_slice(&dh16.to_le_bytes());
                    }
                }
            });
        }
    });
    (out, so)
}

/// bf16 bits as f16 halves (`quantize_q8` reads f16), rounded to nearest even.
pub(crate) fn bf16_to_f16_halves(raw: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; raw.len()];
    for (o, i) in out.chunks_exact_mut(2).zip(raw.chunks_exact(2)) {
        let v = crate::core::bf16::bf16_to_f32(u16::from_le_bytes([i[0], i[1]]));
        o.copy_from_slice(&f32_to_half(v).to_le_bytes());
    }
    out
}

/// [`quantize_q4`]'s bytes of an `n × k` matrix with `extra` zero rows appended: what it writes for the padded matrix (a block
/// of zeros is `d = 0` and zero nibbles), without quantising the zeros. The DeltaNet projection's padding (`proj.pad`) depends
/// on the GEMM's tile; the Q4 cache keeps the matrix without it.
pub(crate) fn pad_q4(bytes: &[u8], so: u64, n: usize, k: usize, extra: usize) -> (Vec<u8>, u64) {
    let (nk2, scales) = (n * k / 2, n * (k / 32) * 2);
    assert!(bytes.len() == so as usize + scales, "pad_q4: {n}x{k}, {} bytes, scales at {so}", bytes.len());
    let n2 = n + extra;
    let so2 = ((n2 * k / 2) as u64).next_multiple_of(256);
    let mut out = vec![0u8; so2 as usize + n2 * (k / 32) * 2];
    out[..nk2].copy_from_slice(&bytes[..nk2]);
    out[so2 as usize..so2 as usize + scales].copy_from_slice(&bytes[so as usize..]);
    (out, so2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_padding_equals_quantised_zeros() {
        let (n, k, extra) = (3, 96, 5);
        let mut raw = Vec::new();
        for i in 0..n * k {
            let v = ((i * 37) % 101) as f32 / 50.0 - 1.0;
            raw.extend_from_slice(&crate::core::bf16::f32_to_bf16(v).to_le_bytes());
        }
        let (b, so, sw, se) = quantize_q4(&raw, n, k);
        let mut padded = raw.clone();
        padded.resize(2 * (n + extra) * k, 0);
        let (b2, so2, sw2, se2) = quantize_q4(&padded, n + extra, k);
        assert_eq!(pad_q4(&b, so, n, k, extra), (b2, so2));
        assert_eq!((sw, se), (sw2, se2));
    }

    /// A weight `j` of row `r` back from the Q4_0 bytes, as the kernels read them.
    fn q4_at(bytes: &[u8], so: u64, k: usize, r: usize, j: usize) -> f32 {
        let blk = (r * k + j) / 32;
        // in the block, weight t: word t / 8, byte t % 4, high nibble for t % 8 >= 4
        let t = j % 32;
        let (i, b, hi) = (t / 8, t % 4, t % 8 >= 4);
        let byte = bytes[16 * blk + 4 * i + b];
        let nib = if hi { byte >> 4 } else { byte & 15 } as i32;
        let q = if nib >= 8 { nib - 16 } else { nib };
        let d = half_to_f32(u16::from_le_bytes([bytes[so as usize + 2 * blk], bytes[so as usize + 2 * blk + 1]]));
        d * q as f32
    }

    #[test]
    fn q4_grid_comes_back_exactly() {
        // Two rows of 64 on a 4-bit grid of step 2^-6: the quantiser must find it.
        let (n, k) = (2, 64);
        let mut raw = Vec::new();
        let mut want = Vec::new();
        for i in 0..n * k {
            let q = ((i * 7) % 16) as i32 - 8;
            let v = q as f32 / 64.0;
            want.push(v);
            raw.extend_from_slice(&crate::core::bf16::f32_to_bf16(v).to_le_bytes());
        }
        let (bytes, so, _, se) = quantize_q4(&raw, n, k);
        assert_eq!(se, 0.0);
        for r in 0..n {
            for j in 0..k {
                assert_eq!(q4_at(&bytes, so, k, r, j), want[r * k + j], "row {r} col {j}");
            }
        }
    }

    #[test]
    fn q8_rows() {
        let (n, k) = (3, 64);
        let raw: Vec<u8> = (0..n * k).flat_map(|i| crate::core::bf16::f32_to_bf16((i as f32 - 90.0) / 50.0).to_le_bytes()).collect();
        let (bytes, so) = quantize_q8(&bf16_to_f16_halves(&raw), n, k, true);
        for r in 0..n {
            let s = f32::from_le_bytes(bytes[so as usize + 8 * r..so as usize + 8 * r + 4].try_into().unwrap());
            for j in 0..k {
                let w = crate::core::bf16::bf16_to_f32(u16::from_le_bytes([raw[2 * (r * k + j)], raw[2 * (r * k + j) + 1]]));
                let q = bytes[r * k + j] as i32 - 128;
                assert!((q as f32 * s - w).abs() <= s / 2.0 + 1e-6, "row {r} col {j}");
            }
        }
    }
}

/// Signed Q8, as on Metal (absmax / 127, f32 scale per group). Vulkan puts
/// all scales after the codes so rows and expert slices remain contiguous.
pub(crate) fn quantize_olala_q8(raw: &[u8], group: usize) -> Vec<u8> {
    assert!(matches!(group, 16 | 32 | 64) && raw.len().is_multiple_of(2 * group));
    let n = raw.len() / 2;
    let mut out = vec![0; n + n / group * 4];
    let (codes, scales) = out.split_at_mut(n);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(32);
    let chunk = (n / group).div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for ((src, dst), ds) in raw.chunks(2 * group * chunk)
            .zip(codes.chunks_mut(group * chunk)).zip(scales.chunks_mut(4 * chunk)) {
            s.spawn(move || {
                for ((b, q), d) in src.chunks_exact(2 * group)
                    .zip(dst.chunks_exact_mut(group)).zip(ds.chunks_exact_mut(4)) {
                    let mut a = [0.0f32; 64];
                    let mut m = 0.0f32;
                    for (x, p) in a.iter_mut().zip(b.chunks_exact(2)) {
                        *x = crate::core::bf16::bf16_to_f32(u16::from_le_bytes([p[0], p[1]]));
                        m = m.max(x.abs());
                    }
                    let scale = m / 127.0;
                    let inv = if scale > 0.0 { scale.recip() } else { 0.0 };
                    d.copy_from_slice(&scale.to_le_bytes());
                    for (v, x) in q.iter_mut().zip(a) {
                        *v = (x * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                    }
                }
            });
        }
    });
    out
}

#[test]
fn signed_q8_layout_and_scales() {
    for g in [16, 32, 64] {
        let w: Vec<f32> = (0..g * 3).map(|i| [0., 1., 1024.][i / g] * [-127., 127., -1., 0.][i % 4]).collect();
        let raw: Vec<u8> = w.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let data = quantize_olala_q8(&raw, g);
        assert_eq!(data.len(), w.len() + 12);
        for (i, &v) in w.iter().enumerate() {
            let at = w.len() + 4 * (i / g);
            let d = f32::from_le_bytes(data[at..at + 4].try_into().unwrap());
            assert_eq!(v, (data[i] as i8 as f32) * d);
        }
    }
}
