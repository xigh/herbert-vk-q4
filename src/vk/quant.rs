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
    quantize_q4_fit(raw, n, k, false)
}

/// Optional extra scale candidates and alternating least squares. The original
/// candidate remains eligible. No accepted step can increase blockwise SSE.
pub(crate) fn quantize_q4_fit(raw: &[u8], n: usize, k: usize, refine: bool) -> (Vec<u8>, u64, f64, f64) {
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
                        if refine && best_e > 0.0 {
                            // Include clipping and one half-step between quantisation levels.
                            for c in [-8.5f32, 7.5, -9., 8., -9.5, 8.5, -7.5, 6.5] {
                                let d = f32_to_half(m / c);
                                let scale = half_to_f32(d);
                                if scale == 0. || !scale.is_finite() { continue; }
                                let err = fit_codes(&w, scale, &mut q);
                                if err < best_e { (best_e, best_d, best_q) = (err, d, q); }
                            }
                            for _ in 0..5 {
                                let mut xq = 0f64;
                                let mut qq = 0i32;
                                for (x, v) in w.iter().zip(best_q) {
                                    let v = v as i32 - 8;
                                    xq += *x as f64 * v as f64;
                                    qq += v*v;
                                }
                                if qq == 0 { break; }
                                let d = f32_to_half((xq / qq as f64) as f32);
                                let scale = half_to_f32(d);
                                if d == best_d || scale == 0. || !scale.is_finite() { break; }
                                let err = fit_codes(&w, scale, &mut q);
                                if err >= best_e { break; }
                                (best_e, best_d, best_q) = (err, d, q);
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

/// Independent, bit-identical ranges for the large Q8 projections.
pub(crate) fn bf16_to_f16_parallel(raw: &[u8]) -> Vec<u8> {
    use rayon::prelude::*;
    if raw.len() < 524288 { return bf16_to_f16_halves(raw); }
    assert_eq!(raw.len()%2,0);
    let mut out = vec![0u8; raw.len()];
    out.par_chunks_mut(262144).zip(raw.par_chunks(262144)).for_each(|(dst,src)| {
        for (o,i) in dst.chunks_exact_mut(2).zip(src.chunks_exact(2)) {
            let v = crate::core::bf16::bf16_to_f32(u16::from_le_bytes([i[0],i[1]]));
            o.copy_from_slice(&f32_to_half(v).to_le_bytes());
        }
    });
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

#[inline]
fn fit_codes(w: &[f32;32], d: f32, q: &mut [u8;32]) -> f64 {
    let inv = 1.0 / d;
    let mut e = 0.0f64;
    for i in 0..32 {
        let v = (w[i] * inv).round().clamp(-8.,7.);
        q[i] = (v as i32 + 8) as u8;
        let r = (w[i] - v*d) as f64;
        e += r*r;
    }
    e
}

#[test]
fn q36_refinement_is_monotone() {
    let mut improved = 0;
    for b in 0..32 {
        let raw: Vec<u8> = (0..32).flat_map(|i| {
            let x = if b == 0 { 0.0 } else { ((i * 41 + b * 7) as f32).sin() * i as f32 / 31.0 };
            ((x.to_bits() >> 16) as u16).to_le_bytes()
        }).collect();
        let base = quantize_q4(&raw,1,32);
        let alt = quantize_q4_fit(&raw,1,32,true);
        assert!(alt.3 <= base.3 && alt.1 == base.1 && alt.0.len() == base.0.len());
        improved += (alt.3 < base.3) as usize;
    }
    assert!(improved > 0);
}

/// Materialize the exact half-precision reconstruction of the quantized
/// dense weights once, leaving the sparse matrices and decode compressed.
pub(crate) fn expand_q36(bytes: &[u8], so: u64, n: usize, k: usize, q8:bool) -> Vec<u16> {
    use rayon::prelude::*;
    let mut dst=vec![0u16;n*k];
    assert!(k%32==0 && bytes.len()>=so as usize+n*k/16);
    dst.par_chunks_exact_mut(32).enumerate().for_each(|(i,row)|{
        let at=so as usize+2*i;
        let d=half_to_f32(u16::from_le_bytes([bytes[at],bytes[at+1]]));
        for j in 0..32 {
            let code=if q8{
                bytes[i*32+j] as i32-128
            } else {
                let b=bytes[i*16+j/8*4+j%4];
                (((b>>(j/4%2*4))&15)^8) as i32-8
            };
            row[j]=f32_to_half(d*code as f32);
        }
    });
    dst
}

#[test]
fn q36_expanded_blocks() {
    for eight in [true,false] {
        let mut bytes=vec![0u8;260];
        for i in 0..64{
            if eight{bytes[i]=(i%16+120) as u8;}
            else{bytes[i/8*4+i%4]|=(((i%16)^8) as u8)<<(i/4%2*4);}
        }
        bytes[256..258].copy_from_slice(&f32_to_half(0.125).to_le_bytes());
        bytes[258..260].copy_from_slice(&f32_to_half(-0.25).to_le_bytes());
        for (i,v) in expand_q36(&bytes,256,2,32,eight).iter().enumerate(){
            assert_eq!(half_to_f32(*v),((i%16) as f32-8.)*if i<32{0.125}else{-0.25});
        }
    }
}

#[test]
fn qwen4_parallel_bf16_conversion() {
    // All BF16 bit patterns, including signed zeros, infinities and NaNs,
    // with an unaligned final chunk and both sides of the parallel threshold.
    let input: Vec<u8> = (0..=u16::MAX).cycle().take(262_159)
        .flat_map(u16::to_le_bytes).collect();
    for size in [0, 524_286, 524_288, input.len()] {
        assert_eq!(bf16_to_f16_parallel(&input[..size]), bf16_to_f16_halves(&input[..size]));
    }
}
