//! LFM3-VL's image preparation on the host, shared by the engines (herbert-jit-q4's and herbert-vk-q4's towers): the
//! processor's `smart_resize` (`image_processing_lfm3_vl.py`) and torchvision 0.29's antialiased bicubic on the 8-bit
//! image, as torch runs it on bytes (`_upsample_bicubic2d_aa`), equal to the bit.

/// `smart_resize` of `image_processing_lfm3_vl.py`, Python's `round` (half to even).
pub fn smart_resize(h: usize, w: usize, factor: usize, min_pixels: usize, max_pixels: usize) -> std::result::Result<(usize, usize), String> {
    if h == 0 || w == 0 {
        return Err("an empty image".into());
    }
    if h.max(w) as f64 / h.min(w) as f64 > 200.0 {
        return Err(format!("absolute aspect ratio must be smaller than 200, got {}", h.max(w) as f64 / h.min(w) as f64));
    }
    let (hf, wf, f) = (h as f64, w as f64, factor as f64);
    let mut hb = (hf / f).round_ties_even() as usize * factor;
    let mut wb = (wf / f).round_ties_even() as usize * factor;
    if hb * wb > max_pixels {
        let beta = ((hf * wf) / max_pixels as f64).sqrt();
        hb = factor.max((hf / beta / f).floor() as usize * factor);
        wb = factor.max((wf / beta / f).floor() as usize * factor);
    } else if hb * wb < min_pixels {
        let beta = (min_pixels as f64 / (hf * wf)).sqrt();
        hb = (hf * beta / f).ceil() as usize * factor;
        wb = (wf * beta / f).ceil() as usize * factor;
    }
    Ok((hb, wb))
}

/// torch's `aa_filter` for the bicubic (`a = −0.5`, `cubic_convolution1` and `2`), in f64.
fn cubic(x: f64) -> f64 {
    let a = -0.5f64;
    let x = x.abs();
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
    } else {
        0.0
    }
}

/// The taps of one axis as torch's uint8 path computes them (`_compute_index_ranges_int16_weights`): the weights
/// of `_compute_indices_min_size_weights_aa` in f64, then rescaled to i16 with one precision for the whole axis (the
/// largest such that the largest weight times `2^(p+1)` stays under `2^15`, at most 22), rounded half away from
/// zero. For each output: its first input and the weights; and the precision.
fn taps(input: usize, output: usize) -> (Vec<(usize, Vec<i32>)>, u32) {
    let scale = input as f64 / output as f64;
    let support = if scale >= 1.0 { 2.0 * scale } else { 2.0 };
    let max_size = support.ceil() as i64 * 2 + 1;
    let invscale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    let mut wt_max = 0f64;
    let rows: Vec<(usize, Vec<f64>)> = (0..output)
        .map(|i| {
            let center = scale * (i as f64 + 0.5);
            let xmin = ((center - support + 0.5) as i64).max(0);
            let xsize = (((center + support + 0.5) as i64).min(input as i64) - xmin).clamp(0, max_size);
            let mut w: Vec<f64> = (0..xsize).map(|j| cubic(((j + xmin) as f64 - center + 0.5) * invscale)).collect();
            let mut total = 0f64;
            for &x in &w {
                total += x;
            }
            if total != 0.0 {
                for x in &mut w {
                    *x /= total;
                    wt_max = wt_max.max(*x);
                }
            }
            (xmin as usize, w)
        })
        .collect();
    let mut p = 0u32;
    while p < 22 && ((0.5 + wt_max * (1i64 << (p + 1)) as f64) as i32) < (1 << 15) {
        p += 1;
    }
    let one = (1i64 << p) as f64;
    let rows = rows
        .into_iter()
        .map(|(x0, w)| {
            let q = w
                .iter()
                .map(|&x| {
                    let v = x * one;
                    (if v < 0.0 { (-0.5 + v) as i32 } else { (0.5 + v) as i32 }) as i16 as i32
                })
                .collect();
            (x0, q)
        })
        .collect();
    (rows, p)
}

/// One output byte: `2^(p−1) + Σ t·w` in i32, shifted right by `p`, clamped to a byte.
#[inline]
fn tap_sum(p: u32, ws: &[i32], at: impl Fn(usize) -> u8) -> u8 {
    let mut acc = 1i32 << (p - 1);
    for (j, &wt) in ws.iter().enumerate() {
        acc += at(j) as i32 * wt;
    }
    (acc >> p).clamp(0, 255) as u8
}

/// torchvision's antialiased bicubic of an 8-bit RGB image, as torch runs it on bytes
/// (`upsample_separable_Nd_kernel_impl`, and the same values from its AVX2 kernel): the width then the height, each
/// pass only if that side changes, in integers on i16 weights ([`taps`]), the pass between them kept in bytes. Equal
/// to the bit to torchvision 0.29 / torch 2.15 (AVX-512 and AVX2). Each pass by bands of rows on `threads` threads.
pub fn resize_bicubic_aa(src: &[u8], h: usize, w: usize, th: usize, tw: usize, threads: usize) -> Vec<u8> {
    let threads = threads.max(1);
    let mid = if tw == w {
        src.to_vec()
    } else {
        let (hx, p) = taps(w, tw);
        let mut mid = vec![0u8; h * tw * 3];
        let band = h.div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            for (b, rows) in mid.chunks_mut(band * tw * 3).enumerate() {
                let hx = &hx;
                scope.spawn(move || {
                    for (r, line) in rows.chunks_exact_mut(tw * 3).enumerate() {
                        let row = &src[(b * band + r) * w * 3..][..w * 3];
                        for (x, (x0, ws)) in hx.iter().enumerate() {
                            for c in 0..3 {
                                line[x * 3 + c] = tap_sum(p, ws, |j| row[(x0 + j) * 3 + c]);
                            }
                        }
                    }
                });
            }
        });
        mid
    };
    if th == h {
        return mid;
    }
    let (vy, p) = taps(h, th);
    let mut out = vec![0u8; th * tw * 3];
    let band = th.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (b, rows) in out.chunks_mut(band * tw * 3).enumerate() {
            let (vy, mid) = (&vy, &mid);
            scope.spawn(move || {
                for (r, line) in rows.chunks_exact_mut(tw * 3).enumerate() {
                    let (y0, ws) = &vy[b * band + r];
                    for (i, o) in line.iter_mut().enumerate() {
                        *o = tap_sum(p, ws, |j| mid[(y0 + j) * tw * 3 + i]);
                    }
                }
            });
        }
    });
    out
}

