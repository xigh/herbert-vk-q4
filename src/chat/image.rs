//! An image as the Gemma-4 processor prepares it: converted to RGB, resized
//! (bicubic, aspect ratio kept, both sides a multiple of `patch · pooling`,
//! at most `max_soft_tokens · pooling²` patches), rescaled to `[0, 1]`, cut in
//! `patch × patch` patches in raster order, and mapped to `2·(p − ½)` in the engine's 16-bit format. 12B's encoder-free
//! embedder (`Gemma4UnifiedImageProcessor`) takes the same resize, its `pool × pool` groups of patches merged (the image cut
//! in `patch · pool`-wide patches in raster order) and the values left in `[0, 1]`.
//!
//! The resize is Pillow's: the same support, coefficients and fixed-point
//! rounding (8-bit path, 22 fractional bits), horizontal pass then vertical.

use crate::core::bf16::Bf16;
use crate::core::half16::from_f32 as f32_to_half;
use crate::core::error::{HerbertError, Result};
use std::path::Path;

pub struct Prepared {
    /// `[rows][3 · patch²]`, patch pixels in raster order, channels interleaved; empty when the device resizes and cuts (`device`).
    pub patches: Vec<Bf16>,
    pub grid_w: usize,
    pub grid_h: usize,
    pub device: Option<DeviceImage>,
    /// 12B's merged patches (`patch · pool` wide, one soft token each, the grid counted in them), values in `[0, 1]`.
    pub merged: bool,
}

impl Prepared {
    /// The soft tokens the image makes: one per `pool × pool` patches, one per merged patch.
    pub fn soft(&self, pool: usize) -> usize {
        if self.merged {
            self.grid_w * self.grid_h
        } else {
            self.grid_w * self.grid_h / (pool * pool)
        }
    }
}

/// What the device's resize holds: input rows and columns, output rows and columns.
pub const DEVICE_MAX_H: usize = 4096;
pub const DEVICE_MAX_W: usize = 4096;
pub const DEVICE_MAX_T: usize = 2048;

/// An RGB image still at its own size, for the device to resize and cut (exact integer arithmetic, Pillow's 8-bit path).
pub struct DeviceImage {
    pub rgb: Vec<u8>,
    pub h: usize,
    pub w: usize,
    pub th: usize,
    pub tw: usize,
}

/// The taps of one resize pass for the device, `taps` slots per output index: first input, count, coefficients (i32 as u32); `None`
/// when a tap list does not fit.
pub fn device_taps(input: usize, output: usize, taps: usize) -> Option<(Vec<u32>, Vec<u32>, Vec<u32>)> {
    let c = coefficients(input, output);
    let (mut mn, mut ln, mut k) = (Vec::with_capacity(output), Vec::with_capacity(output), vec![0u32; output * taps]);
    for (i, (xmin, v)) in c.iter().enumerate() {
        if v.len() > taps {
            return None;
        }
        mn.push(*xmin as u32);
        ln.push(v.len() as u32);
        for (j, &kv) in v.iter().enumerate() {
            k[i * taps + j] = kv as i32 as u32;
        }
    }
    Some((mn, ln, k))
}

/// The engine's 16-bit value of every 8-bit pixel value: `2·(v/255 − ½)` as [`patchify`] makes it.
pub fn pixel_lut() -> Vec<u16> {
    lut(true)
}

/// The same rescaled to `[0, 1]` only (12B's encoder-free embedder: `do_normalize` off).
pub fn pixel_lut_unit() -> Vec<u16> {
    lut(false)
}

/// Rescaled in f64 then f32, `2·(x − ½)` in f32 when `centered`, then the 16-bit format.
fn lut(centered: bool) -> Vec<u16> {
    (0..256u32)
        .map(|v| {
            let r = (v as f64 * 0.00392156862745098) as f32;
            f32_to_half(if centered { 2.0 * (r - 0.5) } else { r })
        })
        .collect()
}

/// Decode the image and keep it at its size, with the target the processor resizes to.
pub fn prepare_device(path: &Path, patch: usize, pool: usize, max_soft_tokens: usize) -> Result<Prepared> {
    let img = image::open(path).map_err(|e| HerbertError::Backend(format!("{}: {e}", path.display())))?.to_rgb8();
    let (h, w) = (img.height() as usize, img.width() as usize);
    prepare_device_rgb(img.into_raw(), h, w, patch, pool, max_soft_tokens)
}

/// [`prepare_device`] of an image already decoded (`rgb`: `h` rows of `w` pixels, 3 bytes each).
pub fn prepare_device_rgb(rgb: Vec<u8>, h: usize, w: usize, patch: usize, pool: usize, max_soft_tokens: usize) -> Result<Prepared> {
    device_rgb(rgb, h, w, patch, pool, max_soft_tokens, false)
}

/// [`prepare_device_rgb`] for 12B's encoder-free embedder (merged patches, [`prepare_rgb_merged`] on the host when it does not fit).
pub fn prepare_device_rgb_merged(rgb: Vec<u8>, h: usize, w: usize, patch: usize, pool: usize, max_soft_tokens: usize) -> Result<Prepared> {
    device_rgb(rgb, h, w, patch, pool, max_soft_tokens, true)
}

/// [`prepare_for`] of the image at `path`.
pub fn prepare_path_for(path: &Path, patch: usize, pool: usize, max_soft_tokens: usize, merged: bool, host: bool) -> Result<Prepared> {
    let img = image::open(path).map_err(|e| HerbertError::Backend(format!("{}: {e}", path.display())))?.to_rgb8();
    let (h, w) = (img.height() as usize, img.width() as usize);
    prepare_for(img.into_raw(), h, w, patch, pool, max_soft_tokens, merged, host)
}

/// One image decoded (`rgb`: `h` rows of `w` pixels) as a checkpoint's vision takes it: merged patches (`merged`, 12B) or the
/// tower's, resized and cut on the host (`host`) or on the device.
#[allow(clippy::too_many_arguments)]
pub fn prepare_for(rgb: Vec<u8>, h: usize, w: usize, patch: usize, pool: usize, max_soft_tokens: usize, merged: bool, host: bool) -> Result<Prepared> {
    match (merged, host) {
        (false, true) => prepare_rgb(&rgb, h, w, patch, pool, max_soft_tokens),
        (true, true) => prepare_rgb_merged(&rgb, h, w, patch, pool, max_soft_tokens),
        (m, false) => device_rgb(rgb, h, w, patch, pool, max_soft_tokens, m),
    }
}

fn device_rgb(rgb: Vec<u8>, h: usize, w: usize, patch: usize, pool: usize, max_soft_tokens: usize, merged: bool) -> Result<Prepared> {
    let (th, tw) = target_size(h, w, patch, max_soft_tokens * pool * pool, pool)?;
    // Too big for the device's buffers or tap tables: the host path.
    let taps = crate::vk::gemma_rows_kernels::RESIZE_TAPS as usize;
    let fits = h <= DEVICE_MAX_H && w <= DEVICE_MAX_W && tw <= DEVICE_MAX_T && th <= DEVICE_MAX_T && device_taps(w, tw, taps).is_some() && device_taps(h, th, taps).is_some();
    if !fits {
        return if merged { prepare_rgb_merged(&rgb, h, w, patch, pool, max_soft_tokens) } else { prepare_rgb(&rgb, h, w, patch, pool, max_soft_tokens) };
    }
    let side = if merged { patch * pool } else { patch };
    Ok(Prepared { patches: Vec::new(), grid_w: tw / side, grid_h: th / side, device: Some(DeviceImage { rgb, h, w, th, tw }), merged })
}

/// The size the processor resizes to (`get_aspect_ratio_preserving_size`).
pub fn target_size(h: usize, w: usize, patch: usize, max_patches: usize, pool: usize) -> Result<(usize, usize)> {
    let total = (h * w) as f64;
    let target_px = (max_patches * patch * patch) as f64;
    let factor = (target_px / total).sqrt();
    let side = pool * patch;
    let mut th = ((factor * h as f64) / side as f64).floor() as usize * side;
    let mut tw = ((factor * w as f64) / side as f64).floor() as usize * side;
    if th == 0 && tw == 0 {
        return Err(HerbertError::Backend("image too small: it resizes to 0 × 0".into()));
    }
    let max_side = (max_patches / (pool * pool)) * side;
    if th == 0 {
        th = side;
        tw = ((w / h) * side).min(max_side);
    } else if tw == 0 {
        tw = side;
        th = ((h / w) * side).min(max_side);
    }
    Ok((th, tw))
}

fn bicubic(x: f64) -> f64 {
    let a = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

/// Pillow's `precompute_coeffs` for the bicubic filter, in 8-bit fixed point:
/// per output pixel, `(first input index, coefficients)`.
fn coefficients(input: usize, output: usize) -> Vec<(usize, Vec<i64>)> {
    let scale = input as f64 / output as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ss = 1.0 / filterscale;
    (0..output)
        .map(|xx| {
            let center = (xx as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = (((center + support + 0.5) as i64).min(input as i64) as usize).saturating_sub(xmin);
            let mut k: Vec<f64> = (0..xmax).map(|x| bicubic((x as f64 + xmin as f64 - center + 0.5) * ss)).collect();
            let ww: f64 = k.iter().sum();
            if ww != 0.0 {
                k.iter_mut().for_each(|v| *v /= ww);
            }
            let fixed = k
                .iter()
                .map(|&v| if v < 0.0 { (-0.5 + v * (1 << 22) as f64) as i64 } else { (0.5 + v * (1 << 22) as f64) as i64 })
                .collect();
            (xmin, fixed)
        })
        .collect()
}

fn clip8(v: i64) -> u8 {
    (v >> 22).clamp(0, 255) as u8
}

/// RGB `[h][w][3]` resized to `(th, tw)` the way Pillow does.
fn resize(src: &[u8], h: usize, w: usize, th: usize, tw: usize) -> Vec<u8> {
    let mut cur = src.to_vec();
    let (mut ch, mut cw) = (h, w);
    if tw != w {
        let coeffs = coefficients(w, tw);
        let mut out = vec![0u8; ch * tw * 3];
        for y in 0..ch {
            for (x, (xmin, k)) in coeffs.iter().enumerate() {
                for c in 0..3 {
                    let mut ss = 1i64 << 21;
                    for (i, &kv) in k.iter().enumerate() {
                        ss += cur[(y * cw + xmin + i) * 3 + c] as i64 * kv;
                    }
                    out[(y * tw + x) * 3 + c] = clip8(ss);
                }
            }
        }
        cur = out;
        cw = tw;
    }
    if th != h {
        let coeffs = coefficients(h, th);
        let mut out = vec![0u8; th * cw * 3];
        for (y, (ymin, k)) in coeffs.iter().enumerate() {
            for x in 0..cw {
                for c in 0..3 {
                    let mut ss = 1i64 << 21;
                    for (i, &kv) in k.iter().enumerate() {
                        ss += cur[((ymin + i) * cw + x) * 3 + c] as i64 * kv;
                    }
                    out[(y * cw + x) * 3 + c] = clip8(ss);
                }
            }
        }
        cur = out;
        ch = th;
    }
    let _ = ch;
    cur
}

/// Patches of an RGB image (already the target size), `2·(x − ½)` when `centered`, else in `[0, 1]`.
fn patchify(rgb: &[u8], h: usize, w: usize, patch: usize, centered: bool) -> Vec<Bf16> {
    let (ph, pw) = (h / patch, w / patch);
    let mut out = Vec::with_capacity(ph * pw * patch * patch * 3);
    for py in 0..ph {
        for px in 0..pw {
            for y in 0..patch {
                for x in 0..patch {
                    for c in 0..3 {
                        let v = rgb[((py * patch + y) * w + px * patch + x) * 3 + c];
                        // rescale in f64 then f32, `2·(x − ½)` in f32, then bf16.
                        let r = (v as f64 * 0.00392156862745098) as f32;
                        out.push(f32_to_half(if centered { 2.0 * (r - 0.5) } else { r }));
                    }
                }
            }
        }
    }
    out
}

/// Decode, resize and patchify the image at `path` for a tower of `patch`,
/// pooling `pool`, at most `max_soft_tokens` soft tokens.
pub fn prepare(path: &Path, patch: usize, pool: usize, max_soft_tokens: usize) -> Result<Prepared> {
    let img = image::open(path).map_err(|e| HerbertError::Backend(format!("{}: {e}", path.display())))?.to_rgb8();
    prepare_rgb(img.as_raw(), img.height() as usize, img.width() as usize, patch, pool, max_soft_tokens)
}

pub fn prepare_rgb(rgb: &[u8], h: usize, w: usize, patch: usize, pool: usize, max_soft_tokens: usize) -> Result<Prepared> {
    let (th, tw) = target_size(h, w, patch, max_soft_tokens * pool * pool, pool)?;
    let resized = if th == h && tw == w { rgb.to_vec() } else { resize(rgb, h, w, th, tw) };
    Ok(Prepared { patches: patchify(&resized, th, tw, patch, true), grid_w: tw / patch, grid_h: th / patch, device: None, merged: false })
}

/// The same for 12B's encoder-free embedder (`Gemma4UnifiedImageProcessor`): the same resize, then the `pool × pool` groups
/// of `patch`-wide patches merged (`patches_merge`), which is the image cut in `patch · pool`-wide patches in raster order,
/// each its pixels row by row, channels interleaved; the values rescaled to `[0, 1]`, not centered. The grid comes back in
/// merged patches (one soft token each).
pub fn prepare_rgb_merged(rgb: &[u8], h: usize, w: usize, patch: usize, pool: usize, max_soft_tokens: usize) -> Result<Prepared> {
    let (th, tw) = target_size(h, w, patch, max_soft_tokens * pool * pool, pool)?;
    let resized = if th == h && tw == w { rgb.to_vec() } else { resize(rgb, h, w, th, tw) };
    let side = patch * pool;
    Ok(Prepared { patches: patchify(&resized, th, tw, side, false), grid_w: tw / side, grid_h: th / side, device: None, merged: true })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 12B's merged patches: raster order of `side`-wide patches, pixels row by row, channels interleaved, values in `[0, 1]`;
    /// the soft tokens one per merged patch, one per `pool²` of the tower's.
    #[test]
    fn merged_patches_in_raster_order() {
        let (h, w, side) = (4, 6, 2);
        let rgb: Vec<u8> = (0..h * w * 3).map(|i| (i * 7) as u8).collect();
        let p = patchify(&rgb, h, w, side, false);
        let unit = pixel_lut_unit();
        // Patch (0, 1), its second row, the green of its first pixel: pixel (y 1, x 2).
        assert_eq!(p[(side * side + side) * 3 + 1], unit[rgb[(w + 2) * 3 + 1] as usize]);
        // Patch (1, 2), its first pixel's blue: pixel (y 2, x 4).
        assert_eq!(p[(5 * side * side) * 3 + 2], unit[rgb[(2 * w + 4) * 3 + 2] as usize]);
        assert_eq!(unit[255], f32_to_half(1.0));
        assert_eq!(pixel_lut()[0], f32_to_half(-1.0));
        let merged = Prepared { patches: Vec::new(), grid_w: 19, grid_h: 14, device: None, merged: true };
        let tower = Prepared { patches: Vec::new(), grid_w: 57, grid_h: 42, device: None, merged: false };
        assert_eq!((merged.soft(3), tower.soft(3)), (266, 266));
    }
}
