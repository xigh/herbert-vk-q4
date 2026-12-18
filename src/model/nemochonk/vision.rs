//! Pixtral visual path. Channel-major 14x14 patches, native complex 2D
//! RoPE, channel-first 2x2 unfold and row separators from Tekken v15.
use super::{
    engine::{dot, silu, softmax},
    *,
};
use image::RgbaImage;

const P: usize = 14;
const N: usize = 2048;
const HD: usize = 128;
const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

fn grid(w: usize, h: usize) -> (usize, usize) {
    let scale = (w.max(h) as f64 / 1540.).max(1.);
    let side = |n: usize| {
        ((n as f64 / scale).round_ties_even() as usize)
            .max(1)
            .div_ceil(P * 2)
            * 2
    };
    (side(w), side(h))
}

// Area interpolation, independently along each axis. Pixels are composited
// onto white before filtering.
fn area(src: usize, dst: usize) -> Vec<Vec<(usize, f32)>> {
    (0..dst)
        .map(|i| {
            let lo = i * src;
            let hi = lo + src;
            (lo / dst..hi.div_ceil(dst))
                .map(|j| {
                    let overlap = hi.min((j + 1) * dst) - lo.max(j * dst);
                    (j, overlap as f32 / src as f32)
                })
                .collect()
        })
        .collect()
}

fn patches(img: &RgbaImage, nx: usize, ny: usize) -> Vec<f32> {
    let sx = area(img.width() as usize, nx * P);
    let sy = area(img.height() as usize, ny * P);
    let mut x = vec![0.; nx * ny * 3 * P * P];
    for (j, ys) in sy.iter().enumerate() {
        for (i, xs) in sx.iter().enumerate() {
            let mut rgb = [0.; 3];
            for &(yy, wy) in ys {
                for &(xx, wx) in xs {
                    let p = img.get_pixel(xx as u32, yy as u32);
                    let a = p[3] as f32 / 255.;
                    for c in 0..3 {
                        rgb[c] += (p[c] as f32 / 255. * a + (1. - a)) * wy * wx;
                    }
                }
            }
            let off = ((j / P) * nx + i / P) * 3 * P * P + (j % P) * P + i % P;
            for c in 0..3 {
                x[off + c * P * P] = (rgb[c] - MEAN[c]) / STD[c];
            }
        }
    }
    x
}

pub(crate) fn rotation(i: usize, j: usize, nx: usize) -> (f32, f32) {
    let (pos, k) = if j < HD / 4 {
        (i / nx, 4 * j)
    } else {
        (i % nx, 4 * (j - HD / 4) + 2)
    };
    (pos as f32 * 10000f32.powf(-(k as f32) / HD as f32)).sin_cos()
}

fn rope(x: &mut [f32], nx: usize) {
    for (i, token) in x.chunks_exact_mut(N).enumerate() {
        for j in 0..HD / 2 {
            let (s, c) = rotation(i, j, nx);
            for head in token.chunks_exact_mut(HD) {
                let a = head[2 * j];
                let b = head[2 * j + 1];
                head[2 * j] = a * c - b * s;
                head[2 * j + 1] = a * s + b * c;
            }
        }
    }
}

pub(super) fn attend(q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
    let mut out = vec![0.; q.len()];
    let mut scores = vec![0.; k.len() / N];
    for (i, (query, y)) in q.chunks_exact(HD).zip(out.chunks_exact_mut(HD)).enumerate() {
        let offset = i % (N / HD) * HD;
        for (s, key) in scores.iter_mut().zip(k.chunks_exact(N)) {
            *s = dot(query, &key[offset..offset + HD]) / (HD as f32).sqrt();
        }
        softmax(&mut scores);
        for (&s, value) in scores.iter().zip(v.chunks_exact(N)) {
            for (dst, &a) in y.iter_mut().zip(&value[offset..offset + HD]) {
                *dst += a * s;
            }
        }
    }
    out
}

fn unfold(x: &[f32], nx: usize, ny: usize) -> Vec<f32> {
    let mut y = Vec::with_capacity(x.len());
    for r in (0..ny).step_by(2) {
        for c in (0..nx).step_by(2) {
            let base = (r * nx + c) * N;
            for j in 0..N {
                for off in [0, N, nx * N, nx * N + N] {
                    y.push(x[base + off + j]);
                }
            }
        }
    }
    y
}

pub struct ImageFeatures {
    pub columns: usize,
    pub rows: usize,
    pub embeddings: Vec<f32>,
}

impl Checkpoint {
    pub(crate) fn vision_weights(&self, i: usize) -> Result<[Matrix<'_>; 9]> {
        let p = format!("vision_encoder.transformer.layers.{i}");
        let norm = |name: &str| -> Result<_> {
            Ok(Matrix {
                weights: self.get(&format!("{p}.{name}.weight"), Dtype::BF16, &[N])?,
                scales: None,
                rows: 1,
                cols: N,
            })
        };
        Ok([
            norm("attention_norm")?,
            self.dense(&format!("{p}.attention.wq"), N, N)?,
            self.dense(&format!("{p}.attention.wk"), N, N)?,
            self.dense(&format!("{p}.attention.wv"), N, N)?,
            self.dense(&format!("{p}.attention.wo"), N, N)?,
            norm("ffn_norm")?,
            self.dense(&format!("{p}.feed_forward.w1"), 6144, N)?,
            self.dense(&format!("{p}.feed_forward.w3"), 6144, N)?,
            self.dense(&format!("{p}.feed_forward.w2"), N, 6144)?,
        ])
    }

    pub fn image(&self, b: &mut impl Backend, img: &RgbaImage) -> Result<ImageFeatures> {
        self.image_traced(b, img, |_, _| {})
    }

    /// The callback marks completed stages. Layer indices are zero-based.
    pub fn image_traced(
        &self,
        b: &mut impl Backend,
        img: &RgbaImage,
        mut mark: impl FnMut(Option<usize>, &'static str),
    ) -> Result<ImageFeatures> {
        if img.width() == 0 || img.height() == 0 {
            return Err("empty image".into());
        }
        let (nx, ny) = grid(img.width() as usize, img.height() as usize);
        let kernel = self.get(
            "vision_encoder.patch_conv.weight",
            Dtype::BF16,
            &[N, 3, P, P],
        )?;
        let w = Matrix {
            weights: kernel,
            scales: None,
            rows: N,
            cols: 3 * P * P,
        };
        let input = patches(img, nx, ny);
        mark(None, "patches");
        let tokens = b.batch(w, &input)?;
        mark(None, "conv");
        let mut x = self.normalized(&tokens, "vision_encoder.ln_pre", N, 1e-5)?;
        mark(None, "pre_norm");
        if b.vision_stack(self, &mut x, nx)? {
            mark(None, "stack");
        } else {
            for i in 0..30 {
                let p = format!("vision_encoder.transformer.layers.{i}");
                let a = self.normalized(&x, &format!("{p}.attention_norm"), N, 1e-5)?;
                mark(Some(i), "norm1");
                let mut q = self.mm(b, &format!("{p}.attention.wq"), N, N, &a)?;
                let mut k = self.mm(b, &format!("{p}.attention.wk"), N, N, &a)?;
                let v = self.mm(b, &format!("{p}.attention.wv"), N, N, &a)?;
                mark(Some(i), "qkv");
                rope(&mut q, nx);
                rope(&mut k, nx);
                mark(Some(i), "rope");
                let mixed = b.vision_attention(&q, &k, &v)?;
                mark(Some(i), "attention");
                let y = self.mm(b, &format!("{p}.attention.wo"), N, N, &mixed)?;
                for (z, t) in x.iter_mut().zip(y) {
                    *z += t;
                }
                mark(Some(i), "out_residual");
                let h = self.normalized(&x, &format!("{p}.ffn_norm"), N, 1e-5)?;
                mark(Some(i), "norm2");
                let mut gate = self.mm(b, &format!("{p}.feed_forward.w1"), 6144, N, &h)?;
                let up = self.mm(b, &format!("{p}.feed_forward.w3"), 6144, N, &h)?;
                mark(Some(i), "gate_up");
                for (z, t) in gate.iter_mut().zip(up) {
                    *z = silu(*z) * t;
                }
                mark(Some(i), "silu");
                let down = self.mm(b, &format!("{p}.feed_forward.w2"), N, 6144, &gate)?;
                for (z, t) in x.iter_mut().zip(down) {
                    *z += t;
                }
                mark(Some(i), "down_residual");
            }
        }
        let x = self.normalized(&x, "pre_mm_projector_norm", N, 1e-5)?;
        let merged = self.mm(
            b,
            "patch_merger.merging_layer",
            N,
            N * 4,
            &unfold(&x, nx, ny),
        )?;
        let mut h = self.mm(b, "vision_language_adapter.w_in", DIM, N, &merged)?;
        for a in &mut h {
            *a = 0.5 * *a * (1. + (0.7978846 * (*a + 0.044715 * a.powi(3))).tanh());
        }
        let y = self.mm(b, "vision_language_adapter.w_out", DIM, DIM, &h)?;
        let mut embeddings = Vec::new();
        for (i, row) in y.chunks_exact(nx / 2 * DIM).enumerate() {
            embeddings.extend_from_slice(row);
            embeddings.extend(self.embedding(if i + 1 == ny / 2 { 13 } else { 12 })?);
        }
        if !embeddings.iter().all(|v| v.is_finite()) {
            return Err("nonfinite vision state".into());
        }
        mark(None, "adapter");
        Ok(ImageFeatures {
            columns: nx / 2,
            rows: ny / 2,
            embeddings,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn image_layout() {
        assert_eq!(grid(29, 10), (4, 2));
        assert_eq!(grid(3080, 1540), (110, 56));
        let x = (0..4 * N).map(|j| j as f32).collect::<Vec<_>>();
        let y = unfold(&x, 2, 2);
        assert_eq!(&y[..5], &[0., 2048., 4096., 6144., 1.]);
        let white = RgbaImage::new(1, 1);
        let data = patches(&white, 2, 2);
        assert_eq!(data.len(), 4 * 3 * 14 * 14);
        assert_eq!(data[0], (1. - MEAN[0]) / STD[0]);
    }
}
