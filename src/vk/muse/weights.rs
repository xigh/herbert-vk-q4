//! Convert immutable checkpoint words during loading. No activation, KV or
//! scratch buffer passes through this path. One table covers all BF16 bit
//! patterns, including signed zeros and FP16 subnormals.
use super::*;
use rayon::prelude::*;
use std::{borrow::Cow, sync::OnceLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Storage {
    Bf16,
    Fp16,
    Fp16Rtz,
}

impl Storage {
    pub(super) fn selected() -> Result<Self> {
        match std::env::var("MUSE_WEIGHTS").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("bf16") => Ok(Self::Bf16),
            Ok("fp16") => Ok(Self::Fp16),
            Ok("fp16-rtz") => Ok(Self::Fp16Rtz),
            _ => Err(HerbertError::Config(
                "MUSE_WEIGHTS must be bf16, fp16 or fp16-rtz".into(),
            )),
        }
    }

    fn table(self) -> &'static [u16] {
        static NEAREST: OnceLock<Vec<u16>> = OnceLock::new();
        static ZERO: OnceLock<Vec<u16>> = OnceLock::new();
        let lut = match self {
            Self::Fp16 => &NEAREST,
            Self::Fp16Rtz => &ZERO,
            Self::Bf16 => unreachable!(),
        };
        lut.get_or_init(|| {
            (0..=u16::MAX)
                .map(|bits| {
                    let x = f32::from_bits(u32::from(bits) << 16);
                    if !x.is_finite() || x.abs() > half::f16::MAX.to_f32() {
                        return 0x7fff;
                    }
                    let n = half::f16::from_f32(x);
                    n.to_bits() - u16::from(self == Self::Fp16Rtz && n.to_f32().abs() > x.abs())
                })
                .collect()
        })
    }

    fn prepare<'a>(self, bytes: &'a [u8]) -> Result<Cow<'a, [u8]>> {
        if self == Self::Bf16 {
            return Ok(Cow::Borrowed(bytes));
        }
        let lut = self.table();
        let mut out = vec![0; bytes.len()];
        let convert = |(src, dst): (&[u8], &mut [u8])| -> Result<()> {
            for (p, q) in src.chunks_exact(2).zip(dst.chunks_exact_mut(2)) {
                let word = lut[usize::from(u16::from_le_bytes([p[0], p[1]]))];
                if word == 0x7fff {
                    return Err(HerbertError::ModelLoad(
                        "nonfinite or out-of-range FP16 weight".into(),
                    ));
                }
                q.copy_from_slice(&word.to_le_bytes());
            }
            Ok(())
        };
        if bytes.len() < 262144 {
            convert((bytes, &mut out))?;
        } else {
            bytes
                .par_chunks(262144)
                .zip(out.par_chunks_mut(262144))
                .try_for_each(convert)?;
        }
        Ok(Cow::Owned(out))
    }

    pub(super) fn decode(self, p: &[u8]) -> f32 {
        if self == Self::Bf16 {
            bf16(p)
        } else {
            half::f16::from_le_bytes([p[0], p[1]]).to_f32()
        }
    }
}

impl Device<'_> {
    pub(super) fn load_words<'a>(&mut self, bytes: &'a [u8]) -> Result<Cow<'a, [u8]>> {
        let converted = self.storage.prepare(bytes)?;
        self.loaded_words += bytes.len() / 2;
        Ok(converted)
    }

    pub(super) fn check_words(&self, cp: &Checkpoint, vision: bool) -> Result<()> {
        if self.storage != Storage::Bf16 {
            let (tensors, words) = cp.weight_counts(vision);
            if self.loaded_words != words {
                return Err(HerbertError::ModelLoad(format!(
                    "FP16 coverage {} of {words}",
                    self.loaded_words
                )));
            }
            eprintln!(
                "MUSE_CONVERTED {}",
                serde_json::json!({"vision":vision,"words":words,"tensors":tensors,"format":format!("{:?}",self.storage)})
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fp16_loader_rounding() {
        let bytes: Vec<_> = (0..=u16::MAX)
            .filter(|b| b & 0x7fff < 0x4780)
            .flat_map(u16::to_le_bytes)
            .collect();
        assert!(matches!(
            Storage::Bf16.prepare(&bytes).unwrap(),
            Cow::Borrowed(_)
        ));
        for storage in [Storage::Fp16, Storage::Fp16Rtz] {
            let repeated = bytes.repeat(8);
            let half = storage.prepare(&repeated).unwrap();
            assert_eq!(half.len(), repeated.len());
            for (a, b) in repeated.chunks_exact(2).zip(half.chunks_exact(2)) {
                let x = bf16(a);
                let y = storage.decode(b);
                assert_eq!(x.is_sign_negative(), y.is_sign_negative());
                let expected = if x.abs() >= 2f32.powi(-14) {
                    x
                } else {
                    let step = 2f32.powi(-24);
                    let scaled = x / step;
                    (if storage == Storage::Fp16 {
                        scaled.round_ties_even()
                    } else {
                        scaled.trunc()
                    }) * step
                };
                assert_eq!(y.to_bits(), expected.to_bits());
            }
            for bad in [0x4780u16, 0xff80, 0x7fc0] {
                assert!(storage.prepare(&bad.to_le_bytes()).is_err());
            }
        }
    }
}
