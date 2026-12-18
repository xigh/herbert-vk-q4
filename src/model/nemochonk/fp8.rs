//! E4M3FN, saturation at 448, round-to-nearest-even. Indexer and KV
//! cache use independent power-of-two scales per 128 adjacent elements.
use super::Result;

fn encode(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 128 } else { 0 };
    let v = x.abs().min(448.);
    if v < 1. / 64. {
        return sign | (v * 512.).round_ties_even() as u8;
    }
    let bits = v.to_bits();
    let rounded = (bits + 0x7ffff + ((bits >> 20) & 1)) >> 20;
    sign | (rounded - 120 * 8) as u8
}
fn decode(code: u8) -> f32 {
    let a = (code & 127) as u32;
    let mag = if a < 8 {
        a as f32 / 512.
    } else if a == 127 {
        f32::NAN
    } else {
        f32::from_bits((a + (120 << 3)) << 20)
    };
    if code & 128 != 0 {
        -mag
    } else {
        mag
    }
}
fn scale(row: &[f32]) -> f32 {
    let max = row.iter().map(|x| x.abs()).fold(0., f32::max);
    f32::from_bits(((max / 448.).to_bits() + 0x7fffff) & 0x7f800000)
}

#[derive(Clone)]
pub(super) struct Group {
    s: f32,
    data: [u8; 128],
}
impl Group {
    pub fn from(x: &[f32]) -> Self {
        assert_eq!(x.len(), 128);
        let s = scale(x);
        let inv = if s > 0. { 1. / s } else { 0. };
        Self {
            s,
            data: std::array::from_fn(|i| encode(x[i] * inv)),
        }
    }
    pub fn unpack(&self) -> [f32; 128] {
        self.data.map(|x| self.s * decode(x))
    }
}

pub(crate) fn quantize_activations(x: &[f32]) -> Vec<f32> {
    let mut y = x.to_vec();
    for row in y.chunks_exact_mut(32) {
        let s = scale(row);
        if s > 0. {
            for a in row {
                *a = decode(encode(*a / s)) * s
            }
        }
    }
    y
}

/// Emulate the checkpoint's MXFP8 linear layers with a BF16 container
/// for the dequantized E4M3 values. The original mapping stays untouched.
pub(crate) fn quantize_weights(w: &[u8], scales: &[u8]) -> Result<Vec<u8>> {
    if w.len() != scales.len() * 16 {
        return Err("invalid MXFP8 scale shape".into());
    }
    let mut y = Vec::with_capacity(w.len());
    for (row, bits) in w.chunks_exact(64).zip(scales.chunks_exact(4)) {
        let s = f32::from_le_bytes(bits.try_into()?);
        if !s.is_normal() || s.is_sign_negative() || s.to_bits() & 0x7fffff != 0 {
            return Err("invalid MXFP8 exponent".into());
        }
        let inv = 1. / s;
        for v in row.chunks_exact(2) {
            let x = f32::from_le_bytes([0, 0, v[0], v[1]]);
            let value = s * decode(encode(x * inv));
            y.extend_from_slice(&value.to_le_bytes()[2..]);
        }
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fp8_roundtrip() {
        for c in 0..=255u8 {
            if c & 127 == 127 {
                assert!(decode(c).is_nan())
            } else {
                assert_eq!(encode(decode(c)), c)
            }
        }
        assert_eq!(decode(encode(500.)), 448.);
        assert_eq!(decode(encode(-1.0625)), -1.);
        assert_eq!(decode(encode(1.1875)), 1.25);
        assert_eq!(Group::from(&[0.; 128]).unpack(), [0.; 128]);
        assert_eq!(Group::from(&[448.; 128]).s, 1.);
        assert_eq!(Group::from(&[448.1; 128]).s, 2.);
    }
}
