//! Offline quality trial. Pack real post-RoPE K/V blocks, then restore them
//! into the active FP16 cache before the next decode step. No speed claim.
use super::{Engine, HerbertError, Mixer, Result};
use crate::core::half16::{from_f32, to_f32, F16};

fn pack(data: &[u8], bits: usize) -> Result<Vec<u8>> {
    assert!(matches!(bits, 4 | 8 | 16) && data.len().is_multiple_of(64));
    if bits == 16 {
        return Ok(data.to_vec());
    }
    let limit = (1 << (bits - 1)) - 1;
    let mut packed = Vec::with_capacity(data.len() / 64 * (2 + 4 * bits));
    for chunk in data.chunks_exact(64) {
        let vals: [f32; 32] =
            std::array::from_fn(|i| to_f32(u16::from_le_bytes([chunk[2 * i], chunk[2 * i + 1]])));
        if !vals.iter().all(|v| v.is_finite()) {
            return Err(HerbertError::Backend("nonfinite KV".into()));
        }
        let max = vals.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let half = from_f32(max / limit as f32);
        packed.extend_from_slice(&half.to_le_bytes());
        let d = to_f32(half);
        for values in vals.chunks_exact(8 / bits) {
            let mut word = 0u8;
            for (j, &v) in values.iter().enumerate() {
                let x = if d == 0. { 0 } else { (v / d).round() as i32 };
                let q = x.clamp(-limit, limit) + limit;
                word |= (q as u8) << (j * bits);
            }
            packed.push(word);
        }
    }
    Ok(packed)
}

fn unpack(data: &[u8], bits: usize) -> Vec<u8> {
    if bits == 16 {
        return data.to_vec();
    }
    assert!(matches!(bits, 4 | 8) && data.len().is_multiple_of(2 + 4 * bits));
    let limit = (1i32 << (bits - 1)) - 1;
    let mut out = Vec::with_capacity(data.len() / (2 + 4 * bits) * 64);
    for chunk in data.chunks_exact(2 + 4 * bits) {
        let d = to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
        for &byte in &chunk[2..] {
            for j in 0..8 / bits {
                let x = ((byte as i32 >> (j * bits)) & ((1 << bits) - 1)) - limit;
                let v = (x as f32 * d).clamp(-65504., 65504.);
                out.extend_from_slice(&from_f32(v).to_le_bytes());
            }
        }
    }
    out
}

impl Engine {
    /// Apply exactly once to each newly stored token. Returned K and V are
    /// layer-major, head-major, time-major, with 256 channels in each row.
    pub fn trial_kv(&mut self, start: usize, bits: [usize; 2]) -> Result<[Vec<u8>; 2]> {
        if !F16 || self.tuning.kv_bits != 16
            || self.config.qwen4.is_none()
            || self.pos <= start
            || self.mtp_on()
            || !bits.iter().all(|b| matches!(b, 4 | 8 | 16))
            || self.w.layers.len() != 40
        {
            return Err(HerbertError::Config(
                "KV trial needs Qwen4 35B FP16 and a nonempty interval".into(),
            ));
        }
        let mut blocks = [Vec::new(), Vec::new()];
        let mut layers = 0;
        for l in &self.w.layers {
            if let Mixer::Attention {
                k_cache, v_cache, ..
            } = l.mixer
            {
                layers += 1;
                for (i, b) in [k_cache, v_cache].into_iter().enumerate() {
                    assert_eq!(b.size as usize, 2 * self.capacity * 256 * 2);
                    for head in 0..2 {
                        let offset = ((head * self.capacity + start) * 256 * 2) as u64;
                        let n = (self.pos - start) * 256 * 2;
                        let original = self.arena.download(&self.gpu, b, offset, n)?;
                        let packed = pack(&original, bits[i])?;
                        let restored = unpack(&packed, bits[i]);
                        assert_eq!(restored.len(), n);
                        self.arena.upload(&self.gpu, b, offset, &restored)?;
                        blocks[i].extend(packed);
                    }
                }
            }
        }
        assert_eq!(layers, 10);
        Ok(blocks)
    }
}

#[test]
fn qwen4_kv_codec() {
    for bits in [4usize, 8, 16] {
        let raw: Vec<u8> = (0..128)
            .flat_map(|j| from_f32(if j < 32 { 0. } else { (j as f32 - 80.) * 0.25 }).to_le_bytes())
            .collect();
        let data = pack(&raw, bits).unwrap();
        assert_eq!(
            data.len(),
            if bits == 16 { 256 } else { 4 * (2 + bits * 4) }
        );
        let out = unpack(&data, bits);
        assert_eq!(raw.len(), out.len());
        let read = |b: &[u8]| to_f32(u16::from_le_bytes([b[0], b[1]]));
        for (src, dst) in raw.chunks_exact(64).zip(out.chunks_exact(64)) {
            let max = src
                .chunks_exact(2)
                .map(|p| read(p).abs())
                .fold(0f32, f32::max);
            for (v, w) in src.chunks_exact(2).zip(dst.chunks_exact(2)) {
                assert!(
                    (read(v) - read(w)).abs()
                        <= max * (0.002 + 0.5 / ((1 << (bits - 1)) - 1) as f32)
                );
            }
        }
    }
}
