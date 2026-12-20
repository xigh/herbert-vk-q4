//! Q8_0 expert tiles for the four-stream graph. Preserve the FP16 scale
//! per group of 32. Split 32 bytes into two strips of 16 adjacent vectors
//! so each half-wave reads exactly 256 consecutive bytes per instruction.
use crate::spv::Kernel;
use rayon::prelude::*;
use rspirv::spirv::Word;

pub(super) fn pack(src: &[u8], so: usize, n: usize, kd: usize) -> Vec<u8> {
    assert!(n % 16 == 0 && kd % 32 == 0 && so >= n * kd && src.len() >= so + n * kd / 16);
    let mut dst = vec![0; src.len()];
    let (data, scales) = dst.split_at_mut(so);
    data[..n * kd]
        .par_chunks_mut(16 * kd)
        .zip(scales[..n * kd / 16].par_chunks_mut(kd))
        .enumerate()
        .for_each(|(tile, (out, ds))| {
            for b in 0..kd / 32 {
                for lane in 0..16 {
                    let ix = (16 * tile + lane) * (kd / 32) + b;
                    let off = 2 * (16 * b + lane);
                    ds[off..off + 2].copy_from_slice(&src[so + 2 * ix..so + 2 * ix + 2]);
                    for part in 0..2 {
                        let j = 16 * (32 * b + 16 * part + lane);
                        let a = 32 * ix + 16 * part;
                        for p in (0..16).step_by(4) {
                            let v = &src[a + p..a + p + 4];
                            out[j + p..j + p + 4].copy_from_slice(&[v[0], v[2], v[1], v[3]]);
                        }
                    }
                }
            }
        });
    dst
}

/// Vector index for the first 16 values of a block, using its scale index.
pub(super) fn strip(k: &mut Kernel, at: Word) -> Word {
    let mask = k.u(!15u32);
    let tile = k.and(at, mask);
    k.iadd(at, tile)
}

pub(super) fn fragment(k: &mut Kernel, ty: Word, q: Word, d: Word) -> Word {
    let mask = k.u(0x00ff00ff);
    // Adding an unsigned byte to the binary16 representation of 1024
    // represents every integer exactly. Subtract the bias 1024+128.
    let magic = k.u(0x64006400);
    let bias = k.u(0x64806480);
    let bias = k.h2_from_bits(bias);
    let mut words = Vec::with_capacity(8);
    for j in 0..4 {
        let v = k.comp(q, j);
        for shift in [0, 8] {
            let s = k.u(shift);
            let bits = k.shr(v, s);
            let bits = k.and(bits, mask);
            let bits = k.or(bits, magic);
            let v = k.h2_from_bits(bits);
            let v = k.h2_sub(v, bias);
            let v = k.h2_mul(v, d);
            words.push(k.h2_bits(v));
        }
    }
    k.coop_from_words(ty, &words)
}

#[test]
fn qwen4_strips_round_trip() {
    let (n, kd) = (64, 512);
    let so = n * kd;
    let src: Vec<u8> = (0..so + so / 16)
        .map(|i| ((i * 73 + i / 123 + i / 4096) % 256) as u8)
        .collect();
    let dst = pack(&src, so, n, kd);
    for i in 0..n {
        for j in 0..kd {
            let at = (i / 16 * (kd / 32) + j / 32) * 16 + i % 16;
            let block = at + (at & !15) + 16 * ((j / 16) % 2);
            let p = 16 * block + (j % 16) / 4 * 4 + [0, 2, 1, 3][j % 4];
            let v = crate::core::half16::to_f32(0x6400 | dst[p] as u16) - 1152.;
            assert_eq!(v, src[i * kd + j] as f32 - 128.);
            let b = (i * kd + j) / 32;
            assert_eq!(
                &dst[so + 2 * at..so + 2 * at + 2],
                &src[so + 2 * b..so + 2 * b + 2]
            );
        }
    }
}

#[test]
fn qwen4_strips_emission() {
    use super::q36_wmma::{decode_layout, flow_layout};
    let mut names = std::collections::BTreeSet::new();
    let mut check = |emitted: super::types::Emitted| {
        assert_eq!(emitted.words.first(), Some(&0x07230203));
        assert!(names.insert(emitted.name.clone()));
        if let Some(dir) = std::env::var_os("Q4_VALIDATE_DIR") {
            std::fs::create_dir_all(&dir).unwrap();
            let bytes: Vec<u8> = emitted.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let file = std::path::Path::new(&dir).join(format!("{}.spv", emitted.name));
            std::fs::write(file, bytes).unwrap();
        }
    };
    for (kd, n, down) in [(2048, 1024, false), (512, 2048, true)] {
        for wave in [32, 64] {
            for split in [1, 2, 4] {
                check(decode_layout(kd, n, wave, down, true, split, true));
            }
        }
        for (height, width) in [(2, 2), (2, 4), (4, 2)] {
            if down {
                check(flow_layout(kd, n, 256, width, height, 0, 0, false, true));
            } else {
                for src in [256, 1024] {
                    check(flow_layout(kd, n, 256, width, height, 0, src, true, true));
                }
            }
        }
    }
    assert_eq!(names.len(), 21);
}
