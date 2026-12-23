//! Two independent compression levels sharing a single dispatch interface.
use super::*;
const KEYS: [&str; 12] = [
    "h4m4096", "h4v4096", "h4m6656", "h4v6656", "h4m19968", "h4v19968", "h8m4096", "h8v4096",
    "h8m6656", "h8v6656", "h8m19968", "h8v19968",
];
pub(super) fn key(bits: u32, depth: u32, mv: bool) -> &'static str {
    let base = match depth {
        4096 => 0,
        H => 2,
        FF => 4,
        _ => unreachable!(),
    };
    KEYS[base + usize::from(mv) + if bits == 8 { 6 } else { 0 }]
}
pub(super) fn install(d: &mut Device) -> Result<()> {
    for bits in [4, 8] {
        for depth in [4096, H, FF] {
            for mv in [false, true] {
                let name = key(bits, depth, mv);
                let words = crate::spv::muse::hybrid::emit(bits, depth, mv);
                #[cfg(test)]
                catalogue::record(name, 4, &[], true, &words)?;
                let module = Emitted {
                    texel: 0,
                    name: name.into(),
                    words,
                    bindings: 4,
                    subgroup: 32,
                };
                let range = vk::PushConstantRange::default()
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
                    .size(20);
                d.kernels.insert(
                    name,
                    Pipeline::with_push_constants(d.gpu, &module, &[range])?,
                );
            }
        }
    }
    Ok(())
}
#[cfg(test)]
#[test]
fn modules() {
    let mut keys = std::collections::HashSet::new();
    for bits in [4, 8] {
        for depth in [4096, H, FF] {
            for mv in [false, true] {
                assert!(keys.insert(key(bits, depth, mv)));
                let words = crate::spv::muse::hybrid::emit(bits, depth, mv);
                rspirv::dr::load_words(words).unwrap();
            }
        }
    }
}

#[test]
#[ignore = "Vulkan wave32 cooperative FP16"]
fn affine_gpu() -> Result<()> {
    let gpu = Gpu::open(None, Some(32))?;
    let mut d = Device::with_storage(&gpu, false, false, Storage::Fp16)?;
    install(&mut d)?;
    // Dyadic operands keep every partial sum exactly representable in FP32.
    let n = 256;
    for depth in [4096, H, FF] {
        let xv = |r: u32, i: u32| ((i * 11 + r * 3 + i / 29) % 9) as i32 - 4;
        let x = d.upload(bytes(
            &(0..256 * depth)
                .map(|p| xv(p / depth, p % depth) as f32 / 8.)
                .collect::<Vec<_>>(),
        ))?;
        for bits in [4, 8] {
            let mask = (1u32 << bits) - 1;
            let q = |j: u32, i: u32| (j * 17 + i * 7 + i / 5 + i / 811) & mask;
            let mut raw = Vec::new();
            for j in 0..n {
                for i in (0..depth).step_by(32) {
                    raw.extend_from_slice(&half::f16::from_f32(1. / 128.).to_le_bytes());
                    raw.extend_from_slice(
                        &half::f16::from_f32(-((mask / 2) as f32) / 128.).to_le_bytes(),
                    );
                    for t in (0..32).step_by(8 / bits as usize) {
                        let mut v = q(j, i + t);
                        if bits == 4 {
                            v |= q(j, i + t + 1) << 4;
                        }
                        raw.push(v as u8);
                    }
                }
            }
            let p = Linear {
                w: d.upload(&raw)?.into(),
                b: None,
                n,
                k: depth,
                q4: true,
            };
            for m in [1, 201, 256] {
                let y = d.scratch(256, n)?;
                let cb = gpu.begin(true)?;
                p.apply(&d, cb, m, x, y, false);
                gpu.barrier_to_host(cb);
                d.finish(cb)?;
                let got = floats(d.arena.download(&gpu, y, 0, (m * n * 4) as usize)?);
                let mut max_err = 0f32;
                for r in [0, m / 2, m - 1] {
                    for j in [0, 1, 63, 64, 127, 128, 255] {
                        let sum: i32 = (0..depth)
                            .map(|i| xv(r, i) * (q(j, i) as i32 - (mask / 2) as i32))
                            .sum();
                        let err = (got[(r * n + j) as usize] - sum as f32 / 1024.).abs();
                        assert!(err.is_finite());
                        max_err = max_err.max(err);
                    }
                }
                eprintln!("AFFINE_ERROR {depth} {bits} {m} {max_err}");
                // Require exact scalar decode and less than half the grid spacing for WMMA.
                if m == 1 {
                    assert_eq!(max_err, 0.);
                } else {
                    assert!(max_err < 1. / 2048.);
                }
            }
        }
    }
    gpu.check()
}
