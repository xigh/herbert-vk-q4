//! Paired shapes of both MLP kernels on identical panel bytes, for mini.
//! RA selection is read by the dedicated private RADV at pipeline creation.
use super::*;
use std::{
    env,
    time::{SystemTime, UNIX_EPOCH},
};

pub(super) fn prepare(d: &mut Device, key: &'static str, pair: bool) -> Result<()> {
    let (emitter, policy) = key[1..].split_at(1);
    let backend = match emitter {
        "N" => "herbert",
        "M" => "manual",
        _ => panic!("invalid emitter"),
    };
    let value = policy.parse::<u32>().unwrap();
    std::fs::write(env::var("HERBERT_RA_FILE").unwrap(), value.to_string())?;
    let (name, flags) = if pair {
        (
            "body_gate1",
            vec![
                "BK=64", "BLOCK_W", "HOIST", "STREAM_B", "XA_LATE", "PAIR", "JOIN", "RM=4", "SM=4",
                "RN=4", "SN=2", "PAD=8", "BPAD=8",
            ],
        )
    } else {
        (
            "rows_down12",
            vec![
                "RM=4", "RN=4", "SM=4", "SN=2", "BK=64", "PAD=8", "BLOCK_W", "HOIST", "STREAM_B",
                "XA_LATE",
            ],
        )
    };
    let words = crate::spv::muse::emit(name, 4, &flags, true, backend).unwrap();
    let module = Emitted {
        texel: 0,
        name: format!("ra-{key}"),
        words,
        bindings: 4,
        subgroup: 32,
    };
    let range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .size(20);
    assert!(!d.kernels.contains_key(key));
    d.kernels.insert(
        key,
        Pipeline::with_push_constants(d.gpu, &module, &[range])?,
    );
    Ok(())
}
fn ns() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos()
}
#[test]
#[ignore = "mini with Muse checkpoint and private driver"]
fn diagnose_down() -> Result<()> {
    let cp = Checkpoint::open(std::path::Path::new(&env::var("MUSE_MODEL").unwrap()))?;
    let gpu = Gpu::open(None, Some(32))?;
    let rounds = env::var("ROUNDS").unwrap().parse::<usize>().unwrap();
    let mut d = Device::with_storage(&gpu, false, false, Storage::Fp16)?;
    let shapes = env::var("SHAPES")
        .unwrap()
        .split(',')
        .map(|s| {
            let v = s.split('_').collect::<Vec<_>>();
            let pair = v[0] == "P";
            assert!(pair || v[0] == "D");
            let g = v[1].parse::<u32>().unwrap();
            let k = v[2].parse::<u32>().unwrap();
            let width = v[3].parse::<u32>().unwrap();
            let key: &'static str = Box::leak(format!("{}{}", v[0], v[4]).into_boxed_str());
            assert!(g > 0 && g <= width && width <= 312 && k % 128 == 0 && k > 0 && k <= FF);
            (s.to_owned(), pair, g, k, width, key)
        })
        .collect::<Vec<_>>();
    let raw = panel::arrange(
        cp.tensor(&format!("{TEXT}.layers.51.mlp.down_proj.weight"))
            .0,
        None,
        FF as usize,
        64,
        64,
    );
    let mut converted = d.load_words(&raw)?.into_owned();
    let repeated = env::var("REPEAT_PAGE").as_deref() == Ok("1");
    if repeated {
        converted.truncate(4096);
    }
    let needed = shapes
        .iter()
        .map(|s| s.2 as usize * s.3 as usize * 256)
        .max()
        .unwrap();
    while converted.len() < needed {
        let n = converted.len().min(needed - converted.len());
        converted.extend_from_within(..n);
    }
    let b = d.upload(&converted)?;
    let a = d.upload(
        &(0..256 * FF)
            .flat_map(|p| {
                let p = if repeated { p % 2048 } else { p };
                half::f16::from_f32(((p.wrapping_mul(2654435761) >> 8) % 4093) as f32 / 2046. - 1.)
                    .to_le_bytes()
            })
            .collect::<Vec<_>>(),
    )?;
    let y = d.scratch(256, shapes.iter().map(|s| s.4).max().unwrap() * 128)?;
    let args = [a.into(), b.into(), b.into(), y.into()];
    let mut done = std::collections::HashSet::new();
    for (name, pair, g, k, w, key) in &shapes {
        let (pair, g, k, w, key) = (*pair, *g, *k, *w, *key);
        let ctrl = if pair { "PN0" } else { "DN0" };
        let row = w as usize * 128 * if pair { 1 } else { 4 };
        let len = 256 * row;
        let mut reference = Vec::<u8>::new();
        for plan in [ctrl, key] {
            if !d.kernels.contains_key(plan) {
                eprintln!(
                    "COMPILE {} {}",
                    if pair { "pair" } else { "down" },
                    &plan[1..]
                );
                prepare(&mut d, plan, pair)?;
            }
            if !done.insert((pair, g, k, w, plan)) {
                continue;
            }
            // N16 and N46 are test-only no-output timing controls. N26
            // writes the same FP32 words, ordered by contiguous 128-column panel.
            let empty = matches!(plan, "DN16" | "DN616" | "DN646" | "PN16" | "DN46" | "PN46");
            let mode = plan[2..].parse::<u32>().unwrap();
            // N146/N156 are bandwidth probes only. Keep the low 1/2 words
            // of each 4-word group, and verify all unwritten bytes too.
            let keep = match mode {
                146 => 1,
                156 => 2,
                _ => 4,
            };
            let packed = keep < 4 || matches!(mode, 86 | 96 | 1286 | 1296);
            let tiled = plan == "DN26" || packed;
            if matches!(mode, 36 | 56 | 66 | 76 | 1256 | 1266 | 1276) {
                assert!(!pair);
                assert_eq!(w, 52);
            }
            if matches!(mode, 106 | 206 | 306) {
                assert!(repeated && !pair);
            }
            if packed {
                let plain = reference.clone();
                for group in 0..g as usize {
                    for t in 0..256 {
                        let wave = t / 32;
                        let lane = t % 32;
                        for q in 0..128 {
                            if q % 4 >= keep {
                                continue;
                            }
                            let r = wave / 2 * 64 + q / 32 * 16 + q % 8 * 2 + lane / 16;
                            let c = group * 128 + wave % 2 * 64 + (q / 8) % 4 * 16 + lane % 16;
                            let src = r * row + 4 * c;
                            let inner = if mode % 100 == 86 || keep < 4 {
                                keep * t + q % 4
                            } else {
                                (q % 4) * 256 + t
                            };
                            let dst = ((group * 8192 + q / 4 * 256) * keep + inner) * 4;
                            reference[dst..dst + 4].copy_from_slice(&plain[src..src + 4]);
                        }
                    }
                }
                reference[g as usize * 256 * 128 * keep..].fill(0xa5);
            } else if tiled {
                let plain = reference.clone();
                for col in 0..g as usize {
                    for r in 0..256 {
                        let src = r * row + col * 512;
                        let dst = (col * 256 + r) * 512;
                        reference[dst..dst + 512].copy_from_slice(&plain[src..src + 512]);
                    }
                }
                reference[g as usize * 256 * 128 * keep..].fill(0xa5);
            }
            let mut init = vec![0xa5; len];
            if !reference.is_empty() {
                for (i, &v) in reference.iter().enumerate() {
                    if (if pair || tiled { i / 256 } else { i % row })
                        < row * g as usize / w as usize * keep / 4
                    {
                        init[i] = !v;
                    }
                }
            }
            d.arena.upload(&gpu, y, 0, &init)?;
            let cb = gpu.begin(true)?;
            d.run(
                cb,
                plan,
                &args,
                (1, g),
                &[256, w * if pair { 64 } else { 128 }, k, 2048, 1024],
            );
            gpu.barrier_to_host(cb);
            d.finish(cb)?;
            let got = d.arena.download(&gpu, y, 0, len)?;
            if empty {
                assert!(got == init);
                eprintln!("EMPTY {name} {len}");
                continue;
            }
            if tiled {
                assert!(got[g as usize * 256 * 128 * keep..]
                    .iter()
                    .all(|&x| x == 0xa5));
            } else if pair {
                assert!(got[g as usize * 128 * 256..].iter().all(|&x| x == 0xa5));
            } else {
                assert!(got
                    .chunks_exact(row)
                    .all(|r| r[g as usize * 512..].iter().all(|&x| x == 0xa5)));
            }
            if plan == ctrl {
                assert!(got.iter().any(|&v| v != 0xa5));
                let mut sum = Command::new("sha256sum")
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .spawn()?;
                sum.stdin.take().unwrap().write_all(&got)?;
                let out = sum.wait_with_output()?;
                assert!(out.status.success());
                eprintln!(
                    "DIGEST {name} {}",
                    String::from_utf8_lossy(&out.stdout)
                        .split_whitespace()
                        .next()
                        .unwrap()
                );
                reference = got;
            } else {
                assert!(got == reference, "mismatch {name}");
                eprintln!("CHECK {name} {len}");
            }
        }
        done.remove(&(pair, g, k, w, ctrl));
    }
    for r in 0..rounds {
        let count = shapes.len();
        for j in 0..count {
            let idx = if r % 2 == 0 { j } else { count - 1 - j };
            let (name, pair, g, k, w, key) = &shapes[(idx + r / 2) % count];
            let reps = (24000000 / (g * k)).max(4);
            for timed in [false, true] {
                let cb = gpu.begin(true)?;
                let mut t = timing::Timings::begin(&gpu, cb, timed)?;
                for _ in 0..if timed { reps } else { reps / 2 } {
                    d.run(
                        cb,
                        key,
                        &args,
                        (1, *g),
                        &[256, w * if *pair { 64 } else { 128 }, *k, 2048, 1024],
                    );
                }
                t.mark(cb, "probe");
                let start = ns();
                d.finish(cb)?;
                let end = ns();
                if timed {
                    eprintln!(
                        "PROBE {} {name} {r} {g} {k} {reps} {start} {end}",
                        if *pair { "pair" } else { "down" }
                    );
                    t.log(256, None)?;
                }
            }
        }
    }
    gpu.check()
}
