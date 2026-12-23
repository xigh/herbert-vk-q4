//! Compare register placement for unchanged production SPIR-V on mini.
//! RA selection is read by the dedicated private RADV at pipeline creation.
use super::*;
use std::{
    env,
    time::{SystemTime, UNIX_EPOCH},
};

fn prepare(d: &mut Device, key: &'static str, pair: bool) -> Result<()> {
    let (emitter, policy) = key.split_at(1);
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
#[ignore = "mini with Muse checkpoint"]
fn measure() -> Result<()> {
    let cp = Checkpoint::open(std::path::Path::new(&env::var("MUSE_MODEL").unwrap()))?;
    let gpu = Gpu::open(None, Some(32))?;
    let rounds = env::var("ROUNDS").unwrap().parse::<usize>().unwrap();
    let plans = env::var("PLANS").unwrap();
    let keys = plans
        .split(',')
        .map(|s| Box::leak(s.to_owned().into_boxed_str()) as &'static str)
        .collect::<Vec<_>>();
    assert_eq!(keys[0], "N0");
    let layer = env::var("LAYER").unwrap_or("0".into());
    for (op, width, k) in [("pair", 2 * FF, H), ("down", H, FF)] {
        if !env::var("OPS").unwrap().split(',').any(|name| name == op) {
            continue;
        }
        let mut d = Device::with_storage(&gpu, false, false, Storage::Fp16)?;
        let tensor = |key: &str| {
            cp.tensor(&format!("{TEXT}.layers.{layer}.{key}_proj.weight"))
                .0
        };
        let raw = match op {
            "pair" => panel::arrange(
                tensor("mlp.gate"),
                Some(tensor("mlp.up")),
                H as usize,
                64,
                64,
            ),
            "down" => panel::arrange(tensor("mlp.down"), None, k as usize, 64, 64),
            _ => unreachable!(),
        };
        let converted = d.load_words(&raw)?;
        let b = d.upload(&converted)?;
        let a = d.upload(
            &(0..256 * k)
                .flat_map(|p| {
                    half::f16::from_f32(
                        ((p.wrapping_mul(2654435761) >> 8) % 4093) as f32 / 2046. - 1.,
                    )
                    .to_le_bytes()
                })
                .collect::<Vec<_>>(),
        )?;
        let groups = if op == "pair" { 312 } else { 48 };
        let y = d.scratch(256, if op == "pair" { width / 4 } else { width })?;
        let args = [a.into(), b.into(), b.into(), y.into()];
        let grid = (1, groups);
        let params = |key: &str| {
            [
                256,
                if op == "pair" { FF } else { H },
                k,
                if key.contains('A') { 0 } else { 2048 },
                if key.contains('B') { 0 } else { 1024 },
            ]
        };
        let len = 256 * width as usize * if op == "pair" { 1 } else { 4 };
        let mut reference = Vec::<u8>::new();
        for &key in &keys {
            eprintln!("COMPILE {op} {key}");
            prepare(&mut d, key, op == "pair")?;
            let mut sentinel = vec![0xa5; len];
            if !reference.is_empty() {
                for i in 0..len {
                    if op == "pair" || i % (4 * width as usize) < 48 * 128 * 4 {
                        sentinel[i] = !reference[i];
                    }
                }
            }
            d.arena.upload(&gpu, y, 0, &sentinel)?;
            let cb = gpu.begin(true)?;
            d.run(cb, key, &args, grid, &params(key));
            gpu.barrier_to_host(cb);
            d.finish(cb)?;
            let got = d.arena.download(&gpu, y, 0, len)?;
            if op == "down" {
                for row in got.chunks_exact(4 * width as usize) {
                    assert!(row[48 * 128 * 4..].iter().all(|&b| b == 0xa5));
                }
            }
            if reference.is_empty() {
                assert!(got.iter().any(|&v| v != 0xa5));
                let mut sum = Command::new("sha256sum")
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .spawn()?;
                sum.stdin.take().unwrap().write_all(&got)?;
                let out = sum.wait_with_output()?;
                assert!(out.status.success());
                eprintln!(
                    "DIGEST {op} {}",
                    String::from_utf8_lossy(&out.stdout)
                        .split_whitespace()
                        .next()
                        .unwrap()
                );
                reference = got;
            } else {
                assert!(got == reference, "{op} {key} mismatch");
            }
            eprintln!("CHECK {op} {key} {}", reference.len());
        }
        let reps = match op {
            "pair" => 14,
            "down" => 26,
            _ => unreachable!(),
        };
        for r in 0..rounds {
            for j in 0..keys.len() {
                let index = if r % 2 == 0 { j } else { keys.len() - 1 - j };
                let key = keys[(index + r / 2) % keys.len()];

                for timed in [false, true] {
                    let cb = gpu.begin(true)?;
                    let mut t = timing::Timings::begin(&gpu, cb, timed)?;
                    for _ in 0..if timed { reps } else { reps / 2 } {
                        d.run(cb, key, &args, grid, &params(key));
                    }
                    t.mark(cb, "probe");
                    let start = ns();
                    d.finish(cb)?;
                    let end = ns();
                    if timed {
                        eprintln!("PROBE {op} {key} {r} {} {k} {reps} {start} {end}", groups);
                        t.log(256, None)?;
                    }
                }
            }
        }
    }
    gpu.check()
}
