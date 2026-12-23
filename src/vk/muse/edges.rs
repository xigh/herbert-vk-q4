//! Optional native SPIR-V probes of the short causal pass and both residual paths.
use super::*;
use std::{
    env,
    time::{SystemTime, UNIX_EPOCH},
};

pub(super) fn attention(swap: bool, direct: bool, nt: bool) -> Vec<u32> {
    let s = crate::spv::muse::emit(
        "extra_attention",
        5,
        &["GROUP=4", "UNROLL=4", "PACKED"],
        true,
        "herbert",
    )
    .unwrap();
    let mut dst = s[..5].to_vec();
    let mut p = 5;
    let mut edits = 0;
    while p < s.len() {
        let n = (s[p] >> 16) as usize;
        assert!(n > 0);
        match &s[p..p + n] {
            [0x50041, 9, 25, 23, 24] if swap => {
                dst.extend([0x50041, 9, 25, 23, 34]);
                edits += 1;
            }
            [0x50041, 9, 30, 29, 24] if swap => {
                dst.extend([0x50041, 9, 30, 29, 34]);
                edits += 1;
            }
            [0x50041, 9, 35, 29, 34] if swap => {
                dst.extend([0x50041, 9, 35, 29, 24]);
                edits += 1;
            }
            // One wave, private slot per lane. Forward the same FP32 value.
            [0x3003e, 565, 558] if direct => {
                assert_eq!(
                    &s[p + 3..p + 15],
                    &[0x400e0, 214, 214, 566, 0x4003d, 56, 569, 565, 0x400e0, 214, 214, 566]
                );
                dst.extend([0x40053, 56, 569, 558]);
                p += 12;
                edits += 4;
            }
            [0x3003e, 598, 596] if nt => {
                dst.extend([0x4003e, 598, 596, 4]);
                edits += 8;
            }
            other => dst.extend(other),
        }
        p += n;
    }
    assert_eq!(edits, 3 * swap as u32 + 4 * direct as u32 + 8 * nt as u32);
    dst
}

fn stream(flags: u32) -> Vec<u32> {
    let s = crate::spv::muse::emit("stream_skip", 5, &["PRELOAD"], true, "herbert").unwrap();
    let mut dst = s[..5].to_vec();
    let mut p = 5;
    let mut edits = 0;
    while p < s.len() {
        let n = (s[p] >> 16) as usize;
        assert!(n > 0);
        match &s[p..p + n] {
            [0x3003e, 185, 179] if flags & 1 != 0 => {
                dst.extend([0x4003e, 185, 179, 4]);
                edits += 1;
            }
            [0x3003e, 251, 249] if flags & 2 != 0 => {
                dst.extend([0x4003e, 251, 249, 4]);
                edits += 2;
            }
            [0x4003d, 6, 106, 105] if flags & 4 != 0 => {
                dst.extend([0x5003d, 6, 106, 105, 4]);
                edits += 4;
            }
            [0x4003d, 6, 120, 119] if flags & 8 != 0 => {
                dst.extend([0x5003d, 6, 120, 119, 4]);
                edits += 8;
            }
            other => dst.extend(other),
        }
        p += n;
    }
    assert_eq!(edits, flags);
    dst
}
#[test]
fn validate_edges() {
    for mode in 0..8 {
        rspirv::dr::load_words(attention(mode & 1 != 0, mode & 2 != 0, mode & 4 != 0)).unwrap();
    }
    for flags in 0..16 {
        rspirv::dr::load_words(stream(flags)).unwrap();
    }
}
fn install(d: &mut Device, key: &'static str, words: Vec<u32>) -> Result<()> {
    catalogue::record(key, 5, &[], true, &words)?;
    let module = Emitted {
        texel: 0,
        name: key.into(),
        words,
        bindings: 5,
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

#[test]
#[ignore = "Vulkan FP16 on mini"]
fn run_edges() -> Result<()> {
    let ns = || {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    };
    let rounds = env::var("ROUNDS").unwrap().parse::<usize>().unwrap();
    let rows = env::var("CASES").unwrap().parse::<u32>().unwrap();
    assert!((1..=256).contains(&rows));
    let gpu = Gpu::open(None, Some(32))?;
    let mut d = Device::with_storage(&gpu, false, false, Storage::Fp16)?;
    let data = |n: u32, seed: u32| {
        (0..n)
            .map(|p| {
                (((p.wrapping_mul(2654435761).wrapping_add(seed)) >> 8) % 4093) as f32 / 2046. - 1.
            })
            .collect::<Vec<_>>()
    };
    let half = |n, seed| {
        data(n, seed)
            .into_iter()
            .flat_map(|x| half::f16::from_f32(x).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let x = d.upload(bytes(&data(256 * H, 0x1240000)))?;
    let init = data(256 * H, 0x173400);
    let y = d.upload(bytes(&init))?;
    let post = d.upload(&half(H, 10))?;
    let pre = d.upload(&half(H, 0x2900000))?;
    let k = d.upload(&half(256 * 256, 0x17300))?;
    let v = d.upload(&half(256 * 256, 0x7230000))?;
    let out = d.scratch(256, H)?;
    let packed = d.scratch(128, 4096)?;
    for mode in 0..8 {
        let key = Box::leak(format!("a{mode}").into_boxed_str());
        install(
            &mut d,
            key,
            attention(mode & 1 != 0, mode & 2 != 0, mode & 4 != 0),
        )?;
    }
    for flags in 0..16 {
        let key = Box::leak(format!("s{flags}").into_boxed_str());
        install(&mut d, key, stream(flags))?;
    }
    for mode in ["reverse-both", "reverse", "both", "forward"] {
        finish::select(&mut d, mode)?;
    }
    for kind in env::var("PARTS").unwrap().split(',') {
        let skip = kind == "residual";
        let keys: Vec<String> = if skip {
            (0..16)
                .map(|i| format!("s{i}"))
                .chain(
                    ["reverse_both", "reverse", "both", "forward"].map(|v| format!("finish_{v}")),
                )
                .collect()
        } else {
            (0..8).map(|i| format!("a{i}")).collect()
        };
        let call = |d: &Device, cb, key: &str| {
            if skip {
                d.run(
                    cb,
                    key,
                    &[x.into(), post.into(), pre.into(), y.into(), out.into()],
                    (rows, 1),
                    &[],
                );
            } else {
                let grid = if key.as_bytes()[1] & 1 == 0 {
                    (8, rows)
                } else {
                    (rows, 8)
                };
                d.run(
                    cb,
                    key,
                    &[x.into(), k.into(), v.into(), y.into(), packed.into()],
                    grid,
                    &[0, 256, (kind == "local") as u32, 0, 0],
                );
            }
        };
        let mut gold = None;
        let mut viable = Vec::new();
        let target = if skip { out } else { packed };
        let size = if skip {
            (256 * H * 2) as usize
        } else {
            packed.size as usize
        };
        for key in &keys {
            d.arena.upload(&gpu, y, 0, bytes(&init))?;
            d.arena.upload(
                &gpu,
                target,
                0,
                &vec![if gold.is_some() { 0xa5 } else { 0x5a }; size],
            )?;
            let cb = gpu.begin(true)?;
            call(&d, cb, key);
            gpu.barrier_to_host(cb);
            d.finish(cb)?;
            let raw = d.arena.download(&gpu, target, 0, size)?;
            let mut got = Vec::new();
            for tile in raw.chunks_exact(256 * 64 * 2) {
                got.extend_from_slice(&tile[..rows as usize * 64 * 2]);
            }
            if skip {
                got.extend(d.arena.download(&gpu, y, 0, y.size as usize)?);
            }
            let reference = gold.get_or_insert_with(|| got.clone());
            let diff = reference.iter().zip(&got).filter(|(a, b)| a != b).count();
            eprintln!("DIFF {kind} {key} {diff} {}", got.len());
            if diff == 0 {
                viable.push(key);
            }
        }
        let count = viable.len();
        let reps = if skip { 224 } else { 128 };
        for r in 0..rounds {
            for j in 0..count {
                let key = viable[(r / 2 + if r % 2 == 0 { j } else { count - 1 - j }) % count];
                d.arena.upload(&gpu, y, 0, bytes(&init))?;
                let cb = gpu.begin(true)?;
                call(&d, cb, key);
                let mut t = timing::Timings::begin(&gpu, cb, true)?;
                for _ in 0..reps {
                    call(&d, cb, key);
                }
                t.mark(cb, "probe");
                let start = ns();
                d.finish(cb)?;
                let end = ns();
                eprintln!("PROBE {kind} {key} {r} {rows} 1 {reps} {start} {end}");
                t.log(rows, None)?;
            }
        }
    }
    gpu.check()
}
