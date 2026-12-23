//! Full MLP grids, one fixed layer, deterministic activations. GPU timestamps only.
use super::*;
use crate::spv::muse::wave::{emit, Tile};
use std::{
    env,
    time::{SystemTime, UNIX_EPOCH},
};

#[test]
fn validate_wave() {
    for pair in [false, true] {
        for mode in [
            "d44", "k44", "s44", "t44", "q44", "a44", "b44", "c44", "e44", "g44", "w44", "r44",
            "p44", "x44", "r24", "r42", "r82", "r28",
        ] {
            let tile = Tile::parse(mode);
            let words = emit(tile, pair);
            rspirv::dr::load_words(words).unwrap();
            let (x, y) = tile.grid(pair);
            assert_eq!(
                x * y * tile.m * tile.n * if tile.shared == 0 { 1 } else { 8 },
                if pair { 2 * FF } else { H }
            );
        }
    }
}

fn install(d: &mut Device, key: &'static str, tile: Tile, pair: bool) -> Result<()> {
    let words = emit(tile, pair);
    catalogue::record(key, 4, &[], true, &words)?;
    let module = Emitted {
        texel: 0,
        name: key.into(),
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

#[test]
#[ignore = "Muse checkpoint and RADV on mini"]
fn bench() -> Result<()> {
    let ns = || {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    };
    let rounds = env::var("ROUNDS").unwrap().parse::<usize>().unwrap();
    let cp = Checkpoint::open(std::path::Path::new(&env::var("MUSE_MODEL").unwrap()))?;
    let gpu = Gpu::open(None, Some(32))?;
    let mut d = Device::with_storage(&gpu, false, false, Storage::Fp16)?;
    d.enable_joint()?;
    d.select_prefill(&format!("{}+att", catalogue::MODE))?;
    for op in env::var("PARTS").unwrap().split(',') {
        let pair = op == "pair";
        assert!(pair || op == "down");
        let (width, depth, reps) = if pair { (2 * FF, H, 8) } else { (H, FF, 16) };
        let name = if pair { "gate" } else { "down" };
        let layer = env::var("WAVE_LAYER").unwrap_or_else(|_| "50".into());
        let weight = |name: &str| {
            cp.tensor(&format!("{TEXT}.layers.{layer}.mlp.{name}_proj.weight"))
                .0
        };
        let first = d.load_words(weight(name))?;
        let up = if pair {
            Some(d.load_words(weight("up"))?)
        } else {
            None
        };
        let pack = |stripe| panel::arrange(&first, up.as_deref(), depth as usize, 64, stripe);
        let b = d.upload(&pack(64))?;
        let b16 = d.upload(&pack(16))?;
        let x = (0..256 * depth)
            .flat_map(|p| {
                half::f16::from_f32(((p.wrapping_mul(2654435761) >> 8) % 4093) as f32 / 2046. - 1.)
                    .to_le_bytes()
            })
            .collect::<Vec<_>>();
        let mut x16 = Vec::with_capacity(x.len());
        for slab in x.chunks_exact(256 * 128) {
            for j in 0..4 {
                for row in slab.chunks_exact(128) {
                    x16.extend_from_slice(&row[j * 32..j * 32 + 32]);
                }
            }
        }
        let a = d.upload(&x)?;
        let a16 = d.upload(&x16)?;
        let y = d.scratch(256, if pair { FF / 2 } else { H })?;
        let mut trials = vec![("N4036", None)];
        for name in env::var("CASES").unwrap().split(',') {
            let key: &'static str = Box::leak(format!("{op}_{name}").into_boxed_str());
            let (shape, policy) = name.split_once('_').unwrap_or((name, "4036"));
            let policy = policy.parse::<u32>().unwrap();
            assert!(policy == 4036 || (6000..=6310).contains(&policy));
            std::fs::write(env::var("HERBERT_RA_FILE").unwrap(), policy.to_string())?;
            let tile = Tile::parse(shape.trim_end_matches('T'));
            install(&mut d, key, tile, pair)?;
            trials.push((key, Some(tile)));
        }
        let call = |d: &Device, cb, key: &str, tile: Option<Tile>| {
            if let Some(t) = tile {
                let x = if t.x == 16 { a16 } else { a };
                let w = if t.w == 16 { b16 } else { b };
                let mut grid = t.grid(pair);
                if !pair && key.split('_').nth(1).unwrap().ends_with('T') {
                    assert!(t.x == 64 && t.w == 64);
                    d.run_independent(
                        cb,
                        "cut_down",
                        &[a.into(), b.into(), b.into(), y.into()],
                        (1, 6),
                        &[256, H, FF, 48],
                    );
                    grid.1 = grid.1 * 48 / 52;
                }
                d.run(
                    cb,
                    key,
                    &[x.into(), w.into(), w.into(), y.into()],
                    grid,
                    &[256, width, depth],
                );
            } else if pair {
                d.gate_up(cb, 256, a, b.into(), Range::part(b, 8192, b.size - 8192), y);
            } else {
                d.flow.tiles.down.unwrap().tail_first().dispatch(
                    d,
                    cb,
                    &[a.into(), b.into(), b.into(), y.into()],
                    [256, H, FF],
                );
            }
        };
        let mut gold = None;
        let mut plans = Vec::new();
        for (key, tile) in trials {
            d.arena.upload(
                &gpu,
                y,
                0,
                &vec![if tile.is_some() { 0xa5 } else { 0x5a }; y.size as usize],
            )?;
            let cb = gpu.begin(true)?;
            call(&d, cb, key, tile);
            gpu.barrier_to_host(cb);
            d.finish(cb)?;
            let got = d.arena.download(&gpu, y, 0, y.size as usize)?;
            let reference = gold.get_or_insert_with(|| got.clone());
            let diff = reference.iter().zip(&got).filter(|(a, b)| a != b).count();
            eprintln!("DIFF {op} {key} {diff} {}", got.len());
            if diff == 0 {
                plans.push((key, tile));
            }
        }
        assert!(plans.len() > 1);
        if let Ok(value) = env::var("WAVE_WARM") {
            let n = value.parse::<u32>().unwrap();
            assert!(n <= 64);
            let cb = gpu.begin(true)?;
            for _ in 0..n {
                call(&d, cb, "N4036", None);
            }
            d.finish(cb)?;
            eprintln!("WARM {op} {n}");
        }
        for r in 0..rounds {
            let count = plans.len();
            for j in 0..count {
                let (key, tile) =
                    plans[(r / 2 + if r % 2 == 0 { j } else { count - 1 - j }) % count];
                // Keep the entire batch short even for high scratch traffic.
                let reps = match key.split_once('_').map(|x| x.1) {
                    Some("r82" | "r28") => 1,
                    Some("p44" | "r44" | "x44") => 3,
                    _ if tile.is_some_and(|t| t.carry != 0) => 4,
                    _ => reps,
                };
                let cb = gpu.begin(true)?;
                call(&d, cb, key, tile);
                let mut t = timing::Timings::begin(&gpu, cb, true)?;
                for _ in 0..reps {
                    call(&d, cb, key, tile);
                }
                t.mark(cb, "probe");
                let start = ns();
                d.finish(cb)?;
                let end = ns();
                eprintln!(
                    "PROBE {op} {key} {r} {} {depth} {reps} {start} {end}",
                    width / 128
                );
                t.log(256, None)?;
            }
        }
    }
    gpu.check()
}
