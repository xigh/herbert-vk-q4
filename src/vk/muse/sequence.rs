//! Hold all operand addresses fixed across both policies and all dispatch shapes.
use super::*;
#[test]
#[ignore = "private RADV and Muse on mini"]
fn sequence() -> Result<()> {
    use std::{
        env,
        time::{SystemTime, UNIX_EPOCH},
    };
    let ns = || {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    };
    let cp = Checkpoint::open(std::path::Path::new(&env::var("MUSE_MODEL").unwrap()))?;
    let gpu = Gpu::open(None, Some(32))?;
    let mut d = Device::with_storage(&gpu, false, false, Storage::Fp16)?;
    d.enable_joint()?;
    d.select_prefill(&format!("{}+att", catalogue::MODE))?;

    let raw = panel::arrange(
        cp.tensor(&format!("{TEXT}.layers.50.mlp.down_proj.weight"))
            .0,
        None,
        FF as usize,
        64,
        64,
    );
    let converted = d.load_words(&raw)?;
    let b = d.upload(&converted)?;
    let data = |p: u32| ((p.wrapping_mul(2654435761) >> 8) % 4093) as f32 / 2046. - 1.;
    let a = d.upload(
        &(0..256 * FF)
            .flat_map(|p| half::f16::from_f32(data(p)).to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let post = d.weight(
        &cp,
        &format!("{TEXT}.layers.50.post_feedforward_layernorm.weight"),
    )?;
    let pre = d.weight(&cp, &format!("{TEXT}.layers.51.input_layernorm.weight"))?;
    let init = (0..256 * H)
        .flat_map(|p| data(p + 781).to_le_bytes())
        .collect::<Vec<_>>();
    let state = d.upload(&init)?;
    let y = d.scratch(256, H + 64)?;
    let packed = d.scratch(128, H)?;

    let cases = env::var("CASES").unwrap();
    let panel_bytes = FF as u64 * 256;
    let reordered = if cases.contains("swap") {
        let mut v = converted.to_vec();
        let mid = 24 * panel_bytes as usize;
        let (first, last) = v.split_at_mut(mid);
        first.swap_with_slice(&mut last[..mid]);
        d.upload(&v)?
    } else {
        b
    };
    if cases.contains("tip") {
        tiles::plans(&mut d, "tail")?;
        tiles::plans(&mut d, "tiles23")?;
    }
    down_probe::prepare(&mut d, "DN0", false)?;
    let mut plans = Vec::new();
    for spec in cases.split(',') {
        let (mode, shape) = spec.split_once('_').unwrap();
        let k: &'static str = Box::leak(format!("D{mode}").into_boxed_str());
        if !d.kernels.contains_key(k) {
            eprintln!("PLAN {k}");
            down_probe::prepare(&mut d, k, false)?;
        }
        plans.push((spec.to_owned(), k, shape.to_owned()));
    }
    let body = |d: &Device, cb, k: &'static str, shape: &str| {
        let (route, offset) = shape.split_once('+').unwrap_or((shape, "0"));
        let z = offset.parse::<u64>().unwrap();
        assert!(z % 256 == 0 && z <= 65536);
        let args = [
            a.into(),
            b.into(),
            b.into(),
            Range::part(y, z, init.len() as u64),
        ];
        let params = [256, H, FF];
        let split = d.flow.tiles.down.unwrap().with_main(k);
        match route {
            "swap" | "halves" | "reverse" => {
                let weight = if route == "swap" { reordered } else { b };
                for i in [0u64, 1] {
                    let logical = if route == "reverse" { 1 - i } else { i };
                    let physical = if route == "swap" { 1 - i } else { logical };
                    let w = Range::part(weight, physical * 24 * panel_bytes, 24 * panel_bytes);
                    let col = logical * 24 * 512;
                    let dest = Range::part(y, z + col, init.len() as u64 - col);
                    d.run_independent(cb, k, &[a.into(), w, w, dest], (1, 24), &params);
                }
                d.run(cb, "cut_down", &args, (1, 6), &[256, H, FF, 48]);
            }
            opt if opt.starts_with("sub") || opt.starts_with("tip") => {
                let (tag, n) = opt.split_once(':').unwrap();
                let prefix = n.parse::<u32>().unwrap();
                assert!(prefix <= 51);
                if prefix != 0 {
                    d.run_independent(cb, k, &args, (1, prefix), &params);
                }
                let n = 52 - prefix;
                let (tail, x, g) = match tag {
                    "tip" => ("tip_down", 2, n * 2),
                    "tip23" => ("tip_down23", 2, n * 2),
                    "sub" => ("cut_down", 1, (n * 128).div_ceil(96)),
                    _ => panic!(),
                };
                d.run(cb, tail, &args, (x, g), &[256, H, FF, prefix]);
            }
            "cut" | "joint" => split.dispatch(d, cb, &args, params),
            "serial" => split.serialize().dispatch(d, cb, &args, params),
            "first" => split.tail_first().dispatch(d, cb, &args, params),
            "tail" => d.run(cb, "cut_down", &args, (1, 6), &[256, H, FF, 48]),
            _ => {
                let count = route.parse::<u32>().unwrap();
                assert!((1..=52).contains(&count));
                d.run(cb, k, &args, (1, count), &params);
            }
        }
        if route == "joint" {
            assert_eq!(z, 0);
            d.residual(cb, 256, y, post, pre, state, packed);
        }
    };
    let sentinel = vec![0xa5; y.size as usize];
    let ctrl = "DN0";
    // Reference always covers all columns. Validate prefixes and suffixes
    // including both sentinel regions before measuring any experiment.
    let mut execute = |k: &'static str, shape: &str| -> Result<_> {
        d.arena.upload(&gpu, state, 0, &init)?;
        d.arena.upload(&gpu, y, 0, &sentinel)?;
        let cb = gpu.begin(true)?;
        body(&d, cb, k, shape);
        gpu.barrier_to_host(cb);
        d.finish(cb)?;
        Ok(d.arena.download(&gpu, y, 0, sentinel.len())?)
    };
    let full = execute(ctrl, "52")?;
    for (name, k, shape) in &plans {
        let got = execute(k, shape)?;
        let (r, off) = shape.split_once('+').unwrap_or((shape, "0"));
        let off = off.parse::<usize>().unwrap();
        let mut gold = sentinel.clone();
        let left = if r == "tail" { 6144 * 4 } else { 0 };
        let end = r.parse::<usize>().unwrap_or(52) * 512;
        for row in 0..256 {
            let start = row * H as usize * 4;
            gold[off + start + left..off + start + end]
                .copy_from_slice(&full[start + left..start + end]);
        }
        assert!(got == gold, "incorrect {name}");
        eprintln!("EXACT {name}");
    }
    for part in env::var("PARTS").unwrap().split(',') {
        let (warm, reps) = part.split_once('-').unwrap();
        let (warm, reps) = (
            warm.parse::<usize>().unwrap(),
            reps.parse::<usize>().unwrap(),
        );
        for r in 0..env::var("ROUNDS").unwrap().parse::<usize>().unwrap() {
            let count = plans.len();
            for j in 0..count {
                let idx = if r % 2 == 0 { j } else { count - 1 - j };
                let (name, k, shape) = &plans[(idx + r / 2) % count];
                d.arena.upload(&gpu, state, 0, &init)?;
                let cb = gpu.begin(true)?;
                for _ in 0..warm {
                    body(&d, cb, k, shape);
                }
                let mut t = timing::Timings::begin(&gpu, cb, true)?;
                for _ in 0..reps {
                    body(&d, cb, k, shape);
                }
                t.mark(cb, "probe");
                let start = ns();
                d.finish(cb)?;
                let end = ns();
                let g = shape
                    .split('+')
                    .next()
                    .unwrap()
                    .parse::<u32>()
                    .unwrap_or(if shape == "tail" { 4 } else { 52 });
                eprintln!("PROBE down {part}_{name} {r} {g} {FF} {reps} {start} {end}");
                t.log(256, None)?;
            }
        }
    }
    gpu.check()
}

#[path = "partials.rs"]
mod partials;

#[test]
#[ignore = "full projection controls on mini with per-pipeline private RADV policy"]
fn transfer() -> Result<()> {
    use std::{
        env,
        time::{SystemTime, UNIX_EPOCH},
    };
    let ns = || {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    };
    let cp = Checkpoint::open(std::path::Path::new(&env::var("MUSE_MODEL").unwrap()))?;
    let gpu = Gpu::open(None, Some(32))?;
    let mut d = Device::with_storage(&gpu, false, false, Storage::Fp16)?;
    d.enable_joint()?;
    let p = format!("{TEXT}.layers.50");
    let [q, _, _, _, gate, up] = d.joint_matrices(&cp, &p)?;
    let o = d.linear(&cp, &format!("{p}.self_attn.o_proj"), H, 4096, false)?;
    let a = d.upload(
        &(0..256 * H)
            .flat_map(|i| {
                half::f16::from_f32(((i.wrapping_mul(2654435761) >> 8) % 4093) as f32 / 2046. - 1.)
                    .to_le_bytes()
            })
            .collect::<Vec<_>>(),
    )?;
    let y = d.scratch(256, FF / 2)?;
    let mut wide = q.w;
    wide.size = u64::from(panel::QKVG * H * 2);
    let mut sets = vec![];
    for policy in env::var("CASES").unwrap().split(',') {
        eprintln!("BANK {policy}");
        std::fs::write(env::var("HERBERT_RA_FILE").unwrap(), policy)?;
        let mut dev = Device::with_storage(&gpu, false, false, Storage::Fp16)?;
        dev.enable_joint()?;
        dev.select_prefill(&format!("{}+att", catalogue::MODE))?;
        sets.push((policy.to_string(), dev));
    }
    for op in env::var("PARTS").unwrap().split(',') {
        let (g, k, len, reps) = match op {
            "pair" => (FF / 64, H, FF * 512, 9),
            "wide" => (panel::QKVG / 128, H, panel::QKVG * 1024, 36),
            "o" => (H / 128, 4096, H * 1024, 72),
            _ => panic!(),
        };
        let call = |dev: &Device, cb| match op {
            "pair" => dev.gate_up(cb, 256, a, gate.w, up.w, y),
            "wide" => dev.flow.tiles.wide.unwrap().dispatch(
                dev,
                cb,
                &[a.into(), wide, wide, y.into()],
                [256, panel::QKVG, H],
            ),
            "o" => dev.flow.tiles.out.unwrap().dispatch(
                dev,
                cb,
                &[a.into(), o.w, o.w, y.into()],
                [256, H, 4096],
            ),
            _ => unreachable!(),
        };
        let mut gold = None;
        for (i, (policy, dev)) in sets.iter().enumerate() {
            d.arena.upload(
                &gpu,
                y,
                0,
                &vec![if i == 0 { 0xa5 } else { 0x5a }; len as usize],
            )?;
            let cb = gpu.begin(true)?;
            call(dev, cb);
            gpu.barrier_to_host(cb);
            d.finish(cb)?;
            let result = d.arena.download(&gpu, y, 0, len as usize)?;
            let first = gold.get_or_insert_with(|| result.clone());
            assert!(result == *first, "mismatch {op} {policy}");
            eprintln!("EXACT {op} {policy} {len}");
        }
        let count = sets.len();
        for r in 0..env::var("ROUNDS").unwrap().parse::<usize>().unwrap() {
            for j in 0..count {
                let idx = if r % 2 == 0 { j } else { count - 1 - j };
                let (policy, dev) = &sets[(idx + r / 2) % count];
                let cb = gpu.begin(true)?;
                call(dev, cb);
                let mut t = timing::Timings::begin(&gpu, cb, true)?;
                for _ in 0..reps {
                    call(dev, cb);
                }
                t.mark(cb, "probe");
                let start = ns();
                d.finish(cb)?;
                let end = ns();
                eprintln!("PROBE {op} {op}_N{policy} {r} {g} {k} {reps} {start} {end}");
                t.log(256, None)?;
            }
        }
    }
    gpu.check()
}
