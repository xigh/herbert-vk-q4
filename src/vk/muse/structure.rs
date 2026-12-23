//! Matched-shape diagnostics only. Replayed tiles and register operands
//! are deliberately not inference modes. The ordinary BF16 execution,
//! the all-strides control and the preconverted control must agree.
use super::*;
use std::time::{SystemTime, UNIX_EPOCH};

fn ns() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos()
}

#[test]
#[ignore = "Vulkan and MUSE_MODEL required"]
fn probe() -> Result<()> {
    let cp = Checkpoint::open(std::path::Path::new(&std::env::var("MUSE_MODEL").unwrap()))?;
    let gpu = Gpu::open(None, Some(32))?;
    let rounds = std::env::var("PROBE_ROUNDS")
        .ok()
        .map_or(5, |x| x.parse::<usize>().unwrap());
    let which = std::env::var("PROBE_OPS").unwrap_or("pair,down,wide,o".into());
    let sweep = std::env::var_os("PROBE_GRID").is_some();
    let dump = std::env::var_os("PROBE_DUMP").is_some();
    let local = std::env::var_os("PROBE_LDS").is_some();
    let routes = local || std::env::var_os("PROBE_ROUTES").is_some();
    let layer = std::env::var("PROBE_LAYER").unwrap_or("0".into());
    assert!(!routes || (!sweep && std::env::var_os("PROBE_CPU_HALF").is_none()));
    for (op, width, k) in [
        ("pair", 2 * FF, H),
        ("down", H, FF),
        ("wide", panel::QKVG, H),
        ("o", H, 4096),
    ] {
        if !which.split(',').any(|s| s == op) {
            continue;
        }
        let mut d = Device::new(&gpu, false)?;
        let tensor = |key: &str| {
            cp.tensor(&format!("{TEXT}.layers.{layer}.{key}_proj.weight"))
                .0
        };
        let mut raw = match op {
            "pair" => panel::arrange(
                tensor("mlp.gate"),
                Some(tensor("mlp.up")),
                H as usize,
                64,
                64,
            ),
            "wide" => ["q", "gate", "k", "v"]
                .into_iter()
                .flat_map(|key| {
                    panel::arrange(
                        tensor(&format!("self_attn.{key}")),
                        None,
                        H as usize,
                        64,
                        64,
                    )
                })
                .collect(),
            _ => panel::arrange(
                tensor(if op == "down" {
                    "mlp.down"
                } else {
                    "self_attn.o"
                }),
                None,
                k as usize,
                64,
                64,
            ),
        };
        assert_eq!(raw.len(), (width * k * 2) as usize);
        if sweep {
            assert_eq!(op, "down");
            raw.extend_from_within(..);
        }
        let w = d.upload(&raw)?;
        let half = raw
            .chunks_exact(2)
            .flat_map(|b| half::f16::from_f32(bf16(b)).to_le_bytes())
            .collect::<Vec<_>>();
        let fp = d.upload(&half)?;
        if std::env::var_os("PROBE_CPU_HALF").is_none() {
            d.compile(
                "convert",
                include_str!("read-bandwidth.comp"),
                4,
                &["CONVERT"],
            )?;
            let cb = gpu.begin(true)?;
            d.run(
                cb,
                "convert",
                &[w.into(), w.into(), w.into(), fp.into()],
                (raw.len() as u32 / 32768, 1),
                &[],
            );
            d.finish(cb)?;
        }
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
        let y = d.scratch(
            256,
            if sweep {
                2 * width
            } else if op == "pair" {
                width / 4
            } else {
                width
            },
        )?;
        let (a16, fp16, w16, a8, fp8, w8) = if routes && !local {
            d.compile("stripe16", include_str!("stripe16.comp"), 4, &[])?;
            let mut stripe = |src: Buffer, rows: u32, vectors: u32| -> Result<Buffer> {
                assert_eq!(src.size % 65536, 0);
                let dst = d.scratch(1, (src.size / 4) as u32)?;
                let cb = gpu.begin(true)?;
                d.run(
                    cb,
                    "stripe16",
                    &[src.into(), src.into(), src.into(), dst.into()],
                    (16, (src.size / 65536) as u32),
                    &[rows, vectors],
                );
                d.finish(cb)?;
                Ok(dst)
            };
            (
                stripe(a, 256, 2)?,
                stripe(fp, 128, 2)?,
                stripe(w, 128, 2)?,
                stripe(a, 256, 1)?,
                stripe(fp, 128, 1)?,
                stripe(w, 128, 1)?,
            )
        } else {
            (a, fp, w, a, fp, w)
        };
        let mut specs = vec![];
        let mut packed_inputs = HashMap::new();
        let template = include_str!("staged.comp");
        let marker = "#ifdef PROBE_LOCAL";
        assert_eq!(template.matches(marker).count(), 1);
        let routing = template.replace(
            marker,
            concat!(
                "#ifdef PROBE_ROUTES\n",
                include_str!("routes.glsl"),
                "\n#elif defined(PROBE_LOCAL)"
            ),
        );
        let standard = [
            ("prod", ""),
            ("half", "HALF_W"),
            ("matched", "PROBE_ROUTES,HALF_W"),
            ("a64", "PROBE_ROUTES,A_DIRECT,HALF_W"),
            ("a16", "PROBE_ROUTES,A_DIRECT,A_PACK,HALF_W"),
            ("b64", "PROBE_ROUTES,B_DIRECT,HALF_W"),
            ("b16", "PROBE_ROUTES,B_DIRECT,B_PACK,HALF_W"),
            ("ab64", "PROBE_ROUTES,A_DIRECT,B_DIRECT,HALF_W"),
            (
                "ab16",
                "PROBE_ROUTES,A_DIRECT,A_PACK,B_DIRECT,B_PACK,HALF_W",
            ),
            ("b16_batch", "PROBE_ROUTES,B_DIRECT,B_PACK,HALF_W"),
            (
                "ab16_batch",
                "PROBE_ROUTES,A_DIRECT,A_PACK,B_DIRECT,B_PACK,HALF_W",
            ),
            ("a16_raw", "PROBE_ROUTES,A_DIRECT,A_PACK"),
            ("b64_raw", "PROBE_ROUTES,B_DIRECT,B_RAW"),
            ("b16_raw", "PROBE_ROUTES,B_DIRECT,B_PACK,B_RAW"),
            ("b8", "PROBE_ROUTES,B_DIRECT,B_EIGHT,HALF_W"),
            ("b8_batch", "PROBE_ROUTES,B_DIRECT,B_EIGHT,HALF_W"),
            ("b8_raw", "PROBE_ROUTES,B_DIRECT,B_EIGHT,B_RAW"),
            ("a8", "PROBE_ROUTES,A_DIRECT,A_EIGHT,HALF_W"),
            (
                "ab8",
                "PROBE_ROUTES,A_DIRECT,A_EIGHT,B_DIRECT,B_EIGHT,HALF_W",
            ),
            ("b8_lds", "PROBE_ROUTES,B_EIGHT,HALF_W"),
            ("a8_lds", "PROBE_ROUTES,A_EIGHT,HALF_W"),
            ("ab8_lds", "PROBE_ROUTES,A_EIGHT,B_EIGHT,HALF_W"),
            ("b8_lds_raw", "PROBE_ROUTES,B_EIGHT"),
            ("a8_lds_raw", "PROBE_ROUTES,A_EIGHT"),
            ("ab8_lds_raw", "PROBE_ROUTES,A_EIGHT,B_EIGHT"),
            ("matched_raw", "PROBE_ROUTES"),
            ("b16_pipe", "PROBE_ROUTES,B_DIRECT,B_PACK,B_PIPE,HALF_W"),
            ("b16_1", "PROBE_ROUTES,B_DIRECT,B_PACK,B_PIPE,LEAD=1,HALF_W"),
            ("b16_2", "PROBE_ROUTES,B_DIRECT,B_PACK,B_PIPE,LEAD=2,HALF_W"),
            ("b16_3", "PROBE_ROUTES,B_DIRECT,B_PACK,B_PIPE,LEAD=3,HALF_W"),
            (
                "b16_delay",
                "PROBE_ROUTES,B_DIRECT,B_PACK,B_PIPE,A_DELAY,HALF_W",
            ),
            ("delay_raw", "PROBE_ROUTES,A_DELAY"),
            (
                "b16_d1",
                "PROBE_ROUTES,B_DIRECT,B_PACK,B_PIPE,A_DELAY,LEAD=1,HALF_W",
            ),
            (
                "b16_d2",
                "PROBE_ROUTES,B_DIRECT,B_PACK,B_PIPE,A_DELAY,LEAD=2,HALF_W",
            ),
            (
                "b16_d3",
                "PROBE_ROUTES,B_DIRECT,B_PACK,B_PIPE,A_DELAY,LEAD=3,HALF_W",
            ),
            (
                "b16_d1_raw",
                "PROBE_ROUTES,B_DIRECT,B_PACK,B_PIPE,A_DELAY,LEAD=1,B_RAW",
            ),
            (
                "b16_d2_raw",
                "PROBE_ROUTES,B_DIRECT,B_PACK,B_PIPE,A_DELAY,LEAD=2,B_RAW",
            ),
            (
                "b16_d3_raw",
                "PROBE_ROUTES,B_DIRECT,B_PACK,B_PIPE,A_DELAY,LEAD=3,B_RAW",
            ),
            (
                "b16_d4_raw",
                "PROBE_ROUTES,B_DIRECT,B_PACK,B_PIPE,A_DELAY,B_RAW",
            ),
            (
                "ab16_pipe",
                "PROBE_ROUTES,A_DIRECT,A_PACK,B_DIRECT,B_PACK,B_PIPE,HALF_W",
            ),
            ("rot_a_raw", "PROBE_ROUTES,A_ROTATE"),
            ("rot_b_raw", "PROBE_ROUTES,B_ROTATE"),
            ("rot_ab_raw", "PROBE_ROUTES,A_ROTATE,B_ROTATE"),
            ("split_a_raw", "PROBE_ROUTES,A_SPLIT"),
            ("split_b_raw", "PROBE_ROUTES,B_SPLIT"),
            ("split_ab_raw", "PROBE_ROUTES,A_SPLIT,B_SPLIT"),
            (
                "ab16_raw",
                "PROBE_ROUTES,A_DIRECT,A_PACK,B_DIRECT,B_PACK,B_RAW",
            ),
            ("reg", "PEAK"),
            ("hold", "PROBE_LOCAL,PROBE_HOLD"),
            ("sync", "PROBE_LOCAL,PROBE_HOLD,PROBE_SYNC"),
            ("lds", "PROBE_LOCAL"),
            ("fenced", "PROBE_LOCAL,PROBE_SYNC"),
            ("stride", "PROBE_STRIDE"),
            ("read", "READ"),
            ("only_a", "PROBE_LOCAL,PROBE_HOLD_B,PROBE_SYNC"),
            ("only_b", "PROBE_LOCAL,PROBE_HOLD_A,PROBE_SYNC"),
            ("pitch8", "PROBE_LOCAL,PROBE_SYNC"),
            ("pitch10", "PROBE_LOCAL,PROBE_SYNC"),
        ];
        let schedules = lds::CASES.iter().map(|c| (c.0, ""));
        let variants = if local {
            vec![("prod", ""), ("half", "HALF_W"), ("b4fp", "HALF_W")]
                .into_iter()
                .chain(schedules)
                .collect::<Vec<_>>()
        } else {
            standard.to_vec()
        };
        for (key, option) in variants {
            let custom = option.contains("PROBE_ROUTES");
            if !local && !matches!(key, "prod" | "half") && routes != custom {
                continue;
            }
            if let Ok(allowed) = std::env::var("PROBE_ONLY") {
                if !(routes && key == "prod") && !allowed.split(',').any(|s| s == key) {
                    continue;
                }
            } else if matches!(key, "only_a" | "only_b" | "pitch8" | "pitch10") {
                continue;
            }
            if sweep && !matches!(key, "prod" | "reg" | "hold") {
                continue;
            }
            let mut defs = vec![
                "RM=4",
                "RN=4",
                "SM=4",
                "SN=2",
                "BK=64",
                match key {
                    "pitch8" => "PAD=0",
                    "pitch10" => "PAD=16",
                    _ if option.contains("A_SPLIT") => "PAD=16",
                    _ => "PAD=8",
                },
                "BLOCK_W",
                "HOIST",
                "XA_LATE",
            ];
            if option.contains("B_SPLIT") {
                defs.push("BPAD=16");
            } else if option.contains("A_SPLIT") {
                defs.push("BPAD=8");
            }
            if !key.ends_with("_batch") {
                defs.push("STREAM_B");
            }
            if op == "pair" {
                defs.extend(["PAIR", "JOIN"]);
            }
            if op == "wide" {
                defs.push("WIDE");
            }
            defs.extend(option.split(',').filter(|s| !s.is_empty()));
            eprintln!("COMPILE {op} {key}");
            if key == "read" {
                d.compile(key, include_str!("read-bandwidth.comp"), 4, &[])?;
            } else if local && !matches!(key, "prod" | "half") {
                let schedule = if key == "b4fp" { "b4" } else { key };
                d.compile(
                    key,
                    &lds::shader(template, schedule, op == "pair"),
                    4,
                    &defs,
                )?;
            } else {
                d.compile(key, if custom { &routing } else { template }, 4, &defs)?;
            }
            let weight = if option.contains("B_EIGHT") {
                if key.ends_with("_raw") {
                    w8
                } else {
                    fp8
                }
            } else if option.contains("B_PACK") {
                if option.contains("B_RAW") {
                    w16
                } else {
                    fp16
                }
            } else if (local && option.is_empty())
                || key.ends_with("_raw")
                || matches!(key, "prod" | "stride" | "read")
            {
                w
            } else {
                fp
            };
            if option.contains("A_PACK") {
                packed_inputs.insert(key, a16);
            } else if option.contains("A_EIGHT") {
                packed_inputs.insert(key, a8);
            }
            if sweep {
                for g in [
                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 18, 19, 23, 24, 25, 36, 47, 48,
                    49, 50, 51, 52, 53, 54, 55, 59, 60, 61, 64, 68, 72, 78, 84, 96, 104,
                ] {
                    specs.push((key, key, weight, (1, g), [256, g * 128, k, 0, 0]));
                }
            } else if key == "stride" {
                for (id, span, ax, bx) in [
                    ("full", k, 2048, 1024),
                    ("hot_a", k, 0, 1024),
                    ("hot_b", 0, 2048, 0),
                    ("hot_ab", 0, 0, 0),
                ] {
                    specs.push((id, key, w, (1, width / 128), [span, width, k, ax, bx]));
                }
            } else {
                let grid = if key == "read" {
                    (width / 128, k / 128)
                } else {
                    (1, width / 128)
                };
                specs.push((key, key, weight, grid, [256, width, k, 0, 0]));
            }
        }
        let input = |key: &str| packed_inputs.get(key).copied().unwrap_or(a);
        if dump {
            continue;
        }
        let mut reference = vec![];
        let mut sentinel = vec![];
        if !sweep {
            for &(id, key, b, grid, params) in &specs {
                if !routes && !matches!(id, "prod" | "half" | "full" | "read") {
                    continue;
                }
                if routes && !sentinel.is_empty() {
                    // A missing store must not inherit the previous correct result.
                    d.arena.upload(&gpu, y, 0, &sentinel)?;
                }
                let cb = gpu.begin(true)?;
                d.run(
                    cb,
                    key,
                    &[input(id).into(), b.into(), b.into(), y.into()],
                    grid,
                    &params,
                );
                gpu.barrier_to_host(cb);
                d.finish(cb)?;
                let got = d.arena.download(&gpu, y, 0, y.size as usize)?;
                if id == "read" {
                    let checksum = |bytes: &[u8]| {
                        bytes
                            .chunks_exact(4)
                            .fold(0u32, |v, s| v ^ u32::from_le_bytes(s.try_into().unwrap()))
                    };
                    assert_eq!(checksum(&raw), checksum(&got[..raw.len() / 1024]));
                } else if reference.is_empty() {
                    if routes {
                        assert_eq!(id, "prod");
                        assert!(got.iter().any(|&v| v != 0));
                        sentinel = got.iter().map(|&v| !v).collect();
                    }
                    reference = got;
                } else {
                    let diffs = reference.iter().zip(&got).filter(|(a, b)| a != b).count();
                    eprintln!("DIFF {op} {id} {diffs} / {}", got.len());
                    assert!(got == reference, "{op}/{id}");
                }
                eprintln!("CHECK {op} {id} ok");
                if let Ok(dir) = std::env::var("PROBE_SAVE") {
                    if id == "prod" {
                        std::fs::write(format!("{dir}/{op}.bin"), &reference).unwrap();
                    }
                }
            }
        }
        for r in 0..rounds {
            for j in 0..specs.len() {
                let idx = if r % 2 == 0 { j } else { specs.len() - 1 - j };
                let offset = if local { r * 7 } else { r * 5 };
                let (id, key, b, grid, params) = specs[(idx + offset) % specs.len()];
                let estimate = if id == "read" {
                    raw.len() as f64 / 70e6
                } else {
                    512. * k as f64 * 128. * (grid.1.max(12) as f64) / 12e9
                };
                let reps = ((if sweep { 68. } else { 175. }) / estimate).ceil() as u32;
                for pass in 0..2 {
                    let cb = gpu.begin(true)?;
                    let mut timer = timing::Timings::begin(&gpu, cb, pass == 1)?;
                    for _ in 0..if pass == 0 { (reps / 2).max(1) } else { reps } {
                        d.run(
                            cb,
                            key,
                            &[input(id).into(), b.into(), b.into(), y.into()],
                            grid,
                            &params,
                        );
                    }
                    timer.mark(cb, "probe");
                    let start = ns();
                    d.finish(cb)?;
                    if pass == 1 {
                        let end = ns();
                        eprintln!("PROBE {op} {id} {r} {} {k} {reps} {start} {end}", grid.1);
                        timer.log(256, None)?;
                    }
                }
            }
        }
    }
    Ok(())
}
