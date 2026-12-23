//! MLP schedule experiments on the 256 x 128 output tile.
use super::*;

// Index the sixteen independent accumulators along rows, columns or
// smaller rectangles. Within each accumulator, K remains strictly increasing.
pub(super) fn sequence(key: &str, pair: bool) -> String {
    use std::fmt::Write;
    let [path, da, db, fence, load] = key
        .strip_prefix("seq")
        .unwrap()
        .split('_')
        .map(|x| x.parse::<usize>().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let mut path_indices = Vec::new();
    for z in 0..4 {
        for t in 0..16 {
            let (i, j) = (t % 4, t / 4);
            let (i, j) = match path {
                0 | 10 => (i, j),
                1 => (j, i),
                2 => (t % 2 + t / 8 * 2, t / 2 % 4),
                3 => (t / 2 % 4, t % 2 + t / 8 * 2),
                4 => (t % 2 + t / 4 % 2 * 2, t / 2 % 2 + t / 8 * 2),
                5 => (t / 2 % 2 + t / 8 * 2, t % 2 + t / 4 % 2 * 2),
                6 => (if j % 2 == 0 { i } else { 3 - i }, j),
                7 => (j, if j % 2 == 0 { i } else { 3 - i }),
                8 => (i, if z % 2 == 0 { j } else { 3 - j }),
                9 => (i, (j + z) % 4),
                _ => panic!("{key}"),
            };
            path_indices.push((z, i, j));
        }
    }
    let mut code = String::from("MAT(float16_t,A) lhs[16];\nMAT(float16_t,B) rhs[16];\n");
    let mut last_read = 0;
    for slot in 0..=64 {
        if slot == load {
            code.push_str("for(uint j=0;j<AX;j++) xx[j]=x[ax+j*THREADS];\n");
        }
        for z in 0..4 {
            for i in 0..4 {
                let first = path_indices
                    .iter()
                    .position(|&(d, a, _)| d == z && a == i)
                    .unwrap();
                let first = if path == 10 { z * 16 } else { first };
                if first.saturating_sub(da) == slot {
                    writeln!(code,"coopMatLoad(lhs[{}],a,(r+{}u)*STRIDE+{}u,STRIDE,gl_CooperativeMatrixLayoutRowMajor);",4*z+i,i*16,z*2).unwrap();
                    last_read = slot;
                }
            }
            for j in 0..4 {
                let first = path_indices
                    .iter()
                    .position(|&(d, _, b)| d == z && b == j)
                    .unwrap();
                if first.saturating_sub(db) == slot {
                    let col = if pair {
                        format!("c/2+{}u", j % 2 * 16 + j / 2 * 64)
                    } else {
                        format!("c+{}u", j * 16)
                    };
                    writeln!(code,"coopMatLoad(rhs[{}],b,({col})*BSTRIDE+{}u,BSTRIDE,gl_CooperativeMatrixLayoutColumnMajor);",4*z+j,z*2).unwrap();
                    last_read = slot;
                }
            }
        }
        if slot == 64 - fence {
            code.push_str("barrier();\n");
        }
        if slot < 64 {
            let (z, i, j) = path_indices[slot];
            writeln!(
                code,
                "acc[{i}][{j}]=coopMatMulAdd(lhs[{}],rhs[{}],acc[{i}][{j}]);",
                4 * z + i,
                4 * z + j
            )
            .unwrap();
        }
    }
    assert!(last_read <= 64 - fence && load <= 64);
    let src = tune::shader("2short_sw", pair);
    let body = src
        .split_once("MAT(float16_t,A) lhs[16];")
        .unwrap()
        .1
        .split_once("barrier();\n")
        .unwrap()
        .0;
    let original = format!("MAT(float16_t,A) lhs[16];{body}barrier();\n");
    assert_eq!(src.matches(&original).count(), 2);
    src.replace(&original, &code)
}

// Keys are unique per plan AND per operation in the resident pipeline cache.
pub(super) fn compile(d: &mut Device, key: &'static str, plan: &str, pair: bool) -> Result<()> {
    if d.kernels.contains_key(key) {
        return Ok(());
    }
    let flags = flags(pair);
    d.generated(key, 4, &flags, || sequence(plan, pair))
}

fn flags(pair: bool) -> Vec<&'static str> {
    let mut flags = vec![
        "RM=4", "RN=4", "SM=4", "SN=2", "BK=64", "PAD=8", "BLOCK_W", "HOIST", "STREAM_B", "XA_LATE",
    ];
    if pair {
        flags.extend(["PAIR", "JOIN"]);
    }
    flags
}

#[cfg(test)]
fn diagnostic(key: &str, pair: bool) -> String {
    use std::fmt::Write;
    let base = tune::shader("2short_sw", pair);
    if let Some(variant) = key.strip_prefix("tile") {
        let flags = match variant {
            "Reg" => "#define PEAK",
            "Keep" => "#define PROBE_LOCAL\n#define PROBE_HOLD",
            "Sync" => "#define PROBE_LOCAL\n#define PROBE_HOLD\n#define PROBE_SYNC",
            "A" => "#define PROBE_LOCAL\n#define PROBE_HOLD_B\n#define PROBE_SYNC",
            "B" => "#define PROBE_LOCAL\n#define PROBE_HOLD_A\n#define PROBE_SYNC",
            "AB" => "#define PROBE_LOCAL\n#define PROBE_SYNC",
            "Read" => "#define PROBE_LOCAL",
            _ => panic!("{key}"),
        };
        return base.replacen("#version 450", &format!("#version 450\n{flags}"), 1);
    }
    if key.starts_with("grid") || key == "dual" {
        return base;
    }
    if matches!(key, "step" | "hotA" | "hotB" | "hotAB") {
        return base.replacen("#version 450", "#version 450\n#define PROBE_STRIDE", 1);
    }
    let (begin, _) = base.split_once("#ifdef PROBE_LOCAL").unwrap();
    let end = base.rsplit_once("#endif\n#ifdef PAIR\n").unwrap().1;
    let mut out = format!(
        "{begin}
    for(uint j=t;j<BM*8;j+=THREADS) a[j+j/8]=x[j];
    for(uint j=t;j<BN*8;j+=THREADS) b[j+j/8]=w[col*8+j];
    barrier();
    MAT(float16_t,A) left[4];
    MAT(float16_t,B) right[4];\n"
    );
    let lhs = |i, z: &str| {
        format!("coopMatLoad(left[{i}],a,(r+{}u)*STRIDE+{z},STRIDE,gl_CooperativeMatrixLayoutRowMajor);\n",16*i)
    };
    let rhs = |i: usize, z: &str| {
        let c = if pair {
            format!("c/2+{}u", 16 * (i % 2) + 64 * (i / 2))
        } else {
            format!("c+{}u", 16 * i)
        };
        format!("coopMatLoad(right[{i}],b,({c})*BSTRIDE+{z},BSTRIDE,gl_CooperativeMatrixLayoutColumnMajor);\n")
    };
    let a = matches!(key, "feedA" | "local" | "sync");
    let b = matches!(key, "feedB" | "local" | "sync");
    let sync = matches!(key, "hold" | "feedA" | "feedB" | "sync");
    for i in 0..4 {
        if !a {
            out.push_str(&lhs(i, "0u"));
        }
        if !b {
            out.push_str(&rhs(i, "0u"));
        }
    }
    let steps = match key {
        "reg1" => 1,
        "reg4" => 4,
        "reg8" | "hold" | "feedA" | "feedB" | "local" | "sync" => 8,
        _ => panic!("{key}"),
    };
    writeln!(out, "for(uint s=0;s<k;s+={}u){{", 16 * steps).unwrap();
    for depth in 0..steps {
        if sync && depth % 4 == 0 {
            out.push_str("barrier();\n");
        }
        let z = format!("(((s/128+{depth}u)%4)*2)");
        if a {
            for i in 0..4 {
                out.push_str(&lhs(i, &z));
            }
        }
        for j in 0..4 {
            if b {
                out.push_str(&rhs(j, &z));
            }
            for i in 0..4 {
                writeln!(
                    out,
                    "acc[{i}][{j}]=coopMatMulAdd(left[{i}],right[{j}],acc[{i}][{j}]);"
                )
                .unwrap();
            }
        }
        if sync && depth % 4 == 3 {
            out.push_str("barrier();\n");
        }
    }
    out.push_str("}\n#ifdef PAIR\n");
    out.push_str(end);
    out
}

#[cfg(test)]
fn real(key: &str) -> bool {
    matches!(key, "dual" | "step") || key.starts_with("seq") || key.contains("Phase")
}

#[cfg(test)]
fn program(d: &mut Device, key: &'static str, op: &str) -> Result<()> {
    let mut flags = flags(op == "pair");
    let keyplan = if let Some((head, mode)) = key.split_once("Phase") {
        flags.push(match mode {
            "B" => "ISSUE_BOTH",
            "S" => "ISSUE_STORES",
            "L" => "ISSUE_LOADS",
            _ => panic!(),
        });
        head
    } else {
        key
    };
    let source = if keyplan.starts_with("seq") {
        sequence(keyplan, op == "pair")
    } else {
        diagnostic(keyplan, op == "pair")
    };
    d.compile(key, &source, 4, &flags)
}
#[cfg(test)]
mod bench {
    use super::*;
    use std::{
        env,
        time::{SystemTime, UNIX_EPOCH},
    };
    fn ns() -> u128 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    }
    #[test]
    fn unchanged_control() {
        for pair in [false, true] {
            assert_eq!(
                sequence("seq10_0_2_0_0", pair),
                tune::shader("2short_sw", pair)
            );
            for path in 0..10 {
                let s = sequence(&format!("seq{path}_2_2_4_0"), pair);
                for i in 0..4 {
                    for j in 0..4 {
                        assert_eq!(
                            s.matches(&format!("acc[{i}][{j}]=coopMatMulAdd(lhs["))
                                .count(),
                            8
                        );
                    }
                }
            }
        }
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
        assert_eq!(keys[0], "dual");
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
            let mut fp = d.load_words(&raw)?.into_owned();
            if op == "down" {
                fp.extend_from_within(..256 * k as usize * 2);
            }
            let b = d.upload(&fp)?;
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
            let y = d.scratch(256, if op == "pair" { width / 4 } else { width + 256 })?;
            let args = [a.into(), b.into(), b.into(), y.into()];
            let setup = |key: &str| {
                let groups = key
                    .strip_prefix("grid")
                    .map_or(width / 128, |v| v.parse::<u32>().unwrap());
                assert!(groups == width / 128 || (op == "down" && (48..=54).contains(&groups)));
                let sa = if key.contains('A') { 0 } else { 2048 };
                let sb = if key.contains('B') { 0 } else { 1024 };
                ((1, groups), [k, groups * 128, k, sa, sb])
            };
            let len = 256 * width as usize * if op == "pair" { 1 } else { 4 };
            let mut reference = vec![];
            for &key in &keys {
                let (grid, params) = setup(key);
                eprintln!("COMPILE {op} {key}");
                program(&mut d, key, op)?;
                if !reference.is_empty() {
                    let sentinel = reference.iter().map(|&v: &u8| !v).collect::<Vec<_>>();
                    d.arena.upload(&gpu, y, 0, &sentinel)?;
                }
                let cb = gpu.begin(true)?;
                d.run(cb, key, &args, grid, &params);
                gpu.barrier_to_host(cb);
                d.finish(cb)?;
                let got = d.arena.download(&gpu, y, 0, len)?;
                if !real(key) {
                    eprintln!("SYNTH {op} {key}");
                    continue;
                }
                if reference.is_empty() {
                    assert!(got.iter().any(|&v| v != 0));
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
                    let key = keys[(index + 3 * (r / 2)) % keys.len()];
                    let (grid, params) = setup(key);
                    for timed in [false, true] {
                        let cb = gpu.begin(true)?;
                        let mut t = timing::Timings::begin(&gpu, cb, timed)?;
                        for _ in 0..if timed { reps } else { reps / 2 } {
                            d.run(cb, key, &args, grid, &params);
                        }
                        t.mark(cb, "probe");
                        let start = ns();
                        d.finish(cb)?;
                        let end = ns();
                        if timed {
                            eprintln!("PROBE {op} {key} {r} {} {k} {reps} {start} {end}", grid.1);
                            t.log(256, None)?;
                        }
                    }
                }
            }
        }
        gpu.check()
    }
}
