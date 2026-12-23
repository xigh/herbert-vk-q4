//! Generate independent 64-wide stages in a single loop back edge.
//! The live tile is carried in VGPRs. The LDS arrays are reused after
//! the original second barrier, so the register allocator can alternate
//! incoming and outgoing buffers without adding another shared tile.
use super::*;

#[derive(Clone, Copy)]
struct Order {
    stages: usize,
    schedule: &'static str,
    wrap: bool,
    weight_late: bool,
    swapped: bool,
}

fn order(name: &str) -> Order {
    let (stages, plan) = name.split_at(1);
    let (plan, flags) = plan.split_once('_').unwrap_or((plan, ""));
    let schedule = match plan {
        "short" => "b2",
        "long" => "b6",
        "ahead" => "a2b2",
        "delay" => "mid4",
        "end" => "end4",
        "late" => "late4",
        "std" | "wrap" | "weight" | "swap" | "both" => "b4",
        _ => panic!("unknown schedule {name}"),
    };
    Order {
        stages: stages.parse().unwrap(),
        schedule,
        wrap: plan == "wrap" || flags.contains('w'),
        weight_late: matches!(plan, "weight" | "both") || flags.contains('l'),
        swapped: matches!(plan, "swap" | "both") || flags.contains('s'),
    }
}

pub(super) fn shader(name: &str, pair: bool) -> String {
    let source = include_str!("staged.comp");
    if name == "base" {
        return lds::shader(source, "b4", pair);
    }
    let Order {
        stages,
        schedule,
        wrap,
        weight_late,
        swapped,
    } = order(name);
    assert!([1, 2, 4, 8].contains(&stages));
    let raw = lds::shader(source, schedule, pair);
    let (head, rest) = raw.split_once("#ifdef UNROLL2\n").unwrap();
    let (_, rest) = rest.split_once("#ifdef HOIST\n").unwrap();
    let (body, tail) = rest.split_once("#ifndef FENCE\n").unwrap();
    let mut body = format!("#ifdef HOIST\n{body}");
    if swapped {
        let at = body.find("        for(uint j=0;j<AX;j++)").unwrap();
        let mid = body.find("        for(uint j=0;j<BW;j++)").unwrap();
        let last = body.find("        barrier();").unwrap();
        body = format!(
            "{}{}{}{}",
            &body[..at],
            &body[mid..last],
            &body[at..mid],
            &body[last..]
        );
    }
    let mut out = String::from(head);
    let flags = name.split_once('_').map_or("", |x| x.1);
    if weight_late {
        out.push_str("#define WB_LATE\n");
    }
    out.push_str(&format!(
        "for(uint outer=0;outer<k;outer+={}u){{\n",
        stages * 64
    ));
    for part in 0..stages {
        out.push_str("{\n");
        if part + 1 < stages {
            out.push_str("ax+=stepA; bx+=stepB;\n");
        } else if wrap {
            out.push_str(&format!(
                "ax=outer+{}u<k?ax+stepA:t; bx=outer+{}u<k?bx+stepB:col*(k/8)+t;\n",
                64 * stages,
                64 * stages
            ));
        } else {
            out.push_str(&format!(
                "uint advance=uint(outer+{}u<k); ax+=stepA*advance; bx+=stepB*advance;\n",
                64 * stages
            ));
        }
        let mut current = body.clone();
        if flags.contains('a') && part == 0 || flags.contains('b') && part == 1 {
            current = current.replace(
                "for(uint j=0;j<AX;j++) xx[j]=x[ax+j*THREADS];",
                "for(uint i=0;i<AX;i++) {uint j=AX-1-i;xx[j]=x[ax+j*THREADS];}",
            );
        }
        if flags.contains('r') && part == 1 {
            current = current.replace(
                "for(uint j=0;j<BW;j++){",
                "for(uint i=0;i<BW;i++){uint j=BW-1-i;",
            );
        }
        if flags.contains('x') {
            let count = part * 64 + 64;
            current.insert_str(
                0,
                &format!("uint zK=min(outer+{count}u,k-64u);ax=zK*32+t;bx=col*(k/8)+zK*16+t;\n"),
            );
        }
        out.push_str(&current);
        out.push_str("barrier();\n}\n");
    }
    out.push_str("}\n#endif\n#ifdef PAIR\n");
    out.push_str(tail.split_once("#ifdef PAIR\n").unwrap().1);
    out
}

pub(super) fn compile(d: &mut Device, key: &'static str, plan: &str, op: &str) -> Result<()> {
    let mut flags = vec![
        "RM=4", "RN=4", "SM=4", "SN=2", "BK=64", "PAD=8", "BLOCK_W", "HOIST", "STREAM_B", "XA_LATE",
    ];
    if op == "pair" {
        flags.extend(["PAIR", "JOIN"]);
    }
    if op == "wide" {
        flags.push("WIDE");
    }
    d.generated(key, 4, &flags, || shader(plan, op == "pair"))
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
    fn verify_unroll() {
        for n in [
            "1std", "2std", "4std", "8std", "2swap", "2weight", "4delay", "2wrap",
        ] {
            let stages = order(n).stages;
            for k in [H, FF, 4096] {
                assert_eq!(k as usize % (64 * stages), 0);
            }
            let s = shader(n, true);
            assert_eq!(s.matches("coopMatLoad(lhs[").count(), 16 * stages);
            assert_eq!(s.matches("coopMatLoad(rhs[").count(), 16 * stages);
            assert_eq!(s.matches("=coopMatMulAdd(lhs[").count(), 64 * stages);
            assert_eq!(s.matches("MAT(float16_t,A) lhs[16]").count(), stages);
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
        assert_eq!(keys[0], "base");
        let layer = env::var("LAYER").unwrap_or("0".into());
        for (op, width, k) in [
            ("pair", 2 * FF, H),
            ("down", H, FF),
            ("wide", panel::QKVG, H),
            ("o", H, 4096),
        ] {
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
            let fp = d.load_words(&raw)?;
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
            let y = d.scratch(256, if op == "pair" { width / 4 } else { width })?;
            let args = [a.into(), b.into(), b.into(), y.into()];
            let grid = (1, width / 128);
            let mut reference = vec![];
            for &key in &keys {
                if key != "base" {
                    assert_eq!(k as usize % (order(key).stages * 64), 0);
                }
                eprintln!("COMPILE {op} {key}");
                compile(&mut d, key, key, op)?;
                if !reference.is_empty() {
                    let sentinel = reference.iter().map(|&v: &u8| !v).collect::<Vec<_>>();
                    d.arena.upload(&gpu, y, 0, &sentinel)?;
                }
                let cb = gpu.begin(true)?;
                d.run(cb, key, &args, grid, &[256, width, k]);
                gpu.barrier_to_host(cb);
                d.finish(cb)?;
                let got = d.arena.download(&gpu, y, 0, y.size as usize)?;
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
                "wide" => 56,
                _ => 116,
            };
            for r in 0..rounds {
                for j in 0..keys.len() {
                    let index = if r % 2 == 0 { j } else { keys.len() - 1 - j };
                    let key = keys[(index + 3 * (r / 2)) % keys.len()];
                    for timed in [false, true] {
                        let cb = gpu.begin(true)?;
                        let mut t = timing::Timings::begin(&gpu, cb, timed)?;
                        for _ in 0..if timed { reps } else { reps / 2 } {
                            d.run(cb, key, &args, grid, &[256, width, k]);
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
