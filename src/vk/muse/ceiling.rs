//! Matched main-grid controls for mini. Tests only.
#[path = "cycles.rs"]
mod cycles;
use super::*;
use std::{
    env,
    time::{SystemTime, UNIX_EPOCH},
};
// Feed the exact product list from the production body, with either
// eight invariant register operands or 32 rotating fragments per stage.
fn local(src: &str, key: &str) -> String {
    let short = key.ends_with("64");
    let key = key.trim_end_matches("64");
    use std::fmt::Write;
    let (begin, _) = src.split_once("#ifdef PROBE_LOCAL").unwrap();
    let end = src.rsplit_once("#endif\n#ifdef PAIR\n").unwrap().1;
    let samples = src
        .split_once("MAT(float16_t,B) rhs[16];")
        .unwrap()
        .1
        .split_once("barrier();")
        .unwrap()
        .0;
    let mut out = String::from(begin);
    let hold = matches!(key, "reg" | "held" | "fence");
    let sync = matches!(key, "fence" | "sync");
    if key != "reg" {
        out.push_str("for(uint j=t;j<BM*8;j+=THREADS)a[j+j/8]=x[j];\nfor(uint j=t;j<BN*8;j+=THREADS)b[j+j/8]=w[col*8+j];\nbarrier();\n");
    }
    out.push_str("MAT(float16_t,A) lhs[16];\nMAT(float16_t,B) rhs[16];\n");
    let mut code = String::new();
    for line in samples.lines() {
        if line.starts_with("coopMatLoad(") {
            let v: usize = line
                .split_once('[')
                .unwrap()
                .1
                .split_once(']')
                .unwrap()
                .0
                .parse()
                .unwrap();
            let a = line.contains("(lhs[");
            if hold {
                if v >= 4 {
                    continue;
                }
                let l = if key == "reg" {
                    line.replace(",a,(", ",x,(")
                        .replace(",b,(", ",w,col*8+(")
                        .replace("BSTRIDE", "STRIDE")
                        .replace("STRIDE", "8")
                } else {
                    line.to_owned()
                };
                writeln!(out, "{l}").unwrap();
            } else {
                let offset = format!("+{}u,", v / 4 * 2);
                // Replace the final offset only, preserving the row term.
                let stride = if a { "STRIDE" } else { "BSTRIDE" };
                let pattern = format!("*{stride}{offset}");
                assert!(line.contains(&pattern));
                writeln!(
                    code,
                    "{}",
                    line.replace(
                        &pattern,
                        &format!("*{stride}+((outer/128u+{}u+part)%4u)*2u,", v / 4)
                    )
                )
                .unwrap();
            }
        } else if line.starts_with("acc[") {
            let mut l = line.to_owned();
            if hold {
                for i in 4..16 {
                    l = l.replace(&format!("[{i}]"), &format!("[{}]", i % 4));
                }
            }
            writeln!(code, "{l}").unwrap();
        }
    }
    assert_eq!(code.matches("coopMatMulAdd").count(), 64);
    out.push_str(if short {
        "for(uint outer=0;outer<k;outer+=64u){\n"
    } else {
        "for(uint outer=0;outer<k;outer+=128u){\n"
    });
    for part in 0..if short { 1 } else { 2 } {
        writeln!(out, "{{const uint part={part}u;").unwrap();
        if sync {
            out.push_str("barrier();\n");
        }
        out.push_str(&code);
        if sync {
            out.push_str("barrier();\n");
        }
        out.push_str("}\n");
    }
    out.push_str("}\n#ifdef PAIR\n");
    out.push_str(end);
    out
}
fn source(key: &str, pair: bool) -> (String, Vec<&'static str>) {
    let plan = if pair { "bZg32_16X1_0_0Y1" } else { "base" };
    let (mut src, mut flags) = body::shader(plan, pair);
    match key {
        "real" => (),
        "reg" | "held" | "fence" | "lds" | "sync" | "reg64" | "held64" | "fence64" | "lds64"
        | "sync64" => src = local(&src, key),
        "plain" | "keep" | "wait" | "read" | "renew" | "keep2" | "wait2" | "read2" | "renew2" => {
            src = include_str!("staged.comp").into();
            if key.ends_with('2') {
                let begin = "    for(uint s=0;s<k;s+=BK){\n#ifdef PROBE_SYNC";
                let end = "\n    }\n#elif defined(PEAK)";
                let (head, rest) = src.split_once(begin).unwrap();
                let (part, tail) = rest.split_once(end).unwrap();
                src=format!("{head}    for(uint outer=0;outer<k;outer+=2*BK){{\n{{uint s=outer;\n#ifdef PROBE_SYNC{part}\n}}\n{{uint s=outer+BK;\n#ifdef PROBE_SYNC{part}\n}}{end}{tail}");
            }
            let key = key.trim_end_matches('2');
            if key == "plain" {
                flags.push("PEAK");
            } else {
                flags.push("PROBE_LOCAL");
                if matches!(key, "keep" | "wait") {
                    flags.push("PROBE_HOLD");
                }
                if matches!(key, "wait" | "renew") {
                    flags.push("PROBE_SYNC");
                }
            }
        }
        "step" | "hotA" | "hotB" | "hotAB" => {
            // The joined panel starts at col*k/8, including for striped lanes.
            flags.push("PROBE_STRIDE");
            src = src.replace("col*(m/8)+t;", "col*(k/8)+t;");
            if pair {
                src = src.replace("col*(k/8)+t;", "col*(k/8)+(t/16u*64u+t%16u);");
            }
        }
        "mul" if pair => {
            assert!(src.contains("/(1.+exp(-gate))"));
            src = src.replace("/(1.+exp(-gate))", "");
        }
        _ => panic!("{key}"),
    }
    (src, flags)
}
fn program(d: &mut Device, key: &'static str, pair: bool) -> Result<bool> {
    let (src, flags) = source(key, pair);
    d.compile(key, &src, 4, &flags)?;
    Ok(matches!(key, "real" | "step"))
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
    assert_eq!(keys[0], "real");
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
            let exact = program(&mut d, key, op == "pair")?;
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
            if !exact {
                eprintln!("SYNTH {op} {key}");
                continue;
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
                let key = keys[(index + 3 * (r / 2)) % keys.len()];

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
