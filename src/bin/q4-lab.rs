//! Resident, single-stream Qwen4 laboratory. Timers exclude reset, loading, tokenisation and scoring.
use herbert_vk::core::half16::to_f32;
use herbert_vk::vk::engine::{Engine, Options};
use serde_json::json;
use std::{collections::HashMap, env, fs, path::PathBuf, time::Instant};
fn var(k: &str, d: &str) -> String {
    env::var(k).unwrap_or_else(|_| d.to_string())
}
fn count(k: &str, d: usize) -> usize {
    var(k, &d.to_string()).parse().unwrap()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    if let Ok(plan) = env::var("BATCH") {
        return herbert_vk::vk::engine::with_resident_q4(|| {
            let mut seen = std::collections::HashSet::new();
            for batch in 0..100 {
                let path = if batch == 0 {
                    plan.clone()
                } else {
                    format!("{plan}.{batch}")
                };
                if !std::path::Path::new(&path).is_file() {
                    break;
                }
                for line in fs::read_to_string(&path)?.lines().filter(|l| !l.is_empty()) {
                    let mut words = line.split_whitespace();
                    let tag = words.next().unwrap();
                    assert!(
                        tag.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
                            && seen.insert(tag.to_string())
                    );
                    let tests = words.next().unwrap().to_string();
                    let profile = words.next().unwrap() == "1";
                    let mode = words.next().unwrap().parse()?;
                    let mut opts = env::args().skip(1).collect::<Vec<_>>();
                    opts.extend(words.map(str::to_string));
                    eprintln!("[job] {tag} {tests} {profile} {mode} {opts:?}");
                    run(tag, tests, profile, mode, opts)?;
                }
            }
            Ok(())
        });
    }
    run(
        "",
        var("TESTS", "fr0:256:32:3"),
        count("PROFILE", 0) != 0,
        count("LOGITS", 0),
        env::args().skip(1).collect(),
    )
}
fn run(
    tag: &str,
    spec: String,
    profile: bool,
    mode: usize,
    mut opts: Vec<String>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut capacity = count("CAP", 2304);
    opts.retain(|v| match v.strip_prefix("@cap=") {
        Some(n) => {
            capacity = n.parse().expect("capacity");
            false
        }
        None => true,
    });
    let selected = var("DUMP_JOBS", "");
    let dump_spv = env::var_os("SPV").map(PathBuf::from).or_else(|| {
        (!tag.is_empty() && selected.split(',').any(|job| job == tag))
            .then(|| PathBuf::from(var("SAVE", ".")).join(tag).join("spv"))
    });
    let o = Options {
        device: None,
        subgroup: None,
        capacity,
        dump_spv,
        tune: opts,
        profile,
        logits: mode == 1 || mode == 2,
        q4_cache: None,
        gemm_cache: None,
    };
    let inputs: HashMap<String, Vec<u32>> =
        serde_json::from_slice(&fs::read(var("CORPUS", "tools/input.json"))?)?;
    let t = Instant::now();
    let mut e = Engine::load(&PathBuf::from(env::var("MODEL")?), &o)?;
    eprintln!("[lab] load {:.3}s", t.elapsed().as_secs_f64());
    let mut warm = count("WARM", 1);
    for test in spec.split(',') {
        let a: Vec<_> = test.split(':').collect();
        let name = a[0];
        let ids = &inputs[name];
        let p: usize = a[1].parse()?;
        let d: usize = a[2].parse()?;
        let reps: usize = a[3].parse()?;
        assert!(p > 0 && p + d <= ids.len() && p + d <= o.capacity);
        let greedy = mode == 3 || count("GREEDY", 0) != 0;
        let mut reference = Vec::<u8>::new();
        if o.logits && mode == 1 {
            assert!(!greedy && p == 256 && d <= 32);
            reference = fs::read(format!("bf/{name}.f32"))?;
        }
        e.clear_profile();
        for j in 0..reps + warm {
            if j == warm || (j > warm && count("COOL_REPS", 0) == 1) {
                if let Ok(path) = env::var("THERMAL") {
                    let status = std::process::Command::new("python3")
                        .args(["-B", "tools/cool.py", &format!("{tag}{test}"), &path])
                        .status()?;
                    assert!(status.success());
                }
            }
            e.reset()?;
            let mut preds = Vec::with_capacity(d + 1);
            let mut rows = Vec::with_capacity(if o.logits { (d + 1) * 248320 } else { 0 });
            let t = Instant::now();
            let first = e.prefill(&ids[..p])?;
            let pp = t.elapsed().as_secs_f64();
            preds.push(first);
            if o.logits {
                rows.extend_from_slice(e.logits());
            }
            let mut i = p;
            let t = Instant::now();
            if d > 0 {
                let actual =
                    e.generate(if greedy { first } else { ids[p] }, d, &mut |next, r| {
                        preds.push(next);
                        if o.logits {
                            rows.extend_from_slice(r);
                        }
                        i += 1;
                        Ok(if i == p + d {
                            None
                        } else if greedy {
                            Some(next)
                        } else {
                            Some(ids[i])
                        })
                    })?;
                assert_eq!(actual, d);
            }
            let dt = t.elapsed().as_secs_f64();
            if j < warm {
                e.clear_profile();
                continue;
            }
            let mut scores = Vec::new();
            if mode == 2 {
                let file = format!(
                    "{}/{tag}{}-{}-{}-{}.f16",
                    env::var("SAVE")?,
                    name,
                    p,
                    d,
                    j - warm
                );
                assert_eq!(rows.len(), (d + 1) * 248320);
                let bytes: Vec<u8> = rows.iter().flat_map(|x| x.to_le_bytes()).collect();
                fs::write(file, bytes)?;
            } else if o.logits {
                assert_eq!(rows.len(), (d + 1) * 248320);
                for (r, logits) in rows.chunks_exact(248320).enumerate() {
                    let bytes = &reference[r * 248320 * 4..(r + 1) * 248320 * 4];
                    let z = |k: usize| {
                        f32::from_le_bytes(bytes[k * 4..k * 4 + 4].try_into().unwrap()) as f64
                    };
                    let q = |k: usize| to_f32(logits[k]) as f64;
                    let (mut ma, mut mb, mut ka, mut kb) =
                        (f64::NEG_INFINITY, f64::NEG_INFINITY, 0, 0);
                    for k in 0..248320 {
                        if z(k) > ma {
                            ma = z(k);
                            ka = k;
                        }
                        if q(k) > mb {
                            mb = q(k);
                            kb = k;
                        }
                    }
                    let (mut sa, mut sb, mut diff) = (0., 0., 0.);
                    for k in 0..248320 {
                        let a = z(k) - ma;
                        let b = q(k) - mb;
                        sa += a.exp();
                        sb += b.exp();
                        diff += a.exp() * (a - b);
                    }
                    let kl = diff / sa + (sb / sa).ln();
                    assert!(kl.is_finite() && kl >= -1e-10);
                    scores.push(json!([kl, ka, kb]));
                }
            }
            println!(
                "{}",
                json!({"job":tag,"input":name,"p":p,"d":d,"repeat":j-warm,"greedy":greedy,"prefill_s":pp,"decode_s":dt,"pp":p as f64/pp,"tg":d as f64/dt,"pred":preds,"scores":scores})
            );
        }
        if let Some(report) = e.profile_report() {
            eprintln!("[lab] {test}\n{report}");
        }
        warm = count("WARM_EACH", 0);
    }
    Ok(())
}
