//! Evaluate P(reference) || Q(candidate) on the full vocabulary at every
//! position of one or more teacher-forced text blocks. Scoring is not timed.
use herbert_vk::model::muse::{Checkpoint, VOCAB};
use herbert_vk::vk::{context::Gpu, muse::Decoder};
use serde::Deserialize;
use serde_json::json;
use std::{env, fs::File, path::Path, time::Instant};

#[path = "muse_kl/weights.rs"]
mod weights;

#[derive(Deserialize)]
struct Input {
    ids: Vec<u32>,
}

fn top(x: &[f32]) -> usize {
    x.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

/// D(P||Q) = log E_p exp(q_logit - p_logit) - E_p(q_logit - p_logit).
/// Model logits are capped at +/-20. Use expm1/log1p to retain tiny differences.
fn kl(p: &[f32], q: &[f32]) -> f64 {
    assert_eq!(p.len(), q.len());
    let (mut z, mut delta, mut growth) = (0., 0., 0.);
    for (&a, &b) in p.iter().zip(q) {
        let w = (a as f64).exp();
        let d = b as f64 - a as f64;
        z += w;
        delta += w * d;
        growth += w * d.exp_m1();
    }
    let v = if growth / z < -0.99 {
        let sum = q.iter().map(|&x| (x as f64).exp()).sum::<f64>();
        (sum / z).ln() - delta / z
    } else {
        (growth / z).ln_1p() - delta / z
    };
    assert!(v.is_finite() && v >= -1e-10);
    v.max(0.)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = env::args().skip(1).collect();
    if a.len() < 3 {
        return Err("herbert-muse-kl MODEL input.json[,other.json] base [VARIANTS...]".into());
    }
    let modes = &a[2..];
    if modes[0] != "base" {
        return Err("first variant must be base".into());
    }
    if let Some(dir) = env::var_os("MUSE_WEIGHT_REFERENCE") {
        return weights::run(&a, Path::new(&dir));
    }
    let cp = Checkpoint::open(Path::new(&a[0]))?;
    if cp.packed_layers() != 0 {
        return Err("requires BF16 weights".into());
    }
    let gpu = Gpu::open(None, Some(32))?;
    let mut engine = Decoder::new(&gpu, &cp, 264)?;
    for mode in modes {
        engine.set_prefill(mode)?;
    }
    // Optional paired timing phase. The quality probe and all reductions
    // over the vocabulary for KL remain outside the timing intervals.
    if let Ok(names) = env::var("MUSE_KL_PERF") {
        let timing = names.split(',').collect::<Vec<_>>();
        if timing[0] != "base" || timing.iter().any(|name| !modes.iter().any(|m| m == name)) {
            return Err("timing modes must start with base and be a subset of KL modes".into());
        }
        let file = a[1].split(',').next().unwrap();
        let input: Input = serde_json::from_reader(File::open(file)?)?;
        if input.ids.len() != 256 {
            return Err("timing requires 256 input tokens".into());
        }
        let mut reference: Vec<Vec<f32>> = Vec::new();
        let mut continuation = Vec::new();
        for round in 0..3 {
            for idx in 0..timing.len() {
                let mode = timing[(idx + round) % timing.len()];
                engine.set_prefill(mode)?;
                let mut rows = Vec::with_capacity(9);
                let start = Instant::now();
                rows.push(engine.forward(&input.ids, &[])?);
                let prefill_s = start.elapsed().as_secs_f64();
                let start = Instant::now();
                for step in 0..8 {
                    let id = top(&rows[step]) as u32;
                    if continuation.len() == step {
                        continuation.push(id);
                    }
                    rows.push(engine.forward(&[continuation[step]], &[])?);
                }
                let decode_s = start.elapsed().as_secs_f64();
                let expected = if reference.is_empty() {
                    &rows
                } else {
                    &reference
                };
                let scores = expected
                    .iter()
                    .zip(&rows)
                    .map(|(p, q)| kl(p, q))
                    .collect::<Vec<_>>();
                let different = expected
                    .iter()
                    .zip(&rows)
                    .filter(|(p, q)| top(p) != top(q))
                    .count();
                println!(
                    "{}",
                    json!({"input":file,"variant":mode,"tokens":256,"round":round,"steps":8,
                        "prefill_s":prefill_s,"prefill_tps":256./prefill_s,"decode_s":decode_s,
                        "decode_tps":8./decode_s,"top1_mismatch":different,"kl_nats":scores})
                );
                if reference.is_empty() {
                    reference = rows
                }
            }
        }
    }
    if let Ok(names) = env::var("MUSE_KL_PROFILE") {
        let input: Input = serde_json::from_reader(File::open(a[1].split(',').next().unwrap())?)?;
        engine.set_timings(true);
        for mode in names.split(',') {
            eprintln!("MUSE_MODE {mode}");
            engine.set_prefill(mode)?;
            let _ = engine.forward(&input.ids, &[])?;
        }
        engine.set_timings(false);
    }
    for file in a[1].split(',') {
        let input: Input = serde_json::from_reader(File::open(file)?)?;
        let n = input.ids.len();
        if !(1..=256).contains(&n) {
            return Err("KL input must fit one block".into());
        }
        let mut reference = Vec::new();
        for mode in modes {
            engine.set_prefill(mode)?;
            let start = Instant::now();
            let last = engine.forward(&input.ids, &[])?;
            let prefill_s = start.elapsed().as_secs_f64();
            let mut rows = engine.block_scores()?;
            assert_eq!(rows.len(), n * VOCAB as usize);
            let final_row = &mut rows[(n - 1) * VOCAB as usize..];
            let probe_error = final_row
                .iter()
                .zip(&last)
                .map(|(x, y)| (x - y).abs())
                .fold(0., f32::max);
            assert!(probe_error < 0.01, "head check failed {probe_error}");
            final_row.copy_from_slice(&last);
            let expected = if reference.is_empty() {
                &rows
            } else {
                &reference
            };
            let mut different = 0;
            let mut scores = Vec::new();
            for (p, q) in expected
                .chunks_exact(VOCAB as usize)
                .zip(rows.chunks_exact(VOCAB as usize))
            {
                different += usize::from(top(p) != top(q));
                scores.push(kl(p, q));
            }
            println!(
                "{}",
                json!({"input":file,"variant":mode,"tokens":n,"prefill_s":prefill_s,
                "prefill_tps":n as f64/prefill_s,"probe_error":probe_error,"top1_mismatch":different,
                "kl_mean":scores.iter().sum::<f64>()/n as f64,"kl_nats":scores})
            );
            if reference.is_empty() {
                reference = rows
            }
        }
    }
    Ok(())
}

#[test]
fn categorical_kl() {
    let p = [0., 0.];
    let q = [3f32.ln(), 0.];
    assert_eq!(kl(&q, &q), 0.);
    assert!(kl(&p, &[3., 3.]) < 1e-12);
    assert!((kl(&p, &q) - 0.5 * (4f64 / 3.).ln()).abs() < 1e-7);
    assert!((kl(&q, &p) - (0.75 * 1.5f64.ln() + 0.25 * 0.5f64.ln())).abs() < 1e-7);
    assert!(kl(&[20., 20.], &[-20., -20.]) < 1e-12);
    assert!((kl(&p, &[0.0001, 0.]) - 1.25e-9).abs() < 1e-15);
}
