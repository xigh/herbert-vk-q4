//! Reuse one resident BF16 checkpoint for paired, interleaved Muse runs.
use herbert_vk::model::muse::{Checkpoint, LIMIT};
use herbert_vk::vk::{context::Gpu, muse::Decoder};
use serde::Deserialize;
use serde_json::json;
use std::{env, fs::File, path::Path, time::Instant};

#[derive(Deserialize)]
struct Input {
    ids: Vec<u32>,
}

fn top(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() < 5 {
        return Err(
            "herbert-muse-bench MODEL INPUT.json ROUNDS DECODE_STEPS base [VARIANTS...]".into(),
        );
    }
    let input: Input = serde_json::from_reader(File::open(&args[1])?)?;
    let rounds: usize = args[2].parse()?;
    let steps: usize = args[3].parse()?;
    let modes = &args[4..];
    if input.ids.is_empty()
        || input.ids.len() > LIMIT as usize
        || steps == 0
        || steps > 1024
        || input.ids.len() + steps > LIMIT as usize
        || rounds == 0
        || modes[0] != "base"
    {
        return Err("invalid length, rounds, steps or missing initial base".into());
    }
    let cp = Checkpoint::open(Path::new(&args[0]))?;
    if cp.packed_layers() != 0 {
        return Err("benchmark requires the original BF16 model".into());
    }
    let gpu = Gpu::open(None, Some(32))?;
    let mut engine = Decoder::new(&gpu, &cp, (input.ids.len() + steps) as u32)?;
    for mode in modes {
        engine.set_prefill(mode)?;
    }
    let mut reference: Vec<Vec<f32>> = Vec::new();
    let mut continuation = Vec::new();
    for round in 0..rounds {
        for j in 0..modes.len() {
            let mode = &modes[(j + round) % modes.len()];
            engine.set_prefill(mode)?;
            let mut rows = Vec::with_capacity(steps + 1);
            let start = Instant::now();
            let logits = engine.forward(&input.ids, &[])?;
            let prefill_s = start.elapsed().as_secs_f64();
            rows.push(logits);
            let start = Instant::now();
            for step in 0..steps {
                let next = top(&rows[step]);
                // Every variant consumes the reference continuation even if an argmax flips.
                if continuation.len() == step {
                    continuation.push(next);
                }
                rows.push(engine.forward(&[continuation[step]], &[])?);
            }
            let decode_s = start.elapsed().as_secs_f64();
            let mut max_error = 0f64;
            let mut sum = 0.;
            let mut worst = 1f64;
            let mut mismatches = 0;
            let expected = if reference.is_empty() {
                &rows
            } else {
                &reference
            };
            for (a, b) in rows.iter().zip(expected) {
                let (mut aa, mut ab, mut bb) = (0., 0., 0.);
                for (&a, &b) in a.iter().zip(b) {
                    let (a, b) = (a as f64, b as f64);
                    let err = (a - b).abs();
                    sum += err * err;
                    max_error = max_error.max(err);
                    aa += a * a;
                    ab += a * b;
                    bb += b * b;
                }
                worst = worst.min(ab / (aa * bb).sqrt());
                mismatches += usize::from(top(a) != top(b));
            }
            let rms = (sum / (rows.len() * rows[0].len()) as f64).sqrt();
            println!(
                "{}",
                json!({"variant":mode,"round":round,"tokens":input.ids.len(),"steps":steps,
                "prefill_s":prefill_s,"decode_s":decode_s,"prefill_tps":input.ids.len() as f64/prefill_s,
                "decode_tps":steps as f64/decode_s,"max_abs":max_error,"rmse":rms,
                "min_cos":worst,"top1_mismatch":mismatches,"first":top(&rows[0])})
            );
            if reference.is_empty() {
                reference = rows;
            }
        }
    }
    Ok(())
}
