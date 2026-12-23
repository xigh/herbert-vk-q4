//! Profile a resident BF16 checkpoint. Each timed mode has a matching unprobed
//! run. Verify every output logit to catch any change from instrumentation.
use herbert_vk::model::muse::Checkpoint;
use herbert_vk::vk::{context::Gpu, muse::Decoder};
use serde::Deserialize;
use serde_json::json;
use std::{env, fs::File, path::Path, time::Instant};

#[derive(Deserialize)]
struct Input {
    ids: Vec<u32>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("herbert-muse-kernels MODEL input256.json".into());
    }
    let input: Input = serde_json::from_reader(File::open(&args[1])?)?;
    assert_eq!(input.ids.len(), 256);
    let lds = env::var_os("MUSE_PROFILE_LDS").is_some();
    let mlp = env::var_os("MUSE_PROFILE_MLP").is_some() || lds;
    let modes: &[&str] = if lds {
        &[
            "stage256f+quadpair+batch+wide+stream",
            "stage256n+quadpair+batch+wide+stream",
            "stage256f+quadpair+batch+wide+lds",
            "stage256n+quadpair+batch+wide+lds",
        ]
    } else if mlp {
        &[
            "stage256f+quadpair+batch+wide",
            "stage256n+quadpair+batch+wide",
            "stage256f+quadpair+batch+wide+stream",
            "stage256n+quadpair+batch+wide+stream",
            "stage256f+quadpair+batch+wide+early",
            "stage256n+quadpair+batch+wide+early",
        ]
    } else {
        &[
            "stage256f+quadpair+batch+wide",
            "stage256n+quadpair+batch+wide",
            "stage256f+quadpair",
            "stage256f+tile2pair+batch+wide",
        ]
    };
    let cp = Checkpoint::open(Path::new(&args[0]))?;
    let gpu = Gpu::open(None, Some(32))?;
    let mut engine = Decoder::new(&gpu, &cp, 264)?;
    let mut references = Vec::new();
    let mut ids = Vec::new();
    for (i, mode) in modes.iter().enumerate() {
        engine.set_prefill(mode)?;
        let mut logits = engine.forward(&input.ids, &[])?;
        if mlp && i >= 2 {
            let reference = if i % 2 == 0 { 0 } else { 9 };
            assert!(logits == references[reference], "MLP mismatch: {mode}");
        } else if i == 2 {
            assert!(logits == references[0], "separate Q/K/V/gate mismatch");
        }
        references.push(logits.clone());
        if i == 0 {
            for _ in 0..8 {
                let id = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32;
                ids.push(id);
                logits = engine.forward(&[id], &[])?;
                references.push(logits.clone());
            }
        }
    }
    let mut continuation_n = Vec::new();
    for round in 0..if lds {
        8
    } else if mlp {
        6
    } else {
        5
    } {
        for offset in 0..modes.len() {
            let index = (offset + round) % modes.len();
            let mode = modes[index];
            let steps = if lds {
                if round >= 6 {
                    8
                } else {
                    0
                }
            } else if index == 0 {
                8
            } else {
                0
            };
            let mut plain = Vec::new();
            for detail in [false, true] {
                if lds && detail && round >= 3 {
                    continue;
                }
                engine.set_prefill(mode)?;
                engine.set_kernel_timings(detail);
                if detail {
                    eprintln!("MUSE_PASS {}", json!({"mode":mode,"round":round}));
                }
                for step in 0..=steps {
                    let tokens = if step == 0 {
                        input.ids.as_slice()
                    } else {
                        &ids[step - 1..step]
                    };
                    let start = Instant::now();
                    let got = engine.forward(tokens, &[])?;
                    let ms = start.elapsed().as_secs_f64() * 1000.;
                    if lds && step > 0 && index % 2 == 1 {
                        // Mode n packs O differently. Save its first forced continuation.
                        if continuation_n.len() == step - 1 {
                            continuation_n.push(got.clone());
                        }
                        assert!(
                            got == continuation_n[step - 1],
                            "logit mismatch: {mode}/{step}"
                        );
                    } else {
                        let expected = if index == 0 || step > 0 {
                            step
                        } else {
                            8 + index
                        };
                        assert!(got == references[expected], "logit mismatch: {mode}/{step}");
                    }
                    if !detail {
                        plain.push(ms);
                    }
                }
            }
            println!(
                "{}",
                json!({"mode":mode,"round":round,"unprobed_ms":plain,"steps":steps,"logits_match":true})
            );
        }
    }
    Ok(())
}
