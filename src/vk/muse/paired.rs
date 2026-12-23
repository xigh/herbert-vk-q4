//! Swap only the pipelines. The same resident FP16 checkpoint, buffers
//! and inputs are reused in each arm. Reset the KV position on entry.
use super::*;
use catalogue::{MODE, SELECT};
use std::{env, fs::File, path::Path, time::Instant};

#[test]
#[ignore = "full 30B checkpoint on mini"]
fn compare_emitters() -> std::result::Result<(), Box<dyn std::error::Error>> {
    experiment(false, None)
}

#[test]
#[ignore = "private ACO driver and full resident checkpoint"]
fn compare_allocation() -> std::result::Result<(), Box<dyn std::error::Error>> {
    experiment(true, None)
}

#[test]
#[ignore = "private RADV and full resident checkpoint, Down with following norm"]
fn compare_finish() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let plans = env::var("CASES")?;
    let choices = plans.split(',').collect::<Vec<_>>();
    assert!(choices.len() > 1 && env::var_os("MUSE_DOWN_NORM").is_none());
    experiment(true, Some(&choices))
}

fn experiment(
    allocation: bool,
    finish_plans: Option<&[&str]>,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    assert_eq!(env::var("MUSE_WEIGHTS")?, "fp16");
    assert_eq!(env::var("MUSE_LAYOUT")?, "joint64");
    #[derive(serde::Deserialize)]
    struct Input {
        ids: Vec<u32>,
    }
    let mut prompts = Vec::new();
    for file in ["input256.json", "fr.json", "code.json", "mix.json"] {
        let ids = serde_json::from_reader::<_, Input>(File::open(file)?)?.ids;
        prompts.push((file, ids));
    }
    let forced: Vec<u32> = serde_json::from_reader(File::open("reference/forced.json")?)?;
    assert_eq!(forced.len(), 8);
    let cp = Checkpoint::open(Path::new(&env::var("MUSE_MODEL")?))?;
    let gpu = Gpu::open(None, Some(32))?;
    let mut decoder = Decoder::new(&gpu, &cp, 264)?;
    let mode_name = if allocation {
        format!("{MODE}+att")
    } else {
        MODE.to_string()
    };
    decoder.set_prefill(&mode_name)?;
    let mut sets = Vec::new();
    let modes: &[&str] = if let Some(choices) = finish_plans {
        choices
    } else if allocation {
        &["N0", "N2"]
    } else {
        &["glsl", "herbert", "manual"]
    };
    let count = modes.len();
    for &mode in modes {
        if allocation {
            std::fs::write(
                env::var("HERBERT_RA_FILE")?,
                mode[1..].split('_').next().unwrap(),
            )?;
            SELECT.set(Some("herbert"));
        } else {
            SELECT.set(Some(match mode {
                "manual" => "manual",
                "herbert" => "herbert",
                "glsl" => "glsl",
                _ => unreachable!(),
            }));
        }
        let mut d = Device::with_storage(&gpu, false, false, Storage::Fp16)?;
        d.enable_joint()?;
        d.select_prefill(&mode_name)?;
        if finish_plans.is_some() {
            let mut options = mode.split_once('_').unwrap().1.split('+');
            finish::select(&mut d, options.next().unwrap())?;
            if let Some(side) = options.next() {
                finish::select_side(&mut d, side)?;
                assert!(options.next().is_none());
            }
        }
        for name in decoder.d.kernels.keys() {
            assert!(d.kernels.contains_key(name), "{name}");
        }
        sets.push((mode, d.flow, std::mem::take(&mut d.kernels)));
        SELECT.set(None);
    }
    let diff = |a: &[f32], b: &[f32]| {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
    };
    for (file, ids) in &prompts {
        let mut reference = None;
        for (mode, flow, bank) in &mut sets {
            decoder.reset();
            std::mem::swap(&mut decoder.d.flow, flow);
            std::mem::swap(&mut decoder.d.kernels, bank);
            let last = decoder.forward(ids, &[])?;
            let mut rows = decoder.block_scores()?;
            assert_eq!(rows.len(), ids.len() * VOCAB as usize);
            rows.last_chunk_mut::<{ VOCAB as usize }>()
                .unwrap()
                .copy_from_slice(&last);
            if *file == "input256.json" {
                for &token in &forced {
                    rows.extend(decoder.forward(&[token], &[])?);
                }
            }
            std::mem::swap(&mut decoder.d.flow, flow);
            std::mem::swap(&mut decoder.d.kernels, bank);
            let orig = reference.get_or_insert_with(|| rows.clone());
            assert!(rows.iter().all(|v| v.is_finite()));
            let n = diff(orig, &rows);
            eprintln!("BITS {file} {mode} {} {n}", rows.len());
        }
    }
    let mut reference = None;
    // Rotate then reverse so each path occupies each rank equally often.
    for round in 0..if finish_plans.is_some() {
        4 * count
    } else if allocation {
        40
    } else {
        12
    } {
        for j in 0..sets.len() {
            let idx = if finish_plans.is_some() {
                (round
                    + if round / count % 2 == 0 {
                        j
                    } else {
                        count - 1 - j
                    })
                    % count
            } else if allocation {
                (round + j) % 2
            } else {
                (round + if round % 6 < 3 { j } else { 2 - j }) % 3
            };
            let (mode, flow, bank) = &mut sets[idx];
            decoder.reset();
            std::mem::swap(&mut decoder.d.flow, flow);
            std::mem::swap(&mut decoder.d.kernels, bank);
            let start = Instant::now();
            let last = decoder.forward(&prompts[0].1, &[])?;
            let ms = start.elapsed().as_secs_f64() * 1000.;
            std::mem::swap(&mut decoder.d.flow, flow);
            std::mem::swap(&mut decoder.d.kernels, bank);
            let n = diff(reference.get_or_insert_with(|| last.clone()), &last);
            eprintln!("PAIRED {round} {mode} {ms} {n}");
        }
    }
    if allocation {
        decoder.set_kernel_timings(true);
        for round in 0..6 {
            for j in 0..count {
                let (mode, flow, bank) = &mut sets[(round + j) % count];
                decoder.reset();
                std::mem::swap(&mut decoder.d.flow, flow);
                std::mem::swap(&mut decoder.d.kernels, bank);
                eprintln!("PROFILE {round} {mode}");
                let last = decoder.forward(&prompts[0].1, &[])?;
                assert_eq!(diff(reference.as_ref().unwrap(), &last), 0);
                std::mem::swap(&mut decoder.d.flow, flow);
                std::mem::swap(&mut decoder.d.kernels, bank);
            }
        }
    }
    Ok(gpu.check()?)
}
