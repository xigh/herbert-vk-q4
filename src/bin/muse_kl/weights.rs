//! Cross-storage comparisons against a single BF16 reference. Write the
//! original scores once so two full models never have to fit in GPU memory.
use super::{kl, top, Input};
use herbert_vk::model::muse::{Checkpoint, VOCAB};
use herbert_vk::vk::{
    context::Gpu,
    muse::{encode, Decoder, Frame},
};
use serde_json::json;
use std::{
    env,
    fs::{self, File},
    io::{Read, Write},
    path::Path,
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const MODES: [&str; 4] = [
    "stage256f+quadpair+batch+wide+stream",
    "stage256n+quadpair+batch+wide+stream",
    "stage256f+quadpair+batch+wide+lds",
    "stage256n+quadpair+batch+wide+lds",
];

fn floats(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(4)
        .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
        .collect()
}

// The header binds scores to the exact input ids and the expected vector length.
fn reference(path: &Path, write: bool, ids: &[u32], v: &[f32]) -> Result<Vec<f32>> {
    let header = serde_json::to_vec(&(ids, v.len()))?;
    if write {
        let mut f = File::create_new(path)?;
        f.write_all(&header)?;
        for chunk in v.chunks(65536) {
            f.write_all(
                &chunk
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
        }
        Ok(v.to_vec())
    } else {
        let mut f = File::open(path)?;
        assert_eq!(f.metadata()?.len(), (header.len() + 4 * v.len()) as u64);
        let mut got = vec![0; header.len()];
        f.read_exact(&mut got)?;
        assert_eq!(got, header);
        let mut out = Vec::with_capacity(v.len());
        let mut buf = vec![0; 65536 * 4];
        while out.len() < v.len() {
            let size = buf.len().min((v.len() - out.len()) * 4);
            f.read_exact(&mut buf[..size])?;
            out.extend(floats(&buf[..size]));
        }
        Ok(out)
    }
}

fn compare(kind: &str, input: &str, mode: &str, p: &[f32], q: &[f32], probe_error: f32) {
    let width = VOCAB as usize;
    assert!(p.len() == q.len() && p.len() % width == 0 && !p.is_empty());
    let mut scores = Vec::new();
    let mut changes = Vec::new();
    for (i, (a, b)) in p.chunks_exact(width).zip(q.chunks_exact(width)).enumerate() {
        scores.push(kl(a, b));
        if top(a) != top(b) {
            changes.push((i, top(a), top(b)));
        }
    }
    println!(
        "{}",
        json!({"kind":kind,"input":input,"mode":mode,"kl_nats":scores,
        "changes":changes,"probe_error":probe_error})
    );
}

pub(super) fn run(args: &[String], dir: &Path) -> Result<()> {
    let store = env::var("MUSE_WEIGHTS")?;
    let write = store == "bf16" && env::var_os("MUSE_SAVE_REFERENCE").is_some();
    if write {
        fs::create_dir(dir)?;
    }
    let cp = Checkpoint::open(Path::new(&args[0]))?;
    let hybrid = cp.hybrid_counts();
    if let Some((q4, q8)) = hybrid {
        if write || q4 + q8 != 416 {
            return Err("invalid affine reference run".into());
        }
        println!("{}", json!({"kind":"affine","q4":q4,"q8":q8}));
    } else {
        assert_eq!(cp.packed_layers(), 0);
    }
    let gpu = Gpu::open(None, Some(32))?;
    let mut frames = Vec::new();
    // Fixed 6x4 samples produced by validate.py, NumPy v1 LE float32.
    for (name, count) in [("image", 1), ("video", 2)] {
        let raw = fs::read(format!("{name}.npy"))?;
        assert_eq!(&raw[..8], b"\x93NUMPY\x01\x00");
        let offset = 10 + u16::from_le_bytes([raw[8], raw[9]]) as usize;
        let header = std::str::from_utf8(&raw[10..offset])?;
        assert!(
            header.contains("'<f4'")
                && header.contains("False")
                && header.contains(&format!("({}, 1176)", 24 * count))
        );
        assert_eq!(raw.len() - offset, count * 24 * 1176 * 4);
        for bytes in raw[offset..].chunks_exact(24 * 1176 * 4) {
            frames.push(Frame {
                width: 6,
                height: 4,
                patches: floats(bytes),
            });
        }
    }
    let ids = fs::read_to_string("both.ids")?
        .trim()
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<Vec<u32>, _>>()?;
    let features = encode(&gpu, &cp, &frames)?;
    let vision = reference(&dir.join("vision"), write, &ids, &features)?;
    for (name, start, end) in [("image", 0, 39936), ("video", 39936, 119808)] {
        let errors = features[start..end]
            .iter()
            .zip(&vision[start..end])
            .map(|(x, y)| (x - y).abs() as f64)
            .collect::<Vec<_>>();
        assert!(errors.iter().all(|v| v.is_finite()));
        println!(
            "{}",
            json!({"kind":"vision","input":name,"weights":store,"n":errors.len(),
            "rmse":(errors.iter().map(|x|x*x).sum::<f64>()/errors.len() as f64).sqrt(),
            "max":errors.into_iter().fold(0.,f64::max)})
        );
    }
    let start = Instant::now();
    let mut engine = Decoder::new(&gpu, &cp, 264)?;
    println!(
        "{}",
        json!({"kind":"loader","weights":store,"seconds":start.elapsed().as_secs_f64()})
    );
    let inputs = args[1]
        .split(',')
        .map(|file| -> Result<_> {
            let input: Input = serde_json::from_reader(File::open(file)?)?;
            assert!((1..=256).contains(&input.ids.len()));
            Ok((file, input.ids))
        })
        .collect::<Result<Vec<_>>>()?;
    let prompt = &inputs[0].1;
    assert_eq!(prompt.len(), 256);
    let mut forced = Vec::new();
    // Reference decode is conditioned on the same tokens in every run.
    if write {
        engine.set_prefill("base")?;
        let mut last = engine.forward(prompt, &[])?;
        for _ in 0..8 {
            let next = top(&last) as u32;
            forced.push(next);
            last = engine.forward(&[next], &[])?;
        }
        serde_json::to_writer(File::create_new(dir.join("forced.json"))?, &forced)?;
    } else {
        forced = serde_json::from_reader(File::open(dir.join("forced.json"))?)?;
    }
    assert_eq!(forced.len(), 8);
    println!("{}", json!({"kind":"tokens","ids":forced}));
    if hybrid.is_some() {
        return evaluate_hybrid(&mut engine, dir, &inputs, &forced, &ids, &features);
    }
    if env::var_os("MUSE_TUNE").is_some() {
        assert!(!write && store == "fp16");
        return tuning::run(&mut engine, dir, &inputs, &forced, &ids, &features);
    }
    let mut warm = Vec::new();
    for (i, mode) in MODES.iter().enumerate() {
        engine.set_prefill(mode)?;
        let logits = engine.forward(prompt, &[])?;
        if i >= 2 {
            assert_eq!(logits, warm[i - 2]);
        }
        warm.push(logits);
    }
    let mut continuation = [Vec::new(), Vec::new()];
    for round in 0..8 {
        for offset in 0..4 {
            let index = (round + offset) % 4;
            let mode = MODES[index];
            for detail in [false, true] {
                if detail && round >= 3 {
                    continue;
                }
                engine.set_prefill(mode)?;
                engine.set_kernel_timings(detail);
                if detail {
                    eprintln!("MUSE_PASS {}", json!({"mode":mode,"round":round}));
                }
                let start = Instant::now();
                let got = engine.forward(prompt, &[])?;
                let mut times = vec![start.elapsed().as_secs_f64() * 1000.];
                assert_eq!(got, warm[index]);
                if round >= 6 {
                    for (step, token) in forced.iter().enumerate() {
                        let start = Instant::now();
                        let next = engine.forward(std::slice::from_ref(token), &[])?;
                        times.push(start.elapsed().as_secs_f64() * 1000.);
                        let check = &mut continuation[index % 2];
                        if check.len() == step {
                            check.push(next);
                        } else {
                            assert_eq!(next, check[step]);
                        }
                    }
                }
                if !detail {
                    println!(
                        "{}",
                        json!({"kind":"timing","mode":mode,"round":round,"steps":times.len()-1,"unprobed_ms":times,"logits_match":true})
                    );
                }
            }
        }
    }
    engine.set_kernel_timings(false);
    for mode in ["base", MODES[2], MODES[3]] {
        engine.set_prefill(mode)?;
        let logits = engine.forward(&ids, &features)?;
        let p = reference(&dir.join("mixed"), write && mode == "base", &ids, &logits)?;
        compare("mixed", "both.ids", mode, &p, &logits, 0.);
    }
    for (i, (file, tokens)) in inputs.iter().enumerate() {
        for (j, mode) in ["base", MODES[2], MODES[3]].into_iter().enumerate() {
            engine.set_prefill(mode)?;
            let last = engine.forward(tokens, &[])?;
            let mut rows = engine.block_scores()?;
            assert_eq!(rows.len(), tokens.len() * VOCAB as usize);
            let final_row = rows.last_chunk_mut::<{ VOCAB as usize }>().unwrap();
            let error = final_row
                .iter()
                .zip(&last)
                .map(|(x, y)| (x - y).abs())
                .fold(0., f32::max);
            assert!(error < 0.01);
            final_row.copy_from_slice(&last);
            let p = reference(
                &dir.join(format!("prompt{i}")),
                write && j == 0,
                tokens,
                &rows,
            )?;
            compare("quality", file, mode, &p, &rows, error);
            if i == 0 {
                let mut decode = Vec::new();
                if j == 0 {
                    for token in &forced {
                        decode.extend(engine.forward(std::slice::from_ref(token), &[])?);
                    }
                } else {
                    assert_eq!(last, warm[j + 1]);
                    decode = continuation[j - 1].concat();
                }
                let key = [tokens.as_slice(), forced.as_slice()].concat();
                let expected = reference(&dir.join("decode"), write && j == 0, &key, &decode)?;
                compare("decode", file, mode, &expected, &decode, 0.);
            }
        }
    }
    gpu.check()?;
    Ok(())
}

#[path = "tuning.rs"]
mod tuning;

fn evaluate_hybrid(
    engine: &mut Decoder,
    dir: &Path,
    inputs: &[(&str, Vec<u32>)],
    forced: &[u32],
    mixed: &[u32],
    features: &[f32],
) -> Result<()> {
    let selected = env::var("MUSE_PREFILL").unwrap_or_else(|_| "base".into());
    let mode = if selected == "base" {
        "affine32"
    } else {
        selected.as_str()
    };
    engine.set_prefill(&selected)?;
    let prompt = &inputs[0].1;
    let warm = engine.forward(prompt, &[])?;
    let mut previous = Vec::new();
    for round in 0..3 {
        engine.reset();
        let start = Instant::now();
        let last = engine.forward(prompt, &[])?;
        let prefill_ms = start.elapsed().as_secs_f64() * 1000.;
        assert_eq!(warm, last);
        let mut decode = Vec::new();
        let mut timings = Vec::new();
        for &id in forced {
            let start = Instant::now();
            let next = engine.forward(&[id], &[])?;
            timings.push(start.elapsed().as_secs_f64() * 1000.);
            decode.extend(next);
        }
        if round == 0 {
            previous = decode;
        } else {
            assert_eq!(previous, decode);
        }
        println!(
            "{}",
            json!({"kind":"timing","round":round,"prefill_ms":prefill_ms,"decode_ms":timings})
        );
    }
    let ids = [prompt.as_slice(), forced].concat();
    let gold = reference(&dir.join("decode"), false, &ids, &previous)?;
    compare("decode", inputs[0].0, mode, &gold, &previous, 0.);
    engine.reset();
    let logits = engine.forward(mixed, features)?;
    let gold = reference(&dir.join("mixed"), false, mixed, &logits)?;
    compare("mixed", "both.ids", mode, &gold, &logits, 0.);
    for (i, (file, ids)) in inputs.iter().enumerate() {
        engine.reset();
        let last = engine.forward(ids, &[])?;
        let mut rows = engine.block_scores()?;
        let probe = rows.last_chunk_mut::<{ VOCAB as usize }>().unwrap();
        let err = probe
            .iter()
            .zip(&last)
            .map(|(x, y)| (x - y).abs())
            .fold(0., f32::max);
        assert!(err < 0.01);
        probe.copy_from_slice(&last);
        let gold = reference(&dir.join(format!("prompt{i}")), false, ids, &rows)?;
        compare("quality", file, mode, &gold, &rows, err);
    }
    Ok(())
}
