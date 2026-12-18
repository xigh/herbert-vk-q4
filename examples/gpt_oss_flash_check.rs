//! Isolated 256-position attention check, with no model or generation.
//! cargo run --release --example gpt_oss_flash_check -- nvidia [DIR]
//! Optional DIR supplies q.f32 [256,64,64], k.f32 and v.f32 [256,8,64],
//! sinks.f32 [64], little endian, after RoPE. Both masks use the same inputs.
//! Without DIR, analytic mask probes and deterministic random heads coexist.
use std::path::Path;

use half::f16;
use herbert_vk::vk::{
    context::Gpu,
    gpt_oss::attention_subgroup,
    gpt_oss_flash,
    memory::{Arena, Place},
    pipeline::{Pipeline, Range},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const T: usize = 256;
const H: usize = 64;
const KV: usize = 8;
const D: usize = 64;
const Q_LEN: usize = T * H * D;
const KV_LEN: usize = T * KV * D;
const MARKS: [usize; 16] = [
    0, 1, 15, 16, 31, 32, 63, 64, 126, 127, 128, 129, 239, 240, 254, 255,
];

struct Inputs {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    sinks: Vec<f32>,
}

fn floats(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes
        .chunks_exact(4)
        .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
}

impl Inputs {
    fn read(path: &Path) -> Result<Self> {
        let load = |name: &str, len: usize| -> Result<Vec<f32>> {
            let bytes = std::fs::read(path.join(name))?;
            if bytes.len() != len * 4 || !floats(&bytes).all(f32::is_finite) {
                return Err(format!("expected {len} finite F32 values in {name}").into());
            }
            Ok(floats(&bytes).collect())
        };
        Ok(Self {
            q: load("q.f32", Q_LEN)?,
            k: load("k.f32", KV_LEN)?,
            v: load("v.f32", KV_LEN)?,
            sinks: load("sinks.f32", H)?,
        })
    }

    fn fixture() -> Self {
        let mut seed = 0x9123_7654u32;
        let mut random = |len| {
            (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed as i32 >> 16) as f32 / 16384.
                })
                .collect::<Vec<_>>()
        };
        let mut q = random(Q_LEN);
        let mut k = random(KV_LEN);
        let mut v = random(KV_LEN);
        let mut sinks = random(H);
        sinks[..8].copy_from_slice(&[0., -8., 8., -3., 3., 12., -12., 1.]);
        sinks[8..16].fill(0.);
        for t in 0..T {
            // Heads 0..7 have exactly zero logits, different sinks and one
            // impulse per marker channel. Channel zero records total mass.
            let row = t * KV * D;
            k[row..row + D].fill(0.);
            v[row] = 1.;
            for (j, &mark) in MARKS.iter().enumerate() {
                v[row + 1 + j] = u8::from(t == mark) as f32;
            }
            // Heads 8..15 select a single key with score 128. If that key
            // is masked out the remaining keys tie with the zero sink.
            k[row + D..row + 2 * D].fill(0.);
            if let Some(j) = MARKS.iter().position(|&mark| mark == t) {
                k[row + D + j] = 32.;
            }
            for h in 8..16 {
                let i = (t * H + h) * D;
                q[i..i + D].fill(0.);
                q[i + (t + h) % MARKS.len()] = 32.;
            }
        }
        Self { q, k, v, sinks }
    }

    fn rounded(&self) -> Self {
        let round = |xs: &[f32]| xs.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
        Self {
            q: round(&self.q),
            k: round(&self.k),
            v: round(&self.v),
            sinks: self.sinks.clone(),
        }
    }
}

/// Two-pass, scalar F64 softmax. The sink has no value vector. Return a
/// second answer with each normalized probability rounded to FP16 on demand.
/// This deliberately does not attempt to emulate the GPU's MMA reductions.
fn reference(a: &Inputs, sliding: bool, round_probs: bool) -> (Vec<f64>, Vec<f64>) {
    let mut full = vec![0.; Q_LEN];
    let mut rounded = if round_probs {
        vec![0.; Q_LEN]
    } else {
        Vec::new()
    };
    for t in 0..T {
        let start = if sliding {
            (t + 1).saturating_sub(128)
        } else {
            0
        };
        for head in 0..H {
            let dst = (t * H + head) * D;
            let query = &a.q[dst..dst + D];
            let kv = head / (H / KV);
            let sink = a.sinks[head] as f64;
            let mut max = sink;
            let mut scores = [0.; T];
            for j in start..=t {
                let from = (j * KV + kv) * D;
                let key = &a.k[from..from + D];
                let dot: f64 = query
                    .iter()
                    .zip(key)
                    .map(|(&x, &y)| x as f64 * y as f64)
                    .sum();
                scores[j] = dot / (D as f64).sqrt();
                max = max.max(scores[j]);
            }
            let mut denom = (sink - max).exp();
            for s in &mut scores[start..=t] {
                *s = (*s - max).exp();
                denom += *s;
            }
            let mut row = [0.; D];
            let mut low = [0.; D];
            for j in start..=t {
                let p = scores[j] / denom;
                let from = (j * KV + kv) * D;
                let value = &a.v[from..from + D];
                for d in 0..D {
                    row[d] += p * value[d] as f64;
                }
                if round_probs {
                    let p16 = f16::from_f32(p as f32).to_f64();
                    for d in 0..D {
                        low[d] += p16 * value[d] as f64;
                    }
                }
            }
            full[dst..dst + D].copy_from_slice(&row);
            if round_probs {
                rounded[dst..dst + D].copy_from_slice(&low);
            }
        }
    }
    (full, rounded)
}

fn run(gpu: &Gpu, arena: &mut Arena, a: &Inputs, sliding: bool) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut upload = |x: &[f32]| {
        let bytes: Vec<_> = x.iter().flat_map(|x| x.to_le_bytes()).collect();
        arena.alloc_with(gpu, &bytes, Place::Device)
    };
    let q = upload(&a.q)?;
    let k = upload(&a.k)?;
    let v = upload(&a.v)?;
    let sinks = upload(&a.sinks)?;
    // Poison outputs so a missing store cannot pass on fresh VRAM.
    let poison = vec![f32::NAN; Q_LEN];
    let standard = upload(&poison)?;
    let flash = upload(&poison)?;
    let packed_len = (Q_LEN + 2 * KV_LEN) * 2;
    let packed = arena.alloc_with(gpu, &vec![0xff; packed_len], Place::Device)?;
    let state = [0_u32, T as u32]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    let state = arena.alloc_with(gpu, &state, Place::Device)?;
    let subgroup = Pipeline::new(gpu, &attention_subgroup(sliding, 32))?;
    let pack = Pipeline::new(gpu, &gpt_oss_flash::pack())?;
    let tiled = Pipeline::new(gpu, &gpt_oss_flash::attention(sliding))?;
    let result = gpu.run_once(|cb| {
        gpu.barrier(cb);
        subgroup.dispatch(
            gpu,
            cb,
            &[q, k, v, sinks, standard, state].map(Range::whole),
            (T * H) as u32,
        );
        pack.dispatch(
            gpu,
            cb,
            &[q, k, v, packed].map(Range::whole),
            (Q_LEN / 128) as u32,
        );
        tiled.dispatch(
            gpu,
            cb,
            &[packed, sinks, flash].map(Range::whole),
            (T * H / 16) as u32,
        );
        gpu.barrier_to_host(cb);
    });
    for pipeline in [&subgroup, &pack, &tiled] {
        pipeline.destroy(gpu);
    }
    result?;
    let raw = arena.download_staged(gpu, packed, 0, packed_len)?;
    for (i, (&x, b)) in
        a.q.iter()
            .chain(&a.k)
            .chain(&a.v)
            .zip(raw.chunks_exact(2))
            .enumerate()
    {
        let got = u16::from_le_bytes(b.try_into().unwrap());
        let want = f16::from_f32(x).to_bits();
        if got != want {
            return Err(
                format!("incorrect QKV pack at {i}, GPU={got:#06x} CPU={want:#06x}").into(),
            );
        }
    }
    let mut read = |buf| -> Result<Vec<f64>> {
        let bytes = arena.download_staged(gpu, buf, 0, Q_LEN * 4)?;
        Ok(floats(&bytes).map(f64::from).collect())
    };
    Ok((read(standard)?, read(flash)?))
}

fn compare(label: &str, actual: &[f64], expected: &[f64]) -> Result<(f64, f64)> {
    let mut err = 0.;
    let mut energy = 0.;
    let mut worst = 0.;
    let mut idx = 0;
    let mut large = 0;
    for (i, (&x, &y)) in actual.iter().zip(expected).enumerate() {
        let delta = (x - y).abs();
        if !delta.is_finite() {
            return Err(format!("{label} nonfinite at {i}").into());
        }
        energy += y * y;
        err += delta * delta;
        large += usize::from(delta > 1e-3);
        if delta > worst {
            worst = delta;
            idx = i;
        }
    }
    let rel = (err / energy.max(f64::MIN_POSITIVE)).sqrt();
    println!("{label} relative_l2={rel:.8e} max_abs={worst:.8e} count_gt_1e-3={large} worst_token={} head={} channel={}", idx / (H * D), idx / D % H, idx % D);
    Ok((rel, worst))
}

/// Closed-form test independent of the softmax reference. At t=128, key
/// zero must disappear from the sliding window and remain in global attention.
fn probes(sliding: bool, standard: &[f64], flash: &[f64]) -> Result<()> {
    let mut worst: f64 = 0.;
    for t in 0..T {
        let n = (t + 1).min(if sliding { 128 } else { T });
        let p = 1. / (n + 1) as f64;
        for ch in 0..=MARKS.len() {
            let count = if ch == 0 {
                n
            } else {
                usize::from((t + 1 - n..=t).contains(&MARKS[ch - 1]))
            } as f64;
            let at = t * H * D + ch;
            let error = (standard[at] - count * p)
                .abs()
                .max((flash[at] - count * f16::from_f32(p as f32).to_f64()).abs());
            worst = worst.max(error);
            if !error.is_finite() || error > 1e-5 {
                return Err(format!(
                    "mask/sink probe failed token={t} channel={ch} delta={error:.8e}"
                )
                .into());
            }
        }
    }
    println!(
        "mask_sink_probes={} max_abs={worst:.8e}",
        T * (MARKS.len() + 1)
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(1..=2).contains(&args.len()) {
        return Err("usage: gpt_oss_flash_check DEVICE [DIR]".into());
    }
    let a = match args.get(1) {
        Some(path) => Inputs::read(Path::new(path))?,
        None => Inputs::fixture(),
    };
    let half = a.rounded();
    let gpu = Gpu::open(Some(&args[0]), None)?;
    let limits = gpu.props.limits;
    if gpu.subgroup != 32
        || !gpu.memory_model
        || !gpu.float16
        || !gpu.coopmat_half_tiles.contains(&(16, 16, 16))
        || limits.max_compute_shared_memory_size < 24576
        || limits.max_compute_work_group_invocations < 256
    {
        return Err(
            "expected SG32, F16 MMA, vulkanMemoryModel, 256 threads and 24 KiB shared".into(),
        );
    }
    let mut failed = false;
    for sliding in [true, false] {
        println!(
            "mask={} outputs={Q_LEN}",
            if sliding { "sliding" } else { "global" }
        );
        let mut arena = Arena::new(&gpu)?;
        let result = run(&gpu, &mut arena, &a, sliding);
        arena.destroy(&gpu);
        let (standard, flash) = result?;
        println!("packed_qkv_exact={}", Q_LEN + 2 * KV_LEN);
        let (full, _) = reference(&a, sliding, false);
        let (qkv, probs) = reference(&half, sliding, true);
        let (base_err, _) = compare("subgroup_vs_f64", &standard, &full)?;
        compare("flash_vs_subgroup", &flash, &standard)?;
        compare("flash_vs_f64", &flash, &full)?;
        compare("cpu_qkv16_vs_f64", &qkv, &full)?;
        compare("cpu_prob16_vs_qkv16", &probs, &qkv)?;
        let (mma_err, peak) = compare("flash_vs_cpu_qkv16_prob16", &flash, &probs)?;
        if args.len() == 1 {
            if let Err(e) = probes(sliding, &standard, &flash) {
                eprintln!("{e}");
                failed = true;
            }
        }
        // FP32 MMA/reductions and exp can flip a probability near a half
        // rounding boundary. Report their residual separately from FP16 loss.
        failed |= base_err > 2e-5 || mma_err > 2e-4 || (args.len() == 1 && peak > 0.006);
    }
    if failed {
        return Err("attention accuracy check failed".into());
    }
    Ok(())
}
