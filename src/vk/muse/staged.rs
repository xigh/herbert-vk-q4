//! Projection experiments on real weights. PEAK deliberately reuses operands
//! and provides only a compute microbenchmark, never a model throughput.
use super::*;

use super::prefill::reorder;

#[test]
#[ignore = "Vulkan hardware and MUSE_MODEL required"]
fn staged_sweep() -> Result<()> {
    use std::{path::Path, time::Instant};
    let dir = std::env::var("MUSE_MODEL").expect("MUSE_MODEL");
    let cp = Checkpoint::open(Path::new(&dir))?;
    let gpu = Gpu::open(None, Some(32))?;
    let mut d = Device::new(&gpu, false)?;
    let sustained = std::env::var_os("MUSE_SUSTAINED").is_some();
    let tune = std::env::var_os("MUSE_TUNE").is_some();
    let reps = if sustained { 20 } else { 1 };
    // RM, RN, SM, SN, depth, padding
    let tests = [
        (4, 2, 2, 4, 64, 8),
        (2, 4, 4, 2, 64, 8),
        (4, 4, 2, 2, 64, 8),
        (4, 2, 2, 4, 32, 8),
        (2, 4, 4, 2, 32, 8),
        (4, 4, 2, 2, 32, 8),
        (4, 2, 2, 4, 64, 0),
        (4, 2, 2, 4, 64, 16),
        (4, 2, 2, 4, 64, 24),
        (8, 2, 1, 4, 64, 8),
        (2, 8, 4, 1, 64, 8),
        (4, 4, 4, 2, 64, 8),
        (4, 4, 2, 4, 64, 8),
        (4, 2, 4, 4, 64, 8),
        (2, 4, 4, 4, 64, 8),
        (4, 2, 2, 8, 64, 8),
        (2, 4, 2, 8, 64, 8),
        (4, 4, 4, 4, 32, 8),
        (4, 4, 1, 4, 64, 8),
        (4, 2, 1, 4, 64, 8),
        (4, 2, 4, 2, 64, 8),
        (4, 2, 2, 4, 128, 0),
        (4, 4, 2, 2, 128, 0),
        (4, 4, 4, 2, 64, 0),
        (4, 4, 4, 2, 64, 16),
        (8, 2, 2, 4, 64, 8),
        (2, 8, 8, 1, 64, 8),
        (4, 2, 4, 4, 64, 0),
        (4, 2, 4, 4, 64, 16),
        (4, 4, 2, 2, 64, 16),
        (8, 2, 2, 4, 64, 16),
        (2, 8, 8, 1, 64, 16),
    ];
    for (name, k, n) in [("up", H, FF), ("down", FF, H)] {
        let w = cp
            .tensor(&format!("{TEXT}.layers.0.mlp.{name}_proj.weight"))
            .0;
        let wf: Vec<u8> = w
            .chunks_exact(2)
            .flat_map(|x| half::f16::from_f32(bf16(x)).to_le_bytes())
            .collect();
        let data = (0..k * 256)
            .map(|p| (((p.wrapping_mul(2654435761) >> 8) % 4093) as f32 - 2046.) / 2046.)
            .collect::<Vec<_>>();
        let half_data: Vec<u8> = data
            .iter()
            .flat_map(|&f| half::f16::from_f32(f).to_le_bytes())
            .collect();
        let x = d.upload(bytes(&data))?;
        let xa = d.upload(&half_data)?;
        let native = d.upload(w)?;
        let half = d.upload(&wf)?;
        let blocked = d.upload(&wf)?;
        let y = d.scratch(256, n)?;
        let linear = Linear {
            n,
            k,
            b: None,
            w: native.into(),
            q4: false,
        };
        let cb = gpu.begin(true)?;
        linear.apply(&d, cb, 256, x, y, false);
        gpu.barrier_to_host(cb);
        d.finish(cb)?;
        let reference = floats(d.arena.download(&gpu, y, 0, y.size as usize)?);
        let norm = reference.iter().map(|r| r.powi(2) as f64).sum::<f64>();
        for mode in ["peak", "native", "half", "blocked", "blocked_bf"] {
            if tune && mode != "blocked_bf" {
                continue;
            }
            if mode == "peak" && name == "down" {
                continue;
            }
            let mut last = (0, 0);
            let mut last_k = 0;
            for (id, &(rm, rn, sm, sn, bk, pad)) in tests.iter().enumerate() {
                if tune && id < 23 && id != 11 {
                    continue;
                }
                if !tune && id >= 23 {
                    continue;
                }
                if sustained && !tune && ![0, 1, 2, 4, 11, 13, 17].contains(&id) {
                    continue;
                }
                if sustained
                    && !tune
                    && mode != "native"
                    && mode != "peak"
                    && ![0, 11].contains(&id)
                {
                    continue;
                }
                if mode == "peak" && id >= 3 {
                    continue;
                }
                if mode.starts_with("blocked") && (bk != 64 || rn * sn != 8) {
                    continue;
                }
                let (bm, bn) = (rm * sm * 16, rn * sn * 16);
                let threads = sm * sn * 32;
                if (bm + bn) * (bk + pad) * 2 > gpu.props.limits.max_compute_shared_memory_size
                    || (bk * bm) % (threads * 8) != 0
                    || (bk * bn) % (threads * 8) != 0
                {
                    continue;
                }
                if last_k != bk {
                    d.arena.upload(
                        &gpu,
                        xa,
                        0,
                        &reorder(&half_data, k as usize, 256, 256, bk as usize),
                    )?;
                    last_k = bk;
                }
                let weight = match mode {
                    "blocked" | "blocked_bf" => {
                        if last != (bn, bk) {
                            let raw = if mode == "blocked" { &wf[..] } else { w };
                            d.arena.upload(
                                &gpu,
                                blocked,
                                0,
                                &reorder(raw, k as usize, n as usize, bn as usize, bk as usize),
                            )?;
                            last = (bn, bk);
                        }
                        blocked
                    }
                    "native" => native,
                    _ => half,
                };
                let mut defs = vec![
                    format!("RM={rm}"),
                    format!("RN={rn}"),
                    format!("SM={sm}"),
                    format!("SN={sn}"),
                    format!("BK={bk}"),
                    format!("PAD={pad}"),
                ];
                if mode == "peak" {
                    defs.push("PEAK".into());
                }
                if mode.starts_with("blocked") {
                    defs.push("BLOCK_W".into());
                }
                if mode == "half" || mode == "blocked" {
                    defs.push("HALF_W".into());
                }
                let key = Box::leak(format!("staged_{name}_{mode}_{id}").into_boxed_str());
                d.compile(
                    key,
                    include_str!("staged.comp"),
                    4,
                    &defs.iter().map(String::as_str).collect::<Vec<_>>(),
                )?;
                let mut times = vec![];
                let mut clocks = vec![];
                for _ in 0..6 {
                    let cb = gpu.begin(true)?;
                    for _ in 0..reps {
                        d.run(
                            cb,
                            key,
                            &[xa.into(), weight.into(), weight.into(), y.into()],
                            (256 / bm, n / bn),
                            &[256, n, k],
                        );
                    }
                    gpu.barrier_to_host(cb);
                    let start = Instant::now();
                    d.finish(cb)?;
                    times.push(start.elapsed().as_secs_f64() / reps as f64);
                    if let Ok(path) = std::env::var("MUSE_FREQ_PATH") {
                        clocks.push(
                            std::fs::read_to_string(path)
                                .unwrap_or_default()
                                .trim()
                                .to_owned(),
                        );
                    }
                }
                if sustained {
                    println!("CLOCK {name} {mode} {id} {clocks:?}");
                }
                times[1..].sort_by(f64::total_cmp);
                let seconds = times[3];
                let got = floats(d.arena.download(&gpu, y, 0, y.size as usize)?);
                let err = (got
                    .iter()
                    .zip(&reference)
                    .map(|(x, r)| (x - r).powi(2) as f64)
                    .sum::<f64>()
                    / norm)
                    .sqrt();
                println!("STAGE {name} {mode} {id} {rm}x{rn} {bm}x{bn} k{bk} p{pad} {:.4} ms {:.4} TFLOPS rel={err:.7}",
                    seconds*1000.,512.*n as f64*k as f64/seconds/1e12);
                if mode != "peak" {
                    assert!(err < 0.002);
                }
            }
        }
    }
    Ok(())
}
