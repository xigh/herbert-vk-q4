//! An untimed warmup, a matched timestamp run and independent prefill wall times.
use herbert_vk::model::muse::Checkpoint;
use herbert_vk::vk::{context::Gpu, muse::Decoder};
use serde_json::json;
use std::{env, fs, path::Path, time::Instant};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cp = Checkpoint::open(Path::new("hybrid-run/Muse-H48"))?;
    assert_eq!(cp.hybrid_counts(), Some((37, 379)));
    let gpu = Gpu::open(None, Some(32))?;
    let input: serde_json::Value = serde_json::from_slice(&fs::read("input256.json")?)?;
    let ids: Vec<u32> = serde_json::from_value(input["ids"].clone())?;
    assert_eq!(ids.len(), 256);
    let mut engine = Decoder::new(&gpu, &cp, 264)?;
    let modes = env::args().skip(1).collect::<Vec<_>>();
    let rounds = env::var("H48_REPEATS").map_or(Ok(3usize), |s| s.parse())?;
    if rounds == 0 || modes.is_empty() {
        return Err("positive rounds and a profile name required".into());
    }
    for name in &modes {
        engine.set_prefill(name)?;
        let gold = engine.forward(&ids, &[])?;
        for round in 0..=rounds {
            engine.reset();
            engine.set_kernel_timings(round == 0);
            let start = Instant::now();
            let out = engine.forward(&ids, &[])?;
            let ms = 1000. * start.elapsed().as_secs_f64();
            assert_eq!(out, gold);
            println!(
                "{}",
                json!({"mode":name,"profiled":round==0,"round":round,"ms":ms,"tps":256000./ms})
            );
        }
        if env::var_os("H48_CONTINUATION").is_some() {
            let forced: Vec<u32> = serde_json::from_slice(&fs::read("reference/forced.json")?)?;
            let next = engine.forward(&forced, &[])?;
            engine.reset();
            let block = engine.forward(&[ids.as_slice(), &forced].concat(), &[])?;
            assert_eq!(next, block);
            eprintln!("CONTINUATION {name} 256+{} identical", forced.len());
        }
    }
    Ok(())
}
