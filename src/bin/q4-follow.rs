//! Greedy MTP parity and forced-history offline K/V precision trials.
use herbert_vk::vk::engine::{Engine, Options};
use serde_json::json;
use std::{collections::HashMap, env, fs, path::PathBuf, time::Instant};
type Outcome<T> = Result<T, Box<dyn std::error::Error>>;
fn pause(label: &str) -> Outcome<()> {
    let status = std::process::Command::new("python3")
        .args(["-B", "tools/cool.py", label, &env::var("THERMAL")?])
        .status()?;
    assert!(status.success());
    Ok(())
}
fn main() -> Outcome<()> {
    let root = PathBuf::from(env::var("SAVE")?);
    let inputs: HashMap<String, Vec<u32>> =
        serde_json::from_slice(&fs::read(env::var("CORPUS")?)?)?;
    let o = Options {
        device: None,
        subgroup: None,
        capacity: 2048,
        dump_spv: None,
        tune: env::args().skip(1).collect(),
        profile: false,
        logits: true,
        q4_cache: None,
        gemm_cache: None,
    };
    let mut e = Engine::load(&PathBuf::from(env::var("MODEL")?), &o)?;
    let names = env::var("PROMPTS").unwrap_or_else(|_| "fr0,wiki0".to_string());
    let p = 256;
    let v = 248320;
    if env::var_os("MTP_TEST").is_some() {
        assert!(e.mtp_on());
        let d = 64;
        for (i, name) in names.split(',').enumerate() {
            let ids = &inputs[name][..p];
            let mut outputs = [Vec::new(), Vec::new()];
            let mut data = [Vec::new(), Vec::new()];
            for trial in 0..2 {
                let mode = (i + trial) % 2;
                let spec = mode == 1;
                pause(&format!("mtp-{name}-{mode}"))?;
                e.reset()?;
                e.mtp_stats_take();
                let t = Instant::now();
                let first = e.prefill(ids)?;
                let pp = t.elapsed().as_secs_f64();
                let mut pred = Vec::with_capacity(d + 1);
                pred.push(first);
                let mut rows = Vec::with_capacity(v * (d + 1));
                rows.extend_from_slice(e.logits());
                let t = Instant::now();
                let mut left = d;
                let mut capture = |next, logits: &[u16]| {
                    pred.push(next);
                    rows.extend_from_slice(logits);
                    left -= 1;
                    Ok(if left > 0 { Some(next) } else { None })
                };
                let n = if spec {
                    e.generate_mtp(first, d, &mut capture)?
                } else {
                    e.generate(first, d, &mut capture)?
                };
                let seconds = t.elapsed().as_secs_f64();
                assert_eq!((n, pred.len(), rows.len()), (d, d + 1, v * (d + 1)));
                let st = e.mtp_stats_take().unwrap_or_default();
                println!(
                    "{}",
                    json!({"input":name,"mtp":spec,"p":p,"d":d,"prefill_s":pp,"decode_s":seconds,"tg":d as f64/seconds,
                    "cycles":st.cycles,"proposed":st.proposed,"accepted":st.accepted,"rollbacks":st.rollbacks,
                    "verify_s":st.verify_s,"mtp_s":st.mtp_s,"prompt_mtp_s":st.prompt_mtp_s,"pred":pred})
                );
                outputs[mode] = pred;
                data[mode] = rows;
            }
            let prefix = outputs[0]
                .iter()
                .zip(&outputs[1])
                .take_while(|(a, b)| a == b)
                .count();
            let identical = data[0]
                .chunks_exact(v)
                .zip(data[1].chunks_exact(v))
                .filter(|(a, b)| a == b)
                .count();
            println!(
                "{}",
                json!({"input":name,"prefix":prefix,"equal_rows":identical,"n":d+1})
            );
        }
    } else {
        assert!(!e.mtp_on());
        let d = 32;
        for name in names.split(',') {
            let input = &inputs[name];
            for bits in [[16, 16], [8, 8], [8, 4], [4, 4]] {
                let [k, b] = bits;
                let tag = format!("k{k}v{b}");
                pause(&format!("{tag}-{name}"))?;
                e.reset()?;
                let mut pred = vec![e.prefill(&input[..p])?];
                let mut rows = Vec::with_capacity(v * (d + 1));
                rows.extend_from_slice(e.logits());
                let [keys, values] = e.trial_kv(0, bits)?;
                if name == "fr0" {
                    fs::write(root.join(format!("{tag}.key.bin")), &keys)?;
                    fs::write(root.join(format!("{tag}.value.bin")), &values)?;
                }
                for j in 0..d {
                    let start = e.pos();
                    assert_eq!(start, p + j);
                    let n = e.generate(input[p + j], 1, &mut |next, logits| {
                        pred.push(next);
                        rows.extend_from_slice(logits);
                        Ok(None)
                    })?;
                    assert_eq!(n, 1);
                    if j + 1 < d {
                        e.trial_kv(start, bits)?;
                    }
                }
                assert_eq!(rows.len(), (d + 1) * v);
                let bytes: Vec<u8> = rows.iter().flat_map(|x| x.to_le_bytes()).collect();
                fs::write(root.join(format!("{tag}-{name}-256-32-0.f16")), bytes)?;
                println!(
                    "{}",
                    json!({"input":name,"key":k,"value":b,"key_bytes":keys.len(),"value_bytes":values.len(),"pred":pred})
                );
            }
        }
    }
    Ok(())
}
