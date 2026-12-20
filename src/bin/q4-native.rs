//! Qwen4 KV8/MTP benchmark. One immutable weight representation per process.
//! Identical inputs, one independent Engine per cache width, no KV transfers.
use herbert_vk::vk::engine::{with_resident_q4, Engine, Options};
use serde_json::json;
use std::{
    collections::HashMap,
    env, fs,
    path::{Path, PathBuf},
    time::Instant,
};
use tokenizers::Tokenizer;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn pause(label: &str) -> Result<()> {
    let status = std::process::Command::new("python3")
        .args(["-B", "tools/cool.py", label, &env::var("THERMAL")?])
        .status()?;
    if !status.success() {
        return Err("temperature check failed".into());
    }
    Ok(())
}
fn prompt(t: &Tokenizer, question: &str) -> Result<Vec<u32>> {
    let text=format!("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think></think>");
    let ids = t
        .encode(text.as_str(), false)
        .map_err(|e| e.to_string())?
        .get_ids()
        .to_vec();
    let rendered = t.decode(&ids, false).map_err(|e| e.to_string())?;
    if rendered != text {
        return Err(format!("chat round trip: {rendered:?}").into());
    }
    Ok(ids)
}
fn main() -> Result<()> {
    let job = env::var("JOB")?;
    let root = PathBuf::from(env::var("SAVE")?);
    let model = PathBuf::from(env::var("MODEL")?);
    let t = Tokenizer::from_file(model.join("tokenizer-compat/tokenizer.json"))
        .map_err(|e| e.to_string())?;
    let stop = t.token_to_id("<|im_end|>").ok_or("EOS missing")?;
    let mut tasks: Vec<(String, String)> = serde_json::from_slice(&fs::read("tools/code.json")?)?;
    let corpus: HashMap<String, Vec<u32>> =
        serde_json::from_slice(&fs::read(env::var("CORPUS")?)?)?;
    let repeat = env::var("REPEAT").unwrap_or("2".into()).parse::<usize>()?;
    let limit = env::var("LIMIT").unwrap_or("384".into()).parse::<usize>()?;
    let bits = env::var("BITS")?;
    let cap = env::var("CAP")?.parse::<usize>()?;
    if limit < 2 || repeat == 0 {
        return Err("invalid length or repetition count".into());
    }
    for (_, question) in &tasks {
        prompt(&t, question)?;
    }
    let opts: Vec<String> = env::args().skip(1).collect();
    let run = || -> Result<()> {
        for bit in bits.split(',') {
            let path = root.join(format!("{job}-{bit}"));
            fs::create_dir(&path)?;
            let mut tune = opts.clone();
            match bit {
                "8p" => {
                    tune.push("kv.bits=8".into());
                    tune.push("kv.pair=1".into());
                }
                "8" | "16" => tune.push(format!("kv.bits={bit}")),
                _ => return Err(format!("invalid layout {bit}").into()),
            }
            fs::write(path.join("actual.tune"), tune.join("\n") + "\n")?;
            let o = Options {
                device: None,
                subgroup: None,
                capacity: cap,
                dump_spv: if env::var_os("DUMP").is_some() {
                    Some(path.join("spv"))
                } else {
                    None
                },
                profile: false,
                logits: job == "quality" || job == "boundary" || job == "parity",
                tune,
                q4_cache: None,
                gemm_cache: None,
            };
            let t0 = Instant::now();
            let mut e = Engine::load(&model, &o)?;
            let (main, draft) = e.kv_storage_bytes();
            let (required,used,reserved) = e.kv_device_bytes();
            let expected = cap as u64 * if bit != "16" { 10880 } else { 20480 };
            assert_eq!(main, expected);
            assert_eq!(draft, if e.mtp_on() { expected / 10 } else { 0 });
            println!(
                "{}",
                json!({"event":"load","job":job,"bits":bit,"seconds":t0.elapsed().as_secs_f64(),"main":main,"draft":draft,"required":required,"used":used,"reserved":reserved,"cap":cap,"mtp":e.mtp_on()})
            );
            let ids = &corpus["fr0"];
            e.reset()?;
            let first = e.prefill(&ids[..96])?;
            if e.mtp_on() {
                e.generate_mtp(first, 8, &mut |v, _| Ok(Some(v)))?;
            } else {
                e.generate(first, 8, &mut |v, _| Ok(Some(v)))?;
            }
            let key = format!("{job}-{bit}");
            match job.as_str() {
                "plain" | "mtp" => {
                    let mtp = job == "mtp";
                    assert_eq!(mtp, e.mtp_on());
                    for rep in 0..repeat {
                        for (name, question) in &tasks {
                            let ids = prompt(&t, question)?;
                            assert!(ids.len() + limit < cap);
                            pause(&format!("{key}-{name}-{rep}"))?;
                            e.reset()?;
                            e.mtp_stats_take();
                            let begin = Instant::now();
                            let first = e.prefill(&ids)?;
                            let prefill = begin.elapsed().as_secs_f64();
                            let mut pred = Vec::with_capacity(limit);
                            pred.push(first);
                            let mut milestones = vec![];
                            let clock = Instant::now();
                            let mut capture = |next, _: &[u16]| {
                                if pred.len() % 32 == 0 {
                                    milestones.push((pred.len(), clock.elapsed().as_secs_f64()));
                                }
                                pred.push(next);
                                Ok(if next == stop || pred.len() >= limit {
                                    None
                                } else {
                                    Some(next)
                                })
                            };
                            let begin = Instant::now();
                            let n = if mtp {
                                e.generate_mtp(first, limit - 1, &mut capture)?
                            } else {
                                e.generate(first, limit - 1, &mut capture)?
                            };
                            let decode = begin.elapsed().as_secs_f64();
                            assert_eq!(pred.len(), n + 1);
                            let stats = e.mtp_stats_take().unwrap_or_default();
                            let eos = pred.last() == Some(&stop);
                            let text = t.decode(&pred, true).map_err(|e| e.to_string())?;
                            println!(
                                "{}",
                                json!({"event":"code","job":job,"bits":bit,"task":name,"repeat":rep,"p":ids.len(),"d":n,"eos":eos,
                                "prefill_s":prefill,"decode_s":decode,"tg":n as f64/decode,"total_s":prefill+decode,
                                "proposed":stats.proposed,"accepted":stats.accepted,"rollbacks":stats.rollbacks,"cycles":stats.cycles,
                                "prepare_s":stats.prompt_mtp_s,"verify_s":stats.verify_s,"draft_s":stats.mtp_s,"feed_s":stats.feed_s,
                                "pred":pred,"ids":ids,"text":text,"milestones":milestones})
                            );
                        }
                        tasks.reverse();
                    }
                }
                "quality" | "boundary" | "speed" => {
                    for test in env::var("TESTS")?.split(',') {
                        let fields: Vec<_> = test.split(':').collect();
                        let name = fields[0];
                        let ids = &corpus[name];
                        let p: usize = fields[1].parse()?;
                        let d: usize = fields[2].parse()?;
                        for rep in 0..repeat {
                            pause(&format!("{key}-{test}-{rep}"))?;
                            measured(&mut e, ids, name, p, d, rep, &path, &job, bit, o.logits)?;
                        }
                    }
                }
                "parity" => {
                    assert!(e.mtp_on());
                    for (name, question) in &tasks {
                        let ids = prompt(&t, question)?;
                        let mut witness = None;
                        for spec in [false, true] {
                            pause(&format!("{key}-{name}-{spec}"))?;
                            e.reset()?;
                            let first = e.prefill(&ids)?;
                            let mut values = e.logits().to_vec();
                            let mut capture = |next, r: &[u16]| {
                                values.extend_from_slice(r);
                                Ok(if next == stop { None } else { Some(next) })
                            };
                            let n = if spec {
                                e.generate_mtp(first, limit - 1, &mut capture)?
                            } else {
                                e.generate(first, limit - 1, &mut capture)?
                            };
                            assert_eq!(values.len(), (n + 1) * 248320);
                            if let Some(ref orig) = witness {
                                let ok = orig == &values;
                                println!(
                                    "{}",
                                    json!({"event":"parity","job":job,"bits":bit,"task":name,"rows":n+1,"equal":ok})
                                );
                                assert!(ok);
                            } else {
                                witness = Some(values);
                            }
                        }
                    }
                }
                _ => return Err("unknown job".into()),
            }
        }
        Ok(())
    };
    if env::var_os("RESIDENT").is_some() {
        with_resident_q4(run)
    } else {
        let mut f = run;
        f()
    }
}
#[allow(clippy::too_many_arguments)]
fn measured(
    e: &mut Engine,
    ids: &[u32],
    name: &str,
    p: usize,
    d: usize,
    rep: usize,
    path: &Path,
    job: &str,
    bit: &str,
    logits: bool,
) -> Result<()> {
    assert!(p > 0 && d > 0 && p + d <= ids.len());
    e.reset()?;
    let t = Instant::now();
    let first = e.prefill(&ids[..p])?;
    let pp = t.elapsed().as_secs_f64();
    let mut values = Vec::with_capacity(if logits { (d + 1) * 248320 } else { 0 });
    if logits {
        values.extend_from_slice(e.logits());
    }
    let mut pred = vec![first];
    if job == "boundary" {
        e.snapshot(0)?;
    }
    let t = Instant::now();
    let n = e.generate(ids[p], d, &mut |v, r| {
        if logits {
            values.extend_from_slice(r);
        }
        pred.push(v);
        let next = p + pred.len() - 1;
        Ok(if next < p + d { Some(ids[next]) } else { None })
    })?;
    let tg = t.elapsed().as_secs_f64();
    assert_eq!(n, d);
    let mut restored = None;
    if job == "boundary" {
        assert_eq!(e.restore(0)?, p);
        e.generate(ids[p] ^ 1, 1, &mut |_, _| Ok(None))?;
        assert_eq!(e.restore(0)?, p);
        let mut i = 0;
        let mut ok = true;
        e.generate(ids[p], d, &mut |v, r| {
            i += 1;
            ok &= pred[i] == v && r == &values[i * 248320..(i + 1) * 248320];
            Ok(if i < d { Some(ids[p + i]) } else { None })
        })?;
        restored = Some(ok && i == d);
    }
    if logits {
        assert_eq!(values.len(), (d + 1) * 248320);
        fs::write(
            path.join(format!("{name}-{p}-{d}-{rep}.f16")),
            herbert_vk::core::bf16::as_bytes(&values),
        )?;
    }
    println!(
        "{}",
        json!({"event":"forced","job":job,"bits":bit,"input":name,"repeat":rep,"p":p,"d":d,"prefill_s":pp,"decode_s":tg,"pp":p as f64/pp,"tg":d as f64/tg,"pred":pred,"restored":restored})
    );
    assert_ne!(restored, Some(false));
    Ok(())
}
