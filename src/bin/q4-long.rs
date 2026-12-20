//! Replay an identical code workload with either ordinary or speculative decoding.
use herbert_vk::vk::engine::{Engine, Options};
use serde_json::json;
use std::{
    env, fs,
    io::{self, Write},
    path::PathBuf,
    time::Instant,
};
use tokenizers::Tokenizer;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn encode(t: &Tokenizer, s: &str) -> Result<Vec<u32>> {
    Ok(t.encode(s, false)
        .map_err(|e| e.to_string())?
        .get_ids()
        .to_vec())
}
fn cases(t: &Tokenizer, cap: usize) -> Result<Vec<(String, Vec<u32>, usize)>> {
    let start="<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nArchived fixture data, unrelated to the task.\n";
    let prefix = encode(t, start)?;
    let mut pad = Vec::new();
    let mut i = 0usize;
    let mut cases = Vec::new();
    for line in fs::read_to_string(env::var("PLAN")?)?.lines() {
        let v: Vec<_> = line.split_whitespace().collect();
        if v.is_empty() {
            continue;
        }
        let [task, size, length] = v[..] else {
            return Err("invalid workload".into());
        };
        let p: usize = size.parse()?;
        let limit: usize = length.parse()?;
        if limit < 2 || p + limit > cap {
            return Err("invalid capacity".into());
        }
        let request = fs::read_to_string(format!("tools/{task}.txt"))?;
        let end = format!(
            "\nEnd of archived data.\n{}<|im_end|>\n<|im_start|>assistant\n<think></think>",
            request.trim()
        );
        let suffix = encode(t, &end)?;
        let n = p
            .checked_sub(prefix.len() + suffix.len())
            .ok_or(format!("prompt too small: {task} {p}"))?;
        while pad.len() < n {
            let mut s = String::new();
            for _ in 0..1024 {
                s.push_str(&format!(
                    "row_{i:06} = ({}, {}, {})\n",
                    i % 199,
                    i % 1031,
                    (i * 599) % 65537
                ));
                i += 1;
            }
            pad.extend(encode(t, &s)?);
        }
        let ids = [&prefix[..], &pad[..n], &suffix[..]].concat();
        assert_eq!(ids.len(), p);
        let rendered = t.decode(&ids, false).map_err(|e| e.to_string())?;
        assert!(rendered.starts_with(start) && rendered.ends_with(&end));
        cases.push((task.to_owned(), ids, limit));
    }
    if cases.is_empty() {
        return Err("empty plan".into());
    }
    Ok(cases)
}

fn main() -> Result<()> {
    let model = PathBuf::from(env::var("MODEL")?);
    let t = Tokenizer::from_file(model.join("tokenizer-compat/tokenizer.json"))
        .map_err(|e| e.to_string())?;
    let stop = t.token_to_id("<|im_end|>").ok_or("missing stop")?;
    let cap = env::var("CAP")?.parse::<usize>()?;
    let cases = cases(&t, cap)?;
    let job = env::var("JOB")?;
    if job == "check" {
        for (task, ids, limit) in cases {
            println!("{task} {} {limit}", ids.len())
        }
        return Ok(());
    }
    let mtp = job == "mtp";
    assert!(mtp || job == "plain");
    let tune: Vec<String> = env::args().skip(1).collect();
    let dir = PathBuf::from(env::var("SAVE")?);
    fs::write(dir.join("actual.tune"), tune.join("\n") + "\n")?;
    let opts = Options {
        device: None,
        subgroup: None,
        capacity: cap,
        dump_spv: None,
        profile: false,
        logits: false,
        tune,
        q4_cache: None,
        gemm_cache: None,
    };
    let now = Instant::now();
    let mut e = Engine::load(&model, &opts)?;
    assert_eq!(e.mtp_on(), mtp);
    let (main, draft) = e.kv_storage_bytes();
    let (required, used, reserved) = e.kv_device_bytes();
    assert_eq!(main, cap as u64 * 10880);
    assert_eq!(draft, if mtp { main / 10 } else { 0 });
    println!(
        "{}",
        json!({"event":"load","seconds":now.elapsed().as_secs_f64(),"cap":cap,
        "job":job,"main":main,"draft":draft,"required":required,"used":used,"reserved":reserved,"stop":stop})
    );
    io::stdout().flush()?;
    e.reset()?;
    let token = e.prefill(&cases[0].1[..96])?;
    if mtp {
        e.generate_mtp(token, 8, &mut |v, _| Ok(Some(v)))?;
    } else {
        e.generate(token, 8, &mut |v, _| Ok(Some(v)))?;
    }
    for (index, (task, ids, limit)) in cases.into_iter().enumerate() {
        let p = ids.len();
        let label = format!("{job}-{index}-{task}-{p}");
        eprintln!("pause {label}");
        let pause = std::process::Command::new("python3")
            .args(["-B", "tools/cool.py", &label])
            .arg(dir.join("cool.jsonl"))
            .status()?;
        if !pause.success() {
            return Err("thermal check failed".into());
        }
        e.reset()?;
        e.mtp_stats_take();
        let mut pred = Vec::with_capacity(limit);
        let mut stamp = Vec::with_capacity(limit);
        eprintln!("start {label}");
        let begin = Instant::now();
        let first = e.prefill(&ids)?;
        let prefill = begin.elapsed().as_secs_f64();
        pred.push(first);
        let clock = Instant::now();
        let mut capture = |v, _: &[u16]| {
            stamp.push(clock.elapsed().as_micros() as u64);
            pred.push(v);
            Ok(if v == stop || pred.len() == limit {
                None
            } else {
                Some(v)
            })
        };
        let d = if first == stop {
            0
        } else if mtp {
            e.generate_mtp(first, limit - 1, &mut capture)?
        } else {
            e.generate(first, limit - 1, &mut capture)?
        };
        let decode = clock.elapsed().as_secs_f64();
        let s = e.mtp_stats_take().unwrap_or_default();
        let active = s.accepted + s.proposed;
        assert!(active <= d && s.accepted <= s.proposed && s.cycles == s.proposed);
        assert_eq!(d + 1, pred.len());
        let eos = pred.last() == Some(&stop);
        let text = t.decode(&pred, true).map_err(|e| e.to_string())?;
        eprintln!(
            "end {label} prefill={prefill:.3} decode={decode:.3} d={d} active={active} eos={eos}"
        );
        println!(
            "{}",
            json!({"event":"code","job":job,"index":index,"task":task,"p":p,"d":d,"limit":limit,
          "prefill_s":prefill,"decode_s":decode,"total_s":prefill+decode,"eos":eos,
          "proposed":s.proposed,"accepted":s.accepted,"cycles":s.cycles,"rollbacks":s.rollbacks,
          "active":active,"ordinary":d-active,"prepare_s":s.prompt_mtp_s,"verify_s":s.verify_s,
          "draft_s":s.mtp_s,"feed_s":s.feed_s,"us":stamp,"ids":ids,"pred":pred,"text":text})
        );
        io::stdout().flush()?;
    }
    Ok(())
}
