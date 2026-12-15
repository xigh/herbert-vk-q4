//! The repetition rule ([`herbert_serve::repetition`]) run over answers already written, to set its thresholds and count
//! what it would have cut: `herbert-repetition-scan TOKENIZER.json --rule N,W,S [--rule …] < texts.jsonl`.
//!
//! Each input line is `{"id": …, "text": …}`; each output line gives, per rule, the largest share of recycled tokens any
//! window reached (`best`), and where the rule stops the text (`at`, in tokens, with the `period`), or `null`.

use herbert_serve::repetition::{digit_mask, scan_with, RepetitionGuard, RepetitionWatch};
use serde_json::{json, Value};
use std::io::{BufRead, Write};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first() else {
        eprintln!("usage: herbert-repetition-scan TOKENIZER.json --rule NGRAM,WINDOW,SHARE [--rule …] < texts.jsonl");
        std::process::exit(2);
    };
    let tok = tokenizers::Tokenizer::from_file(path).unwrap_or_else(|e| {
        eprintln!("{path}: {e}");
        std::process::exit(1)
    });
    let mut rules = Vec::new();
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        match (a.as_str(), it.next()) {
            ("--rule", Some(v)) => match RepetitionGuard::parse(v) {
                Ok(Some(g)) => rules.push(g),
                Ok(None) => {}
                Err(e) => {
                    eprintln!("{e}");
                    std::process::exit(2);
                }
            },
            _ => {
                eprintln!("unknown argument {a}");
                std::process::exit(2);
            }
        }
    }
    if rules.is_empty() {
        rules.push(RepetitionGuard::default());
    }
    // FOLD_DIGITS=0: the n-grams compared as they are, without the counters folded.
    let digits: Option<std::sync::Arc<[bool]>> = (std::env::var("FOLD_DIGITS").as_deref() != Ok("0")).then(|| digit_mask(&tok).into());
    // DIGIT_CHANGES=k: every rule with this DIGITS (the fourth field of --repetition).
    if let Some(k) = std::env::var("DIGIT_CHANGES").ok().and_then(|v| v.parse().ok()) {
        rules.iter_mut().for_each(|g| g.digits = k);
    }
    // PROFILE=N: per text and rule, the share of recycled tokens every N tokens (`profile`), the stop ignored.
    let profile: usize = std::env::var("PROFILE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    // The calls left out as the server does it, when the vocabulary has Qwen's and LFM's `<tool_call>`.
    let call = tok.token_to_id("<tool_call>").zip(tok.token_to_id("</tool_call>"));
    let watch = |g: RepetitionGuard| {
        let w = RepetitionWatch::new(g, digits.clone());
        match call {
            Some((o, c)) => w.ignoring(o, c),
            None => w,
        }
    };
    let out = std::io::stdout();
    let mut out = out.lock();
    for line in std::io::stdin().lock().lines() {
        let line = line.expect("stdin");
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(&line).expect("one JSON object per line");
        let text = v["text"].as_str().unwrap_or("");
        let ids = tok.encode(text, false).map(|e| e.get_ids().to_vec()).unwrap_or_default();
        let results: Vec<Value> = rules
            .iter()
            .map(|&g| {
                let (r, best) = scan_with(watch(g), &ids);
                let prof: Vec<f32> = if profile > 0 {
                    let mut w = watch(g);
                    ids.iter().enumerate().filter_map(|(i, &t)| { w.push(t); ((i + 1) % profile == 0).then(|| (w.share_now() * 100.0).round() / 100.0) }).collect()
                } else {
                    Vec::new()
                };
                json!({ "profile": prof, "rule": g.to_string(), "best": best, "at": r.as_ref().map(|r| r.at), "period": r.as_ref().map(|r| r.period),
                        "unit": r.as_ref().map(|r| tok.decode(&ids[r.at.saturating_sub(r.period.min(40))..r.at], false).unwrap_or_default()) })
            })
            .collect();
        writeln!(out, "{}", json!({ "id": v["id"], "tokens": ids.len(), "results": results })).unwrap();
    }
}
