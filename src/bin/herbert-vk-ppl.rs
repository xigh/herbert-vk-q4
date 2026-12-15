//! herbert-vk-ppl MODEL_DIR TEXT_FILE [options]
//!
//! The perplexity of Gemma-4 or Qwen3.5 over a raw text, scored as `llama-perplexity` scores it: the text tokenised whole (Gemma:
//! `<bos>` in front, and the first token of every window replaced by `<bos>`; Qwen3.5's GGUF adds no BOS, nor does this), cut into
//! windows of `--n-ctx` tokens, and in each window the negative log-likelihood of the tokens of its second half (position `j` in
//! `n_ctx/2 .. n_ctx − 1` predicting token `j + 1`). Each window goes through the batched prefill from position 0 with the head
//! over every row: one block for Gemma (`GemmaEngine::score_block`), blocks of `prefill.block` rows for Qwen (`Engine::score_block`).
//!
//!   --n-ctx N            tokens per window (default 512)
//!   --chunks N           at most N windows (default: all)
//!   --device D           as herbert-vk-chat
//!   --tune KEY=VALUE     as herbert-vk-chat (repeatable); Gemma: `prefill.block` defaults to `--n-ctx`
//!
//! On stdout: the running perplexity per window (`[i]ppl`), then `Final estimate: PPL = … +/- …`, the mean NLL and the share of
//! targets that were the argmax.

use herbert_vk::vk::engine::{Engine, Options};
use herbert_vk::vk::gemma::GemmaEngine;
use std::io::Write;
use std::path::PathBuf;
use tokenizers::Tokenizer;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = run(&args) {
        eprintln!("error: {e}\nusage: herbert-vk-ppl MODEL_DIR TEXT_FILE [--n-ctx N] [--chunks N] [--device D] [--tune KEY=VALUE]...");
        std::process::exit(1);
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let mut it = args.iter();
    let model_dir = PathBuf::from(it.next().ok_or("MODEL_DIR is required")?);
    let text_path = PathBuf::from(it.next().ok_or("TEXT_FILE is required")?);
    let (mut n_ctx, mut chunks) = (512usize, usize::MAX);
    let mut o = Options { device: None, subgroup: None, capacity: 0, dump_spv: None, tune: Vec::new(), profile: false, logits: false, q4_cache: None, gemm_cache: None };
    while let Some(flag) = it.next() {
        let mut value = || it.next().cloned().ok_or(format!("{flag} needs a value"));
        match flag.as_str() {
            "--n-ctx" => n_ctx = value()?.parse().map_err(|e| format!("--n-ctx: {e}"))?,
            "--chunks" => chunks = value()?.parse().map_err(|e| format!("--chunks: {e}"))?,
            "--device" => o.device = Some(value()?),
            "--tune" => o.tune.push(value()?),
            other => return Err(format!("unknown option {other}")),
        }
    }
    o.capacity = n_ctx + 64;
    let dir = herbert_vk::model::resolve_model_dir(&model_dir).map_err(|e| e.to_string())?;
    let config: serde_json::Value = std::fs::read_to_string(dir.join("config.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).ok_or("config.json")?;
    let gemma = config.get("text_config").unwrap_or(&config).get("model_type").and_then(|m| m.as_str()).unwrap_or("").starts_with("gemma4");
    if gemma && !o.tune.iter().any(|t| t.starts_with("prefill.block=")) {
        o.tune.push(format!("prefill.block={n_ctx}"));
    }
    let tok = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| format!("tokenizer.json: {e}"))?;
    let bos = if gemma { Some(tok.token_to_id("<bos>").ok_or("no <bos> in the tokenizer")?) } else { None };
    let text = std::fs::read_to_string(&text_path).map_err(|e| format!("{}: {e}", text_path.display()))?;
    let t0 = std::time::Instant::now();
    let enc = tok.encode(text.as_str(), false).map_err(|e| format!("tokenize: {e}"))?;
    let mut ids: Vec<u32> = bos.into_iter().collect();
    ids.extend_from_slice(enc.get_ids());
    let n_chunk = (ids.len() / n_ctx).min(chunks);
    eprintln!("[ppl] {} tokens ({} bytes) in {:.2} s; {} windows of {n_ctx}, the first ids {:?}", ids.len(), text.len(), t0.elapsed().as_secs_f64(), ids.len() / n_ctx, &ids[..16.min(ids.len())]);
    let mut score: Box<dyn FnMut(&[u32]) -> herbert_vk::core::error::Result<Vec<(f32, bool)>>> = if gemma {
        let mut engine = GemmaEngine::load(&dir, &o).map_err(|e| e.to_string())?;
        eprintln!("[engine] loaded in {:.1} s", engine.load_seconds);
        Box::new(move |w| engine.score_block(w))
    } else {
        let mut engine = Engine::load(&dir, &o).map_err(|e| e.to_string())?;
        eprintln!("[engine] loaded in {:.1} s", engine.load_seconds);
        Box::new(move |w| engine.score_block(w))
    };
    let first = n_ctx / 2;
    let (mut sum, mut sum2, mut count, mut top) = (0f64, 0f64, 0usize, 0usize);
    let t1 = std::time::Instant::now();
    let mut out = std::io::stdout();
    for i in 0..n_chunk {
        let mut w = ids[i * n_ctx..(i + 1) * n_ctx].to_vec();
        if let Some(bos) = bos {
            w[0] = bos;
        }
        let terms = score(&w).map_err(|e| e.to_string())?;
        for &(nll, is_top) in &terms[first..] {
            let v = nll as f64;
            sum += v;
            sum2 += v * v;
            count += 1;
            top += is_top as usize;
        }
        print!("[{}]{:.4},", i + 1, (sum / count as f64).exp());
        let _ = out.flush();
    }
    println!();
    let mean = sum / count.max(1) as f64;
    let var = (sum2 / count.max(1) as f64 - mean * mean).max(0.0);
    let ppl = mean.exp();
    // As llama-perplexity: the standard error of the mean NLL carried to the perplexity.
    let err = ppl * (var / (count.max(2) - 1) as f64).sqrt();
    let secs = t1.elapsed().as_secs_f64();
    println!("Final estimate: PPL = {ppl:.4} +/- {err:.5}");
    println!("[ppl] {n_chunk} windows, {count} scored tokens, mean NLL {mean:.6}, argmax hits {:.4}, {secs:.1} s ({:.0} tok/s)", top as f64 / count.max(1) as f64, (n_chunk * n_ctx) as f64 / secs);
    Ok(())
}
