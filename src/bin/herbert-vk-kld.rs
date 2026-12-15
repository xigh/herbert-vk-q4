//! herbert-vk-kld MODEL_DIR CORPUS.ids OUT.kld [options]
//!
//! The quality bench's tool for this engine (the Vulkan side of `hkld kld` in herbert-jit-q4's `bench/quality/`): Gemma 4 or
//! Qwen3.5 through its own load, prefill and decode, on tokens given in advance, and the log-probabilities of every scored
//! position in the exact format of `llama-perplexity --kl-divergence-base`.
//!
//! CORPUS.ids is written by `bench/quality/scripts/ids.py`: `"_ids____"`, four i32 (`n_ctx`, `n_chunk`, `add_bos`, `bos`), then
//! `n_ctx · n_chunk` i32 tokens. Each chunk is read from an empty conversation, as llama-perplexity does: its first token replaced
//! by `bos` when `add_bos`, its first half context only, the positions `first = n_ctx/2 .. n_ctx − 2` scored (row `j` predicts
//! token `j + 1`). Per chunk: the prefill of tokens `0..=first` gives the row of `first` (by blocks when the engine has the block
//! kernels); then the decode (`generate`) is fed the true next token of the text at each step and gives the other rows. So the
//! scored rows go through the decode kernels, one position at a time, as an answer is written (as `hkld`); llama-perplexity scores
//! them in one batch. The logits are the engine's 16-bit ones, widened exactly to f32.
//!
//! OUT.kld: `"_logits_"`, three i32 (`n_ctx`, the vocabulary size, `n_chunk`), the tokens, then per scored row llama.cpp's
//! compressed log-softmax (the arithmetic of `log_softmax` in `perplexity.cpp`, as `hkld`'s `compress`). `OUT.kld.nll` beside it:
//! the exact negative log-likelihood of each scored row in f64. On stderr, the perplexity after each chunk.
//!
//!   --chunks N           at most N chunks
//!   --device D           as herbert-vk-chat
//!   --tune KEY=VALUE     as herbert-vk-chat (repeatable); `weights.q4=0` for the 16-bit weights (Q4_0 is the default)
//!   --q4-cache FILE      as herbert-vk-llama-serve
//!   --gemm-cache FILE    as herbert-vk-llama-serve
//!   --subgroup N         as herbert-vk-chat
//!   --base BASE.kld      an earlier OUT.kld of the same corpus: per scored row, the KL divergence of this run from it
//!                        (`Σ p_base · (log p_base − log p)`, the base decompressed as llama.cpp does) and whether both put
//!                        the same token first; their mean, percentiles and the agreement on stderr at the end
//!   --no-logits          OUT.kld without the rows (the header and tokens only; `.nll` as always)

use herbert_vk::core::half16::to_f32;
use herbert_vk::vk::engine::{Engine, Options};
use herbert_vk::vk::gemma::GemmaEngine;
use std::io::{Read, Write};
use std::path::PathBuf;

type Fed<'a> = &'a mut dyn FnMut(u32, &[u16]) -> herbert_vk::core::error::Result<Option<u32>>;

enum Eng {
    Qwen(Engine),
    Gemma(GemmaEngine),
}

impl Eng {
    fn reset(&mut self) -> herbert_vk::core::error::Result<()> {
        match self {
            Eng::Qwen(e) => e.reset(),
            Eng::Gemma(e) => e.reset(),
        }
    }
    fn prefill(&mut self, ids: &[u32]) -> herbert_vk::core::error::Result<u32> {
        match self {
            Eng::Qwen(e) => e.prefill(ids),
            Eng::Gemma(e) => e.prefill(ids),
        }
    }
    fn logits(&self) -> &[u16] {
        match self {
            Eng::Qwen(e) => e.logits(),
            Eng::Gemma(e) => e.logits(),
        }
    }
    fn generate(&mut self, first: u32, steps: usize, f: Fed) -> herbert_vk::core::error::Result<usize> {
        match self {
            Eng::Qwen(e) => e.generate(first, steps, f),
            Eng::Gemma(e) => e.generate(first, steps, f),
        }
    }
}

/// llama.cpp's compressed log-softmax of one row (`log_softmax` in `perplexity.cpp`): the f32 scale and minimum log-probability
/// as four u16, one u16 per token, padded to an even count.
fn compress(logits: &[f32], out: &mut Vec<u16>) {
    let n = logits.len();
    let mut max_logit = logits[0];
    let mut min_logit = logits[0];
    for &x in &logits[1..] {
        max_logit = max_logit.max(x);
        min_logit = min_logit.min(x);
    }
    min_logit = min_logit.max(max_logit - 16.0);
    let mut sum_exp = 0f64;
    for &x in logits {
        sum_exp += (x - max_logit).exp() as f64;
    }
    let log_sum_exp = sum_exp.ln() as f32;
    let min_log_prob = min_logit - max_logit - log_sum_exp;
    let scale = (max_logit - min_logit) / 65535.0f32;
    let (s, m) = (scale.to_bits(), min_log_prob.to_bits());
    out.extend_from_slice(&[(s & 0xffff) as u16, (s >> 16) as u16, (m & 0xffff) as u16, (m >> 16) as u16]);
    if scale != 0.0 {
        let inv = 1.0 / scale;
        for &x in logits {
            out.push(if x > min_logit { (inv * (x - min_logit)).round_ties_even() as u16 } else { 0 });
        }
    } else {
        out.extend(std::iter::repeat_n(0u16, n));
    }
    if n % 2 == 1 {
        out.push(0);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = run(&args) {
        eprintln!("error: {e}\nusage: herbert-vk-kld MODEL_DIR CORPUS.ids OUT.kld [--chunks N] [--device D] [--subgroup N] [--tune KEY=VALUE]... [--q4-cache FILE] [--gemm-cache FILE] [--base BASE.kld] [--no-logits]");
        std::process::exit(1);
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let mut it = args.iter();
    let model_dir = PathBuf::from(it.next().ok_or("MODEL_DIR is required")?);
    let ids_path = PathBuf::from(it.next().ok_or("CORPUS.ids is required")?);
    let out_path = PathBuf::from(it.next().ok_or("OUT.kld is required")?);
    let mut chunks = usize::MAX;
    let mut base_path: Option<PathBuf> = None;
    let mut no_logits = false;
    let mut o = Options { device: None, subgroup: None, capacity: 0, dump_spv: None, tune: Vec::new(), profile: false, logits: true, q4_cache: None, gemm_cache: None };
    while let Some(flag) = it.next() {
        let mut value = || it.next().cloned().ok_or(format!("{flag} needs a value"));
        match flag.as_str() {
            "--chunks" => chunks = value()?.parse().map_err(|e| format!("--chunks: {e}"))?,
            "--device" => o.device = Some(value()?),
            "--tune" => o.tune.push(value()?),
            "--q4-cache" => o.q4_cache = Some(PathBuf::from(value()?)),
            "--gemm-cache" => o.gemm_cache = Some(PathBuf::from(value()?)),
            "--subgroup" => o.subgroup = Some(value()?.parse().map_err(|e| format!("--subgroup: {e}"))?),
            "--base" => base_path = Some(PathBuf::from(value()?)),
            "--no-logits" => no_logits = true,
            other => return Err(format!("unknown option {other}")),
        }
    }
    let mut b = Vec::new();
    std::fs::File::open(&ids_path).and_then(|mut f| f.read_to_end(&mut b)).map_err(|e| format!("{}: {e}", ids_path.display()))?;
    if b.len() < 24 || &b[0..8] != b"_ids____" {
        return Err(format!("{}: not an .ids file", ids_path.display()));
    }
    let i32_at = |o: usize| i32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let (n_ctx, n_all, add_bos, bos) = (i32_at(8) as usize, i32_at(12) as usize, i32_at(16) != 0, i32_at(20) as u32);
    if b.len() < 24 + 4 * n_ctx * n_all {
        return Err(format!("{}: {} bytes, {n_all} chunks of {n_ctx} need {}", ids_path.display(), b.len(), 24 + 4 * n_ctx * n_all));
    }
    let ids: Vec<u32> = (0..n_ctx * n_all).map(|i| i32_at(24 + 4 * i) as u32).collect();
    let n_chunk = n_all.min(chunks);
    // Room for the engine's own prefill block (Qwen: `prefill.block` up to 1024 rows on the RTX 4080 and the RX 9060 XT), which
    // the load checks against the reserved positions even when the window is shorter.
    o.capacity = (n_ctx + 64).max(2048);
    let dir = herbert_vk::model::resolve_model_dir(&model_dir).map_err(|e| e.to_string())?;
    let config: serde_json::Value = std::fs::read_to_string(dir.join("config.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).ok_or("config.json")?;
    let gemma = config.get("text_config").unwrap_or(&config).get("model_type").and_then(|m| m.as_str()).unwrap_or("").starts_with("gemma4");
    let t0 = std::time::Instant::now();
    let mut engine = if gemma {
        let e = GemmaEngine::load(&dir, &o).map_err(|e| e.to_string())?;
        eprintln!("[engine] Gemma loaded in {:.1} s", e.load_seconds);
        Eng::Gemma(e)
    } else {
        let e = Engine::load(&dir, &o).map_err(|e| e.to_string())?;
        eprintln!("[engine] Qwen loaded in {:.1} s", e.load_seconds);
        Eng::Qwen(e)
    };
    let vocab = engine.logits().len();
    let first = n_ctx / 2;
    let rows = n_ctx - 1 - first;
    eprintln!("[kld] {} : n_ctx {n_ctx}, {n_chunk} of {n_all} chunks, add_bos {add_bos} bos {bos}, vocab {vocab}, {rows} rows per chunk, 16-bit logits {}", ids_path.display(), herbert_vk::core::half16::NAME);
    let mut f = std::io::BufWriter::new(std::fs::File::create(&out_path).map_err(|e| format!("{}: {e}", out_path.display()))?);
    let mut fnll = std::io::BufWriter::new(std::fs::File::create(format!("{}.nll", out_path.display())).map_err(|e| e.to_string())?);
    let io = |e: std::io::Error| e.to_string();
    f.write_all(b"_logits_").map_err(io)?;
    for v in [n_ctx as i32, vocab as i32, n_chunk as i32] {
        f.write_all(&v.to_le_bytes()).map_err(io)?;
    }
    for &t in &ids[..n_ctx * n_chunk] {
        f.write_all(&(t as i32).to_le_bytes()).map_err(io)?;
    }
    // --base: its rows read in step with ours (its header, its tokens skipped).
    let mut base = match &base_path {
        Some(p) => {
            let mut r = std::io::BufReader::new(std::fs::File::open(p).map_err(|e| format!("{}: {e}", p.display()))?);
            let mut h = [0u8; 20];
            r.read_exact(&mut h).map_err(io)?;
            if &h[0..8] != b"_logits_" {
                return Err(format!("{}: not a .kld file", p.display()));
            }
            let at = |o: usize| i32::from_le_bytes(h[o..o + 4].try_into().unwrap()) as usize;
            let (b_ctx, b_vocab, b_chunk) = (at(8), at(12), at(16));
            if b_ctx != n_ctx || b_vocab != vocab || b_chunk < n_chunk {
                return Err(format!("{}: n_ctx {b_ctx}, vocab {b_vocab}, {b_chunk} chunks against {n_ctx}, {vocab}, {n_chunk}", p.display()));
            }
            let mut skip = vec![0u8; 4 * n_ctx * b_chunk];
            r.read_exact(&mut skip).map_err(io)?;
            Some(r)
        }
        None => None,
    };
    let row_u16 = 4 + vocab + vocab % 2;
    let (mut kls, mut agree): (Vec<f64>, usize) = (Vec::new(), 0);
    let t1 = std::time::Instant::now();
    let (mut sum, mut cnt, mut top) = (0f64, 0usize, 0usize);
    for c in 0..n_chunk {
        let truth: Vec<u32> = ids[c * n_ctx..(c + 1) * n_ctx].to_vec();
        let mut tok = truth.clone();
        if add_bos {
            tok[0] = bos;
        }
        let mut buf: Vec<u16> = Vec::with_capacity(rows * (vocab + 6));
        let mut nlls: Vec<f64> = Vec::with_capacity(rows);
        let mut lp = |logits: &[u16], pos: usize, buf: &mut Vec<u16>, nlls: &mut Vec<f64>| -> Result<(), String> {
            let row: Vec<f32> = logits[..vocab].iter().map(|&x| to_f32(x)).collect();
            let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let lse = row.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln() + m;
            let target = truth[pos + 1] as usize;
            let nll = lse - row[target] as f64;
            if !nll.is_finite() {
                return Err(format!("non-finite nll at chunk {c} position {pos}"));
            }
            sum += nll;
            cnt += 1;
            top += (row[target] as f64 == m) as usize;
            nlls.push(nll);
            if let Some(r) = base.as_mut() {
                let mut raw = vec![0u8; 2 * row_u16];
                r.read_exact(&mut raw).map_err(|e| format!("base: {e}"))?;
                let u = |i: usize| u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]) as u32;
                let scale = f32::from_bits(u(0) | (u(1) << 16)) as f64;
                let min_lp = f32::from_bits(u(2) | (u(3) << 16)) as f64;
                // This row compressed the same way, both decompressed alike (llama.cpp's floor at max − 16 on both sides: a
                // row against itself gives 0).
                let mut mine: Vec<u16> = Vec::with_capacity(row_u16);
                compress(&row, &mut mine);
                let m_scale = f32::from_bits(mine[0] as u32 | ((mine[1] as u32) << 16)) as f64;
                let m_min = f32::from_bits(mine[2] as u32 | ((mine[3] as u32) << 16)) as f64;
                let (mut kl, mut best_b, mut best_v) = (0f64, 0usize, 0u32);
                for i in 0..row.len() {
                    let v = u(4 + i);
                    if v > best_v {
                        best_v = v;
                        best_b = i;
                    }
                    let lb = min_lp + scale * v as f64;
                    let lc = m_min + m_scale * mine[4 + i] as f64;
                    kl += lb.exp() * (lb - lc);
                }
                kls.push(kl);
                let best_c = row.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |a, (i, &x)| if x > a.1 { (i, x) } else { a }).0;
                agree += (best_b == best_c) as usize;
            }
            if !no_logits {
                compress(&row, buf);
            }
            Ok(())
        };
        engine.reset().map_err(|e| e.to_string())?;
        engine.prefill(&tok[..=first]).map_err(|e| e.to_string())?;
        let row0 = engine.logits().to_vec();
        lp(&row0, first, &mut buf, &mut nlls)?;
        let steps = rows - 1;
        let mut k = 0usize;
        let mut err: Option<String> = None;
        engine
            .generate(tok[first + 1], steps, &mut |_argmax, logits| {
                if let Err(e) = lp(logits, first + 1 + k, &mut buf, &mut nlls) {
                    err = Some(e);
                    return Ok(None);
                }
                k += 1;
                Ok(if k < steps { Some(tok[first + 1 + k]) } else { None })
            })
            .map_err(|e| e.to_string())?;
        if let Some(e) = err {
            return Err(e);
        }
        if k != steps {
            return Err(format!("chunk {c}: the decode gave {k} rows, {steps} expected"));
        }
        for v in &buf {
            f.write_all(&v.to_le_bytes()).map_err(io)?;
        }
        for v in &nlls {
            fnll.write_all(&v.to_le_bytes()).map_err(io)?;
        }
        eprintln!("[kld] chunk {}/{n_chunk} rows {cnt} ppl {:.4} ({:.1} s)", c + 1, (sum / cnt as f64).exp(), t1.elapsed().as_secs_f64());
    }
    f.flush().map_err(io)?;
    fnll.flush().map_err(io)?;
    if !kls.is_empty() {
        let n = kls.len();
        let mean = kls.iter().sum::<f64>() / n as f64;
        let mut s = kls.clone();
        s.sort_by(|a, b| a.total_cmp(b));
        let pct = |q: f64| s[((n - 1) as f64 * q).round() as usize];
        eprintln!(
            "[kld] against {}: {n} rows, KLD mean {mean:.6}, median {:.6}, p90 {:.6}, p99 {:.6}, max {:.6}; same first token {:.4}",
            base_path.as_ref().map(|p| p.display().to_string()).unwrap_or_default(),
            pct(0.5),
            pct(0.9),
            pct(0.99),
            s[n - 1],
            agree as f64 / n as f64
        );
    }
    eprintln!(
        "[kld] done: {n_chunk} chunks, n_ctx {n_ctx}, {cnt} rows, mean nll {:.6}, ppl {:.4}, argmax hits {:.4}, {:.1} s ({:.1} s with the load)",
        sum / cnt as f64,
        (sum / cnt as f64).exp(),
        top as f64 / cnt as f64,
        t1.elapsed().as_secs_f64(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
