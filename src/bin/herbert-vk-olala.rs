//! herbert-vk-olala — Olala (`engines/OLALA.md`) on the ids of a prompt, greedy, for conformance: the chat template
//! belongs to herbert-chat, so the prompt comes as ids (`prompt_ids.json`, a JSON array, of `olala-ref/hf_ref.py`).
//!
//! usage: herbert-vk-olala MODEL_DIR --ids FILE [--gen N] [--block B] [--ctx N] [--out FILE.json]
//!        [--hidden FILE.f32]
//!
//!   --gen N      greedy ids written after the prompt (default 64; the end of turn does not stop it)
//!   --block B    rows of a prefill block (default 256; 1: the prompt token by token, the decode step)
//!   --ctx N      positions of the K/V cache (default 4096)
//!   --out FILE   the written ids and the top 20 logits of each step, as JSON (`{"ids", "steps": [{"id", "top"}]}`)
//!   --warm       one untimed prefill of the prompt first (the weights made resident), then the timed run
//!   --matvec     every block through the decode step's kernel (`linear`), not the tiled GEMM
//!   --device D   the Vulkan device: vendor (nvidia, amd, intel), index or name substring (default nvidia; never llvmpipe)
//!   --spv DIR    every SPIR-V module written to DIR at load
//!   --hidden F   the hidden state of every prompt row after each block (and the embedding), f32 `[blocks + 1][L][d]`
//!   --force F    teacher forcing: the ids fed after each step are those of F (a JSON array, or an object with "ids"),
//!                not the greedy ones; the written ids stay the greedy ones (the argmax of each step)
//!   --logits F   the full logits of every step, f32 `[gen][vocab]`
//!   --q8         all 14 candidate families in Q8, other tensors unchanged
//!   --q8-for A,B use Q8 for these families, including under --q4 or --q4-all
//!   --q8-group N 16, 32 or 64 weights per f32 scale (default 64), SIMT by default
//!   --q4         the candidates of OLALA.md §6 in Q4_0 (absmax grid per block of 32 along k, an f16 scale; activations
//!                stay bf16); mixer_proj, fc_2, output_experts and up_proj stay bf16 (OLALA.md §9)
//!   --q4-all     with --q4, those four in Q4_0 too (measurement only: full Q4 breaks the answer at the 2nd id)
//!   --q4-keep A,B  more candidates kept bf16 with --q4 (names of `Q4_CANDIDATES`)
//!   --q4-source F reuse a read-only --q4-all cache for a subset of Q4 matrices
//!   --q4-cache F with --q4, the Q4_0 bytes read from F when it holds them for this checkpoint and set, else written there

use herbert_vk::vk::olala::{OlalaEngine, OlalaOptions};
use std::path::PathBuf;

fn top(l: &[f32], n: usize) -> Vec<(usize, f32)> {
    // The n first of the order (logit descending, then id ascending) by a selection, then sorted: the same n as a full
    // sort, without sorting the vocabulary at every step (it weighed on the decode time).
    let mut v: Vec<(usize, f32)> = l.iter().copied().enumerate().collect();
    let ord = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    if v.len() > n {
        v.select_nth_unstable_by(n, ord);
        v.truncate(n);
    }
    v.sort_by(ord);
    v
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut it = args.iter();
    let dir = PathBuf::from(it.next().ok_or("usage: herbert-vk-olala MODEL_DIR --ids FILE [--gen N] [--block B] [--ctx N] [--out F] [--hidden F]")?);
    let (mut ids_file, mut gen, mut out, mut hidden, mut warm) = (None, 64usize, None, None, false);
    let (mut force, mut logits_file): (Option<Vec<u32>>, Option<String>) = (None, None);
    let mut o = OlalaOptions::default();
    let mut q4_all = false;
    while let Some(a) = it.next() {
        let mut v = || it.next().cloned().ok_or(format!("{a}: missing value"));
        match a.as_str() {
            "--ids" => ids_file = Some(v()?),
            "--gen" => gen = v()?.parse()?,
            "--block" => o.block = v()?.parse()?,
            "--ctx" => o.capacity = v()?.parse()?,
            "--out" => out = Some(v()?),
            "--hidden" => hidden = Some(v()?),
            "--matvec" => o.gemm = false,
            "--warm" => warm = true,
            "--device" => o.device = Some(v()?),
            "--spv" => o.spv_dir = Some(v()?.into()),
            "--force" => {
                let j: serde_json::Value = serde_json::from_slice(&std::fs::read(v()?)?)?;
                let a = if j.is_array() { j } else { j["ids"].clone() };
                force = Some(serde_json::from_value(a)?);
            }
            "--logits" => logits_file = Some(v()?),
            "--q8" => o.q8.extend(herbert_vk::vk::olala::Q4_CANDIDATES.map(String::from)),
            "--q8-group" => o.q8_group = v()?.parse()?,
            "--q8-for" => o.q8.extend(v()?.split(',').map(String::from)),
            "--q4" => o.q4 = true,
            "--q4-all" => q4_all = true,
            "--q4-keep" => o.keep16.extend(v()?.split(',').map(|s| s.to_string())),
            "--q4-source" => o.q4_source = Some(v()?.into()),
            "--q4-cache" => o.q4_cache = Some(v()?.into()),
            _ => return Err(format!("unknown argument {a}").into()),
        }
    }
    if q4_all && !o.q4 {
        return Err("--q4-all needs --q4".into());
    }
    if o.q4 && !q4_all {
        for k in herbert_vk::vk::olala::Q4_PROTECT {
            if !o.is_q8(k) && !o.keep16.iter().any(|x| x == k) {
                o.keep16.push(k.to_string());
            }
        }
    }
    for k in &o.keep16 {
        if !herbert_vk::vk::olala::Q4_CANDIDATES.contains(&k.as_str()) {
            return Err(format!("--q4-keep {k}: not a candidate ({})", herbert_vk::vk::olala::Q4_CANDIDATES.join(", ")).into());
        }
    }
    let ids: Vec<u32> = serde_json::from_slice(&std::fs::read(ids_file.ok_or("--ids FILE")?)?)?;
    let dir = herbert_vk::model::resolve_model_dir(&dir)?;
    let mut e = OlalaEngine::load(&dir, &o)?;
    eprintln!("[gpu] {}", e.gpu_summary());
    if hidden.is_some() {
        e.keep_hidden(ids.len())?;
    }
    if warm {
        // One untimed prefill first: the first command buffers that touch the weights pay for making them resident.
        e.reset()?;
        e.forward(&ids)?;
        e.gpu_seconds = 0.0;
    }
    e.reset()?;
    let submits0 = e.submits;
    let t0 = std::time::Instant::now();
    let mut logits = e.forward(&ids)?.to_vec();
    let prefill = t0.elapsed().as_secs_f64();
    let gpu_prefill = e.gpu_seconds;
    let prefill_submits = e.submits - submits0;
    if let Some(h) = &hidden {
        let v = e.hidden();
        std::fs::write(h, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    }
    let mut written = Vec::new();
    let mut steps = Vec::new();
    let mut all_logits: Vec<u8> = Vec::new();
    let t1 = std::time::Instant::now();
    for i in 0..gen {
        if logits_file.is_some() {
            all_logits.extend(logits.iter().flat_map(|x| x.to_le_bytes()));
        }
        let tp = top(&logits, 20);
        let id = tp[0].0 as u32;
        written.push(id);
        steps.push(serde_json::json!({"id": id, "top": tp.iter().map(|(i, v)| serde_json::json!([i, v])).collect::<Vec<_>>()}));
        if i + 1 < gen {
            let next = match &force {
                Some(f) => *f.get(i).ok_or("--force: fewer ids than --gen − 1")?,
                None => id,
            };
            logits = e.forward(&[next])?.to_vec();
        }
    }
    let decode = t1.elapsed().as_secs_f64();
    eprintln!("[ids] {}", written.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
    eprintln!(
        "[olala] prompt {} tokens in {prefill:.3} s ({:.1} tok/s, block {}, {prefill_submits} submissions) · {} written in {decode:.3} s ({:.2} tok/s) · submit-to-fence {:.3} s prefill, {:.3} s decode{}",
        ids.len(),
        ids.len() as f64 / prefill,
        o.block,
        gen.saturating_sub(1),
        gen.saturating_sub(1) as f64 / decode,
        gpu_prefill,
        e.gpu_seconds - gpu_prefill,
        if warm { " (after a warm-up prefill)" } else { "" }
    );
    if let Some(p) = logits_file {
        std::fs::write(p, &all_logits)?;
    }
    if let Some(p) = out {
        std::fs::write(p, serde_json::to_string(&serde_json::json!({"ids": written, "steps": steps, "prefill_s": prefill, "decode_s": decode, "block": o.block}))?)?;
    }
    Ok(())
}
