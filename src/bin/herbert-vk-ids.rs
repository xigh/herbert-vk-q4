//! Feeds token ids to the Qwen engine and writes, per greedy step, the top 5 of the logits (id, value), as JSON: what an
//! oracle of the same ids is compared with (Qwen4's port, `_oracle_qwen4.py`).
//!
//! `herbert-vk-ids MODEL_DIR --ids 1,2,3 [--ids …] [--n 32] [--ctx 4096] [--tune k=v]… > out.json`

use herbert_vk::vk::engine::{Engine, Options};
use std::path::PathBuf;

fn main() {
    // Qwen4 on Intel: the adaptive MTP on unless `--tune mtp.draft=0`.
    herbert_vk::vk::engine::set_mtp_default(true);
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let model = PathBuf::from(args.next().ok_or("MODEL_DIR")?);
    let mut o = Options { device: None, subgroup: None, capacity: 4096, dump_spv: None, tune: Vec::new(), profile: false, logits: true, q4_cache: None, gemm_cache: None };
    let (mut prompts, mut n): (Vec<Vec<u32>>, usize) = (Vec::new(), 32);
    let mut texts: Vec<String> = Vec::new();
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(format!("{a}: a value"));
        match a.as_str() {
            "--ids" => prompts.push(value()?.split(',').map(|t| t.trim().parse::<u32>().map_err(|e| format!("--ids: {e}"))).collect::<Result<_, _>>()?),
            // A rendered prompt (the server's `req-N.prompt.txt`), encoded by the model's tokenizer, special tokens as text.
            "--text-file" => texts.push(std::fs::read_to_string(value()?).map_err(|e| format!("--text-file: {e}"))?),
            "--n" => n = value()?.parse().map_err(|e| format!("--n: {e}"))?,
            "--ctx" => o.capacity = value()?.parse().map_err(|e| format!("--ctx: {e}"))?,
            "--tune" => o.tune.push(value()?),
            "--device" => o.device = Some(value()?),
            "--profile" => o.profile = true,
            _ => return Err(format!("unknown argument {a}")),
        }
    }
    let tok = ["tokenizer.json", "tokenizer-compat/tokenizer.json"].iter().map(|f| model.join(f)).find(|p| p.exists()).and_then(|p| tokenizers::Tokenizer::from_file(p).ok());
    for t in &texts {
        let tk = tok.as_ref().ok_or("--text-file: no tokenizer.json in the model's directory")?;
        let enc = tk.encode(t.as_str(), false).map_err(|e| format!("--text-file: {e}"))?;
        prompts.push(enc.get_ids().to_vec());
    }
    let mut e = Engine::load(&model, &o).map_err(|e| e.to_string())?;
    // `HERBERT_VK_LANETEST=1` (the state that follows lanes and snapshots, Qwen4's QSA keys among it): the first prompt prefilled
    // and decoded straight, then again in lane 0 with a snapshot, another prompt (the second, or the first reversed) prefilled in
    // lane 1, back to lane 0 from the snapshot and decoded; the two decodes compared token by token and bit for bit.
    if std::env::var_os("HERBERT_VK_LANETEST").is_some() && !prompts.is_empty() {
        let n = n.max(2);
        let p = prompts[0].clone();
        let other: Vec<u32> = prompts.get(1).cloned().unwrap_or_else(|| p.iter().rev().copied().collect());
        let run = |e: &mut Engine, first: u32| -> Result<(Vec<u32>, Vec<Vec<u16>>), String> {
            let (mut g, mut ls) = (vec![first], Vec::new());
            let mut left = n - 1;
            e.generate(first, n - 1, &mut |next, l| {
                g.push(next);
                ls.push(l.to_vec());
                left -= 1;
                Ok(if left == 0 { None } else { Some(next) })
            })
            .map_err(|e| e.to_string())?;
            Ok((g, ls))
        };
        e.reset().map_err(|e| e.to_string())?;
        let f = e.prefill(&p).map_err(|e| e.to_string())?;
        let (ga, la) = run(&mut e, f)?;
        e.add_lanes(1).map_err(|e| e.to_string())?;
        e.reset().map_err(|e| e.to_string())?;
        let f2 = e.prefill(&p).map_err(|e| e.to_string())?;
        e.snapshot(0).map_err(|e| e.to_string())?;
        e.set_lane(1).map_err(|e| e.to_string())?;
        e.reset().map_err(|e| e.to_string())?;
        let fo = e.prefill(&other).map_err(|e| e.to_string())?;
        let _ = run(&mut e, fo)?;
        e.set_lane(0).map_err(|e| e.to_string())?;
        e.restore(0).map_err(|e| e.to_string())?;
        let (gb, lb) = run(&mut e, f2)?;
        let same = ga.iter().zip(&gb).take_while(|(a, b)| a == b).count();
        let bits = la.iter().zip(&lb).filter(|(a, b)| a == b).count();
        eprintln!("[lanetest] {} + {} tokens: first {f} / {f2}, greedy {same}/{} the same, logits {bits}/{} the same bits", p.len(), other.len(), ga.len(), la.len());
        return Ok(());
    }
    // `HERBERT_VK_VERIFY=R` (Qwen4's MTP, its verification alone): after each prompt's decode, back to the state after the
    // prefill and the same tokens fed again by passes of R rows; each row's greedy token and logits compared with the decode's,
    // bit for bit, and the time of a pass against R steps.
    let verify: usize = std::env::var("HERBERT_VK_VERIFY").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    if verify > 0 {
        e.mtp_verify_setup(verify).map_err(|e| e.to_string())?;
        eprintln!("[verify] {verify} rows mounted");
    }
    // `HERBERT_VK_MTP=1` (with `--tune mtp.draft=1`): each prompt decoded twice, plainly then with the MTP, ids compared.
    let mtp_cmp = std::env::var_os("HERBERT_VK_MTP").is_some();
    let f16 = herbert_vk::core::half16::F16;
    let to_f = |b: u16| if f16 { herbert_vk::core::half16::to_f32(b) } else { f32::from_bits((b as u32) << 16) };
    let mut out = Vec::new();
    for ids in &prompts {
        e.reset().map_err(|e| e.to_string())?;
        let t = std::time::Instant::now();
        let first = e.prefill(ids).map_err(|e| e.to_string())?;
        let prefill_s = t.elapsed().as_secs_f64();
        let top5 = |l: &[u16]| -> Vec<(u32, f32)> {
            let mut v: Vec<(u32, f32)> = l.iter().enumerate().map(|(i, &b)| (i as u32, to_f(b))).collect();
            v.select_nth_unstable_by(5, |a, b| b.1.total_cmp(&a.1));
            v.truncate(5);
            v.sort_by(|a, b| b.1.total_cmp(&a.1));
            v
        };
        let mut steps = vec![top5(e.logits())];
        let mut gen = vec![first];
        let mut full: Vec<Vec<u16>> = Vec::new();
        if verify > 0 {
            e.snapshot(0).map_err(|e| e.to_string())?;
        }
        let t = std::time::Instant::now();
        if n > 1 {
            let mut left = n - 1;
            let mut f = |next: u32, logits: &[u16]| {
                if verify > 0 {
                    full.push(logits.to_vec());
                }
                steps.push(top5(logits));
                gen.push(next);
                left -= 1;
                Ok(if left == 0 { None } else { Some(next) })
            };
            // Qwen4's adaptive MTP when mounted (on Intel by default; `HERBERT_VK_MTP=1` compares it with the plain decode below).
            if e.mtp_on() && verify == 0 && !mtp_cmp {
                e.generate_adaptive(first, n - 1, &mut f).map_err(|e| e.to_string())?;
                if let Some(st) = e.mtp_stats_take() {
                    eprintln!("[mtp] {} verifications, drafts accepted {}/{} ({:.1} %), {} rollbacks", st.cycles, st.accepted, st.proposed, 100.0 * st.accepted as f64 / st.proposed.max(1) as f64, st.rollbacks);
                }
            } else {
                e.generate(first, n - 1, &mut f).map_err(|e| e.to_string())?;
            }
        }
        let decode_s = t.elapsed().as_secs_f64();
        if mtp_cmp && n > 1 {
            e.reset().map_err(|e| e.to_string())?;
            let f2 = e.prefill(ids).map_err(|e| e.to_string())?;
            let mut g2 = vec![f2];
            let mut left = n - 1;
            let t = std::time::Instant::now();
            e.generate_mtp(f2, n - 1, &mut |next, _| {
                g2.push(next);
                left -= 1;
                Ok(if left == 0 { None } else { Some(next) })
            })
            .map_err(|e| e.to_string())?;
            let ms = t.elapsed().as_secs_f64();
            let same = gen.iter().zip(&g2).take_while(|(a, b)| a == b).count();
            let st = e.mtp_stats_take().unwrap_or_default();
            if let Some(r) = e.mtp_profile_report() {
                eprint!("{r}");
            }
            eprintln!(
                "[mtp] {} generated in {:.2} s ({:.2} tok/s, plain {:.2}); ids {same}/{} the same; {} verifications, drafts accepted {}/{} ({:.1} %), {} rollbacks; verify {:.3} s, MTP {:.3} s, MTP over the prompt {:.3} s",
                g2.len(),
                ms,
                (g2.len() - 1) as f64 / ms,
                (gen.len() - 1) as f64 / decode_s,
                gen.len(),
                st.cycles,
                st.accepted,
                st.proposed,
                100.0 * st.accepted as f64 / st.proposed.max(1) as f64,
                st.rollbacks,
                st.verify_s,
                st.mtp_s,
                st.prompt_mtp_s
            );
        }
        if verify > 0 && n > 1 {
            // The tokens the decode fed (`first` and all but the last generated), their greedy tokens and logits.
            let fed = &gen[..n - 1];
            for rep in 0..2 {
                e.restore(0).map_err(|e| e.to_string())?;
                let (mut same_tok, mut same_bits, mut rows, mut passes) = (0usize, 0usize, 0usize, 0usize);
                let mut first_diff: Option<(usize, usize)> = None;
                let t = std::time::Instant::now();
                for (c, chunk) in fed.chunks(verify).enumerate() {
                    let g = e.mtp_verify(chunk).map_err(|e| e.to_string())?;
                    passes += 1;
                    for (r, &tok) in g.iter().enumerate() {
                        let i = c * verify + r;
                        rows += 1;
                        if tok == gen[i + 1] {
                            same_tok += 1;
                        }
                        let l = e.mtp_verify_logits(r);
                        if l == &full[i][..] {
                            same_bits += 1;
                        } else if first_diff.is_none() {
                            let d = l.iter().zip(&full[i]).filter(|(a, b)| a != b).count();
                            first_diff = Some((i, d));
                        }
                    }
                }
                let vs = t.elapsed().as_secs_f64();
                eprintln!(
                    "[verify] pass {rep}: {rows} rows in {passes} passes of {verify}: greedy {same_tok}/{rows} the same, logits {same_bits}/{rows} the same bits{}; {:.2} ms a pass, {:.2} ms a row, against {:.2} ms a decode step",
                    first_diff.map_or(String::new(), |(i, d)| format!(" (first difference: row {i}, {d} logits)")),
                    1e3 * vs / passes as f64,
                    1e3 * vs / rows as f64,
                    1e3 * decode_s / (n - 1) as f64
                );
            }
            if let Some(r) = e.mtp_profile_report() {
                eprint!("{r}");
            }
        }
        eprintln!("[ids] {} ids, prefill {:.2} s, {} generated in {:.2} s ({:.2} tok/s): {:?}", ids.len(), prefill_s, gen.len(), decode_s, (gen.len() - 1) as f64 / decode_s, &gen[..gen.len().min(12)]);
        if let Some(tk) = tok.as_ref().filter(|_| !texts.is_empty()) {
            eprintln!("[text] {:?}", tk.decode(&gen, false).unwrap_or_default());
        }
        out.push(serde_json::json!({ "ids": ids, "gen": gen, "steps": steps.iter().map(|s| serde_json::json!({"top": s})).collect::<Vec<_>>(), "prefill_s": prefill_s, "decode_s": decode_s }));
    }
    if let Some(r) = e.profile_report() {
        eprintln!("{r}");
    }
    println!("{}", serde_json::json!({ "prompts": out }));
    Ok(())
}
