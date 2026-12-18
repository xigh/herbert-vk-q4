//! Greedy native Nano inference on Vulkan. Usage: herbert-nemochonk MODEL --prompt TEXT
use herbert_vk::{
    model::nemochonk::{
        engine::{Draft, Session},
        tekken::Tekken,
        Checkpoint, Result, DIM,
    },
    vk::{context::Gpu, nemochonk::Stream},
};
use serde_json::json;
use std::{
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

fn best(x: &[f32]) -> u32 {
    x.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
        .unwrap()
        .0 as u32
}
fn probability(logits: &[f32], winner: u32) -> f32 {
    let top = logits[winner as usize];
    logits.iter().map(|&v| (v - top).exp()).sum::<f32>().recip()
}
/// Match only triples present in the prompt. Suggestions never become
/// output unless the main model independently selects them.
struct PromptLookup<'a> {
    input: &'a [u32],
    after: std::collections::HashMap<[u32; 3], usize>,
}
impl<'a> PromptLookup<'a> {
    fn new(input: &'a [u32]) -> Self {
        let after = input
            .windows(4)
            .enumerate()
            .map(|(i, w)| ([w[0], w[1], w[2]], i + 3))
            .collect();
        Self { input, after }
    }
    fn propose(&self, generated: &[u32], depth: usize) -> Vec<u32> {
        let Some(key) = generated.last_chunk::<3>() else {
            return Vec::new();
        };
        let Some(&offset) = self.after.get(key) else {
            return Vec::new();
        };
        self.input[offset..]
            .iter()
            .copied()
            .take(depth)
            .take_while(|&v| v != 2)
            .collect()
    }
}
fn dump(dir: &Option<PathBuf>, file: &str, v: &[f32]) -> Result<()> {
    if let Some(dir) = dir {
        let mut f = std::io::BufWriter::new(std::fs::File::create_new(dir.join(file))?);
        for x in v {
            f.write_all(&x.to_le_bytes())?;
        }
        f.flush()?;
    }
    Ok(())
}
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or("herbert-nemochonk MODEL --prompt TEXT [--image FILE] [--max-tokens N] [--mtp]")?;
    let mut raw = false;
    let mut trace = false;
    let mut mode = String::from("ref");
    let mut audit = false;
    let mut profile_routes = false;
    let mut tokenize = false;
    let mut prompt = String::new();
    let mut ids = None;
    let mut system = None;
    let mut effort = "high".to_string();
    let mut image = None;
    let mut vision_mode = String::from("ref");
    let mut slots = 1024usize;
    let mut batch = 32usize;
    let mut limit = 32usize;
    let mut mtp = false;
    let mut speculate = false;
    let mut prefix_depth: Option<usize> = None;
    let mut lookup_depth: Option<usize> = None;
    let mut share_dense = false;
    let mut min_prob = 0.0f32;
    let mut fp8_cache = false;
    let mut mxfp8 = false;
    let mut rounds = 1usize;
    let mut device = "nvidia".to_string();
    let mut dump_dir = None;
    while let Some(opt) = args.next() {
        let mut val = || {
            args.next()
                .ok_or_else(|| format!("missing value for {opt}"))
        };
        match opt.as_str() {
            "--prompt" => prompt = val()?,
            "--system" => system = Some(val()?),
            "--ids" => {
                ids = Some(
                    val()?
                        .split(',')
                        .map(str::parse::<u32>)
                        .collect::<std::result::Result<Vec<_>, _>>()?,
                )
            }
            "--vision" => vision_mode = val()?,
            "--image" => image = Some(val()?),
            "--effort" => effort = val()?,
            "--raw" => raw = true,
            "--trace" => trace = true,
            "--text-mode" => mode = val()?,
            "--audit-logits" => audit = true,
            "--profile-routes" => profile_routes = true,
            "--tokenize" => tokenize = true,
            "--mtp" => mtp = true,
            "--share-dense" => share_dense = true,
            "--lookup-depth" => {
                let d = val()?.parse()?;
                if !(1..=3).contains(&d) {
                    return Err("--lookup-depth expects 1, 2 or 3".into());
                }
                lookup_depth = Some(d);
            }
            "--mtp-min-prob" => min_prob = val()?.parse()?,
            "--mtp-depth" => {
                let d = val()?.parse()?;
                if !(1..=3).contains(&d) {
                    return Err("--mtp-depth expects 1, 2 or 3".into());
                }
                prefix_depth = Some(d);
                mtp = true;
            }
            "--speculate" => {
                mtp = true;
                speculate = true;
            }
            "--fp8-cache" => fp8_cache = true,
            "--mxfp8" => mxfp8 = true,
            "--device" => device = val()?,
            "--dump" => dump_dir = Some(PathBuf::from(val()?)),
            "--slots" => slots = val()?.parse()?,
            "--batch" => batch = val()?.parse()?,
            "--max-tokens" => limit = val()?.parse()?,
            "--rounds" => rounds = val()?.parse()?,
            _ => return Err(format!("unknown argument {opt}").into()),
        }
    }
    if batch == 0
        || batch > 1024
        || limit == 0
        || rounds == 0
        || (image.is_some() && (ids.is_some() || raw))
    {
        return Err("invalid batch, limit, rounds or image mode".into());
    }
    if lookup_depth.is_some() && mtp {
        return Err("select either prompt lookup or MTP".into());
    }
    if prefix_depth.is_some() && speculate {
        return Err("select either --speculate or --mtp-depth".into());
    }
    if !(0.0..=1.0).contains(&min_prob) || (min_prob > 0.0 && prefix_depth.is_none()) {
        return Err("--mtp-min-prob requires --mtp-depth and a probability in [0,1]".into());
    }
    if audit && (dump_dir.is_none() || speculate || limit > 256) {
        return Err("audit requires --dump, at most 256 tokens and no legacy --speculate".into());
    }
    let dir = Path::new(&path);
    let tokenizer = Tekken::open(dir)?;
    let tokens = if let Some(ids) = ids {
        ids
    } else if raw {
        let mut ids = vec![1];
        ids.extend(tokenizer.encode(&prompt)?);
        ids
    } else {
        tokenizer.chat(system.as_deref(), &prompt, &effort)?
    };
    if tokens.is_empty() {
        return Err("empty prompt".into());
    }
    if tokenize {
        println!(
            "{}",
            json!({"ids":tokens,"text":String::from_utf8_lossy(&tokenizer.decode(&tokens)?)})
        );
        return Ok(());
    }
    if let Some(d) = &dump_dir {
        std::fs::create_dir_all(d)?;
    }
    let model = Checkpoint::open(dir)?;
    let gpu = Gpu::open(Some(&device), None)?;
    let mut b = Stream::new(&gpu, &model, slots)?;
    if mxfp8 {
        b = b.with_mxfp8()?;
    }
    let mut input = Vec::new();
    let mut insert = image.is_some();
    for &id in &tokens {
        input.extend(model.embedding(id)?);
        if insert && id == 3 {
            let img = image::open(image.as_ref().unwrap())?.to_rgba8();
            let start = Instant::now();
            let features = model.image(&mut b.vision(&vision_mode)?, &img)?;
            eprintln!(
                "vision {}x{} {:.3}s",
                features.columns,
                features.rows,
                start.elapsed().as_secs_f64()
            );
            dump(&dump_dir, "image.f32", &features.embeddings)?;
            input.extend(features.embeddings);
            insert = false;
        }
    }
    let n = input.len() / DIM;
    if limit > 1048576usize.saturating_sub(n) {
        return Err("context overflow".into());
    }
    b.set_text_mode(&mode)?;
    b.share_dense = share_dense;
    b.profile_routes = profile_routes;
    b.take_profile();
    for run in 0..rounds {
        let mut session = Session::new(&model);
        if fp8_cache {
            session = session.with_fp8_cache()?;
        }
        session.trace = trace;
        let mut draft = Draft::default();
        let mut hidden = Vec::new();
        let start = Instant::now();
        for chunk in input.chunks(batch * DIM) {
            hidden.extend(session.forward(&mut b, chunk)?);
        }
        let mut h = hidden[(n - 1) * DIM..].to_vec();
        let logits = model.logits(&mut b, &h)?;
        let mut next = best(&logits);
        let prefill_s = start.elapsed().as_secs_f64();
        let prefill_profile = b.take_profile();
        let mut audit_rows = Vec::new();
        dump(&dump_dir, &format!("hidden-{run}.f32"), &hidden)?;
        dump(&dump_dir, &format!("logits-{run}.f32"), &logits)?;
        eprintln!(
            "round={run} prompt={n} first={next} prefill={prefill_s:.3}s {:?}",
            b.stats
        );
        let start = Instant::now();
        if mtp {
            for (prev, emb) in hidden[..(n - 1) * DIM]
                .chunks(batch * DIM)
                .zip(input[DIM..].chunks(batch * DIM))
            {
                if prefix_depth.is_some() {
                    draft.prime(&model, &mut b, emb, prev)?;
                } else {
                    draft.batch(&model, &mut b, emb, prev)?;
                }
            }
        }
        let lookup = lookup_depth.map(|_| PromptLookup::new(&tokens));
        let draft_setup_s = start.elapsed().as_secs_f64();
        b.take_profile();
        let start = Instant::now();
        let mut proposals = Vec::new();
        let mut verified = 0;
        let mut accepted = 0;
        let mut draft_ns = 0u64;
        let mut verify_ns = 0u64;
        let mut prime_ns = 0u64;
        let mut kept = Vec::new();
        let mut generated = vec![next];
        while generated.len() < limit && next != 2 {
            if let Some(max_depth) = prefix_depth.or(lookup_depth) {
                let clock = Instant::now();
                let depth = max_depth.min(limit - generated.len() - 1);
                let proposed = if let Some(table) = &lookup {
                    table.propose(&generated, depth)
                } else {
                    let mut proposed = Vec::with_capacity(depth);
                    let mut z = h;
                    let mut candidate = next;
                    for _ in 0..depth {
                        z = draft.step(&model, &mut b, candidate, &z)?;
                        let scores = model.logits(&mut b, &z)?;
                        candidate = best(&scores);
                        if min_prob > 0.0 && probability(&scores, candidate) < min_prob {
                            break;
                        }
                        // EOS as pending input is unnecessary: the target already
                        // produces one final token beyond the accepted guesses.
                        if candidate == 2 {
                            break;
                        }
                        proposed.push(candidate);
                    }
                    draft.rewind(session.position());
                    proposed
                };
                draft_ns += clock.elapsed().as_nanos() as u64;
                let clock = Instant::now();
                let (out, states) = session.verify_prefix(
                    &mut b,
                    next,
                    &proposed,
                    share_dense,
                    audit.then_some(&mut audit_rows),
                )?;
                verify_ns += clock.elapsed().as_nanos() as u64;
                let count = out.len() - 1;
                verified += usize::from(count > 0);
                accepted += count;
                kept.push(count);
                let clock = Instant::now();
                next = *out.last().unwrap();
                if mtp && count > 0 && next != 2 && generated.len() + out.len() < limit {
                    let mut emb = Vec::with_capacity(count * DIM);
                    for &id in &out[..count] {
                        emb.extend(model.embedding(id)?);
                    }
                    draft.prime(&model, &mut b, &emb, &states[..count * DIM])?;
                }
                prime_ns += clock.elapsed().as_nanos() as u64;
                h = states[count * DIM..].to_vec();
                generated.extend(out);
                proposals.push(proposed);
                continue;
            }
            if mtp {
                // Record one independent three-deep lookahead. Subsequent
                // positions use the verified main states, not rejected guesses.
                let mut z = draft.step(&model, &mut b, next, &h)?;
                if generated.len() == 1 {
                    dump(&dump_dir, &format!("mtp-{run}.f32"), &z)?;
                }
                let mut candidate = best(&model.logits(&mut b, &z)?);
                let mut proposed = vec![candidate];
                let mut speculative = draft.clone();
                for _ in 1..3 {
                    if candidate == 2 {
                        break;
                    }
                    z = speculative.step(&model, &mut b, candidate, &z)?;
                    candidate = best(&model.logits(&mut b, &z)?);
                    proposed.push(candidate);
                }
                if speculate {
                    let depth = proposed.len().min(limit - generated.len() - 1);
                    let (out, states) = session.verify(&mut b, next, &proposed[..depth])?;
                    if depth > 0 && out[0] == proposed[0] {
                        verified += 1;
                    }
                    accepted += out.len() - 1;
                    // Rebuild the accepted draft cache from target states.
                    for (i, &id) in out[..out.len() - 1].iter().enumerate() {
                        draft.step(&model, &mut b, id, &states[i * DIM..(i + 1) * DIM])?;
                    }
                    h = states[states.len() - DIM..].to_vec();
                    next = *out.last().unwrap();
                    generated.extend(out);
                    proposals.push(proposed);
                    continue;
                }
                proposals.push(proposed);
            }
            h = session.tokens(&mut b, &[next])?;
            let logits = model.logits(&mut b, &h)?;
            next = best(&logits);
            generated.push(next);
            if audit {
                audit_rows.push(logits)
            }
        }
        let decode_s = start.elapsed().as_secs_f64();
        let decode_profile = b.take_profile();
        for (i, row) in audit_rows.iter().enumerate() {
            dump(&dump_dir, &format!("decode-{run}-{i}.f32"), row)?;
        }
        let text = tokenizer.decode(&generated)?;
        if !speculate && prefix_depth.is_none() && lookup_depth.is_none() {
            verified = proposals
                .iter()
                .zip(generated.iter().skip(1))
                .filter(|(p, t)| p[0] == **t)
                .count();
        }
        println!(
            "{}",
            json!({"text_mode":mode,"prefill_profile":prefill_profile,"decode_profile":decode_profile,"round":run,"input_tokens":n,"tokens":generated,
            "text":String::from_utf8_lossy(&text),"prefill_s":prefill_s,"prefill_tps":n as f64/prefill_s,
            "decode_s":decode_s,"decode_tps":if generated.len()>1{Some((generated.len()-1) as f64/decode_s)}else{None},
            "mtp_setup_s":draft_setup_s,"proposals":proposals,"first_proposal_matches":verified,
            "speculative":speculate || prefix_depth.is_some() || lookup_depth.is_some(),"accepted":accepted,"mxfp8":mxfp8,"fp8_cache":fp8_cache,
            "lookup_depth":lookup_depth,
            "mtp_depth":prefix_depth,"kept":kept,"draft_ns":draft_ns,"verify_ns":verify_ns,"prime_ns":prime_ns,
            "share_dense":share_dense,"mtp_min_prob":min_prob,
            "dense_bytes":b.stats.dense_bytes,"expert_upload_bytes":b.stats.expert_bytes,
            "cache_hits":b.stats.hits,"cache_misses":b.stats.misses,"dispatches":b.stats.dispatches})
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lookup_stays_inside_the_prompt_and_budget() {
        let p = PromptLookup::new(&[5, 6, 7, 9, 10, 2, 11]);
        assert_eq!(p.propose(&[5, 6, 7], 3), [9, 10]);
        assert_eq!(p.propose(&[0, 5, 6, 7], 1), [9]);
        assert!(p.propose(&[5, 6], 3).is_empty());
        assert!(p.propose(&[3, 4, 5], 3).is_empty());
        assert!(p.propose(&[5, 6, 7], 0).is_empty());
    }
    #[test]
    fn confidence_uses_the_full_distribution() {
        assert_eq!(probability(&[1000., 1000.], 0), 0.5);
        assert!(probability(&[-900., 900.], 1) > 0.99);
    }
}
