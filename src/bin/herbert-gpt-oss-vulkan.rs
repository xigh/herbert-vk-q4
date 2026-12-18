use herbert_vk::vk::gpt_oss_engine::Engine;
use serde::Serialize;
use std::{path::Path, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Serialize)]
struct Candidate {
    id: usize,
    logit: f32,
}

fn sample(logits: &[f32]) -> Result<Vec<Candidate>> {
    if logits.iter().any(|x| !x.is_finite()) {
        return Err("GPT-OSS returned nonfinite logits".into());
    }
    let mut ids: Vec<_> = (0..logits.len()).collect();
    ids.select_nth_unstable_by(20, |&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    ids[..20].sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    Ok(ids[..20]
        .iter()
        .map(|&id| Candidate {
            id,
            logit: logits[id],
        })
        .collect())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [path, device, ids, ctx, generate, rest @ ..] = args.as_slice() else {
        return Err(
            "usage: herbert-gpt-oss-vulkan MODEL DEVICE IDS CTX NEW_TOKENS [LOGITS_F32]".into(),
        );
    };
    if rest.len() > 1 {
        return Err("unexpected extra arguments".into());
    }
    let tokenizer = tokenizers::Tokenizer::from_file(Path::new(path).join("tokenizer.json"))
        .map_err(|error| error.to_string())?;
    let tokens: Vec<u32> = if let Some(file) = ids.strip_prefix('@') {
        let prompt = std::fs::read_to_string(file)?;
        tokenizer
            .encode(prompt, false)
            .map_err(|error| error.to_string())?
            .get_ids()
            .to_vec()
    } else {
        ids.split(',')
            .map(str::parse)
            .collect::<std::result::Result<_, _>>()?
    };
    let ctx: u32 = ctx.parse()?;
    let generate: u32 = generate.parse()?;
    if tokens.len() as u64 + u64::from(generate.saturating_sub(1)) > u64::from(ctx) {
        return Err("prompt and generation exceed context".into());
    }
    let loaded = Instant::now();
    let mut engine = Engine::load(Path::new(path), device, ctx)?;
    let load_seconds = loaded.elapsed().as_secs_f64();
    let rounds = std::env::var("HERBERT_GPT_OSS_ROUNDS")
        .ok()
        .map(|n| n.parse::<u32>())
        .transpose()?
        .unwrap_or(1);
    if rounds == 0 {
        return Err("measurement rounds must be positive".into());
    }
    let teacher = std::env::var("HERBERT_GPT_OSS_REPLAY_IDS")
        .ok()
        .map(|ids| {
            ids.split(',')
                .map(str::parse::<u32>)
                .collect::<std::result::Result<Vec<_>, _>>()
        })
        .transpose()?;
    if let Some(ids) = &teacher {
        if ids.len() != generate.saturating_sub(1) as usize || ids.iter().any(|&v| v >= 201088) {
            return Err("replay needs exactly n_predict - 1 valid GPT-OSS IDs".into());
        }
    }
    let mut trace = std::env::var_os("HERBERT_GPT_OSS_LOGITS_TRACE")
        .map(std::fs::File::create_new)
        .transpose()?;
    for trial in 1..=rounds {
        engine.reset();
        let start = Instant::now();
        let mut logits = engine.forward(&tokens)?;
        let prefill_seconds = start.elapsed().as_secs_f64();
        let top = sample(&logits)?;
        if let Some(file) = rest.first().filter(|_| trial == 1) {
            let bytes: Vec<_> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(file, bytes)?;
        }
        let mut generated = Vec::new();
        let ignore_eos = std::env::var_os("HERBERT_GPT_OSS_IGNORE_EOS").is_some();
        let mut decode_seconds = 0.;
        let mut decode_steps = 0;
        for step in 0..generate {
            if trial == 1 {
                if let Some(output) = &mut trace {
                    use std::io::Write;
                    let bytes: Vec<_> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
                    output.write_all(&bytes)?;
                }
            }
            let id = logits
                .iter()
                .enumerate()
                .filter(|(id, _)| !ignore_eos || !matches!(id, 199999 | 200002 | 200012))
                .max_by(|(ai, a), (bi, b)| a.total_cmp(b).then(bi.cmp(ai)))
                .ok_or("empty logits")?
                .0 as u32;
            generated.push(id);
            if (!ignore_eos && matches!(id, 199999 | 200002 | 200012)) || step + 1 == generate {
                break;
            }
            let start = Instant::now();
            let context_id = teacher.as_ref().map_or(id, |ids| ids[step as usize]);
            logits = engine.forward(&[context_id])?;
            decode_seconds += start.elapsed().as_secs_f64();
            decode_steps += 1;
            if logits.iter().any(|x| !x.is_finite()) {
                return Err("GPT-OSS returned nonfinite logits".into());
            }
        }
        let decoded = tokenizer
            .decode(&generated, false)
            .map_err(|error| error.to_string())?;
        println!(
            "{}",
            serde_json::json!({
                "load_seconds":load_seconds,
            "trial":trial,
                "prompt_tokens":tokens.len(),
            "prompt_ids":tokens,
                "prefill_seconds":prefill_seconds,
                "decode_steps":decode_steps,
                "decode_seconds":decode_seconds,
                "generated_ids":generated,
                "replay_context_ids":teacher,
                "text":decoded,
                "first_top20":top,
            })
        );
    }
    Ok(())
}
