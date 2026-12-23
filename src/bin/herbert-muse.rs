//! Single session launcher for Muse Glimmer 1.5 30B.
use herbert_vk::{
    core::{
        half16,
        sampler::{Sampler, Sampling},
    },
    model::muse::{Checkpoint, H, IMAGE, LIMIT, VIDEO, VOCAB},
    vk::{
        context::Gpu,
        muse::{encode, Decoder, Frame},
    },
};
use serde_json::{json, Value};
use std::{
    error::Error,
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Instant,
};
use tokenizers::Tokenizer;
type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const HELP: &str =
    "herbert-muse MODEL (--ask TEXT | --messages FILE.json | --raw TEXT | --ids 1,2,...)
  [--system TEXT] [--image FILE]... [--video FILE]... [--reasoning-effort low|medium|high|xhigh]
  [--tools FILE.json] [--response-format FILE.json] [--date YYYY-MM-DD] [--direct]
  [--device amd] [--ctx N] [--kv-f32] [--max-tokens N] [--temperature T] [--top-k K] [--top-p P] [--seed N]
  [--dump-logits PATH] [--dump-features PATH] [--json] [--prepare-only | --check | --vision-only]";

#[derive(Default)]
struct Prompt {
    ask: Option<String>,
    system: Option<String>,
    messages: Option<String>,
    tools: Option<String>,
    format: Option<String>,
    effort: Option<String>,
    date: Option<String>,
    image: Vec<String>,
    video: Vec<String>,
    parts: Vec<Value>,
    direct: bool,
    raw: Option<String>,
    ids: Option<Vec<u32>>,
}
fn input(dir: &Path, t: &Tokenizer, p: Prompt) -> Result<(Vec<u32>, Vec<Frame>)> {
    if [
        p.ask.is_some(),
        p.messages.is_some(),
        p.raw.is_some(),
        p.ids.is_some(),
    ]
    .into_iter()
    .filter(|x| *x)
    .count()
        != 1
    {
        return Err(HELP.into());
    }
    if p.raw.is_some() || p.ids.is_some() {
        if !p.parts.is_empty()
            || p.direct
            || p.system.is_some()
            || p.tools.is_some()
            || p.format.is_some()
        {
            return Err("raw input cannot be combined with chat formatting or media".into());
        }
        let ids = if let Some(ids) = p.ids {
            ids
        } else {
            t.encode(p.raw.unwrap(), false)?.get_ids().to_vec()
        };
        return Ok((ids, vec![]));
    }
    let messages = if let Some(messages) = p.messages {
        if p.system.is_some() || !serde_json::from_str::<Value>(&messages)?.is_array() {
            return Err("--messages must be an array including any system message".into());
        }
        Value::String(messages)
    } else {
        let mut messages = vec![];
        if let Some(s) = p.system {
            messages.push(json!({"role":"system","content":s}));
        }
        let mut content = p.parts;
        content.push(json!({"type":"text","text":p.ask.unwrap()}));
        messages.push(json!({"role":"user","content":content}));
        Value::Array(messages)
    };
    let mut context = json!({"messages":messages,"tools":p.tools,"response_format":p.format});
    if let Some(s) = p.effort {
        context["reasoning_effort"] = json!(s);
    }
    if let Some(s) = p.date {
        context["current_date"] = json!(s);
    }
    let args = json!({"context":context,"template":fs::read_to_string(dir.join("chat_template.jinja"))?,
        "image":p.image,"video":p.video});
    let mut child = Command::new(std::env::var("MUSE_PYTHON").unwrap_or_else(|_| "python3".into()))
        .args(["-c", include_str!("../vk/muse/input.py")])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    serde_json::to_writer(child.stdin.take().unwrap(), &args)?;
    let result = child.wait_with_output()?;
    if !result.status.success() {
        return Err("Muse input preparation failed".into());
    }
    let mut parts = result.stdout.splitn(2, |&x| x == b'\n');
    let meta = parts.next().unwrap();
    let mut data = parts.next().ok_or("missing input metadata")?;
    let (mut text, grids): (String, Vec<[u32; 2]>) = serde_json::from_slice(meta)?;
    if p.direct {
        text.push_str(" to=user<|message|>");
    }
    let ids = t.encode(text, false)?.get_ids().to_vec();
    let mut frames = vec![];
    for [height, width] in grids {
        let (block, rest) = data
            .split_at_checked((height * width * 1176) as usize)
            .ok_or("truncated pixels")?;
        let patches = block.iter().map(|&v| v as f32 * (2. / 255.) - 1.).collect();
        frames.push(Frame {
            height,
            width,
            patches,
        });
        data = rest;
    }
    if !data.is_empty() {
        return Err("excess pixels".into());
    }
    Ok((ids, frames))
}

fn dump(path: &str, values: &[f32]) -> Result<()> {
    let mut file = std::io::BufWriter::new(fs::File::create_new(path)?);
    for v in values {
        file.write_all(&v.to_le_bytes())?;
    }
    file.flush()?;
    Ok(())
}
fn read_json(path: String) -> Result<String> {
    // Keep insertion order in caller-provided tool schemas and arguments.
    Ok(fs::read_to_string(path)?)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let Some(dir) = args.next() else {
        return Err(HELP.into());
    };
    if dir == "--help" {
        println!("{HELP}");
        return Ok(());
    }
    let dir = PathBuf::from(dir);
    let mut p = Prompt::default();
    let mut sample = Sampling {
        temperature: 1.,
        top_p: 0.95,
        top_k: 64,
        min_p: 0.,
        seed: 1,
    };
    let (mut max, mut ctx) = (256u32, None);
    let mut kv_f32 = false;
    let (mut device, mut logits_path, mut features_path) = (None, None, None);
    let (mut json_out, mut check, mut prepare, mut vision_only) = (false, false, false, false);
    while let Some(opt) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("missing value for {opt}"))
        };
        match opt.as_str() {
            "--ask" => p.ask = Some(value()?),
            "--system" => p.system = Some(value()?),
            "--messages" => p.messages = Some(read_json(value()?)?),
            "--tools" => p.tools = Some(read_json(value()?)?),
            "--response-format" => p.format = Some(read_json(value()?)?),
            "--reasoning-effort" => p.effort = Some(value()?),
            "--date" => p.date = Some(value()?),
            "--direct" => p.direct = true,
            "--raw" => p.raw = Some(value()?),
            "--ids" => {
                p.ids = Some(
                    value()?
                        .split(',')
                        .map(str::parse)
                        .collect::<std::result::Result<_, _>>()?,
                )
            }
            "--image" | "--video" => {
                let path = value()?;
                if !Path::new(&path).is_file() {
                    return Err(format!("media file not found: {path}").into());
                }
                p.parts.push(json!({"type":&opt[2..]}));
                if opt == "--image" {
                    p.image.push(path)
                } else {
                    p.video.push(path)
                }
            }
            "--device" => device = Some(value()?),
            "--max-tokens" => max = value()?.parse()?,
            "--ctx" => ctx = Some(value()?.parse::<u32>()?),
            "--kv-f32" => kv_f32 = true,
            "--temperature" => sample.temperature = value()?.parse()?,
            "--top-p" => sample.top_p = value()?.parse()?,
            "--top-k" => sample.top_k = value()?.parse()?,
            "--seed" => sample.seed = value()?.parse()?,
            "--dump-logits" => logits_path = Some(value()?),
            "--dump-features" => features_path = Some(value()?),
            "--json" => json_out = true,
            "--prepare-only" => prepare = true,
            "--check" => check = true,
            "--vision-only" => vision_only = true,
            _ => return Err(format!("unknown option {opt}\n{HELP}").into()),
        }
    }
    if check {
        let cp = Checkpoint::open(&dir)?;
        if let Some((q4, q8)) = cp.hybrid_counts() {
            println!("1436 tensors validated, {q4} Q4 and {q8} Q8 affine matrices");
        } else {
            println!("1436 tensors validated, {} Q4 layers", cp.packed_layers());
        }
        return Ok(());
    }
    let t = Tokenizer::from_file(dir.join("tokenizer.json"))?;
    let chat = p.raw.is_none() && p.ids.is_none() && !p.direct;
    let (ids, frames) = input(&dir, &t, p)?;
    let size = ids.len() as u64 + max as u64;
    let ctx = ctx.unwrap_or(size.min(LIMIT as u64) as u32);
    let visual = frames.iter().map(|f| f.width * f.height / 4).sum::<u32>();
    if size > ctx as u64
        || ctx > LIMIT
        || ids.is_empty()
        || ids.iter().any(|&v| v >= VOCAB)
        || ids.iter().filter(|&&id| id == IMAGE || id == VIDEO).count() != visual as usize
    {
        return Err("invalid prompt, media placeholders or context length".into());
    }
    if !sample.temperature.is_finite()
        || sample.temperature < 0.
        || !(0.0..=1.0).contains(&sample.top_p)
    {
        return Err("invalid sampling options".into());
    }
    if prepare {
        println!(
            "{}",
            json!({"ids":ids,"visual_tokens":visual,"frames":frames.len()})
        );
        return Ok(());
    }
    let start = Instant::now();
    let cp = if vision_only {
        Checkpoint::vision_only(&dir)?
    } else {
        Checkpoint::open(&dir)?
    };
    let gpu = Gpu::open(device.as_deref(), Some(32))?;
    eprintln!(
        "{} · {} · {} prompt tokens · {} visual",
        gpu.name,
        cp.hybrid_counts().map_or_else(
            || format!("{} Q4 layers", cp.packed_layers()),
            |(x, y)| format!("{x} Q4 + {y} Q8 matrices")
        ),
        ids.len(),
        visual
    );
    let features = encode(&gpu, &cp, &frames)?;
    drop(frames);
    if let Some(file) = features_path {
        dump(&file, &features)?;
    }
    if vision_only {
        println!(
            "{} visual tokens in {:.3}s",
            features.len() / H as usize,
            start.elapsed().as_secs_f64()
        );
        return Ok(());
    }
    let mut engine = Decoder::with_kv(&gpu, &cp, ctx, kv_f32)?;
    let load = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let mut scores = engine.forward(&ids, &features)?;
    let prefill = start.elapsed().as_secs_f64();
    if let Some(file) = logits_path {
        dump(&file, &scores)?;
    }
    let mut sampler = Sampler::new(sample);
    let mut tokens = vec![];
    let start = Instant::now();
    for i in 0..max {
        let best = scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        let id = if sample.is_greedy() {
            best
        } else {
            sampler.choose(
                best,
                &scores
                    .iter()
                    .copied()
                    .map(half16::from_f32)
                    .collect::<Vec<_>>(),
            )
        };
        tokens.push(id);
        if matches!(id, 200001 | 200008) || i + 1 == max {
            break;
        }
        scores = engine.forward(&[id], &[])?;
    }
    let decode = start.elapsed().as_secs_f64();
    let text = t.decode(&tokens, false)?;
    let answer = if chat {
        text.rsplit_once("to=user<|message|>")
            .map(|(_, x)| x)
            .unwrap_or("")
    } else {
        &text
    };
    let answer = answer
        .trim_end_matches("<|eot|>")
        .trim_end_matches("<|end_of_text|>");
    if json_out {
        println!(
            "{}",
            json!({"text":answer,"output":text,"ids":tokens,"input_tokens":ids.len(),"visual_tokens":visual,
            "load_s":load,"prefill_s":prefill,"decode_s":decode})
        );
    } else {
        if answer.is_empty() && max > 0 {
            eprintln!("No final response. Use --json to inspect the generated messages.");
        }
        println!("{answer}");
        eprintln!(
            "load + vision {load:.3}s, prefill {prefill:.3}s, decode {decode:.3}s, {} tokens",
            tokens.len()
        );
    }
    Ok(())
}
