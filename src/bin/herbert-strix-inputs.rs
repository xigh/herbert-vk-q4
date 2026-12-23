//! Generate deterministic synthetic inputs from the checkpoint's own tokenizer.
use serde_json::json;
use std::{env, error::Error, fs::File, io::Write};
use tokenizers::Tokenizer;

const TEXTS: [&str; 2] = [
    "Le laboratoire compare des parcours de données identiques sur deux GPU. Pour chaque série, on relève la température, le temps de calcul et la taille des buffers. ",
    "Each test starts from a fixed input. The reference checks every result before the script compares elapsed times and writes the measured values to an archive. ",
];

fn fixed_ids(tokenizer: &Tokenizer, text: &str, len: usize) -> tokenizers::Result<Vec<u32>> {
    let mut repeats = 1;
    loop {
        // Encode the whole repeated text so the tokenizer handles boundaries normally.
        let encoding = tokenizer.encode(text.repeat(repeats), false)?;
        let ids = encoding.get_ids();
        if ids.is_empty() {
            return Err("Tokenizer emitted no tokens for the fixture".into());
        }
        if ids.len() >= len {
            return Ok(ids[..len].to_vec());
        }
        repeats *= 2;
    }
}

fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    let args: Vec<String> = env::args().skip(1).collect();
    if !(3..=4).contains(&args.len()) {
        return Err(
            "Usage: herbert-strix-inputs qwen4|muse TOKENIZER.json NEW_OUTPUT.json [LENGTH]".into(),
        );
    }
    let default_len = match args[0].as_str() {
        "qwen4" => 8448,
        "muse" => 256,
        _ => return Err("Expected qwen4 or muse".into()),
    };
    let len = args
        .get(3)
        .map_or(Ok(default_len), |value| value.parse::<usize>())?;
    if !(1..=1_048_576).contains(&len) {
        return Err("Expected a positive length up to 1048576 tokens".into());
    }
    let tokenizer = Tokenizer::from_file(&args[1])?;
    let first = fixed_ids(&tokenizer, TEXTS[0], len)?;
    let value = if args[0] == "qwen4" {
        json!({"fr0": first, "wiki0": fixed_ids(&tokenizer, TEXTS[1], len)?})
    } else {
        json!({"frames": 0, "ids": first})
    };
    let mut out = File::create_new(&args[2])?;
    serde_json::to_writer(&mut out, &value)?;
    writeln!(out)?;
    Ok(())
}
