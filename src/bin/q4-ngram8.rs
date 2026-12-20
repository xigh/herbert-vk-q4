//! Prepare the Qwen4 PLE table from the user's local checkpoint in a new directory.
use herbert_vk::{core::config::Config, vk::ngram8};
use std::{env, fs, path::PathBuf};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [model, dest] = args.as_slice() else {
        return Err("Usage: q4-ngram8 MODEL_DIR NEW_OUTPUT_DIRECTORY".into());
    };
    let dir = PathBuf::from(model);
    let q = Config::from_file(&dir.join("config.json"))?
        .qwen4
        .ok_or("expected Qwen4")?;
    let src = q
        .ple_layers
        .iter()
        .enumerate()
        .map(|(i, &layer)| ngram8::Source::read(&dir, layer, i))
        .collect::<Result<Vec<_>, _>>()?;
    if src.is_empty() {
        return Err("no PLE tables".into());
    }
    let output = PathBuf::from(dest);
    fs::create_dir(&output)?;
    let path = output.join(ngram8::FILE_NAME);
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    ngram8::write(&dir, &src, &path, threads, |line| eprintln!("{line}"))?;
    println!("{}", path.display());
    Ok(())
}
