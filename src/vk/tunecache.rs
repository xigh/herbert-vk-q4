//! The cache of the load-time autotune's choices on disk (the warm-up measures
//! quels sont les kernels à utiliser pour vraiment les instancier [...] statiquement au démarrage »): what a load measured,
//! kept as `--tune` keys under the description of everything the measurement depends on (the executable's bytes, the device
//! and its driver, the model's configuration, the capacity, the tuning it started from), read back by the next loads, which
//! then build their pipelines once, measured. One file holds one entry per description (several models, contexts, builds).
//! The layout and the atomic write are [`super::gemmcache`]'s.

use serde::{Deserialize, Serialize};
use std::path::Path;

/// Bumped whenever the file's layout changes.
const FORMAT: u32 = 1;

#[derive(Serialize, Deserialize, Clone)]
struct Entry {
    /// FNV-1a 64 of `desc`, for the eye.
    key: String,
    desc: String,
    /// The choices, as `--tune` keys.
    tune: Vec<String>,
    /// What was measured, for the eye (candidates and times).
    measured: String,
    /// Seconds the measurement took.
    measured_s: f64,
}

#[derive(Serialize, Deserialize, Default)]
struct CacheFile {
    format: u32,
    entries: Vec<Entry>,
}

/// The key a description is filed under.
pub fn key(desc: &str) -> String {
    format!("{:016x}", super::gemmcache::fnv64(desc.as_bytes()))
}

fn read(path: &Path) -> CacheFile {
    match std::fs::read(path) {
        Ok(bytes) => match serde_json::from_slice::<CacheFile>(&bytes) {
            Ok(f) if f.format == FORMAT => f,
            Ok(f) => {
                eprintln!("[tunecache] {}: format {} (this build reads {FORMAT}): ignored", path.display(), f.format);
                CacheFile::default()
            }
            Err(e) => {
                eprintln!("[tunecache] {}: {e}: ignored", path.display());
                CacheFile::default()
            }
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => CacheFile::default(),
        Err(e) => {
            eprintln!("[tunecache] {}: {e}: ignored", path.display());
            CacheFile::default()
        }
    }
}

/// The choices filed under `desc`, if any.
pub fn lookup(path: &Path, desc: &str) -> Option<Vec<String>> {
    read(path).entries.into_iter().find(|e| e.desc == desc).map(|e| e.tune)
}

/// File `tune` under `desc` (replacing an entry of the same description); an error is reported and otherwise ignored.
pub fn store(path: &Path, desc: &str, tune: &[String], measured: &str, measured_s: f64) {
    let mut f = read(path);
    f.format = FORMAT;
    f.entries.retain(|e| e.desc != desc);
    f.entries.push(Entry { key: key(desc), desc: desc.to_string(), tune: tune.to_vec(), measured: measured.to_string(), measured_s });
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let tmp = path.with_file_name(format!("{}.partial-{}", path.file_name().map(|s| s.to_string_lossy()).unwrap_or_default(), std::process::id()));
    let res = serde_json::to_vec_pretty(&f).map_err(std::io::Error::other).and_then(|bytes| std::fs::write(&tmp, bytes)).and_then(|_| std::fs::rename(&tmp, path));
    match res {
        Ok(()) => eprintln!("[tunecache] {} written (key {}, {} entries)", path.display(), key(desc), f.entries.len()),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            eprintln!("[tunecache] {}: {e}: not written", path.display());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tune_cache_reads_back_what_was_written() {
        let dir = std::env::temp_dir().join(format!("herbert-tunecache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("autotune.json");
        let _ = std::fs::remove_file(&path);
        assert_eq!(lookup(&path, "a"), None);
        let a = vec!["sdpa.split=32".to_string(), "sdpa.gq=4".to_string()];
        store(&path, "a", &a, "measured", 1.0);
        store(&path, "b", &["sdpa.split=16".to_string()], "", 2.0);
        assert_eq!(lookup(&path, "a"), Some(a.clone()));
        store(&path, "a", &["sdpa.split=64".to_string()], "", 3.0);
        assert_eq!(lookup(&path, "a"), Some(vec!["sdpa.split=64".to_string()]));
        assert_eq!(lookup(&path, "b"), Some(vec!["sdpa.split=16".to_string()]));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
