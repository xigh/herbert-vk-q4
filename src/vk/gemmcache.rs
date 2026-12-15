//! The cache of the `gemm.auto` measurements on disk (`--gemm-cache FILE`): the prefill GEMM picked per projection shape and
//! class of block ([`crate::vk::tuning::Tuning::gemm_pick`]), written by the load that measured them, read back by the next
//! loads instead of timing every candidate again (53 s of the 70 s of a load of E4B on the Arc 140V of a Core Ultra 7 258V laptop).
//!
//! A measurement is kept under the description of everything it depends on: the format, the running executable (its bytes
//! hashed: another build, another set of kernels), the device and its driver (name, ids, version, the pipeline cache's UUID,
//! the features the engine reads), the tuning the measurement starts from (every key, the picks aside), the projection
//! shapes, the classes of block and their rows, the candidates. A load whose description is not in the file measures and
//! adds its own; the file holds one entry per description, so the loads of several models, contexts or builds share it.
//!
//! What the cache fixes: the measured times vary from one load to the next, and so, near a tie, does the pick (on the laptop a
//! load picked 42242 / 22242 where the others had kept the default 22222, the outputs the same). The cache keeps the first
//! measurement's picks for as long as the description matches: to measure again, delete the file (or the entry) or run
//! without `--gemm-cache`.
//!
//! Written to `FILE.partial-PID` then renamed, so that a load cut short leaves no half file; a file that does not parse is
//! treated as empty (and replaced at the next write); an error reading or writing is a warning, the load goes on.

use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::OnceLock;

/// Bumped whenever the file's layout or the description's fields change.
const FORMAT: u32 = 1;

/// The picks of one measurement: `(K, N, class, pick)` as [`crate::vk::tuning::Tuning::gemm_pick`].
pub type Picks = Vec<(u32, u32, u8, u32)>;

#[derive(Serialize, Deserialize, Clone)]
struct Entry {
    /// FNV-1a 64 of `desc`, for the eye.
    key: String,
    desc: String,
    picks: Picks,
    /// Seconds the measurement took.
    measured_s: f64,
}

#[derive(Serialize, Deserialize, Default)]
struct CacheFile {
    format: u32,
    entries: Vec<Entry>,
}

pub fn fnv64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// FNV-1a 64 of the running executable's bytes, once per process; `None` when it cannot be read (no cache then).
pub fn executable() -> Option<&'static str> {
    static EXE: OnceLock<Option<String>> = OnceLock::new();
    EXE.get_or_init(|| {
        let path = std::env::current_exe().ok()?;
        let bytes = std::fs::read(&path).ok()?;
        Some(format!("{:016x} ({} bytes)", fnv64(&bytes), bytes.len()))
    })
    .as_deref()
}

/// The key the description is filed under.
pub fn key(desc: &str) -> String {
    format!("{:016x}", fnv64(desc.as_bytes()))
}

fn read(path: &Path) -> CacheFile {
    match std::fs::read(path) {
        Ok(bytes) => match serde_json::from_slice::<CacheFile>(&bytes) {
            Ok(f) if f.format == FORMAT => f,
            Ok(f) => {
                eprintln!("[gemmcache] {}: format {} (this build reads {FORMAT}): ignored", path.display(), f.format);
                CacheFile::default()
            }
            Err(e) => {
                eprintln!("[gemmcache] {}: {e}: ignored", path.display());
                CacheFile::default()
            }
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => CacheFile::default(),
        Err(e) => {
            eprintln!("[gemmcache] {}: {e}: ignored", path.display());
            CacheFile::default()
        }
    }
}

/// The picks filed under `desc`, if any.
pub fn lookup(path: &Path, desc: &str) -> Option<Picks> {
    read(path).entries.into_iter().find(|e| e.desc == desc).map(|e| e.picks)
}

/// File `picks` under `desc` (replacing an entry of the same description); an error is reported and otherwise ignored.
pub fn store(path: &Path, desc: &str, picks: &Picks, measured_s: f64) {
    let mut f = read(path);
    f.format = FORMAT;
    f.entries.retain(|e| e.desc != desc);
    f.entries.push(Entry { key: key(desc), desc: desc.to_string(), picks: picks.clone(), measured_s });
    let tmp = path.with_file_name(format!("{}.partial-{}", path.file_name().map(|s| s.to_string_lossy()).unwrap_or_default(), std::process::id()));
    let res = serde_json::to_vec_pretty(&f).map_err(std::io::Error::other).and_then(|bytes| std::fs::write(&tmp, bytes)).and_then(|_| std::fs::rename(&tmp, path));
    match res {
        Ok(()) => eprintln!("[gemmcache] {} written (key {}, {} entries)", path.display(), key(desc), f.entries.len()),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            eprintln!("[gemmcache] {}: {e}: not written", path.display());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gemm_cache_reads_back_what_was_written() {
        let dir = std::env::temp_dir().join(format!("herbert-gemmcache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("gemm.json");
        let _ = std::fs::remove_file(&path);
        assert_eq!(lookup(&path, "a"), None);
        let a: Picks = vec![(2560, 3072, 0, 42242), (2560, 256, 1, 22242)];
        let b: Picks = vec![(2560, 3072, 0, 22222)];
        store(&path, "a", &a, 1.0);
        store(&path, "b", &b, 2.0);
        assert_eq!(lookup(&path, "a"), Some(a.clone()));
        assert_eq!(lookup(&path, "b"), Some(b.clone()));
        // The same description replaces its entry.
        store(&path, "a", &b, 3.0);
        assert_eq!(lookup(&path, "a"), Some(b.clone()));
        assert_eq!(read(&path).entries.len(), 2);
        // A file that does not parse reads as empty and is replaced.
        std::fs::write(&path, b"{not json").unwrap();
        assert_eq!(lookup(&path, "a"), None);
        store(&path, "a", &a, 1.0);
        assert_eq!(lookup(&path, "a"), Some(a));
        assert!(executable().is_some());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
