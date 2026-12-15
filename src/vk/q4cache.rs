//! The cache of the Q4_0 copies of Gemma's text projections on disk (`--q4-cache FILE`): the bytes `quantize_q4` makes from the
//! bf16 checkpoint, written once at the load that builds them, read back by the next loads instead of quantising again (205 to
//! 381 s for E4B on the Core Ultra 7 258V laptop; the read is a copy). The bytes are the quantiser's, so the device gets
//! the same buffers, bit for bit, and the engine the same outputs.
//!
//! The file: every matrix's bytes (each at a multiple of 4 096), then a JSON footer (the quantiser, the fingerprint of the
//! checkpoint, per matrix its name, `n`, `k`, the scales' offset, where its bytes sit, the sums of squares of the weights and
//! of the error as f64 bits), its length (u64 LE) and the magic. Written to `FILE.partial` then renamed, so that a load cut
//! short leaves no half file under the name.
//!
//! The fingerprint hashes (FNV-1a 64) the quantiser's version, the list of matrices (names, shapes, the checkpoint's tensors
//! each joins), each tensor's size and 18 samples of its bytes (the first and last 4 KiB, 16 slices of 256 bytes between):
//! another checkpoint, another quantiser or another list of matrices finds the cache stale, and the load builds and rewrites
//! it. A checkpoint edited in place outside the samples would not be seen: the cache belongs to one checkpoint.

use crate::core::error::{HerbertError, Result};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Bumped whenever `quantize_q4` changes what it writes.
pub const QUANTIZER: &str = "q4_0 uvec4 nibbles, f16 d, least squares over the 15 candidates m/c; v1";
/// The int8 copies in the same files (Gemma's `weights.q8`): `quantize_q8` per block of 32 or per row, from the f16 halves of
/// the checkpoint's values. Bumped whenever it changes what it writes.
pub const QUANTIZER_Q8_BLOCK: &str = "int8 offset-binary, per block of 32 along k, f16 scale max|w|/127, from f16; v1";
pub const QUANTIZER_Q8_ROW: &str = "int8 offset-binary, per row, f16 scale max|w|/127, from f16; v1";
const MAGIC: &[u8; 8] = b"HVKQ4C01";
const ALIGN: u64 = 4096;

/// One matrix of the cache, as the footer lists it.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Entry {
    pub name: String,
    pub n: usize,
    pub k: usize,
    /// The scales' offset in the bytes.
    pub so: u64,
    pub offset: u64,
    pub len: u64,
    /// `f64::to_bits` of the sums of squares of the weights and of the error.
    pub ss_w: u64,
    pub ss_e: u64,
}

#[derive(Serialize, Deserialize)]
struct Footer {
    quantizer: String,
    fingerprint: String,
    matrices: Vec<Entry>,
}

struct Fnv(u64);

impl Fnv {
    fn new() -> Fnv {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
    fn eat(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    fn num(&mut self, v: u64) {
        self.eat(&v.to_le_bytes());
    }
}

/// The fingerprint of the matrices to quantise: `mats` lists per matrix its name, its tensors (name and bf16 bytes) and its
/// shape `n × k`.
pub fn fingerprint(mats: &[(String, Vec<(String, &[u8])>, usize, usize)]) -> String {
    fingerprint_for(QUANTIZER, mats)
}

/// [`fingerprint`] for the copies of `quantizer`.
pub fn fingerprint_for(quantizer: &str, mats: &[(String, Vec<(String, &[u8])>, usize, usize)]) -> String {
    let mut h = Fnv::new();
    h.eat(quantizer.as_bytes());
    h.num(mats.len() as u64);
    for (name, parts, n, k) in mats {
        h.eat(name.as_bytes());
        h.num(*n as u64);
        h.num(*k as u64);
        for (t, raw) in parts {
            h.eat(t.as_bytes());
            h.num(raw.len() as u64);
            let edge = raw.len().min(4096);
            h.eat(&raw[..edge]);
            h.eat(&raw[raw.len() - edge..]);
            for i in 1..=16 {
                let at = (raw.len() / 17 * i).min(raw.len().saturating_sub(256));
                h.eat(&raw[at..(at + 256).min(raw.len())]);
            }
        }
    }
    format!("{:016x}", h.0)
}

/// A cache read back: the file mapped, its matrices by name.
pub struct Q4Cache {
    map: Mmap,
    mats: HashMap<String, Entry>,
}

/// Why a file is not a usable cache (`open`'s `Ok(Err(..))`).
pub type Stale = String;

impl Q4Cache {
    /// The cache at `path` if it was written for `fingerprint`: `Ok(Ok(cache))`; `Ok(Err(why))` when the file is not one or was
    /// made for something else; `Err` when it cannot be read.
    pub fn open(path: &Path, fingerprint: &str) -> Result<std::result::Result<Q4Cache, Stale>> {
        Q4Cache::open_for(path, fingerprint, QUANTIZER)
    }

    /// [`Q4Cache::open`] for the copies of `quantizer`.
    pub fn open_for(path: &Path, fingerprint: &str, quantizer: &str) -> Result<std::result::Result<Q4Cache, Stale>> {
        let file = std::fs::File::open(path)?;
        // SAFETY: read-only mapping of a file only this process writes (to `.partial`, renamed once complete).
        let map = unsafe { Mmap::map(&file) }?;
        let len = map.len() as u64;
        if len < 16 || &map[map.len() - 8..] != MAGIC {
            return Ok(Err("not a Q4 cache (magic)".into()));
        }
        let flen = u64::from_le_bytes(map[map.len() - 16..map.len() - 8].try_into().unwrap());
        if flen + 16 > len {
            return Ok(Err("footer past the start".into()));
        }
        let footer: Footer = match serde_json::from_slice(&map[(len - 16 - flen) as usize..(len - 16) as usize]) {
            Ok(f) => f,
            Err(e) => return Ok(Err(format!("footer: {e}"))),
        };
        if footer.quantizer != quantizer {
            return Ok(Err(format!("another quantiser ({})", footer.quantizer)));
        }
        if footer.fingerprint != fingerprint {
            return Ok(Err(format!("another checkpoint or list of matrices (fingerprint {} against {fingerprint})", footer.fingerprint)));
        }
        let mut mats = HashMap::new();
        for e in footer.matrices {
            if e.offset + e.len > len - 16 - flen || e.so > e.len {
                return Ok(Err(format!("{}: bytes past the data", e.name)));
            }
            mats.insert(e.name.clone(), e);
        }
        Ok(Ok(Q4Cache { map, mats }))
    }

    /// Matrix `name`'s bytes, scales' offset and sums of squares, if the cache holds it at shape `n × k`.
    pub fn get(&self, name: &str, n: usize, k: usize) -> Option<(&[u8], u64, f64, f64)> {
        let e = self.mats.get(name)?;
        if e.n != n || e.k != k {
            return None;
        }
        Some((&self.map[e.offset as usize..(e.offset + e.len) as usize], e.so, f64::from_bits(e.ss_w), f64::from_bits(e.ss_e)))
    }

    pub fn len(&self) -> usize {
        self.mats.len()
    }

    pub fn is_empty(&self) -> bool {
        self.mats.is_empty()
    }
}

/// A cache being written, matrix after matrix, to `path.partial`.
pub struct Writer {
    file: std::io::BufWriter<std::fs::File>,
    partial: PathBuf,
    path: PathBuf,
    pos: u64,
    mats: Vec<Entry>,
}

impl Writer {
    pub fn create(path: &Path) -> Result<Writer> {
        let mut partial = path.as_os_str().to_owned();
        partial.push(".partial");
        let partial = PathBuf::from(partial);
        let file = std::fs::File::create(&partial)?;
        Ok(Writer { file: std::io::BufWriter::with_capacity(8 << 20, file), partial, path: path.to_path_buf(), pos: 0, mats: Vec::new() })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add(&mut self, name: &str, n: usize, k: usize, so: u64, ss_w: f64, ss_e: f64, bytes: &[u8]) -> Result<()> {
        let at = self.pos.next_multiple_of(ALIGN);
        self.file.write_all(&vec![0u8; (at - self.pos) as usize])?;
        self.file.write_all(bytes)?;
        self.pos = at + bytes.len() as u64;
        self.mats.push(Entry { name: name.to_string(), n, k, so, offset: at, len: bytes.len() as u64, ss_w: ss_w.to_bits(), ss_e: ss_e.to_bits() });
        Ok(())
    }

    /// The footer written, the file synced and renamed to its name: the bytes written.
    pub fn finish(self, fingerprint: &str) -> Result<u64> {
        self.finish_for(fingerprint, QUANTIZER)
    }

    /// [`Writer::finish`] for the copies of `quantizer`.
    pub fn finish_for(mut self, fingerprint: &str, quantizer: &str) -> Result<u64> {
        let footer = serde_json::to_vec(&Footer { quantizer: quantizer.into(), fingerprint: fingerprint.into(), matrices: std::mem::take(&mut self.mats) })?;
        self.file.write_all(&footer)?;
        self.file.write_all(&(footer.len() as u64).to_le_bytes())?;
        self.file.write_all(MAGIC)?;
        let file = self.file.into_inner().map_err(|e| HerbertError::Io(e.into_error()))?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&self.partial, &self.path)?;
        Ok(self.pos + footer.len() as u64 + 16)
    }

    /// A write that failed: the partial file removed.
    pub fn abandon(self) {
        let partial = self.partial.clone();
        drop(self.file);
        let _ = std::fs::remove_file(partial);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cache_reads_back_what_was_written() {
        let dir = std::env::temp_dir().join(format!("herbert-vk-q4cache-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("c.bin");
        let raw_a: Vec<u8> = (0..70_000u32).map(|i| (i * 7 + 3) as u8).collect();
        let raw_b: Vec<u8> = (0..5_000u32).map(|i| (i * 13) as u8).collect();
        let mats = vec![("a".to_string(), vec![("t.a".to_string(), &raw_a[..])], 7, 5_000), ("b".to_string(), vec![("t.b".to_string(), &raw_b[..])], 1, 2_500)];
        let fp = fingerprint(&mats);
        let (qa, qb): (Vec<u8>, Vec<u8>) = ((0..12_345u32).map(|i| i as u8).collect(), (0..999u32).map(|i| (i ^ 0x5a) as u8).collect());
        let mut w = Writer::create(&path).unwrap();
        w.add("a", 7, 5_000, 12_288, 1.25, 1e-7, &qa).unwrap();
        w.add("b", 1, 2_500, 768, 3.5, f64::MIN_POSITIVE, &qb).unwrap();
        w.finish(&fp).unwrap();
        let c = Q4Cache::open(&path, &fp).unwrap().unwrap();
        assert_eq!(c.len(), 2);
        assert_eq!(c.get("a", 7, 5_000), Some((&qa[..], 12_288, 1.25, 1e-7)));
        assert_eq!(c.get("b", 1, 2_500), Some((&qb[..], 768, 3.5, f64::MIN_POSITIVE)));
        assert!(c.get("a", 7, 4_999).is_none());
        // Written for one quantiser, stale for another.
        assert!(Q4Cache::open_for(&path, &fp, QUANTIZER_Q8_ROW).unwrap().is_err());
        // One sampled byte of a tensor changed: another fingerprint, the cache is stale.
        let mut raw_c = raw_a.clone();
        raw_c[0] ^= 1;
        let other = fingerprint(&[("a".to_string(), vec![("t.a".to_string(), &raw_c[..])], 7, 5_000), mats[1].clone()]);
        assert_ne!(other, fp);
        assert!(Q4Cache::open(&path, &other).unwrap().is_err());
        drop(c);
        std::fs::write(&path, b"not a cache at all").unwrap();
        assert!(Q4Cache::open(&path, &fp).unwrap().is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
