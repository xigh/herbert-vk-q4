//! Qwen4's n-gram table (the PLE's `ngram_embedding`, 41 GB of bf16 rows on Qwen4-35B-A3B) in int8: one file,
//! `ngram_int8.bin`, written once by `herbert-qwen4-ngram8` from the checkpoint's shards, then read in place (mapped) by
//! the engine, which turns each row it gathers back into its 16-bit format on the host: the kernels do not change.
//!
//! This file is the same in herbert-jit-q4 (`jit/ngram8.rs`) and herbert-vk-q4 (`vk/ngram8.rs`): std and serde_json only,
//! errors as `String`.
//!
//! The file, version 1 (integers little-endian):
//!
//! | bytes                  | what |
//! |------------------------|------|
//! | 0..8                   | `MAGIC` |
//! | 8..12                  | the version (`VERSION`) |
//! | 12..16                 | 0 |
//! | 16..24                 | `n`, the bytes of the JSON header |
//! | 24..24 + n             | the JSON header (below), padded with spaces up to a multiple of 4 096 |
//! | `offset`.. of a table  | `rows` records of `2 + dim` bytes: the row's scale (f16), then its `dim` values (int8) |
//!
//! A row `x` is stored as `s = f16(max|x| / 127)` (rounded to nearest even) and `q = clamp(round(x / s), ±127)` with the
//! scale as stored; it reads back as `q · s` (in f32, then rounded to the engine's 16-bit format). A row of zeros has
//! `s = 0`. The scale sits beside its values: a row is one read of 130 bytes (`dim` 128), one page of the mapping most
//! times, where a separate array of scales would cost a second page per row.
//!
//! The JSON header: `format`, `version`, `record` (the line above), and `tables`, one per PLE layer: `layer`, `ple_index`,
//! `rows`, `dim`, `record_bytes`, `offset`, `bytes`, `fingerprint`, the checkpoint's `multipliers`, `sizes` and `offsets`,
//! and its `shards` (`name`, `file`, `rows`, `first_row`).
//!
//! The fingerprint (FNV-1a 64, hex) is the checkpoint's as the engine sees it without opening a shard of n-gram rows:
//! the layer, its PLE index, the index's n-gram shard names with their files, in order, and the three int64 tables
//! (`layer_multipliers`, `ngram_heads_vocab_sizes`, `ngram_heads_offsets`). The shards that hold nothing but n-gram rows
//! (on Qwen4-35B-A3B, 38 GB in 10 of the 33 files) need not be there once the table is converted.

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// What this module returns: its errors are said in a `String`.
pub type Result<T> = std::result::Result<T, String>;

/// The file's name in the model's directory.
pub const FILE_NAME: &str = "ngram_int8.bin";
/// The Q4 table (`herbert-qwen4-ngramq`, codec `q4b32`) `ple.ngram=auto` looks for first in the model's directory.
pub const Q4_FILE_NAME: &str = "ngram_q4b32.bin";
/// The file's first 8 bytes.
pub const MAGIC: &[u8; 8] = b"HNGRAM8\n";
/// The version of the layout this module writes and reads.
pub const VERSION: u32 = 1;
const FORMAT: &str = "herbert-qwen4-ngram-int8";
const ALIGN: usize = 4096;
const PREFIX: usize = 24;

// ---------------------------------------------------------------------------------------------------------------------
// 16-bit floats.

/// f32 → IEEE f16, rounded to nearest even; beyond the range, infinity.
pub fn f16_from_f32(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        // Subnormal (or zero): the value in units of 2^-24.
        let shift = (14 - e) as u32;
        if shift > 24 {
            return sign;
        }
        let m = man | 0x80_0000;
        let half = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        let up = (rem > mid || (rem == mid && half & 1 == 1)) as u32;
        return sign | (half + up) as u16;
    }
    let half = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    let up = (rem > 0x1000 || (rem == 0x1000 && half & 1 == 1)) as u32;
    sign | (half + up) as u16
}

/// IEEE f16 → f32 (exact).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, m) => {
            // Subnormal: m · 2^-24.
            let v = m as f32 * (1.0 / 16_777_216.0);
            return if sign != 0 { -v } else { v };
        }
        (0x1f, 0) => sign | 0x7f80_0000,
        (0x1f, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// f32 → bf16, rounded to nearest even (the values here are finite).
pub fn bf16_from_f32(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

// ---------------------------------------------------------------------------------------------------------------------
// One row.

/// What quantising a row met: a row of zeros, a scale below f16's normal range (subnormal, still exact to its last bit),
/// a nonzero row whose scale rounds to 0 (its values read back as 0).
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct RowNote {
    /// Every value is 0.
    pub zero: bool,
    /// The scale is below f16's normal range.
    pub subnormal: bool,
    /// The row is not zero, its scale rounds to 0.
    pub underflow: bool,
}

/// The record of a bf16 row: its scale (f16, 2 bytes), then `x.len()` int8. `None` when a value is not finite.
pub fn quantize_row(x: &[u16], rec: &mut [u8]) -> Option<RowNote> {
    debug_assert_eq!(rec.len(), 2 + x.len());
    let mut max = 0f32;
    for &b in x {
        let v = f32::from_bits((b as u32) << 16);
        if !v.is_finite() {
            return None;
        }
        max = max.max(v.abs());
    }
    let h = f16_from_f32(max / 127.0);
    let s = f16_to_f32(h);
    rec[..2].copy_from_slice(&h.to_le_bytes());
    let mut note = RowNote { zero: max == 0.0, subnormal: h & 0x7c00 == 0 && h != 0, underflow: max > 0.0 && h == 0 };
    if !s.is_finite() {
        return None;
    }
    for (q, &b) in rec[2..].iter_mut().zip(x) {
        let v = f32::from_bits((b as u32) << 16);
        *q = if s == 0.0 { 0 } else { (v / s).round().clamp(-127.0, 127.0) as i8 as u8 };
    }
    if s == 0.0 && max > 0.0 {
        note.underflow = true;
    }
    Some(note)
}

/// The values of a record, `f(j, value)` for `j` in `0..dim`.
#[inline]
pub fn dequant_each(rec: &[u8], mut f: impl FnMut(usize, f32)) {
    let s = f16_to_f32(u16::from_le_bytes([rec[0], rec[1]]));
    for (j, &q) in rec[2..].iter().enumerate() {
        f(j, q as i8 as f32 * s);
    }
}

/// A record into bf16.
#[inline]
pub fn dequant_bf16(rec: &[u8], out: &mut [u16]) {
    dequant_each(rec, |j, v| out[j] = bf16_from_f32(v));
}

// ---------------------------------------------------------------------------------------------------------------------
// The checkpoint's side.

/// A safetensors file's header: per tensor `(dtype, shape, absolute byte range)`.
pub type Header = HashMap<String, (String, Vec<usize>, (u64, u64))>;

/// The header of a safetensors file, read (not mapped).
pub fn read_header(path: &Path) -> Result<Header> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut n = [0u8; 8];
    f.read_exact(&mut n).map_err(|e| format!("{}: {e}", path.display()))?;
    let n = u64::from_le_bytes(n);
    if n > 100 << 20 {
        return Err(format!("{}: a header of {n} bytes", path.display()));
    }
    let mut json = vec![0u8; n as usize];
    f.read_exact(&mut json).map_err(|e| format!("{}: {e}", path.display()))?;
    let v: serde_json::Value = serde_json::from_slice(&json).map_err(|e| format!("{}: {e}", path.display()))?;
    let base = 8 + n;
    let mut out = Header::new();
    for (k, t) in v.as_object().ok_or_else(|| format!("{}: header not an object", path.display()))? {
        if k == "__metadata__" {
            continue;
        }
        let dtype = t["dtype"].as_str().unwrap_or("").to_string();
        let shape = t["shape"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect()).unwrap_or_default();
        let o = &t["data_offsets"];
        let (a, b) = (o[0].as_u64().ok_or_else(|| format!("{k}: data_offsets"))?, o[1].as_u64().ok_or_else(|| format!("{k}: data_offsets"))?);
        out.insert(k.clone(), (dtype, shape, (base + a, base + b)));
    }
    Ok(out)
}

fn read_at(path: &Path, at: u64, buf: &mut [u8]) -> Result<()> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    f.seek(SeekFrom::Start(at)).map_err(|e| format!("{}: {e}", path.display()))?;
    f.read_exact(buf).map_err(|e| format!("{}: {e}", path.display()))
}

/// One shard of n-gram rows, from the index.
#[derive(Debug, Clone, PartialEq)]
pub struct ShardRef {
    /// The tensor's name in the index.
    pub name: String,
    /// The file of the checkpoint that holds it.
    pub file: String,
}

/// What the checkpoint says of a PLE layer's table without opening its shards of rows: the index's shard names and
/// files, and the three int64 tables (read from their file, a few hundred bytes).
#[derive(Debug, Clone, PartialEq)]
pub struct Source {
    /// The decoder layer (0-indexed).
    pub layer: usize,
    /// Its rank among the PLE layers (the seed of transformers' multipliers).
    pub ple_index: usize,
    /// `layer_multipliers`.
    pub mult: Vec<i64>,
    /// `ngram_heads_vocab_sizes`.
    pub sizes: Vec<i64>,
    /// `ngram_heads_offsets`.
    pub offsets: Vec<i64>,
    /// The shards of rows, in row order.
    pub shards: Vec<ShardRef>,
}

impl Source {
    /// The table of layer `layer` (the `ple_index`-th PLE layer) as `dir`'s index and int64 tensors describe it.
    pub fn read(dir: &Path, layer: usize, ple_index: usize) -> Result<Source> {
        let index_path = dir.join("model.safetensors.index.json");
        let index: serde_json::Value = serde_json::from_slice(&std::fs::read(&index_path).map_err(|e| format!("{}: {e}", index_path.display()))?).map_err(|e| format!("{}: {e}", index_path.display()))?;
        let map = index["weight_map"].as_object().ok_or_else(|| format!("{}: no weight_map", index_path.display()))?;
        let infix = format!("layers.{layer}.ple.ple_embedding.");
        let mut headers: HashMap<String, Header> = HashMap::new();
        let mut i64s = |suffix: &str| -> Result<Vec<i64>> {
            let want = format!("{infix}{suffix}");
            let (name, file) = map.iter().find(|(k, _)| k.ends_with(&want)).ok_or_else(|| format!("PLE of layer {layer}: no {want} in the index"))?;
            let file = file.as_str().unwrap_or("").to_string();
            if !headers.contains_key(&file) {
                headers.insert(file.clone(), read_header(&dir.join(&file))?);
            }
            let (dtype, _, (a, b)) = headers[&file].get(name).ok_or_else(|| format!("{name}: not in {file}"))?.clone();
            if dtype != "I64" || (b - a) % 8 != 0 || b - a > 1 << 20 {
                return Err(format!("{name}: {dtype} of {} bytes, int64 expected", b - a));
            }
            let mut buf = vec![0u8; (b - a) as usize];
            read_at(&dir.join(&file), a, &mut buf)?;
            Ok(buf.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().expect("8 bytes"))).collect())
        };
        let mult = i64s("layer_multipliers")?;
        let sizes = i64s("ngram_heads_vocab_sizes")?;
        let offsets = i64s("ngram_heads_offsets")?;
        let prefix = format!("{infix}ngram_embedding.shard_");
        let mut names: Vec<(usize, String, String)> = map
            .iter()
            .filter_map(|(k, f)| {
                let at = k.find(&prefix)?;
                Some((k[at + prefix.len()..].strip_suffix(".weight")?.parse().ok()?, k.clone(), f.as_str()?.to_string()))
            })
            .collect();
        names.sort();
        if names.is_empty() || names.iter().enumerate().any(|(i, n)| n.0 != i) {
            return Err(format!("PLE of layer {layer}: the n-gram shards are missing or not numbered 0.."));
        }
        let shards = names.into_iter().map(|(_, name, file)| ShardRef { name, file }).collect();
        Ok(Source { layer, ple_index, mult, sizes, offsets, shards })
    }

    /// FNV-1a 64 of what [`Source`] holds, hex.
    pub fn fingerprint(&self) -> String {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut eat = |b: &[u8]| {
            for &x in b {
                h ^= x as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        eat(format!("{FORMAT} layer {} ple {}\n", self.layer, self.ple_index).as_bytes());
        for s in &self.shards {
            eat(format!("{}\t{}\n", s.name, s.file).as_bytes());
        }
        for (tag, v) in [("mult", &self.mult), ("sizes", &self.sizes), ("offsets", &self.offsets)] {
            eat(tag.as_bytes());
            for x in v.iter() {
                eat(&x.to_le_bytes());
            }
        }
        format!("{h:016x}")
    }

    /// The rows the heads reach: `offsets[last] + sizes[last]`.
    pub fn reach(&self) -> usize {
        match (self.offsets.last(), self.sizes.last()) {
            (Some(&o), Some(&s)) if o >= 0 && s > 0 => (o + s) as usize,
            _ => 0,
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The file.

/// A table of the file.
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    /// The decoder layer.
    pub layer: usize,
    /// Its rank among the PLE layers.
    pub ple_index: usize,
    /// Its rows.
    pub rows: usize,
    /// The values of a row.
    pub dim: usize,
    /// The byte of the file where its first record starts.
    pub offset: usize,
    /// The checkpoint's, as [`Source::fingerprint`].
    pub fingerprint: String,
    /// The checkpoint's `layer_multipliers`.
    pub mult: Vec<i64>,
    /// The checkpoint's `ngram_heads_vocab_sizes`.
    pub sizes: Vec<i64>,
    /// The checkpoint's `ngram_heads_offsets`.
    pub offsets: Vec<i64>,
}

impl Table {
    /// The bytes of a record: the scale and the values.
    pub fn record_bytes(&self) -> usize {
        2 + self.dim
    }

    /// The record of row `r` in the file's bytes.
    #[inline]
    pub fn record<'a>(&self, file: &'a [u8], r: usize) -> &'a [u8] {
        let at = self.offset + r * self.record_bytes();
        &file[at..at + self.record_bytes()]
    }
}

/// The tables of a file's bytes (its mapping), checked against its length.
pub fn parse(file: &[u8]) -> Result<Vec<Table>> {
    if file.len() < PREFIX || &file[..8] != MAGIC {
        return Err(format!("not an int8 n-gram table (no {MAGIC:?})"));
    }
    let version = u32::from_le_bytes(file[8..12].try_into().expect("4 bytes"));
    if version != VERSION {
        return Err(format!("version {version}, this engine reads {VERSION}"));
    }
    let n = u64::from_le_bytes(file[16..24].try_into().expect("8 bytes")) as usize;
    if PREFIX + n > file.len() {
        return Err(format!("a header of {n} bytes in a file of {}", file.len()));
    }
    let v: serde_json::Value = serde_json::from_slice(&file[PREFIX..PREFIX + n]).map_err(|e| format!("header: {e}"))?;
    if v["format"].as_str() != Some(FORMAT) || v["version"].as_u64() != Some(VERSION as u64) {
        return Err(format!("header: format {:?} version {:?}", v["format"], v["version"]));
    }
    let num = |t: &serde_json::Value, k: &str| -> Result<usize> { t[k].as_u64().map(|x| x as usize).ok_or_else(|| format!("header: table without {k}")) };
    let ints = |t: &serde_json::Value, k: &str| -> Result<Vec<i64>> { t[k].as_array().ok_or_else(|| format!("header: table without {k}"))?.iter().map(|x| x.as_i64().ok_or_else(|| format!("header: {k}"))).collect() };
    let mut out = Vec::new();
    for t in v["tables"].as_array().ok_or("header: no tables")? {
        let table = Table {
            layer: num(t, "layer")?,
            ple_index: num(t, "ple_index")?,
            rows: num(t, "rows")?,
            dim: num(t, "dim")?,
            offset: num(t, "offset")?,
            fingerprint: t["fingerprint"].as_str().ok_or("header: table without fingerprint")?.to_string(),
            mult: ints(t, "multipliers")?,
            sizes: ints(t, "sizes")?,
            offsets: ints(t, "offsets")?,
        };
        let end = table.rows.checked_mul(table.record_bytes()).and_then(|b| b.checked_add(table.offset));
        if table.dim == 0 || end.is_none_or(|e| e > file.len()) || num(t, "record_bytes")? != table.record_bytes() {
            return Err(format!("header: the table of layer {} ({} rows of {} from byte {}) is not within the file's {} bytes", table.layer, table.rows, table.dim, table.offset, file.len()));
        }
        out.push(table);
    }
    Ok(out)
}

/// The table of `src` among `tables`: same layer, same fingerprint, every row its heads reach.
pub fn table_for<'a>(tables: &'a [Table], src: &Source) -> Result<&'a Table> {
    let t = tables.iter().find(|t| t.layer == src.layer).ok_or_else(|| format!("no table for the PLE of layer {}", src.layer))?;
    let fp = src.fingerprint();
    if t.fingerprint != fp {
        return Err(format!("the table of layer {} was written from another checkpoint (fingerprint {}, this checkpoint's {fp})", src.layer, t.fingerprint));
    }
    if t.ple_index != src.ple_index || t.mult != src.mult || t.sizes != src.sizes || t.offsets != src.offsets || src.reach() > t.rows {
        return Err(format!("the table of layer {} does not hold what the checkpoint's heads read ({} rows, they reach {})", src.layer, t.rows, src.reach()));
    }
    Ok(t)
}

/// What the engine was asked (`ple.ngram`): `""`/`auto` the files of the model's directory when they are there and match,
/// `ngram_q4b32.bin` before `ngram_int8.bin` (else the bf16 rows, said), `bf16` the checkpoint's rows, `int8` the int8
/// file of the model's directory (an error when it does not match), anything else the path of a file (the same).
#[derive(Debug, Clone, PartialEq)]
pub enum Want {
    /// The files of the model's directory that are there, the first that matches.
    Auto,
    /// The checkpoint's bf16 rows.
    Bf16,
    /// This file, demanded.
    Int8(PathBuf),
}

impl Want {
    /// `setting` for the model of `dir`.
    pub fn parse(setting: &str, dir: &Path) -> Want {
        match setting {
            "" | "auto" => Want::Auto,
            "bf16" => Want::Bf16,
            "int8" => Want::Int8(dir.join(FILE_NAME)),
            path => Want::Int8(PathBuf::from(path)),
        }
    }

    /// The files to try in order, and whether the absence or a mismatch of each is an error: under `auto`, the Q4 table
    /// then the int8 one of the model's directory, those that are there (a mismatch said, the next tried).
    pub fn files(&self, dir: &Path) -> Vec<(PathBuf, bool)> {
        match self {
            Want::Bf16 => Vec::new(),
            Want::Auto => [Q4_FILE_NAME, FILE_NAME].iter().map(|f| dir.join(f)).filter(|p| p.exists()).map(|p| (p, false)).collect(),
            Want::Int8(p) => vec![(p.clone(), true)],
        }
    }
}

/// What converting met.
#[derive(Debug, Default, Clone)]
pub struct Stats {
    /// The rows written.
    pub rows: usize,
    /// Rows of zeros.
    pub zero: usize,
    /// Rows whose scale is subnormal.
    pub subnormal: usize,
    /// Nonzero rows whose scale rounds to 0.
    pub underflow: usize,
    /// Σ (x − q·s)² and Σ x² over every value, and the largest |x − q·s| / max|x| of a row.
    pub err2: f64,
    /// Σ x².
    pub sum2: f64,
    /// The largest |x − q·s| / max|x| of a row.
    pub worst: f64,
}

/// Writes the int8 tables of `sources` (read from `dir`'s shards, bf16 rows of one width) to `out`: to `out.partial`
/// first, synced, then renamed. `threads` quantise each slice of rows; `log` hears the progress.
pub fn write(dir: &Path, sources: &[Source], out: &Path, threads: usize, mut log: impl FnMut(&str)) -> Result<Stats> {
    // The shards' shapes, from their headers.
    struct Shard {
        file: PathBuf,
        rows: usize,
        at: u64,
    }
    let mut headers: HashMap<String, Header> = HashMap::new();
    let mut plans: Vec<(Vec<Shard>, usize, usize, serde_json::Value)> = Vec::new();
    for src in sources {
        let (mut shards, mut dim, mut total, mut listed) = (Vec::new(), 0usize, 0usize, Vec::new());
        for s in &src.shards {
            if !headers.contains_key(&s.file) {
                headers.insert(s.file.clone(), read_header(&dir.join(&s.file))?);
            }
            let (dtype, shape, (a, b)) = headers[&s.file].get(&s.name).ok_or_else(|| format!("{}: not in {}", s.name, s.file))?.clone();
            if dtype != "BF16" || shape.len() != 2 || (dim != 0 && shape[1] != dim) || (b - a) as usize != shape[0] * shape[1] * 2 {
                return Err(format!("{}: {dtype} {shape:?}, bf16 rows of one width expected", s.name));
            }
            dim = shape[1];
            listed.push(serde_json::json!({"name": s.name, "file": s.file, "rows": shape[0], "first_row": total}));
            shards.push(Shard { file: dir.join(&s.file), rows: shape[0], at: a });
            total += shape[0];
        }
        if total < src.reach() {
            return Err(format!("PLE of layer {}: the heads reach row {}, the shards hold {total}", src.layer, src.reach()));
        }
        plans.push((shards, dim, total, serde_json::Value::Array(listed)));
    }
    // The header, its tables' offsets once its own length is known.
    let header_of = |start: usize| -> (Vec<u8>, Vec<usize>) {
        let mut at = start;
        let mut offs = Vec::new();
        let tables: Vec<serde_json::Value> = sources
            .iter()
            .zip(&plans)
            .map(|(src, (_, dim, rows, listed))| {
                offs.push(at);
                let bytes = rows * (2 + dim);
                let t = serde_json::json!({
                    "layer": src.layer, "ple_index": src.ple_index, "rows": rows, "dim": dim, "record_bytes": 2 + dim,
                    "offset": at, "bytes": bytes, "fingerprint": src.fingerprint(),
                    "multipliers": src.mult, "sizes": src.sizes, "offsets": src.offsets, "shards": listed,
                });
                at = (at + bytes).div_ceil(ALIGN) * ALIGN;
                t
            })
            .collect();
        let v = serde_json::json!({
            "format": FORMAT, "version": VERSION,
            "record": "per row: its scale, f16 = max|x| / 127 rounded to nearest even, then dim int8 = clamp(round(x / scale), ±127); x reads back as int8 · scale",
            "tables": tables,
        });
        (serde_json::to_vec_pretty(&v).expect("json"), offs)
    };
    let mut start = ALIGN;
    let (json, offs) = loop {
        let (json, offs) = header_of(start);
        let need = (PREFIX + json.len()).div_ceil(ALIGN) * ALIGN;
        if need == start {
            break (json, offs);
        }
        start = need;
    };
    let partial = PathBuf::from(format!("{}.partial", out.display()));
    let mut f = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&partial).map_err(|e| format!("{}: {e}", partial.display()))?);
    let werr = |e: std::io::Error| format!("{}: {e}", partial.display());
    f.write_all(MAGIC).map_err(werr)?;
    f.write_all(&VERSION.to_le_bytes()).map_err(werr)?;
    f.write_all(&0u32.to_le_bytes()).map_err(werr)?;
    f.write_all(&(json.len() as u64).to_le_bytes()).map_err(werr)?;
    f.write_all(&json).map_err(werr)?;
    let mut written = PREFIX + json.len();
    let mut stats = Stats::default();
    let threads = threads.max(1);
    for ((src, (shards, dim, total, _)), &off) in sources.iter().zip(&plans).zip(&offs) {
        f.write_all(&vec![b' '; off - written]).map_err(werr)?;
        written = off;
        let (dim, rec) = (*dim, 2 + *dim);
        let chunk = (32 << 20) / (2 * dim).max(1);
        let mut done = 0usize;
        let started = std::time::Instant::now();
        for s in shards {
            let mut file = std::fs::File::open(&s.file).map_err(|e| format!("{}: {e}", s.file.display()))?;
            file.seek(SeekFrom::Start(s.at)).map_err(|e| format!("{}: {e}", s.file.display()))?;
            let mut first = 0;
            while first < s.rows {
                let n = chunk.min(s.rows - first);
                let mut raw = vec![0u8; n * dim * 2];
                file.read_exact(&mut raw).map_err(|e| format!("{}: {e}", s.file.display()))?;
                let mut q = vec![0u8; n * rec];
                let per = n.div_ceil(threads);
                let parts: Vec<Result<Stats>> = std::thread::scope(|scope| {
                    let handles: Vec<_> = raw
                        .chunks(per * dim * 2)
                        .zip(q.chunks_mut(per * rec))
                        .map(|(raw, q)| {
                            scope.spawn(move || -> Result<Stats> {
                                let mut st = Stats::default();
                                let mut x = vec![0u16; dim];
                                for (r, rq) in raw.chunks_exact(dim * 2).zip(q.chunks_exact_mut(rec)) {
                                    for (v, b) in x.iter_mut().zip(r.chunks_exact(2)) {
                                        *v = u16::from_le_bytes([b[0], b[1]]);
                                    }
                                    let note = quantize_row(&x, rq).ok_or("a value that is not finite")?;
                                    st.rows += 1;
                                    st.zero += note.zero as usize;
                                    st.subnormal += note.subnormal as usize;
                                    st.underflow += note.underflow as usize;
                                    let mut max = 0f64;
                                    let mut row_err = 0f64;
                                    dequant_each(rq, |j, y| {
                                        let v = f32::from_bits((x[j] as u32) << 16) as f64;
                                        let d = (v - y as f64).abs();
                                        st.err2 += d * d;
                                        st.sum2 += v * v;
                                        max = max.max(v.abs());
                                        row_err = row_err.max(d);
                                    });
                                    if max > 0.0 {
                                        st.worst = st.worst.max(row_err / max);
                                    }
                                }
                                Ok(st)
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().expect("a quantising thread")).collect()
                });
                for p in parts {
                    let p = p?;
                    stats.rows += p.rows;
                    stats.zero += p.zero;
                    stats.subnormal += p.subnormal;
                    stats.underflow += p.underflow;
                    stats.err2 += p.err2;
                    stats.sum2 += p.sum2;
                    stats.worst = stats.worst.max(p.worst);
                }
                f.write_all(&q).map_err(werr)?;
                written += q.len();
                first += n;
                done += n;
            }
            log(&format!("layer {}: {done} / {total} rows ({:.0} s)", src.layer, started.elapsed().as_secs_f64()));
        }
    }
    let file = f.into_inner().map_err(|e| format!("{}: {e}", partial.display()))?;
    file.sync_all().map_err(werr)?;
    drop(file);
    std::fs::rename(&partial, out).map_err(|e| format!("{} → {}: {e}", partial.display(), out.display()))?;
    Ok(stats)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn f16_round_trips_and_rounds_to_nearest_even() {
        for h in 0..=u16::MAX {
            if h & 0x7c00 == 0x7c00 {
                continue;
            }
            let x = f16_to_f32(h);
            assert_eq!(f16_from_f32(x), h, "{h:#06x} {x}");
        }
        // Halfway between 1 and its successor (1 + 2^-10): to the even one, 1.
        assert_eq!(f16_from_f32(1.0 + 1.0 / 2048.0), 0x3c00);
        assert_eq!(f16_from_f32(1.0 + 3.0 / 2048.0), 0x3c02);
        // Between the smallest subnormals.
        assert_eq!(f16_from_f32(1.5 / 16_777_216.0), 0x0002);
        assert_eq!(f16_from_f32(0.5 / 16_777_216.0), 0x0000);
        assert_eq!(f16_from_f32(70000.0), 0x7c00);
        assert_eq!(f16_to_f32(0x3555), 0.333_251_95);
    }

    fn bf(x: f32) -> u16 {
        bf16_from_f32(x)
    }

    #[test]
    fn a_row_reads_back_within_half_a_step() {
        let mut seed = 0x1234_5678u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        for scale in [2e-4f32, 3e-3, 0.05, 1.0, 40.0] {
            let x: Vec<u16> = (0..128).map(|_| bf(rnd() * scale)).collect();
            let mut rec = vec![0u8; 130];
            let note = quantize_row(&x, &mut rec).unwrap();
            assert!(!note.zero && !note.underflow);
            assert_eq!(note.subnormal, scale < 7e-3, "scale {scale}");
            let s = f16_to_f32(u16::from_le_bytes([rec[0], rec[1]]));
            let max = x.iter().map(|&b| f32::from_bits((b as u32) << 16).abs()).fold(0f32, f32::max);
            let mut y = vec![0u16; 128];
            dequant_bf16(&rec, &mut y);
            for (j, (&a, &b)) in x.iter().zip(&y).enumerate() {
                let (a, b) = (f32::from_bits((a as u32) << 16), f32::from_bits((b as u32) << 16));
                // Half a step, the clamp of a scale rounded down, and bf16's rounding of the result.
                let bound = s / 2.0 + (max - 127.0 * s).max(0.0) + b.abs() / 128.0 + 1e-30;
                assert!((a - b).abs() <= bound, "scale {scale} j {j}: {a} → {b} (s {s})");
            }
            // The largest value comes back at ±127 (a subnormal scale may be coarser).
            if note.subnormal {
                continue;
            }
            let jmax = x.iter().map(|&b| f32::from_bits((b as u32) << 16).abs()).enumerate().fold((0, 0f32), |m, (j, v)| if v > m.1 { (j, v) } else { m }).0;
            assert_eq!((rec[2 + jmax] as i8).unsigned_abs(), 127, "scale {scale}");
        }
        // A row too small for f16's scale: said, zeros back.
        let tiny: Vec<u16> = (0..8).map(|j| bf(j as f32 * 1e-7)).collect();
        let mut rec = vec![9u8; 10];
        assert!(quantize_row(&tiny, &mut rec).unwrap().underflow);
        assert!(rec.iter().all(|&b| b == 0));
        // A row of zeros: a scale of 0, zeros back.
        let mut rec = vec![9u8; 10];
        let note = quantize_row(&[0u16; 8], &mut rec).unwrap();
        assert!(note.zero && !note.underflow);
        assert!(rec.iter().all(|&b| b == 0));
        // Not finite: refused.
        assert!(quantize_row(&[bf(f32::NAN), 0], &mut [0u8; 4]).is_none());
    }

    /// A checkpoint of two files: three shards of n-gram rows (5, 3, 4 rows of 8) and the int64 tables, as the index names
    /// them.
    pub(crate) fn checkpoint(dir: &Path, sizes: &[i64]) -> Vec<Vec<u16>> {
        std::fs::create_dir_all(dir).unwrap();
        let mut rows = Vec::new();
        let mut v = 0.37f32;
        let file = |name: &str, tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)>| {
            let mut header = serde_json::Map::new();
            let mut data = Vec::new();
            for (n, dt, shape, bytes) in tensors {
                header.insert(n, serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [data.len(), data.len() + bytes.len()]}));
                data.extend(bytes);
            }
            let h = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
            let mut out = (h.len() as u64).to_le_bytes().to_vec();
            out.extend(h);
            out.extend(data);
            std::fs::write(dir.join(name), out).unwrap();
        };
        let p = "model.language_model.layers.1.ple.ple_embedding.";
        let mut shard = |i: usize, n: usize| {
            let mut bytes = Vec::new();
            for _ in 0..n {
                let row: Vec<u16> = (0..8)
                    .map(|_| {
                        v = (v * 3.7 + 0.11).fract();
                        bf((v - 0.5) * 0.02)
                    })
                    .collect();
                bytes.extend(row.iter().flat_map(|x| x.to_le_bytes()));
                rows.push(row);
            }
            (format!("{p}ngram_embedding.shard_{i}.weight"), "BF16", vec![n, 8], bytes)
        };
        let s = vec![shard(0, 5), shard(1, 3)];
        let s2 = shard(2, 4);
        file("a.safetensors", s);
        let i64b = |v: &[i64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        file(
            "b.safetensors",
            vec![
                s2,
                (format!("{p}layer_multipliers"), "I64", vec![3], i64b(&[7, 11, 13])),
                (format!("{p}ngram_heads_vocab_sizes"), "I64", vec![2], i64b(sizes)),
                (format!("{p}ngram_heads_offsets"), "I64", vec![2], i64b(&[0, sizes[0]])),
            ],
        );
        let mut map = serde_json::Map::new();
        for (i, f) in [(0, "a"), (1, "a"), (2, "b")] {
            map.insert(format!("{p}ngram_embedding.shard_{i}.weight"), format!("{f}.safetensors").into());
        }
        for k in ["layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"] {
            map.insert(format!("{p}{k}"), "b.safetensors".into());
        }
        std::fs::write(dir.join("model.safetensors.index.json"), serde_json::to_vec(&serde_json::json!({"weight_map": map})).unwrap()).unwrap();
        rows
    }

    pub(crate) fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ngram8-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn a_row_is_read_by_its_index() {
        let dir = temp("rows");
        let rows = checkpoint(&dir, &[7, 5]);
        let src = Source::read(&dir, 1, 0).unwrap();
        assert_eq!((src.mult.as_slice(), src.reach(), src.shards.len()), (&[7i64, 11, 13][..], 12, 3));
        let out = dir.join(FILE_NAME);
        let st = write(&dir, std::slice::from_ref(&src), &out, 3, |_| {}).unwrap();
        assert_eq!(st.rows, 12);
        assert!(!dir.join(format!("{FILE_NAME}.partial")).exists());
        let bytes = std::fs::read(&out).unwrap();
        let tables = parse(&bytes).unwrap();
        let t = table_for(&tables, &src).unwrap();
        assert_eq!((t.rows, t.dim, t.offset % ALIGN), (12, 8, 0));
        for (r, row) in rows.iter().enumerate() {
            let mut want = vec![0u8; 10];
            quantize_row(row, &mut want).unwrap();
            assert_eq!(t.record(&bytes, r), &want[..], "row {r}");
            let mut back = vec![0u16; 8];
            dequant_bf16(t.record(&bytes, r), &mut back);
            for (a, b) in row.iter().zip(&back) {
                assert!((f32::from_bits((*a as u32) << 16) - f32::from_bits((*b as u32) << 16)).abs() < 1e-4);
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_fingerprint_tells_another_checkpoint() {
        let dir = temp("fp");
        checkpoint(&dir, &[7, 5]);
        let src = Source::read(&dir, 1, 0).unwrap();
        let out = dir.join(FILE_NAME);
        write(&dir, std::slice::from_ref(&src), &out, 1, |_| {}).unwrap();
        let bytes = std::fs::read(&out).unwrap();
        let tables = parse(&bytes).unwrap();
        assert!(table_for(&tables, &src).is_ok());
        // Other head sizes, another PLE index, another layer, a shard in another file: refused.
        let other = temp("fp2");
        checkpoint(&other, &[6, 6]);
        assert!(table_for(&tables, &Source::read(&other, 1, 0).unwrap()).unwrap_err().contains("another checkpoint"));
        assert!(table_for(&tables, &Source { ple_index: 1, ..src.clone() }).is_err());
        assert!(table_for(&tables, &Source { layer: 2, ..src.clone() }).is_err());
        let mut moved = src.clone();
        moved.shards[2].file = "c.safetensors".into();
        assert_ne!(moved.fingerprint(), src.fingerprint());
        assert!(table_for(&tables, &moved).is_err());
        // A broken file: refused, whatever the cut.
        assert!(parse(&bytes[..bytes.len() - 1]).is_err());
        let mut bad = bytes.clone();
        bad[0] = b'X';
        assert!(parse(&bad).is_err());
        let mut v2 = bytes.clone();
        v2[8] = 2;
        assert!(parse(&v2).is_err());
        // The choice: auto finds the file, bf16 ignores it, a path is a demand.
        assert_eq!(Want::parse("", &dir).files(&dir), vec![(out.clone(), false)]);
        assert_eq!(Want::parse("bf16", &dir).files(&dir), vec![]);
        assert_eq!(Want::parse("int8", &other).files(&other), vec![(other.join(FILE_NAME), true)]);
        assert_eq!(Want::parse("auto", &other).files(&other), vec![]);
        // Both there: the Q4 table first, then the int8 one; `int8` still the int8 one.
        std::fs::write(dir.join(Q4_FILE_NAME), b"").unwrap();
        assert_eq!(Want::parse("auto", &dir).files(&dir), vec![(dir.join(Q4_FILE_NAME), false), (out.clone(), false)]);
        assert_eq!(Want::parse("int8", &dir).files(&dir), vec![(out.clone(), true)]);
        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::remove_dir_all(&other).unwrap();
    }
}
