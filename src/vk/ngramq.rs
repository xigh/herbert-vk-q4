//! Qwen4's n-gram table (the PLE's `ngram_embedding`, 160 M bf16 rows of 128 on Qwen4-35B-A3B, 41 GB) below int8: one
//! file written once by `herbert-qwen4-ngramq` from the checkpoint's shards, then read by the engine record by record
//! (`pread` or the mapping, as `ngram8`), each row turned back into bf16 on the host as it is copied: the kernels do not
//! change. The int8 file of `ngram8` reads through here too ([`Table::from_int8`]), to the same bytes.
//!
//! The codecs (a record per row, `dim` values; `B` divides `dim`; nibbles low first, value `i` in byte `i / 2`):
//!
//! | name            | record                                         | value `i` (block `b = i / B`)              |
//! |-----------------|------------------------------------------------|--------------------------------------------|
//! | `int8`          | `ngram8`'s: f16 scale, `dim` int8              | `q · s`                                    |
//! | `q4b{B}` (`q4r` = a block per row) | `dim/B` f16 `d`, then `dim/2` bytes | `(q − 8) · d_b`, `d = x_m / −8`, `x_m` the value of largest |x| (llama.cpp's Q4_0) |
//! | `q4b{B}m`       | `dim/B` f16 `d`, `dim/B` f16 `m`, nibbles      | `m_b + q · d_b`, `d = (max − min) / 15`, `m = min` (Q4_1) |
//! | `l4b{B}`        | `dim/B` f16 `s`, nibbles                       | `L[q] · s_b`, `s = max|x|`, `L` 16 levels learned per table (1-D k-means of `x / s`) |
//! | `vq{S}` / `vq{S}x{N}` | f16 gain `g`, then `N` stages of `dim/S` u8 | `g · Σₙ Cₙ[idxₙ,p][i mod S]`, `p = i / S`; `Cₙ` 256 centroids of `S` values per table and stage, learned by k-means on the rows divided by their RMS (stage `n` on the residual of the stages before); `g` refitted by least squares once the indices are chosen |
//!
//! The file, version 1 (integers little-endian): `MAGIC`, the version (u32), 0 (u32), `n` (u64), the JSON header of `n`
//! bytes padded with spaces up to a multiple of 4 096, then each table's records from its `offset` (aligned to 4 096).
//! The JSON header: `format`, `version`, `codec`, and `tables` as `ngram8`'s (`layer`, `ple_index`, `rows`, `dim`,
//! `record_bytes`, `offset`, `bytes`, `fingerprint` — `ngram8::Source::fingerprint`, the same checkpoint check —,
//! `multipliers`, `sizes`, `offsets`, `shards`), plus `codec` and `book` (the levels or the centroids, f32, stage after
//! stage, centroid after centroid).
//!
//! Plain Rust, scalar: no `std::arch`.

use crate::vk::ngram8::{self, bf16_from_f32, f16_from_f32, f16_to_f32, read_header, Header, Source};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// What this module returns: its errors are said in a `String`.
pub type Result<T> = std::result::Result<T, String>;

/// The file's first 8 bytes.
pub const MAGIC: &[u8; 8] = b"HNGRAMQ\n";
/// The version of the layout this module writes and reads.
pub const VERSION: u32 = 1;
const FORMAT: &str = "herbert-qwen4-ngram-q";
const ALIGN: usize = 4096;
const PREFIX: usize = 24;
/// Centroids per VQ stage (an index is a byte).
pub const K: usize = 256;

/// How a row is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    /// `ngram8`'s records.
    Int8,
    /// Symmetric 4 bits, an f16 scale per block of `block` values.
    Q4 {
        /// Values per block.
        block: usize,
    },
    /// 4 bits with a minimum, f16 scale and minimum per block.
    Q4Min {
        /// Values per block.
        block: usize,
    },
    /// 4 bits as indices into 16 learned levels, f16 max|x| per block.
    L4 {
        /// Values per block.
        block: usize,
    },
    /// Vector quantisation: sub-vectors of `sub` values, `stages` residual stages of 256 centroids, an f16 gain per row.
    Vq {
        /// Values per sub-vector.
        sub: usize,
        /// Residual stages.
        stages: usize,
    },
}

impl Codec {
    /// The codec called `name` for rows of `dim` values (`q4r` = `q4b{dim}`).
    pub fn parse(name: &str, dim: usize) -> Result<Codec> {
        let num = |s: &str| s.parse::<usize>().map_err(|_| format!("codec {name}: {s} is not a number"));
        let c = if name == "int8" {
            Codec::Int8
        } else if name == "q4r" {
            Codec::Q4 { block: dim }
        } else if let Some(b) = name.strip_prefix("q4b") {
            match b.strip_suffix('m') {
                Some(b) => Codec::Q4Min { block: num(b)? },
                None => Codec::Q4 { block: num(b)? },
            }
        } else if let Some(b) = name.strip_prefix("l4b") {
            Codec::L4 { block: num(b)? }
        } else if let Some(v) = name.strip_prefix("vq") {
            match v.split_once('x') {
                Some((s, n)) => Codec::Vq { sub: num(s)?, stages: num(n)? },
                None => Codec::Vq { sub: num(v)?, stages: 1 },
            }
        } else {
            return Err(format!("codec {name}: not int8, q4r, q4b{{B}}, q4b{{B}}m, l4b{{B}}, vq{{S}} or vq{{S}}x{{N}}"));
        };
        let unit = match c {
            Codec::Int8 => 1,
            Codec::Q4 { block } | Codec::Q4Min { block } | Codec::L4 { block } => block,
            Codec::Vq { sub, stages } => {
                if stages == 0 || stages > 4 {
                    return Err(format!("codec {name}: 1 to 4 stages"));
                }
                sub
            }
        };
        let even = !matches!(c, Codec::Q4 { .. } | Codec::Q4Min { .. } | Codec::L4 { .. }) || unit % 2 == 0;
        if unit == 0 || dim % unit != 0 || !even {
            return Err(format!("codec {name}: blocks of {unit} do not divide rows of {dim} in even blocks"));
        }
        Ok(c)
    }

    /// Its name (`q4r` is written `q4b{dim}`).
    pub fn name(&self) -> String {
        match *self {
            Codec::Int8 => "int8".into(),
            Codec::Q4 { block } => format!("q4b{block}"),
            Codec::Q4Min { block } => format!("q4b{block}m"),
            Codec::L4 { block } => format!("l4b{block}"),
            Codec::Vq { sub, stages: 1 } => format!("vq{sub}"),
            Codec::Vq { sub, stages } => format!("vq{sub}x{stages}"),
        }
    }

    /// The bytes of a row of `dim` values.
    pub fn record_bytes(&self, dim: usize) -> usize {
        match *self {
            Codec::Int8 => 2 + dim,
            Codec::Q4 { block } | Codec::L4 { block } => 2 * (dim / block) + dim / 2,
            Codec::Q4Min { block } => 4 * (dim / block) + dim / 2,
            Codec::Vq { sub, stages } => 2 + stages * (dim / sub),
        }
    }

    /// The f32 of its book (levels or centroids).
    pub fn book_len(&self) -> usize {
        match *self {
            Codec::L4 { .. } => 16,
            Codec::Vq { sub, stages } => stages * K * sub,
            _ => 0,
        }
    }

    /// What its record says, for the file's header.
    pub fn describe(&self) -> String {
        match *self {
            Codec::Int8 => "per row: f16 scale = max|x| / 127, then dim int8; x = q · scale".into(),
            Codec::Q4 { block } => format!("per block of {block}: f16 d = x_m / -8 (x_m the value of largest |x|), all the d first; then dim/2 bytes, value i in the nibble i % 2 (low first) of byte i / 2: x = (q - 8) · d"),
            Codec::Q4Min { block } => format!("per block of {block}: f16 d = (max - min) / 15 (all the d first), then f16 m = min (all the m), then dim/2 bytes of nibbles (low first): x = m + q · d"),
            Codec::L4 { block } => format!("per block of {block}: f16 s = max|x| (all the s first), then dim/2 bytes of nibbles (low first): x = book[q] · s, book the table's 16 levels"),
            Codec::Vq { sub, stages } => format!("per row: f16 gain g, then {stages} stage(s) of dim/{sub} u8 indices: x[p·{sub} + j] = g · Σ_stage book[stage][idx][j], book 256 centroids of {sub} f32 per stage"),
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// A table and its records.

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
    /// How its rows are stored.
    pub codec: Codec,
    /// The levels or centroids ([`Codec::book_len`]).
    pub book: Vec<f32>,
}

#[inline]
fn f16_at(rec: &[u8], i: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([rec[2 * i], rec[2 * i + 1]]))
}

#[inline]
fn nibble(q: &[u8], i: usize) -> usize {
    ((q[i / 2] >> ((i & 1) * 4)) & 15) as usize
}

impl Table {
    /// A table of `ngram8`'s int8 file, read as the int8 codec.
    pub fn from_int8(t: ngram8::Table) -> Table {
        Table { layer: t.layer, ple_index: t.ple_index, rows: t.rows, dim: t.dim, offset: t.offset, fingerprint: t.fingerprint, mult: t.mult, sizes: t.sizes, offsets: t.offsets, codec: Codec::Int8, book: Vec::new() }
    }

    /// The bytes of a record.
    pub fn record_bytes(&self) -> usize {
        self.codec.record_bytes(self.dim)
    }

    /// The record of row `r` in the file's bytes.
    #[inline]
    pub fn record<'a>(&self, file: &'a [u8], r: usize) -> &'a [u8] {
        let at = self.offset + r * self.record_bytes();
        &file[at..at + self.record_bytes()]
    }

    /// The values of a record, `f(j, value)` for `j` in `0..dim`, in order.
    #[inline]
    pub fn dequant_each(&self, rec: &[u8], mut f: impl FnMut(usize, f32)) {
        let dim = self.dim;
        match self.codec {
            Codec::Int8 => ngram8::dequant_each(rec, f),
            Codec::Q4 { block } => {
                let nb = dim / block;
                let q = &rec[2 * nb..];
                for b in 0..nb {
                    let d = f16_at(rec, b);
                    for i in b * block..(b + 1) * block {
                        f(i, (nibble(q, i) as f32 - 8.0) * d);
                    }
                }
            }
            Codec::Q4Min { block } => {
                let nb = dim / block;
                let q = &rec[4 * nb..];
                for b in 0..nb {
                    let (d, m) = (f16_at(rec, b), f16_at(rec, nb + b));
                    for i in b * block..(b + 1) * block {
                        f(i, m + nibble(q, i) as f32 * d);
                    }
                }
            }
            Codec::L4 { block } => {
                let nb = dim / block;
                let q = &rec[2 * nb..];
                for b in 0..nb {
                    let s = f16_at(rec, b);
                    for i in b * block..(b + 1) * block {
                        f(i, self.book[nibble(q, i)] * s);
                    }
                }
            }
            Codec::Vq { sub, stages } => {
                let g = f16_at(rec, 0);
                let n = dim / sub;
                for p in 0..n {
                    for j in 0..sub {
                        let mut v = 0f32;
                        for s in 0..stages {
                            let idx = rec[2 + s * n + p] as usize;
                            v += self.book[(s * K + idx) * sub + j];
                        }
                        f(p * sub + j, v * g);
                    }
                }
            }
        }
    }

    /// A record into bf16.
    #[inline]
    pub fn dequant_bf16(&self, rec: &[u8], out: &mut [u16]) {
        self.dequant_each(rec, |j, v| out[j] = bf16_from_f32(v));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Encoding.

/// What encoding a row met (counts over its blocks).
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Note {
    /// Blocks (or rows) of zeros.
    pub zero: usize,
    /// Scales below f16's normal range.
    pub subnormal: usize,
    /// Nonzero blocks whose scale rounds to 0.
    pub underflow: usize,
}

/// The encoder of a table: its codec, book, and the book transposed for the nearest-centroid search.
pub struct Encoder<'a> {
    t: &'a Table,
    /// Per VQ stage: the centroids transposed (`bt[j · K + k]`) and their squared norms.
    bt: Vec<Vec<f32>>,
    cn: Vec<Vec<f32>>,
    /// The levels of `L4`, sorted, and the midpoints between them.
    mids: Vec<f32>,
}

/// The nearest of the `K` centroids (`bt` transposed, `cn` their squared norms) to `v`.
#[inline]
fn nearest(v: &[f32], bt: &[f32], cn: &[f32], dist: &mut [f32; K]) -> usize {
    dist.copy_from_slice(cn);
    for (j, &x) in v.iter().enumerate() {
        let a = -2.0 * x;
        let row = &bt[j * K..(j + 1) * K];
        for (d, &c) in dist.iter_mut().zip(row) {
            *d += a * c;
        }
    }
    let mut best = 0;
    for k in 1..K {
        if dist[k] < dist[best] {
            best = k;
        }
    }
    best
}

fn transpose(book: &[f32], sub: usize) -> (Vec<f32>, Vec<f32>) {
    let mut bt = vec![0f32; sub * K];
    let mut cn = vec![0f32; K];
    for k in 0..K {
        for j in 0..sub {
            let c = book[k * sub + j];
            bt[j * K + k] = c;
            cn[k] += c * c;
        }
    }
    (bt, cn)
}

impl<'a> Encoder<'a> {
    /// The encoder of `t` (its book learned already).
    pub fn new(t: &'a Table) -> Encoder<'a> {
        let (mut bt, mut cn, mut mids) = (Vec::new(), Vec::new(), Vec::new());
        match t.codec {
            Codec::Vq { sub, stages } => {
                for s in 0..stages {
                    let (b, c) = transpose(&t.book[s * K * sub..(s + 1) * K * sub], sub);
                    bt.push(b);
                    cn.push(c);
                }
            }
            Codec::L4 { .. } => mids = t.book.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect(),
            _ => {}
        }
        Encoder { t, bt, cn, mids }
    }

    /// The record of row `x` (f32 values); `None` when a value is not finite.
    pub fn encode(&self, x: &[f32], rec: &mut [u8]) -> Option<Note> {
        let dim = self.t.dim;
        debug_assert_eq!(x.len(), dim);
        if x.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let mut note = Note::default();
        let put_f16 = |rec: &mut [u8], i: usize, h: u16| rec[2 * i..2 * i + 2].copy_from_slice(&h.to_le_bytes());
        let scale_note = |note: &mut Note, max: f32, h: u16| {
            note.zero += (max == 0.0) as usize;
            note.subnormal += (h & 0x7c00 == 0 && h & 0x3ff != 0) as usize;
            note.underflow += (max > 0.0 && h & 0x7fff == 0) as usize;
        };
        match self.t.codec {
            Codec::Int8 => {
                let row: Vec<u16> = x.iter().map(|&v| bf16_from_f32(v)).collect();
                let n = ngram8::quantize_row(&row, rec)?;
                note.zero = n.zero as usize;
                note.subnormal = n.subnormal as usize;
                note.underflow = n.underflow as usize;
            }
            Codec::Q4 { block } => {
                let nb = dim / block;
                let (sc, q) = rec.split_at_mut(2 * nb);
                q.fill(0);
                for b in 0..nb {
                    let xs = &x[b * block..(b + 1) * block];
                    let m = xs.iter().fold(0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
                    let h = f16_from_f32(m / -8.0);
                    let d = f16_to_f32(h);
                    put_f16(sc, b, h);
                    scale_note(&mut note, m.abs(), h);
                    for (i, &v) in xs.iter().enumerate() {
                        let n = if d == 0.0 { 8 } else { ((v / d).round() + 8.0).clamp(0.0, 15.0) as u8 };
                        let i = b * block + i;
                        q[i / 2] |= n << ((i & 1) * 4);
                    }
                }
            }
            Codec::Q4Min { block } => {
                let nb = dim / block;
                let (sc, q) = rec.split_at_mut(4 * nb);
                q.fill(0);
                for b in 0..nb {
                    let xs = &x[b * block..(b + 1) * block];
                    let (lo, hi) = xs.iter().fold((f32::MAX, f32::MIN), |(l, h), &v| (l.min(v), h.max(v)));
                    let hm = f16_from_f32(lo);
                    let m = f16_to_f32(hm);
                    let hd = f16_from_f32((hi - m) / 15.0);
                    let d = f16_to_f32(hd);
                    put_f16(sc, b, hd);
                    put_f16(sc, nb + b, hm);
                    scale_note(&mut note, hi - lo, hd);
                    for (i, &v) in xs.iter().enumerate() {
                        let n = if d == 0.0 { 0 } else { ((v - m) / d).round().clamp(0.0, 15.0) as u8 };
                        let i = b * block + i;
                        q[i / 2] |= n << ((i & 1) * 4);
                    }
                }
            }
            Codec::L4 { block } => {
                let nb = dim / block;
                let (sc, q) = rec.split_at_mut(2 * nb);
                q.fill(0);
                for b in 0..nb {
                    let xs = &x[b * block..(b + 1) * block];
                    let max = xs.iter().fold(0f32, |m, &v| m.max(v.abs()));
                    let h = f16_from_f32(max);
                    let s = f16_to_f32(h);
                    put_f16(sc, b, h);
                    scale_note(&mut note, max, h);
                    for (i, &v) in xs.iter().enumerate() {
                        let y = if s == 0.0 { 0.0 } else { v / s };
                        let n = self.mids.partition_point(|&m| m < y) as u8;
                        let i = b * block + i;
                        q[i / 2] |= n << ((i & 1) * 4);
                    }
                }
            }
            Codec::Vq { sub, stages } => {
                let n = dim / sub;
                let rms = (x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / dim as f64).sqrt() as f32;
                if rms == 0.0 {
                    rec.fill(0);
                    note.zero = 1;
                    return Some(note);
                }
                let mut res: Vec<f32> = x.iter().map(|&v| v / rms).collect();
                let mut approx = vec![0f32; dim];
                let mut dist = [0f32; K];
                for s in 0..stages {
                    let book = &self.t.book[s * K * sub..(s + 1) * K * sub];
                    for p in 0..n {
                        let v = &mut res[p * sub..(p + 1) * sub];
                        let k = nearest(v, &self.bt[s], &self.cn[s], &mut dist);
                        rec[2 + s * n + p] = k as u8;
                        for j in 0..sub {
                            let c = book[k * sub + j];
                            v[j] -= c;
                            approx[p * sub + j] += c;
                        }
                    }
                }
                // The gain refitted: min Σ (x − g·a)², g = <x, a> / <a, a>.
                let (xa, aa) = x.iter().zip(&approx).fold((0f64, 0f64), |(xa, aa), (&v, &a)| (xa + v as f64 * a as f64, aa + a as f64 * a as f64));
                let g = if aa > 0.0 { (xa / aa) as f32 } else { 0.0 };
                let h = f16_from_f32(g);
                put_f16(rec, 0, h);
                scale_note(&mut note, rms, h);
            }
        }
        Some(note)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Learning the books.

/// A small seeded generator (the sample and the initial centroids).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

/// k-means (Lloyd) of `n = data.len() / sub` vectors into `K` centroids of `sub` values, `iters` rounds over `threads`
/// threads; the initial centroids are `K` vectors drawn at random. Returns the centroids and the mean squared error of
/// each round.
pub fn kmeans(data: &[f32], sub: usize, iters: usize, threads: usize, seed: u64) -> (Vec<f32>, Vec<f64>) {
    let n = data.len() / sub;
    let mut rng = Lcg(seed);
    let mut book = vec![0f32; K * sub];
    if n == 0 {
        return (book, Vec::new());
    }
    for k in 0..K {
        let i = if n >= K { (rng.next() as usize) % n } else { k % n };
        book[k * sub..(k + 1) * sub].copy_from_slice(&data[i * sub..(i + 1) * sub]);
    }
    let mut mse = Vec::new();
    let threads = threads.max(1);
    let per = n.div_ceil(threads);
    for _ in 0..iters {
        let (bt, cn) = transpose(&book, sub);
        let parts: Vec<(Vec<f64>, Vec<u64>, f64)> = std::thread::scope(|scope| {
            let handles: Vec<_> = data
                .chunks(per * sub)
                .map(|part| {
                    let (bt, cn) = (&bt, &cn);
                    let book = &book;
                    scope.spawn(move || {
                        let mut sums = vec![0f64; K * sub];
                        let mut counts = vec![0u64; K];
                        let mut sse = 0f64;
                        let mut dist = [0f32; K];
                        for v in part.chunks_exact(sub) {
                            let k = nearest(v, bt, cn, &mut dist);
                            counts[k] += 1;
                            for j in 0..sub {
                                sums[k * sub + j] += v[j] as f64;
                                let e = (v[j] - book[k * sub + j]) as f64;
                                sse += e * e;
                            }
                        }
                        (sums, counts, sse)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("a k-means thread")).collect()
        });
        let mut sums = vec![0f64; K * sub];
        let mut counts = vec![0u64; K];
        let mut sse = 0f64;
        for (s, c, e) in parts {
            sums.iter_mut().zip(&s).for_each(|(a, b)| *a += b);
            counts.iter_mut().zip(&c).for_each(|(a, b)| *a += b);
            sse += e;
        }
        mse.push(sse / data.len() as f64);
        for k in 0..K {
            if counts[k] > 0 {
                for j in 0..sub {
                    book[k * sub + j] = (sums[k * sub + j] / counts[k] as f64) as f32;
                }
            } else {
                // An empty centroid: a vector drawn at random.
                let i = (rng.next() as usize) % n;
                book[k * sub..(k + 1) * sub].copy_from_slice(&data[i * sub..(i + 1) * sub]);
            }
        }
    }
    (book, mse)
}

/// 16 levels by 1-D k-means (Lloyd) of `ys` (in [−1, 1]), from 16 levels evenly spread over [−1, 1]; sorted. Returns
/// the levels and the mean squared error of each round.
pub fn levels(ys: &[f32], iters: usize) -> (Vec<f32>, Vec<f64>) {
    let mut lv: Vec<f32> = (0..16).map(|i| -1.0 + 2.0 * i as f32 / 15.0).collect();
    let mut mse = Vec::new();
    for _ in 0..iters {
        let mids: Vec<f32> = lv.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
        let mut sums = [0f64; 16];
        let mut counts = [0u64; 16];
        let mut sse = 0f64;
        for &y in ys {
            let k = mids.partition_point(|&m| m < y);
            sums[k] += y as f64;
            counts[k] += 1;
            let e = (y - lv[k]) as f64;
            sse += e * e;
        }
        mse.push(sse / ys.len().max(1) as f64);
        for k in 0..16 {
            if counts[k] > 0 {
                lv[k] = (sums[k] / counts[k] as f64) as f32;
            }
        }
        lv.sort_by(|a, b| a.total_cmp(b));
    }
    (lv, mse)
}

/// What learning met, for the log.
#[derive(Debug, Clone, Default)]
pub struct Learned {
    /// The rows of the sample.
    pub rows: usize,
    /// The mean squared error of each round, per stage.
    pub mse: Vec<Vec<f64>>,
}

/// The book of `codec` learned on `sample` (rows of `dim` f32, row after row).
pub fn learn(codec: Codec, sample: &[f32], dim: usize, iters: usize, threads: usize, seed: u64) -> (Vec<f32>, Learned) {
    let rows = sample.len() / dim.max(1);
    let mut learned = Learned { rows, mse: Vec::new() };
    match codec {
        Codec::L4 { block } => {
            let mut ys = Vec::with_capacity(sample.len());
            for b in sample.chunks_exact(block) {
                let s = f16_to_f32(f16_from_f32(b.iter().fold(0f32, |m, &v| m.max(v.abs()))));
                if s > 0.0 {
                    ys.extend(b.iter().map(|&v| v / s));
                }
            }
            let (lv, mse) = levels(&ys, iters);
            learned.mse.push(mse);
            (lv, learned)
        }
        Codec::Vq { sub, stages } => {
            // The rows divided by their RMS, then stage after stage on the residuals.
            let mut res: Vec<f32> = Vec::with_capacity(sample.len());
            for r in sample.chunks_exact(dim) {
                let rms = (r.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / dim as f64).sqrt() as f32;
                if rms > 0.0 {
                    res.extend(r.iter().map(|&v| v / rms));
                }
            }
            let mut book = Vec::with_capacity(codec.book_len());
            for s in 0..stages {
                let (b, mse) = kmeans(&res, sub, iters, threads, seed.wrapping_add(s as u64));
                learned.mse.push(mse);
                let (bt, cn) = transpose(&b, sub);
                let mut dist = [0f32; K];
                for v in res.chunks_exact_mut(sub) {
                    let k = nearest(v, &bt, &cn, &mut dist);
                    for j in 0..sub {
                        v[j] -= b[k * sub + j];
                    }
                }
                book.extend(b);
            }
            (book, learned)
        }
        _ => (Vec::new(), learned),
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The file.

/// The tables of a file's bytes (its mapping), checked against its length.
pub fn parse(file: &[u8]) -> Result<Vec<Table>> {
    if file.len() < PREFIX || &file[..8] != MAGIC {
        return Err(format!("not a quantised n-gram table (no {MAGIC:?})"));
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
        let dim = num(t, "dim")?;
        let codec = Codec::parse(t["codec"].as_str().ok_or("header: table without codec")?, dim)?;
        let book: Vec<f32> = t["book"].as_array().ok_or("header: table without book")?.iter().map(|x| x.as_f64().map(|x| x as f32).ok_or("header: book")).collect::<std::result::Result<_, _>>()?;
        let table = Table {
            layer: num(t, "layer")?,
            ple_index: num(t, "ple_index")?,
            rows: num(t, "rows")?,
            dim,
            offset: num(t, "offset")?,
            fingerprint: t["fingerprint"].as_str().ok_or("header: table without fingerprint")?.to_string(),
            mult: ints(t, "multipliers")?,
            sizes: ints(t, "sizes")?,
            offsets: ints(t, "offsets")?,
            codec,
            book,
        };
        let end = table.rows.checked_mul(table.record_bytes()).and_then(|b| b.checked_add(table.offset));
        if dim == 0 || end.is_none_or(|e| e > file.len()) || num(t, "record_bytes")? != table.record_bytes() || table.book.len() != codec.book_len() {
            return Err(format!("header: the table of layer {} ({} rows of {} from byte {}, codec {}, a book of {}) does not fit the file's {} bytes", table.layer, table.rows, dim, table.offset, codec.name(), table.book.len(), file.len()));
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

/// The tables of an n-gram file's bytes, whichever its kind: `ngram8`'s int8 file or this module's.
pub fn parse_any(file: &[u8]) -> Result<Vec<Table>> {
    if file.len() >= 8 && &file[..8] == MAGIC {
        parse(file)
    } else {
        Ok(ngram8::parse(file)?.into_iter().map(Table::from_int8).collect())
    }
}

/// What converting met.
#[derive(Debug, Default, Clone)]
pub struct Stats {
    /// The rows written.
    pub rows: usize,
    /// Blocks (rows for VQ) of zeros, scales subnormal, nonzero blocks whose scale rounds to 0.
    pub note: Note,
    /// Σ (x − x̂)² and Σ x² over every value.
    pub err2: f64,
    /// Σ x².
    pub sum2: f64,
    /// The largest |x − x̂| / max|x| of a row.
    pub worst: f64,
    /// The books' learning.
    pub learned: Vec<Learned>,
}

/// How the books are learned.
#[derive(Debug, Clone, Copy)]
pub struct Train {
    /// Rows of the sample, drawn in `slices` contiguous slices spread over the table.
    pub sample: usize,
    /// Its slices.
    pub slices: usize,
    /// Rounds of k-means.
    pub iters: usize,
    /// The seed.
    pub seed: u64,
}

impl Default for Train {
    fn default() -> Train {
        Train { sample: 1 << 18, slices: 64, iters: 25, seed: 0x5eed }
    }
}

fn bf16_row(raw: &[u8], x: &mut [f32]) {
    for (v, b) in x.iter_mut().zip(raw.chunks_exact(2)) {
        *v = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
    }
}

/// Writes the tables of `sources` (read from `dir`'s shards, bf16 rows of one width) in `codec` to `out`: to
/// `out.partial` first, synced, then renamed. The books are learned first on a sample (`train`); `threads` encode each
/// slice of rows; `log` hears the progress.
pub fn write(dir: &Path, sources: &[Source], out: &Path, codec_name: &str, threads: usize, train: Train, mut log: impl FnMut(&str)) -> Result<Stats> {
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
    let threads = threads.max(1);
    let mut stats = Stats::default();
    // The tables, their books learned on a sample of their rows.
    let mut tables = Vec::new();
    for (src, (shards, dim, total, _)) in sources.iter().zip(&plans) {
        let dim = *dim;
        let codec = Codec::parse(codec_name, dim)?;
        let mut book = Vec::new();
        if codec.book_len() > 0 {
            let started = std::time::Instant::now();
            let slices = train.slices.clamp(1, *total);
            let per = (train.sample / slices).clamp(1, total / slices);
            let mut sample = vec![0f32; slices * per * dim];
            let mut raw = vec![0u8; per * dim * 2];
            for (i, out) in sample.chunks_exact_mut(per * dim).enumerate() {
                // Slice `i` starts at row i · total / slices; it may straddle two shards.
                let mut r = i * total / slices;
                let mut got = 0;
                while got < per {
                    let (mut s, mut first) = (0, 0);
                    while r >= first + shards[s].rows {
                        first += shards[s].rows;
                        s += 1;
                    }
                    let n = (per - got).min(first + shards[s].rows - r);
                    let mut f = std::fs::File::open(&shards[s].file).map_err(|e| format!("{}: {e}", shards[s].file.display()))?;
                    f.seek(SeekFrom::Start(shards[s].at + ((r - first) * dim * 2) as u64)).map_err(|e| format!("{}: {e}", shards[s].file.display()))?;
                    f.read_exact(&mut raw[..n * dim * 2]).map_err(|e| format!("{}: {e}", shards[s].file.display()))?;
                    for k in 0..n {
                        bf16_row(&raw[k * dim * 2..(k + 1) * dim * 2], &mut out[(got + k) * dim..(got + k + 1) * dim]);
                    }
                    got += n;
                    r += n;
                }
            }
            log(&format!("layer {}: sample of {} rows ({slices} slices) read in {:.1} s", src.layer, slices * per, started.elapsed().as_secs_f64()));
            let (b, learned) = learn(codec, &sample, dim, train.iters, threads, train.seed);
            for (s, m) in learned.mse.iter().enumerate() {
                log(&format!("layer {}: stage {s} learned in {:.1} s, mean squared error (normalised) {:?}", src.layer, started.elapsed().as_secs_f64(), m.iter().map(|x| format!("{x:.4e}")).collect::<Vec<_>>()));
            }
            stats.learned.push(learned);
            book = b;
        }
        tables.push(Table { layer: src.layer, ple_index: src.ple_index, rows: *total, dim, offset: 0, fingerprint: src.fingerprint(), mult: src.mult.clone(), sizes: src.sizes.clone(), offsets: src.offsets.clone(), codec, book });
    }
    // The header, its tables' offsets once its own length is known.
    let header_of = |start: usize| -> (Vec<u8>, Vec<usize>) {
        let mut at = start;
        let mut offs = Vec::new();
        let listed: Vec<serde_json::Value> = tables
            .iter()
            .zip(&plans)
            .map(|(t, (_, _, _, shards))| {
                offs.push(at);
                let bytes = t.rows * t.record_bytes();
                let v = serde_json::json!({
                    "layer": t.layer, "ple_index": t.ple_index, "rows": t.rows, "dim": t.dim, "record_bytes": t.record_bytes(),
                    "offset": at, "bytes": bytes, "fingerprint": t.fingerprint, "codec": t.codec.name(), "book": t.book,
                    "multipliers": t.mult, "sizes": t.sizes, "offsets": t.offsets, "shards": shards,
                });
                at = (at + bytes).div_ceil(ALIGN) * ALIGN;
                v
            })
            .collect();
        let codec = tables.first().map(|t| t.codec);
        let v = serde_json::json!({
            "format": FORMAT, "version": VERSION, "codec": codec.map(|c| c.name()), "record": codec.map(|c| c.describe()),
            "tables": listed,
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
    for (t, &o) in tables.iter_mut().zip(&offs) {
        t.offset = o;
    }
    let partial = PathBuf::from(format!("{}.partial", out.display()));
    let mut f = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&partial).map_err(|e| format!("{}: {e}", partial.display()))?);
    let werr = |e: std::io::Error| format!("{}: {e}", partial.display());
    f.write_all(MAGIC).map_err(werr)?;
    f.write_all(&VERSION.to_le_bytes()).map_err(werr)?;
    f.write_all(&0u32.to_le_bytes()).map_err(werr)?;
    f.write_all(&(json.len() as u64).to_le_bytes()).map_err(werr)?;
    f.write_all(&json).map_err(werr)?;
    let mut written = PREFIX + json.len();
    for ((t, (shards, _, total, _)), &off) in tables.iter().zip(&plans).zip(&offs) {
        f.write_all(&vec![b' '; off - written]).map_err(werr)?;
        written = off;
        let (dim, rec) = (t.dim, t.record_bytes());
        let enc = Encoder::new(t);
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
                let enc = &enc;
                let parts: Vec<Result<Stats>> = std::thread::scope(|scope| {
                    let handles: Vec<_> = raw
                        .chunks(per * dim * 2)
                        .zip(q.chunks_mut(per * rec))
                        .map(|(raw, q)| {
                            scope.spawn(move || -> Result<Stats> {
                                let mut st = Stats::default();
                                let mut x = vec![0f32; dim];
                                for (r, rq) in raw.chunks_exact(dim * 2).zip(q.chunks_exact_mut(rec)) {
                                    bf16_row(r, &mut x);
                                    let note = enc.encode(&x, rq).ok_or("a value that is not finite")?;
                                    st.rows += 1;
                                    st.note.zero += note.zero;
                                    st.note.subnormal += note.subnormal;
                                    st.note.underflow += note.underflow;
                                    let mut max = 0f64;
                                    let mut row_err = 0f64;
                                    // The error as the engine reads the row back: in bf16.
                                    enc.t.dequant_each(rq, |j, y| {
                                        let y = f32::from_bits((bf16_from_f32(y) as u32) << 16) as f64;
                                        let v = x[j] as f64;
                                        let d = (v - y).abs();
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
                    handles.into_iter().map(|h| h.join().expect("an encoding thread")).collect()
                });
                for p in parts {
                    let p = p?;
                    stats.rows += p.rows;
                    stats.note.zero += p.note.zero;
                    stats.note.subnormal += p.note.subnormal;
                    stats.note.underflow += p.note.underflow;
                    stats.err2 += p.err2;
                    stats.sum2 += p.sum2;
                    stats.worst = stats.worst.max(p.worst);
                }
                f.write_all(&q).map_err(werr)?;
                written += q.len();
                first += n;
                done += n;
            }
            log(&format!("layer {}: {done} / {total} rows ({:.0} s)", t.layer, started.elapsed().as_secs_f64()));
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
    use crate::vk::ngram8::tests::{checkpoint, temp};

    fn rnd_rows(rows: usize, dim: usize, seed: u64) -> Vec<f32> {
        let mut g = Lcg(seed);
        (0..rows * dim).map(|i| ((g.next() as f32 / (1u64 << 31) as f32) * 2.0 - 1.0) * 0.01 * (1.0 + (i / dim % 7) as f32)).collect()
    }

    fn table(codec: Codec, dim: usize, book: Vec<f32>) -> Table {
        Table { layer: 0, ple_index: 0, rows: 0, dim, offset: 0, fingerprint: String::new(), mult: vec![], sizes: vec![], offsets: vec![], codec, book }
    }

    #[test]
    fn codec_names_round_trip() {
        for (n, c) in [("q4r", Codec::Q4 { block: 128 }), ("q4b32", Codec::Q4 { block: 32 }), ("q4b16m", Codec::Q4Min { block: 16 }), ("l4b32", Codec::L4 { block: 32 }), ("vq8", Codec::Vq { sub: 8, stages: 1 }), ("vq4x2", Codec::Vq { sub: 4, stages: 2 }), ("int8", Codec::Int8)] {
            let c2 = Codec::parse(n, 128).unwrap();
            assert_eq!(c2, c);
            assert_eq!(Codec::parse(&c.name(), 128).unwrap(), c);
        }
        assert!(Codec::parse("q4b3", 128).is_err());
        assert!(Codec::parse("vq3", 128).is_err());
        assert!(Codec::parse("q4b0", 128).is_err());
        let sizes: Vec<usize> = ["q4r", "q4b32", "q4b16", "q4b32m", "q4b16m", "l4b32", "vq8", "vq4", "vq8x2", "vq4x2"].iter().map(|n| Codec::parse(n, 128).unwrap().record_bytes(128)).collect();
        assert_eq!(sizes, [66, 72, 80, 80, 96, 72, 18, 34, 34, 66]);
    }

    /// Each scalar codec reads back within half a step of its block (plus bf16's rounding).
    #[test]
    fn scalar_codecs_read_back_within_a_step() {
        let dim = 128;
        let x = rnd_rows(40, dim, 7);
        for name in ["q4r", "q4b32", "q4b16", "q4b32m", "q4b16m"] {
            let c = Codec::parse(name, dim).unwrap();
            let t = table(c, dim, vec![]);
            let enc = Encoder::new(&t);
            let mut rec = vec![0u8; c.record_bytes(dim)];
            for row in x.chunks_exact(dim) {
                enc.encode(row, &mut rec).unwrap();
                let block = match c {
                    Codec::Q4 { block } | Codec::Q4Min { block } => block,
                    _ => unreachable!(),
                };
                let mut y = vec![0u16; dim];
                t.dequant_bf16(&rec, &mut y);
                for b in 0..dim / block {
                    let xs = &row[b * block..(b + 1) * block];
                    let (lo, hi) = xs.iter().fold((f32::MAX, f32::MIN), |(l, h), &v| (l.min(v), h.max(v)));
                    let amax = lo.abs().max(hi.abs());
                    let step = if matches!(c, Codec::Q4 { .. }) { amax / 8.0 } else { (hi - lo) / 15.0 };
                    for i in b * block..(b + 1) * block {
                        let v = f32::from_bits((y[i] as u32) << 16);
                        // Half a step, the clamp at +7·d on the symmetric side (a full step), f16 and bf16 roundings.
                        let bound = step * 1.01 + amax / 64.0;
                        assert!((row[i] - v).abs() <= bound, "{name} b {b} i {i}: {} -> {v} (step {step})", row[i]);
                    }
                }
            }
        }
        // Zeros stay zeros.
        for name in ["q4r", "q4b16m", "l4b32", "vq8"] {
            let c = Codec::parse(name, dim).unwrap();
            let t = table(c, dim, vec![0.5; c.book_len()]);
            let mut rec = vec![9u8; c.record_bytes(dim)];
            let note = Encoder::new(&t).encode(&vec![0f32; dim], &mut rec).unwrap();
            assert!(note.zero > 0, "{name}");
            let mut y = vec![1u16; dim];
            t.dequant_bf16(&rec, &mut y);
            assert!(y.iter().all(|&v| v & 0x7fff == 0), "{name}: {y:?}");
        }
    }

    /// The learned codecs: the levels are sorted in [−1, 1]; more stages, smaller error; k-means lowers its error.
    #[test]
    fn learned_codecs_lower_their_error() {
        let dim = 64;
        let x = rnd_rows(512, dim, 11);
        let err = |name: &str| -> f64 {
            let c = Codec::parse(name, dim).unwrap();
            let (book, learned) = learn(c, &x, dim, 12, 3, 1);
            for m in &learned.mse {
                assert!(m.last().unwrap() <= &(m[0] * 1.0001), "{name}: {m:?}");
            }
            let t = table(c, dim, book);
            let enc = Encoder::new(&t);
            let mut rec = vec![0u8; c.record_bytes(dim)];
            let (mut e, mut s) = (0f64, 0f64);
            for row in x.chunks_exact(dim) {
                enc.encode(row, &mut rec).unwrap();
                t.dequant_each(&rec, |j, y| {
                    e += ((row[j] - y) as f64).powi(2);
                    s += (row[j] as f64).powi(2);
                });
            }
            (e / s).sqrt()
        };
        let l4 = Codec::parse("l4b32", dim).unwrap();
        let (lv, _) = learn(l4, &x, dim, 10, 1, 1);
        assert!(lv.windows(2).all(|w| w[0] <= w[1]) && lv[0] >= -1.0 && lv[15] <= 1.0, "{lv:?}");
        let (e1, e2, e4) = (err("vq8"), err("vq8x2"), err("vq4"));
        assert!(e2 < e1 && e4 < e1, "vq8 {e1} vq8x2 {e2} vq4 {e4}");
        let (q, l) = (err("q4b32"), err("l4b32"));
        assert!(q < 0.15 && l < 0.15, "q4b32 {q} l4b32 {l}");
    }

    /// A file of each codec: written from the test checkpoint, parsed, its records as the encoder writes them; the int8
    /// file reads through `parse_any` to `ngram8`'s bytes.
    #[test]
    fn a_file_holds_the_encoded_rows() {
        let dir = temp("ngramq");
        let rows = checkpoint(&dir, &[7, 5]);
        let src = Source::read(&dir, 1, 0).unwrap();
        for name in ["q4r", "q4b4", "q4b4m", "l4b4", "vq4", "vq2x2"] {
            let out = dir.join(format!("{name}.bin"));
            let st = write(&dir, std::slice::from_ref(&src), &out, name, 3, Train { sample: 100, slices: 3, iters: 4, seed: 3 }, |_| {}).unwrap();
            assert_eq!(st.rows, 12);
            let bytes = std::fs::read(&out).unwrap();
            let tables = parse(&bytes).unwrap();
            let t = table_for(&tables, &src).unwrap();
            assert_eq!((t.rows, t.dim, t.offset % ALIGN, t.codec.name()), (12, 8, 0, Codec::parse(name, 8).unwrap().name()));
            assert_eq!(parse_any(&bytes).unwrap(), tables);
            let enc = Encoder::new(t);
            for (r, row) in rows.iter().enumerate() {
                let x: Vec<f32> = row.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
                let mut want = vec![0u8; t.record_bytes()];
                enc.encode(&x, &mut want).unwrap();
                assert_eq!(t.record(&bytes, r), &want[..], "{name} row {r}");
            }
            assert!(parse(&bytes[..bytes.len() - 1]).is_err());
        }
        let out8 = dir.join(ngram8::FILE_NAME);
        ngram8::write(&dir, std::slice::from_ref(&src), &out8, 2, |_| {}).unwrap();
        let bytes = std::fs::read(&out8).unwrap();
        let t = parse_any(&bytes).unwrap().remove(0);
        assert_eq!(t.codec, Codec::Int8);
        for r in 0..12 {
            let (mut a, mut b) = (vec![0u16; 8], vec![0u16; 8]);
            ngram8::dequant_bf16(&bytes[t.offset + r * 10..t.offset + r * 10 + 10], &mut a);
            t.dequant_bf16(t.record(&bytes, r), &mut b);
            assert_eq!(a, b);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
