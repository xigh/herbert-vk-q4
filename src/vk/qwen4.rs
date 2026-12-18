//! Qwen4 (`qwen4_moe`, Qwen4-35B-A3B) on the Qwen engine ([`super::engine::Engine`]): what `qwen3_5_moe` does not have.
//!
//! - The residual streams and their gated mixers (`Qwen4MoeTextGatedResidual`): weights [`HcW`], kernels in
//!   [`super::qwen4_kernels`].
//! - The n-gram embedding (PLE, `Qwen4MoeTextNGramEmbedding`): the rows of a token are gathered on the host ([`Ngram`]) from
//!   the checkpoint's 128 shards in place (mapped: 41 GB of which a token reads 16 rows of 256 bytes), written into a mapped
//!   buffer the step's PLE projection reads; the rest on the device ([`PleW`]).
//!
//! The hashes are transformers': for the order `n` (2, 3) and its `heads_per_ngram` heads, `(t₀·m₀ ⊕ t₁·m₁ [⊕ t₂·m₂]) mod
//! size_head + offset_head`, `tₖ` the token `k` steps back in the current segment, else `eos` (a segment starts after each
//! `eos`, and the history before the first token is `eos`); `m`, the sizes and the offsets are the checkpoint's.
//!
//! The rows come from the checkpoint's bf16 shards, or from its int8 table (`ngram_int8.bin`, [`super::ngram8`], written by
//! herbert-jit-q4's `herbert-qwen4-ngram8`: 20.8 GB instead of 41), turned back into the engine's 16-bit format on the host
//! as they are copied ([`open_tables`], `--tune ple.ngram`).

use super::memory::Buffer;
use crate::core::config::Qwen4;
use crate::core::error::{HerbertError, Result};
use crate::model::Checkpoint;
use super::ngram8;
use super::ngramq;
use memmap2::Mmap;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// One gated mixer of the streams: its norm (`[hc][h]`), `[down; inject]` (`lowrank + hc` rows of `hc·h`; the model's last
/// mixer has `lowrank` rows) and `up` (`hc·h` rows of `lowrank`); the two matrices keyed for their quantised copies.
#[derive(Clone, Copy)]
pub(crate) struct HcW {
    pub norm: Buffer,
    pub dn: Buffer,
    pub up: Buffer,
}

/// A PLE layer's device part: `[key_proj; value_proj]` (`(hc + 1)·h` rows of `ple_dim`), the three norms (`[hc][h]`), the conv's
/// taps (`[hc·h][taps]`), and the conv's history (f32 `[hc·h][(taps − 1)·ngram]`).
#[derive(Clone, Copy)]
pub(crate) struct PleW {
    pub kv: Buffer,
    pub wk: Buffer,
    pub wq: Buffer,
    pub wc: Buffer,
    pub conv_w: Buffer,
    pub state: Buffer,
}

/// A layer's mixers of the streams, before its mixer and before its MLP, and its PLE.
#[derive(Clone, Copy)]
pub(crate) struct LayerHc {
    pub attn: HcW,
    pub mlp: HcW,
    pub ple: Option<PleW>,
}

/// The buffers of the decode (row 0) and of a prefill block (`rows` rows): the streams (f32), their normed copy, the second
/// output buffer (the first is `Acts::x`), `dn` (rows of `Qwen4::dn_rows`), `u`, `up`, the PLE projection's output and its
/// input (mapped, written by the host before every step or block), and the block's PLE `gv`, `gvn` (f32).
#[derive(Clone, Copy)]
pub(crate) struct Acts4 {
    pub hx: Buffer,
    pub hn: Buffer,
    pub y1: Buffer,
    pub dn: Buffer,
    pub u: Buffer,
    pub up: Buffer,
    pub kv: Buffer,
    pub ple_e: Buffer,
    pub gv: Buffer,
    pub gvn: Buffer,
    /// The streams' second buffer (`q4.preparts`: [`super::qwen4_kernels::hc_pre_split`] reads one and writes the other).
    pub hx2: Buffer,
    /// The experts' SwiGLU (`q4.edswiglu`), `[top_k][inter]`.
    pub eh: Buffer,
    /// `q4.dnsplitk`: the split-K partials of `[down; inject]` (f32 `[S][rows][dn_rows]`).
    pub pk: Buffer,
    /// The QSA indexer's `qk` of the rows (16-bit `[rows][qk_width]`; a placeholder without the indexer).
    pub iqk: Buffer,
}

/// The decode's pipelines (indices into the engine's list).
#[derive(Clone, Copy)]
pub(crate) struct Kernels4 {
    pub pre_init: usize,
    pub pre_inj: usize,
    pub pre_inj_only: usize,
    pub pre_keep: usize,
    pub act: usize,
    pub mix: usize,
    pub mv_dn: usize,
    pub mv_dn_last: usize,
    pub mv_up: usize,
    pub mv_kv: usize,
    pub ple: usize,
    /// The decode's forms (`q4.dn*`, `q4.up*`): `[down; inject]`, the last mixer's `down`, `up`, each with its groups; `up_fuse`
    /// the bits of `q4.upfuse` in effect (`hc_act` and `hc_mix` then not dispatched).
    pub dn_o: (usize, u32),
    pub dn_last_o: (usize, u32),
    pub up_o: (usize, u32),
    pub up_fuse: u32,
    /// `q4.preparts`: `hc_pre_split`, the injection and norm over more groups (`usize::MAX`: none).
    pub pre_split: (usize, u32),
    /// The other projections of the decode split over K to the bit (`q4.osplit`, `q4.psplit`, `q4.sgsplit`; `MvOpt::exact`),
    /// each with its groups: attention's `o`, the DeltaNet's `out`, its `proj`, attention's `qkv`, the shared expert's gate·up;
    /// `None` when no key asks.
    pub xs: Option<[(usize, u32); 5]>,
    /// `q4.dnfuse`: the DeltaNet's conv, L2 norms and gates in one dispatch (bit 0), its `out` with the gated norm in its
    /// input, and its groups (bit 1); `usize::MAX` when not asked.
    pub dn_cl: usize,
    pub dn_outn: (usize, u32),
    /// `q4.glu`: the shared expert's gate·up and the experts' with the SwiGLU in their epilogue (`usize::MAX`: none).
    pub glu_s: (usize, u32),
    pub glu_e: (usize, u32),
    /// `q4.pair`: [router | shared gate·up], [experts' gate·up | shared down] (`usize::MAX`: none).
    pub pair_a: usize,
    pub pair_b: usize,
    /// `q4.pf`: [`up` | prefetch], [`[down; inject]` | prefetch] of the attention's `qkv` (index 0) and of the DeltaNet's `proj`
    /// (1), and [`qkv` | prefetch `o`], [`proj` | prefetch `out`], with the prefetch's groups (`usize::MAX`: none).
    pub pf_up: [usize; 2],
    pub pf_dn: [usize; 2],
    pub pf_qkv: usize,
    pub pf_proj: usize,
    pub pf_groups: u32,
}

/// The block prefill's pipelines: the row forms of the mixers' kernels and of the PLE, and the 16-bit GEMMs of the mixers'
/// matrices (`usize::MAX` when the quantised GEMMs take them).
#[derive(Clone, Copy)]
pub(crate) struct Prefill4 {
    pub pre_init: usize,
    pub pre_inj: usize,
    pub pre_inj_only: usize,
    pub pre_keep: usize,
    pub act: usize,
    pub mix: usize,
    pub ple_gate: usize,
    pub ple_conv: usize,
    pub gemm_dn: usize,
    pub gemm_up: usize,
    pub gemm_kv: usize,
    /// `q4.dnsplitk=S` (S ≥ 2): `[down; inject]` (K = hc·h long, N = dn_rows narrow) as the int8 GEMM over S slices of K, its
    /// f32 partials summed by `gemm_splitk_reduce`: `(quant, gemm, reduce, bm, bn, S)`.
    pub dn_splitk: Option<(usize, usize, usize, u32, u32, u32)>,
}

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

fn splitmix64(v: u64) -> u64 {
    let v = v.wrapping_add(SPLITMIX_GAMMA);
    let v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^ (v >> 31)
}

/// transformers' `_build_layer_multipliers`: checked against the checkpoint's.
pub fn layer_multipliers(vocab: u64, ngram: usize, ple_index: u64, seed: u64) -> Vec<i64> {
    let max_long = (1u64 << 63) - 1;
    let half = (max_long / vocab.max(1) / 2).max(1);
    let base = seed.wrapping_add(10007u64.wrapping_mul(ple_index));
    (0..ngram as u64).map(|i| (2 * (splitmix64(base.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(i + 1))) % half) + 1) as i64).collect()
}

/// The n-gram rows of one PLE layer, read from the checkpoint's shards in place, and the token history they hash.
pub struct Ngram {
    maps: Vec<Mmap>,
    /// Per shard: (mapping, byte offset of its first row, rows), in row order.
    shards: Vec<(usize, usize, usize)>,
    starts: Vec<usize>,
    dim: usize,
    mult: Vec<i64>,
    sizes: Vec<i64>,
    offsets: Vec<i64>,
    heads_per_ngram: usize,
    ngram: usize,
    eos: u32,
    /// The last tokens fed (`prev[0]` the latest) and how many of the current segment precede the next token.
    prev: Vec<u32>,
    seg: usize,
    /// The table file's mapping (int8 or Q4, `herbert-qwen4-ngram8` / `herbert-qwen4-ngramq`) and this layer's table in it,
    /// the rows read from there (`maps`, `shards` and `starts` then empty).
    int8: Option<(Arc<Mmap>, ngramq::Table)>,
    /// The same file, its records read by `pread` into a buffer instead of the mapping (`ple.pread`, default 1: no page
    /// fault on the mapping, as herbert-jit-q4's `ple.pread`).
    int8_file: Option<Arc<std::fs::File>>,
}

/// The n-gram tables of `q`'s PLE layers, from where `setting` (`--tune ple.ngram`) says: `""`/`auto`, the int8 file of
/// the model's directory (`ngram_int8.bin`) when it is there and was written from this checkpoint, else the bf16 shards
/// (a file that does not match is said and left aside); `bf16`, the shards; `int8` or a path, that file, an error when it
/// is missing or does not match. The int8 rows open no shard of n-gram rows.
pub fn open_tables(dir: &Path, ck: &Checkpoint, q: &Qwen4, vocab: usize, setting: &str, pread: bool) -> Result<Vec<Ngram>> {
    let bf16 = || q.ple_layers.iter().enumerate().map(|(i, &l)| Ngram::open(dir, ck, q, l, i, vocab)).collect::<Result<Vec<_>>>();
    let files = ngram8::Want::parse(setting, dir).files(dir);
    if files.is_empty() {
        eprintln!("[qwen4] n-gram rows: bf16, from the checkpoint's shards (ple.ngram={setting}{})", if setting.is_empty() || setting == "auto" { ", no ngram_q4b32.bin nor ngram_int8.bin in the model's directory" } else { "" });
        return bf16();
    }
    for (path, demanded) in files {
        let tried = (|| -> std::result::Result<Vec<Ngram>, String> {
            let f = std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            // SAFETY: read-only mapping of a file written once, by rename.
            let map = Arc::new(unsafe { Mmap::map(&f) }.map_err(|e| format!("{}: {e}", path.display()))?);
            // Rows read at random: no read-around on a page fault (the kernel's default read 128 KiB around each faulted page,
            // ≈ 2 GB of disk for p1k's 19 000 rows on a cold table; `HERBERT_NGRAM_RANDOM=0` keeps the default).
            if std::env::var("HERBERT_NGRAM_RANDOM").map(|v| v.trim() != "0").unwrap_or(true) {
                #[cfg(unix)]
                let _ = map.advise(memmap2::Advice::Random);
            }
            let file = Arc::new(f.try_clone().map_err(|e| format!("{}: {e}", path.display()))?);
            let tables = ngramq::parse_any(&map).map_err(|e| format!("{}: {e}", path.display()))?;
            q.ple_layers
                .iter()
                .enumerate()
                .map(|(i, &l)| {
                    let src = ngram8::Source::read(dir, l, i)?;
                    let t = ngramq::table_for(&tables, &src).map_err(|e| format!("{}: {e}", path.display()))?.clone();
                    let mut n = Ngram::from_int8(q, src, map.clone(), t, vocab)?;
                    n.int8_file = pread.then(|| file.clone());
                    Ok(n)
                })
                .collect()
        })();
        match tried {
            Ok(tables) => {
                let real = std::fs::canonicalize(&path).ok().filter(|r| r != &path).map_or(String::new(), |r| format!(" → {}", r.display()));
                eprintln!("[qwen4] n-gram rows: {}, from {}{real} ({} bytes, ple.ngram={}, ple.pread={})", tables.first().and_then(|t| t.int8.as_ref()).map_or("?".to_string(), |m| m.1.codec.name()), path.display(), tables.first().and_then(|t| t.int8.as_ref()).map_or(0, |m| m.0.len()), if setting.is_empty() { "auto" } else { setting }, pread as u32);
                return Ok(tables);
            }
            Err(e) if demanded => return Err(HerbertError::ModelLoad(format!("ple.ngram: {e}"))),
            Err(e) => eprintln!("[qwen4] n-gram rows: {e}; left aside (rewrite the table with herbert-qwen4-ngramq or herbert-qwen4-ngram8)"),
        }
    }
    eprintln!("[qwen4] n-gram rows: bf16, from the checkpoint's shards (no table of the model's directory matches)");
    bf16()
}

impl Ngram {
    /// The rows of `src`'s layer from table `t` of the int8 file `map`.
    fn from_int8(q: &Qwen4, src: ngram8::Source, map: Arc<Mmap>, t: ngramq::Table, vocab: usize) -> std::result::Result<Ngram, String> {
        let heads = (q.ngram - 1) * q.heads_per_ngram;
        let layer = src.layer;
        if src.mult.len() != q.ngram || src.sizes.len() != heads || src.offsets.len() != heads || src.sizes.iter().any(|&s| s <= 0) || src.offsets.iter().any(|&o| o < 0) {
            return Err(format!("PLE of layer {layer}: {} multipliers, {} sizes, {} offsets (expected {}, {heads}, {heads})", src.mult.len(), src.sizes.len(), src.offsets.len(), q.ngram));
        }
        if t.dim * heads != q.ple_dim {
            return Err(format!("PLE of layer {layer}: rows of {} × {heads} heads ≠ ple_embed_dim {}", t.dim, q.ple_dim));
        }
        let ours = layer_multipliers(vocab as u64, q.ngram, src.ple_index as u64, 1234);
        if ours != src.mult {
            eprintln!("[qwen4] PLE of layer {layer}: the checkpoint's multipliers {:?} differ from the seed 1234's {ours:?}: the checkpoint's are used", src.mult);
        }
        eprintln!("[qwen4] PLE of layer {layer}: int8 table, {} rows of {}, {heads} heads, multipliers {:?}", t.rows, t.dim, src.mult);
        Ok(Ngram {
            maps: Vec::new(),
            shards: Vec::new(),
            starts: Vec::new(),
            dim: t.dim,
            mult: src.mult,
            sizes: src.sizes,
            offsets: src.offsets,
            heads_per_ngram: q.heads_per_ngram,
            ngram: q.ngram,
            eos: q.eos,
            prev: vec![q.eos; q.ngram - 1],
            seg: 0,
            int8: Some((map, t)),
            int8_file: None,
        })
    }

    /// The layer `layer`'s tables (its `ple_index`-th PLE layer).
    pub fn open(dir: &Path, ck: &Checkpoint, q: &Qwen4, layer: usize, ple_index: usize, vocab: usize) -> Result<Ngram> {
        let key = |f: &str| format!("{layer}.ple.ple_embedding.{f}");
        let mult = ck.i64s(&key("layer_multipliers"))?;
        let sizes = ck.i64s(&key("ngram_heads_vocab_sizes"))?;
        let offsets = ck.i64s(&key("ngram_heads_offsets"))?;
        let heads = (q.ngram - 1) * q.heads_per_ngram;
        if mult.len() != q.ngram || sizes.len() != heads || offsets.len() != heads {
            return Err(HerbertError::ModelLoad(format!("PLE of layer {layer}: {} multipliers, {} sizes, {} offsets (expected {}, {heads}, {heads})", mult.len(), sizes.len(), offsets.len(), q.ngram)));
        }
        let ours = layer_multipliers(vocab as u64, q.ngram, ple_index as u64, 1234);
        if ours != mult {
            eprintln!("[qwen4] PLE of layer {layer}: the checkpoint's multipliers {mult:?} differ from the seed 1234's {ours:?}: the checkpoint's are used");
        }
        // The shards, from the index: `…layers.{layer}.ple.ple_embedding.ngram_embedding.shard_{i}.weight`.
        #[derive(serde::Deserialize)]
        struct Index {
            weight_map: HashMap<String, String>,
        }
        let index: Index = serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json"))?)?;
        let prefix = format!("model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_");
        let mut names: Vec<(usize, String, String)> = index
            .weight_map
            .iter()
            .filter_map(|(k, f)| Some((k.strip_prefix(&prefix)?.strip_suffix(".weight")?.parse().ok()?, k.clone(), f.clone())))
            .collect();
        names.sort();
        if names.is_empty() || names.iter().enumerate().any(|(i, n)| n.0 != i) {
            return Err(HerbertError::ModelLoad(format!("PLE of layer {layer}: the n-gram shards are missing or not numbered 0..")));
        }
        let mut file_map: HashMap<String, usize> = HashMap::new();
        let mut maps: Vec<Mmap> = Vec::new();
        let (mut shards, mut starts, mut dim, mut total) = (Vec::new(), Vec::new(), 0usize, 0usize);
        for (_, name, file) in &names {
            let m = match file_map.get(file) {
                Some(&m) => m,
                None => {
                    let f = std::fs::File::open(dir.join(file)).map_err(|e| HerbertError::ModelLoad(format!("{file}: {e}")))?;
                    // SAFETY: read-only mapping of a checkpoint file nobody modifies meanwhile.
                    let map = unsafe { Mmap::map(&f) }.map_err(|e| HerbertError::ModelLoad(format!("{file}: {e}")))?;
                    if std::env::var("HERBERT_NGRAM_RANDOM").map(|v| v.trim() != "0").unwrap_or(true) {
                        #[cfg(unix)]
                        let _ = map.advise(memmap2::Advice::Random);
                    }
                    maps.push(map);
                    file_map.insert(file.clone(), maps.len() - 1);
                    maps.len() - 1
                }
            };
            let st = safetensors::SafeTensors::deserialize(&maps[m][..]).map_err(|e| HerbertError::ModelLoad(format!("{file}: {e}")))?;
            let view = st.tensor(name).map_err(|e| HerbertError::ModelLoad(format!("{name}: {e}")))?;
            let shape = view.shape().to_vec();
            if view.dtype() != safetensors::Dtype::BF16 || shape.len() != 2 || (dim != 0 && shape[1] != dim) {
                return Err(HerbertError::ModelLoad(format!("{name}: {:?} {shape:?}, bf16 rows of one width expected", view.dtype())));
            }
            dim = shape[1];
            let off = view.data().as_ptr() as usize - maps[m].as_ptr() as usize;
            starts.push(total);
            shards.push((m, off, shape[0]));
            total += shape[0];
        }
        if dim * heads != q.ple_dim {
            return Err(HerbertError::ModelLoad(format!("PLE of layer {layer}: rows of {dim} × {heads} heads ≠ ple_embed_dim {}", q.ple_dim)));
        }
        let last = offsets[heads - 1] + sizes[heads - 1];
        if last as usize > total {
            return Err(HerbertError::ModelLoad(format!("PLE of layer {layer}: the heads reach row {last}, the shards hold {total}")));
        }
        eprintln!("[qwen4] PLE of layer {layer}: {} shards, {total} rows of {dim}, {heads} heads, multipliers {mult:?}", shards.len());
        Ok(Ngram { maps, shards, starts, dim, mult, sizes, offsets, heads_per_ngram: q.heads_per_ngram, ngram: q.ngram, eos: q.eos, prev: vec![q.eos; q.ngram - 1], seg: 0, int8: None, int8_file: None })
    }

    /// A new conversation: the history is `eos`.
    pub fn reset(&mut self) {
        self.prev.iter_mut().for_each(|p| *p = self.eos);
        self.seg = 0;
    }

    /// The global rows of `token` given the history, in the order transformers concatenates them (order 2's heads, then 3's).
    pub fn rows(&self, token: u32) -> Vec<usize> {
        self.rows_after(&self.prev, self.seg, token)
    }

    /// [`Ngram::rows`] after the history `(prev, seg)`.
    fn rows_after(&self, prev: &[u32], seg: usize, token: u32) -> Vec<usize> {
        // tₖ: k steps back within the segment, else eos.
        let t: Vec<i64> = (0..self.ngram).map(|k| if k == 0 { token } else if seg >= k { prev[k - 1] } else { self.eos } as i64).collect();
        let mut rows = Vec::with_capacity(self.sizes.len());
        for n in 2..=self.ngram {
            let mut mixed = t[0].wrapping_mul(self.mult[0]);
            for (p, tp) in t.iter().enumerate().take(n).skip(1) {
                mixed ^= tp.wrapping_mul(self.mult[p]);
            }
            for hh in 0..self.heads_per_ngram {
                let head = (n - 2) * self.heads_per_ngram + hh;
                rows.push((mixed.rem_euclid(self.sizes[head]) + self.offsets[head]) as usize);
            }
        }
        rows
    }

    /// Asks the kernel to read ahead the rows of `tokens` fed from the current history (`madvise(WILLNEED)` on their pages):
    /// the reads of a cold table go to the disk all at once instead of one page fault after another as [`Ngram::feed`] copies
    /// them (the int8 table out of the page cache: p1k's prefill 1.07 → 3.31 s, the decode 106 → 86 tok/s, 2026-12-07).
    pub fn prefetch(&self, tokens: &[u32]) {
        let (mut prev, mut seg) = (self.prev.clone(), self.seg);
        let page = 4096usize;
        // Many tokens (a prompt): the rows' first bytes read by 32 threads at once, the page faults in flight together (one
        // `madvise` after another did not overlap on the test machine's NVMe); one token: `madvise`.
        if tokens.len() > 16 {
            let mut addrs: Vec<usize> = Vec::with_capacity(tokens.len() * self.sizes.len());
            for &token in tokens {
                for r in self.rows_after(&prev, seg, token) {
                    let p = match &self.int8 {
                        Some((map, t)) => t.record(map, r).as_ptr() as usize,
                        None => {
                            let s = self.starts.partition_point(|&st| st <= r) - 1;
                            let (m, off, _) = self.shards[s];
                            self.maps[m].as_ptr() as usize + off + (r - self.starts[s]) * self.dim * 2
                        }
                    };
                    addrs.push(p);
                }
                for k in (1..prev.len()).rev() {
                    prev[k] = prev[k - 1];
                }
                prev[0] = token;
                seg = if token == self.eos { 0 } else { seg + 1 };
            }
            let threads: usize = std::env::var("HERBERT_NGRAM_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
            let chunk = addrs.len().div_ceil(threads).max(1);
            std::thread::scope(|sc| {
                for part in addrs.chunks(chunk) {
                    sc.spawn(move || {
                        let mut acc = 0u8;
                        for &a in part {
                            // SAFETY: the address is inside a live read-only mapping held by `self` for the scope.
                            acc ^= unsafe { std::ptr::read_volatile(a as *const u8) };
                        }
                        std::hint::black_box(acc);
                    });
                }
            });
            return;
        }
        for &token in tokens {
            for r in self.rows_after(&prev, seg, token) {
                let (map, at, len): (&Mmap, usize, usize) = match &self.int8 {
                    Some((map, t)) => {
                        let rec = t.record(map, r);
                        (map, rec.as_ptr() as usize - map.as_ptr() as usize, rec.len())
                    }
                    None => {
                        let s = self.starts.partition_point(|&st| st <= r) - 1;
                        let (m, off, _) = self.shards[s];
                        (&self.maps[m], off + (r - self.starts[s]) * self.dim * 2, self.dim * 2)
                    }
                };
                let start = at / page * page;
                #[cfg(unix)]
                let _ = map.advise_range(memmap2::Advice::WillNeed, start, at + len - start);
            }
            for k in (1..prev.len()).rev() {
                prev[k] = prev[k - 1];
            }
            prev[0] = token;
            seg = if token == self.eos { 0 } else { seg + 1 };
        }
    }

    /// Global row `r` into `out` (`dim` values in the engine's 16-bit format; the int8 / Q4 table's value whole in f16, rounded
    /// to bf16 in the bf16 build): from a `pread` of its record (`ple.pread`), else from the mapping.
    fn copy_row(&self, r: usize, out: &mut [u16]) {
        let put = |j: usize, v: f32, out: &mut [u16]| out[j] = if crate::core::half16::F16 { crate::core::half16::from_f32(v) } else { ngram8::bf16_from_f32(v) };
        if let Some((map, t)) = &self.int8 {
            #[cfg(unix)]
            if let Some(file) = &self.int8_file {
                use std::os::unix::fs::FileExt;
                let mut buf = [0u8; 1024];
                let n = t.record_bytes();
                if n <= buf.len() && file.read_exact_at(&mut buf[..n], (t.offset + r * n) as u64).is_ok() {
                    t.dequant_each(&buf[..n], |j, v| put(j, v, out));
                    return;
                }
            }
            t.dequant_each(t.record(map, r), |j, v| put(j, v, out));
            return;
        }
        let s = self.starts.partition_point(|&st| st <= r) - 1;
        let (m, off, _) = self.shards[s];
        let at = off + (r - self.starts[s]) * self.dim * 2;
        let src = &self.maps[m][at..at + self.dim * 2];
        for (j, b) in src.chunks_exact(2).enumerate() {
            let bits = u16::from_le_bytes([b[0], b[1]]);
            out[j] = if crate::core::half16::F16 { crate::core::half16::from_f32(f32::from_bits((bits as u32) << 16)) } else { bits };
        }
    }

    /// `token` into the history.
    fn advance(&mut self, token: u32) {
        for k in (1..self.prev.len()).rev() {
            self.prev[k] = self.prev[k - 1];
        }
        self.prev[0] = token;
        self.seg = if token == self.eos { 0 } else { self.seg + 1 };
    }

    /// Writes `token`'s embedding (`heads × dim` values, in the engine's 16-bit format) into `out`, then takes `token` into
    /// the history.
    pub fn feed(&mut self, token: u32, out: &mut [u16]) {
        let dim = self.dim;
        for (i, r) in self.rows(token).into_iter().enumerate() {
            self.copy_row(r, &mut out[i * dim..(i + 1) * dim]);
        }
        self.advance(token);
    }

    /// [`Ngram::feed`] of `tokens` in order (row `i`'s embedding at `out[i · heads · dim..]`): the rows hashed here, then copied
    /// by `threads` threads, whose reads of a cold table overlap on the disk (herbert-jit-q4's `feed_rows`). The same bytes.
    pub fn feed_rows(&mut self, tokens: &[u32], out: &mut [u16], threads: usize) {
        let mut all: Vec<usize> = Vec::with_capacity(tokens.len() * self.sizes.len());
        for &token in tokens {
            all.extend(self.rows(token));
            self.advance(token);
        }
        let dim = self.dim;
        let threads = threads.clamp(1, all.len().max(1));
        let per = all.len().div_ceil(threads);
        let this = &*self;
        std::thread::scope(|scope| {
            for (rows, out) in all.chunks(per).zip(out[..all.len() * dim].chunks_mut(per * dim)) {
                scope.spawn(move || {
                    for (i, &r) in rows.iter().enumerate() {
                        this.copy_row(r, &mut out[i * dim..(i + 1) * dim]);
                    }
                });
            }
        });
    }

    /// The history, for a snapshot: `(prev, seg)`.
    pub fn context(&self) -> (Vec<u32>, usize) {
        (self.prev.clone(), self.seg)
    }

    pub fn set_context(&mut self, c: &(Vec<u32>, usize)) {
        self.prev.clone_from(&c.0);
        self.seg = c.1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The multipliers transformers derives for Qwen4-35B-A3B's PLE (vocab 248 320, n-grams of 3, PLE index 0, seed 1234) are
    /// odd and below `max_long / vocab`.
    #[test]
    fn multipliers_are_odd_and_bounded() {
        let m = layer_multipliers(248_320, 3, 0, 1234);
        assert_eq!(m.len(), 3);
        for v in m {
            assert!(v % 2 == 1 && (v as u64) < ((1u64 << 63) - 1) / 248_320);
        }
    }

    /// The int8 table (`ngram8`'s test checkpoint, its shards of rows alone gone) gives each row a token reads as the
    /// quantised row reads back.
    #[test]
    fn int8_rows_are_the_shards_rows_quantised() {
        use crate::vk::ngram8::tests::{checkpoint, temp};
        let dir = temp("qwen4-vk");
        let rows = checkpoint(&dir, &[7, 5]);
        let src = ngram8::Source::read(&dir, 1, 0).unwrap();
        ngram8::write(&dir, std::slice::from_ref(&src), &dir.join(ngram8::FILE_NAME), 2, |_| {}).unwrap();
        std::fs::remove_file(dir.join("a.safetensors")).unwrap();
        let src = ngram8::Source::read(&dir, 1, 0).unwrap();
        let map = Arc::new(unsafe { Mmap::map(&std::fs::File::open(dir.join(ngram8::FILE_NAME)).unwrap()) }.unwrap());
        let t = ngram8::table_for(&ngram8::parse(&map).unwrap(), &src).unwrap().clone();
        let q = Qwen4 { hc: 0, lowrank: 0, ple_layers: vec![1], ple_dim: 16, ple_conv: 0, ngram: 3, heads_per_ngram: 1, eos: 2, budget: 0, compress: 0, index_heads: 4, index_dim: 128 };
        let mut n = Ngram::from_int8(&q, src, map.clone(), crate::vk::ngramq::Table::from_int8(t), 50).unwrap();
        for token in [5u32, 9, 2, 7, 7, 1, 30] {
            let mut want = Vec::new();
            for r in n.rows(token) {
                let mut rec = vec![0u8; 10];
                ngram8::quantize_row(&rows[r], &mut rec).unwrap();
                ngram8::dequant_each(&rec, |_, v| want.push(if crate::core::half16::F16 { crate::core::half16::from_f32(v) } else { ngram8::bf16_from_f32(v) }));
            }
            let mut out = vec![0u16; 16];
            n.feed(token, &mut out);
            assert_eq!(out, want, "token {token}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
