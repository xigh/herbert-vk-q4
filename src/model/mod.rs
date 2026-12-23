//! The checkpoint, read in place — Qwen3.5, text only.
//!
//! What enters: the model directory (`config.json`, the `*.safetensors`
//! shards). What comes out: the `Config` and every tensor the engine uses,
//! under a normalized name (`embed_tokens`, `norm`, `lm_head`,
//! `<layer>.<field>` such as `3.self_attn.q_proj.weight`), in the engine's
//! 16-bit format, row-major, or in f32 for the two DeltaNet vectors the CPU
//! engine keeps in f32 (`A_log`, `dt_bias`). The multi-token-prediction head
//! (`mtp.*`) and the vision tower are skipped. The names are those of
//! herbert-jit-bf16's `model/loader.rs`.
//!
//! `qwen3_5_moe`: the shared expert (`mlp.shared_expert.{gate,up,down}_proj`) is named as the dense MLP
//! (`mlp.{gate,up,down}_proj`), which the engine runs as such; the router (`mlp.gate`), the shared expert's gate
//! (`mlp.shared_expert_gate`) and the experts, stacked (`mlp.experts.gate_up_proj` `[experts][2·inter][hidden]`,
//! `mlp.experts.down_proj` `[experts][hidden][inter]`) or one tensor each (`mlp.experts.<e>.{gate,up,down}_proj.weight`),
//! keep their names. The experts are only quantised (`raw_bf16`): the f16 build's conversion leaves them out.
//!
//! The shards are mapped, not copied: in the bf16 build, a bf16 tensor is the
//! checkpoint's bytes, lent as they are to the upload.
//!
//! With the `f16` feature, the 16-bit tensors are converted to f16 (from
//! bf16, rounded to nearest even, `half16::from_f32`) on every core, once:
//! the result goes to a weight cache, `~/.cache/herbert/<model>/vk-f16_v1.herbcache`
//! (the root of herbert-avx's cache), which the next loads map in place of the
//! conversion. The cache is keyed by the model's identity (`config.json`, the
//! index, the shards' names and sizes, as herbert-avx) and the conversion's
//! version; `HERBERT_CACHE=0` converts without it. The loader counts what the
//! conversion changes: values beyond 65 504 (infinity), values that become
//! subnormal (under 2^-14, fewer bits) or zero; the cache keeps the count.

use crate::core::bf16::{bf16_to_f32, f32_to_bf16, Bf16};
use crate::core::config::Config;
use crate::core::error::{HerbertError, Result};
use memmap2::{Mmap, MmapMut};
use safetensors::SafeTensors;
use std::borrow::Cow;
use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

mod adapt;

/// A Hugging Face cache directory points at a snapshot; a plain directory is
/// used as is.
pub fn resolve_model_dir(model_dir: &Path) -> Result<PathBuf> {
    if model_dir.join("config.json").exists() {
        return Ok(model_dir.to_path_buf());
    }
    let snapshots = model_dir.join("snapshots");
    if !snapshots.is_dir() {
        return Ok(model_dir.to_path_buf());
    }
    let mut candidates: Vec<PathBuf> = std::fs::read_dir(&snapshots)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.join("config.json").exists())
        .collect();
    candidates.sort();
    candidates.pop().ok_or_else(|| HerbertError::ModelLoad(format!("no snapshot under {}", snapshots.display())))
}

/// What the conversion to f16 changed, over every 16-bit tensor.
#[derive(Default, Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct HalfStats {
    pub values: usize,
    pub overflow: usize,
    pub subnormal: usize,
    pub zeroed: usize,
    pub max_abs: f32,
}

impl HalfStats {
    fn add(&mut self, o: &HalfStats) {
        self.values += o.values;
        self.overflow += o.overflow;
        self.subnormal += o.subnormal;
        self.zeroed += o.zeroed;
        self.max_abs = self.max_abs.max(o.max_abs);
    }
}

/// The element type of a tensor's bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Bf16,
    F16,
    F32,
    /// Already in the engine's 16-bit format (the weight cache).
    Engine,
}

impl Kind {
    fn size(self) -> usize {
        if self == Kind::F32 {
            4
        } else {
            2
        }
    }
}

enum Mapping {
    File(Mmap),
    Anon(MmapMut),
}

impl Mapping {
    fn bytes(&self) -> &[u8] {
        match self {
            Mapping::File(m) => &m[..],
            Mapping::Anon(m) => &m[..],
        }
    }
}

struct Entry {
    shape: Vec<usize>,
    map: usize,
    offset: usize,
    bytes: usize,
    kind: Kind,
    keep_f32: bool,
    /// Read only by the quantisers (the experts): left out of the f16 conversion and its cache.
    raw_only: bool,
    /// Where the checkpoint's own bytes are (mapping, offset, kind): the f16 build re-points `map`/`offset` to its cache,
    /// the quantisers read these.
    raw: (usize, usize, Kind),
}

impl Entry {
    fn elements(&self) -> usize {
        self.bytes / self.kind.size()
    }
}

pub struct Checkpoint {
    pub dir: PathBuf,
    pub config: Config,
    maps: Vec<Mapping>,
    entries: HashMap<String, Entry>,
}

/// One checkpoint element as bf16, whatever its type.
#[inline]
fn bf16_at(src: &[u8], kind: Kind, i: usize) -> Bf16 {
    match kind {
        Kind::Bf16 | Kind::Engine => u16::from_le_bytes([src[2 * i], src[2 * i + 1]]),
        Kind::F16 => f32_to_bf16(half::f16::from_bits(u16::from_le_bytes([src[2 * i], src[2 * i + 1]])).to_f32()),
        Kind::F32 => f32_to_bf16(f32::from_le_bytes([src[4 * i], src[4 * i + 1], src[4 * i + 2], src[4 * i + 3]])),
    }
}

/// Elements `[from, from + dst.len())` of `src` in the engine's 16-bit format.
fn convert(src: &[u8], kind: Kind, from: usize, dst: &mut [Bf16], st: &mut HalfStats) {
    for (j, d) in dst.iter_mut().enumerate() {
        let b = bf16_at(src, kind, from + j);
        if !crate::core::half16::F16 || kind == Kind::Engine {
            *d = b;
            continue;
        }
        let x = bf16_to_f32(b);
        let a = x.abs();
        st.values += 1;
        st.max_abs = st.max_abs.max(a);
        if a > crate::core::half16::F16_MAX {
            st.overflow += 1;
        } else if a > 0.0 && a < crate::core::half16::F16_MIN_NORMAL {
            st.subnormal += 1;
        }
        let h = crate::core::half16::from_f32(x);
        if a > 0.0 && h & 0x7FFF == 0 {
            st.zeroed += 1;
        }
        *d = h;
    }
}

/// A pointer handed to the conversion threads; every thread writes its own range.
#[derive(Clone, Copy)]
struct Out(*mut Bf16);
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

/// One piece of conversion: `n` elements of `src` from `from`, written at `dst`.
struct Job<'a> {
    src: &'a [u8],
    kind: Kind,
    from: usize,
    n: usize,
    dst: Out,
}

/// The jobs on every core; the counts of every thread added together.
fn run_jobs(jobs: &[Job<'_>]) -> (HalfStats, usize) {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(jobs.len().max(1));
    let next = AtomicUsize::new(0);
    let mut total = HalfStats::default();
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut st = HalfStats::default();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(j) = jobs.get(i) else { break };
                        // SAFETY: the jobs write disjoint ranges of a mapping that outlives the scope.
                        let dst = unsafe { std::slice::from_raw_parts_mut(j.dst.0, j.n) };
                        convert(j.src, j.kind, j.from, dst, &mut st);
                    }
                    st
                })
            })
            .collect();
        for h in handles {
            total.add(&h.join().expect("conversion thread"));
        }
    });
    (total, threads)
}

/// Jobs of at most 4 M elements over `(name, entry, destination)`.
fn jobs_for<'a>(maps: &'a [Mapping], list: &[(&'a Entry, Out)]) -> Vec<Job<'a>> {
    const PIECE: usize = 4 << 20;
    let mut jobs = Vec::new();
    for (e, dst) in list {
        let src = &maps[e.map].bytes()[e.offset..e.offset + e.bytes];
        let n = e.elements();
        let mut from = 0;
        while from < n {
            let k = PIECE.min(n - from);
            jobs.push(Job { src, kind: e.kind, from, n: k, dst: Out(unsafe { dst.0.add(from) }) });
            from += k;
        }
    }
    jobs
}

/// Qwen4's MTP (`mtp.*`) read from the checkpoint ([`set_mtp`], before it is opened): its layer under `mtp.<field>`, its last
/// mixer under `mtp.hc_mixer.*`, `mtp.fc_embedding`, `mtp.fc_hidden` and their norms under their names.
static MTP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the next checkpoints opened read Qwen4's MTP tensors.
pub fn set_mtp(on: bool) {
    MTP.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The name of a tensor as the engine knows it, `None` when the engine does
/// not use it; and whether it is kept in f32.
fn normalize(name: &str) -> Option<(String, bool)> {
    if MTP.load(std::sync::atomic::Ordering::Relaxed) {
        if let Some(f) = name.strip_prefix("mtp.layers.0.") {
            return normalize(&format!("model.language_model.layers.999999.{f}")).map(|(n, k)| (n.replacen("999999.", "mtp.", 1), k));
        }
        if let Some(f) = name.strip_prefix("mtp.hyper_connection_mixer.") {
            return matches!(f, "hc_norm.weight" | "input_mix_weight_down.weight" | "input_mix_weight_up.weight").then(|| (format!("mtp.hc_mixer.{f}"), false));
        }
        if matches!(name, "mtp.fc_embedding.weight" | "mtp.fc_hidden.weight" | "mtp.pre_fc_norm_embedding.weight" | "mtp.pre_fc_norm_hidden.weight") {
            return Some((name.to_string(), false));
        }
    }
    let rest = name
        .strip_prefix("language_model.model.")
        .or_else(|| name.strip_prefix("model.language_model."))
        .or_else(|| name.strip_prefix("model."))
        .unwrap_or(name);
    // Qwen4's last gated mixer of the residual streams (`hyper_connection_mixer`), which feeds the head.
    if let Some(f) = rest.strip_prefix("hyper_connection_mixer.") {
        return matches!(f, "hc_norm.weight" | "input_mix_weight_down.weight" | "input_mix_weight_up.weight").then(|| (format!("hc_mixer.{f}"), false));
    }
    match rest {
        "embed_tokens.weight" => return Some(("embed_tokens".into(), false)),
        // LFM2's final norm.
        "norm.weight" | "embedding_norm.weight" => return Some(("norm".into(), false)),
        "lm_head.weight" => return Some(("lm_head".into(), false)),
        _ => {}
    }
    if name == "lm_head.weight" || name == "language_model.lm_head.weight" {
        return Some(("lm_head".into(), false));
    }
    let rest = rest.strip_prefix("layers.")?;
    let (index, field) = rest.split_once('.')?;
    let layer: usize = index.parse().ok()?;
    // LFM2's names (herbert-metal-q4's): its norms, MLP and attention under the engine's; the short conv keeps its own
    // (`conv.*`), `lfm2_moe`'s router, expert bias (f32) and experts (`feed_forward.experts.E.w{1,3,2}`) those of
    // `qwen3_5_moe`'s per-expert tensors.
    let lfm = match field {
        "operator_norm.weight" => Some("input_layernorm.weight"),
        "ffn_norm.weight" => Some("post_attention_layernorm.weight"),
        "feed_forward.w1.weight" => Some("mlp.gate_proj.weight"),
        "feed_forward.w3.weight" => Some("mlp.up_proj.weight"),
        "feed_forward.w2.weight" => Some("mlp.down_proj.weight"),
        "self_attn.out_proj.weight" => Some("self_attn.o_proj.weight"),
        "self_attn.q_layernorm.weight" => Some("self_attn.q_norm.weight"),
        "self_attn.k_layernorm.weight" => Some("self_attn.k_norm.weight"),
        "feed_forward.gate.weight" => Some("mlp.gate.weight"),
        "conv.in_proj.weight" | "conv.conv.weight" | "conv.out_proj.weight" => return Some((format!("{layer}.{field}"), false)),
        // LFM3: the gate per head, the sandwich norms.
        "self_attn.gate_proj.weight" | "post_operator_norm.weight" | "post_ffn_norm.weight" => return Some((format!("{layer}.{field}"), false)),
        "feed_forward.expert_bias" => return Some((format!("{layer}.mlp.expert_bias"), true)),
        _ => None,
    };
    if let Some(f) = lfm {
        return Some((format!("{layer}.{f}"), false));
    }
    if let Some((e, w)) = field.strip_prefix("feed_forward.experts.").and_then(|r| r.split_once('.')) {
        let proj = match w {
            "w1.weight" => "gate_proj.weight",
            "w3.weight" => "up_proj.weight",
            "w2.weight" => "down_proj.weight",
            _ => return None,
        };
        return e.parse::<usize>().is_ok().then(|| (format!("{layer}.mlp.experts.{e}.{proj}"), false));
    }
    // Qwen4: the gated mixers of the residual streams before the mixer and the MLP, the n-gram embedding (PLE) and what it
    // feeds; the QSA indexer is not read (every position visible up to `Qwen4::dense_positions`).
    if let Some(f) = field.strip_prefix("attn_hyper_connection.").or_else(|| field.strip_prefix("mlp_hyper_connection.")) {
        return matches!(f, "hc_norm.weight" | "input_mix_weight_down.weight" | "input_mix_weight_up.weight" | "block_inject_weight.weight").then(|| (format!("{layer}.{field}"), false));
    }
    if field.starts_with("ple.") {
        return Some((format!("{layer}.{field}"), false));
    }
    // `qwen3_5_moe`: the shared expert is the layer's dense MLP; the router, its gate and the experts keep their names.
    if let Some(proj) = field.strip_prefix("mlp.shared_expert.") {
        return matches!(proj, "gate_proj.weight" | "up_proj.weight" | "down_proj.weight").then(|| (format!("{layer}.mlp.{proj}"), false));
    }
    if matches!(field, "mlp.gate.weight" | "mlp.shared_expert_gate.weight" | "mlp.experts.gate_up_proj" | "mlp.experts.down_proj") {
        return Some((format!("{layer}.{field}"), false));
    }
    if let Some((e, proj)) = field.strip_prefix("mlp.experts.").and_then(|r| r.split_once('.')) {
        return (e.parse::<usize>().is_ok() && matches!(proj, "gate_proj.weight" | "up_proj.weight" | "down_proj.weight")).then(|| (format!("{layer}.{field}"), false));
    }
    // Granite 3 and 4: the router and the stacked experts under `qwen3_5_moe`'s names; the shared MLP and Mamba2, which
    // `adapt` lays out as the dense MLP and the DeltaNet.
    let alias = match field {
        "block_sparse_moe.router.layer.weight" => Some("mlp.gate.weight"),
        "block_sparse_moe.input_linear.weight" => Some("mlp.experts.gate_up_proj"),
        "block_sparse_moe.output_linear.weight" => Some("mlp.experts.down_proj"),
        _ => None,
    };
    if let Some(a) = alias {
        return Some((format!("{layer}.{a}"), false));
    }
    if matches!(
        field,
        "self_attn.q_proj.bias" | "self_attn.k_proj.bias" | "self_attn.v_proj.bias" | "shared_mlp.input_linear.weight" | "shared_mlp.output_linear.weight"
    ) || field.starts_with("mamba.")
    {
        let f32_kept = matches!(field, "mamba.A_log" | "mamba.dt_bias" | "mamba.D" | "mamba.conv1d.bias");
        return Some((format!("{layer}.{field}"), f32_kept));
    }
    let f32_kept = matches!(field, "linear_attn.A_log" | "linear_attn.dt_bias");
    let used = matches!(
        field,
        "input_layernorm.weight"
            | "post_attention_layernorm.weight"
            | "self_attn.q_proj.weight"
            | "self_attn.k_proj.weight"
            | "self_attn.v_proj.weight"
            | "self_attn.o_proj.weight"
            | "self_attn.q_norm.weight"
            | "self_attn.k_norm.weight"
            | "self_attn.indexer.index_qk_proj.weight"
            | "self_attn.indexer.q_layernorm.weight"
            | "self_attn.indexer.k_layernorm.weight"
            | "mlp.gate_proj.weight"
            | "mlp.up_proj.weight"
            | "mlp.down_proj.weight"
            | "linear_attn.in_proj_qkv.weight"
            | "linear_attn.in_proj_z.weight"
            | "linear_attn.in_proj_a.weight"
            | "linear_attn.in_proj_b.weight"
            | "linear_attn.out_proj.weight"
            | "linear_attn.conv1d.weight"
            | "linear_attn.A_log"
            | "linear_attn.dt_bias"
            | "linear_attn.norm.weight"
    );
    used.then(|| (format!("{layer}.{field}"), f32_kept))
}

// ── the weight cache (f16 build) ──

const MAGIC: &[u8; 8] = b"HVKCACHE";
const HEADER_VERSION: u32 = 1;
/// The conversion's version: bump it when what is written changes.
const FORMAT_VERSION: u32 = 1;
const BACKEND: &str = "vk-f16";
/// The data starts after a page; each tensor on 64 bytes.
const DATA: usize = 4096;

#[derive(serde::Serialize, serde::Deserialize)]
struct CacheIndex {
    stats: HalfStats,
    tensors: Vec<CacheTensor>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct CacheTensor {
    name: String,
    offset: usize,
    bytes: usize,
}

/// The model's identity, as herbert-avx computes it: `config.json`, the
/// index, the shards' names and sizes.
fn model_hash(dir: &Path) -> std::io::Result<[u64; 2]> {
    let (mut h1, mut h2) = (DefaultHasher::new(), DefaultHasher::new());
    let config = std::fs::read(dir.join("config.json"))?;
    config.hash(&mut h1);
    config.hash(&mut h2);
    let index = dir.join("model.safetensors.index.json");
    if index.exists() {
        let b = std::fs::read(&index)?;
        b.hash(&mut h1);
        b.len().hash(&mut h2);
        b.hash(&mut h2);
    }
    let mut shards: Vec<(String, u64)> = Vec::new();
    for e in std::fs::read_dir(dir)? {
        let e = e?;
        let name = e.file_name().to_string_lossy().to_string();
        if name.ends_with(".safetensors") {
            shards.push((name, e.metadata()?.len()));
        }
    }
    shards.sort();
    for (n, s) in &shards {
        n.hash(&mut h1);
        s.hash(&mut h1);
        n.hash(&mut h2);
        s.hash(&mut h2);
    }
    0xDEADBEEFu64.hash(&mut h2);
    Ok([h1.finish(), h2.finish()])
}

fn cache_file(model_dir: &Path) -> Option<PathBuf> {
    if std::env::var("HERBERT_CACHE").map(|v| v.trim() == "0").unwrap_or(false) {
        return None;
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
    let name = model_dir.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| "unknown".into());
    Some(PathBuf::from(home).join(".cache").join("herbert").join(name).join(format!("{BACKEND}_v{FORMAT_VERSION}.herbcache")))
}

fn header(hash: [u64; 2], index_offset: u64, index_len: u64) -> [u8; 96] {
    let mut h = [0u8; 96];
    h[0..8].copy_from_slice(MAGIC);
    h[8..12].copy_from_slice(&HEADER_VERSION.to_le_bytes());
    h[12..16].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    h[16..16 + BACKEND.len()].copy_from_slice(BACKEND.as_bytes());
    h[48..56].copy_from_slice(&hash[0].to_le_bytes());
    h[56..64].copy_from_slice(&hash[1].to_le_bytes());
    h[64..72].copy_from_slice(&index_offset.to_le_bytes());
    h[72..80].copy_from_slice(&index_len.to_le_bytes());
    h
}

/// The cache, when it is there and matches this model and this conversion.
fn read_cache(path: &Path, hash: [u64; 2]) -> Option<(Mmap, CacheIndex)> {
    let mut f = std::fs::File::open(path).ok()?;
    let mut h = [0u8; 96];
    f.read_exact(&mut h).ok()?;
    let want = header(hash, 0, 0);
    if h[0..64] != want[0..64] {
        eprintln!("[loader] cache {}: another model or another conversion, rebuilt", path.display());
        return None;
    }
    let index_offset = u64::from_le_bytes(h[64..72].try_into().ok()?);
    let index_len = u64::from_le_bytes(h[72..80].try_into().ok()?);
    f.seek(SeekFrom::Start(index_offset)).ok()?;
    let mut json = vec![0u8; index_len as usize];
    f.read_exact(&mut json).ok()?;
    let index: CacheIndex = serde_json::from_slice(&json).ok()?;
    // SAFETY: read-only mapping of a file only this loader writes, by rename.
    let map = unsafe { Mmap::map(&f) }.ok()?;
    Some((map, index))
}

impl Checkpoint {
    pub fn load(model_dir: &Path) -> Result<Checkpoint> {
        Checkpoint::load_with(model_dir, true)
    }

    /// [`Checkpoint::load`], with the f16 build's conversion of every 16-bit tensor (the f16 cache) only when `convert`: an
    /// engine that uploads quantised copies instead of the 16-bit matrices reads the checkpoint's bf16 for them and converts its
    /// few small 16-bit tensors (norms, convolution) as it reads them (`bf16` then lends nothing and converts).
    pub fn load_with(model_dir: &Path, convert: bool) -> Result<Checkpoint> {
        let dir = resolve_model_dir(model_dir)?;
        let config = Config::from_file(&dir.join("config.json"))?;
        let index_path = dir.join("model.safetensors.index.json");
        let shards: Vec<String> = if index_path.exists() {
            #[derive(serde::Deserialize)]
            struct Index {
                weight_map: HashMap<String, String>,
            }
            let index: Index = serde_json::from_slice(&std::fs::read(&index_path)?)?;
            // Qwen4's n-gram rows are read apart (`vk::qwen4::Ngram`): a shard that holds nothing else is not mapped (with the
            // int8 table, it need not be there).
            let set: HashSet<String> = index.weight_map.iter().filter(|(k, _)| !k.contains(".ngram_embedding.")).map(|(_, f)| f.clone()).collect();
            let mut v: Vec<String> = set.into_iter().collect();
            v.sort();
            v
        } else {
            vec!["model.safetensors".to_string()]
        };
        let mut maps = Vec::new();
        let mut entries = HashMap::new();
        let mut skipped: BTreeMap<String, usize> = BTreeMap::new();
        for shard in &shards {
            let file = std::fs::File::open(dir.join(shard)).map_err(|e| HerbertError::ModelLoad(format!("{shard}: {e}")))?;
            // SAFETY: read-only mapping of a file nobody modifies meanwhile.
            let mapped = unsafe { Mmap::map(&file) }.map_err(|e| HerbertError::ModelLoad(format!("{shard}: {e}")))?;
            let base = mapped.as_ptr() as usize;
            {
                let st = SafeTensors::deserialize(&mapped[..])?;
                for (name, view) in st.tensors() {
                    let Some((key, keep_f32)) = normalize(&name) else {
                        *skipped.entry(name.split('.').take(2).collect::<Vec<_>>().join(".")).or_default() += 1;
                        continue;
                    };
                    // Qwen4's PLE tables of int64 (`layer_multipliers`, `ngram_heads_*`): kept as raw bytes, read by `i64s`.
                    let int64 = view.dtype() == safetensors::Dtype::I64;
                    let kind = match view.dtype() {
                        safetensors::Dtype::I64 => Kind::F32,
                        safetensors::Dtype::BF16 => Kind::Bf16,
                        safetensors::Dtype::F16 => Kind::F16,
                        safetensors::Dtype::F32 => Kind::F32,
                        d => return Err(HerbertError::ModelLoad(format!("unsupported dtype {d:?} for {name}"))),
                    };
                    let data = view.data();
                    let offset = data.as_ptr() as usize - base;
                    // The experts, and Qwen4's n-gram rows (41 GB, read a few rows a token from the mapping), stay out of the f16
                    // conversion.
                    let raw_only = key.contains(".mlp.experts.") || key.contains(".ngram_embedding.") || int64;
                    let e = Entry { shape: view.shape().to_vec(), map: maps.len(), offset, bytes: data.len(), kind, keep_f32, raw_only, raw: (maps.len(), offset, kind) };
                    entries.insert(key, e);
                }
            }
            maps.push(Mapping::File(mapped));
        }
        if !skipped.is_empty() {
            let list: Vec<String> = skipped.iter().map(|(p, n)| format!("{p}.* ×{n}")).collect();
            eprintln!("[loader] skipped: {}", list.join(", "));
        }
        let mut ck = Checkpoint { dir, config, maps, entries };
        if !ck.config.model_type.starts_with("qwen3_5") && !ck.config.model_type.starts_with("qwen4") {
            let started = Instant::now();
            ck.adapt()?;
            eprintln!("[loader] {} laid out as Qwen3.5's tensors in {:.1} s", ck.config.model_type, started.elapsed().as_secs_f64());
        }
        if crate::core::half16::F16 && convert {
            ck.convert_to_f16(model_dir)?;
        }
        Ok(ck)
    }

    /// The f16 build: every 16-bit tensor from the cache, or converted on every
    /// core (and written to the cache).
    fn convert_to_f16(&mut self, model_dir: &Path) -> Result<()> {
        let started = Instant::now();
        let mut names: Vec<String> = self.entries.iter().filter(|(_, e)| !e.keep_f32 && !e.raw_only).map(|(k, _)| k.clone()).collect();
        names.sort();
        let path = cache_file(model_dir);
        let hash = model_hash(&self.dir).ok();
        if let (Some(p), Some(h)) = (&path, hash) {
            if let Some((map, index)) = read_cache(p, h) {
                let known: HashMap<&str, &CacheTensor> = index.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
                let complete = names.iter().all(|n| known.get(n.as_str()).is_some_and(|t| t.bytes == self.entries[n].elements() * 2 && t.offset + t.bytes <= map.len()));
                if complete {
                    let m = self.maps.len();
                    for n in &names {
                        let t = known[n.as_str()];
                        let e = self.entries.get_mut(n).expect("listed");
                        (e.map, e.offset, e.bytes, e.kind) = (m, t.offset, t.bytes, Kind::Engine);
                    }
                    self.maps.push(Mapping::File(map));
                    log_stats(&index.stats, &format!("from the cache {} in {:.2} s", p.display(), started.elapsed().as_secs_f64()));
                    return Ok(());
                }
                eprintln!("[loader] cache {}: incomplete, rebuilt", p.display());
            }
        }
        // The layout: each tensor on 64 bytes after the first page.
        let mut layout = Vec::with_capacity(names.len());
        let mut end = DATA;
        for n in &names {
            let bytes = self.entries[n].elements() * 2;
            layout.push((n.clone(), end, bytes));
            end = (end + bytes).next_multiple_of(64);
        }
        let written = match (&path, hash) {
            (Some(p), Some(h)) => match self.write_cache(p, h, &layout, end) {
                Ok(stats) => Some((p.clone(), stats)),
                Err(e) => {
                    eprintln!("[loader] cache {}: not written ({e}), converted in memory", p.display());
                    None
                }
            },
            _ => None,
        };
        let m = self.maps.len();
        match written {
            Some((p, stats)) => {
                let f = std::fs::File::open(&p).map_err(|e| HerbertError::ModelLoad(format!("{}: {e}", p.display())))?;
                // SAFETY: read-only mapping of the file just written.
                let map = unsafe { Mmap::map(&f) }.map_err(|e| HerbertError::ModelLoad(format!("{}: {e}", p.display())))?;
                self.maps.push(Mapping::File(map));
                log_stats(&stats.0, &format!("converted on {} threads in {:.2} s, cache written: {} ({:.2} GiB)", stats.1, started.elapsed().as_secs_f64(), p.display(), end as f64 / (1u64 << 30) as f64));
            }
            None => {
                let mut anon = MmapMut::map_anon(end).map_err(|e| HerbertError::ModelLoad(format!("anonymous mapping: {e}")))?;
                let base = anon.as_mut_ptr();
                let list: Vec<(&Entry, Out)> = layout.iter().map(|(n, off, _)| (&self.entries[n], Out(unsafe { base.add(*off) } as *mut Bf16))).collect();
                let (stats, threads) = run_jobs(&jobs_for(&self.maps, &list));
                drop(list);
                self.maps.push(Mapping::Anon(anon));
                log_stats(&stats, &format!("converted on {threads} threads in {:.2} s, no cache", started.elapsed().as_secs_f64()));
            }
        }
        for (n, off, bytes) in &layout {
            let e = self.entries.get_mut(n).expect("listed");
            (e.map, e.offset, e.bytes, e.kind) = (m, *off, *bytes, Kind::Engine);
        }
        Ok(())
    }

    /// Convert into a new cache file (written beside, then renamed).
    fn write_cache(&self, path: &Path, hash: [u64; 2], layout: &[(String, usize, usize)], end: usize) -> std::io::Result<(HalfStats, usize)> {
        std::fs::create_dir_all(path.parent().expect("cache dir"))?;
        let tmp = path.with_extension(format!("tmp{}", std::process::id()));
        let result = (|| {
            let mut f = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&tmp)?;
            f.set_len(end as u64)?;
            // SAFETY: a file this process just created, mapped once.
            let mut map = unsafe { MmapMut::map_mut(&f) }?;
            let base = map.as_mut_ptr();
            let list: Vec<(&Entry, Out)> = layout.iter().map(|(n, off, _)| (&self.entries[n], Out(unsafe { base.add(*off) } as *mut Bf16))).collect();
            let (stats, threads) = run_jobs(&jobs_for(&self.maps, &list));
            map.flush()?;
            drop(map);
            let index = CacheIndex { stats, tensors: layout.iter().map(|(n, o, b)| CacheTensor { name: n.clone(), offset: *o, bytes: *b }).collect() };
            let json = serde_json::to_vec(&index).map_err(std::io::Error::other)?;
            f.seek(SeekFrom::Start(end as u64))?;
            f.write_all(&json)?;
            f.seek(SeekFrom::Start(0))?;
            f.write_all(&header(hash, end as u64, json.len() as u64))?;
            f.sync_all()?;
            std::fs::rename(&tmp, path)?;
            Ok((stats, threads))
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        result
    }

    pub fn has(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }

    fn entry(&self, key: &str) -> Result<&Entry> {
        self.entries.get(key).ok_or_else(|| HerbertError::ModelLoad(format!("missing tensor {key}")))
    }

    /// A tensor in the engine's 16-bit format, checked against `len` elements:
    /// lent from the mapping when its bytes are already that format.
    pub fn bf16(&self, key: &str, len: usize) -> Result<Cow<'_, [Bf16]>> {
        let e = self.entry(key)?;
        if e.elements() != len {
            return Err(HerbertError::ModelLoad(format!("{key}: {} elements, {len} expected ({:?})", e.elements(), e.shape)));
        }
        let bytes = &self.maps[e.map].bytes()[e.offset..e.offset + e.bytes];
        let ready = e.kind == Kind::Engine || (e.kind == Kind::Bf16 && !crate::core::half16::F16);
        if ready && (bytes.as_ptr() as usize).is_multiple_of(2) && cfg!(target_endian = "little") {
            // SAFETY: aligned, little-endian u16 in a mapping that lives as long as `self`.
            return Ok(Cow::Borrowed(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const Bf16, len) }));
        }
        let mut v = vec![0; len];
        convert(bytes, e.kind, 0, &mut v, &mut HalfStats::default());
        Ok(Cow::Owned(v))
    }

    /// A tensor as bf16 bits from the checkpoint's own bytes, never from the f16 cache: what the Q4_0 quantiser reads (a QAT
    /// grid survives only in the original values). Lent when the checkpoint stores bf16, converted otherwise.
    pub fn raw_bf16(&self, key: &str, len: usize) -> Result<Cow<'_, [u8]>> {
        let e = self.entry(key)?;
        if e.elements() != len {
            return Err(HerbertError::ModelLoad(format!("{key}: {} elements, {len} expected ({:?})", e.elements(), e.shape)));
        }
        let (map, offset, kind) = e.raw;
        let width = match kind {
            Kind::F32 => 4,
            _ => 2,
        };
        let b = &self.maps[map].bytes()[offset..offset + len * width];
        let to = |v: f32| crate::core::bf16::f32_to_bf16(v).to_le_bytes();
        Ok(match kind {
            Kind::Bf16 => Cow::Borrowed(b),
            Kind::F16 => Cow::Owned(b.chunks_exact(2).flat_map(|x| to(half::f16::from_bits(u16::from_le_bytes([x[0], x[1]])).to_f32())).collect()),
            Kind::F32 => Cow::Owned(b.chunks_exact(4).flat_map(|x| to(f32::from_le_bytes([x[0], x[1], x[2], x[3]]))).collect()),
            Kind::Engine => return Err(HerbertError::ModelLoad(format!("{key}: no original bytes (a cache entry)"))),
        })
    }

    /// An int64 tensor (Qwen4's PLE tables), from the checkpoint's bytes.
    pub fn i64s(&self, key: &str) -> Result<Vec<i64>> {
        let e = self.entry(key)?;
        let (map, offset, _) = e.raw;
        let b = &self.maps[map].bytes()[offset..offset + e.bytes];
        Ok(b.chunks_exact(8).map(|x| i64::from_le_bytes(x.try_into().expect("8 bytes"))).collect())
    }

    /// A 2-D bf16 tensor's own bytes in the mapping and its `(rows, cols)` (Qwen4's n-gram shards: rows read a few a token).
    pub fn bf16_rows(&self, key: &str) -> Result<(&[u8], usize, usize)> {
        let e = self.entry(key)?;
        let (map, offset, kind) = e.raw;
        if kind != Kind::Bf16 || e.shape.len() != 2 {
            return Err(HerbertError::ModelLoad(format!("{key}: a 2-D bf16 tensor expected ({:?}, {:?})", e.shape, kind)));
        }
        Ok((&self.maps[map].bytes()[offset..offset + e.bytes], e.shape[0], e.shape[1]))
    }

    /// A tensor's shape.
    pub fn shape(&self, key: &str) -> Result<Vec<usize>> {
        Ok(self.entry(key)?.shape.clone())
    }

    pub fn f32(&self, key: &str, len: usize) -> Result<Vec<f32>> {
        let e = self.entry(key)?;
        let b = &self.maps[e.map].bytes()[e.offset..e.offset + e.bytes];
        let v: Vec<f32> = match e.kind {
            Kind::F32 => b.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect(),
            Kind::F16 => b.chunks_exact(2).map(|x| half::f16::from_bits(u16::from_le_bytes([x[0], x[1]])).to_f32()).collect(),
            Kind::Bf16 => b.chunks_exact(2).map(|x| bf16_to_f32(u16::from_le_bytes([x[0], x[1]]))).collect(),
            Kind::Engine => return Err(HerbertError::ModelLoad(format!("{key}: a 16-bit cache entry asked in f32"))),
        };
        if v.len() != len {
            return Err(HerbertError::ModelLoad(format!("{key}: {} elements, {len} expected ({:?})", v.len(), e.shape)));
        }
        Ok(v)
    }
}

fn log_stats(st: &HalfStats, how: &str) {
    eprintln!(
        "[loader] f16: {} values, |max| {}, beyond 65504 {}, subnormal {} ({:.4} %), rounded to zero {} ({:.4} %) — {how}",
        st.values,
        st.max_abs,
        st.overflow,
        st.subnormal,
        st.subnormal as f64 * 100.0 / st.values.max(1) as f64,
        st.zeroed,
        st.zeroed as f64 * 100.0 / st.values.max(1) as f64
    );
}

pub mod gemma;

pub mod gpt_oss;
pub mod nemochonk;

pub mod muse;
