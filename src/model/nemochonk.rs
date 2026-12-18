//! Native NemoChonk Nano. Feed-forward branches can be run independently
//! from the recurrent/attention mixer. Inputs are already normalized.
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    path::Path,
};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
pub const DIM: usize = 3072;
pub const LATENT: usize = 768;
pub const HIDDEN: usize = 4096;
const EXPERTS: usize = 512;
const TOP: usize = 10;
const VOCAB: usize = 262144;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Block {
    pub mixer: usize,
    pub recurrent: bool,
    pub dense: Option<usize>,
    pub moe: bool,
}

fn blocks(pattern: &str) -> Result<Vec<Block>> {
    let mut out = Vec::new();
    let mut chars = pattern.bytes().enumerate().peekable();
    while let Some((i, c)) = chars.next() {
        if !matches!(c, b'M' | b'*') {
            return Err(format!("invalid mixer at {i}").into());
        }
        // Dense FFNs have their own index. E shares the mixer's index.
        let mut b = Block {
            mixer: i,
            recurrent: c == b'M',
            dense: None,
            moe: false,
        };
        match chars.peek() {
            Some((_, b'-')) => {
                b.dense = Some(i + 1);
                chars.next();
            }
            Some((_, b'E')) => {
                b.moe = true;
                chars.next();
            }
            _ => {}
        }
        out.push(b);
    }
    Ok(out)
}

#[derive(Deserialize)]
struct Index {
    weight_map: BTreeMap<String, String>,
    metadata: Size,
}
#[derive(Deserialize)]
struct Size {
    total_size: usize,
}
struct Tensor {
    shard: usize,
    offset: usize,
    len: usize,
    dtype: Dtype,
    shape: Vec<usize>,
}

pub struct Checkpoint {
    shards: Vec<Mmap>,
    tensors: BTreeMap<String, Tensor>,
    blocks: Vec<Block>,
}

#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub(crate) weights: &'a [u8],
    pub(crate) scales: Option<&'a [u8]>,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
}

impl<'a> Matrix<'a> {
    pub fn bytes(&self) -> (&'a [u8], Option<&'a [u8]>) {
        (self.weights, self.scales)
    }
}

/// Routes indexed by expert. The tuple gives token, router rank, and weight.
pub type ExpertGroups = BTreeMap<usize, Vec<(usize, usize, f32)>>;

pub trait Backend {
    fn chain_enabled(&self) -> bool {
        false
    }
    /// Optional dense W1 → activation → W2 with a second, independent
    /// projection of the routed latent vector into the same output space.
    fn chain(
        &mut self,
        _up: Matrix<'_>,
        _down: Matrix<'_>,
        _x: &[f32],
        _extra: Option<(Matrix<'_>, &[f32])>,
    ) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }
    /// Multiple independent projections of the same input.
    fn parallel(&mut self, _ms: &[Matrix<'_>], _x: &[f32]) -> Result<Option<Vec<Vec<f32>>>> {
        Ok(None)
    }
    fn parallel_enabled(&self) -> bool {
        false
    }
    fn overlap_enabled(&self) -> bool {
        false
    }
    /// Optional fast path. Slots are stored in router rank order.
    fn expert_slots(
        &mut self,
        _model: &Checkpoint,
        _p: &str,
        _groups: &ExpertGroups,
        _latent: &[f32],
        _slots: &mut [f32],
        _mixer: Option<&mut engine::Mixer<'_>>,
    ) -> Result<bool> {
        Ok(false)
    }

    fn record_stage(&mut self, _stage: &str, _ns: u64) {}
    /// Return true when the backend executed all 30 blocks in place.
    fn vision_stack(&mut self, _model: &Checkpoint, _x: &mut [f32], _nx: usize) -> Result<bool> {
        Ok(false)
    }
    fn vision_attention(&mut self, q: &[f32], k: &[f32], v: &[f32]) -> Result<Vec<f32>> {
        if q.is_empty() || q.len() % 2048 != 0 || q.len() != k.len() || q.len() != v.len() {
            return Err("invalid vision QKV".into());
        }
        Ok(vision::attend(q, k, v))
    }
    fn project(&mut self, w: Matrix<'_>, x: &[f32]) -> Result<Vec<f32>>;
    fn batch(&mut self, w: Matrix<'_>, x: &[f32]) -> Result<Vec<f32>> {
        if x.is_empty() || x.len() % w.cols != 0 {
            return Err("invalid batch shape".into());
        }
        let mut y = Vec::with_capacity(x.len() / w.cols * w.rows);
        for row in x.chunks_exact(w.cols) {
            y.extend(self.project(w, row)?);
        }
        Ok(y)
    }
}

#[derive(Debug)]
pub struct Output {
    pub routes: Vec<(usize, f32)>,
    pub routed: Vec<f32>,
    pub shared: Vec<f32>,
    pub sum: Vec<f32>,
}

fn bf16(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(2)
        .map(|p| f32::from_le_bytes([0, 0, p[0], p[1]]))
        .collect()
}

fn normalize(x: &mut [f32], w: &[u8]) {
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-5).sqrt();
    for (v, g) in x.iter_mut().zip(bf16(w)) {
        *v = (*v / rms) * g;
    }
}

pub(crate) fn activate(x: &mut [f32]) {
    for v in x {
        let t = 16.0 * (*v / 16.0).tanh().max(0.0);
        *v = t * t;
    }
}

fn route(logits: &[f32], bias: &[f32]) -> Result<Vec<(usize, f32)>> {
    if logits.len() != EXPERTS
        || bias.len() != EXPERTS
        || logits.iter().chain(bias).any(|x| !x.is_finite())
    {
        return Err("invalid router input".into());
    }
    let scores: Vec<_> = logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
    let rank = |i: usize| scores[i] + bias[i];
    let mut ids: Vec<_> = (0..EXPERTS).collect();
    ids.sort_unstable_by(|&a, &b| rank(b).total_cmp(&rank(a)).then(a.cmp(&b)));
    ids.truncate(TOP);
    let sum: f32 = ids.iter().map(|&i| scores[i]).sum();
    if sum == 0.0 {
        return Err("zero router mass".into());
    }
    Ok(ids
        .into_iter()
        .map(|i| (i, scores[i] / sum * 3.16))
        .collect())
}

impl Checkpoint {
    pub(crate) fn owns(&self, bytes: &[u8]) -> bool {
        self.shards
            .iter()
            .any(|m| m.as_ptr_range().contains(&bytes.as_ptr()))
    }
    pub fn open(path: &Path) -> Result<Self> {
        let cfg: serde_json::Value =
            serde_json::from_reader(File::open(path.join("params.json"))?)?;
        let moe = &cfg["moe"];
        if cfg["dim"] != DIM
            || cfg["n_layers"] != 72
            || cfg["vocab_size"] != VOCAB
            || cfg["hidden_dim"] != 12288
            || cfg["norm_eps"] != 1e-5
            || cfg["ffn_type"] != "squared_relu"
            || cfg["squared_relu_tanh_clamp_scale"] != 16.0
            || moe["num_experts"] != EXPERTS
            || moe["num_experts_per_tok"] != TOP
            || moe["expert_hidden_dim"] != HIDDEN
            || moe["expert_latent_dim"] != LATENT
            || moe["num_shared_experts"] != 1
            || moe["routed_scale"] != 3.16
            || moe["renorm_strategy"] != "NORMALIZED_SIGMOID"
            || moe["router_bias_space"] != "score"
            || moe["expert_latent_rms_norm"] != true
            || moe["shortcut_moe_pos1"] != true
            || moe["experts_fake_quant"] != "mxfp4"
            || cfg["converted"]["PackMxfp4RoutedExperts"] != true
        {
            return Err("expected native NemoChonk Nano 95B-A7B MXFP4".into());
        }
        let pattern = cfg["hybrid_layer_pattern"]
            .as_str()
            .ok_or("missing layer pattern")?;
        let blocks = blocks(pattern)?;
        if pattern.len() != 72
            || blocks.len() != 40
            || blocks.iter().filter(|b| b.recurrent).count() != 32
            || blocks.iter().filter(|b| b.moe).count() != 28
            || blocks.iter().filter(|b| b.dense.is_some()).count() != 4
        {
            return Err("incompatible Nano layer pattern".into());
        }
        let idx: Index = serde_json::from_reader(File::open(
            path.join("consolidated.safetensors.index.json"),
        )?)?;
        let mut shards = Vec::new();
        let mut tensors = BTreeMap::new();
        let mut total = 0usize;
        for file in idx.weight_map.values().collect::<BTreeSet<_>>() {
            if Path::new(file).file_name().and_then(|f| f.to_str()) != Some(file.as_str())
                || !file.ends_with(".safetensors")
            {
                return Err("invalid checkpoint shard name".into());
            }
            // Read-only checkpoint. Keep the mapping alive for all returned views.
            let map = unsafe { Mmap::map(&File::open(path.join(file))?)? };
            for (name, t) in SafeTensors::deserialize(&map)?.tensors() {
                if idx.weight_map.get(&name) != Some(file) {
                    return Err(format!("unexpected {name} in {file}").into());
                }
                let bytes = t.data();
                total += bytes.len();
                tensors.insert(
                    name,
                    Tensor {
                        shard: shards.len(),
                        offset: bytes.as_ptr() as usize - map.as_ptr() as usize,
                        len: bytes.len(),
                        dtype: t.dtype(),
                        shape: t.shape().to_vec(),
                    },
                );
            }
            shards.push(map);
        }
        if idx.weight_map.len() != tensors.len() || total != idx.metadata.total_size {
            return Err("checkpoint index and shard contents disagree".into());
        }
        let model = Self {
            shards,
            tensors,
            blocks,
        };
        model.validate()?;
        Ok(model)
    }

    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    fn get(&self, name: &str, dtype: Dtype, shape: &[usize]) -> Result<&[u8]> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing {name}"))?;
        if t.dtype != dtype || t.shape != shape {
            return Err(format!("unexpected shape or type for {name}").into());
        }
        Ok(&self.shards[t.shard][t.offset..t.offset + t.len])
    }

    fn dense(&self, name: &str, rows: usize, cols: usize) -> Result<Matrix<'_>> {
        Ok(Matrix {
            weights: self.get(&format!("{name}.weight"), Dtype::BF16, &[rows, cols])?,
            scales: None,
            rows,
            cols,
        })
    }

    pub(crate) fn expert(&self, name: &str, rows: usize, cols: usize) -> Result<Matrix<'_>> {
        let weights = self.get(&format!("{name}.weight"), Dtype::U8, &[rows, cols / 2])?;
        let scales = self.get(
            &format!("{name}.weight_scale"),
            Dtype::U8,
            &[rows, cols / 32],
        )?;
        Ok(Matrix {
            weights,
            scales: Some(scales),
            rows,
            cols,
        })
    }

    fn validate(&self) -> Result<()> {
        self.dense("tok_embeddings", VOCAB, DIM)?;
        self.dense("output", VOCAB, DIM)?;
        self.get("norm.weight", Dtype::BF16, &[DIM])?;
        for b in &self.blocks {
            let p = format!("layers.{}", b.mixer);
            self.dense(
                &format!("{p}.attention.wq"),
                if b.recurrent { DIM } else { 4096 },
                DIM,
            )?;
            if let Some(i) = b.dense {
                self.dense(&format!("layers.{i}.ffn.ffn.w1"), 12288, DIM)?;
                self.dense(&format!("layers.{i}.ffn.ffn.w2"), DIM, 12288)?;
                self.get(&format!("layers.{i}.ffn_norm.weight"), Dtype::BF16, &[DIM])?;
            }
            if !b.moe {
                continue;
            }
            self.get(&format!("{p}.router_biases"), Dtype::F32, &[EXPERTS])?;
            self.get(
                &format!("{p}.routed_expert_norm.weight"),
                Dtype::BF16,
                &[LATENT],
            )?;
            for norm in ["shortcut_moe_pre_norm", "ffn_norm"] {
                self.get(&format!("{p}.{norm}.weight"), Dtype::BF16, &[DIM])?;
            }
            self.dense(&format!("{p}.gate"), EXPERTS, DIM)?;
            self.dense(&format!("{p}.routed_expert_down_proj"), LATENT, DIM)?;
            self.dense(&format!("{p}.routed_expert_up_proj"), DIM, LATENT)?;
            self.dense(&format!("{p}.shared_experts.w1"), HIDDEN, DIM)?;
            self.dense(&format!("{p}.shared_experts.w2"), DIM, HIDDEN)?;
            for e in 0..EXPERTS {
                self.expert(&format!("{p}.experts.{e}.w1"), HIDDEN, LATENT)?;
                self.expert(&format!("{p}.experts.{e}.w2"), LATENT, HIDDEN)?;
            }
        }
        Ok(())
    }

    /// Probe with one embedding row in place of each residual stream read.
    pub fn probe_input(&self, i: usize, token: usize, shortcut: bool) -> Result<Vec<f32>> {
        if token >= VOCAB {
            return Err("token out of range".into());
        }
        let emb = self.dense("tok_embeddings", VOCAB, DIM)?.weights;
        let mut x = bf16(&emb[token * DIM * 2..(token + 1) * DIM * 2]);
        let name = if shortcut {
            "shortcut_moe_pre_norm"
        } else {
            "ffn_norm"
        };
        normalize(
            &mut x,
            self.get(&format!("layers.{i}.{name}.weight"), Dtype::BF16, &[DIM])?,
        );
        Ok(x)
    }

    pub fn dense_ffn(&self, backend: &mut impl Backend, i: usize, x: &[f32]) -> Result<Vec<f32>> {
        if x.len() != DIM || !self.blocks.iter().any(|b| b.dense == Some(i)) {
            return Err("invalid dense FFN input".into());
        }
        let p = format!("layers.{i}.ffn.ffn");
        let mut h = backend.project(self.dense(&format!("{p}.w1"), 12288, DIM)?, x)?;
        activate(&mut h);
        backend.project(self.dense(&format!("{p}.w2"), DIM, 12288)?, &h)
    }

    /// The shortcut is captured before the mixer, the shared input after it.
    pub fn moe(
        &self,
        backend: &mut impl Backend,
        i: usize,
        shortcut: &[f32],
        x: &[f32],
    ) -> Result<Output> {
        if shortcut.len() != DIM
            || x.len() != DIM
            || !self.blocks.iter().any(|b| b.moe && b.mixer == i)
        {
            return Err("invalid MoE input".into());
        }
        let p = format!("layers.{i}");
        let logits = backend.project(self.dense(&format!("{p}.gate"), EXPERTS, DIM)?, shortcut)?;
        let bias = self
            .get(&format!("{p}.router_biases"), Dtype::F32, &[EXPERTS])?
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect::<Vec<_>>();
        let routes = route(&logits, &bias)?;
        let latent = backend.project(
            self.dense(&format!("{p}.routed_expert_down_proj"), LATENT, DIM)?,
            shortcut,
        )?;
        let mut mix = vec![0.0; LATENT];
        for &(e, weight) in &routes {
            let mut hidden = backend.project(
                self.expert(&format!("{p}.experts.{e}.w1"), HIDDEN, LATENT)?,
                &latent,
            )?;
            activate(&mut hidden);
            let y = backend.project(
                self.expert(&format!("{p}.experts.{e}.w2"), LATENT, HIDDEN)?,
                &hidden,
            )?;
            for (v, t) in mix.iter_mut().zip(y) {
                *v += weight * t
            }
        }
        normalize(
            &mut mix,
            self.get(
                &format!("{p}.routed_expert_norm.weight"),
                Dtype::BF16,
                &[LATENT],
            )?,
        );
        let routed = backend.project(
            self.dense(&format!("{p}.routed_expert_up_proj"), DIM, LATENT)?,
            &mix,
        )?;
        let mut h = backend.project(
            self.dense(&format!("{p}.shared_experts.w1"), HIDDEN, DIM)?,
            x,
        )?;
        activate(&mut h);
        let shared = backend.project(
            self.dense(&format!("{p}.shared_experts.w2"), DIM, HIDDEN)?,
            &h,
        )?;
        let sum = routed.iter().zip(&shared).map(|(r, s)| r + s).collect();
        Ok(Output {
            routes,
            routed,
            shared,
            sum,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_indices() {
        let b = blocks("M-M-M*EME").unwrap();
        assert_eq!(
            b.iter().map(|x| x.mixer).collect::<Vec<_>>(),
            [0, 2, 4, 5, 7]
        );
        assert_eq!(b[0].dense, Some(1));
        assert!(b[3].moe && !b[3].recurrent && b[4].moe);
        assert!(blocks("ME-").is_err());
    }
    #[test]
    fn bias_changes_selection_only() {
        let mut b = [0.0; EXPERTS];
        b[511] = 2.0;
        let r = route(&[0.0; EXPERTS], &b).unwrap();
        assert_eq!(
            r.iter().map(|v| v.0).collect::<Vec<_>>(),
            [511, 0, 1, 2, 3, 4, 5, 6, 7, 8]
        );
        assert!(r.iter().all(|v| (v.1 - 0.316).abs() < 1e-6));
    }
}

pub mod engine;
pub(crate) mod fp8;
pub mod tekken;
pub mod vision;

impl Checkpoint {
    pub(crate) fn mx_scales(&self) -> Result<std::collections::HashMap<usize, &[u8]>> {
        let mut scales = std::collections::HashMap::new();
        for key in self.tensors.keys() {
            if let Some(prefix) = key.strip_suffix(".qscale_weight") {
                let name = format!("{prefix}.weight");
                let t = self.tensors.get(&name).ok_or("missing MXFP8 weight")?;
                if t.shape.len() != 2 || t.shape[1] % 32 != 0 {
                    return Err("invalid MXFP8 shape".into());
                }
                let bytes = self.get(&name, Dtype::BF16, &t.shape)?;
                let s = self.get(key, Dtype::F32, &[t.shape[0], t.shape[1] / 32])?;
                scales.insert(bytes.as_ptr() as usize, s);
            }
        }
        Ok(scales)
    }
}
