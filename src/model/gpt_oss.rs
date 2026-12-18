//! Native packed weight views for the GPT-OSS-20B text checkpoint.
use std::{collections::BTreeMap, fs::File, path::Path};

use memmap2::Mmap;
use safetensors::{tensor::TensorView, Dtype, SafeTensors};
use serde::Deserialize;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub const LAYERS: usize = 24;
pub const EXPERTS: usize = 32;
pub const WIDTH: usize = 2880;
pub const BLOCK: usize = 32;

#[derive(Deserialize)]
struct Index {
    weight_map: BTreeMap<String, String>,
}

struct Tensor {
    shard: String,
    offset: usize,
    len: usize,
    dtype: Dtype,
    shape: Vec<usize>,
}

pub struct Checkpoint {
    shards: BTreeMap<String, Mmap>,
    tensors: BTreeMap<String, Tensor>,
}

pub enum Projection {
    GateUp,
    Down,
}

pub struct Expert<'a> {
    pub blocks: &'a [u8],
    pub scales: &'a [u8],
    pub bias_bf16: &'a [u8],
    pub rows: usize,
}

impl Checkpoint {
    pub fn open(path: &Path) -> Result<Self> {
        let config: serde_json::Value =
            serde_json::from_reader(File::open(path.join("config.json"))?)?;
        for (key, expected) in [
            ("hidden_size", WIDTH),
            ("intermediate_size", WIDTH),
            ("num_hidden_layers", LAYERS),
            ("num_local_experts", EXPERTS),
            ("num_experts_per_tok", 4),
            ("num_attention_heads", 64),
            ("num_key_value_heads", 8),
            ("head_dim", 64),
            ("sliding_window", 128),
        ] {
            if config[key].as_u64() != Some(expected as u64) {
                return Err(format!("unexpected GPT-OSS-20B config value for {key}").into());
            }
        }
        if config["model_type"] != "gpt_oss"
            || config["quantization_config"]["quant_method"] != "mxfp4"
        {
            return Err("expected GPT-OSS-20B with native MXFP4 weights".into());
        }
        let index: Index =
            serde_json::from_reader(File::open(path.join("model.safetensors.index.json"))?)?;
        let mut shards = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        for filename in index.weight_map.values() {
            if shards.contains_key(filename) {
                continue;
            }
            if Path::new(filename)
                .file_name()
                .and_then(|part| part.to_str())
                != Some(filename)
            {
                return Err(format!("invalid shard filename {filename}").into());
            }
            let mmap = unsafe { Mmap::map(&File::open(path.join(filename))?) }?;
            let header = SafeTensors::deserialize(&mmap)?;
            for (name, tensor) in header.tensors() {
                if index.weight_map.get(&name) != Some(filename) {
                    continue;
                }
                let bytes = tensor.data();
                let offset = bytes.as_ptr() as usize - mmap.as_ptr() as usize;
                tensors.insert(
                    name,
                    Tensor {
                        shard: filename.clone(),
                        offset,
                        len: bytes.len(),
                        dtype: tensor.dtype(),
                        shape: tensor.shape().to_vec(),
                    },
                );
            }
            shards.insert(filename.clone(), mmap);
        }
        if tensors.len() != index.weight_map.len() {
            return Err("GPT-OSS index and tensor shards disagree".into());
        }
        Ok(Self { shards, tensors })
    }

    pub fn tensor(&self, key: &str) -> Result<TensorView<'_>> {
        let tensor = self
            .tensors
            .get(key)
            .ok_or_else(|| format!("missing {key}"))?;
        let bytes = &self.shards[&tensor.shard][tensor.offset..tensor.offset + tensor.len];
        Ok(TensorView::new(tensor.dtype, tensor.shape.clone(), bytes)?)
    }

    pub fn bf16(&self, key: &str, shape: &[usize]) -> Result<&[u8]> {
        self.checked(key, Dtype::BF16, shape)
    }

    /// Borrow the native expert stack in expert-major, row-major order.
    pub fn expert_stack(&self, layer: usize, projection: Projection) -> Result<Expert<'_>> {
        if layer >= LAYERS {
            return Err("GPT-OSS layer out of range".into());
        }
        let (projection, rows) = match projection {
            Projection::GateUp => ("gate_up", 2 * WIDTH),
            Projection::Down => ("down", WIDTH),
        };
        let prefix = format!("model.layers.{layer}.mlp.experts.{projection}_proj");
        let columns = WIDTH / BLOCK;
        Ok(Expert {
            blocks: self.checked(
                &format!("{prefix}_blocks"),
                Dtype::U8,
                &[EXPERTS, rows, columns, BLOCK / 2],
            )?,
            scales: self.checked(
                &format!("{prefix}_scales"),
                Dtype::U8,
                &[EXPERTS, rows, columns],
            )?,
            bias_bf16: self.checked(&format!("{prefix}_bias"), Dtype::BF16, &[EXPERTS, rows])?,
            rows,
        })
    }

    pub fn expert(
        &self,
        layer: usize,
        expert: usize,
        projection: Projection,
    ) -> Result<Expert<'_>> {
        if layer >= LAYERS || expert >= EXPERTS {
            return Err("GPT-OSS layer or expert out of range".into());
        }
        let stack = self.expert_stack(layer, projection)?;
        let rows = stack.rows;
        let columns = WIDTH / BLOCK;
        let select = |len| expert * len..(expert + 1) * len;
        Ok(Expert {
            blocks: &stack.blocks[select(rows * WIDTH / 2)],
            scales: &stack.scales[select(rows * columns)],
            bias_bf16: &stack.bias_bf16[select(rows * 2)],
            rows,
        })
    }

    fn checked(&self, key: &str, dtype: Dtype, shape: &[usize]) -> Result<&[u8]> {
        let tensor = self.tensor(key)?;
        if tensor.dtype() != dtype || tensor.shape() != shape {
            return Err(format!("unexpected MXFP4 tensor layout for {key}").into());
        }
        Ok(tensor.data())
    }
}
