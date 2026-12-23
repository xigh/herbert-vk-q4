//! Muse Glimmer 1.5 30B. Validate the graph before passing any tensor to Vulkan.
use crate::core::error::{HerbertError, Result};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    path::Path,
};

pub const H: u32 = 6656;
pub const FF: u32 = 19968;
pub const VOCAB: u32 = 202048;
pub const IMAGE: u32 = 200092;
pub const VIDEO: u32 = 200091;
pub const LIMIT: u32 = 1048576;
pub const TEXT: &str = "model.language_model";
pub const TOWER: &str = "model.vision_tower";

pub fn local(layer: u32) -> bool {
    layer % 4 != 3
}
pub fn window(layer: u32) -> bool {
    layer < 49 && local(layer)
}

fn check_config(c: &Value) -> Result<()> {
    let t = &c["text_config"];
    let v = &c["vision_config"];
    let err =
        |field: &str| HerbertError::Config(format!("unsupported Muse Glimmer 1.5 30B {field}"));
    for (obj, fields) in [
        (
            c,
            serde_json::json!({"model_type":"muse_glimmer","image_token_id":IMAGE,"video_token_id":VIDEO,
            "projector_hidden_size":4096,"out_hidden_size":6144,"projector_hidden_act":"gelu"}),
        ),
        (
            t,
            serde_json::json!({"num_hidden_layers":52,"hidden_size":H,"intermediate_size":FF,
            "hidden_activation":"silu","vocab_size":VOCAB,"head_dim":128,"num_attention_heads":32,
            "num_key_value_heads":2,"qk_scale_factor":3.87,"sliding_window":2048,
            "rms_norm_eps":1e-5,"post_norm_eps":1e-8,"max_position_embeddings":LIMIT,
            "output_multiplier":0.19611613513818404,"final_logit_softcapping":20.0}),
        ),
        (
            v,
            serde_json::json!({"num_hidden_layers":50,"hidden_size":1536,"intermediate_size":8960,
            "num_attention_heads":16,"patch_size":14,"patch_temporal":2,"merge_size":2,
            "hidden_act":"gelu","pos_emb_height":32,"pos_emb_width":32,"layer_norm_eps":1e-5}),
        ),
    ] {
        for (k, value) in fields.as_object().unwrap() {
            if &obj[k] != value {
                return Err(err(k));
            }
        }
    }
    for i in 0..52 {
        let l = local(i as u32);
        if t["layer_types"][i]
            != if l {
                "sliding_attention"
            } else {
                "full_attention"
            }
            || t["layer_rope_theta"][i].as_f64() != Some(if l { 500000. } else { 0. })
        {
            return Err(err("attention schedule"));
        }
    }
    for i in 0..50 {
        if v["layer_types"][i]
            != if window(i as u32) {
                "window_attention"
            } else {
                "full_attention"
            }
        {
            return Err(err("vision schedule"));
        }
    }
    if v["rope_parameters"]["rope_theta"].as_f64() != Some(10000.)
        || t["rope_parameters"]["rope_theta"].as_f64() != Some(500000.)
    {
        return Err(err("RoPE"));
    }
    Ok(())
}

pub struct Checkpoint {
    hybrid: bool,
    maps: Vec<Mmap>,
    tensors: BTreeMap<String, (usize, std::ops::Range<usize>, bool)>,
}

fn shapes() -> BTreeMap<String, Vec<usize>> {
    let mut out = BTreeMap::new();
    let mut add = |name: String, n: u32, k: u32, bias: bool| {
        let shape = if k == 0 {
            vec![n as usize]
        } else {
            vec![n as usize, k as usize]
        };
        out.insert(format!("{name}.weight"), shape);
        if bias {
            out.insert(format!("{name}.bias"), vec![n as usize]);
        }
    };
    add(format!("{TEXT}.embed_tokens"), VOCAB, H, false);
    add(format!("{TEXT}.norm"), H, 0, false);
    add("lm_head".into(), VOCAB, H, false);
    for i in 0..52 {
        let p = format!("{TEXT}.layers.{i}");
        for name in [
            "input",
            "post_attention",
            "pre_feedforward",
            "post_feedforward",
        ] {
            add(format!("{p}.{name}_layernorm"), H, 0, false);
        }
        for (name, n, k) in [
            ("q", 4096, H),
            ("k", 256, H),
            ("v", 256, H),
            ("gate", 4096, H),
            ("o", H, 4096),
        ] {
            add(format!("{p}.self_attn.{name}_proj"), n, k, false);
        }
        for (name, n, k) in [("gate", FF, H), ("up", FF, H), ("down", H, FF)] {
            add(format!("{p}.mlp.{name}_proj"), n, k, false);
        }
    }
    add(
        format!("{TOWER}.patch_embedder.patch_embedding"),
        1536,
        1176,
        false,
    );
    add(
        format!("{TOWER}.patch_embedder.position_embedding_table"),
        1024,
        1536,
        false,
    );
    for suffix in ["ln_pre", "ln_post"] {
        add(format!("{TOWER}.{suffix}"), 1536, 0, true);
    }
    for i in 0..50 {
        let p = format!("{TOWER}.layers.{i}");
        for suffix in ["norm1", "norm2"] {
            add(format!("{p}.{suffix}"), 1536, 0, true);
        }
        for name in ["q_proj", "k_proj", "v_proj", "proj"] {
            add(format!("{p}.attn.{name}"), 1536, 1536, true);
        }
        add(format!("{p}.mlp.fc1"), 8960, 1536, true);
        add(format!("{p}.mlp.fc2"), 1536, 8960, true);
    }
    add("model.vision_adapter.fc1".into(), 4096, 6144, false);
    add("model.vision_adapter.fc2".into(), 4096, 4096, false);
    add("model.vision_projection".into(), H, 4096, false);
    out
}

impl Checkpoint {
    pub fn open(dir: &Path) -> Result<Self> {
        Self::load(dir, false)
    }

    pub fn vision_only(dir: &Path) -> Result<Self> {
        Self::load(dir, true)
    }

    pub(crate) fn has_text(&self) -> bool {
        self.tensors.contains_key("lm_head.weight")
    }

    fn load(dir: &Path, vision_only: bool) -> Result<Self> {
        let read = |file: &str| -> Result<Value> {
            Ok(serde_json::from_reader(File::open(dir.join(file))?)?)
        };
        check_config(&read("config.json")?)?;
        let index = read("model.safetensors.index.json")?;
        let weights: BTreeMap<String, String> =
            serde_json::from_value(index["weight_map"].clone())?;
        let hybrid = index["metadata"]["herbert_format"].as_str() == Some("muse-affine32-v1");
        let expected = shapes();
        if weights.keys().ne(expected.keys()) {
            return Err(HerbertError::ModelLoad("invalid Muse tensor set".into()));
        }
        let mut maps = Vec::new();
        let mut tensors = BTreeMap::new();
        let wanted = |key: &str| !vision_only || key.starts_with("model.vision_");
        let shards = weights
            .iter()
            .filter(|(k, _)| wanted(k))
            .map(|(_, v)| v)
            .collect::<BTreeSet<_>>();
        for name in shards {
            if Path::new(name).file_name() != Some(name.as_ref()) || !name.ends_with(".safetensors")
            {
                return Err(HerbertError::ModelLoad(name.clone()));
            }
            let file = File::open(dir.join(name))?;
            // Model files must remain immutable for the lifetime of the engine.
            let map = unsafe { Mmap::map(&file)? };
            let st = SafeTensors::deserialize(&map)?;
            for (key, t) in st.tensors() {
                if weights.get(&key) != Some(name) {
                    return Err(HerbertError::ModelLoad(key));
                }
                if !wanted(&key) {
                    continue;
                }
                let shape = &expected[&key];
                let packed = t.dtype() == Dtype::U8
                    && key.starts_with("model.language_model.layers.")
                    && shape.len() == 2
                    && (t.shape() == [shape[0], shape[1] / 32, 20]
                        || (hybrid && t.shape() == [shape[0], shape[1] / 32, 36]));
                if hybrid
                    && key.starts_with("model.language_model.layers.")
                    && shape.len() == 2
                    && !packed
                {
                    return Err(HerbertError::ModelLoad(format!(
                        "missing affine projection {key}"
                    )));
                }
                if !packed && (t.dtype() != Dtype::BF16 || t.shape() != shape) {
                    return Err(HerbertError::ModelLoad(format!(
                        "{key}: {:?} {:?}, expected BF16 {:?}",
                        t.dtype(),
                        t.shape(),
                        shape
                    )));
                }
                let offset = t.data().as_ptr() as usize - map.as_ptr() as usize;
                tensors.insert(key, (maps.len(), offset..offset + t.data().len(), packed));
            }
            maps.push(map);
        }
        if tensors.len() != expected.keys().filter(|k| wanted(k)).count() {
            return Err(HerbertError::ModelLoad("missing Muse weights".into()));
        }
        Ok(Self {
            maps,
            tensors,
            hybrid,
        })
    }
    pub(crate) fn tensor(&self, key: &str) -> (&[u8], bool) {
        let (map, range, q4) = &self.tensors[key];
        (&self.maps[*map][range.clone()], *q4)
    }
    pub fn hybrid_counts(&self) -> Option<(usize, usize)> {
        if !self.hybrid {
            return None;
        }
        let expected = shapes();
        let mut count = (0, 0);
        for (key, (_, range, packed)) in &self.tensors {
            if !packed {
                continue;
            }
            if range.len() == expected[key].iter().product::<usize>() / 32 * 20 {
                count.0 += 1;
            } else {
                count.1 += 1;
            }
        }
        Some(count)
    }
    pub fn packed_layers(&self) -> usize {
        self.tensors.values().filter(|v| v.2).count() / 8
    }
    pub(crate) fn weight_counts(&self, vision: bool) -> (usize, usize) {
        self.tensors
            .iter()
            .filter(|(k, v)| k.starts_with("model.vision_") == vision && !(self.hybrid && v.2))
            .fold((0, 0), |(count, words), (_, (_, range, _))| {
                (count + 1, words + range.len() / 2)
            })
    }

    pub(crate) fn has_packed_weights(&self) -> bool {
        self.tensors.values().any(|v| v.2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_shapes() {
        let s = shapes();
        assert_eq!(s.len(), 1436);
        assert_eq!(
            s.values()
                .map(|shape| shape.iter().product::<usize>())
                .sum::<usize>(),
            29776626688
        );
        assert_eq!((0..52).filter(|&i| local(i)).count(), 39);
        assert_eq!((0..50).filter(|&i| !window(i)).count(), 13);
    }
}
