//! Tekken v15. Control tokens are inserted by ID only, never by scanning user text.
use super::{Result, VOCAB};
use fancy_regex::Regex;
use serde::Deserialize;
use std::{collections::HashMap, fs::File, io::BufReader, path::Path};

#[derive(Deserialize)]
struct Entry {
    rank: usize,
    token_bytes: String,
}
#[derive(Deserialize)]
struct Special {
    rank: usize,
    token_str: String,
}
#[derive(Deserialize)]
struct Config {
    pattern: String,
    default_num_special_tokens: usize,
    default_vocab_size: usize,
    version: String,
}
#[derive(Deserialize)]
struct FileData {
    config: Config,
    vocab: Vec<Entry>,
    special_tokens: Vec<Special>,
}

pub struct Tekken {
    split: Regex,
    ranks: HashMap<Vec<u8>, u32>,
    bytes: Vec<Vec<u8>>,
}
impl Tekken {
    pub fn open(dir: &Path) -> Result<Self> {
        let file: FileData =
            serde_json::from_reader(BufReader::new(File::open(dir.join("tekken.json"))?))?;
        let n = file.config.default_num_special_tokens;
        if file.config.version != "v15"
            || file.config.default_vocab_size != VOCAB
            || n != 1000
            || file.special_tokens.len() != n
            || file.vocab.len() != VOCAB - n
        {
            return Err("unsupported Tekken config".into());
        }
        let mut bytes = Vec::with_capacity(VOCAB);
        let mut ranks = HashMap::with_capacity(VOCAB - n);
        for s in file.special_tokens {
            if s.rank != bytes.len() {
                return Err("invalid Tekken special rank".into());
            }
            bytes.push(s.token_str.into_bytes());
        }
        for (i, s) in [
            (1, "<s>"),
            (2, "</s>"),
            (3, "[INST]"),
            (4, "[/INST]"),
            (10, "[IMG]"),
            (12, "[IMG_BREAK]"),
            (13, "[IMG_END]"),
            (36, "[MODEL_SETTINGS]"),
            (37, "[/MODEL_SETTINGS]"),
        ] {
            if bytes[i] != s.as_bytes() {
                return Err(format!("invalid special token {i}").into());
            }
        }
        for v in file.vocab {
            let b = base64::decode(v.token_bytes)?;
            if v.rank != bytes.len() - n
                || b.is_empty()
                || (v.rank < 256 && b != [v.rank as u8])
                || ranks.insert(b.clone(), bytes.len() as u32).is_some()
            {
                return Err("invalid Tekken vocabulary".into());
            }
            bytes.push(b);
        }
        Ok(Self {
            split: Regex::new(&file.config.pattern)?,
            bytes,
            ranks,
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        let mut offset = 0;
        for m in self.split.find_iter(text) {
            let span = m?;
            if span.start() != offset {
                return Err("Tekken split gap".into());
            }
            offset = span.end();
            let b = span.as_str().as_bytes();
            if let Some(&id) = self.ranks.get(b) {
                out.push(id);
                continue;
            }
            // Rank ties go to the leftmost pair. Boundaries refer to the
            // original UTF-8 bytes, including incomplete code points.
            let mut edges = (0..=b.len()).collect::<Vec<_>>();
            while let Some((_, i)) = edges
                .windows(3)
                .enumerate()
                .filter_map(|(i, w)| self.ranks.get(&b[w[0]..w[2]]).map(|&r| (r, i)))
                .min()
            {
                edges.remove(i + 1);
            }
            out.extend(edges.windows(2).map(|w| self.ranks[&b[w[0]..w[1]]]));
        }
        if offset != text.len() {
            return Err("Tekken incomplete split".into());
        }
        Ok(out)
    }

    pub fn decode(&self, tokens: &[u32]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for &t in tokens {
            out.extend_from_slice(self.bytes.get(t as usize).ok_or("invalid Tekken token")?);
        }
        Ok(out)
    }

    pub fn chat(&self, system: Option<&str>, user: &str, effort: &str) -> Result<Vec<u32>> {
        if !matches!(effort, "low" | "high" | "max") {
            return Err("invalid reasoning effort".into());
        }
        let mut ids = vec![1];
        if let Some(s) = system {
            ids.push(17);
            ids.extend(self.encode(s)?);
            ids.push(18);
        }
        ids.push(36);
        ids.extend(self.encode(&format!(r#"{{"reasoning_effort": "{effort}"}}"#))?);
        ids.extend([37, 3]);
        ids.extend(self.encode(user)?);
        ids.push(4);
        Ok(ids)
    }
}
