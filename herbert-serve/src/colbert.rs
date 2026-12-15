//! A late-interaction reranker (ColBERT, PyLate's packaging: `config_sentence_transformers.json` `model_type` `ColBERT`,
//! LiquidAI/LFM2.5-ColBERT-350M): the query and each document encoded apart into one vector per token, the score
//! MaxSim, `Σ_q max_d q·d` over the query's vectors and the document's, every vector of unit length. What
//! sentence-transformers' `MultiVectorEncoder` (6.x) does with such a checkpoint, read from the packaging:
//!
//! - a query: `query_prefix` (`[Q] `) put before the text, tokenized with the tokenizer's special tokens
//!   (`<|startoftext|>` first), cut at `query_length` (32) tokens, then filled up to `query_length` with the expansion
//!   token (the tokenizer's mask token, else its end-of-sequence token: `<|im_end|>`). With
//!   `attend_to_expansion_tokens` false, the filling rows attend to the others but are not attended to; every row is
//!   scored.
//! - a document: `document_prefix` (`[D] `) before the text, cut at `document_length` (512) tokens; the rows of the
//!   `skiplist_words` tokens (punctuation) are encoded and then left out of the score.
//!
//! The engine gives the vectors ([`crate::Backend::token_vectors`]: the encoder, its projection, normalized); the
//! server builds the inputs and scores them here.

use serde_json::Value;
use std::path::Path;
use tokenizers::Tokenizer;

/// One input of a late-interaction model: its tokens, of which the first `keys` are attended to.
pub struct LateInput {
    pub ids: Vec<u32>,
    pub keys: usize,
    /// The rows that count in the score (a document's skiplist left out); `None`: all of them.
    pub keep: Option<Vec<bool>>,
}

/// What the packaging says of the inputs and the score.
pub struct ColBert {
    query_prefix: String,
    document_prefix: String,
    query_length: usize,
    document_length: usize,
    /// The token that fills a query up to `query_length`, `None` without query expansion.
    expansion: Option<u32>,
    attend_expansion: bool,
    skip: Vec<u32>,
    /// The tokenizer without its own truncation (the lengths are the packaging's).
    tok: Tokenizer,
}

fn json(path: &Path) -> Option<Value> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

impl ColBert {
    /// The late-interaction packaging of `dir`, `None` when it has none.
    pub fn from_dir(dir: &Path, tok: &Tokenizer) -> Result<Option<ColBert>, String> {
        let Some(st) = json(&dir.join("config_sentence_transformers.json")) else { return Ok(None) };
        if st["model_type"].as_str() != Some("ColBERT") {
            return Ok(None);
        }
        let n = |key: &str, default: u64| st[key].as_u64().unwrap_or(default) as usize;
        let tc = json(&dir.join("tokenizer_config.json")).unwrap_or_default();
        let name = |v: &Value| v.as_str().map(String::from).or_else(|| v["content"].as_str().map(String::from));
        let expansion = if st["do_query_expansion"].as_bool().unwrap_or(true) {
            let word = name(&tc["mask_token"]).or_else(|| name(&tc["eos_token"])).ok_or("tokenizer_config.json: no mask_token nor eos_token for the query expansion")?;
            Some(tok.token_to_id(&word).ok_or(format!("tokenizer.json: no token {word:?}"))?)
        } else {
            None
        };
        // A skiplist word that is not one token of the vocabulary is left out, as sentence-transformers does.
        let skip = st["skiplist_words"].as_array().map(|a| a.iter().filter_map(Value::as_str).filter_map(|w| tok.token_to_id(w)).collect()).unwrap_or_default();
        let mut own = tok.clone();
        own.with_truncation(None).map_err(|e| format!("tokenizer: {e}"))?;
        own.with_padding(None);
        Ok(Some(ColBert {
            query_prefix: st["query_prefix"].as_str().unwrap_or("").to_string(),
            document_prefix: st["document_prefix"].as_str().unwrap_or("").to_string(),
            query_length: n("query_length", 32),
            document_length: n("document_length", 512),
            expansion,
            attend_expansion: st["attend_to_expansion_tokens"].as_bool().unwrap_or(false),
            skip,
            tok: own,
        }))
    }

    fn encode(&self, text: &str, max: usize) -> Result<Vec<u32>, String> {
        let mut ids = self.tok.encode(text, true).map_err(|e| format!("tokenizer: {e}"))?.get_ids().to_vec();
        ids.truncate(max);
        Ok(ids)
    }

    /// The query's tokens, filled up to `query_length` by the expansion token.
    pub fn query(&self, text: &str) -> Result<LateInput, String> {
        let mut ids = self.encode(&format!("{}{text}", self.query_prefix), self.query_length)?;
        let keys = ids.len();
        if let Some(e) = self.expansion {
            ids.resize(self.query_length, e);
        }
        Ok(LateInput { keys: if self.attend_expansion { ids.len() } else { keys }, ids, keep: None })
    }

    /// A document's tokens and the rows that count (not in the skiplist).
    pub fn document(&self, text: &str) -> Result<LateInput, String> {
        let ids = self.encode(&format!("{}{text}", self.document_prefix), self.document_length)?;
        let keep = ids.iter().map(|id| !self.skip.contains(id)).collect();
        Ok(LateInput { keys: ids.len(), ids, keep: Some(keep) })
    }

    /// MaxSim of the query's vectors against a document's (`dim` values a row, rows of unit length), over the document's
    /// rows `keep` says count; `f64` sums.
    pub fn maxsim(q: &[f32], d: &[f32], keep: Option<&[bool]>, dim: usize) -> f32 {
        let rows: Vec<&[f32]> = d.chunks_exact(dim).enumerate().filter(|(i, _)| keep.is_none_or(|k| k[*i])).map(|(_, r)| r).collect();
        if rows.is_empty() {
            return 0.0;
        }
        q.chunks_exact(dim)
            .map(|qr| rows.iter().map(|dr| qr.iter().zip(*dr).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>()).fold(f64::NEG_INFINITY, f64::max))
            .sum::<f64>() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::ColBert;

    #[test]
    fn maxsim_takes_the_best_kept_row() {
        let q = [1.0, 0.0, 0.0, 1.0];
        let d = [0.0, 1.0, 1.0, 0.0, 0.6, 0.8];
        assert!((ColBert::maxsim(&q, &d, None, 2) - 2.0).abs() < 1e-6);
        // Without the row (1, 0): q₀ meets 0.6, q₁ meets 1.0.
        assert!((ColBert::maxsim(&q, &d, Some(&[true, false, true]), 2) - 1.6).abs() < 1e-6);
    }
}
