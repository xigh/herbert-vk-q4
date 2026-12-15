//! Qwen3-Embedding and Qwen3-Reranker: Qwen3 checkpoints (`model_type` `qwen3`, `Qwen3ForCausalLM`) that an engine runs as
//! it runs a chat model, read differently at the end. What tells them apart is their sentence-transformers packaging
//! (`modules.json`), else the name of their directory.
//!
//! - Qwen3-Embedding (`1_Pooling`, `pooling_mode_lasttoken`): the hidden state of the last token after the final norm, the
//!   tokenizer appending `<|endoftext|>` (its `TemplateProcessing`), 1024 values for the 0.6B. The server normalizes it. A
//!   query is sent with its instruction, which is the client's (`Instruct: Given a web search query, retrieve relevant
//!   passages that answer the query\nQuery:` and the query right after, the model card's `prompts.query`); a document is
//!   sent as it is.
//! - Qwen3-VL-Embedding (`model_type` `qwen3_vl`, text only here): the same last token, but the input is first put in
//!   the model's chat template, its instruction as the system message (`<|im_start|>system\n{instruction}<|im_end|>\n
//!   <|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n`, then the tokenizer's `<|endoftext|>`), as the
//!   model's `scripts/qwen3_vl_embedding.py` does ([`vl_prompt`]). The instruction is the request's (`instruction`), else
//!   the template's `default_system_message` (« Represent the user's input. »); one that does not end with a punctuation
//!   mark gets a `.`, as the script adds it.
//! - Qwen3-Reranker (`1_LogitScore`, or `CrossEncoder` in `config_sentence_transformers.json`, or « reranker » in the
//!   directory's name): the pair in the model's prompt ([`Reranker::prompt`]: its system message « Judge whether the
//!   Document meets the requirements… », `<Instruct>`, `<Query>`, `<Document>`, the assistant's turn opened with an empty
//!   thinking block), and the score logit(« yes ») − logit(« no ») of the last token ([`Reranker::score`]): the log-odds
//!   whose sigmoid is the model card's probability. It is computed from the same hidden state with the head's two rows,
//!   read in 16 bits from the checkpoint (not from the engine's head, Q4_0 on some), so it does not depend on whether the
//!   engine keeps the logits.
//! - Another causal reranker of the same packaging (`1_LogitScore`) on `qwen2` (mixedbread's mxbai-rerank-base-v2): its
//!   prompt is its `chat_template.jinja` rendered with the pair as the messages `query` and `document` (sentence-
//!   transformers' « flat » message format), its score logit(`true_token_id`) − logit(`false_token_id`) as above.
//!
//! The pooling module is read in both spellings: `pooling_mode_lasttoken` (sentence-transformers up to 5.4) and
//! `pooling_mode: "lasttoken"` (5.5 on, tencent's R3-embedding-0.6b).

use serde_json::Value;
use unicode_categories::UnicodeCategories;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use tokenizers::Tokenizer;

/// How the server reads a Qwen3 checkpoint.
pub enum Head {
    /// A chat model: the logits.
    Lm,
    /// An embedding model: the last token's hidden state, `dim` values. `instruction`: Qwen3-VL-Embedding's default
    /// instruction, the input then put in its chat template ([`vl_prompt`]); `None`, the input as it is.
    Embedding { dim: usize, instruction: Option<String> },
    /// A reranker: the pair in its prompt, « yes » against « no ».
    Reranker(Reranker),
}

/// How a reranker writes its prompt.
pub enum Form {
    /// Qwen3-Reranker's: [`PREFIX`], the pair with the instruction, [`SUFFIX`].
    Qwen3,
    /// The packaging's chat template, the pair as the messages `query` and `document`.
    Template(herbert_chat::Template),
}

/// A causal reranker's prompt and score.
pub struct Reranker {
    pub form: Form,
    /// The tokens « yes » and « no » (`1_LogitScore`'s `true_token_id`, `false_token_id`).
    pub yes: u32,
    pub no: u32,
    /// The `<Instruct>` of a request (the model card's default, `prompts.query`).
    pub instruction: String,
    /// The head's row of « yes » minus its row of « no », in f32.
    w: Vec<f32>,
}

/// The system message and the start of the user's turn, before the pair.
const PREFIX: &str = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n";
/// The end of the user's turn and the assistant's, its thinking empty: the token after it is « yes » or « no ».
const SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
/// The model card's instruction when the packaging gives none.
const INSTRUCTION: &str = "Given a web search query, retrieve relevant passages that answer the query";

fn json(path: &Path) -> Option<Value> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

/// The head of the checkpoint in `dir`: [`Head::Lm`] for anything but a Qwen3 embedding model or reranker.
pub fn head(dir: &Path) -> Result<Head, String> {
    let config = json(&dir.join("config.json")).ok_or("config.json: unreadable")?;
    let text = config.get("text_config").unwrap_or(&config);
    let model_type = text["model_type"].as_str().unwrap_or_default();
    let vl = model_type == "qwen3_vl_text";
    if model_type != "qwen3" && model_type != "qwen2" && !vl {
        return Ok(Head::Lm);
    }
    // Qwen3-VL-Embedding: the template's default instruction.
    let instruction = vl.then(|| default_instruction(dir));
    let hidden = text["hidden_size"].as_u64().ok_or("config.json: no hidden_size")? as usize;
    let modules: Vec<(String, String)> = json(&dir.join("modules.json"))
        .and_then(|m| m.as_array().cloned())
        .unwrap_or_default()
        .iter()
        .map(|m| (m["type"].as_str().unwrap_or_default().to_string(), m["path"].as_str().unwrap_or_default().to_string()))
        .collect();
    let name = dir.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
    let st = json(&dir.join("config_sentence_transformers.json"));
    // A cross-encoder: the packaging's « yes » and « no », else the tokenizer's.
    let logit = modules.iter().find(|(t, _)| t.ends_with("LogitScore"));
    let cross = st.as_ref().and_then(|s| s["model_type"].as_str()) == Some("CrossEncoder");
    // qwen2: only a reranker that says so (`1_LogitScore`), with its template; a Qwen2.5 chat model stays one.
    if model_type == "qwen2" && logit.is_none() {
        return Ok(Head::Lm);
    }
    if logit.is_some() || cross || (modules.is_empty() && name.contains("reranker")) {
        let ids = logit.and_then(|(_, p)| json(&dir.join(p).join("config.json")));
        let tok = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| format!("tokenizer.json: {e}"))?;
        let id = |key: &str, word: &str| -> Result<u32, String> {
            match ids.as_ref().and_then(|c| c[key].as_u64()) {
                Some(i) => Ok(i as u32),
                None => tok.token_to_id(word).ok_or(format!("tokenizer.json: no token {word:?}")),
            }
        };
        let (yes, no) = (id("true_token_id", "yes")?, id("false_token_id", "no")?);
        let instruction = st.as_ref().and_then(|s| s["prompts"]["query"].as_str()).filter(|s| !s.is_empty()).unwrap_or(INSTRUCTION).to_string();
        let tied = text["tie_word_embeddings"].as_bool().or_else(|| config["tie_word_embeddings"].as_bool()).unwrap_or(false);
        let (ry, rn) = (head_row(dir, yes as usize, hidden, tied)?, head_row(dir, no as usize, hidden, tied)?);
        let w = ry.iter().zip(&rn).map(|(a, b)| a - b).collect();
        let form = if model_type == "qwen3" {
            Form::Qwen3
        } else {
            let source = std::fs::read_to_string(dir.join("chat_template.jinja")).map_err(|e| format!("chat_template.jinja: {e} (a {model_type} reranker's prompt)"))?;
            Form::Template(herbert_chat::Template::from_source(source, herbert_chat::Family::Qwen2).map_err(|e| e.to_string())?)
        };
        return Ok(Head::Reranker(Reranker { form, yes, no, instruction, w }));
    }
    // A pooling module: the last token's, nothing after it but the normalization (no `Dense`).
    if let Some((_, p)) = modules.iter().find(|(t, _)| t.ends_with("Pooling")) {
        if model_type != "qwen3" && !vl {
            return Ok(Head::Lm);
        }
        let pc = json(&dir.join(p).join("config.json")).ok_or(format!("{p}/config.json: unreadable"))?;
        // Two schemas: `pooling_mode_lasttoken: true` (Qwen3-Embedding), `pooling_mode: "lasttoken"` (newer packagings).
        if pc["pooling_mode_lasttoken"].as_bool() != Some(true) && pc["pooling_mode"].as_str() != Some("lasttoken") {
            return Err(format!("{p}/config.json: a Qwen3 embedding model pooled otherwise than on its last token is not served"));
        }
        if let Some((t, _)) = modules.iter().find(|(t, _)| !(t.ends_with("Transformer") || t.ends_with("Pooling") || t.ends_with("Normalize"))) {
            return Err(format!("modules.json: {t} after the pooling is not served"));
        }
        let dim = pc["word_embedding_dimension"].as_u64().or_else(|| pc["embedding_dimension"].as_u64());
        return Ok(Head::Embedding { dim: dim.map_or(hidden, |d| d as usize), instruction });
    }
    if (model_type == "qwen3" || vl) && modules.is_empty() && name.contains("embedding") {
        return Ok(Head::Embedding { dim: hidden, instruction });
    }
    Ok(Head::Lm)
}

impl Head {
    /// The size of the vectors of an embedding model.
    pub fn embedding_dim(&self) -> Option<usize> {
        match self {
            Head::Embedding { dim, .. } => Some(*dim),
            _ => None,
        }
    }

    /// What the logs say of it.
    pub fn describe(&self) -> String {
        match self {
            Head::Lm => "language model".into(),
            Head::Embedding { dim, instruction: None } => format!("Qwen3 embedding model: the last token's hidden state, {dim} values"),
            Head::Embedding { dim, instruction: Some(i) } => {
                format!("Qwen3-VL embedding model (text): the input in the chat template, default instruction {i:?}, the last token's hidden state, {dim} values")
            }
            Head::Reranker(r) => match r.form {
                Form::Qwen3 => format!("Qwen3 reranker: logit(yes {}) − logit(no {}) of the last token", r.yes, r.no),
                Form::Template(_) => format!("causal reranker (its chat template): logit({}) − logit({}) of the last token", r.yes, r.no),
            },
        }
    }
}

/// Qwen3-VL-Embedding's default instruction: `default_system_message` in `chat_template.jinja` (or in the
/// `chat_template` of `tokenizer_config.json`), else the model card's.
fn default_instruction(dir: &Path) -> String {
    const CARD: &str = "Represent the user's input.";
    let source = std::fs::read_to_string(dir.join("chat_template.jinja"))
        .ok()
        .or_else(|| json(&dir.join("tokenizer_config.json")).and_then(|c| c["chat_template"].as_str().map(str::to_string)));
    let Some(source) = source else { return CARD.into() };
    let key = "default_system_message = '";
    let Some(start) = source.find(key).map(|i| i + key.len()) else { return CARD.into() };
    let (mut out, mut chars) = (String::new(), source[start..].chars());
    while let Some(c) = chars.next() {
        match c {
            '\\' => out.extend(chars.next()),
            '\'' => return out,
            c => out.push(c),
        }
    }
    CARD.into()
}

/// Qwen3-VL-Embedding's input for `text`: the chat template's rendering of the system message (`instruction`, a `.`
/// added when it does not end with a punctuation mark, Unicode's `P*` as the script's
/// `unicodedata.category`, blanks around it removed) and the user's text, the assistant's
/// turn opened. The tokenizer then appends `<|endoftext|>`, on which the pooling falls. An empty text is `NULL`, as in
/// the script.
pub fn vl_prompt(instruction: &str, text: &str) -> String {
    let mut i = instruction.trim().to_string();
    if i.chars().last().is_some_and(|c| !c.is_punctuation()) {
        i.push('.');
    }
    let text = if text.is_empty() { "NULL" } else { text };
    format!("<|im_start|>system\n{i}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n")
}

impl Reranker {
    /// The tokens of (`query`, `doc`) in the model's prompt, its three parts encoded apart without special tokens, as the
    /// model card does.
    pub fn prompt(&self, tok: &Tokenizer, query: &str, doc: &str) -> Result<Vec<u32>, String> {
        if let Form::Template(t) = &self.form {
            let messages = serde_json::json!([{ "role": "query", "content": query }, { "role": "document", "content": doc }]);
            let text = t.render(&messages, None, false, true).map_err(|e| format!("reranker template: {e}"))?;
            return Ok(tok.encode(text.as_str(), false).map_err(|e| format!("tokenizer: {e}"))?.get_ids().to_vec());
        }
        let pair = format!("<Instruct>: {}\n<Query>: {query}\n<Document>: {doc}", self.instruction);
        let mut ids = Vec::new();
        for part in [PREFIX, pair.as_str(), SUFFIX] {
            ids.extend_from_slice(tok.encode(part, false).map_err(|e| format!("tokenizer: {e}"))?.get_ids());
        }
        Ok(ids)
    }

    /// logit(« yes ») − logit(« no ») from the last token's hidden state after the final norm.
    pub fn score(&self, hidden: &[f32]) -> f32 {
        self.w.iter().zip(hidden).map(|(w, h)| (*w as f64) * (*h as f64)).sum::<f64>() as f32
    }
}

/// The engine's 16-bit values (`herbert_chat::half16`) of a hidden state, in f32.
pub fn widen(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|&b| herbert_chat::half16::to_f32(b)).collect()
}

/// Row `row` of the language head (`lm_head.weight`, or the embeddings when they are `tied`), `hidden` values, read from
/// the checkpoint's safetensors.
fn head_row(dir: &Path, row: usize, hidden: usize, tied: bool) -> Result<Vec<f32>, String> {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    files.sort();
    let embed = &["model.embed_tokens.weight", "embed_tokens.weight", "model.language_model.embed_tokens.weight"][..];
    let order: &[&[&str]] = if tied { &[embed] } else { &[&["lm_head.weight"], embed] };
    for names in order {
        for f in &files {
            let mut file = std::fs::File::open(f).map_err(|e| format!("{}: {e}", f.display()))?;
            let mut n = [0u8; 8];
            file.read_exact(&mut n).map_err(|e| format!("{}: {e}", f.display()))?;
            let n = u64::from_le_bytes(n);
            let mut header = vec![0u8; n as usize];
            file.read_exact(&mut header).map_err(|e| format!("{}: {e}", f.display()))?;
            let header: Value = serde_json::from_slice(&header).map_err(|e| format!("{}: {e}", f.display()))?;
            let Some(t) = names.iter().find_map(|k| header.get(*k)) else { continue };
            let size = match t["dtype"].as_str() {
                Some("BF16" | "F16") => 2,
                Some("F32") => 4,
                d => return Err(format!("{}: the head in {d:?}", f.display())),
            };
            let shape: Vec<u64> = t["shape"].as_array().map(|a| a.iter().filter_map(Value::as_u64).collect()).unwrap_or_default();
            if shape.len() != 2 || shape[1] as usize != hidden || row as u64 >= shape[0] {
                return Err(format!("{}: the head's shape {shape:?}, row {row} of {hidden}", f.display()));
            }
            let start = t["data_offsets"][0].as_u64().ok_or("safetensors: no data_offsets")?;
            file.seek(SeekFrom::Start(8 + n + start + (row * hidden * size) as u64)).map_err(|e| e.to_string())?;
            let mut b = vec![0u8; hidden * size];
            file.read_exact(&mut b).map_err(|e| e.to_string())?;
            return Ok(match t["dtype"].as_str() {
                Some("BF16") => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
                Some("F16") => b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
                _ => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            });
        }
    }
    Err(format!("{}: no language head nor embeddings in the safetensors", dir.display()))
}

/// IEEE half to f32, exactly.
fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    let mag = match e {
        0 => m as f32 * (1.0 / 16_777_216.0),
        31 => f32::from_bits(0x7f80_0000 | (m << 13)),
        _ => f32::from_bits(((e + 112) << 23) | (m << 13)),
    };
    if s == 1 {
        -mag
    } else {
        mag
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vl_prompt_instruction() {
        let p = |i: &str, t: &str| vl_prompt(i, t);
        assert_eq!(p("Represent the user's input.", "chien"), "<|im_start|>system\nRepresent the user's input.<|im_end|>\n<|im_start|>user\nchien<|im_end|>\n<|im_start|>assistant\n");
        // A `.` unless the instruction ends with a punctuation mark (Unicode `P*`, not a symbol), blanks removed.
        assert!(p("  Retrieve passages  ", "q").starts_with("<|im_start|>system\nRetrieve passages.<|im_end|>"));
        assert!(p("Find it?", "q").starts_with("<|im_start|>system\nFind it?<|im_end|>"));
        assert!(p("Trouve-le »", "q").starts_with("<|im_start|>system\nTrouve-le »<|im_end|>"));
        assert!(p("Cost in $", "q").starts_with("<|im_start|>system\nCost in $.<|im_end|>"));
        assert!(p("Le texte", "").contains("<|im_start|>user\nNULL<|im_end|>"));
    }

    /// With `HERBERT_QWEN3VL_EMB_DIR` (Qwen3-VL-Embedding-2B's directory): the default instruction read from its template,
    /// and the tokens of [`vl_prompt`] with the tokenizer's `<|endoftext|>` equal to those of the model's
    /// `scripts/qwen3_vl_embedding.py` (`format_model_input`, `_preprocess_inputs`), taken on beta on 15 November 2026.
    #[test]
    fn vl_prompt_tokens_as_the_script() {
        let Ok(dir) = std::env::var("HERBERT_QWEN3VL_EMB_DIR") else {
            eprintln!("HERBERT_QWEN3VL_EMB_DIR unset: skipped");
            return;
        };
        let dir = Path::new(&dir);
        let Head::Embedding { instruction: Some(default), dim } = head(dir).unwrap() else { panic!("not read as Qwen3-VL-Embedding") };
        assert_eq!((default.as_str(), dim), ("Represent the user's input.", 2048));
        let tok = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        let sys_default = [151644, 8948, 198, 65743, 279, 1196, 594, 1946, 13, 151645, 198, 151644, 872, 198];
        let sys_retrieve = [151644, 8948, 198, 87665, 46769, 429, 4226, 279, 3405, 13, 151645, 198, 151644, 872, 198];
        let tail = [151645, 198, 151644, 77091, 198, 151643];
        let cases: [(Option<&str>, &str, &[u32], &[u32]); 5] = [
            (None, "Le chat dort sur le canapé.", &sys_default, &[2304, 6236, 52434, 1729, 512, 646, 391, 963, 13]),
            (None, "A woman playing with her dog on a beach at sunset.", &sys_default, &[32, 5220, 5619, 448, 1059, 5562, 389, 264, 11321, 518, 42984, 13]),
            (Some("Retrieve passages that answer the question"), "Quelle est la capitale de la France ?", &sys_retrieve, &[2183, 6712, 1788, 1187, 60410, 1574, 409, 1187, 9625, 937]),
            (Some("Retrieve passages that answer the question."), "Paris est la capitale de la France.", &sys_retrieve, &[59604, 1788, 1187, 60410, 1574, 409, 1187, 9625, 13]),
            (None, "x", &sys_default, &[87]),
        ];
        for (instruction, text, head_ids, body) in cases {
            let want: Vec<u32> = head_ids.iter().chain(body).chain(&tail).copied().collect();
            let got = tok.encode(vl_prompt(instruction.unwrap_or(&default), text), true).unwrap().get_ids().to_vec();
            assert_eq!(got, want, "{text:?}");
        }
    }
}
