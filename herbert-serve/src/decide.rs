//! LiquidAI's d1 decision models (`config.json` `model_type` `d1_omni`, d1-omni-600M), text path: named questions over one
//! state, each answered by a distribution over its options (`/v1/decide`). A port of the model's `prompt.py` and of
//! `modeling_d1.py`'s `system_one` / `_forward`:
//!
//! ```text
//! <bos> <state> state <q> instructions <opt> <mask> option_0 </opt> <opt> <mask> option_1 </opt> ... <decide>
//! ```
//!
//! Every piece is tokenized apart (`encode(escape(piece), false)`), never an assembled string; the delimiters come from the
//! tokenizer's reserved block (`<|reserved_7|>` … `<|reserved_11|>`, `<|mask|>`), and `<|name|>` in the caller's text is
//! rewritten `<¦name¦>` so it can never forge one. The engine gives the head's raw logits at the markers
//! ([`crate::Backend::decide_batch`]); here they are divided by the calibrated temperature, softmaxed, and a noul's read
//! back from the model's `[false, true]` into `[yes, no]`.

use serde_json::{json, Map, Value};
use std::path::Path;
use tokenizers::Tokenizer;

/// The three kinds of question, in the model's numbering (`QTYPES`: choice 0, score 1, noul 2).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Choice,
    Score,
    Noul,
}

impl Kind {
    pub fn qtype(self) -> usize {
        match self {
            Kind::Choice => 0,
            Kind::Score => 1,
            Kind::Noul => 2,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Kind::Choice => "choice",
            Kind::Score => "score",
            Kind::Noul => "noul",
        }
    }
}

/// A question of the Decision Index schema, checked as `prompt.Question` checks it.
#[derive(Clone, Debug)]
pub struct Question {
    pub kind: Kind,
    pub instructions: String,
    /// `null` when absent.
    pub criteria: Value,
}

impl Question {
    /// `prompt.as_question` of a JSON value; the errors are Python's messages.
    pub fn from_value(q: &Value) -> Result<Question, String> {
        let shape = "a question is a dict with `type`, `instructions` and, for choice and score, `criteria`";
        let Some(o) = q.as_object() else { return Err(shape.into()) };
        let (Some(t), Some(ins)) = (o.get("type"), o.get("instructions")) else { return Err(shape.into()) };
        let kind = match t.as_str() {
            Some("choice") => Kind::Choice,
            Some("score") => Kind::Score,
            Some("noul") => Kind::Noul,
            _ => {
                let got = match t {
                    Value::String(s) => format!("'{s}'"),
                    v => py_json(v),
                };
                return Err(format!("question type must be one of ['choice', 'noul', 'score'], got {got}"));
            }
        };
        // `str(q["instructions"])`: a string as it is, a number or a boolean as Python writes it.
        let instructions = match ins {
            Value::String(s) => s.clone(),
            Value::Number(_) => py_json(ins),
            Value::Bool(b) => (if *b { "True" } else { "False" }).into(),
            _ => return Err("instructions must be a string".into()),
        };
        let criteria = o.get("criteria").cloned().unwrap_or(Value::Null);
        match kind {
            Kind::Choice if !criteria.as_object().is_some_and(|m| m.len() >= 2) => return Err("a choice needs criteria {name: description} with at least two options".into()),
            Kind::Score if !criteria.as_array().is_some_and(|a| (2..=10).contains(&a.len())) => return Err("a score needs criteria: a list of 2 to 10 level descriptions, lowest first".into()),
            Kind::Noul if !criteria.is_null() && !criteria.is_object() => return Err(r#"noul criteria are optional: {"true": "...", "false": "..."} (or "yes", "no")"#.into()),
            _ => {}
        }
        Ok(Question { kind, instructions, criteria })
    }

    /// The options the head scores: 2 for a noul, else one per criterion.
    pub fn options(&self) -> usize {
        match self.kind {
            Kind::Noul => 2,
            Kind::Choice => self.criteria.as_object().map_or(0, |m| m.len()),
            Kind::Score => self.criteria.as_array().map_or(0, |a| a.len()),
        }
    }

    /// `prompt.temperature_key`: `type:2`, `type:3-5`, `type:6-10` or `type:11+`.
    pub fn temperature_key(&self) -> String {
        let k = self.options();
        let bucket = if k <= 2 {
            "2"
        } else if k <= 5 {
            "3-5"
        } else if k <= 10 {
            "6-10"
        } else {
            "11+"
        };
        format!("{}:{bucket}", self.kind.name())
    }

    /// `prompt.render_options` (text path, no audio): the option texts in the model's order, a noul `[false, true]`.
    pub fn render_options(&self) -> Vec<String> {
        let blank = |v: &Value| v.is_null() || v.as_str() == Some("");
        match self.kind {
            Kind::Choice => self.criteria.as_object().map(|m| m.iter().map(|(k, v)| if blank(v) { k.clone() } else { format!("{k}: {}", criterion(v)) }).collect()).unwrap_or_default(),
            Kind::Score => self.criteria.as_array().map(|a| a.iter().enumerate().map(|(i, c)| format!("level {i}: {}", criterion(c))).collect()).unwrap_or_default(),
            Kind::Noul => {
                // `crit.get("false", crit.get("no"))`: a key present (even null) wins over its synonym.
                let empty = Map::new();
                let crit = self.criteria.as_object().unwrap_or(&empty);
                let pick = |a: &str, b: &str| crit.get(a).or_else(|| crit.get(b)).cloned().unwrap_or(Value::Null);
                let (f, t) = (pick("false", "no"), pick("true", "yes"));
                vec![
                    format!("false: {}", if blank(&f) { "no, the statement does not hold".to_string() } else { criterion(&f) }),
                    format!("true: {}", if blank(&t) { "yes, the statement holds".to_string() } else { criterion(&t) }),
                ]
            }
        }
    }
}

/// `prompt._criterion`: a string as it is, anything else as `json.dumps(ensure_ascii=False)`.
fn criterion(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        v => py_json(v),
    }
}

/// `prompt.serialize`: a string as it is, anything else as `json.dumps(ensure_ascii=False)`.
pub fn serialize(state: &Value) -> String {
    criterion(state)
}

/// `prompt.escape`: `<|name|>` (name in `[A-Za-z0-9_]+`) becomes `<¦name¦>`, so the caller's text cannot emit a delimiter
/// or the marker. The regex's leftmost scan, by hand.
pub fn escape(text: &str) -> String {
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let (mut i, mut copied) = (0, 0);
    while i + 1 < b.len() {
        if b[i] == b'<' && b[i + 1] == b'|' {
            let mut j = i + 2;
            while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_') {
                j += 1;
            }
            if j > i + 2 && j + 1 < b.len() && b[j] == b'|' && b[j + 1] == b'>' {
                out.push_str(&text[copied..i]);
                out.push_str("<¦");
                out.push_str(&text[i + 2..j]);
                out.push_str("¦>");
                i = j + 2;
                copied = i;
                continue;
            }
        }
        i += 1;
    }
    out.push_str(&text[copied..]);
    out
}

/// `json.dumps(v, ensure_ascii=False)` as Python writes it: `", "` and `": "`, the keys in their order, strings escaped as
/// Python escapes them, floats as Python's `repr`.
pub fn py_json(v: &Value) -> String {
    let mut out = String::new();
    write_py(v, &mut out);
    out
}

fn write_py(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => match (n.as_u64(), n.as_i64(), n.as_f64()) {
            (Some(u), _, _) => out.push_str(&u.to_string()),
            (_, Some(i), _) => out.push_str(&i.to_string()),
            (_, _, Some(f)) => out.push_str(&py_float(f)),
            _ => out.push_str(&n.to_string()),
        },
        Value::String(s) => write_py_str(s, out),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py(x, out);
            }
            out.push(']');
        }
        Value::Object(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_str(k, out);
                out.push_str(": ");
                write_py(x, out);
            }
            out.push('}');
        }
    }
}

/// Python's `json` string with `ensure_ascii=False`: `\"`, `\\`, `\n`, `\r`, `\t`, `\b`, `\f`, the other controls below
/// 0x20 as `\u00xx` (lowercase), everything else as it is.
fn write_py_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Python's `repr` of a float: the shortest digits that read back, written as a decimal when the decimal exponent is in
/// [-4, 16) (`.0` after an integer), else `d.ddde±XX` (at least two exponent digits). NaN and infinities as `json.dumps`
/// writes them.
pub fn py_float(f: f64) -> String {
    if f.is_nan() {
        return "NaN".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    // Rust's `{:e}` gives the shortest round-trip digits: `-1.2345e-7`, `0e0`.
    let e = format!("{:e}", f);
    let (mant, exp) = e.split_once('e').unwrap_or((&e, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let (neg, mant) = match mant.strip_prefix('-') {
        Some(m) => (true, m),
        None => (false, mant),
    };
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let n = digits.len() as i32;
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if (-4..16).contains(&exp) {
        if exp >= 0 {
            if n <= exp + 1 {
                out.push_str(&digits);
                out.push_str(&"0".repeat((exp + 1 - n) as usize));
                out.push_str(".0");
            } else {
                out.push_str(&digits[..(exp + 1) as usize]);
                out.push('.');
                out.push_str(&digits[(exp + 1) as usize..]);
            }
        } else {
            out.push_str("0.");
            out.push_str(&"0".repeat((-exp - 1) as usize));
            out.push_str(&digits);
        }
    } else {
        out.push_str(&digits[..1]);
        if n > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push_str(&format!("e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs()));
    }
    out
}

/// What the packaging gives the prompt and the calibration.
pub struct Decider {
    /// The tokenizer without truncation nor padding.
    tok: Tokenizer,
    bos: u32,
    state: u32,
    q: u32,
    opt: u32,
    opt_end: u32,
    decide: u32,
    mask: u32,
    max_length: usize,
    temperatures: Map<String, Value>,
}

fn json_file(path: &Path) -> Option<Value> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

/// Whether `dir` holds a d1 decision model (`config.json` `model_type` `d1_omni`).
pub fn is_d1(dir: &Path) -> bool {
    json_file(&dir.join("config.json")).is_some_and(|c| c["model_type"].as_str() == Some("d1_omni"))
}

/// The per-option token budget of `prompt.encode` (`per_option`).
const PER_OPTION: usize = 24;

impl Decider {
    /// The d1 packaging of `dir`, `None` when it is not a d1 model.
    pub fn from_dir(dir: &Path, tok: &Tokenizer) -> Result<Option<Decider>, String> {
        let Some(config) = json_file(&dir.join("config.json")) else { return Ok(None) };
        if config["model_type"].as_str() != Some("d1_omni") {
            return Ok(None);
        }
        let mut own = tok.clone();
        own.with_truncation(None).map_err(|e| format!("tokenizer: {e}"))?;
        own.with_padding(None);
        let id = |s: &str| own.token_to_id(s).ok_or(format!("tokenizer.json: no token {s:?}"));
        Ok(Some(Decider {
            bos: config["bos_token_id"].as_u64().unwrap_or(1) as u32,
            state: id("<|reserved_7|>")?,
            q: id("<|reserved_8|>")?,
            opt: id("<|reserved_9|>")?,
            opt_end: id("<|reserved_10|>")?,
            decide: id("<|reserved_11|>")?,
            mask: id("<|mask|>")?,
            max_length: config["max_length"].as_u64().unwrap_or(16384) as usize,
            temperatures: config["temperatures"].as_object().cloned().unwrap_or_default(),
            tok: own,
        }))
    }

    /// `config.json`'s `max_length`: the positions the model was trained on.
    pub fn max_length(&self) -> usize {
        self.max_length
    }

    /// `tok(escape(s), add_special_tokens=False)["input_ids"]`.
    fn enc(&self, s: &str) -> Result<Vec<u32>, String> {
        Ok(self.tok.encode(escape(s).as_str(), false).map_err(|e| format!("tokenizer: {e}"))?.get_ids().to_vec())
    }

    /// The state's tokens, whole (`enc(serialize(state))`, `null` read as `""`): once per request, cut per question by
    /// [`Self::encode`].
    pub fn state_tokens(&self, state: &Value) -> Result<Vec<u32>, String> {
        self.enc(&if state.is_null() { String::new() } else { serialize(state) })
    }

    /// `prompt.encode` of one question over the state whose tokens are `state` ([`Self::state_tokens`]), in at most
    /// `max_len` positions: the token ids and the position of each option's marker.
    pub fn encode(&self, state: &[u32], q: &Question, max_len: usize) -> Result<(Vec<u32>, Vec<usize>), String> {
        let opts = q.render_options();
        let k = opts.len() as i64;
        let budget = (96i64).max((k * PER_OPTION as i64 + 32).min((max_len / 2) as i64));
        // Python's `//`: the floor.
        let per = (2i64).max((budget - 3 * k).div_euclid(k)) as usize;
        let mut question = vec![self.q];
        question.extend(self.enc(&q.instructions)?);
        question.truncate((16i64).max(budget) as usize);
        let mut markers = Vec::with_capacity(opts.len());
        for text in &opts {
            markers.push(question.len() + 1);
            question.push(self.opt);
            question.push(self.mask);
            let mut t = self.enc(&format!(" {text}"))?;
            t.truncate(per);
            question.extend(t);
            question.push(self.opt_end);
        }
        question.push(self.decide);
        let room = max_len.saturating_sub(question.len() + 2);
        let state_len = 1 + state.len().min(room);
        let mut ids = Vec::with_capacity(1 + state_len + question.len());
        ids.push(self.bos);
        ids.push(self.state);
        ids.extend_from_slice(&state[..state.len().min(room)]);
        ids.extend(question);
        ids.truncate(max_len);
        let markers: Vec<usize> = markers.into_iter().map(|m| m + 1 + state_len).collect();
        if markers.last().is_none_or(|m| *m >= max_len) {
            return Err("the options do not fit in the context".into());
        }
        Ok((ids, markers))
    }

    /// The calibrated temperature: `temperatures[temperature_key]`, else `temperatures[type]`, else 1.
    pub fn temperature(&self, q: &Question) -> f64 {
        self.temperatures.get(&q.temperature_key()).or_else(|| self.temperatures.get(q.kind.name())).and_then(Value::as_f64).unwrap_or(1.0)
    }

    /// The head's raw logits made a distribution: the first `options` divided by the temperature, softmaxed (`f64`), a
    /// noul's read back from `[false, true]` into `[yes, no]`.
    pub fn probabilities(&self, q: &Question, logits: &[f32]) -> Result<Vec<f64>, String> {
        let k = q.options();
        if logits.len() < k {
            return Err(format!("the engine gave {} logits for {k} options", logits.len()));
        }
        let t = self.temperature(q);
        let z: Vec<f64> = logits[..k].iter().map(|x| *x as f64 / t).collect();
        let m = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = z.iter().map(|x| (x - m).exp()).collect();
        let s: f64 = e.iter().sum();
        let mut p: Vec<f64> = e.iter().map(|x| x / s).collect();
        if q.kind == Kind::Noul {
            p.reverse();
        }
        Ok(p)
    }
}

/// `prompt.answer`: a noul's P(yes) (and here its `probabilities` `{yes, no}` too); a choice's pick, its confidence and
/// probabilities; a score's expected level, confidence, probabilities and legend.
pub fn answer(q: &Question, probs: &[f64]) -> Value {
    if q.kind == Kind::Noul {
        return json!({ "type": "noul", "noul": probs[0], "probabilities": { "yes": probs[0], "no": probs[1] } });
    }
    // Python's `max`: the first of the highest.
    let mut best = 0;
    for (i, p) in probs.iter().enumerate() {
        if *p > probs[best] {
            best = i;
        }
    }
    match q.kind {
        Kind::Choice => {
            let names: Vec<&String> = q.criteria.as_object().map(|m| m.keys().collect()).unwrap_or_default();
            let mut dist = Map::new();
            for (n, p) in names.iter().zip(probs) {
                dist.insert((*n).clone(), json!(p));
            }
            json!({ "type": "choice", "choice": names[best], "confidence": probs[best], "probabilities": dist })
        }
        _ => {
            let mut dist = Map::new();
            let mut legend = Map::new();
            for (i, p) in probs.iter().enumerate() {
                dist.insert(i.to_string(), json!(p));
            }
            for (i, c) in q.criteria.as_array().into_iter().flatten().enumerate() {
                legend.insert(i.to_string(), json!(criterion(c)));
            }
            let score: f64 = probs.iter().enumerate().map(|(i, p)| i as f64 * p).sum();
            json!({ "type": "score", "score": score, "confidence": probs[best], "probabilities": dist, "legend": legend })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn py_float_writes_as_python_repr() {
        let cases = [
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.0, "1.0"),
            (118.5, "118.5"),
            (0.1, "0.1"),
            (1e-4, "0.0001"),
            (1.5e-5, "1.5e-05"),
            (1.5e-7, "1.5e-07"),
            (1e16, "1e+16"),
            (1.2345e16, "1.2345e+16"),
            (9999999999999998.0, "9999999999999998.0"),
            (123456789012345.6, "123456789012345.6"),
            (2.8011993435939075e-06, "2.8011993435939075e-06"),
            (1e300, "1e+300"),
            (-2.5e-300, "-2.5e-300"),
            (f64::INFINITY, "Infinity"),
        ];
        for (f, want) in cases {
            assert_eq!(py_float(f), want, "{f:e}");
        }
    }

    #[test]
    fn py_json_writes_as_python_dumps() {
        let v: Value = serde_json::from_str(r#"{"z": 1, "a": [1.0, -2, 3.25e-7, true, null, {}], "é\"\\": "a\nb\tc\u0001\u001f\b\fé€\u007f", "e": []}"#).unwrap();
        assert_eq!(py_json(&v), r#"{"z": 1, "a": [1.0, -2, 3.25e-07, true, null, {}], "é\"\\": "a\nb\tc\u0001\u001f\b\fé€"#.to_string() + "\u{7f}" + r#"", "e": []}"#);
    }

    #[test]
    fn escape_rewrites_the_special_tokens_only() {
        assert_eq!(escape("a <|im_end|> b <|reserved_11|><|mask|>"), "a <¦im_end¦> b <¦reserved_11¦><¦mask¦>");
        assert_eq!(escape("<|<|a|> <||> <|a b|> <|é|> <|x|"), "<|<¦a¦> <||> <|a b|> <|é|> <|x|");
        assert_eq!(escape("é<|x_1|>é"), "é<¦x_1¦>é");
        assert_eq!(escape(""), "");
    }

    #[test]
    fn questions_are_checked_as_python_checks_them() {
        let bad = |v: Value| Question::from_value(&v).unwrap_err();
        assert!(bad(json!({"type": "choice", "instructions": "x", "criteria": {"a": 1}})).starts_with("a choice needs"));
        assert!(bad(json!({"type": "score", "instructions": "x", "criteria": ["a"]})).starts_with("a score needs"));
        assert!(bad(json!({"type": "noul", "instructions": "x", "criteria": ["a"]})).starts_with("noul criteria"));
        assert_eq!(bad(json!({"type": "x", "instructions": "x"})), "question type must be one of ['choice', 'noul', 'score'], got 'x'");
        assert!(bad(json!({"type": "noul"})).starts_with("a question is a dict"));
        let q = Question::from_value(&json!({"type": "noul", "instructions": "x", "criteria": {"false": null, "no": "nope", "yes": {"a": 1.5}}})).unwrap();
        assert_eq!(q.render_options(), vec!["false: no, the statement does not hold".to_string(), r#"true: {"a": 1.5}"#.to_string()]);
        let q = Question::from_value(&json!({"type": "choice", "instructions": "x", "criteria": {"b": "", "a": "A"}})).unwrap();
        assert_eq!(q.render_options(), vec!["b".to_string(), "a: A".to_string()]);
        assert_eq!(q.temperature_key(), "choice:2");
    }

    /// The d1-omni-600M reference (`ref_omni600m.py`, transformers fp32): every question's `ids` and `markers` as
    /// `prompt.encode` gives them, and its `probs` and the entry's `system_one` from the reference's raw logits. Run with
    /// `HERBERT_D1_TOKENIZER` (a folder with the model's `tokenizer.json` and `config.json`) and `HERBERT_D1_REF`
    /// (`ref-omni600m-fp32.json`, the entries `entrees-omni600m.json` beside it or at `HERBERT_D1_ENTRIES`); skipped
    /// without them.
    #[test]
    fn decide_matches_the_reference() {
        let (Ok(dir), Ok(refp)) = (std::env::var("HERBERT_D1_TOKENIZER"), std::env::var("HERBERT_D1_REF")) else {
            eprintln!("decide_matches_the_reference: HERBERT_D1_TOKENIZER or HERBERT_D1_REF unset, skipped");
            return;
        };
        let dir = Path::new(&dir);
        let refp = Path::new(&refp);
        let entries_path = std::env::var("HERBERT_D1_ENTRIES").map(std::path::PathBuf::from).unwrap_or_else(|_| refp.with_file_name("entrees-omni600m.json"));
        let tok = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        let d = Decider::from_dir(dir, &tok).unwrap().expect("a d1 model");
        let reference = json_file(refp).expect("reference");
        let entries = json_file(&entries_path).expect("entries");
        let entries = entries.as_array().unwrap();
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-6;
        let (mut n, mut same_ids, mut worst_p, mut worst_api) = (0, 0, 0f64, 0f64);
        let mut failures = Vec::new();
        for r in reference["entries"].as_array().unwrap() {
            let e = entries.iter().find(|e| e["id"] == r["id"]).expect("entry of the reference");
            let qs = e["questions"].as_object().unwrap();
            let state = d.state_tokens(&e["state"]).unwrap();
            let (mut answers, mut used) = (Map::new(), 0);
            for rq in r["questions"].as_array().unwrap() {
                n += 1;
                let name = rq["name"].as_str().unwrap();
                let q = Question::from_value(&qs[name]).unwrap();
                let (ids, markers) = d.encode(&state, &q, d.max_length()).unwrap();
                let rids: Vec<u32> = rq["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
                let rmarkers: Vec<usize> = rq["markers"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
                if ids == rids && markers == rmarkers {
                    same_ids += 1;
                } else {
                    let at = ids.iter().zip(&rids).position(|(a, b)| a != b);
                    failures.push(format!("{} {name}: ids differ (lengths {} vs {}, first difference at {at:?}), markers {markers:?} vs {rmarkers:?}", r["id"], ids.len(), rids.len()));
                }
                assert_eq!(rq["qtype"].as_u64().unwrap() as usize, q.kind.qtype());
                assert!(close(d.temperature(&q), rq["temperature"].as_f64().unwrap()), "{} {name}: temperature", r["id"]);
                let logits: Vec<f32> = rq["logits"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
                let p = d.probabilities(&q, &logits).unwrap();
                for (a, b) in p.iter().zip(rq["probs"].as_array().unwrap()) {
                    worst_p = worst_p.max((a - b.as_f64().unwrap()).abs());
                }
                used += rids.len();
                answers.insert(name.to_string(), answer(&q, &p));
            }
            // `system_one`: the same answers (a noul's `probabilities` is ours, not Python's), the same usage. Its numbers to
            // 1e-5 only: Python ran the entry's questions as one padded batch, whose logits are not the ones of the rows run
            // apart (t02 `prio`: 4.3e-6 between the reference's own `probs` and its `system_one`).
            let api = &r["system_one"];
            assert_eq!(api["usage"], json!({ "input_tokens": used, "output_tokens": 0 }), "{}: usage", r["id"]);
            for (name, want) in api["answers"].as_object().unwrap() {
                let got = &answers[name];
                compare(got, want, &format!("{} {name}", r["id"]), &mut worst_api, &mut failures);
            }
        }
        eprintln!("decide_matches_the_reference: {same_ids}/{n} questions with the reference's ids and markers; worst |Δp| {worst_p:.3e}; worst |Δ| against system_one {worst_api:.3e}");
        for f in &failures {
            eprintln!("  {f}");
        }
        assert_eq!(n, 32);
        assert_eq!(same_ids, n, "ids or markers differ");
        assert!(worst_p <= 1e-6, "probabilities: {worst_p:e}");
        assert!(failures.is_empty() && worst_api <= 1e-5, "system_one: {worst_api:e}");
    }

    /// `got` against Python's `want`: the same keys of `want` (a key `got` has more is ours), strings equal, numbers to 1e-5.
    fn compare(got: &Value, want: &Value, at: &str, worst: &mut f64, failures: &mut Vec<String>) {
        match (got, want) {
            (Value::Object(g), Value::Object(w)) => {
                let gk: Vec<&String> = g.keys().filter(|k| w.contains_key(*k)).collect();
                let wk: Vec<&String> = w.keys().collect();
                if gk != wk {
                    failures.push(format!("{at}: keys {gk:?} vs {wk:?}"));
                }
                for (k, wv) in w {
                    compare(g.get(k).unwrap_or(&Value::Null), wv, &format!("{at}.{k}"), worst, failures);
                }
            }
            (Value::Number(g), Value::Number(w)) => {
                let d = (g.as_f64().unwrap() - w.as_f64().unwrap()).abs();
                *worst = worst.max(d);
                if d > 1e-5 {
                    failures.push(format!("{at}: {g} vs {w}"));
                }
            }
            (g, w) if g == w => {}
            (g, w) => failures.push(format!("{at}: {g} vs {w}")),
        }
    }
}
