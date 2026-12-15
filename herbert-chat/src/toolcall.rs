//! Tool calls the model must write right: the request's tools (names and JSON schemas) turned into a grammar the logits
//! are masked with while a call is open, the call's opening forced when the request requires one, and an answer that
//! starts as a call written in text (`{"tool": …}`, `google_search.search(…)`) caught before it reaches the client.
//!
//! Two layers:
//!
//! - the common one, [`Constraint`]: where the answer is (thinking, its start, text, a call), which tokens each step
//!   allows, [`ToolChoice`] (`auto`, `none`, `required`, a named function), the schemas ([`Shape`]: keys, required keys,
//!   enums, types, numeric bounds), the detection of a call written in text ([`text_call`]);
//! - one [`CallSyntax`] per family: the tokens that open and close a call and the grammar of what lies between, as a
//!   prefix check over its text ([`Check`]). [`GemmaSyntax`]: `<|tool_call>call:NAME{key:value,…}<tool_call|>`, strings
//!   between `<|"|>`; [`QwenSyntax`]: `<tool_call>` then Qwen3.5's XML (`<function=NAME>`, `<parameter=KEY>`) or Qwen3's
//!   JSON (`{"name": …, "arguments": {…}}`), then `</tool_call>`.
//!
//! The mask: the 256 best tokens of the step (all of them when none of those fits) are tried against the grammar, the
//! others set to −∞; the sampler then draws among what is left as it would (temperature, top-k, top-p, min-p), and the
//! greedy token is the best of what is left. The close is allowed only when the call is complete, and is then the only
//! token allowed when nothing else can extend it (herbert-vulkan's `close_control.rs`, here exact).

use serde_json::Value;
use tokenizers::Tokenizer;

/// What the request lets the model do with its tools (OpenAI's `tool_choice`).
#[derive(Clone, Debug, PartialEq)]
pub enum ToolChoice {
    /// The model chooses (the default when the request has tools).
    Auto,
    /// No call: the opening token is never drawn.
    None,
    /// At least one call: the answer (after its thinking) opens one.
    Required,
    /// A call of this function.
    Named(String),
}

impl ToolChoice {
    /// `"auto"`, `"none"`, `"required"` (`"any"` taken for it), `{"type": "function", "function": {"name": …}}`
    /// (`{"name": …}` too); absent or null is `auto`.
    pub fn parse(v: Option<&Value>) -> Result<ToolChoice, String> {
        match v {
            None | Some(Value::Null) => Ok(ToolChoice::Auto),
            Some(Value::String(s)) => match s.as_str() {
                "auto" => Ok(ToolChoice::Auto),
                "none" => Ok(ToolChoice::None),
                "required" | "any" => Ok(ToolChoice::Required),
                other => Err(format!("tool_choice: `{other}` is none of auto, none, required, or {{\"type\": \"function\", \"function\": {{\"name\": …}}}}")),
            },
            Some(o) => o
                .pointer("/function/name")
                .or_else(|| o.get("name"))
                .and_then(Value::as_str)
                .map(|n| ToolChoice::Named(n.to_string()))
                .ok_or_else(|| format!("tool_choice: {o} names no function")),
        }
    }
}

/// What a schema lets a value be.
#[derive(Clone, Debug, PartialEq)]
pub enum Shape {
    Any,
    /// A string, one of the values when there is an `enum`.
    Str(Option<Vec<String>>),
    Int { min: Option<f64>, max: Option<f64> },
    Num { min: Option<f64>, max: Option<f64> },
    Bool,
    Null,
    Arr(Box<Shape>),
    Obj(Obj),
    /// `"type": ["string", "null"]`, `anyOf`, `oneOf`.
    Union(Vec<Shape>),
}

/// An object's keys: those declared, in order, the required ones, and whether others may come (no `properties`, or
/// `additionalProperties` not false).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Obj {
    pub props: Vec<(String, Shape)>,
    pub required: Vec<String>,
    pub open: bool,
}

impl Shape {
    pub fn of(schema: &Value) -> Shape {
        if let Some(alts) = schema.get("anyOf").or_else(|| schema.get("oneOf")).and_then(Value::as_array) {
            return Shape::Union(alts.iter().map(Shape::of).collect());
        }
        if let Some(e) = schema.get("enum").and_then(Value::as_array) {
            if e.iter().all(Value::is_string) {
                return Shape::Str(Some(e.iter().filter_map(|v| v.as_str().map(str::to_string)).collect()));
            }
            return Shape::Any;
        }
        let ty = |t: &str| -> Shape {
            let (min, max) = (schema["minimum"].as_f64(), schema["maximum"].as_f64());
            match t {
                "string" => Shape::Str(None),
                "integer" => Shape::Int { min, max },
                "number" => Shape::Num { min, max },
                "boolean" => Shape::Bool,
                "null" => Shape::Null,
                "array" => Shape::Arr(Box::new(schema.get("items").map_or(Shape::Any, Shape::of))),
                "object" => Shape::Obj(Obj::of(schema)),
                _ => Shape::Any,
            }
        };
        match &schema["type"] {
            Value::String(t) => ty(t),
            Value::Array(ts) => Shape::Union(ts.iter().filter_map(Value::as_str).map(ty).collect()),
            _ if schema.get("properties").is_some() => Shape::Obj(Obj::of(schema)),
            _ => Shape::Any,
        }
    }

    fn is_str(&self) -> bool {
        matches!(self, Shape::Str(_)) || matches!(self, Shape::Union(a) if a.iter().any(|s| matches!(s, Shape::Str(_))))
    }
}

impl Obj {
    pub fn of(schema: &Value) -> Obj {
        let props: Vec<(String, Shape)> = schema["properties"].as_object().map(|m| m.iter().map(|(k, v)| (k.clone(), Shape::of(v))).collect()).unwrap_or_default();
        let required = schema["required"].as_array().map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect()).unwrap_or_default();
        // OpenAI's tools often leave `additionalProperties` out: the declared keys only. A schema that declares none
        // (`"properties": {}`, a tool without arguments) takes none; one that says nothing of its keys takes any.
        let open = match schema.get("additionalProperties") {
            None => schema.get("properties").is_none(),
            Some(v) => !matches!(v, Value::Bool(false)),
        };
        Obj { props, required, open }
    }

    fn shape(&self, key: &str) -> Option<&Shape> {
        self.props.iter().find(|(k, _)| k == key).map(|(_, s)| s)
    }
}

/// A tool of the request.
#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    pub name: String,
    pub args: Obj,
}

/// The request's `tools` (`[{"type": "function", "function": {"name", "parameters"}}]`, the bare function taken as well).
pub fn tools_of(tools: Option<&Value>) -> Vec<Tool> {
    let Some(list) = tools.and_then(Value::as_array) else { return Vec::new() };
    list.iter()
        .map(|t| t.get("function").unwrap_or(t))
        .filter_map(|f| Some(Tool { name: f["name"].as_str()?.to_string(), args: f.get("parameters").map(Obj::of).unwrap_or(Obj { open: true, ..Obj::default() }) }))
        .collect()
}

/// Whether a text is the beginning of a call the grammar accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Check {
    /// Nothing that follows makes it a call.
    Bad,
    /// A beginning: the call is not finished.
    Partial,
    /// A whole call: the close may come (and more may still extend it, such as a final newline).
    Complete,
}

/// A family's call: its tokens and its grammar.
pub trait CallSyntax: Send + Sync {
    /// The token that opens a call.
    fn open(&self) -> u32;
    /// The token that closes it.
    fn close(&self) -> u32;
    /// The tokens that open and close the thinking block, when the family has one.
    fn think(&self) -> Option<(u32, u32)>;
    /// The special tokens a call may hold (Gemma's `<|"|>`); the others never come inside one.
    fn inner_specials(&self) -> &[u32] {
        &[]
    }
    /// `body`, the text between the opening token and here, against the grammar of a call of one of `tools`.
    fn check(&self, body: &str, tools: &[&Tool]) -> Check;
    /// Whether the answer that follows `prompt` starts inside the thinking block (a template that opens it itself).
    fn starts_thinking(&self, prompt: &[u32]) -> bool {
        let Some((open, close)) = self.think() else { return false };
        let tail = &prompt[prompt.len().saturating_sub(16)..];
        matches!(tail.iter().rposition(|&t| t == open), Some(o) if !tail[o..].contains(&close))
    }
}

// ———————————————————————————————————————— the prefix parser ————————————————————————————————————————

/// Why the parse stopped: the text ran out (a beginning, maybe), or it can no longer be a call.
#[derive(Debug, PartialEq)]
enum Stop {
    Eof,
    Bad,
}

type R<T = ()> = Result<T, Stop>;

/// How values are written: Gemma's (strings between `<|"|>`, bare keys, no spaces) or JSON's.
#[derive(Clone, Copy, PartialEq)]
enum Lang {
    Gemma,
    Json,
}

const GEMMA_QUOTE: &str = "<|\"|>";

struct Cur<'a> {
    s: &'a str,
    at: usize,
}

impl<'a> Cur<'a> {
    fn rest(&self) -> &'a str {
        &self.s[self.at..]
    }

    fn eof(&self) -> bool {
        self.at >= self.s.len()
    }

    /// `t` next: past it, the end of the text inside it, or anything else.
    fn lit(&mut self, t: &str) -> R {
        let r = self.rest();
        if r.starts_with(t) {
            self.at += t.len();
            Ok(())
        } else if t.starts_with(r) {
            self.at = self.s.len();
            Err(Stop::Eof)
        } else {
            Err(Stop::Bad)
        }
    }

    /// Which of `options` comes next.
    fn choice(&mut self, options: &[&str]) -> R<usize> {
        let r = self.rest();
        if let Some(i) = options.iter().position(|o| r.starts_with(o)) {
            self.at += options[i].len();
            return Ok(i);
        }
        if options.iter().any(|o| o.starts_with(r)) {
            self.at = self.s.len();
            return Err(Stop::Eof);
        }
        Err(Stop::Bad)
    }

    /// JSON's whitespace, 32 characters at most between two of its tokens (a pretty-printed object's indentation), so that
    /// the mask does not let a value run on in blanks.
    fn ws(&mut self, lang: Lang) {
        if lang == Lang::Json {
            self.ws_upto(32, &[' ', '\n', '\r', '\t']);
        }
    }

    /// At most `n` of the characters `blanks` (the newlines between the tags of Qwen's XML): more is no call, so that the
    /// mask does not let a call run on in blank lines.
    fn ws_upto(&mut self, n: usize, blanks: &[char]) {
        let r = self.rest();
        self.at += r.chars().take(n).take_while(|c| blanks.contains(c)).map(char::len_utf8).sum::<usize>();
    }

    /// A string's text up to its closing quote, the cursor past it; at the end of the text, what there is of it.
    fn string(&mut self, lang: Lang) -> R<(String, bool)> {
        match lang {
            Lang::Gemma => {
                self.lit(GEMMA_QUOTE)?;
                let r = self.rest();
                match r.find(GEMMA_QUOTE) {
                    Some(i) => {
                        self.at += i + GEMMA_QUOTE.len();
                        Ok((r[..i].to_string(), true))
                    }
                    None => {
                        self.at = self.s.len();
                        // A quote cut in the middle is not part of the text.
                        let cut = (1..GEMMA_QUOTE.len()).rev().find(|&n| r.ends_with(&GEMMA_QUOTE[..n])).unwrap_or(0);
                        Ok((r[..r.len() - cut].to_string(), false))
                    }
                }
            }
            Lang::Json => {
                self.lit("\"")?;
                let mut out = String::new();
                let mut chars = self.rest().char_indices();
                while let Some((i, c)) = chars.next() {
                    match c {
                        '"' => {
                            self.at += i + 1;
                            return Ok((out, true));
                        }
                        // JSON's escapes only, as the parser of the answer reads them.
                        '\\' => match chars.next() {
                            Some((_, 'u')) => {
                                let hex: String = chars.by_ref().take(4).map(|(_, h)| h).collect();
                                if !hex.chars().all(|h| h.is_ascii_hexdigit()) {
                                    return Err(Stop::Bad);
                                }
                                if hex.len() < 4 {
                                    break;
                                }
                                out.push(u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32).unwrap_or('\u{fffd}'));
                            }
                            Some((_, e)) => out.push(match e {
                                'n' => '\n',
                                't' => '\t',
                                'r' => '\r',
                                'b' => '\u{8}',
                                'f' => '\u{c}',
                                '"' | '\\' | '/' => e,
                                _ => return Err(Stop::Bad),
                            }),
                            None => break,
                        },
                        c if (c as u32) < 0x20 => return Err(Stop::Bad),
                        c => out.push(c),
                    }
                }
                self.at = self.s.len();
                Ok((out, false))
            }
        }
    }

    fn value(&mut self, shape: &Shape, lang: Lang) -> R {
        if self.eof() {
            return Err(Stop::Eof);
        }
        match shape {
            Shape::Union(alts) => {
                let mut eof = false;
                for a in alts {
                    let mut c = Cur { s: self.s, at: self.at };
                    match c.value(a, lang) {
                        Ok(()) => {
                            self.at = c.at;
                            return Ok(());
                        }
                        Err(Stop::Eof) => eof = true,
                        Err(Stop::Bad) => {}
                    }
                }
                Err(if eof { Stop::Eof } else { Stop::Bad })
            }
            Shape::Any => {
                let r = self.rest();
                let quote = if lang == Lang::Gemma { GEMMA_QUOTE } else { "\"" };
                if r.starts_with(quote) || quote.starts_with(r) {
                    self.value(&Shape::Str(None), lang)
                } else if r.starts_with('{') {
                    self.value(&Shape::Obj(Obj { open: true, ..Obj::default() }), lang)
                } else if r.starts_with('[') {
                    self.value(&Shape::Arr(Box::new(Shape::Any)), lang)
                } else if r.starts_with(['t', 'f']) {
                    self.value(&Shape::Bool, lang)
                } else if r.starts_with('n') {
                    self.value(&Shape::Null, lang)
                } else {
                    self.value(&Shape::Num { min: None, max: None }, lang)
                }
            }
            Shape::Str(choices) => {
                let (text, closed) = self.string(lang)?;
                if let Some(choices) = choices {
                    let fits = if closed { choices.iter().any(|c| *c == text) } else { choices.iter().any(|c| c.starts_with(&text)) };
                    if !fits {
                        return Err(Stop::Bad);
                    }
                }
                if closed {
                    Ok(())
                } else {
                    Err(Stop::Eof)
                }
            }
            Shape::Bool => {
                let i = self.choice(&["true", "false"])?;
                let _ = i;
                Ok(())
            }
            Shape::Null => self.lit("null"),
            Shape::Int { min, max } | Shape::Num { min, max } => {
                let int = matches!(shape, Shape::Int { .. });
                let r = self.rest();
                let n = r.find(|c: char| !(c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E'))).unwrap_or(r.len());
                let word = &r[..n];
                self.at += n;
                let (begins, whole) = json_number(word, int);
                if self.eof() {
                    return if begins && reachable(word, int, *min, *max) { Err(Stop::Eof) } else { Err(Stop::Bad) };
                }
                let v = if !whole { None } else if int { word.parse::<i64>().ok().map(|v| v as f64) } else { word.parse::<f64>().ok() };
                match v {
                    Some(v) if v.is_finite() && reachable(word, int, None, None) && min.is_none_or(|m| v >= m) && max.is_none_or(|m| v <= m) => Ok(()),
                    _ => Err(Stop::Bad),
                }
            }
            Shape::Arr(item) => {
                self.lit("[")?;
                self.ws(lang);
                if self.rest().starts_with(']') {
                    self.at += 1;
                    return Ok(());
                }
                loop {
                    self.value(item, lang)?;
                    self.ws(lang);
                    match self.choice(&[",", "]"])? {
                        0 => self.ws(lang),
                        _ => return Ok(()),
                    }
                }
            }
            Shape::Obj(obj) => self.object(obj, lang),
        }
    }

    /// `{key:value,…}` (Gemma) or `{"key": value, …}` (JSON): declared keys once each, the required ones before `}`.
    fn object(&mut self, obj: &Obj, lang: Lang) -> R {
        self.lit("{")?;
        let mut seen: Vec<String> = Vec::new();
        let done = |seen: &Vec<String>| obj.required.iter().all(|k| seen.contains(k));
        let more = |seen: &Vec<String>| obj.open || obj.props.iter().any(|(k, _)| !seen.contains(k));
        self.ws(lang);
        if self.eof() {
            return Err(Stop::Eof);
        }
        if self.rest().starts_with('}') {
            self.at += 1;
            return if done(&seen) { Ok(()) } else { Err(Stop::Bad) };
        }
        loop {
            let key = self.key(obj, &seen, lang)?;
            self.ws(lang);
            self.lit(":")?;
            self.ws(lang);
            let shape = obj.shape(&key).cloned().unwrap_or(Shape::Any);
            self.value(&shape, lang)?;
            seen.push(key);
            self.ws(lang);
            if self.eof() {
                return Err(Stop::Eof);
            }
            let r = self.rest();
            if r.starts_with('}') {
                self.at += 1;
                return if done(&seen) { Ok(()) } else { Err(Stop::Bad) };
            }
            if r.starts_with(',') && more(&seen) {
                self.at += 1;
                self.ws(lang);
                continue;
            }
            return Err(Stop::Bad);
        }
    }

    /// A key not seen yet: a declared one, or any when the object is open.
    fn key(&mut self, obj: &Obj, seen: &[String], lang: Lang) -> R<String> {
        let (text, closed) = match lang {
            Lang::Json => self.string(lang)?,
            Lang::Gemma => {
                let r = self.rest();
                match r.find(':') {
                    Some(i) => {
                        self.at += i;
                        (r[..i].to_string(), true)
                    }
                    None => {
                        self.at = self.s.len();
                        (r.to_string(), false)
                    }
                }
            }
        };
        let word_ok = lang == Lang::Json || text.chars().all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | '$'));
        let fresh = |k: &str| !seen.iter().any(|s| s == k);
        let ok = word_ok
            && if closed {
                !text.is_empty() && fresh(&text) && (obj.open || obj.shape(&text).is_some())
            } else {
                obj.open || obj.props.iter().any(|(k, _)| fresh(k) && k.starts_with(&text))
            };
        match (ok, closed) {
            (false, _) => Err(Stop::Bad),
            (true, false) => Err(Stop::Eof),
            (true, true) => Ok(text),
        }
    }

    /// A tool's name up to `end`: one of `tools`.
    fn name(&mut self, tools: &[&Tool], end: char) -> R<usize> {
        let r = self.rest();
        match r.find(end) {
            Some(i) => {
                self.at += i;
                tools.iter().position(|t| t.name == r[..i]).ok_or(Stop::Bad)
            }
            None => {
                self.at = self.s.len();
                if tools.iter().any(|t| t.name.starts_with(r)) {
                    Err(Stop::Eof)
                } else {
                    Err(Stop::Bad)
                }
            }
        }
    }
}

/// `w` against JSON's number (an integer when `int`): whether it begins one, and whether it is one. JSON's rule, not
/// Rust's: a digit before the point and after it, no leading zero, no `+` in front (`-.5`, `5.`, `007` are not numbers
/// for the parser of the answer).
fn json_number(w: &str, int: bool) -> (bool, bool) {
    let b = w.as_bytes();
    let mut i = usize::from(b.first() == Some(&b'-'));
    let digits = |i: usize| b[i..].iter().take_while(|c| c.is_ascii_digit()).count();
    let n = digits(i);
    if n == 0 {
        return (i == b.len(), false);
    }
    if n > 1 && b[i] == b'0' {
        return (false, false);
    }
    i += n;
    if i == b.len() {
        return (true, true);
    }
    if int {
        return (false, false);
    }
    if b[i] == b'.' {
        i += 1;
        let n = digits(i);
        i += n;
        if i == b.len() {
            return (true, n > 0);
        }
        if n == 0 {
            return (false, false);
        }
    }
    if b[i] == b'e' || b[i] == b'E' {
        i += 1;
        if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
            i += 1;
        }
        let n = digits(i);
        i += n;
        return (i == b.len(), i == b.len() && n > 0);
    }
    (false, false)
}

/// Whether a number that begins with `w` (as [`json_number`] says) can still end in `min..=max`: an integer's digits only
/// grow it (`0` stays 0), so that the mask does not let a bounded integer into a dead end (`0` for a minimum of 1, digits
/// past the maximum); a number of 24 characters is no number, nor an exponent of three digits (`1e400` is no finite
/// number for JSON).
fn reachable(w: &str, int: bool, min: Option<f64>, max: Option<f64>) -> bool {
    if w.len() > 24 {
        return false;
    }
    if let Some(e) = w.find(['e', 'E']) {
        if w[e + 1..].trim_start_matches(['+', '-']).len() > 2 {
            return false;
        }
    }
    let digits = w.strip_prefix('-').unwrap_or(w);
    let neg = digits.len() < w.len();
    let (lo, hi) = (min.unwrap_or(f64::NEG_INFINITY), max.unwrap_or(f64::INFINITY));
    if !int {
        return true;
    }
    if digits.is_empty() {
        // `-`: a negative integer, -1 at most.
        return !neg || lo <= -1.0;
    }
    let v: f64 = digits.parse().unwrap_or(0.0);
    let fits = |a: f64, b: f64| a <= hi && b >= lo;
    if digits == "0" {
        return fits(0.0, 0.0);
    }
    (0..=18usize.saturating_sub(digits.len())).any(|k| {
        let p = 10f64.powi(k as i32);
        let (a, b) = (v * p, (v + 1.0) * p - 1.0);
        if neg { fits(-b, -a) } else { fits(a, b) }
    })
}

fn verdict(r: R, cur: &Cur) -> Check {
    match r {
        Ok(()) if cur.eof() => Check::Complete,
        Ok(()) => Check::Bad,
        Err(Stop::Eof) => Check::Partial,
        Err(Stop::Bad) => Check::Bad,
    }
}

// ———————————————————————————————————————— the families ————————————————————————————————————————

/// Gemma 4: `<|tool_call>call:NAME{key:value,…}<tool_call|>`, the template's `format_argument` with bare keys at every level.
pub struct GemmaSyntax;

impl CallSyntax for GemmaSyntax {
    fn open(&self) -> u32 {
        crate::gemma::TOOL_CALL_OPEN
    }
    fn close(&self) -> u32 {
        crate::gemma::TOOL_CALL_CLOSE
    }
    fn think(&self) -> Option<(u32, u32)> {
        Some((crate::gemma::CHANNEL_OPEN, crate::gemma::CHANNEL_CLOSE))
    }
    fn inner_specials(&self) -> &[u32] {
        &[crate::gemma::STRING_QUOTE]
    }
    fn check(&self, body: &str, tools: &[&Tool]) -> Check {
        let mut c = Cur { s: body, at: 0 };
        let r = (|| -> R {
            c.lit("call:")?;
            let i = c.name(tools, '{')?;
            c.object(&tools[i].args, Lang::Gemma)
        })();
        verdict(r, &c)
    }
}

/// Qwen3.5 and Qwen3.6 (`<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`,
/// a string parameter as written, the others as JSON), Qwen3, Qwen2.5 and SmolLM3 (`<tool_call>\n{"name": NAME,
/// "arguments": {…}}\n</tool_call>`), LFM3 (Qwen3.5's XML): the form the family's template writes, and only it.
pub struct QwenSyntax {
    pub open: u32,
    pub close: u32,
    pub think: Option<(u32, u32)>,
    pub form: QwenForm,
}

/// How a Qwen call is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QwenForm {
    /// `<function=NAME>` and its `<parameter=KEY>`: Qwen3.5, Qwen3.6, LFM3.
    Xml,
    /// `{"name": NAME, "arguments": {…}}`: Qwen3, Qwen2.5, SmolLM3.
    Json,
}

impl CallSyntax for QwenSyntax {
    fn open(&self) -> u32 {
        self.open
    }
    fn close(&self) -> u32 {
        self.close
    }
    fn think(&self) -> Option<(u32, u32)> {
        self.think
    }
    fn check(&self, body: &str, tools: &[&Tool]) -> Check {
        let mut c = Cur { s: body, at: 0 };
        // The template's newline after `<tool_call>`; two at most (newlines only before the XML).
        let r = match self.form {
            QwenForm::Xml => {
                c.ws_upto(2, &['\n']);
                xml_call(&mut c, tools)
            }
            QwenForm::Json => {
                c.ws_upto(2, &[' ', '\n', '\r', '\t']);
                json_call(&mut c, tools)
            }
        };
        verdict(r, &c)
    }
}

fn json_call(c: &mut Cur, tools: &[&Tool]) -> R {
    let j = Lang::Json;
    c.lit("{")?;
    c.ws(j);
    c.lit("\"name\"")?;
    c.ws(j);
    c.lit(":")?;
    c.ws(j);
    c.lit("\"")?;
    let i = c.name(tools, '"')?;
    c.lit("\"")?;
    c.ws(j);
    c.lit(",")?;
    c.ws(j);
    c.lit("\"arguments\"")?;
    c.ws(j);
    c.lit(":")?;
    c.ws(j);
    c.object(&tools[i].args, j)?;
    c.ws(j);
    c.lit("}")?;
    c.ws(j);
    Ok(())
}

fn xml_call(c: &mut Cur, tools: &[&Tool]) -> R {
    // Between two tags, the template's newline; two at most, and only newlines.
    const GAP: usize = 2;
    const NL: &[char] = &['\n'];
    c.lit("<function=")?;
    let i = c.name(tools, '>')?;
    c.lit(">")?;
    let obj = &tools[i].args;
    let mut seen: Vec<String> = Vec::new();
    loop {
        c.ws_upto(GAP, NL);
        // The end of the function only once the required parameters are there: its first characters already, so that the
        // mask never lets the call into a dead end.
        if c.rest().starts_with("</") && !obj.required.iter().all(|k| seen.contains(k)) {
            return Err(Stop::Bad);
        }
        // Nor a parameter once every declared one is there.
        if c.rest().starts_with("<p") && !(obj.open || obj.props.iter().any(|(k, _)| !seen.contains(k))) {
            return Err(Stop::Bad);
        }
        if c.choice(&["<parameter=", "</function>"])? == 1 {
            c.ws_upto(GAP, NL);
            return Ok(());
        }
        let r = c.rest();
        // A key of an open object is a word.
        let word = |k: &str| k.chars().all(|ch| ch.is_alphanumeric() || matches!(ch, '_' | '-' | '.' | '$'));
        let key = match r.find('>') {
            Some(n) => {
                c.at += n + 1;
                r[..n].to_string()
            }
            None => {
                c.at = c.s.len();
                let ok = (obj.open && word(r)) || obj.props.iter().any(|(k, _)| !seen.contains(k) && k.starts_with(r));
                return Err(if ok { Stop::Eof } else { Stop::Bad });
            }
        };
        if key.is_empty() || !word(&key) {
            return Err(Stop::Bad);
        }
        if seen.contains(&key) || !(obj.open || obj.shape(&key).is_some()) {
            return Err(Stop::Bad);
        }
        let shape = obj.shape(&key).cloned().unwrap_or(Shape::Any);
        const END: &str = "</parameter>";
        if shape.is_str() || shape == Shape::Any {
            // As written, up to `</parameter>`, the newlines around it the template's.
            let r = c.rest();
            let (text, closed) = match r.find(END) {
                Some(n) => (&r[..n], true),
                None => (r, false),
            };
            if let Shape::Str(Some(choices)) = &shape {
                // One newline off each side, as `qwen::parse_call` reads it.
                let t = text.strip_prefix('\n').unwrap_or(text);
                let fits = if closed {
                    let v = t.strip_suffix('\n').unwrap_or(t);
                    choices.iter().any(|c| c == v)
                } else {
                    choices.iter().any(|c| c.starts_with(t) || (t.starts_with(c.as_str()) && "\n</parameter>".starts_with(&t[c.len()..])))
                };
                if !fits {
                    return Err(Stop::Bad);
                }
            }
            if !closed {
                c.at = c.s.len();
                return Err(Stop::Eof);
            }
            c.at += text.len() + END.len();
        } else {
            c.ws_upto(GAP, NL);
            c.value(&shape, Lang::Json)?;
            c.ws_upto(GAP, NL);
            c.lit(END)?;
        }
        seen.push(key);
    }
}

// ———————————————————————————————————————— the vocabulary ————————————————————————————————————————

/// Each token's text, decoded alone, special tokens written as they are; whether it is special; whether it is one of the
/// tokenizer's added tokens (Qwen's `<think>`, `<tool_response>`, `<|fim_prefix|>`… are added without being special).
pub struct Vocab {
    pub text: Vec<String>,
    pub special: Vec<bool>,
    pub added: Vec<bool>,
}

impl Vocab {
    pub fn of(tok: &Tokenizer) -> Vocab {
        let n = tok.get_vocab_size(true);
        let mut special = vec![false; n];
        let mut added = vec![false; n];
        for (id, t) in tok.get_added_tokens_decoder() {
            if (id as usize) < n {
                special[id as usize] = t.special;
                added[id as usize] = true;
            }
        }
        let text = (0..n as u32).map(|id| tok.decode(&[id], false).unwrap_or_default()).collect();
        Vocab { text, special, added }
    }
}

// ———————————————————————————————————————— a call written in text ————————————————————————————————————————

/// What the start of an answer says about a call written in text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Look {
    /// Not yet known: the answer is held back.
    Maybe,
    /// Text.
    No,
    /// A call written in text: `{"tool": …`, `{"name": …`, `name.method(`, `tool_name(`, `<tool_call>` in letters.
    Yes,
}

/// The keys of a call written as a JSON object.
const CALL_KEYS: [&str; 8] = ["tool", "name", "function", "tool_name", "action", "tool_call", "api", "call"];

/// Whether `content`, the start of an answer, is a call written in text (`names`, the request's tools).
pub fn text_call(content: &str, names: &[&str]) -> Look {
    let mut t = content.trim_start();
    if let Some(fenced) = t.strip_prefix("```") {
        match fenced.find('\n') {
            Some(n) => t = fenced[n + 1..].trim_start(),
            None => return if fenced.len() < 24 { Look::Maybe } else { Look::No },
        }
    }
    if t.is_empty() {
        return Look::Maybe;
    }
    for tag in ["<tool_call>", "<function=", "<|tool_call>"] {
        if t.starts_with(tag) {
            return Look::Yes;
        }
        if tag.starts_with(t) {
            return Look::Maybe;
        }
    }
    if let Some(obj) = t.strip_prefix('{') {
        let o = obj.trim_start();
        if o.is_empty() {
            return Look::Maybe;
        }
        let Some(k) = o.strip_prefix('"') else { return Look::No };
        return match k.find('"') {
            Some(n) => {
                if CALL_KEYS.contains(&&k[..n]) {
                    Look::Yes
                } else {
                    Look::No
                }
            }
            None if k.len() < 16 && CALL_KEYS.iter().any(|c| c.starts_with(k)) => Look::Maybe,
            None => Look::No,
        };
    }
    let first = t.chars().next().unwrap_or(' ');
    if first.is_alphabetic() || first == '_' {
        let n = t.find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.')).unwrap_or(t.len());
        let ident = &t[..n];
        if n == t.len() {
            return if n < 40 { Look::Maybe } else { Look::No };
        }
        let callish = ident.contains('.') || ident.contains('_') || names.contains(&ident);
        return if t[n..].starts_with('(') && callish && ident.len() >= 3 { Look::Yes } else { Look::No };
    }
    Look::No
}

/// The start of an answer the model writes as a thinking block in letters (`<think>`) when it has none, or when it is
/// off: a block it seldom closes with an answer (an agent client, 2026-11-14). Refused from `<thi` or `<tho` on: a `<` alone, or
/// `<th`, may begin an answer in markup (`<svg`, `<th>`).
fn fake_think(content: &str) -> bool {
    let t = content.trim_start();
    THINK_IN_LETTERS.iter().any(|m| (t.len() >= 4 && m.starts_with(t)) || t.starts_with(m))
}

const THINK_IN_LETTERS: [&str; 2] = ["<think>", "<thought>"];

/// Whether the start of an answer may still turn into a thinking block in letters: it stays at the start (masked).
fn may_be_fake_think(content: &str) -> bool {
    let t = content.trim_start();
    THINK_IN_LETTERS.iter().any(|m| m.starts_with(t))
}

// ———————————————————————————————————————— the common layer ————————————————————————————————————————

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// In the thinking block.
    Thinking,
    /// The start of the answer, or after a call: only whitespace so far.
    Lead,
    /// Text.
    Text,
    /// Inside a call.
    Call,
}

/// A request's constraint over its answer, token by token: [`Constraint::mask`] before each draw, [`Constraint::push`]
/// after it.
pub struct Constraint<'a> {
    syn: &'a dyn CallSyntax,
    vocab: &'a Vocab,
    tools: Vec<Tool>,
    choice: ToolChoice,
    /// Whether the request lets the model think: a required call may wait for the thinking block.
    may_think: bool,
    pub phase: Phase,
    thought: bool,
    /// The call's text so far.
    body: String,
    /// The answer's text since its start (or the last call), the first characters only.
    pub content: String,
    pub calls: usize,
}

/// A logit no draw takes.
fn neg() -> u16 {
    crate::half16::from_f32(f32::NEG_INFINITY)
}

/// How many of the best tokens are tried before the whole vocabulary is.
const TRIED: usize = 256;

impl<'a> Constraint<'a> {
    pub fn new(syn: &'a dyn CallSyntax, vocab: &'a Vocab, tools: Vec<Tool>, choice: ToolChoice, may_think: bool, prompt: &[u32]) -> Constraint<'a> {
        let thinking = syn.starts_thinking(prompt);
        Constraint { syn, vocab, tools, choice, may_think, phase: if thinking { Phase::Thinking } else { Phase::Lead }, thought: thinking, body: String::new(), content: String::new(), calls: 0 }
    }

    /// The tools the next call may name.
    fn allowed(&self) -> Vec<&Tool> {
        match &self.choice {
            ToolChoice::Named(n) => self.tools.iter().filter(|t| &t.name == n).collect(),
            _ => self.tools.iter().collect(),
        }
    }

    pub fn names(&self) -> Vec<&str> {
        self.tools.iter().map(|t| t.name.as_str()).collect()
    }

    fn must_call(&self) -> bool {
        self.calls == 0 && matches!(self.choice, ToolChoice::Required | ToolChoice::Named(_))
    }

    /// Whether this step is masked at all; when it is not, the logits go to the sampler untouched.
    pub fn active(&self) -> bool {
        match self.phase {
            Phase::Call => true,
            // Whatever the choice (`none`, or a request without tools): the start of the answer is never a thinking block
            // the request did not allow, nor one written in letters.
            Phase::Lead => true,
            // `none` in the text: the opening token is taken out only when it is drawn ([`Constraint::redraw`]).
            Phase::Thinking | Phase::Text => false,
        }
    }

    /// Whether `id` may come now.
    pub fn allows(&self, id: u32) -> bool {
        let s = self.syn;
        let text = self.vocab.text.get(id as usize).map(String::as_str).unwrap_or("");
        // Inside a call, an added token is a marker (a thinking block, a tool response), never text: special or not.
        let marker = self.vocab.special.get(id as usize).copied().unwrap_or(false) || self.vocab.added.get(id as usize).copied().unwrap_or(false);
        if id == s.open() {
            return self.choice != ToolChoice::None && self.phase != Phase::Call && !self.allowed().is_empty();
        }
        match self.phase {
            Phase::Call => {
                if id == s.close() {
                    return self.syn.check(&self.body, &self.allowed()) == Check::Complete;
                }
                if (marker && !s.inner_specials().contains(&id)) || text.is_empty() {
                    return false;
                }
                let mut b = String::with_capacity(self.body.len() + text.len());
                b.push_str(&self.body);
                b.push_str(text);
                self.syn.check(&b, &self.allowed()) != Check::Bad
            }
            Phase::Lead if self.must_call() => {
                let thinks = matches!(s.think(), Some((open, _)) if open == id);
                thinks && self.may_think && !self.thought
            }
            Phase::Lead => {
                // The thinking block's own token when thinking is off (Qwen3.6's `<think>` after a tool response).
                if matches!(s.think(), Some((open, _)) if open == id) {
                    return self.may_think && !self.thought;
                }
                let mut c = self.content.clone();
                c.push_str(text);
                !fake_think(&c)
            }
            _ => true,
        }
    }

    /// The logits with what may not come at −∞, and their best token; `None` when the step is not constrained.
    pub fn mask(&self, logits: &[u16]) -> Option<(u32, Vec<u16>)> {
        if !self.active() {
            return None;
        }
        let f = |i: usize| crate::half16::to_f32(logits[i]);
        let mut order: Vec<usize> = (0..logits.len()).collect();
        let k = TRIED.min(order.len());
        order.select_nth_unstable_by(k - 1, |&a, &b| f(b).total_cmp(&f(a)));
        order.truncate(k);
        order.sort_unstable_by(|&a, &b| f(b).total_cmp(&f(a)));
        let mut out = vec![neg(); logits.len()];
        let mut best: Option<usize> = None;
        for &i in &order {
            if self.allows(i as u32) {
                out[i] = logits[i];
                best.get_or_insert(i);
            }
        }
        if best.is_none() {
            for i in 0..logits.len() {
                if self.allows(i as u32) {
                    out[i] = logits[i];
                    if best.is_none_or(|b| f(i) > f(b)) {
                        best = Some(i);
                    }
                }
            }
        }
        // Nothing fits (a grammar no token can extend): the step as the model wants it.
        let best = best?;
        Some((best as u32, out))
    }

    /// Whether a token drawn without the mask must be drawn again with it (`none`'s opening token).
    pub fn redraw(&self, id: u32) -> bool {
        id == self.syn.open() && !self.allows(id)
    }

    /// The logits with what may not come at −∞ whatever the step: [`Constraint::mask`] forced.
    pub fn mask_always(&self, logits: &[u16]) -> Option<(u32, Vec<u16>)> {
        let mut out = logits.to_vec();
        let mut best: Option<usize> = None;
        for i in 0..out.len() {
            if self.allows(i as u32) {
                if best.is_none_or(|b| crate::half16::to_f32(out[i]) > crate::half16::to_f32(out[b])) {
                    best = Some(i);
                }
            } else {
                out[i] = neg();
            }
        }
        Some((best? as u32, out))
    }

    /// Whether `logits[id]` was taken out by a mask.
    pub fn masked_out(masked: &[u16], id: u32) -> bool {
        masked.get(id as usize).is_none_or(|&v| v == neg())
    }

    /// The token drawn.
    pub fn push(&mut self, id: u32) {
        let s = self.syn;
        let text = self.vocab.text.get(id as usize).map(String::as_str).unwrap_or("");
        if id == s.open() && self.phase != Phase::Call {
            self.phase = Phase::Call;
            self.body.clear();
            return;
        }
        match (self.phase, s.think()) {
            (Phase::Call, _) if id == s.close() => {
                self.phase = Phase::Lead;
                self.calls += 1;
                self.content.clear();
            }
            (Phase::Call, _) => self.body.push_str(text),
            (Phase::Thinking, Some((_, close))) if id == close => {
                self.phase = Phase::Lead;
                self.content.clear();
            }
            (Phase::Thinking, _) => {}
            (_, Some((open, _))) if id == open => {
                self.phase = Phase::Thinking;
                self.thought = true;
            }
            _ => {
                if self.content.len() < 256 {
                    self.content.push_str(text);
                }
                if self.phase == Phase::Lead && !self.content.trim().is_empty() && !may_be_fake_think(&self.content) {
                    self.phase = Phase::Text;
                }
            }
        }
    }

    /// The constraint as it would be with the opening token drawn in place of the text since the start of the answer.
    pub fn switch_to_call(&mut self) {
        self.content.clear();
        self.phase = Phase::Call;
        self.body.clear();
    }

    /// Whether the text since the start of the answer is a call written in text.
    pub fn look(&self) -> Look {
        if self.choice == ToolChoice::None || self.calls > 0 || self.tools.is_empty() {
            return Look::No;
        }
        match self.phase {
            Phase::Text | Phase::Lead => text_call(&self.content, &self.names()),
            _ => Look::No,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn web() -> Value {
        json!([
            {"type": "function", "function": {"name": "get_datetime", "parameters": {"type": "object", "properties": {}}}},
            {"type": "function", "function": {"name": "web_search", "parameters": {"type": "object", "properties": {
                "query": {"type": "string"}, "max_results": {"type": "integer", "minimum": 1, "maximum": 10},
                "source_type": {"type": "string", "enum": ["news", "web"]}, "after": {"type": ["string", "null"]},
                "force_refresh": {"type": "boolean"}}, "required": ["query"]}}},
            {"type": "function", "function": {"name": "web_fetch", "parameters": {"type": "object", "properties": {"url": {"type": "string"}, "limit": {"type": "number"}}, "required": ["url"]}}}
        ])
    }

    /// Every prefix of `s` partial, `s` whole complete.
    fn walks(syn: &dyn CallSyntax, tools: &[&Tool], s: &str) {
        for (i, _) in s.char_indices() {
            assert_eq!(syn.check(&s[..i], tools), Check::Partial, "prefix {:?} of {s:?}", &s[..i]);
        }
        assert_eq!(syn.check(s, tools), Check::Complete, "{s:?}");
    }

    #[test]
    fn tool_choice_as_openai_writes_it() {
        assert_eq!(ToolChoice::parse(None), Ok(ToolChoice::Auto));
        assert_eq!(ToolChoice::parse(Some(&json!("required"))), Ok(ToolChoice::Required));
        assert_eq!(ToolChoice::parse(Some(&json!("none"))), Ok(ToolChoice::None));
        assert_eq!(ToolChoice::parse(Some(&json!({"type": "function", "function": {"name": "web_search"}}))), Ok(ToolChoice::Named("web_search".into())));
        assert!(ToolChoice::parse(Some(&json!("always"))).is_err());
    }

    #[test]
    fn gemma_calls() {
        let tools = tools_of(Some(&web()));
        let all: Vec<&Tool> = tools.iter().collect();
        let g = GemmaSyntax;
        walks(&g, &all, "call:get_datetime{}");
        walks(&g, &all, "call:web_search{query:<|\"|>capitale de la France<|\"|>}");
        walks(&g, &all, "call:web_search{max_results:3,query:<|\"|>x, y}<|\"|>,source_type:<|\"|>news<|\"|>,after:null,force_refresh:false}");
        walks(&g, &all, "call:web_fetch{limit:2.5e3,url:<|\"|>https://a.b/c<|\"|>}");
        for bad in [
            "call:google_search{",
            "call:web_search{}",
            "call:web_search{query:<|\"|>a<|\"|>,query:",
            "call:web_search{qeury",
            "call:web_search{max_results:11,",
            "call:web_search{max_results:2.5,",
            "call:web_search{source_type:<|\"|>blog",
            "call:web_search{query:<|\"|>a<|\"|>} ",
            "call:web_search{query:<|\"|>a<|\"|>}}",
            "{\"tool\"",
            "call:web_search{ query",
        ] {
            assert_eq!(g.check(bad, &all), Check::Bad, "{bad:?}");
        }
        // A named function: the others no longer fit.
        let only: Vec<&Tool> = tools.iter().filter(|t| t.name == "web_fetch").collect();
        assert_eq!(g.check("call:web_s", &only), Check::Bad);
        assert_eq!(g.check("call:web_f", &only), Check::Partial);
    }

    #[test]
    fn qwen_calls_in_xml_and_json() {
        let tools = tools_of(Some(&web()));
        let all: Vec<&Tool> = tools.iter().collect();
        let q = QwenSyntax { open: 1, close: 2, think: Some((3, 4)), form: QwenForm::Xml };
        let qj = QwenSyntax { form: QwenForm::Json, ..q };
        walks(&q, &all, "\n<function=web_search>\n<parameter=query>\ncapitale de l'Italie\n</parameter>\n<parameter=max_results>\n3\n</parameter>\n</function>");
        walks(&q, &all, "\n<function=get_datetime>\n</function>");
        walks(&qj, &all, "\n{\"name\": \"web_search\", \"arguments\": {\"query\": \"a \\\"b\\\"\", \"max_results\": 2}}");
        // Each form its own: Qwen3.6's XML takes no JSON, Qwen3's JSON no XML.
        assert_eq!(q.check("\n{", &all), Check::Bad);
        assert_eq!(qj.check("\n<function=", &all), Check::Bad);
        assert_eq!(q.check("\n<function=web_search>\n<parameter=query>\nx\n</parameter>\n</function>\n", &all), Check::Complete);
        // An enum value with the template's newline on each side, as the parser reads it.
        walks(&q, &all, "\n<function=web_search>\n<parameter=query>\nx\n</parameter>\n<parameter=source_type>\nnews\n</parameter>\n</function>");
        // The end of the function before a required parameter: no call, from its first characters.
        assert_eq!(q.check("\n<function=web_search>\n</", &all), Check::Bad);
        assert_eq!(q.check("\n<function=web_search>\n<", &all), Check::Partial);
        // JSON's numbers, as the parser reads them.
        for bad in ["-.5", "5.e3", "007", "+1", "1.5e", "--1"] {
            assert_eq!(q.check(&format!("\n<function=web_fetch>\n<parameter=url>\nx\n</parameter>\n<parameter=limit>\n{bad}\n</parameter>"), &all), Check::Bad, "{bad}");
        }
        for good in ["-0.5", "5e3", "0", "1.5E-3", "12"] {
            assert_eq!(q.check(&format!("\n<function=web_fetch>\n<parameter=url>\nx\n</parameter>\n<parameter=limit>\n{good}\n</parameter>\n</function>"), &all), Check::Complete, "{good}");
        }
        assert_eq!(json_number("-", false), (true, false));
        // A tool without arguments takes none; a schema that says nothing of its keys takes words.
        assert_eq!(q.check("\n<function=get_datetime>\n<parameter=", &all), Check::Bad);
        let any = tools_of(Some(&json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}])));
        let any: Vec<&Tool> = any.iter().collect();
        assert_eq!(q.check("\n<function=f>\n<parameter=x_1>\n2\n</parameter>\n</function>", &any), Check::Complete);
        assert_eq!(q.check("\n<function=f>\n<parameter=a=b", &any), Check::Bad);
        // JSON's escapes, no control character in a string.
        let tg = |v: &str| q.check(&format!("\n<function=note_add>\n<parameter=tags>\n[{v}"), &[&tools_of(Some(&json!([{"type": "function", "function": {"name": "note_add", "parameters": {"type": "object", "properties": {"tags": {"type": "array", "items": {"type": "string"}}}}}}])))[0]]);
        assert_eq!((tg("\"a\\惶"), tg("\"a\tb"), tg("\"a\\u12"), tg("\"a\\u12g"), tg("\"a\\n\\\"\\/\\u00e9\"")), (Check::Bad, Check::Bad, Check::Partial, Check::Bad, Check::Partial));
        // A bounded integer (1 to 10) never left in a dead end.
        let mr = |v: &str| q.check(&format!("\n<function=web_search>\n<parameter=max_results>\n{v}"), &all);
        assert_eq!((mr("0"), mr("1"), mr("10"), mr("11"), mr("-"), mr("-1")), (Check::Bad, Check::Partial, Check::Partial, Check::Bad, Check::Bad, Check::Bad));
        assert!(reachable("-", true, Some(-5.0), None) && reachable("-", true, None, Some(3.0)));
        assert!(!reachable("1e400", false, None, None) && reachable("1e-40", false, None, None));
        assert!(!reachable("1234567890123456789012345", false, None, None) && reachable("12", true, Some(100.0), Some(200.0)) && !reachable("3", true, Some(4.0), Some(9.0)));
        assert_eq!(json_number("1.", false), (true, false));
        assert_eq!(json_number("1e-", false), (true, false));
        assert_eq!(q.check("\n<function=web_fetch>\n<parameter=url>\nx\n</parameter>\n<parameter=limit>\n2\n</parameter>\n<p", &all), Check::Bad);
        assert_eq!(q.check("\n<function=web_search>\n<parameter=source_type>news</parameter>", &all), Check::Partial);
        for bad in [
            "\n<function=web_search>\n</function>",
            "\n<function=search>",
            "\n<function=web_search>\n<parameter=max_results>\nmany\n</parameter>",
            "\n<function=web_search>\n<parameter=source_type>\nblog",
            // Blank lines between the tags: a call that runs on.
            "\n\n\n<function=web_search>",
            "\n<function=web_search>\n\n\n<parameter=query>",
            "\n<function=web_search>\n<parameter=query>\nx\n</parameter>\n</function>\n\n\n",
            "\n<function=web_search>\n<parameter=source_type>\nnews\n\n</parameter>",
            "\n<function=web_search>\n<parameter=max_results>\n3\n\n\n</parameter>",
            "\n<function=web_search>\r<parameter=query>",
            "\n<function=web_search>\n<parameter=max_results>\n 3",
        ] {
            assert_eq!(q.check(bad, &all), Check::Bad, "{bad:?}");
        }
        for bad in ["\n{\"name\": \"web_search\", \"arguments\": {}}", "\n{\"tool\": \"web_search\"", "\n{\"name\": \"web_search\", \"arguments\": {\"query\": \"a\"}} x"] {
            assert_eq!(qj.check(bad, &all), Check::Bad, "{bad:?}");
        }
    }

    #[test]
    fn calls_written_in_text() {
        let names = ["web_search", "get_datetime"];
        for yes in ["{\"tool\": \"web_search\", \"tool_input\": {", "google_search.search(query=\"x\")", "web_search(query=\"x\")", "```json\n{\"name\": \"web_search\"", " <tool_call>"] {
            assert_eq!(text_call(yes, &names), Look::Yes, "{yes:?}");
        }
        for maybe in ["", "{", "{\"to", "google_search.sea", "Madrid", "```js"] {
            assert_eq!(text_call(maybe, &names), Look::Maybe, "{maybe:?}");
        }
        for no in ["Madrid, ","Le symbole", "{\"web\": true", "f(x) = 2", "391", "**Paris**", "La fonction print("] {
            assert_eq!(text_call(no, &names), Look::No, "{no:?}");
        }
        assert!(!fake_think("<") && !fake_think("<th") && fake_think("<think>The user") && fake_think("\n<thi") && fake_think("<tho") && !fake_think("Paris") && !fake_think("<b>") && !fake_think("<svg"));
        assert!(may_be_fake_think("<") && may_be_fake_think(" <th") && !may_be_fake_think("<s"));
    }

    /// Every call Gemma 4's template writes, tokenized, passes the mask token by token; needs the tokenizer of a Gemma 4
    /// (`HERBERT_GEMMA4_TOKENIZER`, a `tokenizer.json`), skipped without it.
    #[test]
    fn gemma_template_calls_pass_the_mask() {
        let Ok(path) = std::env::var("HERBERT_GEMMA4_TOKENIZER") else {
            eprintln!("HERBERT_GEMMA4_TOKENIZER unset: skipped");
            return;
        };
        let tok = Tokenizer::from_file(&path).unwrap();
        let vocab = Vocab::of(&tok);
        assert!(vocab.special[crate::gemma::STRING_QUOTE as usize] && vocab.text[crate::gemma::STRING_QUOTE as usize] == GEMMA_QUOTE);
        let tools = web();
        let syn = GemmaSyntax;
        let calls = [
            "<|tool_call>call:web_search{max_results:3,query:<|\"|>capitale de l'Italie<|\"|>}<tool_call|>",
            "<|tool_call>call:get_datetime{}<tool_call|>",
            "<|tool_call>call:web_fetch{url:<|\"|>https://fr.wikipedia.org/wiki/Madrid<|\"|>}<tool_call|>",
            "<|tool_call>call:web_search{force_refresh:true,query:<|\"|>Noël \"2026\" {x}<|\"|>,source_type:<|\"|>web<|\"|>}<tool_call|>",
        ];
        for call in calls {
            let ids = tok.encode(call, false).unwrap().get_ids().to_vec();
            for choice in [ToolChoice::Auto, ToolChoice::Required] {
                let mut c = Constraint::new(&syn, &vocab, tools_of(Some(&tools)), choice.clone(), false, &[]);
                for &id in &ids {
                    assert!(!c.active() || c.allows(id), "{call:?}: token {id} {:?} refused ({:?}, body {:?})", vocab.text[id as usize], c.phase, c.body);
                    c.push(id);
                }
                assert_eq!((c.phase, c.calls), (Phase::Lead, 1), "{call:?}");
                // The parser reads what the mask let through.
                let inner = &call["<|tool_call>".len()..call.len() - "<tool_call|>".len()];
                assert!(crate::gemma::parse_call(inner).is_some(), "{inner:?}");
            }
        }
        // After a tool response, thinking off (the model's turn goes on after `<tool_response|>`), with the tools in
        // `auto`, in `none`, or without them (an agent client's last round): no thinking block in letters nor the channel.
        let prompt = tok.encode("<|turn>user\nPréavis ?<turn|>\n<|turn>model\n<|tool_call>call:web_search{query:<|\"|>préavis<|\"|>}<tool_call|><|tool_response>response:web_search{value:<|\"|>trois mois<|\"|>}<tool_response|>", false).unwrap().get_ids().to_vec();
        for (choice, t) in [(ToolChoice::Auto, Some(&tools)), (ToolChoice::None, Some(&tools)), (ToolChoice::None, None)] {
            let c = Constraint::new(&syn, &vocab, tools_of(t), choice.clone(), false, &prompt);
            assert!(c.active(), "{choice:?}");
            let first = |s: &str| tok.encode(s, false).unwrap().get_ids()[0];
            // A thinking block in letters is refused before its end, markup is not.
            let refused = |text: &str| {
                let mut c = Constraint::new(&syn, &vocab, tools_of(t), choice.clone(), false, &prompt);
                tok.encode(text, false).unwrap().get_ids().iter().any(|&id| {
                    let no = c.active() && !c.allows(id);
                    c.push(id);
                    no
                })
            };
            for bad in ["<think>The user", "<thought>", " <think>", "\n<thought>\n"] {
                assert!(refused(bad), "{choice:?}: {bad:?}");
            }
            for good in ["<svg width=\"20\">", "<b>Paris</b>", "<th>a</th>"] {
                assert!(!refused(good), "{choice:?}: {good:?}");
            }
            assert!(!c.allows(crate::gemma::CHANNEL_OPEN), "{choice:?}");
            assert!(c.allows(first("Le préavis")) && c.allows(first("\n")), "{choice:?}");
            assert_eq!(c.allows(crate::gemma::TOOL_CALL_OPEN), choice == ToolChoice::Auto);
        }

        // Required, thinking off: only the opening token at the start.
        let c = Constraint::new(&syn, &vocab, tools_of(Some(&tools)), ToolChoice::Required, false, &[]);
        let logits: Vec<u16> = (0..vocab.text.len()).map(|i| crate::half16::from_f32(if i == 236782 { 10.0 } else { 0.0 })).collect();
        let (best, masked) = c.mask(&logits).unwrap();
        assert_eq!(best, crate::gemma::TOOL_CALL_OPEN);
        assert_eq!(masked.iter().filter(|&&v| v != neg()).count(), 1);
        // Random walks under the mask, the draws uniform among what it allows, end in calls the parser reads.
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for walk in 0..8 {
            let choice = if walk % 2 == 0 { ToolChoice::Required } else { ToolChoice::Named("web_search".into()) };
            let mut c = Constraint::new(&syn, &vocab, tools_of(Some(&tools)), choice, false, &[]);
            let mut out = Vec::new();
            for _ in 0..120 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let logits: Vec<u16> = (0..vocab.text.len()).map(|i| crate::half16::from_f32((((i as u64).wrapping_mul(seed) >> 40) % 1000) as f32 / 100.0)).collect();
                // Shorter walks: the close and the delimiters are pushed up.
                let mut logits = logits;
                for t in [crate::gemma::TOOL_CALL_CLOSE, crate::gemma::STRING_QUOTE] {
                    logits[t as usize] = crate::half16::from_f32(9.0 + (seed % 3) as f32);
                }
                let Some((best, _)) = c.mask(&logits) else { break };
                out.push(best);
                c.push(best);
                if best == crate::gemma::TOOL_CALL_CLOSE {
                    break;
                }
            }
            let text = tok.decode(&out, false).unwrap();
            if c.calls == 1 {
                let inner = &text["<|tool_call>".len()..text.len() - "<tool_call|>".len()];
                let (name, args) = crate::gemma::parse_call(inner).unwrap_or_else(|| panic!("{text:?}"));
                assert!(name == "web_search" || walk % 2 == 0, "{text:?}");
                if name == "web_search" {
                    assert!(args["query"].is_string(), "{text:?}");
                }
            }
        }
    }

    /// A value against its JSON schema: types, enum, minimum and maximum, required keys, no undeclared key.
    fn fits_schema(v: &Value, schema: &Value) -> bool {
        if let Some(e) = schema.get("enum").and_then(Value::as_array) {
            if !e.contains(v) {
                return false;
            }
        }
        let types: Vec<&str> = match &schema["type"] {
            Value::String(t) => vec![t.as_str()],
            Value::Array(a) => a.iter().filter_map(Value::as_str).collect(),
            _ => return true,
        };
        let num = |x: f64| schema["minimum"].as_f64().is_none_or(|m| x >= m) && schema["maximum"].as_f64().is_none_or(|m| x <= m);
        types.iter().any(|t| match *t {
            "string" => v.is_string(),
            "integer" => v.as_i64().is_some_and(|x| num(x as f64)),
            "number" => v.as_f64().is_some_and(num),
            "boolean" => v.is_boolean(),
            "null" => v.is_null(),
            "array" => v.as_array().is_some_and(|a| a.iter().all(|x| fits_schema(x, &schema["items"]))),
            "object" => v.as_object().is_some_and(|o| {
                let props = schema["properties"].as_object();
                o.iter().all(|(k, x)| props.and_then(|p| p.get(k)).is_some_and(|s| fits_schema(x, s)))
                    && schema["required"].as_array().is_none_or(|r| r.iter().all(|k| k.as_str().is_some_and(|k| o.contains_key(k))))
            }),
            _ => false,
        })
    }

    /// Qwen3.6's test tools: the web ones, and one with an array, a boolean and a number.
    fn qwen_tools() -> Value {
        let mut t = web();
        t.as_array_mut().unwrap().push(json!({"type": "function", "function": {"name": "note_add", "parameters": {"type": "object", "properties": {
            "text": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}}, "pinned": {"type": "boolean"}, "weight": {"type": "number"}},
            "required": ["text", "tags"]}}}));
        t
    }

    /// The calls of Qwen3.6's template (`HERBERT_QWEN36_DIR`: the checkpoint's directory, its `tokenizer.json` and
    /// `chat_template.jinja`; skipped without it): rendered by herbert-chat's template, tokenized, they pass the mask token
    /// by token, the answer's parser reads them back as they were; `required` after a thinking block forces the opening;
    /// random walks under the mask end in calls the parser reads and the schema accepts.
    #[test]
    fn qwen36_template_calls_pass_the_mask() {
        use crate::{Dialect, Family, Piece, Template};
        let Ok(dir) = std::env::var("HERBERT_QWEN36_DIR") else {
            eprintln!("HERBERT_QWEN36_DIR unset: skipped");
            return;
        };
        let dir = std::path::Path::new(&dir);
        let tok = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        let vocab = Vocab::of(&tok);
        let family = Family::detect(dir);
        assert_eq!(family, Family::Qwen);
        let dialect = Dialect::new(family, &tok, &[]).unwrap();
        let template = Template::load(dir, family).unwrap();
        let syn = dialect.call_syntax(&template.source).unwrap();
        let syn = syn.as_ref();
        let id = |s: &str| tok.token_to_id(s).unwrap();
        let (open, close, think_open, think_close) = (id("<tool_call>"), id("</tool_call>"), id("<think>"), id("</think>"));
        assert_eq!((syn.open(), syn.close(), syn.think()), (open, close, Some((think_open, think_close))));
        // Added without being special: refused inside a call all the same.
        assert!(vocab.added[think_open as usize] && !vocab.special[think_open as usize]);
        let tools = qwen_tools();
        let ids = |text: &str| tok.encode(text, false).unwrap().get_ids().to_vec();
        let call = |name: &str, args: Value| json!({"id": "c", "type": "function", "function": {"name": name, "arguments": args.to_string()}});
        let cases: Vec<(&str, Vec<Value>)> = vec![
            ("", vec![call("web_search", json!({"query": "capitale de l'Italie", "max_results": 3}))]),
            ("", vec![call("get_datetime", json!({}))]),
            ("", vec![call("web_fetch", json!({"url": "https://fr.wikipedia.org/wiki/Madrid", "limit": 2.5}))]),
            ("", vec![call("web_search", json!({"query": "Noël \"2026\" <b>{x}</b>\nsur deux lignes", "source_type": "news", "force_refresh": true, "after": "2026-01-01"}))]),
            ("", vec![call("note_add", json!({"text": "acheter du pain", "tags": ["courses", "maison"], "pinned": false, "weight": -0.5}))]),
            ("Je cherche.", vec![call("web_search", json!({"query": "capitale de la France"})), call("web_fetch", json!({"url": "https://a.b/c"}))]),
        ];
        for (content, calls) in &cases {
            let user = json!({"role": "user", "content": "Cherche."});
            let msgs = json!([user, {"role": "assistant", "content": content, "tool_calls": calls}]);
            let text = template.render(&msgs, Some(&tools), false, false).unwrap();
            let prompt_text = template.render(&json!([user]), Some(&tools), false, true).unwrap();
            assert!(text.starts_with(&prompt_text), "{text:?}");
            let answer = text[prompt_text.len()..].strip_suffix("<|im_end|>\n").unwrap();
            assert!(answer.contains("<tool_call>\n<function="), "{answer:?}");
            let prompt = ids(&prompt_text);
            let answer_ids = ids(answer);
            let choices: Vec<ToolChoice> = if content.is_empty() && calls.len() == 1 {
                let name = calls[0]["function"]["name"].as_str().unwrap().to_string();
                vec![ToolChoice::Auto, ToolChoice::Required, ToolChoice::Named(name)]
            } else {
                vec![ToolChoice::Auto]
            };
            for choice in choices {
                let mut c = Constraint::new(syn, &vocab, tools_of(Some(&tools)), choice.clone(), false, &prompt);
                for &t in &answer_ids {
                    assert!(!c.active() || c.allows(t), "{answer:?} ({choice:?}): token {t} {:?} refused ({:?}, body {:?})", vocab.text[t as usize], c.phase, c.body);
                    if c.phase == Phase::Call {
                        // No added token inside a call.
                        assert!(!c.allows(think_open) && !c.allows(id("<tool_response>")) && !c.allows(id("<|im_end|>")));
                    }
                    c.push(t);
                }
                assert_eq!((c.phase, c.calls), (Phase::Lead, calls.len()), "{answer:?}");
            }
            // The parser reads back what the template wrote.
            let mut p = dialect.parser(&tok, Some(&tools), &prompt);
            let mut pieces = Vec::new();
            for &t in &answer_ids {
                pieces.extend(p.push(&tok, t));
            }
            pieces.extend(p.finish(&tok));
            let got: Vec<(String, Value)> = pieces.iter().filter_map(|x| match x { Piece::ToolCall { name, arguments } => Some((name.clone(), serde_json::from_str(arguments).unwrap())), _ => None }).collect();
            let want: Vec<(String, Value)> = calls.iter().map(|c| (c["function"]["name"].as_str().unwrap().to_string(), serde_json::from_str(c["function"]["arguments"].as_str().unwrap()).unwrap())).collect();
            assert_eq!(got, want, "{answer:?}");
        }

        // After a tool response, thinking off, with the tools in `auto`, in `none`, or without them (an agent client's last
        // round): neither `<think>` (one token) nor a thinking block in letters at the start of the answer.
        let after_tool = json!([{"role": "user", "content": "Préavis ?"}, {"role": "assistant", "content": "", "tool_calls": [call("web_search", json!({"query": "préavis"}))]}, {"role": "tool", "tool_call_id": "c", "content": "trois mois"}]);
        for (choice, t) in [(ToolChoice::Auto, Some(&tools)), (ToolChoice::None, Some(&tools)), (ToolChoice::None, None)] {
            let text = template.render(&after_tool, t, false, true).unwrap();
            assert!(text.ends_with("</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"), "{text:?}");
            let c = Constraint::new(syn, &vocab, tools_of(t), choice.clone(), false, &ids(&text));
            assert_eq!(c.phase, Phase::Lead);
            assert!(!c.allows(think_open), "{choice:?}");
            let refused = |text: &str| {
                let mut c = Constraint::new(syn, &vocab, tools_of(t), choice.clone(), false, &ids(&template.render(&after_tool, t, false, true).unwrap()));
                ids(text).iter().any(|&id| {
                    let no = c.active() && !c.allows(id);
                    c.push(id);
                    no
                })
            };
            for bad in ["<think>The user", " <thought>", "\n<think>\n"] {
                assert!(refused(bad), "{choice:?}: {bad:?}");
            }
            for good in ["<svg width=\"20\">", "<b>Lisbonne</b>", "<th>a</th>"] {
                assert!(!refused(good), "{choice:?}: {good:?}");
            }
            assert!(c.allows(ids("Le préavis")[0]) && c.allows(ids("\n")[0]), "{choice:?}");
            assert_eq!(c.allows(open), choice == ToolChoice::Auto);
            // The model's favourite start, `<think>` first: the mask leaves the answer.
            let mut logits: Vec<u16> = (0..vocab.text.len()).map(|_| crate::half16::from_f32(0.0)).collect();
            logits[think_open as usize] = crate::half16::from_f32(30.0);
            logits[ids("Le")[0] as usize] = crate::half16::from_f32(10.0);
            assert_eq!(c.mask(&logits).unwrap().0, ids("Le")[0], "{choice:?}");
        }
        // Thinking on: the prompt opens the block, `<think>` is not to come again.
        let text = template.render(&after_tool, Some(&tools), true, true).unwrap();
        assert_eq!(Constraint::new(syn, &vocab, tools_of(Some(&tools)), ToolChoice::Auto, true, &ids(&text)).phase, Phase::Thinking);

        // Required, thinking on: the thinking block first, then only the opening token.
        let prompt = ids(&template.render(&json!([{"role": "user", "content": "Cherche."}]), Some(&tools), true, true).unwrap());
        let flat: Vec<u16> = (0..vocab.text.len()).map(|_| crate::half16::from_f32(0.0)).collect();
        let mut c = Constraint::new(syn, &vocab, tools_of(Some(&tools)), ToolChoice::Required, true, &prompt);
        assert_eq!(c.phase, Phase::Thinking);
        assert!(c.mask(&flat).is_none(), "the thinking block is not masked");
        for t in ids("Il faut chercher sur le web.\n") {
            c.push(t);
        }
        c.push(think_close);
        let (best, masked) = c.mask(&flat).unwrap();
        assert_eq!(best, open);
        assert_eq!(masked.iter().filter(|&&v| v != neg()).count(), 1);
        // Required, thinking off: the opening token at once.
        let prompt = ids(&template.render(&json!([{"role": "user", "content": "Cherche."}]), Some(&tools), false, true).unwrap());
        let c = Constraint::new(syn, &vocab, tools_of(Some(&tools)), ToolChoice::Required, false, &prompt);
        assert_eq!(c.phase, Phase::Lead);
        assert_eq!(c.mask(&flat).unwrap().0, open);

        // Random walks under the mask give calls the parser reads and the schema accepts. A walk draws the best token of
        // random logits under the mask; now and then it plans one of the grammar's delimiters and takes its tokens while
        // the mask allows them, so that strings and calls end.
        let plans: Vec<Vec<u32>> = ["\n</parameter>\n", "</function>\n", "<parameter=", "\n", "\"]", "3"].iter().map(|s| ids(s)).collect();
        let schemas: Vec<(String, Value)> = tools.as_array().unwrap().iter().map(|t| (t["function"]["name"].as_str().unwrap().to_string(), t["function"]["parameters"].clone())).collect();
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut complete = 0;
        let walks = 24;
        for walk in 0..walks {
            let choice = match walk % 3 {
                0 => ToolChoice::Required,
                1 => ToolChoice::Named("web_search".into()),
                _ => ToolChoice::Named("note_add".into()),
            };
            let mut c = Constraint::new(syn, &vocab, tools_of(Some(&tools)), choice, false, &prompt);
            let mut out = Vec::new();
            let mut plan: Vec<u32> = Vec::new();
            for _ in 0..300 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let mut logits: Vec<u16> = (0..vocab.text.len()).map(|i| crate::half16::from_f32((((i as u64).wrapping_mul(seed) >> 40) % 1000) as f32 / 100.0)).collect();
                logits[close as usize] = crate::half16::from_f32(20.0);
                if plan.is_empty() && seed % 6 == 0 {
                    plan = plans[(seed >> 8) as usize % plans.len()].clone();
                    plan.reverse();
                }
                if let Some(&t) = plan.last() {
                    logits[t as usize] = crate::half16::from_f32(15.0);
                }
                let Some((best, _)) = c.mask(&logits) else { panic!("walk {walk}: a dead end after {:?}", tok.decode(&out, false).unwrap()) };
                if plan.last() == Some(&best) {
                    plan.pop();
                } else {
                    plan.clear();
                }
                out.push(best);
                c.push(best);
                if best == close {
                    break;
                }
            }
            let text = tok.decode(&out, false).unwrap();
            if c.calls == 1 {
                complete += 1;
                let inner = text.strip_prefix("<tool_call>").and_then(|t| t.strip_suffix("</tool_call>")).unwrap_or_else(|| panic!("{text:?}"));
                let (name, args) = crate::qwen::parse_call(inner, Some(&tools)).unwrap_or_else(|| panic!("{text:?}"));
                let schema = &schemas.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("{text:?}")).1;
                assert!(fits_schema(&args, schema), "{text:?} → {args}");
                match walk % 3 {
                    1 => assert_eq!(name, "web_search", "{text:?}"),
                    2 => assert_eq!(name, "note_add", "{text:?}"),
                    _ => {}
                }
                eprintln!("walk {walk}: {name} {args}");
            } else {
                eprintln!("walk {walk}: no call in 300 steps: {text:?}");
            }
        }
        assert!(complete * 2 >= walks, "{complete} of {walks} walks ended in a call");
    }
}
