//! A tool call Gemma 4 wrote as text instead of emitting it with its tokens: `search_documents(query="…")` or
//! `search_documents{query:…}` with no `<|tool_call>` around it. The model wants to call the tool, the window would show the
//! call as the answer and the question would be lost (E2B: 4 answers in 20 on the RAG bench with the shipped prompt, 17 in 20
//! with a firm prompt in French; transformers in f32 writes the same: it is the model, not the engine).
//!
//! What is recovered, and nothing else:
//! - the text that ends the turn, from the start of a line (the whole answer, or its last lines after prose);
//! - a tool the request declares, its name at the start of that line (`[` before it allowed, with the matching `]` after);
//! - `NAME(key=value, …)` (Python) or `NAME{key:value, …}` (Gemma's own syntax without its tokens), nothing but blanks after;
//! - arguments that parse and that the tool's schema accepts: known keys only, the required ones present, the declared
//!   types (a bare word is typed by the schema), `enum` respected.
//!
//! A call quoted in a sentence, followed by more text, to an undeclared tool, or with arguments that do not parse or do
//! not fit, stays content, as written.
//!
//! While a line can still turn into such a call, its text is held back from the stream; it is released, unchanged, as
//! soon as it cannot (or at the end, when it is not a call).

use serde_json::{Map, Number, Value};

/// Past this, a held line is released whatever it is.
const MAX_HELD: usize = 4096;

#[derive(Debug, Clone, PartialEq)]
enum Line {
    /// Can still become a call.
    Maybe,
    /// A declared tool's name followed by `(` or `{`: held to the end of the turn.
    Call,
    /// Cannot.
    No,
}

/// The guard on the content stream.
#[derive(Debug, Clone)]
pub struct TextCalls {
    tools: Value,
    names: Vec<String>,
    held: String,
    at_line_start: bool,
    committed: bool,
}

/// What the end of the turn gives back.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// Nothing was held.
    Nothing,
    /// Held text that is not a call: content, as written.
    Content(String),
    /// A call: the tool, its arguments (JSON), the text it was read from.
    Call { name: String, arguments: Value, text: String },
}

impl TextCalls {
    /// `tools`: the request's (`[{"type": "function", "function": {"name", "parameters"}}, …]`); `None` when it declares
    /// none.
    pub fn new(tools: &Value) -> Option<TextCalls> {
        let names: Vec<String> = tools.as_array()?.iter().filter_map(|t| t.pointer("/function/name").and_then(Value::as_str)).filter(|n| !n.is_empty()).map(str::to_string).collect();
        (!names.is_empty()).then(|| TextCalls { tools: tools.clone(), names, held: String::new(), at_line_start: true, committed: false })
    }

    fn classify(&self, line: &str) -> Line {
        let t = line.trim_start_matches([' ', '\t']);
        let t = t.strip_prefix('[').unwrap_or(t).trim_start_matches([' ', '\t']);
        let end = t.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.')).unwrap_or(t.len());
        let (ident, after) = t.split_at(end);
        if after.is_empty() {
            return if self.names.iter().any(|n| n.starts_with(ident)) { Line::Maybe } else { Line::No };
        }
        if !self.names.iter().any(|n| n == ident) {
            return Line::No;
        }
        let after = after.trim_start_matches([' ', '\t']);
        match after.chars().next() {
            None => Line::Maybe,
            Some('(' | '{') => Line::Call,
            _ => Line::No,
        }
    }

    /// Text of the answer, as it streams; what can go out now.
    pub fn feed(&mut self, mut s: &str) -> String {
        let mut out = String::new();
        loop {
            if self.committed {
                self.held.push_str(s);
                if self.held.len() > MAX_HELD {
                    out.push_str(&std::mem::take(&mut self.held));
                    self.committed = false;
                    self.at_line_start = out.ends_with('\n');
                }
                return out;
            }
            if s.is_empty() {
                return out;
            }
            if !self.at_line_start {
                match s.find('\n') {
                    None => {
                        out.push_str(s);
                        return out;
                    }
                    Some(i) => {
                        out.push_str(&s[..=i]);
                        s = &s[i + 1..];
                        self.at_line_start = true;
                        continue;
                    }
                }
            }
            // At the start of a line: the line so far is held.
            let (part, rest) = match s.find('\n') {
                Some(i) => (&s[..=i], &s[i + 1..]),
                None => (s, ""),
            };
            self.held.push_str(part);
            s = rest;
            let newline = self.held.ends_with('\n');
            match self.classify(self.held.trim_end_matches(['\n', '\r'])) {
                Line::Call => self.committed = true,
                // A blank line, or one still open: a line that ended without becoming a call cannot be one.
                Line::Maybe if !newline => {}
                Line::Maybe if self.held.trim().is_empty() => out.push_str(&std::mem::take(&mut self.held)),
                Line::Maybe | Line::No => {
                    out.push_str(&std::mem::take(&mut self.held));
                    self.at_line_start = newline;
                }
            }
        }
    }

    /// Something else than content comes (thinking, a call with its tokens): what is held goes out as it is.
    pub fn release(&mut self) -> String {
        self.committed = false;
        self.at_line_start = true;
        std::mem::take(&mut self.held)
    }

    /// The end of the turn.
    pub fn finish(&mut self) -> Outcome {
        let committed = self.committed;
        let held = self.release();
        if held.is_empty() {
            return Outcome::Nothing;
        }
        if committed {
            if let Some((name, arguments)) = recover(&held, &self.tools) {
                return Outcome::Call { name, arguments, text: held };
            }
        }
        Outcome::Content(held)
    }
}

/// The whole of `text` as one call to a tool of `tools`, its arguments checked against the tool's schema.
pub fn recover(text: &str, tools: &Value) -> Option<(String, Value)> {
    let mut t = text.trim();
    if let Some(inner) = t.strip_prefix('[') {
        t = inner.strip_suffix(']')?.trim();
    }
    let end = t.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.'))?;
    let name = &t[..end];
    let tool = tools.as_array()?.iter().find(|x| x.pointer("/function/name").and_then(Value::as_str) == Some(name))?;
    let schema = tool.pointer("/function/parameters").cloned().unwrap_or_else(|| serde_json::json!({"type": "object", "properties": {}}));
    let body = t[end..].trim_start();
    let mut p = Lex { s: body, at: 0 };
    let args = if p.eat("(") {
        let a = p.pairs(")", '=')?;
        p.ws();
        (p.at == body.len()).then_some(a)?
    } else if p.eat("{") {
        match p.pairs("}", ':') {
            Some(a) if {
                p.ws();
                p.at == body.len()
            } =>
            {
                a
            }
            // `{key: free text, with commas}`: one key, its whole value as written.
            _ => single_key(body)?,
        }
    } else {
        return None;
    };
    let typed = typed_object(&args, &schema)?;
    Some((name.to_string(), typed))
}

/// `{key: anything}` read as one string argument: the text up to the last `}`, quotes around it removed.
fn single_key(body: &str) -> Option<Vec<(String, Lit)>> {
    let inner = body.strip_prefix('{')?.strip_suffix('}')?;
    let colon = inner.find(':')?;
    let key = inner[..colon].trim();
    if key.is_empty() || !key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    let v = inner[colon + 1..].trim();
    if v.is_empty() || v.contains('\n') || looks_like_another_key(v) {
        return None;
    }
    let v = strip_quotes(v).unwrap_or(v);
    Some(vec![(key.to_string(), Lit::Str(v.to_string()))])
}

/// `…, key: …` in a free value: a second argument the parse could not read, not text to take whole.
fn looks_like_another_key(v: &str) -> bool {
    v.match_indices(',').any(|(i, _)| {
        let after = v[i + 1..].trim_start();
        let end = after.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).unwrap_or(after.len());
        end > 0 && after[end..].trim_start().starts_with([':', '='])
    })
}

fn strip_quotes(v: &str) -> Option<&str> {
    for q in ["<|\"|>", "\"", "'"] {
        if v.len() >= 2 * q.len() {
            if let Some(i) = v.strip_prefix(q).and_then(|x| x.strip_suffix(q)) {
                if !i.contains(q) {
                    return Some(i);
                }
            }
        }
    }
    None
}

/// A value as written: quoted, bare (typed later by the schema), a list, an object.
#[derive(Debug, Clone, PartialEq)]
enum Lit {
    Str(String),
    Bare(String),
    List(Vec<Lit>),
    Obj(Vec<(String, Lit)>),
}

struct Lex<'a> {
    s: &'a str,
    at: usize,
}

impl<'a> Lex<'a> {
    fn rest(&self) -> &'a str {
        &self.s[self.at..]
    }

    fn ws(&mut self) {
        let r = self.rest();
        self.at += r.len() - r.trim_start().len();
    }

    fn eat(&mut self, t: &str) -> bool {
        self.ws();
        if self.rest().starts_with(t) {
            self.at += t.len();
            true
        } else {
            false
        }
    }

    /// `key<sep>value, …` up to `close`.
    fn pairs(&mut self, close: &str, sep: char) -> Option<Vec<(String, Lit)>> {
        let mut out: Vec<(String, Lit)> = Vec::new();
        if self.eat(close) {
            return Some(out);
        }
        loop {
            let k = self.key(sep)?;
            if !self.eat(&sep.to_string()) {
                return None;
            }
            let v = self.value(&[',', close.chars().next()?])?;
            if out.iter().any(|(x, _)| *x == k) {
                return None;
            }
            out.push((k, v));
            if self.eat(",") {
                continue;
            }
            return self.eat(close).then_some(out);
        }
    }

    fn key(&mut self, sep: char) -> Option<String> {
        self.ws();
        if let Some(Lit::Str(s)) = self.quoted() {
            return Some(s);
        }
        let r = self.rest();
        let end = r.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).unwrap_or(r.len());
        if end == 0 || !r[end..].trim_start().starts_with(sep) {
            return None;
        }
        self.at += end;
        Some(r[..end].to_string())
    }

    /// A string between `<|"|>`, `"` (JSON escapes) or `'`.
    fn quoted(&mut self) -> Option<Lit> {
        let r = self.rest();
        if let Some(body) = r.strip_prefix("<|\"|>") {
            let end = body.find("<|\"|>")?;
            self.at += 5 + end + 5;
            return Some(Lit::Str(body[..end].to_string()));
        }
        let q = r.chars().next().filter(|c| *c == '"' || *c == '\'')?;
        let mut s = String::new();
        let mut it = r.char_indices().skip(1);
        while let Some((i, c)) = it.next() {
            match c {
                '\\' => {
                    let (_, e) = it.next()?;
                    s.push(match e {
                        'n' => '\n',
                        't' => '\t',
                        'r' => '\r',
                        other => other,
                    });
                }
                c if c == q => {
                    self.at += i + 1;
                    return Some(Lit::Str(s));
                }
                c => s.push(c),
            }
        }
        None
    }

    fn value(&mut self, stops: &[char]) -> Option<Lit> {
        self.ws();
        let r = self.rest();
        if r.starts_with("<|\"|>") || r.starts_with('"') || r.starts_with('\'') {
            return self.quoted();
        }
        if self.eat("[") {
            let mut a = Vec::new();
            if self.eat("]") {
                return Some(Lit::List(a));
            }
            loop {
                a.push(self.value(&[',', ']'])?);
                if self.eat(",") {
                    continue;
                }
                return self.eat("]").then_some(Lit::List(a));
            }
        }
        if self.eat("{") {
            let sep = if self.rest().contains(':') { ':' } else { '=' };
            return self.pairs("}", sep).map(Lit::Obj);
        }
        // A bare word, up to the next separator; brackets or quotes in it are not ours to guess.
        let end = r.find(|c: char| stops.contains(&c)).unwrap_or(r.len());
        let word = r[..end].trim();
        if word.is_empty() || word.contains(['(', ')', '{', '}', '[', ']', '"', '\n']) {
            return None;
        }
        self.at += end;
        Some(Lit::Bare(word.to_string()))
    }
}

fn types_of(schema: &Value) -> Vec<&str> {
    match &schema["type"] {
        Value::String(s) => vec![s.as_str()],
        Value::Array(a) => a.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    }
}

/// `lit` as the schema wants it, or `None`.
fn typed(lit: &Lit, schema: &Value) -> Option<Value> {
    let types = types_of(schema);
    let v = if types.is_empty() {
        untyped(lit)
    } else {
        types.iter().find_map(|t| as_type(lit, t, schema))?
    };
    if let Some(choices) = schema["enum"].as_array() {
        if !choices.contains(&v) {
            return None;
        }
    }
    Some(v)
}

fn untyped(lit: &Lit) -> Value {
    match lit {
        Lit::Str(s) => Value::String(s.clone()),
        Lit::Bare(w) => match w.as_str() {
            "true" | "True" => Value::Bool(true),
            "false" | "False" => Value::Bool(false),
            "null" | "None" => Value::Null,
            _ => w.parse::<i64>().map(Value::from).ok().or_else(|| w.parse::<f64>().ok().and_then(Number::from_f64).map(Value::Number)).unwrap_or_else(|| Value::String(w.clone())),
        },
        Lit::List(a) => Value::Array(a.iter().map(untyped).collect()),
        Lit::Obj(m) => Value::Object(m.iter().map(|(k, v)| (k.clone(), untyped(v))).collect()),
    }
}

fn as_type(lit: &Lit, t: &str, schema: &Value) -> Option<Value> {
    let text = match lit {
        Lit::Str(s) | Lit::Bare(s) => Some(s.as_str()),
        _ => None,
    };
    match t {
        "string" => text.map(|s| Value::String(s.to_string())),
        "integer" => text.and_then(|s| s.trim().parse::<i64>().ok()).map(Value::from),
        "number" => text.and_then(|s| s.trim().parse::<f64>().ok()).and_then(Number::from_f64).map(Value::Number),
        "boolean" => match text {
            Some("true" | "True") => Some(Value::Bool(true)),
            Some("false" | "False") => Some(Value::Bool(false)),
            _ => None,
        },
        "null" => matches!(lit, Lit::Bare(w) if w == "null" || w == "None").then_some(Value::Null),
        "array" => match lit {
            Lit::List(a) => a.iter().map(|x| typed(x, &schema["items"])).collect::<Option<Vec<_>>>().map(Value::Array),
            _ => None,
        },
        "object" => match lit {
            Lit::Obj(m) => typed_object(m, schema),
            _ => None,
        },
        _ => None,
    }
}

/// The arguments against an object schema: known keys (unless `additionalProperties` allows others), the required ones.
fn typed_object(args: &[(String, Lit)], schema: &Value) -> Option<Value> {
    let props = schema["properties"].as_object();
    let extra_ok = schema["additionalProperties"].as_bool() == Some(true) || schema["additionalProperties"].is_object();
    let mut out = Map::new();
    for (k, v) in args {
        let value = match props.and_then(|p| p.get(k)) {
            Some(s) => typed(v, s)?,
            None if extra_ok || props.is_none() => untyped(v),
            None => return None,
        };
        out.insert(k.clone(), value);
    }
    if let Some(req) = schema["required"].as_array() {
        if !req.iter().filter_map(Value::as_str).all(|r| out.contains_key(r)) {
            return None;
        }
    }
    Some(Value::Object(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The tools of the RAG bench's requests (an agent client's sandboxed tools), their parameters as declared.
    fn tools() -> Value {
        let f = |name: &str, props: Value, req: Value| json!({"type": "function", "function": {"name": name, "description": "", "parameters": {"type": "object", "properties": props, "required": req}}});
        json!([
            f("read_file", json!({"path": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}), json!(["path"])),
            f("list_directory", json!({"path": {"type": "string"}, "recursive": {"type": "boolean"}, "pattern": {"type": "string"}}), json!([])),
            f("read_document", json!({"path": {"type": "string"}, "pages": {"type": "string"}, "max_rows": {"type": "integer"}}), json!(["path"])),
            f("search_documents", json!({"query": {"type": "string"}, "path": {"type": "string"}, "top_k": {"type": "integer"}}), json!(["query"])),
            f("read_pdf_pages", json!({"path": {"type": "string"}, "pages": {"type": "string"}, "scale": {"type": "number"}}), json!(["path", "pages"])),
        ])
    }

    /// The whole answer through the guard, cut in pieces of `step` bytes (on char boundaries): what streams, and the end.
    fn run(text: &str, step: usize) -> (String, Outcome) {
        let mut g = TextCalls::new(&tools()).unwrap();
        let mut streamed = String::new();
        let chars: Vec<char> = text.chars().collect();
        for chunk in chars.chunks(step) {
            streamed.push_str(&g.feed(&chunk.iter().collect::<String>()));
        }
        (streamed, g.finish())
    }

    fn call(text: &str) -> Option<(String, Value)> {
        let mut found = None;
        for step in [1, 3, 7, 1000] {
            let (streamed, end) = run(text, step);
            let got = match end {
                Outcome::Call { name, arguments, text: t } => {
                    assert_eq!(format!("{streamed}{t}"), text, "the held text and what streamed make the answer");
                    Some((name, arguments))
                }
                Outcome::Content(c) => {
                    assert_eq!(format!("{streamed}{c}"), text);
                    None
                }
                Outcome::Nothing => {
                    assert_eq!(streamed, text);
                    None
                }
            };
            if step == 1 {
                found = got.clone();
            }
            assert_eq!(got, found, "the same whatever the cut ({step})");
        }
        found
    }

    fn search(q: &str) -> Option<(String, Value)> {
        Some(("search_documents".into(), json!({ "query": q })))
    }

    /// The forms read in the answers of the benches (four internal benches).
    #[test]
    fn the_forms_seen_are_recovered() {
        // A bench, questions 1, 4, 13 and 15 (shipped prompt).
        assert_eq!(call("search_documents(query=\"droit de l'entreprise de faire rentrer un employé à la France après une mission à l'étranger\")\n"), search("droit de l'entreprise de faire rentrer un employé à la France après une mission à l'étranger"));
        assert_eq!(call("search_documents(query=\"congés déplacement\")"), search("congés déplacement"));
        assert_eq!(call("search_documents(query=\"jours de congés pour deuil\", top_k=3)\n"), Some(("search_documents".into(), json!({"query": "jours de congés pour deuil", "top_k": 3}))));
        // Firm prompt in French (G5500): Gemma's syntax without its tokens, the value bare.
        assert_eq!(call("search_documents{query:droit d'absence recherche d'emploi préavis}"), search("droit d'absence recherche d'emploi préavis"));
        assert_eq!(call("search_documents{query:préavis période d'essai}"), search("préavis période d'essai"));
        assert_eq!(call("search_documents{query: \"IC meaning\"}"), search("IC meaning"));
        // Prose, then the call as the last paragraph (two benches, questions 10 and 17).
        let text = "Pour commencer, je vais effectuer une recherche dans les documents.\n\nsearch_documents{query:rémunération périodes militaires de réserve obligatoires}";
        assert_eq!(call(text), search("rémunération périodes militaires de réserve obligatoires"));
        let (streamed, _) = run(text, 2);
        assert_eq!(streamed, "Pour commencer, je vais effectuer une recherche dans les documents.\n\n");
        // Another bench: between brackets.
        assert_eq!(call("[search_documents{query:prix OST-450}]"), search("prix OST-450"));
        // Gemma's own quotes, a comma in a bare value (one key), other tools.
        assert_eq!(call("search_documents{query:<|\"|>a, b<|\"|>,top_k:5}"), Some(("search_documents".into(), json!({"query": "a, b", "top_k": 5}))));
        assert_eq!(call("search_documents{query:congés, déplacement long}"), search("congés, déplacement long"));
        assert_eq!(call("read_document(path='article-52.docx', pages=\"1-2\")"), Some(("read_document".into(), json!({"path": "article-52.docx", "pages": "1-2"}))));
        assert_eq!(call("list_directory()"), Some(("list_directory".into(), json!({}))));
        assert_eq!(call("list_directory{recursive:true}"), Some(("list_directory".into(), json!({"recursive": true}))));
        assert_eq!(call("read_pdf_pages(path=\"a.pdf\", pages=\"3\", scale=1.5)"), Some(("read_pdf_pages".into(), json!({"path": "a.pdf", "pages": "3", "scale": 1.5}))));
        // A bare number where the schema wants a string stays the text written.
        assert_eq!(call("search_documents{query:2026}"), search("2026"));
    }

    #[test]
    fn what_is_not_a_call_stays_content() {
        // Quoted in a sentence, or followed by more text.
        assert_eq!(call("Je vais appeler search_documents(query=\"congés\") pour chercher."), None);
        assert_eq!(call("search_documents(query=\"congés\")\n\nVoici ce que j'ai trouvé : rien."), None);
        assert_eq!(call("search_documents(query=\"congés\") puis je réponds"), None);
        assert_eq!(call("J'ai utilisé `search_documents(query=\"congés\")`."), None);
        assert_eq!(call("`search_documents(query=\"congés\")`"), None);
        assert_eq!(call("**Formulate Search Query (Internal):** `search_documents{query: \"heures supplémentaires\"}`"), None);
        // An undeclared tool, a name that only starts like a declared one.
        assert_eq!(call("web_search(query=\"congés\")"), None);
        assert_eq!(call("search_documents_v2(query=\"congés\")"), None);
        assert_eq!(call("search(query=\"congés\")"), None);
        // Broken arguments.
        assert_eq!(call("search_documents(query=\"congés)"), None);
        assert_eq!(call("search_documents(query=\"congés\""), None);
        assert_eq!(call("search_documents{query:congés"), None);
        assert_eq!(call("search_documents{query:a b, path:c(d)}"), None, "a second key the parse could not read");
        assert_eq!(call("search_documents(\"congés\")"), None);
        assert_eq!(call("search_documents(query=congés déplacement)"), Some(("search_documents".into(), json!({"query": "congés déplacement"}))), "a bare value is the schema's string");
        // Against the schema: a missing required key, an unknown key, a wrong type, a repeated key.
        assert_eq!(call("search_documents(top_k=3)"), None);
        assert_eq!(call("search_documents(query=\"a\", lang=\"fr\")"), None);
        assert_eq!(call("search_documents(query=\"a\", top_k=\"trois\")"), None);
        assert_eq!(call("search_documents(query=\"a\", top_k=2.5)"), None);
        assert_eq!(call("search_documents(query=\"a\", query=\"b\")"), None);
        assert_eq!(call("read_pdf_pages(path=\"a.pdf\")"), None);
        assert_eq!(call("list_directory{recursive:peut-être}"), None);
        // Ordinary answers go out whole, nothing held at the end.
        for text in ["Selon l'article 29, trois jours.\n\n- [article-29.docx](article-29.docx)", "search est un mot.", "read_file est un outil.\nVoilà.", "", "\n\n", "Les documents (article-52) disent…"] {
            assert_eq!(call(text), None);
        }
    }

    #[test]
    fn a_line_that_cannot_be_a_call_goes_out_at_once() {
        let mut g = TextCalls::new(&tools()).unwrap();
        assert_eq!(g.feed("Selon"), "Selon");
        assert_eq!(g.feed(" l'article\nsea"), " l'article\n");
        assert_eq!(g.feed("rch_documents"), "");
        assert_eq!(g.feed(" est l'outil"), "search_documents est l'outil");
        assert_eq!(g.feed(" utilisé."), " utilisé.");
        assert_eq!(g.finish(), Outcome::Nothing);
        let mut g = TextCalls::new(&tools()).unwrap();
        assert_eq!(g.feed("search_documents(query=\"x\")"), "");
        assert_eq!(g.release(), "search_documents(query=\"x\")");
        assert_eq!(g.finish(), Outcome::Nothing);
        assert!(TextCalls::new(&json!([])).is_none());
    }
}
