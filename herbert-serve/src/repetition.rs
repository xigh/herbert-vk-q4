//! The generation that goes round in circles, seen and stopped while it decodes.
//!
//! The small models (Qwen3 1.7B, LFM3 1.7B, at temperature 0.1 / top_p 0.1, without penalties) can repeat the same passage
//! until the context runs out: on an Arc 140V laptop, 24 November 2026, Qwen3 1.7B wrote « N. **Droit de la propriété
//! intellectuelle** : Si vous avez créé l'invention… » 335 times in 14 minutes, and LFM3 1.7B made up tool calls on
//! `article-1.docx`, `article-2.docx`… `article-152.docx` for 588 s (28 107 tokens). Neither loop is an exact repetition:
//! a counter changes in each turn (the item's number, the file's), so a rule that waits for identical blocks in a row
//! (an agent client's `loopdet`) never fires.
//!
//! What both have, and an answer has not: most of what is written repeats what was written a moment before. The rule
//! counts it. A token is *recycled* when the `ngram` tokens that end on it already appeared, ending on an earlier token
//! of the last `window`; the generation goes round in circles once `share` of the last `window` tokens are recycled.
//! A counter breaks the n-grams that hold it and no other: with a turn of `p` tokens, about `(p − ngram) / p` of each
//! turn stays recycled. A list, a table, code or a JSON array repeat their scaffolding (`| `, `"name": "`, `let x = `)
//! but their cells, names and values change within a few tokens: an n-gram of `ngram` tokens rarely spans no change.
//!
//! The detector only reads the tokens: it changes neither the logits nor the draw, so a generation it does not stop is
//! the same, token for token, as without it.

use std::collections::HashMap;

/// `--repetition NGRAM,WINDOW,SHARE[,DIGITS]`: the rule's settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RepetitionGuard {
    /// The length of the sequences compared, in tokens.
    pub ngram: usize,
    /// The tokens looked at, back from the last one.
    pub window: usize,
    /// The share of them that must be recycled.
    pub share: f32,
    /// The digit tokens that may differ between two n-grams counted as the same ([`DIGIT_CHANGES`]).
    pub digits: usize,
}

impl Default for RepetitionGuard {
    /// Measured on 24 November 2026 (internal repetition bench). The three loops of the laptop are stopped after
    /// 658 tokens (Qwen3, 21 671 written), 728 (Qwen3, 1 715) and 4 977 (LFM3, 27 514 written: its first 4 000 tokens
    /// drift without repeating, no rule cuts them without cutting answers too; a cap on `max_tokens` does). Nothing else
    /// is stopped: 810 answers of the laptop and the M1 (121 of the 875 texts long enough to be stopped at all, 480
    /// tokens or more), the legitimate fixtures below and 26 long probes (planning of 93 days, salary grid of 100 rows,
    /// 30 test functions). The closest: 40 % of a window recycled (an LFM3 answer that cites its sources twice).
    /// Tool calls are left out ([`RepetitionWatch::ignoring`]): watched, 20 calls of one shape in a row would be
    /// stopped. A counter on its own (« (p.3147)(p.3148)… ») changes every n-gram and is not seen: the cap bounds it.
    fn default() -> Self {
        RepetitionGuard { ngram: 12, window: 768, share: 0.55, digits: 0 }
    }
}

impl RepetitionGuard {
    /// `off`, or `NGRAM,WINDOW,SHARE[,DIGITS]` (`16,768,0.6,1`); `on` is the default.
    pub fn parse(s: &str) -> Result<Option<RepetitionGuard>, String> {
        match s {
            "off" | "0" | "none" => return Ok(None),
            "on" | "default" => return Ok(Some(RepetitionGuard::default())),
            _ => {}
        }
        let parts: Vec<&str> = s.split(',').map(str::trim).collect();
        let (n, w, f, d) = match parts[..] {
            [n, w, f] => (n, w, f, None),
            [n, w, f, d] => (n, w, f, Some(d)),
            _ => return Err(format!("--repetition {s}: off, on, or NGRAM,WINDOW,SHARE[,DIGITS] (for example 16,768,0.6,1)")),
        };
        let ngram: usize = n.parse().map_err(|e| format!("--repetition {s}: NGRAM: {e}"))?;
        let window: usize = w.parse().map_err(|e| format!("--repetition {s}: WINDOW: {e}"))?;
        let share: f32 = f.parse().map_err(|e| format!("--repetition {s}: SHARE: {e}"))?;
        let digits: usize = match d {
            Some(d) => d.parse().map_err(|e| format!("--repetition {s}: DIGITS: {e}"))?,
            None => DIGIT_CHANGES,
        };
        if ngram == 0 || window <= ngram || !(share > 0.0 && share <= 1.0) {
            return Err(format!("--repetition {s}: needs 0 < NGRAM < WINDOW and 0 < SHARE ≤ 1"));
        }
        Ok(Some(RepetitionGuard { ngram, window, share, digits }))
    }

    /// The recycled tokens of the window that stop the generation.
    fn needed(&self) -> usize {
        ((self.share as f64 * self.window as f64).ceil() as usize).max(1)
    }
}

impl std::fmt::Display for RepetitionGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{},{},{},{}", self.ngram, self.window, self.share, self.digits)
    }
}

/// Why a generation was stopped.
#[derive(Clone, Debug, PartialEq)]
pub struct Repetition {
    /// The tokens generated when it was seen (the last one included).
    pub at: usize,
    /// Of the last `window`, how many were recycled.
    pub recycled: usize,
    /// How far back the last n-gram appeared before: the length of the turn, in tokens.
    pub period: usize,
}

/// `DIGITS` 1 (`--repetition 16,768,0.6,1`): a counter in a turn (`N. **…**`, `article-N.docx`) changes one token of the
/// n-grams that hold it, and two n-grams that differ by one token made of digits count as the same. It catches LFM3's
/// drifting loop sooner (4 445 tokens instead of 4 977); measured before the tool calls were left out, it also stopped
/// 25 calls of one shape in a row. Off by default.
pub const DIGIT_CHANGES: usize = 1;

/// Per token id of a vocabulary: whether it is made only of digits (spaces aside), the tokens a counter changes.
pub fn digit_mask(tok: &tokenizers::Tokenizer) -> Vec<bool> {
    let n = tok.get_vocab_size(true);
    (0..n as u32)
        .map(|id| {
            let s = tok.decode(&[id], false).unwrap_or_default();
            let s = s.trim();
            !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
        })
        .collect()
}

/// The rolling state of one generation: push each token as it is drawn.
pub struct RepetitionWatch {
    guard: RepetitionGuard,
    needed: usize,
    /// [`digit_mask`], when the vocabulary is known: the n-grams are then compared with their digits folded.
    digits: Option<std::sync::Arc<[bool]>>,
    tokens: Vec<u32>,
    /// The tokens with every digit token as one, the n-grams' key.
    folded: Vec<u32>,
    /// Per token: whether it was recycled.
    recycled: Vec<bool>,
    /// The recycled tokens among the last `window`.
    count: usize,
    /// Per n-gram (the hash of its folded tokens): the position of the token that ended it last.
    last: HashMap<u64, usize>,
    /// The most recycled tokens any window held (for the offline calibration).
    best: usize,
    /// The tokens that open and close a tool call ([`RepetitionWatch::ignoring`]), and whether one is open.
    call: Option<(u32, u32)>,
    in_call: bool,
}

impl RepetitionWatch {
    pub fn new(guard: RepetitionGuard, digits: Option<std::sync::Arc<[bool]>>) -> Self {
        // DIGITS 0: nothing folded. A folded key would remember the last n-gram that differs only by its digits and
        // hide an identical one further back (the offline scan counted fewer recycled tokens than the server).
        let digits = digits.filter(|_| guard.digits > 0);
        RepetitionWatch { guard, needed: guard.needed(), digits, tokens: Vec::new(), folded: Vec::new(), recycled: Vec::new(), count: 0, last: HashMap::new(), best: 0, call: None, in_call: false }
    }

    /// Tool calls left out ([`herbert_chat::Dialect::call_markers`]): from `open` to `close` included, the tokens are
    /// not watched. Calls of one shape that differ by an argument (`search_documents` on `article-N.docx`) repeat
    /// most of their tokens: 20 of them in a row reached the threshold. A model that calls the same tool over and
    /// over is the harness's to see (it executes the calls and sees them alike).
    pub fn ignoring(mut self, open: u32, close: u32) -> Self {
        self.call = Some((open, close));
        self
    }

    /// The share of the last `window` tokens recycled now.
    pub fn share_now(&self) -> f32 {
        self.count as f32 / self.guard.window as f32
    }

    /// One more token; `Some` the first time the last `window` tokens are mostly recycled (and after).
    pub fn push(&mut self, t: u32) -> Option<Repetition> {
        if let Some((open, close)) = self.call {
            if t == open {
                self.in_call = true;
            }
            if self.in_call {
                self.in_call = t != close;
                return None;
            }
        }
        let g = self.guard;
        let is_digit = self.digits.as_ref().is_some_and(|m| m.get(t as usize).copied().unwrap_or(false));
        self.tokens.push(t);
        self.folded.push(if is_digit { u32::MAX } else { t });
        let i = self.tokens.len() - 1;
        let mut period = 0;
        let mut rec = false;
        if i + 1 >= g.ngram {
            let now = i + 1 - g.ngram..=i;
            let h = hash(&self.folded[now.clone()]);
            if let Some(j) = self.last.insert(h, i) {
                let then = j + 1 - g.ngram..=j;
                // The folded n-grams compared (a hash collision), then the digits that changed counted.
                if i - j <= g.window && self.folded[then.clone()] == self.folded[now.clone()] {
                    let changes = self.tokens[then].iter().zip(&self.tokens[now]).filter(|(a, b)| a != b).count();
                    if changes <= g.digits {
                        rec = true;
                        period = i - j;
                    }
                }
            }
        }
        self.recycled.push(rec);
        self.count += rec as usize;
        if i >= g.window && self.recycled[i - g.window] {
            self.count -= 1;
        }
        self.best = self.best.max(self.count);
        (rec && self.count >= self.needed).then_some(Repetition { at: i + 1, recycled: self.count, period })
    }

    /// The largest share of recycled tokens any window reached.
    pub fn best_share(&self) -> f32 {
        self.best as f32 / self.guard.window as f32
    }

    pub fn guard(&self) -> RepetitionGuard {
        self.guard
    }

    /// The last `n` tokens (the turn that repeats, when `n` is the period).
    pub fn tail(&self, n: usize) -> &[u32] {
        &self.tokens[self.tokens.len().saturating_sub(n)..]
    }
}

/// FNV-1a over the token ids.
fn hash(ids: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in ids {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// Where a whole sequence would be stopped, or `None`; and the largest share it reached.
pub fn scan(guard: RepetitionGuard, digits: Option<std::sync::Arc<[bool]>>, ids: &[u32]) -> (Option<Repetition>, f32) {
    scan_with(RepetitionWatch::new(guard, digits), ids)
}

/// [`scan`] with a watch already set up.
pub fn scan_with(mut w: RepetitionWatch, ids: &[u32]) -> (Option<Repetition>, f32) {
    for &t in ids {
        if let Some(r) = w.push(t) {
            return (Some(r), w.best_share());
        }
    }
    (None, w.best_share())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stand-in for a BPE tokenizer: a word with the space before it, a run of punctuation, each digit (as Qwen's and
    /// LFM's tokenizers cut numbers); the same piece is the same id. With its digit mask.
    fn toks(text: &str) -> (Vec<u32>, std::sync::Arc<[bool]>) {
        #[derive(PartialEq, Clone, Copy)]
        enum K {
            Word,
            Punct,
        }
        let mut vocab: HashMap<String, u32> = HashMap::new();
        let mut out = Vec::new();
        let mut cur = String::new();
        let mut kind = K::Word;
        let mut push = |s: &mut String, out: &mut Vec<u32>| {
            if !s.is_empty() {
                let n = vocab.len() as u32;
                out.push(*vocab.entry(s.clone()).or_insert(n));
                s.clear();
            }
        };
        for c in text.chars() {
            if c.is_ascii_digit() {
                push(&mut cur, &mut out);
                cur.push(c);
                push(&mut cur, &mut out);
                continue;
            }
            let k = if c.is_alphabetic() || c == '\'' { K::Word } else { K::Punct };
            let starts = c == ' ' || c == '\n' || k != kind || cur.ends_with('\n');
            if starts && !(c != ' ' && c != '\n' && cur == " " && k == K::Word) {
                push(&mut cur, &mut out);
            }
            kind = k;
            cur.push(c);
        }
        push(&mut cur, &mut out);
        let mut mask = vec![false; vocab.len()];
        for (s, &id) in &vocab {
            mask[id as usize] = s.chars().all(|c| c.is_ascii_digit());
        }
        (out, mask.into())
    }

    fn stops(text: &str) -> Option<Repetition> {
        let (ids, mask) = toks(text);
        scan(RepetitionGuard::default(), Some(mask), &ids).0
    }

    /// The loops seen on the laptop on 24 November 2026, as the models wrote them (the beginning of each).
    const LOOPS: [(&str, &str); 3] = [
        // Qwen3 1.7B: « N. **Droit de la propriété intellectuelle** : … » 335 times, the item's number changing.
        ("boucle-qwen3-1.7b-brevet", include_str!("../tests/fixtures/repetition/boucle-qwen3-1.7b-brevet.txt")),
        // Qwen3 1.7B: three paragraphs in turn, numbered.
        ("boucle-qwen3-1.7b-voiture", include_str!("../tests/fixtures/repetition/boucle-qwen3-1.7b-voiture.txt")),
        // LFM3 1.7B: made-up tool calls on article-1.docx … article-152.docx, the query among a few.
        ("boucle-lfm3-1.7b-brevet", include_str!("../tests/fixtures/repetition/boucle-lfm3-1.7b-brevet.txt")),
    ];

    /// Answers that repeat their scaffolding and must run on.
    const LEGITIMATE: [(&str, &str); 9] = [
        ("legitime-grille-salaires", include_str!("../tests/fixtures/repetition/legitime-grille-salaires.txt")),
        ("legitime-tables-multiplication", include_str!("../tests/fixtures/repetition/legitime-tables-multiplication.txt")),
        ("legitime-planning", include_str!("../tests/fixtures/repetition/legitime-planning.txt")),
        ("legitime-code-rust", include_str!("../tests/fixtures/repetition/legitime-code-rust.txt")),
        ("legitime-liste-numerotee", include_str!("../tests/fixtures/repetition/legitime-liste-numerotee.txt")),
        ("legitime-appels-outils", include_str!("../tests/fixtures/repetition/legitime-appels-outils.txt")),
        ("legitime-sources", include_str!("../tests/fixtures/repetition/legitime-sources.txt")),
        ("legitime-separateurs", include_str!("../tests/fixtures/repetition/legitime-separateurs.txt")),
        // A tool result (list_directory), the shape a model writes back in a write_file or a JSON answer.
        ("legitime-json-liste-dossier", include_str!("../tests/fixtures/repetition/legitime-json-liste-dossier.txt")),
    ];

    #[test]
    fn loops_stop() {
        for (name, text) in LOOPS {
            let r = stops(text);
            assert!(r.is_some(), "{name}: not stopped");
            eprintln!("{name}: {r:?}");
        }
    }

    /// The Qwen3 loop is stopped within its first ten turns, not after the 335 of the laptop.
    #[test]
    fn qwen_loop_stops_early() {
        let r = stops(LOOPS[0].1).unwrap();
        assert!(r.at < 10 * 70, "stopped at {} tokens", r.at);
    }

    #[test]
    fn legitimate_runs_on() {
        for (name, text) in LEGITIMATE {
            let (ids, mask) = toks(text);
            let (r, best) = scan(RepetitionGuard::default(), Some(mask), &ids);
            assert_eq!(r, None, "{name}: stopped (best share {best:.2})");
        }
    }

    /// The same with the model's own tokenizer: `HERBERT_TOKENIZER=…/tokenizer.json cargo test repetition`.
    #[test]
    fn with_a_real_tokenizer() {
        let Ok(path) = std::env::var("HERBERT_TOKENIZER") else {
            eprintln!("HERBERT_TOKENIZER unset: skipped");
            return;
        };
        let tok = tokenizers::Tokenizer::from_file(&path).unwrap();
        let mask: std::sync::Arc<[bool]> = digit_mask(&tok).into();
        let ids = |t: &str| tok.encode(t, false).unwrap().get_ids().to_vec();
        for (name, text) in LOOPS {
            assert!(scan(RepetitionGuard::default(), Some(mask.clone()), &ids(text)).0.is_some(), "{name}: not stopped");
        }
        for (name, text) in LEGITIMATE.iter().chain(LEGITIMATE_LONG.iter()) {
            let (r, best) = scan(RepetitionGuard::default(), Some(mask.clone()), &ids(text));
            assert_eq!(r, None, "{name}: stopped (best share {best:.2})");
        }
    }

    /// Long legitimate answers (calibration set): a planning of 93 days, a grid of 100 rows, 30 test
    /// functions alike. Long enough for the rule to act (it needs 423 recycled tokens).
    const LEGITIMATE_LONG: [(&str, &str); 3] = [
        ("legitime-long-planning-93", include_str!("../tests/fixtures/repetition/legitime-long-planning-93.txt")),
        ("legitime-long-grille-100", include_str!("../tests/fixtures/repetition/legitime-long-grille-100.txt")),
        ("legitime-long-code-tests-30", include_str!("../tests/fixtures/repetition/legitime-long-code-tests-30.txt")),
    ];

    #[test]
    fn long_legitimate_runs_on() {
        for (name, text) in LEGITIMATE_LONG {
            let (ids, mask) = toks(text);
            assert!(ids.len() > 900, "{name}: {} tokens only", ids.len());
            let (r, best) = scan(RepetitionGuard::default(), Some(mask), &ids);
            assert_eq!(r, None, "{name}: stopped (best share {best:.2})");
        }
    }

    /// 60 calls of one shape on `article-1.docx` … `article-60.docx`: stopped when watched (the documented limit),
    /// run on with the calls left out, as the server watches them.
    #[test]
    fn tool_calls_left_out() {
        const OPEN: u32 = 1_000_000;
        const CLOSE: u32 = 1_000_001;
        let call = |k: usize| format!("{{\"name\": \"search_documents\", \"arguments\": {{\"query\": \"indemnité de licenciement cadre\", \"path\": \"article-{k}.docx\", \"limit\": 5}}}}\n");
        let text: String = (1..=60).map(call).collect();
        let (ids, mask) = toks(&text);
        assert!(scan(RepetitionGuard::default(), Some(mask.clone()), &ids).0.is_some(), "the limit moved: watched calls run on");
        // The same calls between their markers, the way the model writes them.
        let mut marked = Vec::new();
        for k in 1..=60 {
            let (c, _) = toks(&call(k));
            marked.push(OPEN);
            marked.extend(c);
            marked.push(CLOSE);
        }
        let w = RepetitionWatch::new(RepetitionGuard::default(), Some(mask)).ignoring(OPEN, CLOSE);
        assert_eq!(scan_with(w, &marked).0, None);
        // A loop in the text around the calls is still seen.
        let (loop_ids, m2) = toks(LOOPS[0].1);
        let mut around = vec![OPEN, 1, 2, 3, CLOSE];
        around.extend(loop_ids);
        assert!(scan_with(RepetitionWatch::new(RepetitionGuard::default(), Some(m2)).ignoring(OPEN, CLOSE), &around).0.is_some());
    }

    /// The same sentence over and over, and a run of one token (Gemma 4 12B, 17 November 2026: 2^200 then zeros).
    #[test]
    fn exact_and_one_token_loops_stop() {
        assert!(stops(&"Actually, I'll try `event.key.key_code`. ".repeat(100)).is_some());
        let zeros = format!("2^200 = 1606938044258990275541962092341162602522202993782792835301376{}", "0".repeat(900));
        assert!(stops(&zeros).is_some());
    }

    /// Parsing the option.
    #[test]
    fn parse() {
        assert_eq!(RepetitionGuard::parse("off").unwrap(), None);
        assert_eq!(RepetitionGuard::parse("on").unwrap(), Some(RepetitionGuard::default()));
        assert_eq!(RepetitionGuard::parse("16,512,0.8").unwrap(), Some(RepetitionGuard { ngram: 16, window: 512, share: 0.8, digits: DIGIT_CHANGES }));
        assert_eq!(RepetitionGuard::parse("16,512,0.8,0").unwrap(), Some(RepetitionGuard { ngram: 16, window: 512, share: 0.8, digits: 0 }));
        assert!(RepetitionGuard::parse("16,8,0.8").is_err());
        assert!(RepetitionGuard::parse("16,512,1.5").is_err());
        assert!(RepetitionGuard::parse("16,512").is_err());
    }

    /// The watch only reads: what it is fed is unchanged, and it keeps saying so once it said it.
    #[test]
    fn keeps_firing() {
        let (ids, mask) = toks(&"Toujours la même phrase, encore et encore, sans fin aucune. ".repeat(80));
        let mut w = RepetitionWatch::new(RepetitionGuard::default(), Some(mask));
        let first = ids.iter().position(|&t| w.push(t).is_some()).unwrap();
        assert!(first > 0);
        assert!(w.push(ids[first + 1]).is_some());
    }
}
