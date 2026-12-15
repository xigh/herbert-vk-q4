//! Choosing the next token from a row of logits.
//!
//! What enters: the greedy token the generated program already computed, and
//! the bf16 logits of the block. What comes out: the token to feed next.
//! At temperature zero the answer is the argmax and the logits are not even
//! read. Otherwise: widen to f32, divide by the temperature, keep the `top_k`
//! largest, keep the smallest set whose probability mass reaches `top_p`, drop
//! what is below `min_p` times the best, then draw one with a fixed-seed
//! xorshift generator, so that a run repeats.
//!
//! [`Sampler::pick`] first takes llama-server's presence and frequency penalties off the logits of the tokens generated
//! last.

use std::collections::HashMap;

/// Tokens the presence and frequency penalties look back over (llama-server's `penalty_last_n`).
pub const PENALTY_LAST_N: usize = 64;

/// The knobs of one conversation. `temperature == 0.0` is greedy.
#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    pub temperature: f32,
    /// `0` = no top-k cut.
    pub top_k: usize,
    /// `1.0` = no top-p cut.
    pub top_p: f32,
    /// `0.0` = no min-p cut.
    pub min_p: f32,
    pub seed: u64,
}

impl Sampling {
    /// Deterministic: the argmax, every time.
    pub fn greedy() -> Self {
        Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 0 }
    }

    /// What Qwen recommends for the thinking mode.
    pub fn qwen_thinking(seed: u64) -> Self {
        Sampling { temperature: 0.6, top_k: 20, top_p: 0.95, min_p: 0.0, seed }
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }
}

pub struct Sampler {
    config: Sampling,
    /// Tokens never chosen, greedy or drawn (`suppress_tokens` of the model's `generation_config.json`, [`suppressed_tokens`]).
    suppressed: Vec<u32>,
    state: u64,
    /// `(logit, token)` of the whole vocabulary, reused at every draw.
    scratch: Vec<(f32, u32)>,
}

/// The xorshift's first state from the request's `seed`: splitmix64's mix, never 0 (the xorshift's fixed point). The state was
/// `seed | 1` until 2026-12-05, which gave seeds `2k` and `2k + 1` the same draws (a probe on MiniCPM5: seeds 2
/// and 3, 4 and 5, 6 and 7 wrote the same text at temperature 1).
fn seed_state(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    if z == 0 { 0x9E37_79B9_7F4A_7C15 } else { z }
}

impl Sampler {
    pub fn new(config: Sampling) -> Self {
        Sampler { config, suppressed: Vec::new(), state: seed_state(config.seed), scratch: Vec::new() }
    }

    /// The same sampler, `tokens` never chosen: their logits taken as −∞ (transformers' `SuppressTokensLogitsProcessor`).
    pub fn suppressing(mut self, tokens: Vec<u32>) -> Self {
        self.suppressed = tokens;
        self
    }

    pub fn config(&self) -> Sampling {
        self.config
    }

    /// Other knobs from the next draw on (temperature, top_k, top_p, min_p; `c.seed` is not read): the generator's state
    /// goes on, so one request draws from one sequence whatever its knobs (herbert-serve's `think_temperature`, switched
    /// after `</think>`). Retuned to the same knobs, the draws are those of a sampler never retuned.
    pub fn retune(&mut self, c: Sampling) {
        self.config = Sampling { seed: self.config.seed, ..c };
    }

    /// The next token: `argmax` as is when greedy, a draw otherwise.
    pub fn choose(&mut self, argmax: u32, logits_bf16: &[u16]) -> u32 {
        if self.config.is_greedy() {
            if !self.suppressed.contains(&argmax) {
                return argmax;
            }
            // The argmax of the others (first of equals, as the engines' argmax).
            let best = logits_bf16.iter().enumerate().filter(|(i, _)| !self.suppressed.contains(&(*i as u32))).fold((argmax as usize, f32::NEG_INFINITY), |b, (i, &v)| {
                let f = crate::half16::to_f32(v);
                if f > b.1 { (i, f) } else { b }
            });
            return best.0 as u32;
        }
        let inv_t = 1.0 / self.config.temperature;
        self.scratch.clear();
        self.scratch.extend(
            logits_bf16.iter().enumerate().map(|(i, &b)| (crate::half16::to_f32(b) * inv_t, i as u32)),
        );
        for &t in &self.suppressed {
            if let Some(e) = self.scratch.get_mut(t as usize) {
                e.0 = f32::NEG_INFINITY;
            }
        }
        let n = self.scratch.len();
        // Top-k: an O(n) selection, then only the survivors are sorted.
        let keep = if self.config.top_k > 0 { self.config.top_k.min(n) } else { n };
        if keep < n {
            self.scratch.select_nth_unstable_by(keep - 1, |a, b| b.0.total_cmp(&a.0));
            self.scratch.truncate(keep);
        }
        self.scratch.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        // Softmax over the survivors.
        let best = self.scratch[0].0;
        let mut total = 0.0f32;
        for entry in &mut self.scratch {
            entry.0 = (entry.0 - best).exp();
            total += entry.0;
        }
        for entry in &mut self.scratch {
            entry.0 /= total;
        }
        // Min-p: below `min_p × best probability`, out.
        if self.config.min_p > 0.0 {
            let floor = self.config.min_p * self.scratch[0].0;
            self.scratch.retain(|e| e.0 >= floor);
        }
        // Top-p: the smallest prefix whose mass reaches `top_p`.
        if self.config.top_p < 1.0 {
            let mut mass = 0.0f32;
            let mut end = self.scratch.len();
            for (i, e) in self.scratch.iter().enumerate() {
                mass += e.0;
                if mass >= self.config.top_p {
                    end = i + 1;
                    break;
                }
            }
            self.scratch.truncate(end);
        }
        // One draw, proportional to the remaining probabilities.
        let mass: f32 = self.scratch.iter().map(|e| e.0).sum();
        let mut r = self.next_f32() * mass;
        for e in &self.scratch {
            if r < e.0 {
                return e.1;
            }
            r -= e.0;
        }
        self.scratch.last().map_or(argmax, |e| e.1)
    }

    /// The next token after the presence and frequency penalties over `recent`, the tokens generated last (llama-server's:
    /// `logit −= presence` once a token is there, `− count · frequency`); greedy is then the argmax of the penalized logits.
    /// Without penalties, [`Sampler::choose`].
    pub fn pick(&mut self, argmax: u32, logits: &[u16], recent: &[u32], presence: f32, frequency: f32) -> u32 {
        self.pick_with(argmax, logits, recent, presence, frequency, 1.0, &[])
    }

    /// [`Sampler::pick`] with Hugging Face's `repetition_penalty` first (transformers' `RepetitionPenaltyLogitsProcessor`,
    /// LiquidAI's recommendation for LFM3: 1.1): the logit of every token of `seen` (the prompt's and the answer's, each
    /// once) divided by `repeat` when positive, multiplied when negative. Then the presence and frequency penalties.
    #[allow(clippy::too_many_arguments)]
    pub fn pick_with(&mut self, argmax: u32, logits: &[u16], recent: &[u32], presence: f32, frequency: f32, repeat: f32, seen: &[u32]) -> u32 {
        let repeats = repeat != 1.0 && repeat > 0.0 && !seen.is_empty();
        let penalizes = (presence != 0.0 || frequency != 0.0) && !recent.is_empty();
        if !repeats && !penalizes {
            return self.choose(argmax, logits);
        }
        let mut l = logits.to_vec();
        if repeats {
            for &t in seen {
                if let Some(v) = l.get_mut(t as usize) {
                    let f = crate::half16::to_f32(*v);
                    *v = crate::half16::from_f32(if f > 0.0 { f / repeat } else { f * repeat });
                }
            }
        }
        if penalizes {
            let mut counts: HashMap<u32, u32> = HashMap::new();
            for &t in recent {
                *counts.entry(t).or_default() += 1;
            }
            for (&t, &c) in &counts {
                if let Some(v) = l.get_mut(t as usize) {
                    *v = crate::half16::from_f32(crate::half16::to_f32(*v) - presence - c as f32 * frequency);
                }
            }
        }
        let best = l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &v)| {
            let f = crate::half16::to_f32(v);
            if f > b.1 { (i, f) } else { b }
        });
        self.choose(best.0 as u32, &l)
    }

    /// xorshift64*: a uniform draw in `[0, 1)`.
    fn next_f32(&mut self) -> f32 {
        let mut s = self.state;
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        self.state = s;
        let bits = s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        bits as f32 / (1u64 << 24) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf(v: &[f32]) -> Vec<u16> {
        v.iter().map(|&x| crate::half16::from_f32(x)).collect()
    }

    /// Hugging Face's rule: a positive logit divided, a negative one multiplied; greedy takes the argmax after it.
    #[test]
    fn repetition_penalty_like_transformers() {
        let mut s = Sampler::new(Sampling::greedy());
        // 2.0 seen → 2.0 / 1.5 = 1.33 < 1.8: the unseen token wins.
        assert_eq!(s.pick_with(0, &bf(&[2.0, 1.8, -1.0]), &[], 0.0, 0.0, 1.5, &[0]), 1);
        // Not seen: unchanged.
        assert_eq!(s.pick_with(0, &bf(&[2.0, 1.8, -1.0]), &[], 0.0, 0.0, 1.5, &[2]), 0);
        // A negative logit seen gets more negative: -0.5 × 2 = -1.0 < -0.8.
        assert_eq!(s.pick_with(0, &bf(&[-0.5, -0.8, -3.0]), &[], 0.0, 0.0, 2.0, &[0]), 1);
        // 1.0: nothing changes.
        assert_eq!(s.pick_with(0, &bf(&[2.0, 1.8]), &[], 0.0, 0.0, 1.0, &[0]), 0);
    }
}

/// The tokens a model's `generation_config.json` says never to generate (`suppress_tokens`; Gemma 4 12B: `<audio|>` and
/// `<image|>`, which its text otherwise takes in code comments, 0.42 in bf16 where transformers writes « convert »). Empty
/// without the file or the key.
pub fn suppressed_tokens(dir: &std::path::Path) -> Vec<u32> {
    let Ok(text) = std::fs::read_to_string(dir.join("generation_config.json")) else { return Vec::new() };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else { return Vec::new() };
    v["suppress_tokens"].as_array().map(|a| a.iter().filter_map(|t| t.as_u64().map(|t| t as u32)).collect()).unwrap_or_default()
}

#[cfg(test)]
mod suppress_tests {
    use super::*;
    use crate::half16::from_f32;

    #[test]
    fn suppressed_tokens_are_never_chosen() {
        // Token 2 the best by far, then 0, then 1.
        let logits: Vec<u16> = [3.0f32, 1.0, 9.0, -2.0].iter().map(|&v| from_f32(v)).collect();
        let mut g = Sampler::new(Sampling::greedy()).suppressing(vec![2]);
        assert_eq!(g.choose(2, &logits), 0);
        assert_eq!(g.choose(0, &logits), 0);
        assert_eq!(Sampler::new(Sampling::greedy()).choose(2, &logits), 2);
        let mut d = Sampler::new(Sampling { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 7 }).suppressing(vec![2]);
        for _ in 0..2000 {
            assert_ne!(d.choose(2, &logits), 2);
        }
        // With penalties: still not chosen.
        let mut p = Sampler::new(Sampling::greedy()).suppressing(vec![2]);
        assert_ne!(p.pick(2, &logits, &[0], 0.5, 0.0), 2);
    }

    #[test]
    fn every_seed_draws_its_own_sequence() {
        // Seeds 2k and 2k + 1 drew the same tokens while the state was `seed | 1`.
        let logits: Vec<u16> = (0..64).map(|i| from_f32((i % 7) as f32 * 0.3)).collect();
        let draws = |seed: u64| -> Vec<u32> {
            let mut d = Sampler::new(Sampling { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed });
            (0..32).map(|_| d.choose(0, &logits)).collect()
        };
        for k in 0..8u64 {
            assert_ne!(draws(2 * k), draws(2 * k + 1), "seeds {} and {}", 2 * k, 2 * k + 1);
        }
        assert_eq!(draws(5), draws(5));
        assert_ne!(seed_state(0), 0);
    }

    /// `retune`: the same knobs give the draws of a sampler never retuned; other knobs go on with the same generator.
    #[test]
    fn retune_keeps_the_draw_sequence() {
        let logits: Vec<u16> = (0..64).map(|i| from_f32((i % 11) as f32 * 0.25)).collect();
        let a = Sampling { temperature: 0.9, top_k: 20, top_p: 0.95, min_p: 0.0, seed: 3 };
        let b = Sampling { temperature: 0.6, ..a };
        let mut plain = Sampler::new(a);
        let mut same = Sampler::new(a);
        let x: Vec<u32> = (0..40).map(|_| plain.choose(0, &logits)).collect();
        let y: Vec<u32> = (0..40).map(|i| {
            if i == 17 {
                same.retune(a);
            }
            same.choose(0, &logits)
        }).collect();
        assert_eq!(x, y);
        // Retuned to `b` after 17 draws: the state those 17 draws left, then `b`'s knobs.
        let mut r = Sampler::new(a);
        for _ in 0..17 {
            r.choose(0, &logits);
        }
        r.retune(Sampling { seed: 99, ..b });
        assert_eq!(r.config().seed, 3);
        assert_eq!(r.config().temperature, 0.6);
        let mut by_hand = Sampler::new(b);
        by_hand.state = Sampler::new(a).state;
        for _ in 0..17 {
            by_hand.retune(a);
            by_hand.choose(0, &logits);
        }
        by_hand.retune(b);
        let tail_r: Vec<u32> = (0..20).map(|_| r.choose(0, &logits)).collect();
        let tail_h: Vec<u32> = (0..20).map(|_| by_hand.choose(0, &logits)).collect();
        assert_eq!(tail_r, tail_h);
    }
}
