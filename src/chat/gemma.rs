//! A Gemma-4 conversation: the `<|turn>` template rendered turn by turn, the
//! stop rule of the model's `eos_token_id` (`<eos>` and `<turn|>`), the same
//! counting of generated tokens as the Qwen session.

use crate::chat::detok::DetokenizationFlow;
use crate::chat::session::{show_top, top_from_env, TurnStats};
use crate::core::error::{HerbertError, Result};
use crate::core::sampler::{Sampler, Sampling};
use crate::vk::gemma::GemmaEngine;
use crate::chat::{audio, image};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizers::Tokenizer;

pub struct GemmaChat {
    engine: GemmaEngine,
    tokenizer: Tokenizer,
    stops: Vec<u32>,
    sampler: Sampler,
    system: Option<String>,
    pub max_tokens: usize,
    ledger: Vec<u32>,
    assistant_open: bool,
}

impl GemmaChat {
    pub fn new(engine: GemmaEngine, model_dir: &Path, sampling: Sampling, system: Option<String>) -> Result<GemmaChat> {
        let path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&path).map_err(|e| HerbertError::ModelLoad(format!("{}: {e}", path.display())))?;
        let mut stops = engine.config().eos.clone();
        for name in ["<turn|>", "<eos>"] {
            if let Some(id) = tokenizer.token_to_id(name) {
                if !stops.contains(&id) {
                    stops.push(id);
                }
            }
        }
        Ok(GemmaChat { engine, tokenizer, stops, sampler: Sampler::new(sampling), system, max_tokens: 1024, ledger: Vec::new(), assistant_open: false })
    }

    pub fn engine(&self) -> &GemmaEngine {
        &self.engine
    }

    pub fn summary(&self) -> String {
        format!("stops {:?} · vocab {}", self.stops, self.tokenizer.get_vocab_size(true))
    }

    pub fn reset(&mut self) -> Result<()> {
        self.engine.reset()?;
        self.ledger.clear();
        self.assistant_open = false;
        Ok(())
    }

    pub fn ledger(&self) -> &[u32] {
        &self.ledger
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        self.tokenizer.decode(ids, true).unwrap_or_default()
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.tokenizer.encode(text, false).map_err(|e| HerbertError::Backend(format!("tokenizer: {e}")))?.get_ids().to_vec())
    }

    /// One turn: the user's text in, the answer streamed to `on_text`.
    pub fn chat(&mut self, user: &str, on_text: &mut dyn FnMut(&str)) -> Result<TurnStats> {
        self.chat_with_images(user, &[], on_text)
    }

    /// One turn with images: each is placed, in order, before the text, as the
    /// processor does (`<|image>` + one `<|image|>` per soft token + `<image|>`).
    pub fn chat_with_images(&mut self, user: &str, images: &[PathBuf], on_text: &mut dyn FnMut(&str)) -> Result<TurnStats> {
        self.chat_with_media(user, images, &[], on_text)
    }

    /// One turn with images, then recordings (`<|audio>` + one `<|audio|>`
    /// per soft token + `<audio|>`), all before the text.
    pub fn chat_with_media(&mut self, user: &str, images: &[PathBuf], audios: &[PathBuf], on_text: &mut dyn FnMut(&str)) -> Result<TurnStats> {
        let mut stats = TurnStats::default();
        let vision = self.engine.config().vision.clone();
        let audio_cfg = self.engine.config().audio.clone();
        let mut prepared = Vec::new();
        let mut recordings = Vec::new();
        let mut markup = String::new();
        if !images.is_empty() {
            let v = vision.as_ref().ok_or_else(|| HerbertError::Config("this checkpoint has no vision tower".into()))?;
            for path in images {
                // Resized and cut on the device (exact integer arithmetic) unless `HERBERT_IMAGE_CPU` is set.
                let host = std::env::var_os("HERBERT_IMAGE_CPU").is_some();
                let p = image::prepare_path_for(path, v.patch_size, v.pooling_kernel_size, crate::vk::gemma::IMAGE_ROWS, v.unified, host)?;
                let soft = p.soft(v.pooling_kernel_size);
                markup.push_str("<|image>");
                markup.push_str(&"<|image|>".repeat(soft));
                markup.push_str("<image|>");
                prepared.push((p, soft));
            }
        }
        if !audios.is_empty() {
            audio_cfg.as_ref().ok_or_else(|| HerbertError::Config("this checkpoint has no audio tower".into()))?;
            for path in audios {
                // The log-mel features on the device unless `HERBERT_AUDIO_CPU_MEL` is set.
                let t0 = Instant::now();
                let p = if std::env::var_os("HERBERT_AUDIO_CPU_MEL").is_some() { audio::prepare(path)? } else { audio::prepare_wave(path)? };
                if std::env::var_os("HERBERT_VK_TIMES").is_some() {
                    eprintln!("[audio] host preparation {:.3} s ({} samples at 16 kHz{})", t0.elapsed().as_secs_f64(), p.samples, if p.native.is_empty() { "" } else { ", resampled on the device" });
                }
                let soft = audio::soft_tokens(p.samples);
                markup.push_str("<|audio>");
                markup.push_str(&"<|audio|>".repeat(soft));
                markup.push_str("<audio|>");
                recordings.push((p, soft));
            }
        }
        let mut text = String::new();
        if self.ledger.is_empty() {
            text.push_str("<bos>");
            if let Some(s) = self.system.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                text.push_str(&format!("<|turn>system\n{s}<turn|>\n"));
            }
        } else if self.assistant_open {
            text.push_str("<turn|>\n");
        }
        text.push_str(&format!("<|turn>user\n{markup}{}<turn|>\n<|turn>model\n", user.trim()));
        let ids = self.encode(&text)?;
        // `HERBERT_VK_PROMPT_IDS=1`: the turn's prompt ids on stderr (against a reference's, `bench/gemma/compare.py`).
        if std::env::var_os("HERBERT_VK_PROMPT_IDS").is_some() {
            eprintln!("[prompt] {}", ids.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
        }
        let started = Instant::now();
        let image_id = vision.as_ref().map(|v| v.image_token_id);
        let audio_id = audio_cfg.as_ref().map(|a| a.audio_token_id);
        let argmax = if prepared.is_empty() && recordings.is_empty() {
            self.engine.prefill(&ids)?
        } else {
            // Text runs go through the decode step; each image group as one
            // block, each recording row by row (the audio is causal).
            let is_media = |t: u32| Some(t) == image_id || Some(t) == audio_id;
            let (mut at, mut image_no, mut audio_no) = (0, 0, 0);
            let mut dump: Vec<f32> = Vec::new();
            while at < ids.len() {
                let mut end = at;
                if is_media(ids[at]) {
                    while end < ids.len() && ids[end] == ids[at] {
                        end += 1;
                    }
                    if Some(ids[at]) == image_id {
                        let (p, soft) = prepared.get(image_no).ok_or_else(|| HerbertError::Backend("more image groups than images".into()))?;
                        if *soft != end - at {
                            return Err(HerbertError::Backend(format!("image {image_no}: {} placeholders for {soft} soft tokens", end - at)));
                        }
                        let t0 = Instant::now();
                        self.engine.encode_prepared(p)?;
                        let t1 = t0.elapsed().as_secs_f64();
                        self.engine.feed_image_rows(*soft)?;
                        if std::env::var_os("HERBERT_VK_TIMES").is_some() {
                            eprintln!("[image] tower {:.3} s, {} soft tokens fed {:.3} s", t1, soft, t0.elapsed().as_secs_f64() - t1);
                        }
                        image_no += 1;
                    } else {
                        let (p, soft) = recordings.get(audio_no).ok_or_else(|| HerbertError::Backend("more audio groups than recordings".into()))?;
                        if *soft != end - at {
                            return Err(HerbertError::Backend(format!("recording {audio_no}: {} placeholders for {soft} soft tokens", end - at)));
                        }
                        let t0 = Instant::now();
                        let got = if !p.native.is_empty() {
                            self.engine.encode_audio_native(&p.native, p.from, p.to, p.samples, p.frames)?
                        } else if p.wave.is_empty() {
                            self.engine.encode_audio(&p.features, p.frames)?
                        } else {
                            self.engine.encode_audio_wave(&p.wave, p.frames)?
                        };
                        if std::env::var_os("HERBERT_VK_TIMES").is_some() {
                            eprintln!("[audio] tower {:.3} s, {} frames, {} soft tokens", t0.elapsed().as_secs_f64(), p.frames, got);
                        }
                        if got != *soft {
                            return Err(HerbertError::Backend(format!("recording {audio_no}: the tower made {got} soft tokens, the processor counts {soft}")));
                        }
                        let dumping = std::env::var_os("HERBERT_VK_AUDIO_FEATS").is_some();
                        let mut done = 0;
                        while done < got {
                            let n = (got - done).min(crate::vk::gemma::IMAGE_ROWS);
                            self.engine.audio_rows_to_image(done, n)?;
                            if dumping {
                                dump.extend(self.engine.image_rows_f32(n)?);
                            }
                            self.engine.feed_audio_rows(n)?;
                            done += n;
                        }
                        if let Some(path) = std::env::var_os("HERBERT_VK_AUDIO_FEATS") {
                            std::fs::write(path, crate::core::bf16::as_bytes(&dump))?;
                        }
                        audio_no += 1;
                    }
                    at = end;
                } else {
                    while end < ids.len() && !is_media(ids[end]) {
                        end += 1;
                    }
                    if end == ids.len() {
                        break;
                    }
                    self.engine.feed_tokens(&ids[at..end])?;
                    at = end;
                }
            }
            self.engine.prefill(&ids[at..])?
        };
        stats.prefill_seconds = started.elapsed().as_secs_f64();
        stats.prompt_tokens = ids.len();
        self.ledger.extend_from_slice(&ids);
        self.assistant_open = true;
        let top = top_from_env();
        let mut step = 0usize;
        show_top(top, step, self.engine.logits());
        let first = self.sampler.choose(argmax, self.engine.logits());
        let mut produced: Vec<u32> = Vec::with_capacity(self.max_tokens);
        let mut detok = DetokenizationFlow::fresh();
        let started = Instant::now();
        if !self.stops.contains(&first) {
            produced.push(first);
            on_text(&detok.push(&self.tokenizer, first));
            let room = self.max_tokens.saturating_sub(1);
            let (sampler, stops, tokenizer) = (&mut self.sampler, &self.stops, &self.tokenizer);
            let fed = self.engine.generate(first, room, &mut |argmax, logits| {
                step += 1;
                show_top(top, step, logits);
                let token = sampler.choose(argmax, logits);
                if stops.contains(&token) {
                    return Ok(None);
                }
                produced.push(token);
                on_text(&detok.push(tokenizer, token));
                Ok(Some(token))
            })?;
            produced.truncate(fed.max(1));
        }
        on_text(&detok.balance(&self.tokenizer));
        stats.decode_seconds = started.elapsed().as_secs_f64();
        stats.generated_tokens = produced.len();
        self.ledger.extend_from_slice(&produced);
        stats.position = self.engine.pos();
        Ok(stats)
    }
}
