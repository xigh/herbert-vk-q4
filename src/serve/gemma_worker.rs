//! The Gemma-4 counterpart of `worker::Worker`: the `<|turn>` template over the
//! request's messages, the stop rule of `GemmaChat`, one text block (the model
//! is served without thinking), the same counting of `max_tokens`.

use crate::chat::detok::DetokenizationFlow;
use crate::core::error::{HerbertError, Result};
use crate::core::sampler::{Sampler, Sampling};
use crate::serve::sse::SsePayload;
use crate::serve::types::MessagesRequest;
use crate::serve::worker::Job;
use crate::vk::gemma::GemmaEngine;
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;

pub struct GemmaWorker {
    engine: GemmaEngine,
    tokenizer: Tokenizer,
    stops: Vec<u32>,
    model: String,
    /// The engine copies the logits to the host: needed to sample.
    pub logits: bool,
}

impl GemmaWorker {
    pub fn new(engine: GemmaEngine, model_dir: &Path, model: String) -> Result<GemmaWorker> {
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
        Ok(GemmaWorker { engine, tokenizer, stops, model, logits: false })
    }

    pub fn summary(&self) -> String {
        format!("gemma-4 · stops {:?} · vocab {}", self.stops, self.tokenizer.get_vocab_size(true))
    }

    fn prompt(&self, req: &MessagesRequest) -> String {
        let mut text = String::from("<bos>");
        if let Some(s) = req.system.as_ref().map(|s| s.text()) {
            let s = s.trim();
            if !s.is_empty() {
                text.push_str(&format!("<|turn>system\n{s}<turn|>\n"));
            }
        }
        for m in &req.messages {
            let role = if m.role == "assistant" { "model" } else { "user" };
            text.push_str(&format!("<|turn>{role}\n{}<turn|>\n", m.content.text().trim()));
        }
        text.push_str("<|turn>model\n");
        text
    }

    pub fn serve(&mut self, job: Job) {
        if let Err(e) = self.answer(&job) {
            eprintln!("[request {}] error: {e}", job.id);
            let _ = job.tx.blocking_send(SsePayload::Error { message: e.to_string() });
        }
    }

    fn answer(&mut self, job: &Job) -> Result<()> {
        let req = &job.req;
        let sampling = match req.temperature {
            Some(t) if t > 0.0 => {
                if !self.logits {
                    return Err(HerbertError::Backend("sampling needs the server started with --logits".to_string()));
                }
                let mut s = Sampling::greedy();
                s.temperature = t;
                s.top_k = req.top_k.unwrap_or(64);
                s.top_p = req.top_p.unwrap_or(0.95);
                s
            }
            _ => Sampling::greedy(),
        };
        let ids = self
            .tokenizer
            .encode(self.prompt(req).as_str(), false)
            .map_err(|e| HerbertError::Backend(format!("tokenizer: {e}")))?
            .get_ids()
            .to_vec();
        self.engine.reset()?;
        let tx = &job.tx;
        let _ = tx.blocking_send(SsePayload::MessageStart { msg_id: job.id.clone(), model: self.model.clone(), input_tokens: ids.len() });

        let started = Instant::now();
        let argmax = self.engine.prefill(&ids)?;
        let prefill_seconds = started.elapsed().as_secs_f64();
        let mut sampler = Sampler::new(sampling);
        let first = sampler.choose(argmax, self.engine.logits());

        let mut flow = DetokenizationFlow::fresh();
        let mut open = false;
        let send_text = |flow: &mut DetokenizationFlow, tokenizer: &Tokenizer, id: u32, open: &mut bool| {
            if !*open {
                let _ = tx.blocking_send(SsePayload::ContentBlockStart { index: 0, block_type: "text" });
                *open = true;
            }
            let text = flow.push(tokenizer, id);
            if !text.is_empty() {
                let _ = tx.blocking_send(SsePayload::TextDelta { index: 0, text });
            }
        };
        let started = Instant::now();
        let mut produced = 0usize;
        let mut stop = "max_tokens";
        if self.stops.contains(&first) || req.max_tokens == 0 {
            stop = "end_turn";
        } else {
            produced = 1;
            send_text(&mut flow, &self.tokenizer, first, &mut open);
            let room = req.max_tokens - 1;
            let (stops, tokenizer) = (&self.stops, &self.tokenizer);
            self.engine.generate(first, room, &mut |argmax, logits| {
                let token = sampler.choose(argmax, logits);
                if stops.contains(&token) {
                    stop = "end_turn";
                    return Ok(None);
                }
                if tx.is_closed() {
                    stop = "client_disconnect";
                    return Ok(None);
                }
                produced += 1;
                send_text(&mut flow, tokenizer, token, &mut open);
                Ok(Some(token))
            })?;
        }
        let decode_seconds = started.elapsed().as_secs_f64();
        if !open {
            let _ = tx.blocking_send(SsePayload::ContentBlockStart { index: 0, block_type: "text" });
        }
        let rest = flow.balance(&self.tokenizer);
        if !rest.is_empty() {
            let _ = tx.blocking_send(SsePayload::TextDelta { index: 0, text: rest });
        }
        let _ = tx.blocking_send(SsePayload::ContentBlockStop { index: 0 });
        let _ = tx.blocking_send(SsePayload::MessageDelta { stop_reason: if stop == "max_tokens" { "max_tokens" } else { "end_turn" }, output_tokens: produced });
        let _ = tx.blocking_send(SsePayload::MessageStop);
        eprintln!(
            "[request {}] {} prompt tokens in {:.4} s ({:.1} tok/s) · {} generated in {:.3} s ({:.2} tok/s after the first) · {}",
            job.id,
            ids.len(),
            prefill_seconds,
            ids.len() as f64 / prefill_seconds.max(1e-9),
            produced,
            decode_seconds,
            produced.saturating_sub(1) as f64 / decode_seconds.max(1e-9),
            stop
        );
        Ok(())
    }
}
