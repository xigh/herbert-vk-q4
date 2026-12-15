//! herbert-vk-llama-serve's engines behind herbert-serve (llama-server's HTTP API, which the four engines share): Gemma 4's
//! (`GemmaEngine`: its K/V cut back to any position, a side state, its K/V on disk, keep-warm, a device that can be lost)
//! and Qwen3.5's (`Qwen`: the DeltaNet's state is not cut back, it is kept in snapshots, `--snapshots`, and the K/V caches in
//! lanes, `--lanes`: a request starts from the longest of them its prompt extends; keep-warm, a device that can be lost).

use crate::vk::engine::Engine;
use crate::chat::{audio, image};
use crate::vk::gemma::{GemmaEngine, IMAGE_ROWS};
use herbert_serve::backend::Result;
use herbert_serve::qwen3::{self, Head};
use herbert_serve::{Audio, Backend, Vision};

impl Backend for GemmaEngine {
    fn capacity(&self) -> usize {
        GemmaEngine::capacity(self)
    }
    fn pos(&self) -> usize {
        GemmaEngine::pos(self)
    }
    // An empty conversation is the K/V cut back to nothing.
    fn reset(&mut self) -> Result<()> {
        GemmaEngine::truncate(self, 0).map_err(|e| e.to_string())
    }
    fn prefill_until(&mut self, ids: &[u32], stop: &mut dyn FnMut() -> bool) -> Result<Option<u32>> {
        GemmaEngine::prefill_until(self, ids, stop).map_err(|e| e.to_string())
    }
    fn generate(&mut self, first: u32, max_steps: usize, f: &mut dyn FnMut(u32, &[u16]) -> Option<u32>) -> Result<usize> {
        GemmaEngine::generate(self, first, max_steps, &mut |argmax, logits| Ok(f(argmax, logits))).map_err(|e| e.to_string())
    }
    fn logits(&self) -> &[u16] {
        GemmaEngine::logits(self)
    }
    fn eos(&self) -> Vec<u32> {
        self.config().eos.clone()
    }
    fn vision(&self) -> Option<Vision> {
        self.config().vision.as_ref().map(|v| Vision { patch: v.patch_size, pool: v.pooling_kernel_size, max_soft: IMAGE_ROWS })
    }
    // As herbert-vk-chat feeds an image (`chat/gemma.rs`): resized and cut on the device unless `HERBERT_IMAGE_CPU` is set,
    // the tower (or 12B's encoder-free embedder), its soft tokens fed as one block.
    fn prefill_image(&mut self, rgb: &[u8], h: usize, w: usize, soft: usize) -> Result<()> {
        let v = self.config().vision.clone().ok_or("this checkpoint has no vision tower")?;
        let host = std::env::var_os("HERBERT_IMAGE_CPU").is_some();
        let p = image::prepare_for(rgb.to_vec(), h, w, v.patch_size, v.pooling_kernel_size, IMAGE_ROWS, v.unified, host).map_err(|e| e.to_string())?;
        let got = self.encode_prepared(&p).map_err(|e| e.to_string())?;
        if got != soft {
            return Err(format!("the tower made {got} soft tokens, the server counted {soft}"));
        }
        self.feed_image_rows(soft).map_err(|e| e.to_string())
    }
    // E2B, E4B: the conformer's framing; 12B: one soft token per chunk of raw samples (`gemma4_unified_audio`).
    fn audio(&self) -> Option<Audio> {
        if !self.has_audio() {
            return None;
        }
        Some(match &self.config().audio_unified {
            Some(u) => Audio { framing: herbert_serve::AudioFraming::Chunks(u.samples), ..Audio::GEMMA4 },
            None => Audio::GEMMA4,
        })
    }
    // As herbert-vk-chat feeds a recording (`chat/gemma.rs`): the log-mel frames on the device from the 16 kHz waveform
    // (on the host with `HERBERT_AUDIO_CPU_MEL`), the tower, its soft tokens projected and fed causally by blocks of
    // `IMAGE_ROWS`. 12B: its encoder-free embedder over the raw chunks, fed the same way.
    fn prefill_audio(&mut self, wave: &[f32], soft: usize) -> Result<()> {
        let t = std::time::Instant::now();
        if self.config().audio_unified.is_some() {
            let dump = std::env::var_os("HERBERT_VK_AUDIO_FEATS");
            let mut feats = Vec::new();
            let got = self.prefill_audio_unified(wave, dump.is_some().then_some(&mut feats)).map_err(|e| e.to_string())?;
            if let Some(path) = dump {
                std::fs::write(path, crate::core::bf16::as_bytes(&feats)).map_err(|e| e.to_string())?;
            }
            if got != soft {
                return Err(format!("the embedder made {got} soft tokens, the server counted {soft}"));
            }
            eprintln!("[audio] {:.2} s → {soft} soft tokens (encoder-free): embedded and fed in {:.1} ms", wave.len() as f64 / 16_000.0, t.elapsed().as_secs_f64() * 1e3);
            return Ok(());
        }
        let got = if std::env::var_os("HERBERT_AUDIO_CPU_MEL").is_some() {
            let p = audio::log_mel(wave).map_err(|e| e.to_string())?;
            self.encode_audio(&p.features, p.frames)
        } else {
            let frames = (wave.len() + 160).checked_sub(321).ok_or("the recording is too short: under 20 ms")? / 160 + 1;
            self.encode_audio_wave(wave, frames)
        }
        .map_err(|e| e.to_string())?;
        if got != soft {
            return Err(format!("the tower made {got} soft tokens, the server counted {soft}"));
        }
        let t_tower = t.elapsed().as_secs_f64();
        let dump = std::env::var_os("HERBERT_VK_AUDIO_FEATS");
        let mut feats: Vec<f32> = Vec::new();
        let mut done = 0;
        while done < got {
            let n = (got - done).min(IMAGE_ROWS);
            self.audio_rows_to_image(done, n).map_err(|e| e.to_string())?;
            if dump.is_some() {
                feats.extend(self.image_rows_f32(n).map_err(|e| e.to_string())?);
            }
            self.feed_audio_rows(n).map_err(|e| e.to_string())?;
            done += n;
        }
        if let Some(path) = dump {
            std::fs::write(path, crate::core::bf16::as_bytes(&feats)).map_err(|e| e.to_string())?;
        }
        eprintln!("[audio] {:.2} s → {soft} soft tokens: tower {:.1} ms, fed {:.1} ms", wave.len() as f64 / 16_000.0, t_tower * 1e3, (t.elapsed().as_secs_f64() - t_tower) * 1e3);
        Ok(())
    }
    fn can_truncate(&self) -> bool {
        true
    }
    fn truncate(&mut self, pos: usize) -> Result<usize> {
        GemmaEngine::truncate(self, pos).map(|()| pos).map_err(|e| e.to_string())
    }
    fn block_align(&self) -> usize {
        GemmaEngine::block_align(self)
    }
    fn check_device(&self) -> Result<()> {
        GemmaEngine::check_device(self).map_err(|e| e.to_string())
    }
    fn device_lost(&self) -> bool {
        crate::vk::context::device_lost()
    }
    fn keep_warm(&mut self) -> Result<Option<(f64, usize, f64)>> {
        GemmaEngine::keep_warm(self).map_err(|e| e.to_string())
    }
    fn side_slots(&self) -> usize {
        GemmaEngine::side_slots(self)
    }
    fn side_valid(&self) -> bool {
        GemmaEngine::side_valid(self)
    }
    fn side_save(&mut self) -> Result<usize> {
        GemmaEngine::side_save(self).map_err(|e| e.to_string())
    }
    fn side_swap(&mut self) -> Result<usize> {
        GemmaEngine::side_swap(self).map_err(|e| e.to_string())
    }
    fn kv_fingerprint(&self) -> Option<String> {
        GemmaEngine::kv_fingerprint(self)
    }
    fn kv_save(&mut self, n: usize) -> Result<Vec<u8>> {
        GemmaEngine::kv_save(self, n).map_err(|e| e.to_string())
    }
    fn kv_load(&mut self, n: usize, bytes: &[u8]) -> Result<()> {
        GemmaEngine::kv_load(self, n, bytes).map_err(|e| e.to_string())
    }
}

/// Qwen3.5's engine and the snapshots the server may take of it (allocated on first use); `head`: a Qwen3 embedding model
/// or reranker read from the last token's hidden state (herbert-serve's `qwen3.rs`), else the logits.
pub struct Qwen {
    pub engine: Engine,
    pub snapshots: usize,
    pub head: Head,
    /// An encoder's inputs one by one even where the engine batches them (`--tune emb.batch=1`).
    pub one_by_one: bool,
}

impl Qwen {
    /// The hidden state of the last of `ids` after the final norm, fed from an empty conversation.
    fn hidden_of(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.engine.rewind().map_err(|e| e.to_string())?;
        self.engine.prefill(ids).map_err(|e| e.to_string())?;
        Ok(qwen3::widen(&self.engine.final_hidden().map_err(|e| e.to_string())?))
    }
}

impl Qwen {
    /// [`Qwen::hidden_of`] of each input: several in one block when the engine runs them so (`Engine::prefill_inputs`, as many
    /// as fit its rows; `--tune emb.batch=1` one by one), else one after another.
    fn hiddens_of(&mut self, inputs: &[&[u32]]) -> Result<Vec<Vec<f32>>> {
        if !self.engine.batches_inputs() || self.one_by_one {
            return inputs.iter().map(|ids| self.hidden_of(ids)).collect();
        }
        let rows = self.engine.inputs_rows();
        let mut out = Vec::with_capacity(inputs.len());
        let mut i = 0;
        while i < inputs.len() {
            let (mut m, mut j) = (0, i);
            while j < inputs.len() && m + inputs[j].len() <= rows {
                m += inputs[j].len();
                j += 1;
            }
            if j == i {
                // An input longer than a block: alone, by blocks.
                out.push(self.hidden_of(inputs[i])?);
                i += 1;
                continue;
            }
            let ids: Vec<u32> = inputs[i..j].iter().flat_map(|x| x.iter().copied()).collect();
            let lens: Vec<usize> = inputs[i..j].iter().map(|x| x.len()).collect();
            let hs = self.engine.prefill_inputs(&ids, &lens).map_err(|e| e.to_string())?;
            out.extend(hs.iter().map(|h| qwen3::widen(h)));
            i = j;
        }
        Ok(out)
    }
}

impl Backend for Qwen {
    fn capacity(&self) -> usize {
        self.engine.capacity()
    }
    fn pos(&self) -> usize {
        self.engine.pos()
    }
    // An empty conversation in the current lane: its K/V caches and the DeltaNet's states zeroed.
    fn reset(&mut self) -> Result<()> {
        self.engine.reset().map_err(|e| e.to_string())
    }
    fn prefill_until(&mut self, ids: &[u32], stop: &mut dyn FnMut() -> bool) -> Result<Option<u32>> {
        self.engine.prefill_until(ids, stop).map_err(|e| e.to_string())
    }
    // Qwen4 with its MTP (`--tune mtp.draft=1`): the drafts verified with the decode's own kernels (the tokens `f` returns,
    // the same as one at a time), adaptive by measured time.
    fn generate(&mut self, first: u32, max_steps: usize, f: &mut dyn FnMut(u32, &[u16]) -> Option<u32>) -> Result<usize> {
        if self.engine.mtp_on() {
            let t = std::time::Instant::now();
            let fed = self.engine.generate_adaptive(first, max_steps, &mut |argmax, logits| Ok(f(argmax, logits))).map_err(|e| e.to_string())?;
            if let Some(st) = self.engine.mtp_stats_take() {
                eprintln!(
                    "[mtp] {fed} tokens in {:.2} s: {} verifications, drafts accepted {}/{} ({:.1} %), {} rollbacks; verify {:.2} s (n-gram rows {:.3} s), MTP {:.2} s",
                    t.elapsed().as_secs_f64(),
                    st.cycles,
                    st.accepted,
                    st.proposed,
                    100.0 * st.accepted as f64 / st.proposed.max(1) as f64,
                    st.rollbacks,
                    st.verify_s,
                    st.feed_s,
                    st.mtp_s
                );
            }
            return Ok(fed);
        }
        self.engine.generate(first, max_steps, &mut |argmax, logits| Ok(f(argmax, logits))).map_err(|e| e.to_string())
    }
    fn logits(&self) -> &[u16] {
        self.engine.logits()
    }
    // LFM3-VL: its tower (`vk/lfm3_vision.rs`), `smart_resize`'s count, the soft tokens fed as causal positions.
    fn vision(&self) -> Option<Vision> {
        self.engine.vision().map(|(patch, pool, max_soft)| Vision { patch, pool, max_soft })
    }
    fn image_soft_tokens(&self, h: usize, w: usize) -> Option<std::result::Result<usize, String>> {
        self.engine.image_soft_tokens(h, w)
    }
    fn prefill_image(&mut self, rgb: &[u8], h: usize, w: usize, soft: usize) -> Result<()> {
        self.engine.prefill_image(rgb, h, w, soft).map_err(|e| e.to_string())
    }
    fn embed(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        match self.head {
            Head::Embedding { .. } => self.hidden_of(ids),
            _ => Err("this model gives no embedding".into()),
        }
    }
    fn embedding_dim(&self) -> Option<usize> {
        self.head.embedding_dim()
    }
    // The inputs by blocks (`hiddens_of`), without the server's reset between them.
    fn embed_batch(&mut self, inputs: &[&[u32]]) -> Result<Vec<Vec<f32>>> {
        if !matches!(self.head, Head::Embedding { .. }) {
            return Err("this model gives no embedding".into());
        }
        self.hiddens_of(inputs)
    }
    fn score_batch(&mut self, inputs: &[&[u32]]) -> Result<Vec<f32>> {
        if !matches!(self.head, Head::Reranker(_)) {
            return Err("this model is not a reranker".into());
        }
        let hs = self.hiddens_of(inputs)?;
        let Head::Reranker(r) = &self.head else { unreachable!() };
        Ok(hs.iter().map(|h| r.score(h)).collect())
    }
    fn score(&mut self, ids: &[u32]) -> Result<f32> {
        if !matches!(self.head, Head::Reranker(_)) {
            return Err("this model is not a reranker".into());
        }
        let h = self.hidden_of(ids)?;
        let Head::Reranker(r) = &self.head else { unreachable!() };
        Ok(r.score(&h))
    }
    fn check_device(&self) -> Result<()> {
        self.engine.check_device().map_err(|e| e.to_string())
    }
    fn device_lost(&self) -> bool {
        crate::vk::context::device_lost()
    }
    fn keep_warm(&mut self) -> Result<Option<(f64, usize, f64)>> {
        self.engine.keep_warm().map_err(|e| e.to_string())
    }
    // The snapshots taken in a prompt cut to it: the prompt fed by segments gives the bits of one call.
    fn block_align(&self) -> usize {
        self.engine.block_align()
    }
    fn snapshot_slots(&self) -> usize {
        self.snapshots
    }
    fn snapshot_bytes(&self) -> usize {
        self.engine.snapshot_bytes()
    }
    fn snapshot(&mut self, slot: usize) -> Result<()> {
        eprintln!("[snapshot] slot {slot} at position {}", self.engine.pos());
        self.engine.snapshot(slot).map_err(|e| e.to_string())
    }
    fn restore(&mut self, slot: usize) -> Result<usize> {
        self.engine.restore(slot).map_err(|e| e.to_string())
    }
    fn lanes(&self) -> usize {
        self.engine.lanes()
    }
    fn lane(&self) -> usize {
        self.engine.lane()
    }
    fn set_lane(&mut self, l: usize) -> Result<()> {
        self.engine.set_lane(l).map_err(|e| e.to_string())
    }
}

/// EmbeddingGemma 2's encoder: `/v1/embeddings` of text, images and recordings; no chat (no head, no K/V kept).
impl Backend for crate::vk::gemma::embed::EmbedEngine {
    fn capacity(&self) -> usize {
        crate::vk::gemma::embed::EmbedEngine::capacity(self)
    }
    fn pos(&self) -> usize {
        0
    }
    fn reset(&mut self) -> Result<()> {
        Ok(())
    }
    fn prefill_until(&mut self, _ids: &[u32], _stop: &mut dyn FnMut() -> bool) -> Result<Option<u32>> {
        Err("an embedding model: /v1/embeddings only".into())
    }
    fn generate(&mut self, _first: u32, _max_steps: usize, _f: &mut dyn FnMut(u32, &[u16]) -> Option<u32>) -> Result<usize> {
        Err("an embedding model: /v1/embeddings only".into())
    }
    fn logits(&self) -> &[u16] {
        &[]
    }
    fn eos(&self) -> Vec<u32> {
        self.config().eos.clone()
    }
    fn embedding_dim(&self) -> Option<usize> {
        Some(crate::vk::gemma::embed::EmbedEngine::embedding_dim(self))
    }
    fn embed(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        crate::vk::gemma::embed::EmbedEngine::embed(self, ids, &[]).map_err(|e| e.to_string())
    }
    // The inputs of a request of text through the layers together (`emb.batch`, `emb.rows`).
    fn embed_batch(&mut self, inputs: &[&[u32]]) -> Result<Vec<Vec<f32>>> {
        crate::vk::gemma::embed::EmbedEngine::embed_batch(self, inputs).map_err(|e| e.to_string())
    }
    fn embed_media(&mut self, ids: &[u32], media: &[herbert_serve::Medium]) -> Result<Vec<f32>> {
        use crate::vk::gemma::embed::Medium as M;
        let waves: Vec<Option<(Vec<f32>, usize)>> = media
            .iter()
            .map(|m| match m {
                herbert_serve::Medium::Audio(bytes) => crate::chat::audio::read_wav_bytes(bytes, "input_audio").map(Some).map_err(|e| e.to_string()),
                herbert_serve::Medium::Image(_) => Ok(None),
            })
            .collect::<Result<_>>()?;
        let ms: Vec<M> = media
            .iter()
            .zip(&waves)
            .map(|(m, w)| match (m, w) {
                (herbert_serve::Medium::Image(im), _) => M::Image { rgb: &im.rgb, h: im.h, w: im.w },
                (_, Some((wave, rate))) => M::Audio { wave, rate: *rate },
                (_, None) => unreachable!(),
            })
            .collect();
        crate::vk::gemma::embed::EmbedEngine::embed(self, ids, &ms).map_err(|e| e.to_string())
    }
    fn embed_media_kinds(&self) -> (bool, bool) {
        (self.config().vision.is_some(), self.config().audio.is_some())
    }
}

/// XLM-RoBERTa's encoder (bge-m3, bge-reranker-v2-m3): `/v1/embeddings` or `/v1/rerank`, no chat (an encoder generates
/// nothing: the server loads it without a chat template); a request's inputs go through the layers together.
impl Backend for crate::vk::xlmr::XlmrEngine {
    fn capacity(&self) -> usize {
        crate::vk::xlmr::XlmrEngine::capacity(self)
    }
    fn pos(&self) -> usize {
        0
    }
    // No state between two inputs: every one is encoded whole.
    fn reset(&mut self) -> Result<()> {
        Ok(())
    }
    fn prefill_until(&mut self, _ids: &[u32], _stop: &mut dyn FnMut() -> bool) -> Result<Option<u32>> {
        Err(XLMR_NO_CHAT.into())
    }
    fn generate(&mut self, _first: u32, _max_steps: usize, _f: &mut dyn FnMut(u32, &[u16]) -> Option<u32>) -> Result<usize> {
        Err(XLMR_NO_CHAT.into())
    }
    fn logits(&self) -> &[u16] {
        &[]
    }
    fn embedding_dim(&self) -> Option<usize> {
        crate::vk::xlmr::XlmrEngine::embedding_dim(self)
    }
    fn embed(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        Ok(self.embed_batch(&[ids])?.remove(0))
    }
    fn embed_batch(&mut self, inputs: &[&[u32]]) -> Result<Vec<Vec<f32>>> {
        if self.embedding_dim().is_none() {
            return Err("a reranker gives no embedding".into());
        }
        self.encode_cls(inputs).map_err(|e| e.to_string())
    }
    fn score(&mut self, ids: &[u32]) -> Result<f32> {
        Ok(self.score_batch(&[ids])?[0])
    }
    fn score_batch(&mut self, inputs: &[&[u32]]) -> Result<Vec<f32>> {
        self.scores(inputs).map_err(|e| e.to_string())
    }
    fn check_device(&self) -> Result<()> {
        crate::vk::xlmr::XlmrEngine::check_device(self).map_err(|e| e.to_string())
    }
    fn device_lost(&self) -> bool {
        crate::vk::context::device_lost()
    }
}

const XLMR_NO_CHAT: &str = "an encoder (XLM-RoBERTa) generates nothing: /v1/embeddings or /v1/rerank";
