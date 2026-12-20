//! Everything Vulkan: the device, its memory, the pipelines, the emitted
//! kernels, the engine that chains them, the probe, and the definitions they
//! share (`types`).

pub mod context;
pub mod dntc;
pub mod embgemma_kernels;
pub mod engine;
pub mod ext;
pub mod fatc;
mod kv8;
pub mod gemma;
pub mod gemmcache;
pub mod gemma_cm2;
pub mod gemma_fatc;
pub mod gemma_kernels;
pub mod gemma_rows_kernels;
pub mod moe_kernels;
pub mod olala;
pub mod olala_kernels;
#[cfg(test)]
mod olala_tests;
pub mod tunecache;
pub mod gemma_audio_kernels;
pub mod gemma_vision_kernels;
pub mod kernels;
pub mod lfm3_vision;
pub mod lfm3_vision_kernels;
pub mod memory;
pub mod pipeline;
pub mod prefill;
mod q36_wmma;
pub mod q4cache;
pub mod quant;
pub mod qwen4;
pub mod ngram8;
pub mod ngramq;
pub mod qwen4_kernels;
pub mod qsa_kernels;
pub mod probe;
pub mod profwork;
pub mod tuning;
pub mod types;
pub mod xlmr;
pub mod xlmr_kernels;

pub mod gpt_oss;
pub mod gpt_oss_engine;
pub mod gpt_oss_dense;
pub mod gpt_oss_flash;
pub mod gpt_oss_split;
pub mod gpt_oss_decode;
pub mod nemochonk;

mod qwen4_expert8;
