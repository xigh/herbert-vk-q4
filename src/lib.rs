//! herbert-vk-bf16 — Qwen3.5 in bf16 on Vulkan, every compute kernel emitted
//! as SPIR-V at start-up.
//!
//! | module  | what it does |
//! |---------|--------------|
//! | `core`  | the model's `config.json`, bf16 conversions, the error type, the sampler |
//! | `model` | the safetensors checkpoint, read into bf16 row-major tensors |
//! | `spv`   | the SPIR-V emitter the kernels are written with |
//! | `vk`    | the Vulkan device, memory, pipelines, the kernels and the engine |
//! | `chat`  | the Qwen3.5 template, tokens, streaming detokenization, the session |
//!
//! Numerical contract, the CPU engine's: weights bf16, activations bf16,
//! accumulators f32, KV cache bf16. Nothing is quantized.

pub mod chat;
pub mod core;
pub mod model;
#[cfg(feature = "serve")]
pub mod serve;
pub mod spv;
pub mod vk;
