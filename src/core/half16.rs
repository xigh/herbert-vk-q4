//! The engine's 16-bit format: bf16, or IEEE f16 with the `f16` feature (herbert-chat's `half16`, which the sampler reads
//! the logits with; the feature turns on its `f16`).
//!
//! Everything the device keeps in 16 bits uses it: the weights, the 16-bit
//! activations and states, the KV cache, the logits. The host converts with
//! these two functions, exactly as the kernels do (`spv::Kernel::half_to_f`,
//! `f_to_half`): exact widening, rounding to nearest even.

pub use herbert_chat::half16::{from_f32, to_f32, F16, F16_MAX, F16_MIN_NORMAL, NAME};
