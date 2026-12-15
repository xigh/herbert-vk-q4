//! herbert-chat — what every herbert engine (Vulkan, CUDA, Metal, the CPU's JIT) shares about a model, whatever its device:
//!
//! | module     | what it does |
//! |------------|--------------|
//! | `family`   | Gemma 4 or Qwen3.5: the tokens that end a turn, the parser of the answer, the thinking default |
//! | `template` | the checkpoint's own chat template (jinja), as llama-server renders it |
//! | `gemma`    | Gemma 4's answer split into content, thinking and tool calls |
//! | `textcall` | a tool call Gemma 4 wrote as text, without its tokens, recovered when it ends the turn |
//! | `qwen`     | Qwen3.5's, the same |
//! | `detok`    | the streaming detokenization |
//! | `toolcall` | the request's tools as a grammar over the logits: a call well formed, opened when required, not written in text |
//! | `sampler`  | temperature, top-k, top-p, min-p, the penalties |
//! | `half16`   | the engine's 16-bit format (bf16, or f16 with `f16`), the logits' |
//! | `progress` | how far a load has gone, for a server that answers while its model loads |
//!
//! The engines came with a copy each; herbert-vk-q4's were taken as they were.

pub mod detok;
pub mod error;
pub mod family;
pub mod gemma;
pub mod half16;
pub mod lfm3_image;
pub mod progress;
pub mod qwen;
pub mod sampler;
pub mod template;
pub mod textcall;
pub mod toolcall;

pub use error::{Error, Result};
pub use family::{Dialect, Family, Parser};
pub use template::Template;

/// A piece of the answer, as it streams.
#[derive(Debug, Clone, PartialEq)]
pub enum Piece {
    Content(String),
    Reasoning(String),
    ToolCall { name: String, arguments: String },
    /// A call the model wrote as text instead of emitting it with its tokens (`textcall`), read at the end of the turn:
    /// `text` is what it wrote, held back from the content.
    RecoveredCall { name: String, arguments: String, text: String },
}
