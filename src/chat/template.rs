//! The Qwen3.5 chat template, rendered turn by turn — the strings of
//! herbert-jit-bf16's `chat/template.rs` byte for byte, without the tools.

/// `<|im_start|>system\n…<|im_end|>\n`, nothing without a system text.
pub fn system_message(system: Option<&str>) -> String {
    match system.map(str::trim).filter(|s| !s.is_empty()) {
        None => String::new(),
        Some(text) => format!("<|im_start|>system\n{text}<|im_end|>\n"),
    }
}

pub fn user_turn(text: &str) -> String {
    format!("<|im_start|>user\n{}<|im_end|>\n", text.trim())
}

/// The assistant header: thinking open, or an empty thinking block.
pub fn assistant_header(think: bool) -> String {
    if think {
        "<|im_start|>assistant\n<think>\n".to_string()
    } else {
        "<|im_start|>assistant\n<think>\n\n</think>\n\n".to_string()
    }
}

/// Qwen4's template (`tokenizer-compat/chat_template.jinja`): a first system turn that sets the reasoning effort (`high`
/// with thinking, `off` without), then the caller's system text as a turn of its own.
pub fn qwen4_system(system: Option<&str>, think: bool) -> String {
    let mut s = format!("<|im_start|>system\nReasoning effort is set to {}.<|im_end|>\n", if think { "high" } else { "off" });
    if let Some(text) = system.map(str::trim).filter(|t| !t.is_empty()) {
        s.push_str(&format!("<|im_start|>system\n{text}<|im_end|>\n"));
    }
    s
}

/// Qwen4's assistant header: `<think>` open, or closed at once (`<think></think>`, no newlines).
pub fn qwen4_assistant_header(think: bool) -> String {
    if think {
        "<|im_start|>assistant\n<think>".to_string()
    } else {
        "<|im_start|>assistant\n<think></think>".to_string()
    }
}
