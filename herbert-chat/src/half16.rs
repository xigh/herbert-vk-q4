//! The engine's 16-bit format: bf16, or IEEE f16 with the `f16` feature (the engine's own `f16` feature turns it on),
//! or as an engine that picks it at load sets it ([`set_f16`], before any conversion).
//!
//! The logits the sampler reads are in it. The conversions are the kernels' (`spv::Kernel::half_to_f`, `f_to_half` in
//! herbert-vk-q4): exact widening, rounding to nearest even.

use std::sync::atomic::{AtomicBool, Ordering};

/// The `f16` feature: the format of the build, the default of [`f16`].
pub const F16: bool = cfg!(feature = "f16");

/// The build's format's name, for the logs ([`name`]: the format in use).
pub const NAME: &str = if F16 { "f16" } else { "bf16" };

static F16_NOW: AtomicBool = AtomicBool::new(F16);

/// The format in use: f16 (`true`) or bf16.
#[inline(always)]
pub fn f16() -> bool {
    F16_NOW.load(Ordering::Relaxed)
}

/// Sets the format in use, at start, before the first conversion.
pub fn set_f16(on: bool) {
    F16_NOW.store(on, Ordering::Relaxed);
}

/// The name of the format in use.
pub fn name() -> &'static str {
    if f16() { "f16" } else { "bf16" }
}

/// Largest finite f16.
pub const F16_MAX: f32 = 65504.0;
/// Smallest normal f16 (2^-14): below it, the subnormals.
pub const F16_MIN_NORMAL: f32 = 6.103_515_6e-5;

/// bf16 → f32, exact.
#[inline(always)]
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// f32 → bf16, round to nearest even (`f32_to_bf16` of herbert-jit-bf16, bit for bit).
#[inline(always)]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let round_bit = (bits >> 15) & 1;
    let sticky = bits & 0x7FFF;
    let mut result = bits >> 16;
    if round_bit == 1 && (sticky != 0 || lsb == 1) {
        result += 1;
    }
    result as u16
}

/// Exact widening.
#[inline(always)]
pub fn to_f32(h: u16) -> f32 {
    if f16() {
        half::f16::from_bits(h).to_f32()
    } else {
        bf16_to_f32(h)
    }
}

/// Round to nearest even.
#[inline(always)]
pub fn from_f32(v: f32) -> u16 {
    if f16() {
        half::f16::from_f32(v).to_bits()
    } else {
        f32_to_bf16(v)
    }
}
