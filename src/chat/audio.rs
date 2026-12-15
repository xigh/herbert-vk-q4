//! A recording as the Gemma-4 feature extractor prepares it: mono, 16 kHz,
//! at most 30 s, left-padded by half a frame, cut in 20 ms frames every 10 ms
//! (periodic Hann window, 512-point FFT), the magnitude through 128 HTK mel
//! filters, `ln(mel + 0.001)`, then bf16 (the conv's input dtype).
//!
//! Only real frames exist here — the extractor pads the samples to a multiple
//! of 128 and masks the padding, which leaves the same frames and, through the
//! tower, the same soft tokens.

use crate::core::bf16::Bf16;
use crate::core::half16::from_f32 as f32_to_half;
use crate::core::error::{HerbertError, Result};
use std::path::Path;

pub const SAMPLE_RATE: usize = 16_000;
/// The extractor's `max_length`: 30 s.
pub const MAX_SAMPLES: usize = 480_000;
/// Samples at the file's own rate the device's resampling can take (up to 192 kHz for 30 s).
pub const MAX_NATIVE: usize = 6_000_000;

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}
const FRAME: usize = 320;
const HOP: usize = 160;
const FFT: usize = 512;
pub const MELS: usize = 128;

pub struct Prepared {
    /// `[frames][128]`; empty when the device makes them from `wave`.
    pub features: Vec<Bf16>,
    /// The 16 kHz waveform (at most 30 s) when the log-mel features are made on the device.
    pub wave: Vec<f32>,
    /// The samples at the file's own rate when the device resamples them (`from / to`, reduced, towards 16 kHz); empty otherwise.
    pub native: Vec<f32>,
    pub from: u32,
    pub to: u32,
    pub frames: usize,
    /// 16 kHz samples the features were cut from (after the 30 s cap).
    pub samples: usize,
}

fn bad(msg: impl Into<String>) -> HerbertError {
    HerbertError::Backend(msg.into())
}

/// Samples of a RIFF/WAVE file (PCM 8/16/24/32 or float 32), channels averaged.
pub fn read_wav(path: &Path) -> Result<(Vec<f32>, usize)> {
    read_wav_bytes(&std::fs::read(path)?, &path.display().to_string())
}

/// [`read_wav`] of a file's bytes, `name` in the errors.
pub fn read_wav_bytes(b: &[u8], name: &str) -> Result<(Vec<f32>, usize)> {
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err(bad(format!("{name}: not a RIFF/WAVE file (convert it: ffmpeg -i in -ar 16000 -ac 1 out.wav)")));
    }
    let (mut at, mut fmt, mut data) = (12usize, None, None);
    while at + 8 <= b.len() {
        let id = &b[at..at + 4];
        let len = u32::from_le_bytes([b[at + 4], b[at + 5], b[at + 6], b[at + 7]]) as usize;
        let body = at + 8;
        let end = (body + len).min(b.len());
        if id == b"fmt " && end - body >= 16 {
            let u16at = |o: usize| u16::from_le_bytes([b[body + o], b[body + o + 1]]);
            let mut tag = u16at(0);
            if tag == 0xFFFE && end - body >= 26 {
                tag = u16at(24); // WAVE_FORMAT_EXTENSIBLE: the sub-format's leading tag
            }
            let rate = u32::from_le_bytes([b[body + 4], b[body + 5], b[body + 6], b[body + 7]]) as usize;
            fmt = Some((tag, u16at(2) as usize, rate, u16at(14) as usize));
        } else if id == b"data" {
            data = Some(&b[body..end]);
        }
        at = body + len + (len & 1);
    }
    let (tag, channels, rate, bits) = fmt.ok_or_else(|| bad(format!("{name}: no fmt chunk")))?;
    let data = data.ok_or_else(|| bad(format!("{name}: no data chunk")))?;
    if channels == 0 || rate == 0 {
        return Err(bad(format!("{name}: {channels} channels at {rate} Hz")));
    }
    let width = bits / 8;
    let one = |s: &[u8]| -> Result<f32> {
        Ok(match (tag, bits) {
            (1, 8) => (s[0] as f32 - 128.0) / 128.0,
            (1, 16) => i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0,
            (1, 24) => (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32 / 8_388_608.0,
            (1, 32) => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2_147_483_648.0,
            (3, 32) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
            _ => return Err(bad(format!("{name}: format {tag} at {bits} bits is not read"))),
        })
    };
    let frame = width * channels;
    let mut out = Vec::with_capacity(data.len() / frame);
    for f in data.chunks_exact(frame) {
        let mut sum = 0.0;
        for c in 0..channels {
            sum += one(&f[c * width..(c + 1) * width])?;
        }
        out.push(sum / channels as f32);
    }
    Ok((out, rate))
}

/// Windowed-sinc resampling (Hann window, 16 zero crossings, cut-off at the
/// lower Nyquist frequency).
pub fn resample(x: &[f32], from: usize, to: usize) -> Vec<f32> {
    if from == to {
        return x.to_vec();
    }
    let cutoff = (to as f64 / from as f64).min(1.0);
    let half = (16.0 / cutoff).ceil() as isize;
    let n_out = (x.len() as u64 * to as u64 / from as u64) as usize;
    let mut out = Vec::with_capacity(n_out);
    for n in 0..n_out {
        let t = n as f64 * from as f64 / to as f64;
        let c = t.floor() as isize;
        let mut acc = 0.0f64;
        for i in (c - half + 1)..=(c + half) {
            if i < 0 || i as usize >= x.len() {
                continue;
            }
            let d = i as f64 - t;
            let w = 0.5 + 0.5 * (std::f64::consts::PI * d / half as f64).cos();
            let a = std::f64::consts::PI * d * cutoff;
            let s = if a.abs() < 1e-12 { 1.0 } else { a.sin() / a };
            acc += x[i as usize] as f64 * s * cutoff * w;
        }
        out.push(acc as f32);
    }
    out
}

/// In place radix-2 FFT of `re + i·im`.
fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = ((ang * k as f64).cos(), (ang * k as f64).sin());
                let (a, b) = (start + k, start + k + len / 2);
                let (tr, ti) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
}

/// `[bin][mel]` HTK triangular filters, unnormalized (transformers' `mel_filter_bank`).
fn mel_filters() -> Vec<f64> {
    let bins = FFT / 2 + 1;
    let hz_to_mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let mel_to_hz = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(8000.0));
    let edges: Vec<f64> = (0..MELS + 2).map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (MELS + 1) as f64)).collect();
    let mut fb = vec![0.0; bins * MELS];
    for b in 0..bins {
        let f = 8000.0 * b as f64 / (bins - 1) as f64;
        for m in 0..MELS {
            let down = (f - edges[m]) / (edges[m + 1] - edges[m]);
            let up = (edges[m + 2] - f) / (edges[m + 2] - edges[m + 1]);
            fb[b * MELS + m] = down.min(up).max(0.0);
        }
    }
    fb
}

/// torchaudio's `resample` with `sinc_interp_kaiser` at resampy's `kaiser_best` (`lowpass_filter_width` 64, `rolloff`
/// 0.9475937167399596, `beta` 14.769656459379492), sample for sample: the reduced ratio `from / to`, per output phase a
/// Kaiser-windowed sinc of `2·width + from` taps over the input padded by `width` zeros before, the output cut to
/// `⌈to · len / from⌉`. Of the resamplers tried for EmbeddingGemma 2's recordings at 44.1 and 48 kHz, the closest to
/// librosa's `soxr_hq` (what sentence-transformers reads them with): 1 − cos 2.2e-3 on average against 1.7e-2 for
/// [`resample`]. The coefficients in f64, the sums in f32, the output split over the host's threads.
pub fn resample_kaiser_best(x: &[f32], from: usize, to: usize) -> Vec<f32> {
    if from == to {
        return x.to_vec();
    }
    let g = gcd(from, to);
    let (orig, new) = (from / g, to / g);
    let (lw, rolloff, beta) = (64.0f64, 0.9475937167399596f64, 14.769656459379492f64);
    let base = orig.min(new) as f64 * rolloff;
    let width = (lw * orig as f64 / base).ceil() as usize;
    let taps = 2 * width + orig;
    // I₀ by its series, to the precision of f64.
    let i0 = |x: f64| {
        let (mut sum, mut term, mut k) = (1.0f64, 1.0f64, 1.0f64);
        while term > sum * 1e-17 {
            term *= (x / (2.0 * k)) * (x / (2.0 * k));
            sum += term;
            k += 1.0;
        }
        sum
    };
    let i0b = i0(beta);
    let scale = base / orig as f64;
    let kernels: Vec<f32> = (0..new)
        .flat_map(|p| {
            (0..taps).map(move |j| {
                let idx = (j as f64 - width as f64) / orig as f64;
                let t = ((-(p as f64)) / new as f64 + idx) * base;
                let t = t.clamp(-lw, lw);
                let r = t / lw;
                let w = i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0b;
                let tp = t * std::f64::consts::PI;
                let s = if tp == 0.0 { 1.0 } else { tp.sin() / tp };
                (s * w * scale) as f32
            })
        })
        .collect();
    let n_out = (new * x.len()).div_ceil(orig);
    let mut out = vec![0f32; n_out];
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 16);
    let chunk = n_out.div_ceil(threads).max(1);
    std::thread::scope(|sc| {
        for (c, part) in out.chunks_mut(chunk).enumerate() {
            let kernels = &kernels;
            sc.spawn(move || {
                for (o, y) in part.iter_mut().enumerate() {
                    let j = c * chunk + o;
                    let (b, p) = (j / new, j % new);
                    let k = &kernels[p * taps..(p + 1) * taps];
                    // Input sample of tap 0: `b·orig − width`; the taps over the padding's zeros are skipped.
                    let start = (b * orig) as isize - width as isize;
                    let t0 = (-start).max(0) as usize;
                    let t1 = ((x.len() as isize - start).max(0) as usize).min(taps);
                    *y = if t0 < t1 { k[t0..t1].iter().zip(&x[(start + t0 as isize) as usize..]).map(|(w, v)| w * v).sum() } else { 0.0 };
                }
            });
        }
    });
    out
}

/// Number of soft tokens of `samples` 16 kHz samples (the processor's
/// `_compute_audio_num_tokens`, capped at 750).
pub fn soft_tokens(samples: usize) -> usize {
    let samples = samples.min(MAX_SAMPLES);
    let padded = samples + FRAME / 2;
    if padded < FRAME + 1 {
        return 0;
    }
    let frames = (padded - (FRAME + 1)) / HOP + 1;
    let t1 = frames.div_ceil(2);
    t1.div_ceil(2).min(750)
}

/// The features of a 16 kHz mono waveform.
pub fn log_mel(wave: &[f32]) -> Result<Prepared> {
    if wave.len() > MAX_SAMPLES {
        eprintln!("[audio] {:.1} s of audio: only the first 30 s are kept", wave.len() as f64 / SAMPLE_RATE as f64);
    }
    let wave = &wave[..wave.len().min(MAX_SAMPLES)];
    let pad = FRAME / 2;
    let total = wave.len() + pad;
    if total < FRAME + 1 {
        return Err(bad("the recording is too short: under 20 ms"));
    }
    let frames = (total - (FRAME + 1)) / HOP + 1;
    let sample = |i: usize| -> f64 { if i < pad || i - pad >= wave.len() { 0.0 } else { wave[i - pad] as f64 } };
    let window: Vec<f64> = (0..FRAME).map(|n| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / FRAME as f64).cos()).collect();
    let fb = mel_filters();
    let bins = FFT / 2 + 1;
    let mut features = Vec::with_capacity(frames * MELS);
    let (mut re, mut im) = (vec![0.0; FFT], vec![0.0; FFT]);
    let mut mag = vec![0.0; bins];
    for t in 0..frames {
        re.iter_mut().for_each(|v| *v = 0.0);
        im.iter_mut().for_each(|v| *v = 0.0);
        for n in 0..FRAME {
            re[n] = sample(t * HOP + n) * window[n];
        }
        fft(&mut re, &mut im);
        for b in 0..bins {
            mag[b] = (re[b] * re[b] + im[b] * im[b]).sqrt();
        }
        for m in 0..MELS {
            let mut s = 0.0;
            for b in 0..bins {
                s += mag[b] * fb[b * MELS + m];
            }
            features.push(f32_to_half(((s + 0.001).ln()) as f32));
        }
    }
    Ok(Prepared { features, wave: Vec::new(), native: Vec::new(), from: 0, to: 0, frames, samples: wave.len() })
}

/// The tables of the device's log-mel kernel, in f32: `window[n]·cos` and `window[n]·sin` of the 257 bins of the 512-point DFT
/// (`[257][320]` each), and the HTK mel filters (`[257][128]`).
pub fn device_tables() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let bins = FFT / 2 + 1;
    let mut c = Vec::with_capacity(bins * FRAME);
    let mut s = Vec::with_capacity(bins * FRAME);
    for b in 0..bins {
        for n in 0..FRAME {
            let w = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / FRAME as f64).cos();
            let a = -2.0 * std::f64::consts::PI * (b * n) as f64 / FFT as f64;
            c.push((w * a.cos()) as f32);
            s.push((w * a.sin()) as f32);
        }
    }
    let fb: Vec<f32> = mel_filters().iter().map(|&v| v as f32).collect();
    (c, s, fb)
}

/// A file → the 16 kHz waveform for the device's log-mel kernel: read, mix down, resample, truncate to 30 s.
pub fn prepare_wave(path: &Path) -> Result<Prepared> {
    let (wave, rate) = read_wav(path)?;
    if rate != SAMPLE_RATE && std::env::var_os("HERBERT_AUDIO_CPU_RESAMPLE").is_none() {
        // The device resamples when the reduced ratio keeps `n_out · from` in u32 and the needed samples in the source buffer.
        let g = gcd(rate, SAMPLE_RATE);
        let (from, to) = (rate / g, SAMPLE_RATE / g);
        let mut n_out = (wave.len() as u64 * SAMPLE_RATE as u64 / rate as u64) as usize;
        if n_out > MAX_SAMPLES {
            eprintln!("[audio] {:.1} s of audio: only the first 30 s are kept", n_out as f64 / SAMPLE_RATE as f64);
            n_out = MAX_SAMPLES;
        }
        let cutoff = (to as f64 / from as f64).min(1.0);
        let half = (16.0 / cutoff).ceil() as usize;
        let need = ((n_out.max(1) - 1) as u64 * from as u64 / to as u64) as usize + half + 1;
        if n_out > 0 && (n_out as u64 * from as u64) < u32::MAX as u64 && need <= MAX_NATIVE {
            let total = n_out + FRAME / 2;
            if total < FRAME + 1 {
                return Err(bad("the recording is too short: under 20 ms"));
            }
            let frames = (total - (FRAME + 1)) / HOP + 1;
            let native = wave[..need.min(wave.len())].to_vec();
            return Ok(Prepared { features: Vec::new(), samples: n_out, wave: Vec::new(), native, from: from as u32, to: to as u32, frames });
        }
    }
    let mut w = resample(&wave, rate, SAMPLE_RATE);
    if w.len() > MAX_SAMPLES {
        eprintln!("[audio] {:.1} s of audio: only the first 30 s are kept", w.len() as f64 / SAMPLE_RATE as f64);
        w.truncate(MAX_SAMPLES);
    }
    let total = w.len() + FRAME / 2;
    if total < FRAME + 1 {
        return Err(bad("the recording is too short: under 20 ms"));
    }
    let frames = (total - (FRAME + 1)) / HOP + 1;
    Ok(Prepared { features: Vec::new(), samples: w.len(), wave: w, native: Vec::new(), from: 0, to: 0, frames })
}

/// A file → features: read, mix down, resample to 16 kHz, truncate to 30 s.
pub fn prepare(path: &Path) -> Result<Prepared> {
    let (wave, rate) = read_wav(path)?;
    log_mel(&resample(&wave, rate, SAMPLE_RATE))
}
