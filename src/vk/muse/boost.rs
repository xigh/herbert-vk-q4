//! Optional in-memory H48 panels. The checkpoint on disk always stays row-major.
use super::*;
#[cfg(test)]
use crate::spv::muse::boost::emit;
use crate::spv::muse::boost::Path;
use rayon::prelude::*;

#[cfg(test)]
pub(super) fn arrange(raw: &[u8], k: usize, bits: usize) -> Vec<u8> {
    let pitch = bits + 1;
    let size = 128 * k / 32 * pitch * 4;
    assert!(matches!(bits, 4 | 8) && k % 64 == 0 && raw.len() % size == 0);
    let mut dst = vec![0; raw.len()];
    dst.par_chunks_mut(size)
        .zip(raw.par_chunks(size))
        .for_each(|(panel, input)| {
            for (s, tile) in panel.chunks_exact_mut(1024 * pitch).enumerate() {
                for row in 0..128 {
                    let base = (row * k / 32 + 2 * s) * pitch * 4;
                    for g in 0..2 {
                        let i = base + g * pitch * 4;
                        for p in 0..pitch {
                            let j = (p * 256 + 2 * row + g) * 4;
                            tile[j..j + 4].copy_from_slice(&input[i + 4 * p..i + 4 * p + 4]);
                        }
                    }
                }
            }
        });
    dst
}
fn install(d: &mut Device, name: &'static str, words: Vec<u32>) -> Result<()> {
    #[cfg(test)]
    catalogue::record(name, 4, &[], true, &words)?;
    let module = Emitted {
        texel: 0,
        name: name.into(),
        words,
        bindings: 4,
        subgroup: 32,
    };
    let range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .size(20);
    assert!(!d.kernels.contains_key(name));
    d.kernels.insert(
        name,
        Pipeline::with_push_constants(d.gpu, &module, &[range])?,
    );
    Ok(())
}
#[cfg(test)]
fn expanded(raw: &[u8], bits: u32) -> Vec<u8> {
    use half::f16;
    let mut out = vec![0; raw.len() / (bits as usize + 1) * 16];
    out.par_chunks_mut(64)
        .zip(raw.par_chunks((bits as usize + 1) * 4))
        .for_each(|(dst, g)| {
            let d = f16::from_le_bytes([g[0], g[1]]).to_f32();
            let b = f16::from_le_bytes([g[2], g[3]]).to_f32();
            for j in 0..32 {
                let code = if bits == 4 {
                    g[4 + j / 2] >> (j % 2 * 4) & 15
                } else {
                    g[4 + j]
                };
                dst[2 * j..2 * j + 2]
                    .copy_from_slice(&f16::from_f32((code as f32).mul_add(d, b)).to_le_bytes());
            }
        });
    out
}
#[test]
#[ignore = "Vulkan and mini H48 checkpoint"]
fn ablation() -> Result<()> {
    use half::f16;
    let cp = Checkpoint::open(std::path::Path::new("hybrid-run/Muse-H48"))?;
    let gpu = Gpu::open(None, Some(32))?;
    let mut d = Device::with_storage(&gpu, false, false, Storage::Fp16)?;
    hybrid::install(&mut d)?;
    for (layer, op, n, k, bits) in [
        (50, "gate", FF, H, 8),
        (50, "down", H, FF, 8),
        (5, "gate", FF, H, 4),
        (5, "down", H, FF, 4),
    ] {
        let w = cp
            .tensor(&format!("{TEXT}.layers.{layer}.mlp.{op}_proj.weight"))
            .0;
        assert_eq!(w.len(), (n * k / 32 * (bits + 1) * 4) as usize);
        let plain = d.upload(w)?;
        let panel = d.upload(&arrange(w, k as usize, bits as usize))?;
        let expanded = d.upload(&panel::arrange(
            &expanded(w, bits),
            None,
            k as usize,
            64,
            64,
        ))?;
        let raw = (0..256 * k)
            .map(|p| (((p.wrapping_mul(2654435761) >> 8) % 4093) as f32 - 2046.) / 2048.)
            .collect::<Vec<_>>();
        let x = d.upload(bytes(&raw))?;
        let mut packed = vec![0; raw.len() * 2];
        for (i, v) in raw.iter().enumerate() {
            let j = (((i % k as usize) / 64 * 256 + i / k as usize) * 64 + i % 64) * 2;
            packed[j..j + 2].copy_from_slice(&f16::from_f32(*v).to_le_bytes());
        }
        let a = d.upload(&packed)?;
        let y = d.scratch(256, n)?;
        let mut trials = vec![("base", hybrid::key(bits, k, false), x, plain, 2)];
        let key =
            |s: &str| -> &'static str { Box::leak(format!("B{bits}_{op}_{s}").into_boxed_str()) };
        let name = key("pack");
        install(
            &mut d,
            name,
            crate::spv::muse::hybrid::variant(bits, k, false, true),
        )?;
        trials.push(("pack", name, a, plain, 2));
        for (tag, path, buf) in [
            ("dense", Path::Dense, expanded),
            ("row", Path::Row, plain),
            ("tile", Path::Tiled, panel),
            ("half", Path::Half, panel),
            ("early", Path::Early, panel),
            ("short", Path::Short, panel),
        ] {
            let name = key(tag);
            install(&mut d, name, emit(k, bits, path, false))?;
            trials.push((tag, name, a, buf, 1));
        }
        let run = |d: &Device, cb, index: usize| {
            let (_, name, x, w, height) = trials[index];
            d.run(
                cb,
                name,
                &[x.into(), w.into(), w.into(), y.into()],
                (height, n / 128),
                &[256, n, k],
            )
        };
        let mut gold = None;
        for (i, (tag, ..)) in trials.iter().enumerate() {
            d.arena.upload(
                &gpu,
                y,
                0,
                &vec![if i == 0 { 0xa5 } else { 0x5a }; y.size as usize],
            )?;
            let cb = gpu.begin(true)?;
            run(&d, cb, i);
            gpu.barrier_to_host(cb);
            d.finish(cb)?;
            let got = floats(d.arena.download(&gpu, y, 0, y.size as usize)?);
            let refout = gold.get_or_insert_with(|| got.clone());
            assert!(got.iter().all(|v| v.is_finite()));
            let max = got
                .iter()
                .zip(refout.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0., f32::max);
            let count = got
                .iter()
                .zip(refout.iter())
                .filter(|(x, y)| x != y)
                .count();
            eprintln!("DIFF {bits} {op} {tag} {max} {count} {}", got.len());
        }
        let count = trials.len();
        for r in 0..8 {
            for j in 0..count {
                let i = (r / 2 + if r % 2 == 0 { j } else { count - 1 - j }) % count;
                let cb = gpu.begin(true)?;
                run(&d, cb, i);
                let mut t = timing::Timings::begin(&gpu, cb, true)?;
                for _ in 0..3 {
                    run(&d, cb, i);
                }
                t.mark(cb, "elapsed");
                d.finish(cb)?;
                eprintln!("TRIAL {bits} {op} {} {r} 3", trials[i].0);
                t.log(256, None)?;
            }
        }
    }
    gpu.check()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Pack,
    Row,
    Pair,
    Join,
    Stripe,
    Cross,
    Fast,
    Tuned,
    Wide,
}
impl Mode {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "h48-pack" => Some(Self::Pack),
            "h48-row" => Some(Self::Row),
            "h48-pair" => Some(Self::Pair),
            "h48-join" => Some(Self::Join),
            "h48-stripe" => Some(Self::Stripe),
            "h48-cross" => Some(Self::Cross),
            "h48-fast" => Some(Self::Fast),
            "h48-tuned" => Some(Self::Tuned),
            "h48-wide" => Some(Self::Wide),
            _ => None,
        }
    }
    pub(super) fn stripe(self) -> u32 {
        match self {
            Self::Join | Self::Fast | Self::Cross | Self::Tuned | Self::Wide => H,
            Self::Stripe => 256,
            _ => 0,
        }
    }
    pub(super) fn fused(self) -> bool {
        !matches!(self, Self::Pack | Self::Row)
    }
    pub(super) fn attention(d: &mut Device, cp: &Checkpoint, name: &str) -> Result<[Linear; 4]> {
        let pitch = H as usize / 32 * 36;
        let mut data = Vec::with_capacity(panel::QKVG as usize * pitch);
        for (op, n) in [("q", 4096), ("gate", 4096), ("k", 256), ("v", 256)] {
            let raw = cp.tensor(&format!("{name}.self_attn.{op}_proj.weight")).0;
            if raw.len() != n * pitch {
                return Err(HerbertError::Config(
                    "h48-wide requires Q8 attention".into(),
                ));
            }
            data.extend_from_slice(raw);
        }
        let buf = d.upload(&data)?;
        let part = |row: u64, n: u32| Linear {
            w: Range::part(buf, row * pitch as u64, n as u64 * pitch as u64),
            n,
            k: H,
            q4: true,
            b: None,
        };
        Ok([
            part(0, 4096),
            part(4096, 4096),
            part(8192, 256),
            part(8448, 256),
        ])
    }
    pub(super) fn join(
        self,
        d: &mut Device,
        cp: &Checkpoint,
        name: &str,
    ) -> Result<(Linear, Linear)> {
        let gate = cp.tensor(&format!("{name}.mlp.gate_proj.weight")).0;
        let up = cp.tensor(&format!("{name}.mlp.up_proj.weight")).0;
        if gate.len() != up.len() {
            return Err(HerbertError::Config(
                "H48 joined panels require matching Gate and Up precision".into(),
            ));
        }
        let row = gate.len() / FF as usize;
        let stripe = row * self.stripe() as usize / H as usize;
        let mut data = vec![0; 2 * gate.len()];
        data.par_chunks_mut(128 * row)
            .enumerate()
            .for_each(|(panel, dest)| {
                for (s, slab) in dest.chunks_exact_mut(128 * stripe).enumerate() {
                    for (j, chunk) in slab.chunks_exact_mut(stripe).enumerate() {
                        let source = if j < 64 { gate } else { up };
                        let start = (panel * 64 + j % 64) * row + s * stripe;
                        chunk.copy_from_slice(&source[start..start + stripe]);
                    }
                }
            });
        let both = d.upload(&data)?;
        let linear = |offset| Linear {
            w: Range::part(both, offset, both.size - offset),
            n: FF,
            k: H,
            b: None,
            q4: true,
        };
        Ok((linear(0), linear(64 * stripe as u64)))
    }
    pub(super) fn mv(self, bits: u32) -> &'static str {
        match (self.stripe() == 256, bits == 8) {
            (true, true) => "bsv8",
            (true, false) => "bsv4",
            (false, true) => "bjv8",
            (false, false) => "bjv4",
        }
    }
    fn key(self, bits: u32, depth: u32, pair: bool) -> &'static str {
        const NAMES: [&str; 12] = [
            "bp4o", "bp4h", "bp4f", "bp8o", "bp8h", "bp8f", "br4o", "br4h", "br4f", "br8o", "br8h",
            "br8f",
        ];
        let b = usize::from(bits == 8);
        let k = match depth {
            4096 => 0,
            H => 1,
            FF => 2,
            _ => unreachable!(),
        };
        if matches!(self, Self::Tuned | Self::Wide) && !pair && depth == FF && bits == 8 {
            return "bt8f";
        }
        if pair {
            let pair_keys = match self {
                Self::Join | Self::Fast => ["bj4", "bj8"],
                Self::Tuned | Self::Wide => ["bt4", "bt8"],
                Self::Stripe => ["bs4", "bs8"],
                Self::Cross => ["bc4", "bc8"],
                _ => ["bg4h", "bg8h"],
            };
            return pair_keys[b];
        }
        NAMES[usize::from(self != Self::Pack) * 6 + b * 3 + k]
    }
    pub fn prepare(self, d: &mut Device) -> Result<()> {
        if !d.kernels.contains_key("h4m4096") || d.storage != Storage::Fp16 || d.kv_f32 || d.blocked
        {
            return Err(HerbertError::Config(
                "h48 requires affine32, row, FP16 dense weights and FP16 KV".into(),
            ));
        }
        if self.fused() && !d.gpu.coopmat_f16acc {
            return Err(HerbertError::Backend(
                "h48-pair requires FP16 cooperative stores".into(),
            ));
        }
        d.select_prefill("stage256f+quad+batch")?;
        if matches!(self, Self::Fast | Self::Cross | Self::Tuned | Self::Wide) {
            extra::select(d, "extra")?;
        }
        if self == Self::Wide {
            if !d.kernels.contains_key("bw8") {
                install(
                    d,
                    "bw8",
                    crate::spv::muse::boost::scheduled(H, 8, Path::Wide, false, 0),
                )?;
            }
            d.flow.wide = true;
        }
        for bits in [4, 8] {
            if self.stripe() != 0 && !d.kernels.contains_key(self.mv(bits)) {
                install(
                    d,
                    self.mv(bits),
                    crate::spv::muse::hybrid::layout(bits, H, true, false, self.stripe()),
                )?;
            }
            for k in [4096, H, FF] {
                let name = self.key(bits, k, false);
                if !d.kernels.contains_key(name) {
                    let words = if self == Self::Pack {
                        crate::spv::muse::hybrid::variant(bits, k, false, true)
                    } else {
                        let schedule =
                            if matches!(self, Self::Tuned | Self::Wide) && k == FF && bits == 8 {
                                6
                            } else {
                                0
                            };
                        crate::spv::muse::boost::scheduled(k, bits, Path::Row, false, schedule)
                    };
                    install(d, name, words)?;
                }
            }
            if self.fused() {
                let name = self.key(bits, H, true);
                if !d.kernels.contains_key(name) {
                    let path = match self {
                        Self::Join | Self::Fast | Self::Tuned | Self::Wide => Path::Join,
                        Self::Stripe => Path::Stripe,
                        Self::Cross => Path::Cross,
                        _ => Path::Row,
                    };
                    let schedule = match (self, bits) {
                        (Self::Tuned | Self::Wide, 8) => 16,
                        (Self::Tuned | Self::Wide, 4) => 6,
                        _ => 0,
                    };
                    install(
                        d,
                        name,
                        crate::spv::muse::boost::scheduled(H, bits, path, true, schedule),
                    )?;
                }
            }
        }
        d.flow.boost = Some(self);
        Ok(())
    }
    pub fn project(
        self,
        d: &Device,
        cb: vk::CommandBuffer,
        x: Buffer,
        p: &Linear,
        up: Option<&Linear>,
        y: Buffer,
        defer: bool,
    ) {
        let bits = if p.w.size
            == p.n as u64 * p.k as u64 / 32
                * 20
                * if up.is_some() && self.stripe() != 0 {
                    2
                } else {
                    1
                } {
            4
        } else {
            8
        };
        let name = self.key(bits, p.k, up.is_some());
        let grid = (
            if self == Self::Pack { 2 } else { 1 },
            p.n / if up.is_some() { 64 } else { 128 },
        );
        d.run_independent(
            cb,
            name,
            &[x.into(), p.w, up.unwrap_or(p).w, y.into()],
            grid,
            &[256, p.n, p.k],
        );
        if !defer {
            d.gpu.barrier(cb);
        }
    }
}
#[test]
#[ignore = "Full H48 layer weights on mini"]
fn schedules() -> Result<()> {
    use crate::spv::muse::boost::{scheduled, SCHEDULES};
    let cp = Checkpoint::open(std::path::Path::new("hybrid-run/Muse-H48"))?;
    let gpu = Gpu::open(None, Some(32))?;
    let mut d = Device::with_storage(&gpu, false, false, Storage::Fp16)?;
    let names = std::env::var("B_CHOICES").unwrap_or_else(|_| {
        (0..SCHEDULES.len())
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(",")
    });
    let choices = names
        .split(',')
        .map(|x| x.parse::<usize>().unwrap())
        .collect::<Vec<_>>();
    let rounds = std::env::var("B_ROUNDS")
        .unwrap_or_else(|_| "6".into())
        .parse::<usize>()
        .unwrap();
    let shapes = std::env::var("B_SHAPES").unwrap_or("pair,down".into());
    for (layer, bits) in [(50, 8), (5, 4)] {
        for (op, n, k, repeat) in [
            ("pair", FF, H, 1),
            ("down", H, FF, 2),
            ("q", 4096, H, 7),
            ("o", H, 4096, 7),
        ] {
            if !shapes.split(',').any(|s| s == op) || bits == 4 && matches!(op, "o" | "q") {
                continue;
            }
            let key = format!("{TEXT}.layers.{layer}");
            let pair = op == "pair";
            let w = if pair {
                Mode::Join.join(&mut d, &cp, &key)?.0.w
            } else {
                let part = if op == "down" { "mlp" } else { "self_attn" };
                d.upload(cp.tensor(&format!("{key}.{part}.{op}_proj.weight")).0)?
                    .into()
            };
            let x = (0..256 * k)
                .flat_map(|p| {
                    half::f16::from_f32(
                        (((p.wrapping_mul(2654435761) >> 8) % 4093) as f32 - 2046.) / 2048.,
                    )
                    .to_le_bytes()
                })
                .collect::<Vec<_>>();
            let x = d.upload(&x)?;
            let y = d.scratch(256, if pair { n / 2 } else { n })?;
            let mut trials = vec![];
            let mut gold = None;
            let grid = (1, if pair { n / 64 } else { n / 128 });
            let args = [x.into(), w, w, y.into()];
            for &i in &choices {
                let name: &'static str = Box::leak(format!("S{bits}_{op}_{i}").into_boxed_str());
                let path = if pair { Path::Join } else { Path::Row };
                install(&mut d, name, scheduled(k, bits, path, pair, i))?;
                d.arena.upload(
                    &gpu,
                    y,
                    0,
                    &vec![if gold.is_some() { 0xa5 } else { 0x5a }; y.size as usize],
                )?;
                let cb = gpu.begin(true)?;
                d.run(cb, name, &args, grid, &[]);
                gpu.barrier_to_host(cb);
                d.finish(cb)?;
                let got = d.arena.download(&gpu, y, 0, y.size as usize)?;
                let reference = gold.get_or_insert_with(|| got.clone());
                let diff = reference.iter().zip(&got).filter(|(x, y)| x != y).count();
                eprintln!("MATCH {name} {diff} {}", got.len());
                if diff == 0 {
                    trials.push(name);
                }
            }
            let count = trials.len();
            for r in 0..rounds {
                for j in 0..count {
                    let i = (r / 2 + if r % 2 == 0 { j } else { count - 1 - j }) % count;
                    let cb = gpu.begin(true)?;
                    let name = trials[i];
                    d.run(cb, name, &args, grid, &[]);
                    let mut t = timing::Timings::begin(&gpu, cb, true)?;
                    for _ in 0..repeat {
                        d.run(cb, name, &args, grid, &[]);
                    }
                    t.mark(cb, "elapsed");
                    d.finish(cb)?;
                    eprintln!("TRIAL {bits} {op} {name} {r} {repeat}");
                    t.log(256, None)?;
                }
            }
        }
    }
    gpu.check()
}

#[test]
#[ignore = "Vulkan WMMA, mini"]
fn compute_control() -> Result<()> {
    let gpu = Gpu::open(None, Some(32))?;
    eprintln!("DEVICE {}", gpu.summary());
    let mut d = Device::with_storage(&gpu, false, false, Storage::Fp16)?;
    let mut runs = Vec::new();
    let waves = 3072;
    let y = d.scratch(waves, 256 * 8)?;
    for int in [false, true] {
        if int && (!gpu.int8 || gpu.int8_tile != Some((16, 16))) {
            continue;
        }
        let data = if int {
            vec![1u8; 256]
        } else {
            half::f16::from_f32(0.25).to_le_bytes().repeat(256)
        };
        let x = d.upload(&data)?;
        let w = d.upload(&data)?;
        for count in [1, 4, 8] {
            let tag = if int { "i8" } else { "fp16" };
            let name: &'static str = Box::leak(format!("C{tag}_{count}").into_boxed_str());
            install(&mut d, name, crate::spv::muse::boost::peak(int, count))?;
            let args = [x.into(), w.into(), w.into(), y.into()];
            d.arena.upload(&gpu, y, 0, &vec![0x55; y.size as usize])?;
            let cb = gpu.begin(true)?;
            d.run(cb, name, &args, (waves, 1), &[]);
            gpu.barrier_to_host(cb);
            d.finish(cb)?;
            let raw = d
                .arena
                .download(&gpu, y, 0, (waves * count * 1024) as usize)?;
            for (i, v) in raw.chunks_exact(4).enumerate() {
                let sum = 8192 / count * if int { 16 } else { 1 } + (i as u32 / 256) % count;
                let val = u32::from_le_bytes(v.try_into().unwrap());
                assert_eq!(val, if int { sum } else { (sum as f32).to_bits() });
            }
            eprintln!("CONTROL {name} {} exact", raw.len() / 4);
            runs.push((name, args));
        }
    }
    let n = runs.len();
    for r in 0..12 {
        for j in 0..n {
            let (name, args) = runs[(r / 2 + if r % 2 == 0 { j } else { n - 1 - j }) % n];
            let cb = gpu.begin(true)?;
            d.run(cb, name, &args, (waves, 1), &[]);
            let mut t = timing::Timings::begin(&gpu, cb, true)?;
            d.run(cb, name, &args, (waves, 1), &[]);
            t.mark(cb, "elapsed");
            d.finish(cb)?;
            eprintln!("TRIAL both compute {name} {r} 1");
            t.log(256, None)?;
        }
    }
    gpu.check()
}

#[test]
fn h48_programs() {
    use crate::spv::muse::boost::scheduled;
    for bits in [4, 8] {
        for depth in [4096, H, FF] {
            let program = crate::spv::muse::hybrid::variant(bits, depth, false, true);
            rspirv::dr::load_words(program).unwrap();
            let key = Mode::Tuned.key(bits, depth, false);
            assert_eq!(
                key == Mode::Row.key(bits, depth, false),
                !(depth == FF && bits == 8)
            );
        }
        for mode in [
            Mode::Pair,
            Mode::Join,
            Mode::Stripe,
            Mode::Fast,
            Mode::Cross,
            Mode::Tuned,
            Mode::Wide,
        ] {
            let path = match mode {
                Mode::Stripe => Path::Stripe,
                Mode::Cross => Path::Cross,
                Mode::Pair => Path::Row,
                _ => Path::Join,
            };
            let words = scheduled(
                H,
                bits,
                path,
                true,
                if mode == Mode::Tuned { 16 } else { 0 },
            );
            rspirv::dr::load_words(words).unwrap();
            if mode.stripe() != 0 {
                let words = crate::spv::muse::hybrid::layout(bits, H, true, false, mode.stripe());
                rspirv::dr::load_words(words).unwrap();
            }
        }
    }
    rspirv::dr::load_words(scheduled(H, 8, Path::Wide, false, 0)).unwrap();
}
