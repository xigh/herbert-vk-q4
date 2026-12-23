//! Text GEMM alternatives. Optional 128x64 BF16 blocks are also read by the decode shader.
use super::*;

/// Reorder whole BF16 words without conversion or padding.
pub(super) fn reorder(v: &[u8], k: usize, n: usize, block: usize, depth: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len());
    for first in (0..n).step_by(block) {
        for s in (0..k).step_by(depth) {
            for j in first..first + block {
                let idx = 2 * (j * k + s);
                out.extend_from_slice(&v[idx..idx + depth * 2]);
            }
        }
    }
    out
}

/// Read several independent row panels concurrently on cold mapped files.
/// Each worker owns a disjoint range, preserving the serial layout exactly.
pub(super) fn parallel_blocks(v: &[u8], k: usize, n: usize) -> Vec<u8> {
    let panel = 128 * k * 2;
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(16);
    let stripe = (n / 128).div_ceil(workers) * panel;
    let mut out = vec![0u8; v.len()];
    std::thread::scope(|scope| {
        for (src, dst) in v.chunks(stripe).zip(out.chunks_mut(stripe)) {
            scope.spawn(move || {
                for (input, output) in src.chunks_exact(panel).zip(dst.chunks_exact_mut(panel)) {
                    for (s, slice) in output.chunks_exact_mut(128 * 128).enumerate() {
                        for (r, chunk) in slice.chunks_exact_mut(128).enumerate() {
                            let at = r * k * 2 + s * 128;
                            chunk.copy_from_slice(&input[at..at + 128]);
                        }
                    }
                }
            });
        }
    });
    out
}

#[test]
fn blocked_layout_matches_serial() {
    for (n, k) in [(256, 256), (6656, 256), (384, 512)] {
        let data: Vec<_> = (0..n * k * 2)
            .map(|i| ((i * 97 + i / 113) % 251) as u8)
            .collect();
        assert_eq!(parallel_blocks(&data, k, n), reorder(&data, k, n, 128, 64));
    }
}

#[derive(Clone, Copy)]
pub(super) struct Tile {
    name: &'static str,
    wmma: bool,
    rows: u32,
    cols: u32,
    depth: u32,
    groups_m: u32,
    groups_n: u32,
    strict: Strict,
}
#[derive(Clone, Copy)]
enum Strict {
    None,
    Kv,
    Attention,
}
const STRICT_TILE: Tile = Tile::new("simt128", false, 8, 8, 16, 16, 16);
impl Tile {
    const fn new(
        name: &'static str,
        wmma: bool,
        rows: u32,
        cols: u32,
        depth: u32,
        groups_m: u32,
        groups_n: u32,
    ) -> Self {
        Self {
            name,
            wmma,
            rows,
            cols,
            depth,
            groups_m,
            groups_n,
            strict: Strict::None,
        }
    }
    fn height(self) -> u32 {
        self.rows * self.groups_m * if self.wmma { 16 } else { 1 }
    }
    fn width(self) -> u32 {
        self.cols * self.groups_n * if self.wmma { 16 } else { 1 }
    }
}

const TILES: &[Tile] = &[
    Tile::new("simt64", false, 8, 8, 16, 8, 8),
    STRICT_TILE,
    Tile::new("simt128x64", false, 8, 8, 16, 16, 8),
    Tile::new("simt64x128", false, 8, 8, 16, 8, 16),
    Tile::new("simt128k32", false, 8, 8, 32, 16, 16),
    Tile::new("wmma64", true, 2, 2, 32, 2, 2),
    Tile::new("wmma128x64", true, 4, 2, 32, 2, 2),
    Tile::new("wmma64x128", true, 2, 4, 32, 2, 2),
    Tile::new("wmma128", true, 4, 4, 32, 2, 2),
    Tile::new("wmma128k16", true, 4, 4, 16, 2, 2),
    Tile::new("wmma128w8", true, 4, 2, 32, 2, 4),
    Tile::new("wmma256x64", true, 4, 2, 32, 4, 2),
    Tile::new("vec64", true, 2, 2, 32, 2, 2),
    Tile::new("vec128", true, 4, 4, 32, 2, 2),
    Tile::new("vec128w8", true, 4, 2, 32, 2, 4),
    Tile::new("vec128w8r", true, 2, 4, 32, 4, 2),
    Tile::new("vec128k16", true, 4, 2, 16, 2, 4),
    Tile::new("vec128k64", true, 4, 2, 64, 2, 4),
    Tile::new("vec64x128", true, 2, 4, 32, 2, 2),
    Tile::new("vec128x64", true, 4, 2, 32, 2, 2),
    Tile::new("vec256x64", true, 4, 2, 32, 4, 2),
    Tile::new("vec64x256", true, 2, 4, 32, 2, 4),
    Tile::new("pipe64", true, 2, 2, 32, 2, 2),
    Tile::new("pipe128", true, 4, 4, 32, 2, 2),
    Tile::new("pipe128w8", true, 4, 2, 32, 2, 4),
    Tile::new("pipe128w8r", true, 2, 4, 32, 4, 2),
    Tile::new("pipe128k16", true, 4, 2, 16, 2, 4),
    Tile::new("pipe128k64", true, 4, 2, 64, 2, 4),
    Tile::new("pipe64x128", true, 2, 4, 32, 2, 2),
    Tile::new("pipe128x64", true, 4, 2, 32, 2, 2),
    Tile::new("pipe256x64", true, 4, 2, 32, 4, 2),
    Tile::new("pipe64x256", true, 2, 4, 32, 2, 4),
    Tile::new("rte128k64", true, 4, 2, 64, 2, 4),
    Tile::new("stage128k64", true, 4, 2, 64, 2, 4),
    Tile::new("stage256k64", true, 4, 4, 64, 4, 2),
    Tile::new("stage256f", true, 4, 4, 64, 4, 2),
    Tile::new("stage256n", true, 4, 4, 64, 4, 2),
    Tile::new("stage128c", true, 4, 2, 64, 2, 4),
    Tile::new("stage128split", true, 4, 2, 64, 2, 4),
];

#[cfg(test)]
pub(super) fn tile_names() -> impl Iterator<Item = &'static str> {
    TILES.iter().map(|t| t.name)
}

impl Device<'_> {
    pub(super) fn enable_blocked(&mut self) -> Result<()> {
        let linear = include_str!("linear.comp");
        self.compile("mv_block", linear, 4, &["BLOCK_W", "MV"])?;
        self.compile("mm_block", linear, 4, &["BLOCK_W"])?;
        self.blocked = true;
        Ok(())
    }
    pub(super) fn select_tile(&mut self, name: &str) -> Result<()> {
        if name == "base" {
            self.tile = None;
            return Ok(());
        }
        let (name, strict) = if let Some(mode) = name.strip_suffix("+kv") {
            (mode, Strict::Kv)
        } else if let Some(mode) = name.strip_suffix("+attn") {
            (mode, Strict::Attention)
        } else {
            (name, Strict::None)
        };
        let mut tile = *TILES
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| HerbertError::Config(format!("unknown Muse prefill {name}")))?;
        if !matches!(strict, Strict::None) {
            self.select_tile(STRICT_TILE.name)?;
            tile.strict = strict;
        }
        if tile.wmma
            && !(self.gpu.float16
                && self.gpu.memory_model
                && self.gpu.coopmat_half_tiles.contains(&(16, 16, 16)))
        {
            return Err(HerbertError::Backend("Muse WMMA requires 16x16x16 FP16 cooperative matrices, FP32 accumulator and Vulkan memory model".into()));
        }
        if !self.kernels.contains_key(name) {
            let mut defs = vec![
                format!("RM={}", tile.rows),
                format!("RN={}", tile.cols),
                format!("BK={}", tile.depth),
                format!("SM={}", tile.groups_m),
                format!("SN={}", tile.groups_n),
            ];
            if tile.wmma {
                defs.push("WMMA".into());
            }
            if self.blocked {
                defs.push("BLOCK_W".into());
            }
            if tile.name.starts_with("vec") {
                defs.push("VECTOR".into());
            }
            if tile.name.starts_with("pipe") {
                defs.extend(["VECTOR".into(), "PIPELINED".into()]);
            }
            if tile.name.starts_with("rte") {
                defs.extend(["VECTOR".into(), "PIPELINED".into(), "RTE".into()]);
            }
            let source = if tile.pack_depth().is_some() {
                if tile.corrected() {
                    let mut flags = vec!["CORRECTION"];
                    if tile.name == "stage128split" {
                        flags.push("SPLIT_BITS");
                    }
                    self.compile(
                        tile.split_kernel(),
                        include_str!("pack-input.comp"),
                        3,
                        &flags,
                    )?;
                    if self.residual.is_none() {
                        self.residual = Some(self.scratch(256, FF / 2)?);
                    }
                    defs.push("CORRECTION".into());
                }
                if tile.fused() {
                    self.compile("norm_packed", include_str!("norm.comp"), 5, &["PACKED"])?;
                    let mut attention_flags = vec!["PACKED"];
                    if self.kv_f32 {
                        attention_flags.push("KV_F32");
                    }
                    self.compile(
                        "attention_packed",
                        include_str!("attention.comp"),
                        5,
                        &attention_flags,
                    )?;
                    self.compile(
                        "swiglu_packed",
                        include_str!("pack-input.comp"),
                        3,
                        &["SWIGLU"],
                    )?;
                }
                if self.packed_x.is_none() {
                    self.compile("pack_input", include_str!("pack-input.comp"), 2, &[])?;
                    self.packed_x = Some(self.scratch(256, FF / 2)?);
                }
                defs.push("PAD=8".into());
                include_str!("staged.comp")
            } else {
                include_str!("prefill.comp")
            };
            let flags = defs.iter().map(String::as_str).collect::<Vec<_>>();
            self.compile(tile.name, source, 4, &flags)?;
        }
        self.tile = Some(tile);
        Ok(())
    }
}

impl Tile {
    pub(super) fn corrected(self) -> bool {
        matches!(self.name, "stage128c" | "stage128split")
    }
    pub(super) fn split_kernel(self) -> &'static str {
        if self.name == "stage128split" {
            "pack_split_bits"
        } else {
            "pack_split"
        }
    }
    pub(super) fn fused(self) -> bool {
        matches!(self.name, "stage256f" | "stage256n")
    }
    pub(super) fn fused_attention(self) -> bool {
        self.name == "stage256f"
    }
    pub(super) fn for_projection(self, n: u32, k: u32) -> Self {
        let strict = match self.strict {
            Strict::None => false,
            Strict::Kv => n == 256 && k == H,
            Strict::Attention => n != FF && k != FF,
        };
        if strict {
            STRICT_TILE
        } else {
            self
        }
    }
    pub(super) fn pack_depth(self) -> Option<u32> {
        self.name.starts_with("stage").then_some(self.depth)
    }
    pub(super) fn dispatch(
        self,
        m: u32,
        n: u32,
        k: u32,
        y: &Range,
    ) -> Option<(&'static str, (u32, u32))> {
        let groups = m.div_ceil(self.height());
        if k % self.depth != 0
            || (self.pack_depth().is_some() && (k > FF || m > 256))
            || n % self.width() != 0
            || u64::from(groups * self.height()) * u64::from(n) * 4 > y.size
        {
            return None;
        }
        Some((self.name, (groups, n / self.width())))
    }
}

#[test]
#[ignore = "Vulkan hardware and MUSE_MODEL required"]
fn projection_sweep() -> Result<()> {
    use std::{path::Path, time::Instant};
    let Ok(dir) = std::env::var("MUSE_MODEL") else {
        return Ok(());
    };
    let gpu = Gpu::open(None, Some(32))?;
    let cp = Checkpoint::open(Path::new(&dir))?;
    let mut device = Device::new(&gpu, false)?;
    for (name, k, n) in [("up", H, FF), ("down", FF, H)] {
        let linear = device.linear(
            &cp,
            &format!("{TEXT}.layers.0.mlp.{name}_proj"),
            n,
            k,
            false,
        )?;
        let data = (0..k * 256)
            .map(|p| (((p.wrapping_mul(2654435761) >> 8) % 4093) as f32 - 2046.) / 2046.)
            .collect::<Vec<_>>();
        let x = device.upload(bytes(&data))?;
        let y = device.scratch(256, n)?;
        let mut reference = vec![];
        for variant in std::iter::once("base").chain(TILES.iter().map(|t| t.name)) {
            device.select_prefill(variant)?;
            let mut measures = vec![];
            for _ in 0..6 {
                let cb = gpu.begin(true)?;
                linear.apply(&device, cb, 256, x, y, false);
                gpu.barrier_to_host(cb);
                let start = Instant::now();
                device.finish(cb)?;
                measures.push(start.elapsed().as_secs_f64());
            }
            let got = floats(device.arena.download(&gpu, y, 0, y.size as usize)?);
            if variant == "base" {
                reference = got.clone();
            }
            let err = got
                .iter()
                .zip(&reference)
                .map(|(x, r)| (x - r).powi(2) as f64)
                .sum::<f64>();
            let norm = reference.iter().map(|r| r.powi(2) as f64).sum::<f64>();
            let rel = (err / norm).sqrt();
            measures[1..].sort_by(f64::total_cmp);
            let seconds = measures[3];
            println!(
                "PROJ {name} {variant} {:.4} ms {:.4} TFLOPS rel={rel:.7}",
                seconds * 1000.,
                512. * n as f64 * k as f64 / seconds / 1e12
            );
            assert!(rel < 0.002);
        }
    }
    Ok(())
}
