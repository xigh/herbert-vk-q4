//! RAM-only permutations. Preserve every BF16 word, including for paired FFNs.
//! The output order is [panel, K/depth, depth/stripe, 128, stripe].
use super::*;

pub(super) const QKVG: u32 = 4096 * 2 + 256 * 2;

impl Device<'_> {
    pub(super) fn enable_joint(&mut self) -> Result<()> {
        self.enable_blocked()?;
        self.compile("mv_joint", include_str!("linear.comp"), 4, &["JOINT", "MV"])?;
        self.compile("mm_joint", include_str!("linear.comp"), 4, &["JOINT"])?;
        self.parallel_load = true;
        self.joint = true;
        Ok(())
    }

    pub(super) fn joint_matrices(&mut self, cp: &Checkpoint, p: &str) -> Result<[Linear; 6]> {
        let weight = |name: &str| cp.tensor(&format!("{p}.{name}_proj.weight")).0;
        let mut data = Vec::with_capacity((QKVG * H * 2) as usize);
        for (name, width) in [("q", 4096), ("gate", 4096), ("k", 256), ("v", 256)] {
            let raw = self.load_words(weight(&format!("self_attn.{name}")))?;
            data.extend(prefill::parallel_blocks(&raw, H as usize, width));
        }
        let att = self.upload(&data)?;
        let view = |first: u64, n: u32| Linear {
            w: Range::part(att, first * H as u64 * 2, n as u64 * H as u64 * 2),
            n,
            k: H,
            q4: false,
            b: None,
        };
        let gate = self.load_words(weight("mlp.gate"))?;
        let up = self.load_words(weight("mlp.up"))?;
        let pair = self.upload(&arrange(&gate, Some(&up), H as usize, 64, 64))?;
        let ff = |offset| Linear {
            w: Range::part(pair, offset, pair.size - offset),
            n: FF,
            k: H,
            q4: false,
            b: None,
        };
        Ok([
            view(0, 4096),
            view(4096, 4096),
            view(8192, 256),
            view(8448, 256),
            ff(0),
            ff(64 * 64 * 2),
        ])
    }
}

pub(super) fn arrange(
    first: &[u8],
    second: Option<&[u8]>,
    k: usize,
    depth: usize,
    stripe: usize,
) -> Vec<u8> {
    let rows = if second.is_some() { 64 } else { 128 };
    let size = k * 128 * 2;
    assert_eq!(first.len() % (rows * k * 2), 0);
    assert_eq!(k % depth, 0);
    assert_eq!(depth % stripe, 0);
    if let Some(other) = second {
        assert_eq!(first.len(), other.len());
    }
    let panels = first.len() / (rows * k * 2);
    let mut result = vec![0u8; panels * size];
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(16);
    let chunk = panels.div_ceil(workers);
    std::thread::scope(|scope| {
        for (block, out) in result.chunks_mut(chunk * size).enumerate() {
            scope.spawn(move || {
                for (offset, panel) in out.chunks_exact_mut(size).enumerate() {
                    let start = (block * chunk + offset) * rows;
                    for (s, slice) in panel.chunks_exact_mut(128 * stripe * 2).enumerate() {
                        for (i, dst) in slice.chunks_exact_mut(stripe * 2).enumerate() {
                            let input = if i < rows { first } else { second.unwrap() };
                            let at = ((start + i % rows) * k + s * stripe) * 2;
                            dst.copy_from_slice(&input[at..at + stripe * 2]);
                        }
                    }
                }
            });
        }
    });
    result
}

#[cfg(test)]
fn interleave(src: &[u8], k: usize, ways: usize, burst: usize) -> Vec<u8> {
    let panel = k * 256;
    let group = ways * panel;
    let bytes = burst * 4096;
    assert_eq!(src.len() % group, 0);
    assert_eq!(panel % bytes, 0);
    let mut dst = vec![0; src.len()];
    for (input, output) in src.chunks_exact(group).zip(dst.chunks_exact_mut(group)) {
        for (i, piece) in output.chunks_exact_mut(bytes).enumerate() {
            let offset = (i % ways) * panel + (i / ways) * bytes;
            piece.copy_from_slice(&input[offset..offset + bytes]);
        }
    }
    dst
}

#[cfg(test)]
#[test]
#[ignore = "Vulkan and MUSE_MODEL required"]
fn panel_sweep() -> Result<()> {
    use std::{path::Path, time::Instant};
    let model = std::env::var("MUSE_MODEL").unwrap();
    let cp = Checkpoint::open(Path::new(&model))?;
    let gpu = Gpu::open(None, Some(32))?;
    let sustained = std::env::var_os("MUSE_LONG").is_some();
    for (tag, n, k) in [
        ("pair", FF, H),
        ("down", H, FF),
        ("q", 4096, H),
        ("o", H, 4096),
    ] {
        if let Ok(ops) = std::env::var("MUSE_PANEL_OPS") {
            if !ops.split(',').any(|op| op == tag) {
                continue;
            }
        }
        let pair = tag == "pair";
        let mut d = Device::new(&gpu, false)?;
        d.enable_blocked()?;
        d.select_prefill("stage256n+quadpair+batch")?;
        let tensor = |key: &str| cp.tensor(&format!("{TEXT}.layers.0.{key}_proj.weight")).0;
        let raw = tensor(match tag {
            "pair" => "mlp.gate",
            "down" => "mlp.down",
            "o" => "self_attn.o",
            _ => "self_attn.q",
        });
        let second = pair.then(|| tensor("mlp.up"));
        let x = (0..256 * k)
            .flat_map(|p| {
                half::f16::from_f32(((p.wrapping_mul(2654435761) >> 8) % 4093) as f32 / 2046. - 1.)
                    .to_le_bytes()
            })
            .collect::<Vec<_>>();
        let x = d.upload(&x)?;
        let w = d.upload(&prefill::parallel_blocks(raw, k as usize, n as usize))?;
        let up = if let Some(bytes) = second {
            d.upload(&prefill::parallel_blocks(bytes, k as usize, n as usize))?
        } else {
            w
        };
        let alt = d.scratch(n, k)?;
        let y = d.scratch(256, if pair { n / 2 } else { n })?;
        let refs = if pair { "gate_up" } else { "stage256n" };
        let grid = (1, if pair { n / 64 } else { n / 128 });
        let params = [256, n, k];
        let mut reference = vec![];
        let mut layouts = vec![
            (
                64,
                64,
                vec![
                    "base",
                    "plain",
                    "LATE",
                    "SWAP",
                    "EARLY",
                    "REVERSE",
                    "LATE+EARLY",
                    "SWAP+EARLY",
                ],
            ),
            (64, 32, vec!["plain", "LATE", "EARLY"]),
            (64, 16, vec!["plain", "LATE", "EARLY"]),
            (64, 8, vec!["plain", "LATE", "EARLY"]),
            (32, 32, vec!["plain", "EARLY", "BUFS=2", "BUFS=2+LATE"]),
            (32, 8, vec!["BUFS=2", "BUFS=2+LATE"]),
            (16, 16, vec!["plain", "BUFS=2", "BUFS=2+LATE", "base"]),
        ];
        if let Ok(spec) = std::env::var("MUSE_PANELS") {
            layouts = vec![(64, 64, vec!["base"])];
            for s in spec.split(',') {
                let mut pieces = s.split('/');
                layouts.push((
                    pieces.next().unwrap().parse().unwrap(),
                    pieces.next().unwrap().parse().unwrap(),
                    vec![Box::leak(
                        pieces.next().unwrap().to_string().into_boxed_str(),
                    )],
                ));
            }
            layouts.push((64, 64, vec!["base"]));
        }
        let reps = if sustained { 16 } else { 3 };
        let mut last = (0, 0, 0);
        let mut arranged = vec![];
        for (bk, stripe, options) in layouts {
            for option in options {
                let mut grid = grid;
                let (shader, b, c) = if option == "base" {
                    (refs, w, up)
                } else {
                    let parse = |prefix: &str, default: usize| {
                        option
                            .split('+')
                            .find_map(|s| s.strip_prefix(prefix))
                            .map_or(default, |s| s.parse().unwrap())
                    };
                    let ways = parse("WAYS=", 1);
                    let burst = parse("BURST=", bk / 16);
                    if grid.1 as usize % ways != 0 {
                        continue;
                    }
                    if stripe != last.0 {
                        arranged = arrange(raw, second, k as usize, bk, stripe);
                    }
                    if (stripe, ways, burst) != last {
                        if ways == 1 {
                            d.arena.upload(&gpu, alt, 0, &arranged)?;
                        } else {
                            d.arena.upload(
                                &gpu,
                                alt,
                                0,
                                &interleave(&arranged, k as usize, ways, burst),
                            )?;
                        }
                        last = (stripe, ways, burst);
                    }
                    let name: &'static str =
                        Box::leak(format!("panel_{bk}_{stripe}_{option}").into_boxed_str());
                    let (dep, unit) = (format!("BK={bk}"), format!("D={stripe}"));
                    let mut flags = vec![dep.as_str(), unit.as_str()];
                    if pair {
                        flags.push("PAIR");
                    }
                    if option != "plain" {
                        flags.extend(option.split('+'));
                    }
                    if std::env::var_os("MUSE_PANEL_ORIGINAL").is_some() {
                        flags.push("ORIGINAL");
                    }
                    if option.contains("PANELS=") {
                        let panels = parse("PANELS=", 1) as u32;
                        assert!(matches!(panels, 1 | 2) && grid.1 % panels == 0);
                        assert!(matches!(bk, 16 | 32 | 64) && (stripe == 64 || stripe == bk));
                        assert!(
                            (bk + 8) * (256 + 128 * panels as usize) * 2 * parse("BUFS=", 1)
                                <= 65536
                        );
                        grid.1 /= panels;
                        d.compile(name, include_str!("adjacent.comp"), 4, &flags)?;
                    } else if option.contains("JOIN") {
                        let fixed = format!("FIXED={k}");
                        flags.extend(["RM=4", "RN=4", "SM=4", "SN=2", "BLOCK_W"]);
                        if !option.split('+').any(|s| s.starts_with("PAD=")) {
                            flags.push("PAD=8");
                        }
                        if option.contains("CONST_K") {
                            flags.push(&fixed);
                        }
                        d.compile(name, include_str!("staged.comp"), 4, &flags)?;
                    } else {
                        d.compile(name, include_str!("panel.comp"), 4, &flags)?;
                    }
                    (name, alt, alt)
                };
                let mut times = vec![];
                let warm = if sustained && std::env::var_os("MUSE_PANEL_SHORT_WARMUP").is_none() {
                    if pair {
                        2
                    } else if tag == "down" {
                        3
                    } else {
                        9
                    }
                } else {
                    1
                };
                for run in 0..warm + if sustained { 5 } else { 3 } {
                    let cb = gpu.begin(true)?;
                    for _ in 0..reps {
                        d.run(
                            cb,
                            shader,
                            &[x.into(), b.into(), c.into(), y.into()],
                            grid,
                            &params,
                        );
                    }
                    gpu.barrier_to_host(cb);
                    let start = Instant::now();
                    d.finish(cb)?;
                    if run >= warm {
                        times.push(start.elapsed().as_secs_f64() * 1000. / reps as f64);
                    }
                }
                times.sort_by(f64::total_cmp);
                let ms = times[times.len() / 2];
                let got = d.arena.download(&gpu, y, 0, y.size as usize)?;
                if reference.is_empty() {
                    reference = got.clone();
                }
                let diffs = reference.iter().zip(&got).filter(|(x, y)| x != y).count();
                println!(
                    "PANEL {tag} {bk}/{stripe}/{option} {ms:.5} {:.5} {diffs}",
                    512. * n as f64 * k as f64 * (if pair { 2. } else { 1. }) / ms / 1e9
                );
                assert_eq!(diffs, 0, "{shader}: mismatching bytes");
            }
        }
    }
    Ok(())
}

#[test]
fn panel_offsets_preserve_bf16_words() {
    // Exercise arrangements of arbitrary words (also zeros, NaNs and infinities).
    let k = 256;
    let n = 512;
    let matrix = |seed: usize| {
        (0..n * k)
            .flat_map(|i| ((i * 71 + i / 256 + seed) as u16).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let gate = matrix(0);
    let up = matrix(32768);
    for stripe in [8, 16, 32, 64] {
        let single = arrange(&gate, None, k, 64, stripe);
        assert!(single == prefill::reorder(&gate, k, n, 128, stripe));
        let pair = arrange(&gate, Some(&up), k, 64, stripe);
        for (src, offset) in [(&gate, 0), (&up, 64)] {
            for row in 0..n {
                for col in 0..k {
                    let addr = ((row / 64) * 128 * k
                        + (col / stripe) * 128 * stripe
                        + (offset + row % 64) * stripe
                        + col % stripe)
                        * 2;
                    let raw = (row * k + col) * 2;
                    assert_eq!(&pair[addr..addr + 2], &src[raw..raw + 2]);
                }
            }
        }
        for ways in [2, 4] {
            let fused = interleave(&pair, k, ways, 1);
            let block = 128 * k * 2 / 4096;
            for (i, piece) in pair.chunks_exact(4096).enumerate() {
                let dest =
                    ((i / block / ways * block + i % block) * ways + i / block % ways) * 4096;
                assert!(piece == &fused[dest..dest + 4096]);
            }
        }
    }
}
