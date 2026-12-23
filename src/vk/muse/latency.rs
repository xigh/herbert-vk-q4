//! Isolated auxiliary kernels. Check the first invocation on identical inputs,
//! then time batches of invocations to amortize submission latency.
use super::*;
use std::time::Instant;

#[test]
#[ignore = "requires Vulkan subgroup 32 and glslc"]
fn auxiliary_sweep() -> Result<()> {
    let gpu = Gpu::open(None, Some(32))?;
    let mut d = Device::new(&gpu, false)?;
    let data = |n: u32, seed: u32| {
        (0..n)
            .map(|i| {
                ((i.wrapping_mul(2654435761).wrapping_add(seed) >> 8) % 4093) as f32 / 2046. - 1.
            })
            .collect::<Vec<_>>()
    };
    let x = d.upload(bytes(&data(256 * H, 1)))?;
    let init = data(256 * H, 0x173400);
    let y = d.upload(bytes(&init))?;
    let out = d.scratch(256, H)?;
    let weights = |seed| {
        data(H, seed)
            .into_iter()
            .flat_map(|x| half::bf16::from_f32(x).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let post = d.upload(&weights(10))?;
    let pre = d.upload(&weights(0x2900000))?;
    let cache = |seed| {
        data(256 * 256, seed)
            .into_iter()
            .flat_map(|x| half::f16::from_f32(x).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let keys = d.upload(&cache(0x17300))?;
    let values = d.upload(&cache(0x7230000))?;
    for kind in ["residual", "packed", "float"] {
        let residual = kind == "residual";
        let packed = kind == "packed";
        let mut reference = vec![];
        let configs = if residual {
            vec![(0, 0, false), (0, 0, true), (0, 0, false)]
        } else {
            vec![
                (4, 2, false),
                (4, 4, false),
                (4, 2, true),
                (4, 4, true),
                (2, 4, true),
                (2, 8, true),
                (1, 8, true),
                (2, 4, false),
                (4, 2, false),
            ]
        };
        for (g, u, extra) in configs {
            let key = Box::leak(format!("aux_{kind}_{g}_{u}_{extra}").into_boxed_str());
            let (params, args, grid, out_size) = if residual {
                d.compile(
                    key,
                    include_str!("residual.comp"),
                    5,
                    if extra { &["PRELOAD"] } else { &[] },
                )?;
                ([0; 5], [x, post, pre, y, out], (256, 1), 256 * H * 2)
            } else {
                let (group, unroll) = (format!("GROUP={g}"), format!("UNROLL={u}"));
                let mut flags = vec![group.as_str(), unroll.as_str()];
                if packed {
                    flags.push("PACKED");
                }
                if extra {
                    flags.push("SCORES");
                }
                d.compile(key, include_str!("gqa.comp"), 5, &flags)?;
                (
                    [0, 256, 1, 0, 0],
                    [x, keys, values, y, out],
                    (32 / g, 256),
                    256 * 4096 * if packed { 2 } else { 4 },
                )
            };
            d.arena.upload(&gpu, y, 0, bytes(&init))?;
            let args = args.map(Range::from);
            let mut times = vec![];
            for run in 0..8 {
                let cb = gpu.begin(true)?;
                let count = if run == 0 { 1 } else { 64 };
                for _ in 0..count {
                    d.run(cb, key, &args, grid, &params);
                }
                gpu.barrier_to_host(cb);
                let start = Instant::now();
                d.finish(cb)?;
                let us = start.elapsed().as_secs_f64() * 1e6 / count as f64;
                if run == 0 {
                    let mut got = d.arena.download(&gpu, out, 0, out_size as usize)?;
                    if residual {
                        got.extend(d.arena.download(&gpu, y, 0, y.size as usize)?);
                    }
                    if reference.is_empty() {
                        reference = got.clone();
                    }
                    let diffs = reference.iter().zip(got).filter(|(x, y)| **x != *y).count();
                    assert_eq!(diffs, 0, "{key}");
                }
                if run >= 3 {
                    times.push(us);
                }
            }
            times.sort_by(f64::total_cmp);
            println!("AUX {kind} {g} {u} {extra} {:.3} 0", times[2]);
        }
    }
    Ok(())
}
