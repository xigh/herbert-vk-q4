use super::*;

fn matches(reference: &[f32], actual: &[f32], tolerance: f32) {
    assert_eq!(reference.len(), actual.len());
    for (i, (&a, &b)) in reference.iter().zip(actual).enumerate() {
        assert!(
            (a - b).abs() <= tolerance * (1.0 + a.abs()),
            "element {i}: expected {a}, got {b}"
        );
    }
}

#[test]
#[ignore = "requires Vulkan subgroup 32 and glslc"]
fn gpu_projections() -> Result<()> {
    let gpu = Gpu::open(None, Some(32))?;
    let mut d = Device::new(&gpu, false)?;
    for (n, k, q4) in [(64, 1176, false), (256, 256, true), (128, 6656, false)] {
        let mut data = vec![];
        let mut weights = vec![];
        if q4 {
            for i in 0..n * k / 32 {
                data.extend_from_slice(&half::f16::from_f32(0.125).to_le_bytes());
                data.extend_from_slice(&half::f16::from_f32(-1.).to_le_bytes());
                for j in 0..16 {
                    let byte = (i * 17 + j * 31) as u8;
                    data.push(byte);
                    weights.extend([(byte & 15) as f32 / 8. - 1., (byte >> 4) as f32 / 8. - 1.]);
                }
            }
        } else {
            for i in 0..n * k {
                let b = half::bf16::from_f32(((i * 97 % 111) as f32 - 55.) / 57.);
                data.extend_from_slice(&b.to_le_bytes());
                weights.push(b.to_f32());
            }
        }
        let linear = Linear {
            w: d.upload(&data)?.into(),
            b: None,
            n,
            k,
            q4,
        };
        for m in [1, 5, 33] {
            let input = (0..m * k)
                .map(|i| ((i * 13 % 59) as f32 - 29.) / 32.)
                .collect::<Vec<_>>();
            let x = d.upload(bytes(&input))?;
            let y = d.scratch(m, n)?;
            let cb = gpu.begin(true)?;
            linear.apply(&d, cb, m, x, y, false);
            d.finish(cb)?;
            let actual = floats(d.arena.download(&gpu, y, 0, (m * n * 4) as usize)?);
            let mut reference = vec![];
            for row in input.chunks_exact(k as usize) {
                for w in weights.chunks_exact(k as usize) {
                    reference.push(row.iter().zip(w).map(|(x, w)| x * w).sum());
                }
            }
            matches(&reference, &actual, 1e-4);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan subgroup 32 and glslc"]
fn gpu_attention_ring() -> Result<()> {
    let gpu = Gpu::open(None, Some(32))?;
    let mut d = Device::new(&gpu, false)?;
    let cap = 2303;
    let pos = 2360;
    let rows = 256;
    let q = d.scratch(rows, 4096)?;
    let gate = d.scratch(rows, 4096)?;
    let out = d.scratch(rows, 4096)?;
    let keys = d.scratch(cap, 128)?;
    for buf in [q, gate, keys] {
        d.arena.zero(&gpu, buf)?;
    }
    // A nonzero value in each head for the oldest row and the last row.
    // Zero Q makes every unmasked value equiprobable. Gate sigmoid(0)=1/2.
    let mut raw = vec![0u8; cap as usize * 512];
    for (row, v) in [(pos - 2047, 1.), (pos + rows - 1, 2.)] {
        let offset = (row % cap * 512) as usize;
        for pair in raw[offset..offset + 512].chunks_exact_mut(2) {
            pair.copy_from_slice(&half::f16::from_f32(v).to_le_bytes());
        }
    }
    let values = d.upload(&raw)?;
    let cb = gpu.begin(true)?;
    d.run(
        cb,
        "attention",
        &[
            q.into(),
            keys.into(),
            values.into(),
            gate.into(),
            out.into(),
        ],
        (32, rows),
        &[pos, cap, 1, 0],
    );
    d.finish(cb)?;
    let actual = floats(d.arena.download(&gpu, out, 0, out.size as usize)?);
    for (r, chunk) in actual.chunks_exact(4096).enumerate() {
        let want = match r {
            0 => 1. / 4096.,
            255 => 2. / 4096.,
            _ => 0.,
        };
        matches(&vec![want; 4096], chunk, 1e-7);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan subgroup 32 and glslc"]
fn gpu_norms() -> Result<()> {
    let gpu = Gpu::open(None, Some(32))?;
    let mut d = Device::new(&gpu, true)?;
    let x = (0..H)
        .map(|i| (i % 37) as f32 / 16. - 1.)
        .collect::<Vec<_>>();
    let data = d.upload(bytes(&x))?;
    let w = d.upload(&half::bf16::from_f32(0.25).to_le_bytes().repeat(H as usize))?;
    let y = d.scratch(1, H)?;
    for mode in 0..5 {
        d.arena.upload(&gpu, y, 0, bytes(&x))?;
        let cb = gpu.begin(true)?;
        d.norm(cb, 1, H, mode, data, w, w, y);
        d.finish(cb)?;
        let mean = if mode == 4 {
            x.iter().sum::<f32>() / H as f32
        } else {
            0.
        };
        let rms = (x.iter().map(|a| (a - mean).powi(2)).sum::<f32>() / H as f32
            + if mode == 2 { 1e-8 } else { 1e-5 })
        .sqrt();
        let reference = x
            .iter()
            .map(|&v| {
                let z = (v - mean) / rms;
                match mode {
                    0 => z,
                    1 => z * 1.25,
                    2 => v + z * 1.25,
                    3 => z * 0.25,
                    _ => z * 0.25 + 0.25,
                }
            })
            .collect::<Vec<_>>();
        matches(
            &reference,
            &floats(d.arena.download(&gpu, y, 0, y.size as usize)?),
            1e-5,
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan subgroup 32 and glslc"]
fn gpu_gqa_rope_and_gate() -> Result<()> {
    let gpu = Gpu::open(None, Some(32))?;
    const ROWS: usize = 17;
    let input = |width, seed| {
        (0..ROWS * width)
            .map(|i| ((i * seed % 97) as f32 - 48.) / 47.)
            .collect::<Vec<_>>()
    };
    let query = input(4096, 29usize);
    let key = input(256, 43usize);
    let val = input(256, 31usize);
    let gate = input(4096, 11usize);
    for f32_cache in [false, true] {
        let mut d = Device::with_format(&gpu, false, f32_cache)?;
        let ck = d.scratch(ROWS as u32, 256)?;
        let cv = d.scratch(ROWS as u32, 256)?;
        let q = d.upload(bytes(&query))?;
        let k = d.upload(bytes(&key))?;
        let v = d.upload(bytes(&val))?;
        let g = d.upload(bytes(&gate))?;
        let out = d.scratch(ROWS as u32, 4096)?;
        for rope in [true, false] {
            d.arena.upload(&gpu, q, 0, bytes(&query))?;
            let cb = gpu.begin(true)?;
            let params = [0, ROWS as u32, rope as u32, 0];
            d.run(
                cb,
                "heads",
                &[q.into(), k.into(), v.into(), ck.into(), cv.into()],
                (34, ROWS as u32),
                &params,
            );
            d.run(
                cb,
                "attention",
                &[q.into(), ck.into(), cv.into(), g.into(), out.into()],
                (32, ROWS as u32),
                &params,
            );
            d.finish(cb)?;
            let got = floats(d.arena.download(&gpu, out, 0, out.size as usize)?);
            if !f32_cache && gpu.coopmat_half_tiles.contains(&(16, 16, 16)) {
                for mode in [
                    "stage256n+flow",
                    "stage256n+duo",
                    "stage256n+quad",
                    "stage256n+tile+batch",
                    "stage256n+tile2+batch",
                ] {
                    d.select_prefill(mode)?;
                    let (name, group) = d.flow.gqa.unwrap();
                    d.arena.upload(&gpu, q, 0, bytes(&query))?;
                    for buf in [ck, cv, out] {
                        d.arena.zero(&gpu, buf)?;
                    }
                    let cb = gpu.begin(true)?;
                    d.run(
                        cb,
                        "kv_only",
                        &[q.into(), k.into(), v.into(), ck.into(), cv.into()],
                        (2, ROWS as u32),
                        &params,
                    );
                    d.run(
                        cb,
                        name,
                        &[q.into(), ck.into(), cv.into(), g.into(), out.into()],
                        (32 / group, ROWS as u32),
                        &params,
                    );
                    d.finish(cb)?;
                    matches(
                        &got,
                        &floats(d.arena.download(&gpu, out, 0, out.size as usize)?),
                        1e-5,
                    );
                }
            }
            let transform = |src: &[f32], pos: usize| {
                let mut a = [0f64; 128];
                let r = (src[..128].iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / 128. + 1e-5)
                    .sqrt();
                for j in 0..64 {
                    let theta = if rope {
                        pos as f64 * 500000f64.powf(-(j as f64) / 64.)
                    } else {
                        0.
                    };
                    let (s, c) = theta.sin_cos();
                    let (x, y) = (src[j] as f64, src[j + 64] as f64);
                    a[j] = (x * c - y * s) / r;
                    a[j + 64] = (x * s + y * c) / r;
                }
                a
            };
            for h in [0, 15, 16, 31] {
                for r in [0, 1, 7, 16] {
                    let a = r * 4096 + h * 128;
                    let b = h / 16 * 128;
                    let query = transform(&query[a..], r);
                    let p = (0..=r)
                        .map(|i| {
                            let key = transform(&key[b + i * 256..], i);
                            (key.iter().zip(query).map(|(k, q)| k * q).sum::<f64>() * 3.87
                                / 128f64.sqrt())
                            .exp()
                        })
                        .collect::<Vec<_>>();
                    let expected = (0..128)
                        .map(|j| {
                            let z = p
                                .iter()
                                .enumerate()
                                .map(|(i, w)| val[i * 256 + b + j] as f64 * w)
                                .sum::<f64>()
                                / p.iter().sum::<f64>();
                            z as f32 / (1. + (-gate[a + j]).exp())
                        })
                        .collect::<Vec<_>>();
                    matches(
                        &expected,
                        &got[a..a + 128],
                        if f32_cache { 2e-5 } else { 2e-3 },
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan subgroup 32, FP16 cooperative matrices and glslc"]
fn gpu_prefill_tails() -> Result<()> {
    let gpu = Gpu::open(None, Some(32))?;
    let mut d = Device::new(&gpu, false)?;
    let n = 256;
    let k = 256;
    // Exactly representable operands isolate indexing and accumulation errors.
    let data: Vec<_> = (0..n * k)
        .flat_map(|i| half::bf16::from_f32(((i * 97 % 111) as f32 - 55.) / 64.).to_le_bytes())
        .collect();
    let linear = Linear {
        w: d.upload(&data)?.into(),
        b: None,
        n,
        k,
        q4: false,
    };
    let y = d.scratch(257, n)?;
    let len = (256 * n * 4) as u64;
    let guard = vec![0x5a; n as usize * 4];
    for m in [1, 2, 17, 93, 174, 255] {
        let input = (0..m * k)
            .map(|i| ((i * 13 % 59) as f32 - 29.) / 32.)
            .collect::<Vec<_>>();
        let x = d.upload(bytes(&input))?;
        let mut reference = Vec::new();
        for name in [
            "base",
            "simt128",
            "wmma128w8",
            "vec128w8",
            "pipe128w8",
            "pipe128k64",
            "pipe256x64",
            "rte128k64",
            "stage128k64",
            "stage256k64",
        ] {
            d.select_prefill(name)?;
            d.arena.zero(&gpu, y)?;
            d.arena.upload(&gpu, y, len, &guard)?;
            let cb = gpu.begin(true)?;
            linear.apply(&d, cb, m, x, Range::part(y, 0, len), false);
            gpu.barrier_to_host(cb);
            d.finish(cb)?;
            let actual = floats(d.arena.download(&gpu, y, 0, (m * n * 4) as usize)?);
            assert_eq!(d.arena.download(&gpu, y, len, guard.len())?, guard);
            if name == "base" {
                assert!(actual.iter().any(|&v| v != 0.));
                reference = actual;
            } else {
                // The cooperative dot product can round partial sums differently.
                let tolerance = if name.starts_with("simt") || m == 1 {
                    0.
                } else {
                    1e-5
                };
                eprintln!(
                    "tail {m} {name} max_abs={}",
                    reference
                        .iter()
                        .zip(&actual)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0., f32::max)
                );
                matches(&reference, &actual, tolerance);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan subgroup 32, FP16 cooperative matrices and glslc"]
fn gpu_blocked() -> Result<()> {
    let gpu = Gpu::open(None, Some(32))?;
    let mut row = Device::new(&gpu, false)?;
    let mut block = Device::new(&gpu, false)?;
    block.enable_blocked()?;
    let n = 512;
    let k = 768;
    let data: Vec<_> = (0..n * k)
        .flat_map(|i| half::bf16::from_f32(((i * 97 % 111) as f32 - 55.) / 57.).to_le_bytes())
        .collect();
    let packed = prefill::reorder(&data, k as usize, n as usize, 128, 64);
    let original = Linear {
        w: row.upload(&data)?.into(),
        b: None,
        n,
        k,
        q4: false,
    };
    let blocked = Linear {
        w: block.upload(&packed)?.into(),
        b: None,
        n,
        k,
        q4: false,
    };
    let input = (0..256 * k)
        .map(|i| ((i * 13 % 59) as f32 - 29.) / 31.)
        .collect::<Vec<_>>();
    let x = row.upload(bytes(&input))?;
    let y = row.scratch(256, n)?;
    for mode in [
        "base",
        "simt128",
        "pipe128k64",
        "rte128k64",
        "stage128k64",
        "stage256k64",
        "stage256k64+attn",
        "stage256f",
        "stage256f+kv",
        "stage256n",
        "stage256n+kv",
        "stage128c",
        "stage128split",
    ] {
        row.select_prefill(mode)?;
        block.select_prefill(mode)?;
        for m in [1, 17, 255, 256] {
            let mut reference = Vec::new();
            for (device, linear) in [(&mut row, &original), (&mut block, &blocked)] {
                device.arena.zero(&gpu, y)?;
                let cb = gpu.begin(true)?;
                linear.apply(device, cb, m, x, y, false);
                gpu.barrier_to_host(cb);
                device.finish(cb)?;
                let got = floats(device.arena.download(&gpu, y, 0, (m * n * 4) as usize)?);
                if reference.is_empty() {
                    reference = got;
                } else {
                    matches(&reference, &got, 0.);
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan subgroup 32, FP16 cooperative matrices and glslc"]
fn gpu_fused_inputs() -> Result<()> {
    let gpu = Gpu::open(None, Some(32))?;
    for f32_cache in [false, true] {
        let mut d = Device::with_format(&gpu, false, f32_cache)?;
        d.select_prefill("stage256f")?;
        let rows = 17;
        let values = (0..256 * FF)
            .map(|p| (((p.wrapping_mul(2654435761) >> 8) % 4093) as f32 - 2046.) / 2046.)
            .collect::<Vec<_>>();
        let x = d.upload(bytes(&values))?;
        let z = d.upload(bytes(&values))?;
        let half_values: Vec<_> = values[..rows as usize * 256]
            .iter()
            .flat_map(|&f| half::f16::from_f32(f).to_le_bytes())
            .collect();
        let half_cache = d.upload(&half_values)?;
        let w = d.upload(&half::bf16::from_f32(0.25).to_le_bytes().repeat(H as usize))?;
        let a = d.packed_x.unwrap();
        let other = d.scratch(256, FF / 2)?;
        let tmp = d.scratch(256, H)?;
        // Compare the producer's active rows to its ordinary FP32 output
        // followed by a standalone conversion in the same command buffer.
        for (op, width) in [(0, H), (1, 4096), (2, FF)] {
            let cb = gpu.begin(true)?;
            let raw = match op {
                0 => {
                    d.run(
                        cb,
                        "norm_packed",
                        &[x.into(), w.into(), w.into(), tmp.into(), a.into()],
                        (rows, 1),
                        &[width, 0],
                    );
                    d.norm(cb, rows, width, 1, x, w, w, tmp);
                    tmp
                }
                1 => {
                    for (kernel, out) in [("attention_packed", a), ("attention", tmp)] {
                        let cache = if f32_cache { z } else { half_cache };
                        d.run(
                            cb,
                            kernel,
                            &[x.into(), cache.into(), cache.into(), z.into(), out.into()],
                            (32, rows),
                            &[0, rows, 0, 0, 0],
                        );
                    }
                    tmp
                }
                _ => {
                    d.run(
                        cb,
                        "swiglu_packed",
                        &[x.into(), a.into(), z.into()],
                        (FF / 2, 1),
                        &[rows, width, 64],
                    );
                    d.element(cb, rows, width, 0, x, z, 0);
                    x
                }
            };
            d.run(
                cb,
                "pack_input",
                &[raw.into(), other.into()],
                (width / 2, 1),
                &[rows, width, 64],
            );
            gpu.barrier_to_host(cb);
            d.finish(cb)?;
            let size = (width * 256 * 2) as usize;
            let expected = d.arena.download(&gpu, other, 0, size)?;
            let got = d.arena.download(&gpu, a, 0, size)?;
            let mut deviations = vec![];
            for (p, q) in expected
                .chunks_exact(256 * 128)
                .zip(got.chunks_exact(256 * 128))
            {
                let len = rows as usize * 128;
                for (u, v) in p[..len].chunks_exact(2).zip(q[..len].chunks_exact(2)) {
                    if u != v {
                        let read = |b: &[u8]| half::f16::from_le_bytes([b[0], b[1]]).to_f32();
                        deviations.push((read(u), read(v)));
                    }
                }
            }
            eprintln!(
                "op {op} f32 {f32_cache} differences {} {:?}",
                deviations.len(),
                &deviations[..deviations.len().min(4)]
            );
            // Storing attention directly can change contraction before the
            // half conversion. Bound it to adjacent FP16 values and report
            // every discrepancy count. Norm and SwiGLU must match exactly.
            for &(want, got) in &deviations {
                assert_eq!(op, 1);
                assert!(want.is_finite() && got.is_finite());
                let bits = |f| half::f16::from_f32(f).to_bits();
                assert!(want == got || bits(want).abs_diff(bits(got)) == 1);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware and glslc required"]
fn gpu_split_residual() -> Result<()> {
    let gpu = Gpu::open(None, Some(32))?;
    let mut d = Device::new(&gpu, false)?;
    let n = 256;
    let k = 256;
    let data: Vec<_> = (0..n * k)
        .flat_map(|i| half::bf16::from_f32(((i * 97 % 111) as f32 - 55.) / 57.).to_le_bytes())
        .collect();
    let w = Linear {
        w: d.upload(&data)?.into(),
        b: None,
        n,
        k,
        q4: false,
    };
    let values = (0..256 * k)
        .map(|p| (((p.wrapping_mul(2654435761) >> 8) % 4093) as f32 - 2046.) / 2046.)
        .collect::<Vec<_>>();
    let x = d.upload(bytes(&values))?;
    let y = d.scratch(256, n)?;
    let mut reference = Vec::new();
    let mut initial = 0.;
    for name in ["base", "stage128k64", "stage128c", "stage128split"] {
        d.select_prefill(name)?;
        let cb = gpu.begin(true)?;
        w.apply(&d, cb, 256, x, y, false);
        gpu.barrier_to_host(cb);
        d.finish(cb)?;
        let result = floats(d.arena.download(&gpu, y, 0, y.size as usize)?);
        if name == "base" {
            reference = result;
            continue;
        }
        let rms = (result
            .iter()
            .zip(&reference)
            .map(|(x, y)| (x - y).powi(2) as f64)
            .sum::<f64>()
            / result.len() as f64)
            .sqrt();
        let count = if let Some(low) = d.residual {
            d.arena
                .download(&gpu, low, 0, (256 * k * 2) as usize)?
                .chunks_exact(2)
                .filter(|v| u16::from_le_bytes([v[0], v[1]]) & 0x7fff != 0)
                .count()
        } else {
            0
        };
        eprintln!("{name} nonzero {count} rms {rms}");
        if name == "stage128k64" {
            initial = rms;
        }
        if name == "stage128split" {
            assert!(count > 32000 && rms < initial * 0.1);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan subgroup 32, cooperative matrices and glslc"]
fn gpu_flow() -> Result<()> {
    let gpu = Gpu::open(None, Some(32))?;
    let mut d = Device::new(&gpu, false)?;
    d.enable_blocked()?;
    d.select_prefill("stage256n+post")?;
    let data = |len: u32, seed: u32| {
        (0..len)
            .map(|p| (((p + seed).wrapping_mul(2654435761) >> 8) % 4093) as f32 / 4096. - 0.5)
            .collect::<Vec<_>>()
    };
    let bf = |len, seed| {
        data(len, seed)
            .into_iter()
            .flat_map(|x| half::bf16::from_f32(x).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let m = 256;
    let x = d.upload(bytes(&data(m * H, 3)))?;
    let state = data(m * H, 71);
    let s = d.upload(bytes(&state))?;
    let alt = d.upload(bytes(&state))?;
    let post = d.upload(&bf(H, 23))?;
    let pre = d.upload(&bf(H, 31))?;
    let y = d.scratch(m, H)?;
    let a = d.scratch(m, H / 2)?;
    let b = d.scratch(m, H / 2)?;
    let cb = gpu.begin(true)?;
    d.norm(cb, m, H, 2, x, post, post, s);
    d.run(
        cb,
        "norm_packed",
        &[s.into(), pre.into(), pre.into(), y.into(), a.into()],
        (m, 1),
        &[H, 0],
    );
    d.residual(cb, m, x, post, pre, alt, b);
    d.finish(cb)?;
    let unpack = |v: Vec<u8>| {
        v.chunks_exact(2)
            .map(|x| half::f16::from_le_bytes([x[0], x[1]]).to_f32())
            .collect::<Vec<_>>()
    };
    matches(
        &floats(d.arena.download(&gpu, s, 0, s.size as usize)?),
        &floats(d.arena.download(&gpu, alt, 0, alt.size as usize)?),
        1e-6,
    );
    matches(
        &unpack(d.arena.download(&gpu, a, 0, a.size as usize)?),
        &unpack(d.arena.download(&gpu, b, 0, b.size as usize)?),
        1e-3,
    );
    if !gpu.coopmat_f16acc {
        eprintln!("no FP16 accumulator store for pair");
        return Ok(());
    }
    d.select_prefill("stage256n+pair")?;
    let (n, k) = (256, 256);
    let panel = |seed| prefill::reorder(&bf(k * n, seed), k as usize, n as usize, 128, 64);
    let gate = d.upload(&panel(17))?;
    let up = d.upload(&panel(379))?;
    let g = d.scratch(m, n)?;
    let u = d.scratch(m, n)?;
    let reference = d.scratch(m, n / 2)?;
    let actual = d.scratch(m, n / 2)?;
    let cb = gpu.begin(true)?;
    for (w, out) in [(gate, g), (up, u)] {
        d.run(
            cb,
            "stage256n",
            &[a.into(), w.into(), w.into(), out.into()],
            (1, n / 128),
            &[m, n, k],
        );
    }
    d.run(
        cb,
        "swiglu_packed",
        &[g.into(), reference.into(), u.into()],
        (n / 2, 1),
        &[m, n, 64],
    );
    d.run(
        cb,
        "gate_up",
        &[a.into(), gate.into(), up.into(), actual.into()],
        (1, n / 64),
        &[m, n, k],
    );
    d.finish(cb)?;
    matches(
        &unpack(
            d.arena
                .download(&gpu, reference, 0, reference.size as usize)?,
        ),
        &unpack(d.arena.download(&gpu, actual, 0, actual.size as usize)?),
        1e-3,
    );
    Ok(())
}

#[test]
#[ignore = "Vulkan and cooperative matrices required"]
fn gpu_joint_views() -> Result<()> {
    let gpu = Gpu::open(None, Some(32))?;
    let mut d = Device::new(&gpu, false)?;
    d.enable_joint()?;
    let k = 256;
    let data = |rows: u32, seed: u32| {
        (0..rows * k)
            .flat_map(|i| {
                half::bf16::from_f32(
                    (((i + seed).wrapping_mul(2654435761) >> 8) % 4093) as f32 / 4096. - 0.5,
                )
                .to_le_bytes()
            })
            .collect::<Vec<_>>()
    };
    let a = data(256, 0);
    let b = data(256, 391);
    let interleaved = d.upload(&panel::arrange(&a, Some(&b), k as usize, 64, 64))?;
    let x = d.upload(bytes(
        &(0..256 * k)
            .map(|p| ((p * 113) % 4093) as f32 / 2048. - 1.)
            .collect::<Vec<_>>(),
    ))?;
    let y = d.scratch(256, 256)?;
    for (offset, bytes) in [(0, a), (8192, b)] {
        let row = d.upload(&bytes)?;
        for m in [1u32, 17, 256] {
            let mut reference = vec![];
            for (name, weight) in [
                (if m == 1 { "mv" } else { "mm" }, row.into()),
                (
                    if m == 1 { "mv_joint" } else { "mm_joint" },
                    Range::part(interleaved, offset, interleaved.size - offset),
                ),
            ] {
                d.arena.zero(&gpu, y)?;
                let cb = gpu.begin(true)?;
                d.run(
                    cb,
                    name,
                    &[x.into(), weight, weight, y.into()],
                    if m == 1 { (64, 1) } else { (8, m.div_ceil(32)) },
                    &[m, 256, k],
                );
                d.finish(cb)?;
                let got = d.arena.download(&gpu, y, 0, m as usize * 1024)?;
                if reference.is_empty() {
                    reference = got;
                } else {
                    assert!(got == reference, "joint projection {offset}/{m}");
                }
            }
        }
    }
    d.select_prefill("stage256n+quadpair+batch+wide")?;
    let raw = data(panel::QKVG, 122);
    let w = d.upload(&prefill::parallel_blocks(
        &raw,
        k as usize,
        panel::QKVG as usize,
    ))?;
    let packed = d.packed_x.unwrap();
    let wide = d.scratch(256, panel::QKVG)?;
    let single = d.scratch(256, panel::QKVG)?;
    let cb = gpu.begin(true)?;
    d.run(
        cb,
        "pack_input",
        &[x.into(), packed.into()],
        (k / 2, 1),
        &[256, k, 64],
    );
    d.run(
        cb,
        "qkvg_joint",
        &[packed.into(), w.into(), w.into(), wide.into()],
        (1, panel::QKVG / 128),
        &[256, panel::QKVG, k],
    );
    for (base, n) in [(0, 4096), (4096, 4096), (8192, 256), (8448, 256)] {
        let src = Range::part(w, u64::from(base * k * 2), u64::from(n * k * 2));
        let out = Range::part(single, u64::from(base * 1024), u64::from(n * 1024));
        d.run(
            cb,
            "stage256n",
            &[packed.into(), src, src, out],
            (1, n / 128),
            &[256, n, k],
        );
    }
    d.finish(cb)?;
    assert!(
        d.arena.download(&gpu, wide, 0, wide.size as usize)?
            == d.arena.download(&gpu, single, 0, single.size as usize)?
    );
    Ok(())
}

/// Check the conversion used for prepacked weights on the target driver.
/// All observed projection weights fit [-1, 1]. Keep both signs including
/// negative zero, and clamp the remaining codes to one for full workgroups.
#[test]
#[ignore = "mini RADV RTZ diagnostic, not a Vulkan portability requirement"]
fn mini_half_conversion() -> Result<()> {
    let gpu = Gpu::open(None, Some(32))?;
    let mut d = Device::new(&gpu, false)?;
    let input = (0..=u16::MAX)
        .flat_map(|v| ((v & 0x8000) | (v & 0x7fff).min(0x3f80)).to_le_bytes())
        .collect::<Vec<_>>();
    let src = d.upload(&input)?;
    let dst = d.scratch(1, (input.len() / 4) as u32)?;
    d.compile(
        "convert",
        include_str!("read-bandwidth.comp"),
        4,
        &["CONVERT"],
    )?;
    let cb = gpu.begin(true)?;
    d.run(
        cb,
        "convert",
        &[src.into(), src.into(), src.into(), dst.into()],
        (4, 1),
        &[],
    );
    gpu.barrier_to_host(cb);
    d.finish(cb)?;
    let raw = d.arena.download(&gpu, dst, 0, input.len())?;
    let mut checked = 0;
    let mut different = 0;
    for (word, converted) in input.chunks_exact(2).zip(raw.chunks_exact(2)) {
        let v = u16::from_le_bytes(word.try_into().unwrap());
        let x = half::bf16::from_bits(v & 0x7fff).to_f32();
        let near = half::f16::from_f32(x);
        let trunc = near.to_bits() - u16::from(near.to_f32() > x);
        let expected = (v & 0x8000) | trunc;
        let got = u16::from_le_bytes(converted.try_into().unwrap());
        if got != expected {
            if different < 5 {
                eprintln!("BF16 {v:04x} expected {expected:04x} got {got:04x}");
            }
            different += 1;
        }
        checked += 1;
    }
    eprintln!(
        "checked={checked} distinct={} differences={different}",
        2 * (0x3f80 + 1)
    );
    assert_eq!(different, 0);
    Ok(())
}

/// Identical values including exact FP16 subnormals. Exercise the row
/// layout and tiled GEMV/GEMM independently of the full joint64 campaign.
#[test]
#[ignore = "requires Vulkan subgroup 32, FP16 cooperative matrices and glslc"]
fn gpu_fp16_readers() -> Result<()> {
    let gpu = Gpu::open(None, Some(32))?;
    let (n, k) = (256, 512);
    let src = (0..n * k)
        .flat_map(|i| {
            let v = match i % 13 {
                0 => 2f32.powi(-24),
                1 => -2f32.powi(-20),
                _ => ((i * 97 % 111) as f32 - 55.) / 64.,
            };
            half::bf16::from_f32(v).to_le_bytes()
        })
        .collect::<Vec<_>>();
    let input = (0..256 * k)
        .map(|i| ((i * 13 % 59) as f32 - 29.) / 32.)
        .collect::<Vec<_>>();
    let mut baseline = Vec::new();
    for (storage, blocked) in [
        (Storage::Bf16, false),
        (Storage::Fp16, false),
        (Storage::Fp16Rtz, true),
    ] {
        let mut d = Device::with_storage(&gpu, false, false, storage)?;
        let data = d.load_words(&src)?;
        let packed;
        let weights = if blocked {
            d.enable_blocked()?;
            packed = prefill::parallel_blocks(&data, k as usize, n as usize);
            &packed[..]
        } else {
            data.as_ref()
        };
        let lin = Linear {
            w: d.upload(weights)?.into(),
            b: None,
            n,
            k,
            q4: false,
        };
        let x = d.upload(bytes(&input))?;
        let y = d.scratch(256, n)?;
        let mut index = 0;
        for mode in [
            "base",
            "simt128",
            "pipe128k64",
            "rte128k64",
            "stage256k64",
            "stage128split",
        ] {
            d.select_prefill(mode)?;
            for m in [1, 17, 256] {
                d.arena.zero(&gpu, y)?;
                let cb = gpu.begin(true)?;
                lin.apply(&d, cb, m, x, y, false);
                gpu.barrier_to_host(cb);
                d.finish(cb)?;
                let got = floats(d.arena.download(&gpu, y, 0, (m * n * 4) as usize)?);
                if storage == Storage::Bf16 {
                    baseline.push(got);
                } else {
                    matches(&baseline[index], &got, 0.);
                }
                index += 1;
            }
        }
    }
    Ok(())
}

/// Fresh load, ten balanced pairs per prompt. Compare the chosen MLP
/// order against shared, including the second tile with ring attention.
#[test]
#[ignore = "mini, full Muse checkpoint and replay fixtures"]
fn rows_replay() -> std::result::Result<(), Box<dyn std::error::Error>> {
    use serde_json::json;
    use std::{env, fs::File, path::Path, time::Instant};
    #[derive(serde::Deserialize)]
    struct Input {
        ids: Vec<u32>,
    }
    let (base, candidate) = if let Ok(name) = env::var("MUSE_EXTRA") {
        let base = "stage256n+quadpair+batch+wide+dual+shared+rows13x12+cut+gate";
        (base, format!("{base}+{name}"))
    } else if let Ok(name) = env::var("MUSE_BODY") {
        let base = "stage256n+quadpair+batch+wide+dual+shared+rows13x12+cut";
        (base, format!("{base}+{name}"))
    } else if let Ok(name) = env::var("MUSE_TILES") {
        let base = "stage256n+quadpair+batch+wide+dual+shared+rows13x12";
        (base, format!("{base}+{name}"))
    } else {
        let base = "stage256n+quadpair+batch+wide+dual+shared";
        (base, format!("{base}+rows{}", env::var("MUSE_ROWS")?))
    };
    let modes = [base, candidate.as_str()];
    assert_eq!(env::var("MUSE_WEIGHTS")?, "fp16");
    assert_eq!(env::var("MUSE_LAYOUT")?, "joint64");
    let load = |name: &str| -> std::result::Result<Vec<u32>, Box<dyn std::error::Error>> {
        Ok(serde_json::from_reader::<_, Input>(File::open(
            Path::new(&env::var("MUSE_FIXTURES")?).join(name),
        )?)?
        .ids)
    };
    let a = load("input256.json")?;
    let b = load("code.json")?;
    let long = [a.as_slice(), b.as_slice()].concat();
    let prompts = [a, b, long];
    let cp = Checkpoint::open(Path::new(&env::var("MUSE_MODEL")?))?;
    let gpu = Gpu::open(None, Some(32))?;
    let mut decoder = Decoder::new(&gpu, &cp, 512)?;
    let mut reference = Vec::new();
    for ids in &prompts {
        decoder.set_prefill(base)?;
        let logits = decoder.forward(ids, &[])?;
        decoder.set_prefill(&candidate)?;
        assert_eq!(logits, decoder.forward(ids, &[])?);
        reference.push(logits);
    }
    for round in 0..10 {
        for offset in 0..3 {
            let idx = (round + offset) % 3;
            let ids = &prompts[idx];
            for order in 0..2 {
                let mode = modes[(idx + round + order) % 2];
                decoder.set_prefill(mode)?;
                let start = Instant::now();
                let logits = decoder.forward(ids, &[])?;
                let ms = start.elapsed().as_secs_f64() * 1000.;
                assert_eq!(logits.len(), VOCAB as usize);
                assert!(logits
                    .iter()
                    .zip(&reference[idx])
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
                eprintln!(
                    "REPLAY {}",
                    json!({"mode":mode,"prompt":idx,"round":round,"tokens":ids.len(),"ms":ms})
                );
            }
        }
    }
    gpu.check()?;
    Ok(())
}
