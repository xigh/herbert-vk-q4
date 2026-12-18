use herbert_vk::{
    model::gpt_oss::{Expert, EXPERTS, WIDTH},
    vk::{
        context::Gpu,
        gpt_oss::{attention, combine, project, project_routed, route, router_scores, swiglu},
        memory::{Arena, Buffer, Place},
        pipeline::{Pipeline, Range},
    },
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn parse_expert(data: &[u8], rows: usize) -> Result<(Expert<'_>, &[u8])> {
    let (codes, rest) = data
        .split_at_checked(rows * WIDTH / 2)
        .ok_or("short codes")?;
    let (scales, rest) = rest
        .split_at_checked(rows * WIDTH / 32)
        .ok_or("short scales")?;
    let (bias_bf16, rest) = rest.split_at_checked(rows * 2).ok_or("short bias")?;
    if scales.iter().any(|e| !(1..=254).contains(e)) {
        return Err("exceptional MXFP4 exponent in expert".into());
    }
    Ok((
        Expert {
            blocks: codes,
            scales,
            bias_bf16,
            rows,
        },
        rest,
    ))
}

fn bf16(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(2)
        .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes([pair[0], pair[1]])) << 16))
        .collect()
}

fn bias(expert: &Expert<'_>) -> Vec<f32> {
    bf16(expert.bias_bf16)
}

fn upload_f32(arena: &mut Arena, gpu: &Gpu, data: &[f32]) -> Result<Buffer> {
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    Ok(arena.alloc_with(gpu, &bytes, Place::Device)?)
}

fn upload_expert(arena: &mut Arena, gpu: &Gpu, expert: &Expert<'_>) -> Result<[Buffer; 3]> {
    Ok([
        arena.alloc_with(gpu, expert.blocks, Place::Device)?,
        arena.alloc_with(gpu, expert.scales, Place::Device)?,
        upload_f32(arena, gpu, &bias(expert))?,
    ])
}

fn oracle(expert: &Expert<'_>, inputs: &[f64]) -> Vec<f64> {
    let lut = [
        0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.,
    ];
    let bias = bias(expert);
    let mut output = Vec::new();
    for x in inputs.chunks_exact(WIDTH) {
        for (row, bias) in bias.iter().enumerate() {
            let mut sum = f64::from(*bias);
            for (col, &value) in x.iter().enumerate() {
                let w = row * WIDTH + col;
                let code = (expert.blocks[w / 2] >> ((w % 2) * 4)) & 15;
                let scale = 2f64.powi(i32::from(expert.scales[w / 32]) - 127);
                sum += value * lut[usize::from(code)] * scale;
            }
            output.push(sum);
        }
    }
    output
}

fn compare(stage: &str, bytes: Vec<u8>, expected: &[f64]) -> Result<()> {
    if bytes.len() != expected.len() * 4 {
        return Err(format!("{stage}: output size mismatch").into());
    }
    let actual = bytes
        .chunks_exact(4)
        .map(|b| f64::from(f32::from_le_bytes(b.try_into().unwrap())));
    let mut error = 0.;
    let mut energy = 0.;
    let mut max: f64 = 0.;
    for (got, &want) in actual.zip(expected) {
        let delta = (got - want).abs();
        if !delta.is_finite() {
            return Err(format!("{stage}: nonfinite result").into());
        }
        error += delta * delta;
        energy += want * want;
        max = max.max(delta);
    }
    let relative = (error / energy).sqrt();
    println!("{stage}: relative L2 {relative:.6e}, max absolute {max:.6e}");
    if !relative.is_finite() || relative > 1e-5 {
        return Err(format!("{stage}: validation failed").into());
    }
    Ok(())
}

fn validate_route(arena: &mut Arena, gpu: &Gpu, batch: u32) -> Result<()> {
    let mut scores = Vec::new();
    for row in 0..batch as usize {
        for expert in 0..32 {
            // Alternating ties and negative logits test the inactive lanes of wave64.
            let n = (expert * 7 + row * 3) % if row % 2 == 0 { 13 } else { 32 };
            scores.push(n as f32 * 0.125 - 4.0);
        }
    }
    let input = upload_f32(arena, gpu, &scores)?;
    let size = u64::from(batch) * 16;
    let ids = arena.alloc(gpu, size, Place::Device)?;
    let weights = arena.alloc(gpu, size, Place::Device)?;
    let pipeline = Pipeline::new(gpu, &route(gpu.subgroup))?;
    let run = gpu
        .run_once(|cb| pipeline.dispatch(gpu, cb, &[input, ids, weights].map(Range::whole), batch));
    pipeline.destroy(gpu);
    run?;
    let got_ids = arena.download(gpu, ids, 0, size as usize)?;
    let mut expected = Vec::new();
    for (row, scores) in scores.chunks_exact(32).enumerate() {
        let mut order: Vec<_> = (0..32).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        let top = &order[..4];
        let normalizer: f64 = top
            .iter()
            .map(|&e| f64::from(scores[e] - scores[top[0]]).exp())
            .sum();
        for (slot, &expert) in top.iter().enumerate() {
            let index = (row * 4 + slot) * 4;
            if u32::from_le_bytes(got_ids[index..index + 4].try_into()?) != expert as u32 {
                return Err(format!("wrong expert on row {row} slot {slot}").into());
            }
            expected.push(f64::from(scores[expert] - scores[top[0]]).exp() / normalizer);
        }
    }
    println!("route: all {} expert IDs match the FP64 oracle", batch * 4);
    compare(
        "route softmax",
        arena.download(gpu, weights, 0, size as usize)?,
        &expected,
    )
}

fn upload_stack(arena: &mut Arena, gpu: &Gpu, experts: &[Expert<'_>]) -> Result<[Buffer; 3]> {
    let codes: Vec<_> = experts
        .iter()
        .flat_map(|e| e.blocks.iter().copied())
        .collect();
    let scales: Vec<_> = experts
        .iter()
        .flat_map(|e| e.scales.iter().copied())
        .collect();
    let biases: Vec<_> = experts.iter().flat_map(bias).collect();
    Ok([
        arena.alloc_with(gpu, &codes, Place::Device)?,
        arena.alloc_with(gpu, &scales, Place::Device)?,
        upload_f32(arena, gpu, &biases)?,
    ])
}

fn input(batch: u32) -> Vec<f32> {
    let mut seed = 42u32;
    (0..batch as usize * WIDTH)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 8388608. - 1.
        })
        .collect()
}

fn run_layer(data: &[u8], device: &str, batch: u32) -> Result<()> {
    let (router_weights, rest) = data
        .split_at_checked(EXPERTS * WIDTH * 2)
        .ok_or("short router weights")?;
    let (router_bias, mut rest) = rest
        .split_at_checked(EXPERTS * 2)
        .ok_or("short router bias")?;
    let router_weights = bf16(router_weights);
    let router_bias = bf16(router_bias);
    let mut gate = Vec::new();
    let mut down = Vec::new();
    for _ in 0..EXPERTS {
        let (g, after_gate) = parse_expert(rest, WIDTH * 2)?;
        let (d, after_down) = parse_expert(after_gate, WIDTH)?;
        gate.push(g);
        down.push(d);
        rest = after_down;
    }
    if !rest.is_empty() {
        return Err("unexpected trailing data".into());
    }
    let gpu = Gpu::open(Some(device), None)?;
    println!("{} · routed layer · batch {batch}", gpu.summary());
    let mut arena = Arena::new(&gpu)?;
    let gate_weights = upload_stack(&mut arena, &gpu, &gate)?;
    let down_weights = upload_stack(&mut arena, &gpu, &down)?;
    let rw = upload_f32(&mut arena, &gpu, &router_weights)?;
    let rb = upload_f32(&mut arena, &gpu, &router_bias)?;
    let input = input(batch);
    let x = upload_f32(&mut arena, &gpu, &input)?;
    let scalar_size = u64::from(batch) * 4;
    let size = scalar_size * WIDTH as u64;
    let logits = arena.alloc(&gpu, scalar_size * EXPERTS as u64, Place::Device)?;
    let ids = arena.alloc(&gpu, scalar_size * 4, Place::Device)?;
    let weights = arena.alloc(&gpu, scalar_size * 4, Place::Device)?;
    let gu = arena.alloc(&gpu, size * 8, Place::Device)?;
    let hidden = arena.alloc(&gpu, size * 4, Place::Device)?;
    let projected = arena.alloc(&gpu, size * 4, Place::Device)?;
    let output = arena.alloc(&gpu, size, Place::Device)?;
    let packed_lut = std::env::var_os("MXFP4_PACKED_LUT").is_some();
    let rows_per_group = std::env::var("MXFP4_ROWS_PER_GROUP")
        .ok()
        .map(|n| n.parse::<u32>())
        .transpose()?
        .unwrap_or(1);
    println!("packed LUT: {packed_lut}, projection rows per workgroup: {rows_per_group}");
    let kernels = [
        router_scores(gpu.subgroup),
        route(gpu.subgroup),
        project_routed(
            (WIDTH * 2) as u32,
            true,
            gpu.subgroup,
            packed_lut,
            rows_per_group,
        ),
        swiglu(batch * 4, gpu.subgroup),
        project_routed(
            WIDTH as u32,
            false,
            gpu.subgroup,
            packed_lut,
            rows_per_group,
        ),
        combine(batch, gpu.subgroup),
    ];
    let pipes = kernels
        .iter()
        .map(|k| Pipeline::new(&gpu, k))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let expert_groups = batch * 4 * WIDTH as u32;
    let token_groups = batch * WIDTH as u32;
    let run = || {
        gpu.run_once(|cb| {
            let [gw, gs, gb] = gate_weights;
            let [dw, ds, db] = down_weights;
            pipes[0].dispatch(
                &gpu,
                cb,
                &[rw, rb, x, logits].map(Range::whole),
                batch * EXPERTS as u32,
            );
            pipes[1].dispatch(&gpu, cb, &[logits, ids, weights].map(Range::whole), batch);
            pipes[2].dispatch(
                &gpu,
                cb,
                &[gw, gs, x, gb, gu, ids].map(Range::whole),
                expert_groups * 2 / rows_per_group,
            );
            pipes[3].dispatch(
                &gpu,
                cb,
                &[gu, hidden].map(Range::whole),
                expert_groups.div_ceil(64),
            );
            pipes[4].dispatch(
                &gpu,
                cb,
                &[dw, ds, hidden, db, projected, ids].map(Range::whole),
                expert_groups / rows_per_group,
            );
            pipes[5].dispatch(
                &gpu,
                cb,
                &[projected, weights, output].map(Range::whole),
                token_groups.div_ceil(64),
            );
        })
    };
    let status: Result<()> = (|| {
        run()?;
        let mut times = Vec::new();
        for _ in 0..7 {
            let start = std::time::Instant::now();
            run()?;
            times.push(start.elapsed().as_secs_f64() * 1000.);
        }
        times.sort_by(f64::total_cmp);
        println!(
            "MoE resident latency ms, median {:.3}, min {:.3}, max {:.3}",
            times[3], times[0], times[6]
        );
        let got_ids = arena.download(&gpu, ids, 0, (scalar_size * 4) as usize)?;
        let got_weights = arena.download(&gpu, weights, 0, (scalar_size * 4) as usize)?;
        let got = arena.download(&gpu, output, 0, size as usize)?;
        let mut expected_logits = Vec::new();
        let mut expected_weights = Vec::new();
        for (row, x) in input.chunks_exact(WIDTH).enumerate() {
            let scores: Vec<_> = router_weights
                .chunks_exact(WIDTH)
                .zip(&router_bias)
                .map(|(w, &b)| {
                    f64::from(b)
                        + w.iter()
                            .zip(x)
                            .map(|(&w, &x)| f64::from(w) * f64::from(x))
                            .sum::<f64>()
                })
                .collect();
            let mut ids: Vec<_> = (0..EXPERTS).collect();
            ids.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            let route = &ids[..4];
            for (slot, &expert) in route.iter().enumerate() {
                let idx = (row * 4 + slot) * 4;
                if u32::from_le_bytes(got_ids[idx..idx + 4].try_into()?) != expert as u32 {
                    return Err(format!("wrong expert for row {row} slot {slot}").into());
                }
            }
            let normalizer: f64 = route
                .iter()
                .map(|&e| (scores[e] - scores[route[0]]).exp())
                .sum();
            let route_weights: Vec<_> = route
                .iter()
                .map(|&e| (scores[e] - scores[route[0]]).exp() / normalizer)
                .collect();
            expected_logits.extend(scores);
            expected_weights.extend(&route_weights);
            if row == 0 || row + 1 == batch as usize {
                let x: Vec<_> = x.iter().copied().map(f64::from).collect();
                let mut expected = vec![0.; WIDTH];
                for (&expert, weight) in route.iter().zip(route_weights) {
                    let gate = oracle(&gate[expert], &x);
                    let hidden: Vec<_> = gate
                        .chunks_exact(2)
                        .map(|pair| {
                            let gate = pair[0].min(7.);
                            gate / (1. + (-1.702 * gate).exp()) * (1. + pair[1].clamp(-7., 7.))
                        })
                        .collect();
                    for (dst, result) in expected.iter_mut().zip(oracle(&down[expert], &hidden)) {
                        *dst += weight * result;
                    }
                }
                let base = row * WIDTH * 4;
                compare(
                    &format!("MoE output row {row}"),
                    got[base..base + WIDTH * 4].to_vec(),
                    &expected,
                )?;
            }
        }
        compare(
            "router logits",
            arena.download(&gpu, logits, 0, (scalar_size * EXPERTS as u64) as usize)?,
            &expected_logits,
        )?;
        compare("top-4 weights", got_weights, &expected_weights)?;
        println!("all {} top-4 expert IDs match", batch * 4);
        Ok(())
    })();
    for pipe in pipes {
        pipe.destroy(&gpu);
    }
    arena.destroy(&gpu);
    status
}

fn validate_attention(device: &str) -> Result<()> {
    let gpu = Gpu::open(Some(device), None)?;
    let mut arena = Arena::new(&gpu)?;
    const START: usize = 131;
    const BATCH: usize = 3;
    const CONTEXT: usize = START + BATCH;
    const HEADS: usize = 64;
    const KV: usize = 8;
    const D: usize = 64;
    let data = |size, seed| -> Vec<f32> {
        (0..size)
            .map(|i| {
                (((i as u32).wrapping_mul(2654435761).rotate_left(11) ^ seed) >> 16) as f32 / 32768.
                    - 1.
            })
            .collect()
    };
    let q = data(BATCH * HEADS * D, 0x1515_2515);
    let keys = data(CONTEXT * KV * D, 0x2636_2626);
    let values = data(CONTEXT * KV * D, 0x4848_4848);
    let mut sinks = data(HEADS, 0x5959_5959);
    sinks[0] = 9.;
    let buffers = [
        upload_f32(&mut arena, &gpu, &q)?,
        upload_f32(&mut arena, &gpu, &keys)?,
        upload_f32(&mut arena, &gpu, &values)?,
        upload_f32(&mut arena, &gpu, &sinks)?,
        arena.alloc(&gpu, (q.len() * 4) as u64, Place::Device)?,
        arena.alloc_with(
            &gpu,
            &[START as u32, BATCH as u32]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
            Place::Device,
        )?,
    ];
    println!("{} · attention fixture", gpu.summary());
    for sliding in [false, true] {
        let pipeline = Pipeline::new(&gpu, &attention(sliding, gpu.subgroup))?;
        let run = gpu.run_once(|cb| {
            pipeline.dispatch(&gpu, cb, &buffers.map(Range::whole), (BATCH * HEADS) as u32)
        });
        pipeline.destroy(&gpu);
        run?;
        let mut expected = Vec::new();
        for row in 0..BATCH {
            let end = START + row + 1;
            let first = if sliding { end.saturating_sub(128) } else { 0 };
            for (head, &sink) in sinks.iter().enumerate() {
                let query_offset = (row * HEADS + head) * D;
                let query = &q[query_offset..query_offset + D];
                let mut denom = f64::from(sink).exp();
                let mut output = [0.; D];
                for pos in first..end {
                    let offset = (pos * KV + head / 8) * D;
                    let score = query
                        .iter()
                        .zip(&keys[offset..offset + D])
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>()
                        * 0.125;
                    let weight = score.exp();
                    denom += weight;
                    for (dst, &v) in output.iter_mut().zip(&values[offset..offset + D]) {
                        *dst += weight * f64::from(v);
                    }
                }
                expected.extend(output.into_iter().map(|x| x / denom));
            }
        }
        compare(
            &format!("attention sliding={sliding}"),
            arena.download(&gpu, buffers[4], 0, q.len() * 4)?,
            &expected,
        )?;
    }
    arena.destroy(&gpu);
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    if std::env::args().nth(1).as_deref() == Some("--attention") {
        return validate_attention(&std::env::args().nth(2).ok_or("missing device")?);
    }
    let layer = std::env::args().nth(1).as_deref() == Some("--layer");
    if layer {
        args.next();
    }
    let path = args
        .next()
        .ok_or("usage: herbert-gpt-oss-expert BUNDLE DEVICE BATCH")?;
    let device = args.next().ok_or("missing device")?;
    let batch: u32 = args.next().ok_or("missing batch")?.parse()?;
    if !matches!(batch, 1 | 16) {
        return Err("expected batch 1 or 16".into());
    }
    if layer {
        return run_layer(&std::fs::read(path)?, &device, batch);
    }
    let tile = args
        .next()
        .map(|s| s.parse::<u32>())
        .transpose()?
        .unwrap_or(if batch == 1 { 1 } else { 4 });
    if !matches!(tile, 1 | 4) || batch % tile != 0 {
        return Err("invalid tile for batch".into());
    }
    let data = std::fs::read(path)?;
    let (gate, rest) = parse_expert(&data, WIDTH * 2)?;
    let (down, rest) = parse_expert(rest, WIDTH)?;
    if !rest.is_empty() {
        return Err("unexpected trailing data".into());
    }

    let gpu = Gpu::open(Some(&device), None)?;
    println!("{} · batch {batch} · tile {tile}", gpu.summary());
    let mut arena = Arena::new(&gpu)?;
    validate_route(&mut arena, &gpu, batch)?;
    let gate_weights = upload_expert(&mut arena, &gpu, &gate)?;
    let down_weights = upload_expert(&mut arena, &gpu, &down)?;
    let input = input(batch);
    let x = upload_f32(&mut arena, &gpu, &input)?;
    let size = u64::from(batch) * WIDTH as u64 * 4;
    let gu = arena.alloc(&gpu, 2 * size, Place::Device)?;
    let hidden = arena.alloc(&gpu, size, Place::Device)?;
    let output = arena.alloc(&gpu, size, Place::Device)?;
    let pg = Pipeline::new(&gpu, &project(gate.rows as u32, tile, gpu.subgroup))?;
    let pa = Pipeline::new(&gpu, &swiglu(batch, gpu.subgroup))?;
    let pd = Pipeline::new(&gpu, &project(down.rows as u32, tile, gpu.subgroup))?;
    let binding =
        |weights: [Buffer; 3], x, y| [weights[0], weights[1], x, weights[2], y].map(Range::whole);
    gpu.run_once(|cb| {
        pg.dispatch(
            &gpu,
            cb,
            &binding(gate_weights, x, gu),
            batch * gate.rows as u32 / tile,
        );
        pa.dispatch(
            &gpu,
            cb,
            &[gu, hidden].map(Range::whole),
            (batch * WIDTH as u32).div_ceil(64),
        );
        pd.dispatch(
            &gpu,
            cb,
            &binding(down_weights, hidden, output),
            batch * down.rows as u32 / tile,
        );
    })?;

    let expected_gate = oracle(&gate, &input.into_iter().map(f64::from).collect::<Vec<_>>());
    let expected_hidden: Vec<f64> = expected_gate
        .chunks_exact(2)
        .map(|pair| {
            let gate = pair[0].min(7.);
            gate / (1. + (-1.702 * gate).exp()) * (1. + pair[1].clamp(-7., 7.))
        })
        .collect();
    let expected_output = oracle(&down, &expected_hidden);
    let status = compare(
        "gate/up",
        arena.download(&gpu, gu, 0, (2 * size) as usize)?,
        &expected_gate,
    )
    .and_then(|_| {
        compare(
            "SwiGLU",
            arena.download(&gpu, hidden, 0, size as usize)?,
            &expected_hidden,
        )
    })
    .and_then(|_| {
        compare(
            "down",
            arena.download(&gpu, output, 0, size as usize)?,
            &expected_output,
        )
    });
    pd.destroy(&gpu);
    pa.destroy(&gpu);
    pg.destroy(&gpu);
    arena.destroy(&gpu);
    status
}
