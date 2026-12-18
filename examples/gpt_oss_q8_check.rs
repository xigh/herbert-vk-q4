//! Gate/up and down against a scalar s8 reference using real weights and
//! independent, deterministic F32 inputs. Set GPT_OSS_VK_PREFILL_Q8_CUDA=1
//! to test MMQ D4. This reference does not execute CUDA.
//! cargo run --release --example gpt_oss_q8_check -- MODEL nvidia 0 [DUMP_DIR]
//! Dumps are little endian. ids.u32 is [20,4]. Gate input is [20,2880],
//! down input is [20,4,2880]. Outputs are [20,4,channels] in token and
//! top-four route order. Gate/up channels are gate_0,up_0,gate_1,up_1,...
use std::path::Path;

use herbert_vk::{
    model::gpt_oss::{Checkpoint, Projection, BLOCK, WIDTH},
    vk::{
        context::Gpu,
        gpt_oss::{
            expert_lists_scan, expert_lists_tiled, expert_tile_capacity, pack_expert_q8,
            project_expert_q8, CoopK, Q8Layout,
        },
        memory::{Arena, Place},
        pipeline::{Pipeline, Range},
    },
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const TOKENS: usize = 20;
const CAP: u32 = 256;
const BLOCKS: usize = WIDTH / BLOCK;
const E2M1_X2: [i32; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

fn inputs(rows: usize) -> Vec<f32> {
    let mut seed = 41_u32;
    (0..rows * WIDTH)
        .map(|i| {
            let b = i / BLOCK;
            if b.is_multiple_of(47) {
                return 0.;
            }
            let max = 2_f32.powi((b % 9) as i32 - 4);
            // Both signs of exact halfway values, plus neighbours that collapse
            // to the same half if the input is accidentally rounded before Q8.
            let x = match i % BLOCK {
                0 => 1.,
                1 => -1.,
                2 => 0.5,
                3 => -0.5,
                4 => 0.49998,
                5 => -0.49998,
                _ => {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed as i32 >> 16) as f32 / 32768.
                }
            };
            x * max
        })
        .collect()
}

fn routes() -> Vec<u32> {
    // Experts 29..31 have 17 rows each. The 29 other experts have one
    // each, filling all 35 compact tiles including a final singleton.
    (0..17)
        .flat_map(|i| [29, 30, 31, i])
        .chain(17..29)
        .collect()
}

fn quantize(x: &[f32], layout: Q8Layout) -> (Vec<i8>, Vec<f32>) {
    let mut bytes = Vec::with_capacity(x.len());
    let mut scales = Vec::new();
    for block in x.chunks_exact(BLOCK) {
        let m = block.iter().map(|x| x.abs()).fold(0., f32::max);
        let inv = if m == 0. { 0. } else { 127. / m };
        scales.push(if layout != Q8Layout::Native && m > 0. {
            1. / inv
        } else {
            m / 127.
        });
        bytes.extend(block.iter().map(|&x| {
            if m == 0. {
                0
            } else if layout != Q8Layout::Native {
                (x * inv).round() as i8
            } else {
                (x / m * 127.).round() as i8
            }
        }));
    }
    (bytes, scales)
}

fn f32_values(b: &[u8]) -> impl Iterator<Item = f32> + '_ {
    b.chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
}

fn check(
    gpu: &Gpu,
    arena: &mut Arena,
    model: &Checkpoint,
    layer: usize,
    gate_up: bool,
    dump: Option<&Path>,
) -> Result<()> {
    let name = if gate_up { "gate" } else { "down" };
    let layout = if std::env::var("GPT_OSS_VK_PREFILL_Q8_CUDA").as_deref() == Ok("1") {
        match std::env::var("GPT_OSS_VK_PREFILL_PAIR").as_deref() {
            Ok("16") => Q8Layout::Paired,
            Ok("32") => Q8Layout::PairedWide,
            _ => Q8Layout::D4,
        }
    } else {
        Q8Layout::Native
    };
    let input_rows = TOKENS * if gate_up { 1 } else { 4 };
    let capacity = CAP * if gate_up { 1 } else { 4 };
    let rows = if gate_up { 2 * WIDTH } else { WIDTH };
    if !gpu.memory_model {
        return Err("Missing vulkanMemoryModel".into());
    }
    let kt = match gpu.int8_tile {
        Some((16, k @ (16 | 32))) if gpu.int8_mm() => k,
        _ => return Err("Missing signed cooperative matrix".into()),
    };
    let sg = gpu.subgroup;
    let subgroups = if sg == 32 { 4 } else { 1 };
    let depth = std::env::var("GPT_OSS_VK_COOP_K_DEPTH")
        .unwrap_or("32".into())
        .parse()?;
    let staging = CoopK {
        depth,
        shared_only: true,
        compact: true,
    };
    let weights = model.expert_stack(
        layer,
        if gate_up {
            Projection::GateUp
        } else {
            Projection::Down
        },
    )?;
    let bias: Vec<_> = weights
        .bias_bf16
        .chunks_exact(2)
        .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes(pair.try_into().unwrap())) << 16))
        .collect();
    let x = inputs(input_rows);
    let ids = routes();
    let mut upload = |data: &[u8]| arena.alloc_with(gpu, data, Place::Device);
    let x_raw = x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    let ids_raw = ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    if let Some(dir) = dump {
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("ids.u32"), &ids_raw)?;
        std::fs::write(dir.join(format!("{name}-input.f32")), &x_raw)?;
    }
    let a = upload(&x_raw)?;
    let routes_buf = upload(&ids_raw)?;
    let state = upload(
        &[0_u32, TOKENS as u32]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
    )?;
    let codes = upload(weights.blocks)?;
    let scales = upload(weights.scales)?;
    let biases = upload(
        &bias
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let packed = arena.alloc(gpu, u64::from(capacity) * WIDTH as u64 * 2, Place::Device)?;
    let [q8, xs] = layout
        .ranges(capacity)
        .map(|(off, len)| Range::part(packed, off, len));
    let header = 32 * (CAP + 1);
    let tiles = expert_tile_capacity(TOKENS as u32);
    let lists = arena.alloc(gpu, u64::from(header + 1 + tiles) * 4, Place::Device)?;
    let out = arena.alloc(gpu, (ids.len() * rows * 4) as u64, Place::Device)?;
    let pack = Pipeline::new(gpu, &pack_expert_q8(sg, layout, capacity))?;
    let list = Pipeline::new(
        gpu,
        &if sg == 32 && std::env::var("GPT_OSS_VK_LIST_SCAN").as_deref() == Ok("1") {
            expert_lists_scan(CAP, layout.columns())
        } else {
            expert_lists_tiled(sg, CAP, true, layout.columns())
        },
    )?;
    let gate = Pipeline::new(
        gpu,
        &project_expert_q8(gate_up, sg, subgroups, kt, CAP, staging, layout),
    )?;
    const REPLAYS: u32 = 11;
    const STAMPS: u32 = 4;
    let query = if gpu.stamp_bits == 0 {
        None
    } else {
        let info = ash::vk::QueryPoolCreateInfo::default()
            .query_type(ash::vk::QueryType::TIMESTAMP)
            .query_count(REPLAYS * STAMPS);
        Some(unsafe { gpu.device.create_query_pool(&info, None)? })
    };
    let run = gpu.run_once(|cb| {
        gpu.barrier(cb);
        if let Some(pool) = query {
            unsafe {
                gpu.device
                    .cmd_reset_query_pool(cb, pool, 0, REPLAYS * STAMPS)
            };
        }
        for rep in 0..if query.is_some() { REPLAYS } else { 1 } {
            let stamp = |stage| {
                if let Some(pool) = query {
                    unsafe {
                        gpu.device.cmd_write_timestamp(
                            cb,
                            ash::vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                            pool,
                            rep * STAMPS + stage - 1,
                        );
                    }
                }
            };
            stamp(1);
            list.dispatch(gpu, cb, &[routes_buf, lists, state].map(Range::whole), 1);
            stamp(2);
            pack.dispatch(
                gpu,
                cb,
                &[Range::whole(a), q8, xs],
                input_rows as u32 * layout.blocks_per_row(),
            );
            stamp(3);
            gate.dispatch(
                gpu,
                cb,
                &[
                    Range::whole(codes),
                    Range::whole(scales),
                    q8,
                    Range::whole(biases),
                    Range::whole(out),
                    Range::whole(lists),
                    xs,
                ],
                tiles * (rows as u32 / (16 * subgroups)),
            );
            stamp(4);
            gpu.barrier(cb);
        }
        gpu.barrier_to_host(cb);
    });
    for p in [&pack, &list, &gate] {
        p.destroy(gpu);
    }
    if let Some(pool) = query {
        let mut ticks = [0_u64; (REPLAYS * STAMPS) as usize];
        let read = run.as_ref().ok().map(|_| unsafe {
            gpu.device.get_query_pool_results(
                pool,
                0,
                &mut ticks,
                ash::vk::QueryResultFlags::TYPE_64,
            )
        });
        unsafe { gpu.device.destroy_query_pool(pool, None) };
        if let Some(read) = read {
            read?;
            let mask = u64::MAX >> (64 - gpu.stamp_bits);
            let ns = f64::from(gpu.props.limits.timestamp_period);
            let median_ms = |start, stop| {
                let mut elapsed: Vec<_> = ticks
                    .chunks_exact(STAMPS as usize)
                    .skip(1)
                    .map(|r| (u64::wrapping_sub(r[stop], r[start]) & mask) as f64 * ns * 1e-6)
                    .collect();
                elapsed.sort_by(f64::total_cmp);
                (elapsed[4] + elapsed[5]) * 0.5
            };
            println!(
                "{name} GPU median_ms list={:.6} pack={:.6} projection={:.6} total={:.6}",
                median_ms(0, 1),
                median_ms(1, 2),
                median_ms(2, 3),
                median_ms(0, 3)
            );
        }
    }
    run?;
    let meta = arena.download(gpu, lists, u64::from(header) * 4, (tiles as usize + 1) * 4)?;
    let live = if layout.columns() == 32 { 32 } else { 35 };
    assert_eq!(u32::from_le_bytes(meta[..4].try_into()?), live);
    if live == 35 {
        assert_eq!(u32::from_le_bytes(meta[35 * 4..].try_into()?), 63);
    }
    let output = arena.download_staged(gpu, out, 0, out.size as usize)?;
    if let Some(dir) = dump {
        std::fs::write(dir.join(format!("{name}-output.f32")), &output)?;
    }
    let (qx, dx) = quantize(&x, layout);
    let bytes = arena.download_staged(gpu, packed, 0, packed.size as usize)?;
    let mut max_scale_delta = 0_f32;
    let mut mismatches = 0;
    for row in 0..input_rows {
        for b in 0..layout.blocks_per_row() as usize {
            let at = row * BLOCKS + b;
            let record = (b / 4 * capacity as usize + row) * 144;
            let ds = match layout {
                Q8Layout::Native => xs.offset as usize + at * 4,
                _ => record + (b % 4) * 4,
            };
            let d = if b < BLOCKS { dx[at] } else { 0. };
            let got = f32::from_le_bytes(bytes[ds..ds + 4].try_into()?);
            if !got.is_finite() || (got - d).abs() > 2e-6 * d {
                return Err(
                    format!("scale at row={row} block={b}: expected {d}, got {got}").into(),
                );
            }
            max_scale_delta = max_scale_delta.max((got - d).abs());
            for lane in 0..32 {
                let idx = match layout {
                    Q8Layout::Native => at * 32 + lane / 8 * 8 + [0, 4, 1, 5, 2, 6, 3, 7][lane % 8],
                    Q8Layout::D4 => record + 16 + (b % 4) * 32 + lane,
                    _ => {
                        record
                            + 16
                            + (b % 4) * 32
                            + lane / 8 * 8
                            + [0, 4, 1, 5, 2, 6, 3, 7][lane % 8]
                    }
                };
                let expected = if b < BLOCKS { qx[at * 32 + lane] } else { 0 };
                if bytes[idx] as i8 != expected {
                    if mismatches == 0 {
                        eprintln!("first Q8 mismatch at row={row} block={b} lane={lane}: expected {expected}, got {}",bytes[idx] as i8);
                    }
                    mismatches += 1;
                }
            }
        }
    }
    println!("{name} pack: layout={layout:?} values={} scales={} tiles={live} q_mismatches={mismatches} max_scale_abs={max_scale_delta:.8e}", qx.len(),dx.len());
    let mut energy = 0_f64;
    let mut square_error = 0_f64;
    let mut max_error = 0_f64;
    for (i, got) in f32_values(&output).enumerate() {
        let slot = i / rows;
        let token = if gate_up { slot / 4 } else { slot };
        let row = ids[slot] as usize * rows + i % rows;
        let mut sum = f64::from(bias[row]);
        for b in 0..BLOCKS {
            let at = row * BLOCKS + b;
            let block = &weights.blocks[at * 16..][..16];
            let x = &qx[(token * BLOCKS + b) * BLOCK..][..BLOCK];
            let mut dot = 0;
            for (p, &byte) in block.iter().enumerate() {
                dot += i32::from(x[p * 2]) * E2M1_X2[(byte & 15) as usize];
                dot += i32::from(x[p * 2 + 1]) * E2M1_X2[(byte >> 4) as usize];
            }
            let scale = 2_f64.powi(i32::from(weights.scales[at]) - 128);
            sum += f64::from(dot) * scale * f64::from(dx[token * BLOCKS + b]);
        }
        let delta = (f64::from(got) - sum).abs();
        if !delta.is_finite() {
            return Err(format!("nonfinite {name} at {i}").into());
        }
        energy += sum * sum;
        square_error += delta * delta;
        max_error = max_error.max(delta);
    }
    let relative = (square_error / energy).sqrt();
    println!("{name} vs CPU s8: layer={layer} depth={depth} mma_k={kt} outputs={} relative_l2={relative:.8e} max_abs={max_error:.8e}", ids.len() * rows);
    if mismatches != 0 || !relative.is_finite() || relative > 1e-5 {
        return Err(format!("{name} disagrees with s8 × doubled E2M1 oracle").into());
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(3..=4).contains(&args.len()) {
        return Err("usage: gpt_oss_q8_check MODEL DEVICE LAYER [DUMP_DIR]".into());
    }
    let model = Checkpoint::open(Path::new(&args[0]))?;
    let gpu = Gpu::open(Some(&args[1]), None)?;
    let layer = args[2].parse()?;
    let dump = args.get(3).map(Path::new);
    let mut first_error = None;
    for gate_up in [true, false] {
        let mut arena = Arena::new(&gpu)?;
        let result = check(&gpu, &mut arena, &model, layer, gate_up, dump);
        arena.destroy(&gpu);
        if let Err(e) = result {
            first_error.get_or_insert(e);
        }
    }
    first_error.map_or(Ok(()), Err)
}
