//! Resident Vulkan runner for the native GPT-OSS-20B checkpoint.
use std::path::Path;

use ash::vk;

use super::{
    context::Gpu,
    gpt_oss as kernels,
    memory::{Arena, Buffer, Place},
    pipeline::{Pipeline, Range},
    types::Emitted,
};
use crate::model::gpt_oss::{Checkpoint, Projection, EXPERTS, LAYERS, WIDTH};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const KERNEL_CAP: usize = LAYERS * 32 + 4;
const PROFILE_STAGES: usize = 7;
const PROFILE_QUERIES: usize = LAYERS * PROFILE_STAGES + 2;
const HIDDEN: u32 = WIDTH as u32;
const QUERY: u32 = 4096;
const KV: u32 = 512;
const VOCAB: usize = 201088;

struct Layer {
    attention_norm: Buffer,
    q: [Buffer; 2],
    k: [Buffer; 2],
    v: [Buffer; 2],
    o: [Buffer; 2],
    sinks: Buffer,
    keys: Buffer,
    values: Buffer,
    expert_norm: Buffer,
    router: [Buffer; 2],
    gate: [Buffer; 3],
    down: [Buffer; 3],
}

struct CooperativeExperts {
    tile_rows: u32,
    compact: bool,
    gate_q8: bool,
    down_q8: bool,
    q8_layout: kernels::Q8Layout,
    batch_cap: u32,
    lists: Pipeline,
    pack_gate: Pipeline,
    pack_down: Pipeline,
    gate: Pipeline,
    down: Pipeline,
}

struct DenseBatch {
    o_pack: Option<Pipeline>,
    tokens: u32,
    tile: u32,
    pack: Pipeline,
    q: Pipeline,
    kv: Pipeline,
    o: Pipeline,
}

struct DecodeExperts {
    pack: Pipeline,
    gate: Pipeline,
    down: Pipeline,
    fused: bool,
    rows: u32,
}

struct Pipes {
    flash: Option<[Pipeline; 3]>,
    decode: Option<DecodeExperts>,
    split: Option<[Pipeline; 2]>,
    dense_batch: Option<DenseBatch>,
    norm: Pipeline,
    q: Pipeline,
    kv: Pipeline,
    o: Pipeline,
    rope: Pipeline,
    attention: [Pipeline; 2],
    attention_subgroup: Option<[Pipeline; 2]>,
    scores: Pipeline,
    route: Pipeline,
    groups: Pipeline,
    group_prefill: bool,
    cooperative_experts: Option<CooperativeExperts>,
    gate: [Pipeline; 2],
    act: [Pipeline; 2],
    down: [Pipeline; 2],
    combine: [Pipeline; 2],
    head: Pipeline,
    rows_per_group: [u32; 2],
    dense_rows: u32,
}

struct Scratch {
    state: Buffer,
    residual: Buffer,
    normalized: Buffer,
    attention_residual: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    q_rotated: Buffer,
    attended: Buffer,
    scores: Buffer,
    expert_ids: Buffer,
    expert_tiles: Buffer,
    packed_expert_input: Buffer,
    expert_weights: Buffer,
    gate: Buffer,
    hidden: Buffer,
    down: Buffer,
    logits: Buffer,
    host_logits: Buffer,
}

pub struct Engine {
    checkpoint: Checkpoint,
    gpu: Gpu,
    arena: Arena,
    layers: Vec<Layer>,
    pipes: Pipes,
    scratch: Scratch,
    head: Buffer,
    final_norm: Buffer,
    frequency: Buffer,
    capacity: u32,
    prefill_batch: u32,
    single_moe_state: Option<Buffer>,
    position: u32,
    profile: Option<vk::QueryPool>,
}

fn f32_from_bf16(bytes: &[u8]) -> Vec<u8> {
    bytes
        .chunks_exact(2)
        .flat_map(|b| (u32::from(u16::from_le_bytes([b[0], b[1]])) << 16).to_le_bytes())
        .collect()
}

fn upload(arena: &mut Arena, gpu: &Gpu, data: &[u8]) -> Result<Buffer> {
    Ok(arena.alloc_with(gpu, data, Place::Device)?)
}

fn bf16_vector(
    arena: &mut Arena,
    gpu: &Gpu,
    model: &Checkpoint,
    key: &str,
    len: usize,
) -> Result<Buffer> {
    upload(arena, gpu, &f32_from_bf16(model.bf16(key, &[len])?))
}

fn linear(
    arena: &mut Arena,
    gpu: &Gpu,
    model: &Checkpoint,
    name: &str,
    rows: u32,
    cols: u32,
) -> Result<[Buffer; 2]> {
    Ok([
        upload(
            arena,
            gpu,
            model.bf16(&format!("{name}.weight"), &[rows as usize, cols as usize])?,
        )?,
        bf16_vector(arena, gpu, model, &format!("{name}.bias"), rows as usize)?,
    ])
}

fn stack(
    arena: &mut Arena,
    gpu: &Gpu,
    model: &Checkpoint,
    layer: usize,
    projection: Projection,
    normal_exponents: &mut bool,
) -> Result<[Buffer; 3]> {
    let weights = model.expert_stack(layer, projection)?;
    if *normal_exponents {
        *normal_exponents = weights.scales.iter().all(|e| (114..=140).contains(e));
    }
    if !*normal_exponents && weights.scales.contains(&255) {
        return Err(format!("invalid MXFP4 exponent in layer {layer}").into());
    }
    Ok([
        upload(arena, gpu, weights.blocks)?,
        upload(arena, gpu, weights.scales)?,
        upload(arena, gpu, &f32_from_bf16(weights.bias_bf16))?,
    ])
}

fn yarn() -> Vec<u8> {
    let dim = 32.;
    let theta = 150_000f64;
    let context = 4096.;
    let scale = 32f64;
    let boundary = |beta: f64| dim * (context / (beta * std::f64::consts::TAU)).ln() / theta.ln();
    let (low, high) = (boundary(32.), boundary(1.));
    (0..32)
        .map(|i| {
            let exponent = f64::from(i) / dim;
            let inv = theta.powf(-exponent);
            let ramp = ((f64::from(i) - low) / (high - low)).clamp(0., 1.);
            (inv * (1. - ramp + ramp / scale)) as f32
        })
        .chain([(1. + 0.1 * scale.ln()) as f32])
        .flat_map(f32::to_le_bytes)
        .collect()
}

fn emit_pipes(gpu: &Gpu, normal_exponents: bool, batch_cap: u32, o_pad: [u32; 2]) -> Result<Pipes> {
    let sg = gpu.subgroup;
    let dense_rows = if std::env::var_os("GPT_OSS_VK_DENSE_X1").is_some() {
        1
    } else {
        4
    };
    let group_prefill = std::env::var_os("GPT_OSS_VK_PREFILL_GROUPED").is_some();
    let pipe = |e: Emitted| Pipeline::new(gpu, &e);
    let gate_q8 = std::env::var("GPT_OSS_VK_PREFILL_GATE_Q8").as_deref() == Ok("1");
    let down_q8 = std::env::var("GPT_OSS_VK_PREFILL_DOWN_Q8").as_deref() == Ok("1");
    let q8_layout = if std::env::var("GPT_OSS_VK_PREFILL_Q8_CUDA").as_deref() == Ok("1") {
        match std::env::var("GPT_OSS_VK_PREFILL_PAIR").as_deref() {
            Ok("16") => kernels::Q8Layout::Paired,
            Ok("32") if gate_q8 && down_q8 => kernels::Q8Layout::PairedWide,
            Ok("32") => return Err("32 columns require both gate and down in Q8".into()),
            _ => kernels::Q8Layout::D4,
        }
    } else {
        kernels::Q8Layout::Native
    };
    let cooperative_experts = if std::env::var("GPT_OSS_VK_PREFILL_COOP")
        .is_ok_and(|value| value == "1")
    {
        if !gpu.float16 || !gpu.coopmat_half_tiles.contains(&(16, 16, 16)) {
            return Err(
                "GPT-OSS cooperative experts require F16 16×16×16 with FP32 accumulation".into(),
            );
        }
        let limits = gpu.props.limits;
        let max_subgroups = limits
            .max_compute_work_group_invocations
            .min(limits.max_compute_work_group_size[0])
            / sg;
        // The two RTX 4080s benefit from sharing B over four subgroups.
        // On the Radeon GPUs measured, the single-subgroup tile is faster.
        let subgroups = match std::env::var("GPT_OSS_VK_COOP_SUBGROUPS").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            Ok("4") => 4,
            Ok("auto") if gpu.name == "NVIDIA GeForce RTX 4080" && max_subgroups >= 4 => 4,
            Ok("auto") | Err(_) => 1,
            Ok(_) => return Err("GPT_OSS_VK_COOP_SUBGROUPS must be 1, 2, 4 or auto".into()),
        };
        if subgroups > max_subgroups {
            return Err(
                "GPT-OSS cooperative expert tile exceeds the Vulkan workgroup limit".into(),
            );
        }
        let tile_rows = 16 * subgroups;
        let depth = match std::env::var("GPT_OSS_VK_COOP_K_DEPTH") {
            Ok(value) => value.parse::<u32>()?,
            Err(std::env::VarError::NotPresent) => 32,
            Err(error) => return Err(error.into()),
        };
        if depth == 0 || !depth.is_multiple_of(32) || !(HIDDEN).is_multiple_of(depth) {
            return Err(
                "GPT-OSS cooperative K depth must be a positive multiple of 32 dividing 2880"
                    .into(),
            );
        }
        let staging = kernels::CoopK {
            depth,
            shared_only: std::env::var("GPT_OSS_VK_COOP_SHARED_BARRIER").as_deref() == Ok("1"),
            compact: std::env::var("GPT_OSS_VK_COOP_COMPACT").as_deref() == Ok("1"),
        };
        if q8_layout.columns() > tile_rows {
            return Err("32 columns require at least two subgroups".into());
        }
        let shared_q8 = (tile_rows + q8_layout.columns()) * (36 * (depth / 32) + 16)
            + 4 * tile_rows * q8_layout.columns();
        let shared_q8 = shared_q8
            + if q8_layout.paired() && std::env::var("GPT_OSS_VK_MX_LUT").as_deref() == Ok("1") {
                1024
            } else {
                0
            };
        let coalesce = std::env::var("GPT_OSS_VK_COALESCE").as_deref() == Ok("1");
        let extra = if coalesce { tile_rows * 16 } else { 0 };
        if staging.shared_bytes(tile_rows).max(shared_q8) + extra
            > limits.max_compute_shared_memory_size
        {
            return Err("GPT-OSS cooperative K tile exceeds the Vulkan shared-memory limit".into());
        }
        eprintln!("GPT-OSS cooperative experts: {tile_rows} channels per workgroup, K={depth}, shared-only barrier={}, compact tiles={}", staging.shared_only, staging.compact);
        let half_decode = match std::env::var("GPT_OSS_VK_COOP_DIRECT_HALF").as_deref() {
            Ok("1") => kernels::HalfDecode::Direct,
            Ok("3") if normal_exponents => kernels::HalfDecode::PackedValidated,
            Ok("2" | "3") => kernels::HalfDecode::Packed,
            _ => kernels::HalfDecode::Convert,
        };
        eprintln!("GPT-OSS cooperative expert half expansion: {half_decode:?}");
        let q8_k = if gate_q8 || down_q8 {
            if !gpu.memory_model {
                return Err("GPT-OSS Q8 requires vulkanMemoryModel".into());
            }
            match gpu.int8_tile {
                Some((16, kt @ (16 | 32))) if gpu.int8_mm() => {
                    eprintln!("GPT-OSS prefill gate_q8={gate_q8} down_q8={down_q8} layout={q8_layout:?}, dynamic Q8 per 32, s8 × s8 → i32 16×16×{kt}, FP32 rescale");
                    Some(kt)
                }
                _ => return Err(
                    "GPT-OSS Q8 needs int8 storage and a signed 16×16×32 or 16×16×16 cooperative matrix".into()
                ),
            }
        } else {
            None
        };
        let projection = |gate: bool, q8: bool| {
            if let Some(kt) = q8_k.filter(|_| q8) {
                kernels::project_expert_q8(gate, sg, subgroups, kt, batch_cap, staging, q8_layout)
            } else {
                kernels::project_cooperative(
                    if gate { HIDDEN * 2 } else { HIDDEN },
                    gate,
                    sg,
                    subgroups,
                    half_decode,
                    batch_cap,
                    staging,
                )
            }
        };
        let pack = |routes, q8| {
            if q8 {
                kernels::pack_expert_q8(sg, q8_layout, batch_cap * routes)
            } else {
                kernels::pack_expert_input(routes, sg)
            }
        };
        Some(CooperativeExperts {
            tile_rows,
            compact: staging.compact,
            gate_q8,
            down_q8,
            q8_layout,
            batch_cap,
            lists: pipe(
                if std::env::var("GPT_OSS_VK_LIST_SCAN").as_deref() == Ok("1")
                    && sg == 32
                    && staging.compact
                    && max_subgroups >= 32
                    && (!gpu.require_subgroup || gpu.max_workgroup_subgroups >= 32)
                {
                    kernels::expert_lists_scan(batch_cap, q8_layout.columns())
                } else {
                    kernels::expert_lists_tiled(sg, batch_cap, staging.compact, q8_layout.columns())
                },
            )?,
            pack_gate: pipe(pack(1, gate_q8))?,
            pack_down: pipe(pack(4, down_q8))?,
            gate: pipe(projection(true, gate_q8))?,
            down: pipe(projection(false, down_q8))?,
        })
    } else if gate_q8 || down_q8 {
        return Err("GPT-OSS Q8 requires GPT_OSS_VK_PREFILL_COOP=1".into());
    } else {
        None
    };
    let decode_rows = if gpu.name.contains("9060") { 4 } else { 2 };
    let prefill_rows = if gpu.name.contains("9060") { 1 } else { 2 };
    let dense_batch = if std::env::var("GPT_OSS_VK_PREFILL_BF16").as_deref() == Ok("1") {
        use super::gpt_oss_dense as dense;
        if !gpu.bf16_matrix_16 || !gpu.memory_model {
            return Err(
                "GPT-OSS BF16 requires cooperative BF16 16x16x16 and vulkanMemoryModel".into(),
            );
        }
        let (m, n) = match std::env::var("GPT_OSS_VK_BF16_TILE").as_deref() {
            Ok("32x64") => (32, 64),
            Ok("64x32") => (64, 32),
            Ok("64x64") => (64, 64),
            _ => (32, 32),
        };
        eprintln!("GPT-OSS BF16 prefill, {m} tokens x {n} outputs per subgroup");
        Some(DenseBatch {
            tokens: m,
            tile: m * n,
            pack: pipe(dense::pack(sg))?,
            q: pipe(dense::project_tiled(HIDDEN, QUERY, false, sg, m, n))?,
            kv: pipe(dense::project_tiled(HIDDEN, KV, false, sg, m, n))?,
            o_pack: if o_pad[0] > 0 {
                Some(pipe(dense::pack_rows(sg, o_pad[0]))?)
            } else {
                None
            },
            o: pipe(dense::project_strided(QUERY, HIDDEN, true, sg, m, n, o_pad))?,
        })
    } else {
        None
    };
    let split = if std::env::var("GPT_OSS_VK_DECODE_SPLIT").as_deref() == Ok("1") {
        use super::gpt_oss_split::attention;
        if sg != 32
            || gpu.props.limits.max_compute_work_group_invocations < 256
            || gpu.props.limits.max_compute_work_group_size[0] < 256
            || (gpu.require_subgroup && gpu.max_workgroup_subgroups < 8)
        {
            return Err("GPT-OSS split attention needs 8 subgroups of 32".into());
        }
        Some([pipe(attention(false))?, pipe(attention(true))?])
    } else {
        None
    };
    let decode = match std::env::var("GPT_OSS_VK_DECODE_Q8").as_deref() {
        Ok(mode @ ("1" | "2")) => {
            use super::gpt_oss_decode as mmvq;
            if !gpu.int_dot || !gpu.int8 {
                return Err("GPT-OSS MMVQ requires int8 and integer dot product".into());
            }
            let rows = 4;
            let fused = mode == "2";
            eprintln!("GPT-OSS decode Q8, fused SwiGLU={fused}");
            Some(DecodeExperts {
                pack: pipe(mmvq::pack(sg))?,
                gate: pipe(mmvq::project(true, sg, rows, fused))?,
                down: pipe(mmvq::project(false, sg, rows, false))?,
                fused,
                rows,
            })
        }
        _ => None,
    };
    let flash = if std::env::var("GPT_OSS_VK_PREFILL_FLASH").as_deref() == Ok("1") {
        use super::gpt_oss_flash as fa;
        if sg != 32
            || gpu.props.limits.max_compute_work_group_invocations < 256
            || gpu.props.limits.max_compute_work_group_size[0] < 256
            || (gpu.require_subgroup && gpu.max_workgroup_subgroups < 8)
            || !gpu.memory_model
            || !gpu.float16
            || !gpu.coopmat_half_tiles.contains(&(16, 16, 16))
            || gpu.props.limits.max_compute_shared_memory_size < 24576
        {
            return Err(
                "GPT-OSS tiled attention requires warp32, F16 MMA and 24 KiB shared memory".into(),
            );
        }
        Some([
            pipe(fa::attention(false))?,
            pipe(fa::attention(true))?,
            pipe(fa::pack())?,
        ])
    } else {
        None
    };
    Ok(Pipes {
        flash,
        decode,
        split,
        dense_batch,
        norm: pipe(kernels::rms_norm(sg))?,
        q: pipe(kernels::dense(HIDDEN, QUERY, true, false, sg, dense_rows))?,
        kv: pipe(kernels::dense(HIDDEN, KV, true, false, sg, dense_rows))?,
        o: pipe(kernels::dense_strided(
            QUERY, HIDDEN, true, true, sg, dense_rows, o_pad[1],
        ))?,
        rope: pipe(kernels::rope_cache(sg))?,
        attention: [
            pipe(kernels::attention(false, sg))?,
            pipe(kernels::attention(true, sg))?,
        ],
        attention_subgroup: if std::env::var("GPT_OSS_VK_PREFILL_SUBGROUP_ATTN").as_deref()
            == Ok("1")
            && sg == 32
        {
            Some([
                pipe(kernels::attention_subgroup(false, sg))?,
                pipe(kernels::attention_subgroup(true, sg))?,
            ])
        } else {
            None
        },
        scores: pipe(kernels::router_scores(sg))?,
        route: pipe(kernels::route(sg))?,
        groups: pipe(kernels::group_routes(sg))?,
        group_prefill,
        cooperative_experts,
        gate: [
            pipe(kernels::project_routed(
                HIDDEN * 2,
                true,
                sg,
                true,
                decode_rows,
            ))?,
            pipe(if group_prefill {
                kernels::project_grouped(HIDDEN * 2, true, sg, prefill_rows)
            } else {
                kernels::project_routed(HIDDEN * 2, true, sg, true, prefill_rows)
            })?,
        ],
        down: [
            pipe(kernels::project_routed(
                HIDDEN,
                false,
                sg,
                true,
                decode_rows,
            ))?,
            pipe(if group_prefill {
                kernels::project_grouped(HIDDEN, false, sg, prefill_rows)
            } else {
                kernels::project_routed(HIDDEN, false, sg, true, prefill_rows)
            })?,
        ],
        act: [
            pipe(kernels::swiglu(4, sg))?,
            pipe(kernels::swiglu(batch_cap * 4, sg))?,
        ],
        combine: [
            pipe(kernels::combine_residual(1, sg, true))?,
            pipe(kernels::combine_residual(batch_cap, sg, true))?,
        ],
        head: pipe(kernels::dense(
            HIDDEN,
            VOCAB as u32,
            false,
            false,
            sg,
            dense_rows,
        ))?,
        rows_per_group: [decode_rows, prefill_rows],
        dense_rows,
    })
}

impl Engine {
    pub fn load(path: &Path, device: &str, capacity: u32) -> Result<Self> {
        if !(16..=131072).contains(&capacity) {
            return Err("expected GPT-OSS context from 16 to 131072".into());
        }
        let prefill_batch = match std::env::var("GPT_OSS_VK_PREFILL_BATCH") {
            Ok(value) => value.parse::<u32>()?,
            Err(std::env::VarError::NotPresent) => 16,
            Err(error) => return Err(error.into()),
        };
        if !(1..=256).contains(&prefill_batch) {
            return Err("GPT_OSS_VK_PREFILL_BATCH must be between 1 and 256".into());
        }
        if prefill_batch > 16 && std::env::var("GPT_OSS_VK_PREFILL_COOP").as_deref() != Ok("1") {
            return Err(
                "GPT-OSS prefill batches above 16 require GPT_OSS_VK_PREFILL_COOP=1".into(),
            );
        }
        let o_pad = match std::env::var("GPT_OSS_VK_O_PAD").as_deref() {
            Ok("x") => [64, 0],
            Ok("w") => [0, 64],
            Ok("both") => [64, 64],
            Ok("0") | Err(_) => [0, 0],
            _ => return Err("GPT_OSS_VK_O_PAD must be 0, x, w or both".into()),
        };
        let checkpoint = Checkpoint::open(path)?;
        // RDNA can use wave32 for kernels shared with the RTX path, while
        // retaining the native default wave size for the baseline.
        let subgroup = match std::env::var("GPT_OSS_VK_SUBGROUP").as_deref() {
            Ok("32") => Some(32),
            Ok("64") => Some(64),
            Ok("auto") | Err(_) => None,
            _ => return Err("GPT_OSS_VK_SUBGROUP must be 32, 64 or auto".into()),
        };
        let gpu = Gpu::open(Some(device), subgroup)?;
        eprintln!("{}", gpu.summary());
        let head_bytes = (VOCAB * WIDTH * 2) as u64;
        if u64::from(gpu.props.limits.max_storage_buffer_range) < head_bytes {
            return Err("GPT-OSS output head exceeds device storage-buffer range".into());
        }
        let alignment = gpu.props.limits.min_storage_buffer_offset_alignment.max(1);
        if (u64::from(HIDDEN) * 4) % alignment != 0 {
            return Err("GPT-OSS hidden row does not meet device storage-buffer alignment".into());
        }
        let mut arena = Arena::new(&gpu)?;
        let mode = std::env::var("GPT_OSS_VK_COOP_DIRECT_HALF");
        let mut normal_exponents = mode.as_deref() == Ok("3");
        let mut layers = Vec::with_capacity(LAYERS);
        for layer in 0..LAYERS {
            let root = format!("model.layers.{layer}");
            let key = |suffix: &str| format!("{root}.{suffix}");
            layers.push(Layer {
                attention_norm: bf16_vector(
                    &mut arena,
                    &gpu,
                    &checkpoint,
                    &key("input_layernorm.weight"),
                    WIDTH,
                )?,
                q: linear(
                    &mut arena,
                    &gpu,
                    &checkpoint,
                    &key("self_attn.q_proj"),
                    QUERY,
                    HIDDEN,
                )?,
                k: linear(
                    &mut arena,
                    &gpu,
                    &checkpoint,
                    &key("self_attn.k_proj"),
                    KV,
                    HIDDEN,
                )?,
                v: linear(
                    &mut arena,
                    &gpu,
                    &checkpoint,
                    &key("self_attn.v_proj"),
                    KV,
                    HIDDEN,
                )?,
                o: if o_pad[1] == 0 {
                    linear(
                        &mut arena,
                        &gpu,
                        &checkpoint,
                        &key("self_attn.o_proj"),
                        HIDDEN,
                        QUERY,
                    )?
                } else {
                    let weights = checkpoint.bf16(
                        &key("self_attn.o_proj.weight"),
                        &[HIDDEN as usize, QUERY as usize],
                    )?;
                    let pitch = (QUERY + o_pad[1]) as usize * 2;
                    let mut padded = vec![0u8; pitch * HIDDEN as usize];
                    for (dst, src) in padded
                        .chunks_exact_mut(pitch)
                        .zip(weights.chunks_exact(QUERY as usize * 2))
                    {
                        dst[..src.len()].copy_from_slice(src);
                    }
                    [
                        upload(&mut arena, &gpu, &padded)?,
                        bf16_vector(
                            &mut arena,
                            &gpu,
                            &checkpoint,
                            &key("self_attn.o_proj.bias"),
                            HIDDEN as usize,
                        )?,
                    ]
                },
                sinks: bf16_vector(&mut arena, &gpu, &checkpoint, &key("self_attn.sinks"), 64)?,
                keys: arena.alloc(&gpu, u64::from(capacity) * u64::from(KV) * 4, Place::Device)?,
                values: arena.alloc(
                    &gpu,
                    u64::from(capacity) * u64::from(KV) * 4,
                    Place::Device,
                )?,
                expert_norm: bf16_vector(
                    &mut arena,
                    &gpu,
                    &checkpoint,
                    &key("post_attention_layernorm.weight"),
                    WIDTH,
                )?,
                router: [
                    upload(
                        &mut arena,
                        &gpu,
                        &f32_from_bf16(
                            checkpoint.bf16(&key("mlp.router.weight"), &[EXPERTS, WIDTH])?,
                        ),
                    )?,
                    bf16_vector(
                        &mut arena,
                        &gpu,
                        &checkpoint,
                        &key("mlp.router.bias"),
                        EXPERTS,
                    )?,
                ],
                gate: stack(
                    &mut arena,
                    &gpu,
                    &checkpoint,
                    layer,
                    Projection::GateUp,
                    &mut normal_exponents,
                )?,
                down: stack(
                    &mut arena,
                    &gpu,
                    &checkpoint,
                    layer,
                    Projection::Down,
                    &mut normal_exponents,
                )?,
            });
            eprintln!("GPT-OSS layer {} / {}", layer + 1, LAYERS);
        }
        let head = upload(
            &mut arena,
            &gpu,
            checkpoint.bf16("lm_head.weight", &[VOCAB, WIDTH])?,
        )?;
        let final_norm = bf16_vector(&mut arena, &gpu, &checkpoint, "model.norm.weight", WIDTH)?;
        let frequency = upload(&mut arena, &gpu, &yarn())?;
        let single_moe_state = if std::env::var("GPT_OSS_VK_PREFILL_LAST_MOE").as_deref() == Ok("1")
        {
            Some(upload(&mut arena, &gpu, &[0, 0, 0, 0, 1, 0, 0, 0])?)
        } else {
            None
        };
        let mut scratch = |count: u32| -> Result<_> {
            Ok(arena.alloc(&gpu, u64::from(count) * 4, Place::Device)?)
        };
        let batch = prefill_batch.max(16);
        let scratch = Scratch {
            state: scratch(2)?,
            residual: scratch(batch * HIDDEN)?,
            normalized: scratch(batch * HIDDEN)?,
            attention_residual: scratch(batch * HIDDEN)?,
            q: scratch(batch * QUERY)?,
            k: scratch(batch * KV)?,
            v: scratch(batch * KV)?,
            q_rotated: scratch(batch * QUERY)?,
            attended: scratch(batch * QUERY)?,
            scores: scratch(batch * EXPERTS as u32)?,
            expert_ids: scratch(batch * 4)?,
            expert_tiles: scratch(32 * (batch + 1) + 1 + kernels::expert_tile_capacity(batch))?,
            packed_expert_input: scratch(batch * 4 * (HIDDEN / 2))?,
            expert_weights: scratch(batch * 4)?,
            gate: scratch(batch * 8 * HIDDEN)?,
            hidden: scratch(batch * 4 * HIDDEN)?,
            down: scratch(batch * 4 * HIDDEN)?,
            logits: scratch(VOCAB as u32)?,
            host_logits: arena.alloc(&gpu, (VOCAB * 4) as u64, Place::Host)?,
        };
        let pipes = emit_pipes(&gpu, normal_exponents, batch, o_pad)?;
        let profile = if std::env::var_os("GPT_OSS_VK_PROFILE").is_some() && gpu.stamp_bits != 0 {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count((PROFILE_QUERIES + KERNEL_CAP) as u32);
            Some(
                unsafe { gpu.device.create_query_pool(&info, None) }
                    .map_err(|e| format!("timestamp allocation failed: {e:?}"))?,
            )
        } else {
            None
        };
        Ok(Self {
            checkpoint,
            gpu,
            arena,
            layers,
            pipes,
            scratch,
            head,
            final_norm,
            frequency,
            capacity,
            prefill_batch,
            single_moe_state,
            position: 0,
            profile,
        })
    }

    pub fn reset(&mut self) {
        self.position = 0;
    }

    /// Consume tokens in dispatches of up to sixteen rows and append their K/V entries.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty()
            || tokens.len() as u64 + u64::from(self.position) > u64::from(self.capacity)
        {
            return Err("position outside the GPT-OSS context".into());
        }
        if tokens.iter().any(|&token| token as usize >= VOCAB) {
            return Err("GPT-OSS token out of range".into());
        }
        let mut remaining = tokens;
        while !remaining.is_empty() {
            let n = remaining.len().min(self.prefill_batch as usize);
            let last = remaining.len() == n;
            self.step(&remaining[..n], last)?;
            remaining = &remaining[n..];
        }
        let bytes = self
            .arena
            .download(&self.gpu, self.scratch.host_logits, 0, VOCAB * 4)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect())
    }

    fn step(&mut self, tokens: &[u32], head: bool) -> Result<()> {
        let active = tokens.len() as u32;
        let batch = active;
        let kind = usize::from(batch > 1);
        let mut embeds = Vec::with_capacity(tokens.len() * WIDTH * 4);
        let table = self
            .checkpoint
            .bf16("model.embed_tokens.weight", &[VOCAB, WIDTH])?;
        for &token in tokens {
            let start = token as usize * WIDTH * 2;
            embeds.extend(f32_from_bf16(&table[start..start + WIDTH * 2]));
        }
        let state: Vec<_> = [self.position, active]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let s = &self.scratch;
        self.arena.upload(&self.gpu, s.state, 0, &state)?;
        self.arena.upload(&self.gpu, s.residual, 0, &embeds)?;
        let p = &self.pipes;
        let cooperative = p.cooperative_experts.as_ref().filter(|_| batch >= 8);
        let grouped = cooperative.is_none() && p.group_prefill && batch == 16;
        // The grouped projection shader expects exactly 16 tokens.
        let projection_kind = if p.group_prefill && !grouped { 0 } else { kind };
        let rows = p.rows_per_group[projection_kind];
        let routing = if grouped || cooperative.is_some() {
            s.expert_tiles
        } else {
            s.expert_ids
        };
        let attention = if batch > 1 {
            p.attention_subgroup.as_ref().unwrap_or(&p.attention)
        } else {
            p.split.as_ref().unwrap_or(&p.attention)
        };
        let decode = p.decode.as_ref().filter(|_| batch == 1);
        let linear = |weights: [Buffer; 2], input, out| [weights[0], input, out, weights[1]];
        let expert = |weights: [Buffer; 3], input, out| {
            [weights[0], weights[1], input, weights[2], out, routing]
        };
        let per_kernel = self.profile.is_some()
            && std::env::var("GPT_OSS_VK_PROFILE_KERNELS").as_deref() == Ok("1");
        let kernel_log = std::cell::RefCell::new(Vec::new());
        let current_layer = std::cell::Cell::new(0);
        self.gpu.run_once(|cb| {
            self.gpu.barrier(cb);
            let stamp = |index, stage| {
                if let Some(pool) = self.profile {
                    unsafe {
                        self.gpu.device.cmd_write_timestamp(cb, stage, pool, index);
                    }
                }
            };
            if let Some(pool) = self.profile {
                unsafe {
                    self.gpu.device.cmd_reset_query_pool(
                        cb,
                        pool,
                        0,
                        (PROFILE_QUERIES + KERNEL_CAP) as u32,
                    );
                }
                stamp(0, vk::PipelineStageFlags::TOP_OF_PIPE);
            }
            let dispatch = |pipe: &Pipeline, buffers: &[Range], groups: u32| {
                let limits = self.gpu.props.limits.max_compute_work_group_count;
                let y = (groups.div_ceil(limits[0])..=limits[1])
                    .find(|&y| groups.is_multiple_of(y))
                    .expect("exact GPT-OSS dispatch grid");
                pipe.dispatch_grid(&self.gpu, cb, buffers, groups / y, y);
                if per_kernel {
                    let mut log = kernel_log.borrow_mut();
                    assert!(log.len() < KERNEL_CAP);
                    stamp(
                        (PROFILE_QUERIES + log.len()) as u32,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    );
                    log.push((current_layer.get(), pipe.name.clone(), groups));
                }
            };
            for (i, l) in self.layers.iter().enumerate() {
                current_layer.set(i);
                let layer_stamp = |stage| {
                    stamp(
                        (i * PROFILE_STAGES + stage) as u32,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    )
                };
                dispatch(
                    &p.norm,
                    &[s.residual, l.attention_norm, s.normalized].map(Range::whole),
                    batch,
                );
                let dense = p
                    .dense_batch
                    .as_ref()
                    .filter(|d| batch.is_multiple_of(d.tokens));
                let pack_dense = |pipe: &Pipeline, input, width| {
                    dispatch(
                        pipe,
                        &[input, s.packed_expert_input].map(Range::whole),
                        batch * width / 128u32,
                    );
                };
                let (q, kv, input, divisor) = if let Some(d) = dense {
                    pack_dense(&d.pack, s.normalized, HIDDEN);
                    (&d.q, &d.kv, s.packed_expert_input, d.tile)
                } else {
                    (&p.q, &p.kv, s.normalized, p.dense_rows)
                };
                dispatch(
                    q,
                    &linear(l.q, input, s.q).map(Range::whole),
                    batch * QUERY / divisor,
                );
                dispatch(
                    kv,
                    &linear(l.k, input, s.k).map(Range::whole),
                    batch * KV / divisor,
                );
                dispatch(
                    kv,
                    &linear(l.v, input, s.v).map(Range::whole),
                    batch * KV / divisor,
                );
                dispatch(
                    &p.rope,
                    &[
                        s.q,
                        s.k,
                        s.v,
                        s.q_rotated,
                        l.keys,
                        l.values,
                        s.state,
                        self.frequency,
                    ]
                    .map(Range::whole),
                    batch * 72,
                );
                layer_stamp(1);
                if !head && i + 1 == self.layers.len() {
                    // Future tokens need this layer's KV entries. Only the final
                    // prompt block contributes an output for the vocabulary head.
                    for stage in 2..=PROFILE_STAGES {
                        layer_stamp(stage);
                    }
                    break;
                }
                if let Some(fa) = p
                    .flash
                    .as_ref()
                    .filter(|_| self.position == 0 && batch == 256)
                {
                    dispatch(
                        &fa[2],
                        &[s.q_rotated, l.keys, l.values, s.packed_expert_input].map(Range::whole),
                        batch * QUERY / 128,
                    );
                    dispatch(
                        &fa[usize::from(i % 2 == 0)],
                        &[s.packed_expert_input, l.sinks, s.attended].map(Range::whole),
                        batch * 64 / 16,
                    );
                } else {
                    dispatch(
                        &attention[usize::from(i % 2 == 0)],
                        &[s.q_rotated, l.keys, l.values, l.sinks, s.attended, s.state]
                            .map(Range::whole),
                        batch * 64,
                    );
                }
                let (o, input) = if let Some(d) = dense {
                    pack_dense(d.o_pack.as_ref().unwrap_or(&d.pack), s.attended, QUERY);
                    (&d.o, s.packed_expert_input)
                } else {
                    (&p.o, s.attended)
                };
                dispatch(
                    o,
                    &[l.o[0], input, s.attention_residual, l.o[1], s.residual].map(Range::whole),
                    batch * HIDDEN / divisor,
                );
                layer_stamp(2);
                // The last layer has already appended KV for all tokens. The
                // vocabulary head consumes only the final row of its MoE.
                let single = self
                    .single_moe_state
                    .filter(|_| head && i + 1 == self.layers.len() && cooperative.is_some());
                let (moe_batch, moe_state) = single.map_or((batch, s.state), |state| (1, state));
                let moe_range = |buffer| {
                    let bytes = u64::from(HIDDEN) * 4;
                    if single.is_some() {
                        Range::part(buffer, u64::from(batch - 1) * bytes, bytes)
                    } else {
                        Range::whole(buffer)
                    }
                };
                let attention_residual = moe_range(s.attention_residual);
                let moe_output = moe_range(s.residual);
                let routed = moe_batch * 4 * HIDDEN;
                let dispatch_tiles =
                    if let Some(coop) = cooperative.filter(|c| c.q8_layout.columns() == 32) {
                        if coop.compact {
                            (4 * moe_batch).min((4 * moe_batch + 31 * 32) / 32)
                        } else {
                            32 * moe_batch.div_ceil(32)
                        }
                    } else if cooperative.is_some_and(|coop| coop.compact) {
                        kernels::expert_tile_capacity(moe_batch)
                    } else {
                        32 * moe_batch.div_ceil(16)
                    };
                dispatch(
                    &p.norm,
                    &[
                        attention_residual,
                        Range::whole(l.expert_norm),
                        Range::whole(s.normalized),
                    ],
                    moe_batch,
                );
                dispatch(
                    &p.scores,
                    &[l.router[0], l.router[1], s.normalized, s.scores].map(Range::whole),
                    moe_batch * EXPERTS as u32,
                );
                dispatch(
                    &p.route,
                    &[s.scores, s.expert_ids, s.expert_weights].map(Range::whole),
                    moe_batch,
                );
                if let Some(coop) = cooperative {
                    dispatch(
                        &coop.lists,
                        &[s.expert_ids, s.expert_tiles, moe_state].map(Range::whole),
                        1,
                    );
                } else if grouped {
                    dispatch(
                        &p.groups,
                        &[s.expert_ids, s.expert_tiles].map(Range::whole),
                        1,
                    );
                }
                layer_stamp(3);
                let project = |gate: bool| {
                    let (input, weights, output, width, routes) = if gate {
                        (s.normalized, l.gate, s.gate, 2 * HIDDEN, 1)
                    } else {
                        (s.hidden, l.down, s.down, HIDDEN, 4)
                    };
                    if let Some(d) = decode {
                        let (target, columns) = if gate && d.fused {
                            (s.hidden, HIDDEN)
                        } else {
                            (output, width)
                        };
                        dispatch(
                            &d.pack,
                            &[input, s.packed_expert_input].map(Range::whole),
                            routes * (HIDDEN / 32),
                        );
                        dispatch(
                            if gate { &d.gate } else { &d.down },
                            &expert(weights, s.packed_expert_input, target).map(Range::whole),
                            4 * columns / d.rows,
                        );
                    } else if let Some(coop) = cooperative {
                        let (pack, project, q8) = if gate {
                            (&coop.pack_gate, &coop.gate, coop.gate_q8)
                        } else {
                            (&coop.pack_down, &coop.down, coop.down_q8)
                        };
                        let groups = dispatch_tiles * (width / coop.tile_rows);
                        let input_rows = moe_batch * routes;
                        if q8 {
                            // Even four D4 records per token fit in the
                            // existing down pack's F16 scratch allocation.
                            let [q, scales] = coop.q8_layout.ranges(coop.batch_cap * routes).map(
                                |(offset, len)| Range::part(s.packed_expert_input, offset, len),
                            );
                            dispatch(
                                pack,
                                &[Range::whole(input), q, scales],
                                input_rows * coop.q8_layout.blocks_per_row(),
                            );
                            dispatch(
                                project,
                                &[
                                    Range::whole(weights[0]),
                                    Range::whole(weights[1]),
                                    q,
                                    Range::whole(weights[2]),
                                    Range::whole(output),
                                    Range::whole(routing),
                                    scales,
                                ],
                                groups,
                            );
                        } else {
                            dispatch(
                                pack,
                                &[input, s.packed_expert_input, moe_state].map(Range::whole),
                                (input_rows * HIDDEN / 8).div_ceil(64),
                            );
                            dispatch(
                                project,
                                &expert(weights, s.packed_expert_input, output).map(Range::whole),
                                groups,
                            );
                        }
                    } else {
                        let pipe = if gate {
                            &p.gate[projection_kind]
                        } else {
                            &p.down[projection_kind]
                        };
                        dispatch(
                            pipe,
                            &expert(weights, input, output).map(Range::whole),
                            moe_batch * 4 * width / rows,
                        );
                    }
                };
                project(true);
                layer_stamp(4);
                if !decode.is_some_and(|d| d.fused) {
                    dispatch(
                        &p.act[kind],
                        &[s.gate, s.hidden].map(Range::whole),
                        routed.div_ceil(64),
                    );
                }
                layer_stamp(5);
                project(false);
                layer_stamp(6);
                dispatch(
                    &p.combine[kind],
                    &[
                        Range::whole(s.down),
                        Range::whole(s.expert_weights),
                        moe_output,
                        attention_residual,
                    ],
                    (moe_batch * HIDDEN).div_ceil(64),
                );
                layer_stamp(PROFILE_STAGES);
            }
            if head {
                current_layer.set(LAYERS);
                let last = Range {
                    buf: s.residual.buf,
                    offset: u64::from(active - 1) * u64::from(HIDDEN) * 4,
                    size: u64::from(HIDDEN) * 4,
                };
                dispatch(
                    &p.norm,
                    &[
                        last,
                        Range::whole(self.final_norm),
                        Range::whole(s.normalized),
                    ],
                    1,
                );
                dispatch(
                    &p.head,
                    &[self.head, s.normalized, s.logits].map(Range::whole),
                    VOCAB as u32 / p.dense_rows,
                );
                let copy = vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: (VOCAB * 4) as u64,
                };
                unsafe {
                    self.gpu
                        .device
                        .cmd_copy_buffer(cb, s.logits.buf, s.host_logits.buf, &[copy]);
                }
                self.gpu.barrier_to_host(cb);
            }
            stamp(
                (PROFILE_QUERIES - 1) as u32,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            );
        })?;
        if let Some(pool) = self.profile {
            let kernel_log = kernel_log.into_inner();
            let mut t = vec![0u64; PROFILE_QUERIES + kernel_log.len()];
            unsafe {
                self.gpu.device.get_query_pool_results(
                    pool,
                    0,
                    &mut t,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            }
            .map_err(|e| format!("timestamp readback failed: {e:?}"))?;
            let mask = if self.gpu.stamp_bits == 64 {
                u64::MAX
            } else {
                (1u64 << self.gpu.stamp_bits) - 1
            };
            let tick_ms = f64::from(self.gpu.props.limits.timestamp_period) * 1e-6;
            let mut prior = t[0];
            for (index, (layer, name, groups)) in kernel_log.iter().enumerate() {
                let end = t[PROFILE_QUERIES + index];
                let ms = (end.wrapping_sub(prior) & mask) as f64 * tick_ms;
                eprintln!("gpt-oss-kernel pos={} active={active} layer={layer} index={index} shader={name} groups={groups} ms={ms:.6}", self.position);
                prior = end;
            }
            if std::env::var_os("GPT_OSS_VK_PROFILE_LAYERS").is_some() {
                for layer in 0..LAYERS {
                    let start = layer * PROFILE_STAGES;
                    let times: [f64; PROFILE_STAGES] = std::array::from_fn(|stage| {
                        let query = start + stage;
                        (t[query + 1].wrapping_sub(t[query]) & mask) as f64 * tick_ms
                    });
                    let attention = if layer % 2 == 0 { "sliding" } else { "global" };
                    eprintln!("gpt-oss-layer pos={} active={active} layer={layer} attention={attention} qkv_ms={:.6} attention_out_ms={:.6} router_ms={:.6} gate_up_ms={:.6} swiglu_ms={:.6} down_ms={:.6} combine_ms={:.6}",
                        self.position, times[0], times[1], times[2], times[3], times[4], times[5], times[6]);
                }
            }
            let mut ms = [0.; PROFILE_STAGES + 1];
            for i in 0..PROFILE_QUERIES - 1 {
                let elapsed = t[i + 1].wrapping_sub(t[i]) & mask;
                let bucket = if i < LAYERS * PROFILE_STAGES {
                    i % PROFILE_STAGES
                } else {
                    PROFILE_STAGES
                };
                ms[bucket] += elapsed as f64 * tick_ms;
            }
            let moe = ms[2..7].iter().sum::<f64>();
            eprintln!("gpt-oss-profile pos={} active={active} qkv_ms={:.3} attention_out_ms={:.3} moe_ms={moe:.3} head_copy_ms={:.3} router_ms={:.3} gate_up_ms={:.3} swiglu_ms={:.3} down_ms={:.3} combine_ms={:.3}",
                self.position, ms[0], ms[1], ms[7], ms[2], ms[3], ms[4], ms[5], ms[6]);
        }
        self.position += active;
        Ok(())
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if let Some(pool) = self.profile {
            unsafe {
                self.gpu.device.destroy_query_pool(pool, None);
            }
        }
        let p = &self.pipes;
        for pipe in [
            &p.norm,
            &p.q,
            &p.kv,
            &p.o,
            &p.rope,
            &p.attention[0],
            &p.attention[1],
            &p.scores,
            &p.route,
            &p.groups,
            &p.gate[0],
            &p.gate[1],
            &p.act[0],
            &p.act[1],
            &p.down[0],
            &p.down[1],
            &p.combine[0],
            &p.combine[1],
            &p.head,
        ] {
            pipe.destroy(&self.gpu);
        }
        if let Some(d) = &p.decode {
            for pipe in [&d.pack, &d.gate, &d.down] {
                pipe.destroy(&self.gpu);
            }
        }
        if let Some(fa) = &p.flash {
            for pipe in fa {
                pipe.destroy(&self.gpu);
            }
        }
        if let Some(split) = &p.split {
            for pipe in split {
                pipe.destroy(&self.gpu);
            }
        }
        if let Some(d) = &p.dense_batch {
            if let Some(pack) = &d.o_pack {
                pack.destroy(&self.gpu);
            }
            for pipe in [&d.pack, &d.q, &d.kv, &d.o] {
                pipe.destroy(&self.gpu);
            }
        }
        if let Some(attention) = &p.attention_subgroup {
            for pipe in attention {
                pipe.destroy(&self.gpu);
            }
        }
        if let Some(coop) = &p.cooperative_experts {
            for pipe in [
                &coop.lists,
                &coop.pack_gate,
                &coop.pack_down,
                &coop.gate,
                &coop.down,
            ] {
                pipe.destroy(&self.gpu);
            }
        }
        self.arena.destroy(&self.gpu);
    }
}
