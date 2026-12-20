//! The probe: what each Vulkan device offers, and three measurements with
//! emitted kernels.
//!
//! The report replaces `vulkaninfo` where it is missing and adds
//! what it does not print: the bf16 feature bits and the full list of
//! cooperative-matrix configurations (`vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`).
//!
//! The measurements, timed with GPU timestamps, return values, not verdicts:
//! - `selftest`: the first emitted module, checked element by element and
//!   through the workgroup reduction;
//! - read bandwidth: a grid-stride loop over 16-byte loads, the emitted
//!   counterpart of `vk-peak/src/read.wgsl`;
//! - the bf16 matvec of the engine at the shapes of Qwen3.5-0.8B and 4B,
//!   checked against an f64 reference, in effective GB/s of weights read.

use super::context::{cstr, is_software, vendor_name, vk_err, Gpu};
use super::kernels as kn;
use super::types::Out;
use super::memory::{Arena, Buffer, Place};
use super::pipeline::{Pipeline, Range};
use crate::core::bf16::as_bytes;
use crate::core::error::{HerbertError, Result};
use crate::spv::{Elem, Kernel};
use ash::vk;

const EXTENSIONS: &[&str] = &[
    "VK_KHR_shader_bfloat16",
    "VK_KHR_cooperative_matrix",
    "VK_NV_cooperative_matrix2",
    "VK_KHR_push_descriptor",
    "VK_EXT_subgroup_size_control",
    "VK_KHR_shader_float16_int8",
    "VK_KHR_16bit_storage",
    "VK_KHR_shader_integer_dot_product",
    "VK_KHR_shader_subgroup_extended_types",
    "VK_KHR_maintenance5",
    "VK_EXT_memory_budget",
];

fn component(t: vk::ComponentTypeKHR) -> String {
    match t.as_raw() {
        0 => "f16".into(),
        1 => "f32".into(),
        2 => "f64".into(),
        3 => "s8".into(),
        4 => "s16".into(),
        5 => "s32".into(),
        6 => "s64".into(),
        7 => "u8".into(),
        8 => "u16".into(),
        9 => "u32".into(),
        10 => "u64".into(),
        1_000_141_000 => "bf16".into(),
        1_000_491_002 => "e4m3".into(),
        1_000_491_003 => "e5m2".into(),
        x => format!("type{x}"),
    }
}

fn yes(b: vk::Bool32) -> &'static str {
    if b == vk::TRUE {
        "yes"
    } else {
        "no"
    }
}

/// Everything the devices declare, printed.
pub fn report() -> Result<()> {
    let entry = unsafe { ash::Entry::load() }.map_err(|e| HerbertError::Backend(format!("cannot load Vulkan: {e}")))?;
    let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
    let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }
        .map_err(vk_err("create_instance"))?;
    let coop = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
    let devices = unsafe { instance.enumerate_physical_devices() }.map_err(vk_err("enumerate_physical_devices"))?;
    for (i, &pd) in devices.iter().enumerate() {
        let p = unsafe { instance.get_physical_device_properties(pd) };
        let v = p.api_version;
        println!("\n== device {i}: {} [{} {:?}]{}", cstr(&p.device_name), vendor_name(p.vendor_id), p.device_type, if is_software(&p) { " — software, refused" } else { "" });
        println!(
            "   Vulkan {}.{}.{} · driver {:#x} · vendor {:#06x} device {:#06x}",
            vk::api_version_major(v),
            vk::api_version_minor(v),
            vk::api_version_patch(v),
            p.driver_version,
            p.vendor_id,
            p.device_id
        );
        let mut sg = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut sgp = vk::PhysicalDeviceSubgroupProperties::default();
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg).push_next(&mut sgp).push_next(&mut drv);
        unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
        let l = p.limits;
        println!("   driver: {} {}", cstr(&drv.driver_name), cstr(&drv.driver_info));
        println!(
            "   subgroup: default {} · min {} max {} · required stages {:?} · ops {:?}",
            sgp.subgroup_size, sg.min_subgroup_size, sg.max_subgroup_size, sg.required_subgroup_size_stages, sgp.supported_operations
        );
        println!(
            "   limits: shared {} B · invocations {} · workgroup size {:?} · groups {:?} · storage range {} MiB · offset align {} · timestamp period {} ns",
            l.max_compute_shared_memory_size,
            l.max_compute_work_group_invocations,
            l.max_compute_work_group_size,
            l.max_compute_work_group_count,
            l.max_storage_buffer_range as u64 >> 20,
            l.min_storage_buffer_offset_alignment,
            l.timestamp_period
        );
        let exts = unsafe { instance.enumerate_device_extension_properties(pd) }.unwrap_or_default();
        let has = |name: &str| exts.iter().any(|e| cstr(&e.extension_name) == name);
        let present: Vec<String> = EXTENSIONS.iter().map(|e| format!("{e} {}", if has(e) { "yes" } else { "no" })).collect();
        println!("   extensions: {}", present.join(" · "));

        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut bf = super::ext::Bfloat16Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
        if has("VK_KHR_shader_bfloat16") {
            // Chained by hand: ash 0.38 does not know the struct.
            unsafe { super::ext::chain(&mut f2.p_next, &mut bf) };
        }
        unsafe { instance.get_physical_device_features2(pd, &mut f2) };
        let f = f2.features;
        println!(
            "   features: shaderInt16 {} · storageBuffer16BitAccess {} · shaderFloat16 {} · shaderInt8 {} · subgroupSizeControl {} · computeFullSubgroups {} · shaderSubgroupExtendedTypes {}",
            yes(f.shader_int16),
            yes(f11.storage_buffer16_bit_access),
            yes(f12.shader_float16),
            yes(f12.shader_int8),
            yes(f13.subgroup_size_control),
            yes(f13.compute_full_subgroups),
            yes(f12.shader_subgroup_extended_types)
        );
        if has("VK_KHR_shader_bfloat16") {
            println!(
                "   bf16: shaderBFloat16Type {} · shaderBFloat16DotProduct {} · shaderBFloat16CooperativeMatrix {}",
                yes(bf.shader_bfloat16_type),
                yes(bf.shader_bfloat16_dot_product),
                yes(bf.shader_bfloat16_cooperative_matrix)
            );
        }
        if has("VK_KHR_cooperative_matrix") {
            match unsafe { coop.get_physical_device_cooperative_matrix_properties(pd) } {
                Ok(list) => {
                    println!("   cooperative matrix: {} configurations (M×N×K  A·B → C/result, scope)", list.len());
                    for c in &list {
                        println!(
                            "     {}×{}×{}  {}·{} → {}/{}{}  {:?}",
                            c.m_size,
                            c.n_size,
                            c.k_size,
                            component(c.a_type),
                            component(c.b_type),
                            component(c.c_type),
                            component(c.result_type),
                            if c.saturating_accumulation == vk::TRUE { " sat" } else { "" },
                            c.scope
                        );
                    }
                }
                Err(e) => println!("   cooperative matrix: query failed {e:?}"),
            }
        }
        if has(super::ext::EXT_COOPMAT2) {
            let mut f2 = super::ext::Coopmat2Features::default();
            let mut pr = super::ext::Coopmat2Properties::default();
            let mut feats = vk::PhysicalDeviceFeatures2::default();
            let mut props = vk::PhysicalDeviceProperties2::default();
            // SAFETY: the structs outlive the queries.
            unsafe {
                super::ext::chain(&mut feats.p_next, &mut f2);
                super::ext::chain(&mut props.p_next, &mut pr);
                instance.get_physical_device_features2(pd, &mut feats);
                instance.get_physical_device_properties2(pd, &mut props);
            }
            println!(
                "   coopmat2: workgroupScope {} · flexibleDimensions {} · reductions {} · conversions {} · perElementOperations {} · tensorAddressing {} · blockLoads {}",
                yes(f2.workgroup_scope),
                yes(f2.flexible_dimensions),
                yes(f2.reductions),
                yes(f2.conversions),
                yes(f2.per_element_operations),
                yes(f2.tensor_addressing),
                yes(f2.block_loads)
            );
            println!(
                "   coopmat2: workgroup-scope max workgroup {} · flexible max dimension {} · reserved shared memory {} B",
                pr.workgroup_scope_max_workgroup_size, pr.flexible_dimensions_max_dimension, pr.workgroup_scope_reserved_shared_memory
            );
            let flex = super::ext::flexible_dimensions(&entry, &instance, pd);
            println!("   coopmat2 flexible dimensions: {} configurations (M/N/K granularity  A·B → C/result, scope, invocations)", flex.len());
            for c in &flex {
                println!(
                    "     {}/{}/{}  {}·{} → {}/{}{}  {:?} {}",
                    c.m_granularity,
                    c.n_granularity,
                    c.k_granularity,
                    component(c.a_type),
                    component(c.b_type),
                    component(c.c_type),
                    component(c.result_type),
                    if c.saturating_accumulation == vk::TRUE { " sat" } else { "" },
                    c.scope,
                    c.workgroup_invocations
                );
            }
        }
        let m = unsafe { instance.get_physical_device_memory_properties(pd) };
        for h in 0..m.memory_heap_count as usize {
            let heap = m.memory_heaps[h];
            let types: Vec<String> = (0..m.memory_type_count as usize)
                .filter(|&t| m.memory_types[t].heap_index as usize == h)
                .map(|t| format!("{t}:{:?}", m.memory_types[t].property_flags))
                .collect();
            println!("   heap {h}: {:.2} GiB {:?} — types {}", heap.size as f64 / (1u64 << 30) as f64, heap.flags, types.join(" "));
        }
    }
    unsafe { instance.destroy_instance(None) };
    Ok(())
}

/// GPU time of `reps` dispatches recorded by `record`, in seconds.
fn timed(gpu: &Gpu, reps: u32, record: &dyn Fn(vk::CommandBuffer)) -> Result<f64> {
    let d = &gpu.device;
    let pool = unsafe { d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None) }
        .map_err(vk_err("create_query_pool"))?;
    let cb = gpu.begin(true)?;
    unsafe {
        d.cmd_reset_query_pool(cb, pool, 0, 2);
        d.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, pool, 0);
    }
    for _ in 0..reps {
        record(cb);
    }
    unsafe { d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, 1) };
    gpu.end(cb)?;
    gpu.submit_wait(cb)?;
    gpu.free(cb);
    let mut t = [0u64; 2];
    unsafe { d.get_query_pool_results(pool, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }
        .map_err(vk_err("get_query_pool_results"))?;
    unsafe { d.destroy_query_pool(pool, None) };
    Ok((t[1].wrapping_sub(t[0])) as f64 * gpu.props.limits.timestamp_period as f64 * 1e-9)
}

/// xorshift for the test data.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    /// 32 random bits: every f32 pattern, NaN and infinities included.
    fn next_bits(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }
}

/// `--dntc` (the `bf16` feature): the prefill recurrence on the tensor cores
/// (`dntc`) and the row-by-row one (`dn_recurrence_cl`) on the same random
/// block (q, k L2-normalized, β in (0, 1), g < 0, a state to start from),
/// both against an f64 recurrence on the CPU: error of the outputs and of the
/// final state, relative to the largest value, max and RMS.
pub fn bench_dntc(gpu: &Gpu) -> Result<()> {
    use super::dntc;
    use super::prefill as pf;
    use super::types::DeltaShape;
    if !crate::spv::ACT_BF16 {
        println!("   dntc: build with --features bf16");
        return Ok(());
    }
    let mut arena = Arena::new(gpu)?;
    let sg = gpu.subgroup;
    for (label, kh, vh) in [("0.8B", 16u32, 16u32), ("4B", 16, 32)] {
        let s = DeltaShape { k_heads: kh, v_heads: vh, k_dim: 128, v_dim: 128, conv: 4, eps: 1e-6, pad: 0, short: false, gate_sigmoid: false };
        let (dk, dv, nv, pw) = (s.k_dim as usize, s.v_dim as usize, s.v_heads as usize, s.proj_width() as usize);
        let cap = 256usize;
        for m in [100usize, 256] {
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (m as u64) ^ ((vh as u64) << 20));
            let mut proj = vec![0f32; cap * pw];
            for r in 0..m {
                for x in proj[r * pw..(r + 1) * pw].iter_mut() {
                    *x = rng.next() * 0.5;
                }
                // q and k L2-normalized per key head, as dn_l2_gates leaves them.
                for part in 0..2 {
                    for h in 0..kh as usize {
                        let o = r * pw + part * s.key() as usize + h * dk;
                        let n: f32 = proj[o..o + dk].iter().map(|x| x * x).sum::<f32>().sqrt();
                        for x in proj[o..o + dk].iter_mut() {
                            *x /= n;
                        }
                    }
                }
            }
            let proj: Vec<u16> = proj.iter().map(|&x| crate::core::half16::from_f32(x)).collect();
            let mut gates = vec![0u16; cap * 2 * nv];
            for r in 0..m {
                for h in 0..nv {
                    let b = 1.0 / (1.0 + (-(rng.next() * 3.0)).exp());
                    let g = -(0.02 + 0.3 * (rng.next() * 0.5 + 0.5));
                    gates[r * 2 * nv + h] = crate::core::half16::from_f32(b);
                    gates[r * 2 * nv + nv + h] = crate::core::half16::from_f32(g);
                }
            }
            let state0: Vec<u16> = (0..nv * dk * dv).map(|_| crate::core::half16::from_f32(rng.next() * 0.1)).collect();
            // The CPU reference, f64, from the bf16 inputs.
            let f = |x: u16| crate::core::half16::to_f32(x) as f64;
            let scale = 1.0 / (dk as f64).sqrt();
            let mut ref_out = vec![0f64; m * nv * dv];
            let mut ref_state = vec![0f64; nv * dk * dv];
            for h in 0..nv {
                let khh = h / (nv / kh as usize);
                let mut st: Vec<f64> = state0[h * dk * dv..(h + 1) * dk * dv].iter().map(|&x| f(x)).collect();
                for r in 0..m {
                    let q = &proj[r * pw + khh * dk..r * pw + khh * dk + dk];
                    let kk = &proj[r * pw + s.key() as usize + khh * dk..r * pw + s.key() as usize + khh * dk + dk];
                    let v = &proj[r * pw + 2 * s.key() as usize + h * dv..r * pw + 2 * s.key() as usize + h * dv + dv];
                    let beta = f(gates[r * 2 * nv + h]);
                    let decay = f(gates[r * 2 * nv + nv + h]).exp();
                    for x in st.iter_mut() {
                        *x *= decay;
                    }
                    for j in 0..dv {
                        let kv: f64 = (0..dk).map(|d| st[d * dv + j] * f(kk[d])).sum();
                        let delta = beta * (f(v[j]) - kv);
                        for d in 0..dk {
                            st[d * dv + j] += f(kk[d]) * delta;
                        }
                        ref_out[r * nv * dv + h * dv + j] = (0..dk).map(|d| st[d * dv + j] * f(q[d]) * scale).sum();
                    }
                }
                ref_state[h * dk * dv..(h + 1) * dk * dv].copy_from_slice(&st);
            }
            let bst = arena.alloc_with(gpu, as_bytes(&[0u32, 0, 0, m as u32]), Place::Device)?;
            let bproj = arena.alloc_with(gpu, as_bytes(&proj), Place::Device)?;
            let bgates = arena.alloc_with(gpu, as_bytes(&gates), Place::Device)?;
            let mut results = Vec::new();
            for which in ["row by row (cl 16x16 vec)", "tensor cores (dntc)"] {
                let bstate = arena.alloc_with(gpu, as_bytes(&state0), Place::Device)?;
                let bout = arena.alloc(gpu, (cap * nv * dv * 2) as u64, Place::Device)?;
                arena.zero(gpu, bout)?;
                if which.starts_with("row") {
                    let e = pf::dn_recurrence_cl(s, sg, 16, 16, true, false);
                    let p = Pipeline::new(gpu, &e)?;
                    let rg = [Range::whole(bst), Range::whole(bproj), Range::whole(bgates), Range::whole(bstate), Range::whole(bout)];
                    gpu.run_once(|cb| p.dispatch(gpu, cb, &rg, (nv * dv / 16) as u32))?;
                    p.destroy(gpu);
                } else {
                    let chunks = m.div_ceil(dntc::C as usize);
                    let bmat = arena.alloc(gpu, (cap.div_ceil(dntc::C as usize) * nv * dntc::mat_len(s) as usize * 2) as u64, Place::Device)?;
                    let bvec = arena.alloc(gpu, (cap.div_ceil(dntc::C as usize) * nv * 4) as u64, Place::Device)?;
                    let e1 = dntc::dn_tc_prep(s, sg, crate::spv::COOP_HALF);
                    let e2 = dntc::dn_tc_state(s, sg, crate::spv::COOP_HALF);
                    let p1 = Pipeline::new(gpu, &e1)?;
                    let p2 = Pipeline::new(gpu, &e2)?;
                    let r1 = [Range::whole(bst), Range::whole(bproj), Range::whole(bgates), Range::whole(bmat), Range::whole(bvec)];
                    let r2 = [Range::whole(bst), Range::whole(bproj), Range::whole(bmat), Range::whole(bvec), Range::whole(bstate), Range::whole(bout)];
                    gpu.run_once(|cb| {
                        p1.dispatch(gpu, cb, &r1, (chunks * nv) as u32);
                        gpu.barrier(cb);
                        p2.dispatch(gpu, cb, &r2, (nv * dv / dntc::DVS as usize) as u32);
                    })?;
                    p1.destroy(gpu);
                    p2.destroy(gpu);
                }
                let out: Vec<f64> = arena.download(gpu, bout, 0, m * nv * dv * 2)?.chunks_exact(2).map(|b| crate::core::half16::to_f32(u16::from_le_bytes([b[0], b[1]])) as f64).collect();
                let stf: Vec<f64> = arena.download(gpu, bstate, 0, nv * dk * dv * 2)?.chunks_exact(2).map(|b| crate::core::half16::to_f32(u16::from_le_bytes([b[0], b[1]])) as f64).collect();
                let err = |a: &[f64], r: &[f64]| {
                    let top = r.iter().fold(0f64, |x, y| x.max(y.abs())).max(1e-30);
                    let max = a.iter().zip(r).fold(0f64, |x, (p, q)| x.max((p - q).abs()));
                    let rms = (a.iter().zip(r).map(|(p, q)| (p - q) * (p - q)).sum::<f64>() / r.len() as f64).sqrt();
                    let rrms = (r.iter().map(|q| q * q).sum::<f64>() / r.len() as f64).sqrt().max(1e-30);
                    (max / top, rms / rrms, a.iter().any(|x| !x.is_finite()))
                };
                results.push((which, err(&out, &ref_out), err(&stf, &ref_state)));
            }
            for (which, (om, orms, onan), (sm, srms, snan)) in results {
                println!(
                    "   dntc {label:4} m {m:3} {which:26}: output max {om:.2e} rms {orms:.2e}{} · state max {sm:.2e} rms {srms:.2e}{}",
                    if onan { " NaN" } else { "" },
                    if snan { " NaN" } else { "" }
                );
            }
        }
    }
    arena.destroy(gpu);
    Ok(())
}

/// The emitted read-bandwidth kernel: each invocation sums `uvec4`s at a
/// grid stride, one word written per invocation so nothing is eliminated.
fn read_kernel(words16: u32, sg: u32) -> crate::vk::types::Emitted {
    let mut k = Kernel::new(256, sg);
    let src = k.buffer(0, Elem::UVec4);
    let sink = k.buffer(1, Elem::U32);
    let gid = k.global_id();
    let ng = k.num_groups(0);
    let wgc = k.u(256);
    let stride = k.imul(ng, wgc);
    let n = k.u(words16);
    let zero = k.u(0);
    let acc = k.var_u32(zero);
    k.for_(gid, n, stride, |k, i| {
        let v = k.ld(src, i);
        let a = k.get(acc);
        let mut s = a;
        for c in 0..4 {
            let x = k.comp(v, c);
            s = k.iadd(s, x);
        }
        k.set(acc, s);
    });
    let a = k.get(acc);
    k.st(sink, gid, a);
    crate::vk::types::Emitted { name: format!("read_bw_sg{sg}"), words: k.finish(), bindings: 2, subgroup: sg, texel: 0 }
}

/// The measurements on one device.
/// The 16-bit conversions of the kernels against the host's `half16`: every one
/// of the 65 536 16-bit values widened, and 2^21 f32 rounded (random bit
/// patterns, then the edges of the format: the largest finite, the overflow, the
/// smallest normal and subnormal, the ties).
fn half_selftest(gpu: &Gpu, arena: &mut Arena, dump: Option<&std::path::Path>) -> Result<()> {
    if std::env::var_os("HERBERT_F16_EXHAUSTIVE").is_some() {
        return half_exhaustive(gpu, arena);
    }
    let e = kn::half_selftest(32768, gpu.subgroup);
    crate::spv::dump(dump, &e.name, &e.words);
    let p = Pipeline::new(gpu, &e)?;
    let words: Vec<u32> = (0..32768u32).map(|i| (2 * i) | ((2 * i + 1) << 16)).collect();
    let n = 1usize << 21;
    let mut rng = Rng(0x5EED_F16);
    let mut floats: Vec<f32> = (0..n).map(|_| f32::from_bits(rng.next_bits())).collect();
    let edges = [65504.0f32, 65519.996, 65520.0, 65536.0, 6.1035156e-5, 6.10351e-5, 5.9604645e-8, 2.9802322e-8, 2.9802326e-8, 1.0 + 1.0 / 2048.0, 1.0 + 3.0 / 2048.0, f32::INFINITY, f32::MIN_POSITIVE, 0.0];
    for (j, &x) in edges.iter().enumerate() {
        floats[j * 2] = x;
        floats[j * 2 + 1] = -x;
    }
    let bw = arena.alloc_with(gpu, as_bytes(&words), Place::Device)?;
    let bwide = arena.alloc(gpu, 65536 * 4, Place::Device)?;
    let bf = arena.alloc_with(gpu, as_bytes(&floats), Place::Device)?;
    let br = arena.alloc(gpu, n as u64 * 4, Place::Device)?;
    gpu.run_once(|cb| p.dispatch(gpu, cb, &[Range::whole(bw), Range::whole(bwide), Range::whole(bf), Range::whole(br)], (n / 256) as u32))?;
    let wide: Vec<f32> = arena.download(gpu, bwide, 0, 65536 * 4)?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let rounded: Vec<u32> = arena.download(gpu, br, 0, n * 4)?.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
    let bad_wide = (0..65536u32).filter(|&h| !same(wide[h as usize], crate::core::half16::to_f32(h as u16))).count();
    let bad_round = (0..n)
        .filter(|&i| {
            let want = crate::core::half16::from_f32(floats[i]);
            let got = rounded[i] as u16;
            got != want && !(crate::core::half16::to_f32(got).is_nan() && crate::core::half16::to_f32(want).is_nan())
        })
        .count();
    let first_bad = (0..n).find(|&i| rounded[i] as u16 != crate::core::half16::from_f32(floats[i]) && !floats[i].is_nan());
    println!(
        "   {} conversions: widening {} / 65536 wrong, rounding {} / {n} wrong{}",
        crate::core::half16::NAME,
        bad_wide,
        bad_round,
        first_bad.map(|i| format!(" (first: {:e} → {:#06x}, host {:#06x})", floats[i], rounded[i], crate::core::half16::from_f32(floats[i]))).unwrap_or_default()
    );
    Ok(())
}

pub fn bench(gpu: &Gpu, dump: Option<&std::path::Path>, sweep: bool, local: bool, tiles: bool) -> Result<()> {
    let sg = gpu.subgroup;
    let mut arena = Arena::new(gpu)?;
    println!("\n== measurements on {}", gpu.summary());
    println!("   {}", arena.describe(gpu));
    if tiles {
        return bench_gemm(gpu, &mut arena, dump, true);
    }
    let mut pipes: Vec<Pipeline> = Vec::new();

    // 1. selftest
    let st = kn::selftest(sg);
    crate::spv::dump(dump, &st.name, &st.words);
    let p = Pipeline::new(gpu, &st)?;
    let n = 256 * 64;
    let input: Vec<f32> = (0..n).map(|i| ((i * 37) % 101) as f32 * 0.25 - 12.0).collect();
    let bin = arena.alloc_with(gpu, as_bytes(&input), Place::Device)?;
    let bout = arena.alloc(gpu, n as u64 * 4, Place::Device)?;
    let bsum = arena.alloc(gpu, 64 * 4, Place::Device)?;
    gpu.run_once(|cb| p.dispatch(gpu, cb, &[Range::whole(bin), Range::whole(bout), Range::whole(bsum)], 64))?;
    let out: Vec<f32> = arena.download(gpu, bout, 0, n * 4)?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let sums: Vec<f32> = arena.download(gpu, bsum, 0, 64 * 4)?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let bad_out = (0..n).filter(|&i| out[i] != input[i].mul_add(2.0, 1.0)).count();
    let bad_sum = (0..64).filter(|&g| (sums[g] - input[g * 256..(g + 1) * 256].iter().sum::<f32>()).abs() > 1e-3).count();
    println!("   selftest: {} / {n} elements wrong, {} / 64 workgroup sums wrong", bad_out, bad_sum);
    pipes.push(p);
    half_selftest(gpu, &mut arena, dump)?;

    // 2. read bandwidth
    let bytes: u64 = 512 << 20;
    let rk = read_kernel((bytes / 16) as u32, sg);
    crate::spv::dump(dump, &rk.name, &rk.words);
    let p = Pipeline::new(gpu, &rk)?;
    let src = arena.alloc(gpu, bytes, Place::Device)?;
    arena.zero(gpu, src)?;
    let groups = 1024u32;
    let sink = arena.alloc(gpu, groups as u64 * 256 * 4, Place::Device)?;
    let mut best = 0.0f64;
    for _ in 0..5 {
        let reps = 12;
        let t = timed(gpu, reps, &|cb| p.dispatch(gpu, cb, &[Range::whole(src), Range::whole(sink)], groups))?;
        best = best.max(bytes as f64 * reps as f64 / t / 1e9);
    }
    println!("   read bandwidth: {best:.1} GB/s (512 MiB, {groups} groups of 256, best of 5 × 12 passes)");
    pipes.push(p);

    // 3. matvec bf16 at the model's shapes
    let shapes: &[(&str, u32, u32)] = &[
        ("0.8B gate_up", 1024, 7168),
        ("0.8B down", 3584, 1024),
        ("0.8B DeltaNet proj", 1024, 8224),
        ("0.8B lm_head", 1024, 248320),
        ("4B gate_up", 2560, 18432),
        ("4B down", 9216, 2560),
        ("4B lm_head", 2560, 248320),
    ];
    // The variants: the default (device subgroup, one row per subgroup), or
    // with `sweep` every wave the device runs × 1, 2, 4 rows per subgroup.
    let mut variants: Vec<(u32, u32)> = vec![(sg, 1)];
    if sweep {
        variants.clear();
        let mut w = gpu.min_subgroup.max(8);
        while w <= gpu.max_subgroup {
            if gpu.require_subgroup || w == gpu.subgroup {
                for rows in [1, 2, 4] {
                    variants.push((w, rows));
                }
            }
            w *= 2;
        }
    }
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for &(label, kdim, ndim) in shapes {
        let wbytes = kdim as u64 * ndim as u64 * 2;
        if wbytes > gpu.props.limits.max_storage_buffer_range as u64 {
            println!("   matvec {label} {kdim}×{ndim}: {} MiB exceeds maxStorageBufferRange, skipped", wbytes >> 20);
            continue;
        }
        let w: Vec<u16> = (0..kdim as usize * ndim as usize).map(|_| crate::core::half16::from_f32(rng.next() * 0.05)).collect();
        let x: Vec<u16> = (0..kdim as usize).map(|_| crate::core::half16::from_f32(rng.next())).collect();
        // Enough copies of the weights to pass 512 MiB, read in turn: what a
        // decode does (the model does not fit in a cache), not one matrix
        // re-read from L2.
        let copies = ((512u64 << 20) / wbytes).max(1) as usize;
        let mut bws = Vec::with_capacity(copies);
        for _ in 0..copies {
            bws.push(arena.alloc_with(gpu, as_bytes(&w), if local { Place::DeviceOnly } else { Place::Device })?);
        }
        let bx = arena.alloc_with(gpu, as_bytes(&x), Place::Device)?;
        let by = arena.alloc(gpu, ndim as u64 * 4, Place::Device)?;
        let ranges: Vec<[Range; 3]> = bws.iter().map(|&bw| [Range::whole(bw), Range::whole(bx), Range::whole(by)]).collect();
        let mut built = Vec::new();
        for &(wave, rows) in &variants {
            let e = kn::matvec(kdim, ndim, Out::F32, wave, rows);
            crate::spv::dump(dump, &e.name, &e.words);
            let p = Pipeline::new(gpu, &e)?;
            let g = kn::matvec_groups(ndim, wave, rows);
            arena.zero(gpu, by)?;
            gpu.run_once(|cb| p.dispatch(gpu, cb, &ranges[0], g))?;
            let y: Vec<f32> = arena.download(gpu, by, 0, ndim as usize * 4)?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            let mut worst = 0.0f64;
            for r in (0..ndim as usize).step_by((ndim as usize / 512).max(1)).chain(std::iter::once(ndim as usize - 1)) {
                let exact: f64 = (0..kdim as usize).map(|c| crate::core::half16::to_f32(w[r * kdim as usize + c]) as f64 * crate::core::half16::to_f32(x[c]) as f64).sum();
                let norm: f64 = (0..kdim as usize).map(|c| (crate::core::half16::to_f32(w[r * kdim as usize + c]) as f64 * crate::core::half16::to_f32(x[c]) as f64).abs()).sum();
                worst = worst.max((y[r] as f64 - exact).abs() / norm.max(1e-30));
            }
            built.push((wave, rows, p, g, worst, Vec::new()));
        }
        // Interleaved: each round times every variant once.
        let reps = (copies * 2).max(4) as u32;
        for _ in 0..5 {
            for (_, _, p, g, _, times) in built.iter_mut() {
                let turn = std::cell::Cell::new(0usize);
                let t = timed(gpu, reps, &|cb| {
                    let i = turn.get();
                    turn.set(i + 1);
                    p.dispatch(gpu, cb, &ranges[i % copies], *g)
                })? / reps as f64;
                times.push(t);
            }
        }
        for (wave, rows, p, _, worst, times) in built.iter_mut() {
            times.sort_by(|a, b| a.total_cmp(b));
            let med = times[2];
            println!(
                "   matvec {label:20} {kdim:5}×{ndim:6} wave {wave:2} rows {rows}: {:8.1} µs median ({:.1}–{:.1}), {:6.1} GB/s of weights ({copies} copies in turn) · error ≤ {worst:.2e} of Σ|w·x|",
                med * 1e6,
                times[0] * 1e6,
                times[4] * 1e6,
                wbytes as f64 / med / 1e9
            );
            p.destroy(gpu);
        }
    }
    if sweep {
        bench_gemm(gpu, &mut arena, dump, false)?;
    }
    for p in &pipes {
        p.destroy(gpu);
    }
    arena.destroy(gpu);
    Ok(())
}

/// The prefill GEMM `Y[m][N] = X[m][K]·Wᵀ` at the shapes of the prefill, every
/// variant the device runs (SIMT; cooperative matrices of subgroup scope, a
/// few tilings; of workgroup scope with NV2), interleaved, checked against an
/// f64 reference on sampled outputs.
fn bench_gemm(gpu: &Gpu, arena: &mut Arena, dump: Option<&std::path::Path>, tiles: bool) -> Result<()> {
    use super::prefill::{self as pf, CoopTile};
    // `tiles`: every projection of the prefill of 0.8B and 4B (m = 256), the
    // tiles of the device's widest cooperative matrices only.
    let all_shapes: &[(&str, u32, u32, u32)] = &[
        ("0.8B attn qkv", 256, 1024, 5120),
        ("0.8B gate_up", 256, 1024, 7168),
        ("0.8B down", 256, 3584, 1024),
        ("0.8B DeltaNet proj", 256, 1024, 8224),
        ("0.8B out / o", 256, 2048, 1024),
        ("4B attn qkv", 256, 2560, 10240),
        ("4B gate_up", 256, 2560, 18432),
        ("4B down", 256, 9216, 2560),
        ("4B DeltaNet proj", 256, 2560, 12352),
        ("4B out / o", 256, 4096, 2560),
    ];
    let sweep_shapes: &[(&str, u32, u32, u32)] = &[
        ("0.8B gate_up", 128, 1024, 7168),
        ("0.8B gate_up", 256, 1024, 7168),
        ("0.8B down", 256, 3584, 1024),
        ("0.8B DeltaNet proj", 256, 1024, 8224),
        ("4B gate_up", 256, 2560, 18432),
        ("4B down", 256, 9216, 2560),
    ];
    let shapes = if tiles { all_shapes } else { sweep_shapes };
    let mut variants: Vec<(String, Box<dyn Fn(u32, u32) -> (crate::vk::types::Emitted, u32)>)> = Vec::new();
    let sg = gpu.subgroup;
    if tiles && gpu.coopmat2 {
        let kts: Vec<u32> = std::env::var("HERBERT_VK_TILES_KT").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_else(|| vec![16]);
        for (mt, nt) in [(32, 32), (64, 32), (32, 64), (64, 64), (128, 32), (128, 64), (64, 128), (128, 128)] {
            for (stage, tensor) in [(0, false), (2, false), (0, true)] {
              for &kt in &kts {
                let t = CoopTile { mt, nt, kt, tm: 1, tn: 1, sgm: 256 / sg, sgn: 1, workgroup: true, stage, tensor, direct: false };
                variants.push((format!("coop2 wg {mt}x{nt}x{kt} st{stage}{} mf", if tensor { " tensor" } else { "" }), Box::new(move |kd, n| {
                    let mut t = t;
                    while !t.tensor && !n.is_multiple_of(t.nt) && t.nt > 16 {
                        t.nt /= 2;
                    }
                    (pf::gemm_coop(kd, n, Out::F32, sg, t, 256, crate::spv::COOP_HALF, true), 1 + (t.block_m() << 8) + (t.block_n() << 20))
                })));
              }
            }
        }
    }
    // The first kernels, the subgroup-scope tilings and a few NV2 ones.
    if !tiles {
        variants.push(("simt".into(), Box::new(move |kd, n| (pf::gemm_simt(kd, n, Out::F32, sg, false, false), 0))));
        variants.push(("simt v2".into(), Box::new(move |kd, n| (pf::gemm_simt(kd, n, Out::F32, sg, true, false), 0))));
        variants.push(("simt v2 mf".into(), Box::new(move |kd, n| (pf::gemm_simt(kd, n, Out::F32, sg, true, true), 0))));
        for bk in [16, 32] {
            for rows_first in [false, true] {
                for m_first in [false, true] {
                    variants.push((
                        format!("simt v3 k{bk}{}{}", if rows_first { "r" } else { "" }, if m_first { " mf" } else { "" }),
                        Box::new(move |kd, n| (pf::gemm_simt3(kd, n, Out::F32, sg, bk, rows_first, m_first, false), 0)),
                    ));
                    // `W` packed for the kernel (tile-major, `K`-major inside).
                    variants.push((
                        format!("simt v3 k{bk}{}{} pk", if rows_first { "r" } else { "" }, if m_first { " mf" } else { "" }),
                        Box::new(move |kd, n| (pf::gemm_simt3(kd, n, Out::F32, sg, bk, rows_first, m_first, true), 0)),
                    ));
                }
            }
        }
        for &(mt, nt, kt) in &gpu.coopmat_half_tiles {
            for (tm, tn, sgm, sgn, stage) in [(2, 2, 2, 2, 0), (4, 2, 1, 2, 0), (2, 2, 2, 2, 2), (4, 2, 1, 2, 2), (2, 2, 2, 2, 4), (4, 4, 2, 2, 2)] {
                let mut waves = vec![gpu.subgroup];
                if gpu.require_subgroup && gpu.min_subgroup >= 8 && gpu.min_subgroup != gpu.subgroup {
                    waves.push(gpu.min_subgroup);
                }
                for wave in waves {
                    let t = CoopTile { mt, nt, kt, tm, tn, sgm, sgn, workgroup: false, stage, tensor: false, direct: false };
                    variants.push((format!("coop {mt}x{nt}x{kt} {tm}x{tn} sg {sgm}x{sgn} st{stage} w{wave}"), Box::new(move |kd, n| {
                        let mut t = t;
                        while !n.is_multiple_of(t.nt) && t.nt > 16 {
                            t.nt /= 2;
                        }
                        (pf::gemm_coop(kd, n, Out::F32, wave, t, 256, crate::spv::COOP_HALF, false), 1 + (t.block_m() << 8) + (t.block_n() << 20))
                    })));
                }
            }
        }
        if gpu.coopmat2 {
            for (mt, nt, stage, tensor, mf) in [
                (64, 64, 0, false, false),
                (64, 64, 2, false, false),
                (64, 64, 2, false, true),
                (128, 64, 2, false, false),
                (128, 64, 2, false, true),
                (64, 128, 2, false, false),
                (64, 64, 0, true, false),
                (128, 64, 0, true, false),
                (128, 64, 0, true, true),
            ] {
                let t = CoopTile { mt, nt, kt: 16, tm: 1, tn: 1, sgm: 256 / sg, sgn: 1, workgroup: true, stage, tensor, direct: false };
                variants.push((format!("coop2 wg {mt}x{nt}x16 st{stage}{}{}", if tensor { " tensor" } else { "" }, if mf { " mf" } else { "" }), Box::new(move |kd, n| {
                    let mut t = t;
                    while !t.tensor && !n.is_multiple_of(t.nt) && t.nt > 16 {
                        t.nt /= 2;
                    }
                    (pf::gemm_coop(kd, n, Out::F32, sg, t, 256, crate::spv::COOP_HALF, mf), 1 + (t.block_m() << 8) + (t.block_n() << 20))
                })));
            }
        }
    }
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    for &(label, m, kd, n) in shapes {
        let w: Vec<u16> = (0..kd as usize * n as usize).map(|_| crate::core::half16::from_f32(rng.next() * 0.05)).collect();
        let x: Vec<u16> = (0..256 * kd as usize).map(|_| crate::core::half16::from_f32(rng.next())).collect();
        let bw = arena.alloc_with(gpu, as_bytes(&w), Place::Device)?;
        let bx = arena.alloc_with(gpu, as_bytes(&x), Place::Device)?;
        let by = arena.alloc(gpu, 256 * n as u64 * 4, Place::Device)?;
        let bst = arena.alloc_with(gpu, as_bytes(&[0u32, 0, 0, m]), Place::Device)?;
        let ranges = [Range::whole(bst), Range::whole(bw), Range::whole(bx), Range::whole(by), Range::whole(bx), Range::whole(bw)];
        // `W` packed for `gemm_simt3` with `bk` 16 and 32 (variants named `… pk`).
        let mut packed_ranges = Vec::new();
        for bk in [16usize, 32] {
            let wp = pf::pack_simt3(&w, n as usize, kd as usize, bk);
            let bwp = arena.alloc_with(gpu, as_bytes(&wp), Place::Device)?;
            packed_ranges.push([Range::whole(bst), Range::whole(bwp), Range::whole(bx), Range::whole(by), Range::whole(bx), Range::whole(bwp)]);
        }
        let ranges_of = |name: &str| -> [Range; 6] {
            if name.ends_with(" pk") {
                packed_ranges[if name.contains("k32") { 1 } else { 0 }]
            } else {
                ranges
            }
        };
        let mut built = Vec::new();
        let limit = gpu.props.limits.max_compute_shared_memory_size;
        for (name, make) in &variants {
            let (e, code) = make(kd, n);
            if code != 0 {
                let (bm, bn) = ((code >> 8) & 0xFFF, code >> 20);
                let words: Vec<&str> = name.split_whitespace().collect();
                let stage: u32 = words.iter().find_map(|w| w.strip_prefix("st")).and_then(|v| v.parse().ok()).unwrap_or(0);
                let bytes = bm * bn * 4 + if stage > 0 { (bm + bn) * (stage * 16 / 8 + 1) * 16 } else { 0 };
                if bytes > limit {
                    println!("   gemm {label:18} m {m:3} {kd:5}×{n:5} {name:34}: {bytes} B of workgroup memory > {limit}, skipped");
                    continue;
                }
            }
            crate::spv::dump(dump, &e.name, &e.words);
            let p = match Pipeline::new(gpu, &e) {
                Ok(p) => p,
                Err(err) => {
                    println!("   gemm {label:18} m {m} {kd}×{n} {name}: {err}");
                    continue;
                }
            };
            let groups = if code == 0 { pf::gemm_simt_groups(m, n) } else { m.div_ceil((code >> 8) & 0xFFF) * n.div_ceil(code >> 20) };
            arena.zero(gpu, by)?;
            let nb = e.bindings as usize;
            let rg = ranges_of(name);
            gpu.run_once(|cb| p.dispatch(gpu, cb, &rg[..nb], groups))?;
            let y: Vec<f32> = arena.download(gpu, by, 0, m as usize * n as usize * 4)?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            let mut worst = 0.0f64;
            for s in 0..256usize {
                let r = (s * 7919) % m as usize;
                let c = (s * 104729 + 13) % n as usize;
                let exact: f64 = (0..kd as usize).map(|i| crate::core::half16::to_f32(x[r * kd as usize + i]) as f64 * crate::core::half16::to_f32(w[c * kd as usize + i]) as f64).sum();
                let norm: f64 = (0..kd as usize).map(|i| (crate::core::half16::to_f32(x[r * kd as usize + i]) as f64 * crate::core::half16::to_f32(w[c * kd as usize + i]) as f64).abs()).sum();
                worst = worst.max((y[r * n as usize + c] as f64 - exact).abs() / norm.max(1e-30));
            }
            built.push((name.clone(), p, groups, worst, Vec::new(), nb, rg));
        }
        for _ in 0..5 {
            for (_, p, groups, _, times, nb, rg) in built.iter_mut() {
                let reps = 10;
                let t = timed(gpu, reps, &|cb| p.dispatch(gpu, cb, &rg[..*nb], *groups))? / reps as f64;
                times.push(t);
            }
        }
        let flops = 2.0 * m as f64 * kd as f64 * n as f64;
        for (name, p, _, worst, times, _, _) in built.iter_mut() {
            times.sort_by(|a, b| a.total_cmp(b));
            let med = times[2];
            println!(
                "   gemm {label:18} m {m:3} {kd:5}×{n:5} {name:34}: {:9.1} µs median ({:.1}–{:.1}), {:6.2} TFLOP/s · error ≤ {worst:.2e} of Σ|x·w|",
                med * 1e6,
                times[0] * 1e6,
                times[4] * 1e6,
                flops / med / 1e12
            );
            p.destroy(gpu);
        }
    }
    Ok(())
}

/// `PackHalf2x16` against the integer rounding, on all 2^32 f32 patterns (NaNs equal as a class): the count of
/// patterns that differ, and the first.
fn half_exhaustive(gpu: &Gpu, arena: &mut Arena) -> Result<()> {
    use crate::spv::{Elem, Kernel};
    const WG: u32 = 256;
    let mut k = Kernel::new(WG, gpu.subgroup);
    let out = k.buffer(0, Elem::U32);
    let gid = k.global_id();
    let c256 = k.u(256);
    let base = k.imul(gid, c256);
    let zero = k.u(0);
    let acc = k.var_u32(zero);
    let (end, one) = (k.u(256), k.u(1));
    k.for_(zero, end, one, |k, j| {
        let bits = k.iadd(base, j);
        let f = k.bits_to_f(bits);
        // The floating-point rounding against the integer reference widened: bit for bit, NaNs canonical on both sides.
        let r = k.round_f16_fast(f);
        let rb = k.f_to_bits(r);
        let bi = k.f_to_f16_int(f);
        let bw = k.half_to_f(bi);
        let b = k.f_to_bits(bw);
        let (u0, u1) = (k.u(0), k.u(1));
        // NaN payloads are not compared (a NaN is already the failure).
        let am = k.u(0x7FFF_FFFF);
        let abs = k.and(bits, am);
        let infb = k.u(0x7F80_0000);
        let isn = k.ult(infb, abs);
        let eq = k.ieq(rb, b);
        let nan_flag = k.select_u(isn, u1, u0);
        let eq_flag = k.select_u(eq, u1, u0);
        let ok = k.or(nan_flag, eq_flag);
        let same = k.ieq(ok, u1);
        let diff = k.select_u(same, u0, u1);
        // The fast integer conversion against the same reference.
        let ai = k.f_to_f16_fast(f);
        let same2 = k.ieq(ai, bi);
        let diff2 = k.select_u(same2, u0, u1);
        let s16 = k.u(16);
        let d2 = k.shl(diff2, s16);
        let d = k.or(diff, d2);
        let nz = k.ieq(d, u0);
        let isbad = k.b_not(nz);
        let cur = k.get(acc);
        let inc = k.iadd(cur, d);
        let n = k.select_u(isbad, inc, cur);
        k.set(acc, n);
    });
    let tot = k.get(acc);
    k.st(out, gid, tot);
    let e = crate::vk::types::Emitted { name: "f16_exhaustive".into(), words: k.finish(), bindings: 1, subgroup: gpu.subgroup, texel: 0 };
    let p = Pipeline::new(gpu, &e)?;
    let threads: u64 = 1 << 24;
    let b = arena.alloc(gpu, threads * 4, Place::Device)?;
    gpu.run_once(|cb| p.dispatch(gpu, cb, &[Range::whole(b)], (threads / WG as u64) as u32))?;
    let counts: Vec<u32> = arena.download(gpu, b, 0, (threads * 4) as usize)?.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let bad: u64 = counts.iter().map(|&c| (c & 0xFFFF) as u64 + (c >> 16) as u64).sum();
    println!("   floating-point rounding differs {} · fast conversion differs {}", counts.iter().map(|&c| (c & 0xFFFF) as u64).sum::<u64>(), counts.iter().map(|&c| (c >> 16) as u64).sum::<u64>());
    for (t, &c) in counts.iter().enumerate().filter(|(_, &c)| c != 0).step_by(counts.len() / 40 + 1).take(12) {
        println!("     thread {t:#x} (patterns {:#010x}..): {} / {}", t * 256, c & 0xFFFF, c >> 16);
    }
    let first = counts.iter().position(|&c| c != 0).map(|t| format!(" (first in patterns {:#010x}..)", t * 256)).unwrap_or_default();
    println!("   fast integer and floating-point roundings against the integer rounding: {bad} of 2^32 f32 patterns differ{first}");
    // The GeLU·up of the fused matvec on all f16 gates and a spread of ups: each path's chain of roundings.
    for hw in [false, true] {
        let mut k = Kernel::new(WG, gpu.subgroup);
        let out = k.buffer(0, Elem::U32);
        let gid = k.global_id();
        let m16 = k.u(0xFFFF);
        let gh = k.and(gid, m16);
        let gf = k.half_to_f(gh);
        let a = crate::vk::gemma_kernels::gelu(&mut k, gf);
        let conv = |k: &mut Kernel, f| if hw { k.f_to_f16_fast(f) } else { k.f_to_f16_int(f) };
        let ah = conv(&mut k, a);
        let af = k.half_to_f(ah);
        let mulc = k.u(2654435761);
        let sh16 = k.u(16);
        let um = k.imul(gid, mulc);
        let uh = k.shr(um, sh16);
        let uf = k.half_to_f(uh);
        let o = k.fmul(af, uf);
        let oh = conv(&mut k, o);
        let hi = k.shl(ah, sh16);
        let word = k.or(hi, oh);
        k.st(out, gid, word);
        let name = if hw { "gelu_hw" } else { "gelu_int" };
        let e = crate::vk::types::Emitted { name: name.into(), words: k.finish(), bindings: 1, subgroup: gpu.subgroup, texel: 0 };
        let p = Pipeline::new(gpu, &e)?;
        let n: u64 = 1 << 20;
        let b = arena.alloc(gpu, n * 4, Place::Device)?;
        gpu.run_once(|cb| p.dispatch(gpu, cb, &[Range::whole(b)], (n / WG as u64) as u32))?;
        let r: Vec<u32> = arena.download(gpu, b, 0, (n * 4) as usize)?.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if hw {
            let a = GELU_INT.with(|c| c.borrow().clone());
            let d1 = a.iter().zip(&r).filter(|(x, y)| (**x >> 16) != (**y >> 16)).count();
            let d2 = a.iter().zip(&r).filter(|(x, y)| (**x & 0xFFFF) != (**y & 0xFFFF)).count();
            println!("   gelu chain, hw against int, {n} cases: round(gelu) differs {d1}, round(·u) differs {d2}");
        } else {
            GELU_INT.with(|c| *c.borrow_mut() = r);
        }
    }
    Ok(())
}

thread_local! { static GELU_INT: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) }; }

/// [`read_kernel`] over two buffers in one dispatch: the first `g0` groups read `src0` (`n0` `uvec4`s), the others `src1`
/// (`n1`), each at its own grid stride. With `src0` in device memory and `src1` in the host's, one launch reads both, as a
/// decode step reading layers in both places would.
fn read_split_kernel(n0: u32, n1: u32, g0: u32, sg: u32) -> crate::vk::types::Emitted {
    let mut k = Kernel::new(256, sg);
    let src0 = k.buffer(0, Elem::UVec4);
    let src1 = k.buffer(1, Elem::UVec4);
    let sink = k.buffer(2, Elem::U32);
    let g = k.flat_group();
    let lid = k.local_id();
    let ng = k.num_groups(0);
    let wgc = k.u(256);
    let g0c = k.u(g0);
    let zero = k.u(0);
    let acc = k.var_u32(zero);
    let first = k.ult(g, g0c);
    let sum4 = |k: &mut Kernel, v| {
        let a = k.get(acc);
        let mut s = a;
        for c in 0..4 {
            let x = k.comp(v, c);
            s = k.iadd(s, x);
        }
        k.set(acc, s);
    };
    k.if_else(
        first,
        |k| {
            let base = k.imul(g, wgc);
            let i0 = k.iadd(base, lid);
            let stride = k.imul(g0c, wgc);
            let n = k.u(n0);
            k.for_(i0, n, stride, |k, i| {
                let v = k.ld(src0, i);
                sum4(k, v);
            });
        },
        |k| {
            let rel = k.isub(g, g0c);
            let base = k.imul(rel, wgc);
            let i0 = k.iadd(base, lid);
            let g1 = k.isub(ng, g0c);
            let stride = k.imul(g1, wgc);
            let n = k.u(n1);
            k.for_(i0, n, stride, |k, i| {
                let v = k.ld(src1, i);
                sum4(k, v);
            });
        },
    );
    let a = k.get(acc);
    let gid = k.global_id();
    k.st(sink, gid, a);
    crate::vk::types::Emitted { name: format!("read_split_{n0}_{n1}_g{g0}_sg{sg}"), words: k.finish(), bindings: 3, subgroup: sg, texel: 0 }
}

/// `--overlap`: copies from the host's memory into the device on the transfer queue (the DMA engines) while the compute queue's
/// kernel reads the device's memory: each alone, then both at once, timed by the host from the submissions to the fences
/// (the streaming of the layers that do not fit, double-buffered behind the resident layers' kernels).
pub fn bench_overlap(gpu: &Gpu) -> Result<()> {
    let sg = gpu.subgroup;
    println!("\n== copies on the transfer queue beside the compute queue's kernels, {}", gpu.summary());
    let families = unsafe { gpu.instance.get_physical_device_queue_family_properties(gpu.physical) };
    for (i, f) in families.iter().enumerate() {
        println!("   queue family {i}: {:?} ×{}, timestamps {} bits", f.queue_flags, f.queue_count, f.timestamp_valid_bits);
    }
    println!("   compute queue: family {}; transfer queue: {}", gpu.queue_family, gpu.xfer.as_ref().map_or("none".to_string(), |x| format!("family {}", x.family)));
    let Some(x) = gpu.xfer.as_ref() else { return Ok(()) };
    let d = &gpu.device;
    let mut arena = Arena::new(gpu)?;
    let read: u64 = 768 << 20;
    let chunk: u64 = 256 << 20;
    let rk = read_kernel((read / 16) as u32, sg);
    let pr = Pipeline::new(gpu, &rk)?;
    let sink = arena.alloc(gpu, 4096 * 256 * 4, Place::Device)?;
    let dev = arena.alloc(gpu, read, Place::Device)?;
    arena.zero(gpu, dev)?;
    let slot = arena.alloc(gpu, chunk, Place::Device)?;
    let types = arena.host_types(gpu);
    let Some(&(t, _)) = types.iter().find(|h| h.1).or_else(|| types.first()) else {
        println!("   no host memory type");
        return Ok(());
    };
    let host = arena.alloc_typed(gpu, chunk, t, Place::Host)?;
    arena.zero(gpu, host)?;
    // The kernel: the 768 MiB read `kreps` times (about 40 ms); the copies: 256 MiB `creps` times (about 40 ms at 13 GB/s).
    let (kreps, creps) = (16u32, 2u32);
    let kcb = gpu.begin(false)?;
    for _ in 0..kreps {
        pr.dispatch(gpu, kcb, &[Range::whole(dev), Range::whole(sink)], 4096);
    }
    gpu.end(kcb)?;
    let xcb = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(x.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)) }
        .map_err(vk_err("allocate_command_buffers"))?[0];
    unsafe {
        d.begin_command_buffer(xcb, &vk::CommandBufferBeginInfo::default()).map_err(vk_err("begin_command_buffer"))?;
        for _ in 0..creps {
            d.cmd_copy_buffer(xcb, host.buf, slot.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: chunk }]);
        }
        d.end_command_buffer(xcb).map_err(vk_err("end_command_buffer"))?;
    }
    // Submit what is asked (the kernel, the copies, or both) and the seconds until each fence signals.
    let run = |kernel: bool, copy: bool| -> Result<(f64, f64)> {
        unsafe {
            d.reset_fences(&[gpu.fence, x.fence]).map_err(vk_err("reset_fences"))?;
            let t0 = std::time::Instant::now();
            if copy {
                let cbs = [xcb];
                d.queue_submit(x.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], x.fence).map_err(vk_err("queue_submit"))?;
            }
            if kernel {
                let cbs = [kcb];
                d.queue_submit(gpu.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], gpu.fence).map_err(vk_err("queue_submit"))?;
            }
            let (mut tk, mut tc) = (if kernel { None } else { Some(0.0) }, if copy { None } else { Some(0.0) });
            while tk.is_none() || tc.is_none() {
                if tk.is_none() && d.get_fence_status(gpu.fence).map_err(vk_err("get_fence_status"))? {
                    tk = Some(t0.elapsed().as_secs_f64());
                }
                if tc.is_none() && d.get_fence_status(x.fence).map_err(vk_err("get_fence_status"))? {
                    tc = Some(t0.elapsed().as_secs_f64());
                }
            }
            Ok((tk.unwrap_or(0.0), tc.unwrap_or(0.0)))
        }
    };
    let best = |kernel: bool, copy: bool| -> Result<(f64, f64)> {
        let mut b = (f64::MAX, f64::MAX);
        for _ in 0..6 {
            let (k, c) = run(kernel, copy)?;
            b = (b.0.min(k), b.1.min(c));
        }
        Ok(b)
    };
    let (k_alone, _) = best(true, false)?;
    let (_, c_alone) = best(false, true)?;
    let (k_both, c_both) = best(true, true)?;
    let kgb = |t: f64| (read * kreps as u64) as f64 / t / 1e9;
    let cgb = |t: f64| (chunk * creps as u64) as f64 / t / 1e9;
    println!("   kernel alone: {:.2} ms ({:.1} GB/s from the device's memory)", k_alone * 1e3, kgb(k_alone));
    println!("   copies alone: {:.2} ms ({:.2} GB/s host to device)", c_alone * 1e3, cgb(c_alone));
    println!(
        "   both at once: the kernel {:.2} ms ({:.1} GB/s, x{:.3}), the copies {:.2} ms ({:.2} GB/s, x{:.3}); both done in {:.2} ms against {:.2} one after the other",
        k_both * 1e3,
        kgb(k_both),
        k_both / k_alone,
        c_both * 1e3,
        cgb(c_both),
        c_both / c_alone,
        k_both.max(c_both) * 1e3,
        (k_alone + c_alone) * 1e3
    );
    unsafe { d.free_command_buffers(x.pool, &[xcb]) };
    gpu.free(kcb);
    arena.destroy(gpu);
    Ok(())
}

/// The host's memory read by the device over the bus (`herbert-vk-probe --host`), as `herbert-cuda-probe --only host`: the
/// read bandwidth of the emitted kernel on each host-visible type (cached on the host or not) at three grids, the device's own
/// memory for reference, one dispatch reading both at shares of the host from 1 to 10 % (time against the device memory alone),
/// and the copies between the two (`vkCmdCopyBuffer`). Values, best of 5.
pub fn bench_host(gpu: &Gpu) -> Result<()> {
    let sg = gpu.subgroup;
    let mut arena = Arena::new(gpu)?;
    println!("\n== host memory over the bus, {}", gpu.summary());
    println!("   {}", arena.describe(gpu));
    let p = &gpu.mem_props;
    for i in 0..p.memory_heap_count as usize {
        println!("   heap {i}: {:.2} GiB {:?}", p.memory_heaps[i].size as f64 / (1u64 << 30) as f64, p.memory_heaps[i].flags);
    }
    let bytes: u64 = 512 << 20;
    let rk = read_kernel((bytes / 16) as u32, sg);
    let pr = Pipeline::new(gpu, &rk)?;
    let best_of = |src: Buffer, sink: Buffer, groups: u32, reps: u32| -> Result<f64> {
        let mut best = 0.0f64;
        for _ in 0..5 {
            let t = timed(gpu, reps, &|cb| pr.dispatch(gpu, cb, &[Range::whole(src), Range::whole(sink)], groups))?;
            best = best.max(bytes as f64 * reps as f64 / t / 1e9);
        }
        Ok(best)
    };
    let sink = arena.alloc(gpu, 4096 * 256 * 4, Place::Device)?;
    let dev = arena.alloc(gpu, bytes, Place::Device)?;
    arena.zero(gpu, dev)?;
    for groups in [256u32, 1024, 4096] {
        println!("   device memory, {groups} groups: {:.1} GB/s", best_of(dev, sink, groups, 12)?);
    }
    let mut hosts = Vec::new();
    for (t, cached) in arena.host_types(gpu) {
        let hb = match arena.alloc_typed(gpu, bytes, t, Place::Host) {
            Ok(b) => b,
            Err(e) => {
                println!("   host type {t} ({}): {e}", if cached { "cached" } else { "uncached" });
                continue;
            }
        };
        arena.zero(gpu, hb)?;
        for groups in [8u32, 16, 32, 64, 128, 256, 1024, 4096] {
            println!("   host type {t} ({}), {groups} groups: {:.2} GB/s", if cached { "cached" } else { "uncached" }, best_of(hb, sink, groups, 2)?);
        }
        hosts.push((t, cached, hb));
    }
    // One dispatch over both: 768 MiB, a share in the host's memory, groups split in proportion.
    let total: u64 = 768 << 20;
    let dev2 = arena.alloc(gpu, total, Place::Device)?;
    arena.zero(gpu, dev2)?;
    let groups = 4096u32;
    let t_dev = {
        let k = read_split_kernel((total / 16) as u32, 0, groups, sg);
        let p2 = Pipeline::new(gpu, &k)?;
        let mut best = f64::MAX;
        for _ in 0..5 {
            best = best.min(timed(gpu, 4, &|cb| p2.dispatch(gpu, cb, &[Range::whole(dev2), Range::whole(dev2), Range::whole(sink)], groups))? / 4.0);
        }
        best
    };
    println!("   device memory alone, 768 MiB in one dispatch: {:.3} ms ({:.1} GB/s)", t_dev * 1e3, total as f64 / t_dev / 1e9);
    for &(t, cached, hb) in &hosts {
        for pct in [1.0f64, 2.0, 3.5, 4.0, 5.0, 10.0] {
            let n1 = ((total as f64 * pct / 100.0) as u64 / 16 / 256 * 256).min(bytes / 16);
            let n0 = total / 16 - n1;
            let g0 = ((groups as f64 * (1.0 - pct / 100.0)).round() as u32).clamp(1, groups - 1);
            let k = read_split_kernel(n0 as u32, n1 as u32, g0, sg);
            let p2 = Pipeline::new(gpu, &k)?;
            let mut best = f64::MAX;
            for _ in 0..5 {
                best = best.min(timed(gpu, 4, &|cb| p2.dispatch(gpu, cb, &[Range::whole(dev2), Range::whole(hb), Range::whole(sink)], groups))? / 4.0);
            }
            println!("   split, host type {t} ({}), {pct}% in the host: {:.3} ms, x{:.3} the device alone", if cached { "cached" } else { "uncached" }, best * 1e3, best / t_dev);
            // The host's groups first in the grid: they start with the others instead of after them.
            let g1 = (groups - g0).clamp(1, groups - 1);
            let k = read_split_kernel(n1 as u32, n0 as u32, g1, sg);
            let p3 = Pipeline::new(gpu, &k)?;
            let mut best = f64::MAX;
            for _ in 0..5 {
                best = best.min(timed(gpu, 4, &|cb| p3.dispatch(gpu, cb, &[Range::whole(hb), Range::whole(dev2), Range::whole(sink)], groups))? / 4.0);
            }
            println!("   split, host type {t} ({}), {pct}% in the host, its groups first: {:.3} ms, x{:.3} the device alone", if cached { "cached" } else { "uncached" }, best * 1e3, best / t_dev);
            // The host's share read by a few groups only (it saturates the bus from 8): do the device's reads still wait?
            for few in [8u32, 16, 32] {
                let k = read_split_kernel(n1 as u32, n0 as u32, few, sg);
                let p4 = Pipeline::new(gpu, &k)?;
                let mut best = f64::MAX;
                for _ in 0..5 {
                    best = best.min(timed(gpu, 4, &|cb| p4.dispatch(gpu, cb, &[Range::whole(hb), Range::whole(dev2), Range::whole(sink)], groups))? / 4.0);
                }
                println!("   split, host type {t} ({}), {pct}% in the host, {few} groups first on it: {:.3} ms, x{:.3} the device alone", if cached { "cached" } else { "uncached" }, best * 1e3, best / t_dev);
            }
        }
    }
    // The copies, 512 MiB.
    for &(t, cached, hb) in &hosts {
        let mut up = 0.0f64;
        let mut down = 0.0f64;
        for _ in 0..5 {
            let region = [vk::BufferCopy { src_offset: 0, dst_offset: 0, size: bytes }];
            let tu = timed(gpu, 2, &|cb| unsafe { gpu.device.cmd_copy_buffer(cb, hb.buf, dev.buf, &region) })?;
            let td = timed(gpu, 2, &|cb| unsafe { gpu.device.cmd_copy_buffer(cb, dev.buf, hb.buf, &region) })?;
            up = up.max(2.0 * bytes as f64 / tu / 1e9);
            down = down.max(2.0 * bytes as f64 / td / 1e9);
        }
        println!("   copy, host type {t} ({}): host to device {up:.2} GB/s, device to host {down:.2} GB/s", if cached { "cached" } else { "uncached" });
    }
    arena.destroy(gpu);
    Ok(())
}

/// Q4_0 weights `[n][k/2]` bytes and their f16 scales `[n][k/32]` by tiles ([`super::prefill::GemmMem`]): `w` as
/// `[n/bn][k/bk][bn][16·ks]` bytes, the scales as `[n/bn][k/bk][bn][ks]` f16 (`bk = 32·ks`).
pub fn pack_q4_tiles(data: &[u8], scales: &[u8], n: usize, k: usize, bn: usize, ks: usize) -> (Vec<u8>, Vec<u8>) {
    assert!(n % bn == 0 && k % (32 * ks) == 0 && data.len() == n * k / 2 && scales.len() == n * k / 16);
    let (mut w, mut s) = (Vec::with_capacity(data.len()), Vec::with_capacity(scales.len()));
    for t in 0..n / bn {
        for kb in 0..k / (32 * ks) {
            for r in t * bn..(t + 1) * bn {
                let a = r * k / 2 + kb * 16 * ks;
                w.extend_from_slice(&data[a..a + 16 * ks]);
                let b = r * k / 16 + kb * 2 * ks;
                s.extend_from_slice(&scales[b..b + 2 * ks]);
            }
        }
    }
    (w, s)
}

/// `herbert-vk-probe --tuiles`: the Q4 prefill GEMM of the 9B, its operands in device memory as the checkpoint has them or by
/// tiles, its groups in several orders, on several tiles; every variant's output compared bit for bit with the first one's.
/// A weight matrix is read from `copies` buffers in turn (256 MiB at least: the engine reads a layer's once, out of any cache).
/// CSV lines `T,shape,m,tile,layout,order,median_us,min_us,max_us,ratio,bits`; `Q,...` the activations' quantiser.
/// The shapes of `--shapes` (`name=KxN,…`), the 9B's without it.
pub fn tuiles_shapes(arg: Option<&str>) -> std::result::Result<Vec<(String, u32, u32)>, String> {
    let Some(arg) = arg else {
        return Ok([("gate_up", 4096, 24576), ("down", 12288, 4096), ("dn_proj", 4096, 12352), ("o_out", 4096, 4096), ("qkv", 4096, 10240)].iter().map(|&(l, k, n)| (l.to_string(), k, n)).collect());
    };
    arg.split(',')
        .map(|s| {
            let (name, kn) = s.split_once('=').ok_or_else(|| format!("--shapes {s}: name=KxN expected"))?;
            let (k, n) = kn.split_once('x').ok_or_else(|| format!("--shapes {s}: name=KxN expected"))?;
            let num = |v: &str| v.parse::<u32>().map_err(|e| format!("--shapes {s}: {e}"));
            Ok((name.to_string(), num(k)?, num(n)?))
        })
        .collect()
}

pub fn bench_tuiles(gpu: &Gpu, rounds: usize, pass: usize, shapes: &[(String, u32, u32)]) -> Result<()> {
    use super::prefill::{self as pf, GemmMem};
    let sg = 32u32;
    let Some(tile) = gpu.int8_tile else {
        println!("no int8 cooperative matrices");
        return Ok(());
    };
    println!("# {} · int8 tile {:?} · rounds {rounds}", gpu.summary(), tile);
    let ms: Vec<u32> = if pass >= 2 { vec![1024, 256, 64, 32, 16] } else { vec![1024, 1000, 512, 256, 128, 64, 32, 16] };
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for &(ref label, kd, n) in shapes {
        let mut arena = Arena::new(gpu)?;
        let (ku, nu) = (kd as usize, n as usize);
        let data: Vec<u8> = (0..nu * ku / 2).map(|_| ((rng.next() * 0.5 + 0.5) * 255.99) as u8).collect();
        let scales: Vec<u8> = (0..nu * ku / 32).flat_map(|_| crate::core::half16::from_f32(rng.next() * 0.01).to_le_bytes()).collect();
        let x: Vec<u16> = (0..1024 * ku).map(|_| crate::core::half16::from_f32(rng.next())).collect();
        let copies = ((256usize << 20) / data.len()).max(1) + 1;
        let bx = arena.alloc_with(gpu, as_bytes(&x), Place::Device)?;
        // Split-K: the largest slice count of the shape (gate_up's partial sums at 8 slices would take 800 MB).
        let max_split = if n > 16384 { 4 } else { 8 };
        let by = arena.alloc(gpu, 1024 * n as u64 * 2, Place::Device)?;
        let bp = if pass == 3 { Some(arena.alloc(gpu, max_split as u64 * 1024 * n as u64 * 4, Place::Device)?) } else { None };
        let mut reducers: Vec<(u32, Pipeline)> = Vec::new();
        let mut state = vec![0u32; 64];
        let mut states = Vec::new();
        for &m in &ms {
            state[super::types::STATE_ROWS as usize] = m;
            states.push(arena.alloc_with(gpu, as_bytes(&state), Place::Device)?);
        }
        let mut plain = Vec::new();
        for _ in 0..copies {
            plain.push((arena.alloc_with(gpu, &data, Place::Device)?, arena.alloc_with(gpu, &scales, Place::Device)?));
        }
        // The variants: (tile key, mem).
        let mut list: Vec<(u32, GemmMem)> = Vec::new();
        let z = GemmMem::SERPENTINE;
        // Pass 4 (occupation): per variant `[abl, ax, rs]` of `gemm_q4_khr` (the others `[0, 1, 0]`, the engine's).
        let mut extra: Vec<[u32; 3]> = Vec::new();
        if pass == 4 {
            // The engine's tile, then the same with the rescale ablated (wrong results: where the time goes), every way of
            // rescaling, the activations per row; then the same on the packed operands.
            for bits in [0u32, 7] {
                let mem = GemmMem { w: bits & 1 != 0, s: bits & 2 != 0, x: bits & 4 != 0, order: 1, ..Default::default() };
                for e in [[0u32, 1, 0], [1, 1, 0], [2, 1, 0], [32, 1, 0], [64, 1, 0], [0, 1, 1], [0, 1, 2], [0, 1, 3], [0, 0, 0], [0, 0, 3], [1, 0, 0]] {
                    if bits == 7 && e[1] == 0 {
                        continue;
                    }
                    list.push((22222, mem));
                    extra.push(e);
                }
            }
        } else if pass == 3 {
            list.push((22222, GemmMem { order: 1, ..Default::default() }));
            for (key, bits, order) in [(22222u32, 0u32, 1u32), (22222, 3, 4 | z), (122222, 7, 1), (12122, 3, 1), (112122, 3, 1), (122122, 3, 1), (22122, 7, 1)] {
                for split in [1u32, 2, 3, 4, 6, 8] {
                    let bk = 32 * (key % 10);
                    if (key, bits, order, split) == (22222, 0, 1, 1) || split > max_split || kd % (split * bk) != 0 {
                        continue;
                    }
                    list.push((key, GemmMem { w: bits & 1 != 0, s: bits & 2 != 0, x: bits & 4 != 0, order, split }));
                }
            }
        } else if pass == 2 {
            // The first one is the engine's, what every ratio and every bit compares with.
            list.push((22222, GemmMem { w: false, s: false, x: false, order: 1, ..Default::default() }));
            for key in [22222u32, 122222, 32222, 132222, 142222, 122224, 124222, 122242, 122422, 122122, 22122, 112122, 12122] {
                for bits in [0u32, 3, 7] {
                    for order in [1, 2, 4, 8, 16, 2 | z, 4 | z, 8 | z] {
                        if (key, bits, order) != (22222, 0, 1) {
                            list.push((key, GemmMem { w: bits & 1 != 0, s: bits & 2 != 0, x: bits & 4 != 0, order, ..Default::default() }));
                        }
                    }
                }
            }
        } else {
        for bits in 0..8u32 {
            for order in [1, 16, 2, 4, 8, 16 | z, 4 | z] {
                list.push((22222, GemmMem { w: bits & 1 != 0, s: bits & 2 != 0, x: bits & 4 != 0, order, ..Default::default() }));
            }
        }
        for key in [22224u32, 122222, 12222, 21222, 22122, 12122, 11222, 32222] {
            for bits in [0u32, 3, 7] {
                for order in [1, 16] {
                    list.push((key, GemmMem { w: bits & 1 != 0, s: bits & 2 != 0, x: bits & 4 != 0, order, ..Default::default() }));
                }
            }
        }
        }
        struct V {
            key: u32,
            mem: GemmMem,
            ex: [u32; 3],
            p: Pipeline,
            bm: u32,
            bn: u32,
            w: Vec<(Buffer, Buffer)>,
            xq: Buffer,
            xs: Buffer,
            split: u32,
        }
        // Per (bn, ks) the packed weights; per (bm, bk) the packed activations (quantised per m below, so a pipeline each).
        let mut packed: Vec<((u32, u32), Vec<(Buffer, Buffer)>)> = Vec::new();
        let mut quants: Vec<((u32, u32), Pipeline, Buffer, Buffer)> = Vec::new();
        let mut vs: Vec<V> = Vec::new();
        for (vi, (key, mem)) in list.into_iter().enumerate() {
            let ex = extra.get(vi).copied().unwrap_or([0, 1, 0]);
            let d = |p: u32| (key / 10u32.pow(p)) % 10;
            let (sgm, sgn, tm, tn, ks) = (d(4), d(3), d(2), d(1), d(0));
            let stages = if d(5) == 1 { 1 } else { 2 };
            let (bm, bn, wg) = (sgm * tm * tile.0, sgn * tn * 16, sgm * sgn * sg);
            let words = stages * (bm + bn) * (2 * ks + 1);
            if n % bn != 0 || kd % (32 * ks) != 0 || wg < 64 || (bm * 2 * ks) % wg != 0 || bn * ks / 2 > wg || sgm * sgn * 80 + 64 > words
                || stages * ((bm + bn) * (2 * ks + 1) * 16 + ks * (bm + bn) * 4) > gpu.props.limits.max_compute_shared_memory_size
            {
                println!("# tile {key} does not fit {kd}x{n}");
                continue;
            }
            let band = mem.order & 0xFFFF;
            // "16": the whole block's row tiles of a column tile, whatever the tile's height.
            let mem = if band == 16 { GemmMem { order: (1024 / bm).max(1) | (mem.order & z), ..mem } } else { mem };
            let e = pf::gemm_q4_khr_mem(kd, n, Out::Bf16, sg, sgm, sgn, tm, tn, ks, stages, false, ex[0], tile, ex[1], ex[2], false, 0, mem);
            let p = match Pipeline::new(gpu, &e) {
                Ok(p) => p,
                Err(err) => {
                    println!("# {} not built: {err}", e.name);
                    continue;
                }
            };
            let qk = if mem.x { (bm, 32 * ks) } else { (0, 0) };
            if !quants.iter().any(|q| q.0 == qk) {
                let q = pf::quant_blocks_u8_packed(kd, sg, qk.0, qk.1);
                let qp = Pipeline::new(gpu, &q)?;
                let rows = if qk.0 == 0 { 1024 } else { 1024u64.next_multiple_of(qk.0 as u64) };
                let xq = arena.alloc(gpu, rows * kd as u64, Place::Device)?;
                arena.zero(gpu, xq)?;
                let xs = arena.alloc(gpu, 1024 * (kd as u64 / 32) * 4, Place::Device)?;
                quants.push((qk, qp, xq, xs));
            }
            let (xq, xs) = quants.iter().find(|q| q.0 == qk).map(|q| (q.2, q.3)).expect("quantiser");
            if (mem.w || mem.s) && !packed.iter().any(|v| v.0 == (bn, ks)) {
                let (pw, ps) = pack_q4_tiles(&data, &scales, nu, ku, bn as usize, ks as usize);
                let mut c = Vec::new();
                for _ in 0..copies {
                    c.push((arena.alloc_with(gpu, &pw, Place::Device)?, arena.alloc_with(gpu, &ps, Place::Device)?));
                }
                packed.push(((bn, ks), c));
            }
            let w = (0..copies)
                .map(|c| {
                    let pk = packed.iter().find(|v| v.0 == (bn, ks)).map(|v| v.1[c]);
                    (if mem.w { pk.expect("packed").0 } else { plain[c].0 }, if mem.s { pk.expect("packed").1 } else { plain[c].1 })
                })
                .collect();
            if mem.split > 1 && !reducers.iter().any(|r| r.0 == mem.split) {
                reducers.push((mem.split, Pipeline::new(gpu, &pf::gemm_splitk_reduce(n, Out::Bf16, mem.split))?));
            }
            vs.push(V { key, mem, ex, p, bm, bn, w, xq, xs, split: mem.split.max(1) });
        }
        println!("# {label} {kd}x{n}: {} variants, {copies} copies of the weights", vs.len());
        for (mi, &m) in ms.iter().enumerate() {
            let st = Range::whole(states[mi]);
            let run_q = |q: &((u32, u32), Pipeline, Buffer, Buffer)| gpu.run_once(|cb| q.1.dispatch(gpu, cb, &[Range::whole(bx), Range::whole(q.2), Range::whole(q.3)], m));
            for q in &quants {
                run_q(q)?;
            }
            let ranges = |v: &V, c: usize| [st, Range::whole(v.w[c].0), Range::whole(v.xq), Range::whole(if v.split > 1 { bp.expect("partial") } else { by }), Range::whole(v.xs), Range::whole(v.w[c].1)];
            // The GEMM, then with split-K the sum of its slices into `by`.
            let run = |v: &V, c: usize, cb| {
                let g = pf::gemm_u8_groups(m, n, v.bm, v.bn) * v.split;
                v.p.dispatch(gpu, cb, &ranges(v, c), g);
                if v.split > 1 {
                    let r = &reducers.iter().find(|r| r.0 == v.split).expect("reducer").1;
                    r.dispatch(gpu, cb, &[st, Range::whole(bp.expect("partial")), Range::whole(by)], (m * n / 8).div_ceil(256));
                }
            };
            let ylen = m as usize * nu * 2;
            let mut reference: Vec<u8> = Vec::new();
            let mut same = Vec::new();
            // The largest difference from the reference over its largest magnitude.
            let mut gap = Vec::new();
            let h = |b: &[u8]| crate::core::half16::to_f32(u16::from_le_bytes([b[0], b[1]]));
            for v in &vs {
                arena.zero(gpu, by)?;
                gpu.run_once(|cb| run(v, 0, cb))?;
                let y = arena.download(gpu, by, 0, ylen)?;
                if reference.is_empty() {
                    reference = y;
                    let nz = reference.iter().filter(|&&b| b != 0).count();
                    assert!(nz > ylen / 2, "the reference output is empty");
                    same.push(0usize);
                    gap.push(0.0f64);
                } else {
                    same.push(reference.chunks_exact(2).zip(y.chunks_exact(2)).filter(|(a, b)| a != b).count());
                    let big = reference.chunks_exact(2).map(|a| h(a).abs() as f64).fold(0.0, f64::max);
                    let d = reference.chunks_exact(2).zip(y.chunks_exact(2)).map(|(a, b)| (h(a) as f64 - h(b) as f64).abs()).fold(0.0, f64::max);
                    gap.push(d / big);
                }
            }
            let reps = (copies as u32) * (1024 / m).clamp(1, 16);
            let mut times: Vec<Vec<f64>> = vec![Vec::new(); vs.len()];
            for r in 0..rounds + 1 {
                for j in 0..vs.len() {
                    // Another starting variant each round; the first round warms up and is dropped.
                    let i = (j + r * 7) % vs.len();
                    let v = &vs[i];
                    let turn = std::cell::Cell::new(0usize);
                    let t = timed(gpu, reps, &|cb| {
                        let c = turn.get();
                        turn.set(c + 1);
                        run(v, c % copies, cb)
                    })? / reps as f64;
                    if r > 0 {
                        times[i].push(t);
                    }
                }
            }
            let med = |v: &mut Vec<f64>| {
                v.sort_by(|a, b| a.total_cmp(b));
                v[v.len() / 2]
            };
            let base = med(&mut times[0]);
            for (i, v) in vs.iter().enumerate() {
                let t = med(&mut times[i]);
                let mut l = format!("{}{}{}", if v.mem.w { "W" } else { "-" }, if v.mem.s { "S" } else { "-" }, if v.mem.x { "X" } else { "-" });
                if pass == 4 {
                    l += &format!(" abl{} ax{} rs{}", v.ex[0], v.ex[1], v.ex[2]);
                }
                println!("T,{label},{m},{},{l},g{}{},{:.2},{:.2},{:.2},{:.4},{},{},{:.3e}", v.key, v.mem.order & 0xFFFF, if v.mem.order & z != 0 { "z" } else { "" }, t * 1e6, times[i][0] * 1e6, times[i][times[i].len() - 1] * 1e6, base / t, same[i], v.split, gap[i]);
            }
            for q in &quants {
                let mut ts = Vec::new();
                for r in 0..rounds + 1 {
                    let t = timed(gpu, 16, &|cb| q.1.dispatch(gpu, cb, &[Range::whole(bx), Range::whole(q.2), Range::whole(q.3)], m))? / 16.0;
                    if r > 0 {
                        ts.push(t);
                    }
                }
                let t = med(&mut ts);
                println!("Q,{label},{m},{}x{},{:.2},{:.2},{:.2}", q.0 .0, q.0 .1, t * 1e6, ts[0] * 1e6, ts[ts.len() - 1] * 1e6);
            }
        }
        for v in &vs {
            v.p.destroy(gpu);
        }
        for q in &quants {
            q.1.destroy(gpu);
        }
        for r in &reducers {
            r.1.destroy(gpu);
        }
        arena.destroy(gpu);
    }
    println!("# ALLDONE-tuiles");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::pack_q4_tiles;
    use crate::vk::prefill::GemmMem;

    /// `gemm.tuile`'s packed copy: every weight byte and every scale at the place `[n/bn][k/bk][bn][…]` says, none lost.
    #[test]
    fn q4_tiles_put_every_byte_where_the_layout_says() {
        let (n, k, bn, ks) = (128usize, 256usize, 64usize, 2usize);
        let data: Vec<u8> = (0..n * k / 2).map(|i| (i * 7 + i / 251) as u8).collect();
        let scales: Vec<u8> = (0..n * k / 16).map(|i| (i * 13 + 5) as u8).collect();
        let (w, s) = pack_q4_tiles(&data, &scales, n, k, bn, ks);
        assert_eq!((w.len(), s.len()), (data.len(), scales.len()));
        let bk = 32 * ks;
        for r in 0..n {
            for c in 0..k / 2 {
                let (t, kb, rr, cc) = (r / bn, c / (bk / 2), r % bn, c % (bk / 2));
                assert_eq!(w[((t * (k / bk) + kb) * bn + rr) * (bk / 2) + cc], data[r * k / 2 + c], "weight byte ({r}, {c})");
            }
            for c in 0..k / 16 {
                let (t, kb, rr, cc) = (r / bn, c / (2 * ks), r % bn, c % (2 * ks));
                assert_eq!(s[((t * (k / bk) + kb) * bn + rr) * (2 * ks) + cc], scales[r * k / 16 + c], "scale byte ({r}, {c})");
            }
        }
    }

    /// Without `gemm.tuile` nor `gemm.order`, the GEMM's name (its pipeline cache key) is the one it had before the tiles.
    #[test]
    fn the_default_layout_adds_nothing_to_the_kernel_name() {
        assert_eq!(GemmMem::default().tag(), "");
        let m = GemmMem { w: true, s: true, order: 4 | GemmMem::SERPENTINE, ..Default::default() };
        assert_eq!(m.tag(), "_pkws_g4z");
    }

    /// `--shapes`: the 9B's five without it, `name=KxN` otherwise, a malformed one refused.
    #[test]
    fn the_bench_takes_the_shapes_it_is_given() {
        assert_eq!(super::tuiles_shapes(None).unwrap().len(), 5);
        assert_eq!(super::tuiles_shapes(Some("gate_up=2560x18432,o=2048x2560")).unwrap(), vec![("gate_up".to_string(), 2560, 18432), ("o".to_string(), 2048, 2560)]);
        assert!(super::tuiles_shapes(Some("gate_up=2560")).is_err());
    }
}

/// The matrix units' peak (`herbert-vk-probe --peak`): `accs` independent accumulators per subgroup, each
/// `acc = A·B + acc` `iters` times on operands loaded once from workgroup memory, the accumulators stored at the end.
/// `f16`: f16 operands, f32 accumulator (`rt × 16 × 16`); otherwise int8 read as signed, s32 accumulator
/// (`rt × 16 × kt`, the device's int8 tile).
fn peak_kernel(sg: u32, sgs: u32, tile: (u32, u32), accs: u32, f16: bool) -> crate::vk::types::Emitted {
    use crate::spv::CoopElem;
    let (rt, kt) = if f16 { (tile.0, 16) } else { tile };
    let mut k = Kernel::new(sg * sgs, sg);
    let state = k.buffer(0, Elem::U32);
    let out = k.buffer(1, Elem::U32);
    let sh = k.shared_vec4(128);
    let lid = k.local_id();
    let c128 = k.u(128);
    let idx = k.umod(lid, c128);
    // Operands: small values (int8 1..4; f16 between 1/16 and 1/4), so nothing overflows nor turns into a NaN.
    let word = if f16 {
        let base = k.u(0x2c00_2c00);
        let three = k.u(3);
        let low = k.and(idx, three);
        let sh8 = k.u(8);
        let low = k.shl(low, sh8);
        k.or(base, low)
    } else {
        let three = k.u(3);
        let low = k.and(idx, three);
        let one = k.u(0x0101_0101);
        let m = k.imul(low, one);
        k.iadd(m, one)
    };
    let v = k.uvec4([word; 4]);
    k.sst(sh, idx, v);
    k.barrier();
    let (ea, eb, ec) = if f16 { (CoopElem::F16, CoopElem::F16, CoopElem::F32) } else { (CoopElem::U8, CoopElem::U8, CoopElem::U32) };
    let ta = k.coopmat_type_scoped(ea, rt, kt, 0, false);
    let tb = k.coopmat_type_scoped(eb, kt, 16, 1, false);
    let tc = k.coopmat_type_scoped(ec, rt, 16, 2, false);
    let row = if f16 { kt * 2 / 16 } else { kt / 16 };
    let zero = k.u(0);
    let a = k.coop_load_shared(ta, sh, zero, false, row);
    let at = k.u(64);
    let b = k.coop_load_shared(tb, sh, at, true, row);
    let z = k.coopmat_fill(tc, ec, 0.0);
    let vars: Vec<_> = (0..accs).map(|_| k.var_of(tc, z)).collect();
    let iters = k.ld(state, zero);
    let one = k.u(1);
    k.for_(zero, iters, one, |k, _| {
        for &v in &vars {
            let c = k.get(v);
            let c = if f16 { k.coop_muladd(tc, a, b, c) } else { k.coop_muladd_signed(tc, a, b, c) };
            k.set(v, c);
        }
    });
    let g = k.flat_group();
    let sgid = k.subgroup_id();
    let sgsc = k.u(sgs);
    let gs = k.imul(g, sgsc);
    let gs = k.iadd(gs, sgid);
    for (i, &v) in vars.iter().enumerate() {
        let per = k.u(accs * rt * 16);
        let base = k.imul(gs, per);
        let off = k.u(i as u32 * rt * 16);
        let base = k.iadd(base, off);
        let c = k.get(v);
        k.coop_store(out, base, c, 16);
    }
    let name = format!("peak_{}_sg{sg}x{sgs}_a{accs}", if f16 { "f16" } else { "s8" });
    crate::vk::types::Emitted { name, words: k.finish(), bindings: 2, subgroup: sg, texel: 0 }
}

/// The ladder from the peak to the engine's GEMM (`--ladder`, 2026-12-10): f16 `tm × tn` accumulators of `rt × 16` per subgroup,
/// their A (`rt × 16`) and B (`16 × 16`) fragments loaded again at every step of K: `src` 0 kept in registers (the peak), 1 from
/// workgroup memory (filled once), 2 from a storage buffer (A row-major, B column-major when `bcol`, else row-major), the K
/// offset moving with the step (64 columns of SLM, 1 024 of the buffer, so nothing is hoisted).
fn ladder_kernel(sg: u32, sgs: u32, rt: u32, tm: u32, tn: u32, src: u32, bcol: bool) -> crate::vk::types::Emitted {
    use crate::spv::CoopElem;
    let mut k = Kernel::new(sg * sgs, sg);
    let state = k.buffer(0, Elem::U32);
    let out = k.buffer(1, Elem::U32);
    let ab = k.buffer(2, Elem::U16);
    let bb = k.buffer(3, Elem::U16);
    // SLM: 64 rows of A and 64 columns of B, 64 halves (8 uvec4) each.
    let sh = k.shared_vec4(128 * 8);
    let lid = k.local_id();
    let n1024 = k.u(1024);
    let wgc = k.u(sg * sgs);
    k.for_(lid, n1024, wgc, |k, i| {
        let three = k.u(3);
        let low = k.and(i, three);
        let sh8 = k.u(8);
        let low = k.shl(low, sh8);
        let base = k.u(0x2c00_2c00);
        let w = k.or(base, low);
        let v = k.uvec4([w; 4]);
        k.sst(sh, i, v);
    });
    k.barrier();
    let ta = k.coopmat_type_scoped(CoopElem::F16, rt, 16, 0, false);
    let tb = k.coopmat_type_scoped(CoopElem::F16, 16, 16, 1, false);
    let tc = k.coopmat_type_scoped(CoopElem::F32, rt, 16, 2, false);
    let z = k.coopmat_fill(tc, CoopElem::F32, 0.0);
    let vars: Vec<_> = (0..tm * tn).map(|_| k.var_of(tc, z)).collect();
    let zero = k.u(0);
    let sgid = k.subgroup_id();
    let g = k.flat_group();
    // Registers (src 0): loaded once.
    let a0 = k.coop_load_shared(ta, sh, zero, false, 8);
    let b0 = k.coop_load_shared(tb, sh, zero, true, 8);
    let iters = k.ld(state, zero);
    let one = k.u(1);
    let kb = 1024u32;
    k.for_(zero, iters, one, |k, it| {
        let (a, b): (Vec<u32>, Vec<u32>) = match src {
            0 => (vec![a0; tm as usize], vec![b0; tn as usize]),
            1 => {
                // K offset: 16 halves (2 uvec4) a step, over 64 halves.
                let three = k.u(3);
                let ks = k.and(it, three);
                let two = k.u(2);
                let ko = k.imul(ks, two);
                let a = (0..tm).map(|i| {
                    let r = k.u((i * rt) % 64 * 8);
                    let at = k.iadd(r, ko);
                    k.coop_load_shared(ta, sh, at, false, 8)
                }).collect();
                let b = (0..tn).map(|j| {
                    let c = k.u(512 + (j * 16) % 64 * 8);
                    let at = k.iadd(c, ko);
                    k.coop_load_shared(tb, sh, at, true, 8)
                }).collect();
                (a, b)
            }
            _ => {
                let m63 = k.u(63);
                let ks = k.and(it, m63);
                let s16 = k.u(16);
                let ko = k.imul(ks, s16);
                // The subgroup's rows / columns: 256 of each, K 1 024.
                let gsg = { let c_ = k.u(sgs); k.imul(g, c_) };
                let gsg = k.iadd(gsg, sgid);
                let m3 = k.u(3);
                let slot = k.and(gsg, m3);
                let a = (0..tm).map(|i| {
                    let rbase = { let c_ = k.u(tm * rt); k.imul(slot, c_) };
                    let r = { let c_ = k.u(i * rt); k.iadd(rbase, c_) };
                    let at = { let c_ = k.u(kb); k.imul(r, c_) };
                    let at = k.iadd(at, ko);
                    k.coop_load(ta, ab, at, false, kb)
                }).collect();
                let b = (0..tn).map(|j| {
                    let cbase = { let c_ = k.u(tn * 16); k.imul(slot, c_) };
                    let c = { let c_ = k.u(j * 16); k.iadd(cbase, c_) };
                    if bcol {
                        let at = { let c_ = k.u(kb); k.imul(c, c_) };
                        let at = k.iadd(at, ko);
                        k.coop_load(tb, bb, at, true, kb)
                    } else {
                        let at = { let c_ = k.u(256); k.imul(ko, c_) };
                        let at = k.iadd(at, c);
                        k.coop_load(tb, bb, at, false, 256)
                    }
                }).collect();
                (a, b)
            }
        };
        for i in 0..tm as usize {
            for j in 0..tn as usize {
                let v = vars[i * tn as usize + j];
                let c = k.get(v);
                let c = k.coop_muladd(tc, a[i], b[j], c);
                k.set(v, c);
            }
        }
    });
    let sgsc = k.u(sgs);
    let gs = k.imul(g, sgsc);
    let gs = k.iadd(gs, sgid);
    for (i, &v) in vars.iter().enumerate() {
        let per = k.u(tm * tn * rt * 16);
        let base = k.imul(gs, per);
        let off = k.u(i as u32 * rt * 16);
        let base = k.iadd(base, off);
        let c = k.get(v);
        k.coop_store(out, base, c, 16);
    }
    let name = format!("ladder_s{src}{}_sg{sg}x{sgs}_{tm}x{tn}", if bcol { "c" } else { "r" });
    crate::vk::types::Emitted { name, words: k.finish(), bindings: 4, subgroup: sg, texel: 0 }
}

/// `--ladder`: [`ladder_kernel`] over sources and accumulator tiles, TFLOPS of the dpas work.
pub fn bench_ladder(gpu: &Gpu) -> Result<()> {
    let sg = gpu.subgroup;
    let rt = gpu.int8_tile.map_or(16, |t| t.0);
    let mut arena = Arena::new(gpu)?;
    println!("# ladder on {} · sg {sg} · A {rt}x16 B 16x16 f16", gpu.summary());
    let ab = arena.alloc(gpu, 1024 * 1024 * 2, Place::Device)?;
    let bb = arena.alloc(gpu, 1024 * 1024 * 2, Place::Device)?;
    for (src, bcol) in [(0u32, true), (1, true), (2, true), (2, false)] {
        for (tm, tn) in [(1u32, 1u32), (1, 2), (2, 2), (1, 4), (2, 4), (4, 2), (1, 8)] {
            for sgs in [2u32, 4, 8, 16] {
                let e = ladder_kernel(sg, sgs, rt, tm, tn, src, bcol);
                let p = match Pipeline::new(gpu, &e) {
                    Ok(p) => p,
                    Err(err) => {
                        println!("L,{},build error {err}", e.name);
                        continue;
                    }
                };
                let groups = 1024u32;
                let iters = 1024u32;
                let st = arena.alloc_with(gpu, as_bytes(&[iters]), Place::Device)?;
                let out = arena.alloc(gpu, groups as u64 * (sgs * tm * tn * rt * 16 * 4) as u64, Place::Device)?;
                let mut t_best = f64::MAX;
                for _ in 0..3 {
                    let t = timed(gpu, 2, &|cb| p.dispatch(gpu, cb, &[Range::whole(st), Range::whole(out), Range::whole(ab), Range::whole(bb)], groups))?;
                    t_best = t_best.min(t / 2.0);
                }
                let ops = groups as f64 * sgs as f64 * (tm * tn) as f64 * iters as f64 * 2.0 * rt as f64 * 16.0 * 16.0;
                println!("L,{},{:.4} ms,{:.1} TFLOPS", e.name, t_best * 1e3, ops / t_best / 1e12);
                p.destroy(gpu);
            }
        }
    }
    Ok(())
}

/// A plain f16 GEMM for the ladder (`--gemm16`, 2026-12-10): `y[m][n] = Σ_k x[m][k] · w[n][k]` (f32 out), both operands f16 rows of
/// `kd` (W as the engine keeps its rows: B column-major, no transposition). A workgroup of `sgm × sgn` subgroups computes a block of
/// `sgm · tm · rt` rows by `sgn · tn · 16` columns, each subgroup `tm × tn` accumulators; per step of `bk` the block's rows of x and
/// w are copied into workgroup memory by 16-byte vectors (rows padded by one vector), one barrier after (`db`: two buffers, the next
/// step's loads issued before the products and stored after them, one barrier a step), B fragments loaded as they are used; the
/// accumulators stored straight into y. Groups `(m / bm) · (n / bn)`, the row blocks the fastest (a W block read by consecutive
/// groups).
#[allow(clippy::too_many_arguments)]
fn gemm16_kernel(sg: u32, rt: u32, sgm: u32, sgn: u32, tm: u32, tn: u32, bk: u32, db: bool, m: u32, n: u32, kd: u32) -> crate::vk::types::Emitted {
    use crate::spv::CoopElem;
    let wg = sg * sgm * sgn;
    let (bm, bn) = (sgm * tm * rt, sgn * tn * 16);
    let cpr = bk / 8;
    // `HERBERT_G16_PAD=0`: rows of workgroup memory without the padding vector.
    let rs = cpr + if std::env::var("HERBERT_G16_PAD").as_deref() == Ok("0") { 0 } else { 1 };
    let tile = (bm + bn) * rs;
    assert!(m % bm == 0 && n % bn == 0 && kd % bk == 0 && bk % 16 == 0);
    let mut k = Kernel::new(wg, sg);
    let x = k.buffer(0, Elem::UVec4);
    let w = k.buffer(1, Elem::UVec4);
    let y = k.buffer(2, Elem::F32);
    // `HERBERT_G16_BDIR=1`: B (w) not staged, its fragments loaded from the buffer as they are used (binding 3, w as halves).
    let bdir = std::env::var("HERBERT_G16_BDIR").as_deref() == Ok("1");
    let w16 = k.buffer(3, Elem::U16);
    // `HERBERT_G16_DYNK=1`: the bound of the K loop read from binding 4 (Fable, revue 4: with a constant bound NIR rotates the loop and
    // each accumulator lives twice); `HERBERT_G16_ROT=1`: the single-buffer body as barrier, loads, stores, barrier, products (nothing
    // between the last product and the back edge).
    let dynk = std::env::var("HERBERT_G16_DYNK").as_deref() == Ok("1");
    let rot = std::env::var("HERBERT_G16_ROT").as_deref() == Ok("1");
    // `HERBERT_G16_SLMBAR=1`: the staging's barriers for workgroup memory only (B4).
    let slmbar = std::env::var("HERBERT_G16_SLMBAR").as_deref() == Ok("1");
    let kst = k.buffer(4, Elem::U32);
    // `HERBERT_G16_NB4=1` (with db and rot): four buffers, a step's vectors stored two steps before its products, a barrier every
    // second step (before the products of step s: its stores at s − 2, a barrier at s − 1 or s; before the stores of s into the
    // buffer of s + 2: its last products at s − 2, the same barrier).
    let nb4 = std::env::var("HERBERT_G16_NB4").as_deref() == Ok("1");
    let sh = k.shared_vec4(if db && nb4 { 4 * tile } else if db { 2 * tile } else { tile });
    let ta = k.coopmat_type_scoped(CoopElem::F16, rt, 16, 0, false);
    let tb = k.coopmat_type_scoped(CoopElem::F16, 16, 16, 1, false);
    // `HERBERT_G16_ACC16=1`: f16 accumulators (Mesa's 8 × 16 × 16 f16 → f16 on Xe2: 4 registers each instead of 8), widened to
    // f32 for the store.
    let acc16 = std::env::var("HERBERT_G16_ACC16").as_deref() == Ok("1");
    let tc32 = k.coopmat_type_scoped(CoopElem::F32, rt, 16, 2, false);
    let tc = if acc16 { k.coopmat_type_scoped(CoopElem::F16, rt, 16, 2, false) } else { tc32 };
    let z = k.coopmat_fill(tc, if acc16 { CoopElem::F16 } else { CoopElem::F32 }, 0.0);
    let acc: Vec<_> = (0..tm * tn).map(|_| k.var_of(tc, z)).collect();
    // `HERBERT_G16_FLUSH=kc` (with acc16): the f16 accumulators summed into f32 ones every `kc` of K, then zeroed (f16 sums of at
    // most `kc` products; the f32 ones touched once a flush).
    let flush: u32 = if acc16 { std::env::var("HERBERT_G16_FLUSH").ok().and_then(|v| v.parse().ok()).unwrap_or(0) } else { 0 };
    assert!(flush == 0 || flush % bk == 0);
    let z32 = k.coopmat_fill(tc32, CoopElem::F32, 0.0);
    let acc32: Vec<_> = if flush > 0 { (0..tm * tn).map(|_| k.var_of(tc32, z32)).collect() } else { Vec::new() };
    let gid = k.flat_group();
    // `HERBERT_G16_GM=g` (B8): super-tiles of `g` row blocks, every column block in turn, the row blocks of a super-tile the
    // fastest (a W block used `g` times in a row, x of the super-tile kept in the cache); else the row blocks the fastest.
    let gm: u32 = std::env::var("HERBERT_G16_GM").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let (mb, nb) = if gm > 1 && (m / bm) % gm == 0 {
        let per = k.u(gm * (n / bn));
        let sup = k.udiv(gid, per);
        let rem = k.umod(gid, per);
        let gmc = k.u(gm);
        let mi = k.umod(rem, gmc);
        let nb = k.udiv(rem, gmc);
        let mb = k.imul(sup, gmc);
        (k.iadd(mb, mi), nb)
    } else {
        let mbc = k.u(m / bm);
        (k.umod(gid, mbc), k.udiv(gid, mbc))
    };
    let m0 = { let c = k.u(bm); k.imul(mb, c) };
    let n0 = { let c = k.u(bn); k.imul(nb, c) };
    let t = k.local_id();
    let sgid = k.subgroup_id();
    let sgmc = k.u(sgm);
    let sm = k.umod(sgid, sgmc);
    let sn = k.udiv(sgid, sgmc);
    // `HERBERT_G16_ABL` (timing only, wrong sums): 1 no global loads (a constant stored), 2 no barriers, 3 no stores to SLM.
    let abl: u32 = std::env::var("HERBERT_G16_ABL").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    // `HERBERT_G16_ABLM` (timing only, a mask, combinable): 1 no global loads, 2 no barriers, 4 no stores to SLM, 8 no fragment
    // loads from SLM (A and B built from the step's k and the lane: the products still depend on the loop); `HERBERT_G16_ABL`
    // 1, 2, 3 are the masks 1, 2, 4.
    let ablm: u32 = std::env::var("HERBERT_G16_ABLM").ok().and_then(|v| v.parse().ok()).unwrap_or(match abl { 1 => 1, 2 => 2, 3 => 4, _ => 0 });
    let (no_gl, no_bar, no_sst, no_sld) = (ablm & 1 != 0, ablm & 2 != 0, ablm & 4 != 0, ablm & 8 != 0);
    // `HERBERT_G16_WTILE=1`: W given tiled (`[n / bn][k / bk][bn][bk]`): a step's block of W is contiguous.
    let wtile = std::env::var("HERBERT_G16_WTILE").as_deref() == Ok("1");
    // `HERBERT_G16_XTILE=1`: x given tiled the same way (`[m / bm][k / bk][bm][bk]`).
    let xtile = std::env::var("HERBERT_G16_XTILE").as_deref() == Ok("1");
    // `HERBERT_G16_ASW=1` (B6): A kept in workgroup memory in the order of ANV's A registers (8 × 16 f16 at 16 lanes: lane
    // `l`'s four words are rows `l / 8 + 2i`, word column `l % 8`), a fragment of 8 rows and 16 of K as 16 consecutive vec4: a
    // lane reads its fragment in one vec4 instead of four scattered words; the staging stores A word by word.
    let asw = std::env::var("HERBERT_G16_ASW").as_deref() == Ok("1");
    assert!(!asw || (rt == 8 && sg == 16));
    // `HERBERT_G16_XASW=1` (with asw, bk 16): x given already in that order (`[m / bm][k / 16][bm / 8][16 lanes]` vectors, the
    // host lays it out): a lane loads the vector it stores, one `uvec4` store instead of four words.
    let xasw = asw && bk == 16 && std::env::var("HERBERT_G16_XASW").as_deref() == Ok("1");
    let lane = k.lane();
    let kv = k.u(kd / 8);
    let cprc = k.u(cpr);
    let rsc = k.u(rs);
    // Vectors a lane for each operand (the last lanes clamp to the block's last vector: the same value loaded and stored twice).
    let (na, nbv) = ((bm * cpr).div_ceil(wg), (bn * cpr).div_ceil(wg));
    // The block's vectors of the step at `k0`: (SLM index within a buffer, value).
    let load = |k: &mut Kernel, k0: rspirv::spirv::Word| -> Vec<(rspirv::spirv::Word, rspirv::spirv::Word)> {
        let mut v = Vec::new();
        let k8 = { let e = k.u(8); k.udiv(k0, e) };
        for (part, cnt, rows0, base_row, total) in [(0u32, na, m0, 0u32, bm * cpr), (1, if bdir { 0 } else { nbv }, n0, bm, bn * cpr)] {
            let tiled = (part == 1 && wtile) || (part == 0 && (xtile || xasw));
            for i in 0..cnt {
                let ic = k.u(i * wg);
                let idx = k.iadd(t, ic);
                let idx = if (i + 1) * wg > total {
                    let last = k.u(total - 1);
                    let lt = k.ult(idx, last);
                    k.select_u(lt, idx, last)
                } else {
                    idx
                };
                let r = k.udiv(idx, cprc);
                let c = k.umod(idx, cprc);
                let g = if tiled {
                    // W tiled: block of columns `nb`, step `k0 / bk`: its `bn` rows of `bk` halves contiguous.
                    let steps = k.u(kd / bk);
                    let st = { let b_ = k.u(bk); k.udiv(k0, b_) };
                    let blk = if part == 1 { nb } else { mb };
                    let t_ = k.imul(blk, steps);
                    let t_ = k.iadd(t_, st);
                    let per = k.u(if part == 1 { bn * cpr } else { bm * cpr });
                    let t_ = k.imul(t_, per);
                    k.iadd(t_, idx)
                } else {
                    let gr = k.iadd(rows0, r);
                    let g = k.imul(gr, kv);
                    let g = k.iadd(g, k8);
                    k.iadd(g, c)
                };
                let val = if no_gl {
                    let c = k.u(0x3c00_3c00);
                    let c = k.iadd(c, g);
                    k.uvec4([c; 4])
                } else {
                    k.ld(if part == 0 { x } else { w }, g)
                };
                if xasw && part == 0 {
                    // The vector of slot `idx` (fragment idx / 16, lane idx % 16), kept as `idx · 4`.
                    let four = k.u(4);
                    v.push((k.imul(idx, four), val));
                    continue;
                }
                if asw && part == 0 {
                    // Words of row `r`, vec `c`: fragment `r / 8`, sub-step `c / 2`, lanes `(r % 2) 8 + (c % 2) 4 + e`,
                    // component `(r % 8) / 2`; kept as `vec4 index · 4 + component` of the first word.
                    let three = k.u(3);
                    let one = k.u(1);
                    let f = k.shr(r, three);
                    let ks = k.shr(c, one);
                    let f = { let s = k.u(bk / 16); k.imul(f, s) };
                    let f = k.iadd(f, ks);
                    let s16 = k.u(16);
                    let base = k.imul(f, s16);
                    let rl = k.and(r, one);
                    let e8 = k.u(8);
                    let rl = k.imul(rl, e8);
                    let base = k.iadd(base, rl);
                    let cl = k.and(c, one);
                    let e4 = k.u(4);
                    let cl = k.imul(cl, e4);
                    let base = k.iadd(base, cl);
                    let base = k.imul(base, e4);
                    let seven = k.u(7);
                    let i = k.and(r, seven);
                    let i = k.shr(i, one);
                    v.push((k.iadd(base, i), val));
                    continue;
                }
                let sr = { let b = k.u(base_row); k.iadd(r, b) };
                let sa = k.imul(sr, rsc);
                let sa = k.iadd(sa, c);
                v.push((sa, val));
            }
        }
        v
    };
    let store = |k: &mut Kernel, v: &[(rspirv::spirv::Word, rspirv::spirv::Word)], buf: rspirv::spirv::Word| {
        if no_sst {
            // The loads kept alive by one component folded into an unused SLM word.
            let mut acc_w = k.u(0);
            for &(_, val) in v {
                let c = k.comp(val, 0);
                acc_w = k.iadd(acc_w, c);
            }
            // A test the compiler cannot fold (Fable, revue 4: `x < 0` unsigned folded away the loads too).
            let tz = k.u(0x7fff_1234);
            let lt = k.ieq(acc_w, tz);
            k.if_(lt, |k| {
                let z = k.u(0);
                let v4 = k.uvec4([z; 4]);
                k.sst(sh, z, v4);
            });
            return;
        }
        for (n_, &(sa, val)) in v.iter().enumerate() {
            if xasw && (n_ as u32) < na {
                let two = k.u(2);
                let q = k.shr(sa, two);
                let q = k.iadd(q, buf);
                k.sst(sh, q, val);
                continue;
            }
            if asw && (n_ as u32) < na {
                let two = k.u(2);
                let three = k.u(3);
                let q = k.shr(sa, two);
                let q = k.iadd(q, buf);
                let ci = k.and(sa, three);
                for e in 0..4u32 {
                    let w_ = k.comp(val, e);
                    let ec = k.u(e);
                    let qi = k.iadd(q, ec);
                    k.sst_comp(sh, qi, ci, w_);
                }
                continue;
            }
            let a = k.iadd(sa, buf);
            k.sst(sh, a, val);
        }
    };
    // `HERBERT_G16_KLOOP=1`: the sub-steps of 16 a loop of their own (not unrolled: one sub-step's fragments live at a time).
    let kloop = std::env::var("HERBERT_G16_KLOOP").as_deref() == Ok("1");
    // `HERBERT_G16_FENCE=kind` (measurement, scheduling): a barrier that should cost no instruction but that the compiler does not
    // move instructions across, at the places of `HERBERT_G16_FPOS` (mask: 1 between the step's global loads and its products,
    // 2 between the A fragments' loads and the products, 4 between the stores to SLM and the global loads, 8 between the products
    // of two columns of B).
    // kind 1 OpMemoryBarrier(Subgroup, AcquireRelease | SubgroupMemory); 2 OpControlBarrier(Subgroup, Subgroup, None);
    // 3 OpMemoryBarrier(Invocation, AcquireRelease | WorkgroupMemory); 4 OpMemoryBarrier(Subgroup, AcquireRelease | WorkgroupMemory);
    // 5 OpMemoryBarrier(Subgroup, AcquireRelease | ImageMemory).
    let fence_kind: u32 = std::env::var("HERBERT_G16_FENCE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let fpos: u32 = std::env::var("HERBERT_G16_FPOS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let fence = move |k: &mut Kernel, at: u32| {
        if fence_kind == 0 || fpos & at == 0 {
            return;
        }
        match fence_kind {
            1 => k.memory_barrier_raw(3, 0x8 | 0x80),
            2 => k.control_barrier_raw(3, 3, 0),
            3 => k.memory_barrier_raw(4, 0x8 | 0x100),
            4 => k.memory_barrier_raw(3, 0x8 | 0x100),
            _ => k.memory_barrier_raw(3, 0x8 | 0x800),
        }
    };
    let compute_sub = |k: &mut Kernel, buf: rspirv::spirv::Word, k0_cur: rspirv::spirv::Word, ks: u32, ksd: Option<rspirv::spirv::Word>| {
        {
            let a: Vec<_> = (0..tm)
                .map(|i| {
                    if no_sld {
                        let ws: Vec<_> = (0..4u32).map(|e| { let c = k.u(0x3c00_3c00 + 16 * i + e); let c = k.iadd(c, lane); k.iadd(c, k0_cur) }).collect();
                        return k.coop_from_words(ta, &ws);
                    }
                    if asw {
                        // Fragment `sm tm + i`, sub-step `ks`: 16 vec4 from `((f · bk / 16) + ks) · 16`, this lane's at `+ lane`.
                        let f = { let c = k.u(tm); k.imul(sm, c) };
                        let f = { let c = k.u(i); k.iadd(f, c) };
                        let f = { let c = k.u(bk / 16); k.imul(f, c) };
                        let f = match ksd { Some(d) => k.iadd(f, d), None => { let c = k.u(ks); k.iadd(f, c) } };
                        let s16 = k.u(16);
                        let at = k.imul(f, s16);
                        let at = k.iadd(at, lane);
                        let at = k.iadd(at, buf);
                        let q = k.sld(sh, at);
                        let ws: Vec<_> = (0..4).map(|e| k.comp(q, e)).collect();
                        return k.coop_from_words(ta, &ws);
                    }
                    let r = { let c = k.u(tm * rt); k.imul(sm, c) };
                    let r = { let c = k.u(i * rt); k.iadd(r, c) };
                    let at = k.imul(r, rsc);
                    let at = { let c = match ksd { Some(d) => { let two = k.u(2); k.imul(d, two) } None => k.u(ks * 2) }; k.iadd(at, c) };
                    let at = k.iadd(at, buf);
                    k.coop_load_shared(ta, sh, at, false, rs)
                })
                .collect();
            fence(k, 2);
            for j in 0..tn {
                let b = if no_sld {
                    let ws: Vec<_> = (0..8u32).map(|e| { let c = k.u(0x3c00_3c00 + 16 * j + e); let c = k.iadd(c, lane); k.iadd(c, k0_cur) }).collect();
                    k.coop_from_words(tb, &ws)
                } else if bdir {
                    let r = { let c = k.u(tn * 16); k.imul(sn, c) };
                    let r = { let c = k.u(j * 16); k.iadd(r, c) };
                    let r = k.iadd(r, n0);
                    let kdc_ = k.u(kd);
                    let at = k.imul(r, kdc_);
                    let at = k.iadd(at, k0_cur);
                    let at = { let c = match ksd { Some(d) => { let s16 = k.u(16); k.imul(d, s16) } None => k.u(ks * 16) }; k.iadd(at, c) };
                    k.coop_load(tb, w16, at, true, kd)
                } else {
                    let r = { let c = k.u(tn * 16); k.imul(sn, c) };
                    let r = { let c = k.u(bm + j * 16); k.iadd(r, c) };
                    let at = k.imul(r, rsc);
                    let at = { let c = match ksd { Some(d) => { let two = k.u(2); k.imul(d, two) } None => k.u(ks * 2) }; k.iadd(at, c) };
                    let at = k.iadd(at, buf);
                    k.coop_load_shared(tb, sh, at, true, rs)
                };
                for i in 0..tm {
                    let v = acc[(i * tn + j) as usize];
                    let c = k.get(v);
                    let c = k.coop_muladd(tc, a[i as usize], b, c);
                    k.set(v, c);
                }
                if j + 1 < tn {
                    fence(k, 8);
                }
            }
        }
    };
    let compute = |k: &mut Kernel, buf: rspirv::spirv::Word, k0_cur: rspirv::spirv::Word| {
        if kloop {
            let z0 = k.u(0);
            let nks = k.u(bk / 16);
            let one = k.u(1);
            k.for_(z0, nks, one, |k, d| compute_sub(k, buf, k0_cur, 0, Some(d)));
        } else {
            for ks in 0..bk / 16 {
                compute_sub(k, buf, k0_cur, ks, None);
            }
        }
    };

    let zero = k.u(0);
    let kdc = if dynk { k.ld(kst, zero) } else { k.u(kd) };
    let bkc = k.u(bk);
    let do_flush = |k: &mut Kernel, k0: rspirv::spirv::Word| {
        if flush == 0 {
            return;
        }
        let e = k.iadd(k0, bkc);
        let fc = k.u(flush);
        let r = k.umod(e, fc);
        let at = k.ieq(r, zero);
        let lastk = k.ieq(e, kdc);
        let at = k.lor(at, lastk);
        k.if_(at, |k| {
            for (i, &v) in acc.iter().enumerate() {
                let c = k.get(v);
                let c = k.coop_convert(tc32, c);
                let o = k.get(acc32[i]);
                let o = k.coop_add(tc32, o, c);
                k.set(acc32[i], o);
                k.set(v, z);
            }
        });
    };
    if db && rot {
        // Rotated two-buffer staging, one barrier a step: barrier; the next step's vectors (loaded a step ahead) stored into the
        // other buffer; the step after that loaded; this step's products (nothing between them and the back edge).
        // `HERBERT_G16_AHEAD=d` (1 or 2): the global loads issued `d` steps ahead of their store (a queue of `d` register sets).
        let depth: u32 = std::env::var("HERBERT_G16_AHEAD").ok().and_then(|v| v.parse().ok()).unwrap_or(1).clamp(1, 2);
        let first = load(&mut k, zero);
        store(&mut k, &first, zero);
        // With nb4 the second step is stored too, the queue starts at the third.
        let lead = if nb4 { 2 } else { 1 };
        if nb4 {
            let k1 = k.u(bk.min(kd - bk));
            let second = load(&mut k, k1);
            let b1 = k.u(tile);
            store(&mut k, &second, b1);
        }
        let mut queue: Vec<Vec<_>> = Vec::new();
        let mut addrs = Vec::new();
        for d_ in 1..=depth {
            let ahead_k = k.u(((d_ + lead - 1) * bk).min(kd - bk));
            let ahead = load(&mut k, ahead_k);
            addrs = ahead.iter().map(|&(a, _)| a).collect();
            queue.push(ahead.iter().map(|&(_, v)| k.var_uvec4(v)).collect());
        }
        // `HERBERT_G16_UNR=2`: two steps a loop iteration (buffers 0 then 1, constant): the accumulators' copies at the back edge
        // (ANV does not coalesce a DPAS's WE_all result into a non-WE_all phi copy: 8 movs a product) once every two products.
        let unr = std::env::var("HERBERT_G16_UNR").as_deref() == Ok("2");
        assert!(!unr || (kd / bk) % 2 == 0);
        assert!(!unr || !nb4);
        let body = |k: &mut Kernel, k0: rspirv::spirv::Word, fixed: Option<u32>| {
            let one = k.u(1);
            let (buf, nbuf) = if nb4 {
                let s_ = k.udiv(k0, bkc);
                let par = k.and(s_, one);
                let even = k.ieq(par, zero);
                if !no_bar { k.if_(even, |k| if slmbar { k.barrier_slm() } else { k.barrier() }); }
                let three = k.u(3);
                let tc_ = k.u(tile);
                let cur = k.and(s_, three);
                let two = k.u(2);
                let nx = k.iadd(s_, two);
                let nx = k.and(nx, three);
                (k.imul(cur, tc_), k.imul(nx, tc_))
            } else {
                if !no_bar { if slmbar { k.barrier_slm() } else { k.barrier() } }
                let cur = match fixed { Some(c) => k.u(c), None => { let s = k.udiv(k0, bkc); k.and(s, one) } };
                let tc_ = k.u(tile);
                let buf = k.imul(cur, tc_);
                let nxt = k.isub(one, cur);
                (buf, k.imul(nxt, tc_))
            };
            let held: Vec<_> = queue[0].iter().zip(&addrs).map(|(&v, &a)| (a, k.get(v))).collect();
            store(k, &held, nbuf);
            fence(k, 4);
            for l in 1..depth as usize {
                for i in 0..queue[l].len() {
                    let v = k.get(queue[l][i]);
                    k.set(queue[l - 1][i], v);
                }
            }
            let far = k.u((depth + lead) * bk);
            let k2 = k.iadd(k0, far);
            let last = k.u(kd - bk);
            let lt = k.ult(k2, kdc);
            let k2 = k.select_u(lt, k2, last);
            let v = load(k, k2);
            for (i, &(_, val)) in v.iter().enumerate() {
                k.set(queue[depth as usize - 1][i], val);
            }
            fence(k, 1);
            compute(k, buf, k0);
            do_flush(k, k0);
        };
        if unr {
            let bk2 = k.u(2 * bk);
            k.for_(zero, kdc, bk2, |k, k0| {
                body(k, k0, Some(0));
                let k1 = k.iadd(k0, bkc);
                body(k, k1, Some(1));
            });
        } else {
            k.for_(zero, kdc, bkc, |k, k0| body(k, k0, None));
        }
    } else if db {
        let first = load(&mut k, zero);
        store(&mut k, &first, zero);
        if !no_bar { if slmbar { k.barrier_slm() } else { k.barrier() } }
        k.for_(zero, kdc, bkc, |k, k0| {
            let s = k.udiv(k0, bkc);
            let one = k.u(1);
            let cur = k.and(s, one);
            let tc_ = k.u(tile);
            let buf = k.imul(cur, tc_);
            let nxt = k.isub(one, cur);
            let nbuf = k.imul(nxt, tc_);
            // The next step's vectors (the last step loads its own again: in bounds, stored into the idle buffer).
            let k1 = k.iadd(k0, bkc);
            let last = { let c = k.u(kd - bk); c };
            let lt = k.ult(k1, kdc);
            let k1 = k.select_u(lt, k1, last);
            let v = load(k, k1);
            compute(k, buf, k0);
            do_flush(k, k0);
            store(k, &v, nbuf);
            if !no_bar { if slmbar { k.barrier_slm() } else { k.barrier() } }
        });
    } else if rot {
        k.for_(zero, kdc, bkc, |k, k0| {
            if !no_bar { if slmbar { k.barrier_slm() } else { k.barrier() } }
            let v = load(k, k0);
            store(k, &v, zero);
            if !no_bar { if slmbar { k.barrier_slm() } else { k.barrier() } }
            compute(k, zero, k0);
            do_flush(k, k0);
        });
    } else {
        k.for_(zero, kdc, bkc, |k, k0| {
            let v = load(k, k0);
            store(k, &v, zero);
            if !no_bar { if slmbar { k.barrier_slm() } else { k.barrier() } }
            compute(k, zero, k0);
            do_flush(k, k0);
            if !no_bar { if slmbar { k.barrier_slm() } else { k.barrier() } }
        });
    }
    let nc = k.u(n);
    // `HERBERT_G16_OUT16=1` (timing and compiler statistics only, with `HERBERT_G16_WTILE=1`): the engine's epilogue, each accumulator
    // converted to f16 and stored into binding 3 (the untiled W, unused then); y left at zero, the check fails.
    let out16 = std::env::var("HERBERT_G16_OUT16").as_deref() == Ok("1");
    assert!(!out16 || (wtile && !bdir && flush == 0));
    let tc16 = k.coopmat_type_scoped(CoopElem::F16, rt, 16, 2, false);
    for i in 0..tm {
        for j in 0..tn {
            let r = { let c = k.u(tm * rt); k.imul(sm, c) };
            let r = { let c = k.u(i * rt); k.iadd(r, c) };
            let r = k.iadd(r, m0);
            let col = { let c = k.u(tn * 16); k.imul(sn, c) };
            let col = { let c = k.u(j * 16); k.iadd(col, c) };
            let col = k.iadd(col, n0);
            let at = k.imul(r, nc);
            let at = k.iadd(at, col);
            let c = if flush > 0 { k.get(acc32[(i * tn + j) as usize]) } else { k.get(acc[(i * tn + j) as usize]) };
            if out16 {
                // `HERBERT_G16_O16E=1`: the conversion element by element (8 an invocation at rt 8, 16 lanes).
                let elems = std::env::var("HERBERT_G16_O16E").as_deref() == Ok("1");
                let h = if acc16 { c } else if elems { k.coop_to_f16_elems(tc16, c, rt * 16 / sg) } else { k.coop_convert(tc16, c) };
                k.coop_store(w16, at, h, n);
                continue;
            }
            let c = if acc16 && flush == 0 { k.coop_convert(tc32, c) } else { c };
            k.coop_store(y, at, c, n);
        }
    }
    let name = format!("gemm16_{m}x{kd}x{n}_sg{sg}_{sgm}x{sgn}_{tm}x{tn}_k{bk}{}_r{rs}{}", if db { "_db" } else { "" }, if acc16 { if flush > 0 { format!("_a16f{flush}") } else { "_a16".into() } } else { String::new() }) + &if ablm > 0 { format!("_ablm{ablm}") } else { String::new() } + if bdir { "_bdir" } else { "" } + if dynk { "_dk" } else { "" } + if rot { "_rot" } else { "" } + if kloop { "_kl" } else { "" } + if slmbar { "_sb" } else { "" } + &if gm > 1 { format!("_gm{gm}") } else { String::new() } + if std::env::var("HERBERT_G16_AHEAD").as_deref() == Ok("2") { "_a2" } else { "" } + if wtile { "_wt" } else { "" } + if xtile { "_xt" } else { "" } + if asw { "_asw" } else { "" } + if std::env::var("HERBERT_G16_UNR").as_deref() == Ok("2") { "_u2" } else { "" } + if out16 { "_o16" } else { "" } + if nb4 { "_nb4" } else { "" } + if xasw { "_xasw" } else { "" } + if out16 && std::env::var("HERBERT_G16_O16E").as_deref() == Ok("1") { "_e" } else { "" } + &if fence_kind > 0 { format!("_f{fence_kind}p{fpos}") } else { String::new() };
    crate::vk::types::Emitted { name, words: k.finish(), bindings: 5, subgroup: sg, texel: 0 }
}

/// `--gemm16`: [`gemm16_kernel`] at the engine's largest shape (2 048 rows, 2 560 → 20 480; `HERBERT_G16_SHAPE=MxKxN`) over the
/// geometries of `HERBERT_G16` (`sgm,sgn,tm,tn,bk,db;…`), each checked against the exact sums (`x = a_m b_k`, `w = c_n d_k`) and
/// timed (best of 5 × 2), in TFLOPS of the products.
pub fn bench_gemm16(gpu: &Gpu) -> Result<()> {
    let sg = gpu.subgroup;
    let rt = gpu.int8_tile.map_or(16, |t| t.0);
    let (m, kd, n) = std::env::var("HERBERT_G16_SHAPE").ok().and_then(|s| {
        let v: Vec<u32> = s.split('x').filter_map(|t| t.parse().ok()).collect();
        (v.len() == 3).then(|| (v[0], v[1], v[2]))
    }).unwrap_or((2048, 2560, 20480));
    let cfgs: Vec<(u32, u32, u32, u32, u32, bool)> = std::env::var("HERBERT_G16").unwrap_or_else(|_| "2,2,2,2,32,0;2,2,2,2,32,1;4,2,2,2,32,1;2,4,2,2,32,1;4,4,2,2,32,1;4,2,4,2,32,1;2,4,2,4,32,1;4,4,4,2,32,1;4,4,2,4,32,1;4,2,4,2,64,1;8,4,2,2,32,1".into())
        .split(';').filter_map(|c| {
            let v: Vec<u32> = c.split(',').filter_map(|t| t.trim().parse().ok()).collect();
            (v.len() == 6).then(|| (v[0], v[1], v[2], v[3], v[4], v[5] != 0))
        }).collect();
    println!("# gemm16 on {} · sg {sg} · rt {rt} · {m}x{kd}x{n}", gpu.summary());
    let h = crate::core::half16::from_f32;
    let a = |i: u32| ((i % 4) + 1) as f32 / 4.0;
    let b = |i: u32| ((i % 5) + 1) as f32 / 8.0;
    let c = |i: u32| ((i % 7) + 1) as f32 / 8.0;
    let d = |i: u32| ((i % 3) + 1) as f32 / 4.0;
    let xs: Vec<u16> = (0..m * kd).map(|i| h(a(i / kd) * b(i % kd))).collect();
    let ws: Vec<u16> = (0..n * kd).map(|i| h(c(i / kd) * d(i % kd))).collect();
    let sbd: f64 = (0..kd).map(|i| (b(i) * d(i)) as f64).sum();
    let mut arena = Arena::new(gpu)?;
    let bx = arena.alloc_with(gpu, as_bytes(&xs), Place::Device)?;
    let bw = arena.alloc_with(gpu, as_bytes(&ws), Place::Device)?;
    let by = arena.alloc(gpu, m as u64 * n as u64 * 4, Place::Device)?;
    let bk_st = arena.alloc_with(gpu, as_bytes(&[kd]), Place::Device)?;
    for (sgm, sgn, tm, tn, bk, db) in cfgs {
        let (bm, bn) = (sgm * tm * rt, sgn * tn * 16);
        if m % bm != 0 || n % bn != 0 || sg * sgm * sgn > 1024 {
            println!("G,{sgm}x{sgn}_{tm}x{tn}_k{bk}{},skipped (geometry)", if db { "_db" } else { "" });
            continue;
        }
        let e = gemm16_kernel(sg, rt, sgm, sgn, tm, tn, bk, db, m, n, kd);
        let p = match Pipeline::new(gpu, &e) {
            Ok(p) => p,
            Err(err) => {
                println!("G,{},build error {err}", e.name);
                continue;
            }
        };
        let groups = (m / bm) * (n / bn);
        // W tiled for this block shape when asked (`HERBERT_G16_WTILE=1`).
        let bwt = if std::env::var("HERBERT_G16_WTILE").as_deref() == Ok("1") {
            let (nn_, kk_, bn_, bk_) = (n as usize, kd as usize, bn as usize, bk as usize);
            let mut t = vec![0u16; ws.len()];
            for nb_ in 0..nn_ / bn_ {
                for st in 0..kk_ / bk_ {
                    for r in 0..bn_ {
                        for c in 0..bk_ {
                            t[((nb_ * (kk_ / bk_) + st) * bn_ + r) * bk_ + c] = ws[(nb_ * bn_ + r) * kk_ + st * bk_ + c];
                        }
                    }
                }
            }
            Some(arena.alloc_with(gpu, as_bytes(&t), Place::Device)?)
        } else {
            None
        };
        let bwu = bwt.unwrap_or(bw);
        let bxt = if std::env::var("HERBERT_G16_XTILE").as_deref() == Ok("1") {
            let (mm_, kk_, bm_, bk_) = (m as usize, kd as usize, bm as usize, bk as usize);
            let mut t = vec![0u16; xs.len()];
            for mb_ in 0..mm_ / bm_ {
                for st in 0..kk_ / bk_ {
                    for r in 0..bm_ {
                        for c in 0..bk_ {
                            t[((mb_ * (kk_ / bk_) + st) * bm_ + r) * bk_ + c] = xs[(mb_ * bm_ + r) * kk_ + st * bk_ + c];
                        }
                    }
                }
            }
            Some(arena.alloc_with(gpu, as_bytes(&t), Place::Device)?)
        } else {
            None
        };
        // x in the A-register order of `HERBERT_G16_XASW=1` (bk 16): vector `((mb · k / 16 + st) · bm / 8 + f) · 16 + l`, its word i
        // row `8 f + 2 i + l / 8` of the block, halves `st · 16 + 2 (l % 8)` and the next.
        let bxa = if std::env::var("HERBERT_G16_XASW").as_deref() == Ok("1") && std::env::var("HERBERT_G16_ASW").as_deref() == Ok("1") && bk == 16 {
            let (kk_, bm_) = (kd as usize, bm as usize);
            let mut t = vec![0u16; xs.len()];
            let mut o = 0usize;
            for mb_ in 0..m as usize / bm_ {
                for st in 0..kk_ / 16 {
                    for f in 0..bm_ / 8 {
                        for l in 0..16usize {
                            for i in 0..4usize {
                                let row = mb_ * bm_ + 8 * f + 2 * i + l / 8;
                                let col = st * 16 + 2 * (l % 8);
                                t[o] = xs[row * kk_ + col];
                                t[o + 1] = xs[row * kk_ + col + 1];
                                o += 2;
                            }
                        }
                    }
                }
            }
            Some(arena.alloc_with(gpu, as_bytes(&t), Place::Device)?)
        } else {
            None
        };
        let bxu = bxa.or(bxt).unwrap_or(bx);
        let ranges = [Range::whole(bxu), Range::whole(bwu), Range::whole(by), Range::whole(bw), Range::whole(bk_st)];
        arena.zero(gpu, by)?;
        gpu.run_once(|cb| p.dispatch(gpu, cb, &ranges, groups))?;
        let mut worst = 0f64;
        for (r, col) in [(0u32, 0u32), (1, 1), (m - 1, n - 1), (m / 2 + 3, n / 3 + 5), (rt + 1, 17), (m - rt, 16 * 7 + 3)] {
            let off = (r as u64 * n as u64 + col as u64) * 4;
            let v = arena.download(gpu, by, off, 4)?;
            let got = f32::from_le_bytes([v[0], v[1], v[2], v[3]]) as f64;
            let exact = a(r) as f64 * c(col) as f64 * sbd;
            worst = worst.max((got - exact).abs() / exact);
        }
        let mut t_best = f64::MAX;
        for _ in 0..5 {
            t_best = t_best.min(timed(gpu, 2, &|cb| p.dispatch(gpu, cb, &ranges, groups))? / 2.0);
        }
        let ops = 2.0 * m as f64 * n as f64 * kd as f64;
        println!("G,{},{:.3} ms,{:.1} TFLOPS,rel err {worst:.1e}", e.name, t_best * 1e3, ops / t_best / 1e12);
        p.destroy(gpu);
    }
    Ok(())
}

/// BC4 (SNORM) of 4 × 4 normalized values (`v[row][col]` in [−1, 1]): the 8-byte block and the decoded values. Endpoints from
/// the min and max, then a small search (each endpoint moved by up to ±3 / 127) for the least squared error, indices the nearest
/// of the 8 levels (red0 > red1: red0, red1 and six interpolated).
fn bc4_encode(v: &[[f32; 4]; 4]) -> ([u8; 8], [[f32; 4]; 4]) {
    let flat: Vec<f32> = v.iter().flat_map(|r| r.iter().copied()).collect();
    let (mn, mx) = flat.iter().fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
    let q = |x: f32| (x * 127.0).round().clamp(-127.0, 127.0) as i32;
    let pal = |r0: i32, r1: i32| -> [f32; 8] {
        let (a, b) = (r0 as f32 / 127.0, r1 as f32 / 127.0);
        let mut p = [a, b, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        for i in 2..8 {
            p[i] = ((8 - i) as f32 * a + (i - 1) as f32 * b) / 7.0;
        }
        p
    };
    let fit = |r0: i32, r1: i32| -> (f32, [u8; 16]) {
        let p = pal(r0, r1);
        let mut idx = [0u8; 16];
        let mut e = 0.0;
        for (t, &x) in flat.iter().enumerate() {
            let (bi, bd) = p.iter().enumerate().map(|(i, &y)| (i, (x - y) * (x - y))).fold((0, f32::MAX), |acc, c| if c.1 < acc.1 { c } else { acc });
            idx[t] = bi as u8;
            e += bd;
        }
        (e, idx)
    };
    let (mut r0, mut r1) = (q(mx), q(mn));
    if r0 <= r1 {
        if r0 < 127 { r0 = r1 + 1 } else { r1 = r0 - 1 }
    }
    let mut best = (fit(r0, r1), r0, r1);
    for d0 in -3..=3 {
        for d1 in -3..=3 {
            let (a, b) = ((r0 + d0).clamp(-127, 127), (r1 + d1).clamp(-127, 127));
            if a <= b {
                continue;
            }
            let f = fit(a, b);
            if f.0 < best.0 .0 {
                best = (f, a, b);
            }
        }
    }
    let ((_, idx), a, b) = best;
    let mut out = [0u8; 8];
    out[0] = a as i8 as u8;
    out[1] = b as i8 as u8;
    let mut bits: u64 = 0;
    for (t, &i) in idx.iter().enumerate() {
        bits |= (i as u64) << (3 * t);
    }
    for i in 0..6 {
        out[2 + i] = (bits >> (8 * i)) as u8;
    }
    let p = pal(a, b);
    let mut dec = [[0f32; 4]; 4];
    for (t, &i) in idx.iter().enumerate() {
        dec[t / 4][t % 4] = p[i as usize];
    }
    (out, dec)
}

/// A compute pipeline over push descriptors of the given types (binding i of type `types[i]`), for `--bc4`.
fn bc4_pipeline(gpu: &Gpu, e: &crate::vk::types::Emitted, types: &[vk::DescriptorType]) -> Result<(vk::Pipeline, vk::PipelineLayout, vk::DescriptorSetLayout)> {
    let d = &gpu.device;
    let binds: Vec<vk::DescriptorSetLayoutBinding> = types.iter().enumerate().map(|(i, &t)| vk::DescriptorSetLayoutBinding::default().binding(i as u32).descriptor_type(t).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)).collect();
    let set_layout = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR).bindings(&binds), None) }.map_err(vk_err("create_descriptor_set_layout"))?;
    let sets = [set_layout];
    let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets), None) }.map_err(vk_err("create_pipeline_layout"))?;
    let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&e.words), None) }.map_err(vk_err("create_shader_module"))?;
    let mut required = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(e.subgroup);
    let mut stage = vk::PipelineShaderStageCreateInfo::default().flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS).stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
    if gpu.require_subgroup {
        stage = stage.push_next(&mut required);
    }
    let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
    let created = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &info, None) };
    unsafe { d.destroy_shader_module(module, None) };
    let p = created.map_err(|(_, e)| HerbertError::Backend(format!("create_compute_pipelines bc4: {e:?}")))?[0];
    Ok((p, layout, set_layout))
}

/// The matvec kernels of `--bc4`, `y[n] = Σ_k w[n][k] · x[k]` (x and y f32), a workgroup of 16 subgroups of `sg`, four rows a
/// subgroup, its lanes over K, a subgroup sum per row: `mode` 0 Q4_0 from buffers (binding 0 the blocks as `uvec4`, `[n][k / 32]`,
/// binding 3 their f16 scales; a lane a block of 32), 1 BC4 by `OpImageFetch` (binding 0 the image, (k, n) a texel; binding 3 the
/// rows' scales, f32), 2 BC4 by `OpImageGather` (2 × 2 texels a read). Bindings 1 x, 2 y.
fn bc4_matvec(sg: u32, mode: u32, kd: u32, n: u32) -> crate::vk::types::Emitted {
    let wg = 16 * sg;
    let mut k = Kernel::new(wg, sg);
    let img = if mode > 0 { Some(k.sampled_image_2d(0)) } else { None };
    let wq = if mode == 0 { Some(k.buffer(0, Elem::UVec4)) } else { None };
    let x = k.buffer(1, Elem::F32);
    let y = k.buffer(2, Elem::F32);
    let sc = if mode == 0 { k.buffer(3, Elem::U16) } else { k.buffer(3, Elem::F32) };
    let g = k.flat_group();
    let sgid = k.subgroup_id();
    let lane = k.lane();
    let sixteen = k.u(16);
    let gs = k.imul(g, sixteen);
    let gs = k.iadd(gs, sgid);
    let four = k.u(4);
    let n0 = k.imul(gs, four);
    let zf = k.f(0.0);
    let acc: Vec<_> = (0..4).map(|_| k.var_f32(zf)).collect();
    let sgc = k.u(sg);
    match mode {
        0 => {
            let nb = k.u(kd / 32);
            k.for_(lane, nb, sgc, |k, b| {
                let t32 = k.u(32);
                let xb = k.imul(b, t32);
                let xs: Vec<_> = (0..32).map(|i| { let ic = k.u(i); let a = k.iadd(xb, ic); k.ld(x, a) }).collect();
                let eight = k.u(8);
                let m15 = k.u(15);
                for r in 0..4u32 {
                    let rc = k.u(r);
                    let row = k.iadd(n0, rc);
                    let bi = k.imul(row, nb);
                    let bi = k.iadd(bi, b);
                    let q = k.ld(wq.unwrap(), bi);
                    let dh = k.ld(sc, bi);
                    let d = k.ieee_f16(dh, false);
                    let mut part = zf;
                    for i in 0..4u32 {
                        let word = k.comp(q, i);
                        for c in 0..8u32 {
                            let s_ = k.u(8 * (c % 4) + 4 * (c / 4));
                            let v = k.shr(word, s_);
                            let v = k.and(v, m15);
                            let v = k.xor(v, eight);
                            let v = k.isub(v, eight);
                            let f = k.s2f(v);
                            part = k.fma(f, xs[(8 * i + c) as usize], part);
                        }
                    }
                    let a = k.get(acc[r as usize]);
                    let a = k.fma(part, d, a);
                    k.set(acc[r as usize], a);
                }
            });
        }
        1 => {
            let kc = k.u(kd);
            k.for_(lane, kc, sgc, |k, kk| {
                let xk = k.ld(x, kk);
                for r in 0..4u32 {
                    let rc = k.u(r);
                    let row = k.iadd(n0, rc);
                    let t = k.image_fetch_2d(img.unwrap(), kk, row);
                    let t = k.fcomp(t, 0);
                    let a = k.get(acc[r as usize]);
                    let a = k.fma(t, xk, a);
                    k.set(acc[r as usize], a);
                }
            });
        }
        _ => {
            let kh = k.u(kd / 2);
            let inv_w = k.f(1.0 / kd as f32);
            let inv_h = k.f(1.0 / n as f32);
            k.for_(lane, kh, sgc, |k, kp| {
                let two = k.u(2);
                let k0 = k.imul(kp, two);
                let one = k.u(1);
                let k1 = k.iadd(k0, one);
                let x0 = k.ld(x, k0);
                let x1 = k.ld(x, k1);
                let uf = k.u2f(k1);
                let u = k.fmul(uf, inv_w);
                for rp in 0..2u32 {
                    let rc = k.u(2 * rp + 1);
                    let rowp = k.iadd(n0, rc);
                    let vf = k.u2f(rowp);
                    let v = k.fmul(vf, inv_h);
                    let t = k.image_gather_2d(img.unwrap(), u, v, 0);
                    // (i0, j1), (i1, j1), (i1, j0), (i0, j0): row n0 + 2rp is j0, the next j1; k0 is i0, k1 i1.
                    let (a_j1_k0, a_j1_k1, a_j0_k1, a_j0_k0) = (k.fcomp(t, 0), k.fcomp(t, 1), k.fcomp(t, 2), k.fcomp(t, 3));
                    let a0 = k.get(acc[(2 * rp) as usize]);
                    let a0 = k.fma(a_j0_k0, x0, a0);
                    let a0 = k.fma(a_j0_k1, x1, a0);
                    k.set(acc[(2 * rp) as usize], a0);
                    let a1 = k.get(acc[(2 * rp + 1) as usize]);
                    let a1 = k.fma(a_j1_k0, x0, a1);
                    let a1 = k.fma(a_j1_k1, x1, a1);
                    k.set(acc[(2 * rp + 1) as usize], a1);
                }
            });
        }
    }
    let zero = k.u(0);
    let first = k.ieq(lane, zero);
    for r in 0..4u32 {
        let a = k.get(acc[r as usize]);
        let s_ = k.sg_fadd(a);
        let rc = k.u(r);
        let row = k.iadd(n0, rc);
        k.if_(first, |k| {
            let v = if mode == 0 { s_ } else { let sr = k.ld(sc, row); k.fmul(s_, sr) };
            k.st(y, row, v);
        });
    }
    let name = format!("bc4_matvec_m{mode}_{kd}x{n}");
    crate::vk::types::Emitted { name, words: k.finish(), bindings: 4, subgroup: sg, texel: 0 }
}

/// `--bc4` (2026-12-10: BC4 for the decode): the matvec of a weight matrix in Q4_0 (buffers) against BC4 (SNORM, a
/// scale per row; an image read by the sampler, by texel or by 2 × 2 gather), weights a synthetic Gaussian with per-row scales:
/// each kernel's time, weights per second and bytes per second of its format, its error against the exact f64 product, and the
/// weights' RMS error of each encoding. Needs `HERBERT_VK_BC=1` (the device's BC feature).
pub fn bench_bc4(gpu: &Gpu) -> Result<()> {
    let sg = gpu.subgroup;
    let d = &gpu.device;
    println!("# bc4 on {} · sg {sg}", gpu.summary());
    let fmt = vk::Format::BC4_SNORM_BLOCK;
    let fp = unsafe { gpu.instance.get_physical_device_format_properties(gpu.physical, fmt) };
    println!("   BC4_SNORM optimal tiling features: {:?}", fp.optimal_tiling_features);
    if !fp.optimal_tiling_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
        println!("   BC4 not sampleable here (HERBERT_VK_BC=1 set?)");
        return Ok(());
    }
    let shapes: Vec<(u32, u32)> = vec![(2560, 16384), (10240, 2560)];
    for (kd, n) in shapes {
        // Weights: the sum of four uniforms (≈ Gaussian), a scale per row varying over 1 .. 2; x uniform in [−1, 1].
        let mut seed: u64 = 0x2026_1210 ^ (kd as u64) << 20 ^ n as u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f64 / (1u64 << 31) as f64) as f32
        };
        let (kk, nn) = (kd as usize, n as usize);
        let mut w = vec![0f32; nn * kk];
        for r in 0..nn {
            let s_ = 0.02 * (1.0 + (r % 13) as f32 / 13.0);
            for c in 0..kk {
                let gsum = (0..4).map(|_| rnd() * 2.0 - 1.0).sum::<f32>();
                w[r * kk + c] = gsum * s_;
            }
        }
        let xs: Vec<f32> = (0..kk).map(|_| rnd() * 2.0 - 1.0).collect();
        let exact: Vec<f64> = (0..nn).map(|r| (0..kk).map(|c| w[r * kk + c] as f64 * xs[c] as f64).sum()).collect();
        // Q4_0: a scale amax / 7 per 32, q = round(w / d) in −8 ..= 7, word i = weights 8i .. 8i + 7 (low nibbles 0..3, high 4..7).
        let nbk = kk / 32;
        let mut qwords = vec![0u32; nn * nbk * 4];
        let mut qsc = vec![0u16; nn * nbk];
        let mut w_q4 = vec![0f32; nn * kk];
        for r in 0..nn {
            for b in 0..nbk {
                let blk = &w[r * kk + b * 32..r * kk + b * 32 + 32];
                let amax = blk.iter().fold(0f32, |a, &x| a.max(x.abs()));
                let dh = crate::core::half16::from_f32(amax / 7.0);
                let dd = crate::core::half16::to_f32(dh);
                qsc[r * nbk + b] = dh;
                for i in 0..4 {
                    let mut word = 0u32;
                    for c in 0..8 {
                        let v = blk[8 * i + c];
                        let q = if dd > 0.0 { (v / dd).round().clamp(-8.0, 7.0) as i32 } else { 0 };
                        w_q4[r * kk + b * 32 + 8 * i + c] = q as f32 * dd;
                        let nib = (q & 15) as u32;
                        let sh = 8 * (c % 4) + 4 * (c / 4);
                        word |= nib << sh;
                    }
                    qwords[(r * nbk + b) * 4 + i] = word;
                }
            }
        }
        // BC4: rows normalized by their max |w|, 4 × 4 blocks (4 columns of K by 4 rows), blocks row-major over the image.
        let srow: Vec<f32> = (0..nn).map(|r| w[r * kk..(r + 1) * kk].iter().fold(0f32, |a, &x| a.max(x.abs())).max(1e-30)).collect();
        let (bw, bh) = (kk / 4, nn / 4);
        let mut bc = vec![0u8; bw * bh * 8];
        let mut w_bc = vec![0f32; nn * kk];
        for by in 0..bh {
            for bx in 0..bw {
                let mut v = [[0f32; 4]; 4];
                for (yy, row) in v.iter_mut().enumerate() {
                    for (xx, e) in row.iter_mut().enumerate() {
                        let (r, c) = (by * 4 + yy, bx * 4 + xx);
                        *e = w[r * kk + c] / srow[r];
                    }
                }
                let (blk, dec) = bc4_encode(&v);
                bc[(by * bw + bx) * 8..(by * bw + bx) * 8 + 8].copy_from_slice(&blk);
                for yy in 0..4 {
                    for xx in 0..4 {
                        let (r, c) = (by * 4 + yy, bx * 4 + xx);
                        w_bc[r * kk + c] = dec[yy][xx] * srow[r];
                    }
                }
            }
        }
        let rms = |a: &[f32]| (a.iter().zip(&w).map(|(p, q)| ((p - q) as f64).powi(2)).sum::<f64>() / w.iter().map(|q| (*q as f64).powi(2)).sum::<f64>()).sqrt();
        println!("\n## {kd}x{n} ({:.1} M weights): weights' relative RMS error Q4_0 {:.4}, BC4 {:.4}", (nn * kk) as f64 / 1e6, rms(&w_q4), rms(&w_bc));
        // Buffers and the image.
        let mut arena = Arena::new(gpu)?;
        let bq = arena.alloc_with(gpu, as_bytes(&qwords), Place::Device)?;
        let bqs = arena.alloc_with(gpu, as_bytes(&qsc), Place::Device)?;
        let bx = arena.alloc_with(gpu, as_bytes(&xs), Place::Device)?;
        let by = arena.alloc(gpu, nn as u64 * 4, Place::Device)?;
        let bsr = arena.alloc_with(gpu, as_bytes(&srow), Place::Device)?;
        let stage = arena.alloc_with(gpu, &bc, Place::Host)?;
        let image = unsafe {
            d.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(fmt)
                    .extent(vk::Extent3D { width: kd, height: n, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
        }
        .map_err(vk_err("create_image BC4"))?;
        let req = unsafe { d.get_image_memory_requirements(image) };
        let ti = (0..gpu.mem_props.memory_type_count)
            .find(|&i| req.memory_type_bits & (1 << i) != 0 && gpu.mem_props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
            .ok_or_else(|| HerbertError::Backend("no device-local memory for the BC4 image".into()))?;
        let mem = unsafe { d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ti), None) }.map_err(vk_err("allocate_memory BC4"))?;
        unsafe { d.bind_image_memory(image, mem, 0) }.map_err(vk_err("bind_image_memory"))?;
        let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
        gpu.run_once(|cb| unsafe {
            let to_dst = vk::ImageMemoryBarrier::default().old_layout(vk::ImageLayout::UNDEFINED).new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE).image(image).subresource_range(range).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_dst]);
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                .image_extent(vk::Extent3D { width: kd, height: n, depth: 1 });
            d.cmd_copy_buffer_to_image(cb, stage.buf, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
            let to_read = vk::ImageMemoryBarrier::default().old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL).new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL).src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ).image(image).subresource_range(range).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[], &[], &[to_read]);
        })?;
        let view = unsafe { d.create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(fmt).subresource_range(range), None) }.map_err(vk_err("create_image_view"))?;
        let sampler = unsafe {
            d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .max_lod(0.0),
                None,
            )
        }
        .map_err(vk_err("create_sampler"))?;
        let q4_bytes = (qwords.len() * 4 + qsc.len() * 2) as f64;
        let bc_bytes = bc.len() as f64 + nn as f64 * 4.0;
        for mode in [0u32, 1, 2] {
            let e = bc4_matvec(sg, mode, kd, n);
            let (t0, t3) = if mode == 0 { (vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorType::STORAGE_BUFFER) } else { (vk::DescriptorType::COMBINED_IMAGE_SAMPLER, vk::DescriptorType::STORAGE_BUFFER) };
            let types = [t0, vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorType::STORAGE_BUFFER, t3];
            let (pipe, layout, set_layout) = bc4_pipeline(gpu, &e, &types)?;
            let groups = n / 64;
            let record = |cb: vk::CommandBuffer| unsafe {
                let bi = |b: Buffer| vk::DescriptorBufferInfo::default().buffer(b.buf).offset(0).range(b.size);
                let infos = [bi(if mode == 0 { bq } else { bx }), bi(bx), bi(by), bi(if mode == 0 { bqs } else { bsr })];
                let ii = [vk::DescriptorImageInfo::default().sampler(sampler).image_view(view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
                let mut writes: Vec<vk::WriteDescriptorSet> = Vec::new();
                for i in 0..4usize {
                    if i == 0 && mode > 0 {
                        writes.push(vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).descriptor_count(1).image_info(&ii));
                    } else {
                        writes.push(vk::WriteDescriptorSet::default().dst_binding(i as u32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).buffer_info(std::slice::from_ref(&infos[i])));
                    }
                }
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                gpu.push.cmd_push_descriptor_set(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &writes);
                d.cmd_dispatch(cb, groups, 1, 1);
            };
            arena.zero(gpu, by)?;
            gpu.run_once(|cb| record(cb))?;
            let yv: Vec<f32> = arena.download(gpu, by, 0, nn * 4)?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            let num: f64 = yv.iter().zip(&exact).map(|(a, b)| (*a as f64 - b).powi(2)).sum();
            let den: f64 = exact.iter().map(|b| b * b).sum();
            let mut best = f64::MAX;
            for _ in 0..7 {
                best = best.min(timed(gpu, 10, &|cb| record(cb))? / 10.0);
            }
            let bytes = if mode == 0 { q4_bytes } else { bc_bytes };
            let label = ["Q4_0 buffer", "BC4 fetch", "BC4 gather"][mode as usize];
            println!("B,{kd}x{n},{label},{:.1} µs,{:.1} Gweights/s,{:.1} GB/s of the format,y rel RMS err {:.4}", best * 1e6, (nn * kk) as f64 / best / 1e9, bytes / best / 1e9, (num / den).sqrt());
            unsafe {
                d.destroy_pipeline(pipe, None);
                d.destroy_pipeline_layout(layout, None);
                d.destroy_descriptor_set_layout(set_layout, None);
            }
        }
        unsafe {
            d.destroy_sampler(sampler, None);
            d.destroy_image_view(view, None);
            d.destroy_image(image, None);
            d.free_memory(mem, None);
        }
    }
    Ok(())
}

/// `--peak`: the matrix units' int8 and f16 peaks (the best of several shapes of launch), then the read bandwidth.
pub fn bench_peak(gpu: &Gpu) -> Result<()> {
    let sg = gpu.subgroup;
    let mut arena = Arena::new(gpu)?;
    println!("\n== peaks on {}", gpu.summary());
    let Some(tile) = gpu.int8_tile else {
        println!("   no int8 cooperative matrix on this device");
        return Ok(());
    };
    for f16 in [false, true] {
        let (rt, kt) = if f16 { (tile.0, 16) } else { tile };
        let ops_per = 2.0 * rt as f64 * 16.0 * kt as f64;
        let mut best = (0f64, String::new());
        for sgs in [1u32, 2, 4] {
            for accs in [4u32, 8] {
                let e = peak_kernel(sg, sgs, tile, accs, f16);
                let p = match Pipeline::new(gpu, &e) {
                    Ok(p) => p,
                    Err(err) => {
                        println!("   {} not built: {err}", e.name);
                        continue;
                    }
                };
                for groups in [256u32, 1024, 4096] {
                    let iters = 2048u32;
                    let st = arena.alloc_with(gpu, as_bytes(&[iters]), Place::Device)?;
                    let out = arena.alloc(gpu, groups as u64 * (sgs * accs * rt * 16 * 4) as u64, Place::Device)?;
                    let mut t_best = f64::MAX;
                    for _ in 0..3 {
                        let t = timed(gpu, 4, &|cb| p.dispatch(gpu, cb, &[Range::whole(st), Range::whole(out)], groups))?;
                        t_best = t_best.min(t / 4.0);
                    }
                    let ops = groups as f64 * sgs as f64 * accs as f64 * iters as f64 * ops_per;
                    let tops = ops / t_best / 1e12;
                    println!("P,{},{sgs},{accs},{groups},{:.4},{tops:.1}", if f16 { "f16" } else { "s8" }, t_best * 1e3);
                    if tops > best.0 {
                        best = (tops, format!("{} subgroups × {accs} accumulators, {groups} groups", sgs));
                    }
                }
            }
        }
        println!("   {} peak: {:.1} {} ({})", if f16 { "f16→f32" } else { "int8→s32" }, best.0, if f16 { "TFLOPS" } else { "TOPS" }, best.1);
    }
    Ok(())
}

/// `herbert-vk-probe --coopq4`: [`super::prefill::gemm_coop_q4`] on random Q4_0 weights and f16 activations, each way of unpacking
/// the nibbles (`unpack` 0 per nibble, 1 SWAR on f16vec2, 2 a byte table in workgroup memory, 3 the sampler on an
/// `R4G4B4A4_UNORM_PACK16` texel buffer) against unpack 0: outputs identical or not, and the time of a dispatch (median of 20).
/// `--coopq4sweep`: the prefill's f16 Q4 GEMM (`gemm_coop_q4`) at Gemma 4 E4B's shapes and 2 048 rows, over tiles of at most 8
/// accumulators per subgroup and both orders of the groups (`m_first`): median of 11 timed dispatches, TFLOPS, and the outputs
/// against the first tile's (same order of the K sums: same bits expected). The G31's 13 % of the f16 peak, 2026-12-10.
pub fn bench_coopq4_sweep(gpu: &Gpu) -> Result<()> {
    use super::prefill as pf;
    let sg = std::env::var("HERBERT_SWEEP_SG").ok().and_then(|s| s.parse().ok()).unwrap_or(if gpu.coopmat_half_tiles.contains(&(16, 16, 16)) { 32 } else { 16 });
    let (mt, nt, kt) = if gpu.coopmat_half_tiles.contains(&(16, 16, 16)) && sg == 32 { (16, 16, 16) } else { (8, 16, 16) };
    let shapes: Vec<(u32, u32)> = match std::env::var("HERBERT_SWEEP_SHAPES") {
        Ok(s) => s.split(',').filter_map(|p| p.split_once('x')).filter_map(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))).collect(),
        Err(_) => vec![(2560, 20480), (10240, 2560), (2560, 3072)],
    };
    let m: u32 = std::env::var("HERBERT_SWEEP_M").ok().and_then(|s| s.parse().ok()).unwrap_or(2048);
    let tiles: Vec<u32> = match std::env::var("HERBERT_SWEEP_TILES") {
        Ok(s) => s.split(',').filter_map(|p| p.parse().ok()).collect(),
        Err(_) => vec![22242, 22422, 22442, 42242, 24242, 42422, 24422, 44222, 44122, 41442, 14442, 22222, 42222, 24222, 44242, 22244, 22224],
    };
    println!("# coopq4 sweep on {} · sg {sg} · matrices {mt}x{nt}x{kt} · m {m}", gpu.summary());
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    for (kd, n) in shapes {
        let mut arena = Arena::new(gpu)?;
        let (ku, nu, mu) = (kd as usize, n as usize, m as usize);
        let data: Vec<u8> = (0..nu * ku / 2).map(|_| ((rng.next() * 0.5 + 0.5) * 255.99) as u8).collect();
        let scales: Vec<u8> = (0..nu * ku / 32).flat_map(|_| crate::core::half16::from_f32(rng.next() * 0.01).to_le_bytes()).collect();
        let x: Vec<u16> = (0..mu * ku).map(|_| crate::core::half16::from_f32(rng.next())).collect();
        let mut state = vec![0u32; 64];
        state[super::types::STATE_ROWS as usize] = m;
        let (bs, bw, bsc, bx) = (arena.alloc_with(gpu, as_bytes(&state), Place::Device)?, arena.alloc_with(gpu, &data, Place::Device)?, arena.alloc_with(gpu, &scales, Place::Device)?, arena.alloc_with(gpu, as_bytes(&x), Place::Device)?);
        let by = arena.alloc(gpu, (mu * nu * 2) as u64, Place::Device)?;
        let flop = 2.0 * mu as f64 * ku as f64 * nu as f64;
        let mut first: Option<Vec<u8>> = None;
        // HERBERT_SWEEP_F16=1: the f16 GEMM (`gemm_coop`) against an f16 copy of W instead (direct epilogue with =2).
        let f16mode: u32 = std::env::var("HERBERT_SWEEP_F16").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let bwh = if f16mode > 0 {
            let wh: Vec<u16> = (0..nu * ku).map(|_| crate::core::half16::from_f32(rng.next() * 0.05)).collect();
            Some(arena.alloc_with(gpu, as_bytes(&wh), Place::Device)?)
        } else {
            None
        };
        for &code in &tiles {
            let d = |p: u32| (code / 10u32.pow(p)) % 10;
            let (sgm, sgn, tm, tn, stage) = (d(4), d(3), d(2), d(1), d(0));
            let t = pf::CoopTile { mt, nt, kt, sgm, sgn, tm, tn, stage, workgroup: false, tensor: false, direct: f16mode == 2 || std::env::var("HERBERT_SWEEP_DIRECT").as_deref() == Ok("1") };
            let bk = stage * kt;
            if let Some(bwh) = bwh {
                if tm * tn > 8 || !kd.is_multiple_of(kt) || !n.is_multiple_of(t.block_n()) || sgm * sgn * sg > 1024 || (stage > 0 && !kd.is_multiple_of(bk)) {
                    println!("T,{kd}x{n},{code},skip");
                    continue;
                }
                for mf in [false, true] {
                    let p = match Pipeline::new(gpu, &pf::gemm_coop(kd, n, Out::Bf16, sg, t, m, crate::spv::CoopElem::F16, mf)) {
                        Ok(p) => p,
                        Err(e) => {
                            println!("F,{kd}x{n},{code},mf={},build error {e}", mf as u8);
                            continue;
                        }
                    };
                    let ranges = [Range::whole(bs), Range::whole(bwh), Range::whole(bx), Range::whole(by), Range::whole(bx), Range::whole(bwh)];
                    let groups = m.div_ceil(t.block_m()) * n.div_ceil(t.block_n());
                    let mut times = Vec::new();
                    for _ in 0..11 {
                        let s = std::time::Instant::now();
                        gpu.run_once(|cb| p.dispatch(gpu, cb, &ranges, groups))?;
                        times.push(s.elapsed().as_secs_f64() * 1e3);
                    }
                    times.sort_by(|a, b| a.total_cmp(b));
                    println!("F,{kd}x{n},{code},mf={},d{},{:.3} ms,{:.2} TFLOPS", mf as u8, (f16mode == 2) as u8, times[5], flop / times[5] / 1e9);
                    p.destroy(gpu);
                }
                continue;
            }
            if tm * tn > 8 || stage == 0 || !bk.is_multiple_of(32) || !kd.is_multiple_of(bk) || !n.is_multiple_of(t.block_n()) || sgm * sgn * sg > 1024 {
                println!("T,{kd}x{n},{code},skip");
                continue;
            }
            let unpacks: Vec<u32> = std::env::var("HERBERT_SWEEP_UNPACK").ok().map(|s| s.split(',').filter_map(|p| p.parse().ok()).collect()).unwrap_or_else(|| vec![0]);
            let mfs: Vec<bool> = match std::env::var("HERBERT_SWEEP_MF").as_deref() { Ok("1") => vec![true], Ok("0") => vec![false], _ => vec![false, true] };
            for (mf, up) in mfs.iter().flat_map(|&mf| unpacks.iter().map(move |&u| (mf, u))) {
                if up == 3 { continue; }
                let p = match Pipeline::new(gpu, &pf::gemm_coop_q4(kd, n, Out::Bf16, sg, t, 0, mf, up, 1)) {
                    Ok(p) => p,
                    Err(e) => {
                        println!("T,{kd}x{n},{code},mf={},build error {e}", mf as u8);
                        continue;
                    }
                };
                let ranges = [Range::whole(bs), Range::whole(bw), Range::whole(bx), Range::whole(by), Range::whole(bsc)];
                let groups = m.div_ceil(t.block_m()) * (n / t.block_n());
                let mut times = Vec::new();
                for _ in 0..11 {
                    let s = std::time::Instant::now();
                    gpu.run_once(|cb| p.dispatch(gpu, cb, &ranges, groups))?;
                    times.push(s.elapsed().as_secs_f64() * 1e3);
                }
                times.sort_by(|a, b| a.total_cmp(b));
                let y = arena.download_staged(gpu, by, 0, mu * nu * 2)?;
                let diff = match &first {
                    None => {
                        first = Some(y.clone());
                        "reference".to_string()
                    }
                    Some(f) => format!("{} differ", f.chunks(2).zip(y.chunks(2)).filter(|(a, b)| a != b).count()),
                };
                println!("T,{kd}x{n},{code},mf={},u{up},{:.3} ms,{:.2} TFLOPS,{diff}", mf as u8, times[5], flop / times[5] / 1e9);
                p.destroy(gpu);
            }
        }
    }
    Ok(())
}

pub fn bench_coopq4(gpu: &Gpu) -> Result<()> {
    use super::prefill as pf;
    let sg = if gpu.coopmat_half_tiles.contains(&(16, 16, 16)) { 32 } else { 16 };
    let (mt, nt, kt) = if sg == 32 { (16, 16, 16) } else { (8, 16, 16) };
    let t = pf::CoopTile { mt, nt, kt, sgm: 2, sgn: 4, tm: 2, tn: 2, stage: 2, workgroup: false, tensor: false, direct: false };
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    for (kd, n, m) in [(2048u32, 1024u32, 64u32), (2048, 1024, 1024), (512, 2048, 1024)] {
        let mut arena = Arena::new(gpu)?;
        let (ku, nu, mu) = (kd as usize, n as usize, m as usize);
        let data: Vec<u8> = (0..nu * ku / 2).map(|_| ((rng.next() * 0.5 + 0.5) * 255.99) as u8).collect();
        let scales: Vec<u8> = (0..nu * ku / 32).flat_map(|_| crate::core::half16::from_f32(rng.next() * 0.01).to_le_bytes()).collect();
        let x: Vec<u16> = (0..mu * ku).map(|_| crate::core::half16::from_f32(rng.next())).collect();
        let mut state = vec![0u32; 64];
        state[super::types::STATE_ROWS as usize] = m;
        let (bs, bw, bsc, bx) = (arena.alloc_with(gpu, as_bytes(&state), Place::Device)?, arena.alloc_with(gpu, &data, Place::Device)?, arena.alloc_with(gpu, &scales, Place::Device)?, arena.alloc_with(gpu, as_bytes(&x), Place::Device)?);
        let by = arena.alloc(gpu, (mu * nu * 2) as u64, Place::Device)?;
        // CPU reference of row 0, columns 0..4: Q4_0 as `quantize_q4` lays it out (byte b of word i: weight 8i+b low, 8i+4+b high).
        let wq = |c: usize, kk: usize| -> f64 {
            let blk = kk / 32;
            let w32 = kk % 32;
            let (i, r) = (w32 / 8, w32 % 8);
            let (b, hi) = if r < 4 { (r, false) } else { (r - 4, true) };
            let byte = data[(c * ku / 32 + blk) * 16 + i * 4 + b];
            let nib = if hi { byte >> 4 } else { byte & 15 } as i32;
            let q = ((nib ^ 8) - 8) as f64;
            let so = (c * ku / 32 + blk) * 2;
            let d = crate::core::half16::to_f32(u16::from_le_bytes([scales[so], scales[so + 1]])) as f64;
            q * d
        };
        let refs: Vec<f64> = (0..4).map(|c| (0..ku).map(|kk| crate::core::half16::to_f32(x[kk]) as f64 * wq(c, kk)).sum()).collect();
        println!("R,{kd}x{n},m={m},ref {:?}", refs.iter().map(|v| format!("{v:.4}")).collect::<Vec<_>>());
        let mut first: Option<Vec<u8>> = None;
        for unpack in [0u32, 1, 2, 3, 4, 0] {
            let p = Pipeline::new(gpu, &pf::gemm_coop_q4(kd, n, Out::Bf16, sg, t, 0, false, unpack, 1))?;
            let ranges = [Range::whole(bs), Range::whole(bw), Range::whole(bx), Range::whole(by), Range::whole(bsc)];
            let groups = m.div_ceil(t.block_m()) * (n / t.block_n());
            let mut times = Vec::new();
            for _ in 0..21 {
                let s = std::time::Instant::now();
                gpu.run_once(|cb| p.dispatch(gpu, cb, &ranges, groups))?;
                times.push(s.elapsed().as_secs_f64() * 1e3);
            }
            times.sort_by(|a, b| a.total_cmp(b));
            let y = arena.download_staged(gpu, by, 0, mu * nu * 2)?;
            let diff = match &first {
                None => {
                    first = Some(y.clone());
                    "reference".to_string()
                }
                Some(f) => {
                    let d = f.chunks(2).zip(y.chunks(2)).filter(|(a, b)| a != b).count();
                    let at = f.chunks(2).zip(y.chunks(2)).position(|(a, b)| a != b);
                    format!("{d} of {} outputs differ{}", mu * nu, at.map_or(String::new(), |i| format!(" (first at row {}, col {})", i / nu, i % nu)))
                }
            };
            let y4: Vec<String> = (0..4).map(|c| format!("{:.4}", crate::core::half16::to_f32(u16::from_le_bytes([y[2 * c], y[2 * c + 1]])))).collect();
            println!("Q,{kd}x{n},m={m},unpack={unpack},{:.3} ms,{diff},row0 {y4:?}", times[10]);
            p.destroy(gpu);
        }
    }
    Ok(())
}

/// `herbert-vk-probe --qsa`: Qwen4's QSA indexer kernels (`qsa_kernels`) against a CPU reference: the scores of random compressed
/// keys and queries (f32, the kernel's order of sums), then from the device's own scores the selection (the kept groups, the
/// lowest first at equal scores, then the incomplete group) and the gathered K/V rows, exactly. Cases: random; queries of zero
/// (every score 0: the 512 lowest groups); groups of equal keys straddling the threshold.
pub fn bench_qsa(gpu: &Gpu) -> Result<()> {
    use super::qsa_kernels as qk;
    let s = qk::QsaShape { nq: 4, hd: 128, compress: 4, budget: 2048, rotary: 64, eps: 1e-6 };
    let (cap, kvh, hd_kv, seen) = (8192u32, 2u32, 256u32, s.seen());
    let gmax = cap / s.compress;
    let sg = gpu.subgroup;
    let ps = Pipeline::new(gpu, &qk::qsa_score(s, sg, None))?;
    let packed = std::env::var_os("Q4_RADIX").is_some();
    let pl = Pipeline::new(gpu, &if packed { qk::select_radix(s, sg, None, true) } else { qk::qsa_select(s, sg, None) })?;
    let baseline = if packed { Some(Pipeline::new(gpu, &qk::qsa_select(s, sg, None))?) } else { None };
    let pg = Pipeline::new(gpu, &qk::qsa_gather(kvh, hd_kv, cap, seen, sg, false))?;
    let mut rng = Rng(0x5EED_0123_4567_89AB);
    let mut all_ok = true;
    for (case, p) in [("random", 3999u32), ("zero queries", 4001), ("equal keys", 6002), ("dense edge", 2050), ("first sparse", 2051)] {
        let mut arena = Arena::new(gpu)?;
        let (nq, hd) = (s.nq as usize, s.hd as usize);
        let mut ck: Vec<f32> = (0..gmax as usize * hd).map(|_| rng.next()).collect();
        let mut iq: Vec<f32> = (0..nq * hd).map(|_| rng.next()).collect();
        let groups = ((p + 1) / s.compress) as usize;
        if case == "zero queries" {
            iq.iter_mut().for_each(|v| *v = 0.0);
        }
        if case == "equal keys" {
            // 200 groups with the key of group 7: their scores equal, many around the threshold.
            for g in (0..groups).step_by(groups / 200) {
                for d in 0..hd {
                    ck[g * hd + d] = ck[7 * hd + d];
                }
            }
        }
        let state = [0u32, p, 0, 1];
        let kc: Vec<u16> = (0..(kvh * cap * hd_kv) as usize).map(|_| (rng.next() * 30000.0) as i32 as u16).collect();
        let vc: Vec<u16> = (0..(kvh * cap * hd_kv) as usize).map(|_| (rng.next() * 30000.0) as i32 as u16).collect();
        let b_state = arena.alloc_with(gpu, as_bytes(&state), Place::Device)?;
        let b_iq = arena.alloc_with(gpu, as_bytes(&iq), Place::Device)?;
        let b_ck = arena.alloc_with(gpu, as_bytes(&ck), Place::Device)?;
        let b_sc = arena.alloc(gpu, gmax as u64 * 4, Place::Device)?;
        let b_sel = arena.alloc(gpu, (seen as u64 + 16) * 4, Place::Device)?;
        let b_sg = arena.alloc(gpu, 16, Place::Device)?;
        let b_kc = arena.alloc_with(gpu, as_bytes(&kc), Place::Device)?;
        let b_vc = arena.alloc_with(gpu, as_bytes(&vc), Place::Device)?;
        let gsz = (kvh * seen * hd_kv) as u64 * 2;
        let b_kg = arena.alloc(gpu, gsz, Place::Device)?;
        let b_vg = arena.alloc(gpu, gsz, Place::Device)?;
        let w = Range::whole;
        gpu.run_once(|cb| {
            ps.dispatch(gpu, cb, &[w(b_state), w(b_iq), w(b_ck), w(b_sc)], gmax.div_ceil(256));
            pl.dispatch(gpu, cb, &[w(b_state), w(b_sc), w(b_sel), w(b_sg)], 1);
            pg.dispatch(gpu, cb, &[w(b_sg), w(b_sel), w(b_kc), w(b_vc), w(b_kg), w(b_vg)], seen);
        })?;
        let f32s = |b: Vec<u8>| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
        let u32s = |b: Vec<u8>| -> Vec<u32> { b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() };
        let u16s = |b: Vec<u8>| -> Vec<u16> { b.chunks_exact(2).map(|c| u16::from_le_bytes(c.try_into().unwrap())).collect() };
        let sc = f32s(arena.download_staged(gpu, b_sc, 0, groups * 4)?);
        let sel = u32s(arena.download_staged(gpu, b_sel, 0, (seen as usize + 16) * 4)?);
        let sgs = u32s(arena.download_staged(gpu, b_sg, 0, 16)?);
        let kg = u16s(arena.download_staged(gpu, b_kg, 0, gsz as usize)?);
        let vg = u16s(arena.download_staged(gpu, b_vg, 0, gsz as usize)?);
        // Scores: the kernel's order (one fma chain per head over d, relu by select, heads summed in order, × 1/√hd).
        let inv = 1.0 / (hd as f32).sqrt();
        let mut worst = 0f32;
        let mut same_bits = 0usize;
        for g in 0..groups {
            let mut total = 0f32;
            for h in 0..nq {
                let mut a = 0f32;
                for d in 0..hd {
                    a = iq[h * hd + d].mul_add(ck[g * hd + d], a);
                }
                total += if a > 0.0 { a } else { 0.0 };
            }
            let r = total * inv;
            worst = worst.max((r - sc[g]).abs() / r.abs().max(1e-6));
            same_bits += (r.to_bits() == sc[g].to_bits()) as usize;
        }
        // The selection from the device's scores.
        let kept = s.kept() as usize;
        let want: Vec<u32> = if groups <= kept {
            (0..=p).collect()
        } else {
            let mut idx: Vec<usize> = (0..groups).collect();
            idx.sort_by(|&a, &b| sc[b].total_cmp(&sc[a]).then(a.cmp(&b)));
            let mut k: Vec<usize> = idx[..kept].to_vec();
            k.sort();
            let mut v: Vec<u32> = k.iter().flat_map(|&g| (0..s.compress).map(move |j| g as u32 * s.compress + j)).collect();
            v.extend(groups as u32 * s.compress..=p);
            v
        };
        let count = sgs[1] as usize + 1;
        let sel_ok = count == want.len() && sel[..count] == want[..];
        let ties = if groups > kept {
            let mut v: Vec<f32> = sc.clone();
            v.sort_by(|a, b| b.total_cmp(a));
            let t = v[kept - 1];
            sc.iter().filter(|&&x| x == t).count()
        } else {
            0
        };
        // The gather.
        let mut gather_ok = true;
        for (i, &q) in want.iter().enumerate().take(count.min(want.len())) {
            for h in 0..kvh as usize {
                let src = h * (cap * hd_kv) as usize + q as usize * hd_kv as usize;
                let dst = h * (seen * hd_kv) as usize + i * hd_kv as usize;
                if kc[src..src + hd_kv as usize] != kg[dst..dst + hd_kv as usize] || vc[src..src + hd_kv as usize] != vg[dst..dst + hd_kv as usize] {
                    gather_ok = false;
                }
            }
        }
        all_ok &= sel_ok && gather_ok;
        println!("QSA,{case},p={p},groups={groups},scores same bits {same_bits}/{groups} worst rel {worst:.2e},ties at threshold {ties},count {count}/{},selection {},gather {}", want.len(), if sel_ok { "identical" } else { "DIFFERENT" }, if gather_ok { "identical" } else { "DIFFERENT" });
        if let Some(base) = &baseline {
            let inputs = [w(b_state), w(b_sc), w(b_sel), w(b_sg)];
            let mut stats = [Vec::new(),Vec::new()];
            for trial in 0..12 {
                for j in 0..2 {
                    let i = (j + trial) % 2;
                    let pipeline = if i == 0 { base } else { &pl };
                    let sec = timed(gpu, 32, &|cb| pipeline.dispatch(gpu, cb, &inputs, 1))?;
                    if trial >= 2 { stats[i].push(sec * 1.0e6 / 32.0); }
                }
            }
            println!("RADIX,{case},wave={sg},before={:?},after={:?}", stats[0], stats[1]);
            // Compare the original GPU selection as well as the CPU reference.
            gpu.run_once(|cb| base.dispatch(gpu, cb, &inputs, 1))?;
            let old = u32s(arena.download_staged(gpu, b_sel, 0, want.len()*4)?);
            if old != want { all_ok=false; println!("RADIX,{case},baseline differs"); }
        }
        // `qsa.direct`: Qwen4's split attention (16 heads, 2 KV heads, 256 wide, gated query rows) over the gathered rows, and through
        // `sel` in the caches; their partial sums must be the same bits. f16 caches and query this time (no NaN patterns).
        let h16 = crate::core::half16::from_f32;
        let kch: Vec<u16> = (0..(kvh * cap * hd_kv) as usize).map(|_| h16(rng.next())).collect();
        let vch: Vec<u16> = (0..(kvh * cap * hd_kv) as usize).map(|_| h16(rng.next())).collect();
        let heads = 16u32;
        let qv: Vec<u16> = (0..(heads * 2 * hd_kv) as usize).map(|_| h16(rng.next() * 4.0)).collect();
        let (b_kch, b_vch, b_q) = (arena.alloc_with(gpu, as_bytes(&kch), Place::Device)?, arena.alloc_with(gpu, as_bytes(&vch), Place::Device)?, arena.alloc_with(gpu, as_bytes(&qv), Place::Device)?);
        for (splits, gq) in [(16u32, 1u32), (16, 2), (8, 1)] {
            let scale = 1.0 / (hd_kv as f32).sqrt();
            let pa = Pipeline::new(gpu, &super::gemma_rows_kernels::sdpa_split_sel(heads, kvh, hd_kv, seen, 0, splits, gq, 2 * hd_kv, scale, None, None, sg))?;
            let pb = Pipeline::new(gpu, &super::gemma_rows_kernels::sdpa_split_sel(heads, kvh, hd_kv, seen, 0, splits, gq, 2 * hd_kv, scale, Some(cap), None, sg))?;
            let scb = (heads * splits * super::gemma_rows_kernels::split_chunk(seen, splits)) as u64 * 4;
            let ptb = (heads * splits * (hd_kv + 2)) as u64 * 4;
            let (b_s1, b_s2, b_p1, b_p2) = (arena.alloc(gpu, scb, Place::Device)?, arena.alloc(gpu, scb, Place::Device)?, arena.alloc(gpu, ptb, Place::Device)?, arena.alloc(gpu, ptb, Place::Device)?);
            let groups_a = heads / gq * splits;
            gpu.run_once(|cb| {
                pg.dispatch(gpu, cb, &[w(b_sg), w(b_sel), w(b_kch), w(b_vch), w(b_kg), w(b_vg)], seen);
                pa.dispatch(gpu, cb, &[w(b_sg), w(b_q), w(b_kg), w(b_vg), w(b_s1), w(b_p1), w(b_kg), w(b_vg)], groups_a);
                pb.dispatch(gpu, cb, &[w(b_sg), w(b_q), w(b_kch), w(b_vch), w(b_s2), w(b_p2), w(b_kch), w(b_vch), w(b_sel)], groups_a);
            })?;
            let p1 = arena.download_staged(gpu, b_p1, 0, ptb as usize)?;
            let p2 = arena.download_staged(gpu, b_p2, 0, ptb as usize)?;
            let differ = p1.chunks(4).zip(p2.chunks(4)).filter(|(a, b)| a != b).count();
            let finite = f32s(p1.clone()).iter().all(|v| v.is_finite());
            all_ok &= differ == 0 && finite;
            println!("QSA,{case},direct attention splits {splits} gq {gq}: {differ} of {} partial words differ ({})", ptb / 4, if finite { "finite" } else { "NOT FINITE" });
            // `sdpa.gq=0` (NVIDIA's default): `kn::sdpa_split` over the same gathered rows against the grouped kernel's partials
            // (other sums: the largest relative difference of the combined outputs). Qwen4's sparse rows on the RTX 4080 and, with
            // `--tune sdpa.gq=0`, on the G31 went wrong past 2 051 positions (2026-12-10).
            if gq == 1 {
                let attn_g = crate::vk::types::AttnShape { heads, kv_heads: kvh, head_dim: hd_kv, rotary: 64, capacity: seen, eps: 1e-6, gated: true, qk_norm: true, bias: false, scale, qk_plus_one: true, head_gate: false, pad: 0, window: 0 };
                let p0 = Pipeline::new(gpu, &super::kernels::sdpa_split(attn_g, sg, splits))?;
                let pcb = Pipeline::new(gpu, &super::kernels::sdpa_combine(attn_g, sg, splits))?;
                let (b_p0, b_o0, b_o1) = (arena.alloc(gpu, ptb, Place::Device)?, arena.alloc(gpu, (heads * 2 * hd_kv * 2) as u64, Place::Device)?, arena.alloc(gpu, (heads * 2 * hd_kv * 2) as u64, Place::Device)?);
                gpu.run_once(|cb| {
                    p0.dispatch(gpu, cb, &[w(b_sg), w(b_q), w(b_kg), w(b_vg), w(b_s1), w(b_p0)], heads * splits);
                    gpu.barrier(cb);
                    pcb.dispatch(gpu, cb, &[w(b_q), w(b_p0), w(b_o0)], heads);
                    pcb.dispatch(gpu, cb, &[w(b_q), w(b_p1), w(b_o1)], heads);
                })?;
                let o0 = arena.download_staged(gpu, b_o0, 0, (heads * hd_kv * 2) as usize)?;
                let o1 = arena.download_staged(gpu, b_o1, 0, (heads * hd_kv * 2) as usize)?;
                let f = |b: &[u8]| -> Vec<f32> { b.chunks(2).map(|c| crate::core::half16::to_f32(u16::from_le_bytes([c[0], c[1]]))).collect() };
                let (a0, a1) = (f(&o0), f(&o1));
                let worst = a0.iter().zip(&a1).map(|(x, y)| ((x - y).abs() / y.abs().max(1e-3))).fold(0f32, f32::max);
                let bad = a0.iter().zip(&a1).filter(|(x, y)| (*x - *y).abs() > 1e-2 * y.abs().max(1e-2)).count();
                all_ok &= bad == 0;
                println!("QSA,{case},gq 0 (sdpa_split) against gq 1 over the gathered rows, splits {splits}: worst rel {worst:.2e}, {bad} of {} outputs off by > 1 %", a0.len());
            }
            // `qsa.fuse`: three rows (the same state and selection, their own queries) in one dispatch, against `pb` row by row.
            let qr = heads * 2 * hd_kv;
            let q3: Vec<u16> = (0..3 * qr as usize).map(|_| h16(rng.next() * 4.0)).collect();
            let st3: Vec<u32> = (0..3).flat_map(|_| sgs.iter().copied()).collect();
            let sel3: Vec<u32> = (0..3).flat_map(|_| sel.iter().copied()).collect();
            let (b_q3, b_st3, b_sel3) = (arena.alloc_with(gpu, as_bytes(&q3), Place::Device)?, arena.alloc_with(gpu, as_bytes(&st3), Place::Device)?, arena.alloc_with(gpu, as_bytes(&sel3), Place::Device)?);
            let (b_s3, b_p3, b_p4) = (arena.alloc(gpu, 3 * scb, Place::Device)?, arena.alloc(gpu, 3 * ptb, Place::Device)?, arena.alloc(gpu, 3 * ptb, Place::Device)?);
            let pc = Pipeline::new(gpu, &super::gemma_rows_kernels::sdpa_split_sel(heads, kvh, hd_kv, seen, 0, splits, gq, 2 * hd_kv, scale, Some(cap), Some(super::gemma_rows_kernels::SplitRows { q_row: qr }), sg))?;
            let part = |b: Buffer, at: u64, n: u64| Range::part(b, at, n);
            gpu.run_once(|cb| {
                pc.dispatch(gpu, cb, &[w(b_st3), w(b_q3), w(b_kch), w(b_vch), w(b_s3), w(b_p3), w(b_kch), w(b_vch), w(b_sel3)], 3 * groups_a);
                for j in 0..3u64 {
                    pb.dispatch(gpu, cb, &[w(b_sg), part(b_q3, j * qr as u64 * 2, qr as u64 * 2), w(b_kch), w(b_vch), w(b_s2), part(b_p4, j * ptb, ptb), w(b_kch), w(b_vch), w(b_sel)], groups_a);
                    gpu.barrier(cb);
                }
            })?;
            let p3 = arena.download_staged(gpu, b_p3, 0, 3 * ptb as usize)?;
            let p4 = arena.download_staged(gpu, b_p4, 0, 3 * ptb as usize)?;
            let differ3 = p3.chunks(4).zip(p4.chunks(4)).filter(|(a, b)| a != b).count();
            all_ok &= differ3 == 0;
            println!("QSA,{case},rows of a batch in one dispatch splits {splits} gq {gq}: {differ3} of {} partial words differ", 3 * ptb / 4);
            // `qsa.gq`: the batch form with 2, 4 and 8 heads a group against gq 1's rows (`b_p4` holds `pb`'s, gq of this pass).
            if gq == 1 {
                for g2 in [2u32, 4, 8] {
                    let pg2 = Pipeline::new(gpu, &super::gemma_rows_kernels::sdpa_split_sel(heads, kvh, hd_kv, seen, 0, splits, g2, 2 * hd_kv, scale, Some(cap), Some(super::gemma_rows_kernels::SplitRows { q_row: qr }), sg))?;
                    gpu.run_once(|cb| pg2.dispatch(gpu, cb, &[w(b_st3), w(b_q3), w(b_kch), w(b_vch), w(b_s3), w(b_p3), w(b_kch), w(b_vch), w(b_sel3)], 3 * (heads / g2 * splits)))?;
                    let p5 = arena.download_staged(gpu, b_p3, 0, 3 * ptb as usize)?;
                    let d5 = p5.chunks(4).zip(p4.chunks(4)).filter(|(a, b)| a != b).count();
                    all_ok &= d5 == 0;
                    println!("QSA,{case},rows of a batch, {g2} heads a group against 1, splits {splits}: {d5} of {} partial words differ", 3 * ptb / 4);
                    pg2.destroy(gpu);
                }
            }
            pc.destroy(gpu);
            pa.destroy(gpu);
            pb.destroy(gpu);
        }
    }
    if let Some(p) = baseline { p.destroy(gpu); }
    for p in [ps, pl, pg] {
        p.destroy(gpu);
    }
    println!("QSA,all,{}", if all_ok { "ok" } else { "FAILED" });
    Ok(())
}

/// A small kernel for [`bench_transitions`]: each invocation loads one word, adds `tag`, stores it; with `slm` words of
/// workgroup memory declared, the word goes through it (stored at `local_id % slm`, read back at `(local_id + 1) % slm`), with
/// `barrier` an `OpControlBarrier` between the store and the load. `tag` keeps two otherwise identical pipelines apart.
fn transition_kernel(wg: u32, sg: u32, slm: u32, barrier: bool, tag: u32) -> crate::vk::types::Emitted {
    let mut k = Kernel::new(wg, sg);
    let src = k.buffer(0, Elem::U32);
    let dst = k.buffer(1, Elem::U32);
    let gid = k.global_id();
    let v = k.ld(src, gid);
    let t = k.u(tag);
    let mut v = k.iadd(v, t);
    if slm > 0 {
        let sh = k.shared(slm, false);
        let lid = k.local_id();
        let n = k.u(slm);
        let at = k.umod(lid, n);
        k.sst(sh, at, v);
        if barrier {
            k.barrier();
        }
        let one = k.u(1);
        let next = k.iadd(lid, one);
        let at = k.umod(next, n);
        v = k.sld(sh, at);
    } else if barrier {
        k.barrier();
    }
    k.st(dst, gid, v);
    let name = format!("transition_wg{wg}_slm{slm}_b{}_t{tag}_sg{sg}", barrier as u32);
    crate::vk::types::Emitted { name, words: k.finish(), bindings: 2, subgroup: sg, texel: 0 }
}

/// `herbert-vk-probe --transitions` (plan G31, T3): what one dispatch boundary costs, one factor varied at a time from a
/// base (one pipeline, 256 invocations in subgroups of the device's, no workgroup memory, no `OpControlBarrier`, 1 group,
/// the engine's barrier after each dispatch): two pipelines alternated (same or different workgroup memory sizes), the
/// workgroup memory declared (0, 4, 16, 48 KiB), the invocations per group (32, 256, 1 024) and the groups (1, 64), the
/// `OpControlBarrier`, the subgroup size (16, 32), the descriptors (the same buffers or two sets alternated), the barrier
/// between dispatches (the engine's, compute → compute with shader write → read only, a buffer barrier on the written
/// buffer, none), and the small kernel after a 12 MiB read (the time over the read alone). µs per dispatch, best of 5
/// submissions of `N` = 400 dispatches.
pub fn bench_transitions(gpu: &Gpu) -> Result<()> {
    let d = &gpu.device;
    let mut arena = Arena::new(gpu)?;
    println!("\n== dispatch transitions on {}", gpu.summary());
    let words: u64 = 64 * 1024;
    let a = arena.alloc(gpu, words * 4, Place::Device)?;
    let b = arena.alloc(gpu, words * 4, Place::Device)?;
    let c = arena.alloc(gpu, words * 4, Place::Device)?;
    arena.zero(gpu, a)?;
    arena.zero(gpu, b)?;
    arena.zero(gpu, c)?;
    #[derive(Clone, Copy, PartialEq)]
    enum Bar {
        Engine,
        Narrow,
        Buffer,
        None,
    }
    let bar = |cb: vk::CommandBuffer, kind: Bar, buf: Buffer| unsafe {
        match kind {
            Bar::Engine => gpu.barrier(cb),
            Bar::Narrow => {
                let m = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ);
                d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[m], &[], &[]);
            }
            Bar::Buffer => {
                let m = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(buf.buf)
                    .offset(0)
                    .size(buf.size);
                d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[], &[m], &[]);
            }
            Bar::None => {}
        }
    };
    let n = 400u32;
    let best = |record: &dyn Fn(vk::CommandBuffer)| -> Result<f64> {
        let mut t = f64::MAX;
        for _ in 0..5 {
            t = t.min(timed(gpu, 1, record)?);
        }
        Ok(t * 1e6)
    };
    let sgs: Vec<u32> = if gpu.require_subgroup { [16u32, 32].into_iter().filter(|&s| s >= gpu.min_subgroup && s <= gpu.max_subgroup).collect() } else { vec![gpu.subgroup] };
    let base_sg = gpu.subgroup;
    let mut pipes: std::collections::HashMap<String, Pipeline> = std::collections::HashMap::new();
    let mut pipe = |wg: u32, sg: u32, slm: u32, barrier: bool, tag: u32| -> Result<String> {
        let e = transition_kernel(wg, sg, slm, barrier, tag);
        if !pipes.contains_key(&e.name) {
            pipes.insert(e.name.clone(), Pipeline::new(gpu, &e)?);
        }
        Ok(e.name)
    };
    // (label, pipelines alternated, groups, descriptor sets alternated, barrier)
    struct Case {
        label: String,
        pipes: Vec<String>,
        groups: u32,
        sets: u32,
        bar: Bar,
    }
    let mut cases: Vec<Case> = Vec::new();
    let p0 = pipe(256, base_sg, 0, false, 1)?;
    cases.push(Case { label: "base: 1 pipeline, wg 256, no SLM, 1 group, engine barrier".into(), pipes: vec![p0.clone()], groups: 1, sets: 1, bar: Bar::Engine });
    for (label, kind) in [("barrier compute->compute, write->read", Bar::Narrow), ("buffer barrier on the written buffer", Bar::Buffer), ("no barrier", Bar::None)] {
        cases.push(Case { label: label.into(), pipes: vec![p0.clone()], groups: 1, sets: 1, bar: kind });
    }
    let p0b = pipe(256, base_sg, 0, false, 2)?;
    cases.push(Case { label: "2 pipelines alternated, no SLM".into(), pipes: vec![p0.clone(), p0b], groups: 1, sets: 1, bar: Bar::Engine });
    for kib in [4u32, 16, 48] {
        let p = pipe(256, base_sg, kib * 256, false, 1)?;
        cases.push(Case { label: format!("1 pipeline, SLM {kib} KiB"), pipes: vec![p.clone()], groups: 1, sets: 1, bar: Bar::Engine });
        let q = pipe(256, base_sg, kib * 256, false, 2)?;
        cases.push(Case { label: format!("2 pipelines alternated, both SLM {kib} KiB"), pipes: vec![p.clone(), q], groups: 1, sets: 1, bar: Bar::Engine });
        cases.push(Case { label: format!("2 pipelines alternated, SLM 0 / {kib} KiB"), pipes: vec![p0.clone(), p], groups: 1, sets: 1, bar: Bar::Engine });
    }
    let (p4, p48) = (pipe(256, base_sg, 1024, false, 1)?, pipe(256, base_sg, 12288, false, 1)?);
    cases.push(Case { label: "2 pipelines alternated, SLM 4 / 48 KiB".into(), pipes: vec![p4, p48], groups: 1, sets: 1, bar: Bar::Engine });
    for wg in [32u32, 1024] {
        let p = pipe(wg, base_sg, 0, false, 1)?;
        cases.push(Case { label: format!("wg {wg}"), pipes: vec![p], groups: 1, sets: 1, bar: Bar::Engine });
    }
    for wg in [32u32, 256, 1024] {
        let p = pipe(wg, base_sg, 0, false, 1)?;
        cases.push(Case { label: format!("wg {wg}, 64 groups"), pipes: vec![p], groups: 64, sets: 1, bar: Bar::Engine });
    }
    let pb = pipe(256, base_sg, 0, true, 1)?;
    cases.push(Case { label: "OpControlBarrier in the kernel".into(), pipes: vec![pb], groups: 1, sets: 1, bar: Bar::Engine });
    let pbs = pipe(256, base_sg, 4096, true, 1)?;
    cases.push(Case { label: "SLM 16 KiB + OpControlBarrier".into(), pipes: vec![pbs], groups: 1, sets: 1, bar: Bar::Engine });
    for &sg in &sgs {
        if sg == base_sg {
            continue;
        }
        let p = pipe(256, sg, 0, false, 1)?;
        cases.push(Case { label: format!("subgroups of {sg}"), pipes: vec![p.clone()], groups: 1, sets: 1, bar: Bar::Engine });
        cases.push(Case { label: format!("subgroups of {base_sg} / {sg} alternated"), pipes: vec![p0.clone(), p], groups: 1, sets: 1, bar: Bar::Engine });
    }
    cases.push(Case { label: "descriptors: 2 sets of buffers alternated".into(), pipes: vec![p0.clone()], groups: 1, sets: 2, bar: Bar::Engine });
    let pipes = pipes;
    println!("   N = {n} dispatches a submission, best of 5; µs per dispatch (the submission's time / N)");
    let mut base_us = 0.0;
    for (i, case) in cases.iter().enumerate() {
        let us = best(&|cb| {
            for j in 0..n as usize {
                let p = &pipes[&case.pipes[j % case.pipes.len()]];
                let (src, dst) = if case.sets == 2 && j % 2 == 1 { (c, b) } else { (a, b) };
                p.dispatch_unordered(gpu, cb, &[Range::whole(src), Range::whole(dst)], case.groups);
                bar(cb, case.bar, dst);
            }
        })? / n as f64;
        if i == 0 {
            base_us = us;
        }
        println!("T,{:.3},{:+.3},{}", us, us - base_us, case.label);
    }
    // After a 12 MiB read: (read + small) − read, per pair.
    let rk = read_kernel((12u32 << 20) / 16, base_sg);
    let pr = Pipeline::new(gpu, &rk)?;
    let big = arena.alloc(gpu, 12 << 20, Place::Device)?;
    arena.zero(gpu, big)?;
    let sink = arena.alloc(gpu, 1024 * 256 * 4, Place::Device)?;
    let m = 100u32;
    let read_alone = best(&|cb| {
        for _ in 0..m {
            pr.dispatch(gpu, cb, &[Range::whole(big), Range::whole(sink)], 1024);
        }
    })? / m as f64;
    for (label, name) in [("small kernel after each 12 MiB read, same SLM (0)", p0.clone()), ("small kernel with SLM 16 KiB after each 12 MiB read", transition_kernel(256, base_sg, 4096, false, 1).name)] {
        let p = &pipes[&name];
        let both = best(&|cb| {
            for _ in 0..m {
                pr.dispatch(gpu, cb, &[Range::whole(big), Range::whole(sink)], 1024);
                p.dispatch(gpu, cb, &[Range::whole(a), Range::whole(b)], 1);
            }
        })? / m as f64;
        println!("T,{:.3},{:+.3},{label} (read alone {:.2} µs, pair {:.2} µs)", both - read_alone, both - read_alone - base_us, read_alone, both);
    }
    for p in pipes.values() {
        p.destroy(gpu);
    }
    pr.destroy(gpu);
    arena.destroy(gpu);
    Ok(())
}

// ── Q4_0 matvec bench (`--q4`) ───────────────────────────────────────────────

/// A kernel that reads nothing: one store, never taken, so a dispatch costs its launch and its barrier only.
fn null_kernel(sg: u32, wg: u32) -> crate::vk::types::Emitted {
    let mut k = Kernel::new(wg, sg);
    let sink = k.buffer(0, Elem::U32);
    let gid = k.global_id();
    let never = k.u(0xFFFF_FFF0);
    let c = k.ieq(gid, never);
    k.if_(c, |k| {
        let z = k.u(0);
        k.st(sink, z, gid);
    });
    crate::vk::types::Emitted { name: format!("null_wg{wg}_sg{sg}"), words: k.finish(), bindings: 1, subgroup: sg, texel: 0 }
}

/// The subgroup of the bench's quantisation kernel: 16 where offered, else the first.
fn gpus_sg(sgs: &[u32]) -> u32 {
    if sgs.contains(&16) { 16 } else { sgs[0] }
}

/// One variant of the Q4 bench: subgroup, rows per subgroup, nibble mode (3 u2f, 4 magic f32, 5 f16 pairs), options.
#[derive(Clone, Debug)]
pub struct Q4Variant {
    pub sg: u32,
    pub rows: u32,
    pub mode: u32,
    pub opt: kn::Q4Opt,
}

impl Q4Variant {
    fn label(&self) -> String {
        format!("sg{} r{} m{}{}", self.sg, self.rows, self.mode, self.opt.tag())
    }
}

/// Parses `sg:rows:mode[:opts]` separated by `,` (`opts` as [`kn::Q4Opt::parse`]).
pub fn parse_q4_variants(s: &str) -> Vec<Q4Variant> {
    s.split(',')
        .filter(|t| !t.trim().is_empty())
        .map(|t| {
            let f: Vec<&str> = t.trim().split(':').collect();
            Q4Variant { sg: f[0].parse().expect("sg"), rows: f[1].parse().expect("rows"), mode: f[2].parse().expect("mode"), opt: kn::Q4Opt::parse(f.get(3).copied().unwrap_or("")) }
        })
        .collect()
}

/// `--q4`: the read bandwidth, the cost of an empty dispatch (with and without the barrier after it), then the Q4_0 matvec at
/// the shapes of Gemma 4 26B-A4B and over `n` at `k = 2816`, every variant, interleaved, weights rotated over 768 MiB of
/// copies so nothing comes from the L2: µs per dispatch chained by barriers (the decode) and back to back without, effective
/// GB/s of the Q4_0 bytes (data and scales), the error against an f64 reference, and whether the bits equal the first
/// variant's. `HERBERT_Q4_VARIANTS` (see [`parse_q4_variants`]), `HERBERT_Q4_SHAPES` (`k×n,...`) choose.
pub fn bench_q4(gpu: &Gpu) -> Result<()> {
    let mut arena = Arena::new(gpu)?;
    println!("\n== Q4_0 matvec bench on {}", gpu.summary());
    // 1. read bandwidth
    let bytes: u64 = 512 << 20;
    let rk = read_kernel((bytes / 16) as u32, gpu.subgroup);
    let p = Pipeline::new(gpu, &rk)?;
    let src = arena.alloc(gpu, bytes, Place::Device)?;
    arena.zero(gpu, src)?;
    let sink = arena.alloc(gpu, 4096 * 256 * 4, Place::Device)?;
    for groups in [256u32, 1024, 4096] {
        let mut best = 0.0f64;
        for _ in 0..5 {
            let t = timed(gpu, 12, &|cb| p.dispatch(gpu, cb, &[Range::whole(src), Range::part(sink, 0, 4096 * 256 * 4)], groups))?;
            best = best.max(bytes as f64 * 12.0 / t / 1e9);
        }
        println!("   read bandwidth: {best:.1} GB/s (512 MiB, {groups} groups of 256, best of 5 × 12 passes)");
    }
    p.destroy(gpu);
    // 2. empty dispatches
    let sgs: Vec<u32> = [8u32, 16, 32, 64].into_iter().filter(|&w| w >= gpu.min_subgroup && w <= gpu.max_subgroup && (gpu.require_subgroup || w == gpu.subgroup)).collect();
    for &sg in &sgs {
        let nk = null_kernel(sg, 128);
        let p = Pipeline::new(gpu, &nk)?;
        for groups in [1u32, 64, 256, 1024, 8192] {
            let reps = 400;
            let mut tb = Vec::new();
            let mut tu = Vec::new();
            for _ in 0..5 {
                tb.push(timed(gpu, reps, &|cb| p.dispatch(gpu, cb, &[Range::part(sink, 0, 1024)], groups))? / reps as f64);
                tu.push(timed(gpu, reps, &|cb| p.dispatch_unordered(gpu, cb, &[Range::part(sink, 0, 1024)], groups))? / reps as f64);
            }
            tb.sort_by(|a, b| a.total_cmp(b));
            tu.sort_by(|a, b| a.total_cmp(b));
            println!("   empty dispatch sg{sg} wg128 × {groups:5}: {:6.2} µs with the barrier, {:6.2} µs without (medians of 5 × {reps})", tb[2] * 1e6, tu[2] * 1e6);
        }
        p.destroy(gpu);
    }
    // 3. the matvecs
    let shapes: Vec<(u32, u32)> = match std::env::var("HERBERT_Q4_SHAPES") {
        Ok(s) => s.split(',').filter(|t| !t.is_empty()).map(|t| {
            let (a, b) = t.split_once('x').expect("k×n");
            (a.trim().parse().expect("k"), b.trim().parse().expect("n"))
        }).collect(),
        Err(_) => vec![
            (2816, 4224), (2112, 2816), (2816, 8192), (4096, 2816), (2816, 9216), (8192, 2816), (2816, 1408), (704, 2816),
            (2816, 128), (2816, 704), (2816, 2816), (2816, 16384), (2816, 65536), (2816, 262144),
        ],
    };
    let variants = match std::env::var("HERBERT_Q4_VARIANTS") {
        Ok(s) => parse_q4_variants(&s),
        Err(_) => {
            let mut v = Vec::new();
            for &sg in &sgs {
                for rows in [1, 2, 4, 8] {
                    for mode in [3, 4] {
                        v.push(Q4Variant { sg, rows, mode, opt: kn::Q4Opt::default() });
                    }
                }
            }
            v
        }
    };
    let align = gpu.props.limits.min_storage_buffer_offset_alignment.max(256);
    let pool_bytes: u64 = 768 << 20;
    let pool = arena.alloc(gpu, pool_bytes, Place::Device)?;
    {
        // Random nibbles everywhere; the scales of copy 0 are set below, the others' are whatever the bytes are (finite or
        // not, they only time).
        let mut rng = Rng(0x0004_0FAC_E5EE_D);
        let chunk = 64usize << 20;
        let mut off = 0u64;
        while off < pool_bytes {
            let len = chunk.min((pool_bytes - off) as usize);
            let v: Vec<u32> = (0..len / 4).map(|_| rng.next_bits() & 0x3BFF_3BFF).collect();
            arena.upload(gpu, pool, off, as_bytes(&v))?;
            off += len as u64;
        }
    }
    // Another pipeline between two matvecs (the engine never runs the same kernel twice in a row): an empty one per subgroup.
    let nulls: Vec<(u32, Pipeline)> = sgs.iter().map(|&sg| Pipeline::new(gpu, &null_kernel(sg, 128)).map(|p| (sg, p))).collect::<Result<_>>()?;
    // layout 1 (interleaved scales): a second pool, its copy 0 the same weights repacked.
    let pool_l = if variants.iter().any(|v| v.opt.layout != 0) {
        let b = arena.alloc(gpu, pool_bytes, Place::Device)?;
        let mut rng = Rng(0x1A70_0F17);
        let chunk = 64usize << 20;
        let mut off = 0u64;
        while off < pool_bytes {
            let len = chunk.min((pool_bytes - off) as usize);
            let v: Vec<u32> = (0..len / 4).map(|_| rng.next_bits() & 0x3BFF_3BFF).collect();
            arena.upload(gpu, b, off, as_bytes(&v))?;
            off += len as u64;
        }
        Some(b)
    } else {
        None
    };
    let x_buf = arena.alloc(gpu, 8192 * 2, Place::Device)?;
    // dot 2: the input quantised by `q8_input` (words, then scale and Σq per block).
    let xq_buf = arena.alloc(gpu, 8192, Place::Device)?;
    let xds_buf = arena.alloc(gpu, 8192 / 32 * 8, Place::Device)?;
    let y_buf = arena.alloc(gpu, 262144 * 4, Place::Device)?;
    let mut rng = Rng(0x51DE_0F_C0DE);
    for &(kdim, n) in &shapes {
        let data = n as u64 * kdim as u64 / 2;
        let scal = n as u64 * (kdim as u64 / 32) * 2;
        let wbytes = data + scal;
        let so = data.div_ceil(align) * align;
        let stride = (so + scal).div_ceil(align) * align;
        let copies = (pool_bytes / stride).max(1) as usize;
        if stride > pool_bytes {
            println!("   q4 {kdim}×{n}: {} MiB exceeds the pool, skipped", stride >> 20);
            continue;
        }
        // The ceiling at this size: the read kernel over the same bytes (rounded down to 16), rotated over the copies, chained.
        if std::env::var_os("HERBERT_Q4_NOREAD").is_none() {
            let words16 = (wbytes / 16) as u32;
            let rk = read_kernel(words16, gpu.subgroup);
            let rp = Pipeline::new(gpu, &rk)?;
            let mut line = String::new();
            for groups in [64u32, 128, 256, 512, 1024, 2048, 4096] {
                let reps = ((copies * 2).max(16)).min(400) as u32;
                let mut ts = Vec::new();
                for _ in 0..5 {
                    let turn = std::cell::Cell::new(0usize);
                    ts.push(timed(gpu, reps, &|cb| {
                        let i = turn.get();
                        turn.set(i + 1);
                        rp.dispatch(gpu, cb, &[Range::part(pool, (i % copies) as u64 * stride, words16 as u64 * 16), Range::part(sink, 0, 4096 * 256 * 4)], groups)
                    })? / reps as f64);
                }
                ts.sort_by(|a, b| a.total_cmp(b));
                line += &format!(" {groups}: {:.2} µs {:.0} GB/s ·", ts[2] * 1e6, words16 as f64 * 16.0 / ts[2] / 1e9);
            }
            println!("   read {kdim:5}×{n:6} ({:.2} MiB) by groups of 256, chained:{line}", wbytes as f64 / (1u64 << 20) as f64);
            rp.destroy(gpu);
        }
        // copy 0: random weights and scales, the input
        let w: Vec<u8> = (0..data as usize).map(|_| rng.next_bits() as u8).collect();
        let s: Vec<u16> = (0..(scal / 2) as usize).map(|_| crate::core::half16::from_f32(rng.next() * 0.02)).collect();
        let x: Vec<u16> = (0..kdim as usize).map(|_| crate::core::half16::from_f32(rng.next())).collect();
        arena.upload(gpu, pool, 0, &w)?;
        arena.upload(gpu, pool, so, as_bytes(&s))?;
        // the bench's layout: the first variant's that has one (1 or 2)
        let layout = variants.iter().map(|v| v.opt.layout).find(|&l| l != 0).unwrap_or(0);
        let lrow = match layout { 2 => kn::q4_l2_row(kdim as usize), 3 => kn::q4_l3_row(kdim as usize), _ => kn::q4_interleaved_row(kdim as usize) };
        let lbytes = n as u64 * lrow as u64 * 16;
        let lstride = lbytes.div_ceil(align) * align;
        let lcopies = (pool_bytes / lstride).max(1) as usize;
        if let Some(pl) = pool_l {
            let packed = match layout { 2 => kn::q4_interleave2(&w, as_bytes(&s), n as usize, kdim as usize), 3 => kn::q4_interleave3(&w, as_bytes(&s), n as usize, kdim as usize), _ => kn::q4_interleave(&w, as_bytes(&s), n as usize, kdim as usize) };
            arena.upload(gpu, pl, 0, &packed)?;
        }
        arena.upload(gpu, x_buf, 0, as_bytes(&x))?;
        let ranges: Vec<[Range; 4]> = (0..copies)
            .map(|i| {
                let b = i as u64 * stride;
                [Range::part(pool, b, data), Range::part(x_buf, 0, kdim as u64 * 2), Range::part(y_buf, 0, n as u64 * 4), Range::part(pool, b + so, scal)]
            })
            .collect();
        // dot 2's ranges: the quantised input in place of `x`, its scales after the weights' scales.
        let ranges2: Vec<Vec<Range>> = ranges.iter().map(|r| vec![r[0], Range::part(xq_buf, 0, kdim as u64), r[2], r[3], Range::part(xds_buf, 0, kdim as u64 / 32 * 8)]).collect();
        // layout 1: the repacked copies (the scales' binding the same range, unused), plain or with dot 2's input.
        let ranges_l: Vec<Vec<Range>> = match pool_l {
            Some(pl) => (0..lcopies)
                .map(|i| {
                    let wr = Range::part(pl, i as u64 * lstride, lbytes);
                    vec![wr, Range::part(x_buf, 0, kdim as u64 * 2), Range::part(y_buf, 0, n as u64 * 4), wr]
                })
                .collect(),
            None => Vec::new(),
        };
        let ranges_l2: Vec<Vec<Range>> = ranges_l.iter().map(|r| vec![r[0], Range::part(xq_buf, 0, kdim as u64), r[2], r[3], Range::part(xds_buf, 0, kdim as u64 / 32 * 8)]).collect();
        let qk = Pipeline::new(gpu, &kn::q8_input(kdim, gpus_sg(&sgs)))?;
        let qranges = [Range::part(x_buf, 0, kdim as u64 * 2), Range::part(xq_buf, 0, kdim as u64), Range::part(xds_buf, 0, kdim as u64 / 32 * 8)];
        let qgroups = (kdim / 8).div_ceil(128);
        gpu.run_once(|cb| qk.dispatch(gpu, cb, &qranges, qgroups))?;
        // f64 reference on sampled rows
        let kb = kdim as usize / 32;
        let xf: Vec<f64> = x.iter().map(|&h| crate::core::half16::to_f32(h) as f64).collect();
        let sample: Vec<usize> = (0..n as usize).step_by((n as usize / 256).max(1)).chain(std::iter::once(n as usize - 1)).collect();
        let reference = |r: usize| -> (f64, f64) {
            let (mut acc, mut mag) = (0.0f64, 0.0f64);
            for b in 0..kb {
                let sc = crate::core::half16::to_f32(s[r * kb + b]) as f64;
                let blk = &w[(r * kb + b) * 16..(r * kb + b) * 16 + 16];
                for i in 0..4 {
                    let word = u32::from_le_bytes([blk[4 * i], blk[4 * i + 1], blk[4 * i + 2], blk[4 * i + 3]]);
                    for j in 0..8 {
                        let nib = (word >> (4 * j)) & 15;
                        let q = ((nib ^ 8) as i32 - 8) as f64;
                        let e = 8 * i + (j >> 1) + 4 * (j & 1);
                        acc += sc * q * xf[b * 32 + e];
                        mag += (sc * q * xf[b * 32 + e]).abs();
                    }
                }
            }
            (acc, mag)
        };
        let refs: Vec<(f64, f64)> = sample.iter().map(|&r| reference(r)).collect();
        let mut built = Vec::new();
        let mut first_bits: Option<Vec<u32>> = None;
        for v in &variants {
            if !(sgs.contains(&v.sg)) {
                continue;
            }
            let e = kn::matvec_q4_opt(kdim, n, Out::F32, v.sg, v.rows, v.mode, v.opt);
            let p = match Pipeline::new(gpu, &e) {
                Ok(p) => p,
                Err(err) => {
                    println!("   q4 {kdim:5}×{n:6} {:28}: {err}", v.label());
                    continue;
                }
            };
            let g = kn::launch_groups(kn::matvec_q4_groups(n, v.sg, v.rows, v.opt), v.opt);
            let pre_q = v.opt.dot == 2;
            let lay = v.opt.layout != 0;
            let rg = |i: usize| -> &[Range] {
                match (lay, pre_q) {
                    (true, true) => &ranges_l2[i % lcopies],
                    (true, false) => &ranges_l[i % lcopies],
                    (false, true) => &ranges2[i],
                    (false, false) => &ranges[i],
                }
            };
            arena.zero(gpu, y_buf)?;
            gpu.run_once(|cb| p.dispatch(gpu, cb, rg(0), g))?;
            let y: Vec<u32> = arena.download(gpu, y_buf, 0, n as usize * 4)?.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            let mut worst = 0.0f64;
            for (i, &r) in sample.iter().enumerate() {
                let (ex, mag) = refs[i];
                let got = f32::from_bits(y[r]) as f64;
                let err = if got.is_finite() { (got - ex).abs() / mag.max(1e-30) } else { f64::INFINITY };
                worst = worst.max(err);
            }
            let same = match &first_bits {
                None => {
                    first_bits = Some(y.clone());
                    "ref".to_string()
                }
                Some(fb) => {
                    let d = fb.iter().zip(&y).filter(|(a, b)| a != b).count();
                    if d == 0 { "same".into() } else { format!("{d} differ") }
                }
            };
            built.push((v.clone(), p, g, worst, same, Vec::new(), Vec::new(), Vec::new()));
        }
        let reps = ((copies * 2).max(16)).min(400) as u32;
        for _ in 0..5 {
            for (v, p, g, _, _, tb, tu, ta) in built.iter_mut() {
                // alternated: an empty dispatch of another pipeline before each matvec, its own cost taken off below
                let np = &nulls.iter().find(|(s, _)| *s == v.sg).expect("null").1;
                let turn = std::cell::Cell::new(0usize);
                let pre_q = v.opt.dot == 2;
                let lay = v.opt.layout != 0;
            let rg = |i: usize| -> &[Range] {
                match (lay, pre_q) {
                    (true, true) => &ranges_l2[i % lcopies],
                    (true, false) => &ranges_l[i % lcopies],
                    (false, true) => &ranges2[i],
                    (false, false) => &ranges[i],
                }
            };
                // dot 2: the other kernel before is the input's quantisation (what the matvec needs), else an empty one.
                ta.push(timed(gpu, reps, &|cb| {
                    let i = turn.get();
                    turn.set(i + 1);
                    if pre_q {
                        qk.dispatch(gpu, cb, &qranges, qgroups);
                    } else {
                        np.dispatch(gpu, cb, &[Range::part(sink, 0, 1024)], 1);
                    }
                    p.dispatch(gpu, cb, rg(i % copies), *g)
                })? / reps as f64);
                let turn = std::cell::Cell::new(0usize);
                tb.push(timed(gpu, reps, &|cb| {
                    let i = turn.get();
                    turn.set(i + 1);
                    p.dispatch(gpu, cb, rg(i % copies), *g)
                })? / reps as f64);
                let turn = std::cell::Cell::new(0usize);
                tu.push(timed(gpu, reps, &|cb| {
                    let i = turn.get();
                    turn.set(i + 1);
                    p.dispatch_unordered(gpu, cb, rg(i % copies), *g)
                })? / reps as f64);
            }
        }
        for (v, p, g, worst, same, tb, tu, ta) in built.iter_mut() {
            tb.sort_by(|a, b| a.total_cmp(b));
            tu.sort_by(|a, b| a.total_cmp(b));
            ta.sort_by(|a, b| a.total_cmp(b));
            println!(
                "   q4 {kdim:5}×{n:6} {:28} groups {g:6}: chained {:8.2} µs ({:6.1} GB/s), free {:8.2} µs ({:6.1} GB/s), after another kernel {:8.2} µs with it · error ≤ {worst:.2e} · bits {same}",
                v.label(),
                tb[2] * 1e6,
                wbytes as f64 / tb[2] / 1e9,
                tu[2] * 1e6,
                wbytes as f64 / tu[2] / 1e9,
                ta[2] * 1e6,
            );
            p.destroy(gpu);
        }
        qk.destroy(gpu);
    }
    for (_, p) in &nulls {
        p.destroy(gpu);
    }
    arena.destroy(gpu);
    Ok(())
}

/// `--q4token`: the read ceiling of one decode token of Gemma 4 26B-A4B as the engine dispatches its matvecs (`moe.pair`):
/// per layer `qkv`, `o`, the router, the two pairs; then the head; each a pure read (`read_kernel`) of the Q4_0 bytes of that
/// dispatch, chained by barriers, rotated over a pool so nothing comes from the L2. The same bytes once as a single dispatch.
pub fn bench_q4_token(gpu: &Gpu) -> Result<()> {
    let mut arena = Arena::new(gpu)?;
    println!("\n== read ceiling of a 26B decode token on {}", gpu.summary());
    let q4 = |k: u64, n: u64| n * k / 2 + n * (k / 32) * 2;
    let mut sizes: Vec<(String, u64)> = Vec::new();
    for l in 0..30u64 {
        let global = l % 6 == 5;
        let (qkv, o) = if global { (q4(2816, 9216), q4(8192, 2816)) } else { (q4(2816, 8192), q4(4096, 2816)) };
        sizes.push(("qkv".into(), qkv));
        sizes.push(("o".into(), o));
        // HERBERT_TOKEN_CUT=2: [router + MLP gate·up], [experts' gate·up + MLP down], [experts' down]
        if std::env::var("HERBERT_TOKEN_CUT").as_deref() == Ok("2") {
            sizes.push(("router+gu".into(), 2816 * 128 * 2 + q4(2816, 4224)));
            sizes.push(("exgu+down".into(), 8 * q4(2816, 1408) + q4(2112, 2816)));
            sizes.push(("exdown".into(), 8 * q4(704, 2816)));
        } else {
            sizes.push(("router".into(), 2816 * 128 * 2));
            sizes.push(("pairA".into(), q4(2816, 4224) + 8 * q4(2816, 1408)));
            sizes.push(("pairB".into(), q4(2112, 2816) + 8 * q4(704, 2816)));
        }
    }
    sizes.push(("head".into(), q4(2816, 262144)));
    let total: u64 = sizes.iter().map(|s| s.1).sum();
    let pool_bytes: u64 = 1536 << 20;
    let pool = arena.alloc(gpu, pool_bytes, Place::Device)?;
    arena.zero(gpu, pool)?;
    let sink = arena.alloc(gpu, 4096 * 256 * 4, Place::Device)?;
    let align = gpu.props.limits.min_storage_buffer_offset_alignment.max(256);
    for groups in [256u32, 512, 1024, 2048, 4096] {
        let mut pipes: std::collections::HashMap<u64, Pipeline> = std::collections::HashMap::new();
        for (_, b) in &sizes {
            let w = b / 16;
            if !pipes.contains_key(&w) {
                pipes.insert(w, Pipeline::new(gpu, &read_kernel(w as u32, gpu.subgroup))?);
            }
        }
        let mut ts = Vec::new();
        for _ in 0..5 {
            let off = std::cell::Cell::new(0u64);
            let t = timed(gpu, 1, &|cb| {
                for (_, b) in &sizes {
                    let w = b / 16;
                    let mut o = off.get();
                    if o + w * 16 > pool_bytes {
                        o = 0;
                    }
                    let g = if w * 16 > (64 << 20) { 1024 } else { groups };
                    pipes[&w].dispatch(gpu, cb, &[Range::part(pool, o, w * 16), Range::part(sink, 0, 4096 * 256 * 4)], g);
                    off.set((o + w * 16).div_ceil(align) * align);
                }
            })?;
            ts.push(t);
        }
        ts.sort_by(|a, b| a.total_cmp(b));
        println!("   {} dispatchs, {:.1} MB, groups {groups} (the head 1024): {:.3} ms a token, {:.1} GB/s", sizes.len(), total as f64 / 1e6, ts[2] * 1e3, total as f64 / ts[2] / 1e9);
        for p in pipes.values() {
            p.destroy(gpu);
        }
    }
    // the same bytes in one dispatch
    let w = (total / 16).min(pool_bytes / 16);
    let p = Pipeline::new(gpu, &read_kernel(w as u32, gpu.subgroup))?;
    let mut ts = Vec::new();
    for _ in 0..5 {
        ts.push(timed(gpu, 1, &|cb| p.dispatch(gpu, cb, &[Range::part(pool, 0, w * 16), Range::part(sink, 0, 4096 * 256 * 4)], 1024))?);
    }
    ts.sort_by(|a, b| a.total_cmp(b));
    println!("   one dispatch of {:.1} MB: {:.3} ms, {:.1} GB/s", (w * 16) as f64 / 1e6, ts[2] * 1e3, (w * 16) as f64 / ts[2] / 1e9);
    p.destroy(gpu);
    arena.destroy(gpu);
    Ok(())
}

/// A global barrier of `groups` workgroups inside one dispatch (all resident): every invocation done with the stage, the
/// group's first invocation adds 1 to `cnt[0]` (device scope, acquire-release) then spins until it reaches `(stage + 1) ·
/// groups`, at most `limit` turns (a turn past it counted in `cnt[1]`: the barrier failed, the timing is void).
pub(crate) fn grid_sync(k: &mut Kernel, cnt: crate::spv::Buf, stage: rspirv::spirv::Word, groups: u32, limit: u32) {
    k.barrier();
    let lid = k.local_id();
    let z = k.u(0);
    let lead = k.ieq(lid, z);
    k.if_(lead, |k| {
        let one = k.u(1);
        let z = k.u(0);
        k.atomic_add_dev(cnt, z, one);
        let s1 = k.iadd(stage, one);
        let gc = k.u(groups);
        let target = k.imul(s1, gc);
        let turns = k.spin_until_ge(cnt, z, target, limit);
        let lim = k.u(limit);
        // limit turns taken: the wait gave up
        let bad = k.ieq(turns, lim);
        k.if_(bad, |k| {
            let one = k.u(1);
            k.atomic_add_dev(cnt, one, one);
        });
    });
    k.barrier();
}

/// The read of [`bench_q4_token`] in one dispatch: `nseg` segments (`table`: offset and length in `uvec4`s), each read by the
/// `groups` workgroups at a grid stride, a global barrier after each when `sync`. Bindings `pool, sink, table, cnt`.
fn read_seq_kernel(nseg: u32, groups: u32, sync: bool, sg: u32) -> crate::vk::types::Emitted {
    let mut k = Kernel::new(256, sg);
    let pool = k.buffer(0, Elem::UVec4);
    let sink = k.buffer(1, Elem::U32);
    let table = k.buffer(2, Elem::U32);
    let cnt = k.buffer(3, Elem::U32);
    let gid = k.global_id();
    let zero = k.u(0);
    let acc = k.var_u32(zero);
    let (s0, ns, one) = (k.u(0), k.u(nseg), k.u(1));
    k.for_(s0, ns, one, |k, s| {
        let two = k.u(2);
        let a = k.imul(s, two);
        let off = k.ld(table, a);
        let one = k.u(1);
        let b = k.iadd(a, one);
        let len = k.ld(table, b);
        let stride = k.u(groups * 256);
        k.for_(gid, len, stride, |k, i| {
            let at = k.iadd(off, i);
            let v = k.ld(pool, at);
            let mut x = k.get(acc);
            for c in 0..4 {
                let w = k.comp(v, c);
                x = k.iadd(x, w);
            }
            k.set(acc, x);
        });
        if sync {
            grid_sync(k, cnt, s, groups, 1 << 20);
        }
    });
    let a = k.get(acc);
    k.st(sink, gid, a);
    crate::vk::types::Emitted { name: format!("read_seq_{nseg}_{groups}_{}_sg{sg}", sync as u32), words: k.finish(), bindings: 4, subgroup: sg, texel: 0 }
}

/// `--q4seq`: the token of [`bench_q4_token`] read in ONE dispatch, its segments separated by global barriers (or not): what
/// a single persistent decode kernel could read at.
pub fn bench_q4_seq(gpu: &Gpu) -> Result<()> {
    let mut arena = Arena::new(gpu)?;
    println!("\n== a 26B decode token's reads in one dispatch, global barriers between them, on {}", gpu.summary());
    let q4 = |k: u64, n: u64| n * k / 2 + n * (k / 32) * 2;
    let mut sizes: Vec<u64> = Vec::new();
    for l in 0..30u64 {
        let global = l % 6 == 5;
        let (qkv, o) = if global { (q4(2816, 9216), q4(8192, 2816)) } else { (q4(2816, 8192), q4(4096, 2816)) };
        sizes.extend([qkv, o, 2816 * 128 * 2, q4(2816, 4224) + 8 * q4(2816, 1408), q4(2112, 2816) + 8 * q4(704, 2816)]);
    }
    sizes.push(q4(2816, 262144));
    let total: u64 = sizes.iter().sum();
    let pool_bytes: u64 = 1536 << 20;
    let pool = arena.alloc(gpu, pool_bytes, Place::Device)?;
    arena.zero(gpu, pool)?;
    let mut table: Vec<u32> = Vec::new();
    let mut off = 0u64;
    for &b in &sizes {
        let w = b / 16;
        if (off + w) * 16 > pool_bytes {
            off = 0;
        }
        table.extend([off as u32, w as u32]);
        off = (off + w).next_multiple_of(16);
    }
    let tbl = arena.alloc_with(gpu, as_bytes(&table), Place::Device)?;
    let cnt = arena.alloc(gpu, 256, Place::Device)?;
    let sink = arena.alloc(gpu, 1024 * 256 * 4, Place::Device)?;
    let nseg = sizes.len() as u32;
    for groups in [64u32, 128, 256] {
        for sync in [false, true] {
            let e = read_seq_kernel(nseg, groups, sync, gpu.subgroup);
            crate::spv::dump(std::env::var_os("HERBERT_SEQ_DUMP").as_deref().map(std::path::Path::new), &e.name, &e.words);
            let p = Pipeline::new(gpu, &e)?;
            let mut ts = Vec::new();
            let mut fails = 0u32;
            for _ in 0..5 {
                arena.zero(gpu, cnt)?;
                ts.push(timed(gpu, 1, &|cb| p.dispatch(gpu, cb, &[Range::whole(pool), Range::part(sink, 0, groups as u64 * 1024), Range::whole(tbl), Range::whole(cnt)], groups))?);
                let c: Vec<u32> = arena.download(gpu, cnt, 0, 8)?.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                fails += c[1];
                if sync && c[0] != nseg * groups {
                    println!("   groups {groups}: the counter ends at {} for {}", c[0], nseg * groups);
                }
            }
            ts.sort_by(|a, b| a.total_cmp(b));
            println!(
                "   {nseg} segments, {:.1} MB, one dispatch of {groups} groups of 256, {}: {:.3} ms a token, {:.1} GB/s{}",
                total as f64 / 1e6,
                if sync { "a global barrier after each segment" } else { "no barrier" },
                ts[2] * 1e3,
                total as f64 / ts[2] / 1e9,
                if fails > 0 { format!(" · {fails} barrier waits past the limit: VOID") } else { String::new() }
            );
            p.destroy(gpu);
        }
    }
    arena.destroy(gpu);
    Ok(())
}

/// The kernels of `--q4seq`, for spirv-val (no device).
pub fn emit_q4_seq(dir: &std::path::Path, sg: u32) {
    for groups in [64u32, 128] {
        for sync in [false, true] {
            let e = read_seq_kernel(151, groups, sync, sg);
            crate::spv::dump(Some(dir), &e.name, &e.words);
        }
    }
}

/// Isolated controls for Qwen3.6. Match the distinct active experts of a
/// histogram, read every weight word and its scale exactly once per launch.
/// The checksum is observable and every source element contributes.
fn q36_reads(kd: u32,n:u32) -> super::types::Emitted {
    let mut k=Kernel::new(256,32);
    let list=k.buffer(0,Elem::U32);
    let w=k.buffer(1,Elem::UVec4);
    let d=k.buffer(2,Elem::U16);
    let out=k.buffer(3,Elem::U32);
    let g=k.flat_group();
    let groups=k.u(n*kd/(32*256*8));
    let rank=k.udiv(g,groups);
    let expert=k.ld(list,rank);
    let offset=k.umod(g,groups);
    let start=k.imul(expert,groups);
    let ix=k.iadd(start,offset);
    let step=k.u(256*8);
    let ix=k.imul(ix,step);
    let lane=k.local_id();
    let base=k.iadd(ix,lane);
    let mut sum=k.u(0);
    for j in 0..8 {
        let c=k.u(256*j);
        let at=k.iadd(base,c);
        let x=k.ld(w,at);
        let s=k.ld(d,at);
        sum=k.iadd(sum,s);
        for part in 0..4{
            let y=k.comp(x,part);
            sum=k.iadd(sum,y);
        }
    }
    let id=k.global_id();
    k.st(out,id,sum);
    kn::done(format!("q36_reads_{kd}x{n}"),k,4)
}

pub fn q36_replay(gpu:&Gpu,path:&std::path::Path,hist:std::collections::BTreeMap<String,Vec<u32>>)->Result<()> {
    use super::prefill as pf;
    use crate::core::half16::{from_f32,to_f32};
    let cache=super::q4cache::Q4Cache::open(path,"3e2819747f169e42")?.map_err(HerbertError::Backend)?;
    let mut rng=Rng(0xd234_9e35_4fed_87ac);
    let reps=std::env::var("REPEAT").ok().and_then(|x| x.parse().ok()).unwrap_or(11);
    println!("pattern,role,active,tiles,variant,groups,median_us,min_us,unique_GBs,different,max_abs,cpu_max_abs");
    for (pattern,counts) in hist {
        let layer=pattern.parse::<u32>().unwrap_or(32);
        assert!(counts.len()==256 && counts.iter().sum::<u32>()==2048);
        let mut table=vec![0u32;3*256];
        let mut active=Vec::new();
        let mut off=0;
        for (i,&c) in counts.iter().enumerate(){
            table[i]=off;
            table[256+i]=c;
            if c>0 {active.push(i as u32);}
            for j in 0..c.div_ceil(16){
                table.push(i as u32);
                table.push(j);
            }
            table[512+i]=(table.len() as u32-768)/2;
            off+=c;
        }
        let tiles=table[767];
        for (role,kd,n) in [("gate_up",2048u32,1024u32),("down",512,2048)]{
            let (ku,nu)=(kd as usize,n as usize);
            let mut arena=Arena::new(gpu)?;
            let (raw,so,_,_)=cache.get(&format!("{layer}.experts.{role}"),256*nu,ku).expect("Qwen3.6 matrix");
            let packed=super::q36_wmma::pack(raw,so as usize,256*nu,ku);
            let x:Vec<u16>=(0..2048*ku).map(|_|from_f32(rng.next())).collect();
            let mut st=vec![0u32;64];
            st[super::types::STATE_ROWS as usize]=256;
            let state=arena.alloc_with(gpu,as_bytes(&st),Place::Device)?;
            let input=arena.alloc_with(gpu,as_bytes(&x),Place::Device)?;
            let output=arena.alloc(gpu,(2048*nu*2) as u64,Place::Device)?;
            let list=arena.alloc_with(gpu,as_bytes(&active),Place::Device)?;
            let seg=arena.alloc_with(gpu,as_bytes(&table),Place::Device)?;
            let w=arena.alloc_with(gpu,raw,Place::Device)?;
            let wp=arena.alloc_with(gpu,&packed,Place::Device)?;
            let reads=n*kd/(32*256*8)*active.len() as u32;
            let sink=arena.alloc(gpu,(reads*256*4) as u64,Place::Device)?;
            let traffic=active.len() as f64*nu as f64*ku as f64*18./32.;
            let mut reference:Vec<u8>=Vec::new();
            let ablate = std::env::var_os("Q36_ABLATE").is_some();
            let (wt, wr) = if ablate {
                let t = super::q36_wmma::pack_mode(raw, so as usize, 256*nu, ku, false);
                let mut r = raw.to_vec();
                for word in r[..256*nu*ku/2].chunks_exact_mut(4) {
                    let x = u32::from_le_bytes(word[..].try_into().unwrap());
                    word.copy_from_slice(&super::q36_wmma::permute(x).to_le_bytes());
                }
                (arena.alloc_with(gpu, &t, Place::Device)?, arena.alloc_with(gpu, &r, Place::Device)?)
            } else { (w, w) };
            let cases: &[u32] = if ablate {
                &[99,0,1,41,11,51,2,52,12,42,44,14,54,4,98]
            } else { &[99,0,1,2,4,8,11,12,14,18,98] };
            let mut family: [Option<Vec<u8>>; 2] = [None, None];
            for &v in cases {
                let mut groups=reads;
                let b=match v / 10 { 1=>wp, 4=>wt, 5=>wr, _=>w };
                let data=Range::part(b,0,so);
                let scale=Range::part(b,so,b.size-so);
                let mut binds=vec![Range::whole(state),data,Range::whole(input),Range::whole(output),scale,Range::whole(seg)];
                let em=if v>=98{
                    binds=vec![Range::whole(list),data,scale,Range::whole(sink)];
                    q36_reads(kd,n)
                }else if v==0{
                    let t=pf::CoopTile{mt:16,nt:16,kt:16,sgm:1,sgn:2,tm:1,tn:2,stage:2,workgroup:false,tensor:false,direct:false};
                    groups=(2048/16+255)*(n/64);
                    pf::gemm_coop_q4_schedule(kd,n,Out::Bf16,32,t,256,false,0,1,true,true)
                }else{
                    groups=(2048/16+255)*(n/(16*(v%10)));
                    super::q36_wmma::experts_layout(kd,n,256,v%10,matches!(v/10,1|4),matches!(v/10,1|5))
                };
                let p=Pipeline::new(gpu,&em)?;
                let mut tms=vec![];
                for run in 0..reps+2{
                    let t=timed(gpu,1,&|cb|p.dispatch(gpu,cb,&binds,groups))?;
                    if run>=2{tms.push(t*1e6);}
                }
                tms.sort_by(f64::total_cmp);
                let us=tms[tms.len()/2];
                let (mut diff,mut max,mut cpu)=(0,0f32,0f32);
                if v<98 {
                    let y=arena.download_staged(gpu,output,0,2048*nu*2)?;
                    let cvt=|s:&[u8],i:usize|to_f32(u16::from_le_bytes([s[2*i],s[2*i+1]]));
                    if reference.is_empty(){reference=y.clone();}
                    if ablate && v != 0 {
                        let group = matches!(v/10,1|5) as usize;
                        if let Some(first) = &family[group] {
                            assert!(first == &y, "ordering-only change in {pattern}/{role}, variant {v}");
                        } else { family[group] = Some(y.clone()); }
                    }
                    for j in 0..2048*nu {
                        let a=cvt(&reference,j);
                        let b=cvt(&y,j);
                        assert!(a.is_finite() && b.is_finite());
                        diff+=(a!=b) as u32;
                        max=max.max((a-b).abs());
                    }
                    // Independent CPU spot checks include first and last rows of
                    // each segment, every column tile and every raw nibble.
                    for &id in &active {
                        let e=id as usize;
                        for row in [table[e],table[e]+counts[e]-1] {
                            let col=(e*277+row as usize*3)%nu;
                            let wrow=(e*nu+col)*ku;
                            let mut value=0f64;
                            for i in 0..ku {
                                let byte=raw[wrow/2+(i/8)*4+i%4];
                                let val=(((byte>>(4*(i/4%2)))&15)^8) as i32-8;
                                let scale=cvt(raw,so as usize/2+(wrow+i)/32);
                                let w=to_f32(from_f32(val as f32*scale));
                                value+=w as f64*to_f32(x[row as usize*ku+i]) as f64;
                            }
                            cpu=cpu.max((value as f32-cvt(&y,row as usize*nu+col)).abs());
                        }
                    }
                }
                println!("{pattern},{role},{},{tiles},{v},{groups},{us:.3},{:.3},{:.3},{diff},{max:.8},{cpu:.8}",active.len(),tms[0],traffic/(us*1e3));
                p.destroy(gpu);
            }
            arena.destroy(gpu);
        }
    }
    Ok(())
}
