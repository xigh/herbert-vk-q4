//! The Vulkan device: instance, physical device chosen by name, logical device
//! with the features the emitted kernels use, one compute queue.
//!
//! What enters: a device selector (`nvidia`, `amd`, `intel`, or an index in the
//! enumeration) and an optional subgroup size. What comes out: a [`Gpu`] that
//! creates buffers and pipelines, records and submits command buffers.
//!
//! Choices, and why:
//! - a software device (`CPU` type, llvmpipe/lavapipe) is refused: it would
//!   measure the CPU while calling itself a GPU (rule of 2026-05-21);
//! - the subgroup size is chosen once and **required** by every pipeline
//!   (`requiredSubgroupSize` + `REQUIRE_FULL_SUBGROUPS`): the emitter writes
//!   kernels for that size and nothing else — 32 on NVIDIA, 64 on AMD (RADV
//!   wave64), the largest offered elsewhere unless `--subgroup` says otherwise;
//! - every submission waits on a fence, not on `queue_wait_idle`;
//! - descriptors are pushed (`VK_KHR_push_descriptor`): no pool, no set to free.

use crate::core::error::{HerbertError, Result};
use super::ext::{self, Bfloat16Features, Coopmat2Features};
use ash::{khr, vk};
use std::ffi::CStr;

pub const VENDOR_NVIDIA: u32 = 0x10de;
pub const VENDOR_AMD: u32 = 0x1002;
pub const VENDOR_INTEL: u32 = 0x8086;

/// Set when a Vulkan call returned `ERROR_DEVICE_LOST` ([`device_lost`]).
static DEVICE_LOST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a Vulkan call of the process returned `ERROR_DEVICE_LOST` (Windows' TDR, a driver's watchdog): the logical device
/// is gone and every later submission fails too; a server exits on it so that its supervisor starts it again.
pub fn device_lost() -> bool {
    DEVICE_LOST.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn vk_err(what: &str) -> impl Fn(vk::Result) -> HerbertError + '_ {
    move |e| {
        if e == vk::Result::ERROR_DEVICE_LOST {
            DEVICE_LOST.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        HerbertError::Backend(format!("{what}: {e:?}"))
    }
}

pub fn vendor_name(id: u32) -> &'static str {
    match id {
        VENDOR_NVIDIA => "NVIDIA",
        VENDOR_AMD => "AMD",
        VENDOR_INTEL => "Intel",
        _ => "other",
    }
}

pub fn cstr(raw: &[std::ffi::c_char]) -> String {
    // SAFETY: Vulkan fills these arrays with a NUL-terminated string.
    unsafe { CStr::from_ptr(raw.as_ptr()) }.to_string_lossy().into_owned()
}

/// Is this physical device a software rasterizer?
pub fn is_software(p: &vk::PhysicalDeviceProperties) -> bool {
    let name = cstr(&p.device_name).to_lowercase();
    p.device_type == vk::PhysicalDeviceType::CPU || name.contains("llvmpipe") || name.contains("lavapipe")
}

/// Pick a physical device. `None` = the first discrete GPU, else the first
/// hardware one.
pub fn select_device(instance: &ash::Instance, selector: Option<&str>) -> Result<vk::PhysicalDevice> {
    let devices = unsafe { instance.enumerate_physical_devices() }.map_err(vk_err("enumerate_physical_devices"))?;
    let hardware: Vec<(usize, vk::PhysicalDevice, vk::PhysicalDeviceProperties)> = devices
        .iter()
        .enumerate()
        .map(|(i, &pd)| (i, pd, unsafe { instance.get_physical_device_properties(pd) }))
        .filter(|(_, _, p)| !is_software(p))
        .collect();
    let found = match selector {
        None => hardware
            .iter()
            .find(|(_, _, p)| p.device_type == vk::PhysicalDeviceType::DISCRETE_GPU)
            .or_else(|| hardware.first()),
        Some(s) => {
            let vendor = match s.to_lowercase().as_str() {
                "nvidia" | "nv" => Some(VENDOR_NVIDIA),
                "amd" | "radv" => Some(VENDOR_AMD),
                "intel" | "anv" => Some(VENDOR_INTEL),
                _ => None,
            };
            let s_low = s.to_lowercase();
            let by_name = || hardware.iter().find(|(_, _, p)| cstr(&p.device_name).to_lowercase().contains(&s_low));
            match (vendor, s.parse::<usize>()) {
                (Some(v), _) => hardware.iter().find(|(_, _, p)| p.vendor_id == v),
                // A number names an index, or else a part of the name ("9060" for an RX 9060 XT).
                (None, Ok(index)) => hardware.iter().find(|(i, _, _)| *i == index).or_else(by_name),
                (None, Err(_)) => by_name(),
            }
        }
    };
    found.map(|(_, pd, _)| *pd).ok_or_else(|| {
        let list: Vec<String> = hardware.iter().map(|(i, _, p)| format!("{i}: {}", cstr(&p.device_name))).collect();
        HerbertError::Backend(format!("no hardware Vulkan device matches {selector:?} (devices: {})", list.join(", ")))
    })
}

pub struct Gpu {
    /// The buffer views of the uniform texel buffers bound so far, by (buffer, offset, size, format) (`Pipeline::dispatch`).
    pub texel_views: std::sync::Mutex<std::collections::HashMap<(vk::Buffer, u64, u64, i32), vk::BufferView>>,
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub physical: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub queue_family: u32,
    pub pool: vk::CommandPool,
    pub fence: vk::Fence,
    pub push: khr::push_descriptor::Device,
    /// `HERBERT_VK_STATS` set and `VK_KHR_pipeline_executable_properties` offered: every pipeline is created with its
    /// statistics captured, printed by [`super::pipeline::Pipeline::new`] (measurement: registers, spills, instructions).
    pub exec_props: Option<khr::pipeline_executable_properties::Device>,
    pub props: vk::PhysicalDeviceProperties,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    /// The default subgroup size of the kernels (each `Emitted` may carry another).
    pub subgroup: u32,
    pub min_subgroup: u32,
    pub max_subgroup: u32,
    pub max_workgroup_subgroups: u32,
    /// Pipelines require their subgroup size explicitly; false when the size is
    /// fixed and the driver does not accept the requirement.
    pub require_subgroup: bool,
    /// `VK_KHR_cooperative_matrix` enabled.
    pub coopmat: bool,
    /// Cooperative matrices of the engine's 16-bit format enabled: bf16
    /// (`VK_KHR_shader_bfloat16`), or f16 (`shaderFloat16`) with the `f16` feature.
    pub coop16: bool,
    /// `shaderFloat16` enabled (feature `f16`): f16 arithmetic in the kernels.
    pub float16: bool,
    /// `VK_NV_cooperative_matrix2` enabled, with workgroup scope, flexible
    /// dimensions and tensor addressing.
    pub coopmat2: bool,
    /// `VK_EXT_memory_budget`: the OS's budget for this process per heap ([`Gpu::memory_budget`]).
    pub mem_budget: bool,
    /// The subgroup-scope `M × N × K` tiles of 16-bit · 16-bit → f32 the driver
    /// offers, in the engine's format (bf16, or f16 with the `f16` feature).
    pub coopmat_half_tiles: Vec<(u32, u32, u32)>,
    /// f16 × f16 → f16 matrices of 16 × 16 × 16 at subgroup scope (the f16 accumulate).
    pub coopmat_f16acc: bool,
    /// The subgroup-scope `M × N × K` tiles of bf16 · bf16 → f32 the driver offers, whatever the build's 16-bit format
    /// (`VK_KHR_shader_bfloat16` with its cooperative matrices is enabled whenever the device has it; Olala's bf16 GEMMs).
    pub coopmat_bf16_tiles: Vec<(u32, u32, u32)>,
    /// `shaderInt8` and `storageBuffer8BitAccess` enabled (the int8 prefill GEMM).
    pub int8: bool,
    /// The int8 tile of the KHR GEMMs, rows × K of an s8 · s8 → s32 subgroup-scope matrix 16 columns wide: 16 × 32 (NVIDIA),
    /// 16 × 16 (RADV), 8 × 32 (ANV, Xe2); `None` when the device offers none of them.
    pub int8_tile: Option<(u32, u32)>,
    /// Whether the device was created with Vulkan's `vulkanMemoryModel`.
    pub memory_model: bool,
    pub bf16_matrix_16: bool,
    /// `shaderIntegerDotProduct` (Vulkan 1.3) enabled when the device offers it: `OpSDot` and kin ([`crate::spv::Kernel::sdot4x8`]).
    pub int_dot: bool,
    /// A transfer-only queue (the DMA engines), when the device has a family of one: copies that run beside the compute
    /// queue's kernels.
    pub xfer: Option<Xfer>,
    /// `timelineSemaphore` enabled (Vulkan 1.2): the streamed decode orders its copies and kernels across the two queues.
    pub timeline: bool,
    /// The valid bits of the queue's timestamps (36 on ANV: the counter wraps every hour at 52 ns).
    pub stamp_bits: u32,
    pub name: String,
}

impl Gpu {
    /// Open the selected device. `subgroup` forces the subgroup size.
    pub fn open(selector: Option<&str>, subgroup: Option<u32>) -> Result<Gpu> {
        let entry = unsafe { ash::Entry::load() }.map_err(|e| HerbertError::Backend(format!("cannot load Vulkan: {e}")))?;
        let app = vk::ApplicationInfo::default().application_name(c"herbert-vk-bf16").api_version(vk::make_api_version(0, 1, 3, 0));
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }
            .map_err(vk_err("create_instance"))?;
        let physical = select_device(&instance, selector)?;
        let props = unsafe { instance.get_physical_device_properties(physical) };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical) };
        let name = cstr(&props.device_name);
        if vk::api_version_minor(props.api_version) < 3 && vk::api_version_major(props.api_version) == 1 {
            return Err(HerbertError::Backend(format!("{name}: Vulkan 1.3 is required")));
        }

        // The default subgroup size of the kernels; each pipeline requires its own.
        let mut sg_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg_props);
        unsafe { instance.get_physical_device_properties2(physical, &mut props2) };
        let (min_sg, max_sg) = (sg_props.min_subgroup_size, sg_props.max_subgroup_size);
        let chosen = match subgroup {
            Some(s) => s,
            None => {
                let preferred = if props.vendor_id == VENDOR_AMD { 64 } else { 32 };
                if (min_sg..=max_sg).contains(&preferred) {
                    preferred
                } else {
                    max_sg
                }
            }
        };
        if !(min_sg..=max_sg).contains(&chosen) || !chosen.is_power_of_two() {
            return Err(HerbertError::Backend(format!("{name}: subgroup {chosen} outside {min_sg}..={max_sg}")));
        }
        // A device whose compute stage cannot require a size is accepted only
        // when its size is fixed (RADV on Renoir/Cezanne: 64, nothing else).
        let require_subgroup = sg_props.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
        if !require_subgroup && min_sg != max_sg {
            return Err(HerbertError::Backend(format!(
                "{name}: the compute stage cannot require a subgroup size and the size varies ({min_sg}..={max_sg})"
            )));
        }

        // Features the kernels use: 16-bit storage (bf16 stored one by one),
        // Int16, subgroup size control with full subgroups.
        let exts = unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap_or_default();
        let has = |n: &str| exts.iter().any(|e| cstr(&e.extension_name) == n);
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut fcm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut fbf = Bfloat16Features::default();
        let mut fcm2 = Coopmat2Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
        if has(ext::EXT_COOPMAT) {
            f2 = f2.push_next(&mut fcm);
        }
        // SAFETY: both structs live until the query returns.
        unsafe {
            if has(ext::EXT_BFLOAT16) {
                ext::chain(&mut f2.p_next, &mut fbf);
            }
            if has(ext::EXT_COOPMAT2) {
                ext::chain(&mut f2.p_next, &mut fcm2);
            }
            instance.get_physical_device_features2(physical, &mut f2);
        }
        let base = f2.features;
        // HERBERT_VK_COOPMAT=0: the cooperative matrices left unused even where the device offers them (Intel's recent Windows
        // drivers lose the device under them during long prefills: llama.cpp #20554, IGCIT #1330 and #1487).
        let coopmat_off = std::env::var("HERBERT_VK_COOPMAT").is_ok_and(|v| v == "0");
        let coopmat = !coopmat_off && has(ext::EXT_COOPMAT) && fcm.cooperative_matrix == vk::TRUE;
        if coopmat_off && has(ext::EXT_COOPMAT) && fcm.cooperative_matrix == vk::TRUE {
            eprintln!("[vulkan] {name}: HERBERT_VK_COOPMAT=0, the cooperative matrices of the device are not used");
        }
        let f16 = crate::core::half16::F16;
        let bf16_dev = coopmat && fbf.shader_bfloat16_type == vk::TRUE && fbf.shader_bfloat16_cooperative_matrix == vk::TRUE;
        let bf16 = !f16 && bf16_dev;
        let coop_f16 = f16 && coopmat && f12.shader_float16 == vk::TRUE;
        let coop16 = bf16 || coop_f16;
        let mut bf16_matrix_16 = false;
        let float16 = f16 && f12.shader_float16 == vk::TRUE;
        let coopmat2 = coopmat
            && fcm2.workgroup_scope == vk::TRUE
            && fcm2.flexible_dimensions == vk::TRUE
            && fcm2.tensor_addressing == vk::TRUE;
        let memory_model = f12.vulkan_memory_model == vk::TRUE;
        let mut coopmat_half_tiles = Vec::new();
        let mut coopmat_f16acc = false;
        if coop16 {
            let coop = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
            for c in unsafe { coop.get_physical_device_cooperative_matrix_properties(physical) }.unwrap_or_default() {
                let half = if f16 { vk::ComponentTypeKHR::FLOAT16 } else { vk::ComponentTypeKHR::from_raw(1_000_141_000) };
                if c.a_type == half && c.b_type == half && c.c_type == vk::ComponentTypeKHR::FLOAT32 && c.scope == vk::ScopeKHR::SUBGROUP {
                    coopmat_half_tiles.push((c.m_size, c.n_size, c.k_size));
                }
                if c.a_type == vk::ComponentTypeKHR::FLOAT16
                    && c.b_type == vk::ComponentTypeKHR::FLOAT16
                    && c.c_type == vk::ComponentTypeKHR::FLOAT16
                    && c.scope == vk::ScopeKHR::SUBGROUP
                    && (c.m_size, c.n_size, c.k_size) == (16, 16, 16)
                {
                    coopmat_f16acc = true;
                }
            }
        }
        let mut coopmat_bf16_tiles = Vec::new();
        if bf16_dev {
            let coop = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
            for c in unsafe { coop.get_physical_device_cooperative_matrix_properties(physical) }.unwrap_or_default() {
                let b = vk::ComponentTypeKHR::from_raw(1_000_141_000);
                if c.a_type == b && c.b_type == b && c.c_type == vk::ComponentTypeKHR::FLOAT32 && c.scope == vk::ScopeKHR::SUBGROUP {
                    if c.result_type == vk::ComponentTypeKHR::FLOAT32 && (c.m_size, c.n_size, c.k_size) == (16, 16, 16) {
                        bf16_matrix_16 = true;
                    }
                    coopmat_bf16_tiles.push((c.m_size, c.n_size, c.k_size));
                }
            }
        }
        let mut int8_tiles = Vec::new();
        if coopmat {
            let coop = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
            for c in unsafe { coop.get_physical_device_cooperative_matrix_properties(physical) }.unwrap_or_default() {
                let s8 = vk::ComponentTypeKHR::SINT8;
                if c.a_type == s8 && c.b_type == s8 && c.c_type == vk::ComponentTypeKHR::SINT32 && c.scope == vk::ScopeKHR::SUBGROUP && c.n_size == 16 {
                    int8_tiles.push((c.m_size, c.k_size));
                }
            }
        }
        let int8_tile = [(16, 32), (16, 16), (8, 32)].into_iter().find(|t| int8_tiles.contains(t));
        let missing: Vec<&str> = [
            (f11.storage_buffer16_bit_access, "storageBuffer16BitAccess"),
            (base.shader_int16, "shaderInt16"),
            (f13.subgroup_size_control, "subgroupSizeControl"),
            (f13.compute_full_subgroups, "computeFullSubgroups"),
        ]
        .iter()
        .filter(|(on, _)| *on == vk::FALSE)
        .map(|(_, n)| *n)
        .collect();
        if !missing.is_empty() {
            return Err(HerbertError::Backend(format!("{name}: missing features {}", missing.join(", "))));
        }

        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        // A compute-only family when there is one, else the first with compute.
        let queue_family = families
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE) && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .or_else(|| families.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)))
            .ok_or_else(|| HerbertError::Backend(format!("{name}: no compute queue")))? as u32;
        let stamp_bits = families[queue_family as usize].timestamp_valid_bits;

        // A transfer-only family (neither compute nor graphics: the DMA engines), its first queue beside the compute one.
        let xfer_family = families
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::TRANSFER) && !q.queue_flags.intersects(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS) && q.queue_count > 0)
            .map(|f| f as u32);
        let prio = [1.0f32];
        let mut queues = vec![vk::DeviceQueueCreateInfo::default().queue_family_index(queue_family).queue_priorities(&prio)];
        if let Some(f) = xfer_family {
            queues.push(vk::DeviceQueueCreateInfo::default().queue_family_index(f).queue_priorities(&prio));
        }
        let mut extensions = vec![khr::push_descriptor::NAME.as_ptr()];
        if coopmat {
            extensions.push(c"VK_KHR_cooperative_matrix".as_ptr());
        }
        if bf16_dev {
            extensions.push(c"VK_KHR_shader_bfloat16".as_ptr());
        }
        if coopmat2 {
            extensions.push(c"VK_NV_cooperative_matrix2".as_ptr());
        }
        let exec_stats = std::env::var_os("HERBERT_VK_STATS").is_some() && has("VK_KHR_pipeline_executable_properties");
        if exec_stats {
            extensions.push(c"VK_KHR_pipeline_executable_properties".as_ptr());
        }
        let mem_budget = has("VK_EXT_memory_budget");
        if mem_budget {
            extensions.push(c"VK_EXT_memory_budget".as_ptr());
        }
        let int8 = f12.shader_int8 == vk::TRUE && f12.storage_buffer8_bit_access == vk::TRUE;
        let timeline = f12.timeline_semaphore == vk::TRUE;
        // `HERBERT_VK_BC=1` (probe `--bc4`): the BC texture formats, where the device has them.
        let bc = std::env::var("HERBERT_VK_BC").map(|v| v.trim() == "1").unwrap_or(false) && base.texture_compression_bc == vk::TRUE;
        let features = vk::PhysicalDeviceFeatures::default().shader_int16(true).texture_compression_bc(bc);
        let mut e11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
        let mut e12 = vk::PhysicalDeviceVulkan12Features::default()
            .shader_float16(float16)
            .shader_int8(int8)
            .timeline_semaphore(timeline)
            .storage_buffer8_bit_access(int8)
            .vulkan_memory_model(memory_model)
            .vulkan_memory_model_device_scope(memory_model && f12.vulkan_memory_model_device_scope == vk::TRUE);
        // The integer dot product of packed bytes (the Q4 matvec's `q4.dot`), where the device has it.
        let int_dot = f13.shader_integer_dot_product == vk::TRUE;
        let mut e13 = vk::PhysicalDeviceVulkan13Features::default().subgroup_size_control(true).compute_full_subgroups(true).shader_integer_dot_product(int_dot);
        let mut ecm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut ebf = Bfloat16Features { shader_bfloat16_type: vk::TRUE, shader_bfloat16_cooperative_matrix: vk::TRUE, ..Default::default() };
        let mut ecm2 = Coopmat2Features {
            workgroup_scope: vk::TRUE,
            flexible_dimensions: vk::TRUE,
            reductions: fcm2.reductions,
            conversions: fcm2.conversions,
            per_element_operations: fcm2.per_element_operations,
            tensor_addressing: vk::TRUE,
            block_loads: fcm2.block_loads,
            ..Default::default()
        };
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&extensions)
            .enabled_features(&features)
            .push_next(&mut e11)
            .push_next(&mut e12)
            .push_next(&mut e13);
        if coopmat {
            info = info.push_next(&mut ecm);
        }
        let mut epe = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default().pipeline_executable_info(true);
        if exec_stats {
            info = info.push_next(&mut epe);
        }
        // SAFETY: both structs live until create_device returns.
        unsafe {
            let mut next = info.p_next as *mut std::ffi::c_void;
            if bf16_dev {
                ext::chain(&mut next, &mut ebf);
            }
            if coopmat2 {
                ext::chain(&mut next, &mut ecm2);
            }
            info.p_next = next;
        }
        let device = unsafe { instance.create_device(physical, &info, None) }.map_err(vk_err("create_device"))?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .map_err(vk_err("create_command_pool"))?;
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(vk_err("create_fence"))?;
        let xfer = match xfer_family {
            Some(family) => {
                let pool = unsafe { device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None) }
                    .map_err(vk_err("create_command_pool"))?;
                let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(vk_err("create_fence"))?;
                Some(Xfer { queue: unsafe { device.get_device_queue(family, 0) }, family, pool, fence, stamp_bits: families[family as usize].timestamp_valid_bits })
            }
            None => None,
        };
        let push = khr::push_descriptor::Device::new(&instance, &device);
        let exec_props = exec_stats.then(|| khr::pipeline_executable_properties::Device::new(&instance, &device));
        Ok(Gpu {
            texel_views: std::sync::Mutex::new(std::collections::HashMap::new()),
            exec_props,
            entry,
            instance,
            physical,
            device,
            queue,
            queue_family,
            pool,
            fence,
            push,
            props,
            mem_props,
            subgroup: chosen,
            min_subgroup: min_sg,
            max_subgroup: max_sg,
            max_workgroup_subgroups: sg_props.max_compute_workgroup_subgroups,
            require_subgroup,
            coopmat,
            coop16,
            float16,
            coopmat2,
            mem_budget,
            coopmat_half_tiles,
            coopmat_f16acc,
            coopmat_bf16_tiles,
            int8,
            int8_tile,
            memory_model,
            bf16_matrix_16,
            int_dot,
            stamp_bits,
            xfer,
            timeline,
            name,
        })
    }

    /// The int8 GEMMs of the prefill can run: the int8 features and an int8 tile [`Gpu::int8_tile`].
    pub fn int8_mm(&self) -> bool {
        self.int8 && self.int8_tile.is_some()
    }

    /// Seconds between two timestamps of the queue: the difference taken over the valid bits (a counter that wrapped between
    /// them), and 0 for a stamp written before the previous one (ANV reorders some).
    pub fn stamp_seconds(&self, a: u64, b: u64) -> f64 {
        let mask = if self.stamp_bits >= 64 { u64::MAX } else { (1u64 << self.stamp_bits) - 1 };
        let d = b.wrapping_sub(a) & mask;
        if d > mask / 2 {
            return 0.0;
        }
        d as f64 * self.props.limits.timestamp_period as f64 * 1e-9
    }

    /// One line for the log.
    pub fn summary(&self) -> String {
        let v = self.props.api_version;
        format!(
            "{} [{} {:?}] Vulkan {}.{}.{} · subgroup {} ({}..={}{}) · coopmat {} · coop16 {} {} {:?} · f16acc {} · coopmat2 {} · int8 {:?} · driver {:#x}",
            self.name,
            vendor_name(self.props.vendor_id),
            self.props.device_type,
            vk::api_version_major(v),
            vk::api_version_minor(v),
            vk::api_version_patch(v),
            self.subgroup,
            self.min_subgroup,
            self.max_subgroup,
            if self.require_subgroup { "" } else { ", fixed" },
            self.coopmat,
            self.coop16,
            crate::core::half16::NAME,
            self.coopmat_half_tiles,
            self.coopmat_f16acc,
            self.coopmat2,
            self.int8_tile,
            self.props.driver_version
        )
    }

    /// A primary command buffer, begun.
    pub fn begin(&self, one_time: bool) -> Result<vk::CommandBuffer> {
        let info = vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
        let cb = unsafe { self.device.allocate_command_buffers(&info) }.map_err(vk_err("allocate_command_buffers"))?[0];
        let flags = if one_time { vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT } else { vk::CommandBufferUsageFlags::empty() };
        unsafe { self.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(flags)) }.map_err(vk_err("begin_command_buffer"))?;
        Ok(cb)
    }

    pub fn end(&self, cb: vk::CommandBuffer) -> Result<()> {
        unsafe { self.device.end_command_buffer(cb) }.map_err(vk_err("end_command_buffer"))
    }

    /// Submit and wait on the fence.
    pub fn submit_wait(&self, cb: vk::CommandBuffer) -> Result<()> {
        let cbs = [cb];
        let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
        unsafe {
            self.device.reset_fences(&[self.fence]).map_err(vk_err("reset_fences"))?;
            self.device.queue_submit(self.queue, &submit, self.fence).map_err(vk_err("queue_submit"))?;
            self.device.wait_for_fences(&[self.fence], true, u64::MAX).map_err(vk_err("wait_for_fences"))?;
        }
        Ok(())
    }

    /// An empty command buffer submitted and waited on: `ERROR_DEVICE_LOST` once the device is lost. A submission the driver
    /// reset (Windows' TDR) can end without an error and leave garbage behind; the next one fails (2026-10-21).
    pub fn check(&self) -> Result<()> {
        self.run_once(|_| {})
    }

    /// Submit several command buffers in one batch, in order; with `wait`,
    /// signal the fence and wait on it (everything submitted before included).
    pub fn submit(&self, cbs: &[vk::CommandBuffer], wait: bool) -> Result<()> {
        let submit = [vk::SubmitInfo::default().command_buffers(cbs)];
        unsafe {
            if wait {
                self.device.reset_fences(&[self.fence]).map_err(vk_err("reset_fences"))?;
                self.device.queue_submit(self.queue, &submit, self.fence).map_err(vk_err("queue_submit"))?;
                self.device.wait_for_fences(&[self.fence], true, u64::MAX).map_err(vk_err("wait_for_fences"))?;
            } else {
                self.device.queue_submit(self.queue, &submit, vk::Fence::null()).map_err(vk_err("queue_submit"))?;
            }
        }
        Ok(())
    }

    /// Submit and spin on the fence status instead of sleeping in
    /// `wait_for_fences`: the thread's wake-up latency off the path of a token.
    pub fn submit_poll(&self, cb: vk::CommandBuffer) -> Result<()> {
        let cbs = [cb];
        let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
        unsafe {
            self.device.reset_fences(&[self.fence]).map_err(vk_err("reset_fences"))?;
            self.device.queue_submit(self.queue, &submit, self.fence).map_err(vk_err("queue_submit"))?;
            while !self.device.get_fence_status(self.fence).map_err(vk_err("get_fence_status"))? {
                std::hint::spin_loop();
            }
        }
        Ok(())
    }

    pub fn free(&self, cb: vk::CommandBuffer) {
        unsafe { self.device.free_command_buffers(self.pool, &[cb]) };
    }

    /// Record with `f`, submit, wait, free.
    pub fn run_once(&self, f: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        let cb = self.begin(true)?;
        f(cb);
        self.end(cb)?;
        let r = self.submit_wait(cb);
        self.free(cb);
        r
    }

    /// Compute → compute: every write before is visible to every read **and
    /// write** after (in-place kernels need write → write too).
    pub fn barrier(&self, cb: vk::CommandBuffer) {
        let b = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ);
        unsafe {
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[b],
                &[],
                &[],
            )
        };
    }

    /// Compute/transfer → host: what the host reads after the fence.
    /// Per memory heap, `(budget, usage)` in bytes as the OS reports them for this process (`VK_EXT_memory_budget`): what can
    /// still be allocated without the driver moving allocations out of the heap (WDDM pages device memory to the host's when a
    /// process outgrows its budget: the allocations succeed, the kernels slow down). `None` without the extension.
    pub fn memory_budget(&self) -> Option<Vec<(u64, u64)>> {
        if !self.mem_budget {
            return None;
        }
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
        unsafe { self.instance.get_physical_device_memory_properties2(self.physical, &mut p2) };
        let n = self.mem_props.memory_heap_count as usize;
        Some((0..n).map(|i| (b.heap_budget[i], b.heap_usage[i])).collect())
    }

    /// [`Gpu::memory_budget`] as a line for the log: per heap the usage against the budget, in GiB.
    pub fn budget_line(&self) -> String {
        match self.memory_budget() {
            Some(v) => v.iter().enumerate().map(|(i, (b, u))| format!("heap {i} {:.2} / {:.2} GiB", *u as f64 / (1u64 << 30) as f64, *b as f64 / (1u64 << 30) as f64)).collect::<Vec<_>>().join(", "),
            None => "no VK_EXT_memory_budget".into(),
        }
    }

    pub fn barrier_to_host(&self, cb: vk::CommandBuffer) {
        let b = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        unsafe {
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[b],
                &[],
                &[],
            )
        };
    }
}

/// A transfer-only queue, its command pool and a fence of its own.
pub struct Xfer {
    pub queue: vk::Queue,
    pub family: u32,
    pub pool: vk::CommandPool,
    pub fence: vk::Fence,
    /// `timestamp_valid_bits` of its family (0: no timestamps there).
    pub stamp_bits: u32,
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            self.device.device_wait_idle().ok();
            for (_, v) in self.texel_views.lock().map(|mut m| std::mem::take(&mut *m)).unwrap_or_default() {
                self.device.destroy_buffer_view(v, None);
            }
            if let Some(x) = &self.xfer {
                self.device.destroy_fence(x.fence, None);
                self.device.destroy_command_pool(x.pool, None);
            }
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
