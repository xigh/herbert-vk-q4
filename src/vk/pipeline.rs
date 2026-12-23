//! Compute pipelines built from emitted SPIR-V, and their dispatch.
//!
//! Each pipeline: one push-descriptor set of N storage buffers, no push
//! constants (every dimension is a constant of the module), the subgroup size
//! of the device required with full subgroups. A dispatch binds the pipeline,
//! pushes the buffer ranges, dispatches, and puts a barrier behind it.

use super::context::{vk_err, Gpu};
use super::memory::Buffer;
use super::types::Emitted;
use crate::core::error::{HerbertError, Result};
use ash::vk;

pub struct Pipeline {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub set_layout: vk::DescriptorSetLayout,
    pub bindings: u32,
    pub name: String,
    /// The bindings that are uniform texel buffers (`Emitted::texel`), viewed as `R4G4B4A4_UNORM_PACK16`.
    pub texel: u32,
}

/// A range of a buffer bound to one binding.
#[derive(Clone, Copy, Debug)]
pub struct Range {
    pub buf: vk::Buffer,
    pub offset: u64,
    pub size: u64,
}

impl Range {
    pub fn whole(b: Buffer) -> Range {
        Range { buf: b.buf, offset: 0, size: b.size }
    }
    pub fn part(b: Buffer, offset: u64, size: u64) -> Range {
        assert!(offset + size <= b.size, "range past the end of its buffer");
        Range { buf: b.buf, offset, size }
    }
}

impl From<Buffer> for Range {
    fn from(b: Buffer) -> Range {
        Range::whole(b)
    }
}

impl Pipeline {
    pub fn new(gpu: &Gpu, e: &Emitted) -> Result<Pipeline> {
        Self::with_push_constants(gpu, e, &[])
    }

    pub(crate) fn with_push_constants(
        gpu: &Gpu,
        e: &Emitted,
        constants: &[vk::PushConstantRange],
    ) -> Result<Pipeline> {
        let (name, words, bindings, texel) = (e.name.as_str(), e.words.as_slice(), e.bindings, e.texel);
        if !gpu.require_subgroup && e.subgroup != gpu.subgroup {
            return Err(HerbertError::Backend(format!("{name}: subgroup {} on a device fixed at {}", e.subgroup, gpu.subgroup)));
        }
        if !(gpu.min_subgroup..=gpu.max_subgroup).contains(&e.subgroup) {
            return Err(HerbertError::Backend(format!("{name}: subgroup {} outside {}..={}", e.subgroup, gpu.min_subgroup, gpu.max_subgroup)));
        }
        let d = &gpu.device;
        let binds: Vec<vk::DescriptorSetLayoutBinding> = (0..bindings)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(if texel & (1 << i) != 0 { vk::DescriptorType::UNIFORM_TEXEL_BUFFER } else { vk::DescriptorType::STORAGE_BUFFER })
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set_layout = unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR).bindings(&binds),
                None,
            )
        }
        .map_err(vk_err("create_descriptor_set_layout"))?;
        let sets = [set_layout];
        let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(constants), None) }
            .map_err(vk_err("create_pipeline_layout"))?;
        let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None) }
            .map_err(vk_err("create_shader_module"))?;
        let mut required = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(e.subgroup);
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        if gpu.require_subgroup {
            stage = stage.push_next(&mut required);
        }
        let flags = if gpu.exec_props.is_some() { vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR } else { vk::PipelineCreateFlags::empty() };
        let info = [vk::ComputePipelineCreateInfo::default().flags(flags).stage(stage).layout(layout)];
        let created = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &info, None) };
        unsafe { d.destroy_shader_module(module, None) };
        let pipeline = created.map_err(|(_, e)| HerbertError::Backend(format!("create_compute_pipelines {name}: {e:?}")))?[0];
        if let Some(x) = &gpu.exec_props {
            // One line a statistic: `S,<kernel>,<executable>,<name>,<value>` (measurement, `HERBERT_VK_STATS`).
            let pinfo = vk::PipelineInfoKHR::default().pipeline(pipeline);
            if let Ok(exes) = unsafe { x.get_pipeline_executable_properties(&pinfo) } {
                for (i, exe) in exes.iter().enumerate() {
                    let ename = exe.name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
                    let einfo = vk::PipelineExecutableInfoKHR::default().pipeline(pipeline).executable_index(i as u32);
                    if let Ok(stats) = unsafe { x.get_pipeline_executable_statistics(&einfo) } {
                        for st in &stats {
                            let sname = st.name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
                            let v = unsafe {
                                match st.format {
                                    vk::PipelineExecutableStatisticFormatKHR::BOOL32 => st.value.b32.to_string(),
                                    vk::PipelineExecutableStatisticFormatKHR::INT64 => st.value.i64.to_string(),
                                    vk::PipelineExecutableStatisticFormatKHR::UINT64 => st.value.u64.to_string(),
                                    _ => st.value.f64.to_string(),
                                }
                            };
                            println!("S,{name},{i}:{ename},{sname},{v}");
                        }
                    }
                }
            }
        }
        Ok(Pipeline { pipeline, layout, set_layout, bindings, name: name.to_string(), texel })
    }

    /// Bind, push the ranges, dispatch `groups` (folded over `y` past 65535),
    /// then a compute → compute barrier.
    pub fn dispatch(&self, gpu: &Gpu, cb: vk::CommandBuffer, ranges: &[Range], groups: u32) {
        self.dispatch_unordered(gpu, cb, ranges, groups);
        gpu.barrier(cb);
    }

    /// [`Pipeline::dispatch`] without the barrier after: dispatches that touch
    /// disjoint memory (XLM-RoBERTa's attention of each input of a batch) run
    /// side by side, a barrier after the last of them.
    pub fn dispatch_unordered(&self, gpu: &Gpu, cb: vk::CommandBuffer, ranges: &[Range], groups: u32) {
        let (gx, gy) = fold_groups(groups);
        self.dispatch_independent(gpu, cb, ranges, gx, gy);
    }

    pub(crate) fn dispatch_grid(&self, gpu: &Gpu, cb: vk::CommandBuffer, ranges: &[Range], gx: u32, gy: u32) {
        self.dispatch_independent(gpu, cb, ranges, gx, gy);
        gpu.barrier(cb);
    }

    /// For independent writes to disjoint ranges. The caller must insert
    /// the appropriate memory barrier before any dependent command.
    pub(crate) fn dispatch_independent(&self, gpu: &Gpu, cb: vk::CommandBuffer, ranges: &[Range], gx: u32, gy: u32) {
        assert_eq!(ranges.len() as u32, self.bindings, "{}: {} ranges for {} bindings", self.name, ranges.len(), self.bindings);
        let infos: Vec<vk::DescriptorBufferInfo> =
            ranges.iter().map(|r| vk::DescriptorBufferInfo::default().buffer(r.buf).offset(r.offset).range(r.size)).collect();
        // The texel buffers' views (made once per range and kept by the device).
        let views: Vec<vk::BufferView> = ranges
            .iter()
            .enumerate()
            .map(|(i, r)| {
                if self.texel & (1 << i) == 0 {
                    return vk::BufferView::null();
                }
                let fmt = vk::Format::R4G4B4A4_UNORM_PACK16;
                let mut m = gpu.texel_views.lock().expect("texel views");
                *m.entry((r.buf, r.offset, r.size, fmt.as_raw())).or_insert_with(|| {
                    let info = vk::BufferViewCreateInfo::default().buffer(r.buf).format(fmt).offset(r.offset).range(r.size);
                    unsafe { gpu.device.create_buffer_view(&info, None) }.expect("create_buffer_view (R4G4B4A4 texel buffer)")
                })
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                if self.texel & (1 << i) != 0 {
                    vk::WriteDescriptorSet::default()
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                        .descriptor_count(1)
                        .texel_buffer_view(std::slice::from_ref(&views[i]))
                } else {
                    vk::WriteDescriptorSet::default()
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(info))
                }
            })
            .collect();
        unsafe {
            gpu.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            gpu.push.cmd_push_descriptor_set(cb, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &writes);
            gpu.device.cmd_dispatch(cb, gx, gy, 1);
        }
    }

    pub fn destroy(&self, gpu: &Gpu) {
        unsafe {
            gpu.device.destroy_pipeline(self.pipeline, None);
            gpu.device.destroy_pipeline_layout(self.layout, None);
            gpu.device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// `groups` as an `x × y` grid with `x ≤ 65535`. Kernels that index by
/// [`crate::spv::Kernel::flat_group`] must check `group < groups`: the fold may
/// overshoot by less than one row of `x`.
pub fn fold_groups(groups: u32) -> (u32, u32) {
    if groups <= 65535 {
        (groups.max(1), 1)
    } else {
        let gy = groups.div_ceil(65535);
        (groups.div_ceil(gy), gy)
    }
}
