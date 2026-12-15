//! The Vulkan structures `ash` 0.38 (Vulkan 1.3.281) does not know, declared
//! from the registry: `VK_KHR_shader_bfloat16` (1.4.311) and
//! `VK_NV_cooperative_matrix2`. Chained by hand into `pNext`.

use ash::vk;
use std::ffi::c_void;

pub const EXT_BFLOAT16: &str = "VK_KHR_shader_bfloat16";
pub const EXT_COOPMAT: &str = "VK_KHR_cooperative_matrix";
pub const EXT_COOPMAT2: &str = "VK_NV_cooperative_matrix2";

/// `VkPhysicalDeviceShaderBfloat16FeaturesKHR`.
#[repr(C)]
pub struct Bfloat16Features {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub shader_bfloat16_type: vk::Bool32,
    pub shader_bfloat16_dot_product: vk::Bool32,
    pub shader_bfloat16_cooperative_matrix: vk::Bool32,
}

impl Default for Bfloat16Features {
    fn default() -> Self {
        Bfloat16Features {
            s_type: vk::StructureType::from_raw(1_000_141_000),
            p_next: std::ptr::null_mut(),
            shader_bfloat16_type: 0,
            shader_bfloat16_dot_product: 0,
            shader_bfloat16_cooperative_matrix: 0,
        }
    }
}

/// `VkPhysicalDeviceCooperativeMatrix2FeaturesNV`.
#[repr(C)]
pub struct Coopmat2Features {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub workgroup_scope: vk::Bool32,
    pub flexible_dimensions: vk::Bool32,
    pub reductions: vk::Bool32,
    pub conversions: vk::Bool32,
    pub per_element_operations: vk::Bool32,
    pub tensor_addressing: vk::Bool32,
    pub block_loads: vk::Bool32,
}

impl Default for Coopmat2Features {
    fn default() -> Self {
        Coopmat2Features {
            s_type: vk::StructureType::from_raw(1_000_593_000),
            p_next: std::ptr::null_mut(),
            workgroup_scope: 0,
            flexible_dimensions: 0,
            reductions: 0,
            conversions: 0,
            per_element_operations: 0,
            tensor_addressing: 0,
            block_loads: 0,
        }
    }
}

/// `VkCooperativeMatrixFlexibleDimensionsPropertiesNV`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FlexibleDimensions {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub m_granularity: u32,
    pub n_granularity: u32,
    pub k_granularity: u32,
    pub a_type: vk::ComponentTypeKHR,
    pub b_type: vk::ComponentTypeKHR,
    pub c_type: vk::ComponentTypeKHR,
    pub result_type: vk::ComponentTypeKHR,
    pub saturating_accumulation: vk::Bool32,
    pub scope: vk::ScopeKHR,
    pub workgroup_invocations: u32,
}

impl Default for FlexibleDimensions {
    fn default() -> Self {
        FlexibleDimensions {
            s_type: vk::StructureType::from_raw(1_000_593_001),
            p_next: std::ptr::null_mut(),
            m_granularity: 0,
            n_granularity: 0,
            k_granularity: 0,
            a_type: vk::ComponentTypeKHR::FLOAT16,
            b_type: vk::ComponentTypeKHR::FLOAT16,
            c_type: vk::ComponentTypeKHR::FLOAT16,
            result_type: vk::ComponentTypeKHR::FLOAT16,
            saturating_accumulation: 0,
            scope: vk::ScopeKHR::SUBGROUP,
            workgroup_invocations: 0,
        }
    }
}

/// `VkPhysicalDeviceCooperativeMatrix2PropertiesNV`.
#[repr(C)]
pub struct Coopmat2Properties {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub workgroup_scope_max_workgroup_size: u32,
    pub flexible_dimensions_max_dimension: u32,
    pub workgroup_scope_reserved_shared_memory: u32,
}

impl Default for Coopmat2Properties {
    fn default() -> Self {
        Coopmat2Properties {
            s_type: vk::StructureType::from_raw(1_000_593_002),
            p_next: std::ptr::null_mut(),
            workgroup_scope_max_workgroup_size: 0,
            flexible_dimensions_max_dimension: 0,
            workgroup_scope_reserved_shared_memory: 0,
        }
    }
}

type FlexibleDimensionsFn = unsafe extern "system" fn(vk::PhysicalDevice, *mut u32, *mut FlexibleDimensions) -> vk::Result;

/// The flexible-dimension configurations of `VK_NV_cooperative_matrix2`.
pub fn flexible_dimensions(entry: &ash::Entry, instance: &ash::Instance, pd: vk::PhysicalDevice) -> Vec<FlexibleDimensions> {
    let name = c"vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV";
    // SAFETY: the name is the registry's; the pointer, when present, has the declared signature.
    let Some(f) = (unsafe { entry.get_instance_proc_addr(instance.handle(), name.as_ptr()) }) else {
        return Vec::new();
    };
    let f: FlexibleDimensionsFn = unsafe { std::mem::transmute(f) };
    let mut count = 0u32;
    if unsafe { f(pd, &mut count, std::ptr::null_mut()) } != vk::Result::SUCCESS {
        return Vec::new();
    }
    let mut list = vec![FlexibleDimensions::default(); count as usize];
    if unsafe { f(pd, &mut count, list.as_mut_ptr()) } != vk::Result::SUCCESS {
        return Vec::new();
    }
    list.truncate(count as usize);
    list
}

/// Chain `s` in front of the current `pNext` of a features/properties struct.
///
/// # Safety
/// `s` must start with `sType`/`pNext` and outlive the query.
pub unsafe fn chain<T>(head_next: &mut *mut c_void, s: &mut T) {
    let p = s as *mut T as *mut c_void;
    // The second field of every Vulkan structure is pNext.
    let next = (p as *mut u8).add(std::mem::size_of::<vk::StructureType>().next_multiple_of(8)) as *mut *mut c_void;
    *next = *head_next;
    *head_next = p;
}
