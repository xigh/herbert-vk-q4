//! The SPIR-V emitter: a thin layer over `rspirv::dr::Builder` that writes one
//! compute kernel at a time.
//!
//! Every kernel of the engine is a function `emit_xxx(shape, subgroup) -> Vec<u32>`
//! built with [`Kernel`]: the dimensions known at load time (K, N, head_dim,
//! the subgroup size…) are emitted as constants, the few values that change
//! from token to token (the position) are read from a buffer. No GLSL, no
//! compiler between the emitter and the driver: the words below are the module.
//!
//! What the layer gives:
//! - types and constants deduplicated, `u32`/`f32`/`bool`, `u16` for bf16 stored
//!   one element at a time, `uvec4` for 16-byte loads;
//! - storage buffers (`binding` N of set 0), workgroup arrays, function variables
//!   (always declared in the entry block, as SPIR-V requires);
//! - structured control flow (`if_`, `for_`) with the merge instructions;
//! - subgroup reductions, and a workgroup reduction that never runs a tree
//!   under `barrier()`: each subgroup reduces, then lane 0 of the workgroup sums
//!   the partials serially (the pattern that fixed the NaN of the RTX 4080,
//!   `simon-rs/crates/backends/backend_vulkan/TODO.md`);
//! - the 16-bit format ↔ f32 ([`crate::core::half16`]): bf16 by shifts, f16 by
//!   `UnpackHalf2x16`; rounding to nearest even in integers for both, exactly
//!   like the host's `half16::from_f32`.

use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Instruction, Operand};
use rspirv::spirv::{self, Word};
use std::collections::HashMap;

/// GLSL.std.450 instruction numbers.
mod glsl {
    pub const INVERSE_SQRT: u32 = 32;
    pub const SQRT: u32 = 31;
    pub const EXP: u32 = 27;
    pub const ROUND_EVEN: u32 = 2;
    pub const FABS: u32 = 4;
    pub const SIN: u32 = 13;
    pub const COS: u32 = 14;
    pub const TANH: u32 = 21;
    pub const LOG: u32 = 28;
    pub const FMAX: u32 = 40;
    pub const FMIN: u32 = 37;
    pub const FMA: u32 = 50;
    pub const UMIN: u32 = 38;
    pub const UNPACK_HALF_2X16: u32 = 62;
    pub const PACK_HALF_2X16: u32 = 58;
}

/// Scope and memory-semantics values used by the barriers.
const SCOPE_WORKGROUP: u32 = 2;
const SCOPE_SUBGROUP: u32 = 3;
/// `AcquireRelease | UniformMemory | WorkgroupMemory`.
const SEMANTICS_WG: u32 = 0x8 | 0x40 | 0x100;

/// The element of a cooperative matrix. The engine uses [`COOP_HALF`], its
/// 16-bit format; `F16` also checks the bf16 modules with a `spirv-val` older
/// than `SPV_KHR_bfloat16`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoopElem {
    Bf16,
    F16,
    F32,
    /// Unsigned 8 bits (the integer matrices: u8·u8 into `U32`).
    U8,
    U32,
}

/// The engine's 16-bit format in a cooperative matrix.
pub const COOP_HALF: CoopElem = if crate::core::half16::F16 { CoopElem::F16 } else { CoopElem::Bf16 };

/// What one element of a storage buffer is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Elem {
    U32,
    F32,
    /// One bf16 (or any 16-bit value), loaded and stored widened to `u32`.
    U16,
    /// One byte (`VK_KHR_8bit_storage`), loaded and stored widened to `u32`.
    U8,
    /// 16 bytes: eight bf16, or four `u32`.
    UVec4,
    /// An activation or state of the DeltaNet kept between kernels: f32, or
    /// bf16 with the `bf16` feature ([`ACT_BF16`]). Loaded as f32 (widened
    /// exactly), stored from f32 (rounded to nearest even once).
    Act,
    /// The DeltaNet's recurrent state: an [`Elem::Act`], or f32 after
    /// [`set_state_f32`] ([`state_f32`]); a kernel that binds it as f32 gets
    /// `_sf32` in its name.
    State,
}

/// The `bf16` feature: the activations and states the DeltaNet keeps between
/// kernels ([`Elem::Act`]) are bf16 instead of f32.
pub const ACT_BF16: bool = cfg!(feature = "bf16");

/// Bytes of one [`Elem::Act`].
pub const ACT_BYTES: usize = if ACT_BF16 { 2 } else { 4 };

/// [`Elem::State`] in f32 with the `bf16` feature (`--tune state=f32`): set by the engine's load before it emits a kernel.
static STATE_F32: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Keep the DeltaNet's recurrent state ([`Elem::State`]) in f32, or as its other activations, in the kernels emitted from
/// here on.
pub fn set_state_f32(on: bool) {
    STATE_F32.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// `q4.dot=3` (Qwen4's decode, from vk-g31-decode): the Q4_0 matvecs with a plain input (`kernels::matvec_q_emit`) quantise
/// each block of 32 inputs to int8 in the lane that reads it and take the weights' nibbles by packed integer dot products
/// (`OpSUDot`); other sums than the float kernel's. Set by the engine's load before it emits a kernel.
static Q4_DOT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub fn set_q4_dot(v: u32) {
    Q4_DOT.store(v, std::sync::atomic::Ordering::Relaxed);
}

pub fn q4_dot() -> u32 {
    Q4_DOT.load(std::sync::atomic::Ordering::Relaxed)
}

/// `norm.unroll`: the norms' loops over their vector unrolled at emission (straight-line code, every load issued before the
/// sums that wait on it; the same order of sums, the same bits): set by the engine's load before it emits a kernel.
static UNROLL_NORMS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_unroll_norms(on: bool) {
    UNROLL_NORMS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn unroll_norms() -> bool {
    UNROLL_NORMS.load(std::sync::atomic::Ordering::Relaxed)
}

impl Kernel {
    /// `for i in (start..d).step_by(wg)` with `start` the invocation's index in a group of `wg`: unrolled at emission under
    /// [`set_unroll_norms`] when `d` is a multiple of `wg` (one body per step, the same order), the loop otherwise.
    pub fn norm_for(&mut self, start: Word, d: u32, wg: u32, mut body: impl FnMut(&mut Kernel, Word)) {
        if unroll_norms() && d.is_multiple_of(wg) {
            for j in 0..d / wg {
                let i = if j == 0 {
                    start
                } else {
                    let o = self.u(j * wg);
                    self.iadd(start, o)
                };
                body(self, i);
            }
        } else {
            let (dn, step) = (self.u(d), self.u(wg));
            self.for_(start, dn, step, |k, i| body(k, i));
        }
    }

    /// `"_u"` when [`Kernel::norm_for`] unrolls a vector of `d` over `wg` (the kernels' names, so their caches stay apart).
    pub fn norm_tag(d: u32, wg: u32) -> &'static str {
        if unroll_norms() && d.is_multiple_of(wg) { "_u" } else { "" }
    }
}

/// Whether [`Elem::State`] is f32: always without the `bf16` feature (an [`Elem::Act`] is then f32), after
/// [`set_state_f32`] with it.
pub fn state_f32() -> bool {
    !ACT_BF16 || STATE_F32.load(std::sync::atomic::Ordering::Relaxed)
}

/// Bytes of one [`Elem::State`].
pub fn state_bytes() -> usize {
    if state_f32() {
        4
    } else {
        ACT_BYTES
    }
}

/// A storage buffer of the kernel.
#[derive(Clone, Copy)]
pub struct Buf {
    var: Word,
    elem: Elem,
    /// Declared [`Elem::Act`]: loads widen a bf16 to f32, stores round to bf16.
    act: bool,
}

/// A workgroup array of f32 or u32.
#[derive(Clone, Copy)]
pub struct Shared {
    var: Word,
    ptr: Word,
    ty: Word,
}

/// A function-local variable.
#[derive(Clone, Copy)]
pub struct Var {
    var: Word,
    ty: Word,
}

#[derive(Clone, Copy)]
struct Types {
    void: Word,
    boolean: Word,
    u32: Word,
    f32: Word,
    u16: Word,
    u8: Word,
    uvec4: Word,
    v2f32: Word,
    uvec3: Word,
    /// f16 and its vec2, declared on first use (packed half arithmetic).
    f16: Word,
    h2: Word,
}

pub struct Kernel {
    /// Every f32 add, sub and mul decorated NoContraction (true by default): the driver may not fuse a product and a sum into
    /// an FMA, which it otherwise does in one kernel and not in another (RX 9060 XT: the audio attention by rows and by tiles
    /// 1 ulp apart; Arc 140V: the Q4 cache's load and the plain one with different logits).
    pub precise: bool,
    b: Builder,
    glsl: Word,
    t: Types,
    func: Word,
    local_size: u32,
    subgroup: u32,
    interface: Vec<Word>,
    builtins: HashMap<u32, Word>,
    u32_consts: HashMap<u32, Word>,
    f32_consts: HashMap<u32, Word>,
    ptr_cache: HashMap<(u32, Word), Word>,
    block_structs: HashMap<Elem, Word>,
    uses_u16: bool,
    uses_u8: bool,
    uses_coopmat: bool,
    uses_bf16: bool,
    uses_f16: bool,
    /// `OpGroupNonUniformShuffle` used.
    uses_shuffle: bool,
    /// Uniform texel buffers declared ([`Kernel::texel_buffer`]): their bindings' bits.
    texels: u32,
    uses_coopmat2: bool,
    uses_tensor: bool,
    /// `VK_NV_cooperative_matrix2` reductions, use conversions and per-element operations.
    uses_cm2_ops: bool,
    /// Scalar helper functions emitted beside `main` (reduce combiners, per-element operations), by caller key.
    helpers: HashMap<u32, Word>,
    uses_clustered: bool,
    uses_idot: bool,
    /// Every global variable (buffers, workgroup arrays): the entry point lists
    /// them all from SPIR-V 1.4 on.
    globals: Vec<Word>,
    /// Buffers read with the `Nontemporal` memory operand (SPIR-V 1.4).
    nontemporal: Vec<Word>,
    /// An [`Elem::State`] bound as f32 where an [`Elem::Act`] is 16 bits.
    state_f32: bool,
}

impl Kernel {
    /// A compute kernel of `local_size` invocations (1-D), run with subgroups of
    /// `subgroup` lanes (the size the pipeline will require).
    pub fn new(local_size: u32, subgroup: u32) -> Kernel {
        assert!(local_size > 0 && subgroup > 0 && local_size.is_multiple_of(subgroup), "the workgroup is whole subgroups");
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(spirv::Capability::Shader);
        b.capability(spirv::Capability::GroupNonUniform);
        b.capability(spirv::Capability::GroupNonUniformArithmetic);
        b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
        let glsl = b.ext_inst_import("GLSL.std.450");
        let void = b.type_void();
        let boolean = b.type_bool();
        let u32_t = b.type_int(32, 0);
        let f32_t = b.type_float(32, None);
        let uvec4 = b.type_vector(u32_t, 4);
        let v2f32 = b.type_vector(f32_t, 2);
        let uvec3 = b.type_vector(u32_t, 3);
        let fn_ty = b.type_function(void, vec![]);
        let func = b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
        b.begin_block(None).unwrap();
        Kernel {
            b,
            glsl,
            t: Types { void, boolean, u32: u32_t, f32: f32_t, u16: 0, u8: 0, uvec4, v2f32, uvec3, f16: 0, h2: 0 },
            func,
            local_size,
            subgroup,
            interface: Vec::new(),
            builtins: HashMap::new(),
            u32_consts: HashMap::new(),
            f32_consts: HashMap::new(),
            ptr_cache: HashMap::new(),
            block_structs: HashMap::new(),
            uses_u16: false,
            uses_u8: false,
            uses_coopmat: false,
            uses_bf16: false,
            uses_f16: false,
            texels: 0,
            uses_shuffle: false,
            uses_coopmat2: false,
            uses_tensor: false,
            uses_cm2_ops: false,
            helpers: HashMap::new(),
            uses_clustered: false,
            uses_idot: false,
            // On by default (04/12/2026): no measurable cost on the Arc 140V nor the RX 9060 XT (Gemma 4 E2B, prefill of
            // 1 621 tokens and decode), and two loads or two kernels that must agree no longer depend on the driver's fusions.
            precise: true,
            globals: Vec::new(),
            nontemporal: Vec::new(),
            state_f32: false,
        }
    }

    pub fn local_size(&self) -> u32 {
        self.local_size
    }

    pub fn subgroup(&self) -> u32 {
        self.subgroup
    }

    /// Whether the kernel binds an [`Elem::State`] as f32 where an [`Elem::Act`] is 16 bits (its name says so).
    pub fn binds_state_f32(&self) -> bool {
        self.state_f32
    }

    /// Subgroups in the workgroup.
    pub fn subgroups(&self) -> u32 {
        self.local_size / self.subgroup
    }

    /// A uniform texel buffer at `binding` (an f32 image of dimension Buffer, sampled; the format is the view's): returns the
    /// variable, read by [`Kernel::texel_fetch`].
    pub fn texel_buffer(&mut self, binding: u32) -> Word {
        let img = self.b.type_image(self.t.f32, spirv::Dim::DimBuffer, 0, 0, 0, 1, spirv::ImageFormat::Unknown, None);
        let p = self.b.type_pointer(None, spirv::StorageClass::UniformConstant, img);
        let var = self.b.id();
        self.b.module_mut().types_global_values.push(Instruction::new(spirv::Op::Variable, Some(p), Some(var), vec![Operand::StorageClass(spirv::StorageClass::UniformConstant)]));
        self.b.decorate(var, spirv::Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
        self.b.decorate(var, spirv::Decoration::Binding, [Operand::LiteralBit32(binding)]);
        self.globals.push(var);
        self.texels |= 1 << binding;
        var
    }
    /// The texel `i` (u32) of the texel buffer `var`, converted by its format: a vec4 of f32 (R, G, B, A).
    pub fn texel_fetch(&mut self, var: Word, i: Word) -> Word {
        let img = self.b.type_image(self.t.f32, spirv::Dim::DimBuffer, 0, 0, 0, 1, spirv::ImageFormat::Unknown, None);
        let v = self.b.load(img, None, var, None, []).unwrap();
        let v4 = self.b.type_vector(self.t.f32, 4);
        self.b.image_fetch(v4, None, v, i, None, []).unwrap()
    }
    /// A combined image sampler at `binding` (a 2D f32 image, sampled; the format is the view's, e.g. BC4): returns the variable,
    /// read by [`Kernel::image_fetch_2d`] and [`Kernel::image_gather_2d`] (probe `--bc4`).
    pub fn sampled_image_2d(&mut self, binding: u32) -> Word {
        let img = self.b.type_image(self.t.f32, spirv::Dim::Dim2D, 0, 0, 0, 1, spirv::ImageFormat::Unknown, None);
        let si = self.b.type_sampled_image(img);
        let p = self.b.type_pointer(None, spirv::StorageClass::UniformConstant, si);
        let var = self.b.id();
        self.b.module_mut().types_global_values.push(Instruction::new(spirv::Op::Variable, Some(p), Some(var), vec![Operand::StorageClass(spirv::StorageClass::UniformConstant)]));
        self.b.decorate(var, spirv::Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
        self.b.decorate(var, spirv::Decoration::Binding, [Operand::LiteralBit32(binding)]);
        self.globals.push(var);
        var
    }
    /// Texel (`x`, `y`) (u32) of the 2D image of `var`, level 0, decoded by its format: a vec4 of f32.
    pub fn image_fetch_2d(&mut self, var: Word, x: Word, y: Word) -> Word {
        let img = self.b.type_image(self.t.f32, spirv::Dim::Dim2D, 0, 0, 0, 1, spirv::ImageFormat::Unknown, None);
        let si = self.b.type_sampled_image(img);
        let s = self.b.load(si, None, var, None, []).unwrap();
        let im = self.b.image(img, None, s).unwrap();
        let u2 = self.b.type_vector(self.t.u32, 2);
        let c = self.b.composite_construct(u2, None, [x, y]).unwrap();
        let lod = self.u(0);
        let v4 = self.b.type_vector(self.t.f32, 4);
        self.b.image_fetch(v4, None, im, c, Some(spirv::ImageOperands::LOD), [Operand::IdRef(lod)]).unwrap()
    }
    /// The four texels around the normalized point (`u`, `v`) of the 2D image of `var`, component `comp`: a vec4 of f32,
    /// (i0, j1), (i1, j1), (i1, j0), (i0, j0) as Vulkan orders a gather.
    pub fn image_gather_2d(&mut self, var: Word, u: Word, v: Word, comp: u32) -> Word {
        let img = self.b.type_image(self.t.f32, spirv::Dim::Dim2D, 0, 0, 0, 1, spirv::ImageFormat::Unknown, None);
        let si = self.b.type_sampled_image(img);
        let s = self.b.load(si, None, var, None, []).unwrap();
        let c = self.b.composite_construct(self.t.v2f32, None, [u, v]).unwrap();
        let cc = self.u(comp);
        let v4 = self.b.type_vector(self.t.f32, 4);
        self.b.image_gather(v4, None, s, c, cc, None, []).unwrap()
    }
    /// Component `c` of a vec4 of f32.
    pub fn fcomp(&mut self, v: Word, c: u32) -> Word {
        self.b.composite_extract(self.t.f32, None, v, [c]).unwrap()
    }
    /// The texel buffers' bindings, a bit each.
    pub fn texel_mask(&self) -> u32 {
        self.texels
    }

    /// Close the function and return the module's words.
    pub fn finish(mut self) -> Vec<u32> {
        let _ = self.t.void;
        self.b.ret().unwrap();
        self.b.end_function().unwrap();
        if self.uses_u16 {
            self.b.capability(spirv::Capability::Int16);
            self.b.capability(spirv::Capability::StorageBuffer16BitAccess);
            self.b.extension("SPV_KHR_16bit_storage");
        }
        if self.uses_u8 {
            self.b.capability(spirv::Capability::Int8);
            self.b.capability(spirv::Capability::StorageBuffer8BitAccess);
            self.b.extension("SPV_KHR_8bit_storage");
        }
        if self.uses_coopmat {
            self.b.capability(spirv::Capability::CooperativeMatrixKHR);
            self.b.extension("SPV_KHR_cooperative_matrix");
        }
        if self.uses_coopmat2 {
            self.b.extension("SPV_NV_cooperative_matrix2");
        }
        if self.uses_tensor {
            self.b.capability(spirv::Capability::TensorAddressingNV);
            self.b.capability(spirv::Capability::CooperativeMatrixTensorAddressingNV);
            self.b.extension("SPV_NV_tensor_addressing");
        }
        if self.uses_cm2_ops {
            self.b.capability(spirv::Capability::CooperativeMatrixReductionsNV);
            self.b.capability(spirv::Capability::CooperativeMatrixConversionsNV);
            self.b.capability(spirv::Capability::CooperativeMatrixPerElementOperationsNV);
        }
        if self.uses_idot {
            self.b.capability(spirv::Capability::DotProduct);
            self.b.capability(spirv::Capability::DotProductInput4x8BitPacked);
            self.b.extension("SPV_KHR_integer_dot_product");
        }
        if self.uses_clustered {
            self.b.capability(spirv::Capability::GroupNonUniformClustered);
        }
        if self.uses_shuffle {
            self.b.capability(spirv::Capability::GroupNonUniformShuffle);
        }
        if self.texels != 0 {
            self.b.capability(spirv::Capability::SampledBuffer);
        }
        if self.uses_f16 {
            self.b.capability(spirv::Capability::Float16);
        }
        if self.uses_bf16 {
            self.b.capability(spirv::Capability::BFloat16TypeKHR);
            self.b.capability(spirv::Capability::BFloat16CooperativeMatrixKHR);
            self.b.extension("SPV_KHR_bfloat16");
        }
        self.b.extension("SPV_KHR_storage_buffer_storage_class");
        if !self.nontemporal.is_empty() {
            // `Nontemporal` is SPIR-V 1.4; from 1.4 the entry point lists every global.
            self.b.set_version(1, 4);
            self.interface.extend(self.globals.iter().copied());
        }
        self.b.entry_point(spirv::ExecutionModel::GLCompute, self.func, "main", self.interface.clone());
        self.b.execution_mode(self.func, spirv::ExecutionMode::LocalSize, [self.local_size, 1, 1]);
        let mut module = self.b.module();
        // Keep the first NoContraction decoration per result. Vulkan disallows repeats
        // even when an explicit no_contract() and the strict arithmetic path agree.
        if std::env::var_os("Q36_LEGACY_ANNOTATIONS").is_none() {
            let mut seen = std::collections::HashSet::new();
            module.annotations.retain(|i| match (i.class.opcode, i.operands.as_slice()) {
                (spirv::Op::Decorate, [rspirv::dr::Operand::IdRef(id), rspirv::dr::Operand::Decoration(spirv::Decoration::NoContraction)]) => seen.insert(*id),
                _ => true,
            });
        }
        module.assemble()
    }

    // ── types, constants ──────────────────────────────────────────────────

    fn ptr(&mut self, class: spirv::StorageClass, pointee: Word) -> Word {
        let key = (class as u32, pointee);
        if let Some(&p) = self.ptr_cache.get(&key) {
            return p;
        }
        let p = self.b.type_pointer(None, class, pointee);
        self.ptr_cache.insert(key, p);
        p
    }

    /// Opt in to the Vulkan memory model for a cooperative shader. Requires
    /// `vulkanMemoryModel` on the device. Existing emitters retain GLSL450.
    pub fn vulkan_memory_model(&mut self) {
        self.b.capability(spirv::Capability::VulkanMemoryModel);
        self.b.extension("SPV_KHR_vulkan_memory_model");
        self.b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::Vulkan);
    }

    /// A `u32` constant.
    pub fn u(&mut self, v: u32) -> Word {
        if let Some(&c) = self.u32_consts.get(&v) {
            return c;
        }
        let c = self.b.constant_bit32(self.t.u32, v);
        self.u32_consts.insert(v, c);
        c
    }

    /// An `f32` constant.
    pub fn f(&mut self, v: f32) -> Word {
        let bits = v.to_bits();
        if let Some(&c) = self.f32_consts.get(&bits) {
            return c;
        }
        let c = self.b.constant_bit32(self.t.f32, bits);
        self.f32_consts.insert(bits, c);
        c
    }

    // ── interface: buffers, workgroup memory, builtins, variables ─────────

    /// The block struct `{ elem data[]; }` of one element type, decorated once.
    fn block_struct(&mut self, elem: Elem) -> Word {
        if let Some(&s) = self.block_structs.get(&elem) {
            return s;
        }
        let (ty, stride) = match elem {
            Elem::U32 => (self.t.u32, 4),
            Elem::F32 => (self.t.f32, 4),
            Elem::U16 => {
                // Declared on first use: a module without 16-bit storage must not
                // carry the type (it would need the Int16 capability).
                self.uses_u16 = true;
                self.t.u16 = self.b.type_int(16, 0);
                (self.t.u16, 2)
            }
            Elem::U8 => {
                self.uses_u8 = true;
                if self.t.u8 == 0 {
                    self.t.u8 = self.b.type_int(8, 0);
                }
                (self.t.u8, 1)
            }
            Elem::UVec4 => (self.t.uvec4, 16),
            Elem::Act | Elem::State => unreachable!("Elem::Act and Elem::State resolve when the buffer is declared"),
        };
        // A runtime array per element type; a fresh id so its ArrayStride is its own.
        let arr = self.b.id();
        self.b.module_mut().types_global_values.push(Instruction::new(spirv::Op::TypeRuntimeArray, None, Some(arr), vec![Operand::IdRef(ty)]));
        self.b.decorate(arr, spirv::Decoration::ArrayStride, [Operand::LiteralBit32(stride)]);
        let st = self.b.id();
        self.b.module_mut().types_global_values.push(Instruction::new(spirv::Op::TypeStruct, None, Some(st), vec![Operand::IdRef(arr)]));
        self.b.decorate(st, spirv::Decoration::Block, []);
        self.b.member_decorate(st, 0, spirv::Decoration::Offset, [Operand::LiteralBit32(0)]);
        self.block_structs.insert(elem, st);
        st
    }

    /// Storage buffer at `binding` of set 0.
    pub fn buffer(&mut self, binding: u32, elem: Elem) -> Buf {
        let elem = match elem {
            Elem::State if state_f32() => {
                self.state_f32 = ACT_BF16;
                Elem::F32
            }
            Elem::State => Elem::Act,
            e => e,
        };
        let act = elem == Elem::Act;
        let elem = if act {
            if ACT_BF16 {
                Elem::U16
            } else {
                Elem::F32
            }
        } else {
            elem
        };
        let st = self.block_struct(elem);
        let p = self.ptr(spirv::StorageClass::StorageBuffer, st);
        let var = self.b.id();
        self.b.module_mut().types_global_values.push(Instruction::new(
            spirv::Op::Variable,
            Some(p),
            Some(var),
            vec![Operand::StorageClass(spirv::StorageClass::StorageBuffer)],
        ));
        self.b.decorate(var, spirv::Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
        self.b.decorate(var, spirv::Decoration::Binding, [Operand::LiteralBit32(binding)]);
        self.globals.push(var);
        Buf { var, elem, act }
    }

    /// Decorate a buffer `Coherent`: written and read by different invocations
    /// of a group across a barrier. Without it, in the GLSL450 memory model, the
    /// barrier does not make the writes visible — a group spread over two
    /// compute units with their own caches (RDNA in WGP mode) reads stale data.
    /// Read `buf` with the `Nontemporal` memory operand: the data is used once,
    /// the hint not to keep it in the caches (the module becomes SPIR-V 1.4).
    pub fn nontemporal(&mut self, buf: Buf) {
        self.nontemporal.push(buf.var);
    }

    pub fn coherent(&mut self, buf: Buf) {
        self.b.decorate(buf.var, spirv::Decoration::Coherent, []);
    }

    /// Mark a read-only view that may alias another read-only view.
    pub fn nonwritable(&mut self, buf: Buf) {
        self.b.decorate(buf.var, spirv::Decoration::NonWritable, []);
    }

    /// Decorate a buffer `NonWritable` and `Restrict`: read only, aliased by no
    /// other binding of the module — the driver may read it through the
    /// read-only (non-coherent) data path.
    pub fn readonly(&mut self, buf: Buf) {
        self.b.decorate(buf.var, spirv::Decoration::NonWritable, []);
        self.b.decorate(buf.var, spirv::Decoration::Restrict, []);
    }

    fn elem_type(&self, elem: Elem) -> Word {
        match elem {
            Elem::U32 => self.t.u32,
            Elem::F32 => self.t.f32,
            Elem::U16 => self.t.u16,
            Elem::U8 => self.t.u8,
            Elem::UVec4 => self.t.uvec4,
            Elem::Act | Elem::State => unreachable!("Elem::Act and Elem::State resolve when the buffer is declared"),
        }
    }

    fn buf_ptr(&mut self, buf: Buf, index: Word) -> Word {
        let ty = self.elem_type(buf.elem);
        let p = self.ptr(spirv::StorageClass::StorageBuffer, ty);
        let zero = self.u(0);
        self.b.access_chain(p, None, buf.var, [zero, index]).unwrap()
    }

    /// `buf[index]`; a `U16` element comes back widened to `u32`, an
    /// [`Elem::Act`] one as f32.
    pub fn ld(&mut self, buf: Buf, index: Word) -> Word {
        let ptr = self.buf_ptr(buf, index);
        let ty = self.elem_type(buf.elem);
        let access = self.nontemporal.contains(&buf.var).then_some(spirv::MemoryAccess::NONTEMPORAL);
        let v = self.b.load(ty, None, ptr, access, []).unwrap();
        if buf.elem == Elem::U8 {
            self.b.u_convert(self.t.u32, None, v).unwrap()
        } else if buf.elem == Elem::U16 {
            let w = self.b.u_convert(self.t.u32, None, v).unwrap();
            if buf.act {
                self.half_to_f(w)
            } else {
                w
            }
        } else {
            v
        }
    }

    /// `buf[index] = value`; a `U16` element takes the low 16 bits of a `u32`,
    /// an [`Elem::Act`] one an f32 rounded to bf16.
    pub fn st(&mut self, buf: Buf, index: Word, value: Word) {
        let value = if buf.act && buf.elem == Elem::U16 { self.f_to_half(value) } else { value };
        let ptr = self.buf_ptr(buf, index);
        let value = match buf.elem {
            Elem::U16 => self.b.u_convert(self.t.u16, None, value).unwrap(),
            Elem::U8 => self.b.u_convert(self.t.u8, None, value).unwrap(),
            _ => value,
        };
        self.b.store(ptr, value, None, []).unwrap();
    }

    /// Whether `buf` is an [`Elem::Act`] stored as bf16.
    pub fn is_bf16_act(&self, buf: Buf) -> bool {
        buf.act && buf.elem == Elem::U16
    }

    /// A workgroup array of `len` f32 (`float_elems`) or u32.
    pub fn shared(&mut self, len: u32, float_elems: bool) -> Shared {
        let ty = if float_elems { self.t.f32 } else { self.t.u32 };
        let n = self.u(len);
        let arr = self.b.type_array(ty, n);
        let p = self.ptr(spirv::StorageClass::Workgroup, arr);
        let var = self.b.id();
        self.b.module_mut().types_global_values.push(Instruction::new(
            spirv::Op::Variable,
            Some(p),
            Some(var),
            vec![Operand::StorageClass(spirv::StorageClass::Workgroup)],
        ));
        self.globals.push(var);
        let ptr = self.ptr(spirv::StorageClass::Workgroup, ty);
        Shared { var, ptr, ty }
    }

    /// A workgroup array of `len` `uvec4` (16 bytes: eight bf16).
    pub fn shared_vec4(&mut self, len: u32) -> Shared {
        let ty = self.t.uvec4;
        let n = self.u(len);
        let arr = self.b.type_array(ty, n);
        let p = self.ptr(spirv::StorageClass::Workgroup, arr);
        let var = self.b.id();
        self.b.module_mut().types_global_values.push(Instruction::new(
            spirv::Op::Variable,
            Some(p),
            Some(var),
            vec![Operand::StorageClass(spirv::StorageClass::Workgroup)],
        ));
        self.globals.push(var);
        let ptr = self.ptr(spirv::StorageClass::Workgroup, ty);
        Shared { var, ptr, ty }
    }

    pub fn sld(&mut self, sh: Shared, index: Word) -> Word {
        let p = self.b.access_chain(sh.ptr, None, sh.var, [index]).unwrap();
        self.b.load(sh.ty, None, p, None, []).unwrap()
    }

    pub fn sst(&mut self, sh: Shared, index: Word, value: Word) {
        let p = self.b.access_chain(sh.ptr, None, sh.var, [index]).unwrap();
        self.b.store(p, value, None, []).unwrap();
    }

    /// `sh[index][component] = value` in a [`Kernel::shared_vec4`] array (a
    /// `u32`; the component may be computed).
    pub fn sst_comp(&mut self, sh: Shared, index: Word, component: Word, value: Word) {
        let ptr = self.ptr(spirv::StorageClass::Workgroup, self.t.u32);
        let p = self.b.access_chain(ptr, None, sh.var, [index, component]).unwrap();
        self.b.store(p, value, None, []).unwrap();
    }

    fn builtin(&mut self, which: spirv::BuiltIn, vec3: bool) -> Word {
        let key = which as u32;
        if let Some(&v) = self.builtins.get(&key) {
            return v;
        }
        let ty = if vec3 { self.t.uvec3 } else { self.t.u32 };
        let p = self.ptr(spirv::StorageClass::Input, ty);
        let var = self.b.id();
        self.b.module_mut().types_global_values.push(Instruction::new(
            spirv::Op::Variable,
            Some(p),
            Some(var),
            vec![Operand::StorageClass(spirv::StorageClass::Input)],
        ));
        self.b.decorate(var, spirv::Decoration::BuiltIn, [Operand::BuiltIn(which)]);
        self.interface.push(var);
        self.builtins.insert(key, var);
        var
    }

    fn builtin_component(&mut self, which: spirv::BuiltIn, component: u32) -> Word {
        let var = self.builtin(which, true);
        let v = self.b.load(self.t.uvec3, None, var, None, []).unwrap();
        self.b.composite_extract(self.t.u32, None, v, [component]).unwrap()
    }

    /// `gl_LocalInvocationID.x`.
    pub fn local_id(&mut self) -> Word {
        self.builtin_component(spirv::BuiltIn::LocalInvocationId, 0)
    }
    /// `gl_WorkGroupID.{x,y}`.
    pub fn group_id(&mut self, component: u32) -> Word {
        self.builtin_component(spirv::BuiltIn::WorkgroupId, component)
    }
    /// `gl_NumWorkGroups.{x,y}`.
    pub fn num_groups(&mut self, component: u32) -> Word {
        self.builtin_component(spirv::BuiltIn::NumWorkgroups, component)
    }
    /// The invocation's index over the whole grid, `flat_group · local_size +
    /// local_id`: right also when a grid wider than 65535 groups is folded
    /// over `y` (`gl_GlobalInvocationID.x` alone repeats itself there).
    pub fn global_id(&mut self) -> Word {
        let g = self.flat_group();
        let ls = self.u(self.local_size);
        let base = self.imul(g, ls);
        let l = self.local_id();
        self.iadd(base, l)
    }
    /// The workgroup index of a 2-D grid, `y · gx + x`: a grid wider than the
    /// 65535 groups of one dimension is folded over `y`.
    pub fn flat_group(&mut self) -> Word {
        let x = self.group_id(0);
        let y = self.group_id(1);
        let gx = self.num_groups(0);
        let yx = self.imul(y, gx);
        self.iadd(yx, x)
    }
    /// `gl_SubgroupID`.
    pub fn subgroup_id(&mut self) -> Word {
        let var = self.builtin(spirv::BuiltIn::SubgroupId, false);
        self.b.load(self.t.u32, None, var, None, []).unwrap()
    }
    /// `gl_SubgroupInvocationID`.
    pub fn lane(&mut self) -> Word {
        let var = self.builtin(spirv::BuiltIn::SubgroupLocalInvocationId, false);
        self.b.load(self.t.u32, None, var, None, []).unwrap()
    }

    /// A function variable, declared at the head of the entry block.
    fn var(&mut self, ty: Word) -> Var {
        let p = self.ptr(spirv::StorageClass::Function, ty);
        let var = self.b.id();
        let inst = Instruction::new(spirv::Op::Variable, Some(p), Some(var), vec![Operand::StorageClass(spirv::StorageClass::Function)]);
        let f = self.b.selected_function().expect("inside the function");
        self.b.module_mut().functions[f].blocks[0].instructions.insert(0, inst);
        Var { var, ty }
    }
    pub fn var_u32(&mut self, init: Word) -> Var {
        let v = self.var(self.t.u32);
        self.set(v, init);
        v
    }
    pub fn var_f32(&mut self, init: Word) -> Var {
        let v = self.var(self.t.f32);
        self.set(v, init);
        v
    }
    pub fn get(&mut self, v: Var) -> Word {
        self.b.load(v.ty, None, v.var, None, []).unwrap()
    }
    pub fn set(&mut self, v: Var, value: Word) {
        self.b.store(v.var, value, None, []).unwrap();
    }

    /// A function variable of any type (a cooperative matrix, say), initialized.
    /// A function variable of type `uvec4`.
    pub fn var_uvec4(&mut self, init: Word) -> Var {
        let ty = self.t.uvec4;
        self.var_of(ty, init)
    }

    pub fn var_of(&mut self, ty: Word, init: Word) -> Var {
        let v = self.var(ty);
        self.set(v, init);
        v
    }

    // ── cooperative matrices (VK_KHR_cooperative_matrix) ──────────────────

    /// `OpTypeCooperativeMatrixKHR` of subgroup scope: `rows × cols` of
    /// `elem`, used as `A` (0), `B` (1) or the accumulator (2).
    pub fn coopmat_type(&mut self, elem: CoopElem, rows: u32, cols: u32, usage: u32) -> Word {
        self.coopmat_type_scoped(elem, rows, cols, usage, false)
    }

    /// Same, of workgroup scope when `workgroup` (`VK_NV_cooperative_matrix2`:
    /// the whole workgroup holds one matrix, flexible dimensions).
    pub fn coopmat_type_scoped(&mut self, elem: CoopElem, rows: u32, cols: u32, usage: u32, workgroup: bool) -> Word {
        self.uses_coopmat = true;
        self.uses_coopmat2 |= workgroup;
        let comp = match elem {
            CoopElem::Bf16 => {
                self.uses_bf16 = true;
                self.b.type_float(16, Some(spirv::FPEncoding::BFloat16KHR))
            }
            CoopElem::F16 => {
                self.uses_f16 = true;
                self.b.type_float(16, None)
            }
            CoopElem::F32 => self.t.f32,
            CoopElem::U8 => {
                self.uses_u8 = true;
                if self.t.u8 == 0 {
                    self.t.u8 = self.b.type_int(8, 0);
                }
                self.t.u8
            }
            CoopElem::U32 => self.t.u32,
        };
        let scope = self.u(if workgroup { SCOPE_WORKGROUP } else { SCOPE_SUBGROUP });
        let r = self.u(rows);
        let c = self.u(cols);
        let us = self.u(usage);
        self.b.type_cooperative_matrix_khr(comp, scope, r, c, us)
    }

    /// The accumulator `ty` filled with zero.
    pub fn coopmat_zero(&mut self, ty: Word) -> Word {
        let z = self.f(0.0);
        self.b.constant_composite(ty, [z])
    }

    /// Load a matrix from `buf[index]` on, `stride` elements of the buffer
    /// between rows (row-major) or columns (column-major).
    pub fn coop_load(&mut self, ty: Word, buf: Buf, index: Word, column_major: bool, stride: u32) -> Word {
        let ptr = self.buf_ptr(buf, index);
        let layout = self.u(column_major as u32);
        let st = self.u(stride);
        self.b.cooperative_matrix_load_khr(ty, None, ptr, layout, Some(st), None, []).unwrap()
    }

    /// Load a matrix from workgroup memory, `sh[index]` on, `stride` elements
    /// of the array between rows (row-major) or columns (column-major).
    pub fn coop_load_shared(&mut self, ty: Word, sh: Shared, index: Word, column_major: bool, stride: u32) -> Word {
        let ptr = self.b.access_chain(sh.ptr, None, sh.var, [index]).unwrap();
        let layout = self.u(column_major as u32);
        let st = self.u(stride);
        self.b.cooperative_matrix_load_khr(ty, None, ptr, layout, Some(st), None, []).unwrap()
    }

    /// Store a matrix into workgroup memory from `sh[index]` on, row-major.
    pub fn coop_store_shared(&mut self, sh: Shared, index: Word, value: Word, stride: u32) {
        let ptr = self.b.access_chain(sh.ptr, None, sh.var, [index]).unwrap();
        let layout = self.u(0);
        let st = self.u(stride);
        self.b.cooperative_matrix_store_khr(ptr, value, layout, Some(st), None, []).unwrap();
    }

    // ── tensor addressing (VK_NV_cooperative_matrix2) ─────────────────────

    /// A 2-D tensor layout type; out-of-bounds elements read as a constant (0).
    pub fn tensor_layout_type(&mut self) -> Word {
        self.uses_tensor = true;
        let dim = self.u(2);
        let clamp = self.u(spirv::TensorClampMode::Constant as u32);
        self.b.type_tensor_layout_nv(dim, clamp)
    }

    /// A 2-D tensor view type that swaps the two dimensions (a transpose).
    pub fn tensor_view_transpose_type(&mut self) -> Word {
        self.uses_tensor = true;
        let dim = self.u(2);
        let f = self.b.constant_false(self.t.boolean);
        let p1 = self.u(1);
        let p0 = self.u(0);
        self.b.type_tensor_view_nv(dim, f, [p1, p0])
    }

    /// A layout of `ty` over a row-major `rows × cols` tensor.
    pub fn tensor_layout(&mut self, ty: Word, rows: Word, cols: Word) -> Word {
        let l = self.b.create_tensor_layout_nv(ty, None).unwrap();
        self.b.tensor_layout_set_dimension_nv(ty, None, l, [rows, cols]).unwrap()
    }

    /// The `rows × cols` block of `layout` at `(r0, c0)`.
    pub fn tensor_slice(&mut self, ty: Word, layout: Word, r0: Word, rows: Word, c0: Word, cols: Word) -> Word {
        self.b.tensor_layout_slice_nv(ty, None, layout, [r0, rows, c0, cols]).unwrap()
    }

    pub fn tensor_view(&mut self, ty: Word) -> Word {
        self.b.create_tensor_view_nv(ty, None).unwrap()
    }

    /// Load a matrix through a tensor layout (and a view), from `buf` element 0;
    /// `init` provides the type's elements for what the layout leaves out.
    pub fn coop_load_tensor(&mut self, ty: Word, buf: Buf, init: Word, layout: Word, view: Option<Word>) -> Word {
        let zero = self.u(0);
        let ptr = self.buf_ptr(buf, zero);
        match view {
            Some(v) => self
                .b
                .cooperative_matrix_load_tensor_nv(ty, None, ptr, init, layout, spirv::MemoryAccess::NONE, spirv::TensorAddressingOperands::TENSOR_VIEW, [Operand::IdRef(v)])
                .unwrap(),
            None => self
                .b
                .cooperative_matrix_load_tensor_nv(ty, None, ptr, init, layout, spirv::MemoryAccess::NONE, spirv::TensorAddressingOperands::NONE, [])
                .unwrap(),
        }
    }

    /// The matrix `ty` filled with zero (any use, any element type).
    pub fn coopmat_null(&mut self, ty: Word) -> Word {
        self.b.constant_null(ty)
    }

    /// `a·b + c`.
    pub fn coop_muladd(&mut self, ty: Word, a: Word, b: Word, c: Word) -> Word {
        self.b.cooperative_matrix_mul_add_khr(ty, None, a, b, c, None).unwrap()
    }
    /// `value` converted to the matrix type `ty` (same use, another element
    /// type: an f32 accumulator to bf16 and back).
    pub fn coop_convert(&mut self, ty: Word, value: Word) -> Word {
        self.b.f_convert(ty, None, value).unwrap()
    }
    /// `m · s`, `s` an f32 scalar.
    pub fn coop_scale(&mut self, ty: Word, m: Word, s: Word) -> Word {
        self.b.matrix_times_scalar(ty, None, m, s).unwrap()
    }
    /// `a − b`, element by element.
    pub fn coop_sub(&mut self, ty: Word, a: Word, b: Word) -> Word {
        self.b.f_sub(ty, None, a, b).unwrap()
    }
    /// `a + b`, element by element.
    pub fn coop_add(&mut self, ty: Word, a: Word, b: Word) -> Word {
        self.b.f_add(ty, None, a, b).unwrap()
    }
    /// Element `i` of a `u32` cooperative matrix held by this invocation (the element's place in the matrix is the
    /// implementation's: load a matrix of indices to learn it).
    pub fn coop_elem_u32(&mut self, m: Word, i: u32) -> Word {
        self.b.composite_extract(self.t.u32, None, m, [i]).unwrap()
    }
    /// The f16 matrix `ty` whose invocation's elements are the halves of `words` in order (element `2d` the low half of
    /// `words[d]`, `2d + 1` its high half; where each element sits in the matrix is the implementation's: on ANV an A
    /// matrix's element `2i + h` is row `lane / 8 + 2i`, column `2 (lane % 8) + h` at 16 lanes).
    pub fn coop_from_words(&mut self, ty: Word, words: &[Word]) -> Word {
        let mut m = self.b.constant_null(ty);
        for (d, &w) in words.iter().enumerate() {
            let h = self.h2_from_bits(w);
            for e in 0..2u32 {
                let x = self.b.composite_extract(self.t.f16, None, h, [e]).unwrap();
                m = self.b.composite_insert(ty, None, x, m, [2 * d as u32 + e]).unwrap();
            }
        }
        m
    }
    /// One gfx11 input fragment per lane. K is contiguous in each byte quartet.
    pub fn coop_from_bytes(&mut self, ty: Word, words: [Word;4]) -> Word {
        assert!(self.t.u8 != 0);
        let mut m = self.b.constant_null(ty);
        for (i,w) in words.into_iter().enumerate() {
            for j in 0..4 {
                let shift = self.u(j*8);
                let x = self.shr(w,shift);
                let byte = self.b.u_convert(self.t.u8,None,x).unwrap();
                m = self.b.composite_insert(ty,None,byte,m,[i as u32*4+j]).unwrap();
            }
        }
        m
    }

    /// The f32 matrix `m` (`n` elements an invocation) converted to the f16 matrix `ty` element by element (composite extracts
    /// and inserts instead of one conversion of the whole matrix: on ANV the conversion takes the matrix as one vector, which
    /// keeps every accumulator whole at a loop's exit).
    pub fn coop_to_f16_elems(&mut self, ty: Word, m: Word, n: u32) -> Word {
        self.h2_type();
        let f32t = self.t.f32;
        let mut o = self.b.constant_null(ty);
        for e in 0..n {
            let x = self.b.composite_extract(f32t, None, m, [e]).unwrap();
            let h = self.b.f_convert(self.t.f16, None, x).unwrap();
            o = self.b.composite_insert(ty, None, h, o, [e]).unwrap();
        }
        o
    }
    /// An unsigned-integer matrix converted to f32 (same use).
    pub fn coop_u2f(&mut self, ty: Word, m: Word) -> Word {
        self.b.convert_u_to_f(ty, None, m).unwrap()
    }
    /// `a − b`, element by element, on integer matrices.
    pub fn coop_isub(&mut self, ty: Word, a: Word, b: Word) -> Word {
        self.b.i_sub(ty, None, a, b).unwrap()
    }
    /// An integer matrix read as two's complement, converted to f32 (same use).
    pub fn coop_s2f(&mut self, ty: Word, m: Word) -> Word {
        self.b.convert_s_to_f(ty, None, m).unwrap()
    }
    /// Element `i` of an `f32` cooperative matrix held by this invocation.
    pub fn coop_elem_f32(&mut self, m: Word, i: u32) -> Word {
        self.b.composite_extract(self.t.f32, None, m, [i]).unwrap()
    }
    /// The dot product of four signed bytes packed in `a` and four unsigned bytes packed in `b`, as a 32-bit integer
    /// (`OpSUDot`, `SPV_KHR_integer_dot_product`; the device's `shaderIntegerDotProduct`; from vk-g31-decode).
    pub fn su_dot4(&mut self, a: Word, b: Word) -> Word {
        self.uses_idot = true;
        self.b.su_dot(self.t.u32, None, a, b, Some(spirv::PackedVectorFormat::PackedVectorFormat4x8Bit)).unwrap()
    }
    /// `f32` to a signed 32-bit integer (in a `u32`), truncating toward zero.
    pub fn f2s(&mut self, a: Word) -> Word {
        self.b.convert_f_to_s(self.t.u32, None, a).unwrap()
    }
    /// `f32` to `u32`, truncating (callers add the rounding offset).
    pub fn f2u(&mut self, a: Word) -> Word {
        self.b.convert_f_to_u(self.t.u32, None, a).unwrap()
    }
    /// `a / b`, element by element.
    pub fn coop_div(&mut self, ty: Word, a: Word, b: Word) -> Word {
        self.b.f_div(ty, None, a, b).unwrap()
    }
    /// The `u32` and `f32` scalar types (parameters of the helper functions).
    pub fn ty_u32(&self) -> Word {
        self.t.u32
    }
    pub fn ty_f32(&self) -> Word {
        self.t.f32
    }
    /// `a · b`, element by element (two matrices of the same type).
    pub fn coop_mul(&mut self, ty: Word, a: Word, b: Word) -> Word {
        self.b.f_mul(ty, None, a, b).unwrap()
    }
    /// Store a matrix into `buf` from `buf[index]` on, `stride` elements of
    /// the buffer between rows (row-major).
    pub fn coop_store(&mut self, buf: Buf, index: Word, value: Word, stride: u32) {
        let ptr = self.buf_ptr(buf, index);
        let layout = self.u(0);
        let st = self.u(stride);
        self.b.cooperative_matrix_store_khr(ptr, value, layout, Some(st), None, []).unwrap();
    }


    // ── VK_NV_cooperative_matrix2: reductions and per-element operations ──

    /// A function of scalar parameters returning one value, emitted beside `main` (the builder returns to `main`'s
    /// current block afterwards); `key` names it, a second request with the same key gives the first function back.
    pub fn helper_fn(&mut self, key: u32, ret: Word, params: &[Word], body: impl FnOnce(&mut Kernel, &[Word]) -> Word) -> Word {
        if let Some(&f) = self.helpers.get(&key) {
            return f;
        }
        let f = self.b.selected_function().expect("inside the function");
        let blk = self.b.selected_block().expect("inside a block");
        self.b.select_function(None).unwrap();
        let ty = self.b.type_function(ret, params.to_vec());
        let id = self.b.begin_function(ret, None, spirv::FunctionControl::NONE, ty).unwrap();
        let ps: Vec<Word> = params.iter().map(|&t| self.b.function_parameter(t).unwrap()).collect();
        self.b.begin_block(None).unwrap();
        let r = body(self, &ps);
        self.b.ret_value(r).unwrap();
        self.b.end_function().unwrap();
        self.b.select_function(Some(f)).unwrap();
        self.b.select_block(Some(blk)).unwrap();
        self.helpers.insert(key, id);
        id
    }

    /// `OpCooperativeMatrixReduceNV`: the rows (`row`), columns or both of `m` combined by `combine` (a two-scalar function,
    /// see [`Kernel::helper_fn`]), into a matrix of type `ty` (a reduced dimension is smeared over the result's width).
    pub fn coop_reduce(&mut self, ty: Word, m: Word, rows: bool, cols: bool, combine: Word) -> Word {
        self.uses_coopmat2 = true;
        self.uses_cm2_ops = true;
        let mut mode = spirv::CooperativeMatrixReduce::empty();
        if rows {
            mode |= spirv::CooperativeMatrixReduce::ROW;
        }
        if cols {
            mode |= spirv::CooperativeMatrixReduce::COLUMN;
        }
        self.b.cooperative_matrix_reduce_nv(ty, None, m, mode, combine).unwrap()
    }

    /// `OpCooperativeMatrixPerElementOpNV`: `func(row, col, element, extra…)` over every element of `m` (a function of two
    /// `u32` and an `f32`, then the `extra` operands' types, returning an `f32`).
    pub fn coop_per_element(&mut self, ty: Word, m: Word, func: Word, extra: &[Word]) -> Word {
        self.uses_coopmat2 = true;
        self.uses_cm2_ops = true;
        let id = self.b.id();
        let mut ops = vec![Operand::IdRef(m), Operand::IdRef(func)];
        ops.extend(extra.iter().map(|&e| Operand::IdRef(e)));
        let inst = Instruction::new(spirv::Op::CooperativeMatrixPerElementOpNV, Some(ty), Some(id), ops);
        self.b.insert_into_block(rspirv::dr::InsertPoint::End, inst).unwrap();
        id
    }

    /// Element 0 of the matrix `m` of type `ty` as an `f32` (after a full reduction every element holds the same value, so
    /// the workgroup agrees on it: a uniform branch condition).
    pub fn coop_first(&mut self, ty: Word, m: Word) -> Word {
        let v = self.var(ty);
        self.set(v, m);
        let p = self.ptr(spirv::StorageClass::Function, self.t.f32);
        let z = self.u(0);
        let e = self.b.access_chain(p, None, v.var, [z]).unwrap();
        self.b.load(self.t.f32, None, e, None, []).unwrap()
    }

    /// Store `value` through a tensor layout (and a view) into `buf` from its element `base` on.
    pub fn coop_store_tensor(&mut self, buf: Buf, base: Word, value: Word, layout: Word, view: Option<Word>) {
        let ptr = self.buf_ptr(buf, base);
        match view {
            Some(v) => self.b.cooperative_matrix_store_tensor_nv(ptr, value, layout, spirv::MemoryAccess::NONE, spirv::TensorAddressingOperands::TENSOR_VIEW, [Operand::IdRef(v)]).unwrap(),
            None => self.b.cooperative_matrix_store_tensor_nv(ptr, value, layout, spirv::MemoryAccess::NONE, spirv::TensorAddressingOperands::NONE, []).unwrap(),
        }
    }

    /// Like [`Kernel::coop_load_tensor`] from `buf` element `base` on.
    pub fn coop_load_tensor_at(&mut self, ty: Word, buf: Buf, base: Word, init: Word, layout: Word, view: Option<Word>) -> Word {
        let ptr = self.buf_ptr(buf, base);
        match view {
            Some(v) => self.b.cooperative_matrix_load_tensor_nv(ty, None, ptr, init, layout, spirv::MemoryAccess::NONE, spirv::TensorAddressingOperands::TENSOR_VIEW, [Operand::IdRef(v)]).unwrap(),
            None => self.b.cooperative_matrix_load_tensor_nv(ty, None, ptr, init, layout, spirv::MemoryAccess::NONE, spirv::TensorAddressingOperands::NONE, []).unwrap(),
        }
    }

    /// An f16 (or bf16, per `elem`) scalar constant from an f32 value, for the matrices of that element type.
    pub fn coopmat_fill(&mut self, ty: Word, elem: CoopElem, v: f32) -> Word {
        let c = match elem {
            CoopElem::F32 => self.f(v),
            CoopElem::U32 => self.u(v as u32),
            CoopElem::U8 => {
                self.uses_u8 = true;
                if self.t.u8 == 0 {
                    self.t.u8 = self.b.type_int(8, 0);
                }
                let t = self.t.u8;
                self.b.constant_bit32(t, v as u32)
            }
            CoopElem::F16 => {
                let t = self.b.type_float(16, None);
                self.b.constant_bit32(t, half_bits(v))
            }
            CoopElem::Bf16 => {
                let t = self.b.type_float(16, Some(spirv::FPEncoding::BFloat16KHR));
                self.b.constant_bit32(t, v.to_bits() >> 16)
            }
        };
        self.b.constant_composite(ty, [c])
    }

    // ── control flow ──────────────────────────────────────────────────────

    /// `if cond { then }`.
    pub fn if_(&mut self, cond: Word, then: impl FnOnce(&mut Kernel)) {
        let then_l = self.b.id();
        let merge = self.b.id();
        self.b.selection_merge(merge, spirv::SelectionControl::NONE).unwrap();
        self.b.branch_conditional(cond, then_l, merge, []).unwrap();
        self.b.begin_block(Some(then_l)).unwrap();
        then(self);
        self.b.branch(merge).unwrap();
        self.b.begin_block(Some(merge)).unwrap();
    }

    /// `if cond { return }`: the invocation (the whole workgroup when `cond` is uniform over it, as before a barrier it must be)
    /// leaves the kernel.
    pub fn return_if(&mut self, cond: Word) {
        let ret_l = self.b.id();
        let merge = self.b.id();
        self.b.selection_merge(merge, spirv::SelectionControl::NONE).unwrap();
        self.b.branch_conditional(cond, ret_l, merge, []).unwrap();
        self.b.begin_block(Some(ret_l)).unwrap();
        self.b.ret().unwrap();
        self.b.begin_block(Some(merge)).unwrap();
    }

    /// `if cond { then } else { other }`.
    pub fn if_else(&mut self, cond: Word, then: impl FnOnce(&mut Kernel), other: impl FnOnce(&mut Kernel)) {
        let then_l = self.b.id();
        let else_l = self.b.id();
        let merge = self.b.id();
        self.b.selection_merge(merge, spirv::SelectionControl::NONE).unwrap();
        self.b.branch_conditional(cond, then_l, else_l, []).unwrap();
        self.b.begin_block(Some(then_l)).unwrap();
        then(self);
        self.b.branch(merge).unwrap();
        self.b.begin_block(Some(else_l)).unwrap();
        other(self);
        self.b.branch(merge).unwrap();
        self.b.begin_block(Some(merge)).unwrap();
    }

    /// `atomicAdd(buf[index], value)` at device scope, acquire-release on storage memory; the value before.
    pub fn atomic_add_dev(&mut self, buf: Buf, index: Word, value: Word) -> Word {
        let ptr = self.buf_ptr(buf, index);
        let scope = self.u(1);
        let sem = self.u(0x8 | 0x40);
        self.b.atomic_i_add(self.t.u32, None, ptr, scope, sem, value).unwrap()
    }

    /// `atomicLoad(buf[index])` at device scope, acquire on storage memory.
    pub fn atomic_load_dev(&mut self, buf: Buf, index: Word) -> Word {
        let ptr = self.buf_ptr(buf, index);
        let scope = self.u(1);
        let sem = self.u(0x2 | 0x40);
        self.b.atomic_load(self.t.u32, None, ptr, scope, sem).unwrap()
    }

    /// Spin until `buf[index] >= target` (an atomic load each turn) or `limit` turns; the turns taken.
    pub fn spin_until_ge(&mut self, buf: Buf, index: Word, target: Word, limit: u32) -> Word {
        let zero = self.u(0);
        let n = self.var_u32(zero);
        let header = self.b.id();
        let check = self.b.id();
        let body_l = self.b.id();
        let cont = self.b.id();
        let merge = self.b.id();
        self.b.branch(header).unwrap();
        self.b.begin_block(Some(header)).unwrap();
        self.b.loop_merge(merge, cont, spirv::LoopControl::NONE, []).unwrap();
        self.b.branch(check).unwrap();
        self.b.begin_block(Some(check)).unwrap();
        let v = self.atomic_load_dev(buf, index);
        let low = self.ult(v, target);
        let nv = self.get(n);
        let lim = self.u(limit);
        let under = self.ult(nv, lim);
        let go = self.land(low, under);
        self.b.branch_conditional(go, body_l, merge, []).unwrap();
        self.b.begin_block(Some(body_l)).unwrap();
        let one = self.u(1);
        let nv2 = self.iadd(nv, one);
        self.set(n, nv2);
        self.b.branch(cont).unwrap();
        self.b.begin_block(Some(cont)).unwrap();
        self.b.branch(header).unwrap();
        self.b.begin_block(Some(merge)).unwrap();
        self.get(n)
    }

    /// `for (i = start; i < end; i += step) body(i)`, all `u32`.
    pub fn for_(&mut self, start: Word, end: Word, step: Word, body: impl FnOnce(&mut Kernel, Word)) {
        let i = self.var_u32(start);
        let header = self.b.id();
        let check = self.b.id();
        let body_l = self.b.id();
        let cont = self.b.id();
        let merge = self.b.id();
        self.b.branch(header).unwrap();
        self.b.begin_block(Some(header)).unwrap();
        self.b.loop_merge(merge, cont, spirv::LoopControl::NONE, []).unwrap();
        self.b.branch(check).unwrap();
        self.b.begin_block(Some(check)).unwrap();
        let iv = self.get(i);
        let c = self.ult(iv, end);
        self.b.branch_conditional(c, body_l, merge, []).unwrap();
        self.b.begin_block(Some(body_l)).unwrap();
        let iv = self.get(i);
        body(self, iv);
        self.b.branch(cont).unwrap();
        self.b.begin_block(Some(cont)).unwrap();
        let iv = self.get(i);
        let next = self.iadd(iv, step);
        self.set(i, next);
        self.b.branch(header).unwrap();
        self.b.begin_block(Some(merge)).unwrap();
    }

    /// `OpControlBarrier(Workgroup, Workgroup, AcquireRelease | Uniform | Workgroup)`:
    /// the workgroup meets, and every write to a storage buffer or to
    /// workgroup memory before it is visible after it.
    pub fn barrier(&mut self) {
        let s = self.u(SCOPE_WORKGROUP);
        let m = self.u(SEMANTICS_WG);
        self.b.control_barrier(s, s, m).unwrap();
    }

    /// `OpControlBarrier(Workgroup, Workgroup, AcquireRelease | Workgroup)`: [`Kernel::barrier`] for workgroup memory only (the
    /// storage buffers' writes not ordered; brw then emits the `slm` fence alone, not the `ugm` one: Fable's revue 4, B4).
    /// `OpMemoryBarrier(scope, semantics)` as given (measurement: what a compiler keeps of it, e.g. a scheduling fence).
    pub fn memory_barrier_raw(&mut self, scope: u32, semantics: u32) {
        let s = self.u(scope);
        let m = self.u(semantics);
        self.b.memory_barrier(s, m).unwrap();
    }
    /// `OpControlBarrier(exec, mem, semantics)` as given (measurement).
    pub fn control_barrier_raw(&mut self, exec: u32, mem: u32, semantics: u32) {
        let e = self.u(exec);
        let s = self.u(mem);
        let m = self.u(semantics);
        self.b.control_barrier(e, s, m).unwrap();
    }
    pub fn barrier_slm(&mut self) {
        let s = self.u(SCOPE_WORKGROUP);
        let m = self.u(0x8 | 0x100);
        self.b.control_barrier(s, s, m).unwrap();
    }
    /// Synchronize a workgroup tile held entirely in workgroup memory.
    pub fn shared_barrier(&mut self) {
        let scope = self.u(SCOPE_WORKGROUP);
        let semantics = self.u(0x108); // AcquireRelease | WorkgroupMemory
        self.b.control_barrier(scope, scope, semantics).unwrap();
    }

    /// `OpControlBarrier(Subgroup, Subgroup, AcquireRelease | Uniform | Workgroup)`:
    /// the subgroup meets, and its writes to workgroup memory before it are
    /// visible to its lanes after it (`subgroupBarrier()`).
    pub fn sg_barrier(&mut self) {
        let s = self.u(SCOPE_SUBGROUP);
        let m = self.u(SEMANTICS_WG);
        self.b.control_barrier(s, s, m).unwrap();
    }

    // ── subgroup and workgroup reductions ────────────────────────────────

    /// The u32 `v` of lane `lane` of the subgroup (`OpGroupNonUniformShuffle`; every lane active).
    pub fn sg_shuffle(&mut self, v: Word, lane: Word) -> Word {
        self.uses_shuffle = true;
        let s = self.u(SCOPE_SUBGROUP);
        self.b.group_non_uniform_shuffle(self.t.u32, None, s, v, lane).unwrap()
    }
    /// Inclusive prefix sum of a `u32` over the subgroup's lanes (`OpGroupNonUniformIAdd`, `InclusiveScan`).
    pub fn sg_iscan(&mut self, v: Word) -> Word {
        let s = self.u(SCOPE_SUBGROUP);
        self.b.group_non_uniform_i_add(self.t.u32, None, s, spirv::GroupOperation::InclusiveScan, v, None).unwrap()
    }
    pub fn sg_fadd(&mut self, v: Word) -> Word {
        let s = self.u(SCOPE_SUBGROUP);
        self.b.group_non_uniform_f_add(self.t.f32, None, s, spirv::GroupOperation::Reduce, v, None).unwrap()
    }
    /// Sum over clusters of `size` consecutive lanes (`ClusteredReduce`): every
    /// lane gets its cluster's sum.
    pub fn sg_fadd_clustered(&mut self, v: Word, size: u32) -> Word {
        self.uses_clustered = true;
        let s = self.u(SCOPE_SUBGROUP);
        let c = self.u(size);
        self.b.group_non_uniform_f_add(self.t.f32, None, s, spirv::GroupOperation::ClusteredReduce, v, Some(c)).unwrap()
    }
    /// Maximum over clusters of `size` consecutive lanes.
    pub fn sg_fmax_clustered(&mut self, v: Word, size: u32) -> Word {
        self.uses_clustered = true;
        let s = self.u(SCOPE_SUBGROUP);
        let c = self.u(size);
        self.b.group_non_uniform_f_max(self.t.f32, None, s, spirv::GroupOperation::ClusteredReduce, v, Some(c)).unwrap()
    }
    pub fn sg_fmax(&mut self, v: Word) -> Word {
        let s = self.u(SCOPE_SUBGROUP);
        self.b.group_non_uniform_f_max(self.t.f32, None, s, spirv::GroupOperation::Reduce, v, None).unwrap()
    }
    pub fn sg_sum_u32(&mut self, v: Word, exclusive: bool) -> Word {
        let s = self.u(SCOPE_SUBGROUP);
        let op = if exclusive { spirv::GroupOperation::ExclusiveScan } else { spirv::GroupOperation::Reduce };
        self.b.group_non_uniform_i_add(self.t.u32, None, s, op, v, None).unwrap()
    }
    pub fn sg_umin(&mut self, v: Word) -> Word {
        let s = self.u(SCOPE_SUBGROUP);
        self.b.group_non_uniform_u_min(self.t.u32, None, s, spirv::GroupOperation::Reduce, v, None).unwrap()
    }

    /// Workgroup reduction (`add` or `max`) of one f32 per invocation; every
    /// invocation gets the result. `scratch` holds `subgroups() + 1` floats.
    /// The subgroups reduce in registers; lane 0 of the workgroup then folds
    /// the partials in order — no tree under a barrier.
    pub fn wg_reduce(&mut self, v: Word, scratch: Shared, max: bool) -> Word {
        let r = if max { self.sg_fmax(v) } else { self.sg_fadd(v) };
        let g = self.subgroups();
        if g == 1 {
            return r;
        }
        let lane = self.lane();
        let sgid = self.subgroup_id();
        let zero = self.u(0);
        let first_lane = self.ieq(lane, zero);
        self.if_(first_lane, |k| k.sst(scratch, sgid, r));
        self.barrier();
        let lid = self.local_id();
        let first = self.ieq(lid, zero);
        self.if_(first, |k| {
            let z = k.u(0);
            let acc = k.sld(scratch, z);
            let acc_v = k.var_f32(acc);
            let one = k.u(1);
            let end = k.u(g);
            k.for_(one, end, one, |k, j| {
                let a = k.get(acc_v);
                let p = k.sld(scratch, j);
                let s = if max { k.fmax(a, p) } else { k.fadd(a, p) };
                k.set(acc_v, s);
            });
            let a = k.get(acc_v);
            let slot = k.u(g);
            k.sst(scratch, slot, a);
        });
        self.barrier();
        let slot = self.u(g);
        let res = self.sld(scratch, slot);
        // The scratch can be reused right after.
        self.barrier();
        res
    }

    /// Workgroup minimum of one `u32` per invocation, same pattern as
    /// [`Self::wg_reduce`]; `scratch` holds `subgroups() + 1` u32.
    pub fn wg_umin(&mut self, v: Word, scratch: Shared) -> Word {
        let r = self.sg_umin(v);
        let g = self.subgroups();
        if g == 1 {
            return r;
        }
        let lane = self.lane();
        let sgid = self.subgroup_id();
        let zero = self.u(0);
        let first_lane = self.ieq(lane, zero);
        self.if_(first_lane, |k| k.sst(scratch, sgid, r));
        self.barrier();
        let lid = self.local_id();
        let first = self.ieq(lid, zero);
        self.if_(first, |k| {
            let z = k.u(0);
            let acc = k.sld(scratch, z);
            let acc_v = k.var_u32(acc);
            let one = k.u(1);
            let end = k.u(g);
            k.for_(one, end, one, |k, j| {
                let a = k.get(acc_v);
                let p = k.sld(scratch, j);
                let lt = k.ult(p, a);
                let m = k.select_u(lt, p, a);
                k.set(acc_v, m);
            });
            let a = k.get(acc_v);
            let slot = k.u(g);
            k.sst(scratch, slot, a);
        });
        self.barrier();
        let slot = self.u(g);
        let res = self.sld(scratch, slot);
        self.barrier();
        res
    }

    // ── arithmetic ────────────────────────────────────────────────────────

    pub fn iadd(&mut self, a: Word, b: Word) -> Word {
        self.b.i_add(self.t.u32, None, a, b).unwrap()
    }
    pub fn isub(&mut self, a: Word, b: Word) -> Word {
        self.b.i_sub(self.t.u32, None, a, b).unwrap()
    }
    pub fn imul(&mut self, a: Word, b: Word) -> Word {
        self.b.i_mul(self.t.u32, None, a, b).unwrap()
    }
    pub fn udiv(&mut self, a: Word, b: Word) -> Word {
        self.b.u_div(self.t.u32, None, a, b).unwrap()
    }
    pub fn umod(&mut self, a: Word, b: Word) -> Word {
        self.b.u_mod(self.t.u32, None, a, b).unwrap()
    }
    pub fn shl(&mut self, a: Word, b: Word) -> Word {
        self.b.shift_left_logical(self.t.u32, None, a, b).unwrap()
    }
    pub fn shr(&mut self, a: Word, b: Word) -> Word {
        self.b.shift_right_logical(self.t.u32, None, a, b).unwrap()
    }
    pub fn and(&mut self, a: Word, b: Word) -> Word {
        self.b.bitwise_and(self.t.u32, None, a, b).unwrap()
    }
    pub fn xor(&mut self, a: Word, b: Word) -> Word {
        self.b.bitwise_xor(self.t.u32, None, a, b).unwrap()
    }
    /// `a·b + c` on integer matrices read as signed (`u8` storage types, two's complement values, `s32` accumulator).
    pub fn coop_muladd_signed(&mut self, ty: Word, a: Word, b: Word, c: Word) -> Word {
        let ops = spirv::CooperativeMatrixOperands::MATRIX_A_SIGNED_COMPONENTS_KHR
            | spirv::CooperativeMatrixOperands::MATRIX_B_SIGNED_COMPONENTS_KHR
            | spirv::CooperativeMatrixOperands::MATRIX_C_SIGNED_COMPONENTS_KHR
            | spirv::CooperativeMatrixOperands::MATRIX_RESULT_SIGNED_COMPONENTS_KHR;
        self.b.cooperative_matrix_mul_add_khr(ty, None, a, b, c, Some(ops)).unwrap()
    }
    pub fn or(&mut self, a: Word, b: Word) -> Word {
        self.b.bitwise_or(self.t.u32, None, a, b).unwrap()
    }
    pub fn fadd(&mut self, a: Word, b: Word) -> Word {
        let w = self.b.f_add(self.t.f32, None, a, b).unwrap();
        if self.precise {
            self.b.decorate(w, spirv::Decoration::NoContraction, []);
        }
        w
    }
    pub fn fsub(&mut self, a: Word, b: Word) -> Word {
        let w = self.b.f_sub(self.t.f32, None, a, b).unwrap();
        if self.precise {
            self.b.decorate(w, spirv::Decoration::NoContraction, []);
        }
        w
    }
    pub fn fmul(&mut self, a: Word, b: Word) -> Word {
        let w = self.b.f_mul(self.t.f32, None, a, b).unwrap();
        if self.precise {
            self.b.decorate(w, spirv::Decoration::NoContraction, []);
        }
        w
    }
    pub fn fdiv(&mut self, a: Word, b: Word) -> Word {
        self.b.f_div(self.t.f32, None, a, b).unwrap()
    }
    pub fn fneg(&mut self, a: Word) -> Word {
        self.b.f_negate(self.t.f32, None, a).unwrap()
    }
    fn glsl1(&mut self, op: u32, a: Word) -> Word {
        self.b.ext_inst(self.t.f32, None, self.glsl, op, [Operand::IdRef(a)]).unwrap()
    }
    fn glsl2(&mut self, op: u32, a: Word, b: Word) -> Word {
        self.b.ext_inst(self.t.f32, None, self.glsl, op, [Operand::IdRef(a), Operand::IdRef(b)]).unwrap()
    }
    /// `a · b + c`, fused.
    /// `a·b + c` rounded once. GLSL's `Fma` alone lets the driver split it into a product and a sum; decorated NoContraction
    /// (GLSL's `precise`) it is one operation everywhere (Arc 140V: an attention by rows and its tiles 1 ulp apart otherwise).
    pub fn fma(&mut self, a: Word, b: Word, c: Word) -> Word {
        let w = self.b.ext_inst(self.t.f32, None, self.glsl, glsl::FMA, [Operand::IdRef(a), Operand::IdRef(b), Operand::IdRef(c)]).unwrap();
        self.b.decorate(w, spirv::Decoration::NoContraction, []);
        w
    }
    pub fn exp(&mut self, a: Word) -> Word {
        self.glsl1(glsl::EXP, a)
    }
    /// Decorates the result `w` of an arithmetic instruction NoContraction (the driver may not fuse it with its operands).
    pub fn no_contract(&mut self, w: Word) -> Word {
        self.b.decorate(w, spirv::Decoration::NoContraction, []);
        w
    }
    pub fn log(&mut self, a: Word) -> Word {
        self.glsl1(glsl::LOG, a)
    }
    pub fn sin(&mut self, a: Word) -> Word {
        self.glsl1(glsl::SIN, a)
    }
    pub fn tanh(&mut self, a: Word) -> Word {
        self.glsl1(glsl::TANH, a)
    }
    pub fn cos(&mut self, a: Word) -> Word {
        self.glsl1(glsl::COS, a)
    }
    /// `|a|`.
    pub fn fabs(&mut self, a: Word) -> Word {
        self.glsl1(glsl::FABS, a)
    }
    /// `a` rounded to the nearest integer, ties to even.
    pub fn round_even(&mut self, a: Word) -> Word {
        self.glsl1(glsl::ROUND_EVEN, a)
    }
    pub fn sqrt(&mut self, a: Word) -> Word {
        self.glsl1(glsl::SQRT, a)
    }
    pub fn rsqrt(&mut self, a: Word) -> Word {
        self.glsl1(glsl::INVERSE_SQRT, a)
    }
    pub fn fmax(&mut self, a: Word, b: Word) -> Word {
        self.glsl2(glsl::FMAX, a, b)
    }
    pub fn fmin(&mut self, a: Word, b: Word) -> Word {
        self.glsl2(glsl::FMIN, a, b)
    }
    /// `1 / (1 + e^(−x))`.
    pub fn sigmoid(&mut self, x: Word) -> Word {
        let n = self.fneg(x);
        let e = self.exp(n);
        let one = self.f(1.0);
        let d = self.fadd(one, e);
        self.fdiv(one, d)
    }
    pub fn u2f(&mut self, a: Word) -> Word {
        self.b.convert_u_to_f(self.t.f32, None, a).unwrap()
    }
    /// `float(int(a))`: the `u32` read as two's complement.
    pub fn s2f(&mut self, a: Word) -> Word {
        self.b.convert_s_to_f(self.t.f32, None, a).unwrap()
    }
    pub fn bits_to_f(&mut self, a: Word) -> Word {
        self.b.bitcast(self.t.f32, None, a).unwrap()
    }
    pub fn f_to_bits(&mut self, a: Word) -> Word {
        self.b.bitcast(self.t.u32, None, a).unwrap()
    }
    /// A `uvec4` of four `u32`.
    pub fn uvec4(&mut self, c: [Word; 4]) -> Word {
        self.b.composite_construct(self.t.uvec4, None, c).unwrap()
    }
    /// Component `i` of a `uvec4`.
    pub fn comp(&mut self, v: Word, i: u32) -> Word {
        self.b.composite_extract(self.t.u32, None, v, [i]).unwrap()
    }

    // ── comparisons ───────────────────────────────────────────────────────

    pub fn ult(&mut self, a: Word, b: Word) -> Word {
        self.b.u_less_than(self.t.boolean, None, a, b).unwrap()
    }
    pub fn ieq(&mut self, a: Word, b: Word) -> Word {
        self.b.i_equal(self.t.boolean, None, a, b).unwrap()
    }
    pub fn ine(&mut self, a: Word, b: Word) -> Word {
        self.b.i_not_equal(self.t.boolean, None, a, b).unwrap()
    }
    pub fn fgt(&mut self, a: Word, b: Word) -> Word {
        self.b.f_ord_greater_than(self.t.boolean, None, a, b).unwrap()
    }
    pub fn feq(&mut self, a: Word, b: Word) -> Word {
        self.b.f_ord_equal(self.t.boolean, None, a, b).unwrap()
    }
    pub fn land(&mut self, a: Word, b: Word) -> Word {
        self.b.logical_and(self.t.boolean, None, a, b).unwrap()
    }
    pub fn b_not(&mut self, a: Word) -> Word {
        self.b.logical_not(self.t.boolean, None, a).unwrap()
    }
    pub fn lor(&mut self, a: Word, b: Word) -> Word {
        self.b.logical_or(self.t.boolean, None, a, b).unwrap()
    }
    pub fn select_u(&mut self, c: Word, a: Word, b: Word) -> Word {
        self.b.select(self.t.u32, None, c, a, b).unwrap()
    }
    pub fn select_f(&mut self, c: Word, a: Word, b: Word) -> Word {
        self.b.select(self.t.f32, None, c, a, b).unwrap()
    }

    // ── packed f16 arithmetic (`Float16`, the device's `shaderFloat16`) ─────
    // Two f16 in a `u32`, computed two at a time: on the AMD GPUs one
    // instruction does both (`v_pk_fma_f16`).

    /// The `f16vec2` type.
    pub fn h2_type(&mut self) -> Word {
        self.uses_f16 = true;
        if self.t.h2 == 0 {
            self.t.f16 = self.b.type_float(16, None);
            self.t.h2 = self.b.type_vector(self.t.f16, 2);
        }
        self.t.h2
    }
    /// The two f16 of a `u32` (low, high) as an `f16vec2`.
    pub fn h2_from_bits(&mut self, w: Word) -> Word {
        let ty = self.h2_type();
        self.b.bitcast(ty, None, w).unwrap()
    }
    /// `(0, 0)`.
    pub fn h2_zero(&mut self) -> Word {
        let z = self.u(0);
        self.h2_from_bits(z)
    }
    /// `a · b + c` on both halves, fused.
    pub fn h2_fma(&mut self, a: Word, b: Word, c: Word) -> Word {
        let ty = self.h2_type();
        self.b.ext_inst(ty, None, self.glsl, glsl::FMA, [Operand::IdRef(a), Operand::IdRef(b), Operand::IdRef(c)]).unwrap()
    }
    /// `a · b` on both halves, rounded once each.
    pub fn h2_mul(&mut self, a: Word, b: Word) -> Word {
        let ty = self.h2_type();
        self.b.f_mul(ty, None, a, b).unwrap()
    }
    /// Separate rounding of the sum, also when a product precedes it.
    pub fn h2_add_rounded(&mut self, a: Word, b: Word) -> Word {
        let ty = self.h2_type();
        let sum = self.b.f_add(ty, None, a, b).unwrap();
        self.no_contract(sum)
    }
    /// The bits of an `f16vec2` as a `u32` (low, high).
    pub fn h2_bits(&mut self, v: Word) -> Word {
        self.h2_type();
        self.b.bitcast(self.t.u32, None, v).unwrap()
    }
    /// `a − b` on both halves.
    pub fn h2_sub(&mut self, a: Word, b: Word) -> Word {
        let ty = self.h2_type();
        self.b.f_sub(ty, None, a, b).unwrap()
    }
    /// Saturate finite FP16 products that rounded to +/- infinity.
    pub fn h2_finite(&mut self, v: Word) -> Word {
        let ty = self.h2_type();
        let lower = self.u(0xfbff_fbff);
        let upper = self.u(0x7bff_7bff);
        let lower = self.h2_from_bits(lower);
        let upper = self.h2_from_bits(upper);
        let u = self.b.ext_inst(ty, None, self.glsl, glsl::FMIN, [Operand::IdRef(v), Operand::IdRef(upper)]).unwrap();
        self.b.ext_inst(ty, None, self.glsl, glsl::FMAX, [Operand::IdRef(u), Operand::IdRef(lower)]).unwrap()
    }
    /// The two halves widened to f32 (exactly), apart.
    pub fn h2_to_f(&mut self, v: Word) -> (Word, Word) {
        self.h2_type();
        let h = self.t.f16;
        let x = self.b.composite_extract(h, None, v, [0]).unwrap();
        let y = self.b.composite_extract(h, None, v, [1]).unwrap();
        (self.b.f_convert(self.t.f32, None, x).unwrap(), self.b.f_convert(self.t.f32, None, y).unwrap())
    }
    /// The two halves widened to f32 (exactly) and added.
    pub fn h2_sum_f(&mut self, v: Word) -> Word {
        self.h2_type();
        let h = self.t.f16;
        let x = self.b.composite_extract(h, None, v, [0]).unwrap();
        let y = self.b.composite_extract(h, None, v, [1]).unwrap();
        let xf = self.b.f_convert(self.t.f32, None, x).unwrap();
        let yf = self.b.f_convert(self.t.f32, None, y).unwrap();
        self.fadd(xf, yf)
    }
    /// A function variable of type `f16vec2`.
    pub fn var_h2(&mut self, init: Word) -> Var {
        let ty = self.h2_type();
        self.var_of(ty, init)
    }

    // ── the 16-bit format ─────────────────────────────────────────────────
    // bf16, or f16 with the `f16` feature (`crate::core::half16`).

    /// `UnpackHalf2x16`: the two f16 of a `u32`, widened exactly, as a vec2.
    fn unpack_half(&mut self, w: Word) -> Word {
        self.b.ext_inst(self.t.v2f32, None, self.glsl, glsl::UNPACK_HALF_2X16, [Operand::IdRef(w)]).unwrap()
    }
    fn unpacked(&mut self, w: Word, i: u32) -> Word {
        let v = self.unpack_half(w);
        self.b.composite_extract(self.t.f32, None, v, [i]).unwrap()
    }
    /// The IEEE f16 in the low (`hi = false`) or high half of `w`, widened exactly, whatever the engine's 16-bit format (the
    /// quantised weights' scales are always f16).
    pub fn ieee_f16(&mut self, w: Word, hi: bool) -> Word {
        self.unpacked(w, hi as u32)
    }
    /// A 16-bit value held in the low 16 bits of a `u32`, widened exactly.
    pub fn half_to_f(&mut self, h: Word) -> Word {
        if crate::core::half16::F16 {
            self.unpacked(h, 0)
        } else {
            let s = self.u(16);
            let w = self.shl(h, s);
            self.bits_to_f(w)
        }
    }
    /// The low 16-bit value of a packed pair.
    pub fn lo_f(&mut self, w: Word) -> Word {
        self.half_to_f(w)
    }
    /// The high 16-bit value of a packed pair.
    pub fn hi_f(&mut self, w: Word) -> Word {
        if crate::core::half16::F16 {
            self.unpacked(w, 1)
        } else {
            let m = self.u(0xFFFF_0000);
            let x = self.and(w, m);
            self.bits_to_f(x)
        }
    }
    /// The f32 bits of the low value of a packed pair (bf16: a shift).
    pub fn lo_bits(&mut self, w: Word) -> Word {
        if crate::core::half16::F16 {
            let f = self.lo_f(w);
            self.f_to_bits(f)
        } else {
            let s16 = self.u(16);
            self.shl(w, s16)
        }
    }
    /// The f32 bits of the high value of a packed pair (bf16: a mask).
    pub fn hi_bits(&mut self, w: Word) -> Word {
        if crate::core::half16::F16 {
            let f = self.hi_f(w);
            self.f_to_bits(f)
        } else {
            let m = self.u(0xFFFF_0000);
            self.and(w, m)
        }
    }
    /// f32 → the 16-bit format rounded to nearest even, in the low 16 bits.
    pub fn f_to_half(&mut self, f: Word) -> Word {
        if crate::core::half16::F16 {
            self.f_to_f16(f)
        } else {
            self.f_to_bf16(f)
        }
    }
    /// f32 → 16-bit → f32: what a value is after a store in the 16-bit format.
    pub fn round_half(&mut self, f: Word) -> Word {
        if crate::core::half16::F16 && !F16_HW.load(std::sync::atomic::Ordering::Relaxed) {
            return self.round_f16_fast(f);
        }
        let h = self.f_to_half(f);
        self.half_to_f(h)
    }
    /// f32 → bf16 (nearest even) → f32 whatever the engine's 16-bit format: the steps of a bf16 module whose values leave
    /// f16's range (12B's vision embedder).
    pub fn round_bf16(&mut self, f: Word) -> Word {
        let h = self.f_to_bf16(f);
        let s16 = self.u(16);
        let w = self.shl(h, s16);
        self.bits_to_f(w)
    }
    /// The f32 nearest to `f` that is an f16 (ties to even), in floating point: Veltkamp's split at 11 bits for the
    /// normals, one addition of 0.75 for the subnormals (the sum stays in [0.5, 1), whose ulp is 2^-24, the f16 subnormal step), infinity from
    /// 65520, a quiet NaN; the sign of a zero kept. Checked against the integer rounding on all 2^32 patterns.
    pub fn round_f16_fast(&mut self, f: Word) -> Word {
        let bits = self.f_to_bits(f);
        let am = self.u(0x7FFF_FFFF);
        let a = self.and(bits, am);
        let sm = self.u(0x8000_0000);
        let sign = self.and(bits, sm);
        let c = self.f(8193.0);
        let t = self.fmul(f, c);
        self.b.decorate(t, spirv::Decoration::NoContraction, []);
        let d = self.fsub(t, f);
        self.b.decorate(d, spirv::Decoration::NoContraction, []);
        let veltkamp = self.fsub(t, d);
        self.b.decorate(veltkamp, spirv::Decoration::NoContraction, []);
        let half = self.f(0.75);
        let up = self.fadd(f, half);
        self.b.decorate(up, spirv::Decoration::NoContraction, []);
        let sub = self.fsub(up, half);
        self.b.decorate(sub, spirv::Decoration::NoContraction, []);
        let min_normal = self.u(0x3880_0000);
        let is_sub = self.ult(a, min_normal);
        let r = self.select_f(is_sub, sub, veltkamp);
        let rb = self.f_to_bits(r);
        let rb = self.and(rb, am);
        let ovf = self.u(0x477F_F000);
        let below = self.ult(a, ovf);
        let inf = self.u(0x7F80_0000);
        let rb = self.select_u(below, rb, inf);
        let exp_all = self.u(0x7F80_0000);
        let is_nan = self.ult(exp_all, a);
        let qnan = self.u(0x7FC0_0000);
        let rb = self.select_u(is_nan, qnan, rb);
        let out = self.or(rb, sign);
        self.bits_to_f(out)
    }
    /// f32 → bf16 rounded to nearest even, in the low 16 bits:
    /// `(bits + 0x7FFF + ((bits >> 16) & 1)) >> 16`, the CPU's `f32_to_bf16`.
    fn f_to_bf16(&mut self, f: Word) -> Word {
        let bits = self.f_to_bits(f);
        let s16 = self.u(16);
        let one = self.u(1);
        let hi = self.shr(bits, s16);
        let lsb = self.and(hi, one);
        let bias = self.u(0x7FFF);
        let a = self.iadd(bits, bias);
        let a = self.iadd(a, lsb);
        self.shr(a, s16)
    }
    /// f32 → f16 rounded to nearest even, in the low 16 bits, in integers (the
    /// rounding of `OpFConvert` and `PackHalf2x16` is the implementation's):
    /// normals by the bf16 rule on 13 bits after rebiasing the exponent,
    /// subnormals by a shift rounded the same way, overflow to infinity, NaN
    /// kept quiet — what `half::f16::from_f32` gives on the host.
    fn f_to_f16(&mut self, f: Word) -> Word {
        if F16_HW.load(std::sync::atomic::Ordering::Relaxed) {
            self.f_to_f16_hw(f)
        } else {
            self.f_to_f16_fast(f)
        }
    }
    /// The integer rounding in fewer operations: normals as in [`Kernel::f_to_f16_int`]; subnormals by one f32 addition of
    /// 0.5 (the sum's low bits are the f16 subnormal, rounded to nearest even by the addition itself); one select each for
    /// overflow and NaN.
    pub fn f_to_f16_fast(&mut self, f: Word) -> Word {
        let bits = self.f_to_bits(f);
        let am = self.u(0x7FFF_FFFF);
        let a = self.and(bits, am);
        let s16 = self.u(16);
        let sign = self.shr(bits, s16);
        let sm = self.u(0x8000);
        let sign = self.and(sign, sm);
        // Normal: ((a - 112·2^23) + 0xFFF + ((a >> 13) & 1)) >> 13.
        let s13 = self.u(13);
        let one = self.u(1);
        let lsb = self.shr(a, s13);
        let lsb = self.and(lsb, one);
        let rebias = self.u(112 << 23);
        let r = self.isub(a, rebias);
        let bias = self.u(0xFFF);
        let n = self.iadd(r, bias);
        let n = self.iadd(n, lsb);
        let normal = self.shr(n, s13);
        // Subnormal: bits(a + 0.5) - bits(0.5).
        let af = self.bits_to_f(a);
        let half = self.f(0.5);
        let sum = self.fadd(af, half);
        let sb = self.f_to_bits(sum);
        let hb = self.u(0x3F00_0000);
        let sub = self.isub(sb, hb);
        let min_normal = self.u(0x3880_0000);
        let is_sub = self.ult(a, min_normal);
        let h = self.select_u(is_sub, sub, normal);
        // Infinity from 2^16 on (and 65520 on, which the normal path already carries into the exponent); NaN quiet.
        let big = self.u(0x4780_0000);
        let is_big = self.ult(a, big);
        let inf = self.u(0x7C00);
        let h = self.select_u(is_big, h, inf);
        let exp_all = self.u(0x7F80_0000);
        let is_nan = self.ult(exp_all, a);
        let qnan = self.u(0x7E00);
        let h = self.select_u(is_nan, qnan, h);
        self.or(h, sign)
    }
    /// `PackHalf2x16`: the device's own conversion (checked bit for bit against the integer one by the probe).
    pub fn f_to_f16_hw(&mut self, f: Word) -> Word {
        let z = self.f(0.0);
        let v = self.b.composite_construct(self.t.v2f32, None, [f, z]).unwrap();
        let w = self.b.ext_inst(self.t.u32, None, self.glsl, glsl::PACK_HALF_2X16, [Operand::IdRef(v)]).unwrap();
        let m = self.u(0xFFFF);
        self.and(w, m)
    }
    /// `PackHalf2x16(vec2(lo, hi))`: two f16 in a `u32`, `lo` in the low half.
    pub fn pack_half2(&mut self, lo: Word, hi: Word) -> Word {
        let v = self.b.composite_construct(self.t.v2f32, None, [lo, hi]).unwrap();
        self.b.ext_inst(self.t.u32, None, self.glsl, glsl::PACK_HALF_2X16, [Operand::IdRef(v)]).unwrap()
    }
    pub fn f_to_f16_int(&mut self, f: Word) -> Word {
        let bits = self.f_to_bits(f);
        let s16 = self.u(16);
        let sign = self.shr(bits, s16);
        let sm = self.u(0x8000);
        let sign = self.and(sign, sm);
        let am = self.u(0x7FFF_FFFF);
        let a = self.and(bits, am);
        let one = self.u(1);
        // Normal: (r + 0xFFF + ((r >> 13) & 1)) >> 13 with r = a - (112 << 23).
        let rebias = self.u(112 << 23);
        let r = self.isub(a, rebias);
        let s13 = self.u(13);
        let lsb = self.shr(r, s13);
        let lsb = self.and(lsb, one);
        let bias = self.u(0xFFF);
        let n = self.iadd(r, bias);
        let n = self.iadd(n, lsb);
        let normal = self.shr(n, s13);
        // Subnormal (a < 2^-14): m >> (126 - e), m with its implicit bit, the
        // shift held at 31 (everything under 2^-25 rounds to zero).
        let s23 = self.u(23);
        let e = self.shr(a, s23);
        let mm = self.u(0x7F_FFFF);
        let m = self.and(a, mm);
        let imp = self.u(0x80_0000);
        let m = self.or(m, imp);
        let c126 = self.u(126);
        let sh = self.isub(c126, e);
        let c31 = self.u(31);
        let sh = self.b.ext_inst(self.t.u32, None, self.glsl, glsl::UMIN, [Operand::IdRef(sh), Operand::IdRef(c31)]).unwrap();
        let shm1 = self.isub(sh, one);
        let half_ulp = self.shl(one, shm1);
        let half_ulp = self.isub(half_ulp, one);
        let q = self.shr(m, sh);
        let qlsb = self.and(q, one);
        let t = self.iadd(m, half_ulp);
        let t = self.iadd(t, qlsb);
        let sub = self.shr(t, sh);
        let min_normal = self.u(0x3880_0000);
        let is_sub = self.ult(a, min_normal);
        let h = self.select_u(is_sub, sub, normal);
        // Rounds to 65520 or more (and infinity): infinity. NaN: a quiet NaN.
        let ovf = self.u(0x477F_F000);
        let below = self.ult(a, ovf);
        let inf = self.u(0x7C00);
        let h = self.select_u(below, h, inf);
        let exp_all = self.u(0x7F80_0000);
        let is_nan = self.b.u_greater_than(self.t.boolean, None, a, exp_all).unwrap();
        let qnan = self.u(0x7E00);
        let h = self.select_u(is_nan, qnan, h);
        self.or(h, sign)
    }
}

/// Whether f32 → f16 is `PackHalf2x16` rather than integer arithmetic. The device's conversion rounds alike on the NVIDIA
/// GPUs (all 2^32 patterns, `HERBERT_F16_EXHAUSTIVE=1 herbert-vk-probe`), but the compiler then moves the narrowing into
/// the f32 computation before it and the results change (the GeLU of the fused matvec: 3 % of its roundings). Off by
/// default; `--tune f16.pack=1`, before any kernel is emitted.
pub static F16_HW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// An image or a texel buffer of the kernel (`UniformConstant`), read by [`Kernel::fetch`] (`OpImageFetch`), or a combined
/// image sampler read by [`Kernel::sample_lod0`] and [`Kernel::gather`].
#[derive(Clone, Copy)]
pub struct Img {
    var: Word,
    /// The type loaded from `var` (the image, or the sampled image).
    ty: Word,
    /// The image type (for `OpImage` on a sampled image).
    image_ty: Word,
    /// `vec4` of the sampled type: what a fetch returns.
    vec: Word,
    buffer: bool,
    sampled: bool,
}

/// The sampled type of an [`Img`]: `F32` for a normalised format (UNORM: `R4G4B4A4_UNORM_PACK16`…), `U32` for an integer one
/// (`R8G8B8A8_UINT`, `R32G32B32A32_UINT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImgElem {
    F32,
    U32,
}

// ── integer dot products, images, vec4 (additive: none of the engine's kernels calls them) ──
// Capabilities and extensions are declared on first use, so the modules that do not use them are unchanged word for word.
impl Kernel {
    fn need_cap(&mut self, c: spirv::Capability) {
        let have = self.b.module_ref().capabilities.iter().any(|i| matches!(i.operands.first(), Some(Operand::Capability(x)) if *x == c));
        if !have {
            self.b.capability(c);
        }
    }

    fn need_ext(&mut self, name: &str) {
        let have = self.b.module_ref().extensions.iter().any(|i| matches!(i.operands.first(), Some(Operand::LiteralString(x)) if x == name));
        if !have {
            self.b.extension(name);
        }
    }

    fn int_dot(&mut self) -> Word {
        self.need_cap(spirv::Capability::DotProduct);
        self.need_cap(spirv::Capability::DotProductInput4x8BitPacked);
        self.need_ext("SPV_KHR_integer_dot_product");
        self.b.type_int(32, 1)
    }

    /// `OpSDot` of two `u32` read as 4 × 8 signed bits (`PackedVectorFormat4x8Bit`): Σ a_i·b_i, as `u32` (two's complement).
    /// The device must enable `shaderIntegerDotProduct` ([`crate::vk::context::Gpu::int_dot`]).
    pub fn sdot4x8(&mut self, a: Word, b: Word) -> Word {
        let i = self.int_dot();
        let r = self.b.s_dot(i, None, a, b, Some(spirv::PackedVectorFormat::PackedVectorFormat4x8Bit)).unwrap();
        self.b.bitcast(self.t.u32, None, r).unwrap()
    }

    /// `OpSUDot`: `a` 4 × 8 signed bits, `b` 4 × 8 unsigned bits.
    pub fn sudot4x8(&mut self, a: Word, b: Word) -> Word {
        let i = self.int_dot();
        let r = self.b.su_dot(i, None, a, b, Some(spirv::PackedVectorFormat::PackedVectorFormat4x8Bit)).unwrap();
        self.b.bitcast(self.t.u32, None, r).unwrap()
    }

    /// `OpUDot`: both 4 × 8 unsigned bits, `u32` result.
    pub fn udot4x8(&mut self, a: Word, b: Word) -> Word {
        let _ = self.int_dot();
        self.b.u_dot(self.t.u32, None, a, b, Some(spirv::PackedVectorFormat::PackedVectorFormat4x8Bit)).unwrap()
    }

    /// `OpSDotAccSat`: `acc + Σ a_i·b_i` (4 × 8 signed bits), saturated in i32, as `u32`.
    pub fn sdot4x8_acc(&mut self, a: Word, b: Word, acc: Word) -> Word {
        let i = self.int_dot();
        let acc = self.b.bitcast(i, None, acc).unwrap();
        let r = self.b.s_dot_acc_sat(i, None, a, b, acc, Some(spirv::PackedVectorFormat::PackedVectorFormat4x8Bit)).unwrap();
        self.b.bitcast(self.t.u32, None, r).unwrap()
    }

    fn img_var(&mut self, binding: u32, ty: Word) -> Word {
        let p = self.ptr(spirv::StorageClass::UniformConstant, ty);
        let var = self.b.id();
        self.b.module_mut().types_global_values.push(Instruction::new(
            spirv::Op::Variable,
            Some(p),
            Some(var),
            vec![Operand::StorageClass(spirv::StorageClass::UniformConstant)],
        ));
        self.b.decorate(var, spirv::Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
        self.b.decorate(var, spirv::Decoration::Binding, [Operand::LiteralBit32(binding)]);
        self.globals.push(var);
        var
    }

    fn img_types(&mut self, elem: ImgElem, dim: spirv::Dim) -> (Word, Word) {
        let st = match elem {
            ImgElem::F32 => self.t.f32,
            ImgElem::U32 => self.t.u32,
        };
        let vec = self.b.type_vector(st, 4);
        (self.b.type_image(st, dim, 0, 0, 0, 1, spirv::ImageFormat::Unknown, None), vec)
    }

    /// A 2-D sampled image at `binding` (descriptor `SAMPLED_IMAGE`), read texel by texel with [`Kernel::fetch`].
    pub fn image2d(&mut self, binding: u32, elem: ImgElem) -> Img {
        let (ty, vec) = self.img_types(elem, spirv::Dim::Dim2D);
        let var = self.img_var(binding, ty);
        Img { var, ty, image_ty: ty, vec, buffer: false, sampled: false }
    }

    /// A 2-D combined image sampler at `binding` (descriptor `COMBINED_IMAGE_SAMPLER`): [`Kernel::sample_lod0`],
    /// [`Kernel::gather`], and [`Kernel::fetch`] through `OpImage`.
    pub fn sampler2d(&mut self, binding: u32, elem: ImgElem) -> Img {
        let (ity, vec) = self.img_types(elem, spirv::Dim::Dim2D);
        let ty = self.b.type_sampled_image(ity);
        let var = self.img_var(binding, ty);
        Img { var, ty, image_ty: ity, vec, buffer: false, sampled: true }
    }

    /// A uniform texel buffer at `binding` (descriptor `UNIFORM_TEXEL_BUFFER`, capability `SampledBuffer`).
    pub fn typed_texel_buffer(&mut self, binding: u32, elem: ImgElem) -> Img {
        self.need_cap(spirv::Capability::SampledBuffer);
        let (ty, vec) = self.img_types(elem, spirv::Dim::DimBuffer);
        let var = self.img_var(binding, ty);
        Img { var, ty, image_ty: ty, vec, buffer: true, sampled: false }
    }

    fn ivec2(&mut self, x: Word, y: Word) -> Word {
        let i = self.b.type_int(32, 1);
        let v = self.b.type_vector(i, 2);
        let x = self.b.bitcast(i, None, x).unwrap();
        let y = self.b.bitcast(i, None, y).unwrap();
        self.b.composite_construct(v, None, [x, y]).unwrap()
    }

    /// `OpImageFetch` of texel `(x, y)` (`u32` coordinates; `y` ignored for a texel buffer), level 0: a `vec4` of the
    /// image's sampled type ([`Kernel::fcomp`], [`Kernel::comp`]).
    pub fn fetch(&mut self, img: Img, x: Word, y: Word) -> Word {
        let loaded = self.b.load(img.ty, None, img.var, None, []).unwrap();
        let image = if img.sampled { self.b.image(img.image_ty, None, loaded).unwrap() } else { loaded };
        if img.buffer {
            let i = self.b.type_int(32, 1);
            let xi = self.b.bitcast(i, None, x).unwrap();
            self.b.image_fetch(img.vec, None, image, xi, None, []).unwrap()
        } else {
            let c = self.ivec2(x, y);
            let i = self.b.type_int(32, 1);
            let zero = self.b.constant_bit32(i, 0);
            self.b.image_fetch(img.vec, None, image, c, Some(spirv::ImageOperands::LOD), [Operand::IdRef(zero)]).unwrap()
        }
    }

    fn vec2f(&mut self, u: Word, v: Word) -> Word {
        let t = self.t.v2f32;
        self.b.composite_construct(t, None, [u, v]).unwrap()
    }

    /// `OpImageSampleExplicitLod` at `(u, v)` (f32; texel units with an unnormalised sampler), level 0.
    pub fn sample_lod0(&mut self, img: Img, u: Word, v: Word) -> Word {
        let loaded = self.b.load(img.ty, None, img.var, None, []).unwrap();
        let c = self.vec2f(u, v);
        let zero = self.f(0.0);
        self.b.image_sample_explicit_lod(img.vec, None, loaded, c, spirv::ImageOperands::LOD, [Operand::IdRef(zero)]).unwrap()
    }

    /// `OpImageGather` of component `component` of the 2 × 2 texels around `(u, v)` (normalised coordinates: a gather
    /// does not take an unnormalised sampler).
    pub fn gather(&mut self, img: Img, u: Word, v: Word, component: u32) -> Word {
        let loaded = self.b.load(img.ty, None, img.var, None, []).unwrap();
        let c = self.vec2f(u, v);
        let i = self.b.type_int(32, 1);
        let comp = self.b.constant_bit32(i, component);
        self.b.image_gather(img.vec, None, loaded, c, comp, None, []).unwrap()
    }

    /// The `vec4` type of f32.
    pub fn ty_vec4f(&mut self) -> Word {
        self.b.type_vector(self.t.f32, 4)
    }

    /// Component `i` of a `vec4` of f32.
    pub fn image_fcomp(&mut self, v: Word, i: u32) -> Word {
        self.b.composite_extract(self.t.f32, None, v, [i]).unwrap()
    }

    /// A `vec4` of four f32.
    pub fn vec4f(&mut self, c: [Word; 4]) -> Word {
        let t = self.ty_vec4f();
        self.b.composite_construct(t, None, c).unwrap()
    }

    /// The four f32 of a `uvec4`'s bits.
    pub fn vec4f_from_bits(&mut self, v: Word) -> Word {
        let t = self.ty_vec4f();
        self.b.bitcast(t, None, v).unwrap()
    }

    /// `OpDot` of two `vec4` of f32.
    pub fn dot4(&mut self, a: Word, b: Word) -> Word {
        self.b.dot(self.t.f32, None, a, b).unwrap()
    }

    /// `a · b + c` on `vec4` of f32, fused (GLSL `Fma`).
    pub fn fma4(&mut self, a: Word, b: Word, c: Word) -> Word {
        let t = self.ty_vec4f();
        self.b.ext_inst(t, None, self.glsl, glsl::FMA, [Operand::IdRef(a), Operand::IdRef(b), Operand::IdRef(c)]).unwrap()
    }

    /// `a · s` (`vec4` times scalar f32).
    pub fn vscale4(&mut self, a: Word, s: Word) -> Word {
        let t = self.ty_vec4f();
        self.b.vector_times_scalar(t, None, a, s).unwrap()
    }

    /// `float(v)` of each component of a `uvec4`.
    pub fn u2f4(&mut self, v: Word) -> Word {
        let t = self.ty_vec4f();
        self.b.convert_u_to_f(t, None, v).unwrap()
    }
}

/// Write `words` to `dir/name.spv` when a dump directory is set.
pub fn dump(dir: Option<&std::path::Path>, name: &str, words: &[u32]) {
    if let Some(dir) = dir {
        let _ = std::fs::create_dir_all(dir);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let _ = std::fs::write(dir.join(format!("{name}.spv")), bytes);
    }
}

/// The IEEE binary16 bits of `v` (round to nearest even; the values used here are small and normal).
fn half_bits(v: f32) -> u32 {
    let b = v.to_bits();
    let sign = (b >> 16) & 0x8000;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x7f_ffff;
    if v == 0.0 {
        return sign;
    }
    assert!((1..31).contains(&exp), "half_bits: {v} is not a normal binary16");
    let mut h = ((exp as u32) << 10) | (man >> 13);
    let rest = man & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | h
}
