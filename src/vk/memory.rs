//! Device memory: a few large allocations, sub-allocated into one `VkBuffer`
//! per tensor or state.
//!
//! Two places:
//! - `Device`: what the kernels read and write. When a memory type is both
//!   `DEVICE_LOCAL` and `HOST_VISIBLE` on the large device heap — resizable BAR
//!   on a discrete card, or the shared memory of an integrated GPU — it is
//!   mapped and the host writes into it directly; otherwise uploads go through
//!   a staging buffer and a copy.
//! - `Host`: host-visible, coherent (cached when offered), for what the host
//!   writes before a submission and reads after it.
//!
//! Everything is allocated at load; nothing during prefill or decode.

use super::context::{vk_err, Gpu};
use crate::core::error::{HerbertError, Result};
use ash::vk;

const CHUNK: u64 = 256 << 20;
const STAGING: u64 = 64 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Device,
    /// Device memory that is not host-visible (uploads through staging), when
    /// the device has such a type; otherwise the same as `Device`.
    DeviceOnly,
    Host,
}

/// A buffer of the arena. `ptr` is its mapping, null when not host-visible.
#[derive(Clone, Copy, Debug)]
pub struct Buffer {
    pub buf: vk::Buffer,
    pub size: u64,
    pub ptr: *mut u8,
}

impl Buffer {
    pub fn mapped(&self) -> bool {
        !self.ptr.is_null()
    }
}

struct Chunk {
    mem: vk::DeviceMemory,
    type_index: u32,
    size: u64,
    used: u64,
    ptr: *mut u8,
}

pub struct Arena {
    chunks: Vec<Chunk>,
    buffers: Vec<vk::Buffer>,
    device_type: u32,
    device_only_type: u32,
    device_mapped: bool,
    host_type: u32,
    staging: Option<Buffer>,
    /// Bytes allocated per place, for the log.
    pub device_bytes: u64,
    pub host_bytes: u64,
}

fn find_type(props: &vk::PhysicalDeviceMemoryProperties, bits: u32, want: vk::MemoryPropertyFlags, min_heap: u64) -> Option<u32> {
    (0..props.memory_type_count).find(|&i| {
        let t = props.memory_types[i as usize];
        bits & (1 << i) != 0 && t.property_flags.contains(want) && props.memory_heaps[t.heap_index as usize].size >= min_heap
    })
}

/// The memory types a storage buffer (same usage and sharing as `alloc_typed`'s) may take. Some drivers expose types that
/// buffers cannot use (Intel Xe2 on ANV: compressed device-local types for images only), so every choice is made among these.
fn storage_buffer_bits(gpu: &Gpu) -> Result<u32> {
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | texel_usage();
    let families = gpu.xfer.as_ref().map(|x| [gpu.queue_family, x.family]);
    let mut info = vk::BufferCreateInfo::default().size(1 << 20).usage(usage);
    if let Some(f) = &families {
        info = info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(f);
    }
    let buf = unsafe { gpu.device.create_buffer(&info, None) }.map_err(vk_err("create_buffer"))?;
    let bits = unsafe { gpu.device.get_buffer_memory_requirements(buf) }.memory_type_bits;
    unsafe { gpu.device.destroy_buffer(buf, None) };
    Ok(bits)
}

impl Arena {
    pub(crate) fn device_chunk_bytes(&self, gpu: &Gpu) -> (u64, u64) {
        self.chunks.iter().filter(|c| {
            gpu.mem_props.memory_types[c.type_index as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        }).fold((0, 0), |(used, reserved), c| (used+c.used, reserved+c.size))
    }

    pub fn new(gpu: &Gpu) -> Result<Arena> {
        let p = &gpu.mem_props;
        let bits = storage_buffer_bits(gpu)?;
        let largest_local = (0..p.memory_heap_count as usize)
            .filter(|&h| p.memory_heaps[h].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| p.memory_heaps[h].size)
            .max()
            .unwrap_or(0);
        let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let mappable = local | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        // A mappable device type counts only on (nearly) the largest local heap:
        // the 256 MiB BAR window of a card without ReBAR is not where weights go.
        let (device_type, device_mapped) = match find_type(p, bits, mappable, largest_local / 10 * 9) {
            Some(t) => (t, true),
            None => (find_type(p, bits, local, 0).ok_or_else(|| HerbertError::Backend("no DEVICE_LOCAL memory type".into()))?, false),
        };
        let device_only_type = (0..p.memory_type_count)
            .find(|&i| {
                let t = p.memory_types[i as usize];
                bits & (1 << i) != 0
                    && t.property_flags.contains(local)
                    && !t.property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                    && p.memory_heaps[t.heap_index as usize].size >= largest_local / 10 * 9
            })
            .unwrap_or(device_type);
        let host_type = find_type(p, bits, host | vk::MemoryPropertyFlags::HOST_CACHED, 0)
            .or_else(|| find_type(p, bits, host, 0))
            .ok_or_else(|| HerbertError::Backend("no HOST_VISIBLE memory type".into()))?;
        Ok(Arena { chunks: Vec::new(), buffers: Vec::new(), device_type, device_only_type, device_mapped, host_type, staging: None, device_bytes: 0, host_bytes: 0 })
    }

    /// Does the host write device memory directly (ReBAR, shared memory)?
    pub fn device_mapped(&self) -> bool {
        self.device_mapped
    }

    pub fn describe(&self, gpu: &Gpu) -> String {
        let p = &gpu.mem_props;
        let t = |i: u32| {
            let mt = p.memory_types[i as usize];
            format!("type {i} heap {} ({:.1} GiB) {:?}", mt.heap_index, p.memory_heaps[mt.heap_index as usize].size as f64 / (1u64 << 30) as f64, mt.property_flags)
        };
        format!(
            "device memory: {}{} · host memory: {}",
            t(self.device_type),
            if self.device_mapped { " — written directly by the host" } else { " — uploads through staging" },
            t(self.host_type)
        )
    }

    fn type_of(&self, place: Place) -> u32 {
        match place {
            Place::Device => self.device_type,
            Place::DeviceOnly => self.device_only_type,
            Place::Host => self.host_type,
        }
    }

    /// A buffer of `size` bytes in `place`.
    pub fn alloc(&mut self, gpu: &Gpu, size: u64, place: Place) -> Result<Buffer> {
        self.alloc_typed(gpu, size, self.type_of(place), place)
    }

    /// The memory types a storage buffer may take that are host-visible and not device-local (system memory the device reads
    /// over the bus): `(type, cached on the host)`. The probe measures each; the engine's `Place::Host` is the first cached one.
    pub fn host_types(&self, gpu: &Gpu) -> Vec<(u32, bool)> {
        let p = &gpu.mem_props;
        (0..p.memory_type_count)
            .filter_map(|i| {
                let f = p.memory_types[i as usize].property_flags;
                (f.contains(vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT) && !f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
                    .then_some((i, f.contains(vk::MemoryPropertyFlags::HOST_CACHED)))
            })
            .collect()
    }

    /// A buffer of `size` bytes in memory type `type_index`, counted as `place` in the log.
    pub fn alloc_typed(&mut self, gpu: &Gpu, size: u64, type_index: u32, place: Place) -> Result<Buffer> {
        let size = size.max(16);
        let d = &gpu.device;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | texel_usage();
        // Shared by the compute queue and the transfer queue when the device has one (the streamed decode's copies): no
        // ownership transfer between them.
        let families = gpu.xfer.as_ref().map(|x| [gpu.queue_family, x.family]);
        let mut info = vk::BufferCreateInfo::default().size(size).usage(usage);
        if let Some(f) = &families {
            info = info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(f);
        }
        let buf = unsafe { d.create_buffer(&info, None) }.map_err(vk_err("create_buffer"))?;
        let req = unsafe { d.get_buffer_memory_requirements(buf) };
        if req.memory_type_bits & (1 << type_index) == 0 {
            return Err(HerbertError::Backend(format!("memory type {type_index} cannot hold a storage buffer")));
        }
        let align = req.alignment.max(256);
        let chunk_index = match self.chunks.iter().position(|c| c.type_index == type_index && c.used.next_multiple_of(align) + req.size <= c.size) {
            Some(i) => i,
            None => {
                // A large buffer gets a chunk of its own size: in a shared chunk it left its tail unused whenever the next one did
                // not fit there (the 26B's expert pools, 135 and 67 MiB a layer: 54 MiB lost a layer, 1.1 GiB in 22 layers).
                let chunk_size = if req.size > CHUNK / 8 { req.size } else { CHUNK };
                let info = vk::MemoryAllocateInfo::default().allocation_size(chunk_size).memory_type_index(type_index);
                let mem = unsafe { d.allocate_memory(&info, None) }
                    .map_err(|e| HerbertError::Backend(format!("allocate_memory {} MiB: {e:?}", chunk_size >> 20)))?;
                let flags = gpu.mem_props.memory_types[type_index as usize].property_flags;
                let ptr = if flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
                    unsafe { d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }.map_err(vk_err("map_memory"))? as *mut u8
                } else {
                    std::ptr::null_mut()
                };
                self.chunks.push(Chunk { mem, type_index, size: chunk_size, used: 0, ptr });
                self.chunks.len() - 1
            }
        };
        let chunk = &mut self.chunks[chunk_index];
        let offset = chunk.used.next_multiple_of(align);
        chunk.used = offset + req.size;
        unsafe { d.bind_buffer_memory(buf, chunk.mem, offset) }.map_err(vk_err("bind_buffer_memory"))?;
        let ptr = if chunk.ptr.is_null() { std::ptr::null_mut() } else { unsafe { chunk.ptr.add(offset as usize) } };
        self.buffers.push(buf);
        match place {
            Place::Device | Place::DeviceOnly => self.device_bytes += size,
            Place::Host => self.host_bytes += size,
        }
        Ok(Buffer { buf, size, ptr })
    }

    /// A buffer holding `bytes`.
    pub fn alloc_with(&mut self, gpu: &Gpu, bytes: &[u8], place: Place) -> Result<Buffer> {
        let b = self.alloc(gpu, bytes.len() as u64, place)?;
        self.upload(gpu, b, 0, bytes)?;
        Ok(b)
    }

    /// Write `bytes` at `offset` of `dst`: directly when mapped, else by staging.
    pub fn upload(&mut self, gpu: &Gpu, dst: Buffer, offset: u64, bytes: &[u8]) -> Result<()> {
        if offset + bytes.len() as u64 > dst.size {
            return Err(HerbertError::Backend("upload past the end of a buffer".into()));
        }
        if dst.mapped() {
            copy_parallel(bytes, unsafe { dst.ptr.add(offset as usize) });
            return Ok(());
        }
        let staging = self.staging(gpu)?;
        for (i, piece) in bytes.chunks(STAGING as usize).enumerate() {
            unsafe { std::ptr::copy_nonoverlapping(piece.as_ptr(), staging.ptr, piece.len()) };
            let region = vk::BufferCopy { src_offset: 0, dst_offset: offset + (i as u64) * STAGING, size: piece.len() as u64 };
            gpu.run_once(|cb| unsafe { gpu.device.cmd_copy_buffer(cb, staging.buf, dst.buf, &[region]) })?;
        }
        Ok(())
    }

    /// Read `len` bytes at `offset` of `src`.
    pub fn download(&mut self, gpu: &Gpu, src: Buffer, offset: u64, len: usize) -> Result<Vec<u8>> {
        let mut out = vec![0u8; len];
        if src.mapped() {
            unsafe { std::ptr::copy_nonoverlapping(src.ptr.add(offset as usize), out.as_mut_ptr(), len) };
            return Ok(out);
        }
        self.download_into(gpu, src, offset, &mut out)?;
        Ok(out)
    }

    /// Read `len` bytes at `offset` of `src` through the staging buffer (a copy on the device, then host-cached memory), even
    /// when `src` is mapped: the host reads a mapped device buffer (a BAR) without its cache, far slower.
    pub fn download_staged(&mut self, gpu: &Gpu, src: Buffer, offset: u64, len: usize) -> Result<Vec<u8>> {
        let mut out = vec![0u8; len];
        self.download_into(gpu, src, offset, &mut out)?;
        Ok(out)
    }

    fn download_into(&mut self, gpu: &Gpu, src: Buffer, offset: u64, out: &mut [u8]) -> Result<()> {
        let staging = self.staging(gpu)?;
        for (i, piece) in out.chunks_mut(STAGING as usize).enumerate() {
            let region = vk::BufferCopy { src_offset: offset + (i as u64) * STAGING, dst_offset: 0, size: piece.len() as u64 };
            gpu.run_once(|cb| {
                unsafe { gpu.device.cmd_copy_buffer(cb, src.buf, staging.buf, &[region]) };
                gpu.barrier_to_host(cb);
            })?;
            unsafe { std::ptr::copy_nonoverlapping(staging.ptr, piece.as_mut_ptr(), piece.len()) };
        }
        Ok(())
    }

    /// Zero a whole buffer on the device.
    pub fn zero(&self, gpu: &Gpu, b: Buffer) -> Result<()> {
        gpu.run_once(|cb| unsafe { gpu.device.cmd_fill_buffer(cb, b.buf, 0, vk::WHOLE_SIZE, 0) })
    }

    fn staging(&mut self, gpu: &Gpu) -> Result<Buffer> {
        if let Some(s) = self.staging {
            return Ok(s);
        }
        let s = self.alloc(gpu, STAGING, Place::Host)?;
        self.staging = Some(s);
        Ok(s)
    }

    /// Release everything; the device must be idle.
    pub fn destroy(&mut self, gpu: &Gpu) {
        unsafe {
            gpu.device.device_wait_idle().ok();
            for b in self.buffers.drain(..) {
                gpu.device.destroy_buffer(b, None);
            }
            for c in self.chunks.drain(..) {
                if !c.ptr.is_null() {
                    gpu.device.unmap_memory(c.mem);
                }
                gpu.device.free_memory(c.mem, None);
            }
        }
    }
}

/// Copy `src` to `dst` (mapped device memory, ReBAR or shared), split over
/// the cores from 32 MiB: one core does not fill the bus with its writes.
fn copy_parallel(src: &[u8], dst: *mut u8) {
    const PIECE: usize = 8 << 20;
    if src.len() < 32 << 20 {
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
        return;
    }
    #[derive(Clone, Copy)]
    struct Dst(*mut u8);
    unsafe impl Send for Dst {}
    unsafe impl Sync for Dst {}
    impl Dst {
        fn at(self, i: usize) -> *mut u8 {
            unsafe { self.0.add(i) }
        }
    }
    let d = Dst(dst);
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(src.len().div_ceil(PIECE));
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let from = i * PIECE;
                    if from >= src.len() {
                        break;
                    }
                    let n = PIECE.min(src.len() - from);
                    // SAFETY: disjoint ranges of a destination at least `src.len()` long.
                    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr().add(from), d.at(from), n) };
                }
            });
        }
    });
}

/// `HERBERT_VK_TEXEL=1` (measurement: the Q4 GEMM's nibbles through the sampler, `moe.segu=3`): every buffer also usable as a
/// uniform texel buffer. Off by default: the usage may change the memory types a driver offers.
fn texel_usage() -> vk::BufferUsageFlags {
    if std::env::var("HERBERT_VK_TEXEL").map(|v| v.trim() == "1").unwrap_or(false) {
        vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
    } else {
        vk::BufferUsageFlags::empty()
    }
}
