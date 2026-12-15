//! herbert-vk-probe [--device D|all] [--subgroup N] [--no-bench] [--sweep] [--tiles] [--dntc] [--peak] [--host] [--overlap] [--q4] [--q4token] [--q4seq] [--tuiles ROUNDS [--pass 1|2] [--shapes name=KxN,...]] [--local] [--dump-spv DIR] [--emit DIR]
//!
//! Prints what every Vulkan device declares, then measures on the selected
//! one (`--device all`: on every hardware device): the emitter's selftest, the
//! read bandwidth and the bf16 matvec at the shapes of Qwen3.5 (`--sweep`:
//! every wave the device runs × 1, 2, 4 rows per subgroup, interleaved;
//! `--tiles`: only the prefill GEMM at every projection of 0.8B and 4B, the
//! workgroup-scope tiles of NV2).

use herbert_vk::vk::context::{cstr, is_software, Gpu};
use herbert_vk::vk::probe;
use std::path::PathBuf;

fn main() {
    let mut args = std::env::args().skip(1);
    let mut device: Option<String> = None;
    let mut subgroup: Option<u32> = None;
    let mut bench = true;
    let mut sweep = false;
    let mut local = false;
    let mut tiles = false;
    let mut dntc = false;
    let mut host = false;
    let mut overlap = false;
    let mut peak = false;
    // `--formats`: the 4-bit packed formats' features (sampled image, texel buffers), for unpacking Q4 by the sampler.
    let mut formats = false;
    // `--coopq4`: the f16 Q4 GEMM's ways of unpacking, outputs compared and timed.
    let mut coopq4 = false;
    // `--qsa`: Qwen4's QSA indexer kernels against a CPU reference.
    let mut qsa = false;
    // `--transitions`: what a dispatch boundary costs (pipelines, workgroup memory, group sizes, barriers; plan G31, T3).
    let mut transitions = false;
    let mut tuiles = 0usize;
    let mut coopq4sweep = false;
    let mut ladder = false;
    let mut gemm16 = false;
    let mut bc4 = false;
    let mut pass = 1usize;
    let mut shapes: Option<String> = None;
    let mut q4 = false;
    let mut q4token = false;
    let mut q4seq = false;
    let mut dump: Option<PathBuf> = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--device" => device = args.next(),
            "--subgroup" => subgroup = args.next().and_then(|s| s.parse().ok()),
            "--no-bench" => bench = false,
            "--sweep" => sweep = true,
            "--local" => local = true,
            "--tiles" => tiles = true,
            "--dntc" => dntc = true,
            "--host" => host = true,
            "--overlap" => overlap = true,
            "--peak" => peak = true,
            "--formats" => formats = true,
            "--coopq4" => coopq4 = true,
            "--coopq4sweep" => coopq4sweep = true,
            "--ladder" => ladder = true,
            "--gemm16" => gemm16 = true,
            "--bc4" => bc4 = true,
            "--qsa" => qsa = true,
            "--transitions" => transitions = true,
            "--shapes" => shapes = args.next(),
            "--pass" => pass = args.next().and_then(|s| s.parse().ok()).unwrap_or(1),
            "--tuiles" => tuiles = args.next().and_then(|s| s.parse().ok()).unwrap_or(7),
            "--q4" => q4 = true,
            "--q4token" => q4token = true,
            "--q4seq" => q4seq = true,
            "--emit-seq" => {
                let dir = PathBuf::from(args.next().expect("--emit-seq DIR"));
                probe::emit_q4_seq(&dir, subgroup.unwrap_or(32));
                println!("emitted into {}", dir.display());
                return;
            }
            "--dump-spv" => dump = args.next().map(PathBuf::from),
            "--emit" => {
                // No device: write every kernel at 0.8B's shapes for spirv-val.
                let dir = PathBuf::from(args.next().expect("--emit DIR"));
                let sg = subgroup.unwrap_or(32);
                for e in herbert_vk::vk::kernels::all_of_0_8b(sg).into_iter().chain(herbert_vk::vk::prefill::all_of_0_8b(sg)) {
                    herbert_vk::spv::dump(Some(&dir), &e.name, &e.words);
                }
                println!("emitted into {}", dir.display());
                return;
            }
            other => {
                eprintln!("unknown option {other}\nusage: herbert-vk-probe [--device D|all] [--subgroup N] [--no-bench] [--sweep] [--tiles] [--dntc] [--peak] [--host] [--overlap] [--q4] [--q4token] [--q4seq] [--tuiles ROUNDS [--pass 1|2] [--shapes name=KxN,...]] [--local] [--dump-spv DIR] [--emit DIR]");
                std::process::exit(2);
            }
        }
    }
    if let Err(e) = probe::report() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
    if !bench {
        return;
    }
    let selectors: Vec<Option<String>> = if device.as_deref() == Some("all") {
        // Every hardware device, by index.
        let entry = unsafe { ash::Entry::load() }.expect("Vulkan");
        let instance = unsafe { entry.create_instance(&ash::vk::InstanceCreateInfo::default(), None) }.expect("instance");
        let list = unsafe { instance.enumerate_physical_devices() }.unwrap_or_default();
        let v = list
            .iter()
            .enumerate()
            .filter(|(_, &pd)| !is_software(&unsafe { instance.get_physical_device_properties(pd) }))
            .map(|(i, &pd)| {
                let _ = cstr(&unsafe { instance.get_physical_device_properties(pd) }.device_name);
                Some(i.to_string())
            })
            .collect();
        unsafe { instance.destroy_instance(None) };
        v
    } else {
        vec![device]
    };
    let mut failed = false;
    for sel in selectors {
        let run = Gpu::open(sel.as_deref(), subgroup).and_then(|gpu| if q4seq { probe::bench_q4_seq(&gpu) } else if q4token { probe::bench_q4_token(&gpu) } else if q4 { probe::bench_q4(&gpu) } else if formats { probe_formats(&gpu); Ok(()) } else if transitions { probe::bench_transitions(&gpu) } else if ladder { herbert_vk::vk::probe::bench_ladder(&gpu) } else if gemm16 { herbert_vk::vk::probe::bench_gemm16(&gpu) } else if bc4 { herbert_vk::vk::probe::bench_bc4(&gpu) } else if coopq4sweep { herbert_vk::vk::probe::bench_coopq4_sweep(&gpu) } else if coopq4 { herbert_vk::vk::probe::bench_coopq4(&gpu) } else if qsa { herbert_vk::vk::probe::bench_qsa(&gpu) } else if tuiles > 0 { probe::tuiles_shapes(shapes.as_deref()).map_err(herbert_vk::core::error::HerbertError::Config).and_then(|s| probe::bench_tuiles(&gpu, tuiles, pass, &s)) } else if peak { probe::bench_peak(&gpu) } else if dntc { probe::bench_dntc(&gpu) } else if overlap { probe::bench_overlap(&gpu) } else if host { probe::bench_host(&gpu) } else { probe::bench(&gpu, dump.as_deref(), sweep, local, tiles) });
        if let Err(e) = run {
            eprintln!("error on {sel:?}: {e}");
            failed = true;
        }
    }
    if failed {
        std::process::exit(1);
    }
}

/// The 4-bit packed formats (and R8_UINT for comparison): linear and optimal tiling features, buffer features.
fn probe_formats(gpu: &herbert_vk::vk::context::Gpu) {
    let l = &gpu.props.limits;
    println!("L,maxTexelBufferElements={},minTexelBufferOffsetAlignment={}", l.max_texel_buffer_elements, l.min_texel_buffer_offset_alignment);
    use ash::vk::{Format, FormatFeatureFlags as F};
    for (name, f) in [
        ("R4G4_UNORM_PACK8", Format::R4G4_UNORM_PACK8),
        ("R4G4B4A4_UNORM_PACK16", Format::R4G4B4A4_UNORM_PACK16),
        ("B4G4R4A4_UNORM_PACK16", Format::B4G4R4A4_UNORM_PACK16),
        ("A4R4G4B4_UNORM_PACK16", Format::A4R4G4B4_UNORM_PACK16),
        ("A4B4G4R4_UNORM_PACK16", Format::A4B4G4R4_UNORM_PACK16),
        ("R8_UINT", Format::R8_UINT),
        ("R8G8B8A8_UINT", Format::R8G8B8A8_UINT),
    ] {
        let p = unsafe { gpu.instance.get_physical_device_format_properties(gpu.physical, f) };
        let show = |x: F| {
            let mut v = Vec::new();
            for (b, n) in [(F::SAMPLED_IMAGE, "SAMPLED_IMAGE"), (F::STORAGE_IMAGE, "STORAGE_IMAGE"), (F::UNIFORM_TEXEL_BUFFER, "UNIFORM_TEXEL_BUFFER"), (F::STORAGE_TEXEL_BUFFER, "STORAGE_TEXEL_BUFFER"), (F::TRANSFER_DST, "TRANSFER_DST")] {
                if x.contains(b) {
                    v.push(n);
                }
            }
            if v.is_empty() { "-".to_string() } else { v.join("|") }
        };
        println!("F,{name},linear={},optimal={},buffer={}", show(p.linear_tiling_features), show(p.optimal_tiling_features), show(p.buffer_features));
    }
}
