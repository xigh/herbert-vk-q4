use herbert_vk::vk::{
    context::Gpu,
    gpt_oss::{project_cooperative, CoopK, HalfDecode},
    pipeline::Pipeline,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [projection, destination] = args.as_slice() else {
        return Err("usage: gpt_oss_vk_isa gate|down|int8-control DESTINATION_SPV".into());
    };
    let gpu = Gpu::open(Some("nvidia"), None)?;
    let kernel = match projection.as_str() {
        "int8-control" => {
            use herbert_vk::vk::{prefill::gemm_u8_khr, types::Out};
            let tile = gpu
                .int8_tile
                .ok_or("probe needs a Vulkan INT8 matrix tile")?;
            gemm_u8_khr(
                2880,
                2880,
                Out::Bf16,
                gpu.subgroup,
                2,
                2,
                2,
                1,
                2,
                2,
                false,
                tile,
            )
        }
        "gate" | "down" => {
            if !gpu.float16 || !gpu.coopmat_half_tiles.contains(&(16, 16, 16)) {
                return Err("probe requires NVIDIA cooperative F16-to-FP32 matrix support".into());
            }
            let share_input = projection == "gate";
            let rows = if share_input { 5760 } else { 2880 };
            project_cooperative(
                rows,
                share_input,
                gpu.subgroup,
                4,
                HalfDecode::Convert,
                16,
                CoopK {
                    depth: 32,
                    shared_only: false,
                    compact: false,
                },
            )
        }
        _ => return Err("expected gate, down or int8-control".into()),
    };
    let spirv: Vec<_> = kernel
        .words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    std::fs::write(destination, spirv)?;
    let pipeline = Pipeline::new(&gpu, &kernel)?;
    eprintln!("{}: {}", gpu.summary(), pipeline.name);
    pipeline.destroy(&gpu);
    Ok(())
}
