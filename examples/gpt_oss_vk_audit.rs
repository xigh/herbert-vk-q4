//! Emit one GPT-OSS-20B pipeline per fresh NVIDIA shader cache, without a dispatch.
use herbert_vk::vk::{
    context::Gpu, gpt_oss as k, gpt_oss_decode as decode, gpt_oss_dense as dense,
    gpt_oss_split as split, pipeline::Pipeline,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [name, path] = args.as_slice() else {
        return Err("expected KERNEL OUTPUT.spv".into());
    };
    let gpu = Gpu::open(Some("nvidia"), None)?;
    let sg = gpu.subgroup;
    if sg != 32 {
        return Err("expected warp 32".into());
    }
    let cap = std::env::var("GPT_OSS_VK_PREFILL_BATCH")
        .unwrap_or("256".into())
        .parse::<u32>()?;
    let depth = std::env::var("GPT_OSS_VK_COOP_K_DEPTH")
        .unwrap_or("32".into())
        .parse::<u32>()?;
    let staging = k::CoopK {
        depth,
        shared_only: true,
        compact: true,
    };
    let gate = name.ends_with("gate");
    let rows = if gate { 5760 } else { 2880 };
    let sliding = name.ends_with("sliding");
    let layout = if name.starts_with("pair16-") {
        k::Q8Layout::Paired
    } else if name.starts_with("pair32-") {
        k::Q8Layout::PairedWide
    } else {
        k::Q8Layout::D4
    };
    let kernel = match name.as_str() {
        "flash-pack" => herbert_vk::vk::gpt_oss_flash::pack(),
        "flash-sliding" | "flash-global" => herbert_vk::vk::gpt_oss_flash::attention(sliding),
        "bf16-pack" => dense::pack(sg),
        "bf16-q" => dense::project(2880, 4096, false, sg),
        "bf16-kv" => dense::project(2880, 512, false, sg),
        "bf16-o" => dense::project(4096, 2880, true, sg),
        "split-sliding" | "split-global" => split::attention(sliding),
        "mmvq-pack" => decode::pack(sg),
        "mmvq1-gate" | "mmvq2-gate" => decode::project(true, sg, 4, name == "mmvq2-gate"),
        "mmvq-down" => decode::project(false, sg, 4, false),
        "q" => k::dense(2880, 4096, true, false, sg, 4),
        "kv" => k::dense(2880, 512, true, false, sg, 4),
        "o" => k::dense(4096, 2880, true, true, sg, 4),
        "head" => k::dense(2880, 201088, false, false, sg, 4),
        "norm" => k::rms_norm(sg),
        "rope" => k::rope_cache(sg),
        "scores" => k::router_scores(sg),
        "route" => k::route(sg),
        "lists" => k::expert_lists(sg, cap, true),
        "attn-sliding" | "attn-global" => k::attention_subgroup(sliding, sg),
        "base-sliding" | "base-global" => k::attention(sliding, sg),
        "decode-gate" | "decode-down" => k::project_routed(rows, gate, sg, true, 2),
        "fp16-gate" | "fp16-down" => {
            k::project_cooperative(rows, gate, sg, 4, k::HalfDecode::Convert, cap, staging)
        }
        "lists-scan16" => k::expert_lists_scan(cap, 16),
        "lists-scan32" => k::expert_lists_scan(cap, 32),
        "pack-gate" | "pack-down" | "pair16-pack-gate" | "pair16-pack-down"
        | "pair32-pack-gate" | "pair32-pack-down" => {
            k::pack_expert_q8(sg, layout, if gate { cap } else { cap * 4 })
        }
        "pair16-lists" => k::expert_lists_tiled(sg, cap, true, 16),
        "pair32-lists" => k::expert_lists_tiled(sg, cap, true, 32),
        "q8-gate" | "q8-down" | "pair16-gate" | "pair16-down" | "pair32-gate" | "pair32-down" => {
            let (16, kt @ (16 | 32)) = gpu.int8_tile.ok_or("no int8 tile")? else {
                return Err("unsupported int8 tile".into());
            };
            k::project_expert_q8(gate, sg, 4, kt, cap, staging, layout)
        }
        "act" => k::swiglu(4 * cap, sg),
        "decode-act" => k::swiglu(4, sg),
        "combine" => k::combine_residual(cap, sg, true),
        "decode-combine" => k::combine_residual(1, sg, true),
        _ => return Err(format!("unknown kernel {name}").into()),
    };
    std::fs::write(
        path,
        kernel
            .words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let pipeline = Pipeline::new(&gpu, &kernel)?;
    eprintln!(
        "{} {} {name} cap={cap} depth={depth}",
        gpu.summary(),
        pipeline.name
    );
    pipeline.destroy(&gpu);
    Ok(())
}
