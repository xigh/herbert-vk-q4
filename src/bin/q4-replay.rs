// Rebuild the exact pipelines from captured SPIR-V, without rerunning inference.
use herbert_vk::vk::{context::Gpu, pipeline::Pipeline, types::Emitted};
use std::{env, fs, path::PathBuf};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = Gpu::open(None, None)?;
    eprintln!("{}", gpu.summary());
    let dir = PathBuf::from(env::args_os().nth(1).ok_or("SPIR-V directory")?);
    let mut list = fs::read_dir(dir)?
        .map(|e| e.map(|v| v.path()))
        .collect::<Result<Vec<_>, _>>()?;
    list.sort();
    for file in list
        .iter()
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("spv"))
    {
        let name = file.file_stem().unwrap().to_str().unwrap().to_string();
        let raw = fs::read(file)?;
        assert_eq!(raw.len() % 4, 0);
        let words = raw
            .chunks_exact(4)
            .map(|p| u32::from_le_bytes(p.try_into().unwrap()))
            .collect();
        let layout = fs::read_to_string(file.with_extension("layout"))?;
        let values: Vec<u32> = layout
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<_, _>>()?;
        assert_eq!(values.len(), 3);
        let e = Emitted {
            name,
            words,
            bindings: values[0],
            subgroup: values[1],
            texel: values[2],
        };
        eprintln!("[q36_isa] {}", e.name);
        let p = Pipeline::new(&gpu, &e)?;
        p.destroy(&gpu);
    }
    Ok(())
}
