//! Replay five route histograms using actual Q4 matrices from the campaign cache.
use herbert_vk::vk::{context::Gpu, probe::q36_replay};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = Gpu::open(None, None)?;
    if !(gpu.name.contains("780M") && gpu.name.contains("RADV")) {
        return Err("probe configured for mini".into());
    }
    let data = std::fs::read("tools/routes.json")?;
    let counts: std::collections::BTreeMap<String, Vec<u32>> = serde_json::from_slice(&data)?;
    let path = std::env::args().nth(1).ok_or("Q4 cache path")?;
    q36_replay(&gpu, std::path::Path::new(&path), counts)?;
    Ok(())
}
