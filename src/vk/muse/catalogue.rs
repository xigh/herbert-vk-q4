//! Enumerate the public Muse kernel families without loading a checkpoint.
use super::*;

pub(super) fn record(
    name: &str,
    bindings: u32,
    defines: &[&str],
    half: bool,
    words: &[u32],
) -> Result<()> {
    let Some(dir) = std::env::var_os("MUSE_CAPTURE_DIR") else {
        return Ok(());
    };
    let key = format!(
        "{}__{}__{}__{}",
        name,
        bindings,
        u8::from(half),
        defines.join("_")
    );
    assert!(key
        .bytes()
        .all(|c| c.is_ascii_alphanumeric() || b"_=".contains(&c)));
    let path = std::path::Path::new(&dir).join(format!("{key}.spv"));
    let data = words
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect::<Vec<_>>();
    if path.exists() {
        assert_eq!(std::fs::read(path)?, data, "duplicate {key}");
    } else {
        let mut f = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)?;
        f.write_all(&data)?;
        drop(f);
        assert!(
            Command::new("spirv-val")
                .args(["--target-env", "vulkan1.2"])
                .arg(&path)
                .status()?
                .success(),
            "{key}"
        );
    }
    eprintln!("MODULE {key}");
    Ok(())
}
#[test]
#[ignore = "Vulkan and MUSE_CAPTURE_DIR required"]
fn inventory() -> Result<()> {
    assert!(std::env::var_os("MUSE_CAPTURE_DIR").is_some());
    let gpu = Gpu::open(None, Some(32))?;
    for storage in [Storage::Fp16, Storage::Bf16] {
        let _vision = Device::with_storage(&gpu, true, false, storage)?;
        let mut kv = Device::with_storage(&gpu, false, true, storage)?;
        kv.select_tile("stage256n")?;
        for blocked in [false, true] {
            let mut d = Device::with_storage(&gpu, false, false, storage)?;
            if blocked {
                d.enable_blocked()?;
            }
            for name in prefill::tile_names() {
                d.select_tile(name)?;
            }
            for variant in ["stage256f", "stage256n"] {
                for suffix in [
                    "post",
                    "flow",
                    "duo",
                    "quad",
                    "tile",
                    "tile2",
                    "pair",
                    "tilepair",
                    "tile2pair",
                    "quadpair",
                    "duopair",
                ] {
                    if suffix.ends_with("pair") && !blocked {
                        continue;
                    }
                    d.select_prefill(&format!("{variant}+{suffix}"))?;
                }
            }
        }
        let mut d = Device::with_storage(&gpu, false, false, storage)?;
        d.enable_joint()?;
        let root = "stage256n+quadpair+batch+wide";
        for suffix in ["", "+stream", "+early", "+lds"] {
            d.select_prefill(&format!("{root}{suffix}"))?;
        }
        if storage == Storage::Bf16 {
            continue;
        }
        let dual = format!("{root}+dual");
        for suffix in ["", "+reverse", "+paired", "+shared"] {
            d.select_prefill(&format!("{dual}{suffix}"))?;
        }
        let rows = format!("{dual}+shared+rows");
        for suffix in ["22", "23", "12", "13x12", "23x12"] {
            d.select_prefill(&format!("{rows}{suffix}"))?;
        }
        for suffix in ["tiles", "cut", "tiles23", "tail", "qo"] {
            d.select_prefill(&format!("{rows}13x12+{suffix}"))?;
        }
        for suffix in [
            "gate",
            "down10",
            "body10",
            "down",
            "body",
            "body2",
            "body3",
            "gate+att",
            "gate+skip",
            "gate+extra",
        ] {
            d.select_prefill(&format!("{rows}13x12+cut+{suffix}"))?;
        }
    }
    gpu.check()
}

// A single test thread can build independent sets without changing the
// process environment or another test's compilation policy.
thread_local! {
    pub(super) static SELECT: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}
pub(super) const MODE: &str = "stage256n+quadpair+batch+wide+dual+shared+rows13x12+cut+gate";

#[test]
#[ignore = "pipeline preparation only, no checkpoint"]
fn startup() -> Result<()> {
    let gpu = Gpu::open(None, Some(32))?;
    let start = std::time::Instant::now();
    let mut d = Device::with_storage(&gpu, false, false, Storage::Fp16)?;
    d.enable_joint()?;
    d.select_prefill(MODE)?;
    let ms = start.elapsed().as_secs_f64() * 1000.;
    let mut names = d.kernels.keys().copied().collect::<Vec<_>>();
    names.sort_unstable();
    eprintln!("STARTUP {} {ms} {}", backend()?, names.join(","));
    gpu.check()
}
