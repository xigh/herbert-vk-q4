//! Test-only RDNA3 clock probe, independent of all inference launchers.
use super::*;
use std::fmt::Write as _;
const CLOCKS: &str = r#"
#extension GL_ARB_shader_clock : require
#extension GL_EXT_shader_realtime_clock : require
layout(binding=BINDING) writeonly buffer Readings {uvec4 sampleData[];};
void stamp(uint slot) {
    uvec2 rt=clockRealtime2x32EXT();
    uint cyc=clock2x32ARB().x;
    if(gl_SubgroupInvocationID==0u)
        sampleData[slot]=uvec4(rt,cyc,slot+1u);
}
"#;
fn instrument(src: String, mlp: bool) -> String {
    let source = src.replacen(
        "#pragma use_vulkan_memory_model",
        &format!(
            "#pragma use_vulkan_memory_model\n{}",
            CLOCKS.replace("BINDING", if mlp { "4" } else { "2" })
        ),
        1,
    );
    if !mlp {
        return source
            .replace("// START", "stamp(gl_WorkGroupID.x*2u);")
            .replace("// STOP", "stamp(gl_WorkGroupID.x*2u+1u);");
    }
    let (entry, exit) = if source.contains("outer+=2*BK") {
        (
            "for(uint outer=0;outer<k;outer+=2*BK){",
            "}\n#elif defined(PEAK)",
        )
    } else {
        (
            "for(uint outer=0;outer<k;outer+=128u){",
            if source.contains("}\n#endif\n#ifdef PAIR\n") {
                "}\n#endif\n#ifdef PAIR\n"
            } else {
                "}\n#ifdef PAIR\n"
            },
        )
    };
    assert_eq!(source.matches(entry).count(), 1);
    assert_eq!(source.matches(exit).count(), 1);
    source.replace(entry,&format!("uint baseIndex=(gl_WorkGroupID.y*8u+gl_SubgroupID)*((k+1023u)/1024u+1u);\n{entry}\nif((outer&1023u)==0u) stamp(baseIndex+outer/1024u);"))
          .replace(exit,&format!("}}\nstamp(baseIndex+(k+1023u)/1024u);{}",&exit[1..]))
}
fn stream(chains: u32, width: u32) -> String {
    assert!(width % chains == 0 && (1..=16).contains(&chains));
    let mut list = String::new();
    for i in 0..width {
        let j = i % chains;
        writeln!(
            list,
            "acc[{j}]=coopMatMulAdd(a[{}],b[{}],acc[{j}]);",
            j % 4,
            j / 4
        )
        .unwrap();
    }
    include_str!("cycles.comp").replace("// PRODUCTS", &list)
}
fn save(d: &mut Device, b: Buffer, slots: u32, name: &str) -> Result<()> {
    let data = d.arena.download(d.gpu, b, 0, slots as usize * 16)?;
    for (j, v) in data.chunks_exact(16).enumerate() {
        assert_eq!(
            u32::from_le_bytes(v[12..].try_into().unwrap()),
            j as u32 + 1
        );
    }
    let mut file = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(std::path::Path::new(&env::var("PROBE_SAVE").unwrap()).join(format!("{name}.bin")))?;
    file.write_all(&data)?;
    Ok(())
}
fn timed(
    d: &Device,
    key: &str,
    args: &[Range],
    grid: (u32, u32),
    params: &[u32],
    reps: u32,
    label: &str,
) -> Result<()> {
    let gpu = d.gpu;
    let cb = gpu.begin(true)?;
    let mut times = timing::Timings::begin(gpu, cb, true)?;
    for _ in 0..reps {
        d.run(cb, key, args, grid, params);
    }
    times.mark(cb, "probe");
    gpu.barrier_to_host(cb);
    let start = ns();
    d.finish(cb)?;
    let end = ns();
    eprintln!("RATE {label} {key} {reps} {start} {end}");
    times.log(256, None)
}
#[test]
fn markers() {
    for pair in [false, true] {
        for choice in ["real", "keep2", "wait2", "lds", "sync"] {
            let (s, _) = source(choice, pair);
            let x = instrument(s, true);
            assert_eq!(x.matches("stamp(baseIndex+").count(), 2);
        }
    }
    assert_eq!(stream(4, 64).matches("coopMatMulAdd").count(), 64);
}
#[test]
#[ignore = "mini hardware counters"]
fn rate() -> Result<()> {
    assert!(env::var_os("MUSE_MEASURE_CYCLES").is_some());
    let gpu = Gpu::open(None, Some(32))?;
    eprintln!("PERIOD {}", gpu.props.limits.timestamp_period);
    let mode = env::var("SUITE").unwrap();
    let direct = matches!(mode.as_str(), "direct" | "ssa" | "reload" | "array");
    let mut d = if direct {
        Device {
            gpu: &gpu,
            arena: Arena::new(&gpu)?,
            kernels: HashMap::new(),
            device_limit: u64::MAX,
            tile: None,
            flow: flow::Flow::default(),
            packed_x: None,
            residual: None,
            blocked: false,
            joint: false,
            parallel_load: false,
            kv_f32: false,
            storage: Storage::Fp16,
            loaded_words: 0,
        }
    } else {
        Device::with_storage(&gpu, false, false, Storage::Fp16)?
    };
    // Every FP16 input is exactly 1/16. Each product increments all
    // accumulator entries by 1/16. All checksums are exact binary fractions.
    let x = d.upload(&[0u8, 0x2c].repeat(8 * 256))?;
    let y = d.scratch(3072, 32)?;
    let clock = d.scratch(3072, 8)?;
    let rounds: u32 = env::var("ROUNDS").unwrap().parse().unwrap();
    let cases = match mode.as_str() {
        "pilot" => vec![(1, 64), (4, 64), (16, 128)],
        _ => vec![
            (1, 64),
            (2, 64),
            (4, 64),
            (8, 64),
            (16, 64),
            (16, 16),
            (16, 128),
            (4, 128),
            (4, 256),
            (4, 512),
            (1, 512),
            (16, 512),
        ],
    };
    let mut keys = vec![];
    for &(chains, width) in &cases {
        for clocks in [true, false] {
            let key: &'static str =
                Box::leak(format!("a{chains}u{width}t{}", clocks as u32).into_boxed_str());
            eprintln!("KERNEL {key}");
            if direct {
                let words = crate::spv::muse_cycles::emit(chains, width, clocks, &mode);
                let file = std::path::Path::new(&env::var("PROBE_SAVE").unwrap())
                    .join(format!("{key}.spv"));
                std::fs::write(
                    &file,
                    words
                        .iter()
                        .flat_map(|w| w.to_le_bytes())
                        .collect::<Vec<_>>(),
                )?;
                assert!(Command::new("spirv-val")
                    .args(["--target-env", "vulkan1.2"])
                    .arg(file)
                    .status()?
                    .success());
                let e = Emitted {
                    texel: 0,
                    name: key.into(),
                    words,
                    bindings: if clocks { 3 } else { 2 },
                    subgroup: 32,
                };
                let range = vk::PushConstantRange::default()
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
                    .size(20);
                d.kernels
                    .insert(key, Pipeline::with_push_constants(&gpu, &e, &[range])?);
            } else {
                let source = stream(chains, width);
                let src = if clocks {
                    instrument(source.clone(), false)
                } else {
                    source
                };
                d.compile(
                    key,
                    &src,
                    if clocks { 3 } else { 2 },
                    &[&format!("CHAINS={chains}"), &format!("UNROLL={width}")],
                )?;
            }
            keys.push((key, chains, clocks));
        }
    }
    for r in 0..rounds {
        for j in 0..keys.len() {
            let i = if r % 2 == 0 { j } else { keys.len() - 1 - j };
            let (key, chains, clocks) = keys[(i + (r / 2) as usize * 3) % keys.len()];
            let args = [x.into(), y.into(), clock.into()];
            let args = &args[..if clocks { 3 } else { 2 }];
            let work = if clocks {
                vec![
                    (1, 1024, 1),
                    (1, 8192, 1),
                    (24, 4096, 1),
                    (1536, 1024, 3),
                    (3072, 1024, 6),
                ]
            } else {
                vec![(3072, 8192, if mode == "pilot" { 2 } else { 9 })]
            };
            for (waves, n, reps) in work {
                d.arena.zero(&gpu, y)?;
                if clocks {
                    d.arena.zero(&gpu, clock)?;
                }
                let label = format!("raw_{key}_{waves}_{n}_{r}");
                timed(&d, key, args, (waves, 1), &[n], reps, &label)?;
                let expected = (n as f32 / 16. + (chains * (chains - 1) / 2) as f32) * 8.;
                let got = floats(d.arena.download(&gpu, y, 0, waves as usize * 32 * 4)?);
                assert!(
                    got.iter().all(|&v| v == expected),
                    "{key}, {} vs {expected}",
                    got[0]
                );
                if clocks {
                    save(&mut d, clock, 2 * waves, &label)?;
                }
            }
        }
    }
    gpu.check()
}

#[test]
#[ignore = "mini hardware counters and Muse weights"]
fn grids() -> Result<()> {
    assert!(env::var_os("MUSE_MEASURE_CYCLES").is_some());
    let gpu = Gpu::open(None, Some(32))?;
    eprintln!("PERIOD {}", gpu.props.limits.timestamp_period);
    let cp = Checkpoint::open(std::path::Path::new(&env::var("MUSE_MODEL").unwrap()))?;
    let rounds: u32 = env::var("ROUNDS").unwrap().parse().unwrap();
    for (op, width, k, groups, reps) in [("pair", 2 * FF, H, 312, 14), ("down", H, FF, 48, 26)] {
        let pair = op == "pair";
        let mut d = Device::with_storage(&gpu, false, false, Storage::Fp16)?;
        let tensor = |key: &str| cp.tensor(&format!("{TEXT}.layers.51.{key}_proj.weight")).0;
        let raw = if pair {
            panel::arrange(
                tensor("mlp.gate"),
                Some(tensor("mlp.up")),
                H as usize,
                64,
                64,
            )
        } else {
            panel::arrange(tensor("mlp.down"), None, k as usize, 64, 64)
        };
        let converted = d.load_words(&raw)?;
        let b = d.upload(&converted)?;
        let a = d.upload(
            &(0..256 * k)
                .flat_map(|p| {
                    half::f16::from_f32(
                        ((p.wrapping_mul(2654435761) >> 8) % 4093) as f32 / 2046. - 1.,
                    )
                    .to_le_bytes()
                })
                .collect::<Vec<_>>(),
        )?;
        let y = d.scratch(256, if pair { width / 4 } else { width })?;
        let slots = groups * 8 * (k.div_ceil(1024) + 1);
        let clock = d.scratch(slots, 4)?;
        let args = [a.into(), b.into(), b.into(), y.into(), clock.into()];
        let params = [256, if pair { FF } else { H }, k];
        let choice = env::var("FEED").unwrap_or_else(|_| "real".to_owned());
        assert!(matches!(
            choice.as_str(),
            "real" | "keep2" | "wait2" | "lds" | "sync"
        ));
        eprintln!("FEED {choice}");
        let (src, flags) = source(&choice, pair);
        eprintln!("KERNEL {op}0");
        d.compile("original", &src, 4, &flags)?;
        eprintln!("KERNEL {op}1");
        d.compile("marked", &instrument(src, true), 5, &flags)?;
        let len = 256 * width as usize * if pair { 1 } else { 4 };
        let mut reference = Vec::<u8>::new();
        for r in 0..rounds {
            for j in 0..2 {
                let marked = (r + j) % 2 == 1;
                let key = if marked { "marked" } else { "original" };
                let mut init = vec![0xa5; len];
                if !reference.is_empty() {
                    for (i, x) in init.iter_mut().enumerate() {
                        if pair || i % (4 * width as usize) < 48 * 128 * 4 {
                            *x = !reference[i];
                        }
                    }
                }
                d.arena.upload(&gpu, y, 0, &init)?;
                if marked {
                    d.arena.zero(&gpu, clock)?;
                }
                let label = format!("{op}_{}_{}", marked as u32, r);
                timed(
                    &d,
                    key,
                    &args[..if marked { 5 } else { 4 }],
                    (1, groups),
                    &params,
                    reps,
                    &label,
                )?;
                let got = d.arena.download(&gpu, y, 0, len)?;
                if reference.is_empty() {
                    let mut proc = Command::new("sha256sum")
                        .stdin(Stdio::piped())
                        .stdout(Stdio::piped())
                        .spawn()?;
                    proc.stdin.take().unwrap().write_all(&got)?;
                    let out = proc.wait_with_output()?;
                    assert!(out.status.success());
                    eprintln!(
                        "DIGEST {op} {}",
                        String::from_utf8_lossy(&out.stdout)
                            .split_whitespace()
                            .next()
                            .unwrap()
                    );
                    reference = got;
                } else {
                    assert!(got == reference);
                }
                eprintln!("EXACT {label} {len}");
                if marked {
                    save(&mut d, clock, slots, &label)?;
                }
            }
        }
    }
    gpu.check()
}
