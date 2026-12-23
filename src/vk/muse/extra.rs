//! Optional experiments outside the dense projections of +cut+gate.
use super::*;

fn attention(opts: &str) -> String {
    let mut src = side::fused("desc", if opts.contains('p') { "pair" } else { "shared" });
    // With finite logits one of the two arguments is always zero. Keep
    // both recurrence updates in their original order.
    if opts.contains('e') {
        src=src.replace("float p=exp(maximum[h]-next),r=exp(score-next);",
            "float coeff=exp(-abs(maximum[h]-score)); float p=maximum[h]<score?coeff:1.,r=maximum[h]<score?1.:coeff;");
    }
    if opts.contains('f') {
        // Separate full iterations from the last, partial one. The
        // reversed row traversal also supports input lengths below 256.
        let (prefix, rest) = src.split_once("for(uint i=0;i<end;i+=UNROLL){").unwrap();
        let (body, tail) = rest
            .split_once("    for(uint h=0;h<GROUP;h++) for(uint j=0;j<4;j++){")
            .unwrap();
        let full = body
            .replace("min(i+j,end-1)", "(i+j)")
            .replace("if(i+j<end){", "{");
        src=format!("{prefix}uint i=0; for(;i+UNROLL<=end;i+=UNROLL){{{full} if(i<end){{{body}    for(uint h=0;h<GROUP;h++) for(uint j=0;j<4;j++){{{tail}");
    }
    if opts.contains('d') {
        // Separate the two memory streams within an iteration.
        let (begin, rest) = src.split_once("            val[j]=").unwrap();
        let stmt = if opts.contains('f') {
            "(i+j)"
        } else {
            "min(i+j,end-1)"
        };
        src = format!(
            "{begin}}}for(uint j=0;j<UNROLL;j++){{uint b=({stmt}*2+head/16)*64+t; val[j]={rest}"
        );
    }
    src
}

fn skip(opts: &str) -> String {
    let mut src = include_str!("residual.comp").to_owned();
    if opts.contains('s') {
        // Separate reduction slots allow a single publish barrier per
        // reduction without a writer reusing a slot that is still live.
        src = src
            .replace("partial[8]", "partial[16]")
            .replace("reduce_sum(float v)", "reduce_sum(float v,uint off)")
            .replace("partial[gl_", "partial[off+gl_")
            .replace(
                "    barrier();\n    return subgroupAdd(p);",
                "    return subgroupAdd(p);",
            )
            .replacen("reduce_sum(sum)", "reduce_sum(sum,0)", 1)
            .replace("reduce_sum(sum)", "reduce_sum(sum,8)");
    }
    if opts.contains('g') {
        // Broadcast the already reduced result of lane zero.
        src=src.replace("#extension GL_KHR_shader_subgroup_arithmetic : require",
           "#extension GL_KHR_shader_subgroup_arithmetic : require\n#extension GL_KHR_shader_subgroup_shuffle : require")
            .replace("return subgroupAdd(p);","return subgroupShuffle(subgroupAdd(p),0u);");
    }
    if opts.contains('r') {
        src = src.replace(
            "row=gl_WorkGroupID.x;",
            "row=gl_NumWorkGroups.x-1u-gl_WorkGroupID.x;",
        );
    }
    if opts.contains('v') {
        src = src.replace(
            "a[(i/64*256+row)*64+i%64]",
            "a[(t/64*256+row)*64+t%64+j*65536]",
        );
    }
    src
}
pub(super) fn select(d: &mut Device, suffix: &str) -> Result<()> {
    if !matches!(suffix, "att" | "skip" | "extra") {
        return Err(HerbertError::Config(format!(
            "unsupported extra mode {suffix}"
        )));
    }
    if suffix != "skip" {
        d.generated(
            "extra_attention",
            5,
            &["GROUP=4", "UNROLL=4", "PACKED"],
            || attention("ef"),
        )?;
        d.flow.gqa = Some(("extra_attention", 4));
    }
    if suffix != "att" {
        d.generated("extra_skip", 5, &["PRELOAD"], || skip("sr"))?;
        d.flow.skip = Some("extra_skip");
    }
    Ok(())
}
#[test]
fn reductions() {
    let s = skip("sr");
    assert_eq!(s.matches("barrier();").count(), 1);
    assert_eq!(s.matches("partial[off+").count(), 2);
    for arg in ["0", "8"] {
        assert!(s.contains(&format!("reduce_sum(sum,{arg})")));
    }
    let a = attention("ef");
    assert_eq!(a.matches("float coeff=exp(").count(), 4);
    let (main, tail) = a.split_once("if(i<end)").unwrap();
    assert!(!main.contains("if(i+j<end){"));
    // Both the SCORES branch and the standard branch check the remainder.
    assert_eq!(tail.matches("if(i+j<end){").count(), 2);
    assert_eq!(a.matches("if(i<end)").count(), 1);
}
#[test]
#[ignore = "Vulkan and FP16"]
fn measure() -> Result<()> {
    let variant = std::env::var("EXTRA_ROWS").ok();
    let rows = variant.as_deref().unwrap_or("256").parse::<u32>().unwrap();
    assert!((1..=256).contains(&rows));
    let gpu = Gpu::open(None, Some(32))?;
    let mut d = Device::with_storage(&gpu, false, false, Storage::Fp16)?;
    let data = |n: u32, seed: u32| {
        (0..n)
            .map(|p| {
                (((p.wrapping_mul(2654435761).wrapping_add(seed)) >> 8) % 4093) as f32 / 2046. - 1.
            })
            .collect::<Vec<_>>()
    };
    let half = |n, seed| {
        data(n, seed)
            .into_iter()
            .flat_map(|x| half::f16::from_f32(x).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let x = d.upload(bytes(&data(
        256 * H,
        if variant.is_some() { 0x1240000 } else { 1 },
    )))?;
    let init = data(256 * H, 0x173400);
    let y = d.upload(bytes(&init))?;
    let post = d.upload(&half(H, 10))?;
    let pre = d.upload(&half(H, 0x2900000))?;
    let k = d.upload(&half(256 * 256, 0x17300))?;
    let v = d.upload(&half(256 * 256, 0x7230000))?;
    let out = d.scratch(256, H)?;
    let packed = d.scratch(128, 4096)?;
    d.compile("pack_input", include_str!("pack-input.comp"), 2, &[])?;
    for kind in ["residual", "local", "global"] {
        let skip = kind == "residual";
        let mut keys = Vec::new();
        if skip {
            for key in ["baseline", "s", "r", "sr", "g", "sg", "v", "sv", "srv"] {
                d.compile(
                    key,
                    &self::skip(if key == "baseline" { "" } else { key }),
                    5,
                    &["PRELOAD"],
                )?;
                keys.push((key, 0, false));
            }
        } else {
            for opts in ["", "e", "f", "ef", "d", "ed", "efd", "p", "pe", "pef"] {
                for u in if variant.is_some() {
                    vec![2, 3, 4, 6, 8]
                } else {
                    vec![2, 4, 1]
                } {
                    if variant.is_some() && !matches!(opts, "" | "f" | "ef" | "pef") {
                        continue;
                    }
                    let key: &'static str = Box::leak(format!("a{u}{opts}").into_boxed_str());
                    let unroll = format!("UNROLL={u}");
                    d.compile(
                        key,
                        &self::attention(opts),
                        5,
                        &["GROUP=4", &unroll, "PACKED"],
                    )?;
                    keys.push((key, 4, true));
                }
            }
        }
        let mut reference = Vec::new();
        let mut viable = Vec::new();
        let call = |d: &Device, cb, key: &str, g: u32, direct: bool| {
            if skip {
                d.run(
                    cb,
                    key,
                    &[x.into(), post.into(), pre.into(), y.into(), out.into()],
                    (rows, 1),
                    &[],
                );
            } else {
                let target = if direct { packed } else { out };
                d.run(
                    cb,
                    key,
                    &[x.into(), k.into(), v.into(), y.into(), target.into()],
                    (32u32 / g, rows),
                    &[0, 256, (kind == "local") as u32, 0, 0],
                );
                if !direct {
                    d.run(
                        cb,
                        "pack_input",
                        &[out.into(), packed.into()],
                        (2048, 1),
                        &[256, 4096, 64],
                    );
                }
            }
        };
        for (key, g, direct) in keys {
            d.arena.upload(&gpu, y, 0, bytes(&init))?;
            d.arena.zero(&gpu, packed)?;
            if skip {
                d.arena.zero(&gpu, out)?;
            }
            let cb = gpu.begin(true)?;
            call(&d, cb, key, g, direct);
            gpu.barrier_to_host(cb);
            d.finish(cb)?;
            let mut got = if skip {
                d.arena.download(&gpu, out, 0, (256 * H * 2) as usize)?
            } else {
                d.arena.download(&gpu, packed, 0, packed.size as usize)?
            };
            if skip {
                got.extend(d.arena.download(&gpu, y, 0, y.size as usize)?);
            }
            if reference.is_empty() {
                reference = got.clone();
            }
            let diff = reference
                .iter()
                .zip(&got)
                .filter(|(a, b)| **a != **b)
                .count();
            if diff > 0 && std::env::var_os("TUNE_FUSE").is_some() {
                for (i, (a, b)) in reference
                    .chunks_exact(2)
                    .zip(got.chunks_exact(2))
                    .enumerate()
                    .filter(|(_, (a, b))| a != b)
                    .take(4)
                {
                    eprintln!("WORD {key} {i} {a:?} {b:?}");
                }
            }
            eprintln!("DIFF {kind} {key} {diff} {}", reference.len());
            if diff == 0 {
                viable.push((key, g, direct));
            }
        }
        for r in 0..8 {
            for i in 0..viable.len() {
                let j = if r % 2 == 0 { i } else { viable.len() - 1 - i };
                let (key, g, direct) = viable[(j + 7 * (r / 2)) % viable.len()];
                d.arena.upload(&gpu, y, 0, bytes(&init))?;
                let cb = gpu.begin(true)?;
                let mut timer = timing::Timings::begin(&gpu, cb, true)?;
                for _ in 0..32 {
                    call(&d, cb, key, g, direct);
                }
                timer.mark(cb, "side");
                d.finish(cb)?;
                eprintln!("SIDE {kind} {key} {r}");
                timer.log(256, None)?;
            }
        }
    }
    gpu.check()
}
