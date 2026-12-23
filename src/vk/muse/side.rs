//! Equivalent row traversals for the first causal block. All keys in one
//! row are visited in original order. Only workgroup-to-query mapping moves.
#[cfg(test)]
use super::*;

pub(super) fn attention(order: &str) -> String {
    let expr=match order{
        "asc"=>"gl_WorkGroupID.y",
        "desc"=>"gl_NumWorkGroups.y-1u-gl_WorkGroupID.y",
        "fold"=>"((gl_WorkGroupID.y%2u==0u)?(gl_NumWorkGroups.y-1u-gl_WorkGroupID.y/2u):(gl_WorkGroupID.y/2u))",
        _=>unreachable!()
    };
    include_str!("gqa.comp").replace("first_row+gl_WorkGroupID.y", &format!("first_row+{expr}"))
}

pub(super) fn fused(order: &str, cast: &str) -> String {
    let shader = attention(order);
    match cast{
        "normal"=>shader,
        "precise"=>shader.replace("float z=","precise float z="),
        "round"=>shader.replace("float16_t(z);",
        "float16_t(uintBitsToFloat((floatBitsToUint(z)+4095u+((floatBitsToUint(z)>>13)&1u))&0xffffe000u));"),
        "identity"=>shader.replace("#version 450","#version 450\n#extension GL_KHR_shader_subgroup_shuffle : require")
            .replace("float16_t(z);","float16_t(subgroupShuffle(z,t));"),
        "pair"=>shader.replace("#version 450","#version 450\n#extension GL_KHR_shader_subgroup_shuffle : require")
            .replace("float16_t out16[]","f16vec2 out16[]")
            .replace("out16[(col/64*256+row)*64+col%64]=float16_t(z);",
              "float other=subgroupShuffle(z,t|1u);if((t&1u)==0u)out16[(col/64*256+row)*32+col%64/2]=f16vec2(z,other);"),
        "shared"=>shader.replace("void main(){","shared float tmp[32];\nvoid main(){")
            .replace("uint col=(head+h)", "tmp[t]=z;barrier();z=tmp[t];barrier();uint col=(head+h)"),
        _=>unreachable!()
    }
}

#[cfg(test)]
pub(super) fn residual(order: &str) -> String {
    let raw = include_str!("residual.comp");
    if order == "preload" {
        return raw.into();
    }
    let mut before = String::new();
    let mut shader = raw.to_owned();
    for (name, enabled) in [
        ("post", matches!(order, "post" | "both")),
        ("pre", matches!(order, "pre" | "both")),
    ] {
        if enabled {
            before.push_str(&format!(
                "uint {name}cache[26];for(uint j=0;j<26;j++) {name}cache[j]={name}[(t+j*256)/2];\n"
            ));
            shader = shader.replace(&format!("{name}[i/2]"), &format!("{name}cache[j]"));
        }
    }
    shader.replace("float values[26];", &format!("{before}float values[26];"))
}

#[test]
#[ignore = "Vulkan and FP16"]
fn measure() -> Result<()> {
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
    let x = d.upload(bytes(&data(256 * H, 1)))?;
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
            for key in ["preload", "post", "pre", "both"] {
                d.compile(key, &residual(key), 5, &["PRELOAD"])?;
                keys.push((key, 0, false));
            }
        } else if std::env::var_os("TUNE_FUSE").is_some() {
            for (key, cast) in [
                ("control", ""),
                ("normal", "normal"),
                ("precise", "precise"),
                ("identity", "identity"),
                ("paired", "pair"),
                ("round", "round"),
                ("shared", "shared"),
            ] {
                let mut flags = vec!["GROUP=4", "UNROLL=2"];
                let direct = !cast.is_empty();
                if direct {
                    flags.push("PACKED");
                }
                let source = if direct {
                    fused("desc", cast)
                } else {
                    attention("asc")
                };
                eprintln!("FUSE {kind} {key}");
                d.compile(key, &source, 5, &flags)?;
                keys.push((key, 4, direct));
            }
        } else {
            for order in ["asc", "desc", "fold"] {
                for (g, u) in [(4, 2), (4, 1), (4, 4), (2, 2), (2, 4), (1, 4), (8, 1)] {
                    for direct in [false, true] {
                        let key: &'static str = Box::leak(
                            format!("{order}_{g}_{u}_{}", u32::from(direct)).into_boxed_str(),
                        );
                        let (group, unroll) = (format!("GROUP={g}"), format!("UNROLL={u}"));
                        let mut defs = vec![group.as_str(), unroll.as_str()];
                        if direct {
                            defs.push("PACKED");
                        }
                        d.compile(key, &attention(order), 5, &defs)?;
                        keys.push((key, g, direct));
                    }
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
                    (256, 1),
                    &[],
                );
            } else {
                let target = if direct { packed } else { out };
                d.run(
                    cb,
                    key,
                    &[x.into(), k.into(), v.into(), y.into(), target.into()],
                    (32u32 / g, 256),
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
        for r in 0..5 {
            for i in 0..viable.len() {
                let j = if r % 2 == 0 { i } else { viable.len() - 1 - i };
                let (key, g, direct) = viable[(j + 7 * (r / 2)) % viable.len()];
                d.arena.upload(&gpu, y, 0, bytes(&init))?;
                let cb = gpu.begin(true)?;
                let mut timer = timing::Timings::begin(&gpu, cb, true)?;
                for _ in 0..64 {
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
