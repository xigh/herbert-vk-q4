//! Optional schedules for the two centred reductions after Down in +att.
use super::*;

impl Device<'_> {
    pub(super) fn down_residual(
        &self,
        cb: vk::CommandBuffer,
        rows: u32,
        projected: Buffer,
        post: Buffer,
        pre: Buffer,
        state: Buffer,
        packed: Buffer,
    ) {
        if let Some(key) = self.flow.down_skip {
            self.run(
                cb,
                key,
                &[
                    projected.into(),
                    post.into(),
                    pre.into(),
                    state.into(),
                    packed.into(),
                ],
                (rows, 1),
                &[],
            );
        } else {
            self.residual(cb, rows, projected, post, pre, state, packed);
        }
    }
}

// Specialize only the Herbert FP16 extra_skip template. Require exact
// instructions and IDs so changes to the template fail closed.
fn specialize(forward: bool, nt: u32) -> Result<Vec<u32>> {
    let invalid = || HerbertError::Backend("unexpected FP16 extra_skip template".to_string());
    let src = crate::spv::muse::emit("extra_skip", 5, &["PRELOAD"], true, "herbert")
        .ok_or_else(invalid)?;
    let mut dst = src[..5].to_vec();
    let mut pos = 5;
    let mut found = 0;
    while pos < src.len() {
        let n = (src[pos] >> 16) as usize;
        if n == 0 || pos + n > src.len() {
            return Err(invalid());
        }
        let op = &src[pos..pos + n];
        match op {
            // OpCopyObject WorkGroupID.x instead of last - WorkGroupID.x.
            [0x50082, 8, 87, 83, 86] if forward => {
                dst.extend([0x40053, 8, 87, 86]);
                found |= 4;
            }
            // OpStore with MemoryAccess Nontemporal, independently for
            // the FP32 residual and FP16 packed input.
            [0x3003e, 198, 192] if nt & 1 != 0 => {
                dst.extend([0x4003e, 198, 192, 4]);
                found |= 1;
            }
            [0x3003e, 265, 263] if nt & 2 != 0 => {
                dst.extend([0x4003e, 265, 263, 4]);
                found |= 2;
            }
            _ => dst.extend_from_slice(op),
        }
        pos += n;
    }
    if found != nt + 4 * u32::from(forward) {
        return Err(invalid());
    }
    Ok(dst)
}
pub(super) fn select(d: &mut Device, mode: &str) -> Result<()> {
    if d.storage != Storage::Fp16 || backend()? != "herbert" {
        return Err(HerbertError::Config(
            "MUSE_DOWN_NORM requires Herbert FP16".into(),
        ));
    }
    let slot = &mut d.flow.tiles.down;
    let mode = if let Some(mode) = mode.strip_prefix("serial-") {
        *slot = slot.map(tiles::Split::serialize);
        mode
    } else {
        mode
    };
    let mode = if let Some(mode) = mode.strip_prefix("tail-") {
        *slot = slot.map(tiles::Split::tail_first);
        mode
    } else {
        mode
    };
    let (key, forward, nt) = match mode {
        "stream" => ("stream_skip", false, 0),
        "late" => ("residual", false, 0),
        "reverse" => ("finish_reverse", false, 0),
        "forward" => ("finish_forward", true, 0),
        "state" => ("finish_state", true, 1),
        "packed" => ("finish_packed", true, 2),
        "both" => ("finish_both", true, 3),
        "reverse-both" => ("finish_reverse_both", false, 3),
        _ => {
            return Err(HerbertError::Config(format!(
                "invalid MUSE_DOWN_NORM {mode}"
            )))
        }
    };
    if !d.kernels.contains_key(key) {
        let words = specialize(forward, nt)?;
        #[cfg(test)]
        catalogue::record(key, 5, &[], true, &words)?;
        let module = Emitted {
            texel: 0,
            name: key.into(),
            words,
            bindings: 5,
            subgroup: 32,
        };
        let range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(20);
        d.kernels.insert(
            key,
            Pipeline::with_push_constants(d.gpu, &module, &[range])?,
        );
    }
    d.flow.down_skip = Some(key);
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "private RADV and Muse on mini"]
fn joint() -> Result<()> {
    use std::{
        env,
        time::{SystemTime, UNIX_EPOCH},
    };
    let ns = || {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    };
    let cp = Checkpoint::open(std::path::Path::new(&env::var("MUSE_MODEL").unwrap()))?;
    let gpu = Gpu::open(None, Some(32))?;
    let mut d = Device::with_storage(&gpu, false, false, Storage::Fp16)?;
    d.enable_joint()?;
    d.select_prefill(&format!("{}+att", catalogue::MODE))?;
    let baseline = d.flow;
    let raw = panel::arrange(
        cp.tensor(&format!("{TEXT}.layers.50.mlp.down_proj.weight"))
            .0,
        None,
        FF as usize,
        64,
        64,
    );
    let converted = d.load_words(&raw)?;
    let b = d.upload(&converted)?;
    let data = |p: u32| ((p.wrapping_mul(2654435761) >> 8) % 4093) as f32 / 2046. - 1.;
    let a = d.upload(
        &(0..256 * FF)
            .flat_map(|p| half::f16::from_f32(data(p)).to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let post = d.weight(
        &cp,
        &format!("{TEXT}.layers.50.post_feedforward_layernorm.weight"),
    )?;
    let pre = d.weight(&cp, &format!("{TEXT}.layers.51.input_layernorm.weight"))?;
    let init = (0..256 * H)
        .flat_map(|p| data(p + 781).to_le_bytes())
        .collect::<Vec<_>>();
    let state = d.upload(&init)?;
    let y = d.scratch(256, H)?;
    let packed = d.scratch(128, H)?;
    let args = [a.into(), b.into(), b.into(), y.into()];
    let mut plans = Vec::new();
    for spec in env::var("CASES").unwrap().split(',') {
        let (mode, norm) = spec.split_once('_').unwrap();
        let k: &'static str = Box::leak(format!("D{mode}").into_boxed_str());
        if !d.kernels.contains_key(k) {
            eprintln!("PLAN {k}");
            down_probe::prepare(&mut d, k, false)?;
        }
        d.flow = baseline;
        select(&mut d, norm)?;
        d.flow.tiles.down = d.flow.tiles.down.map(|p| p.with_main(k));
        plans.push((spec.to_owned(), d.flow));
    }
    let call = |d: &Device, cb, rows, part: &str| {
        if part != "norm" {
            d.flow
                .tiles
                .down
                .unwrap()
                .dispatch(d, cb, &args, [rows, H, FF]);
        }
        if part != "grid" {
            d.down_residual(cb, rows, y, post, pre, state, packed);
        }
    };
    for rows in [256, 201, 1] {
        let mut reference = None;
        for (name, flow) in &plans {
            d.flow = *flow;
            d.arena.upload(&gpu, state, 0, &init)?;
            d.arena.upload(&gpu, y, 0, &vec![0xa5; init.len()])?;
            d.arena
                .upload(&gpu, packed, 0, &vec![0xa5; init.len() / 2])?;
            let cb = gpu.begin(true)?;
            call(&d, cb, rows, "joint");
            gpu.barrier_to_host(cb);
            d.finish(cb)?;
            let got = [
                d.arena.download(&gpu, y, 0, init.len())?,
                d.arena.download(&gpu, state, 0, init.len())?,
                d.arena.download(&gpu, packed, 0, init.len() / 2)?,
            ];
            let base = reference.get_or_insert_with(|| got.clone());
            for i in 0..3 {
                assert!(got[i] == base[i], "mismatch {name} rows={rows} buffer={i}");
            }
            eprintln!("EXACT {name} {rows}");
        }
    }
    for part in env::var("PARTS").unwrap().split(',') {
        let rounds = env::var("ROUNDS").unwrap().parse::<usize>().unwrap();
        let reps = if part == "norm" { 192 } else { 16 };
        for r in 0..rounds {
            let count = plans.len();
            for j in 0..count {
                let idx = if r % 2 == 0 { j } else { count - 1 - j };
                let (name, flow) = &plans[(idx + r / 2) % count];
                d.flow = *flow;
                d.arena.upload(&gpu, state, 0, &init)?;
                let cb = gpu.begin(true)?;
                call(&d, cb, 256, "joint");
                let mut t = timing::Timings::begin(&gpu, cb, true)?;
                for _ in 0..reps {
                    call(&d, cb, 256, part);
                }
                t.mark(cb, "probe");
                let start = ns();
                d.finish(cb)?;
                let end = ns();
                eprintln!("PROBE down {part}_{name} {r} 52 {FF} {reps} {start} {end}");
                t.log(256, None)?;
            }
        }
    }
    gpu.check()
}

// Keep the FP32 shared-memory round trip. Only hint the final FP16 store.
fn attention_nt() -> Result<Vec<u32>> {
    let invalid = || HerbertError::Backend("unexpected FP16 extra_attention template".into());
    let src = crate::spv::muse::emit(
        "extra_attention",
        5,
        &["GROUP=4", "UNROLL=4", "PACKED"],
        true,
        "herbert",
    )
    .ok_or_else(invalid)?;
    let mut dst = src[..5].to_vec();
    let mut pos = 5;
    let mut stores = 0;
    while pos < src.len() {
        let n = (src[pos] >> 16) as usize;
        if n == 0 || pos + n > src.len() {
            return Err(invalid());
        }
        match &src[pos..pos + n] {
            [0x3003e, 598, 596] => {
                dst.extend([0x4003e, 598, 596, 4]);
                stores += 1;
            }
            op => dst.extend_from_slice(op),
        }
        pos += n;
    }
    if stores != 1 {
        return Err(invalid());
    }
    Ok(dst)
}

/// Optional schedules for the +att path. Keep the post-Down choice independent.
pub(super) fn select_side(d: &mut Device, mode: &str) -> Result<()> {
    if d.storage != Storage::Fp16
        || backend()? != "herbert"
        || d.flow.gqa != Some(("extra_attention", 4))
        || !matches!(mode, "attention" | "residual" | "both")
    {
        return Err(HerbertError::Config(format!(
            "MUSE_SIDE_NT={mode} requires Herbert FP16 +att and attention, residual or both"
        )));
    }
    if mode != "residual" {
        let key = "side_attention_nt";
        if !d.kernels.contains_key(key) {
            let words = attention_nt()?;
            #[cfg(test)]
            catalogue::record(key, 5, &[], true, &words)?;
            let module = Emitted {
                texel: 0,
                name: key.into(),
                words,
                bindings: 5,
                subgroup: 32,
            };
            let range = vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(20);
            d.kernels.insert(
                key,
                Pipeline::with_push_constants(d.gpu, &module, &[range])?,
            );
        }
        d.flow.gqa = Some((key, 4));
    }
    if mode != "attention" {
        let down = d.flow.down_skip;
        select(d, "reverse-both")?;
        d.flow.skip = d.flow.down_skip;
        d.flow.down_skip = down;
    }
    Ok(())
}
#[cfg(test)]
#[test]
fn side_template_matches_probe() {
    assert_eq!(
        attention_nt().unwrap(),
        super::edges::attention(false, false, true)
    );
}
