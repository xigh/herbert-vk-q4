//! Two optional persistent variants of the same native 256 x 128 projection.
//! A workgroup either strides across the panel space or obtains the next
//! panel from a single atomic queue. Original per-panel summation is retained.
use super::*;
use rspirv::spirv::Op;
fn op(out: &mut Vec<u32>, code: Op, fields: &[u32]) {
    out.push(((fields.len() as u32 + 1) << 16) | code as u32);
    out.extend(fields)
}
fn module(workers: u32, queue: bool) -> Vec<u32> {
    let s = crate::spv::muse::emit(
        "rows_down12",
        4,
        &[
            "RM=4", "RN=4", "SM=4", "SN=2", "BK=64", "PAD=8", "BLOCK_W", "HOIST", "STREAM_B",
            "XA_LATE",
        ],
        true,
        "herbert",
    )
    .unwrap();
    // Assert the template interface, epilogue and loop entry before rewriting it.
    assert_eq!((s.len(), s[3]), (4153, 2470));
    assert_eq!(&s[528..532], &[0x4003d, 6, 33, 32]);
    assert_eq!(&s[565..572], &[0x700f5, 6, 2421, 25, 5, 84, 51]);
    assert_eq!(&s[4149..], &[0x200f8, 2289, 0x100fd, 0x10038]);
    let mut out = s[..46].to_vec();
    out[3] = 2490;
    if queue {
        out[32] += 2 << 16;
        out.extend([2472, 2474]);
    }
    out.extend(&s[46..52]);
    if queue {
        op(&mut out, Op::Decorate, &[2470, 2]);
        op(&mut out, Op::MemberDecorate, &[2470, 0, 35, 0]);
        op(&mut out, Op::Decorate, &[2472, 34, 0]);
        op(&mut out, Op::Decorate, &[2472, 33, 2]);
    }
    out.extend(&s[52..486]);
    if queue {
        op(&mut out, Op::TypeStruct, &[2470, 6]);
        op(&mut out, Op::TypePointer, &[2471, 12, 2470]);
        op(&mut out, Op::Variable, &[2471, 2472, 12]);
        op(&mut out, Op::TypePointer, &[2473, 4, 6]);
        op(&mut out, Op::Variable, &[2473, 2474, 4]);
        op(&mut out, Op::TypePointer, &[2475, 12, 6]);
        op(&mut out, Op::Constant, &[6, 2476, 5]); // QueueFamily
    }
    op(&mut out, Op::Constant, &[6, 2477, 52]);
    op(&mut out, Op::Constant, &[6, 2478, workers]);
    out.extend(&s[486..528]);
    op(&mut out, Op::Load, &[6, 2479, 32]);
    op(&mut out, Op::Branch, &[2480]);
    op(&mut out, Op::Label, &[2480]);
    if !queue {
        op(&mut out, Op::Phi, &[6, 33, 2479, 5, 2481, 2482]);
    }
    op(&mut out, Op::LoopMerge, &[2483, 2482, 2]); // DontUnroll
    op(&mut out, Op::Branch, &[2484]);
    op(&mut out, Op::Label, &[2484]);
    if queue {
        op(&mut out, Op::IEqual, &[55, 2485, 20, 25]);
        op(&mut out, Op::SelectionMerge, &[2486, 0]);
        op(&mut out, Op::BranchConditional, &[2485, 2487, 2486]);
        op(&mut out, Op::Label, &[2487]);
        op(&mut out, Op::AccessChain, &[2475, 2488, 2472, 25]);
        op(&mut out, Op::AtomicIAdd, &[6, 2489, 2488, 2476, 25, 31]);
        op(&mut out, Op::Store, &[2474, 2489]);
        op(&mut out, Op::Branch, &[2486]);
        op(&mut out, Op::Label, &[2486]);
        op(&mut out, Op::ControlBarrier, &[39, 39, 257]);
        op(&mut out, Op::Load, &[6, 33, 2474]);
    }
    op(&mut out, Op::ULessThan, &[55, 2490, 33, 2477]);
    op(&mut out, Op::BranchConditional, &[2490, 2491, 2483]);
    op(&mut out, Op::Label, &[2491]);
    out[3] = 2492;
    out.extend(&s[532..569]);
    out.push(2491); // The old first loop now enters from this body.
    out.extend(&s[570..4151]);
    op(&mut out, Op::Branch, &[2482]);
    op(&mut out, Op::Label, &[2482]);
    op(&mut out, Op::ControlBarrier, &[39, 39, 257]);
    if !queue {
        op(&mut out, Op::IAdd, &[6, 2481, 33, 2478]);
    }
    op(&mut out, Op::Branch, &[2480]);
    op(&mut out, Op::Label, &[2483]);
    out.extend(&s[4151..]);
    out
}
#[test]
fn validate_persistent() {
    for queue in [true, false] {
        assert!(rspirv::dr::load_words(module(6, queue)).is_ok());
    }
}
#[test]
#[ignore = "private RADV and Muse on mini"]
fn run_persistent() -> Result<()> {
    campaign(false)
}
#[test]
#[ignore = "private RADV sprint and Muse on mini"]
fn run_sprint() -> Result<()> {
    campaign(true)
}
fn campaign(sprint: bool) -> Result<()> {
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
    let y = d.scratch(256, H)?;
    let zeros = vec![0u8; 32 * 256];
    let scratch = d.upload(&zeros)?;
    down_probe::prepare(&mut d, "DN0", false)?;
    down_probe::prepare(&mut d, "DN2076", false)?;
    let mut plans = vec![("DN0", 52, false), ("DN2076", 52, false)];
    if sprint {
        down_probe::prepare(&mut d, "DN4036", false)?;
        plans = vec![("DN4036", 52, false)];
    }
    let trials: Vec<(u32, bool, u32)> = if sprint {
        env::var("CASES")
            .unwrap()
            .split(',')
            .map(|arg| {
                let (w, mode) = arg.split_once('-').unwrap();
                (w.parse().unwrap(), true, mode.parse().unwrap())
            })
            .collect()
    } else {
        [6, 12, 24, 52]
            .into_iter()
            .flat_map(|w| [(w, false, 0), (w, true, 0)])
            .collect()
    };
    for (workers, queue, mode) in trials {
        let label = if sprint {
            std::fs::write(env::var("HERBERT_RA_FILE").unwrap(), mode.to_string())?;
            format!("Q{workers}x{mode}")
        } else {
            format!("{}{}", if queue { "queue" } else { "stride" }, workers)
        };
        let key: &'static str = Box::leak(label.into_boxed_str());
        let words = module(workers, queue);
        catalogue::record(key, 4, &[], true, &words)?;
        let shader = Emitted {
            texel: 0,
            name: key.into(),
            words,
            bindings: 4,
            subgroup: 32,
        };
        let range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(20);
        d.kernels
            .insert(key, Pipeline::with_push_constants(&gpu, &shader, &[range])?);
        plans.push((key, workers, queue));
    }
    let call = |d: &Device, cb, key: &str, workers, slot: u64| {
        if key == "DN4036" {
            return d
                .flow
                .tiles
                .down
                .unwrap()
                .tail_first()
                .with_main("DN4036")
                .dispatch(
                    d,
                    cb,
                    &[a.into(), b.into(), b.into(), y.into()],
                    [256, H, FF],
                );
        }
        d.run(
            cb,
            key,
            &[
                a.into(),
                b.into(),
                Range::part(scratch, slot * 256, 4),
                y.into(),
            ],
            (1, workers),
            &[256, H, FF],
        )
    };
    let mut gold = None;
    for &(key, w, q) in &plans {
        d.arena.upload(&gpu, scratch, 0, &zeros)?;
        d.arena.upload(
            &gpu,
            y,
            0,
            &vec![if gold.is_some() { 0xa5 } else { 0x5a }; y.size as usize],
        )?;
        let cb = gpu.begin(true)?;
        call(&d, cb, key, w, 0);
        gpu.barrier_to_host(cb);
        d.finish(cb)?;
        let got = d.arena.download(&gpu, y, 0, y.size as usize)?;
        assert!(gold.get_or_insert_with(|| got.clone()) == &got, "{key}");
        if q {
            let count = d.arena.download(&gpu, scratch, 0, 4)?;
            assert_eq!(u32::from_le_bytes(count.try_into().unwrap()), 52 + w);
        }
        eprintln!("EXACT {key}");
    }
    let count = plans.len();
    for r in 0..env::var("ROUNDS").unwrap().parse::<usize>().unwrap() {
        for j in 0..count {
            let (key, w, _) = plans[(r / 2 + if r % 2 == 0 { j } else { count - 1 - j }) % count];
            d.arena.upload(&gpu, scratch, 0, &zeros)?;
            let cb = gpu.begin(true)?;
            call(&d, cb, key, w, 0);
            let mut t = timing::Timings::begin(&gpu, cb, true)?;
            for i in 1..=16 {
                call(&d, cb, key, w, i);
            }
            t.mark(cb, "probe");
            let start = ns();
            d.finish(cb)?;
            let end = ns();
            eprintln!("PROBE down {key} {r} 52 {FF} 16 {start} {end}");
            t.log(256, None)?;
        }
    }
    gpu.check()
}
