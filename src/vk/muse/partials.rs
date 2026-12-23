//! Diagnostic only. RDNA3 mapping is checked against every projected row.
//! Each lane contributes four squares from one cooperative matrix row.
use super::*;

struct Patch {
    bound: u32,
    defs: Vec<u32>,
    code: Vec<u32>,
}
impl Patch {
    fn new(src: &[u32]) -> Self {
        Self {
            bound: src[3],
            defs: vec![],
            code: vec![],
        }
    }
    fn constant(&mut self, ty: u32, value: u32) -> u32 {
        let id = self.bound;
        self.bound += 1;
        self.defs.extend([0x4002b, ty, id, value]);
        id
    }
    fn value(&mut self, op: u32, ty: u32, operands: &[u32]) -> u32 {
        let id = self.bound;
        self.bound += 1;
        self.code
            .extend([((operands.len() as u32 + 3) << 16) | op, ty, id]);
        self.code.extend(operands);
        id
    }
    fn insert(self, mut src: Vec<u32>, at: usize, func: usize) -> Vec<u32> {
        assert_eq!(src[func] & 0xffff, 54);
        src[3] = self.bound;
        src.splice(at..at, self.code);
        src.splice(func..func, self.defs);
        src
    }
}
fn producer() -> Vec<u32> {
    let w = crate::spv::muse::emit(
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
    assert_eq!(&w[4058..4064], &[0x60041, 77, 2304, 72, 2425, 2426]);
    assert_eq!(&w[4136..4138], &[0x200f8, 2297]);
    let mut p = Patch::new(&w);
    let stride = p.constant(6, H / 4);
    let base = p.constant(6, H * 256);
    let within = p.value(137, 6, &[20, 215]); // local invocation % 32
    let parity = p.value(134, 6, &[within, 67]);
    let lane = p.value(137, 6, &[within, 67]);
    let row = p.value(128, 6, &[29, 42]);
    let i = p.value(132, 6, &[2425, 67]);
    let row = p.value(128, 6, &[row, i]);
    let row = p.value(128, 6, &[row, parity]);
    let col = p.value(128, 6, &[35, 46]);
    let col = p.value(134, 6, &[col, 54]);
    let col = p.value(128, 6, &[col, lane]);
    let mut sums = [75u32; 8];
    for j in [25, 31, 39, 66] {
        let ptr = p.value(65, 77, &[72, 2425, j]);
        let mat = p.value(61, 68, &[ptr]);
        for (z, sum) in sums.iter_mut().enumerate() {
            let v = p.value(81, 65, &[mat, z as u32]);
            let sq = p.value(133, 65, &[v, v]);
            *sum = p.value(129, 65, &[*sum, sq]);
        }
    }
    for (z, sum) in sums.into_iter().enumerate() {
        let delta = p.constant(6, 2 * z as u32);
        let y = p.value(128, 6, &[row, delta]);
        let y = p.value(132, 6, &[y, stride]);
        let y = p.value(128, 6, &[y, col]);
        let at = p.value(128, 6, &[base, y]);
        let ptr = p.value(65, 2326, &[2309, 120, at]);
        p.code.extend([0x3003e, ptr, sum]);
    }
    p.insert(w, 4138, 486)
}
fn consumer() -> Vec<u32> {
    let mut w = crate::spv::muse::emit("extra_skip", 5, &["PRELOAD"], true, "herbert").unwrap();
    assert_eq!(&w[602..608], &[0x6015e, 6, 274, 22, 0, 342]);
    let mut p = Patch::new(&w);
    let stride = p.constant(8, H / 4);
    let base = p.constant(8, H * 256);
    let row = p.value(132, 8, &[87, stride]);
    let row = p.value(128, 8, &[row, base]);
    let t = p.value(128, 8, &[row, 75]);
    let cut = p.constant(8, 128);
    let active = p.value(176, 28, &[75, cut]);
    let mut s = 57;
    for j in 0..7 {
        let off = p.constant(8, 256 * j);
        let mut at = p.value(128, 8, &[t, off]);
        if j == 6 {
            at = p.value(169, 8, &[active, at, t]);
        }
        let ptr = p.value(65, 116, &[108, 110, at]);
        let mut v = p.value(61, 6, &[ptr]);
        if j == 6 {
            v = p.value(169, 6, &[active, v, 57]);
        }
        s = p.value(129, 6, &[s, v]);
    }
    w[607] = s;
    p.insert(w, 602, 447)
}
fn install(d: &mut Device, key: &'static str, words: Vec<u32>, bindings: u32) -> Result<()> {
    catalogue::record(key, bindings, &[], true, &words)?;
    let module = Emitted {
        texel: 0,
        name: key.into(),
        words,
        bindings,
        subgroup: 32,
    };
    let range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .size(20);
    eprintln!("MODULE_BEGIN {key}");
    d.kernels.insert(
        key,
        Pipeline::with_push_constants(d.gpu, &module, &[range])?,
    );
    Ok(())
}
#[test]
fn validate_patch() {
    for words in [producer(), consumer()] {
        assert_eq!(rspirv::dr::load_words(words).unwrap().entry_points.len(), 1);
    }
}
#[test]
#[ignore = "private RADV and Muse on mini"]
fn probe() -> Result<()> {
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
    let post = d.weight(
        &cp,
        &format!("{TEXT}.layers.50.post_feedforward_layernorm.weight"),
    )?;
    let pre = d.weight(&cp, &format!("{TEXT}.layers.51.input_layernorm.weight"))?;
    let init = (0..256 * H)
        .flat_map(|p| data(p + 781).to_le_bytes())
        .collect::<Vec<_>>();
    let state = d.upload(&init)?;
    let y = d.scratch(256, H + H / 4)?;
    let packed = d.scratch(128, H)?;

    down_probe::prepare(&mut d, "DN2076", false)?;
    down_probe::prepare(&mut d, "DN0", false)?;
    install(&mut d, "square", producer(), 4)?;
    install(&mut d, "sum", consumer(), 5)?;
    install(
        &mut d,
        "ordinary",
        crate::spv::muse::emit("extra_skip", 5, &["PRELOAD"], true, "herbert").unwrap(),
        5,
    )?;
    let args = [a.into(), b.into(), b.into(), y.into()];
    let tail = [
        y.into(),
        post.into(),
        pre.into(),
        state.into(),
        packed.into(),
    ];
    let plans = [
        ("base", "DN2076", "ordinary"),
        ("plain", "DN0", "ordinary"),
        ("partial", "square", "sum"),
        ("write", "square", "ordinary"),
    ];
    let call = |d: &Device, cb, k: &str, n: &str, part: &str| {
        if part != "rms" {
            d.run(cb, k, &args, (1, 52), &[256, H, FF]);
        }
        if part != "grid" {
            d.run(cb, n, &tail, (256, 1), &[]);
        }
    };
    let mut gold = None;
    for (name, k, n) in plans {
        d.arena.upload(&gpu, state, 0, &init)?;
        d.arena.upload(&gpu, y, 0, &vec![0xff; y.size as usize])?;
        let cb = gpu.begin(true)?;
        call(&d, cb, k, n, "both");
        gpu.barrier_to_host(cb);
        d.finish(cb)?;
        let proj = d.arena.download(&gpu, y, 0, init.len())?;
        let x = d.arena.download(&gpu, state, 0, init.len())?;
        let fp = d.arena.download(&gpu, packed, 0, init.len() / 2)?;
        let (p0, x0, f0) = gold.get_or_insert_with(|| (proj.clone(), x.clone(), fp.clone()));
        assert!(p0 == &proj);
        if k == "square" {
            let aux = d
                .arena
                .download(&gpu, y, init.len() as u64, init.len() / 4)?;
            let sum = |row: &[u8]| {
                row.chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64)
                    .sum::<f64>()
            };
            let mut max = 0f64;
            for (p, s) in proj
                .chunks_exact(4 * H as usize)
                .zip(aux.chunks_exact(H as usize))
            {
                let expect = p
                    .chunks_exact(4)
                    .map(|c| (f32::from_le_bytes(c.try_into().unwrap()) as f64).powi(2))
                    .sum::<f64>();
                let rel = (sum(s) / expect - 1.).abs();
                assert!(rel.is_finite());
                max = max.max(rel);
            }
            eprintln!("SQUARES {name} {max}");
            assert!(max < 0.000001);
        }
        let count = |a: &[u8], b: &[u8], step| {
            a.chunks_exact(step)
                .zip(b.chunks_exact(step))
                .filter(|(u, v)| u != v)
                .count()
        };
        eprintln!("PARITY {name} {} {}", count(&x, x0, 4), count(&fp, f0, 2));
    }
    for part in env::var("PARTS").unwrap().split(',') {
        let reps = if part == "rms" { 192 } else { 16 };
        for r in 0..env::var("ROUNDS").unwrap().parse::<usize>().unwrap() {
            for j in 0..plans.len() {
                let (name, k, n) =
                    plans[(r / 2 + if r % 2 == 0 { j } else { plans.len() - 1 - j }) % plans.len()];
                d.arena.upload(&gpu, state, 0, &init)?;
                let cb = gpu.begin(true)?;
                call(&d, cb, k, n, "both");
                let mut t = timing::Timings::begin(&gpu, cb, true)?;
                for _ in 0..reps {
                    call(&d, cb, k, n, part);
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
