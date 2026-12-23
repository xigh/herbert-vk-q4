//! Tail workgroups keep the parent's 128-column joint64 panel and the
//! original leading dimensions. Each result still has one writer.
use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct Split {
    main: &'static str,
    tail: &'static str,
    panels: u32,
    rows: u32,
    cols: u32,
    first: bool,
    serial: bool,
}
impl Split {
    pub(super) fn serialize(self) -> Self {
        Self {
            serial: true,
            ..self
        }
    }
    pub(super) fn tail_first(self) -> Self {
        Self {
            first: true,
            ..self
        }
    }
    pub(super) fn with_main(self, main: &'static str) -> Self {
        Self { main, ..self }
    }

    pub(super) fn dispatch(
        self,
        d: &Device,
        cb: vk::CommandBuffer,
        args: &[Range],
        params: [u32; 3],
    ) {
        let full = params[1] / 128;
        #[cfg(test)]
        if self.tail == "prefix" {
            d.run(cb, self.tail, args, (1, full / 6 * 6), &params);
            return;
        }
        let edge = if self.panels == 0 { full } else { self.panels };
        let prefix = full - edge;
        let head = || {
            if prefix > 0 {
                d.run_independent(cb, self.main, args, (1, prefix), &params);
            }
        };
        // A nonzero third-batch size encodes an exact continuation,
        // restricted to the Down microbenchmark.
        #[cfg(test)]
        if self.rows == 0 {
            head();
            if self.serial {
                d.gpu.barrier(cb);
            }
            let mut first = 0;
            while first < 3 * edge {
                let count = self.cols.min(3 * edge - first);
                assert!(count <= edge);
                d.run(
                    cb,
                    self.tail,
                    args,
                    (1, count),
                    &[params[0], params[1], params[2], edge, first],
                );
                first += count;
            }
            return;
        }
        let end = || {
            d.run_independent(
                cb,
                self.tail,
                args,
                (256 / self.rows, (edge * 128).div_ceil(self.cols)),
                &[params[0], params[1], params[2], prefix],
            )
        };
        if self.first {
            end()
        } else {
            head()
        }
        if self.serial {
            d.gpu.barrier(cb);
        }
        if self.first {
            head()
        } else {
            end()
        }
        d.gpu.barrier(cb);
    }
}
fn source(order: &str, rows: u32, cols: u32) -> String {
    let base = if order == "dual" {
        tune::shader("2short_sw", false)
    } else {
        issue::sequence(order, false)
    };
    assert!([64, 128, 256].contains(&rows) && [32, 64, 96, 128].contains(&cols));
    // The global B stride is still that of a full 128-column panel.
    // The unused final read wraps to the same sub-tile.
    base.replace("uint m,n,k;", "uint m,n,k,firstPanel;")
        .replace(
            "col=gl_WorkGroupID.y*BN",
            "col=firstPanel*128+gl_WorkGroupID.y*BN",
        )
        .replace(
            "col*(k/8)+t",
            if cols == 128 {
                "col*(k/8)+t"
            } else {
                "(col/128)*(k*16)+(col%128)*8+t"
            },
        )
        .replace(
            "const uint stepB=BN*(BK/8);",
            "const uint stepB=128*(BK/8);",
        )
        .replace("?ax+stepA:t;", "?ax+stepA:row*8+t;")
}

fn compile_sub(
    d: &mut Device,
    key: &'static str,
    op: &str,
    order: &str,
    rows: u32,
    cols: u32,
) -> Result<()> {
    if d.kernels.contains_key(key) {
        return Ok(());
    }
    let mut flags = vec![
        "RM=4", "RN=4", "BK=64", "PAD=8", "BLOCK_W", "HOIST", "STREAM_B", "XA_LATE",
    ];
    flags.push(match rows {
        256 => "SM=4",
        128 => "SM=2",
        64 => "SM=1",
        _ => unreachable!(),
    });
    flags.push(if cols == 128 { "SN=2" } else { "SN=1" });
    if op == "wide" {
        flags.push("WIDE");
    }
    d.generated(key, 4, &flags, || source(order, rows, cols))
}

// Specialize the unrolled expressions to a smaller rectangle of the
// accumulator array. Each retained output still sees all K values.
fn rectangle(order: &str, rows: u32, cols: u32, rm: u32, rn: u32) -> String {
    let base = source(order, rows, cols);
    let mut out = String::new();
    for line in base.lines() {
        let id = |s: &str| {
            s.split_once('[')
                .unwrap()
                .1
                .split_once(']')
                .unwrap()
                .0
                .parse::<u32>()
                .unwrap()
        };
        if line.starts_with("coopMatLoad(lhs[") && id(line) % 4 >= rm {
            continue;
        }
        if line.starts_with("coopMatLoad(rhs[") && id(line) % 4 >= rn {
            continue;
        }
        if line.starts_with("acc[") && (id(line) >= rm || id(line.split_once(']').unwrap().1) >= rn)
        {
            continue;
        }
        if line.trim_start().starts_with("coopMatStore(acc") && cols == 96 {
            out.push_str("if (col+c+j*16>=owned) ");
        }
        out.push_str(line);
        out.push('\n');
    }
    if cols == 96 {
        // A 96-column group comprises three aligned 32-column reads.
        // Shift the last group back into bounds and mask the overlap.
        out = out
            .replace(
                "col=firstPanel*128+gl_WorkGroupID.y*BN;",
                "owned=firstPanel*128+gl_WorkGroupID.y*BN, col=min(owned,n-96u);",
            )
            .replace(
                "w[bx+j*THREADS]",
                "w[bx+j*THREADS+(((col%128)+j*(THREADS/8))>=128?16*k-1024:0)]",
            );
    }
    out
}

fn shape(name: &str) -> (u32, u32, u32, u32) {
    match name {
        "full" => (256, 128, 4, 4),
        "half" => (128, 128, 4, 4),
        "strip" => (256, 64, 4, 4),
        "quart" => (64, 128, 4, 4),
        "box" => (128, 64, 4, 4),
        "one" => (64, 64, 4, 4),
        "cut" => (256, 96, 4, 3),
        "short" => (128, 96, 4, 3),
        "thin" => (256, 64, 4, 2),
        "narrow" => (256, 32, 4, 2),
        "square" => (128, 128, 2, 4),
        "cross" => (128, 128, 4, 2),
        "small" => (128, 64, 2, 4),
        "four" => (128, 64, 4, 2),
        "tiny" => (128, 64, 2, 2),
        "flat" => (64, 128, 2, 4),
        _ => panic!("{name}"),
    }
}

fn compile_rect(
    d: &mut Device,
    key: &'static str,
    op: &str,
    order: &str,
    shape: &str,
) -> Result<()> {
    let (rows, cols, rm, rn) = self::shape(shape);
    if rm == 4 && rn == 4 {
        return compile_sub(d, key, op, order, rows, cols);
    }
    if d.kernels.contains_key(key) {
        return Ok(());
    }
    let spec = [
        format!("RM={rm}"),
        format!("RN={rn}"),
        format!("SM={}", rows / (16 * rm)),
        format!("SN={}", cols / (16 * rn)),
    ];
    let mut flags = vec!["BK=64", "PAD=8", "BLOCK_W", "HOIST", "STREAM_B", "XA_LATE"];
    flags.extend(spec.iter().map(String::as_str));
    if op == "wide" {
        flags.push("WIDE");
    }
    d.generated(key, 4, &flags, || rectangle(order, rows, cols, rm, rn))
}

// Specialize output pitches, where every row has a known width. The
// compact QKVG panel uses four separate row-major destination matrices.
fn fixed(d: &mut Device, key: &'static str, op: &str, order: &str, options: &str) -> Result<()> {
    if d.kernels.contains_key(key) {
        return Ok(());
    }
    let source = || {
        if order == "dual" {
            tune::shader("2short_sw", false)
        } else {
            issue::sequence(order, false)
        }
    };
    let mut flags = vec![
        "RM=4", "RN=4", "SM=4", "SN=2", "BK=64", "PAD=8", "BLOCK_W", "HOIST", "STREAM_B", "XA_LATE",
    ];
    if op == "wide" {
        flags.push("WIDE");
    }
    if backend()? != "glsl" {
        return d.compile(key, "", 4, &flags);
    }
    let mut shader = source();
    if options.contains('r') {
        shader = shader.replace("col=gl_WorkGroupID.y*BN", "col=n-(gl_WorkGroupID.y+1)*BN");
    }
    if options.contains('k') {
        let k = match op {
            "down" => FF,
            "wide" => H,
            "o" => 4096,
            _ => unreachable!(),
        };
        shader = shader.replace("void main(){", &format!("#define k {k}u\nvoid main(){{"));
    }
    if options.contains('p') {
        shader = shader
            .replace("void main(){", " #define n 6656u\nvoid main(){")
            .replace(
                "uint first=col/width*width;",
                "uint first=col & ~(width-1u);",
            );
        if op == "wide" {
            shader = shader.replace("6656u\nvoid main", "8704u\nvoid main");
        }
    }
    if options.contains('w') && op == "wide" {
        let prefix = shader.rsplit_once("#elif defined(WIDE)").unwrap().0;
        shader = format!("{prefix}#elif defined(WIDE)\n");
        for (limit, size) in [(8192, 4096), (8704, 256)] {
            shader.push_str(&format!("if(col<{limit}u){{uint first=col&~({size}u-1u); for(uint i=0;i<RM;i++) for(uint j=0;j<RN;j++) coopMatStore(acc[i][j],y,first*256+(row+r+i*16)*{size}u+(col-first)+c+j*16,{size}u,gl_CooperativeMatrixLayoutRowMajor);return;}}\n"));
        }
        shader.push_str("#endif\n}\n");
    }
    if options.contains('t') {
        let (body, tail) = shader.rsplit_once("#ifdef PAIR").unwrap();
        shader = format!(
            "{body}#ifdef PAIR{}",
            tail.replace(
                "for(uint i=0;i<RM;i++) for(uint j=0;j<RN;j++)",
                "for(uint j=0;j<RN;j++) for(uint i=0;i<RM;i++)"
            )
        );
    }
    d.compile(key, &shader, 4, &flags)
}

fn schedule(
    d: &mut Device,
    key: &'static str,
    op: &str,
    plan: &str,
    main: &'static str,
) -> Result<Split> {
    let reforder = if op == "down" { "seq1_1_2_0_0" } else { "dual" };
    let mut fields = plan.split('_');
    let shape = fields.next().unwrap();
    let panels = fields.next().unwrap().parse().unwrap();
    let flags = fields.next().unwrap_or("");
    let (rows, cols, _, _) = self::shape(if shape == "fix" { "full" } else { shape });
    if cols == 96 && op == "wide" {
        assert!((1..=2).contains(&panels));
    }
    let order = match fields.next() {
        Some("dual") => "dual",
        Some("12") => "seq1_1_2_0_0",
        Some("13") => "seq1_1_3_0_0",
        Some("22") => "seq1_2_2_0_0",
        Some("23") => "seq1_2_3_0_0",
        None => reforder,
        _ => panic!(),
    };
    if shape == "fix" {
        assert_eq!(panels, 0);
        fixed(d, key, op, order, flags)?;
    } else {
        compile_rect(d, key, op, order, shape)?;
    }
    Ok(Split {
        main,
        tail: key,
        panels,
        rows,
        cols,
        first: flags.contains('f'),
        serial: flags.contains('s'),
    })
}
#[cfg(test)]
fn thirds(d: &mut Device, key: &'static str, op: &str) -> Result<Split> {
    assert_eq!(op, "down");
    let mut parts = key.split('_').skip(1);
    let panels: u32 = parts.next().unwrap().parse().unwrap();
    let groups: u32 = parts.next().unwrap().parse().unwrap();
    assert!(groups > 0 && groups <= panels && FF % 384 == 0);
    // Consecutive jobs go to different panels. The dispatch ends before
    // any panel repeats. Store FP32, reload that exact accumulator after
    // the compute fence, then proceed in increasing K order.
    let src=issue::sequence("seq1_1_2_0_0",false)
        .replace("writeonly buffer Output", "buffer Output")
        .replace("uint m,n,k;", "uint m,n,k,span,job;")
        .replace("uint row=gl_WorkGroupID.x*BM, col=gl_WorkGroupID.y*BN;",
            "uint q=job+gl_WorkGroupID.y, part=q/span, row=0, col=n-(span-q%span)*128, beginK=part*6656, endK=beginK+6656;")
        .replace("acc[i][j]=MAT(float,Accumulator)(0.);",
            "if(part==0) acc[i][j]=MAT(float,Accumulator)(0.); else coopMatLoad(acc[i][j],y,(r+i*16)*6656+col+c+j*16,6656,gl_CooperativeMatrixLayoutRowMajor);")
        .replace("uint ax=row*(BK/8)+t;","uint ax=beginK*32+t;")
        .replace("uint bx=col*(k/8)+t;","uint bx=col*(k/8)+beginK*16+t;")
        .replace("outer=0;outer<k;","outer=beginK;outer<endK;")
        .replace("outer+128u<k?", "outer+128u<endK?");
    d.compile(
        key,
        &src,
        4,
        &[
            "RM=4", "RN=4", "SM=4", "SN=2", "BK=64", "PAD=8", "BLOCK_W", "HOIST", "STREAM_B",
            "XA_LATE",
        ],
    )?;
    Ok(Split {
        main: "base",
        tail: key,
        panels,
        rows: 0,
        cols: groups,
        first: false,
        serial: parts.next() == Some("s"),
    })
}

#[cfg(test)]
mod bench {
    use super::*;
    #[test]
    fn coverage() {
        for shape_name in [
            "four", "cross", "square", "thin", "tiny", "cut", "short", "narrow",
        ] {
            let (rows, cols, rm, rn) = shape(shape_name);
            let shader = rectangle("seq1_1_2_0_0", rows, cols, rm, rn);
            assert_eq!(
                shader.matches("=coopMatMulAdd(lhs[").count(),
                (8 * rm * rn) as usize
            );
            let threads = 32 * (rows / (16 * rm)) * (cols / (16 * rn));
            assert_eq!(cols * 8 % threads, 0);
            assert_eq!(rows * 8 % threads, 0);
            for (width, edge) in [(H, 4u32), (panel::QKVG, 2)] {
                let start = width - 128 * edge;
                let mut writes = vec![0; width as usize];
                for owned in (start..width).step_by(cols as usize) {
                    let col = owned.min(width - cols);
                    for j in 0..cols * 8 {
                        let relative = (col % 128) * 8 + j;
                        let actual = col / 128 * (FF * 16)
                            + relative
                            + if relative >= 1024 { FF * 16 - 1024 } else { 0 };
                        let expected = (col + j / 8) / 128 * (FF * 16) + (col * 8 + j) % 1024;
                        assert_eq!(actual, expected);
                    }
                    for j in owned..col + cols {
                        writes[j as usize] += 1;
                    }
                }
                assert!(writes[..start as usize].iter().all(|&x| x == 0));
                assert!(writes[start as usize..].iter().all(|&x| x == 1));
            }
        }
    }
    use std::{
        env,
        time::{SystemTime, UNIX_EPOCH},
    };
    fn ns() -> u128 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    }
    fn setup(d: &mut Device, key: &'static str, op: &str) -> Result<Split> {
        let reforder = if op == "down" { "seq1_1_2_0_0" } else { "dual" };
        if key == "base" || key == "prefix" {
            if op == "down" {
                issue::compile(d, key, reforder, false)?
            } else {
                tune::compile(d, key, "2short_sw", op)?
            }
            return Ok(Split {
                main: key,
                tail: key,
                panels: 0,
                rows: 256,
                cols: 128,
                first: false,
                serial: false,
            });
        }
        if key.starts_with("third_") {
            return thirds(d, key, op);
        }
        let (plan, main) = key.split_once('Z').unwrap_or((key, "base"));
        assert!(!main.contains('r') && d.kernels.contains_key(main));
        schedule(d, key, op, plan, main)
    }

    #[test]
    #[ignore = "mini with Muse checkpoint"]
    fn measure() -> Result<()> {
        let cp = Checkpoint::open(std::path::Path::new(&env::var("MUSE_MODEL").unwrap()))?;
        let gpu = Gpu::open(None, Some(32))?;
        let rounds = env::var("ROUNDS").unwrap().parse::<usize>().unwrap();
        let plans = env::var("PLANS").unwrap();
        let keys = plans
            .split(',')
            .map(|s| Box::leak(s.to_owned().into_boxed_str()) as &'static str)
            .collect::<Vec<_>>();
        assert_eq!(keys[0], "base");
        let layer = env::var("LAYER").unwrap_or("0".into());
        for (op, width, k) in [("down", H, FF), ("wide", panel::QKVG, H), ("o", H, 4096)] {
            if !env::var("OPS").unwrap().split(',').any(|name| name == op) {
                continue;
            }
            let mut d = Device::with_storage(&gpu, false, false, Storage::Fp16)?;
            let tensor = |key: &str| {
                cp.tensor(&format!("{TEXT}.layers.{layer}.{key}_proj.weight"))
                    .0
            };
            let raw = match op {
                "wide" => ["q", "gate", "k", "v"]
                    .into_iter()
                    .flat_map(|key| {
                        panel::arrange(
                            tensor(&format!("self_attn.{key}")),
                            None,
                            H as usize,
                            64,
                            64,
                        )
                    })
                    .collect(),
                _ => panel::arrange(
                    tensor(if op == "down" {
                        "mlp.down"
                    } else {
                        "self_attn.o"
                    }),
                    None,
                    k as usize,
                    64,
                    64,
                ),
            };
            let fp = d.load_words(&raw)?;
            let b = d.upload(&fp)?;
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
            let y = d.scratch(256, width)?;
            let args = [a.into(), b.into(), b.into(), y.into()];
            let grid = (1, width / 128);
            let mut reference = vec![];
            let mut splits = HashMap::new();
            for &key in &keys {
                eprintln!("COMPILE {op} {key}");
                let split = setup(&mut d, key, op)?;
                assert!(split.panels <= grid.1);
                splits.insert(key, split);
                if !reference.is_empty() {
                    let sentinel = reference.iter().map(|&v: &u8| !v).collect::<Vec<_>>();
                    d.arena.upload(&gpu, y, 0, &sentinel)?;
                }
                let cb = gpu.begin(true)?;
                splits[key].dispatch(&d, cb, &args, [256, width, k]);
                gpu.barrier_to_host(cb);
                d.finish(cb)?;
                let got = d.arena.download(&gpu, y, 0, y.size as usize)?;
                if reference.is_empty() {
                    assert!(got.iter().any(|&v| v != 0));
                    reference = got;
                } else if key == "prefix" {
                    let prefix = (grid.1 / 6 * 6 * 128) as usize;
                    for (i, (&value, &original)) in got.iter().zip(&reference).enumerate() {
                        let col = if op == "wide" {
                            i / (256 * 4)
                        } else {
                            (i / 4) % (width as usize)
                        };
                        assert_eq!(value, if col < prefix { original } else { !original });
                    }
                    eprintln!("PREFIX {op} {prefix}");
                } else {
                    assert!(got == reference, "{op} {key} mismatch");
                }
                eprintln!("CHECK {op} {key} {}", reference.len());
            }
            let reps = match op {
                "down" => 26,
                "wide" => 56,
                _ => 116,
            };
            for r in 0..rounds {
                for j in 0..keys.len() {
                    let index = if r % 2 == 0 { j } else { keys.len() - 1 - j };
                    let key = keys[(index + (r / 2)) % keys.len()];
                    let count = if key == "prefix" {
                        grid.1 / 6 * 6
                    } else {
                        grid.1
                    };
                    for timed in [false, true] {
                        let cb = gpu.begin(true)?;
                        let mut t = timing::Timings::begin(&gpu, cb, timed)?;
                        for _ in 0..if timed { reps } else { reps / 2 } {
                            splits[key].dispatch(&d, cb, &args, [256, width, k]);
                        }
                        t.mark(cb, "probe");
                        let start = ns();
                        d.finish(cb)?;
                        let end = ns();
                        if timed {
                            eprintln!("PROBE {op} {key} {r} {count} {k} {reps} {start} {end}");
                            t.log(256, None)?;
                        }
                    }
                }
            }
        }
        gpu.check()
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Plans {
    pub down: Option<Split>,
    pub wide: Option<Split>,
    pub out: Option<Split>,
}

pub(super) fn plans(d: &mut Device, suffix: &str) -> Result<Plans> {
    let mut p = Plans::default();
    if !matches!(suffix, "tail" | "qo" | "tiles" | "cut" | "tiles23") {
        return Err(HerbertError::Config(format!(
            "unsupported tile preset {suffix}"
        )));
    }
    if suffix == "tail" || suffix == "tiles" {
        p.down = Some(schedule(
            d,
            "tip_down",
            "down",
            "four_4_s_22",
            "rows_down12",
        )?);
    } else if suffix == "tiles23" {
        p.down = Some(schedule(
            d,
            "tip_down23",
            "down",
            "four_4_s_23",
            "rows_down12",
        )?);
    } else if suffix == "cut" {
        p.down = Some(schedule(d, "cut_down", "down", "cut_4__22", "rows_down12")?);
    }
    if suffix != "tail" {
        fixed(d, "tip_q_main", "wide", "seq1_1_2_0_0", "")?;
        p.wide = Some(schedule(
            d,
            "tip_q_tail",
            "wide",
            "cross_2__12",
            "tip_q_main",
        )?);
        fixed(d, "tip_o_main", "o", "seq1_1_2_0_0", "")?;
        p.out = Some(schedule(d, "tip_o_tail", "o", "cut_4__22", "tip_o_main")?);
    }
    Ok(p)
}
