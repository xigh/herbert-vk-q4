//! Experiments within the main MLP grids. The useful output and the
//! global layout of both operands are identical across variants.
use super::*;

#[cfg(test)]
pub(super) fn shader(key: &str, pair: bool) -> (String, Vec<&'static str>) {
    build(key, pair, true)
}
fn build(key: &str, pair: bool, reference: bool) -> (String, Vec<&'static str>) {
    let (geometry, scheduling) = key.split_once('Z').unwrap_or((key, ""));
    let (form, extra) = geometry.split_once('_').unwrap_or((geometry, ""));
    let mut flags = vec!["BK=64", "BLOCK_W", "HOIST", "STREAM_B", "XA_LATE"];
    if pair {
        flags.extend(["PAIR", "JOIN"]);
    }
    let (rm, rn) = match form {
        "m" => (2, 4),
        "n" => (4, 2),
        "base" | "b" => (4, 4),
        _ => panic!("{key}"),
    };
    flags.extend(if rm == 2 {
        ["RM=2", "SM=8"]
    } else {
        ["RM=4", "SM=4"]
    });
    flags.extend(if rn == 2 {
        ["RN=2", "SN=4"]
    } else {
        ["RN=4", "SN=2"]
    });
    flags.push(if extra.contains('u') {
        "PAD=0"
    } else if extra.contains('a') {
        "PAD=16"
    } else {
        "PAD=8"
    });
    flags.push(if extra.contains('v') {
        "BPAD=0"
    } else if extra.contains('d') {
        "BPAD=16"
    } else if extra.contains('e') {
        "BPAD=24"
    } else {
        "BPAD=8"
    });
    if !reference {
        return (String::new(), flags);
    }
    let plan = if extra.contains('c') {
        "seq0_2_2_0_0"
    } else if extra.contains('h') {
        "seq1_2_2_0_0"
    } else if extra.contains('t') || (pair && !extra.contains('s')) {
        "seq1_1_3_0_0"
    } else {
        "seq1_1_2_0_0"
    };
    let mut src = issue::sequence(plan, pair);
    if !scheduling.is_empty() {
        assert_eq!((rm, rn), (4, 4));
        src = if let Some(args) = scheduling.strip_prefix('g') {
            let (args, addressing) = args.split_once('Y').unwrap_or((args, ""));
            let (pitch, mode) = args.split_once('X').unwrap_or((args, ""));
            if !addressing.is_empty() {
                src = address(&src, addressing);
            }
            if !mode.is_empty() {
                src = transfers(&src, mode);
            }
            stripes(&src, pitch)
        } else if let Some(args) = scheduling.strip_prefix('p') {
            ping(&src, args)
        } else if let Some(args) = scheduling.strip_prefix('w') {
            *flags.iter_mut().find(|f| **f == "SN=2").unwrap() = "SN=4";
            twin(&src, args, pair)
        } else {
            pipeline(&src, scheduling)
        };
    }
    if extra.contains('r') {
        src = src.replace(
            "gl_SubgroupID/SN*(16*RM), c=gl_SubgroupID%SN*(16*RN)",
            "gl_SubgroupID%SM*(16*RM), c=gl_SubgroupID/SM*(16*RN)",
        );
    }
    if rm == 2 || rn == 2 {
        let mut out = String::new();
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
        for line in src.lines() {
            if line.starts_with("coopMatLoad(lhs[") && id(line) % 4 >= rm {
                continue;
            }
            if line.starts_with("coopMatLoad(rhs[") && id(line) % 4 >= rn {
                continue;
            }
            if line.starts_with("acc[")
                && (id(line) >= rm || id(line.split_once(']').unwrap().1) >= rn)
            {
                continue;
            }
            out.push_str(line);
            out.push('\n');
        }
        src = out;
        if rn == 2 && pair {
            src = src
                .replace("c/2+16u", "c/2+64u")
                .replace("j<2;j++", "j<1;j++")
                .replace("acc[i][j+2]", "acc[i][j+1]");
        }
    }
    (src, flags)
}

// The start of each K pair is aligned to 4096 vectors in A, 2048 in B.
// Thus advancing by one half is also a bit set (or toggle). Make that
// address an SSA value independent of each vector's immediate offset.
fn address(src: &str, key: &str) -> String {
    let first = "ax+=stepA; bx+=stepB;";
    let second = "ax=outer+128u<k?ax+stepA:t; bx=outer+128u<k?bx+stepB:col*(k/8)+t;";
    assert!(src.contains(first) && src.contains(second));
    let mut out = src.replace(
        first,
        match key {
            "1" | "4" => "ax^=stepA; bx^=stepB;",
            "2" | "5" => "ax|=stepA; bx|=stepB;",
            "3" | "6" => {
                "ax=(ax&2047u)|((outer+64u)*32u); bx=(bx&1023u)|(col*(k/8)+(outer+64u)*16u);"
            }
            "7" => "ax^=stepA; bx+=stepB;",
            "8" => "ax+=stepA; bx^=stepB;",
            "9" => "ax|=stepA; bx+=stepB;",
            "10" => "ax+=stepA; bx|=stepB;",
            _ => panic!("{key}"),
        },
    );
    if matches!(key, "4" | "5" | "6") {
        out=out.replace(second,"uint next=outer+128u<k?outer+128u:0u;ax=(ax&2047u)|(next*32u);bx=(bx&1023u)|(col*(k/8)+next*16u);");
    }
    out
}

// Redistribute the same contiguous 16-byte vectors across waves. At a
// spacing of 32 lanes, A's last load is at byte offset 3584, not 28672.
fn stripes(src: &str, key: &str) -> String {
    let (a, b) = key.split_once('_').unwrap();
    let mut out = src.to_owned();
    for (n, idx, tile, base, pad) in [(a, "ax", "ai", 8, "PAD"), (b, "bx", "bi", 4, "BPAD")] {
        let n: u32 = n.parse().unwrap();
        assert!([8, 16, 32, 64, 128, 256].contains(&n));
        if n == 256 {
            continue;
        }
        let lane = format!("(t/{n}u*{}u+t%{n}u)", n * base);
        let start = if tile == "ai" {
            "row*(BK/8)+"
        } else {
            "col*(k/8)+"
        };
        let stride = if tile == "ai" { "STRIDE" } else { "BSTRIDE" };
        out = out
            .replace(&format!("{start}t;"), &format!("{start}{lane};"))
            .replace(&format!("{idx}+j*THREADS"), &format!("{idx}+j*{n}u"))
            .replace(
                &format!("uint {tile}=t+(t/(BK/8))*({pad}/8);"),
                &format!("uint {tile}={lane}+({lane}/(BK/8))*({pad}/8);"),
            )
            .replace(
                &format!("{tile}+j*(THREADS/(BK/8))*{stride}"),
                &format!("{tile}+j*{}u*{stride}", n / 8),
            );
        if tile == "ai" {
            out = out.replace("?ax+stepA:t;", &format!("?ax+stepA:{lane};"));
        }
    }
    out
}

// Explicit stores pin the requested ordering in the source while ACO
// still schedules the loads and can pack them into VMEM clauses.
fn transfers(src: &str, key: &str) -> String {
    use std::fmt::Write;
    let [order, early, reverse] = key
        .split('_')
        .map(|s| s.parse::<usize>().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let begin = "#ifdef HOIST\n        uint ai=";
    let end = "MAT(float16_t,A) lhs[16];";
    let original = src.split_once(begin).unwrap().1.split_once(end).unwrap().0;
    let mut body = String::from(
        "        uint ai=t+(t/(BK/8))*(PAD/8);\n        uint bi=t+(t/(BK/8))*(BPAD/8);\n",
    );
    let mut after = String::new();
    for i in 0..12 {
        let p = match order {
            0 => i,
            1 => (i + 4) % 12,
            2 if i % 3 == 0 => i / 3,
            2 => 4 + i / 3 * 2 + i % 3 - 1,
            3 if i % 3 == 2 => i / 3,
            3 => 4 + i / 3 * 2 + i % 3,
            4 => (i + 8) % 12,
            _ => panic!(),
        };
        let (tile, idx, reg, buf, base, pad, j) = if p < 4 {
            ("b", "bi", "ww", "w", "bx", "BSTRIDE", p)
        } else {
            ("a", "ai", "xx", "x", "ax", "STRIDE", p - 4)
        };
        let j = if (reverse & 1 != 0 && p < 4) || (reverse & 2 != 0 && p >= 4) {
            if p < 4 {
                3 - j
            } else {
                7 - j
            }
        } else {
            j
        };
        writeln!(
            body,
            "{{const uint j={j}u; {tile}[{idx}+j*(THREADS/(BK/8))*{pad}]={reg}[j];}}"
        )
        .unwrap();
        let load = if i < early { &mut body } else { &mut after };
        writeln!(
            load,
            "{{const uint j={j}u; {reg}[j]={buf}[{base}+j*THREADS];}}"
        )
        .unwrap();
    }
    let old=format!("{begin}{original}{end}\nMAT(float16_t,B) rhs[16];\nfor(uint j=0;j<AX;j++) xx[j]=x[ax+j*THREADS];");
    assert_eq!(src.matches(&old).count(), 2);
    src.replace(
        &old,
        &format!("{body}barrier();\n{after}{end}\nMAT(float16_t,B) rhs[16];"),
    )
}

// A depth step produces 16 independent updates. Retire the last row
// one fragment at a time and let the next four B loads occupy those slots.
fn pipeline(src: &str, key: &str) -> String {
    let [da, db, gap, skew, last] = key
        .split('_')
        .map(|s| s.parse::<usize>().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let start = "MAT(float16_t,A) lhs[16];\n";
    let old = src
        .split_once(start)
        .unwrap()
        .1
        .split_once("barrier();\n")
        .unwrap()
        .0;
    let mut ops = Vec::new();
    let mut reads = vec![vec![]; 65];
    let mut next = String::new();
    for line in old.lines() {
        if line.starts_with("coopMatLoad(") {
            let a = line.starts_with("coopMatLoad(lhs");
            let v: usize = line
                .split_once('[')
                .unwrap()
                .1
                .split_once(']')
                .unwrap()
                .0
                .parse()
                .unwrap();
            let z = v / 4;
            let i = v % 4;
            let first = 16 * z + if a { 4 * i } else { i };
            let ahead = if a {
                if i == 0 {
                    skew
                } else {
                    da
                }
            } else {
                db + gap * (3 - i)
            };
            let slot = first.saturating_sub(ahead);
            reads[slot].push(line);
        } else if line.starts_with("acc[") {
            ops.push(line);
        } else {
            next.push_str(line);
            next.push('\n');
        }
    }
    assert_eq!(ops.len(), 64);
    for i in 0..=64 {
        for line in &reads[i] {
            next.push_str(line);
            next.push('\n');
        }
        if i == 64 - last {
            assert!(reads[i + 1..].iter().all(Vec::is_empty));
            next.push_str("barrier();\n");
        }
        if let Some(line) = ops.get(i) {
            next.push_str(line);
            next.push('\n');
        }
    }
    src.replace(&format!("{old}barrier();\n"), &next)
}

// Alternate two independent 32-deep LDS tiles. A workgroup barrier both
// publishes the next tile and releases the current tile for reuse.
// All global reads, including the final speculative one, stay in bounds.
fn ping(src: &str, key: &str) -> String {
    use std::fmt::Write;
    let [da, db, at, step] = key
        .split('_')
        .map(|s| s.parse::<usize>().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let (begin, _) = src.split_once("    const uint AX=").unwrap();
    let end = src.rsplit_once("#endif\n#ifdef PAIR\n").unwrap().1;
    let mut out = begin.replace("a[BM*STRIDE],b[BN*BSTRIDE]", "a[2*BM*5],b[2*BN*5]");
    out.push_str(
        "
    uint g=t/4*8+t%4, l=t+t/4;
    uint ax=g,bx=col*(k/8)+g;
    for(uint j=0;j<4;j++) a[l+320*j]=x[ax+512*j];
    for(uint j=0;j<2;j++) b[l+320*j]=w[bx+512*j];
    uvec4 xx[4],ww[2];
    for(uint j=0;j<4;j++) xx[j]=x[ax+4+512*j];
    for(uint j=0;j<2;j++) ww[j]=w[bx+4+512*j];
    barrier();
    for(uint outer=0;outer<k;outer+=64u){
    ax=outer+64u<k?ax+2048:g;
    bx=outer+64u<k?bx+1024:col*(k/8)+g;
",
    );
    let template = src
        .split_once("MAT(float16_t,A) lhs[16];")
        .unwrap()
        .1
        .split_once("barrier();")
        .unwrap()
        .0;
    for phase in 0..2 {
        out.push_str("{\nMAT(float16_t,A) lhs[16];\nMAT(float16_t,B) rhs[16];\n");
        let mut lines = vec![vec![]; 33];
        for i in 0..6 {
            let (arr, buf, base, idx, reg, span) = if i < 2 {
                ("b", "w", "bx", i, "ww", 640)
            } else {
                ("a", "x", "ax", i - 2, "xx", 1280)
            };
            let pos = (at + i * step).min(32);
            lines[pos].push(format!(
                "{arr}[l+{}]={reg}[{idx}]; {reg}[{idx}]={buf}[{base}+{}];",
                (1 - phase) * span + 320 * idx,
                phase * 4 + idx * 512
            ));
        }
        let mut count = 0;
        for l in template.lines() {
            if l.starts_with("coopMatLoad(") {
                let a = l.contains("(lhs");
                let v: usize = l
                    .split_once('[')
                    .unwrap()
                    .1
                    .split_once(']')
                    .unwrap()
                    .0
                    .parse()
                    .unwrap();
                if v >= 8 {
                    continue;
                }
                let slot = (16 * (v / 4) + if a { 4 * (v % 4) } else { v % 4 })
                    .saturating_sub(if a { da } else { db });
                let offset = if a { 1280 * phase } else { 640 * phase };
                lines[slot].push(
                    l.replace("BSTRIDE", "STRIDE")
                        .replace("STRIDE", "5")
                        .replace(")*5+", &format!(")*5+{offset}u+")),
                );
            } else if l.starts_with("acc[") && count < 32 {
                lines[count].push(l.to_owned());
                count += 1;
            }
        }
        assert_eq!(count, 32);
        for l in lines.into_iter().flatten() {
            writeln!(out, "{l}").unwrap();
        }
        out.push_str("barrier();\n}\n");
    }
    out.push_str("}\n#endif\n#ifdef PAIR\n");
    out.push_str(end);
    out
}
// One group covers two consecutive joint64 panels. A is loaded once
// for both, and B has the same panel stride as in the 128-column path.
fn twin(src: &str, key: &str, pair: bool) -> String {
    use std::fmt::Write;
    let [da, db, at, order, stages] = key
        .split('_')
        .map(|s| s.parse::<usize>().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    assert!([1, 2].contains(&stages));
    let (begin, _) = src.split_once("    const uint AX=").unwrap();
    let end = src.rsplit_once("#endif\n#ifdef PAIR\n").unwrap().1;
    let mut out = begin.replace("a[BM*STRIDE],b[BN*BSTRIDE]", "a[BM*5],b[BN*5]");
    out.push_str(
        "
    uint g=t/4*8+t%4, l=t+t/4;
    uint ax=g,bx=col*(k/8)+g;
    uvec4 xx[2],ww[2];
    xx[0]=x[ax]; xx[1]=x[ax+1024];
    ww[0]=w[bx]; ww[1]=w[bx+16*k];
    for(uint outer=0;outer<k;outer+=64u){
",
    );
    let template = src
        .split_once("MAT(float16_t,A) lhs[16];")
        .unwrap()
        .1
        .split_once("barrier();")
        .unwrap()
        .0;
    for phase in 0..2 {
        out.push_str("{\nMAT(float16_t,A) lhs[16];\nMAT(float16_t,B) rhs[16];\n");
        if phase == 0 {
            out.push_str("uint na=ax+4,nb=bx+4;\n");
        } else {
            out.push_str(
                "ax=outer+64u<k?ax+2048:g;bx=outer+64u<k?bx+1024:col*(k/8)+g;uint na=ax,nb=bx;\n",
            );
        }
        let mut lines = vec![vec![]; 33];
        for i in 0..4 {
            let j = if order == 0 {
                i
            } else if order == 1 {
                (i + 2) % 4
            } else {
                (i % 2) * 2 + i / 2
            };
            let (arr, buf, base, idx, reg, span) = if j < 2 {
                ("b", "w", "nb", j, "ww", "16*k")
            } else {
                ("a", "x", "na", j - 2, "xx", "1024")
            };
            writeln!(out, "{arr}[l+{}]={reg}[{idx}];", 640 * idx).unwrap();
            let load = format!("{reg}[{idx}]={buf}[{base}+{idx}*{span}];");
            if i < 2 * stages {
                writeln!(out, "{load}").unwrap();
            } else {
                lines[at].push(load);
            }
        }
        out.push_str("barrier();\n");
        let mut count = 0;
        for l in template.lines() {
            if l.starts_with("coopMatLoad(") {
                let a = l.contains("(lhs");
                let v: usize = l
                    .split_once('[')
                    .unwrap()
                    .1
                    .split_once(']')
                    .unwrap()
                    .0
                    .parse()
                    .unwrap();
                if v >= 8 {
                    continue;
                }
                let slot = (16 * (v / 4) + if a { 4 * (v % 4) } else { v % 4 })
                    .saturating_sub(if a { da } else { db });
                lines[slot].push(
                    l.replace("BSTRIDE", "STRIDE")
                        .replace("STRIDE", "5")
                        .replace("c/2+", "c/128*128+c%128/2+"),
                );
            } else if l.starts_with("acc[") && count < 32 {
                lines[count].push(l.to_owned());
                count += 1;
            }
        }
        assert_eq!(count, 32);
        for l in lines.into_iter().flatten() {
            writeln!(out, "{l}").unwrap();
        }
        out.push_str("barrier();\n}\n");
    }
    out.push_str("}\n#endif\n#ifdef PAIR\n");
    if pair {
        out.push_str(
            &end.replace("gl_WorkGroupID.y*256", "(gl_WorkGroupID.y*2+c/128)*256")
                .replace("+c/16+j*2", "+c%128/16+j*2"),
        );
    } else {
        out.push_str(end);
    }
    out
}
fn compile(d: &mut Device, key: &'static str, plan: &str, pair: bool) -> Result<()> {
    let (src, flags) = build(plan, pair, backend()? == "glsl");
    d.compile(key, &src, 4, &flags)
}

// Each pair has different shader cache keys. Only the main Down
// pipeline changes. Its last 512 columns always use the +cut shader.
pub(super) fn select(d: &mut Device, suffix: &str) -> Result<()> {
    let (a, b) = match suffix {
        "gate" => (1, 0),
        "down10" => (0, 1),
        "body10" => (1, 1),
        "down" => (0, 4),
        "body" => (1, 4),
        "body2" => (2, 2),
        "body3" => (3, 3),
        _ => {
            return Err(HerbertError::Config(format!(
                "unsupported MLP body {suffix}"
            )))
        }
    };
    let (mut pair, mut down) = d.flow.mlp.unwrap();
    if a != 0 {
        let (key, plan) = [
            ("body_gate1", "bZg32_16X1_0_0Y1"),
            ("body_gate2", "bZg32_64X4_8_0Y1"),
            ("body_gate3", "bZg32_16X1_0_0Y3"),
        ][a - 1];
        compile(d, key, plan, true)?;
        pair = key;
    }
    if b != 0 {
        let (key, plan) = [
            ("body_down1", "bZg32_32Y10"),
            ("body_down2", "bZg32_32Y3"),
            ("body_down3", "bZg32_16X1_0_0Y1"),
            ("body_down4", "bZg32_32X1_0_0Y2"),
        ][b - 1];
        compile(d, key, plan, false)?;
        down = key;
        d.flow.tiles.down = Some(d.flow.tiles.down.unwrap().with_main(down));
    }
    d.flow.mlp = Some((pair, down));
    Ok(())
}
#[cfg(test)]
mod bench {
    use super::*;
    use std::{
        env,
        time::{SystemTime, UNIX_EPOCH},
    };
    #[test]
    fn coverage() {
        for n in [8, 16, 32, 64, 128, 256] {
            for vectors in [4usize, 8] {
                let mut seen = vec![false; 256 * vectors];
                for t in 0..256 {
                    let lane = t / n * n * vectors + t % n;
                    for j in 0..vectors {
                        let at = lane + j * n;
                        assert!(!seen[at]);
                        seen[at] = true;
                        assert_eq!(at + at / 8, lane + lane / 8 + j * (n / 8) * 9);
                    }
                }
                assert!(seen.into_iter().all(|v| v));
            }
        }
        for (k, groups) in [(H, 312), (FF, 48)] {
            assert_eq!(k % 128, 0);
            for panel in 0..groups {
                for depth in (0..k).step_by(128) {
                    for (origin, step) in [(depth * 32, 2048), (panel * 16 * k + depth * 16, 1024)]
                    {
                        assert_eq!(origin % (step * 2), 0);
                        for offset in [0, step - 1] {
                            let v = origin + offset;
                            assert_eq!(v ^ step, v + step);
                            assert_eq!(v | step, v + step);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn preserve_products() {
        for pair in [false, true] {
            let products = |s: &str| {
                s.lines()
                    .filter(|l| l.starts_with("acc["))
                    .map(String::from)
                    .collect::<Vec<_>>()
            };
            let reference = products(&shader("base", pair).0);
            assert_eq!(reference.len(), 128);
            for key in ["bZg32_16X1_0_0Y1", "bZg32_32Y10", "bZg16_32X4_8_0Y2"] {
                let src = shader(key, pair).0;
                assert_eq!(products(&src), reference);
                assert_eq!(src.matches("barrier();").count(), 7);
                assert!(!src.contains("ax+j*THREADS"));
                assert!(!src.contains("bx+j*THREADS"));
            }
        }
    }

    fn ns() -> u128 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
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
        for (op, width, k) in [("pair", 2 * FF, H), ("down", H, FF)] {
            if !env::var("OPS").unwrap().split(',').any(|name| name == op) {
                continue;
            }
            let mut d = Device::with_storage(&gpu, false, false, Storage::Fp16)?;
            let tensor = |key: &str| {
                cp.tensor(&format!("{TEXT}.layers.{layer}.{key}_proj.weight"))
                    .0
            };
            let raw = match op {
                "pair" => panel::arrange(
                    tensor("mlp.gate"),
                    Some(tensor("mlp.up")),
                    H as usize,
                    64,
                    64,
                ),
                "down" => panel::arrange(tensor("mlp.down"), None, k as usize, 64, 64),
                _ => unreachable!(),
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
            let groups = if op == "pair" { 312 } else { 48 };
            let y = d.scratch(256, if op == "pair" { width / 4 } else { width })?;
            let args = [a.into(), b.into(), b.into(), y.into()];
            let grid = |key: &str| {
                (
                    1,
                    if key.contains("Zw") {
                        groups / 2
                    } else {
                        groups
                    },
                )
            };
            let params = [256, if op == "pair" { FF } else { H }, k];
            let len = 256 * width as usize * if op == "pair" { 1 } else { 4 };
            let mut reference = Vec::<u8>::new();
            for &key in &keys {
                eprintln!("COMPILE {op} {key}");
                compile(&mut d, key, key, op == "pair")?;
                let mut sentinel = vec![0xa5; len];
                if !reference.is_empty() {
                    for i in 0..len {
                        if op == "pair" || i % (4 * width as usize) < 48 * 128 * 4 {
                            sentinel[i] = !reference[i];
                        }
                    }
                }
                d.arena.upload(&gpu, y, 0, &sentinel)?;
                let cb = gpu.begin(true)?;
                d.run(cb, key, &args, grid(key), &params);
                gpu.barrier_to_host(cb);
                d.finish(cb)?;
                let got = d.arena.download(&gpu, y, 0, len)?;
                if op == "down" {
                    for row in got.chunks_exact(4 * width as usize) {
                        assert!(row[48 * 128 * 4..].iter().all(|&b| b == 0xa5));
                    }
                }
                if reference.is_empty() {
                    assert!(got.iter().any(|&v| v != 0));
                    reference = got;
                } else {
                    assert!(got == reference, "{op} {key} mismatch");
                }
                eprintln!("CHECK {op} {key} {}", reference.len());
            }
            let reps = match op {
                "pair" => 14,
                "down" => 26,
                _ => unreachable!(),
            };
            for r in 0..rounds {
                for j in 0..keys.len() {
                    let index = if r % 2 == 0 { j } else { keys.len() - 1 - j };
                    let key = keys[(index + 3 * (r / 2)) % keys.len()];

                    for timed in [false, true] {
                        let cb = gpu.begin(true)?;
                        let mut t = timing::Timings::begin(&gpu, cb, timed)?;
                        for _ in 0..if timed { reps } else { reps / 2 } {
                            d.run(cb, key, &args, grid(key), &params);
                        }
                        t.mark(cb, "probe");
                        let start = ns();
                        d.finish(cb)?;
                        let end = ns();
                        if timed {
                            eprintln!("PROBE {op} {key} {r} {} {k} {reps} {start} {end}", groups);
                            t.log(256, None)?;
                        }
                    }
                }
            }
        }
        gpu.check()
    }
}
