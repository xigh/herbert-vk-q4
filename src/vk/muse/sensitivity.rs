//! Change only weight descriptors between calibration passes. A second
//! copy of the projection bank is used only by this ignored test.
use super::*;
use rayon::prelude::*;
use std::{
    env,
    fs::{self, File},
    path::Path,
    time::Instant,
};

fn matrices(b: &mut Block) -> [&mut Linear; 8] {
    [
        &mut b.ff_gate,
        &mut b.up,
        &mut b.down,
        &mut b.q,
        &mut b.k,
        &mut b.v,
        &mut b.gate,
        &mut b.o,
    ]
}

fn kl(p: &[f32], q: &[f32]) -> f64 {
    let (mut z, mut delta, mut growth) = (0., 0., 0.);
    for (&a, &b) in p.iter().zip(q) {
        let w = (a as f64).exp();
        let d = b as f64 - a as f64;
        z += w;
        delta += d * w;
        growth += w * d.exp_m1();
    }
    let value = (growth / z).ln_1p() - delta / z;
    assert!(value.is_finite() && value >= -1e-10);
    value.max(0.)
}
#[test]
#[ignore = "two packed projection banks and archived BF16 logits on mini"]
fn calibrate_affine() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let dir = env::var("MUSE_CAL_DIR")?;
    let mut scores = File::create_new(Path::new(&dir).join("scores.jsonl"))?;
    let cp = Checkpoint::open(Path::new("hybrid-run/control8"))?;
    let low = Checkpoint::open(Path::new("hybrid-run/control4"))?;
    assert_eq!(cp.hybrid_counts(), Some((0, 416)));
    assert_eq!(low.hybrid_counts(), Some((416, 0)));
    let gpu = Gpu::open(None, Some(32))?;
    let mut engine = Decoder::new(&gpu, &cp, 264)?;
    let names = [
        "mlp.gate",
        "mlp.up",
        "mlp.down",
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.gate",
        "self_attn.o",
    ];
    let mut bank = Vec::new();
    for (i, b) in engine.blocks.iter_mut().enumerate() {
        for (p, name) in matrices(b).into_iter().zip(names) {
            let (raw, packed) = low.tensor(&format!("{TEXT}.layers.{i}.{name}_proj.weight"));
            assert!(packed && raw.len() == p.n as usize * p.k as usize / 32 * 20);
            bank.push((
                p.w,
                Range::whole(engine.d.upload(raw)?),
                p.n as u64 * p.k as u64,
            ));
        }
    }
    let input: serde_json::Value = serde_json::from_slice(&fs::read("input256.json")?)?;
    let ids: Vec<u32> = serde_json::from_value(input["ids"].clone())?;
    assert_eq!(ids.len(), 256);
    let bytes = fs::read("reference/prompt0")?;
    let header = serde_json::to_vec(&(&ids, ids.len() * VOCAB as usize))?;
    assert!(bytes.starts_with(&header));
    let gold = floats(bytes[header.len()..].to_vec());
    assert_eq!(gold.len(), ids.len() * VOCAB as usize);
    drop(bytes);
    let mut eval = |name: &str, mask: &[bool]| -> Result<f64> {
        let mut count = 0u64;
        for (i, p) in engine.blocks.iter_mut().flat_map(matrices).enumerate() {
            p.w = if mask[i] {
                count += bank[i].2;
                bank[i].1
            } else {
                bank[i].0
            };
        }
        engine.reset();
        let start = Instant::now();
        let last = engine.forward(&ids, &[])?;
        let ms = start.elapsed().as_secs_f64() * 1000.;
        let mut out = engine.block_scores()?;
        out.last_chunk_mut::<{ VOCAB as usize }>()
            .unwrap()
            .copy_from_slice(&last);
        let values: Vec<_> = gold
            .par_chunks_exact(VOCAB as usize)
            .zip(out.par_chunks_exact(VOCAB as usize))
            .map(|(p, q)| kl(p, q))
            .collect();
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let mask: String = mask.iter().map(|&b| if b { '4' } else { '8' }).collect();
        eprintln!("CAL {name} {count} {mean:.9} {ms:.2}");
        writeln!(
            scores,
            "{}",
            serde_json::json!({"name":name,"q4_words":count,"mask":mask,"mean":mean,"values":values,"ms":ms})
        )?;
        Ok(mean)
    };
    let base = eval("q8", &[false; 416])?;
    let mut groups = Vec::new();
    for (j, name) in names.into_iter().enumerate() {
        let mask: Vec<_> = (0..416).map(|p| p % 8 == j).collect();
        let loss = eval(name, &mask)?;
        // Split the three large MLP families by depth. The five smaller
        // attention families stay whole in the candidate ranking.
        if j >= 3 {
            groups.push((loss, mask));
        }
    }
    for j in 0..3 {
        for band in 0..4 {
            let mask: Vec<_> = (0..416).map(|p| p % 8 == j && p / 8 / 13 == band).collect();
            let loss = eval(&format!("{}_{band}", names[j]), &mask)?;
            groups.push((loss, mask));
        }
    }
    groups.sort_by(|(x, a), (y, b)| {
        let cost = |loss: f64, v: &[bool]| {
            (loss - base)
                / v.iter()
                    .zip(&bank)
                    .filter(|(on, _)| **on)
                    .map(|(_, x)| x.2)
                    .sum::<u64>() as f64
        };
        cost(*x, a).total_cmp(&cost(*y, b))
    });
    let mut order = Vec::new();
    for (_, mask) in &groups {
        let mut items: Vec<_> = (0..416).filter(|&i| mask[i]).collect();
        items.sort_by_key(|i| (i / 8).abs_diff(25));
        order.extend(items);
    }
    assert_eq!(order.len(), 416);
    let mut left = 0;
    let mut right = order.len() + 1;
    while right > left + 1 {
        let m = (left + right) / 2;
        let mut mask = vec![false; 416];
        for &idx in &order[..m] {
            mask[idx] = true;
        }
        if eval(&format!("prefix_{m}"), &mask)? <= 0.01 {
            left = m;
        } else {
            right = m;
        }
    }
    eprintln!("SELECT {left}");
    Ok(gpu.check()?)
}
