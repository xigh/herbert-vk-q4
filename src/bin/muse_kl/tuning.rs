//! Compare FP16 candidates within one loaded model. Keep quality
//! references on the BF16 path and report exact differences as well.
use super::*;

const TESTS: [&str; 5] = [
    "stage256n+quadpair+batch+wide+lds",
    "stage256n+quadpair+batch+wide+dual",
    "stage256n+quadpair+batch+wide+dual+reverse",
    "stage256n+quadpair+batch+wide+dual+paired",
    "stage256n+quadpair+batch+wide+dual+shared",
];

const ISSUE: [&str; 6] = [
    "stage256n+quadpair+batch+wide+dual+shared",
    "stage256n+quadpair+batch+wide+dual+shared+rows22",
    "stage256n+quadpair+batch+wide+dual+shared+rows23",
    "stage256n+quadpair+batch+wide+dual+shared+rows12",
    "stage256n+quadpair+batch+wide+dual+shared+rows23x12",
    "stage256n+quadpair+batch+wide+dual+shared+rows13x12",
];

const TILES: [&str; 6] = [
    "stage256n+quadpair+batch+wide+dual+shared+rows13x12",
    "stage256n+quadpair+batch+wide+dual+shared+rows13x12+tail",
    "stage256n+quadpair+batch+wide+dual+shared+rows13x12+qo",
    "stage256n+quadpair+batch+wide+dual+shared+rows13x12+tiles",
    "stage256n+quadpair+batch+wide+dual+shared+rows13x12+cut",
    "stage256n+quadpair+batch+wide+dual+shared+rows13x12+tiles23",
];

const BODY: [&str; 6] = [
    "stage256n+quadpair+batch+wide+dual+shared+rows13x12+cut",
    "stage256n+quadpair+batch+wide+dual+shared+rows13x12+cut+gate",
    "stage256n+quadpair+batch+wide+dual+shared+rows13x12+cut+down",
    "stage256n+quadpair+batch+wide+dual+shared+rows13x12+cut+body",
    "stage256n+quadpair+batch+wide+dual+shared+rows13x12+cut+body2",
    "stage256n+quadpair+batch+wide+dual+shared+rows13x12+cut+body3",
];

const EXTRA: [&str; 4] = [
    "stage256n+quadpair+batch+wide+dual+shared+rows13x12+cut+gate",
    "stage256n+quadpair+batch+wide+dual+shared+rows13x12+cut+gate+att",
    "stage256n+quadpair+batch+wide+dual+shared+rows13x12+cut+gate+skip",
    "stage256n+quadpair+batch+wide+dual+shared+rows13x12+cut+gate+extra",
];

fn changed(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

pub(super) fn run(
    engine: &mut Decoder,
    dir: &Path,
    inputs: &[(&str, Vec<u32>)],
    forced: &[u32],
    mixed: &[u32],
    features: &[f32],
) -> Result<()> {
    let tests: &[&str] = match std::env::var("MUSE_TUNE").as_deref() {
        Ok("issue") => &ISSUE,
        Ok("tiles") => &TILES,
        Ok("body") => &BODY,
        Ok("extra") => &EXTRA,
        _ => &TESTS,
    };
    let prompt = &inputs[0].1;
    let mut warm = Vec::new();
    for mode in tests {
        engine.set_prefill(mode)?;
        warm.push(engine.forward(prompt, &[])?);
    }
    let mut continuations = vec![Vec::<f32>::new(); tests.len()];
    let ntests = tests.len();
    let decode_start = 2 * ntests - 2;
    for round in 0..2 * ntests {
        for offset in 0..tests.len() {
            let i = if round < ntests {
                (round + offset) % ntests
            } else {
                (round + ntests - 1 - offset) % ntests
            };
            let mode = tests[i];
            for detail in [false, true] {
                if detail && round >= 3 {
                    continue;
                }
                engine.set_prefill(mode)?;
                engine.set_kernel_timings(detail);
                if detail {
                    eprintln!("MUSE_PASS {}", json!({"mode":mode,"round":round}));
                }
                let start = Instant::now();
                let got = engine.forward(prompt, &[])?;
                let ms = start.elapsed().as_secs_f64() * 1000.;
                assert_eq!(changed(&got, &warm[i]), 0);
                if detail {
                    continue;
                }
                let mut times = vec![ms];
                if round >= decode_start {
                    let mut decode = Vec::with_capacity(forced.len() * VOCAB as usize);
                    for id in forced {
                        let start = Instant::now();
                        let y = engine.forward(std::slice::from_ref(id), &[])?;
                        times.push(start.elapsed().as_secs_f64() * 1000.);
                        decode.extend(y);
                    }
                    if round == decode_start {
                        continuations[i] = decode;
                    } else {
                        assert_eq!(changed(&continuations[i], &decode), 0);
                    }
                }
                println!(
                    "{}",
                    json!({"kind":"timing","mode":mode,"round":round,"unprobed_ms":times,"diff":changed(&got,&warm[0])})
                );
            }
        }
    }
    engine.set_kernel_timings(false);
    let decode_key = [prompt.as_slice(), forced].concat();
    let decode = reference(&dir.join("decode"), false, &decode_key, &continuations[0])?;
    let mut first = Vec::new();
    for (i, mode) in tests.iter().copied().enumerate() {
        compare("decode", inputs[0].0, mode, &decode, &continuations[i], 0.);
        engine.set_prefill(mode)?;
        let logits = engine.forward(mixed, features)?;
        let original = reference(&dir.join("mixed"), false, mixed, &logits)?;
        compare("mixed", "both.ids", mode, &original, &logits, 0.);
        if i == 0 {
            first = logits.clone();
        }
        println!(
            "{}",
            json!({"kind":"match","mode":mode,"decode":changed(&continuations[0],&continuations[i]),"mixed":changed(&first,&logits)})
        );
    }
    for (n, (file, ids)) in inputs.iter().enumerate() {
        let mut original = Vec::new();
        let mut parent = Vec::new();
        for (i, mode) in tests.iter().copied().enumerate() {
            engine.set_prefill(mode)?;
            let last = engine.forward(ids, &[])?;
            let mut rows = engine.block_scores()?;
            assert_eq!(rows.len(), ids.len() * VOCAB as usize);
            let final_row = rows.last_chunk_mut::<{ VOCAB as usize }>().unwrap();
            let error = final_row
                .iter()
                .zip(&last)
                .map(|(a, b)| (a - b).abs())
                .fold(0., f32::max);
            assert!(error < 0.01);
            final_row.copy_from_slice(&last);
            if i == 0 {
                original = reference(&dir.join(format!("prompt{n}")), false, ids, &rows)?;
                parent = rows.clone();
            }
            compare("quality", file, mode, &original, &rows, error);
            println!(
                "{}",
                json!({"kind":"exact","mode":mode,"input":file,"diff":changed(&parent,&rows),"count":rows.len()})
            );
        }
    }
    Ok(())
}
