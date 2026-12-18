//! Profile a sequence of images in a single Stream. No text model execution.
use herbert_vk::{
    model::nemochonk::{Checkpoint, Result},
    vk::{context::Gpu, nemochonk::Stream},
};
use serde_json::json;
use std::{io::Write, path::Path, time::Instant};
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("MODEL OUT MODE WIDTHxHEIGHT ...")?;
    let out = args.next().ok_or("OUT")?;
    let mode = args.next().ok_or("MODE")?;
    let model = Checkpoint::open(Path::new(&path))?;
    let gpu = Gpu::open(Some("nvidia"), None)?;
    let mut stream = Stream::new(&gpu, &model, 1)?;
    let setup = Instant::now();
    let mut b = stream.vision(&mode)?;
    let setup_ms = setup.elapsed().as_secs_f64() * 1000.;
    std::fs::create_dir_all(&out)?;
    for (run, size) in args.enumerate() {
        let img = if let Some((w, h)) = size
            .split_once('x')
            .filter(|(w, h)| w.parse::<u32>().is_ok() && h.parse::<u32>().is_ok())
        {
            image::RgbaImage::from_fn(w.parse()?, h.parse()?, |x, y| {
                image::Rgba([
                    (13 * x + 7 * y) as u8,
                    (x ^ y) as u8,
                    (3 * x + 31 * y) as u8,
                    255,
                ])
            })
        } else {
            image::open(&size)?.to_rgba8()
        };
        let mut stages = Vec::with_capacity(305);
        let before = (b.stats().dense_bytes, b.stats().dispatches);
        let t = Instant::now();
        let mut prev = t;
        let f = model.image_traced(&mut b, &img, |layer, name| {
            let now = Instant::now();
            stages.push((layer, name, (now - prev).as_secs_f64() * 1000.));
            prev = now;
        })?;
        let ms = t.elapsed().as_secs_f64() * 1000.;
        let mut file = std::io::BufWriter::new(std::fs::File::create_new(
            Path::new(&out).join(format!("{run}.f32")),
        )?);
        for x in &f.embeddings {
            file.write_all(&x.to_le_bytes())?
        }
        file.flush()?;
        println!(
            "{}",
            json!({"setup_ms":if run==0{setup_ms}else{0.0},"run":run,"mode":mode,"size":img.dimensions(),"patches":4*f.rows*f.columns,"tokens":f.rows*(1+f.columns),"ms":ms,"upload":b.stats().dense_bytes-before.0,"dispatches":b.stats().dispatches-before.1,"stages":stages})
        );
        eprintln!("{mode} {run} {size} {ms:.2} ms");
    }
    Ok(())
}
