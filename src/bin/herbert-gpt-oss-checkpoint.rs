use herbert_vk::model::gpt_oss::{Checkpoint, Projection, EXPERTS, LAYERS};
use std::io::{self, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("expected checkpoint directory")?;
    let checkpoint = Checkpoint::open(path.as_ref())?;
    if std::env::args().nth(2).as_deref() == Some("--sample") {
        let mut output = io::stdout().lock();
        for (layer, expert, projection, start) in [
            (0, 0, Projection::GateUp, 0),
            (12, 15, Projection::Down, 1024),
            (23, 31, Projection::GateUp, 5504),
        ] {
            let view = checkpoint.expert(layer, expert, projection)?;
            for (data, stride) in [(view.blocks, 1440), (view.scales, 90)] {
                output.write_all(&data[start * stride..(start + 256) * stride])?;
            }
        }
        return Ok(());
    }
    if std::env::args().nth(2).as_deref() == Some("--expert") {
        let layer: usize = std::env::args().nth(3).ok_or("missing layer")?.parse()?;
        let expert: usize = std::env::args().nth(4).ok_or("missing expert")?.parse()?;
        let mut output = io::stdout().lock();
        for projection in [Projection::GateUp, Projection::Down] {
            let view = checkpoint.expert(layer, expert, projection)?;
            for data in [view.blocks, view.scales, view.bias_bf16] {
                output.write_all(data)?;
            }
        }
        return Ok(());
    }
    if std::env::args().nth(2).as_deref() == Some("--layer") {
        use herbert_vk::model::gpt_oss::WIDTH;
        let layer: usize = std::env::args().nth(3).ok_or("missing layer")?.parse()?;
        if layer >= LAYERS {
            return Err("layer out of range".into());
        }
        let mut output = io::BufWriter::new(io::stdout().lock());
        for (tensor, shape) in [("weight", vec![EXPERTS, WIDTH]), ("bias", vec![EXPERTS])] {
            let router = checkpoint.tensor(&format!("model.layers.{layer}.mlp.router.{tensor}"))?;
            if router.dtype() != safetensors::Dtype::BF16 || router.shape() != shape {
                return Err("unexpected router layout".into());
            }
            output.write_all(router.data())?;
        }
        for expert in 0..EXPERTS {
            for projection in [Projection::GateUp, Projection::Down] {
                let view = checkpoint.expert(layer, expert, projection)?;
                for data in [view.blocks, view.scales, view.bias_bf16] {
                    output.write_all(data)?;
                }
            }
        }
        output.flush()?;
        return Ok(());
    }
    let mut total = 0usize;
    for layer in 0..LAYERS {
        for projection in [Projection::GateUp, Projection::Down] {
            let view = checkpoint.expert(layer, EXPERTS - 1, projection)?;
            total += EXPERTS * (view.blocks.len() + view.scales.len());
        }
    }
    println!("{LAYERS} layers, {EXPERTS} experts/layer, {total} native MXFP4 bytes");
    Ok(())
}
