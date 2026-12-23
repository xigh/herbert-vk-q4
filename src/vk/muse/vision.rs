use super::*;
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub patches: Vec<f32>,
}

const D: u32 = 1536;
struct Norm(Buffer, Buffer);
impl Norm {
    fn load(d: &mut Device, cp: &Checkpoint, name: &str) -> Result<Self> {
        Ok(Self(
            d.weight(cp, &format!("{name}.weight"))?,
            d.weight(cp, &format!("{name}.bias"))?,
        ))
    }
    fn apply(&self, d: &Device, cb: vk::CommandBuffer, m: u32, x: Buffer, y: Buffer) {
        d.norm(cb, m, D, 4, x, self.0, self.1, y)
    }
}
struct Block {
    norm1: Norm,
    norm2: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    fc1: Linear,
    fc2: Linear,
}

// The checkpoint interpolates the position table on (width, height) in that
// order. Border taps outside the table have zero weight, not a clamped value.
fn positions(table: &[u8], width: u32, height: u32, storage: Storage) -> Vec<f32> {
    let mut out = vec![0.; (width * height * D) as usize];
    for i in 0..width * height {
        let y = (i / height) as f32;
        let x = (i % height) as f32;
        let y = (y + 0.5) * 32. / width as f32 - 0.5;
        let x = (x + 0.5) * 32. / height as f32 - 0.5;
        let row = &mut out[(i * D) as usize..((i + 1) * D) as usize];
        for a in [y.floor() as i32, y.floor() as i32 + 1] {
            for b in [x.floor() as i32, x.floor() as i32 + 1] {
                if !(0..32).contains(&a) || !(0..32).contains(&b) {
                    continue;
                }
                let scale = (1. - (a as f32 - y).abs()) * (1. - (b as f32 - x).abs());
                let offset = (a * 32 + b) as usize * D as usize * 2;
                for (value, pair) in row.iter_mut().zip(table[offset..].chunks_exact(2)) {
                    *value += scale * storage.decode(pair);
                }
            }
        }
    }
    out
}

/// Each frame here is one temporal pair. Self-attention never crosses pairs.
pub fn encode(gpu: &Gpu, cp: &Checkpoint, frames: &[Frame]) -> Result<Vec<f32>> {
    if frames.is_empty() {
        return Ok(vec![]);
    }
    let mut max = 0;
    for frame in frames {
        let (w, h) = (frame.width, frame.height);
        if w == 0
            || h == 0
            || w % 2 != 0
            || h % 2 != 0
            || w as u64 * h as u64 > 16384
            || frame.patches.len() != (w * h * 1176) as usize
        {
            return Err(HerbertError::Config("invalid Muse patch grid".into()));
        }
        max = max.max(w * h);
    }
    let mut d = Device::with_storage(gpu, true, false, Storage::selected()?)?;
    let patch = d.linear(
        cp,
        &format!("{TOWER}.patch_embedder.patch_embedding"),
        D,
        1176,
        false,
    )?;
    let table = cp
        .tensor(&format!(
            "{TOWER}.patch_embedder.position_embedding_table.weight"
        ))
        .0;
    let table = d.load_words(table)?;
    let pre = Norm::load(&mut d, cp, &format!("{TOWER}.ln_pre"))?;
    let post = Norm::load(&mut d, cp, &format!("{TOWER}.ln_post"))?;
    let mut layers = Vec::new();
    for i in 0..50 {
        let p = format!("{TOWER}.layers.{i}");
        let mut att = |name: &str| d.linear(cp, &format!("{p}.attn.{name}"), D, D, true);
        layers.push(Block {
            q: att("q_proj")?,
            k: att("k_proj")?,
            v: att("v_proj")?,
            o: att("proj")?,
            norm1: Norm::load(&mut d, cp, &format!("{p}.norm1"))?,
            norm2: Norm::load(&mut d, cp, &format!("{p}.norm2"))?,
            fc1: d.linear(cp, &format!("{p}.mlp.fc1"), 8960, D, true)?,
            fc2: d.linear(cp, &format!("{p}.mlp.fc2"), D, 8960, true)?,
        });
    }
    let fc1 = d.linear(cp, "model.vision_adapter.fc1", 4096, 6144, false)?;
    let fc2 = d.linear(cp, "model.vision_adapter.fc2", 4096, 4096, false)?;
    let proj = d.linear(cp, "model.vision_projection", H, 4096, false)?;
    d.check_words(cp, true)?;
    let input = d.scratch(max, 1176)?;
    let pos = d.scratch(max, D)?;
    let x = d.scratch(max, D)?;
    let tmp = d.scratch(max, D)?;
    let q = d.scratch(max, D)?;
    let k = d.scratch(max, D)?;
    let v = d.scratch(max, D)?;
    let att = d.scratch(max, D)?;
    let ff = d.scratch(max, 8960)?;
    let result = d.scratch(max / 4, H)?;
    let mut features = Vec::new();
    let mut previous = None;
    for frame in frames {
        let w = frame.width;
        let m = w * frame.height;
        d.arena.upload(gpu, input, 0, bytes(&frame.patches))?;
        if previous != Some((w, m)) {
            d.arena.upload(
                gpu,
                pos,
                0,
                bytes(&positions(&table, w, frame.height, d.storage)),
            )?;
            previous = Some((w, m));
        }
        let mut cb = gpu.begin(true)?;
        patch.apply(&d, cb, m, input, tmp, false);
        d.element(cb, m, D, 1, tmp, pos, 0);
        pre.apply(&d, cb, m, tmp, x);
        for (i, b) in layers.iter().enumerate() {
            let params = [0, m, window(i as u32) as u32, w];
            b.norm1.apply(&d, cb, m, x, tmp);
            b.q.apply(&d, cb, m, tmp, q, false);
            b.k.apply(&d, cb, m, tmp, k, false);
            b.v.apply(&d, cb, m, tmp, v, false);
            d.run(
                cb,
                "heads",
                &[q.into(), k.into(), v.into(), att.into(), ff.into()],
                (16, m),
                &params,
            );
            d.attention(
                &mut cb,
                &[q.into(), k.into(), v.into(), v.into(), att.into()],
                16,
                m,
                params,
            )?;
            b.o.apply(&d, cb, m, att, tmp, false);
            d.element(cb, m, D, 1, x, tmp, 0);
            b.norm2.apply(&d, cb, m, x, tmp);
            b.fc1.apply(&d, cb, m, tmp, ff, true);
            b.fc2.apply(&d, cb, m, ff, tmp, false);
            d.element(cb, m, D, 1, x, tmp, 0);
            if m > 1024 || (m > 256 && !window(i as u32)) {
                d.finish(cb)?;
                cb = gpu.begin(true)?;
            }
        }
        post.apply(&d, cb, m, x, tmp);
        d.element(cb, m / 4, 6144, 2, x, tmp, w);
        fc1.apply(&d, cb, m / 4, x, q, true);
        fc2.apply(&d, cb, m / 4, q, k, true);
        proj.apply(&d, cb, m / 4, k, ff, false);
        d.norm(cb, m / 4, H, 0, ff, ff, ff, result);
        gpu.barrier_to_host(cb);
        d.finish(cb)?;
        gpu.check()?;
        features.extend(floats(d.arena.download(
            gpu,
            result,
            0,
            (m * H) as usize,
        )?));
    }
    Ok(features)
}
