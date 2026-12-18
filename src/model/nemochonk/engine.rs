//! Native text graph. Matrix batches are token-major. The checkpoint retains
//! head-major GDP updates [head, step, channel], including the conv filters.
use super::*;

const HEADS: usize = 24;
const D: usize = 128;
const V: usize = 64;
const R: usize = 3;
const Q: usize = HEADS * D;
const K: usize = Q * R;
const O: usize = HEADS * V;
const CH: usize = Q + K + O * R;
const TOP_K: usize = 2048;
const STREAMS: usize = 3;
const EPS: f32 = 1e-5;

fn sigmoid(v: f32) -> f32 {
    1. / (1. + (-v).exp())
}
pub(super) fn silu(v: f32) -> f32 {
    v * sigmoid(v)
}
fn softplus(v: f32) -> f32 {
    v.max(0.) + (-v.abs()).exp().ln_1p()
}
pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn unit(x: &mut [f32]) {
    let inv = (dot(x, x) + 1e-6).sqrt().recip();
    x.iter_mut().for_each(|v| *v *= inv);
}
pub(super) fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.;
    for a in &mut *x {
        *a = (*a - max).exp();
        total += *a;
    }
    for a in x {
        *a /= total;
    }
}

pub(super) fn rms(x: &mut [f32], g: &[f32], eps: f32) {
    let inv = (dot(x, x) / x.len() as f32 + eps).sqrt().recip();
    for (a, &w) in x.iter_mut().zip(g) {
        *a = (*a * inv) * w;
    }
}

enum Routed {
    Latent(Vec<f32>),
    Projected(Vec<f32>),
}

impl Checkpoint {
    pub fn embedding(&self, id: u32) -> Result<Vec<f32>> {
        let id = id as usize;
        if id >= VOCAB {
            return Err("invalid Nano token".into());
        }
        let m = self.dense("tok_embeddings", VOCAB, DIM)?;
        Ok(bf16(&m.weights[id * DIM * 2..(id + 1) * DIM * 2]))
    }

    pub(super) fn param(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        Ok(bf16(self.get(name, Dtype::BF16, &[len])?))
    }

    pub(super) fn normalized(&self, x: &[f32], p: &str, n: usize, eps: f32) -> Result<Vec<f32>> {
        let g = self.param(&format!("{p}.weight"), n)?;
        let mut y = x.to_vec();
        for row in y.chunks_exact_mut(n) {
            rms(row, &g, eps);
        }
        Ok(y)
    }

    fn layer_norm(&self, x: &[f32], p: &str, n: usize) -> Result<Vec<f32>> {
        let g = self.param(&format!("{p}.weight"), n)?;
        let b = self.param(&format!("{p}.bias"), n)?;
        let mut y = x.to_vec();
        for row in y.chunks_exact_mut(n) {
            let mean = row.iter().sum::<f32>() / n as f32;
            for a in &mut *row {
                *a -= mean;
            }
            rms(row, &g, 1e-6);
            for (v, w) in row.iter_mut().zip(&b) {
                *v += w;
            }
        }
        Ok(y)
    }

    pub(super) fn mm(
        &self,
        backend: &mut impl Backend,
        name: &str,
        rows: usize,
        cols: usize,
        x: &[f32],
    ) -> Result<Vec<f32>> {
        backend.batch(self.dense(name, rows, cols)?, x)
    }

    fn projections<const N: usize>(
        &self,
        b: &mut impl Backend,
        p: &str,
        spec: [(&str, usize); N],
        x: &[f32],
    ) -> Result<[Vec<f32>; N]> {
        let matrices = spec
            .into_iter()
            .map(|(name, rows)| self.dense(&format!("{p}.{name}"), rows, DIM))
            .collect::<Result<Vec<_>>>()?;
        let results = if let Some(v) = b.parallel(&matrices, x)? {
            v
        } else {
            matrices
                .into_iter()
                .map(|w| b.batch(w, x))
                .collect::<Result<Vec<_>>>()?
        };
        results.try_into().map_err(|_| "missing projection".into())
    }

    pub fn logits(&self, backend: &mut impl Backend, h: &[f32]) -> Result<Vec<f32>> {
        if h.len() != DIM {
            return Err("expected one hidden state".into());
        }
        let w = self.dense("output", VOCAB, DIM)?;
        let mut y = Vec::with_capacity(VOCAB);
        // Keep bindings below maxStorageBufferRange even on 128 MiB devices.
        let chunks = || {
            w.weights.chunks_exact(16384 * DIM * 2).map(|bytes| Matrix {
                weights: bytes,
                rows: 16384,
                ..w
            })
        };
        let packed = if backend.parallel_enabled() {
            backend.parallel(&chunks().collect::<Vec<_>>(), h)?
        } else {
            None
        };
        if let Some(parts) = packed {
            for part in parts {
                y.extend(part)
            }
        } else {
            for bytes in w.weights.chunks_exact(16384 * DIM * 2) {
                y.extend(backend.project(
                    Matrix {
                        weights: bytes,
                        rows: 16384,
                        ..w
                    },
                    h,
                )?);
            }
        }
        if y.len() != VOCAB || !y.iter().all(|v| v.is_finite()) {
            return Err("invalid Nano logits".into());
        }
        Ok(y)
    }

    fn prefix_logits(&self, b: &mut impl Backend, h: &[f32]) -> Result<Option<Vec<Vec<f32>>>> {
        let n = h.len() / DIM;
        if !(2..=4).contains(&n) || !b.parallel_enabled() {
            return Ok(None);
        }
        let w = self.dense("output", VOCAB, DIM)?;
        let chunks = w
            .weights
            .chunks_exact(16384 * DIM * 2)
            .map(|weights| Matrix {
                weights,
                rows: 16384,
                ..w
            })
            .collect::<Vec<_>>();
        let Some(parts) = b.parallel(&chunks, h)? else {
            return Ok(None);
        };
        let mut rows = (0..n)
            .map(|_| Vec::with_capacity(VOCAB))
            .collect::<Vec<_>>();
        for part in parts {
            if part.len() != 16384 * n {
                return Err("invalid logit shard".into());
            }
            for (dst, src) in rows.iter_mut().zip(part.chunks_exact(16384)) {
                dst.extend_from_slice(src);
            }
        }
        if rows
            .iter()
            .any(|r| r.len() != VOCAB || !r.iter().all(|v| v.is_finite()))
        {
            return Err("invalid batched Nano logits".into());
        }
        Ok(Some(rows))
    }

    fn read(&self, s: &[Vec<f32>; STREAMS], reader: &str, norm: &str) -> Result<Vec<f32>> {
        let g = self.param(&format!("{reader}.read_logit"), STREAMS)?;
        let mut x = vec![0.; s[0].len()];
        for (stream, logit) in s.iter().zip(g) {
            let a = sigmoid(logit);
            for (v, &b) in x.iter_mut().zip(stream) {
                *v += a * b
            }
        }
        self.normalized(&x, norm, DIM, EPS)
    }

    fn write(&self, s: &mut [Vec<f32>; STREAMS], p: &str, y: &[f32]) -> Result<()> {
        let w = self.param(&format!("{p}.writer.write_logit"), STREAMS)?;
        let r = self.param(&format!("{p}.writer.discount.retention_logit"), STREAMS)?;
        if y.len() != s[0].len() {
            return Err("incomplete residual update".into());
        }
        for j in 0..STREAMS {
            let keep = 1. - 0.1 * sigmoid(-r[j]);
            let gain = 2. * sigmoid(w[j]);
            for (v, &u) in s[j].iter_mut().zip(y) {
                *v = keep * *v + gain * u;
            }
        }
        Ok(())
    }

    fn dense_batch(&self, b: &mut impl Backend, i: usize, x: &[f32]) -> Result<Vec<f32>> {
        let p = format!("layers.{i}.ffn.ffn");
        if b.chain_enabled() {
            if let Some(y) = b.chain(
                self.dense(&format!("{p}.w1"), 12288, DIM)?,
                self.dense(&format!("{p}.w2"), DIM, 12288)?,
                x,
                None,
            )? {
                return Ok(y);
            }
        }
        let mut h = self.mm(b, &format!("{p}.w1"), 12288, DIM, x)?;
        activate(&mut h);
        self.mm(b, &format!("{p}.w2"), DIM, 12288, &h)
    }

    fn expert_batch(
        &self,
        b: &mut impl Backend,
        p: &str,
        shortcut: &[f32],
        x: &[f32],
    ) -> Result<Vec<f32>> {
        let out = self.routed(b, p, shortcut, None)?;
        self.shared(b, p, x, out)
    }

    fn routed(
        &self,
        b: &mut impl Backend,
        p: &str,
        shortcut: &[f32],
        mixer: Option<&mut Mixer<'_>>,
    ) -> Result<Routed> {
        let n = shortcut.len() / DIM;
        let [logits, latent] = self.projections(
            b,
            p,
            [("gate", EXPERTS), ("routed_expert_down_proj", LATENT)],
            shortcut,
        )?;
        let biases = self
            .get(&format!("{p}.router_biases"), Dtype::F32, &[EXPERTS])?
            .chunks_exact(4)
            .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
            .collect::<Vec<_>>();
        let mut groups = BTreeMap::<usize, Vec<(usize, usize, f32)>>::new();
        for (t, row) in logits.chunks_exact(EXPERTS).enumerate() {
            for (j, (e, score)) in route(row, &biases)?.into_iter().enumerate() {
                groups.entry(e).or_default().push((t, j, score))
            }
        }
        // Group by expert for I/O, then reduce in router rank order just as
        // in single-token decode. A change of microbatch cannot reorder sums.
        let mut slots = vec![0.; n * TOP * LATENT];
        if !b.expert_slots(self, p, &groups, &latent, &mut slots, mixer)? {
            let mut packed = Vec::new();
            for (e, rows) in groups {
                packed.clear();
                for &(t, _, _) in &rows {
                    packed.extend_from_slice(&latent[t * LATENT..(t + 1) * LATENT]);
                }
                let mut up = b.batch(
                    self.expert(&format!("{p}.experts.{e}.w1"), HIDDEN, LATENT)?,
                    &packed,
                )?;
                activate(&mut up);
                let down = b.batch(
                    self.expert(&format!("{p}.experts.{e}.w2"), LATENT, HIDDEN)?,
                    &up,
                )?;
                for ((t, j, w), row) in rows.into_iter().zip(down.chunks_exact(LATENT)) {
                    let start = (t * TOP + j) * LATENT;
                    for (v, a) in slots[start..start + LATENT].iter_mut().zip(row) {
                        *v = w * a
                    }
                }
            }
        }
        let mut mix = vec![0.; n * LATENT];
        for (y, all) in mix
            .chunks_exact_mut(LATENT)
            .zip(slots.chunks_exact(TOP * LATENT))
        {
            for row in all.chunks_exact(LATENT) {
                for (v, &a) in y.iter_mut().zip(row) {
                    *v += a;
                }
            }
        }
        let mix = self.normalized(&mix, &format!("{p}.routed_expert_norm"), LATENT, EPS)?;
        if b.chain_enabled() {
            return Ok(Routed::Latent(mix));
        }
        Ok(Routed::Projected(self.mm(
            b,
            &format!("{p}.routed_expert_up_proj"),
            DIM,
            LATENT,
            &mix,
        )?))
    }

    fn shared(&self, b: &mut impl Backend, p: &str, x: &[f32], routed: Routed) -> Result<Vec<f32>> {
        let mut out = match routed {
            Routed::Projected(y) => y,
            Routed::Latent(mix) => {
                let extra = self.dense(&format!("{p}.routed_expert_up_proj"), DIM, LATENT)?;
                if let Some(y) = b.chain(
                    self.dense(&format!("{p}.shared_experts.w1"), HIDDEN, DIM)?,
                    self.dense(&format!("{p}.shared_experts.w2"), DIM, HIDDEN)?,
                    x,
                    Some((extra, &mix)),
                )? {
                    return Ok(y);
                }
                b.batch(extra, &mix)?
            }
        };
        let mut h = self.mm(b, &format!("{p}.shared_experts.w1"), HIDDEN, DIM, x)?;
        activate(&mut h);
        let shared = self.mm(b, &format!("{p}.shared_experts.w2"), DIM, HIDDEN, &h)?;
        for (v, u) in out.iter_mut().zip(shared) {
            *v += u
        }
        Ok(out)
    }
}

#[derive(Clone)]
struct Recurrent {
    history: Vec<[f32; 3]>,
    state: Vec<f32>,
}
impl Recurrent {
    fn new() -> Self {
        Self {
            history: vec![[0.; 3]; CH],
            state: vec![0.; HEADS * D * V],
        }
    }

    fn forward(
        &mut self,
        m: &Checkpoint,
        b: &mut impl Backend,
        p: &str,
        x: &[f32],
    ) -> Result<Vec<f32>> {
        self.forward_saving(m, b, p, x, &mut [])
    }

    fn forward_saving(
        &mut self,
        m: &Checkpoint,
        b: &mut impl Backend,
        p: &str,
        x: &[f32],
        prefixes: &mut [Recurrent],
    ) -> Result<Vec<f32>> {
        let n = x.len() / DIM;
        let [mut q, mut k, mut v, beta, decay, gate] = m.projections(
            b,
            p,
            [
                ("wq", Q),
                ("wk", K),
                ("wv", O * R),
                ("w_beta", R * HEADS),
                ("w_decay", HEADS),
                ("wo_gate", O),
            ],
            x,
        )?;
        for (kind, base, width, buf) in [
            ("q", 0, Q, &mut q),
            ("k", Q, K, &mut k),
            ("v", Q + K, O * R, &mut v),
        ] {
            let filter = bf16(m.get(
                &format!("{p}.{kind}_conv1d.weight"),
                Dtype::BF16,
                &[width, 4],
            )?);
            for (t, row) in buf.chunks_exact_mut(width).enumerate() {
                for (j, a) in row.iter_mut().enumerate() {
                    let hist = &mut self.history[base + j];
                    let w = &filter[4 * j..4 * j + 4];
                    let z = hist[0] * w[0] + hist[1] * w[1] + hist[2] * w[2] + *a * w[3];
                    *hist = [hist[1], hist[2], *a];
                    *a = silu(z);
                }
                // Q/K/V convolution histories advance in separate loops.
                // Save each component immediately after its own token.
                if let Some(prefix) = prefixes.get_mut(t) {
                    prefix.history[base..base + width]
                        .copy_from_slice(&self.history[base..base + width]);
                }
            }
        }
        for row in q.chunks_exact_mut(D).chain(k.chunks_exact_mut(D)) {
            unit(row)
        }
        let dt = m.param(&format!("{p}.decay.dt_bias"), HEADS)?;
        let a = m.param(&format!("{p}.decay.A_log"), HEADS)?;
        let g = m.param(&format!("{p}.o_norm.weight"), O)?;
        let mut out = vec![0.; n * O];
        for t in 0..n {
            for h in 0..HEADS {
                let th = t * HEADS + h;
                let state = &mut self.state[h * D * V..(h + 1) * D * V];
                let keep = (-a[h].exp() * softplus(decay[th] + dt[h])).exp();
                for val in &mut *state {
                    *val *= keep;
                }
                for r in 0..R {
                    let j = th * R + r;
                    let key = &k[j * D..(j + 1) * D];
                    let mut delta = [0f32; V];
                    delta.copy_from_slice(&v[j * V..(j + 1) * V]);
                    for (row, &ki) in state.chunks_exact(V).zip(key) {
                        for (a, &w) in delta.iter_mut().zip(row) {
                            *a -= ki * w;
                        }
                    }
                    let gain = sigmoid(beta[j]);
                    for a in &mut delta {
                        *a *= gain;
                    }
                    for (row, &ki) in state.chunks_exact_mut(V).zip(key) {
                        for (w, &dv) in row.iter_mut().zip(&delta) {
                            *w += ki * dv;
                        }
                    }
                }
                let y = &mut out[th * V..(th + 1) * V];
                for (row, &qi) in state.chunks_exact(V).zip(&q[th * D..(th + 1) * D]) {
                    for (a, &w) in y.iter_mut().zip(row) {
                        *a += qi * w;
                    }
                }
                for (a, &z) in y.iter_mut().zip(&gate[th * V..(th + 1) * V]) {
                    *a *= silu(z) / (D as f32).sqrt();
                }
                rms(y, &g[h * V..(h + 1) * V], EPS);
            }
            if let Some(prefix) = prefixes.get_mut(t) {
                prefix.state.copy_from_slice(&self.state);
            }
        }
        m.mm(b, &format!("{p}.wo"), DIM, O, &out)
    }
}

#[derive(Default, Clone)]
struct Attention {
    k: Vec<f32>,
    v: Vec<f32>,
    index: Vec<f32>,
    packed: Option<Vec<[fp8::Group; 5]>>,
}

fn select_keys(index: &[f32], q: &[f32], weights: &[f32], top: usize) -> Vec<usize> {
    rank_keys(
        index.chunks_exact(D).map(|k| index_score(k, q, weights)),
        top,
    )
}

fn index_score(k: &[f32], q: &[f32], weights: &[f32]) -> f32 {
    q.chunks_exact(D)
        .zip(weights)
        .map(|(head, w)| dot(head, k).max(0.) * w)
        .sum::<f32>()
}

fn rank_keys(scores: impl Iterator<Item = f32>, top: usize) -> Vec<usize> {
    let mut scores = scores.enumerate().collect::<Vec<_>>();
    if scores.len() > top {
        scores.select_nth_unstable_by(top, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        scores.truncate(top);
    }
    let mut ids = scores.into_iter().map(|v| v.0).collect::<Vec<_>>();
    ids.sort_unstable();
    ids
}
impl Attention {
    fn rewind(&mut self, pos: usize) {
        if let Some(cache) = &mut self.packed {
            cache.truncate(pos);
            self.k.clear();
            self.v.clear();
        } else {
            self.k.truncate(pos * 256);
            self.v.truncate(pos * 256);
            self.index.truncate(pos * D);
        }
    }

    fn forward(
        &mut self,
        m: &Checkpoint,
        b: &mut impl Backend,
        p: &str,
        x: &[f32],
    ) -> Result<Vec<f32>> {
        let n = x.len() / DIM;
        let [q, k, v, ik] = m.projections(
            b,
            p,
            [("wq", 4096), ("wk", 256), ("wv", 256), ("indexer.wk", D)],
            x,
        )?;
        let idx = format!("{p}.indexer");
        let ik = m.layer_norm(&ik, &format!("{idx}.k_norm"), D)?;
        let mut iq = vec![];
        let mut iw = vec![];
        let past = self.packed.as_ref().map_or(self.k.len() / 256, Vec::len);
        if past + n > TOP_K {
            let z = m.layer_norm(x, &format!("{idx}.q_input_norm"), DIM)?;
            iq = m.mm(b, &format!("{idx}.wq_b"), 4 * D, DIM, &z)?;
            iw = m.mm(b, &format!("{idx}.weights_proj"), 4, DIM, x)?;
            for w in &mut iw {
                *w /= (4. * D as f32).sqrt();
            }
        }
        let mut out = vec![0.; n * 4096];
        for t in 0..n {
            let len = past + t + 1;
            if let Some(cache) = &mut self.packed {
                let part = |x: &[f32], i: usize| fp8::Group::from(&x[D * i..D * (i + 1)]);
                cache.push([
                    part(&k, 2 * t),
                    part(&k, 2 * t + 1),
                    part(&v, 2 * t),
                    part(&v, 2 * t + 1),
                    part(&ik, t),
                ]);
                let selected = if len > TOP_K {
                    let mut query = iq[4 * D * t..4 * D * (t + 1)].to_vec();
                    for row in query.chunks_exact_mut(D) {
                        row.copy_from_slice(&fp8::Group::from(row).unpack())
                    }
                    let weights = &iw[4 * t..4 * (t + 1)];
                    rank_keys(
                        cache
                            .iter()
                            .map(|r| index_score(&r[4].unpack(), &query, weights)),
                        TOP_K,
                    )
                } else {
                    (0..len).collect()
                };
                // Materialize the selected rows once, then reuse across 16 heads.
                self.k.clear();
                self.v.clear();
                for id in selected {
                    self.k.extend(cache[id][0].unpack());
                    self.k.extend(cache[id][1].unpack());
                    self.v.extend(cache[id][2].unpack());
                    self.v.extend(cache[id][3].unpack());
                }
            } else {
                self.k.extend_from_slice(&k[256 * t..256 * (t + 1)]);
                self.v.extend_from_slice(&v[256 * t..256 * (t + 1)]);
                self.index.extend_from_slice(&ik[D * t..D * (t + 1)]);
            }
            let len = self.k.len() / 256;
            let ids = if len > TOP_K {
                select_keys(
                    &self.index,
                    &iq[4 * D * t..4 * D * (t + 1)],
                    &iw[4 * t..4 * t + 4],
                    TOP_K,
                )
            } else {
                (0..len).collect()
            };
            let mut scores = vec![0.; ids.len()];
            for h in 0..16 {
                let base = (t * 16 + h) * 256;
                let query = &q[base..base + 256];
                for (s, &id) in scores.iter_mut().zip(&ids) {
                    *s = dot(query, &self.k[256 * id..256 * (id + 1)]) / 16.;
                }
                softmax(&mut scores);
                let y = &mut out[base..base + 256];
                for (&w, &id) in scores.iter().zip(&ids) {
                    for (dst, &val) in y.iter_mut().zip(&self.v[256 * id..256 * (id + 1)]) {
                        *dst += w * val;
                    }
                }
            }
        }
        m.mm(b, &format!("{p}.wo"), DIM, 4096, &out)
    }
}

enum State {
    Gdp(Recurrent),
    Mqa(Attention),
}
/// The mixer uses only dense matrices. In particular it cannot evict an
/// expert while the accelerator is preparing a routed branch.
pub struct Mixer<'a> {
    model: &'a Checkpoint,
    state: &'a mut State,
    name: &'a str,
    input: &'a [f32],
    output: Option<Vec<f32>>,
    prefixes: &'a mut [Recurrent],
}
impl Mixer<'_> {
    pub(crate) fn run(&mut self, b: &mut impl Backend) -> Result<()> {
        if self.output.is_some() {
            return Ok(());
        }
        let stage = std::time::Instant::now();
        let (kind, out) = match &mut self.state {
            State::Gdp(s) if self.prefixes.is_empty() => {
                ("gdp", s.forward(self.model, b, self.name, self.input)?)
            }
            State::Gdp(s) => (
                "gdp",
                s.forward_saving(self.model, b, self.name, self.input, self.prefixes)?,
            ),
            State::Mqa(s) => (
                "attention",
                s.forward(self.model, b, self.name, self.input)?,
            ),
        };
        b.record_stage(kind, stage.elapsed().as_nanos() as u64);
        self.output = Some(out);
        Ok(())
    }
}
pub struct Session<'a> {
    model: &'a Checkpoint,
    states: Vec<State>,
    prefixes: Vec<Vec<Recurrent>>,
    pos: usize,
    poisoned: bool,
    pub trace: bool,
}

impl<'a> Session<'a> {
    /// Validate pending + draft in one forward pass. Every partial prefix
    /// has a GDP checkpoint. The final state is already live for a full hit.
    pub fn verify_prefix(
        &mut self,
        b: &mut impl Backend,
        pending: u32,
        proposals: &[u32],
        batch_head: bool,
        mut audit: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if proposals.len() > 3 {
            return Err("Nano draft depth exceeds three".into());
        }
        let pos = self.pos;
        let mut x = self.model.embedding(pending)?;
        for &id in proposals {
            x.extend(self.model.embedding(id)?);
        }
        let mut h = self.forward_inner(b, &x, proposals.len())?;
        self.poisoned = true;
        let mut out = Vec::new();
        let mut batched = if batch_head {
            self.model.prefix_logits(b, &h)?
        } else {
            None
        };
        for (i, row) in h.chunks_exact(DIM).enumerate() {
            let logits = if let Some(ref mut rows) = batched {
                std::mem::take(&mut rows[i])
            } else {
                self.model.logits(b, row)?
            };
            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
                .unwrap()
                .0 as u32;
            if let Some(rows) = audit.as_deref_mut() {
                rows.push(logits);
            }
            out.push(next);
            if next == 2 || proposals.get(i) != Some(&next) {
                break;
            }
        }
        if out.len() <= proposals.len() {
            self.pos = pos + out.len();
            for (state, saved) in self.states.iter_mut().zip(&mut self.prefixes) {
                match state {
                    State::Gdp(g) => std::mem::swap(g, &mut saved[out.len() - 1]),
                    State::Mqa(a) => a.rewind(self.pos),
                }
            }
            h.truncate(out.len() * DIM);
        }
        self.poisoned = false;
        Ok((out, h))
    }

    /// Validate up to three suggestions. The returned state covers the
    /// supplied token and the accepted prefix. The final token in the
    /// returned vector is the next pending input, sampled by the main head.
    pub fn verify(
        &mut self,
        b: &mut impl Backend,
        token: u32,
        proposals: &[u32],
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if proposals.len() > 3 {
            return Err("Nano draft depth exceeds three".into());
        }
        let pos = self.pos;
        let saved = self
            .states
            .iter()
            .filter_map(|s| match s {
                State::Gdp(g) => Some(g.clone()),
                _ => None,
            })
            .collect::<Vec<_>>();
        let mut ids = vec![token];
        ids.extend_from_slice(proposals);
        let mut h = self.tokens(b, &ids)?;
        let mut out = Vec::new();
        for (i, row) in h.chunks_exact(DIM).enumerate() {
            let logits = self.model.logits(b, row)?;
            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
                .unwrap()
                .0 as u32;
            out.push(next);
            if next == 2 || proposals.get(i) != Some(&next) {
                break;
            }
        }
        if out.len() != ids.len() {
            // A rejected draft must leave no trace in either kind of state.
            let mut snapshots = saved.into_iter();
            for state in &mut self.states {
                match state {
                    State::Gdp(g) => *g = snapshots.next().unwrap(),
                    State::Mqa(a) => a.rewind(pos),
                }
            }
            self.pos = pos;
            h = self.tokens(b, &ids[..out.len()])?;
        }
        Ok((out, h))
    }

    pub fn with_fp8_cache(mut self) -> Result<Self> {
        if self.pos != 0 || self.poisoned {
            return Err("select cache precision on a fresh session".into());
        }
        for state in &mut self.states {
            if let State::Mqa(a) = state {
                a.packed = Some(Vec::new());
            }
        }
        Ok(self)
    }
    pub fn new(m: &'a Checkpoint) -> Self {
        let states: Vec<State> = m
            .blocks
            .iter()
            .map(|block| {
                if block.recurrent {
                    State::Gdp(Recurrent::new())
                } else {
                    State::Mqa(Attention::default())
                }
            })
            .collect();
        Self {
            model: m,
            prefixes: (0..states.len()).map(|_| Vec::new()).collect(),
            states,
            pos: 0,
            poisoned: false,
            trace: false,
        }
    }
    pub fn position(&self) -> usize {
        self.pos
    }
    pub fn tokens(&mut self, b: &mut impl Backend, ids: &[u32]) -> Result<Vec<f32>> {
        let mut x = Vec::with_capacity(ids.len() * DIM);
        for &id in ids {
            x.extend(self.model.embedding(id)?)
        }
        self.forward(b, &x)
    }
    pub fn forward(&mut self, b: &mut impl Backend, x: &[f32]) -> Result<Vec<f32>> {
        self.forward_inner(b, x, 0)
    }
    fn forward_inner(&mut self, b: &mut impl Backend, x: &[f32], save: usize) -> Result<Vec<f32>> {
        if self.poisoned || x.is_empty() || x.len() % DIM != 0 || self.pos + x.len() / DIM > 1048576
        {
            return Err("invalid or interrupted Nano session".into());
        }
        self.poisoned = true;
        let m = self.model;
        let mut streams = std::array::from_fn(|_| x.to_vec());
        for ((block, state), saved) in m
            .blocks
            .iter()
            .zip(&mut self.states)
            .zip(&mut self.prefixes)
        {
            let i = block.mixer;
            let p = format!("layers.{i}");
            let a = format!("{p}.attention_connection");
            let input = m.read(
                &streams,
                &format!("{a}.reader"),
                &format!("{p}.attention_norm"),
            )?;
            let shortcut = if block.moe {
                Some(m.read(
                    &streams,
                    &format!("{p}.shortcut_moe_reader"),
                    &format!("{p}.shortcut_moe_pre_norm"),
                )?)
            } else {
                None
            };
            let attn = format!("{p}.attention");
            let keep = if block.recurrent { save } else { 0 };
            if saved.len() < keep {
                saved.resize_with(keep, Recurrent::new);
            }
            let mut mixer = Mixer {
                model: m,
                state,
                name: &attn,
                input: &input,
                output: None,
                prefixes: &mut saved[..keep],
            };
            // Both the router and the latent projection consume the shortcut
            // taken before the attention residual. Only the shared FFN waits.
            let early = match &shortcut {
                Some(x) if b.overlap_enabled() => {
                    let stage = std::time::Instant::now();
                    let routed = m.routed(b, &p, x, Some(&mut mixer))?;
                    b.record_stage("early", stage.elapsed().as_nanos() as u64);
                    Some(routed)
                }
                _ => None,
            };
            mixer.run(b)?;
            m.write(&mut streams, &a, mixer.output.as_ref().unwrap())?;
            if block.moe || block.dense.is_some() {
                let j = block.dense.unwrap_or(i);
                let f = format!("layers.{j}.ffn_connection");
                let input = m.read(
                    &streams,
                    &format!("{f}.reader"),
                    &format!("layers.{j}.ffn_norm"),
                )?;
                let stage = std::time::Instant::now();
                let y = match (shortcut, early) {
                    (_, Some(routed)) => m.shared(b, &p, &input, routed)?,
                    (Some(shortcut), None) => m.expert_batch(b, &p, &shortcut, &input)?,
                    (None, None) => m.dense_batch(b, j, &input)?,
                };
                b.record_stage(
                    if block.moe { "moe" } else { "ffn" },
                    stage.elapsed().as_nanos() as u64,
                );
                m.write(&mut streams, &f, &y)?;
            }
            if self.trace {
                let tail = &streams[0][x.len() - DIM..];
                eprintln!(
                    "layer={i} position={} norm={} first={:?}",
                    self.pos + x.len() / DIM - 1,
                    dot(tail, tail).sqrt(),
                    &tail[..4]
                );
            }
        }
        let y = m.read(&streams, "wide_residual_readout", "norm")?;
        if !y.iter().all(|v| v.is_finite()) {
            return Err("nonfinite hidden state".into());
        }
        self.pos += x.len() / DIM;
        self.poisoned = false;
        Ok(y)
    }
}

/// Independent draft head. Inputs pair the last main hidden state with
/// the next token. Never mutates the primary model's recurrent state.
#[derive(Default, Clone)]
pub struct Draft {
    attn: Attention,
}
impl Draft {
    /// Keep the true pending input but discard speculative attention rows.
    pub fn rewind(&mut self, len: usize) {
        self.attn.rewind(len);
    }

    /// Append the cache of the single MTP attention layer without computing
    /// its unused queries, output projection, routed experts or logits.
    pub fn prime(
        &mut self,
        m: &Checkpoint,
        b: &mut impl Backend,
        embedding: &[f32],
        previous: &[f32],
    ) -> Result<()> {
        let x = Self::paired(m, b, embedding, previous)?;
        let a = m.normalized(&x, "mtp_layers.0.attention_norm", DIM, EPS)?;
        let p = "mtp_layers.0.attention";
        let [k, v, ik] = m.projections(b, p, [("wk", 256), ("wv", 256), ("indexer.wk", D)], &a)?;
        let ik = m.layer_norm(&ik, &format!("{p}.indexer.k_norm"), D)?;
        self.attn.k.extend(k);
        self.attn.v.extend(v);
        self.attn.index.extend(ik);
        Ok(())
    }
    pub fn step(
        &mut self,
        m: &Checkpoint,
        b: &mut impl Backend,
        token: u32,
        previous: &[f32],
    ) -> Result<Vec<f32>> {
        if previous.len() != DIM {
            return Err("invalid MTP state".into());
        }
        self.step_embedding(m, b, &m.embedding(token)?, previous)
    }

    pub fn step_embedding(
        &mut self,
        m: &Checkpoint,
        b: &mut impl Backend,
        embedding: &[f32],
        previous: &[f32],
    ) -> Result<Vec<f32>> {
        if embedding.len() != DIM || previous.len() != DIM {
            return Err("invalid MTP pair".into());
        }
        self.batch(m, b, embedding, previous)
    }

    fn paired(
        m: &Checkpoint,
        b: &mut impl Backend,
        embedding: &[f32],
        previous: &[f32],
    ) -> Result<Vec<f32>> {
        if embedding.is_empty() || embedding.len() != previous.len() || embedding.len() % DIM != 0 {
            return Err("invalid MTP batch".into());
        }
        let e = m.normalized(embedding, "mtp_norm_e", DIM, EPS)?;
        let h = m.normalized(previous, "mtp_norm_h", DIM, EPS)?;
        let mut eh = Vec::with_capacity(e.len() * 2);
        for (a, z) in e.chunks_exact(DIM).zip(h.chunks_exact(DIM)) {
            eh.extend_from_slice(a);
            eh.extend_from_slice(z);
        }
        m.mm(b, "mtp_linear", DIM, 2 * DIM, &eh)
    }

    pub fn batch(
        &mut self,
        m: &Checkpoint,
        b: &mut impl Backend,
        embedding: &[f32],
        previous: &[f32],
    ) -> Result<Vec<f32>> {
        let x = Self::paired(m, b, embedding, previous)?;
        let p = "mtp_layers.0";
        let a = m.normalized(&x, &format!("{p}.attention_norm"), DIM, EPS)?;
        let mut y = self.attn.forward(m, b, &format!("{p}.attention"), &a)?;
        for (u, &v) in y.iter_mut().zip(&x) {
            *u += v;
        }
        let shared = m.normalized(&y, &format!("{p}.ffn_norm"), DIM, EPS)?;
        let routed = m.normalized(&x, &format!("{p}.shortcut_moe_pre_norm"), DIM, EPS)?;
        let delta = m.expert_batch(b, p, &routed, &shared)?;
        for (u, v) in y.iter_mut().zip(delta) {
            *u += v;
        }
        m.normalized(&y, "mtp_norm", DIM, EPS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dsa_ranking() {
        let mut keys = vec![0.; (TOP_K + 1) * D];
        for (j, key) in keys.chunks_exact_mut(D).enumerate() {
            key[0] = j as f32;
        }
        let mut q = vec![0.; D * 4];
        q[0] = 1.;
        q[D] = -2.;
        let ids = select_keys(&keys, &q, &[1., 3., 0., 0.], TOP_K);
        assert_eq!(ids, (1..=TOP_K).collect::<Vec<_>>());
    }
    #[test]
    fn stable_non_linearities() {
        assert_eq!(softplus(500.), 500.);
        assert_eq!(softplus(-500.), 0.);
        let mut scores = [500., 500., -500.];
        softmax(&mut scores);
        assert_eq!(scores, [0.5, 0.5, 0.]);
    }
}

#[cfg(test)]
mod hardware {
    use super::*;
    use crate::vk::{context::Gpu, nemochonk::Stream};
    use std::io::Write;

    // During checkpoint replication the first shard already holds the
    // complete first block and a few routed experts. Check every byte range
    // used by this probe. Production always requires a complete checkpoint.
    fn fixture(prefixes: &[&str]) -> Result<Checkpoint> {
        let dir = std::env::var("MODEL")?;
        let file = File::open(Path::new(&dir).join("consolidated-00001-of-00004.safetensors"))?;
        let map = unsafe { Mmap::map(&file)? };
        let end = 8 + u64::from_le_bytes(map[..8].try_into()?) as usize;
        let header: serde_json::Value = serde_json::from_slice(&map[8..end])?;
        let mut tensors = BTreeMap::new();
        for (name, t) in header.as_object().unwrap() {
            if !prefixes.iter().any(|prefix| name.starts_with(prefix)) {
                continue;
            }
            let [a, b]: [usize; 2] = serde_json::from_value(t["data_offsets"].clone())?;
            assert!(a <= b && end + b <= map.len());
            let dtype: Dtype = serde_json::from_value(t["dtype"].clone())?;
            let shape: Vec<usize> = serde_json::from_value(t["shape"].clone())?;
            assert_eq!(b - a, shape.iter().product::<usize>() * dtype.size());
            tensors.insert(
                name.clone(),
                Tensor {
                    shard: 0,
                    offset: end + a,
                    len: b - a,
                    dtype,
                    shape,
                },
            );
        }
        Ok(Checkpoint {
            shards: vec![map],
            tensors,
            blocks: blocks("M-")?,
        })
    }

    #[test]
    #[ignore = "requires White 2, the first native shard and a Vulkan GPU"]
    fn white2_first_block() -> Result<()> {
        let m = fixture(&["layers.0.", "layers.1.", "layers.12.experts.0."])?;
        let gpu = Gpu::open(Some("nvidia"), None)?;
        let mut stream = Stream::new(&gpu, &m, 1)?;
        let x = (0..4 * DIM)
            .map(|i| ((i * 37 + 7) % 251) as f32 / 128. - 1.)
            .collect::<Vec<_>>();
        let mut result = File::create(std::env::var("PROBE")?)?;
        let mut dump = |a: &[f32]| -> Result<()> {
            for f in a {
                result.write_all(&f.to_le_bytes())?;
            }
            Ok(())
        };
        let mut s = std::array::from_fn(|_| x.clone());
        let a = "layers.0.attention_connection";
        let input = m.read(&s, &format!("{a}.reader"), "layers.0.attention_norm")?;
        let y = Recurrent::new().forward(&m, &mut stream, "layers.0.attention", &input)?;
        dump(&y)?;
        let mut step = Recurrent::new();
        for (t, row) in input.chunks_exact(DIM).enumerate() {
            let z = step.forward(&m, &mut stream, "layers.0.attention", row)?;
            assert_eq!(z, y[t * DIM..(t + 1) * DIM]);
        }
        m.write(&mut s, a, &y)?;
        let input = m.read(&s, "layers.1.ffn_connection.reader", "layers.1.ffn_norm")?;
        let h = m.dense_batch(&mut stream, 1, &input)?;
        dump(&h)?;
        let up = m.expert("layers.12.experts.0.w1", HIDDEN, LATENT)?;
        let down = m.expert("layers.12.experts.0.w2", LATENT, HIDDEN)?;
        let mut y = stream.batch(up, &x[..4 * LATENT])?;
        activate(&mut y);
        let z = stream.batch(down, &y)?;
        dump(&z)?;
        assert_eq!(stream.batch(down, &y)?, z);
        assert_eq!(stream.stats.hits, 1);
        assert_eq!(stream.stats.misses, 2);
        eprintln!("{:?}", stream.stats);
        Ok(())
    }

    #[test]
    #[ignore = "requires White 2 and native layer 12"]
    fn white2_sparse_and_moe() -> Result<()> {
        let m = fixture(&["layers.12."])?;
        let gpu = Gpu::open(Some("nvidia"), None)?;
        let mut b = Stream::new(&gpu, &m, 64)?;
        let mut file = std::io::BufWriter::new(File::create_new(std::env::var("PROBE")?)?);
        let mut dump = |x: &[f32]| -> Result<()> {
            for f in x {
                file.write_all(&f.to_le_bytes())?;
            }
            Ok(())
        };
        let source = |len: usize, seed: usize| {
            (0..len)
                .map(|i| ((i * 37 + seed) % 10007) as f32 / 8192. - 0.5)
                .collect::<Vec<_>>()
        };
        let x = source(DIM * 4, 7);
        let mut a = Attention {
            k: source(TOP_K * 256, 11),
            v: source(TOP_K * 256, 23),
            index: source(TOP_K * D, 31),
            packed: None,
        };
        let mut single = a.clone();
        let p = "layers.12.attention";
        let y = a.forward(&m, &mut b, p, &x)?;
        dump(&y)?;
        let z = m.expert_batch(&mut b, "layers.12", &x, &y)?;
        dump(&z)?;
        for (t, row) in x.chunks_exact(DIM).enumerate() {
            let y1 = single.forward(&m, &mut b, p, row)?;
            assert_eq!(y1, y[t * DIM..(t + 1) * DIM]);
            let z1 = m.expert_batch(&mut b, "layers.12", row, &y1)?;
            assert_eq!(z1, z[t * DIM..(t + 1) * DIM]);
        }
        eprintln!("bf16 {:?}", b.stats);
        let mut compact = Attention {
            packed: Some(
                (0..TOP_K)
                    .map(|i| {
                        let part = |x: &[f32], j: usize| fp8::Group::from(&x[D * j..D * (j + 1)]);
                        [
                            part(&a.k, 2 * i),
                            part(&a.k, 2 * i + 1),
                            part(&a.v, 2 * i),
                            part(&a.v, 2 * i + 1),
                            part(&a.index, i),
                        ]
                    })
                    .collect(),
            ),
            ..Default::default()
        };
        let fy = compact.forward(&m, &mut b, p, &x)?;
        dump(&fy)?;
        let mut q = Stream::new(&gpu, &m, 64)?.with_mxfp8()?;
        let qy = Attention::default().forward(&m, &mut q, p, &x)?;
        dump(&qy)?;
        file.flush()?;
        Ok(())
    }
}
