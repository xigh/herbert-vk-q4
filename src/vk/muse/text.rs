use super::*;
const BATCH: u32 = 256;
const H_BYTES: u64 = H as u64 * 4;

struct Block {
    norms: [Buffer; 4],
    q: Linear,
    k: Linear,
    v: Linear,
    gate: Linear,
    o: Linear,
    up: Linear,
    ff_gate: Linear,
    down: Linear,
    keys: Buffer,
    values: Buffer,
    cap: u32,
}

pub struct Decoder<'a> {
    d: Device<'a>,
    embedding: std::borrow::Cow<'a, [u8]>,
    blocks: Vec<Block>,
    final_norm: Buffer,
    head: Vec<Linear>,
    x: Buffer,
    norm: Buffer,
    tmp: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    gate: Buffer,
    att: Buffer,
    ff_gate: Buffer,
    up: Buffer,
    logits: Buffer,
    capacity: u32,
    position: u32,
    probe: Option<Buffer>,
    last_rows: u32,
    timings: bool,
    kernel_timings: bool,
}
fn cache_len(i: u32, capacity: u32) -> u32 {
    // All keys of a block are stored before any query reads them.
    if local(i) {
        capacity.min(2048 + BATCH - 1)
    } else {
        capacity
    }
}
impl<'a> Decoder<'a> {
    pub fn new(gpu: &'a Gpu, cp: &'a Checkpoint, capacity: u32) -> Result<Self> {
        Self::with_kv(gpu, cp, capacity, false)
    }

    pub fn with_kv(gpu: &'a Gpu, cp: &'a Checkpoint, capacity: u32, kv_f32: bool) -> Result<Self> {
        if !cp.has_text() {
            return Err(HerbertError::ModelLoad("vision-only checkpoint".into()));
        }
        if !(1..=LIMIT).contains(&capacity) {
            return Err(HerbertError::Config("invalid context length".into()));
        }
        let storage = Storage::selected()?;
        if storage != Storage::Bf16 && cp.has_packed_weights() && cp.hybrid_counts().is_none() {
            return Err(HerbertError::Config(
                "MUSE_WEIGHTS=fp16 requires an unpacked BF16 checkpoint".into(),
            ));
        }
        let mut d = Device::with_storage(gpu, false, kv_f32, storage)?;
        if let Some((q4, q8)) = cp.hybrid_counts() {
            hybrid::install(&mut d)?;
            eprintln!("MUSE_AFFINE {q4} {q8}");
        }
        match std::env::var("MUSE_LAYOUT").as_deref() {
            Ok("block64") if cp.packed_layers() == 0 => d.enable_blocked()?,
            Ok("block64-par") if cp.packed_layers() == 0 => {
                d.enable_blocked()?;
                d.parallel_load = true;
            }
            Ok("joint64") if cp.packed_layers() == 0 => d.enable_joint()?,
            Ok("row") | Err(_) => {}
            _ => {
                return Err(HerbertError::Config(
                    "MUSE_LAYOUT must be row, block64, block64-par or joint64 (BF16 only)".into(),
                ))
            }
        }
        if let Ok(name) = std::env::var("MUSE_PREFILL") {
            d.select_prefill(&name)?;
        }
        let mut blocks = Vec::new();
        // Allocate the KV cache before placing the immutable matrices on the two APU heaps.
        let mut caches = Vec::new();
        for i in 0..52 {
            let cap = cache_len(i, capacity);
            let words = if kv_f32 { 256 } else { 128 };
            caches.push((d.scratch(cap, words)?, d.scratch(cap, words)?, cap));
        }
        let mut head = Vec::new();
        for chunk in cp
            .tensor("lm_head.weight")
            .0
            .chunks(VOCAB as usize * H as usize)
        {
            let prepared = d.load_words(chunk)?;
            head.push(Linear {
                w: d.upload(&prepared)?.into(),
                n: VOCAB / 2,
                k: H,
                b: None,
                q4: false,
            });
        }
        for (i, (keys, values, cap)) in caches.into_iter().enumerate() {
            let p = format!("{TEXT}.layers.{i}");
            let mut norm = |s: &str| d.weight(cp, &format!("{p}.{s}_layernorm.weight"));
            let norms = [
                norm("input")?,
                norm("post_attention")?,
                norm("pre_feedforward")?,
                norm("post_feedforward")?,
            ];
            let joined = d.flow.boost.filter(|v| v.stripe() != 0);
            let joint = d.joint;
            let mut proj = |s: &str, n, k| d.linear(cp, &format!("{p}.{s}_proj"), n, k, false);
            let (q, k, v, gate, o, ff_gate, up) = if joint {
                let [q, gate, k, v, ff_gate, up] = d.joint_matrices(cp, &p)?;
                let o = d.linear(cp, &format!("{p}.self_attn.o_proj"), H, 4096, false)?;
                (q, k, v, gate, o, ff_gate, up)
            } else if let Some(mode @ boost::Mode::Wide) = joined {
                let [q, gate, k, v] = boost::Mode::attention(&mut d, cp, &p)?;
                let o = d.linear(cp, &format!("{p}.self_attn.o_proj"), H, 4096, false)?;
                let (ff_gate, up) = mode.join(&mut d, cp, &p)?;
                (q, k, v, gate, o, ff_gate, up)
            } else if let Some(mode) = joined {
                let att = (
                    proj("self_attn.q", 4096, H)?,
                    proj("self_attn.k", 256, H)?,
                    proj("self_attn.v", 256, H)?,
                    proj("self_attn.gate", 4096, H)?,
                    proj("self_attn.o", H, 4096)?,
                );
                let (ff_gate, up) = mode.join(&mut d, cp, &p)?;
                (att.0, att.1, att.2, att.3, att.4, ff_gate, up)
            } else {
                (
                    proj("self_attn.q", 4096, H)?,
                    proj("self_attn.k", 256, H)?,
                    proj("self_attn.v", 256, H)?,
                    proj("self_attn.gate", 4096, H)?,
                    proj("self_attn.o", H, 4096)?,
                    proj("mlp.gate", FF, H)?,
                    proj("mlp.up", FF, H)?,
                )
            };
            blocks.push(Block {
                norms,
                keys,
                values,
                cap,
                q,
                k,
                v,
                gate,
                o,
                ff_gate,
                up,
                down: d.linear(cp, &format!("{p}.mlp.down_proj"), H, FF, false)?,
            });
        }
        eprintln!(
            "Muse Vulkan: {} MiB device + {} MiB host-visible",
            d.arena.device_bytes >> 20,
            d.arena.host_bytes >> 20
        );
        let embedding = d.load_words(cp.tensor(&format!("{TEXT}.embed_tokens.weight")).0)?;
        let final_norm = d.weight(cp, &format!("{TEXT}.norm.weight"))?;
        d.check_words(cp, false)?;
        Ok(Self {
            embedding,
            blocks,
            head,
            final_norm,
            x: d.scratch(BATCH, H)?,
            norm: d.scratch(BATCH, H)?,
            tmp: d.scratch(BATCH, H)?,
            q: d.scratch(
                BATCH,
                if d.joint || d.flow.wide {
                    panel::QKVG
                } else {
                    4096
                },
            )?,
            k: d.scratch(BATCH, 256)?,
            v: d.scratch(BATCH, 256)?,
            gate: d.scratch(BATCH, 4096)?,
            att: d.scratch(BATCH, 4096)?,
            ff_gate: d.scratch(BATCH, FF)?,
            up: d.scratch(BATCH, FF)?,
            logits: d.arena.alloc(gpu, VOCAB as u64 * 4, Place::Host)?,
            d,
            position: 0,
            probe: None,
            last_rows: 0,
            timings: false,
            kernel_timings: false,
            capacity,
        })
    }
    /// Select a text GEMM variant without reloading weights or reusing its KV state.
    pub fn set_prefill(&mut self, name: &str) -> Result<()> {
        let stripe = |mode: Option<boost::Mode>| {
            (
                mode.map_or(0, boost::Mode::stripe),
                mode == Some(boost::Mode::Wide),
            )
        };
        if stripe(self.d.flow.boost) != stripe(boost::Mode::parse(name)) {
            return Err(HerbertError::Config(
                "set MUSE_PREFILL before loading a different H48 layout".into(),
            ));
        }
        self.d.select_prefill(name)?;
        self.reset();
        Ok(())
    }
    pub fn reset(&mut self) {
        self.position = 0;
        self.last_rows = 0;
    }
    pub fn position(&self) -> u32 {
        self.position
    }
    /// Record per-operation GPU timings for separate diagnostic passes.
    pub fn set_timings(&mut self, enabled: bool) {
        self.timings = enabled;
    }
    /// Keep a separate timestamp per dispatched operation where the queue
    /// already has a dependency. Never serialize independent projections.
    pub fn set_kernel_timings(&mut self, enabled: bool) {
        self.kernel_timings = enabled;
    }
    /// Project the final normalized states of the most recent block, for KL
    /// evaluation only. All variants use the same FP32 reference GEMM here.
    /// Does not advance the cache or alter the logits used for generation.
    pub fn block_scores(&mut self) -> Result<Vec<f32>> {
        let rows = self.last_rows;
        if rows == 0 {
            return Err(HerbertError::Config("missing Muse forward pass".into()));
        }
        let width = VOCAB / 2;
        let out = match self.probe {
            Some(buf) => buf,
            None => {
                let buf =
                    self.d
                        .arena
                        .alloc(self.d.gpu, BATCH as u64 * width as u64 * 4, Place::Host)?;
                self.probe = Some(buf);
                buf
            }
        };
        let mut scores = vec![0.; (rows * VOCAB) as usize];
        for (i, p) in self.head.iter().enumerate() {
            let cb = self.d.gpu.begin(true)?;
            self.d.run(
                cb,
                "mm",
                &[self.norm.into(), p.w, p.w, out.into()],
                (width / 32, rows.div_ceil(32)),
                &[rows, width, H, 0, 0],
            );
            self.d.gpu.barrier_to_host(cb);
            self.d.finish(cb)?;
            let part = floats(self.d.arena.download(
                self.d.gpu,
                out,
                0,
                (rows * width * 4) as usize,
            )?);
            for (dst, src) in scores
                .chunks_exact_mut(VOCAB as usize)
                .zip(part.chunks_exact(width as usize))
            {
                dst[i * width as usize..][..width as usize].copy_from_slice(src);
            }
        }
        softcap(&mut scores)?;
        Ok(scores)
    }
    /// Features are in prompt order, one normalized H-wide vector per media token.
    pub fn forward(&mut self, ids: &[u32], features: &[f32]) -> Result<Vec<f32>> {
        self.last_rows = 0;
        let media = ids.iter().filter(|&&id| id == IMAGE || id == VIDEO).count();
        if ids.is_empty()
            || ids.len() > (self.capacity - self.position) as usize
            || ids.iter().any(|&id| id >= VOCAB)
            || media * H as usize != features.len()
        {
            return Err(HerbertError::Config(
                "invalid tokens, media count or context capacity".into(),
            ));
        }
        let mut visual = features.chunks_exact(H as usize);
        let mut pieces = ids.chunks(BATCH as usize).peekable();
        while let Some(piece) = pieces.next() {
            let mut input = Vec::with_capacity(piece.len() * H as usize);
            for &id in piece {
                if id == IMAGE || id == VIDEO {
                    input.extend_from_slice(visual.next().unwrap());
                } else {
                    let start = id as usize * H as usize * 2;
                    let row = &self.embedding[start..start + H as usize * 2];
                    let dst = input.len();
                    input.extend(row.chunks_exact(2).map(|p| self.d.storage.decode(p)));
                    let row = &mut input[dst..];
                    let inv = (row.iter().map(|x| x * x).sum::<f32>() / H as f32 + 1e-5)
                        .sqrt()
                        .recip();
                    for x in row {
                        *x *= inv;
                    }
                }
            }
            self.d.arena.upload(self.d.gpu, self.x, 0, bytes(&input))?;
            self.block(piece.len() as u32, pieces.peek().is_none())?;
            self.position += piece.len() as u32;
        }
        let mut scores = floats(self.d.arena.download(
            self.d.gpu,
            self.logits,
            0,
            VOCAB as usize * 4,
        )?);
        softcap(&mut scores)?;
        self.last_rows = (ids.len() as u32 - 1) % BATCH + 1;
        Ok(scores)
    }
    fn block(&self, m: u32, last: bool) -> Result<()> {
        let d = &self.d;
        let packed = d
            .tile
            .filter(|t| {
                t.fused()
                    && m > 1
                    && (d.flow.boost.is_some() || self.blocks.iter().all(|b| !b.up.q4))
            })
            .and(d.packed_x);
        let flow = if packed.is_some() && self.position == 0 {
            d.flow
        } else if packed.is_some() && d.joint {
            // Later blocks use the paired matrices but retain ring attention.
            flow::Flow {
                pair: true,
                wide: d.flow.wide,
                stream: d.flow.stream,
                early: d.flow.early,
                lds: d.flow.lds,
                dual: d.flow.dual,
                mlp: d.flow.mlp,
                tiles: d.flow.tiles,
                ..Default::default()
            }
        } else {
            flow::Flow::default()
        };
        // A whole 201-token prefill in a single submission exceeds the
        // compute queue timeout on the 780M. Keep the one-submit variant
        // available on devices with a longer watchdog.
        let chunk = if std::env::var_os("MUSE_SINGLE_SUBMIT").is_some() {
            self.blocks.len()
        } else if m == 1 || flow.joined {
            8
        } else {
            2
        };
        let mut cb = d.gpu.begin(true)?;
        let detail = self.kernel_timings;
        let mut timer = timing::Timings::begin(d.gpu, cb, self.timings || detail)?;
        let isolated = detail && std::env::var_os("MUSE_KERNEL_ISOLATE").is_some();
        let mut boundary = |cb: &mut vk::CommandBuffer, label: &'static str| -> Result<()> {
            timer.mark(*cb, label);
            // Diagnostic cross-check: fence the dispatch before the next one.
            // Bracket the host wait separately so it is never charged to a kernel.
            if isolated && label != "queue" && label != "lm_second" {
                d.finish(*cb)?;
                *cb = d.gpu.begin(true)?;
                timer.mark(*cb, "resume");
            }
            Ok(())
        };
        // The tiled projections can consume the FP16 result directly from
        // the producing operation. Never use these buffers for single-token decode.
        let packed_att = packed.filter(|_| d.tile.unwrap().for_projection(4096, H).fused());
        let packed_output =
            packed_att.filter(|_| d.tile.unwrap().fused_attention() || flow.inline_o);
        let full_kv = packed_att.is_some() && !d.tile.unwrap().for_projection(256, H).fused();
        let normalized = |cb, weights: Buffer, output: Option<Buffer>, retain: bool| {
            if let Some(a) = output {
                d.run(
                    cb,
                    "norm_packed",
                    &[
                        self.x.into(),
                        weights.into(),
                        weights.into(),
                        self.norm.into(),
                        a.into(),
                    ],
                    (m, 1),
                    &[H, retain as u32],
                );
            } else {
                d.norm(cb, m, H, 1, self.x, weights, weights, self.norm);
            }
        };
        let project =
            |cb, p: &Linear, raw: Buffer, ready: Option<Buffer>, y: Buffer, defer: bool| {
                if let Some(a) = ready {
                    if let Some(mode) = d.flow.boost {
                        mode.project(d, cb, a, p, None, y, defer);
                        return;
                    }
                    // Inactive rows of a partial tile never contribute to active rows.
                    let (name, grid) = d
                        .tile
                        .unwrap()
                        .dispatch(m, p.n, p.k, &y.into())
                        .expect("Muse full decoder scratch");
                    if p.n == H && !defer {
                        let split = match p.k {
                            FF => flow.tiles.down,
                            4096 => flow.tiles.out,
                            _ => None,
                        };
                        if let Some(plan) = split {
                            plan.dispatch(d, cb, &[a.into(), p.w, p.w, y.into()], [m, p.n, p.k]);
                            return;
                        }
                    }
                    let name = if p.n == H && p.k == FF && flow.stream {
                        flow.mlp.map_or_else(|| flow.out_kernel(), |(_, down)| down)
                    } else if flow.stream && p.n == H {
                        flow.out_kernel()
                    } else {
                        name
                    };
                    d.run_independent(
                        cb,
                        name,
                        &[a.into(), p.w, p.w, y.into()],
                        grid,
                        &[m, p.n, p.k],
                    );
                    if !defer {
                        d.gpu.barrier(cb);
                    }
                } else {
                    p.apply(d, cb, m, raw, y, false);
                }
            };
        for (i, b) in self.blocks.iter().enumerate() {
            if i != 0 && i % chunk == 0 {
                d.finish(cb)?;
                cb = d.gpu.begin(true)?;
                boundary(&mut cb, "queue")?;
            }
            let params = [self.position, b.cap, local(i as u32) as u32, 0];
            if !flow.joined || i == 0 {
                normalized(cb, b.norms[0], packed_att, full_kv);
                if detail {
                    boundary(
                        &mut cb,
                        if packed_att.is_some() {
                            "norm_packed"
                        } else {
                            "norm_input"
                        },
                    )?;
                }
            }
            if !detail {
                boundary(&mut cb, "norm")?;
            }
            // All four projections read the same normalized input. Their
            // destinations are disjoint and the final dispatch fences all four.
            let [query, gate, key, value] = if flow.wide {
                let mut weights = b.q.w;
                let affine = flow.boost == Some(boost::Mode::Wide);
                weights.size = if affine {
                    u64::from(panel::QKVG * H / 32 * 36)
                } else {
                    u64::from(panel::QKVG * H * 2)
                };
                let args = [packed_att.unwrap().into(), weights, weights, self.q.into()];
                if let Some(split) = flow.tiles.wide {
                    split.dispatch(d, cb, &args, [m, panel::QKVG, H]);
                } else {
                    d.run(
                        cb,
                        if affine {
                            "bw8"
                        } else if flow.dual {
                            "dual_wide"
                        } else if flow.lds {
                            "lds_wide"
                        } else if flow.early {
                            "early_wide"
                        } else if flow.stream {
                            "stream_wide"
                        } else {
                            "qkvg_joint"
                        },
                        &args,
                        (1, panel::QKVG / 128),
                        &[m, panel::QKVG, H],
                    );
                }
                let view = |start: u64, width: u64| Range::part(self.q, start * 1024, width * 1024);
                [
                    view(0, 4096),
                    view(4096, 4096),
                    view(8192, 256),
                    view(8448, 256),
                ]
            } else {
                for (p, y, defer, label) in [
                    (&b.q, self.q, flow.batch, "q"),
                    (&b.k, self.k, flow.batch, "k"),
                    (&b.v, self.v, flow.batch, "v"),
                    (&b.gate, self.gate, false, "att_gate"),
                ] {
                    project(
                        cb,
                        p,
                        self.norm,
                        packed_att.filter(|_| !full_kv || p.n != 256),
                        y,
                        defer,
                    );
                    if detail && !flow.batch {
                        boundary(&mut cb, label)?;
                    }
                }
                [
                    self.q.into(),
                    self.gate.into(),
                    self.k.into(),
                    self.v.into(),
                ]
            };
            if !detail || flow.wide || flow.batch {
                boundary(&mut cb, "qkvg")?;
            }
            d.run(
                cb,
                if flow.gqa.is_some() {
                    "kv_only"
                } else {
                    "heads"
                },
                &[query, key, value, b.keys.into(), b.values.into()],
                (if flow.gqa.is_some() { 2 } else { 34 }, m),
                &params,
            );
            boundary(
                &mut cb,
                if !detail {
                    "heads"
                } else if params[2] != 0 {
                    "heads_local"
                } else {
                    "heads_global"
                },
            )?;
            let (attention, group) = flow.gqa.unwrap_or((
                if packed_output.is_some() {
                    "attention_packed"
                } else {
                    "attention"
                },
                1,
            ));
            d.attention_kernel(
                attention,
                &mut cb,
                &[
                    query,
                    b.keys.into(),
                    b.values.into(),
                    gate,
                    packed_output.unwrap_or(self.att).into(),
                ],
                32 / group,
                m,
                params,
            )?;
            boundary(
                &mut cb,
                if !detail {
                    "attention"
                } else if params[2] != 0 {
                    "attention_local"
                } else {
                    "attention_global"
                },
            )?;
            project(cb, &b.o, self.att, packed_output, self.tmp, false);
            boundary(&mut cb, "o")?;
            if flow.joined {
                d.residual(
                    cb,
                    m,
                    self.tmp,
                    b.norms[1],
                    b.norms[2],
                    self.x,
                    packed.unwrap(),
                );
            } else {
                d.norm(cb, m, H, 2, self.tmp, b.norms[1], b.norms[1], self.x);
                if detail {
                    boundary(&mut cb, "norm_post_att")?;
                }
                normalized(cb, b.norms[2], packed, false);
            }
            boundary(
                &mut cb,
                if !detail {
                    "norm"
                } else if flow.joined {
                    "residual_att"
                } else {
                    "norm_pre_ff"
                },
            )?;
            let down_input = if let (Some(mode), Some(a)) = (
                d.flow
                    .boost
                    .filter(|v| v.fused() && (v.stripe() != 0 || b.ff_gate.w.size == b.up.w.size)),
                packed,
            ) {
                mode.project(d, cb, a, &b.ff_gate, Some(&b.up), self.ff_gate, false);
                boundary(&mut cb, "gate_up_swiglu")?;
                Some(self.ff_gate)
            } else if flow.pair {
                d.gate_up(cb, m, packed.unwrap(), b.ff_gate.w, b.up.w, self.ff_gate);
                boundary(&mut cb, "gate_up_swiglu")?;
                Some(self.ff_gate)
            } else {
                project(cb, &b.ff_gate, self.norm, packed, self.ff_gate, flow.batch);
                if !flow.batch {
                    boundary(&mut cb, "gate")?;
                }
                project(cb, &b.up, self.norm, packed, self.up, false);
                boundary(&mut cb, if flow.batch { "gate_up" } else { "up" })?;
                if let Some(a) = packed {
                    d.run(
                        cb,
                        "swiglu_packed",
                        &[self.ff_gate.into(), a.into(), self.up.into()],
                        (FF / 2, 1),
                        &[m, FF, 64],
                    );
                } else {
                    d.element(cb, m, FF, 0, self.ff_gate, self.up, 0);
                }
                boundary(&mut cb, "swiglu")?;
                packed
            };
            project(cb, &b.down, self.ff_gate, down_input, self.tmp, false);
            boundary(&mut cb, "down")?;
            if flow.joined && i + 1 < self.blocks.len() {
                d.down_residual(
                    cb,
                    m,
                    self.tmp,
                    b.norms[3],
                    self.blocks[i + 1].norms[0],
                    self.x,
                    packed.unwrap(),
                );
            } else {
                d.norm(cb, m, H, 2, self.tmp, b.norms[3], b.norms[3], self.x);
            }
            boundary(
                &mut cb,
                if !detail {
                    "norm"
                } else if flow.joined && i + 1 < self.blocks.len() {
                    "residual_ff"
                } else {
                    "norm_post_ff"
                },
            )?;
        }
        if last {
            d.norm(
                cb,
                m,
                H,
                3,
                self.x,
                self.final_norm,
                self.final_norm,
                self.norm,
            );
            if detail {
                boundary(&mut cb, "norm_final")?;
            }
            for (i, p) in self.head.iter().enumerate() {
                let size = p.n as u64 * 4;
                p.apply(
                    d,
                    cb,
                    1,
                    Range::part(self.norm, (m as u64 - 1) * H_BYTES, H_BYTES),
                    Range::part(self.logits, i as u64 * size, size),
                    false,
                );
                if detail {
                    boundary(&mut cb, if i == 0 { "lm_first" } else { "lm_second" })?;
                }
            }
        }
        if !detail {
            boundary(&mut cb, "lm_head")?;
        }
        d.gpu.barrier_to_host(cb);
        d.finish(cb)?;
        timer.log(m, detail.then_some(self.position))?;
        d.gpu.check()
    }
}

fn softcap(scores: &mut [f32]) -> Result<()> {
    for x in scores.iter_mut() {
        *x = 20. * (*x * 0.19611613 / 20.).tanh();
    }
    if scores.iter().any(|x| !x.is_finite())
        || scores
            .chunks_exact(VOCAB as usize)
            .any(|s| s.iter().all(|&x| x == 0.))
    {
        return Err(HerbertError::Backend(
            "invalid Muse logits, check Vulkan device status".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
#[path = "paired.rs"]
mod paired;

#[cfg(test)]
#[path = "sensitivity.rs"]
mod sensitivity;
