//! Qwen4's MTP on the Vulkan engine (`bench/qwen4/MTP.md`, « Portage dans herbert-vk-q4 »): the verification of `n` rows
//! (known tokens, then drafts) in one submission, each row with the decode step's kernels and its own activations, so that
//! every row has the bits of a step alone.
//!
//! The `n` copies of the decode step's operations are interleaved operation by operation: the copies of an operation run
//! side by side (no barrier between them, they read the same weights), one barrier after the last; the operations that
//! write a state shared by the rows in place (the DeltaNet's recurrence and conv, the PLE's conv) keep the rows' order with
//! a barrier between them. The attention's K/V is written at each row's position; row `r + 1` reads row `r`'s, written by
//! an earlier operation.

use super::*;

/// The verification's rows and their command buffers (`cbs[n - 1]`: the first `n` rows); with the MTP layer, its step.
pub(super) struct Mtp {
    pub rows: Vec<Acts>,
    pub cbs: Vec<vk::CommandBuffer>,
    /// The greedy token of each row of the last verification.
    pub argmax: Vec<u32>,
    /// Each row's streams after its last injection (the MTP's `H` of that row).
    pub streams: Vec<Buffer>,
    /// Zeros as wide as a row's `dn` (the MTP's first injection's logits).
    pub zeros: Buffer,
    /// The MTP layer's activations, its input streams (`H` copied in, f32 `[hc][hidden]`), its step, and the row whose `H` waits
    /// for its next token (`pending`: its position; its `H` in `pend`).
    pub ma: Option<Acts>,
    pub h: Buffer,
    pub pend: Buffer,
    pub cb_mtp: vk::CommandBuffer,
    /// The MTP's step reading its `H` straight from a buffer (the verification's rows' streams, `pend`), by its handle.
    pub cb_from: Vec<(vk::Buffer, vk::CommandBuffer)>,
    /// `mtp.keep`: the states after the first of 2 rows copied back (null when off).
    pub cb_keep: vk::CommandBuffer,
    pub pending: Option<usize>,
    /// The engine's own decode step's streams after its last injection.
    pub main_streams: Buffer,
    pub stats: MtpStats,
    /// The block form over a prompt's rows (`mtp.block`): their streams `H` (`[rows][hc·h]` f32), the state of its
    /// `fc_hidden` GEMM (host, `hc ·` rows), zeros as wide as a block's `dn`.
    pub hb: Buffer,
    pub st4: Buffer,
    pub zrows: Buffer,
    pub block: bool,
    /// The rows' modules by (pipeline, rows), the side buffer of `mtp.keep`: to record the verification again (a lane).
    pub multi: std::collections::HashMap<(usize, usize), usize>,
    pub keep: Option<Buffer>,
    /// The position of the last decode step ([`Engine::step`]), its streams in `main_streams`: drafts can start from it.
    pub step_pos: Option<usize>,
    /// The ordinary decode step's time (seconds), measured once at the load: [`Engine::generate_adaptive`].
    pub dec_step: Option<f64>,
    /// The snapshot slot the verification rolls back from.
    pub slot: Option<usize>,
    /// `HERBERT_VK_MTP_PROF=1`: the MTP's step timed per operation; `=R` (2 or more): the verification of R rows.
    pub prof: Option<(super::Profile, u32)>,
}

/// The counts of [`Engine::generate_mtp`].
#[derive(Clone, Debug, Default)]
pub struct MtpStats {
    pub cycles: usize,
    pub proposed: usize,
    pub accepted: usize,
    pub rollbacks: usize,
    pub verify_s: f64,
    pub mtp_s: f64,
    pub prompt_mtp_s: f64,
    /// The verification's n-gram rows (the host's reads of the table).
    pub feed_s: f64,
}

impl Mtp {
    pub fn free(self, gpu: &Gpu) {
        for cb in self.cbs.into_iter().chain(std::iter::once(self.cb_mtp)).chain(self.cb_from.into_iter().map(|x| x.1)).chain(std::iter::once(self.cb_keep)) {
            if cb != vk::CommandBuffer::null() {
                gpu.free(cb);
            }
        }
    }
}

impl Engine {
    /// A row of the verification: the decode's activations allocated again (same sizes), the others shared with the engine's.
    fn mtp_row_acts(&mut self) -> Result<Acts> {
        let gpu = &self.gpu;
        let arena = &mut self.arena;
        let mut dev = |b: Buffer| arena.alloc(gpu, b.size, Place::Device);
        let mut a = self.a;
        a.state = dev(a.state)?;
        a.x = dev(a.x)?;
        a.xn = dev(a.xn)?;
        a.qkv = dev(a.qkv)?;
        a.scores = dev(a.scores)?;
        a.attn_out = dev(a.attn_out)?;
        a.sdpa_partial = dev(a.sdpa_partial)?;
        a.gu = dev(a.gu)?;
        a.h = dev(a.h)?;
        a.proj = dev(a.proj)?;
        a.gates = dev(a.gates)?;
        a.dn_out = dev(a.dn_out)?;
        a.dn_y = dev(a.dn_y)?;
        a.logits = dev(a.logits)?;
        a.partial = dev(a.partial)?;
        if let Some(mut m) = a.moe {
            m.scores = dev(m.scores)?;
            m.route = dev(m.route)?;
            m.egu = dev(m.egu)?;
            m.ey = dev(m.ey)?;
            m.esum = dev(m.esum)?;
            m.sout = dev(m.sout)?;
            a.moe = Some(m);
        }
        if let Some(mut q) = a.q4 {
            q.hx = dev(q.hx)?;
            q.hn = dev(q.hn)?;
            q.y1 = dev(q.y1)?;
            q.dn = dev(q.dn)?;
            q.u = dev(q.u)?;
            q.up = dev(q.up)?;
            q.kv = dev(q.kv)?;
            q.hx2 = dev(q.hx2)?;
            q.eh = dev(q.eh)?;
            q.iqk = dev(q.iqk)?;
            q.ple_e = arena.alloc(gpu, q.ple_e.size, Place::Host)?;
            a.q4 = Some(q);
        }
        a.io = arena.alloc(gpu, 16, Place::Host)?;
        a.logits_host = arena.alloc(gpu, a.logits_host.size, Place::Host)?;
        Ok(a)
    }

    /// The pipelines whose dispatch writes a state the rows share in place: their copies keep the rows' order.
    fn mtp_sequential_pipes(&self) -> std::collections::HashSet<usize> {
        let mut s = std::collections::HashSet::new();
        // `[proj, conv, l2, rec, gated norm, out]`: the conv's state shifted in place, the recurrence's updated in place.
        if let Some([_, p_conv, _, p_rec, _, _]) = self.kd.delta {
            s.insert(p_conv);
            s.insert(p_rec);
        }
        if let Some(k4) = self.kd.q4 {
            s.insert(k4.ple);
            if k4.dn_cl != usize::MAX {
                s.insert(k4.dn_cl);
            }
        }
        // Qwen4's QSA: the compressed keys and the tail of the incomplete group, states the rows extend in order.
        if let Some(qs) = &self.qsa {
            s.insert(qs.keys);
            s.insert(qs.tail);
        }
        s
    }

    /// The operations of `lists` (one decode step per row, the same pipelines in the same order) interleaved: see the module.
    /// `keep`: the side buffer the states written in place (the engine's `delta_states`, at their offsets in it) are copied
    /// into after the first row's operations that write them: the state after that row, for [`Engine::mtp_keep_first`].
    fn mtp_interleave(&self, lists: &[Vec<Op>], multi: &std::collections::HashMap<(usize, usize), usize>, keep: Option<Buffer>) -> Vec<Op> {
        let n = lists[0].len();
        for l in lists {
            assert_eq!(l.len(), n, "the rows' decode steps differ");
        }
        let seq = self.mtp_sequential_pipes();
        let pipe_of = |op: &Op| match op {
            Op::Dispatch { pipe, .. } | Op::Free { pipe, .. } => Some(*pipe),
            _ => None,
        };
        let free = |op: &Op| match op {
            Op::Dispatch { pipe, ranges, groups } | Op::Free { pipe, ranges, groups } => Op::Free { pipe: *pipe, ranges: ranges.clone(), groups: *groups },
            other => other.clone(),
        };
        let dispatch = |op: &Op| match op {
            Op::Dispatch { pipe, ranges, groups } | Op::Free { pipe, ranges, groups } => Op::Dispatch { pipe: *pipe, ranges: ranges.clone(), groups: *groups },
            other => other.clone(),
        };
        let mut out = Vec::with_capacity(n * lists.len());
        let mut i = 0;
        while i < n {
            for l in lists {
                assert_eq!(pipe_of(&l[i]), pipe_of(&lists[0][i]), "the rows' decode steps differ at operation {i}");
            }
            if pipe_of(&lists[0][i]).is_none() {
                for l in lists {
                    out.push(l[i].clone());
                }
                i += 1;
                continue;
            }
            // The group: free dispatches up to the next one followed by a barrier.
            let mut j = i;
            while j < n && matches!(lists[0][j], Op::Free { .. }) {
                j += 1;
            }
            assert!(j < n && matches!(lists[0][j], Op::Dispatch { .. }), "a free dispatch ends the step");
            let ordered = (i..=j).any(|t| pipe_of(&lists[0][t]).is_some_and(|p| seq.contains(&p)));
            if ordered && lists.len() == 2 && std::env::var_os("HERBERT_VK_MTP_LIST").is_some() {
                let names: Vec<&str> = (i..=j).filter_map(|t| pipe_of(&lists[0][t])).map(|p| self.pipes[p].name.as_str()).collect();
                eprintln!("[mtp] ordered group: {names:?}");
            }
            if ordered {
                for (r, l) in lists.iter().enumerate() {
                    for op in &l[i..=j] {
                        out.push(op.clone());
                    }
                    if let (0, Some(kb), true) = (r, keep, lists.len() > 1) {
                        // The states this group writes, after the first row.
                        let mut copies = Vec::new();
                        let mut at = 0u64;
                        for b in &self.delta_states {
                            let hit = l[i..=j].iter().any(|op| match op {
                                Op::Dispatch { ranges, .. } | Op::Free { ranges, .. } => ranges.iter().any(|x| x.buf == b.buf),
                                _ => false,
                            });
                            if hit {
                                copies.push((b.buf, kb.buf, vk::BufferCopy { src_offset: 0, dst_offset: at, size: b.size }));
                            }
                            at += b.size;
                        }
                        if !copies.is_empty() {
                            out.push(Op::Stage { copies });
                        }
                    }
                }
            } else {
                // Each operation's rows: one dispatch of its rows' module when there is one (the same groups), else one a row.
                for t in i..=j {
                    let p = pipe_of(&lists[0][t]).expect("a dispatch");
                    let parts: Vec<(&Vec<Range>, u32)> = lists
                        .iter()
                        .map(|l| match &l[t] {
                            Op::Dispatch { ranges, groups, .. } | Op::Free { ranges, groups, .. } => (ranges, *groups),
                            _ => unreachable!(),
                        })
                        .collect();
                    match multi.get(&(p, lists.len())) {
                        Some(&mp) if lists.len() > 1 && parts.iter().all(|x| x.1 == parts[0].1) => {
                            let ranges: Vec<Range> = parts.iter().flat_map(|x| x.0.iter().copied()).collect();
                            out.push(Op::Free { pipe: mp, ranges, groups: parts[0].1 });
                        }
                        _ => {
                            for l in lists {
                                out.push(free(&l[t]));
                            }
                        }
                    }
                }
                let last = out.pop().expect("an operation");
                out.push(dispatch(&last));
            }
            i = j + 1;
        }
        out
    }

    /// Mount the verification of up to `rows` rows (`HERBERT_VK_VERIFY`, the MTP): the rows' activations and a command
    /// buffer for each count of rows.
    pub fn mtp_verify_setup(&mut self, rows: usize) -> Result<()> {
        if self.config.qwen4.is_none() || self.stream.is_some() || rows == 0 {
            return Err(HerbertError::Backend("the MTP's verification: Qwen4, all layers on the device, at least one row".into()));
        }
        if let Some(m) = self.mtp.take() {
            m.free(&self.gpu);
        }
        let mut acts = Vec::with_capacity(rows);
        for _ in 0..rows {
            acts.push(self.mtp_row_acts()?);
        }
        let full: Vec<(Vec<Op>, Buffer)> = acts.iter().map(|a| self.decode_ops_qwen4_full(a, true, false, None)).collect();
        let streams: Vec<Buffer> = full.iter().map(|f| f.1).collect();
        let lists: Vec<Vec<Op>> = full.into_iter().map(|f| f.0).collect();
        // `mtp.rows` (default 1): the matvecs over the rows in one dispatch each ([`kn::matvec_rows`]).
        let mut multi = std::collections::HashMap::new();
        if self.tuning.mtp_rows != 0 {
            let used: std::collections::BTreeSet<usize> = lists[0]
                .iter()
                .filter_map(|op| match op {
                    Op::Dispatch { pipe, .. } | Op::Free { pipe, .. } => Some(*pipe),
                    _ => None,
                })
                .collect();
            for p in used {
                for n in 2..=rows as u32 {
                    if let Some(e) = crate::vk::kernels::matvec_rows(&self.pipes[p].name, n, 32, self.tuning.mtp_share) {
                        let pl = crate::vk::pipeline::Pipeline::new(&self.gpu, &e)?;
                        self.pipes.push(pl);
                        multi.insert((p, n as usize), self.pipes.len() - 1);
                    } else if n == 2 && std::env::var_os("HERBERT_VK_MTP_LIST").is_some() {
                        eprintln!("[mtp] one a row: {}", self.pipes[p].name);
                    }
                }
            }
            eprintln!("[mtp] {} matvecs over the rows in one dispatch", multi.len());
        }
        let prof_mode: u32 = std::env::var("HERBERT_VK_MTP_PROF").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        // `mtp.keep` (default 1): the 2 rows' verification keeps the states after its first row, a rejected draft's rollback.
        let (keep, cb_keep) = if self.tuning.mtp_keep != 0 && rows >= 2 && !self.delta_states.is_empty() {
            let total: u64 = self.delta_states.iter().map(|b| b.size).sum();
            let kb = self.arena.alloc(&self.gpu, total, Place::Device)?;
            let mut copies = Vec::new();
            let mut at = 0u64;
            for b in &self.delta_states {
                copies.push((kb.buf, b.buf, vk::BufferCopy { src_offset: at, dst_offset: 0, size: b.size }));
                at += b.size;
            }
            (Some(kb), self.record(&[Op::Stage { copies }], true, None, 0, true, None)?)
        } else {
            (None, vk::CommandBuffer::null())
        };
        let mut prof = None;
        let mut cbs = Vec::with_capacity(rows);
        for n in 1..=rows {
            let ops = self.mtp_interleave(&lists[..n], &multi, if n == 2 { keep } else { None });
            if prof_mode >= 2 && n == prof_mode as usize {
                let names: Vec<String> = ops.iter().map(|op| self.op_name(op)).collect();
                let label = match n {
                    2 => "verify 2",
                    3 => "verify 3",
                    4 => "verify 4",
                    _ => "verify R",
                };
                let top_k = self.config.moe.map_or(0, |m| m.top_k);
                let p = super::Profile { top_k, ..super::Profile::new(&self.gpu, label, names)? };
                cbs.push(self.record(&ops, true, Some(p.pool), 0, true, None)?);
                prof = Some((p, n as u32));
            } else {
                cbs.push(self.record(&ops, true, None, 0, true, None)?);
            }
        }
        let main_streams = self.decode_ops_qwen4_full(&self.a, false, false, None).1;
        let dn = self.a.q4.expect("Qwen4's activations").dn;
        let zeros = self.arena.alloc(&self.gpu, dn.size, Place::Device)?;
        self.arena.zero(&self.gpu, zeros)?;
        // One row's streams (`hx` holds a block's rows).
        let hh = self.config.qwen4.as_ref().map_or(0, |q| (q.hc * self.config.hidden_size * 4) as u64);
        let (h, pend) = (self.arena.alloc(&self.gpu, hh, Place::Device)?, self.arena.alloc(&self.gpu, hh, Place::Device)?);
        let ma = if self.mtp_w.is_some() { Some(self.mtp_row_acts()?) } else { None };
        let hd = self.config.hidden_size as u32;
        let block_ok = ma.is_some() && self.tuning.mtp_block != 0 && self.kp.as_ref().is_some_and(|kp| [Out::F32, Out::Bf16].iter().all(|&o| kp.cq.iter().any(|e| e.0 == (hd, hd, o))));
        let a4 = self.a.q4.expect("Qwen4's activations");
        let (hb, st4, zrows) = if block_ok {
            let z = self.arena.alloc(&self.gpu, a4.dn.size, Place::Device)?;
            self.arena.zero(&self.gpu, z)?;
            (self.arena.alloc(&self.gpu, a4.hx.size, Place::Device)?, self.arena.alloc(&self.gpu, self.a.state.size.max(16), Place::Host)?, z)
        } else {
            (zeros, zeros, zeros)
        };
        let prof_keep = prof;
        let mut prof = None;
        self.mtp = Some(Mtp { rows: acts, cbs, argmax: vec![0; rows], streams, zeros, ma, h, pend, cb_mtp: vk::CommandBuffer::null(), cb_from: Vec::new(), cb_keep, pending: None, main_streams, stats: MtpStats::default(), slot: None, prof: None, hb, st4, zrows, block: block_ok, multi, keep, step_pos: None, dec_step: None });
        if let Some(ma) = ma {
            let ops = self.decode_ops_qwen4_full(&ma, true, false, Some(h)).0;
            let cb = self.record(&ops, true, None, 0, true, None)?;
            self.mtp.as_mut().expect("mtp").cb_mtp = cb;
            if prof_mode == 1 {
                let names: Vec<String> = ops.iter().map(|op| self.op_name(op)).collect();
                prof = Some((super::Profile::new(&self.gpu, "mtp step", names)?, 1));
            }
            // `mtp.direct` (default 1): a step for each buffer the MTP's `H` is read from at offset 0, no copy before it.
            if self.tuning.mtp_direct != 0 {
                let mut srcs = self.mtp.as_ref().expect("mtp").streams.clone();
                srcs.push(pend);
                let mut from = Vec::new();
                for b in srcs {
                    let ops = self.decode_ops_qwen4_full(&ma, true, false, Some(Buffer { size: hh, ..b })).0;
                    let pool = prof.as_ref().filter(|p| p.1 == 1).map(|p| p.0.pool);
                    from.push((b.buf, self.record(&ops, true, pool, 0, true, None)?));
                }
                self.mtp.as_mut().expect("mtp").cb_from = from;
            }
        }
        self.mtp.as_mut().expect("mtp").prof = prof_keep.or(prof);
        Ok(())
    }

    /// The verification's command buffers recorded again (the lane's caches changed: [`Engine::set_lane`]); the pending row
    /// dropped (its streams were the other lane's).
    pub(super) fn mtp_rerecord(&mut self) -> Result<()> {
        let Some(m) = self.mtp.as_mut() else { return Ok(()) };
        m.pending = None;
        m.step_pos = None;
        let (acts, multi, keep) = (m.rows.clone(), m.multi.clone(), m.keep);
        let old = std::mem::take(&mut m.cbs);
        for cb in old {
            if cb != vk::CommandBuffer::null() {
                self.gpu.free(cb);
            }
        }
        let lists: Vec<Vec<Op>> = acts.iter().map(|a| self.decode_ops_qwen4_full(a, true, false, None).0).collect();
        let mut cbs = Vec::with_capacity(acts.len());
        for n in 1..=acts.len() {
            let ops = self.mtp_interleave(&lists[..n], &multi, if n == 2 { keep } else { None });
            cbs.push(self.record(&ops, true, None, 0, true, None)?);
        }
        self.mtp.as_mut().expect("mtp").cbs = cbs;
        Ok(())
    }

    /// Forget the row the MTP waits on (a reset, a snapshot restored: the next prefill starts without it).
    pub(super) fn mtp_forget(&mut self) {
        if let Some(m) = self.mtp.as_mut() {
            m.pending = None;
            m.step_pos = None;
        }
    }

    /// Whether Qwen4's MTP is mounted (`mtp.draft` > 0).
    pub fn mtp_on(&self) -> bool {
        self.mtp.as_ref().is_some_and(|m| m.ma.is_some())
    }

    /// The report of `HERBERT_VK_MTP_PROF`.
    pub fn mtp_profile_report(&self) -> Option<String> {
        self.mtp.as_ref()?.prof.as_ref().map(|p| p.0.report())
    }

    /// Rows of the mounted verification.
    pub fn mtp_verify_width(&self) -> usize {
        self.mtp.as_ref().map_or(0, |m| m.rows.len())
    }

    /// Feed `tokens` (at most the mounted rows) at the next positions in one submission; the greedy token after each.
    pub fn mtp_verify(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        let n = tokens.len();
        let width = self.mtp_verify_width();
        if n == 0 || n > width {
            return Err(HerbertError::Backend(format!("mtp_verify: {n} rows, {width} mounted")));
        }
        if self.pos + n > self.capacity {
            return Err(HerbertError::Backend(format!("the conversation reached the {} reserved positions", self.capacity)));
        }
        let ple_dim = self.config.qwen4.as_ref().map_or(0, |q| q.ple_dim);
        let tf = Instant::now();
        // The rows' n-gram rows asked of the page cache together first (`ngram.prefetch`, as the decode step does).
        if self.tuning.ngram_prefetch != 0 {
            if let Some(ng) = self.ngram.first() {
                ng.prefetch(tokens);
            }
        }
        let m = self.mtp.as_ref().expect("mounted");
        for (r, &token) in tokens.iter().enumerate() {
            let a = &m.rows[r];
            if let (Some(a4), Some(ng)) = (a.q4, self.ngram.first_mut()) {
                // SAFETY: `ple_e` is a mapped, coherent buffer of `ple_dim` 16-bit values; the GPU is idle.
                let out = unsafe { std::slice::from_raw_parts_mut(a4.ple_e.ptr as *mut u16, ple_dim) };
                ng.feed(token, out);
            }
            let io = a.io.ptr as *mut u32;
            // SAFETY: `io` is a mapped, coherent buffer of 16 bytes; the GPU is idle.
            unsafe {
                io.write_volatile(token);
                io.add(1).write_volatile((self.pos + r) as u32);
                io.add(STATE_ROWS as usize).write_volatile(1);
            }
        }
        let cb = m.cbs[n - 1];
        let feed = tf.elapsed().as_secs_f64();
        self.mtp.as_mut().expect("mounted").step_pos = None;
        self.mtp.as_mut().expect("mounted").stats.feed_s += feed;
        let m = self.mtp.as_ref().expect("mounted");
        let _ = m;
        let t = Instant::now();
        if self.tuning.host_poll != 0 {
            self.gpu.submit_poll(cb)?;
        } else {
            self.gpu.submit_wait(cb)?;
        }
        if let Some((p, _)) = self.mtp.as_mut().and_then(|m| m.prof.as_mut()).filter(|p| p.1 >= 2 && n == p.1 as usize) {
            p.collect(&self.gpu, t.elapsed().as_secs_f64(), n, None, "verify")?;
        }
        let m = self.mtp.as_mut().expect("mounted");
        for r in 0..n {
            // SAFETY: written before the fence.
            m.argmax[r] = unsafe { (m.rows[r].io.ptr as *const u32).add(STATE_ARGMAX as usize).read_volatile() };
        }
        self.pos += n;
        self.argmax = m.argmax[n - 1];
        Ok(m.argmax[..n].to_vec())
    }

    /// The logits of row `r` of the last verification (zeros when the engine does not keep the logits).
    pub fn mtp_verify_logits(&self, r: usize) -> &[u16] {
        let m = self.mtp.as_ref().expect("mounted");
        let b = m.rows[r].logits_host;
        // SAFETY: the host buffer holds `vocab` 16-bit values written before the fence.
        unsafe { std::slice::from_raw_parts(b.ptr as *const u16, self.logits_cpu.len()) }
    }
}

impl Engine {
    /// Copies `bytes` of `src` from `off` into `dst` (one submission).
    fn mtp_copy(&self, src: Buffer, off: u64, dst: Buffer, bytes: u64) -> Result<()> {
        let gpu = &self.gpu;
        gpu.run_once(|cb| {
            gpu.barrier(cb);
            unsafe { gpu.device.cmd_copy_buffer(cb, src.buf, dst.buf, &[vk::BufferCopy { src_offset: off, dst_offset: 0, size: bytes }]) };
            gpu.barrier(cb);
        })
    }

    /// The MTP layer's step on the row whose streams `H` are at `src` (from byte `off`) and the next token `token`, at `pos`
    /// (the row's position: its K/V there): the draft.
    pub(super) fn mtp_run(&mut self, token: u32, pos: usize, src: Buffer, off: u64) -> Result<u32> {
        let t = Instant::now();
        let m = self.mtp.as_ref().ok_or_else(|| HerbertError::Backend("the MTP is not mounted".into()))?;
        let (ma, h, cb) = (m.ma.ok_or_else(|| HerbertError::Backend("no MTP layer (mtp.draft=0)".into()))?, m.h, m.cb_mtp);
        let direct = if off == 0 { m.cb_from.iter().find(|x| x.0 == src.buf).map(|x| x.1) } else { None };
        let cb = match direct {
            Some(c) => c,
            None => {
                self.mtp_copy(src, off, h, h.size)?;
                cb
            }
        };
        let io = ma.io.ptr as *mut u32;
        // SAFETY: mapped coherent 16 bytes; the GPU is idle.
        unsafe {
            io.write_volatile(token);
            io.add(1).write_volatile(pos as u32);
            io.add(STATE_ROWS as usize).write_volatile(1);
        }
        if self.tuning.host_poll != 0 {
            self.gpu.submit_poll(cb)?;
        } else {
            self.gpu.submit_wait(cb)?;
        }
        if let (Some((p, 1)), true) = (self.mtp.as_mut().and_then(|m| m.prof.as_mut()), direct.is_some()) {
            p.collect(&self.gpu, t.elapsed().as_secs_f64(), 1, None, "mtp step")?;
        }
        let d = unsafe { io.add(STATE_ARGMAX as usize).read_volatile() };
        self.mtp.as_mut().expect("mtp").stats.mtp_s += t.elapsed().as_secs_f64();
        Ok(d)
    }

    /// After a prefill block of `ids` at `p0` (its rows' streams after the last injection in the block's `hx`): the MTP layer
    /// over its rows (its K/V), the row before the block's first token first (pending), the block's last row left pending.
    pub(super) fn mtp_block(&mut self, ids: &[u32], p0: usize) -> Result<()> {
        if self.mtp.as_ref().is_none_or(|m| m.ma.is_none()) {
            return Ok(());
        }
        let t = Instant::now();
        self.mtp.as_mut().expect("mtp").step_pos = None;
        let a4 = self.a.q4.expect("Qwen4's activations");
        let hh = self.config.qwen4.as_ref().map_or(0, |q| (q.hc * self.config.hidden_size * 4) as u64);
        let pend = self.mtp.as_ref().expect("mtp").pend;
        if self.mtp.as_ref().is_some_and(|m| m.block) && self.seg_lens.is_none() && self.profile_prefill.is_none() {
            // The block form: the rows' `H` (the pending row's first) into `hb`, the block's last row's into `pend`; the MTP's
            // block over the tokens (each row's next), one position before theirs.
            let m = ids.len();
            let (hb, st4) = { let mt = self.mtp.as_ref().expect("mtp"); (mt.hb, mt.st4) };
            let pending = self.mtp.as_mut().expect("mtp").pending.take();
            let (tokens, start, lead): (&[u32], usize, u64) = match pending {
                Some(pp) => (ids, pp, 1),
                None => (&ids[1..], p0, 0),
            };
            let gpu = &self.gpu;
            gpu.run_once(|cb| unsafe {
                gpu.barrier(cb);
                if lead == 1 {
                    gpu.device.cmd_copy_buffer(cb, pend.buf, hb.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: hh }]);
                }
                if m > 1 {
                    gpu.device.cmd_copy_buffer(cb, a4.hx.buf, hb.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: lead * hh, size: (m as u64 - 1) * hh }]);
                }
                gpu.barrier(cb);
                gpu.device.cmd_copy_buffer(cb, a4.hx.buf, pend.buf, &[vk::BufferCopy { src_offset: (m as u64 - 1) * hh, dst_offset: 0, size: hh }]);
                gpu.barrier(cb);
            })?;
            let rows = tokens.len();
            if rows > 0 {
                let hc = self.config.qwen4.as_ref().map_or(1, |q| q.hc);
                // SAFETY: a mapped, coherent buffer of at least 16 bytes; the GPU is idle.
                unsafe {
                    let p = st4.ptr as *mut u32;
                    p.write_volatile(tokens[rows - 1]);
                    p.add(crate::vk::types::STATE_POS as usize).write_volatile(start as u32);
                    p.add(STATE_ROWS as usize).write_volatile((hc * rows) as u32);
                }
                let (save_pos, save_arg) = (self.pos, self.argmax);
                self.mtp_block_mode = true;
                let ops = self.prefill_ops(rows as u32, false);
                self.mtp_block_mode = false;
                self.pos = start;
                let r = self.run_ops(tokens, ops);
                self.pos = save_pos;
                self.argmax = save_arg;
                r?;
            }
            let mt = self.mtp.as_mut().expect("mtp");
            mt.pending = Some(p0 + m - 1);
            mt.stats.prompt_mtp_s += t.elapsed().as_secs_f64();
            return Ok(());
        }
        if let Some(pp) = self.mtp.as_mut().expect("mtp").pending.take() {
            self.mtp_run(ids[0], pp, pend, 0)?;
        }
        let m = ids.len();
        for i in 0..m.saturating_sub(1) {
            self.mtp_run(ids[i + 1], p0 + i, a4.hx, i as u64 * hh)?;
        }
        self.mtp_copy(a4.hx, (m as u64 - 1) * hh, pend, hh)?;
        let mt = self.mtp.as_mut().expect("mtp");
        mt.pending = Some(p0 + m - 1);
        mt.stats.prompt_mtp_s += t.elapsed().as_secs_f64();
        Ok(())
    }

    /// Greedy decoding with Qwen4's MTP (one draft a verification), the contract of [`Engine::generate`]: `f(token, logits)`
    /// for each token, `Some(next)` the token fed next (a draft is kept only when it is that token). From `first` (chosen,
    /// not fed) after a prefill that left the prompt's last row pending. Each verification feeds the known tokens and the
    /// draft as rows of the decode's own kernels (the same bits as [`Engine::generate`]); a rejected draft rolls the state back
    /// to before the verification (the known tokens fed again with the next one).
    pub fn generate_mtp(&mut self, first: u32, max_steps: usize, f: &mut dyn FnMut(u32, &[u16]) -> Result<Option<u32>>) -> Result<usize> {
        let width = self.mtp_verify_width();
        let mut pending = self.mtp.as_mut().and_then(|m| m.pending.take());
        // After decode steps: the last one's streams start the drafts.
        if pending.is_none() && self.mtp.as_ref().is_some_and(|m| m.ma.is_some()) {
            if let Some(sp) = self.mtp.as_mut().and_then(|m| m.step_pos.take()) {
                let (src, pend) = { let m = self.mtp.as_ref().expect("mtp"); (m.main_streams, m.pend) };
                self.mtp_copy(src, 0, pend, pend.size)?;
                pending = Some(sp);
            }
        }
        let (Some(pp), true) = (pending, width >= 3) else {
            return self.generate(first, max_steps, f);
        };
        let pend = self.mtp.as_ref().expect("mtp").pend;
        let mut draft = self.mtp_run(first, pp, pend, 0)?;
        // The last row fed and its streams: pending at the end (`max_steps` reached) for a next call's drafts.
        let mut last_row: (Buffer, usize) = (pend, usize::MAX);
        let mut known = vec![first];
        let mut emitted = 0usize;
        let dense = self.config.qwen4.as_ref().map_or(usize::MAX, |q| if self.qsa.is_some() { q.dense_positions() } else { usize::MAX });
        // A snapshot slot of its own, after the server's.
        let slot = match self.mtp.as_ref().and_then(|m| m.slot) {
            Some(sl) => sl,
            None => {
                let sl = self.snaps_len();
                self.mtp.as_mut().expect("mtp").slot = Some(sl);
                sl
            }
        };
        while emitted < max_steps {
            let n = known.len() + 1;
            if n > width || self.pos + n > self.capacity.min(dense) {
                // Past what the verification serves (the QSA's sparse rows, the reserve): the known tokens fed, then one at a time.
                let last = known.len() - 1;
                for &t in &known[..last] {
                    self.step(t)?;
                }
                return Ok(emitted + self.generate(known[last], max_steps - emitted, f)?);
            }
            let mut rows = known.clone();
            rows.push(draft);
            let keep = self.mtp.as_ref().is_some_and(|m| m.cb_keep != vk::CommandBuffer::null()) && rows.len() == 2;
            let ctx: Vec<(Vec<u32>, usize)> = if keep { self.ngram.iter().map(|g| g.context()).collect() } else { Vec::new() };
            if !keep {
                self.snapshot(slot)?;
            }
            let t = Instant::now();
            let g = self.mtp_verify(&rows)?;
            let base = known.len() - 1;
            let pos_base = self.pos - n + base;
            {
                let m = self.mtp.as_mut().expect("mtp");
                m.stats.verify_s += t.elapsed().as_secs_f64();
                m.stats.cycles += 1;
                m.stats.proposed += 1;
            }
            let logits0 = self.mtp_verify_logits(base).to_vec();
            emitted += 1;
            let streams = self.mtp.as_ref().expect("mtp").streams.clone();
            let c0 = match f(g[base], &logits0)? {
                Some(c) => c,
                None => {
                    // Stopped on the known row: the draft's row taken back (the state as after `generate`'s last step),
                    // the known row left pending for the drafts of a next call.
                    self.mtp_drop_draft(keep, slot, &rows, base, pos_base, &ctx)?;
                    self.mtp_pend(streams[base], pos_base)?;
                    return Ok(emitted);
                }
            };
            if c0 == draft && emitted < max_steps {
                self.mtp.as_mut().expect("mtp").stats.accepted += 1;
                let logits1 = self.mtp_verify_logits(base + 1).to_vec();
                emitted += 1;
                let c1 = match f(g[base + 1], &logits1)? {
                    Some(c) => c,
                    None => {
                        self.mtp_run(c0, pos_base, streams[base], 0)?;
                        self.mtp_pend(streams[base + 1], pos_base + 1)?;
                        return Ok(emitted);
                    }
                };
                // The MTP over the two rows kept: the draft's row then the verified one's.
                self.mtp_run(c0, pos_base, streams[base], 0)?;
                draft = self.mtp_run(c1, pos_base + 1, streams[base + 1], 0)?;
                known = vec![c1];
                last_row = (streams[base + 1], pos_base + 1);
            } else if keep {
                // Rejected: the states after the known token copied back, its position kept; `c0` fed with the next draft.
                self.mtp_drop_draft(true, slot, &rows, base, pos_base, &ctx)?;
                let m = self.mtp.as_mut().expect("mtp");
                m.stats.rollbacks += 1;
                draft = self.mtp_run(c0, pos_base, streams[base], 0)?;
                known = vec![c0];
                last_row = (streams[base], pos_base);
            } else {
                // Rejected: back to before the verification; the known tokens and `c0` fed with the next draft.
                self.restore(slot)?;
                self.mtp.as_mut().expect("mtp").stats.rollbacks += 1;
                draft = self.mtp_run(c0, pos_base, streams[base], 0)?;
                last_row = (pend, usize::MAX);
                known.push(c0);
                // Keep at most one known row before the newest: feed the older ones alone.
                while known.len() > 2 {
                    let t0 = known.remove(0);
                    self.step(t0)?;
                }
            }
        }
        if last_row.1 != usize::MAX {
            self.mtp_pend(last_row.0, last_row.1)?;
        }
        Ok(emitted)
    }

    /// The row at `pos` (its streams in `src`) waits for its next token: the drafts of the next [`Engine::generate_mtp`].
    fn mtp_pend(&mut self, src: Buffer, pos: usize) -> Result<()> {
        let pend = self.mtp.as_ref().expect("mtp").pend;
        if src.buf != pend.buf {
            self.mtp_copy(src, 0, pend, pend.size)?;
        }
        let m = self.mtp.as_mut().expect("mtp");
        m.pending = Some(pos);
        m.step_pos = None;
        Ok(())
    }

    /// Times the ordinary decode step once (`mtp.probe` > 0: [`Engine::generate_adaptive`]): a few steps from an empty
    /// conversation, then reset.
    pub(super) fn mtp_time_decode(&mut self) -> Result<()> {
        if self.mtp_w.is_none() || self.tuning.mtp_probe == 0 {
            return Ok(());
        }
        self.reset()?;
        let token = 198u32.min(self.config.vocab_size as u32 - 1);
        self.step(token)?;
        let n = 8;
        let t = Instant::now();
        for _ in 0..n {
            self.step(token)?;
        }
        let d = t.elapsed().as_secs_f64() / n as f64;
        self.reset()?;
        self.mtp.as_mut().expect("mtp").dec_step = Some(d);
        eprintln!("[mtp] ordinary decode step {:.2} ms (adaptive MTP: mtp.probe={}, mtp.inline={}, not cut before {} tokens)", d * 1e3, self.tuning.mtp_probe, self.tuning.mtp_inline, self.tuning.mtp_min);
        Ok(())
    }

    /// [`Engine::generate_mtp`], adaptive by measured time (herbert-jit-q4's `mtp.inline=2`): the drafts while the mean time a
    /// token since the call's start, looked at every `mtp.probe` tokens and from `mtp.min` tokens on, stays below the ordinary
    /// step measured at the load; then one token at a time to the end. The same tokens either way.
    pub fn generate_adaptive(&mut self, first: u32, max_steps: usize, f: &mut dyn FnMut(u32, &[u16]) -> Result<Option<u32>>) -> Result<usize> {
        let dec = self.mtp.as_ref().and_then(|m| m.dec_step);
        let (probe, min) = (self.tuning.mtp_probe as usize, self.tuning.mtp_min as usize);
        let Some(t_dec) = dec.filter(|_| probe > 0 && self.tuning.mtp_inline > 0) else {
            return self.generate_mtp(first, max_steps, f);
        };
        let (start, mut count, mut switch, mut ended) = (Instant::now(), 0usize, false, false);
        let mut last: Option<u32> = None;
        let mut windows: Vec<String> = Vec::new();
        let mut mark = start;
        let fed = self.generate_mtp(first, max_steps, &mut |a, l| {
            let r = f(a, l)?;
            match r {
                Some(t) => {
                    last = Some(t);
                    count += 1;
                    if count % probe == 0 {
                        let mean = start.elapsed().as_secs_f64() / count as f64;
                        windows.push(format!("{:.1}", mark.elapsed().as_secs_f64() / probe as f64 * 1e3));
                        mark = Instant::now();
                        if count >= min && mean > t_dec {
                            switch = true;
                            return Ok(None);
                        }
                    }
                }
                None => ended = true,
            }
            Ok(r)
        })?;
        let mut total = fed;
        if switch && !ended && total < max_steps {
            let first = last.take().ok_or_else(|| HerbertError::Backend("adaptive MTP: no token after the drafts".into()))?;
            total += self.generate(first, max_steps - total, f)?;
        }
        eprintln!("[mtp] adaptive: {total} tokens, windows [{}] ms / {:.1} ms → {}", windows.join(" "), t_dec * 1e3, if switch { "decode" } else { "MTP" });
        Ok(total)
    }

    /// The verification's draft row taken back: with `keep`, the states kept after the known row copied back; else the
    /// snapshot before the verification restored and the known rows fed again.
    fn mtp_drop_draft(&mut self, keep: bool, slot: usize, rows: &[u32], base: usize, pos_base: usize, ctx: &[(Vec<u32>, usize)]) -> Result<()> {
        if keep {
            let cb = self.mtp.as_ref().expect("mtp").cb_keep;
            if self.tuning.host_poll != 0 {
                self.gpu.submit_poll(cb)?;
            } else {
                self.gpu.submit_wait(cb)?;
            }
            self.pos = pos_base + 1;
            let ple_dim = self.config.qwen4.as_ref().map_or(0, |q| q.ple_dim);
            let mut scratch = vec![0u16; ple_dim];
            for (g, c) in self.ngram.iter_mut().zip(ctx) {
                g.set_context(c);
                g.feed(rows[0], &mut scratch);
            }
        } else {
            self.restore(slot)?;
            for &t in &rows[..=base] {
                self.step(t)?;
            }
        }
        Ok(())
    }

    /// The counts of the last [`Engine::generate_mtp`] calls (reset by [`Engine::mtp_stats_take`]).
    pub fn mtp_stats_take(&mut self) -> Option<MtpStats> {
        self.mtp.as_mut().map(|m| std::mem::take(&mut m.stats))
    }
}
