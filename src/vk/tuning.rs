//! The parameters of the kernel families: defaults per vendor, overridden by
//! `--tune key=value` (`preset=phase1` for the plain first versions). Every
//! default is a measured choice .
//!
//! | key            | what it sets |
//! |----------------|--------------|
//! | `wave`         | subgroup size of the elementwise, norm, attention and DeltaNet kernels |
//! | `matvec.wave`  | subgroup size of the decode projections |
//! | `matvec.rows`  | rows of `W` one subgroup reduces (they share the loads of `x`) |
//! | `prefill.block`| rows of one prefill block (`1` = the prompt token by token) |
//! | `prefill.budget`| Gemma: milliseconds a prefill block's submission may take, the block's rows measured against it as the prompt runs (`0` = `prefill.block` whatever it takes; a driver ends a submission that runs too long, and the process with it) |
//! | `gemm.auto`    | Gemma: `1` the prefill GEMM of each projection shape measured at load among the int8 tiles the device takes and the 16-bit GEMM (when its weights are kept), the fastest kept; `0`, or any `gemm.s8*` key, the tiles of `gemm.s8k` / `gemm.s8ksmall`; with `Options::gemm_cache` (`--gemm-cache`) the picks of an earlier load that measured the same thing are read instead (`vk::gemmcache`) |
//! | `gemm.automargin` | Gemma, `gemm.auto`: percent by which a measured GEMM must beat what the defaults run for the shape to replace it (default 3; the 16-bit GEMM is kept whenever within 2 % of the best int8) |
//! | `prefill.split`| layers per submission of a prefill block (`0` = the whole block in one; a long submission can trip the driver's watchdog) |
//! | `rec.slices`   | invocations sharing one column of the DeltaNet state (`0` = one per column, the first kernel) |
//! | `rec.cols`     | columns of the DeltaNet state per group, with `rec.slices` |
//! | `sdpa.split`   | groups per head of the decode attention, plus a combining pass (`0` = one group per head, the first kernel) |
//! | `rec.pcols/pslices` | the layout of the prefill recurrence (`rec.chunk` ≥ 1); `0` = `rec.cols/slices` |
//! | `rec.vec`      | with `rec.chunk=3`: `1` the rows of `q` and `k` read four floats at a time |
//! | `rec.stage`    | with `rec.chunk=3`: the inputs of `n` rows loaded at once into workgroup memory while the previous `n` run (`0` row by row) |
//! | `rec.pair`     | with `rec.chunk=3`: `1` the `o` of a row reduced with the `kv` of the next (one clustered sum on a row's path) |
//! | `rec.chunk`    | the prefill recurrence: `0` row by row, `1` by chunks of 16 rows in the WY form, `2` the same in two passes (the per-chunk operators once per head, then the columns), `3` row by row without a barrier (slices on consecutive lanes, clustered sums), `4` by chunks of 32 rows on the tensor cores (`vk::dntc`, the `bf16` feature) |
//! | `sdpa.prefill` | the prefill attention: `0` one group per (row, head), `1` by tiles of `sdpa.bq` queries and `sdpa.bk` keys with an online softmax |
//! | `gemm`         | prefill projections: `0` SIMT tiles, `1` cooperative matrices (KHR, bf16), `2` workgroup-scope matrices (NV2, flexible dimensions: `gemm.mt/nt` are the matrix, `gemm.sgm` the subgroups) |
//! | `gemm.wave`    | subgroup size of the cooperative-matrix GEMM |
//! | `gemm.mt/nt/kt`| the hardware tile (one the driver lists for bf16 · bf16 → f32) |
//! | `gemm.tm/tn`   | hardware tiles per subgroup |
//! | `gemm.sgm/sgn` | subgroups per group |
//! | `gemm.tensor`  | with `gemm=2`: `1` tiles loaded through NV2 tensor layouts (edges by the layout, W through a transposing view) |
//! | `gemm.simt`    | the SIMT GEMM: `1` first layout, `2` conflict-free reads (K-major tiles), `3` 128 invocations of 8 × 4 outputs, `uvec4` reads |
//! | `gemm.simtk`   | with `gemm.simt=3`: the `K` depth staged between two barriers (16 or 32) |
//! | `gemm.simtr`   | with `gemm.simt=3`: `1` neighbouring invocations stage neighbouring rows |
//! | `gemm.mfirst`  | `1` consecutive groups of a prefill GEMM walk the row tiles of one column tile (a tile of `W` reused while cached); `0` the column tiles of one row tile |
//! | `gemm.shapes`  | `1` the tile of each prefill GEMM chosen per shape `(K, N)` from the measured table (NVIDIA); `0`, or any `gemm.*` tile key, the one tile for all |
//! | `gemm.pack`    | with `gemm.simt=3`: `1` a copy of each prefill weight packed by the loader for the kernel (tiles of 64 rows × `gemm.simtk`, `K`-major), the decode keeping the checkpoint's layout |
//! | `gemm.stage`   | `0` tiles loaded from global memory by each subgroup; `n` the group stages `n·kt` columns of X and W in workgroup memory |
//! | `weights.local`| `1` the weights in device memory the host cannot map (uploaded through staging); `0` the mappable device memory when there is one |
//! | `fuse.norm`    | `1` each RMSNorm of the decode computed by the projection that follows it |
//! | `fuse.dn`      | `1` the DeltaNet conv, L2 norms and gates in one dispatch, the gated norm computed by `out_proj` |
//! | `fuse.swiglu`  | `1` the SwiGLU of the decode computed by `down` |
//! | `host.poll`    | `1` the decode step's fence polled in a spin loop instead of waited on |
//! | `copy.logits`  | `1` copy the logits to the host after every step; `0` only when sampling or `HERBERT_VK_TOP` needs them |

use super::context::{Gpu, VENDOR_AMD, VENDOR_INTEL, VENDOR_NVIDIA};
use crate::core::error::{HerbertError, Result};

#[derive(Clone, Debug)]
pub struct Tuning {
    pub wave: u32,
    pub matvec_wave: u32,
    pub matvec_rows: u32,
    /// Output rows per subgroup of the projections that compute a GeLU·up on the fly (`matvec.rowsg`): the activation is computed once for all of them.
    pub matvec_rows_gelu: u32,
    pub prefill_block: u32,
    /// Gemma: the rows of a block actually run, `0` for `prefill_block` (the autotune allocates for the largest candidate, runs the best).
    pub prefill_chunk: u32,
    /// Gemma: measure the blocks at load and keep the best (`prefill.auto`; skipped when `prefill.block` is given).
    pub prefill_auto: u32,
    pub prefill_block_set: bool,
    /// Gemma: milliseconds a prefill block's submission may take (`prefill.budget`; 0 = no limit): the rows of the next block
    /// follow from the measured time a row took in the blocks before.
    pub prefill_budget: u32,
    pub prefill_split: u32,
    pub rec_slices: u32,
    pub rec_cols: u32,
    pub sdpa_split: u32,
    /// Slices of the decode attention of the global layers (`sdpa.splitg`; 0: as `sdpa.split`).
    pub sdpa_splitg: u32,
    /// Query heads of a KV head's group per workgroup of the decode attention (`sdpa.gq`; 0: the whole group).
    pub sdpa_gq: u32,
    /// Subgroups a (head, tile) pair of the prefill attention splits the output channels over (`sdpa.ds`, 1 or 2).
    pub sdpa_ds: u32,
    /// The bf16 engine's prefill attention reads a V cache kept in f16 (`sdpa.v16`).
    pub sdpa_v16: u32,
    /// The f16 engine's prefill attention accumulates S in f16 matrices (`sdpa.s16`).
    pub sdpa_s16: u32,
    /// The prefill attention's `P·V` as `O^T = V^T·P^T` (V read the way K^T is: the fast fragment load) (`sdpa.pvt`).
    pub sdpa_pvt: u32,
    /// The key tiles outer in `P·V` (`sdpa.pvo`).
    pub sdpa_pvo: u32,
    /// The vision tower's attention on the tensor cores, over `vision.qt` tiles of 16 rows a workgroup (`vision.tc`, `vision.qt`).
    pub vision_tc: u32,
    pub vision_qt: u32,
    /// The audio tower's local attention (`audio.attn`): 2 on the tensor cores where the device has 16 × 16 × 16 matrices at 32 lanes
    /// (`gemma_audio_kernels::attention_tc`, Q and P as two 16-bit halves; 3: in one), else 1, tiles of queries on the SIMT units
    /// (`attention_tiles`); 0 a query per group (`attention`, the reference of the others).
    pub audio_attn: u32,
    /// Gemma's prefill attention where the tensor-core one does not serve the layer (`sdpa.simt`): 1 by tiles of rows on the SIMT
    /// units (`gemma_rows_kernels::sdpa_rows_tiles`, the largest of 32, 16, 8 or 4 rows the workgroup memory holds; 4, 8 or 16:
    /// at most that many), the bits of 0, a row a group (`sdpa_rows`, the reference). Also the encoders' attention without the
    /// tensor cores (EmbeddingGemma 2, bge-m3, the reranker): 1 by tiles (`embgemma_kernels::attention_tiles`, the largest of 16,
    /// 8, 4 or 2 rows), the bits of 0 (`attention`).
    pub sdpa_simt: u32,
    pub sdpa_prefill: u32,
    /// Gemma's prefill attention on the tensor cores (`gemma.sdpa`, 1 by default; the SIMT kernel where the device has no 16 × 16 × 16 matrices).
    pub gemma_sdpa: u32,
    pub rec_chunk: u32,
    /// Qwen3.5, the DeltaNet's recurrent state in the engine's 16-bit format (`state=16bit`, the default, also `state=f16`
    /// or `state=bf16` after the build's) or in f32 (`state=f32`, decode −0.7 to −1.8 %): f32 between the chunks, the blocks and the calls,
    /// in the decode step and in the snapshots, never rounded (a prompt cut anywhere the block's recurrence allows gives the
    /// bits of one call); 16-bit rounds it on every chunk of 32 rows (`vk::dntc::C`) counted from position 0, and halves the
    /// state and the snapshots. Without the `bf16` feature the state is f32 whatever this says.
    pub state_f32: u32,
    pub rec_pcols: u32,
    pub rec_pslices: u32,
    pub rec_vec: u32,
    pub rec_stage: u32,
    pub rec_pair: u32,
    /// Channels per group of the segmented prefill conv (`conv.cols`; 0: one invocation per channel over the whole block).
    pub conv_cols: u32,
    /// The DeltaNet projection's width rounded up to a multiple of this (`proj.pad`; 0: as is), zero weights.
    pub proj_pad: u32,
    /// LFM3's sandwich norms at the decode (`norm.parts`): the groups a row's `rmsnorm_add_rows` is split over, each computing the
    /// whole row's norm and writing its part (1: one group a row).
    pub norm_parts: u32,
    /// `route.rank=1`: Qwen's route (softmax, top-k) chooses its experts by ranks, one invocation an expert, instead of `top_k`
    /// passes of one invocation over all of them (`moe_kernels::route_qwen_rank`); the same experts, ties to the lower index.
    /// `route.rank=2`: the decode's route by one subgroup (`moe_kernels::route_qwen_sg`), the same bits.
    pub route_rank: u32,
    /// Qwen4's decode, the mixers of the streams' matvecs (`kernels::MvOpt`; 0: as before): `q4.dnrows` rows a slot of
    /// `[down; inject]` (0: `matvec.rows4`), `q4.dnsplit` subgroups over its K, `q4.dncl` clusters a subgroup; `q4.uprows`,
    /// `q4.upcl` the same for `up`; `q4.upfuse` bit 0 `hc_act` computed in `up`'s input (`Pre::HcAct`), bit 1 `hc_mix` in its
    /// epilogue (`up`'s rows by streams, `q4.uprows` then `hc`).
    pub q4_dnrows: u32,
    pub q4_dnsplit: u32,
    pub q4_dncl: u32,
    pub q4_uprows: u32,
    pub q4_upcl: u32,
    pub q4_upfuse: u32,
    /// `q4.preparts`: Qwen4's decode injects and norms the streams over this many groups a stream (`hc_pre_split`, the same
    /// bits; 0: `hc_pre`, a group a stream).
    pub q4_preparts: u32,
    /// `q4.dnunroll`: iterations of K a pass of `[down; inject]` (`MvOpt::unroll`); the experts' (Qwen4's decode):
    /// `q4.eucl`, `q4.euunroll` for gate·up, `q4.edcl`, `q4.edunroll` for down, `q4.sdcl` clusters of the shared expert's down.
    pub q4_dnunroll: u32,
    pub q4_eucl: u32,
    pub q4_euunroll: u32,
    pub q4_edcl: u32,
    pub q4_edunroll: u32,
    pub q4_sdcl: u32,
    /// `q4.sdfuse=1`: the shared expert's SwiGLU in its down's input; `q4.outfuse=P`: the experts' combination and the
    /// output (shared gate, residual add) in one kernel of `P` groups.
    pub q4_sdfuse: u32,
    pub q4_outfuse: u32,
    /// `q4.edswiglu=1`: the experts' SwiGLU once before their down (each of its lanes computed it again for its rows).
    pub q4_edswiglu: u32,
    /// `q4.overlap=1`: Qwen4's decode runs the shared expert's matvecs beside the router, the route and the experts' gate·up,
    /// without a barrier between the two of a pair (`Op::Free`).
    pub q4_overlap: u32,
    /// `q4.dnexact=1` (with `q4.dnsplit`): the split of K of `[down; inject]` with the sums of the kernel without it, to the bit.
    pub q4_dnexact: u32,
    /// Qwen4's decode, K over this many subgroups with the sums of one (`MvOpt::exact`): `q4.osplit` attention's `o` and the
    /// DeltaNet's `out`, `q4.psplit` the DeltaNet's `proj` and attention's `qkv`, `q4.sgsplit` the shared expert's gate·up,
    /// `q4.eusplit` the experts' gate·up.
    pub q4_osplit: u32,
    pub q4_psplit: u32,
    pub q4_sgsplit: u32,
    pub q4_eusplit: u32,
    /// `q4.dnact=1`: `hc_act` in the epilogue of `[down; inject]` (not with `q4.upfuse` bit 0).
    pub q4_dnact: u32,
    /// `q4.dnfuse` (Qwen4's decode, the DeltaNet): bit 0 the conv, the L2 norms and the gates in one dispatch
    /// (`dn_conv_l2_gates`), bit 1 the gated norm (σ gate) computed by `out` (`Pre::GatedNorm`); the same bits.
    pub q4_dnfuse: u32,
    /// `q4.glu` (Qwen4's decode): the SwiGLU in the epilogue of gate·up (`MvOpt::glu`), bit 0 the shared expert's, bit 1 the
    /// experts' (with `q4.edswiglu`); the same bits.
    pub q4_glu: u32,
    /// `q4.actsh=1` (with `q4.upfuse` bit 0): `up` computes `hc_act` once a workgroup into workgroup memory (`MvOpt::xsh`).
    pub q4_actsh: u32,
    /// `q4.pair` (Qwen4's decode, with `q4.overlap`): two matvecs in one dispatch (`kernels::matvec_pair`), bit 0 the router
    /// and the shared expert's gate·up (with `q4.glu` bit 0), bit 1 the experts' gate·up and the shared expert's down (with
    /// `q4.glu` bit 1); the same bits.
    pub q4_pair: u32,
    /// `q4.dot=3` (Qwen4): the Q4_0 matvecs on a plain input by int8 dot products (`spv::set_q4_dot`); other sums.
    pub q4_dot: u32,
    /// `q4.pf` (Qwen4's decode): a prefetch of the next matrix in the same dispatch as a matvec (`MvHalf::Pf`), bit 0 the
    /// mixer's `up` with the block's first projection (`proj`, `qkv`), bit 1 its `[down; inject]` with the same, bit 2 that
    /// projection with the block's output projection (`out`, `o`); `q4.pfg` its groups (0: 64), `q4.pfu` loads a pass (0: 4).
    pub q4_pf: u32,
    /// Rows a slot (0: `matvec.rows4`), Qwen4's decode: `q4.edrows` the experts' down (with `q4.edswiglu`), `q4.prows` the
    /// DeltaNet's `proj` and attention's `qkv`, `q4.orows` `o` and `out` (with `q4.osplit`, `q4.psplit` or `q4.sgsplit`).
    pub q4_edrows: u32,
    pub q4_prows: u32,
    pub q4_orows: u32,
    pub q4_pfg: u32,
    pub q4_pfu: u32,
    /// The same reading `a` and `w` eight values at a time (`norm.v4`).
    pub norm_v4: u32,
    /// LFM3's sandwich norms at the decode folded into the next projection's norm (`norm.fuse`, with `fuse.norm`): the matvec
    /// computes `x' = h(x + h(rms(a)·w))` on the fly, normalises it for its input and writes it as the next residual.
    pub norm_fuse: u32,
    /// The prompt's blocks recorded first and queued in one submission (`prefill.pipe`).
    pub prefill_pipe: u32,
    /// Subgroup size of the prefill kernels: 0 = 32 where the device offers it, has cooperative matrices and defaults to another size (the tensor-core attention is wave32), else the device's; or the size asked for.
    pub prefill_sg: u32,
    pub sdpa_bq: u32,
    pub sdpa_bk: u32,
    /// Tiles of 16 query positions per group of the tensor-core attention (`sdpa.qt`).
    pub sdpa_qt: u32,
    /// Q fragments held in registers by the tensor-core attention (`sdpa.qreg`).
    pub sdpa_qreg: u32,
    /// Storage width of the persistent Qwen4 attention cache.
    pub kv_bits: u32,
    pub kv_pair: u32,
    /// Gemma's tensor-core attention reads K and V fragments straight from the cache (`sdpa.direct`).
    pub sdpa_direct: u32,
    /// Gemma's direct tensor-core attention reads V from a transposed copy of the cache (`sdpa.vt`, default 0): the copy
    /// `[kv_head][hd][capacity]` written by `gemma_fatc::v_transpose` once a block for each layer with a cache, its fragments
    /// loaded column-major (ANV: vector loads instead of one 16-bit load per value). The same sums; one V cache more in memory.
    pub sdpa_vt: u32,
    /// Gemma's direct tensor-core attention in `sdpa.dr` slices of the output channels, each its own workgroup computing S whole
    /// (`gemma_fatc::sdpa_tc_vt`'s `dr`; default 1); `sdpa.drhd`: only for that head width (0: all).
    pub sdpa_dr: u32,
    pub sdpa_dr_hd: u32,
    /// With `sdpa.drhd` set, the slices of the other head widths (`sdpa.dro`, default 1).
    pub sdpa_dr_other: u32,
    /// Gemma's direct tensor-core attention in two passes (`sdpa.g`, default 0; `gemma_fatc::sdpa_tc_vt`'s `split`): S and the
    /// softmax once, P and the row factors through the block's buffers, then `sdpa.dr` slices of P·V; `sdpa.ghd`: only for that
    /// head width (0: all). The same sums.
    pub sdpa_g: u32,
    pub sdpa_g_hd: u32,
    /// Query heads of a KV head's group handled by one workgroup of Gemma's tensor-core attention (`sdpa.hg`; the group's size: all of them).
    pub sdpa_hg: u32,
    /// Gemma's tensor-core attention rescales O only when a row's maximum moved (`sdpa.lazy`).
    pub sdpa_lazy: u32,
    /// Gemma's tensor-core attention loads the next step's K and V rows before computing the current one (`sdpa.pre`).
    pub sdpa_pre: u32,
    /// Gemma's prefill rows: the residual add and the next norm in one kernel (`rows.fuse`).
    pub rows_fuse: u32,
    /// Gemma's tensor-core attention stages K, then V, in one shared tile: twice the keys a step (`sdpa.alias`).
    pub sdpa_alias: u32,
    /// Gemma's tensor-core attention leaves out the half of a 32-key step that lies past the group's last key (`sdpa.fine`).
    pub sdpa_fine: u32,
    /// Gemma's attention on `VK_NV_cooperative_matrix2`: query positions per group (`sdpa.cm2`, 0 = off), keys per step (`sdpa.cm2bc`), workgroup size (`sdpa.cm2wg`).
    pub sdpa_cm2: u32,
    /// Producer subgroups beside the consumers of Gemma's tensor-core attention (`sdpa.spec`, 0 = every subgroup computes and loads).
    pub sdpa_spec: u32,
    /// Only the layers of this head size take `sdpa.spec` (`sdpa.spechd`, 0 = all).
    pub sdpa_spec_hd: u32,
    pub sdpa_cm2_bc: u32,
    pub sdpa_cm2_wg: u32,
    /// Only the layers of this head size take it (`sdpa.cm2hd`, 0 = all).
    pub sdpa_cm2_hd: u32,
    /// Bits: 1 rescale O only when a maximum moved, 2 no mask on the tiles every row sees whole (`sdpa.cm2x`); 256 O in f16 matrices (half the registers: `sdpa.cm2=16` fits), 512 with it: the f16 O is added into an f32 O in a global scratch every `sdpa.cm2f` steps (128: the f16 engine's text equals `sdpa_tc`'s from 4 k to 40 k).
    pub sdpa_cm2_x: u32,
    /// Steps between the reports of the f16 O into the f32 scratch (`sdpa.cm2f`, with `sdpa.cm2x` bit 512).
    pub sdpa_cm2_f: u32,
    /// Gemma's post-MLP residual add inside the per-layer gate's GEMM (`gate.res`).
    pub gate_res: u32,
    /// Gemma's gate/up projection and GeLU in one GEMM (`gemm.gelu`), over tiles of `gemm.gelunt` columns of each half.
    pub gemm_gelu: u32,
    pub gelu_nt: u32,
    pub gemm: u32,
    pub gemm_wave: u32,
    pub coop: crate::vk::prefill::CoopTile,
    /// Per prefill GEMM shape `(K, N)`, the tile measured best (`gemm.shapes`).
    pub coop_shapes: Vec<(u32, u32, crate::vk::prefill::CoopTile)>,
    pub copy_logits: u32,
    pub simt: u32,
    pub simt_k: u32,
    pub simt_r: u32,
    pub gemm_mfirst: u32,
    /// The order the Q4 GEMM's groups walk the tiles (`gemm.order`, [`crate::vk::prefill::GemmMem::order`]): 0 `gemm.mfirst` decides;
    /// `g`: bands of `g` row tiles; `1000 + g`: the same in serpentine.
    pub gemm_order: u32,
    /// `gemm.tuile=K,N,MIN,TILE,ORDER,BITS` (repeatable): the Q4 GEMM of shape `(K, N)` on blocks of at least `MIN` rows (the
    /// largest `MIN` that holds): its tile (`gemm.s8k`'s digits), its order (`gemm.order`'s values) and which operands are read
    /// by tiles (1 the weights, 2 their scales, 4 the activations: a second, packed copy of the weights on the device).
    pub gemm_tuiles: Vec<(u32, u32, u32, u32, u32, u32)>,
    pub gemm_pack: u32,
    /// The GEMM epilogue straight from the accumulators (`gemm.direct`).
    pub gemm_direct: u32,
    /// The SIMT GEMM in packed f16 (`gemm.h16`): `0` f32, `n` the f16
    /// accumulators added to the f32 ones every `n` tiles of 16 (feature `f16`,
    /// `shaderFloat16`, `gemm.simt=2`).
    pub gemm_h16: u32,
    pub weights_local: u32,
    /// The decode matvecs' weights declared read only (`weights.ro`).
    pub weights_ro: u32,
    /// The decode's projections read int8 weights with a scale per 32 (`weights.q8`, built at load).
    pub weights_q8: u32,
    /// The decode's projections read Q4_0 weights (`weights.q4`, built at load from the bf16 checkpoint): blocks of 32 signed
    /// nibbles with an f16 scale; they take precedence over the int8 ones in the matvecs.
    pub weights_q4: u32,
    /// The prefill GEMMs on the Q4_0 weights (`gemm.q4`, needs `weights.q4` and `gemm.s8`): the `gemm.s8k` tiles, the weights
    /// widened to s8 in workgroup memory and every block of 32 rescaled.
    pub gemm_q4: u32,
    /// How the decode turns a nibble into an f32 (`weights.q4cvt`): 0 `u2f`, 1 the f32 magic number, 2 f16 pairs.
    pub weights_q4cvt: u32,
    /// The largest range of a tensor's binding, in MiB (`weights.range`; 0: the device's `maxStorageBufferRange`): a lower
    /// value cuts the embedding table into more buffers, as a driver with a small limit does.
    pub weights_range: u32,
    /// Output rows per subgroup of the decode matvecs on Q4_0 weights (`matvec.rows4`, `matvec.rowsg4` for those computing a
    /// GeLU·up): the input computed on the fly is shared by more rows, it costs more than 4-bit weights.
    pub matvec_rows_q4: u32,
    pub matvec_rows_gelu_q4: u32,
    /// The decode's GeLU·up fused into `down` (and the per-layer projection) when that matrix is Q4_0 (`fuse.gelu4`; 0: a
    /// `gelu_mul` kernel, then the plain matvec).
    pub fuse_gelu_q4: u32,
    /// Ablations of the Q4 GEMM, for measurements only (`gemm.q4abl`, wrong results): see `gemm_q4_khr`.
    pub gemm_q4_abl: u32,
    /// The Q4 GEMM's activations quantised per block of 32 along K (`gemm.q4ax`, as llama.cpp's q8_1) instead of per row: an f32
    /// scale per block, multiplied into the block's rescale.
    pub gemm_q4_ax: u32,
    /// How the Q4 GEMM rescales a block's tile (`gemm.q4rs`): see `gemm_q4_khr`.
    pub gemm_q4_rs: u32,
    /// The subgroup size of the Q4 GEMM (`gemm.q4sg`, 16 or 32; 0: the engine's). Intel's default is 16 (Arc 140V, tile 42222:
    /// the same bits, ×1.40, 2026-12-05).
    pub gemm_q4_sg: u32,
    /// The towers' linears in Q4_0 through the Q4 GEMM (`weights.q4tower`): bit 1 the audio tower's, bit 2 the vision tower's.
    pub weights_q4_tower: u32,
    /// A thread started at load reads one byte of every page of the per-layer embedding table (`load.touch`), so that the first
    /// prompts do not pay the mapping's page faults.
    pub load_touch: u32,
    /// The Q4 matvecs' rows per subgroup lowered (4, 2, 1) until the matvec has at least this many workgroups (`matvec.q4wg`;
    /// 0 keeps `matvec.rows4` / `matvec.rowsg4` everywhere): the narrow outputs (`down`, the per-layer gate) fill the device.
    pub matvec_q4_wg: u32,
    /// The prefill's pipelines built at load (`prefill.prebuild`): one block of each tile class recorded and never submitted.
    pub prefill_prebuild: u32,
    /// Gemma: a block's rows through the layers before the KV-shared ones only, the prompt's last row through those (`prefill.shared`,
    /// default 1; 0: every row through every layer).
    pub prefill_shared: u32,
    /// Gemma: the prompt's last row through the KV-shared layers by the decode's attention kernels (`prefill.last`, default 0):
    /// the split kernel over `sdpa.split` slices and its combine, instead of the block's kernel at one row (other sums for that row);
    /// 2: its projections too by the decode's matvec instead of the block's GEMM.
    pub prefill_last: u32,
    /// The prefill GEMMs on int8 (`gemm.s8`, needs `weights.q8=2`): tile rows, columns (`gemm.s8bm`, `gemm.s8bn`), workgroup (`gemm.s8wg`).
    pub gemm_s8: u32,
    pub gemm_s8_bm: u32,
    pub gemm_s8_bn: u32,
    pub gemm_s8_wg: u32,
    pub gemm_s8_kt: u32,
    /// Blocks under `gemm.s8small` rows take this tile (`gemm.s8sbm`, `gemm.s8sbn`) and this many rows threshold (0 = no s8 below 1024).
    pub gemm_s8_small: u32,
    /// The f16 copies of the text decoder's projections are not uploaded when no kernel the tuning lets run reads them
    /// (`weights.drop=1`, the default; see `gemma::batch::f16_projections_read`); `0` keeps them (`gemm.auto` then times the f16 GEMM too).
    pub weights_drop: u32,
    /// Qwen3.5 with the Q4_0 copies: the matrices kept in int8 per block of 32 instead (`weights.mix`, bits): 1 the head (the
    /// embedding with it when they are tied), 2 the DeltaNet's output projections, 4 the DeltaNet's `a`·`b` rows (their own int8
    /// copy, those columns of the fused Q4_0 projection computed again from it). 0 by default.
    /// Qwen4-35B adds 128 for the HC mixers, 256 for the embedding, 512 for PLE K/V.
    pub weights_mix: u32,
    pub weights_row8: u32,
    pub weights_ex8: u32,
    pub weights_refine: u32,
    pub weights_expand: u32,
    /// Qwen3.5, the host's memory read by the device over the bus (herbert-cuda-q4's pistes 2 and 3, all off by default): the
    /// embedding's copy there (`weights.embed_host=1`; not with a tied head); the copies of the layers `weights.host_layers`
    /// (`N` or `last:N` the last N, `first:N`, `all`, a list `3,7,10-12`; empty: none) for their projections `weights.host_parts`
    /// (`all`, `mlp`, `mixer`, `experts`, or a list of `gate_up,down,qkv,o,proj,out,ab,experts.gate_up,experts.down`); the decode
    /// reads them in place, the prefill reads them in place (`weights.host_stage=0`) or copies each layer's into a device slot
    /// first (`1`, the default). `qwen3_5_moe`'s expert stacks (`experts`, in `all` and `mlp` too) are always read in place: a
    /// token's routed experts only.
    pub weights_embed_host: u32,
    pub weights_host_layers: String,
    /// Qwen4: where its n-gram rows come from (`ple.ngram=auto|bf16|int8|PATH`, [`super::qwen4::open_tables`]): the int8
    /// table `ngram_int8.bin` of the model's directory when it matches the checkpoint (empty, auto), the bf16 shards, that
    /// table demanded, or the table at PATH.
    pub ple_ngram: String,
    pub weights_host_parts: String,
    pub weights_host_stage: u32,
    /// Gemma 4 26B-A4B (herbert-cuda-q4's piste 4): the layers whose expert stacks' copies are in the host's memory, read in place
    /// by the decode (`weights.experts_host`, the syntax of `weights.host_layers`; empty: none).
    pub weights_experts_host: String,
    /// Gemma 4: the layers whose K/V caches are in the host's memory, read and written there by the attention (`weights.kv_host`,
    /// the syntax of `weights.host_layers`; empty: none). Gemma's `weights.host_layers` puts those layers' projections there
    /// (`weights.host_parts`: `all`, `mlp`, `attn`, or a list of `qkv,o,gate_up,down,ple_gate,ple_proj`), read in place.
    pub weights_kv_host: String,
    /// The decode's expert cache (`moe.cache`): slots on the device per layer whose experts are in the host's memory, kept by an
    /// LRU on the device, a miss copied over the bus into its slot (Q4_0 copies; 0: off, the experts read in place).
    pub moe_cache: u32,
    /// Gemma's route of the experts (`moe.route`, 0 by default): 1 the `top_k` best found by every invocation at once
    /// ([`crate::vk::moe_kernels::route_ranked`], the same bits), 0 the scans of one invocation.
    pub moe_route: u32,
    /// Gemma's decode, the MLP and the expert block's independent dispatches without a barrier between them (`moe.overlap`, 0 by
    /// default; [`crate::vk::gemma`]'s `mlp_moe_overlap`): the same arithmetic, 5 barriers a layer instead of 10.
    pub moe_overlap: u32,
    /// Gemma's decode, the experts' GeLU·up computed once before their `down` (`moe.gelu`, 0 by default) instead of by each
    /// subgroup of the matvec.
    pub moe_gelu: u32,
    /// Gemma's decode with `moe.overlap=1` and `fuse.norm=0`: the norms after the attention (its residual add, the MLP's, the
    /// experts' and the router's) in one kernel, and the layer's end (two residual adds and the next input norm) in another
    /// (`norm.chain`, 0 by default; the same bits).
    pub norm_chain: u32,
    /// The decode's Q4_0 matvecs' options (`q4.wg`, `q4.unroll`, `q4.ksplit`, `q4.dot`; `kernels::Q4Opt`, default the kernel
    /// as it was): invocations per workgroup, iterations of K per pass, subgroups sharing rows over K, the input as int8 against
    /// packed integer dot products (plain inputs only).
    pub q4_opt: crate::vk::kernels::Q4Opt,
    /// The 16-bit decode matvecs (Gemma 4's router) with K over this many subgroups of a group (`matvec.ksplit`; 0 or 1: the
    /// kernel as it was, one subgroup a row).
    pub matvec_ksplit: u32,
    /// The expert block's projections two by two in one dispatch (`moe.pair=1`, with `moe.overlap=1`, `moe.gelu=1`,
    /// `fuse.norm=0`, Q4_0 weights): the router alone then the route, the MLP's gate·up with the experts', the MLP's down with
    /// the experts'. The same sums.
    pub moe_pair: u32,
    /// The inputs of the Q4_0 matvecs quantised by the kernels that write them (`q4.pre=1`, with `moe.pair=1`; the norms
    /// and GeLUs then write int8 copies the matvecs read with `q4.dot=2`): the expert block's pairs, `qkv`, the head.
    pub q4_pre: u32,
    /// A second Q4_0 copy of `o` and the MLP's `down` in the interleaved layout 2 (`q4.l2=1` or 2) or 3 (`q4.l2=3`: each row's
    /// data then its scales), read by the decode (the
    /// same bits, more memory: ~330 MiB on Gemma 4 26B).
    pub q4_l2: u32,
    /// `o`'s input (the attention's output) quantised by a kernel of its own (`q8_input`) and `o` in `q4.dot=2`
    /// (`q4.opre=1`; Gemma 4's expert block's scratch).
    pub q4_opre: u32,
    /// `norm.unroll`: the norms' loops unrolled at emission (`spv::set_unroll_norms`; the same bits) (1); 0 the loops.
    pub norm_unroll: u32,
    /// Gemma's decode, the query and key head norms without the barrier after them (`attn.overlap`, 0 by default).
    pub attn_overlap: u32,
    /// The decode attention's slices and query heads a workgroup measured at load at a long position, kept in the autotune's
    /// cache (`auto.decode`, default 1; skipped when one of the keys is given): Qwen3.5 `sdpa.split` and `sdpa.gq` on a step;
    /// Gemma `sdpa.split`, `sdpa.splitg` and `sdpa.gq` on the attention alone.
    pub auto_decode: u32,
    /// Gemma: the tensor-core prefill attention's query tiles and query heads a workgroup (`sdpa.qt`, `sdpa.hg`) measured at load
    /// on a block's attention alone at a long position, kept in the autotune's cache (`auto.sdpa`, default 1; skipped when either
    /// key is given).
    pub auto_sdpa: u32,
    /// Gemma 4 26B-A4B: the expert stacks placed at load (`moe.plan`, default 1; off when `weights.experts_host` or `moe.cache`
    /// is given): the stacks in the host's memory and the cache's slots that cost the bus least a token within the device's
    /// budget (`VK_EXT_memory_budget`), the prompt's tokens weighted by `moe.planw` (tenths: 10 = one prompt token a
    /// generated one).
    pub moe_plan: u32,
    /// `qwen3_5_moe` prefill: the block's experts on the grouped int8 GEMM over segments (`moe.seg`, default 1; 0: the grouped
    /// matvecs), its tile the large blocks' (`moe.segbig=1`, `gemm.s8k`) or the small ones' (0, `gemm.s8ksmall`).
    pub moe_seg: u32,
    /// Segmented coop Q4 scheduling: 0 padded, 1 prefix, 2 tile map, 3 parallel scan + tile map.
    pub moe_grid: u32,
    pub moe_single: u32,
    pub moe_wave: u32,
    /// Optional segmented INT8 tile independent of the dense tile.
    pub moe_s8t: u32,
    pub moe_qax: u32,
    pub moe_pack: u32,
    pub moe_combine: u32,
    pub moe_routewave: u32,
    /// AMD wave32 WMMA, direct to registers. Width in 16-column fragments, plus 10 to retile.
    pub moe_frag: u32,
    pub moe_dfrag: u32,
    pub moe_mfrag: u32,
    /// Cold N widths for Gate+Up and Down. Add 100 for a 32-row threshold.
    pub moe_cold: u32,
    /// Read inputs indirectly (1), fuse SwiGLU (2), or both (3).
    pub moe_direct: u32,
    pub moe_tilepack: u32,
    /// Opt in to the Qwen3.6 decode schedule with separate expert options.
    pub moe_decode: u32,
    /// One subgroup per expert instead of a single gathering workgroup.
    pub moe_gather: u32,
    /// Qwen4: the QSA indexer past the dense positions (`qsa`, default 1; 0 bounds the capacity to them).
    pub qsa: u32,
    /// Qwen4's MTP: drafts per verification (`mtp.draft`, default 0: the MTP not loaded) and the vocabulary a draft is chosen
    /// in (`mtp.vocab`, the first N tokens; default 32 768).
    pub mtp_draft: u32,
    pub mtp_vocab: u32,
    /// The verification's matvecs over its rows in one dispatch each (`mtp.rows`, default 1; 0: one a row).
    pub mtp_rows: u32,
    /// The MTP's step reading its input streams where they are (`mtp.direct`, default 1; 0: copied first).
    pub mtp_direct: u32,
    /// A rejected draft's rollback from the states the verification kept after its first row (`mtp.keep`, default 1; 0: a
    /// snapshot before each verification, the known tokens fed again).
    pub mtp_keep: u32,
    /// The matvec forms whose weights the verification reads once for its rows (`mtp.share`, default 1: the plain ones; bit 2
    /// a split of K, bit 4 clusters and epilogues; 0: each row's body re-reads them).
    pub mtp_share: u32,
    /// The MTP over a prompt's rows as one block of its layer (`mtp.block`, default 1; 0: row by row).
    pub mtp_block: u32,
    /// Adaptive MTP (herbert-jit-q4's): the mean time a token looked at every `mtp.probe` tokens (default 32; 0 = always the
    /// drafts), `mtp.inline` (default 2: the mean since the call's start against the ordinary step measured at the load), never
    /// cut before `mtp.min` tokens (default 64).
    pub mtp_probe: u32,
    pub mtp_inline: u32,
    pub mtp_min: u32,
    /// Qwen4: prompt rows past the dense positions in blocks, each row's attention over its own selection (`qsa.rows`, default
    /// 1; 0: row by row through the decode's sparse step).
    pub qsa_rows: u32,
    /// Qwen4: rows a batch of the indexer's kernels in those blocks (`qsa.batch`, default 16).
    pub qsa_batch: u32,
    /// Packed radix selection, retaining the original thresholds and tie order.
    pub qsa_radix: u32,
    /// Qwen4: the sparse attention reads K and V through the selection where they are in the caches (`qsa.direct=1`), instead
    /// of over a gathered copy (`qsa_gather`, 0); the split decode attention with `sdpa.gq` only. Same values in the same order.
    /// Default 1 on Intel (the G31: same bits, prefill p4k +9.6 %, p8k +13.2 %), 0 elsewhere (AMD, NVIDIA: to be measured).
    pub qsa_direct: u32,
    /// Qwen4: the attentions of a batch's rows in one dispatch and their combines in another (`qsa.fuse=1`), instead of one
    /// dispatch of each per row side by side (0); the split decode attention with `sdpa.gq` only. Per row the same work.
    /// Default 1 on Intel (the G31: same bits, prefill p4k +13.6 %, p8k +19.7 % over `qsa.direct`), 0 elsewhere (to be measured).
    pub qsa_fuse: u32,
    /// Qwen4, `qsa.fuse`: query heads of a KV head per workgroup in the rows' attention (`qsa.gq`, 0: `sdpa.gq`'s). Each head
    /// its own sums in the same order.
    pub qsa_gq: u32,
    /// Qwen4: the n-gram rows of a prompt (and of each decoded token) read ahead with `madvise(WILLNEED)` (`ngram.prefetch`, default 1).
    pub ngram_prefetch: u32,
    /// Qwen4: the n-gram records read by `pread` instead of the mapping (`ple.pread`, default 1), and the threads copying a
    /// block's rows (`ngram.threads`, default 32).
    pub ple_pread: u32,
    pub ngram_threads: u32,
    /// Qwen4's prefill: `[down; inject]` of the mixers on the int8 GEMM over that many slices of K (`q4.dnsplitk`, 0/1: none).
    pub q4_dnsplitk: u32,
    /// Retain the eight FP32 residuals per lane across the workgroup reduction.
    pub q4_hcreg: u32,
    pub moe_seg_big: u32,
    /// `moe.seg=2`: the grouped GEMM on f16 cooperative matrices (`prefill::gemm_coop_q4`), its tile `moe.segt` (digits sgm, sgn,
    /// tm, tn, stage; default 42222).
    pub moe_seg_tile: u32,
    /// P1 (plan G31): blocks of at most `prefill.smallm` rows (0: off) take the tiles `moe.segts` (the segments) and
    /// `gemm.coopq4ts` (the projections) instead of `moe.segt` and `gemm.coopq4t` (0: the same tile); the same sums in the
    /// same order by element (the K stages in order), so the same bits.
    pub moe_seg_tile_small: u32,
    pub gemm_coopq4_tile_small: u32,
    pub prefill_small_m: u32,
    /// Gemma 4's decode level (`gemma.decode`, [`crate::vk::gemma`]): `exact`, `p`, `pair` or `b`; empty: the device's default
    /// (`b` on Intel, none elsewhere).
    pub gemma_decode: String,
    /// P1(c): under `prefill.smallm`, the projections' f16 Q4 GEMMs over `gemm.coopq4ks` slices of K (0/1: none; on the small tile
    /// when given, else the `gemm.coopq4t` one), their f32 partials summed in order by `gemm_splitk_reduce`: other sums, other bits.
    pub gemm_coopq4_split_small: u32,
    /// `gemm.coopq4=1`: the prefill's projections on 16-bit cooperative matrices against their Q4_0 copies, tile `gemm.coopq4t`.
    pub gemm_coopq4: u32,
    pub gemm_coopq4_tile: u32,
    /// `gemm.coopq4mf=1`: the f16 Q4 GEMM's groups M first (`gemm_coop_q4`'s `m_first`; each weight tile read once by the
    /// groups of one column in a row): same sums, same bits. G31, E4B shapes at 2 048 rows (probe `--coopq4sweep`, 2026-12-10):
    /// 2560×20480 18.7 → 16.7 ms on 24222, 14.2 ms with the tile 84122.
    pub gemm_coopq4_mf: u32,
    /// `gemm.coopq4d=1`: the f16 Q4 GEMM's accumulators stored straight to Y (`CoopTile::direct`, no output tile in workgroup
    /// memory), not for segments nor split-K. G31, E4B 2560×20480 at 2 048 rows with M first: 12.1 → 8.0 ms (44224), 2026-12-10.
    pub gemm_coopq4_d: u32,
    /// `gemm.coopq4r` (default 0): Gemma's Q4 GEMMs by `prefill::gemm_coop_q4r` (steps of 16, turned double buffer, a dynamic
    /// bound), the value its geometry as four digits `sgm sgn tm tn` (4442: 4 × 4 subgroups of 4 × 2 accumulators).
    pub gemm_coopq4_r: u32,
    /// `gemm.coopq4rf=1`: `gemm.coopq4r` over the 16-bit copies of W when they are kept (`weights.drop=0`).
    pub gemm_coopq4_rf: u32,
    /// `gemm.coopq4ru`: the Q4 unpacking of `gemm.coopq4r` (0 a half block a lane, 1 a quarter block a lane, 3 through the sampler).
    pub gemm_coopq4_ru: u32,
    /// `gemm.coopq4rt=1` (with `gemm.coopq4rf`): the 16-bit copies of W laid out once, at the first block, by blocks of the tile's
    /// columns and steps of 16 (`prefill::retile16`), read so by `gemm.coopq4r` (no other kernel may read them then).
    pub gemm_coopq4_rt: u32,
    /// Gemma's prefill attention: blocks of at most this many rows on the scalar kernels instead of the tensor-core one
    /// (`sdpa.tcmin`, 0 = none): the shared layers' last row alone through `sdpa_tc` cost 25–36 ms a global layer on the G31,
    /// its few groups walking every key (2026-12-10).
    pub sdpa_tc_min: u32,
    /// `moe.segu`: the f16 grouped GEMM's unpacking of the Q4 nibbles (`prefill::gemm_coop_q4`'s `unpack`).
    pub moe_seg_unpack: u32,
    pub moe_plan_w: u32,
    /// Qwen3.5: the layers in the host's memory planned at load (`weights.plan`, default 1; off when `weights.host_layers` is
    /// given): the fewest last ones that let the rest fit the device's budget (`VK_EXT_memory_budget`). Gemma 4 (off when
    /// `weights.host_layers` or `weights.embed_host` is given): when the model does not fit, the embedding table, then the
    /// K/V caches of the fewest last layers, then the projections of the fewest last layers in the host's memory (`1` asked:
    /// the projections before the K/V caches; `2`: the default order).
    pub weights_plan: u32,
    /// Qwen3.5: the decode streams its layers in the host's memory (`weights.stream`, default 0): each copied by the transfer
    /// queue into one of two device slots while the compute queue runs the layers before it, the layers in the host spread
    /// over the model by `weights.plan` (double buffering).
    pub weights_stream: u32,
    /// Qwen3.5, what `weights.plan` keeps room for besides the model, allocated by the server after the load (herbert-cuda-q4's
    /// `place.*`): `place.lanes` lanes' K/V caches beside the first one, `place.snapshots` snapshots of the DeltaNet's states
    /// (default 0 both). The snapshots go to the host's memory first when the model would not fit with them
    /// (`snapshots.host=1`: there whatever the room; a request copies at most one each way).
    pub place_lanes: u32,
    pub place_snapshots: u32,
    pub snapshots_host: u32,
    pub gemm_s8_sbm: u32,
    pub gemm_s8_sbn: u32,
    /// The subgroup-scope u8 GEMM with hand-staged tiles, digits `sgm sgn tm tn ks` (`gemm.s8k=42242`: 4×2 subgroups of 2×4 tiles of 16×16, 64 bytes of K per stage); 0 = the workgroup-scope kernel. `gemm.s8ksmall` for blocks under 1024 rows (default 22222: 64×64).
    pub gemm_s8_k: u32,
    pub gemm_s8_ksmall: u32,
    /// Gemma: the prefill GEMM of each shape measured at load (`gemm.auto`), unless a `gemm.s8*` key was given (`gemm_s8_set`).
    pub gemm_auto: u32,
    pub gemm_auto_margin: u32,
    pub gemm_s8_set: bool,
    /// The measured choice per `(K, N, class of the block's rows)` ([`Tuning::rows_class`]): 0 the 16-bit GEMM, 1 the
    /// workgroup-scope u8 GEMM, otherwise the digits of a `gemm.s8k` tile.
    pub gemm_pick: Vec<(u32, u32, u8, u32)>,
    pub fuse_norm: u32,
    pub fuse_swiglu: u32,
    pub fuse_dn: u32,
    pub host_poll: u32,
}

impl Tuning {
    /// The segments' tile for a block of `m` rows (`moe.segts` under `prefill.smallm`, else `moe.segt`).
    pub fn seg_tile_for(&self, m: u32) -> u32 {
        if self.moe_seg_tile_small != 0 && m <= self.prefill_small_m { self.moe_seg_tile_small } else { self.moe_seg_tile }
    }

    /// The projections' `gemm.coopq4` tile for a block of `m` rows (`gemm.coopq4ts` under `prefill.smallm`).
    pub fn coopq4_tile_for(&self, m: u32) -> u32 {
        if self.gemm_coopq4_tile_small != 0 && m <= self.prefill_small_m { self.gemm_coopq4_tile_small } else { self.gemm_coopq4_tile }
    }

    /// Whether the prefill's projections run on int8 GEMMs (the activations quantised per row): against the per-row int8
    /// weights (`weights.q8=2`) or the Q4_0 ones (`weights.q4`, `gemm.q4`).
    pub fn int8_prefill(&self, int8: bool) -> bool {
        self.gemm_s8 != 0 && int8 && (self.weights_q8 == 2 || (self.weights_q4 != 0 && self.gemm_q4 != 0))
    }

    /// The defaults of the device: its default subgroup everywhere, one row per
    /// subgroup, the prompt token by token (the batched prefill is not wired yet).
    /// The defaults of the device: the best combination measured on its
    /// vendor , from the capabilities it reports.
    /// - prefill by blocks of 256 rows, on the best GEMM the device has:
    ///   workgroup-scope cooperative matrices staged (NV2), else subgroup-scope
    ///   ones staged (KHR bf16, wave 16 on Intel), else the SIMT v2 tiles with a
    ///   submission every 4 layers (the amdgpu watchdog);
    /// - decode with split-K attention and the sliced recurrence (16 × 16 on
    ///   Intel, 8 × 32 elsewhere), the fused norm and SwiGLU except on AMD
    ///   (−24 % on RDNA2), no logits copy when greedy;
    /// - prefill attention by tiles of queries, the block's recurrence without
    ///   a barrier (16 × 16).
    pub fn defaults(gpu: &Gpu, hidden: u32) -> Tuning {
        let mut t = Tuning::phase1(gpu);
        let amd = gpu.props.vendor_id == VENDOR_AMD;
        let intel = gpu.props.vendor_id == VENDOR_INTEL;
        t.prefill_block = 256;
        if gpu.coopmat2 {
            t.gemm = 2;
            t.coop = crate::vk::prefill::CoopTile { mt: 64, nt: 64, kt: 16, tm: 1, tn: 1, sgm: 256 / t.gemm_wave, sgn: 1, workgroup: true, stage: 2, tensor: false, direct: false };
        } else if !gpu.coopmat_half_tiles.is_empty() {
            t.gemm = 1;
            t.coop.stage = 2;
            if intel && gpu.require_subgroup && gpu.min_subgroup <= 16 && 16 <= gpu.max_subgroup {
                t.gemm_wave = 16;
            }
        } else {
            t.simt = 2;
            t.prefill_split = 4;
            // AMD, f16 build: the SIMT GEMM in packed f16, the f16 accumulators
            // added to the f32 ones every tile of 16 (prefill p3
            // Cezanne 0.8B +35 %, 4B +75 %; Raphael 0.8B +50 %, 4B +33 %; first
            // divergences from the CPU oracle where the f32 GEMM's are, within a
            // few f16 quanta). Decided on 12 October 2026.
            if amd && crate::core::half16::F16 && gpu.float16 {
                t.gemm_h16 = 1;
            }
        }
        let (slices, cols, split): (u32, u32, u32) = if intel { (16, 16, 16) } else { (8, 32, 8) };
        if (cols * slices).is_multiple_of(t.wave) {
            t.rec_slices = slices;
            t.rec_cols = cols;
        }
        t.sdpa_split = split;
        if !amd {
            t.fuse_norm = 1;
            t.fuse_swiglu = 1;
        }
        t.copy_logits = 0;
        // Prefill attention by tiles of queries, the recurrence of the block
        // without a barrier, 16 × 16 .
        t.sdpa_prefill = 1;
        // The prefill conv in 8 segments of the block per channel (:
        // 4080 0.8B p3 +14.6 %, 4B +4.6 %; Arc 0.8B +1.1 %; AMD neutral; same bits).
        t.conv_cols = 32;
        t.rec_chunk = 3;
        t.rec_pcols = 16;
        t.rec_pslices = 16;
        // NVIDIA: the prefill GEMMs walk the row tiles of a column tile first,
        // a tile of W reused while in the L2 (4080 4B gate_up 1254 →
        // 503 µs, warm 4B prefill 3260 → 4790 tok/s, tokens identical).
        if gpu.props.vendor_id == VENDOR_NVIDIA {
            // A prompt up to 1024 rows in one block: the weights read once
            // (4080, p3: 0.8B +18.8 %, 4B +14.1 % at 768 rows).
            t.prefill_block = 1024;
            // Qwen3.5-0.8B (width 1 024): blocks of 2 048 rows (pp4000
            // +2.2 %; the first divergences against the CPU move, within the
            // margins: pp2048 token 82 → 48). A measured decision.
            if hidden <= 1024 {
                t.prefill_block = 2048;
            }
            t.gemm_mfirst = 1;
            // Gemma's tensor-core attention: the heads of a KV head's group over several workgroups, the SMs filled (4080, 2 943 rows: attention 134 → 73 ms).
            t.sdpa_hg = 4;
            // Gemma's gate/up GEMM with the GeLU in its epilogue (4080, 2 943 rows: GPU 162 -> 156 ms, same bits).
            t.gemm_gelu = 1;
            // K and V in one shared tile, 32 keys a step on the 512-wide heads; the residual add and the next norm in one kernel.
            t.sdpa_alias = 1;
            // The attention of the 512-wide heads on VK_NV_cooperative_matrix2 (the batch falls back to `sdpa_tc` where the device lacks it): 16 positions
            // a group, O in f16 reported into an f32 O every 128 steps, S in f16, the row sum by reduction. Same text as `sdpa_tc` on 4k to 40k, 40k
            // 4.23 -> 3.74 s (CM2.md). `--tune sdpa.cm2=0` for the former kernel.
            t.sdpa_cm2 = 16;
            t.sdpa_cm2_hd = 512;
            t.sdpa_cm2_wg = 256;
            t.sdpa_cm2_bc = 32;
            t.sdpa_cm2_x = 960;
            t.sdpa_cm2_f = 128;
            t.sdpa_fine = 1;
            // The bf16 engine's prefill attention reads the V cache in f16 (no widening of every tile; 40 k tokens 4.61 -> 4.19 s).
            t.sdpa_v16 = 1;
            t.rows_fuse = 1;
            // The prefill recurrence reads q and k four floats at a time (wiki
            // #505: 4080 0.8B +10.4 %, 4B +5.0 %, tokens identical; neutral
            // on the Arc and the AMD iGPUs).
            t.rec_vec = 1;
            // The bf16 build: the prefill recurrence on the tensor cores (wiki
            // #506: 4080 prefill +10 to +17 % over f32, tokens in the margins).
            if crate::spv::ACT_BF16 && gpu.coopmat_half_tiles.contains(&(16, 16, 16)) && t.wave == 32 {
                t.rec_chunk = 4;
            }
            // The DeltaNet projection padded to a multiple of 64 columns (zero
            // weights): 64 × 64 tiles for the 0.8B's 8224 (4080
            // projection 4.02 → 3.34 ms per block, tokens identical).
            t.proj_pad = 64;
            // The prompt's blocks queued without a host round trip, recorded by
            // pieces of 32 operations while the GPU runs (0.8B p4
            // +4.4 %, p3 within the noise; tokens identical).
            t.prefill_pipe = 3;
            // The prefill attention on the tensor cores (4080 0.8B
            // p4 32 314 → 45 613 tok/s, 4B p4 8 180 → 9 944, tokens in the margins).
            let bytes = crate::vk::fatc::shared_bytes(crate::vk::types::AttnShape::QWEN35_0_8B, 32, 1, crate::vk::fatc::QT);
            if gpu.coopmat_half_tiles.contains(&(16, 16, 16)) && t.wave == 32 && bytes <= gpu.props.limits.max_compute_shared_memory_size {
                t.sdpa_prefill = 2;
                t.sdpa_bk = 32;
                // Q's fragments loaded once into registers (attention
                // per block 4B p4 4 593 → 4 018 µs, tokens identical).
                t.sdpa_qreg = 1;
            }
            if gpu.coopmat2 {
                // A K depth of 64 per step, unstaged: every prefill projection
                // 1.4–2.3× faster than 64 × 64 × 16 staged on the 4080 (4B gate_up
                // 524 → 279 µs), same errors .
                let wg = |mt: u32, nt: u32| crate::vk::prefill::CoopTile { mt, nt, kt: 64, tm: 1, tn: 1, sgm: 256 / t.gemm_wave, sgn: 1, workgroup: true, stage: 0, tensor: false, direct: false };
                t.coop = wg(64, 64);
                // 0.8B, N = 1024: 32 × 64 tiles, 512 groups for 76 SMs (:
                // down 2 460 → 2 286 µs, out 1 511 → 1 401 µs per block of 1024 rows).
                t.coop_shapes = vec![(3584, 1024, wg(32, 64)), (2048, 1024, wg(32, 64))];
                // The epilogue straight from the accumulators
                // (4B pp4000 +1.3 %, 0.8B +2.5 %, tokens identical).
                t.gemm_direct = 1;
            }
        }
        t
    }

    /// The first, plain versions of phase 1: the prompt token by token, one
    /// group per head and per state column, nothing fused. `--tune preset=phase1`.
    pub fn phase1(gpu: &Gpu) -> Tuning {
        // The first bf16 tile the driver lists, when there is one.
        let (mt, nt, kt) = gpu.coopmat_half_tiles.first().copied().unwrap_or((16, 16, 16));
        Tuning {
            wave: gpu.subgroup,
            matvec_wave: gpu.subgroup,
            matvec_rows: 1,
            matvec_rows_gelu: 2,
            prefill_block: 1,
            prefill_chunk: 0,
            prefill_auto: 1,
            prefill_block_set: false,
            prefill_budget: 2500,
            prefill_split: 0,
            rec_slices: 0,
            rec_cols: 32,
            sdpa_split: 0,
            sdpa_splitg: 0,
            sdpa_gq: 0,
            sdpa_ds: 1,
            sdpa_v16: 0,
            sdpa_s16: 0,
            sdpa_pvt: 0,
            sdpa_pvo: 0,
            vision_tc: 1,
            vision_qt: 4,
            audio_attn: 2,
            sdpa_simt: 1,
            sdpa_prefill: 0,
            gemma_sdpa: 1,
            rec_chunk: 0,
            rec_pcols: 0,
            rec_pslices: 0,
            rec_vec: 0,
            rec_stage: 0,
            rec_pair: 0,
            conv_cols: 0,
            proj_pad: 0,
            norm_parts: 8,
            route_rank: 0,
            q4_dnrows: 0,
            q4_dnsplit: 0,
            q4_dncl: 0,
            q4_uprows: 0,
            q4_upcl: 0,
            q4_upfuse: 0,
            q4_preparts: 0,
            q4_dnunroll: 0,
            q4_eucl: 0,
            q4_euunroll: 0,
            q4_edcl: 0,
            q4_edunroll: 0,
            q4_sdcl: 0,
            q4_sdfuse: 0,
            q4_outfuse: 0,
            q4_edswiglu: 0,
            q4_overlap: 0,
            q4_dnexact: 0,
            q4_osplit: 0,
            q4_psplit: 0,
            q4_sgsplit: 0,
            q4_eusplit: 0,
            q4_dnact: 0,
            q4_dnfuse: 0,
            q4_glu: 0,
            q4_actsh: 0,
            q4_pair: 0,
            q4_dot: 0,
            q4_pf: 0,
            q4_edrows: 0,
            q4_prows: 0,
            q4_orows: 0,
            q4_pfg: 0,
            q4_pfu: 0,
            norm_v4: 1,
            norm_fuse: 0,
            prefill_pipe: 0,
            prefill_sg: 0,
            sdpa_bq: 16,
            sdpa_bk: 32,
            sdpa_qt: 1,
            sdpa_qreg: 0,
            kv_bits: 16,
            kv_pair: 0,
            sdpa_direct: 0,
            sdpa_vt: 0,
            sdpa_dr: 1,
            sdpa_dr_hd: 0,
            sdpa_dr_other: 1,
            sdpa_g: 0,
            sdpa_g_hd: 0,
            sdpa_hg: 64,
            sdpa_lazy: 0,
            sdpa_pre: 0,
            rows_fuse: 0,
            sdpa_alias: 0,
            sdpa_fine: 0,
            sdpa_cm2: 0,
            sdpa_spec: 0,
            sdpa_spec_hd: 0,
            sdpa_cm2_bc: 32,
            sdpa_cm2_wg: 128,
            sdpa_cm2_hd: 0,
            sdpa_cm2_x: 0,
            sdpa_cm2_f: 8,
            gate_res: 0,
            gemm_gelu: 0,
            gelu_nt: 32,
            gemm: 0,
            gemm_wave: gpu.subgroup,
            coop: crate::vk::prefill::CoopTile { mt, nt, kt, tm: 2, tn: 2, sgm: 2, sgn: 2, workgroup: false, stage: 0, tensor: false, direct: false },
            coop_shapes: Vec::new(),
            copy_logits: 1,
            simt: 1,
            simt_k: 16,
            simt_r: 0,
            gemm_mfirst: 0,
            gemm_order: 0,
            gemm_tuiles: Vec::new(),
            gemm_pack: 0,
            gemm_direct: 0,
            gemm_h16: 0,
            weights_local: 0,
            weights_ro: 0,
            // The int8 copies are not built by default here: the Q4_0 ones serve the decode and the prefill.
            weights_q8: 0,
            weights_q4: 1,
            gemm_q4: 1,
            weights_q4cvt: 1,
            weights_range: 0,
            matvec_rows_q4: 4,
            matvec_rows_gelu_q4: 4,
            fuse_gelu_q4: 0,
            gemm_q4_abl: 0,
            gemm_q4_ax: 0,
            gemm_q4_rs: 0,
            gemm_q4_sg: 0,
            weights_q4_tower: 0,
            load_touch: 0,
            matvec_q4_wg: 0,
            prefill_prebuild: 0,
            prefill_shared: 1,
            prefill_last: 0,
            gemm_s8: 1,
            gemm_s8_bm: 128,
            gemm_s8_bn: 256,
            gemm_s8_wg: 256,
            gemm_s8_kt: 32,
            gemm_s8_small: 1,
            weights_drop: 1,
            weights_mix: 0,
            weights_row8: 0,
            weights_ex8: 0,
            weights_refine: 0,
            weights_expand: 0,
            weights_embed_host: 0,
            weights_host_layers: String::new(),
            ple_ngram: String::new(),
            weights_host_parts: "all".into(),
            weights_host_stage: 1,
            weights_experts_host: String::new(),
            weights_kv_host: String::new(),
            moe_cache: 0,
            moe_route: 0,
            moe_overlap: 0,
            moe_gelu: 0,
            norm_chain: 0,
            q4_opt: crate::vk::kernels::Q4Opt::default(),
            matvec_ksplit: 0,
            moe_pair: 0,
            q4_pre: 0,
            q4_l2: 0,
            q4_opre: 0,
            norm_unroll: 0,
            attn_overlap: 0,
            auto_decode: 1,
            auto_sdpa: 1,
            moe_plan: 1,
            moe_seg: 1,
            moe_grid: 0,
            moe_single: 0,
            moe_wave: 64,
            moe_s8t: 0,
            moe_qax: 3,
            moe_pack: 0,
            moe_combine: 0,
            moe_routewave: 0,
            moe_frag: 0,
            moe_dfrag: 0,
            moe_mfrag: 0,
            moe_cold: 0,
            moe_direct: 0,
            moe_tilepack: 0,
            moe_decode: 0,
            moe_gather: 0,
            qsa: 1,
            mtp_draft: 0,
            mtp_vocab: 32768,
            mtp_rows: 1,
            mtp_direct: 1,
            mtp_keep: 1,
            mtp_share: 1,
            mtp_block: 1,
            mtp_probe: 32,
            mtp_inline: 2,
            mtp_min: 64,
            qsa_rows: 1,
            qsa_batch: 16,
            qsa_radix: 0,
            qsa_direct: 0,
            qsa_fuse: 0,
            qsa_gq: 0,
            ngram_prefetch: 1,
            ple_pread: 1,
            ngram_threads: 32,
            q4_dnsplitk: 0,
            q4_hcreg: 0,
            moe_seg_big: 0,
            moe_seg_tile: 24222,
            moe_seg_tile_small: 0,
            gemm_coopq4_tile_small: 0,
            prefill_small_m: 0,
            gemma_decode: String::new(),
            gemm_coopq4_split_small: 0,
            gemm_coopq4: 0,
            gemm_coopq4_tile: 24222,
            gemm_coopq4_mf: 0,
            gemm_coopq4_d: 0,
            gemm_coopq4_r: 0,
            gemm_coopq4_rf: 0,
            gemm_coopq4_ru: 0,
            gemm_coopq4_rt: 0,
            sdpa_tc_min: 0,
            moe_seg_unpack: 0,
            moe_plan_w: 10,
            weights_plan: 1,
            weights_stream: 0,
            place_lanes: 0,
            place_snapshots: 0,
            snapshots_host: 0,
            gemm_s8_sbm: 32,
            gemm_s8_sbn: 64,
            gemm_s8_k: 42242,
            gemm_s8_ksmall: 22222,
            gemm_auto: 1,
            gemm_auto_margin: 3,
            gemm_s8_set: false,
            gemm_pick: Vec::new(),
            fuse_norm: 0,
            fuse_swiglu: 0,
            fuse_dn: 0,
            host_poll: 0,
            state_f32: 0,
        }
    }

    /// The device's defaults (or `preset=phase1`), then the other overrides in order.
    /// `hidden`: the model's width (some defaults depend on the model's size).
    pub fn for_device(gpu: &Gpu, overrides: &[String], hidden: u32) -> Result<Tuning> {
        let phase1 = overrides.iter().any(|o| o == "preset=phase1");
        let mut t = if phase1 { Tuning::phase1(gpu) } else { Tuning::defaults(gpu, hidden) };
        let rest: Vec<String> = overrides.iter().filter(|o| *o != "preset=phase1" && !o.starts_with("f16.pack=")).cloned().collect();
        // f32 → f16 rounding: integer arithmetic by default (exact, checked on all 2^32 patterns). `f16.pack=1`: the device's
        // PackHalf2x16, which rounds alike but lets the NVIDIA compiler compute the f32 before it in half precision.
        let mut hw = false;
        if let Some(v) = overrides.iter().find_map(|o| o.strip_prefix("f16.pack=")) {
            hw = match v {
                "1" | "hw" => true,
                "0" | "int" => false,
                _ => return Err(HerbertError::Config(format!("--tune f16.pack={v}: 0 (integer) or 1 (PackHalf2x16) expected"))),
            };
        }
        crate::spv::F16_HW.store(hw && crate::core::half16::F16, std::sync::atomic::Ordering::Relaxed);
        t.apply(&rest)?;
        // Gemma's tensor-core attention needs 16 × 16 × 16 half matrices and subgroups of 32, or 8 × 16 × 16 ones and subgroups
        // of 16 it can require (Intel's Xe2 under ANV: tiles of 8 rows).
        // The prefill kernels run at 32 where the device offers it (`prefill.sg`), whatever the decode's size.
        let wave32 = gpu.subgroup == 32 || (t.prefill_sg == 0 && gpu.coopmat && gpu.require_subgroup && (gpu.min_subgroup..=gpu.max_subgroup).contains(&32)) || t.prefill_sg == 32;
        let m8 = gpu.coopmat_half_tiles.contains(&(8, 16, 16)) && gpu.require_subgroup && (gpu.min_subgroup..=gpu.max_subgroup).contains(&16);
        if !((gpu.coopmat_half_tiles.contains(&(16, 16, 16)) && wave32) || m8) {
            t.gemma_sdpa = 0;
        }
        t.check(gpu)?;
        Ok(t)
    }

    /// The subgroup size of Qwen's prefill kernels (`prefill.sg`): 32 where the device offers it, has cooperative matrices and
    /// its decode runs at another size (the tensor-core attention and recurrence are wave32), else the decode's (`wave`).
    pub fn prefill_wave(&self, gpu: &Gpu) -> u32 {
        match self.prefill_sg {
            0 if self.wave != 32 && gpu.coopmat && gpu.require_subgroup && (gpu.min_subgroup..=gpu.max_subgroup).contains(&32) => 32,
            0 => self.wave,
            n => n,
        }
    }

    /// Apply `key=value` overrides.
    pub fn apply(&mut self, overrides: &[String]) -> Result<()> {
        for o in overrides {
            if o == "gemm=2" {
                // Workgroup scope: one 64 × 64 matrix per group of 256 invocations.
                self.coop = crate::vk::prefill::CoopTile { mt: 64, nt: 64, kt: 16, tm: 1, tn: 1, sgm: 256 / self.gemm_wave, sgn: 1, workgroup: true, stage: 0, tensor: false, direct: false };
            }
            let (k, v) = o.split_once('=').ok_or_else(|| HerbertError::Config(format!("--tune {o}: key=value expected")))?;
            // `gemm.tile=K,N,mt,nt,kt,stage`: the workgroup-scope tile of one GEMM shape.
            if k == "gemm.tile" {
                let f: Vec<u32> = v.split(',').map(|x| x.parse()).collect::<std::result::Result<_, _>>().map_err(|e| HerbertError::Config(format!("--tune {o}: {e}")))?;
                let [kd, n, mt, nt, kt, stage] = f[..] else {
                    return Err(HerbertError::Config(format!("--tune {o}: gemm.tile=K,N,mt,nt,kt,stage expected")));
                };
                let t = crate::vk::prefill::CoopTile { mt, nt, kt, tm: 1, tn: 1, sgm: 256 / self.gemm_wave, sgn: 1, workgroup: true, stage, tensor: false, direct: false };
                self.coop_shapes.retain(|&(a, b, _)| (a, b) != (kd, n));
                self.coop_shapes.push((kd, n, t));
                continue;
            }
            if k == "gemm.tuile" {
                let f: Vec<u32> = v.split(',').map(|x| x.parse()).collect::<std::result::Result<_, _>>().map_err(|e| HerbertError::Config(format!("--tune {o}: {e}")))?;
                let [kd, n, min, tile, order, bits] = f[..] else {
                    return Err(HerbertError::Config(format!("--tune {o}: gemm.tuile=K,N,MIN,TILE,ORDER,BITS expected")));
                };
                self.gemm_tuiles.retain(|t| (t.0, t.1, t.2) != (kd, n, min));
                self.gemm_tuiles.push((kd, n, min, tile, order, bits));
                continue;
            }
            if k == "weights.host_layers" {
                self.weights_host_layers = v.to_string();
                continue;
            }
            if k == "ple.ngram" {
                self.ple_ngram = v.to_string();
                continue;
            }
            if k == "gemma.decode" {
                if !matches!(v, "exact" | "p" | "pair" | "b") {
                    return Err(HerbertError::Config(format!("--tune {o}: gemma.decode=exact|p|pair|b expected")));
                }
                self.gemma_decode = v.to_string();
                continue;
            }
            if k == "weights.experts_host" {
                self.weights_experts_host = v.to_string();
                continue;
            }
            if k == "weights.kv_host" {
                self.weights_kv_host = v.to_string();
                continue;
            }
            if k == "state" {
                self.state_f32 = match v {
                    "f32" => 1,
                    "16bit" => 0,
                    _ if v == crate::core::half16::NAME => 0,
                    _ => return Err(HerbertError::Config(format!("--tune {o}: state=f32 or state=16bit ({}) expected", crate::core::half16::NAME))),
                };
                continue;
            }
            if k == "weights.host_parts" {
                self.weights_host_parts = v.to_string();
                continue;
            }
            let n: u32 = v.parse().map_err(|e| HerbertError::Config(format!("--tune {o}: {e}")))?;
            // A tile set by hand is the tile of every shape.
            if matches!(k, "gemm" | "gemm.wave" | "gemm.mt" | "gemm.nt" | "gemm.kt" | "gemm.tm" | "gemm.tn" | "gemm.sgm" | "gemm.sgn" | "gemm.stage" | "gemm.tensor" | "gemm.wg") {
                self.coop_shapes.clear();
            }
            match k {
                "wave" => self.wave = n,
                "matvec.wave" => self.matvec_wave = n,
                "matvec.rows" => self.matvec_rows = n,
                "matvec.rowsg" => self.matvec_rows_gelu = n,
                "prefill.block" => {
                    self.prefill_block = n;
                    self.prefill_block_set = true;
                }
                "prefill.auto" => self.prefill_auto = n,
                "prefill.budget" => self.prefill_budget = n,
                "gemm.auto" => self.gemm_auto = n,
                "gemm.automargin" => self.gemm_auto_margin = n,
                "prefill.split" => self.prefill_split = n,
                "rec.slices" => self.rec_slices = n,
                "rec.cols" => self.rec_cols = n,
                "sdpa.split" => self.sdpa_split = n,
                "sdpa.splitg" => self.sdpa_splitg = n,
                "sdpa.gq" => self.sdpa_gq = n,
                "sdpa.ds" => self.sdpa_ds = n,
                "sdpa.v16" => self.sdpa_v16 = n,
                "sdpa.s16" => self.sdpa_s16 = n,
                "sdpa.pvt" => self.sdpa_pvt = n,
                "sdpa.pvo" => self.sdpa_pvo = n,
                "vision.tc" => self.vision_tc = n,
                "vision.qt" => self.vision_qt = n,
                "audio.attn" => self.audio_attn = n,
                "sdpa.simt" => self.sdpa_simt = n,
                "sdpa.prefill" => self.sdpa_prefill = n,
                "gemma.sdpa" => self.gemma_sdpa = n,
                "rec.chunk" => self.rec_chunk = n,
                "rec.pcols" => self.rec_pcols = n,
                "rec.pslices" => self.rec_pslices = n,
                "rec.vec" => self.rec_vec = n,
                "rec.stage" => self.rec_stage = n,
                "rec.pair" => self.rec_pair = n,
                "conv.cols" => self.conv_cols = n,
                "proj.pad" => self.proj_pad = n,
                "norm.parts" => self.norm_parts = n.max(1),
                "route.rank" => self.route_rank = n,
                "q4.dnrows" => self.q4_dnrows = n,
                "q4.dnsplit" => self.q4_dnsplit = n,
                "q4.dncl" => self.q4_dncl = n,
                "q4.uprows" => self.q4_uprows = n,
                "q4.upcl" => self.q4_upcl = n,
                "q4.upfuse" => self.q4_upfuse = n,
                "q4.preparts" => self.q4_preparts = n,
                "q4.dnunroll" => self.q4_dnunroll = n,
                "q4.eucl" => self.q4_eucl = n,
                "q4.euunroll" => self.q4_euunroll = n,
                "q4.edcl" => self.q4_edcl = n,
                "q4.edunroll" => self.q4_edunroll = n,
                "q4.sdcl" => self.q4_sdcl = n,
                "q4.sdfuse" => self.q4_sdfuse = n,
                "q4.outfuse" => self.q4_outfuse = n,
                "q4.edswiglu" => self.q4_edswiglu = n,
                "q4.overlap" => self.q4_overlap = n,
                "q4.dnexact" => self.q4_dnexact = n,
                "q4.osplit" => self.q4_osplit = n,
                "q4.psplit" => self.q4_psplit = n,
                "q4.sgsplit" => self.q4_sgsplit = n,
                "q4.eusplit" => self.q4_eusplit = n,
                "q4.dnact" => self.q4_dnact = n,
                "q4.dnfuse" => self.q4_dnfuse = n,
                "q4.glu" => self.q4_glu = n,
                "q4.actsh" => self.q4_actsh = n,
                "q4.pair" => self.q4_pair = n,
                // Qwen4 reads `q4_dot` (its engine, `spv::set_q4_dot`), Gemma `q4_opt.dot` (vk-g31-decode): one key, each model its field.
                "q4.dot" => {
                    self.q4_dot = n;
                    self.q4_opt.dot = n;
                }
                "q4.pf" => self.q4_pf = n,
                "q4.edrows" => self.q4_edrows = n,
                "q4.prows" => self.q4_prows = n,
                "q4.orows" => self.q4_orows = n,
                "q4.pfg" => self.q4_pfg = n,
                "q4.pfu" => self.q4_pfu = n,
                "norm.v4" => self.norm_v4 = n,
                "norm.fuse" => self.norm_fuse = n,
                "prefill.pipe" => self.prefill_pipe = n,
                "prefill.sg" => self.prefill_sg = n,
                "sdpa.bq" => self.sdpa_bq = n,
                "sdpa.bk" => self.sdpa_bk = n,
                "sdpa.qt" => self.sdpa_qt = n,
                "sdpa.qreg" => self.sdpa_qreg = n,
                "kv.bits" => self.kv_bits = n,
                "kv.pair" => self.kv_pair = n,
                "sdpa.direct" => self.sdpa_direct = n,
                "sdpa.vt" => self.sdpa_vt = n,
                "sdpa.dr" => self.sdpa_dr = n.max(1),
                "sdpa.drhd" => self.sdpa_dr_hd = n,
                "sdpa.dro" => self.sdpa_dr_other = n.max(1),
                "sdpa.g" => self.sdpa_g = n,
                "sdpa.ghd" => self.sdpa_g_hd = n,
                "sdpa.hg" => self.sdpa_hg = n,
                "sdpa.lazy" => self.sdpa_lazy = n,
                "sdpa.pre" => self.sdpa_pre = n,
                "rows.fuse" => self.rows_fuse = n,
                "sdpa.alias" => self.sdpa_alias = n,
                "sdpa.fine" => self.sdpa_fine = n,
                "sdpa.cm2" => self.sdpa_cm2 = n,
                "sdpa.spec" => self.sdpa_spec = n,
                "sdpa.spechd" => self.sdpa_spec_hd = n,
                "sdpa.cm2bc" => self.sdpa_cm2_bc = n,
                "sdpa.cm2wg" => self.sdpa_cm2_wg = n,
                "sdpa.cm2hd" => self.sdpa_cm2_hd = n,
                "sdpa.cm2x" => self.sdpa_cm2_x = n,
                "sdpa.cm2f" => self.sdpa_cm2_f = n,
                "gate.res" => self.gate_res = n,
                "gemm.gelu" => self.gemm_gelu = n,
                "gemm.gelunt" => self.gelu_nt = n,
                "gemm" => self.gemm = n,
                "gemm.wave" => self.gemm_wave = n,
                "gemm.shapes" => {
                    if n == 0 {
                        self.coop_shapes.clear();
                    }
                }
                "gemm.mt" => self.coop.mt = n,
                "gemm.nt" => self.coop.nt = n,
                "gemm.kt" => self.coop.kt = n,
                "gemm.tm" => self.coop.tm = n,
                "gemm.tn" => self.coop.tn = n,
                "gemm.sgm" => self.coop.sgm = n,
                "gemm.sgn" => self.coop.sgn = n,
                "gemm.stage" => self.coop.stage = n,
                "gemm.tensor" => self.coop.tensor = n != 0,
                "gemm.wg" => self.coop.workgroup = n != 0,
                "copy.logits" => self.copy_logits = n,
                "gemm.simt" => self.simt = n,
                "gemm.simtk" => self.simt_k = n,
                "gemm.simtr" => self.simt_r = n,
                "gemm.mfirst" => self.gemm_mfirst = n,
                "gemm.order" => self.gemm_order = n,
                "gemm.pack" => self.gemm_pack = n,
                "gemm.direct" => self.gemm_direct = n,
                "gemm.h16" => self.gemm_h16 = n,
                "weights.local" => self.weights_local = n,
                "weights.ro" => self.weights_ro = n,
                "weights.q8" => self.weights_q8 = n,
                "weights.q4" => self.weights_q4 = n,
                "gemm.q4" => self.gemm_q4 = n,
                "weights.q4cvt" => self.weights_q4cvt = n,
                "weights.range" => self.weights_range = n,
                "matvec.rows4" => self.matvec_rows_q4 = n,
                "matvec.rowsg4" => self.matvec_rows_gelu_q4 = n,
                "fuse.gelu4" => self.fuse_gelu_q4 = n,
                "gemm.q4abl" => self.gemm_q4_abl = n,
                "gemm.q4ax" => self.gemm_q4_ax = n,
                "gemm.q4rs" => self.gemm_q4_rs = n,
                "gemm.q4sg" => self.gemm_q4_sg = n,
                "weights.q4tower" => self.weights_q4_tower = n,
                "load.touch" => self.load_touch = n,
                "matvec.q4wg" => self.matvec_q4_wg = n,
                "prefill.prebuild" => self.prefill_prebuild = n,
                "prefill.shared" => self.prefill_shared = n,
                "prefill.last" => self.prefill_last = n,
                "gemm.s8" => {
                    self.gemm_s8 = n;
                    self.gemm_s8_set = true;
                }
                "gemm.s8bm" => self.gemm_s8_bm = n,
                "gemm.s8bn" => self.gemm_s8_bn = n,
                "gemm.s8wg" => self.gemm_s8_wg = n,
                "gemm.s8kt" => self.gemm_s8_kt = n,
                "gemm.s8small" => self.gemm_s8_small = n,
                "weights.drop" => self.weights_drop = n,
                "weights.mix" => self.weights_mix = n,
                "weights.row8" => self.weights_row8 = n,
                "weights.ex8" => self.weights_ex8 = n,
                "weights.refine" => self.weights_refine = n,
                "weights.expand" => self.weights_expand = n,
                "weights.embed_host" => self.weights_embed_host = n,
                "weights.host_stage" => self.weights_host_stage = n,
                "moe.cache" => self.moe_cache = n,
                "moe.route" => self.moe_route = n,
                "moe.overlap" => self.moe_overlap = n,
                "moe.gelu" => self.moe_gelu = n,
                "norm.chain" => self.norm_chain = n,
                "q4.wg" => self.q4_opt.wg = n,
                "q4.unroll" => self.q4_opt.unroll = n.max(1),
                "q4.ksplit" => self.q4_opt.ksplit = n.max(1),
                "q4.persist" => self.q4_opt.persist = n,
                "matvec.ksplit" => self.matvec_ksplit = n,
                "moe.pair" => self.moe_pair = n,
                "q4.pre" => self.q4_pre = n,
                "q4.l2" => self.q4_l2 = n,
                "q4.opre" => self.q4_opre = n,
                "norm.unroll" => self.norm_unroll = n,
                "attn.overlap" => self.attn_overlap = n,
                "auto.decode" => self.auto_decode = n,
                "auto.sdpa" => self.auto_sdpa = n,
                "moe.plan" => self.moe_plan = n,
                "moe.seg" => self.moe_seg = n,
                "moe.grid" => self.moe_grid = n,
                "moe.single" => self.moe_single = n,
                "moe.wave" => self.moe_wave = n,
                "moe.s8t" => self.moe_s8t = n,
                "moe.qax" => self.moe_qax = n,
                "moe.pack" => self.moe_pack = n,
                "moe.combine" => self.moe_combine = n,
                "moe.routewave" => self.moe_routewave = n,
                "moe.frag" => self.moe_frag = n,
                "moe.dfrag" => self.moe_dfrag = n,
                "moe.mfrag" => self.moe_mfrag = n,
                "moe.cold" => self.moe_cold = n,
                "moe.direct" => self.moe_direct = n,
                "moe.tilepack" => self.moe_tilepack = n,
                "moe.decode" => self.moe_decode = n,
                "moe.gather" => self.moe_gather = n,
                "qsa" => self.qsa = n,
                "mtp.draft" => self.mtp_draft = n,
                "mtp.vocab" => self.mtp_vocab = n,
                "mtp.rows" => self.mtp_rows = n,
                "mtp.direct" => self.mtp_direct = n,
                "mtp.keep" => self.mtp_keep = n,
                "mtp.share" => self.mtp_share = n,
                "mtp.block" => self.mtp_block = n,
                "mtp.probe" => self.mtp_probe = n,
                "mtp.inline" => self.mtp_inline = n,
                "mtp.min" => self.mtp_min = n,
                "qsa.rows" => self.qsa_rows = n,
                "qsa.radix" => self.qsa_radix = n,
                "qsa.batch" => self.qsa_batch = n.max(1),
                "qsa.direct" => self.qsa_direct = n,
                "qsa.fuse" => self.qsa_fuse = n,
                "qsa.gq" => self.qsa_gq = n,
                "ngram.prefetch" => self.ngram_prefetch = n,
                "ple.pread" => self.ple_pread = n,
                "ngram.threads" => self.ngram_threads = n.max(1),
                "q4.dnsplitk" => self.q4_dnsplitk = n,
                "q4.hcreg" => self.q4_hcreg = n,
                "moe.segbig" => self.moe_seg_big = n,
                "moe.segt" => self.moe_seg_tile = n,
                "moe.segts" => self.moe_seg_tile_small = n,
                "gemm.coopq4ts" => self.gemm_coopq4_tile_small = n,
                "prefill.smallm" => self.prefill_small_m = n,
                "gemm.coopq4ks" => self.gemm_coopq4_split_small = n,
                "gemm.coopq4" => self.gemm_coopq4 = n,
                "gemm.coopq4t" => self.gemm_coopq4_tile = n,
                "gemm.coopq4mf" => self.gemm_coopq4_mf = n,
                "gemm.coopq4d" => self.gemm_coopq4_d = n,
                "gemm.coopq4r" => self.gemm_coopq4_r = n,
                "gemm.coopq4rf" => self.gemm_coopq4_rf = n,
                "gemm.coopq4ru" => self.gemm_coopq4_ru = n,
                "gemm.coopq4rt" => self.gemm_coopq4_rt = n,
                "sdpa.tcmin" => self.sdpa_tc_min = n,
                "moe.segu" => self.moe_seg_unpack = n,
                "moe.planw" => self.moe_plan_w = n,
                "weights.plan" => self.weights_plan = n,
                "weights.stream" => self.weights_stream = n,
                "place.lanes" => self.place_lanes = n,
                "place.snapshots" => self.place_snapshots = n,
                "snapshots.host" => self.snapshots_host = n,
                "gemm.s8sbm" => self.gemm_s8_sbm = n,
                "gemm.s8sbn" => self.gemm_s8_sbn = n,
                "gemm.s8k" => {
                    self.gemm_s8_k = n;
                    self.gemm_s8_set = true;
                }
                "gemm.s8ksmall" => {
                    self.gemm_s8_ksmall = n;
                    self.gemm_s8_set = true;
                }
                "fuse.norm" => self.fuse_norm = n,
                "fuse.swiglu" => self.fuse_swiglu = n,
                "fuse.dn" => self.fuse_dn = n,
                "host.poll" => self.host_poll = n,
                _ => return Err(HerbertError::Config(format!("--tune: unknown key {k}"))),
            }
        }
        if self.conv_cols > 0 && (!256u32.is_multiple_of(self.conv_cols) || !self.conv_cols.is_power_of_two()) {
            return Err(HerbertError::Config(format!("--tune conv.cols={}: a power of two dividing 256", self.conv_cols)));
        }
        if self.proj_pad > 1 && !self.proj_pad.is_multiple_of(8) {
            return Err(HerbertError::Config(format!("--tune proj.pad={}: a multiple of 8 (or 0)", self.proj_pad)));
        }
        if self.matvec_rows == 0 || self.prefill_block == 0 {
            return Err(HerbertError::Config("--tune: matvec.rows and prefill.block are at least 1".into()));
        }
        Ok(())
    }

    /// The measured choice of the prefill GEMM `(K, N)` for a block of `m` rows ([`Tuning::gemm_pick`]), when there is one.
    pub fn pick_for(&self, kdim: u32, n: u32, m: u32) -> Option<u32> {
        let class = Tuning::rows_class(m);
        let find = |class: u8| self.gemm_pick.iter().find(|&&(k, nn, c, _)| k == kdim && nn == n && c == class).map(|p| p.3);
        // Blocks of 2 048 rows and more take those of 1 024 when they were not measured at their size.
        find(class).or_else(|| if class == 3 { find(2) } else { None })
    }

    /// The class of a prefill block of `m` rows for the measured GEMM choices: 0 under 256 rows, 1 under 1 024 (both take the
    /// `gemm.s8ksmall` tiles), 2 under 2 048 and 3 from 2 048 (the `gemm.s8k` ones).
    pub fn rows_class(m: u32) -> u8 {
        if m >= 2048 {
            3
        } else if m >= 1024 {
            2
        } else if m >= 256 {
            1
        } else {
            0
        }
    }

    /// Take a choice of the prefill GEMM for blocks of 1 024 rows and more (`large`) or fewer: 0 the 16-bit GEMM, 1 the
    /// workgroup-scope u8 GEMM, otherwise the digits of the int8 tile.
    pub fn take_pick(&mut self, large: bool, pick: u32) {
        let tile = if pick == 1 { 0 } else { pick };
        match (pick, large) {
            (0, _) => self.gemm_s8 = 0,
            (_, true) => self.gemm_s8_k = tile,
            (_, false) => self.gemm_s8_ksmall = tile,
        }
    }

    /// The cooperative-matrix tile for a GEMM of `n` columns: `nt` halved until
    /// it divides `n` (a tile is then entirely inside or entirely past the edge).
    pub fn coop_for(&self, kdim: u32, n: u32) -> crate::vk::prefill::CoopTile {
        let direct = self.gemm_direct != 0;
        if let Some(&(_, _, t)) = self.coop_shapes.iter().find(|&&(k, nn, _)| k == kdim && nn == n) {
            return crate::vk::prefill::CoopTile { direct, ..t };
        }
        let mut t = self.coop;
        t.direct = direct;
        // Tensor layouts handle the edge themselves.
        while !t.tensor && !n.is_multiple_of(t.nt) && t.nt > 16 {
            t.nt /= 2;
        }
        t
    }

    /// Check the waves against the device.
    pub fn check(&self, gpu: &Gpu) -> Result<()> {
        if self.gemm_h16 > 0 {
            let why = if !crate::core::half16::F16 {
                Some("needs the f16 feature (the 16-bit format must be f16)")
            } else if !gpu.float16 {
                Some("needs shaderFloat16 on the device")
            } else if self.gemm >= 1 || self.simt != 2 {
                Some("applies to the SIMT GEMM of layout 2 (gemm=0, gemm.simt=2)")
            } else {
                None
            };
            if let Some(why) = why {
                return Err(HerbertError::Config(format!("--tune gemm.h16 (the SIMT GEMM in packed f16) {why}")));
            }
        }
        if self.rec_chunk == 4 {
            let why = if !crate::spv::ACT_BF16 {
                Some("needs the bf16 feature (cargo build --features bf16)".to_string())
            } else if !gpu.coopmat_half_tiles.contains(&(16, 16, 16)) {
                Some(format!("needs bf16 cooperative matrices of 16 × 16 × 16 (the device has {:?})", gpu.coopmat_half_tiles))
            } else if self.prefill_wave(gpu) != 32 {
                Some(format!("needs prefill subgroups of 32 (prefill.sg resolves to {})", self.prefill_wave(gpu)))
            } else if self.prefill_block > 1 && !self.prefill_block.is_multiple_of(crate::vk::dntc::C) {
                Some(format!("needs prefill.block a multiple of {}", crate::vk::dntc::C))
            } else {
                None
            };
            if let Some(why) = why {
                return Err(HerbertError::Config(format!("--tune rec.chunk=4 (the recurrence on the tensor cores) {why}")));
            }
        }
        if self.sdpa_prefill == 2 {
            let lim = &gpu.props.limits;
            // Qwen3.5's attention: head_dim 256, four query heads per KV head.
            let bytes = crate::vk::fatc::shared_bytes(crate::vk::types::AttnShape::QWEN35_0_8B, self.sdpa_bk, self.sdpa_qt, crate::vk::fatc::wave(gpu) / 2);
            let why = if !crate::vk::fatc::fits(gpu, self.prefill_wave(gpu)) {
                Some(format!(
                    "needs half cooperative matrices of 16 × 16 × 16 and prefill subgroups of 32 (prefill.sg resolves to {}), or 8 × 16 × 16 ones and subgroups of 16 (the device has {:?})",
                    self.prefill_wave(gpu),
                    gpu.coopmat_half_tiles
                ))
            } else if self.sdpa_bk != 16 && self.sdpa_bk != 32 {
                Some(format!("takes sdpa.bk=16 or 32 (sdpa.bk={})", self.sdpa_bk))
            } else if self.sdpa_qt != 1 && self.sdpa_qt != 2 {
                Some(format!("takes sdpa.qt=1 or 2 (sdpa.qt={})", self.sdpa_qt))
            } else if self.prefill_block > 1 && !self.prefill_block.is_multiple_of(crate::vk::fatc::QT * self.sdpa_qt) {
                Some(format!("needs prefill.block a multiple of {}", crate::vk::fatc::QT * self.sdpa_qt))
            } else if lim.max_compute_shared_memory_size < bytes {
                Some(format!("needs {bytes} B of workgroup memory (the device has {})", lim.max_compute_shared_memory_size))
            } else {
                None
            };
            if let Some(why) = why {
                return Err(HerbertError::Config(format!("--tune sdpa.prefill=2 (the attention on the tensor cores) {why}")));
            }
        }
        // With the `bf16` feature the DeltaNet activations are bf16; these
        // variants still read them as f32.
        if crate::spv::ACT_BF16 {
            let bad = [
                ("rec.chunk=1 or 2 (the WY forms)", self.rec_chunk == 1 || self.rec_chunk == 2),
                ("rec.stage", self.rec_stage > 0),
            ];
            if let Some((what, _)) = bad.iter().find(|(_, on)| *on) {
                return Err(HerbertError::Config(format!("--tune {what}: not available with the bf16 feature")));
            }
        }
        for &(kd, n, t) in &self.coop_shapes {
            let t = crate::vk::prefill::CoopTile { direct: self.gemm_direct != 0, ..t };
            let bytes = crate::vk::prefill::gemm_coop_shared_bytes(t);
            if bytes > gpu.props.limits.max_compute_shared_memory_size || (self.prefill_block > 1 && !self.prefill_block.is_multiple_of(t.mt * t.tm)) {
                return Err(HerbertError::Config(format!(
                    "the tile {}×{} of the {kd}×{n} GEMM does not fit (workgroup memory {bytes} B, prefill.block {}): --tune gemm.shapes=0",
                    t.mt, t.nt, self.prefill_block
                )));
            }
        }
        if self.gemm >= 1 {
            let bytes = crate::vk::prefill::gemm_coop_shared_bytes(crate::vk::prefill::CoopTile { direct: self.gemm_direct != 0, ..self.coop });
            if bytes > gpu.props.limits.max_compute_shared_memory_size {
                return Err(HerbertError::Config(format!(
                    "--tune gemm: the tiles need {bytes} B of workgroup memory, the device has {}",
                    gpu.props.limits.max_compute_shared_memory_size
                )));
            }
        }
        if self.gemm == 2 {
            let t = self.coop;
            if !gpu.coopmat2 {
                return Err(HerbertError::Config("--tune gemm=2: VK_NV_cooperative_matrix2 is not enabled on this device".into()));
            }
            if self.prefill_block > 1 && !self.prefill_block.is_multiple_of(t.mt * t.tm) {
                return Err(HerbertError::Config(format!("--tune prefill.block={} is not a multiple of gemm.mt·gemm.tm", self.prefill_block)));
            }
        } else if self.gemm == 1 {
            let t = self.coop;
            if !gpu.coopmat_half_tiles.contains(&(t.mt, t.nt, t.kt)) {
                return Err(HerbertError::Config(format!(
                    "--tune gemm=1: the tile {}×{}×{} is not a bf16 cooperative-matrix tile of the device ({:?})",
                    t.mt, t.nt, t.kt, gpu.coopmat_half_tiles
                )));
            }
            if self.prefill_block > 1 && !self.prefill_block.is_multiple_of(t.mt) {
                return Err(HerbertError::Config(format!("--tune prefill.block={} is not a multiple of gemm.mt={}", self.prefill_block, t.mt)));
            }
        } else if self.gemm > 2 {
            return Err(HerbertError::Config(format!("--tune gemm={}: 0 (SIMT), 1 (cooperative matrices) or 2 (workgroup scope, NV2)", self.gemm)));
        }
        for (what, w) in [("wave", self.wave), ("matvec.wave", self.matvec_wave), ("gemm.wave", self.gemm_wave)] {
            let fixed_ok = gpu.require_subgroup || w == gpu.subgroup;
            if !(gpu.min_subgroup..=gpu.max_subgroup).contains(&w) || !w.is_power_of_two() || !fixed_ok {
                return Err(HerbertError::Config(format!(
                    "--tune {what}={w}: the device runs {}..={}{}",
                    gpu.min_subgroup,
                    gpu.max_subgroup,
                    if gpu.require_subgroup { "" } else { " (fixed)" }
                )));
            }
        }
        Ok(())
    }

    /// One line for the log, in `--tune` syntax.
    pub fn summary(&self) -> String {
        format!(
            "wave={} matvec.wave={} matvec.rows={} prefill.block={} prefill.split={} rec.slices={} rec.cols={} sdpa.split={} sdpa.prefill={} rec.chunk={} rec.pcols={} rec.pslices={} rec.vec={} rec.stage={} rec.pair={} conv.cols={} proj.pad={} prefill.pipe={} sdpa.bq={} sdpa.bk={} sdpa.qt={} sdpa.qreg={} kv.bits={} kv.pair={} sdpa.direct={} sdpa.hg={} sdpa.lazy={} sdpa.pre={} rows.fuse={} sdpa.alias={} sdpa.fine={} gate.res={} gemm.gelu={} gemm.gelunt={} gemm={} gemm.wave={} gemm.mt={} gemm.nt={} gemm.kt={} gemm.tm={} gemm.tn={} gemm.sgm={} gemm.sgn={} gemm.stage={} gemm.simt={} gemm.simtk={} gemm.simtr={} gemm.mfirst={} gemm.shapes={} gemm.pack={} gemm.direct={} gemm.h16={} weights.local={} weights.ro={} fuse.norm={} fuse.swiglu={} fuse.dn={} host.poll={} copy.logits={} state={}",
            self.wave,
            self.matvec_wave,
            self.matvec_rows,
            self.prefill_block,
            self.prefill_split,
            self.rec_slices,
            self.rec_cols,
            self.sdpa_split,
            self.sdpa_prefill,
            self.rec_chunk,
            self.rec_pcols,
            self.rec_pslices,
            self.rec_vec,
            self.rec_stage,
            self.rec_pair,
            self.conv_cols,
            self.proj_pad,
            self.prefill_pipe,
            self.sdpa_bq,
            self.sdpa_bk,
            self.sdpa_qt,
            self.sdpa_qreg,
            self.kv_bits,
            self.kv_pair,
            self.sdpa_direct,
            self.sdpa_hg,
            self.sdpa_lazy,
            self.sdpa_pre,
            self.rows_fuse,
            self.sdpa_alias,
            self.sdpa_fine,
            self.gate_res,
            self.gemm_gelu,
            self.gelu_nt,
            self.gemm,
            self.gemm_wave,
            self.coop.mt,
            self.coop.nt,
            self.coop.kt,
            self.coop.tm,
            self.coop.tn,
            self.coop.sgm,
            self.coop.sgn,
            self.coop.stage,
            self.simt,
            self.simt_k,
            self.simt_r,
            self.gemm_mfirst,
            self.coop_shapes.len(),
            self.gemm_pack,
            self.gemm_direct,
            self.gemm_h16,
            self.weights_local,
            self.weights_ro,
            self.fuse_norm,
            self.fuse_swiglu,
            self.fuse_dn,
            self.host_poll,
            self.copy_logits,
            if crate::spv::ACT_BF16 && self.state_f32 == 0 { "16bit" } else { "f32" }
        )
    }
}
