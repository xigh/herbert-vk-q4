//! Native projections and activation of one GPT-OSS expert.
use rspirv::spirv::Word;

use super::{kernels::done, types::Emitted};
use crate::{
    model::gpt_oss::WIDTH,
    spv::{CoopElem, Elem, Kernel},
};

const WG: u32 = 64;

#[derive(Clone, Copy)]
enum InputLayout {
    Tile(u32),
    Routed { share_input: bool },
    Grouped { share_input: bool },
}

/// One workgroup per output row and input tile.
pub fn project(rows: u32, tile: u32, subgroup: u32) -> Emitted {
    assert!(matches!(tile, 1 | 4));
    project_with_layout(rows, InputLayout::Tile(tile), subgroup, false, 1)
}

/// One workgroup per output row of a selected expert. Gate/up reads the
/// token input once per expert. Down reads the corresponding expert slot.
pub fn project_routed(
    rows: u32,
    share_input: bool,
    subgroup: u32,
    packed_lut: bool,
    rows_per_group: u32,
) -> Emitted {
    project_with_layout(
        rows,
        InputLayout::Routed { share_input },
        subgroup,
        packed_lut,
        rows_per_group,
    )
}

pub fn project_grouped(
    rows: u32,
    share_input: bool,
    subgroup: u32,
    rows_per_group: u32,
) -> Emitted {
    project_with_layout(
        rows,
        InputLayout::Grouped { share_input },
        subgroup,
        true,
        rows_per_group,
    )
}

/// Maximum live 16-slot tiles across the 32 expert lists. Rounding
/// each nonempty expert up can add at most 15 slots per expert.
pub fn expert_tile_capacity(tokens: u32) -> u32 {
    (32 * tokens.div_ceil(16))
        .min(4 * tokens)
        .min((4 * tokens + 15 * 32) / 16)
}

/// Build one list of routed slots per expert. A top-four route can select a
/// given expert at most once per token.
pub fn expert_lists(subgroup: u32, batch_cap: u32, compact: bool) -> Emitted {
    expert_lists_tiled(subgroup, batch_cap, compact, 16)
}

/// One subgroup per expert. The exclusive scan preserves routing order,
/// including a partial final warp and experts with no assignments.
pub fn expert_lists_scan(batch_cap: u32, columns: u32) -> Emitted {
    assert!(matches!(columns, 16 | 32));
    let mut k = Kernel::new(1024, 32);
    let routes = k.buffer(0, Elem::U32);
    let lists = k.buffer(1, Elem::U32);
    let state = k.buffer(2, Elem::U32);
    let expert = k.subgroup_id();
    let lane = k.lane();
    let zero = k.u(0);
    let one = k.u(1);
    let four = k.u(4);
    let step = k.u(32);
    let record = k.u(batch_cap + 1);
    let active = k.ld(state, one);
    let slots = k.imul(active, four);
    let base = k.imul(expert, record);
    let count = k.var_u32(zero);
    k.for_(zero, slots, step, |k, start| {
        let slot = k.iadd(start, lane);
        let live = k.ult(slot, slots);
        let safe = k.select_u(live, slot, zero);
        let id = k.ld(routes, safe);
        let matches = k.ieq(id, expert);
        let matches = k.land(matches, live);
        let hit = k.select_u(matches, one, zero);
        let rank = k.sg_sum_u32(hit, true);
        let inc = k.sg_sum_u32(hit, false);
        let n = k.get(count);
        k.if_(matches, |k| {
            let at = k.iadd(base, one);
            let at = k.iadd(at, n);
            let at = k.iadd(at, rank);
            k.st(lists, at, slot);
        });
        let next = k.iadd(n, inc);
        k.set(count, next);
    });
    let length = k.get(count);
    let first = k.ieq(lane, zero);
    let widths = k.shared(32, false);
    k.if_(first, |k| {
        k.st(lists, base, length);
        let pad = k.u(columns - 1);
        let padded = k.iadd(length, pad);
        let tile = k.u(columns);
        let n = k.udiv(padded, tile);
        k.sst(widths, expert, n);
    });
    k.shared_barrier();
    let header = k.u(32 * (batch_cap + 1));
    let first_group = k.ieq(expert, zero);
    k.if_(first_group, |k| {
        let n = k.sld(widths, lane);
        let start = k.sg_sum_u32(n, true);
        let used = k.sg_sum_u32(n, false);
        k.if_(first, |k| k.st(lists, header, used));
        k.for_(zero, n, one, |k, tile| {
            let shift = k.u(5);
            let bits = k.shl(tile, shift);
            let entry = k.or(lane, bits);
            let at = k.iadd(header, one);
            let at = k.iadd(at, start);
            let at = k.iadd(at, tile);
            k.st(lists, at, entry);
        });
    });
    done(
        format!("gpt_oss_expert_lists_scan_{batch_cap}_{columns}"),
        k,
        3,
    )
}

pub fn expert_lists_tiled(subgroup: u32, batch_cap: u32, compact: bool, columns: u32) -> Emitted {
    assert!(matches!(columns, 16 | 32));
    let mut k = Kernel::new(WG, subgroup);
    let routes = k.buffer(0, Elem::U32);
    let lists = k.buffer(1, Elem::U32);
    let state = k.buffer(2, Elem::U32);
    let expert = k.local_id();
    let experts = k.u(32);
    let enabled = k.ult(expert, experts);
    let zero = k.u(0);
    let one = k.u(1);
    let four = k.u(4);
    let record = k.u(batch_cap + 1);
    let shared_counts = compact.then(|| k.shared(32, false));
    k.if_(enabled, |k| {
        let active = k.ld(state, one);
        let slots = k.imul(active, four);
        let base = k.imul(expert, record);
        let count = k.var_u32(zero);
        k.for_(zero, slots, one, |k, slot| {
            let id = k.ld(routes, slot);
            let matches = k.ieq(id, expert);
            k.if_(matches, |k| {
                let n = k.get(count);
                let next = k.iadd(n, one);
                let address = k.iadd(base, next);
                k.st(lists, address, slot);
                k.set(count, next);
            });
        });
        let length = k.get(count);
        k.st(lists, base, length);
        if let Some(counts) = shared_counts {
            k.sst(counts, expert, length);
        }
    });
    if let Some(counts) = shared_counts {
        k.shared_barrier();
        let tile_base = k.u(32 * (batch_cap + 1));
        let tile_width = k.u(columns);
        let pad = k.u(columns - 1);
        let row_bits = k.u(5);
        let first = k.ieq(expert, zero);
        k.if_(first, |k| {
            let total = k.var_u32(zero);
            k.for_(zero, experts, one, |k, expert| {
                let count = k.sld(counts, expert);
                let padded = k.iadd(count, pad);
                let tiles = k.udiv(padded, tile_width);
                k.for_(zero, tiles, one, |k, tile| {
                    let tile_bits = k.shl(tile, row_bits);
                    let packed = k.or(expert, tile_bits);
                    let n = k.get(total);
                    let next = k.iadd(n, one);
                    let dst = k.iadd(tile_base, next);
                    k.st(lists, dst, packed);
                    k.set(total, next);
                });
            });
            let used = k.get(total);
            k.st(lists, tile_base, used);
        });
    }
    done(
        format!("gpt_oss_expert_lists_{}_{compact}", batch_cap),
        k,
        3,
    )
}

/// Pack each activation vector once for all output-channel tiles.
pub fn pack_expert_input(routes_per_token: u32, subgroup: u32) -> Emitted {
    let mut k = Kernel::new(WG, subgroup);
    let input = k.buffer(0, Elem::F32);
    let packed = k.buffer(1, Elem::UVec4);
    let state = k.buffer(2, Elem::U32);
    let cell = k.global_id();
    let one = k.u(1);
    let active = k.ld(state, one);
    let per_token = k.u(WIDTH as u32 * routes_per_token / 8);
    let cells = k.imul(active, per_token);
    let valid = k.ult(cell, cells);
    k.if_(valid, |k| {
        let eight = k.u(8);
        let first = k.imul(cell, eight);
        let values = std::array::from_fn(|j| {
            let lo = k.u(2 * j as u32);
            let hi = k.u(2 * j as u32 + 1);
            let lo = k.iadd(first, lo);
            let hi = k.iadd(first, hi);
            let lo = k.ld(input, lo);
            let hi = k.ld(input, hi);
            k.pack_half2(lo, hi)
        });
        let value = k.uvec4(values);
        k.st(packed, cell, value);
    });
    done(
        format!("gpt_oss_pack_expert_input_{routes_per_token}"),
        k,
        3,
    )
}

/// Native packs the values separately from the scales. D4 follows the
/// llama.cpp MMQ layout: four F32 scales, then 128 s8 values in K order.
/// Its rows are transposed in groups of 128 and padded to a multiple of 512.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Q8Layout {
    Native,
    D4,
    /// D4 with an exact permutation within each group of eight. Each weight
    /// word now expands to two aligned signed dot operands without a transpose.
    Paired,
    PairedWide,
}

impl Q8Layout {
    pub fn columns(self) -> u32 {
        if self == Self::PairedWide {
            32
        } else {
            16
        }
    }
    pub fn paired(self) -> bool {
        matches!(self, Self::Paired | Self::PairedWide)
    }
    pub fn blocks_per_row(self) -> u32 {
        match self {
            Self::Native => WIDTH as u32 / 32,
            Self::D4 | Self::Paired | Self::PairedWide => (WIDTH as u32).next_multiple_of(512) / 32,
        }
    }

    /// Byte ranges (offset, length) of the signed values and F32 scales.
    /// Both views of D4 address the same records, but access disjoint bytes.
    pub fn ranges(self, capacity: u32) -> [(u64, u64); 2] {
        let n = u64::from(capacity) * u64::from(self.blocks_per_row()) * 32;
        match self {
            Self::Native => [(0, n), (n.next_multiple_of(256), n / 8)],
            Self::D4 | Self::Paired | Self::PairedWide => [(0, n + n / 8); 2],
        }
    }
}

pub fn pack_gate_q8(subgroup: u32) -> Emitted {
    pack_expert_q8(subgroup, Q8Layout::Native, 1)
}

/// One workgroup per 32 values. Gate/up uses a row per token and down
/// uses a row per routed slot. The D4 row pitch is the allocated capacity.
pub fn pack_expert_q8(subgroup: u32, layout: Q8Layout, capacity: u32) -> Emitted {
    let mut k = Kernel::new(subgroup.max(32), subgroup);
    let input = k.buffer(0, Elem::F32);
    let packed = k.buffer(1, Elem::U8);
    let scales = k.buffer(2, Elem::F32);
    let block = k.flat_group();
    let local = k.local_id();
    let mask = k.u(31);
    // A wave64 duplicates the inputs for the reduction. Only lanes 0..31 store.
    let lane = k.and(local, mask);
    let width = k.u(32);
    let zero = k.u(0);
    let one = k.u(1);
    let two = k.u(2);
    let three = k.u(3);
    let zero_f = k.f(0.);
    let one_f = k.f(1.);
    let (x, q_at, scale_at) = match layout {
        Q8Layout::Native => {
            let base = k.imul(block, width);
            let index = k.iadd(base, lane);
            let x = k.ld(input, index);
            // Pair even and odd elements with the low and high nibbles.
            let octet = k.u(!7);
            let start = k.and(index, octet);
            let odd = k.and(lane, one);
            let half_offset = k.shl(odd, two);
            let pair = k.shr(lane, one);
            let pair = k.and(pair, three);
            let at = k.iadd(start, half_offset);
            (x, k.iadd(at, pair), block)
        }
        Q8Layout::D4 | Q8Layout::Paired | Q8Layout::PairedWide => {
            let padded = k.u(layout.blocks_per_row());
            let actual = k.u(WIDTH as u32 / 32);
            let row = k.udiv(block, padded);
            let b = k.umod(block, padded);
            let valid = k.ult(b, actual);
            let safe = k.select_u(valid, b, zero);
            let root = k.imul(row, actual);
            let group = k.iadd(root, safe);
            let base = k.imul(group, width);
            let at = k.iadd(base, lane);
            let x = k.ld(input, at);
            let x = k.select_f(valid, x, zero_f);
            let stride = k.u(capacity);
            let chunk = k.shr(b, two);
            let chunk = k.imul(chunk, stride);
            let chunk = k.iadd(chunk, row);
            let offset = k.and(b, three);
            let record_words = k.u(36);
            let ds = k.imul(chunk, record_words);
            let d_at = k.iadd(ds, offset);
            let header = k.u(4);
            let first = k.iadd(ds, header);
            let bytes = k.shl(first, two);
            let offset = k.imul(offset, width);
            let at = k.iadd(bytes, offset);
            let column = if layout.paired() {
                let mask = k.u(24);
                let octet = k.and(lane, mask);
                let pair = k.shr(lane, one);
                let pair = k.and(pair, three);
                let odd = k.and(lane, one);
                let half = k.shl(odd, two);
                let group = k.iadd(octet, half);
                k.iadd(group, pair)
            } else {
                lane
            };
            (x, k.iadd(at, column), d_at)
        }
    };
    let neg_x = k.fneg(x);
    let magnitude = k.fmax(x, neg_x);
    let scratch = k.shared(k.subgroups() + 1, true);
    let max = k.wg_reduce(magnitude, scratch, true);
    let limit = k.f(127.);
    let all_zero = k.feq(max, zero_f);
    let denom = k.select_f(all_zero, one_f, max);
    let inv = (layout != Q8Layout::Native).then(|| k.fdiv(limit, denom));
    let first = k.ieq(local, zero);
    k.if_(first, |k| {
        let scale = if let Some(inv) = inv {
            let d = k.fdiv(one_f, inv);
            k.select_f(all_zero, zero_f, d)
        } else {
            k.fdiv(max, limit)
        };
        k.st(scales, scale_at, scale);
    });
    let valid = k.ult(local, width);
    k.if_(valid, |k| {
        let half = k.f(0.5);
        let abs_q = if let Some(inv) = inv {
            // CUDA quantize_mmq_q8_1 uses roundf(x * (127 / max)).
            // Test the fractional part after rounding the product to F32.
            let scaled = k.fmul(magnitude, inv);
            let integral = k.f2u(scaled);
            let whole = k.u2f(integral);
            let fraction = k.fsub(scaled, whole);
            let below = k.fgt(half, fraction);
            let next = k.iadd(integral, one);
            k.select_u(below, integral, next)
        } else {
            let normalized = k.fdiv(magnitude, denom);
            let rounded = k.fma(normalized, limit, half);
            k.f2u(rounded)
        };
        let bits = k.f_to_bits(x);
        let sign = k.shr(bits, mask);
        let sign_mask = k.isub(zero, sign);
        let signed = k.xor(abs_q, sign_mask);
        let signed = k.isub(signed, sign_mask);
        k.st(packed, q_at, signed);
    });
    done(format!("gpt_oss_pack_q8_{layout:?}_rows{capacity}"), k, 3)
}

/// Expand four E2M1 nibbles in parallel, one at the bottom of each byte.
/// Doubling gives [0,1,2,3,4,6,8,12]. The sign is applied within each byte,
/// including for minus zero, without carries into neighbouring bytes.
fn mxfp4_signed_bytes(k: &mut Kernel, codes: Word) -> Word {
    let low = k.u(0x0707_0707);
    let ones = k.u(0x0101_0101);
    let high = k.u(0x0404_0404);
    let sign = k.u(0x0808_0808);
    let two = k.u(2);
    let three = k.u(3);
    let m = k.and(codes, low);
    let upper = k.and(m, high);
    let upper = k.shr(upper, two);
    let extra_mask = k.imul(upper, three);
    let extra = k.and(m, extra_mask);
    let plus_one = k.iadd(m, ones);
    let sevens = k.and(plus_one, sign);
    let bonus = k.shr(sevens, two);
    let level = k.iadd(m, extra);
    let level = k.iadd(level, bonus);
    let neg = k.and(codes, sign);
    let neg = k.shr(neg, three);
    let low_mask = k.u(127);
    let low_mask = k.imul(neg, low_mask);
    let seven = k.u(7);
    let high_mask = k.shl(neg, seven);
    let value = k.xor(level, low_mask);
    let value = k.iadd(value, neg);
    k.xor(value, high_mask)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HalfDecode {
    Convert,
    Direct,
    Packed,
    PackedValidated,
}

/// Reconstruct eight binary16 encodings by processing pairs of nibbles
/// in parallel. Each byte holds one signed FP16 encoding shifted right 9.
fn mxfp4_packed_half(k: &mut Kernel, codes: Word, exponent: Word) -> Word {
    let one = k.u(1);
    let four = k.u(4);
    let magnitude_mask = k.u(0x07070707);
    let low_bits = k.u(0x06060606);
    let lsb = k.u(0x01010101);
    let sign_mask = k.u(0x08080808);
    let two = k.u(2);
    let three = k.u(3);
    let bias = k.u(226);
    let exp = k.shl(exponent, one);
    let base = k.isub(exp, bias);
    let halves = |k: &mut Kernel, q| {
        let m = k.and(q, magnitude_mask);
        let plus = k.iadd(m, magnitude_mask);
        let nz = k.shr(plus, three);
        let nz = k.and(nz, lsb);
        let upper = k.shr(m, one);
        let lower = k.shr(m, two);
        let select = k.or(upper, lower);
        let select = k.or(select, low_bits);
        let fraction = k.and(m, select);
        let scaled = k.imul(nz, base);
        let bits = k.iadd(scaled, fraction);
        let sign = k.and(q, sign_mask);
        let sign = k.shl(sign, three);
        k.or(bits, sign)
    };
    let odd_codes = k.shr(codes, four);
    let odd = halves(k, odd_codes);
    let even = halves(k, codes);
    let mask = k.u(127);
    let lo = k.u(9);
    let hi = k.u(25);
    let words = std::array::from_fn(|pair| {
        let shift = k.u((8 * pair) as u32);
        let a = k.shr(even, shift);
        let a = k.and(a, mask);
        let a = k.shl(a, lo);
        let b = k.shr(odd, shift);
        let b = k.shl(b, hi);
        k.or(a, b)
    });
    k.uvec4(words)
}

#[derive(Clone, Copy)]
pub struct CoopK {
    pub depth: u32,
    pub shared_only: bool,
    pub compact: bool,
}

impl CoopK {
    pub fn shared_bytes(self, output_rows: u32) -> u32 {
        (output_rows + 16) * (self.depth / 8 + 1) * 16 + output_rows * 16 * 4
    }
}

/// Indexed expert GEMM. Each subgroup owns sixteen output channels and up to
/// sixteen routed inputs. MXFP4 weights stay compressed off chip and are
/// expanded into the same shared tile for every routed input.
pub fn project_cooperative(
    rows: u32,
    share_input: bool,
    subgroup: u32,
    subgroups: u32,
    half_decode: HalfDecode,
    batch_cap: u32,
    staging: CoopK,
) -> Emitted {
    project_indexed(
        rows,
        share_input,
        subgroup,
        subgroups,
        ExpertInput::Half(half_decode),
        batch_cap,
        staging,
    )
}

/// Keep the same expert and slot lists, output layout and bias as the F16 path.
/// The seventh binding holds one F32 scale per 32 activations of each token.
pub fn project_gate_q8(
    subgroup: u32,
    subgroups: u32,
    matrix_k: u32,
    batch_cap: u32,
    staging: CoopK,
) -> Emitted {
    project_expert_q8(
        true,
        subgroup,
        subgroups,
        matrix_k,
        batch_cap,
        staging,
        Q8Layout::Native,
    )
}

pub fn project_expert_q8(
    share_input: bool,
    subgroup: u32,
    subgroups: u32,
    matrix_k: u32,
    batch_cap: u32,
    staging: CoopK,
    layout: Q8Layout,
) -> Emitted {
    assert!(matches!(matrix_k, 16 | 32));
    project_indexed(
        WIDTH as u32 * if share_input { 2 } else { 1 },
        share_input,
        subgroup,
        subgroups,
        ExpertInput::Q8(matrix_k, layout),
        batch_cap,
        staging,
    )
}

#[derive(Clone, Copy)]
enum ExpertInput {
    Half(HalfDecode),
    Q8(u32, Q8Layout),
}

fn project_indexed(
    rows: u32,
    share_input: bool,
    subgroup: u32,
    subgroups: u32,
    precision: ExpertInput,
    batch_cap: u32,
    staging: CoopK,
) -> Emitted {
    assert!(staging.depth.is_multiple_of(32) && (WIDTH as u32).is_multiple_of(staging.depth));
    let (elem, matrix_k, entries_per_vector) = match precision {
        ExpertInput::Half(_) => (CoopElem::F16, 16, 8),
        ExpertInput::Q8(kt, _) => (CoopElem::U8, kt, 16),
    };
    let columns = match precision {
        ExpertInput::Half(_) => 16,
        ExpertInput::Q8(_, layout) => layout.columns(),
    };
    assert!(columns <= 16 * subgroups);
    let stage_words = staging.depth / entries_per_vector;
    let stride_words = stage_words + 1; // One extra vector to pad shared-memory rows.
    let sync = if staging.shared_only {
        Kernel::shared_barrier
    } else {
        Kernel::barrier
    };
    let tile_rows = 16 * subgroups;
    assert!(matches!(subgroups, 1 | 2 | 4) && rows.is_multiple_of(tile_rows));
    let workgroup = subgroup * subgroups;
    let mut k = Kernel::new(workgroup, subgroup);
    if matches!(precision, ExpertInput::Q8(..)) {
        k.vulkan_memory_model();
    }
    let weights = k.buffer(0, Elem::U32);
    let scales = k.buffer(1, Elem::U32);
    let input = k.buffer(2, Elem::UVec4);
    let bias = k.buffer(3, Elem::F32);
    let output = k.buffer(4, Elem::F32);
    let lists = k.buffer(5, Elem::U32);
    if std::env::var("GPT_OSS_VK_READ_ONLY").as_deref() == Ok("1") {
        for buf in [weights, scales, bias, lists] {
            k.readonly(buf);
        }
        // D4 shares the same allocation between input and x_scales.
        k.nonwritable(input);
    }
    let transpose = std::env::var("GPT_OSS_VK_COALESCE").as_deref() == Ok("1");
    let out_stride = columns + if transpose { 4 } else { 0 };
    let a_tile = k.shared_vec4(tile_rows * stride_words);
    let b_tile = k.shared_vec4(columns * stride_words);
    let out_tile = k.shared(tile_rows * out_stride, true);
    let ta = k.coopmat_type(elem, 16, matrix_k, 0);
    let tb = k.coopmat_type(elem, matrix_k, 16, 1);
    let tc = k.coopmat_type(CoopElem::F32, 16, 16, 2);
    let group = k.flat_group();
    let row_tiles = k.u(rows / tile_rows);
    let expert_tile = k.udiv(group, row_tiles);
    let (expert, list_tile, live_tile) = if staging.compact {
        let header = k.u(32 * (batch_cap + 1));
        let used = k.ld(lists, header);
        let valid = k.ult(expert_tile, used);
        let zero = k.u(0);
        let one = k.u(1);
        let safe = k.select_u(valid, expert_tile, zero);
        let slot = k.iadd(safe, one);
        let addr = k.iadd(header, slot);
        let packed = k.ld(lists, addr);
        let packed = k.select_u(valid, packed, zero);
        let mask = k.u(31);
        let shift = k.u(5);
        (k.and(packed, mask), k.shr(packed, shift), Some(valid))
    } else if batch_cap > 16 {
        let experts = k.u(32);
        (
            k.umod(expert_tile, experts),
            k.udiv(expert_tile, experts),
            None,
        )
    } else {
        (expert_tile, k.u(0), None)
    };
    let channel_tile = k.umod(group, row_tiles);
    let zero = k.u(0);
    let one = k.u(1);
    let two = k.u(2);
    let three = k.u(3);
    let four = k.u(4);
    let eight = k.u(8);
    let sixteen = k.u(16);
    let cols = k.u(columns);
    let tile_first = k.imul(list_tile, cols);
    let list_stride = k.u(batch_cap + 1);
    let list_base = k.imul(expert, list_stride);
    let list_count = k.ld(lists, list_base);
    let nonempty = k.ult(tile_first, list_count);
    let nonempty = match live_tile {
        Some(valid) => k.land(nonempty, valid),
        None => nonempty,
    };
    let count = k.isub(list_count, tile_first);
    let first_slot = k.iadd(list_base, tile_first);
    let tile_rows_c = k.u(tile_rows);
    let first_out = k.imul(channel_tile, tile_rows_c);
    let outputs = k.u(rows);
    let expert_base = k.imul(expert, outputs);
    let first_weight = k.iadd(expert_base, first_out);
    let lane = k.local_id();
    let step = k.u(workgroup);
    let words_per_row = k.u(WIDTH as u32 / entries_per_vector);
    let scales_per_row = k.u(WIDTH as u32 / 32);
    let tiles_k = k.u(WIDTH as u32 / staging.depth);
    let stage_words_c = k.u(stage_words);
    let cells = k.u(tile_rows * stage_words);
    let stride = k.u(stride_words);
    let (a_base, out_base) = if subgroups > 1 {
        let id = k.subgroup_id();
        let a_elements = k.u(16 * stride_words);
        let out_elements = k.u(16 * out_stride);
        (k.imul(id, a_elements), k.imul(id, out_elements))
    } else {
        (zero, zero)
    };
    let dot_half = |k: &mut Kernel, accum, half_decode| {
        k.for_(zero, tiles_k, one, |k, block| {
            let first_word = k.imul(block, stage_words_c);
            k.for_(lane, cells, step, |k, cell| {
                let r = k.udiv(cell, stage_words_c);
                let c = k.umod(cell, stage_words_c);
                let word = k.iadd(first_word, c);
                let row = k.iadd(first_weight, r);
                let word_base = k.imul(row, words_per_row);
                let word_addr = k.iadd(word_base, word);
                let packed = k.ld(weights, word_addr);
                let scale_base = k.imul(row, scales_per_row);
                let scale_block = if staging.depth == 32 {
                    block
                } else {
                    k.shr(word, two)
                };
                let scale_index = k.iadd(scale_base, scale_block);
                let scale_word_idx = k.shr(scale_index, two);
                let scale_word = k.ld(scales, scale_word_idx);
                let scale_byte = k.and(scale_index, three);
                let scale_shift = k.shl(scale_byte, three);
                let exponent = k.shr(scale_word, scale_shift);
                let byte_mask = k.u(255);
                let exponent = k.and(exponent, byte_mask);
                let scratch_row = k.imul(r, stride);
                let scratch = k.iadd(scratch_row, c);
                let convert = |k: &mut Kernel| {
                    let scale_shift = k.u(23);
                    let normal = k.shl(exponent, scale_shift);
                    let is_subnormal = k.ieq(exponent, zero);
                    let subnormal = k.u(0x0040_0000);
                    let bits = k.select_u(is_subnormal, subnormal, normal);
                    let scale = k.bits_to_f(bits);
                    let half = k.f(0.5);
                    let scale = k.fmul(scale, half);
                    let decoded: [Word; 8] = std::array::from_fn(|j| {
                        let shift = k.u(4 * j as u32);
                        let code = k.shr(packed, shift);
                        let mask = k.u(7);
                        let magnitude = k.and(code, mask);
                        let lookup_shift = k.shl(magnitude, two);
                        let table = k.u(0xc8643210);
                        let level = k.shr(table, lookup_shift);
                        let mask = k.u(15);
                        let level = k.and(level, mask);
                        let magnitude = k.u2f(level);
                        let magnitude_bits = k.f_to_bits(magnitude);
                        let sign = k.and(code, eight);
                        let sign_shift = k.u(28);
                        let sign = k.shl(sign, sign_shift);
                        let signed = k.or(magnitude_bits, sign);
                        let signed = k.bits_to_f(signed);
                        k.fmul(signed, scale)
                    });
                    let packed_weights =
                        std::array::from_fn(|j| k.pack_half2(decoded[2 * j], decoded[2 * j + 1]));
                    let packed_weights = k.uvec4(packed_weights);
                    k.sst(a_tile, scratch, packed_weights);
                };
                if half_decode == HalfDecode::PackedValidated {
                    let packed_weights = mxfp4_packed_half(k, packed, exponent);
                    k.sst(a_tile, scratch, packed_weights);
                } else if half_decode != HalfDecode::Convert {
                    // In this E8M0 interval all nonzero E2M1 levels are
                    // normal, finite FP16 values. Keep the rounded path for
                    // exponents near either limit (including subnormals).
                    let below = k.u(113);
                    let above = k.u(141);
                    let in_low = k.ult(below, exponent);
                    let in_high = k.ult(exponent, above);
                    let normal = k.land(in_low, in_high);
                    k.if_else(
                        normal,
                        |k| {
                            if half_decode == HalfDecode::Packed {
                                let packed_weights = mxfp4_packed_half(k, packed, exponent);
                                k.sst(a_tile, scratch, packed_weights);
                                return;
                            }
                            let shift = k.u(9);
                            let twice_exponent = k.shl(exponent, one);
                            let bias = k.u(254 - 28);
                            let base = k.isub(twice_exponent, bias);
                            let mask = k.u(7);
                            let sign_shift = k.u(12);
                            let words = std::array::from_fn(|pair| {
                                let bits = std::array::from_fn::<_, 2, _>(|j| {
                                    let offset = k.u((8 * pair + 4 * j) as u32);
                                    let code = k.shr(packed, offset);
                                    let m = k.and(code, mask);
                                    let is_half = k.ieq(m, one);
                                    let adjust = k.select_u(is_half, one, zero);
                                    let value = k.iadd(base, m);
                                    let value = k.isub(value, adjust);
                                    let value = k.shl(value, shift);
                                    let is_zero = k.ieq(m, zero);
                                    let value = k.select_u(is_zero, zero, value);
                                    let sign = k.and(code, eight);
                                    let sign = k.shl(sign, sign_shift);
                                    k.or(value, sign)
                                });
                                let high_shift = k.u(16);
                                let high = k.shl(bits[1], high_shift);
                                k.or(high, bits[0])
                            });
                            let packed_weights = k.uvec4(words);
                            k.sst(a_tile, scratch, packed_weights);
                        },
                        convert,
                    );
                } else {
                    convert(k);
                }

                let load_activation = |k: &mut Kernel| {
                    let valid = k.ult(r, count);
                    let safe_r = k.select_u(valid, r, zero);
                    let field = k.iadd(safe_r, one);
                    let index = k.iadd(first_slot, field);
                    let slot = k.ld(lists, index);
                    let input_row = if share_input {
                        k.udiv(slot, four)
                    } else {
                        slot
                    };
                    let input_base = k.imul(input_row, words_per_row);
                    let first = k.iadd(input_base, word);
                    let packed_input = k.ld(input, first);
                    k.sst(b_tile, scratch, packed_input);
                };
                if subgroups == 1 {
                    load_activation(k);
                } else {
                    let first_subtile = k.ult(r, sixteen);
                    k.if_(first_subtile, load_activation);
                }
            });
            sync(k);
            for offset in (0..stage_words).step_by(2) {
                let offset = k.u(offset);
                let a_offset = k.iadd(a_base, offset);
                let a = k.coop_load_shared(ta, a_tile, a_offset, false, stride_words);
                let b = k.coop_load_shared(tb, b_tile, offset, true, stride_words);
                let c = k.get(accum);
                let c = k.coop_muladd(tc, a, b, c);
                k.set(accum, c);
            }
            sync(k);
        });
    };
    let dot_q8 = |k: &mut Kernel, accum: &[crate::spv::Var], layout: Q8Layout| {
        let x_scales = k.buffer(6, Elem::F32);
        if std::env::var("GPT_OSS_VK_READ_ONLY").as_deref() == Ok("1") {
            k.nonwritable(x_scales);
        }
        let blocks = staging.depth / 32;
        let wa = k.shared(tile_rows * blocks, true);
        let xb = k.shared(columns * blocks, true);
        let ti = k.coopmat_type(CoopElem::U32, 16, 16, 2);
        let init = k.coopmat_fill(ti, CoopElem::U32, 0.);
        let subgroup_id = k.subgroup_id();
        let scale_row = k.imul(subgroup_id, sixteen);
        let lut = (layout.paired() && std::env::var("GPT_OSS_VK_MX_LUT").as_deref() == Ok("1"))
            .then(|| {
                let lut = k.shared(256, false);
                let stop = k.u(256);
                k.for_(lane, stop, step, |k, index| {
                    let [lo, hi] = super::gpt_oss_decode::expand(k, index);
                    let high = k.shl(hi, sixteen);
                    let packed = k.or(lo, high);
                    k.sst(lut, index, packed);
                });
                sync(k);
                lut
            });
        let unroll = std::env::var("GPT_OSS_VK_K_UNROLL").unwrap_or_default();
        k.for_(zero, tiles_k, one, |k, block| {
            let first_word = k.imul(block, stage_words_c);
            let load_cell = |k: &mut Kernel, r, c| {
                let word = k.iadd(first_word, c);
                let row = k.iadd(first_weight, r);
                let row_base = k.imul(row, words_per_row);
                let pair = k.iadd(row_base, word);
                let lo = k.imul(pair, two);
                let hi = k.iadd(lo, one);
                let lo = k.ld(weights, lo);
                let hi = k.ld(weights, hi);
                let bytes = if let Some(lut) = lut {
                    // A lookup returns two bytes at offsets zero and two.
                    // Merge adjacent pairs, then transpose the two halfwords.
                    let expand = |k: &mut Kernel, word| {
                        let mask = k.u(255);
                        let [a, b, c, d] = [0, 8, 16, 24].map(|shift| {
                            let shift = k.u(shift);
                            let byte = k.shr(word, shift);
                            let byte = k.and(byte, mask);
                            k.sld(lut, byte)
                        });
                        let b = k.shl(b, eight);
                        let d = k.shl(d, eight);
                        let ab = k.or(a, b);
                        let cd = k.or(c, d);
                        let low = k.u(65535);
                        let high = k.u(0xffff0000);
                        let l1 = k.and(ab, low);
                        let l2 = k.shl(cd, sixteen);
                        let h1 = k.shr(ab, sixteen);
                        let h2 = k.and(cd, high);
                        [k.or(l1, l2), k.or(h1, h2)]
                    };
                    let [a, b] = expand(k, lo);
                    let [c, d] = expand(k, hi);
                    [a, b, c, d]
                } else if layout.paired() {
                    let [a, b] = super::gpt_oss_decode::expand(k, lo);
                    let [c, d] = super::gpt_oss_decode::expand(k, hi);
                    [a, b, c, d]
                } else {
                    let nibbles = if layout != Q8Layout::Native {
                        // Expand the checkpoint's adjacent nibble pairs in K order.
                        let spread = |k: &mut Kernel, v| {
                            let mask = k.u(255);
                            let a = k.and(v, mask);
                            let mask = k.u(0xff00);
                            let b = k.and(v, mask);
                            let b = k.shl(b, eight);
                            let ab = k.or(a, b);
                            let odds = k.shl(ab, four);
                            k.or(ab, odds)
                        };
                        let upper_lo = k.shr(lo, sixteen);
                        let upper_hi = k.shr(hi, sixteen);
                        [lo, upper_lo, hi, upper_hi].map(|v| spread(k, v))
                    } else {
                        [lo, k.shr(lo, four), hi, k.shr(hi, four)]
                    };
                    nibbles.map(|v| mxfp4_signed_bytes(k, v))
                };
                let bytes = k.uvec4(bytes);
                let scratch_row = k.imul(r, stride);
                let scratch = k.iadd(scratch_row, c);
                k.sst(a_tile, scratch, bytes);

                // One scale per pair of 16-byte vectors. Each shared slot
                // has a single writer, including for stages wider than K32.
                let parity = k.and(c, one);
                let first = k.ieq(parity, zero);
                let local_block = k.shr(c, one);
                let scale_block = k.shr(word, one);
                k.if_(first, |k| {
                    let base = k.imul(row, scales_per_row);
                    let at = k.iadd(base, scale_block);
                    let byte = k.and(at, three);
                    let shift = k.shl(byte, three);
                    let index = k.shr(at, two);
                    let packed = k.ld(scales, index);
                    let exponent = k.shr(packed, shift);
                    let mask = k.u(255);
                    let exponent = k.and(exponent, mask);
                    let exp_shift = k.u(23);
                    let normal = k.shl(exponent, exp_shift);
                    let subnormal = k.u(0x0040_0000);
                    let is_subnormal = k.ieq(exponent, zero);
                    let bits = k.select_u(is_subnormal, subnormal, normal);
                    let scale = k.bits_to_f(bits);
                    let half = k.f(0.5);
                    let scale = k.fmul(scale, half);
                    let base = k.imul(local_block, tile_rows_c);
                    let at = k.iadd(base, r);
                    k.sst(wa, at, scale);
                });
                let input_row = k.ult(r, cols);
                k.if_(input_row, |k| {
                    let valid = k.ult(r, count);
                    let safe_r = k.select_u(valid, r, zero);
                    let field = k.iadd(safe_r, one);
                    let at = k.iadd(first_slot, field);
                    let slot = k.ld(lists, at);
                    let input_row = if share_input {
                        k.udiv(slot, four)
                    } else {
                        slot
                    };
                    let (at, scale_at) = if layout != Q8Layout::Native {
                        let pitch = k.u(batch_cap * if share_input { 1 } else { 4 });
                        let chunk = k.shr(word, three);
                        let chunk = k.imul(chunk, pitch);
                        let chunk = k.iadd(chunk, input_row);
                        let record_vecs = k.u(9);
                        let record = k.imul(chunk, record_vecs);
                        let first_q = k.iadd(record, one);
                        let mask = k.u(7);
                        let within = k.and(word, mask);
                        let at = k.iadd(first_q, within);
                        let ds = k.imul(record, four);
                        let within = k.and(scale_block, three);
                        (at, k.iadd(ds, within))
                    } else {
                        let base = k.imul(input_row, words_per_row);
                        let at = k.iadd(base, word);
                        let base = k.imul(input_row, scales_per_row);
                        (at, k.iadd(base, scale_block))
                    };
                    let x = k.ld(input, at);
                    k.sst(b_tile, scratch, x);
                    k.if_(first, |k| {
                        let scale = k.ld(x_scales, scale_at);
                        let base = k.imul(local_block, cols);
                        let at = k.iadd(base, r);
                        k.sst(xb, at, scale);
                    });
                });
            };
            // One K32 block per pair of lanes. At K96 this avoids dynamic
            // division by six and lets the compiler overlap independent loads.
            if layout.paired() && subgroup == 32 && unroll == "1" {
                let r = k.shr(lane, one);
                let parity = k.and(lane, one);
                for i in 0..blocks {
                    let offset = k.u(i * 2);
                    let c = k.iadd(parity, offset);
                    load_cell(k, r, c);
                }
            } else if layout.paired() && subgroup == 32 && unroll == "2" {
                for i in 0..blocks {
                    let offset = k.u(i * workgroup);
                    let cell = k.iadd(lane, offset);
                    let r = k.udiv(cell, stage_words_c);
                    let c = k.umod(cell, stage_words_c);
                    load_cell(k, r, c);
                }
            } else {
                k.for_(lane, cells, step, |k, cell| {
                    let r = k.udiv(cell, stage_words_c);
                    let c = k.umod(cell, stage_words_c);
                    load_cell(k, r, c);
                });
            }
            sync(k);
            for b in 0..blocks {
                // Signed integer sums restart for each group of 32. On
                // K16 hardware the two halves share the same scale pair.
                for (col_block, &accum) in accum.iter().enumerate() {
                    let mut dot = init;
                    for j in 0..32 / matrix_k {
                        let offset = k.u(b * 2 + j);
                        let at = k.iadd(a_base, offset);
                        let a = k.coop_load_shared(ta, a_tile, at, false, stride_words);
                        let x_offset = k.u(col_block as u32 * 16 * stride_words + b * 2 + j);
                        let x = k.coop_load_shared(tb, b_tile, x_offset, true, stride_words);
                        dot = k.coop_muladd_signed(ti, a, x, dot);
                    }
                    // A zero stride broadcasts the weight scales down columns
                    // and the activation scales across rows of the accumulator.
                    let base = k.u(b * tile_rows);
                    let at = k.iadd(scale_row, base);
                    let w = k.coop_load_shared(tc, wa, at, true, 0);
                    let at = k.u(b * columns + col_block as u32 * 16);
                    let x = k.coop_load_shared(tc, xb, at, false, 0);
                    let dot = k.coop_s2f(tc, dot);
                    let delta = if layout != Q8Layout::Native {
                        // ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma: (C * dA) * dB.
                        let weighted = k.coop_mul(tc, dot, w);
                        k.coop_mul(tc, weighted, x)
                    } else {
                        let scale = k.coop_mul(tc, w, x);
                        k.coop_mul(tc, dot, scale)
                    };
                    let prior = k.get(accum);
                    let sum = k.coop_add(tc, prior, delta);
                    k.set(accum, sum);
                }
            }
            sync(k);
        });
    };
    k.if_(nonempty, |k| {
        let init = k.coopmat_zero(tc);
        let accum: Vec<_> = (0..columns / 16).map(|_| k.var_of(tc, init)).collect();
        match precision {
            ExpertInput::Half(half_decode) => dot_half(k, accum[0], half_decode),
            ExpertInput::Q8(_, layout) => dot_q8(k, &accum, layout),
        }
        for (i, &value) in accum.iter().enumerate() {
            let at = if i == 0 {
                out_base
            } else {
                k.iadd(out_base, sixteen)
            };
            let result = k.get(value);
            k.coop_store_shared(out_tile, at, result, out_stride);
        }
        sync(k);
        let tile_elements = k.u(tile_rows * columns);
        k.for_(lane, tile_elements, step, |k, cell| {
            let (channel, r, source) = if transpose {
                let r = k.udiv(cell, tile_rows_c);
                let channel = k.umod(cell, tile_rows_c);
                let pitch = k.u(out_stride);
                let base = k.imul(channel, pitch);
                (channel, r, k.iadd(base, r))
            } else {
                (k.udiv(cell, cols), k.umod(cell, cols), cell)
            };
            let valid = k.ult(r, count);
            k.if_(valid, |k| {
                let field = k.iadd(r, one);
                let index = k.iadd(first_slot, field);
                let slot = k.ld(lists, index);
                let channel = k.iadd(first_out, channel);
                let weight_row = k.iadd(expert_base, channel);
                let base = k.imul(slot, outputs);
                let out = k.iadd(base, channel);
                let result = k.sld(out_tile, source);
                let bias = k.ld(bias, weight_row);
                let result = k.fadd(result, bias);
                k.st(output, out, result);
            });
        });
    });
    let (name, bindings) = match precision {
        ExpertInput::Half(half_decode) => (
            format!(
            "gpt_oss_mxfp4_coop_{share_input}_r{tile_rows}_k{}_shared{}_compact{}_{half_decode:?}",
            staging.depth, staging.shared_only, staging.compact
        ),
            6,
        ),
        ExpertInput::Q8(kt, layout) => (
            format!(
                "gpt_oss_mxfp4_{share_input}_q8_{layout:?}_cap{batch_cap}_r{tile_rows}_k{}_mma{kt}_shared{}_compact{}",
                staging.depth, staging.shared_only, staging.compact
            ),
            7,
        ),
    };
    done(name, k, bindings)
}

fn project_with_layout(
    rows: u32,
    layout: InputLayout,
    subgroup: u32,
    packed_lut: bool,
    rows_per_group: u32,
) -> Emitted {
    project_columns(WIDTH, rows, layout, subgroup, packed_lut, rows_per_group)
}

pub(super) fn project_nano(columns: usize, rows: u32, subgroup: u32) -> Emitted {
    assert!(matches!(columns, 768 | 4096));
    project_columns(columns, rows, InputLayout::Tile(1), subgroup, true, 4)
}

fn project_columns(
    columns: usize,
    rows: u32,
    layout: InputLayout,
    subgroup: u32,
    packed_lut: bool,
    rows_per_group: u32,
) -> Emitted {
    let tile = match layout {
        InputLayout::Tile(tile) => tile,
        InputLayout::Routed { .. } => 1,
        InputLayout::Grouped { .. } => 4,
    };
    let separate_rows = rows_per_group > 1;
    assert!(matches!(rows_per_group, 1 | 2 | 4));
    assert_eq!(rows % rows_per_group, 0);
    let workgroup = if separate_rows {
        subgroup * rows_per_group
    } else {
        WG
    };
    let mut k = Kernel::new(workgroup, subgroup);
    let weights = k.buffer(0, Elem::U32);
    let scales = k.buffer(1, Elem::U32);
    let input = k.buffer(2, Elem::F32);
    let bias = k.buffer(3, Elem::F32);
    let output = k.buffer(4, Elem::F32);
    let routes = match layout {
        InputLayout::Routed { .. } | InputLayout::Grouped { .. } => Some(k.buffer(5, Elem::U32)),
        InputLayout::Tile(_) => None,
    };
    let scratch = k.shared(k.subgroups() + 1, true);
    let mut group = k.flat_group();
    let lane = if separate_rows {
        let factor = k.u(rows_per_group);
        let base = k.imul(group, factor);
        let id = k.subgroup_id();
        group = k.iadd(base, id);
        k.lane()
    } else {
        k.local_id()
    };
    let rows = k.u(rows);
    let row = k.umod(group, rows);
    let vector = k.udiv(group, rows);
    let record = if matches!(layout, InputLayout::Grouped { .. }) {
        let routes = routes.unwrap();
        let stride = k.u(5);
        let at = k.imul(vector, stride);
        let expert = k.ld(routes, at);
        let limit = k.u(32);
        Some((routes, at, expert, k.ult(expert, limit)))
    } else {
        None
    };
    let width = k.u(columns as u32);
    let calculate = |k: &mut Kernel| {
        let (vectors, expert) = if let Some((routes, at, expert, _)) = record {
            let vectors = (1..=4)
                .map(|j| {
                    let j = k.u(j);
                    let idx = k.iadd(at, j);
                    k.ld(routes, idx)
                })
                .collect::<Vec<_>>();
            (vectors, Some(expert))
        } else {
            let tile_size = k.u(tile);
            let first = k.imul(vector, tile_size);
            let vectors = (0..tile)
                .map(|j| {
                    let j = k.u(j);
                    k.iadd(first, j)
                })
                .collect();
            (vectors, routes.map(|routes| k.ld(routes, vector)))
        };
        let share_input = matches!(
            layout,
            InputLayout::Routed { share_input: true } | InputLayout::Grouped { share_input: true }
        );
        let input_base: Vec<_> = vectors
            .iter()
            .map(|&v| {
                let v = if record.is_some() {
                    let limit = k.u(64);
                    let valid = k.ult(v, limit);
                    let zero = k.u(0);
                    k.select_u(valid, v, zero)
                } else {
                    v
                };
                let row = if share_input {
                    let four = k.u(4);
                    k.udiv(v, four)
                } else {
                    v
                };
                k.imul(row, width)
            })
            .collect();
        let weight_row = if let Some(expert) = expert {
            let first = k.imul(expert, rows);
            k.iadd(first, row)
        } else {
            row
        };
        let words_per_row = k.u((columns / 8) as u32);
        let words_base = k.imul(weight_row, words_per_row);
        let scales_per_row = k.u((columns / 32) as u32);
        let scales_base = k.imul(weight_row, scales_per_row);
        let zero = k.f(0.);
        let acc: Vec<_> = (0..tile).map(|_| k.var_f32(zero)).collect();
        let step = k.u(if separate_rows { subgroup } else { WG });
        k.for_(lane, words_per_row, step, |k, word| {
            let w_index = k.iadd(words_base, word);
            let packed = k.ld(weights, w_index);
            let two = k.u(2);
            let block = k.shr(word, two);
            let exp_index = k.iadd(scales_base, block);
            let exp_word_index = k.shr(exp_index, two);
            let exp_word = k.ld(scales, exp_word_index);
            let three = k.u(3);
            let exp_byte = k.and(exp_index, three);
            let exp_shift = k.shl(exp_byte, three);
            let exp_raw = k.shr(exp_word, exp_shift);
            let byte_mask = k.u(255);
            let e = k.and(exp_raw, byte_mask);
            let shift = k.u(23);
            let scale_normal = k.shl(e, shift);
            let zero = k.u(0);
            let is_subnormal = k.ieq(e, zero);
            let subnormal = k.u(0x0040_0000);
            let scale_bits = k.select_u(is_subnormal, subnormal, scale_normal);
            let scale = k.bits_to_f(scale_bits);
            let half = k.f(0.5);
            let scaled_half = k.fmul(scale, half);
            let x_word = k.shl(word, three);
            let mut sum: Vec<_> = acc.iter().map(|&a| k.get(a)).collect();
            for j in 0..8 {
                let code_shift = k.u(4 * j);
                let code = k.shr(packed, code_shift);
                let weight = if packed_lut {
                    // Eight magnitudes doubled to integers and packed into one literal.
                    let mask = k.u(7);
                    let magnitude = k.and(code, mask);
                    let two = k.u(2);
                    let lookup_shift = k.shl(magnitude, two);
                    let table = k.u(0xc8643210);
                    let level = k.shr(table, lookup_shift);
                    let mask = k.u(15);
                    let level = k.and(level, mask);
                    let magnitude = k.u2f(level);
                    let magnitude_bits = k.f_to_bits(magnitude);
                    let sign_mask = k.u(8);
                    let sign = k.and(code, sign_mask);
                    let sign_shift = k.u(28);
                    let sign = k.shl(sign, sign_shift);
                    let signed = k.or(magnitude_bits, sign);
                    let signed = k.bits_to_f(signed);
                    k.fmul(signed, scaled_half)
                } else {
                    let mask = k.u(7);
                    let magnitude = k.and(code, mask);
                    let one = k.u(1);
                    let exponent = k.shr(magnitude, one);
                    let mantissa = k.and(magnitude, one);
                    let fp32_bias = k.u(126);
                    let e32 = k.iadd(exponent, fp32_bias);
                    let exp_bits = k.shl(e32, shift);
                    let mantissa_shift = k.u(22);
                    let fraction = k.shl(mantissa, mantissa_shift);
                    let normal = k.or(exp_bits, fraction);
                    let half = k.u(0x3f00_0000);
                    let tiny = k.imul(mantissa, half);
                    let is_tiny = k.ieq(exponent, zero);
                    let mag_bits = k.select_u(is_tiny, tiny, normal);
                    let sign_mask = k.u(8);
                    let sign = k.and(code, sign_mask);
                    let sign_shift = k.u(28);
                    let sign_bits = k.shl(sign, sign_shift);
                    let fp4 = k.or(sign_bits, mag_bits);
                    let fp4 = k.bits_to_f(fp4);
                    k.fmul(fp4, scale)
                };
                let col = k.u(j);
                let x_offset = k.iadd(x_word, col);
                for (sum, &base) in sum.iter_mut().zip(&input_base) {
                    let x_idx = k.iadd(base, x_offset);
                    let x = k.ld(input, x_idx);
                    *sum = k.fma(weight, x, *sum);
                }
            }
            for (&acc, sum) in acc.iter().zip(sum) {
                k.set(acc, sum);
            }
        });
        let zero = k.u(0);
        let first = k.ieq(lane, zero);
        for (&acc, &vector) in acc.iter().zip(&vectors) {
            let partial = k.get(acc);
            let sum = if separate_rows {
                k.sg_fadd(partial)
            } else {
                k.wg_reduce(partial, scratch, false)
            };
            let write = if record.is_some() {
                let limit = k.u(64);
                let valid = k.ult(vector, limit);
                k.land(first, valid)
            } else {
                first
            };
            k.if_(write, |k| {
                let bias = k.ld(bias, weight_row);
                let result = k.fadd(sum, bias);
                let base = k.imul(vector, rows);
                let index = k.iadd(base, row);
                k.st(output, index, result);
            });
        }
    };
    if let Some((_, _, _, valid)) = record {
        k.if_(valid, calculate);
    } else {
        calculate(&mut k);
    }
    match layout {
        InputLayout::Tile(_) if columns != WIDTH => done(format!("nano_mxfp4_{columns}_{rows}"), k, 5),
        InputLayout::Tile(_) => done(format!("gpt_oss_mxfp4_project_x{tile}"), k, 5),
        InputLayout::Routed { share_input } | InputLayout::Grouped { share_input } => done(
            format!("gpt_oss_mxfp4_routed_{share_input}_r{rows_per_group}"),
            k,
            6,
        ),
    }
}

/// The checkpoint interleaves its pairs of gate and up activations.
pub fn swiglu(batch: u32, subgroup: u32) -> Emitted {
    let mut k = Kernel::new(WG, subgroup);
    let input = k.buffer(0, Elem::F32);
    let output = k.buffer(1, Elem::F32);
    let i = k.global_id();
    let count = k.u(batch * WIDTH as u32);
    let valid = k.ult(i, count);
    k.if_(valid, |k| {
        let two = k.u(2);
        let pair = k.imul(i, two);
        let offset = k.u(1);
        let up_index = k.iadd(pair, offset);
        let gate = k.ld(input, pair);
        let up = k.ld(input, up_index);
        let upper = k.f(7.);
        let lower = k.f(-7.);
        let gate = k.fmin(gate, upper);
        let up = k.fmax(up, lower);
        let up = k.fmin(up, upper);
        let alpha = k.f(-1.702);
        let exponent = k.fmul(gate, alpha);
        let exp = k.exp(exponent);
        let one = k.f(1.);
        let divisor = k.fadd(one, exp);
        let silu = k.fdiv(gate, divisor);
        let up = k.fadd(up, one);
        let result = k.fmul(silu, up);
        k.st(output, i, result);
    });
    done("gpt_oss_swiglu", k, 2)
}

/// Select four experts and normalize their F32 router scores per token.
/// Lanes 32 through 63 participate in reductions with neutral values.
pub fn route(subgroup: u32) -> Emitted {
    let mut k = Kernel::new(WG, subgroup);
    let scores = k.buffer(0, Elem::F32);
    let ids = k.buffer(1, Elem::U32);
    let weights = k.buffer(2, Elem::F32);
    let max_scratch = k.shared(k.subgroups() + 1, true);
    let id_scratch = k.shared(k.subgroups() + 1, false);
    let row = k.flat_group();
    let lane = k.local_id();
    let experts = k.u(32);
    let valid = k.ult(lane, experts);
    let zero = k.u(0);
    let safe_lane = k.select_u(valid, lane, zero);
    let base = k.imul(row, experts);
    let score_index = k.iadd(base, safe_lane);
    let score = k.ld(scores, score_index);
    let disabled = k.f(f32::NEG_INFINITY);
    let mut current = k.select_f(valid, score, disabled);
    let invalid_id = k.u(u32::MAX);
    let largest = k.wg_reduce(current, max_scratch, true);
    let mut selected = Vec::new();
    let mut sum = k.f(0.);
    for _ in 0..4 {
        let best = k.wg_reduce(current, max_scratch, true);
        let matches = k.feq(current, best);
        let candidate = k.select_u(matches, lane, invalid_id);
        let winner = k.wg_umin(candidate, id_scratch);
        let remove = k.ieq(lane, winner);
        current = k.select_f(remove, disabled, current);
        let centered = k.fsub(best, largest);
        let probability = k.exp(centered);
        sum = k.fadd(sum, probability);
        selected.push((winner, probability));
    }
    let first = k.ieq(lane, zero);
    k.if_(first, |k| {
        let slots = k.u(4);
        let base = k.imul(row, slots);
        for (i, (id, probability)) in selected.into_iter().enumerate() {
            let slot = k.u(i as u32);
            let index = k.iadd(base, slot);
            k.st(ids, index, id);
            let weight = k.fdiv(probability, sum);
            k.st(weights, index, weight);
        }
    });
    done("gpt_oss_route_top4", k, 3)
}

/// BF16 router weights stored as FP32 after upload. Dispatch 32 groups per token.
pub fn router_scores(subgroup: u32) -> Emitted {
    let mut k = Kernel::new(WG, subgroup);
    let weights = k.buffer(0, Elem::F32);
    let bias = k.buffer(1, Elem::F32);
    let input = k.buffer(2, Elem::F32);
    let output = k.buffer(3, Elem::F32);
    let scratch = k.shared(k.subgroups() + 1, true);
    let group = k.flat_group();
    let lane = k.local_id();
    let experts = k.u(32);
    let row = k.udiv(group, experts);
    let expert = k.umod(group, experts);
    let width = k.u(WIDTH as u32);
    let first_weight = k.imul(expert, width);
    let first_input = k.imul(row, width);
    let zero = k.f(0.);
    let accum = k.var_f32(zero);
    let stride = k.u(WG);
    k.for_(lane, width, stride, |k, col| {
        let w = k.iadd(first_weight, col);
        let x = k.iadd(first_input, col);
        let w = k.ld(weights, w);
        let x = k.ld(input, x);
        let sum = k.get(accum);
        let sum = k.fma(w, x, sum);
        k.set(accum, sum);
    });
    let partial = k.get(accum);
    let dot = k.wg_reduce(partial, scratch, false);
    let zero = k.u(0);
    let first = k.ieq(lane, zero);
    k.if_(first, |k| {
        let bias = k.ld(bias, expert);
        let logit = k.fadd(dot, bias);
        k.st(output, group, logit);
    });
    done("gpt_oss_router_scores", k, 4)
}

/// Combine the four outputs in token order. The caller owns the residual.
pub fn combine(batch: u32, subgroup: u32) -> Emitted {
    combine_residual(batch, subgroup, false)
}

pub fn combine_residual(batch: u32, subgroup: u32, residual: bool) -> Emitted {
    let mut k = Kernel::new(WG, subgroup);
    let inputs = k.buffer(0, Elem::F32);
    let weights = k.buffer(1, Elem::F32);
    let output = k.buffer(2, Elem::F32);
    let residual = residual.then(|| k.buffer(3, Elem::F32));
    let index = k.global_id();
    let count = k.u(batch * WIDTH as u32);
    let valid = k.ult(index, count);
    k.if_(valid, |k| {
        let width = k.u(WIDTH as u32);
        let row = k.udiv(index, width);
        let col = k.umod(index, width);
        let four = k.u(4);
        let first = k.imul(row, four);
        let mut sum = k.f(0.);
        for i in 0..4 {
            let slot = k.u(i);
            let slot = k.iadd(first, slot);
            let weight = k.ld(weights, slot);
            let input_index = k.imul(slot, width);
            let input_index = k.iadd(input_index, col);
            let expert = k.ld(inputs, input_index);
            sum = k.fma(expert, weight, sum);
        }
        if let Some(residual) = residual {
            let x = k.ld(residual, index);
            sum = k.fadd(sum, x);
        }
        k.st(output, index, sum);
    });
    done(
        "gpt_oss_combine_experts",
        k,
        3 + u32::from(residual.is_some()),
    )
}

/// Reference attention for 64 query heads and eight KV heads of width 64.
/// Q uses token-major rows. K and V are the absolute-position cache prefix.
/// The sink contributes a logit and zero value to the online softmax.
pub fn attention(sliding: bool, subgroup: u32) -> Emitted {
    attention_layout(sliding, subgroup, false)
}

pub fn attention_subgroup(sliding: bool, subgroup: u32) -> Emitted {
    attention_layout(sliding, subgroup, true)
}

fn attention_layout(sliding: bool, subgroup: u32, single_subgroup: bool) -> Emitted {
    let threads = if single_subgroup { subgroup } else { WG };
    assert!(64u32.is_multiple_of(threads));
    let mut k = Kernel::new(threads, subgroup);
    let query = k.buffer(0, Elem::F32);
    let keys = k.buffer(1, Elem::F32);
    let values = k.buffer(2, Elem::F32);
    let sinks = k.buffer(3, Elem::F32);
    let output = k.buffer(4, Elem::F32);
    let state = k.buffer(5, Elem::U32);
    let scratch = k.shared(k.subgroups() + 1, true);
    let g = k.flat_group();
    let lane = k.local_id();
    let dim = k.u(64);
    let token = k.udiv(g, dim);
    let head = k.umod(g, dim);
    let eight = k.u(8);
    let kv_head = k.udiv(head, eight);
    let active_slot = k.u(1);
    let active = k.ld(state, active_slot);
    let valid = k.ult(token, active);
    let q_base = k.imul(g, dim);
    let offsets: Vec<_> = (0..64 / threads)
        .map(|column| {
            let at = k.u(column * threads);
            k.iadd(lane, at)
        })
        .collect();
    let q_indices: Vec<_> = offsets.iter().map(|&at| k.iadd(q_base, at)).collect();
    k.if_else(
        valid,
        |k| {
            let state_slot = k.u(0);
            let start = k.ld(state, state_slot);
            let pos = k.iadd(start, token);
            let one_u = k.u(1);
            let end = k.iadd(pos, one_u);
            let zero = k.u(0);
            let first = if sliding {
                let span = k.u(128);
                let short = k.ult(end, span);
                let from = k.isub(end, span);
                k.select_u(short, zero, from)
            } else {
                zero
            };
            let q: Vec<_> = q_indices.iter().map(|&idx| k.ld(query, idx)).collect();
            let sink = k.ld(sinks, head);
            let max = k.var_f32(sink);
            let one_f = k.f(1.);
            let denom = k.var_f32(one_f);
            let zero_f = k.f(0.);
            let weighted: Vec<_> = offsets.iter().map(|_| k.var_f32(zero_f)).collect();
            k.for_(first, end, one_u, |k, at| {
                let slot = k.imul(at, eight);
                let slot = k.iadd(slot, kv_head);
                let base = k.imul(slot, dim);
                let indices: Vec<_> = offsets.iter().map(|&at| k.iadd(base, at)).collect();
                let mut products = q.iter().zip(&indices).map(|(&q, &at)| (q, at));
                let (q, index) = products.next().unwrap();
                let key = k.ld(keys, index);
                let mut partial = k.fmul(q, key);
                for (q, index) in products {
                    let key = k.ld(keys, index);
                    let product = k.fmul(q, key);
                    partial = k.fadd(partial, product);
                }
                let dot = if single_subgroup {
                    k.sg_fadd(partial)
                } else {
                    k.wg_reduce(partial, scratch, false)
                };
                let inv_dim = k.f(0.125);
                let score = k.fmul(dot, inv_dim);
                let old_max = k.get(max);
                let new_max = k.fmax(old_max, score);
                let old_center = k.fsub(old_max, new_max);
                let new_center = k.fsub(score, new_max);
                let keep = k.exp(old_center);
                let add = k.exp(new_center);
                let total = k.get(denom);
                let total = k.fma(total, keep, add);
                k.set(max, new_max);
                k.set(denom, total);
                for (&weighted, index) in weighted.iter().zip(indices) {
                    let accum = k.get(weighted);
                    let accum = k.fmul(accum, keep);
                    let value = k.ld(values, index);
                    let accum = k.fma(value, add, accum);
                    k.set(weighted, accum);
                }
            });
            let total = k.get(denom);
            for (&weighted, &index) in weighted.iter().zip(&q_indices) {
                let accum = k.get(weighted);
                let result = k.fdiv(accum, total);
                k.st(output, index, result);
            }
        },
        |k| {
            let zero = k.f(0.);
            for &index in &q_indices {
                k.st(output, index, zero);
            }
        },
    );
    let name = if single_subgroup {
        format!("gpt_oss_attention_subgroup_{sliding}")
    } else {
        format!("gpt_oss_attention_{sliding}")
    };
    done(name, k, 6)
}

/// BF16 row-major matrix, optional FP32 bias and optional FP32 residual.
pub fn dense(
    input_width: u32,
    rows: u32,
    bias: bool,
    residual: bool,
    subgroup: u32,
    rows_per_group: u32,
) -> Emitted {
    dense_strided(
        input_width,
        rows,
        bias,
        residual,
        subgroup,
        rows_per_group,
        0,
    )
}

pub(super) fn dense_strided(
    input_width: u32,
    rows: u32,
    bias: bool,
    residual: bool,
    subgroup: u32,
    rows_per_group: u32,
    weight_pad: u32,
) -> Emitted {
    assert_eq!(weight_pad % 2, 0);
    assert_eq!(input_width % 2, 0);
    assert!(matches!(rows_per_group, 1 | 4));
    assert_eq!(rows % rows_per_group, 0);
    let wave_rows = rows_per_group > 1;
    let mut k = Kernel::new(
        if wave_rows {
            subgroup * rows_per_group
        } else {
            WG
        },
        subgroup,
    );
    let weights = k.buffer(0, Elem::U32);
    let input = k.buffer(1, Elem::F32);
    let output = k.buffer(2, Elem::F32);
    let bias = bias.then(|| k.buffer(3, Elem::F32));
    let residual = residual.then(|| k.buffer(3 + u32::from(bias.is_some()), Elem::F32));
    let scratch = k.shared(k.subgroups() + 1, true);
    let mut group = k.flat_group();
    let lane = if wave_rows {
        let factor = k.u(rows_per_group);
        let base = k.imul(group, factor);
        let id = k.subgroup_id();
        group = k.iadd(base, id);
        k.lane()
    } else {
        k.local_id()
    };
    let rows = k.u(rows);
    let row = k.umod(group, rows);
    let token = k.udiv(group, rows);
    let width = k.u(input_width);
    let pairs = k.u(input_width / 2);
    let pitch = k.u((input_width + weight_pad) / 2);
    let w_base = k.imul(row, pitch);
    let x_base = k.imul(token, width);
    let step = k.u(if wave_rows { subgroup } else { WG });
    let zero = k.f(0.);
    let accumulator = k.var_f32(zero);
    k.for_(lane, pairs, step, |k, pair| {
        let w = k.iadd(w_base, pair);
        let packed = k.ld(weights, w);
        let shift = k.u(16);
        let high_mask = k.u(0xffff0000);
        let low = k.shl(packed, shift);
        let high = k.and(packed, high_mask);
        let low = k.bits_to_f(low);
        let high = k.bits_to_f(high);
        let two = k.u(2);
        let column = k.imul(pair, two);
        let x0 = k.iadd(x_base, column);
        let one = k.u(1);
        let x1 = k.iadd(x0, one);
        let x0 = k.ld(input, x0);
        let x1 = k.ld(input, x1);
        let acc = k.get(accumulator);
        let acc = k.fma(low, x0, acc);
        let acc = k.fma(high, x1, acc);
        k.set(accumulator, acc);
    });
    let partial = k.get(accumulator);
    let dot = if wave_rows {
        k.sg_fadd(partial)
    } else {
        k.wg_reduce(partial, scratch, false)
    };
    let zero = k.u(0);
    let first = k.ieq(lane, zero);
    k.if_(first, |k| {
        let mut v = dot;
        if let Some(bias) = bias {
            let b = k.ld(bias, row);
            v = k.fadd(v, b);
        }
        if let Some(residual) = residual {
            let r = k.ld(residual, group);
            v = k.fadd(v, r);
        }
        k.st(output, group, v);
    });
    done(
        "gpt_oss_dense_bf16",
        k,
        3 + u32::from(bias.is_some()) + u32::from(residual.is_some()),
    )
}

pub fn rms_norm(subgroup: u32) -> Emitted {
    let wg = 256;
    let mut k = Kernel::new(wg, subgroup);
    let input = k.buffer(0, Elem::F32);
    let weights = k.buffer(1, Elem::F32);
    let output = k.buffer(2, Elem::F32);
    let scratch = k.shared(k.subgroups() + 1, true);
    let token = k.flat_group();
    let width = k.u(WIDTH as u32);
    let base = k.imul(token, width);
    let lane = k.local_id();
    let step = k.u(wg);
    let zero = k.f(0.);
    let acc = k.var_f32(zero);
    k.for_(lane, width, step, |k, col| {
        let i = k.iadd(base, col);
        let x = k.ld(input, i);
        let s = k.get(acc);
        let s = k.fma(x, x, s);
        k.set(acc, s);
    });
    let a = k.get(acc);
    let sum = k.wg_reduce(a, scratch, false);
    let inv_width = k.f(1. / WIDTH as f32);
    let mean = k.fmul(sum, inv_width);
    let epsilon = k.f(1e-5);
    let variance = k.fadd(mean, epsilon);
    let inv = k.rsqrt(variance);
    k.for_(lane, width, step, |k, col| {
        let i = k.iadd(base, col);
        let x = k.ld(input, i);
        let w = k.ld(weights, col);
        let normalized = k.fmul(x, inv);
        let y = k.fmul(normalized, w);
        k.st(output, i, y);
    });
    done("gpt_oss_rms_norm", k, 3)
}

/// Rotate Q and synchronize the absolute-position K/V slots for a new token tile.
/// State word 0 gives the first absolute position, word 1 the active token count.
pub fn rope_cache(subgroup: u32) -> Emitted {
    let mut k = Kernel::new(WG, subgroup);
    let q = k.buffer(0, Elem::F32);
    let keys = k.buffer(1, Elem::F32);
    let values = k.buffer(2, Elem::F32);
    let output = k.buffer(3, Elem::F32);
    let keys_cache = k.buffer(4, Elem::F32);
    let values_cache = k.buffer(5, Elem::F32);
    let state = k.buffer(6, Elem::U32);
    let frequency = k.buffer(7, Elem::F32);
    let group = k.flat_group();
    let heads = k.u(72);
    let token = k.udiv(group, heads);
    let head = k.umod(group, heads);
    let lane = k.local_id();
    let one = k.u(1);
    let active = k.ld(state, one);
    let valid = k.ult(token, active);
    let half = k.u(32);
    let first_half = k.ult(lane, half);
    let zero = k.u(0);
    let start = k.ld(state, zero);
    let pos = k.iadd(start, token);
    let pos_float = k.u2f(pos);
    let query_heads = k.u(64);
    let is_query = k.ult(head, query_heads);
    let dim = k.u(64);
    let kv_heads = k.u(8);
    let gain_idx = k.u(32);
    let gain = k.ld(frequency, gain_idx);

    k.if_(valid, |k| {
        k.if_(first_half, |k| {
            let inv = k.ld(frequency, lane);
            let angle = k.fmul(pos_float, inv);
            let cos = k.cos(angle);
            let sin = k.sin(angle);
            let cos = k.fmul(cos, gain);
            let sin = k.fmul(sin, gain);
            k.if_else(
                is_query,
                |k| {
                    let base = k.imul(token, query_heads);
                    let base = k.iadd(base, head);
                    let base = k.imul(base, dim);
                    let i = k.iadd(base, lane);
                    let j = k.iadd(i, half);
                    let a = k.ld(q, i);
                    let b = k.ld(q, j);
                    let ac = k.fmul(a, cos);
                    let bs = k.fmul(b, sin);
                    let bc = k.fmul(b, cos);
                    let a = k.fmul(a, sin);
                    let lo = k.fsub(ac, bs);
                    let hi = k.fadd(bc, a);
                    k.st(output, i, lo);
                    k.st(output, j, hi);
                },
                |k| {
                    let h = k.isub(head, query_heads);
                    let base = k.imul(token, kv_heads);
                    let base = k.iadd(base, h);
                    let base = k.imul(base, dim);
                    let i = k.iadd(base, lane);
                    let j = k.iadd(i, half);
                    let a = k.ld(keys, i);
                    let b = k.ld(keys, j);
                    let ac = k.fmul(a, cos);
                    let bs = k.fmul(b, sin);
                    let bc = k.fmul(b, cos);
                    let a = k.fmul(a, sin);
                    let lo = k.fsub(ac, bs);
                    let hi = k.fadd(bc, a);
                    let cached = k.imul(pos, kv_heads);
                    let cached = k.iadd(cached, h);
                    let cached = k.imul(cached, dim);
                    let ci = k.iadd(cached, lane);
                    let cj = k.iadd(ci, half);
                    k.st(keys_cache, ci, lo);
                    k.st(keys_cache, cj, hi);
                    let vi = k.ld(values, i);
                    let vj = k.ld(values, j);
                    k.st(values_cache, ci, vi);
                    k.st(values_cache, cj, vj);
                },
            );
        });
    });
    done("gpt_oss_rope_cache", k, 8)
}

/// Produce consecutive four-slot records for each expert in a prefill tile.
/// Record word zero holds the expert; unused records have expert 32. Padded
/// lane entries use slot 64, so the projection can leave their outputs alone.
pub fn group_routes(subgroup: u32) -> Emitted {
    let mut k = Kernel::new(WG, subgroup);
    let routes = k.buffer(0, Elem::U32);
    let records = k.buffer(1, Elem::U32);
    let lane = k.local_id();
    let zero = k.u(0);
    let one = k.u(1);
    let four = k.u(4);
    let slots = k.u(64);
    let stride = k.u(5);
    let invalid_expert = k.u(32);
    let invalid_slot = k.u(64);
    let first = k.ieq(lane, zero);
    // Initial scalar grouping keeps order predictable. The projection groups
    // are much larger than this scan, and the unused records are cheap exits.
    k.if_(first, |k| {
        let written = k.var_u32(zero);
        k.for_(zero, invalid_expert, one, |k, expert| {
            let filled = k.var_u32(zero);
            k.for_(zero, slots, one, |k, slot| {
                let routed = k.ld(routes, slot);
                let is_expert = k.ieq(routed, expert);
                k.if_(is_expert, |k| {
                    let r = k.get(written);
                    let count = k.get(filled);
                    let base = k.imul(r, stride);
                    k.st(records, base, expert);
                    let field = k.iadd(count, one);
                    let addr = k.iadd(base, field);
                    k.st(records, addr, slot);
                    let next = k.iadd(count, one);
                    let complete = k.ieq(next, four);
                    let r_next = k.iadd(r, one);
                    let r = k.select_u(complete, r_next, r);
                    let count = k.select_u(complete, zero, next);
                    k.set(written, r);
                    k.set(filled, count);
                });
            });
            let count = k.get(filled);
            let has_tail = k.ult(zero, count);
            k.if_(has_tail, |k| {
                let r = k.get(written);
                let base = k.imul(r, stride);
                k.for_(count, four, one, |k, index| {
                    let field = k.iadd(index, one);
                    let addr = k.iadd(base, field);
                    k.st(records, addr, invalid_slot);
                });
                let r = k.iadd(r, one);
                k.set(written, r);
            });
        });
        let r = k.get(written);
        k.for_(r, invalid_slot, one, |k, index| {
            let base = k.imul(index, stride);
            k.st(records, base, invalid_expert);
        });
    });
    done("gpt_oss_group_routes", k, 2)
}
