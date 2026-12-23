//! Direct SPIR-V control for the RDNA3 saturation test.
use super::*;

fn stamp(k: &mut Kernel, buf: Buf, offset: u32) {
    let u = k.t.u32;
    let pair = k.b.type_vector(u, 2);
    let device = k.u(1);
    let subgroup = k.u(3);
    let rt = k.b.read_clock_khr(pair, None, device).unwrap();
    let raw = k.b.read_clock_khr(pair, None, subgroup).unwrap();
    let lane = k.local_id();
    let zero = k.u(0);
    let first = k.ieq(lane, zero);
    k.if_(first, |k| {
        let lo = k.b.composite_extract(u, None, rt, [0]).unwrap();
        let hi = k.b.composite_extract(u, None, rt, [1]).unwrap();
        let c = k.b.composite_extract(u, None, raw, [0]).unwrap();
        let g = k.group_id(0);
        let twice = k.iadd(g, g);
        let off = k.u(offset);
        let index = k.iadd(twice, off);
        let tag = k.iadd(index, device);
        let v = k.uvec4([lo, hi, c, tag]);
        k.st(buf, index, v);
    });
}

pub(crate) fn emit(chains: u32, width: u32, clocks: bool, mode: &str) -> Vec<u32> {
    assert!((1..=16).contains(&chains) && width.is_multiple_of(chains));
    let mut k = Kernel::new(32, 32);
    k.vulkan_memory_model();
    let input = k.buffer(0, Elem::UVec4);
    k.nonwritable(input);
    let output = k.buffer(1, Elem::F32);
    let log = clocks.then(|| {
        k.b.capability(spirv::Capability::ShaderClockKHR);
        k.b.extension("SPV_KHR_shader_clock");
        k.buffer(2, Elem::UVec4)
    });
    let uint = k.t.u32;
    let push = spirv::StorageClass::PushConstant;
    let block = k.b.type_struct([uint]);
    k.b.decorate(block, spirv::Decoration::Block, []);
    k.b.member_decorate(
        block,
        0,
        spirv::Decoration::Offset,
        [Operand::LiteralBit32(0)],
    );
    let ptr = k.ptr(push, block);
    let p = k.b.id();
    k.b.module_mut().types_global_values.push(Instruction::new(
        spirv::Op::Variable,
        Some(ptr),
        Some(p),
        vec![Operand::StorageClass(push)],
    ));
    k.globals.push(p);
    let pr = k.ptr(push, uint);
    let zero = k.u(0);
    let addr = k.b.access_chain(pr, None, p, [zero]).unwrap();
    let n = k.b.load(uint, None, addr, None, []).unwrap();
    let a = k.coopmat_type(CoopElem::F16, 16, 16, 0);
    let b = k.coopmat_type(CoopElem::F16, 16, 16, 1);
    let f = k.coopmat_type(CoopElem::F32, 16, 16, 2);
    if mode == "array" {
        let four = k.u(4);
        let count = k.u(chains);
        let one = k.u(1);
        let size = k.u(32);
        let array = |k: &mut Kernel, ty, len| {
            let arr = k.b.type_array(ty, len);
            let v = k.var(arr);
            let p = k.ptr(spirv::StorageClass::Function, ty);
            move |k: &mut Kernel, i| Var {
                ty,
                var: k.b.access_chain(p, None, v.var, [i]).unwrap(),
            }
        };
        let av = array(&mut k, a, four);
        let bv = array(&mut k, b, four);
        let cv = array(&mut k, f, count);
        k.for_(zero, four, one, |k, i| {
            let ia = k.imul(i, size);
            let j = k.iadd(four, i);
            let ib = k.imul(j, size);
            let x = k.coop_load(a, input, ia, false, 2);
            let aa = av(k, i);
            k.set(aa, x);
            let y = k.coop_load(b, input, ib, true, 2);
            let bb = bv(k, i);
            k.set(bb, y);
        });
        k.for_(zero, count, one, |k, i| {
            let value = k.u2f(i);
            let fill = k.b.composite_construct(f, None, [value]).unwrap();
            let v = cv(k, i);
            k.set(v, fill);
        });
        if let Some(log) = log {
            stamp(&mut k, log, 0);
        }
        let step = k.u(width);
        k.for_(zero, n, step, |k, _| {
            for i in 0..width {
                let j = i % chains;
                let ia = k.u(j % 4);
                let ib = k.u(j / 4);
                let ic = k.u(j);
                let a = av(k, ia);
                let b = bv(k, ib);
                let c = cv(k, ic);
                let x = k.get(a);
                let y = k.get(b);
                let z = k.get(c);
                let prod = k.coop_muladd(f, x, y, z);
                k.set(c, prod);
            }
        });
        if let Some(log) = log {
            stamp(&mut k, log, 1);
        }
        let init = k.f(0.);
        let sum = k.var_f32(init);
        k.for_(zero, count, one, |k, i| {
            let cell = cv(k, i);
            let mat = k.get(cell);
            for j in 0..8 {
                let x = k.coop_elem_f32(mat, j);
                let v = k.get(sum);
                let t = k.fadd(v, x);
                k.set(sum, t);
            }
        });
        let pos = k.global_id();
        let value = k.get(sum);
        k.st(output, pos, value);
        return k.finish();
    }
    let mut left = Vec::new();
    let mut right = Vec::new();
    for i in 0..4 {
        let ia = k.u(32 * i);
        let ib = k.u(32 * (i + 4));
        left.push(k.coop_load(a, input, ia, false, 2));
        right.push(k.coop_load(b, input, ib, true, 2));
    }
    if let Some(log) = log {
        stamp(&mut k, log, 0);
    }
    let step = k.u(width);
    let matrices = if mode == "reload" {
        let av = left.iter().map(|&x| k.var_of(a, x)).collect::<Vec<_>>();
        let bv = right.iter().map(|&x| k.var_of(b, x)).collect::<Vec<_>>();
        let cells = (0..chains)
            .map(|i| {
                let seed = k.coopmat_fill(f, CoopElem::F32, i as f32);
                k.var_of(f, seed)
            })
            .collect::<Vec<_>>();
        k.for_(zero, n, step, |k, _| {
            for i in 0..width {
                let j = (i % chains) as usize;
                let lhs = k.get(av[j % 4]);
                let rhs = k.get(bv[j / 4]);
                let c = k.get(cells[j]);
                let prod = k.coop_muladd(f, lhs, rhs, c);
                k.set(cells[j], prod);
            }
        });
        cells.iter().map(|&v| k.get(v)).collect()
    } else if mode == "ssa" {
        let entry = k.b.id();
        let header = k.b.id();
        let body = k.b.id();
        let cont = k.b.id();
        let exit = k.b.id();
        k.b.branch(entry).unwrap();
        k.b.begin_block(Some(entry)).unwrap();
        k.b.branch(header).unwrap();
        k.b.begin_block(Some(header)).unwrap();
        let next = k.b.id();
        let index = k.b.phi(uint, None, [(zero, entry), (next, cont)]).unwrap();
        let mut acc = vec![];
        let mut updates = vec![];
        for i in 0..chains {
            let seed = k.coopmat_fill(f, CoopElem::F32, i as f32);
            let id = k.b.id();
            updates.push(id);
            acc.push(k.b.phi(f, None, [(seed, entry), (id, cont)]).unwrap());
        }
        let more = k.ult(index, n);
        k.b.loop_merge(exit, cont, spirv::LoopControl::NONE, [])
            .unwrap();
        k.b.branch_conditional(more, body, exit, []).unwrap();
        k.b.begin_block(Some(body)).unwrap();
        let mut live = acc.clone();
        for i in 0..width {
            let j = (i % chains) as usize;
            let id = (i + chains >= width).then_some(updates[j]);
            live[j] =
                k.b.cooperative_matrix_mul_add_khr(f, id, left[j % 4], right[j / 4], live[j], None)
                    .unwrap();
        }
        k.b.branch(cont).unwrap();
        k.b.begin_block(Some(cont)).unwrap();
        k.b.i_add(uint, Some(next), index, step).unwrap();
        k.b.branch(header).unwrap();
        k.b.begin_block(Some(exit)).unwrap();
        acc
    } else {
        let cells = (0..chains)
            .map(|i| {
                let seed = k.coopmat_fill(f, CoopElem::F32, i as f32);
                k.var_of(f, seed)
            })
            .collect::<Vec<_>>();
        k.for_(zero, n, step, |k, _| {
            let mut acc = cells.iter().map(|&v| k.get(v)).collect::<Vec<_>>();
            for i in 0..width {
                let j = (i % chains) as usize;
                acc[j] = k.coop_muladd(f, left[j % 4], right[j / 4], acc[j]);
            }
            for (&v, x) in cells.iter().zip(acc) {
                k.set(v, x);
            }
        });
        cells.iter().map(|&v| k.get(v)).collect()
    };
    if let Some(log) = log {
        stamp(&mut k, log, 1);
    }
    let mut sum = k.f(0.);
    for mat in matrices {
        for i in 0..8 {
            let x = k.coop_elem_f32(mat, i);
            sum = k.fadd(sum, x);
        }
    }
    let pos = k.global_id();
    k.st(output, pos, sum);
    k.finish()
}

#[test]
fn product_counts() {
    for clocks in [false, true] {
        for mode in ["ssa", "direct", "reload", "array"] {
            let m = rspirv::dr::load_words(emit(16, 128, clocks, mode)).unwrap();
            let count = |op| m.all_inst_iter().filter(|i| i.class.opcode == op).count();
            assert_eq!(count(spirv::Op::CooperativeMatrixMulAddKHR), 128);
            assert_eq!(count(spirv::Op::ReadClockKHR), if clocks { 4 } else { 0 });
            assert_eq!(count(spirv::Op::Phi), if mode == "ssa" { 17 } else { 0 });
        }
    }
}
