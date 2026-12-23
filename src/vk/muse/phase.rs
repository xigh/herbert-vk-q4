//! Group visibility at the producer → consumer barrier in dual FP16.
//! Only applies to the two straight-line LDS stages emitted by issue.rs.
use super::*;
use rspirv::{
    binary::Assemble,
    dr::{load_words, Operand},
    spirv::{MemoryAccess as Access, MemorySemantics as Sem, Op, StorageClass},
};
use std::collections::HashSet;

pub(super) fn group(words: &[u32], mode: &str) -> Result<Vec<u32>> {
    let bad = || HerbertError::Backend("unexpected layout for Muse workgroup phases".into());
    let mut m =
        load_words(words).map_err(|e| HerbertError::Backend(format!("Muse phases {e:?}")))?;
    let (stores, loads) = match mode {
        "ISSUE_STORES" => (true, false),
        "ISSUE_LOADS" => (false, true),
        "ISSUE_BOTH" => (true, true),
        _ => return Err(bad()),
    };
    let uint = m
        .types_global_values
        .iter()
        .find(|i| {
            i.class.opcode == Op::TypeInt
                && i.operands == [Operand::LiteralBit32(32), Operand::LiteralBit32(0)]
        })
        .and_then(|i| i.result_id)
        .ok_or_else(bad)?;
    let constant = |v| {
        m.types_global_values
            .iter()
            .find(|i| {
                i.class.opcode == Op::Constant
                    && i.result_type == Some(uint)
                    && i.operands == [Operand::LiteralBit32(v)]
            })
            .cloned()
            .ok_or_else(bad)
    };
    let wg = Operand::IdScope(constant(2)?.result_id.ok_or_else(bad)?);
    let mut semantics = Sem::ACQUIRE_RELEASE | Sem::WORKGROUP_MEMORY;
    let mut phase = constant(semantics.bits())?;
    let old = Operand::IdMemorySemantics(phase.result_id.ok_or_else(bad)?);
    if stores {
        semantics |= Sem::MAKE_AVAILABLE;
    }
    if loads {
        semantics |= Sem::MAKE_VISIBLE;
    }
    let hdr = m.header.as_mut().ok_or_else(bad)?;
    let id = hdr.bound;
    hdr.bound += 1;
    phase.result_id = Some(id);
    phase.operands[0] = Operand::LiteralBit32(semantics.bits());
    m.types_global_values.push(phase);
    let tys = m
        .types_global_values
        .iter()
        .filter(|i| {
            i.class.opcode == Op::TypePointer
                && i.operands.first() == Some(&Operand::StorageClass(StorageClass::Workgroup))
        })
        .filter_map(|i| i.result_id)
        .collect::<HashSet<_>>();
    let ptrs = m
        .all_inst_iter()
        .filter(|i| {
            i.class.opcode == Op::AccessChain && i.result_type.is_some_and(|t| tys.contains(&t))
        })
        .filter_map(|i| i.result_id)
        .collect::<HashSet<_>>();
    let mut index = 0;
    let mut count = [0; 4];
    for inst in m.all_inst_iter_mut() {
        let args = &mut inst.operands;
        let (is_store, flag, enabled) = match inst.class.opcode {
            Op::ControlBarrier => {
                if args.as_slice() != [wg.clone(), wg.clone(), old.clone()] || index >= 4 {
                    return Err(bad());
                }
                if index % 2 == 0 {
                    args[2] = Operand::IdMemorySemantics(id);
                }
                index += 1;
                continue;
            }
            Op::Store => (true, Access::MAKE_POINTER_AVAILABLE, stores),
            Op::CooperativeMatrixLoadKHR => (false, Access::MAKE_POINTER_VISIBLE, loads),
            _ => continue,
        };
        let Some(Operand::IdRef(ptr)) = args.first() else {
            return Err(bad());
        };
        if !ptrs.contains(ptr) {
            continue;
        }
        let plain = Access::NON_PRIVATE_POINTER;
        if index >= 4
            || (index % 2 == 0) != is_store
            || !args.ends_with(&[Operand::MemoryAccess(plain | flag), wg.clone()])
        {
            return Err(HerbertError::Backend(format!(
                "unexpected phase {index} {args:?}"
            )));
        }
        count[index] += 1;
        if enabled {
            args.pop();
            *args.last_mut().ok_or_else(bad)? = Operand::MemoryAccess(plain);
        }
    }
    if index != 4 || count != [2, 32, 2, 32] {
        return Err(HerbertError::Backend(format!(
            "unexpected phase counts {index} {count:?}"
        )));
    }
    let result = m.assemble();
    #[cfg(test)]
    {
        let mut validator = Command::new("spirv-val")
            .args(["--target-env", "vulkan1.2", "-"])
            .stdin(Stdio::piped())
            .spawn()?;
        validator.stdin.take().unwrap().write_all(
            &result
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        if !validator.wait()?.success() {
            return Err(bad());
        }
    }
    Ok(result)
}
