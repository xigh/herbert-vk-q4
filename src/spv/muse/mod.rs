//! Muse SPIR-V, including translated instruction schedules for parity with
//! every legacy production preset. Neither glslc nor cached driver binaries
//! are used by this emitter. Unknown presets are errors, never a fallback.
pub(crate) mod boost;
mod dense;
pub(crate) mod hybrid;
#[cfg(test)]
pub(crate) mod wave;
use rspirv::spirv::Op;
#[rustfmt::skip]
mod instructions;
#[rustfmt::skip]
mod schedules;

#[inline]
fn instruction<const N: usize>(dst: &mut Vec<u32>, (op, args): &(Op, [u32; N])) {
    dst.push((((N + 1) as u32) << 16) | *op as u32);
    dst.extend_from_slice(args);
}

pub(crate) fn emit(
    name: &str,
    bindings: u32,
    defines: &[&str],
    half: bool,
    backend: &str,
) -> Option<Vec<u32>> {
    let key = format!(
        "{}__{}__{}__{}",
        name,
        bindings,
        u8::from(half),
        defines.join("_")
    );
    let (bound, program) = schedules::lookup(&key)?;
    if half && backend == "manual" {
        if let Some(words) = dense::emit(name) {
            return Some(words);
        }
    }
    let mut dst = Vec::with_capacity(program.len() * 5 + 5);
    // SPIR-V 1.5, anonymous generator, ID bound and reserved schema.
    dst.extend_from_slice(&[0x07230203, 0x00010500, 0, bound, 0]);
    for &op in program {
        instructions::append(&mut dst, op);
    }
    Some(dst)
}

#[test]
fn routes() {
    assert!(emit("bogus", 4, &[], true, "schedule").is_none());
    for half in [false, true] {
        let module = emit("mm", 4, &[], half, "schedule").unwrap();
        assert_eq!(
            rspirv::dr::load_words(module).unwrap().entry_points.len(),
            1
        );
    }
}
