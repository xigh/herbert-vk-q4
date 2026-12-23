//! Generate fixed schedules inside the original K=64 loop. +lds uses b4.
//! (name, A lookahead, B lookahead, issue slot of next global A tile).
use std::fmt::Write;

pub const CASES: &[(&str, usize, usize, usize)] = &[
    ("b0", 0, 0, 0),
    ("b1", 0, 1, 0),
    ("b2", 0, 2, 0),
    ("b4", 0, 4, 0),
    ("b6", 0, 6, 0),
    ("b8", 0, 8, 0),
    ("b12", 0, 12, 0),
    ("b16", 0, 16, 0),
    ("a2b2", 2, 2, 0),
    ("a4b4", 4, 4, 0),
    ("a8b8", 8, 8, 0),
    ("a4b0", 4, 0, 0),
    ("a8b0", 8, 0, 0),
    ("mid0", 0, 0, 32),
    ("mid4", 0, 4, 32),
    ("mid8", 0, 8, 32),
    ("late0", 0, 0, 56),
    ("late4", 0, 4, 56),
    ("late8", 0, 8, 56),
    ("late16", 0, 16, 56),
    ("lateab", 4, 4, 56),
    ("end0", 0, 0, 64),
    ("end4", 0, 4, 64),
    ("end8", 0, 8, 64),
];

pub fn shader(template: &str, key: &str, pair: bool) -> String {
    let &(_, da, db, global) = CASES.iter().find(|c| c.0 == key).unwrap();
    let (begin, rest) = template.split_once("#ifdef XA_LATE\n").unwrap();
    let (_, end) = rest.split_once("#ifndef FENCE\n").unwrap();
    let mut out = String::from(begin);
    out.push_str("MAT(float16_t,A) lhs[16];\nMAT(float16_t,B) rhs[16];\n");
    for slot in 0..=64 {
        if slot == global {
            out.push_str("for(uint j=0;j<AX;j++) xx[j]=x[ax+j*THREADS];\n");
        }
        // Each z slice has its own SSA values. Advancing a load must
        // never overwrite an operand still used by the preceding slice.
        for z in 0usize..4 {
            for i in 0..4 {
                if (16 * z).saturating_sub(da) == slot {
                    writeln!(out,"coopMatLoad(lhs[{}],a,(r+{}u)*STRIDE+{}u,STRIDE,gl_CooperativeMatrixLayoutRowMajor);",4*z+i,i*16,z*2).unwrap();
                }
            }
            for j in 0..4 {
                if (16 * z + 4 * j).saturating_sub(db) == slot {
                    let col = if pair {
                        format!("c/2+{}u", j % 2 * 16 + j / 2 * 64)
                    } else {
                        format!("c+{}u", j * 16)
                    };
                    writeln!(out,"coopMatLoad(rhs[{}],b,({col})*BSTRIDE+{}u,BSTRIDE,gl_CooperativeMatrixLayoutColumnMajor);",4*z+j,z*2).unwrap();
                }
            }
        }
        if slot < 64 {
            let (z, i, j) = (slot / 16, slot % 4, slot / 4 % 4);
            writeln!(
                out,
                "acc[{i}][{j}]=coopMatMulAdd(lhs[{}],rhs[{}],acc[{i}][{j}]);",
                4 * z + i,
                4 * z + j
            )
            .unwrap();
        }
    }
    out.push_str("#ifndef FENCE\n");
    out.push_str(end);
    out
}

#[test]
fn complete_schedules() {
    let mut names = std::collections::HashSet::new();
    for &(key, _, _, _) in CASES {
        assert!(names.insert(key));
        for pair in [false, true] {
            let glsl = shader(include_str!("staged.comp"), key, pair);
            let body = glsl
                .split_once("lhs[16];")
                .unwrap()
                .1
                .split_once("#ifndef FENCE")
                .unwrap()
                .0;
            assert_eq!(body.matches("coopMatLoad").count(), 32);
            assert_eq!(body.matches("coopMatMulAdd").count(), 64);
            assert_eq!(body.matches("xx[j]=").count(), 1);
            for t in 0..16 {
                for name in ["lhs", "rhs"] {
                    let id = format!("{name}[{t}]");
                    assert!(
                        body.find(&id) == body.find(&format!("coopMatLoad({id},")).map(|x| x + 12)
                    );
                    assert_eq!(body.matches(&id).count(), 5);
                }
            }
        }
    }
}
