// SPDX-FileCopyrightText: 2026 RhaiX's Contributors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! `insta` inline snapshot tests for `RhaiX` AST and 32/64-bit register bytecode output.

use bumpalo::Bump;
use rhaix::{Engine, RhaiXError, parser};

#[test]
fn snapshot_bytecode_for_loop_and_switch() -> Result<(), RhaiXError> {
    let engine = Engine::new();
    let module = engine.compile(
        r"
        fn classify(x) {
            switch x {
                0 => 10,
                1 => 20,
                _ => x + 1,
            }
        }
        let s = 0;
        for i in 0..4 {
            s = s + classify(i);
        }
        s
        ",
    )?;
    let disasm = format!(
        "{}\n{}",
        module.functions[0].disassemble(),
        module.entry.disassemble()
    );
    insta::assert_snapshot!(disasm, @"
    fn classify (params=1, max_regs=10, words=18)
      0000 [32b]: LoadPrim     r1, 0, 0
      0001 [32b]: LoadInt      r2, sbx=0
      0002 [32b]: Eq           r3, 0, 2
      0003 [32b]: JmpIfFalse   r3, sbx=3
      0004 [32b]: LoadInt      r4, sbx=10
      0005 [32b]: Move         r1, 4, 0
      0006 [32b]: Jmp          r0, sbx=10
      0007 [32b]: LoadInt      r5, sbx=1
      0008 [32b]: Eq           r6, 0, 5
      0009 [32b]: JmpIfFalse   r6, sbx=3
      0010 [32b]: LoadInt      r7, sbx=20
      0011 [32b]: Move         r1, 7, 0
      0012 [32b]: Jmp          r0, sbx=4
      0013 [32b]: LoadInt      r8, sbx=1
      0014 [32b]: Add          r9, 0, 8
      0015 [32b]: Move         r1, 9, 0
      0016 [32b]: Jmp          r0, sbx=0
      0017 [32b]: Ret          r1, 0, 0

    fn <main> (params=0, max_regs=11, words=16)
      0000 [32b]: LoadInt      r0, sbx=0
      0001 [32b]: Move         r1, 0, 0
      0002 [32b]: LoadInt      r2, sbx=0
      0003 [32b]: LoadInt      r3, sbx=4
      0004 [32b]: Move         r4, 2, 0
      0005 [32b]: LoadInt      r5, sbx=1
      0006 [32b]: Lt           r6, 4, 3
      0007 [32b]: JmpIfFalse   r6, sbx=7
      0008 [32b]: Move         r8, 4, 0
      0009 [32b]: Call         r7, 0, 1
      0010 [32b]: Add          r9, 1, 7
      0011 [32b]: Move         r1, 9, 0
      0012 [32b]: LoadPrim     r10, 0, 0
      0013 [32b]: Add          r4, 4, 5
      0014 [32b]: Jmp          r0, sbx=-9
      0015 [32b]: Ret          r1, 0, 0
    ");
    Ok(())
}

#[test]
fn snapshot_ast_for_closure_and_map() -> Result<(), RhaiXError> {
    let arena = Bump::new();
    let program = parser::parse(
        &arena,
        r"
        const LIMIT = 5;
        let f = |x| x * LIMIT;
        #{ value: f.call(3) }
        ",
    )?;
    insta::assert_debug_snapshot!(program, @r#"
    Program {
        functions: [],
        stmts: [
            Let {
                name: "LIMIT",
                is_const: true,
                value: Int(
                    5,
                    Span {
                        start: 23,
                        end: 24,
                    },
                ),
                span: Span {
                    start: 9,
                    end: 25,
                },
            },
            Let {
                name: "f",
                is_const: false,
                value: Closure {
                    params: [
                        "x",
                    ],
                    body: Binary {
                        op: Mul,
                        lhs: Ident(
                            "x",
                            Span {
                                start: 46,
                                end: 47,
                            },
                        ),
                        rhs: Ident(
                            "LIMIT",
                            Span {
                                start: 50,
                                end: 55,
                            },
                        ),
                        span: Span {
                            start: 46,
                            end: 55,
                        },
                    },
                    span: Span {
                        start: 42,
                        end: 55,
                    },
                },
                span: Span {
                    start: 34,
                    end: 56,
                },
            },
        ],
        tail: Some(
            Map {
                entries: [
                    (
                        "value",
                        MethodCall {
                            target: Ident(
                                "f",
                                Span {
                                    start: 75,
                                    end: 76,
                                },
                            ),
                            method: "call",
                            args: [
                                Int(
                                    3,
                                    Span {
                                        start: 82,
                                        end: 83,
                                    },
                                ),
                            ],
                            span: Span {
                                start: 75,
                                end: 84,
                            },
                        },
                    ),
                ],
                span: Span {
                    start: 65,
                    end: 86,
                },
            },
        ),
    }
    "#);
    Ok(())
}
