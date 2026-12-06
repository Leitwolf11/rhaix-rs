// SPDX-FileCopyrightText: 2026 RhaiX's Contributors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! `RhaiX` (`rhaix-rs`): A custom Rhai implementation in Rust.
//!
//! Features a handwritten lexer, `bumpalo` Pratt parser, variable-length 32/64-bit register
//! bytecode VM, AARC + Bacon-Rajan cycle collector, and optional Tier-1 Baseline JIT
//! (`default = ["jit"]`).

pub mod ast;
pub mod bytecode;
pub mod compiler;
pub mod error;
#[cfg(feature = "jit")]
pub mod jit;
pub mod lexer;
pub mod parser;
pub mod rc;
pub mod span;
pub mod value;
pub mod vm;

use bumpalo::Bump;
use bumpalo_herd::Herd;
pub use compiler::CompiledModule;
pub use error::RhaiXError;
pub use rc::AarcHeap;
pub use span::Span;
pub use value::{ObjId, Value};
pub use vm::Vm;

/// High-level `RhaiX` scripting engine entry point.
#[derive(Default)]
pub struct Engine {
    vm: Vm,
}

impl Engine {
    /// Creates a new `RhaiX` [`Engine`].
    #[must_use]
    pub fn new() -> Self {
        Self { vm: Vm::new() }
    }

    /// Compiles `source` into a reusable [`CompiledModule`].
    ///
    /// # Errors
    ///
    /// Returns [`RhaiXError`] on lex, parse, or compile failure.
    pub fn compile(&self, source: &str) -> Result<CompiledModule, RhaiXError> {
        let arena = Bump::new();
        let program = parser::parse(&arena, source)?;
        compiler::compile(&program)
    }

    /// Compiles `source` using a pooled [`bumpalo_herd::Herd`] AST arena.
    ///
    /// Useful when compiling many scripts in parallel across worker threads.
    ///
    /// # Errors
    ///
    /// Returns [`RhaiXError`] on lex, parse, or compile failure.
    pub fn compile_in_herd(&self, herd: &Herd, source: &str) -> Result<CompiledModule, RhaiXError> {
        let member = herd.get();
        let program = parser::parse_in_herd(&member, source)?;
        compiler::compile(&program)
    }

    /// Compiles and evaluates `source`, returning the resulting [`Value`].
    ///
    /// # Errors
    ///
    /// Returns [`RhaiXError`] on lex, parse, compile, or runtime failure.
    pub fn eval(&mut self, source: &str) -> Result<Value, RhaiXError> {
        let module = self.compile(source)?;
        self.vm.run(&module)
    }

    /// Returns a shared reference to the underlying [`Vm`] and its [`AarcHeap`].
    #[must_use]
    pub const fn vm(&self) -> &Vm {
        &self.vm
    }

    /// Returns a mutable reference to the underlying [`Vm`] and its [`AarcHeap`].
    pub const fn vm_mut(&mut self) -> &mut Vm {
        &mut self.vm
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluates_arithmetic_control_flow_and_maps() -> Result<(), RhaiXError> {
        let mut engine = Engine::new();
        let val = engine.eval(
            r#"
            fn add_mul(a, b, c) { a + b * c }
            let sum = 0;
            let i = 0;
            while i < 12 {
                sum = sum + add_mul(i, 2, 3);
                i += 1;
            }
            let cfg = #{ total: sum, label: "Shake" + "WM" };
            cfg.total
            "#,
        )?;
        // sum_{i=0..12} (i + 6) = 66 + 72 = 138
        assert_eq!(engine.vm().heap.as_int(val), Some(138));
        Ok(())
    }

    #[cfg(feature = "jit")]
    #[test]
    fn tier0_and_tier1_jit_produce_identical_results() -> Result<(), RhaiXError> {
        let script = r"
            fn compute(x, y) {
                let a = x + y;
                let b = a * 3;
                b - y
            }
            let acc = 0;
            let i = 0;
            while i < 20 {
                acc = acc + compute(i, 4);
                i += 1;
            }
            acc
        ";

        // Run with Tier-1 JIT triggering at call #2
        let mut jit_engine = Engine::new();
        jit_engine.vm_mut().set_jit_threshold(2);
        let jit_val = jit_engine.eval(script)?;

        // Run strictly on Tier-0 interpreter
        let mut interp_engine = Engine::new();
        interp_engine.vm_mut().set_jit_threshold(u32::MAX);
        let interp_val = interp_engine.eval(script)?;

        assert_eq!(jit_val, interp_val);
        assert_eq!(jit_engine.vm().heap.as_int(jit_val), Some(730));
        Ok(())
    }
}
