// SPDX-FileCopyrightText: 2026 RhaiX's Contributors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! `RhaiX` (`rhaix-rs`): A custom Rhai implementation in Rust.
//!
//! Features a handwritten lexer, `bumpalo` / `bumpalo-herd` Pratt parser, variable-length
//! 32/64-bit register bytecode VM, AARC + synchronous Bacon-Rajan cycle collector, Rust host
//! interop (`Dynamic`, `Scope`, `Engine::register_fn`), optional `serde` integration
//! (`feature = "serde"`), and optional Tier-1 Baseline JIT (`default = ["jit"]`).

pub mod ast;
pub mod bytecode;
pub mod compiler;
pub mod dynamic;
pub mod error;
pub mod host;
#[cfg(feature = "jit")]
pub mod jit;
pub mod lexer;
pub mod parser;
pub mod rc;
pub mod scope;
#[cfg(feature = "serde")]
pub mod serde_bridge;
pub mod span;
pub mod value;
pub mod vm;

use bumpalo::Bump;
use bumpalo_herd::Herd;
pub use compiler::{CompileEnv, CompiledModule};
pub use dynamic::{Dynamic, FromDynamic};
pub use error::RhaiXError;
pub use host::{IntoNativeResult, NativeCallback, RegisterNativeFn};
pub use rc::AarcHeap;
pub use scope::{Scope, ScopeEntry};
#[cfg(feature = "serde")]
pub use serde_bridge::{from_dynamic, to_dynamic};
pub use span::Span;
pub use value::{ObjId, Value};
pub use vm::Vm;

use rustc_hash::FxHashMap;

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

    /// Registers a host Rust function or closure callable from Rhai scripts.
    pub fn register_fn<Args, Ret, F>(&mut self, name: impl Into<String>, func: F) -> &mut Self
    where
        F: RegisterNativeFn<Args, Ret>,
    {
        self.vm.register_native(name, func.into_callback());
        self
    }

    /// Compiles `source` into a reusable [`CompiledModule`] with access to registered host functions.
    ///
    /// # Errors
    ///
    /// Returns [`RhaiXError`] on lex, parse, or compile failure.
    pub fn compile(&self, source: &str) -> Result<CompiledModule, RhaiXError> {
        let arena = Bump::new();
        let program = parser::parse(&arena, source)?;
        let env = CompileEnv {
            natives: Some(self.vm.native_indices()),
            globals: None,
        };
        compiler::compile_with_env(&program, &env)
    }

    /// Compiles `source` against a [`Scope`] and registered host functions.
    ///
    /// # Errors
    ///
    /// Returns [`RhaiXError`] on lex, parse, or compile failure.
    pub fn compile_with_scope(
        &self,
        scope: &Scope,
        source: &str,
    ) -> Result<CompiledModule, RhaiXError> {
        let arena = Bump::new();
        let program = parser::parse(&arena, source)?;
        let globals = scope_global_map(scope);
        let env = CompileEnv {
            natives: Some(self.vm.native_indices()),
            globals: Some(&globals),
        };
        compiler::compile_with_env(&program, &env)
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
        let env = CompileEnv {
            natives: Some(self.vm.native_indices()),
            globals: None,
        };
        compiler::compile_with_env(&program, &env)
    }

    /// Compiles and evaluates `source`, returning the raw VM [`Value`].
    ///
    /// # Errors
    ///
    /// Returns [`RhaiXError`] on lex, parse, compile, or runtime failure.
    pub fn eval(&mut self, source: &str) -> Result<Value, RhaiXError> {
        let module = self.compile(source)?;
        self.vm.run(&module)
    }

    /// Compiles and evaluates `source`, returning an owned [`Dynamic`] value.
    ///
    /// # Errors
    ///
    /// Returns [`RhaiXError`] on lex, parse, compile, or runtime failure.
    pub fn eval_dynamic(&mut self, source: &str) -> Result<Dynamic, RhaiXError> {
        let val = self.eval(source)?;
        let out = Dynamic::from_value(&self.vm.heap, val);
        self.vm.heap.dec_value(val);
        Ok(out)
    }

    /// Compiles and evaluates `source`, converting the result into `T`.
    ///
    /// # Errors
    ///
    /// Returns [`RhaiXError`] on lex, parse, compile, runtime, or type conversion failure.
    pub fn eval_as<T: FromDynamic>(&mut self, source: &str) -> Result<T, RhaiXError> {
        let dyn_val = self.eval_dynamic(source)?;
        T::from_dynamic(dyn_val)
    }

    /// Compiles and evaluates `source` with `scope`, updating mutable scope variables on exit.
    ///
    /// # Errors
    ///
    /// Returns [`RhaiXError`] on lex, parse, compile, or runtime failure.
    pub fn eval_with_scope(
        &mut self,
        scope: &mut Scope,
        source: &str,
    ) -> Result<Dynamic, RhaiXError> {
        let module = self.compile_with_scope(scope, source)?;
        let val = self.vm.run_with_scope(&module, scope)?;
        let out = Dynamic::from_value(&self.vm.heap, val);
        self.vm.heap.dec_value(val);
        Ok(out)
    }

    /// Compiles and evaluates `source` with `scope`, converting the result into `T`.
    ///
    /// # Errors
    ///
    /// Returns [`RhaiXError`] on lex, parse, compile, runtime, or type conversion failure.
    pub fn eval_with_scope_as<T: FromDynamic>(
        &mut self,
        scope: &mut Scope,
        source: &str,
    ) -> Result<T, RhaiXError> {
        let dyn_val = self.eval_with_scope(scope, source)?;
        T::from_dynamic(dyn_val)
    }

    /// Evaluates a pre-compiled [`CompiledModule`] against `scope`, returning an owned [`Dynamic`].
    ///
    /// # Errors
    ///
    /// Returns [`RhaiXError`] on runtime failure.
    pub fn eval_module(
        &mut self,
        module: &CompiledModule,
        scope: &mut Scope,
    ) -> Result<Dynamic, RhaiXError> {
        let val = self.vm.run_with_scope(module, scope)?;
        let out = Dynamic::from_value(&self.vm.heap, val);
        self.vm.heap.dec_value(val);
        Ok(out)
    }

    /// Invokes a named Rhai `fn` inside a pre-compiled [`CompiledModule`] with `args`,
    /// converting the return value into `T`.
    ///
    /// # Errors
    ///
    /// Returns [`RhaiXError`] if `name` is not found, execution fails, or conversion fails.
    pub fn call_fn<T: FromDynamic>(
        &mut self,
        module: &CompiledModule,
        scope: &mut Scope,
        name: &str,
        args: &[Dynamic],
    ) -> Result<T, RhaiXError> {
        let val = self.vm.call_fn_with_scope(module, scope, name, args)?;
        let out = Dynamic::from_value(&self.vm.heap, val);
        self.vm.heap.dec_value(val);
        T::from_dynamic(out)
    }

    /// Sets the maximum number of Tier-0 operations per evaluation (`0` = unlimited).
    pub const fn set_max_operations(&mut self, max: u64) -> &mut Self {
        self.vm.set_max_operations(max);
        self
    }

    /// Sets the maximum nested function/closure call depth (`0` = unlimited).
    pub const fn set_max_call_levels(&mut self, max: usize) -> &mut Self {
        self.vm.set_max_call_levels(max);
        self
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

fn scope_global_map(scope: &Scope) -> FxHashMap<String, (u32, bool)> {
    let mut globals = FxHashMap::default();
    for (idx, entry) in scope.entries().iter().enumerate() {
        if let Ok(slot) = u32::try_from(idx) {
            globals.insert(entry.name.clone(), (slot, entry.is_const));
        }
    }
    globals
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

    #[test]
    fn host_register_fn_and_scope_roundtrip() -> Result<(), RhaiXError> {
        let mut engine = Engine::new();
        engine.register_fn("scale", |x: i64, factor: i64| x * factor);
        engine.register_fn("greet", |name: String| format!("Hello, {name}!"));

        let mut scope = Scope::new();
        scope.push("counter", 10_i64);
        scope.push_constant("FACTOR", 3_i64);

        let greeting: String = engine.eval_with_scope_as(
            &mut scope,
            r#"
            counter = scale(counter, FACTOR) + 5;
            greet("RhaiX")
            "#,
        )?;
        assert_eq!(greeting, "Hello, RhaiX!");
        assert_eq!(scope.get_value::<i64>("counter")?, Some(35));

        let err = engine.eval_with_scope(&mut scope, "FACTOR = 99;");
        assert!(err.is_err());
        Ok(())
    }

    #[test]
    fn evaluates_for_switch_const_methods_interpolation_and_closures() -> Result<(), RhaiXError> {
        let mut engine = Engine::new();
        engine.register_fn("double", |x: i64| x * 2);

        let res: String = engine.eval_as(
            r"
            const BASE = 10;
            let total = 0;
            for i in 1..=5 {
                total += switch i {
                    1 => BASE,
                    2 => 20,
                    _ => i.double(),
                };
            }
            // i=1: 10, i=2: 20, i=3: 6, i=4: 8, i=5: 10 => 54

            let items = [1, 2];
            let copy = items;
            copy.push(3);
            let arr_sum = 0;
            for v in copy {
                arr_sum += v;
            }
            // items.len() == 2 (CoW preserved), arr_sum == 6

            let acc = 0;
            let bump = |n| {
                acc += n;
                acc
            };
            let c1 = bump.call(4);
            let c2 = bump.call(6);

            `total=${total},orig=${items.len()},sum=${arr_sum},c=${c1}/${c2}`
            ",
        )?;
        assert_eq!(res, "total=54,orig=2,sum=6,c=4/10");

        let const_err = engine.eval("const K = 1; K = 2;");
        assert!(const_err.is_err());
        Ok(())
    }

    #[test]
    fn enforces_max_operations_and_call_depth_limits() {
        let mut engine = Engine::new();
        engine.set_max_operations(500);
        let loop_err = engine.eval("let i = 0; while true { i += 1; }");
        assert!(loop_err.is_err());

        let mut rec_engine = Engine::new();
        rec_engine.set_max_call_levels(16);
        let rec_err = rec_engine.eval("fn recurse(n) { recurse(n + 1) } recurse(0)");
        assert!(rec_err.is_err());
    }

    #[test]
    fn evaluates_loop_break_continue_set_index_cow_and_call_fn() -> Result<(), RhaiXError> {
        let mut engine = Engine::new();
        let module = engine.compile(
            r"
            fn layout_score(n, bonus) {
                let sum = 0;
                let i = 0;
                loop {
                    i += 1;
                    if i == 3 { continue; }
                    if i > n { break; }
                    sum += i;
                }
                sum + bonus
            }

            let arr = [10, 20, 30];
            let arr_copy = arr;
            arr_copy[1] = 99;

            let cfg = #{ gaps: 8, title: `old` };
            let cfg_copy = cfg;
            cfg_copy.gaps = 16;
            cfg_copy[`title`] = `new`;

            let odd_sum = 0;
            for k in 1..=6 {
                if k % 2 == 0 { continue; }
                odd_sum += k;
            }

            `${arr[1]}/${arr_copy[1]}/${cfg.gaps}/${cfg_copy.gaps}/${cfg_copy.title}/${odd_sum}`
            ",
        )?;

        let mut scope = Scope::new();
        let summary = engine.eval_module(&module, &mut scope)?;
        assert_eq!(summary.as_str(), Some("20/99/8/16/new/9"));

        // Invoke `layout_score(5, 100)` directly from Rust: (1 + 2 + 4 + 5) + 100 = 112
        let result: i64 = engine.call_fn(
            &module,
            &mut scope,
            "layout_score",
            &[Dynamic::Int(5), Dynamic::Int(100)],
        )?;
        assert_eq!(result, 112);

        // `break` outside a loop must fail at compile time.
        assert!(engine.compile("break;").is_err());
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

    #[cfg(feature = "jit")]
    #[test]
    fn tier1_jit_executes_loops_branches_and_comparisons_identically() -> Result<(), RhaiXError> {
        let script = r"
            fn sum_tri(n) {
                let s = 0;
                let i = 1;
                while i <= n {
                    if i < 5 {
                        s = s + i * 2;
                    } else {
                        s = s + i;
                    }
                    i += 1;
                }
                s
            }
            let total = 0;
            let k = 0;
            while k < 6 {
                total = total + sum_tri(10);
                k += 1;
            }
            total
        ";

        // Verify `sum_tri` is actually accepted by the Tier-1 baseline JIT emitter.
        let module = Engine::new().compile(script)?;
        assert!(jit::compile_baseline(&module.functions[0]).is_some());

        let mut jit_engine = Engine::new();
        jit_engine.vm_mut().set_jit_threshold(2);
        let jit_val = jit_engine.eval(script)?;

        let mut interp_engine = Engine::new();
        interp_engine.vm_mut().set_jit_threshold(u32::MAX);
        let interp_val = interp_engine.eval(script)?;

        // sum_tri(10) = (1+2+3+4)*2 + (5+6+7+8+9+10) = 20 + 45 = 65; 6 * 65 = 390
        assert_eq!(jit_val, interp_val);
        assert_eq!(jit_engine.vm().heap.as_int(jit_val), Some(390));
        Ok(())
    }
}
