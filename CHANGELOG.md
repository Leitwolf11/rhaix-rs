<!--
SPDX-FileCopyrightText: 2026 RhaiX's Contributors
SPDX-License-Identifier: Apache-2.0 OR MIT
-->

# Changelog

All notable changes to `RhaiX` (`rhaix-rs`) are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-12-07

### Changed
- Switched crate, formatter, and fuzz harnesses from Rust Edition 2024 to **Rust Edition 2021**.
- Lowered MSRV (`rust-version`) from `1.100` to **`1.83`** for broad `crates.io` compatibility
  and added an MSRV verification job in CI.

## [0.1.0] - 2026-12-07

### Added
- **Handwritten Lexer & Pratt Parser:** `memchr`-accelerated lexer and arena-allocated AST
  supporting both `bumpalo::Bump` and pooled `bumpalo_herd::Member` arenas via `AstArena`.
- **Variable-Length 32/64-bit Register Bytecode:** MSB-to-LSB instruction encoding
  (`6+7+7+7+1+4` base / `4+7+7+7+2+5` extension), `ABx`/`AsBx` immediates, `Chunk::disassemble`,
  and `proptest` roundtrip verification.
- **AARC + Synchronous Bacon-Rajan Cycle Collector:** 64-bit NaN-boxed `Value`, acyclic
  fast-path (`Str`, `BigInt`), Copy-on-Write `Array` & `Map` semantics, and synchronous 3-phase
  Trial Deletion for cyclic `Shared` / closure graphs.
- **Rhai Language Features:** `let`/`const`, `fn`, `if`/`else`, `while`, `for..in` (zero-alloc
  `..`/`..=` ranges and arrays), `switch` with `_` wildcard, backtick `${...}` string
  interpolation, method calls (`.len()`, `.is_empty()`, CoW `.push()`/`.pop()`, `.contains()`,
  `.to_string()`, `.call()`, UFCS fallback), and closures (`|x| ...`, `|| ...`) with `Shared`
  captures.
- **Host Interoperability & Optional `serde`:** `Dynamic`, `FromDynamic`, `Scope`,
  `Engine::register_fn` (0..=4 args), `Engine::set_max_operations` / `set_max_call_levels`,
  and non-default `serde` feature (`to_dynamic`/`from_dynamic`, zero proc-macros).
- **Tier-1 Baseline JIT (`default = ["jit"]`):** Zero-Cranelift/Dynasm native `x86_64` and
  `aarch64` emitters with strict W^X via optional `rustix` (Linux AMD64/AArch64 and macOS
  Apple Silicon/Intel), supporting arithmetic, comparisons, branches, and loops.
- **Testing & Fuzzing:** `proptest`, `insta` inline AST/bytecode snapshots, Criterion
  benchmarks, and standalone `libfuzzer-sys` (`fuzz/`) and `afl` (`fuzz-afl/`) harnesses.
