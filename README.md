<!--
SPDX-FileCopyrightText: 2026 RhaiX's Contributors
SPDX-License-Identifier: Apache-2.0 OR MIT
-->

# RhaiX (`rhaix-rs`)

A custom, Rhai-compatible scripting language implementation in Rust featuring:

- **Handwritten Lexer & `bumpalo` / `bumpalo-herd` Pratt Parser** with byte-span diagnostics.
- **Variable-length 32-bit / 64-bit Register VM** (`[Opcode:6|A:7|B:7|C:7|Ext:1|Mod:4]` extending seamlessly to 10-bit opcode / 14-bit registers).
- **AARC + Synchronous Bacon-Rajan Cycle Collector (Trial Deletion)** preserving Rhai's Copy-on-Write value semantics while reclaiming `Shared` / closure reference cycles deterministically.
- **Host Interop (`Dynamic`, `Scope`, `Engine::register_fn`)** with optional zero-proc-macro `serde` support (`to_dynamic` / `from_dynamic`).
- **Tier-0 Interpreter → Tier-1 Baseline JIT** (enabled by default via `jit`; `--no-default-features` builds a pure Tier-0 interpreter with zero executable memory and no `rustix` dependency).
- **Platforms:** Linux (`x86_64`, `aarch64`) and macOS (Apple Silicon, Intel).

## Cargo Features

| Feature | Default | Description |
|---|---|---|
| `jit` | Yes | Tier-1 Baseline JIT (`x86_64` & `aarch64`, W^X via `rustix`) |
| `serde` | No | Handwritten `Serialize`/`Deserialize` for `Dynamic` + `to_dynamic`/`from_dynamic` |

## Fuzzing

Standalone fuzz harnesses are provided for both `libfuzzer-sys` (`fuzz/`) and `afl` (`fuzz-afl/`):

```sh
# libFuzzer (requires cargo-fuzz + nightly)
cargo +nightly fuzz run fuzz_lexer_parser
cargo +nightly fuzz run fuzz_bytecode_decode
cargo +nightly fuzz run fuzz_vm_eval

# AFL++ (requires cargo-afl)
cd fuzz-afl
cargo afl build --release
cargo afl fuzz -i in -o out target/release/afl_vm_eval
```

## License

Dual-licensed under `Apache-2.0 OR MIT`. All commits require DCO (`git commit -s`) and REUSE/SPDX headers.
