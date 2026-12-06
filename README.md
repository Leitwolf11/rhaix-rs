<!--
SPDX-FileCopyrightText: 2026 RhaiX's Contributors
SPDX-License-Identifier: Apache-2.0 OR MIT
-->

# RhaiX (`rhaix-rs`)

A custom, Rhai-compatible scripting language implementation in Rust featuring:

- **Handwritten Lexer & `bumpalo` Pratt Parser** with byte-span diagnostics.
- **Variable-length 32-bit / 64-bit Register VM** (`[Opcode:6|A:7|B:7|C:7|Ext:1|Mod:4]` extending seamlessly to 10-bit opcode / 14-bit registers).
- **AARC (Biased/Atomic RC) + Bacon-Rajan Cycle Collector (Trial Deletion)** preserving Rhai's Copy-on-Write value semantics while reclaiming `Shared` / closure reference cycles with zero STW pauses.
- **Tier-0 Interpreter → Tier-1 Baseline JIT** (enabled by default via the `jit` Cargo feature; `--no-default-features` builds a pure Tier-0 interpreter with zero executable memory).
- **Platforms:** Linux (`x86_64`, `aarch64`) and macOS (Apple Silicon, Intel).

## License

Dual-licensed under `Apache-2.0 OR MIT`. All commits require DCO (`git commit -s`) and REUSE/SPDX headers.
