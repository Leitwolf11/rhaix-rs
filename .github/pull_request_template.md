<!--
SPDX-FileCopyrightText: 2026 RhaiX's Contributors
SPDX-License-Identifier: Apache-2.0 OR MIT
-->

## Context & Motivation

<!-- Explain why this change is needed and what problem it solves. -->

## Changes

<!-- List concrete changes grouped by module. -->
-

## Architecture & Design Notes

<!-- Note ABI, RC/cycle-collector invariants, bytecode encoding, or JIT edge cases. -->

## Verification

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --all-targets -- -D warnings` (both default `jit` and `--no-default-features`)
- [ ] `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items`
- [ ] `cargo test` (both default `jit` and `--no-default-features`)
- [ ] `reuse lint` / `actionlint` / `zizmor --pedantic .github/workflows`
- [ ] All commits include a DCO `Signed-off-by` trailer (`git commit -s`)
