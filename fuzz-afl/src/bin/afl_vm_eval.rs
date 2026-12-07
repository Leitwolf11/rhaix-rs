// SPDX-FileCopyrightText: 2026 RhaiX's Contributors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! AFL++ fuzz harness targeting full `RhaiX` compilation, bounded Tier-0 VM evaluation,
//! and synchronous Bacon-Rajan cycle collection.

use rhaix::Engine;

fn main() {
    afl::fuzz!(|data: &[u8]| {
        let Ok(source) = std::str::from_utf8(data) else {
            return;
        };
        let mut engine = Engine::new();
        engine.set_max_operations(10_000).set_max_call_levels(32);
        let _ = engine.eval_dynamic(source);
        let _ = engine.vm_mut().heap.collect_cycles();
    });
}
