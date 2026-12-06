// SPDX-FileCopyrightText: 2026 RhaiX's Contributors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Criterion benchmarks for `rhaix-rs`.
#![allow(missing_docs)]

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use rhaix::Engine;

fn bench_rhaix(c: &mut Criterion) {
    let script = r"
        fn compute(x, y) {
            let a = x + y;
            let b = a * 3;
            b - y
        }
        let acc = 0;
        let i = 0;
        while i < 100 {
            acc = acc + compute(i, 4);
            i += 1;
        }
        acc
    ";
    let mut engine = Engine::new();
    let compiled = engine.compile(script);

    c.bench_function("eval_loop_100_tier1_jit", |b| {
        b.iter(|| {
            if let Ok(ref module) = compiled {
                black_box(engine.vm_mut().run(black_box(module)).ok());
            }
        });
    });
}

criterion_group!(benches, bench_rhaix);
criterion_main!(benches);
