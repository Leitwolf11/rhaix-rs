// SPDX-FileCopyrightText: 2026 RhaiX's Contributors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! AFL++ fuzz harness targeting the `RhaiX` lexer and Pratt parser.

use bumpalo::Bump;

fn main() {
    afl::fuzz!(|data: &[u8]| {
        let Ok(source) = std::str::from_utf8(data) else {
            return;
        };
        let _ = rhaix::lexer::Lexer::new(source).tokenize();
        let arena = Bump::new();
        let _ = rhaix::parser::parse(&arena, source);
    });
}
