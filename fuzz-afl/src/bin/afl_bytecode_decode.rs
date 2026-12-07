// SPDX-FileCopyrightText: 2026 RhaiX's Contributors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! AFL++ fuzz harness targeting the 32/64-bit register bytecode decoder/encoder.

use rhaix::bytecode::Instruction;

fn main() {
    afl::fuzz!(|data: &[u8]| {
        let words: Vec<u32> = data
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();

        let mut pc = 0usize;
        while pc < words.len() {
            let Ok(inst) = Instruction::decode(&words, &mut pc) else {
                break;
            };
            let mut re_encoded = Vec::with_capacity(2);
            if inst.encode_into(&mut re_encoded).is_ok() {
                let mut pc2 = 0usize;
                if let Ok(roundtrip) = Instruction::decode(&re_encoded, &mut pc2) {
                    assert_eq!(inst, roundtrip);
                }
            }
        }
    });
}
