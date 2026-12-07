// SPDX-FileCopyrightText: 2026 RhaiX's Contributors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Variable-length 32-bit / 64-bit register VM instruction encoding (MSB → LSB).
//!
//! # Bit Layout (MSB to LSB)
//!
//! ## Base Word (`u32`, `Flag = 0` → 4 bytes)
//! ```text
//! | 31..26 (6b) | 25..19 (7b) | 18..12 (7b) | 11..5 (7b) | 4 (1b) | 3..0 (4b) |
//! |   Opcode    |  Register A |  Register B | Register C |  Flag  | Modifier  |
//! ```
//!
//! ## Extension Word (`u32`, present when `Flag = 1` → 8 bytes total)
//! ```text
//! | 31..28 (4b) | 27..21 (7b) | 20..14 (7b) | 13..7 (7b) | 6..5 (2b) | 4..0 (5b) |
//! | Opcode Ext  |  Reg A Ext  |  Reg B Ext  | Reg C Ext  |  Mod Ext  | Auxiliary |
//! ```
//!
//! ## Combined Fields (64-bit)
//! - `opcode`: 10 bits (`0..=1023`)
//! - `a`, `b`, `c`: 14 bits each (`0..=16383`)
//! - `flag`: 1 bit (`0` = 32-bit, `1` = 64-bit)
//! - `modifier`: 6 bits (`0..=63`)
//! - `aux`: 5 bits (`0..=31`)

use bitflags::bitflags;

use crate::error::RhaiXError;

/// Maximum 10-bit opcode value (`2^10 - 1`).
pub const MAX_OPCODE: u16 = 0x03FF;
/// Maximum 14-bit register index (`2^14 - 1`).
pub const MAX_REGISTER: u16 = 0x3FFF;
/// Maximum 6-bit modifier value (`2^6 - 1`).
pub const MAX_MODIFIER: u8 = 0x3F;
/// Maximum 5-bit auxiliary value (`2^5 - 1`).
pub const MAX_AUX: u8 = 0x1F;

/// Bit mask for the `Flag (Ext.)` bit (bit 4 of the base word).
pub const EXT_FLAG_MASK: u32 = 1 << 4;

bitflags! {
    /// Instruction modifier flags stored in the 4-bit base / 6-bit combined modifier field.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct ModFlags: u8 {
        /// No modifier bits set.
        const NONE = 0b00_0000;
        /// Signed immediate / arithmetic variant.
        const SIGNED = 0b00_0001;
        /// Copy-on-Write mutation hint.
        const COW = 0b00_0010;
        /// Fast-path integer specialization hint.
        const INT_HINT = 0b00_0100;
        /// Fast-path float specialization hint.
        const FLOAT_HINT = 0b00_1000;
    }
}

/// Core 6-bit fast-path opcodes (`0..=63`). Extended opcodes occupy `64..=1023`.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Opcode {
    /// No operation.
    Nop = 0,
    /// `R[A] = Constants[Bx]`
    LoadConst = 1,
    /// `R[A] = sBx` (small signed integer immediate)
    LoadInt = 2,
    /// `R[A] = true / false / unit` (selected by `B`: 0=unit, 1=false, 2=true)
    LoadPrim = 3,
    /// `R[A] = R[B]`
    Move = 4,
    /// `R[A] = R[B] + R[C]`
    Add = 5,
    /// `R[A] = R[B] - R[C]`
    Sub = 6,
    /// `R[A] = R[B] * R[C]`
    Mul = 7,
    /// `R[A] = R[B] / R[C]`
    Div = 8,
    /// `R[A] = R[B] % R[C]`
    Rem = 9,
    /// `R[A] = -R[B]`
    Neg = 10,
    /// `R[A] = !R[B]`
    Not = 11,
    /// `R[A] = R[B] == R[C]`
    Eq = 12,
    /// `R[A] = R[B] != R[C]`
    Ne = 13,
    /// `R[A] = R[B] < R[C]`
    Lt = 14,
    /// `R[A] = R[B] <= R[C]`
    Le = 15,
    /// `R[A] = R[B] > R[C]`
    Gt = 16,
    /// `R[A] = R[B] >= R[C]`
    Ge = 17,
    /// Unconditional relative jump by `sBx` words (`pc = pc + sBx`).
    Jmp = 18,
    /// Jump by `sBx` words if `R[A]` is falsy.
    JmpIfFalse = 19,
    /// Jump by `sBx` words if `R[A]` is truthy.
    JmpIfTrue = 20,
    /// Call function `B` with `C` arguments starting at `R[A + 1]`, storing result in `R[A]`.
    Call = 21,
    /// Return `R[A]` from the current function.
    Ret = 22,
    /// Create new `Array` in `R[A]` from `C` elements starting at `R[B]`.
    NewArray = 23,
    /// Create new `Map` in `R[A]` from `C` key/value pairs starting at `R[B]`.
    NewMap = 24,
    /// `R[A] = R[B][R[C]]`
    GetIndex = 25,
    /// `R[A][R[B]] = R[C]` (`CoW` on `R[A]`)
    SetIndex = 26,
    /// `R[A] = Global[Bx]`
    LoadGlobal = 27,
    /// `Global[Bx] = R[A]`
    StoreGlobal = 28,
    /// `R[A] = Shared(R[B])` (wraps value in AARC `Shared` cell for closure capture)
    MakeShared = 29,
    /// `R[A] = *Shared(R[B])`
    LoadShared = 30,
    /// `*Shared(R[A]) = R[B]`
    StoreShared = 31,
    /// Call registered host function `B` with `C` arguments starting at `R[A + 1]`, storing result in `R[A]`.
    CallNative = 32,
    /// `R[A] = len(R[B])` for `Array`, `Map`, or `Str`.
    Len = 33,
    /// Invoke method named `Const[B]` on receiver `R[A + 1]` with `C` arguments at `R[A + 2..]`,
    /// storing result in `R[A]`.
    CallMethod = 34,
    /// Create closure in `R[A]` referencing function `B` with `C` captured values at `R[A + 1..]`.
    MakeClosure = 35,
}

impl Opcode {
    /// Converts a raw 10-bit opcode integer into an [`Opcode`], if defined.
    #[must_use]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            0 => Some(Self::Nop),
            1 => Some(Self::LoadConst),
            2 => Some(Self::LoadInt),
            3 => Some(Self::LoadPrim),
            4 => Some(Self::Move),
            5 => Some(Self::Add),
            6 => Some(Self::Sub),
            7 => Some(Self::Mul),
            8 => Some(Self::Div),
            9 => Some(Self::Rem),
            10 => Some(Self::Neg),
            11 => Some(Self::Not),
            12 => Some(Self::Eq),
            13 => Some(Self::Ne),
            14 => Some(Self::Lt),
            15 => Some(Self::Le),
            16 => Some(Self::Gt),
            17 => Some(Self::Ge),
            18 => Some(Self::Jmp),
            19 => Some(Self::JmpIfFalse),
            20 => Some(Self::JmpIfTrue),
            21 => Some(Self::Call),
            22 => Some(Self::Ret),
            23 => Some(Self::NewArray),
            24 => Some(Self::NewMap),
            25 => Some(Self::GetIndex),
            26 => Some(Self::SetIndex),
            27 => Some(Self::LoadGlobal),
            28 => Some(Self::StoreGlobal),
            29 => Some(Self::MakeShared),
            30 => Some(Self::LoadShared),
            31 => Some(Self::StoreShared),
            32 => Some(Self::CallNative),
            33 => Some(Self::Len),
            34 => Some(Self::CallMethod),
            35 => Some(Self::MakeClosure),
            _ => None,
        }
    }
}

/// Decoded variable-length `RhaiX` register instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Instruction {
    /// 10-bit opcode (`0..=1023`).
    pub opcode: u16,
    /// 14-bit destination / operand register `A` (`0..=16383`).
    pub a: u16,
    /// 14-bit operand register `B` (`0..=16383`).
    pub b: u16,
    /// 14-bit operand register `C` (`0..=16383`).
    pub c: u16,
    /// 6-bit modifier field (`0..=63`).
    pub modifier: u8,
    /// 5-bit auxiliary field (`0..=31`; always 0 for 32-bit instructions).
    pub aux: u8,
}

impl Instruction {
    /// Constructs a standard `ABC` register instruction with zero modifier and auxiliary bits.
    #[must_use]
    pub const fn abc(opcode: Opcode, a: u16, b: u16, c: u16) -> Self {
        Self {
            opcode: opcode as u16,
            a,
            b,
            c,
            modifier: 0,
            aux: 0,
        }
    }

    /// Constructs an `ABx` instruction packing an unsigned 14-bit (base) or 28-bit (extended)
    /// immediate `bx` across `b` and `c`.
    #[must_use]
    pub const fn abx(opcode: Opcode, a: u16, bx: u32) -> Self {
        if bx <= 0x3FFF {
            // Fits in 14-bit base (7 bits in B, 7 bits in C) -> stays 32-bit!
            let b = ((bx >> 7) & 0x7F) as u16;
            let c = (bx & 0x7F) as u16;
            Self {
                opcode: opcode as u16,
                a,
                b,
                c,
                modifier: 0,
                aux: 0,
            }
        } else {
            // 28-bit extended: 14 bits in B, 14 bits in C; aux bit 0 marks 28-bit ABx.
            let b = ((bx >> 14) & 0x3FFF) as u16;
            let c = (bx & 0x3FFF) as u16;
            Self {
                opcode: opcode as u16,
                a,
                b,
                c,
                modifier: 0,
                aux: 1,
            }
        }
    }

    /// Constructs an `AsBx` instruction packing a signed 14-bit (`-8192..=8191`, base 32-bit)
    /// or signed 28-bit (`-134217728..=134217727`, extended 64-bit) offset across `b` and `c`.
    #[must_use]
    pub const fn asbx(opcode: Opcode, a: u16, sbx: i32) -> Self {
        if sbx >= -8192 && sbx <= 8191 {
            #[expect(clippy::cast_sign_loss)]
            let biased = (sbx + 8192) as u32;
            Self::abx(opcode, a, biased)
        } else {
            #[expect(clippy::cast_sign_loss)]
            let biased = (sbx + 134_217_728) as u32;
            let b = ((biased >> 14) & 0x3FFF) as u16;
            let c = (biased & 0x3FFF) as u16;
            Self {
                opcode: opcode as u16,
                a,
                b,
                c,
                modifier: 0,
                aux: 1,
            }
        }
    }

    /// Extracts the unsigned `Bx` payload (14-bit when `aux == 0`, 28-bit when `aux == 1`).
    #[must_use]
    pub const fn bx(self) -> u32 {
        if self.aux == 0 {
            ((self.b as u32) << 7) | (self.c as u32)
        } else {
            ((self.b as u32) << 14) | (self.c as u32)
        }
    }

    /// Extracts the signed `sBx` payload.
    #[must_use]
    pub const fn sbx(self) -> i32 {
        #[expect(clippy::cast_possible_wrap)]
        let raw = self.bx() as i32;
        if self.aux == 0 {
            raw - 8192
        } else {
            raw - 134_217_728
        }
    }

    /// Returns `true` if this instruction requires the 64-bit extended encoding (`Flag = 1`).
    #[must_use]
    pub const fn needs_extension(self) -> bool {
        self.opcode > 0x3F
            || self.a > 0x7F
            || self.b > 0x7F
            || self.c > 0x7F
            || self.modifier > 0x0F
            || self.aux != 0
    }

    /// Encodes this instruction into 1 word (`Flag = 0`, 32-bit) or 2 words (`Flag = 1`, 64-bit)
    /// and appends them to `out`.
    ///
    /// # Errors
    ///
    /// Returns [`RhaiXError::Bytecode`] if any field exceeds its maximum bit width.
    pub fn encode_into(self, out: &mut Vec<u32>) -> Result<(), RhaiXError> {
        if self.opcode > MAX_OPCODE
            || self.a > MAX_REGISTER
            || self.b > MAX_REGISTER
            || self.c > MAX_REGISTER
            || self.modifier > MAX_MODIFIER
            || self.aux > MAX_AUX
        {
            return Err(RhaiXError::Bytecode {
                message: format!("instruction operand out of range: {self:?}"),
            });
        }

        let extended = self.needs_extension();
        let base_word: u32 = ((u32::from(self.opcode & 0x3F)) << 26)
            | ((u32::from(self.a & 0x7F)) << 19)
            | ((u32::from(self.b & 0x7F)) << 12)
            | ((u32::from(self.c & 0x7F)) << 5)
            | (u32::from(extended) << 4)
            | u32::from(self.modifier & 0x0F);

        out.push(base_word);

        if extended {
            let ext_word: u32 = ((u32::from((self.opcode >> 6) & 0x0F)) << 28)
                | ((u32::from((self.a >> 7) & 0x7F)) << 21)
                | ((u32::from((self.b >> 7) & 0x7F)) << 14)
                | ((u32::from((self.c >> 7) & 0x7F)) << 7)
                | ((u32::from((self.modifier >> 4) & 0x03)) << 5)
                | u32::from(self.aux & 0x1F);
            out.push(ext_word);
        }

        Ok(())
    }

    /// Decodes one instruction starting at `code[*pc]`, advancing `*pc` by 1 (32-bit) or 2 (64-bit).
    ///
    /// # Errors
    ///
    /// Returns [`RhaiXError::Bytecode`] if `*pc` is out of bounds or a 64-bit instruction is
    /// truncated before its extension word.
    #[inline]
    pub fn decode(code: &[u32], pc: &mut usize) -> Result<Self, RhaiXError> {
        let Some(&base) = code.get(*pc) else {
            return Err(RhaiXError::Bytecode {
                message: format!("PC out of bounds: {}", *pc),
            });
        };
        *pc += 1;

        if base & EXT_FLAG_MASK == 0 {
            return Ok(Self {
                opcode: ((base >> 26) & 0x3F) as u16,
                a: ((base >> 19) & 0x7F) as u16,
                b: ((base >> 12) & 0x7F) as u16,
                c: ((base >> 5) & 0x7F) as u16,
                modifier: (base & 0x0F) as u8,
                aux: 0,
            });
        }

        Self::decode_extended(base, code, pc)
    }

    #[cold]
    fn decode_extended(base: u32, code: &[u32], pc: &mut usize) -> Result<Self, RhaiXError> {
        let Some(&ext) = code.get(*pc) else {
            return Err(RhaiXError::Bytecode {
                message: format!("truncated 64-bit instruction at word {}", *pc),
            });
        };
        *pc += 1;

        #[expect(clippy::cast_possible_truncation)]
        let opcode = ((((ext >> 28) & 0x0F) << 6) | ((base >> 26) & 0x3F)) as u16;
        #[expect(clippy::cast_possible_truncation)]
        let a = ((((ext >> 21) & 0x7F) << 7) | ((base >> 19) & 0x7F)) as u16;
        #[expect(clippy::cast_possible_truncation)]
        let b = ((((ext >> 14) & 0x7F) << 7) | ((base >> 12) & 0x7F)) as u16;
        #[expect(clippy::cast_possible_truncation)]
        let c = ((((ext >> 7) & 0x7F) << 7) | ((base >> 5) & 0x7F)) as u16;
        #[expect(clippy::cast_possible_truncation)]
        let modifier = ((((ext >> 5) & 0x03) << 4) | (base & 0x0F)) as u8;
        let aux = (ext & 0x1F) as u8;

        Ok(Self {
            opcode,
            a,
            b,
            c,
            modifier,
            aux,
        })
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    proptest! {
        #[test]
        fn roundtrip_all_valid_32_and_64_bit_instructions(
            opcode in 0u16..=MAX_OPCODE,
            a in 0u16..=MAX_REGISTER,
            b in 0u16..=MAX_REGISTER,
            c in 0u16..=MAX_REGISTER,
            modifier in 0u8..=MAX_MODIFIER,
            aux in 0u8..=MAX_AUX,
        ) {
            let inst = Instruction { opcode, a, b, c, modifier, aux };
            let mut words = Vec::new();
            let res = inst.encode_into(&mut words);
            prop_assert!(res.is_ok());

            let expected_len = if inst.needs_extension() { 2 } else { 1 };
            prop_assert_eq!(words.len(), expected_len);

            let mut pc = 0;
            let decoded = Instruction::decode(&words, &mut pc);
            prop_assert_eq!(decoded, Ok(inst));
            prop_assert_eq!(pc, expected_len);
        }

        #[test]
        fn roundtrip_signed_offsets_14_and_28_bit(
            sbx in -100_000i32..=100_000i32,
            a in 0u16..=127u16,
        ) {
            let inst = Instruction::asbx(Opcode::Jmp, a, sbx);
            let mut words = Vec::new();
            prop_assert!(inst.encode_into(&mut words).is_ok());
            let mut pc = 0;
            let decoded = Instruction::decode(&words, &mut pc);
            prop_assert!(decoded.is_ok());
            if let Ok(d) = decoded {
                prop_assert_eq!(d.sbx(), sbx);
                prop_assert_eq!(d.a, a);
            }
        }
    }
}
