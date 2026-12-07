// SPDX-FileCopyrightText: 2026 RhaiX's Contributors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! 64-bit NaN-boxed runtime [`Value`] representation.
//!
//! Fits in a single machine word (`u64`) so both the Tier-0 interpreter and Tier-1 baseline JIT
//! can load/store any register slot with one 8-byte memory access (`[regs + reg * 8]`).

/// Handle identifying an object managed by [`crate::rc::AarcHeap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ObjId(pub u32);

/// Quiet-NaN prefix with bit 51 set.
const QNAN: u64 = 0x7FF8_0000_0000_0000;
/// Top-16-bit tag mask.
const TAG_MASK: u64 = 0xFFFF_0000_0000_0000;
/// 48-bit payload mask.
const PAYLOAD_MASK: u64 = 0x0000_FFFF_FFFF_FFFF;

const TAG_PRIM: u64 = 0x7FF8_0000_0000_0000;
const TAG_INT: u64 = 0x7FF9_0000_0000_0000;
const TAG_HEAP: u64 = 0x7FFA_0000_0000_0000;

const PRIM_UNIT: u64 = TAG_PRIM | 1;
const PRIM_FALSE: u64 = TAG_PRIM | 2;
const PRIM_TRUE: u64 = TAG_PRIM | 3;

/// Minimum inline 48-bit signed integer (`-2^47`).
pub const INLINE_INT_MIN: i64 = -(1i64 << 47);
/// Maximum inline 48-bit signed integer (`2^47 - 1`).
pub const INLINE_INT_MAX: i64 = (1i64 << 47) - 1;

/// 64-bit NaN-boxed `RhaiX` runtime value.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Value(u64);

impl Value {
    /// The Rhai unit value `()`.
    pub const UNIT: Self = Self(PRIM_UNIT);
    /// Boolean `false`.
    pub const FALSE: Self = Self(PRIM_FALSE);
    /// Boolean `true`.
    pub const TRUE: Self = Self(PRIM_TRUE);

    /// Wraps a raw NaN-boxed 64-bit word (used across the Tier-1 JIT C ABI).
    #[must_use]
    pub const fn from_bits(bits: u64) -> Self {
        Self(bits)
    }

    /// Returns the raw 64-bit NaN-boxed representation.
    #[must_use]
    pub const fn to_bits(self) -> u64 {
        self.0
    }

    /// Creates a boolean [`Value`].
    #[must_use]
    pub const fn from_bool(b: bool) -> Self {
        if b {
            Self::TRUE
        } else {
            Self::FALSE
        }
    }

    /// Encodes a 48-bit inline signed integer, returning `None` if it requires a heap `BigInt`.
    #[must_use]
    pub const fn from_inline_int(n: i64) -> Option<Self> {
        if n < INLINE_INT_MIN || n > INLINE_INT_MAX {
            return None;
        }
        #[expect(clippy::cast_sign_loss)]
        let payload = (n as u64) & PAYLOAD_MASK;
        Some(Self(TAG_INT | payload))
    }

    /// Encodes an IEEE-754 `f64` (canonicalizing NaN so it never collides with tag bits).
    #[must_use]
    pub const fn from_float(f: f64) -> Self {
        if f.is_nan() {
            Self(QNAN)
        } else {
            Self(f.to_bits())
        }
    }

    /// Encodes an AARC heap object handle.
    #[must_use]
    pub const fn from_obj(id: ObjId) -> Self {
        Self(TAG_HEAP | (id.0 as u64))
    }

    /// Returns `true` if this value is `()`.
    #[must_use]
    pub const fn is_unit(self) -> bool {
        self.0 == PRIM_UNIT
    }

    /// Returns `Some(bool)` if this value is a boolean.
    #[must_use]
    pub const fn as_bool(self) -> Option<bool> {
        match self.0 {
            PRIM_FALSE => Some(false),
            PRIM_TRUE => Some(true),
            _ => None,
        }
    }

    /// Returns `Some(i64)` if this value is an inline 48-bit signed integer.
    #[must_use]
    pub const fn as_inline_int(self) -> Option<i64> {
        if (self.0 & TAG_MASK) != TAG_INT {
            return None;
        }
        // Sign-extend from 48 bits to 64 bits.
        #[expect(clippy::cast_possible_wrap)]
        let shifted = (self.0 << 16) as i64;
        Some(shifted >> 16)
    }

    /// Returns `Some(f64)` if this value is a floating-point number.
    #[must_use]
    pub const fn as_float(self) -> Option<f64> {
        let tag = self.0 & TAG_MASK;
        if tag == TAG_INT
            || tag == TAG_HEAP
            || self.0 == PRIM_UNIT
            || self.0 == PRIM_FALSE
            || self.0 == PRIM_TRUE
        {
            return None;
        }
        Some(f64::from_bits(self.0))
    }

    /// Returns `Some(ObjId)` if this value references an AARC heap object.
    #[must_use]
    pub const fn as_obj(self) -> Option<ObjId> {
        if (self.0 & TAG_MASK) != TAG_HEAP {
            return None;
        }
        #[expect(clippy::cast_possible_truncation)]
        Some(ObjId(self.0 as u32))
    }

    /// Evaluates Rhai truthiness (`false` and `()` are falsy; booleans reflect their value).
    #[must_use]
    pub const fn is_truthy(self) -> bool {
        self.0 != PRIM_FALSE && self.0 != PRIM_UNIT
    }
}

impl std::fmt::Debug for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_unit() {
            write!(f, "()")
        } else if let Some(b) = self.as_bool() {
            write!(f, "{b}")
        } else if let Some(i) = self.as_inline_int() {
            write!(f, "{i}")
        } else if let Some(id) = self.as_obj() {
            write!(f, "Obj({})", id.0)
        } else if let Some(fl) = self.as_float() {
            write!(f, "{fl}")
        } else {
            write!(f, "Value({:#x})", self.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    proptest! {
        #[test]
        fn inline_int_roundtrip(n in INLINE_INT_MIN..=INLINE_INT_MAX) {
            let v = Value::from_inline_int(n);
            prop_assert!(v.is_some());
            if let Some(val) = v {
                prop_assert_eq!(val.as_inline_int(), Some(n));
                prop_assert_eq!(val.as_obj(), None);
                prop_assert_eq!(val.as_bool(), None);
            }
        }

        #[test]
        fn obj_id_roundtrip(raw in 0u32..=u32::MAX) {
            let v = Value::from_obj(ObjId(raw));
            prop_assert_eq!(v.as_obj(), Some(ObjId(raw)));
            prop_assert_eq!(v.as_inline_int(), None);
        }
    }
}
