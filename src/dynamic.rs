// SPDX-FileCopyrightText: 2026 RhaiX's Contributors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Host-facing [`Dynamic`] value representation and Rust interop conversion traits.
//!
//! [`Dynamic`] decouples host Rust code (including [`crate::Scope`], native functions, and
//! optional `serde` serialization) from the VM's internal NaN-boxed [`Value`] and [`AarcHeap`].

use rustc_hash::FxHashMap;

use crate::error::RhaiXError;
use crate::rc::{AarcHeap, HeapPayload};
use crate::value::Value;

/// Maximum nesting depth when materializing heap graphs into [`Dynamic`] to guard against cycles.
const MAX_MATERIALIZE_DEPTH: usize = 64;

/// Owned dynamic Rhai value exposed across the Rust host boundary.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum Dynamic {
    /// Unit value `()`.
    #[default]
    Unit,
    /// Boolean value (`true` / `false`).
    Bool(bool),
    /// 64-bit signed integer.
    Int(i64),
    /// 64-bit floating-point number.
    Float(f64),
    /// UTF-8 string.
    Str(String),
    /// Dynamic array.
    Array(Vec<Self>),
    /// Dynamic object map.
    Map(FxHashMap<String, Self>),
}

impl Dynamic {
    /// Returns the human-readable Rhai type name for this value.
    #[must_use]
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::Unit => "()",
            Self::Bool(_) => "bool",
            Self::Int(_) => "i64",
            Self::Float(_) => "f64",
            Self::Str(_) => "string",
            Self::Array(_) => "array",
            Self::Map(_) => "map",
        }
    }

    /// Returns `true` if this value is [`Dynamic::Unit`].
    #[must_use]
    pub const fn is_unit(&self) -> bool {
        matches!(self, Self::Unit)
    }

    /// Returns the inner `bool` if this value is [`Dynamic::Bool`].
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Returns the inner `i64` if this value is [`Dynamic::Int`].
    #[must_use]
    pub const fn as_int(&self) -> Option<i64> {
        match self {
            Self::Int(n) => Some(*n),
            _ => None,
        }
    }

    /// Returns the inner `f64` if this value is [`Dynamic::Float`].
    #[must_use]
    pub const fn as_float(&self) -> Option<f64> {
        match self {
            Self::Float(f) => Some(*f),
            _ => None,
        }
    }

    /// Returns the inner `&str` if this value is [`Dynamic::Str`].
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns the inner slice if this value is [`Dynamic::Array`].
    #[must_use]
    pub fn as_array(&self) -> Option<&[Self]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    /// Returns the inner map if this value is [`Dynamic::Map`].
    #[must_use]
    pub const fn as_map(&self) -> Option<&FxHashMap<String, Self>> {
        match self {
            Self::Map(map) => Some(map),
            _ => None,
        }
    }

    /// Materializes a VM [`Value`] into an owned [`Dynamic`] using `heap`.
    #[must_use]
    pub fn from_value(heap: &AarcHeap, val: Value) -> Self {
        Self::from_value_depth(heap, val, 0)
    }

    fn from_value_depth(heap: &AarcHeap, val: Value, depth: usize) -> Self {
        if depth >= MAX_MATERIALIZE_DEPTH {
            return Self::Unit;
        }
        if val.is_unit() {
            return Self::Unit;
        }
        if let Some(b) = val.as_bool() {
            return Self::Bool(b);
        }
        if let Some(i) = heap.as_int(val) {
            return Self::Int(i);
        }
        if let Some(f) = val.as_float() {
            return Self::Float(f);
        }
        if let Some(id) = val.as_obj() {
            if let Some(payload) = heap.get(id) {
                return match payload {
                    HeapPayload::Str(s) => Self::Str(s.clone()),
                    HeapPayload::BigInt(n) => Self::Int(*n),
                    HeapPayload::Array(items) => Self::Array(
                        items
                            .iter()
                            .map(|&v| Self::from_value_depth(heap, v, depth + 1))
                            .collect(),
                    ),
                    HeapPayload::Map(map) => {
                        let mut out = FxHashMap::default();
                        for (k, &v) in map {
                            out.insert(k.clone(), Self::from_value_depth(heap, v, depth + 1));
                        }
                        Self::Map(out)
                    }
                    HeapPayload::Shared(inner) => Self::from_value_depth(heap, *inner, depth + 1),
                    HeapPayload::Closure { .. } => Self::Unit,
                };
            }
        }
        Self::Unit
    }

    /// Allocates this [`Dynamic`] into `heap`, returning a VM [`Value`] with `rc = 1` if heap-backed.
    #[must_use]
    pub fn into_value(self, heap: &mut AarcHeap) -> Value {
        match self {
            Self::Unit => Value::UNIT,
            Self::Bool(b) => Value::from_bool(b),
            Self::Int(n) => heap.value_from_int(n),
            Self::Float(f) => Value::from_float(f),
            Self::Str(s) => Value::from_obj(heap.alloc(HeapPayload::Str(s))),
            Self::Array(items) => {
                let vals = items.into_iter().map(|d| d.into_value(heap)).collect();
                Value::from_obj(heap.alloc(HeapPayload::Array(vals)))
            }
            Self::Map(map) => {
                let mut out = FxHashMap::default();
                for (k, v) in map {
                    out.insert(k, v.into_value(heap));
                }
                Value::from_obj(heap.alloc(HeapPayload::Map(out)))
            }
        }
    }
}

impl From<()> for Dynamic {
    fn from((): ()) -> Self {
        Self::Unit
    }
}

impl From<bool> for Dynamic {
    fn from(b: bool) -> Self {
        Self::Bool(b)
    }
}

impl From<i64> for Dynamic {
    fn from(n: i64) -> Self {
        Self::Int(n)
    }
}

impl From<i32> for Dynamic {
    fn from(n: i32) -> Self {
        Self::Int(i64::from(n))
    }
}

impl From<f64> for Dynamic {
    fn from(f: f64) -> Self {
        Self::Float(f)
    }
}

impl From<String> for Dynamic {
    fn from(s: String) -> Self {
        Self::Str(s)
    }
}

impl From<&str> for Dynamic {
    fn from(s: &str) -> Self {
        Self::Str(s.to_owned())
    }
}

impl From<Vec<Self>> for Dynamic {
    fn from(items: Vec<Self>) -> Self {
        Self::Array(items)
    }
}

impl From<FxHashMap<String, Self>> for Dynamic {
    fn from(map: FxHashMap<String, Self>) -> Self {
        Self::Map(map)
    }
}

/// Fallible conversion from a [`Dynamic`] value into a concrete Rust type.
pub trait FromDynamic: Sized {
    /// Converts `value` into `Self`.
    ///
    /// # Errors
    ///
    /// Returns [`RhaiXError::Conversion`] if `value` does not match the expected type.
    fn from_dynamic(value: Dynamic) -> Result<Self, RhaiXError>;
}

impl FromDynamic for Dynamic {
    fn from_dynamic(value: Dynamic) -> Result<Self, RhaiXError> {
        Ok(value)
    }
}

impl FromDynamic for () {
    fn from_dynamic(value: Dynamic) -> Result<Self, RhaiXError> {
        if value.is_unit() {
            Ok(())
        } else {
            Err(RhaiXError::Conversion {
                message: format!("expected `()`, found `{}`", value.type_name()),
            })
        }
    }
}

impl FromDynamic for bool {
    fn from_dynamic(value: Dynamic) -> Result<Self, RhaiXError> {
        value.as_bool().ok_or_else(|| RhaiXError::Conversion {
            message: format!("expected `bool`, found `{}`", value.type_name()),
        })
    }
}

impl FromDynamic for i64 {
    fn from_dynamic(value: Dynamic) -> Result<Self, RhaiXError> {
        value.as_int().ok_or_else(|| RhaiXError::Conversion {
            message: format!("expected `i64`, found `{}`", value.type_name()),
        })
    }
}

impl FromDynamic for f64 {
    fn from_dynamic(value: Dynamic) -> Result<Self, RhaiXError> {
        match value {
            Dynamic::Float(f) => Ok(f),
            #[expect(clippy::cast_precision_loss)]
            Dynamic::Int(i) => Ok(i as Self),
            other => Err(RhaiXError::Conversion {
                message: format!("expected `f64`, found `{}`", other.type_name()),
            }),
        }
    }
}

impl FromDynamic for String {
    fn from_dynamic(value: Dynamic) -> Result<Self, RhaiXError> {
        match value {
            Dynamic::Str(s) => Ok(s),
            other => Err(RhaiXError::Conversion {
                message: format!("expected `string`, found `{}`", other.type_name()),
            }),
        }
    }
}

impl FromDynamic for Vec<Dynamic> {
    fn from_dynamic(value: Dynamic) -> Result<Self, RhaiXError> {
        match value {
            Dynamic::Array(items) => Ok(items),
            other => Err(RhaiXError::Conversion {
                message: format!("expected `array`, found `{}`", other.type_name()),
            }),
        }
    }
}

impl<S: std::hash::BuildHasher + Default> FromDynamic
    for std::collections::HashMap<String, Dynamic, S>
{
    fn from_dynamic(value: Dynamic) -> Result<Self, RhaiXError> {
        match value {
            Dynamic::Map(map) => Ok(map.into_iter().collect()),
            other => Err(RhaiXError::Conversion {
                message: format!("expected `map`, found `{}`", other.type_name()),
            }),
        }
    }
}
