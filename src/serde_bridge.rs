// SPDX-FileCopyrightText: 2026 RhaiX's Contributors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Optional `serde` integration for [`Dynamic`] (`feature = "serde"`, off by default).
//!
//! Handwritten `Serialize`, `Deserialize`, [`to_dynamic`], and [`from_dynamic`] implementations
//! with zero proc-macro dependencies.

use std::fmt;

use rustc_hash::FxHashMap;
use serde::de::{
    self, Deserialize, DeserializeOwned, Deserializer, IntoDeserializer, MapAccess, SeqAccess,
    Visitor,
};
use serde::ser::{
    self, Serialize, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant,
    SerializeTuple, SerializeTupleStruct, SerializeTupleVariant, Serializer,
};

use crate::dynamic::Dynamic;
use crate::error::RhaiXError;

impl Serialize for Dynamic {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Unit => serializer.serialize_unit(),
            Self::Bool(b) => serializer.serialize_bool(*b),
            Self::Int(n) => serializer.serialize_i64(*n),
            Self::Float(f) => serializer.serialize_f64(*f),
            Self::Str(s) => serializer.serialize_str(s),
            Self::Array(items) => {
                let mut seq = serializer.serialize_seq(Some(items.len()))?;
                for item in items {
                    seq.serialize_element(item)?;
                }
                seq.end()
            }
            Self::Map(map) => {
                let mut m = serializer.serialize_map(Some(map.len()))?;
                for (k, v) in map {
                    m.serialize_entry(k, v)?;
                }
                m.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for Dynamic {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct DynamicVisitor;

        impl<'de> Visitor<'de> for DynamicVisitor {
            type Value = Dynamic;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any valid Rhai dynamic value")
            }

            fn visit_unit<E: de::Error>(self) -> Result<Dynamic, E> {
                Ok(Dynamic::Unit)
            }

            fn visit_none<E: de::Error>(self) -> Result<Dynamic, E> {
                Ok(Dynamic::Unit)
            }

            fn visit_some<D: Deserializer<'de>>(
                self,
                deserializer: D,
            ) -> Result<Dynamic, D::Error> {
                Dynamic::deserialize(deserializer)
            }

            fn visit_bool<E: de::Error>(self, v: bool) -> Result<Dynamic, E> {
                Ok(Dynamic::Bool(v))
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Dynamic, E> {
                Ok(Dynamic::Int(v))
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Dynamic, E> {
                i64::try_from(v)
                    .map(Dynamic::Int)
                    .map_err(|_| E::custom(format!("u64 value {v} overflows Rhai i64")))
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Dynamic, E> {
                Ok(Dynamic::Float(v))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Dynamic, E> {
                Ok(Dynamic::Str(v.to_owned()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> Result<Dynamic, E> {
                Ok(Dynamic::Str(v))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Dynamic, A::Error> {
                let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(el) = seq.next_element()? {
                    items.push(el);
                }
                Ok(Dynamic::Array(items))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Dynamic, A::Error> {
                let mut out = FxHashMap::default();
                while let Some((k, v)) = map.next_entry::<String, Dynamic>()? {
                    out.insert(k, v);
                }
                Ok(Dynamic::Map(out))
            }
        }

        deserializer.deserialize_any(DynamicVisitor)
    }
}

/// Serializes any [`serde::Serialize`] Rust value into a [`Dynamic`].
///
/// # Errors
///
/// Returns [`RhaiXError::Conversion`] if serialization fails or an integer overflows `i64`.
pub fn to_dynamic<T: Serialize>(value: &T) -> Result<Dynamic, RhaiXError> {
    value
        .serialize(DynamicSerializer)
        .map_err(|e| RhaiXError::Conversion { message: e.0 })
}

/// Deserializes a [`Dynamic`] value into any [`serde::de::DeserializeOwned`] Rust type.
///
/// # Errors
///
/// Returns [`RhaiXError::Conversion`] if the dynamic structure does not match `T`.
pub fn from_dynamic<T: DeserializeOwned>(value: &Dynamic) -> Result<T, RhaiXError> {
    T::deserialize(DynamicDeserializer(value)).map_err(|e| RhaiXError::Conversion { message: e.0 })
}

#[derive(Debug)]
struct SerdeErr(String);

impl fmt::Display for SerdeErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SerdeErr {}

impl ser::Error for SerdeErr {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

impl de::Error for SerdeErr {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

struct DynamicSerializer;

struct DynamicSeqSerializer {
    items: Vec<Dynamic>,
}

struct DynamicMapSerializer {
    map: FxHashMap<String, Dynamic>,
    next_key: Option<String>,
}

struct DynamicVariantSerializer {
    variant: String,
    items: Vec<Dynamic>,
}

struct DynamicStructVariantSerializer {
    variant: String,
    fields: FxHashMap<String, Dynamic>,
}

impl Serializer for DynamicSerializer {
    type Ok = Dynamic;
    type Error = SerdeErr;
    type SerializeSeq = DynamicSeqSerializer;
    type SerializeTuple = DynamicSeqSerializer;
    type SerializeTupleStruct = DynamicSeqSerializer;
    type SerializeTupleVariant = DynamicVariantSerializer;
    type SerializeMap = DynamicMapSerializer;
    type SerializeStruct = DynamicMapSerializer;
    type SerializeStructVariant = DynamicStructVariantSerializer;

    fn serialize_bool(self, v: bool) -> Result<Dynamic, SerdeErr> {
        Ok(Dynamic::Bool(v))
    }

    fn serialize_i8(self, v: i8) -> Result<Dynamic, SerdeErr> {
        Ok(Dynamic::Int(i64::from(v)))
    }

    fn serialize_i16(self, v: i16) -> Result<Dynamic, SerdeErr> {
        Ok(Dynamic::Int(i64::from(v)))
    }

    fn serialize_i32(self, v: i32) -> Result<Dynamic, SerdeErr> {
        Ok(Dynamic::Int(i64::from(v)))
    }

    fn serialize_i64(self, v: i64) -> Result<Dynamic, SerdeErr> {
        Ok(Dynamic::Int(v))
    }

    fn serialize_u8(self, v: u8) -> Result<Dynamic, SerdeErr> {
        Ok(Dynamic::Int(i64::from(v)))
    }

    fn serialize_u16(self, v: u16) -> Result<Dynamic, SerdeErr> {
        Ok(Dynamic::Int(i64::from(v)))
    }

    fn serialize_u32(self, v: u32) -> Result<Dynamic, SerdeErr> {
        Ok(Dynamic::Int(i64::from(v)))
    }

    fn serialize_u64(self, v: u64) -> Result<Dynamic, SerdeErr> {
        i64::try_from(v)
            .map(Dynamic::Int)
            .map_err(|_| SerdeErr(format!("u64 value {v} overflows Rhai i64")))
    }

    fn serialize_f32(self, v: f32) -> Result<Dynamic, SerdeErr> {
        Ok(Dynamic::Float(f64::from(v)))
    }

    fn serialize_f64(self, v: f64) -> Result<Dynamic, SerdeErr> {
        Ok(Dynamic::Float(v))
    }

    fn serialize_char(self, v: char) -> Result<Dynamic, SerdeErr> {
        Ok(Dynamic::Str(v.to_string()))
    }

    fn serialize_str(self, v: &str) -> Result<Dynamic, SerdeErr> {
        Ok(Dynamic::Str(v.to_owned()))
    }

    fn serialize_bytes(self, v: &[u8]) -> Result<Dynamic, SerdeErr> {
        Ok(Dynamic::Array(
            v.iter().map(|&b| Dynamic::Int(i64::from(b))).collect(),
        ))
    }

    fn serialize_none(self) -> Result<Dynamic, SerdeErr> {
        Ok(Dynamic::Unit)
    }

    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<Dynamic, SerdeErr> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<Dynamic, SerdeErr> {
        Ok(Dynamic::Unit)
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<Dynamic, SerdeErr> {
        Ok(Dynamic::Unit)
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _idx: u32,
        variant: &'static str,
    ) -> Result<Dynamic, SerdeErr> {
        Ok(Dynamic::Str(variant.to_owned()))
    }

    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Dynamic, SerdeErr> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _idx: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<Dynamic, SerdeErr> {
        let mut map = FxHashMap::default();
        map.insert(variant.to_owned(), value.serialize(Self)?);
        Ok(Dynamic::Map(map))
    }

    fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, SerdeErr> {
        Ok(DynamicSeqSerializer {
            items: Vec::with_capacity(len.unwrap_or(0)),
        })
    }

    fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, SerdeErr> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleStruct, SerdeErr> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _idx: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleVariant, SerdeErr> {
        Ok(DynamicVariantSerializer {
            variant: variant.to_owned(),
            items: Vec::with_capacity(len),
        })
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, SerdeErr> {
        Ok(DynamicMapSerializer {
            map: FxHashMap::default(),
            next_key: None,
        })
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStruct, SerdeErr> {
        self.serialize_map(Some(len))
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _idx: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, SerdeErr> {
        Ok(DynamicStructVariantSerializer {
            variant: variant.to_owned(),
            fields: FxHashMap::default(),
        })
    }
}

impl SerializeSeq for DynamicSeqSerializer {
    type Ok = Dynamic;
    type Error = SerdeErr;

    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), SerdeErr> {
        self.items.push(value.serialize(DynamicSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Dynamic, SerdeErr> {
        Ok(Dynamic::Array(self.items))
    }
}

impl SerializeTuple for DynamicSeqSerializer {
    type Ok = Dynamic;
    type Error = SerdeErr;

    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), SerdeErr> {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<Dynamic, SerdeErr> {
        SerializeSeq::end(self)
    }
}

impl SerializeTupleStruct for DynamicSeqSerializer {
    type Ok = Dynamic;
    type Error = SerdeErr;

    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), SerdeErr> {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<Dynamic, SerdeErr> {
        SerializeSeq::end(self)
    }
}

impl SerializeTupleVariant for DynamicVariantSerializer {
    type Ok = Dynamic;
    type Error = SerdeErr;

    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), SerdeErr> {
        self.items.push(value.serialize(DynamicSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Dynamic, SerdeErr> {
        let mut map = FxHashMap::default();
        map.insert(self.variant, Dynamic::Array(self.items));
        Ok(Dynamic::Map(map))
    }
}

impl SerializeMap for DynamicMapSerializer {
    type Ok = Dynamic;
    type Error = SerdeErr;

    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), SerdeErr> {
        match key.serialize(DynamicSerializer)? {
            Dynamic::Str(s) => {
                self.next_key = Some(s);
                Ok(())
            }
            other => Err(SerdeErr(format!(
                "Rhai map keys must be strings, found `{}`",
                other.type_name()
            ))),
        }
    }

    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), SerdeErr> {
        let key = self
            .next_key
            .take()
            .ok_or_else(|| SerdeErr("serialize_value called before serialize_key".to_owned()))?;
        self.map.insert(key, value.serialize(DynamicSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Dynamic, SerdeErr> {
        Ok(Dynamic::Map(self.map))
    }
}

impl SerializeStruct for DynamicMapSerializer {
    type Ok = Dynamic;
    type Error = SerdeErr;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), SerdeErr> {
        self.map
            .insert(key.to_owned(), value.serialize(DynamicSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Dynamic, SerdeErr> {
        Ok(Dynamic::Map(self.map))
    }
}

impl SerializeStructVariant for DynamicStructVariantSerializer {
    type Ok = Dynamic;
    type Error = SerdeErr;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), SerdeErr> {
        self.fields
            .insert(key.to_owned(), value.serialize(DynamicSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Dynamic, SerdeErr> {
        let mut map = FxHashMap::default();
        map.insert(self.variant, Dynamic::Map(self.fields));
        Ok(Dynamic::Map(map))
    }
}

#[derive(Clone, Copy)]
struct DynamicDeserializer<'a>(&'a Dynamic);

struct DynamicSeqAccess<'a>(std::slice::Iter<'a, Dynamic>);

impl<'de> SeqAccess<'de> for DynamicSeqAccess<'de> {
    type Error = SerdeErr;

    fn next_element_seed<T: de::DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, SerdeErr> {
        self.0
            .next()
            .map(|item| seed.deserialize(DynamicDeserializer(item)))
            .transpose()
    }
}

struct DynamicMapAccess<'a> {
    iter: std::collections::hash_map::Iter<'a, String, Dynamic>,
    pending_val: Option<&'a Dynamic>,
}

impl<'de> MapAccess<'de> for DynamicMapAccess<'de> {
    type Error = SerdeErr;

    fn next_key_seed<K: de::DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, SerdeErr> {
        if let Some((k, v)) = self.iter.next() {
            self.pending_val = Some(v);
            seed.deserialize(k.as_str().into_deserializer()).map(Some)
        } else {
            Ok(None)
        }
    }

    fn next_value_seed<V: de::DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, SerdeErr> {
        let val = self
            .pending_val
            .take()
            .ok_or_else(|| SerdeErr("next_value_seed called before next_key_seed".to_owned()))?;
        seed.deserialize(DynamicDeserializer(val))
    }
}

impl<'de> Deserializer<'de> for DynamicDeserializer<'de> {
    type Error = SerdeErr;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SerdeErr> {
        match self.0 {
            Dynamic::Unit => visitor.visit_unit(),
            Dynamic::Bool(b) => visitor.visit_bool(*b),
            Dynamic::Int(n) => visitor.visit_i64(*n),
            Dynamic::Float(f) => visitor.visit_f64(*f),
            Dynamic::Str(s) => visitor.visit_borrowed_str(s.as_str()),
            Dynamic::Array(items) => visitor.visit_seq(DynamicSeqAccess(items.iter())),
            Dynamic::Map(map) => visitor.visit_map(DynamicMapAccess {
                iter: map.iter(),
                pending_val: None,
            }),
        }
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SerdeErr> {
        if self.0.is_unit() {
            visitor.visit_none()
        } else {
            visitor.visit_some(self)
        }
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes byte_buf
        unit unit_struct newtype_struct seq tuple tuple_struct map struct enum
        identifier ignored_any
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_map_and_array_via_serde_dynamic() -> Result<(), RhaiXError> {
        let mut orig = FxHashMap::default();
        orig.insert("gaps".to_owned(), Dynamic::Int(8));
        orig.insert("title".to_owned(), Dynamic::Str("ShakeWM".to_owned()));
        orig.insert(
            "tags".to_owned(),
            Dynamic::Array(vec![Dynamic::Bool(true), Dynamic::Float(1.5)]),
        );
        let dyn_val = Dynamic::Map(orig);

        let re_encoded = to_dynamic(&dyn_val)?;
        let decoded: Dynamic = from_dynamic(&re_encoded)?;
        assert_eq!(decoded, dyn_val);

        let extracted_map: FxHashMap<String, Dynamic> = from_dynamic(&dyn_val)?;
        assert_eq!(extracted_map.get("gaps"), Some(&Dynamic::Int(8)));
        Ok(())
    }
}
