// SPDX-FileCopyrightText: 2026 RhaiX's Contributors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Host-managed variable [`Scope`] shared across script evaluations.

use crate::dynamic::{Dynamic, FromDynamic};
use crate::error::RhaiXError;

/// A single entry stored inside a [`Scope`].
#[derive(Debug, Clone)]
pub struct ScopeEntry {
    /// Variable identifier name.
    pub name: String,
    /// Current dynamic value.
    pub value: Dynamic,
    /// Whether the variable is immutable (`const`).
    pub is_const: bool,
}

/// Ordered collection of host variables and constants passed into script evaluation.
#[derive(Debug, Clone, Default)]
pub struct Scope {
    entries: Vec<ScopeEntry>,
}

impl Scope {
    /// Creates an empty [`Scope`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Pushes a mutable variable onto the scope.
    pub fn push(&mut self, name: impl Into<String>, value: impl Into<Dynamic>) -> &mut Self {
        self.entries.push(ScopeEntry {
            name: name.into(),
            value: value.into(),
            is_const: false,
        });
        self
    }

    /// Pushes an immutable constant onto the scope.
    pub fn push_constant(
        &mut self,
        name: impl Into<String>,
        value: impl Into<Dynamic>,
    ) -> &mut Self {
        self.entries.push(ScopeEntry {
            name: name.into(),
            value: value.into(),
            is_const: true,
        });
        self
    }

    /// Updates an existing mutable variable or pushes a new one if absent.
    ///
    /// # Errors
    ///
    /// Returns [`RhaiXError::Runtime`] if the named entry is a constant.
    pub fn set_value(
        &mut self,
        name: impl Into<String>,
        value: impl Into<Dynamic>,
    ) -> Result<&mut Self, RhaiXError> {
        let name = name.into();
        if let Some(entry) = self.entries.iter_mut().rev().find(|e| e.name == name) {
            if entry.is_const {
                return Err(RhaiXError::Runtime {
                    message: format!("cannot modify constant `{name}`"),
                });
            }
            entry.value = value.into();
        } else {
            self.entries.push(ScopeEntry {
                name,
                value: value.into(),
                is_const: false,
            });
        }
        Ok(self)
    }

    /// Looks up the most recently pushed value for `name`.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Dynamic> {
        self.entries
            .iter()
            .rev()
            .find(|e| e.name == name)
            .map(|e| &e.value)
    }

    /// Looks up and converts the most recently pushed value for `name` into `T`.
    ///
    /// # Errors
    ///
    /// Returns [`RhaiXError::Conversion`] if `name` is present but has an incompatible type.
    pub fn get_value<T: FromDynamic>(&self, name: &str) -> Result<Option<T>, RhaiXError> {
        self.get(name).cloned().map(T::from_dynamic).transpose()
    }

    /// Returns `true` if `name` exists in the scope.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.entries.iter().any(|e| e.name == name)
    }

    /// Returns the number of entries in the scope.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the scope contains no entries.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Clears all entries from the scope.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Returns a slice of all scope entries in insertion order.
    #[must_use]
    pub fn entries(&self) -> &[ScopeEntry] {
        &self.entries
    }

    /// Returns a mutable slice of all scope entries in insertion order.
    pub fn entries_mut(&mut self) -> &mut [ScopeEntry] {
        &mut self.entries
    }
}
