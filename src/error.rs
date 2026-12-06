// SPDX-FileCopyrightText: 2026 RhaiX's Contributors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Error and diagnostic types for `RhaiX`.

use thiserror::Error;

use crate::span::Span;

/// Top-level error type returned by `RhaiX` lexing, parsing, compilation, and execution.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RhaiXError {
    /// Lexical analysis error at `span`.
    #[error("lex error at {span:?}: {message}")]
    Lex {
        /// Source location of the invalid token.
        span: Span,
        /// Human-readable description.
        message: String,
    },
    /// Syntax error during parsing at `span`.
    #[error("parse error at {span:?}: {message}")]
    Parse {
        /// Source location of the syntax error.
        span: Span,
        /// Human-readable description.
        message: String,
    },
    /// Bytecode compilation error at `span`.
    #[error("compile error at {span:?}: {message}")]
    Compile {
        /// Source location of the compile error.
        span: Span,
        /// Human-readable description.
        message: String,
    },
    /// Runtime execution error.
    #[error("runtime error: {message}")]
    Runtime {
        /// Human-readable description.
        message: String,
    },
    /// Invalid bytecode or operand out of encodable range.
    #[error("bytecode error: {message}")]
    Bytecode {
        /// Human-readable description.
        message: String,
    },
    /// Type conversion or `serde` serialization/deserialization error.
    #[error("conversion error: {message}")]
    Conversion {
        /// Human-readable description.
        message: String,
    },
}

impl RhaiXError {
    /// Returns the source [`Span`] associated with this error, if any.
    #[must_use]
    pub const fn span(&self) -> Option<Span> {
        match self {
            Self::Lex { span, .. } | Self::Parse { span, .. } | Self::Compile { span, .. } => {
                Some(*span)
            }
            Self::Runtime { .. } | Self::Bytecode { .. } | Self::Conversion { .. } => None,
        }
    }
}
