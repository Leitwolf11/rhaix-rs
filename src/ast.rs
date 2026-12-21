// SPDX-FileCopyrightText: 2026 RhaiX's Contributors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! `bumpalo` arena-allocated AST nodes for `RhaiX`.

use crate::span::Span;

/// Unary operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    /// Arithmetic negation (`-x`).
    Neg,
    /// Logical negation (`!x`).
    Not,
}

/// Binary operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
    /// `/`
    Div,
    /// `%`
    Rem,
    /// `==`
    Eq,
    /// `!=`
    Ne,
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `&&`
    And,
    /// `||`
    Or,
}

/// Expression node allocated inside a [`bumpalo::Bump`] arena.
#[derive(Debug, PartialEq)]
pub enum Expr<'a> {
    /// `()` unit value.
    Unit(Span),
    /// Boolean literal.
    Bool(bool, Span),
    /// 64-bit signed integer literal.
    Int(i64, Span),
    /// 64-bit float literal.
    Float(f64, Span),
    /// String literal.
    Str(&'a str, Span),
    /// Variable lookup.
    Ident(&'a str, Span),
    /// Unary operation.
    Unary {
        /// Operator kind.
        op: UnaryOp,
        /// Operand expression.
        expr: &'a Self,
        /// Source span.
        span: Span,
    },
    /// Binary operation.
    Binary {
        /// Operator kind.
        op: BinaryOp,
        /// Left operand.
        lhs: &'a Self,
        /// Right operand.
        rhs: &'a Self,
        /// Source span.
        span: Span,
    },
    /// Variable assignment (`x = expr`).
    Assign {
        /// Target identifier name.
        name: &'a str,
        /// Assigned expression.
        value: &'a Self,
        /// Source span.
        span: Span,
    },
    /// Function call (`foo(a, b)`).
    Call {
        /// Callee function name.
        callee: &'a str,
        /// Positional argument expressions.
        args: &'a [&'a Self],
        /// Source span.
        span: Span,
    },
    /// Array literal (`[e1, e2]`).
    Array {
        /// Element expressions.
        items: &'a [&'a Self],
        /// Source span.
        span: Span,
    },
    /// Object map literal (`#{ k: v }`).
    Map {
        /// Key-value entries.
        entries: &'a [(&'a str, &'a Self)],
        /// Source span.
        span: Span,
    },
    /// Indexing expression (`target[index]`).
    Index {
        /// Container expression.
        target: &'a Self,
        /// Key or integer index expression.
        index: &'a Self,
        /// Source span.
        span: Span,
    },
    /// Block expression `{ stmt; ...; tail }`.
    Block {
        /// Statements executed sequentially.
        stmts: &'a [Stmt<'a>],
        /// Optional tail expression producing the block's value.
        tail: Option<&'a Self>,
        /// Source span.
        span: Span,
    },
    /// Conditional expression `if cond { ... } else { ... }`.
    If {
        /// Condition expression.
        cond: &'a Self,
        /// True branch expression.
        then_branch: &'a Self,
        /// Optional false branch expression.
        else_branch: Option<&'a Self>,
        /// Source span.
        span: Span,
    },
    /// Range expression (`start..end` or `start..=end`).
    Range {
        /// Inclusive start bound.
        start: &'a Self,
        /// End bound.
        end: &'a Self,
        /// Whether the end bound is inclusive (`..=`).
        inclusive: bool,
        /// Source span.
        span: Span,
    },
    /// Pattern-matching `switch scrutinee { pat => body, _ => default }`.
    Switch {
        /// Expression matched against arms.
        scrutinee: &'a Self,
        /// Ordered `(pattern, arm_body)` pairs where `None` denotes `_`.
        arms: &'a [(Option<&'a Self>, &'a Self)],
        /// Source span.
        span: Span,
    },
    /// Method call (`target.method(arg1, arg2)`).
    MethodCall {
        /// Receiver expression.
        target: &'a Self,
        /// Method name.
        method: &'a str,
        /// Positional arguments.
        args: &'a [&'a Self],
        /// Source span.
        span: Span,
    },
    /// Anonymous closure expression (`|a, b| body` or `|| body`).
    Closure {
        /// Parameter names.
        params: &'a [&'a str],
        /// Closure body expression.
        body: &'a Self,
        /// Source span.
        span: Span,
    },
    /// Indexed or property assignment (`target[index] = value` / `target.field = value`).
    SetIndex {
        /// Container expression.
        target: &'a Self,
        /// Key or integer index expression.
        index: &'a Self,
        /// Assigned value expression.
        value: &'a Self,
        /// Source span.
        span: Span,
    },
}

impl Expr<'_> {
    /// Returns the source [`Span`] of this expression.
    #[must_use]
    pub const fn span(&self) -> Span {
        match self {
            Self::Unit(s)
            | Self::Bool(_, s)
            | Self::Int(_, s)
            | Self::Float(_, s)
            | Self::Str(_, s)
            | Self::Ident(_, s)
            | Self::Unary { span: s, .. }
            | Self::Binary { span: s, .. }
            | Self::Assign { span: s, .. }
            | Self::Call { span: s, .. }
            | Self::Array { span: s, .. }
            | Self::Map { span: s, .. }
            | Self::Index { span: s, .. }
            | Self::Block { span: s, .. }
            | Self::If { span: s, .. }
            | Self::Range { span: s, .. }
            | Self::Switch { span: s, .. }
            | Self::MethodCall { span: s, .. }
            | Self::Closure { span: s, .. }
            | Self::SetIndex { span: s, .. } => *s,
        }
    }
}

/// Statement node allocated inside a [`bumpalo::Bump`] arena.
#[derive(Debug, PartialEq)]
pub enum Stmt<'a> {
    /// `let name = expr;` or `const name = expr;`
    Let {
        /// Binding name.
        name: &'a str,
        /// Whether declared with `const`.
        is_const: bool,
        /// Initializer expression.
        value: &'a Expr<'a>,
        /// Source span.
        span: Span,
    },
    /// `while cond { body }`
    While {
        /// Loop condition.
        cond: &'a Expr<'a>,
        /// Loop body block expression.
        body: &'a Expr<'a>,
        /// Source span.
        span: Span,
    },
    /// `loop { body }`
    Loop {
        /// Loop body block expression.
        body: &'a Expr<'a>,
        /// Source span.
        span: Span,
    },
    /// `for var in iter { body }`
    For {
        /// Loop variable binding name.
        var: &'a str,
        /// Iterable expression (range or array).
        iter: &'a Expr<'a>,
        /// Loop body block expression.
        body: &'a Expr<'a>,
        /// Source span.
        span: Span,
    },
    /// `break;`
    Break {
        /// Source span.
        span: Span,
    },
    /// `continue;`
    Continue {
        /// Source span.
        span: Span,
    },
    /// `return expr;`
    Return {
        /// Optional return expression.
        value: Option<&'a Expr<'a>>,
        /// Source span.
        span: Span,
    },
    /// Expression statement.
    Expr(&'a Expr<'a>),
}

/// Top-level Rhai function definition (`fn name(p1, p2) { ... }`).
#[derive(Debug, PartialEq)]
pub struct FnDef<'a> {
    /// Function name.
    pub name: &'a str,
    /// Parameter names.
    pub params: &'a [&'a str],
    /// Function body block expression.
    pub body: &'a Expr<'a>,
    /// Source span.
    pub span: Span,
}

/// Parsed Rhai script allocated in a single arena.
#[derive(Debug, PartialEq)]
pub struct Program<'a> {
    /// Top-level function definitions.
    pub functions: &'a [FnDef<'a>],
    /// Top-level statements.
    pub stmts: &'a [Stmt<'a>],
    /// Optional trailing expression returned by the script.
    pub tail: Option<&'a Expr<'a>>,
}
