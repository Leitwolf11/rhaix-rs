// SPDX-FileCopyrightText: 2026 RhaiX's Contributors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Handwritten Pratt & recursive-descent parser allocating AST nodes in a [`bumpalo::Bump`].

use bumpalo::Bump;
use bumpalo_herd::Member;

use crate::ast::{BinaryOp, Expr, FnDef, Program, Stmt, UnaryOp};
use crate::error::RhaiXError;
use crate::lexer::{Lexer, Token, TokenKind};

/// Arena abstraction implemented for both [`bumpalo::Bump`] and [`bumpalo_herd::Member`].
pub trait AstArena<'a> {
    /// Allocates a value in the arena.
    fn alloc_val<T>(&self, val: T) -> &'a mut T;
    /// Copies a string slice into the arena.
    fn alloc_str_slice(&self, s: &str) -> &'a str;
    /// Copies a slice of `Copy` elements into the arena.
    fn alloc_slice<T: Copy>(&self, slice: &[T]) -> &'a [T];
    /// Allocates a slice from an exact-size iterator into the arena.
    fn alloc_slice_iter<T, I>(&self, iter: I) -> &'a [T]
    where
        I: IntoIterator<Item = T>,
        I::IntoIter: ExactSizeIterator;
}

impl<'a> AstArena<'a> for &'a Bump {
    fn alloc_val<T>(&self, val: T) -> &'a mut T {
        self.alloc(val)
    }

    fn alloc_str_slice(&self, s: &str) -> &'a str {
        self.alloc_str(s)
    }

    fn alloc_slice<T: Copy>(&self, slice: &[T]) -> &'a [T] {
        self.alloc_slice_copy(slice)
    }

    fn alloc_slice_iter<T, I>(&self, iter: I) -> &'a [T]
    where
        I: IntoIterator<Item = T>,
        I::IntoIter: ExactSizeIterator,
    {
        self.alloc_slice_fill_iter(iter)
    }
}

impl<'a> AstArena<'a> for &Member<'a> {
    fn alloc_val<T>(&self, val: T) -> &'a mut T {
        self.alloc(val)
    }

    fn alloc_str_slice(&self, s: &str) -> &'a str {
        self.alloc_str(s)
    }

    fn alloc_slice<T: Copy>(&self, slice: &[T]) -> &'a [T] {
        self.alloc_slice_copy(slice)
    }

    fn alloc_slice_iter<T, I>(&self, iter: I) -> &'a [T]
    where
        I: IntoIterator<Item = T>,
        I::IntoIter: ExactSizeIterator,
    {
        self.alloc_slice_fill_iter(iter)
    }
}

/// Parses `source` into a [`Program`] allocated in `arena`.
///
/// # Errors
///
/// Returns [`RhaiXError::Lex`] or [`RhaiXError::Parse`] on invalid input.
pub fn parse<'a>(arena: &'a Bump, source: &str) -> Result<Program<'a>, RhaiXError> {
    parse_with_arena(arena, source)
}

/// Parses `source` into a [`Program`] allocated in a [`bumpalo_herd::Member`] pooled arena.
///
/// # Errors
///
/// Returns [`RhaiXError::Lex`] or [`RhaiXError::Parse`] on invalid input.
pub fn parse_in_herd<'a>(member: &Member<'a>, source: &str) -> Result<Program<'a>, RhaiXError> {
    parse_with_arena(member, source)
}

fn parse_with_arena<'a, A: AstArena<'a>>(
    arena: A,
    source: &str,
) -> Result<Program<'a>, RhaiXError> {
    let tokens = Lexer::new(source).tokenize()?;
    let mut parser = Parser {
        arena,
        tokens,
        pos: 0,
        _marker: std::marker::PhantomData,
    };
    parser.parse_program()
}

struct Parser<'a, A: AstArena<'a>> {
    arena: A,
    tokens: Vec<Token>,
    pos: usize,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl<'a, A: AstArena<'a>> Parser<'a, A> {
    fn peek(&self) -> &Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| &self.tokens[self.tokens.len() - 1])
    }

    fn advance(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn expect(&mut self, expected: &TokenKind) -> Result<Token, RhaiXError> {
        let tok = self.peek().clone();
        if &tok.kind == expected {
            self.advance();
            Ok(tok)
        } else {
            Err(RhaiXError::Parse {
                span: tok.span,
                message: format!("expected `{expected:?}`, found `{:?}`", tok.kind),
            })
        }
    }

    fn parse_program(&mut self) -> Result<Program<'a>, RhaiXError> {
        let mut functions = Vec::new();
        let mut stmts = Vec::new();
        let mut tail = None;

        while self.peek().kind != TokenKind::Eof {
            if self.peek().kind == TokenKind::Fn {
                functions.push(self.parse_fn_def()?);
                continue;
            }
            if matches!(
                self.peek().kind,
                TokenKind::Let
                    | TokenKind::Const
                    | TokenKind::While
                    | TokenKind::Loop
                    | TokenKind::For
                    | TokenKind::Break
                    | TokenKind::Continue
                    | TokenKind::Return
            ) {
                stmts.push(self.parse_stmt()?);
                continue;
            }

            let expr = self.parse_expr(0)?;
            if self.peek().kind == TokenKind::Semi {
                self.advance();
                stmts.push(Stmt::Expr(expr));
            } else if self.peek().kind == TokenKind::Eof {
                tail = Some(expr);
            } else {
                stmts.push(Stmt::Expr(expr));
            }
        }

        Ok(Program {
            functions: self.arena.alloc_slice_iter(functions),
            stmts: self.arena.alloc_slice_iter(stmts),
            tail,
        })
    }

    fn parse_fn_def(&mut self) -> Result<FnDef<'a>, RhaiXError> {
        let start = self.expect(&TokenKind::Fn)?.span;
        let name = self.expect_ident()?;
        self.expect(&TokenKind::LParen)?;
        let mut params = Vec::new();
        while self.peek().kind != TokenKind::RParen {
            params.push(self.expect_ident()?);
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        let body = self.parse_block_expr()?;
        let span = start.merge(body.span());
        Ok(FnDef {
            name,
            params: self.arena.alloc_slice(&params),
            body,
            span,
        })
    }

    fn parse_stmt(&mut self) -> Result<Stmt<'a>, RhaiXError> {
        match self.peek().kind {
            TokenKind::Let | TokenKind::Const => {
                let tok = self.advance();
                let is_const = tok.kind == TokenKind::Const;
                let name = self.expect_ident()?;
                self.expect(&TokenKind::Eq)?;
                let value = self.parse_expr(0)?;
                let end = if self.peek().kind == TokenKind::Semi {
                    self.advance().span
                } else {
                    value.span()
                };
                Ok(Stmt::Let {
                    name,
                    is_const,
                    value,
                    span: tok.span.merge(end),
                })
            }
            TokenKind::While => {
                let start = self.advance().span;
                let cond = self.parse_expr(0)?;
                let body = self.parse_block_expr()?;
                Ok(Stmt::While {
                    cond,
                    body,
                    span: start.merge(body.span()),
                })
            }
            TokenKind::Loop => {
                let start = self.advance().span;
                let body = self.parse_block_expr()?;
                Ok(Stmt::Loop {
                    body,
                    span: start.merge(body.span()),
                })
            }
            TokenKind::Break => {
                let start = self.advance().span;
                let end = if self.peek().kind == TokenKind::Semi {
                    self.advance().span
                } else {
                    start
                };
                Ok(Stmt::Break {
                    span: start.merge(end),
                })
            }
            TokenKind::Continue => {
                let start = self.advance().span;
                let end = if self.peek().kind == TokenKind::Semi {
                    self.advance().span
                } else {
                    start
                };
                Ok(Stmt::Continue {
                    span: start.merge(end),
                })
            }
            TokenKind::For => {
                let start = self.advance().span;
                let var = self.expect_ident()?;
                self.expect(&TokenKind::In)?;
                let iter = self.parse_expr(0)?;
                let body = self.parse_block_expr()?;
                Ok(Stmt::For {
                    var,
                    iter,
                    body,
                    span: start.merge(body.span()),
                })
            }
            TokenKind::Return => {
                let start = self.advance().span;
                let value = if matches!(
                    self.peek().kind,
                    TokenKind::Semi | TokenKind::RBrace | TokenKind::Eof
                ) {
                    None
                } else {
                    Some(self.parse_expr(0)?)
                };
                let end = if self.peek().kind == TokenKind::Semi {
                    self.advance().span
                } else {
                    value.map_or(start, Expr::span)
                };
                Ok(Stmt::Return {
                    value,
                    span: start.merge(end),
                })
            }
            _ => {
                let expr = self.parse_expr(0)?;
                if self.peek().kind == TokenKind::Semi {
                    self.advance();
                }
                Ok(Stmt::Expr(expr))
            }
        }
    }

    fn parse_expr(&mut self, min_bp: u8) -> Result<&'a Expr<'a>, RhaiXError> {
        let mut lhs = self.parse_prefix()?;

        loop {
            // Postfix indexing & property access
            if self.peek().kind == TokenKind::LBracket {
                self.advance();
                let index = self.parse_expr(0)?;
                let end = self.expect(&TokenKind::RBracket)?.span;
                let span = lhs.span().merge(end);
                lhs = self.arena.alloc_val(Expr::Index {
                    target: lhs,
                    index,
                    span,
                });
                continue;
            }
            if self.peek().kind == TokenKind::Dot {
                lhs = self.parse_dot_postfix(lhs)?;
                continue;
            }
            if matches!(self.peek().kind, TokenKind::DotDot | TokenKind::DotDotEq) && min_bp <= 3 {
                let inclusive = self.advance().kind == TokenKind::DotDotEq;
                let end = self.parse_expr(4)?;
                let span = lhs.span().merge(end.span());
                lhs = self.arena.alloc_val(Expr::Range {
                    start: lhs,
                    end,
                    inclusive,
                    span,
                });
                continue;
            }

            // Indexed / property assignment (`arr[i] = expr` or `map.key = expr`)
            if self.peek().kind == TokenKind::Eq && min_bp == 0 {
                if let Expr::Index { target, index, .. } = *lhs {
                    self.advance();
                    let value = self.parse_expr(0)?;
                    let span = lhs.span().merge(value.span());
                    lhs = self.arena.alloc_val(Expr::SetIndex {
                        target,
                        index,
                        value,
                        span,
                    });
                    continue;
                }
            }

            // Assignment (`ident = expr` or compound `ident += expr`)
            if matches!(
                self.peek().kind,
                TokenKind::Eq
                    | TokenKind::PlusEq
                    | TokenKind::MinusEq
                    | TokenKind::StarEq
                    | TokenKind::SlashEq
            ) && min_bp == 0
            {
                if let Expr::Ident(name, id_span) = *lhs {
                    let op_tok = self.advance();
                    let rhs = self.parse_expr(0)?;
                    let span = id_span.merge(rhs.span());
                    let value = match op_tok.kind {
                        TokenKind::PlusEq => self.arena.alloc_val(Expr::Binary {
                            op: BinaryOp::Add,
                            lhs,
                            rhs,
                            span,
                        }),
                        TokenKind::MinusEq => self.arena.alloc_val(Expr::Binary {
                            op: BinaryOp::Sub,
                            lhs,
                            rhs,
                            span,
                        }),
                        TokenKind::StarEq => self.arena.alloc_val(Expr::Binary {
                            op: BinaryOp::Mul,
                            lhs,
                            rhs,
                            span,
                        }),
                        TokenKind::SlashEq => self.arena.alloc_val(Expr::Binary {
                            op: BinaryOp::Div,
                            lhs,
                            rhs,
                            span,
                        }),
                        _ => rhs,
                    };
                    lhs = self.arena.alloc_val(Expr::Assign { name, value, span });
                    continue;
                }
            }

            let Some((op, l_bp, r_bp)) = infix_binding_power(&self.peek().kind) else {
                break;
            };
            if l_bp < min_bp {
                break;
            }
            self.advance();
            let rhs = self.parse_expr(r_bp)?;
            let span = lhs.span().merge(rhs.span());
            lhs = self.arena.alloc_val(Expr::Binary { op, lhs, rhs, span });
        }

        Ok(lhs)
    }

    fn parse_dot_postfix(&mut self, lhs: &'a Expr<'a>) -> Result<&'a Expr<'a>, RhaiXError> {
        self.advance();
        let field_tok = self.peek().clone();
        let field = self.expect_ident()?;
        if self.peek().kind == TokenKind::LParen {
            self.advance();
            let mut args = Vec::new();
            while self.peek().kind != TokenKind::RParen {
                args.push(self.parse_expr(0)?);
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                } else {
                    break;
                }
            }
            let end = self.expect(&TokenKind::RParen)?.span;
            let span = lhs.span().merge(end);
            Ok(self.arena.alloc_val(Expr::MethodCall {
                target: lhs,
                method: field,
                args: self.arena.alloc_slice(&args),
                span,
            }))
        } else {
            let key = self.arena.alloc_val(Expr::Str(field, field_tok.span));
            let span = lhs.span().merge(field_tok.span);
            Ok(self.arena.alloc_val(Expr::Index {
                target: lhs,
                index: key,
                span,
            }))
        }
    }

    fn parse_prefix(&mut self) -> Result<&'a Expr<'a>, RhaiXError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Int(v) => {
                self.advance();
                Ok(self.arena.alloc_val(Expr::Int(v, tok.span)))
            }
            TokenKind::Float(v) => {
                self.advance();
                Ok(self.arena.alloc_val(Expr::Float(v, tok.span)))
            }
            TokenKind::True => {
                self.advance();
                Ok(self.arena.alloc_val(Expr::Bool(true, tok.span)))
            }
            TokenKind::False => {
                self.advance();
                Ok(self.arena.alloc_val(Expr::Bool(false, tok.span)))
            }
            TokenKind::Str(ref s) => {
                let s = self.arena.alloc_str_slice(s);
                self.advance();
                Ok(self.arena.alloc_val(Expr::Str(s, tok.span)))
            }
            TokenKind::Ident(ref name) => {
                let name = self.arena.alloc_str_slice(name);
                self.advance();
                if self.peek().kind == TokenKind::LParen {
                    self.advance();
                    let mut args = Vec::new();
                    while self.peek().kind != TokenKind::RParen {
                        args.push(self.parse_expr(0)?);
                        if self.peek().kind == TokenKind::Comma {
                            self.advance();
                        } else {
                            break;
                        }
                    }
                    let end = self.expect(&TokenKind::RParen)?.span;
                    Ok(self.arena.alloc_val(Expr::Call {
                        callee: name,
                        args: self.arena.alloc_slice(&args),
                        span: tok.span.merge(end),
                    }))
                } else {
                    Ok(self.arena.alloc_val(Expr::Ident(name, tok.span)))
                }
            }
            TokenKind::Minus | TokenKind::Bang => {
                self.advance();
                let op = if tok.kind == TokenKind::Minus {
                    UnaryOp::Neg
                } else {
                    UnaryOp::Not
                };
                let expr = self.parse_expr(11)?;
                let span = tok.span.merge(expr.span());
                Ok(self.arena.alloc_val(Expr::Unary { op, expr, span }))
            }
            TokenKind::LParen => {
                self.advance();
                if self.peek().kind == TokenKind::RParen {
                    let end = self.advance().span;
                    return Ok(self.arena.alloc_val(Expr::Unit(tok.span.merge(end))));
                }
                let inner = self.parse_expr(0)?;
                self.expect(&TokenKind::RParen)?;
                Ok(inner)
            }
            TokenKind::LBracket => self.parse_array_expr(),
            TokenKind::HashBrace => self.parse_map_expr(),
            TokenKind::LBrace => self.parse_block_expr(),
            TokenKind::If => self.parse_if_expr(),
            TokenKind::Switch => self.parse_switch_expr(),
            TokenKind::Pipe | TokenKind::OrOr => self.parse_closure_expr(),
            _ => Err(RhaiXError::Parse {
                span: tok.span,
                message: format!("unexpected token `{:?}` in expression", tok.kind),
            }),
        }
    }

    fn parse_array_expr(&mut self) -> Result<&'a Expr<'a>, RhaiXError> {
        let start = self.expect(&TokenKind::LBracket)?.span;
        let mut items = Vec::new();
        while self.peek().kind != TokenKind::RBracket {
            items.push(self.parse_expr(0)?);
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            } else {
                break;
            }
        }
        let end = self.expect(&TokenKind::RBracket)?.span;
        Ok(self.arena.alloc_val(Expr::Array {
            items: self.arena.alloc_slice(&items),
            span: start.merge(end),
        }))
    }

    fn parse_map_expr(&mut self) -> Result<&'a Expr<'a>, RhaiXError> {
        let start = self.expect(&TokenKind::HashBrace)?.span;
        let mut entries = Vec::new();
        while self.peek().kind != TokenKind::RBrace {
            let key: &'a str = match self.peek().kind.clone() {
                TokenKind::Ident(s) | TokenKind::Str(s) => {
                    self.advance();
                    self.arena.alloc_str_slice(&s)
                }
                other => {
                    return Err(RhaiXError::Parse {
                        span: self.peek().span,
                        message: format!("expected map key, found `{other:?}`"),
                    });
                }
            };
            self.expect(&TokenKind::Colon)?;
            let val = self.parse_expr(0)?;
            entries.push((key, val));
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            } else {
                break;
            }
        }
        let end = self.expect(&TokenKind::RBrace)?.span;
        Ok(self.arena.alloc_val(Expr::Map {
            entries: self.arena.alloc_slice(&entries),
            span: start.merge(end),
        }))
    }

    fn parse_block_expr(&mut self) -> Result<&'a Expr<'a>, RhaiXError> {
        let start = self.expect(&TokenKind::LBrace)?.span;
        let mut stmts = Vec::new();
        let mut tail = None;

        while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
            if matches!(
                self.peek().kind,
                TokenKind::Let
                    | TokenKind::Const
                    | TokenKind::While
                    | TokenKind::Loop
                    | TokenKind::For
                    | TokenKind::Break
                    | TokenKind::Continue
                    | TokenKind::Return
            ) {
                stmts.push(self.parse_stmt()?);
                continue;
            }
            let expr = self.parse_expr(0)?;
            if self.peek().kind == TokenKind::Semi {
                self.advance();
                stmts.push(Stmt::Expr(expr));
            } else if self.peek().kind == TokenKind::RBrace {
                tail = Some(expr);
            } else {
                stmts.push(Stmt::Expr(expr));
            }
        }

        let end = self.expect(&TokenKind::RBrace)?.span;
        Ok(self.arena.alloc_val(Expr::Block {
            stmts: self.arena.alloc_slice_iter(stmts),
            tail,
            span: start.merge(end),
        }))
    }

    fn parse_if_expr(&mut self) -> Result<&'a Expr<'a>, RhaiXError> {
        let start = self.expect(&TokenKind::If)?.span;
        let cond = self.parse_expr(0)?;
        let then_branch = self.parse_block_expr()?;
        let else_branch = if self.peek().kind == TokenKind::Else {
            self.advance();
            if self.peek().kind == TokenKind::If {
                Some(self.parse_if_expr()?)
            } else {
                Some(self.parse_block_expr()?)
            }
        } else {
            None
        };
        let end = else_branch.map_or_else(|| then_branch.span(), Expr::span);
        Ok(self.arena.alloc_val(Expr::If {
            cond,
            then_branch,
            else_branch,
            span: start.merge(end),
        }))
    }

    fn parse_switch_expr(&mut self) -> Result<&'a Expr<'a>, RhaiXError> {
        let start = self.expect(&TokenKind::Switch)?.span;
        let scrutinee = self.parse_expr(0)?;
        self.expect(&TokenKind::LBrace)?;
        let mut arms = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
            let pat = if matches!(&self.peek().kind, TokenKind::Ident(s) if s == "_") {
                self.advance();
                None
            } else {
                Some(self.parse_expr(0)?)
            };
            self.expect(&TokenKind::FatArrow)?;
            let body = self.parse_expr(0)?;
            arms.push((pat, body));
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            }
        }
        let end = self.expect(&TokenKind::RBrace)?.span;
        Ok(self.arena.alloc_val(Expr::Switch {
            scrutinee,
            arms: self.arena.alloc_slice(&arms),
            span: start.merge(end),
        }))
    }

    fn parse_closure_expr(&mut self) -> Result<&'a Expr<'a>, RhaiXError> {
        let tok = self.advance();
        let mut params = Vec::new();
        if tok.kind == TokenKind::Pipe {
            while self.peek().kind != TokenKind::Pipe {
                params.push(self.expect_ident()?);
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                } else {
                    break;
                }
            }
            self.expect(&TokenKind::Pipe)?;
        }
        let body = self.parse_expr(0)?;
        let span = tok.span.merge(body.span());
        Ok(self.arena.alloc_val(Expr::Closure {
            params: self.arena.alloc_slice(&params),
            body,
            span,
        }))
    }

    fn expect_ident(&mut self) -> Result<&'a str, RhaiXError> {
        let tok = self.peek().clone();
        if let TokenKind::Ident(name) = tok.kind {
            self.advance();
            Ok(self.arena.alloc_str_slice(&name))
        } else {
            Err(RhaiXError::Parse {
                span: tok.span,
                message: format!("expected identifier, found `{:?}`", tok.kind),
            })
        }
    }
}

const fn infix_binding_power(kind: &TokenKind) -> Option<(BinaryOp, u8, u8)> {
    match kind {
        TokenKind::OrOr => Some((BinaryOp::Or, 1, 2)),
        TokenKind::AndAnd => Some((BinaryOp::And, 3, 4)),
        TokenKind::EqEq => Some((BinaryOp::Eq, 5, 6)),
        TokenKind::BangEq => Some((BinaryOp::Ne, 5, 6)),
        TokenKind::Lt => Some((BinaryOp::Lt, 5, 6)),
        TokenKind::LtEq => Some((BinaryOp::Le, 5, 6)),
        TokenKind::Gt => Some((BinaryOp::Gt, 5, 6)),
        TokenKind::GtEq => Some((BinaryOp::Ge, 5, 6)),
        TokenKind::Plus => Some((BinaryOp::Add, 7, 8)),
        TokenKind::Minus => Some((BinaryOp::Sub, 7, 8)),
        TokenKind::Star => Some((BinaryOp::Mul, 9, 10)),
        TokenKind::Slash => Some((BinaryOp::Div, 9, 10)),
        TokenKind::Percent => Some((BinaryOp::Rem, 9, 10)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_functions_maps_and_precedence() -> Result<(), RhaiXError> {
        let arena = Bump::new();
        let prog = parse(
            &arena,
            r#"
            fn add_mul(a, b, c) { a + b * c }
            let cfg = #{ gap: 8, name: "ShakeWM" };
            add_mul(1, 2, 3)
            "#,
        )?;
        assert_eq!(prog.functions.len(), 1);
        assert_eq!(prog.functions[0].name, "add_mul");
        assert_eq!(prog.stmts.len(), 1);
        assert!(prog.tail.is_some());
        Ok(())
    }
}
