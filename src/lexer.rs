// SPDX-FileCopyrightText: 2026 RhaiX's Contributors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Handwritten, `memchr`-accelerated Rhai lexer.

use crate::error::RhaiXError;
use crate::span::Span;

/// Lexical token kinds produced by [`Lexer`].
#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    // Keywords
    /// `let`
    Let,
    /// `const`
    Const,
    /// `fn`
    Fn,
    /// `if`
    If,
    /// `else`
    Else,
    /// `while`
    While,
    /// `loop`
    Loop,
    /// `for`
    For,
    /// `in`
    In,
    /// `switch`
    Switch,
    /// `return`
    Return,
    /// `break`
    Break,
    /// `continue`
    Continue,
    /// `true`
    True,
    /// `false`
    False,

    // Literals & identifiers
    /// Signed 64-bit integer literal.
    Int(i64),
    /// 64-bit floating-point literal.
    Float(f64),
    /// Unescaped string literal.
    Str(String),
    /// Identifier.
    Ident(String),

    // Delimiters
    /// `(`
    LParen,
    /// `)`
    RParen,
    /// `{`
    LBrace,
    /// `}`
    RBrace,
    /// `[`
    LBracket,
    /// `]`
    RBracket,
    /// `#{` (Rhai object map literal)
    HashBrace,
    /// `,`
    Comma,
    /// `:`
    Colon,
    /// `;`
    Semi,
    /// `.`
    Dot,
    /// `..`
    DotDot,
    /// `..=`
    DotDotEq,
    /// `=>`
    FatArrow,
    /// `|`
    Pipe,

    // Operators
    /// `+`
    Plus,
    /// `-`
    Minus,
    /// `*`
    Star,
    /// `/`
    Slash,
    /// `%`
    Percent,
    /// `!`
    Bang,
    /// `=`
    Eq,
    /// `==`
    EqEq,
    /// `!=`
    BangEq,
    /// `<`
    Lt,
    /// `<=`
    LtEq,
    /// `>`
    Gt,
    /// `>=`
    GtEq,
    /// `&&`
    AndAnd,
    /// `||`
    OrOr,
    /// `+=`
    PlusEq,
    /// `-=`
    MinusEq,
    /// `*=`
    StarEq,
    /// `/=`
    SlashEq,

    /// End of input.
    Eof,
}

/// Token paired with its byte [`Span`].
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    /// Token variant and literal payload.
    pub kind: TokenKind,
    /// Source byte span.
    pub span: Span,
}

/// Zero-copy-scanning handwritten lexer for Rhai source text.
pub struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Lexer<'a> {
    /// Creates a new lexer over `src`.
    #[must_use]
    pub const fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    /// Tokenizes the entire source string into a `Vec<Token>` terminated by [`TokenKind::Eof`].
    ///
    /// # Errors
    ///
    /// Returns [`RhaiXError::Lex`] on unterminated strings/comments or invalid characters.
    pub fn tokenize(mut self) -> Result<Vec<Token>, RhaiXError> {
        let mut tokens = Vec::with_capacity(self.bytes.len() / 4 + 4);
        loop {
            self.skip_whitespace_and_comments()?;
            if self.peek() == Some(b'`') {
                self.lex_template_string(&mut tokens)?;
                continue;
            }
            let tok = self.next_token()?;
            let is_eof = tok.kind == TokenKind::Eof;
            tokens.push(tok);
            if is_eof {
                break;
            }
        }
        Ok(tokens)
    }

    fn lex_template_string(&mut self, out: &mut Vec<Token>) -> Result<(), RhaiXError> {
        let start = self.pos;
        self.pos += 1; // opening `` ` ``
        let mut lit = String::new();
        let mut emitted_any = false;
        let mut has_interp = false;
        let open_idx = out.len();

        while let Some(b) = self.peek() {
            if b == b'`' {
                self.pos += 1;
                let end_span = Span::new(start, self.pos);
                if !has_interp {
                    out.push(Token {
                        kind: TokenKind::Str(lit),
                        span: end_span,
                    });
                    return Ok(());
                }
                if !lit.is_empty() {
                    out.push(Token {
                        kind: TokenKind::Plus,
                        span: end_span,
                    });
                    out.push(Token {
                        kind: TokenKind::Str(lit),
                        span: end_span,
                    });
                }
                out.push(Token {
                    kind: TokenKind::RParen,
                    span: end_span,
                });
                return Ok(());
            }
            if b == b'\\' {
                self.pos += 1;
                let Some(esc) = self.peek() else { break };
                self.pos += 1;
                match esc {
                    b'n' => lit.push('\n'),
                    b'r' => lit.push('\r'),
                    b't' => lit.push('\t'),
                    b'\\' => lit.push('\\'),
                    b'`' => lit.push('`'),
                    b'$' => lit.push('$'),
                    other => lit.push(char::from(other)),
                }
                continue;
            }
            if b == b'$' && self.peek_next() == Some(b'{') {
                if !has_interp {
                    has_interp = true;
                    out.insert(
                        open_idx,
                        Token {
                            kind: TokenKind::LParen,
                            span: Span::new(start, start + 1),
                        },
                    );
                }
                let seg_span = Span::new(start, self.pos);
                if !lit.is_empty() || !emitted_any {
                    if emitted_any {
                        out.push(Token {
                            kind: TokenKind::Plus,
                            span: seg_span,
                        });
                    }
                    out.push(Token {
                        kind: TokenKind::Str(std::mem::take(&mut lit)),
                        span: seg_span,
                    });
                    emitted_any = true;
                }
                self.pos += 2; // `${`
                self.lex_template_interp(emitted_any, out)?;
                emitted_any = true;
                continue;
            }
            let ch = self.src[self.pos..].chars().next().unwrap_or('\0');
            lit.push(ch);
            self.pos += ch.len_utf8();
        }
        Err(RhaiXError::Lex {
            span: Span::new(start, self.bytes.len()),
            message: "unterminated template string literal".to_owned(),
        })
    }

    fn lex_template_interp(
        &mut self,
        emitted_any: bool,
        out: &mut Vec<Token>,
    ) -> Result<(), RhaiXError> {
        let expr_start = self.pos;
        let mut depth = 1usize;
        while let Some(eb) = self.peek() {
            if eb == b'{' {
                depth += 1;
            } else if eb == b'}' {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            self.pos += 1;
        }
        if depth != 0 {
            return Err(RhaiXError::Lex {
                span: Span::new(expr_start, self.bytes.len()),
                message: "unterminated `${...}` interpolation".to_owned(),
            });
        }
        let expr_src = &self.src[expr_start..self.pos];
        self.pos += 1; // closing `}`
        let mut sub_tokens = Self::new(expr_src).tokenize()?;
        if matches!(sub_tokens.last().map(|t| &t.kind), Some(TokenKind::Eof)) {
            sub_tokens.pop();
        }
        let interp_span = Span::new(expr_start, self.pos);
        if emitted_any {
            out.push(Token {
                kind: TokenKind::Plus,
                span: interp_span,
            });
        }
        out.push(Token {
            kind: TokenKind::LParen,
            span: interp_span,
        });
        for mut t in sub_tokens {
            t.span = Span::new(t.span.start + expr_start, t.span.end + expr_start);
            out.push(t);
        }
        out.push(Token {
            kind: TokenKind::RParen,
            span: interp_span,
        });
        Ok(())
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn peek_next(&self) -> Option<u8> {
        self.bytes.get(self.pos + 1).copied()
    }

    fn skip_whitespace_and_comments(&mut self) -> Result<(), RhaiXError> {
        loop {
            while let Some(b) = self.peek() {
                if b.is_ascii_whitespace() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.peek() == Some(b'/') && self.peek_next() == Some(b'/') {
                self.pos += 2;
                if let Some(nl) = memchr::memchr(b'\n', &self.bytes[self.pos..]) {
                    self.pos += nl + 1;
                } else {
                    self.pos = self.bytes.len();
                }
                continue;
            }
            if self.peek() == Some(b'/') && self.peek_next() == Some(b'*') {
                let start = self.pos;
                self.pos += 2;
                let mut closed = false;
                while self.pos + 1 < self.bytes.len() {
                    if self.bytes[self.pos] == b'*' && self.bytes[self.pos + 1] == b'/' {
                        self.pos += 2;
                        closed = true;
                        break;
                    }
                    self.pos += 1;
                }
                if !closed {
                    return Err(RhaiXError::Lex {
                        span: Span::new(start, self.bytes.len()),
                        message: "unterminated block comment".to_owned(),
                    });
                }
                continue;
            }
            break;
        }
        Ok(())
    }

    fn next_token(&mut self) -> Result<Token, RhaiXError> {
        self.skip_whitespace_and_comments()?;
        let start = self.pos;
        let Some(b) = self.peek() else {
            return Ok(Token {
                kind: TokenKind::Eof,
                span: Span::new(start, start),
            });
        };

        if b.is_ascii_digit() {
            return self.lex_number(start);
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            return Ok(self.lex_ident_or_keyword(start));
        }
        if b == b'"' {
            return self.lex_string(start);
        }

        self.lex_punct(start, b)
    }

    fn lex_number(&mut self, start: usize) -> Result<Token, RhaiXError> {
        if self.peek() == Some(b'0') && matches!(self.peek_next(), Some(b'x' | b'X')) {
            self.pos += 2;
            let hex_start = self.pos;
            while let Some(b) = self.peek() {
                if b.is_ascii_hexdigit() || b == b'_' {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            let raw = self.src[hex_start..self.pos].replace('_', "");
            let val = i64::from_str_radix(&raw, 16).map_err(|_| RhaiXError::Lex {
                span: Span::new(start, self.pos),
                message: format!(
                    "invalid hexadecimal integer `{}`",
                    &self.src[start..self.pos]
                ),
            })?;
            return Ok(Token {
                kind: TokenKind::Int(val),
                span: Span::new(start, self.pos),
            });
        }

        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || b == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }

        let mut is_float = false;
        if self.peek() == Some(b'.') && self.peek_next().is_some_and(|n| n.is_ascii_digit()) {
            is_float = true;
            self.pos += 1;
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() || b == b'_' {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }

        let raw = self.src[start..self.pos].replace('_', "");
        if is_float {
            let val = raw.parse::<f64>().map_err(|_| RhaiXError::Lex {
                span: Span::new(start, self.pos),
                message: format!("invalid float literal `{raw}`"),
            })?;
            Ok(Token {
                kind: TokenKind::Float(val),
                span: Span::new(start, self.pos),
            })
        } else {
            let val = raw.parse::<i64>().map_err(|_| RhaiXError::Lex {
                span: Span::new(start, self.pos),
                message: format!("invalid integer literal `{raw}`"),
            })?;
            Ok(Token {
                kind: TokenKind::Int(val),
                span: Span::new(start, self.pos),
            })
        }
    }

    fn lex_ident_or_keyword(&mut self, start: usize) -> Token {
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        let text = &self.src[start..self.pos];
        let kind = match text {
            "let" => TokenKind::Let,
            "const" => TokenKind::Const,
            "fn" => TokenKind::Fn,
            "if" => TokenKind::If,
            "else" => TokenKind::Else,
            "while" => TokenKind::While,
            "loop" => TokenKind::Loop,
            "for" => TokenKind::For,
            "in" => TokenKind::In,
            "switch" => TokenKind::Switch,
            "return" => TokenKind::Return,
            "break" => TokenKind::Break,
            "continue" => TokenKind::Continue,
            "true" => TokenKind::True,
            "false" => TokenKind::False,
            _ => TokenKind::Ident(text.to_owned()),
        };
        Token {
            kind,
            span: Span::new(start, self.pos),
        }
    }

    fn lex_string(&mut self, start: usize) -> Result<Token, RhaiXError> {
        self.pos += 1; // opening `"`
        let mut out = String::new();
        while let Some(offset) = memchr::memchr2(b'"', b'\\', &self.bytes[self.pos..]) {
            out.push_str(&self.src[self.pos..self.pos + offset]);
            self.pos += offset;
            if self.bytes[self.pos] == b'"' {
                self.pos += 1;
                return Ok(Token {
                    kind: TokenKind::Str(out),
                    span: Span::new(start, self.pos),
                });
            }
            // Escape sequence
            self.pos += 1;
            let Some(esc) = self.peek() else {
                break;
            };
            self.pos += 1;
            match esc {
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'\\' => out.push('\\'),
                b'"' => out.push('"'),
                b'0' => out.push('\0'),
                other => {
                    return Err(RhaiXError::Lex {
                        span: Span::new(self.pos - 2, self.pos),
                        message: format!("unknown escape sequence `\\{}`", char::from(other)),
                    });
                }
            }
        }
        Err(RhaiXError::Lex {
            span: Span::new(start, self.bytes.len()),
            message: "unterminated string literal".to_owned(),
        })
    }

    fn lex_punct(&mut self, start: usize, b: u8) -> Result<Token, RhaiXError> {
        self.pos += 1;
        let kind = match b {
            b'(' => TokenKind::LParen,
            b')' => TokenKind::RParen,
            b'{' => TokenKind::LBrace,
            b'}' => TokenKind::RBrace,
            b'[' => TokenKind::LBracket,
            b']' => TokenKind::RBracket,
            b',' => TokenKind::Comma,
            b':' => TokenKind::Colon,
            b';' => TokenKind::Semi,
            b'.' if self.peek() == Some(b'.') => {
                self.pos += 1;
                if self.peek() == Some(b'=') {
                    self.pos += 1;
                    TokenKind::DotDotEq
                } else {
                    TokenKind::DotDot
                }
            }
            b'.' => TokenKind::Dot,
            b'%' => TokenKind::Percent,
            b'#' if self.peek() == Some(b'{') => {
                self.pos += 1;
                TokenKind::HashBrace
            }
            b'+' if self.peek() == Some(b'=') => {
                self.pos += 1;
                TokenKind::PlusEq
            }
            b'+' => TokenKind::Plus,
            b'-' if self.peek() == Some(b'=') => {
                self.pos += 1;
                TokenKind::MinusEq
            }
            b'-' => TokenKind::Minus,
            b'*' if self.peek() == Some(b'=') => {
                self.pos += 1;
                TokenKind::StarEq
            }
            b'*' => TokenKind::Star,
            b'/' if self.peek() == Some(b'=') => {
                self.pos += 1;
                TokenKind::SlashEq
            }
            b'/' => TokenKind::Slash,
            b'=' if self.peek() == Some(b'=') => {
                self.pos += 1;
                TokenKind::EqEq
            }
            b'=' if self.peek() == Some(b'>') => {
                self.pos += 1;
                TokenKind::FatArrow
            }
            b'=' => TokenKind::Eq,
            b'!' if self.peek() == Some(b'=') => {
                self.pos += 1;
                TokenKind::BangEq
            }
            b'!' => TokenKind::Bang,
            b'<' if self.peek() == Some(b'=') => {
                self.pos += 1;
                TokenKind::LtEq
            }
            b'<' => TokenKind::Lt,
            b'>' if self.peek() == Some(b'=') => {
                self.pos += 1;
                TokenKind::GtEq
            }
            b'>' => TokenKind::Gt,
            b'&' if self.peek() == Some(b'&') => {
                self.pos += 1;
                TokenKind::AndAnd
            }
            b'|' if self.peek() == Some(b'|') => {
                self.pos += 1;
                TokenKind::OrOr
            }
            b'|' => TokenKind::Pipe,
            other => {
                return Err(RhaiXError::Lex {
                    span: Span::new(start, self.pos),
                    message: format!("unexpected character `{}`", char::from(other)),
                });
            }
        };
        Ok(Token {
            kind,
            span: Span::new(start, self.pos),
        })
    }
}
