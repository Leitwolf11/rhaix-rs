// SPDX-FileCopyrightText: 2026 RhaiX's Contributors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Compiles `bumpalo`-allocated Rhai ASTs into 32/64-bit register VM bytecode.

use rustc_hash::FxHashMap;

use crate::ast::{BinaryOp, Expr, FnDef, Program, Stmt, UnaryOp};
use crate::bytecode::{Instruction, Opcode};
use crate::error::RhaiXError;
use crate::span::Span;

/// Constant pool entry stored alongside a compiled bytecode chunk.
#[derive(Debug, Clone, PartialEq)]
pub enum ConstValue {
    /// 64-bit signed integer.
    Int(i64),
    /// 64-bit floating-point number.
    Float(f64),
    /// UTF-8 string literal.
    Str(String),
}

/// Compiled bytecode for a single function or top-level script entry point.
#[derive(Debug, Clone)]
pub struct Chunk {
    /// Function name (`"<main>"` for top-level script).
    pub name: String,
    /// Number of positional parameters (occupying registers `0..param_count`).
    pub param_count: u16,
    /// Peak register count required by this chunk.
    pub max_regs: u16,
    /// Word-addressed 32-bit / 64-bit instruction stream.
    pub code: Vec<u32>,
    /// Constant pool referenced by `LoadConst`.
    pub constants: Vec<ConstValue>,
}

/// Complete compiled Rhai module ready for Tier-0 VM execution and Tier-1 JIT compilation.
#[derive(Debug, Clone)]
pub struct CompiledModule {
    /// Compiled user-defined functions.
    pub functions: Vec<Chunk>,
    /// Lookup from function name to index inside `functions`.
    pub fn_indices: FxHashMap<String, u16>,
    /// Top-level script entry chunk.
    pub entry: Chunk,
}

/// External host environment visible during compilation (registered native functions & scope globals).
#[derive(Debug, Clone, Default)]
pub struct CompileEnv<'a> {
    /// Registered host function name → native index.
    pub natives: Option<&'a FxHashMap<String, u16>>,
    /// Scope variable name → `(slot_index, is_const)`.
    pub globals: Option<&'a FxHashMap<String, (u32, bool)>>,
}

/// Compiles a parsed [`Program`] into a [`CompiledModule`].
///
/// # Errors
///
/// Returns [`RhaiXError::Compile`] or [`RhaiXError::Bytecode`] on undefined variables/functions
/// or register overflow.
pub fn compile(program: &Program<'_>) -> Result<CompiledModule, RhaiXError> {
    compile_with_env(program, &CompileEnv::default())
}

/// Compiles a parsed [`Program`] with host native function and [`crate::Scope`] bindings.
///
/// # Errors
///
/// Returns [`RhaiXError::Compile`] or [`RhaiXError::Bytecode`] on undefined variables/functions,
/// attempts to assign to a constant, or register overflow.
pub fn compile_with_env(
    program: &Program<'_>,
    env: &CompileEnv<'_>,
) -> Result<CompiledModule, RhaiXError> {
    let mut fn_indices = FxHashMap::default();
    for (idx, f) in program.functions.iter().enumerate() {
        let fn_id = u16::try_from(idx).map_err(|_| RhaiXError::Compile {
            span: f.span,
            message: "too many functions in module".to_owned(),
        })?;
        fn_indices.insert(f.name.to_owned(), fn_id);
    }

    let mut functions = Vec::with_capacity(program.functions.len());
    for f in program.functions {
        functions.push(compile_function(f, &fn_indices, env)?);
    }

    let mut builder = FnBuilder::new("<main>", 0, &fn_indices, env);
    for stmt in program.stmts {
        builder.compile_stmt(stmt)?;
    }
    let ret_reg = if let Some(tail) = program.tail {
        builder.compile_expr(tail)?
    } else {
        let r = builder.alloc_reg()?;
        builder.emit(Instruction::abc(Opcode::LoadPrim, r, 0, 0))?;
        r
    };
    builder.emit(Instruction::abc(Opcode::Ret, ret_reg, 0, 0))?;
    let entry = builder.finish();

    Ok(CompiledModule {
        functions,
        fn_indices,
        entry,
    })
}

fn compile_function(
    def: &FnDef<'_>,
    fn_indices: &FxHashMap<String, u16>,
    env: &CompileEnv<'_>,
) -> Result<Chunk, RhaiXError> {
    let param_count = u16::try_from(def.params.len()).map_err(|_| RhaiXError::Compile {
        span: def.span,
        message: "too many function parameters".to_owned(),
    })?;
    let mut builder = FnBuilder::new(def.name, param_count, fn_indices, env);
    for &param in def.params {
        let reg = builder.alloc_reg()?;
        builder.locals.insert(param.to_owned(), reg);
    }
    let ret_reg = builder.compile_expr(def.body)?;
    builder.emit(Instruction::abc(Opcode::Ret, ret_reg, 0, 0))?;
    Ok(builder.finish())
}

struct FnBuilder<'m> {
    name: String,
    param_count: u16,
    next_reg: u16,
    max_regs: u16,
    code: Vec<u32>,
    constants: Vec<ConstValue>,
    locals: FxHashMap<String, u16>,
    fn_indices: &'m FxHashMap<String, u16>,
    env: &'m CompileEnv<'m>,
}

impl<'m> FnBuilder<'m> {
    fn new(
        name: &str,
        param_count: u16,
        fn_indices: &'m FxHashMap<String, u16>,
        env: &'m CompileEnv<'m>,
    ) -> Self {
        Self {
            name: name.to_owned(),
            param_count,
            next_reg: 0,
            max_regs: 0,
            code: Vec::new(),
            constants: Vec::new(),
            locals: FxHashMap::default(),
            fn_indices,
            env,
        }
    }

    fn finish(self) -> Chunk {
        Chunk {
            name: self.name,
            param_count: self.param_count,
            max_regs: self.max_regs.max(self.param_count).max(1),
            code: self.code,
            constants: self.constants,
        }
    }

    fn alloc_reg(&mut self) -> Result<u16, RhaiXError> {
        let reg = self.next_reg;
        self.next_reg = self
            .next_reg
            .checked_add(1)
            .ok_or_else(|| RhaiXError::Compile {
                span: Span::default(),
                message: "register limit exceeded".to_owned(),
            })?;
        self.max_regs = self.max_regs.max(self.next_reg);
        Ok(reg)
    }

    fn add_const(&mut self, c: ConstValue) -> u32 {
        let idx = u32::try_from(self.constants.len()).unwrap_or(u32::MAX);
        self.constants.push(c);
        idx
    }

    fn emit(&mut self, inst: Instruction) -> Result<(), RhaiXError> {
        inst.encode_into(&mut self.code)
    }

    fn emit_jump_placeholder(&mut self, opcode: Opcode, reg_a: u16) -> Result<usize, RhaiXError> {
        let pos = self.code.len();
        // Reserve a single 32-bit word (14-bit signed jump offset).
        self.emit(Instruction::asbx(opcode, reg_a, 0))?;
        Ok(pos)
    }

    fn patch_jump(&mut self, pos: usize, opcode: Opcode, reg_a: u16) -> Result<(), RhaiXError> {
        let target = self.code.len();
        let delta = i32::try_from(target)
            .unwrap_or(0)
            .saturating_sub(i32::try_from(pos + 1).unwrap_or(0));
        let mut patched = Vec::with_capacity(1);
        Instruction::asbx(opcode, reg_a, delta).encode_into(&mut patched)?;
        if patched.len() != 1 {
            return Err(RhaiXError::Bytecode {
                message: "jump offset exceeded 14-bit base jump placeholder".to_owned(),
            });
        }
        self.code[pos] = patched[0];
        Ok(())
    }

    fn compile_stmt(&mut self, stmt: &Stmt<'_>) -> Result<(), RhaiXError> {
        match stmt {
            Stmt::Let { name, value, .. } => {
                let val_reg = self.compile_expr(value)?;
                let slot_reg = self.alloc_reg()?;
                self.emit(Instruction::abc(Opcode::Move, slot_reg, val_reg, 0))?;
                self.locals.insert((*name).to_owned(), slot_reg);
            }
            Stmt::While { cond, body, .. } => {
                let loop_start = self.code.len();
                let cond_reg = self.compile_expr(cond)?;
                let exit_jmp = self.emit_jump_placeholder(Opcode::JmpIfFalse, cond_reg)?;
                let _ = self.compile_expr(body)?;
                let back_offset = i32::try_from(loop_start)
                    .unwrap_or(0)
                    .saturating_sub(i32::try_from(self.code.len() + 1).unwrap_or(0));
                self.emit(Instruction::asbx(Opcode::Jmp, 0, back_offset))?;
                self.patch_jump(exit_jmp, Opcode::JmpIfFalse, cond_reg)?;
            }
            Stmt::Return { value, .. } => {
                let r = if let Some(expr) = value {
                    self.compile_expr(expr)?
                } else {
                    let u = self.alloc_reg()?;
                    self.emit(Instruction::abc(Opcode::LoadPrim, u, 0, 0))?;
                    u
                };
                self.emit(Instruction::abc(Opcode::Ret, r, 0, 0))?;
            }
            Stmt::Expr(expr) => {
                let _ = self.compile_expr(expr)?;
            }
        }
        Ok(())
    }

    fn compile_expr(&mut self, expr: &Expr<'_>) -> Result<u16, RhaiXError> {
        match expr {
            Expr::Unit(_) => {
                let dst = self.alloc_reg()?;
                self.emit(Instruction::abc(Opcode::LoadPrim, dst, 0, 0))?;
                Ok(dst)
            }
            Expr::Bool(b, _) => {
                let dst = self.alloc_reg()?;
                self.emit(Instruction::abc(
                    Opcode::LoadPrim,
                    dst,
                    if *b { 2 } else { 1 },
                    0,
                ))?;
                Ok(dst)
            }
            Expr::Int(n, _) => {
                let dst = self.alloc_reg()?;
                if (-8192..=8191).contains(n) {
                    #[expect(clippy::cast_possible_truncation)]
                    self.emit(Instruction::asbx(Opcode::LoadInt, dst, *n as i32))?;
                } else {
                    let cid = self.add_const(ConstValue::Int(*n));
                    self.emit(Instruction::abx(Opcode::LoadConst, dst, cid))?;
                }
                Ok(dst)
            }
            Expr::Float(f, _) => {
                let dst = self.alloc_reg()?;
                let cid = self.add_const(ConstValue::Float(*f));
                self.emit(Instruction::abx(Opcode::LoadConst, dst, cid))?;
                Ok(dst)
            }
            Expr::Str(s, _) => {
                let dst = self.alloc_reg()?;
                let cid = self.add_const(ConstValue::Str((*s).to_owned()));
                self.emit(Instruction::abx(Opcode::LoadConst, dst, cid))?;
                Ok(dst)
            }
            Expr::Ident(name, span) => {
                if let Some(&reg) = self.locals.get(*name) {
                    return Ok(reg);
                }
                if let Some(&(slot, _)) = self.env.globals.and_then(|g| g.get(*name)) {
                    let dst = self.alloc_reg()?;
                    self.emit(Instruction::abx(Opcode::LoadGlobal, dst, slot))?;
                    return Ok(dst);
                }
                Err(RhaiXError::Compile {
                    span: *span,
                    message: format!("undefined variable `{name}`"),
                })
            }
            Expr::Unary { op, expr, .. } => {
                let src = self.compile_expr(expr)?;
                let dst = self.alloc_reg()?;
                let opcode = match op {
                    UnaryOp::Neg => Opcode::Neg,
                    UnaryOp::Not => Opcode::Not,
                };
                self.emit(Instruction::abc(opcode, dst, src, 0))?;
                Ok(dst)
            }
            Expr::Binary { op, lhs, rhs, .. } => self.compile_binary(*op, lhs, rhs),
            Expr::Assign { name, value, span } => {
                let val_reg = self.compile_expr(value)?;
                if let Some(&slot_reg) = self.locals.get(*name) {
                    self.emit(Instruction::abc(Opcode::Move, slot_reg, val_reg, 0))?;
                    return Ok(slot_reg);
                }
                if let Some(&(slot, is_const)) = self.env.globals.and_then(|g| g.get(*name)) {
                    if is_const {
                        return Err(RhaiXError::Compile {
                            span: *span,
                            message: format!("cannot assign to constant `{name}`"),
                        });
                    }
                    self.emit(Instruction::abx(Opcode::StoreGlobal, val_reg, slot))?;
                    return Ok(val_reg);
                }
                Err(RhaiXError::Compile {
                    span: *span,
                    message: format!("cannot assign to undefined variable `{name}`"),
                })
            }
            Expr::Call { callee, args, span } => self.compile_call(callee, args, *span),
            Expr::Array { items, .. } => self.compile_array(items),
            Expr::Map { entries, .. } => self.compile_map(entries),
            Expr::Index { target, index, .. } => {
                let t = self.compile_expr(target)?;
                let i = self.compile_expr(index)?;
                let dst = self.alloc_reg()?;
                self.emit(Instruction::abc(Opcode::GetIndex, dst, t, i))?;
                Ok(dst)
            }
            Expr::Block { stmts, tail, .. } => {
                for s in *stmts {
                    self.compile_stmt(s)?;
                }
                if let Some(t) = tail {
                    self.compile_expr(t)
                } else {
                    let dst = self.alloc_reg()?;
                    self.emit(Instruction::abc(Opcode::LoadPrim, dst, 0, 0))?;
                    Ok(dst)
                }
            }
            Expr::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => self.compile_if(cond, then_branch, *else_branch),
        }
    }

    fn compile_array(&mut self, items: &[&Expr<'_>]) -> Result<u16, RhaiXError> {
        let dst = self.alloc_reg()?;
        let mut regs = Vec::with_capacity(items.len());
        for item in items {
            regs.push(self.compile_expr(item)?);
        }
        let base = self.next_reg;
        for r in regs {
            let slot = self.alloc_reg()?;
            self.emit(Instruction::abc(Opcode::Move, slot, r, 0))?;
        }
        let count = u16::try_from(items.len()).unwrap_or(u16::MAX);
        self.emit(Instruction::abc(Opcode::NewArray, dst, base, count))?;
        Ok(dst)
    }

    fn compile_map(&mut self, entries: &[(&str, &Expr<'_>)]) -> Result<u16, RhaiXError> {
        let dst = self.alloc_reg()?;
        let mut pairs = Vec::with_capacity(entries.len());
        for (k, v) in entries {
            let kr = self.alloc_reg()?;
            let cid = self.add_const(ConstValue::Str((*k).to_owned()));
            self.emit(Instruction::abx(Opcode::LoadConst, kr, cid))?;
            let vr = self.compile_expr(v)?;
            pairs.push((kr, vr));
        }
        let base = self.next_reg;
        for (kr, vr) in pairs {
            let s1 = self.alloc_reg()?;
            self.emit(Instruction::abc(Opcode::Move, s1, kr, 0))?;
            let s2 = self.alloc_reg()?;
            self.emit(Instruction::abc(Opcode::Move, s2, vr, 0))?;
        }
        let count = u16::try_from(entries.len()).unwrap_or(u16::MAX);
        self.emit(Instruction::abc(Opcode::NewMap, dst, base, count))?;
        Ok(dst)
    }

    fn compile_if(
        &mut self,
        cond: &Expr<'_>,
        then_branch: &Expr<'_>,
        else_branch: Option<&Expr<'_>>,
    ) -> Result<u16, RhaiXError> {
        let dst = self.alloc_reg()?;
        let cond_reg = self.compile_expr(cond)?;
        let else_jmp = self.emit_jump_placeholder(Opcode::JmpIfFalse, cond_reg)?;
        let then_reg = self.compile_expr(then_branch)?;
        self.emit(Instruction::abc(Opcode::Move, dst, then_reg, 0))?;
        let end_jmp = self.emit_jump_placeholder(Opcode::Jmp, 0)?;
        self.patch_jump(else_jmp, Opcode::JmpIfFalse, cond_reg)?;
        if let Some(eb) = else_branch {
            let else_reg = self.compile_expr(eb)?;
            self.emit(Instruction::abc(Opcode::Move, dst, else_reg, 0))?;
        } else {
            self.emit(Instruction::abc(Opcode::LoadPrim, dst, 0, 0))?;
        }
        self.patch_jump(end_jmp, Opcode::Jmp, 0)?;
        Ok(dst)
    }

    fn compile_binary(
        &mut self,
        op: BinaryOp,
        lhs: &Expr<'_>,
        rhs: &Expr<'_>,
    ) -> Result<u16, RhaiXError> {
        let l = self.compile_expr(lhs)?;
        let r = self.compile_expr(rhs)?;
        let dst = self.alloc_reg()?;
        let opcode = match op {
            BinaryOp::Add => Opcode::Add,
            BinaryOp::Sub => Opcode::Sub,
            BinaryOp::Mul => Opcode::Mul,
            BinaryOp::Div => Opcode::Div,
            BinaryOp::Rem => Opcode::Rem,
            BinaryOp::Eq => Opcode::Eq,
            BinaryOp::Ne => Opcode::Ne,
            BinaryOp::Lt => Opcode::Lt,
            BinaryOp::Le => Opcode::Le,
            BinaryOp::Gt => Opcode::Gt,
            BinaryOp::Ge => Opcode::Ge,
            BinaryOp::And => {
                let jmp = self.emit_jump_placeholder(Opcode::JmpIfFalse, l)?;
                self.emit(Instruction::abc(Opcode::Move, dst, r, 0))?;
                let end = self.emit_jump_placeholder(Opcode::Jmp, 0)?;
                self.patch_jump(jmp, Opcode::JmpIfFalse, l)?;
                self.emit(Instruction::abc(Opcode::Move, dst, l, 0))?;
                self.patch_jump(end, Opcode::Jmp, 0)?;
                return Ok(dst);
            }
            BinaryOp::Or => {
                let jmp = self.emit_jump_placeholder(Opcode::JmpIfTrue, l)?;
                self.emit(Instruction::abc(Opcode::Move, dst, r, 0))?;
                let end = self.emit_jump_placeholder(Opcode::Jmp, 0)?;
                self.patch_jump(jmp, Opcode::JmpIfTrue, l)?;
                self.emit(Instruction::abc(Opcode::Move, dst, l, 0))?;
                self.patch_jump(end, Opcode::Jmp, 0)?;
                return Ok(dst);
            }
        };
        self.emit(Instruction::abc(opcode, dst, l, r))?;
        Ok(dst)
    }

    fn compile_call(
        &mut self,
        callee: &str,
        args: &[&Expr<'_>],
        span: Span,
    ) -> Result<u16, RhaiXError> {
        let (opcode, fn_id) = if let Some(&id) = self.fn_indices.get(callee) {
            (Opcode::Call, id)
        } else if let Some(&id) = self.env.natives.and_then(|n| n.get(callee)) {
            (Opcode::CallNative, id)
        } else {
            return Err(RhaiXError::Compile {
                span,
                message: format!("undefined function `{callee}`"),
            });
        };
        let mut arg_regs = Vec::with_capacity(args.len());
        for arg in args {
            arg_regs.push(self.compile_expr(arg)?);
        }
        let call_base = self.alloc_reg()?;
        for ar in arg_regs {
            let slot = self.alloc_reg()?;
            self.emit(Instruction::abc(Opcode::Move, slot, ar, 0))?;
        }
        let arg_count = u16::try_from(args.len()).unwrap_or(u16::MAX);
        self.emit(Instruction::abc(opcode, call_base, fn_id, arg_count))?;
        Ok(call_base)
    }
}
