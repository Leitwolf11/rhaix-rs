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

impl Chunk {
    /// Formats a deterministic human-readable disassembly of this bytecode chunk.
    #[must_use]
    pub fn disassemble(&self) -> String {
        use std::fmt::Write as _;

        let mut out = String::new();
        let _ = writeln!(
            out,
            "fn {} (params={}, max_regs={}, words={})",
            self.name,
            self.param_count,
            self.max_regs,
            self.code.len()
        );
        let mut pc = 0usize;
        while pc < self.code.len() {
            let start = pc;
            let Ok(inst) = Instruction::decode(&self.code, &mut pc) else {
                let _ = writeln!(out, "  {start:04}: <invalid>");
                break;
            };
            let width = (pc - start) * 32;
            let op_name = Opcode::from_u16(inst.opcode)
                .map_or_else(|| format!("Op({})", inst.opcode), |o| format!("{o:?}"));
            let _ = match Opcode::from_u16(inst.opcode) {
                Some(Opcode::LoadInt | Opcode::Jmp | Opcode::JmpIfFalse | Opcode::JmpIfTrue) => {
                    writeln!(
                        out,
                        "  {start:04} [{width}b]: {op_name:<12} r{}, sbx={}",
                        inst.a,
                        inst.sbx()
                    )
                }
                Some(Opcode::LoadConst | Opcode::LoadGlobal | Opcode::StoreGlobal) => {
                    writeln!(
                        out,
                        "  {start:04} [{width}b]: {op_name:<12} r{}, bx={}",
                        inst.a,
                        inst.bx()
                    )
                }
                _ => writeln!(
                    out,
                    "  {start:04} [{width}b]: {op_name:<12} r{}, {}, {}",
                    inst.a, inst.b, inst.c
                ),
            };
        }
        out
    }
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
    let mut closure_chunks = Vec::new();
    let base_fn_count = program.functions.len();
    for f in program.functions {
        functions.push(compile_function(
            f,
            &fn_indices,
            env,
            base_fn_count,
            &mut closure_chunks,
        )?);
    }

    let mut builder = FnBuilder::new(
        "<main>",
        0,
        &fn_indices,
        env,
        base_fn_count,
        &mut closure_chunks,
    );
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
    functions.extend(closure_chunks);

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
    base_fn_count: usize,
    closure_chunks: &mut Vec<Chunk>,
) -> Result<Chunk, RhaiXError> {
    let param_count = u16::try_from(def.params.len()).map_err(|_| RhaiXError::Compile {
        span: def.span,
        message: "too many function parameters".to_owned(),
    })?;
    let mut builder = FnBuilder::new(
        def.name,
        param_count,
        fn_indices,
        env,
        base_fn_count,
        closure_chunks,
    );
    for &param in def.params {
        let reg = builder.alloc_reg()?;
        builder.locals.insert(
            param.to_owned(),
            LocalSlot {
                reg,
                is_const: false,
                is_shared: false,
            },
        );
    }
    let ret_reg = builder.compile_expr(def.body)?;
    builder.emit(Instruction::abc(Opcode::Ret, ret_reg, 0, 0))?;
    Ok(builder.finish())
}

#[derive(Debug, Clone, Copy)]
struct LocalSlot {
    reg: u16,
    is_const: bool,
    is_shared: bool,
}

#[derive(Debug, Default)]
struct LoopContext {
    continue_jmps: Vec<usize>,
    break_jmps: Vec<usize>,
}

struct FnBuilder<'m> {
    name: String,
    param_count: u16,
    next_reg: u16,
    max_regs: u16,
    code: Vec<u32>,
    constants: Vec<ConstValue>,
    locals: FxHashMap<String, LocalSlot>,
    fn_indices: &'m FxHashMap<String, u16>,
    env: &'m CompileEnv<'m>,
    base_fn_count: usize,
    closure_chunks: &'m mut Vec<Chunk>,
    loop_stack: Vec<LoopContext>,
}

impl<'m> FnBuilder<'m> {
    fn new(
        name: &str,
        param_count: u16,
        fn_indices: &'m FxHashMap<String, u16>,
        env: &'m CompileEnv<'m>,
        base_fn_count: usize,
        closure_chunks: &'m mut Vec<Chunk>,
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
            base_fn_count,
            closure_chunks,
            loop_stack: Vec::new(),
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
        self.patch_jump_to(pos, target, opcode, reg_a)
    }

    fn patch_jump_to(
        &mut self,
        pos: usize,
        target: usize,
        opcode: Opcode,
        reg_a: u16,
    ) -> Result<(), RhaiXError> {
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

    fn finish_loop_ctx(
        &mut self,
        continue_target: usize,
        break_target: usize,
    ) -> Result<(), RhaiXError> {
        if let Some(ctx) = self.loop_stack.pop() {
            for pos in ctx.continue_jmps {
                self.patch_jump_to(pos, continue_target, Opcode::Jmp, 0)?;
            }
            for pos in ctx.break_jmps {
                self.patch_jump_to(pos, break_target, Opcode::Jmp, 0)?;
            }
        }
        Ok(())
    }

    fn compile_stmt(&mut self, stmt: &Stmt<'_>) -> Result<(), RhaiXError> {
        match stmt {
            Stmt::Let {
                name,
                is_const,
                value,
                ..
            } => {
                let val_reg = self.compile_expr(value)?;
                let slot_reg = self.alloc_reg()?;
                self.emit(Instruction::abc(Opcode::Move, slot_reg, val_reg, 0))?;
                self.locals.insert(
                    (*name).to_owned(),
                    LocalSlot {
                        reg: slot_reg,
                        is_const: *is_const,
                        is_shared: false,
                    },
                );
            }
            Stmt::While { cond, body, .. } => {
                let loop_start = self.code.len();
                let cond_reg = self.compile_expr(cond)?;
                let exit_jmp = self.emit_jump_placeholder(Opcode::JmpIfFalse, cond_reg)?;
                self.loop_stack.push(LoopContext::default());
                let _ = self.compile_expr(body)?;
                let back_offset = i32::try_from(loop_start)
                    .unwrap_or(0)
                    .saturating_sub(i32::try_from(self.code.len() + 1).unwrap_or(0));
                self.emit(Instruction::asbx(Opcode::Jmp, 0, back_offset))?;
                let loop_end = self.code.len();
                self.patch_jump(exit_jmp, Opcode::JmpIfFalse, cond_reg)?;
                self.finish_loop_ctx(loop_start, loop_end)?;
            }
            Stmt::Loop { body, .. } => {
                let loop_start = self.code.len();
                self.loop_stack.push(LoopContext::default());
                let _ = self.compile_expr(body)?;
                let back_offset = i32::try_from(loop_start)
                    .unwrap_or(0)
                    .saturating_sub(i32::try_from(self.code.len() + 1).unwrap_or(0));
                self.emit(Instruction::asbx(Opcode::Jmp, 0, back_offset))?;
                let loop_end = self.code.len();
                self.finish_loop_ctx(loop_start, loop_end)?;
            }
            Stmt::For {
                var, iter, body, ..
            } => self.compile_for(var, iter, body)?,
            Stmt::Break { span } => {
                if self.loop_stack.is_empty() {
                    return Err(RhaiXError::Compile {
                        span: *span,
                        message: "`break` used outside of a loop".to_owned(),
                    });
                }
                let jmp = self.emit_jump_placeholder(Opcode::Jmp, 0)?;
                if let Some(ctx) = self.loop_stack.last_mut() {
                    ctx.break_jmps.push(jmp);
                }
            }
            Stmt::Continue { span } => {
                if self.loop_stack.is_empty() {
                    return Err(RhaiXError::Compile {
                        span: *span,
                        message: "`continue` used outside of a loop".to_owned(),
                    });
                }
                let jmp = self.emit_jump_placeholder(Opcode::Jmp, 0)?;
                if let Some(ctx) = self.loop_stack.last_mut() {
                    ctx.continue_jmps.push(jmp);
                }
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
                if let Some(&slot) = self.locals.get(*name) {
                    if slot.is_shared {
                        let dst = self.alloc_reg()?;
                        self.emit(Instruction::abc(Opcode::LoadShared, dst, slot.reg, 0))?;
                        return Ok(dst);
                    }
                    return Ok(slot.reg);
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
            Expr::Assign { name, value, span } => self.compile_assign(name, value, *span),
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
            Expr::Range { span, .. } => Err(RhaiXError::Compile {
                span: *span,
                message: "standalone range expressions are only supported in `for..in` loops"
                    .to_owned(),
            }),
            Expr::Switch {
                scrutinee, arms, ..
            } => self.compile_switch(scrutinee, arms),
            Expr::MethodCall {
                target,
                method,
                args,
                ..
            } => self.compile_method_call(target, method, args),
            Expr::Closure { params, body, span } => self.compile_closure(params, body, *span),
            Expr::SetIndex {
                target,
                index,
                value,
                span,
            } => self.compile_set_index(target, index, value, *span),
        }
    }

    fn compile_assign(
        &mut self,
        name: &str,
        value: &Expr<'_>,
        span: Span,
    ) -> Result<u16, RhaiXError> {
        let val_reg = self.compile_expr(value)?;
        if let Some(&slot) = self.locals.get(name) {
            if slot.is_const {
                return Err(RhaiXError::Compile {
                    span,
                    message: format!("cannot assign to constant `{name}`"),
                });
            }
            if slot.is_shared {
                self.emit(Instruction::abc(Opcode::StoreShared, slot.reg, val_reg, 0))?;
                return Ok(val_reg);
            }
            self.emit(Instruction::abc(Opcode::Move, slot.reg, val_reg, 0))?;
            return Ok(slot.reg);
        }
        if let Some(&(slot, is_const)) = self.env.globals.and_then(|g| g.get(name)) {
            if is_const {
                return Err(RhaiXError::Compile {
                    span,
                    message: format!("cannot assign to constant `{name}`"),
                });
            }
            self.emit(Instruction::abx(Opcode::StoreGlobal, val_reg, slot))?;
            return Ok(val_reg);
        }
        Err(RhaiXError::Compile {
            span,
            message: format!("cannot assign to undefined variable `{name}`"),
        })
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

    fn compile_for(
        &mut self,
        var: &str,
        iter: &Expr<'_>,
        body: &Expr<'_>,
    ) -> Result<(), RhaiXError> {
        let prev = self.locals.get(var).copied();
        if let Expr::Range {
            start,
            end,
            inclusive,
            ..
        } = iter
        {
            let start_reg = self.compile_expr(start)?;
            let end_reg = self.compile_expr(end)?;
            let cur_reg = self.alloc_reg()?;
            self.emit(Instruction::abc(Opcode::Move, cur_reg, start_reg, 0))?;
            let one_reg = self.alloc_reg()?;
            self.emit(Instruction::asbx(Opcode::LoadInt, one_reg, 1))?;
            let cond_reg = self.alloc_reg()?;
            let cmp_op = if *inclusive { Opcode::Le } else { Opcode::Lt };

            let loop_start = self.code.len();
            self.emit(Instruction::abc(cmp_op, cond_reg, cur_reg, end_reg))?;
            let exit_jmp = self.emit_jump_placeholder(Opcode::JmpIfFalse, cond_reg)?;
            self.locals.insert(
                var.to_owned(),
                LocalSlot {
                    reg: cur_reg,
                    is_const: false,
                    is_shared: false,
                },
            );
            self.loop_stack.push(LoopContext::default());
            let _ = self.compile_expr(body)?;
            let continue_target = self.code.len();
            self.emit(Instruction::abc(Opcode::Add, cur_reg, cur_reg, one_reg))?;
            let back = i32::try_from(loop_start)
                .unwrap_or(0)
                .saturating_sub(i32::try_from(self.code.len() + 1).unwrap_or(0));
            self.emit(Instruction::asbx(Opcode::Jmp, 0, back))?;
            let loop_end = self.code.len();
            self.patch_jump(exit_jmp, Opcode::JmpIfFalse, cond_reg)?;
            self.finish_loop_ctx(continue_target, loop_end)?;
        } else {
            let arr_reg = self.compile_expr(iter)?;
            let len_reg = self.alloc_reg()?;
            self.emit(Instruction::abc(Opcode::Len, len_reg, arr_reg, 0))?;
            let idx_reg = self.alloc_reg()?;
            self.emit(Instruction::asbx(Opcode::LoadInt, idx_reg, 0))?;
            let one_reg = self.alloc_reg()?;
            self.emit(Instruction::asbx(Opcode::LoadInt, one_reg, 1))?;
            let cond_reg = self.alloc_reg()?;
            let item_reg = self.alloc_reg()?;

            let loop_start = self.code.len();
            self.emit(Instruction::abc(Opcode::Lt, cond_reg, idx_reg, len_reg))?;
            let exit_jmp = self.emit_jump_placeholder(Opcode::JmpIfFalse, cond_reg)?;
            self.emit(Instruction::abc(
                Opcode::GetIndex,
                item_reg,
                arr_reg,
                idx_reg,
            ))?;
            self.locals.insert(
                var.to_owned(),
                LocalSlot {
                    reg: item_reg,
                    is_const: false,
                    is_shared: false,
                },
            );
            self.loop_stack.push(LoopContext::default());
            let _ = self.compile_expr(body)?;
            let continue_target = self.code.len();
            self.emit(Instruction::abc(Opcode::Add, idx_reg, idx_reg, one_reg))?;
            let back = i32::try_from(loop_start)
                .unwrap_or(0)
                .saturating_sub(i32::try_from(self.code.len() + 1).unwrap_or(0));
            self.emit(Instruction::asbx(Opcode::Jmp, 0, back))?;
            let loop_end = self.code.len();
            self.patch_jump(exit_jmp, Opcode::JmpIfFalse, cond_reg)?;
            self.finish_loop_ctx(continue_target, loop_end)?;
        }
        if let Some(old) = prev {
            self.locals.insert(var.to_owned(), old);
        } else {
            self.locals.remove(var);
        }
        Ok(())
    }

    fn compile_switch(
        &mut self,
        scrutinee: &Expr<'_>,
        arms: &[(Option<&Expr<'_>>, &Expr<'_>)],
    ) -> Result<u16, RhaiXError> {
        let scrut_reg = self.compile_expr(scrutinee)?;
        let dst = self.alloc_reg()?;
        self.emit(Instruction::abc(Opcode::LoadPrim, dst, 0, 0))?;
        let mut end_jmps = Vec::with_capacity(arms.len());

        for &(pat, body) in arms {
            if let Some(pat_expr) = pat {
                let pat_reg = self.compile_expr(pat_expr)?;
                let cmp_reg = self.alloc_reg()?;
                self.emit(Instruction::abc(Opcode::Eq, cmp_reg, scrut_reg, pat_reg))?;
                let next_arm = self.emit_jump_placeholder(Opcode::JmpIfFalse, cmp_reg)?;
                let res_reg = self.compile_expr(body)?;
                self.emit(Instruction::abc(Opcode::Move, dst, res_reg, 0))?;
                end_jmps.push(self.emit_jump_placeholder(Opcode::Jmp, 0)?);
                self.patch_jump(next_arm, Opcode::JmpIfFalse, cmp_reg)?;
            } else {
                let res_reg = self.compile_expr(body)?;
                self.emit(Instruction::abc(Opcode::Move, dst, res_reg, 0))?;
                end_jmps.push(self.emit_jump_placeholder(Opcode::Jmp, 0)?);
            }
        }
        for pos in end_jmps {
            self.patch_jump(pos, Opcode::Jmp, 0)?;
        }
        Ok(dst)
    }

    fn compile_method_call(
        &mut self,
        target: &Expr<'_>,
        method: &str,
        args: &[&Expr<'_>],
    ) -> Result<u16, RhaiXError> {
        let recv_reg = self.compile_expr(target)?;
        let mut arg_regs = Vec::with_capacity(args.len());
        for arg in args {
            arg_regs.push(self.compile_expr(arg)?);
        }
        let call_base = self.alloc_reg()?;
        let recv_slot = self.alloc_reg()?;
        self.emit(Instruction::abc(Opcode::Move, recv_slot, recv_reg, 0))?;
        for ar in arg_regs {
            let slot = self.alloc_reg()?;
            self.emit(Instruction::abc(Opcode::Move, slot, ar, 0))?;
        }
        let cid = self.add_const(ConstValue::Str(method.to_owned()));
        let method_const = u16::try_from(cid).unwrap_or(u16::MAX);
        let arg_count = u16::try_from(args.len()).unwrap_or(u16::MAX);
        self.emit(Instruction::abc(
            Opcode::CallMethod,
            call_base,
            method_const,
            arg_count,
        ))?;

        // Preserve Rhai CoW writeback for mutating receiver methods on named variables.
        if matches!(method, "push" | "pop") {
            if let Expr::Ident(name, _) = target {
                if let Some(&slot) = self.locals.get(*name) {
                    if !slot.is_const {
                        if slot.is_shared {
                            self.emit(Instruction::abc(
                                Opcode::StoreShared,
                                slot.reg,
                                recv_slot,
                                0,
                            ))?;
                        } else {
                            self.emit(Instruction::abc(Opcode::Move, slot.reg, recv_slot, 0))?;
                        }
                    }
                } else if let Some(&(slot, false)) = self.env.globals.and_then(|g| g.get(*name)) {
                    self.emit(Instruction::abx(Opcode::StoreGlobal, recv_slot, slot))?;
                }
            }
        }

        Ok(call_base)
    }

    fn compile_closure(
        &mut self,
        params: &[&str],
        body: &Expr<'_>,
        span: Span,
    ) -> Result<u16, RhaiXError> {
        let mut free_names = Vec::new();
        collect_free_vars(body, params, &self.locals, &mut free_names);

        let mut capture_slots = Vec::with_capacity(free_names.len());
        for cap_name in &free_names {
            if let Some(slot) = self.locals.get_mut(cap_name) {
                let reg = slot.reg;
                let is_const = slot.is_const;
                if !slot.is_shared {
                    slot.is_shared = true;
                    let shared_reg = self.alloc_reg()?;
                    self.emit(Instruction::abc(Opcode::MakeShared, shared_reg, reg, 0))?;
                    self.emit(Instruction::abc(Opcode::Move, reg, shared_reg, 0))?;
                }
                capture_slots.push((cap_name.clone(), reg, is_const));
            }
        }

        let param_count = u16::try_from(params.len()).map_err(|_| RhaiXError::Compile {
            span,
            message: "too many closure parameters".to_owned(),
        })?;
        let mut nested = FnBuilder::new(
            "<closure>",
            param_count,
            self.fn_indices,
            self.env,
            self.base_fn_count,
            self.closure_chunks,
        );
        for &p in params {
            let r = nested.alloc_reg()?;
            nested.locals.insert(
                p.to_owned(),
                LocalSlot {
                    reg: r,
                    is_const: false,
                    is_shared: false,
                },
            );
        }
        for (cap_name, _, is_const) in &capture_slots {
            let r = nested.alloc_reg()?;
            nested.locals.insert(
                cap_name.clone(),
                LocalSlot {
                    reg: r,
                    is_const: *is_const,
                    is_shared: true,
                },
            );
        }
        let ret_reg = nested.compile_expr(body)?;
        nested.emit(Instruction::abc(Opcode::Ret, ret_reg, 0, 0))?;
        let chunk = nested.finish();

        let fn_idx = self.base_fn_count + self.closure_chunks.len();
        let fn_id = u16::try_from(fn_idx).map_err(|_| RhaiXError::Compile {
            span,
            message: "too many functions and closures in module".to_owned(),
        })?;
        self.closure_chunks.push(chunk);

        let dst = self.alloc_reg()?;
        for &(_, cap_reg, _) in &capture_slots {
            let slot = self.alloc_reg()?;
            self.emit(Instruction::abc(Opcode::Move, slot, cap_reg, 0))?;
        }
        let cap_count = u16::try_from(capture_slots.len()).unwrap_or(u16::MAX);
        self.emit(Instruction::abc(Opcode::MakeClosure, dst, fn_id, cap_count))?;
        Ok(dst)
    }

    fn compile_set_index(
        &mut self,
        target: &Expr<'_>,
        index: &Expr<'_>,
        value: &Expr<'_>,
        span: Span,
    ) -> Result<u16, RhaiXError> {
        if let Expr::Ident(name, _) = target {
            if let Some(&slot) = self.locals.get(*name) {
                if slot.is_const {
                    return Err(RhaiXError::Compile {
                        span,
                        message: format!("cannot mutate constant `{name}`"),
                    });
                }
            } else if let Some(&(_, true)) = self.env.globals.and_then(|g| g.get(*name)) {
                return Err(RhaiXError::Compile {
                    span,
                    message: format!("cannot mutate constant `{name}`"),
                });
            }
        }
        let target_reg = self.compile_expr(target)?;
        let idx_reg = self.compile_expr(index)?;
        let val_reg = self.compile_expr(value)?;
        let work_reg = self.alloc_reg()?;
        self.emit(Instruction::abc(Opcode::Move, work_reg, target_reg, 0))?;
        self.emit(Instruction::abc(
            Opcode::SetIndex,
            work_reg,
            idx_reg,
            val_reg,
        ))?;

        if let Expr::Ident(name, _) = target {
            if let Some(&slot) = self.locals.get(*name) {
                if slot.is_shared {
                    self.emit(Instruction::abc(Opcode::StoreShared, slot.reg, work_reg, 0))?;
                } else {
                    self.emit(Instruction::abc(Opcode::Move, slot.reg, work_reg, 0))?;
                }
            } else if let Some(&(slot, false)) = self.env.globals.and_then(|g| g.get(*name)) {
                self.emit(Instruction::abx(Opcode::StoreGlobal, work_reg, slot))?;
            }
        }

        Ok(val_reg)
    }
}

fn collect_free_vars(
    expr: &Expr<'_>,
    bound: &[&str],
    enclosing: &FxHashMap<String, LocalSlot>,
    out: &mut Vec<String>,
) {
    match expr {
        Expr::Ident(name, _) => {
            if !bound.contains(name)
                && enclosing.contains_key(*name)
                && !out.iter().any(|s| s == name)
            {
                out.push((*name).to_owned());
            }
        }
        Expr::Assign { name, value, .. } => {
            if !bound.contains(name)
                && enclosing.contains_key(*name)
                && !out.iter().any(|s| s == name)
            {
                out.push((*name).to_owned());
            }
            collect_free_vars(value, bound, enclosing, out);
        }
        Expr::Unary { expr, .. } => collect_free_vars(expr, bound, enclosing, out),
        Expr::Binary { lhs, rhs, .. }
        | Expr::Index {
            target: lhs,
            index: rhs,
            ..
        }
        | Expr::Range {
            start: lhs,
            end: rhs,
            ..
        } => {
            collect_free_vars(lhs, bound, enclosing, out);
            collect_free_vars(rhs, bound, enclosing, out);
        }
        Expr::Call { args, .. } | Expr::Array { items: args, .. } => {
            for a in *args {
                collect_free_vars(a, bound, enclosing, out);
            }
        }
        Expr::MethodCall { target, args, .. } => {
            collect_free_vars(target, bound, enclosing, out);
            for a in *args {
                collect_free_vars(a, bound, enclosing, out);
            }
        }
        Expr::Map { entries, .. } => {
            for (_, v) in *entries {
                collect_free_vars(v, bound, enclosing, out);
            }
        }
        Expr::Block { stmts, tail, .. } => {
            for s in *stmts {
                match s {
                    Stmt::Let { value, .. } | Stmt::Expr(value) => {
                        collect_free_vars(value, bound, enclosing, out);
                    }
                    Stmt::While { cond, body, .. }
                    | Stmt::For {
                        iter: cond, body, ..
                    } => {
                        collect_free_vars(cond, bound, enclosing, out);
                        collect_free_vars(body, bound, enclosing, out);
                    }
                    Stmt::Loop { body, .. } => collect_free_vars(body, bound, enclosing, out),
                    Stmt::Return { value: Some(v), .. } => {
                        collect_free_vars(v, bound, enclosing, out);
                    }
                    Stmt::Return { value: None, .. }
                    | Stmt::Break { .. }
                    | Stmt::Continue { .. } => {}
                }
            }
            if let Some(t) = tail {
                collect_free_vars(t, bound, enclosing, out);
            }
        }
        Expr::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            collect_free_vars(cond, bound, enclosing, out);
            collect_free_vars(then_branch, bound, enclosing, out);
            if let Some(eb) = else_branch {
                collect_free_vars(eb, bound, enclosing, out);
            }
        }
        Expr::Switch {
            scrutinee, arms, ..
        } => {
            collect_free_vars(scrutinee, bound, enclosing, out);
            for &(pat, body) in *arms {
                if let Some(p) = pat {
                    collect_free_vars(p, bound, enclosing, out);
                }
                collect_free_vars(body, bound, enclosing, out);
            }
        }
        Expr::Closure { params, body, .. } => {
            let mut inner_bound = bound.to_vec();
            inner_bound.extend_from_slice(params);
            collect_free_vars(body, &inner_bound, enclosing, out);
        }
        Expr::SetIndex {
            target,
            index,
            value,
            ..
        } => {
            collect_free_vars(target, bound, enclosing, out);
            collect_free_vars(index, bound, enclosing, out);
            collect_free_vars(value, bound, enclosing, out);
        }
        Expr::Unit(_)
        | Expr::Bool(_, _)
        | Expr::Int(_, _)
        | Expr::Float(_, _)
        | Expr::Str(_, _) => {}
    }
}
