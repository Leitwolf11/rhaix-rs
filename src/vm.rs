// SPDX-FileCopyrightText: 2026 RhaiX's Contributors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Tier-0 Register VM interpreter with automatic Tier-1 Baseline JIT promotion.

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::bytecode::{Instruction, Opcode};
use crate::compiler::{Chunk, CompiledModule, ConstValue};
use crate::dynamic::Dynamic;
use crate::error::RhaiXError;
use crate::host::NativeCallback;
#[cfg(feature = "jit")]
use crate::jit::{JitCode, compile_baseline};
use crate::rc::{AarcHeap, HeapPayload};
use crate::scope::Scope;
use crate::value::Value;

/// Number of Tier-0 calls before a hot function is promoted to Tier-1 Baseline JIT.
pub const DEFAULT_JIT_THRESHOLD: u32 = 8;

/// `RhaiX` virtual machine executing Tier-0 register bytecode and optional Tier-1 Baseline JIT.
pub struct Vm {
    /// AARC + Bacon-Rajan managed heap.
    pub heap: AarcHeap,
    /// Invocation counters per function index for Tier-1 JIT promotion.
    call_counts: Vec<u32>,
    /// Tier-1 JIT promotion threshold.
    jit_threshold: u32,
    /// Cached Tier-1 compiled code per function index.
    #[cfg(feature = "jit")]
    jit_cache: Vec<Option<JitCode>>,
    /// Registered host native functions indexed by `Opcode::CallNative` operand `B`.
    natives: Vec<NativeCallback>,
    /// Lookup map from host function name to index in `natives`.
    native_indices: FxHashMap<String, u16>,
    /// Active global/scope value slots during script execution.
    globals: Vec<Value>,
}

impl Default for Vm {
    fn default() -> Self {
        Self::new()
    }
}

impl Vm {
    /// Creates a new `RhaiX` VM with default Tier-1 JIT threshold.
    #[must_use]
    pub fn new() -> Self {
        Self {
            heap: AarcHeap::new(),
            call_counts: Vec::new(),
            jit_threshold: DEFAULT_JIT_THRESHOLD,
            #[cfg(feature = "jit")]
            jit_cache: Vec::new(),
            natives: Vec::new(),
            native_indices: FxHashMap::default(),
            globals: Vec::new(),
        }
    }

    /// Registers a type-erased host callback under `name`, replacing any existing binding.
    pub fn register_native(&mut self, name: impl Into<String>, callback: NativeCallback) {
        let name = name.into();
        if let Some(&idx) = self.native_indices.get(&name) {
            self.natives[usize::from(idx)] = callback;
            return;
        }
        if let Ok(idx) = u16::try_from(self.natives.len()) {
            self.natives.push(callback);
            self.native_indices.insert(name, idx);
        }
    }

    /// Returns the map of registered host native function names to their bytecode indices.
    #[must_use]
    pub const fn native_indices(&self) -> &FxHashMap<String, u16> {
        &self.native_indices
    }

    /// Overrides the call threshold for Tier-1 Baseline JIT compilation.
    pub const fn set_jit_threshold(&mut self, threshold: u32) {
        self.jit_threshold = threshold;
    }

    /// Executes a [`CompiledModule`] from its top-level entry point and returns the resulting [`Value`].
    ///
    /// # Errors
    ///
    /// Returns [`RhaiXError::Runtime`] or [`RhaiXError::Bytecode`] on execution failure.
    pub fn run(&mut self, module: &CompiledModule) -> Result<Value, RhaiXError> {
        let mut empty_scope = Scope::new();
        self.run_with_scope(module, &mut empty_scope)
    }

    /// Executes a [`CompiledModule`] against `scope`, synchronizing mutated variables back to
    /// `scope` on completion.
    ///
    /// # Errors
    ///
    /// Returns [`RhaiXError::Runtime`], [`RhaiXError::Bytecode`], or [`RhaiXError::Conversion`]
    /// on execution failure.
    pub fn run_with_scope(
        &mut self,
        module: &CompiledModule,
        scope: &mut Scope,
    ) -> Result<Value, RhaiXError> {
        self.call_counts.resize(module.functions.len(), 0);
        #[cfg(feature = "jit")]
        while self.jit_cache.len() < module.functions.len() {
            self.jit_cache.push(None);
        }

        let prev_globals = std::mem::take(&mut self.globals);
        self.globals = scope
            .entries()
            .iter()
            .map(|entry| entry.value.clone().into_value(&mut self.heap))
            .collect();

        let res = self.exec_chunk(&module.entry, module, &[]);

        for (entry, &val) in scope.entries_mut().iter_mut().zip(self.globals.iter()) {
            if !entry.is_const {
                entry.value = Dynamic::from_value(&self.heap, val);
            }
        }
        let finished_globals = std::mem::replace(&mut self.globals, prev_globals);
        for v in finished_globals {
            self.heap.dec_value(v);
        }

        res
    }

    fn call_function(
        &mut self,
        fn_id: usize,
        module: &CompiledModule,
        args: &[Value],
    ) -> Result<Value, RhaiXError> {
        let Some(chunk) = module.functions.get(fn_id) else {
            return Err(RhaiXError::Runtime {
                message: format!("invalid function index {fn_id}"),
            });
        };

        if let Some(cnt) = self.call_counts.get_mut(fn_id) {
            *cnt = cnt.saturating_add(1);
        }

        #[cfg(feature = "jit")]
        {
            let count = self.call_counts.get(fn_id).copied().unwrap_or(0);
            if count >= self.jit_threshold
                && self.jit_cache.get(fn_id).is_some_and(Option::is_none)
                && let Some(compiled) = compile_baseline(chunk)
            {
                self.jit_cache[fn_id] = Some(compiled);
            }
            if let Some(Some(jit)) = self.jit_cache.get(fn_id) {
                let mut regs: SmallVec<[Value; 32]> =
                    smallvec::smallvec![Value::UNIT; usize::from(chunk.max_regs)];
                for (i, &arg) in args.iter().take(usize::from(chunk.param_count)).enumerate() {
                    regs[i] = arg;
                }
                let entry = jit.entry();
                // SAFETY: `regs` holds at least `chunk.max_regs` 8-byte `Value` slots matching the
                // Tier-1 baseline emitter contract.
                let bits = unsafe { entry(std::ptr::null_mut(), regs.as_mut_ptr()) };
                return Ok(Value::from_bits(bits));
            }
        }

        self.exec_chunk(chunk, module, args)
    }

    fn exec_chunk(
        &mut self,
        chunk: &Chunk,
        module: &CompiledModule,
        args: &[Value],
    ) -> Result<Value, RhaiXError> {
        let mut regs: SmallVec<[Value; 32]> =
            smallvec::smallvec![Value::UNIT; usize::from(chunk.max_regs)];
        for (i, &arg) in args.iter().take(usize::from(chunk.param_count)).enumerate() {
            self.heap.inc_value(arg);
            regs[i] = arg;
        }

        let mut pc = 0usize;
        let result = loop {
            let inst = Instruction::decode(&chunk.code, &mut pc)?;
            let Some(op) = Opcode::from_u16(inst.opcode) else {
                break Err(RhaiXError::Bytecode {
                    message: format!("unknown opcode {}", inst.opcode),
                });
            };

            match op {
                Opcode::Nop => {}
                Opcode::LoadInt => {
                    let v = self.heap.value_from_int(i64::from(inst.sbx()));
                    self.write_reg(&mut regs, inst.a, v);
                }
                Opcode::LoadPrim => {
                    self.write_reg(&mut regs, inst.a, decode_prim(inst.b));
                }
                Opcode::LoadConst => match self.load_const(chunk, inst.bx() as usize) {
                    Ok(val) => self.write_reg(&mut regs, inst.a, val),
                    Err(e) => break Err(e),
                },
                Opcode::Move => {
                    let v = regs[usize::from(inst.b)];
                    self.heap.inc_value(v);
                    self.write_reg(&mut regs, inst.a, v);
                }
                Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div | Opcode::Rem => {
                    let lhs = regs[usize::from(inst.b)];
                    let rhs = regs[usize::from(inst.c)];
                    match self.eval_arith(op, lhs, rhs) {
                        Ok(val) => self.write_reg(&mut regs, inst.a, val),
                        Err(e) => break Err(e),
                    }
                }
                Opcode::Neg => match self.eval_neg(regs[usize::from(inst.b)]) {
                    Ok(val) => self.write_reg(&mut regs, inst.a, val),
                    Err(e) => break Err(e),
                },
                Opcode::Not => {
                    let src = regs[usize::from(inst.b)];
                    self.write_reg(&mut regs, inst.a, Value::from_bool(!src.is_truthy()));
                }
                Opcode::Eq | Opcode::Ne | Opcode::Lt | Opcode::Le | Opcode::Gt | Opcode::Ge => {
                    let lhs = regs[usize::from(inst.b)];
                    let rhs = regs[usize::from(inst.c)];
                    let v = self.eval_cmp(op, lhs, rhs);
                    self.write_reg(&mut regs, inst.a, Value::from_bool(v));
                }
                Opcode::Jmp => {
                    pc = apply_jump(pc, inst.sbx())?;
                }
                Opcode::JmpIfFalse => {
                    if !regs[usize::from(inst.a)].is_truthy() {
                        pc = apply_jump(pc, inst.sbx())?;
                    }
                }
                Opcode::JmpIfTrue => {
                    if regs[usize::from(inst.a)].is_truthy() {
                        pc = apply_jump(pc, inst.sbx())?;
                    }
                }
                Opcode::Call => match self.exec_call(&regs, inst, module) {
                    Ok(v) => self.write_reg(&mut regs, inst.a, v),
                    Err(e) => break Err(e),
                },
                Opcode::CallNative => match self.exec_call_native(&regs, inst) {
                    Ok(v) => self.write_reg(&mut regs, inst.a, v),
                    Err(e) => break Err(e),
                },
                Opcode::LoadGlobal => match self.load_global(inst.bx() as usize) {
                    Ok(v) => self.write_reg(&mut regs, inst.a, v),
                    Err(e) => break Err(e),
                },
                Opcode::StoreGlobal => {
                    if let Err(e) = self.store_global(inst.bx() as usize, regs[usize::from(inst.a)])
                    {
                        break Err(e);
                    }
                }
                Opcode::NewArray => {
                    let val = self.alloc_array(&regs, usize::from(inst.b), usize::from(inst.c));
                    self.write_reg(&mut regs, inst.a, val);
                }
                Opcode::NewMap => {
                    let val = self.alloc_map(&regs, usize::from(inst.b), usize::from(inst.c));
                    self.write_reg(&mut regs, inst.a, val);
                }
                Opcode::GetIndex => {
                    let target = regs[usize::from(inst.b)];
                    let index = regs[usize::from(inst.c)];
                    let v = self.eval_get_index(target, index)?;
                    self.heap.inc_value(v);
                    self.write_reg(&mut regs, inst.a, v);
                }
                Opcode::Ret => {
                    let ret = regs[usize::from(inst.a)];
                    self.heap.inc_value(ret);
                    break Ok(ret);
                }
                _ => {
                    break Err(RhaiXError::Runtime {
                        message: format!("unimplemented opcode {op:?}"),
                    });
                }
            }
        };

        for v in regs {
            self.heap.dec_value(v);
        }
        result
    }

    fn write_reg(&mut self, regs: &mut [Value], reg: u16, val: Value) {
        let idx = usize::from(reg);
        let old = std::mem::replace(&mut regs[idx], val);
        self.heap.dec_value(old);
    }

    fn exec_call(
        &mut self,
        regs: &[Value],
        inst: Instruction,
        module: &CompiledModule,
    ) -> Result<Value, RhaiXError> {
        let base = usize::from(inst.a);
        let fn_id = usize::from(inst.b);
        let arg_count = usize::from(inst.c);
        let call_args: SmallVec<[Value; 8]> =
            regs[base + 1..=base + arg_count].iter().copied().collect();
        self.call_function(fn_id, module, &call_args)
    }

    fn exec_call_native(&mut self, regs: &[Value], inst: Instruction) -> Result<Value, RhaiXError> {
        let base = usize::from(inst.a);
        let native_id = usize::from(inst.b);
        let arg_count = usize::from(inst.c);
        let dyn_args: SmallVec<[Dynamic; 8]> = regs[base + 1..=base + arg_count]
            .iter()
            .map(|&v| Dynamic::from_value(&self.heap, v))
            .collect();
        let Some(callback) = self.natives.get(native_id) else {
            return Err(RhaiXError::Runtime {
                message: format!("invalid native function index {native_id}"),
            });
        };
        let dyn_ret = callback(&dyn_args)?;
        Ok(dyn_ret.into_value(&mut self.heap))
    }

    fn load_global(&self, slot: usize) -> Result<Value, RhaiXError> {
        let Some(&val) = self.globals.get(slot) else {
            return Err(RhaiXError::Runtime {
                message: format!("scope slot {slot} out of bounds"),
            });
        };
        self.heap.inc_value(val);
        Ok(val)
    }

    fn store_global(&mut self, slot: usize, val: Value) -> Result<(), RhaiXError> {
        let Some(target) = self.globals.get_mut(slot) else {
            return Err(RhaiXError::Runtime {
                message: format!("scope slot {slot} out of bounds"),
            });
        };
        self.heap.inc_value(val);
        let old = std::mem::replace(target, val);
        self.heap.dec_value(old);
        Ok(())
    }

    fn load_const(&mut self, chunk: &Chunk, cid: usize) -> Result<Value, RhaiXError> {
        let Some(c) = chunk.constants.get(cid) else {
            return Err(RhaiXError::Bytecode {
                message: format!("constant index {cid} out of bounds"),
            });
        };
        Ok(match c {
            ConstValue::Int(i) => self.heap.value_from_int(*i),
            ConstValue::Float(f) => Value::from_float(*f),
            ConstValue::Str(s) => Value::from_obj(self.heap.alloc(HeapPayload::Str(s.clone()))),
        })
    }

    fn eval_neg(&mut self, src: Value) -> Result<Value, RhaiXError> {
        if let Some(i) = self.heap.as_int(src) {
            Ok(self.heap.value_from_int(i.wrapping_neg()))
        } else if let Some(f) = src.as_float() {
            Ok(Value::from_float(-f))
        } else {
            Err(RhaiXError::Runtime {
                message: "cannot negate non-numeric value".to_owned(),
            })
        }
    }

    fn alloc_array(&mut self, regs: &[Value], base: usize, count: usize) -> Value {
        let mut items = Vec::with_capacity(count);
        for &v in &regs[base..base + count] {
            self.heap.inc_value(v);
            items.push(v);
        }
        let id = self.heap.alloc(HeapPayload::Array(items));
        Value::from_obj(id)
    }

    fn alloc_map(&mut self, regs: &[Value], base: usize, count: usize) -> Value {
        let mut map = FxHashMap::default();
        for idx in 0..count {
            let kv = regs[base + idx * 2];
            let vv = regs[base + idx * 2 + 1];
            let key = kv
                .as_obj()
                .and_then(|id| self.heap.get(id))
                .and_then(|p| match p {
                    HeapPayload::Str(s) => Some(s.clone()),
                    _ => None,
                })
                .unwrap_or_default();
            self.heap.inc_value(vv);
            if let Some(prev) = map.insert(key, vv) {
                self.heap.dec_value(prev);
            }
        }
        let id = self.heap.alloc(HeapPayload::Map(map));
        Value::from_obj(id)
    }

    fn eval_arith(&mut self, op: Opcode, lhs: Value, rhs: Value) -> Result<Value, RhaiXError> {
        if let (Some(a), Some(b)) = (self.heap.as_int(lhs), self.heap.as_int(rhs)) {
            let res = match op {
                Opcode::Add => a.wrapping_add(b),
                Opcode::Sub => a.wrapping_sub(b),
                Opcode::Mul => a.wrapping_mul(b),
                Opcode::Div => {
                    if b == 0 {
                        return Err(RhaiXError::Runtime {
                            message: "division by zero".to_owned(),
                        });
                    }
                    a.wrapping_div(b)
                }
                Opcode::Rem => {
                    if b == 0 {
                        return Err(RhaiXError::Runtime {
                            message: "modulo by zero".to_owned(),
                        });
                    }
                    a.wrapping_rem(b)
                }
                _ => 0,
            };
            return Ok(self.heap.value_from_int(res));
        }

        if let (Some(a), Some(b)) = (lhs.as_float(), rhs.as_float()) {
            let res = match op {
                Opcode::Add => a + b,
                Opcode::Sub => a - b,
                Opcode::Mul => a * b,
                Opcode::Div => a / b,
                Opcode::Rem => a % b,
                _ => 0.0,
            };
            return Ok(Value::from_float(res));
        }

        if op == Opcode::Add
            && let (Some(lid), Some(rid)) = (lhs.as_obj(), rhs.as_obj())
            && let (Some(HeapPayload::Str(ls)), Some(HeapPayload::Str(rs))) =
                (self.heap.get(lid), self.heap.get(rid))
        {
            let mut combined = String::with_capacity(ls.len() + rs.len());
            combined.push_str(ls);
            combined.push_str(rs);
            return Ok(Value::from_obj(self.heap.alloc(HeapPayload::Str(combined))));
        }

        Err(RhaiXError::Runtime {
            message: format!("invalid operands for {op:?}: {lhs:?} and {rhs:?}"),
        })
    }

    fn eval_cmp(&self, op: Opcode, lhs: Value, rhs: Value) -> bool {
        if let (Some(a), Some(b)) = (self.heap.as_int(lhs), self.heap.as_int(rhs)) {
            return match op {
                Opcode::Eq => a == b,
                Opcode::Ne => a != b,
                Opcode::Lt => a < b,
                Opcode::Le => a <= b,
                Opcode::Gt => a > b,
                Opcode::Ge => a >= b,
                _ => false,
            };
        }
        if let (Some(a), Some(b)) = (lhs.as_float(), rhs.as_float()) {
            return match op {
                Opcode::Eq => (a - b).abs() == 0.0,
                Opcode::Ne => (a - b).abs() != 0.0,
                Opcode::Lt => a < b,
                Opcode::Le => a <= b,
                Opcode::Gt => a > b,
                Opcode::Ge => a >= b,
                _ => false,
            };
        }
        match op {
            Opcode::Eq => lhs == rhs,
            Opcode::Ne => lhs != rhs,
            _ => false,
        }
    }

    fn eval_get_index(&self, target: Value, index: Value) -> Result<Value, RhaiXError> {
        let Some(tid) = target.as_obj() else {
            return Err(RhaiXError::Runtime {
                message: "cannot index non-container value".to_owned(),
            });
        };
        match self.heap.get(tid) {
            Some(HeapPayload::Array(items)) => {
                let idx = self
                    .heap
                    .as_int(index)
                    .and_then(|i| usize::try_from(i).ok())
                    .ok_or_else(|| RhaiXError::Runtime {
                        message: "array index must be a non-negative integer".to_owned(),
                    })?;
                Ok(items.get(idx).copied().unwrap_or(Value::UNIT))
            }
            Some(HeapPayload::Map(map)) => {
                let key = index
                    .as_obj()
                    .and_then(|id| self.heap.get(id))
                    .and_then(|p| match p {
                        HeapPayload::Str(s) => Some(s.as_str()),
                        _ => None,
                    })
                    .ok_or_else(|| RhaiXError::Runtime {
                        message: "map key must be a string".to_owned(),
                    })?;
                Ok(map.get(key).copied().unwrap_or(Value::UNIT))
            }
            _ => Err(RhaiXError::Runtime {
                message: "value is not indexable".to_owned(),
            }),
        }
    }
}

const fn decode_prim(tag: u16) -> Value {
    match tag {
        1 => Value::FALSE,
        2 => Value::TRUE,
        _ => Value::UNIT,
    }
}

fn apply_jump(pc: usize, offset: i32) -> Result<usize, RhaiXError> {
    let target = isize::try_from(pc)
        .unwrap_or(0)
        .checked_add(offset as isize)
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| RhaiXError::Bytecode {
            message: format!("invalid jump target from pc={pc} offset={offset}"),
        })?;
    Ok(target)
}
