// SPDX-FileCopyrightText: 2026 RhaiX's Contributors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Tier-1 Baseline JIT compiler (template-based, zero external compiler backends).
//!
//! Translates hot bytecode chunks into native machine code using the uniform C ABI:
//! `extern "C" fn(ctx: *mut VmContext, regs: *mut Value) -> u64`.
//!
//! Executable memory is allocated via `rustix::mm` (`mmap_anonymous` + `mprotect` on Linux and
//! Intel macOS; `MAP_JIT` + `pthread_jit_write_protect_np` + `sys_icache_invalidate` on Apple
//! Silicon).

use std::ptr::NonNull;

use rustix::mm::{MapFlags, MprotectFlags, ProtFlags, mmap_anonymous, mprotect, munmap};

use crate::bytecode::{Instruction, Opcode};
use crate::compiler::Chunk;
use crate::value::Value;

/// Uniform C ABI entry point for Tier-1 baseline JIT compiled functions.
pub type JitEntry = unsafe extern "C" fn(ctx: *mut (), regs: *mut Value) -> u64;

/// Compiled Tier-1 native code buffer backed by an OS W^X page mapping.
pub struct JitCode {
    ptr: NonNull<u8>,
    len: usize,
}

impl JitCode {
    /// Returns the callable [`JitEntry`] function pointer.
    #[must_use]
    pub fn entry(&self) -> JitEntry {
        // SAFETY: `self.ptr` points to finalized RX machine code emitted for the host ISA.
        unsafe { std::mem::transmute::<*const u8, JitEntry>(self.ptr.as_ptr()) }
    }

    /// Returns the emitted native machine code size in bytes.
    #[must_use]
    pub const fn code_size(&self) -> usize {
        self.len
    }
}

impl Drop for JitCode {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.len` come directly from `mmap_anonymous`.
        let _ = unsafe { munmap(self.ptr.as_ptr().cast(), self.len) };
    }
}

/// Attempts to baseline-JIT compile `chunk` for the host architecture (`x86_64` or `aarch64`).
///
/// Returns `None` if `chunk` uses opcodes not yet lowered by the Tier-1 baseline template
/// compiler (in which case the VM transparently stays on Tier-0).
#[must_use]
pub fn compile_baseline(chunk: &Chunk) -> Option<JitCode> {
    #[cfg(target_arch = "x86_64")]
    {
        let bytes = emit_x86_64(chunk)?;
        finalize_executable(&bytes)
    }

    #[cfg(target_arch = "aarch64")]
    {
        let bytes = emit_aarch64(chunk)?;
        finalize_executable(&bytes)
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = chunk;
        None
    }
}

fn finalize_executable(code: &[u8]) -> Option<JitCode> {
    if code.is_empty() {
        return None;
    }
    let page_size = rustix::param::page_size();
    let alloc_len = code.len().div_ceil(page_size) * page_size;

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        unsafe extern "C" {
            fn pthread_jit_write_protect_np(enabled: i32);
            fn sys_icache_invalidate(start: *mut std::ffi::c_void, len: usize);
        }
        // MAP_JIT = 0x0800 on macOS
        let flags = MapFlags::PRIVATE | MapFlags::from_bits_retain(0x0800);
        let prot = ProtFlags::READ | ProtFlags::WRITE | ProtFlags::EXEC;
        // SAFETY: Anonymous private RWX+MAP_JIT mapping for Apple Silicon W^X.
        let raw = unsafe { mmap_anonymous(std::ptr::null_mut(), alloc_len, prot, flags).ok()? };
        let ptr = NonNull::new(raw.cast::<u8>())?;
        // SAFETY: Disable write protection on current thread, copy machine code, re-enable & flush.
        unsafe {
            pthread_jit_write_protect_np(0);
            std::ptr::copy_nonoverlapping(code.as_ptr(), ptr.as_ptr(), code.len());
            pthread_jit_write_protect_np(1);
            sys_icache_invalidate(ptr.as_ptr().cast(), code.len());
        }
        Some(JitCode {
            ptr,
            len: alloc_len,
        })
    }

    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        let prot_rw = ProtFlags::READ | ProtFlags::WRITE;
        // SAFETY: Anonymous private RW mapping before switching to RX.
        let raw = unsafe {
            mmap_anonymous(std::ptr::null_mut(), alloc_len, prot_rw, MapFlags::PRIVATE).ok()?
        };
        let ptr = NonNull::new(raw.cast::<u8>())?;
        // SAFETY: `ptr` is valid and writable for `alloc_len >= code.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), ptr.as_ptr(), code.len());
        }
        // SAFETY: Transition mapping strictly from RW to RX (W^X).
        if unsafe {
            mprotect(
                ptr.as_ptr().cast(),
                alloc_len,
                MprotectFlags::READ | MprotectFlags::EXEC,
            )
        }
        .is_err()
        {
            // SAFETY: Unmap on mprotect failure.
            let _ = unsafe { munmap(ptr.as_ptr().cast(), alloc_len) };
            return None;
        }
        #[cfg(target_arch = "aarch64")]
        flush_icache_aarch64(ptr.as_ptr(), code.len());

        Some(JitCode {
            ptr,
            len: alloc_len,
        })
    }
}

#[cfg(all(target_arch = "aarch64", not(target_os = "macos")))]
fn flush_icache_aarch64(start: *const u8, len: usize) {
    let mut addr = start as usize;
    let end = addr + len;
    while addr < end {
        // SAFETY: Standard ARMv8 user-space cache maintenance sequence.
        unsafe {
            std::arch::asm!(
                "dc cvau, {addr}",
                addr = in(reg) addr,
                options(nostack, preserves_flags)
            );
        }
        addr += 64;
    }
    // SAFETY: Barrier before instruction cache invalidation.
    unsafe {
        std::arch::asm!("dsb ish", options(nostack, preserves_flags));
    }
    addr = start as usize;
    while addr < end {
        // SAFETY: Invalidate I-cache line.
        unsafe {
            std::arch::asm!(
                "ic ivau, {addr}",
                addr = in(reg) addr,
                options(nostack, preserves_flags)
            );
        }
        addr += 64;
    }
    // SAFETY: Synchronize instruction stream.
    unsafe {
        std::arch::asm!("dsb ish", "isb", options(nostack, preserves_flags));
    }
}

/// Minimal `x86_64` System V baseline emitter for pure integer arithmetic/move/ret chunks.
///
/// Calling convention: `rdi = ctx`, `rsi = regs: *mut Value`, return `rax = Value::to_bits()`.
/// Inline 48-bit NaN-boxed ints use `TAG_INT = 0x7FF9_0000_0000_0000`.
#[cfg(target_arch = "x86_64")]
fn emit_x86_64(chunk: &Chunk) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(chunk.code.len() * 16 + 32);
    let mut pc = 0usize;

    while pc < chunk.code.len() {
        let inst = Instruction::decode(&chunk.code, &mut pc).ok()?;
        let op = Opcode::from_u16(inst.opcode)?;
        match op {
            Opcode::Nop => out.push(0x90),
            Opcode::LoadInt => {
                let val = Value::from_inline_int(i64::from(inst.sbx()))?;
                // movabs rax, imm64
                out.extend_from_slice(&[0x48, 0xB8]);
                out.extend_from_slice(&val.to_bits().to_le_bytes());
                // mov [rsi + a*8], rax
                emit_x64_store_reg(&mut out, inst.a);
            }
            Opcode::Move => {
                emit_x64_load_rax(&mut out, inst.b);
                emit_x64_store_reg(&mut out, inst.a);
            }
            Opcode::Add | Opcode::Sub | Opcode::Mul => {
                // Load R[B] -> rax, strip tag (shl 16; sar 16)
                emit_x64_load_rax(&mut out, inst.b);
                // shl rax, 16; sar rax, 16
                out.extend_from_slice(&[0x48, 0xC1, 0xE0, 0x10, 0x48, 0xC1, 0xF8, 0x10]);
                // Load R[C] -> rcx, strip tag (shl 16; sar 16)
                emit_x64_load_rcx(&mut out, inst.c);
                out.extend_from_slice(&[0x48, 0xC1, 0xE1, 0x10, 0x48, 0xC1, 0xF9, 0x10]);
                match op {
                    Opcode::Add => out.extend_from_slice(&[0x48, 0x01, 0xC8]), // add rax, rcx
                    Opcode::Sub => out.extend_from_slice(&[0x48, 0x29, 0xC8]), // sub rax, rcx
                    Opcode::Mul => out.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC1]), // imul rax, rcx
                    _ => return None,
                }
                // Re-tag as 48-bit NaN-boxed int:
                // movabs rcx, 0x0000_FFFF_FFFF_FFFF; and rax, rcx
                out.extend_from_slice(&[0x48, 0xB9]);
                out.extend_from_slice(&0x0000_FFFF_FFFF_FFFFu64.to_le_bytes());
                out.extend_from_slice(&[0x48, 0x21, 0xC8]);
                // movabs rcx, 0x7FF9_0000_0000_0000; or rax, rcx
                out.extend_from_slice(&[0x48, 0xB9]);
                out.extend_from_slice(&0x7FF9_0000_0000_0000u64.to_le_bytes());
                out.extend_from_slice(&[0x48, 0x09, 0xC8]);
                emit_x64_store_reg(&mut out, inst.a);
            }
            Opcode::Ret => {
                emit_x64_load_rax(&mut out, inst.a);
                out.push(0xC3); // ret
            }
            _ => return None,
        }
    }

    Some(out)
}

#[cfg(target_arch = "x86_64")]
fn emit_x64_load_rax(out: &mut Vec<u8>, reg: u16) {
    let disp = i32::from(reg) * 8;
    out.extend_from_slice(&[0x48, 0x8B, 0x86]); // mov rax, [rsi + disp32]
    out.extend_from_slice(&disp.to_le_bytes());
}

#[cfg(target_arch = "x86_64")]
fn emit_x64_load_rcx(out: &mut Vec<u8>, reg: u16) {
    let disp = i32::from(reg) * 8;
    out.extend_from_slice(&[0x48, 0x8B, 0x8E]); // mov rcx, [rsi + disp32]
    out.extend_from_slice(&disp.to_le_bytes());
}

#[cfg(target_arch = "x86_64")]
fn emit_x64_store_reg(out: &mut Vec<u8>, reg: u16) {
    let disp = i32::from(reg) * 8;
    out.extend_from_slice(&[0x48, 0x89, 0x86]); // mov [rsi + disp32], rax
    out.extend_from_slice(&disp.to_le_bytes());
}

/// Minimal AArch64 AAPCS64 baseline emitter (`x0 = ctx`, `x1 = regs`, return `x0`).
#[cfg(target_arch = "aarch64")]
fn emit_aarch64(chunk: &Chunk) -> Option<Vec<u8>> {
    let mut words: Vec<u32> = Vec::with_capacity(chunk.code.len() * 8 + 8);
    let mut pc = 0usize;

    while pc < chunk.code.len() {
        let inst = Instruction::decode(&chunk.code, &mut pc).ok()?;
        let op = Opcode::from_u16(inst.opcode)?;
        match op {
            Opcode::Nop => words.push(0xD503_201F), // nop
            Opcode::LoadInt => {
                let bits = Value::from_inline_int(i64::from(inst.sbx()))?.to_bits();
                emit_a64_mov_imm64(&mut words, 9, bits); // x9 = bits
                emit_a64_str(&mut words, 9, inst.a)?;
            }
            Opcode::Move => {
                emit_a64_ldr(&mut words, 9, inst.b)?;
                emit_a64_str(&mut words, 9, inst.a)?;
            }
            Opcode::Add | Opcode::Sub | Opcode::Mul => {
                emit_a64_ldr(&mut words, 9, inst.b)?;
                emit_a64_ldr(&mut words, 10, inst.c)?;
                // sbfx x9, x9, #0, #48 -> 0x9340_BC00 | (rn<<5) | rd (imms=47=0x2F)
                words.push(0x9340_BC00 | (9 << 5) | 9);
                words.push(0x9340_BC00 | (10 << 5) | 10);
                match op {
                    Opcode::Add => words.push(0x8B0A_0129), // add x9, x9, x10
                    Opcode::Sub => words.push(0xCB0A_0129), // sub x9, x9, x10
                    Opcode::Mul => words.push(0x9B0A_7D29), // mul x9, x9, x10
                    _ => return None,
                }
                // Re-tag: and x9, x9, #0x0000_FFFF_FFFF_FFFF; orr with TAG_INT
                emit_a64_mov_imm64(&mut words, 11, 0x0000_FFFF_FFFF_FFFF);
                words.push(0x8A0B_0129); // and x9, x9, x11
                emit_a64_mov_imm64(&mut words, 11, 0x7FF9_0000_0000_0000);
                words.push(0xAA0B_0129); // orr x9, x9, x11
                emit_a64_str(&mut words, 9, inst.a)?;
            }
            Opcode::Ret => {
                emit_a64_ldr(&mut words, 0, inst.a)?; // ldr x0, [x1, #a*8]
                words.push(0xD65F_03C0); // ret
            }
            _ => return None,
        }
    }

    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    Some(bytes)
}

#[cfg(target_arch = "aarch64")]
fn emit_a64_mov_imm64(words: &mut Vec<u32>, rd: u32, val: u64) {
    let p0 = (val & 0xFFFF) as u32;
    let p1 = ((val >> 16) & 0xFFFF) as u32;
    let p2 = ((val >> 32) & 0xFFFF) as u32;
    let p3 = ((val >> 48) & 0xFFFF) as u32;
    words.push(0xD280_0000 | (p0 << 5) | rd); // movz xd, p0
    words.push(0xF2A0_0000 | (p1 << 5) | rd); // movk xd, p1, lsl #16
    words.push(0xF2C0_0000 | (p2 << 5) | rd); // movk xd, p2, lsl #32
    words.push(0xF2E0_0000 | (p3 << 5) | rd); // movk xd, p3, lsl #48
}

#[cfg(target_arch = "aarch64")]
fn emit_a64_ldr(words: &mut Vec<u32>, rt: u32, reg: u16) -> Option<()> {
    if reg > 4095 {
        return None;
    }
    let imm12 = u32::from(reg);
    words.push(0xF940_0020 | (imm12 << 10) | rt); // ldr xt, [x1, #reg*8]
    Some(())
}

#[cfg(target_arch = "aarch64")]
fn emit_a64_str(words: &mut Vec<u32>, rt: u32, reg: u16) -> Option<()> {
    if reg > 4095 {
        return None;
    }
    let imm12 = u32::from(reg);
    words.push(0xF900_0020 | (imm12 << 10) | rt); // str xt, [x1, #reg*8]
    Some(())
}
