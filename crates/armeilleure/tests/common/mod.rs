// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

#![allow(dead_code)]
//! Unicorn Engine test harness for validating ARM instruction semantics.
//!
//! Provides a reusable `UnicornAArch64` wrapper that:
//! - Sets up a Unicorn AArch64 emulator with code and data memory regions
//! - Provides ergonomic register read/write for GP, SIMD, and system registers
//! - Executes single instructions and returns the resulting state
//! - Compares state between test expectations and Unicorn results
//!
//! This module is the foundation for all instruction validation tests.

use std::mem::ManuallyDrop;
use std::sync::RwLock;

use unicorn_engine::RegisterARM64;
use unicorn_engine::Unicorn;
use unicorn_engine::unicorn_const::{Arch, Mode, Prot};

/// Code and data region base addresses.
const CODE_BASE: u64 = 0x1_0000;
const DATA_BASE: u64 = 0x2_0000;
/// Region sizes (64 KiB each).
const REGION_SIZE: u64 = 0x1_0000;

/// PSTATE flag bit positions.
pub const PSTATE_N: u32 = 31;
pub const PSTATE_Z: u32 = 30;
pub const PSTATE_C: u32 = 29;
pub const PSTATE_V: u32 = 28;

/// Unicorn's `UC_CPU_ARM64_MAX` model: every extension QEMU implements,
/// including `FEAT_RDM`, `FEAT_FP16`, `FEAT_DotProd` and `FEAT_PAuth`.
const CPU_MODEL_MAX: i32 = 3;

/// Locked for reading while an emulator may generate code, and for writing while one
/// is destroyed.
///
/// On Windows, Unicorn commits the memory for generated code in a vectored exception
/// handler. Each emulator has its own, but all of them see the exceptions of every
/// thread, and destroying an emulator frees its handler even if another thread is
/// running it. That crashes the process, now and then.
static EXCEPTION_HANDLERS: RwLock<()> = RwLock::new(());

/// AArch64 emulator wrapper for instruction validation.
pub struct UnicornAArch64<'a> {
    emu: ManuallyDrop<Unicorn<'a, ()>>,
}

impl Drop for UnicornAArch64<'_> {
    fn drop(&mut self) {
        let _guard = EXCEPTION_HANDLERS.write().unwrap();
        // SAFETY: not used again after this.
        unsafe { ManuallyDrop::drop(&mut self.emu) };
    }
}

impl<'a> UnicornAArch64<'a> {
    /// Create a new AArch64 Unicorn emulator with code and data regions mapped.
    pub fn new() -> Self {
        let _guard = EXCEPTION_HANDLERS.read().unwrap();
        let emu = Unicorn::new(Arch::ARM64, Mode::LITTLE_ENDIAN)
            .expect("failed to create Unicorn instance");
        Self::with_emulator(emu)
    }

    /// Like [`Self::new`], on the CPU model with every optional extension.
    pub fn new_max() -> Self {
        let _guard = EXCEPTION_HANDLERS.read().unwrap();
        let mut emu = Unicorn::new(Arch::ARM64, Mode::LITTLE_ENDIAN)
            .expect("failed to create Unicorn instance");
        emu.ctl_set_cpu_model(CPU_MODEL_MAX)
            .expect("failed to select the max CPU model");
        Self::with_emulator(emu)
    }

    fn with_emulator(mut emu: Unicorn<'a, ()>) -> Self {
        // Map code region (read + execute).
        emu.mem_map(CODE_BASE, REGION_SIZE, Prot::READ | Prot::EXEC)
            .expect("failed to map code region");
        // Map data region (read + write).
        emu.mem_map(DATA_BASE, REGION_SIZE, Prot::READ | Prot::WRITE)
            .expect("failed to map data region");

        // Enable FP/SIMD: CPACR_EL1 = 0x00300000 (FPEN = 0b11).
        emu.reg_write(RegisterARM64::CPACR_EL1, 0x0030_0000)
            .expect("failed to set CPACR_EL1");

        Self {
            emu: ManuallyDrop::new(emu),
        }
    }

    /// Forget all translated code, as needed before running different opcodes at
    /// an address that has already been executed.
    pub fn flush_code(&mut self) {
        let _guard = EXCEPTION_HANDLERS.read().unwrap();
        self.emu
            .ctl_flush_tb()
            .expect("failed to flush translated code");
    }

    /// Write a 32-bit opcode at the given address.
    pub fn write_opcode(&mut self, address: u64, opcode: u32) {
        self.emu
            .mem_write(address, &opcode.to_le_bytes())
            .expect("failed to write opcode");
    }

    /// Write data bytes to the data region at offset.
    pub fn write_data(&mut self, offset: u64, data: &[u8]) {
        self.emu
            .mem_write(DATA_BASE + offset, data)
            .expect("failed to write data");
    }

    /// Read data bytes from the data region at offset.
    pub fn read_data(&self, offset: u64, size: usize) -> Vec<u8> {
        self.emu
            .mem_read_as_vec(DATA_BASE + offset, size)
            .expect("failed to read data")
    }

    /// Set a general-purpose register (X0 - X30).
    pub fn set_x(&mut self, index: usize, value: u64) {
        let reg = x_reg(index);
        self.emu
            .reg_write(reg, value)
            .expect("failed to write X reg");
    }

    /// Get a general-purpose register (X0 - X30).
    pub fn get_x(&self, index: usize) -> u64 {
        let reg = x_reg(index);
        self.emu.reg_read(reg).expect("failed to read X reg")
    }

    /// Set the Stack Pointer.
    pub fn set_sp(&mut self, value: u64) {
        self.emu
            .reg_write(RegisterARM64::SP, value)
            .expect("failed to write SP");
    }

    /// Get the Stack Pointer.
    pub fn get_sp(&self) -> u64 {
        self.emu
            .reg_read(RegisterARM64::SP)
            .expect("failed to read SP")
    }

    /// Set PC.
    pub fn set_pc(&mut self, value: u64) {
        self.emu
            .reg_write(RegisterARM64::PC, value)
            .expect("failed to write PC");
    }

    /// Get PC.
    pub fn get_pc(&self) -> u64 {
        self.emu
            .reg_read(RegisterARM64::PC)
            .expect("failed to read PC")
    }

    /// Set a SIMD/FP register (Q0-Q31) as two 64-bit halves (lo, hi).
    pub fn set_q(&mut self, index: usize, lo: u64, hi: u64) {
        let reg = q_reg(index);
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&lo.to_le_bytes());
        bytes[8..].copy_from_slice(&hi.to_le_bytes());
        self.emu
            .reg_write_long(reg, &bytes)
            .expect("failed to write Q reg");
    }

    /// Get a SIMD/FP register (Q0-Q31) as two 64-bit halves (lo, hi).
    pub fn get_q(&self, index: usize) -> (u64, u64) {
        let reg = q_reg(index);
        let bytes = self.emu.reg_read_long(reg).expect("failed to read Q reg");
        assert!(bytes.len() >= 16, "Q register read returned < 16 bytes");
        let lo = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let hi = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        (lo, hi)
    }

    /// Set NZCV flags via NZCV register.
    pub fn set_nzcv(&mut self, n: bool, z: bool, c: bool, v: bool) {
        let mut pstate = self.get_pstate();
        pstate = set_bit(pstate, PSTATE_N, n);
        pstate = set_bit(pstate, PSTATE_Z, z);
        pstate = set_bit(pstate, PSTATE_C, c);
        pstate = set_bit(pstate, PSTATE_V, v);
        self.set_pstate(pstate);
    }

    /// Get NZCV flags as (N, Z, C, V).
    pub fn get_nzcv(&self) -> (bool, bool, bool, bool) {
        let pstate = self.get_pstate();
        (
            (pstate >> PSTATE_N) & 1 != 0,
            (pstate >> PSTATE_Z) & 1 != 0,
            (pstate >> PSTATE_C) & 1 != 0,
            (pstate >> PSTATE_V) & 1 != 0,
        )
    }

    /// Set PSTATE (NZCV register in Unicorn).
    pub fn set_pstate(&mut self, value: u32) {
        self.emu
            .reg_write(RegisterARM64::PSTATE, u64::from(value))
            .expect("failed to write PSTATE");
    }

    /// Get PSTATE.
    pub fn get_pstate(&self) -> u32 {
        self.emu
            .reg_read(RegisterARM64::PSTATE)
            .expect("failed to read PSTATE") as u32
    }

    /// Set FPCR.
    pub fn set_fpcr(&mut self, value: u32) {
        self.emu
            .reg_write(RegisterARM64::FPCR, u64::from(value))
            .expect("failed to write FPCR");
    }

    /// Get FPCR.
    pub fn get_fpcr(&self) -> u32 {
        self.emu
            .reg_read(RegisterARM64::FPCR)
            .expect("failed to read FPCR") as u32
    }

    /// Set FPSR.
    pub fn set_fpsr(&mut self, value: u32) {
        self.emu
            .reg_write(RegisterARM64::FPSR, u64::from(value))
            .expect("failed to write FPSR");
    }

    /// Get FPSR.
    pub fn get_fpsr(&self) -> u32 {
        self.emu
            .reg_read(RegisterARM64::FPSR)
            .expect("failed to read FPSR") as u32
    }

    /// Execute a single opcode. Writes the opcode at CODE_BASE, sets PC,
    /// and runs for exactly 1 instruction.
    pub fn run_single(&mut self, opcode: u32) {
        self.write_opcode(CODE_BASE, opcode);
        let _guard = EXCEPTION_HANDLERS.read().unwrap();
        self.emu
            .emu_start(CODE_BASE, CODE_BASE + 4, 0, 1)
            .expect("unicorn emu_start failed");
    }

    /// Execute multiple opcodes sequentially. Writes them at CODE_BASE and
    /// runs for `count` instructions.
    pub fn run_opcodes(&mut self, opcodes: &[u32]) {
        for (i, &op) in opcodes.iter().enumerate() {
            self.write_opcode(CODE_BASE + (i as u64) * 4, op);
        }
        let _guard = EXCEPTION_HANDLERS.read().unwrap();
        self.emu
            .emu_start(
                CODE_BASE,
                CODE_BASE + (opcodes.len() as u64) * 4,
                0,
                opcodes.len(),
            )
            .expect("unicorn emu_start failed");
    }

    /// Execute a block that may contain internal branches/loops. Writes
    /// `opcodes` at `CODE_BASE` and runs until PC reaches the final opcode --
    /// the terminating `RET`, which is *not* executed (it would branch to X30) --
    /// bounded by `max_insns` instructions so a miscompiled loop cannot hang.
    pub fn run_block(&mut self, opcodes: &[u32], max_insns: usize) {
        for (i, &op) in opcodes.iter().enumerate() {
            self.write_opcode(CODE_BASE + (i as u64) * 4, op);
        }
        let ret_addr = CODE_BASE + ((opcodes.len() - 1) as u64) * 4;
        let _guard = EXCEPTION_HANDLERS.read().unwrap();
        self.emu
            .emu_start(CODE_BASE, ret_addr, 0, max_insns)
            .expect("unicorn emu_start failed");
    }

    /// The code base address.
    pub const fn code_base() -> u64 {
        CODE_BASE
    }

    /// The data base address.
    pub const fn data_base() -> u64 {
        DATA_BASE
    }
}

/// Map a GP register index (0-30) to a Unicorn register.
fn x_reg(index: usize) -> RegisterARM64 {
    match index {
        0 => RegisterARM64::X0,
        1 => RegisterARM64::X1,
        2 => RegisterARM64::X2,
        3 => RegisterARM64::X3,
        4 => RegisterARM64::X4,
        5 => RegisterARM64::X5,
        6 => RegisterARM64::X6,
        7 => RegisterARM64::X7,
        8 => RegisterARM64::X8,
        9 => RegisterARM64::X9,
        10 => RegisterARM64::X10,
        11 => RegisterARM64::X11,
        12 => RegisterARM64::X12,
        13 => RegisterARM64::X13,
        14 => RegisterARM64::X14,
        15 => RegisterARM64::X15,
        16 => RegisterARM64::X16,
        17 => RegisterARM64::X17,
        18 => RegisterARM64::X18,
        19 => RegisterARM64::X19,
        20 => RegisterARM64::X20,
        21 => RegisterARM64::X21,
        22 => RegisterARM64::X22,
        23 => RegisterARM64::X23,
        24 => RegisterARM64::X24,
        25 => RegisterARM64::X25,
        26 => RegisterARM64::X26,
        27 => RegisterARM64::X27,
        28 => RegisterARM64::X28,
        29 => RegisterARM64::X29,
        30 => RegisterARM64::X30,
        _ => panic!("invalid X register index: {index}"),
    }
}

/// Map a SIMD register index (0-31) to a Unicorn Q register.
fn q_reg(index: usize) -> RegisterARM64 {
    match index {
        0 => RegisterARM64::Q0,
        1 => RegisterARM64::Q1,
        2 => RegisterARM64::Q2,
        3 => RegisterARM64::Q3,
        4 => RegisterARM64::Q4,
        5 => RegisterARM64::Q5,
        6 => RegisterARM64::Q6,
        7 => RegisterARM64::Q7,
        8 => RegisterARM64::Q8,
        9 => RegisterARM64::Q9,
        10 => RegisterARM64::Q10,
        11 => RegisterARM64::Q11,
        12 => RegisterARM64::Q12,
        13 => RegisterARM64::Q13,
        14 => RegisterARM64::Q14,
        15 => RegisterARM64::Q15,
        16 => RegisterARM64::Q16,
        17 => RegisterARM64::Q17,
        18 => RegisterARM64::Q18,
        19 => RegisterARM64::Q19,
        20 => RegisterARM64::Q20,
        21 => RegisterARM64::Q21,
        22 => RegisterARM64::Q22,
        23 => RegisterARM64::Q23,
        24 => RegisterARM64::Q24,
        25 => RegisterARM64::Q25,
        26 => RegisterARM64::Q26,
        27 => RegisterARM64::Q27,
        28 => RegisterARM64::Q28,
        29 => RegisterARM64::Q29,
        30 => RegisterARM64::Q30,
        31 => RegisterARM64::Q31,
        _ => panic!("invalid Q register index: {index}"),
    }
}

fn set_bit(value: u32, bit: u32, set: bool) -> u32 {
    if set {
        value | (1 << bit)
    } else {
        value & !(1 << bit)
    }
}
