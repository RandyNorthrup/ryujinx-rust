// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Atmosphère `dmnt:cht` cheat parser, complete bytecode VM, and 60 Hz runtime
//! execution engine.
//!
//! Supports standard Atmosphère cheat files located at
//! `<data_dir>/mods/contents/<title_id>/cheats/<build_id>.txt` and
//! `<data_dir>/games/<title_id>/cheats/<build_id>.txt`, implementing all
//! Atmosphère Cheat VM code types (`0`, `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8`,
//! `9`, `A`, `C0`, `C1`, `C2`, `C3`, `FF0`, `FF1`, `FFF`).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use parking_lot::Mutex;
use ryujinx_cpu::GuestMemoryView;
use ryujinx_horizon::services::dmnt::SharedCheatManager;
use ryujinx_horizon::services::hid::service::HidState;

/// Upper bound on executed VM instructions per cheat per tick to prevent
/// malformed infinite loops from freezing the emulator.
const MAX_VM_STEPS: usize = 100_000;

/// Number of general-purpose, save, and loop registers in the Atmosphère VM.
const NUM_REGS: usize = 16;
/// Number of persistent static registers in the Atmosphère VM.
const NUM_STATIC_REGS: usize = 128;

/// One parsed cheat block (`[Cheat Name]` or `{Master Code}`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheatDefinition {
    /// Human-readable title inside `[...]` or `{...}`.
    pub name: String,
    /// `true` for `{Master Code}` blocks that execute automatically before
    /// regular cheats.
    pub master: bool,
    /// Raw 32-bit Atmosphère VM instruction words.
    pub instructions: Vec<u32>,
}

/// Guest address-space base addresses used by Atmosphère memory-type selectors
/// (`0 = Main`, `1 = Heap`, `2 = Alias`, `3 = ASLR`).
#[allow(clippy::struct_field_names)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CheatMemoryRegions {
    /// Base virtual address of the `main` NSO module.
    pub main_base: u64,
    /// Base virtual address of the process heap region.
    pub heap_base: u64,
    /// Base virtual address of the process alias region.
    pub alias_base: u64,
    /// Base virtual address of the process ASLR region.
    pub aslr_base: u64,
}

impl CheatMemoryRegions {
    #[must_use]
    const fn base_for(self, mem_type: u32) -> Option<u64> {
        match mem_type {
            0 => Some(self.main_base),
            1 => Some(self.heap_base),
            2 => Some(self.alias_base),
            3 => Some(self.aslr_base),
            _ => None,
        }
    }
}

/// Abstract guest memory interface used by [`CheatVm`].
pub trait CheatMemory {
    /// Reads `buf.len()` bytes starting at guest virtual address `addr`.
    fn read_bytes(&self, addr: u64, buf: &mut [u8]) -> bool;
    /// Writes `data` starting at guest virtual address `addr`.
    fn write_bytes(&mut self, addr: u64, data: &[u8]) -> bool;
}

impl CheatMemory for GuestMemoryView {
    fn read_bytes(&self, addr: u64, buf: &mut [u8]) -> bool {
        if !self.is_mapped(addr) {
            return false;
        }
        self.read(addr, buf);
        true
    }

    fn write_bytes(&mut self, addr: u64, data: &[u8]) -> bool {
        if !self.is_mapped(addr) {
            return false;
        }
        self.write(addr, data);
        true
    }
}

/// Parses an Atmosphère `.txt` cheat file containing `[Name]` and `{Master}`
/// sections with 8-hex-digit instruction words.
#[must_use]
pub fn parse_cheat_file(text: &str) -> Vec<CheatDefinition> {
    let mut cheats = Vec::new();
    let mut current: Option<CheatDefinition> = None;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with("//") || line.starts_with('#') {
            continue;
        }
        if let Some(name) = line.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            if let Some(done) = current.take() {
                if !done.instructions.is_empty() {
                    cheats.push(done);
                }
            }
            current = Some(CheatDefinition {
                name: name.trim().to_owned(),
                master: false,
                instructions: Vec::new(),
            });
            continue;
        }
        if let Some(name) = line.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
            if let Some(done) = current.take() {
                if !done.instructions.is_empty() {
                    cheats.push(done);
                }
            }
            current = Some(CheatDefinition {
                name: name.trim().to_owned(),
                master: true,
                instructions: Vec::new(),
            });
            continue;
        }
        if let Some(ref mut def) = current {
            for tok in line.split_whitespace() {
                if tok.starts_with("//") || tok.starts_with('#') {
                    break;
                }
                if tok.len() == 8 {
                    if let Ok(word) = u32::from_str_radix(tok, 16) {
                        def.instructions.push(word);
                    }
                }
            }
        }
    }

    if let Some(done) = current {
        if !done.instructions.is_empty() {
            cheats.push(done);
        }
    }
    cheats
}

/// Discovers Atmosphère `.txt` cheat files for `title_id` under
/// `<data_dir>/mods/contents/<base_tid>/cheats/` and
/// `<data_dir>/games/<base_tid>/cheats/`.
///
/// When `build_id_hex` is `Some`, only files whose stem matches `build_id_hex`
/// (case-insensitive prefix/full match) are loaded; when `None` (e.g. in the
/// desktop GUI before launching the ROM), all `.txt` files in those folders are
/// aggregated so the user can toggle cheats ahead of launch.
#[must_use]
pub fn discover_title_cheats(
    data_dir: &Path,
    title_id: u64,
    build_id_hex: Option<&str>,
) -> Vec<CheatDefinition> {
    let base_tid = title_id & !0xF;
    let search_dirs = [
        data_dir.join(format!("mods/contents/{base_tid:016x}/cheats")),
        data_dir.join(format!("mods/contents/{title_id:016x}/cheats")),
        data_dir.join(format!("games/{base_tid:016x}/cheats")),
        data_dir.join(format!("games/{title_id:016x}/cheats")),
    ];

    let mut files: Vec<PathBuf> = Vec::new();
    for dir in search_dirs {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("txt"))
            {
                if let Some(bid) = build_id_hex {
                    let stem = p
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or_default()
                        .trim();
                    if !stem_matches_build_id(stem, bid) {
                        continue;
                    }
                }
                if !files.contains(&p) {
                    files.push(p);
                }
            }
        }
    }
    files.sort();

    let mut out = Vec::new();
    for path in files {
        if let Ok(text) = std::fs::read_to_string(&path) {
            out.extend(parse_cheat_file(&text));
        }
    }
    out
}

fn stem_matches_build_id(stem: &str, bid: &str) -> bool {
    let s: String = stem
        .chars()
        .filter(char::is_ascii_hexdigit)
        .map(|c| c.to_ascii_uppercase())
        .collect();
    let b: String = bid
        .chars()
        .filter(char::is_ascii_hexdigit)
        .map(|c| c.to_ascii_uppercase())
        .collect();
    if s.len() < 8 || b.len() < 8 {
        return false;
    }
    b.starts_with(&s) || s.starts_with(&b)
}

/// Atmosphère Cheat VM state (registers, save registers, persistent static
/// registers, and loop counters).
#[derive(Debug, Clone)]
pub struct CheatVm {
    regs: [u64; NUM_REGS],
    saved_regs: [u64; NUM_REGS],
    static_regs: [u64; NUM_STATIC_REGS],
    loop_counts: [u32; NUM_REGS],
    loop_starts: [usize; NUM_REGS],
    /// Whether the last executed opcode requested pausing the guest (`0xFF0`).
    pub pause_requested: bool,
    /// Whether the last executed opcode requested resuming the guest (`0xFF1`).
    pub resume_requested: bool,
}

impl Default for CheatVm {
    fn default() -> Self {
        Self {
            regs: [0; NUM_REGS],
            saved_regs: [0; NUM_REGS],
            static_regs: [0; NUM_STATIC_REGS],
            loop_counts: [0; NUM_REGS],
            loop_starts: [0; NUM_REGS],
            pause_requested: false,
            resume_requested: false,
        }
    }
}

impl CheatVm {
    /// Creates a fresh Atmosphère Cheat VM instance.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets per-tick working registers while preserving `static_regs`.
    pub const fn reset_tick_state(&mut self) {
        self.regs = [0; NUM_REGS];
        self.saved_regs = [0; NUM_REGS];
        self.loop_counts = [0; NUM_REGS];
        self.loop_starts = [0; NUM_REGS];
        self.pause_requested = false;
        self.resume_requested = false;
    }

    /// Returns the current value of VM register `idx` (`0..16`).
    #[must_use]
    pub const fn reg(&self, idx: usize) -> u64 {
        self.regs[idx & 0xF]
    }

    /// Executes one cheat's bytecode instructions against `mem`.
    #[allow(clippy::too_many_lines)]
    pub fn execute<M: CheatMemory>(
        &mut self,
        instructions: &[u32],
        regions: CheatMemoryRegions,
        keys_down: u64,
        mem: &mut M,
    ) {
        let mut pc = 0usize;
        let mut cond_depth = 0usize;
        let mut skip_depth = 0usize;
        let mut steps = 0usize;

        while pc < instructions.len() && steps < MAX_VM_STEPS {
            steps += 1;
            let op0 = instructions[pc];
            let mut opcode = (op0 >> 28) & 0xF;
            if opcode >= 0xC {
                opcode = (opcode << 4) | ((op0 >> 24) & 0xF);
                if opcode == 0xFF {
                    opcode = (opcode << 4) | ((op0 >> 20) & 0xF);
                }
            }

            // Compute full instruction length in 32-bit words so we can cleanly
            // advance or skip inside false conditional branches.
            let len = instruction_word_len(op0, opcode);
            if pc + len > instructions.len() {
                break;
            }

            if skip_depth > 0 {
                match opcode {
                    0x1 | 0x8 | 0xC0 => {
                        skip_depth += 1;
                    }
                    0x2 => {
                        let is_else = ((op0 >> 24) & 0xF) == 1;
                        if is_else {
                            if skip_depth == 1 {
                                skip_depth = 0;
                                cond_depth += 1;
                            }
                        } else {
                            skip_depth -= 1;
                        }
                    }
                    _ => {}
                }
                pc += len;
                continue;
            }

            match opcode {
                // 0TMR00AA AAAAAAAA VVVVVVVV [VVVVVVVV] : Store static value to memory.
                0x0 => {
                    let width = ((op0 >> 24) & 0xF) as usize;
                    let mem_type = (op0 >> 20) & 0xF;
                    let reg_idx = ((op0 >> 16) & 0xF) as usize;
                    let addr_hi = u64::from(op0 & 0xFF);
                    let addr_lo = u64::from(instructions[pc + 1]);
                    let offset = (addr_hi << 32) | addr_lo;
                    let value = read_imm(instructions, pc + 2, width);
                    if let Some(base) = regions.base_for(mem_type) {
                        let addr = base.wrapping_add(offset).wrapping_add(self.regs[reg_idx]);
                        write_sized(mem, addr, width, value);
                    }
                }
                // 1TMC00AA AAAAAAAA VVVVVVVV [VVVVVVVV] : Begin memory conditional.
                0x1 => {
                    let width = ((op0 >> 24) & 0xF) as usize;
                    let mem_type = (op0 >> 20) & 0xF;
                    let cond = (op0 >> 16) & 0xF;
                    let addr_hi = u64::from(op0 & 0xFF);
                    let addr_lo = u64::from(instructions[pc + 1]);
                    let offset = (addr_hi << 32) | addr_lo;
                    let rhs = read_imm(instructions, pc + 2, width);
                    let lhs = regions
                        .base_for(mem_type)
                        .and_then(|base| read_sized(mem, base.wrapping_add(offset), width))
                        .unwrap_or(0);
                    if eval_condition(cond, lhs, rhs, width) {
                        cond_depth += 1;
                    } else {
                        skip_depth = 1;
                    }
                }
                // 2X000000 : EndIf (X=0) / Else (X=1).
                0x2 => {
                    let is_else = ((op0 >> 24) & 0xF) == 1;
                    if is_else {
                        if cond_depth > 0 {
                            cond_depth -= 1;
                            skip_depth = 1;
                        }
                    } else {
                        cond_depth = cond_depth.saturating_sub(1);
                    }
                }
                // 300R0000 VVVVVVVV (begin) / 310R0000 (end) : Loop.
                0x3 => {
                    let is_end = ((op0 >> 24) & 0xF) != 0;
                    let reg_idx = ((op0 >> 16) & 0xF) as usize;
                    if is_end {
                        if self.loop_counts[reg_idx] > 1 {
                            self.loop_counts[reg_idx] -= 1;
                            pc = self.loop_starts[reg_idx];
                            continue;
                        }
                        self.loop_counts[reg_idx] = 0;
                    } else {
                        let count = instructions[pc + 1];
                        self.loop_counts[reg_idx] = count;
                        self.loop_starts[reg_idx] = pc + len;
                        if count == 0 {
                            // Skip loop body until matching 310R0000.
                            if let Some(end_pc) = find_loop_end(instructions, pc + len, reg_idx) {
                                pc = end_pc + 1;
                                continue;
                            }
                        }
                    }
                }
                // 400R0000 VVVVVVVV VVVVVVVV : Load 64-bit immediate into register.
                0x4 => {
                    let reg_idx = ((op0 >> 16) & 0xF) as usize;
                    let hi = u64::from(instructions[pc + 1]);
                    let lo = u64::from(instructions[pc + 2]);
                    self.regs[reg_idx] = (hi << 32) | lo;
                }
                // 5TMR00AA AAAAAAAA : Load register with memory.
                0x5 => {
                    let width = ((op0 >> 24) & 0xF) as usize;
                    let mem_type = (op0 >> 20) & 0xF;
                    let reg_idx = ((op0 >> 16) & 0xF) as usize;
                    let load_from_reg = ((op0 >> 12) & 0xF) != 0;
                    let addr_hi = u64::from(op0 & 0xFF);
                    let addr_lo = u64::from(instructions[pc + 1]);
                    let offset = (addr_hi << 32) | addr_lo;
                    let addr = if load_from_reg {
                        Some(self.regs[reg_idx].wrapping_add(offset))
                    } else {
                        regions.base_for(mem_type).map(|b| b.wrapping_add(offset))
                    };
                    if let Some(addr) = addr {
                        if let Some(val) = read_sized(mem, addr, width) {
                            self.regs[reg_idx] = val;
                        }
                    }
                }
                // 6T0RIor0 VVVVVVVV VVVVVVVV : Store static value to register address.
                0x6 => {
                    let width = ((op0 >> 24) & 0xF) as usize;
                    let reg_idx = ((op0 >> 16) & 0xF) as usize;
                    let inc_reg = ((op0 >> 12) & 0xF) != 0;
                    let use_off_reg = ((op0 >> 8) & 0xF) != 0;
                    let off_reg = ((op0 >> 4) & 0xF) as usize;
                    let hi = u64::from(instructions[pc + 1]);
                    let lo = u64::from(instructions[pc + 2]);
                    let value = (hi << 32) | lo;
                    let addr = if use_off_reg {
                        self.regs[reg_idx].wrapping_add(self.regs[off_reg])
                    } else {
                        self.regs[reg_idx]
                    };
                    write_sized(mem, addr, width, value);
                    if inc_reg {
                        self.regs[reg_idx] = self.regs[reg_idx].wrapping_add(width as u64);
                    }
                }
                // 7T0RC000 VVVVVVVV : Legacy register arithmetic.
                0x7 => {
                    let width = ((op0 >> 24) & 0xF) as usize;
                    let reg_idx = ((op0 >> 16) & 0xF) as usize;
                    let math_op = (op0 >> 12) & 0xF;
                    let imm = u64::from(instructions[pc + 1]);
                    self.regs[reg_idx] = apply_arith(math_op, self.regs[reg_idx], imm, width);
                }
                // 8kkkkkkk : Begin keypad conditional.
                0x8 => {
                    let mask = u64::from(op0 & 0x0FFF_FFFF);
                    if (keys_down & mask) == mask {
                        cond_depth += 1;
                    } else {
                        skip_depth = 1;
                    }
                }
                // 9TCRSIs0 [VVVVVVVV [VVVVVVVV]] : Register arithmetic.
                0x9 => {
                    let width = ((op0 >> 24) & 0xF) as usize;
                    let math_op = (op0 >> 20) & 0xF;
                    let dst = ((op0 >> 16) & 0xF) as usize;
                    let lhs_reg = ((op0 >> 12) & 0xF) as usize;
                    let use_imm = ((op0 >> 8) & 0xF) != 0;
                    let rhs_reg = ((op0 >> 4) & 0xF) as usize;
                    let rhs = if use_imm {
                        read_imm(instructions, pc + 1, width)
                    } else {
                        self.regs[rhs_reg]
                    };
                    self.regs[dst] = apply_arith(math_op, self.regs[lhs_reg], rhs, width);
                }
                // ATsRIOxa [AAAAAAAA] : Store register to memory.
                0xA => {
                    let width = ((op0 >> 24) & 0xF) as usize;
                    let src_reg = ((op0 >> 20) & 0xF) as usize;
                    let addr_reg = ((op0 >> 16) & 0xF) as usize;
                    let inc_reg = ((op0 >> 12) & 0xF) != 0;
                    let offset_type = (op0 >> 8) & 0xF;
                    let aux = (op0 >> 4) & 0xF;
                    let addr = match offset_type {
                        0 => Some(self.regs[addr_reg]),
                        1 => Some(self.regs[addr_reg].wrapping_add(self.regs[aux as usize])),
                        2 => {
                            let off =
                                (u64::from(op0 & 0xF) << 32) | u64::from(instructions[pc + 1]);
                            Some(self.regs[addr_reg].wrapping_add(off))
                        }
                        3 => regions
                            .base_for(aux)
                            .map(|b| b.wrapping_add(self.regs[addr_reg])),
                        4 => {
                            let off =
                                (u64::from(op0 & 0xF) << 32) | u64::from(instructions[pc + 1]);
                            regions.base_for(aux).map(|b| b.wrapping_add(off))
                        }
                        5 => {
                            let off =
                                (u64::from(op0 & 0xF) << 32) | u64::from(instructions[pc + 1]);
                            regions
                                .base_for(aux)
                                .map(|b| b.wrapping_add(self.regs[addr_reg]).wrapping_add(off))
                        }
                        _ => None,
                    };
                    if let Some(addr) = addr {
                        write_sized(mem, addr, width, self.regs[src_reg]);
                        if inc_reg {
                            self.regs[addr_reg] = self.regs[addr_reg].wrapping_add(width as u64);
                        }
                    }
                }
                // C0TcS0x... : Register conditional block.
                0xC0 => {
                    let width = ((op0 >> 20) & 0xF) as usize;
                    let cond = (op0 >> 16) & 0xF;
                    let lhs_reg = ((op0 >> 12) & 0xF) as usize;
                    let operand_type = (op0 >> 8) & 0xF;
                    let lhs = mask_width(self.regs[lhs_reg], width);
                    let rhs = match operand_type {
                        0 => {
                            let mem_type = (op0 >> 4) & 0xF;
                            let off =
                                (u64::from(op0 & 0xF) << 32) | u64::from(instructions[pc + 1]);
                            regions
                                .base_for(mem_type)
                                .and_then(|b| read_sized(mem, b.wrapping_add(off), width))
                                .unwrap_or(0)
                        }
                        1 => {
                            let mem_type = (op0 >> 4) & 0xF;
                            let off_reg = (op0 & 0xF) as usize;
                            regions
                                .base_for(mem_type)
                                .and_then(|b| {
                                    read_sized(mem, b.wrapping_add(self.regs[off_reg]), width)
                                })
                                .unwrap_or(0)
                        }
                        2 => {
                            let addr_reg = ((op0 >> 4) & 0xF) as usize;
                            let off =
                                (u64::from(op0 & 0xF) << 32) | u64::from(instructions[pc + 1]);
                            read_sized(mem, self.regs[addr_reg].wrapping_add(off), width)
                                .unwrap_or(0)
                        }
                        3 => {
                            let addr_reg = ((op0 >> 4) & 0xF) as usize;
                            let off_reg = (op0 & 0xF) as usize;
                            read_sized(
                                mem,
                                self.regs[addr_reg].wrapping_add(self.regs[off_reg]),
                                width,
                            )
                            .unwrap_or(0)
                        }
                        4 => read_imm(instructions, pc + 1, width),
                        5 => {
                            let rhs_reg = ((op0 >> 4) & 0xF) as usize;
                            mask_width(self.regs[rhs_reg], width)
                        }
                        _ => 0,
                    };
                    if eval_condition(cond, lhs, rhs, width) {
                        cond_depth += 1;
                    } else {
                        skip_depth = 1;
                    }
                }
                // C10D0Sx0 : Save or restore single register.
                0xC1 => {
                    let dst = ((op0 >> 16) & 0xF) as usize;
                    let src = ((op0 >> 8) & 0xF) as usize;
                    let op = (op0 >> 4) & 0xF;
                    match op {
                        0 => self.regs[dst] = self.saved_regs[src],
                        1 => self.saved_regs[dst] = self.regs[src],
                        2 => self.regs[dst] = 0,
                        3 => self.saved_regs[dst] = 0,
                        _ => {}
                    }
                }
                // C2x0MMMM : Save or restore registers by bitmask.
                0xC2 => {
                    let op = (op0 >> 20) & 0xF;
                    let mask = op0 & 0xFFFF;
                    for i in 0..NUM_REGS {
                        if (mask & (1 << i)) != 0 {
                            match op {
                                0 => self.regs[i] = self.saved_regs[i],
                                1 => self.saved_regs[i] = self.regs[i],
                                2 => self.regs[i] = 0,
                                3 => self.saved_regs[i] = 0,
                                _ => {}
                            }
                        }
                    }
                }
                // C3000XXR : Read or write persistent static register.
                0xC3 => {
                    let idx_byte = ((op0 >> 4) & 0xFF) as usize;
                    let reg_idx = (op0 & 0xF) as usize;
                    if idx_byte < NUM_STATIC_REGS {
                        self.regs[reg_idx] = self.static_regs[idx_byte];
                    } else {
                        let sidx = idx_byte - NUM_STATIC_REGS;
                        if sidx < NUM_STATIC_REGS {
                            self.static_regs[sidx] = self.regs[reg_idx];
                        }
                    }
                }
                // FF0 : Pause process.
                0xFF0 => self.pause_requested = true,
                // FF1 : Resume process.
                0xFF1 => self.resume_requested = true,
                // FFF : Debug log.
                0xFFF => {
                    tracing::debug!(
                        opcode = format_args!("{op0:08x}"),
                        "Atmosphere cheat debug log"
                    );
                }
                _ => {}
            }

            pc += len;
        }
    }
}

const fn instruction_word_len(op0: u32, opcode: u32) -> usize {
    match opcode {
        0x0 | 0x1 => {
            let width = (op0 >> 24) & 0xF;
            if width == 8 { 4 } else { 3 }
        }
        0x3 => {
            if ((op0 >> 24) & 0xF) != 0 {
                1
            } else {
                2
            }
        }
        0x4 | 0x6 => 3,
        0x5 | 0x7 => 2,
        0x9 => {
            let use_imm = ((op0 >> 8) & 0xF) != 0;
            if !use_imm {
                1
            } else if ((op0 >> 24) & 0xF) == 8 {
                3
            } else {
                2
            }
        }
        0xA => {
            let offset_type = (op0 >> 8) & 0xF;
            if matches!(offset_type, 2 | 4 | 5) {
                2
            } else {
                1
            }
        }
        0xC0 => {
            let operand_type = (op0 >> 8) & 0xF;
            let width = (op0 >> 20) & 0xF;
            match operand_type {
                0 | 2 => 2,
                4 => {
                    if width == 8 {
                        3
                    } else {
                        2
                    }
                }
                _ => 1,
            }
        }
        0xFFF => {
            let log_type = (op0 >> 12) & 0xF;
            if matches!(log_type, 0 | 2) { 2 } else { 1 }
        }
        _ => 1,
    }
}

fn find_loop_end(instructions: &[u32], mut pc: usize, target_reg: usize) -> Option<usize> {
    while pc < instructions.len() {
        let op0 = instructions[pc];
        let mut opcode = (op0 >> 28) & 0xF;
        if opcode >= 0xC {
            opcode = (opcode << 4) | ((op0 >> 24) & 0xF);
            if opcode == 0xFF {
                opcode = (opcode << 4) | ((op0 >> 20) & 0xF);
            }
        }
        if opcode == 0x3 && ((op0 >> 24) & 0xF) != 0 && (((op0 >> 16) & 0xF) as usize) == target_reg
        {
            return Some(pc);
        }
        let step = instruction_word_len(op0, opcode).max(1);
        pc = pc.saturating_add(step);
    }
    None
}

fn read_imm(instructions: &[u32], idx: usize, width: usize) -> u64 {
    if width == 8 {
        let hi = u64::from(*instructions.get(idx).unwrap_or(&0));
        let lo = u64::from(*instructions.get(idx + 1).unwrap_or(&0));
        (hi << 32) | lo
    } else {
        mask_width(u64::from(*instructions.get(idx).unwrap_or(&0)), width)
    }
}

const fn mask_width(v: u64, width: usize) -> u64 {
    match width {
        1 => v & 0xFF,
        2 => v & 0xFFFF,
        4 => v & 0xFFFF_FFFF,
        _ => v,
    }
}

fn read_sized<M: CheatMemory>(mem: &M, addr: u64, width: usize) -> Option<u64> {
    match width {
        1 => {
            let mut b = [0u8; 1];
            mem.read_bytes(addr, &mut b).then(|| u64::from(b[0]))
        }
        2 => {
            let mut b = [0u8; 2];
            mem.read_bytes(addr, &mut b)
                .then(|| u64::from(u16::from_le_bytes(b)))
        }
        4 => {
            let mut b = [0u8; 4];
            mem.read_bytes(addr, &mut b)
                .then(|| u64::from(u32::from_le_bytes(b)))
        }
        8 => {
            let mut b = [0u8; 8];
            mem.read_bytes(addr, &mut b).then(|| u64::from_le_bytes(b))
        }
        _ => None,
    }
}

fn write_sized<M: CheatMemory>(mem: &mut M, addr: u64, width: usize, val: u64) {
    match width {
        1 => {
            #[allow(clippy::cast_possible_truncation)]
            let b = [val as u8];
            let _ = mem.write_bytes(addr, &b);
        }
        2 => {
            #[allow(clippy::cast_possible_truncation)]
            let b = (val as u16).to_le_bytes();
            let _ = mem.write_bytes(addr, &b);
        }
        4 => {
            #[allow(clippy::cast_possible_truncation)]
            let b = (val as u32).to_le_bytes();
            let _ = mem.write_bytes(addr, &b);
        }
        8 => {
            let b = val.to_le_bytes();
            let _ = mem.write_bytes(addr, &b);
        }
        _ => {}
    }
}

const fn eval_condition(cond: u32, lhs: u64, rhs: u64, width: usize) -> bool {
    let l = mask_width(lhs, width);
    let r = mask_width(rhs, width);
    match cond {
        1 => l > r,
        2 => l >= r,
        3 => l < r,
        4 => l <= r,
        5 => l == r,
        6 => l != r,
        _ => false,
    }
}

#[allow(clippy::cast_possible_truncation)]
fn apply_arith(op: u32, lhs: u64, rhs: u64, width: usize) -> u64 {
    let l = mask_width(lhs, width);
    let r = mask_width(rhs, width);
    let res = match op {
        0 => l.wrapping_add(r),
        1 => l.wrapping_sub(r),
        2 => l.wrapping_mul(r),
        3 => l.wrapping_shl((r & 63) as u32),
        4 => l.wrapping_shr((r & 63) as u32),
        5 => l & r,
        6 => l | r,
        7 => !l,
        8 => l ^ r,
        10..=13 => {
            if width == 8 {
                let a = f64::from_bits(l);
                let b = f64::from_bits(r);
                let out = match op {
                    10 => a + b,
                    11 => a - b,
                    12 => a * b,
                    _ => a / b,
                };
                out.to_bits()
            } else {
                let a = f32::from_bits(l as u32);
                let b = f32::from_bits(r as u32);
                let out = match op {
                    10 => a + b,
                    11 => a - b,
                    12 => a * b,
                    _ => a / b,
                };
                u64::from(out.to_bits())
            }
        }
        _ => l,
    };
    mask_width(res, width)
}

/// Reload source metadata allowing [`CheatEngineHandle::reload_from_disk`] to
/// hot-reload edited Atmosphère `.txt` cheat files mid-game without restarting.
#[derive(Debug, Clone)]
pub struct CheatReloadSource {
    /// Emulator root data directory (`mods/contents/` & `games/`).
    pub data_dir: PathBuf,
    /// Running application title ID.
    pub title_id: u64,
    /// Short hex build ID of the running `main` NSO (when known).
    pub build_id_hex: Option<String>,
    /// When `true`, newly discovered cheats are enabled automatically on reload.
    pub enable_all: bool,
}

/// Live 60 Hz background thread executing enabled Atmosphère cheats against
/// guest memory, synchronized with the Horizon `dmnt:cht` service.
pub struct CheatEngineHandle {
    stop: Arc<AtomicBool>,
    cheats: Arc<Mutex<Vec<CheatDefinition>>>,
    cheat_manager: SharedCheatManager,
    reload_source: Option<CheatReloadSource>,
    thread: Option<JoinHandle<()>>,
}

impl CheatEngineHandle {
    /// Spawns the background cheat execution loop. Master codes always run;
    /// regular cheats execute whenever enabled in `cheat_manager` (`dmnt:cht`).
    #[must_use]
    pub fn start(
        cheats: Vec<CheatDefinition>,
        regions: CheatMemoryRegions,
        memory: GuestMemoryView,
        cheat_manager: SharedCheatManager,
        hid_state: Arc<Mutex<HidState>>,
    ) -> Self {
        Self::start_with_reload(cheats, regions, memory, cheat_manager, hid_state, None)
    }

    /// Spawns the background cheat execution loop with live disk hot-reload
    /// support via [`reload_from_disk`](Self::reload_from_disk).
    #[must_use]
    pub fn start_with_reload(
        cheats: Vec<CheatDefinition>,
        regions: CheatMemoryRegions,
        mut memory: GuestMemoryView,
        cheat_manager: SharedCheatManager,
        hid_state: Arc<Mutex<HidState>>,
        reload_source: Option<CheatReloadSource>,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let shared_cheats = Arc::new(Mutex::new(cheats));
        if shared_cheats.lock().is_empty() && reload_source.is_none() {
            return Self {
                stop,
                cheats: shared_cheats,
                cheat_manager,
                reload_source,
                thread: None,
            };
        }
        let stop_bg = Arc::clone(&stop);
        let cheats_bg = Arc::clone(&shared_cheats);
        let mgr_bg = Arc::clone(&cheat_manager);
        let thread = std::thread::Builder::new()
            .name("Ryujinx.CheatEngine".to_owned())
            .spawn(move || {
                let mut vm = CheatVm::new();
                while !stop_bg.load(Ordering::Acquire) {
                    let (paused, enabled_flags): (bool, Vec<bool>) = {
                        let mgr = mgr_bg.lock();
                        (
                            mgr.is_paused(),
                            mgr.cheats().iter().map(|c| c.enabled).collect(),
                        )
                    };
                    if !paused {
                        let active_cheats = cheats_bg.lock().clone();
                        if !active_cheats.is_empty() {
                            let keys_down = hid_state.lock().player1_buttons_mask();
                            vm.reset_tick_state();
                            // Run master codes first, then enabled regular cheats.
                            for def in active_cheats.iter().filter(|c| c.master) {
                                vm.execute(&def.instructions, regions, keys_down, &mut memory);
                            }
                            for (reg_idx, def) in
                                active_cheats.iter().filter(|c| !c.master).enumerate()
                            {
                                let is_on = enabled_flags.get(reg_idx).copied().unwrap_or(false);
                                if is_on {
                                    vm.execute(&def.instructions, regions, keys_down, &mut memory);
                                }
                            }
                        }
                    }
                    std::thread::sleep(Duration::from_millis(16));
                }
            })
            .ok();
        Self {
            stop,
            cheats: shared_cheats,
            cheat_manager,
            reload_source,
            thread,
        }
    }

    /// Hot-reloads Atmosphère `.txt` cheats from disk into the running cheat
    /// engine and `dmnt:cht` manager without restarting the game.
    ///
    /// Preserves the enabled/disabled state of existing cheats by name and
    /// returns the total number of loaded cheat definitions (including master codes).
    #[must_use]
    pub fn reload_from_disk(&self) -> usize {
        let Some(ref src) = self.reload_source else {
            return self.cheats.lock().len();
        };
        let fresh = discover_title_cheats(&src.data_dir, src.title_id, src.build_id_hex.as_deref());
        let mut mgr = self.cheat_manager.lock();
        let prev_enabled: std::collections::HashSet<String> = mgr
            .cheats()
            .iter()
            .filter(|c| c.enabled)
            .map(|c| c.name.clone())
            .collect();
        let new_entries: Vec<ryujinx_horizon::services::dmnt::CheatEntry> = fresh
            .iter()
            .filter(|c| !c.master)
            .map(|c| ryujinx_horizon::services::dmnt::CheatEntry {
                name: c.name.clone(),
                enabled: src.enable_all || prev_enabled.contains(&c.name),
            })
            .collect();
        mgr.replace_cheats(new_entries);
        drop(mgr);
        let count = fresh.len();
        *self.cheats.lock() = fresh;
        tracing::info!(
            title_id = format_args!("{:016x}", src.title_id),
            cheats = count,
            "hot-reloaded Atmosphère cheats from disk"
        );
        count
    }

    /// Stops the cheat engine thread cooperatively.
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for CheatEngineHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::{CheatMemory, CheatMemoryRegions, CheatVm, parse_cheat_file};

    struct VecMemory {
        base: u64,
        data: Vec<u8>,
    }

    impl VecMemory {
        fn new(base: u64, size: usize) -> Self {
            Self {
                base,
                data: vec![0; size],
            }
        }

        fn read_u32(&self, addr: u64) -> u32 {
            let off = usize::try_from(addr - self.base).unwrap();
            u32::from_le_bytes(self.data[off..off + 4].try_into().unwrap())
        }

        fn write_u32(&mut self, addr: u64, val: u32) {
            let off = usize::try_from(addr - self.base).unwrap();
            self.data[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
    }

    impl CheatMemory for VecMemory {
        fn read_bytes(&self, addr: u64, buf: &mut [u8]) -> bool {
            let Some(off) = addr
                .checked_sub(self.base)
                .and_then(|v| usize::try_from(v).ok())
            else {
                return false;
            };
            let Some(slice) = self.data.get(off..off + buf.len()) else {
                return false;
            };
            buf.copy_from_slice(slice);
            true
        }

        fn write_bytes(&mut self, addr: u64, data: &[u8]) -> bool {
            let Some(off) = addr
                .checked_sub(self.base)
                .and_then(|v| usize::try_from(v).ok())
            else {
                return false;
            };
            let Some(slice) = self.data.get_mut(off..off + data.len()) else {
                return false;
            };
            slice.copy_from_slice(data);
            true
        }
    }

    #[test]
    fn parses_master_and_regular_cheats() {
        let src = r"
{Master Code}
04000000 00000010 12345678

[Infinite Coins]
04000000 00000020 0000270F // 9999 coins

[Moon Jump (Hold B)]
80000002
04100000 00000030 41200000
20000000
";
        let cheats = parse_cheat_file(src);
        assert_eq!(cheats.len(), 3);
        assert!(cheats[0].master);
        assert_eq!(cheats[0].name, "Master Code");
        assert_eq!(cheats[1].name, "Infinite Coins");
        assert!(!cheats[1].master);
        assert_eq!(
            cheats[1].instructions,
            vec![0x0400_0000, 0x0000_0020, 0x0000_270F]
        );
        assert_eq!(cheats[2].instructions.len(), 5);
    }

    #[test]
    fn executes_store_conditional_keypad_loop_arith_and_static_regs() {
        let regions = CheatMemoryRegions {
            main_base: 0x1000,
            heap_base: 0x2000,
            alias_base: 0x3000,
            aslr_base: 0x1000,
        };
        let mut mem = VecMemory::new(0x1000, 0x3000);
        mem.write_u32(0x1040, 100); // guard value in main

        let mut vm = CheatVm::new();

        // Code Type 0: write 9999 (u32) to main + 0x20
        // Code Type 1: if *(u32*)(main + 0x40) == 100 then write 77 to heap + 0x10 else 88
        // Code Type 8: if keypad bit 0x2 (B) pressed, write 0x41200000 to heap + 0x20
        let prog = [
            0x0400_0000,
            0x0000_0020,
            9999,
            0x1405_0000,
            0x0000_0040,
            100,
            0x0410_0000,
            0x0000_0010,
            77,
            0x2100_0000,
            0x0410_0000,
            0x0000_0010,
            88,
            0x2000_0000,
            0x8000_0002,
            0x0410_0000,
            0x0000_0020,
            0x4120_0000,
            0x2000_0000,
        ];
        vm.execute(&prog, regions, 0x0, &mut mem);
        assert_eq!(mem.read_u32(0x1020), 9999);
        assert_eq!(mem.read_u32(0x2010), 77);
        assert_eq!(mem.read_u32(0x2020), 0); // B not held

        vm.execute(&prog, regions, 0x2, &mut mem);
        assert_eq!(mem.read_u32(0x2020), 0x4120_0000); // B held

        // Loop + register store (Type 4 + Type 3 + Type 6 auto-increment):
        // Fill 4 consecutive u32 slots starting at 0x2100 with 0xCAFE_BABE.
        let loop_prog = [
            0x4001_0000,
            0x0000_0000,
            0x0000_2100, // R1 = 0x2100
            0x3002_0000,
            4, // loop 4x with R2
            0x6401_1000,
            0x0000_0000,
            0xCAFE_BABE, // *(u32*)R1 = 0xCAFEBABE; R1 += 4
            0x3102_0000, // end loop R2
        ];
        vm.execute(&loop_prog, regions, 0, &mut mem);
        for i in 0..4u64 {
            assert_eq!(mem.read_u32(0x2100 + i * 4), 0xCAFE_BABE);
        }

        // Arithmetic (Type 9) + Static register persistence (Type C3):
        // R0 = 10; R0 = R0 + 32 (= 42); static[0] = R0; reset tick; R3 = static[0]
        let arith_prog = [
            0x4000_0000,
            0,
            10,
            0x9400_0100,
            32,          // u32 add R0 = R0 + 32
            0xC300_0800, // write R0 -> static[0] (0x80 + 0)
        ];
        vm.execute(&arith_prog, regions, 0, &mut mem);
        assert_eq!(vm.reg(0), 42);
        vm.reset_tick_state();
        assert_eq!(vm.reg(0), 0);
        let read_static = [0xC300_0003]; // read static[0] -> R3
        vm.execute(&read_static, regions, 0, &mut mem);
        assert_eq!(vm.reg(3), 42);
    }

    #[test]
    fn cheat_engine_hot_reloads_edited_file_from_disk() {
        use super::{CheatEngineHandle, CheatReloadSource};
        use ryujinx_cpu::HostMappedAddressSpace;
        use ryujinx_horizon::services::dmnt::{CheatEntry, CheatManager, CheatProcessMetadata};
        use ryujinx_horizon::services::hid::service::HidState;
        use ryujinx_kernel::memory::KMemoryPermission;

        let dir = std::env::temp_dir().join(format!("ryujinx_cheat_reload_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let tid = 0x0100_1234_5678_0000_u64;
        let cheat_dir = dir.join(format!("games/{tid:016x}/cheats"));
        std::fs::create_dir_all(&cheat_dir).unwrap();
        let cheat_file = cheat_dir.join("0123456789ABCDEF.txt");
        std::fs::write(&cheat_file, "[Coins]\n04000000 00000010 00000042\n").unwrap();

        let mut space = HostMappedAddressSpace::new(4);
        let base = space.guest_base();
        space
            .map_heap(base, 1, KMemoryPermission::READ_AND_WRITE)
            .unwrap();
        let mgr = std::sync::Arc::new(parking_lot::Mutex::new(CheatManager::new()));
        mgr.lock().attach(
            CheatProcessMetadata {
                title_id: tid,
                process_id: 1,
                build_id: [0; 32],
                main_module_address: base,
                main_module_size: 0x1000,
            },
            vec![CheatEntry {
                name: "Coins".to_owned(),
                enabled: true,
            }],
        );
        let hid = std::sync::Arc::new(parking_lot::Mutex::new(HidState::new()));
        let regions = CheatMemoryRegions {
            main_base: base,
            heap_base: base,
            alias_base: base,
            aslr_base: base,
        };
        let mut engine = CheatEngineHandle::start_with_reload(
            super::discover_title_cheats(&dir, tid, Some("0123456789ABCDEF")),
            regions,
            space.memory_view(),
            std::sync::Arc::clone(&mgr),
            hid,
            Some(CheatReloadSource {
                data_dir: dir.clone(),
                title_id: tid,
                build_id_hex: Some("0123456789ABCDEF".to_owned()),
                enable_all: false,
            }),
        );
        // Edit the cheat file on disk to write 0x00000099 instead of 0x42 and hot-reload.
        std::fs::write(&cheat_file, "[Coins]\n04000000 00000010 00000099\n").unwrap();
        assert_eq!(engine.reload_from_disk(), 1);
        std::thread::sleep(std::time::Duration::from_millis(50));
        let mut out = [0u8; 4];
        space.memory_view().read(base + 0x10, &mut out);
        assert_eq!(u32::from_le_bytes(out), 0x99);
        engine.stop();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
