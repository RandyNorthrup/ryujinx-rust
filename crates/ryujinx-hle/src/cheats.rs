// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Atmosphère `dmnt:cht` cheat parser, complete bytecode VM, and 60 Hz runtime
//! execution engine.
//!
//! Supports standard Atmosphère cheat files located at
//! `<data_dir>/mods/contents/<title_id>/cheats/<build_id>.txt` and
//! `<data_dir>/games/<title_id>/cheats/<build_id>.txt`, implementing all
//! Atmosphère Cheat VM code types (`0`, `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8`,
//! `9`, `A`, `C0`, `C1`, `C2`, `C3`, `C4`, `FF0`, `FF1`, `FFF`). A cheat that
//! uses any other code type does not run at all.

use std::collections::{HashMap, HashSet};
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

/// Guest address-space base addresses and code bounds for the cheat VM.
///
/// Maps Atmosphère memory-type selectors (`0 = Main`, `1 = Heap`, `2 = Alias`,
/// `3 = ASLR`), plus optional executable code bounds (`[code_start, code_end)`)
/// for live JIT invalidation and original-byte restoration when toggling
/// Switch 1 / Switch 2 cheats mid-game.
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
    /// Start virtual address of guest executable code (for JIT invalidation).
    pub code_start: u64,
    /// Exclusive end virtual address of guest executable code.
    pub code_end: u64,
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

    /// Returns `true` if `[addr, addr + len)` overlaps `[code_start, code_end)`.
    #[must_use]
    pub const fn overlaps_code(self, addr: u64, len: usize) -> bool {
        if self.code_end <= self.code_start || len == 0 {
            return false;
        }
        let end = addr.saturating_add(len as u64);
        addr < self.code_end && end > self.code_start
    }
}

/// Callback invoked when a cheat writes or restores bytes inside guest code
/// memory so the JIT can invalidate stale translations immediately.
pub type CodeInvalidationCallback = Arc<dyn Fn(u64, u64) + Send + Sync>;

/// Metadata for one discovered cheat `.txt` file on disk (Switch 1 or Switch 2).
#[derive(Debug, Clone)]
pub struct CheatFileSummary {
    /// Absolute path to the `.txt` cheat file.
    pub path: PathBuf,
    /// File stem (Build ID hex or `"default"` / `"universal"`).
    pub build_id_stem: String,
    /// Parsed cheat blocks inside this file.
    pub cheats: Vec<CheatDefinition>,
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
///
/// Cheats with an unknown code type are still listed, but [`CheatVm::execute`]
/// skips them.
#[must_use]
pub fn parse_cheat_file(text: &str) -> Vec<CheatDefinition> {
    let mut cheats = Vec::new();
    let mut current: Option<CheatDefinition> = None;

    for raw_line in text.lines() {
        // Editors may leave a UTF-8 byte order mark, which `trim` keeps.
        let line = raw_line.trim_start_matches('\u{feff}').trim();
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
    for cheat in &cheats {
        if let Some(word) = find_unknown_opcode(&cheat.instructions) {
            tracing::warn!(
                cheat = %cheat.name,
                opcode = format_args!("{word:08x}"),
                "cheat uses an unknown code type and will not run"
            );
        }
    }
    cheats
}

/// Discovers Atmosphère `.txt` cheat files for `title_id` (both Switch 1
/// `0100...` and Switch 2 `0400...`) under:
/// - `<data_dir>/mods/contents/<tid>/cheats/` (lowercase & uppercase)
/// - `<data_dir>/games/<tid>/cheats/` (lowercase & uppercase)
/// - `<data_dir>/cheats/<tid>/` (lowercase & uppercase)
///
/// When `build_id_hex` is `Some`, files matching `build_id_hex` (prefix/full
/// hex match) AND wildcard files (`default.txt`, `universal.txt`, `all.txt`)
/// are loaded; when `None`, all `.txt` files for the title are aggregated.
#[must_use]
pub fn discover_title_cheat_files(
    data_dir: &Path,
    title_id: u64,
    build_id_hex: Option<&str>,
) -> Vec<CheatFileSummary> {
    let base_tid = title_id & !0xF;
    let base_tid_s1 = title_id & !0xFFF;
    let mut tid_variants = vec![
        format!("{title_id:016x}"),
        format!("{title_id:016X}"),
        format!("{base_tid:016x}"),
        format!("{base_tid:016X}"),
    ];
    if base_tid_s1 != base_tid {
        tid_variants.push(format!("{base_tid_s1:016x}"));
        tid_variants.push(format!("{base_tid_s1:016X}"));
    }
    tid_variants.sort();
    tid_variants.dedup();

    let mut search_dirs: Vec<PathBuf> = Vec::with_capacity(tid_variants.len() * 3);
    for tv in &tid_variants {
        search_dirs.push(data_dir.join(format!("mods/contents/{tv}/cheats")));
        search_dirs.push(data_dir.join(format!("games/{tv}/cheats")));
        search_dirs.push(data_dir.join(format!("cheats/{tv}")));
    }

    let mut files: Vec<PathBuf> = Vec::new();
    let mut seen_keys: HashSet<String> = HashSet::new();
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
                let stem = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default()
                    .trim();
                if let Some(bid) = build_id_hex {
                    if !is_wildcard_stem(stem) && !stem_matches_build_id(stem, bid) {
                        continue;
                    }
                }
                let canonical = std::fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
                let dedup_key = if cfg!(windows) {
                    canonical.to_string_lossy().to_ascii_lowercase()
                } else {
                    canonical.to_string_lossy().into_owned()
                };
                if seen_keys.insert(dedup_key) {
                    files.push(p);
                }
            }
        }
    }
    files.sort();

    let mut out = Vec::new();
    for path in files {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .trim()
            .to_owned();
        if let Ok(text) = std::fs::read_to_string(&path) {
            let cheats = parse_cheat_file(&text);
            if !cheats.is_empty() {
                out.push(CheatFileSummary {
                    path,
                    build_id_stem: stem,
                    cheats,
                });
            }
        }
    }
    out
}

/// Discovers Atmosphère `.txt` cheat definitions for `title_id` across both
/// Switch 1 (`0100...`) and Switch 2 (`0400...`) cheat directories.
#[must_use]
pub fn discover_title_cheats(
    data_dir: &Path,
    title_id: u64,
    build_id_hex: Option<&str>,
) -> Vec<CheatDefinition> {
    discover_title_cheat_files(data_dir, title_id, build_id_hex)
        .into_iter()
        .flat_map(|f| f.cheats)
        .collect()
}

/// Appends or writes a named Atmosphère cheat block into
/// `<data_dir>/mods/contents/<title_id>/cheats/<stem>.txt`, creating parent
/// directories automatically. Returns the saved file path.
///
/// # Errors
///
/// Returns an I/O error if the directory cannot be created or the file cannot be
/// written, or `InvalidInput` if `cheat_name` or `code_body` produces no valid
/// 8-hex-digit Atmosphère instructions.
pub fn save_title_cheat_block(
    data_dir: &Path,
    title_id: u64,
    build_id_or_default: &str,
    cheat_name: &str,
    code_body: &str,
    is_master: bool,
) -> std::io::Result<PathBuf> {
    let clean_name = cheat_name
        .trim()
        .trim_matches(|c| matches!(c, '[' | ']' | '{' | '}'));
    if clean_name.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "cheat name cannot be empty",
        ));
    }
    let header = if is_master {
        format!("{{{clean_name}}}")
    } else {
        format!("[{clean_name}]")
    };
    let candidate = format!("{header}\n{}\n", code_body.trim());
    let parsed = parse_cheat_file(&candidate);
    if parsed.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "cheat body contains no valid 8-hex-digit Atmosphère instructions",
        ));
    }
    let stem: String = build_id_or_default
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    let stem = if stem.is_empty() {
        "default".to_owned()
    } else {
        stem.to_ascii_uppercase()
    };
    let tid_dir = data_dir.join(format!("mods/contents/{title_id:016x}/cheats"));
    std::fs::create_dir_all(&tid_dir)?;
    let path = tid_dir.join(format!("{stem}.txt"));
    let mut existing = std::fs::read_to_string(&path).unwrap_or_default();
    if !existing.is_empty() && !existing.ends_with('\n') {
        existing.push('\n');
    }
    if !existing.is_empty() {
        existing.push('\n');
    }
    existing.push_str(&candidate);
    std::fs::write(&path, existing)?;
    Ok(path)
}

fn is_wildcard_stem(stem: &str) -> bool {
    stem.eq_ignore_ascii_case("default")
        || stem.eq_ignore_ascii_case("universal")
        || stem.eq_ignore_ascii_case("all")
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
    /// Keys held during the current tick.
    held_keys: u64,
    /// Keys held during the previous tick, for one-shot `C4` blocks.
    prev_held_keys: u64,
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
            held_keys: 0,
            prev_held_keys: 0,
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

    /// Resets per-tick working registers while preserving `static_regs`, and
    /// remembers the keys held during the tick that ended.
    pub const fn reset_tick_state(&mut self) {
        self.regs = [0; NUM_REGS];
        self.saved_regs = [0; NUM_REGS];
        self.loop_counts = [0; NUM_REGS];
        self.loop_starts = [0; NUM_REGS];
        self.prev_held_keys = self.held_keys;
        self.held_keys = 0;
        self.pause_requested = false;
        self.resume_requested = false;
    }

    /// Returns the current value of VM register `idx` (`0..16`).
    #[must_use]
    pub const fn reg(&self, idx: usize) -> u64 {
        self.regs[idx & 0xF]
    }

    /// Executes one cheat's bytecode instructions against `mem`.
    ///
    /// Does nothing if any instruction has an unknown code type: its length is
    /// unknown too, so its operands would run as instructions.
    #[allow(clippy::too_many_lines)]
    pub fn execute<M: CheatMemory>(
        &mut self,
        instructions: &[u32],
        regions: CheatMemoryRegions,
        keys_down: u64,
        mem: &mut M,
    ) {
        self.held_keys = keys_down;
        if find_unknown_opcode(instructions).is_some() {
            return;
        }
        let mut pc = 0usize;
        let mut cond_depth = 0usize;
        let mut skip_depth = 0usize;
        let mut steps = 0usize;

        while pc < instructions.len() && steps < MAX_VM_STEPS {
            steps += 1;
            let op0 = instructions[pc];
            let opcode = decode_opcode(op0);

            // Compute full instruction length in 32-bit words so we can cleanly
            // advance or skip inside false conditional branches.
            let Some(len) = instruction_word_len(op0, opcode) else {
                break;
            };
            if pc + len > instructions.len() {
                break;
            }

            if skip_depth > 0 {
                match opcode {
                    0x1 | 0x8 | 0xC0 | 0xC4 => {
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
                // C4r00000 kkkkkkkk kkkkkkkk : Begin extended keypad conditional.
                // Without auto-repeat (`r`), it is taken once per key press.
                0xC4 => {
                    let auto_repeat = ((op0 >> 20) & 0xF) != 0;
                    let hi = u64::from(instructions[pc + 1]);
                    let lo = u64::from(instructions[pc + 2]);
                    let mask = (hi << 32) | lo;
                    let was_held = (self.prev_held_keys & mask) == mask;
                    if (keys_down & mask) == mask && (auto_repeat || !was_held) {
                        cond_depth += 1;
                    } else {
                        skip_depth = 1;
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

/// Extracts the 1-, 2- or 3-digit code type from an instruction's first word.
const fn decode_opcode(op0: u32) -> u32 {
    match op0 >> 24 {
        0xFF => op0 >> 20,
        0xC0..=0xFE => op0 >> 24,
        _ => op0 >> 28,
    }
}

/// First word of the first instruction whose code type is unknown.
fn find_unknown_opcode(instructions: &[u32]) -> Option<u32> {
    let mut pc = 0usize;
    while let Some(&op0) = instructions.get(pc) {
        let Some(len) = instruction_word_len(op0, decode_opcode(op0)) else {
            return Some(op0);
        };
        pc += len;
    }
    None
}

/// Instruction length in 32-bit words, or `None` for an unknown code type.
const fn instruction_word_len(op0: u32, opcode: u32) -> Option<usize> {
    let len = match opcode {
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
        0x4 | 0x6 | 0xC4 => 3,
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
        // FFFTIX## : width `T`, log ID `I`, operand type `X`.
        0xFFF => {
            let operand_type = (op0 >> 8) & 0xF;
            if matches!(operand_type, 0 | 2) { 2 } else { 1 }
        }
        0x2 | 0x8 | 0xC1 | 0xC2 | 0xC3 | 0xFF0 | 0xFF1 => 1,
        _ => return None,
    };
    Some(len)
}

fn find_loop_end(instructions: &[u32], mut pc: usize, target_reg: usize) -> Option<usize> {
    while pc < instructions.len() {
        let op0 = instructions[pc];
        let opcode = decode_opcode(op0);
        if opcode == 0x3 && ((op0 >> 24) & 0xF) != 0 && (((op0 >> 16) & 0xF) as usize) == target_reg
        {
            return Some(pc);
        }
        pc = pc.saturating_add(instruction_word_len(op0, opcode)?);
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

/// Tracks original guest memory bytes patched by each named cheat so disabling
/// a Switch 1 / Switch 2 cheat mid-game automatically restores original code
/// and invalidates any overlapping JIT translations.
#[derive(Default)]
struct PatchBackupStore {
    /// `cheat_name -> (guest_addr -> original_bytes_before_first_write)`.
    backups: HashMap<String, HashMap<u64, Vec<u8>>>,
}

impl PatchBackupStore {
    fn record_original(&mut self, cheat_name: &str, addr: u64, orig: Vec<u8>) {
        self.backups
            .entry(cheat_name.to_owned())
            .or_default()
            .entry(addr)
            .or_insert(orig);
    }

    fn restore_cheat<M: CheatMemory>(
        &mut self,
        cheat_name: &str,
        regions: CheatMemoryRegions,
        mem: &mut M,
        dirty_code: &mut Vec<(u64, u64)>,
    ) {
        let Some(entries) = self.backups.remove(cheat_name) else {
            return;
        };
        for (addr, orig) in entries {
            if mem.write_bytes(addr, &orig) && regions.overlaps_code(addr, orig.len()) {
                dirty_code.push((addr, addr.saturating_add(orig.len() as u64)));
            }
        }
    }
}

/// Memory wrapper passed to [`CheatVm::execute`] that records original bytes
/// on first write and tracks modified guest code ranges for JIT invalidation.
struct TrackingCheatMemory<'a, M: CheatMemory> {
    inner: &'a mut M,
    regions: CheatMemoryRegions,
    cheat_name: &'a str,
    backups: &'a mut PatchBackupStore,
    dirty_code: &'a mut Vec<(u64, u64)>,
}

impl<M: CheatMemory> CheatMemory for TrackingCheatMemory<'_, M> {
    fn read_bytes(&self, addr: u64, buf: &mut [u8]) -> bool {
        self.inner.read_bytes(addr, buf)
    }

    fn write_bytes(&mut self, addr: u64, data: &[u8]) -> bool {
        if data.is_empty() {
            return true;
        }
        let mut before = vec![0u8; data.len()];
        let had_before = self.inner.read_bytes(addr, &mut before);
        if had_before && before.as_slice() == data {
            return true;
        }
        if had_before {
            self.backups.record_original(self.cheat_name, addr, before);
        }
        let ok = self.inner.write_bytes(addr, data);
        if ok && self.regions.overlaps_code(addr, data.len()) {
            self.dirty_code
                .push((addr, addr.saturating_add(data.len() as u64)));
        }
        ok
    }
}

fn flush_dirty_code_ranges(
    dirty_code: &mut Vec<(u64, u64)>,
    on_code_write: Option<&CodeInvalidationCallback>,
) {
    if dirty_code.is_empty() {
        return;
    }
    if let Some(cb) = on_code_write {
        dirty_code.sort_unstable_by_key(|&(s, _)| s);
        let mut cur_s = dirty_code[0].0;
        let mut cur_e = dirty_code[0].1;
        for &(s, e) in &dirty_code[1..] {
            if s <= cur_e {
                cur_e = cur_e.max(e);
            } else {
                cb(cur_s, cur_e);
                cur_s = s;
                cur_e = e;
            }
        }
        cb(cur_s, cur_e);
    }
    dirty_code.clear();
}

/// Live 60 Hz background thread executing enabled Atmosphère cheats against
/// guest memory, synchronized with the Horizon `dmnt:cht` service.
pub struct CheatEngineHandle {
    stop: Arc<AtomicBool>,
    cheats: Arc<Mutex<Vec<CheatDefinition>>>,
    cheat_manager: SharedCheatManager,
    reload_source: Option<CheatReloadSource>,
    regions: CheatMemoryRegions,
    memory: GuestMemoryView,
    backups: Arc<Mutex<PatchBackupStore>>,
    on_code_write: Option<CodeInvalidationCallback>,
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
        Self::start_with_options(
            cheats,
            regions,
            memory,
            cheat_manager,
            hid_state,
            None,
            None,
        )
    }

    /// Spawns the background cheat execution loop with live disk hot-reload
    /// support via [`reload_from_disk`](Self::reload_from_disk).
    #[must_use]
    pub fn start_with_reload(
        cheats: Vec<CheatDefinition>,
        regions: CheatMemoryRegions,
        memory: GuestMemoryView,
        cheat_manager: SharedCheatManager,
        hid_state: Arc<Mutex<HidState>>,
        reload_source: Option<CheatReloadSource>,
    ) -> Self {
        Self::start_with_options(
            cheats,
            regions,
            memory,
            cheat_manager,
            hid_state,
            reload_source,
            None,
        )
    }

    /// Spawns the background cheat execution loop with live disk hot-reload
    /// AND optional JIT code-cache invalidation when cheats modify or restore
    /// guest executable code (`[code_start, code_end)`).
    #[must_use]
    pub fn start_with_options(
        cheats: Vec<CheatDefinition>,
        regions: CheatMemoryRegions,
        memory: GuestMemoryView,
        cheat_manager: SharedCheatManager,
        hid_state: Arc<Mutex<HidState>>,
        reload_source: Option<CheatReloadSource>,
        on_code_write: Option<CodeInvalidationCallback>,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let shared_cheats = Arc::new(Mutex::new(cheats));
        let backups = Arc::new(Mutex::new(PatchBackupStore::default()));
        if shared_cheats.lock().is_empty() && reload_source.is_none() {
            return Self {
                stop,
                cheats: shared_cheats,
                cheat_manager,
                reload_source,
                regions,
                memory,
                backups,
                on_code_write,
                thread: None,
            };
        }
        let stop_bg = Arc::clone(&stop);
        let cheats_bg = Arc::clone(&shared_cheats);
        let mgr_bg = Arc::clone(&cheat_manager);
        let backups_bg = Arc::clone(&backups);
        let cb_bg = on_code_write.clone();
        let mut mem_bg = memory.clone();
        let thread = std::thread::Builder::new()
            .name("Ryujinx.CheatEngine".to_owned())
            .spawn(move || {
                let mut vm = CheatVm::new();
                let mut dirty_code: Vec<(u64, u64)> = Vec::new();
                while !stop_bg.load(Ordering::Acquire) {
                    let (paused, enabled_map): (bool, HashMap<String, bool>) = {
                        let mgr = mgr_bg.lock();
                        (
                            mgr.is_paused(),
                            mgr.cheats()
                                .iter()
                                .map(|c| (c.name.clone(), c.enabled))
                                .collect(),
                        )
                    };
                    if !paused {
                        let active_cheats = cheats_bg.lock().clone();
                        let master_names: HashSet<String> = active_cheats
                            .iter()
                            .filter(|c| c.master)
                            .map(|c| c.name.clone())
                            .collect();
                        let still_enabled: HashSet<String> = enabled_map
                            .iter()
                            .filter(|(_, en)| **en)
                            .map(|(name, _)| name.clone())
                            .collect();
                        let mut bstore = backups_bg.lock();
                        // Restore original bytes for ANY backed-up non-master cheat that is no longer enabled
                        // (covers cheats initially applied by `apply_once_sync()` as well as mid-game toggles).
                        let to_restore: Vec<String> = bstore
                            .backups
                            .keys()
                            .filter(|name| {
                                !master_names.contains(*name) && !still_enabled.contains(*name)
                            })
                            .cloned()
                            .collect();
                        for name in to_restore {
                            bstore.restore_cheat(&name, regions, &mut mem_bg, &mut dirty_code);
                        }

                        if !active_cheats.is_empty() {
                            let keys_down = hid_state.lock().player1_buttons_mask();
                            vm.reset_tick_state();
                            // Run master codes first, then enabled regular cheats.
                            for def in active_cheats.iter().filter(|c| c.master) {
                                let mut tracked = TrackingCheatMemory {
                                    inner: &mut mem_bg,
                                    regions,
                                    cheat_name: &def.name,
                                    backups: &mut bstore,
                                    dirty_code: &mut dirty_code,
                                };
                                vm.execute(&def.instructions, regions, keys_down, &mut tracked);
                            }
                            for def in active_cheats.iter().filter(|c| !c.master) {
                                let is_on = enabled_map.get(&def.name).copied().unwrap_or(false);
                                if is_on {
                                    let mut tracked = TrackingCheatMemory {
                                        inner: &mut mem_bg,
                                        regions,
                                        cheat_name: &def.name,
                                        backups: &mut bstore,
                                        dirty_code: &mut dirty_code,
                                    };
                                    vm.execute(&def.instructions, regions, keys_down, &mut tracked);
                                }
                            }
                        }
                        drop(bstore);
                        flush_dirty_code_ranges(&mut dirty_code, cb_bg.as_ref());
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
            regions,
            memory,
            backups,
            on_code_write,
            thread,
        }
    }

    /// Synchronously executes one pass of master codes + enabled cheats right
    /// away (ideal right before spawning guest CPU threads so `.text` cheats
    /// take effect before the very first JIT block is compiled).
    pub fn apply_once_sync(&self) {
        let enabled_map: HashMap<String, bool> = {
            let mgr = self.cheat_manager.lock();
            if mgr.is_paused() {
                return;
            }
            mgr.cheats()
                .iter()
                .map(|c| (c.name.clone(), c.enabled))
                .collect()
        };
        let active_cheats = self.cheats.lock().clone();
        if active_cheats.is_empty() {
            return;
        }
        let mut vm = CheatVm::new();
        let mut mem = self.memory.clone();
        let mut dirty_code = Vec::new();
        let mut bstore = self.backups.lock();
        for def in active_cheats.iter().filter(|c| c.master) {
            let mut tracked = TrackingCheatMemory {
                inner: &mut mem,
                regions: self.regions,
                cheat_name: &def.name,
                backups: &mut bstore,
                dirty_code: &mut dirty_code,
            };
            vm.execute(&def.instructions, self.regions, 0, &mut tracked);
        }
        for def in active_cheats.iter().filter(|c| !c.master) {
            if enabled_map.get(&def.name).copied().unwrap_or(false) {
                let mut tracked = TrackingCheatMemory {
                    inner: &mut mem,
                    regions: self.regions,
                    cheat_name: &def.name,
                    backups: &mut bstore,
                    dirty_code: &mut dirty_code,
                };
                vm.execute(&def.instructions, self.regions, 0, &mut tracked);
            }
        }
        drop(bstore);
        flush_dirty_code_ranges(&mut dirty_code, self.on_code_write.as_ref());
    }

    /// Live-toggles a named cheat ON or OFF while the title is running.
    /// When toggled OFF, immediately restores original guest bytes and
    /// invalidates any overlapping JIT code ranges.
    /// Returns `true` if a cheat with `name` exists.
    #[must_use]
    pub fn set_cheat_enabled(&self, name: &str, enabled: bool) -> bool {
        let mut mgr = self.cheat_manager.lock();
        let mut entries = mgr.cheats().to_vec();
        let mut found = false;
        for entry in &mut entries {
            if entry.name == name {
                entry.enabled = enabled;
                found = true;
            }
        }
        if found {
            mgr.replace_cheats(entries);
        }
        drop(mgr);
        if found && !enabled {
            let mut mem = self.memory.clone();
            let mut dirty_code = Vec::new();
            self.backups
                .lock()
                .restore_cheat(name, self.regions, &mut mem, &mut dirty_code);
            flush_dirty_code_ranges(&mut dirty_code, self.on_code_write.as_ref());
        }
        found
    }

    /// Returns a snapshot of `(cheat_name, enabled)` currently attached to the
    /// running session.
    #[must_use]
    pub fn cheat_entries(&self) -> Vec<(String, bool)> {
        self.cheat_manager
            .lock()
            .cheats()
            .iter()
            .map(|c| (c.name.clone(), c.enabled))
            .collect()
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
            code_start: 0x1000,
            code_end: 0x2000,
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

    fn test_regions() -> CheatMemoryRegions {
        CheatMemoryRegions {
            main_base: 0x1000,
            heap_base: 0x1000,
            alias_base: 0x1000,
            aslr_base: 0x1000,
            code_start: 0x1000,
            code_end: 0x2000,
        }
    }

    #[test]
    fn parses_cheat_files_with_a_byte_order_mark() {
        let cheats = parse_cheat_file("\u{feff}[Coins]\r\n04000000 00000020 0000270F\r\n");
        assert_eq!(cheats.len(), 1);
        assert_eq!(cheats[0].name, "Coins");
        assert_eq!(cheats[0].instructions, [0x0400_0000, 0x20, 0x270F]);
    }

    #[test]
    fn unknown_opcode_disables_the_cheat_without_touching_memory() {
        for unknown in [
            0xB000_0000,
            0xC500_0000,
            0xD000_0000,
            0xE000_0000,
            0xF000_0000,
            0xFF20_0000,
            0xFFE0_0000,
        ] {
            // A valid store, then an unknown instruction whose operands would
            // themselves decode as a store.
            let prog = [
                0x0400_0000,
                0x20,
                1,
                unknown,
                0x0400_0000,
                0x24,
                0xDEAD_BEEF,
            ];
            let mut mem = VecMemory::new(0x1000, 0x100);
            let mut vm = CheatVm::new();
            vm.execute(&prog, test_regions(), u64::MAX, &mut mem);
            assert!(mem.data.iter().all(|&b| b == 0), "{unknown:08x}");

            // The cheat stays listed, and its neighbours still run.
            let words: Vec<String> = prog.iter().map(|w| format!("{w:08X}")).collect();
            let cheats = parse_cheat_file(&format!(
                "[Bad]\n{}\n[Good]\n04000000 00000028 00000007\n",
                words.join(" ")
            ));
            assert_eq!(cheats.len(), 2);
            for cheat in &cheats {
                vm.execute(&cheat.instructions, test_regions(), 0, &mut mem);
            }
            assert_eq!(mem.read_u32(0x1020), 0);
            assert_eq!(mem.read_u32(0x1024), 0);
            assert_eq!(mem.read_u32(0x1028), 7);
        }
    }

    #[test]
    fn debug_log_length_follows_its_operand_type() {
        // FFFTIX##: operand types 0 and 2 have an address word, whatever the log
        // ID is. Here that word would decode as an unknown code type.
        for (log, words) in [
            (0xFFF4_1000u32, 2),
            (0xFFF4_0200, 2),
            (0xFFF4_0110, 1),
            (0xFFF4_2310, 1),
            (0xFFF4_0410, 1),
        ] {
            let mut prog = vec![log];
            if words == 2 {
                prog.push(0xB000_0000);
            }
            prog.extend_from_slice(&[0x0400_0000, 0x20, 42]);
            let mut mem = VecMemory::new(0x1000, 0x100);
            CheatVm::new().execute(&prog, test_regions(), 0, &mut mem);
            assert_eq!(mem.read_u32(0x1020), 42, "{log:08x}");
        }
    }

    #[test]
    fn extended_keypad_conditional_checks_a_64_bit_mask() {
        const KEYS: u64 = (1 << 40) | 2;
        // Adds 1 to a counter while the block is taken.
        let program = |auto_repeat: u32| {
            [
                0xC400_0000 | (auto_repeat << 20),
                0x0000_0100,
                0x0000_0002,
                0x5400_0000, // R0 = [main + 0x20]
                0x20,
                0x7400_0000, // R0 += 1
                1,
                0x4001_0000, // R1 = 0x1020
                0,
                0x1020,
                0xA401_0000, // [R1] = R0
                0x2000_0000,
                0x0402_0000, // always: [main + 0x24 + R2(0)] = 5
                0x24,
                5,
            ]
        };
        let count = |auto_repeat: u32, ticks: &[u64]| {
            let mut mem = VecMemory::new(0x1000, 0x100);
            let mut vm = CheatVm::new();
            for &keys in ticks {
                vm.reset_tick_state();
                vm.execute(&program(auto_repeat), test_regions(), keys, &mut mem);
                assert_eq!(mem.read_u32(0x1024), 5);
            }
            mem.read_u32(0x1020)
        };
        // Only part of the mask held.
        assert_eq!(count(1, &[0, 2, 1 << 40]), 0);
        assert_eq!(count(0, &[0, 2, 1 << 40]), 0);
        // Held for three ticks, released, pressed again with another key.
        let ticks = [KEYS, KEYS, KEYS, 0, KEYS | 1];
        assert_eq!(count(1, &ticks), 4);
        assert_eq!(count(0, &ticks), 2);

        // Nested inside a skipped block, its end marker must not end the skip.
        let nested = [
            0x8000_0001, // not held
            0xC410_0000,
            0,
            2,
            0x2000_0000,
            0x0400_0000,
            0x20,
            9,
            0x2000_0000,
        ];
        let mut mem = VecMemory::new(0x1000, 0x100);
        CheatVm::new().execute(&nested, test_regions(), 2, &mut mem);
        assert_eq!(mem.read_u32(0x1020), 0);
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
            code_start: base,
            code_end: base + 0x1000,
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

    #[test]
    fn switch2_cheat_patches_code_invalidates_jit_and_restores_on_disable() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use super::{CheatEngineHandle, CheatReloadSource, save_title_cheat_block};
        use ryujinx_cpu::HostMappedAddressSpace;
        use ryujinx_horizon::services::dmnt::{CheatEntry, CheatManager, CheatProcessMetadata};
        use ryujinx_horizon::services::hid::service::HidState;
        use ryujinx_kernel::memory::KMemoryPermission;

        let dir = std::env::temp_dir().join(format!("ryujinx_s2_cheat_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let s2_tid = 0x0400_4860_24DE_C000_u64;
        let saved = save_title_cheat_block(
            &dir,
            s2_tid,
            "default",
            "60 FPS Uncap",
            "04000000 00000040 D503201F",
            false,
        )
        .expect("save switch 2 cheat block");
        assert!(saved.is_file());

        let discovered = super::discover_title_cheats(&dir, s2_tid, Some("DEADBEEF12345678"));
        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].name, "60 FPS Uncap");

        let mut space = HostMappedAddressSpace::new(4);
        let base = space.guest_base();
        space
            .map_heap(base, 1, KMemoryPermission::READ_AND_WRITE)
            .unwrap();
        // Original ARM64 instruction at main + 0x40 (e.g. `MOV W0, #1`).
        let orig_insn: u32 = 0x5280_0020;
        space
            .memory_view()
            .write(base + 0x40, &orig_insn.to_le_bytes());

        let mgr = Arc::new(parking_lot::Mutex::new(CheatManager::new()));
        mgr.lock().attach(
            CheatProcessMetadata {
                title_id: s2_tid,
                process_id: 2,
                build_id: [0; 32],
                main_module_address: base,
                main_module_size: 0x1000,
            },
            vec![CheatEntry {
                name: "60 FPS Uncap".to_owned(),
                enabled: true,
            }],
        );
        let hid = Arc::new(parking_lot::Mutex::new(HidState::new()));
        let inv_count = Arc::new(AtomicUsize::new(0));
        let inv_cb_cnt = Arc::clone(&inv_count);
        let regions = CheatMemoryRegions {
            main_base: base,
            heap_base: base,
            alias_base: base,
            aslr_base: base,
            code_start: base,
            code_end: base + 0x1000,
        };
        let mut engine = CheatEngineHandle::start_with_options(
            discovered,
            regions,
            space.memory_view(),
            Arc::clone(&mgr),
            hid,
            Some(CheatReloadSource {
                data_dir: dir.clone(),
                title_id: s2_tid,
                build_id_hex: Some("DEADBEEF12345678".to_owned()),
                enable_all: false,
            }),
            Some(Arc::new(move |start, end| {
                assert!(end > start);
                inv_cb_cnt.fetch_add(1, Ordering::Relaxed);
            })),
        );
        engine.apply_once_sync();
        let mut cur = [0u8; 4];
        space.memory_view().read(base + 0x40, &mut cur);
        assert_eq!(u32::from_le_bytes(cur), 0xD503_201F);
        assert!(inv_count.load(Ordering::Relaxed) >= 1);

        // Toggle OFF mid-game -> original ARM64 instruction must restore + invalidate JIT again!
        assert!(engine.set_cheat_enabled("60 FPS Uncap", false));
        std::thread::sleep(std::time::Duration::from_millis(60));
        space.memory_view().read(base + 0x40, &mut cur);
        assert_eq!(u32::from_le_bytes(cur), orig_insn);
        assert!(inv_count.load(Ordering::Relaxed) >= 2);

        engine.stop();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
