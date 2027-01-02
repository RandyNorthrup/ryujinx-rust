// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Basic-block decoder.
//!
//! Decodes a contiguous run of `AArch64` instructions from a start address up to
//! (and including) the first branch or exception -- one basic block. This is the
//! per-block half of C# `Decoder.Decode`; the JIT [`crate::translation`]
//! orchestration drives it across blocks to build a function's control-flow graph.

use std::collections::{BTreeMap, BTreeSet};

use super::condition::Condition;
use super::inst_name::InstName;
use super::jump_table::{JumpTable, find_jump_table};
use super::opcode::OpCode;
use super::opcode_table::OpCodeTable;
use super::opcode_table_arm32::{AArch32Inst, Arm32Emitter, OpCodeTableArm32};

/// Bytes per `AArch64` instruction.
pub const INSTRUCTION_SIZE: u64 = 4;

/// Safety cap on instructions decoded into any single block during leader
/// discovery (a runaway block should not decode forever).
const BLOCK_INSTRUCTION_CAP: usize = 4096;

/// Maximum byte displacement from the function entry / branch site for an
/// unconditional `B` to be treated as an intra-function jump rather than a
/// tail call into another function. Bounding this prevents duplicating shared
/// callees (`memcpy`, C++ thunks, shared epilogues) into hundreds of callers.
const MAX_UNCOND_BRANCH_DIST: u64 = 0x1000;

/// Maximum byte displacement from the function entry for a conditional branch
/// to be followed intra-function (prevents huge cold-tail outlining explosions).
const MAX_COND_BRANCH_DIST: u64 = 0x4000;

/// A decoded basic block: a run of instructions ending in a branch/exception.
#[derive(Debug, Clone)]
pub struct Block {
    /// Start (virtual) address of the block.
    pub address: u64,
    /// Decoded instructions, in program order.
    pub op_codes: Vec<OpCode>,
    /// The cases that the `BR` at the end of the block probably jumps to, if they
    /// were decoded along with it.
    pub jump_table: Option<JumpTable>,
}

impl Block {
    /// Number of instructions in the block.
    #[must_use]
    pub fn len(&self) -> usize {
        self.op_codes.len()
    }

    /// `true` if the block decoded no instructions.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.op_codes.is_empty()
    }

    /// One-past-the-end address of the block.
    #[must_use]
    pub fn end_address(&self) -> u64 {
        self.address + self.op_codes.len() as u64 * INSTRUCTION_SIZE
    }
}

/// Returns `true` if `name` ends a basic block: a branch (direct/conditional/
/// register/compare/test) or an exception-generating instruction.
#[must_use]
pub const fn is_block_terminator(name: InstName) -> bool {
    matches!(
        name,
        InstName::B
            | InstName::B_Cond
            | InstName::Bl
            | InstName::Blr
            | InstName::Br
            | InstName::Ret
            | InstName::Cbz
            | InstName::Cbnz
            | InstName::Tbz
            | InstName::Tbnz
            | InstName::Svc
            | InstName::Brk
            | InstName::Und
            | InstName::Trap
    )
}

/// Decodes a single basic block starting at `address`.
///
/// `read` fetches the 32-bit instruction word at a virtual address (returning
/// `None` past the end of available code). Decoding stops after the first
/// terminator, when `read` returns `None`, or after `max_instructions`.
#[must_use]
pub fn decode_single_block(
    table: &OpCodeTable,
    address: u64,
    max_instructions: usize,
    read: impl Fn(u64) -> Option<u32>,
) -> Block {
    let mut op_codes = Vec::new();
    let mut addr = address;
    while op_codes.len() < max_instructions {
        let Some(word) = read(addr) else {
            break;
        };
        let op = table.decode(addr, word);
        let terminator = is_block_terminator(op.inst_name());
        op_codes.push(op);
        addr += INSTRUCTION_SIZE;
        if terminator {
            break;
        }
    }
    Block {
        address,
        op_codes,
        jump_table: None,
    }
}

/// The absolute target address of a direct branch opcode, if it has one.
///
/// `B`, `B.cond`, `CBZ`/`CBNZ` and `TBZ`/`TBNZ` carry their target as an
/// absolute address in the decoded `immediate`. Register-indirect branches and
/// non-branch opcodes have no static target.
#[must_use]
pub const fn direct_branch_target(op: &OpCode) -> Option<u64> {
    #[allow(clippy::cast_sign_loss)]
    match op {
        OpCode::BImmAl(v) => Some(v.bimm.immediate as u64),
        OpCode::BImmCond(v) => Some(v.bimm.immediate as u64),
        OpCode::BImmCmp(v) => Some(v.bimm.immediate as u64),
        OpCode::BImmTest(v) => Some(v.bimm.immediate as u64),
        _ => None,
    }
}

/// Whether `word` opens a new stack frame: `STP`/`STR` with pre-index writeback
/// below `SP`, or `SUB SP, SP, #imm`. Compiled functions start with one of these
/// and do not use one right after a call.
const fn is_frame_push(word: u32) -> bool {
    // STP Xt, Xt2, [SP, #-imm]! (negative imm7).
    (word & 0xFFE0_03E0) == 0xA9A0_03E0
        // STP Dt, Dt2, [SP, #-imm]!
        || (word & 0xFFE0_03E0) == 0x6DA0_03E0
        // STR Xt, [SP, #-imm]! (negative imm9).
        || (word & 0xFFF0_0FE0) == 0xF810_0FE0
        // SUB SP, SP, #imm{, LSL #12}
        || (word & 0xFF80_03FF) == 0xD100_03FF
}

/// Whether the call that returns to `return_address` plausibly does return.
///
/// Nothing in the code marks a call as `noreturn`, but what compilers place after
/// one gives it away: a trap, data, or the next function. Guessing wrong either
/// way is harmless: code decoded for nothing never runs, and a return address
/// left out is reached through the dispatcher.
fn call_can_return(
    table: &OpCodeTable,
    return_address: u64,
    read: impl Fn(u64) -> Option<u32>,
) -> bool {
    read(return_address).is_some_and(|word| {
        !is_frame_push(word)
            && !matches!(
                table.decode(return_address, word).inst_name(),
                InstName::Brk | InstName::Und
            )
    })
}

/// Static intra-function successor addresses of a decoded block: the next
/// block-start addresses reachable from its terminator.
///
/// - `B` (unconditional): the branch target when within [`MAX_UNCOND_BRANCH_DIST`]
///   of both `entry` and the branch block (distant jumps are tail calls that
///   exit cleanly via the fast-table tail-call chain).
/// - `B.cond`/`CBZ`/`CBNZ`/`TBZ`/`TBNZ`: the branch target (within
///   [`MAX_COND_BRANCH_DIST`] of `entry`) *and* the fall-through.
/// - `BL`/`BLR`/`RET`/`BR`/`BRK`/`UND`: none -- these leave the current
///   translated unit via the dispatcher/fast-table. The return address of a call
///   and the cases of a jump table are up to [`decode_function_across_calls`].
/// - `SVC` and any non-terminator that hit the cap: the fall-through.
fn block_successors(block: &Block, entry: u64) -> Vec<u64> {
    let Some(last) = block.op_codes.last() else {
        return Vec::new();
    };
    let end = block.end_address();
    match last.inst_name() {
        InstName::B => direct_branch_target(last)
            .filter(|&t| {
                t.abs_diff(block.address) <= MAX_UNCOND_BRANCH_DIST
                    && t.abs_diff(entry) <= MAX_COND_BRANCH_DIST
            })
            .into_iter()
            .collect(),
        InstName::B_Cond | InstName::Cbz | InstName::Cbnz | InstName::Tbz | InstName::Tbnz => {
            direct_branch_target(last)
                .filter(|&t| t.abs_diff(entry) <= MAX_COND_BRANCH_DIST)
                .into_iter()
                .chain([end])
                .collect()
        }
        InstName::Bl
        | InstName::Blr
        | InstName::Ret
        | InstName::Br
        | InstName::Brk
        | InstName::Und => Vec::new(),
        _ => vec![end],
    }
}

/// Decodes a whole function in a single pass: every basic block reachable from
/// `entry` by following direct branches and fall-through edges.
///
/// It stops at `BL`/`BLR` calls and `BR` jumps, unlike
/// [`decode_function_across_calls`].
///
/// Mirrors C# `Decoder.Decode`: discovers block leaders with a worklist, caps
/// each decode at the next known leader, splits an already-decoded block in
/// place via `Vec::split_off` if a later branch targets its middle, and never
/// re-decodes instructions.
///
/// `read` fetches the 32-bit instruction word at a guest virtual address.
/// `max_instructions` bounds the total instructions decoded during discovery.
/// Blocks are returned sorted by address; the entry block is first when no
/// branch targets an address below `entry`.
#[must_use]
pub fn decode_function(
    table: &OpCodeTable,
    entry: u64,
    max_instructions: usize,
    read: impl Fn(u64) -> Option<u32>,
) -> Vec<Block> {
    decode_blocks(table, entry, max_instructions, 0, false, read)
}

/// Like [`decode_function`], but also decodes the code that `BL`/`BLR` calls
/// return to and the cases of jump tables (see [`find_jump_table`]), so a function
/// is not cut up at its calls and `switch` statements.
///
/// Calls are followed until `max_call_instructions` instructions are decoded;
/// `max_instructions` still bounds the total. A call was followed only if a
/// returned block starts at its return address.
///
/// Jump tables are followed only if the cases near `entry` all fit. Any case left out
/// would become the entry of another function, which gets to the same `BR` if the
/// `switch` is in a loop, and decodes the other cases again.
#[must_use]
pub fn decode_function_across_calls(
    table: &OpCodeTable,
    entry: u64,
    max_instructions: usize,
    max_call_instructions: usize,
    read: impl Fn(u64) -> Option<u32>,
) -> Vec<Block> {
    let decode = |follow_jump_tables| {
        decode_blocks(
            table,
            entry,
            max_instructions,
            max_call_instructions,
            follow_jump_tables,
            &read,
        )
    };
    let blocks = decode(true);
    let is_decoded = |target: u64| blocks.binary_search_by_key(&target, |b| b.address).is_ok();
    let all_cases_fit = blocks
        .iter()
        .filter_map(|block| block.jump_table.as_ref())
        .flat_map(|jump_table| near_cases(jump_table, entry))
        .all(|target| is_decoded(target) || read(target).is_none());
    if all_cases_fit { blocks } else { decode(false) }
}

/// The cases of `jump_table` that are close enough to `entry` to be part of the
/// function there.
fn near_cases(jump_table: &JumpTable, entry: u64) -> impl Iterator<Item = u64> + '_ {
    let targets = jump_table.targets.iter().copied();
    targets.filter(move |target| target.abs_diff(entry) <= MAX_COND_BRANCH_DIST)
}

/// The decoder behind [`decode_function`] and [`decode_function_across_calls`].
fn decode_blocks(
    table: &OpCodeTable,
    entry: u64,
    max_instructions: usize,
    max_call_instructions: usize,
    follow_jump_tables: bool,
    read: impl Fn(u64) -> Option<u32>,
) -> Vec<Block> {
    let mut leaders: BTreeSet<u64> = BTreeSet::new();
    let mut blocks: BTreeMap<u64, Block> = BTreeMap::new();
    leaders.insert(entry);
    let mut worklist = vec![entry];
    let mut decoded = 0usize;

    // Helper: split an already-decoded block containing `target` in place so
    // `target` becomes a block start without re-decoding its tail.
    let split_if_interior = |blocks: &mut BTreeMap<u64, Block>, target: u64| -> bool {
        let Some((&prev_addr, prev_block)) = blocks.range_mut(..target).next_back() else {
            return false;
        };
        if target < prev_block.end_address() {
            let offset = target - prev_addr;
            if offset % INSTRUCTION_SIZE == 0 {
                let split_idx = (offset / INSTRUCTION_SIZE) as usize;
                if split_idx > 0 && split_idx < prev_block.op_codes.len() {
                    let tail = prev_block.op_codes.split_off(split_idx);
                    let jump_table = prev_block.jump_table.take();
                    blocks.insert(
                        target,
                        Block {
                            address: target,
                            op_codes: tail,
                            jump_table,
                        },
                    );
                    return true;
                }
            }
        }
        false
    };

    let single_block_cap = max_instructions.clamp(64, BLOCK_INSTRUCTION_CAP);

    while let Some(addr) = worklist.pop() {
        if decoded >= max_instructions {
            break;
        }
        if blocks.contains_key(&addr) || split_if_interior(&mut blocks, addr) {
            continue;
        }
        let cap = leaders
            .range((std::ops::Bound::Excluded(addr), std::ops::Bound::Unbounded))
            .next()
            .map_or(single_block_cap, |&next| {
                usize::try_from((next - addr) / INSTRUCTION_SIZE)
                    .unwrap_or(single_block_cap)
                    .min(single_block_cap)
            });
        let mut block = decode_single_block(table, addr, cap, &read);
        if block.is_empty() {
            continue;
        }
        decoded += block.len();
        let mut succs = if decoded < max_instructions {
            block_successors(&block, entry)
        } else {
            Vec::new()
        };
        let last_name = block.op_codes.last().map(OpCode::inst_name);
        if follow_jump_tables && last_name == Some(InstName::Br) {
            block.jump_table = find_jump_table(block.end_address() - INSTRUCTION_SIZE, &read);
            if let Some(jump_table) = &block.jump_table {
                succs.extend(near_cases(jump_table, entry));
            }
        }
        let ends_in_call = matches!(last_name, Some(InstName::Bl | InstName::Blr));
        if ends_in_call && decoded < max_instructions.min(max_call_instructions) {
            let return_address = block.end_address();
            if return_address.abs_diff(entry) <= MAX_COND_BRANCH_DIST
                && call_can_return(table, return_address, &read)
            {
                succs.push(return_address);
            }
        }
        blocks.insert(addr, block);
        for succ in succs {
            if read(succ).is_some() && leaders.insert(succ) && !split_if_interior(&mut blocks, succ)
            {
                worklist.push(succ);
            }
        }
    }

    blocks.into_values().collect()
}

// ---------------------------------------------------------------------------
// AArch32 / Thumb block & function decoder (mirrors C# Decoder.cs)
// ---------------------------------------------------------------------------

/// A decoded `AArch32` (ARM or Thumb) basic block.
#[derive(Debug, Clone)]
pub struct Arm32Block {
    /// Start virtual address of the block.
    pub address: u64,
    /// One-past-the-end virtual address of the block (accounts for 2-byte T16
    /// and 4-byte A32/T32 instructions).
    pub end_address: u64,
    /// Decoded `(instruction, emitter)` pairs in program order.
    pub op_codes: Vec<(AArch32Inst, Arm32Emitter)>,
    /// Whether the last instruction of this block was predicated by an active
    /// Thumb `IT` block (meaning even an otherwise-unconditional branch can
    /// fall through when the `IT` condition is false).
    pub last_in_it_block: bool,
}

impl Arm32Block {
    /// Number of instructions in the block.
    #[must_use]
    pub fn len(&self) -> usize {
        self.op_codes.len()
    }

    /// `true` if no instructions were decoded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.op_codes.is_empty()
    }

    /// One-past-the-end address of the block.
    #[must_use]
    pub const fn end_address(&self) -> u64 {
        self.end_address
    }

    /// Whether execution can fall through past the last instruction to
    /// [`end_address`](Self::end_address).
    #[must_use]
    pub fn falls_through(&self) -> bool {
        let Some(&(last, _)) = self.op_codes.last() else {
            return false;
        };
        if self.last_in_it_block {
            // Predicated by IT: if condition is false, control skips the
            // instruction and falls through.
            return true;
        }
        if last.is_trap() {
            return false;
        }
        if last.is_unconditional_branch() {
            return false;
        }
        if last.is_call() && matches!(last.cond(), Condition::Al | Condition::Nv) {
            // Unconditional A32/Thumb `BL`/`BLX` exits to the dispatcher; its
            // return address re-enters as a separate dispatch unit.
            return false;
        }
        true
    }
}

/// Decode a single `AArch32` (ARM or Thumb) basic block starting at `address`,
/// stopping at a branch/exception, `limit_address` (outside an `IT` block),
/// `max_instructions`, or when `read` returns `None`.
///
/// Mirrors C# `Decoder.FillBlock`.
#[must_use]
pub fn decode_a32_single_block(
    table: &OpCodeTableArm32,
    address: u64,
    is_thumb: bool,
    limit_address: u64,
    max_instructions: usize,
    read: impl Fn(u64) -> Option<u32>,
) -> Arm32Block {
    let mut op_codes = Vec::new();
    let mut addr = address;
    let mut it_block_size: u8 = 0;
    let mut last_in_it_block = false;

    while op_codes.len() < max_instructions || it_block_size > 0 {
        if addr >= limit_address && it_block_size == 0 {
            break;
        }
        let Some(word) = read(addr) else {
            break;
        };
        let (inst, emitter) = if is_thumb {
            table.decode_thumb_with_emitter(addr, word)
        } else {
            table.decode_a32_with_emitter(addr, word)
        };

        let in_it = it_block_size > 0;
        let new_it = inst.it_block_size();
        if new_it > 0 {
            it_block_size = new_it;
            last_in_it_block = false;
        } else if it_block_size > 0 {
            it_block_size -= 1;
            last_in_it_block = in_it;
        } else {
            last_in_it_block = false;
        }

        addr += inst.size_bytes();
        let stop = inst.is_branch() || (inst.is_exception() && it_block_size == 0);
        op_codes.push((inst, emitter));
        if stop {
            break;
        }
    }

    Arm32Block {
        address,
        end_address: addr,
        op_codes,
        last_in_it_block,
    }
}

/// Static successor addresses of a decoded `AArch32`/Thumb block.
fn a32_block_successors(block: &Arm32Block, entry: u64) -> Vec<u64> {
    let Some(&(last, _)) = block.op_codes.last() else {
        return Vec::new();
    };
    let mut succs = Vec::with_capacity(2);
    if !last.is_call() {
        if let Some(target) = last.direct_branch_target() {
            let max_dist = if last.is_unconditional_branch() {
                MAX_UNCOND_BRANCH_DIST
            } else {
                MAX_COND_BRANCH_DIST
            };
            if target.abs_diff(block.address) <= max_dist
                && target.abs_diff(entry) <= MAX_COND_BRANCH_DIST
            {
                succs.push(target);
            }
        }
    }
    if block.falls_through() {
        succs.push(block.end_address);
    }
    succs
}

/// Decode a whole `AArch32` (ARM or Thumb) function reachable from `entry` by
/// following intra-function direct branches and fall-through edges.
///
/// Mirrors C# `Decoder.Decode` with single-pass split-aware leader discovery
/// and proper variable-length Thumb (2/4 byte) + `IT`-block boundary handling.
#[must_use]
pub fn decode_a32_function(
    table: &OpCodeTableArm32,
    entry: u64,
    is_thumb: bool,
    max_instructions: usize,
    read: impl Fn(u64) -> Option<u32>,
) -> Vec<Arm32Block> {
    let mut leaders: BTreeSet<u64> = BTreeSet::new();
    let mut blocks: BTreeMap<u64, Arm32Block> = BTreeMap::new();
    leaders.insert(entry);
    let mut worklist = vec![entry];
    let mut decoded = 0usize;
    let single_block_cap = max_instructions.clamp(64, BLOCK_INSTRUCTION_CAP);

    // Split an already-decoded A32/Thumb block at an instruction boundary
    // without re-decoding its tail (respecting variable-length 2/4 byte Thumb).
    let split_if_interior = |blocks: &mut BTreeMap<u64, Arm32Block>, target: u64| -> bool {
        let Some((&_prev_addr, prev_block)) = blocks.range_mut(..target).next_back() else {
            return false;
        };
        if target >= prev_block.end_address {
            return false;
        }
        // Only split cleanly when `target` lands on an exact decoded instruction
        // start outside an active IT-block interior.
        let mut split_idx = None;
        let mut it_rem: u8 = 0;
        for (idx, (inst, _)) in prev_block.op_codes.iter().enumerate() {
            if inst.address() == target {
                if it_rem == 0 {
                    split_idx = Some(idx);
                }
                break;
            }
            let new_it = inst.it_block_size();
            if new_it > 0 {
                it_rem = new_it;
            } else {
                it_rem = it_rem.saturating_sub(1);
            }
        }
        let Some(split_idx) = split_idx else {
            return false;
        };
        if split_idx == 0 {
            return false;
        }
        let orig_end = prev_block.end_address;
        let orig_last_it = prev_block.last_in_it_block;
        let tail = prev_block.op_codes.split_off(split_idx);
        prev_block.end_address = target;
        prev_block.last_in_it_block = false;
        blocks.insert(
            target,
            Arm32Block {
                address: target,
                end_address: orig_end,
                op_codes: tail,
                last_in_it_block: orig_last_it,
            },
        );
        true
    };

    while let Some(addr) = worklist.pop() {
        if decoded >= max_instructions {
            break;
        }
        if blocks.contains_key(&addr) || split_if_interior(&mut blocks, addr) {
            continue;
        }
        let limit = leaders
            .range((std::ops::Bound::Excluded(addr), std::ops::Bound::Unbounded))
            .next()
            .copied()
            .unwrap_or(u64::MAX);
        let block = decode_a32_single_block(table, addr, is_thumb, limit, single_block_cap, &read);
        if block.is_empty() {
            continue;
        }
        decoded += block.len();
        let succs = if decoded < max_instructions {
            a32_block_successors(&block, entry)
        } else {
            Vec::new()
        };
        blocks.insert(addr, block);
        for succ in succs {
            if read(succ).is_some() && leaders.insert(succ) && !split_if_interior(&mut blocks, succ)
            {
                worklist.push(succ);
            }
        }
    }

    blocks.into_values().collect()
}

#[cfg(test)]
mod tests {
    use super::{
        InstName, OpCodeTable, OpCodeTableArm32, decode_a32_single_block, decode_function,
        decode_function_across_calls, decode_single_block, direct_branch_target,
        is_block_terminator, is_frame_push,
    };

    /// Reads from a slice of instruction words based at `base`.
    fn reader(base: u64, words: &'static [u32]) -> impl Fn(u64) -> Option<u32> {
        move |addr: u64| {
            let index = usize::try_from(addr.checked_sub(base)? / 4).ok()?;
            words.get(index).copied()
        }
    }

    #[test]
    fn decodes_until_branch() {
        let table = OpCodeTable::new_a64();
        // NOP; ADD X0,X1,#1; B #8  -- the B terminates the block.
        const CODE: [u32; 3] = [0xD503_201F, 0x9100_0420, 0x1400_0002];
        let block = decode_single_block(&table, 0x1000, 64, reader(0x1000, &CODE));

        assert_eq!(block.len(), 3);
        assert_eq!(block.address, 0x1000);
        assert_eq!(block.end_address(), 0x100C);
        assert_eq!(block.op_codes[0].inst_name(), InstName::Nop);
        assert_eq!(block.op_codes[1].inst_name(), InstName::Add);
        assert_eq!(block.op_codes[2].inst_name(), InstName::B);
    }

    #[test]
    fn stops_at_first_terminator() {
        let table = OpCodeTable::new_a64();
        // B is the very first instruction -> single-instruction block.
        const CODE: [u32; 3] = [0x1400_0002, 0xD503_201F, 0xD503_201F];
        let block = decode_single_block(&table, 0, 64, reader(0, &CODE));
        assert_eq!(block.len(), 1);
        assert!(is_block_terminator(block.op_codes[0].inst_name()));
    }

    #[test]
    fn stops_when_code_runs_out() {
        let table = OpCodeTable::new_a64();
        // Two NOPs, no terminator -> decode stops when the reader is exhausted.
        const CODE: [u32; 2] = [0xD503_201F, 0xD503_201F];
        let block = decode_single_block(&table, 0x2000, 64, reader(0x2000, &CODE));
        assert_eq!(block.len(), 2);
        assert!(!is_block_terminator(block.op_codes[1].inst_name()));
    }

    #[test]
    fn discovery_counts_distinct_instructions_not_overlapping_walks() {
        let table = OpCodeTable::new_a64();
        // Layout (17 instructions total):
        //   0x00: B.NE +0x20            (target X=0x20, fall-through 0x04)
        //   0x04..0x1C: NOP x 7          (falls into X)
        //   0x20: CBZ X0, +0x08          (X; target 0x28, fall-through 0x24)
        //   0x24: NOP
        //   0x28..0x3C: NOP x 6
        //   0x40: RET
        // Discovery pops the entry's fall-through (0x04) before the target X.
        // Pre-split, that walk re-decoded straight THROUGH X to the RET (16
        // ops), exhausting a 16-instruction budget by overlap and dropping X
        // from the worklist -- X's block then decoded in phase 2 with its
        // conditional fall-through (0x24) absent, so the translator's
        // emission-order fall-through slid into unrelated code (the Z-A
        // `bad_variant_access` JIT miscompile). Split-aware discovery caps the
        // 0x04 walk at the known leader X, the distinct total (17) exceeds the
        // budget only on the final block, and every leader survives.
        let mut words = vec![0x5400_0101u32]; // B.NE #+0x20
        words.extend([0xD503_201Fu32; 7]); // 0x04..0x1C
        words.push(0xB400_0040); // 0x20: CBZ X0, #+0x08
        words.push(0xD503_201F); // 0x24
        words.extend([0xD503_201Fu32; 6]); // 0x28..0x3C
        words.push(0xD65F_03C0); // 0x40: RET
        let words: &'static [u32] = words.leak();
        let blocks = decode_function(&table, 0, 16, reader(0, words));

        let addrs: std::collections::HashSet<u64> = blocks.iter().map(|b| b.address).collect();
        for block in &blocks {
            let last = block.op_codes.last().unwrap();
            let conditional = matches!(
                last.inst_name(),
                InstName::B_Cond | InstName::Cbz | InstName::Cbnz | InstName::Tbz | InstName::Tbnz
            );
            if conditional || !is_block_terminator(last.inst_name()) {
                assert!(
                    addrs.contains(&block.end_address()),
                    "fall-through leader missing for block {:#x}..{:#x}",
                    block.address,
                    block.end_address()
                );
            }
        }
        let total: usize = blocks.iter().map(super::Block::len).sum();
        assert_eq!(total, 17, "every distinct instruction decoded exactly once");
    }

    #[test]
    fn respects_max_instructions() {
        let table = OpCodeTable::new_a64();
        let block = decode_single_block(&table, 0, 1, |_| Some(0xD503_201F)); // endless NOPs
        assert_eq!(block.len(), 1);
    }

    #[test]
    fn logical_shifted_register_negated_variants_decode() {
        let table = OpCodeTable::new_a64();
        let decode = |word: u32| {
            decode_single_block(&table, 0, 4, |addr: u64| (addr == 0).then_some(word)).op_codes[0]
                .inst_name()
        };
        // MVN x13,x23 = ORN x13,xzr,x23 (the encoding that spun qlaunch as Und).
        assert_eq!(decode(0xaa37_03ed), InstName::Orn);
        // ORR/ORN/ANDS/BICS x0,x1,x2 -- the N=1 negated forms decode distinctly, and
        // ANDS is no longer shadowed by the (previously mis-encoded) ORN entries.
        assert_eq!(decode(0xaa02_0020), InstName::Orr);
        assert_eq!(decode(0xaa22_0020), InstName::Orn);
        assert_eq!(decode(0xea02_0020), InstName::Ands);
        assert_eq!(decode(0xea22_0020), InstName::Bics);
    }

    #[test]
    fn multiply_add_and_subtract_decode_distinctly() {
        let table = OpCodeTable::new_a64();
        let decode = |word: u32| {
            decode_single_block(&table, 0, 4, |addr: u64| (addr == 0).then_some(word)).op_codes[0]
                .inst_name()
        };
        // MADD and MSUB differ only in bit 15 (o0). A mask that ignored o0 decoded
        // MSUB as MADD, so `Rd = Ra - Rn*Rm` was computed as `Ra + Rn*Rm`.
        assert_eq!(decode(0x9b08_0120), InstName::Madd); // MADD X0,X9,X8,X0
        assert_eq!(decode(0x9b08_8120), InstName::Msub); // MSUB X0,X9,X8,X0
    }

    #[test]
    fn scalar_integer_convert_to_fp_decodes_distinctly() {
        let table = OpCodeTable::new_a64();
        let decode = |word: u32| {
            decode_single_block(&table, 0, 4, |addr: u64| (addr == 0).then_some(word)).op_codes[0]
                .inst_name()
        };
        // The Advanced SIMD *scalar* two-register-misc integer->FP converts were
        // missing from the table (only the GP and vector forms were wired), so
        // `UCVTF S0,S0` (the encoding that spun qlaunch as `Und` -> emit_und trap)
        // decoded to nothing. The scalar marker is `11110` at bits[28:24]; the
        // vector marker is `01110`; the GP form has bit24=0 / no `11110`.
        assert_eq!(decode(0x7e21_d800), InstName::Ucvtf_S); // UCVTF S0,S0
        assert_eq!(decode(0x5e21_d800), InstName::Scvtf_S); // SCVTF S0,S0
        assert_eq!(decode(0x7e61_d800), InstName::Ucvtf_S); // UCVTF D0,D0 (sz=1)
        assert_eq!(decode(0x5e61_d800), InstName::Scvtf_S); // SCVTF D0,D0
        // The new scalar entries must not shadow the vector or GP forms.
        assert_eq!(decode(0x6e21_d800), InstName::Ucvtf_V); // UCVTF V0.4S,V0.4S
        assert_eq!(decode(0x4e21_d800), InstName::Scvtf_V); // SCVTF V0.4S,V0.4S
        assert_eq!(decode(0x1e23_0000), InstName::Ucvtf_Gp); // UCVTF S0,W0
        assert_eq!(decode(0x1e22_0000), InstName::Scvtf_Gp); // SCVTF S0,W0
    }

    #[test]
    fn multiply_long_add_and_subtract_decode_distinctly() {
        let table = OpCodeTable::new_a64();
        let decode = |word: u32| {
            decode_single_block(&table, 0, 4, |addr: u64| (addr == 0).then_some(word)).op_codes[0]
                .inst_name()
        };
        // The long multiply-accumulates differ only in bit 15 (o0): 0 = add,
        // 1 = subtract. Identical masks decoded the subtract forms as the add
        // forms (`Ra + Wn*Wm` instead of `Ra - Wn*Wm`), which left a base-62
        // `x % 62` unreduced in qlaunch and produced a wild table index.
        assert_eq!(decode(0x9ba1_0420), InstName::Umaddl); // UMADDL X0,W1,W1,X1
        assert_eq!(decode(0x9ba1_8420), InstName::Umsubl); // UMSUBL X0,W1,W1,X1
        assert_eq!(decode(0x9bad_ba0e), InstName::Umsubl); // UMSUBL X14,W16,W13,X14 (the faulting insn)
        assert_eq!(decode(0x9b21_0420), InstName::Smaddl); // SMADDL X0,W1,W1,X1
        assert_eq!(decode(0x9b21_8420), InstName::Smsubl); // SMSUBL X0,W1,W1,X1
    }

    #[test]
    fn adrp_immediate_is_independent_of_destination_register() {
        use crate::decoders::opcode::OpCode;
        let table = OpCodeTable::new_a64();
        // Two real `ADRP` words from a firmware sysmodule, both targeting page
        // 0x8091000 from the same code page, differing only in `Rd` (x22 vs x8).
        // The 21-bit PC-relative immediate must be identical (0x8a); a decoder that
        // captured `Rd[4:3]` into the immediate would yield 0x8a vs 0x8b and place
        // the second a page too high (a hard-to-find null deref downstream).
        let addr = 0x8007490;
        let decode_imm = |a: u64, w: u32| match table.decode(a, w) {
            OpCode::Adr(v) => v.immediate,
            other => panic!("expected ADR/ADRP, got {:?}", other.inst_name()),
        };
        let imm_x22 = decode_imm(addr, 0xD000_0456); // adrp x22, #0x8091000
        let imm_x8 = decode_imm(addr + 4, 0xD000_0448); // adrp x8, #0x8091000
        assert_eq!(imm_x22, 0x8a, "adrp immediate (x22)");
        assert_eq!(imm_x8, 0x8a, "adrp immediate must not depend on Rd");
        // Both resolve to the same page address.
        let adrp_target = |a: u64, imm: i64| (a & !0xFFF).wrapping_add((imm as u64) << 12);
        assert_eq!(adrp_target(addr, imm_x22), 0x8091000);
        assert_eq!(adrp_target(addr + 4, imm_x8), 0x8091000);
    }

    #[test]
    fn multiply_high_decodes_with_operands() {
        use crate::decoders::opcode::OpCode;
        let table = OpCodeTable::new_a64();
        // UMULH x8, x8, x21 (0x9bd57d08) from a firmware divide-by-constant
        // sequence: the fixed `11111` is the `Ra` field (bits [14:10]), not `Rn`
        // (bits [9:5]). A pattern that pinned `11111` at `Rn` would only match when
        // the multiplicand happens to be x31, decoding everything else to `Und`.
        match table.decode(0x8008588, 0x9BD5_7D08) {
            OpCode::Mul(v) => {
                assert_eq!(v.alu.base.inst_name, InstName::Umulh);
                assert_eq!(v.alu.rd, 8);
                assert_eq!(v.alu.rn, 8);
                assert_eq!(v.rm, 21);
            }
            other => panic!("UMULH must decode as Mul, got {:?}", other.inst_name()),
        }
        // SMULH x0, x1, x2 (0x9B42_7C20).
        match table.decode(0, 0x9B42_7C20) {
            OpCode::Mul(v) => {
                assert_eq!(v.alu.base.inst_name, InstName::Smulh);
                assert_eq!(v.alu.rd, 0);
                assert_eq!(v.alu.rn, 1);
                assert_eq!(v.rm, 2);
            }
            other => panic!("SMULH must decode as Mul, got {:?}", other.inst_name()),
        }
    }

    #[test]
    fn extracts_direct_branch_target() {
        let table = OpCodeTable::new_a64();
        // B #8 at 0x1000 -> target 0x1008.
        let op = table.decode(0x1000, 0x1400_0002);
        assert_eq!(direct_branch_target(&op), Some(0x1008));
        // RET has no static target.
        let ret = table.decode(0x1000, 0xD65F_03C0);
        assert_eq!(direct_branch_target(&ret), None);
    }

    #[test]
    fn decodes_function_with_forward_branch() {
        let table = OpCodeTable::new_a64();
        // 0x1000: B #8        -> 0x1008   (0x1400_0002)
        // 0x1004: NOP                     (dead: never a leader)
        // 0x1008: RET                     (0xD65F_03C0)
        const CODE: [u32; 3] = [0x1400_0002, 0xD503_201F, 0xD65F_03C0];
        let blocks = decode_function(&table, 0x1000, 256, reader(0x1000, &CODE));

        assert_eq!(blocks.len(), 2, "the dead NOP is not a block leader");
        assert_eq!(blocks[0].address, 0x1000);
        assert_eq!(blocks[0].op_codes[0].inst_name(), InstName::B);
        assert_eq!(blocks[1].address, 0x1008);
        assert_eq!(blocks[1].op_codes[0].inst_name(), InstName::Ret);
    }

    #[test]
    fn decodes_function_with_conditional_fallthrough() {
        let table = OpCodeTable::new_a64();
        // 0x2000: CBZ X0,#8   -> 0x2008   (0xB400_0040)  + fall-through 0x2004
        // 0x2004: NOP                     (0xD503_201F)
        // 0x2008: RET                     (0xD65F_03C0)
        const CODE: [u32; 3] = [0xB400_0040, 0xD503_201F, 0xD65F_03C0];
        let blocks = decode_function(&table, 0x2000, 256, reader(0x2000, &CODE));

        let addrs: Vec<u64> = blocks.iter().map(|b| b.address).collect();
        assert_eq!(addrs, vec![0x2000, 0x2004, 0x2008]);
        assert_eq!(blocks[0].op_codes[0].inst_name(), InstName::Cbz);
    }

    #[test]
    fn decodes_function_with_backward_branch_loop() {
        let table = OpCodeTable::new_a64();
        // 0x3000: NOP                     (loop body)
        // 0x3004: NOP
        // 0x3008: CBNZ X0,#-8 -> 0x3000   (0xB5FF_FFC0)  + fall-through 0x300C
        // 0x300C: RET
        const CODE: [u32; 4] = [0xD503_201F, 0xD503_201F, 0xB5FF_FFC0, 0xD65F_03C0];
        let blocks = decode_function(&table, 0x3000, 256, reader(0x3000, &CODE));

        // The loop header 0x3000 is the entry; the body runs to the CBNZ.
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].address, 0x3000);
        assert_eq!(blocks[0].len(), 3);
        assert_eq!(blocks[0].op_codes[2].inst_name(), InstName::Cbnz);
        assert_eq!(blocks[1].address, 0x300C);
    }

    #[test]
    fn calls_are_followed_only_on_request_and_within_the_budget() {
        let table = OpCodeTable::new_a64();
        // 0x5000: BL  #0x1000
        // 0x5004: NOP
        // 0x5008: BLR X1
        // 0x500C: RET
        const CODE: [u32; 4] = [0x9400_0400, 0xD503_201F, 0xD63F_0020, 0xD65F_03C0];
        let read = reader(0x5000, &CODE);
        let starts = |max_call_instructions: usize| -> Vec<u64> {
            decode_function_across_calls(&table, 0x5000, 256, max_call_instructions, &read)
                .iter()
                .map(|b| b.address)
                .collect()
        };

        assert_eq!(starts(256), [0x5000, 0x5004, 0x500C]);
        // Three instructions are already decoded once the BLR is reached.
        assert_eq!(starts(3), [0x5000, 0x5004]);
        assert_eq!(starts(0), [0x5000]);
        assert_eq!(decode_function(&table, 0x5000, 256, &read).len(), 1);
    }

    #[test]
    fn code_after_a_noreturn_call_is_not_followed() {
        let table = OpCodeTable::new_a64();
        for (after, name) in [
            (0xD420_0020u32, "BRK #1"),
            (0x0000_0000, "UDF #0"),
            (0xA9BF_7BFD, "STP X29, X30, [SP, #-16]!"),
            (0x6DBD_23E9, "STP D9, D8, [SP, #-48]!"),
            (0xF81E_0FFE, "STR X30, [SP, #-32]!"),
            (0xD101_83FF, "SUB SP, SP, #0x60"),
        ] {
            // BL #0x1000; <after>; RET
            let code = [0x9400_0400, after, 0xD65F_03C0];
            let read = |addr: u64| code.get(usize::try_from(addr / 4).ok()?).copied();
            let blocks = decode_function_across_calls(&table, 0, 256, 256, read);
            assert_eq!(blocks.len(), 1, "{name}");
        }
        for (word, name) in [
            (0xA8C1_7BFDu32, "LDP X29, X30, [SP], #16"),
            (0xA901_53F3, "STP X19, X20, [SP, #16]"),
            (0x9100_43FF, "ADD SP, SP, #16"),
            (0xF900_07E0, "STR X0, [SP, #8]"),
            (0xD100_43A0, "SUB X0, X29, #16"),
        ] {
            assert!(!is_frame_push(word), "{name}");
        }
    }

    #[test]
    fn splits_block_when_branch_targets_its_middle() {
        let table = OpCodeTable::new_a64();
        // 0x4000: CBNZ X0,#8  -> 0x4008   (0xB500_0040)  + fall-through 0x4004
        // 0x4004: NOP                     (would run into 0x4008 if not split)
        // 0x4008: RET
        const CODE: [u32; 3] = [0xB500_0040, 0xD503_201F, 0xD65F_03C0];
        let blocks = decode_function(&table, 0x4000, 256, reader(0x4000, &CODE));

        // 0x4008 is a branch target, so the 0x4004 fall-through block is capped
        // at it -> three single-instruction blocks, none overlapping.
        let addrs: Vec<u64> = blocks.iter().map(|b| b.address).collect();
        assert_eq!(addrs, vec![0x4000, 0x4004, 0x4008]);
        assert!(blocks.iter().all(|b| b.len() == 1));
        assert_eq!(blocks[1].op_codes[0].inst_name(), InstName::Nop);
    }

    #[test]
    fn jump_tables_are_followed_if_all_cases_fit() {
        let table = OpCodeTable::new_a64();
        let code = |cases: [u32; 4]| {
            let code = [
                0x7100_0D1F, // 0x1000: CMP  W8, #3
                0x5400_01A8, // 0x1004: B.HI 0x1038
                0x1000_01A9, // 0x1008: ADR  X9, 0x103C
                0xB8A8_7928, // 0x100C: LDRSW X8, [X9, X8, LSL #2]
                0x8B09_0108, // 0x1010: ADD  X8, X8, X9
                0xD61F_0100, // 0x1014: BR   X8
                0xD503_201F, // 0x1018: NOP
                0xD503_201F, // 0x101C: NOP
                0x1400_0006, // 0x1020: B    0x1038
                0xD503_201F, // 0x1024: NOP
                0x1400_0004, // 0x1028: B    0x1038
                0x9100_0400, // 0x102C: ADD  X0, X0, #1
                0xD503_201F, // 0x1030: NOP
                0xD503_201F, // 0x1034: NOP
                0xD65F_03C0, // 0x1038: RET
            ];
            [&code[..], &cases.map(|case: u32| case.wrapping_sub(0x103C))].concat()
        };
        let decode = |code: &[u32], max_instructions| {
            let read = |addr: u64| {
                let index = usize::try_from(addr.checked_sub(0x1000)? / 4).ok()?;
                code.get(index).copied()
            };
            let blocks = decode_function_across_calls(&table, 0x1000, max_instructions, 0, read);
            let plain = decode_function(&table, 0x1000, max_instructions, read);
            let addresses = |blocks: &[super::Block]| -> Vec<u64> {
                blocks.iter().map(|block| block.address).collect()
            };
            assert_eq!(addresses(&plain), [0x1000, 0x1008, 0x1038]);
            assert!(plain.iter().all(|block| block.jump_table.is_none()));
            let with_table: Vec<u64> = blocks
                .iter()
                .filter(|block| block.jump_table.is_some())
                .map(|block| block.address)
                .collect();
            (addresses(&blocks), with_table)
        };

        let distinct = code([0x1018, 0x1024, 0x102C, 0x1038]);
        let with_cases = vec![0x1000, 0x1008, 0x1018, 0x1024, 0x102C, 0x1038];
        assert_eq!(decode(&distinct, 64), (with_cases, vec![0x1008]));
        // Without room for all of them, the `BR` is left to the dispatcher.
        let without_cases = vec![0x1000, 0x1008, 0x1038];
        assert_eq!(decode(&distinct, 12), (without_cases, vec![]));

        // A case in the middle of what computes the address.
        let overlapping = code([0x1018, 0x1018, 0x1010, 0x1038]);
        let split = vec![0x1000, 0x1008, 0x1010, 0x1018, 0x1038];
        assert_eq!(decode(&overlapping, 64), (split, vec![0x1010]));
        // Cases out of reach, and too far away.
        let distant = code([0x1018, 0x1018, 0x0FF0, 0x9000]);
        let near = vec![0x1000, 0x1008, 0x1018, 0x1038];
        assert_eq!(decode(&distant, 64), (near, vec![0x1008]));
    }

    /// Regression guard for the load/store decode masks. Several entries in the
    /// A64 table shared identical masks (e.g. `Str`/`Ldrs`, `Ldxr`/`Ldar`,
    /// `Stxr`/`Stlr`), so the wrong instruction won the bucket lookup. These
    /// canonical encodings must each decode to their own instruction.
    #[test]
    fn load_store_encodings_decode_distinctly() {
        let t = OpCodeTable::new_a64();
        let cases: &[(u32, InstName)] = &[
            (0xF900_0001, InstName::Str),  // STR  X1, [X0]
            (0xF940_0002, InstName::Ldr),  // LDR  X2, [X0]
            (0xC85F_7C20, InstName::Ldxr), // LDXR X0, [X1]
            (0xC802_7C20, InstName::Stxr), // STXR W2, X0, [X1]
            (0xC8DF_FC20, InstName::Ldar), // LDAR X0, [X1]
            (0xC89F_FC20, InstName::Stlr), // STLR X0, [X1]
            (0xA940_0440, InstName::Ldp),  // LDP  X0, X1, [X2]
            (0xA900_0440, InstName::Stp),  // STP  X0, X1, [X2]
        ];
        for &(word, expected) in cases {
            assert_eq!(
                t.decode(0, word).inst_name(),
                expected,
                "0x{word:08X} should decode as {expected:?}"
            );
        }
    }

    #[test]
    fn thumb_it_block_is_not_truncated_by_max_instructions() {
        let table = OpCodeTableArm32::new();
        // 0x1000: ITTEE EQ (0xBF07, 4 predicated instructions)
        // 0x1002..0x1008: 4x NOP (0xBF00)
        // Setting max_instructions=2 must still decode through the end of the IT block (5 insts).
        let words: [(u64, u32); 5] = [
            (0x1000, 0xBF07),
            (0x1002, 0xBF00),
            (0x1004, 0xBF00),
            (0x1006, 0xBF00),
            (0x1008, 0xBF00),
        ];
        let block = decode_a32_single_block(&table, 0x1000, true, u64::MAX, 2, |a| {
            words.iter().find(|&&(addr, _)| addr == a).map(|&(_, w)| w)
        });
        assert_eq!(block.op_codes.len(), 5);
        assert!(block.last_in_it_block);
    }
}
