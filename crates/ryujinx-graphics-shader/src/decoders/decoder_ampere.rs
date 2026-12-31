// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Ampere (`SM86`/`SM87`, Switch 2 / T239) shader binary decoder.
//!
//! Decodes 128-bit Ampere machine code (no scheduling words, uniform registers
//! and uniform predicates, convergence barriers `BSSY`/`BSYNC`, `CALL`/`RET`)
//! into the shared [`DecodedProgram`] basic-block CFG used by the rest of the
//! translator pipeline.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use super::ampere_op::AmpereOp;
use super::block::{Block, is_unconditional_branch};
use super::decoded_program::{DecodedFunction, DecodedProgram};
use super::decoder::{
    Context, MAX_BLOCK_OPS, MAX_DECODED_BLOCKS, binary_search, get_block, remap_handles,
    retain_placed_handles, set_user_attribute_uses_raw, split_block,
};
use super::inst_op::InstOp;
use super::inst_props::InstProps;
use crate::gpu_accessor::GpuAccessor;
use crate::instructions::ampere::{self, ampere_opcodes};
use crate::ir::register_consts;
use crate::translation::attribute_consts;
use crate::translation::feature_flags::FeatureFlags;
use crate::translation::shader_definitions::ShaderDefinitions;

/// Byte size of one 128-bit Ampere instruction.
pub const AMPERE_INST_SIZE: u64 = 16;

/// Decodes a 128-bit Ampere shader binary into a [`DecodedProgram`].
///
/// A `CALL` into code that never executes `RET` (e.g. a predicated jump into a
/// shared `EXIT` tail) is automatically reclassified as a direct branch.
#[must_use]
pub fn decode_ampere(
    definitions: &mut ShaderDefinitions,
    gpu_accessor: &dyn GpuAccessor,
    start_address: u64,
) -> DecodedProgram {
    let mut jumps: HashSet<u64> = HashSet::new();

    for _ in 0..32 {
        let program = decode_ampere_pass(definitions, gpu_accessor, start_address, &jumps);
        let mut changed = false;

        for function in program.functions() {
            if function.address != 0 {
                let has_ret = function.blocks.as_ref().is_some_and(|blocks| {
                    blocks.iter().any(|b| {
                        !b.op_codes.is_empty()
                            && AmpereOp::from_inst(&b.get_last_op()).opcode() == ampere_opcodes::RET
                    })
                });
                if !has_ret {
                    changed |= jumps.insert(function.address);
                }
            }
        }

        if !changed {
            return program;
        }
    }

    decode_ampere_pass(definitions, gpu_accessor, start_address, &jumps)
}

/// Computes the target address of an Ampere `BRA` or `CALL` instruction.
#[must_use]
pub const fn ampere_target(op: &InstOp) -> u64 {
    let a = AmpereOp::from_inst(op);
    (op.address as i64)
        .wrapping_add(AMPERE_INST_SIZE as i64)
        .wrapping_add(a.branch_offset()) as u64
}

/// Returns `true` if this Ampere branch-like instruction unconditionally
/// transfers control and never falls through to the next instruction.
#[must_use]
pub const fn is_unconditional_ampere(op: &InstOp) -> bool {
    let a = AmpereOp::from_inst(op);
    let opcode = a.opcode();
    if opcode == ampere_opcodes::CALL {
        return false;
    }

    if a.pred() != register_consts::PREDICATE_TRUE_INDEX || a.pred_inv() {
        return false;
    }

    if opcode == ampere_opcodes::BRA
        || opcode == ampere_opcodes::EXIT
        || opcode == ampere_opcodes::KILL
    {
        return a.bits(87, 90) == register_consts::PREDICATE_TRUE_INDEX && !a.bit(90);
    }

    true
}

#[allow(clippy::too_many_lines)]
fn decode_ampere_pass(
    definitions: &mut ShaderDefinitions,
    gpu_accessor: &dyn GpuAccessor,
    start_address: u64,
    jumps: &HashSet<u64>,
) -> DecodedProgram {
    let mut context = Context::new(gpu_accessor);
    let mut brx_tables: HashMap<u64, BrxTableAmpere> = HashMap::new();
    let mut functions_queue: VecDeque<u64> = VecDeque::new();
    let mut functions_visited: HashMap<u64, DecodedFunction> = HashMap::new();

    let enqueue_function = |functions_visited: &mut HashMap<u64, DecodedFunction>,
                            functions_queue: &mut VecDeque<u64>,
                            address: u64| {
        if let std::collections::hash_map::Entry::Vacant(entry) = functions_visited.entry(address) {
            entry.insert(DecodedFunction::new(address));
            functions_queue.push_back(address);
        }
    };

    enqueue_function(&mut functions_visited, &mut functions_queue, 0);

    while let Some(current_addr) = functions_queue.pop_front() {
        let mut arena: Vec<Block> = Vec::new();
        let mut order: Vec<usize> = Vec::new();
        let mut work_queue: VecDeque<usize> = VecDeque::new();
        let mut visited: HashMap<u64, usize> = HashMap::new();

        get_block(&mut arena, &mut work_queue, &mut visited, current_addr);

        loop {
            while let Some(curr) = work_queue.pop_front() {
                if order.len() >= MAX_DECODED_BLOCKS {
                    gpu_accessor.log(&format!(
                        "Ampere shader decoder hit block limit (start={start_address:#x}, curr={:#x}); truncating decode.",
                        arena[curr].address
                    ));
                    work_queue.clear();
                    break;
                }
                let curr_addr = arena[curr].address;

                let (found, n_pos) = binary_search(&arena, &order, curr_addr);
                if found {
                    let n_handle = order[n_pos];
                    if arena[n_handle].address == curr_addr {
                        continue;
                    }
                    split_block(&mut arena, n_handle, curr);
                    order.insert(n_pos + 1, curr);
                    continue;
                }

                let mut limit_address = u64::MAX;
                if !order.is_empty() {
                    let n_handle = order[n_pos];
                    let next_index = n_pos + 1;
                    if arena[n_handle].address < curr_addr && next_index < order.len() {
                        limit_address = arena[order[next_index]].address;
                    } else if arena[n_handle].address > curr_addr {
                        limit_address = arena[n_handle].address;
                    }
                }

                let terminated_by_zeros = fill_block_ampere(
                    definitions,
                    gpu_accessor,
                    &mut context,
                    &mut arena[curr],
                    limit_address,
                    start_address,
                );

                if !arena[curr].op_codes.is_empty() {
                    let last_op = arena[curr].get_last_op();
                    let last = AmpereOp::from_inst(&last_op);
                    let last_opcode = last.opcode();

                    let jump_call = last_opcode == ampere_opcodes::CALL
                        && jumps.contains(&ampere_target(&last_op));

                    if last_opcode == ampere_opcodes::CALL && !jump_call {
                        let target = ampere_target(&last_op);
                        if target <= 4 * 1024 * 1024 {
                            enqueue_function(&mut functions_visited, &mut functions_queue, target);
                            if let Some(func) = functions_visited.get_mut(&target) {
                                func.add_caller(current_addr);
                            }
                        }
                    } else if last_opcode == ampere_opcodes::BRA || jump_call {
                        let target_addr = ampere_target(&last_op);
                        if target_addr <= 4 * 1024 * 1024 {
                            let succ =
                                get_block(&mut arena, &mut work_queue, &mut visited, target_addr);
                            arena[curr].successors.push(succ);
                            arena[succ].predecessors.push(curr);
                        }
                    }

                    let uncond_jump_call = jump_call
                        && last.pred() == register_consts::PREDICATE_TRUE_INDEX
                        && !last.pred_inv();
                    if !terminated_by_zeros
                        && !is_unconditional_branch(&last_op)
                        && !uncond_jump_call
                    {
                        let end_addr = arena[curr].end_address;
                        let succ = get_block(&mut arena, &mut work_queue, &mut visited, end_addr);
                        arena[curr].successors.insert(0, succ);
                        arena[succ].predecessors.push(curr);
                    }
                }

                if order.is_empty() {
                    order.push(curr);
                } else {
                    let n_handle = order[n_pos];
                    let at = n_pos + usize::from(arena[n_handle].address < curr_addr);
                    order.insert(at, curr);
                }
            }

            let has_new_target = find_brx_targets_ampere(
                &mut context,
                gpu_accessor,
                start_address,
                &mut arena,
                &order,
                &mut work_queue,
                &mut visited,
                &mut brx_tables,
            );

            if !has_new_target {
                break;
            }
        }

        let mut final_index = vec![usize::MAX; arena.len()];
        for (i, &h) in order.iter().enumerate() {
            final_index[h] = i;
        }
        let mut final_blocks: Vec<Block> = Vec::with_capacity(order.len());
        for &h in &order {
            let mut blk = std::mem::replace(&mut arena[h], Block::new(0));
            retain_placed_handles(&mut blk.successors, &final_index);
            retain_placed_handles(&mut blk.predecessors, &final_index);
            remap_handles(&mut blk.successors, &final_index);
            remap_handles(&mut blk.predecessors, &final_index);
            final_blocks.push(blk);
        }

        if let Some(func) = functions_visited.get_mut(&current_addr) {
            func.set_blocks(final_blocks);
        }
    }

    DecodedProgram::new(
        0,
        functions_visited,
        context.attribute_usage,
        context.used_features,
        context.clip_distances_written,
        context.cb1_data_size,
    )
}

#[allow(clippy::too_many_lines)]
fn fill_block_ampere(
    definitions: &mut ShaderDefinitions,
    gpu_accessor: &dyn GpuAccessor,
    context: &mut Context<'_>,
    block: &mut Block,
    limit_address: u64,
    start_address: u64,
) -> bool {
    let mut address = block.address;
    let mut consecutive_zeros = 0u32;
    let mut terminated_by_zeros = false;

    loop {
        if address.saturating_add(AMPERE_INST_SIZE - 1) >= limit_address
            || block.op_codes.len() >= MAX_BLOCK_OPS
        {
            break;
        }

        let words =
            gpu_accessor.get_code(start_address.wrapping_add(address), AMPERE_INST_SIZE as i32);
        if words.len() < 2 {
            terminated_by_zeros = true;
            break;
        }

        let lo = words[0];
        let hi = words[1];
        if lo == 0 && hi == 0 {
            consecutive_zeros += 1;
            if consecutive_zeros >= 8 {
                let pop_n = (consecutive_zeros as usize - 1).min(block.op_codes.len());
                block.op_codes.truncate(block.op_codes.len() - pop_n);
                terminated_by_zeros = true;
                break;
            }
        } else {
            consecutive_zeros = 0;
        }

        let op = ampere::get_op(address, lo, hi);
        let a = AmpereOp::from_inst(&op);

        match a.opcode() {
            ampere_opcodes::IPA => {
                set_user_attribute_uses_raw(
                    definitions,
                    context,
                    a.bits(64, 72) << 2,
                    1,
                    false,
                    false,
                    false,
                );
            }
            ampere_opcodes::IPA_IDX => {
                set_user_attribute_uses_raw(definitions, context, 0, 1, false, true, false);
            }
            ampere_opcodes::ALD => {
                set_user_attribute_uses_raw(
                    definitions,
                    context,
                    a.bits(40, 50),
                    a.bits(74, 76) + 1,
                    a.bit(79),
                    a.ra() != register_consts::REGISTER_ZERO_INDEX,
                    a.bit(76),
                );
            }
            ampere_opcodes::AST => {
                if a.bit(76) && !a.bit(77) && a.ra() != register_consts::REGISTER_ZERO_INDEX {
                    set_user_attribute_uses_raw(
                        definitions,
                        context,
                        attribute_consts::USER_ATTRIBUTE_PER_PATCH_BASE as i32,
                        ((attribute_consts::USER_ATTRIBUTE_PER_PATCH_END
                            - attribute_consts::USER_ATTRIBUTE_PER_PATCH_BASE)
                            / 4) as i32,
                        true,
                        false,
                        true,
                    );
                } else {
                    set_user_attribute_uses_raw(
                        definitions,
                        context,
                        a.bits(40, 50),
                        a.bits(74, 76) + 1,
                        true,
                        a.ra() != register_consts::REGISTER_ZERO_INDEX,
                        a.bit(76),
                    );
                }
            }
            0x389 | 0x589 | 0x989 | 0xf89 => {
                context.set_used_feature(FeatureFlags::SHUFFLE);
            }
            ampere_opcodes::LDL | 0x387 | 0x987 => {
                context.set_used_feature(FeatureFlags::LOCAL_MEMORY);
            }
            0x927 | 0x984 | 0x388 | 0x988 | 0x98c | 0x38c | 0x38d | 0xf8c | 0xfae | 0xdae => {
                context.set_used_feature(FeatureFlags::SHARED_MEMORY);
            }
            0x986 | 0x386 | 0x98e | 0x9a8 | 0x3a8 | 0x3a9 | 0x9a9 | 0x59f | 0xb9b | 0xf9b
            | 0x99b | 0xb9d | 0x99c | 0x99e | 0x593 | 0x595 | 0x394 | 0x396 | 0x3a0 => {
                context.set_used_feature(FeatureFlags::STORE);
            }
            _ => {}
        }

        block.op_codes.push(op);
        address = address.wrapping_add(AMPERE_INST_SIZE);

        if op.props.contains(InstProps::BRA) {
            break;
        }
    }

    block.end_address = address;
    terminated_by_zeros
}

const AMPERE_OP_ULDC: u16 = 0xabb;
const AMPERE_OP_SHF_IMM: u16 = 0x819;
const AMPERE_OP_USHF_IMM: u16 = 0x899;
const AMPERE_OP_IMNMX_IMM: u16 = 0x817;
const AMPERE_OP_UIMNMX_IMM: u16 = 0x885;
const AMPERE_OP_ISETP_IMM: u16 = 0x80c;
const AMPERE_OP_UISETP_IMM: u16 = 0x88c;
const AMPERE_OP_R2UR: u16 = 0x3c2;

struct BrxTableAmpere {
    base: i32,
    max_entries: Option<u32>,
    entry: i32,
    ended: bool,
    targets: HashSet<u64>,
}

const fn ampere_rd_for(op: AmpereOp, uniform: bool) -> i32 {
    if uniform { op.bits(16, 22) } else { op.rd() }
}

const fn ampere_ra_for(op: AmpereOp, uniform: bool) -> i32 {
    if uniform { op.bits(24, 30) } else { op.ra() }
}

const fn ampere_rc_for(op: AmpereOp, uniform: bool) -> i32 {
    if uniform { op.bits(64, 70) } else { op.rc() }
}

const fn ampere_zero_reg(uniform: bool) -> i32 {
    if uniform {
        register_consts::UNIFORM_ZERO_INDEX
    } else {
        register_consts::REGISTER_ZERO_INDEX
    }
}

fn ampere_writes_reg(op: AmpereOp, reg: i32, uniform: bool) -> bool {
    let opcode = op.opcode();
    ampere_rd_for(op, uniform) == reg
        && ampere::writes_rd(opcode)
        && (ampere::has_uniform_guard(opcode) == uniform || (uniform && opcode == AMPERE_OP_R2UR))
}

#[allow(clippy::too_many_arguments)]
fn find_brx_targets_ampere(
    context: &mut Context<'_>,
    gpu_accessor: &dyn GpuAccessor,
    start_address: u64,
    arena: &mut Vec<Block>,
    order: &[usize],
    work_queue: &mut VecDeque<usize>,
    visited: &mut HashMap<u64, usize>,
    tables: &mut HashMap<u64, BrxTableAmpere>,
) -> bool {
    let mut has_new_target = false;

    for &handle in order {
        let last_op = arena[handle].get_last_op();
        let op = AmpereOp::from_inst(&last_op);
        let opcode = op.opcode();

        if (opcode == ampere_opcodes::BRX || opcode == ampere_opcodes::BRXU)
            && !tables.contains_key(&last_op.address)
        {
            let uniform = opcode == ampere_opcodes::BRXU;
            let (b, max_entries) =
                find_brx_table_ampere(arena, handle, ampere_ra_for(op, uniform), uniform);
            if b >= 0 {
                tables.insert(
                    last_op.address,
                    BrxTableAmpere {
                        base: b,
                        max_entries,
                        entry: 0,
                        ended: false,
                        targets: HashSet::new(),
                    },
                );
            }
        }
    }

    let table_bases: BTreeSet<i32> = tables.values().map(|t| t.base).collect();

    for &handle in order {
        let last_op = arena[handle].get_last_op();
        let brx = AmpereOp::from_inst(&last_op);
        let opcode = brx.opcode();
        if opcode != ampere_opcodes::BRX && opcode != ampere_opcodes::BRXU {
            continue;
        }

        let Some(table) = tables.get_mut(&last_op.address) else {
            continue;
        };
        if table.ended {
            continue;
        }

        let next = (last_op.address as i64)
            .wrapping_add(AMPERE_INST_SIZE as i64)
            .wrapping_add(brx.branch_offset());
        let mut table_end = gpu_accessor.query_constant_buffer_1_size();

        if let Some(max_entries) = table.max_entries {
            let byte_len = u64::from(max_entries).saturating_mul(4);
            let bounded_end = (table.base as u64).saturating_add(byte_len);
            table_end = table_end.min(i32::try_from(bounded_end).unwrap_or(i32::MAX));
        }

        for &b in &table_bases {
            if b > table.base {
                table_end = table_end.min(b);
                break;
            }
        }

        while i64::from(table.base) + i64::from(table.entry) * 4 + 4 <= i64::from(table_end) {
            const MAX_BRX_TARGET_OFFSET: u64 = 4 * 1024 * 1024;
            let entry_word = context.constant_buffer_1_read(table.base + table.entry * 4) as i32;
            let target = next.wrapping_add(i64::from(entry_word));
            table.entry += 1;

            if target == 0 {
                if table.max_entries.is_none() && !table.targets.is_empty() {
                    table.ended = true;
                    break;
                }
                continue;
            }

            if target < 0
                || (target as u64) > MAX_BRX_TARGET_OFFSET
                || (target as u64) % AMPERE_INST_SIZE != 0
            {
                table.ended = true;
                break;
            }
            let target_words = gpu_accessor.get_code(
                start_address.wrapping_add(target as u64),
                AMPERE_INST_SIZE as i32,
            );
            if target_words.len() < 2
                || (target_words[0] == 0 && target_words[1] == 0)
                || (table.max_entries.is_none()
                    && !ampere::is_valid_opcode((target_words[0] & 0xfff) as u16))
            {
                table.ended = true;
                break;
            }

            let target_u64 = target as u64;
            if table.targets.insert(target_u64) {
                let t = get_block(arena, work_queue, visited, target_u64);
                arena[t].predecessors.push(handle);
                arena[handle].successors.push(t);
                has_new_target = true;
                break;
            }
        }
    }

    has_new_target
}

/// Finds the `c[1]` jump-table base offset and optional entry-count upper bound
/// for an Ampere `BRX`/`BRXU` instruction.
///
/// Mirrors Maxwell's `find_brx_target_range`: walks backwards from `LDC`
/// (`0xb82`) / `ULDC` (`0xabb`) through `SHF.L` (`0x819` / `0x899`, `imm == 2`)
/// to `IMNMX.U32` (`0x817` / `0x885`) or a range-guarding `UISETP` (`0x88c`) /
/// `ISETP` (`0x80c`).
fn find_brx_table_ampere(
    arena: &[Block],
    start_handle: usize,
    reg: i32,
    uniform: bool,
) -> (i32, Option<u32>) {
    let mut visited_blocks: HashSet<usize> = HashSet::new();
    let mut pending: Vec<usize> = Vec::new();
    let mut table = -1i32;
    let mut ldc_sites: Vec<(usize, usize, i32)> = Vec::new();

    visited_blocks.insert(start_handle);
    pending.push(start_handle);

    let target_ldc = if uniform {
        AMPERE_OP_ULDC
    } else {
        ampere_opcodes::LDC
    };

    while let Some(current) = pending.pop() {
        let mut written = false;

        for (idx, inst) in arena[current].op_codes.iter().enumerate().rev() {
            let op = AmpereOp::from_inst(inst);
            let opcode = op.opcode();
            let rd = ampere_rd_for(op, uniform);

            if opcode == target_ldc && rd == reg {
                let offset = if op.bits(54, 59) == 1 && op.bits(78, 80) == 0 {
                    op.signed_field(38, 54) as i32
                } else {
                    -1
                };
                if offset < 0 || (table >= 0 && table != offset) {
                    return (-1, None);
                }
                table = offset;
                ldc_sites.push((current, idx, ampere_ra_for(op, uniform)));
                written = true;
                break;
            }
            if ampere_writes_reg(op, reg, uniform) {
                return (-1, None);
            }
        }

        if !written {
            if arena[current].predecessors.is_empty() {
                return (-1, None);
            }
            for &pred in &arena[current].predecessors {
                if visited_blocks.insert(pred) {
                    pending.push(pred);
                }
            }
        }
    }

    if table < 0 || ldc_sites.is_empty() {
        return (-1, None);
    }

    let mut max_entries: Option<u32> = None;
    for (ldc_blk, ldc_idx, idx_reg) in ldc_sites {
        let Some(bound) =
            find_brx_max_entries_ampere(arena, start_handle, ldc_blk, ldc_idx, idx_reg, uniform)
        else {
            return (table, None);
        };
        max_entries = Some(max_entries.map_or(bound, |prev| prev.max(bound)));
    }

    (table, max_entries)
}

fn find_first_ampere_reg_write(
    arena: &[Block],
    start_blk: usize,
    start_op_idx: usize,
    reg: i32,
    uniform: bool,
) -> Option<(usize, usize)> {
    let mut visited: HashSet<usize> = HashSet::new();
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
    visited.insert(start_blk);
    queue.push_back((start_blk, start_op_idx));

    while let Some((blk, end_idx)) = queue.pop_front() {
        for i in (0..end_idx).rev() {
            let op = AmpereOp::from_inst(&arena[blk].op_codes[i]);
            if ampere_writes_reg(op, reg, uniform) {
                return Some((blk, i));
            }
        }
        for &pred in &arena[blk].predecessors {
            if visited.insert(pred) {
                queue.push_back((pred, arena[pred].op_codes.len()));
            }
        }
    }

    None
}

const fn extract_shf_l2_src_ampere(op: AmpereOp, uniform: bool) -> Option<i32> {
    let target_shf = if uniform {
        AMPERE_OP_USHF_IMM
    } else {
        AMPERE_OP_SHF_IMM
    };
    if op.opcode() != target_shf || op.bit(76) || op.imm32() != 2 {
        return None;
    }
    if !op.bit(80) {
        return Some(ampere_ra_for(op, uniform));
    }
    if ampere_ra_for(op, uniform) == ampere_zero_reg(uniform) {
        return Some(ampere_rc_for(op, uniform));
    }
    None
}

const fn extract_imnmx_max_entries_ampere(op: AmpereOp, uniform: bool) -> Option<u32> {
    let target_imnmx = if uniform {
        AMPERE_OP_UIMNMX_IMM
    } else {
        AMPERE_OP_IMNMX_IMM
    };
    if op.opcode() != target_imnmx
        || op.bit(73)
        || op.bits(87, 90) != register_consts::PREDICATE_TRUE_INDEX
        || op.bit(90)
    {
        return None;
    }
    op.imm32().checked_add(1)
}

const fn writes_predicate_ampere(op: AmpereOp, pred_idx: i32, uniform: bool) -> bool {
    let opcode = op.opcode();
    let op9 = opcode & 0x1ff;
    let writes_pair = if uniform {
        opcode == 0x89c || op9 == 0x08c
    } else {
        opcode == 0x81c
            || opcode == 0x21f
            || opcode == 0x80d
            || op9 == 0x00c
            || op9 == 0x00b
            || op9 == 0x02a
            || op9 == 0x034
    };
    if writes_pair {
        return op.bits(81, 84) == pred_idx || op.bits(84, 87) == pred_idx;
    }
    !uniform && (opcode == 0x804 || opcode == 0x204)
}

const fn extract_isetp_upper_bound(
    op: AmpereOp,
    reg: i32,
    uniform: bool,
    branch_pred: Option<(i32, bool)>,
) -> Option<u32> {
    let Some((pred_idx, must_be_true)) = branch_pred else {
        return None;
    };
    let target_isetp = if uniform {
        AMPERE_OP_UISETP_IMM
    } else {
        AMPERE_OP_ISETP_IMM
    };
    if op.opcode() != target_isetp || ampere_ra_for(op, uniform) != reg || op.bit(72) || op.bit(73)
    {
        return None;
    }
    let p_idx = op.bits(87, 90);
    let p_inv = op.bit(90);
    let bop = op.bits(74, 76);
    let passthrough = p_idx == register_consts::PREDICATE_TRUE_INDEX
        && ((!p_inv && bop == 0) || (p_inv && bop == 1));
    if !passthrough {
        return None;
    }

    let pd0 = op.bits(81, 84);
    let pd1 = op.bits(84, 87);
    let cmp_holds = if pred_idx == pd0 {
        must_be_true
    } else if pred_idx == pd1 {
        !must_be_true
    } else {
        return None;
    };

    let cmp = op.bits(76, 79);
    let effective_cmp = if cmp_holds {
        cmp
    } else {
        match cmp {
            1 => 6,
            3 => 4,
            4 => 3,
            6 => 1,
            _ => return None,
        }
    };

    match effective_cmp {
        1 if op.imm32() > 0 => Some(op.imm32()),
        3 => op.imm32().checked_add(1),
        _ => None,
    }
}

fn branch_pred_to_child(pred_blk: &Block, child_addr: u64, uniform: bool) -> Option<(i32, bool)> {
    if pred_blk.op_codes.is_empty() {
        return None;
    }
    let last = pred_blk.get_last_op();
    let op = AmpereOp::from_inst(&last);
    if op.opcode() != ampere_opcodes::BRA {
        return None;
    }
    let target = ampere_target(&last);
    let fallthrough = pred_blk.end_address;
    if target == fallthrough {
        return None;
    }
    let on_taken = if child_addr == target {
        true
    } else if child_addr == fallthrough {
        false
    } else {
        return None;
    };

    let pt = register_consts::PREDICATE_TRUE_INDEX;
    let (pred_idx, taken_when_true) = if uniform {
        if op.bit(91) && op.pred() == pt && !op.pred_inv() && op.bits(87, 90) != pt {
            (op.bits(87, 90), !op.bit(90))
        } else {
            return None;
        }
    } else if !op.bit(91) && op.pred() == pt && !op.pred_inv() && op.bits(87, 90) != pt {
        (op.bits(87, 90), !op.bit(90))
    } else if op.pred() != pt && op.bits(87, 90) == pt && !op.bit(90) {
        (op.pred(), !op.pred_inv())
    } else {
        return None;
    };

    Some((pred_idx, on_taken == taken_when_true))
}

fn find_brx_max_entries_ampere(
    arena: &[Block],
    brx_blk: usize,
    ldc_blk: usize,
    ldc_op_idx: usize,
    idx_reg: i32,
    uniform: bool,
) -> Option<u32> {
    type CfgGuardState = (usize, usize, Option<(i32, bool)>);

    let (shf_blk, shf_idx) =
        find_first_ampere_reg_write(arena, ldc_blk, ldc_op_idx, idx_reg, uniform)?;
    let shf_op = AmpereOp::from_inst(&arena[shf_blk].op_codes[shf_idx]);
    let src_reg = extract_shf_l2_src_ampere(shf_op, uniform)?;
    if src_reg == ampere_zero_reg(uniform) {
        return Some(1);
    }

    let pt = register_consts::PREDICATE_TRUE_INDEX;
    let ldc_op = AmpereOp::from_inst(&arena[ldc_blk].op_codes[ldc_op_idx]);
    let brx_op = AmpereOp::from_inst(&arena[brx_blk].get_last_op());
    let same_blk_guard = if shf_op.pred() != pt {
        Some((shf_op.pred(), !shf_op.pred_inv()))
    } else if ldc_op.pred() != pt && ldc_blk == shf_blk {
        Some((ldc_op.pred(), !ldc_op.pred_inv()))
    } else if !uniform && brx_op.pred() != pt && brx_blk == shf_blk {
        Some((brx_op.pred(), !brx_op.pred_inv()))
    } else {
        None
    };

    let mut visited: HashSet<(usize, Option<(i32, bool)>)> = HashSet::new();
    let mut queue: VecDeque<CfgGuardState> = VecDeque::new();
    visited.insert((shf_blk, same_blk_guard));
    queue.push_back((shf_blk, shf_idx, same_blk_guard));

    let mut max_entries: Option<u32> = None;

    while let Some((blk, scan_end, mut active_pred)) = queue.pop_front() {
        let mut bounded = false;

        for i in (0..scan_end).rev() {
            let op = AmpereOp::from_inst(&arena[blk].op_codes[i]);
            if let Some(entries) = extract_isetp_upper_bound(op, src_reg, uniform, active_pred) {
                max_entries = Some(max_entries.map_or(entries, |cur| cur.max(entries)));
                bounded = true;
                break;
            }
            if active_pred
                .is_some_and(|(pred_idx, _)| writes_predicate_ampere(op, pred_idx, uniform))
            {
                active_pred = None;
            }
            if ampere_writes_reg(op, src_reg, uniform) {
                if let Some(entries) = extract_imnmx_max_entries_ampere(op, uniform) {
                    max_entries = Some(max_entries.map_or(entries, |cur| cur.max(entries)));
                    bounded = true;
                    break;
                }
                // An unbounded reaching definition can produce any index value.
                return None;
            }
        }

        if !bounded {
            if arena[blk].predecessors.is_empty() {
                // Reached shader entry along an unguarded path with no bound.
                return None;
            }
            for &pred in &arena[blk].predecessors {
                let pred_branch = branch_pred_to_child(&arena[pred], arena[blk].address, uniform);
                if visited.insert((pred, pred_branch)) {
                    let pred_scan_end = if pred_branch.is_some() {
                        arena[pred].op_codes.len().saturating_sub(1)
                    } else {
                        arena[pred].op_codes.len()
                    };
                    queue.push_back((pred, pred_scan_end, pred_branch));
                }
            }
        }
    }

    max_entries
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptors::SetBindingPair;
    use crate::enums::ShaderStage;

    struct BrxTestAccessor {
        code: Vec<u64>,
        cb1: Vec<u32>,
    }

    impl GpuAccessor for BrxTestAccessor {
        fn constant_buffer_1_read(&self, offset: i32) -> u32 {
            let idx = (offset as usize) / 4;
            self.cb1.get(idx).copied().unwrap_or(0)
        }

        fn query_constant_buffer_1_size(&self) -> i32 {
            (self.cb1.len() * 4) as i32
        }

        fn get_code(&self, address: u64, _minimum_size: i32) -> &[u64] {
            let word_idx = (address as usize) / 8;
            self.code.get(word_idx..).unwrap_or(&[])
        }

        fn create_constant_buffer_binding(&self, index: i32) -> SetBindingPair {
            SetBindingPair::new(0, index)
        }

        fn create_image_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
            SetBindingPair::new(0, 0)
        }

        fn create_storage_buffer_binding(&self, index: i32) -> SetBindingPair {
            SetBindingPair::new(0, index)
        }

        fn create_texture_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
            SetBindingPair::new(0, 0)
        }

        fn query_sampler_array_length_from_pool(&self) -> i32 {
            0
        }

        fn query_texture_array_length_from_buffer(&self, _slot: i32) -> i32 {
            0
        }

        fn query_texture_array_length_from_pool(&self) -> i32 {
            0
        }
    }

    const fn encode_branch_offset(byte_offset: i64) -> (u64, u64) {
        let words = ((byte_offset >> 2) as u64) & ((1u64 << 48) - 1);
        let lo = (words & ((1u64 << 30) - 1)) << 34;
        let hi = words >> 30;
        (lo, hi)
    }

    fn enc_exit() -> [u64; 2] {
        [u64::from(ampere_opcodes::EXIT) | (7u64 << 12), 7u64 << 23]
    }

    const fn enc_nop() -> [u64; 2] {
        [0x918u64 | (7u64 << 12), 0]
    }

    fn enc_imnmx_u32(rd: u64, ra: u64, max_index: u32) -> [u64; 2] {
        [
            u64::from(AMPERE_OP_IMNMX_IMM)
                | (7u64 << 12)
                | (rd << 16)
                | (ra << 24)
                | (u64::from(max_index) << 32),
            7u64 << 23,
        ]
    }

    fn enc_shf_l_imm(uniform: bool, rd: u64, ra: u64, imm: u32) -> [u64; 2] {
        let op = if uniform {
            AMPERE_OP_USHF_IMM
        } else {
            AMPERE_OP_SHF_IMM
        };
        [
            u64::from(op) | (7u64 << 12) | (rd << 16) | (ra << 24) | (u64::from(imm) << 32),
            0,
        ]
    }

    fn enc_ldc_c1(uniform: bool, rd: u64, ra: u64, offset: u16) -> [u64; 2] {
        let op = if uniform {
            AMPERE_OP_ULDC
        } else {
            ampere_opcodes::LDC
        };
        [
            u64::from(op)
                | (7u64 << 12)
                | (rd << 16)
                | (ra << 24)
                | (u64::from(offset) << 38)
                | (1u64 << 54),
            0,
        ]
    }

    fn enc_brx(uniform: bool, ra: u64, brx_addr: u64) -> [u64; 2] {
        // Set `branch_offset = -(brx_addr + 16)` so `next == 0` and table words are
        // absolute shader byte offsets.
        let (bo_lo, bo_hi) = encode_branch_offset(-((brx_addr + AMPERE_INST_SIZE) as i64));
        let op = if uniform {
            ampere_opcodes::BRXU
        } else {
            ampere_opcodes::BRX
        };
        [u64::from(op) | (7u64 << 12) | (ra << 24) | bo_lo, bo_hi]
    }

    #[test]
    fn brx_imnmx_shf_ldc_clamps_jump_table_to_max_index_plus_one() {
        // 0x00: IMNMX.U32 R2, R0, 1, PT      (max_entries = 2)
        // 0x10: SHF.L.U32 R2, R2, 2, RZ
        // 0x20: LDC       R2, c[1][R2 + 0x0]
        // 0x30: BRX       R2 (next = 0)
        // 0x40: EXIT      (case 0)
        // 0x50: EXIT      (case 1)
        // 0x60: EXIT      (case 2 — past IMNMX bound, must NOT be decoded!)
        let mut code = Vec::new();
        for inst in [
            enc_imnmx_u32(2, 0, 1),
            enc_shf_l_imm(false, 2, 2, 2),
            enc_ldc_c1(false, 2, 2, 0),
            enc_brx(false, 2, 0x30),
            enc_exit(),
            enc_exit(),
            enc_exit(),
        ] {
            code.extend_from_slice(&inst);
        }

        let accessor = BrxTestAccessor {
            code,
            // Three valid offsets in CB1, but IMNMX clamps to 2 entries (0x40, 0x50).
            cb1: vec![0x40, 0x50, 0x60],
        };
        let mut defs = ShaderDefinitions::compute(ShaderStage::Compute, 1, 1, 1);
        let prog = decode_ampere(&mut defs, &accessor, 0);
        let blocks = prog.main_function().blocks.as_ref().expect("blocks");
        let addrs: Vec<u64> = blocks.iter().map(|b| b.address).collect();

        assert_eq!(addrs, vec![0x00, 0x40, 0x50]);
    }

    #[test]
    fn brxu_uisetp_guard_clamps_jump_table() {
        // Block 0:
        //   0x00: UISETP.GT.U32.AND UP0, UPT, UR0, 1, UPT  (UR0 > 1 -> default at 0x80)
        //   0x10: BRA.U UP0, 0x80
        // Block 1 (fallthrough when UR0 <= 1 -> max_entries = 2):
        //   0x20: USHF.L.U32 UR2, UR0, 2, URZ
        //   0x30: ULDC       UR2, c[1][UR2 + 0x0]
        //   0x40: BRXU       UR2 (next = 0)
        // Cases:
        //   0x50: EXIT (case 0)
        //   0x60: EXIT (case 1)
        //   0x70: EXIT (out-of-bounds entry 2 — must NOT be decoded!)
        //   0x80: EXIT (default branch target)
        let uisetp_gt = [
            u64::from(AMPERE_OP_UISETP_IMM) | (7u64 << 12) | (1u64 << 32),
            (4u64 << 12) | (7u64 << 20) | (7u64 << 23),
        ];
        let (bra_lo, bra_hi) = encode_branch_offset(0x80 - 0x20);
        let bra_u = [
            u64::from(ampere_opcodes::BRA) | (7u64 << 12) | bra_lo,
            bra_hi | (1u64 << 27),
        ];

        let mut code = Vec::new();
        for inst in [
            uisetp_gt,
            bra_u,
            enc_shf_l_imm(true, 2, 0, 2),
            enc_ldc_c1(true, 2, 2, 0),
            enc_brx(true, 2, 0x40),
            enc_exit(),
            enc_exit(),
            enc_exit(),
            enc_exit(),
        ] {
            code.extend_from_slice(&inst);
        }

        let accessor = BrxTestAccessor {
            code,
            cb1: vec![0x50, 0x60, 0x70],
        };
        let mut defs = ShaderDefinitions::compute(ShaderStage::Compute, 1, 1, 1);
        let prog = decode_ampere(&mut defs, &accessor, 0);
        let blocks = prog.main_function().blocks.as_ref().expect("blocks");
        let addrs: Vec<u64> = blocks.iter().map(|b| b.address).collect();

        assert_eq!(addrs, vec![0x00, 0x20, 0x50, 0x60, 0x80]);
        assert!(!addrs.contains(&0x70));
    }

    #[test]
    fn unbounded_brx_stops_on_zero_padding_and_invalid_opcodes() {
        // Unbounded `LDC -> BRX` (no `IMNMX`/`UISETP` bound):
        //   0x00: LDC R2, c[1][R0 + 0x0]
        //   0x10: BRX R2 (next = 0)
        //   0x20: EXIT (case 0)
        //   0x30: EXIT (after zero padding — must NOT be reached!)
        //   0x40: invalid opcode `0x68c`
        //   0x50: NOP + EXIT (after invalid target — must NOT be reached!)
        let mut code = Vec::new();
        for inst in [
            enc_ldc_c1(false, 2, 0, 0),
            enc_brx(false, 2, 0x10),
            enc_exit(),
            enc_exit(),
            [0x68c, 0],
            enc_nop(),
            enc_exit(),
        ] {
            code.extend_from_slice(&inst);
        }

        // 1. Zero padding after valid entry `0x20` terminates scan before `0x30`.
        let accessor_zero = BrxTestAccessor {
            code: code.clone(),
            cb1: vec![0x20, 0, 0x30],
        };
        let mut defs = ShaderDefinitions::compute(ShaderStage::Compute, 1, 1, 1);
        let prog_zero = decode_ampere(&mut defs, &accessor_zero, 0);
        let addrs_zero: Vec<u64> = prog_zero
            .main_function()
            .blocks
            .as_ref()
            .expect("blocks")
            .iter()
            .map(|b| b.address)
            .collect();
        assert_eq!(addrs_zero, vec![0x00, 0x20]);

        // 2. Non-decodable opcode (`0x68c`) at `0x40` terminates scan before `0x50`.
        let accessor_bad = BrxTestAccessor {
            code,
            cb1: vec![0x20, 0x40, 0x50],
        };
        let mut defs2 = ShaderDefinitions::compute(ShaderStage::Compute, 1, 1, 1);
        let prog_bad = decode_ampere(&mut defs2, &accessor_bad, 0);
        let addrs_bad: Vec<u64> = prog_bad
            .main_function()
            .blocks
            .as_ref()
            .expect("blocks")
            .iter()
            .map(|b| b.address)
            .collect();
        assert_eq!(addrs_bad, vec![0x00, 0x20]);
    }

    #[test]
    fn multi_predecessor_brx_uses_max_bound_and_rejects_unbounded_path() {
        // Diamond CFG:
        //   0x00: @P0 BRA 0x30         (two predecessor branches to merge 0x40)
        //   0x10: IMNMX R0, R1, 3      (path A clamps R0 <= 3 -> 4 entries)
        //   0x20: BRA 0x40
        //   0x30: IMNMX R0, R1, 5      (path B clamps R0 <= 5 -> 6 entries)
        //   0x40: SHF.L R2, R0, 2
        //   0x50: LDC R2, c[1][R2 + 0x0]
        //   0x60: BRX R2 (next = 0)
        //   0x70..0xc0: 6 valid EXIT cases + 0xd0 trailing case (outside bound 6)
        let (bra_p0_lo, bra_p0_hi) = encode_branch_offset(0x30 - 0x10);
        let bra_p0 = [u64::from(ampere_opcodes::BRA) | bra_p0_lo, bra_p0_hi];
        let (bra_merge_lo, bra_merge_hi) = encode_branch_offset(0x40 - 0x30);
        let bra_merge = [
            u64::from(ampere_opcodes::BRA) | (7u64 << 12) | bra_merge_lo,
            bra_merge_hi,
        ];

        let mut code = Vec::new();
        for inst in [
            bra_p0,
            enc_imnmx_u32(0, 1, 3),
            bra_merge,
            enc_imnmx_u32(0, 1, 5),
            enc_shf_l_imm(false, 2, 0, 2),
            enc_ldc_c1(false, 2, 2, 0),
            enc_brx(false, 2, 0x60),
            enc_exit(), // 0x70 (case 0)
            enc_exit(), // 0x80 (case 1)
            enc_exit(), // 0x90 (case 2)
            enc_exit(), // 0xa0 (case 3)
            enc_exit(), // 0xb0 (case 4)
            enc_exit(), // 0xc0 (case 5)
            enc_exit(), // 0xd0 (case 6 - out of bound!)
        ] {
            code.extend_from_slice(&inst);
        }

        let cb1 = vec![0x70, 0x80, 0x90, 0xa0, 0xb0, 0xc0, 0xd0];
        let accessor = BrxTestAccessor {
            code: code.clone(),
            cb1: cb1.clone(),
        };
        let mut defs = ShaderDefinitions::compute(ShaderStage::Compute, 1, 1, 1);
        let prog = decode_ampere(&mut defs, &accessor, 0);
        let addrs: Vec<u64> = prog
            .main_function()
            .blocks
            .as_ref()
            .expect("blocks")
            .iter()
            .map(|b| b.address)
            .collect();
        // Must take the max across both predecessors (6 entries: 0x70..=0xc0),
        // NOT stop at path A's 4 entries, and exclude 0xd0.
        assert!(addrs.contains(&0xb0), "missing case 4 from second path");
        assert!(addrs.contains(&0xc0), "missing case 5 from second path");
        assert!(!addrs.contains(&0xd0), "decoded past combined max bound");

        // Now replace path B's IMNMX with NOP so path B reaches entry unbounded:
        // must fall back to unbounded scan (including 0xd0 until table ends).
        let mut code_unbounded = code;
        let nop = enc_nop();
        code_unbounded[6] = nop[0];
        code_unbounded[7] = nop[1];
        let accessor2 = BrxTestAccessor {
            code: code_unbounded,
            cb1,
        };
        let mut defs2 = ShaderDefinitions::compute(ShaderStage::Compute, 1, 1, 1);
        let prog2 = decode_ampere(&mut defs2, &accessor2, 0);
        let has_0xd0 = prog2
            .main_function()
            .blocks
            .as_ref()
            .expect("blocks")
            .iter()
            .any(|b| b.address == 0xd0);
        assert!(
            has_0xd0,
            "unbounded predecessor path must disable single-path clamp"
        );
    }
}
