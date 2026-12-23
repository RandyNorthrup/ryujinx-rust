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

struct BrxTableAmpere {
    base: i32,
    entry: i32,
    ended: bool,
    targets: HashSet<u64>,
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
            let b = find_brx_table_ampere(arena, handle, op.ra(), opcode == ampere_opcodes::BRXU);
            if b >= 0 {
                tables.insert(
                    last_op.address,
                    BrxTableAmpere {
                        base: b,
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

        for &b in &table_bases {
            if b > table.base {
                table_end = table_end.min(b);
                break;
            }
        }

        while table.base + table.entry * 4 + 4 <= table_end {
            const MAX_BRX_TARGET_OFFSET: u64 = 4 * 1024 * 1024;
            let entry_word = context.constant_buffer_1_read(table.base + table.entry * 4) as i32;
            let target = next.wrapping_add(i64::from(entry_word));
            table.entry += 1;

            if target == 0 {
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
            if target_words.len() < 2 || (target_words[0] == 0 && target_words[1] == 0) {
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

fn find_brx_table_ampere(arena: &[Block], start_handle: usize, reg: i32, uniform: bool) -> i32 {
    let mut visited_blocks: HashSet<usize> = HashSet::new();
    let mut pending: Vec<usize> = Vec::new();
    let mut table = -1i32;

    visited_blocks.insert(start_handle);
    pending.push(start_handle);

    let target_ldc = if uniform { 0xabb } else { ampere_opcodes::LDC };

    while let Some(current) = pending.pop() {
        let mut written = false;

        for inst in arena[current].op_codes.iter().rev() {
            let op = AmpereOp::from_inst(inst);
            let opcode = op.opcode();
            let rd = if uniform { op.bits(16, 22) } else { op.rd() };

            if opcode == target_ldc && rd == reg {
                let offset = if op.bits(54, 59) == 1 && op.bits(78, 80) == 0 {
                    op.signed_field(38, 54) as i32
                } else {
                    -1
                };
                if offset < 0 || (table >= 0 && table != offset) {
                    return -1;
                }
                table = offset;
                written = true;
                break;
            } else if rd == reg
                && ampere::writes_rd(opcode)
                && ampere::has_uniform_guard(opcode) == uniform
            {
                return -1;
            }
        }

        if !written {
            if arena[current].predecessors.is_empty() {
                return -1;
            }
            for &pred in &arena[current].predecessors {
                if visited_blocks.insert(pred) {
                    pending.push(pred);
                }
            }
        }
    }

    table
}
