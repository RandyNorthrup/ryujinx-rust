// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shader binary decoder.
//!
//! Decodes a Maxwell/Turing shader binary into a [`DecodedProgram`] of basic
//! blocks with control-flow edges, while collecting attribute usage and
//! feature-flag information needed by downstream translation passes.

use std::collections::{HashMap, HashSet, VecDeque};

use super::block::{Block, SyncTarget, is_unconditional_branch};
use super::decoded_program::{DecodedFunction, DecodedProgram};
use super::inst_decoders::{InstAld, InstAst, InstImnmxI, InstIpa, InstLdc, InstShlI};
use super::inst_name::InstName;
use super::inst_props::InstProps;
use super::inst_table;
use crate::enums::ShaderStage;
use crate::gpu_accessor::GpuAccessor;
use crate::translation::attribute_consts;
use crate::translation::attribute_usage::AttributeUsage;
use crate::translation::feature_flags::FeatureFlags;
use crate::translation::shader_definitions::ShaderDefinitions;

/// Maximum number of basic blocks per decoded function (runaway guard).
pub(super) const MAX_DECODED_BLOCKS: usize = 16_384;
/// Maximum number of decoded instructions per basic block (runaway guard).
pub(super) const MAX_BLOCK_OPS: usize = 65_536;

/// Internal decoder context that accumulates side-band information.
pub(super) struct Context<'a> {
    pub(super) attribute_usage: AttributeUsage,
    pub(super) used_features: FeatureFlags,
    pub(super) clip_distances_written: u8,
    pub(super) cb1_data_size: i32,
    gpu_accessor: &'a dyn GpuAccessor,
}

impl<'a> Context<'a> {
    pub(super) fn new(gpu_accessor: &'a dyn GpuAccessor) -> Self {
        Self {
            attribute_usage: AttributeUsage::new(),
            used_features: FeatureFlags::NONE,
            clip_distances_written: 0,
            cb1_data_size: 0,
            gpu_accessor,
        }
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    pub(super) fn constant_buffer_1_read(&mut self, offset: i32) -> u32 {
        if self.cb1_data_size < offset + 4 {
            self.cb1_data_size = offset + 4;
        }
        self.gpu_accessor.constant_buffer_1_read(offset)
    }

    pub(super) const fn set_used_feature(&mut self, flags: FeatureFlags) {
        self.used_features = self.used_features.union(flags);
    }

    pub(super) const fn set_clip_distance_written(&mut self, index: i32) {
        self.clip_distances_written |= 1u8 << index;
    }
}

/// Decodes a shader binary into a [`DecodedProgram`].
///
/// Blocks live in a stable arena addressed by handle, mirroring the C#
/// decoder where blocks are objects referenced from the work queue, the
/// visited map and each other's edge lists. `order` is the C# `blocks` list:
/// only *placed* (already decoded or split-off) blocks, kept sorted by
/// address. Handles are remapped to final sorted indices when the function's
/// block array is materialized, since downstream consumers index into it.
///
/// # Panics
///
/// Panics if a duplicate block address is found during decoding.
#[allow(clippy::too_many_lines)]
pub fn decode(
    definitions: &mut ShaderDefinitions,
    gpu_accessor: &dyn GpuAccessor,
    start_address: u64,
) -> DecodedProgram {
    let mut context = Context::new(gpu_accessor);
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

        let mut has_new_target;

        loop {
            while let Some(curr) = work_queue.pop_front() {
                if order.len() >= MAX_DECODED_BLOCKS {
                    gpu_accessor.log("Shader decoder hit block limit; truncating decode.");
                    work_queue.clear();
                    break;
                }
                let curr_addr = arena[curr].address;

                // Check if the current block is inside another block.
                let (found, n_pos) = binary_search(&arena, &order, curr_addr);
                if found {
                    let n_handle = order[n_pos];

                    assert!(
                        arena[n_handle].address != curr_addr,
                        "Found duplicate block address on the list.",
                    );

                    split_block(&mut arena, n_handle, curr);
                    order.insert(n_pos + 1, curr);
                    continue;
                }

                // If we have a block after the current one, set the limit
                // address (C# checks `nBlkIndex != blocks.Count`, which for a
                // failed search is only false when the list is empty).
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

                fill_block(
                    definitions,
                    gpu_accessor,
                    &mut context,
                    &mut arena[curr],
                    limit_address,
                    start_address,
                );

                if !arena[curr].op_codes.is_empty() {
                    // We should have blocks for all possible branch targets,
                    // including those from PBK/PCNT/SSY instructions.
                    let push_targets: Vec<u64> = arena[curr]
                        .push_op_codes
                        .iter()
                        .map(|p| p.op.get_absolute_address())
                        .collect();
                    for target in push_targets {
                        get_block(&mut arena, &mut work_queue, &mut visited, target);
                    }

                    let last_op = arena[curr].get_last_op();

                    if last_op.name == InstName::Cal {
                        let target = last_op.get_absolute_address();
                        enqueue_function(&mut functions_visited, &mut functions_queue, target);
                        if let Some(func) = functions_visited.get_mut(&target) {
                            func.add_caller(current_addr);
                        }
                    } else if last_op.name == InstName::Bra {
                        let target_addr = last_op.get_absolute_address();
                        let succ =
                            get_block(&mut arena, &mut work_queue, &mut visited, target_addr);
                        arena[curr].successors.push(succ);
                        arena[succ].predecessors.push(curr);
                    }

                    if !is_unconditional_branch(&last_op) {
                        let end_addr = arena[curr].end_address;
                        let succ = get_block(&mut arena, &mut work_queue, &mut visited, end_addr);
                        arena[curr].successors.insert(0, succ);
                        arena[succ].predecessors.push(curr);
                    }
                }

                // Insert the new block on the placed list (sorted by address).
                if order.is_empty() {
                    order.push(curr);
                } else {
                    let n_handle = order[n_pos];
                    let at = n_pos + usize::from(arena[n_handle].address < curr_addr);
                    order.insert(at, curr);
                }
            }

            // Propagate SSY/PBK addresses into their uses (SYNC/BRK).
            for &handle in &order {
                let push_count = arena[handle].push_op_codes.len();
                for push_op_index in 0..push_count {
                    propagate_push_op(&mut arena, &visited, handle, push_op_index);
                }
            }

            // Try to find targets for BRX (indirect branch) instructions.
            has_new_target = find_brx_targets(
                &mut context,
                &mut arena,
                &order,
                &mut work_queue,
                &mut visited,
            );

            if !has_new_target {
                break;
            }
        }

        // Materialize the placed blocks in sorted order, remapping every
        // handle reference to its final index.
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
            for info in &mut blk.push_op_codes {
                info.consumers = info
                    .consumers
                    .drain()
                    .map(|(k, v)| (final_index[k], v))
                    .collect();
            }
            for st in blk.sync_targets.values_mut() {
                st.push_block = final_index[st.push_block];
            }
            final_blocks.push(blk);
        }

        if let Some(func) = functions_visited.get_mut(&current_addr) {
            func.set_blocks(final_blocks);
        }
    }

    assert!(
        functions_visited.contains_key(&0),
        "main function at address 0 must exist"
    );

    // The main function stays in the map alongside the subroutines (mirroring
    // the C# decoder's dictionary): `emit_shader`'s id assignment enumerates
    // the map, and the main function must receive id 0 there.
    DecodedProgram::new(
        0,
        functions_visited,
        context.attribute_usage,
        context.used_features,
        context.clip_distances_written,
        context.cb1_data_size,
    )
}

// ---------------------------------------------------------------------------
// Block arena, sorting and searching
// ---------------------------------------------------------------------------

/// Returns the handle for the block at `blk_address`, creating and enqueuing
/// a new one when it does not exist yet (the C# `GetBlock` local function).
pub(super) fn get_block(
    arena: &mut Vec<Block>,
    work_queue: &mut VecDeque<usize>,
    visited: &mut HashMap<u64, usize>,
    blk_address: u64,
) -> usize {
    if let Some(&handle) = visited.get(&blk_address) {
        return handle;
    }
    let handle = arena.len();
    arena.push(Block::new(blk_address));
    work_queue.push_back(handle);
    visited.insert(blk_address, handle);
    handle
}

/// Binary-search the placed list for a block containing `address`.
///
/// Returns `(found, index)` where `index` is the position of the last block
/// examined (`0` for an empty list) -- the caller uses it as the insertion
/// anchor exactly like the `out` parameter of the C# `BinarySearch`.
pub(super) const fn binary_search(arena: &[Block], order: &[usize], address: u64) -> (bool, usize) {
    let mut index = 0usize;
    let mut left = 0usize;
    let mut right = order.len(); // exclusive

    while left < right {
        let middle = left + (right - left - 1) / 2;
        let block = &arena[order[middle]];

        index = middle;

        if address >= block.address && address < block.end_address {
            return (true, index);
        }

        if address < block.address {
            right = middle;
        } else {
            left = middle + 1;
        }
    }

    (false, index)
}

/// Splits `left` at `right`'s address, moving the tail into `right`, and
/// re-points bookkeeping that the C# `Block.Split` fixes through object
/// references: consumer entries keyed by the left block move to the right
/// block, and sync targets referencing push ops that moved into the right
/// block are updated to their new location.
pub(super) fn split_block(arena: &mut [Block], left: usize, right: usize) {
    let (lo, hi) = if left < right {
        let (a, b) = arena.split_at_mut(right);
        (&mut a[left], &mut b[0])
    } else {
        let (a, b) = arena.split_at_mut(left);
        (&mut b[0], &mut a[right])
    };
    lo.split(hi, left, right);

    // Update push consumers that pointed to the left block (its sync targets
    // all moved into the right block).
    let moved_targets: Vec<(usize, usize)> = arena[right]
        .sync_targets
        .values()
        .map(|st| (st.push_block, st.push_op_index))
        .collect();
    for (owner, push_op_index) in moved_targets {
        if let Some(local) = arena[owner].push_op_codes[push_op_index]
            .consumers
            .remove(&left)
        {
            arena[owner].push_op_codes[push_op_index]
                .consumers
                .insert(right, local);
        }
    }

    // Sync targets referencing push ops that moved into the right block now
    // find them there (C# gets this for free via the PushOpInfo reference).
    let moved_push_ops: Vec<(usize, u64, Vec<usize>)> = arena[right]
        .push_op_codes
        .iter()
        .enumerate()
        .map(|(i, info)| (i, info.op.address, info.consumers.keys().copied().collect()))
        .collect();
    for (new_index, push_addr, consumers) in moved_push_ops {
        for consumer in consumers {
            if let Some(st) = arena[consumer].sync_targets.get_mut(&push_addr) {
                st.push_block = right;
                st.push_op_index = new_index;
            }
        }
    }
}

/// Rewrites a list of block handles into final sorted indices.
pub(super) fn remap_handles(handles: &mut [usize], final_index: &[usize]) {
    for handle in handles {
        let mapped = final_index[*handle];
        if mapped != usize::MAX {
            *handle = mapped;
        }
    }
}

/// Filters out edges pointing to blocks that were never placed (e.g. if a
/// runaway guard truncated decoding).
pub(super) fn retain_placed_handles(handles: &mut Vec<usize>, final_index: &[usize]) {
    handles.retain(|&h| final_index.get(h).copied().unwrap_or(usize::MAX) != usize::MAX);
}

// ---------------------------------------------------------------------------
// Block filling (instruction decoding)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
fn fill_block(
    definitions: &mut ShaderDefinitions,
    gpu_accessor: &dyn GpuAccessor,
    context: &mut Context<'_>,
    block: &mut Block,
    limit_address: u64,
    start_address: u64,
) {
    let mut address = block.address;
    let mut consecutive_zeros = 0u32;

    loop {
        if address + 7 >= limit_address || block.op_codes.len() >= MAX_BLOCK_OPS {
            break;
        }

        // Skip scheduling instructions (every 32 bytes).
        if address.trailing_zeros() >= 5 {
            address += 8;
            continue;
        }

        let buffer = gpu_accessor.get_code(start_address + address, 8);
        let Some(&op_code) = buffer.first() else {
            break;
        };

        if op_code == 0 {
            consecutive_zeros += 1;
            if consecutive_zeros >= 8 {
                break;
            }
        } else {
            consecutive_zeros = 0;
        }

        let op = inst_table::get_op(address, op_code);

        if op.props.contains(InstProps::TEX_B) {
            context.set_used_feature(FeatureFlags::BINDLESS);
        }

        match op.name {
            InstName::Ald | InstName::Ast | InstName::Ipa => {
                set_user_attribute_uses(definitions, context, op.name, op_code);
            }
            InstName::Pbk | InstName::Pcnt | InstName::Ssy => {
                block.add_push_op(op);
            }
            InstName::Shfl => {
                context.set_used_feature(FeatureFlags::SHUFFLE);
            }
            InstName::Ldl | InstName::Stl => {
                context.set_used_feature(FeatureFlags::LOCAL_MEMORY);
            }
            InstName::Atoms | InstName::AtomsCas | InstName::Lds | InstName::Sts => {
                context.set_used_feature(FeatureFlags::SHARED_MEMORY);
            }
            InstName::Atom
            | InstName::AtomCas
            | InstName::Red
            | InstName::Stg
            | InstName::Suatom
            | InstName::SuatomB
            | InstName::SuatomB2
            | InstName::SuatomCas
            | InstName::SuatomCasB
            | InstName::Sured
            | InstName::SuredB
            | InstName::Sust
            | InstName::SustB
            | InstName::SustD
            | InstName::SustDB => {
                context.set_used_feature(FeatureFlags::STORE);
            }
            _ => {}
        }

        block.op_codes.push(op);
        address += 8;

        if op.props.contains(InstProps::BRA) {
            break;
        }
    }

    block.end_address = address;
}

// ---------------------------------------------------------------------------
// Attribute usage analysis
// ---------------------------------------------------------------------------

#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
fn set_user_attribute_uses(
    definitions: &mut ShaderDefinitions,
    context: &mut Context<'_>,
    name: InstName,
    op_code: u64,
) {
    let offset: i32;
    let mut count: i32 = 1;
    let mut is_store = false;
    let indexed: bool;
    let mut per_patch = false;

    if name == InstName::Ast {
        let op_ast = InstAst::new(op_code);
        count = op_ast.al_size() as i32 + 1;
        offset = op_ast.imm11() as i32;
        indexed = op_ast.phys();
        per_patch = op_ast.p();
        is_store = true;
    } else if name == InstName::Ald {
        let op_ald = InstAld::new(op_code);
        count = op_ald.al_size() as i32 + 1;
        offset = op_ald.imm11() as i32;
        indexed = op_ald.phys();
        per_patch = op_ald.p();
        is_store = op_ald.o();
    } else {
        // InstName::Ipa
        let op_ipa = InstIpa::new(op_code);
        offset = op_ipa.imm10() as i32;
        indexed = op_ipa.idx();
    }

    set_user_attribute_uses_raw(
        definitions,
        context,
        offset,
        count,
        is_store,
        indexed,
        per_patch,
    );
}

#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::fn_params_excessive_bools
)]
pub(super) fn set_user_attribute_uses_raw(
    definitions: &mut ShaderDefinitions,
    context: &mut Context<'_>,
    offset: i32,
    count: i32,
    is_store: bool,
    indexed: bool,
    per_patch: bool,
) {
    if indexed {
        if is_store {
            context.attribute_usage.set_all_output_user_attributes();
            definitions.enable_output_indexing();
        } else {
            context.attribute_usage.set_all_input_user_attributes();
            definitions.enable_input_indexing();
        }
    } else {
        for elem_index in 0..count {
            let attr = offset + elem_index * 4;
            let attr_u = attr as u32;

            if per_patch {
                if (attribute_consts::USER_ATTRIBUTE_PER_PATCH_BASE
                    ..attribute_consts::USER_ATTRIBUTE_PER_PATCH_END)
                    .contains(&attr_u)
                {
                    let user_attr = attr - attribute_consts::USER_ATTRIBUTE_PER_PATCH_BASE as i32;
                    let index = user_attr / 16;

                    if is_store {
                        context
                            .attribute_usage
                            .set_output_user_attribute_per_patch(index);
                    } else {
                        context
                            .attribute_usage
                            .set_input_user_attribute_per_patch(index);
                    }
                }
            } else if (attribute_consts::USER_ATTRIBUTE_BASE..attribute_consts::USER_ATTRIBUTE_END)
                .contains(&attr_u)
            {
                let user_attr = attr - attribute_consts::USER_ATTRIBUTE_BASE as i32;
                let index = (user_attr / 16) as u32;

                if is_store {
                    context.attribute_usage.set_output_user_attribute(index);
                } else {
                    context
                        .attribute_usage
                        .set_input_user_attribute(index, ((user_attr >> 2) & 3) as u32);
                }
            }

            if !is_store
                && (attr_u == attribute_consts::FOG_COORD
                    || (attribute_consts::FRONT_COLOR_DIFFUSE_R..attribute_consts::CLIP_DISTANCE_0)
                        .contains(&attr_u)
                    || (attribute_consts::TEX_COORD_BASE..attribute_consts::TEX_COORD_END)
                        .contains(&attr_u))
            {
                context.set_used_feature(FeatureFlags::FIXED_FUNC_ATTR);
            } else if is_store {
                match attr_u {
                    attribute_consts::LAYER => {
                        if !matches!(
                            definitions.stage,
                            ShaderStage::Compute | ShaderStage::Fragment
                        ) {
                            context.set_used_feature(FeatureFlags::RT_LAYER);
                        }
                    }
                    attribute_consts::VIEWPORT_INDEX => {
                        if definitions.stage != ShaderStage::Fragment {
                            context.set_used_feature(FeatureFlags::VIEWPORT_INDEX);
                        }
                    }
                    attribute_consts::POINT_SIZE if definitions.stage.is_vtg() => {
                        context.set_used_feature(FeatureFlags::POINT_SIZE);
                    }
                    attribute_consts::CLIP_DISTANCE_0
                    | attribute_consts::CLIP_DISTANCE_1
                    | attribute_consts::CLIP_DISTANCE_2
                    | attribute_consts::CLIP_DISTANCE_3
                    | attribute_consts::CLIP_DISTANCE_4
                    | attribute_consts::CLIP_DISTANCE_5
                    | attribute_consts::CLIP_DISTANCE_6
                    | attribute_consts::CLIP_DISTANCE_7 => {
                        if definitions.stage.is_vtg() {
                            context.set_clip_distance_written(
                                (attr - attribute_consts::CLIP_DISTANCE_0 as i32) / 4,
                            );
                        }
                    }
                    attribute_consts::VIEWPORT_MASK
                        if definitions.stage != ShaderStage::Fragment =>
                    {
                        context.set_used_feature(FeatureFlags::VIEWPORT_MASK);
                    }
                    _ => {}
                }
            } else {
                match attr_u {
                    attribute_consts::POSITION_X | attribute_consts::POSITION_Y => {
                        if definitions.stage == ShaderStage::Fragment {
                            context.set_used_feature(FeatureFlags::FRAG_COORD_XY);
                        }
                    }
                    attribute_consts::INSTANCE_ID if definitions.stage == ShaderStage::Vertex => {
                        context.set_used_feature(FeatureFlags::INSTANCE_ID);
                    }
                    _ => {}
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// BRX indirect branch target resolution
// ---------------------------------------------------------------------------

fn find_brx_targets(
    context: &mut Context<'_>,
    arena: &mut Vec<Block>,
    order: &[usize],
    work_queue: &mut VecDeque<usize>,
    visited: &mut HashMap<u64, usize>,
) -> bool {
    let mut has_new_target = false;

    // Like the C# `foreach (Block block in blocks)`, only placed blocks are
    // examined; newly discovered targets go to the work queue.
    for &handle in order {
        let last_op = arena[handle].get_last_op();
        let has_next = arena[handle].has_next();
        let expected_succs = usize::from(has_next);

        if last_op.name == InstName::Brx && arena[handle].successors.len() == expected_succs {
            let op_brx = super::inst_decoders::InstBrx::new(last_op.raw_op_code);
            let base_offset = last_op.get_absolute_address();

            let (cb_base_offset, cb_offsets_count) =
                find_brx_target_range(arena, handle, op_brx.src_a());

            if cb_offsets_count != 0 {
                has_new_target = true;
            }

            let mut brx_visited: HashSet<u64> = HashSet::new();

            for i in 0..cb_offsets_count {
                let target_offset = context.constant_buffer_1_read(cb_base_offset + i * 4);
                let target_address = base_offset.wrapping_add(u64::from(target_offset));

                if brx_visited.insert(target_address) {
                    let target = get_block(arena, work_queue, visited, target_address);
                    arena[target].predecessors.push(handle);
                    arena[handle].successors.push(target);
                }
            }
        }
    }

    has_new_target
}

/// Matches the pattern:
///   `IMNMX.U32` Rx, Rx, `UpperBound`, PT
///   `SHL` Rx, Rx, 0x2
///   `LDC` Rx, c\[0x1\]\[Rx+`BaseOffset`\]
///
/// Returns (`base_offset`, `upper_bound` + 1) on success, (0, 0) on failure.
#[allow(clippy::cast_possible_wrap)]
fn find_brx_target_range(blocks: &[Block], blk_idx: usize, brx_reg: u32) -> (i32, i32) {
    let mut reg_visited: HashSet<usize> = HashSet::new();
    let op_count = blocks[blk_idx].op_codes.len();

    let ldc_loc = find_first_reg_write(blocks, &mut reg_visited, blk_idx, op_count - 1, brx_reg);
    let Some((ldc_blk, ldc_i)) = ldc_loc else {
        return (0, 0);
    };
    if blocks[ldc_blk].op_codes[ldc_i].name != InstName::Ldc {
        return (0, 0);
    }

    let op_ldc = InstLdc::new(blocks[ldc_blk].op_codes[ldc_i].raw_op_code);
    if op_ldc.cbuf_slot() != 1 || op_ldc.address_mode() as u8 != 0 {
        return (0, 0);
    }

    let shl_loc = find_first_reg_write(blocks, &mut reg_visited, ldc_blk, ldc_i, op_ldc.src_a());
    let Some((shl_blk, shl_i)) = shl_loc else {
        return (0, 0);
    };
    if !is_imm_inst(&blocks[shl_blk].op_codes[shl_i], InstName::Shl) {
        return (0, 0);
    }

    let op_shl = InstShlI::new(blocks[shl_blk].op_codes[shl_i].raw_op_code);
    if op_shl.imm20() != 2 {
        return (0, 0);
    }

    let imnmx_loc = find_first_reg_write(blocks, &mut reg_visited, shl_blk, shl_i, op_shl.src_a());
    let Some((imnmx_blk, imnmx_i)) = imnmx_loc else {
        return (0, 0);
    };
    if !is_imm_inst(&blocks[imnmx_blk].op_codes[imnmx_i], InstName::Imnmx) {
        return (0, 0);
    }

    let op_imnmx = InstImnmxI::new(blocks[imnmx_blk].op_codes[imnmx_i].raw_op_code);
    if op_imnmx.signed() || op_imnmx.src_pred() != PREDICATE_TRUE_INDEX || op_imnmx.src_pred_inv() {
        return (0, 0);
    }

    (op_ldc.cbuf_offset() as i32, op_imnmx.imm20() as i32 + 1)
}

/// Predicate register index that means "always true" (PT).
const PREDICATE_TRUE_INDEX: u32 = 7;

fn is_imm_inst(op: &super::inst_op::InstOp, name: InstName) -> bool {
    op.name == name && op.props.contains(InstProps::IB)
}

/// Walk backwards from `(blk_idx, op_index)` looking for the first instruction
/// that writes to register `reg_index`. Returns `Some((block_idx, op_idx))`.
fn find_first_reg_write(
    blocks: &[Block],
    visited: &mut HashSet<usize>,
    blk_idx: usize,
    op_index: usize,
    reg_index: u32,
) -> Option<(usize, usize)> {
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
    queue.push_back((blk_idx, op_index));
    visited.insert(blk_idx);

    while let Some((b, start)) = queue.pop_front() {
        for i in (0..start).rev() {
            if writes_to_register(&blocks[b].op_codes[i], reg_index) {
                return Some((b, i));
            }
        }

        for &pred in &blocks[b].predecessors {
            if visited.insert(pred) {
                queue.push_back((pred, blocks[pred].op_codes.len()));
            }
        }
    }

    None
}

#[allow(clippy::cast_possible_truncation)]
fn writes_to_register(op: &super::inst_op::InstOp, reg_index: u32) -> bool {
    let mask = op.props & (InstProps::RD | InstProps::RD2);
    if mask.is_empty() {
        return false;
    }

    if op.props.contains(InstProps::RD2) && u32::from((op.raw_op_code >> 28) as u8) == reg_index {
        return true;
    }

    u32::from(op.raw_op_code as u8) == reg_index
}

// ---------------------------------------------------------------------------
// SSY/PBK propagation
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum MergeType {
    Brk,
    Cont,
    Sync,
}

struct PathBlockState {
    block_idx: Option<usize>,
    restore: RestoreType,
}

#[derive(Clone, Copy)]
enum RestoreType {
    None,
    PopPushOp(usize),
    PushBranchOp(u64, MergeType),
}

impl PathBlockState {
    const fn visit(block_idx: usize) -> Self {
        Self {
            block_idx: Some(block_idx),
            restore: RestoreType::None,
        }
    }

    const fn pop_push_op(old_stack_size: usize) -> Self {
        Self {
            block_idx: None,
            restore: RestoreType::PopPushOp(old_stack_size),
        }
    }

    const fn push_branch_op(sync_address: u64, merge_type: MergeType) -> Self {
        Self {
            block_idx: None,
            restore: RestoreType::PushBranchOp(sync_address, merge_type),
        }
    }

    const fn returning_from_visit(&self) -> bool {
        !matches!(self.restore, RestoreType::None)
    }

    fn restore_stack_state(&self, branch_stack: &mut Vec<(u64, MergeType)>) {
        match self.restore {
            RestoreType::PushBranchOp(addr, mt) => {
                branch_stack.push((addr, mt));
            }
            RestoreType::PopPushOp(old_size) => {
                branch_stack.truncate(old_size);
            }
            RestoreType::None => {}
        }
    }
}

#[allow(clippy::too_many_lines)]
fn propagate_push_op(
    blocks: &mut [Block],
    block_map: &HashMap<u64, usize>,
    curr_blk_idx: usize,
    push_op_index: usize,
) {
    let push_op = blocks[curr_blk_idx].push_op_codes[push_op_index].op;
    let target_addr = push_op.get_absolute_address();
    let target_idx = block_map[&target_addr];

    let mut work_stack: Vec<PathBlockState> = Vec::new();
    let mut visited_set: HashSet<usize> = HashSet::new();
    let mut branch_stack: Vec<(u64, MergeType)> = Vec::new();

    let push_pbs = |work_stack: &mut Vec<PathBlockState>,
                    visited_set: &HashSet<usize>,
                    pbs: PathBlockState| {
        if pbs.block_idx.is_none() || !visited_set.contains(&pbs.block_idx.unwrap()) {
            work_stack.push(pbs);
        }
    };

    push_pbs(
        &mut work_stack,
        &visited_set,
        PathBlockState::visit(curr_blk_idx),
    );

    let mut local_push_op_index = push_op_index;

    while let Some(pbs) = work_stack.pop() {
        if pbs.returning_from_visit() {
            pbs.restore_stack_state(&mut branch_stack);
            continue;
        }

        let current = pbs.block_idx.unwrap();

        if !visited_set.insert(current) {
            continue;
        }

        let push_ops_count = blocks[current].push_op_codes.len();
        if push_ops_count != 0 {
            push_pbs(
                &mut work_stack,
                &visited_set,
                PathBlockState::pop_push_op(branch_stack.len()),
            );

            for push_op in &blocks[current].push_op_codes[local_push_op_index..] {
                let current_push_op = push_op.op;
                let push_merge_type = get_merge_type_from_push(current_push_op.name);
                branch_stack.push((current_push_op.get_absolute_address(), push_merge_type));
            }
        }

        local_push_op_index = 0;

        let has_next = blocks[current].has_next();
        if has_next {
            let next_idx = blocks[current].successors[0];
            push_pbs(
                &mut work_stack,
                &visited_set,
                PathBlockState::visit(next_idx),
            );
        }

        let last_op = blocks[current].get_last_op();
        if is_pop_branch(last_op.name) {
            let pop_merge_type = get_merge_type_from_pop(last_op.name);

            let mut found = true;
            let mut target_address = 0u64;

            loop {
                if branch_stack.is_empty() {
                    found = false;
                    break;
                }

                let (addr, merge_type) = branch_stack.pop().unwrap();
                target_address = addr;

                push_pbs(
                    &mut work_stack,
                    &visited_set,
                    PathBlockState::push_branch_op(addr, merge_type),
                );

                if merge_type == pop_merge_type {
                    break;
                }
            }

            if found {
                if branch_stack.is_empty() {
                    // The entire stack was consumed -- this pop consumes our push.
                    let push_addr = push_op.address;
                    let sync_count = blocks[current].sync_targets.len();
                    if let std::collections::hash_map::Entry::Vacant(entry) =
                        blocks[current].sync_targets.entry(push_addr)
                    {
                        entry.insert(SyncTarget::new(curr_blk_idx, push_op_index, sync_count));
                        // The shared local carrying the selected target id
                        // from push site to pop site (C#: `Consumers.Add(
                        // current, Local())`).
                        blocks[curr_blk_idx].push_op_codes[push_op_index]
                            .consumers
                            .insert(current, crate::translation::emitter_context::local());
                        blocks[target_idx].predecessors.push(current);
                        blocks[current].successors.push(target_idx);
                    }
                } else if let Some(&blk_idx) = block_map.get(&target_address) {
                    push_pbs(
                        &mut work_stack,
                        &visited_set,
                        PathBlockState::visit(blk_idx),
                    );
                }
            }
        } else {
            // By adding in descending order, we process ascending (LIFO).
            let mut succs: Vec<usize> = blocks[current].successors.clone();
            succs.sort_by(|a, b| blocks[*b].address.cmp(&blocks[*a].address));
            for succ in succs {
                if !has_next || succ != blocks[current].successors[0] {
                    push_pbs(&mut work_stack, &visited_set, PathBlockState::visit(succ));
                }
            }
        }
    }
}

/// Returns `true` if the instruction pops from the convergence stack.
#[must_use]
pub const fn is_pop_branch(name: InstName) -> bool {
    matches!(name, InstName::Brk | InstName::Cont | InstName::Sync)
}

const fn get_merge_type_from_push(name: InstName) -> MergeType {
    match name {
        InstName::Pbk => MergeType::Brk,
        InstName::Pcnt => MergeType::Cont,
        _ => MergeType::Sync,
    }
}

const fn get_merge_type_from_pop(name: InstName) -> MergeType {
    match name {
        InstName::Brk => MergeType::Brk,
        InstName::Cont => MergeType::Cont,
        _ => MergeType::Sync,
    }
}
