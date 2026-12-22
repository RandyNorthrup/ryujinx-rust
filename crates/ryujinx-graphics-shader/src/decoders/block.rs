// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Control-flow graph basic block and related types.

use std::collections::HashMap;

use super::inst_op::InstOp;
use super::inst_props::InstProps;

/// Information about a push operation (SSY / PBK) and its consumers.
#[derive(Clone)]
pub struct PushOpInfo {
    /// The instruction that pushes the convergence target.
    pub op: InstOp,
    /// Map from consumer block to the shared IR local that carries the
    /// selected target id from the push site to the pop site (the C#
    /// `Consumers` dictionary of `Operand` locals).
    pub consumers: HashMap<usize, crate::ir::Operand>,
}

impl PushOpInfo {
    /// Creates a new push-op info entry.
    #[must_use]
    pub fn new(op: InstOp) -> Self {
        Self {
            op,
            consumers: HashMap::new(),
        }
    }
}

/// A synchronization target referencing a push operation.
///
/// Mirrors the C# `SyncTarget`, which holds a `PushOpInfo` reference plus an
/// ordinal id. Without references, the push op is identified by its owning
/// block and its index in that block's `push_op_codes` list.
#[derive(Clone, Copy)]
#[allow(clippy::struct_field_names)]
pub struct SyncTarget {
    /// Block owning the push operation (decode handle, remapped to the final
    /// block index when the function's blocks are finalized).
    pub push_block: usize,
    /// Index of the push operation in the owning block's `push_op_codes`.
    pub push_op_index: usize,
    /// Ordinal id of this target within the consuming block (the C#
    /// `PushOpId`, `SyncTargets.Count` at insertion time).
    pub push_op_id: usize,
}

impl SyncTarget {
    /// Creates a new sync target.
    #[must_use]
    pub const fn new(push_block: usize, push_op_index: usize, push_op_id: usize) -> Self {
        Self {
            push_block,
            push_op_index,
            push_op_id,
        }
    }
}

/// A basic block in the shader control-flow graph.
#[derive(Clone)]
pub struct Block {
    /// Start address of the block.
    pub address: u64,
    /// End address of the block (exclusive).
    pub end_address: u64,
    /// Indices of predecessor blocks.
    pub predecessors: Vec<usize>,
    /// Indices of successor blocks.
    pub successors: Vec<usize>,
    /// Decoded instructions in this block.
    pub op_codes: Vec<InstOp>,
    /// Push operations (SSY / PBK) in this block.
    pub push_op_codes: Vec<PushOpInfo>,
    /// Sync targets keyed by address.
    pub sync_targets: HashMap<u64, SyncTarget>,
}

impl Block {
    /// Creates a new empty block starting at the given address.
    #[must_use]
    pub fn new(address: u64) -> Self {
        Self {
            address,
            end_address: address,
            predecessors: Vec::new(),
            successors: Vec::new(),
            op_codes: Vec::new(),
            push_op_codes: Vec::new(),
            sync_targets: HashMap::new(),
        }
    }

    /// Splits this block at `right_address`, moving trailing ops into
    /// `right_block`. The caller must supply a block allocated at that
    /// address.
    ///
    /// # Panics
    ///
    /// Panics if `right_block.address` does not fall within this block's ops.
    pub fn split(&mut self, right_block: &mut Self, self_idx: usize, right_idx: usize) {
        let split_index = self.binary_search(right_block.address);
        let split_index = if self.op_codes[split_index].address < right_block.address {
            split_index + 1
        } else {
            split_index
        };

        let split_count = self.op_codes.len() - split_index;
        assert!(split_count > 0, "Can't split at right block address.");

        right_block.end_address = self.end_address;
        right_block.successors.extend_from_slice(&self.successors);
        right_block.predecessors.push(self_idx);

        self.end_address = right_block.address;
        self.successors.clear();
        self.successors.push(right_idx);

        // Move ops.
        right_block
            .op_codes
            .extend(self.op_codes.drain(split_index..));

        // Move sync targets.
        for (key, value) in self.sync_targets.drain() {
            right_block.sync_targets.insert(key, value);
        }

        // Move push ops whose address >= right_block.address.
        let push_split = self
            .push_op_codes
            .iter()
            .position(|p| p.op.address >= right_block.address);
        if let Some(i) = push_split {
            right_block
                .push_op_codes
                .extend(self.push_op_codes.drain(i..));
        }
    }

    fn binary_search(&self, address: u64) -> usize {
        let mut left = 0;
        let mut middle = 0;
        let mut right = self.op_codes.len().saturating_sub(1);

        while left <= right {
            let size = right - left;
            middle = left + (size >> 1);

            let op_addr = self.op_codes[middle].address;
            if address == op_addr {
                break;
            }
            if address < op_addr {
                if middle == 0 {
                    break;
                }
                right = middle - 1;
            } else {
                left = middle + 1;
            }
        }

        middle
    }

    /// Returns the last instruction in the block, or a default `InstOp`.
    #[must_use]
    pub fn get_last_op(&self) -> InstOp {
        self.op_codes.last().copied().unwrap_or_default()
    }

    /// Returns `true` if this block can fall through to the next one.
    #[must_use]
    pub fn has_next(&self) -> bool {
        if self.op_codes.is_empty() {
            return false;
        }
        let last = self.get_last_op();
        !is_unconditional_branch(&last)
    }

    /// Records a push operation in this block.
    pub fn add_push_op(&mut self, op: InstOp) {
        self.push_op_codes.push(PushOpInfo::new(op));
    }
}

/// Returns `true` if the instruction is an unconditional branch.
#[must_use]
pub fn is_unconditional_branch(op: &InstOp) -> bool {
    if op.is_ampere {
        return op.props.contains(InstProps::BRA)
            && super::decoder_ampere::is_unconditional_ampere(op);
    }
    is_unconditional(op) && op.props.contains(InstProps::BRA)
}

/// Returns `true` if the instruction unconditionally executes.
fn is_unconditional(op: &InstOp) -> bool {
    use super::inst_decoders::InstConditional;
    use super::inst_name::InstName;
    use super::operand_enums::Ccc;

    let cond = InstConditional::new(op.raw_op_code);

    if matches!(op.name, InstName::Bra | InstName::Exit) && cond.ccc() != Ccc::T {
        return false;
    }

    cond.pred() == PREDICATE_TRUE_INDEX && !cond.pred_inv()
}

/// Predicate register index that means "always true" (PT).
const PREDICATE_TRUE_INDEX: u32 = 7;
