// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! IR operation (instruction node) and its factory functions.
//!
//! In the C# source, `Operation` is a pointer-sized struct wrapping `Data*`
//! and participates in an intrusive doubly-linked list within each basic block.
//! This Rust port uses [`OperationId`] handles and index-based linking.

use super::instruction::Instruction;
use super::intrinsic::Intrinsic;
use super::operand::OperandId;
use super::operand_list::OperandList;

/// Lightweight handle to an operation stored in an `IrArena`.
///
/// Re-exported from `super::operand` for symmetry; this is the canonical definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OperationId(u32);

impl OperationId {
    /// Sentinel value representing "no operation".
    pub const NONE: Self = Self(u32::MAX);

    /// Create from a raw arena index.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Raw arena index.
    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }

    /// Returns `true` if this is the null/sentinel handle.
    #[must_use]
    pub const fn is_none(self) -> bool {
        self.0 == u32::MAX
    }
}

impl Default for OperationId {
    fn default() -> Self {
        Self::NONE
    }
}

/// Arena-stored data for a single IR operation (instruction node).
///
/// Mirrors the C# `Operation.Data` struct. Linked-list pointers are replaced
/// by arena index handles, and source/destination arrays use [`OperandList`],
/// which keeps the operands of nearly all operations in place.
#[derive(Debug, Clone)]
pub struct OperationData {
    /// The IR instruction opcode.
    pub instruction: Instruction,
    /// If [`instruction`](Self::instruction) is [`Instruction::Extended`], this
    /// holds the specific intrinsic opcode.
    pub intrinsic: Intrinsic,
    /// Previous node in the basic block's operation list.
    pub list_prev: OperationId,
    /// Next node in the basic block's operation list.
    pub list_next: OperationId,
    /// Destination operands (values written by this operation).
    pub destinations: OperandList<1>,
    /// Source operands (values read by this operation).
    pub sources: OperandList<4>,
}

impl Default for OperationData {
    fn default() -> Self {
        Self {
            instruction: Instruction::Add,
            intrinsic: Intrinsic::default(),
            list_prev: OperationId::NONE,
            list_next: OperationId::NONE,
            destinations: OperandList::new(),
            sources: OperandList::new(),
        }
    }
}

impl OperationData {
    /// The single destination operand, or [`OperandId::NONE`] if there are none.
    #[must_use]
    pub fn destination(&self) -> OperandId {
        self.destinations
            .first()
            .copied()
            .unwrap_or(OperandId::NONE)
    }

    /// Get the destination operand at `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index >= destinations.len()`.
    #[must_use]
    pub fn get_destination(&self, index: usize) -> OperandId {
        self.destinations[index]
    }

    /// Get the source operand at `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index >= sources.len()`.
    #[must_use]
    pub fn get_source(&self, index: usize) -> OperandId {
        self.sources[index]
    }

    /// Set the destination at `index`, returning the old value.
    ///
    /// # Panics
    ///
    /// Panics if `index >= destinations.len()`.
    pub fn set_destination(&mut self, index: usize, dest: OperandId) -> OperandId {
        let old = self.destinations[index];
        self.destinations[index] = dest;
        old
    }

    /// Set the source at `index`, returning the old value.
    ///
    /// # Panics
    ///
    /// Panics if `index >= sources.len()`.
    pub fn set_source(&mut self, index: usize, src: OperandId) -> OperandId {
        let old = self.sources[index];
        self.sources[index] = src;
        old
    }

    /// Replace this operation's instruction with [`Instruction::Copy`]
    /// and set a single source operand.
    pub fn turn_into_copy(&mut self, source: OperandId) {
        self.instruction = Instruction::Copy;
        self.sources.clear();
        self.sources.push(source);
    }
}

// ---------------------------------------------------------------------------
// Operation Factory functions
// ---------------------------------------------------------------------------

/// Factory functions for creating operations.
///
/// These mirror the C# `Operation.Factory` static methods.
pub mod factory {
    use super::{Instruction, Intrinsic, OperandId, OperandList, OperationData};

    /// Create a simple instruction with one destination and no sources.
    #[must_use]
    pub fn operation_0(inst: Instruction, dest: OperandId) -> OperationData {
        OperationData {
            instruction: inst,
            destinations: [dest].into(),
            ..OperationData::default()
        }
    }

    /// Create an instruction with one destination and one source.
    #[must_use]
    pub fn operation_1(inst: Instruction, dest: OperandId, src0: OperandId) -> OperationData {
        OperationData {
            instruction: inst,
            destinations: [dest].into(),
            sources: [src0].into(),
            ..OperationData::default()
        }
    }

    /// Create an instruction with one destination and two sources.
    #[must_use]
    pub fn operation_2(
        inst: Instruction,
        dest: OperandId,
        src0: OperandId,
        src1: OperandId,
    ) -> OperationData {
        OperationData {
            instruction: inst,
            destinations: [dest].into(),
            sources: [src0, src1].into(),
            ..OperationData::default()
        }
    }

    /// Create an instruction with one destination and three sources.
    #[must_use]
    pub fn operation_3(
        inst: Instruction,
        dest: OperandId,
        src0: OperandId,
        src1: OperandId,
        src2: OperandId,
    ) -> OperationData {
        OperationData {
            instruction: inst,
            destinations: [dest].into(),
            sources: [src0, src1, src2].into(),
            ..OperationData::default()
        }
    }

    /// Create an instruction with one destination and a variable number of sources.
    #[must_use]
    pub fn operation_n(inst: Instruction, dest: OperandId, sources: &[OperandId]) -> OperationData {
        OperationData {
            instruction: inst,
            destinations: [dest].into(),
            sources: OperandList::from_slice(sources),
            ..OperationData::default()
        }
    }

    /// Create an intrinsic operation (uses [`Instruction::Extended`]).
    #[must_use]
    pub fn intrinsic_op(
        intrin: Intrinsic,
        dest: OperandId,
        sources: &[OperandId],
    ) -> OperationData {
        OperationData {
            instruction: Instruction::Extended,
            intrinsic: intrin,
            destinations: [dest].into(),
            sources: OperandList::from_slice(sources),
            ..OperationData::default()
        }
    }

    /// Create an instruction with multiple destinations and sources.
    #[must_use]
    pub fn operation_multi(
        inst: Instruction,
        destinations: &[OperandId],
        sources: &[OperandId],
    ) -> OperationData {
        OperationData {
            instruction: inst,
            destinations: OperandList::from_slice(destinations),
            sources: OperandList::from_slice(sources),
            ..OperationData::default()
        }
    }

    /// Create a phi-node with one destination and `source_count` pairs of
    /// (block-index, value) interleaved in the source array.
    ///
    /// The source array is allocated with `source_count * 2` slots (all `NONE`).
    #[must_use]
    pub fn phi(dest: OperandId, source_count: usize) -> OperationData {
        OperationData {
            instruction: Instruction::Phi,
            destinations: [dest].into(),
            sources: OperandList::from_elem(OperandId::NONE, source_count * 2),
            ..OperationData::default()
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn operation_id_sentinel() {
        assert!(OperationId::NONE.is_none());
        assert!(OperationId::default().is_none());
        assert!(!OperationId::new(0).is_none());
    }

    #[test]
    fn factory_basic() {
        let dest = OperandId::new(0);
        let src = OperandId::new(1);
        let op = factory::operation_1(Instruction::Add, dest, src);
        assert_eq!(op.instruction, Instruction::Add);
        assert_eq!(op.destination(), dest);
        assert_eq!(op.get_source(0), src);
        assert_eq!(op.sources.len(), 1);
    }

    #[test]
    fn factory_intrinsic() {
        let op = factory::intrinsic_op(
            Intrinsic::X86_ADDPD,
            OperandId::new(0),
            &[OperandId::new(1), OperandId::new(2)],
        );
        assert_eq!(op.instruction, Instruction::Extended);
        assert_eq!(op.intrinsic, Intrinsic::X86_ADDPD);
        assert_eq!(op.sources.len(), 2);
    }

    #[test]
    fn factory_phi() {
        let op = factory::phi(OperandId::new(0), 3);
        assert_eq!(op.instruction, Instruction::Phi);
        assert_eq!(op.sources.len(), 6); // 3 pairs
    }

    #[test]
    fn turn_into_copy() {
        let mut op = factory::operation_2(
            Instruction::Add,
            OperandId::new(0),
            OperandId::new(1),
            OperandId::new(2),
        );
        op.turn_into_copy(OperandId::new(5));
        assert_eq!(op.instruction, Instruction::Copy);
        assert_eq!(op.sources.len(), 1);
        assert_eq!(op.get_source(0), OperandId::new(5));
    }

    #[test]
    fn set_source_returns_old() {
        let mut op = factory::operation_1(Instruction::Copy, OperandId::new(0), OperandId::new(1));
        let old = op.set_source(0, OperandId::new(2));
        assert_eq!(old, OperandId::new(1));
        assert_eq!(op.get_source(0), OperandId::new(2));
    }
}
