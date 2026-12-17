// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! IR operation (instruction node).

use super::instruction::{INSTRUCTION_MASK, Instruction};
use super::operand::Operand;
use super::storage_kind::StorageKind;

/// An IR operation -- one instruction with its destination and source operands.
///
/// In the C# version, `Operation` implements `INode` with mutable use-def
/// chains (bidirectional links between operands and their defining/using
/// operations).  In Rust we keep operations as plain data and manage the
/// graph topology externally (arena + index-based references) so that
/// ownership stays clear.
#[derive(Debug, Clone)]
pub struct Operation {
    /// The instruction being performed.
    pub inst: Instruction,
    /// Storage kind (for load/store operations).
    pub storage_kind: StorageKind,
    /// Whether the operation must be computed at full precision.
    pub force_precise: bool,
    /// Secondary index (attribute index, component, etc.).
    pub index: i32,
    /// Destination operands.
    pub dests: Vec<Operand>,
    /// Source operands.
    pub sources: Vec<Operand>,
}

impl Operation {
    /// Creates a new operation with full control over all fields.
    #[must_use]
    #[allow(clippy::missing_const_for_fn)]
    pub fn new(inst: Instruction, index: i32, dests: Vec<Operand>, sources: Vec<Operand>) -> Self {
        Self {
            inst,
            storage_kind: StorageKind::None,
            force_precise: false,
            index,
            dests,
            sources,
        }
    }

    /// Creates an operation with a single (optional) destination.
    #[must_use]
    pub fn with_dest(inst: Instruction, dest: Option<Operand>, sources: Vec<Operand>) -> Self {
        Self {
            inst,
            storage_kind: StorageKind::None,
            force_precise: false,
            index: 0,
            dests: dest.into_iter().collect(),
            sources,
        }
    }

    /// Creates an operation with a storage kind.
    #[must_use]
    pub fn with_storage(
        inst: Instruction,
        storage_kind: StorageKind,
        dest: Option<Operand>,
        sources: Vec<Operand>,
    ) -> Self {
        Self {
            inst,
            storage_kind,
            force_precise: false,
            index: 0,
            dests: dest.into_iter().collect(),
            sources,
        }
    }

    /// Creates an operation with an index and a single destination.
    #[must_use]
    pub fn with_index(
        inst: Instruction,
        index: i32,
        dest: Option<Operand>,
        sources: Vec<Operand>,
    ) -> Self {
        Self {
            inst,
            storage_kind: StorageKind::None,
            force_precise: false,
            index,
            dests: dest.into_iter().collect(),
            sources,
        }
    }

    /// Returns the number of destinations.
    #[must_use]
    pub fn dests_count(&self) -> usize {
        self.dests.len()
    }

    /// Returns the number of sources.
    #[must_use]
    pub fn sources_count(&self) -> usize {
        self.sources.len()
    }

    /// Returns the primary destination, if any.
    #[must_use]
    pub fn dest(&self) -> Option<&Operand> {
        self.dests.first()
    }

    /// Returns the source at `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index` is out of bounds.
    #[must_use]
    pub fn source(&self, index: usize) -> &Operand {
        &self.sources[index]
    }

    /// Replaces this operation with a simple copy from `source`.
    pub fn turn_into_copy(&mut self, source: Operand) {
        self.turn_into(Instruction::COPY, source);
    }

    /// Replaces this operation with `new_inst` taking a single `source`.
    pub fn turn_into(&mut self, new_inst: Instruction, source: Operand) {
        self.inst = new_inst;
        self.sources = vec![source];
    }

    /// Converts FP64 operations to their FP32 equivalents.
    pub fn turn_double_into_float(&mut self) {
        let mask = Instruction::from_bits_truncate(INSTRUCTION_MASK);
        if self.inst & !mask == Instruction::FP64 {
            self.inst = (self.inst & mask) | Instruction::FP32;
        } else {
            self.inst = match self.inst {
                Instruction::CONVERT_FP32_TO_FP64 | Instruction::CONVERT_FP64_TO_FP32 => {
                    Instruction::COPY
                }
                Instruction::CONVERT_FP64_TO_S32 => Instruction::CONVERT_FP32_TO_S32,
                Instruction::CONVERT_FP64_TO_U32 => Instruction::CONVERT_FP32_TO_U32,
                Instruction::CONVERT_S32_TO_FP64 => Instruction::CONVERT_S32_TO_FP32,
                Instruction::CONVERT_U32_TO_FP64 => Instruction::CONVERT_U32_TO_FP32,
                _ => self.inst,
            };
        }
    }

    /// Appends additional destinations.
    pub fn append_dests(&mut self, new_dests: &[Operand]) {
        self.dests.extend_from_slice(new_dests);
    }

    /// Appends additional sources.
    pub fn append_sources(&mut self, new_sources: &[Operand]) {
        self.sources.extend_from_slice(new_sources);
    }

    /// Sets the destination at `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index` is out of bounds.
    pub fn set_dest(&mut self, index: usize, operand: Operand) {
        self.dests[index] = operand;
    }

    /// Sets the source at `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index` is out of bounds.
    pub fn set_source(&mut self, index: usize, operand: Operand) {
        self.sources[index] = operand;
    }

    /// Inserts a source at the given position, shifting subsequent sources.
    pub fn insert_source(&mut self, index: usize, operand: Operand) {
        self.sources.insert(index, operand);
    }

    /// Removes the source at the given position, shifting subsequent sources.
    pub fn remove_source(&mut self, index: usize) {
        self.sources.remove(index);
    }
}

#[cfg(test)]
mod tests {
    use super::Operation;
    use crate::ir::{Instruction, Operand};

    fn local(id: i32) -> Operand {
        Operand::local(id)
    }

    #[test]
    fn new_sets_fields() {
        let op = Operation::new(
            Instruction::ADD,
            7,
            vec![local(0)],
            vec![local(1), Operand::constant(3)],
        );
        assert_eq!(op.inst, Instruction::ADD);
        assert_eq!(op.index, 7);
        assert_eq!(op.dests_count(), 1);
        assert_eq!(op.sources_count(), 2);
        assert!(!op.force_precise);
    }

    #[test]
    fn turn_into_copy_keeps_dest_and_replaces_sources() {
        let mut op = Operation::new(
            Instruction::ADD,
            0,
            vec![local(5)],
            vec![local(1), local(2)],
        );
        op.turn_into_copy(Operand::constant(42));
        assert_eq!(op.inst, Instruction::COPY);
        // Sources are replaced with the single copy source.
        assert_eq!(op.sources_count(), 1);
        assert_eq!(op.source(0).value, 42);
        // The destination is preserved.
        assert_eq!(op.dests_count(), 1);
        assert_eq!(op.dest().unwrap().value, local(5).value);
    }

    #[test]
    fn append_set_insert_remove_sources() {
        let mut op = Operation::new(Instruction::COPY, 0, vec![local(0)], vec![local(1)]);
        op.append_sources(&[local(2), local(3)]);
        assert_eq!(op.sources_count(), 3);

        op.set_source(0, Operand::constant(9));
        assert_eq!(op.source(0).value, 9);

        op.insert_source(1, Operand::constant(8));
        assert_eq!(op.sources_count(), 4);
        assert_eq!(op.source(1).value, 8);

        op.remove_source(1);
        assert_eq!(op.sources_count(), 3);
        assert_eq!(op.source(0).value, 9);
    }

    #[test]
    fn turn_double_into_float_lowers_fp64() {
        // FP64-flagged arithmetic becomes the FP32 equivalent.
        let mut add = Operation::new(
            Instruction::FP64.union(Instruction::ADD),
            0,
            vec![local(0)],
            vec![local(1), local(2)],
        );
        add.turn_double_into_float();
        assert_eq!(add.inst, Instruction::FP32.union(Instruction::ADD));

        // FP32<->FP64 conversions collapse to a copy.
        let mut conv = Operation::new(
            Instruction::CONVERT_FP32_TO_FP64,
            0,
            vec![local(0)],
            vec![local(1)],
        );
        conv.turn_double_into_float();
        assert_eq!(conv.inst, Instruction::COPY);

        // FP64->S32 becomes FP32->S32.
        let mut to_s32 = Operation::new(
            Instruction::CONVERT_FP64_TO_S32,
            0,
            vec![local(0)],
            vec![local(1)],
        );
        to_s32.turn_double_into_float();
        assert_eq!(to_s32.inst, Instruction::CONVERT_FP32_TO_S32);

        // A non-FP64 operation is left unchanged.
        let mut int_add = Operation::new(
            Instruction::ADD,
            0,
            vec![local(0)],
            vec![local(1), local(2)],
        );
        int_add.turn_double_into_float();
        assert_eq!(int_add.inst, Instruction::ADD);
    }
}
