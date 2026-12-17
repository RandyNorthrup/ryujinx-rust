// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! IR operand types: `OperandId`, `OperandData`, `MemoryOperand`, and factory functions.
//!
//! In the original C# implementation, `Operand` is a pointer-sized struct wrapping
//! an arena-allocated `Data*`.  In this Rust port, operands are stored in an arena
//! (e.g. `Vec<OperandData>`) and referenced by lightweight [`OperandId`] handles.

use super::multiplier::Multiplier;
use super::operand_kind::OperandKind;
use super::operand_type::OperandType;

/// Lightweight handle to an operand stored in an `IrArena`.
///
/// This is the Rust equivalent of the C# `Operand` struct (which was a raw pointer).
/// A default / "null" operand is represented by `OperandId(u32::MAX)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OperandId(u32);

impl OperandId {
    /// Sentinel value representing "no operand".
    pub const NONE: Self = Self(u32::MAX);

    /// Create a new operand handle from a raw index.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Return the raw arena index.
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

impl Default for OperandId {
    fn default() -> Self {
        Self::NONE
    }
}

/// Re-export of [`super::operation::OperationId`] to avoid circular dependencies.
pub use super::operation::OperationId;

// ---------------------------------------------------------------------------
// Symbol (used for relocatable constants)
// ---------------------------------------------------------------------------

/// Type of a relocation symbol attached to a constant operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum SymbolType {
    /// No symbol.
    #[default]
    None = 0,
    /// Delegate function pointer.
    DelegateEntry = 1,
    /// External (`PInvoke` / host) function pointer.
    ExternEntry = 2,
    /// Pointer to a field in the guest CPU context struct.
    GuestContextField = 3,
}

/// A relocation symbol attached to a constant operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Symbol {
    /// The kind of symbol.
    pub sym_type: SymbolType,
    /// An opaque value whose meaning depends on [`sym_type`](Self::sym_type).
    pub value: u64,
}

impl Symbol {
    /// Create a new symbol.
    #[must_use]
    pub const fn new(sym_type: SymbolType, value: u64) -> Self {
        Self { sym_type, value }
    }

    /// Returns `true` if this constant needs relocation.
    #[must_use]
    pub const fn is_relocatable(self) -> bool {
        !matches!(self.sym_type, SymbolType::None)
    }
}

// ---------------------------------------------------------------------------
// OperandData -- the actual storage for an operand
// ---------------------------------------------------------------------------

/// Arena-stored data for a single IR operand.
///
/// Mirrors the C# `Operand.Data` struct. Use-def chains are stored as
/// `Vec<OperationId>` rather than raw pointer arrays with manual capacity.
#[derive(Debug, Clone)]
pub struct OperandData {
    /// What kind of operand this is.
    pub kind: OperandKind,
    /// The data type (width) of this operand.
    pub ty: OperandType,
    /// The operand's scalar value.
    ///
    /// Interpretation depends on [`kind`](Self::kind):
    /// - `Constant`: the literal bit pattern.
    /// - `Register`: packed as `(RegisterType << 24) | index`.
    /// - `LocalVariable`: the variable number.
    /// - `Label` / `Memory` / `Undefined`: unused (0).
    pub value: u64,
    /// Optional relocation symbol (only valid for non-memory operands).
    pub symbol: Symbol,
    /// Operations that write to (define) this operand.
    pub assignments: Vec<OperationId>,
    /// Operations that read (use) this operand.
    pub uses: Vec<OperationId>,
}

impl Default for OperandData {
    fn default() -> Self {
        Self {
            kind: OperandKind::None,
            ty: OperandType::None,
            value: 0,
            symbol: Symbol::default(),
            assignments: Vec::new(),
            uses: Vec::new(),
        }
    }
}

impl OperandData {
    /// Create a new operand.
    #[must_use]
    pub fn new(kind: OperandKind, ty: OperandType, value: u64) -> Self {
        let mut data = Self {
            kind,
            ty,
            value,
            symbol: Symbol::default(),
            assignments: Vec::new(),
            uses: Vec::new(),
        };

        // Local variables get pre-allocated use/def lists (matches C# initial capacities).
        if kind == OperandKind::LocalVariable {
            data.assignments.reserve(1);
            data.uses.reserve(4);
        }

        data
    }

    // -- Value accessors (mirror C# Operand methods) --

    /// Returns `true` if this constant needs relocation.
    #[must_use]
    pub const fn is_relocatable(&self) -> bool {
        self.symbol.is_relocatable()
    }

    /// Interpret the value as a packed register.
    ///
    /// # Panics
    ///
    /// Panics if `kind` is not [`OperandKind::Register`].
    #[must_use]
    pub const fn get_register(&self) -> super::register_type::Register {
        assert!(matches!(self.kind, OperandKind::Register));
        super::register_type::Register::unpack(self.value)
    }

    /// Interpret the value as a local variable number.
    ///
    /// # Panics
    ///
    /// Panics if `kind` is not [`OperandKind::LocalVariable`].
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn get_local_number(&self) -> i32 {
        assert!(matches!(self.kind, OperandKind::LocalVariable));
        self.value as i32
    }

    /// Assign a local-variable number. Only valid on `LocalVariable` operands.
    ///
    /// # Panics
    ///
    /// Panics if `kind` is not [`OperandKind::LocalVariable`].
    #[allow(clippy::cast_sign_loss)]
    pub fn number_local(&mut self, number: i32) {
        assert!(
            self.kind == OperandKind::LocalVariable,
            "cannot number a non-local operand"
        );
        self.value = number as u64;
    }

    /// Interpret bits as `u8`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn as_byte(&self) -> u8 {
        self.value as u8
    }

    /// Interpret bits as `i16`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn as_i16(&self) -> i16 {
        self.value as i16
    }

    /// Interpret bits as `i32`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn as_i32(&self) -> i32 {
        self.value as i32
    }

    /// Interpret bits as `i64`.
    #[must_use]
    #[allow(clippy::cast_possible_wrap)]
    pub const fn as_i64(&self) -> i64 {
        self.value as i64
    }

    /// Interpret bits as `f32`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn as_float(&self) -> f32 {
        f32::from_bits(self.value as u32)
    }

    /// Interpret bits as `f64`.
    #[must_use]
    pub const fn as_double(&self) -> f64 {
        f64::from_bits(self.value)
    }

    // -- Use-def chain helpers --

    /// Record that `operation` assigns to this operand.
    pub fn add_assignment(&mut self, operation: OperationId) {
        self.assignments.push(operation);
    }

    /// Remove a specific assignment from this operand's def list.
    pub fn remove_assignment(&mut self, operation: OperationId) {
        if let Some(pos) = self.assignments.iter().position(|&op| op == operation) {
            self.assignments.remove(pos);
        }
    }

    /// Record that `operation` uses this operand.
    pub fn add_use(&mut self, operation: OperationId) {
        self.uses.push(operation);
    }

    /// Remove a specific use from this operand's use list.
    pub fn remove_use(&mut self, operation: OperationId) {
        if let Some(pos) = self.uses.iter().position(|&op| op == operation) {
            self.uses.remove(pos);
        }
    }
}

// ---------------------------------------------------------------------------
// MemoryOperand
// ---------------------------------------------------------------------------

/// A memory-addressing operand: `base + index * scale + displacement`.
///
/// In C#, `MemoryOperand` is a type-punned view over an `Operand.Data*`,
/// overlaying the address fields onto the same bytes. In Rust, we store
/// it as a clean separate struct alongside the main `OperandData`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct MemoryOperand {
    /// Base address operand (may be [`OperandId::NONE`]).
    pub base_address: OperandId,
    /// Index operand (may be [`OperandId::NONE`]).
    pub index: OperandId,
    /// Scale applied to the index register.
    pub scale: Multiplier,
    /// Constant displacement added to the effective address.
    pub displacement: i32,
}

// ---------------------------------------------------------------------------
// Operand Factory functions
// ---------------------------------------------------------------------------

/// Factory functions for creating operands.
///
/// These mirror the C# `Operand.Factory` static methods.  Each function
/// returns an [`OperandData`] rather than inserting into an arena -- the
/// caller is responsible for arena placement and obtaining an [`OperandId`].
pub mod factory {
    use super::{OperandData, OperandKind, OperandType, Symbol};
    use crate::intermediate_repr::register_type::RegisterType;

    /// Create a typed integer constant.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn typed_const(ty: OperandType, value: i64) -> OperandData {
        debug_assert!(ty == OperandType::I32 || ty == OperandType::I64);
        if ty == OperandType::I32 {
            const_i32(value as i32)
        } else {
            const_i64(value)
        }
    }

    /// Create a boolean constant (`0` or `1`, I32).
    #[must_use]
    pub fn const_bool(value: bool) -> OperandData {
        const_i32(i32::from(value))
    }

    /// Create a 32-bit signed integer constant.
    #[must_use]
    #[allow(clippy::cast_sign_loss)]
    pub fn const_i32(value: i32) -> OperandData {
        OperandData::new(
            OperandKind::Constant,
            OperandType::I32,
            u64::from(value as u32),
        )
    }

    /// Create a 64-bit signed integer constant.
    #[must_use]
    #[allow(clippy::cast_sign_loss)]
    pub fn const_i64(value: i64) -> OperandData {
        OperandData::new(OperandKind::Constant, OperandType::I64, value as u64)
    }

    /// Create a 64-bit unsigned integer constant.
    #[must_use]
    pub fn const_u64(value: u64) -> OperandData {
        OperandData::new(OperandKind::Constant, OperandType::I64, value)
    }

    /// Create a 64-bit constant with a relocation symbol.
    #[must_use]
    #[allow(clippy::cast_sign_loss)]
    pub fn const_i64_symbol(value: i64, symbol: Symbol) -> OperandData {
        let mut data = OperandData::new(OperandKind::Constant, OperandType::I64, value as u64);
        data.symbol = symbol;
        data
    }

    /// Create a 32-bit float constant.
    #[must_use]
    pub fn const_f32(value: f32) -> OperandData {
        OperandData::new(
            OperandKind::Constant,
            OperandType::FP32,
            u64::from(value.to_bits()),
        )
    }

    /// Create a 64-bit float constant.
    #[must_use]
    pub fn const_f64(value: f64) -> OperandData {
        OperandData::new(OperandKind::Constant, OperandType::FP64, value.to_bits())
    }

    /// Create a branch-target label operand.
    #[must_use]
    pub fn label() -> OperandData {
        OperandData::new(OperandKind::Label, OperandType::None, 0)
    }

    /// Create a local SSA variable operand.
    #[must_use]
    pub fn local(ty: OperandType) -> OperandData {
        OperandData::new(OperandKind::LocalVariable, ty, 0)
    }

    /// Create a register operand with the standard packing: `(regType << 24) | index`.
    #[must_use]
    #[allow(clippy::cast_sign_loss)]
    pub fn register(index: i32, reg_type: RegisterType, ty: OperandType) -> OperandData {
        let packed = ((reg_type as u64) << 24) | ((index as u64) & 0x00FF_FFFF);
        OperandData::new(OperandKind::Register, ty, packed)
    }

    /// Create an undefined (poison) operand.
    #[must_use]
    pub fn undef() -> OperandData {
        OperandData::new(OperandKind::Undefined, OperandType::None, 0)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intermediate_repr::RegisterType;

    #[test]
    fn operand_id_none() {
        assert!(OperandId::NONE.is_none());
        assert!(OperandId::default().is_none());
        assert!(!OperandId::new(0).is_none());
    }

    #[test]
    fn const_i32_value() {
        let op = factory::const_i32(-1);
        assert_eq!(op.kind, OperandKind::Constant);
        assert_eq!(op.ty, OperandType::I32);
        assert_eq!(op.as_i32(), -1);
    }

    #[test]
    fn const_i64_value() {
        let op = factory::const_i64(0x1234_5678_9ABC_DEF0);
        assert_eq!(op.ty, OperandType::I64);
        assert_eq!(op.as_i64(), 0x1234_5678_9ABC_DEF0);
    }

    #[test]
    fn const_f32_roundtrip() {
        let op = factory::const_f32(1.5);
        assert!((op.as_float() - 1.5).abs() < f32::EPSILON);
    }

    #[test]
    fn const_f64_roundtrip() {
        let op = factory::const_f64(0.123_456_789_012_345);
        assert!((op.as_double() - 0.123_456_789_012_345).abs() < f64::EPSILON);
    }

    #[test]
    fn register_packing() {
        let op = factory::register(42, RegisterType::Vector, OperandType::V128);
        let reg = op.get_register();
        assert_eq!(reg.index(), 42);
        assert_eq!(reg.reg_type(), RegisterType::Vector);
    }

    #[test]
    fn local_numbering() {
        let mut op = factory::local(OperandType::I64);
        assert_eq!(op.get_local_number(), 0);
        op.number_local(7);
        assert_eq!(op.get_local_number(), 7);
    }

    #[test]
    fn use_def_chains() {
        let mut op = factory::local(OperandType::I32);
        let op_a = OperationId::new(0);
        let op_b = OperationId::new(1);

        op.add_assignment(op_a);
        op.add_use(op_b);
        assert_eq!(op.assignments.len(), 1);
        assert_eq!(op.uses.len(), 1);

        op.remove_assignment(op_a);
        op.remove_use(op_b);
        assert_eq!(op.assignments, []);
        assert_eq!(op.uses, []);
    }

    #[test]
    fn symbol_relocatable() {
        assert!(!Symbol::default().is_relocatable());
        assert!(Symbol::new(SymbolType::DelegateEntry, 100).is_relocatable());
    }

    #[test]
    fn memory_operand_default() {
        let mem = MemoryOperand::default();
        assert!(mem.base_address.is_none());
        assert!(mem.index.is_none());
        assert_eq!(mem.scale, Multiplier::X1);
        assert_eq!(mem.displacement, 0);
    }
}
