// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Operand kind classification for the IR.

/// The kind of an IR operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum OperandKind {
    /// No operand (sentinel / default).
    #[default]
    None = 0,
    /// Compile-time constant value.
    Constant = 1,
    /// Branch target label.
    Label = 2,
    /// SSA local variable.
    LocalVariable = 3,
    /// Memory reference (base + index * scale + displacement).
    Memory = 4,
    /// Physical or virtual register.
    Register = 5,
    /// Undefined value (poison).
    Undefined = 6,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_none() {
        assert_eq!(OperandKind::default(), OperandKind::None);
    }

    #[test]
    fn discriminant_values() {
        assert_eq!(OperandKind::None as u8, 0);
        assert_eq!(OperandKind::Constant as u8, 1);
        assert_eq!(OperandKind::Label as u8, 2);
        assert_eq!(OperandKind::LocalVariable as u8, 3);
        assert_eq!(OperandKind::Memory as u8, 4);
        assert_eq!(OperandKind::Register as u8, 5);
        assert_eq!(OperandKind::Undefined as u8, 6);
    }
}
