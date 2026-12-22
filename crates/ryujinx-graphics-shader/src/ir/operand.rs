// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Operand types and values for the IR.

/// Type of an IR operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum OperandType {
    /// Function argument.
    Argument = 0,
    /// Integer constant.
    Constant = 1,
    /// Constant buffer load.
    ConstantBuffer = 2,
    /// Branch label.
    Label = 3,
    /// Local (SSA) variable.
    LocalVariable = 4,
    /// Hardware register.
    Register = 5,
    /// Undefined value.
    Undefined = 6,
}

/// Type of a hardware register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RegisterType {
    /// Condition-code / flag register.
    Flag = 0,
    /// General-purpose register.
    Gpr = 1,
    /// Predicate register.
    Predicate = 2,
    /// Uniform general-purpose register (Ampere SM75+/SM86 UR0..UR62, URZ=63).
    Uniform = 3,
    /// Uniform predicate register (Ampere SM75+/SM86 UP0..UP6, UPT=7).
    UniformPredicate = 4,
    /// Temporary shadow register used for Ampere scoreboard write-barrier deferral.
    Shadow = 5,
}

/// A hardware register reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Register {
    /// Register index.
    pub index: i32,
    /// Register type.
    pub reg_type: RegisterType,
}

/// Well-known register constants.
pub mod register_consts {
    /// Number of general-purpose registers.
    pub const GPRS_COUNT: i32 = 255;
    /// Number of predicate registers.
    pub const PREDS_COUNT: i32 = 7;
    /// Number of flag registers.
    pub const FLAGS_COUNT: i32 = 4;
    /// Number of uniform general-purpose registers (Ampere UR0..UR62).
    pub const UNIFORM_GPRS_COUNT: i32 = 63;
    /// Number of uniform predicate registers (Ampere UP0..UP6).
    pub const UNIFORM_PREDS_COUNT: i32 = 7;
    /// Total register count.
    pub const TOTAL_COUNT: i32 =
        GPRS_COUNT + PREDS_COUNT + FLAGS_COUNT + UNIFORM_GPRS_COUNT + UNIFORM_PREDS_COUNT;
    /// Index of the zero register (RZ).
    pub const REGISTER_ZERO_INDEX: i32 = GPRS_COUNT;
    /// Index of the always-true predicate (PT).
    pub const PREDICATE_TRUE_INDEX: i32 = PREDS_COUNT;
    /// Index of the uniform zero register (URZ).
    pub const UNIFORM_ZERO_INDEX: i32 = UNIFORM_GPRS_COUNT;
    /// Index of the always-true uniform predicate (UPT).
    pub const UNIFORM_PREDICATE_TRUE_INDEX: i32 = UNIFORM_PREDS_COUNT;
}

impl Register {
    /// Creates a new register reference.
    #[must_use]
    pub const fn new(index: i32, reg_type: RegisterType) -> Self {
        Self { index, reg_type }
    }

    /// Returns `true` if this is the zero register (RZ).
    #[must_use]
    pub const fn is_rz(self) -> bool {
        matches!(self.reg_type, RegisterType::Gpr)
            && self.index == register_consts::REGISTER_ZERO_INDEX
    }

    /// Returns `true` if this is the always-true predicate (PT).
    #[must_use]
    pub const fn is_pt(self) -> bool {
        matches!(self.reg_type, RegisterType::Predicate)
            && self.index == register_consts::PREDICATE_TRUE_INDEX
    }

    /// Returns `true` if this is the uniform zero register (URZ).
    #[must_use]
    pub const fn is_urz(self) -> bool {
        matches!(self.reg_type, RegisterType::Uniform)
            && self.index == register_consts::UNIFORM_ZERO_INDEX
    }

    /// Returns `true` if this is the always-true uniform predicate (UPT).
    #[must_use]
    pub const fn is_upt(self) -> bool {
        matches!(self.reg_type, RegisterType::UniformPredicate)
            && self.index == register_consts::UNIFORM_PREDICATE_TRUE_INDEX
    }
}

const CBUF_SLOT_BITS: u32 = 5;
const CBUF_SLOT_LSB: u32 = 32 - CBUF_SLOT_BITS;
const CBUF_SLOT_MASK: i32 = (1 << CBUF_SLOT_BITS) - 1;

/// An IR operand.
///
/// Operands carry a type and a packed integer value whose meaning depends
/// on the type:
///
/// - `Constant` -- the integer value itself.
/// - `ConstantBuffer` -- slot in upper 5 bits, byte-offset in lower 27 bits.
/// - `Register` -- register type in bits 24..31, index in bits 0..23.
/// - `LocalVariable` -- unique variable id.
/// - `Label` -- label id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Operand {
    /// Operand type tag.
    pub op_type: OperandType,
    /// Packed value (interpretation depends on `op_type`).
    pub value: i32,
}

impl Operand {
    /// Creates an operand of the given type with a zero value.
    #[must_use]
    pub const fn new(op_type: OperandType) -> Self {
        Self { op_type, value: 0 }
    }

    /// Creates an operand of the given type with the given value.
    #[must_use]
    pub const fn with_value(op_type: OperandType, value: i32) -> Self {
        Self { op_type, value }
    }

    /// Creates a register operand.
    #[must_use]
    pub const fn from_register(reg: Register) -> Self {
        Self {
            op_type: OperandType::Register,
            value: pack_reg_info(reg.index, reg.reg_type),
        }
    }

    /// Creates a constant-buffer operand.
    #[must_use]
    pub const fn from_cbuf(slot: i32, offset: i32) -> Self {
        Self {
            op_type: OperandType::ConstantBuffer,
            value: pack_cbuf_info(slot, offset),
        }
    }

    /// Creates a constant (immediate) operand.
    #[must_use]
    pub const fn constant(value: i32) -> Self {
        Self {
            op_type: OperandType::Constant,
            value,
        }
    }

    /// Creates a local-variable operand with the given id.
    #[must_use]
    pub const fn local(id: i32) -> Self {
        Self {
            op_type: OperandType::LocalVariable,
            value: id,
        }
    }

    /// Creates an undefined operand.
    #[must_use]
    pub const fn undefined() -> Self {
        Self {
            op_type: OperandType::Undefined,
            value: 0,
        }
    }

    /// Creates a label operand.
    #[must_use]
    pub const fn label(id: i32) -> Self {
        Self {
            op_type: OperandType::Label,
            value: id,
        }
    }

    /// Returns the constant-buffer slot (upper 5 bits).
    ///
    /// Only meaningful when `op_type == ConstantBuffer`.
    #[must_use]
    pub const fn cbuf_slot(self) -> i32 {
        (self.value >> CBUF_SLOT_LSB) & CBUF_SLOT_MASK
    }

    /// Returns the constant-buffer byte offset (lower 27 bits).
    ///
    /// Only meaningful when `op_type == ConstantBuffer`.
    #[must_use]
    pub const fn cbuf_offset(self) -> i32 {
        self.value & !(CBUF_SLOT_MASK << CBUF_SLOT_LSB)
    }

    /// Returns the decoded hardware register.
    ///
    /// Only meaningful when `op_type == Register`.
    #[must_use]
    #[allow(clippy::cast_sign_loss)]
    pub const fn register(self) -> Register {
        Register {
            index: self.value & 0x00FF_FFFF,
            // SAFETY: the upper byte was packed from a RegisterType.
            reg_type: match (self.value >> 24) as u8 {
                0 => RegisterType::Flag,
                1 => RegisterType::Gpr,
                2 => RegisterType::Predicate,
                3 => RegisterType::Uniform,
                4 => RegisterType::UniformPredicate,
                _ => RegisterType::Shadow,
            },
        }
    }

    /// Reinterprets the value as an `f32`.
    #[must_use]
    #[allow(clippy::cast_sign_loss)]
    pub const fn as_float(self) -> f32 {
        f32::from_bits(self.value as u32)
    }
}

const fn pack_cbuf_info(slot: i32, offset: i32) -> i32 {
    (slot << CBUF_SLOT_LSB) | offset
}

const fn pack_reg_info(index: i32, reg_type: RegisterType) -> i32 {
    ((reg_type as i32) << 24) | index
}

/// Well-known IR boolean constants.
///
/// `True` is `-1` (all bits set, `0xFFFF_FFFF` as `i32`), matching the
/// C# `IrConsts` convention.
pub mod ir_consts {
    /// Boolean false (0).
    pub const FALSE: i32 = 0;
    /// Boolean true (-1, i.e. all bits set).
    pub const TRUE: i32 = -1;
}

/// Convenience constructors that mirror C# `OperandHelper`.
impl Operand {
    /// Creates an argument operand.
    #[must_use]
    pub const fn argument(value: i32) -> Self {
        Self::with_value(OperandType::Argument, value)
    }

    /// Creates a float-constant operand (reinterpreted as `i32` bits).
    #[must_use]
    #[allow(clippy::cast_possible_wrap)]
    pub const fn const_f(value: f32) -> Self {
        Self::with_value(OperandType::Constant, f32::to_bits(value) as i32)
    }

    /// Creates an operand from a [`Register`], folding well-known
    /// registers to constants: RZ/URZ -> `Const(0)`, PT/UPT -> `Const(TRUE)`.
    #[must_use]
    pub const fn from_reg_or_const(reg: Register) -> Self {
        if reg.is_rz() || reg.is_urz() {
            Self::constant(0)
        } else if reg.is_pt() || reg.is_upt() {
            Self::constant(ir_consts::TRUE)
        } else {
            Self::from_register(reg)
        }
    }
}
