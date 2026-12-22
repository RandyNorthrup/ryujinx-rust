// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU register file constants.

/// Number of general-purpose registers (R0..R254).
pub const GPRS_COUNT: u32 = 255;

/// Number of predicate registers (P0..P6).
pub const PREDS_COUNT: u32 = 7;

/// Number of flag registers.
pub const FLAGS_COUNT: u32 = 4;

/// Number of uniform general-purpose registers (UR0..UR62).
pub const UNIFORM_GPRS_COUNT: u32 = 63;

/// Number of uniform predicate registers (UP0..UP6).
pub const UNIFORM_PREDS_COUNT: u32 = 7;

/// Total register count (GPR + predicates + flags + uniform GPR + uniform predicates).
pub const TOTAL_COUNT: u32 =
    GPRS_COUNT + PREDS_COUNT + FLAGS_COUNT + UNIFORM_GPRS_COUNT + UNIFORM_PREDS_COUNT;

/// Index that represents the zero register (RZ), always reads as zero.
pub const REGISTER_ZERO_INDEX: u32 = GPRS_COUNT;

/// Index that represents the always-true predicate (PT).
pub const PREDICATE_TRUE_INDEX: u32 = PREDS_COUNT;

/// Index that represents the uniform zero register (URZ), always reads as zero.
pub const UNIFORM_ZERO_INDEX: u32 = UNIFORM_GPRS_COUNT;

/// Index that represents the always-true uniform predicate (UPT).
pub const UNIFORM_PREDICATE_TRUE_INDEX: u32 = UNIFORM_PREDS_COUNT;
