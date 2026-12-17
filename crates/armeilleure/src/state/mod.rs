// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! ARM processor state types.
//!
//! This module provides enums and constants that describe the ARM
//! processor state: condition flags, floating-point status/control
//! registers, execution modes, register layout, native context, and
//! exception callbacks.

mod aarch32_mode;
mod counter;
mod exception_callback;
mod execution_context;
mod execution_mode;
mod fp_exception;
mod fp_rounding_mode;
mod fp_state;
mod fp_type;
mod fpcr;
mod fpscr;
mod fpsr;
mod native_context;
mod pstate;
mod register_alias;
mod register_consts;
mod v128;

pub use aarch32_mode::Aarch32Mode;
pub use counter::Counter;
pub use exception_callback::{ExceptionCallback, ExceptionCallbackNoArgs};
pub use execution_context::ExecutionContext;
pub use execution_mode::ExecutionMode;
pub use fp_exception::FpException;
pub use fp_rounding_mode::FpRoundingMode;
pub use fp_state::FpState;
pub use fp_type::FpType;
pub use fpcr::Fpcr;
pub use fpscr::Fpscr;
pub use fpsr::Fpsr;
pub use native_context::NativeContext;
pub use pstate::PState;
pub use register_alias::RegisterAlias;
pub use register_consts::RegisterConsts;
pub use v128::V128;

#[cfg(test)]
mod tests;
