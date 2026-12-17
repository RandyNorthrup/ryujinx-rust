// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Compute engine types.

/// Compute engine class (FIFO subchannel 1).
pub mod compute_class;
pub mod compute_class_state;
pub mod compute_class_state_enums;
pub mod compute_qmd;
pub mod compute_qmd_enums;

pub use compute_class::{ComputeClass, ComputeClassAction};
pub use compute_qmd::ComputeQmd;
pub use compute_qmd_enums::{
    ApiVisibleCallLimit, CwdMembarType, DependentQmdType, Fp32F2iNanBehavior, Fp32NanBehavior,
    Fp32NarrowInstruction, L1Configuration, ReductionFormat, ReductionOp, ReleaseMembarType,
    SharedMemoryBankMapping, StructureSize,
};
