// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Barrier / synchronization instruction emitters.

#![allow(dead_code, unsafe_code, missing_docs)]

use crate::decoders::inst_decoders::{InstBar, InstDepbar, InstMembar};
use crate::decoders::operand_enums::{BarOp, MembarScope};
use crate::translation::emitter_context::EmitterContext;

/// BAR -- execution barrier.
pub fn bar(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstBar>() };

    // NOTE: [upstream] Support other modes.
    if op.bar_op() == BarOp::Sync {
        context.barrier();
    } else {
        context.log(&format!("Invalid barrier mode: {:?}.", op.bar_op()));
    }
}

/// DEPBAR -- dependency barrier (no-op in translation).
pub fn depbar(context: &mut EmitterContext) {
    let _op = unsafe { context.get_op::<InstDepbar>() };
    // No operation.
}

/// MEMBAR -- memory barrier.
pub fn membar(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstMembar>() };

    if op.membar() == MembarScope::Cta {
        context.group_memory_barrier();
    } else {
        context.memory_barrier();
    }
}
