// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! NOP instruction emitter.

#![allow(dead_code, unsafe_code, missing_docs)]

use crate::decoders::inst_decoders::InstNop;
use crate::translation::emitter_context::EmitterContext;

/// NOP -- no operation.
pub fn nop(context: &mut EmitterContext) {
    let _op = unsafe { context.get_op::<InstNop>() };
    // No operation.
}
