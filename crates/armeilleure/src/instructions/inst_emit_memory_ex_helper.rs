// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Memory exclusive instruction helpers.
//!
//! Mirrors the C# `InstEmitMemoryExHelper` class. Provides exclusive
//! load/store and clear-exclusive primitives.
//!
//! `NativeContext` offset functions are stubbed until the runtime bridge
//! is ported (milestone M2.8+).

#![allow(
    dead_code,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use crate::intermediate_repr::{BasicBlockFrequency, OperandId, OperandType};
use crate::state::NativeContext;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::{set_int_a32, set_int_or_zr};
use super::inst_emit_memory_helper::{
    emit_pt_pointer_load, emit_read_int_aligned, emit_write_int_aligned,
};

// =========================================================================
// Constants
// =========================================================================

const ERG_SIZE_LOG2: i32 = 4;

/// Byte offset of `NativeContext.ExclusiveAddress` from context base.
const fn exclusive_address_offset() -> i64 {
    NativeContext::exclusive_address_offset() as i64
}
/// Byte offset of `NativeContext.ExclusiveValueLow` from context base.
const fn exclusive_value_offset() -> i64 {
    NativeContext::exclusive_value_offset() as i64
}

// =========================================================================
// Public API
// =========================================================================

/// Load a value from memory, optionally marking the address as exclusive.
pub fn emit_load_exclusive(
    ctx: &mut ArmEmitterContext,
    address: OperandId,
    exclusive: bool,
    size: i32,
) -> OperandId {
    if exclusive {
        let value = if size == 4 {
            // Only 128-bit CAS is guaranteed to have an atomic load.
            let phys_addr = emit_pt_pointer_load(ctx, address, 4);
            let zero = ctx.ctx.vector_zero();
            ctx.ctx.compare_and_swap(phys_addr, zero, zero)
        } else {
            emit_read_int_aligned(ctx, address, size)
        };

        let arg0 = ctx.ctx.load_argument(OperandType::I64, 0);

        let ex_addr_ptr = {
            let off = ctx.ctx.const_i64(exclusive_address_offset());
            ctx.ctx.add(arg0, off)
        };
        let ex_value_ptr = {
            let off = ctx.ctx.const_i64(exclusive_value_offset());
            ctx.ctx.add(arg0, off)
        };

        // Store the masked address (zero-extend I32 AArch32 addresses to I64).
        let address64 = if ctx.ctx.operand(address).ty == OperandType::I32 {
            ctx.ctx.zero_extend32(OperandType::I64, address)
        } else {
            address
        };
        let mask = ctx.ctx.const_i64(get_exclusive_address_mask());
        let masked = ctx.ctx.bitwise_and(address64, mask);
        ctx.ctx.store(ex_addr_ptr, masked);

        // Clear unused higher bits of the value.
        if size < 3 {
            let zero = ctx.ctx.const_i64(0);
            ctx.ctx.store(ex_value_ptr, zero);
        }

        if size < 4 {
            let eight = ctx.ctx.const_i64(8);
            let high_ptr = ctx.ctx.add(ex_value_ptr, eight);
            let zero = ctx.ctx.const_i64(0);
            ctx.ctx.store(high_ptr, zero);
        }

        // Store the new exclusive value.
        ctx.ctx.store(ex_value_ptr, value);

        value
    } else {
        emit_read_int_aligned(ctx, address, size)
    }
}

/// Store a value to memory, optionally using store-exclusive semantics.
///
/// For exclusive stores, the status register `rs` is set to 0 on success
/// and 1 on failure.
pub fn emit_store_exclusive(
    ctx: &mut ArmEmitterContext,
    address: OperandId,
    value: OperandId,
    exclusive: bool,
    size: i32,
    rs: i32,
    a32: bool,
) {
    let value = if size < 3 && ctx.ctx.operand(value).ty == OperandType::I64 {
        ctx.ctx.convert_i64_to_i32(value)
    } else {
        value
    };

    if exclusive {
        // Copy address and value to ensure we work with the correct values
        // even if Rs overlaps.
        let address = ctx.ctx.copy(address);
        let value = ctx.ctx.copy(value);

        let set_rs = |ctx: &mut ArmEmitterContext, val: OperandId| {
            if a32 {
                set_int_a32(ctx, rs, val);
            } else {
                set_int_or_zr(ctx, rs, val);
            }
        };

        let arg0 = ctx.ctx.load_argument(OperandType::I64, 0);

        let ex_addr_ptr = {
            let off = ctx.ctx.const_i64(exclusive_address_offset());
            ctx.ctx.add(arg0, off)
        };
        let ex_addr = ctx.ctx.load(OperandType::I64, ex_addr_ptr);
        // ARMv7/ARMv8 architecture: STREX/STXR unconditionally clears the local
        // exclusive monitor regardless of whether the store succeeds or fails.
        let invalid_ex = ctx.ctx.const_i64(-1i64);
        ctx.ctx.store(ex_addr_ptr, invalid_ex);

        // STEP 1: Check if we have exclusive access.
        let address64 = if ctx.ctx.operand(address).ty == OperandType::I32 {
            ctx.ctx.zero_extend32(OperandType::I64, address)
        } else {
            address
        };
        let mask = ctx.ctx.const_i64(get_exclusive_address_mask());
        let masked_address = ctx.ctx.bitwise_and(address64, mask);

        let ex_failed = ctx.ctx.i_compare_not_equal(ex_addr, masked_address);

        let lbl_exit = ctx.ctx.label();

        let one = ctx.ctx.const_i32(1);
        set_rs(ctx, one);

        ctx.ctx
            .branch_if_true(lbl_exit, ex_failed, BasicBlockFrequency::Cold);

        // STEP 2: Attempt the store using CAS.
        let phys_addr = emit_pt_pointer_load(ctx, address, size);

        let ex_value_ptr = {
            let off = ctx.ctx.const_i64(exclusive_value_offset());
            ctx.ctx.add(arg0, off)
        };
        let ex_value = match size {
            0 => ctx.ctx.load8(ex_value_ptr),
            1 => ctx.ctx.load16(ex_value_ptr),
            2 => ctx.ctx.load(OperandType::I32, ex_value_ptr),
            3 => ctx.ctx.load(OperandType::I64, ex_value_ptr),
            _ => ctx.ctx.load(OperandType::V128, ex_value_ptr),
        };

        let curr_value = match size {
            0 => ctx.ctx.compare_and_swap8(phys_addr, ex_value, value),
            1 => ctx.ctx.compare_and_swap16(phys_addr, ex_value, value),
            _ => ctx.ctx.compare_and_swap(phys_addr, ex_value, value),
        };

        // STEP 3: Check if we succeeded.
        let store_failed = if size == 4 {
            let curr_low = ctx.ctx.vector_extract(OperandType::I64, curr_value, 0);
            let curr_high = ctx.ctx.vector_extract(OperandType::I64, curr_value, 1);
            let ex_low = ctx.ctx.vector_extract(OperandType::I64, ex_value, 0);
            let ex_high = ctx.ctx.vector_extract(OperandType::I64, ex_value, 1);

            let low_ne = ctx.ctx.i_compare_not_equal(curr_low, ex_low);
            let high_ne = ctx.ctx.i_compare_not_equal(curr_high, ex_high);
            ctx.ctx.bitwise_or(low_ne, high_ne)
        } else {
            ctx.ctx.i_compare_not_equal(curr_value, ex_value)
        };

        set_rs(ctx, store_failed);

        ctx.ctx.mark_label(lbl_exit, BasicBlockFrequency::Default);
    } else {
        emit_write_int_aligned(ctx, address, value, size);
    }
}

/// Clear the exclusive monitor.
pub fn emit_clear_exclusive(ctx: &mut ArmEmitterContext) {
    let arg0 = ctx.ctx.load_argument(OperandType::I64, 0);

    let ex_addr_ptr = {
        let off = ctx.ctx.const_i64(exclusive_address_offset());
        ctx.ctx.add(arg0, off)
    };

    // Store ULONG.MaxValue to force any exclusive address checks to fail.
    let max_val = ctx.ctx.const_i64(-1i64);
    ctx.ctx.store(ex_addr_ptr, max_val);
}

/// Emit a barrier for orderings the host already guarantees in hardware.
///
/// Under x86-64 TSO, only a Store-Load pair can be reordered. Load-acquire and
/// the Load/Store-only `DMB` variants never order one, so they need no `MFENCE`.
/// They still need a marker in the IR: guest accesses are plain Cranelift loads
/// and stores, which `AliasAnalysis` would otherwise merge or forward across the
/// barrier (`ldr y; ldar x; ldr y` reusing the stale `y`).
///
/// Callers must use a full barrier instead on weakly-ordered hosts.
pub fn emit_compiler_barrier(ctx: &mut ArmEmitterContext) {
    ctx.ctx.compiler_barrier();
}

// =========================================================================
// Private helpers
// =========================================================================

const fn get_exclusive_address_mask() -> i64 {
    !((4i64 << ERG_SIZE_LOG2) - 1)
}
