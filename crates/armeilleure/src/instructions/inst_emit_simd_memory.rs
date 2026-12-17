// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SIMD memory instruction emitters (A64).
//!
//! Mirrors the C# `InstEmitSimdMemory` class.
//! Covers LD1-LD4 / ST1-ST4 multi-structure and single-structure forms.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use crate::decoders::{OpCode, RegisterSize};
use crate::state::RegisterAlias;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::{get_int_or_sp, get_int_or_zr, get_vec, set_int_or_sp};
// The element load/store primitives must go through the host-mapped pointer
// translation (`memory_base + guest_va`); the structure-load emitters share the
// exact primitives the scalar `LDR`/`STR` SIMD path uses.
use super::inst_emit_memory_helper::{emit_load_simd, emit_store_simd};

// =========================================================================
// Public entry points
// =========================================================================

/// `LD1`/`LD2`/`LD3`/`LD4` (multiple structures): load `reps * s_elems` vectors.
pub fn emit_ld_vms(ctx: &mut ArmEmitterContext) {
    emit_simd_mem_ms(ctx, true);
}

/// `LD1`/`LD2`/`LD3`/`LD4` (single structure / replicate): load one element into
/// a lane of each of `s_elems` vectors (or replicate it across all lanes).
pub fn emit_ld_vss(ctx: &mut ArmEmitterContext) {
    emit_simd_mem_ss(ctx, true);
}

/// `ST1`/`ST2`/`ST3`/`ST4` (multiple structures): store `reps * s_elems` vectors.
pub fn emit_st_vms(ctx: &mut ArmEmitterContext) {
    emit_simd_mem_ms(ctx, false);
}

/// `ST1`/`ST2`/`ST3`/`ST4` (single structure): store one element from a lane of
/// each of `s_elems` vectors.
pub fn emit_st_vss(ctx: &mut ArmEmitterContext) {
    emit_simd_mem_ss(ctx, false);
}

// =========================================================================
// Multi-structure (LD1..4 / ST1..4 multiple)
// =========================================================================

fn emit_simd_mem_ms(ctx: &mut ArmEmitterContext, is_load: bool) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();

    let (rn, rt, size, reps, s_elems, wback, register_size, bytes_count) = match op {
        OpCode::SimdMemMs(v) => (
            v.simd.rn,
            v.simd.rd,
            v.simd.size,
            v.reps,
            v.s_elems,
            v.wback,
            op.register_size(),
            op.get_bytes_count(),
        ),
        _ => panic!("emit_simd_mem_ms: expected SimdMemMs"),
    };

    let elems = bytes_count >> size;

    let n = get_int_or_sp(ctx, rn as i32);

    let mut offset: i64 = 0;

    for rep in 0..reps {
        for elem in 0..elems {
            for s_elem in 0..s_elems {
                let rtt = ((rt + rep + s_elem) & 0x1f) as i32;

                let tt = get_vec(ctx, rtt);

                let off_const = ctx.ctx.const_i64(offset);
                let address = ctx.ctx.add(n, off_const);

                if is_load {
                    emit_load_simd(ctx, address, tt, rtt, elem as i32, size as i32);

                    if register_size == RegisterSize::Simd64 && elem == elems - 1 {
                        let tt = get_vec(ctx, rtt);
                        let zeroed = ctx.ctx.vector_zero_upper64(tt);
                        ctx.ctx.copy_to(tt, zeroed);
                    }
                } else {
                    emit_store_simd(ctx, address, rtt, elem as i32, size as i32);
                }

                offset += 1 << size;
            }
        }
    }

    if wback {
        emit_simd_mem_wback(ctx, offset);
    }
}

// =========================================================================
// Single-structure (LD1..4 / ST1..4 single element)
// =========================================================================

fn emit_simd_mem_ss(ctx: &mut ArmEmitterContext, is_load: bool) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();

    let (rn, rt, size, s_elems, wback, replicate, register_size, bytes_count, index) = match op {
        OpCode::SimdMemSs(v) => (
            v.simd.rn,
            v.simd.rd,
            v.simd.size,
            v.s_elems,
            v.wback,
            v.replicate,
            op.register_size(),
            op.get_bytes_count(),
            v.index,
        ),
        _ => panic!("emit_simd_mem_ss: expected SimdMemSs"),
    };

    let n = get_int_or_sp(ctx, rn as i32);

    let mut offset: i64 = 0;

    if replicate {
        // Only loads use the replicate mode.
        debug_assert!(is_load, "Replicate mode is not valid for stores.");

        let elems = bytes_count >> size;

        for s_elem in 0..s_elems {
            let r = ((rt + s_elem) & 0x1f) as i32;

            let t = get_vec(ctx, r);

            let off_const = ctx.ctx.const_i64(offset);
            let address = ctx.ctx.add(n, off_const);

            for idx in 0..elems {
                emit_load_simd(ctx, address, t, r, idx as i32, size as i32);
            }

            if register_size == RegisterSize::Simd64 {
                let t = get_vec(ctx, r);
                let zeroed = ctx.ctx.vector_zero_upper64(t);
                ctx.ctx.copy_to(t, zeroed);
            }

            offset += 1 << size;
        }
    } else {
        for s_elem in 0..s_elems {
            let r = ((rt + s_elem) & 0x1f) as i32;

            let t = get_vec(ctx, r);

            let off_const = ctx.ctx.const_i64(offset);
            let address = ctx.ctx.add(n, off_const);

            if is_load {
                emit_load_simd(ctx, address, t, r, index as i32, size as i32);
            } else {
                emit_store_simd(ctx, address, r, index as i32, size as i32);
            }

            offset += 1 << size;
        }
    }

    if wback {
        emit_simd_mem_wback(ctx, offset);
    }
}

// =========================================================================
// Writeback helper
// =========================================================================

fn emit_simd_mem_wback(ctx: &mut ArmEmitterContext, offset: i64) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();

    // Both SimdMemMs and SimdMemSs share rm and rn through the simd field.
    let (rn, rm) = match op {
        OpCode::SimdMemMs(v) => (v.simd.rn, v.rm),
        OpCode::SimdMemSs(v) => (v.simd.rn, v.rm),
        _ => panic!("emit_simd_mem_wback: expected SimdMemMs or SimdMemSs"),
    };

    let n = get_int_or_sp(ctx, rn as i32);

    let m = if rm as i32 == RegisterAlias::ZR {
        ctx.ctx.const_i64(offset)
    } else {
        get_int_or_zr(ctx, rm as i32)
    };

    let result = ctx.ctx.add(n, m);
    set_int_or_sp(ctx, rn as i32, result);
}
