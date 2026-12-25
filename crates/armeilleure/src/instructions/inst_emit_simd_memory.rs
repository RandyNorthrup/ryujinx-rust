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
use crate::intermediate_repr::{Intrinsic, OperandId, OperandType};
use crate::state::RegisterAlias;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::{get_int_or_sp, get_int_or_zr, get_vec, set_int_or_sp};
// Every load/store must go through the host-mapped pointer translation
// (`memory_base + guest_va`); the element-wise structure emitters share the exact
// primitives the scalar `LDR`/`STR` SIMD path uses.
use super::inst_emit_memory_helper::{emit_host_mapped_pointer, emit_load_simd, emit_store_simd};
use super::inst_emit_simd_helper::x86_get_elements;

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

    // `LD1`/`ST1` and `LD2`/`ST2` move whole registers. Every register is fully
    // overwritten (or read) by the same contiguous bytes as element by element.
    if s_elems <= 2 {
        let is_q = register_size == RegisterSize::Simd128;
        let regs = if s_elems == 1 {
            emit_mem_ms_whole_registers(ctx, is_load, rn, rt, reps, is_q);
            reps
        } else {
            if is_load {
                emit_ld2_ms(ctx, rn, rt, size, is_q);
            } else {
                emit_st2_ms(ctx, rn, rt, size, is_q);
            }
            2
        };
        if wback {
            emit_simd_mem_wback(ctx, i64::from(regs * bytes_count));
        }
        return;
    }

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

/// Host pointer to `[Xn|SP + offset]`.
fn emit_offset_pointer(ctx: &mut ArmEmitterContext, rn: u32, offset: i64) -> OperandId {
    let n = get_int_or_sp(ctx, rn as i32);
    let offset = ctx.ctx.const_i64(offset);
    let address = ctx.ctx.add(n, offset);
    emit_host_mapped_pointer(ctx, address)
}

/// `LD1`/`ST1` (multiple structures) of `reps` consecutive registers: one 128-bit
/// or 64-bit access per register. The guest is little-endian, so register bytes
/// are in memory order whatever the element size.
fn emit_mem_ms_whole_registers(
    ctx: &mut ArmEmitterContext,
    is_load: bool,
    rn: u32,
    rt: u32,
    reps: u32,
    is_q: bool,
) {
    let bytes = if is_q { 16 } else { 8 };
    for rep in 0..reps {
        let pointer = emit_offset_pointer(ctx, rn, i64::from(rep * bytes));
        let t = get_vec(ctx, ((rt + rep) & 0x1f) as i32);
        match (is_load, is_q) {
            (true, true) => {
                let value = ctx.ctx.load(OperandType::V128, pointer);
                ctx.ctx.copy_to(t, value);
            }
            (true, false) => {
                // Zeroes the upper half of the register.
                let value = ctx.ctx.load(OperandType::I64, pointer);
                let value = ctx.ctx.vector_create_scalar(value);
                ctx.ctx.copy_to(t, value);
            }
            (false, true) => ctx.ctx.store(pointer, t),
            (false, false) => {
                let value = ctx.ctx.vector_extract(OperandType::FP64, t, 0);
                ctx.ctx.store(pointer, value);
            }
        }
    }
}

/// `PSHUFB` control that gathers the even-numbered 8-bit (`size == 0`) or 16-bit
/// (`size == 1`) elements into the low half and the odd-numbered into the high.
fn emit_even_odd_shuffle(ctx: &mut ArmEmitterContext, size: u32) -> OperandId {
    let (odd, even) = if size == 0 {
        (0x0F0D_0B09_0705_0301, 0x0E0C_0A08_0604_0200)
    } else {
        (0x0F0E_0B0A_0706_0302, 0x0D0C_0908_0504_0100)
    };
    x86_get_elements(ctx, odd, even)
}

/// `LD2` (multiple structures): load both registers' bytes, then deinterleave.
fn emit_ld2_ms(ctx: &mut ArmEmitterContext, rn: u32, rt: u32, size: u32, is_q: bool) {
    let pointer = emit_offset_pointer(ctx, rn, 0);
    let first = ctx.ctx.load(OperandType::V128, pointer);

    let (even, odd) = if is_q {
        let pointer = emit_offset_pointer(ctx, rn, 16);
        let second = ctx.ctx.load(OperandType::V128, pointer);
        if size == 2 {
            // Lanes 0 and 2 of each source, then lanes 1 and 3.
            let even_lanes = ctx.ctx.const_i32(0b10_00_10_00);
            let odd_lanes = ctx.ctx.const_i32(0b11_01_11_01);
            (
                ctx.ctx
                    .add_intrinsic(Intrinsic::X86_SHUFPS, &[first, second, even_lanes]),
                ctx.ctx
                    .add_intrinsic(Intrinsic::X86_SHUFPS, &[first, second, odd_lanes]),
            )
        } else {
            let (first, second) = if size == 3 {
                (first, second)
            } else {
                let control = emit_even_odd_shuffle(ctx, size);
                (
                    ctx.ctx
                        .add_intrinsic(Intrinsic::X86_PSHUFB, &[first, control]),
                    ctx.ctx
                        .add_intrinsic(Intrinsic::X86_PSHUFB, &[second, control]),
                )
            };
            (
                ctx.ctx
                    .add_intrinsic(Intrinsic::X86_PUNPCKLQDQ, &[first, second]),
                ctx.ctx
                    .add_intrinsic(Intrinsic::X86_PUNPCKHQDQ, &[first, second]),
            )
        }
    } else {
        // Both 64-bit registers came from the one load (`size == 3` is reserved).
        let split = if size == 2 {
            let lanes = ctx.ctx.const_i32(0b11_01_10_00);
            ctx.ctx
                .add_intrinsic(Intrinsic::X86_SHUFPS, &[first, first, lanes])
        } else {
            let control = emit_even_odd_shuffle(ctx, size);
            ctx.ctx
                .add_intrinsic(Intrinsic::X86_PSHUFB, &[first, control])
        };
        let half_bytes = ctx.ctx.const_i32(8);
        (
            ctx.ctx.vector_zero_upper64(split),
            ctx.ctx
                .add_intrinsic(Intrinsic::X86_PSRLDQ, &[split, half_bytes]),
        )
    };

    let t = get_vec(ctx, rt as i32);
    ctx.ctx.copy_to(t, even);
    let t2 = get_vec(ctx, ((rt + 1) & 0x1f) as i32);
    ctx.ctx.copy_to(t2, odd);
}

/// `ST2` (multiple structures): interleave both registers, then store the bytes.
fn emit_st2_ms(ctx: &mut ArmEmitterContext, rn: u32, rt: u32, size: u32, is_q: bool) {
    let (unpack_low, unpack_high) = match size {
        0 => (Intrinsic::X86_PUNPCKLBW, Intrinsic::X86_PUNPCKHBW),
        1 => (Intrinsic::X86_PUNPCKLWD, Intrinsic::X86_PUNPCKHWD),
        2 => (Intrinsic::X86_PUNPCKLDQ, Intrinsic::X86_PUNPCKHDQ),
        _ => (Intrinsic::X86_PUNPCKLQDQ, Intrinsic::X86_PUNPCKHQDQ),
    };
    let t = get_vec(ctx, rt as i32);
    let t2 = get_vec(ctx, ((rt + 1) & 0x1f) as i32);

    let low = ctx.ctx.add_intrinsic(unpack_low, &[t, t2]);
    let pointer = emit_offset_pointer(ctx, rn, 0);
    ctx.ctx.store(pointer, low);

    // Two 64-bit registers interleave into the 16 bytes stored above.
    if is_q {
        let high = ctx.ctx.add_intrinsic(unpack_high, &[t, t2]);
        let pointer = emit_offset_pointer(ctx, rn, 16);
        ctx.ctx.store(pointer, high);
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
