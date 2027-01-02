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
use super::inst_emit_simd_helper::{emit_splat_element, x86_get_elements};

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

    // All of these move whole registers. Every register is fully overwritten (or
    // read) by the same contiguous bytes as element by element.
    let is_q = register_size == RegisterSize::Simd128;
    match (s_elems, is_load) {
        (1, _) => emit_mem_ms_whole_registers(ctx, is_load, rn, rt, reps, is_q),
        (2, true) => emit_ld2_ms(ctx, rn, rt, size, is_q),
        (2, false) => emit_st2_ms(ctx, rn, rt, size, is_q),
        (3, true) => emit_ld3_ms(ctx, rn, rt, size, is_q),
        (3, false) => emit_st3_ms(ctx, rn, rt, size, is_q),
        (_, true) => emit_ld4_ms(ctx, rn, rt, size, is_q),
        (_, false) => emit_st4_ms(ctx, rn, rt, size, is_q),
    }

    if wback {
        emit_simd_mem_wback(ctx, i64::from(reps * s_elems * bytes_count));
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

/// Instructions that interleave the low and the high halves of two vectors.
const fn unpack_instructions(size: u32) -> (Intrinsic, Intrinsic) {
    match size {
        0 => (Intrinsic::X86_PUNPCKLBW, Intrinsic::X86_PUNPCKHBW),
        1 => (Intrinsic::X86_PUNPCKLWD, Intrinsic::X86_PUNPCKHWD),
        2 => (Intrinsic::X86_PUNPCKLDQ, Intrinsic::X86_PUNPCKHDQ),
        _ => (Intrinsic::X86_PUNPCKLQDQ, Intrinsic::X86_PUNPCKHQDQ),
    }
}

/// `ST2` (multiple structures): interleave both registers, then store the bytes.
fn emit_st2_ms(ctx: &mut ArmEmitterContext, rn: u32, rt: u32, size: u32, is_q: bool) {
    let (unpack_low, unpack_high) = unpack_instructions(size);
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

/// The bytes of a vector constant as the `(high, low)` pair `x86_get_elements`
/// takes.
const fn vector_constant(bytes: [u8; 16]) -> (i64, i64) {
    let value = u128::from_le_bytes(bytes);
    ((value >> 64) as i64, value as i64)
}

/// `PSHUFB` control that moves element `i * step` (modulo the element count) to
/// element `i`, and the mask of the elements `i` with `i % 3 == class`.
const fn ld3_st3_constants(size: u32, step: usize, class: usize) -> ([u8; 16], [u8; 16]) {
    let elem_bytes = 1usize << size;
    let mut control = [0; 16];
    let mut mask = [0; 16];
    let mut i = 0;
    while i < 16 {
        let elem = i / elem_bytes;
        control[i] = ((elem * step * elem_bytes) % 16 + i % elem_bytes) as u8;
        if elem % 3 == class {
            mask[i] = 0xFF;
        }
        i += 1;
    }
    (control, mask)
}

/// Combine three vectors, the elements `i` coming from `sources[i % 3]`. A
/// missing source leaves those elements unspecified.
fn emit_select_every_third(
    ctx: &mut ArmEmitterContext,
    size: u32,
    sources: [Option<OperandId>; 3],
) -> OperandId {
    let mut res = None;
    for (class, source) in sources.into_iter().enumerate() {
        let Some(source) = source else { continue };
        res = Some(match res {
            None => source,
            Some(others) => {
                let (high, low) = vector_constant(ld3_st3_constants(size, 1, class).1);
                let mask = x86_get_elements(ctx, high, low);
                let source = ctx.ctx.add_intrinsic(Intrinsic::X86_PAND, &[mask, source]);
                let others = ctx.ctx.add_intrinsic(Intrinsic::X86_PANDN, &[mask, others]);
                ctx.ctx.add_intrinsic(Intrinsic::X86_POR, &[source, others])
            }
        });
    }
    res.expect("at least one source")
}

/// Rotate `vector` right by `bytes`, so that byte `bytes` becomes byte 0.
fn emit_rotate_bytes(ctx: &mut ArmEmitterContext, vector: OperandId, bytes: u32) -> OperandId {
    if bytes == 0 {
        return vector;
    }
    let count = ctx.ctx.const_i32(bytes as i32);
    ctx.ctx
        .add_intrinsic(Intrinsic::X86_PALIGNR, &[vector, vector, count])
}

/// `SHUFPD`: lane `low` of `a`, then lane `high` of `b`.
fn emit_select_doublewords(
    ctx: &mut ArmEmitterContext,
    (a, low): (OperandId, i32),
    (b, high): (OperandId, i32),
) -> OperandId {
    let lanes = ctx.ctx.const_i32(low | high << 1);
    ctx.ctx.add_intrinsic(Intrinsic::X86_SHUFPD, &[a, b, lanes])
}

/// `LD3` (multiple structures).
///
/// Element `i` of register `r` is element `3 * i + r` in memory. Three and the
/// number of elements in a vector are coprime, so the elements of one register
/// have distinct positions in the vectors they are loaded in. That allows
/// merging those vectors first and putting the elements in order with a single
/// shuffle.
fn emit_ld3_ms(ctx: &mut ArmEmitterContext, rn: u32, rt: u32, size: u32, is_q: bool) {
    let pointer = emit_offset_pointer(ctx, rn, 0);
    let first = ctx.ctx.load(OperandType::V128, pointer);
    let pointer = emit_offset_pointer(ctx, rn, 16);
    let (second, third) = if is_q {
        let second = ctx.ctx.load(OperandType::V128, pointer);
        let pointer = emit_offset_pointer(ctx, rn, 32);
        (second, Some(ctx.ctx.load(OperandType::V128, pointer)))
    } else {
        let second = ctx.ctx.load(OperandType::I64, pointer);
        (ctx.ctx.vector_create_scalar(second), None)
    };

    let res = if let (3, Some(third)) = (size, third) {
        [
            emit_select_doublewords(ctx, (first, 0), (second, 1)),
            emit_select_doublewords(ctx, (first, 1), (third, 0)),
            emit_select_doublewords(ctx, (second, 0), (third, 1)),
        ]
    } else {
        let loads = [Some(first), Some(second), third];
        let (high, low) = vector_constant(ld3_st3_constants(size, 3, 0).0);
        let control = x86_get_elements(ctx, high, low);
        let elems = 16 >> size;
        [0, 1, 2].map(|r: u32| {
            // Position `p` of load `j` is for register `(j * elems + p) % 3`.
            // (`elems` is its own inverse modulo 3.)
            let sources = [0, 1, 2].map(|class| loads[((r + 3 - class) * elems % 3) as usize]);
            let merged = emit_select_every_third(ctx, size, sources);
            let merged = emit_rotate_bytes(ctx, merged, r << size);
            let res = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_PSHUFB, &[merged, control]);
            if is_q {
                res
            } else {
                ctx.ctx.vector_zero_upper64(res)
            }
        })
    };

    for (r, res) in (0..).zip(res) {
        let t = get_vec(ctx, ((rt + r) & 0x1f) as i32);
        ctx.ctx.copy_to(t, res);
    }
}

/// `ST3` (multiple structures): the steps of [`emit_ld3_ms`] in reverse.
fn emit_st3_ms(ctx: &mut ArmEmitterContext, rn: u32, rt: u32, size: u32, is_q: bool) {
    let t = [0, 1, 2].map(|r| get_vec(ctx, ((rt + r) & 0x1f) as i32));

    let stores = if size == 3 {
        [
            emit_select_doublewords(ctx, (t[0], 0), (t[1], 0)),
            emit_select_doublewords(ctx, (t[2], 0), (t[0], 1)),
            emit_select_doublewords(ctx, (t[1], 1), (t[2], 1)),
        ]
    } else {
        // Eleven is the inverse of three modulo 16, 8 and 4.
        let (high, low) = vector_constant(ld3_st3_constants(size, 11, 0).0);
        let control = x86_get_elements(ctx, high, low);
        let spread = [0, 1, 2].map(|r: u32| {
            let spread = ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_PSHUFB, &[t[r as usize], control]);
            emit_rotate_bytes(ctx, spread, (16 - (r << size)) % 16)
        });
        let elems = 16 >> size;
        [0, 1, 2].map(|j| {
            let sources = [0, 1, 2].map(|class| Some(spread[(j * elems + class) % 3]));
            emit_select_every_third(ctx, size, sources)
        })
    };

    let pointer = emit_offset_pointer(ctx, rn, 0);
    ctx.ctx.store(pointer, stores[0]);
    let pointer = emit_offset_pointer(ctx, rn, 16);
    if is_q {
        ctx.ctx.store(pointer, stores[1]);
        let pointer = emit_offset_pointer(ctx, rn, 32);
        ctx.ctx.store(pointer, stores[2]);
    } else {
        let value = ctx.ctx.vector_extract(OperandType::FP64, stores[1], 0);
        ctx.ctx.store(pointer, value);
    }
}

/// `LD4` (multiple structures): load all registers' bytes, then transpose.
fn emit_ld4_ms(ctx: &mut ArmEmitterContext, rn: u32, rt: u32, size: u32, is_q: bool) {
    // Within each load, gather the elements of each register in one 32-bit lane.
    let gather = match size {
        0 => Some((0x0F0B_0703_0E0A_0602, 0x0D09_0501_0C08_0400)),
        1 => Some((0x0F0E_0706_0D0C_0504, 0x0B0A_0302_0908_0100)),
        _ => None,
    };
    let gather = gather.map(|(high, low)| x86_get_elements(ctx, high, low));
    let load = |ctx: &mut ArmEmitterContext, offset| {
        let pointer = emit_offset_pointer(ctx, rn, offset);
        let value = ctx.ctx.load(OperandType::V128, pointer);
        match gather {
            Some(control) => ctx
                .ctx
                .add_intrinsic(Intrinsic::X86_PSHUFB, &[value, control]),
            None => value,
        }
    };

    let first = load(ctx, 0);
    let second = load(ctx, 16);
    let res = if is_q {
        let third = load(ctx, 32);
        let fourth = load(ctx, 48);
        // `size == 3`: the loads hold registers 0 and 1, or 2 and 3.
        // Otherwise the first unpacking gives halves of registers 0 and 1 (low)
        // or 2 and 3 (high).
        let (low, high) = if size == 3 {
            ([first, third], [second, fourth])
        } else {
            let (unpack_low, unpack_high) = unpack_instructions(2);
            let mut unpack = |inst| {
                [
                    ctx.ctx.add_intrinsic(inst, &[first, second]),
                    ctx.ctx.add_intrinsic(inst, &[third, fourth]),
                ]
            };
            (unpack(unpack_low), unpack(unpack_high))
        };
        let (unpack_low, unpack_high) = unpack_instructions(3);
        [
            ctx.ctx.add_intrinsic(unpack_low, &low),
            ctx.ctx.add_intrinsic(unpack_high, &low),
            ctx.ctx.add_intrinsic(unpack_low, &high),
            ctx.ctx.add_intrinsic(unpack_high, &high),
        ]
    } else {
        let (unpack_low, unpack_high) = unpack_instructions(2);
        let low = ctx.ctx.add_intrinsic(unpack_low, &[first, second]);
        let high = ctx.ctx.add_intrinsic(unpack_high, &[first, second]);
        let half_bytes = ctx.ctx.const_i32(8);
        let mut upper = |vector| {
            ctx.ctx
                .add_intrinsic(Intrinsic::X86_PSRLDQ, &[vector, half_bytes])
        };
        let (second, fourth) = (upper(low), upper(high));
        [
            ctx.ctx.vector_zero_upper64(low),
            second,
            ctx.ctx.vector_zero_upper64(high),
            fourth,
        ]
    };

    for (r, res) in (0..).zip(res) {
        let t = get_vec(ctx, ((rt + r) & 0x1f) as i32);
        ctx.ctx.copy_to(t, res);
    }
}

/// `ST4` (multiple structures): interleave registers 0 and 2, and 1 and 3, then
/// the results with each other.
fn emit_st4_ms(ctx: &mut ArmEmitterContext, rn: u32, rt: u32, size: u32, is_q: bool) {
    let (unpack_low, unpack_high) = unpack_instructions(size);
    let t = [0, 1, 2, 3].map(|r| get_vec(ctx, ((rt + r) & 0x1f) as i32));

    let mut offset = 0;
    for unpack in [unpack_low, unpack_high] {
        let even = ctx.ctx.add_intrinsic(unpack, &[t[0], t[2]]);
        let odd = ctx.ctx.add_intrinsic(unpack, &[t[1], t[3]]);
        for unpack in [unpack_low, unpack_high] {
            let value = ctx.ctx.add_intrinsic(unpack, &[even, odd]);
            let pointer = emit_offset_pointer(ctx, rn, offset);
            ctx.ctx.store(pointer, value);
            offset += 16;
        }
        // The low halves are all there is of four 64-bit registers.
        if !is_q {
            break;
        }
    }
}

// =========================================================================
// Single-structure (LD1..4 / ST1..4 single element)
// =========================================================================

fn emit_simd_mem_ss(ctx: &mut ArmEmitterContext, is_load: bool) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = curr.as_a64();

    let (rn, rt, size, s_elems, wback, replicate, register_size, index) = match op {
        OpCode::SimdMemSs(v) => (
            v.simd.rn,
            v.simd.rd,
            v.simd.size,
            v.s_elems,
            v.wback,
            v.replicate,
            op.register_size(),
            v.index,
        ),
        _ => panic!("emit_simd_mem_ss: expected SimdMemSs"),
    };

    let n = get_int_or_sp(ctx, rn as i32);

    let mut offset: i64 = 0;

    if replicate {
        // Only loads use the replicate mode.
        debug_assert!(is_load, "Replicate mode is not valid for stores.");

        let is_q = register_size == RegisterSize::Simd128;

        for s_elem in 0..s_elems {
            let pointer = emit_offset_pointer(ctx, rn, offset);
            let value = emit_load_replicated(ctx, pointer, size, is_q);
            let t = get_vec(ctx, ((rt + s_elem) & 0x1f) as i32);
            ctx.ctx.copy_to(t, value);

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

/// Load one element and copy it to every lane of a vector.
fn emit_load_replicated(
    ctx: &mut ArmEmitterContext,
    pointer: OperandId,
    size: u32,
    is_q: bool,
) -> OperandId {
    let value = match size {
        0 => ctx.ctx.load8(pointer),
        1 => ctx.ctx.load16(pointer),
        2 => ctx.ctx.load(OperandType::I32, pointer),
        _ => ctx.ctx.load(OperandType::I64, pointer),
    };
    let value = ctx.ctx.vector_create_scalar(value);
    let value = match size {
        0 => {
            let control = ctx.ctx.vector_zero();
            ctx.ctx
                .add_intrinsic(Intrinsic::X86_PSHUFB, &[value, control])
        }
        1 | 2 => emit_splat_element(ctx, value, 0, size),
        // The upper half is zero already, as `.1D` needs it.
        _ if !is_q => return value,
        _ => ctx
            .ctx
            .add_intrinsic(Intrinsic::X86_PUNPCKLQDQ, &[value, value]),
    };
    if is_q {
        value
    } else {
        ctx.ctx.vector_zero_upper64(value)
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
