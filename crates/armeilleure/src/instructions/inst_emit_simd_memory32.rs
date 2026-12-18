// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SIMD memory instruction emitters (A32).
//!
//! Mirrors the C# `InstEmit32` partial class for VLD1-4, VST1-4,
//! VLDM, VSTM, VLDR, VSTR.

#![allow(
    dead_code,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use crate::decoders::OpCode32Simd;
use crate::intermediate_repr::BasicBlockFrequency;
use crate::state::PState;
use crate::translation::ArmEmitterContext;

use super::inst_emit_helper::{get_flag, get_int_a32, get_vec_a32, set_int_a32};
use super::inst_emit_memory_helper::{emit_load_simd, emit_store_simd, get_mem_m};

const WORD_SIZE_LOG2: i32 = 2;
const DWORD_SIZE_LOG2: i32 = 3;

// =========================================================================
// Public entry points -- VLDn / VSTn
// =========================================================================

pub fn emit_vld1(ctx: &mut ArmEmitterContext) {
    emit_v_store_or_load_n(ctx, 1, true);
}

pub fn emit_vld2(ctx: &mut ArmEmitterContext) {
    emit_v_store_or_load_n(ctx, 2, true);
}

pub fn emit_vld3(ctx: &mut ArmEmitterContext) {
    emit_v_store_or_load_n(ctx, 3, true);
}

pub fn emit_vld4(ctx: &mut ArmEmitterContext) {
    emit_v_store_or_load_n(ctx, 4, true);
}

pub fn emit_vst1(ctx: &mut ArmEmitterContext) {
    emit_v_store_or_load_n(ctx, 1, false);
}

pub fn emit_vst2(ctx: &mut ArmEmitterContext) {
    emit_v_store_or_load_n(ctx, 2, false);
}

pub fn emit_vst3(ctx: &mut ArmEmitterContext) {
    emit_v_store_or_load_n(ctx, 3, false);
}

pub fn emit_vst4(ctx: &mut ArmEmitterContext) {
    emit_v_store_or_load_n(ctx, 4, false);
}

// =========================================================================
// Public entry points -- VLDM / VSTM / VLDR / VSTR
// =========================================================================

pub fn emit_vldm(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a32_simd() {
        OpCode32Simd::SimdMemMult(v) => v,
        _ => panic!("emit_vldm: expected SimdMemMult opcode"),
    };

    let n = super::inst_emit_helper::get_int_a32_aligned_pc(ctx, op.rn as i32);
    let n = ctx.ctx.copy(n);

    let off = ctx.ctx.const_i32(op.offset);
    let base_address = ctx.ctx.add(n, off);

    let write_back = op.post_offset != 0;
    if write_back {
        let post = ctx.ctx.const_i32(op.post_offset);
        let new_n = ctx.ctx.add(n, post);
        set_int_a32(ctx, op.rn as i32, new_n);
    }

    let range = op.register_range as i32;
    let base_s_reg = if op.double_width {
        (op.vd << 1) as i32
    } else {
        op.vd as i32
    };
    let byte_size = 4i32;
    let mut offset = 0i32;

    for s_reg in base_s_reg..(base_s_reg + range) {
        let off_op = ctx.ctx.const_i32(offset);
        let address = ctx.ctx.add(base_address, off_op);
        let vec = get_vec_a32(ctx, s_reg >> 2);
        emit_load_simd(ctx, address, vec, s_reg >> 2, s_reg & 3, WORD_SIZE_LOG2);
        offset += byte_size;
    }
}

pub fn emit_vstm(ctx: &mut ArmEmitterContext) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a32_simd() {
        OpCode32Simd::SimdMemMult(v) => v,
        _ => panic!("emit_vstm: expected SimdMemMult opcode"),
    };

    let n = super::inst_emit_helper::get_int_a32_aligned_pc(ctx, op.rn as i32);
    let n = ctx.ctx.copy(n);

    let off = ctx.ctx.const_i32(op.offset);
    let base_address = ctx.ctx.add(n, off);

    let write_back = op.post_offset != 0;
    if write_back {
        let post = ctx.ctx.const_i32(op.post_offset);
        let new_n = ctx.ctx.add(n, post);
        set_int_a32(ctx, op.rn as i32, new_n);
    }

    let range = op.register_range as i32;
    let base_s_reg = if op.double_width {
        (op.vd << 1) as i32
    } else {
        op.vd as i32
    };
    let byte_size = 4i32;
    let mut offset = 0i32;

    for s_reg in base_s_reg..(base_s_reg + range) {
        let off_op = ctx.ctx.const_i32(offset);
        let address = ctx.ctx.add(base_address, off_op);
        emit_store_simd(ctx, address, s_reg >> 2, s_reg & 3, WORD_SIZE_LOG2);
        offset += byte_size;
    }
}

pub fn emit_vldr(ctx: &mut ArmEmitterContext) {
    emit_v_load_or_store(ctx, true);
}

pub fn emit_vstr(ctx: &mut ArmEmitterContext) {
    emit_v_load_or_store(ctx, false);
}

// =========================================================================
// Core VLDn / VSTn dispatcher
// =========================================================================

fn emit_v_store_or_load_n(ctx: &mut ArmEmitterContext, count: i32, load: bool) {
    let curr = ctx.curr_op.expect("no current opcode");

    match curr.as_a32_simd() {
        OpCode32Simd::SimdMemSingle(op) => {
            let e_bytes = 1i32 << op.size;

            let n = super::inst_emit_helper::get_int_a32_aligned_pc(ctx, op.rn as i32);
            let n = ctx.ctx.copy(n);

            // NOTE: Check alignment (M2.8+).
            let mut offset = 0i32;
            let mut d = op.vd as i32;

            for _ in 0..count {
                let off_op = ctx.ctx.const_i32(offset);
                let address = ctx.ctx.add(n, off_op);

                if e_bytes == 8 {
                    if load {
                        emit_d_vector_load(ctx, address, d);
                    } else {
                        emit_d_vector_store(ctx, address, d);
                    }
                } else {
                    let index = ((d & 1) << (3 - op.size as i32)) + op.index as i32;
                    if load {
                        if op.replicate {
                            let regs = if count > 1 { 1 } else { op.increment as i32 };
                            for reg in 0..regs {
                                let dreg = reg + d;
                                let mut r_index = (dreg & 1) << (3 - op.size as i32);
                                let limit = r_index + (1 << (3 - op.size as i32));
                                while r_index < limit {
                                    let vec = get_vec_a32(ctx, dreg >> 1);
                                    emit_load_simd(
                                        ctx,
                                        address,
                                        vec,
                                        dreg >> 1,
                                        r_index,
                                        op.size as i32,
                                    );
                                    r_index += 1;
                                }
                            }
                        } else {
                            let vec = get_vec_a32(ctx, d >> 1);
                            emit_load_simd(ctx, address, vec, d >> 1, index, op.size as i32);
                        }
                    } else {
                        emit_store_simd(ctx, address, d >> 1, index, op.size as i32);
                    }
                }

                offset += e_bytes;
                d += op.increment as i32;
            }

            if op.w_back {
                if op.register_index {
                    let m = get_int_a32(ctx, op.rm as i32);
                    let new_n = ctx.ctx.add(n, m);
                    set_int_a32(ctx, op.rn as i32, new_n);
                } else {
                    let wb_off = ctx.ctx.const_i32(count * e_bytes);
                    let new_n = ctx.ctx.add(n, wb_off);
                    set_int_a32(ctx, op.rn as i32, new_n);
                }
            }
        }

        OpCode32Simd::SimdMemPair(op) => {
            let increment = if count > 1 { op.increment as i32 } else { 1 };
            let e_bytes = 1i32 << op.size;
            let elems = 8i32 >> op.size;

            let n = super::inst_emit_helper::get_int_a32_aligned_pc(ctx, op.rn as i32);
            let n = ctx.ctx.copy(n);

            let mut offset = 0i32;
            let d = op.vd as i32;

            for reg in 0..op.regs as i32 {
                for elem in 0..elems {
                    let mut elem_d = d + reg;
                    for _ in 0..count {
                        let off_op = ctx.ctx.const_i32(offset);
                        let address = ctx.ctx.add(n, off_op);
                        let index = ((elem_d & 1) << (3 - op.size as i32)) + elem;

                        if e_bytes == 8 {
                            if load {
                                emit_d_vector_load(ctx, address, elem_d);
                            } else {
                                emit_d_vector_store(ctx, address, elem_d);
                            }
                        } else if load {
                            let vec = get_vec_a32(ctx, elem_d >> 1);
                            emit_load_simd(ctx, address, vec, elem_d >> 1, index, op.size as i32);
                        } else {
                            emit_store_simd(ctx, address, elem_d >> 1, index, op.size as i32);
                        }

                        offset += e_bytes;
                        elem_d += increment;
                    }
                }
            }

            if op.w_back {
                if op.register_index {
                    let m = get_int_a32(ctx, op.rm as i32);
                    let new_n = ctx.ctx.add(n, m);
                    set_int_a32(ctx, op.rn as i32, new_n);
                } else {
                    let wb_off = ctx.ctx.const_i32(count * 8 * op.regs as i32);
                    let new_n = ctx.ctx.add(n, wb_off);
                    set_int_a32(ctx, op.rn as i32, new_n);
                }
            }
        }

        _ => panic!("emit_v_store_or_load_n: unexpected opcode variant"),
    }
}

// =========================================================================
// VLDR / VSTR dispatcher
// =========================================================================

fn emit_v_load_or_store(ctx: &mut ArmEmitterContext, load: bool) {
    let curr = ctx.curr_op.expect("no current opcode");
    let op = match curr.as_a32_simd() {
        OpCode32Simd::SimdMemImm(v) => v,
        _ => panic!("emit_v_load_or_store: expected SimdMemImm opcode"),
    };

    let n = super::inst_emit_helper::get_int_a32_aligned_pc(ctx, op.rn as i32);
    let n = ctx.ctx.copy(n);
    let m = get_mem_m(ctx, false);

    let address = if op.add {
        ctx.ctx.add(n, m)
    } else {
        ctx.ctx.subtract(n, m)
    };

    let size = op.size as i32;

    if load {
        if size == DWORD_SIZE_LOG2 {
            emit_d_vector_load(ctx, address, op.vd as i32);
        } else {
            let vd = op.vd as i32;
            let vec = get_vec_a32(ctx, vd >> 2);
            let elem = (vd & 3) << (2 - size);
            emit_load_simd(ctx, address, vec, vd >> 2, elem, size);
        }
    } else if size == DWORD_SIZE_LOG2 {
        emit_d_vector_store(ctx, address, op.vd as i32);
    } else {
        let vd = op.vd as i32;
        let elem = (vd & 3) << (2 - size);
        emit_store_simd(ctx, address, vd >> 2, elem, size);
    }
}

// =========================================================================
// D-vector load / store with endianness branching
// =========================================================================

fn emit_d_vector_store(
    ctx: &mut ArmEmitterContext,
    address: crate::intermediate_repr::OperandId,
    vec_d: i32,
) {
    let vec_q = vec_d >> 1;
    let vec_s_elem = (vec_d & 1) << 1;

    let lbl_big_endian = ctx.ctx.label();
    let lbl_end = ctx.ctx.label();

    let e_flag = get_flag(ctx, PState::EFlag);
    ctx.ctx
        .branch_if_true(lbl_big_endian, e_flag, BasicBlockFrequency::Cold);

    // Little-endian.
    emit_store_simd(ctx, address, vec_q, vec_s_elem, WORD_SIZE_LOG2);
    let four = ctx.ctx.const_i32(4);
    let addr_plus4 = ctx.ctx.add(address, four);
    emit_store_simd(ctx, addr_plus4, vec_q, vec_s_elem | 1, WORD_SIZE_LOG2);

    ctx.ctx.branch(lbl_end);

    ctx.ctx
        .mark_label(lbl_big_endian, BasicBlockFrequency::Cold);

    // Big-endian (swapped).
    emit_store_simd(ctx, address, vec_q, vec_s_elem | 1, WORD_SIZE_LOG2);
    let four = ctx.ctx.const_i32(4);
    let addr_plus4 = ctx.ctx.add(address, four);
    emit_store_simd(ctx, addr_plus4, vec_q, vec_s_elem, WORD_SIZE_LOG2);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
}

fn emit_d_vector_load(
    ctx: &mut ArmEmitterContext,
    address: crate::intermediate_repr::OperandId,
    vec_d: i32,
) {
    let vec_q = vec_d >> 1;
    let vec_s_elem = (vec_d & 1) << 1;
    let vec = get_vec_a32(ctx, vec_q);

    let lbl_big_endian = ctx.ctx.label();
    let lbl_end = ctx.ctx.label();

    let e_flag = get_flag(ctx, PState::EFlag);
    ctx.ctx
        .branch_if_true(lbl_big_endian, e_flag, BasicBlockFrequency::Cold);

    // Little-endian.
    emit_load_simd(ctx, address, vec, vec_q, vec_s_elem, WORD_SIZE_LOG2);
    let four = ctx.ctx.const_i32(4);
    let addr_plus4 = ctx.ctx.add(address, four);
    emit_load_simd(ctx, addr_plus4, vec, vec_q, vec_s_elem | 1, WORD_SIZE_LOG2);

    ctx.ctx.branch(lbl_end);

    ctx.ctx
        .mark_label(lbl_big_endian, BasicBlockFrequency::Cold);

    // Big-endian (swapped).
    emit_load_simd(ctx, address, vec, vec_q, vec_s_elem | 1, WORD_SIZE_LOG2);
    let four = ctx.ctx.const_i32(4);
    let addr_plus4 = ctx.ctx.add(address, four);
    emit_load_simd(ctx, addr_plus4, vec, vec_q, vec_s_elem, WORD_SIZE_LOG2);

    ctx.ctx.mark_label(lbl_end, BasicBlockFrequency::Default);
}
