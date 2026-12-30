// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Memory instruction emitters (ATOM, ATOMS, LDC, LDG, LDL, LDS, RED, STG, STL, STS).

#![allow(
    dead_code,
    unsafe_code,
    missing_docs,
    clippy::cast_possible_wrap,
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    clippy::similar_names,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use crate::decoders::inst_decoders::{
    InstAtom, InstAtomCas, InstAtoms, InstAtomsCas, InstLdc, InstLdg, InstLdl, InstLds, InstRed,
    InstStg, InstStl, InstSts,
};
use crate::decoders::operand_enums::{
    AddressMode, AtomOp, AtomSize, AtomsSize, LsSize, LsSize2, RedOp,
};
use crate::enums::ShaderStage;
use crate::ir::{Instruction, Operand, OperandType, StorageKind};
use crate::ir::{Register, RegisterType, register_consts};
use crate::translation::emitter_context::{self, EmitterContext};

use super::inst_emit_helper::{get_dest, get_src_reg, imm16_to_sint, imm24_to_sint};

// =======================================================================
// ATOM (global atomic)
// =======================================================================

pub fn atom(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstAtom>() };

    let s_offset = ((op.imm20() as i32) << 12) >> 12;
    let (addr_low, addr_high) = get_40_bits_address(
        context,
        Register::new(op.src_a() as i32, RegisterType::Gpr),
        op.e(),
        s_offset,
    );

    let value = get_src_reg(context, op.src_b() as i32, false);
    let res = emit_atomic_op(
        context,
        StorageKind::GlobalMemory,
        op.op(),
        op.size(),
        addr_low,
        addr_high,
        value,
    );

    context.copy_to(get_dest(op.dest() as i32), res);
}

// =======================================================================
// ATOM.CAS (global atomic compare-and-swap)
// =======================================================================

pub fn atom_cas(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstAtomCas>() };

    let s_offset = ((op.imm20() as i32) << 12) >> 12;
    let (addr_low, addr_high) = get_40_bits_address(
        context,
        Register::new(op.src_a() as i32, RegisterType::Gpr),
        op.e(),
        s_offset,
    );

    let bc_rz = op.bc_rz();
    let src_b = op.src_b() as i32;
    let compare = if (bc_rz & 1) != 0 || src_b == register_consts::REGISTER_ZERO_INDEX {
        emitter_context::const_val(0)
    } else {
        get_src_reg(context, src_b, false)
    };
    let swap = if (bc_rz & 2) != 0 || src_b >= register_consts::REGISTER_ZERO_INDEX - 1 {
        emitter_context::const_val(0)
    } else {
        get_src_reg(context, src_b + 1, false)
    };

    let res = context.atomic_compare_and_swap(
        StorageKind::GlobalMemory,
        addr_low,
        addr_high,
        compare,
        swap,
    );
    context.copy_to(get_dest(op.dest() as i32), res);
}

// =======================================================================
// ATOMS (shared atomic)
// =======================================================================

pub fn atoms(context: &mut EmitterContext) {
    if context.definitions.stage != ShaderStage::Compute {
        context.log(&format!(
            "Atoms instruction is not valid on \"{:?}\" stage.",
            context.definitions.stage
        ));
        return;
    }

    let op = unsafe { context.get_op::<InstAtoms>() };

    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let offset = context.shift_right_u32(src_a, emitter_context::const_val(2));

    let s_offset = ((op.imm22() as i32) << 10) >> 10;
    let offset = context.i_add(offset, emitter_context::const_val(s_offset));

    let value = get_src_reg(context, op.src_b() as i32, false);

    let size = match op.atoms_size() {
        AtomsSize::S32 => AtomSize::S32,
        AtomsSize::U64 => AtomSize::U64,
        AtomsSize::S64 => AtomSize::S64,
        AtomsSize::U32 => AtomSize::U32,
    };

    let shared_id = context.resource_manager().shared_memory_id;
    let id = emitter_context::const_val(shared_id);
    let res = emit_atomic_op(
        context,
        StorageKind::SharedMemory,
        op.atom_op(),
        size,
        id,
        offset,
        value,
    );

    context.copy_to(get_dest(op.dest() as i32), res);
}

// =======================================================================
// ATOMS.CAS (shared atomic compare-and-swap)
// =======================================================================

pub fn atoms_cas(context: &mut EmitterContext) {
    if context.definitions.stage != ShaderStage::Compute {
        context.log(&format!(
            "AtomsCas instruction is not valid on \"{:?}\" stage.",
            context.definitions.stage
        ));
        return;
    }

    let op = unsafe { context.get_op::<InstAtomsCas>() };

    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let offset = context.shift_right_u32(src_a, emitter_context::const_val(2));
    let s_offset = ((op.imm22() as i32) << 10) >> 10;
    let offset = context.i_add(offset, emitter_context::const_val(s_offset));

    let bc_rz = op.atoms_bc_rz();
    let src_b = op.src_b() as i32;
    let compare = if (bc_rz & 1) != 0 || src_b == register_consts::REGISTER_ZERO_INDEX {
        emitter_context::const_val(0)
    } else {
        get_src_reg(context, src_b, false)
    };
    let swap = if (bc_rz & 2) != 0 || src_b >= register_consts::REGISTER_ZERO_INDEX - 1 {
        emitter_context::const_val(0)
    } else {
        get_src_reg(context, src_b + 1, false)
    };

    let shared_id = context.resource_manager().shared_memory_id;
    let id = emitter_context::const_val(shared_id);
    let res = context.atomic_compare_and_swap(StorageKind::SharedMemory, id, offset, compare, swap);
    context.copy_to(get_dest(op.dest() as i32), res);
}

// =======================================================================
// LDC (load constant buffer)
// =======================================================================

pub fn ldc(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstLdc>() };

    if u8::from(op.ls_size()) > u8::from(LsSize2::B64) {
        context.log(&format!("Invalid LDC size: {:?}.", op.ls_size()));
        return;
    }

    let is_small_int = (u8::from(op.ls_size())) < u8::from(LsSize2::B32);
    let count = if op.ls_size() == LsSize2::B64 { 2 } else { 1 };

    let mut slot = emitter_context::const_val(op.cbuf_slot() as i32);
    let mut src_a = get_src_reg(context, op.src_a() as i32, false);

    if matches!(op.address_mode(), AddressMode::Is | AddressMode::Isl) {
        let high16 = context.bitfield_extract_u32(
            src_a,
            emitter_context::const_val(16),
            emitter_context::const_val(16),
        );
        slot = context.i_add(slot, high16);
        src_a = context.bitwise_and(src_a, emitter_context::const_val(0xffff));
    }

    let addr = context.i_add(
        src_a,
        emitter_context::const_val(imm16_to_sint(op.cbuf_offset() as i32)),
    );
    let word_offset = context.shift_right_u32(addr, emitter_context::const_val(2));

    for index in 0..count {
        let dest = Register::new(op.dest() as i32 + index, RegisterType::Gpr);

        if dest.is_rz() {
            break;
        }

        let offset = context.i_add(word_offset, emitter_context::const_val(index));
        let value = emit_load_constant(context, slot, offset);

        let value = if is_small_int {
            let bit_off = get_bit_offset(context, addr);
            extract_small_int(context, u8::from(op.ls_size()), bit_off, value)
        } else {
            value
        };

        context.copy_to(emitter_context::register_from(dest), value);
    }
}

// =======================================================================
// LDG (load global)
// =======================================================================

pub fn ldg(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstLdg>() };

    emit_ldg(
        context,
        op.ls_size(),
        op.src_a() as i32,
        op.dest() as i32,
        imm24_to_sint(op.imm24() as i32),
        op.e(),
    );
}

// =======================================================================
// LDL (load local)
// =======================================================================

pub fn ldl(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstLdl>() };

    let src_a = get_src_reg(context, op.src_a() as i32, false);
    emit_load(
        context,
        StorageKind::LocalMemory,
        op.ls_size(),
        src_a,
        op.dest() as i32,
        imm24_to_sint(op.imm24() as i32),
    );
}

// =======================================================================
// LDS (load shared)
// =======================================================================

pub fn lds(context: &mut EmitterContext) {
    if context.definitions.stage != ShaderStage::Compute {
        context.log(&format!(
            "Lds instruction is not valid on \"{:?}\" stage.",
            context.definitions.stage
        ));
        return;
    }

    let op = unsafe { context.get_op::<InstLds>() };

    let src_a = get_src_reg(context, op.src_a() as i32, false);
    emit_load(
        context,
        StorageKind::SharedMemory,
        op.ls_size(),
        src_a,
        op.dest() as i32,
        imm24_to_sint(op.imm24() as i32),
    );
}

// =======================================================================
// RED (global reduction)
// =======================================================================

pub fn red(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstRed>() };

    let s_offset = ((op.imm20() as i32) << 12) >> 12;
    let (addr_low, addr_high) = get_40_bits_address(
        context,
        Register::new(op.src_a() as i32, RegisterType::Gpr),
        op.e(),
        s_offset,
    );

    let red_atom_op = match op.red_op() {
        RedOp::Add => AtomOp::Add,
        RedOp::Min => AtomOp::Min,
        RedOp::Max => AtomOp::Max,
        RedOp::Inc => AtomOp::Inc,
        RedOp::Dec => AtomOp::Dec,
        RedOp::And => AtomOp::And,
        RedOp::Or => AtomOp::Or,
        RedOp::Xor => AtomOp::Xor,
    };

    emit_atomic_op(
        context,
        StorageKind::GlobalMemory,
        red_atom_op,
        op.red_size(),
        addr_low,
        addr_high,
        get_dest(op.src_b() as i32),
    );
}

// =======================================================================
// STG (store global)
// =======================================================================

pub fn stg(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstStg>() };

    emit_stg(
        context,
        op.ls_size(),
        op.src_a() as i32,
        op.dest() as i32,
        imm24_to_sint(op.imm24() as i32),
        op.e(),
    );
}

// =======================================================================
// STL (store local)
// =======================================================================

pub fn stl(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstStl>() };

    let src_a = get_src_reg(context, op.src_a() as i32, false);
    emit_store(
        context,
        StorageKind::LocalMemory,
        op.ls_size(),
        src_a,
        op.dest() as i32,
        imm24_to_sint(op.imm24() as i32),
    );
}

// =======================================================================
// STS (store shared)
// =======================================================================

pub fn sts(context: &mut EmitterContext) {
    if context.definitions.stage != ShaderStage::Compute {
        context.log(&format!(
            "Sts instruction is not valid on \"{:?}\" stage.",
            context.definitions.stage
        ));
        return;
    }

    let op = unsafe { context.get_op::<InstSts>() };

    let src_a = get_src_reg(context, op.src_a() as i32, false);
    emit_store(
        context,
        StorageKind::SharedMemory,
        op.ls_size(),
        src_a,
        op.dest() as i32,
        imm24_to_sint(op.imm24() as i32),
    );
}

// =======================================================================
// Private helper functions
// =======================================================================

pub(crate) fn emit_load_constant_banks(
    context: &mut EmitterContext,
    slot: Operand,
    offset: Operand,
    banks: Option<u32>,
) -> Operand {
    let vec_index = context.shift_right_u32(offset, emitter_context::const_val(2));
    let elem_index = context.bitwise_and(offset, emitter_context::const_val(3));

    if slot.op_type == OperandType::Constant {
        let binding = context
            .resource_manager_mut()
            .get_constant_buffer_binding(slot.value);
        context.load_binding_3(
            StorageKind::ConstantBuffer,
            binding,
            emitter_context::const_val(0),
            vec_index,
            elem_index,
        )
    } else {
        // Dynamic slot: iterate over possible constant buffers.
        let mut value = emitter_context::const_val(0);
        let cb_use_mask: u32 =
            banks.unwrap_or_else(|| context.gpu_accessor().query_constant_buffer_use());

        let mut mask = cb_use_mask;
        while mask != 0 {
            let cb_index = mask.trailing_zeros() as i32;
            let binding = context
                .resource_manager_mut()
                .get_constant_buffer_binding(cb_index);

            let is_current = context.i_compare_equal(slot, emitter_context::const_val(cb_index));
            let current_value = context.load_binding_3(
                StorageKind::ConstantBuffer,
                binding,
                emitter_context::const_val(0),
                vec_index,
                elem_index,
            );
            value = context.conditional_select(is_current, current_value, value);

            mask &= !(1u32 << cb_index as u32);
        }

        value
    }
}

fn emit_load_constant(context: &mut EmitterContext, slot: Operand, offset: Operand) -> Operand {
    emit_load_constant_banks(context, slot, offset, None)
}

/// Allocates a `RegisterType::Shadow` index strictly above any shadow register
/// already emitted in `context`, so a pre-SSA software CAS loop carries its
/// loop-header value through an SSA phi node without colliding with live
/// deferred Ampere scoreboard writes in the current basic block.
pub(crate) fn fresh_cas_shadow_reg(context: &EmitterContext) -> Operand {
    let mut next_idx = 0i32;
    for node in context.operations_slice(0..context.operations_count()) {
        if let Some(op) = node.as_operation() {
            for &operand in op.dests.iter().chain(op.sources.iter()) {
                if operand.op_type == OperandType::Register {
                    let reg = operand.register();
                    if reg.reg_type == RegisterType::Shadow {
                        next_idx = next_idx.max(reg.index + 1);
                    }
                }
            }
        }
    }
    emitter_context::register(next_idx, RegisterType::Shadow)
}

fn emit_atomic_f32_cas(
    context: &mut EmitterContext,
    storage_kind: StorageKind,
    op: AtomOp,
    e0: Operand,
    e1: Operand,
    value: Operand,
) -> Operand {
    let cur_reg = fresh_cas_shadow_reg(context);
    let init = context.load_2(storage_kind, e0, e1);
    context.copy_to(cur_reg, init);
    let lbl_loop = emitter_context::label();
    context.mark_label(lbl_loop);
    let cur = context.copy(cur_reg);
    let next = match op {
        AtomOp::Add => context.fp_add(cur, value, Instruction::FP32),
        AtomOp::Min => context.fp_minimum(cur, value, Instruction::FP32),
        AtomOp::Max => context.fp_maximum(cur, value, Instruction::FP32),
        _ => value,
    };
    let prev = context.atomic_compare_and_swap(storage_kind, e0, e1, cur, next);
    context.copy_to(cur_reg, prev);
    let eq = context.i_compare_equal(prev, cur);
    context.branch_if_false(lbl_loop, eq);
    cur
}

fn emit_atomic_f16x2_cas(
    context: &mut EmitterContext,
    storage_kind: StorageKind,
    op: AtomOp,
    e0: Operand,
    e1: Operand,
    value: Operand,
) -> Operand {
    let v_lo = context.unpack_half_2x16_low(value);
    let v_hi = context.unpack_half_2x16_high(value);
    let cur_reg = fresh_cas_shadow_reg(context);
    let init = context.load_2(storage_kind, e0, e1);
    context.copy_to(cur_reg, init);
    let lbl_loop = emitter_context::label();
    context.mark_label(lbl_loop);
    let cur = context.copy(cur_reg);
    let c_lo = context.unpack_half_2x16_low(cur);
    let c_hi = context.unpack_half_2x16_high(cur);
    let (n_lo, n_hi) = match op {
        AtomOp::Add => (
            context.fp_add(c_lo, v_lo, Instruction::FP32),
            context.fp_add(c_hi, v_hi, Instruction::FP32),
        ),
        AtomOp::Min => (
            context.fp_minimum(c_lo, v_lo, Instruction::FP32),
            context.fp_minimum(c_hi, v_hi, Instruction::FP32),
        ),
        AtomOp::Max => (
            context.fp_maximum(c_lo, v_lo, Instruction::FP32),
            context.fp_maximum(c_hi, v_hi, Instruction::FP32),
        ),
        _ => (v_lo, v_hi),
    };
    let next = context.pack_half_2x16(n_lo, n_hi);
    let prev = context.atomic_compare_and_swap(storage_kind, e0, e1, cur, next);
    context.copy_to(cur_reg, prev);
    let eq = context.i_compare_equal(prev, cur);
    context.branch_if_false(lbl_loop, eq);
    cur
}

pub(crate) fn emit_atomic_op(
    context: &mut EmitterContext,
    storage_kind: StorageKind,
    op: AtomOp,
    atom_type: AtomSize,
    e0: Operand,
    e1: Operand,
    value: Operand,
) -> Operand {
    let mut res = emitter_context::const_val(0);

    match op {
        AtomOp::Add => {
            if matches!(atom_type, AtomSize::S32 | AtomSize::U32) {
                res = context.atomic_add_sk(storage_kind, e0, e1, value);
            } else if atom_type == AtomSize::F32FtzRn {
                res = emit_atomic_f32_cas(context, storage_kind, op, e0, e1, value);
            } else if atom_type == AtomSize::F16x2FtzRn {
                res = emit_atomic_f16x2_cas(context, storage_kind, op, e0, e1, value);
            } else {
                context.log(&format!("Invalid reduction type: {atom_type:?}."));
            }
        }
        AtomOp::Min => {
            if atom_type == AtomSize::S32 {
                res = context.atomic_min_s32(storage_kind, e0, e1, value);
            } else if atom_type == AtomSize::U32 {
                res = context.atomic_min_u32(storage_kind, e0, e1, value);
            } else if atom_type == AtomSize::F32FtzRn {
                res = emit_atomic_f32_cas(context, storage_kind, op, e0, e1, value);
            } else if atom_type == AtomSize::F16x2FtzRn {
                res = emit_atomic_f16x2_cas(context, storage_kind, op, e0, e1, value);
            } else {
                context.log(&format!("Invalid reduction type: {atom_type:?}."));
            }
        }
        AtomOp::Max => {
            if atom_type == AtomSize::S32 {
                res = context.atomic_max_s32(storage_kind, e0, e1, value);
            } else if atom_type == AtomSize::U32 {
                res = context.atomic_max_u32(storage_kind, e0, e1, value);
            } else if atom_type == AtomSize::F32FtzRn {
                res = emit_atomic_f32_cas(context, storage_kind, op, e0, e1, value);
            } else if atom_type == AtomSize::F16x2FtzRn {
                res = emit_atomic_f16x2_cas(context, storage_kind, op, e0, e1, value);
            } else {
                context.log(&format!("Invalid reduction type: {atom_type:?}."));
            }
        }
        AtomOp::And => {
            if matches!(atom_type, AtomSize::S32 | AtomSize::U32) {
                res = context.atomic_and(storage_kind, e0, e1, value);
            } else {
                context.log(&format!("Invalid reduction type: {atom_type:?}."));
            }
        }
        AtomOp::Or => {
            if matches!(atom_type, AtomSize::S32 | AtomSize::U32) {
                res = context.atomic_or(storage_kind, e0, e1, value);
            } else {
                context.log(&format!("Invalid reduction type: {atom_type:?}."));
            }
        }
        AtomOp::Xor => {
            if matches!(atom_type, AtomSize::S32 | AtomSize::U32) {
                res = context.atomic_xor(storage_kind, e0, e1, value);
            } else {
                context.log(&format!("Invalid reduction type: {atom_type:?}."));
            }
        }
        AtomOp::Exch => {
            if matches!(atom_type, AtomSize::S32 | AtomSize::U32) {
                res = context.atomic_swap(storage_kind, e0, e1, value);
            } else {
                context.log(&format!("Invalid reduction type: {atom_type:?}."));
            }
        }
        _ => {
            context.log(&format!("Invalid atomic operation: {op:?}."));
        }
    }

    res
}

pub(crate) fn emit_load(
    context: &mut EmitterContext,
    storage_kind: StorageKind,
    size: LsSize2,
    src_a: Operand,
    rd: i32,
    offset: i32,
) {
    if u8::from(size) > u8::from(LsSize2::B128) {
        context.log(&format!("Invalid load size: {size:?}."));
        return;
    }

    let mem_id = if storage_kind == StorageKind::LocalMemory {
        context.resource_manager().local_memory_id
    } else {
        context.resource_manager().shared_memory_id
    };
    let id = emitter_context::const_val(mem_id);
    let is_small_int = (u8::from(size)) < u8::from(LsSize2::B32);

    let count = match size {
        LsSize2::B64 => 2,
        LsSize2::B128 => 4,
        _ => 1,
    };

    let base_offset = context.copy(src_a);

    for index in 0..count {
        let dest = Register::new(rd + index, RegisterType::Gpr);

        if dest.is_rz() {
            break;
        }

        let byte_offset =
            context.i_add(base_offset, emitter_context::const_val(offset + index * 4));
        let word_offset = context.shift_right_u32(byte_offset, emitter_context::const_val(2));
        let bit_offset = get_bit_offset(context, byte_offset);
        let value = context.load_2(storage_kind, id, word_offset);

        let value = if is_small_int {
            extract_small_int(context, u8::from(size), bit_offset, value)
        } else {
            value
        };

        context.copy_to(emitter_context::register_from(dest), value);
    }
}

fn emit_ldg(
    context: &mut EmitterContext,
    size: LsSize,
    ra: i32,
    rd: i32,
    offset: i32,
    extended: bool,
) {
    let count = get_vector_count(size);
    let storage_kind = get_storage_kind(size);

    let (_, addr_high) = get_40_bits_address(
        context,
        Register::new(ra, RegisterType::Gpr),
        extended,
        offset,
    );

    let src_a = context.copy(emitter_context::register(ra, RegisterType::Gpr));

    for index in 0..count {
        let dest = Register::new(rd + index, RegisterType::Gpr);

        if dest.is_rz() {
            break;
        }

        let addr = context.i_add(src_a, emitter_context::const_val(offset + index * 4));
        let value = context.load_2(storage_kind, addr, addr_high);

        context.copy_to(emitter_context::register_from(dest), value);
    }
}

pub(crate) fn emit_store(
    context: &mut EmitterContext,
    storage_kind: StorageKind,
    size: LsSize2,
    src_a: Operand,
    rd: i32,
    offset: i32,
) {
    if u8::from(size) > u8::from(LsSize2::B128) {
        context.log(&format!("Invalid store size: {size:?}."));
        return;
    }

    let mem_id = if storage_kind == StorageKind::LocalMemory {
        context.resource_manager().local_memory_id
    } else {
        context.resource_manager().shared_memory_id
    };
    let id = emitter_context::const_val(mem_id);
    let is_small_int = (u8::from(size)) < u8::from(LsSize2::B32);

    let count = match size {
        LsSize2::B64 => 2,
        LsSize2::B128 => 4,
        _ => 1,
    };

    let base_offset = context.copy(src_a);

    for index in 0..count {
        let is_rz = rd + index >= register_consts::REGISTER_ZERO_INDEX;
        let reg_idx = if is_rz { rd } else { rd + index };
        let value = emitter_context::register(reg_idx, RegisterType::Gpr);
        let byte_offset =
            context.i_add(base_offset, emitter_context::const_val(offset + index * 4));
        let word_offset = context.shift_right_u32(byte_offset, emitter_context::const_val(2));
        let bit_offset = get_bit_offset(context, byte_offset);

        let value = if is_small_int && storage_kind == StorageKind::LocalMemory {
            let word = context.load_2(storage_kind, id, word_offset);
            insert_small_int(context, u8::from(size), bit_offset, word, value)
        } else {
            value
        };

        if storage_kind == StorageKind::LocalMemory {
            context.store_3(storage_kind, id, word_offset, value);
        } else if storage_kind == StorageKind::SharedMemory {
            match size {
                LsSize2::U8 | LsSize2::S8 => {
                    context.store_3(StorageKind::SharedMemory8, id, byte_offset, value);
                }
                LsSize2::U16 | LsSize2::S16 => {
                    context.store_3(StorageKind::SharedMemory16, id, byte_offset, value);
                }
                _ => {
                    context.store_3(storage_kind, id, word_offset, value);
                }
            }
        }
    }
}

fn emit_stg(
    context: &mut EmitterContext,
    size: LsSize2,
    ra: i32,
    rd: i32,
    offset: i32,
    extended: bool,
) {
    if u8::from(size) > u8::from(LsSize2::B128) {
        context.log(&format!("Invalid store size: {size:?}."));
        return;
    }

    let count = get_vector_count_ls2(size);
    let storage_kind = get_storage_kind_ls2(size);

    let (_, addr_high) = get_40_bits_address(
        context,
        Register::new(ra, RegisterType::Gpr),
        extended,
        offset,
    );

    let src_a = context.copy(emitter_context::register(ra, RegisterType::Gpr));

    for index in 0..count {
        let is_rz = rd + index >= register_consts::REGISTER_ZERO_INDEX;
        let reg_idx = if is_rz { rd } else { rd + index };
        let value = emitter_context::register(reg_idx, RegisterType::Gpr);

        let addr_low_offset = context.i_add(src_a, emitter_context::const_val(offset + index * 4));
        context.store_3(storage_kind, addr_low_offset, addr_high, value);
    }
}

pub(crate) const fn get_storage_kind(size: LsSize) -> StorageKind {
    match size {
        LsSize::U8 => StorageKind::GlobalMemoryU8,
        LsSize::S8 => StorageKind::GlobalMemoryS8,
        LsSize::U16 => StorageKind::GlobalMemoryU16,
        LsSize::S16 => StorageKind::GlobalMemoryS16,
        _ => StorageKind::GlobalMemory,
    }
}

const fn get_storage_kind_ls2(size: LsSize2) -> StorageKind {
    match size {
        LsSize2::U8 => StorageKind::GlobalMemoryU8,
        LsSize2::S8 => StorageKind::GlobalMemoryS8,
        LsSize2::U16 => StorageKind::GlobalMemoryU16,
        LsSize2::S16 => StorageKind::GlobalMemoryS16,
        _ => StorageKind::GlobalMemory,
    }
}

pub(crate) const fn get_vector_count(size: LsSize) -> i32 {
    match size {
        LsSize::B64 => 2,
        LsSize::B128 | LsSize::UB128 => 4,
        _ => 1,
    }
}

const fn get_vector_count_ls2(size: LsSize2) -> i32 {
    match size {
        LsSize2::B64 => 2,
        LsSize2::B128 => 4,
        _ => 1,
    }
}

fn get_40_bits_address(
    context: &mut EmitterContext,
    ra: Register,
    extended: bool,
    offset: i32,
) -> (Operand, Operand) {
    let addr_low = emitter_context::register_from(ra);
    let mut addr_high = if extended && !ra.is_rz() {
        emitter_context::register(ra.index + 1, RegisterType::Gpr)
    } else {
        emitter_context::const_val(0)
    };

    let offs = emitter_context::const_val(offset);
    let addr_low = context.i_add(addr_low, offs);

    if extended {
        let carry = context.i_compare_less_unsigned(addr_low, offs);
        let carry_val = context.conditional_select(
            carry,
            emitter_context::const_val(1),
            emitter_context::const_val(0),
        );
        addr_high = context.i_add(addr_high, carry_val);
    }

    (addr_low, addr_high)
}

pub(crate) fn get_bit_offset(context: &mut EmitterContext, base_offset: Operand) -> Operand {
    // bit offset = (base_offset & 0b11) * 8
    let masked = context.bitwise_and(base_offset, emitter_context::const_val(3));
    context.shift_left(masked, emitter_context::const_val(3))
}

pub(crate) fn extract_small_int(
    context: &mut EmitterContext,
    size: u8,
    bit_offset: Operand,
    value: Operand,
) -> Operand {
    let value = context.shift_right_u32(value, bit_offset);

    match size {
        x if x == LsSize::U8 as u8 || x == u8::from(LsSize2::U8) => {
            zero_extend_to_32(context, value, 8)
        }
        x if x == LsSize::U16 as u8 || x == u8::from(LsSize2::U16) => {
            zero_extend_to_32(context, value, 16)
        }
        x if x == LsSize::S8 as u8 || x == u8::from(LsSize2::S8) => {
            sign_extend_to_32(context, value, 8)
        }
        x if x == LsSize::S16 as u8 || x == u8::from(LsSize2::S16) => {
            sign_extend_to_32(context, value, 16)
        }
        _ => value,
    }
}

fn insert_small_int(
    context: &mut EmitterContext,
    size: u8,
    bit_offset: Operand,
    word: Operand,
    value: Operand,
) -> Operand {
    match size {
        x if x == LsSize::U8 as u8
            || x == LsSize::S8 as u8
            || x == u8::from(LsSize2::U8)
            || x == u8::from(LsSize2::S8) =>
        {
            let masked = context.bitwise_and(value, emitter_context::const_val(0xff));
            context.bitfield_insert(word, masked, bit_offset, emitter_context::const_val(8))
        }
        x if x == LsSize::U16 as u8
            || x == LsSize::S16 as u8
            || x == u8::from(LsSize2::U16)
            || x == u8::from(LsSize2::S16) =>
        {
            let masked = context.bitwise_and(value, emitter_context::const_val(0xffff));
            context.bitfield_insert(word, masked, bit_offset, emitter_context::const_val(16))
        }
        _ => value,
    }
}

fn zero_extend_to_32(context: &mut EmitterContext, value: Operand, bits: i32) -> Operand {
    context.bitwise_and(value, emitter_context::const_val((1 << bits) - 1))
}

fn sign_extend_to_32(context: &mut EmitterContext, value: Operand, bits: i32) -> Operand {
    context.bitfield_extract_s32(
        value,
        emitter_context::const_val(0),
        emitter_context::const_val(bits),
    )
}
