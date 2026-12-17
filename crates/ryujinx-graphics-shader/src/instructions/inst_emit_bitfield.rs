// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Bitfield instruction emitters (BFE, BFI, FLO, POPC and encoding variants).

#![allow(
    dead_code,
    unsafe_code,
    missing_docs,
    clippy::cast_possible_wrap,
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    clippy::similar_names
)]

use crate::decoders::inst_decoders::{
    InstBfeC, InstBfeI, InstBfeR, InstBfiC, InstBfiI, InstBfiR, InstBfiRc, InstFloC, InstFloI,
    InstFloR, InstPopcC, InstPopcI, InstPopcR,
};
use crate::ir::Operand;
use crate::translation::emitter_context::{self, EmitterContext};

use super::inst_emit_helper::{get_dest, get_src_cbuf, get_src_imm, get_src_reg, imm20_to_sint};

// =======================================================================
// BFE (Bitfield Extract)
// =======================================================================

pub fn bfe_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstBfeR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    emit_bfe(
        context,
        src_a,
        src_b,
        op.dest() as i32,
        op.brev(),
        op.signed(),
    );
}

pub fn bfe_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstBfeI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_sint(op.imm20() as i32), false);
    emit_bfe(
        context,
        src_a,
        src_b,
        op.dest() as i32,
        op.brev(),
        op.signed(),
    );
}

pub fn bfe_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstBfeC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_bfe(
        context,
        src_a,
        src_b,
        op.dest() as i32,
        op.brev(),
        op.signed(),
    );
}

// =======================================================================
// BFI (Bitfield Insert)
// =======================================================================

pub fn bfi_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstBfiR>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_b() as i32, false);
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_bfi(context, src_a, src_b, src_c, op.dest() as i32);
}

pub fn bfi_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstBfiI>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_imm(context, imm20_to_sint(op.imm20() as i32), false);
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_bfi(context, src_a, src_b, src_c, op.dest() as i32);
}

pub fn bfi_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstBfiC>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    let src_c = get_src_reg(context, op.src_c() as i32, false);
    emit_bfi(context, src_a, src_b, src_c, op.dest() as i32);
}

pub fn bfi_rc(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstBfiRc>() };
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let src_b = get_src_reg(context, op.src_c() as i32, false);
    let src_c = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_bfi(context, src_a, src_b, src_c, op.dest() as i32);
}

// =======================================================================
// FLO (Find Leading One)
// =======================================================================

pub fn flo_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFloR>() };
    let src = get_src_reg(context, op.src_b() as i32, false);
    emit_flo(
        context,
        src,
        op.dest() as i32,
        op.neg_b(),
        op.sh(),
        op.signed(),
    );
}

pub fn flo_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFloI>() };
    let src = get_src_imm(context, imm20_to_sint(op.imm20() as i32), false);
    emit_flo(
        context,
        src,
        op.dest() as i32,
        op.neg_b(),
        op.sh(),
        op.signed(),
    );
}

pub fn flo_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstFloC>() };
    let src = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_flo(
        context,
        src,
        op.dest() as i32,
        op.neg_b(),
        op.sh(),
        op.signed(),
    );
}

// =======================================================================
// POPC (Population Count)
// =======================================================================

pub fn popc_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstPopcR>() };
    let src = get_src_reg(context, op.src_b() as i32, false);
    emit_popc(context, src, op.dest() as i32, op.neg_b());
}

pub fn popc_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstPopcI>() };
    let src = get_src_imm(context, imm20_to_sint(op.imm20() as i32), false);
    emit_popc(context, src, op.dest() as i32, op.neg_b());
}

pub fn popc_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstPopcC>() };
    let src = get_src_cbuf(
        context,
        op.cbuf_slot() as i32,
        op.cbuf_offset() as i32,
        false,
    );
    emit_popc(context, src, op.dest() as i32, op.neg_b());
}

// =======================================================================
// Private helpers
// =======================================================================

fn emit_bfe(
    context: &mut EmitterContext,
    src_a: Operand,
    src_b: Operand,
    rd: i32,
    bit_reverse: bool,
    is_signed: bool,
) {
    let src_a = if bit_reverse {
        context.bitfield_reverse(src_a)
    } else {
        src_a
    };

    let position = context.bitwise_and(src_b, emitter_context::const_val(0xff));
    let size = context.bitfield_extract_u32(
        src_b,
        emitter_context::const_val(8),
        emitter_context::const_val(8),
    );

    let res = if is_signed {
        context.bitfield_extract_s32(src_a, position, size)
    } else {
        context.bitfield_extract_u32(src_a, position, size)
    };

    context.copy_to(get_dest(rd), res);

    // NOTE: [upstream] CC, X, corner cases.
}

fn emit_bfi(context: &mut EmitterContext, src_a: Operand, src_b: Operand, src_c: Operand, rd: i32) {
    let position = context.bitwise_and(src_b, emitter_context::const_val(0xff));
    let size = context.bitfield_extract_u32(
        src_b,
        emitter_context::const_val(8),
        emitter_context::const_val(8),
    );

    let res = context.bitfield_insert(src_c, src_a, position, size);

    context.copy_to(get_dest(rd), res);
}

fn emit_flo(
    context: &mut EmitterContext,
    src: Operand,
    rd: i32,
    invert: bool,
    sh: bool,
    is_signed: bool,
) {
    let src_b = context.bitwise_not_cond(src, invert);

    let res = if sh {
        let reversed = context.bitfield_reverse(src_b);
        context.find_lsb(reversed)
    } else if is_signed {
        context.find_msb_s32(src_b)
    } else {
        context.find_msb_u32(src_b)
    };

    context.copy_to(get_dest(rd), res);
}

fn emit_popc(context: &mut EmitterContext, src: Operand, rd: i32, invert: bool) {
    let src_b = context.bitwise_not_cond(src, invert);

    let res = context.bit_count(src_b);

    context.copy_to(get_dest(rd), res);
}
