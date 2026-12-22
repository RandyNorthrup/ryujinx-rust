// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Ampere (`SM86`/`SM87`) warp-cooperative matrix instructions (`HMMA`, `IMMA`,
//! `LDSM`, `MOVM`), warp reductions (`REDUX`, `MATCH`), and packed-half
//! comparison/min-max (`HSETP2`, `HSET2`, `HMNMX2`).
//!
//! All warp matrix ops are lowered portably per lane via subgroup shuffles so
//! they run identically across Vulkan Intel/AMD/NVIDIA drivers without custom
//! backend intrinsics.

#![allow(
    dead_code,
    missing_docs,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::missing_const_for_fn,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines
)]

use crate::decoders::ampere_op::AmpereOp;
use crate::instructions::inst_emit_alu_helper::get_pred_logical_op;
use crate::instructions::inst_emit_float_comparison::get_fp_comparison;
use crate::instructions::inst_emit_move::emit_load_subgroup_lane_id;
use crate::ir::{
    Instruction, Operand, OperandType, Operation, RegisterType, StorageKind, register_consts,
};
use crate::translation::emitter_context::{EmitterContext, IR_TRUE, const_val, local, register};

use super::alu::{a_half_ftz, a_half_second, decode_bool_op, decode_fcomp, fp_min_max};
use super::mem::a_local_address;
use super::{a_fail, a_gpr, a_pred, a_set, a_set_pred};

fn a_half(context: &mut EmitterContext, packed: Operand, half: usize) -> Operand {
    if half == 0 {
        context.unpack_half_2x16_low(packed)
    } else {
        context.unpack_half_2x16_high(packed)
    }
}

pub fn a_redux(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let op = x.bits(78, 81);
    let signed = x.bit(73);
    if op > 5 {
        a_fail(context, &format!("REDUX operation {op}"));
        return;
    }

    let src = a_gpr(x.ra());
    let active = context.ballot(const_val(IR_TRUE), 0);
    let mut acc: Option<Operand> = None;

    for lane in 0..32i32 {
        let v = context.shuffle(src, const_val(lane));
        let shifted = context.shift_right_u32(active, const_val(lane));
        let bit = context.bitwise_and(shifted, const_val(1));
        let on = context.i_compare_not_equal(bit, const_val(0));

        acc = Some(if let Some(cur) = acc {
            let r = match op {
                0 => context.bitwise_and(cur, v),
                1 => context.bitwise_or(cur, v),
                2 => context.bitwise_exclusive_or(cur, v),
                3 => context.i_add(cur, v),
                4 => {
                    if signed {
                        context.i_minimum_s32(cur, v)
                    } else {
                        context.i_minimum_u32(cur, v)
                    }
                }
                _ => {
                    if signed {
                        context.i_maximum_s32(cur, v)
                    } else {
                        context.i_maximum_u32(cur, v)
                    }
                }
            };
            context.conditional_select(on, r, cur)
        } else {
            let identity = match op {
                4 if signed => i32::MAX,
                0 | 4 => -1,
                5 if signed => i32::MIN,
                _ => 0,
            };
            context.conditional_select(on, v, const_val(identity))
        });
    }

    let urd = x.bits(16, 22);
    if urd != register_consts::UNIFORM_ZERO_INDEX {
        context.copy_to(
            register(urd, RegisterType::Uniform),
            acc.unwrap_or_else(|| const_val(0)),
        );
    }
}

pub fn a_match(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let u64_mode = x.bit(73);
    let any = x.bit(79);
    let lo = a_gpr(x.ra());
    let hi = if u64_mode {
        Some(a_gpr(x.ra() + 1))
    } else {
        None
    };
    let active = context.ballot(const_val(IR_TRUE), 0);
    let mut same = const_val(0);

    for lane in 0..32i32 {
        let s_lo = context.shuffle(lo, const_val(lane));
        let mut eq = context.i_compare_equal(s_lo, lo);
        if let Some(h) = hi {
            let s_hi = context.shuffle(h, const_val(lane));
            let eq_hi = context.i_compare_equal(s_hi, h);
            eq = context.bitwise_and(eq, eq_hi);
        }
        let bit = context.conditional_select(eq, const_val(1i32 << lane), const_val(0));
        same = context.bitwise_or(same, bit);
    }

    same = context.bitwise_and(same, active);
    let all = context.i_compare_equal(same, active);
    let res = if any {
        same
    } else {
        context.conditional_select(all, active, const_val(0))
    };

    if x.rd() < register_consts::REGISTER_ZERO_INDEX {
        context.copy_to(register(x.rd(), RegisterType::Gpr), res);
    }
    if !any {
        a_set_pred(context, x.bits(81, 84), all, false);
    }
}

/// `HMMA.16816` / `HMMA.1688` tensor-core matrix multiply-accumulate.
///
/// Emits a compact `Instruction::HMMA` IR node that `hmma_pass` lowers into a
/// shared helper function call, keeping large neural/DLSS compute shaders small
/// and fast to compile on host drivers.
pub fn a_hmma(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let size = x.bits(75, 76) | (x.bits(78, 79) << 1);
    let f32_acc = x.bit(76);

    if size > 1 || x.bits(82, 84) != 0 {
        a_fail(
            context,
            &format!("HMMA size {size} src_type {}", x.bits(82, 84)),
        );
        return;
    }

    let a_regs = if size == 1 { 4 } else { 2 };
    let b_regs = if size == 1 { 2 } else { 1 };
    let c_regs = if f32_acc { 4 } else { 2 };

    let mut sources = Vec::with_capacity((a_regs + b_regs + c_regs) as usize);
    for r in 0..a_regs {
        sources.push(a_gpr(x.ra() + r));
    }
    for r in 0..b_regs {
        sources.push(a_gpr(x.rb() + r));
    }
    for r in 0..c_regs {
        sources.push(a_gpr(x.rc() + r));
    }

    let mut dests = Vec::with_capacity(c_regs as usize);
    for r in 0..c_regs {
        if x.rd() + r < register_consts::REGISTER_ZERO_INDEX {
            dests.push(register(x.rd() + r, RegisterType::Gpr));
        } else {
            dests.push(local());
        }
    }

    let variant = (size << 1) | i32::from(f32_acc);
    context.add_operation(Operation::new(Instruction::HMMA, variant, dests, sources));
}

/// `IMMA.16832` / `IMMA.16816` / `IMMA.8816`: emits a compact
/// `Instruction::IMMA` IR node lowered by `hmma_pass` to a shared helper.
pub fn a_imma(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let size = x.bits(75, 76) | (x.bits(85, 87) << 1);
    if !matches!(size, 0 | 4 | 5) || x.bit(83) || x.bit(84) {
        a_fail(context, &format!("IMMA size {size}"));
        return;
    }
    if x.rd() >= register_consts::REGISTER_ZERO_INDEX {
        return;
    }

    let a_signed = x.bit(76);
    let b_signed = x.bit(78);
    let sat = x.bit(82);
    let size_idx = match size {
        0 => 0,
        4 => 1,
        _ => 2,
    };
    let rows = if size == 0 { 1 } else { 2 };
    let chunks = if size == 5 { 2 } else { 1 };
    let a_regs = chunks * rows;
    let b_regs = chunks;
    let c_regs = rows * 2;

    let mut sources = Vec::with_capacity((a_regs + b_regs + c_regs) as usize);
    for r in 0..a_regs {
        sources.push(a_gpr(x.ra() + r));
    }
    for r in 0..b_regs {
        sources.push(a_gpr(x.rb() + r));
    }
    for r in 0..c_regs {
        sources.push(a_gpr(x.rc() + r));
    }

    let mut dests = Vec::with_capacity(c_regs as usize);
    for r in 0..c_regs {
        if x.rd() + r < register_consts::REGISTER_ZERO_INDEX {
            dests.push(register(x.rd() + r, RegisterType::Gpr));
        } else {
            dests.push(local());
        }
    }

    let variant =
        size_idx | (i32::from(a_signed) << 2) | (i32::from(b_signed) << 3) | (i32::from(sat) << 4);
    context.add_operation(Operation::new(Instruction::IMMA, variant, dests, sources));
}

fn ldsm_lane(
    context: &mut EmitterContext,
    g: Operand,
    t: Operand,
    addr: Operand,
    id: i32,
    m: i32,
    mode: i32,
) -> Operand {
    if mode == 0 {
        let src_lane = context.i_add(g, const_val(8 * m));
        let row_addr = context.shuffle(addr, src_lane);
        let t4 = context.shift_left(t, const_val(2));
        let byte_off = context.i_add(row_addr, t4);
        let word_off = context.shift_right_u32(byte_off, const_val(2));
        return context.load_2(StorageKind::SharedMemory, const_val(id), word_off);
    }

    let mut h = [const_val(0); 2];
    for j in 0..2i32 {
        let t2 = context.shift_left(t, const_val(1));
        let row = context.i_add(t2, const_val(j));
        let src_lane = context.i_add(row, const_val(8 * m));
        let row_addr = context.shuffle(addr, src_lane);
        let g2 = context.shift_left(g, const_val(1));
        let byte_off = context.i_add(row_addr, g2);
        let word_off = context.shift_right_u32(byte_off, const_val(2));
        let word = context.load_2(StorageKind::SharedMemory, const_val(id), word_off);
        let bit2 = context.bitwise_and(byte_off, const_val(2));
        let bit_pos = context.shift_left(bit2, const_val(3));
        h[j as usize] = context.bitfield_extract_u32(word, bit_pos, const_val(16));
    }
    let hi = context.shift_left(h[1], const_val(16));
    context.bitwise_or(h[0], hi)
}

/// `LDSM.16.M88.n` / `.MT88.n`: portable warp matrix load from shared memory.
pub fn a_ldsm(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let count = 1i32 << x.bits(72, 74);
    let mode = x.bits(78, 80);
    if count > 4 || mode > 1 {
        a_fail(context, &format!("LDSM mode {mode} count {count}"));
        return;
    }

    let base = a_local_address(context, x, 32, false);
    let addr = context.i_add(base, const_val(x.signed_field(40, 64) as i32));
    let id = context.resource_manager().shared_memory_id;
    let lane = emit_load_subgroup_lane_id(context);
    let g = context.shift_right_u32(lane, const_val(2));
    let t = context.bitwise_and(lane, const_val(3));

    context.subgroup_barrier();

    for m in 0..count {
        if x.rd() + m >= register_consts::REGISTER_ZERO_INDEX {
            break;
        }
        let result = ldsm_lane(context, g, t, addr, id, m, mode);
        context.copy_to(register(x.rd() + m, RegisterType::Gpr), result);
    }

    context.subgroup_barrier();
}

/// `MOVM.16.MT88`: emits a compact `Instruction::MOVM` IR node lowered by
/// `hmma_pass` to a shared pure-value warp-transpose helper function.
pub fn a_movm(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    if x.bits(78, 80) != 0 {
        a_fail(context, &format!("MOVM mode {}", x.bits(78, 80)));
        return;
    }
    if x.rd() >= register_consts::REGISTER_ZERO_INDEX {
        return;
    }

    context.add_operation(Operation::new(
        Instruction::MOVM,
        0,
        vec![register(x.rd(), RegisterType::Gpr)],
        vec![a_gpr(x.ra())],
    ));
}

// ===========================================================================
// Packed-Half Compare & Min/Max (HSETP2, HSET2, HMNMX2)
// ===========================================================================

pub fn a_hsetp2(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let raw = a_half_second(context, x, false);
    let (a, b) = a_half_ftz(context, x, raw);
    let cmp_op = decode_fcomp(x.bits(76, 80));

    let mut lo = get_fp_comparison(context, cmp_op, a[0], b[0], Instruction::FP32);
    let mut hi = get_fp_comparison(context, cmp_op, a[1], b[1], Instruction::FP32);

    if x.bit(71) {
        lo = context.bitwise_and(lo, hi);
        hi = context.bitwise_not(lo);
    }

    let p = a_pred(context, x, 87, 90, false);
    let bop = decode_bool_op(x.bits(69, 71));
    let r0 = get_pred_logical_op(context, bop, lo, p);
    let r1 = get_pred_logical_op(context, bop, hi, p);
    a_set_pred(context, x.bits(81, 84), r0, false);
    a_set_pred(context, x.bits(84, 87), r1, false);
}

#[allow(clippy::many_single_char_names)]
pub fn a_hset2(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let raw = a_half_second(context, x, false);
    let (a, b) = a_half_ftz(context, x, raw);
    let p = a_pred(context, x, 87, 90, false);
    let bop = decode_bool_op(x.bits(69, 71));
    let cmp_op = decode_fcomp(x.bits(76, 80));
    let true_val = if x.bit(71) { 0x3c00 } else { 0xffff };

    let mut res = const_val(0);
    for i in 0..2usize {
        let cmp = get_fp_comparison(context, cmp_op, a[i], b[i], Instruction::FP32);
        let cond = get_pred_logical_op(context, bop, cmp, p);
        let v = context.conditional_select(cond, const_val(true_val), const_val(0));
        let placed = if i == 0 {
            v
        } else {
            context.shift_left(v, const_val(16))
        };
        res = context.bitwise_or(res, placed);
    }
    a_set(context, x, res, false);
}

fn a_bf16_min_max(
    context: &mut EmitterContext,
    a: Operand,
    b: Operand,
    p: Operand,
    nan_wins: bool,
) -> Operand {
    let key = |ctx: &mut EmitterContext, v: Operand| -> Operand {
        let sign_mask = ctx.shift_right_s32(v, const_val(31));
        let mag_flip = ctx.shift_right_u32(sign_mask, const_val(1));
        ctx.bitwise_exclusive_or(v, mag_flip)
    };
    let is_nan = |ctx: &mut EmitterContext, v: Operand| -> Operand {
        let mag = ctx.bitwise_and(v, const_val(0x7fff_ffff));
        ctx.i_compare_greater_unsigned(mag, const_val(0x7f80_0000))
    };

    let ka = key(context, a);
    let kb = key(context, b);
    let pick_a = if p.op_type == OperandType::Constant {
        if p.value != 0 {
            context.i_compare_less(ka, kb)
        } else {
            context.i_compare_greater(ka, kb)
        }
    } else {
        let lt = context.i_compare_less(ka, kb);
        let not_p = context.bitwise_not(p);
        context.bitwise_exclusive_or(lt, not_p)
    };

    let mut r = context.conditional_select(pick_a, a, b);
    let a_nan = is_nan(context, a);
    let b_nan = is_nan(context, b);
    let canon = const_val(0x7fff_0000);

    if nan_wins {
        let any = context.bitwise_or(a_nan, b_nan);
        return context.conditional_select(any, canon, r);
    }

    let r_b = context.conditional_select(b_nan, a, r);
    r = context.conditional_select(a_nan, b, r_b);
    let both = context.bitwise_and(a_nan, b_nan);
    context.conditional_select(both, canon, r)
}

pub fn a_hmnmx2(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let nan = x.bit(81);
    let bf16 = x.bit(85);
    let p = a_pred(context, x, 87, 90, false);

    if bf16 {
        let (fa, fb) = a_half_second(context, x, true);
        let lo = a_bf16_min_max(context, fa[0], fb[0], p, nan);
        let hi = a_bf16_min_max(context, fa[1], fb[1], p, nan);
        let lo_shr = context.shift_right_u32(lo, const_val(16));
        let hi_msk = context.bitwise_and(hi, const_val(0xffff_0000u32 as i32));
        let res = context.bitwise_or(lo_shr, hi_msk);
        a_set(context, x, res, false);
        return;
    }

    let raw = a_half_second(context, x, false);
    let (a, b) = a_half_ftz(context, x, raw);
    let r0 = fp_min_max(context, p, a[0], b[0]);
    let r1 = fp_min_max(context, p, a[1], b[1]);
    let mut res = context.pack_half_2x16(r0, r1);

    if nan {
        for i in 0..2i32 {
            let a_nan = context.is_nan(a[i as usize], Instruction::FP32);
            let b_nan = context.is_nan(b[i as usize], Instruction::FP32);
            let any = context.bitwise_or(a_nan, b_nan);
            let keep = const_val(if i == 0 {
                0xffff_0000u32 as i32
            } else {
                0xffff
            });
            let kept = context.bitwise_and(res, keep);
            let replaced = context.bitwise_or(kept, const_val(0x7fff << (16 * i)));
            res = context.conditional_select(any, replaced, res);
        }
    }

    a_set(context, x, res, false);
}
