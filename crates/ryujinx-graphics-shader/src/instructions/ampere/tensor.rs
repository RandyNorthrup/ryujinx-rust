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
use crate::enums::TargetLanguage;
use crate::instructions::inst_emit_alu_helper::get_pred_logical_op;
use crate::instructions::inst_emit_float_comparison::get_fp_comparison;
use crate::instructions::inst_emit_move::emit_load_subgroup_lane_id;
use crate::ir::{
    Instruction, Operand, OperandType, Operation, RegisterType, StorageKind, register_consts,
};
use crate::translation::emitter_context::{
    EmitterContext, IR_TRUE, const_val, label, local, register,
};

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

/// Returns `true` if a host subgroup has the lanes of a guest warp, so that operations on all
/// lanes of a subgroup do the same as those of the guest.
fn a_subgroup_is_warp(context: &EmitterContext) -> bool {
    context.gpu_accessor().query_host_subgroup_size() == 32
}

pub fn a_redux(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let op = x.bits(78, 81);
    let signed = x.bit(73);
    let (inst, identity) = match op {
        0 => (Instruction::BITWISE_AND, -1),
        1 => (Instruction::BITWISE_OR, 0),
        2 => (Instruction::BITWISE_EXCLUSIVE_OR, 0),
        3 => (Instruction::ADD, 0),
        4 if signed => (Instruction::MINIMUM, i32::MAX),
        4 => (Instruction::MINIMUM_U32, -1),
        5 if signed => (Instruction::MAXIMUM, i32::MIN),
        5 => (Instruction::MAXIMUM_U32, 0),
        _ => {
            a_fail(context, &format!("REDUX operation {op}"));
            return;
        }
    };

    let src = a_gpr(x.ra());
    let is_native = a_subgroup_is_warp(context)
        && context.options.target_language == TargetLanguage::Spirv
        && context
            .gpu_accessor()
            .query_host_supports_subgroup_arithmetic();
    let res = if is_native {
        context.subgroup_reduce(inst, src)
    } else {
        a_reduce_lanes(context, inst, identity, src)
    };

    let urd = x.bits(16, 22);
    if urd != register_consts::UNIFORM_ZERO_INDEX {
        context.copy_to(register(urd, RegisterType::Uniform), res);
    }
}

/// Combines the values of all active lanes with `inst`, one after the other.
fn a_reduce_lanes(
    context: &mut EmitterContext,
    inst: Instruction,
    identity: i32,
    src: Operand,
) -> Operand {
    let active = context.ballot(const_val(IR_TRUE), 0);
    let mut acc = const_val(identity);

    for lane in 0..32i32 {
        let v = context.shuffle(src, const_val(lane));
        let shifted = context.shift_right_u32(active, const_val(lane));
        let bit = context.bitwise_and(shifted, const_val(1));
        let on = context.i_compare_not_equal(bit, const_val(0));
        let r = if lane == 0 {
            v
        } else {
            let r = local();
            context.add(inst, Some(r), &[acc, v]);
            r
        };
        acc = context.conditional_select(on, r, acc);
    }
    acc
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
    let is_native = a_subgroup_is_warp(context);

    let (res, all) = if any {
        let same = if is_native {
            a_match_groups(context, lo, hi, active)
        } else {
            a_match_lanes(context, lo, hi, active)
        };
        (same, None)
    } else {
        let all = if is_native {
            let first = context.find_lsb(active);
            let eq = a_equals_lane(context, lo, hi, first);
            context.vote_all(eq)
        } else {
            let same = a_match_lanes(context, lo, hi, active);
            context.i_compare_equal(same, active)
        };
        let res = context.conditional_select(all, active, const_val(0));
        (res, Some(all))
    };

    if x.rd() < register_consts::REGISTER_ZERO_INDEX {
        context.copy_to(register(x.rd(), RegisterType::Gpr), res);
    }
    if let Some(all) = all {
        a_set_pred(context, x.bits(81, 84), all, false);
    }
}

/// Returns `true` if the value of this lane is the same as that of `lane`.
fn a_equals_lane(
    context: &mut EmitterContext,
    lo: Operand,
    hi: Option<Operand>,
    lane: Operand,
) -> Operand {
    let s_lo = context.shuffle(lo, lane);
    let eq = context.i_compare_equal(s_lo, lo);
    let Some(h) = hi else {
        return eq;
    };
    let s_hi = context.shuffle(h, lane);
    let eq_hi = context.i_compare_equal(s_hi, h);
    context.bitwise_and(eq, eq_hi)
}

/// Returns the mask of `active` lanes with the value of this lane, from a comparison with
/// every lane.
fn a_match_lanes(
    context: &mut EmitterContext,
    lo: Operand,
    hi: Option<Operand>,
    active: Operand,
) -> Operand {
    let mut same = const_val(0);
    for lane in 0..32i32 {
        let eq = a_equals_lane(context, lo, hi, const_val(lane));
        let bit = context.conditional_select(eq, const_val(1i32 << lane), const_val(0));
        same = context.bitwise_or(same, bit);
    }
    context.bitwise_and(same, active)
}

/// Returns the mask of `active` lanes with the value of this lane, from a loop with one
/// iteration for each different value.
///
/// An iteration finds all lanes with the value of the first lane that is left. The lanes
/// that are done stay in the loop, so its branch is the same for all lanes.
fn a_match_groups(
    context: &mut EmitterContext,
    lo: Operand,
    hi: Option<Operand>,
    active: Operand,
) -> Operand {
    let left_reg = context.next_shadow_register();
    context.copy_to(left_reg, active);
    let same_reg = context.next_shadow_register();
    context.copy_to(same_reg, const_val(0));
    let lbl_loop = label();
    context.mark_label(lbl_loop);
    let left = context.copy(left_reg);
    let cur_same = context.copy(same_reg);

    let first = context.find_lsb(left);
    let eq = a_equals_lane(context, lo, hi, first);
    let group = context.ballot(eq, 0);
    let same = context.conditional_select(eq, group, cur_same);
    context.copy_to(same_reg, same);

    // The first lane is always done, so the loop ends after at most 32 iterations.
    let left_m1 = context.i_subtract(left, const_val(1));
    let others = context.bitwise_and(left, left_m1);
    let not_group = context.bitwise_not(group);
    let next_left = context.bitwise_and(others, not_group);
    context.copy_to(left_reg, next_left);
    let done = context.i_compare_equal(next_left, const_val(0));
    context.branch_if_false(lbl_loop, done);
    same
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

#[cfg(test)]
mod tests {
    use std::sync::{Arc, mpsc};
    use std::thread;

    use super::*;
    use crate::descriptors::SetBindingPair;
    use crate::gpu_accessor::{GpuAccessor, NullGpuAccessor};
    use crate::instructions::ampere::get_op;
    use crate::ir::IrNode;
    use crate::ir::interpreter::{self, Values, truth};

    /// A host with a subgroup size, and with or without subgroup arithmetic.
    struct SubgroupAccessor {
        size: i32,
        arithmetic: bool,
    }

    impl GpuAccessor for SubgroupAccessor {
        fn get_code(&self, _address: u64, _minimum_size: i32) -> &[u64] {
            &[]
        }

        fn query_host_subgroup_size(&self) -> i32 {
            self.size
        }

        fn query_host_supports_subgroup_arithmetic(&self) -> bool {
            self.arithmetic
        }

        fn create_constant_buffer_binding(&self, index: i32) -> SetBindingPair {
            NullGpuAccessor.create_constant_buffer_binding(index)
        }

        fn create_image_binding(&self, count: i32, is_buffer: bool) -> SetBindingPair {
            NullGpuAccessor.create_image_binding(count, is_buffer)
        }

        fn create_storage_buffer_binding(&self, index: i32) -> SetBindingPair {
            NullGpuAccessor.create_storage_buffer_binding(index)
        }

        fn create_texture_binding(&self, count: i32, is_buffer: bool) -> SetBindingPair {
            NullGpuAccessor.create_texture_binding(count, is_buffer)
        }

        fn query_sampler_array_length_from_pool(&self) -> i32 {
            NullGpuAccessor.query_sampler_array_length_from_pool()
        }

        fn query_texture_array_length_from_buffer(&self, slot: i32) -> i32 {
            NullGpuAccessor.query_texture_array_length_from_buffer(slot)
        }

        fn query_texture_array_length_from_pool(&self) -> i32 {
            NullGpuAccessor.query_texture_array_length_from_pool()
        }
    }

    const NATIVE: SubgroupAccessor = SubgroupAccessor {
        size: 32,
        arithmetic: true,
    };
    const NO_ARITHMETIC: SubgroupAccessor = SubgroupAccessor {
        size: 32,
        arithmetic: false,
    };
    const NARROW: SubgroupAccessor = SubgroupAccessor {
        size: 16,
        arithmetic: true,
    };

    const SIGNED: u128 = 1 << 73;
    const WIDE: u128 = 1 << 73;
    const ANY: u128 = 1 << 79;

    /// `REDUX.<op> UR5, R0`.
    fn redux(op: u128) -> u128 {
        0x3c4 | (5 << 16) | (op << 78)
    }

    /// `MATCH.ALL R3, P2, R0`.
    const MATCH_ALL: u128 = 0x3a1 | (3 << 16) | (2 << 81);

    fn emit(host: SubgroupAccessor, language: TargetLanguage, inst: u128) -> Vec<IrNode> {
        let mut context = EmitterContext::new();
        context.set_gpu_accessor(Arc::new(host));
        context.options.target_language = language;
        context.curr_op = get_op(0, inst as u64, (inst >> 64) as u64);
        if inst & 0xfff == 0x3c4 {
            a_redux(&mut context);
        } else {
            a_match(&mut context);
        }
        context.get_operations()
    }

    fn count(code: &[IrNode], inst: Instruction) -> usize {
        code.iter().filter(|node| node.inst() == Some(inst)).count()
    }

    /// Runs the code in all `lanes` together, and returns their values.
    fn run_lanes(code: &[IrNode], lanes: &[(u32, Values)]) -> Vec<Values> {
        thread::scope(|scope| {
            let mut channels = Vec::new();
            let mut threads = Vec::new();
            for (_, values) in lanes {
                let (op_sender, ops) = mpsc::channel::<(Operation, Vec<u32>)>();
                let (results, result_receiver) = mpsc::channel();
                channels.push((ops, results));
                let mut values = values.clone();
                threads.push(scope.spawn(move || {
                    interpreter::run_with_memory(code, &mut values, &mut |op, src| {
                        op_sender.send((op.clone(), src.to_vec())).expect("send");
                        result_receiver.recv().expect("result")
                    });
                    values
                }));
            }

            loop {
                let ops: Vec<_> = channels
                    .iter()
                    .filter_map(|(ops, _)| ops.recv().ok())
                    .collect();
                if ops.is_empty() {
                    break;
                }
                assert_eq!(ops.len(), lanes.len(), "not all lanes run the same code");
                let ballot = lanes
                    .iter()
                    .zip(&ops)
                    .filter(|(_, (_, src))| src[0] != 0)
                    .fold(0, |mask, ((lane, _), _)| mask | (1 << lane));
                for ((op, src), (_, results)) in ops.iter().zip(&channels) {
                    let result = match op.inst {
                        Instruction::BALLOT => ballot,
                        Instruction::VOTE_ALL => truth(ops.iter().all(|(_, src)| src[0] != 0)),
                        Instruction::SHUFFLE => lanes
                            .iter()
                            .position(|&(lane, _)| lane == src[1])
                            // The values of other lanes are undefined.
                            .map_or(0xdead_beef, |position| ops[position].1[0]),
                        Instruction::SUBGROUP_REDUCE => {
                            let inst = Instruction::from_bits_retain(op.index as u32);
                            ops.iter()
                                .map(|(_, src)| src[0])
                                .reduce(|a, b| interpreter::evaluate(inst, &[a, b]))
                                .expect("lane")
                        }
                        inst => panic!("unexpected operation {inst:?}"),
                    };
                    results.send(result).expect("send");
                }
            }
            threads
                .into_iter()
                .map(|thread| thread.join().expect("lane"))
                .collect()
        })
    }

    /// The masks of active lanes that the tests use.
    const ACTIVE: [u32; 5] = [u32::MAX, 1, 1 << 31, 0x0ff0_a5c2, 0x8000_0001];

    /// The values of `R0` and `R1` for the lanes in `active`.
    fn lanes(active: u32, value: impl Fn(u32) -> [u32; 2]) -> Vec<(u32, Values)> {
        (0..32)
            .filter(|lane| active & (1 << lane) != 0)
            .map(|lane| {
                let registers = [0, 1].map(|index| register(index, RegisterType::Gpr));
                (lane, registers.into_iter().zip(value(lane)).collect())
            })
            .collect()
    }

    #[test]
    fn redux_is_one_operation_with_subgroup_arithmetic() {
        let spirv = TargetLanguage::Spirv;
        for op in 0..6 {
            for inst in [redux(op), redux(op) | SIGNED] {
                let code = emit(NATIVE, spirv, inst);
                // The other operation writes the uniform register.
                assert_eq!(code.len(), 2);
                assert_eq!(count(&code, Instruction::SUBGROUP_REDUCE), 1);

                for (host, language) in [
                    (NO_ARITHMETIC, spirv),
                    (NARROW, spirv),
                    (NATIVE, TargetLanguage::Glsl),
                ] {
                    let code = emit(host, language, inst);
                    assert_eq!(count(&code, Instruction::SUBGROUP_REDUCE), 0);
                    assert_eq!(count(&code, Instruction::SHUFFLE), 32);
                    assert_eq!(code.len(), 1 + 6 * 32 - 1 + 1);
                }
            }
        }
    }

    #[test]
    fn redux_has_the_same_result_with_and_without_subgroup_arithmetic() {
        let result = register(5, RegisterType::Uniform);
        let value = |lane: u32| [0x9e37_79b9u32.wrapping_mul(lane + 3) | 0x10, 0];
        for op in 0..6 {
            for is_signed in [false, true] {
                let inst = redux(op) | if is_signed { SIGNED } else { 0 };
                let native = emit(NATIVE, TargetLanguage::Spirv, inst);
                let shuffles = emit(NO_ARITHMETIC, TargetLanguage::Spirv, inst);
                for active in ACTIVE {
                    let lanes = lanes(active, value);
                    let values = (0..32)
                        .filter(|lane| active & (1 << lane) != 0)
                        .map(|lane| value(lane)[0]);
                    let expected = values.reduce(|a, b| match (op, is_signed) {
                        (0, _) => a & b,
                        (1, _) => a | b,
                        (2, _) => a ^ b,
                        (3, _) => a.wrapping_add(b),
                        (4, false) => a.min(b),
                        (4, true) => (a as i32).min(b as i32) as u32,
                        (_, false) => a.max(b),
                        (_, true) => (a as i32).max(b as i32) as u32,
                    });
                    for code in [&native, &shuffles] {
                        for values in run_lanes(code, &lanes) {
                            assert_eq!(Some(values[&result]), expected, "{op} {active:#x}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn match_does_not_read_every_lane_of_a_full_subgroup() {
        for language in [TargetLanguage::Spirv, TargetLanguage::Glsl] {
            for (inst, words) in [
                (MATCH_ALL, 1),
                (MATCH_ALL | WIDE, 2),
                (MATCH_ALL | ANY, 1),
                (MATCH_ALL | ANY | WIDE, 2),
            ] {
                let code = emit(NO_ARITHMETIC, language, inst);
                assert_eq!(count(&code, Instruction::SHUFFLE), words);
                assert!(code.len() <= 24, "{} operations", code.len());
                let code = emit(NARROW, language, inst);
                assert_eq!(count(&code, Instruction::SHUFFLE), 32 * words);
                assert!(code.len() > 4 * 32);
            }
        }
    }

    #[test]
    fn match_finds_the_lanes_with_the_same_value() {
        let patterns: [fn(u32) -> [u32; 2]; 6] = [
            |_| [7, 9],
            |lane| [lane % 3, 9],
            |lane| [lane, 9],
            // Only the high words are different.
            |lane| [7, lane / 8],
            // One lane is different.
            |lane| [u32::from(lane == 31), 0],
            // Not equal as floats, or equal with other bits.
            |lane| [[0x7fc0_0000, 0, 1 << 31][lane as usize % 3], 0],
        ];
        for value in patterns {
            for active in ACTIVE {
                let lanes = lanes(active, value);
                for inst in [0, WIDE, ANY, ANY | WIDE].map(|flags| MATCH_ALL | flags) {
                    let words = if inst & WIDE == 0 { 1 } else { 2 };
                    let same = |lane: u32| {
                        (0..32)
                            .filter(|other| active & (1 << other) != 0)
                            .filter(|&other| value(other)[..words] == value(lane)[..words])
                            .fold(0, |mask, other| mask | (1 << other))
                    };
                    for host in [NO_ARITHMETIC, NARROW] {
                        let code = emit(host, TargetLanguage::Spirv, inst);
                        for ((lane, _), values) in lanes.iter().zip(run_lanes(&code, &lanes)) {
                            let result = values[&register(3, RegisterType::Gpr)];
                            let predicate = values.get(&register(2, RegisterType::Predicate));
                            let same = same(*lane);
                            if inst & ANY != 0 {
                                assert_eq!((result, predicate), (same, None));
                            } else {
                                let all = same == active;
                                assert_eq!(result, if all { active } else { 0 });
                                assert_eq!(predicate, Some(&truth(all)));
                            }
                        }
                    }
                }
            }
        }
    }
}
