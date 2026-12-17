// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! On-demand generation of built-in helper IR functions.
//!
//! Manages lazy creation of helper functions such as double-to-float
//! conversion, shared-memory atomics, subgroup shuffles, and render-scale
//! texel fetch / texture size helpers.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_lines
)]

use std::collections::HashMap;

use crate::enums::ShaderStage;
use crate::ir::{Instruction, IoVariable, IrFunction, Operand, StorageKind};
use crate::translation::control_flow_graph::ControlFlowGraph;
use crate::translation::emitter_context::{EmitterContext, argument, const_f, const_val, label};
use crate::translation::helper_function_name::HelperFunctionName;

// ---------------------------------------------------------------------------
// Support-buffer field indices (must match `GetStructureType` layout)
// ---------------------------------------------------------------------------

/// Field index for `FragmentRenderScaleCount` inside the support UBO.
const SUPPORT_BUFFER_FIELD_FRAGMENT_RENDER_SCALE_COUNT: i32 = 4;

/// Field index for `RenderScale` array inside the support UBO.
const SUPPORT_BUFFER_FIELD_RENDER_SCALE: i32 = 5;

// ---------------------------------------------------------------------------
// HelperFunctionManager
// ---------------------------------------------------------------------------

/// Manages lazy generation of built-in helper IR functions.
pub struct HelperFunctionManager {
    function_list: Vec<IrFunction>,
    function_ids: HashMap<i32, usize>,
    stage: ShaderStage,
}

impl HelperFunctionManager {
    /// Creates a new manager backed by the given function list.
    #[must_use]
    pub fn new(function_list: Vec<IrFunction>, stage: ShaderStage) -> Self {
        Self {
            function_list,
            function_ids: HashMap::new(),
            stage,
        }
    }

    /// Appends a function and returns its index.
    pub fn add_function(&mut self, function: IrFunction) -> usize {
        let id = self.function_list.len();
        self.function_list.push(function);
        id
    }

    /// Returns the mutable function list (for external consumption).
    pub const fn function_list_mut(&mut self) -> &mut Vec<IrFunction> {
        &mut self.function_list
    }

    /// Consumes the manager and returns the accumulated function list.
    #[must_use]
    pub fn into_function_list(self) -> Vec<IrFunction> {
        self.function_list
    }

    /// Gets or creates a helper function by name (no extra id).
    pub fn get_or_create_function_id(&mut self, name: HelperFunctionName) -> usize {
        let key = name as i32;
        if let Some(&id) = self.function_ids.get(&key) {
            return id;
        }
        let func = self.generate_function(name);
        let id = self.add_function(func);
        self.function_ids.insert(key, id);
        id
    }

    /// Gets or creates a helper function by name + extra id (shifted into
    /// upper bits of the key).
    pub fn get_or_create_function_id_with_id(
        &mut self,
        name: HelperFunctionName,
        id: i32,
    ) -> usize {
        let key = name as i32 | (id << 16);
        if let Some(&fid) = self.function_ids.get(&key) {
            return fid;
        }
        let func = Self::generate_function_with_id(name, id);
        let fid = self.add_function(func);
        self.function_ids.insert(key, fid);
        fid
    }

    /// Gets or creates a shuffle helper parameterised by subgroup size.
    pub fn get_or_create_shuffle_function_id(
        &mut self,
        name: HelperFunctionName,
        subgroup_size: i32,
    ) -> usize {
        let key = name as i32;
        if let Some(&id) = self.function_ids.get(&key) {
            return id;
        }
        let func = Self::generate_shuffle_function(name, subgroup_size);
        let id = self.add_function(func);
        self.function_ids.insert(key, id);
        id
    }

    // -----------------------------------------------------------------------
    // Dispatch (no extra id)
    // -----------------------------------------------------------------------

    fn generate_function(&self, name: HelperFunctionName) -> IrFunction {
        match name {
            HelperFunctionName::ConvertDoubleToFloat => generate_convert_double_to_float(),
            HelperFunctionName::ConvertFloatToDouble => generate_convert_float_to_double(),
            HelperFunctionName::TexelFetchScale => self.generate_texel_fetch_scale(),
            HelperFunctionName::TextureSizeUnscale => self.generate_texture_size_unscale(),
            _ => panic!("Invalid function name {name:?}"),
        }
    }

    fn generate_function_with_id(name: HelperFunctionName, id: i32) -> IrFunction {
        match name {
            HelperFunctionName::SharedAtomicMaxS32 => generate_shared_atomic_signed(id, false),
            HelperFunctionName::SharedAtomicMinS32 => generate_shared_atomic_signed(id, true),
            HelperFunctionName::SharedStore8 => generate_shared_store(id, 8),
            HelperFunctionName::SharedStore16 => generate_shared_store(id, 16),
            _ => panic!("Invalid function name {name:?}"),
        }
    }

    fn generate_shuffle_function(name: HelperFunctionName, subgroup_size: i32) -> IrFunction {
        match name {
            HelperFunctionName::Shuffle => generate_shuffle(subgroup_size),
            HelperFunctionName::ShuffleDown => generate_shuffle_down(subgroup_size),
            HelperFunctionName::ShuffleUp => generate_shuffle_up(subgroup_size),
            HelperFunctionName::ShuffleXor => generate_shuffle_xor(subgroup_size),
            _ => panic!("Invalid function name {name:?}"),
        }
    }

    // -----------------------------------------------------------------------
    // TexelFetchScale (instance method -- needs stage)
    // -----------------------------------------------------------------------

    fn generate_texel_fetch_scale(&self) -> IrFunction {
        let mut ctx = EmitterContext::new();

        let input = argument(0);
        let sampler_index = argument(1);
        let index = self.get_scale_index(&mut ctx, sampler_index);

        let scale = ctx.load_binding_2(
            StorageKind::ConstantBuffer,
            0,
            const_val(SUPPORT_BUFFER_FIELD_RENDER_SCALE),
            index,
        );

        let scale_is_one = ctx.fp_compare_equal(scale, const_f(1.0), Instruction::FP32);
        let lbl_scale_not_one = label();
        ctx.branch_if_false(lbl_scale_not_one, scale_is_one);
        ctx.return_val(input);
        ctx.mark_label(lbl_scale_not_one);

        let in_arguments_count = if self.stage == ShaderStage::Fragment {
            let scale_lt_zero = ctx.fp_compare_less(scale, const_f(0.0), Instruction::FP32);
            let lbl_scale_ge_zero = label();
            ctx.branch_if_false(lbl_scale_ge_zero, scale_lt_zero);

            let neg_scale = ctx.fp_negate(scale, Instruction::FP32);
            let input_fp = ctx.i_convert_s32_to_fp32(input);
            let input_scaled = ctx.fp_multiply(input_fp, neg_scale, Instruction::FP32);
            let frag_coord_x = ctx.load_io_indexed(
                StorageKind::Input,
                &[const_val(IoVariable::FragmentCoord as i32), const_val(0)],
            );
            let frag_coord_y = ctx.load_io_indexed(
                StorageKind::Input,
                &[const_val(IoVariable::FragmentCoord as i32), const_val(1)],
            );
            let frag_coord = ctx.conditional_select(argument(2), frag_coord_y, frag_coord_x);
            let input_bias = ctx.fp_modulo(frag_coord, neg_scale, Instruction::FP32);
            let input_with_bias = ctx.fp_add(input_scaled, input_bias, Instruction::FP32);

            let ret_val = ctx.fp32_convert_to_s32(input_with_bias);
            ctx.return_val(ret_val);
            ctx.mark_label(lbl_scale_ge_zero);

            3
        } else {
            2
        };

        let input_fp2 = ctx.i_convert_s32_to_fp32(input);
        let input_scaled2 = ctx.fp_multiply(input_fp2, scale, Instruction::FP32);
        let ret_val2 = ctx.fp32_convert_to_s32(input_scaled2);
        ctx.return_val(ret_val2);

        build_function(ctx, "TexelFetchScale", true, in_arguments_count, 0)
    }

    // -----------------------------------------------------------------------
    // TextureSizeUnscale (instance method -- needs stage)
    // -----------------------------------------------------------------------

    fn generate_texture_size_unscale(&self) -> IrFunction {
        let mut ctx = EmitterContext::new();

        let input = argument(0);
        let sampler_index = argument(1);
        let index = self.get_scale_index(&mut ctx, sampler_index);

        let raw_scale = ctx.load_binding_2(
            StorageKind::ConstantBuffer,
            0,
            const_val(SUPPORT_BUFFER_FIELD_RENDER_SCALE),
            index,
        );
        let scale = ctx.fp_absolute(raw_scale, Instruction::FP32);

        let scale_is_one = ctx.fp_compare_equal(scale, const_f(1.0), Instruction::FP32);
        let lbl_scale_not_one = label();
        ctx.branch_if_false(lbl_scale_not_one, scale_is_one);
        ctx.return_val(input);
        ctx.mark_label(lbl_scale_not_one);

        let input_fp = ctx.i_convert_s32_to_fp32(input);
        let input_unscaled = ctx.fp_divide(input_fp, scale, Instruction::FP32);
        let ret_val = ctx.fp32_convert_to_s32(input_unscaled);
        ctx.return_val(ret_val);

        build_function(ctx, "TextureSizeUnscale", true, 2, 0)
    }

    // -----------------------------------------------------------------------
    // GetScaleIndex helper
    // -----------------------------------------------------------------------

    fn get_scale_index(&self, ctx: &mut EmitterContext, index: Operand) -> Operand {
        match self.stage {
            ShaderStage::Vertex => {
                let frag_scale_count = ctx.load_binding_1(
                    StorageKind::ConstantBuffer,
                    0,
                    const_val(SUPPORT_BUFFER_FIELD_FRAGMENT_RENDER_SCALE_COUNT),
                );
                let sum = ctx.i_add(index, frag_scale_count);
                ctx.i_add(const_val(1), sum)
            }
            _ => ctx.i_add(const_val(1), index),
        }
    }
}

// ===========================================================================
// Free-standing generator functions
// ===========================================================================

// ---------------------------------------------------------------------------
// ConvertDoubleToFloat
// ---------------------------------------------------------------------------

fn generate_convert_double_to_float() -> IrFunction {
    let mut ctx = EmitterContext::new();

    let value_low = argument(0);
    let value_high = argument(1);

    let mantissa_low = ctx.bitwise_and(value_low, const_val((1 << 22) - 1));
    let mut mantissa = ctx.shift_right_u32(value_low, const_val(22));

    let high_masked = ctx.bitwise_and(value_high, const_val(0x000f_ffff));
    let high_shifted = ctx.shift_left(high_masked, const_val(10));
    mantissa = ctx.bitwise_or(mantissa, high_shifted);
    let ml_sel = ctx.conditional_select(mantissa_low, const_val(1), const_val(0));
    mantissa = ctx.bitwise_or(mantissa, ml_sel);

    let high_shr = ctx.shift_right_u32(value_high, const_val(20));
    let mut exp = ctx.bitwise_and(high_shr, const_val(0x7ff));
    let sign = ctx.shift_right_s32(value_high, const_val(31));

    let result_sign = ctx.shift_left(sign, const_val(31));

    let not_zero = ctx.bitwise_or(mantissa, exp);

    let lbl_not_zero = label();
    ctx.branch_if_true(lbl_not_zero, not_zero);
    ctx.return_val(result_sign);
    ctx.mark_label(lbl_not_zero);

    let not_nan_or_inf = ctx.i_compare_not_equal(exp, const_val(0x7ff));

    mantissa = ctx.bitwise_or(mantissa, const_val(0x4000_0000));
    exp = ctx.i_subtract(exp, const_val(0x381));

    // Note: Overflow cases are not handled and might produce incorrect results.

    let round_bits = ctx.bitwise_and(mantissa, const_val(0x7f));
    let round_bits_xor64 = ctx.bitwise_exclusive_or(round_bits, const_val(0x40));
    let m_plus = ctx.i_add(mantissa, const_val(0x40));
    mantissa = ctx.shift_right_u32(m_plus, const_val(7));
    let rb_sel = ctx.conditional_select(round_bits_xor64, const_val(!0), const_val(!1));
    mantissa = ctx.bitwise_and(mantissa, rb_sel);

    exp = ctx.conditional_select(mantissa, exp, const_val(0));
    exp = ctx.conditional_select(not_nan_or_inf, exp, const_val(0xff));

    let exp_shifted = ctx.shift_left(exp, const_val(23));
    let sum1 = ctx.i_add(mantissa, exp_shifted);
    let result = ctx.i_add(sum1, result_sign);

    ctx.return_val(result);

    build_function(ctx, "ConvertDoubleToFloat", true, 2, 0)
}

// ---------------------------------------------------------------------------
// ConvertFloatToDouble
// ---------------------------------------------------------------------------

fn generate_convert_float_to_double() -> IrFunction {
    let mut ctx = EmitterContext::new();

    let value = argument(0);

    let mut mantissa = ctx.bitwise_and(value, const_val(0x007f_ffff));
    let val_shr = ctx.shift_right_u32(value, const_val(23));
    let mut exp = ctx.bitwise_and(val_shr, const_val(0xff));
    let sign = ctx.shift_right_s32(value, const_val(31));

    let not_nan_or_inf = ctx.i_compare_not_equal(exp, const_val(0xff));
    let exp_not_zero = ctx.i_compare_not_equal(exp, const_val(0));
    let m_eq_zero = ctx.i_compare_equal(mantissa, const_val(0));
    let not_denorm = ctx.bitwise_or(exp_not_zero, m_eq_zero);

    exp = ctx.i_add(exp, const_val(0x380));

    let msb = ctx.find_msb_u32(mantissa);
    let shift_dist = ctx.i_subtract(const_val(32), msb);
    let sub1 = ctx.i_subtract(const_val(1), shift_dist);
    let norm_exp = ctx.i_subtract(sub1, const_val(1));
    let norm_mant = ctx.shift_left(mantissa, shift_dist);

    exp = ctx.conditional_select(not_nan_or_inf, exp, const_val(0x7ff));
    exp = ctx.conditional_select(not_denorm, exp, norm_exp);
    mantissa = ctx.conditional_select(exp_not_zero, mantissa, norm_mant);

    let result_low = ctx.shift_left(mantissa, const_val(29));
    let mut result_high = ctx.shift_right_u32(mantissa, const_val(3));

    let exp_shifted = ctx.shift_left(exp, const_val(20));
    result_high = ctx.i_add(result_high, exp_shifted);
    let sign_shifted = ctx.shift_left(sign, const_val(31));
    result_high = ctx.i_add(result_high, sign_shifted);

    ctx.copy_to(argument(1), result_low);
    ctx.copy_to(argument(2), result_high);
    ctx.return_void();

    build_function(ctx, "ConvertFloatToDouble", false, 1, 2)
}

// ---------------------------------------------------------------------------
// SharedAtomicSigned (max / min)
// ---------------------------------------------------------------------------

fn generate_shared_atomic_signed(id: i32, is_min: bool) -> IrFunction {
    let mut ctx = EmitterContext::new();

    let word_offset = argument(0);
    let value = argument(1);

    let result = generate_shared_atomic_cas_loop(&mut ctx, word_offset, id, |ctx_inner, mem| {
        if is_min {
            ctx_inner.i_minimum_s32(mem, value)
        } else {
            ctx_inner.i_maximum_s32(mem, value)
        }
    });

    ctx.return_val(result);

    let name = if is_min {
        format!("SharedAtomicMin_{id}")
    } else {
        format!("SharedAtomicMax_{id}")
    };
    build_function(ctx, &name, true, 2, 0)
}

// ---------------------------------------------------------------------------
// SharedStore (8 / 16 bit)
// ---------------------------------------------------------------------------

fn generate_shared_store(id: i32, bit_size: i32) -> IrFunction {
    let mut ctx = EmitterContext::new();

    let offset = argument(0);
    let value = argument(1);

    let word_offset = ctx.shift_right_u32(offset, const_val(2));
    let bit_offset = get_bit_offset(&mut ctx, offset);

    generate_shared_atomic_cas_loop(&mut ctx, word_offset, id, |ctx_inner, mem| {
        ctx_inner.bitfield_insert(mem, value, bit_offset, const_val(bit_size))
    });

    ctx.return_void();

    let name = format!("SharedStore{bit_size}_{id}");
    build_function(ctx, &name, false, 2, 0)
}

// ---------------------------------------------------------------------------
// Shuffle variants
// ---------------------------------------------------------------------------

fn generate_shuffle(subgroup_size: i32) -> IrFunction {
    let mut ctx = EmitterContext::new();

    let value = argument(0);
    let index = argument(1);
    let mask = argument(2);

    let clamp = ctx.bitwise_and(mask, const_val(0x1f));
    let mask_shr = ctx.shift_right_u32(mask, const_val(8));
    let seg_mask = ctx.bitwise_and(mask_shr, const_val(0x1f));
    let lane_id = generate_load_subgroup_lane_id(&mut ctx, subgroup_size);
    let min_thread_id = ctx.bitwise_and(lane_id, seg_mask);
    let not_seg = ctx.bitwise_not(seg_mask);
    let clamp_masked = ctx.bitwise_and(clamp, not_seg);
    let max_thread_id = ctx.bitwise_or(clamp_masked, min_thread_id);
    let not_seg2 = ctx.bitwise_not(seg_mask);
    let idx_masked = ctx.bitwise_and(index, not_seg2);
    let src_thread_id = ctx.bitwise_or(idx_masked, min_thread_id);
    let valid = ctx.i_compare_less_or_equal_unsigned(src_thread_id, max_thread_id);

    ctx.copy_to(argument(3), valid);

    let shuf_idx = generate_subgroup_shuffle_index(&mut ctx, src_thread_id, subgroup_size);
    let result = ctx.shuffle(value, shuf_idx);

    let ret = ctx.conditional_select(valid, result, value);
    ctx.return_val(ret);

    build_function(ctx, "Shuffle", true, 3, 1)
}

fn generate_shuffle_down(subgroup_size: i32) -> IrFunction {
    let mut ctx = EmitterContext::new();

    let value = argument(0);
    let index = argument(1);
    let mask = argument(2);

    let clamp = ctx.bitwise_and(mask, const_val(0x1f));
    let mask_shr = ctx.shift_right_u32(mask, const_val(8));
    let seg_mask = ctx.bitwise_and(mask_shr, const_val(0x1f));
    let lane_id = generate_load_subgroup_lane_id(&mut ctx, subgroup_size);
    let min_thread_id = ctx.bitwise_and(lane_id, seg_mask);
    let not_seg = ctx.bitwise_not(seg_mask);
    let clamp_masked = ctx.bitwise_and(clamp, not_seg);
    let max_thread_id = ctx.bitwise_or(clamp_masked, min_thread_id);
    let src_thread_id = ctx.i_add(lane_id, index);
    let valid = ctx.i_compare_less_or_equal_unsigned(src_thread_id, max_thread_id);

    ctx.copy_to(argument(3), valid);

    let shuf_idx = generate_subgroup_shuffle_index(&mut ctx, src_thread_id, subgroup_size);
    let result = ctx.shuffle(value, shuf_idx);

    let ret = ctx.conditional_select(valid, result, value);
    ctx.return_val(ret);

    build_function(ctx, "ShuffleDown", true, 3, 1)
}

fn generate_shuffle_up(subgroup_size: i32) -> IrFunction {
    let mut ctx = EmitterContext::new();

    let value = argument(0);
    let index = argument(1);
    let mask = argument(2);

    let seg_mask_raw = ctx.shift_right_u32(mask, const_val(8));
    let seg_mask = ctx.bitwise_and(seg_mask_raw, const_val(0x1f));
    let lane_id = generate_load_subgroup_lane_id(&mut ctx, subgroup_size);
    let min_thread_id = ctx.bitwise_and(lane_id, seg_mask);
    let src_thread_id = ctx.i_subtract(lane_id, index);
    let valid = ctx.i_compare_greater_or_equal(src_thread_id, min_thread_id);

    ctx.copy_to(argument(3), valid);

    let shuf_idx = generate_subgroup_shuffle_index(&mut ctx, src_thread_id, subgroup_size);
    let result = ctx.shuffle(value, shuf_idx);

    let ret = ctx.conditional_select(valid, result, value);
    ctx.return_val(ret);

    build_function(ctx, "ShuffleUp", true, 3, 1)
}

fn generate_shuffle_xor(subgroup_size: i32) -> IrFunction {
    let mut ctx = EmitterContext::new();

    let value = argument(0);
    let index = argument(1);
    let mask = argument(2);

    let clamp = ctx.bitwise_and(mask, const_val(0x1f));
    let mask_shr = ctx.shift_right_u32(mask, const_val(8));
    let seg_mask = ctx.bitwise_and(mask_shr, const_val(0x1f));
    let lane_id = generate_load_subgroup_lane_id(&mut ctx, subgroup_size);
    let min_thread_id = ctx.bitwise_and(lane_id, seg_mask);
    let not_seg = ctx.bitwise_not(seg_mask);
    let clamp_masked = ctx.bitwise_and(clamp, not_seg);
    let max_thread_id = ctx.bitwise_or(clamp_masked, min_thread_id);
    let src_thread_id = ctx.bitwise_exclusive_or(lane_id, index);
    let valid = ctx.i_compare_less_or_equal_unsigned(src_thread_id, max_thread_id);

    ctx.copy_to(argument(3), valid);

    let shuf_idx = generate_subgroup_shuffle_index(&mut ctx, src_thread_id, subgroup_size);
    let result = ctx.shuffle(value, shuf_idx);

    let ret = ctx.conditional_select(valid, result, value);
    ctx.return_val(ret);

    build_function(ctx, "ShuffleXor", true, 3, 1)
}

// ===========================================================================
// Shared helpers
// ===========================================================================

/// Loads the subgroup lane id, masking to 5 bits when subgroup size > 32.
fn generate_load_subgroup_lane_id(ctx: &mut EmitterContext, subgroup_size: i32) -> Operand {
    let lane_id = ctx.load_io(StorageKind::Input, IoVariable::SubgroupLaneId as i32, None);
    if subgroup_size <= 32 {
        lane_id
    } else {
        ctx.bitwise_and(lane_id, const_val(0x1f))
    }
}

/// For subgroup sizes > 32, ORs in the upper lane bits to form the
/// absolute shuffle index.
fn generate_subgroup_shuffle_index(
    ctx: &mut EmitterContext,
    src_thread_id: Operand,
    subgroup_size: i32,
) -> Operand {
    if subgroup_size <= 32 {
        return src_thread_id;
    }
    let lane_id = ctx.load_io(StorageKind::Input, IoVariable::SubgroupLaneId as i32, None);
    let upper_bits = ctx.bitwise_and(lane_id, const_val(0x60));
    ctx.bitwise_or(upper_bits, src_thread_id)
}

/// Extracts the bit offset within a 32-bit word for a byte address.
fn get_bit_offset(ctx: &mut EmitterContext, offset: Operand) -> Operand {
    let masked = ctx.bitwise_and(offset, const_val(3));
    ctx.shift_left(masked, const_val(3))
}

/// Generates a compare-and-swap loop over shared memory.
///
/// Calls `op_callback` with the current memory value; the callback returns
/// the desired new value.  Loops until the CAS succeeds.
fn generate_shared_atomic_cas_loop(
    ctx: &mut EmitterContext,
    word_offset: Operand,
    id: i32,
    op_callback: impl FnOnce(&mut EmitterContext, Operand) -> Operand,
) -> Operand {
    let lbl_loop_head = label();

    ctx.mark_label(lbl_loop_head);

    let old_value = ctx.load_binding_1(StorageKind::SharedMemory, id, word_offset);
    let new_value = op_callback(ctx, old_value);

    let cas_result = ctx.atomic_compare_and_swap(
        StorageKind::SharedMemory,
        const_val(id),
        word_offset,
        old_value,
        new_value,
    );

    let cas_fail = ctx.i_compare_not_equal(cas_result, old_value);
    ctx.branch_if_true(lbl_loop_head, cas_fail);

    old_value
}

// ---------------------------------------------------------------------------
// Utility: build IrFunction from EmitterContext
// ---------------------------------------------------------------------------

fn build_function(
    ctx: EmitterContext,
    name: &str,
    returns_value: bool,
    in_arguments_count: i32,
    out_arguments_count: i32,
) -> IrFunction {
    let cfg = ControlFlowGraph::create(ctx.get_operations());
    IrFunction {
        blocks: cfg.blocks,
        name: name.to_string(),
        returns_value,
        in_arguments_count,
        out_arguments_count,
    }
}
