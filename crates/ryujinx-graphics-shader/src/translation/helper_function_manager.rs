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
use crate::ir::{Instruction, IoVariable, IrFunction, Operand, Operation, StorageKind};
use crate::translation::control_flow_graph::ControlFlowGraph;
use crate::translation::emitter_context::{
    EmitterContext, argument, const_f, const_val, label, local,
};
use crate::translation::helper_function_name::HelperFunctionName;
use crate::translation::resource_manager::ResourceManager;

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
    /// Ids of the functions that load from one of the constant buffers in a bit mask.
    load_constant_bank_ids: HashMap<u32, usize>,
    stage: ShaderStage,
}

impl HelperFunctionManager {
    /// Creates a new manager backed by the given function list.
    #[must_use]
    pub fn new(function_list: Vec<IrFunction>, stage: ShaderStage) -> Self {
        Self {
            function_list,
            function_ids: HashMap::new(),
            load_constant_bank_ids: HashMap::new(),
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

    /// Gets or creates an `HMMA` warp-cooperative MMA helper for `variant`.
    ///
    /// `variant` bits: `bit 0 = f32_acc`, `bit 1 = size (0 -> k=8, 1 -> k=16)`.
    pub fn get_or_create_hmma_function_id(&mut self, variant: i32, subgroup_size: i32) -> usize {
        let key = HelperFunctionName::Hmma as i32 | (variant << 16);
        if let Some(&id) = self.function_ids.get(&key) {
            return id;
        }
        let func = generate_hmma(variant, subgroup_size);
        let id = self.add_function(func);
        self.function_ids.insert(key, id);
        id
    }

    /// Gets or creates an `IMMA` warp-cooperative integer MMA helper for `variant`.
    ///
    /// `variant` bits: `bits 0..2 = size_idx (0: 8816, 1: 16816, 2: 16832)`,
    /// `bit 2 = a_signed`, `bit 3 = b_signed`, `bit 4 = sat`.
    pub fn get_or_create_imma_function_id(&mut self, variant: i32, subgroup_size: i32) -> usize {
        let key = HelperFunctionName::Imma as i32 | (variant << 16);
        if let Some(&id) = self.function_ids.get(&key) {
            return id;
        }
        let func = generate_imma(variant, subgroup_size);
        let id = self.add_function(func);
        self.function_ids.insert(key, id);
        id
    }

    /// Gets or creates the `MOVM.16.MT88` 8x8 warp-matrix transpose helper.
    pub fn get_or_create_movm_function_id(&mut self, subgroup_size: i32) -> usize {
        let key = HelperFunctionName::Movm as i32;
        if let Some(&id) = self.function_ids.get(&key) {
            return id;
        }
        let func = generate_movm(subgroup_size);
        let id = self.add_function(func);
        self.function_ids.insert(key, id);
        id
    }

    /// Gets or creates a helper that loads a word from one of the constant buffers in
    /// the bit mask `banks`.
    ///
    /// Its arguments are the slot, and the indices of the vector and the element. It
    /// returns zero for slots that are not in `banks`.
    pub fn get_or_create_load_constant_bank_function_id(
        &mut self,
        resource_manager: &mut ResourceManager,
        banks: u32,
    ) -> usize {
        if let Some(&id) = self.load_constant_bank_ids.get(&banks) {
            return id;
        }
        let func = generate_load_constant_bank(resource_manager, banks);
        let id = self.add_function(func);
        self.load_constant_bank_ids.insert(banks, id);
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
    emit_convert_double_to_float(&mut ctx);
    build_function(ctx, "ConvertDoubleToFloat", true, 2, 0)
}

fn emit_convert_double_to_float(ctx: &mut EmitterContext) {
    let value_low = argument(0);
    let value_high = argument(1);

    // The lowest bit of the mantissa is set if any of the bits below it are.
    let mantissa_low = ctx.bitwise_and(value_low, const_val((1 << 22) - 1));
    let mut mantissa = ctx.shift_right_u32(value_low, const_val(22));

    let high_masked = ctx.bitwise_and(value_high, const_val(0x000f_ffff));
    let high_shifted = ctx.shift_left(high_masked, const_val(10));
    mantissa = ctx.bitwise_or(mantissa, high_shifted);
    let ml_sel = ctx.conditional_select(mantissa_low, const_val(1), const_val(0));
    mantissa = ctx.bitwise_or(mantissa, ml_sel);

    let high_shr = ctx.shift_right_u32(value_high, const_val(20));
    let mut exp = ctx.bitwise_and(high_shr, const_val(0x7ff));
    let result_sign = ctx.bitwise_and(value_high, const_val(i32::MIN));

    let is_nan_or_inf = ctx.i_compare_equal(exp, const_val(0x7ff));
    let m_not_zero = ctx.i_compare_not_equal(mantissa, const_val(0));
    let is_nan = ctx.bitwise_and(is_nan_or_inf, m_not_zero);
    let nan_payload = ctx.shift_right_u32(mantissa, const_val(7));
    let nan = ctx.bitwise_or(nan_payload, const_val(0x7fc0_0000));

    mantissa = ctx.bitwise_or(mantissa, const_val(0x4000_0000));
    exp = ctx.i_subtract(exp, const_val(0x381));

    // Results below the smallest normal have a smaller mantissa instead of a smaller
    // exponent. Zeros and subnormal doubles are far below, so that nothing is left of it.
    let denorm_shift = ctx.i_negate(exp);
    let denorm_shift = ctx.i_maximum_s32(denorm_shift, const_val(0));
    let denorm_shift = ctx.i_minimum_s32(denorm_shift, const_val(31));
    let kept_mask = ctx.shift_left(const_val(!0), denorm_shift);
    let lost_mask = ctx.bitwise_not(kept_mask);
    let lost_bits = ctx.bitwise_and(mantissa, lost_mask);
    let lost_sel = ctx.conditional_select(lost_bits, const_val(1), const_val(0));
    mantissa = ctx.shift_right_u32(mantissa, denorm_shift);
    mantissa = ctx.bitwise_or(mantissa, lost_sel);
    exp = ctx.i_maximum_s32(exp, const_val(0));

    let round_bits = ctx.bitwise_and(mantissa, const_val(0x7f));
    let round_bits_xor64 = ctx.bitwise_exclusive_or(round_bits, const_val(0x40));
    let m_plus = ctx.i_add(mantissa, const_val(0x40));
    mantissa = ctx.shift_right_u32(m_plus, const_val(7));
    let rb_sel = ctx.conditional_select(round_bits_xor64, const_val(!0), const_val(!1));
    mantissa = ctx.bitwise_and(mantissa, rb_sel);

    // The implicit bit of the mantissa adds one to the exponent.
    let exp_shifted = ctx.shift_left(exp, const_val(23));
    let finite = ctx.i_add(mantissa, exp_shifted);

    let overflows = ctx.i_compare_greater_or_equal(exp, const_val(0xfe));
    let result = ctx.conditional_select(overflows, const_val(0x7f80_0000), finite);
    let result = ctx.conditional_select(is_nan, nan, result);
    let result = ctx.bitwise_or(result, result_sign);

    ctx.return_val(result);
}

// ---------------------------------------------------------------------------
// ConvertFloatToDouble
// ---------------------------------------------------------------------------

fn generate_convert_float_to_double() -> IrFunction {
    let mut ctx = EmitterContext::new();
    emit_convert_float_to_double(&mut ctx);
    build_function(ctx, "ConvertFloatToDouble", false, 1, 2)
}

fn emit_convert_float_to_double(ctx: &mut EmitterContext) {
    let value = argument(0);

    let mut mantissa = ctx.bitwise_and(value, const_val(0x007f_ffff));
    let val_shr = ctx.shift_right_u32(value, const_val(23));
    let mut exp = ctx.bitwise_and(val_shr, const_val(0xff));
    let sign = ctx.bitwise_and(value, const_val(i32::MIN));

    let not_nan_or_inf = ctx.i_compare_not_equal(exp, const_val(0xff));
    let exp_not_zero = ctx.i_compare_not_equal(exp, const_val(0));
    let m_eq_zero = ctx.i_compare_equal(mantissa, const_val(0));
    let not_denorm = ctx.bitwise_or(exp_not_zero, m_eq_zero);

    // Zero keeps its exponent.
    let normal_exp = ctx.i_add(exp, const_val(0x380));
    exp = ctx.conditional_select(exp_not_zero, normal_exp, const_val(0));

    // The highest bit of a subnormal becomes the implicit one, which is not stored.
    let msb = ctx.find_msb_u32(mantissa);
    let shift_dist = ctx.i_subtract(const_val(23), msb);
    let norm_exp = ctx.i_add(msb, const_val(0x36a));
    let norm_mant = ctx.shift_left(mantissa, shift_dist);
    let norm_mant = ctx.bitwise_and(norm_mant, const_val(0x007f_ffff));

    exp = ctx.conditional_select(not_nan_or_inf, exp, const_val(0x7ff));
    exp = ctx.conditional_select(not_denorm, exp, norm_exp);
    mantissa = ctx.conditional_select(not_denorm, mantissa, norm_mant);

    let result_low = ctx.shift_left(mantissa, const_val(29));
    let mut result_high = ctx.shift_right_u32(mantissa, const_val(3));

    let exp_shifted = ctx.shift_left(exp, const_val(20));
    result_high = ctx.bitwise_or(result_high, exp_shifted);
    result_high = ctx.bitwise_or(result_high, sign);

    ctx.copy_to(argument(1), result_low);
    ctx.copy_to(argument(2), result_high);
    ctx.return_void();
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
    emit_shared_store(&mut ctx, id, bit_size);
    let name = format!("SharedStore{bit_size}_{id}");
    build_function(ctx, &name, false, 2, 0)
}

fn emit_shared_store(ctx: &mut EmitterContext, id: i32, bit_size: i32) {
    let offset = argument(0);
    let value = argument(1);

    let word_offset = ctx.shift_right_u32(offset, const_val(2));
    let bit_offset = get_bit_offset(ctx, offset);
    let mask = const_val(if bit_size == 8 { 0xff } else { 0xffff });
    let clear_bits = ctx.shift_left(mask, bit_offset);
    let clear_mask = ctx.bitwise_not(clear_bits);
    let masked_val = ctx.bitwise_and(value, mask);
    let insert_bits = ctx.shift_left(masked_val, bit_offset);

    // The word is replaced at once. If its old bits were cleared first, other lanes could
    // see them as zero, and stores to the same bits could combine their values.
    generate_shared_atomic_cas_loop(ctx, word_offset, id, |ctx_inner, mem| {
        let kept_bits = ctx_inner.bitwise_and(mem, clear_mask);
        ctx_inner.bitwise_or(kept_bits, insert_bits)
    });

    ctx.return_void();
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

// ---------------------------------------------------------------------------
// Warp-cooperative Matrix Multiply-Add (Ampere HMMA / IMMA)
// ---------------------------------------------------------------------------

#[allow(clippy::needless_range_loop, clippy::cast_sign_loss)]
fn generate_hmma(variant: i32, subgroup_size: i32) -> IrFunction {
    let f32_acc = (variant & 1) != 0;
    let size = (variant >> 1) & 1;
    let k: usize = if size == 1 { 16 } else { 8 };
    let chunks: usize = k / 8;
    let a_regs = k / 4;
    let b_regs = k / 8;
    let c_regs: usize = if f32_acc { 4 } else { 2 };
    let c_base = (a_regs + b_regs) as i32;
    let in_count = c_base + c_regs as i32;

    let mut ctx = EmitterContext::new();
    let lane = generate_load_subgroup_lane_id(&mut ctx, subgroup_size);
    let t = ctx.bitwise_and(lane, const_val(3));
    let t8 = ctx.shift_left(t, const_val(3));
    let t8_p4 = ctx.bitwise_or(t8, const_val(4));

    let mut acc = [const_val(0); 4];
    for i in 0..4usize {
        let row = i >> 1;
        let c = i & 1;
        acc[i] = if f32_acc {
            argument(c_base + i as i32)
        } else if c == 0 {
            ctx.unpack_half_2x16_low(argument(c_base + row as i32))
        } else {
            ctx.unpack_half_2x16_high(argument(c_base + row as i32))
        };
    }

    // Unroll K=8/K=16 tiles in pure SSA using compile-time constant
    // `QuadBroadcast` for A (`src_a = (lane & ~3) + j`) and compact dynamic
    // `Shuffle` for B (`src_b = (lane & 3) * 8 + {0,4} + j`), avoiding local
    // allocas, loop branches, and redundant intermediate FP16 roundings.
    for chunk in 0..chunks {
        let a0_arg = argument((chunk * 2) as i32);
        let a1_arg = argument((chunk * 2 + 1) as i32);
        let b_arg = argument((a_regs + chunk) as i32);

        for j in 0..4i32 {
            let va0 = ctx.shuffle_quad_broadcast(a0_arg, const_val(j));
            let va1 = ctx.shuffle_quad_broadcast(a1_arg, const_val(j));
            let a00 = ctx.unpack_half_2x16_low(va0);
            let a01 = ctx.unpack_half_2x16_high(va0);
            let a10 = ctx.unpack_half_2x16_low(va1);
            let a11 = ctx.unpack_half_2x16_high(va1);

            let src_b0 = if j == 0 {
                t8
            } else {
                ctx.bitwise_or(t8, const_val(j))
            };
            let shuf_b0 = generate_subgroup_shuffle_index(&mut ctx, src_b0, subgroup_size);
            let vb0 = ctx.shuffle(b_arg, shuf_b0);
            let src_b1 = if j == 0 {
                t8_p4
            } else {
                ctx.bitwise_or(t8_p4, const_val(j))
            };
            let shuf_b1 = generate_subgroup_shuffle_index(&mut ctx, src_b1, subgroup_size);
            let vb1 = ctx.shuffle(b_arg, shuf_b1);

            let b00 = ctx.unpack_half_2x16_low(vb0);
            let b01 = ctx.unpack_half_2x16_high(vb0);
            let b10 = ctx.unpack_half_2x16_low(vb1);
            let b11 = ctx.unpack_half_2x16_high(vb1);

            let a_pairs = [(a00, a01), (a10, a11)];
            let b_pairs = [(b00, b01), (b10, b11)];
            for i in 0..4usize {
                let (a_lo, a_hi) = a_pairs[i >> 1];
                let (b_lo, b_hi) = b_pairs[i & 1];
                let m0 = ctx.fp_fused_multiply_add(a_lo, b_lo, acc[i], Instruction::FP32);
                acc[i] = ctx.fp_fused_multiply_add(a_hi, b_hi, m0, Instruction::FP32);
            }
        }

        // Ampere `HMMA.16816.F16` rounds the intermediate accumulator to FP16
        // between the two K=8 sub-tiles.
        if !f32_acc && chunks == 2 && chunk == 0 {
            for row in 0..2usize {
                let packed = ctx.pack_half_2x16(acc[row * 2], acc[row * 2 + 1]);
                acc[row * 2] = ctx.unpack_half_2x16_low(packed);
                acc[row * 2 + 1] = ctx.unpack_half_2x16_high(packed);
            }
        }
    }

    let results: Vec<Operand> = if f32_acc {
        acc.to_vec()
    } else {
        (0..2usize)
            .map(|row| ctx.pack_half_2x16(acc[row * 2], acc[row * 2 + 1]))
            .collect()
    };

    ctx.add_operation(Operation::new(Instruction::RETURN, 0, Vec::new(), results));

    let name = match (k, f32_acc) {
        (8, false) => "Hmma1688F16",
        (8, true) => "Hmma1688F32",
        (16, false) => "Hmma16816F16",
        _ => "Hmma16816F32",
    };
    build_function_vec(ctx, name, c_regs as u8, in_count, 0)
}

#[allow(clippy::needless_range_loop, clippy::cast_sign_loss)]
fn generate_imma(variant: i32, subgroup_size: i32) -> IrFunction {
    let size_idx = variant & 3;
    let a_signed = (variant & 4) != 0;
    let b_signed = (variant & 8) != 0;
    let sat = (variant & 16) != 0;
    let rows: usize = if size_idx == 0 { 1 } else { 2 };
    let chunks: usize = if size_idx == 2 { 2 } else { 1 };
    let a_regs = chunks * rows;
    let b_regs = chunks;
    let c_regs = rows * 2;
    let c_base = (a_regs + b_regs) as i32;
    let in_count = c_base + c_regs as i32;

    let mut ctx = EmitterContext::new();
    let lane = generate_load_subgroup_lane_id(&mut ctx, subgroup_size);
    let g_base = ctx.bitwise_and(lane, const_val(!3));
    let lane_m3 = ctx.bitwise_and(lane, const_val(3));
    let col_base = ctx.shift_left(lane_m3, const_val(3));

    let col_base_p4 = ctx.bitwise_or(col_base, const_val(4));

    let extract_byte = |c: &mut EmitterContext, word: Operand, i: i32, signed: bool| -> Operand {
        if signed {
            c.bitfield_extract_s32(word, const_val(8 * i), const_val(8))
        } else {
            c.bitfield_extract_u32(word, const_val(8 * i), const_val(8))
        }
    };

    let sums: Vec<Operand> = (0..c_regs)
        .map(|_| {
            let s = local();
            ctx.copy_to(s, const_val(0));
            s
        })
        .collect();

    let iters = (chunks * 4) as i32;
    let step = local();
    ctx.copy_to(step, const_val(0));
    let lbl_loop = label();
    ctx.mark_label(lbl_loop);

    let j = ctx.bitwise_and(step, const_val(3));
    let (a_args, b_arg) = if chunks == 2 {
        let hi = ctx.i_compare_greater_or_equal(step, const_val(4));
        let a_vec: Vec<Operand> = (0..rows)
            .map(|row| {
                ctx.conditional_select(hi, argument((rows + row) as i32), argument(row as i32))
            })
            .collect();
        let b_sel =
            ctx.conditional_select(hi, argument((a_regs + 1) as i32), argument(a_regs as i32));
        (a_vec, b_sel)
    } else {
        let a_vec: Vec<Operand> = (0..rows).map(|row| argument(row as i32)).collect();
        (a_vec, argument(a_regs as i32))
    };

    let src_a = ctx.bitwise_or(g_base, j);
    let shuf_a = generate_subgroup_shuffle_index(&mut ctx, src_a, subgroup_size);
    let mut a_bytes = [[const_val(0); 4]; 2];
    for row in 0..rows {
        let v = ctx.shuffle(a_args[row], shuf_a);
        for bi in 0..4usize {
            a_bytes[row][bi] = extract_byte(&mut ctx, v, bi as i32, a_signed);
        }
    }

    let src_b0 = ctx.bitwise_or(col_base, j);
    let shuf_b0 = generate_subgroup_shuffle_index(&mut ctx, src_b0, subgroup_size);
    let vb0 = ctx.shuffle(b_arg, shuf_b0);
    let src_b1 = ctx.bitwise_or(col_base_p4, j);
    let shuf_b1 = generate_subgroup_shuffle_index(&mut ctx, src_b1, subgroup_size);
    let vb1 = ctx.shuffle(b_arg, shuf_b1);
    let mut b_bytes = [[const_val(0); 4]; 2];
    for bi in 0..4usize {
        b_bytes[0][bi] = extract_byte(&mut ctx, vb0, bi as i32, b_signed);
        b_bytes[1][bi] = extract_byte(&mut ctx, vb1, bi as i32, b_signed);
    }

    for i in 0..c_regs {
        let row = i >> 1;
        let c = i & 1;
        let mut s = sums[i];
        for bi in 0..4usize {
            let prod = ctx.i_multiply(a_bytes[row][bi], b_bytes[c][bi]);
            s = ctx.i_add(s, prod);
        }
        ctx.copy_to(sums[i], s);
    }

    let step_next = ctx.i_add(step, const_val(1));
    ctx.copy_to(step, step_next);
    let cont = ctx.i_compare_less(step, const_val(iters));
    ctx.branch_if_true(lbl_loop, cont);

    let mut results = Vec::with_capacity(c_regs);
    for i in 0..c_regs {
        let sum = sums[i];
        let acc = argument(c_base + i as i32);
        let mut d = ctx.i_add(acc, sum);
        if sat {
            let xor_as = ctx.bitwise_exclusive_or(acc, sum);
            let same_sign = ctx.bitwise_not(xor_as);
            let xor_acc_dst = ctx.bitwise_exclusive_or(acc, d);
            let ov_bits = ctx.bitwise_and(same_sign, xor_acc_dst);
            let over = ctx.i_compare_less(ov_bits, const_val(0));
            let acc_neg = ctx.i_compare_less(acc, const_val(0));
            let clamp = ctx.conditional_select(acc_neg, const_val(i32::MIN), const_val(i32::MAX));
            d = ctx.conditional_select(over, clamp, d);
        }
        results.push(d);
    }

    ctx.add_operation(Operation::new(Instruction::RETURN, 0, Vec::new(), results));

    let name = format!("Imma_{variant}");
    build_function_vec(ctx, &name, c_regs as u8, in_count, 0)
}

#[allow(clippy::many_single_char_names)]
fn generate_movm(subgroup_size: i32) -> IrFunction {
    let mut ctx = EmitterContext::new();
    let src = argument(0);
    let lane = generate_load_subgroup_lane_id(&mut ctx, subgroup_size);
    let r = ctx.shift_right_u32(lane, const_val(2));
    let t = ctx.bitwise_and(lane, const_val(3));

    let mut h = [const_val(0); 2];
    for j in 0..2i32 {
        let t2 = ctx.shift_left(t, const_val(1));
        let c = ctx.i_add(t2, const_val(j));
        let c4 = ctx.shift_left(c, const_val(2));
        let r_div2 = ctx.shift_right_u32(r, const_val(1));
        let src_lane = ctx.i_add(c4, r_div2);
        let shuf_idx = generate_subgroup_shuffle_index(&mut ctx, src_lane, subgroup_size);
        let v = ctx.shuffle(src, shuf_idx);
        let r_odd = ctx.bitwise_and(r, const_val(1));
        let bit_pos = ctx.shift_left(r_odd, const_val(4));
        h[j as usize] = ctx.bitfield_extract_u32(v, bit_pos, const_val(16));
    }
    let hi = ctx.shift_left(h[1], const_val(16));
    let result = ctx.bitwise_or(h[0], hi);
    ctx.return_val(result);

    build_function(ctx, "Movm", true, 1, 0)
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
///
/// Each attempt after the first one uses the value that the failed CAS returned. At least
/// one lane succeeds whenever others fail, so lanes that update the same word never wait
/// for each other forever.
fn generate_shared_atomic_cas_loop(
    ctx: &mut EmitterContext,
    word_offset: Operand,
    id: i32,
    op_callback: impl FnOnce(&mut EmitterContext, Operand) -> Operand,
) -> Operand {
    let init_value = ctx.atomic_or(
        StorageKind::SharedMemory,
        const_val(id),
        word_offset,
        const_val(0),
    );
    let old_value = local();
    ctx.copy_to(old_value, init_value);

    let lbl_loop_head = label();
    let lbl_loop_end = label();
    ctx.mark_label(lbl_loop_head);

    let new_value = op_callback(ctx, old_value);

    let cas_result = ctx.atomic_compare_and_swap(
        StorageKind::SharedMemory,
        const_val(id),
        word_offset,
        old_value,
        new_value,
    );

    // The branch is before the update of `old_value`, so that its condition can't be
    // evaluated with the new value.
    let cas_ok = ctx.i_compare_equal(cas_result, old_value);
    ctx.branch_if_true(lbl_loop_end, cas_ok);
    ctx.copy_to(old_value, cas_result);
    ctx.branch(lbl_loop_head);

    ctx.mark_label(lbl_loop_end);
    old_value
}

// ---------------------------------------------------------------------------
// Constant buffers with a dynamic slot
// ---------------------------------------------------------------------------

fn generate_load_constant_bank(resource_manager: &mut ResourceManager, banks: u32) -> IrFunction {
    let bindings: Vec<(i32, i32)> = (0..32)
        .filter(|slot| banks & (1 << slot) != 0)
        .map(|slot| (slot, resource_manager.get_constant_buffer_binding(slot)))
        .collect();
    let mut ctx = EmitterContext::new();
    emit_constant_bank_search(&mut ctx, &bindings);
    build_function(ctx, &format!("LoadConstantBank_{banks:x}"), true, 3, 0)
}

/// Returns a word from the constant buffer with the slot in argument 0, or zero if it is not
/// in `bindings`. Those are slots in ascending order, with their bindings.
fn emit_constant_bank_search(ctx: &mut EmitterContext, bindings: &[(i32, i32)]) {
    let slot = argument(0);

    if let &[(bank, binding)] = bindings {
        let lbl_other = label();
        let is_bank = ctx.i_compare_equal(slot, const_val(bank));
        ctx.branch_if_false(lbl_other, is_bank);
        let value = ctx.load_binding_3(
            StorageKind::ConstantBuffer,
            binding,
            const_val(0),
            argument(1),
            argument(2),
        );
        ctx.return_val(value);
        ctx.mark_label(lbl_other);
        ctx.return_val(const_val(0));
        return;
    }

    let (low, high) = bindings.split_at(bindings.len() / 2);
    let lbl_high = label();
    let is_low = ctx.i_compare_less_unsigned(slot, const_val(high[0].0));
    ctx.branch_if_false(lbl_high, is_low);
    emit_constant_bank_search(ctx, low);
    ctx.mark_label(lbl_high);
    emit_constant_bank_search(ctx, high);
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
    IrFunction::new(
        cfg.blocks,
        name.to_string(),
        returns_value,
        in_arguments_count,
        out_arguments_count,
    )
}

fn build_function_vec(
    ctx: EmitterContext,
    name: &str,
    return_components: u8,
    in_arguments_count: i32,
    out_arguments_count: i32,
) -> IrFunction {
    let cfg = ControlFlowGraph::create(ctx.get_operations());
    IrFunction::with_return_components(
        cfg.blocks,
        name.to_string(),
        return_components,
        in_arguments_count,
        out_arguments_count,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::interpreter::{Values, run, run_with_memory};
    use crate::ir::{BasicBlock, IrNode};
    use crate::translation::transforms::shared_store_small_int_cas;

    #[test]
    fn small_shared_stores_are_compare_and_swap_loops() {
        for (storage_kind, name) in [
            (StorageKind::SharedMemory8, "SharedStore8_2"),
            (StorageKind::SharedMemory16, "SharedStore16_2"),
        ] {
            let mut hfm = HelperFunctionManager::new(Vec::new(), ShaderStage::Compute);
            let mut block = BasicBlock::new();
            block.append(IrNode::Op(Operation::with_storage(
                Instruction::STORE,
                storage_kind,
                None,
                vec![const_val(2), argument(0), argument(1)],
            )));
            shared_store_small_int_cas::run_pass(&mut hfm, &mut block);
            let call = block.operations[0].as_operation().unwrap();
            assert_eq!(call.inst, Instruction::CALL);

            let functions = hfm.into_function_list();
            assert_eq!(functions[0].name, name);
            let atomics: Vec<(usize, Instruction)> = functions[0]
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(index, block)| block.operations.iter().map(move |node| (index, node)))
                .filter_map(|(index, node)| Some((index, node.as_operation()?)))
                .filter(|(_, op)| op.storage_kind == StorageKind::SharedMemory)
                .map(|(index, op)| (index, op.inst))
                .collect();
            let [
                (_, Instruction::ATOMIC_OR),
                (attempt, Instruction::ATOMIC_COMPARE_AND_SWAP),
            ] = atomics[..]
            else {
                panic!("{atomics:?}");
            };
            // The block after a failed attempt goes back to it.
            let retry = functions[0].blocks[attempt].next().unwrap();
            assert_eq!(functions[0].blocks[retry].branch(), Some(attempt));
        }
    }

    #[test]
    fn small_shared_stores_keep_what_other_lanes_store() {
        for (bit_size, offset, value, others, expected) in [
            (
                8,
                0,
                0x1aa,
                [0x4433_2211, 0x4433_9911, 0x4488_9977],
                0x4488_99aa,
            ),
            (
                8,
                7,
                0xbb,
                [0x4433_2211, 0x4433_9911, 0x7788_9911],
                0xbb88_9911,
            ),
            (16, 2, 0xf_abcd, [0, 0x1111, 0x3333_2222], 0xabcd_2222),
            (16, 4, 0xabcd, [0x5555_6666; 3], 0x5555_abcd),
        ] {
            let mut ctx = EmitterContext::new();
            emit_shared_store(&mut ctx, 3, bit_size);
            let mut values = Values::from([(argument(0), offset), (argument(1), value)]);
            // The other lanes change the word before each attempt.
            let mut others = others.into_iter();
            let mut memory = others.next().unwrap();
            run_with_memory(&ctx.get_operations(), &mut values, &mut |op, src| {
                assert_eq!(src[..2], [3, offset / 4]);
                if op.inst == Instruction::ATOMIC_COMPARE_AND_SWAP {
                    memory = others.next().unwrap_or(memory);
                    let old = memory;
                    if old == src[2] {
                        memory = src[3];
                    }
                    old
                } else {
                    assert_eq!((op.inst, src[2]), (Instruction::ATOMIC_OR, 0));
                    memory
                }
            });
            assert_eq!(memory, expected, "{bit_size} bits at {offset}");
        }
    }

    fn to_double(value: f32) -> f64 {
        let mut ctx = EmitterContext::new();
        emit_convert_float_to_double(&mut ctx);
        let mut values = Values::from([(argument(0), value.to_bits())]);
        run(&ctx.get_operations(), &mut values);
        let [low, high] = [1, 2].map(|index| u64::from(values[&argument(index)]));
        f64::from_bits(low | (high << 32))
    }

    fn to_float(value: f64) -> f32 {
        let mut ctx = EmitterContext::new();
        emit_convert_double_to_float(&mut ctx);
        let bits = value.to_bits();
        let mut values = Values::from([
            (argument(0), bits as u32),
            (argument(1), (bits >> 32) as u32),
        ]);
        f32::from_bits(run(&ctx.get_operations(), &mut values).unwrap())
    }

    #[test]
    fn floats_convert_to_doubles_and_back() {
        let two_to_minus_128 = f32::from_bits(1 << 21);
        for (value, expected) in [
            (0.0, 0.0),
            (-0.0, -0.0),
            (f32::INFINITY, f64::INFINITY),
            (f32::NEG_INFINITY, f64::NEG_INFINITY),
            (two_to_minus_128, 2.0_f64.powi(-128)),
            (1.0, 1.0),
            (-42.5, -42.5),
        ] {
            assert_eq!(to_double(value).to_bits(), expected.to_bits(), "{value}");
            assert_eq!(to_float(expected).to_bits(), value.to_bits(), "{value}");
        }

        // All exponents, with mantissas of every length.
        for top in 0..1 << 9 {
            for mantissa in (0..23).flat_map(|bit| [1 << bit, (2 << bit) - 1, 0x2a_aaaa >> bit]) {
                let value = f32::from_bits((top << 23) | mantissa);
                let double = to_double(value);
                if value.is_nan() {
                    assert!(double.is_nan() && to_float(double).is_nan());
                    assert_eq!(double.is_sign_negative(), value.is_sign_negative());
                } else {
                    assert_eq!(double.to_bits(), f64::from(value).to_bits(), "{value:e}");
                    assert_eq!(to_float(double).to_bits(), value.to_bits(), "{value:e}");
                }
            }
        }
    }

    #[test]
    fn doubles_round_to_the_nearest_float() {
        // Around the smallest and the largest floats, and where the mantissa is cut off.
        let exponents = (0..3)
            .chain(0x360..0x384)
            .chain(0x47c..0x481)
            .chain([0x7fe]);
        for exponent in exponents {
            for bit in 0..52 {
                for mantissa in [0, 1 << bit, (2_u64 << bit) - 1, !0 << bit, !0 << bit | 1] {
                    let mantissa = mantissa & ((1 << 52) - 1);
                    for sign in [0, 1 << 63] {
                        let value = f64::from_bits(sign | (exponent << 52) | mantissa);
                        let expected = value as f32;
                        assert_eq!(to_float(value).to_bits(), expected.to_bits(), "{value:e}");
                    }
                }
            }
        }
        assert!(to_float(f64::NAN).is_nan());
        // A NaN that only has bits which a float has no space for.
        assert!(to_float(f64::from_bits((0x7ff << 52) | 1)).is_nan());
    }
}
