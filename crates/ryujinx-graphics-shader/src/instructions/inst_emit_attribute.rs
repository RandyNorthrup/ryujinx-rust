// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Attribute instruction emitters (AL2P, ALD, AST, IPA, ISBERD, OutR/I/C).

#![allow(
    dead_code,
    unsafe_code,
    missing_docs,
    clippy::cast_possible_wrap,
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    clippy::similar_names,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::missing_panics_doc
)]

use crate::constants;
use crate::decoders::inst_decoders::{
    InstAl2p, InstAld, InstAst, InstIpa, InstIsberd, InstOutC, InstOutI, InstOutR, InstPixld,
};
use crate::decoders::operand_enums::{IpaOp, OutType, PixMode};
use crate::enums::{AttributeType, ShaderStage};
use crate::ir::register_consts;
use crate::ir::{IoVariable, Operand, Register, RegisterType, StorageKind};
use crate::translation::attribute_consts;
use crate::translation::emitter_context::{self, EmitterContext};
use crate::translation::shader_header::PixelImap;
use crate::translation::target::TargetApi;

use super::attribute_map;
use super::inst_emit_helper::{get_dest, get_src_reg};
use super::inst_emit_move::emit_load_subgroup_lane_id;

// =======================================================================
// AL2P (address load to predicate)
// =======================================================================

pub fn al2p(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstAl2p>() };

    let src_a = get_src_reg(context, op.src_a() as i32, false);
    let offset = context.i_add(src_a, emitter_context::const_val(op.imm11() as i32));
    context.copy_to(get_dest(op.dest() as i32), offset);
}

// =======================================================================
// ALD (attribute load)
// =======================================================================

pub fn ald(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstAld>() };
    emit_ald(
        context,
        op.dest() as i32,
        op.src_a() as i32,
        op.src_b() as i32,
        op.imm11() as i32,
        op.al_size() as i32,
        op.p(),
        op.o(),
        op.phys(),
    );
}

pub(crate) fn emit_ald(
    context: &mut EmitterContext,
    dest: i32,
    src_a: i32,
    src_b: i32,
    imm11: i32,
    al_size: i32,
    is_patch: bool,
    is_output_flag: bool,
    is_phys: bool,
) {
    let stage = context.definitions.stage;

    // Some attributes are per invocation, so ignore primitive vertex indexing for those.
    let mut has_prim_vertex =
        attribute_map::has_primitive_vertex(stage, is_output_flag) && !is_patch;

    if !is_phys {
        has_prim_vertex &= has_primitive_vertex_attr(imm11);
    }

    let prim_vertex = if has_prim_vertex {
        let src_b_op = get_src_reg(context, src_b, false);
        Some(context.copy(src_b_op))
    } else if attribute_map::has_invocation_id(stage, is_output_flag) && !is_patch {
        Some(get_output_invocation_id(context, src_b))
    } else {
        None
    };

    for index in 0..=al_size {
        let rd = Register::new(dest + index, RegisterType::Gpr);

        if rd.is_rz() {
            break;
        }

        if is_phys {
            // Physical (indirect) attribute load.
            let src_a_op = get_src_reg(context, src_a, false);
            let offset = context.i_subtract(
                src_a_op,
                emitter_context::const_val(attribute_consts::USER_ATTRIBUTE_BASE as i32),
            );
            let vec_index = context.shift_right_u32(offset, emitter_context::const_val(4));
            let shifted = context.shift_right_u32(offset, emitter_context::const_val(2));
            let elem_index = context.bitwise_and(shifted, emitter_context::const_val(3));

            let storage_kind = if is_output_flag {
                StorageKind::Output
            } else {
                StorageKind::Input
            };

            let io_val = emitter_context::const_val(IoVariable::UserDefined as i32);
            let value = if let Some(pv) = prim_vertex {
                context.load_io_indexed(storage_kind, &[io_val, pv, vec_index, elem_index])
            } else {
                context.load_io_indexed(storage_kind, &[io_val, vec_index, elem_index])
            };

            context.copy_to(emitter_context::register_from(rd), value);
        } else if src_b == register_consts::REGISTER_ZERO_INDEX || is_patch {
            // Zero-indexed (direct offset) load.
            let attr_offset =
                fixed_func_to_user_attribute(context, imm11 + index * 4, is_output_flag);
            let is_output = is_output_flag && can_load_output(attr_offset);

            if !is_patch && !is_output {
                if let Some(value) = try_convert_id_to_index_for_vulkan(context, attr_offset) {
                    context.copy_to(emitter_context::register_from(rd), value);
                    continue;
                }
            }

            let mut value = attribute_map::generate_attribute_load(
                context,
                prim_vertex,
                attr_offset,
                is_output,
                is_patch,
            );

            // Convert scaled vertex formats if host does not support them.
            let vertex_as_compute = context.vertex_as_compute;
            if (!context.definitions.supports_scaled_vertex_formats || vertex_as_compute)
                && stage == ShaderStage::Vertex
                && !is_output_flag
                && (0x80..0x280).contains(&attr_offset)
            {
                let location = ((attr_offset - 0x80) >> 4) as usize;
                let attr_type =
                    context.definitions.get_attribute_type(location) & !AttributeType::ANY_PACKED;

                if attr_type == AttributeType::SSCALED {
                    value = context.i_convert_s32_to_fp32(value);
                } else if attr_type == AttributeType::USCALED {
                    value = context.i_convert_u32_to_fp32(value);
                }
            } else if attr_offset == attribute_consts::PRIMITIVE_ID as i32
                && context.definitions.halve_primitive_id()
            {
                value = context.shift_right_s32(value, emitter_context::const_val(1));
            }

            context.copy_to(emitter_context::register_from(rd), value);
        } else {
            // Indexed primitive vertex load.
            let attr_offset =
                fixed_func_to_user_attribute(context, imm11 + index * 4, is_output_flag);
            let is_output = is_output_flag && can_load_output(attr_offset);

            let value = attribute_map::generate_attribute_load(
                context,
                prim_vertex,
                attr_offset,
                is_output,
                false,
            );

            context.copy_to(emitter_context::register_from(rd), value);
        }
    }
}

// =======================================================================
// AST (attribute store)
// =======================================================================

pub fn ast(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstAst>() };
    emit_ast(
        context,
        op.src_a() as i32,
        op.src_b() as i32,
        op.imm11() as i32,
        op.al_size() as i32,
        op.p(),
        op.phys(),
    );
}

pub(crate) fn emit_ast(
    context: &mut EmitterContext,
    src_a: i32,
    src_b: i32,
    imm11: i32,
    al_size: i32,
    is_patch: bool,
    is_phys: bool,
) {
    for index in 0..=al_size {
        if src_b + index > register_consts::REGISTER_ZERO_INDEX {
            break;
        }

        let rd = Register::new(src_b + index, RegisterType::Gpr);
        let rd_operand = emitter_context::register_from(rd);

        if is_phys {
            // Physical (indirect) attribute store.
            let src_a_op = get_src_reg(context, src_a, false);
            let offset = context.i_subtract(
                src_a_op,
                emitter_context::const_val(attribute_consts::USER_ATTRIBUTE_BASE as i32),
            );
            let vec_index = context.shift_right_u32(offset, emitter_context::const_val(4));
            let shifted = context.shift_right_u32(offset, emitter_context::const_val(2));
            let elem_index = context.bitwise_and(shifted, emitter_context::const_val(3));

            let invocation_id = if attribute_map::has_invocation_id(context.definitions.stage, true)
            {
                Some(context.load_io(StorageKind::Input, IoVariable::InvocationId as i32, None))
            } else {
                None
            };

            let io_val = emitter_context::const_val(IoVariable::UserDefined as i32);
            if let Some(inv) = invocation_id {
                context.store_io_indexed(
                    StorageKind::Output,
                    &[io_val, inv, vec_index, elem_index, rd_operand],
                );
            } else {
                context.store_io_indexed(
                    StorageKind::Output,
                    &[io_val, vec_index, elem_index, rd_operand],
                );
            }
        } else {
            let attr_offset = imm11 + index * 4;

            if !context
                .attribute_usage
                .is_used_output_attribute(attr_offset as u32)
            {
                return;
            }

            let attr_offset = fixed_func_to_user_attribute(context, attr_offset, true);
            attribute_map::generate_attribute_store(context, attr_offset, is_patch, rd_operand);
        }
    }
}

// =======================================================================
// IPA (interpolate pixel attribute)
// =======================================================================

pub fn ipa(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIpa>() };
    let idx_address = if op.idx() {
        Some(get_src_reg(context, op.src_a() as i32, false))
    } else {
        None
    };
    emit_ipa(
        context,
        idx_address,
        op.imm10() as i32,
        op.ipa_op(),
        op.src_b() as i32,
        op.sat(),
        op.dest() as i32,
    );
}

pub(crate) fn emit_ipa(
    context: &mut EmitterContext,
    idx_address: Option<Operand>,
    imm10: i32,
    ipa_op: IpaOp,
    src_b: i32,
    sat: bool,
    dest: i32,
) {
    let (res, is_fixed_func) = if let Some(addr_op) = idx_address {
        // Indirect (physical) interpolation.
        let offset = context.i_subtract(
            addr_op,
            emitter_context::const_val(attribute_consts::USER_ATTRIBUTE_BASE as i32),
        );
        let vec_index = context.shift_right_u32(offset, emitter_context::const_val(4));
        let shifted = context.shift_right_u32(offset, emitter_context::const_val(2));
        let elem_index = context.bitwise_and(shifted, emitter_context::const_val(3));

        let io_val = emitter_context::const_val(IoVariable::UserDefined as i32);
        let loaded = context.load_io_indexed(StorageKind::Input, &[io_val, vec_index, elem_index]);

        // Multiply by 1/W (FragCoord.w).
        let frag_w = context.load_io_indexed(
            StorageKind::Input,
            &[
                emitter_context::const_val(IoVariable::FragmentCoord as i32),
                emitter_context::const_val(3),
            ],
        );
        (
            context.fp_multiply(loaded, frag_w, crate::ir::Instruction::FP32),
            false,
        )
    } else {
        // Try fixed-function to user attribute mapping for IPA.
        let (fixed_res, fixed) = try_fixed_func_to_user_attribute_ipa(context, imm10);
        let mut val = fixed_res;

        // User-defined attributes with perspective interpolation.
        if imm10 >= attribute_consts::USER_ATTRIBUTE_BASE as i32
            && imm10 < attribute_consts::USER_ATTRIBUTE_END as i32
        {
            let index = ((imm10 - attribute_consts::USER_ATTRIBUTE_BASE as i32) >> 4) as usize;
            if index < context.definitions.imap_types.len()
                && context.definitions.imap_types[index].first_used_type() == PixelImap::Perspective
            {
                let frag_w = context.load_io_indexed(
                    StorageKind::Input,
                    &[
                        emitter_context::const_val(IoVariable::FragmentCoord as i32),
                        emitter_context::const_val(3),
                    ],
                );
                val = context.fp_multiply(val, frag_w, crate::ir::Instruction::FP32);
            }
        } else if imm10 == attribute_consts::POSITION_X as i32
            || imm10 == attribute_consts::POSITION_Y as i32
        {
            // FragCoord X/Y: divide by render target scale for resolution scaling.
            let render_scale = context.load_binding_2(
                StorageKind::ConstantBuffer,
                constants::SUPPORT_BUFFER_BINDING as i32,
                emitter_context::const_val(constants::support_buffer_field::RENDER_SCALE),
                emitter_context::const_val(0),
            );
            val = context.fp_divide(val, render_scale, crate::ir::Instruction::FP32);

            if imm10 == attribute_consts::POSITION_Y as i32
                && context.options.target_api != TargetApi::OpenGl
                && context.definitions.y_negate_enabled()
            {
                let viewport_height = context.load_binding_2(
                    StorageKind::ConstantBuffer,
                    constants::SUPPORT_BUFFER_BINDING as i32,
                    emitter_context::const_val(constants::support_buffer_field::VIEWPORT_SIZE),
                    emitter_context::const_val(1),
                );
                val = context.fp_subtract(viewport_height, val, crate::ir::Instruction::FP32);
            }
        } else if imm10 == attribute_consts::PRIMITIVE_ID as i32
            && context.definitions.halve_primitive_id()
        {
            val = context.shift_right_s32(val, emitter_context::const_val(1));
        } else if imm10 == attribute_consts::FRONT_FACING as i32
            && context.gpu_accessor().query_host_has_front_facing_bug()
        {
            // gl_FrontFacing Intel GPU workaround.
            let one = emitter_context::const_f(1.0);
            let zero = emitter_context::const_f(0.0);
            let sel = context.conditional_select(val, one, zero);
            let s32 = context.fp32_convert_to_s32(sel);
            let neg = context.i_negate(s32);
            val = context.i_compare_less(neg, emitter_context::const_val(0));
        }

        (val, fixed)
    };

    let mut result = res;

    if ipa_op == IpaOp::Multiply && !is_fixed_func {
        let src_b_op = get_src_reg(context, src_b, false);
        result = context.fp_multiply(result, src_b_op, crate::ir::Instruction::FP32);
    }

    if sat {
        result = context.fp_saturate(result, crate::ir::Instruction::FP32);
    }

    context.copy_to(get_dest(dest), result);
}

// =======================================================================
// ISBERD (Internal Stage Buffer Entry Read)
// =======================================================================

pub fn isberd(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstIsberd>() };

    // This instruction performs a load from ISBE memory.
    // We just propagate the offset (PrimIndex * VerticesPerPrim + VertexIndex).
    // Since PrimitiveIndex is hardcoded to zero, the offset is just VertexIndex.
    let src_a = get_src_reg(context, op.src_a() as i32, false);
    context.copy_to(get_dest(op.dest() as i32), src_a);
}

// =======================================================================
// PIXLD (Pixel Load — MSAA sample id / coverage mask)
// =======================================================================

pub fn pixld(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstPixld>() };
    let val = match op.pix_mode() {
        PixMode::MyIndex => context.load_io_indexed(
            StorageKind::Input,
            &[emitter_context::const_val(IoVariable::SampleId as i32)],
        ),
        PixMode::Covmask | PixMode::Covered => emitter_context::const_val(1),
        PixMode::Offset | PixMode::CentroidOffset | PixMode::Unknown(_) => {
            emitter_context::const_val(0)
        }
    };
    context.copy_to(get_dest(op.dest() as i32), val);
    let dest_pred = op.dest_pred() as i32;
    if dest_pred != register_consts::PREDICATE_TRUE_INDEX {
        let p_reg = Operand::from_register(Register::new(dest_pred, RegisterType::Predicate));
        context.copy_to(p_reg, emitter_context::const_val(0));
    }
}

// =======================================================================
// OutR (geometry shader output - register source)
// =======================================================================

pub fn out_r(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstOutR>() };

    let out_type = op.out_type();
    emit_out(
        context,
        out_type == OutType::Emit || out_type == OutType::EmitThenCut,
        out_type == OutType::Cut || out_type == OutType::EmitThenCut,
    );
}

// =======================================================================
// OutI (geometry shader output - immediate source)
// =======================================================================

pub fn out_i(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstOutI>() };

    let out_type = op.out_type();
    emit_out(
        context,
        out_type == OutType::Emit || out_type == OutType::EmitThenCut,
        out_type == OutType::Cut || out_type == OutType::EmitThenCut,
    );
}

// =======================================================================
// OutC (geometry shader output - constant buffer source)
// =======================================================================

pub fn out_c(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstOutC>() };

    let out_type = op.out_type();
    emit_out(
        context,
        out_type == OutType::Emit || out_type == OutType::EmitThenCut,
        out_type == OutType::Cut || out_type == OutType::EmitThenCut,
    );
}

// =======================================================================
// Private helpers
// =======================================================================

pub(crate) fn emit_out(context: &mut EmitterContext, emit: bool, cut: bool) {
    if !(emit || cut) {
        context.log("Invalid OUT encoding.");
    }

    if emit {
        if context.definitions.last_in_vertex_pipeline {
            let (temp_x, temp_y, temp_z) = context.prepare_for_vertex_return();

            context.emit_vertex();

            // Restore output position value before transformation.
            let io_pos = emitter_context::const_val(IoVariable::Position as i32);
            if let Some(tx) = temp_x {
                context.store_io_indexed(
                    StorageKind::Output,
                    &[io_pos, emitter_context::const_val(0), tx],
                );
            }
            if let Some(ty) = temp_y {
                context.store_io_indexed(
                    StorageKind::Output,
                    &[io_pos, emitter_context::const_val(1), ty],
                );
            }
            if let Some(tz) = temp_z {
                context.store_io_indexed(
                    StorageKind::Output,
                    &[io_pos, emitter_context::const_val(2), tz],
                );
            }
        } else {
            context.emit_vertex();
        }
    }

    if cut {
        context.end_primitive();
    }
}

/// Returns the invocation of a tessellation control shader whose outputs are loaded, which
/// is the current one without an index in `src_b`.
///
/// The index is the lane of the invocation. Those of a patch are in consecutive lanes, so
/// guest code adds `SR_LANEID - SR_INVOCATION_ID` to the invocation, which is undone here.
fn get_output_invocation_id(context: &mut EmitterContext, src_b: i32) -> Operand {
    let invocation_id = context.load_io(StorageKind::Input, IoVariable::InvocationId as i32, None);
    if src_b == register_consts::REGISTER_ZERO_INDEX {
        return invocation_id;
    }
    let lane = get_src_reg(context, src_b, false);
    let current_lane = emit_load_subgroup_lane_id(context);
    let distance = context.i_subtract(lane, current_lane);
    context.i_add(invocation_id, distance)
}

const fn has_primitive_vertex_attr(attr: i32) -> bool {
    attr != attribute_consts::PRIMITIVE_ID as i32
        && attr != attribute_consts::TESS_COORD_X as i32
        && attr != attribute_consts::TESS_COORD_Y as i32
}

const fn can_load_output(attr: i32) -> bool {
    attr != attribute_consts::TESS_COORD_X as i32 && attr != attribute_consts::TESS_COORD_Y as i32
}

fn try_fixed_func_to_user_attribute_ipa(
    context: &mut EmitterContext,
    attr: i32,
) -> (Operand, bool) {
    if attr >= attribute_consts::FRONT_COLOR_DIFFUSE_R as i32
        && attr < attribute_consts::BACK_COLOR_DIFFUSE_R as i32
    {
        // NOTE: [upstream] If two-sided rendering is enabled, should return FrontColor if
        // front-facing, BackColor otherwise.
        let mapped = fixed_func_to_user_attribute(context, attr, false);
        (generate_ipa_load(context, mapped), true)
    } else if attr == attribute_consts::FOG_COORD as i32 {
        // NOTE: [upstream] May need fixed-function fog emulation.
        let mapped = fixed_func_to_user_attribute(context, attr, false);
        (generate_ipa_load(context, mapped), true)
    } else if attr >= attribute_consts::BACK_COLOR_DIFFUSE_R as i32
        && attr < attribute_consts::CLIP_DISTANCE_0 as i32
    {
        // Back color -- return constant (alpha = 1, others = 0).
        let component = (attr >> 2) & 3;
        let val = if component == 3 { 1.0 } else { 0.0 };
        (emitter_context::const_f(val), true)
    } else if attr >= attribute_consts::TEX_COORD_BASE as i32
        && attr < attribute_consts::TEX_COORD_END as i32
    {
        let mapped = fixed_func_to_user_attribute(context, attr, false);
        (generate_ipa_load(context, mapped), true)
    } else {
        (generate_ipa_load(context, attr), false)
    }
}

fn generate_ipa_load(context: &mut EmitterContext, offset: i32) -> Operand {
    attribute_map::generate_attribute_load(context, None, offset, false, false)
}

fn fixed_func_to_user_attribute(context: &mut EmitterContext, attr: i32, is_output: bool) -> i32 {
    let supports_layer_vtx_tess = context
        .gpu_accessor()
        .query_host_supports_layer_vertex_tessellation();
    let fixed_start_attr: i32 = i32::from(!supports_layer_vtx_tess);

    let mut result = attr;

    if attr == attribute_consts::LAYER as i32
        && context.definitions.stage != ShaderStage::Geometry
        && !supports_layer_vtx_tess
    {
        result = remap_fixed_func(context, attr, attribute_consts::LAYER as i32, 0, is_output);
        context.layer_output_attribute = result;
    } else if attr == attribute_consts::FOG_COORD as i32 {
        result = remap_fixed_func(
            context,
            attr,
            attribute_consts::FOG_COORD as i32,
            fixed_start_attr,
            is_output,
        );
    } else if attr >= attribute_consts::FRONT_COLOR_DIFFUSE_R as i32
        && attr < attribute_consts::CLIP_DISTANCE_0 as i32
    {
        result = remap_fixed_func(
            context,
            attr,
            attribute_consts::FRONT_COLOR_DIFFUSE_R as i32,
            fixed_start_attr + 1,
            is_output,
        );
    } else if attr >= attribute_consts::TEX_COORD_BASE as i32
        && attr < attribute_consts::TEX_COORD_END as i32
    {
        result = remap_fixed_func(
            context,
            attr,
            attribute_consts::TEX_COORD_BASE as i32,
            fixed_start_attr + 5,
            is_output,
        );
    }

    result
}

fn remap_fixed_func(
    context: &EmitterContext,
    attr: i32,
    base_attr: i32,
    base_index: i32,
    is_output: bool,
) -> i32 {
    let index = (attr - base_attr) >> 4;
    let user_attr_index = context
        .attribute_usage
        .get_free_user_attribute(is_output, base_index + index);

    if user_attr_index >= 0 {
        attribute_consts::USER_ATTRIBUTE_BASE as i32 + user_attr_index * 16 + (attr & 0xf)
    } else {
        context.log(&format!(
            "Not enough user attributes for fixed attribute offset 0x{attr:X}."
        ));
        attr
    }
}

fn try_convert_id_to_index_for_vulkan(context: &mut EmitterContext, attr: i32) -> Option<Operand> {
    if context.options.target_api != TargetApi::Vulkan {
        return None;
    }

    if attr == attribute_consts::INSTANCE_ID as i32 {
        let instance_index =
            context.load_io(StorageKind::Input, IoVariable::InstanceIndex as i32, None);
        let base_instance =
            context.load_io(StorageKind::Input, IoVariable::BaseInstance as i32, None);
        Some(context.i_subtract(instance_index, base_instance))
    } else if attr == attribute_consts::VERTEX_ID as i32 {
        Some(context.load_io(StorageKind::Input, IoVariable::VertexIndex as i32, None))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::enums::OutputTopology;
    use crate::gpu_accessor::NullGpuAccessor;
    use crate::ir::Instruction;
    use crate::ir::interpreter::{Values, run_with_memory};
    use crate::program::GpuGraphicsState;
    use crate::translation::shader_definitions::ShaderDefinitions;

    #[test]
    fn tessellation_control_outputs_are_loaded_from_the_requested_invocation() {
        const RZ: i32 = register_consts::REGISTER_ZERO_INDEX;
        const INDEX: i32 = 4;

        let position = attribute_consts::POSITION_X as i32 + 4;
        let user = attribute_consts::USER_ATTRIBUTE_BASE as i32 + 0x18;
        let user_id = IoVariable::UserDefined as u32;
        // The second invocation of the patch is in lane 9.
        let (lane, invocation) = (9, 1);
        for (src_b, requested) in [(INDEX, 0), (INDEX, 1), (INDEX, 2), (RZ, invocation)] {
            for (attribute, is_phys, expected) in [
                (
                    position,
                    false,
                    vec![IoVariable::Position as u32, requested, 1],
                ),
                (user, false, vec![user_id, 1, requested, 2]),
                (user, true, vec![user_id, requested, 1, 2]),
            ] {
                let mut context = EmitterContext::new();
                context.set_gpu_accessor(Arc::new(NullGpuAccessor));
                context.definitions = ShaderDefinitions::graphics(
                    ShaderStage::TessellationControl,
                    GpuGraphicsState::default(),
                    false,
                    3,
                    OutputTopology::PointList,
                    0,
                );
                emit_ald(
                    &mut context,
                    0,
                    5,
                    src_b,
                    attribute,
                    0,
                    false,
                    true,
                    is_phys,
                );

                let gpr = |index| emitter_context::register(index, RegisterType::Gpr);
                let mut values = Values::from([
                    (gpr(INDEX), lane - invocation + requested),
                    (gpr(5), attribute as u32),
                ]);
                let code = context.operations_slice(0..context.operations_count());
                let mut loads = Vec::new();
                run_with_memory(code, &mut values, &mut |op, src| {
                    assert_eq!(op.inst, Instruction::LOAD);
                    if op.storage_kind == StorageKind::Output {
                        loads.push(src.to_vec());
                        return 0x1234;
                    }
                    assert_eq!(op.storage_kind, StorageKind::Input);
                    match IoVariable::from_i32(src[0] as i32) {
                        Some(IoVariable::SubgroupLaneId) => lane,
                        Some(IoVariable::InvocationId) => invocation,
                        other => panic!("{other:?}"),
                    }
                });
                assert_eq!(loads, [expected]);
                assert_eq!(values[&gpr(0)], 0x1234);
            }
        }
    }
}
