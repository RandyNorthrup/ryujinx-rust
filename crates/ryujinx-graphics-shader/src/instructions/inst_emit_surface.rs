// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Surface instruction emitters (SUATOM, SULD, SURED, SUST and variants).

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

use crate::decoders::inst_decoders::{
    InstSuatom, InstSuatomB, InstSuatomB2, InstSuatomCas, InstSuatomCasB, InstSuld, InstSuldB,
    InstSuldD, InstSuldDB, InstSured, InstSuredB, InstSust, InstSustB, InstSustD, InstSustDB,
};
use crate::decoders::operand_enums::{
    CacheOpLd, CacheOpSt, RedOp, SuDim, SuRgba, SuSize, SuatomOp, SuatomSize,
};
use crate::descriptors::SetBindingPair;
use crate::enums::{SamplerType, TextureFormat};
use crate::ir::DEFAULT_CBUF_SLOT;
use crate::ir::register_consts;
use crate::ir::texture_flags::TextureFlags;
use crate::ir::{Instruction, Operand, Register, RegisterType};
use crate::structured_ir::shader_properties::ShaderProperties;
use crate::translation::emitter_context::{self, EmitterContext};

use super::inst_emit_helper::{get_src_reg, sign_extend_to_32, zero_extend_to_32};

/// Promote 1D textures to 2D (always enabled).
const SAMPLE_1D_AS_2D: bool = true;

// =======================================================================
// Public instruction entry points
// =======================================================================

pub fn suatom_b(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstSuatomB>() };
    emit_suatom(
        context,
        op.dim(),
        op.op(),
        op.size(),
        0,
        op.src_a() as i32,
        op.src_b() as i32,
        op.src_c() as i32,
        op.dest() as i32,
        op.ba(),
        true,
        false,
    );
}

pub fn suatom(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstSuatom>() };
    emit_suatom(
        context,
        op.dim(),
        op.op(),
        op.size(),
        op.tid_b() as i32,
        op.src_a() as i32,
        op.src_b() as i32,
        0,
        op.dest() as i32,
        op.ba(),
        false,
        false,
    );
}

pub fn suatom_b2(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstSuatomB2>() };
    emit_suatom(
        context,
        op.dim(),
        op.op(),
        op.size(),
        0,
        op.src_a() as i32,
        op.src_b() as i32,
        op.src_c() as i32,
        op.dest() as i32,
        op.ba(),
        true,
        false,
    );
}

pub fn suatom_cas_b(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstSuatomCasB>() };
    emit_suatom(
        context,
        op.dim(),
        SuatomOp::Add,
        op.size(),
        0,
        op.src_a() as i32,
        op.src_b() as i32,
        op.src_c() as i32,
        op.dest() as i32,
        op.ba(),
        true,
        true,
    );
}

pub fn suatom_cas(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstSuatomCas>() };
    emit_suatom(
        context,
        op.dim(),
        SuatomOp::Add,
        op.size(),
        op.tid_b() as i32,
        op.src_a() as i32,
        op.src_b() as i32,
        0,
        op.dest() as i32,
        op.ba(),
        false,
        true,
    );
}

pub fn suld_db(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstSuldDB>() };
    emit_suld(
        context,
        op.cache_op(),
        op.dim(),
        op.size(),
        0,
        SuRgba::R,
        op.src_a() as i32,
        op.dest() as i32,
        op.src_c() as i32,
        false,
        op.ba(),
        true,
    );
}

pub fn suld_d(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstSuldD>() };
    emit_suld(
        context,
        op.cache_op(),
        op.dim(),
        op.size(),
        op.tid_b() as i32,
        SuRgba::R,
        op.src_a() as i32,
        op.dest() as i32,
        0,
        false,
        op.ba(),
        false,
    );
}

pub fn suld_b(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstSuldB>() };
    emit_suld(
        context,
        op.cache_op(),
        op.dim(),
        SuSize::B32,
        0,
        op.rgba(),
        op.src_a() as i32,
        op.dest() as i32,
        op.src_c() as i32,
        true,
        false,
        true,
    );
}

pub fn suld(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstSuld>() };
    emit_suld(
        context,
        op.cache_op(),
        op.dim(),
        SuSize::B32,
        op.tid_b() as i32,
        op.rgba(),
        op.src_a() as i32,
        op.dest() as i32,
        0,
        true,
        false,
        false,
    );
}

pub fn sured_b(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstSuredB>() };
    emit_sured(
        context,
        op.dim(),
        op.op(),
        op.size(),
        0,
        op.src_a() as i32,
        op.dest() as i32,
        op.src_c() as i32,
        op.ba(),
        true,
    );
}

pub fn sured(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstSured>() };
    emit_sured(
        context,
        op.dim(),
        op.op(),
        op.size(),
        op.tid_b() as i32,
        op.src_a() as i32,
        op.dest() as i32,
        0,
        op.ba(),
        false,
    );
}

pub fn sust_db(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstSustDB>() };
    emit_sust(
        context,
        op.cache_op(),
        op.dim(),
        op.size(),
        0,
        SuRgba::R,
        op.src_a() as i32,
        op.dest() as i32,
        op.src_c() as i32,
        false,
        op.ba(),
        true,
    );
}

pub fn sust_d(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstSustD>() };
    emit_sust(
        context,
        op.cache_op(),
        op.dim(),
        op.size(),
        op.tid_b() as i32,
        SuRgba::R,
        op.src_a() as i32,
        op.dest() as i32,
        0,
        false,
        op.ba(),
        false,
    );
}

pub fn sust_b(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstSustB>() };
    emit_sust(
        context,
        op.cache_op(),
        op.dim(),
        SuSize::B32,
        0,
        op.rgba(),
        op.src_a() as i32,
        op.dest() as i32,
        op.src_c() as i32,
        true,
        false,
        true,
    );
}

pub fn sust(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstSust>() };
    emit_sust(
        context,
        op.cache_op(),
        op.dim(),
        SuSize::B32,
        op.tid_b() as i32,
        op.rgba(),
        op.src_a() as i32,
        op.dest() as i32,
        0,
        true,
        false,
        false,
    );
}

// =======================================================================
// Private implementation
// =======================================================================

pub(crate) fn emit_suatom_ext(
    context: &mut EmitterContext,
    dimensions: SuDim,
    atomic_op: SuatomOp,
    size: SuatomSize,
    imm: i32,
    mut src_a: i32,
    mut src_b: i32,
    src_c: i32,
    dest: i32,
    byte_address: bool,
    is_bindless: bool,
    compare_and_swap: bool,
    cbuf_slot: i32,
) {
    let mut sampler_type = convert_sampler_type(dimensions);

    if sampler_type == SamplerType::NONE {
        context.log("Invalid image atomic sampler type.");
        return;
    }

    let d = Register::new(dest, RegisterType::Gpr);

    let mut sources_list: Vec<Operand> = Vec::new();

    if is_bindless {
        let src = get_src_reg(context, src_c, false);
        sources_list.push(context.copy(src));
    }

    let coords_count = sampler_type.dimensions() as i32;
    for _ in 0..coords_count {
        sources_list.push(ra(context, &mut src_a));
    }

    if SAMPLE_1D_AS_2D && sampler_type.base_type() == SamplerType::TEXTURE_1D.bits() {
        sources_list.push(emitter_context::const_val(0));
        sampler_type = SamplerType::from_bits(
            (sampler_type.bits() & !SamplerType::MASK) | SamplerType::TEXTURE_2D.bits(),
        );
    }

    if sampler_type.is_array() {
        sources_list.push(ra(context, &mut src_a));
        sampler_type = sampler_type | SamplerType::ARRAY;
    }

    if byte_address {
        let x_index = usize::from(is_bindless);
        let shift = emitter_context::const_val(get_component_size_in_bytes_log2_atom(size));
        sources_list[x_index] = context.shift_right_s32(sources_list[x_index], shift);
    }

    let format = if matches!(size, SuatomSize::Sd32 | SuatomSize::Sd64) {
        if is_bindless {
            TextureFormat::Unknown
        } else {
            ShaderProperties::get_texture_format_atomic(context.gpu_accessor(), imm, cbuf_slot)
        }
    } else {
        get_texture_format_atom(size)
    };

    if compare_and_swap {
        sources_list.push(rb(context, &mut src_b));
    }
    sources_list.push(rb(context, &mut src_b));

    let mut flags = if compare_and_swap {
        TextureFlags::CAS
    } else {
        get_atomic_op_flags(atomic_op)
    };

    if is_bindless {
        flags |= TextureFlags::BINDLESS;
    }

    let set_and_binding = if is_bindless {
        SetBindingPair::default()
    } else {
        context.resource_manager_mut().get_texture_or_image_binding(
            Instruction::IMAGE_ATOMIC,
            sampler_type,
            format,
            flags,
            cbuf_slot,
            imm,
            1,
            false,
        )
    };

    let res = context.image_atomic(sampler_type, format, flags, set_and_binding, &sources_list);
    context.copy_to(emitter_context::register_from(d), res);
}

fn emit_suatom(
    context: &mut EmitterContext,
    dimensions: SuDim,
    atomic_op: SuatomOp,
    size: SuatomSize,
    imm: i32,
    src_a: i32,
    src_b: i32,
    src_c: i32,
    dest: i32,
    byte_address: bool,
    is_bindless: bool,
    compare_and_swap: bool,
) {
    emit_suatom_ext(
        context,
        dimensions,
        atomic_op,
        size,
        imm,
        src_a,
        src_b,
        src_c,
        dest,
        byte_address,
        is_bindless,
        compare_and_swap,
        DEFAULT_CBUF_SLOT,
    );
}

#[allow(clippy::too_many_lines)] // faithful 1:1 port of the C# SULD emitter
pub(crate) fn emit_suld_ext(
    context: &mut EmitterContext,
    cache_op: CacheOpLd,
    dimensions: SuDim,
    size: SuSize,
    imm: i32,
    component_mask: SuRgba,
    mut src_a: i32,
    src_b: i32,
    src_c: i32,
    use_components: bool,
    byte_address: bool,
    is_bindless: bool,
    cbuf_slot: i32,
    handle_type: RegisterType,
) {
    if src_b == register_consts::REGISTER_ZERO_INDEX {
        return;
    }

    let mut sampler_type = convert_sampler_type(dimensions);

    if sampler_type == SamplerType::NONE {
        context.log("Invalid image store sampler type.");
        return;
    }

    let mut sources_list: Vec<Operand> = Vec::new();

    if is_bindless {
        let src = emitter_context::register_from(Register::new(src_c, handle_type));
        sources_list.push(context.copy(src));
    }

    let coords_count = sampler_type.dimensions() as i32;
    for _ in 0..coords_count {
        sources_list.push(ra(context, &mut src_a));
    }

    if SAMPLE_1D_AS_2D && sampler_type.base_type() == SamplerType::TEXTURE_1D.bits() {
        sources_list.push(emitter_context::const_val(0));
        sampler_type = SamplerType::from_bits(
            (sampler_type.bits() & !SamplerType::MASK) | SamplerType::TEXTURE_2D.bits(),
        );
    }

    if sampler_type.is_array() {
        sources_list.push(ra(context, &mut src_a));
    }

    let handle = imm;
    let mut flags = if is_bindless {
        TextureFlags::BINDLESS
    } else {
        TextureFlags::empty()
    };

    if cache_op == CacheOpLd::Cg {
        flags |= TextureFlags::COHERENT;
    }

    if use_components {
        let comp_count = (u32::from(u8::from(component_mask))).count_ones() as i32;
        let mut dests: Vec<Operand> = Vec::new();

        for i in 0..comp_count {
            if src_b + i >= register_consts::REGISTER_ZERO_INDEX {
                break;
            }
            dests.push(emitter_context::register_from(Register::new(
                src_b + i,
                RegisterType::Gpr,
            )));
        }

        let format = if is_bindless {
            TextureFormat::Unknown
        } else {
            ShaderProperties::get_texture_format(context.gpu_accessor(), handle, cbuf_slot)
        };

        let set_and_binding = if is_bindless {
            SetBindingPair::default()
        } else {
            context.resource_manager_mut().get_texture_or_image_binding(
                Instruction::IMAGE_LOAD,
                sampler_type,
                format,
                flags,
                cbuf_slot,
                handle,
                1,
                false,
            )
        };

        context.image_load(
            sampler_type,
            format,
            flags,
            set_and_binding,
            i32::from(u8::from(component_mask)),
            &dests,
            &sources_list,
        );
    } else {
        let components = get_components(size);
        let access_log2 = get_component_size_in_bytes_log2_size(size);
        let bound_fmt = if is_bindless {
            TextureFormat::Unknown
        } else {
            context
                .gpu_accessor()
                .query_texture_format(handle, cbuf_slot)
        };

        let mut dests: Vec<Operand> = Vec::new();
        for i in 0..components {
            if src_b + i >= register_consts::REGISTER_ZERO_INDEX {
                break;
            }
            dests.push(emitter_context::register_from(Register::new(
                src_b + i,
                RegisterType::Gpr,
            )));
        }

        if let Some((split_fmt, texel_log2)) = unformatted_split_plan(bound_fmt, access_log2) {
            let x_index = usize::from(is_bindless);
            let x_base = if byte_address {
                context.shift_right_s32(
                    sources_list[x_index],
                    emitter_context::const_val(texel_log2),
                )
            } else {
                context.shift_left(
                    sources_list[x_index],
                    emitter_context::const_val(access_log2 - texel_log2),
                )
            };

            let set_and_binding = context.resource_manager_mut().get_texture_or_image_binding(
                Instruction::IMAGE_LOAD,
                sampler_type,
                split_fmt,
                flags,
                cbuf_slot,
                handle,
                1,
                false,
            );

            emit_split_image_load(
                context,
                sampler_type,
                split_fmt,
                texel_log2,
                flags,
                set_and_binding,
                &sources_list,
                x_index,
                x_base,
                texels_per_word(access_log2, texel_log2),
                &dests,
            );
            extend_loaded_value(context, size, &dests);
            return;
        }

        if byte_address {
            let x_index = usize::from(is_bindless);
            let shift = emitter_context::const_val(access_log2);
            sources_list[x_index] = context.shift_right_s32(sources_list[x_index], shift);
        }

        let comp_mask = (1 << components) - 1;
        let format = get_texture_format_size(size);

        let set_and_binding = if is_bindless {
            SetBindingPair::default()
        } else {
            context.resource_manager_mut().get_texture_or_image_binding(
                Instruction::IMAGE_LOAD,
                sampler_type,
                format,
                flags,
                cbuf_slot,
                handle,
                1,
                false,
            )
        };

        context.image_load(
            sampler_type,
            format,
            flags,
            set_and_binding,
            comp_mask,
            &dests,
            &sources_list,
        );

        extend_loaded_value(context, size, &dests);
    }
}

/// Sign or zero extends the result of loads of sub-32-bit types.
fn extend_loaded_value(context: &mut EmitterContext, size: SuSize, dests: &[Operand]) {
    let Some(&dest) = dests.first() else {
        return;
    };
    let ext = match size {
        SuSize::U8 => zero_extend_to_32(context, dest, 8),
        SuSize::U16 => zero_extend_to_32(context, dest, 16),
        SuSize::S8 => sign_extend_to_32(context, dest, 8),
        SuSize::S16 => sign_extend_to_32(context, dest, 16),
        _ => return,
    };
    context.copy_to(dest, ext);
}

fn emit_suld(
    context: &mut EmitterContext,
    cache_op: CacheOpLd,
    dimensions: SuDim,
    size: SuSize,
    imm: i32,
    component_mask: SuRgba,
    src_a: i32,
    src_b: i32,
    src_c: i32,
    use_components: bool,
    byte_address: bool,
    is_bindless: bool,
) {
    emit_suld_ext(
        context,
        cache_op,
        dimensions,
        size,
        imm,
        component_mask,
        src_a,
        src_b,
        src_c,
        use_components,
        byte_address,
        is_bindless,
        DEFAULT_CBUF_SLOT,
        RegisterType::Gpr,
    );
}

pub(crate) fn emit_sured_ext(
    context: &mut EmitterContext,
    dimensions: SuDim,
    atomic_op: RedOp,
    size: SuatomSize,
    imm: i32,
    mut src_a: i32,
    mut src_b: i32,
    src_c: i32,
    byte_address: bool,
    is_bindless: bool,
    cbuf_slot: i32,
) {
    let mut sampler_type = convert_sampler_type(dimensions);

    if sampler_type == SamplerType::NONE {
        context.log("Invalid image reduction sampler type.");
        return;
    }

    let mut sources_list: Vec<Operand> = Vec::new();

    if is_bindless {
        let src = get_src_reg(context, src_c, false);
        sources_list.push(context.copy(src));
    }

    let coords_count = sampler_type.dimensions() as i32;
    for _ in 0..coords_count {
        sources_list.push(ra(context, &mut src_a));
    }

    if SAMPLE_1D_AS_2D && sampler_type.base_type() == SamplerType::TEXTURE_1D.bits() {
        sources_list.push(emitter_context::const_val(0));
        sampler_type = SamplerType::from_bits(
            (sampler_type.bits() & !SamplerType::MASK) | SamplerType::TEXTURE_2D.bits(),
        );
    }

    if sampler_type.is_array() {
        sources_list.push(ra(context, &mut src_a));
        sampler_type = sampler_type | SamplerType::ARRAY;
    }

    if byte_address {
        let x_index = usize::from(is_bindless);
        let shift = emitter_context::const_val(get_component_size_in_bytes_log2_atom(size));
        sources_list[x_index] = context.shift_right_s32(sources_list[x_index], shift);
    }

    let format = if matches!(size, SuatomSize::Sd32 | SuatomSize::Sd64) {
        if is_bindless {
            TextureFormat::Unknown
        } else {
            ShaderProperties::get_texture_format_atomic(context.gpu_accessor(), imm, cbuf_slot)
        }
    } else {
        get_texture_format_atom(size)
    };

    sources_list.push(rb(context, &mut src_b));

    let mut flags = get_atomic_op_flags(red_op_to_suatom_op(atomic_op));

    if is_bindless {
        flags |= TextureFlags::BINDLESS;
    }

    let set_and_binding = if is_bindless {
        SetBindingPair::default()
    } else {
        context.resource_manager_mut().get_texture_or_image_binding(
            Instruction::IMAGE_ATOMIC,
            sampler_type,
            format,
            flags,
            cbuf_slot,
            imm,
            1,
            false,
        )
    };

    context.image_atomic(sampler_type, format, flags, set_and_binding, &sources_list);
}

fn emit_sured(
    context: &mut EmitterContext,
    dimensions: SuDim,
    atomic_op: RedOp,
    size: SuatomSize,
    imm: i32,
    src_a: i32,
    src_b: i32,
    src_c: i32,
    byte_address: bool,
    is_bindless: bool,
) {
    emit_sured_ext(
        context,
        dimensions,
        atomic_op,
        size,
        imm,
        src_a,
        src_b,
        src_c,
        byte_address,
        is_bindless,
        DEFAULT_CBUF_SLOT,
    );
}

pub(crate) fn emit_sust_ext(
    context: &mut EmitterContext,
    cache_op: CacheOpSt,
    dimensions: SuDim,
    size: SuSize,
    imm: i32,
    component_mask: SuRgba,
    mut src_a: i32,
    mut src_b: i32,
    src_c: i32,
    use_components: bool,
    byte_address: bool,
    is_bindless: bool,
    cbuf_slot: i32,
    handle_type: RegisterType,
) {
    let mut sampler_type = convert_sampler_type(dimensions);

    if sampler_type == SamplerType::NONE {
        context.log("Invalid image store sampler type.");
        return;
    }

    let mut sources_list: Vec<Operand> = Vec::new();

    if is_bindless {
        let src = emitter_context::register_from(Register::new(src_c, handle_type));
        sources_list.push(context.copy(src));
    }

    let coords_count = sampler_type.dimensions() as i32;
    for _ in 0..coords_count {
        sources_list.push(ra(context, &mut src_a));
    }

    if SAMPLE_1D_AS_2D && sampler_type.base_type() == SamplerType::TEXTURE_1D.bits() {
        sources_list.push(emitter_context::const_val(0));
        sampler_type = SamplerType::from_bits(
            (sampler_type.bits() & !SamplerType::MASK) | SamplerType::TEXTURE_2D.bits(),
        );
    }

    if sampler_type.is_array() {
        sources_list.push(ra(context, &mut src_a));
    }

    let mut format = TextureFormat::Unknown;

    if use_components {
        let mut comp_mask = u32::from(u8::from(component_mask));
        while comp_mask != 0 {
            if comp_mask & 1 != 0 {
                sources_list.push(rb(context, &mut src_b));
            } else {
                // Preserve sparse channel slots (e.g. mask 0b0101 puts R in .x and B in .z).
                sources_list.push(emitter_context::const_val(0));
            }
            comp_mask >>= 1;
        }

        if !is_bindless {
            format = ShaderProperties::get_texture_format_for_store(
                context.gpu_accessor(),
                imm,
                cbuf_slot,
            );
        }
    } else {
        let components = get_components(size);
        let access_log2 = get_component_size_in_bytes_log2_size(size);
        let bound_fmt = if is_bindless {
            TextureFormat::Unknown
        } else {
            context.gpu_accessor().query_texture_format(imm, cbuf_slot)
        };

        if let Some((split_fmt, texel_log2)) = unformatted_split_plan(bound_fmt, access_log2) {
            let x_index = usize::from(is_bindless);
            let x_base = if byte_address {
                context.shift_right_s32(
                    sources_list[x_index],
                    emitter_context::const_val(texel_log2),
                )
            } else {
                context.shift_left(
                    sources_list[x_index],
                    emitter_context::const_val(access_log2 - texel_log2),
                )
            };

            let mut words: Vec<Operand> = Vec::with_capacity(components as usize);
            for _ in 0..components {
                words.push(rb(context, &mut src_b));
            }

            let mut flags = TextureFlags::empty();
            if cache_op == CacheOpSt::Cg {
                flags |= TextureFlags::COHERENT;
            }
            let set_and_binding = context.resource_manager_mut().get_texture_or_image_binding(
                Instruction::IMAGE_STORE,
                sampler_type,
                split_fmt,
                flags,
                cbuf_slot,
                imm,
                1,
                false,
            );

            emit_split_image_store(
                context,
                sampler_type,
                split_fmt,
                texel_log2,
                flags,
                set_and_binding,
                &sources_list,
                x_index,
                x_base,
                texels_per_word(access_log2, texel_log2),
                &words,
            );
            return;
        }

        if byte_address {
            let x_index = usize::from(is_bindless);
            let shift = emitter_context::const_val(access_log2);
            sources_list[x_index] = context.shift_right_s32(sources_list[x_index], shift);
        }

        for _ in 0..components {
            sources_list.push(rb(context, &mut src_b));
        }

        format = get_texture_format_size(size);
    }

    let handle = imm;
    let mut flags = if is_bindless {
        TextureFlags::BINDLESS
    } else {
        TextureFlags::empty()
    };

    if cache_op == CacheOpSt::Cg {
        flags |= TextureFlags::COHERENT;
    }

    let set_and_binding = if is_bindless {
        SetBindingPair::default()
    } else {
        context.resource_manager_mut().get_texture_or_image_binding(
            Instruction::IMAGE_STORE,
            sampler_type,
            format,
            flags,
            cbuf_slot,
            handle,
            1,
            false,
        )
    };

    context.image_store(sampler_type, format, flags, set_and_binding, &sources_list);
}

fn emit_sust(
    context: &mut EmitterContext,
    cache_op: CacheOpSt,
    dimensions: SuDim,
    size: SuSize,
    imm: i32,
    component_mask: SuRgba,
    src_a: i32,
    src_b: i32,
    src_c: i32,
    use_components: bool,
    byte_address: bool,
    is_bindless: bool,
) {
    emit_sust_ext(
        context,
        cache_op,
        dimensions,
        size,
        imm,
        component_mask,
        src_a,
        src_b,
        src_c,
        use_components,
        byte_address,
        is_bindless,
        DEFAULT_CBUF_SLOT,
        RegisterType::Gpr,
    );
}

// =======================================================================
// Register helpers (Ra/Rb auto-incrementing closures)
// =======================================================================

fn ra(context: &mut EmitterContext, src: &mut i32) -> Operand {
    if *src > register_consts::REGISTER_ZERO_INDEX {
        return emitter_context::const_val(0);
    }
    let reg = emitter_context::register_from(Register::new(*src, RegisterType::Gpr));
    *src += 1;
    context.copy(reg)
}

fn rb(context: &mut EmitterContext, src: &mut i32) -> Operand {
    if *src > register_consts::REGISTER_ZERO_INDEX {
        return emitter_context::const_val(0);
    }
    let reg = emitter_context::register_from(Register::new(*src, RegisterType::Gpr));
    *src += 1;
    context.copy(reg)
}

// =======================================================================
// Conversion helpers
// =======================================================================

const fn convert_sampler_type(dim: SuDim) -> SamplerType {
    match dim {
        SuDim::Dim1d => SamplerType::TEXTURE_1D,
        SuDim::Dim1dBuffer => SamplerType::TEXTURE_BUFFER,
        SuDim::Dim1dArray => {
            SamplerType::from_bits(SamplerType::TEXTURE_1D.bits() | SamplerType::ARRAY.bits())
        }
        SuDim::Dim2d => SamplerType::TEXTURE_2D,
        SuDim::Dim2dArray => {
            SamplerType::from_bits(SamplerType::TEXTURE_2D.bits() | SamplerType::ARRAY.bits())
        }
        SuDim::Dim3d => SamplerType::TEXTURE_3D,
        SuDim::Unknown(_) => SamplerType::NONE,
    }
}

const fn get_component_size_in_bytes_log2_atom(size: SuatomSize) -> i32 {
    match size {
        SuatomSize::U32
        | SuatomSize::S32
        | SuatomSize::F32FtzRn
        | SuatomSize::F16x2FtzRn
        | SuatomSize::Sd32 => 2,
        SuatomSize::U64 | SuatomSize::S64 | SuatomSize::Sd64 => 3,
    }
}

const fn get_texture_format_atom(size: SuatomSize) -> TextureFormat {
    match size {
        SuatomSize::U32 | SuatomSize::Sd32 => TextureFormat::R32Uint,
        SuatomSize::S32 => TextureFormat::R32Sint,
        SuatomSize::U64 | SuatomSize::S64 | SuatomSize::Sd64 => TextureFormat::R32G32Uint,
        SuatomSize::F32FtzRn => TextureFormat::R32Float,
        SuatomSize::F16x2FtzRn => TextureFormat::R16G16Float,
    }
}

const fn get_atomic_op_flags(op: SuatomOp) -> TextureFlags {
    match op {
        SuatomOp::Add => TextureFlags::ADD,
        SuatomOp::Min => TextureFlags::MINIMUM,
        SuatomOp::Max => TextureFlags::MAXIMUM,
        SuatomOp::Inc => TextureFlags::INCREMENT,
        SuatomOp::Dec => TextureFlags::DECREMENT,
        SuatomOp::And => TextureFlags::BITWISE_AND,
        SuatomOp::Or => TextureFlags::BITWISE_OR,
        SuatomOp::Xor => TextureFlags::BITWISE_XOR,
        SuatomOp::Exch => TextureFlags::SWAP,
        SuatomOp::Unknown(_) => TextureFlags::NONE,
    }
}

const fn get_components(size: SuSize) -> i32 {
    match size {
        SuSize::B64 => 2,
        SuSize::B128 | SuSize::UB128 => 4,
        _ => 1, // U8, S8, U16, S16, B32
    }
}

const fn get_component_size_in_bytes_log2_size(size: SuSize) -> i32 {
    match size {
        SuSize::U8 | SuSize::S8 => 0,
        SuSize::U16 | SuSize::S16 => 1,
        SuSize::B32 => 2,
        SuSize::B64 => 3,
        SuSize::B128 | SuSize::UB128 => 4,
    }
}

const fn get_texture_format_size(size: SuSize) -> TextureFormat {
    match size {
        SuSize::U8 => TextureFormat::R8Uint,
        SuSize::S8 => TextureFormat::R8Sint,
        SuSize::U16 => TextureFormat::R16Uint,
        SuSize::S16 => TextureFormat::R16Sint,
        SuSize::B32 => TextureFormat::R32Uint,
        SuSize::B64 => TextureFormat::R32G32Uint,
        SuSize::B128 | SuSize::UB128 => TextureFormat::R32G32B32A32Uint,
    }
}

const fn red_op_to_suatom_op(op: RedOp) -> SuatomOp {
    match op {
        RedOp::Add => SuatomOp::Add,
        RedOp::Min => SuatomOp::Min,
        RedOp::Max => SuatomOp::Max,
        RedOp::Inc => SuatomOp::Inc,
        RedOp::Dec => SuatomOp::Dec,
        RedOp::And => SuatomOp::And,
        RedOp::Or => SuatomOp::Or,
        RedOp::Xor => SuatomOp::Xor,
    }
}

/// When an unformatted `SUST.D`/`SULD.D` accesses a larger raw byte width
/// (`access_log2`, e.g. `B32` = 4 B) than the bound image's actual texel width
/// (`texel_log2`, e.g. `R16Float` = 2 B), Vulkan forbids reinterpreting the
/// image view across different texel-size classes. Returns the compatible
/// per-texel storage format and its `log2(bytes_per_texel)` when splitting
/// into multiple texel operations is needed.
const fn unformatted_split_plan(
    bound_fmt: TextureFormat,
    access_log2: i32,
) -> Option<(TextureFormat, i32)> {
    let (split_fmt, texel_log2) = match bound_fmt {
        TextureFormat::R8Unorm
        | TextureFormat::R8Snorm
        | TextureFormat::R8Uint
        | TextureFormat::R8Sint => (bound_fmt, 0),
        TextureFormat::R16Float
        | TextureFormat::R16Unorm
        | TextureFormat::R16Snorm
        | TextureFormat::R16Uint
        | TextureFormat::R16Sint
        | TextureFormat::R8G8Unorm
        | TextureFormat::R8G8Snorm
        | TextureFormat::R8G8Uint
        | TextureFormat::R8G8Sint => (bound_fmt, 1),
        TextureFormat::R32Float
        | TextureFormat::R32Uint
        | TextureFormat::R32Sint
        | TextureFormat::R16G16Float
        | TextureFormat::R16G16Unorm
        | TextureFormat::R16G16Snorm
        | TextureFormat::R16G16Uint
        | TextureFormat::R16G16Sint
        | TextureFormat::R8G8B8A8Unorm
        | TextureFormat::R8G8B8A8Snorm
        | TextureFormat::R8G8B8A8Uint
        | TextureFormat::R8G8B8A8Sint
        | TextureFormat::R10G10B10A2Unorm
        | TextureFormat::R10G10B10A2Uint
        | TextureFormat::R11G11B10Float => (TextureFormat::R32Uint, 2),
        TextureFormat::R32G32Float
        | TextureFormat::R32G32Uint
        | TextureFormat::R32G32Sint
        | TextureFormat::R16G16B16A16Float
        | TextureFormat::R16G16B16A16Unorm
        | TextureFormat::R16G16B16A16Snorm
        | TextureFormat::R16G16B16A16Uint
        | TextureFormat::R16G16B16A16Sint => (TextureFormat::R32G32Uint, 3),
        TextureFormat::R32G32B32A32Float
        | TextureFormat::R32G32B32A32Uint
        | TextureFormat::R32G32B32A32Sint
        | TextureFormat::Unknown
        | TextureFormat::UnknownUint
        | TextureFormat::UnknownSint => return None,
    };

    if texel_log2 < access_log2 {
        Some((split_fmt, texel_log2))
    } else {
        None
    }
}

/// Number of texels that each 32-bit register of a split access has data for. This is less
/// than what fits in a register for 8-bit and 16-bit accesses.
const fn texels_per_word(access_log2: i32, texel_log2: i32) -> i32 {
    let word_log2 = if access_log2 < 2 { access_log2 } else { 2 };
    if texel_log2 < word_log2 {
        1 << (word_log2 - texel_log2)
    } else {
        1
    }
}

/// Converts a normalized value to the integer that it is stored as, where `scale` is the
/// integer for 1.0. The product is not exact, so it needs to be rounded to nearest.
fn denormalize(
    context: &mut EmitterContext,
    value: Operand,
    scale: f32,
    is_signed: bool,
) -> Operand {
    let scaled = context.fp_multiply(value, emitter_context::const_f(scale), Instruction::FP32);
    let rounded = context.fp_round(scaled, Instruction::FP32);
    if is_signed {
        context.fp32_convert_to_s32(rounded)
    } else {
        context.fp32_convert_to_u32(rounded)
    }
}

fn emit_split_image_store(
    context: &mut EmitterContext,
    sampler_type: SamplerType,
    format: TextureFormat,
    texel_log2: i32,
    flags: TextureFlags,
    set_and_binding: SetBindingPair,
    base_coords: &[Operand],
    x_index: usize,
    x_base: Operand,
    texels_per_word: i32,
    words: &[Operand],
) {
    let emit_one = |ctx: &mut EmitterContext, x_off: i32, vals: &[Operand]| {
        let mut srcs = Vec::with_capacity(base_coords.len() + vals.len());
        srcs.extend_from_slice(base_coords);
        srcs[x_index] = if x_off == 0 {
            x_base
        } else {
            ctx.i_add(x_base, emitter_context::const_val(x_off))
        };
        srcs.extend_from_slice(vals);
        ctx.image_store(sampler_type, format, flags, set_and_binding, &srcs);
    };

    match texel_log2 {
        0 => {
            // 1 byte/texel: 4 texels per 32-bit word (or 2 for U16/S16).
            let mut x_off = 0i32;
            for &w in words {
                for b in 0..texels_per_word {
                    let bit = emitter_context::const_val(b * 8);
                    let val = match format {
                        TextureFormat::R8Uint => {
                            context.bitfield_extract_u32(w, bit, emitter_context::const_val(8))
                        }
                        TextureFormat::R8Sint => {
                            context.bitfield_extract_s32(w, bit, emitter_context::const_val(8))
                        }
                        TextureFormat::R8Unorm => {
                            let u =
                                context.bitfield_extract_u32(w, bit, emitter_context::const_val(8));
                            let f = context.i_convert_u32_to_fp32(u);
                            context.fp_multiply(
                                f,
                                emitter_context::const_f(1.0 / 255.0),
                                Instruction::FP32,
                            )
                        }
                        _ => {
                            let s =
                                context.bitfield_extract_s32(w, bit, emitter_context::const_val(8));
                            let f = context.i_convert_s32_to_fp32(s);
                            context.fp_multiply(
                                f,
                                emitter_context::const_f(1.0 / 127.0),
                                Instruction::FP32,
                            )
                        }
                    };
                    emit_one(context, x_off, &[val]);
                    x_off += 1;
                }
            }
        }
        1 => {
            // 2 bytes/texel: 2 texels per 32-bit word.
            let mut x_off = 0i32;
            for &w in words {
                match format {
                    TextureFormat::R16Float => {
                        let lo = context.unpack_half_2x16_low(w);
                        let hi = context.unpack_half_2x16_high(w);
                        emit_one(context, x_off, &[lo]);
                        emit_one(context, x_off + 1, &[hi]);
                    }
                    TextureFormat::R16Uint => {
                        let lo = context.bitfield_extract_u32(
                            w,
                            emitter_context::const_val(0),
                            emitter_context::const_val(16),
                        );
                        let hi = context.bitfield_extract_u32(
                            w,
                            emitter_context::const_val(16),
                            emitter_context::const_val(16),
                        );
                        emit_one(context, x_off, &[lo]);
                        emit_one(context, x_off + 1, &[hi]);
                    }
                    TextureFormat::R16Sint => {
                        let lo = context.bitfield_extract_s32(
                            w,
                            emitter_context::const_val(0),
                            emitter_context::const_val(16),
                        );
                        let hi = context.bitfield_extract_s32(
                            w,
                            emitter_context::const_val(16),
                            emitter_context::const_val(16),
                        );
                        emit_one(context, x_off, &[lo]);
                        emit_one(context, x_off + 1, &[hi]);
                    }
                    TextureFormat::R16Unorm => {
                        for half in 0..2i32 {
                            let u = context.bitfield_extract_u32(
                                w,
                                emitter_context::const_val(half * 16),
                                emitter_context::const_val(16),
                            );
                            let f = context.i_convert_u32_to_fp32(u);
                            let v = context.fp_multiply(
                                f,
                                emitter_context::const_f(1.0 / 65535.0),
                                Instruction::FP32,
                            );
                            emit_one(context, x_off + half, &[v]);
                        }
                    }
                    TextureFormat::R16Snorm => {
                        for half in 0..2i32 {
                            let s = context.bitfield_extract_s32(
                                w,
                                emitter_context::const_val(half * 16),
                                emitter_context::const_val(16),
                            );
                            let f = context.i_convert_s32_to_fp32(s);
                            let v = context.fp_multiply(
                                f,
                                emitter_context::const_f(1.0 / 32767.0),
                                Instruction::FP32,
                            );
                            emit_one(context, x_off + half, &[v]);
                        }
                    }
                    TextureFormat::R8G8Uint
                    | TextureFormat::R8G8Sint
                    | TextureFormat::R8G8Unorm
                    | TextureFormat::R8G8Snorm => {
                        for half in 0..2i32 {
                            let base_bit = half * 16;
                            let mut chans = [emitter_context::const_val(0); 2];
                            for c in 0..2i32 {
                                let bit = emitter_context::const_val(base_bit + c * 8);
                                chans[c as usize] = match format {
                                    TextureFormat::R8G8Uint => context.bitfield_extract_u32(
                                        w,
                                        bit,
                                        emitter_context::const_val(8),
                                    ),
                                    TextureFormat::R8G8Sint => context.bitfield_extract_s32(
                                        w,
                                        bit,
                                        emitter_context::const_val(8),
                                    ),
                                    TextureFormat::R8G8Unorm => {
                                        let u = context.bitfield_extract_u32(
                                            w,
                                            bit,
                                            emitter_context::const_val(8),
                                        );
                                        let f = context.i_convert_u32_to_fp32(u);
                                        context.fp_multiply(
                                            f,
                                            emitter_context::const_f(1.0 / 255.0),
                                            Instruction::FP32,
                                        )
                                    }
                                    _ => {
                                        let s = context.bitfield_extract_s32(
                                            w,
                                            bit,
                                            emitter_context::const_val(8),
                                        );
                                        let f = context.i_convert_s32_to_fp32(s);
                                        context.fp_multiply(
                                            f,
                                            emitter_context::const_f(1.0 / 127.0),
                                            Instruction::FP32,
                                        )
                                    }
                                };
                            }
                            emit_one(context, x_off + half, &chans);
                        }
                    }
                    _ => {}
                }
                x_off += 2;
            }
        }
        2 => {
            // 4 bytes/texel (`R32Uint`): 1 word per texel.
            for (i, &w) in words.iter().enumerate() {
                emit_one(context, i as i32, &[w]);
            }
        }
        3 => {
            // 8 bytes/texel (`R32G32Uint`): 2 words per texel.
            for (i, pair) in words.chunks(2).enumerate() {
                emit_one(context, i as i32, pair);
            }
        }
        _ => {}
    }
}

fn emit_split_image_load(
    context: &mut EmitterContext,
    sampler_type: SamplerType,
    format: TextureFormat,
    texel_log2: i32,
    flags: TextureFlags,
    set_and_binding: SetBindingPair,
    base_coords: &[Operand],
    x_index: usize,
    x_base: Operand,
    texels_per_word: i32,
    dests: &[Operand],
) {
    let load_one = |ctx: &mut EmitterContext, x_off: i32, comp_mask: i32, out: &[Operand]| {
        let mut srcs = base_coords.to_vec();
        srcs[x_index] = if x_off == 0 {
            x_base
        } else {
            ctx.i_add(x_base, emitter_context::const_val(x_off))
        };
        ctx.image_load(
            sampler_type,
            format,
            flags,
            set_and_binding,
            comp_mask,
            out,
            &srcs,
        );
    };

    match texel_log2 {
        0 => {
            for (w_idx, &dst) in dests.iter().enumerate() {
                let mut acc = emitter_context::const_val(0);
                for b in 0..texels_per_word {
                    let t = emitter_context::local();
                    load_one(context, (w_idx as i32) * texels_per_word + b, 1, &[t]);
                    let raw = match format {
                        TextureFormat::R8Unorm => denormalize(context, t, 255.0, false),
                        TextureFormat::R8Snorm => denormalize(context, t, 127.0, true),
                        _ => t,
                    };
                    acc = context.bitfield_insert(
                        acc,
                        raw,
                        emitter_context::const_val(b * 8),
                        emitter_context::const_val(8),
                    );
                }
                context.copy_to(dst, acc);
            }
        }
        1 => {
            for (w_idx, &dst) in dests.iter().enumerate() {
                let x0 = (w_idx as i32) * 2;
                let packed = match format {
                    TextureFormat::R16Float => {
                        let t0 = emitter_context::local();
                        let t1 = emitter_context::local();
                        load_one(context, x0, 1, &[t0]);
                        load_one(context, x0 + 1, 1, &[t1]);
                        context.pack_half_2x16(t0, t1)
                    }
                    TextureFormat::R16Uint | TextureFormat::R16Sint => {
                        let t0 = emitter_context::local();
                        let t1 = emitter_context::local();
                        load_one(context, x0, 1, &[t0]);
                        load_one(context, x0 + 1, 1, &[t1]);
                        context.bitfield_insert(
                            t0,
                            t1,
                            emitter_context::const_val(16),
                            emitter_context::const_val(16),
                        )
                    }
                    TextureFormat::R16Unorm | TextureFormat::R16Snorm => {
                        let t0 = emitter_context::local();
                        let t1 = emitter_context::local();
                        load_one(context, x0, 1, &[t0]);
                        load_one(context, x0 + 1, 1, &[t1]);
                        let is_signed = format == TextureFormat::R16Snorm;
                        let scale = if is_signed { 32767.0 } else { 65535.0 };
                        let i0 = denormalize(context, t0, scale, is_signed);
                        let i1 = denormalize(context, t1, scale, is_signed);
                        context.bitfield_insert(
                            i0,
                            i1,
                            emitter_context::const_val(16),
                            emitter_context::const_val(16),
                        )
                    }
                    _ => {
                        // R8G8* (2 channels per texel, 2 texels per word).
                        let mut acc = emitter_context::const_val(0);
                        for half in 0..2i32 {
                            let r = emitter_context::local();
                            let g = emitter_context::local();
                            load_one(context, x0 + half, 3, &[r, g]);
                            for (c, val) in [r, g].into_iter().enumerate() {
                                let raw = match format {
                                    TextureFormat::R8G8Unorm => {
                                        denormalize(context, val, 255.0, false)
                                    }
                                    TextureFormat::R8G8Snorm => {
                                        denormalize(context, val, 127.0, true)
                                    }
                                    _ => val,
                                };
                                acc = context.bitfield_insert(
                                    acc,
                                    raw,
                                    emitter_context::const_val(half * 16 + (c as i32) * 8),
                                    emitter_context::const_val(8),
                                );
                            }
                        }
                        acc
                    }
                };
                context.copy_to(dst, packed);
            }
        }
        2 => {
            for (i, &dst) in dests.iter().enumerate() {
                load_one(context, i as i32, 1, &[dst]);
            }
        }
        3 => {
            for (i, pair) in dests.chunks(2).enumerate() {
                let mask = (1 << pair.len()) - 1;
                load_one(context, i as i32, mask, pair);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use super::*;
    use crate::enums::ShaderStage;
    use crate::gpu_accessor::GpuAccessor;
    use crate::ir::{IrNode, OperandType};
    use crate::translation::resource_manager::ResourceManager;

    /// Accessor for shaders where all images have the same format.
    struct FormatGpuAccessor(TextureFormat);

    impl GpuAccessor for FormatGpuAccessor {
        fn get_code(&self, _address: u64, _minimum_size: i32) -> &[u64] {
            &[]
        }

        fn create_constant_buffer_binding(&self, index: i32) -> SetBindingPair {
            SetBindingPair::new(0, index)
        }

        fn create_image_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
            SetBindingPair::new(3, 0)
        }

        fn create_storage_buffer_binding(&self, index: i32) -> SetBindingPair {
            SetBindingPair::new(1, index)
        }

        fn create_texture_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
            SetBindingPair::new(2, 0)
        }

        fn query_texture_format(&self, _handle: i32, _cbuf_slot: i32) -> TextureFormat {
            self.0
        }

        fn query_sampler_array_length_from_pool(&self) -> i32 {
            1
        }

        fn query_texture_array_length_from_buffer(&self, _slot: i32) -> i32 {
            1
        }

        fn query_texture_array_length_from_pool(&self) -> i32 {
            1
        }
    }

    /// `R2`, which has the X coordinate of all accesses.
    const X: i32 = 2;
    /// `R8`, which has the data of all accesses.
    const DATA: i32 = 8;

    fn gpr(index: i32) -> Operand {
        emitter_context::register_from(Register::new(index, RegisterType::Gpr))
    }

    fn new_context(format: TextureFormat) -> EmitterContext {
        let accessor: Arc<dyn GpuAccessor> = Arc::new(FormatGpuAccessor(format));
        let mut ctx = EmitterContext::new();
        ctx.set_gpu_accessor(Arc::clone(&accessor));
        let stage = ShaderStage::Compute;
        ctx.set_resource_manager(ResourceManager::new(stage, accessor, None));
        ctx
    }

    /// Emits `SUST.D.<size>` to a 2D image with `format`.
    fn emit_store(format: TextureFormat, size: SuSize, byte_address: bool) -> Vec<IrNode> {
        let mut ctx = new_context(format);
        emit_sust(
            &mut ctx,
            CacheOpSt::Wb,
            SuDim::Dim2d,
            size,
            0,
            SuRgba::R,
            X,
            DATA,
            0,
            false,
            byte_address,
            false,
        );
        ctx.get_operations()
    }

    /// Emits `SULD.D.<size>` from a 2D image with `format`.
    fn emit_load(format: TextureFormat, size: SuSize, byte_address: bool) -> Vec<IrNode> {
        let mut ctx = new_context(format);
        emit_suld(
            &mut ctx,
            CacheOpLd::Ca,
            SuDim::Dim2d,
            size,
            0,
            SuRgba::R,
            X,
            DATA,
            0,
            false,
            byte_address,
            false,
        );
        ctx.get_operations()
    }

    /// Converts a texel like a host that rounds down. Only zero and one are always exact.
    fn normalize(texel: i32, max: f32) -> u32 {
        let value = (texel as f32 / max).max(-1.0);
        value.to_bits() - u32::from(value.fract() != 0.0)
    }

    /// Executes operations on a row of texels of an image with a single 8-bit component.
    fn execute(
        operations: &[IrNode],
        format: TextureFormat,
        registers: &mut HashMap<Operand, u32>,
        image: &mut HashMap<u32, u8>,
    ) {
        for node in operations {
            let op = match node {
                IrNode::TextureOp(tex_op) => &tex_op.op,
                node => node.as_operation().expect("operation"),
            };
            let value = |index: usize| {
                let source = op.source(index);
                if source.op_type == OperandType::Constant {
                    source.value as u32
                } else {
                    registers.get(source).copied().unwrap_or(0)
                }
            };
            let float = |index: usize| f32::from_bits(value(index));
            let signed = |texel: u8| i32::from(texel as i8);
            let result = match op.inst {
                Instruction::COPY => value(0),
                Instruction::ADD => value(0).wrapping_add(value(1)),
                Instruction::SHIFT_LEFT => value(0) << value(1),
                Instruction::SHIFT_RIGHT_S32 => ((value(0) as i32) >> value(1)) as u32,
                Instruction::BITWISE_AND => value(0) & value(1),
                Instruction::BITFIELD_EXTRACT_U32 => {
                    value(0) << (32 - value(1) - value(2)) >> (32 - value(2))
                }
                Instruction::BITFIELD_EXTRACT_S32 => {
                    let shifted = value(0) << (32 - value(1) - value(2));
                    (shifted as i32 >> (32 - value(2))) as u32
                }
                Instruction::BITFIELD_INSERT => {
                    let mask = (u32::MAX >> (32 - value(3))) << value(2);
                    value(0) & !mask | value(1) << value(2) & mask
                }
                Instruction::CONVERT_U32_TO_FP32 => (value(0) as f32).to_bits(),
                Instruction::CONVERT_S32_TO_FP32 => (value(0) as i32 as f32).to_bits(),
                Instruction::CONVERT_FP32_TO_U32 => float(0) as u32,
                Instruction::CONVERT_FP32_TO_S32 => float(0) as i32 as u32,
                inst if inst == Instruction::FP32 | Instruction::MULTIPLY => {
                    (float(0) * float(1)).to_bits()
                }
                inst if inst == Instruction::FP32 | Instruction::ROUND => {
                    float(0).round_ties_even().to_bits()
                }
                Instruction::IMAGE_LOAD => {
                    let texel = image.get(&value(0)).copied().unwrap_or(0);
                    match format {
                        TextureFormat::R8Uint => u32::from(texel),
                        TextureFormat::R8Sint => signed(texel) as u32,
                        TextureFormat::R8Unorm => normalize(i32::from(texel), 255.0),
                        _ => normalize(signed(texel), 127.0),
                    }
                }
                Instruction::IMAGE_STORE => {
                    let texel = match format {
                        TextureFormat::R8Uint | TextureFormat::R8Sint => value(2) as u8,
                        TextureFormat::R8Unorm => (float(2) * 255.0).round() as u8,
                        _ => (float(2).max(-1.0) * 127.0).round() as i8 as u8,
                    };
                    image.insert(value(0), texel);
                    continue;
                }
                inst => panic!("unexpected {inst:?}"),
            };
            registers.insert(op.dests[0], result);
        }
    }

    #[test]
    fn accesses_to_images_with_smaller_texels_only_use_their_own_texels() {
        for format in [
            TextureFormat::R8Uint,
            TextureFormat::R8Sint,
            TextureFormat::R8Unorm,
            TextureFormat::R8Snorm,
        ] {
            for (size, bytes) in [
                (SuSize::U16, 2),
                (SuSize::S16, 2),
                (SuSize::B32, 4),
                (SuSize::B64, 8),
            ] {
                for byte_address in [false, true] {
                    let data = [0xA1B2_9234_u32, 0x7F01_C3E5];
                    let x = if byte_address { 3 * bytes } else { 3 };
                    let mut registers = HashMap::from([
                        (gpr(X), x),
                        (gpr(DATA), data[0]),
                        (gpr(DATA + 1), data[1]),
                    ]);
                    let mut image = HashMap::new();
                    let store = emit_store(format, size, byte_address);
                    execute(&store, format, &mut registers, &mut image);

                    let mut texels: Vec<_> = image.iter().map(|(&x, &texel)| (x, texel)).collect();
                    texels.sort_unstable();
                    let stored = data.iter().flat_map(|word| word.to_le_bytes());
                    let expected: Vec<_> = (3 * bytes..4 * bytes).zip(stored).collect();
                    assert_eq!(texels, expected, "{format:?} {size:?}");

                    // The texels after the ones that are loaded must not be used.
                    image.insert(4 * bytes, 0x55);
                    let load = emit_load(format, size, byte_address);
                    execute(&load, format, &mut registers, &mut image);
                    let expected = match size {
                        SuSize::U16 => 0x9234,
                        SuSize::S16 => 0xFFFF_9234,
                        _ => data[0],
                    };
                    assert_eq!(registers[&gpr(DATA)], expected, "{format:?} {size:?}");
                    if size == SuSize::B64 {
                        assert_eq!(registers[&gpr(DATA + 1)], data[1], "{format:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn images_without_a_format_have_the_component_type_of_the_texture() {
        // The accessor supports loads and stores without a format.
        for (format, expected) in [
            (TextureFormat::R32Uint, TextureFormat::UnknownUint),
            (TextureFormat::R16G16Sint, TextureFormat::UnknownSint),
            (TextureFormat::R8G8B8A8Unorm, TextureFormat::Unknown),
            (TextureFormat::Unknown, TextureFormat::Unknown),
        ] {
            let mut ctx = new_context(format);
            let (size, rgba) = (SuSize::B32, SuRgba::Rgba);
            let dim = SuDim::Dim2d;
            let (load, store) = (CacheOpLd::Ca, CacheOpSt::Wb);
            emit_suld(
                &mut ctx, load, dim, size, 0, rgba, X, DATA, 0, true, false, false,
            );
            emit_sust(
                &mut ctx, store, dim, size, 0, rgba, X, DATA, 0, true, false, false,
            );
            let formats: Vec<_> = ctx
                .operations_slice(0..ctx.operations_count())
                .iter()
                .filter_map(IrNode::as_texture_op)
                .map(|tex_op| (tex_op.op.inst, tex_op.format))
                .collect();
            assert_eq!(
                formats,
                [
                    (Instruction::IMAGE_LOAD, expected),
                    (Instruction::IMAGE_STORE, expected)
                ]
            );

            // Both use one binding, and only the shader needs to know the component type.
            let images = ctx.resource_manager_mut().get_image_descriptors(true);
            assert_eq!(images.len(), 1);
            assert_eq!(images[0].format, TextureFormat::Unknown);
        }
    }

    #[test]
    fn split_loads_of_normalized_formats_are_exact() {
        for format in [TextureFormat::R8Unorm, TextureFormat::R8Snorm] {
            let load = emit_load(format, SuSize::U16, false);
            for texel in 0..=u8::MAX {
                // Both -128 and -127 are -1.0.
                if format == TextureFormat::R8Snorm && texel == 0x80 {
                    continue;
                }
                let mut registers = HashMap::new();
                let mut image = HashMap::from([(0, texel)]);
                execute(&load, format, &mut registers, &mut image);
                assert_eq!(registers[&gpr(DATA)], u32::from(texel), "{format:?}");
            }
        }
    }
}
