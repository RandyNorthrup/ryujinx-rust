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

fn emit_suatom(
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
            ShaderProperties::get_texture_format_atomic(
                context.gpu_accessor(),
                imm,
                DEFAULT_CBUF_SLOT,
            )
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
            DEFAULT_CBUF_SLOT,
            imm,
            1,
            false,
        )
    };

    let res = context.image_atomic(sampler_type, format, flags, set_and_binding, &sources_list);
    context.copy_to(emitter_context::register_from(d), res);
}

#[allow(clippy::too_many_lines)] // faithful 1:1 port of the C# SULD emitter
fn emit_suld(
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
        let src = emitter_context::register_from(Register::new(src_c, RegisterType::Gpr));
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
            ShaderProperties::get_texture_format(context.gpu_accessor(), handle, DEFAULT_CBUF_SLOT)
        };

        let set_and_binding = if is_bindless {
            SetBindingPair::default()
        } else {
            context.resource_manager_mut().get_texture_or_image_binding(
                Instruction::IMAGE_LOAD,
                sampler_type,
                format,
                flags,
                DEFAULT_CBUF_SLOT,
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
        if byte_address {
            let x_index = usize::from(is_bindless);
            let shift = emitter_context::const_val(get_component_size_in_bytes_log2_size(size));
            sources_list[x_index] = context.shift_right_s32(sources_list[x_index], shift);
        }

        let components = get_components(size);
        let comp_mask = (1 << components) - 1;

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

        let format = get_texture_format_size(size);

        let set_and_binding = if is_bindless {
            SetBindingPair::default()
        } else {
            context.resource_manager_mut().get_texture_or_image_binding(
                Instruction::IMAGE_LOAD,
                sampler_type,
                format,
                flags,
                DEFAULT_CBUF_SLOT,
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

        // Sign/zero extension for sub-32-bit types.
        if !dests.is_empty() {
            match size {
                SuSize::U8 => {
                    let ext = zero_extend_to_32(context, dests[0], 8);
                    context.copy_to(dests[0], ext);
                }
                SuSize::U16 => {
                    let ext = zero_extend_to_32(context, dests[0], 16);
                    context.copy_to(dests[0], ext);
                }
                SuSize::S8 => {
                    let ext = sign_extend_to_32(context, dests[0], 8);
                    context.copy_to(dests[0], ext);
                }
                SuSize::S16 => {
                    let ext = sign_extend_to_32(context, dests[0], 16);
                    context.copy_to(dests[0], ext);
                }
                _ => {}
            }
        }
    }
}

fn emit_sured(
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
            ShaderProperties::get_texture_format_atomic(
                context.gpu_accessor(),
                imm,
                DEFAULT_CBUF_SLOT,
            )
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
            DEFAULT_CBUF_SLOT,
            imm,
            1,
            false,
        )
    };

    context.image_atomic(sampler_type, format, flags, set_and_binding, &sources_list);
}

fn emit_sust(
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
) {
    let mut sampler_type = convert_sampler_type(dimensions);

    if sampler_type == SamplerType::NONE {
        context.log("Invalid image store sampler type.");
        return;
    }

    let mut sources_list: Vec<Operand> = Vec::new();

    if is_bindless {
        let src = emitter_context::register_from(Register::new(src_c, RegisterType::Gpr));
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
            format = ShaderProperties::get_texture_format(
                context.gpu_accessor(),
                imm,
                DEFAULT_CBUF_SLOT,
            );
        }
    } else {
        if byte_address {
            let x_index = usize::from(is_bindless);
            let shift = emitter_context::const_val(get_component_size_in_bytes_log2_size(size));
            sources_list[x_index] = context.shift_right_s32(sources_list[x_index], shift);
        }

        let components = get_components(size);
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
            DEFAULT_CBUF_SLOT,
            handle,
            1,
            false,
        )
    };

    context.image_store(sampler_type, format, flags, set_and_binding, &sources_list);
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
