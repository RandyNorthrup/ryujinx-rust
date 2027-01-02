// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Texture instruction emitters (TEX, TEXB, TEXS, TLD, TLDB, TLDS,
//! TLD4, TLD4B, TLD4S, TMML, TMMLB, TXD, TXDB, TXQ, TXQB and F16 variants).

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
    InstTex, InstTexB, InstTexs, InstTld, InstTld4, InstTld4B, InstTld4s, InstTldB, InstTlds,
    InstTmml, InstTmmlB, InstTxd, InstTxdB, InstTxq, InstTxqB,
};
use crate::decoders::operand_enums::{
    Lod, TexComp, TexDim, TexOffset, TexQuery, TexsTarget, TldsTarget,
};
use crate::descriptors::SetBindingPair;
use crate::enums::{SamplerType, TextureFormat};
use crate::ir::DEFAULT_CBUF_SLOT;
use crate::ir::texture_flags::TextureFlags;
use crate::ir::{Instruction, Operand, Register, RegisterType, register_consts};
use crate::translation::emitter_context::{self, EmitterContext};

/// Promote 1D textures to 2D (always enabled, matches upstream).
const SAMPLE_1D_AS_2D: bool = true;

/// Write-mask look-up table. Indexed by `[dest2 == RZ ? 0 : 1][w_mask]`.
/// Maps the 3-bit TEXS/TLDS/TLD4S write-mask to a 4-bit component mask. The exact
/// values are Maxwell's (C# `InstEmitTexture._maskLut`, InstEmitTexture.cs:13-17):
/// row 0 is the single-destination form (`dest2 == RZ`), row 1 the dual-destination
/// form, where masks 5-7 are no-writes.
static MASK_LUT: [[i32; 8]; 2] = [
    [
        0b0001, 0b0010, 0b0100, 0b1000, 0b0011, 0b1001, 0b1010, 0b1100,
    ],
    [
        0b0111, 0b1011, 0b1101, 0b1110, 0b1111, 0b0000, 0b0000, 0b0000,
    ],
];

/// Texture-short sub-type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TexsType {
    Texs,
    Tlds,
    Tld4s,
}

// =======================================================================
// Public instruction entry points
// =======================================================================

pub fn tex(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstTex>() };
    emit_tex(
        context,
        TextureFlags::NONE,
        op.dim(),
        op.lod(),
        op.tid_b() as i32,
        op.w_mask() as i32,
        op.src_a() as i32,
        op.src_b() as i32,
        op.dest() as i32,
        false,
        op.dc(),
        op.aoffi(),
    );
}

pub fn tex_b(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstTexB>() };
    emit_tex(
        context,
        TextureFlags::BINDLESS,
        op.dim(),
        op.lodb(),
        0,
        op.w_mask() as i32,
        op.src_a() as i32,
        op.src_b() as i32,
        op.dest() as i32,
        false,
        op.dc(),
        op.aoffib(),
    );
}

pub fn texs(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstTexs>() };
    emit_texs(
        context,
        TexsType::Texs,
        op.tid_b() as i32,
        op.w_mask() as i32,
        op.src_a() as i32,
        op.src_b() as i32,
        op.dest() as i32,
        op.dest2() as i32,
        false,
    );
}

pub fn texs_f16(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstTexs>() };
    emit_texs(
        context,
        TexsType::Texs,
        op.tid_b() as i32,
        op.w_mask() as i32,
        op.src_a() as i32,
        op.src_b() as i32,
        op.dest() as i32,
        op.dest2() as i32,
        true,
    );
}

pub fn tld(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstTld>() };
    let lod_mode = if op.lod() { Lod::Ll } else { Lod::Lz };
    emit_tex(
        context,
        TextureFlags::INT_COORDS,
        op.dim(),
        lod_mode,
        op.tid_b() as i32,
        op.w_mask() as i32,
        op.src_a() as i32,
        op.src_b() as i32,
        op.dest() as i32,
        op.ms(),
        false,
        op.toff(),
    );
}

pub fn tld_b(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstTldB>() };
    let lod_mode = if op.lod() { Lod::Ll } else { Lod::Lz };
    emit_tex(
        context,
        TextureFlags::INT_COORDS | TextureFlags::BINDLESS,
        op.dim(),
        lod_mode,
        0,
        op.w_mask() as i32,
        op.src_a() as i32,
        op.src_b() as i32,
        op.dest() as i32,
        op.ms(),
        false,
        op.toff(),
    );
}

pub fn tlds(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstTlds>() };
    emit_texs(
        context,
        TexsType::Tlds,
        op.tid_b() as i32,
        op.w_mask() as i32,
        op.src_a() as i32,
        op.src_b() as i32,
        op.dest() as i32,
        op.dest2() as i32,
        false,
    );
}

pub fn tlds_f16(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstTlds>() };
    emit_texs(
        context,
        TexsType::Tlds,
        op.tid_b() as i32,
        op.w_mask() as i32,
        op.src_a() as i32,
        op.src_b() as i32,
        op.dest() as i32,
        op.dest2() as i32,
        true,
    );
}

pub fn tld4(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstTld4>() };
    emit_tld4(
        context,
        op.dim(),
        op.tex_comp(),
        op.tid_b() as i32,
        op.w_mask() as i32,
        op.src_a() as i32,
        op.src_b() as i32,
        op.dest() as i32,
        op.toff(),
        op.dc(),
        false,
    );
}

pub fn tld4_b(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstTld4B>() };
    emit_tld4(
        context,
        op.dim(),
        op.tex_comp(),
        0,
        op.w_mask() as i32,
        op.src_a() as i32,
        op.src_b() as i32,
        op.dest() as i32,
        op.toff(),
        op.dc(),
        true,
    );
}

pub fn tld4s(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstTld4s>() };
    emit_texs(
        context,
        TexsType::Tld4s,
        op.tid_b() as i32,
        4,
        op.src_a() as i32,
        op.src_b() as i32,
        op.dest() as i32,
        op.dest2() as i32,
        false,
    );
}

pub fn tld4s_f16(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstTld4s>() };
    emit_texs(
        context,
        TexsType::Tld4s,
        op.tid_b() as i32,
        4,
        op.src_a() as i32,
        op.src_b() as i32,
        op.dest() as i32,
        op.dest2() as i32,
        true,
    );
}

pub fn tmml(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstTmml>() };
    emit_tmml(
        context,
        op.dim(),
        op.tid_b() as i32,
        op.w_mask() as i32,
        op.src_a() as i32,
        op.src_b() as i32,
        op.dest() as i32,
        false,
    );
}

pub fn tmml_b(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstTmmlB>() };
    emit_tmml(
        context,
        op.dim(),
        0,
        op.w_mask() as i32,
        op.src_a() as i32,
        op.src_b() as i32,
        op.dest() as i32,
        true,
    );
}

pub fn txd(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstTxd>() };
    emit_txd(
        context,
        op.dim(),
        op.tid_b() as i32,
        op.w_mask() as i32,
        op.src_a() as i32,
        op.src_b() as i32,
        op.dest() as i32,
        op.toff(),
        false,
    );
}

pub fn txd_b(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstTxdB>() };
    emit_txd(
        context,
        op.dim(),
        0,
        op.w_mask() as i32,
        op.src_a() as i32,
        op.src_b() as i32,
        op.dest() as i32,
        op.toff(),
        true,
    );
}

pub fn txq(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstTxq>() };
    emit_txq(
        context,
        op.tex_query(),
        op.tid_b() as i32,
        op.w_mask() as i32,
        op.src_a() as i32,
        op.dest() as i32,
        false,
    );
}

pub fn txq_b(context: &mut EmitterContext) {
    let op = unsafe { context.get_op::<InstTxqB>() };
    emit_txq(
        context,
        op.tex_query(),
        0,
        op.w_mask() as i32,
        op.src_a() as i32,
        op.dest() as i32,
        true,
    );
}

// =======================================================================
// Private emitters
// =======================================================================

fn emit_tex(
    context: &mut EmitterContext,
    mut flags: TextureFlags,
    dimensions: TexDim,
    lod_mode: Lod,
    imm: i32,
    component_mask: i32,
    mut ra_index: i32,
    mut rb_index: i32,
    rd_index: i32,
    is_multisample: bool,
    has_depth_compare: bool,
    has_offset: bool,
) {
    if rd_index == register_consts::REGISTER_ZERO_INDEX {
        return;
    }

    let mut sources_list: Vec<Operand> = Vec::new();

    let mut sampler_type = convert_sampler_type_dim(dimensions);
    let is_array = sampler_type.is_array();
    let is_bindless = flags.contains(TextureFlags::BINDLESS);

    let array_index = if is_array {
        Some(ra(context, &mut ra_index))
    } else {
        None
    };

    if is_bindless {
        sources_list.push(rb(context, &mut rb_index));
    }

    let has_lod = u8::from(lod_mode) > u8::from(Lod::Lz);

    if sampler_type == SamplerType::TEXTURE_1D
        && (flags & !TextureFlags::BINDLESS) == TextureFlags::INT_COORDS
        && !(has_lod || has_depth_compare || has_offset || is_array || is_multisample)
    {
        // For bindless, assume buffer when 1D + int coords (most common).
        let is_type_buffer = is_bindless || {
            context
                .gpu_accessor()
                .query_sampler_type(imm, DEFAULT_CBUF_SLOT)
                == SamplerType::TEXTURE_BUFFER
        };
        if is_type_buffer {
            sampler_type = SamplerType::TEXTURE_BUFFER;
        }
    }

    let coords_count = sampler_type.dimensions() as i32;
    for _ in 0..coords_count {
        sources_list.push(ra(context, &mut ra_index));
    }

    let is_1d_to_2d = SAMPLE_1D_AS_2D && sampler_type.base_type() == SamplerType::TEXTURE_1D.bits();
    if is_1d_to_2d {
        sources_list.push(emitter_context::const_f(0.0));
        sampler_type = SamplerType::from_bits(
            SamplerType::TEXTURE_2D.bits() | (sampler_type.bits() & !SamplerType::MASK),
        );
    }

    if let Some(ai) = array_index {
        sources_list.push(ai);
    }

    let lod_value = if has_lod {
        rb(context, &mut rb_index)
    } else {
        emitter_context::const_f(0.0)
    };

    let packed_offs = if has_offset {
        Some(rb(context, &mut rb_index))
    } else {
        None
    };

    if has_depth_compare {
        sources_list.push(rb(context, &mut rb_index));
        sampler_type = sampler_type | SamplerType::SHADOW;
    }

    if matches!(lod_mode, Lod::Lz | Lod::Ll | Lod::Lla)
        && !is_multisample
        && sampler_type != SamplerType::TEXTURE_BUFFER
    {
        sources_list.push(lod_value);
        flags |= TextureFlags::LOD_LEVEL;
    }

    // The sample index takes the place of the level, before the offset.
    if is_multisample {
        sources_list.push(rb(context, &mut rb_index));
        sampler_type = sampler_type | SamplerType::MULTISAMPLE;
    }

    if let Some(po) = packed_offs {
        for index in 0..coords_count {
            sources_list.push(context.bitfield_extract_s32(
                po,
                emitter_context::const_val(index * 4),
                emitter_context::const_val(4),
            ));
        }
        if is_1d_to_2d {
            sources_list.push(emitter_context::const_val(0));
        }
        flags |= TextureFlags::OFFSET;
    }

    if matches!(lod_mode, Lod::Lb | Lod::Lba) {
        sources_list.push(lod_value);
        flags |= TextureFlags::LOD_BIAS;
    }

    let pop_count = (component_mask as u32).count_ones() as i32;
    let mut dests: Vec<Operand> = Vec::new();
    for i in 0..pop_count {
        if rd_index + i >= register_consts::REGISTER_ZERO_INDEX {
            break;
        }
        dests.push(emitter_context::register_from(Register::new(
            rd_index + i,
            RegisterType::Gpr,
        )));
    }

    let handle = if is_bindless { 0 } else { imm };
    emit_texture_sample(
        context,
        sampler_type,
        flags,
        handle,
        component_mask,
        &dests,
        &sources_list,
    );
}

#[allow(clippy::too_many_lines)]
fn emit_texs(
    context: &mut EmitterContext,
    texs_type: TexsType,
    imm: i32,
    write_mask: i32,
    mut src_a: i32,
    mut src_b: i32,
    dest: i32,
    dest2: i32,
    is_f16: bool,
) {
    if dest == register_consts::REGISTER_ZERO_INDEX && dest2 == register_consts::REGISTER_ZERO_INDEX
    {
        return;
    }

    let mut sources_list: Vec<Operand> = Vec::new();

    let mut sampler_type: SamplerType;
    let mut flags: TextureFlags;

    match texs_type {
        TexsType::Texs => {
            let texs_op = unsafe { context.get_op::<InstTexs>() };
            sampler_type = convert_sampler_type_texs(texs_op.target());

            if sampler_type == SamplerType::NONE {
                context.log("Invalid texture sampler type.");
                return;
            }

            flags = convert_texture_flags_texs(texs_op.target());

            if sampler_type.is_array() {
                let array_index = ra(context, &mut src_a);
                sources_list.push(ra(context, &mut src_a));
                sources_list.push(rb(context, &mut src_b));
                sources_list.push(array_index);

                if sampler_type.is_shadow() {
                    sources_list.push(rb(context, &mut src_b));
                }

                if flags.contains(TextureFlags::LOD_LEVEL) {
                    sources_list.push(emitter_context::const_f(0.0));
                }
            } else {
                match texs_op.target() {
                    TexsTarget::Texture1DLodZero => {
                        sources_list.push(ra(context, &mut src_a));
                        if SAMPLE_1D_AS_2D {
                            sources_list.push(emitter_context::const_f(0.0));
                            sampler_type = SamplerType::from_bits(
                                (sampler_type.bits() & !SamplerType::MASK)
                                    | SamplerType::TEXTURE_2D.bits(),
                            );
                        }
                        sources_list.push(emitter_context::const_f(0.0));
                    }
                    TexsTarget::Texture2D => {
                        sources_list.push(ra(context, &mut src_a));
                        sources_list.push(rb(context, &mut src_b));
                    }
                    TexsTarget::Texture2DLodZero => {
                        sources_list.push(ra(context, &mut src_a));
                        sources_list.push(rb(context, &mut src_b));
                        sources_list.push(emitter_context::const_f(0.0));
                    }
                    TexsTarget::Texture2DLodLevel
                    | TexsTarget::Texture2DDepthCompare
                    | TexsTarget::Texture3D
                    | TexsTarget::TextureCube => {
                        sources_list.push(ra(context, &mut src_a));
                        sources_list.push(ra(context, &mut src_a));
                        sources_list.push(rb(context, &mut src_b));
                    }
                    TexsTarget::Texture2DLodZeroDepthCompare | TexsTarget::Texture3DLodZero => {
                        sources_list.push(ra(context, &mut src_a));
                        sources_list.push(ra(context, &mut src_a));
                        sources_list.push(rb(context, &mut src_b));
                        sources_list.push(emitter_context::const_f(0.0));
                    }
                    TexsTarget::Texture2DLodLevelDepthCompare | TexsTarget::TextureCubeLodLevel => {
                        sources_list.push(ra(context, &mut src_a));
                        sources_list.push(ra(context, &mut src_a));
                        sources_list.push(rb(context, &mut src_b));
                        sources_list.push(rb(context, &mut src_b));
                    }
                    _ => {}
                }
            }
        }

        TexsType::Tlds => {
            let tlds_op = unsafe { context.get_op::<InstTlds>() };
            sampler_type = convert_sampler_type_tlds(tlds_op.target());

            if sampler_type == SamplerType::NONE {
                context.log("Invalid texel fetch sampler type.");
                return;
            }

            flags = convert_texture_flags_tlds(tlds_op.target()) | TextureFlags::INT_COORDS;

            if tlds_op.target() == TldsTarget::Texture1DLodZero {
                let is_buffer = context
                    .gpu_accessor()
                    .query_sampler_type(tlds_op.tid_b() as i32, DEFAULT_CBUF_SLOT)
                    == SamplerType::TEXTURE_BUFFER;
                if is_buffer {
                    sampler_type = SamplerType::TEXTURE_BUFFER;
                    flags &= !TextureFlags::LOD_LEVEL;
                }
            }

            match tlds_op.target() {
                TldsTarget::Texture1DLodZero => {
                    sources_list.push(ra(context, &mut src_a));
                    if sampler_type != SamplerType::TEXTURE_BUFFER {
                        if SAMPLE_1D_AS_2D {
                            sources_list.push(emitter_context::const_f(0.0));
                            sampler_type = SamplerType::from_bits(
                                (sampler_type.bits() & !SamplerType::MASK)
                                    | SamplerType::TEXTURE_2D.bits(),
                            );
                        }
                        sources_list.push(emitter_context::const_f(0.0));
                    }
                }
                TldsTarget::Texture1DLodLevel => {
                    sources_list.push(ra(context, &mut src_a));
                    if SAMPLE_1D_AS_2D {
                        sources_list.push(emitter_context::const_f(0.0));
                        sampler_type = SamplerType::from_bits(
                            (sampler_type.bits() & !SamplerType::MASK)
                                | SamplerType::TEXTURE_2D.bits(),
                        );
                    }
                    sources_list.push(rb(context, &mut src_b));
                }
                TldsTarget::Texture2DLodZero => {
                    sources_list.push(ra(context, &mut src_a));
                    sources_list.push(rb(context, &mut src_b));
                    sources_list.push(emitter_context::const_val(0));
                }
                TldsTarget::Texture2DLodZeroOffset => {
                    sources_list.push(ra(context, &mut src_a));
                    sources_list.push(ra(context, &mut src_a));
                    sources_list.push(emitter_context::const_val(0));
                }
                TldsTarget::Texture2DLodZeroMultisample
                | TldsTarget::Texture2DLodLevel
                | TldsTarget::Texture2DLodLevelOffset => {
                    sources_list.push(ra(context, &mut src_a));
                    sources_list.push(ra(context, &mut src_a));
                    sources_list.push(rb(context, &mut src_b));
                }
                TldsTarget::Texture3DLodZero => {
                    sources_list.push(ra(context, &mut src_a));
                    sources_list.push(ra(context, &mut src_a));
                    sources_list.push(rb(context, &mut src_b));
                    sources_list.push(emitter_context::const_val(0));
                }
                TldsTarget::Texture2DArrayLodZero => {
                    sources_list.push(rb(context, &mut src_b));
                    sources_list.push(rb(context, &mut src_b));
                    sources_list.push(ra(context, &mut src_a));
                    sources_list.push(emitter_context::const_val(0));
                }
                TldsTarget::Unknown(v) => {
                    context.log(&format!("Unsupported TLDS target {v:#x}."));
                }
            }

            if flags.contains(TextureFlags::OFFSET) {
                add_texture_offset(
                    context,
                    &mut sources_list,
                    &mut src_b,
                    sampler_type.dimensions() as i32,
                    4,
                    4,
                );
            }
        }

        TexsType::Tld4s => {
            let tld4s_op = unsafe { context.get_op::<InstTld4s>() };

            sources_list.push(ra(context, &mut src_a));
            if tld4s_op.dc() || tld4s_op.aoffi() {
                sources_list.push(ra(context, &mut src_a));
            } else {
                sources_list.push(rb(context, &mut src_b));
            }

            sampler_type = SamplerType::TEXTURE_2D;
            flags = TextureFlags::GATHER;

            let depth_compare_index = sources_list.len();

            if tld4s_op.aoffi() {
                add_texture_offset(
                    context,
                    &mut sources_list,
                    &mut src_b,
                    sampler_type.dimensions() as i32,
                    8,
                    6,
                );
                flags |= TextureFlags::OFFSET;
            }

            if tld4s_op.dc() {
                sources_list.insert(depth_compare_index, rb(context, &mut src_b));
                sampler_type = sampler_type | SamplerType::SHADOW;
            } else {
                sources_list.push(emitter_context::const_val(tld4s_op.tex_comp() as i32));
            }
        }
    }

    let component_mask =
        MASK_LUT[usize::from(dest2 != register_consts::REGISTER_ZERO_INDEX)][write_mask as usize];

    let components_count = (component_mask as u32).count_ones() as i32;

    let mut rd0 = [emitter_context::const_f(0.0), emitter_context::const_f(0.0)];
    let mut rd1 = [emitter_context::const_f(0.0), emitter_context::const_f(0.0)];

    let mut dests: Vec<Operand> = Vec::new();
    for i in 0..components_count {
        let high = (i >> 1) as usize;
        let low = (i & 1) as usize;

        if is_f16 {
            let loc = emitter_context::local();
            if high != 0 {
                rd1[low] = loc;
            } else {
                rd0[low] = loc;
            }
            dests.push(loc);
        } else {
            let rd_index = if high != 0 { dest2 } else { dest };
            let rd_index = if rd_index < register_consts::REGISTER_ZERO_INDEX {
                rd_index + low as i32
            } else {
                rd_index
            };
            dests.push(emitter_context::register_from(Register::new(
                rd_index,
                RegisterType::Gpr,
            )));
        }
    }

    let handle = imm;
    emit_texture_sample(
        context,
        sampler_type,
        flags,
        handle,
        component_mask,
        &dests,
        &sources_list,
    );

    if is_f16 {
        let packed0 = context.pack_half_2x16(rd0[0], rd0[1]);
        context.copy_to(
            emitter_context::register_from(Register::new(dest, RegisterType::Gpr)),
            packed0,
        );
        let packed1 = context.pack_half_2x16(rd1[0], rd1[1]);
        context.copy_to(
            emitter_context::register_from(Register::new(dest2, RegisterType::Gpr)),
            packed1,
        );
    }
}

fn emit_tld4(
    context: &mut EmitterContext,
    dimensions: TexDim,
    component: TexComp,
    imm: i32,
    component_mask: i32,
    mut src_a: i32,
    mut src_b: i32,
    dest: i32,
    offset: TexOffset,
    has_depth_compare: bool,
    is_bindless: bool,
) {
    if dest == register_consts::REGISTER_ZERO_INDEX {
        return;
    }

    let is_array = matches!(
        dimensions,
        TexDim::Array1d | TexDim::Array2d | TexDim::Array3d | TexDim::ArrayCube
    );

    let array_index = if is_array {
        Some(ra(context, &mut src_a))
    } else {
        None
    };

    let mut sources_list: Vec<Operand> = Vec::new();

    let mut sampler_type = convert_sampler_type_dim(dimensions);
    let mut flags = TextureFlags::GATHER;

    if is_bindless {
        sources_list.push(rb(context, &mut src_b));
        flags |= TextureFlags::BINDLESS;
    }

    let coords_count = sampler_type.dimensions() as i32;
    for _ in 0..coords_count {
        sources_list.push(ra(context, &mut src_a));
    }

    let is_1d_to_2d = SAMPLE_1D_AS_2D && sampler_type.base_type() == SamplerType::TEXTURE_1D.bits();

    if is_1d_to_2d {
        sources_list.push(emitter_context::const_f(0.0));
        sampler_type = SamplerType::from_bits(
            SamplerType::TEXTURE_2D.bits() | (sampler_type.bits() & !SamplerType::MASK),
        );
    }

    if let Some(ai) = array_index {
        sources_list.push(ai);
    }

    let has_any_offset = matches!(offset, TexOffset::Aoffi | TexOffset::Ptp);

    let packed_offs_0 = if has_any_offset {
        Some(rb(context, &mut src_b))
    } else {
        None
    };
    let packed_offs_1 = if offset == TexOffset::Ptp {
        Some(rb(context, &mut src_b))
    } else {
        None
    };

    if has_depth_compare {
        sources_list.push(rb(context, &mut src_b));
        sampler_type = sampler_type | SamplerType::SHADOW;
    }

    if has_any_offset {
        let offset_texels_count: i32 = if offset == TexOffset::Ptp { 4 } else { 1 };
        let packed_offs = [
            packed_offs_0.unwrap(),
            packed_offs_1.unwrap_or_else(|| packed_offs_0.unwrap()),
        ];

        for index in 0..(coords_count * offset_texels_count) {
            let packed = packed_offs[((index >> 2) & 1) as usize];
            sources_list.push(context.bitfield_extract_s32(
                packed,
                emitter_context::const_val((index & 3) * 8),
                emitter_context::const_val(6),
            ));
        }

        if is_1d_to_2d {
            for _ in 0..offset_texels_count {
                sources_list.push(emitter_context::const_val(0));
            }
        }

        flags |= if offset == TexOffset::Ptp {
            TextureFlags::OFFSETS
        } else {
            TextureFlags::OFFSET
        };
    }

    if !has_depth_compare {
        sources_list.push(emitter_context::const_val(component as i32));
    }

    let mut dests: Vec<Operand> = Vec::new();
    for i in 0..(component_mask as u32).count_ones() as i32 {
        if dest + i >= register_consts::REGISTER_ZERO_INDEX {
            break;
        }
        dests.push(emitter_context::register_from(Register::new(
            dest + i,
            RegisterType::Gpr,
        )));
    }

    emit_texture_sample(
        context,
        sampler_type,
        flags,
        imm,
        component_mask,
        &dests,
        &sources_list,
    );
}

fn emit_tmml(
    context: &mut EmitterContext,
    dimensions: TexDim,
    imm: i32,
    component_mask: i32,
    mut src_a: i32,
    mut src_b: i32,
    mut dest: i32,
    is_bindless: bool,
) {
    if dest == register_consts::REGISTER_ZERO_INDEX {
        return;
    }

    let mut flags = TextureFlags::empty();
    let mut sources_list: Vec<Operand> = Vec::new();

    if is_bindless {
        sources_list.push(rb(context, &mut src_b));
        flags |= TextureFlags::BINDLESS;
    }

    let mut sampler_type = convert_sampler_type_dim(dimensions);
    let coords_count = sampler_type.dimensions() as i32;

    let is_array = matches!(
        dimensions,
        TexDim::Array1d | TexDim::Array2d | TexDim::Array3d | TexDim::ArrayCube
    );

    let array_index = if is_array {
        Some(ra(context, &mut src_a))
    } else {
        None
    };

    for _ in 0..coords_count {
        sources_list.push(ra(context, &mut src_a));
    }

    if SAMPLE_1D_AS_2D && sampler_type.base_type() == SamplerType::TEXTURE_1D.bits() {
        sources_list.push(emitter_context::const_f(0.0));
        sampler_type = SamplerType::from_bits(
            SamplerType::TEXTURE_2D.bits() | (sampler_type.bits() & !SamplerType::MASK),
        );
    }

    if let Some(ai) = array_index {
        sources_list.push(ai);
    }

    let set_and_binding = if is_bindless {
        SetBindingPair::default()
    } else {
        context.resource_manager_mut().get_texture_or_image_binding(
            Instruction::LOD,
            sampler_type,
            TextureFormat::Unknown,
            flags,
            DEFAULT_CBUF_SLOT,
            imm,
            1,
            false,
        )
    };

    let mut comp_mask = component_mask;
    let mut comp_index = 0;
    while comp_mask != 0 {
        if comp_mask & 1 != 0 {
            if dest >= register_consts::REGISTER_ZERO_INDEX {
                break;
            }
            let d = emitter_context::register_from(Register::new(dest, RegisterType::Gpr));
            dest += 1;

            // Components z and w are non-standard; return 0.
            if comp_index >= 2 {
                context.log("Unsupported component z or w found");
                context.copy_to(d, emitter_context::const_val(0));
            } else {
                // The instruction component order is the inverse of GLSL's.
                let res = context.lod_op(
                    sampler_type,
                    flags,
                    set_and_binding,
                    comp_index ^ 1,
                    &sources_list,
                );
                let res =
                    context.fp_multiply(res, emitter_context::const_f(256.0), Instruction::FP32);
                let fixed_point = context.fp32_convert_to_s32(res);
                context.copy_to(d, fixed_point);
            }
        }
        comp_mask >>= 1;
        comp_index += 1;
    }
}

fn emit_txd(
    context: &mut EmitterContext,
    dimensions: TexDim,
    imm: i32,
    component_mask: i32,
    mut src_a: i32,
    mut src_b: i32,
    dest: i32,
    has_offset: bool,
    is_bindless: bool,
) {
    if dest == register_consts::REGISTER_ZERO_INDEX {
        return;
    }

    let mut flags = TextureFlags::DERIVATIVES;
    let mut sources_list: Vec<Operand> = Vec::new();

    if is_bindless {
        sources_list.push(ra(context, &mut src_a));
        flags |= TextureFlags::BINDLESS;
    }

    let mut sampler_type = convert_sampler_type_dim(dimensions);
    let coords_count = sampler_type.dimensions() as i32;

    for _ in 0..coords_count {
        sources_list.push(ra(context, &mut src_a));
    }

    let is_1d_to_2d = SAMPLE_1D_AS_2D && sampler_type.base_type() == SamplerType::TEXTURE_1D.bits();

    if is_1d_to_2d {
        sources_list.push(emitter_context::const_f(0.0));
        sampler_type = SamplerType::from_bits(
            SamplerType::TEXTURE_2D.bits() | (sampler_type.bits() & !SamplerType::MASK),
        );
    }

    let packed_params = ra(context, &mut src_a);

    let is_array = matches!(
        dimensions,
        TexDim::Array1d | TexDim::Array2d | TexDim::Array3d | TexDim::ArrayCube
    );

    if is_array {
        sources_list.push(context.bitwise_and(packed_params, emitter_context::const_val(0xffff)));
    }

    // Derivatives (X and Y).
    for _ in 0..2 * coords_count {
        sources_list.push(rb(context, &mut src_b));
        if is_1d_to_2d {
            sources_list.push(emitter_context::const_f(0.0));
        }
    }

    if has_offset {
        for index in 0..coords_count {
            sources_list.push(context.bitfield_extract_s32(
                packed_params,
                emitter_context::const_val(16 + index * 4),
                emitter_context::const_val(4),
            ));
        }
        if is_1d_to_2d {
            sources_list.push(emitter_context::const_val(0));
        }
        flags |= TextureFlags::OFFSET;
    }

    let mut dests: Vec<Operand> = Vec::new();
    for i in 0..(component_mask as u32).count_ones() as i32 {
        if dest + i >= register_consts::REGISTER_ZERO_INDEX {
            break;
        }
        dests.push(emitter_context::register_from(Register::new(
            dest + i,
            RegisterType::Gpr,
        )));
    }

    emit_texture_sample(
        context,
        sampler_type,
        flags,
        imm,
        component_mask,
        &dests,
        &sources_list,
    );
}

fn emit_txq(
    context: &mut EmitterContext,
    query: TexQuery,
    imm: i32,
    component_mask: i32,
    mut src_a: i32,
    mut dest: i32,
    is_bindless: bool,
) {
    if dest == register_consts::REGISTER_ZERO_INDEX {
        return;
    }

    let mut sources_list: Vec<Operand> = Vec::new();

    if is_bindless {
        sources_list.push(ra(context, &mut src_a));
    }
    sources_list.push(ra(context, &mut src_a));

    let sampler_type = if is_bindless {
        if query == TexQuery::TexHeaderTextureType {
            SamplerType::TEXTURE_2D | SamplerType::MULTISAMPLE
        } else if component_mask & 4 != 0 {
            SamplerType::TEXTURE_3D
        } else {
            SamplerType::TEXTURE_2D
        }
    } else {
        context
            .gpu_accessor()
            .query_sampler_type(imm, DEFAULT_CBUF_SLOT)
    };

    let flags = if is_bindless {
        TextureFlags::BINDLESS
    } else {
        TextureFlags::empty()
    };

    match query {
        TexQuery::TexHeaderDimension => {
            let set_and_binding = if is_bindless {
                SetBindingPair::default()
            } else {
                context.resource_manager_mut().get_texture_or_image_binding(
                    Instruction::TEXTURE_QUERY_SIZE,
                    sampler_type,
                    TextureFormat::Unknown,
                    flags,
                    DEFAULT_CBUF_SLOT,
                    imm,
                    1,
                    false,
                )
            };

            let mut comp_mask = component_mask;
            let mut comp_index = 0;
            while comp_mask != 0 {
                if comp_mask & 1 != 0 {
                    if dest >= register_consts::REGISTER_ZERO_INDEX {
                        break;
                    }
                    let d = emitter_context::register_from(Register::new(dest, RegisterType::Gpr));
                    dest += 1;
                    let res = context.texture_query_size(
                        sampler_type,
                        flags,
                        set_and_binding,
                        comp_index,
                        &sources_list,
                    );
                    context.copy_to(d, res);
                }
                comp_mask >>= 1;
                comp_index += 1;
            }
        }
        TexQuery::TexHeaderTextureType => {
            let set_and_binding = if is_bindless {
                SetBindingPair::default()
            } else {
                context.resource_manager_mut().get_texture_or_image_binding(
                    Instruction::TEXTURE_QUERY_SAMPLES,
                    sampler_type,
                    TextureFormat::Unknown,
                    flags,
                    DEFAULT_CBUF_SLOT,
                    imm,
                    1,
                    false,
                )
            };

            if component_mask & 4 != 0 {
                // Skip first 2 components if needed.
                if component_mask & 1 != 0 && dest < register_consts::REGISTER_ZERO_INDEX {
                    dest += 1;
                }
                if component_mask & 2 != 0 && dest < register_consts::REGISTER_ZERO_INDEX {
                    dest += 1;
                }

                if dest < register_consts::REGISTER_ZERO_INDEX {
                    let d = emitter_context::register_from(Register::new(dest, RegisterType::Gpr));
                    let res = context.texture_query_samples(
                        sampler_type,
                        flags,
                        set_and_binding,
                        &sources_list,
                    );
                    context.copy_to(d, res);
                }
            }
        }
        _ => {
            context.log(&format!("Invalid or unsupported query type \"{query:?}\"."));
        }
    }
}

// =======================================================================
// Shared final helper -- wraps texture sample emission
// =======================================================================

fn emit_texture_sample(
    context: &mut EmitterContext,
    sampler_type: SamplerType,
    flags: TextureFlags,
    handle: i32,
    component_mask: i32,
    dests: &[Operand],
    sources: &[Operand],
) {
    let set_and_binding = if flags.contains(TextureFlags::BINDLESS) {
        SetBindingPair::default()
    } else {
        context.resource_manager_mut().get_texture_or_image_binding(
            Instruction::TEXTURE_SAMPLE,
            sampler_type,
            TextureFormat::Unknown,
            flags,
            DEFAULT_CBUF_SLOT,
            handle,
            1,
            false,
        )
    };

    context.texture_sample(
        sampler_type,
        flags,
        set_and_binding,
        component_mask,
        dests,
        sources,
    );
}

// =======================================================================
// Register helpers (auto-incrementing Ra/Rb)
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

/// Adds packed texture offset components to the sources list.
fn add_texture_offset(
    context: &mut EmitterContext,
    sources_list: &mut Vec<Operand>,
    src_b: &mut i32,
    coords_count: i32,
    stride: i32,
    size: i32,
) {
    let packed_offs = rb(context, src_b);
    for index in 0..coords_count {
        sources_list.push(context.bitfield_extract_s32(
            packed_offs,
            emitter_context::const_val(index * stride),
            emitter_context::const_val(size),
        ));
    }
}

// =======================================================================
// Conversion helpers
// =======================================================================

pub(crate) const fn convert_sampler_type_dim(dimensions: TexDim) -> SamplerType {
    match dimensions {
        TexDim::Dim1d => SamplerType::TEXTURE_1D,
        TexDim::Array1d => {
            SamplerType::from_bits(SamplerType::TEXTURE_1D.bits() | SamplerType::ARRAY.bits())
        }
        TexDim::Dim2d => SamplerType::TEXTURE_2D,
        TexDim::Array2d => {
            SamplerType::from_bits(SamplerType::TEXTURE_2D.bits() | SamplerType::ARRAY.bits())
        }
        TexDim::Dim3d => SamplerType::TEXTURE_3D,
        TexDim::Array3d => {
            SamplerType::from_bits(SamplerType::TEXTURE_3D.bits() | SamplerType::ARRAY.bits())
        }
        TexDim::Cube => SamplerType::TEXTURE_CUBE,
        TexDim::ArrayCube => {
            SamplerType::from_bits(SamplerType::TEXTURE_CUBE.bits() | SamplerType::ARRAY.bits())
        }
    }
}

const fn convert_sampler_type_texs(target: TexsTarget) -> SamplerType {
    match target {
        TexsTarget::Texture1DLodZero => SamplerType::TEXTURE_1D,

        TexsTarget::Texture2D | TexsTarget::Texture2DLodZero | TexsTarget::Texture2DLodLevel => {
            SamplerType::TEXTURE_2D
        }

        TexsTarget::Texture2DDepthCompare
        | TexsTarget::Texture2DLodLevelDepthCompare
        | TexsTarget::Texture2DLodZeroDepthCompare => {
            SamplerType::from_bits(SamplerType::TEXTURE_2D.bits() | SamplerType::SHADOW.bits())
        }

        TexsTarget::Texture2DArray | TexsTarget::Texture2DArrayLodZero => {
            SamplerType::from_bits(SamplerType::TEXTURE_2D.bits() | SamplerType::ARRAY.bits())
        }

        TexsTarget::Texture2DArrayLodZeroDepthCompare => SamplerType::from_bits(
            SamplerType::TEXTURE_2D.bits() | SamplerType::ARRAY.bits() | SamplerType::SHADOW.bits(),
        ),

        TexsTarget::Texture3D | TexsTarget::Texture3DLodZero => SamplerType::TEXTURE_3D,

        TexsTarget::TextureCube | TexsTarget::TextureCubeLodLevel => SamplerType::TEXTURE_CUBE,
        TexsTarget::Unknown(_) => SamplerType::NONE,
    }
}

const fn convert_sampler_type_tlds(target: TldsTarget) -> SamplerType {
    match target {
        TldsTarget::Texture1DLodZero | TldsTarget::Texture1DLodLevel => SamplerType::TEXTURE_1D,

        TldsTarget::Texture2DLodZero
        | TldsTarget::Texture2DLodZeroOffset
        | TldsTarget::Texture2DLodLevel
        | TldsTarget::Texture2DLodLevelOffset => SamplerType::TEXTURE_2D,

        TldsTarget::Texture2DLodZeroMultisample => {
            SamplerType::from_bits(SamplerType::TEXTURE_2D.bits() | SamplerType::MULTISAMPLE.bits())
        }

        TldsTarget::Texture3DLodZero => SamplerType::TEXTURE_3D,

        TldsTarget::Texture2DArrayLodZero => {
            SamplerType::from_bits(SamplerType::TEXTURE_2D.bits() | SamplerType::ARRAY.bits())
        }
        TldsTarget::Unknown(_) => SamplerType::NONE,
    }
}

const fn convert_texture_flags_texs(target: TexsTarget) -> TextureFlags {
    match target {
        TexsTarget::Texture1DLodZero
        | TexsTarget::Texture2DLodZero
        | TexsTarget::Texture2DLodLevel
        | TexsTarget::Texture2DLodLevelDepthCompare
        | TexsTarget::Texture2DLodZeroDepthCompare
        | TexsTarget::Texture2DArrayLodZero
        | TexsTarget::Texture2DArrayLodZeroDepthCompare
        | TexsTarget::Texture3DLodZero
        | TexsTarget::TextureCubeLodLevel => TextureFlags::LOD_LEVEL,

        TexsTarget::Texture2D
        | TexsTarget::Texture2DDepthCompare
        | TexsTarget::Texture2DArray
        | TexsTarget::Texture3D
        | TexsTarget::TextureCube
        // Unknown targets carry no LOD-level flag; the paired sampler-type
        // lookup returns `NONE`, which the caller detects and logs.
        | TexsTarget::Unknown(_) => TextureFlags::NONE,
    }
}

const fn convert_texture_flags_tlds(target: TldsTarget) -> TextureFlags {
    match target {
        TldsTarget::Texture1DLodZero
        | TldsTarget::Texture1DLodLevel
        | TldsTarget::Texture2DLodZero
        | TldsTarget::Texture2DLodLevel
        | TldsTarget::Texture2DLodZeroMultisample
        | TldsTarget::Texture3DLodZero
        | TldsTarget::Texture2DArrayLodZero => TextureFlags::LOD_LEVEL,

        TldsTarget::Texture2DLodZeroOffset | TldsTarget::Texture2DLodLevelOffset => {
            TextureFlags::from_bits_truncate(
                TextureFlags::LOD_LEVEL.bits() | TextureFlags::OFFSET.bits(),
            )
        }
        TldsTarget::Unknown(_) => TextureFlags::NONE,
    }
}

// Build initial `TextureFlags` for a TEX/TLD instruction from the LOD mode
// and other boolean fields.
// NOTE: `InstTex.ms()` and `InstTldB.ms()` are not generated in operand_enums
// but the C# decoder has them. They are decoded from the `lod == Lz` + `ms`
// path in the original code. The TLD instruction type has `ms()` directly.

#[cfg(test)]
mod tests {
    use super::MASK_LUT;

    /// The TEXS/TLDS/TLD4S component write-mask LUT must match Maxwell's table
    /// exactly (C# `InstEmitTexture._maskLut`, InstEmitTexture.cs:13-17). It is
    /// indexed `[dest2 == RZ ? 0 : 1][write_mask]` and the result is both the
    /// texture op's component write mask and (via popcount) the number of
    /// destination registers — so a wrong entry makes nearly every short-form
    /// texture fetch write the wrong components to the wrong registers. A prior
    /// port carried a plausible-but-fabricated table that diverged at 13 of 16
    /// entries; this pins the verified values.
    #[test]
    fn mask_lut_matches_maxwell_reference() {
        // Row 0: single-destination form (`dest2 == RZ`).
        assert_eq!(
            MASK_LUT[0],
            [
                0b0001, 0b0010, 0b0100, 0b1000, 0b0011, 0b1001, 0b1010, 0b1100
            ],
        );
        // Row 1: dual-destination form (`dest2 != RZ`); masks 5-7 are no-writes.
        assert_eq!(
            MASK_LUT[1],
            [
                0b0111, 0b1011, 0b1101, 0b1110, 0b1111, 0b0000, 0b0000, 0b0000
            ],
        );

        // Consequences the fabricated table got wrong:
        // single-dest write_mask=3 selects ONE component (alpha), not two.
        assert_eq!(MASK_LUT[0][3], 0b1000);
        assert_eq!((MASK_LUT[0][3] as u32).count_ones(), 1);
        // single-dest write_mask=7 selects TWO components (b,a), not three.
        assert_eq!(MASK_LUT[0][7], 0b1100);
        assert_eq!((MASK_LUT[0][7] as u32).count_ones(), 2);
        // dual-dest write_mask=4 gathers all FOUR components across rd/rd2.
        assert_eq!(MASK_LUT[1][4], 0b1111);
        assert_eq!((MASK_LUT[1][4] as u32).count_ones(), 4);
        // dual-dest write_mask>=5 is a no-write (0 components), not a stray mask.
        assert_eq!(MASK_LUT[1][5], 0);
        assert_eq!(MASK_LUT[1][6], 0);
        assert_eq!(MASK_LUT[1][7], 0);
    }

    /// 1D `TLD` / `TLD.B` with `Lod::Lz` must promote to `SamplerType::TEXTURE_BUFFER`
    /// (and NOT pre-set `TextureFlags::LOD_LEVEL` before checking `flags == INT_COORDS`).
    #[test]
    fn tld_1d_lz_promotes_to_texture_buffer() {
        use super::emit_tex;
        use crate::decoders::operand_enums::{Lod, TexDim};
        use crate::descriptors::SetBindingPair;
        use crate::enums::{SamplerType, ShaderStage};
        use crate::gpu_accessor::GpuAccessor;
        use crate::ir::texture_flags::TextureFlags;
        use crate::translation::emitter_context::EmitterContext;
        use crate::translation::resource_manager::ResourceManager;
        use std::sync::Arc;

        struct BufferTexAccessor;
        impl GpuAccessor for BufferTexAccessor {
            fn get_code(&self, _address: u64, _minimum_size: i32) -> &[u64] {
                &[]
            }
            fn create_constant_buffer_binding(&self, index: i32) -> SetBindingPair {
                SetBindingPair::new(0, index)
            }
            fn create_image_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
                SetBindingPair::new(0, 0)
            }
            fn create_storage_buffer_binding(&self, index: i32) -> SetBindingPair {
                SetBindingPair::new(0, index)
            }
            fn create_texture_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
                SetBindingPair::new(0, 0)
            }
            fn query_sampler_array_length_from_pool(&self) -> i32 {
                0
            }
            fn query_texture_array_length_from_buffer(&self, _slot: i32) -> i32 {
                0
            }
            fn query_texture_array_length_from_pool(&self) -> i32 {
                0
            }
            fn query_sampler_type(&self, _handle: i32, _cbuf_slot: i32) -> SamplerType {
                SamplerType::TEXTURE_BUFFER
            }
        }

        let make_ctx = || {
            let acc: Arc<dyn GpuAccessor> = Arc::new(BufferTexAccessor);
            let mut ctx = EmitterContext::new();
            ctx.set_gpu_accessor(Arc::clone(&acc));
            ctx.set_resource_manager(ResourceManager::new(ShaderStage::Vertex, acc, None));
            ctx
        };

        // Bindless `TLD.B` 1D LZ -> always `TEXTURE_BUFFER`, no `LOD_LEVEL`.
        let mut ctx_b = make_ctx();
        emit_tex(
            &mut ctx_b,
            TextureFlags::INT_COORDS | TextureFlags::BINDLESS,
            TexDim::Dim1d,
            Lod::Lz,
            0,
            0b1111,
            0,
            2,
            4,
            false,
            false,
            false,
        );
        let ops_b = ctx_b.get_operations();
        let tex_op_b = ops_b
            .iter()
            .find_map(|n| n.as_texture_op())
            .expect("TLD.B emitted texture operation");
        assert_eq!(tex_op_b.sampler_type, SamplerType::TEXTURE_BUFFER);
        assert!(tex_op_b.flags.contains(TextureFlags::INT_COORDS));
        assert!(tex_op_b.flags.contains(TextureFlags::BINDLESS));
        assert!(!tex_op_b.flags.contains(TextureFlags::LOD_LEVEL));

        // Bound `TLD` 1D LZ querying `TEXTURE_BUFFER` -> `TEXTURE_BUFFER`, no `LOD_LEVEL`.
        let mut ctx = make_ctx();
        emit_tex(
            &mut ctx,
            TextureFlags::INT_COORDS,
            TexDim::Dim1d,
            Lod::Lz,
            0x10,
            0b1111,
            0,
            2,
            4,
            false,
            false,
            false,
        );
        let ops = ctx.get_operations();
        let tex_op = ops
            .iter()
            .find_map(|n| n.as_texture_op())
            .expect("TLD emitted texture operation");
        assert_eq!(tex_op.sampler_type, SamplerType::TEXTURE_BUFFER);
        assert!(!tex_op.flags.contains(TextureFlags::LOD_LEVEL));

        // 2D `TLD` LZ keeps `TEXTURE_2D` and adds `LOD_LEVEL`.
        let mut ctx_2d = make_ctx();
        emit_tex(
            &mut ctx_2d,
            TextureFlags::INT_COORDS,
            TexDim::Dim2d,
            Lod::Lz,
            0x10,
            0b1111,
            0,
            2,
            4,
            false,
            false,
            false,
        );
        let ops_2d = ctx_2d.get_operations();
        let tex_op_2d = ops_2d
            .iter()
            .find_map(|n| n.as_texture_op())
            .expect("2D TLD emitted texture operation");
        assert_eq!(tex_op_2d.sampler_type, SamplerType::TEXTURE_2D);
        assert!(tex_op_2d.flags.contains(TextureFlags::LOD_LEVEL));
    }

    #[test]
    fn multisample_fetches_take_the_sample_before_the_offset() {
        use super::emit_tex;
        use crate::decoders::operand_enums::{Lod, TexDim};
        use crate::enums::ShaderStage;
        use crate::gpu_accessor::NullGpuAccessor;
        use crate::ir::texture_flags::TextureFlags;
        use crate::ir::{Instruction, Operand, Register, RegisterType};
        use crate::translation::emitter_context::{EmitterContext, register_from};
        use crate::translation::resource_manager::ResourceManager;
        use std::sync::Arc;

        let mut ctx = EmitterContext::new();
        ctx.set_gpu_accessor(Arc::new(NullGpuAccessor));
        let accessor = Arc::new(NullGpuAccessor);
        ctx.set_resource_manager(ResourceManager::new(ShaderStage::Fragment, accessor, None));
        emit_tex(
            &mut ctx,
            TextureFlags::INT_COORDS,
            TexDim::Dim2d,
            Lod::Lz,
            0x10,
            0b1111,
            0,
            8,
            4,
            true,
            false,
            true,
        );
        let ops = ctx.get_operations();
        let tex_op = ops.iter().find_map(|n| n.as_texture_op()).unwrap();
        assert!(tex_op.sampler_type.is_multisample());
        assert!(tex_op.flags.contains(TextureFlags::OFFSET));

        // The offset is in R8, and the sample in R9.
        let gpr = |index| register_from(Register::new(index, RegisterType::Gpr));
        let definition = |value: &Operand| {
            let node = ops.iter().find(|node| node.dest() == Some(value));
            node.unwrap().as_operation().unwrap()
        };
        let sources: Vec<_> = tex_op.op.sources.iter().map(definition).collect();
        assert_eq!(sources.len(), 5);
        for (copy, index) in sources[..3].iter().zip([0, 1, 9]) {
            assert_eq!(copy.inst, Instruction::COPY);
            assert_eq!(*copy.source(0), gpr(index));
        }
        for extract in &sources[3..] {
            assert_eq!(extract.inst, Instruction::BITFIELD_EXTRACT_S32);
            assert_eq!(*definition(extract.source(0)).source(0), gpr(8));
        }
    }
}
