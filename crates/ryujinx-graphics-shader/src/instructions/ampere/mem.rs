// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Ampere (`SM86`/`SM87`) attribute, memory, surface, barrier, and texture emitters.

#![allow(
    dead_code,
    missing_docs,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::fn_params_excessive_bools,
    clippy::missing_const_for_fn,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use crate::decoders::ampere_op::AmpereOp;
use crate::decoders::operand_enums::{
    AtomOp, AtomSize, CacheOpLd, CacheOpSt, IpaOp, LsSize, LsSize2, RedOp, SuDim, SuRgba, SuSize,
    SuatomOp, SuatomSize, TexDim,
};
use crate::descriptors::SetBindingPair;
use crate::enums::{SamplerType, TextureFormat};
use crate::instructions::inst_emit_attribute::{emit_ald, emit_ast, emit_ipa, emit_out};
use crate::instructions::inst_emit_helper::get_src_reg;
use crate::instructions::inst_emit_memory::{
    emit_atomic_op, emit_load, emit_store, fresh_cas_shadow_reg, get_storage_kind, get_vector_count,
};
use crate::instructions::inst_emit_surface::{
    emit_suatom_ext, emit_suld_ext, emit_sured_ext, emit_sust_ext,
};
use crate::instructions::inst_emit_texture::convert_sampler_type_dim;
use crate::ir::texture_flags::TextureFlags;
use crate::ir::{
    DEFAULT_CBUF_SLOT, Instruction, IoVariable, Operand, Operation, RegisterType, StorageKind,
    register_consts,
};
use crate::translation::attribute_consts;
use crate::translation::emitter_context::{
    EmitterContext, const_f, const_val, label, local, register,
};

use super::alu::decode_atom_op;
use super::{a_fail, a_gpr, a_map_c0, a_set, ampere_opcodes};

const SAMPLE_1D_AS_2D: bool = true;

const fn decode_ls_size(v: i32) -> LsSize {
    match v & 7 {
        0 => LsSize::U8,
        1 => LsSize::S8,
        2 => LsSize::U16,
        3 => LsSize::S16,
        4 => LsSize::B32,
        5 => LsSize::B64,
        6 => LsSize::B128,
        _ => LsSize::UB128,
    }
}

fn decode_ls_size2(v: i32) -> LsSize2 {
    LsSize2::from((v & 7) as u8)
}

const fn decode_su_size(v: i32) -> SuSize {
    match v & 7 {
        0 => SuSize::U8,
        1 => SuSize::S8,
        2 => SuSize::U16,
        3 => SuSize::S16,
        4 => SuSize::B32,
        5 => SuSize::B64,
        6 => SuSize::B128,
        _ => SuSize::UB128,
    }
}

const fn decode_suatom_size(v: i32) -> SuatomSize {
    match v & 7 {
        0 => SuatomSize::U32,
        1 => SuatomSize::S32,
        2 => SuatomSize::U64,
        3 => SuatomSize::F32FtzRn,
        4 => SuatomSize::F16x2FtzRn,
        5 => SuatomSize::S64,
        6 => SuatomSize::Sd32,
        _ => SuatomSize::Sd64,
    }
}

const fn decode_red_op(v: i32) -> RedOp {
    match v & 7 {
        0 => RedOp::Add,
        1 => RedOp::Min,
        2 => RedOp::Max,
        3 => RedOp::Inc,
        4 => RedOp::Dec,
        5 => RedOp::And,
        6 => RedOp::Or,
        _ => RedOp::Xor,
    }
}

// ===========================================================================
// Attributes & Geometry
// ===========================================================================

pub fn a_ipa(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let addr = x.bits(64, 72) << 2;

    let idx_address = if x.opcode() == ampere_opcodes::IPA_IDX {
        let ur = register(x.bits(24, 30), RegisterType::Uniform);
        Some(context.i_add(ur, const_val(addr)))
    } else {
        None
    };

    let ipa_op = if x.bits(78, 80) == 1 {
        IpaOp::Constant
    } else {
        IpaOp::Pass
    };

    emit_ipa(
        context,
        idx_address,
        addr,
        ipa_op,
        register_consts::REGISTER_ZERO_INDEX,
        false,
        x.rd(),
    );
}

pub fn a_ld_tram(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let addr = x.bits(64, 72) << 2;
    let vertex_c = x.bits(72, 73) != 0;

    if addr < attribute_consts::USER_ATTRIBUTE_BASE as i32
        || addr >= attribute_consts::USER_ATTRIBUTE_END as i32
    {
        a_fail(context, &format!("LDTRAM of a[0x{addr:x}]"));
        return;
    }

    let location = (addr - attribute_consts::USER_ATTRIBUTE_BASE as i32) >> 4;
    let component = (addr >> 2) & 3;
    let count = if vertex_c { 1 } else { 2 };

    for i in 0..count {
        if x.rd() + i >= register_consts::REGISTER_ZERO_INDEX {
            break;
        }
        let value = context.load_io_indexed(
            StorageKind::Input,
            &[
                const_val(IoVariable::UserDefined as i32),
                const_val(location),
                const_val(component),
            ],
        );
        context.copy_to(register(x.rd() + i, RegisterType::Gpr), value);
    }
}

pub fn a_out(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let out_type = x.bits(78, 80);
    if out_type != 0 {
        emit_out(context, (out_type & 1) != 0, (out_type & 2) != 0);
    }
    if x.rd() < register_consts::REGISTER_ZERO_INDEX {
        context.copy_to(register(x.rd(), RegisterType::Gpr), a_gpr(x.ra()));
    }
}

pub fn a_isberd(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let stage_owned: Option<Vec<i32>> = context
        .gpu_accessor()
        .query_ampere_stage_memory()
        .map(<[i32]>::to_vec);

    if let Some(stage) = stage_owned {
        if stage.len() >= 4 {
            let mode = x.bits(72, 80);
            let imm = x.bits(40, 56);
            let area = mode & !0x0c;
            let width = mode & 0x0c;
            let size = match width {
                0 => LsSize2::U8,
                4 => LsSize2::U16,
                _ => LsSize2::B32,
            };
            let base_offset = if area == 0x30 {
                stage[1]
            } else if area == 0x80 {
                stage[3]
            } else {
                stage[2]
            };
            let addr = if mode == 0x78 {
                const_val(stage[0])
            } else {
                let off = base_offset.wrapping_add(imm);
                context.i_add(a_gpr(x.ra()), const_val(off))
            };
            emit_load(context, StorageKind::SharedMemory, size, addr, x.rd(), 0);
            return;
        }
    }

    if x.rd() < register_consts::REGISTER_ZERO_INDEX {
        context.copy_to(register(x.rd(), RegisterType::Gpr), a_gpr(x.ra()));
    }
}

pub fn a_stage_out(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let stage_owned: Option<Vec<i32>> = context
        .gpu_accessor()
        .query_ampere_stage_memory()
        .map(<[i32]>::to_vec);
    let Some(stage) = stage_owned else {
        return;
    };
    if stage.len() < 4 {
        return;
    }

    let mode = x.bits(72, 80);
    let imm = x.bits(40, 56);
    let area = mode & !0x0c;
    let width = mode & 0x0c;

    if mode == 0x88 {
        if x.rb() == register_consts::REGISTER_ZERO_INDEX
            && x.ra() == register_consts::REGISTER_ZERO_INDEX
            && imm == 3
        {
            return;
        }
        let raw = context.i_add(a_gpr(x.ra()), const_val(stage[3].wrapping_add(imm)));
        let word_offset = context.shift_right_u32(raw, const_val(2));
        let v = a_gpr(x.rb());
        let b0_s = context.shift_right_u32(v, const_val(24));
        let b0 = context.bitwise_and(b0_s, const_val(0xff));
        let b1_s = context.shift_right_u32(v, const_val(8));
        let b1 = context.bitwise_and(b1_s, const_val(0xff00));
        let b2_s = context.shift_left(v, const_val(8));
        let b2 = context.bitwise_and(b2_s, const_val(0x00ff_0000));
        let b3 = context.shift_left(v, const_val(24));
        let lo = context.bitwise_or(b0, b1);
        let hi = context.bitwise_or(b2, b3);
        let swapped = context.bitwise_or(lo, hi);
        let smem_id = context.resource_manager().shared_memory_id;
        context.store_3(
            StorageKind::SharedMemory,
            const_val(smem_id),
            word_offset,
            swapped,
        );
        return;
    }

    let attr = area == 0xb0 || area == 0xf0;
    let size = if attr {
        match width {
            0 => LsSize2::U8,
            4 => LsSize2::U16,
            _ => LsSize2::B32,
        }
    } else {
        LsSize2::U8
    };
    let base = if attr { stage[2] } else { stage[3] };
    let addr = context.i_add(a_gpr(x.ra()), const_val(base.wrapping_add(imm)));
    emit_store(context, StorageKind::SharedMemory, size, addr, x.rb(), 0);
}

pub fn a_lepc(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    if x.rd() < register_consts::REGISTER_ZERO_INDEX {
        context.copy_to(
            register(x.rd(), RegisterType::Gpr),
            const_val(context.curr_op.address as i32),
        );
    }
    if x.rd() + 1 < register_consts::REGISTER_ZERO_INDEX {
        context.copy_to(register(x.rd() + 1, RegisterType::Gpr), const_val(0));
    }
}

pub fn a_al2p(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    if x.rd() < register_consts::REGISTER_ZERO_INDEX {
        let sum = context.i_add(a_gpr(x.ra()), const_val(x.bits(40, 50)));
        context.copy_to(register(x.rd(), RegisterType::Gpr), sum);
    }
}

pub fn a_ald(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    if !x.bit(77) && x.ra() != register_consts::REGISTER_ZERO_INDEX {
        a_fail(context, "ALD with offset register and address");
    }
    emit_ald(
        context,
        x.rd(),
        x.ra(),
        x.rb(),
        x.bits(40, 50),
        x.bits(74, 76),
        x.bit(76),
        x.bit(79),
        x.bit(77),
    );
}

fn a_store_patch_indexed(context: &mut EmitterContext, address: Operand, value: Operand) {
    let end = label();
    let inner = label();
    let user = label();
    let word = context.shift_right_u32(address, const_val(2));

    let lt4 = context.i_compare_less_unsigned(word, const_val(4));
    context.branch_if_false(inner, lt4);
    context.store_io_indexed(
        StorageKind::OutputPerPatch,
        &[
            const_val(IoVariable::TessellationLevelOuter as i32),
            word,
            value,
        ],
    );
    context.branch(end);
    context.mark_label(inner);

    let lt6 = context.i_compare_less_unsigned(word, const_val(6));
    context.branch_if_false(user, lt6);
    let inner_idx = context.i_subtract(word, const_val(4));
    context.store_io_indexed(
        StorageKind::OutputPerPatch,
        &[
            const_val(IoVariable::TessellationLevelInner as i32),
            inner_idx,
            value,
        ],
    );
    context.branch(end);
    context.mark_label(user);

    let ge_end = context.i_compare_greater_or_equal_unsigned(
        address,
        const_val(attribute_consts::USER_ATTRIBUTE_PER_PATCH_END as i32),
    );
    context.branch_if_true(end, ge_end);
    let relative = context.i_subtract(
        address,
        const_val(attribute_consts::USER_ATTRIBUTE_PER_PATCH_BASE as i32),
    );
    let location = context.shift_right_u32(relative, const_val(4));
    let sh2 = context.shift_right_u32(relative, const_val(2));
    let component = context.bitwise_and(sh2, const_val(3));

    let count = (attribute_consts::USER_ATTRIBUTE_PER_PATCH_END
        - attribute_consts::USER_ATTRIBUTE_PER_PATCH_BASE)
        .div_ceil(16);
    for i in 0..count as i32 {
        let next = label();
        let eq = context.i_compare_equal(location, const_val(i));
        context.branch_if_false(next, eq);
        context.store_io_indexed(
            StorageKind::OutputPerPatch,
            &[
                const_val(IoVariable::UserDefined as i32),
                const_val(i),
                component,
                value,
            ],
        );
        context.branch(end);
        context.mark_label(next);
    }

    context.mark_label(end);
}

pub fn a_ast(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    if !x.bit(77) && x.ra() != register_consts::REGISTER_ZERO_INDEX {
        if x.bit(76) {
            let address = get_src_reg(context, x.ra(), false);
            let count = x.bits(74, 76);
            for i in 0..=count {
                if x.rb() + i > register_consts::REGISTER_ZERO_INDEX {
                    break;
                }
                let eff = context.i_add(address, const_val(x.bits(40, 50) + i * 4));
                let val = get_src_reg(context, x.rb() + i, false);
                a_store_patch_indexed(context, eff, val);
            }
            return;
        }
        a_fail(context, "AST with offset register and address");
        return;
    }

    emit_ast(
        context,
        x.ra(),
        x.rb(),
        x.bits(40, 50),
        x.bits(74, 76),
        x.bit(76),
        x.bit(77),
    );
}

// ===========================================================================
// Global Memory
// ===========================================================================

/// Emits the register part of a global address, which is the address without its
/// immediate offset.
fn a_global_base(
    context: &mut EmitterContext,
    x: AmpereOp,
    ra_pair_bit: u32,
    ur_lo: u32,
    desc_bit: u32,
) -> (Operand, Operand) {
    let uniform_form = x.bit(91);
    let ra_pair = if uniform_form {
        x.bit(ra_pair_bit)
    } else {
        x.bit(72)
    };

    let mut lo = register(x.ra(), RegisterType::Gpr);
    let mut hi = if ra_pair && x.ra() != register_consts::REGISTER_ZERO_INDEX {
        register(x.ra() + 1, RegisterType::Gpr)
    } else {
        const_val(0)
    };

    if uniform_form && !x.bit(desc_bit) {
        let ur = x.bits(ur_lo, ur_lo + 6);
        if ur != register_consts::UNIFORM_ZERO_INDEX {
            let u_lo = register(ur, RegisterType::Uniform);
            let u_hi = if x.bit(72) {
                register(ur + 1, RegisterType::Uniform)
            } else {
                const_val(0)
            };
            let sum = context.i_add(u_lo, lo);
            let lt = context.i_compare_less_unsigned(sum, u_lo);
            let carry = context.conditional_select(lt, const_val(1), const_val(0));
            let hi_sum = context.i_add(u_hi, hi);
            hi = context.i_add(hi_sum, carry);
            lo = sum;
        }
    }

    (lo, hi)
}

/// Emits the 64-bit sum of the address `(lo, hi)` and a constant.
fn a_offset_address(
    context: &mut EmitterContext,
    (lo, hi): (Operand, Operand),
    offset: i32,
) -> (Operand, Operand) {
    if offset == 0 {
        return (lo, hi);
    }
    let sum = context.i_add(lo, const_val(offset));
    let carry = if offset > 0 {
        let lt = context.i_compare_less_unsigned(sum, lo);
        context.conditional_select(lt, const_val(1), const_val(0))
    } else {
        let gt = context.i_compare_greater_unsigned(sum, lo);
        context.conditional_select(gt, const_val(-1), const_val(0))
    };
    (sum, context.i_add(hi, carry))
}

fn a_global_address(
    context: &mut EmitterContext,
    x: AmpereOp,
    ra_pair_bit: u32,
    ur_lo: u32,
    desc_bit: u32,
) -> (Operand, Operand) {
    let base = a_global_base(context, x, ra_pair_bit, ur_lo, desc_bit);
    a_offset_address(context, base, x.signed_field(40, 64) as i32)
}

/// Emits the address of each word accessed by `LDG` or `STG`.
///
/// The addresses are computed from copies of the registers, so they stay valid
/// while the destination registers of a load are written.
fn a_global_word_addresses(
    context: &mut EmitterContext,
    x: AmpereOp,
    ur_lo: u32,
    size: LsSize,
) -> Vec<(Operand, Operand)> {
    let (base_lo, base_hi) = a_global_base(context, x, 90, ur_lo, 76);
    let base_lo = context.copy(base_lo);
    let base_hi = context.copy(base_hi);
    let offset = x.signed_field(40, 64) as i32;
    let (lo, hi) = a_offset_address(context, (base_lo, base_hi), offset);

    let mut addresses = vec![(lo, hi)];
    for index in 1..get_vector_count(size) {
        // Every word is a single constant away from the base, which keeps the base
        // recognizable to the passes that trace it.
        let word_offset = offset.wrapping_add(index * 4);
        // If word 0 had a negative offset and this word crosses back to `>= 0`,
        // word 0's `hi` may have borrowed across a 4 GiB boundary; recompute
        // from `(base_lo, base_hi)` instead of reusing the borrowed `hi`.
        if offset < 0 && word_offset >= 0 {
            addresses.push(a_offset_address(context, (base_lo, base_hi), word_offset));
            continue;
        }
        let word_lo = if word_offset == 0 {
            base_lo
        } else {
            context.i_add(base_lo, const_val(word_offset))
        };
        // Only an unaligned access can cross into the next 4 GiB.
        let word_hi = if size == LsSize::UB128 {
            let lt = context.i_compare_less_unsigned(word_lo, lo);
            let carry = context.conditional_select(lt, const_val(1), const_val(0));
            context.i_add(hi, carry)
        } else {
            hi
        };
        addresses.push((word_lo, word_hi));
    }
    addresses
}

/// Emits the global memory access of word `index` of an `LDG` or `STG`.
///
/// Words of naturally aligned 64-bit and 128-bit accesses are marked as such, which
/// lets the global-to-storage pass combine them again.
fn a_global_word_access(
    context: &mut EmitterContext,
    inst: Instruction,
    size: LsSize,
    index: i32,
    dest: Option<Operand>,
    sources: Vec<Operand>,
) {
    let (storage_kind, index) = match size {
        LsSize::B64 => (StorageKind::GlobalMemory64, index),
        LsSize::B128 => (StorageKind::GlobalMemory128, index),
        _ => (get_storage_kind(size), 0),
    };
    let mut op = Operation::with_storage(inst, storage_kind, dest, sources);
    op.index = index;
    context.add_operation(op);
}

pub fn a_ldg(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let size = decode_ls_size(x.bits(73, 76));
    let count = get_vector_count(size);

    let mut pred: Option<Operand> = None;
    if x.opcode() == 0x981 {
        let p = 7 - x.bits(64, 67);
        if p != register_consts::PREDICATE_TRUE_INDEX || x.bit(67) {
            let pr = register(p, RegisterType::Predicate);
            pred = Some(if x.bit(67) {
                context.bitwise_not(pr)
            } else {
                pr
            });
        }
    }

    let addrs = a_global_word_addresses(context, x, 32, size);

    let lbl_skip = pred.map(|p| {
        for index in 0..count {
            if x.rd() + index >= register_consts::REGISTER_ZERO_INDEX {
                break;
            }
            context.copy_to(register(x.rd() + index, RegisterType::Gpr), const_val(0));
        }
        let skip = label();
        context.branch_if_false(skip, p);
        skip
    });

    for (index, &(lo, hi)) in addrs.iter().enumerate() {
        let idx = index as i32;
        if x.rd() + idx >= register_consts::REGISTER_ZERO_INDEX {
            break;
        }
        let value = local();
        let sources = vec![lo, hi];
        a_global_word_access(context, Instruction::LOAD, size, idx, Some(value), sources);
        context.copy_to(register(x.rd() + idx, RegisterType::Gpr), value);
    }

    if let Some(skip) = lbl_skip {
        context.mark_label(skip);
    }
}

pub fn a_stg(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let size = decode_ls_size(x.bits(73, 76));

    let addrs = a_global_word_addresses(context, x, 64, size);
    for (index, (lo, hi)) in (0..).zip(addrs) {
        let value = if x.rb() + index >= register_consts::REGISTER_ZERO_INDEX {
            const_val(0)
        } else {
            register(x.rb() + index, RegisterType::Gpr)
        };
        let sources = vec![lo, hi, value];
        a_global_word_access(context, Instruction::STORE, size, index, None, sources);
    }
}

/// Ampere `LDGSTS` (`0xfae` / `0xdae`): asynchronous global-to-shared copy.
///
/// Lowered synchronously as a global load followed by a shared-memory store
/// (with zero-fill when the trailing source-size predicate evaluates false).
pub fn a_ldgsts(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let size = decode_ls_size(x.bits(73, 76));
    let count = get_vector_count(size);
    let storage_kind = get_storage_kind(size);
    let is_smem_ur = x.opcode() == 0xdae;

    // Shared memory destination byte address: R_smem (bits 16..24) [+ UR (0xdae)] + imm_s (bits 44..64).
    let mut smem_addr = a_gpr(x.rd());
    if is_smem_ur {
        let ur = x.bits(64, 70);
        if ur != register_consts::UNIFORM_ZERO_INDEX {
            smem_addr = context.i_add(smem_addr, register(ur, RegisterType::Uniform));
        }
    }
    let smem_imm = x.signed_field(44, 64) as i32;
    if smem_imm != 0 {
        smem_addr = context.i_add(smem_addr, const_val(smem_imm));
    }
    let smem_base = context.copy(smem_addr);

    // Global memory source byte address: R_gmem (bits 24..32, 64-bit if bit 70)
    // [+ UR (0xfae when bit 76 == 0)] + imm_g (signed bits 32..44).
    let ra_pair = x.bit(70);
    let mut g_lo = a_gpr(x.ra());
    let mut g_hi = if ra_pair && x.ra() != register_consts::REGISTER_ZERO_INDEX {
        register(x.ra() + 1, RegisterType::Gpr)
    } else {
        const_val(0)
    };
    if !is_smem_ur && !x.bit(76) {
        let ur = x.bits(64, 70);
        if ur != register_consts::UNIFORM_ZERO_INDEX {
            let u_lo = register(ur, RegisterType::Uniform);
            let sum = context.i_add(g_lo, u_lo);
            let lt = context.i_compare_less_unsigned(sum, u_lo);
            let carry = context.conditional_select(lt, const_val(1), const_val(0));
            g_hi = context.i_add(g_hi, carry);
            g_lo = sum;
        }
    }

    let g_imm = x.signed_field(32, 44) as i32;
    let mut g_addrs = Vec::with_capacity(count as usize);
    for index in 0..count {
        let offset = g_imm.wrapping_add(index * 4);
        let (lo_i, hi_i) = if offset != 0 {
            let sum = context.i_add(g_lo, const_val(offset));
            let carry = if offset > 0 {
                let lt = context.i_compare_less_unsigned(sum, g_lo);
                context.conditional_select(lt, const_val(1), const_val(0))
            } else {
                let gt = context.i_compare_greater_unsigned(sum, g_lo);
                context.conditional_select(gt, const_val(-1), const_val(0))
            };
            (sum, context.i_add(g_hi, carry))
        } else {
            (g_lo, g_hi)
        };
        g_addrs.push((context.copy(lo_i), context.copy(hi_i)));
    }

    // Trailing source-size zero-fill predicate (bits 87..90, invert bit 90).
    let p_idx = x.bits(87, 90);
    let p_inv = x.bit(90);
    let pred = if p_idx != register_consts::PREDICATE_TRUE_INDEX || p_inv {
        let pr = register(p_idx, RegisterType::Predicate);
        Some(if p_inv { context.bitwise_not(pr) } else { pr })
    } else {
        None
    };

    let smem_id = const_val(context.resource_manager().shared_memory_id);

    if let Some(p) = pred {
        let lbl_zero = label();
        let lbl_end = label();
        context.branch_if_false(lbl_zero, p);
        for (index, &(lo_i, hi_i)) in g_addrs.iter().enumerate() {
            let val = context.load_2(storage_kind, lo_i, hi_i);
            let byte_off = if index == 0 {
                smem_base
            } else {
                context.i_add(smem_base, const_val((index as i32) * 4))
            };
            let word_off = context.shift_right_u32(byte_off, const_val(2));
            context.store_3(StorageKind::SharedMemory, smem_id, word_off, val);
        }
        context.branch(lbl_end);
        context.mark_label(lbl_zero);
        for index in 0..count {
            let byte_off = if index == 0 {
                smem_base
            } else {
                context.i_add(smem_base, const_val(index * 4))
            };
            let word_off = context.shift_right_u32(byte_off, const_val(2));
            context.store_3(StorageKind::SharedMemory, smem_id, word_off, const_val(0));
        }
        context.mark_label(lbl_end);
    } else {
        for (index, &(lo_i, hi_i)) in g_addrs.iter().enumerate() {
            let val = context.load_2(storage_kind, lo_i, hi_i);
            let byte_off = if index == 0 {
                smem_base
            } else {
                context.i_add(smem_base, const_val((index as i32) * 4))
            };
            let word_off = context.shift_right_u32(byte_off, const_val(2));
            context.store_3(StorageKind::SharedMemory, smem_id, word_off, val);
        }
    }
}

fn a_global_inc_dec(
    context: &mut EmitterContext,
    op: AtomOp,
    lo: Operand,
    hi: Operand,
    value: Operand,
) -> Operand {
    let cur_reg = fresh_cas_shadow_reg(context);
    let init = context.load_2(StorageKind::GlobalMemory, lo, hi);
    context.copy_to(cur_reg, init);
    let lp = label();
    context.mark_label(lp);
    let cur = context.copy(cur_reg);
    let next = if op == AtomOp::Inc {
        let ge = context.i_compare_greater_or_equal_unsigned(cur, value);
        let p1 = context.i_add(cur, const_val(1));
        context.conditional_select(ge, const_val(0), p1)
    } else {
        let eq0 = context.i_compare_equal(cur, const_val(0));
        let gt = context.i_compare_greater_unsigned(cur, value);
        let wrap = context.bitwise_or(eq0, gt);
        let m1 = context.i_add(cur, const_val(-1));
        context.conditional_select(wrap, value, m1)
    };
    let prev = context.atomic_compare_and_swap(StorageKind::GlobalMemory, lo, hi, cur, next);
    context.copy_to(cur_reg, prev);
    let eq = context.i_compare_equal(prev, cur);
    context.branch_if_false(lp, eq);
    cur
}

pub fn a_red(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let (lo, hi) = a_global_address(context, x, 90, 64, 71);
    let op = decode_atom_op(x.bits(87, 90));
    let val = register(x.rb(), RegisterType::Gpr);
    if matches!(op, AtomOp::Inc | AtomOp::Dec) && matches!(x.bits(73, 75), 0 | 1) {
        let _ = a_global_inc_dec(context, op, lo, hi, val);
        return;
    }
    let _ = emit_atomic_op(
        context,
        StorageKind::GlobalMemory,
        op,
        AtomSize::from(x.bits(73, 76) as u8),
        lo,
        hi,
        val,
    );
}

pub fn a_atomg(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let (lo, hi) = a_global_address(context, x, 70, 64, 71);
    let op = decode_atom_op(x.bits(87, 91));
    let value = a_gpr(x.rb());
    let res = if matches!(op, AtomOp::Inc | AtomOp::Dec) && matches!(x.bits(73, 75), 0 | 1) {
        a_global_inc_dec(context, op, lo, hi, value)
    } else {
        emit_atomic_op(
            context,
            StorageKind::GlobalMemory,
            op,
            AtomSize::from(x.bits(73, 76) as u8),
            lo,
            hi,
            value,
        )
    };
    a_set(context, x, res, false);
}

pub fn a_atomg_cas(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    if x.bits(73, 76) != 0 {
        a_fail(context, &format!("ATOMG.CAS size {}", x.bits(73, 76)));
        return;
    }
    let (lo, hi) = a_global_address(context, x, 70, 64, 71);
    let expected = context.copy(a_gpr(x.rb()));
    let value = a_gpr(x.bits(64, 72));
    let res = context.atomic_compare_and_swap(StorageKind::GlobalMemory, lo, hi, expected, value);
    a_set(context, x, res, false);
}

pub fn a_membar(context: &mut EmitterContext) {
    context.memory_barrier();
}

pub fn a_errbar(_context: &mut EmitterContext) {}

// ===========================================================================
// Local & Shared Memory
// ===========================================================================

fn a_stride(context: &mut EmitterContext, x: AmpereOp, ra: Operand) -> Operand {
    let stride = x.bits(78, 80);
    if stride == 0 {
        ra
    } else {
        context.shift_left(ra, const_val(stride + 1))
    }
}

pub(crate) fn a_local_address(
    context: &mut EmitterContext,
    x: AmpereOp,
    ur_lo: u32,
    use_stride: bool,
) -> Operand {
    let mut addr = if x.ra() == register_consts::REGISTER_ZERO_INDEX {
        const_val(0)
    } else {
        let ra = register(x.ra(), RegisterType::Gpr);
        if use_stride {
            a_stride(context, x, ra)
        } else {
            ra
        }
    };
    if x.bit(91) {
        let ur = x.bits(ur_lo, ur_lo + 6);
        if ur != register_consts::UNIFORM_ZERO_INDEX {
            addr = context.i_add(addr, register(ur, RegisterType::Uniform));
        }
    }
    addr
}

pub fn a_ld_local_shared(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let kind = if x.opcode() == ampere_opcodes::LDL {
        StorageKind::LocalMemory
    } else {
        StorageKind::SharedMemory
    };
    let addr = a_local_address(context, x, 32, true);
    emit_load(
        context,
        kind,
        decode_ls_size2(x.bits(73, 76)),
        addr,
        x.rd(),
        x.signed_field(40, 64) as i32,
    );
}

pub fn a_st_local_shared(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let kind = if matches!(x.opcode(), 0x387 | 0x987) {
        StorageKind::LocalMemory
    } else {
        StorageKind::SharedMemory
    };
    let addr = a_local_address(context, x, 64, true);
    emit_store(
        context,
        kind,
        decode_ls_size2(x.bits(73, 76)),
        addr,
        x.rb(),
        x.signed_field(40, 64) as i32,
    );
}

pub fn a_atoms(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let one = x.opcode() == 0xf8c;
    let base = a_local_address(context, x, 64, true);
    let byte_off = context.i_add(base, const_val(x.signed_field(40, 64) as i32));
    let offset = context.shift_right_u32(byte_off, const_val(2));
    let id = const_val(context.resource_manager().shared_memory_id);

    if one {
        let _ = emit_atomic_op(
            context,
            StorageKind::SharedMemory,
            AtomOp::Add,
            AtomSize::from(x.bits(73, 76) as u8),
            id,
            offset,
            const_val(1),
        );
        return;
    }

    let value = a_gpr(x.rb());
    let op = decode_atom_op(x.bits(87, 91));
    if matches!(op, AtomOp::Inc | AtomOp::Dec) && matches!(x.bits(73, 75), 0 | 1) {
        let cur_reg = fresh_cas_shadow_reg(context);
        let init = context.load_2(StorageKind::SharedMemory, id, offset);
        context.copy_to(cur_reg, init);
        let lp = label();
        context.mark_label(lp);
        let cur = context.copy(cur_reg);
        let next = if op == AtomOp::Inc {
            let ge = context.i_compare_greater_or_equal_unsigned(cur, value);
            let p1 = context.i_add(cur, const_val(1));
            context.conditional_select(ge, const_val(0), p1)
        } else {
            let eq0 = context.i_compare_equal(cur, const_val(0));
            let gt = context.i_compare_greater_unsigned(cur, value);
            let wrap = context.bitwise_or(eq0, gt);
            let m1 = context.i_add(cur, const_val(-1));
            context.conditional_select(wrap, value, m1)
        };
        let prev =
            context.atomic_compare_and_swap(StorageKind::SharedMemory, id, offset, cur, next);
        context.copy_to(cur_reg, prev);
        let eq = context.i_compare_equal(prev, cur);
        context.branch_if_false(lp, eq);
        a_set(context, x, cur, false);
        return;
    }

    let res = emit_atomic_op(
        context,
        StorageKind::SharedMemory,
        op,
        AtomSize::from(x.bits(73, 76) as u8),
        id,
        offset,
        value,
    );
    a_set(context, x, res, false);
}

pub fn a_atoms_cas(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let ra = if x.ra() >= register_consts::REGISTER_ZERO_INDEX {
        const_val(0)
    } else {
        a_stride(context, x, register(x.ra(), RegisterType::Gpr))
    };
    let byte_off = context.i_add(ra, const_val(x.signed_field(40, 64) as i32));
    let offset = context.shift_right_u32(byte_off, const_val(2));
    let expected = context.copy(a_gpr(x.rb()));
    let value = a_gpr(x.rc());
    let id = const_val(context.resource_manager().shared_memory_id);
    let old =
        context.atomic_compare_and_swap(StorageKind::SharedMemory, id, offset, expected, value);

    let out = if x.bit(87) {
        let eq = context.i_compare_equal(old, expected);
        context.conditional_select(eq, const_val(1), const_val(0))
    } else {
        old
    };
    a_set(context, x, out, false);
}

pub fn a_bar(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    if !matches!(x.bits(77, 80), 0 | 4) {
        a_fail(context, &format!("BAR mode {}", x.bits(77, 80)));
    }
    context.barrier();
}

// ===========================================================================
// Surfaces
// ===========================================================================

fn a_tex_handle(context: &EmitterContext, x: AmpereOp) -> (i32, i32) {
    let (bank, offset) = a_map_c0(context, x.bits(54, 59), x.bits(40, 54) * 4);
    let cbuf_slot = if bank == 2 { DEFAULT_CBUF_SLOT } else { bank };
    (offset >> 2, cbuf_slot)
}

fn a_surface_handle(context: &EmitterContext, x: AmpereOp) -> (i32, i32, bool) {
    if matches!(
        x.opcode(),
        0x394 | 0x396 | 0x3a0 | 0x998 | 0x99a | 0x99c | 0x99e
    ) {
        return (0, DEFAULT_CBUF_SLOT, true);
    }
    let (handle, cbuf_slot) = a_tex_handle(context, x);
    (handle, cbuf_slot, false)
}

pub fn a_surface(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let dim = SuDim::from(x.bits(61, 64) as u8);
    let uniform_handle = matches!(x.opcode(), 0xf97 | 0xf9b);
    let (handle, cbuf_slot, bindless) = if uniform_handle {
        (0, DEFAULT_CBUF_SLOT, true)
    } else {
        a_surface_handle(context, x)
    };
    let handle_reg = if uniform_handle {
        x.bits(40, 46)
    } else {
        x.rc()
    };
    let handle_type = if uniform_handle {
        RegisterType::Uniform
    } else {
        RegisterType::Gpr
    };
    let formatted = uniform_handle || matches!(x.opcode(), 0xb97 | 0xb9b | 0x998 | 0x99c);
    let size = if formatted {
        SuSize::B32
    } else {
        decode_su_size(x.bits(73, 76))
    };
    let mask = if formatted {
        SuRgba::from(x.bits(72, 76) as u8)
    } else {
        SuRgba::R
    };

    if matches!(x.opcode(), 0xb97 | 0xb99 | 0x998 | 0x99a | 0xf97) {
        emit_suld_ext(
            context,
            CacheOpLd::Ca,
            dim,
            size,
            handle,
            mask,
            x.ra(),
            x.rd(),
            handle_reg,
            formatted,
            !formatted,
            bindless,
            cbuf_slot,
            handle_type,
        );
    } else {
        emit_sust_ext(
            context,
            CacheOpSt::Wb,
            dim,
            size,
            handle,
            mask,
            x.ra(),
            x.rb(),
            handle_reg,
            formatted,
            !formatted,
            bindless,
            cbuf_slot,
            handle_type,
        );
    }
}

pub fn a_sured(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let size = decode_suatom_size(x.bits(73, 76));
    let (handle, cbuf_slot, bindless) = a_surface_handle(context, x);
    let dim = SuDim::from(x.bits(61, 64) as u8);

    if size == SuatomSize::U64 {
        emit_suatom_ext(
            context,
            dim,
            SuatomOp::from(x.bits(87, 90) as u8),
            SuatomSize::U64,
            handle,
            x.ra(),
            x.rb(),
            x.rc(),
            register_consts::REGISTER_ZERO_INDEX,
            false,
            bindless,
            false,
            cbuf_slot,
        );
        return;
    }

    emit_sured_ext(
        context,
        dim,
        decode_red_op(x.bits(87, 90)),
        size,
        handle,
        x.ra(),
        x.rb(),
        x.rc(),
        false,
        bindless,
        cbuf_slot,
    );
}

pub fn a_suatom(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let (handle, cbuf_slot, bindless) = a_surface_handle(context, x);
    emit_suatom_ext(
        context,
        SuDim::from(x.bits(61, 64) as u8),
        SuatomOp::from(x.bits(87, 91) as u8),
        decode_suatom_size(x.bits(73, 76)),
        handle,
        x.ra(),
        x.rb(),
        x.rc(),
        x.rd(),
        false,
        bindless,
        false,
        cbuf_slot,
    );
}

pub fn a_suatom_cas(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let (handle, cbuf_slot, bindless) = a_surface_handle(context, x);
    emit_suatom_ext(
        context,
        SuDim::from(x.bits(61, 64) as u8),
        SuatomOp::Add,
        decode_suatom_size(x.bits(73, 76)),
        handle,
        x.ra(),
        x.rb(),
        x.rc(),
        x.rd(),
        false,
        bindless,
        true,
        cbuf_slot,
    );
}

// ===========================================================================
// Textures
// ===========================================================================

fn a_tex_dim(context: &EmitterContext, dim: i32) -> TexDim {
    match dim {
        0 => TexDim::Dim1d,
        4 => TexDim::Array1d,
        1 => TexDim::Dim2d,
        5 => TexDim::Array2d,
        2 => TexDim::Dim3d,
        3 => TexDim::Cube,
        7 => TexDim::ArrayCube,
        _ => {
            a_fail(context, &format!("texture dimension {dim}"));
            TexDim::Dim2d
        }
    }
}

fn a_tex_blocks(
    context: &mut EmitterContext,
    x: AmpereOp,
    n0: usize,
    n1: usize,
) -> (Vec<Operand>, Vec<Operand>) {
    let mut seq: Vec<Operand> = Vec::with_capacity(n0 + n1);
    let mut take = |ctx: &mut EmitterContext, reg: i32, n: usize| {
        for k in 0..n as i32 {
            let v = if reg + k >= register_consts::REGISTER_ZERO_INDEX {
                const_val(0)
            } else {
                ctx.copy(register(reg + k, RegisterType::Gpr))
            };
            seq.push(v);
        }
    };

    if x.bit(60) {
        let total = n0 + n1;
        let k0 = if total >= 3 { 2 } else { 1 };
        let first = k0.min(total);
        take(context, x.ra(), first);
        take(context, x.rb(), total - first);
    } else {
        take(context, x.ra(), n0);
        take(context, x.rb(), n1);
    }

    let b = seq.split_off(n0);
    (seq, b)
}

fn a_tex_results(context: &mut EmitterContext, x: AmpereOp, results: &[Operand], f16: bool) {
    let d0 = x.rd();
    let d1 = x.rc();
    let split = d1 != register_consts::REGISTER_ZERO_INDEX;

    if d0 == register_consts::REGISTER_ZERO_INDEX {
        return;
    }

    let write = |ctx: &mut EmitterContext, reg: i32, val: Operand| {
        if reg < register_consts::REGISTER_ZERO_INDEX {
            ctx.copy_to(register(reg, RegisterType::Gpr), val);
        }
    };

    if f16 {
        let mut pair = 0usize;
        while pair * 2 < results.len() {
            let lo = results[pair * 2];
            let hi = if pair * 2 + 1 < results.len() {
                results[pair * 2 + 1]
            } else {
                const_f(0.0)
            };
            let packed = context.pack_half_2x16(lo, hi);
            let dst = if pair == 0 {
                d0
            } else if split {
                d1
            } else {
                d0 + 1
            };
            write(context, dst, packed);
            pair += 1;
        }
        return;
    }

    for (i, &r) in results.iter().enumerate() {
        let idx = i as i32;
        let dst = if !split || idx < 2 {
            d0 + idx
        } else {
            d1 + idx - 2
        };
        write(context, dst, r);
    }
}

pub fn a_tex(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let mut opcode = x.opcode();

    let mut bound_handle: Option<Operand> = None;
    let handle_in_b = matches!(opcode, 0x361 | 0x364 | 0x367 | 0x36a);
    let handle_in_a = opcode == 0x36d;
    let uniform_bindless = matches!(opcode, 0xf60 | 0xf63 | 0xf66 | 0xf6c | 0xf69);
    let bindless = handle_in_b || handle_in_a || uniform_bindless;

    if uniform_bindless {
        let ur = x.bits(40, 46);
        bound_handle = Some(if ur == register_consts::UNIFORM_ZERO_INDEX {
            const_val(0)
        } else {
            context.copy(register(ur, RegisterType::Uniform))
        });
    }

    if bindless {
        opcode = match opcode {
            0xf63 | 0xf66 | 0xf6c | 0xf69 => opcode - 0x400,
            0x364 | 0x367 | 0x36a | 0x36d => opcode + 0x7ff,
            _ => 0xb60,
        };
    }

    let dim = a_tex_dim(context, x.bits(61, 64));
    let mut sampler_type = convert_sampler_type_dim(dim);
    let is_array = sampler_type.is_array();
    let coords = sampler_type.dimensions() as usize;
    let mask = x.bits(72, 76);
    let f16 = x.bit(79) && opcode != 0xb6c;

    let mut flags = TextureFlags::NONE;
    let mut lod = 0i32;
    let mut offset = false;
    let mut depth = false;
    let mut ms = false;
    let mut ptp = false;
    let mut n1 = 0usize;

    match opcode {
        0xb60 => {
            lod = x.bits(87, 90);
            offset = x.bit(76);
            depth = x.bit(78);
            n1 = usize::from(lod >= 2) + usize::from(offset) + usize::from(depth);
            if lod >= 4 {
                // These also clamp the level, which the IR has no equivalent for.
                a_fail(context, &format!("texture LOD mode {lod}, operand ignored"));
            }
        }
        0xb66 => {
            lod = x.bits(87, 90);
            offset = x.bit(76);
            ms = x.bit(78);
            flags |= TextureFlags::INT_COORDS;
            n1 = usize::from(lod == 3) + usize::from(offset) + usize::from(ms);
        }
        0xb63 => {
            let off_mode = x.bits(76, 78);
            depth = x.bit(78);
            offset = off_mode != 0;
            ptp = off_mode == 2;
            flags |= TextureFlags::GATHER;
            n1 = (if off_mode == 2 {
                2
            } else {
                off_mode.min(2) as usize
            }) + usize::from(depth);
        }
        0xb6c => {
            offset = x.bit(76);
            flags |= TextureFlags::DERIVATIVES;
        }
        _ => {}
    }

    let (handle, cbuf_slot) = if bindless {
        (0, DEFAULT_CBUF_SLOT)
    } else {
        a_tex_handle(context, x)
    };
    if bindless {
        flags |= TextureFlags::BINDLESS;
    }

    let mut sources: Vec<Operand> = Vec::new();
    let mut is_1d_to_2d = false;

    if opcode == 0xb6c {
        let n0 = coords + usize::from(is_array || offset);
        let (mut a, b) = a_tex_blocks(context, x, n0 + usize::from(handle_in_a), 2 * coords);
        if handle_in_a {
            bound_handle = Some(a.remove(0));
        }
        if bindless {
            sources.push(bound_handle.unwrap_or_else(|| const_val(0)));
        }
        sources.extend_from_slice(&a[..coords]);

        if SAMPLE_1D_AS_2D && sampler_type.base_type() == SamplerType::TEXTURE_1D.bits() {
            sources.push(const_f(0.0));
            sampler_type = SamplerType::from_bits(
                (sampler_type.bits() & !SamplerType::MASK) | SamplerType::TEXTURE_2D.bits(),
            );
            is_1d_to_2d = true;
        }
        if is_array {
            let arr_idx = context.bitwise_and(a[coords], const_val(0xffff));
            sources.push(arr_idx);
        }
        for &derivative in &b {
            sources.push(derivative);
            if is_1d_to_2d {
                sources.push(const_f(0.0));
            }
        }
        if offset {
            for i in 0..coords as i32 {
                sources.push(context.bitfield_extract_s32(
                    a[coords],
                    const_val(16 + i * 4),
                    const_val(4),
                ));
            }
            if is_1d_to_2d {
                sources.push(const_val(0));
            }
            flags |= TextureFlags::OFFSET;
        }
    } else {
        let n0 = coords + usize::from(is_array);
        let (a, b) = a_tex_blocks(context, x, n0, n1 + usize::from(handle_in_b));
        let mut ia = 0usize;
        let mut ib = 0usize;

        if handle_in_b {
            bound_handle = Some(b[ib]);
            ib += 1;
        }
        if bindless {
            sources.push(bound_handle.unwrap_or_else(|| const_val(0)));
        }

        let mut array_index = None;
        if is_array {
            array_index = Some(a[ia]);
            ia += 1;
        }
        for _ in 0..coords {
            sources.push(a[ia]);
            ia += 1;
        }

        if SAMPLE_1D_AS_2D && sampler_type.base_type() == SamplerType::TEXTURE_1D.bits() {
            let plain_fetch = opcode == 0xb66 && !is_array && lod == 1 && !offset && !ms;
            let is_tbuf = plain_fetch
                && !bindless
                && context.gpu_accessor().query_sampler_type(handle, cbuf_slot)
                    == SamplerType::TEXTURE_BUFFER;
            if !is_tbuf {
                sources.push(if opcode == 0xb66 {
                    const_val(0)
                } else {
                    const_f(0.0)
                });
                sampler_type = SamplerType::from_bits(
                    (sampler_type.bits() & !SamplerType::MASK) | SamplerType::TEXTURE_2D.bits(),
                );
                is_1d_to_2d = true;
            }
        }

        if let Some(arr) = array_index {
            sources.push(arr);
        }

        let mut lod_val = None;
        if (opcode == 0xb60 && lod >= 2) || (opcode == 0xb66 && lod == 3) {
            lod_val = Some(b[ib]);
            ib += 1;
        }

        let off0 = if offset {
            let v = b[ib];
            ib += 1;
            Some(v)
        } else {
            None
        };
        let off1 = if ptp {
            let v = b[ib];
            ib += 1;
            Some(v)
        } else {
            None
        };

        if depth {
            sources.push(b[ib]);
            ib += 1;
            sampler_type = sampler_type | SamplerType::SHADOW;
        }

        if (opcode == 0xb60 || opcode == 0xb66) && !ms && (lod == 1 || lod == 3) {
            sources.push(lod_val.unwrap_or_else(|| {
                if opcode == 0xb66 {
                    const_val(0)
                } else {
                    const_f(0.0)
                }
            }));
            flags |= TextureFlags::LOD_LEVEL;
        }

        // The sample index takes the place of the level, before the offset.
        if ms {
            sources.push(b[ib]);
            sampler_type = sampler_type | SamplerType::MULTISAMPLE;
        }

        if offset && opcode != 0xb63 {
            let o0 = off0.unwrap_or_else(|| const_val(0));
            for i in 0..coords as i32 {
                sources.push(context.bitfield_extract_s32(o0, const_val(i * 4), const_val(4)));
            }
            if is_1d_to_2d {
                sources.push(const_val(0));
            }
            flags |= TextureFlags::OFFSET;
        } else if offset {
            let o0 = off0.unwrap_or_else(|| const_val(0));
            let o1 = off1.unwrap_or_else(|| const_val(0));
            let texels = if ptp { 4 } else { 1 };
            for i in 0..(coords * texels) as i32 {
                let packed = if ((i >> 2) & 1) == 0 { o0 } else { o1 };
                sources.push(context.bitfield_extract_s32(
                    packed,
                    const_val((i & 3) * 8),
                    const_val(6),
                ));
            }
            flags |= if ptp {
                TextureFlags::OFFSETS
            } else {
                TextureFlags::OFFSET
            };
        }

        if opcode == 0xb60 && lod == 2 {
            if let Some(lv) = lod_val {
                sources.push(lv);
                flags |= TextureFlags::LOD_BIAS;
            }
        }

        if opcode == 0xb63 && !depth {
            sources.push(const_val(x.bits(87, 89)));
        }

        if opcode == 0xb66
            && sampler_type == SamplerType::TEXTURE_1D
            && lod == 1
            && !offset
            && !bindless
            && context.gpu_accessor().query_sampler_type(handle, cbuf_slot)
                == SamplerType::TEXTURE_BUFFER
        {
            sampler_type = SamplerType::TEXTURE_BUFFER;
            sources.pop();
            flags.remove(TextureFlags::LOD_LEVEL);
        }
    }

    let count = (mask as u32).count_ones() as usize;
    let results: Vec<Operand> = (0..count).map(|_| local()).collect();

    if opcode == 0xb69 {
        a_tmml(
            context,
            sampler_type,
            flags,
            handle,
            cbuf_slot,
            mask,
            &results,
            &sources,
            bindless,
        );
    } else {
        let set_and_binding = if bindless {
            SetBindingPair::default()
        } else {
            context.resource_manager_mut().get_texture_or_image_binding(
                Instruction::TEXTURE_SAMPLE,
                sampler_type,
                TextureFormat::Unknown,
                flags,
                cbuf_slot,
                handle,
                1,
                false,
            )
        };
        context.texture_sample(
            sampler_type,
            flags,
            set_and_binding,
            mask,
            &results,
            &sources,
        );
    }

    a_tex_results(context, x, &results, f16);
}

fn a_tmml(
    context: &mut EmitterContext,
    sampler_type: SamplerType,
    flags: TextureFlags,
    handle: i32,
    cbuf_slot: i32,
    mask: i32,
    results: &[Operand],
    sources: &[Operand],
    bindless: bool,
) {
    let set_and_binding = if bindless {
        SetBindingPair::default()
    } else {
        context.resource_manager_mut().get_texture_or_image_binding(
            Instruction::LOD,
            sampler_type,
            TextureFormat::Unknown,
            flags,
            cbuf_slot,
            handle,
            1,
            false,
        )
    };

    let mut r = 0usize;
    for comp in 0..4i32 {
        if (mask & (1 << comp)) == 0 {
            continue;
        }
        if comp >= 2 {
            context.copy_to(results[r], const_val(0));
            r += 1;
            continue;
        }
        let lod = context.lod_op(sampler_type, flags, set_and_binding, comp ^ 1, sources);
        let scaled = context.fp_multiply(lod, const_f(256.0), Instruction::FP32);
        let fixed = context.fp32_convert_to_s32(scaled);
        context.copy_to(results[r], fixed);
        r += 1;
    }
}

pub fn a_txq(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let query = x.bits(62, 64);
    let mask = x.bits(72, 76);
    let in_uniform = x.opcode() == 0xf6f;
    let bindless = x.opcode() == 0x370 || in_uniform;

    let (handle, cbuf_slot) = if bindless {
        (0, DEFAULT_CBUF_SLOT)
    } else {
        a_tex_handle(context, x)
    };
    let sampler_type = if bindless {
        SamplerType::TEXTURE_2D
    } else {
        context.gpu_accessor().query_sampler_type(handle, cbuf_slot)
    };
    let flags = if bindless {
        TextureFlags::BINDLESS
    } else {
        TextureFlags::NONE
    };

    let count = (mask as u32).count_ones() as usize;
    let results: Vec<Operand> = (0..count).map(|_| local()).collect();

    let src = |ctx: &mut EmitterContext, reg: i32| -> Operand {
        if reg >= register_consts::REGISTER_ZERO_INDEX {
            const_val(0)
        } else {
            ctx.copy(register(reg, RegisterType::Gpr))
        }
    };
    let ur = |ctx: &mut EmitterContext, u: i32| -> Operand {
        if u == register_consts::UNIFORM_ZERO_INDEX {
            const_val(0)
        } else {
            ctx.copy(register(u, RegisterType::Uniform))
        }
    };

    let sources: Vec<Operand> = if in_uniform {
        vec![ur(context, x.bits(40, 46)), src(context, x.ra())]
    } else if bindless {
        vec![src(context, x.ra()), src(context, x.ra() + 1)]
    } else {
        vec![src(context, x.ra())]
    };

    if query == 0 {
        let set_and_binding = if bindless {
            SetBindingPair::default()
        } else {
            context.resource_manager_mut().get_texture_or_image_binding(
                Instruction::TEXTURE_QUERY_SIZE,
                sampler_type,
                TextureFormat::Unknown,
                TextureFlags::NONE,
                cbuf_slot,
                handle,
                1,
                false,
            )
        };
        let mut r = 0usize;
        for comp in 0..4i32 {
            if (mask & (1 << comp)) != 0 {
                let sz = context.texture_query_size(
                    sampler_type,
                    flags,
                    set_and_binding,
                    comp,
                    &sources,
                );
                context.copy_to(results[r], sz);
                r += 1;
            }
        }
    } else if query == 1 {
        let set_and_binding = if bindless {
            SetBindingPair::default()
        } else {
            context.resource_manager_mut().get_texture_or_image_binding(
                Instruction::TEXTURE_QUERY_SAMPLES,
                sampler_type,
                TextureFormat::Unknown,
                TextureFlags::NONE,
                cbuf_slot,
                handle,
                1,
                false,
            )
        };
        let mut r = 0usize;
        for comp in 0..4i32 {
            if (mask & (1 << comp)) != 0 {
                let v = if comp == 2 {
                    context.texture_query_samples(sampler_type, flags, set_and_binding, &sources)
                } else {
                    const_val(0)
                };
                context.copy_to(results[r], v);
                r += 1;
            }
        }
    } else {
        a_fail(context, &format!("TXQ query {query}"));
    }

    a_tex_results(context, x, &results, false);
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::decoders::inst_name::InstName;
    use crate::decoders::inst_op::InstOp;
    use crate::decoders::inst_props::InstProps;
    use crate::enums::ShaderStage;
    use crate::gpu_accessor::GpuAccessor;
    use crate::instructions::ampere::get_op;
    use crate::instructions::inst_emit_texture::txd;
    use crate::ir::{IrNode, OperandType, TextureOperation};
    use crate::translation::resource_manager::ResourceManager;

    const LDG: u64 = 0x381;
    const STG: u64 = 0x386;

    /// `R4`, the first data register of the instructions under test.
    const DATA: i32 = 4;

    /// Emits `LDG.<size> R4, [<ra> + offset]` or `STG.<size> [<ra> + offset], R4`, with a
    /// 64-bit address in `ra`.
    fn emit_access(opcode: u64, size: LsSize, ra: u64, offset: i32) -> Vec<IrNode> {
        let mut ctx = EmitterContext::new();
        let data = DATA as u64;
        let offset = u64::from(offset as u32 & 0xFF_FFFF) << 40;
        let lo = opcode | data << 16 | ra << 24 | data << 32 | offset;
        ctx.curr_op = get_op(0, lo, (size as u64) << 9 | 1 << 8);
        if opcode == LDG {
            a_ldg(&mut ctx);
        } else {
            a_stg(&mut ctx);
        }
        ctx.get_operations()
    }

    /// A global memory operation of an instruction.
    #[derive(Debug, PartialEq, Eq)]
    struct Access {
        storage_kind: StorageKind,
        index: i32,
        address: u64,
        /// Number of the register that is loaded or stored.
        register: i32,
    }

    /// Executes operations with an address in `R2` and returns their memory accesses.
    fn execute(operations: &[IrNode], base: u64) -> Vec<Access> {
        let mut values = HashMap::from([
            (register(2, RegisterType::Gpr), base as u32),
            (register(3, RegisterType::Gpr), (base >> 32) as u32),
        ]);
        let mut accesses = Vec::new();
        let mut loaded = HashMap::new();
        for op in operations.iter().filter_map(IrNode::as_operation) {
            let value = |index: usize| {
                let source = op.source(index);
                if source.op_type == OperandType::Constant {
                    source.value as u32
                } else {
                    values[source]
                }
            };
            let address = || u64::from(value(1)) << 32 | u64::from(value(0));
            let result = match op.inst {
                Instruction::ADD => value(0).wrapping_add(value(1)),
                Instruction::COMPARE_LESS_U32 => u32::from(value(0) < value(1)),
                Instruction::COMPARE_GREATER_U32 => u32::from(value(0) > value(1)),
                Instruction::CONDITIONAL_SELECT => value(if value(0) == 0 { 2 } else { 1 }),
                Instruction::COPY => {
                    if let Some(&access) = loaded.get(op.source(0)) {
                        let access: &mut Access = &mut accesses[access];
                        access.register = op.dests[0].register().index;
                        // Loaded data, which must not be used as an address.
                        0xDEAD_BEEF
                    } else {
                        value(0)
                    }
                }
                Instruction::LOAD => {
                    loaded.insert(op.dests[0], accesses.len());
                    accesses.push(Access {
                        storage_kind: op.storage_kind,
                        index: op.index,
                        address: address(),
                        register: -1,
                    });
                    continue;
                }
                Instruction::STORE => {
                    accesses.push(Access {
                        storage_kind: op.storage_kind,
                        index: op.index,
                        address: address(),
                        register: op.source(2).register().index,
                    });
                    continue;
                }
                inst => panic!("unexpected {inst:?}"),
            };
            values.insert(op.dests[0], result);
        }
        accesses
    }

    fn count(operations: &[IrNode], inst: Instruction) -> usize {
        let operations = operations.iter().filter_map(IrNode::as_operation);
        operations.filter(|op| op.inst == inst).count()
    }

    #[test]
    fn global_accesses_address_consecutive_words() {
        for (size, storage_kind, words, alignment) in [
            (LsSize::B32, StorageKind::GlobalMemory, 1, 4),
            (LsSize::B64, StorageKind::GlobalMemory64, 2, 8),
            (LsSize::B128, StorageKind::GlobalMemory128, 4, 16),
            (LsSize::UB128, StorageKind::GlobalMemory, 4, 4),
        ] {
            for opcode in [LDG, STG] {
                for offset in [0, 0x20, -0x20, -4, -8, 0x7F_FFF0, -0x80_0000] {
                    let operations = emit_access(opcode, size, 2, offset);
                    // Near both ends of 4 GiB, and in the middle.
                    for address in [
                        0x5_0000_0000,
                        0x5_0000_0010,
                        0x5_1234_5670,
                        0x4_FFFF_FFF0,
                        0x4_FFFF_FFF8,
                        0x4_FFFF_FFFC,
                    ] {
                        if address % alignment != 0 {
                            continue;
                        }
                        let base = u64::wrapping_add_signed(address, -i64::from(offset));
                        let is_marked = storage_kind != StorageKind::GlobalMemory;
                        let expected: Vec<_> = (0..words)
                            .map(|word| Access {
                                storage_kind,
                                index: if is_marked { word } else { 0 },
                                address: address + word as u64 * 4,
                                register: DATA + word,
                            })
                            .collect();
                        let accesses = execute(&operations, base);
                        assert_eq!(accesses, expected, "{size:?} {offset:#x} {base:#x}");
                    }
                }
            }
        }
    }

    #[test]
    fn aligned_global_accesses_compute_one_carry() {
        for opcode in [LDG, STG] {
            for (size, words) in [(LsSize::B64, 2), (LsSize::B128, 4)] {
                let operations = emit_access(opcode, size, 2, 0x20);
                assert_eq!(count(&operations, Instruction::CONDITIONAL_SELECT), 1);
                // The low half of each word, and the high half they share.
                assert_eq!(count(&operations, Instruction::ADD), words + 1);

                let operations = emit_access(opcode, size, 2, 0);
                assert_eq!(count(&operations, Instruction::CONDITIONAL_SELECT), 0);
                assert_eq!(count(&operations, Instruction::ADD), words - 1);
            }
            // Any word of an unaligned access can be the first one past 4 GiB.
            let operations = emit_access(opcode, LsSize::UB128, 2, 0x20);
            assert_eq!(count(&operations, Instruction::CONDITIONAL_SELECT), 4);
        }
    }

    #[test]
    fn global_loads_can_overwrite_their_address() {
        // `R4` and `R5` are both the address and the first two results.
        let operations = emit_access(LDG, LsSize::B128, DATA as u64, 0x10);
        let base = 0x5_1234_5670;
        let mut with_base: Vec<_> = [(4, 2), (5, 3)]
            .map(|(dest, source)| {
                let gpr = |index| register(index, RegisterType::Gpr);
                IrNode::Op(Operation::with_dest(
                    Instruction::COPY,
                    Some(gpr(dest)),
                    vec![gpr(source)],
                ))
            })
            .into();
        with_base.extend(operations);
        let addresses: Vec<_> = execute(&with_base, base)
            .iter()
            .map(|access| access.address)
            .collect();
        assert_eq!(addresses, [0x10, 0x14, 0x18, 0x1C].map(|word| base + word));
    }

    #[test]
    fn negative_offset_b64_b128_crossing_4gib_boundary_does_not_reuse_borrowed_hi() {
        let base = 0x5_0000_0000u64;
        for opcode in [LDG, STG] {
            // `B64` with `offset = -4`: word 0 borrows into `0x4_FFFF_FFFC`,
            // word 1 (`word_offset = 0`) must land at `0x5_0000_0000` (not `0x4_0000_0000`).
            let ops_b64 = emit_access(opcode, LsSize::B64, 2, -4);
            let addrs_b64: Vec<_> = execute(&ops_b64, base)
                .iter()
                .map(|access| access.address)
                .collect();
            assert_eq!(addrs_b64, vec![0x4_FFFF_FFFC, 0x5_0000_0000]);

            // `B128` with `offset = -8`: words 0..2 borrow into `0x4_FFFF_FFF8..=C`,
            // words 2..4 (`word_offset = 0, +4`) must land at `0x5_0000_0000, 0x5_0000_0004`.
            let ops_b128 = emit_access(opcode, LsSize::B128, 2, -8);
            let addrs_b128: Vec<_> = execute(&ops_b128, base)
                .iter()
                .map(|access| access.address)
                .collect();
            assert_eq!(
                addrs_b128,
                vec![0x4_FFFF_FFF8, 0x4_FFFF_FFFC, 0x5_0000_0000, 0x5_0000_0004]
            );
        }
    }

    /// Accessor that keeps all logged messages.
    #[derive(Default)]
    struct LogGpuAccessor {
        messages: Mutex<Vec<String>>,
    }

    impl GpuAccessor for LogGpuAccessor {
        fn log(&self, message: &str) {
            self.messages.lock().unwrap().push(message.to_string());
        }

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

    /// Emits a texture instruction. Returns its sources, with registers in place of copies of
    /// them, the whole operation, and the logged messages.
    fn emit_texture(
        op: InstOp,
        emit: fn(&mut EmitterContext),
    ) -> (Vec<Operand>, TextureOperation, Vec<String>) {
        let accessor = Arc::new(LogGpuAccessor::default());
        let mut ctx = EmitterContext::new();
        ctx.set_gpu_accessor(accessor.clone());
        let stage = ShaderStage::Fragment;
        ctx.set_resource_manager(ResourceManager::new(stage, accessor.clone(), None));
        ctx.curr_op = op;
        emit(&mut ctx);

        let nodes = ctx.get_operations();
        let tex_op = nodes.iter().find_map(IrNode::as_texture_op).unwrap();
        let sources = tex_op.op.sources.iter().map(|source| {
            let mut operations = nodes.iter().filter_map(IrNode::as_operation);
            let copy = operations
                .find(|op| op.inst == Instruction::COPY && op.dests.first() == Some(source));
            copy.map_or(*source, |op| *op.source(0))
        });
        let messages = accessor.messages.lock().unwrap().clone();
        (sources.collect(), tex_op.clone(), messages)
    }

    /// Encodes a texture instruction with coordinates at `R2`, other operands at `R8`, and
    /// `R4` as its only destination.
    fn texture_op(opcode: u64, dim: u64, hi: u64) -> InstOp {
        let lo = opcode | 4 << 16 | 2 << 24 | 8 << 32 | dim << 61;
        get_op(0, lo, hi | 1 << 8 | 0xFF)
    }

    #[test]
    fn gradients_of_1d_textures_are_padded_like_on_maxwell() {
        let gpr = |index| register(index, RegisterType::Gpr);
        let zero = const_f(0.0);
        let maxwell = 4 | 2 << 8 | 8 << 20 | (TexDim::Dim1d as u64) << 28 | 1 << 31;
        let maxwell = InstOp::new(0, maxwell, InstName::Txd, InstProps::TEX);
        let (expected, ..) = emit_texture(maxwell, txd);
        assert_eq!(expected, [gpr(2), zero, gpr(8), zero, gpr(9), zero]);

        let (sources, tex_op, _) = emit_texture(texture_op(0xb6c, 0, 0), a_tex);
        assert_eq!(tex_op.sampler_type, SamplerType::TEXTURE_2D);
        assert_eq!(sources, expected);

        // Other dimensions do not have padding.
        let (sources, ..) = emit_texture(texture_op(0xb6c, 1, 0), a_tex);
        assert_eq!(sources, [2, 3, 8, 9, 10, 11].map(gpr));
    }

    #[test]
    fn texture_lod_modes_with_clamping_are_logged() {
        let gpr = |index| register(index, RegisterType::Gpr);
        for mode in 0..8 {
            // With a depth reference, which is after the operand of the LOD mode.
            let op = texture_op(0xb60, 1, mode << 23 | 1 << 14);
            let (sources, _, messages) = emit_texture(op, a_tex);
            let depth = if mode < 2 { gpr(8) } else { gpr(9) };
            assert_eq!(sources[..3], [gpr(2), gpr(3), depth]);
            assert_eq!(messages.len(), usize::from(mode >= 4), "{messages:?}");
        }
    }

    #[test]
    fn multisample_fetches_take_the_sample_before_the_offset() {
        let gpr = |index| register(index, RegisterType::Gpr);
        // The offset is in R8, and the sample in R9.
        let op = texture_op(0xb66, 1, 1 << 12 | 1 << 14 | 1 << 23);
        let (sources, tex_op, _) = emit_texture(op, a_tex);
        assert!(tex_op.sampler_type.is_multisample());
        assert_eq!(
            tex_op.flags,
            TextureFlags::INT_COORDS | TextureFlags::OFFSET
        );
        assert_eq!(sources.len(), 5);
        assert_eq!(sources[..3], [gpr(2), gpr(3), gpr(9)]);
    }
}
