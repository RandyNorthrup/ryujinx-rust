// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Ampere (`SM86`/`SM87`) Tree Traversal Unit (TTU) inline `RayQuery` emitters
//! (`TTUOPEN`, `TTUST`, `TTUGO`, `TTULD`).

#![allow(
    dead_code,
    missing_docs,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use crate::decoders::ampere_op::AmpereOp;
use crate::ir::{Operand, RegisterType, StorageKind, register_consts};
use crate::translation::emitter_context::{EmitterContext, const_val, register};

use super::a_fail;

const TTU_SLOT_000: i32 = 0;
const TTU_SLOT_040: i32 = 4;
const TTU_SLOT_050: i32 = 8;
const TTU_SLOT_080: i32 = 12;
const TTU_SLOT_200: i32 = 16;
const TTU_SLOT_280: i32 = 20;
const TTU_HAS_INIT: i32 = 22;
const TTU_HAS_POS: i32 = 23;
const TTU_OUT_300: i32 = 26;
const TTU_OUT_320: i32 = 30;
const TTU_OUT_380: i32 = 32;
const TTU_OUT_POS: i32 = 36;

fn read_gpr(reg: i32) -> Operand {
    if reg >= register_consts::REGISTER_ZERO_INDEX {
        const_val(0)
    } else {
        register(reg, RegisterType::Gpr)
    }
}

fn write_gpr(context: &mut EmitterContext, reg: i32, value: Operand) {
    if reg < register_consts::REGISTER_ZERO_INDEX {
        context.copy_to(register(reg, RegisterType::Gpr), value);
    }
}

fn store_pair(context: &mut EmitterContext, mem_id: i32, base_word: i32, rc: i32, rb: i32) {
    let id = const_val(mem_id);
    let rc1 = if rc == register_consts::REGISTER_ZERO_INDEX {
        rc
    } else {
        rc + 1
    };
    let rb1 = if rb == register_consts::REGISTER_ZERO_INDEX {
        rb
    } else {
        rb + 1
    };
    context.store_3(
        StorageKind::LocalMemory,
        id,
        const_val(base_word),
        read_gpr(rc),
    );
    context.store_3(
        StorageKind::LocalMemory,
        id,
        const_val(base_word + 1),
        read_gpr(rc1),
    );
    context.store_3(
        StorageKind::LocalMemory,
        id,
        const_val(base_word + 2),
        read_gpr(rb),
    );
    context.store_3(
        StorageKind::LocalMemory,
        id,
        const_val(base_word + 3),
        read_gpr(rb1),
    );
}

fn add64(
    context: &mut EmitterContext,
    lo: Operand,
    hi: Operand,
    add_lo: Operand,
) -> (Operand, Operand) {
    let sum_lo = context.i_add(lo, add_lo);
    let lt = context.i_compare_less_unsigned(sum_lo, lo);
    let carry = context.conditional_select(lt, const_val(1), const_val(0));
    let sum_hi = context.i_add(hi, carry);
    (sum_lo, sum_hi)
}

pub fn a_ttu_open(context: &mut EmitterContext) {
    let mem_id = context.resource_manager_mut().get_ttu_state_memory_id();
    let id = const_val(mem_id);
    context.store_3(
        StorageKind::LocalMemory,
        id,
        const_val(TTU_HAS_INIT),
        const_val(0),
    );
    context.store_3(
        StorageKind::LocalMemory,
        id,
        const_val(TTU_HAS_POS),
        const_val(0),
    );
}

pub fn a_ttu_st(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let slot = x.bits(40, 64);
    let rb = x.rb();
    let rc = x.rc();
    let mem_id = context.resource_manager_mut().get_ttu_state_memory_id();
    let id = const_val(mem_id);

    match slot {
        0x000 => store_pair(context, mem_id, TTU_SLOT_000, rc, rb),
        0x040 => store_pair(context, mem_id, TTU_SLOT_040, rc, rb),
        0x050 => store_pair(context, mem_id, TTU_SLOT_050, rc, rb),
        0x080 => store_pair(context, mem_id, TTU_SLOT_080, rc, rb),
        0x100 | 0x180 | 0x190 => {}
        0x200 => {
            store_pair(context, mem_id, TTU_SLOT_200, rc, rb);
            context.store_3(
                StorageKind::LocalMemory,
                id,
                const_val(TTU_HAS_INIT),
                const_val(1),
            );
        }
        0x280 => {
            let leaf_lo = read_gpr(rc);
            let leaf_w1 = read_gpr(if rc == register_consts::REGISTER_ZERO_INDEX {
                rc
            } else {
                rc + 1
            });
            context.store_3(
                StorageKind::LocalMemory,
                id,
                const_val(TTU_SLOT_280),
                leaf_lo,
            );
            context.store_3(
                StorageKind::LocalMemory,
                id,
                const_val(TTU_SLOT_280 + 1),
                leaf_w1,
            );
            context.store_3(
                StorageKind::LocalMemory,
                id,
                const_val(TTU_HAS_POS),
                const_val(1),
            );

            let leaf_hi = context.bitwise_and(leaf_w1, const_val(0x1f_ffff));
            let tri_sh = context.shift_right_u32(leaf_w1, const_val(21));
            let tri_in_block = context.bitwise_and(tri_sh, const_val(0xf));
            let byte_off = context.i_multiply(tri_in_block, const_val(36));
            let (base_lo, base_hi) = add64(context, leaf_lo, leaf_hi, byte_off);

            for word_idx in 0..9i32 {
                let (lo, hi) = if word_idx == 0 {
                    (base_lo, base_hi)
                } else {
                    add64(context, base_lo, base_hi, const_val(word_idx * 4))
                };
                let val = context.load_2(StorageKind::GlobalMemory, lo, hi);
                context.store_3(
                    StorageKind::LocalMemory,
                    id,
                    const_val(TTU_OUT_POS + word_idx),
                    val,
                );
            }
        }
        _ => a_fail(context, &format!("unsupported TTUST slot 0x{slot:x}")),
    }
}

pub fn a_ttu_go(context: &mut EmitterContext) {
    // Write a clean "no hit / traversal complete" status into TTU output slots
    // so ray-query loops terminate immediately on GPUs without HW TTU traversal.
    let mem_id = context.resource_manager_mut().get_ttu_state_memory_id();
    let id = const_val(mem_id);
    for w in 0..4 {
        context.store_3(
            StorageKind::LocalMemory,
            id,
            const_val(TTU_OUT_300 + w),
            const_val(0),
        );
        context.store_3(
            StorageKind::LocalMemory,
            id,
            const_val(TTU_OUT_380 + w),
            const_val(0),
        );
    }
    // Negative status in Rc+1 signals traversal finished (miss).
    context.store_3(
        StorageKind::LocalMemory,
        id,
        const_val(TTU_OUT_300 + 3),
        const_val(-1),
    );
    context.store_3(
        StorageKind::LocalMemory,
        id,
        const_val(TTU_OUT_320),
        const_val(0),
    );
    context.store_3(
        StorageKind::LocalMemory,
        id,
        const_val(TTU_OUT_320 + 1),
        const_val(0),
    );
}

pub fn a_ttu_ld(context: &mut EmitterContext) {
    let x = AmpereOp::from_inst(&context.curr_op);
    let slot = x.bits(40, 64);
    let rd = x.rd();
    let rc = x.rc();
    let mem_id = context.resource_manager_mut().get_ttu_state_memory_id();
    let id = const_val(mem_id);

    let rd1 = if rd == register_consts::REGISTER_ZERO_INDEX {
        rd
    } else {
        rd + 1
    };
    let rc1 = if rc == register_consts::REGISTER_ZERO_INDEX {
        rc
    } else {
        rc + 1
    };

    let load4 = |ctx: &mut EmitterContext, base_word: i32| {
        let v0 = ctx.load_2(StorageKind::LocalMemory, id, const_val(base_word));
        let v1 = ctx.load_2(StorageKind::LocalMemory, id, const_val(base_word + 1));
        let v2 = ctx.load_2(StorageKind::LocalMemory, id, const_val(base_word + 2));
        let v3 = ctx.load_2(StorageKind::LocalMemory, id, const_val(base_word + 3));
        write_gpr(ctx, rd, v0);
        write_gpr(ctx, rd1, v1);
        write_gpr(ctx, rc, v2);
        write_gpr(ctx, rc1, v3);
    };

    match slot {
        0x300 => load4(context, TTU_OUT_300),
        0x320 => {
            let v0 = context.load_2(StorageKind::LocalMemory, id, const_val(TTU_OUT_320));
            let v1 = context.load_2(StorageKind::LocalMemory, id, const_val(TTU_OUT_320 + 1));
            write_gpr(context, rd, v0);
            write_gpr(context, rd1, v1);
            write_gpr(context, rc, const_val(0));
            write_gpr(context, rc1, const_val(0));
        }
        0x380 => load4(context, TTU_OUT_380),
        0x3c0 | 0x3d0 => {
            write_gpr(context, rd, const_val(0));
            write_gpr(context, rd1, const_val(0));
            write_gpr(context, rc, const_val(0));
            write_gpr(context, rc1, const_val(0));
        }
        0x340 => load4(context, TTU_OUT_POS),
        0x350 => load4(context, TTU_OUT_POS + 4),
        0x360 => {
            let v0 = context.load_2(StorageKind::LocalMemory, id, const_val(TTU_OUT_POS + 8));
            write_gpr(context, rd, v0);
            write_gpr(context, rd1, const_val(0));
            write_gpr(context, rc, const_val(0));
            write_gpr(context, rc1, const_val(0));
        }
        _ => a_fail(context, &format!("unsupported TTULD slot 0x{slot:x}")),
    }
}
