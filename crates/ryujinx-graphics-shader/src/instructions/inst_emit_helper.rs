// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Common helpers for instruction emitters.
//!
//! Provides register accessors, source operand helpers, half-precision
//! packing/unpacking, predicate handling, sign/zero extension, and
//! immediate conversions.

#![allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]

use crate::decoders::operand_enums::{HalfSwizzle, OFmt};
use crate::enums::TargetLanguage;
use crate::ir::{Operand, RegisterType};
use crate::translation::emitter_context::{self, EmitterContext, Half2Flags};

// ---------------------------------------------------------------------------
// Flag registers (CC flags)
// ---------------------------------------------------------------------------

/// Zero flag register (index 0).
#[must_use]
pub fn get_zf() -> Operand {
    emitter_context::register(0, RegisterType::Flag)
}

/// Negative flag register (index 1).
#[must_use]
pub fn get_nf() -> Operand {
    emitter_context::register(1, RegisterType::Flag)
}

/// Carry flag register (index 2).
#[must_use]
pub fn get_cf() -> Operand {
    emitter_context::register(2, RegisterType::Flag)
}

/// Overflow flag register (index 3).
#[must_use]
pub fn get_vf() -> Operand {
    emitter_context::register(3, RegisterType::Flag)
}

// ---------------------------------------------------------------------------
// Destination helpers
// ---------------------------------------------------------------------------

/// GPR destination operand.
#[must_use]
pub fn get_dest(rd: i32) -> Operand {
    emitter_context::register(rd, RegisterType::Gpr)
}

/// GPR destination for the second register of a pair (FP64).
#[must_use]
pub fn get_dest2(rd: i32) -> Operand {
    emitter_context::register(rd | 1, RegisterType::Gpr)
}

// ---------------------------------------------------------------------------
// Source operand helpers
// ---------------------------------------------------------------------------

/// Constant-buffer source operand (optionally packed as FP64).
#[must_use]
pub fn get_src_cbuf(
    context: &mut EmitterContext,
    cbuf_slot: i32,
    cbuf_offset: i32,
    is_fp64: bool,
) -> Operand {
    if is_fp64 {
        context.pack_double_2x32(
            emitter_context::cbuf(cbuf_slot, cbuf_offset),
            emitter_context::cbuf(cbuf_slot, cbuf_offset + 1),
        )
    } else {
        emitter_context::cbuf(cbuf_slot, cbuf_offset)
    }
}

/// Immediate source operand (optionally as FP64 -- high word only).
#[must_use]
pub fn get_src_imm(context: &mut EmitterContext, imm: i32, is_fp64: bool) -> Operand {
    if is_fp64 {
        context.pack_double_2x32(
            emitter_context::const_val(0),
            emitter_context::const_val(imm),
        )
    } else {
        emitter_context::const_val(imm)
    }
}

/// Register source operand (optionally packed as FP64 pair).
#[must_use]
pub fn get_src_reg(context: &mut EmitterContext, reg: i32, is_fp64: bool) -> Operand {
    if is_fp64 {
        context.pack_double_2x32(
            emitter_context::register(reg, RegisterType::Gpr),
            emitter_context::register(reg | 1, RegisterType::Gpr),
        )
    } else {
        emitter_context::register(reg, RegisterType::Gpr)
    }
}

// ---------------------------------------------------------------------------
// Half-precision helpers
// ---------------------------------------------------------------------------

/// Unpack a register into two FP16 halves according to `swizzle`.
#[must_use]
pub fn get_half_src_reg(
    context: &mut EmitterContext,
    swizzle: HalfSwizzle,
    ra: i32,
    negate: bool,
    absolute: bool,
) -> [Operand; 2] {
    let src = get_src_reg(context, ra, false);
    let operands = get_half_unpacked(context, src, swizzle);
    fp_abs_neg_pair(context, operands, absolute, negate)
}

/// Unpack a constant buffer into two FP16 halves.
#[must_use]
pub fn get_half_src_cbuf(
    context: &mut EmitterContext,
    swizzle: HalfSwizzle,
    cbuf_slot: i32,
    cbuf_offset: i32,
    negate: bool,
    absolute: bool,
) -> [Operand; 2] {
    let src = get_src_cbuf(context, cbuf_slot, cbuf_offset, false);
    let operands = get_half_unpacked(context, src, swizzle);
    fp_abs_neg_pair(context, operands, absolute, negate)
}

/// Create two FP16 constant operands from 10-bit encoded halves.
#[must_use]
pub fn get_half_src_imm10(imm_h0: i32, imm_h1: i32) -> [Operand; 2] {
    let low = ((imm_h0 << 6) & 0xFFFF) as u16;
    let high = ((imm_h1 << 6) & 0xFFFF) as u16;
    [
        emitter_context::const_f(f16_to_f32(low)),
        emitter_context::const_f(f16_to_f32(high)),
    ]
}

/// Create two FP16 constant operands from a 32-bit packed pair.
#[must_use]
pub fn get_half_src_imm32(imm32: i32) -> [Operand; 2] {
    let low = (imm32 & 0xFFFF) as u16;
    let high = ((imm32 >> 16) & 0xFFFF) as u16;
    [
        emitter_context::const_f(f16_to_f32(low)),
        emitter_context::const_f(f16_to_f32(high)),
    ]
}

/// Apply FP absolute/negate to a pair of operands.
pub fn fp_abs_neg_pair(
    context: &mut EmitterContext,
    mut operands: [Operand; 2],
    abs: bool,
    neg: bool,
) -> [Operand; 2] {
    use crate::ir::Instruction;
    operands[0] = context.fp_abs_neg(operands[0], abs, neg, Instruction::FP32);
    operands[1] = context.fp_abs_neg(operands[1], abs, neg, Instruction::FP32);
    operands
}

/// Unpack a source operand into two FP16 values according to swizzle.
#[must_use]
pub fn get_half_unpacked(
    context: &mut EmitterContext,
    src: Operand,
    swizzle: HalfSwizzle,
) -> [Operand; 2] {
    match swizzle {
        HalfSwizzle::F16 => [
            context.unpack_half_2x16_low(src),
            context.unpack_half_2x16_high(src),
        ],
        HalfSwizzle::F32 => [src, src],
        HalfSwizzle::H0H0 => {
            let low = context.unpack_half_2x16_low(src);
            [low, low]
        }
        HalfSwizzle::H1H1 => {
            let high = context.unpack_half_2x16_high(src);
            [high, high]
        }
    }
}

/// Pack two FP16 results back into a single register value.
#[must_use]
pub fn get_half_packed(
    context: &mut EmitterContext,
    swizzle: OFmt,
    results: &[Operand; 2],
    rd: i32,
) -> Operand {
    match swizzle {
        OFmt::F16 => context.pack_half_2x16(results[0], results[1]),
        OFmt::F32 => results[0],
        OFmt::MrgH0 => {
            let h1 = get_half_dest(context, rd, true);
            context.pack_half_2x16(results[0], h1)
        }
        OFmt::MrgH1 => {
            let h0 = get_half_dest(context, rd, false);
            context.pack_half_2x16(h0, results[1])
        }
    }
}

/// Get the high or low FP16 half of a destination register.
#[must_use]
pub fn get_half_dest(context: &mut EmitterContext, rd: i32, is_high: bool) -> Operand {
    let dest = get_dest(rd);
    if is_high {
        context.unpack_half_2x16_high(dest)
    } else {
        context.unpack_half_2x16_low(dest)
    }
}

/// Source of a `HALF2` operation, which stays packed.
#[derive(Debug, Clone, Copy)]
pub struct HalfPackedSrc {
    value: Operand,
    swizzle: HalfSwizzle,
    negate: bool,
    absolute: bool,
}

/// Packed counterpart of [`get_half_src_reg`].
#[must_use]
pub fn get_half_packed_src_reg(
    swizzle: HalfSwizzle,
    ra: i32,
    negate: bool,
    absolute: bool,
) -> HalfPackedSrc {
    HalfPackedSrc {
        value: emitter_context::register(ra, RegisterType::Gpr),
        swizzle,
        negate,
        absolute,
    }
}

/// Packed counterpart of [`get_half_src_imm10`].
#[must_use]
pub const fn get_half_packed_src_imm10(imm_h0: i32, imm_h1: i32) -> HalfPackedSrc {
    let low = (imm_h0 << 6) & 0xFFFF;
    let high = (imm_h1 << 6) & 0xFFFF;
    get_half_packed_src_imm32((high << 16) | low)
}

/// Packed counterpart of [`get_half_src_imm32`].
#[must_use]
pub const fn get_half_packed_src_imm32(imm32: i32) -> HalfPackedSrc {
    HalfPackedSrc {
        value: emitter_context::const_val(imm32),
        swizzle: HalfSwizzle::F16,
        negate: false,
        absolute: false,
    }
}

/// Returns the operands and the modifiers for a `HALF2` operation that does the same as
/// an instruction with a result in `format`, or `None` if it needs FP32 lanes.
///
/// Hosts without native FP16 arithmetic also use FP32 lanes, as the conversions between
/// two instructions then cancel out.
#[must_use]
pub fn get_half_packed_operands<const N: usize>(
    context: &EmitterContext,
    format: OFmt,
    srcs: [HalfPackedSrc; N],
    saturate: bool,
    flush: bool,
) -> Option<([Operand; N], Half2Flags)> {
    if context.options.target_language != TargetLanguage::Spirv
        || !context.supports_shader_float16()
        || format == OFmt::F32
    {
        return None;
    }

    let mut flags = Half2Flags::default()
        .with_saturate(saturate)
        .with_flush(flush);
    for (index, src) in srcs.iter().enumerate() {
        let lanes = match src.swizzle {
            HalfSwizzle::F16 => Half2Flags::PACKED,
            HalfSwizzle::F32 => return None,
            HalfSwizzle::H0H0 => [0, 0],
            HalfSwizzle::H1H1 => [1, 1],
        };
        flags = flags.with_operand(index, lanes, src.absolute, src.negate);
    }
    Some((srcs.map(|src| src.value), flags))
}

/// Writes the packed result of a `HALF2` operation. The merging formats keep the bits of
/// the other half of the destination.
///
/// # Panics
///
/// Panics for [`OFmt::F32`], which [`get_half_packed_operands`] rejects.
pub fn set_half_packed_dest(context: &mut EmitterContext, format: OFmt, packed: Operand, rd: i32) {
    let dest = get_dest(rd);
    let value = match format {
        OFmt::F16 => packed,
        OFmt::F32 => unreachable!("FP32 results are not packed"),
        OFmt::MrgH0 => context.bitfield_insert(
            dest,
            packed,
            emitter_context::const_val(0),
            emitter_context::const_val(16),
        ),
        OFmt::MrgH1 => {
            // An insertion at bit 16 would take the low half of the result.
            let low = context.bitwise_and(dest, emitter_context::const_val(0x0000_FFFF));
            let high =
                context.bitwise_and(packed, emitter_context::const_val(0xFFFF_0000_u32 as i32));
            context.bitwise_or(low, high)
        }
    };
    context.copy_to(dest, value);
}

// ---------------------------------------------------------------------------
// Predicate helpers
// ---------------------------------------------------------------------------

/// Get a predicate register, optionally inverted.
#[must_use]
pub fn get_predicate(context: &mut EmitterContext, pred: i32, not: bool) -> Operand {
    let local = emitter_context::register(pred, RegisterType::Predicate);
    if not {
        context.bitwise_not(local)
    } else {
        local
    }
}

// ---------------------------------------------------------------------------
// Destination write
// ---------------------------------------------------------------------------

/// Write a value to a GPR destination (FP64 splits across two registers).
pub fn set_dest(context: &mut EmitterContext, value: Operand, rd: i32, is_fp64: bool) {
    if is_fp64 {
        let low = context.unpack_double_2x32_low(value);
        context.copy_to(get_dest(rd), low);
        let high = context.unpack_double_2x32_high(value);
        context.copy_to(get_dest2(rd), high);
    } else {
        context.copy_to(get_dest(rd), value);
    }
}

// ---------------------------------------------------------------------------
// Immediate conversions
// ---------------------------------------------------------------------------

/// Sign-extend a 16-bit immediate.
#[must_use]
pub const fn imm16_to_sint(imm16: i32) -> i32 {
    (imm16 << 16) >> 16
}

/// Convert a 20-bit immediate to float (shift left 12 bits).
#[must_use]
pub const fn imm20_to_float(imm20: i32) -> i32 {
    imm20 << 12
}

/// Sign-extend a 20-bit immediate.
#[must_use]
pub const fn imm20_to_sint(imm20: i32) -> i32 {
    (imm20 << 12) >> 12
}

/// Sign-extend a 24-bit immediate.
#[must_use]
pub const fn imm24_to_sint(imm24: i32) -> i32 {
    (imm24 << 8) >> 8
}

// ---------------------------------------------------------------------------
// Bit extension helpers
// ---------------------------------------------------------------------------

/// Sign-extend `src` from `src_bits` to 32 bits.
#[must_use]
pub fn sign_extend_to_32(context: &mut EmitterContext, src: Operand, src_bits: i32) -> Operand {
    context.bitfield_extract_s32(
        src,
        emitter_context::const_val(0),
        emitter_context::const_val(src_bits),
    )
}

/// Zero-extend `src` from `src_bits` to 32 bits.
#[must_use]
pub fn zero_extend_to_32(context: &mut EmitterContext, src: Operand, src_bits: i32) -> Operand {
    let mask = (u32::MAX >> (32 - src_bits)) as i32;
    context.bitwise_and(src, emitter_context::const_val(mask))
}

// ---------------------------------------------------------------------------
// FP16 conversion utility
// ---------------------------------------------------------------------------

/// Convert a half-precision (FP16) bit pattern to f32.
#[must_use]
#[allow(clippy::cast_lossless)]
const fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x3FF) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign << 31);
        }
        // Denormalized
        let mut e = 0i32;
        let mut f = frac;
        while (f & 0x400) == 0 {
            f <<= 1;
            e += 1;
        }
        let f = f & 0x3FF;
        let exp32 = (127 - 14 - e) as u32;
        return f32::from_bits((sign << 31) | (exp32 << 23) | (f << 13));
    }
    if exp == 31 {
        if frac == 0 {
            return f32::from_bits((sign << 31) | (0xFF << 23));
        }
        return f32::from_bits((sign << 31) | (0xFF << 23) | (frac << 13));
    }
    let exp32 = exp + 127 - 15;
    f32::from_bits((sign << 31) | (exp32 << 23) | (frac << 13))
}
