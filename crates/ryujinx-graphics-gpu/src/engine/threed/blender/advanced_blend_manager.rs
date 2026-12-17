// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Advanced blend manager.
//!
//! Manages blend microcode upload and identifies the advanced blend operation
//! by hashing uploaded code against a pre-generated lookup table.

use ryujinx_common::hash::Hash128;
use ryujinx_graphics_gal::AdvancedBlendDescriptor;

use super::BlendUcodeEnable;
use super::advanced_blend_pre_gen_table::ENTRIES;
use crate::engine::threed::state_structs::RgbHalf;

/// The blend-related `ThreedClassState` registers consumed by
/// [`AdvancedBlendManager::try_get_advanced_blend`], read out of the raw
/// register file by the caller.
///
/// The C# method takes `ref ThreedClassState` directly; the Rust register file
/// cannot soundly materialize a full `&ThreedClassState` (some register fields
/// are Rust enums with invalid bit patterns), so the enum-typed registers are
/// carried as their raw `u32` values here. The comparisons below are performed
/// on the raw values, exactly as the C# comparisons are on the (open) C# enum
/// values.
#[derive(Debug, Clone, Copy)]
pub struct AdvancedBlendUcodeState {
    /// `ThreedClassState.BlendUcodeSize` (number of microcode words).
    pub blend_ucode_size: u32,
    /// `ThreedClassState.BlendUcodeConstants`.
    pub blend_ucode_constants: [RgbHalf; 8],
    /// Raw `ThreedClassState.BlendUcodeEnable` register value.
    pub blend_ucode_enable: u32,
    /// Raw `ThreedClassState.BlendStateCommon.AlphaOp` register value.
    pub alpha_op: u32,
    /// Raw `ThreedClassState.BlendStateCommon.AlphaSrcFactor` register value.
    pub alpha_src_factor: u32,
    /// Raw `ThreedClassState.BlendStateCommon.AlphaDstFactor` register value.
    pub alpha_dst_factor: u32,
}

/// Blend microcode instruction RAM size (128 words).
const INSTRUCTION_RAM_SIZE: usize = 128;

/// Mask for wrapping the instruction pointer within the RAM.
const INSTRUCTION_RAM_SIZE_MASK: usize = INSTRUCTION_RAM_SIZE - 1;

/// Advanced blend manager.
///
/// Tracks uploaded blend microcode and identifies the active advanced blend
/// function by comparing a hash of the current code against a pre-generated
/// table of known blend programs.
pub struct AdvancedBlendManager {
    /// Blend microcode instruction buffer.
    code: [u32; INSTRUCTION_RAM_SIZE],
    /// Current instruction pointer.
    ip: usize,
}

impl AdvancedBlendManager {
    /// Creates a new advanced blend manager.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            code: [0u32; INSTRUCTION_RAM_SIZE],
            ip: 0,
        }
    }

    /// Sets the start offset of the blend microcode in memory.
    pub const fn load_blend_ucode_start(&mut self, argument: i32) {
        self.ip = argument as usize;
    }

    /// Pushes one word of blend microcode.
    pub const fn load_blend_ucode_instruction(&mut self, argument: i32) {
        let idx = self.ip & INSTRUCTION_RAM_SIZE_MASK;
        self.code[idx] = argument as u32;
        self.ip += 1;
    }

    /// Tries to identify the current advanced blend function being used,
    /// given the current GPU state and uploaded microcode.
    ///
    /// Returns the advanced blend descriptor if a matching function was found.
    #[must_use]
    pub fn try_get_advanced_blend(
        &self,
        state: &AdvancedBlendUcodeState,
    ) -> Option<AdvancedBlendDescriptor> {
        let code_length = state.blend_ucode_size as usize;
        let current_code = if self.code.len() > code_length {
            &self.code[..code_length]
        } else {
            &self.code
        };

        // Reinterpret u32 slice as u8 slice for hashing.
        // SAFETY: u8 has alignment 1, so casting from u32 pointer is always valid.
        // The resulting slice covers exactly `len * 4` bytes of the original data.
        let code_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                current_code.as_ptr().cast::<u8>(),
                std::mem::size_of_val(current_code),
            )
        };

        let hash = Hash128::compute(code_bytes);
        let entry = ENTRIES.get(&hash)?;

        // Verify constants match if the entry has any.
        if !entry.constants.is_empty() {
            let blend_constants = &state.blend_ucode_constants;

            for (i, constant) in entry.constants.iter().enumerate() {
                let hw_constant = &blend_constants[i];
                if f32_to_f16_bits(constant.r) != hw_constant.unpack_r_bits()
                    || f32_to_f16_bits(constant.g) != hw_constant.unpack_g_bits()
                    || f32_to_f16_bits(constant.b) != hw_constant.unpack_b_bits()
                {
                    return None;
                }
            }
        }

        // Compare blend ucode enable mode.
        // Note: entry uses BlendUcodeEnable from blender (repr(u8)),
        // state carries the raw register value.
        // Both have identical discriminant values, so compare as u32.
        let entry_enable = entry.alpha.enable as u32;
        let state_enable = state.blend_ucode_enable;

        if entry_enable != state_enable {
            return None;
        }

        // When ucode handles RGBA, verify the alpha blend state matches.
        // For DISABLED entries (EnableRGBA with None alpha fields), the C#
        // code compares default(0) against the hardware state.
        if entry.alpha.enable == BlendUcodeEnable::EnableRgba {
            let expected_op = entry.alpha.alpha_op.map_or(0u32, |op| op as u32);
            let expected_src = entry.alpha.alpha_src_factor.map_or(0u32, |f| f as u32);
            let expected_dst = entry.alpha.alpha_dst_factor.map_or(0u32, |f| f as u32);

            if expected_op != state.alpha_op
                || expected_src != state.alpha_src_factor
                || expected_dst != state.alpha_dst_factor
            {
                return None;
            }
        }

        Some(AdvancedBlendDescriptor {
            op: entry.op,
            overlap: entry.overlap,
            src_pre_multiplied: entry.src_pre_multiplied,
        })
    }
}

impl Default for AdvancedBlendManager {
    fn default() -> Self {
        Self::new()
    }
}

/// Converts an f32 value to IEEE 754 half-precision (f16) bit pattern.
///
/// Used to compare blend constants: the pre-gen table stores f32 values,
/// while the GPU hardware state stores them as f16 in `RgbHalf`.
const fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exponent = ((bits >> 23) & 0xFF) as i32;
    let mantissa = bits & 0x007F_FFFF;

    // Inf or NaN
    if exponent == 0xFF {
        return (sign | 0x7C00 | if mantissa != 0 { 0x200 } else { 0 }) as u16;
    }

    let new_exp = exponent - 127 + 15;

    // Overflow to infinity
    if new_exp >= 0x1F {
        return (sign | 0x7C00) as u16;
    }

    // Subnormal or zero
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign as u16;
        }
        let m = mantissa | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        return (sign | (m >> shift)) as u16;
    }

    (sign | ((new_exp as u32) << 10) | (mantissa >> 13)) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversion_zero() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
    }

    #[test]
    fn f16_conversion_one() {
        // 1.0 in f16 = 0x3C00
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
    }

    #[test]
    fn f16_conversion_half() {
        // 0.5 in f16 = 0x3800
        assert_eq!(f32_to_f16_bits(0.5), 0x3800);
    }

    #[test]
    fn f16_conversion_negative() {
        // -1.0 in f16 = 0xBC00
        assert_eq!(f32_to_f16_bits(-1.0), 0xBC00);
    }

    #[test]
    fn f16_conversion_sixteen() {
        // 16.0 in f16 = 0x4C00
        assert_eq!(f32_to_f16_bits(16.0), 0x4C00);
    }

    #[test]
    fn new_manager_default_ip() {
        let mgr = AdvancedBlendManager::new();
        assert_eq!(mgr.ip, 0);
        assert_eq!(mgr.code, [0u32; INSTRUCTION_RAM_SIZE]);
    }

    #[test]
    fn load_ucode_start_sets_ip() {
        let mut mgr = AdvancedBlendManager::new();
        mgr.load_blend_ucode_start(42);
        assert_eq!(mgr.ip, 42);
    }

    #[test]
    fn load_ucode_instruction_wraps() {
        let mut mgr = AdvancedBlendManager::new();
        mgr.load_blend_ucode_start(127);
        mgr.load_blend_ucode_instruction(0xDEAD_BEEFu32 as i32);
        assert_eq!(mgr.code[127], 0xDEAD_BEEF);
        // ip wraps around
        mgr.load_blend_ucode_instruction(0xCAFE_BABEu32 as i32);
        assert_eq!(mgr.code[0], 0xCAFE_BABE);
    }
}
