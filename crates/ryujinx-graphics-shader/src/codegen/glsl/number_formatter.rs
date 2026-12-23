// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Numeric literal formatting for GLSL output.

#![allow(dead_code, clippy::cast_sign_loss)]

use crate::translation::aggregate_type::AggregateType;

/// Maximum absolute value formatted as decimal; larger values use hex.
const MAX_DECIMAL: i32 = 256;

/// Attempts to format `value` as a GLSL literal of `dst_type`.
///
/// Returns `None` for FP32 NaN/Infinity (cannot be represented).
#[must_use]
pub fn try_format(value: i32, dst_type: AggregateType) -> Option<String> {
    if dst_type == AggregateType::FP32 {
        try_format_float(f32::from_bits(value as u32))
    } else if dst_type == AggregateType::S32 {
        Some(format_int(value))
    } else if dst_type == AggregateType::U32 {
        #[allow(clippy::cast_sign_loss)]
        Some(format_uint(value as u32))
    } else if dst_type == AggregateType::BOOL {
        Some(if value != 0 { "true" } else { "false" }.to_owned())
    } else {
        panic!("Invalid variable type {dst_type:?}")
    }
}

/// Formats a float as a GLSL literal. Panics on NaN/Infinity.
#[must_use]
pub fn format_float(value: f32) -> String {
    try_format_float(value).expect("Failed to convert float value to string")
}

/// Attempts to format a float as a GLSL literal with exact `f32` round-trip
/// precision (including subnormals, `FLT_MIN`, and `2^-32` scaling factors).
///
/// Returns `None` for NaN or Infinity.
#[must_use]
pub fn try_format_float(value: f32) -> Option<String> {
    if value.is_nan() || value.is_infinite() {
        return None;
    }

    if value == 0.0 {
        return Some(if value.is_sign_negative() {
            "-0.0".to_owned()
        } else {
            "0.0".to_owned()
        });
    }

    let abs = value.abs();
    let mut s = if (1e-4..1e7).contains(&abs) {
        // Shortest exact round-trip decimal representation.
        format!("{value}")
    } else {
        // Shortest exact round-trip scientific notation (e.g. `1.1754944e-38`).
        format!("{value:e}")
    };

    // Ensure there is always a decimal point or exponent for valid GLSL float syntax.
    if !(s.contains('.') || s.contains('e') || s.contains('E')) {
        s.push_str(".0");
    }

    Some(s)
}

/// Formats an integer for a given destination type (S32 or U32).
///
/// # Panics
/// Panics if `dst_type` is not S32 or U32.
#[must_use]
pub fn format_int_typed(value: i32, dst_type: AggregateType) -> String {
    if dst_type == AggregateType::S32 {
        format_int(value)
    } else if dst_type == AggregateType::U32 {
        #[allow(clippy::cast_sign_loss)]
        {
            format_uint(value as u32)
        }
    } else {
        panic!("Invalid variable type {dst_type:?}")
    }
}

/// Formats a signed integer as a GLSL literal.
#[must_use]
pub fn format_int(value: i32) -> String {
    if (-MAX_DECIMAL..=MAX_DECIMAL).contains(&value) {
        value.to_string()
    } else {
        format!("0x{value:X}")
    }
}

/// Formats an unsigned integer as a GLSL literal.
#[must_use]
pub fn format_uint(value: u32) -> String {
    if value <= MAX_DECIMAL as u32 {
        format!("{value}u")
    } else {
        format!("0x{value:X}u")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_float_basic() {
        let s = format_float(1.0);
        assert!(s.contains('.'), "should have decimal point: {s}");
    }

    #[test]
    fn format_float_nan_returns_none() {
        assert!(try_format_float(f32::NAN).is_none());
    }

    #[test]
    fn format_float_exact_round_trip() {
        let cases = [
            0.0_f32,
            -0.0_f32,
            1.0_f32,
            -1.0_f32,
            f32::from_bits(0x0080_0000), // FLT_MIN (1.1754944e-38)
            f32::from_bits(0x2F80_0000), // 2^-32 (2.3283064e-10)
            f32::from_bits(0x0000_0001), // smallest positive subnormal
            1e-12_f32,
            1e20_f32,
            f32::MAX,
            f32::MIN,
        ];
        for v in cases {
            let s = format_float(v);
            assert!(
                s.contains('.') || s.contains('e') || s.contains('E'),
                "GLSL float literal missing '.' or 'e': {s}"
            );
            let parsed: f32 = s.parse().expect("valid float literal");
            assert_eq!(
                parsed.to_bits(),
                v.to_bits(),
                "round-trip mismatch for {v:?} -> {s:?} -> {parsed:?}"
            );
        }
    }

    #[test]
    fn format_int_small() {
        assert_eq!(format_int(42), "42");
        assert_eq!(format_int(-100), "-100");
    }

    #[test]
    fn format_int_large_hex() {
        let s = format_int(0x1000);
        assert!(s.starts_with("0x"), "large int should be hex: {s}");
    }

    #[test]
    fn format_uint_small() {
        assert_eq!(format_uint(10), "10u");
    }

    #[test]
    fn format_uint_large() {
        let s = format_uint(0xFFFF);
        assert!(s.starts_with("0x") && s.ends_with('u'), "large uint: {s}");
    }
}
