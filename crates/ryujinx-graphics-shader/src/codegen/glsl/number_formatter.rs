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

/// Attempts to format a float as a GLSL literal.
///
/// Returns `None` for NaN or Infinity.
#[must_use]
pub fn try_format_float(value: f32) -> Option<String> {
    if value.is_nan() || value.is_infinite() {
        return None;
    }

    // Use enough precision to round-trip.
    let mut s = format!("{value:.9}");

    // Trim trailing zeros but keep at least one decimal digit.
    if let Some(dot_pos) = s.find('.') {
        let trimmed = s.trim_end_matches('0');
        // Keep at least "X.0"
        let min_len = dot_pos + 2;
        if trimmed.len() < min_len {
            s.truncate(min_len);
        } else {
            s.truncate(trimmed.len());
        }
    }

    // Ensure there is always a decimal point or exponent.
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
