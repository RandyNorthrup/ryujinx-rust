// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Float-to-integer saturation helpers.

pub extern "C" fn sat_f32_to_s32(value: f32) -> i32 {
    if value.is_nan() {
        return 0;
    }
    if value >= i32::MAX as f32 {
        return i32::MAX;
    }
    if value <= i32::MIN as f32 {
        return i32::MIN;
    }
    value as i32
}

pub extern "C" fn sat_f32_to_s64(value: f32) -> i64 {
    if value.is_nan() {
        return 0;
    }
    if value >= i64::MAX as f32 {
        return i64::MAX;
    }
    if value <= i64::MIN as f32 {
        return i64::MIN;
    }
    value as i64
}

pub extern "C" fn sat_f32_to_u32(value: f32) -> u32 {
    if value.is_nan() {
        return 0;
    }
    if value >= u32::MAX as f32 {
        return u32::MAX;
    }
    if value <= u32::MIN as f32 {
        return u32::MIN;
    }
    value as u32
}

pub extern "C" fn sat_f32_to_u64(value: f32) -> u64 {
    if value.is_nan() {
        return 0;
    }
    if value >= u64::MAX as f32 {
        return u64::MAX;
    }
    if value <= u64::MIN as f32 {
        return u64::MIN;
    }
    value as u64
}

pub extern "C" fn sat_f64_to_s32(value: f64) -> i32 {
    if value.is_nan() {
        return 0;
    }
    if value >= f64::from(i32::MAX) {
        return i32::MAX;
    }
    if value <= f64::from(i32::MIN) {
        return i32::MIN;
    }
    value as i32
}

pub extern "C" fn sat_f64_to_s64(value: f64) -> i64 {
    if value.is_nan() {
        return 0;
    }
    if value >= i64::MAX as f64 {
        return i64::MAX;
    }
    if value <= i64::MIN as f64 {
        return i64::MIN;
    }
    value as i64
}

pub extern "C" fn sat_f64_to_u32(value: f64) -> u32 {
    if value.is_nan() {
        return 0;
    }
    if value >= f64::from(u32::MAX) {
        return u32::MAX;
    }
    if value <= f64::from(u32::MIN) {
        return u32::MIN;
    }
    value as u32
}

pub extern "C" fn sat_f64_to_u64(value: f64) -> u64 {
    if value.is_nan() {
        return 0;
    }
    if value >= u64::MAX as f64 {
        return u64::MAX;
    }
    if value <= u64::MIN as f64 {
        return u64::MIN;
    }
    value as u64
}
