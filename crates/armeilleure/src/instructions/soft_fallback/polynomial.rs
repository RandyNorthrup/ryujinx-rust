// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Polynomial multiplication for SIMD.

use crate::state::V128;

pub extern "C" fn polynomial_mult64_128(op1: u64, op2: u64) -> V128 {
    let mut result = V128::ZERO;
    let op2_128 = V128::from_u64(op2, 0);

    for i in 0..64 {
        if ((op1 >> i) & 1) == 1 {
            result ^= op2_128 << i;
        }
    }

    result
}
