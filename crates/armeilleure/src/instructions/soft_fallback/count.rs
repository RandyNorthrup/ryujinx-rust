// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Leading-sign and leading-zero counting.

pub extern "C" fn count_leading_signs(value: u64, size: i32) -> u64 {
    let v = value ^ (value >> 1);
    let high_bit = size - 2;

    for bit in (0..=high_bit).rev() {
        if ((v >> bit) & 1) != 0 {
            return (high_bit - bit) as u64;
        }
    }

    (size - 1) as u64
}

static CLZ_NIBBLE_TBL: [u8; 16] = [4, 3, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0];

pub extern "C" fn count_leading_zeros(value: u64, size: i32) -> u64 {
    if value == 0 {
        return size as u64;
    }

    let mut nibble_idx = size;
    let mut count = 0i32;

    loop {
        nibble_idx -= 4;
        let pre_count = i32::from(CLZ_NIBBLE_TBL[((value >> nibble_idx) & 0b1111) as usize]);
        count += pre_count;

        if pre_count != 4 {
            break;
        }
    }

    count as u64
}
