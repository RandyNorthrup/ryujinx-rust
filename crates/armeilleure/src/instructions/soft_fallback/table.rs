// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! TBL / TBX (vector table lookup) software fallback.

use crate::state::V128;

pub extern "C" fn tbl1(vector: V128, bytes: i32, tb0: V128) -> V128 {
    tbl_or_tbx(V128::ZERO, vector, bytes, &[tb0])
}

pub extern "C" fn tbl2(vector: V128, bytes: i32, tb0: V128, tb1: V128) -> V128 {
    tbl_or_tbx(V128::ZERO, vector, bytes, &[tb0, tb1])
}

pub extern "C" fn tbl3(vector: V128, bytes: i32, tb0: V128, tb1: V128, tb2: V128) -> V128 {
    tbl_or_tbx(V128::ZERO, vector, bytes, &[tb0, tb1, tb2])
}

pub extern "C" fn tbl4(
    vector: V128,
    bytes: i32,
    tb0: V128,
    tb1: V128,
    tb2: V128,
    tb3: V128,
) -> V128 {
    tbl_or_tbx(V128::ZERO, vector, bytes, &[tb0, tb1, tb2, tb3])
}

pub extern "C" fn tbx1(dest: V128, vector: V128, bytes: i32, tb0: V128) -> V128 {
    tbl_or_tbx(dest, vector, bytes, &[tb0])
}

pub extern "C" fn tbx2(dest: V128, vector: V128, bytes: i32, tb0: V128, tb1: V128) -> V128 {
    tbl_or_tbx(dest, vector, bytes, &[tb0, tb1])
}

pub extern "C" fn tbx3(
    dest: V128,
    vector: V128,
    bytes: i32,
    tb0: V128,
    tb1: V128,
    tb2: V128,
) -> V128 {
    tbl_or_tbx(dest, vector, bytes, &[tb0, tb1, tb2])
}

pub extern "C" fn tbx4(
    dest: V128,
    vector: V128,
    bytes: i32,
    tb0: V128,
    tb1: V128,
    tb2: V128,
    tb3: V128,
) -> V128 {
    tbl_or_tbx(dest, vector, bytes, &[tb0, tb1, tb2, tb3])
}

fn tbl_or_tbx(dest: V128, vector: V128, bytes: i32, tables: &[V128]) -> V128 {
    let mut res = [0u8; 16];

    // Copy dest bytes into res for TBX (for TBL, dest == ZERO so this is a no-op).
    if dest != V128::ZERO {
        let dest_bytes = dest.to_bytes();
        res[..bytes as usize].copy_from_slice(&dest_bytes[..bytes as usize]);
    }

    // Build the concatenated table.
    let mut table = [0u8; 64]; // max 4 registers * 16 bytes
    let table_len = tables.len() * 16;
    for (i, tb) in tables.iter().enumerate() {
        let tb_bytes = tb.to_bytes();
        table[i * 16..(i + 1) * 16].copy_from_slice(&tb_bytes);
    }

    let v = vector.to_bytes();

    for idx in 0..bytes as usize {
        let tbl_index = v[idx] as usize;
        if tbl_index < table_len {
            res[idx] = table[tbl_index];
        }
    }

    V128::from_bytes(&res)
}
