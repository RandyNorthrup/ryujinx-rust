// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SHA-1 software fallback.

use crate::state::V128;

pub extern "C" fn hash_choose(mut hash_abcd: V128, mut hash_e: u32, wk: V128) -> V128 {
    for e in 0..=3 {
        let t = sha_choose(
            hash_abcd.extract_u32(1),
            hash_abcd.extract_u32(2),
            hash_abcd.extract_u32(3),
        );

        hash_e = hash_e
            .wrapping_add(rol(hash_abcd.extract_u32(0), 5))
            .wrapping_add(t)
            .wrapping_add(wk.extract_u32(e));

        let t = rol(hash_abcd.extract_u32(1), 30);
        hash_abcd.insert_u32(1, t);

        rol32_160(&mut hash_e, &mut hash_abcd);
    }

    hash_abcd
}

pub const extern "C" fn fixed_rotate(hash_e: u32) -> u32 {
    rol(hash_e, 30)
}

pub extern "C" fn hash_majority(mut hash_abcd: V128, mut hash_e: u32, wk: V128) -> V128 {
    for e in 0..=3 {
        let t = sha_majority(
            hash_abcd.extract_u32(1),
            hash_abcd.extract_u32(2),
            hash_abcd.extract_u32(3),
        );

        hash_e = hash_e
            .wrapping_add(rol(hash_abcd.extract_u32(0), 5))
            .wrapping_add(t)
            .wrapping_add(wk.extract_u32(e));

        let t = rol(hash_abcd.extract_u32(1), 30);
        hash_abcd.insert_u32(1, t);

        rol32_160(&mut hash_e, &mut hash_abcd);
    }

    hash_abcd
}

pub extern "C" fn hash_parity(mut hash_abcd: V128, mut hash_e: u32, wk: V128) -> V128 {
    for e in 0..=3 {
        let t = sha_parity(
            hash_abcd.extract_u32(1),
            hash_abcd.extract_u32(2),
            hash_abcd.extract_u32(3),
        );

        hash_e = hash_e
            .wrapping_add(rol(hash_abcd.extract_u32(0), 5))
            .wrapping_add(t)
            .wrapping_add(wk.extract_u32(e));

        let t = rol(hash_abcd.extract_u32(1), 30);
        hash_abcd.insert_u32(1, t);

        rol32_160(&mut hash_e, &mut hash_abcd);
    }

    hash_abcd
}

pub extern "C" fn sha1_schedule_part1(w0_3: V128, w4_7: V128, w8_11: V128) -> V128 {
    let t2 = w4_7.extract_u64(0);
    let t1 = w0_3.extract_u64(1);

    let result = V128::from_u64(t1, t2);
    result ^ (w0_3 ^ w8_11)
}

pub extern "C" fn sha1_schedule_part2(tw0_3: V128, w12_15: V128) -> V128 {
    let t = tw0_3 ^ (w12_15 >> 32);

    let te0 = t.extract_u32(0);
    let te1 = t.extract_u32(1);
    let te2 = t.extract_u32(2);
    let te3 = t.extract_u32(3);

    V128::from_u32(
        rol(te0, 1),
        rol(te1, 1),
        rol(te2, 1),
        rol(te3, 1) ^ rol(te0, 2),
    )
}

// -- Internal helpers --

fn rol32_160(y: &mut u32, x: &mut V128) {
    let xe3 = x.extract_u32(3);
    *x <<= 32;
    x.insert_u32(0, *y);
    *y = xe3;
}

const fn sha_choose(x: u32, y: u32, z: u32) -> u32 {
    ((y ^ z) & x) ^ z
}

const fn sha_majority(x: u32, y: u32, z: u32) -> u32 {
    (x & y) | ((x | y) & z)
}

const fn sha_parity(x: u32, y: u32, z: u32) -> u32 {
    x ^ y ^ z
}

const fn rol(value: u32, count: u32) -> u32 {
    value.rotate_left(count)
}
