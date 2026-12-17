// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! SHA-256 software fallback.

use crate::state::V128;

pub extern "C" fn hash_lower(hash_abcd: V128, hash_efgh: V128, wk: V128) -> V128 {
    sha256_hash(hash_abcd, hash_efgh, wk, true)
}

pub extern "C" fn hash_upper(hash_abcd: V128, hash_efgh: V128, wk: V128) -> V128 {
    sha256_hash(hash_abcd, hash_efgh, wk, false)
}

pub extern "C" fn sha256_schedule_part1(w0_3: V128, w4_7: V128) -> V128 {
    let mut result = V128::ZERO;

    for e in 0..=3usize {
        let elt_src = if e <= 2 { w0_3 } else { w4_7 };
        let elt_idx = if e <= 2 { e + 1 } else { 0 };
        let mut elt = elt_src.extract_u32(elt_idx);

        elt = elt.rotate_right(7) ^ elt.rotate_right(18) ^ (elt >> 3);
        elt = elt.wrapping_add(w0_3.extract_u32(e));

        result.insert_u32(e, elt);
    }

    result
}

pub extern "C" fn sha256_schedule_part2(w0_3: V128, w8_11: V128, w12_15: V128) -> V128 {
    let mut result = V128::ZERO;
    let mut t1 = w12_15.extract_u64(1);

    for e in 0..=1usize {
        let mut elt = ulong_part(t1, e);
        elt = elt.rotate_right(17) ^ elt.rotate_right(19) ^ (elt >> 10);
        elt = elt
            .wrapping_add(w0_3.extract_u32(e))
            .wrapping_add(w8_11.extract_u32(e + 1));

        result.insert_u32(e, elt);
    }

    t1 = result.extract_u64(0);

    for e in 2..=3usize {
        let mut elt = ulong_part(t1, e - 2);
        elt = elt.rotate_right(17) ^ elt.rotate_right(19) ^ (elt >> 10);

        let add_src = if e == 2 { w8_11 } else { w12_15 };
        let add_idx = if e == 2 { 3 } else { 0 };
        elt = elt
            .wrapping_add(w0_3.extract_u32(e))
            .wrapping_add(add_src.extract_u32(add_idx));

        result.insert_u32(e, elt);
    }

    result
}

// -- Internal helpers --

fn sha256_hash(mut x: V128, mut y: V128, w: V128, part1: bool) -> V128 {
    for e in 0..=3usize {
        let chs = sha_choose(y.extract_u32(0), y.extract_u32(1), y.extract_u32(2));
        let maj = sha_majority(x.extract_u32(0), x.extract_u32(1), x.extract_u32(2));

        let t1 = y
            .extract_u32(3)
            .wrapping_add(sha_hash_sigma1(y.extract_u32(0)))
            .wrapping_add(chs)
            .wrapping_add(w.extract_u32(e));

        let t2 = t1.wrapping_add(x.extract_u32(3));
        x.insert_u32(3, t2);

        let t2 = t1
            .wrapping_add(sha_hash_sigma0(x.extract_u32(0)))
            .wrapping_add(maj);
        y.insert_u32(3, t2);

        rol32_256(&mut y, &mut x);
    }

    if part1 { x } else { y }
}

fn rol32_256(y: &mut V128, x: &mut V128) {
    let ye3 = y.extract_u32(3);
    let xe3 = x.extract_u32(3);

    *y <<= 32;
    *x <<= 32;

    y.insert_u32(0, xe3);
    x.insert_u32(0, ye3);
}

const fn sha_choose(x: u32, y: u32, z: u32) -> u32 {
    ((y ^ z) & x) ^ z
}

const fn sha_majority(x: u32, y: u32, z: u32) -> u32 {
    (x & y) | ((x | y) & z)
}

const fn sha_hash_sigma0(x: u32) -> u32 {
    x.rotate_right(2) ^ x.rotate_right(13) ^ x.rotate_right(22)
}

const fn sha_hash_sigma1(x: u32) -> u32 {
    x.rotate_right(6) ^ x.rotate_right(11) ^ x.rotate_right(25)
}

const fn ulong_part(value: u64, part: usize) -> u32 {
    if part == 0 {
        (value & 0xFFFF_FFFF) as u32
    } else {
        (value >> 32) as u32
    }
}
