// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! CRC32 / CRC32C software fallback.

const CRC32_REV_POLY: u32 = 0xedb8_8320;
const CRC32C_REV_POLY: u32 = 0x82f6_3b78;

// -- CRC32 (standard polynomial) --

pub extern "C" fn sf_crc32b(crc: u32, value: u8) -> u32 {
    crc32_byte(crc, CRC32_REV_POLY, value)
}

pub extern "C" fn sf_crc32h(crc: u32, value: u16) -> u32 {
    crc32_half(crc, CRC32_REV_POLY, value)
}

pub extern "C" fn sf_crc32w(crc: u32, value: u32) -> u32 {
    crc32_word(crc, CRC32_REV_POLY, value)
}

pub extern "C" fn sf_crc32x(crc: u32, value: u64) -> u32 {
    crc32_dword(crc, CRC32_REV_POLY, value)
}

// -- CRC32C (Castagnoli polynomial) --

pub extern "C" fn sf_crc32cb(crc: u32, value: u8) -> u32 {
    crc32_byte(crc, CRC32C_REV_POLY, value)
}

pub extern "C" fn sf_crc32ch(crc: u32, value: u16) -> u32 {
    crc32_half(crc, CRC32C_REV_POLY, value)
}

pub extern "C" fn sf_crc32cw(crc: u32, value: u32) -> u32 {
    crc32_word(crc, CRC32C_REV_POLY, value)
}

pub extern "C" fn sf_crc32cx(crc: u32, value: u64) -> u32 {
    crc32_dword(crc, CRC32C_REV_POLY, value)
}

// -- Internal helpers --

fn crc32_byte(mut crc: u32, poly: u32, val: u8) -> u32 {
    crc ^= u32::from(val);

    for _ in 0..8 {
        let mask = 0u32.wrapping_sub(crc & 1);
        crc = (crc >> 1) ^ (poly & mask);
    }

    crc
}

fn crc32_half(crc: u32, poly: u32, val: u16) -> u32 {
    let crc = crc32_byte(crc, poly, val as u8);
    crc32_byte(crc, poly, (val >> 8) as u8)
}

fn crc32_word(crc: u32, poly: u32, val: u32) -> u32 {
    let crc = crc32_byte(crc, poly, val as u8);
    let crc = crc32_byte(crc, poly, (val >> 8) as u8);
    let crc = crc32_byte(crc, poly, (val >> 16) as u8);
    crc32_byte(crc, poly, (val >> 24) as u8)
}

fn crc32_dword(crc: u32, poly: u32, val: u64) -> u32 {
    let crc = crc32_byte(crc, poly, val as u8);
    let crc = crc32_byte(crc, poly, (val >> 8) as u8);
    let crc = crc32_byte(crc, poly, (val >> 16) as u8);
    let crc = crc32_byte(crc, poly, (val >> 24) as u8);
    let crc = crc32_byte(crc, poly, (val >> 32) as u8);
    let crc = crc32_byte(crc, poly, (val >> 40) as u8);
    let crc = crc32_byte(crc, poly, (val >> 48) as u8);
    crc32_byte(crc, poly, (val >> 56) as u8)
}
