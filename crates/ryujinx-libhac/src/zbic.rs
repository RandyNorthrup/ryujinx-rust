// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Clean-room `ZBIC` (Zstandard + Binary Interpolative Coding) decompressor
//! for Switch 2 / HOS 22.0.0+ compressed NSO segments.
//!
//! Starting with Horizon OS 22.0.0 / Switch 2 (`Ounce`), NSO executables may
//! set header flag bit 7 (`0x80`) and compress `.text`/`.rodata`/`.data`
//! segments using Nintendo's `ZBIC` Zstandard variant:
//! - Frame magic is `0x4349_425A` (`b"ZBIC"`) instead of standard Zstandard
//!   `0xFD2F_B528`.
//! - Every FSE normalized-count table header (`FSE_readNCount` in Huffman
//!   weight tables and sequence `LL`/`OF`/`ML` tables) is encoded with Binary
//!   Interpolative Coding (BIC) rather than RFC 8878's bit-packed `NCount`.
//!
//! All other Zstandard frame, block, literal, and sequence structures match
//! RFC 8878 bit-for-bit. This module transcodes `ZBIC` frames into standard
//! RFC 8878 Zstandard frames in pure safe Rust and delegates final
//! decompression to `zstd`.
//!
//! Algorithm derived from the BSD-3-Clause `hexkyz/zstd` (`zbic`) reference
//! and RFC 8878.

/// Little-endian magic bytes for a `ZBIC` frame (`0x4349_425A`).
pub const ZBIC_MAGIC: [u8; 4] = *b"ZBIC";
/// Little-endian magic bytes for a standard RFC 8878 Zstandard frame (`0xFD2F_B528`).
const ZSTD_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];
/// Mask and prefix for RFC 8878 skippable frames (`0x184D_2A50..=0x184D_2A5F`).
const SKIPPABLE_MAGIC_MASK: u32 = 0xFFFF_FFF0;
const SKIPPABLE_MAGIC_PREFIX: u32 = 0x184D_2A50;

/// An LZ4 block expands to less than this many times its compressed size.
pub(crate) const LZ4_MAX_RATIO: usize = 255;

/// Maximum symbol value for FSE-compressed Huffman weights.
const HUF_MAX_WEIGHT_SV: u32 = 12;
/// Maximum symbol values for sequence Literal-Length, Offset, and Match-Length FSE tables.
const SEQ_MAX_LL_SV: u32 = 35;
const SEQ_MAX_OF_SV: u32 = 31;
const SEQ_MAX_ML_SV: u32 = 52;

/// Errors returned while transcoding or decompressing a `ZBIC` stream.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ZbicError {
    /// Input ended unexpectedly.
    #[error("ZBIC stream is truncated")]
    Truncated,
    /// Frame magic is neither `ZBIC`, standard Zstandard, nor a skippable frame.
    #[error("invalid ZBIC/Zstd frame magic")]
    BadMagic,
    /// A frame header, block header, literals header, or BIC entropy table is malformed.
    #[error("corrupt ZBIC stream: {0}")]
    Corrupt(&'static str),
    /// Standard Zstandard decompression of the transcoded stream failed.
    #[error("Zstandard decompression failed after ZBIC transcode")]
    DecompressFailed,
}

/// Precomputed `(middle, first, last)` binary-interpolative subdivision table
/// (`0x100` triples = `0x300` entries) used by `FSE_readNCount_bic`.
#[rustfmt::skip]
const BIC_TABLE: [u16; 0x300] = [
    0x80, 0x0, 0x100, 0xC0, 0x80, 0x100, 0xE0, 0xC0,
    0x100, 0xF0, 0xE0, 0x100, 0xF8, 0xF0, 0x100, 0xFC,
    0xF8, 0x100, 0xFE, 0xFC, 0x100, 0xFF, 0xFE, 0x100,
    0xFD, 0xFC, 0xFE, 0xFA, 0xF8, 0xFC, 0xFB, 0xFA,
    0xFC, 0xF9, 0xF8, 0xFA, 0xF4, 0xF0, 0xF8, 0xF6,
    0xF4, 0xF8, 0xF7, 0xF6, 0xF8, 0xF5, 0xF4, 0xF6,
    0xF2, 0xF0, 0xF4, 0xF3, 0xF2, 0xF4, 0xF1, 0xF0,
    0xF2, 0xE8, 0xE0, 0xF0, 0xEC, 0xE8, 0xF0, 0xEE,
    0xEC, 0xF0, 0xEF, 0xEE, 0xF0, 0xED, 0xEC, 0xEE,
    0xEA, 0xE8, 0xEC, 0xEB, 0xEA, 0xEC, 0xE9, 0xE8,
    0xEA, 0xE4, 0xE0, 0xE8, 0xE6, 0xE4, 0xE8, 0xE7,
    0xE6, 0xE8, 0xE5, 0xE4, 0xE6, 0xE2, 0xE0, 0xE4,
    0xE3, 0xE2, 0xE4, 0xE1, 0xE0, 0xE2, 0xD0, 0xC0,
    0xE0, 0xD8, 0xD0, 0xE0, 0xDC, 0xD8, 0xE0, 0xDE,
    0xDC, 0xE0, 0xDF, 0xDE, 0xE0, 0xDD, 0xDC, 0xDE,
    0xDA, 0xD8, 0xDC, 0xDB, 0xDA, 0xDC, 0xD9, 0xD8,
    0xDA, 0xD4, 0xD0, 0xD8, 0xD6, 0xD4, 0xD8, 0xD7,
    0xD6, 0xD8, 0xD5, 0xD4, 0xD6, 0xD2, 0xD0, 0xD4,
    0xD3, 0xD2, 0xD4, 0xD1, 0xD0, 0xD2, 0xC8, 0xC0,
    0xD0, 0xCC, 0xC8, 0xD0, 0xCE, 0xCC, 0xD0, 0xCF,
    0xCE, 0xD0, 0xCD, 0xCC, 0xCE, 0xCA, 0xC8, 0xCC,
    0xCB, 0xCA, 0xCC, 0xC9, 0xC8, 0xCA, 0xC4, 0xC0,
    0xC8, 0xC6, 0xC4, 0xC8, 0xC7, 0xC6, 0xC8, 0xC5,
    0xC4, 0xC6, 0xC2, 0xC0, 0xC4, 0xC3, 0xC2, 0xC4,
    0xC1, 0xC0, 0xC2, 0xA0, 0x80, 0xC0, 0xB0, 0xA0,
    0xC0, 0xB8, 0xB0, 0xC0, 0xBC, 0xB8, 0xC0, 0xBE,
    0xBC, 0xC0, 0xBF, 0xBE, 0xC0, 0xBD, 0xBC, 0xBE,
    0xBA, 0xB8, 0xBC, 0xBB, 0xBA, 0xBC, 0xB9, 0xB8,
    0xBA, 0xB4, 0xB0, 0xB8, 0xB6, 0xB4, 0xB8, 0xB7,
    0xB6, 0xB8, 0xB5, 0xB4, 0xB6, 0xB2, 0xB0, 0xB4,
    0xB3, 0xB2, 0xB4, 0xB1, 0xB0, 0xB2, 0xA8, 0xA0,
    0xB0, 0xAC, 0xA8, 0xB0, 0xAE, 0xAC, 0xB0, 0xAF,
    0xAE, 0xB0, 0xAD, 0xAC, 0xAE, 0xAA, 0xA8, 0xAC,
    0xAB, 0xAA, 0xAC, 0xA9, 0xA8, 0xAA, 0xA4, 0xA0,
    0xA8, 0xA6, 0xA4, 0xA8, 0xA7, 0xA6, 0xA8, 0xA5,
    0xA4, 0xA6, 0xA2, 0xA0, 0xA4, 0xA3, 0xA2, 0xA4,
    0xA1, 0xA0, 0xA2, 0x90, 0x80, 0xA0, 0x98, 0x90,
    0xA0, 0x9C, 0x98, 0xA0, 0x9E, 0x9C, 0xA0, 0x9F,
    0x9E, 0xA0, 0x9D, 0x9C, 0x9E, 0x9A, 0x98, 0x9C,
    0x9B, 0x9A, 0x9C, 0x99, 0x98, 0x9A, 0x94, 0x90,
    0x98, 0x96, 0x94, 0x98, 0x97, 0x96, 0x98, 0x95,
    0x94, 0x96, 0x92, 0x90, 0x94, 0x93, 0x92, 0x94,
    0x91, 0x90, 0x92, 0x88, 0x80, 0x90, 0x8C, 0x88,
    0x90, 0x8E, 0x8C, 0x90, 0x8F, 0x8E, 0x90, 0x8D,
    0x8C, 0x8E, 0x8A, 0x88, 0x8C, 0x8B, 0x8A, 0x8C,
    0x89, 0x88, 0x8A, 0x84, 0x80, 0x88, 0x86, 0x84,
    0x88, 0x87, 0x86, 0x88, 0x85, 0x84, 0x86, 0x82,
    0x80, 0x84, 0x83, 0x82, 0x84, 0x81, 0x80, 0x82,
    0x40, 0x0, 0x80, 0x60, 0x40, 0x80, 0x70, 0x60,
    0x80, 0x78, 0x70, 0x80, 0x7C, 0x78, 0x80, 0x7E,
    0x7C, 0x80, 0x7F, 0x7E, 0x80, 0x7D, 0x7C, 0x7E,
    0x7A, 0x78, 0x7C, 0x7B, 0x7A, 0x7C, 0x79, 0x78,
    0x7A, 0x74, 0x70, 0x78, 0x76, 0x74, 0x78, 0x77,
    0x76, 0x78, 0x75, 0x74, 0x76, 0x72, 0x70, 0x74,
    0x73, 0x72, 0x74, 0x71, 0x70, 0x72, 0x68, 0x60,
    0x70, 0x6C, 0x68, 0x70, 0x6E, 0x6C, 0x70, 0x6F,
    0x6E, 0x70, 0x6D, 0x6C, 0x6E, 0x6A, 0x68, 0x6C,
    0x6B, 0x6A, 0x6C, 0x69, 0x68, 0x6A, 0x64, 0x60,
    0x68, 0x66, 0x64, 0x68, 0x67, 0x66, 0x68, 0x65,
    0x64, 0x66, 0x62, 0x60, 0x64, 0x63, 0x62, 0x64,
    0x61, 0x60, 0x62, 0x50, 0x40, 0x60, 0x58, 0x50,
    0x60, 0x5C, 0x58, 0x60, 0x5E, 0x5C, 0x60, 0x5F,
    0x5E, 0x60, 0x5D, 0x5C, 0x5E, 0x5A, 0x58, 0x5C,
    0x5B, 0x5A, 0x5C, 0x59, 0x58, 0x5A, 0x54, 0x50,
    0x58, 0x56, 0x54, 0x58, 0x57, 0x56, 0x58, 0x55,
    0x54, 0x56, 0x52, 0x50, 0x54, 0x53, 0x52, 0x54,
    0x51, 0x50, 0x52, 0x48, 0x40, 0x50, 0x4C, 0x48,
    0x50, 0x4E, 0x4C, 0x50, 0x4F, 0x4E, 0x50, 0x4D,
    0x4C, 0x4E, 0x4A, 0x48, 0x4C, 0x4B, 0x4A, 0x4C,
    0x49, 0x48, 0x4A, 0x44, 0x40, 0x48, 0x46, 0x44,
    0x48, 0x47, 0x46, 0x48, 0x45, 0x44, 0x46, 0x42,
    0x40, 0x44, 0x43, 0x42, 0x44, 0x41, 0x40, 0x42,
    0x20, 0x0, 0x40, 0x30, 0x20, 0x40, 0x38, 0x30,
    0x40, 0x3C, 0x38, 0x40, 0x3E, 0x3C, 0x40, 0x3F,
    0x3E, 0x40, 0x3D, 0x3C, 0x3E, 0x3A, 0x38, 0x3C,
    0x3B, 0x3A, 0x3C, 0x39, 0x38, 0x3A, 0x34, 0x30,
    0x38, 0x36, 0x34, 0x38, 0x37, 0x36, 0x38, 0x35,
    0x34, 0x36, 0x32, 0x30, 0x34, 0x33, 0x32, 0x34,
    0x31, 0x30, 0x32, 0x28, 0x20, 0x30, 0x2C, 0x28,
    0x30, 0x2E, 0x2C, 0x30, 0x2F, 0x2E, 0x30, 0x2D,
    0x2C, 0x2E, 0x2A, 0x28, 0x2C, 0x2B, 0x2A, 0x2C,
    0x29, 0x28, 0x2A, 0x24, 0x20, 0x28, 0x26, 0x24,
    0x28, 0x27, 0x26, 0x28, 0x25, 0x24, 0x26, 0x22,
    0x20, 0x24, 0x23, 0x22, 0x24, 0x21, 0x20, 0x22,
    0x10, 0x0, 0x20, 0x18, 0x10, 0x20, 0x1C, 0x18,
    0x20, 0x1E, 0x1C, 0x20, 0x1F, 0x1E, 0x20, 0x1D,
    0x1C, 0x1E, 0x1A, 0x18, 0x1C, 0x1B, 0x1A, 0x1C,
    0x19, 0x18, 0x1A, 0x14, 0x10, 0x18, 0x16, 0x14,
    0x18, 0x17, 0x16, 0x18, 0x15, 0x14, 0x16, 0x12,
    0x10, 0x14, 0x13, 0x12, 0x14, 0x11, 0x10, 0x12,
    0x8, 0x0, 0x10, 0xC, 0x8, 0x10, 0xE, 0xC,
    0x10, 0xF, 0xE, 0x10, 0xD, 0xC, 0xE, 0xA,
    0x8, 0xC, 0xB, 0xA, 0xC, 0x9, 0x8, 0xA,
    0x4, 0x0, 0x8, 0x6, 0x4, 0x8, 0x7, 0x6,
    0x8, 0x5, 0x4, 0x6, 0x2, 0x0, 0x4, 0x3,
    0x2, 0x4, 0x1, 0x0, 0x2, 0x0, 0x0, 0x1,
];

/// Returns `true` if `data` starts with the 4-byte `ZBIC` frame magic.
#[must_use]
pub fn is_zbic(data: &[u8]) -> bool {
    data.len() >= 4 && data[..4] == ZBIC_MAGIC
}

/// Refills the backwards-read 40-bit arithmetic state used by `FSE_readNCount_bic`.
#[inline]
fn bic_refill(mut state: u64, ip: &[u8], raw_data_size: &mut usize) -> u64 {
    while *raw_data_size > 0 && (state >> 32) < 0x100 {
        state = (state << 8) | u64::from(ip[*raw_data_size]);
        *raw_data_size -= 1;
    }
    state
}

/// Decoded FSE probability distribution table.
struct FseNCount {
    counts: [i16; 256],
    max_sv: u32,
    table_log: u32,
    bytes_read: usize,
}

/// Decodes a BIC-encoded FSE normalized-count table header (`FSE_readNCount_bic`).
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn fse_read_ncount_bic(src: &[u8], max_sv_limit: u32) -> Result<FseNCount, ZbicError> {
    if src.is_empty() {
        return Err(ZbicError::Corrupt("empty BIC FSE header"));
    }
    let first = src[0];
    let mut raw_data_size = usize::from(first & 0x7F);
    let use_low_prob = u32::from(first >> 7);
    let data_size = raw_data_size + 1;
    if data_size > src.len() {
        return Err(ZbicError::Truncated);
    }

    let state = bic_refill(0, src, &mut raw_data_size);
    let j = (state % 0x34) as u32;
    let encoded_char_table = bic_refill(state / 0x34, src, &mut raw_data_size);

    let char_num = j + 1;
    if char_num > max_sv_limit {
        return Err(ZbicError::Corrupt("BIC max symbol exceeds limit"));
    }

    let k = (encoded_char_table & 0x7) as u32;
    let char_table = bic_refill(encoded_char_table >> 3, src, &mut raw_data_size);

    let table_log = k + 5;
    let mut remaining = 1u32 << table_log;
    let rem_u64 = u64::from(remaining);
    let mut l = bic_refill(char_table / rem_u64, src, &mut raw_data_size);

    let mod_rem = (char_table % rem_u64) as u32;
    let char_last = if use_low_prob != 0 {
        char_num + mod_rem + 2
    } else {
        mod_rem + 1
    };

    // Strict next power of 2 greater than `char_num`.
    let char_num_next_pow2 = (char_num + 1).next_power_of_two();
    if char_num_next_pow2 > 0xFF {
        return Err(ZbicError::Corrupt("BIC symbol power-of-two overflow"));
    }

    let mut bic_counter = [0u32; 257];
    bic_counter[char_num_next_pow2 as usize] = char_last;

    for bic_count in 0..char_num_next_pow2 {
        let tbl_off = 3 * (bic_count as usize + 0x100 - char_num_next_pow2 as usize);
        let bt_mid = usize::from(BIC_TABLE[tbl_off]);
        let idx_first = usize::from(BIC_TABLE[tbl_off + 1]);
        let idx_last = usize::from(BIC_TABLE[tbl_off + 2]);
        let val_first = bic_counter[idx_first];
        let val_last = bic_counter[idx_last];

        if val_first == val_last {
            for slot in &mut bic_counter[(idx_first + 1)..idx_last] {
                *slot = val_first;
            }
        } else {
            if val_last < val_first {
                return Err(ZbicError::Corrupt("BIC cumulative table non-monotonic"));
            }
            let span = u64::from(val_last - val_first + 1);
            let l_next = l / span;
            let l_entry = (l % span) as u32;
            l = bic_refill(l_next, src, &mut raw_data_size);
            bic_counter[bt_mid] = l_entry + val_first;
        }
    }

    let mut counts = [0i16; 256];
    let mut acc_count: i32 = 0;
    for (idx, dst) in counts.iter_mut().take((char_num + 1) as usize).enumerate() {
        let bc_count = i32::from(bic_counter[idx + 1] as i16);
        let count_dist = bc_count - acc_count;
        let count = count_dist - use_low_prob as i32;
        acc_count += count_dist;
        *dst = count as i16;
        let weight = count.unsigned_abs();
        remaining = remaining
            .checked_sub(weight)
            .ok_or(ZbicError::Corrupt("BIC symbol weights exceed table size"))?;
    }

    if remaining != 0 || raw_data_size != 0 {
        return Err(ZbicError::Corrupt("BIC FSE table checksum mismatch"));
    }

    Ok(FseNCount {
        counts,
        max_sv: char_num,
        table_log,
        bytes_read: data_size,
    })
}

/// Encodes an FSE normalized-count table in standard RFC 8878 §4.1.1 bit format.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn fse_write_ncount_normal(counts: &[i16], max_sv: u32, table_log: u32, out: &mut Vec<u8>) {
    let mut bit_stream: u64 = u64::from(table_log - 5);
    let mut bit_count: u32 = 4;

    let mut remaining: i32 = (1i32 << table_log) + 1;
    let mut threshold: i32 = 1i32 << table_log;
    let mut nb_bits: u32 = table_log + 1;

    let mut charnum: usize = 0;
    let max_idx = max_sv as usize;
    let mut previous_is_zero = false;

    while remaining > 1 && charnum <= max_idx {
        if previous_is_zero {
            let start = charnum;
            while charnum <= max_idx && counts[charnum] == 0 {
                charnum += 1;
            }
            let mut repeat = charnum - start;
            while repeat >= 3 {
                bit_stream |= 3u64 << bit_count;
                bit_count += 2;
                repeat -= 3;
                while bit_count >= 16 {
                    out.extend_from_slice(&(bit_stream as u16).to_le_bytes());
                    bit_stream >>= 16;
                    bit_count -= 16;
                }
            }
            bit_stream |= (repeat as u64) << bit_count;
            bit_count += 2;
            while bit_count >= 16 {
                out.extend_from_slice(&(bit_stream as u16).to_le_bytes());
                bit_stream >>= 16;
                bit_count -= 16;
            }
            if charnum > max_idx {
                break;
            }
        }

        let count = i32::from(counts[charnum]);
        charnum += 1;

        let max_val = (2 * threshold - 1) - remaining;
        remaining -= count.abs();
        let mut value = count + 1;
        if value >= threshold {
            value += max_val;
        }
        let bits = if value < max_val {
            nb_bits - 1
        } else {
            nb_bits
        };
        bit_stream |= u64::from(u32::from_ne_bytes(value.to_ne_bytes())) << bit_count;
        bit_count += bits;

        previous_is_zero = count == 0;
        while remaining < threshold {
            nb_bits -= 1;
            threshold >>= 1;
        }

        while bit_count >= 16 {
            out.extend_from_slice(&(bit_stream as u16).to_le_bytes());
            bit_stream >>= 16;
            bit_count -= 16;
        }
    }

    let trailing_bytes = (bit_count as usize).div_ceil(8);
    let le = bit_stream.to_le_bytes();
    out.extend_from_slice(&le[..trailing_bytes]);
}

/// Decodes FSE-compressed Huffman weights (`src[..]` = raw reverse bitstream)
/// using a decoded `FseNCount` table into raw 4-bit weights (RFC 8878 §4.2.1.2).
/// Used as a lossless fallback if a transcoded Huffman weights FSE stream ever
/// grows to `>= 128` bytes (since RFC 8878 reserves `headerByte >= 128` for
/// direct 4-bit weights).
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn decode_fse_huffman_weights(nc: &FseNCount, bitstream: &[u8]) -> Result<Vec<u8>, ZbicError> {
    if bitstream.is_empty() {
        return Err(ZbicError::Corrupt("empty Huffman FSE weight bitstream"));
    }
    let table_size = 1usize << nc.table_log;
    let table_mask = table_size - 1;
    let step = (table_size >> 1) + (table_size >> 3) + 3;

    let mut symbols = vec![0u8; table_size];
    let mut next_state_base = [0u16; 16];
    let mut high_threshold = table_size;

    // 1. Place low-probability (`-1`) symbols at the end of the table.
    for s in 0..=(nc.max_sv as usize) {
        if nc.counts[s] == -1 {
            high_threshold = high_threshold
                .checked_sub(1)
                .ok_or(ZbicError::Corrupt("FSE low-prob overflow"))?;
            symbols[high_threshold] = s as u8;
            next_state_base[s] = 1;
        } else {
            next_state_base[s] = nc.counts[s] as u16;
        }
    }

    // 2. Spread remaining symbols using the RFC 8878 step formula.
    let mut pos = 0usize;
    for (s, &c) in nc.counts.iter().enumerate().take(nc.max_sv as usize + 1) {
        if c <= 0 {
            continue;
        }
        for _ in 0..c {
            symbols[pos] = s as u8;
            pos = (pos + step) & table_mask;
            while pos >= high_threshold {
                pos = (pos + step) & table_mask;
            }
        }
    }
    if pos != 0 {
        return Err(ZbicError::Corrupt("FSE spread did not wrap to 0"));
    }

    // 3. Build decoding entries `(symbol, nb_bits, baseline)`.
    let mut nb_bits_tbl = vec![0u8; table_size];
    let mut baseline_tbl = vec![0u16; table_size];
    for i in 0..table_size {
        let sym = usize::from(symbols[i]);
        let next_s = usize::from(next_state_base[sym]);
        next_state_base[sym] = next_state_base[sym].wrapping_add(1);
        let nb = nc.table_log - (next_s.ilog2());
        nb_bits_tbl[i] = nb as u8;
        baseline_tbl[i] = ((next_s << nb) - table_size) as u16;
    }

    // 4. Reverse-bitstream reader (MSB-first after highest set sentinel bit).
    let last_byte = *bitstream
        .last()
        .ok_or(ZbicError::Corrupt("empty bitstream"))?;
    if last_byte == 0 {
        return Err(ZbicError::Corrupt("missing FSE sentinel bit"));
    }
    let sentinel_bit = 7 - last_byte.leading_zeros() as usize;
    let mut bits_left = (bitstream.len() - 1) * 8 + sentinel_bit;

    let read_bits = |n: usize, bits_left: &mut usize| -> u32 {
        if n == 0 {
            return 0;
        }
        let mut out = 0u32;
        for _ in 0..n {
            if *bits_left == 0 {
                out <<= 1;
            } else {
                *bits_left -= 1;
                let byte = bitstream[*bits_left / 8];
                let bit = (byte >> (*bits_left % 8)) & 1;
                out = (out << 1) | u32::from(bit);
            }
        }
        out
    };

    let tl = nc.table_log as usize;
    if bits_left < tl * 2 {
        return Err(ZbicError::Corrupt("truncated Huffman FSE initial states"));
    }
    let mut state1 = read_bits(tl, &mut bits_left) as usize;
    let mut state2 = read_bits(tl, &mut bits_left) as usize;

    let mut weights = Vec::with_capacity(256);
    loop {
        if weights.len() >= 255 {
            return Err(ZbicError::Corrupt("too many Huffman weights"));
        }
        weights.push(symbols[state1]);
        let nb1 = usize::from(nb_bits_tbl[state1]);
        if bits_left < nb1 {
            weights.push(symbols[state2]);
            break;
        }
        state1 = usize::from(baseline_tbl[state1]) + read_bits(nb1, &mut bits_left) as usize;

        if weights.len() >= 255 {
            return Err(ZbicError::Corrupt("too many Huffman weights"));
        }
        weights.push(symbols[state2]);
        let nb2 = usize::from(nb_bits_tbl[state2]);
        if bits_left < nb2 {
            weights.push(symbols[state1]);
            break;
        }
        state2 = usize::from(baseline_tbl[state2]) + read_bits(nb2, &mut bits_left) as usize;
    }

    Ok(weights)
}

/// Encodes a Compressed or Treeless literals section header into `out`.
#[allow(clippy::cast_possible_truncation)]
fn write_compressed_literals_header(
    lit_type: u8,
    single_stream: bool,
    regen_size: usize,
    comp_size: usize,
    out: &mut Vec<u8>,
) -> Result<(), ZbicError> {
    if single_stream {
        if regen_size > 0x3FF || comp_size > 0x3FF {
            return Err(ZbicError::Corrupt(
                "single-stream compressed literals exceed 10-bit size field",
            ));
        }
        let packed = u32::from(lit_type) | ((regen_size as u32) << 4) | ((comp_size as u32) << 14);
        out.extend_from_slice(&packed.to_le_bytes()[..3]);
        return Ok(());
    }

    if regen_size <= 0x3FF && comp_size <= 0x3FF {
        let packed = u32::from(lit_type)
            | (1u32 << 2)
            | ((regen_size as u32) << 4)
            | ((comp_size as u32) << 14);
        out.extend_from_slice(&packed.to_le_bytes()[..3]);
    } else if regen_size <= 0x3FFF && comp_size <= 0x3FFF {
        let packed = u32::from(lit_type)
            | (2u32 << 2)
            | ((regen_size as u32) << 4)
            | ((comp_size as u32) << 18);
        out.extend_from_slice(&packed.to_le_bytes());
    } else if regen_size <= 0x3_FFFF && comp_size <= 0x3_FFFF {
        let packed = u64::from(lit_type)
            | (3u64 << 2)
            | ((regen_size as u64) << 4)
            | ((comp_size as u64) << 22);
        out.extend_from_slice(&packed.to_le_bytes()[..5]);
    } else {
        return Err(ZbicError::Corrupt("compressed literals size overflow"));
    }
    Ok(())
}

/// Transcodes a single RFC 8878 Compressed Block payload from `ZBIC` to standard Zstd.
#[allow(clippy::too_many_lines)]
fn transcode_compressed_block(block: &[u8], out: &mut Vec<u8>) -> Result<(), ZbicError> {
    if block.is_empty() {
        return Err(ZbicError::Truncated);
    }

    // 1. Literals Section.
    let b0 = block[0];
    let lit_type = b0 & 0x03;
    let size_format = (b0 >> 2) & 0x03;

    let pos: usize = match lit_type {
        // Raw (0) or RLE (1): unchanged verbatim.
        0 | 1 => {
            let (hdr_len, regen_size) = match size_format {
                0 | 2 => (1usize, usize::from(b0 >> 3)),
                1 => {
                    if block.len() < 2 {
                        return Err(ZbicError::Truncated);
                    }
                    (2, usize::from(b0 >> 4) | (usize::from(block[1]) << 4))
                }
                _ => {
                    if block.len() < 3 {
                        return Err(ZbicError::Truncated);
                    }
                    (
                        3,
                        usize::from(b0 >> 4)
                            | (usize::from(block[1]) << 4)
                            | (usize::from(block[2]) << 12),
                    )
                }
            };
            let data_len = if lit_type == 0 { regen_size } else { 1 };
            let end = hdr_len.checked_add(data_len).ok_or(ZbicError::Truncated)?;
            let slice = block.get(..end).ok_or(ZbicError::Truncated)?;
            out.extend_from_slice(slice);
            end
        }
        // Compressed (2) or Treeless (3).
        2 | 3 => {
            let (hdr_len, single_stream, regen_size, comp_size) = match size_format {
                0 | 1 => {
                    if block.len() < 3 {
                        return Err(ZbicError::Truncated);
                    }
                    let v = u32::from(block[0])
                        | (u32::from(block[1]) << 8)
                        | (u32::from(block[2]) << 16);
                    let shifted = v >> 4;
                    (
                        3usize,
                        size_format == 0,
                        (shifted & 0x3FF) as usize,
                        ((shifted >> 10) & 0x3FF) as usize,
                    )
                }
                2 => {
                    if block.len() < 4 {
                        return Err(ZbicError::Truncated);
                    }
                    let v = u32::from_le_bytes([block[0], block[1], block[2], block[3]]) >> 4;
                    (
                        4usize,
                        false,
                        (v & 0x3FFF) as usize,
                        ((v >> 14) & 0x3FFF) as usize,
                    )
                }
                _ => {
                    if block.len() < 5 {
                        return Err(ZbicError::Truncated);
                    }
                    let v = (u64::from(block[0])
                        | (u64::from(block[1]) << 8)
                        | (u64::from(block[2]) << 16)
                        | (u64::from(block[3]) << 24)
                        | (u64::from(block[4]) << 32))
                        >> 4;
                    (
                        5usize,
                        false,
                        (v & 0x3_FFFF) as usize,
                        ((v >> 18) & 0x3_FFFF) as usize,
                    )
                }
            };
            let lit_end = hdr_len.checked_add(comp_size).ok_or(ZbicError::Truncated)?;
            let payload = block.get(hdr_len..lit_end).ok_or(ZbicError::Truncated)?;

            if lit_type == 3 {
                // Treeless: reuses prior Huffman tree, no tree header to transcode.
                out.extend_from_slice(&block[..lit_end]);
            } else {
                // Compressed: payload begins with Huffman Tree Description.
                let huf_hdr = *payload.first().ok_or(ZbicError::Truncated)?;
                if huf_hdr >= 128 {
                    // Direct 4-bit weights: identical in ZBIC and standard Zstd.
                    out.extend_from_slice(&block[..lit_end]);
                } else {
                    let fse_len = usize::from(huf_hdr);
                    let fse_slice = payload.get(1..1 + fse_len).ok_or(ZbicError::Truncated)?;
                    let rest_streams = &payload[1 + fse_len..];

                    let nc = fse_read_ncount_bic(fse_slice, HUF_MAX_WEIGHT_SV)?;
                    let mut std_nc = Vec::with_capacity(32);
                    fse_write_ncount_normal(&nc.counts, nc.max_sv, nc.table_log, &mut std_nc);

                    let fse_bitstream = &fse_slice[nc.bytes_read..];
                    let new_fse_len = std_nc.len() + fse_bitstream.len();

                    if new_fse_len < 128 {
                        let new_comp_size = 1 + new_fse_len + rest_streams.len();
                        write_compressed_literals_header(
                            lit_type,
                            single_stream,
                            regen_size,
                            new_comp_size,
                            out,
                        )?;
                        #[allow(clippy::cast_possible_truncation)]
                        out.push(new_fse_len as u8);
                        out.extend_from_slice(&std_nc);
                        out.extend_from_slice(fse_bitstream);
                    } else {
                        // Lossless direct 4-bit weight fallback (`headerByte = 127 + num_weights`).
                        let weights = decode_fse_huffman_weights(&nc, fse_bitstream)?;
                        if weights.is_empty() || weights.len() > 128 {
                            return Err(ZbicError::Corrupt("invalid decoded Huffman weight count"));
                        }
                        let raw_bytes = weights.len().div_ceil(2);
                        let new_comp_size = 1 + raw_bytes + rest_streams.len();
                        write_compressed_literals_header(
                            lit_type,
                            single_stream,
                            regen_size,
                            new_comp_size,
                            out,
                        )?;
                        #[allow(clippy::cast_possible_truncation)]
                        out.push((127 + weights.len()) as u8);
                        for pair in weights.chunks(2) {
                            let hi = pair[0] & 0x0F;
                            let lo = pair.get(1).copied().unwrap_or(0) & 0x0F;
                            out.push((hi << 4) | lo);
                        }
                    }
                    out.extend_from_slice(rest_streams);
                }
            }
            lit_end
        }
        _ => unreachable!(),
    };

    // 2. Sequences Section.
    let seq = block.get(pos..).ok_or(ZbicError::Truncated)?;
    let s0 = *seq.first().ok_or(ZbicError::Truncated)?;
    let (num_seq, mut seq_pos) = if s0 == 0 {
        (0usize, 1usize)
    } else if s0 < 128 {
        (usize::from(s0), 1usize)
    } else if s0 < 255 {
        let s1 = *seq.get(1).ok_or(ZbicError::Truncated)?;
        (((usize::from(s0) - 128) << 8) + usize::from(s1), 2usize)
    } else {
        let s1 = *seq.get(1).ok_or(ZbicError::Truncated)?;
        let s2 = *seq.get(2).ok_or(ZbicError::Truncated)?;
        (usize::from(s1) + (usize::from(s2) << 8) + 0x7F00, 3usize)
    };
    out.extend_from_slice(&seq[..seq_pos]);

    if num_seq == 0 {
        if seq_pos != seq.len() {
            out.extend_from_slice(&seq[seq_pos..]);
        }
        return Ok(());
    }

    let modes = *seq.get(seq_pos).ok_or(ZbicError::Truncated)?;
    seq_pos += 1;
    out.push(modes);

    let mode_specs = [
        ((modes >> 6) & 0x03, SEQ_MAX_LL_SV),
        ((modes >> 4) & 0x03, SEQ_MAX_OF_SV),
        ((modes >> 2) & 0x03, SEQ_MAX_ML_SV),
    ];

    for (mode, max_sv_limit) in mode_specs {
        match mode {
            // Predefined (0) or Repeat (3): no table bytes follow.
            0 | 3 => {}
            // RLE (1): single symbol byte.
            1 => {
                let sym = *seq.get(seq_pos).ok_or(ZbicError::Truncated)?;
                seq_pos += 1;
                out.push(sym);
            }
            // FSE_Compressed (2): BIC-encoded NCount -> standard RFC 8878 NCount.
            2 => {
                let rem = seq.get(seq_pos..).ok_or(ZbicError::Truncated)?;
                let nc = fse_read_ncount_bic(rem, max_sv_limit)?;
                fse_write_ncount_normal(&nc.counts, nc.max_sv, nc.table_log, out);
                seq_pos += nc.bytes_read;
            }
            _ => unreachable!(),
        }
    }

    // Copy remaining sequence bitstream verbatim.
    let tail = seq.get(seq_pos..).ok_or(ZbicError::Truncated)?;
    out.extend_from_slice(tail);
    Ok(())
}

/// Transcodes a `ZBIC` stream (one or more frames) into a standard RFC 8878
/// Zstandard stream.
///
/// # Errors
///
/// Returns [`ZbicError`] if the stream has an invalid magic, is truncated, or
/// contains malformed headers or BIC tables.
#[allow(clippy::cast_possible_truncation)]
pub fn transcode_zbic_to_zstd(src: &[u8]) -> Result<Vec<u8>, ZbicError> {
    if src.len() < 4 {
        return Err(ZbicError::Truncated);
    }
    let mut out = Vec::with_capacity(src.len().saturating_add(src.len() / 16).max(64));
    let mut pos = 0usize;
    let mut block_scratch = Vec::new();

    while pos < src.len() {
        let magic_bytes: [u8; 4] = src
            .get(pos..pos + 4)
            .and_then(|s| s.try_into().ok())
            .ok_or(ZbicError::Truncated)?;
        let magic_le = u32::from_le_bytes(magic_bytes);

        if (magic_le & SKIPPABLE_MAGIC_MASK) == SKIPPABLE_MAGIC_PREFIX {
            let size_bytes: [u8; 4] = src
                .get(pos + 4..pos + 8)
                .and_then(|s| s.try_into().ok())
                .ok_or(ZbicError::Truncated)?;
            let skip_len = u32::from_le_bytes(size_bytes) as usize;
            let frame_end = pos
                .checked_add(8)
                .and_then(|v| v.checked_add(skip_len))
                .ok_or(ZbicError::Truncated)?;
            let slice = src.get(pos..frame_end).ok_or(ZbicError::Truncated)?;
            out.extend_from_slice(slice);
            pos = frame_end;
            continue;
        }

        let is_bic_frame = if magic_bytes == ZBIC_MAGIC {
            true
        } else if magic_bytes == ZSTD_MAGIC {
            false
        } else {
            return Err(ZbicError::BadMagic);
        };

        out.extend_from_slice(&ZSTD_MAGIC);
        pos += 4;

        // Parse and copy Frame_Header.
        let hdr_start = pos;
        let fhd = *src.get(pos).ok_or(ZbicError::Truncated)?;
        pos += 1;
        if (fhd & 0x08) != 0 {
            return Err(ZbicError::Corrupt("reserved frame header bit set"));
        }
        let fcs_flag = fhd >> 6;
        let single_segment = (fhd & 0x20) != 0;
        let has_checksum = (fhd & 0x04) != 0;
        let dict_id_flag = fhd & 0x03;

        if !single_segment {
            pos += 1; // Window_Descriptor
        }
        pos += match dict_id_flag {
            0 => 0,
            1 => 1,
            2 => 2,
            _ => 4,
        };
        pos += match (fcs_flag, single_segment) {
            (0, false) => 0,
            (0, true) => 1,
            (1, _) => 2,
            (2, _) => 4,
            _ => 8,
        };
        let hdr_slice = src.get(hdr_start..pos).ok_or(ZbicError::Truncated)?;
        out.extend_from_slice(hdr_slice);

        // Process all data blocks in this frame.
        loop {
            let bh = src.get(pos..pos + 3).ok_or(ZbicError::Truncated)?;
            pos += 3;
            let hdr_u32 = u32::from(bh[0]) | (u32::from(bh[1]) << 8) | (u32::from(bh[2]) << 16);
            let last_block = (hdr_u32 & 1) != 0;
            let block_type = (hdr_u32 >> 1) & 0x03;
            let block_size = (hdr_u32 >> 3) as usize;

            match block_type {
                // Raw block.
                0 => {
                    let payload = src
                        .get(pos..pos.checked_add(block_size).ok_or(ZbicError::Truncated)?)
                        .ok_or(ZbicError::Truncated)?;
                    out.extend_from_slice(bh);
                    out.extend_from_slice(payload);
                    pos += block_size;
                }
                // RLE block (1-byte payload regardless of `block_size`).
                1 => {
                    let byte = *src.get(pos).ok_or(ZbicError::Truncated)?;
                    out.extend_from_slice(bh);
                    out.push(byte);
                    pos += 1;
                }
                // Compressed block.
                2 => {
                    let payload = src
                        .get(pos..pos.checked_add(block_size).ok_or(ZbicError::Truncated)?)
                        .ok_or(ZbicError::Truncated)?;
                    pos += block_size;

                    if is_bic_frame {
                        block_scratch.clear();
                        transcode_compressed_block(payload, &mut block_scratch)?;
                        let new_len = block_scratch.len();
                        if new_len > 0x1F_FFFF {
                            return Err(ZbicError::Corrupt(
                                "transcoded block exceeds 21-bit header",
                            ));
                        }
                        let new_hdr = u32::from(last_block) | (2u32 << 1) | ((new_len as u32) << 3);
                        out.extend_from_slice(&new_hdr.to_le_bytes()[..3]);
                        out.extend_from_slice(&block_scratch);
                    } else {
                        out.extend_from_slice(bh);
                        out.extend_from_slice(payload);
                    }
                }
                // Reserved block type.
                _ => return Err(ZbicError::Corrupt("reserved Zstd block type")),
            }

            if last_block {
                break;
            }
        }

        if has_checksum {
            let csum = src.get(pos..pos + 4).ok_or(ZbicError::Truncated)?;
            out.extend_from_slice(csum);
            pos += 4;
        }
    }

    Ok(out)
}

/// Decompresses a `ZBIC` (or standard Zstandard) stream into a `Vec<u8>` of
/// exactly `expected_size` bytes.
///
/// The output buffer never grows past `expected_size`, so a frame that expands
/// further fails without being decompressed in full.
///
/// # Errors
///
/// Returns [`ZbicError`] if transcoding fails, Zstandard decompression fails,
/// or the output length does not match `expected_size`.
pub fn decompress_zbic(src: &[u8], expected_size: usize) -> Result<Vec<u8>, ZbicError> {
    const MAX_INITIAL_RESERVE: usize = 16 * 1024 * 1024;
    let transcoded;
    let std_zstd = if is_zbic(src) {
        transcoded = transcode_zbic_to_zstd(src)?;
        transcoded.as_slice()
    } else if src.len() >= 4 && src[..4] == ZSTD_MAGIC {
        src
    } else {
        return Err(ZbicError::BadMagic);
    };

    let mut decoded = Vec::new();
    decoded
        .try_reserve_exact(expected_size.min(MAX_INITIAL_RESERVE))
        .map_err(|_| ZbicError::DecompressFailed)?;
    let limit = u64::try_from(expected_size)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut reader = std::io::Read::take(
        zstd::stream::read::Decoder::new(std_zstd).map_err(|_| ZbicError::DecompressFailed)?,
        limit,
    );
    std::io::Read::read_to_end(&mut reader, &mut decoded)
        .map_err(|_| ZbicError::DecompressFailed)?;
    if decoded.len() != expected_size {
        return Err(ZbicError::DecompressFailed);
    }
    Ok(decoded)
}

/// Decompresses an LZ4 block that must yield exactly `expected_size` bytes.
///
/// `expected_size` comes from an untrusted header, so sizes the block cannot
/// expand to are rejected before allocating.
pub(crate) fn decompress_lz4_block(src: &[u8], expected_size: usize) -> Option<Vec<u8>> {
    if expected_size > src.len().saturating_mul(LZ4_MAX_RATIO) {
        return None;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(expected_size).ok()?;
    out.resize(expected_size, 0);
    let written = lz4_flex::block::decompress_into(src, &mut out).ok()?;
    (written == expected_size).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::{
        BIC_TABLE, ZBIC_MAGIC, ZbicError, decompress_lz4_block, decompress_zbic,
        fse_read_ncount_bic, fse_write_ncount_normal, is_zbic, transcode_zbic_to_zstd,
    };

    /// Test helper: encodes an FSE normalized-count table using BIC
    /// (`FSE_writeNCount_bic`) so unit tests can round-trip synthetic ZBIC
    /// streams without external fixtures.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )]
    fn fse_write_ncount_bic_test(counts: &[i16], max_sv: u32, table_log: u32) -> Vec<u8> {
        let use_low_prob: u32 = u32::from(counts[..=max_sv as usize].contains(&-1));
        let char_num_next_pow2 = (max_sv + 1).next_power_of_two() as usize;

        let mut bic_counter = [0u32; 257];
        let mut acc: i32 = 0;
        for i in 0..=max_sv as usize {
            acc += i32::from(counts[i]) + use_low_prob as i32;
            bic_counter[i + 1] = acc as u32;
        }
        let char_last = bic_counter[max_sv as usize + 1];
        for slot in &mut bic_counter[(max_sv as usize + 2)..=char_num_next_pow2] {
            *slot = char_last;
        }

        // Encode in reverse order of decode so a LIFO stack of `(radix, digit)`
        // produces the exact backwards-read byte stream `fse_read_ncount_bic` expects.
        let mut ops: Vec<(u64, u64)> = Vec::new();
        ops.push((0x34, u64::from(max_sv - 1)));
        ops.push((8, u64::from(table_log - 5)));
        let remaining = 1u64 << table_log;
        let mod_rem = if use_low_prob != 0 {
            u64::from(char_last - max_sv - 2)
        } else {
            u64::from(char_last - 1)
        };
        ops.push((remaining, mod_rem));

        for bic_count in 0..char_num_next_pow2 {
            let tbl_off = 3 * (bic_count + 0x100 - char_num_next_pow2);
            let bt_mid = usize::from(BIC_TABLE[tbl_off]);
            let idx_first = usize::from(BIC_TABLE[tbl_off + 1]);
            let idx_last = usize::from(BIC_TABLE[tbl_off + 2]);
            let val_first = bic_counter[idx_first];
            let val_last = bic_counter[idx_last];
            if val_first != val_last {
                let span = u64::from(val_last - val_first + 1);
                let digit = u64::from(bic_counter[bt_mid] - val_first);
                ops.push((span, digit));
            }
        }

        // Encode `(radix, digit)` pairs into the 40-bit rANS-style byte stack.
        let mut state: u64 = 0;
        let mut bytes: Vec<u8> = Vec::new();
        for &(radix, digit) in ops.iter().rev() {
            while state >= ((1u64 << 48) / radix) {
                bytes.push((state & 0xFF) as u8);
                state >>= 8;
            }
            state = state * radix + digit;
        }
        while state > 0 {
            bytes.push((state & 0xFF) as u8);
            state >>= 8;
        }

        let mut out = Vec::with_capacity(1 + bytes.len());
        out.push(((use_low_prob as u8) << 7) | (bytes.len() as u8));
        out.extend_from_slice(&bytes);
        out
    }

    #[test]
    fn bic_ncount_round_trip_matches_original_distribution() {
        let mut counts = [0i16; 256];
        // Sum of |counts| must equal 1 << 6 = 64.
        counts[0] = 20;
        counts[1] = 15;
        counts[2] = 0;
        counts[3] = 0;
        counts[4] = 0;
        counts[5] = 0;
        counts[6] = -1;
        counts[7] = 18;
        counts[8] = 10;

        let encoded = fse_write_ncount_bic_test(&counts, 8, 6);
        let decoded = fse_read_ncount_bic(&encoded, 35).expect("decode BIC NCount");
        assert_eq!(decoded.max_sv, 8);
        assert_eq!(decoded.table_log, 6);
        assert_eq!(decoded.bytes_read, encoded.len());
        assert_eq!(&decoded.counts[..=8], &counts[..=8]);

        // Also ensure RFC 8878 writer produces non-empty output.
        let mut normal = Vec::new();
        fse_write_ncount_normal(
            &decoded.counts,
            decoded.max_sv,
            decoded.table_log,
            &mut normal,
        );
        assert_ne!(normal, [] as [u8; 0]);
    }

    #[test]
    fn transcodes_standard_zstd_stream_passthrough_and_rejects_bad_magic() {
        let payload: Vec<u8> = (0u32..4096)
            .map(|i| u8::try_from((i * 37 + 11) % 251).unwrap())
            .collect();
        let compressed = zstd::bulk::compress(&payload, 3).expect("compress");
        assert!(!is_zbic(&compressed));
        assert_eq!(
            decompress_zbic(&compressed, payload.len()).expect("passthrough"),
            payload
        );
        assert_eq!(
            transcode_zbic_to_zstd(b"NOPE1234").unwrap_err(),
            ZbicError::BadMagic
        );
    }

    #[test]
    fn transcodes_synthetic_zbic_raw_and_rle_frames() {
        // Minimal ZBIC frame containing one Raw block ("hello world") + one RLE block (4x '!').
        let mut frame = Vec::new();
        frame.extend_from_slice(&ZBIC_MAGIC);
        frame.push(0x20); // Single_Segment_Flag=1, FCS_Field_Size=0 (1-byte FCS)
        frame.push(15); // Frame_Content_Size = 15

        // Block 1: Raw, last=0, size=11 ("hello world")
        let bh1: u32 = 11 << 3;
        frame.extend_from_slice(&bh1.to_le_bytes()[..3]);
        frame.extend_from_slice(b"hello world");

        // Block 2: RLE, last=1, size=4 ('!')
        let bh2: u32 = (4 << 3) | (1 << 1) | 1;
        frame.extend_from_slice(&bh2.to_le_bytes()[..3]);
        frame.push(b'!');

        assert!(is_zbic(&frame));
        let out = decompress_zbic(&frame, 15).expect("decompress synthetic ZBIC");
        assert_eq!(out, b"hello world!!!!");
    }

    #[test]
    fn rejects_zstd_frames_that_do_not_match_the_expected_size() {
        let plain = vec![0u8; 8 * 1024 * 1024];
        let sized = zstd::bulk::compress(&plain, 3).expect("compress");
        // Streamed frames carry no content size, so only the output reveals it.
        let unsized_frame = zstd::stream::encode_all(plain.as_slice(), 3).expect("compress");
        assert!(zstd::zstd_safe::get_frame_content_size(&unsized_frame).is_ok_and(|s| s.is_none()));

        for frame in [&sized, &unsized_frame] {
            for wrong in [0, 1, 4096, plain.len() - 1, plain.len() + 1] {
                assert_eq!(
                    decompress_zbic(frame, wrong),
                    Err(ZbicError::DecompressFailed)
                );
            }
            assert!(decompress_zbic(frame, plain.len()).is_ok_and(|out| out == plain));
        }
    }

    #[test]
    fn lz4_blocks_must_match_the_expected_size() {
        let plain = vec![7u8; 100_000];
        let block = lz4_flex::block::compress(&plain);
        assert_eq!(decompress_lz4_block(&block, plain.len()), Some(plain));
        for wrong in [0, 99_999, 100_001, usize::MAX] {
            assert_eq!(decompress_lz4_block(&block, wrong), None);
        }
    }
}
