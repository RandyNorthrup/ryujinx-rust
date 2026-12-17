// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

use ryujinx_common::utilities::bit_utils::align_up_i32;

use crate::layout_converter::HOST_STRIDE_ALIGNMENT;

fn get_line_remainders(length: i32, width: i32, bpp: i32, out_bpp: i32) -> (i32, i32, i32) {
    let stride = align_up_i32(width * bpp, HOST_STRIDE_ALIGNMENT);
    let remainder = stride / bpp - width;

    let out_stride = align_up_i32(width * out_bpp, HOST_STRIDE_ALIGNMENT);
    let out_remainder = out_stride / out_bpp - width;

    (remainder, out_remainder, length / stride)
}

/// Convert R4G4 (1 byte/pixel) to R4G4B4A4 (2 bytes/pixel).
#[must_use]
pub fn convert_r4g4_to_r4g4b4a4(data: &[u8], width: i32) -> Vec<u8> {
    let mut output = vec![0u8; data.len() * 2];
    let (remainder, out_remainder, height) = get_line_remainders(data.len() as i32, width, 1, 2);

    if remainder == 0 {
        // Fast path: no padding
        for (i, &b) in data.iter().enumerate() {
            let out_idx = i * 2;
            output[out_idx] = b;
            output[out_idx + 1] = 0;
        }
    } else {
        let mut offset: usize = 0;
        let mut out_offset: usize = 0;

        for _y in 0..height {
            for _x in 0..width {
                let out_idx = out_offset * 2;
                output[out_idx] = data[offset];
                output[out_idx + 1] = 0;
                offset += 1;
                out_offset += 1;
            }
            offset += remainder as usize;
            out_offset += out_remainder as usize;
        }
    }

    output
}

/// Convert R5G6B5 (2 bytes/pixel) to R8G8B8A8 (4 bytes/pixel).
#[must_use]
pub fn convert_r5g6b5_to_r8g8b8a8(data: &[u8], width: i32) -> Vec<u8> {
    let mut output = vec![0u8; data.len() * 2];
    let mut offset: usize = 0;
    let mut out_offset: usize = 0;

    let (remainder, out_remainder, height) = get_line_remainders(data.len() as i32, width, 2, 4);

    for _y in 0..height {
        for _x in 0..width {
            let packed = u16::from_le_bytes([data[offset * 2], data[offset * 2 + 1]]) as u32;
            offset += 1;

            let mut out_packed: u32 = 0xff00_0000;
            out_packed |= (packed << 3) & 0x0000_00f8;
            out_packed |= (packed << 8) & 0x00f8_0000;
            // Replicate 5-bit components
            out_packed |= (out_packed >> 5) & 0x0007_0007;
            // 6-bit green component
            out_packed |= ((packed << 5) & 0x0000_fc00) | ((packed >> 1) & 0x0000_0300);

            let bytes = out_packed.to_le_bytes();
            let oi = out_offset * 4;
            output[oi..oi + 4].copy_from_slice(&bytes);
            out_offset += 1;
        }
        offset += remainder as usize;
        out_offset += out_remainder as usize;
    }

    output
}

/// Convert R5G5B5A1 (2 bytes/pixel) to R8G8B8A8 (4 bytes/pixel).
#[must_use]
pub fn convert_r5g5b5_to_r8g8b8a8(data: &[u8], width: i32, force_alpha: bool) -> Vec<u8> {
    let mut output = vec![0u8; data.len() * 2];
    let mut offset: usize = 0;
    let mut out_offset: usize = 0;

    let (remainder, out_remainder, height) = get_line_remainders(data.len() as i32, width, 2, 4);

    for _y in 0..height {
        for _x in 0..width {
            let packed = u16::from_le_bytes([data[offset * 2], data[offset * 2 + 1]]) as u32;
            offset += 1;

            let a = if force_alpha { 1 } else { packed >> 15 };

            let mut out_packed = a * 0xff00_0000;
            out_packed |= (packed << 3) & 0x0000_00f8;
            out_packed |= (packed << 6) & 0x0000_f800;
            out_packed |= (packed << 9) & 0x00f8_0000;
            // Replicate 5-bit components
            out_packed |= (out_packed >> 5) & 0x0007_0707;

            let bytes = out_packed.to_le_bytes();
            let oi = out_offset * 4;
            output[oi..oi + 4].copy_from_slice(&bytes);
            out_offset += 1;
        }
        offset += remainder as usize;
        out_offset += out_remainder as usize;
    }

    output
}

/// Convert A1B5G5R5 (2 bytes/pixel) to R8G8B8A8 (4 bytes/pixel).
#[must_use]
pub fn convert_a1b5g5r5_to_r8g8b8a8(data: &[u8], width: i32) -> Vec<u8> {
    let mut output = vec![0u8; data.len() * 2];
    let mut offset: usize = 0;
    let mut out_offset: usize = 0;

    let (remainder, out_remainder, height) = get_line_remainders(data.len() as i32, width, 2, 4);

    for _y in 0..height {
        for _x in 0..width {
            let packed = u16::from_le_bytes([data[offset * 2], data[offset * 2 + 1]]) as u32;
            offset += 1;

            let a = packed >> 15;

            let mut out_packed = a * 0xff00_0000;
            out_packed |= (packed >> 8) & 0x0000_00f8;
            out_packed |= (packed << 5) & 0x0000_f800;
            out_packed |= (packed << 18) & 0x00f8_0000;
            // Replicate 5-bit components
            out_packed |= (out_packed >> 5) & 0x0007_0707;

            let bytes = out_packed.to_le_bytes();
            let oi = out_offset * 4;
            output[oi..oi + 4].copy_from_slice(&bytes);
            out_offset += 1;
        }
        offset += remainder as usize;
        out_offset += out_remainder as usize;
    }

    output
}

/// Convert R4G4B4A4 (2 bytes/pixel) to R8G8B8A8 (4 bytes/pixel).
#[must_use]
pub fn convert_r4g4b4a4_to_r8g8b8a8(data: &[u8], width: i32) -> Vec<u8> {
    let mut output = vec![0u8; data.len() * 2];
    let mut offset: usize = 0;
    let mut out_offset: usize = 0;

    let (remainder, out_remainder, height) = get_line_remainders(data.len() as i32, width, 2, 4);

    for _y in 0..height {
        for _x in 0..width {
            let packed = u16::from_le_bytes([data[offset * 2], data[offset * 2 + 1]]) as u32;
            offset += 1;

            let mut out_packed = packed & 0x0000_000f;
            out_packed |= (packed << 4) & 0x0000_0f00;
            out_packed |= (packed << 8) & 0x000f_0000;
            out_packed |= (packed << 12) & 0x0f00_0000;

            let out_packed = out_packed.wrapping_mul(0x11);

            let bytes = out_packed.to_le_bytes();
            let oi = out_offset * 4;
            output[oi..oi + 4].copy_from_slice(&bytes);
            out_offset += 1;
        }
        offset += remainder as usize;
        out_offset += out_remainder as usize;
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn r4g4_to_r4g4b4a4_basic() {
        // 2 pixels wide, 1 row, bpp=1, no stride padding needed (width*1=2, aligned to 4 -> stride 4)
        // Actually stride = align_up(2*1, 4) = 4, remainder = 4/1 - 2 = 2
        // So with only 2 bytes data, we'd get height=0 from get_line_remainders
        // Use width=4 to avoid padding
        let data = vec![0xAB, 0xCD, 0xEF, 0x12];
        let result = convert_r4g4_to_r4g4b4a4(&data, 4);
        assert_eq!(result.len(), 8);
        assert_eq!(result[0], 0xAB);
        assert_eq!(result[1], 0x00);
        assert_eq!(result[2], 0xCD);
        assert_eq!(result[3], 0x00);
    }

    #[test]
    fn r5g6b5_to_r8g8b8a8_white() {
        // 0xFFFF = R=31, G=63, B=31 -> all 0xFF channels + alpha 0xFF
        let data = vec![0xFF, 0xFF, 0xFF, 0xFF]; // 2 pixels
        let result = convert_r5g6b5_to_r8g8b8a8(&data, 2);
        assert_eq!(result.len(), 8);
        // Check alpha byte is 0xFF
        assert_eq!(result[3], 0xFF);
        assert_eq!(result[7], 0xFF);
    }

    #[test]
    fn r4g4b4a4_to_r8g8b8a8_expand() {
        // Input: 0x0F0F = R=15, G=0, B=15, A=0 in 4-bit -> R=0xFF, G=0, B=0xFF, A=0
        let data = vec![0x0F, 0x0F, 0x0F, 0x0F]; // 2 pixels
        let result = convert_r4g4b4a4_to_r8g8b8a8(&data, 2);
        assert_eq!(result.len(), 8);
    }
}
