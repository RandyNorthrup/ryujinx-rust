// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The VIC colour-conversion matrix. Port of C#
//! `Ryujinx.Graphics.Vic.Types.MatrixStruct` and the scalar `MatrixMultiply`
//! from `Blender`.
//!
//! A 3x4 fixed-point matrix (12 signed 20-bit coefficients + a right-shift) that
//! converts the input components (e.g. Y/U/V) to output components (R/G/B). The
//! product is `(in . row) >> rshift`, plus the per-row offset, then `>> 8`.

use crate::bitfield::{extract, extract_bit, extract_sx};

/// Size in bytes of a `MatrixStruct` (four 64-bit words).
pub const MATRIX_SIZE: usize = 32;

/// A VIC colour-conversion matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ColorMatrix {
    /// Coefficients `[row][col]`: cols 0..=2 multiply the input X/Y/Z, col 3 is
    /// the per-row additive offset. Rows produce R/G/B.
    coeff: [[i32; 4]; 3],
    /// Right shift applied to the dot product before the offset.
    rshift: u32,
    /// Whether the matrix is applied (otherwise inputs pass through unchanged).
    enable: bool,
}

impl ColorMatrix {
    /// Parses a `MatrixStruct` from `buf` (at least [`MATRIX_SIZE`] bytes).
    /// Returns `None` if `buf` is too short.
    ///
    /// # Panics
    ///
    /// Never in practice: the 8-byte word windows and 4-bit shift are within the
    /// length-checked buffer.
    #[must_use]
    pub fn parse(buf: &[u8]) -> Option<Self> {
        if buf.len() < MATRIX_SIZE {
            return None;
        }
        let word = |i: usize| {
            let base = i * 8;
            u64::from_le_bytes(buf[base..base + 8].try_into().expect("8-byte window"))
        };
        let (w0, w1, w2, w3) = (word(0), word(1), word(2), word(3));

        let coeff = [
            [
                extract_sx(w0, 0, 20),
                extract_sx(w1, 64, 20),
                extract_sx(w2, 128, 20),
                extract_sx(w3, 192, 20),
            ],
            [
                extract_sx(w0, 20, 20),
                extract_sx(w1, 84, 20),
                extract_sx(w2, 148, 20),
                extract_sx(w3, 212, 20),
            ],
            [
                extract_sx(w0, 40, 20),
                extract_sx(w1, 104, 20),
                extract_sx(w2, 168, 20),
                extract_sx(w3, 232, 20),
            ],
        ];
        let rshift = u32::try_from(extract(w0, 60, 4)).expect("4-bit field fits u32");
        let enable = extract_bit(w1, 127);

        Some(Self {
            coeff,
            rshift,
            enable,
        })
    }

    /// Whether the matrix transform is enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enable
    }

    /// Applies the matrix to input components `(x, y, z)`, returning `(r, g, b)`.
    /// When disabled, the inputs pass through unchanged. Port of `MatrixMultiply`
    /// (matches the C# `int` wrapping arithmetic).
    #[must_use]
    pub const fn multiply(&self, x: i32, y: i32, z: i32) -> (i32, i32, i32) {
        if !self.enable {
            return (x, y, z);
        }
        (
            self.row(0, x, y, z),
            self.row(1, x, y, z),
            self.row(2, x, y, z),
        )
    }

    /// Computes one output component for matrix `row`.
    const fn row(&self, row: usize, x: i32, y: i32, z: i32) -> i32 {
        let c = self.coeff[row];
        let dot = x
            .wrapping_mul(c[0])
            .wrapping_add(y.wrapping_mul(c[1]))
            .wrapping_add(z.wrapping_mul(c[2]));
        ((dot >> self.rshift).wrapping_add(c[3])) >> 8
    }
}

#[cfg(test)]
mod tests {
    use super::{ColorMatrix, MATRIX_SIZE};

    /// Builds a `MatrixStruct` byte buffer from the 12 coefficients (row-major:
    /// c00 c01 c02 c03 / c10 .. / c20 ..), `rshift`, and `enable`.
    fn build(coeff: [[i32; 4]; 3], rshift: u32, enable: bool) -> Vec<u8> {
        let mut words = [0u64; 4];
        let put_sx = |words: &mut [u64; 4], word: usize, shift: u32, value: i32| {
            let bits = u64::from(u32::from_ne_bytes(value.to_ne_bytes())) & 0xf_ffff;
            words[word] |= bits << shift;
        };
        // col -> word, row -> shift within word: matches MatrixStruct's layout.
        for (row, shift) in [(0usize, 0u32), (1, 20), (2, 40)] {
            put_sx(&mut words, 0, shift, coeff[row][0]); // c{row}0 in word0
            put_sx(&mut words, 1, shift, coeff[row][1]); // c{row}1 in word1
            put_sx(&mut words, 2, shift, coeff[row][2]); // c{row}2 in word2
            put_sx(&mut words, 3, shift, coeff[row][3]); // c{row}3 in word3
        }
        words[0] |= u64::from(rshift & 0xf) << 60;
        if enable {
            words[1] |= 1 << 63;
        }
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn parse_round_trips_coefficients() {
        let coeff = [[256, 0, 0, 0], [0, 256, 0, 0], [0, 0, 256, -7]];
        let buf = build(coeff, 3, true);
        assert_eq!(buf.len(), MATRIX_SIZE);
        let matrix = ColorMatrix::parse(&buf).unwrap();
        assert!(matrix.is_enabled());
        assert_eq!(matrix.coeff, coeff);
        assert_eq!(matrix.rshift, 3);
    }

    #[test]
    fn disabled_matrix_passes_through() {
        let matrix = ColorMatrix::parse(&build([[999, 0, 0, 0]; 3], 0, false)).unwrap();
        assert_eq!(matrix.multiply(100, 200, 300), (100, 200, 300));
    }

    #[test]
    fn identity_matrix_round_trips_components() {
        // 256 on the diagonal with rshift 0: r = (256*x >> 0) >> 8 = x.
        let coeff = [[256, 0, 0, 0], [0, 256, 0, 0], [0, 0, 256, 0]];
        let matrix = ColorMatrix::parse(&build(coeff, 0, true)).unwrap();
        assert_eq!(matrix.multiply(100, 200, 300), (100, 200, 300));
    }

    #[test]
    fn scale_and_offset() {
        // Row 0: r = (512*x >> 0) >> 8 = 2x. Row 1 adds an offset of 256 -> +1.
        let coeff = [[512, 0, 0, 0], [0, 512, 0, 256], [0, 0, 512, 0]];
        let matrix = ColorMatrix::parse(&build(coeff, 0, true)).unwrap();
        // r = (512*10) >> 8 = 20; g = ((512*20) + 256) >> 8 = (10240 + 256) >> 8 = 41; b = 2*30 = 60.
        assert_eq!(matrix.multiply(10, 20, 30), (20, 41, 60));
    }
}
