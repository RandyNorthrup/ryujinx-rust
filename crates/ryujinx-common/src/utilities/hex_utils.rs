// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Hex dump formatting.
//!
//! Corresponds to C# `Ryujinx.Common.HexUtils`.

/// Format a byte slice as a hex+ASCII table, similar to `hexdump -C`.
///
/// Each line shows offset, hex bytes, and printable ASCII representation.
/// `bytes_per_line` controls how many bytes appear per row (default: 16).
#[must_use]
pub fn hex_table(bytes: &[u8], bytes_per_line: usize) -> String {
    if bytes.is_empty() {
        return String::from("<empty>");
    }

    let expected_lines = bytes.len().div_ceil(bytes_per_line);
    // Rough estimate: offset(8) + "  " + hex(3*bpl) + "  " + ascii(bpl) + newline
    let mut result =
        String::with_capacity(expected_lines * (12 + 3 * bytes_per_line + bytes_per_line));

    for (line_idx, chunk) in bytes.chunks(bytes_per_line).enumerate() {
        let offset = line_idx * bytes_per_line;

        // Offset column
        write_hex_offset(&mut result, offset);
        result.push_str("  ");

        // Hex columns
        for (j, &b) in chunk.iter().enumerate() {
            if j > 0 && j % 8 == 0 {
                result.push(' ');
            }
            let hi = HEX_CHARS[(b >> 4) as usize];
            let lo = HEX_CHARS[(b & 0xF) as usize];
            result.push(hi);
            result.push(lo);
            result.push(' ');
        }

        // Pad remaining hex columns if last line is short
        for j in chunk.len()..bytes_per_line {
            if j > 0 && j % 8 == 0 {
                result.push(' ');
            }
            result.push_str("   ");
        }

        result.push(' ');

        // ASCII column
        for &b in chunk {
            if (0x20..0x7F).contains(&b) {
                result.push(b as char);
            } else {
                result.push('.');
            }
        }

        result.push('\n');
    }

    result
}

const HEX_CHARS: [char; 16] = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'A', 'B', 'C', 'D', 'E', 'F',
];

fn write_hex_offset(s: &mut String, offset: usize) {
    for shift in (0..8).rev() {
        let nibble = (offset >> (shift * 4)) & 0xF;
        s.push(HEX_CHARS[nibble]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_input() {
        assert_eq!(hex_table(&[], 16), "<empty>");
    }

    #[test]
    fn single_byte() {
        let output = hex_table(&[0x42], 16);
        assert!(output.contains("42"));
        assert!(output.contains('B')); // ASCII 0x42 = 'B'
    }

    #[test]
    fn printable_and_non_printable() {
        let data = b"Hello\x00\x01\x02World";
        let output = hex_table(data, 16);
        assert!(output.contains("Hello"));
        assert!(output.contains("World"));
        // Non-printable bytes should be dots
        assert!(output.contains("..."));
    }

    #[test]
    fn offset_column_present() {
        let data = vec![0u8; 32];
        let output = hex_table(&data, 16);
        assert!(output.contains("00000000"));
        assert!(output.contains("00000010")); // second line offset = 16 = 0x10
    }

    #[test]
    fn custom_bytes_per_line() {
        let data = vec![0xAB; 8];
        let output = hex_table(&data, 4);
        assert_eq!(output.lines().count(), 2);
    }
}
