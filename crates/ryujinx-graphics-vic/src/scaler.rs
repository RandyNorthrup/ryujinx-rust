// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! VIC deinterlacing filters. Port of C# `Ryujinx.Graphics.Vic.Scaler`.
//!
//! Operates on linear (256-byte-pitch) plane buffers laid out as interleaved
//! scanlines (`field_size` bytes per scanline, `2 * field_size` bytes per
//! top+bottom scanline pair).

/// Weave deinterlacing: fills the missing field scanlines of `data` from
/// `prev_data` (half-height buffer containing the complementary field).
///
/// Mirrors C# `Scaler.DeinterlaceWeave`.
pub fn deinterlace_weave(
    data: &mut [u8],
    prev_data: &[u8],
    width: usize,
    field_size: usize,
    is_top_field: bool,
) {
    if field_size == 0 || width == 0 {
        return;
    }
    if prev_data.is_empty() {
        // Fall back to bob when no previous reference field is supplied so
        // complementary scanlines are never left black.
        deinterlace_bob(data, width, field_size, is_top_field);
        return;
    }
    let step = field_size * 2;
    let mut offset = 0;
    while offset + step <= data.len() {
        let src_start = offset >> 1;
        let dst_start = if is_top_field {
            offset + field_size
        } else {
            offset
        };
        if let (Some(src), Some(dst)) = (
            prev_data.get(src_start..src_start + width),
            data.get_mut(dst_start..dst_start + width),
        ) {
            dst.copy_from_slice(src);
        }
        offset += step;
    }
}

/// Bob deinterlacing: duplicates each active field scanline into its paired
/// missing scanline.
///
/// Mirrors C# `Scaler.DeinterlaceBob`.
pub fn deinterlace_bob(data: &mut [u8], width: usize, field_size: usize, is_top_field: bool) {
    if field_size == 0 || width == 0 {
        return;
    }
    let step = field_size * 2;
    let mut offset = 0;
    while offset + step <= data.len() {
        let (src_start, dst_start) = if is_top_field {
            (offset, offset + field_size)
        } else {
            (offset + field_size, offset)
        };
        if src_start + width <= data.len() && dst_start + width <= data.len() {
            data.copy_within(src_start..src_start + width, dst_start);
        }
        offset += step;
    }
}

/// Motion-adaptive deinterlacing: chooses Weave (`prev_data`) where `prev_data`
/// equals `next_data`, and Bob (the adjacent scanline in `data`) where motion
/// occurred.
///
/// Mirrors C# `Scaler.DeinterlaceMotionAdaptive`.
pub fn deinterlace_motion_adaptive(
    data: &mut [u8],
    prev_data: &[u8],
    next_data: &[u8],
    width: usize,
    field_size: usize,
    is_top_field: bool,
) {
    const MOTION_THRESHOLD: u8 = 4;
    if field_size == 0 || width == 0 {
        return;
    }
    if prev_data.is_empty() || next_data.is_empty() {
        deinterlace_bob(data, width, field_size, is_top_field);
        return;
    }
    let step = field_size * 2;
    let start = if is_top_field { field_size } else { 0 };
    let mut offset = start;
    while offset + width <= data.len() {
        let ref_offset = (offset - start) >> 1;
        let other_offset = if is_top_field {
            offset - field_size
        } else {
            offset + field_size
        };
        if other_offset + width > data.len()
            || ref_offset + width > prev_data.len()
            || ref_offset + width > next_data.len()
        {
            break;
        }
        for x in 0..width {
            let prev = prev_data[ref_offset + x];
            let next = next_data[ref_offset + x];
            data[offset + x] = if prev.abs_diff(next) <= MOTION_THRESHOLD {
                prev
            } else {
                data[other_offset + x]
            };
        }
        offset += step;
    }
}

#[cfg(test)]
mod tests {
    use super::{deinterlace_bob, deinterlace_motion_adaptive, deinterlace_weave};

    #[test]
    fn weave_fills_missing_field_from_prev() {
        // 2 pairs (4 rows) of width 4, pitch 4. Top field rows 0 & 2 hold 0xAA.
        let mut data = vec![
            0xAA, 0xAA, 0xAA, 0xAA, // row 0 (top)
            0x00, 0x00, 0x00, 0x00, // row 1 (missing bottom)
            0xAA, 0xAA, 0xAA, 0xAA, // row 2 (top)
            0x00, 0x00, 0x00, 0x00, // row 3 (missing bottom)
        ];
        let prev = vec![
            0x11, 0x12, 0x13, 0x14, // prev row 0
            0x21, 0x22, 0x23, 0x24, // prev row 1
        ];
        deinterlace_weave(&mut data, &prev, 4, 4, true);
        assert_eq!(&data[4..8], &[0x11, 0x12, 0x13, 0x14]);
        assert_eq!(&data[12..16], &[0x21, 0x22, 0x23, 0x24]);
    }

    #[test]
    fn bob_duplicates_active_field() {
        let mut data = vec![
            0x00, 0x00, 0x00, 0x00, // row 0 (missing top)
            0x55, 0x66, 0x77, 0x88, // row 1 (bottom)
        ];
        deinterlace_bob(&mut data, 4, 4, false);
        assert_eq!(&data[0..4], &[0x55, 0x66, 0x77, 0x88]);
    }

    #[test]
    fn motion_adaptive_picks_weave_when_static_and_bob_when_moving() {
        let mut data = vec![
            0xF0, 0xF1, 0xF2, 0xF3, // row 0 (top)
            0x00, 0x00, 0x00, 0x00, // row 1 (missing bottom)
        ];
        // Pixel 0 & 2 static (prev == next), pixel 1 & 3 moving (prev != next).
        let prev = vec![0x10, 0x20, 0x30, 0x40];
        let next = vec![0x10, 0x99, 0x30, 0x88];
        deinterlace_motion_adaptive(&mut data, &prev, &next, 4, 4, true);
        assert_eq!(&data[4..8], &[0x10, 0xF1, 0x30, 0xF3]);
    }
}
