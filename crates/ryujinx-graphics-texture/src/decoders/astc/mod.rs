// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! ASTC (Adaptive Scalable Texture Compression) LDR software decoder.
//!
//! Faithful port of `Ryujinx.Graphics.Texture.Astc.AstcDecoder` and its support
//! types (`BitStream128`, `Bits`, `AstcPixel`, `EndPointSet`, `IntegerEncoded`).
//! Decodes ASTC-compressed blocks to tightly-packed `RGBA8` (or fused BC7) with
//! bit-exact output matching the reference decoder across all 2D block sizes,
//! 1-4 partitions, dual-plane, void-extent, and error blocks.
//!
//! The C# decoder wraps each block decode in a try/catch and records a global
//! `Success` flag, leaving failed blocks zeroed. Here the per-block decode
//! returns a [`Result`]; any failure (invalid mode, HDR content, malformed
//! payload) flips [`AstcDecoded::success`] to false and leaves that block's
//! output zeroed — matching the C# behaviour without unwinding.
//!
//! Only the LDR profile is supported, exactly like the C# reference (HDR void
//! extents and HDR endpoint modes are reported as failures).

mod bits;
mod bitstream;
mod integer_encoded;
mod pixel;
#[cfg(target_arch = "x86_64")]
mod simd;

use std::sync::OnceLock;

use bits::bit_transfer_signed;
use bitstream::BitStream128;
use integer_encoded::{
    IntegerEncoded, decode_color_values_fast, decode_weights_fast, lookup_color_range,
};
use pixel::AstcPixel;

/// Reasons an individual block decode can fail. Each variant corresponds to a
/// `throw` (or a would-be out-of-range access) in the C# `AstcDecoder`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeError {
    /// The block mode field is reserved/invalid.
    InvalidBlockMode,
    /// HDR void-extent blocks are not supported (LDR profile only).
    HdrVoidExtent,
    /// Texel weight grid is wider than the block.
    WeightGridTooWide,
    /// Texel weight grid is taller than the block.
    WeightGridTooTall,
    /// Dual-plane mode combined with four partitions (disallowed).
    DualPlaneWithFourPartitions,
    /// Colour endpoint mode is unsupported (typically an HDR mode).
    UnsupportedEndpointMode,
    /// Trit-encoded texel weight had an out-of-range bit length.
    InvalidTritWeightEncoding,
    /// Quint-encoded texel weight had an out-of-range bit length.
    InvalidQuintWeightEncoding,
    /// Trit-encoded colour value had an out-of-range bit length.
    UnsupportedTritColorEncoding,
    /// Quint-encoded colour value had an out-of-range bit length.
    UnsupportedQuintColorEncoding,
    /// Weight payload addressed bytes/indices outside the block (malformed).
    MalformedWeightData,
    /// Decoded integer sequence exceeded its fixed capacity (malformed).
    WeightSequenceOverflow,
    /// The dequantized colour sequence produced more than 32 values (the
    /// trit/quint block granularity overran the colour buffer) — the C# decoder
    /// throws an out-of-range exception here, which the caller treats as a
    /// per-block failure.
    ColorSequenceOverflow,
}

/// Decoded ASTC image: tightly-packed `RGBA8` bytes and a success flag.
///
/// `success` is false when any block failed to decode; such blocks are left
/// zeroed. Mirrors the boolean returned by the C# `TryDecodeToRgba8` family.
pub struct AstcDecoded {
    pub data: Vec<u8>,
    pub success: bool,
}

/// The ASTC block footprint (each dimension `<= 12`), e.g. 6x6 or 8x5.
#[derive(Clone, Copy)]
pub struct BlockSize {
    pub width: usize,
    pub height: usize,
}

#[derive(Clone, Copy, Default)]
struct AstcLevel {
    image_size_x: usize,
    image_size_y: usize,
    image_size_z: usize,
    block_count_x: usize,
    block_count_y: usize,
    start_block: usize,
    output_byte_offset: usize,
}

impl AstcLevel {
    fn total_block_count(&self) -> usize {
        self.block_count_x * self.block_count_y * self.image_size_z
    }

    fn pixel_count(&self) -> usize {
        self.image_size_x * self.image_size_y * self.image_size_z
    }
}

/// Total tightly-packed `RGBA8` byte size for an ASTC image across all mip
/// levels and array layers. Direct port of `AstcDecoder.QueryDecompressedSize`.
pub fn query_decompressed_size(
    size_x: usize,
    size_y: usize,
    size_z: usize,
    level_count: usize,
    layer_count: usize,
) -> usize {
    let mut size = 0;

    for i in 0..level_count {
        let level_size_x = (size_x >> i).max(1);
        let level_size_y = (size_y >> i).max(1);
        let level_size_z = (size_z >> i).max(1);

        size += level_size_x * level_size_y * level_size_z * layer_count;
    }

    size * 4
}

fn build_levels(
    block_width: usize,
    block_height: usize,
    width: usize,
    height: usize,
    depth: usize,
    levels: usize,
    layers: usize,
) -> (Vec<AstcLevel>, usize) {
    let mut level_infos = Vec::with_capacity(levels * layers);

    let mut current_input_block = 0;
    let mut current_output_offset = 0;

    for i in 0..levels {
        for _ in 0..layers {
            let image_size_x = (width >> i).max(1);
            let image_size_y = (height >> i).max(1);
            let image_size_z = (depth >> i).max(1);

            let level = AstcLevel {
                image_size_x,
                image_size_y,
                image_size_z,
                block_count_x: image_size_x.div_ceil(block_width),
                block_count_y: image_size_y.div_ceil(block_height),
                start_block: current_input_block,
                output_byte_offset: current_output_offset,
            };

            current_input_block += level.total_block_count();
            current_output_offset += level.pixel_count() * 4;

            level_infos.push(level);
        }
    }

    (level_infos, current_input_block)
}

/// Decode an ASTC image to tightly-packed `RGBA8`.
///
/// `block` is the ASTC footprint (each dimension `<= 12`). The image is
/// `width`x`height`x`depth` with `levels` mip levels and `layers` array layers.
/// Corresponds to the C# `AstcDecoder.TryDecodeToRgba8` entry points.
pub fn decode_to_rgba8(
    data: &[u8],
    block: BlockSize,
    width: usize,
    height: usize,
    depth: usize,
    levels: usize,
    layers: usize,
) -> AstcDecoded {
    let BlockSize {
        width: block_width,
        height: block_height,
    } = block;

    assert!(block_width <= 12, "ASTC block width must be <= 12");
    assert!(block_height <= 12, "ASTC block height must be <= 12");

    let (level_infos, total_block_count) = build_levels(
        block_width,
        block_height,
        width,
        height,
        depth,
        levels,
        layers,
    );

    let mut output = vec![0u8; query_decompressed_size(width, height, depth, levels, layers)];
    let mut success = true;

    // Parallelize large ASTC textures across disjoint block-row bands over the
    // shared persistent worker pool (zero per-mip/per-layer thread spawns).
    const PARALLEL_BLOCK_THRESHOLD: usize = 256;
    let workers = if total_block_count >= PARALLEL_BLOCK_THRESHOLD {
        crate::worker_pool::worker_threads()
    } else {
        1
    };

    if workers <= 1 {
        for level in &level_infos {
            let level_bytes = level.pixel_count() * 4;
            let level_out =
                &mut output[level.output_byte_offset..level.output_byte_offset + level_bytes];
            let slice_bytes = level.image_size_x * level.image_size_y * 4;
            let slice_blocks = level.block_count_x * level.block_count_y;
            for z in 0..level.image_size_z {
                let slice_out = &mut level_out[z * slice_bytes..(z + 1) * slice_bytes];
                if !decode_slice_rows(
                    data,
                    slice_out,
                    level.start_block + z * slice_blocks,
                    level.image_size_x,
                    level.image_size_y,
                    level.block_count_x,
                    0,
                    level.block_count_y,
                    block_width,
                    block_height,
                ) {
                    success = false;
                }
            }
        }
    } else {
        struct RgbaBandTask {
            start_block_base: usize,
            out_off: usize,
            out_len: usize,
            image_size_x: usize,
            image_size_y: usize,
            block_count_x: usize,
            start_by: usize,
            end_by: usize,
        }

        let mut tasks: Vec<RgbaBandTask> = Vec::with_capacity(level_infos.len() * 2);
        for level in &level_infos {
            let stride = level.image_size_x * 4;
            let slice_bytes = level.image_size_y * stride;
            let slice_blocks = level.block_count_x * level.block_count_y;
            let rows_per_task = (128usize / level.block_count_x.max(1))
                .max(1)
                .min(level.block_count_y.max(1));
            for z in 0..level.image_size_z {
                let slice_off = level.output_byte_offset + z * slice_bytes;
                let slice_start_block = level.start_block + z * slice_blocks;
                let mut start_by = 0usize;
                while start_by < level.block_count_y {
                    let end_by = (start_by + rows_per_task).min(level.block_count_y);
                    let start_px_y = start_by * block_height;
                    let end_px_y = (end_by * block_height).min(level.image_size_y);
                    let band_off = slice_off + start_px_y * stride;
                    let band_len = end_px_y.saturating_sub(start_px_y) * stride;
                    tasks.push(RgbaBandTask {
                        start_block_base: slice_start_block,
                        out_off: band_off,
                        out_len: band_len,
                        image_size_x: level.image_size_x,
                        image_size_y: level.image_size_y,
                        block_count_x: level.block_count_x,
                        start_by,
                        end_by,
                    });
                    start_by = end_by;
                }
            }
        }

        #[derive(Clone, Copy)]
        struct SendMutPtr(*mut u8);
        // SAFETY: Each `RgbaBandTask` owns a strictly disjoint `[out_off..out_off + out_len)`
        // byte range within `output`.
        unsafe impl Send for SendMutPtr {}
        unsafe impl Sync for SendMutPtr {}

        let out_ptr = SendMutPtr(output.as_mut_ptr());
        let ok_flag = std::sync::atomic::AtomicBool::new(true);
        crate::worker_pool::parallel_for(tasks.len(), |idx| {
            let t = &tasks[idx];
            let ptr = out_ptr;
            // SAFETY: Task ranges are strictly disjoint within `0..output.len()`.
            let band = unsafe { std::slice::from_raw_parts_mut(ptr.0.add(t.out_off), t.out_len) };
            if !decode_slice_rows(
                data,
                band,
                t.start_block_base,
                t.image_size_x,
                t.image_size_y,
                t.block_count_x,
                t.start_by,
                t.end_by,
                block_width,
                block_height,
            ) {
                ok_flag.store(false, std::sync::atomic::Ordering::Relaxed);
            }
        });
        if !ok_flag.load(std::sync::atomic::Ordering::Relaxed) {
            success = false;
        }
    }

    AstcDecoded {
        data: output,
        success,
    }
}

const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

const fn lcm_usize(a: usize, b: usize) -> usize {
    (a / gcd_usize(a, b)) * b
}

std::thread_local! {
    static BC7_SCRATCH_BAND: std::cell::RefCell<Vec<u8>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Single-threaded ASTC-to-RGBA8 decoder for one 2D slice (`depth = 1`,
/// `levels = 1`, `layers = 1`), writing directly into `dst` with zero heap
/// allocations and zero `worker_pool` dispatch.
///
/// Returns `true` when every block decoded without error (matching
/// [`AstcDecoded::success`]), producing bit-for-bit identical output to
/// `decode_to_rgba8(data, block, width, height, 1, 1, 1)`.
///
/// # Panics
/// Panics if `block.width > 12`, `block.height > 12`, or `dst.len() < width * height * 4`.
pub fn decode_to_rgba8_single_threaded_into(
    data: &[u8],
    dst: &mut [u8],
    block: BlockSize,
    width: usize,
    height: usize,
) -> bool {
    let BlockSize {
        width: block_width,
        height: block_height,
    } = block;

    assert!(block_width <= 12, "ASTC block width must be <= 12");
    assert!(block_height <= 12, "ASTC block height must be <= 12");

    let out_size = width.saturating_mul(height).saturating_mul(4);
    if out_size == 0 {
        return true;
    }
    assert!(
        dst.len() >= out_size,
        "ASTC RGBA8 destination buffer too small: {} < {out_size}",
        dst.len()
    );

    let block_count_x = width.div_ceil(block_width);
    let block_count_y = height.div_ceil(block_height);
    decode_slice_rows(
        data,
        &mut dst[..out_size],
        0,
        width,
        height,
        block_count_x,
        0,
        block_count_y,
        block_width,
        block_height,
    )
}

/// Single-threaded fused ASTC-to-BC7 Mode 6 transcoder for one 2D slice
/// (`depth = 1`, `levels = 1`, `layers = 1`), writing directly into `dst` with
/// zero output `Vec` allocation and zero `worker_pool` dispatch.
///
/// Reuses a thread-local L1/L2-resident RGBA8 scratch band and produces
/// bit-for-bit identical output to `decode_to_bc7(data, block, width, height, 1, 1, 1)`.
///
/// # Panics
/// Panics if `block.width > 12`, `block.height > 12`, or `dst.len()` is smaller
/// than `bc7::query_encoded_size(width, height, 1, 1, 1)`.
pub fn decode_to_bc7_single_threaded_into(
    data: &[u8],
    dst: &mut [u8],
    block: BlockSize,
    width: usize,
    height: usize,
) {
    let BlockSize {
        width: block_width,
        height: block_height,
    } = block;

    assert!(block_width <= 12, "ASTC block width must be <= 12");
    assert!(block_height <= 12, "ASTC block height must be <= 12");

    let out_size = crate::encoders::bc7::query_encoded_size(width, height, 1, 1, 1);
    if out_size == 0 {
        return;
    }
    assert!(
        dst.len() >= out_size,
        "ASTC BC7 destination buffer too small: {} < {out_size}",
        dst.len()
    );

    let band_px_h = lcm_usize(block_height, 4);
    let astc_rows_per_band = band_px_h / block_height;
    let block_count_x = width.div_ceil(block_width);
    let block_count_y = height.div_ceil(block_height);
    let bc7_bw = width.div_ceil(4);
    let bc7_row_bytes = bc7_bw * 16;

    BC7_SCRATCH_BAND.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let mut out_cursor = 0usize;
        let mut start_by = 0usize;
        while start_by < block_count_y {
            let end_by = (start_by + astc_rows_per_band).min(block_count_y);
            let band_y0 = start_by * block_height;
            let band_vis_px_h = height.saturating_sub(band_y0).min(band_px_h);
            let bc7_rows = band_vis_px_h.div_ceil(4);
            let strip_out_len = bc7_rows * bc7_row_bytes;
            let needed = width * band_vis_px_h * 4;
            if scratch.len() < needed {
                scratch.resize(needed, 0);
            }
            let band_rgba = &mut scratch[..needed];
            let _ = decode_slice_rows(
                data,
                band_rgba,
                0,
                width,
                height,
                block_count_x,
                start_by,
                end_by,
                block_width,
                block_height,
            );
            crate::encoders::bc7::encode_block_rows_band(
                band_rgba,
                &mut dst[out_cursor..out_cursor + strip_out_len],
                width,
                band_vis_px_h,
                bc7_bw,
                bc7_rows,
            );
            out_cursor += strip_out_len;
            start_by = end_by;
        }
        debug_assert_eq!(out_cursor, out_size);
    });
}

/// Fused ASTC-to-BC7 Mode 6 transcoder.
///
/// Decodes each ASTC block-row strip into a small thread-local L1/L2-resident
/// RGBA8 scratch band (height = `lcm(block.height, 4) <= 20` pixels) and
/// immediately encodes 4x4 BC7 Mode 6 blocks into the final compressed buffer
/// across the shared persistent worker pool.
///
/// Avoids allocating multi-GiB intermediate RGBA8 buffers for large Switch 2
/// ASTC texture arrays (e.g. `2048x2048x121m12` drops from 2.58 GiB temporary
/// RAM to ~64 KiB per worker) while producing bit-for-bit identical output to
/// `encode_bc7(&decode_to_rgba8(...).data, ...)`.
#[must_use]
pub fn decode_to_bc7(
    data: &[u8],
    block: BlockSize,
    width: usize,
    height: usize,
    depth: usize,
    levels: usize,
    layers: usize,
) -> Vec<u8> {
    let BlockSize {
        width: block_width,
        height: block_height,
    } = block;

    assert!(block_width <= 12, "ASTC block width must be <= 12");
    assert!(block_height <= 12, "ASTC block height must be <= 12");

    let out_size = crate::encoders::bc7::query_encoded_size(width, height, depth, levels, layers);
    let mut output = vec![0u8; out_size];
    if out_size == 0 {
        return output;
    }

    let (level_infos, total_block_count) = build_levels(
        block_width,
        block_height,
        width,
        height,
        depth,
        levels,
        layers,
    );

    let band_px_h = lcm_usize(block_height, 4);
    let astc_rows_per_band = band_px_h / block_height;

    struct Bc7StripTask {
        slice_start_block: usize,
        out_off: usize,
        out_len: usize,
        image_size_x: usize,
        image_size_y: usize,
        block_count_x: usize,
        start_by: usize,
        end_by: usize,
        band_vis_px_h: usize,
        bc7_bw: usize,
        bc7_rows: usize,
    }

    let mut tasks: Vec<Bc7StripTask> = Vec::with_capacity(level_infos.len() * 4);
    let mut out_cursor = 0usize;
    for level in &level_infos {
        let bc7_bw = level.image_size_x.div_ceil(4);
        let bc7_row_bytes = bc7_bw * 16;
        let slice_blocks = level.block_count_x * level.block_count_y;

        for z in 0..level.image_size_z {
            let slice_start_block = level.start_block + z * slice_blocks;
            let mut start_by = 0usize;
            while start_by < level.block_count_y {
                let end_by = (start_by + astc_rows_per_band).min(level.block_count_y);
                let band_y0 = start_by * block_height;
                let band_vis_px_h = level.image_size_y.saturating_sub(band_y0).min(band_px_h);
                let bc7_rows = band_vis_px_h.div_ceil(4);
                let strip_out_len = bc7_rows * bc7_row_bytes;
                tasks.push(Bc7StripTask {
                    slice_start_block,
                    out_off: out_cursor,
                    out_len: strip_out_len,
                    image_size_x: level.image_size_x,
                    image_size_y: level.image_size_y,
                    block_count_x: level.block_count_x,
                    start_by,
                    end_by,
                    band_vis_px_h,
                    bc7_bw,
                    bc7_rows,
                });
                out_cursor += strip_out_len;
                start_by = end_by;
            }
        }
    }
    debug_assert_eq!(out_cursor, out_size);

    let run_task = |t: &Bc7StripTask, dst: &mut [u8]| {
        BC7_SCRATCH_BAND.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let needed = t.image_size_x * t.band_vis_px_h * 4;
            if scratch.len() < needed {
                scratch.resize(needed, 0);
            }
            let band_rgba = &mut scratch[..needed];
            let _ = decode_slice_rows(
                data,
                band_rgba,
                t.slice_start_block,
                t.image_size_x,
                t.image_size_y,
                t.block_count_x,
                t.start_by,
                t.end_by,
                block_width,
                block_height,
            );
            crate::encoders::bc7::encode_block_rows_band(
                band_rgba,
                dst,
                t.image_size_x,
                t.band_vis_px_h,
                t.bc7_bw,
                t.bc7_rows,
            );
        });
    };

    const PARALLEL_BLOCK_THRESHOLD: usize = 128;
    if total_block_count < PARALLEL_BLOCK_THRESHOLD
        || tasks.len() <= 1
        || crate::worker_pool::worker_threads() <= 1
    {
        for t in &tasks {
            run_task(t, &mut output[t.out_off..t.out_off + t.out_len]);
        }
        return output;
    }

    #[derive(Clone, Copy)]
    struct SendMutPtr(*mut u8);
    // SAFETY: Every `Bc7StripTask` targets a strictly disjoint `[out_off..out_off + out_len)`
    // byte range within `output`.
    unsafe impl Send for SendMutPtr {}
    unsafe impl Sync for SendMutPtr {}

    let out_ptr = SendMutPtr(output.as_mut_ptr());
    crate::worker_pool::parallel_for(tasks.len(), |idx| {
        let t = &tasks[idx];
        let ptr = out_ptr;
        // SAFETY: Strip intervals are strictly non-overlapping within `0..out_size`.
        let dst = unsafe { std::slice::from_raw_parts_mut(ptr.0.add(t.out_off), t.out_len) };
        run_task(t, dst);
    });

    output
}

#[allow(clippy::too_many_arguments)]
fn decode_slice_rows(
    data: &[u8],
    band: &mut [u8],
    slice_start_block: usize,
    image_size_x: usize,
    image_size_y: usize,
    block_count_x: usize,
    start_by: usize,
    end_by: usize,
    block_width: usize,
    block_height: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let stride = image_size_x * 4;
    let texel_count = block_width * block_height;
    let mut local_ok = true;
    let mut decompressed = [0u32; 144];

    for by in start_by..end_by {
        let y_in_band = (by - start_by) * block_height;
        let out_px_y = ((by * block_height) + block_height)
            .min(image_size_y)
            .saturating_sub(by * block_height);
        for bx in 0..block_count_x {
            let local_idx = by * block_count_x + bx;
            let global_idx = slice_start_block + local_idx;
            let input_block = read_block_16(data, global_idx * 16);
            if decompress_block_with_simd(
                input_block,
                &mut decompressed,
                block_width,
                block_height,
                use_avx2,
            )
            .is_err()
            {
                decompressed[..texel_count].fill(0);
                local_ok = false;
            }
            let pixel_x = bx * block_width;
            let out_px_x = (pixel_x + block_width)
                .min(image_size_x)
                .saturating_sub(pixel_x);
            let mut out_off = y_in_band * stride + pixel_x * 4;
            let mut in_row = 0usize;
            for _ in 0..out_px_y {
                let src_row = &decompressed[in_row..in_row + out_px_x];
                let dst_row = &mut band[out_off..out_off + out_px_x * 4];
                for (&word, dst_px) in src_row.iter().zip(dst_row.chunks_exact_mut(4)) {
                    dst_px.copy_from_slice(&word.to_le_bytes());
                }
                in_row += block_width;
                out_off += stride;
            }
        }
    }
    local_ok
}

#[inline(always)]
fn read_block_16(input: &[u8], offset: usize) -> [u8; 16] {
    let mut block = [0u8; 16];
    match input.get(offset..) {
        Some(src) if src.len() >= 16 => block.copy_from_slice(&src[..16]),
        Some(src) => block[..src.len()].copy_from_slice(src),
        None => {}
    }
    block
}

// =========================================================================
// Precomputed standard 2D footprint tables (partitions + bilinear infill)
// =========================================================================

const STANDARD_FOOTPRINTS: [(usize, usize); 14] = [
    (4, 4),
    (5, 4),
    (5, 5),
    (6, 5),
    (6, 6),
    (8, 5),
    (8, 6),
    (8, 8),
    (10, 5),
    (10, 6),
    (10, 8),
    (10, 10),
    (12, 10),
    (12, 12),
];

#[inline(always)]
const fn footprint_index(block_width: usize, block_height: usize) -> Option<usize> {
    match (block_width, block_height) {
        (4, 4) => Some(0),
        (5, 4) => Some(1),
        (5, 5) => Some(2),
        (6, 5) => Some(3),
        (6, 6) => Some(4),
        (8, 5) => Some(5),
        (8, 6) => Some(6),
        (8, 8) => Some(7),
        (10, 5) => Some(8),
        (10, 6) => Some(9),
        (10, 8) => Some(10),
        (10, 10) => Some(11),
        (12, 10) => Some(12),
        (12, 12) => Some(13),
        _ => None,
    }
}

/// Lazily initialized 2D partition tables for each of the 14 standard ASTC
/// footprints (`3 * 1024 * (bw * bh)` bytes per footprint; ~2.56 MiB max if all
/// 14 footprints are used, ~192 KiB for 8x8 alone).
static PARTITION_TABLES: [OnceLock<Box<[u8]>>; 14] = [const { OnceLock::new() }; 14];

fn build_partition_table(block_width: usize, block_height: usize) -> Box<[u8]> {
    let texel_count = block_width * block_height;
    let mut table = vec![0u8; 3 * 1024 * texel_count].into_boxed_slice();
    for part_count in 2..=4i32 {
        let part_base = ((part_count as usize) - 2) * 1024 * texel_count;
        for seed in 0..1024i32 {
            let off = part_base + (seed as usize) * texel_count;
            fill_2d_partitions(
                &mut table[off..off + texel_count],
                block_width,
                block_height,
                seed,
                part_count,
            );
        }
    }
    table
}

#[inline]
fn get_partition_slice(
    block_width: usize,
    block_height: usize,
    number_partitions: i32,
    partition_index: i32,
    fallback_buf: &mut [u8; 144],
) -> &[u8] {
    let texel_count = block_width * block_height;
    if let Some(fp) = footprint_index(block_width, block_height) {
        let table =
            PARTITION_TABLES[fp].get_or_init(|| build_partition_table(block_width, block_height));
        let base =
            (((number_partitions as usize) - 2) * 1024 + (partition_index as usize)) * texel_count;
        return &table[base..base + texel_count];
    }
    fill_2d_partitions(
        &mut fallback_buf[..texel_count],
        block_width,
        block_height,
        partition_index,
        number_partitions,
    );
    &fallback_buf[..texel_count]
}

const fn build_infill_offsets() -> ([usize; 14], usize) {
    let mut offsets = [0usize; 14];
    let mut acc = 0usize;
    let mut i = 0;
    while i < 14 {
        offsets[i] = acc;
        let (bw, bh) = STANDARD_FOOTPRINTS[i];
        acc += (bw - 1) * (bh - 1);
        i += 1;
    }
    (offsets, acc)
}

const INFILL_LAYOUT: ([usize; 14], usize) = build_infill_offsets();
const INFILL_FP_BASE: [usize; 14] = INFILL_LAYOUT.0;
const INFILL_TOTAL_SLOTS: usize = INFILL_LAYOUT.1;

/// Structure-of-Arrays bilinear weight infill table for one
/// `(block_width, block_height, grid_width, grid_height)` tuple.
///
/// `data` stores 8 contiguous arrays of length `stride` (`texel_count` padded
/// up to a multiple of 16, always `<= 144`): `[idx0, idx1, idx2, idx3, w0, w1,
/// w2, w3]`. Padding lanes hold `idx = 0, w = 0`.
struct InfillTable {
    data: Box<[u8]>,
    stride: usize,
}

static INFILL_TABLES: [OnceLock<InfillTable>; INFILL_TOTAL_SLOTS] =
    [const { OnceLock::new() }; INFILL_TOTAL_SLOTS];

fn build_infill_table(
    block_width: usize,
    block_height: usize,
    grid_width: usize,
    grid_height: usize,
) -> InfillTable {
    let texel_count = block_width * block_height;
    let stride = texel_count.div_ceil(16) * 16;
    let mut data = vec![0u8; 8 * stride].into_boxed_slice();

    let ds = (1024 + block_width as i32 / 2) / (block_width as i32 - 1);
    let dt = (1024 + block_height as i32 / 2) / (block_height as i32 - 1);
    let gw_i32 = grid_width as i32;
    let gh_i32 = grid_height as i32;
    let wxh = grid_width * grid_height;

    for t in 0..block_height {
        let ct = dt * t as i32;
        let gt = (ct * (gh_i32 - 1) + 32) >> 6;
        let jt = gt >> 4;
        let ft = gt & 0x0F;

        for s in 0..block_width {
            let cs = ds * s as i32;
            let gs = (cs * (gw_i32 - 1) + 32) >> 6;
            let js = gs >> 4;
            let fs = gs & 0x0F;

            let w11 = (fs * ft + 8) >> 4;
            let v0 = (js + jt * gw_i32) as usize;
            let k = t * block_width + s;

            if v0 < wxh {
                data[k] = v0 as u8;
                data[4 * stride + k] = (16 - fs - ft + w11) as u8;

                if v0 + 1 < wxh {
                    data[stride + k] = (v0 + 1) as u8;
                    data[5 * stride + k] = (fs - w11) as u8;
                }
            }

            if v0 + grid_width < wxh {
                data[2 * stride + k] = (v0 + grid_width) as u8;
                data[6 * stride + k] = (ft - w11) as u8;

                if v0 + grid_width + 1 < wxh {
                    data[3 * stride + k] = (v0 + grid_width + 1) as u8;
                    data[7 * stride + k] = w11 as u8;
                }
            }
        }
    }

    InfillTable { data, stride }
}

// =========================================================================
// Precomputed 11-bit block-mode lookup table (ASTC spec Table C.2.8)
// =========================================================================

#[derive(Clone, Copy, Default)]
struct BlockModeInfo {
    width: u8,
    height: u8,
    max_weight: u8,
    packed_bit_size: u16,
    dual_plane: bool,
    error: bool,
}

const fn decode_block_mode_const(mode_bits: i32) -> BlockModeInfo {
    let err = BlockModeInfo {
        width: 0,
        height: 0,
        max_weight: 0,
        packed_bit_size: 0,
        dual_plane: false,
        error: true,
    };

    if (mode_bits & 0xF) == 0 {
        return err;
    }

    if (mode_bits & 0x3) == 0 && (mode_bits & 0x1C0) == 0x1C0 {
        return err;
    }

    let layout = if (mode_bits & 0x1) != 0 || (mode_bits & 0x2) != 0 {
        if (mode_bits & 0x8) != 0 {
            if (mode_bits & 0x4) != 0 {
                if (mode_bits & 0x100) != 0 { 4 } else { 3 }
            } else {
                2
            }
        } else if (mode_bits & 0x4) != 0 {
            1
        } else {
            0
        }
    } else if (mode_bits & 0x100) != 0 {
        if (mode_bits & 0x80) != 0 {
            if (mode_bits & 0x20) != 0 { 8 } else { 7 }
        } else {
            9
        }
    } else if (mode_bits & 0x80) != 0 {
        6
    } else {
        5
    };

    let mut r = (mode_bits >> 4) & 1;
    if layout < 5 {
        r |= (mode_bits & 0x3) << 1;
    } else {
        r |= (mode_bits & 0xC) >> 1;
    }

    let (width, height) = match layout {
        0 => (((mode_bits >> 7) & 0x3) + 4, ((mode_bits >> 5) & 0x3) + 2),
        1 => (((mode_bits >> 7) & 0x3) + 8, ((mode_bits >> 5) & 0x3) + 2),
        2 => (((mode_bits >> 5) & 0x3) + 2, ((mode_bits >> 7) & 0x3) + 8),
        3 => (((mode_bits >> 5) & 0x3) + 2, ((mode_bits >> 7) & 0x1) + 6),
        4 => (((mode_bits >> 7) & 0x1) + 2, ((mode_bits >> 5) & 0x3) + 2),
        5 => (12, ((mode_bits >> 5) & 0x3) + 2),
        6 => (((mode_bits >> 5) & 0x3) + 2, 12),
        7 => (6, 10),
        8 => (10, 6),
        9 => (((mode_bits >> 5) & 0x3) + 6, ((mode_bits >> 9) & 0x3) + 6),
        _ => return err,
    };

    let d = (layout != 9) && ((mode_bits & 0x400) != 0);
    let h = (layout != 9) && ((mode_bits & 0x200) != 0);

    const HIGH_MAX_WEIGHTS: [u8; 6] = [9, 11, 15, 19, 23, 31];
    const LOW_MAX_WEIGHTS: [u8; 6] = [1, 2, 3, 4, 5, 7];
    let max_weight = if h {
        HIGH_MAX_WEIGHTS[(r - 2) as usize]
    } else {
        LOW_MAX_WEIGHTS[(r - 2) as usize]
    };

    let mut num_weight_values = width * height;
    if d {
        num_weight_values *= 2;
    }
    let packed_bit_size =
        IntegerEncoded::create_encoding(max_weight as i32).get_bit_length(num_weight_values);

    BlockModeInfo {
        width: width as u8,
        height: height as u8,
        max_weight,
        packed_bit_size: packed_bit_size as u16,
        dual_plane: d,
        error: false,
    }
}

const fn build_block_mode_table() -> [BlockModeInfo; 2048] {
    let mut table = [BlockModeInfo {
        width: 0,
        height: 0,
        max_weight: 0,
        packed_bit_size: 0,
        dual_plane: false,
        error: true,
    }; 2048];
    let mut i = 0;
    while i < 2048 {
        table[i] = decode_block_mode_const(i as i32);
        i += 1;
    }
    table
}

const BLOCK_MODE_TABLE: [BlockModeInfo; 2048] = build_block_mode_table();

#[derive(Clone, Copy, Default)]
struct TexelWeightParams {
    width: i32,
    height: i32,
    max_weight: i32,
    packed_bit_size: i32,
    dual_plane: bool,
    error: bool,
    void_extent_ldr: bool,
    void_extent_hdr: bool,
}

#[inline]
fn decompress_block_with_simd(
    input_block: [u8; 16],
    output_buffer: &mut [u32; 144],
    block_width: usize,
    block_height: usize,
    use_avx2: bool,
) -> Result<(), DecodeError> {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx2;

    let mut bit_stream = BitStream128::reader(input_block);

    let texel_params = decode_block_info(&mut bit_stream);

    if texel_params.error {
        return Err(DecodeError::InvalidBlockMode);
    }

    if texel_params.void_extent_ldr {
        fill_void_extent_ldr(&mut bit_stream, output_buffer, block_width, block_height);
        return Ok(());
    }

    if texel_params.void_extent_hdr {
        return Err(DecodeError::HdrVoidExtent);
    }

    if texel_params.width as usize > block_width {
        return Err(DecodeError::WeightGridTooWide);
    }

    if texel_params.height as usize > block_height {
        return Err(DecodeError::WeightGridTooTall);
    }

    // Read num partitions
    let number_partitions = bit_stream.read_bits(2) + 1;
    debug_assert!(number_partitions <= 4);

    if number_partitions == 4 && texel_params.dual_plane {
        return Err(DecodeError::DualPlaneWithFourPartitions);
    }

    // Determine partitions, partition index, and colour endpoint modes.
    let mut color_endpoint_mode = [0u32; 4];
    let mut base_color_endpoint_mode: u32 = 0;
    let partition_index;

    if number_partitions == 1 {
        color_endpoint_mode[0] = bit_stream.read_bits(4) as u32;
        partition_index = 0;
    } else {
        partition_index = bit_stream.read_bits(10);
        base_color_endpoint_mode = bit_stream.read_bits(6) as u32;
    }

    let base_mode = base_color_endpoint_mode & 3;

    // Remaining bits are colour endpoint data.
    let packed_bit_size = texel_params.packed_bit_size;
    let mut remaining_bits = bit_stream.bits_left() - packed_bit_size;

    // Consider extra bits prior to texel data.
    let extra_color_endpoint_mode_bits = if base_mode != 0 {
        match number_partitions {
            2 => 2,
            3 => 5,
            4 => 8,
            _ => {
                debug_assert!(false, "unexpected partition count");
                0
            }
        }
    } else {
        0
    };

    remaining_bits -= extra_color_endpoint_mode_bits;

    // Do we have a dual plane situation?
    let plane_selector_bits = if texel_params.dual_plane { 2 } else { 0 };
    remaining_bits -= plane_selector_bits;

    // Extract colour data in O(1) directly from the 128-bit stream.
    let color_data_bits = remaining_bits;
    let mut color_endpoint_stream = bit_stream.split_bits(color_data_bits);

    // Read the plane selection bits.
    let plane_indices = bit_stream.read_bits(plane_selector_bits);

    // Read the rest of the CEM.
    if base_mode != 0 {
        let extra_color_endpoint_mode = bit_stream.read_bits(extra_color_endpoint_mode_bits) as u32;
        let mut temp_color_endpoint_mode =
            (extra_color_endpoint_mode << 6) | base_color_endpoint_mode;
        temp_color_endpoint_mode >>= 2;

        let mut c = [false; 4];
        for c in c.iter_mut().take(number_partitions as usize) {
            *c = (temp_color_endpoint_mode & 1) != 0;
            temp_color_endpoint_mode >>= 1;
        }

        let mut m = [0u8; 4];
        for m in m.iter_mut().take(number_partitions as usize) {
            *m = (temp_color_endpoint_mode & 3) as u8;
            temp_color_endpoint_mode >>= 2;
            debug_assert!(*m <= 3);
        }

        for i in 0..number_partitions as usize {
            color_endpoint_mode[i] = base_mode;
            if !c[i] {
                color_endpoint_mode[i] -= 1;
            }
            color_endpoint_mode[i] <<= 2;
            color_endpoint_mode[i] |= u32::from(m[i]);
        }
    } else if number_partitions > 1 {
        let temp_color_endpoint_mode = base_color_endpoint_mode >> 2;
        for mode in color_endpoint_mode
            .iter_mut()
            .take(number_partitions as usize)
        {
            *mode = temp_color_endpoint_mode;
        }
    }

    for mode in color_endpoint_mode.iter().take(number_partitions as usize) {
        debug_assert!(*mode < 16);
    }

    // Decode colour endpoint values using O(1) range lookup + LUT dequantization.
    let mut color_values = [0i32; 32];
    decode_color_values(
        &mut color_values,
        &mut color_endpoint_stream,
        &color_endpoint_mode,
        number_partitions,
        color_data_bits,
    )?;

    let mut end_points = [[AstcPixel::default(); 2]; 4];
    let mut color_values_position = 0;

    for i in 0..number_partitions as usize {
        compute_endpoints(
            &mut end_points[i],
            &color_values,
            color_endpoint_mode[i],
            &mut color_values_position,
        )?;
    }

    // Reverse the 128-bit block bit-for-bit and mask off non-weight high bits.
    // Equivalent to reversing all 16 bytes + every bit in each byte and
    // checking `clear_byte_start = (packed_bit_size >> 3) + 1 in 1..=16`.
    if !(0..128).contains(&packed_bit_size) {
        return Err(DecodeError::MalformedWeightData);
    }
    let weight_mask = (1u128 << (packed_bit_size as u32)) - 1;
    let weight_bits = u128::from_le_bytes(input_block).reverse_bits() & weight_mask;
    let mut weight_bit_stream = BitStream128::from_u128(weight_bits, 128);

    // Blocks can be at most 12x12, so we can have as many as 144 weights.
    let mut weights = [[0i16; 144]; 2];
    unquantize_texel_weights(
        &mut weights,
        &mut weight_bit_stream,
        &texel_params,
        block_width,
        block_height,
        use_avx2,
    )?;

    // Interpolate and generate the final decoded RGBA8 texels.
    let texel_count = block_width * block_height;
    let dual_plane_channel = if texel_params.dual_plane {
        ((plane_indices + 1) & 3) as usize
    } else {
        usize::MAX
    };

    if number_partitions == 1 {
        let ep0 = end_points[0][0].components();
        let ep1 = end_points[0][1].components();

        #[cfg(target_arch = "x86_64")]
        if use_avx2 && texel_count >= 16 {
            if dual_plane_channel >= 4 {
                // SAFETY: `use_avx2` verified AVX2 support, `texel_count` is in
                // `16..=144`, endpoint components are in `0..=255`, and all
                // interpolated weights are in `0..=64`.
                unsafe {
                    simd::interpolate_1part_single_avx2(
                        output_buffer,
                        &weights[0],
                        ep0,
                        ep1,
                        texel_count,
                    );
                }
            } else {
                // SAFETY: Same invariants as above, with `dual_plane_channel < 4`.
                unsafe {
                    simd::interpolate_1part_dual_avx2(
                        output_buffer,
                        &weights[0],
                        &weights[1],
                        ep0,
                        ep1,
                        dual_plane_channel,
                        texel_count,
                    );
                }
            }
            return Ok(());
        }

        interpolate_1part_scalar(
            output_buffer,
            &weights[0],
            &weights[1],
            ep0,
            ep1,
            dual_plane_channel,
            texel_count,
        );
    } else {
        let mut part_fallback = [0u8; 144];
        let partitions = get_partition_slice(
            block_width,
            block_height,
            number_partitions,
            partition_index,
            &mut part_fallback,
        );
        let ep_arr = [
            [end_points[0][0].components(), end_points[0][1].components()],
            [end_points[1][0].components(), end_points[1][1].components()],
            [end_points[2][0].components(), end_points[2][1].components()],
            [end_points[3][0].components(), end_points[3][1].components()],
        ];

        #[cfg(target_arch = "x86_64")]
        if use_avx2 && texel_count >= 16 {
            // SAFETY: `use_avx2` verified AVX2 support, `texel_count` is in
            // `16..=144`, `partitions.len() == texel_count` with values in
            // `0..=3`, endpoint components are in `0..=255`, and weights are in
            // `0..=64`.
            unsafe {
                simd::interpolate_multipart_avx2(
                    output_buffer,
                    &weights[0],
                    &weights[1],
                    partitions,
                    &ep_arr,
                    dual_plane_channel,
                    texel_count,
                );
            }
            return Ok(());
        }

        interpolate_multipart_scalar(
            output_buffer,
            &weights[0],
            &weights[1],
            partitions,
            &ep_arr,
            dual_plane_channel,
            texel_count,
        );
    }

    Ok(())
}

/// Exact integer channel interpolation:
/// `s = c0 * 64 + (c1 - c0) * w = c0 * (64 - w) + c1 * w` (in `0..=16320`)
/// `out = (s + 32 - (s >> 13)) >> 6` (in `0..=255`).
///
/// Mathematically bit-identical across all 4,259,840 `(c0, c1, w)` triples to
/// `final_component = (REPLICATE_8_16[c0] * (64 - w) + REPLICATE_8_16[c1] * w + 32) / 64`
/// followed by `if final_component == 65535 { 255 } else { (255.0 * (f64::from(final_component) / 65536.0) + 0.5) as i32 }`.
#[inline(always)]
fn interp_from_base(c0_x64: i32, dc: i32, w: i32) -> u32 {
    let s = c0_x64 + dc * w;
    ((s + 32 - (s >> 13)) >> 6) as u32
}

fn interpolate_1part_scalar(
    output_buffer: &mut [u32; 144],
    weights0: &[i16; 144],
    weights1: &[i16; 144],
    ep0: [i16; 4],
    ep1: [i16; 4],
    dual_plane_channel: usize,
    texel_count: usize,
) {
    let a0 = i32::from(ep0[0]);
    let r0 = i32::from(ep0[1]);
    let g0 = i32::from(ep0[2]);
    let b0 = i32::from(ep0[3]);
    let da = i32::from(ep1[0]) - a0;
    let dr = i32::from(ep1[1]) - r0;
    let dg = i32::from(ep1[2]) - g0;
    let db = i32::from(ep1[3]) - b0;
    let a0_64 = a0 << 6;
    let r0_64 = r0 << 6;
    let g0_64 = g0 << 6;
    let b0_64 = b0 << 6;

    if dual_plane_channel >= 4 {
        for (out, &w) in output_buffer[..texel_count]
            .iter_mut()
            .zip(&weights0[..texel_count])
        {
            let wi = i32::from(w);
            let r = interp_from_base(r0_64, dr, wi);
            let g = interp_from_base(g0_64, dg, wi);
            let b = interp_from_base(b0_64, db, wi);
            let a = interp_from_base(a0_64, da, wi);
            *out = r | (g << 8) | (b << 16) | (a << 24);
        }
    } else {
        for i in 0..texel_count {
            let w0 = i32::from(weights0[i]);
            let w1 = i32::from(weights1[i]);
            let wa = if dual_plane_channel == 0 { w1 } else { w0 };
            let wr = if dual_plane_channel == 1 { w1 } else { w0 };
            let wg = if dual_plane_channel == 2 { w1 } else { w0 };
            let wb = if dual_plane_channel == 3 { w1 } else { w0 };
            let r = interp_from_base(r0_64, dr, wr);
            let g = interp_from_base(g0_64, dg, wg);
            let b = interp_from_base(b0_64, db, wb);
            let a = interp_from_base(a0_64, da, wa);
            output_buffer[i] = r | (g << 8) | (b << 16) | (a << 24);
        }
    }
}

fn interpolate_multipart_scalar(
    output_buffer: &mut [u32; 144],
    weights0: &[i16; 144],
    weights1: &[i16; 144],
    partitions: &[u8],
    end_points: &[[[i16; 4]; 2]; 4],
    dual_plane_channel: usize,
    texel_count: usize,
) {
    let mut base = [[0i32; 4]; 4];
    let mut delta = [[0i32; 4]; 4];
    for p in 0..4 {
        for ch in 0..4 {
            let c0 = i32::from(end_points[p][0][ch]);
            let c1 = i32::from(end_points[p][1][ch]);
            base[p][ch] = c0 << 6;
            delta[p][ch] = c1 - c0;
        }
    }

    if dual_plane_channel >= 4 {
        for i in 0..texel_count {
            let p = usize::from(partitions[i]);
            let w = i32::from(weights0[i]);
            let r = interp_from_base(base[p][1], delta[p][1], w);
            let g = interp_from_base(base[p][2], delta[p][2], w);
            let b = interp_from_base(base[p][3], delta[p][3], w);
            let a = interp_from_base(base[p][0], delta[p][0], w);
            output_buffer[i] = r | (g << 8) | (b << 16) | (a << 24);
        }
    } else {
        for i in 0..texel_count {
            let p = usize::from(partitions[i]);
            let w0 = i32::from(weights0[i]);
            let w1 = i32::from(weights1[i]);
            let wa = if dual_plane_channel == 0 { w1 } else { w0 };
            let wr = if dual_plane_channel == 1 { w1 } else { w0 };
            let wg = if dual_plane_channel == 2 { w1 } else { w0 };
            let wb = if dual_plane_channel == 3 { w1 } else { w0 };
            let r = interp_from_base(base[p][1], delta[p][1], wr);
            let g = interp_from_base(base[p][2], delta[p][2], wg);
            let b = interp_from_base(base[p][3], delta[p][3], wb);
            let a = interp_from_base(base[p][0], delta[p][0], wa);
            output_buffer[i] = r | (g << 8) | (b << 16) | (a << 24);
        }
    }
}

fn fill_2d_partitions(
    out: &mut [u8],
    block_width: usize,
    block_height: usize,
    seed_in: i32,
    partition_count: i32,
) {
    debug_assert!((2..=4).contains(&partition_count));
    debug_assert_eq!(out.len(), block_width * block_height);

    let is_small_block = (block_width * block_height) < 32;
    let seed = seed_in + (partition_count - 1) * 1024;
    let right_num = hash52(seed as u32);

    let mut seed01 = right_num & 0xF;
    let mut seed02 = (right_num >> 4) & 0xF;
    let mut seed03 = (right_num >> 8) & 0xF;
    let mut seed04 = (right_num >> 12) & 0xF;
    let mut seed05 = (right_num >> 16) & 0xF;
    let mut seed06 = (right_num >> 20) & 0xF;
    let mut seed07 = (right_num >> 24) & 0xF;
    let mut seed08 = (right_num >> 28) & 0xF;

    seed01 *= seed01;
    seed02 *= seed02;
    seed03 *= seed03;
    seed04 *= seed04;
    seed05 *= seed05;
    seed06 *= seed06;
    seed07 *= seed07;
    seed08 *= seed08;

    let (seed_hash_1, seed_hash_2) = if (seed & 1) != 0 {
        (
            if (seed & 2) != 0 { 4 } else { 5 },
            if partition_count == 3 { 6 } else { 5 },
        )
    } else {
        (
            if partition_count == 3 { 6 } else { 5 },
            if (seed & 2) != 0 { 4 } else { 5 },
        )
    };

    seed01 >>= seed_hash_1;
    seed02 >>= seed_hash_2;
    seed03 >>= seed_hash_1;
    seed04 >>= seed_hash_2;
    seed05 >>= seed_hash_1;
    seed06 >>= seed_hash_2;
    seed07 >>= seed_hash_1;
    seed08 >>= seed_hash_2;

    let r14 = right_num >> 14;
    let r10 = right_num >> 10;
    let r06 = right_num >> 6;
    let r02 = right_num >> 2;

    let shift = i32::from(is_small_block);
    let mut idx = 0;
    for j in 0..block_height {
        let y = (j as i32) << shift;
        let ay = seed02 * y + r14;
        let by = seed04 * y + r10;
        let cy = seed06 * y + r06;
        let dy = seed08 * y + r02;

        for i in 0..block_width {
            let x = (i as i32) << shift;
            let a = (seed01 * x + ay) & 0x3F;
            let b = (seed03 * x + by) & 0x3F;
            let c = if partition_count < 3 {
                0
            } else {
                (seed05 * x + cy) & 0x3F
            };
            let d = if partition_count < 4 {
                0
            } else {
                (seed07 * x + dy) & 0x3F
            };

            out[idx] = if a >= b && a >= c && a >= d {
                0
            } else if b >= c && b >= d {
                1
            } else if c >= d {
                2
            } else {
                3
            };
            idx += 1;
        }
    }
}

fn hash52(mut val: u32) -> i32 {
    val ^= val >> 15;
    val = val.wrapping_sub(val << 17);
    val = val.wrapping_add(val << 7);
    val = val.wrapping_add(val << 4);
    val ^= val >> 5;
    val = val.wrapping_add(val << 16);
    val ^= val >> 7;
    val ^= val >> 3;
    val ^= val << 6;
    val ^= val >> 17;

    val as i32
}

fn unquantize_texel_weights(
    output_buffer: &mut [[i16; 144]; 2],
    weight_bit_stream: &mut BitStream128,
    texel_params: &TexelWeightParams,
    block_width: usize,
    block_height: usize,
    use_avx2: bool,
) -> Result<(), DecodeError> {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx2;

    let grid_w = texel_params.width as usize;
    let grid_h = texel_params.height as usize;
    let grid_count = grid_w * grid_h;

    let mut unquantized = [[0u8; 144]; 2];
    decode_weights_fast(
        &mut unquantized,
        weight_bit_stream,
        texel_params.max_weight,
        grid_count,
        texel_params.dual_plane,
    )?;

    let plane_scale = if texel_params.dual_plane { 2 } else { 1 };

    // Fast path: 1:1 grid-to-block mapping (exact identity for all ASTC
    // dimensions 2..=12 except non-standard dimension 11).
    if grid_w == block_width && grid_h == block_height && block_width != 11 && block_height != 11 {
        for plane in 0..plane_scale {
            for (dst, &src) in output_buffer[plane][..grid_count]
                .iter_mut()
                .zip(&unquantized[plane][..grid_count])
            {
                *dst = i16::from(src);
            }
        }
        return Ok(());
    }

    // Standard footprint: use lazily precomputed bilinear weight infill table.
    if let Some(fp) = footprint_index(block_width, block_height) {
        let slot = INFILL_FP_BASE[fp] + (grid_w - 2) * (block_height - 1) + (grid_h - 2);
        let table = INFILL_TABLES[slot]
            .get_or_init(|| build_infill_table(block_width, block_height, grid_w, grid_h));

        #[cfg(target_arch = "x86_64")]
        if use_avx2 && grid_count <= 64 {
            for plane in 0..plane_scale {
                // SAFETY: `use_avx2` verified AVX2 support, `table.stride` is a
                // non-zero multiple of 16 `<= 144`, `table.data.len() == 8 *
                // table.stride`, and `grid_count <= 64` with all table indices
                // strictly `< grid_count`.
                unsafe {
                    simd::infill_weights_avx2(
                        &mut output_buffer[plane],
                        &unquantized[plane],
                        &table.data,
                        table.stride,
                        grid_count,
                    );
                }
            }
            return Ok(());
        }

        let texel_count = block_width * block_height;
        for plane in 0..plane_scale {
            apply_infill_table_scalar(
                &mut output_buffer[plane],
                &unquantized[plane],
                table,
                texel_count,
            );
        }
        return Ok(());
    }

    // Fallback for non-standard block footprints (still bit-exact).
    for plane in 0..plane_scale {
        apply_infill_fallback(
            &mut output_buffer[plane],
            &unquantized[plane],
            block_width,
            block_height,
            grid_w,
            grid_h,
        );
    }

    Ok(())
}

fn apply_infill_table_scalar(
    dst: &mut [i16; 144],
    src: &[u8; 144],
    table: &InfillTable,
    texel_count: usize,
) {
    let s = table.stride;
    let d = &table.data;
    let idx0 = &d[..s];
    let idx1 = &d[s..2 * s];
    let idx2 = &d[2 * s..3 * s];
    let idx3 = &d[3 * s..4 * s];
    let w0 = &d[4 * s..5 * s];
    let w1 = &d[5 * s..6 * s];
    let w2 = &d[6 * s..7 * s];
    let w3 = &d[7 * s..8 * s];

    for k in 0..texel_count {
        let weight = 8
            + i32::from(src[usize::from(idx0[k])]) * i32::from(w0[k])
            + i32::from(src[usize::from(idx1[k])]) * i32::from(w1[k])
            + i32::from(src[usize::from(idx2[k])]) * i32::from(w2[k])
            + i32::from(src[usize::from(idx3[k])]) * i32::from(w3[k]);
        dst[k] = (weight >> 4) as i16;
    }
}

fn apply_infill_fallback(
    dst: &mut [i16; 144],
    src: &[u8; 144],
    block_width: usize,
    block_height: usize,
    grid_width: usize,
    grid_height: usize,
) {
    let ds = (1024 + block_width as i32 / 2) / (block_width as i32 - 1);
    let dt = (1024 + block_height as i32 / 2) / (block_height as i32 - 1);
    let gw = grid_width as i32;
    let gh = grid_height as i32;
    let wxh = grid_width * grid_height;

    for t in 0..block_height {
        for s in 0..block_width {
            let cs = ds * s as i32;
            let ct = dt * t as i32;

            let gs = (cs * (gw - 1) + 32) >> 6;
            let gt = (ct * (gh - 1) + 32) >> 6;

            let js = gs >> 4;
            let fs = gs & 0xF;

            let jt = gt >> 4;
            let ft = gt & 0x0F;

            let w11 = (fs * ft + 8) >> 4;
            let v0 = (js + jt * gw) as usize;
            let mut weight = 8;

            if v0 < wxh {
                weight += i32::from(src[v0]) * (16 - fs - ft + w11);

                if v0 + 1 < wxh {
                    weight += i32::from(src[v0 + 1]) * (fs - w11);
                }
            }

            if v0 + grid_width < wxh {
                weight += i32::from(src[v0 + grid_width]) * (ft - w11);

                if v0 + grid_width + 1 < wxh {
                    weight += i32::from(src[v0 + grid_width + 1]) * w11;
                }
            }

            dst[t * block_width + s] = (weight >> 4) as i16;
        }
    }
}

#[inline(always)]
fn take<const N: usize>(color_values: &[i32], position: &mut usize) -> [i32; N] {
    let mut out = [0i32; N];
    out.copy_from_slice(&color_values[*position..*position + N]);
    *position += N;
    out
}

fn compute_endpoints(
    end_points: &mut [AstcPixel; 2],
    color_values: &[i32],
    color_endpoint_mode: u32,
    position: &mut usize,
) -> Result<(), DecodeError> {
    match color_endpoint_mode {
        0 => {
            let val = take::<2>(color_values, position);

            end_points[0] = AstcPixel::new(0xFF, val[0], val[0], val[0]);
            end_points[1] = AstcPixel::new(0xFF, val[1], val[1], val[1]);
        }

        1 => {
            let val = take::<2>(color_values, position);
            let l0 = (val[0] >> 2) | (val[1] & 0xC0);
            let l1 = (l0 + (val[1] & 0x3F)).min(0xFF);

            end_points[0] = AstcPixel::new(0xFF, l0, l0, l0);
            end_points[1] = AstcPixel::new(0xFF, l1, l1, l1);
        }

        4 => {
            let val = take::<4>(color_values, position);

            end_points[0] = AstcPixel::new(val[2], val[0], val[0], val[0]);
            end_points[1] = AstcPixel::new(val[3], val[1], val[1], val[1]);
        }

        5 => {
            let mut val = take::<4>(color_values, position);

            (val[1], val[0]) = bit_transfer_signed(val[1], val[0]);
            (val[3], val[2]) = bit_transfer_signed(val[3], val[2]);

            end_points[0] = AstcPixel::new(val[2], val[0], val[0], val[0]);
            end_points[1] = AstcPixel::new(
                val[2] + val[3],
                val[0] + val[1],
                val[0] + val[1],
                val[0] + val[1],
            );

            end_points[0].clamp_byte();
            end_points[1].clamp_byte();
        }

        6 => {
            let val = take::<4>(color_values, position);

            end_points[0] = AstcPixel::new(
                0xFF,
                (val[0] * val[3]) >> 8,
                (val[1] * val[3]) >> 8,
                (val[2] * val[3]) >> 8,
            );
            end_points[1] = AstcPixel::new(0xFF, val[0], val[1], val[2]);
        }

        8 => {
            let val = take::<6>(color_values, position);

            if val[1] + val[3] + val[5] >= val[0] + val[2] + val[4] {
                end_points[0] = AstcPixel::new(0xFF, val[0], val[2], val[4]);
                end_points[1] = AstcPixel::new(0xFF, val[1], val[3], val[5]);
            } else {
                end_points[0] = AstcPixel::blue_contract(0xFF, val[1], val[3], val[5]);
                end_points[1] = AstcPixel::blue_contract(0xFF, val[0], val[2], val[4]);
            }
        }

        9 => {
            let mut val = take::<6>(color_values, position);

            (val[1], val[0]) = bit_transfer_signed(val[1], val[0]);
            (val[3], val[2]) = bit_transfer_signed(val[3], val[2]);
            (val[5], val[4]) = bit_transfer_signed(val[5], val[4]);

            if val[1] + val[3] + val[5] >= 0 {
                end_points[0] = AstcPixel::new(0xFF, val[0], val[2], val[4]);
                end_points[1] =
                    AstcPixel::new(0xFF, val[0] + val[1], val[2] + val[3], val[4] + val[5]);
            } else {
                end_points[0] = AstcPixel::blue_contract(
                    0xFF,
                    val[0] + val[1],
                    val[2] + val[3],
                    val[4] + val[5],
                );
                end_points[1] = AstcPixel::blue_contract(0xFF, val[0], val[2], val[4]);
            }

            end_points[0].clamp_byte();
            end_points[1].clamp_byte();
        }

        10 => {
            let val = take::<6>(color_values, position);

            end_points[0] = AstcPixel::new(
                val[4],
                (val[0] * val[3]) >> 8,
                (val[1] * val[3]) >> 8,
                (val[2] * val[3]) >> 8,
            );
            end_points[1] = AstcPixel::new(val[5], val[0], val[1], val[2]);
        }

        12 => {
            let val = take::<8>(color_values, position);

            if val[1] + val[3] + val[5] >= val[0] + val[2] + val[4] {
                end_points[0] = AstcPixel::new(val[6], val[0], val[2], val[4]);
                end_points[1] = AstcPixel::new(val[7], val[1], val[3], val[5]);
            } else {
                end_points[0] = AstcPixel::blue_contract(val[7], val[1], val[3], val[5]);
                end_points[1] = AstcPixel::blue_contract(val[6], val[0], val[2], val[4]);
            }
        }

        13 => {
            let mut val = take::<8>(color_values, position);

            (val[1], val[0]) = bit_transfer_signed(val[1], val[0]);
            (val[3], val[2]) = bit_transfer_signed(val[3], val[2]);
            (val[5], val[4]) = bit_transfer_signed(val[5], val[4]);
            (val[7], val[6]) = bit_transfer_signed(val[7], val[6]);

            if val[1] + val[3] + val[5] >= 0 {
                end_points[0] = AstcPixel::new(val[6], val[0], val[2], val[4]);
                end_points[1] = AstcPixel::new(
                    val[7] + val[6],
                    val[0] + val[1],
                    val[2] + val[3],
                    val[4] + val[5],
                );
            } else {
                end_points[0] = AstcPixel::blue_contract(
                    val[6] + val[7],
                    val[0] + val[1],
                    val[2] + val[3],
                    val[4] + val[5],
                );
                end_points[1] = AstcPixel::blue_contract(val[6], val[0], val[2], val[4]);
            }

            end_points[0].clamp_byte();
            end_points[1].clamp_byte();
        }

        _ => return Err(DecodeError::UnsupportedEndpointMode),
    }

    Ok(())
}

fn decode_color_values(
    output_values: &mut [i32; 32],
    color_bit_stream: &mut BitStream128,
    modes: &[u32; 4],
    number_partitions: i32,
    number_bits_for_color_data: i32,
) -> Result<(), DecodeError> {
    // First figure out how many colour values we have.
    let mut number_values = 0;

    for mode in modes.iter().take(number_partitions as usize) {
        number_values += (((*mode >> 2) + 1) << 1) as i32;
    }

    // O(1) lookup of the smallest canonical range that fits within the colour bit budget.
    let range = lookup_color_range(number_values, number_bits_for_color_data);

    decode_color_values_fast(output_values, color_bit_stream, range, number_values)?;

    for value in output_values.iter().take(number_values as usize) {
        debug_assert!(*value <= 255);
    }

    Ok(())
}

fn fill_void_extent_ldr(
    bit_stream: &mut BitStream128,
    output_buffer: &mut [u32; 144],
    block_width: usize,
    block_height: usize,
) {
    // Don't actually care about the void extent, just read the bits.
    let _ = bit_stream.read_bits_u64(52);

    // Decode the RGBA components and renormalize them to the range [0, 255].
    let r = bit_stream.read_bits_u32(16);
    let g = bit_stream.read_bits_u32(16);
    let b = bit_stream.read_bits_u32(16);
    let a = bit_stream.read_bits_u32(16);

    let rgba = (r >> 8) | (g & 0xFF00) | ((b & 0xFF00) << 8) | ((a & 0xFF00) << 16);

    output_buffer[..block_width * block_height].fill(rgba);
}

#[inline(always)]
fn decode_block_info(bit_stream: &mut BitStream128) -> TexelWeightParams {
    let mode_bits = bit_stream.read_bits(11);

    // Does this match the void extent block mode?
    if (mode_bits & 0x01FF) == 0x1FC {
        let mut texel_params = TexelWeightParams::default();
        if (mode_bits & 0x200) != 0 {
            texel_params.void_extent_hdr = true;
        } else {
            texel_params.void_extent_ldr = true;
        }

        // Next two bits must be one.
        if (mode_bits & 0x400) == 0 || bit_stream.read_bits(1) == 0 {
            texel_params.error = true;
        }

        return texel_params;
    }

    let info = BLOCK_MODE_TABLE[mode_bits as usize];
    TexelWeightParams {
        width: i32::from(info.width),
        height: i32::from(info.height),
        max_weight: i32::from(info.max_weight),
        packed_bit_size: i32::from(info.packed_bit_size),
        dual_plane: info.dual_plane,
        error: info.error,
        void_extent_ldr: false,
        void_extent_hdr: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bits::{REPLICATE_8_16, replicate_1_7};
    use integer_encoded::Encoding;

    fn reverse_byte(b: u8) -> u8 {
        b.reverse_bits()
    }

    fn hex_to_bytes(hex: &str) -> Vec<u8> {
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect()
    }

    /// Reference `select_partition` from the original C# port for exhaustive
    /// validation of `PARTITION_TABLES`.
    fn reference_select_2d_partition(
        seed_in: i32,
        x_in: i32,
        y_in: i32,
        partition_count: i32,
        is_small_block: bool,
    ) -> i32 {
        if partition_count == 1 {
            return 0;
        }
        let (mut x, mut y) = (x_in, y_in);
        if is_small_block {
            x <<= 1;
            y <<= 1;
        }
        let seed = seed_in + (partition_count - 1) * 1024;
        let right_num = hash52(seed as u32);

        let mut seed01 = right_num & 0xF;
        let mut seed02 = (right_num >> 4) & 0xF;
        let mut seed03 = (right_num >> 8) & 0xF;
        let mut seed04 = (right_num >> 12) & 0xF;
        let mut seed05 = (right_num >> 16) & 0xF;
        let mut seed06 = (right_num >> 20) & 0xF;
        let mut seed07 = (right_num >> 24) & 0xF;
        let mut seed08 = (right_num >> 28) & 0xF;

        seed01 *= seed01;
        seed02 *= seed02;
        seed03 *= seed03;
        seed04 *= seed04;
        seed05 *= seed05;
        seed06 *= seed06;
        seed07 *= seed07;
        seed08 *= seed08;

        let (seed_hash_1, seed_hash_2) = if (seed & 1) != 0 {
            (
                if (seed & 2) != 0 { 4 } else { 5 },
                if partition_count == 3 { 6 } else { 5 },
            )
        } else {
            (
                if partition_count == 3 { 6 } else { 5 },
                if (seed & 2) != 0 { 4 } else { 5 },
            )
        };

        seed01 >>= seed_hash_1;
        seed02 >>= seed_hash_2;
        seed03 >>= seed_hash_1;
        seed04 >>= seed_hash_2;
        seed05 >>= seed_hash_1;
        seed06 >>= seed_hash_2;
        seed07 >>= seed_hash_1;
        seed08 >>= seed_hash_2;

        let a = (seed01 * x + seed02 * y + (right_num >> 14)) & 0x3F;
        let b = (seed03 * x + seed04 * y + (right_num >> 10)) & 0x3F;
        let mut c = (seed05 * x + seed06 * y + (right_num >> 6)) & 0x3F;
        let mut d = (seed07 * x + seed08 * y + (right_num >> 2)) & 0x3F;

        if partition_count < 4 {
            d = 0;
        }
        if partition_count < 3 {
            c = 0;
        }

        if a >= b && a >= c && a >= d {
            0
        } else if b >= c && b >= d {
            1
        } else if c >= d {
            2
        } else {
            3
        }
    }

    /// Reference f64 channel conversion for differential verification.
    fn reference_interp_channel_f64(c0: i16, c1: i16, weight: i16) -> u32 {
        let comp0 = i32::from(REPLICATE_8_16[c0 as usize]);
        let comp1 = i32::from(REPLICATE_8_16[c1 as usize]);
        let w = i32::from(weight);
        let final_component = (comp0 * (64 - w) + comp1 * w + 32) / 64;
        if final_component == 65535 {
            255
        } else {
            (255.0 * (f64::from(final_component) / 65536.0) + 0.5) as u32
        }
    }

    #[test]
    fn integer_color_conversion_matches_f64_exhaustively() {
        // 1. Exhaustive 0..=65535 exactness check for `(c * 255 + 32768) >> 16`
        //    vs the original f64 rounding expression.
        for fc in 0..=65535u32 {
            let ref_f64 = if fc == 65535 {
                255
            } else {
                (255.0 * (f64::from(fc) / 65536.0) + 0.5) as u32
            };
            let fast_int = (fc * 255 + 32768) >> 16;
            assert_eq!(
                fast_int, ref_f64,
                "integer u16->u8 diverged from f64 at final_component={fc}"
            );
        }

        // 2. Verify REPLICATE_8_16[c] == c * 257 for all 0..=255.
        for (c, &rep) in REPLICATE_8_16[..=255].iter().enumerate() {
            assert_eq!(usize::from(rep), c * 257);
        }

        // 3. Exhaustive check of fused 16-bit interpolation formula across all
        //    16,321 possible sums `S = c0 * (64 - w) + c1 * w` in `0..=16320`,
        //    which mathematically covers every one of the 4,259,840 `(c0, c1, w)`
        //    triples.
        for s in 0..=16320i32 {
            let fc = (257 * s + 32) / 64;
            let ref_f64 = if fc == 65535 {
                255
            } else {
                (255.0 * (f64::from(fc) / 65536.0) + 0.5) as u32
            };
            let fast = ((s + 32 - (s >> 13)) >> 6) as u32;
            assert_eq!(
                fast, ref_f64,
                "fused 16-bit interp diverged from f64 at S={s} (fc={fc})"
            );
        }

        // 4. Direct endpoint/weight spot check hitting boundary & halfway ties
        //    (S = k*64 + 32 for k = 127, 128, 254, 0, 255).
        let sample_c = [0i16, 1, 63, 64, 127, 128, 129, 191, 254, 255];
        for &c0 in &sample_c {
            for &c1 in &sample_c {
                for w in 0..=64i16 {
                    let ref_val = reference_interp_channel_f64(c0, c1, w);
                    let fast_val = interp_from_base(
                        i32::from(c0) << 6,
                        i32::from(c1) - i32::from(c0),
                        i32::from(w),
                    );
                    assert_eq!(
                        fast_val, ref_val,
                        "endpoint mismatch for c0={c0}, c1={c1}, w={w}"
                    );
                }
            }
        }
    }

    #[test]
    fn color_range_lut_matches_reference_exhaustively() {
        fn reference_color_range(number_values: i32, number_bits_for_color_data: i32) -> i32 {
            let mut range = 256;
            loop {
                range -= 1;
                if range <= 0 {
                    break;
                }
                let int_encoded = IntegerEncoded::create_encoding(range);
                let bit_length = int_encoded.get_bit_length(number_values);
                if bit_length <= number_bits_for_color_data {
                    loop {
                        range -= 1;
                        if range <= 0 {
                            break;
                        }
                        let new_int_encoded = IntegerEncoded::create_encoding(range);
                        if !new_int_encoded.matches_encoding(int_encoded) {
                            break;
                        }
                    }
                    range += 1;
                    break;
                }
            }
            range
        }

        for num_values in (2..=32).step_by(2) {
            for bits in -32..=128 {
                let expected = reference_color_range(num_values, bits);
                let actual = lookup_color_range(num_values, bits);
                assert_eq!(
                    actual, expected,
                    "color range LUT mismatch for num_values={num_values}, bits={bits}"
                );
            }
        }
    }

    #[test]
    fn block_mode_table_matches_reference_exhaustively() {
        for mode_bits in 0..2048i32 {
            for bit11 in 0..=1i32 {
                let raw = ((mode_bits as u16) | ((bit11 as u16) << 11)).to_le_bytes();
                let mut block = [0u8; 16];
                block[0] = raw[0];
                block[1] = raw[1];
                let mut stream = BitStream128::reader(block);
                let got = decode_block_info(&mut stream);

                // Independent reference check for void-extent & reserved bits.
                let is_void = (mode_bits & 0x01FF) == 0x1FC;
                if is_void {
                    assert_eq!(got.void_extent_hdr, (mode_bits & 0x200) != 0);
                    assert_eq!(got.void_extent_ldr, (mode_bits & 0x200) == 0);
                    let expected_err = (mode_bits & 0x400) == 0 || bit11 == 0;
                    assert_eq!(got.error, expected_err);
                    let expected_left = if (mode_bits & 0x400) == 0 {
                        128 - 11
                    } else {
                        128 - 12
                    };
                    assert_eq!(stream.bits_left(), expected_left);
                } else {
                    assert!(!got.void_extent_ldr && !got.void_extent_hdr);
                    assert_eq!(stream.bits_left(), 128 - 11);
                    let reserved = (mode_bits & 0xF) == 0
                        || ((mode_bits & 0x3) == 0 && (mode_bits & 0x1C0) == 0x1C0);
                    assert_eq!(got.error, reserved, "mode_bits={mode_bits:#x}");
                    if !got.error {
                        let expected_n =
                            got.width * got.height * if got.dual_plane { 2 } else { 1 };
                        let expected_bits = IntegerEncoded::create_encoding(got.max_weight)
                            .get_bit_length(expected_n);
                        assert_eq!(got.packed_bit_size, expected_bits);
                    }
                }
            }
        }
    }

    #[test]
    fn partition_tables_match_select_2d_partition_exhaustively() {
        let mut fallback = [0u8; 144];
        for &(bw, bh) in &STANDARD_FOOTPRINTS {
            let is_small = (bw * bh) < 32;
            for part_count in 2..=4i32 {
                for seed in 0..1024i32 {
                    let slice = get_partition_slice(bw, bh, part_count, seed, &mut fallback);
                    assert_eq!(slice.len(), bw * bh);
                    for j in 0..bh {
                        for i in 0..bw {
                            let expected = reference_select_2d_partition(
                                seed, i as i32, j as i32, part_count, is_small,
                            ) as u8;
                            assert_eq!(
                                slice[j * bw + i],
                                expected,
                                "partition mismatch for {bw}x{bh} p={part_count} seed={seed} ({i},{j})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn infill_tables_and_avx2_match_reference_all_footprints() {
        let mut unq = [0u8; 144];
        for (i, slot) in unq.iter_mut().enumerate() {
            *slot = ((i * 29 + 7) % 65) as u8;
        }

        for &(bw, bh) in &STANDARD_FOOTPRINTS {
            let texel_count = bw * bh;
            let fp = footprint_index(bw, bh).unwrap();
            for gw in 2..=bw {
                for gh in 2..=bh {
                    let mut ref_out = [0i16; 144];
                    apply_infill_fallback(&mut ref_out, &unq, bw, bh, gw, gh);

                    let slot = INFILL_FP_BASE[fp] + (gw - 2) * (bh - 1) + (gh - 2);
                    let table =
                        INFILL_TABLES[slot].get_or_init(|| build_infill_table(bw, bh, gw, gh));

                    let mut scalar_out = [0i16; 144];
                    apply_infill_table_scalar(&mut scalar_out, &unq, table, texel_count);
                    assert_eq!(
                        &scalar_out[..texel_count],
                        &ref_out[..texel_count],
                        "table scalar infill mismatch for {bw}x{bh} grid {gw}x{gh}"
                    );

                    // Verify 1:1 fast path exactness for every standard footprint.
                    if gw == bw && gh == bh {
                        for k in 0..texel_count {
                            assert_eq!(
                                i16::from(unq[k]),
                                ref_out[k],
                                "1:1 fast path mismatch for {bw}x{bh} texel {k}"
                            );
                        }
                    }

                    // Verify AVX2 infill parity whenever grid_count <= 64.
                    #[cfg(target_arch = "x86_64")]
                    if std::is_x86_feature_detected!("avx2") && gw * gh <= 64 {
                        let mut avx2_out = [0i16; 144];
                        // SAFETY: AVX2 checked above; `table` obeys all invariants.
                        unsafe {
                            simd::infill_weights_avx2(
                                &mut avx2_out,
                                &unq,
                                &table.data,
                                table.stride,
                                gw * gh,
                            );
                        }
                        assert_eq!(
                            &avx2_out[..texel_count],
                            &ref_out[..texel_count],
                            "AVX2 infill mismatch for {bw}x{bh} grid {gw}x{gh}"
                        );
                    }
                }
            }
        }

        // Non-standard dimension 11 must NOT collapse to 1:1 (verified on 11x8
        // where grid_count = 88 <= 100 succeeds and must match fallback infill).
        let bits_11x8 = 0x55AA_55AA_55AA_55AA_55AA_55AAu128;
        let mut bs_11x8 = BitStream128::from_u128(bits_11x8, 128);
        let params_11x8 = TexelWeightParams {
            width: 11,
            height: 8,
            max_weight: 1,
            packed_bit_size: 88,
            dual_plane: false,
            error: false,
            void_extent_ldr: false,
            void_extent_hdr: false,
        };
        let mut got_11x8 = [[0i16; 144]; 2];
        assert_eq!(
            unquantize_texel_weights(&mut got_11x8, &mut bs_11x8, &params_11x8, 11, 8, false),
            Ok(())
        );
        let mut unq_11x8 = [0u8; 144];
        for (k, slot) in unq_11x8[..88].iter_mut().enumerate() {
            *slot = if ((bits_11x8 >> k) & 1) != 0 { 64 } else { 0 };
        }
        let mut ref_11x8 = [0i16; 144];
        apply_infill_fallback(&mut ref_11x8, &unq_11x8, 11, 8, 11, 8);
        assert_eq!(&got_11x8[0][..88], &ref_11x8[..88]);
        assert!((0..88).any(|k| ref_11x8[k] != i16::from(unq_11x8[k])));

        // Non-standard 11x11 (121 > 100) triggers WeightSequenceOverflow as in reference.
        let mut block_11_weights = [[0i16; 144]; 2];
        let mut bs = BitStream128::from_u128(0, 128);
        let params_11 = TexelWeightParams {
            width: 11,
            height: 11,
            max_weight: 1,
            packed_bit_size: 121,
            dual_plane: false,
            error: false,
            void_extent_ldr: false,
            void_extent_hdr: false,
        };
        assert_eq!(
            unquantize_texel_weights(&mut block_11_weights, &mut bs, &params_11, 11, 11, false),
            Err(DecodeError::WeightSequenceOverflow)
        );
    }

    #[test]
    fn avx2_vs_scalar_parity_all_footprints_and_modes() {
        // 1. Direct kernel parity across all 14 standard footprint texel counts
        //    (including non-multiples of 16: 20, 25, 30, 36, 40, 50, 60, 100, 120),
        //    single-plane + all 4 dual-plane channels, 1-partition + multi-partition,
        //    and halfway-tie endpoints (127/128/129 at weight 32).
        let mut w0 = [0i16; 144];
        let mut w1 = [0i16; 144];
        for i in 0..144 {
            w0[i] = match i {
                0 => 0,
                1 => 32,
                2 => 64,
                3 => 31,
                4 => 33,
                _ => ((i * 19 + 5) % 65) as i16,
            };
            w1[i] = match i {
                0 => 64,
                1 => 32,
                2 => 0,
                _ => ((i * 37 + 11) % 65) as i16,
            };
        }

        let end_points: [[[i16; 4]; 2]; 4] = [
            [[128, 127, 0, 255], [129, 128, 255, 0]],
            [[0, 255, 128, 64], [255, 0, 129, 192]],
            [[17, 200, 33, 99], [240, 15, 222, 100]],
            [[255, 254, 1, 128], [0, 255, 0, 129]],
        ];

        let mut fallback = [0u8; 144];
        for &(bw, bh) in &STANDARD_FOOTPRINTS {
            let texel_count = bw * bh;

            // Check 1-partition single-plane & all 4 dual-plane channels against
            // both scalar and f64 reference.
            for dp_ch in [usize::MAX, 0, 1, 2, 3] {
                let mut scalar_out = [0xDEAD_BEEFu32; 144];
                interpolate_1part_scalar(
                    &mut scalar_out,
                    &w0,
                    &w1,
                    end_points[0][0],
                    end_points[0][1],
                    dp_ch,
                    texel_count,
                );

                // Verify against f64 reference and untouched tail sentinel.
                for i in 0..texel_count {
                    let wa = if dp_ch == 0 { w1[i] } else { w0[i] };
                    let wr = if dp_ch == 1 { w1[i] } else { w0[i] };
                    let wg = if dp_ch == 2 { w1[i] } else { w0[i] };
                    let wb = if dp_ch == 3 { w1[i] } else { w0[i] };
                    let a =
                        reference_interp_channel_f64(end_points[0][0][0], end_points[0][1][0], wa);
                    let r =
                        reference_interp_channel_f64(end_points[0][0][1], end_points[0][1][1], wr);
                    let g =
                        reference_interp_channel_f64(end_points[0][0][2], end_points[0][1][2], wg);
                    let b =
                        reference_interp_channel_f64(end_points[0][0][3], end_points[0][1][3], wb);
                    assert_eq!(scalar_out[i], r | (g << 8) | (b << 16) | (a << 24));
                }
                for &tail in &scalar_out[texel_count..] {
                    assert_eq!(tail, 0xDEAD_BEEF);
                }

                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") {
                    let mut avx2_out = [0xDEAD_BEEFu32; 144];
                    // SAFETY: AVX2 checked above; all bounds & ranges valid.
                    unsafe {
                        if dp_ch >= 4 {
                            simd::interpolate_1part_single_avx2(
                                &mut avx2_out,
                                &w0,
                                end_points[0][0],
                                end_points[0][1],
                                texel_count,
                            );
                        } else {
                            simd::interpolate_1part_dual_avx2(
                                &mut avx2_out,
                                &w0,
                                &w1,
                                end_points[0][0],
                                end_points[0][1],
                                dp_ch,
                                texel_count,
                            );
                        }
                    }
                    assert_eq!(
                        avx2_out, scalar_out,
                        "1-part AVX2 vs scalar mismatch for {bw}x{bh} dp_ch={dp_ch}"
                    );
                }
            }

            // Check 2, 3, and 4 partitions (single-plane & dual-plane for 2..=3).
            for part_count in 2..=4i32 {
                let parts = get_partition_slice(bw, bh, part_count, 317, &mut fallback);
                let dp_modes: &[usize] = if part_count == 4 {
                    &[usize::MAX]
                } else {
                    &[usize::MAX, 0, 1, 2, 3]
                };
                for &dp_ch in dp_modes {
                    let mut scalar_out = [0xCAFE_BABEu32; 144];
                    interpolate_multipart_scalar(
                        &mut scalar_out,
                        &w0,
                        &w1,
                        parts,
                        &end_points,
                        dp_ch,
                        texel_count,
                    );

                    for i in 0..texel_count {
                        let p = usize::from(parts[i]);
                        let wa = if dp_ch == 0 { w1[i] } else { w0[i] };
                        let wr = if dp_ch == 1 { w1[i] } else { w0[i] };
                        let wg = if dp_ch == 2 { w1[i] } else { w0[i] };
                        let wb = if dp_ch == 3 { w1[i] } else { w0[i] };
                        let a = reference_interp_channel_f64(
                            end_points[p][0][0],
                            end_points[p][1][0],
                            wa,
                        );
                        let r = reference_interp_channel_f64(
                            end_points[p][0][1],
                            end_points[p][1][1],
                            wr,
                        );
                        let g = reference_interp_channel_f64(
                            end_points[p][0][2],
                            end_points[p][1][2],
                            wg,
                        );
                        let b = reference_interp_channel_f64(
                            end_points[p][0][3],
                            end_points[p][1][3],
                            wb,
                        );
                        assert_eq!(scalar_out[i], r | (g << 8) | (b << 16) | (a << 24));
                    }
                    for &tail in &scalar_out[texel_count..] {
                        assert_eq!(tail, 0xCAFE_BABE);
                    }

                    #[cfg(target_arch = "x86_64")]
                    if std::is_x86_feature_detected!("avx2") {
                        let mut avx2_out = [0xCAFE_BABEu32; 144];
                        // SAFETY: AVX2 checked above; all bounds & ranges valid.
                        unsafe {
                            simd::interpolate_multipart_avx2(
                                &mut avx2_out,
                                &w0,
                                &w1,
                                parts,
                                &end_points,
                                dp_ch,
                                texel_count,
                            );
                        }
                        assert_eq!(
                            avx2_out, scalar_out,
                            "multi-part AVX2 vs scalar mismatch for {bw}x{bh} p={part_count} dp_ch={dp_ch}"
                        );
                    }
                }
            }
        }

        // 2. Full block-level parity across all 14 footprints for synthesized
        //    valid blocks (1..=4 partitions, single/dual-plane, all 10 LDR CEMs,
        //    void-extent LDR) and error blocks (invalid mode, HDR void-extent,
        //    dual-plane + 4 partitions, unsupported HDR endpoint mode).
        let build_block =
            |mode_bits: u16, parts: u8, cem: u8, part_seed: u16, payload: u128| -> [u8; 16] {
                let mut bits = u128::from(mode_bits & 0x7FF);
                bits |= u128::from((parts - 1) & 3) << 11;
                if parts == 1 {
                    bits |= u128::from(cem & 0xF) << 13;
                    bits |= payload << 17;
                } else {
                    bits |= u128::from(part_seed & 0x3FF) << 13;
                    // base_mode = 0 -> all partitions share `cem` (stored in bits 2..6 of base_cem)
                    bits |= u128::from((cem & 0xF) << 2) << 23;
                    bits |= payload << 29;
                }
                bits.to_le_bytes()
            };

        let ldr_cems = [0u8, 1, 4, 5, 6, 8, 9, 10, 12, 13];
        // Verified ASTC block modes exercising all weight-grid buckets:
        //   0x10D: 2x2 single-plane (max_weight=1, wxh=4  <= 16)
        //   0x50D: 2x2 dual-plane   (max_weight=1, wxh=4  <= 16)
        //   0x041: 4x4 single-plane (max_weight=1, wxh=16 -> 1:1 on 4x4, <=16 infill on larger)
        //   0x241: 4x4 single-plane (max_weight=9, Quint weight encoding)
        //   0x441: 4x4 dual-plane   (max_weight=1)
        //   0x0E1: 5x5 single-plane (max_weight=1, wxh=25 -> 16<wxh<=32 infill, error on 4x4/5x4)
        //   0x104: 6x6 single-plane (max_weight=1, wxh=36 -> 32<wxh<=64 infill, error on <=6x5)
        let mode_2x2_sp = 0x10Du16;
        let mode_2x2_dp = 0x50Du16;
        let mode_4x4_sp = 0x041u16;
        let mode_4x4_q = 0x241u16;
        let mode_4x4_dp = 0x441u16;
        let mode_5x5_sp = 0x0E1u16;
        let mode_6x6_sp = 0x104u16;

        let mut test_blocks: Vec<[u8; 16]> = Vec::new();
        // Void-extent LDR
        let mut void_ldr = [0xFFu8; 16];
        void_ldr[0] = 0xFC;
        void_ldr[1] = 0xFD;
        void_ldr[8..16].copy_from_slice(&[0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0]);
        test_blocks.push(void_ldr);
        // Void-extent HDR (must error)
        let mut void_hdr = void_ldr;
        void_hdr[1] = 0xFF;
        test_blocks.push(void_hdr);
        // Invalid block mode (must error)
        test_blocks.push([0u8; 16]);
        // Dual-plane with 4 partitions (must error)
        test_blocks.push(build_block(mode_2x2_dp, 4, 8, 123, 0xA5A5_5A5A_1234_5678));
        // Unsupported HDR CEM 14 (must error)
        test_blocks.push(build_block(mode_2x2_sp, 1, 14, 0, 0xDEAD_BEEF_CAFE_BABE));

        let mut seed_rng = 0x9E37_79B9_7F4A_7C15u128;
        for &cem in &ldr_cems {
            for parts in 1..=4u8 {
                seed_rng = seed_rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                test_blocks.push(build_block(
                    mode_2x2_sp,
                    parts,
                    cem,
                    (seed_rng & 0x3FF) as u16,
                    seed_rng,
                ));
                if parts <= 3 {
                    seed_rng = seed_rng
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    test_blocks.push(build_block(
                        mode_2x2_dp,
                        parts,
                        cem,
                        (seed_rng & 0x3FF) as u16,
                        seed_rng,
                    ));
                }
            }
        }
        for &mode in &[
            mode_4x4_sp,
            mode_4x4_q,
            mode_4x4_dp,
            mode_5x5_sp,
            mode_6x6_sp,
        ] {
            for parts in [1u8, 2, 3] {
                seed_rng = seed_rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                test_blocks.push(build_block(
                    mode,
                    parts,
                    8,
                    (seed_rng & 0x3FF) as u16,
                    seed_rng,
                ));
            }
        }

        // Verify exact error variants on dedicated error blocks first.
        let mut scratch_out = [0u32; 144];
        assert_eq!(
            decompress_block_with_simd(void_ldr, &mut scratch_out, 4, 4, false),
            Ok(())
        );
        assert_eq!(
            decompress_block_with_simd(void_hdr, &mut scratch_out, 4, 4, false),
            Err(DecodeError::HdrVoidExtent)
        );
        assert_eq!(
            decompress_block_with_simd([0u8; 16], &mut scratch_out, 4, 4, false),
            Err(DecodeError::InvalidBlockMode)
        );
        assert_eq!(
            decompress_block_with_simd(test_blocks[3], &mut scratch_out, 4, 4, false),
            Err(DecodeError::DualPlaneWithFourPartitions)
        );
        assert_eq!(
            decompress_block_with_simd(test_blocks[4], &mut scratch_out, 4, 4, false),
            Err(DecodeError::UnsupportedEndpointMode)
        );
        assert_eq!(
            decompress_block_with_simd(
                build_block(mode_5x5_sp, 1, 8, 0, 0x1234_5678),
                &mut scratch_out,
                4,
                4,
                false
            ),
            Err(DecodeError::WeightGridTooWide)
        );
        assert_eq!(
            decompress_block_with_simd(
                build_block(mode_5x5_sp, 1, 8, 0, 0x1234_5678),
                &mut scratch_out,
                5,
                4,
                false
            ),
            Err(DecodeError::WeightGridTooTall)
        );

        let mut ok_blocks = 0usize;
        for &(bw, bh) in &STANDARD_FOOTPRINTS {
            for &blk in &test_blocks {
                let mut out_scalar = [0u32; 144];
                let res_scalar = decompress_block_with_simd(blk, &mut out_scalar, bw, bh, false);
                if res_scalar.is_ok() {
                    ok_blocks += 1;
                }

                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") {
                    let mut out_avx2 = [0u32; 144];
                    let res_avx2 = decompress_block_with_simd(blk, &mut out_avx2, bw, bh, true);
                    assert_eq!(res_avx2, res_scalar, "Result mismatch on {bw}x{bh}");
                    if res_scalar.is_ok() {
                        assert_eq!(
                            &out_avx2[..bw * bh],
                            &out_scalar[..bw * bh],
                            "Pixel mismatch AVX2 vs scalar on {bw}x{bh}"
                        );
                    }
                }
            }
        }
        assert!(
            ok_blocks >= 500,
            "expected >= 500 valid decoded test blocks, got {ok_blocks}"
        );

        // 3. Verify AVX2 vs scalar parity across every single block of the
        //    1,629 golden test vectors in `test_vectors.txt`.
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            let vectors = include_str!("test_vectors.txt");
            for (line_no, line) in vectors.lines().enumerate() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let mut fields = line.split_whitespace();
                let bw: usize = fields.next().unwrap().parse().unwrap();
                let bh: usize = fields.next().unwrap().parse().unwrap();
                let _w: usize = fields.next().unwrap().parse().unwrap();
                let _h: usize = fields.next().unwrap().parse().unwrap();
                let _d: usize = fields.next().unwrap().parse().unwrap();
                let _levels: usize = fields.next().unwrap().parse().unwrap();
                let _layers: usize = fields.next().unwrap().parse().unwrap();
                let input = hex_to_bytes(fields.next().unwrap());

                for (blk_idx, chunk) in input.chunks(16).enumerate() {
                    let mut blk = [0u8; 16];
                    blk[..chunk.len()].copy_from_slice(chunk);
                    let mut out_scalar = [0u32; 144];
                    let mut out_avx2 = [0u32; 144];
                    let res_s = decompress_block_with_simd(blk, &mut out_scalar, bw, bh, false);
                    let res_a = decompress_block_with_simd(blk, &mut out_avx2, bw, bh, true);
                    assert_eq!(
                        res_a,
                        res_s,
                        "AVX2 vs scalar Result diverged on vector line {} block {}",
                        line_no + 1,
                        blk_idx
                    );
                    if res_s.is_ok() {
                        assert_eq!(
                            &out_avx2[..bw * bh],
                            &out_scalar[..bw * bh],
                            "AVX2 vs scalar pixels diverged on vector line {} block {}",
                            line_no + 1,
                            blk_idx
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bitstream_reads_lsb_first() {
        // Little-endian block: byte 0 = 0b1010_0011 -> low bits 1,1,0,0,0,1,0,1
        let mut data = [0u8; 16];
        data[0] = 0xA3;
        let mut stream = BitStream128::reader(data);

        assert_eq!(stream.read_bits(4), 0x3); // low nibble
        assert_eq!(stream.read_bits(4), 0xA); // high nibble
        assert_eq!(stream.bits_left(), 120);
    }

    #[test]
    fn bitstream_read_crosses_64_bit_boundary() {
        // Place a value straddling the low/high u64 halves.
        let mut data = [0u8; 16];
        data[7] = 0x80; // bit 63 set
        data[8] = 0x01; // bit 64 set
        let mut stream = BitStream128::reader(data);

        // Discard the low 63 bits, then read 3 bits spanning the boundary.
        stream.read_bits(31);
        stream.read_bits(31);
        assert_eq!(stream.read_bits(1), 0); // bit 62
        assert_eq!(stream.read_bits(3), 0b011); // bits 63, 64, 65 => 1,1,0
    }

    #[test]
    fn bitstream_writer_then_reader_roundtrip() {
        let mut writer = BitStream128::writer();
        writer.write_bits(0x5, 3);
        writer.write_bits(0x2A, 6);
        writer.write_bits(0x1, 1);
        assert_eq!(writer.bits_left(), 10);

        // Reading back consumes the same bits LSB-first.
        assert_eq!(writer.read_bits(3), 0x5);
        assert_eq!(writer.read_bits(6), 0x2A);
        assert_eq!(writer.read_bits(1), 0x1);
    }

    #[test]
    fn replicate_matches_spec_examples() {
        // 8->16 replication duplicates the byte into both halves.
        assert_eq!(bits::replicate(0xFF, 8, 16), 0xFFFF);
        assert_eq!(bits::replicate(0x00, 8, 16), 0x0000);
        assert_eq!(bits::replicate(0x80, 8, 16), 0x8080);
        // Table agrees with the function.
        for (i, &value) in REPLICATE_8_16.iter().enumerate() {
            assert_eq!(u32::from(value), bits::replicate(i as i32, 8, 16) as u32);
        }
        // 1->7 replication of a single bit.
        assert_eq!(replicate_1_7(1), 0x7F);
        assert_eq!(replicate_1_7(0), 0x00);
    }

    #[test]
    fn reverse_byte_reverses_bit_order() {
        assert_eq!(reverse_byte(0b0000_0001), 0b1000_0000);
        assert_eq!(reverse_byte(0b1000_0000), 0b0000_0001);
        assert_eq!(reverse_byte(0b1010_0000), 0b0000_0101);
        assert_eq!(reverse_byte(0xFF), 0xFF);
        assert_eq!(reverse_byte(0x00), 0x00);
        // Reversing twice is the identity.
        for b in 0..=255u8 {
            assert_eq!(reverse_byte(reverse_byte(b)), b);
        }
    }

    #[test]
    fn bit_transfer_signed_matches_reference() {
        // a = 0x81 (b7 set, b5 set), b = 0x40 -> known transform.
        let (a, b) = bit_transfer_signed(0x81, 0x40);
        // b >>= 1 -> 0x20; b |= a & 0x80 -> 0xA0
        // a >>= 1 -> 0x40; a &= 0x3F -> 0x00; (a & 0x20)==0 so unchanged
        assert_eq!(b, 0xA0);
        assert_eq!(a, 0x00);

        // a with bit 5 set after shift/mask becomes negative.
        let (a2, _) = bit_transfer_signed(0x40, 0x00);
        // a >>= 1 -> 0x20; a &= 0x3F -> 0x20; (a & 0x20)!=0 -> a -= 0x40 -> -32
        assert_eq!(a2, -32);
    }

    #[test]
    fn astc_pixel_pack_is_rgba_little_endian() {
        let pixel = AstcPixel::new(0x11, 0x22, 0x33, 0x44); // a, r, g, b
        // Pack = A<<24 | B<<16 | G<<8 | R
        assert_eq!(pixel.pack(), 0x1144_3322);
        assert_eq!(pixel.pack().to_le_bytes(), [0x22, 0x33, 0x44, 0x11]); // R,G,B,A
    }

    #[test]
    fn astc_pixel_blue_contract_and_clamp() {
        let p = AstcPixel::blue_contract(0xFF, 100, 40, 200);
        assert_eq!(p.get_component(0), 0xFF); // a
        assert_eq!(p.get_component(1), (100 + 200) >> 1); // r = 150
        assert_eq!(p.get_component(2), (40 + 200) >> 1); // g = 120
        assert_eq!(p.get_component(3), 200); // b

        let mut over = AstcPixel::new(300, -5, 128, 999);
        over.clamp_byte();
        assert_eq!(over.get_component(0), 255);
        assert_eq!(over.get_component(1), 0);
        assert_eq!(over.get_component(2), 128);
        assert_eq!(over.get_component(3), 255);
    }

    #[test]
    fn integer_encoding_classification() {
        // Powers of two -> JustBits with popcount bit width.
        assert!(matches!(
            IntegerEncoded::create_encoding(255).get_encoding(),
            Encoding::JustBits
        ));
        assert_eq!(IntegerEncoded::create_encoding(255).number_bits, 8);
        // 3*2^n - 1 forms -> Trit (e.g. 5 = 3*2 - 1).
        assert!(matches!(
            IntegerEncoded::create_encoding(5).get_encoding(),
            Encoding::Trit
        ));
        // 5*2^n - 1 forms -> Quint (e.g. 9 = 5*2 - 1).
        assert!(matches!(
            IntegerEncoded::create_encoding(9).get_encoding(),
            Encoding::Quint
        ));
    }

    #[test]
    fn depth_stacked_overshoot_does_not_panic() {
        // A 4x4 footprint over a 4x5x2 image produces 4 blocks; the last block's
        // pixel_cord_y (12) starts past the flattened image height (5*2 = 10), so
        // its write must no-op rather than underflow the unsigned row count.
        let data = vec![0u8; 4 * 16];
        let result = decode_to_rgba8(
            &data,
            BlockSize {
                width: 4,
                height: 4,
            },
            4,
            5,
            2,
            1,
            1,
        );

        // Output is sized for the whole image; the overshooting block wrote nothing.
        assert_eq!(result.data.len(), query_decompressed_size(4, 5, 2, 1, 1));
        assert_eq!(result.data.len(), 4 * 5 * 2 * 4);
    }

    #[test]
    fn invalid_block_mode_fails_cleanly() {
        // Low nibble zero -> invalid block mode -> failure with zeroed output.
        let block = [0u8; 16];
        let result = decode_to_rgba8(
            &block,
            BlockSize {
                width: 4,
                height: 4,
            },
            4,
            4,
            1,
            1,
            1,
        );
        assert!(!result.success);
        assert_eq!(result.data, vec![0u8; 4 * 4 * 4]);
    }

    // Byte-exact differential test against the C# `AstcDecoder`, driven by golden
    // vectors captured from a standalone build of the reference decoder.
    // Line format: `bw bh w h d levels layers <in-hex> <success> <out-hex>`.
    #[test]
    fn matches_reference_decoder() {
        let vectors = include_str!("test_vectors.txt");

        let mut count = 0usize;
        let mut multi_dim = 0usize;
        let mut success_count = 0usize;
        let mut nonzero_output = 0usize;

        for (line_no, line) in vectors.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }

            let mut fields = line.split_whitespace();
            let bw: usize = fields.next().unwrap().parse().unwrap();
            let bh: usize = fields.next().unwrap().parse().unwrap();
            let w: usize = fields.next().unwrap().parse().unwrap();
            let h: usize = fields.next().unwrap().parse().unwrap();
            let d: usize = fields.next().unwrap().parse().unwrap();
            let levels: usize = fields.next().unwrap().parse().unwrap();
            let layers: usize = fields.next().unwrap().parse().unwrap();
            let input = hex_to_bytes(fields.next().unwrap());
            let expected_success = fields.next().unwrap() == "1";
            let expected_output = hex_to_bytes(fields.next().unwrap());

            let result = decode_to_rgba8(
                &input,
                BlockSize {
                    width: bw,
                    height: bh,
                },
                w,
                h,
                d,
                levels,
                layers,
            );

            assert_eq!(
                result.success,
                expected_success,
                "success flag mismatch on line {} (bw={bw} bh={bh} w={w} h={h} d={d} levels={levels} layers={layers})",
                line_no + 1
            );
            // The historical C# `AstcDecoder` flattened 3D Z slices into
            // `block_cord_y * block_height`, causing cross-slice bleed and
            // dropped tail slices whenever a 3D mip height is not a multiple of
            // `block_height`. For those 8 unaligned 3D golden vectors, verify
            // full buffer length and bit-exact mip-0 slice-0 equivalence while
            // `decodes_3d_astc_slices_without_cross_slice_bleed` verifies exact
            // per-slice 3D layout.
            let has_unaligned_3d_mip = (0..levels).any(|lvl| {
                let mip_d = (d >> lvl).max(1);
                let mip_h = (h >> lvl).max(1);
                mip_d > 1 && mip_h % bh != 0
            });
            if has_unaligned_3d_mip {
                assert_eq!(
                    result.data.len(),
                    expected_output.len(),
                    "output size mismatch on line {} (bw={bw} bh={bh} w={w} h={h} d={d} levels={levels} layers={layers})",
                    line_no + 1
                );
                let slice0_len = w * h * 4;
                assert_eq!(
                    &result.data[..slice0_len],
                    &expected_output[..slice0_len],
                    "mip-0 slice-0 mismatch on line {} (bw={bw} bh={bh} w={w} h={h} d={d} levels={levels} layers={layers})",
                    line_no + 1
                );
            } else {
                assert_eq!(
                    result.data,
                    expected_output,
                    "output mismatch on line {} (bw={bw} bh={bh} w={w} h={h} d={d} levels={levels} layers={layers})",
                    line_no + 1
                );
            }

            count += 1;
            if d > 1 || levels > 1 || layers > 1 {
                multi_dim += 1;
            }
            if expected_success {
                success_count += 1;
            }
            if result.data.iter().any(|&b| b != 0) {
                nonzero_output += 1;
            }
        }

        assert!(count >= 1500, "expected >= 1500 vectors, got {count}");
        assert!(
            multi_dim >= 15,
            "expected multi-dim coverage, got {multi_dim}"
        );
        assert!(
            success_count >= 500,
            "expected >= 500 successful-decode vectors, got {success_count}"
        );
        assert!(
            nonzero_output >= 500,
            "expected >= 500 non-trivial outputs, got {nonzero_output}"
        );
    }

    #[test]
    fn decodes_3d_astc_slices_without_cross_slice_bleed() {
        // 12x4x8 texture with 6x6 blocks: each slice is 2x1 blocks (h=4 < bh=6).
        // Encode each slice z in 0..8 as a distinct LDR void-extent constant color
        // so any slice-stride overlap or dropped tail slice fails immediately.
        let (w, h, d) = (12usize, 4usize, 8usize);
        let blocks_per_slice = 2usize;
        let mut input = Vec::with_capacity(blocks_per_slice * d * 16);
        for z in 0..d {
            let r = (z as u16) * 30;
            let g = 255 - r;
            let b = 0x80u16;
            let a = 0xFFu16;
            // LDR void-extent block: bits 0..8 = 0b111111100 (0xFC, 0x01 with bit9=0),
            // bits 10..11 = 0b11, bits 12..63 = all 1s (no extent coordinates),
            // bytes 8..15 = little-endian 16-bit R, G, B, A (top 8 bits extracted).
            let mut blk = [0u8; 16];
            blk[0] = 0xFC;
            blk[1] = 0xFD;
            blk[2..8].fill(0xFF);
            blk[8..10].copy_from_slice(&(r << 8).to_le_bytes());
            blk[10..12].copy_from_slice(&(g << 8).to_le_bytes());
            blk[12..14].copy_from_slice(&(b << 8).to_le_bytes());
            blk[14..16].copy_from_slice(&(a << 8).to_le_bytes());
            for _ in 0..blocks_per_slice {
                input.extend_from_slice(&blk);
            }
        }

        let result = decode_to_rgba8(
            &input,
            BlockSize {
                width: 6,
                height: 6,
            },
            w,
            h,
            d,
            1,
            1,
        );
        assert!(result.success);
        assert_eq!(result.data.len(), w * h * d * 4);

        let slice_bytes = w * h * 4;
        for z in 0..d {
            let expected = [(z * 30) as u8, (255 - z * 30) as u8, 0x80, 0xFF];
            let slice = &result.data[z * slice_bytes..(z + 1) * slice_bytes];
            for (px_idx, px) in slice.chunks_exact(4).enumerate() {
                assert_eq!(
                    px, expected,
                    "3D ASTC slice {z} pixel {px_idx} corrupted (expected {expected:?}, got {px:?})"
                );
            }
        }
    }

    #[test]
    fn parallel_large_astc_decode_matches_exact_per_block_colors() {
        // 130x130 4x4 ASTC (non-multiple-of-block edges, 33x33 = 1089 blocks >= 512)
        // exercises the multi-threaded block-row path including partial right/bottom edge tiles.
        let (w, h) = (130usize, 130usize);
        let bx_count = w.div_ceil(4);
        let by_count = h.div_ceil(4);
        let mut input = Vec::with_capacity(bx_count * by_count * 16);
        for by in 0..by_count {
            for bx in 0..bx_count {
                let r = ((bx * 7) & 0xFF) as u16;
                let g = ((by * 7) & 0xFF) as u16;
                let b = (((bx + by) * 3) & 0xFF) as u16;
                let mut blk = [0u8; 16];
                blk[0] = 0xFC;
                blk[1] = 0xFD;
                blk[2..8].fill(0xFF);
                blk[8..10].copy_from_slice(&(r << 8).to_le_bytes());
                blk[10..12].copy_from_slice(&(g << 8).to_le_bytes());
                blk[12..14].copy_from_slice(&(b << 8).to_le_bytes());
                blk[14..16].copy_from_slice(&(0xFF00u16).to_le_bytes());
                input.extend_from_slice(&blk);
            }
        }
        let decoded = decode_to_rgba8(
            &input,
            BlockSize {
                width: 4,
                height: 4,
            },
            w,
            h,
            1,
            1,
            1,
        );
        assert!(decoded.success);
        assert_eq!(decoded.data.len(), w * h * 4);
        for y in 0..h {
            let by = y / 4;
            for x in 0..w {
                let bx = x / 4;
                let off = (y * w + x) * 4;
                let expected = [
                    ((bx * 7) & 0xFF) as u8,
                    ((by * 7) & 0xFF) as u8,
                    (((bx + by) * 3) & 0xFF) as u8,
                    0xFF,
                ];
                assert_eq!(
                    &decoded.data[off..off + 4],
                    &expected,
                    "mismatch at ({x},{y})"
                );
            }
        }
    }

    #[test]
    fn fused_astc_decode_to_bc7_matches_two_step_bit_for_bit() {
        let block_sizes = [
            (4, 4),
            (5, 4),
            (5, 5),
            (6, 5),
            (6, 6),
            (8, 5),
            (8, 6),
            (8, 8),
            (10, 5),
            (10, 6),
            (10, 8),
            (10, 10),
            (12, 10),
            (12, 12),
        ];
        // Exercise non-Po2 dimensions, multi-mip, multi-layer, and 3D depth across
        // both single-threaded and parallel worker-pool paths.
        let configs = [
            (13usize, 17usize, 1usize, 3usize, 2usize),
            (129, 73, 1, 4, 3),
            (33, 29, 3, 2, 1),
        ];
        for &(bw, bh) in &block_sizes {
            let block = BlockSize {
                width: bw,
                height: bh,
            };
            for &(w, h, d, levels, layers) in &configs {
                let (_, total_blocks) = build_levels(bw, bh, w, h, d, levels, layers);
                let mut input = Vec::with_capacity(total_blocks * 16);
                for i in 0..total_blocks {
                    // Valid void-extent ASTC blocks with varying RGBA16 colors.
                    let mut blk = [0u8; 16];
                    blk[0] = 0xFC;
                    blk[1] = 0xFD;
                    blk[2..8].fill(0xFF);
                    let r = (((i * 37 + bw * 13) & 0xFF) as u16) << 8;
                    let g = (((i * 53 + bh * 17) & 0xFF) as u16) << 8;
                    let b = (((i * 97 + 11) & 0xFF) as u16) << 8;
                    let a = (((i * 29 + 200) & 0xFF) as u16) << 8;
                    blk[8..10].copy_from_slice(&r.to_le_bytes());
                    blk[10..12].copy_from_slice(&g.to_le_bytes());
                    blk[12..14].copy_from_slice(&b.to_le_bytes());
                    blk[14..16].copy_from_slice(&a.to_le_bytes());
                    input.extend_from_slice(&blk);
                }

                let decoded = decode_to_rgba8(&input, block, w, h, d, levels, layers);
                assert!(decoded.success);
                let reference =
                    crate::encoders::bc7::encode_bc7(&decoded.data, w, h, d, levels, layers);
                let fused = decode_to_bc7(&input, block, w, h, d, levels, layers);
                assert_eq!(
                    fused, reference,
                    "fused ASTC->BC7 diverged for block {bw}x{bh} dims {w}x{h}x{d} m={levels} l={layers}"
                );
            }
        }
    }

    #[test]
    fn single_threaded_into_decoders_match_reference_bit_for_bit() {
        let block_sizes = [
            (4, 4),
            (5, 4),
            (5, 5),
            (6, 5),
            (6, 6),
            (8, 5),
            (8, 6),
            (8, 8),
            (10, 5),
            (10, 6),
            (10, 8),
            (10, 10),
            (12, 10),
            (12, 12),
        ];
        let dims = [(1usize, 1usize), (13, 17), (64, 64), (129, 73), (256, 256)];
        for &(bw, bh) in &block_sizes {
            let block = BlockSize {
                width: bw,
                height: bh,
            };
            for &(w, h) in &dims {
                let bx = w.div_ceil(bw);
                let by = h.div_ceil(bh);
                let total_blocks = bx * by;
                let mut input = Vec::with_capacity(total_blocks * 16);
                for i in 0..total_blocks {
                    let mut blk = [0u8; 16];
                    blk[0] = 0xFC;
                    blk[1] = 0xFD;
                    blk[2..8].fill(0xFF);
                    let r = (((i * 41 + bw * 19) & 0xFF) as u16) << 8;
                    let g = (((i * 67 + bh * 23) & 0xFF) as u16) << 8;
                    let b = (((i * 101 + 7) & 0xFF) as u16) << 8;
                    let a = (((i * 31 + 190) & 0xFF) as u16) << 8;
                    blk[8..10].copy_from_slice(&r.to_le_bytes());
                    blk[10..12].copy_from_slice(&g.to_le_bytes());
                    blk[12..14].copy_from_slice(&b.to_le_bytes());
                    blk[14..16].copy_from_slice(&a.to_le_bytes());
                    input.extend_from_slice(&blk);
                }

                let ref_rgba = decode_to_rgba8(&input, block, w, h, 1, 1, 1);
                let mut into_rgba = vec![0xAAu8; w * h * 4];
                let ok = decode_to_rgba8_single_threaded_into(&input, &mut into_rgba, block, w, h);
                assert_eq!(ok, ref_rgba.success);
                assert_eq!(
                    into_rgba, ref_rgba.data,
                    "single-threaded RGBA8 mismatch for {bw}x{bh} {w}x{h}"
                );

                let ref_bc7 = decode_to_bc7(&input, block, w, h, 1, 1, 1);
                let bc7_len = crate::encoders::bc7::query_encoded_size(w, h, 1, 1, 1);
                let mut into_bc7 = vec![0x55u8; bc7_len];
                decode_to_bc7_single_threaded_into(&input, &mut into_bc7, block, w, h);
                assert_eq!(
                    into_bc7, ref_bc7,
                    "single-threaded BC7 mismatch for {bw}x{bh} {w}x{h}"
                );
            }
        }
    }
}
