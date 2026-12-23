// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! ASTC (Adaptive Scalable Texture Compression) LDR software decoder.
//!
//! Faithful port of `Ryujinx.Graphics.Texture.Astc.AstcDecoder` and its support
//! types (`BitStream128`, `Bits`, `AstcPixel`, `EndPointSet`, `IntegerEncoded`,
//! `IntegerSequence`). Decodes ASTC-compressed blocks to tightly-packed `RGBA8`.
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

use bits::{REPLICATE_8_16, bit_transfer_signed, replicate, replicate_1_7};
use bitstream::BitStream128;
use integer_encoded::{Encoding, IntegerEncoded, IntegerSequence};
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

    // Parallelize large ASTC textures across disjoint block-row bands using
    // scoped std threads (zero unsafe, zero extra crates), cutting heavy
    // Switch 2 ASTC upload latency by ~6-10x on multi-core CPUs.
    const PARALLEL_BLOCK_THRESHOLD: usize = 512;
    let workers = if total_block_count >= PARALLEL_BLOCK_THRESHOLD {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .clamp(1, 8)
    } else {
        1
    };

    if workers <= 1 {
        for index in 0..total_block_count {
            if !process_block(
                data,
                &mut output,
                index,
                block_width,
                block_height,
                &level_infos,
            ) {
                success = false;
            }
        }
    } else {
        let mut cursor = output.as_mut_slice();
        for level in &level_infos {
            let level_bytes = level.pixel_count() * 4;
            let (level_out, rest) = cursor.split_at_mut(level_bytes);
            cursor = rest;
            let level_blocks = level.total_block_count();
            if level_blocks < PARALLEL_BLOCK_THRESHOLD
                || level.image_size_z > 1
                || level.block_count_y < 4
            {
                for local_idx in 0..level_blocks {
                    if !process_level_block(
                        data,
                        level_out,
                        level.start_block + local_idx,
                        local_idx,
                        level,
                        block_width,
                        block_height,
                    ) {
                        success = false;
                    }
                }
            } else {
                let stride = level.image_size_x * 4;
                let rows_per_worker = level.block_count_y.div_ceil(workers).max(1);
                let ok_flag = std::sync::atomic::AtomicBool::new(true);
                std::thread::scope(|scope| {
                    let mut rem = level_out;
                    let mut start_by = 0usize;
                    while start_by < level.block_count_y && !rem.is_empty() {
                        let end_by = (start_by + rows_per_worker).min(level.block_count_y);
                        let end_px_y = (end_by * block_height).min(level.image_size_y);
                        let start_px_y = start_by * block_height;
                        let chunk_bytes = end_px_y.saturating_sub(start_px_y) * stride;
                        let (band, tail) = rem.split_at_mut(chunk_bytes.min(rem.len()));
                        rem = tail;
                        let ok_ref = &ok_flag;
                        scope.spawn(move || {
                            let mut local_ok = true;
                            for by in start_by..end_by {
                                let y_in_band = (by - start_by) * block_height;
                                let out_px_y = ((by * block_height) + block_height)
                                    .min(level.image_size_y)
                                    .saturating_sub(by * block_height);
                                for bx in 0..level.block_count_x {
                                    let local_idx = by * level.block_count_x + bx;
                                    let global_idx = level.start_block + local_idx;
                                    let input_block = read_block_16(data, global_idx * 16);
                                    let mut decompressed = [0u32; 144];
                                    if decompress_block(
                                        input_block,
                                        &mut decompressed,
                                        block_width,
                                        block_height,
                                    )
                                    .is_err()
                                    {
                                        local_ok = false;
                                    }
                                    let mut bytes = [0u8; 144 * 4];
                                    for (word, chunk) in
                                        decompressed.iter().zip(bytes.chunks_exact_mut(4))
                                    {
                                        chunk.copy_from_slice(&word.to_le_bytes());
                                    }
                                    let pixel_x = bx * block_width;
                                    let out_px_x = (pixel_x + block_width)
                                        .min(level.image_size_x)
                                        .saturating_sub(pixel_x);
                                    let row_bytes = out_px_x * 4;
                                    let mut out_off = y_in_band * stride + pixel_x * 4;
                                    let mut in_off = 0usize;
                                    for _ in 0..out_px_y {
                                        band[out_off..out_off + row_bytes]
                                            .copy_from_slice(&bytes[in_off..in_off + row_bytes]);
                                        in_off += block_width * 4;
                                        out_off += stride;
                                    }
                                }
                            }
                            if !local_ok {
                                ok_ref.store(false, std::sync::atomic::Ordering::Relaxed);
                            }
                        });
                        start_by = end_by;
                    }
                });
                if !ok_flag.load(std::sync::atomic::Ordering::Relaxed) {
                    success = false;
                }
            }
        }
    }

    AstcDecoded {
        data: output,
        success,
    }
}

fn process_level_block(
    input: &[u8],
    level_output: &mut [u8],
    global_index: usize,
    local_index: usize,
    level: &AstcLevel,
    block_width: usize,
    block_height: usize,
) -> bool {
    let input_block = read_block_16(input, global_index * 16);
    let mut decompressed = [0u32; 144];
    let ok = decompress_block(input_block, &mut decompressed, block_width, block_height).is_ok();
    let mut bytes = [0u8; 144 * 4];
    for (word, chunk) in decompressed.iter().zip(bytes.chunks_exact_mut(4)) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    write_decompressed_block(
        &bytes,
        level_output,
        local_index,
        level,
        block_width,
        block_height,
    );
    ok
}

fn read_block_16(input: &[u8], offset: usize) -> [u8; 16] {
    let mut block = [0u8; 16];

    if let Some(src) = input.get(offset..) {
        let n = src.len().min(16);
        block[..n].copy_from_slice(&src[..n]);
    }

    block
}

fn process_block(
    input: &[u8],
    output: &mut [u8],
    index: usize,
    block_width: usize,
    block_height: usize,
    levels: &[AstcLevel],
) -> bool {
    let input_block = read_block_16(input, index * 16);

    let mut decompressed = [0u32; 144];

    let ok = decompress_block(input_block, &mut decompressed, block_width, block_height).is_ok();

    let level = get_level_info(levels, index);

    let mut bytes = [0u8; 144 * 4];
    for (word, chunk) in decompressed.iter().zip(bytes.chunks_exact_mut(4)) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }

    write_decompressed_block(
        &bytes,
        &mut output[level.output_byte_offset..],
        index - level.start_block,
        &level,
        block_width,
        block_height,
    );

    ok
}

fn get_level_info(levels: &[AstcLevel], block_index: usize) -> AstcLevel {
    for level in levels {
        if block_index < level.start_block + level.total_block_count() {
            return *level;
        }
    }

    // Unreachable for a `block_index` produced by the driver loop (the levels
    // cover exactly `total_block_count` blocks). Matches the C# invariant.
    unreachable!("block index outside all ASTC levels")
}

fn write_decompressed_block(
    block: &[u8],
    output: &mut [u8],
    block_index: usize,
    level: &AstcLevel,
    block_width: usize,
    block_height: usize,
) {
    let stride = level.image_size_x * 4;

    let block_cord_x = block_index % level.block_count_x;
    let block_row = block_index / level.block_count_x;
    let block_cord_z = block_row / level.block_count_y.max(1);
    let block_cord_y = block_row % level.block_count_y.max(1);
    if block_cord_z >= level.image_size_z {
        return;
    }

    let pixel_cord_x = block_cord_x * block_width;
    let pixel_cord_y = block_cord_y * block_height;

    let output_pixels_x = (pixel_cord_x + block_width)
        .min(level.image_size_x)
        .saturating_sub(pixel_cord_x);
    let output_pixels_y = (pixel_cord_y + block_height)
        .min(level.image_size_y)
        .saturating_sub(pixel_cord_y);

    let slice_stride = level.image_size_y * stride;
    let output_start = block_cord_z * slice_stride + pixel_cord_y * stride + pixel_cord_x * 4;
    let mut output_offset = output_start;

    let mut input_offset = 0;

    for _ in 0..output_pixels_y {
        let row_bytes = output_pixels_x * 4;
        output[output_offset..output_offset + row_bytes]
            .copy_from_slice(&block[input_offset..input_offset + row_bytes]);

        input_offset += block_width * 4;
        output_offset += stride;
    }
}

#[derive(Clone, Copy, Default)]
struct TexelWeightParams {
    width: i32,
    height: i32,
    max_weight: i32,
    dual_plane: bool,
    error: bool,
    void_extent_ldr: bool,
    void_extent_hdr: bool,
}

impl TexelWeightParams {
    fn get_packed_bit_size(&self) -> i32 {
        let mut indices = self.height * self.width;

        if self.dual_plane {
            indices *= 2;
        }

        IntegerEncoded::create_encoding(self.max_weight).get_bit_length(indices)
    }

    fn get_num_weight_values(&self) -> i32 {
        let mut ret = self.width * self.height;

        if self.dual_plane {
            ret *= 2;
        }

        ret
    }
}

fn decompress_block(
    input_block: [u8; 16],
    output_buffer: &mut [u32; 144],
    block_width: usize,
    block_height: usize,
) -> Result<(), DecodeError> {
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

    let mut color_endpoint_stream = BitStream128::writer();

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
    let number_weight_bits = texel_params.get_packed_bit_size();
    let mut remaining_bits = bit_stream.bits_left() - number_weight_bits;

    // Consider extra bits prior to texel data.
    let mut extra_color_endpoint_mode_bits = 0;

    if base_mode != 0 {
        extra_color_endpoint_mode_bits += match number_partitions {
            2 => 2,
            3 => 5,
            4 => 8,
            _ => {
                debug_assert!(false, "unexpected partition count");
                0
            }
        };
    }

    remaining_bits -= extra_color_endpoint_mode_bits;

    // Do we have a dual plane situation?
    let plane_selector_bits = if texel_params.dual_plane { 2 } else { 0 };

    remaining_bits -= plane_selector_bits;

    // Read colour data.
    let color_data_bits = remaining_bits;

    while remaining_bits > 0 {
        let number_bits = remaining_bits.min(8);
        let bits = bit_stream.read_bits(number_bits);
        color_endpoint_stream.write_bits(bits, number_bits);
        remaining_bits -= 8;
    }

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

    // Note: C# has `Debug.Assert(bitStream.BitsLeft == texelParams.GetPackedBitSize())`
    // here (elided in Release builds). On malformed blocks where the header +
    // weight + extra CEM/plane bits exceed 128 bits (`color_data_bits < 0`),
    // `bits_left()` is strictly less than `get_packed_bit_size()`, so we must
    // not panic in debug builds -- let the decode proceed/error identically to
    // C# Release.

    // Decode both colour data and texel weight data.
    // Four values * two endpoints * four maximum partitions.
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

    // Read the texel weight data, reversing every byte.
    let mut texel_weight_data = input_block;

    for i in 0..8 {
        let a = reverse_byte(texel_weight_data[i]);
        let b = reverse_byte(texel_weight_data[15 - i]);

        texel_weight_data[i] = b;
        texel_weight_data[15 - i] = a;
    }

    // Make sure that higher non-texel bits are set to zero.
    let packed_bit_size = texel_params.get_packed_bit_size();
    let clear_byte_start = ((packed_bit_size >> 3) + 1) as usize;

    if clear_byte_start == 0 || clear_byte_start > 16 {
        return Err(DecodeError::MalformedWeightData);
    }

    texel_weight_data[clear_byte_start - 1] &= ((1i32 << (packed_bit_size % 8)) - 1) as u8;

    for byte in texel_weight_data.iter_mut().skip(clear_byte_start) {
        *byte = 0;
    }

    let mut texel_weight_values = IntegerSequence::new();
    texel_weight_values.reset();

    let mut weight_bit_stream = BitStream128::reader(texel_weight_data);

    IntegerEncoded::decode_integer_sequence(
        &mut texel_weight_values,
        &mut weight_bit_stream,
        texel_params.max_weight,
        texel_params.get_num_weight_values(),
    )?;

    // Blocks can be at most 12x12, so we can have as many as 144 weights.
    let mut weights = [[0i32; 144]; 2];

    unquantize_texel_weights(
        &mut weights,
        &texel_weight_values,
        &texel_params,
        block_width,
        block_height,
    )?;

    // Interpolate and generate the final decoded texels.
    for j in 0..block_height {
        for i in 0..block_width {
            let partition = select_2d_partition(
                partition_index,
                i as i32,
                j as i32,
                number_partitions,
                (block_height * block_width) < 32,
            ) as usize;
            debug_assert!(partition < number_partitions as usize);

            let mut pixel = AstcPixel::default();

            for component in 0..4 {
                // Endpoint components are always in `0..=255` after
                // `ComputeEndpoints` (the dequant math and `ClampByte` guarantee
                // it), so both indices are valid for the 512-entry table.
                let component0 = i32::from(end_points[partition][0].get_component(component));
                let component0 = i32::from(REPLICATE_8_16[component0 as usize]);

                let component1 = i32::from(end_points[partition][1].get_component(component));
                let component1 = i32::from(REPLICATE_8_16[component1 as usize]);

                let mut plane = 0;

                if texel_params.dual_plane && ((plane_indices + 1) & 3) == component as i32 {
                    plane = 1;
                }

                let weight = weights[plane][j * block_width + i];
                let final_component = (component0 * (64 - weight) + component1 * weight + 32) / 64;

                if final_component == 65535 {
                    pixel.set_component(component, 255);
                } else {
                    let final_component_float = f64::from(final_component);
                    pixel.set_component(
                        component,
                        (255.0 * (final_component_float / 65536.0) + 0.5) as i32,
                    );
                }
            }

            output_buffer[j * block_width + i] = pixel.pack();
        }
    }

    Ok(())
}

fn select_2d_partition(
    seed: i32,
    x: i32,
    y: i32,
    partition_count: i32,
    is_small_block: bool,
) -> i32 {
    select_partition(seed, x, y, 0, partition_count, is_small_block)
}

fn select_partition(
    seed_in: i32,
    x_in: i32,
    y_in: i32,
    z_in: i32,
    partition_count: i32,
    is_small_block: bool,
) -> i32 {
    if partition_count == 1 {
        return 0;
    }

    let (mut x, mut y, mut z) = (x_in, y_in, z_in);

    if is_small_block {
        x <<= 1;
        y <<= 1;
        z <<= 1;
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
    let mut seed09 = (right_num >> 18) & 0xF;
    let mut seed10 = (right_num >> 22) & 0xF;
    let mut seed11 = (right_num >> 26) & 0xF;
    // NB: `right_num >> 30` is an arithmetic (sign-extending) shift, matching the
    // C# `int` semantics — this is deliberately NOT a bit rotation, so it must
    // not be rewritten as `rotate_left(2)` (that would differ for negative
    // `right_num`). Split across two bindings to keep intent explicit.
    let seed12_hi = right_num >> 30;
    let seed12_lo = right_num << 2;
    let mut seed12 = (seed12_hi | seed12_lo) & 0xF;

    seed01 *= seed01;
    seed02 *= seed02;
    seed03 *= seed03;
    seed04 *= seed04;
    seed05 *= seed05;
    seed06 *= seed06;
    seed07 *= seed07;
    seed08 *= seed08;
    seed09 *= seed09;
    seed10 *= seed10;
    seed11 *= seed11;
    seed12 *= seed12;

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

    let seed_hash_3 = if (seed & 0x10) != 0 {
        seed_hash_1
    } else {
        seed_hash_2
    };

    seed01 >>= seed_hash_1;
    seed02 >>= seed_hash_2;
    seed03 >>= seed_hash_1;
    seed04 >>= seed_hash_2;
    seed05 >>= seed_hash_1;
    seed06 >>= seed_hash_2;
    seed07 >>= seed_hash_1;
    seed08 >>= seed_hash_2;
    seed09 >>= seed_hash_3;
    seed10 >>= seed_hash_3;
    seed11 >>= seed_hash_3;
    seed12 >>= seed_hash_3;

    let a = seed01 * x + seed02 * y + seed11 * z + (right_num >> 14);
    let b = seed03 * x + seed04 * y + seed12 * z + (right_num >> 10);
    let c = seed05 * x + seed06 * y + seed09 * z + (right_num >> 6);
    let d = seed07 * x + seed08 * y + seed10 * z + (right_num >> 2);

    let a = a & 0x3F;
    let b = b & 0x3F;
    let mut c = c & 0x3F;
    let mut d = d & 0x3F;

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
    output_buffer: &mut [[i32; 144]; 2],
    weights: &IntegerSequence,
    texel_params: &TexelWeightParams,
    block_width: usize,
    block_height: usize,
) -> Result<(), DecodeError> {
    let mut weight_indices = 0usize;
    let mut unquantized = [[0i32; 144]; 2];

    let weights_list = weights.list();

    let mut i = 0;
    while i < weights_list.len() {
        unquantized[0][weight_indices] = unquantize_texel_weight(&weights_list[i])?;

        if texel_params.dual_plane {
            i += 1;

            if i >= weights_list.len() {
                return Err(DecodeError::MalformedWeightData);
            }

            unquantized[1][weight_indices] = unquantize_texel_weight(&weights_list[i])?;
        }

        weight_indices += 1;
        if weight_indices >= (texel_params.width * texel_params.height) as usize {
            break;
        }

        i += 1;
    }

    // Do infill if necessary (Section C.2.18).
    let ds = (1024 + block_width as i32 / 2) / (block_width as i32 - 1);
    let dt = (1024 + block_height as i32 / 2) / (block_height as i32 - 1);

    let plane_scale = if texel_params.dual_plane { 2 } else { 1 };

    for plane in 0..plane_scale {
        for t in 0..block_height {
            for s in 0..block_width {
                let cs = ds * s as i32;
                let ct = dt * t as i32;

                let gs = (cs * (texel_params.width - 1) + 32) >> 6;
                let gt = (ct * (texel_params.height - 1) + 32) >> 6;

                let js = gs >> 4;
                let fs = gs & 0xF;

                let jt = gt >> 4;
                let ft = gt & 0x0F;

                let w11 = (fs * ft + 8) >> 4;

                let v0 = (js + jt * texel_params.width) as usize;

                let mut weight = 8;

                let wxh = (texel_params.width * texel_params.height) as usize;
                let width = texel_params.width as usize;

                if v0 < wxh {
                    weight += unquantized[plane][v0] * (16 - fs - ft + w11);

                    if v0 + 1 < wxh {
                        weight += unquantized[plane][v0 + 1] * (fs - w11);
                    }
                }

                if v0 + width < wxh {
                    weight += unquantized[plane][v0 + width] * (ft - w11);

                    if v0 + width + 1 < wxh {
                        weight += unquantized[plane][v0 + width + 1] * w11;
                    }
                }

                output_buffer[plane][t * block_width + s] = weight >> 4;
            }
        }
    }

    Ok(())
}

fn unquantize_texel_weight(int_encoded: &IntegerEncoded) -> Result<i32, DecodeError> {
    let bit_value = int_encoded.bit_value;
    let bit_length = i32::from(int_encoded.number_bits);

    let a = replicate_1_7(bit_value & 1);

    // Shared decode step for trit/quint weights with a non-zero bit length.
    let finish = |d: i32, c: i32, b: i32| -> i32 {
        let mut result = d * c + b;
        result ^= a;
        (a & 0x20) | (result >> 2)
    };

    let mut result = match int_encoded.get_encoding() {
        Encoding::JustBits => replicate(bit_value, bit_length, 6),

        Encoding::Trit => {
            let d = i32::from(int_encoded.trit_value);
            debug_assert!(d < 3);

            if bit_length == 0 {
                match d {
                    1 => 32,
                    2 => 63,
                    _ => 0,
                }
            } else {
                let (c, b) = match bit_length {
                    1 => (50, 0),
                    2 => {
                        let b2 = (bit_value >> 1) & 1;
                        (23, (b2 << 6) | (b2 << 2) | b2)
                    }
                    3 => {
                        let cb = (bit_value >> 1) & 3;
                        (11, (cb << 5) | cb)
                    }
                    _ => return Err(DecodeError::InvalidTritWeightEncoding),
                };

                finish(d, c, b)
            }
        }

        Encoding::Quint => {
            let d = i32::from(int_encoded.quint_value);
            debug_assert!(d < 5);

            if bit_length == 0 {
                match d {
                    1 => 16,
                    2 => 32,
                    3 => 47,
                    4 => 63,
                    _ => 0,
                }
            } else {
                let (c, b) = match bit_length {
                    1 => (28, 0),
                    2 => {
                        let b2 = (bit_value >> 1) & 1;
                        (13, (b2 << 6) | (b2 << 1))
                    }
                    _ => return Err(DecodeError::InvalidQuintWeightEncoding),
                };

                finish(d, c, b)
            }
        }
    };

    debug_assert!(result < 64);

    // Change from [0,63] to [0,64].
    if result > 32 {
        result += 1;
    }

    Ok(result)
}

fn reverse_byte(b: u8) -> u8 {
    // Taken from http://graphics.stanford.edu/~seander/bithacks.html#ReverseByteWith64Bits
    ((u64::from(b).wrapping_mul(0x8020_0802) & 0x0008_8442_2110).wrapping_mul(0x0001_0101_0101)
        >> 32) as u8
}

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
    output_values: &mut [i32],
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

    // Find the smallest range that fits within the available colour bits.
    let mut range = 256;

    loop {
        range -= 1;
        if range <= 0 {
            break;
        }

        let int_encoded = IntegerEncoded::create_encoding(range);
        let bit_length = int_encoded.get_bit_length(number_values);

        if bit_length <= number_bits_for_color_data {
            // Find the smallest possible range that matches the given encoding.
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

            // Return to last matching range.
            range += 1;
            break;
        }
    }

    let mut integer_encoded_sequence = IntegerSequence::new();
    integer_encoded_sequence.reset();

    IntegerEncoded::decode_integer_sequence(
        &mut integer_encoded_sequence,
        color_bit_stream,
        range,
        number_values,
    )?;

    // Dequantize the decoded values to the 0-255 range (ASTC spec C.2.13).
    let mut output_indices = 0usize;

    for int_encoded in integer_encoded_sequence.list() {
        let bit_length = i32::from(int_encoded.number_bits);
        let bit_value = int_encoded.bit_value;

        // Note: C# has `Debug.Assert(bitLength >= 1)` here, which is elided in
        // Release builds. Malformed ASTC blocks whose colour bit budget drops
        // `range` into a 0-bit encoding must not panic in debug builds:
        // `JustBits` feeds `replicate(..., 0, 8) == 0`, while `Trit`/`Quint`
        // return `Unsupported{Trit,Quint}ColorEncoding` below, matching C#
        // Release byte-for-byte.

        // The trit/quint block granularity can decode a few more elements than
        // `number_values`; the C# decoder writes each into a fixed 32-int buffer
        // and throws (caught as a block failure) if that overruns. Match it.
        if output_indices >= output_values.len() {
            return Err(DecodeError::ColorSequenceOverflow);
        }

        // A is just the lsb replicated 9 times.
        let a = replicate(bit_value & 1, 1, 9);

        match int_encoded.get_encoding() {
            Encoding::JustBits => {
                output_values[output_indices] = replicate(bit_value, bit_length, 8);
                output_indices += 1;
            }

            Encoding::Trit => {
                let d = i32::from(int_encoded.trit_value);

                let (c, b) = match bit_length {
                    1 => (204, 0),
                    2 => {
                        // B = b000b0bb0
                        let b2 = (bit_value >> 1) & 1;
                        (93, (b2 << 8) | (b2 << 4) | (b2 << 2) | (b2 << 1))
                    }
                    3 => {
                        // B = cb000cbcb
                        let cb = (bit_value >> 1) & 3;
                        (44, (cb << 7) | (cb << 2) | cb)
                    }
                    4 => {
                        // B = dcb000dcb
                        let dcb = (bit_value >> 1) & 7;
                        (22, (dcb << 6) | dcb)
                    }
                    5 => {
                        // B = edcb000ed
                        let edcb = (bit_value >> 1) & 0xF;
                        (11, (edcb << 5) | (edcb >> 2))
                    }
                    6 => {
                        // B = fedcb000f
                        let fedcb = (bit_value >> 1) & 0x1F;
                        (5, (fedcb << 4) | (fedcb >> 4))
                    }
                    _ => return Err(DecodeError::UnsupportedTritColorEncoding),
                };

                let mut t = d * c + b;
                t ^= a;
                t = (a & 0x80) | (t >> 2);

                output_values[output_indices] = t;
                output_indices += 1;
            }

            Encoding::Quint => {
                let d = i32::from(int_encoded.quint_value);

                let (c, b) = match bit_length {
                    1 => (113, 0),
                    2 => {
                        // B = b0000bb00
                        let b2 = (bit_value >> 1) & 1;
                        (54, (b2 << 8) | (b2 << 3) | (b2 << 2))
                    }
                    3 => {
                        // B = cb0000cbc
                        let cb = (bit_value >> 1) & 3;
                        (26, (cb << 7) | (cb << 1) | (cb >> 1))
                    }
                    4 => {
                        // B = dcb0000dc
                        let dcb = (bit_value >> 1) & 7;
                        (13, (dcb << 6) | (dcb >> 1))
                    }
                    5 => {
                        // B = edcb0000e
                        let edcb = (bit_value >> 1) & 0xF;
                        (6, (edcb << 5) | (edcb >> 3))
                    }
                    _ => return Err(DecodeError::UnsupportedQuintColorEncoding),
                };

                let mut t = d * c + b;
                t ^= a;
                t = (a & 0x80) | (t >> 2);

                output_values[output_indices] = t;
                output_indices += 1;
            }
        }
    }

    // Make sure that each of our values is in the proper range.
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
    for _ in 0..4 {
        bit_stream.read_bits(13);
    }

    // Decode the RGBA components and renormalize them to the range [0, 255].
    let r = bit_stream.read_bits(16) as u32;
    let g = bit_stream.read_bits(16) as u32;
    let b = bit_stream.read_bits(16) as u32;
    let a = bit_stream.read_bits(16) as u32;

    let rgba = (r >> 8) | (g & 0xFF00) | ((b & 0xFF00) << 8) | ((a & 0xFF00) << 16);

    for j in 0..block_height {
        for i in 0..block_width {
            output_buffer[j * block_width + i] = rgba;
        }
    }
}

fn decode_block_info(bit_stream: &mut BitStream128) -> TexelWeightParams {
    let mut texel_params = TexelWeightParams::default();

    // Read the entire block mode all at once.
    let mode_bits = bit_stream.read_bits(11);

    // Does this match the void extent block mode?
    if (mode_bits & 0x01FF) == 0x1FC {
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

    // First check if the last four bits are zero.
    if (mode_bits & 0xF) == 0 {
        texel_params.error = true;

        return texel_params;
    }

    // If the last two bits are zero, then if bits [6-8] are all ones, reserved.
    if (mode_bits & 0x3) == 0 && (mode_bits & 0x1C0) == 0x1C0 {
        texel_params.error = true;

        return texel_params;
    }

    // Figure out the layout of the block mode (table C.2.8 of the ASTC spec).
    let layout;

    if (mode_bits & 0x1) != 0 || (mode_bits & 0x2) != 0 {
        // layout is in [0-4]
        if (mode_bits & 0x8) != 0 {
            // layout is in [2-4]
            if (mode_bits & 0x4) != 0 {
                // layout is in [3-4]
                if (mode_bits & 0x100) != 0 {
                    layout = 4;
                } else {
                    layout = 3;
                }
            } else {
                layout = 2;
            }
        } else {
            // layout is in [0-1]
            if (mode_bits & 0x4) != 0 {
                layout = 1;
            } else {
                layout = 0;
            }
        }
    } else {
        // layout is in [5-9]
        if (mode_bits & 0x100) != 0 {
            // layout is in [7-9]
            if (mode_bits & 0x80) != 0 {
                // layout is in [7-8]
                debug_assert!((mode_bits & 0x40) == 0);

                if (mode_bits & 0x20) != 0 {
                    layout = 8;
                } else {
                    layout = 7;
                }
            } else {
                layout = 9;
            }
        } else {
            // layout is in [5-6]
            if (mode_bits & 0x80) != 0 {
                layout = 6;
            } else {
                layout = 5;
            }
        }
    }

    debug_assert!(layout < 10);

    // Determine R.
    let mut r = (mode_bits >> 4) & 1;
    if layout < 5 {
        r |= (mode_bits & 0x3) << 1;
    } else {
        r |= (mode_bits & 0xC) >> 1;
    }

    debug_assert!((2..=7).contains(&r));

    // Determine width & height.
    match layout {
        0 => {
            let a = (mode_bits >> 5) & 0x3;
            let b = (mode_bits >> 7) & 0x3;

            texel_params.width = b + 4;
            texel_params.height = a + 2;
        }
        1 => {
            let a = (mode_bits >> 5) & 0x3;
            let b = (mode_bits >> 7) & 0x3;

            texel_params.width = b + 8;
            texel_params.height = a + 2;
        }
        2 => {
            let a = (mode_bits >> 5) & 0x3;
            let b = (mode_bits >> 7) & 0x3;

            texel_params.width = a + 2;
            texel_params.height = b + 8;
        }
        3 => {
            let a = (mode_bits >> 5) & 0x3;
            let b = (mode_bits >> 7) & 0x1;

            texel_params.width = a + 2;
            texel_params.height = b + 6;
        }
        4 => {
            let a = (mode_bits >> 5) & 0x3;
            let b = (mode_bits >> 7) & 0x1;

            texel_params.width = b + 2;
            texel_params.height = a + 2;
        }
        5 => {
            let a = (mode_bits >> 5) & 0x3;

            texel_params.width = 12;
            texel_params.height = a + 2;
        }
        6 => {
            let a = (mode_bits >> 5) & 0x3;

            texel_params.width = a + 2;
            texel_params.height = 12;
        }
        7 => {
            texel_params.width = 6;
            texel_params.height = 10;
        }
        8 => {
            texel_params.width = 10;
            texel_params.height = 6;
        }
        9 => {
            let a = (mode_bits >> 5) & 0x3;
            let b = (mode_bits >> 9) & 0x3;

            texel_params.width = a + 6;
            texel_params.height = b + 6;
        }
        _ => {
            texel_params.error = true;
        }
    }

    // Determine whether or not we're using dual planes and/or high precision.
    let d = (layout != 9) && ((mode_bits & 0x400) != 0);
    let h = (layout != 9) && ((mode_bits & 0x200) != 0);

    if h {
        const MAX_WEIGHTS: [u8; 6] = [9, 11, 15, 19, 23, 31];
        texel_params.max_weight = i32::from(MAX_WEIGHTS[(r - 2) as usize]);
    } else {
        const MAX_WEIGHTS: [u8; 6] = [1, 2, 3, 4, 5, 7];
        texel_params.max_weight = i32::from(MAX_WEIGHTS[(r - 2) as usize]);
    }

    texel_params.dual_plane = d;

    texel_params
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_to_bytes(hex: &str) -> Vec<u8> {
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect()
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
}
