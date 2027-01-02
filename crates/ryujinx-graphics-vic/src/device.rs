// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The VIC engine: reads the config struct on `Execute` and composites each
//! enabled slot's source surface into the output surface. Port of C#
//! `Ryujinx.Graphics.Vic.VicDevice`.
//!
//! For each enabled slot the engine reads the (NV12) source surface from guest
//! memory (de-swizzling block-linear input), runs it through the slot's
//! colour-conversion matrix into the output surface over the target rectangle,
//! and finally encodes the output surface to its format and writes it back to
//! guest memory (re-swizzling block-linear output).

use ryujinx_graphics_device::{DeviceMemory, IDeviceState};
use ryujinx_graphics_texture::layout_converter::{
    convert_block_linear_to_linear, convert_linear_to_block_linear,
};
use ryujinx_graphics_texture::size_calculator::get_block_linear_texture_size;

use crate::blender::{
    SlotGeometry, apply_output_postprocess, blend_slot, fill_background, replaces_color, soft_clamp,
};
use crate::common::pitch;
use crate::config::{
    CONFIG_STRUCT_SIZE, ConfigStruct, DeinterlaceMode, FrameFormat, OutputConfig,
    OutputSurfaceConfig, SlotConfig, SlotFieldFlags, SlotInfo,
};
use crate::format::PixelFormat;
use crate::reader::{read_nv12, read_nv21, read_rgba, read_yuv420_3plane};
use crate::registers::VicRegisters;
use crate::scaler::{deinterlace_bob, deinterlace_motion_adaptive, deinterlace_weave};
use crate::surface::{Rectangle, Surface};
use crate::writer::{
    PlaneSizes, write_a8b8g8r8, write_a8r8g8b8, write_nv12, write_nv21, write_yuv420_3plane,
};

/// Converts a `u32` field to `usize` (always lossless on the supported targets).
fn usz(value: u32) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

/// Converts a dimension to the `i32` the texture layout API uses.
fn i32_of(value: usize) -> i32 {
    i32::try_from(value).expect("VIC dimension fits in i32")
}

/// Converts a (non-negative) block-linear byte size to `usize`.
fn usize_of(value: i32) -> usize {
    usize::try_from(value).expect("block-linear size is non-negative")
}

/// Largest `BlockHeight` the block-linear layout supports (32 GOBs per block).
const MAX_BLOCK_HEIGHT: u32 = 5;

/// The GOB blocks-in-Y of a surface. Returns `None` for a block-linear surface
/// whose guest-supplied `block_height` is not a valid layout; linear surfaces
/// ignore the field.
fn gob_blocks_in_y(block_kind: u32, block_height: u32) -> Option<usize> {
    if block_kind == 0 {
        return Some(1);
    }
    if block_height > MAX_BLOCK_HEIGHT {
        tracing::warn!(block_height, "VIC: invalid block-linear block height");
        return None;
    }
    Some(1 << block_height)
}

/// The layout of a guest surface plane: dimensions, bytes-per-pixel, the GOB
/// blocks-in-Y, and whether it is linear (pitch) or block-linear.
struct PlaneLayout {
    width: usize,
    height: usize,
    bytes_per_pixel: usize,
    gob: usize,
    linear: bool,
}

impl PlaneLayout {
    /// The linear row pitch.
    const fn stride(&self) -> usize {
        pitch(self.width, self.bytes_per_pixel)
    }

    /// The plane's size in bytes in its block-linear form.
    fn block_linear_size(&self) -> usize {
        block_linear_size(self.width, self.height, self.bytes_per_pixel, self.gob)
    }
}

/// The size in bytes of a block-linear plane. Port of
/// `SurfaceCommon.GetBlockLinearSize` (VIC passes the slot's `gobBlocksInY`).
fn block_linear_size(
    width: usize,
    height: usize,
    bytes_per_pixel: usize,
    gob_blocks_in_y: usize,
) -> usize {
    usize_of(
        get_block_linear_texture_size(
            i32_of(width),
            i32_of(height),
            1,
            1,
            1,
            1,
            1,
            i32_of(bytes_per_pixel),
            i32_of(gob_blocks_in_y),
            1,
            1,
            0,
        )
        .total_size,
    )
}

/// Reusable scratch buffers for [`VicDevice`] so 60 FPS HD video compositing
/// avoids allocating and freeing multi-megabyte `Vec`s (which triggers thousands
/// of Windows kernel zero-page faults per frame).
///
/// The buffers keep whatever the previous use left in them, so each user must
/// overwrite or clear everything it goes on to read.
#[derive(Default)]
struct VicScratch {
    /// A source plane as stored in guest memory.
    block_in: Vec<u8>,
    /// The source's linear luma (or RGBA), chroma (UV or U), and V planes.
    linear_y: Vec<u8>,
    linear_uv: Vec<u8>,
    linear_v: Vec<u8>,
    /// The reference fields a plane is deinterlaced with.
    prev_field: Vec<u8>,
    next_field: Vec<u8>,
    /// The output's linear planes, like the source's.
    out_y: Vec<u8>,
    out_uv: Vec<u8>,
    out_v: Vec<u8>,
    /// An output plane as stored in guest memory.
    block_out: Vec<u8>,
    /// The slot being blended, the composite, and its flipped or transposed copy.
    source: Surface,
    output: Surface,
    postprocessed: Surface,
}

/// The VIC engine. Holds the register file, guest-memory accessor, and reusable
/// frame scratch buffers.
pub struct VicDevice<M: DeviceMemory> {
    registers: VicRegisters,
    memory: M,
    scratch: VicScratch,
}

impl<M: DeviceMemory> VicDevice<M> {
    /// Creates an idle VIC engine over `memory`.
    pub fn new(memory: M) -> Self {
        Self {
            registers: VicRegisters::new(),
            memory,
            scratch: VicScratch::default(),
        }
    }

    /// The register file.
    #[must_use]
    pub const fn registers(&self) -> &VicRegisters {
        &self.registers
    }

    /// The guest-memory accessor.
    #[must_use]
    pub const fn memory(&self) -> &M {
        &self.memory
    }

    /// Reads the register at `byte_offset`.
    #[must_use]
    pub fn read(&self, byte_offset: usize) -> u32 {
        self.registers.read(byte_offset)
    }

    /// Writes the register at `byte_offset`. Writing `Execute` runs a composite
    /// and returns whether one ran (the config parsed).
    pub fn write(&mut self, byte_offset: usize, value: u32) -> bool {
        self.registers.write(byte_offset, value);
        byte_offset == VicRegisters::execute_offset() && self.execute()
    }

    /// Composites all enabled slots into the output surface and writes it back.
    fn execute(&mut self) -> bool {
        let mut config_bytes = [0u8; CONFIG_STRUCT_SIZE];
        self.memory
            .read(self.registers.config_struct_address(), &mut config_bytes);
        let Some(config) = ConfigStruct::parse(&config_bytes) else {
            return false;
        };
        let out_cfg = &config.output_surface_config;
        let Some(out_gob) = gob_blocks_in_y(out_cfg.block_kind, out_cfg.block_height) else {
            return false;
        };

        if self.try_execute_nv12_passthrough(&config, out_gob) {
            return true;
        }

        let out_width = usz(config.output_surface_config.surface_width) + 1;
        let out_height = usz(config.output_surface_config.surface_height) + 1;
        let mut output = std::mem::take(&mut self.scratch.output);
        let mut source = std::mem::take(&mut self.scratch.source);
        output.resize(out_width, out_height);
        fill_background(&mut output, &config.output_config);

        let rect = target_rect(&config.output_config, out_width, out_height);
        for (slot_index, slot) in config.slots.iter().enumerate() {
            if !slot.config.slot_enable {
                continue;
            }
            if !self.read_source(slot, slot_index, &mut source) {
                continue;
            }
            blend_slot(
                &mut output,
                &source,
                &slot.config,
                &slot.color_matrix,
                &slot.blending,
                rect,
            );
        }

        apply_output_postprocess(
            &mut output,
            &mut self.scratch.postprocessed,
            &config.output_config,
            &config.out_color_matrix,
        );
        self.write_output(&output, &config.output_surface_config, out_gob);
        self.scratch.output = output;
        self.scratch.source = source;
        true
    }

    /// Fast path for the overwhelmingly common progressive 1:1 NV12 -> NV12
    /// pass-through (single enabled slot that replaces the background colour,
    /// color matrix disabled, unscaled rects covering the full output, clamp covers
    /// full 8-bit upsampled range `0..=1020`).
    ///
    /// Bit-for-bit identical to `read_nv12` -> `blend_slot` -> `write_nv12`,
    /// without going through two 16+ MB RGBA16 intermediate surfaces.
    #[allow(clippy::too_many_lines)]
    fn try_execute_nv12_passthrough(&mut self, config: &ConfigStruct, out_gob: usize) -> bool {
        let out_cfg = &config.output_surface_config;
        if PixelFormat::from_u32(out_cfg.pixel_format) != Some(PixelFormat::Y8V8U8N420) {
            return false;
        }

        // Must have exactly one enabled slot.
        let mut enabled: Option<(usize, &SlotInfo)> = None;
        for (idx, slot) in config.slots.iter().enumerate() {
            if slot.config.slot_enable {
                if enabled.is_some() {
                    return false;
                }
                enabled = Some((idx, slot));
            }
        }
        let Some((slot_index, slot)) = enabled else {
            return false;
        };

        let src_cfg = &slot.surface_config;
        if PixelFormat::from_u32(src_cfg.pixel_format) != Some(PixelFormat::Y8V8U8N420) {
            return false;
        }
        let frame_format = FrameFormat::from_u32(slot.config.frame_format);
        if frame_format.is_field() || frame_format.is_interlaced() {
            return false;
        }
        let (clamp_low, clamp_high) = soft_clamp(&slot.config);
        if slot.color_matrix.is_enabled()
            || config.out_color_matrix.is_enabled()
            || config.output_config.output_flip_x
            || config.output_config.output_flip_y
            || config.output_config.output_transpose
            || clamp_low != 0
            || clamp_high < 0x3fc
            || !replaces_color(
                &slot.config,
                &slot.blending,
                config.output_config.background_alpha,
            )
        {
            return false;
        }

        let out_width = usz(out_cfg.surface_width) + 1;
        let out_height = usz(out_cfg.surface_height) + 1;
        let rect = target_rect(&config.output_config, out_width, out_height);
        let src_luma_w = usz(src_cfg.luma_width) + 1;
        let src_luma_h = usz(src_cfg.luma_height) + 1;
        let src_chroma_w = usz(src_cfg.chroma_width) + 1;
        let src_chroma_h = usz(src_cfg.chroma_height) + 1;
        let Some(geometry) = SlotGeometry::resolve(
            &slot.config,
            (src_luma_w, src_luma_h),
            (out_width, out_height),
            rect,
        ) else {
            return false;
        };
        if (geometry.x_start, geometry.y_start) != (0, 0)
            || (geometry.x_end, geometry.y_end) != (out_width, out_height)
        {
            return false;
        }
        // An odd source offset would split the 2x2 luma block a chroma sample covers.
        let Some((src_x, src_y)) = geometry
            .unscaled_origin
            .filter(|(x, y)| x % 2 == 0 && y % 2 == 0)
        else {
            return false;
        };
        if src_chroma_w < src_x / 2 + out_width.div_ceil(2)
            || src_chroma_h < src_y / 2 + out_height.div_ceil(2)
        {
            return false;
        }

        let Some(src_gob) = gob_blocks_in_y(src_cfg.block_kind, src_cfg.block_height) else {
            return false;
        };
        let src_linear = src_cfg.block_kind == 0;
        let src_offs = self.registers.surface_offsets(slot_index, 0);

        let out_luma_w = usz(out_cfg.luma_width) + 1;
        let out_luma_h = usz(out_cfg.luma_height) + 1;
        let out_chroma_w = usz(out_cfg.chroma_width) + 1;
        let out_chroma_h = usz(out_cfg.chroma_height) + 1;
        let out_linear = out_cfg.block_kind == 0;
        let out_offs = self.registers.output_surface();

        let src_y_stride = pitch(src_luma_w, 1);
        let out_y_stride = pitch(out_luma_w, 1);
        let copy_w = out_luma_w.min(out_width);
        let copy_h = out_luma_h.min(out_height);

        // Deswizzle / read source luma directly into scratch `linear_y`.
        let src_y_len = src_y_stride * src_luma_h;
        self.scratch.linear_y.resize(src_y_len, 0);
        if src_linear {
            self.memory.read(src_offs.luma, &mut self.scratch.linear_y);
        } else {
            let bl_len = block_linear_size(src_luma_w, src_luma_h, 1, src_gob);
            self.scratch.block_in.resize(bl_len, 0);
            self.memory.read(src_offs.luma, &mut self.scratch.block_in);
            convert_block_linear_to_linear(
                &mut self.scratch.linear_y,
                i32_of(src_luma_w),
                i32_of(src_luma_h),
                i32_of(src_y_stride),
                1,
                i32_of(src_gob),
                &self.scratch.block_in,
            );
        }

        // Pack output luma (zero-padding any columns/rows outside copy_w x copy_h).
        let out_y_len = out_y_stride * out_luma_h;
        self.scratch.out_y.resize(out_y_len, 0);
        for y in 0..copy_h {
            let dst_row = &mut self.scratch.out_y[y * out_y_stride..(y + 1) * out_y_stride];
            let src_start = (src_y + y) * src_y_stride + src_x;
            let src_row = &self.scratch.linear_y[src_start..src_start + copy_w];
            dst_row[..copy_w].copy_from_slice(src_row);
            dst_row[copy_w..].fill(0);
        }
        if copy_h < out_luma_h {
            self.scratch.out_y[copy_h * out_y_stride..].fill(0);
        }

        // Deswizzle / read source chroma directly into scratch `linear_uv`.
        let src_uv_stride = pitch(src_chroma_w, 2);
        let src_uv_len = src_uv_stride * src_chroma_h;
        self.scratch.linear_uv.resize(src_uv_len, 0);
        if src_linear {
            self.memory
                .read(src_offs.chroma_u, &mut self.scratch.linear_uv);
        } else {
            let bl_len = block_linear_size(src_chroma_w, src_chroma_h, 2, src_gob);
            self.scratch.block_in.resize(bl_len, 0);
            self.memory
                .read(src_offs.chroma_u, &mut self.scratch.block_in);
            convert_block_linear_to_linear(
                &mut self.scratch.linear_uv,
                i32_of(src_chroma_w),
                i32_of(src_chroma_h),
                i32_of(src_uv_stride),
                2,
                i32_of(src_gob),
                &self.scratch.block_in,
            );
        }

        // Pack output chroma.
        let out_uv_stride = pitch(out_chroma_w, 2);
        let uv_copy_bytes = out_chroma_w.min(copy_w.div_ceil(2)) * 2;
        let uv_copy_h = out_chroma_h.min(copy_h.div_ceil(2));
        let out_uv_len = out_uv_stride * out_chroma_h;
        self.scratch.out_uv.resize(out_uv_len, 0);
        for y in 0..uv_copy_h {
            let dst_row = &mut self.scratch.out_uv[y * out_uv_stride..(y + 1) * out_uv_stride];
            // `src_x` luma columns are `src_x / 2` two-byte chroma pairs.
            let src_start = (src_y / 2 + y) * src_uv_stride + src_x;
            let src_row = &self.scratch.linear_uv[src_start..src_start + uv_copy_bytes];
            dst_row[..uv_copy_bytes].copy_from_slice(src_row);
            dst_row[uv_copy_bytes..].fill(0);
        }
        if uv_copy_h < out_chroma_h {
            self.scratch.out_uv[uv_copy_h * out_uv_stride..].fill(0);
        }

        // Write output planes (linear direct write or block-linear swizzle).
        let luma_layout = PlaneLayout {
            width: out_luma_w,
            height: out_luma_h,
            bytes_per_pixel: 1,
            gob: out_gob,
            linear: out_linear,
        };
        let chroma_layout = PlaneLayout {
            width: out_chroma_w,
            height: out_chroma_h,
            bytes_per_pixel: 2,
            gob: out_gob,
            linear: out_linear,
        };
        let VicScratch {
            out_y,
            out_uv,
            block_out,
            ..
        } = &mut self.scratch;
        write_plane(&self.memory, out_offs.luma, out_y, &luma_layout, block_out);
        write_plane(
            &self.memory,
            out_offs.chroma_u,
            out_uv,
            &chroma_layout,
            block_out,
        );

        true
    }

    /// Reads a source surface for `slot` from guest memory into `source` (supports
    /// NV12, NV21, 3-plane I420, and RGBA/BGRA/RGBX/BGRX, with deinterlacing).
    /// Returns whether it could.
    fn read_source(&mut self, slot: &SlotInfo, slot_index: usize, source: &mut Surface) -> bool {
        let surface_config = &slot.surface_config;
        let Some(fmt) = PixelFormat::from_u32(surface_config.pixel_format) else {
            tracing::warn!(
                format = surface_config.pixel_format,
                "VIC: unsupported input format"
            );
            return false;
        };

        let Some(gob) = gob_blocks_in_y(surface_config.block_kind, surface_config.block_height)
        else {
            return false;
        };
        let linear = surface_config.block_kind == 0;
        let luma_width = usz(surface_config.luma_width) + 1;
        let luma_height = usz(surface_config.luma_height) + 1;
        let chroma_width = usz(surface_config.chroma_width) + 1;
        let chroma_height = usz(surface_config.chroma_height) + 1;

        let frame_format = FrameFormat::from_u32(slot.config.frame_format);
        let height_shift = usize::from(frame_format.is_field());
        let size = (luma_width, luma_height << height_shift);

        match fmt {
            PixelFormat::A8B8G8R8
            | PixelFormat::A8R8G8B8
            | PixelFormat::X8B8G8R8
            | PixelFormat::X8R8G8B8 => {
                let rgba_layout = PlaneLayout {
                    width: luma_width,
                    height: luma_height,
                    bytes_per_pixel: 4,
                    gob,
                    linear,
                };
                self.read_slot_plane(&slot.config, slot_index, 0, &rgba_layout);
                let swap_rb = matches!(fmt, PixelFormat::A8R8G8B8 | PixelFormat::X8R8G8B8);
                let opaque = matches!(fmt, PixelFormat::X8B8G8R8 | PixelFormat::X8R8G8B8);
                read_rgba(
                    source,
                    &self.scratch.linear_y,
                    rgba_layout.stride(),
                    size,
                    swap_rb,
                    opaque,
                );
            }
            PixelFormat::Y8V8U8N420 | PixelFormat::Y8U8V8N420 => {
                let luma_layout = PlaneLayout {
                    width: luma_width,
                    height: luma_height,
                    bytes_per_pixel: 1,
                    gob,
                    linear,
                };
                let chroma_layout = PlaneLayout {
                    width: chroma_width,
                    height: chroma_height,
                    bytes_per_pixel: 2,
                    gob,
                    linear,
                };
                self.read_slot_plane(&slot.config, slot_index, 0, &luma_layout);
                self.read_slot_plane(&slot.config, slot_index, 1, &chroma_layout);
                let read = if fmt == PixelFormat::Y8U8V8N420 {
                    read_nv21
                } else {
                    read_nv12
                };
                read(
                    source,
                    &self.scratch.linear_y,
                    luma_layout.stride(),
                    &self.scratch.linear_uv,
                    chroma_layout.stride(),
                    size,
                );
            }
            PixelFormat::Y8U8V8P420 => {
                let luma_layout = PlaneLayout {
                    width: luma_width,
                    height: luma_height,
                    bytes_per_pixel: 1,
                    gob,
                    linear,
                };
                let chroma_layout = PlaneLayout {
                    width: chroma_width,
                    height: chroma_height,
                    bytes_per_pixel: 1,
                    gob,
                    linear,
                };
                self.read_slot_plane(&slot.config, slot_index, 0, &luma_layout);
                self.read_slot_plane(&slot.config, slot_index, 1, &chroma_layout);
                self.read_slot_plane(&slot.config, slot_index, 2, &chroma_layout);
                read_yuv420_3plane(
                    source,
                    &self.scratch.linear_y,
                    luma_layout.stride(),
                    &self.scratch.linear_uv,
                    &self.scratch.linear_v,
                    chroma_layout.stride(),
                    size,
                );
            }
        }
        true
    }

    /// Reads one plane (`plane_idx`: 0 = luma/RGBA, 1 = `chroma_u`/UV, 2 = `chroma_v`)
    /// for `slot_index` into its linear scratch plane, applying strided field
    /// placement and deinterlacing.
    fn read_slot_plane(
        &mut self,
        config: &SlotConfig,
        slot_index: usize,
        plane_idx: u8,
        layout: &PlaneLayout,
    ) {
        let is_luma = plane_idx == 0;
        let frame_format = FrameFormat::from_u32(config.frame_format);
        let is_field = frame_format.is_field();
        let is_top_field = if frame_format.is_interlaced() {
            let is_current_top = if is_luma {
                config.field_flags.contains(SlotFieldFlags::IS_EVEN)
            } else {
                config.field_flags.contains(SlotFieldFlags::CHROMA_EVEN)
            };
            is_current_top ^ frame_format.is_interlaced_bottom_first()
        } else {
            frame_format.is_top_field(is_luma)
        };
        let stride = layout.stride();
        let plane_addr = |frame_idx: usize| {
            let offs = self.registers.surface_offsets(slot_index, frame_idx);
            match plane_idx {
                0 => offs.luma,
                1 => offs.chroma_u,
                _ => offs.chroma_v,
            }
        };

        let VicScratch {
            block_in,
            linear_y,
            linear_uv,
            linear_v,
            prev_field,
            next_field,
            ..
        } = &mut self.scratch;
        let buffer = match plane_idx {
            0 => linear_y,
            1 => linear_uv,
            _ => linear_v,
        };
        let memory = &self.memory;
        let field = is_field.then_some(is_top_field);
        read_plane(memory, plane_addr(0), layout, field, block_in, buffer);

        if is_field || frame_format.is_interlaced() {
            let mut read_reference = |flag: u8, frame_idx: usize, reference: &mut Vec<u8>| {
                if !config.field_flags.contains(flag) {
                    reference.clear();
                    return;
                }
                read_plane(
                    memory,
                    plane_addr(frame_idx),
                    layout,
                    None,
                    block_in,
                    reference,
                );
                // For full-frame interlaced inputs, keep the complementary half-height field.
                if !is_field {
                    keep_alternate_rows(reference, stride, usize::from(is_top_field));
                }
            };
            read_reference(SlotFieldFlags::PREV_FIELD_ENABLE, 1, prev_field);
            read_reference(SlotFieldFlags::NEXT_FIELD_ENABLE, 2, next_field);
            let row_bytes = layout.width * layout.bytes_per_pixel;
            match DeinterlaceMode::from_u32(config.deinterlace_mode) {
                Some(DeinterlaceMode::Weave) => {
                    deinterlace_weave(buffer, prev_field, row_bytes, stride, is_top_field);
                }
                Some(DeinterlaceMode::BobField | DeinterlaceMode::Bob) => {
                    deinterlace_bob(buffer, row_bytes, stride, is_top_field);
                }
                Some(DeinterlaceMode::NewBob | DeinterlaceMode::Disi1) => {
                    deinterlace_motion_adaptive(
                        buffer,
                        prev_field,
                        next_field,
                        row_bytes,
                        stride,
                        is_top_field,
                    );
                }
                Some(DeinterlaceMode::WeaveLumaBobFieldChroma) => {
                    if is_luma {
                        deinterlace_weave(buffer, prev_field, row_bytes, stride, is_top_field);
                    } else {
                        deinterlace_bob(buffer, row_bytes, stride, is_top_field);
                    }
                }
                None => {
                    tracing::warn!(
                        mode = config.deinterlace_mode,
                        "VIC: unsupported deinterlace mode"
                    );
                }
            }
        }
    }

    /// Encodes the output surface to its format and writes it to guest memory.
    fn write_output(&mut self, output: &Surface, config: &OutputSurfaceConfig, gob: usize) {
        let offsets = self.registers.output_surface();
        let linear = config.block_kind == 0;
        let Some(format) = PixelFormat::from_u32(config.pixel_format) else {
            tracing::warn!(
                format = config.pixel_format,
                "VIC: unsupported output format"
            );
            return;
        };
        // C# `WriteNv12` sizes the luma/chroma planes from `OutLumaWidth+1`/
        // `OutChromaWidth+1` (word1), NOT the composited surface size.
        let sizes = PlaneSizes {
            luma: (usz(config.luma_width) + 1, usz(config.luma_height) + 1),
            chroma: (usz(config.chroma_width) + 1, usz(config.chroma_height) + 1),
        };
        let VicScratch {
            out_y,
            out_uv,
            out_v,
            block_out,
            ..
        } = &mut self.scratch;
        let mut write = |address, plane: &[u8], (width, height), bytes_per_pixel| {
            let layout = PlaneLayout {
                width,
                height,
                bytes_per_pixel,
                gob,
                linear,
            };
            write_plane(&self.memory, address, plane, &layout, block_out);
        };

        match format {
            PixelFormat::A8B8G8R8 | PixelFormat::X8B8G8R8 => {
                write_a8b8g8r8(output, out_y);
                write(offsets.luma, out_y, (output.width(), output.height()), 4);
            }
            PixelFormat::A8R8G8B8 | PixelFormat::X8R8G8B8 => {
                write_a8r8g8b8(output, out_y);
                write(offsets.luma, out_y, (output.width(), output.height()), 4);
            }
            PixelFormat::Y8V8U8N420 | PixelFormat::Y8U8V8N420 => {
                if format == PixelFormat::Y8U8V8N420 {
                    write_nv21(output, sizes, out_y, out_uv);
                } else {
                    write_nv12(output, sizes, out_y, out_uv);
                }
                write(offsets.luma, out_y, sizes.luma, 1);
                write(offsets.chroma_u, out_uv, sizes.chroma, 2);
            }
            PixelFormat::Y8U8V8P420 => {
                write_yuv420_3plane(output, sizes, out_y, out_uv, out_v);
                write(offsets.luma, out_y, sizes.luma, 1);
                write(offsets.chroma_u, out_uv, sizes.chroma, 1);
                write(offsets.chroma_v, out_v, sizes.chroma, 1);
            }
        }
    }
}

/// Reads a plane from guest memory into `plane` as linear (256-pitch) scanlines,
/// de-swizzling block-linear input through `block_linear`. The scanlines of a
/// single `field` (`Some(is_top_field)`) land on every other row, and the rows
/// between them are zeroed.
fn read_plane(
    memory: &impl DeviceMemory,
    address: u64,
    layout: &PlaneLayout,
    field: Option<bool>,
    block_linear: &mut Vec<u8>,
    plane: &mut Vec<u8>,
) {
    let stride = layout.stride();
    let (start, row_stride) = match field {
        None => (0, stride),
        Some(true) => (0, stride * 2),
        Some(false) => (stride, stride * 2),
    };
    plane.resize(row_stride * layout.height, 0);
    let row_bytes = if layout.linear {
        if field.is_none() {
            memory.read(address, plane);
            return;
        }
        block_linear.resize(stride * layout.height, 0);
        memory.read(address, block_linear);
        for (row, source) in plane
            .chunks_exact_mut(row_stride)
            .zip(block_linear.chunks_exact(stride))
        {
            row[start..start + stride].copy_from_slice(source);
        }
        stride
    } else {
        block_linear.resize(layout.block_linear_size(), 0);
        memory.read(address, block_linear);
        convert_block_linear_to_linear(
            &mut plane[start..],
            i32_of(layout.width),
            i32_of(layout.height),
            i32_of(row_stride),
            i32_of(layout.bytes_per_pixel),
            i32_of(layout.gob),
            block_linear,
        );
        layout.width * layout.bytes_per_pixel
    };
    for row in plane.chunks_exact_mut(row_stride) {
        row[..start].fill(0);
        row[start + row_bytes..].fill(0);
    }
}

/// Keeps every other `stride`-byte row of `plane`, beginning with row `first`.
fn keep_alternate_rows(plane: &mut Vec<u8>, stride: usize, first: usize) {
    let mut kept = 0;
    for start in (first * stride..plane.len()).step_by(stride * 2) {
        plane.copy_within(start..start + stride, kept);
        kept += stride;
    }
    plane.truncate(kept);
}

/// Writes a linear (256-pitch) plane to guest memory, re-swizzling it to
/// block-linear through `block_linear` when the output is not linear.
fn write_plane(
    memory: &impl DeviceMemory,
    address: u64,
    plane: &[u8],
    layout: &PlaneLayout,
    block_linear: &mut Vec<u8>,
) {
    if layout.linear {
        memory.write(address, plane);
        return;
    }
    // The conversion skips the padding of partly covered blocks, which must not
    // carry an earlier plane into guest memory.
    block_linear.clear();
    block_linear.resize(layout.block_linear_size(), 0);
    convert_linear_to_block_linear(
        block_linear,
        i32_of(layout.width),
        i32_of(layout.height),
        i32_of(layout.stride()),
        i32_of(layout.bytes_per_pixel),
        i32_of(layout.gob),
        plane,
    );
    memory.write(address, block_linear);
}

/// Lets the host1x command processor drive VIC: register writes are routed
/// through [`IDeviceState`] (byte offsets, `i32` values). This is what makes a
/// `VicDevice` registerable with `Host1xDevice` for the `Vic` class.
impl<M: DeviceMemory + Send + Sync> IDeviceState for VicDevice<M> {
    fn read(&self, offset: i32) -> i32 {
        // Inherent `read` (a `u32`-valued register) wins over the trait method.
        let value = self.read(usize::try_from(offset).unwrap_or(0));
        i32::from_ne_bytes(value.to_ne_bytes())
    }

    fn write(&mut self, offset: i32, data: i32) {
        let value = u32::from_ne_bytes(data.to_ne_bytes());
        let _ran = self.write(usize::try_from(offset).unwrap_or(0), value);
    }
}

/// Computes the target rectangle from the output config. Port of the rectangle
/// math in `VicDevice.Execute`.
fn target_rect(output_config: &OutputConfig, out_width: usize, out_height: usize) -> Rectangle {
    let x1 = i32_of(usz(output_config.left));
    let y1 = i32_of(usz(output_config.top));
    let x2 = i32_of(usz(output_config.right)) + 1;
    let y2 = i32_of(usz(output_config.bottom)) + 1;

    let target_x = x1.min(x2);
    let target_y = y1.min(y2);
    let target_w = (i32_of(out_width) - target_x).min((x2 - x1).abs());
    let target_h = (i32_of(out_height) - target_y).min((y2 - y1).abs());
    Rectangle::new(target_x, target_y, target_w, target_h)
}

#[cfg(test)]
mod tests {
    use super::{VicDevice, VicScratch, block_linear_size, gob_blocks_in_y, i32_of};
    use crate::common::pitch;
    use crate::config::CONFIG_STRUCT_SIZE;
    use crate::registers::VicRegisters;
    use ryujinx_graphics_device::DeviceMemory;
    use ryujinx_graphics_texture::layout_converter::convert_linear_to_block_linear;
    use std::cell::RefCell;

    struct FlatMemory {
        bytes: RefCell<Vec<u8>>,
    }
    impl FlatMemory {
        fn new(size: usize) -> Self {
            Self {
                bytes: RefCell::new(vec![0; size]),
            }
        }
    }
    impl DeviceMemory for FlatMemory {
        fn read(&self, address: u64, buffer: &mut [u8]) {
            let bytes = self.bytes.borrow();
            let base = usize::try_from(address).unwrap();
            for (i, out) in buffer.iter_mut().enumerate() {
                *out = bytes.get(base + i).copied().unwrap_or(0);
            }
        }
        fn write(&self, address: u64, data: &[u8]) {
            let mut bytes = self.bytes.borrow_mut();
            let base = usize::try_from(address).unwrap();
            for (i, &b) in data.iter().enumerate() {
                if let Some(slot) = bytes.get_mut(base + i) {
                    *slot = b;
                }
            }
        }
    }

    /// ORs `value << (bit % 64)` into the 64-bit word at byte offset `word`.
    fn set(buf: &mut [u8], word: usize, bit: u32, value: u64) {
        let mut w = u64::from_le_bytes(buf[word..word + 8].try_into().unwrap());
        w |= value << (bit & 63);
        buf[word..word + 8].copy_from_slice(&w.to_le_bytes());
    }

    /// Builds a 64x64 config: NV12 input slot 0 (`block_kind` = `slot_blk_kind`,
    /// `block_height` = `slot_blk_h`), identity colour matrix, `A8B8G8R8` linear
    /// out.
    fn build_config(slot_blk_kind: u64, slot_blk_h: u64) -> Vec<u8> {
        let mut c = vec![0u8; CONFIG_STRUCT_SIZE];
        // OutputConfig @ 0x10, word1 @ 0x18: target rect (0, 0, 63, 63).
        set(&mut c, 0x18, 80, 63); // right
        set(&mut c, 0x18, 112, 63); // bottom
        // OutputSurfaceConfig @ 0x20: A8B8G8R8 (31), linear, 64x64.
        set(&mut c, 0x20, 0, 31); // pixel_format
        set(&mut c, 0x20, 32, 63); // surface_width - 1
        set(&mut c, 0x20, 46, 63); // surface_height - 1
        // Slot 0 SlotConfig @ 0x90: enable; clamp 0..1023.
        set(&mut c, 0x90, 0, 1); // slot_enable
        set(&mut c, 0xA0, 138, 1023); // soft_clamp_high
        // Slot 0 SlotSurfaceConfig @ 0xD0: NV12 (68), 64x64 luma, 32x32 chroma.
        set(&mut c, 0xD0, 0, 68); // pixel_format
        set(&mut c, 0xD0, 11, slot_blk_kind); // block_kind
        set(&mut c, 0xD0, 15, slot_blk_h); // block_height
        set(&mut c, 0xD8, 64, 63); // luma_width - 1 (SlotLumaWidth, word1)
        set(&mut c, 0xD8, 78, 63); // luma_height - 1 (SlotLumaHeight, word1)
        set(&mut c, 0xD8, 96, 31); // chroma_width - 1
        set(&mut c, 0xD8, 110, 31); // chroma_height - 1
        // Slot 0 ColorMatrix @ 0xF0: identity (256 diagonal, enable).
        set(&mut c, 0xF0, 0, 256); // c00
        set(&mut c, 0xF8, 84, 256); // c11
        set(&mut c, 0xF8, 127, 1); // enable
        set(&mut c, 0x100, 168, 256); // c22
        c
    }

    /// Programs the registers and runs the composite over `mem`, returning the
    /// device so the output can be read back.
    fn run(mem: FlatMemory) -> VicDevice<FlatMemory> {
        let mut device = VicDevice::new(mem);
        device.write(0x708, 0x10); // SetConfigStructOffset -> 0x1000
        device.write(0x400, 0x40); // slot 0 frame 0 luma  -> 0x4000
        device.write(0x404, 0x80); // slot 0 frame 0 chroma -> 0x8000
        device.write(0x720, 0x100); // SetOutputSurface luma -> 0x10000
        assert!(
            device.write(VicRegisters::execute_offset(), 0),
            "composite should run"
        );
        device
    }

    fn assert_red_output(device: &VicDevice<FlatMemory>) {
        // A8B8G8R8 output at 0x10000: identity matrix -> [Y, U, V, A] = [0x40, 0x80, 0xC0, 0xFF].
        let mut out = vec![0u8; 4];
        device.memory().read(0x10000, &mut out);
        assert_eq!(out, [0x40, 0x80, 0xC0, 0xFF]);
        // A pixel mid-surface is the same (uniform input).
        let mut mid = vec![0u8; 4];
        device.memory().read(0x10000 + 30 * 4, &mut mid);
        assert_eq!(mid, [0x40, 0x80, 0xC0, 0xFF]);
    }

    #[test]
    fn composites_linear_nv12_to_rgba() {
        let mem = FlatMemory::new(0x20000);
        mem.write(0x1000, &build_config(0, 0)); // linear input
        mem.write(0x4000, &vec![0x40u8; pitch(64, 1) * 64]); // Y plane
        mem.write(0x8000, &[0x80u8, 0xC0].repeat(pitch(32, 2) * 32 / 2)); // UV plane
        assert_red_output(&run(mem));
    }

    /// A `Send + Sync` flat memory (so `VicDevice` can impl `IDeviceState`).
    struct SyncMemory {
        bytes: std::sync::Mutex<Vec<u8>>,
    }
    impl SyncMemory {
        fn new(size: usize) -> Self {
            Self {
                bytes: std::sync::Mutex::new(vec![0; size]),
            }
        }
    }
    impl DeviceMemory for SyncMemory {
        fn read(&self, address: u64, buffer: &mut [u8]) {
            let bytes = self.bytes.lock().unwrap();
            let base = usize::try_from(address).unwrap();
            for (i, out) in buffer.iter_mut().enumerate() {
                *out = bytes.get(base + i).copied().unwrap_or(0);
            }
        }
        fn write(&self, address: u64, data: &[u8]) {
            let mut bytes = self.bytes.lock().unwrap();
            let base = usize::try_from(address).unwrap();
            for (i, &b) in data.iter().enumerate() {
                if let Some(slot) = bytes.get_mut(base + i) {
                    *slot = b;
                }
            }
        }
    }

    #[test]
    fn composites_when_driven_through_idevicestate() {
        use ryujinx_graphics_device::IDeviceState;

        let mem = SyncMemory::new(0x20000);
        mem.write(0x1000, &build_config(0, 0)); // linear input
        mem.write(0x4000, &vec![0x40u8; pitch(64, 1) * 64]);
        mem.write(0x8000, &[0x80u8, 0xC0].repeat(pitch(32, 2) * 32 / 2));

        let mut device = VicDevice::new(mem);
        // Program the registers and trigger Execute via the host1x-facing trait.
        let state: &mut dyn IDeviceState = &mut device;
        state.write(0x708, 0x10); // SetConfigStructOffset
        state.write(0x400, 0x40); // slot 0 luma
        state.write(0x404, 0x80); // slot 0 chroma
        state.write(0x720, 0x100); // output surface
        state.write(i32::try_from(VicRegisters::execute_offset()).unwrap(), 0); // Execute

        let mut out = vec![0u8; 4];
        device.memory().read(0x10000, &mut out);
        assert_eq!(out, [0x40, 0x80, 0xC0, 0xFF]);
    }

    #[test]
    fn composites_block_linear_nv12_to_rgba() {
        let gob = 16usize; // block_height = 4
        let mem = FlatMemory::new(0x20000);
        mem.write(0x1000, &build_config(1, 4)); // block-linear input

        // Swizzle the linear Y/UV planes into block-linear at the source offsets.
        let y_linear = vec![0x40u8; pitch(64, 1) * 64];
        let mut y_bl = vec![0u8; block_linear_size(64, 64, 1, gob)];
        convert_linear_to_block_linear(
            &mut y_bl,
            64,
            64,
            i32_of(pitch(64, 1)),
            1,
            i32_of(gob),
            &y_linear,
        );
        mem.write(0x4000, &y_bl);

        let uv_linear = [0x80u8, 0xC0].repeat(pitch(32, 2) * 32 / 2);
        let mut uv_bl = vec![0u8; block_linear_size(32, 32, 2, gob)];
        convert_linear_to_block_linear(
            &mut uv_bl,
            32,
            32,
            i32_of(pitch(32, 2)),
            2,
            i32_of(gob),
            &uv_linear,
        );
        mem.write(0x8000, &uv_bl);

        assert_red_output(&run(mem));
    }

    /// Builds a 64x64 NV12 (slot 0) -> NV12 config with the colour matrix disabled:
    /// block-linear input (`block_height` 1 -> gob 2) and a linear output whose
    /// 128-wide planes are wider than the surface (mirrors a 1920x1088 surface
    /// written into 2048-stride planes).
    fn build_nv12_config() -> Vec<u8> {
        let mut c = vec![0u8; CONFIG_STRUCT_SIZE];
        set(&mut c, 0x18, 80, 63); // OutputConfig right
        set(&mut c, 0x18, 112, 63); // OutputConfig bottom
        set(&mut c, 0x20, 0, 68); // output pixel_format
        set(&mut c, 0x20, 32, 63); // surface_width - 1
        set(&mut c, 0x20, 46, 63); // surface_height - 1
        set(&mut c, 0x28, 64, 127); // luma_width - 1
        set(&mut c, 0x28, 78, 63); // luma_height - 1
        set(&mut c, 0x28, 96, 63); // chroma_width - 1
        set(&mut c, 0x28, 110, 31); // chroma_height - 1
        set(&mut c, 0x90, 0, 1); // slot_enable
        set(&mut c, 0xA0, 138, 1023); // soft_clamp_high
        set(&mut c, 0xD0, 0, 68); // slot pixel_format
        set(&mut c, 0xD0, 11, 1); // block_kind
        set(&mut c, 0xD0, 15, 1); // block_height
        set(&mut c, 0xD8, 64, 63); // luma_width - 1
        set(&mut c, 0xD8, 78, 63); // luma_height - 1
        set(&mut c, 0xD8, 96, 31); // chroma_width - 1
        set(&mut c, 0xD8, 110, 31); // chroma_height - 1
        c
    }

    /// Shrinks the output surface and target rect of `c` to 32x32.
    fn shrink_output_to_32(c: &mut [u8]) {
        c[0x18..0x20].fill(0);
        set(c, 0x18, 80, 31);
        set(c, 0x18, 112, 31);
        c[0x20..0x28].fill(0);
        set(c, 0x20, 0, 68);
        set(c, 0x20, 32, 31);
        set(c, 0x20, 46, 31);
    }

    /// Programs slot 0's inclusive `[left, top, right, bottom]` pixel rects.
    fn set_slot_rects(c: &mut [u8], src: [u64; 4], dst: [u64; 4]) {
        set(c, 0xB0, 256, src[0] << 16);
        set(c, 0xB0, 288, src[2] << 16);
        set(c, 0xB8, 320, src[1] << 16);
        set(c, 0xB8, 352, src[3] << 16);
        set(c, 0xC0, 384, dst[0]);
        set(c, 0xC0, 400, dst[2]);
        set(c, 0xC0, 416, dst[1]);
        set(c, 0xC0, 432, dst[3]);
    }

    /// Enables an identity slot colour matrix, which changes no pixel but rules
    /// out the passthrough copy.
    fn force_rgba16_path(c: &mut [u8]) {
        set(c, 0xF0, 0, 256); // c00
        set(c, 0xF8, 84, 256); // c11
        set(c, 0xF8, 127, 1); // enable
        set(c, 0x100, 168, 256); // c22
    }

    /// A 64x64 NV12 picture as linear 256-pitch planes.
    fn nv12_picture() -> (Vec<u8>, Vec<u8>) {
        let y_stride = pitch(64, 1);
        let mut luma = vec![0u8; y_stride * 64];
        for row in 0..64 {
            for col in 0..64 {
                luma[row * y_stride + col] = u8::try_from((row * 3 + col * 5) & 0xff).unwrap();
            }
        }
        let uv_stride = pitch(32, 2);
        let mut chroma = vec![0u8; uv_stride * 32];
        for row in 0..32 {
            for col in 0..32 {
                chroma[row * uv_stride + col * 2] = u8::try_from((row + col * 7) & 0xff).unwrap();
                chroma[row * uv_stride + col * 2 + 1] =
                    u8::try_from((row * 11 + col) & 0xff).unwrap();
            }
        }
        (luma, chroma)
    }

    /// Composites [`nv12_picture`] with `config` and returns whether the
    /// passthrough ran, plus the output luma and chroma planes.
    fn run_nv12(config: &[u8]) -> (bool, Vec<u8>, Vec<u8>) {
        let gob = 2;
        let (luma, chroma) = nv12_picture();
        let swizzle = |linear: &[u8], width: usize, height: usize, bpp: usize| {
            let mut out = vec![0u8; block_linear_size(width, height, bpp, gob)];
            convert_linear_to_block_linear(
                &mut out,
                i32_of(width),
                i32_of(height),
                i32_of(pitch(width, bpp)),
                i32_of(bpp),
                i32_of(gob),
                linear,
            );
            out
        };
        let mem = FlatMemory::new(0x40000);
        mem.write(0x1000, config);
        mem.write(0x4000, &swizzle(&luma, 64, 64, 1));
        mem.write(0x10000, &swizzle(&chroma, 32, 32, 2));

        let mut device = VicDevice::new(mem);
        device.write(0x708, 0x10);
        device.write(0x400, 0x40);
        device.write(0x404, 0x100);
        device.write(0x720, 0x200);
        device.write(0x724, 0x280);
        assert!(device.write(VicRegisters::execute_offset(), 0));

        let mut out_y = vec![0u8; pitch(128, 1) * 64];
        let mut out_uv = vec![0u8; pitch(64, 2) * 32];
        device.memory().read(0x20000, &mut out_y);
        device.memory().read(0x28000, &mut out_uv);
        // Only the RGBA16 pipeline uses the scratch surfaces.
        let fast = device.scratch.output.pixels().is_empty();
        (fast, out_y, out_uv)
    }

    /// Asserts `config` takes the passthrough and matches the RGBA16 pipeline,
    /// returning the output planes.
    fn assert_passthrough_matches(config: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let (fast, fast_y, fast_uv) = run_nv12(config);
        assert!(fast, "expected the NV12 passthrough");
        let mut slow_config = config.to_vec();
        force_rgba16_path(&mut slow_config);
        let (slow, slow_y, slow_uv) = run_nv12(&slow_config);
        assert!(!slow, "expected the RGBA16 pipeline");
        assert_eq!(fast_y, slow_y, "luma must match RGBA16 path bit-for-bit");
        assert_eq!(
            fast_uv, slow_uv,
            "chroma must match RGBA16 path bit-for-bit"
        );
        (fast_y, fast_uv)
    }

    #[test]
    fn nv12_passthrough_matches_rgba16_pipeline_with_stride_padding() {
        let (luma, _) = assert_passthrough_matches(&build_nv12_config());
        let (expected, _) = nv12_picture();
        assert_eq!(luma[..64], expected[..64]);
        // Verify padded columns beyond surface width (64..128) are zeroed.
        assert!(luma[64..128].iter().all(|&b| b == 0));
    }

    #[test]
    fn nv12_passthrough_accepts_explicit_full_frame_rects() {
        let mut config = build_nv12_config();
        set_slot_rects(&mut config, [0, 0, 63, 63], [0, 0, 63, 63]);
        let (luma, chroma) = assert_passthrough_matches(&config);
        let (expected_y, expected_uv) = nv12_picture();
        assert_eq!(luma[..64], expected_y[..64]);
        assert_eq!(chroma[..64], expected_uv[..64]);
    }

    #[test]
    fn nv12_passthrough_applies_even_source_offsets_to_both_planes() {
        let mut config = build_nv12_config();
        shrink_output_to_32(&mut config);
        set_slot_rects(&mut config, [10, 6, 41, 37], [0, 0, 31, 31]);
        let (luma, chroma) = assert_passthrough_matches(&config);
        let (expected_y, expected_uv) = nv12_picture();
        let start = 6 * pitch(64, 1) + 10;
        assert_eq!(luma[..32], expected_y[start..start + 32]);
        let start = 3 * pitch(32, 2) + 10;
        assert_eq!(chroma[..32], expected_uv[start..start + 32]);
    }

    #[test]
    fn nv12_passthrough_declines_odd_offsets_scaling_and_translucency() {
        // An odd offset cannot be copied in whole chroma samples.
        let mut odd = build_nv12_config();
        shrink_output_to_32(&mut odd);
        set_slot_rects(&mut odd, [11, 6, 42, 37], [0, 0, 31, 31]);
        let (fast, luma, _) = run_nv12(&odd);
        assert!(!fast);
        let start = 6 * pitch(64, 1) + 11;
        assert_eq!(luma[..32], nv12_picture().0[start..start + 32]);

        let mut scaled = build_nv12_config();
        set_slot_rects(&mut scaled, [0, 0, 31, 31], [0, 0, 63, 63]);
        assert!(!run_nv12(&scaled).0);

        // Alpha-over at K1 = 512 halves the picture over the black background.
        let mut translucent = build_nv12_config();
        set(&mut translucent, 0x130, 0, 512); // alpha_k1
        set(&mut translucent, 0x130, 32, 3); // src_fact_c = K1 * src_a
        set(&mut translucent, 0x130, 36, 4); // dst_fact_c = 1 - K1 * src_a
        let (fast, luma, _) = run_nv12(&translucent);
        assert!(!fast, "a translucent slot must be blended");
        assert_eq!((nv12_picture().0[20], luma[20]), (100, 50));
    }

    #[test]
    fn nv12_passthrough_treats_zero_soft_clamp_as_unclamped() {
        let mut config = build_nv12_config();
        config[0xA0..0xA8].fill(0);
        let (luma, _) = assert_passthrough_matches(&config);
        assert_eq!(luma[..64], nv12_picture().0[..64]);
    }

    /// Replaces `.2` bits from bit `.1` of the config word at `.0` with `.3`.
    type Edit = (usize, u32, u32, u64);

    /// [`build_nv12_config`] with `edits` applied.
    fn edited_nv12_config(edits: &[Edit]) -> Vec<u8> {
        let mut config = build_nv12_config();
        for &(word, bit, bits, value) in edits {
            let bytes: &mut [u8] = &mut config[word..word + 8];
            let old = u64::from_le_bytes(bytes.try_into().unwrap());
            let mask = ((1 << bits) - 1) << (bit & 63);
            let new = (old & !mask) | (value << (bit & 63));
            bytes.copy_from_slice(&new.to_le_bytes());
        }
        config
    }

    /// Configs that between them cover every format, both layouts, deinterlacing,
    /// partial coverage and output flips, at several surface sizes.
    fn varied_configs() -> Vec<Vec<u8>> {
        // Rules out the passthrough copy.
        const CLAMP: Edit = (0xA0, 138, 10, 1000);
        const TO_RGBA: Edit = (0x20, 0, 7, 31);
        let variants: [&[Edit]; 27] = [
            &[],
            &[CLAMP],
            // A slot that covers only part of the output, over black and a colour.
            &[(0xC0, 384, 14, 8), (0xC0, 400, 14, 39), (0xC0, 432, 14, 39)],
            &[(0xC0, 384, 14, 8), (0xC0, 400, 14, 39), (0x10, 16, 10, 300)],
            // No slot at all.
            &[(0x90, 0, 1, 0)],
            // Single fields: bob, then an unknown mode that leaves rows unfilled.
            &[(0x90, 16, 4, 3), (0x98, 104, 4, 1)],
            &[(0x90, 16, 4, 4), (0x98, 104, 4, 9)],
            &[(0x90, 16, 4, 3), (0x98, 104, 4, 9), (0xD0, 11, 4, 0)],
            // Interlaced frames: weave and motion-adaptive, then no references.
            &[(0x90, 16, 4, 1), (0x90, 9, 2, 3)],
            &[(0x90, 16, 4, 2), (0x90, 9, 2, 3), (0x98, 104, 4, 3)],
            &[(0x90, 16, 4, 1)],
            // Output formats, then block-linear outputs with block padding.
            &[(0x20, 0, 7, 67)],
            &[(0x20, 0, 7, 72)],
            &[TO_RGBA],
            &[(0x20, 0, 7, 32)],
            &[
                (0x20, 11, 4, 1),
                (0x20, 15, 4, 2),
                (0x28, 78, 14, 39),
                (0x28, 110, 14, 19),
            ],
            &[
                CLAMP,
                (0x20, 11, 4, 1),
                (0x20, 15, 4, 2),
                (0x28, 78, 14, 39),
                (0x28, 110, 14, 19),
            ],
            &[
                TO_RGBA,
                (0x20, 11, 4, 1),
                (0x20, 15, 4, 2),
                (0x20, 46, 14, 39),
            ],
            // Source formats and layouts.
            &[CLAMP, (0xD0, 11, 4, 0)],
            &[TO_RGBA, (0xD0, 0, 7, 31)],
            &[TO_RGBA, (0xD0, 0, 7, 36)],
            &[(0xD0, 0, 7, 67)],
            &[(0xD0, 0, 7, 72)],
            // Chroma planes smaller than the luma plane needs.
            &[CLAMP, (0xD8, 96, 14, 7), (0xD8, 110, 14, 7)],
            &[(0xD0, 0, 7, 72), (0xD8, 96, 14, 7), (0xD8, 110, 14, 7)],
            // Flipped and transposed outputs.
            &[TO_RGBA, (0x20, 46, 14, 31), (0x10, 48, 3, 5)],
            &[TO_RGBA, (0x10, 48, 3, 2)],
        ];
        variants.map(edited_nv12_config).into()
    }

    /// An engine whose source planes, for three frames, hold a varied pattern.
    fn device_with_sources() -> VicDevice<FlatMemory> {
        let pattern: Vec<u8> = (0..0x1_C000u32)
            .map(|i| (i.wrapping_mul(0x9E37_79B1) >> 24).to_le_bytes()[0])
            .collect();
        let mem = FlatMemory::new(0x38000);
        mem.write(0x4000, &pattern);
        let mut device = VicDevice::new(mem);
        device.write(0x708, 0x10);
        for (i, address) in [
            0x40, 0x100, 0x140, // current frame
            0x60, 0x110, 0x150, // previous frame
            0x61, 0x111, 0x151, // next frame
        ]
        .into_iter()
        .enumerate()
        {
            device.write(0x400 + i * 4, address);
        }
        for (i, address) in [0x200, 0x280, 0x300].into_iter().enumerate() {
            device.write(0x720 + i * 4, address);
        }
        device
    }

    /// Composites `config` over an output area full of `0xAA` and returns the area.
    fn render(device: &mut VicDevice<FlatMemory>, config: &[u8]) -> Vec<u8> {
        let mut output = vec![0xAA; 0x18000];
        device.memory().write(0x1000, config);
        device.memory().write(0x20000, &output);
        assert!(device.write(VicRegisters::execute_offset(), 0));
        device.memory().read(0x20000, &mut output);
        output
    }

    /// The capacity of every scratch buffer.
    fn scratch_capacities(device: &mut VicDevice<FlatMemory>) -> Vec<usize> {
        let VicScratch {
            block_in,
            linear_y,
            linear_uv,
            linear_v,
            prev_field,
            next_field,
            out_y,
            out_uv,
            out_v,
            block_out,
            source,
            output,
            postprocessed,
        } = &mut device.scratch;
        let planes = [
            block_in, linear_y, linear_uv, linear_v, prev_field, next_field, out_y, out_uv, out_v,
            block_out,
        ];
        let surfaces = [source, output, postprocessed];
        planes
            .into_iter()
            .map(|plane| plane.capacity())
            .chain(surfaces.into_iter().map(|surface| surface.capacity()))
            .collect()
    }

    #[test]
    fn reused_scratch_renders_like_a_fresh_device() {
        let configs = varied_configs();
        let expected: Vec<_> = configs
            .iter()
            .map(|config| render(&mut device_with_sources(), config))
            .collect();

        let mut device = device_with_sources();
        let mut capacities = Vec::new();
        for pass in 0..3 {
            for (i, (config, expected)) in configs.iter().zip(&expected).enumerate() {
                let output = render(&mut device, config);
                assert!(output == *expected, "config {i} differs in pass {pass}");
            }
            capacities.push(scratch_capacities(&mut device));
        }
        // The first pass has grown every buffer to the size the others need.
        assert!(capacities[0].iter().all(|&capacity| capacity > 0));
        assert_eq!(capacities[1], capacities[0]);
        assert_eq!(capacities[2], capacities[0]);
    }

    #[test]
    fn nv12_passthrough_clears_the_padding_of_partial_blocks() {
        // 40 luma and 20 chroma rows in blocks of 32.
        let mut config = edited_nv12_config(&[
            (0x20, 11, 4, 1),
            (0x20, 15, 4, 2),
            (0x28, 78, 14, 39),
            (0x28, 110, 14, 19),
        ]);
        let mut device = device_with_sources();
        let fast = render(&mut device, &config);
        assert_eq!(device.scratch.output.pixels(), []);
        force_rgba16_path(&mut config);
        assert!(fast == render(&mut device, &config));
        assert_ne!(device.scratch.output.pixels(), []);
    }

    #[test]
    fn oversized_block_heights_are_rejected() {
        assert_eq!(gob_blocks_in_y(1, 5), Some(32));
        assert_eq!(gob_blocks_in_y(1, 6), None);
        // Linear surfaces never use the field.
        assert_eq!(gob_blocks_in_y(0, 15), Some(1));

        // A bad source slot is skipped, leaving the background.
        let mem = FlatMemory::new(0x20000);
        mem.write(0x1000, &build_config(1, 15));
        mem.write(0x4000, &vec![0x40u8; pitch(64, 1) * 64]);
        let device = run(mem);
        let mut out = vec![0xffu8; 4];
        device.memory().read(0x10000, &mut out);
        assert_eq!(out, [0; 4]);

        // A bad output surface rejects the whole composite.
        let mut config = build_config(0, 0);
        set(&mut config, 0x20, 11, 1); // block_kind
        set(&mut config, 0x20, 15, 15); // block_height
        let mem = FlatMemory::new(0x20000);
        mem.write(0x1000, &config);
        mem.write(0x10000, &[0xAA; 16]);
        let mut device = VicDevice::new(mem);
        device.write(0x708, 0x10);
        device.write(0x400, 0x40);
        device.write(0x404, 0x80);
        device.write(0x720, 0x100);
        assert!(!device.write(VicRegisters::execute_offset(), 0));
        let mut out = vec![0u8; 16];
        device.memory().read(0x10000, &mut out);
        assert_eq!(out, [0xAA; 16], "the output must be left untouched");
    }
}
