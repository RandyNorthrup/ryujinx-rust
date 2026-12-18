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

use crate::blender::{apply_output_postprocess, blend_slot, fill_background};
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
use crate::writer::{write_a8b8g8r8, write_a8r8g8b8, write_nv12, write_nv21, write_yuv420_3plane};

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

/// The layout of a guest surface plane: dimensions, bytes-per-pixel, the GOB
/// blocks-in-Y, and whether it is linear (pitch) or block-linear.
struct PlaneLayout {
    width: usize,
    height: usize,
    bytes_per_pixel: usize,
    gob: usize,
    linear: bool,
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
#[derive(Default)]
struct VicScratch {
    block_in: Vec<u8>,
    linear_y: Vec<u8>,
    linear_uv: Vec<u8>,
    out_y: Vec<u8>,
    out_uv: Vec<u8>,
    block_out: Vec<u8>,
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

        if self.try_execute_nv12_passthrough(&config) {
            return true;
        }

        let out_width = usz(config.output_surface_config.surface_width) + 1;
        let out_height = usz(config.output_surface_config.surface_height) + 1;
        let mut output = Surface::new(out_width, out_height);
        fill_background(&mut output, &config.output_config);

        let rect = target_rect(&config.output_config, out_width, out_height);
        for (slot_index, slot) in config.slots.iter().enumerate() {
            if !slot.config.slot_enable {
                continue;
            }
            let Some(source) = self.read_source(slot, slot_index) else {
                continue;
            };
            blend_slot(
                &mut output,
                &source,
                &slot.config,
                &slot.color_matrix,
                &slot.blending,
                rect,
            );
        }

        let output =
            apply_output_postprocess(output, &config.output_config, &config.out_color_matrix);
        self.write_output(&output, &config.output_surface_config);
        true
    }

    /// Fast path for the overwhelmingly common progressive 1:1 NV12 -> NV12
    /// pass-through (single enabled slot, color matrix disabled, full output
    /// rect, clamp covers full 8-bit upsampled range `0..=1020`).
    ///
    /// Bit-for-bit identical to `read_nv12` -> `blend_one` -> `write_nv12`,
    /// without allocating/copying two 16+ MB RGBA16 intermediate surfaces.
    #[allow(clippy::too_many_lines)]
    fn try_execute_nv12_passthrough(&mut self, config: &ConfigStruct) -> bool {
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
        if slot.color_matrix.is_enabled()
            || config.out_color_matrix.is_enabled()
            || config.output_config.output_flip_x
            || config.output_config.output_flip_y
            || config.output_config.output_transpose
            || slot.config.soft_clamp_low != 0
            || slot.config.soft_clamp_high < 0x3fc
            || (slot.config.source_rect_right > slot.config.source_rect_left
                && slot.config.source_rect_bottom > slot.config.source_rect_top)
            || slot.config.dst_rect_right > 0
            || slot.config.dst_rect_bottom > 0
        {
            return false;
        }

        let out_width = usz(out_cfg.surface_width) + 1;
        let out_height = usz(out_cfg.surface_height) + 1;
        let rect = target_rect(&config.output_config, out_width, out_height);
        if rect.x != 0
            || rect.y != 0
            || rect.width != i32_of(out_width)
            || rect.height != i32_of(out_height)
        {
            return false;
        }

        let src_luma_w = usz(src_cfg.luma_width) + 1;
        let src_luma_h = usz(src_cfg.luma_height) + 1;
        let src_chroma_w = usz(src_cfg.chroma_width) + 1;
        let src_chroma_h = usz(src_cfg.chroma_height) + 1;
        if src_luma_w < out_width
            || src_luma_h < out_height
            || src_chroma_w < out_width.div_ceil(2)
            || src_chroma_h < out_height.div_ceil(2)
        {
            return false;
        }

        let src_gob = 1usize << src_cfg.block_height;
        let src_linear = src_cfg.block_kind == 0;
        let src_offs = self.registers.surface_offsets(slot_index, 0);

        let out_luma_w = usz(out_cfg.luma_width) + 1;
        let out_luma_h = usz(out_cfg.luma_height) + 1;
        let out_chroma_w = usz(out_cfg.chroma_width) + 1;
        let out_chroma_h = usz(out_cfg.chroma_height) + 1;
        let out_gob = 1usize << out_cfg.block_height;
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
            let src_row = &self.scratch.linear_y[y * src_y_stride..y * src_y_stride + copy_w];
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
            let src_row =
                &self.scratch.linear_uv[y * src_uv_stride..y * src_uv_stride + uv_copy_bytes];
            dst_row[..uv_copy_bytes].copy_from_slice(src_row);
            dst_row[uv_copy_bytes..].fill(0);
        }
        if uv_copy_h < out_chroma_h {
            self.scratch.out_uv[uv_copy_h * out_uv_stride..].fill(0);
        }

        // Write output planes (linear direct write or block-linear swizzle).
        if out_linear {
            self.memory.write(out_offs.luma, &self.scratch.out_y);
            self.memory.write(out_offs.chroma_u, &self.scratch.out_uv);
        } else {
            let bl_y = block_linear_size(out_luma_w, out_luma_h, 1, out_gob);
            self.scratch.block_out.resize(bl_y, 0);
            convert_linear_to_block_linear(
                &mut self.scratch.block_out,
                i32_of(out_luma_w),
                i32_of(out_luma_h),
                i32_of(out_y_stride),
                1,
                i32_of(out_gob),
                &self.scratch.out_y,
            );
            self.memory.write(out_offs.luma, &self.scratch.block_out);

            let bl_uv = block_linear_size(out_chroma_w, out_chroma_h, 2, out_gob);
            self.scratch.block_out.resize(bl_uv, 0);
            convert_linear_to_block_linear(
                &mut self.scratch.block_out,
                i32_of(out_chroma_w),
                i32_of(out_chroma_h),
                i32_of(out_uv_stride),
                2,
                i32_of(out_gob),
                &self.scratch.out_uv,
            );
            self.memory
                .write(out_offs.chroma_u, &self.scratch.block_out);
        }

        true
    }

    /// Reads a source surface for `slot` from guest memory (supports NV12,
    /// NV21, 3-plane I420, and RGBA/BGRA/RGBX/BGRX, with deinterlacing).
    fn read_source(&self, slot: &SlotInfo, slot_index: usize) -> Option<Surface> {
        let surface_config = &slot.surface_config;
        let Some(fmt) = PixelFormat::from_u32(surface_config.pixel_format) else {
            tracing::warn!(
                format = surface_config.pixel_format,
                "VIC: unsupported input format"
            );
            return None;
        };

        let gob = 1usize << surface_config.block_height;
        let linear = surface_config.block_kind == 0;
        let luma_width = usz(surface_config.luma_width) + 1;
        let luma_height = usz(surface_config.luma_height) + 1;
        let chroma_width = usz(surface_config.chroma_width) + 1;
        let chroma_height = usz(surface_config.chroma_height) + 1;

        let frame_format = FrameFormat::from_u32(slot.config.frame_format);
        let height_shift = usize::from(frame_format.is_field());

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
                let plane = self.read_slot_plane(&slot.config, slot_index, 0, &rgba_layout);
                let swap_rb = matches!(fmt, PixelFormat::A8R8G8B8 | PixelFormat::X8R8G8B8);
                let opaque = matches!(fmt, PixelFormat::X8B8G8R8 | PixelFormat::X8R8G8B8);
                Some(read_rgba(
                    &plane,
                    pitch(luma_width, 4),
                    luma_width,
                    luma_height << height_shift,
                    swap_rb,
                    opaque,
                ))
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
                let y_plane = self.read_slot_plane(&slot.config, slot_index, 0, &luma_layout);
                let uv_plane = self.read_slot_plane(&slot.config, slot_index, 1, &chroma_layout);
                if fmt == PixelFormat::Y8U8V8N420 {
                    Some(read_nv21(
                        &y_plane,
                        pitch(luma_width, 1),
                        &uv_plane,
                        pitch(chroma_width, 2),
                        luma_width,
                        luma_height << height_shift,
                    ))
                } else {
                    Some(read_nv12(
                        &y_plane,
                        pitch(luma_width, 1),
                        &uv_plane,
                        pitch(chroma_width, 2),
                        luma_width,
                        luma_height << height_shift,
                    ))
                }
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
                let y_plane = self.read_slot_plane(&slot.config, slot_index, 0, &luma_layout);
                let u_plane = self.read_slot_plane(&slot.config, slot_index, 1, &chroma_layout);
                let v_plane = self.read_slot_plane(&slot.config, slot_index, 2, &chroma_layout);
                Some(read_yuv420_3plane(
                    &y_plane,
                    pitch(luma_width, 1),
                    &u_plane,
                    pitch(chroma_width, 1),
                    &v_plane,
                    pitch(chroma_width, 1),
                    luma_width,
                    luma_height << height_shift,
                ))
            }
        }
    }

    /// Reads one plane (`plane_idx`: 0 = luma/RGBA, 1 = `chroma_u`/UV, 2 = `chroma_v`)
    /// for `slot_index`, applying strided field placement and deinterlacing.
    fn read_slot_plane(
        &self,
        config: &SlotConfig,
        slot_index: usize,
        plane_idx: u8,
        layout: &PlaneLayout,
    ) -> Vec<u8> {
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
        let stride = pitch(layout.width, layout.bytes_per_pixel);
        let plane_addr = |frame_idx: usize| {
            let offs = self.registers.surface_offsets(slot_index, frame_idx);
            match plane_idx {
                0 => offs.luma,
                1 => offs.chroma_u,
                _ => offs.chroma_v,
            }
        };

        let mut buffer = if is_field {
            let dst_start = if is_top_field { 0 } else { stride };
            self.read_plane_strided(plane_addr(0), layout, dst_start, stride * 2)
        } else {
            self.read_plane(plane_addr(0), layout)
        };

        if is_field || frame_format.is_interlaced() {
            let extract_comp_field = |full: Vec<u8>| -> Vec<u8> {
                if is_field {
                    return full;
                }
                // For full-frame interlaced inputs, extract the complementary half-height field.
                let start_row = usize::from(is_top_field);
                let mut half = Vec::with_capacity(full.len() / 2);
                let mut row = start_row;
                while (row + 1) * stride <= full.len() {
                    half.extend_from_slice(&full[row * stride..(row + 1) * stride]);
                    row += 2;
                }
                half
            };
            let prev = if config
                .field_flags
                .contains(SlotFieldFlags::PREV_FIELD_ENABLE)
            {
                extract_comp_field(self.read_plane(plane_addr(1), layout))
            } else {
                Vec::new()
            };
            let next = if config
                .field_flags
                .contains(SlotFieldFlags::NEXT_FIELD_ENABLE)
            {
                extract_comp_field(self.read_plane(plane_addr(2), layout))
            } else {
                Vec::new()
            };
            let row_bytes = layout.width * layout.bytes_per_pixel;
            match DeinterlaceMode::from_u32(config.deinterlace_mode) {
                Some(DeinterlaceMode::Weave) => {
                    deinterlace_weave(&mut buffer, &prev, row_bytes, stride, is_top_field);
                }
                Some(DeinterlaceMode::BobField | DeinterlaceMode::Bob) => {
                    deinterlace_bob(&mut buffer, row_bytes, stride, is_top_field);
                }
                Some(DeinterlaceMode::NewBob | DeinterlaceMode::Disi1) => {
                    deinterlace_motion_adaptive(
                        &mut buffer,
                        &prev,
                        &next,
                        row_bytes,
                        stride,
                        is_top_field,
                    );
                }
                Some(DeinterlaceMode::WeaveLumaBobFieldChroma) => {
                    if is_luma {
                        deinterlace_weave(&mut buffer, &prev, row_bytes, stride, is_top_field);
                    } else {
                        deinterlace_bob(&mut buffer, row_bytes, stride, is_top_field);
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
        buffer
    }

    /// Reads a plane into a buffer with custom `dst_start` and `dst_stride`
    /// (used for single-field inputs whose scanlines land on every other row).
    fn read_plane_strided(
        &self,
        address: u64,
        layout: &PlaneLayout,
        dst_start: usize,
        dst_stride: usize,
    ) -> Vec<u8> {
        let out_size = dst_stride * layout.height;
        let mut buffer = vec![0u8; out_size];
        if layout.linear {
            let src_stride = pitch(layout.width, layout.bytes_per_pixel);
            let mut src = vec![0u8; src_stride * layout.height];
            self.memory.read(address, &mut src);
            for y in 0..layout.height {
                buffer[dst_start + y * dst_stride..dst_start + y * dst_stride + src_stride]
                    .copy_from_slice(&src[y * src_stride..(y + 1) * src_stride]);
            }
        } else {
            let mut block_linear = vec![
                0u8;
                block_linear_size(
                    layout.width,
                    layout.height,
                    layout.bytes_per_pixel,
                    layout.gob
                )
            ];
            self.memory.read(address, &mut block_linear);
            convert_block_linear_to_linear(
                &mut buffer[dst_start..],
                i32_of(layout.width),
                i32_of(layout.height),
                i32_of(dst_stride),
                i32_of(layout.bytes_per_pixel),
                i32_of(layout.gob),
                &block_linear,
            );
        }
        buffer
    }

    /// Reads a plane from guest memory, de-swizzling block-linear input into a
    /// linear (256-pitch) buffer.
    fn read_plane(&self, address: u64, layout: &PlaneLayout) -> Vec<u8> {
        let stride = pitch(layout.width, layout.bytes_per_pixel);
        let linear_size = stride * layout.height;
        if layout.linear {
            let mut buffer = vec![0u8; linear_size];
            self.memory.read(address, &mut buffer);
            return buffer;
        }

        let mut block_linear = vec![
            0u8;
            block_linear_size(
                layout.width,
                layout.height,
                layout.bytes_per_pixel,
                layout.gob
            )
        ];
        self.memory.read(address, &mut block_linear);
        let mut buffer = vec![0u8; linear_size];
        convert_block_linear_to_linear(
            &mut buffer,
            i32_of(layout.width),
            i32_of(layout.height),
            i32_of(stride),
            i32_of(layout.bytes_per_pixel),
            i32_of(layout.gob),
            &block_linear,
        );
        buffer
    }

    /// Encodes the output surface to its format and writes it to guest memory.
    fn write_output(&self, output: &Surface, config: &OutputSurfaceConfig) {
        let offsets = self.registers.output_surface();
        let gob = 1usize << config.block_height;
        let linear = config.block_kind == 0;
        let (width, height) = (output.width(), output.height());
        let rgba = PlaneLayout {
            width,
            height,
            bytes_per_pixel: 4,
            gob,
            linear,
        };

        match PixelFormat::from_u32(config.pixel_format) {
            Some(PixelFormat::A8B8G8R8 | PixelFormat::X8B8G8R8) => {
                self.write_plane(offsets.luma, &write_a8b8g8r8(output), &rgba);
            }
            Some(PixelFormat::A8R8G8B8 | PixelFormat::X8R8G8B8) => {
                self.write_plane(offsets.luma, &write_a8r8g8b8(output), &rgba);
            }
            Some(PixelFormat::Y8V8U8N420 | PixelFormat::Y8U8V8N420) => {
                // C# `WriteNv12` sizes the luma/chroma planes from `OutLumaWidth+1`/
                // `OutChromaWidth+1` (word1), NOT the composited surface size.
                let luma_w = usz(config.luma_width) + 1;
                let luma_h = usz(config.luma_height) + 1;
                let chroma_w = usz(config.chroma_width) + 1;
                let chroma_h = usz(config.chroma_height) + 1;
                let (luma, chroma) = if PixelFormat::from_u32(config.pixel_format)
                    == Some(PixelFormat::Y8U8V8N420)
                {
                    write_nv21(output, luma_w, luma_h, chroma_w, chroma_h)
                } else {
                    write_nv12(output, luma_w, luma_h, chroma_w, chroma_h)
                };
                let luma_layout = PlaneLayout {
                    width: luma_w,
                    height: luma_h,
                    bytes_per_pixel: 1,
                    gob,
                    linear,
                };
                let chroma_layout = PlaneLayout {
                    width: chroma_w,
                    height: chroma_h,
                    bytes_per_pixel: 2,
                    gob,
                    linear,
                };
                self.write_plane(offsets.luma, &luma, &luma_layout);
                self.write_plane(offsets.chroma_u, &chroma, &chroma_layout);
            }
            Some(PixelFormat::Y8U8V8P420) => {
                let luma_w = usz(config.luma_width) + 1;
                let luma_h = usz(config.luma_height) + 1;
                let chroma_w = usz(config.chroma_width) + 1;
                let chroma_h = usz(config.chroma_height) + 1;
                let (luma, u_plane, v_plane) =
                    write_yuv420_3plane(output, luma_w, luma_h, chroma_w, chroma_h);
                let luma_layout = PlaneLayout {
                    width: luma_w,
                    height: luma_h,
                    bytes_per_pixel: 1,
                    gob,
                    linear,
                };
                let chroma_layout = PlaneLayout {
                    width: chroma_w,
                    height: chroma_h,
                    bytes_per_pixel: 1,
                    gob,
                    linear,
                };
                self.write_plane(offsets.luma, &luma, &luma_layout);
                self.write_plane(offsets.chroma_u, &u_plane, &chroma_layout);
                self.write_plane(offsets.chroma_v, &v_plane, &chroma_layout);
            }
            None => tracing::warn!(
                format = config.pixel_format,
                "VIC: unsupported output format"
            ),
        }
    }

    /// Writes a linear (256-pitch) plane to guest memory, re-swizzling to
    /// block-linear when the output is not linear.
    fn write_plane(&self, address: u64, data: &[u8], layout: &PlaneLayout) {
        if layout.linear {
            self.memory.write(address, data);
            return;
        }
        let mut block_linear = vec![
            0u8;
            block_linear_size(
                layout.width,
                layout.height,
                layout.bytes_per_pixel,
                layout.gob
            )
        ];
        convert_linear_to_block_linear(
            &mut block_linear,
            i32_of(layout.width),
            i32_of(layout.height),
            i32_of(pitch(layout.width, layout.bytes_per_pixel)),
            i32_of(layout.bytes_per_pixel),
            i32_of(layout.gob),
            data,
        );
        self.memory.write(address, &block_linear);
    }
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
    use super::{VicDevice, block_linear_size, i32_of};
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

    #[test]
    fn nv12_passthrough_matches_rgba16_pipeline_with_stride_padding() {
        // 64x64 block-linear NV12 input -> 64x64 surface with 128x64 linear NV12 output planes
        // (mirrors 1920x1088 surface written into 2048-stride linear output planes).
        let gob = 2usize; // block_height = 1
        let mut cfg = vec![0u8; CONFIG_STRUCT_SIZE];
        // OutputConfig target rect: [0..63] x [0..63] (word 4 at byte 0x20).
        let out_cfg = (63u64 << 16) | (63u64 << 48);
        cfg[0x20..0x28].copy_from_slice(&out_cfg.to_le_bytes());
        // OutputSurfaceConfig (0x28): pixel_format=68 (Y8V8U8N420), linear (block_kind=0),
        // surface=64x64, luma=128x64, chroma=64x32.
        let out_w0 = 0x44u64 | (63u64 << 32) | (63u64 << 46);
        let out_w1 = 127u64 | (63u64 << 14) | (63u64 << 28) | (31u64 << 42);
        cfg[0x28..0x30].copy_from_slice(&out_w0.to_le_bytes());
        cfg[0x30..0x38].copy_from_slice(&out_w1.to_le_bytes());
        // Slot 0 enabled, progressive, clamp [0, 1023], matrix disabled.
        let slot_w0 = 1u64 | (1023u64 << 42);
        cfg[0x40..0x48].copy_from_slice(&slot_w0.to_le_bytes());
        // Slot 0 surface: NV12 block-linear (block_kind=1, block_height=1 -> gob=2), 64x64.
        let src_w0 = 0x44u64 | (1u64 << 15) | (1u64 << 19) | (63u64 << 32) | (63u64 << 46);
        let src_w1 = 63u64 | (63u64 << 14) | (31u64 << 28) | (31u64 << 42);
        cfg[0x70..0x78].copy_from_slice(&src_w0.to_le_bytes());
        cfg[0x78..0x80].copy_from_slice(&src_w1.to_le_bytes());

        let y_stride = pitch(64, 1);
        let mut y_linear = vec![0u8; y_stride * 64];
        for row in 0..64 {
            for col in 0..64 {
                y_linear[row * y_stride + col] = u8::try_from((row * 3 + col * 5) & 0xff).unwrap();
            }
        }
        let mut y_bl = vec![0u8; block_linear_size(64, 64, 1, gob)];
        convert_linear_to_block_linear(
            &mut y_bl,
            64,
            64,
            i32_of(y_stride),
            1,
            i32_of(gob),
            &y_linear,
        );

        let uv_stride = pitch(32, 2);
        let mut uv_linear = vec![0u8; uv_stride * 32];
        for row in 0..32 {
            for col in 0..32 {
                uv_linear[row * uv_stride + col * 2] =
                    u8::try_from((row + col * 7) & 0xff).unwrap();
                uv_linear[row * uv_stride + col * 2 + 1] =
                    u8::try_from((row * 11 + col) & 0xff).unwrap();
            }
        }
        let mut uv_bl = vec![0u8; block_linear_size(32, 32, 2, gob)];
        convert_linear_to_block_linear(
            &mut uv_bl,
            32,
            32,
            i32_of(uv_stride),
            2,
            i32_of(gob),
            &uv_linear,
        );

        let setup_mem = |config_bytes: &[u8]| {
            let mem = FlatMemory::new(0x40000);
            mem.write(0x1000, config_bytes);
            mem.write(0x4000, &y_bl);
            mem.write(0x10000, &uv_bl);
            mem
        };

        // Fast path: clamp_high = 1023.
        let mut dev_fast = VicDevice::new(setup_mem(&cfg));
        dev_fast.write(0x708, 0x10);
        dev_fast.write(0x400, 0x40);
        dev_fast.write(0x404, 0x100);
        dev_fast.write(0x720, 0x200);
        dev_fast.write(0x724, 0x280);
        assert!(dev_fast.write(VicRegisters::execute_offset(), 0));

        // Reference slow path: force fallback via clamp_high = 1020? No, enable identity matrix.
        let mut cfg_slow = cfg.clone();
        // ColorMatrix at slot0 + 0x50 = 0x90: identity (diag 256) with enable bit (word1 bit 63).
        let mut mwords = [0u64; 4];
        mwords[0] |= 256u64; // row0 col0
        mwords[1] |= (256u64 << 20) | (1u64 << 63); // row1 col1 + enable
        mwords[2] |= 256u64 << 40; // row2 col2
        for (i, w) in mwords.iter().enumerate() {
            cfg_slow[0x90 + i * 8..0x98 + i * 8].copy_from_slice(&w.to_le_bytes());
        }
        let mut dev_slow = VicDevice::new(setup_mem(&cfg_slow));
        dev_slow.write(0x708, 0x10);
        dev_slow.write(0x400, 0x40);
        dev_slow.write(0x404, 0x100);
        dev_slow.write(0x720, 0x200);
        dev_slow.write(0x724, 0x280);
        assert!(dev_slow.write(VicRegisters::execute_offset(), 0));

        let out_y_len = pitch(128, 1) * 64;
        let out_uv_len = pitch(64, 2) * 32;
        let (mut fast_y, mut slow_y) = (vec![0u8; out_y_len], vec![0u8; out_y_len]);
        let (mut fast_uv, mut slow_uv) = (vec![0u8; out_uv_len], vec![0u8; out_uv_len]);
        dev_fast.memory().read(0x20000, &mut fast_y);
        dev_slow.memory().read(0x20000, &mut slow_y);
        dev_fast.memory().read(0x28000, &mut fast_uv);
        dev_slow.memory().read(0x28000, &mut slow_uv);
        assert_eq!(
            fast_y, slow_y,
            "NV12 passthrough luma must match RGBA16 path bit-for-bit"
        );
        assert_eq!(
            fast_uv, slow_uv,
            "NV12 passthrough chroma must match RGBA16 path bit-for-bit"
        );
        // Verify padded columns beyond surface width (64..128) are zeroed.
        assert!(fast_y[64..128].iter().all(|&b| b == 0));
    }
}
