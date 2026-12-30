// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The 2D-engine class (`TwodClass`).
//!
//! Performs texture-to-texture blits (with optional resizing/filtering),
//! triggered by the guest writing the `PixelsFromMemorySrcY0Int` register. The
//! blit resolves the source/destination [`TwodTexture`] copy descriptors from
//! the register file, finds-or-creates the host textures through the
//! [`TextureCache`], and issues the host region copy; when the copy is a
//! data-compatible full-texture copy and the source texture is not cached, it
//! falls back to a direct guest-memory copy (`TwodClass::unscaled_full_copy`).
//!
//! Following the engine-host design used elsewhere in this port, the managers
//! the blit needs (`MemoryManager`, `TextureCache`) are passed as method
//! parameters rather than stored, so the host owns them.
//!
//! Ported from `Ryujinx.Graphics.Gpu/Engine/Twod/TwodClass.cs`.

use std::sync::Arc;

use ryujinx_common::utilities::bit_utils::{align_down_i32, align_up_i32};
use ryujinx_graphics_device::DeviceState;
use ryujinx_graphics_gal::{Extents2D, Renderer, Texture as _};
use ryujinx_graphics_texture::offset_calculator::OffsetCalculator;

use super::TwodTexture;
use super::twod_class_state::TwodClassState;
use super::twod_class_state_enums::{
    SetPixelsFromMemorySampleModeFilter, SetPixelsFromMemorySampleModeOrigin,
};
use crate::constants::GOB_ALIGNMENT;
use crate::gpu_context::GpuContext;
use crate::image::FormatInfo;
use crate::image::texture_cache::{CopyTextureParams, TextureCache};
use crate::memory::{MemoryManager, PTE_UNMAPPED};
use ryujinx_memory::range::AddressRange as _;

/// The 2D engine, performing texture blits driven by register writes.
pub struct TwodClass<R: Renderer + 'static> {
    /// Shared GPU context (provides the graphics configuration).
    context: Arc<GpuContext<R>>,
    /// The 2D engine register file as the guest writes it.
    state: DeviceState<TwodClassState>,
}

impl<R: Renderer + 'static> TwodClass<R> {
    /// Create a 2D engine bound to `context`.
    #[must_use]
    pub fn new(context: Arc<GpuContext<R>>) -> Self {
        Self {
            context,
            state: DeviceState::new(),
        }
    }

    /// Reads a 2D-class register at byte `offset`.
    #[must_use]
    pub fn read(&self, offset: i32) -> i32 {
        self.state.read(offset)
    }

    /// Writes a non-triggering channel-initialization register directly into
    /// the 2D state block (used by
    /// [`crate::engine::channel_initialization::initialize_state`]).
    pub fn write_initial_register(&mut self, offset: i32, data: i32) {
        self.state.write(offset, data);
    }

    /// Writes a 2D-class register and runs its side effect.
    ///
    /// Mirrors C# `TwodClass.Write`: the value is stored, then the
    /// `PixelsFromMemorySrcY0Int` register triggers the blit
    /// (`pixels_from_memory`). Every other register
    /// is a pure store. The host passes the managers the blit needs.
    pub fn write(
        &mut self,
        offset: i32,
        data: i32,
        memory: &MemoryManager,
        texture_cache: &mut TextureCache<R>,
    ) {
        self.state.write(offset, data);

        if usize::try_from(offset)
            == Ok(core::mem::offset_of!(
                TwodClassState,
                pixels_from_memory_src_y0_int
            ))
        {
            self.pixels_from_memory(memory, texture_cache);
        }
    }

    /// Performs the blit, the side effect of a `PixelsFromMemorySrcY0Int` write
    /// (mirrors C# `TwodClass.PixelsFromMemorySrcY0Int`).
    fn pixels_from_memory(&self, memory: &MemoryManager, texture_cache: &mut TextureCache<R>) {
        let state = self.state.state();

        let Some(dst_copy_texture) = state.dst_texture() else {
            if crate::engine::vdec_trace_enabled() {
                eprintln!(
                    "[gsv-twod-skip] dst_texture=None dst_fmt={:#x} src_fmt={:#x} src_va={:#x} dst_va={:#x}",
                    state.set_dst_format,
                    state.set_src_format,
                    ((u64::from(state.set_src_offset_upper) & 0xff) << 32)
                        | u64::from(state.set_src_offset_lower),
                    ((u64::from(state.set_dst_offset_upper) & 0xff) << 32)
                        | u64::from(state.set_dst_offset_lower),
                );
            }
            return;
        };
        static SPARSE_2D_DIAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static SPARSE_2D_CNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if *SPARSE_2D_DIAG.get_or_init(|| std::env::var_os("RYUJINX_SPARSE_DIAG").is_some()) {
            let dva = dst_copy_texture.address.pack();
            if (0x81_b4c3_0000..0x86_b000_0000).contains(&dva) {
                let n = SPARSE_2D_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < 30 {
                    eprintln!(
                        "[sparse-2d] #{n} dst={dva:#x} {}x{} fmt={:?}",
                        dst_copy_texture.width, dst_copy_texture.height, dst_copy_texture.format
                    );
                }
            }
        }
        let Some(mut src_copy_texture) = state.src_texture() else {
            if crate::engine::vdec_trace_enabled() {
                eprintln!(
                    "[gsv-twod-skip] src_texture=None dst_fmt={:#x} src_fmt={:#x} src_va={:#x} dst_va={:#x}",
                    state.set_dst_format,
                    state.set_src_format,
                    ((u64::from(state.set_src_offset_upper) & 0xff) << 32)
                        | u64::from(state.set_src_offset_lower),
                    ((u64::from(state.set_dst_offset_upper) & 0xff) << 32)
                        | u64::from(state.set_dst_offset_lower),
                );
            }
            return;
        };
        if crate::engine::vdec_trace_enabled()
            && (src_copy_texture.address.pack() >= 0xc0_0000_0000
                || dst_copy_texture.address.pack() >= 0xc0_0000_0000)
        {
            static GSV_2D_CNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let n = GSV_2D_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n < 24 || n % 60 == 0 {
                let sva = src_copy_texture.address.pack();
                let dva = dst_copy_texture.address.pack();
                eprintln!(
                    "[gsv-twod] #{n} src={sva:#x}(cpu={:#x},{}x{},lin={:?},gob_y={},fmt={:?}) dst={dva:#x}(cpu={:#x},{}x{},lin={:?},gob_y={},fmt={:?})",
                    memory.translate(sva),
                    src_copy_texture.width,
                    src_copy_texture.height,
                    src_copy_texture.linear_layout,
                    src_copy_texture.memory_layout.unpack_gob_blocks_in_y(),
                    src_copy_texture.format,
                    memory.translate(dva),
                    dst_copy_texture.width,
                    dst_copy_texture.height,
                    dst_copy_texture.linear_layout,
                    dst_copy_texture.memory_layout.unpack_gob_blocks_in_y(),
                    dst_copy_texture.format,
                );
            }
        }

        // Fixed-point source origin and per-pixel steps (16.16 split across two
        // registers each: an `int` high word, an unsigned `frac` low word).
        let mut src_x = (i64::from(state.set_pixels_from_memory_src_x0_int as i32) << 32)
            | i64::from(state.set_pixels_from_memory_src_x0_frac);
        let mut src_y = (i64::from(state.pixels_from_memory_src_y0_int as i32) << 32)
            | i64::from(state.set_pixels_from_memory_src_y0_frac);
        let du_dx = (i64::from(state.set_pixels_from_memory_du_dx_int as i32) << 32)
            | i64::from(state.set_pixels_from_memory_du_dx_frac);
        let dv_dy = (i64::from(state.set_pixels_from_memory_dv_dy_int as i32) << 32)
            | i64::from(state.set_pixels_from_memory_dv_dy_frac);

        if state.set_pixels_from_memory_sample_mode_origin()
            == SetPixelsFromMemorySampleModeOrigin::Corner
        {
            // The guest centred the origin by adding Factor/2; remove it (divide
            // the fixed-point step by 2, dropping the fractional part).
            src_x -= (du_dx >> 33) << 32;
            src_y -= (dv_dy >> 33) << 32;
        }

        let mut src_x1 = (src_x >> 32) as i32;
        let src_y1 = (src_y >> 32) as i32;

        let dst_width = i64::from(state.set_pixels_from_memory_dst_width);
        let dst_height = i64::from(state.set_pixels_from_memory_dst_height);
        let mut src_x2 = src_x1 + ((du_dx * dst_width + i64::from(u32::MAX)) >> 32) as i32;
        let src_y2 = src_y1 + ((dv_dy * dst_height + i64::from(u32::MAX)) >> 32) as i32;

        let dst_x1 = state.set_pixels_from_memory_dst_x0 as i32;
        let dst_y1 = state.set_pixels_from_memory_dst_y0 as i32;
        let dst_x2 = dst_x1 + state.set_pixels_from_memory_dst_width as i32;
        let dst_y2 = dst_y1 + state.set_pixels_from_memory_dst_height as i32;

        let src_format = src_copy_texture.format.convert();
        let src_bpp = i32::from(src_format.bytes_per_pixel);
        let src_width_aligned = src_copy_texture.stride / src_bpp;

        // For an out-of-bounds linear copy, wrap to the next line by skipping the
        // initial gap with a texture-address offset (matches the proprietary
        // guest OpenGL driver's behaviour).
        let mut offset = 0u64;
        if bool::from(src_copy_texture.linear_layout)
            && src_copy_texture.width == src_x2
            && src_x2 > src_width_aligned
            && src_x1 > 0
        {
            offset = (src_x1 * src_bpp) as u64;
            src_copy_texture.width -= src_x1;
            src_x2 -= src_x1;
            src_x1 = 0;
        }

        let dst_format = dst_copy_texture.format.convert();

        let can_direct_copy = self.context.config().fast_2d_copy
            && src_x2 == dst_x2
            && src_y2 == dst_y2
            && is_data_compatible(&src_copy_texture, &dst_copy_texture, src_format, dst_format)
            && is_copy_region_complete(
                &src_copy_texture,
                src_format,
                src_x1,
                src_y1,
                src_x2,
                src_y2,
            )
            && is_copy_region_complete(
                &dst_copy_texture,
                dst_format,
                dst_x1,
                dst_y1,
                dst_x2,
                dst_y2,
            );

        // Colour-as-depth aliasing is only allowed when the formats are identical
        // (depth formats cannot be blit between).
        let src_depth_alias = src_copy_texture.format == dst_copy_texture.format;

        let diag_twod_t0 = {
            static TWOD_DIAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            (*TWOD_DIAG.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some()))
                .then(std::time::Instant::now)
        };
        let mut bitwise_same_bpp = false;
        let src_texture = texture_cache
            .find_or_create_texture_for_copy(
                memory,
                &src_copy_texture,
                CopyTextureParams {
                    offset,
                    format_info: src_format,
                    depth_alias: src_depth_alias,
                    should_create: !can_direct_copy,
                    prefer_scaling: false,
                    size_hint_width: src_x2,
                    skip_sync: false,
                    discard_data: false,
                },
            )
            .or_else(|| {
                if can_direct_copy && src_copy_texture.format == dst_copy_texture.format {
                    let found = texture_cache.find_same_bpp_texture_for_copy(
                        memory,
                        &src_copy_texture,
                        offset,
                        src_format,
                        src_x2,
                        false,
                    );
                    if found.is_some() {
                        bitwise_same_bpp = true;
                    }
                    found
                } else {
                    None
                }
            });

        let src_ms = diag_twod_t0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
        let Some(src_texture) = src_texture else {
            if can_direct_copy {
                self.unscaled_full_copy(
                    memory,
                    texture_cache,
                    &src_copy_texture,
                    &dst_copy_texture,
                    src_x2,
                    src_y2,
                    src_bpp,
                );
                if let Some(t0) = diag_twod_t0 {
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    if ms >= 0.5 {
                        static TWOD_CPU_LOG: std::sync::atomic::AtomicU32 =
                            std::sync::atomic::AtomicU32::new(0);
                        let n = TWOD_CPU_LOG.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if n < 12 {
                            eprintln!(
                                "[diag-twod] cpu_full #{n} {ms:.2}ms src={:#x}({}x{} lin={} gy={} {:?}) -> dst={:#x}({}x{} lin={} gy={} {:?}) rect=({src_x1},{src_y1})->({src_x2},{src_y2})",
                                src_copy_texture.address.pack(),
                                src_copy_texture.width,
                                src_copy_texture.height,
                                bool::from(src_copy_texture.linear_layout),
                                src_copy_texture.memory_layout.unpack_gob_blocks_in_y(),
                                src_copy_texture.format,
                                dst_copy_texture.address.pack(),
                                dst_copy_texture.width,
                                dst_copy_texture.height,
                                bool::from(dst_copy_texture.linear_layout),
                                dst_copy_texture.memory_layout.unpack_gob_blocks_in_y(),
                                dst_copy_texture.format,
                            );
                        }
                    }
                }
            }
            return;
        };

        texture_cache.lift(&src_texture);

        // A depth/stencil source forces the destination to the exact same format
        // (depth<->colour copies are not allowed). For a bitwise same-bpp copy
        // across color formats (e.g. R8G8B8A8Srgb or R11G11B10Float copied as raw
        // R8G8B8A8Unorm), first reuse any already-cached same-bpp destination
        // texture, or create it with `src_texture`'s format so the entire copy
        // executes on the GPU via `vkCmdCopyImage`.
        let dst_format = if src_texture.format().is_depth_or_stencil() || bitwise_same_bpp {
            src_texture.info().format_info
        } else {
            dst_copy_texture.format.convert()
        };

        let prefer_scaling = src_texture.scale_mode() == crate::image::TextureScaleMode::Scaled;
        let dst_bpp = i32::from(dst_format.bytes_per_pixel).max(1);
        let dst_is_linear = bool::from(dst_copy_texture.linear_layout);
        let dst_raw_w = if dst_is_linear {
            dst_copy_texture.stride / dst_bpp
        } else {
            dst_copy_texture.width
        };
        let dst_resolved_w = crate::image::texture_cache::get_minimum_width_in_gob(
            dst_raw_w,
            dst_x2,
            dst_bpp,
            dst_is_linear,
        );
        let dst_discard = !dst_format.format.is_depth_or_stencil()
            && dst_copy_texture.depth <= 1
            && dst_x1 == 0
            && dst_y1 == 0
            && dst_x2 == dst_resolved_w
            && dst_y2 == dst_copy_texture.height;
        let dst_texture = if bitwise_same_bpp {
            texture_cache
                .find_same_bpp_texture_for_copy(
                    memory,
                    &dst_copy_texture,
                    0,
                    dst_format,
                    dst_x2,
                    true,
                )
                .or_else(|| {
                    texture_cache.find_or_create_texture_for_copy(
                        memory,
                        &dst_copy_texture,
                        CopyTextureParams {
                            offset: 0,
                            format_info: dst_format,
                            depth_alias: false,
                            should_create: true,
                            prefer_scaling,
                            size_hint_width: dst_x2,
                            skip_sync: true,
                            discard_data: dst_discard,
                        },
                    )
                })
        } else {
            texture_cache.find_or_create_texture_for_copy(
                memory,
                &dst_copy_texture,
                CopyTextureParams {
                    offset: 0,
                    format_info: dst_format,
                    depth_alias: false,
                    should_create: true,
                    prefer_scaling,
                    size_hint_width: dst_x2,
                    skip_sync: true,
                    discard_data: dst_discard,
                },
            )
        };
        let Some(dst_texture) = dst_texture else {
            return;
        };

        // Only synchronize `dst_texture` from guest RAM when the 2D blit does NOT
        // overwrite 100% of its pixels; full-surface overwrites of a single-mip,
        // single-layer, non-sparse color texture simply reprotect without uploading
        // stale CPU pixels that `copy_to_layer` / `copy_to_region` immediately clobber.
        {
            let di = dst_texture.info();
            let dst_full_overwrite = !dst_texture.is_sparse_virtual()
                && !di.format_info.format.is_depth_or_stencil()
                && di.levels == 1
                && di.get_slices() == 1
                && dst_x1 == 0
                && dst_y1 == 0
                && dst_x2 == di.width
                && dst_y2 == di.height;
            if dst_full_overwrite {
                dst_texture.reprotect_without_upload();
            } else {
                dst_texture.synchronize_memory();
            }
        }

        if src_texture.info().samples() > 1 || dst_texture.info().samples() > 1 {
            src_texture.propagate_scale(&dst_texture);
        } else if src_texture.scale_mode() == crate::image::TextureScaleMode::Scaled
            && matches!(
                dst_texture.scale_mode(),
                crate::image::TextureScaleMode::Eligible | crate::image::TextureScaleMode::Scaled
            )
            && (dst_texture.scale_factor() - src_texture.scale_factor()).abs() > f32::EPSILON
        {
            dst_texture.set_scale(src_texture.scale_factor());
        }
        let scale = src_texture.scale_factor();
        let dst_scale = dst_texture.scale_factor();

        let src_info = src_texture.info();
        let dst_info = dst_texture.info();

        let src_region = Extents2D::new(
            scaled(scale, src_x1, src_info.samples_in_x),
            scaled(scale, src_y1, src_info.samples_in_y),
            scaled(scale, src_x2, src_info.samples_in_x),
            scaled(scale, src_y2, src_info.samples_in_y),
        );
        let dst_region = Extents2D::new(
            scaled(dst_scale, dst_x1, dst_info.samples_in_x),
            scaled(dst_scale, dst_y1, dst_info.samples_in_y),
            scaled(dst_scale, dst_x2, dst_info.samples_in_x),
            scaled(dst_scale, dst_y2, dst_info.samples_in_y),
        );

        let linear_filter = state.set_pixels_from_memory_sample_mode_filter()
            == SetPixelsFromMemorySampleModeFilter::Bilinear;

        if crate::frame_dump::is_active() {
            let pid = crate::frame_dump::next_pass_id();
            eprintln!(
                "[frame-dump] PASS #{pid} TWOD src={:#x}({}x{} {:?}) ({src_x1},{src_y1})->({src_x2},{src_y2}) => dst={:#x}({}x{} {:?}) ({dst_x1},{dst_y1})->({dst_x2},{dst_y2}) filter={linear_filter} bitwise={bitwise_same_bpp}",
                src_info.gpu_address,
                src_info.width,
                src_info.height,
                src_info.format_info.format,
                dst_info.gpu_address,
                dst_info.width,
                dst_info.height,
                dst_info.format_info.format,
            );
        }

        // Issue the host region copy, passing both host textures by reference
        // (avoids requiring `R::Texture: Clone`). When performing a full-surface
        // 1:1 bitwise same-bpp copy across distinct uncompressed color formats,
        // use `copy_to` (`vkCmdCopyImage`) so Vulkan performs a raw bit copy
        // without sRGB/float conversion.
        let use_bitwise_copy_to = bitwise_same_bpp
            && src_x1 == 0
            && src_y1 == 0
            && dst_x1 == 0
            && dst_y1 == 0
            && src_x2 == src_info.width
            && src_y2 == src_info.height
            && dst_x2 == dst_info.width
            && dst_y2 == dst_info.height
            && (scale - dst_scale).abs() <= f32::EPSILON;
        // When a bitwise same-bpp copy falls back to `copy_to_region` (e.g.
        // mixed-scale `SRGB` vs `UNORM` cached textures at `res_scale != 1.0`
        // or partial sub-rect), reinterpret `src` as `dst`'s host format via a
        // transient view so `vkCmdBlitImage` never accidentally linearizes sRGB
        // or converts unrelated same-bpp bits.
        let src_view_ci = if bitwise_same_bpp
            && !use_bitwise_copy_to
            && src_info.format_info.format != dst_info.format_info.format
            && src_info.format_info.block_width == 1
            && src_info.format_info.block_height == 1
            && dst_info.format_info.block_width == 1
            && dst_info.format_info.block_height == 1
            && src_info.format_info.bytes_per_pixel == dst_info.format_info.bytes_per_pixel
            && !src_info.format_info.format.is_depth_or_stencil()
            && !dst_info.format_info.format.is_depth_or_stencil()
        {
            let mut src_ci = src_texture.make_create_info();
            let dst_ci = dst_texture.make_create_info();
            let valid_target = matches!(
                src_ci.target,
                ryujinx_graphics_gal::Target::Texture2D
                    | ryujinx_graphics_gal::Target::Texture2DArray
                    | ryujinx_graphics_gal::Target::Cubemap
                    | ryujinx_graphics_gal::Target::CubemapArray
            );
            if valid_target && src_ci.samples <= 1 && src_ci.format != dst_ci.format {
                src_ci.target = ryujinx_graphics_gal::Target::Texture2D;
                src_ci.depth = 1;
                src_ci.levels = 1;
                src_ci.format = dst_ci.format;
                Some(src_ci)
            } else {
                None
            }
        } else {
            None
        };
        if use_bitwise_copy_to {
            src_texture.prepare_host_copy_to(&dst_texture);
        }
        src_texture.with_host_texture(|src_host| {
            if let Some(src_host) = src_host {
                dst_texture.with_host_texture(|dst_host| {
                    if let Some(dst_host) = dst_host {
                        if use_bitwise_copy_to {
                            src_host.copy_to_layer(dst_host, 0, 0, 0, 0);
                        } else if let Some(view_ci) = src_view_ci {
                            let eff_filter = linear_filter && !view_ci.format.is_int();
                            let src_view = src_host.create_view(view_ci, 0, 0);
                            src_view.copy_to_region(dst_host, src_region, dst_region, eff_filter);
                            src_view.release();
                        } else {
                            src_host.copy_to_region(
                                dst_host,
                                src_region,
                                dst_region,
                                linear_filter,
                            );
                        }
                    }
                });
            }
        });

        let dst_ms = diag_twod_t0.map_or(0.0, |t| t.elapsed().as_secs_f64().mul_add(1e3, -src_ms));
        dst_texture.signal_modified();
        if let Some(t0) = diag_twod_t0 {
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if ms >= 1.0 {
                static TWOD_GPU_LOG: std::sync::atomic::AtomicU32 =
                    std::sync::atomic::AtomicU32::new(0);
                let n = TWOD_GPU_LOG.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < 16 {
                    eprintln!(
                        "[diag-twod] gpu #{n} {ms:.2}ms(src={src_ms:.2},dst+cp={dst_ms:.2}) bitwise={bitwise_same_bpp} src={:#x}({}x{} {:?})({src_x1},{src_y1})->({src_x2},{src_y2}) -> dst={:#x}({}x{} {:?})({dst_x1},{dst_y1})->({dst_x2},{dst_y2})",
                        src_info.gpu_address,
                        src_info.width,
                        src_info.height,
                        src_info.format_info.format,
                        dst_info.gpu_address,
                        dst_info.width,
                        dst_info.height,
                        dst_info.format_info.format,
                    );
                }
            }
        }
        if crate::frame_dump::is_active() {
            crate::frame_dump::dump_texture(
                crate::frame_dump::current_pass().saturating_sub(1),
                "twod_dst",
                &dst_texture,
                true,
            );
        }
    }

    /// Performs a full data copy between two textures by reading and writing
    /// guest memory directly (mirrors C# `TwodClass.UnscaledFullCopy`). The
    /// textures must have a matching layout, size and bytes-per-pixel.
    #[allow(clippy::too_many_arguments)]
    fn unscaled_full_copy(
        &self,
        memory: &MemoryManager,
        texture_cache: &TextureCache<R>,
        src: &TwodTexture,
        dst: &TwodTexture,
        w: i32,
        h: i32,
        bpp: i32,
    ) {
        let src_linear = bool::from(src.linear_layout);
        let gob_y = src.memory_layout.unpack_gob_blocks_in_y() as i32;
        let gob_z = src.memory_layout.unpack_gob_blocks_in_z() as i32;

        let ampere_gob = self.context.is_ampere();
        let src_calculator = OffsetCalculator::new_with_order(
            w, h, src.stride, src_linear, gob_y, gob_z, bpp, ampere_gob,
        );
        let (_, src_size) = src_calculator.get_rectangle_range(0, 0, w, h);
        let src_size = src_size as usize;

        let src_gpu_va = src.address.pack();
        let dst_gpu_va = dst.address.pack();

        let height = src.height;
        let width = if src_linear {
            src.stride / bpp
        } else {
            src.width
        };

        // Flush any overlapping GPU-modified textures on source before CPU read.
        // For full-surface overwrites (`w == width && h == height`), skip
        // flushing destination textures completely enclosed within `[dst, dst+src_size)`
        // since all their bytes are overwritten immediately below.
        flush_texture_range_gpu_va(memory, src_gpu_va, src_size as u64, texture_cache);
        if w == width && h == height {
            flush_partially_overlapping_texture_range_gpu_va(
                memory,
                dst_gpu_va,
                src_size as u64,
                texture_cache,
            );
        } else {
            flush_texture_range_gpu_va(memory, dst_gpu_va, src_size as u64, texture_cache);
        }

        let src_span = memory.get_span(src_gpu_va, src_size, true);

        if w == width && h == height {
            // Full copy: write the source span straight to the destination.
            memory.write_tracked_resource(dst_gpu_va, &src_span);
        } else {
            // Partial copy: read-modify-write the destination region (the C#
            // `GetWritableRegion`), copying only the covered bytes.
            let mut dst_buf = memory.get_span(dst_gpu_va, src_size, true);

            if src_linear {
                let stride = src.stride as usize;
                let line_size = (width * bpp) as usize;
                let mut offset = 0usize;
                for _ in 0..height {
                    let end = offset + line_size;
                    if end <= src_span.len() && end <= dst_buf.len() {
                        dst_buf[offset..end].copy_from_slice(&src_span[offset..end]);
                    }
                    offset += stride;
                }
            } else {
                // Block-linear: recreate the calculator with bpp 1 (byte addressing).
                let stride = w * bpp;
                let mut calc = OffsetCalculator::new_with_order(
                    stride, h, 0, false, gob_y, gob_z, 1, ampere_gob,
                );
                let stride_trunc = align_down_i32(stride, 16);

                for y in 0..h {
                    calc.set_y(y);
                    let mut x = 0;
                    while x < stride_trunc {
                        let byte_off = ((calc.get_offset(x) >> 4) * 16) as usize;
                        if byte_off + 16 <= src_span.len() && byte_off + 16 <= dst_buf.len() {
                            dst_buf[byte_off..byte_off + 16]
                                .copy_from_slice(&src_span[byte_off..byte_off + 16]);
                        }
                        x += 16;
                    }
                    while x < stride {
                        let byte_off = calc.get_offset(x) as usize;
                        if byte_off < src_span.len() && byte_off < dst_buf.len() {
                            dst_buf[byte_off] = src_span[byte_off];
                        }
                        x += 1;
                    }
                }
            }

            memory.write_tracked_resource(dst_gpu_va, &dst_buf);
        }

        // Invalidate cached textures overlapping the written destination so
        // stale GPU-modified flags are cleared (preventing a subsequent
        // overlapping DMA flush from clobbering these bytes) and live textures
        // re-upload on next use.
        invalidate_texture_range_gpu_va(memory, dst_gpu_va, src_size as u64, texture_cache);
    }
}

/// Flush GPU-modified cached textures overlapping a GPU VA range back to guest
/// memory before a CPU-side 2D copy reads or partially patches the range.
fn flush_texture_range_gpu_va<R: Renderer>(
    memory: &MemoryManager,
    gpu_va: u64,
    size: u64,
    texture_cache: &TextureCache<R>,
) {
    if size == 0 {
        return;
    }
    let range = memory.get_physical_regions(gpu_va, size);
    for i in 0..range.count() {
        let sub = range.get_sub_range(i);
        if sub.address() != PTE_UNMAPPED {
            texture_cache.flush_overlapping_range(sub.address(), sub.size());
        }
    }
}

/// Flush ONLY GPU-modified cached textures that *partially* overlap a fully
/// overwritten destination GPU VA range, skipping textures completely enclosed
/// inside the overwritten region.
fn flush_partially_overlapping_texture_range_gpu_va<R: Renderer>(
    memory: &MemoryManager,
    gpu_va: u64,
    size: u64,
    texture_cache: &TextureCache<R>,
) {
    if size == 0 {
        return;
    }
    let range = memory.get_physical_regions(gpu_va, size);
    for i in 0..range.count() {
        let sub = range.get_sub_range(i);
        if sub.address() != PTE_UNMAPPED {
            texture_cache.flush_partially_overlapping_range(sub.address(), sub.size());
        }
    }
}

/// Invalidate cached textures overlapping a GPU VA range after a CPU-side 2D
/// copy writes fresh data into guest memory.
fn invalidate_texture_range_gpu_va<R: Renderer>(
    memory: &MemoryManager,
    gpu_va: u64,
    size: u64,
    texture_cache: &TextureCache<R>,
) {
    if size == 0 {
        return;
    }
    let range = memory.get_physical_regions(gpu_va, size);
    for i in 0..range.count() {
        let sub = range.get_sub_range(i);
        if sub.address() != PTE_UNMAPPED {
            texture_cache.invalidate_overlapping_range(sub.address(), sub.size());
        }
    }
}

/// Applies the host resolution scale to a region coordinate, dividing out the
/// texture's per-axis multisample count first (mirrors the C# region math:
/// `ceil(scale * (coord / samples))`).
fn scaled(scale: f32, coord: i32, samples: i32) -> i32 {
    let samples = samples.max(1);
    (scale * (coord / samples) as f32).ceil() as i32
}

/// Determines if data is bit-compatible between the two copy textures: same
/// bytes-per-pixel, height, depth, layout, and (per layout) stride or width.
/// Mirrors C# `TwodClass.IsDataCompatible`.
fn is_data_compatible(
    lhs: &TwodTexture,
    rhs: &TwodTexture,
    lhs_format: FormatInfo,
    rhs_format: FormatInfo,
) -> bool {
    if lhs_format.format != rhs_format.format
        || lhs_format.bytes_per_pixel != rhs_format.bytes_per_pixel
        || lhs.height != rhs.height
        || lhs.depth != rhs.depth
        || bool::from(lhs.linear_layout) != bool::from(rhs.linear_layout)
        || lhs.memory_layout.packed != rhs.memory_layout.packed
    {
        return false;
    }

    if bool::from(lhs.linear_layout) {
        lhs.stride == rhs.stride
    } else {
        lhs.width == rhs.width
    }
}

/// Determines if the region `[x1, y1] -> [x2, y2]` covers the full texture
/// (accounting for width alignment). Mirrors C# `TwodClass.IsCopyRegionComplete`.
fn is_copy_region_complete(
    texture: &TwodTexture,
    format_info: FormatInfo,
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
) -> bool {
    if x1 != 0 || y1 != 0 || y2 != texture.height {
        return false;
    }

    let bpp = i32::from(format_info.bytes_per_pixel);
    let (width, width_alignment) = if bool::from(texture.linear_layout) {
        (texture.stride / bpp, 1)
    } else {
        (texture.width, GOB_ALIGNMENT as i32 / bpp)
    };

    width == align_up_i32(x2, width_alignment)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ryujinx_common::configuration::DirtyHacks;

    use super::{TwodClass, is_copy_region_complete, is_data_compatible};
    use crate::engine::test_utils::MockRenderer;
    use crate::engine::twod::TwodTexture;
    use crate::engine::twod::twod_class_state::TwodClassState;
    use crate::engine::types::{Boolean32, ColorFormat, GpuVa, MemoryLayout};
    use crate::gpu_context::GpuContext;
    use crate::graphics_config::GraphicsConfig;
    use crate::image::texture_cache::TextureCache;
    use crate::memory::MemoryManager;
    use crate::memory::PteKind;
    use crate::memory::physical_memory::tests::make_test_physical_memory;

    fn off(field_offset: usize) -> i32 {
        i32::try_from(field_offset).expect("register offset fits i32")
    }

    /// A 4x2 RGBA8 linear `TwodTexture` (stride 16, bpp 4) at `address`.
    fn linear_rgba8(address: u64) -> TwodTexture {
        TwodTexture {
            format: ColorFormat::R8G8B8A8Unorm,
            linear_layout: Boolean32::new(1),
            memory_layout: MemoryLayout { packed: 0 },
            depth: 1,
            layer: 0,
            stride: 16,
            width: 4,
            height: 2,
            address: GpuVa {
                high: (address >> 32) as u32,
                low: address as u32,
            },
        }
    }

    #[test]
    fn is_data_compatible_matches_layout_size_and_format() {
        let a = linear_rgba8(0x1000);
        let b = linear_rgba8(0x2000);
        let fmt = a.format.convert();
        assert!(is_data_compatible(&a, &b, fmt, fmt));

        // Different stride -> incompatible (linear path compares stride).
        let mut c = b;
        c.stride = 32;
        assert!(!is_data_compatible(&a, &c, fmt, fmt));

        // Different channel order with identical bpp (BGRA8 vs RGBA8) ->
        // incompatible so TWOD runs a format-converting GPU blit instead of a
        // raw byte copy that would swap red and blue.
        let mut bgra = b;
        bgra.format = ColorFormat::B8G8R8A8Unorm;
        let bgra_fmt = bgra.format.convert();
        assert_eq!(fmt.bytes_per_pixel, bgra_fmt.bytes_per_pixel);
        assert!(!is_data_compatible(&a, &bgra, fmt, bgra_fmt));
    }

    #[test]
    fn is_copy_region_complete_requires_full_coverage() {
        let t = linear_rgba8(0x1000);
        let fmt = t.format.convert();
        // Full region: x1=y1=0, y2=height, width(stride/bpp=4)==alignUp(x2=4,1).
        assert!(is_copy_region_complete(&t, fmt, 0, 0, 4, 2));
        // Partial height -> incomplete.
        assert!(!is_copy_region_complete(&t, fmt, 0, 0, 4, 1));
        // Non-zero origin -> incomplete.
        assert!(!is_copy_region_complete(&t, fmt, 1, 0, 4, 2));
    }

    /// End-to-end: a `PixelsFromMemorySrcY0Int` write whose copy is data-
    /// compatible and full-texture, with an empty texture cache, takes the
    /// `UnscaledFullCopy` direct guest-memory path and copies the source bytes
    /// to the destination address.
    #[test]
    fn pixels_from_memory_unscaled_full_copy_moves_guest_memory() {
        let ctx = Arc::new(GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        let mut twod = TwodClass::new(Arc::clone(&ctx));

        // Empty texture cache (the source lookup will miss -> direct copy).
        let cache_phys = Arc::new(make_test_physical_memory(0x10000));
        let mut texture_cache = TextureCache::new(Arc::clone(&ctx), cache_phys);

        // Guest memory: map src VA 0x1000 -> PA 0x1000, dst VA 0x2000 -> PA 0x2000.
        let phys = Arc::new(make_test_physical_memory(0x10000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        mm.map(0x1000, 0x1000, 0x1000, PteKind::Pitch);
        mm.map(0x2000, 0x2000, 0x1000, PteKind::Pitch);

        // Fill the source (4x2 RGBA8 = 32 bytes) with a recognizable pattern.
        let pattern: Vec<u8> = (0..32u8)
            .map(|i| i.wrapping_mul(7).wrapping_add(1))
            .collect();
        mm.write(0x1000, &pattern);

        // Program the 2D registers for a full, data-compatible 4x2 copy from
        // GPU VA 0x1000 to GPU VA 0x2000 (linear RGBA8, du/dv = 1.0).
        let regs: &[(usize, u32)] = &[
            (
                core::mem::offset_of!(TwodClassState, set_dst_format),
                ColorFormat::R8G8B8A8Unorm as u32,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_dst_memory_layout),
                1,
            ),
            (core::mem::offset_of!(TwodClassState, set_dst_depth), 1),
            (core::mem::offset_of!(TwodClassState, set_dst_pitch), 16),
            (core::mem::offset_of!(TwodClassState, set_dst_width), 4),
            (core::mem::offset_of!(TwodClassState, set_dst_height), 2),
            (
                core::mem::offset_of!(TwodClassState, set_dst_offset_lower),
                0x2000,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_src_format),
                ColorFormat::R8G8B8A8Unorm as u32,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_src_memory_layout),
                1,
            ),
            (core::mem::offset_of!(TwodClassState, set_src_depth), 1),
            (core::mem::offset_of!(TwodClassState, set_src_pitch), 16),
            (core::mem::offset_of!(TwodClassState, set_src_width), 4),
            (core::mem::offset_of!(TwodClassState, set_src_height), 2),
            (
                core::mem::offset_of!(TwodClassState, set_src_offset_lower),
                0x1000,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_pixels_from_memory_du_dx_int),
                1,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_pixels_from_memory_dv_dy_int),
                1,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_pixels_from_memory_dst_width),
                4,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_pixels_from_memory_dst_height),
                2,
            ),
        ];
        for &(field_offset, value) in regs {
            twod.write(off(field_offset), value as i32, &mm, &mut texture_cache);
        }

        // Before the trigger, the destination is untouched.
        assert_eq!(mm.get_span(0x2000, 32, false), vec![0u8; 32]);

        // The trigger register write runs the blit.
        twod.write(
            off(core::mem::offset_of!(
                TwodClassState,
                pixels_from_memory_src_y0_int
            )),
            0,
            &mm,
            &mut texture_cache,
        );

        assert_eq!(
            mm.get_span(0x2000, 32, false),
            pattern,
            "the unscaled full copy moved the source bytes to the destination",
        );
    }

    /// Regression test (Fix #94B-2 / MK1 streamed ASTC mip-tail clobbering):
    /// when a transient GPU-modified render target previously occupied a pool
    /// region `[0x2000..0x2400)` and `TwodClass::unscaled_full_copy` copies a
    /// mip tail into `[0x2200..0x2220)` inside that region, the old render
    /// target's GPU-modified flag must be flushed/cleared BEFORE the write and
    /// invalidated AFTER so a subsequent `flush_overlapping_range` (e.g. from
    /// a `Dma2D` upload of mip 0 at `0x2000`) does NOT overwrite the mip tail
    /// with stale zero/render-target pixels.
    #[test]
    fn unscaled_full_copy_invalidates_overlapping_gpu_modified_texture() {
        use crate::image::{FormatInfo, TextureInfo, TextureSearchFlags};
        use ryujinx_graphics_gal::{Format, Target, Texture as _};
        use ryujinx_memory::range::MultiRange;

        let ctx = Arc::new(GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let mut twod = TwodClass::new(Arc::clone(&ctx));

        let phys = Arc::new(make_test_physical_memory(0x10000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        mm.map(0x1000, 0x1000, 0x4000, PteKind::Pitch);
        let mut texture_cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&phys));

        // 1. Create an old GPU-modified render target spanning [0x2000..0x2400)
        //    (16x16 linear RGBA8 = 1024 bytes) cleared to all zeros on GPU.
        let rt_info = TextureInfo {
            gpu_address: 0x2000,
            width: 16,
            height: 16,
            depth_or_layers: 1,
            levels: 1,
            samples_in_x: 1,
            samples_in_y: 1,
            stride: 64,
            is_linear: true,
            gob_blocks_in_y: 1,
            gob_blocks_in_z: 1,
            gob_blocks_in_tile_x: 1,
            target: Target::Texture2D,
            format_info: FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4),
            ..TextureInfo::default()
        };
        let rt = texture_cache
            .find_or_create_texture(
                0x2000,
                rt_info,
                TextureSearchFlags::FOR_COPY | TextureSearchFlags::DISCARD_DATA,
                Some(MultiRange::single(0x2000, 1024)),
                0,
            )
            .expect("rt created");
        rt.with_host_texture(|h| h.expect("host").set_data(vec![0u8; 1024]));
        rt.signal_modified();

        // 2. Populate source at 0x1000 with non-zero mip-tail bytes (4x2 RGBA8 = 32B).
        let mip_tail: Vec<u8> = (1..=32u8).map(|i| i.wrapping_mul(5)).collect();
        mm.write(0x1000, &mip_tail);

        // 3. TwodClass unscaled_full_copy from 0x1000 -> 0x2200 (inside old RT).
        let regs: &[(usize, u32)] = &[
            (
                core::mem::offset_of!(TwodClassState, set_dst_format),
                ColorFormat::R8G8B8A8Unorm as u32,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_dst_memory_layout),
                1,
            ),
            (core::mem::offset_of!(TwodClassState, set_dst_depth), 1),
            (core::mem::offset_of!(TwodClassState, set_dst_pitch), 16),
            (core::mem::offset_of!(TwodClassState, set_dst_width), 4),
            (core::mem::offset_of!(TwodClassState, set_dst_height), 2),
            (
                core::mem::offset_of!(TwodClassState, set_dst_offset_lower),
                0x2200,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_src_format),
                ColorFormat::R8G8B8A8Unorm as u32,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_src_memory_layout),
                1,
            ),
            (core::mem::offset_of!(TwodClassState, set_src_depth), 1),
            (core::mem::offset_of!(TwodClassState, set_src_pitch), 16),
            (core::mem::offset_of!(TwodClassState, set_src_width), 4),
            (core::mem::offset_of!(TwodClassState, set_src_height), 2),
            (
                core::mem::offset_of!(TwodClassState, set_src_offset_lower),
                0x1000,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_pixels_from_memory_du_dx_int),
                1,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_pixels_from_memory_dv_dy_int),
                1,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_pixels_from_memory_dst_width),
                4,
            ),
            (
                core::mem::offset_of!(TwodClassState, set_pixels_from_memory_dst_height),
                2,
            ),
        ];
        for &(field_offset, value) in regs {
            twod.write(off(field_offset), value as i32, &mm, &mut texture_cache);
        }
        twod.write(
            off(core::mem::offset_of!(
                TwodClassState,
                pixels_from_memory_src_y0_int
            )),
            0,
            &mm,
            &mut texture_cache,
        );
        assert_eq!(mm.get_span(0x2200, 32, false), mip_tail);

        // 4. Subsequent DMA upload at mip 0 (0x2000..0x2100) triggers
        //    flush_overlapping_range on the same pool; the old RT must NOT
        //    re-flush zeros over the mip tail at 0x2200!
        texture_cache.flush_overlapping_range(0x2000, 0x100);
        assert_eq!(
            mm.get_span(0x2200, 32, false),
            mip_tail,
            "stale GPU-modified RT must not clobber TwodRaw mip-tail bytes on later flush",
        );
    }
}
