// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Strict zero-`unsafe` body validator for portable guest/shared shader caches
//! (`guest.toc`, `guest.data`, `shared.toc`, `shared.data`).
//!
//! Validates every TOC entry, offset, allocation size bound, compression tag,
//! decompressed section length, `bool` byte (`0 | 1`), and enum discriminant
//! BEFORE an imported portable shader cache is installed and later read by the
//! raw-POD disk-cache loader.

#![deny(unsafe_code)]

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use flate2::read::DeflateDecoder;
use ryujinx_graphics_gal::types::{
    BlendDescriptor, BufferPipelineDescriptor, DepthTestDescriptor, ProgramPipelineState,
    StencilTestDescriptor, VertexAttribDescriptor,
};

use crate::shader::disk_cache::{
    DiskCacheLoadError, DiskCacheLoadResult, is_compatible_shared_version,
};
use crate::shader::{GpuChannelComputeState, GpuChannelGraphicsState, TransformFeedbackDescriptor};

/// Maximum single guest shader CB1 constant-buffer payload accepted (1 MiB).
pub const MAX_GUEST_CB1_BYTES: u32 = 1024 * 1024;

/// Maximum single guest shader binary code payload accepted (16 MiB).
pub const MAX_GUEST_CODE_BYTES: u32 = 16 * 1024 * 1024;

/// Maximum number of guest shader entries in `guest.toc`.
const MAX_GUEST_SHADER_ENTRIES: usize = 262_144;

/// Maximum number of shared program entries in `shared.toc`.
const MAX_SHARED_PROGRAM_ENTRIES: usize = 262_144;

/// Maximum uncompressed size of a single `shared.data` program section (4 MiB).
const MAX_SHARED_SECTION_BYTES: u64 = 4 * 1024 * 1024;

/// Maximum cumulative uncompressed bytes decoded across `guest.data` and `shared.data` (1 GiB).
const MAX_TOTAL_DECODED_BYTES: u64 = 1024 * 1024 * 1024;

/// Maximum transform feedback descriptors per program entry.
const MAX_TF_DESCRIPTORS: u16 = 256;

/// Maximum texture specialization entries per program entry.
const MAX_TEXTURE_SPEC_ENTRIES: u16 = 4096;

/// Maximum texture-array-from-pool entries per program entry (`bool` key -> at most 2, cap generously at 64).
const MAX_POOL_ARRAY_ENTRIES: u16 = 64;

const TOCG_MAGIC: u32 = u32::from_le_bytes(*b"TOCG");
const GUEST_VERSION_PACKED: u32 = (1 << 16) | 1;
const TOCS_MAGIC: u32 = u32::from_le_bytes(*b"TOCS");
const COMS_MAGIC: u32 = u32::from_le_bytes(*b"COMS");
const GFXS_MAGIC: u32 = u32::from_le_bytes(*b"GFXS");
const PGPS_MAGIC: u32 = u32::from_le_bytes(*b"PGPS");
const TFBD_MAGIC: u32 = u32::from_le_bytes(*b"TFBD");
const TEXK_MAGIC: u32 = u32::from_le_bytes(*b"TEXK");
const TEXS_MAGIC: u32 = u32::from_le_bytes(*b"TEXS");

const QUERIED_TRANSFORM_FEEDBACK: u32 = 1 << 3;
const QUERIED_TEXTURE_ARRAY_FROM_BUFFER: u32 = 1 << 4;
const QUERIED_TEXTURE_ARRAY_FROM_POOL: u32 = 1 << 5;

const TOC_HEADER_BYTES: u64 = 32;
const GUEST_TOC_ENTRY_BYTES: u64 = 16;
const SHARED_TOC_ENTRY_BYTES: u64 = 8;

/// Mirrors `TextureKey` (`#[repr(C)]`, three `i32`s = 12 bytes).
const TEXTURE_KEY_SIZE: usize = 12;

/// Mirrors `TextureSpecializationState` (`#[repr(C)]`) byte layout exactly.
#[repr(C)]
struct TextureSpecLayout {
    queried_flags: u32,
    format: u32,
    format_srgb: bool,
    texture_target: u8,
    coord_normalized: bool,
}

/// Validates every TOC entry and decompressed body inside `guest.{toc,data}` and
/// `shared.{toc,data}` under `base_path`, returning the validated shared program count.
///
/// # Errors
///
/// Returns [`DiskCacheLoadError`] if any header, offset, allocation size, compression
/// stream, `bool` value, enum discriminant, or nested section length is invalid.
pub fn validate_portable_cache_bodies(base_path: &Path) -> Result<usize, DiskCacheLoadError> {
    validate_portable_cache_bodies_with_limits(
        base_path,
        MAX_SHARED_SECTION_BYTES,
        MAX_TOTAL_DECODED_BYTES,
    )
}

fn validate_portable_cache_bodies_with_limits(
    base_path: &Path,
    max_shared_section_bytes: u64,
    max_total_decoded_bytes: u64,
) -> Result<usize, DiskCacheLoadError> {
    let mut total_decoded: u64 = 0;
    let guest_entry_count =
        validate_guest_files(base_path, &mut total_decoded, max_total_decoded_bytes)?;
    validate_shared_files(
        base_path,
        guest_entry_count,
        &mut total_decoded,
        max_shared_section_bytes,
        max_total_decoded_bytes,
    )
}

fn corrupted() -> DiskCacheLoadError {
    DiskCacheLoadResult::FileCorruptedGeneric.into()
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8, DiskCacheLoadError> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|_| corrupted())?;
    Ok(b[0])
}

fn read_u16_le<R: Read>(r: &mut R) -> Result<u16, DiskCacheLoadError> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).map_err(|_| corrupted())?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32_le<R: Read>(r: &mut R) -> Result<u32, DiskCacheLoadError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|_| corrupted())?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32_le<R: Read>(r: &mut R) -> Result<i32, DiskCacheLoadError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|_| corrupted())?;
    Ok(i32::from_le_bytes(b))
}

fn read_u64_le<R: Read>(r: &mut R) -> Result<u64, DiskCacheLoadError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|_| corrupted())?;
    Ok(u64::from_le_bytes(b))
}

fn read_magic_and_zero_padded<R: Read>(
    r: &mut R,
    expected_magic: u32,
    struct_size: usize,
) -> Result<Vec<u8>, DiskCacheLoadError> {
    let actual_magic = read_u32_le(r)?;
    let raw_size = read_i32_le(r)?;
    if actual_magic != expected_magic {
        return Err(DiskCacheLoadResult::FileCorruptedInvalidMagic.into());
    }
    let Ok(size) = usize::try_from(raw_size) else {
        return Err(DiskCacheLoadResult::FileCorruptedInvalidLength.into());
    };
    if size > struct_size {
        return Err(DiskCacheLoadResult::FileCorruptedInvalidLength.into());
    }
    let mut buf = vec![0u8; struct_size];
    r.read_exact(&mut buf[..size]).map_err(|_| corrupted())?;
    Ok(buf)
}

fn check_bool(buf: &[u8], offset: usize) -> Result<(), DiskCacheLoadError> {
    match buf.get(offset).copied() {
        Some(0 | 1) => Ok(()),
        _ => Err(corrupted()),
    }
}

fn read_u32_at(buf: &[u8], offset: usize) -> Result<u32, DiskCacheLoadError> {
    let slice = buf.get(offset..offset + 4).ok_or_else(corrupted)?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn check_texture_target(val: u8) -> Result<(), DiskCacheLoadError> {
    if val <= 8 { Ok(()) } else { Err(corrupted()) }
}

fn check_primitive_topology(val: u8) -> Result<(), DiskCacheLoadError> {
    if val <= 14 { Ok(()) } else { Err(corrupted()) }
}

fn check_depth_mode(val: u8) -> Result<(), DiskCacheLoadError> {
    if val <= 1 { Ok(()) } else { Err(corrupted()) }
}

fn check_format(val: u32) -> Result<(), DiskCacheLoadError> {
    if val <= 147 { Ok(()) } else { Err(corrupted()) }
}

fn check_compare_op(val: u32) -> Result<(), DiskCacheLoadError> {
    if matches!(val, 1..=8 | 0x200..=0x207) {
        Ok(())
    } else {
        Err(corrupted())
    }
}

fn check_logical_op(val: u32) -> Result<(), DiskCacheLoadError> {
    if matches!(val, 0x1500..=0x150F) {
        Ok(())
    } else {
        Err(corrupted())
    }
}

fn check_blend_op(val: u32) -> Result<(), DiskCacheLoadError> {
    if matches!(val, 1..=5 | 0x8006..=0x8008 | 0x800a..=0x800b) {
        Ok(())
    } else {
        Err(corrupted())
    }
}

fn check_blend_factor(val: u32) -> Result<(), DiskCacheLoadError> {
    if matches!(
        val,
        1..=11
            | 0x10..=0x13
            | 0xc001..=0xc004
            | 0x4000..=0x4001
            | 0x4300..=0x4308
            | 0xc900..=0xc903
    ) {
        Ok(())
    } else {
        Err(corrupted())
    }
}

fn check_stencil_op(val: u32) -> Result<(), DiskCacheLoadError> {
    if matches!(
        val,
        0 | 1..=8 | 0x150a | 0x1e00..=0x1e03 | 0x8507..=0x8508
    ) {
        Ok(())
    } else {
        Err(corrupted())
    }
}

fn check_front_face(val: u32) -> Result<(), DiskCacheLoadError> {
    if matches!(val, 0x900 | 0x901) {
        Ok(())
    } else {
        Err(corrupted())
    }
}

fn check_face(val: u32) -> Result<(), DiskCacheLoadError> {
    if matches!(val, 0x404 | 0x405 | 0x408) {
        Ok(())
    } else {
        Err(corrupted())
    }
}

fn validate_compute_state_bytes(buf: &[u8]) -> Result<(), DiskCacheLoadError> {
    check_bool(
        buf,
        core::mem::offset_of!(GpuChannelComputeState, has_unaligned_storage_buffer),
    )
}

fn validate_graphics_state_bytes(buf: &[u8]) -> Result<(), DiskCacheLoadError> {
    check_bool(
        buf,
        core::mem::offset_of!(GpuChannelGraphicsState, early_z_force),
    )?;
    check_primitive_topology(
        *buf.get(core::mem::offset_of!(GpuChannelGraphicsState, topology))
            .ok_or_else(corrupted)?,
    )?;
    check_bool(
        buf,
        core::mem::offset_of!(GpuChannelGraphicsState, alpha_to_coverage_enable),
    )?;
    check_bool(
        buf,
        core::mem::offset_of!(GpuChannelGraphicsState, alpha_to_coverage_dither_enable),
    )?;
    check_bool(
        buf,
        core::mem::offset_of!(GpuChannelGraphicsState, viewport_transform_disable),
    )?;
    check_bool(
        buf,
        core::mem::offset_of!(GpuChannelGraphicsState, depth_mode),
    )?;
    check_bool(
        buf,
        core::mem::offset_of!(GpuChannelGraphicsState, program_point_size_enable),
    )?;
    check_bool(
        buf,
        core::mem::offset_of!(GpuChannelGraphicsState, alpha_test_enable),
    )?;
    check_compare_op(read_u32_at(
        buf,
        core::mem::offset_of!(GpuChannelGraphicsState, alpha_test_compare),
    )?)?;
    check_bool(
        buf,
        core::mem::offset_of!(GpuChannelGraphicsState, has_constant_buffer_draw_parameters),
    )?;
    check_bool(
        buf,
        core::mem::offset_of!(GpuChannelGraphicsState, has_unaligned_storage_buffer),
    )?;
    check_bool(
        buf,
        core::mem::offset_of!(GpuChannelGraphicsState, dual_source_blend_enable),
    )?;
    check_bool(
        buf,
        core::mem::offset_of!(GpuChannelGraphicsState, y_negate_enabled),
    )?;
    Ok(())
}

fn validate_blend_descriptor_bytes(buf: &[u8], base: usize) -> Result<(), DiskCacheLoadError> {
    check_bool(buf, base + core::mem::offset_of!(BlendDescriptor, enable))?;
    check_blend_op(read_u32_at(
        buf,
        base + core::mem::offset_of!(BlendDescriptor, color_op),
    )?)?;
    check_blend_factor(read_u32_at(
        buf,
        base + core::mem::offset_of!(BlendDescriptor, color_src_factor),
    )?)?;
    check_blend_factor(read_u32_at(
        buf,
        base + core::mem::offset_of!(BlendDescriptor, color_dst_factor),
    )?)?;
    check_blend_op(read_u32_at(
        buf,
        base + core::mem::offset_of!(BlendDescriptor, alpha_op),
    )?)?;
    check_blend_factor(read_u32_at(
        buf,
        base + core::mem::offset_of!(BlendDescriptor, alpha_src_factor),
    )?)?;
    check_blend_factor(read_u32_at(
        buf,
        base + core::mem::offset_of!(BlendDescriptor, alpha_dst_factor),
    )?)?;
    Ok(())
}

fn validate_program_pipeline_state_bytes(buf: &[u8]) -> Result<(), DiskCacheLoadError> {
    let att_en_base = core::mem::offset_of!(ProgramPipelineState, attachment_enable);
    for i in 0..8 {
        check_bool(buf, att_en_base + i)?;
    }

    let att_fmt_base = core::mem::offset_of!(ProgramPipelineState, attachment_formats);
    for i in 0..8 {
        check_format(read_u32_at(buf, att_fmt_base + i * 4)?)?;
    }

    check_bool(
        buf,
        core::mem::offset_of!(ProgramPipelineState, depth_stencil_enable),
    )?;
    check_format(read_u32_at(
        buf,
        core::mem::offset_of!(ProgramPipelineState, depth_stencil_format),
    )?)?;

    check_bool(
        buf,
        core::mem::offset_of!(ProgramPipelineState, logic_op_enable),
    )?;
    check_logical_op(read_u32_at(
        buf,
        core::mem::offset_of!(ProgramPipelineState, logic_op),
    )?)?;

    let blend_base = core::mem::offset_of!(ProgramPipelineState, blend_descriptors);
    let blend_stride = core::mem::size_of::<BlendDescriptor>();
    for i in 0..8 {
        validate_blend_descriptor_bytes(buf, blend_base + i * blend_stride)?;
    }

    let va_base = core::mem::offset_of!(ProgramPipelineState, vertex_attribs);
    let va_stride = core::mem::size_of::<VertexAttribDescriptor>();
    for i in 0..32 {
        let base = va_base + i * va_stride;
        check_bool(
            buf,
            base + core::mem::offset_of!(VertexAttribDescriptor, is_zero),
        )?;
        check_format(read_u32_at(
            buf,
            base + core::mem::offset_of!(VertexAttribDescriptor, format),
        )?)?;
    }

    let vb_base = core::mem::offset_of!(ProgramPipelineState, vertex_buffers);
    let vb_stride = core::mem::size_of::<BufferPipelineDescriptor>();
    for i in 0..32 {
        let base = vb_base + i * vb_stride;
        check_bool(
            buf,
            base + core::mem::offset_of!(BufferPipelineDescriptor, enable),
        )?;
    }

    let depth_base = core::mem::offset_of!(ProgramPipelineState, depth_test);
    check_bool(
        buf,
        depth_base + core::mem::offset_of!(DepthTestDescriptor, test_enable),
    )?;
    check_bool(
        buf,
        depth_base + core::mem::offset_of!(DepthTestDescriptor, write_enable),
    )?;
    check_compare_op(read_u32_at(
        buf,
        depth_base + core::mem::offset_of!(DepthTestDescriptor, func),
    )?)?;

    let st_base = core::mem::offset_of!(ProgramPipelineState, stencil_test);
    check_bool(
        buf,
        st_base + core::mem::offset_of!(StencilTestDescriptor, test_enable),
    )?;
    check_compare_op(read_u32_at(
        buf,
        st_base + core::mem::offset_of!(StencilTestDescriptor, front_func),
    )?)?;
    check_stencil_op(read_u32_at(
        buf,
        st_base + core::mem::offset_of!(StencilTestDescriptor, front_s_fail),
    )?)?;
    check_stencil_op(read_u32_at(
        buf,
        st_base + core::mem::offset_of!(StencilTestDescriptor, front_dp_pass),
    )?)?;
    check_stencil_op(read_u32_at(
        buf,
        st_base + core::mem::offset_of!(StencilTestDescriptor, front_dp_fail),
    )?)?;
    check_compare_op(read_u32_at(
        buf,
        st_base + core::mem::offset_of!(StencilTestDescriptor, back_func),
    )?)?;
    check_stencil_op(read_u32_at(
        buf,
        st_base + core::mem::offset_of!(StencilTestDescriptor, back_s_fail),
    )?)?;
    check_stencil_op(read_u32_at(
        buf,
        st_base + core::mem::offset_of!(StencilTestDescriptor, back_dp_pass),
    )?)?;
    check_stencil_op(read_u32_at(
        buf,
        st_base + core::mem::offset_of!(StencilTestDescriptor, back_dp_fail),
    )?)?;

    check_front_face(read_u32_at(
        buf,
        core::mem::offset_of!(ProgramPipelineState, front_face),
    )?)?;
    check_face(read_u32_at(
        buf,
        core::mem::offset_of!(ProgramPipelineState, cull_mode),
    )?)?;
    check_bool(
        buf,
        core::mem::offset_of!(ProgramPipelineState, cull_enable),
    )?;
    check_bool(
        buf,
        core::mem::offset_of!(ProgramPipelineState, depth_clamp_enable),
    )?;
    check_bool(
        buf,
        core::mem::offset_of!(ProgramPipelineState, rasterizer_discard),
    )?;
    check_primitive_topology(
        *buf.get(core::mem::offset_of!(ProgramPipelineState, topology))
            .ok_or_else(corrupted)?,
    )?;
    check_bool(
        buf,
        core::mem::offset_of!(ProgramPipelineState, primitive_restart_enable),
    )?;
    check_depth_mode(
        *buf.get(core::mem::offset_of!(ProgramPipelineState, depth_mode))
            .ok_or_else(corrupted)?,
    )?;
    Ok(())
}

fn validate_texture_spec_bytes(buf: &[u8]) -> Result<(), DiskCacheLoadError> {
    check_bool(buf, core::mem::offset_of!(TextureSpecLayout, format_srgb))?;
    check_texture_target(
        *buf.get(core::mem::offset_of!(TextureSpecLayout, texture_target))
            .ok_or_else(corrupted)?,
    )?;
    check_bool(
        buf,
        core::mem::offset_of!(TextureSpecLayout, coord_normalized),
    )?;
    Ok(())
}

fn validate_specialization_state<R: Read>(
    r: &mut R,
    expected_compute: bool,
) -> Result<(), DiskCacheLoadError> {
    let queried_bits = read_u32_le(r)?;
    let compute_byte = read_u8(r)?;
    if compute_byte > 1 || (compute_byte != 0) != expected_compute {
        return Err(corrupted());
    }

    if expected_compute {
        let buf = read_magic_and_zero_padded(
            r,
            COMS_MAGIC,
            core::mem::size_of::<GpuChannelComputeState>(),
        )?;
        validate_compute_state_bytes(&buf)?;
    } else {
        let buf = read_magic_and_zero_padded(
            r,
            GFXS_MAGIC,
            core::mem::size_of::<GpuChannelGraphicsState>(),
        )?;
        validate_graphics_state_bytes(&buf)?;
    }

    let cb_mask = read_u8(r)?;
    if (cb_mask & !0x1F) != 0 {
        return Err(corrupted());
    }
    let cb_count = cb_mask.count_ones();
    for _ in 0..cb_count {
        let _ = read_u32_le(r)?;
    }

    let has_pipeline_state = read_u8(r)?;
    if has_pipeline_state > 1 {
        return Err(corrupted());
    }
    if has_pipeline_state == 1 {
        let buf = read_magic_and_zero_padded(
            r,
            PGPS_MAGIC,
            core::mem::size_of::<ProgramPipelineState>(),
        )?;
        validate_program_pipeline_state_bytes(&buf)?;
    }

    if (queried_bits & QUERIED_TRANSFORM_FEEDBACK) != 0 {
        let tf_count = read_u16_le(r)?;
        if tf_count > MAX_TF_DESCRIPTORS {
            return Err(DiskCacheLoadResult::FileCorruptedInvalidLength.into());
        }
        for _ in 0..tf_count {
            let _ = read_magic_and_zero_padded(
                r,
                TFBD_MAGIC,
                core::mem::size_of::<TransformFeedbackDescriptor>(),
            )?;
        }
    }

    let tex_count = read_u16_le(r)?;
    if tex_count > MAX_TEXTURE_SPEC_ENTRIES {
        return Err(DiskCacheLoadResult::FileCorruptedInvalidLength.into());
    }
    for _ in 0..tex_count {
        let _ = read_magic_and_zero_padded(r, TEXK_MAGIC, TEXTURE_KEY_SIZE)?;
        let tex_buf =
            read_magic_and_zero_padded(r, TEXS_MAGIC, core::mem::size_of::<TextureSpecLayout>())?;
        validate_texture_spec_bytes(&tex_buf)?;
    }

    if (queried_bits & QUERIED_TEXTURE_ARRAY_FROM_BUFFER) != 0 {
        let count = read_u16_le(r)?;
        if count > MAX_TEXTURE_SPEC_ENTRIES {
            return Err(DiskCacheLoadResult::FileCorruptedInvalidLength.into());
        }
        for _ in 0..count {
            let _ = read_magic_and_zero_padded(r, TEXK_MAGIC, TEXTURE_KEY_SIZE)?;
            let _ = read_i32_le(r)?;
        }
    }

    if (queried_bits & QUERIED_TEXTURE_ARRAY_FROM_POOL) != 0 {
        let count = read_u16_le(r)?;
        if count > MAX_POOL_ARRAY_ENTRIES {
            return Err(DiskCacheLoadResult::FileCorruptedInvalidLength.into());
        }
        for _ in 0..count {
            let key_buf = read_magic_and_zero_padded(r, TEXK_MAGIC, 1)?;
            check_bool(&key_buf, 0)?;
            let _ = read_i32_le(r)?;
        }
    }

    Ok(())
}

/// Reader wrapper that counts decoded bytes and returns an error the moment a
/// section exceeds its uncompressed safety cap.
struct BoundedReader<R> {
    inner: R,
    read_bytes: u64,
    limit: u64,
}

impl<R: Read> BoundedReader<R> {
    const fn new(inner: R, limit: u64) -> Self {
        Self {
            inner,
            read_bytes: 0,
            limit,
        }
    }
}

impl<R: Read> Read for BoundedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.read_bytes = self.read_bytes.saturating_add(n as u64);
        if self.read_bytes > self.limit {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "compressed disk cache section exceeded uncompressed safety cap",
            ));
        }
        Ok(n)
    }
}

/// Drains exactly `exact_len` decompressed bytes from a compression-tagged stream
/// using a fixed stack/heap scratch buffer (never allocating `exact_len` bytes).
fn drain_exact_compressed(
    stream: &mut File,
    exact_len: u64,
    scratch: &mut [u8],
) -> Result<(), DiskCacheLoadError> {
    let algo = read_u8(stream)?;
    match algo {
        0 => drain_exact(stream, exact_len, scratch),
        1 => {
            let mut decoder = DeflateDecoder::new(stream.by_ref());
            drain_exact(&mut decoder, exact_len, scratch)
        }
        2 => {
            let mut decoder = brotli::Decompressor::new(stream.by_ref(), 4096);
            drain_exact(&mut decoder, exact_len, scratch)
        }
        _ => Err(corrupted()),
    }
}

fn drain_exact<R: Read>(
    reader: &mut R,
    mut remaining: u64,
    scratch: &mut [u8],
) -> Result<(), DiskCacheLoadError> {
    while remaining > 0 {
        let want = usize::try_from(remaining.min(scratch.len() as u64)).unwrap_or(scratch.len());
        let n = reader.read(&mut scratch[..want]).map_err(|_| corrupted())?;
        if n == 0 {
            return Err(corrupted());
        }
        remaining -= n as u64;
    }
    Ok(())
}

fn validate_guest_files(
    base_path: &Path,
    total_decoded: &mut u64,
    max_total_decoded_bytes: u64,
) -> Result<usize, DiskCacheLoadError> {
    let mut toc = File::open(base_path.join("guest.toc")).map_err(|_| corrupted())?;
    let mut data = File::open(base_path.join("guest.data")).map_err(|_| corrupted())?;

    let toc_len = toc.metadata().map_err(|_| corrupted())?.len();
    let data_len = data.metadata().map_err(|_| corrupted())?.len();
    if toc_len < TOC_HEADER_BYTES || (toc_len - TOC_HEADER_BYTES) % GUEST_TOC_ENTRY_BYTES != 0 {
        return Err(corrupted());
    }

    let magic = read_u32_le(&mut toc)?;
    let version = read_u32_le(&mut toc)?;
    let _padding = read_u32_le(&mut toc)?;
    let _mod_count = read_u32_le(&mut toc)?;
    let _res1 = read_u64_le(&mut toc)?;
    let _res2 = read_u64_le(&mut toc)?;
    if magic != TOCG_MAGIC {
        return Err(DiskCacheLoadResult::FileCorruptedInvalidMagic.into());
    }
    if version != GUEST_VERSION_PACKED {
        return Err(DiskCacheLoadResult::IncompatibleVersion.into());
    }

    let entry_count = usize::try_from((toc_len - TOC_HEADER_BYTES) / GUEST_TOC_ENTRY_BYTES)
        .map_err(|_| corrupted())?;
    if entry_count > MAX_GUEST_SHADER_ENTRIES {
        return Err(DiskCacheLoadResult::FileCorruptedInvalidLength.into());
    }

    let mut scratch = vec![0u8; 64 * 1024];
    for _ in 0..entry_count {
        let offset = read_u32_le(&mut toc)?;
        let code_size = read_u32_le(&mut toc)?;
        let cb1_data_size = read_u32_le(&mut toc)?;
        let _hash = read_u32_le(&mut toc)?;

        if code_size > MAX_GUEST_CODE_BYTES || cb1_data_size > MAX_GUEST_CB1_BYTES {
            return Err(DiskCacheLoadResult::FileCorruptedInvalidLength.into());
        }

        let start = u64::from(offset);
        let code_start = start
            .checked_add(u64::from(cb1_data_size))
            .ok_or_else(corrupted)?;
        if start >= data_len || code_start >= data_len {
            return Err(corrupted());
        }

        let entry_decoded = u64::from(cb1_data_size).saturating_add(u64::from(code_size));
        *total_decoded = total_decoded.saturating_add(entry_decoded);
        if *total_decoded > max_total_decoded_bytes {
            return Err(DiskCacheLoadResult::FileCorruptedInvalidLength.into());
        }

        data.seek(SeekFrom::Start(code_start))
            .map_err(|_| corrupted())?;
        drain_exact_compressed(&mut data, u64::from(code_size), &mut scratch)?;
    }

    Ok(entry_count)
}

fn validate_shared_section_inner<R: Read>(
    r: &mut R,
    guest_entry_count: usize,
) -> Result<(), DiskCacheLoadError> {
    let stages_bit_mask_raw = read_u32_le(r)?;
    if (stages_bit_mask_raw & !0x3F) != 0 {
        return Err(corrupted());
    }
    let is_compute = stages_bit_mask_raw == 0;
    let mut stages_bit_mask = if is_compute { 1 } else { stages_bit_mask_raw };
    while stages_bit_mask != 0 {
        let stage_index = stages_bit_mask.trailing_zeros();
        let guest_code_index = read_i32_le(r)?;
        let Ok(idx) = usize::try_from(guest_code_index) else {
            return Err(corrupted());
        };
        if idx >= guest_entry_count {
            return Err(corrupted());
        }
        stages_bit_mask &= !(1u32 << stage_index);
    }
    validate_specialization_state(r, is_compute)
}

fn validate_shared_files(
    base_path: &Path,
    guest_entry_count: usize,
    total_decoded: &mut u64,
    max_shared_section_bytes: u64,
    max_total_decoded_bytes: u64,
) -> Result<usize, DiskCacheLoadError> {
    let mut toc = File::open(base_path.join("shared.toc")).map_err(|_| corrupted())?;
    let mut data = File::open(base_path.join("shared.data")).map_err(|_| corrupted())?;

    let toc_len = toc.metadata().map_err(|_| corrupted())?.len();
    let data_len = data.metadata().map_err(|_| corrupted())?.len();
    if toc_len < TOC_HEADER_BYTES || (toc_len - TOC_HEADER_BYTES) % SHARED_TOC_ENTRY_BYTES != 0 {
        return Err(corrupted());
    }

    let magic = read_u32_le(&mut toc)?;
    let format_version = read_u32_le(&mut toc)?;
    let _codegen_version = read_u32_le(&mut toc)?;
    let _padding = read_u32_le(&mut toc)?;
    let _timestamp = read_u64_le(&mut toc)?;
    let _reserved = read_u64_le(&mut toc)?;

    if magic != TOCS_MAGIC {
        return Err(DiskCacheLoadResult::FileCorruptedInvalidMagic.into());
    }
    if !is_compatible_shared_version(format_version) {
        return Err(DiskCacheLoadResult::IncompatibleVersion.into());
    }

    let program_count = usize::try_from((toc_len - TOC_HEADER_BYTES) / SHARED_TOC_ENTRY_BYTES)
        .map_err(|_| corrupted())?;
    if program_count == 0 || program_count > MAX_SHARED_PROGRAM_ENTRIES {
        return Err(DiskCacheLoadResult::FileCorruptedInvalidLength.into());
    }

    for _ in 0..program_count {
        let data_offset = read_u64_le(&mut toc)?;
        if data_offset >= data_len {
            return Err(corrupted());
        }
        data.seek(SeekFrom::Start(data_offset))
            .map_err(|_| corrupted())?;
        let algo = read_u8(&mut data)?;
        let remaining_total = max_total_decoded_bytes.saturating_sub(*total_decoded);
        let section_limit = max_shared_section_bytes.min(remaining_total);

        let decoded_len = match algo {
            0 => {
                let mut reader = BoundedReader::new(data.by_ref(), section_limit);
                validate_shared_section_inner(&mut reader, guest_entry_count)?;
                reader.read_bytes
            }
            1 => {
                let decoder = DeflateDecoder::new(data.by_ref());
                let mut reader = BoundedReader::new(decoder, section_limit);
                validate_shared_section_inner(&mut reader, guest_entry_count)?;
                reader.read_bytes
            }
            2 => {
                let decoder = brotli::Decompressor::new(data.by_ref(), 4096);
                let mut reader = BoundedReader::new(decoder, section_limit);
                validate_shared_section_inner(&mut reader, guest_entry_count)?;
                reader.read_bytes
            }
            _ => return Err(corrupted()),
        };

        *total_decoded = total_decoded.saturating_add(decoded_len);
        if *total_decoded > max_total_decoded_bytes {
            return Err(DiskCacheLoadResult::FileCorruptedInvalidLength.into());
        }
    }

    Ok(program_count)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Write;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use ryujinx_graphics_gal::types::{Capabilities, TargetApi};
    use ryujinx_graphics_gal::{
        BlendFactor, BlendOp, ColorF, CompareOp, DepthMode, Face, Format, FrontFace, LogicalOp,
        PolygonModeMask, PrimitiveTopology, StencilOp,
    };

    use super::*;
    use crate::shader::disk_cache::{
        BinarySerializer, CODEGEN_VERSION, CompressionAlgorithm, DiskCacheHostStorage,
        FILE_FORMAT_VERSION_PACKED,
    };
    use crate::shader::{
        CachedShaderProgram, CachedShaderStage, GpuChannelComputeState, GpuChannelGraphicsState,
        ShaderSpecializationState,
    };

    fn unique_dir(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "switchemu_portable_validator_{name}_{}_{}",
            std::process::id(),
            nanos
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_valid_single_guest_and_shared(dir: &Path, raw_section: &[u8]) {
        // 1 valid guest shader entry (code_size = 8, cb1_data_size = 4, CompressionAlgorithm::None).
        let mut guest_data = Vec::new();
        guest_data.extend_from_slice(&[1, 2, 3, 4]); // cb1 (4 bytes)
        guest_data.push(CompressionAlgorithm::None as u8);
        guest_data.extend_from_slice(&[0x10; 8]); // code (8 bytes)
        fs::write(dir.join("guest.data"), &guest_data).unwrap();

        let mut guest_toc = Vec::new();
        guest_toc.extend_from_slice(&TOCG_MAGIC.to_le_bytes());
        guest_toc.extend_from_slice(&GUEST_VERSION_PACKED.to_le_bytes());
        guest_toc.extend_from_slice(&0u32.to_le_bytes());
        guest_toc.extend_from_slice(&1u32.to_le_bytes());
        guest_toc.extend_from_slice(&0u64.to_le_bytes());
        guest_toc.extend_from_slice(&0u64.to_le_bytes());
        // Entry 0: offset=0, code_size=8, cb1_data_size=4, hash=0
        guest_toc.extend_from_slice(&0u32.to_le_bytes());
        guest_toc.extend_from_slice(&8u32.to_le_bytes());
        guest_toc.extend_from_slice(&4u32.to_le_bytes());
        guest_toc.extend_from_slice(&0u32.to_le_bytes());
        fs::write(dir.join("guest.toc"), &guest_toc).unwrap();

        // shared.data: CompressionAlgorithm::None + raw_section
        let mut shared_data = Vec::with_capacity(1 + raw_section.len());
        shared_data.push(CompressionAlgorithm::None as u8);
        shared_data.extend_from_slice(raw_section);
        fs::write(dir.join("shared.data"), &shared_data).unwrap();

        let mut shared_toc = Vec::new();
        shared_toc.extend_from_slice(&TOCS_MAGIC.to_le_bytes());
        shared_toc.extend_from_slice(&FILE_FORMAT_VERSION_PACKED.to_le_bytes());
        shared_toc.extend_from_slice(&CODEGEN_VERSION.to_le_bytes());
        shared_toc.extend_from_slice(&0u32.to_le_bytes());
        shared_toc.extend_from_slice(&1234u64.to_le_bytes());
        shared_toc.extend_from_slice(&0u64.to_le_bytes());
        shared_toc.extend_from_slice(&0u64.to_le_bytes()); // offset 0
        fs::write(dir.join("shared.toc"), &shared_toc).unwrap();
    }

    fn build_valid_graphics_section() -> Vec<u8> {
        let mut raw = Vec::new();
        {
            let mut w = BinarySerializer::new_writer(&mut raw);
            // stages_bit_mask = 0x2 (vertex stage 1), guest_code_index = 0
            w.write_pod(&2u32).unwrap();
            w.write_pod(&0i32).unwrap();
            let gs = GpuChannelGraphicsState::default();
            let spec = ShaderSpecializationState::new_graphics(&gs, None, None);
            spec.write(&mut w).unwrap();
        }
        raw
    }

    #[test]
    fn validates_genuine_disk_cache_host_storage_output() {
        let dir = unique_dir("genuine_roundtrip");
        let mut storage = DiskCacheHostStorage::new(Some(dir.clone()));
        let caps = Capabilities {
            api: TargetApi::Vulkan,
            vendor_name: "NVIDIA".to_owned(),
            ..Capabilities::default()
        };

        let compute_spec =
            ShaderSpecializationState::new_compute(&GpuChannelComputeState::default());
        let compute_stage = CachedShaderStage::new(
            Some(ryujinx_graphics_shader::program::ShaderProgramInfo::default()),
            Some(vec![0u8; 16]),
            Some(vec![1u8; 4]),
        );
        let compute_prog = CachedShaderProgram::new(
            std::sync::Arc::new(crate::null_renderer::NullProgram),
            compute_spec,
            vec![Some(compute_stage)],
        );
        storage
            .add_shader(&compute_prog, b"spv_compute", &caps, None)
            .expect("write compute shader");

        let sample_pipeline_state = ProgramPipelineState {
            samples_count: 1,
            attachment_enable: [true, false, false, false, false, false, false, false],
            attachment_formats: [Format::R8G8B8A8Unorm; 8],
            depth_stencil_enable: true,
            depth_stencil_format: Format::D32Float,
            logic_op_enable: false,
            logic_op: LogicalOp::Copy,
            blend_descriptors: [BlendDescriptor {
                enable: false,
                blend_constant: ColorF::new(0.0, 0.0, 0.0, 0.0),
                color_op: BlendOp::Add,
                color_src_factor: BlendFactor::One,
                color_dst_factor: BlendFactor::Zero,
                alpha_op: BlendOp::Add,
                alpha_src_factor: BlendFactor::One,
                alpha_dst_factor: BlendFactor::Zero,
            }; 8],
            color_write_mask: [0xF; 8],
            vertex_attrib_count: 1,
            vertex_attribs: [VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32A32Float,
            }; 32],
            vertex_buffer_count: 1,
            vertex_buffers: [BufferPipelineDescriptor {
                enable: true,
                stride: 16,
                divisor: 0,
            }; 32],
            depth_test: DepthTestDescriptor {
                test_enable: true,
                write_enable: true,
                func: CompareOp::Less,
            },
            stencil_test: StencilTestDescriptor {
                test_enable: false,
                front_func: CompareOp::Always,
                front_s_fail: StencilOp::Keep,
                front_dp_pass: StencilOp::Keep,
                front_dp_fail: StencilOp::Keep,
                front_func_ref: 0,
                front_func_mask: 0xFF,
                front_mask: 0xFF,
                back_func: CompareOp::Always,
                back_s_fail: StencilOp::Keep,
                back_dp_pass: StencilOp::Keep,
                back_dp_fail: StencilOp::Keep,
                back_func_ref: 0,
                back_func_mask: 0xFF,
                back_mask: 0xFF,
            },
            front_face: FrontFace::CounterClockwise,
            cull_mode: Face::Back,
            cull_enable: true,
            bias_enable: PolygonModeMask::empty(),
            line_width: 1.0,
            depth_clamp_enable: false,
            rasterizer_discard: false,
            topology: PrimitiveTopology::Triangles,
            primitive_restart_enable: false,
            patch_control_points: 0,
            depth_mode: DepthMode::ZeroToOne,
        };
        let gfx_spec = ShaderSpecializationState::new_graphics(
            &GpuChannelGraphicsState::default(),
            Some(sample_pipeline_state),
            None,
        );
        let mut stages: Vec<Option<CachedShaderStage>> = (0..6).map(|_| None).collect();
        stages[1] = Some(CachedShaderStage::new(
            None,
            Some(vec![2u8; 16]),
            Some(Vec::new()),
        ));
        let gfx_prog = CachedShaderProgram::new(
            std::sync::Arc::new(crate::null_renderer::NullProgram),
            gfx_spec,
            stages,
        );
        storage
            .add_shader(&gfx_prog, b"spv_gfx", &caps, None)
            .expect("write graphics shader");

        let count = validate_portable_cache_bodies(&dir).expect("valid cache must pass");
        assert_eq!(count, 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_invalid_bool_and_enum_discriminants_in_shared_data() {
        let dir = unique_dir("bad_bool_enum");
        let valid = build_valid_graphics_section();
        write_valid_single_guest_and_shared(&dir, &valid);
        assert_eq!(validate_portable_cache_bodies(&dir).unwrap(), 1);

        // 1. Corrupt `early_z_force` bool to 0x02 inside GFXS payload.
        let mut bad_bool = valid.clone();
        // Offset in raw section: 4 (mask) + 4 (guest idx) + 4 (queried_bits) + 1 (compute)
        // + 4 (GFXS magic) + 4 (size) = 21.
        let gfxs_payload_start = 21;
        bad_bool
            [gfxs_payload_start + core::mem::offset_of!(GpuChannelGraphicsState, early_z_force)] =
            2;
        write_valid_single_guest_and_shared(&dir, &bad_bool);
        assert!(validate_portable_cache_bodies(&dir).is_err());

        // 2. Corrupt `topology` PrimitiveTopology enum to invalid discriminant 99.
        let mut bad_topo = valid.clone();
        bad_topo[gfxs_payload_start + core::mem::offset_of!(GpuChannelGraphicsState, topology)] =
            99;
        write_valid_single_guest_and_shared(&dir, &bad_topo);
        assert!(validate_portable_cache_bodies(&dir).is_err());

        // 3. Corrupt `alpha_test_compare` CompareOp enum to invalid discriminant 0.
        let mut bad_cmp = valid;
        let cmp_off =
            gfxs_payload_start + core::mem::offset_of!(GpuChannelGraphicsState, alpha_test_compare);
        bad_cmp[cmp_off..cmp_off + 4].copy_from_slice(&0u32.to_le_bytes());
        write_valid_single_guest_and_shared(&dir, &bad_cmp);
        assert!(validate_portable_cache_bodies(&dir).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_huge_guest_allocation_sizes_and_negative_guest_index() {
        let dir = unique_dir("huge_alloc");
        let valid = build_valid_graphics_section();
        write_valid_single_guest_and_shared(&dir, &valid);

        // Patch guest.toc entry 0 code_size to 0xFFFF_FFFF (4 GiB allocation bomb).
        let mut guest_toc = fs::read(dir.join("guest.toc")).unwrap();
        guest_toc[36..40].copy_from_slice(&u32::MAX.to_le_bytes());
        fs::write(dir.join("guest.toc"), &guest_toc).unwrap();
        assert!(validate_portable_cache_bodies(&dir).is_err());

        // Restore valid guest.toc, then corrupt shared.data guest_code_index to -1.
        write_valid_single_guest_and_shared(&dir, &valid);
        let mut bad_idx = valid;
        bad_idx[4..8].copy_from_slice(&(-1i32).to_le_bytes());
        write_valid_single_guest_and_shared(&dir, &bad_idx);
        assert!(validate_portable_cache_bodies(&dir).is_err());

        // Restore valid guest.toc and test out-of-range constant_buffer_use_per_stage bit 7.
        let mut bad_cb_mask = Vec::new();
        {
            let mut w = BinarySerializer::new_writer(&mut bad_cb_mask);
            w.write_pod(&0u32).unwrap(); // compute
            w.write_pod(&0i32).unwrap();
            w.write_pod(&0u32).unwrap(); // queried_bits
            w.write_pod(&1u8).unwrap(); // compute = true
            w.write_with_magic_and_size(&GpuChannelComputeState::default(), COMS_MAGIC)
                .unwrap();
            w.write_pod(&0x80u8).unwrap(); // invalid bit 7 (> 4)
        }
        write_valid_single_guest_and_shared(&dir, &bad_cb_mask);
        assert!(validate_portable_cache_bodies(&dir).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_compressed_section_exceeding_uncompressed_limit() {
        let dir = unique_dir("compressed_bomb");
        let valid = build_valid_graphics_section();
        write_valid_single_guest_and_shared(&dir, &valid);

        // Deflate-compress a large payload of zeroes into shared.data and run with a tiny cap.
        let mut compressed = vec![CompressionAlgorithm::Deflate as u8];
        {
            let mut enc =
                flate2::write::DeflateEncoder::new(&mut compressed, flate2::Compression::fast());
            enc.write_all(&valid).unwrap();
            enc.finish().unwrap();
        }
        fs::write(dir.join("shared.data"), &compressed).unwrap();

        // Cap below `valid.len()` must fail cleanly.
        assert!(validate_portable_cache_bodies_with_limits(&dir, 16, 1024).is_err());
        // Generous cap must succeed.
        assert_eq!(
            validate_portable_cache_bodies_with_limits(&dir, 64 * 1024, 64 * 1024).unwrap(),
            1
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
