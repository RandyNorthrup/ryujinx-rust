// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! On-disk shader cache storage for host code.
//!
//! Stores compiled shader binaries and metadata in a file-based cache
//! structure. Each program's guest code and specialization state is kept in
//! a shared file pair (shared.toc + shared.data), while host-compiled
//! binaries are stored per-API/vendor.

use std::fs::{self, File};
use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ryujinx_graphics_gal::types::{Capabilities, TargetApi};
use ryujinx_graphics_shader::descriptors::{BufferDescriptor, TextureDescriptor};
use ryujinx_graphics_shader::enums::{
    BufferUsageFlags, SamplerType, ShaderStage, TextureFormat, TextureUsageFlags,
};
use ryujinx_graphics_shader::program::ShaderProgramInfo;
use ryujinx_graphics_shader::translation::handle_expr::HandleExpr;

use crate::shader::disk_cache::{
    BinarySerializer, DiskCacheGuestStorage, DiskCacheLoadError, DiskCacheLoadResult,
    DiskCacheOutputStreams, GuestCodeAndCbData, get_compression_algorithm, open_file,
};
use crate::shader::{CachedShaderProgram, CachedShaderStage, ShaderSpecializationState};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const TOCG_MAGIC: u32 = u32::from_le_bytes(*b"TOCG");
const TOCS_MAGIC: u32 = u32::from_le_bytes(*b"TOCS");
const TOCH_MAGIC: u32 = u32::from_le_bytes(*b"TOCH");
const SHDI_MAGIC: u32 = u32::from_le_bytes(*b"SHDI");
const BUFD_MAGIC: u32 = u32::from_le_bytes(*b"BUFD");
const TEXD_MAGIC: u32 = u32::from_le_bytes(*b"TEXD");
const HEXP_MAGIC: u32 = u32::from_le_bytes(*b"HEXP");

const FILE_FORMAT_VERSION_MAJOR: u16 = 1;
const FILE_FORMAT_VERSION_MINOR: u16 = 3;
/// Packed current shader disk cache binary format version (`(major << 16) | minor`).
pub const FILE_FORMAT_VERSION_PACKED: u32 =
    ((FILE_FORMAT_VERSION_MAJOR as u32) << 16) | FILE_FORMAT_VERSION_MINOR as u32;
/// Oldest minor version with the current layout of the shared files. Only the host files
/// changed since, and those are generated again for a different version.
const SHARED_FORMAT_VERSION_MINOR_MIN: u16 = 2;
/// Shader codegen version; changing this invalidates cached host SPIR-V & PSOs.
pub const CODEGEN_VERSION: u32 = 7395;

const GUEST_TOC_FILE_NAME: &str = "guest.toc";
const GUEST_DATA_FILE_NAME: &str = "guest.data";
const SHARED_TOC_FILE_NAME: &str = "shared.toc";
const SHARED_DATA_FILE_NAME: &str = "shared.data";
const TOC_HEADER_BYTES: usize = core::mem::size_of::<TocHeader>();
const OFFSET_AND_SIZE_BYTES: usize = core::mem::size_of::<OffsetAndSize>();

// ---------------------------------------------------------------------------
// Serialization structs -- #[repr(C)] for stable binary layout
// ---------------------------------------------------------------------------

/// TOC (Table of Contents) file header.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct TocHeader {
    magic: u32,
    format_version: u32,
    /// `CODEGEN_VERSION` in the shared TOC, `host_codegen_caps` in the host one.
    codegen_version: u32,
    padding: u32,
    timestamp: u64,
    reserved: u64,
}

/// Offset and size pair for data entries.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct OffsetAndSize {
    offset: u64,
    uncompressed_size: u32,
    compressed_size: u32,
}

/// Per-program data entry.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct DataEntry {
    stages_bit_mask: u32,
}

/// Per-stage data entry.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct DataEntryPerStage {
    guest_code_index: i32,
}

/// Per-stage shader information, for serialization.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct DataShaderInfo {
    c_buffers_count: u16,
    s_buffers_count: u16,
    textures_count: u16,
    images_count: u16,
    stage: u8,
    geometry_vertices_per_primitive: u8,
    geometry_max_output_vertices: u16,
    threads_per_input_primitive: u16,
    uses_frag_coord: u8,
    uses_instance_id: u8,
    uses_rt_layer: u8,
    clip_distances_written: u8,
    fragment_output_map: i32,
    uses_draw_parameters: u8,
    uses_global_bda: u8,
    uses_hmma: u8,
    uses_global_bda_write: u8,
    handle_exprs_count: u16,
    _padding: [u8; 2],
}

/// Buffer descriptor in serialization format.
#[repr(C)]
#[derive(Clone, Copy)]
struct DataBufferDescriptor {
    set: i32,
    binding: i32,
    slot: u8,
    sb_cb_slot: u8,
    sb_cb_offset: u16,
    flags: u8,
    _padding: [u8; 3],
}

/// Texture descriptor in serialization format.
#[repr(C)]
#[derive(Clone, Copy)]
struct DataTextureDescriptor {
    set: i32,
    binding: i32,
    sampler_type: u32,
    format: u8,
    _pad0: [u8; 3],
    cbuf_slot: i32,
    handle_index: i32,
    array_length: i32,
    separate: u8,
    flags: u8,
    _pad1: [u8; 2],
}

/// Header of a computed texture handle, in serialization format. The words of the
/// expression follow.
#[repr(C)]
#[derive(Clone, Copy)]
struct DataHandleExpr {
    index: u16,
    words_count: u16,
}

impl From<&BufferDescriptor> for DataBufferDescriptor {
    fn from(d: &BufferDescriptor) -> Self {
        Self {
            set: d.set,
            binding: d.binding,
            slot: d.slot,
            sb_cb_slot: d.sb_cb_slot,
            sb_cb_offset: d.sb_cb_offset,
            flags: d.flags.bits(),
            _padding: [0; 3],
        }
    }
}

impl From<DataBufferDescriptor> for BufferDescriptor {
    fn from(d: DataBufferDescriptor) -> Self {
        Self {
            set: d.set,
            binding: d.binding,
            slot: d.slot,
            sb_cb_slot: d.sb_cb_slot,
            sb_cb_offset: d.sb_cb_offset,
            flags: BufferUsageFlags::from_bits_truncate(d.flags),
        }
    }
}

impl From<&TextureDescriptor> for DataTextureDescriptor {
    fn from(d: &TextureDescriptor) -> Self {
        Self {
            set: d.set,
            binding: d.binding,
            sampler_type: d.sampler_type.bits(),
            format: d.format as u8,
            _pad0: [0; 3],
            cbuf_slot: d.cbuf_slot,
            handle_index: d.handle_index,
            array_length: d.array_length,
            separate: u8::from(d.separate),
            flags: d.flags.bits(),
            _pad1: [0; 2],
        }
    }
}

impl From<DataTextureDescriptor> for TextureDescriptor {
    fn from(d: DataTextureDescriptor) -> Self {
        Self {
            set: d.set,
            binding: d.binding,
            sampler_type: SamplerType::from_bits(d.sampler_type),
            // Safety: TextureFormat is repr(u8), unknown values handled by Default.
            format: if d.format <= TextureFormat::R11G11B10Float as u8 {
                unsafe { core::mem::transmute::<u8, TextureFormat>(d.format) }
            } else {
                TextureFormat::default()
            },
            cbuf_slot: d.cbuf_slot,
            handle_index: d.handle_index,
            array_length: d.array_length,
            separate: d.separate != 0,
            flags: TextureUsageFlags::from_bits_truncate(d.flags),
            // Stored separately.
            handle_expr: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Parsed entry returned by load_shared_entries
// ---------------------------------------------------------------------------

/// A single program entry loaded from the shared disk cache.
pub struct SharedCacheEntry {
    /// Guest shader code and CB1 data for each stage.
    /// For compute: length 1. For graphics: length `SHADER_STAGES + 1`.
    pub guest_shaders: Vec<Option<GuestCodeAndCbData>>,
    /// Specialization state recorded at original compilation time.
    pub specialization_state: ShaderSpecializationState,
    /// Index of this program in the cache.
    pub program_index: usize,
    /// Whether this is a compute shader.
    pub is_compute: bool,
}

/// Host code entry loaded from the per-API/vendor cache.
pub struct HostCacheEntry {
    /// Compiled host binary.
    pub host_code: Vec<u8>,
    /// Per-stage shader program info, rebuilt from the cache.
    pub shaders: Vec<Option<CachedShaderStage>>,
}

/// Lightweight header-only summary of a title's on-disk shader cache files.
///
/// Inspects only the fixed 32-byte TOC headers and file lengths without
/// decompressing any shader payloads.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiskCacheHeaderSummary {
    /// Whether both `guest.toc` and `guest.data` exist.
    pub has_guest_files: bool,
    /// Whether both `shared.toc` and `shared.data` exist.
    pub has_shared_files: bool,
    /// Whether `guest.toc` begins with the valid `TOCG` magic header.
    pub guest_magic_valid: bool,
    /// Whether `shared.toc` begins with the valid `TOCS` magic header.
    pub shared_magic_valid: bool,
    /// Packed format version from `shared.toc` (`0` if absent or invalid).
    pub shared_format_version: u32,
    /// Translator codegen version from `shared.toc` (`0` if absent or invalid).
    pub shared_codegen_version: u32,
    /// Timestamp from `shared.toc` (`0` if absent or invalid).
    pub shared_timestamp: u64,
    /// Number of programs indexed in `shared.toc`.
    pub shared_program_count: usize,
    /// Whether both `<host_name>.toc` and `<host_name>.data` exist.
    pub host_files_present: bool,
    /// Whether `<host_name>.toc` begins with the valid `TOCH` magic header.
    pub host_magic_valid: bool,
    /// Packed format version from `<host_name>.toc` (`0` if absent or invalid).
    pub host_format_version: u32,
    /// Packed host codegen capability bits from `<host_name>.toc` (`0` if absent or invalid).
    pub host_codegen_caps: u32,
    /// Timestamp from `<host_name>.toc` (`0` if absent or invalid).
    pub host_timestamp: u64,
    /// Number of host binary entries indexed in `<host_name>.toc`.
    pub host_entry_count: usize,
}

/// Safely reads a 32-byte TOC header and total file length from `path`.
fn read_toc_header_and_len(path: &Path) -> Option<(TocHeader, u64)> {
    let mut file = File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    if len < TOC_HEADER_BYTES as u64 {
        return None;
    }
    let mut raw = [0u8; 32];
    file.read_exact(&mut raw).ok()?;
    let header = TocHeader {
        magic: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
        format_version: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
        codegen_version: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
        padding: u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
        timestamp: u64::from_le_bytes([
            raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
        ]),
        reserved: u64::from_le_bytes([
            raw[24], raw[25], raw[26], raw[27], raw[28], raw[29], raw[30], raw[31],
        ]),
    };
    Some((header, len))
}

// ---------------------------------------------------------------------------
// DiskCacheHostStorage
// ---------------------------------------------------------------------------

/// On-disk shader cache storage for host code.
///
/// Manages the shared (guest + specialization) and host (compiled binary)
/// cache files on disk.
pub struct DiskCacheHostStorage {
    base_path: Option<PathBuf>,
    guest_storage: DiskCacheGuestStorage,
}

impl DiskCacheHostStorage {
    /// Creates a new disk cache host storage.
    ///
    /// If `base_path` is `None`, the cache is disabled and all operations
    /// are no-ops.
    #[must_use]
    pub fn new(base_path: Option<PathBuf>) -> Self {
        let guest = if let Some(ref p) = base_path {
            fs::create_dir_all(p).ok();
            DiskCacheGuestStorage::new(p)
        } else {
            DiskCacheGuestStorage::new("")
        };

        Self {
            base_path,
            guest_storage: guest,
        }
    }

    /// Returns whether the cache is enabled.
    #[must_use]
    pub const fn cache_enabled(&self) -> bool {
        self.base_path.is_some()
    }

    /// Returns the number of host programs in the cache.
    #[must_use]
    pub fn get_program_count(&self) -> usize {
        let Some(ref base) = self.base_path else {
            return 0;
        };

        let toc_path = base.join(SHARED_TOC_FILE_NAME);
        let meta = match fs::metadata(&toc_path) {
            Ok(m) => m,
            Err(_) => return 0,
        };

        let header_size = core::mem::size_of::<TocHeader>() as u64;
        if meta.len() <= header_size {
            return 0;
        }

        ((meta.len() - header_size) / core::mem::size_of::<u64>() as u64) as usize
    }

    /// Checks whether a disk cache exists for the current application.
    #[must_use]
    pub fn cache_exists(&self) -> bool {
        let Some(ref base) = self.base_path else {
            return false;
        };

        base.join(SHARED_TOC_FILE_NAME).exists()
            && base.join(SHARED_DATA_FILE_NAME).exists()
            && self.guest_storage.toc_file_exists()
            && self.guest_storage.data_file_exists()
    }

    /// Gets the host cache file name stem for the given capabilities.
    #[must_use]
    pub fn get_host_file_name(capabilities: &Capabilities) -> String {
        let api_name = match capabilities.api {
            TargetApi::OpenGl => "opengl",
            TargetApi::Vulkan => "vulkan",
        };
        let vendor = Self::remove_invalid_characters(&capabilities.vendor_name.to_lowercase());
        format!("{api_name}_{vendor}")
    }

    /// Reads only the 32-byte TOC headers and entry counts in `base_path` without
    /// decompressing shader payloads.
    #[must_use]
    pub fn inspect_headers(
        base_path: &Path,
        capabilities: Option<&Capabilities>,
    ) -> DiskCacheHeaderSummary {
        let host_stem = capabilities.map(Self::get_host_file_name);
        Self::inspect_headers_for_host_stem(base_path, host_stem.as_deref())
    }

    /// Reads only the 32-byte TOC headers and entry counts in `base_path` for an
    /// optional precomputed `host_file_stem` (from [`Self::get_host_file_name`]).
    #[must_use]
    pub fn inspect_headers_for_host_stem(
        base_path: &Path,
        host_file_stem: Option<&str>,
    ) -> DiskCacheHeaderSummary {
        let mut summary = DiskCacheHeaderSummary::default();

        let guest_toc = base_path.join(GUEST_TOC_FILE_NAME);
        let guest_data = base_path.join(GUEST_DATA_FILE_NAME);
        summary.has_guest_files = guest_toc.is_file() && guest_data.is_file();
        if summary.has_guest_files {
            if let Some((hdr, _)) = read_toc_header_and_len(&guest_toc) {
                summary.guest_magic_valid = hdr.magic == TOCG_MAGIC;
            }
        }

        let shared_toc = base_path.join(SHARED_TOC_FILE_NAME);
        let shared_data = base_path.join(SHARED_DATA_FILE_NAME);
        summary.has_shared_files = shared_toc.is_file() && shared_data.is_file();
        if summary.has_shared_files {
            if let Some((hdr, len)) = read_toc_header_and_len(&shared_toc) {
                if hdr.magic == TOCS_MAGIC {
                    summary.shared_magic_valid = true;
                    summary.shared_format_version = hdr.format_version;
                    summary.shared_codegen_version = hdr.codegen_version;
                    summary.shared_timestamp = hdr.timestamp;
                    summary.shared_program_count = ((len - TOC_HEADER_BYTES as u64)
                        / core::mem::size_of::<u64>() as u64)
                        as usize;
                }
            }
        }

        if let Some(stem) = host_file_stem {
            let host_toc = base_path.join(format!("{stem}.toc"));
            let host_data = base_path.join(format!("{stem}.data"));
            summary.host_files_present = host_toc.is_file() && host_data.is_file();
            if summary.host_files_present {
                if let Some((hdr, len)) = read_toc_header_and_len(&host_toc) {
                    if hdr.magic == TOCH_MAGIC {
                        summary.host_magic_valid = true;
                        summary.host_format_version = hdr.format_version;
                        summary.host_codegen_caps = hdr.codegen_version;
                        summary.host_timestamp = hdr.timestamp;
                        summary.host_entry_count = ((len - TOC_HEADER_BYTES as u64)
                            / OFFSET_AND_SIZE_BYTES as u64)
                            as usize;
                    }
                }
            }
        }

        summary
    }

    /// Gets output streams for batch writing.
    ///
    /// # Errors
    /// Returns error if files cannot be opened.
    pub fn get_output_streams(
        &self,
        capabilities: &Capabilities,
    ) -> Result<DiskCacheOutputStreams, DiskCacheLoadError> {
        let base = self.require_base_path()?;
        let host_name = Self::get_host_file_name(capabilities);

        let toc = open_file(base, SHARED_TOC_FILE_NAME, true)?;
        let data = open_file(base, SHARED_DATA_FILE_NAME, true)?;
        let host_toc = open_file(base, &format!("{host_name}.toc"), true)?;
        let host_data = open_file(base, &format!("{host_name}.data"), true)?;

        Ok(DiskCacheOutputStreams::new(toc, data, host_toc, host_data))
    }

    /// Loads all shared entries from the cache.
    ///
    /// Returns the codegen version match flag and all parsed program entries.
    /// Does NOT load host code -- call [`read_host_code`](Self::read_host_code)
    /// separately for each entry if host code is needed.
    ///
    /// # Errors
    /// Returns error on corrupted or incompatible cache files.
    pub fn load_shared_entries(
        &mut self,
    ) -> Result<(bool, Vec<SharedCacheEntry>), DiskCacheLoadError> {
        if !self.cache_exists() {
            return Ok((false, Vec::new()));
        }

        let base = self.base_path.as_ref().unwrap();

        let mut toc_file = open_file(base, SHARED_TOC_FILE_NAME, false)?;
        let mut data_file = open_file(base, SHARED_DATA_FILE_NAME, false)?;

        let mut guest_toc = self.guest_storage.open_toc_file_stream()?;
        let mut guest_data = self.guest_storage.open_data_file_stream()?;

        let mut toc_reader = BinarySerializer::new_reader(&mut toc_file);

        let header: TocHeader = toc_reader
            .try_read_pod()?
            .ok_or(DiskCacheLoadResult::FileCorruptedGeneric)?;

        if header.magic != TOCS_MAGIC {
            return Err(DiskCacheLoadResult::FileCorruptedGeneric.into());
        }

        if !is_compatible_shared_version(header.format_version) {
            return Err(DiskCacheLoadResult::IncompatibleVersion.into());
        }

        // The host files are from the same version as the shared ones. The programs can
        // still be compiled again for an older one.
        let codegen_matches = header.format_version == FILE_FORMAT_VERSION_PACKED
            && header.codegen_version == CODEGEN_VERSION;
        let toc_len = toc_file.metadata().map_or(0, |m| m.len());

        let mut entries = Vec::new();
        let mut program_index = 0usize;

        loop {
            let pos = toc_file.stream_position().unwrap_or(toc_len);
            if pos >= toc_len {
                break;
            }

            let mut toc_reader = BinarySerializer::new_reader(&mut toc_file);
            let data_offset: u64 = toc_reader.read_pod()?;

            let data_len = data_file.metadata().map_or(0, |m| m.len());
            if data_offset >= data_len {
                return Err(DiskCacheLoadResult::FileCorruptedGeneric.into());
            }

            data_file.seek(SeekFrom::Start(data_offset))?;

            // Read compressed section directly (C# BeginCompression wire format:
            // 1-byte CompressionAlgorithm tag + compressed stream, no length prefix).
            let (is_compute, num_slots, stage_guest_indices, spec_state) =
                BinarySerializer::read_compressed_section(&mut data_file, |section_reader| {
                    let entry: DataEntry = section_reader.read_pod()?;
                    let stages_bit_mask_raw = entry.stages_bit_mask;

                    if (stages_bit_mask_raw & !0x3F) != 0 {
                        return Err(DiskCacheLoadResult::FileCorruptedGeneric.into());
                    }

                    let is_compute = stages_bit_mask_raw == 0;
                    let mut stages_bit_mask = if is_compute {
                        1u32
                    } else {
                        stages_bit_mask_raw
                    };

                    let num_slots = if is_compute {
                        1
                    } else {
                        crate::constants::SHADER_STAGES + 1
                    };
                    let mut stage_guest_indices = Vec::new();

                    while stages_bit_mask != 0 {
                        let stage_index = stages_bit_mask.trailing_zeros() as usize;
                        let stage_entry: DataEntryPerStage = section_reader.read_pod()?;
                        stage_guest_indices.push((stage_index, stage_entry.guest_code_index));
                        stages_bit_mask &= !(1u32 << stage_index);
                    }

                    let spec_state = ShaderSpecializationState::read(section_reader)?;
                    Ok((is_compute, num_slots, stage_guest_indices, spec_state))
                })?;

            let mut guest_shaders: Vec<Option<GuestCodeAndCbData>> = vec![None; num_slots];
            for (stage_index, guest_code_index) in stage_guest_indices {
                let guest = self.guest_storage.load_shader(
                    &mut guest_toc,
                    &mut guest_data,
                    guest_code_index as usize,
                )?;
                if stage_index < guest_shaders.len() {
                    guest_shaders[stage_index] = Some(guest);
                }
            }

            entries.push(SharedCacheEntry {
                guest_shaders,
                specialization_state: spec_state,
                program_index,
                is_compute,
            });

            program_index += 1;
        }

        self.guest_storage.clear_memory_cache();

        Ok((codegen_matches, entries))
    }

    /// Reads host code for a specific program from the host cache.
    ///
    /// Returns `None` if host cache files do not exist or are from another version or
    /// for other host capabilities, timestamp is stale, or the entry is not present.
    ///
    /// # Parameters
    /// - `capabilities`: Host GPU capabilities, which the host code has to match.
    /// - `guest_shaders`: Guest shader slots from the shared entry.
    /// - `program_index`: Program index in the cache.
    /// - `expected_timestamp`: Timestamp from the shared TOC. Host cache must
    ///   be at least as recent.
    /// - `host_toc_file`: Optional persistent file handle (lazy-opened).
    /// - `host_data_file`: Optional persistent file handle (lazy-opened).
    pub fn read_host_code(
        &self,
        capabilities: &Capabilities,
        guest_shaders: &[Option<GuestCodeAndCbData>],
        program_index: usize,
        expected_timestamp: u64,
        host_toc_file: &mut Option<File>,
        host_data_file: &mut Option<File>,
    ) -> Result<Option<HostCacheEntry>, DiskCacheLoadError> {
        let base = self.require_base_path()?;
        let host_name = Self::get_host_file_name(capabilities);

        // Lazy-open host cache files.
        if host_toc_file.is_none() && host_data_file.is_none() {
            let toc_path = base.join(format!("{host_name}.toc"));
            let data_path = base.join(format!("{host_name}.data"));

            if !toc_path.exists() || !data_path.exists() {
                return Ok(None);
            }

            let mut toc = open_file(base, &format!("{host_name}.toc"), false)?;

            let mut toc_reader = BinarySerializer::new_reader(&mut toc);
            let Some(header) = toc_reader.try_read_pod::<TocHeader>()? else {
                return Ok(None);
            };

            if header.magic != TOCH_MAGIC
                || header.format_version != FILE_FORMAT_VERSION_PACKED
                || header.codegen_version != host_codegen_caps(capabilities)
                || header.timestamp < expected_timestamp
            {
                return Ok(None);
            }

            let data = open_file(base, &format!("{host_name}.data"), false)?;

            *host_toc_file = Some(toc);
            *host_data_file = Some(data);
        }

        let toc = host_toc_file.as_mut().unwrap();
        let data = host_data_file.as_mut().unwrap();

        let toc_header_size = core::mem::size_of::<TocHeader>();
        let oas_size = core::mem::size_of::<OffsetAndSize>();
        let offset = toc_header_size + program_index * oas_size;

        let toc_len = toc.metadata().map_or(0, |m| m.len()) as usize;
        if offset + oas_size > toc_len {
            return Ok(None);
        }

        let data_len = data.metadata().map_or(0, |m| m.len());

        toc.seek(SeekFrom::Start(offset as u64))?;
        let mut toc_reader = BinarySerializer::new_reader(&mut *toc);
        let oas: OffsetAndSize = toc_reader.read_pod()?;

        if oas.offset >= data_len {
            return Err(DiskCacheLoadResult::FileCorruptedGeneric.into());
        }

        // Read compressed host code.
        data.seek(SeekFrom::Start(oas.offset))?;
        let mut host_code = vec![0u8; oas.uncompressed_size as usize];
        BinarySerializer::read_compressed(&mut *data, &mut host_code)?;

        // Read per-stage shader program info (C# BeginCompression section directly after host code).
        data.seek(SeekFrom::Start(oas.offset + u64::from(oas.compressed_size)))?;
        let shaders = BinarySerializer::read_compressed_section(&mut *data, |info_reader| {
            let mut shaders: Vec<Option<CachedShaderStage>> =
                (0..guest_shaders.len()).map(|_| None).collect();

            for (index, guest) in guest_shaders.iter().enumerate() {
                let Some(g) = guest else { continue };

                let info = if index != 0 || guest_shaders.len() == 1 {
                    Some(read_shader_program_info(info_reader)?)
                } else {
                    None
                };

                shaders[index] = Some(CachedShaderStage::new_shared(
                    info,
                    Some(Arc::clone(&g.code)),
                    Some(g.cb1_data.clone()),
                ));
            }
            Ok(shaders)
        })?;

        Ok(Some(HostCacheEntry { host_code, shaders }))
    }

    /// Adds a shader program to the cache.
    ///
    /// Writes the guest code, specialization state, and optionally the host
    /// compiled binary.
    ///
    /// # Errors
    /// Returns error on I/O failure.
    pub fn add_shader(
        &mut self,
        program: &CachedShaderProgram,
        host_code: &[u8],
        capabilities: &Capabilities,
        streams: Option<&mut DiskCacheOutputStreams>,
    ) -> Result<(), DiskCacheLoadError> {
        self.add_shader_with_cb1(program, None, host_code, capabilities, streams)
    }

    /// Adds a shader program to the cache, sourcing per-stage constant buffer 1
    /// data from `stage_cb1` when present (falling back to each stage's
    /// `cb1_data`). Allows long-lived [`CachedShaderProgram`]s to drop dead
    /// `cb1_data` while still supporting disk cache rebuilds during load.
    ///
    /// # Errors
    /// Returns error on I/O failure.
    pub fn add_shader_with_cb1(
        &mut self,
        program: &CachedShaderProgram,
        stage_cb1: Option<&[Option<Vec<u8>>]>,
        host_code: &[u8],
        capabilities: &Capabilities,
        mut streams: Option<&mut DiskCacheOutputStreams>,
    ) -> Result<(), DiskCacheLoadError> {
        let base = self.require_base_path()?.to_path_buf();

        let mut stages_bit_mask: u32 = 0;
        for (index, shader_opt) in program.shaders.iter().enumerate() {
            if let Some(shader) = shader_opt {
                if let Some(ref info) = shader.info {
                    if info.stage == ShaderStage::Compute {
                        continue;
                    }
                }
                stages_bit_mask |= 1u32 << index;
            }
        }

        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());

        // Build compressed section into buffer.
        let mut section_buf = Vec::new();
        {
            let mut sw = BinarySerializer::new_writer(Cursor::new(&mut section_buf));

            let entry = DataEntry { stages_bit_mask };
            sw.write_pod(&entry)?;

            for (index, shader_opt) in program.shaders.iter().enumerate() {
                let Some(shader) = shader_opt else { continue };

                let code = shader.code.as_deref().unwrap_or(&[]);
                let cb1 = stage_cb1
                    .and_then(|cb1s| cb1s.get(index))
                    .and_then(Option::as_deref)
                    .or(shader.cb1_data.as_deref())
                    .unwrap_or(&[]);
                let guest_index = self.guest_storage.add_shader(code, cb1)?;

                let stage_entry = DataEntryPerStage {
                    guest_code_index: guest_index as i32,
                };
                sw.write_pod(&stage_entry)?;
            }

            program.specialization_state.write(&mut sw)?;
        }

        // Write shared files (toc + data).
        {
            let (mut toc_owned, mut data_owned);
            let (toc_file, data_file) = if let Some(ref mut s) = streams {
                (&mut s.toc_file, &mut s.data_file)
            } else {
                toc_owned = open_file(&base, SHARED_TOC_FILE_NAME, true)?;
                data_owned = open_file(&base, SHARED_DATA_FILE_NAME, true)?;
                (&mut toc_owned, &mut data_owned)
            };

            if toc_file.metadata().map_or(0, |m| m.len()) == 0 {
                Self::create_toc(toc_file, TOCS_MAGIC, CODEGEN_VERSION, timestamp)?;
            }

            toc_file.seek(SeekFrom::End(0))?;
            data_file.seek(SeekFrom::End(0))?;

            let mut toc_writer = BinarySerializer::new_writer(&mut *toc_file);

            let data_offset = data_file.stream_position()?;
            toc_writer.write_pod(&data_offset)?;

            BinarySerializer::write_compressed(
                &mut *data_file,
                &section_buf,
                get_compression_algorithm(),
            )?;
        }

        if !host_code.is_empty() {
            self.write_host_code(
                capabilities,
                host_code,
                &program.shaders,
                streams,
                timestamp,
            )?;
        }

        Ok(())
    }

    /// Clears all content from the guest cache files.
    pub fn clear_guest_cache(&self) -> Result<(), DiskCacheLoadError> {
        self.guest_storage.clear_cache()
    }

    /// Clears all content from the shared cache files.
    pub fn clear_shared_cache(&self) -> Result<(), DiskCacheLoadError> {
        let base = self.require_base_path()?;

        let toc = open_file(base, SHARED_TOC_FILE_NAME, true)?;
        let data = open_file(base, SHARED_DATA_FILE_NAME, true)?;
        toc.set_len(0)?;
        data.set_len(0)?;
        Ok(())
    }

    /// Clears all content from the host cache files.
    pub fn clear_host_cache(&self, capabilities: &Capabilities) -> Result<(), DiskCacheLoadError> {
        let base = self.require_base_path()?;
        let host_name = Self::get_host_file_name(capabilities);

        let toc = open_file(base, &format!("{host_name}.toc"), true)?;
        let data = open_file(base, &format!("{host_name}.data"), true)?;
        toc.set_len(0)?;
        data.set_len(0)?;
        Ok(())
    }

    /// Returns the expected timestamp from the shared TOC header, or 0 if unavailable.
    #[must_use]
    pub fn get_shared_timestamp(&self) -> u64 {
        let Some(ref base) = self.base_path else {
            return 0;
        };

        let Ok(mut toc) = open_file(base, SHARED_TOC_FILE_NAME, false) else {
            return 0;
        };

        let mut reader = BinarySerializer::new_reader(&mut toc);
        let Ok(header) = reader.try_read_pod::<TocHeader>() else {
            return 0;
        };

        header.map_or(0, |h| h.timestamp)
    }

    // -------------------------------------------------------------------
    // Private helpers
    // -------------------------------------------------------------------

    /// Writes host binary code to the host cache.
    fn write_host_code(
        &self,
        capabilities: &Capabilities,
        host_code: &[u8],
        shaders: &[Option<CachedShaderStage>],
        streams: Option<&mut DiskCacheOutputStreams>,
        timestamp: u64,
    ) -> Result<(), DiskCacheLoadError> {
        let base = self.require_base_path()?;
        let host_name = Self::get_host_file_name(capabilities);

        let (mut toc_owned, mut data_owned);
        let (toc_file, data_file) = if let Some(s) = streams {
            (&mut s.host_toc_file, &mut s.host_data_file)
        } else {
            toc_owned = open_file(base, &format!("{host_name}.toc"), true)?;
            data_owned = open_file(base, &format!("{host_name}.data"), true)?;
            (&mut toc_owned, &mut data_owned)
        };

        if toc_file.metadata().map_or(0, |m| m.len()) == 0 {
            let codegen_caps = host_codegen_caps(capabilities);
            Self::create_toc(toc_file, TOCH_MAGIC, codegen_caps, timestamp)?;
        }

        toc_file.seek(SeekFrom::End(0))?;
        data_file.seek(SeekFrom::End(0))?;

        let data_start = data_file.stream_position()?;

        // Write compressed host code.
        BinarySerializer::write_compressed(data_file, host_code, get_compression_algorithm())?;

        let compressed_size = (data_file.stream_position()? - data_start) as u32;

        // Build compressed shader info section (matches read_host_code & C#:
        // index 0 is VertexA when shaders.len() > 1 and has no ShaderProgramInfo).
        let mut info_buf = Vec::new();
        {
            let mut sw = BinarySerializer::new_writer(Cursor::new(&mut info_buf));

            for (index, shader_opt) in shaders.iter().enumerate() {
                let Some(shader) = shader_opt else { continue };
                if index != 0 || shaders.len() == 1 {
                    write_shader_program_info(&mut sw, shader.info.as_ref())?;
                }
            }
        }

        BinarySerializer::write_compressed(data_file, &info_buf, get_compression_algorithm())?;

        // Write TOC entry.
        let oas = OffsetAndSize {
            offset: data_start,
            uncompressed_size: host_code.len() as u32,
            compressed_size,
        };
        let mut toc_writer = BinarySerializer::new_writer(toc_file);
        toc_writer.write_pod(&oas)?;

        Ok(())
    }

    /// Creates a TOC file header.
    fn create_toc(
        file: &mut File,
        magic: u32,
        codegen_version: u32,
        timestamp: u64,
    ) -> Result<(), DiskCacheLoadError> {
        let header = TocHeader {
            magic,
            format_version: FILE_FORMAT_VERSION_PACKED,
            codegen_version,
            padding: 0,
            timestamp,
            reserved: 0,
        };

        if file.metadata().map_or(0, |m| m.len()) > 0 {
            file.seek(SeekFrom::Start(0))?;
            file.set_len(0)?;
        }

        let mut writer = BinarySerializer::new_writer(file);
        writer.write_pod(&header)?;
        Ok(())
    }

    /// Removes invalid path characters and anything after the first space.
    fn remove_invalid_characters(name: &str) -> String {
        let name = match name.find(' ') {
            Some(idx) => &name[..idx],
            None => name,
        };
        name.chars()
            .filter(|c| c.is_alphanumeric() || *c == '-' || *c == '_' || *c == '.')
            .collect()
    }

    /// Returns base path or error if cache is disabled.
    fn require_base_path(&self) -> Result<&Path, DiskCacheLoadError> {
        self.base_path
            .as_deref()
            .ok_or_else(|| DiskCacheLoadError::from_result(DiskCacheLoadResult::NoAccess))
    }
}

/// Whether shared files with this format version can be read.
#[must_use]
pub const fn is_compatible_shared_version(format_version: u32) -> bool {
    let major = (format_version >> 16) as u16;
    let minor = format_version as u16;
    major == FILE_FORMAT_VERSION_MAJOR
        && minor >= SHARED_FORMAT_VERSION_MINOR_MIN
        && minor <= FILE_FORMAT_VERSION_MINOR
}

/// Packs the host capabilities that select between different generated code for the
/// same GPU. A driver update or an environment variable can change those, and host code
/// that was generated for others must not be used then.
#[must_use]
pub fn host_codegen_caps(capabilities: &Capabilities) -> u32 {
    let gather_bias_precision = capabilities.gather_bias_precision as u32 & 0xff;
    u32::from(capabilities.supports_demote_to_helper_invocation)
        | (u32::from(capabilities.supports_subgroup_quad) << 1)
        | (u32::from(capabilities.supports_shader_float16) << 2)
        | (u32::from(capabilities.supports_subgroup_arithmetic) << 3)
        | (gather_bias_precision << 8)
}

// ---------------------------------------------------------------------------
// ShaderProgramInfo serialization (standalone functions)
// ---------------------------------------------------------------------------

/// Reads a [`ShaderProgramInfo`] from the cache.
///
/// # Errors
/// Returns error on corrupted data or magic mismatch.
pub fn read_shader_program_info<R: Read>(
    reader: &mut BinarySerializer<R>,
) -> Result<ShaderProgramInfo, DiskCacheLoadError> {
    let data_info: DataShaderInfo = reader.read_with_magic_and_size(SHDI_MAGIC)?;

    let mut c_buffers = Vec::with_capacity(data_info.c_buffers_count as usize);
    let mut s_buffers = Vec::with_capacity(data_info.s_buffers_count as usize);
    let mut textures = Vec::with_capacity(data_info.textures_count as usize);
    let mut images = Vec::with_capacity(data_info.images_count as usize);

    for _ in 0..data_info.c_buffers_count {
        let raw: DataBufferDescriptor = reader.read_with_magic_and_size(BUFD_MAGIC)?;
        c_buffers.push(BufferDescriptor::from(raw));
    }

    for _ in 0..data_info.s_buffers_count {
        let raw: DataBufferDescriptor = reader.read_with_magic_and_size(BUFD_MAGIC)?;
        s_buffers.push(BufferDescriptor::from(raw));
    }

    for _ in 0..data_info.textures_count {
        let raw: DataTextureDescriptor = reader.read_with_magic_and_size(TEXD_MAGIC)?;
        textures.push(TextureDescriptor::from(raw));
    }

    for _ in 0..data_info.images_count {
        let raw: DataTextureDescriptor = reader.read_with_magic_and_size(TEXD_MAGIC)?;
        images.push(TextureDescriptor::from(raw));
    }

    let handle_exprs = (0..data_info.handle_exprs_count)
        .map(|_| read_handle_expr(reader))
        .collect::<Result<Vec<_>, _>>()?;
    for texture in &mut textures {
        if let Some(index) = texture.handle_expr_index() {
            let (_, expr) = handle_exprs
                .iter()
                .find(|(i, _)| i32::from(*i) == index)
                .ok_or(DiskCacheLoadResult::FileCorruptedGeneric)?;
            texture.handle_expr = Some(Arc::clone(expr));
        }
    }

    // Safety: ShaderStage is repr(u8) with known variants 0..=5.
    let stage = if data_info.stage <= ShaderStage::Fragment as u8 {
        unsafe { core::mem::transmute::<u8, ShaderStage>(data_info.stage) }
    } else {
        ShaderStage::Compute
    };

    Ok(ShaderProgramInfo {
        c_buffers,
        s_buffers,
        textures,
        images,
        stage,
        geometry_vertices_per_primitive: i32::from(data_info.geometry_vertices_per_primitive),
        geometry_max_output_vertices: i32::from(data_info.geometry_max_output_vertices),
        threads_per_input_primitive: i32::from(data_info.threads_per_input_primitive),
        uses_frag_coord: data_info.uses_frag_coord != 0,
        uses_instance_id: data_info.uses_instance_id != 0,
        uses_draw_parameters: data_info.uses_draw_parameters != 0,
        uses_rt_layer: data_info.uses_rt_layer != 0,
        clip_distances_written: data_info.clip_distances_written,
        fragment_output_map: data_info.fragment_output_map,
        uses_global_bda: data_info.uses_global_bda != 0,
        uses_global_bda_write: data_info.uses_global_bda_write != 0,
        uses_hmma: data_info.uses_hmma != 0,
    })
}

/// Reads how a texture handle is computed, and the index of the handle.
fn read_handle_expr<R: Read>(
    reader: &mut BinarySerializer<R>,
) -> Result<(u16, Arc<HandleExpr>), DiskCacheLoadError> {
    let header: DataHandleExpr = reader.read_with_magic_and_size(HEXP_MAGIC)?;
    let words = (0..header.words_count)
        .map(|_| reader.read_pod::<u32>())
        .collect::<Result<Vec<_>, _>>()?;
    let expr = HandleExpr::from_words(&words).ok_or(DiskCacheLoadResult::FileCorruptedGeneric)?;
    Ok((header.index, Arc::new(expr)))
}

/// Writes how the texture handle with index `index` is computed.
fn write_handle_expr<W: Write>(
    writer: &mut BinarySerializer<W>,
    index: u16,
    expr: &HandleExpr,
) -> Result<(), DiskCacheLoadError> {
    let words = expr.to_words();
    let header = DataHandleExpr {
        index,
        words_count: words.len() as u16,
    };
    writer.write_with_magic_and_size(&header, HEXP_MAGIC)?;
    for word in &words {
        writer.write_pod(word)?;
    }
    Ok(())
}

/// Writes a [`ShaderProgramInfo`] to the cache.
///
/// If `info` is `None`, this is a no-op.
///
/// # Errors
/// Returns error on I/O failure.
pub fn write_shader_program_info<W: Write>(
    writer: &mut BinarySerializer<W>,
    info: Option<&ShaderProgramInfo>,
) -> Result<(), DiskCacheLoadError> {
    let Some(info) = info else { return Ok(()) };

    // There is one texture for each of them.
    let handle_exprs: Vec<_> = info
        .textures
        .iter()
        .filter_map(|t| Some((t.handle_expr_index()? as u16, t.handle_expr.as_ref()?)))
        .collect();

    let data_info = DataShaderInfo {
        c_buffers_count: info.c_buffers.len() as u16,
        s_buffers_count: info.s_buffers.len() as u16,
        textures_count: info.textures.len() as u16,
        images_count: info.images.len() as u16,
        stage: info.stage as u8,
        geometry_vertices_per_primitive: info.geometry_vertices_per_primitive as u8,
        geometry_max_output_vertices: info.geometry_max_output_vertices as u16,
        threads_per_input_primitive: info.threads_per_input_primitive as u16,
        uses_frag_coord: u8::from(info.uses_frag_coord),
        uses_instance_id: u8::from(info.uses_instance_id),
        uses_rt_layer: u8::from(info.uses_rt_layer),
        clip_distances_written: info.clip_distances_written,
        fragment_output_map: info.fragment_output_map,
        uses_draw_parameters: u8::from(info.uses_draw_parameters),
        uses_global_bda: u8::from(info.uses_global_bda),
        uses_hmma: u8::from(info.uses_hmma),
        uses_global_bda_write: u8::from(info.uses_global_bda_write),
        handle_exprs_count: handle_exprs.len() as u16,
        _padding: [0; 2],
    };

    writer.write_with_magic_and_size(&data_info, SHDI_MAGIC)?;

    for d in &info.c_buffers {
        let raw = DataBufferDescriptor::from(d);
        writer.write_with_magic_and_size(&raw, BUFD_MAGIC)?;
    }

    for d in &info.s_buffers {
        let raw = DataBufferDescriptor::from(d);
        writer.write_with_magic_and_size(&raw, BUFD_MAGIC)?;
    }

    for d in &info.textures {
        let raw = DataTextureDescriptor::from(d);
        writer.write_with_magic_and_size(&raw, TEXD_MAGIC)?;
    }

    for d in &info.images {
        let raw = DataTextureDescriptor::from(d);
        writer.write_with_magic_and_size(&raw, TEXD_MAGIC)?;
    }

    for (index, expr) in handle_exprs {
        write_handle_expr(writer, index, expr)?;
    }

    Ok(())
}

// Note: From<io::Error> for DiskCacheLoadError is defined in disk_cache_load_error.rs.

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn test_caps() -> Capabilities {
        Capabilities {
            api: TargetApi::Vulkan,
            vendor_name: "NVIDIA Corporation GeForce".to_string(),
            ..Capabilities::default()
        }
    }

    #[test]
    fn host_file_name_vulkan() {
        let caps = test_caps();
        let name = DiskCacheHostStorage::get_host_file_name(&caps);
        assert_eq!(name, "vulkan_nvidia");
    }

    #[test]
    fn host_file_name_opengl() {
        let mut caps = test_caps();
        caps.api = TargetApi::OpenGl;
        caps.vendor_name = "Intel(R)".to_string();
        let name = DiskCacheHostStorage::get_host_file_name(&caps);
        assert_eq!(name, "opengl_intelr");
    }

    #[test]
    fn remove_invalid_characters_strips_after_space() {
        let result = DiskCacheHostStorage::remove_invalid_characters("amd radeon rx");
        assert_eq!(result, "amd");
    }

    #[test]
    fn remove_invalid_characters_strips_special() {
        let result = DiskCacheHostStorage::remove_invalid_characters("ab/cd\\ef:gh");
        assert_eq!(result, "abcdefgh");
    }

    #[test]
    fn disabled_cache_returns_zero_count() {
        let storage = DiskCacheHostStorage::new(None);
        assert!(!storage.cache_enabled());
        assert_eq!(storage.get_program_count(), 0);
        assert!(!storage.cache_exists());
    }

    #[test]
    fn toc_header_size_is_stable() {
        assert_eq!(core::mem::size_of::<TocHeader>(), 32);
    }

    #[test]
    fn offset_and_size_is_stable() {
        assert_eq!(core::mem::size_of::<OffsetAndSize>(), 16);
    }

    #[test]
    fn data_entry_size_is_stable() {
        assert_eq!(core::mem::size_of::<DataEntry>(), 4);
    }

    #[test]
    fn data_entry_per_stage_size_is_stable() {
        assert_eq!(core::mem::size_of::<DataEntryPerStage>(), 4);
    }

    #[test]
    fn shader_program_info_round_trip() {
        let info = ShaderProgramInfo {
            c_buffers: vec![BufferDescriptor {
                set: 0,
                binding: 1,
                slot: 2,
                sb_cb_slot: 0,
                sb_cb_offset: 0,
                flags: BufferUsageFlags::empty(),
            }],
            s_buffers: vec![BufferDescriptor {
                set: 1,
                binding: 0,
                slot: 0,
                sb_cb_slot: 3,
                sb_cb_offset: 64,
                flags: BufferUsageFlags::WRITE,
            }],
            textures: vec![TextureDescriptor {
                set: 2,
                binding: 0,
                sampler_type: SamplerType::TEXTURE_2D,
                format: TextureFormat::R8G8B8A8Unorm,
                cbuf_slot: 0,
                handle_index: 5,
                array_length: 1,
                separate: false,
                flags: TextureUsageFlags::empty(),
                handle_expr: None,
            }],
            images: vec![],
            stage: ShaderStage::Fragment,
            geometry_vertices_per_primitive: 3,
            geometry_max_output_vertices: 128,
            threads_per_input_primitive: 1,
            uses_frag_coord: true,
            uses_instance_id: false,
            uses_draw_parameters: true,
            uses_rt_layer: false,
            clip_distances_written: 0x0F,
            fragment_output_map: 0x76543210,
            uses_global_bda: false,
            uses_global_bda_write: false,
            uses_hmma: false,
        };

        // Write
        let mut buf = Vec::new();
        {
            let mut writer = BinarySerializer::new_writer(Cursor::new(&mut buf));
            write_shader_program_info(&mut writer, Some(&info)).unwrap();
        }

        // Read
        let mut reader = BinarySerializer::new_reader(Cursor::new(&buf[..]));
        let restored = read_shader_program_info(&mut reader).unwrap();

        assert_eq!(restored.c_buffers.len(), 1);
        assert_eq!(restored.c_buffers[0].set, 0);
        assert_eq!(restored.c_buffers[0].binding, 1);
        assert_eq!(restored.c_buffers[0].slot, 2);

        assert_eq!(restored.s_buffers.len(), 1);
        assert_eq!(restored.s_buffers[0].sb_cb_slot, 3);
        assert_eq!(restored.s_buffers[0].sb_cb_offset, 64);
        assert_eq!(restored.s_buffers[0].flags, BufferUsageFlags::WRITE);

        assert_eq!(restored.textures.len(), 1);
        assert_eq!(restored.textures[0].sampler_type, SamplerType::TEXTURE_2D);
        assert_eq!(restored.textures[0].format, TextureFormat::R8G8B8A8Unorm);
        assert_eq!(restored.textures[0].handle_index, 5);
        assert!(!restored.textures[0].separate);

        assert_eq!(
            restored.images,
            [] as [ryujinx_graphics_shader::descriptors::TextureDescriptor; 0]
        );

        assert_eq!(restored.stage, ShaderStage::Fragment);
        assert_eq!(restored.geometry_vertices_per_primitive, 3);
        assert_eq!(restored.geometry_max_output_vertices, 128);
        assert_eq!(restored.threads_per_input_primitive, 1);
        assert!(restored.uses_frag_coord);
        assert!(!restored.uses_instance_id);
        assert!(restored.uses_draw_parameters);
        assert!(!restored.uses_rt_layer);
        assert_eq!(restored.clip_distances_written, 0x0F);
        assert_eq!(restored.fragment_output_map, 0x76543210);
    }

    #[test]
    fn shader_program_info_write_none_is_noop() {
        let mut buf = Vec::new();
        let mut writer = BinarySerializer::new_writer(Cursor::new(&mut buf));
        write_shader_program_info(&mut writer, None).unwrap();
        assert_eq!(buf, [] as [u8; 0]);
    }

    #[test]
    fn buffer_descriptor_round_trip() {
        let orig = BufferDescriptor {
            set: 42,
            binding: 7,
            slot: 3,
            sb_cb_slot: 1,
            sb_cb_offset: 128,
            flags: BufferUsageFlags::WRITE,
        };

        let raw = DataBufferDescriptor::from(&orig);
        let restored = BufferDescriptor::from(raw);

        assert_eq!(restored.set, orig.set);
        assert_eq!(restored.binding, orig.binding);
        assert_eq!(restored.slot, orig.slot);
        assert_eq!(restored.sb_cb_slot, orig.sb_cb_slot);
        assert_eq!(restored.sb_cb_offset, orig.sb_cb_offset);
        assert_eq!(restored.flags, orig.flags);
    }

    #[test]
    fn texture_descriptor_round_trip() {
        let orig = TextureDescriptor {
            set: 2,
            binding: 5,
            sampler_type: SamplerType::TEXTURE_3D,
            format: TextureFormat::R16G16Float,
            cbuf_slot: 1,
            handle_index: 10,
            array_length: 4,
            separate: true,
            flags: TextureUsageFlags::IMAGE_STORE,
            handle_expr: None,
        };

        let raw = DataTextureDescriptor::from(&orig);
        let restored = TextureDescriptor::from(raw);

        assert_eq!(restored.set, orig.set);
        assert_eq!(restored.binding, orig.binding);
        assert_eq!(restored.sampler_type, orig.sampler_type);
        assert_eq!(restored.format, orig.format);
        assert_eq!(restored.cbuf_slot, orig.cbuf_slot);
        assert_eq!(restored.handle_index, orig.handle_index);
        assert_eq!(restored.array_length, orig.array_length);
        assert_eq!(restored.separate, orig.separate);
        assert_eq!(restored.flags, orig.flags);
    }

    /// A handle with an entry of a table in a storage buffer.
    fn table_handle(index: i32, cbuf_offset: u16) -> TextureDescriptor {
        use ryujinx_graphics_shader::enums::TextureHandleType;
        use ryujinx_graphics_shader::texture_handle::pack_offsets;
        use ryujinx_graphics_shader::translation::handle_expr::{
            HandleArg, HandleNode, HandleOp, HandleStorage,
        };

        let zero = HandleArg::Const(0);
        let expr = HandleExpr::new(vec![
            HandleNode::Cbuf {
                slot: 4,
                offset: cbuf_offset,
            },
            HandleNode::Op {
                op: HandleOp::BitfieldExtractU32,
                args: [HandleArg::Node(0), zero, HandleArg::Const(20), zero],
            },
            HandleNode::Storage {
                buffer: HandleStorage {
                    cbuf_slot: 0,
                    cbuf_offset: 0x148,
                    base_mask: -16,
                },
                word_offset: HandleArg::Node(1),
            },
        ]);
        TextureDescriptor {
            handle_expr: Some(Arc::new(expr.unwrap())),
            ..TextureDescriptor::new(
                2,
                index,
                SamplerType::TEXTURE_2D,
                TextureFormat::Unknown,
                0,
                pack_offsets(index, 0, TextureHandleType::Computed),
                1,
                false,
                TextureUsageFlags::empty(),
            )
        }
    }

    fn write_info(info: &ShaderProgramInfo) -> Vec<u8> {
        let mut buf = Vec::new();
        let mut writer = BinarySerializer::new_writer(Cursor::new(&mut buf));
        write_shader_program_info(&mut writer, Some(info)).unwrap();
        buf
    }

    #[test]
    fn computed_handles_round_trip() {
        let regular = TextureDescriptor {
            handle_expr: None,
            handle_index: 8,
            ..table_handle(3, 0)
        };
        // The order of the textures is not the one of the handles.
        let textures = vec![table_handle(1, 0x22), regular, table_handle(0, 0x21)];
        let info = ShaderProgramInfo {
            textures: textures.clone(),
            uses_hmma: true,
            uses_global_bda_write: true,
            ..ShaderProgramInfo::default()
        };

        // Two in a row, to check that all of the first one is read.
        let mut buf = write_info(&info);
        buf.extend(write_info(&info));
        let mut reader = BinarySerializer::new_reader(Cursor::new(&buf[..]));
        for _ in 0..2 {
            let restored = read_shader_program_info(&mut reader).unwrap();
            assert_eq!(restored.textures, textures);
            for (index, texture) in [(0, 2), (1, 0)] {
                assert_eq!(
                    restored.handle_expr(index),
                    textures[texture].handle_expr.as_deref()
                );
            }
            assert_eq!(restored.handle_expr(8), None);
            assert!(restored.uses_hmma && restored.uses_global_bda_write);
        }
    }

    #[test]
    fn invalid_computed_handles_are_corruption() {
        let read = |buf: &[u8]| {
            read_shader_program_info(&mut BinarySerializer::new_reader(Cursor::new(buf)))
                .map(|_| ())
                .map_err(|e| e.result)
        };
        let info = |texture| ShaderProgramInfo {
            textures: vec![texture],
            ..ShaderProgramInfo::default()
        };
        let buf = write_info(&info(table_handle(0, 0x21)));
        assert_eq!(read(&buf), Ok(()));

        // A handle without expression.
        let missing = TextureDescriptor {
            handle_expr: None,
            ..table_handle(0, 0x21)
        };
        let corrupted = Err(DiskCacheLoadResult::FileCorruptedGeneric);
        assert_eq!(read(&write_info(&info(missing))), corrupted);

        // An expression with an invalid operator.
        let words = table_handle(0, 0x21).handle_expr.unwrap().to_words();
        let mut invalid = buf.clone();
        let first_word = buf.len() - words.len() * 4;
        invalid[first_word] = 0x7f;
        assert_eq!(read(&invalid), corrupted);

        // Missing data at the end.
        for size in 0..buf.len() {
            assert!(read(&buf[..size]).is_err(), "{size}");
        }
    }

    #[test]
    fn versions_include_computed_handles() {
        assert_eq!(FILE_FORMAT_VERSION_PACKED, 0x1_0003);
        assert_eq!(CODEGEN_VERSION, 7395);
        assert!(is_compatible_shared_version(0x1_0002));
        assert!(is_compatible_shared_version(0x1_0003));
        for version in [0, 0x1_0000, 0x1_0001, 0x1_0004, 0x2_0002, 0x2_0003] {
            assert!(!is_compatible_shared_version(version), "{version:#x}");
        }
    }

    /// Overwrites the versions in the header of a TOC file.
    fn set_versions(path: &Path, format_version: u32, codegen_version: u32) {
        let mut bytes = fs::read(path).unwrap();
        bytes[4..8].copy_from_slice(&format_version.to_le_bytes());
        bytes[8..12].copy_from_slice(&codegen_version.to_le_bytes());
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn old_caches_are_generated_again_from_the_shared_files() {
        use crate::engine::test_utils::MockProgram;
        use crate::shader::GpuChannelComputeState;

        let dir = tempfile::tempdir().unwrap();
        let caps = test_caps();
        let mut storage = DiskCacheHostStorage::new(Some(dir.path().to_path_buf()));
        let info = ShaderProgramInfo {
            textures: vec![table_handle(0, 0x21)],
            ..ShaderProgramInfo::default()
        };
        let guest_code = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let stage = CachedShaderStage::new(Some(info), Some(guest_code.clone()), Some(vec![9; 4]));
        let program = CachedShaderProgram::new(
            Arc::new(MockProgram),
            ShaderSpecializationState::new_compute(&GpuChannelComputeState::default()),
            vec![Some(stage)],
        );
        storage
            .add_shader(&program, &[0xAA; 16], &caps, None)
            .unwrap();

        let load = |storage: &mut DiskCacheHostStorage| {
            let (codegen_matches, entries) = storage.load_shared_entries()?;
            assert_eq!(entries.len(), 1);
            let guest = &entries[0].guest_shaders;
            assert_eq!(
                guest[0].as_ref().unwrap().code.as_ref(),
                guest_code.as_slice()
            );
            let timestamp = storage.get_shared_timestamp();
            let host = storage.read_host_code(&caps, guest, 0, timestamp, &mut None, &mut None)?;
            Ok::<_, DiskCacheLoadError>((codegen_matches, host))
        };

        let (codegen_matches, host) = load(&mut storage).unwrap();
        assert!(codegen_matches);
        let host = host.unwrap();
        assert_eq!(host.host_code, [0xAA; 16]);
        let restored = host.shaders[0].as_ref().unwrap().info.as_ref().unwrap();
        assert_eq!(restored.textures, [table_handle(0, 0x21)]);

        // Before computed handles. The guest code is still there, but no host code is used.
        let shared_toc = dir.path().join(SHARED_TOC_FILE_NAME);
        let host_toc = dir.path().join("vulkan_nvidia.toc");
        set_versions(&shared_toc, 0x1_0002, 7387);
        set_versions(&host_toc, 0x1_0002, 0);
        let (codegen_matches, host) = load(&mut storage).unwrap();
        assert!(!codegen_matches);
        assert!(host.is_none());

        // The host files on their own are not enough to make old ones current.
        set_versions(&shared_toc, 0x1_0002, CODEGEN_VERSION);
        assert!(!load(&mut storage).unwrap().0);
        set_versions(&shared_toc, FILE_FORMAT_VERSION_PACKED, CODEGEN_VERSION);
        let (codegen_matches, host) = load(&mut storage).unwrap();
        assert!(codegen_matches);
        assert!(host.is_none());

        // An empty file, like after clearing the cache.
        fs::write(&host_toc, []).unwrap();
        assert!(load(&mut storage).unwrap().1.is_none());

        // Files with another layout.
        set_versions(&shared_toc, 0x1_0001, 7387);
        let error = load(&mut storage).err().unwrap();
        assert_eq!(error.result, DiskCacheLoadResult::IncompatibleVersion);
    }

    #[test]
    fn host_code_for_other_capabilities_is_not_used() {
        use crate::engine::test_utils::MockProgram;
        use crate::shader::GpuChannelComputeState;

        let caps = Capabilities {
            supports_demote_to_helper_invocation: true,
            supports_subgroup_quad: true,
            gather_bias_precision: 8,
            ..test_caps()
        };
        let dir = tempfile::tempdir().unwrap();
        let mut storage = DiskCacheHostStorage::new(Some(dir.path().to_path_buf()));
        let info = Some(ShaderProgramInfo::default());
        let stage = CachedShaderStage::new(info, Some(vec![1; 8]), Some(vec![]));
        let program = CachedShaderProgram::new(
            Arc::new(MockProgram),
            ShaderSpecializationState::new_compute(&GpuChannelComputeState::default()),
            vec![Some(stage)],
        );
        storage
            .add_shader(&program, &[0xAA; 16], &caps, None)
            .unwrap();

        let (_, entries) = storage.load_shared_entries().unwrap();
        let guest = &entries[0].guest_shaders;
        let timestamp = storage.get_shared_timestamp();
        let has_host_code = |caps: &Capabilities| {
            storage
                .read_host_code(caps, guest, 0, timestamp, &mut None, &mut None)
                .unwrap()
                .is_some()
        };
        assert!(has_host_code(&caps));
        for other in [
            Capabilities {
                supports_demote_to_helper_invocation: false,
                ..caps.clone()
            },
            Capabilities {
                supports_subgroup_quad: false,
                ..caps.clone()
            },
            Capabilities {
                gather_bias_precision: 0,
                ..caps.clone()
            },
        ] {
            assert!(!has_host_code(&other));
        }
        // Does not change the code.
        assert!(has_host_code(&Capabilities {
            supports_sparse_buffer: !caps.supports_sparse_buffer,
            ..caps.clone()
        }));
    }

    #[test]
    fn create_toc_writes_header() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.toc");
        let mut file = File::create(&path).unwrap();

        DiskCacheHostStorage::create_toc(&mut file, TOCS_MAGIC, CODEGEN_VERSION, 12345).unwrap();

        let mut file = File::open(&path).unwrap();
        let mut reader = BinarySerializer::new_reader(&mut file);
        let header: TocHeader = reader.read_pod().unwrap();

        assert_eq!(header.magic, TOCS_MAGIC);
        assert_eq!(header.format_version, FILE_FORMAT_VERSION_PACKED);
        assert_eq!(header.codegen_version, CODEGEN_VERSION);
        assert_eq!(header.timestamp, 12345);
        assert_eq!(header.padding, 0);
        assert_eq!(header.reserved, 0);
    }

    #[test]
    fn empty_cache_directory() {
        let dir = tempfile::tempdir().unwrap();
        let storage = DiskCacheHostStorage::new(Some(dir.path().to_path_buf()));

        assert!(storage.cache_enabled());
        assert!(!storage.cache_exists());
        assert_eq!(storage.get_program_count(), 0);
    }

    #[test]
    fn get_shared_timestamp_returns_zero_when_no_cache() {
        let dir = tempfile::tempdir().unwrap();
        let storage = DiskCacheHostStorage::new(Some(dir.path().to_path_buf()));
        assert_eq!(storage.get_shared_timestamp(), 0);
    }

    #[test]
    fn get_shared_timestamp_reads_created_toc() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(SHARED_TOC_FILE_NAME);
        let mut file = File::create(&path).unwrap();
        DiskCacheHostStorage::create_toc(&mut file, TOCS_MAGIC, CODEGEN_VERSION, 99999).unwrap();
        drop(file);

        let storage = DiskCacheHostStorage::new(Some(dir.path().to_path_buf()));
        assert_eq!(storage.get_shared_timestamp(), 99999);
    }

    #[test]
    fn clear_shared_cache_truncates_files() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().to_path_buf();

        // Create files with some content.
        let mut toc = open_file(&base, SHARED_TOC_FILE_NAME, true).unwrap();
        toc.write_all(&[0u8; 64]).unwrap();
        drop(toc);

        let mut data = open_file(&base, SHARED_DATA_FILE_NAME, true).unwrap();
        data.write_all(&[0u8; 128]).unwrap();
        drop(data);

        let storage = DiskCacheHostStorage::new(Some(base.clone()));
        storage.clear_shared_cache().unwrap();

        assert_eq!(
            fs::metadata(base.join(SHARED_TOC_FILE_NAME)).unwrap().len(),
            0
        );
        assert_eq!(
            fs::metadata(base.join(SHARED_DATA_FILE_NAME))
                .unwrap()
                .len(),
            0
        );
    }

    #[test]
    fn shared_and_host_cache_round_trip_with_vertex_a_and_b_matches_csharp_wire_format() {
        let dir = tempfile::tempdir().unwrap();
        let mut storage = DiskCacheHostStorage::new(Some(dir.path().to_path_buf()));
        let caps = Capabilities {
            api: TargetApi::Vulkan,
            vendor_name: "Intel".to_owned(),
            ..Capabilities::default()
        };

        let make_info = |stage: ShaderStage| ShaderProgramInfo {
            c_buffers: vec![],
            s_buffers: vec![],
            textures: vec![],
            images: vec![],
            stage,
            geometry_vertices_per_primitive: 0,
            geometry_max_output_vertices: 0,
            threads_per_input_primitive: 0,
            uses_frag_coord: false,
            uses_instance_id: false,
            uses_draw_parameters: false,
            uses_rt_layer: false,
            clip_distances_written: 0,
            fragment_output_map: -1,
            uses_global_bda: false,
            uses_global_bda_write: false,
            uses_hmma: false,
        };

        struct DummyProgram;
        impl ryujinx_graphics_gal::Program for DummyProgram {
            fn check_program_link(
                &self,
                _blocking: bool,
            ) -> ryujinx_graphics_gal::ProgramLinkStatus {
                ryujinx_graphics_gal::ProgramLinkStatus::Success
            }
            fn get_binary(&self) -> Vec<u8> {
                Vec::new()
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }

        // Graphics program with VertexA (slot 0, even if info is populated), VertexB (slot 1),
        // and Fragment (slot 5) -- ensures write_host_code & read_host_code stay aligned.
        let program = CachedShaderProgram::new(
            std::sync::Arc::new(DummyProgram),
            ShaderSpecializationState::new_graphics(
                &crate::shader::GpuChannelGraphicsState::default(),
                None,
                None,
            ),
            vec![
                Some(CachedShaderStage::new(
                    Some(make_info(ShaderStage::Vertex)),
                    Some(vec![1, 2, 3, 4]),
                    Some(vec![]),
                )),
                Some(CachedShaderStage::new(
                    Some(make_info(ShaderStage::Vertex)),
                    Some(vec![5, 6, 7, 8]),
                    Some(vec![9, 10]),
                )),
                None,
                None,
                None,
                Some(CachedShaderStage::new(
                    Some(make_info(ShaderStage::Fragment)),
                    Some(vec![11, 12, 13, 14]),
                    Some(vec![]),
                )),
            ],
        );

        let host_bytes = b"SPIRV-HOST-BINARY-PAYLOAD";
        storage
            .add_shader(&program, host_bytes, &caps, None)
            .unwrap();

        // First byte of shared.data must be the CompressionAlgorithm tag (0..=2), not a u32 length.
        let shared_raw = fs::read(dir.path().join(SHARED_DATA_FILE_NAME)).unwrap();
        assert!(
            shared_raw[0] <= 2,
            "C# BeginCompression starts with algo byte"
        );

        let (codegen_ok, entries) = storage.load_shared_entries().unwrap();
        assert!(codegen_ok);
        assert_eq!(entries.len(), 1);
        let entry = &entries[0];
        assert!(!entry.is_compute);
        assert_eq!(
            entry.guest_shaders[0].as_ref().unwrap().code.as_ref(),
            &[1, 2, 3, 4]
        );
        assert_eq!(
            entry.guest_shaders[1].as_ref().unwrap().code.as_ref(),
            &[5, 6, 7, 8]
        );
        assert_eq!(
            entry.guest_shaders[5].as_ref().unwrap().code.as_ref(),
            &[11, 12, 13, 14]
        );

        let expected_ts = storage.get_shared_timestamp();
        let (mut htoc, mut hdata) = (None, None);
        let host = storage
            .read_host_code(
                &caps,
                &entry.guest_shaders,
                0,
                expected_ts,
                &mut htoc,
                &mut hdata,
            )
            .unwrap()
            .expect("host cache entry must load cleanly");
        assert_eq!(host.host_code, host_bytes);
        assert!(host.shaders[0].as_ref().unwrap().info.is_none());
        assert_eq!(
            host.shaders[1]
                .as_ref()
                .unwrap()
                .info
                .as_ref()
                .unwrap()
                .stage,
            ShaderStage::Vertex
        );
        assert_eq!(
            host.shaders[5]
                .as_ref()
                .unwrap()
                .info
                .as_ref()
                .unwrap()
                .stage,
            ShaderStage::Fragment
        );
    }

    /// Capabilities close to those of the Turing GPU the corpus was recorded on.
    fn corpus_caps() -> Capabilities {
        Capabilities {
            api: TargetApi::Vulkan,
            vendor_name: "NVIDIA GeForce GTX 1650".to_string(),
            supports_geometry_shader: true,
            supports_geometry_shader_passthrough: true,
            supports_transform_feedback: true,
            supports_image_load_formatted: true,
            supports_layer_vertex_tessellation: true,
            supports_non_constant_texture_offset: true,
            supports_separate_sampler: true,
            supports_shader_ballot: true,
            supports_shader_float16: true,
            supports_demote_to_helper_invocation: true,
            supports_subgroup_quad: true,
            supports_shader_float64: true,
            supports_shader_non_uniform_indexing: true,
            supports_texture_gather_offsets: true,
            supports_vertex_store_and_atomics: true,
            supports_viewport_index_vertex_tessellation: true,
            supports_viewport_mask: true,
            supports_depth_clip_control: true,
            uniform_buffer_set_index: 0,
            storage_buffer_set_index: 1,
            texture_set_index: 2,
            image_set_index: 3,
            extra_set_base_index: 4,
            maximum_extra_sets: 4,
            maximum_uniform_buffers_per_stage: 18,
            maximum_storage_buffers_per_stage: 16,
            maximum_textures_per_stage: 32,
            maximum_images_per_stage: 8,
            storage_buffer_offset_alignment: 16,
            shader_subgroup_size: 32,
            gather_bias_precision: 8,
            ..Capabilities::default()
        }
    }

    /// Translates every program of one cache entry like the disk cache loader does.
    fn translate_entry(
        caps: &Capabilities,
        entry: &SharedCacheEntry,
    ) -> Result<Vec<ryujinx_graphics_shader::program::ShaderProgram>, DiskCacheLoadError> {
        use std::sync::Arc;

        use parking_lot::Mutex;
        use ryujinx_graphics_shader::translation::target::{
            TargetApi as ShaderApi, TargetLanguage as ShaderLanguage, TranslationFlags,
        };
        use ryujinx_graphics_shader::translation::translation_options::TranslationOptions;
        use ryujinx_graphics_shader::translation::translator;

        use crate::shader::ResourceCounts;
        use crate::shader::disk_cache::DiskCacheGpuAccessor;
        use crate::shader::shader_cache::DEFAULT_FLAGS;

        let old = Arc::new(entry.specialization_state.clone());
        let new = Arc::new(Mutex::new(if entry.is_compute {
            ShaderSpecializationState::new_compute(&old.compute_state)
        } else {
            ShaderSpecializationState::new_graphics(
                &old.graphics_state,
                old.pipeline_state,
                old.transform_feedback_descriptors.clone(),
            )
        }));
        let counts = ResourceCounts::default();
        let has_gs = entry.guest_shaders.get(4).is_some_and(Option::is_some);
        let mut errors = Vec::new();
        let mut create = |slot: usize, stage_index: usize, flags: TranslationFlags| {
            let guest = entry.guest_shaders[slot].as_ref()?;
            let accessor = DiskCacheGpuAccessor::new(
                caps.clone(),
                guest.code.to_vec(),
                guest.cb1_data.clone(),
                Arc::clone(&old),
                Arc::clone(&new),
                counts.clone(),
                stage_index as i32,
                has_gs,
            );
            errors.push(accessor.error_slot());
            let options = TranslationOptions {
                target_language: ShaderLanguage::Spirv,
                target_api: ShaderApi::Vulkan,
                flags: DEFAULT_FLAGS | flags,
            };
            Some(translator::create_context(0, Box::new(accessor), options))
        };

        let mut programs = Vec::new();
        if entry.is_compute {
            counts.initialize_reserved_counts(caps.supports_transform_feedback, false, false);
            let mut ctx = create(0, 0, TranslationFlags::COMPUTE).unwrap();
            programs.push(ctx.translate(false));
        } else {
            let mut contexts: Vec<_> = (0..entry.guest_shaders.len()).map(|_| None).collect();
            let mut next = None;
            for slot in (1..entry.guest_shaders.len()).rev() {
                let Some(mut ctx) = create(slot, slot - 1, TranslationFlags::NONE) else {
                    continue;
                };
                if let Some(next) = next.and_then(|n: usize| contexts[n].as_ref()) {
                    ctx.set_next_stage(next);
                }
                if slot == 1 {
                    contexts[0] = create(0, 0, TranslationFlags::VERTEX_A);
                }
                contexts[slot] = Some(ctx);
                next = Some(slot);
            }
            counts.initialize_reserved_counts(
                caps.supports_transform_feedback,
                old.transform_feedback_descriptors.is_some(),
                false,
            );
            let mut vertex_a = contexts[0].take();
            for ctx in contexts[1..].iter_mut().flatten() {
                programs.push(match vertex_a.take() {
                    Some(mut a) => ctx.translate_dual(&mut a, false),
                    None => ctx.translate(false),
                });
            }
        }
        for error in errors {
            if let Some(e) = error.lock().take() {
                return Err(e);
            }
        }
        Ok(programs)
    }

    /// Translates all programs in the shader cache at `RYUJINX_SHADER_CORPUS`, and reports
    /// how they access bindless textures. With `RYUJINX_SHADER_CORPUS_OUT`, also writes the
    /// SPIR-V of programs with computed handles there.
    #[test]
    #[ignore = "needs RYUJINX_SHADER_CORPUS"]
    fn corpus_report() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let dir = std::env::var_os("RYUJINX_SHADER_CORPUS").expect("RYUJINX_SHADER_CORPUS");
        let out = std::env::var_os("RYUJINX_SHADER_CORPUS_OUT").map(PathBuf::from);
        let (_, entries) = DiskCacheHostStorage::new(Some(dir.into()))
            .load_shared_entries()
            .unwrap();
        let caps = corpus_caps();
        let next = AtomicUsize::new(0);
        let [
            failed,
            with_array,
            arrays,
            with_computed,
            computed,
            max_nodes,
        ] = [const { AtomicUsize::new(0) }; 6];

        let report = |entry: &SharedCacheEntry| {
            let programs = match translate_entry(&caps, entry) {
                Ok(programs) => programs,
                Err(e) => {
                    failed.fetch_add(1, Ordering::Relaxed);
                    eprintln!("failed: {} {e}", entry.program_index);
                    return;
                }
            };
            let mut entry_arrays = 0;
            let mut entry_computed = 0;
            for (index, program) in programs.iter().enumerate() {
                let info = &program.info;
                let slots: Vec<_> = info.c_buffers.iter().map(|b| b.slot).collect();
                let textures = info.textures.iter().chain(&info.images);
                entry_arrays += textures.filter(|t| t.array_length > 1).count();
                let exprs: Vec<_> = info
                    .textures
                    .iter()
                    .filter_map(|t| t.handle_expr.as_ref())
                    .collect();
                entry_computed += exprs.len();
                for expr in &exprs {
                    assert!(expr.cbuf_slots().all(|slot| slots.contains(&slot)));
                    max_nodes.fetch_max(expr.nodes().len(), Ordering::Relaxed);
                }
                if let (Some(out), Some(code), false) =
                    (&out, &program.binary_code, exprs.is_empty())
                {
                    let name = format!("{}_{index}.spv", entry.program_index);
                    fs::write(out.join(name), code).unwrap();
                }
            }
            with_array.fetch_add(usize::from(entry_arrays != 0), Ordering::Relaxed);
            arrays.fetch_add(entry_arrays, Ordering::Relaxed);
            with_computed.fetch_add(usize::from(entry_computed != 0), Ordering::Relaxed);
            computed.fetch_add(entry_computed, Ordering::Relaxed);
        };
        std::thread::scope(|scope| {
            for _ in 0..4 {
                std::thread::Builder::new()
                    .stack_size(8 * 1024 * 1024)
                    .spawn_scoped(scope, || {
                        while let Some(entry) = entries.get(next.fetch_add(1, Ordering::Relaxed)) {
                            report(entry);
                        }
                    })
                    .unwrap();
            }
        });
        eprintln!(
            "programs={} failed={failed:?} with_array={with_array:?} arrays={arrays:?} \
             with_computed={with_computed:?} computed={computed:?} max_nodes={max_nodes:?}",
            entries.len()
        );
    }

    fn write_test_toc_bytes(
        path: &Path,
        magic: &[u8; 4],
        format_version: u32,
        codegen_version: u32,
        timestamp: u64,
        trailing_bytes: usize,
    ) {
        let mut buf = Vec::with_capacity(32 + trailing_bytes);
        buf.extend_from_slice(magic);
        buf.extend_from_slice(&format_version.to_le_bytes());
        buf.extend_from_slice(&codegen_version.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&timestamp.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.resize(32 + trailing_bytes, 0);
        fs::write(path, buf).expect("write test toc");
    }

    #[test]
    fn inspect_headers_reports_missing_valid_codegen_mismatch_and_host_caps_mismatch() {
        let dir =
            std::env::temp_dir().join(format!("switchemu_gpu_inspect_hdrs_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test dir");

        let caps = test_caps();
        let empty = DiskCacheHostStorage::inspect_headers(&dir, Some(&caps));
        assert!(!empty.has_guest_files);
        assert!(!empty.has_shared_files);
        assert!(!empty.host_files_present);
        assert_eq!(empty.shared_program_count, 0);

        // Populate guest + shared + host TOC/data files.
        write_test_toc_bytes(&dir.join("guest.toc"), b"TOCG", 0x0001_0001, 0, 0, 16);
        fs::write(dir.join("guest.data"), [0u8; 8]).unwrap();
        write_test_toc_bytes(
            &dir.join("shared.toc"),
            b"TOCS",
            FILE_FORMAT_VERSION_PACKED,
            CODEGEN_VERSION - 1,
            1000,
            3 * 8,
        );
        fs::write(dir.join("shared.data"), [0u8; 8]).unwrap();

        let stem = DiskCacheHostStorage::get_host_file_name(&caps);
        let mismatched_caps = host_codegen_caps(&caps) ^ 0x4;
        write_test_toc_bytes(
            &dir.join(format!("{stem}.toc")),
            b"TOCH",
            FILE_FORMAT_VERSION_PACKED,
            mismatched_caps,
            1005,
            3 * 16,
        );
        fs::write(dir.join(format!("{stem}.data")), [0u8; 8]).unwrap();

        let inspected = DiskCacheHostStorage::inspect_headers(&dir, Some(&caps));
        assert!(inspected.has_guest_files);
        assert!(inspected.guest_magic_valid);
        assert!(inspected.has_shared_files);
        assert!(inspected.shared_magic_valid);
        assert_eq!(inspected.shared_format_version, FILE_FORMAT_VERSION_PACKED);
        assert_eq!(inspected.shared_codegen_version, CODEGEN_VERSION - 1);
        assert_eq!(inspected.shared_timestamp, 1000);
        assert_eq!(inspected.shared_program_count, 3);
        assert!(inspected.host_files_present);
        assert!(inspected.host_magic_valid);
        assert_eq!(inspected.host_codegen_caps, mismatched_caps);
        assert_ne!(inspected.host_codegen_caps, host_codegen_caps(&caps));
        assert_eq!(inspected.host_timestamp, 1005);
        assert_eq!(inspected.host_entry_count, 3);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn inspect_headers_detects_incomplete_host_toc_entries() {
        let dir = std::env::temp_dir().join(format!(
            "switchemu_gpu_inspect_incomplete_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test dir");

        let caps = test_caps();
        write_test_toc_bytes(&dir.join("guest.toc"), b"TOCG", 0x0001_0001, 0, 0, 16);
        fs::write(dir.join("guest.data"), [0u8; 8]).unwrap();
        write_test_toc_bytes(
            &dir.join("shared.toc"),
            b"TOCS",
            FILE_FORMAT_VERSION_PACKED,
            CODEGEN_VERSION,
            2000,
            5 * 8,
        );
        fs::write(dir.join("shared.data"), [0u8; 8]).unwrap();

        let stem = DiskCacheHostStorage::get_host_file_name(&caps);
        write_test_toc_bytes(
            &dir.join(format!("{stem}.toc")),
            b"TOCH",
            FILE_FORMAT_VERSION_PACKED,
            host_codegen_caps(&caps),
            2000,
            2 * 16,
        );
        fs::write(dir.join(format!("{stem}.data")), [0u8; 8]).unwrap();

        let inspected = DiskCacheHostStorage::inspect_headers(&dir, Some(&caps));
        assert_eq!(inspected.shared_program_count, 5);
        assert_eq!(inspected.host_entry_count, 2);
        assert!(inspected.host_entry_count < inspected.shared_program_count);

        let _ = fs::remove_dir_all(&dir);
    }
}
