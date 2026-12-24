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

use ryujinx_graphics_gal::types::{Capabilities, TargetApi};
use ryujinx_graphics_shader::descriptors::{BufferDescriptor, TextureDescriptor};
use ryujinx_graphics_shader::enums::{
    BufferUsageFlags, SamplerType, ShaderStage, TextureFormat, TextureUsageFlags,
};
use ryujinx_graphics_shader::program::ShaderProgramInfo;

use crate::shader::disk_cache::{
    BinarySerializer, DiskCacheGuestStorage, DiskCacheLoadError, DiskCacheLoadResult,
    DiskCacheOutputStreams, GuestCodeAndCbData, get_compression_algorithm, open_file,
};
use crate::shader::{CachedShaderProgram, CachedShaderStage, ShaderSpecializationState};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const TOCS_MAGIC: u32 = u32::from_le_bytes(*b"TOCS");
const TOCH_MAGIC: u32 = u32::from_le_bytes(*b"TOCH");
const SHDI_MAGIC: u32 = u32::from_le_bytes(*b"SHDI");
const BUFD_MAGIC: u32 = u32::from_le_bytes(*b"BUFD");
const TEXD_MAGIC: u32 = u32::from_le_bytes(*b"TEXD");

const FILE_FORMAT_VERSION_MAJOR: u16 = 1;
const FILE_FORMAT_VERSION_MINOR: u16 = 2;
const FILE_FORMAT_VERSION_PACKED: u32 =
    ((FILE_FORMAT_VERSION_MAJOR as u32) << 16) | FILE_FORMAT_VERSION_MINOR as u32;
/// Shader codegen version; changing this invalidates cached host SPIR-V & PSOs.
pub const CODEGEN_VERSION: u32 = 7382;

const SHARED_TOC_FILE_NAME: &str = "shared.toc";
const SHARED_DATA_FILE_NAME: &str = "shared.data";

// ---------------------------------------------------------------------------
// Serialization structs -- #[repr(C)] for stable binary layout
// ---------------------------------------------------------------------------

/// TOC (Table of Contents) file header.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct TocHeader {
    magic: u32,
    format_version: u32,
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

        if header.format_version != FILE_FORMAT_VERSION_PACKED {
            return Err(DiskCacheLoadResult::IncompatibleVersion.into());
        }

        let codegen_matches = header.codegen_version == CODEGEN_VERSION;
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
    /// Returns `None` if host cache files do not exist, timestamp is stale,
    /// or the entry is not present.
    ///
    /// # Parameters
    /// - `capabilities`: Host GPU capabilities (for cache file naming).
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
            let header: TocHeader = toc_reader.read_pod()?;

            if header.timestamp < expected_timestamp {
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

                shaders[index] = Some(CachedShaderStage::new(
                    info,
                    Some(g.code.clone()),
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

            for shader_opt in &program.shaders {
                let Some(shader) = shader_opt else { continue };

                let code = shader.code.as_deref().unwrap_or(&[]);
                let cb1 = shader.cb1_data.as_deref().unwrap_or(&[]);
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
            Self::create_toc(toc_file, TOCH_MAGIC, 0, timestamp)?;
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
            entry.guest_shaders[0].as_ref().unwrap().code,
            vec![1, 2, 3, 4]
        );
        assert_eq!(
            entry.guest_shaders[1].as_ref().unwrap().code,
            vec![5, 6, 7, 8]
        );
        assert_eq!(
            entry.guest_shaders[5].as_ref().unwrap().code,
            vec![11, 12, 13, 14]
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
}
