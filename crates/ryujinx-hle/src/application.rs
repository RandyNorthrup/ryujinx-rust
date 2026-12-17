// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Loading a game application from an NSP/XCI package -- the host side of C#
//! `Ryujinx.HLE.Loaders.Processes.ProcessLoader` (`LoadNsp`/`LoadXci`).
//!
//! A retail title ships as a set of NCAs inside a package: a *meta* NCA
//! (`<id>.cnmt.nca`) describing the title's contents, a *program* NCA (the
//! `ExeFS` with the game's `NSO`s + `main.npdm`, and its `RomFS`), and one or
//! more tickets carrying the title key. This module imports the ticket's title
//! key, finds the **Application** content-meta, and lays out the program NCA's
//! `ExeFS` into a [`ProgramImage`] -- exactly the steps C# takes before creating
//! the application's `KProcess`. The package bytes are borrowed (the caller
//! memory-maps the multi-GB file), and only the small `ExeFS` is decrypted here;
//! the large `RomFS` stays on disk for an on-demand data storage.

use std::io::BufWriter;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use ryujinx_horizon::boot::ApplicationControl;
use ryujinx_horizon::services::fs_proxy::DataStorage;
use ryujinx_libhac::bktr::{BktrSection, CompressedBlockCache, CompressedSection};
use ryujinx_libhac::cnmt::{ContentMetaType, ContentType};
use ryujinx_libhac::keys::KeySet;
use ryujinx_libhac::nacp::Nacp;
use ryujinx_libhac::nca::{EncryptionType, FsType, Nca, NcaError};
use ryujinx_libhac::nro::Nro;
use ryujinx_libhac::nso::Nso;
use ryujinx_libhac::package::{Ncz, NczCompression, Nsp, Nsz, Xci};
use ryujinx_libhac::romfs::RomFs;
use ryujinx_libhac::ticket::Ticket;

use crate::firmware::parse_meta_nca;
use crate::loader::{LoaderError, ProgramImage};

/// Errors from loading an application package.
#[derive(Debug, thiserror::Error)]
pub enum AppLoadError {
    /// The outer PFS0 (NSP) header could not be parsed.
    #[error("NSP parse failed: {0}")]
    Nsp(String),
    /// The outer XCI gamecard container could not be parsed.
    #[error("XCI parse failed: {0}")]
    Xci(String),
    /// The outer NSZ / NCZ container could not be parsed or decompressed.
    #[error("NSZ/NCZ failed: {0}")]
    Nsz(String),
    /// An NRO or NSO standalone executable failed to parse.
    #[error("executable parse failed: {0}")]
    Executable(String),
    /// No `Application` content-meta was found (only e.g. `Patch`/`AddOnContent`).
    #[error("no Application content-meta (CNMT) in the package")]
    NoApplicationMeta,
    /// No `Patch` content-meta was found in an update package.
    #[error("no Patch content-meta (CNMT) in the update package")]
    NoPatchMeta,
    /// The update package's Patch CNMT targets a different application title ID
    /// than the base package (e.g. a misnamed update NSP).
    #[error(
        "update title ID {update_title_id:016x} does not match base title ID {base_title_id:016x}"
    )]
    UpdateTitleMismatch {
        /// Base application's title ID.
        base_title_id: u64,
        /// Update patch's title ID.
        update_title_id: u64,
    },
    /// The Application meta lists no `Program` content.
    #[error("the Application content-meta has no Program NCA")]
    NoProgram,
    /// The program NCA the meta names is absent from the package.
    #[error("program NCA `{0}` not found in the package")]
    ProgramNcaMissing(String),
    /// The program NCA header could not be decrypted/parsed.
    #[error("program NCA decrypt/parse failed: {0}")]
    Nca(String),
    /// BKTR patch storage initialization failed.
    #[error("BKTR update RomFS setup failed: {0}")]
    Bktr(String),
    /// The program NCA's `ExeFS` could not be laid out.
    #[error(transparent)]
    Loader(#[from] LoaderError),
}

/// Lightweight title metadata extracted by scanning a ROM file (without
/// decrypting multi-GB `ExeFS` or `RomFS` sections). Used by the game library.
#[derive(Debug, Clone)]
pub struct TitleMetadata {
    /// Application title ID (from CNMT or `0` for homebrew NRO).
    pub title_id: u64,
    /// Human-readable title name (from `control.nacp`).
    pub name: String,
    /// Publisher / developer string (from `control.nacp`).
    pub publisher: String,
    /// Display version string (e.g. `"1.3.0"`).
    pub display_version: String,
    /// Package format tag (`"NSP"`, `"XCI"`, `"NSZ"`, `"NRO"`, `"NSO"`).
    pub format: &'static str,
    /// Optional JPEG icon bytes (from Control NCA `icon_*.dat` or NRO `ASET`).
    pub icon_jpeg: Option<Vec<u8>>,
}

/// A loaded application: its program image (the `ExeFS` `NSO`s + NPDM) and title id.
///
/// The `RomFS` is intentionally not loaded here (it is multi-GB; it is read on
/// demand from the package by [`NcaRomFsStorage`], [`BktrRomFsStorage`],
/// [`NczRomFsStorage`], or [`SliceRomFsStorage`]).
#[derive(Debug)]
pub struct ApplicationImage {
    /// The program's laid-out code image (`NSO` modules + parsed NPDM).
    pub program: ProgramImage,
    /// The application's title id (from the Application content-meta).
    pub title_id: u64,
    /// Where the program's standard NCA `RomFS` lives in the package (for on-demand reading).
    pub romfs: Option<RomFsLocation>,
    /// True when [`Self::romfs`] points into the update package rather than the base package
    /// (for non-BKTR full-replacement update `RomFS` sections).
    pub romfs_from_update: bool,
    /// Where an `.ncz`-compressed `RomFS` lives inside an `.nsz` package.
    pub ncz_romfs: Option<NczRomFsLocation>,
    /// Where a BKTR-patched `RomFS` lives across `(base_package, update_package)`.
    pub bktr_romfs: Option<BktrRomFsLocation>,
    /// Where an inline uncompressed `RomFS` slice lives (e.g. NRO `ASET`).
    pub slice_romfs: Option<(usize, usize)>,
    /// The application's parsed `control.nacp` (from its Control NCA or NRO `ASET`).
    pub control: Option<Nacp>,
    /// Optional JPEG title icon bytes (from Control NCA or NRO `ASET`).
    pub icon_jpeg: Option<Vec<u8>>,
}

impl ApplicationImage {
    /// The subset of the application's `control.nacp` that Horizon services
    /// surface to the guest (`am` `GetDisplayVersion`, `acc`
    /// `IsUserAccountSwitchLocked`), for threading into the service [`BootConfig`].
    /// Defaults (empty version, unlocked) when the package has no NACP.
    ///
    /// [`BootConfig`]: ryujinx_horizon::boot::BootConfig
    #[must_use]
    pub fn application_control(&self) -> ApplicationControl {
        self.control
            .as_ref()
            .map_or_else(ApplicationControl::default, |nacp| ApplicationControl {
                display_version: nacp.display_version().to_owned(),
                user_account_switch_lock: nacp.user_account_switch_lock(),
                cache_storage_index_max: i32::from(nacp.cache_storage_index_max()),
                cache_storage_data_and_journal_size_max: i64::try_from(
                    nacp.cache_storage_data_and_journal_size_max(),
                )
                .unwrap_or(i64::MAX),
                supported_language_flag: nacp.supported_language_flag(),
            })
    }
}

/// The location of a program's `RomFS` within an NSP package.
///
/// Enough to build an on-demand [`NcaRomFsStorage`] without holding (or
/// decrypting) the multi-GB section. Self-contained (no borrow of the package),
/// so it travels with the [`ApplicationImage`].
#[derive(Debug, Clone)]
pub struct RomFsLocation {
    /// The parsed program NCA (carries the section crypto parameters).
    nca: Nca,
    /// Byte offset of the program NCA within the package bytes.
    nca_offset: usize,
    /// Length of the program NCA within the package bytes.
    nca_len: usize,
    /// Index of the `RomFS` section in the NCA.
    section_index: usize,
    /// Size of the `RomFS` file-system data (the `IStorage` size).
    size: u64,
    /// Optional FW 14.0.0+ LZ4 compression table layered over the section.
    compressed: Option<CompressedSection>,
}

/// Builds a [`RomFsLocation`] for `program_nca` inside `container_data`,
/// transparently parsing `NcaCompressionInfo` when present.
fn build_romfs_location(
    program_nca: &Nca,
    program_nca_data: &[u8],
    container_data: &[u8],
) -> Option<RomFsLocation> {
    let section_index = program_nca.romfs_section_index()?;
    let nca_offset = program_nca_data.as_ptr().addr() - container_data.as_ptr().addr();
    let compressed = program_nca
        .open_compressed_section(program_nca_data, section_index)
        .ok()
        .flatten();
    let size = compressed.as_ref().map_or_else(
        || program_nca.section_fs_size(section_index).unwrap_or(0),
        CompressedSection::fs_size,
    );
    Some(RomFsLocation {
        nca: program_nca.clone(),
        nca_offset,
        nca_len: program_nca_data.len(),
        section_index,
        size,
        compressed,
    })
}

/// On-demand `RomFS` storage backing `fsp-srv`'s `OpenDataStorageByCurrentProcess`.
///
/// Serves reads by decrypting (and, for FW 14.0.0+ compressed NCAs, LZ4
/// decompressing) just the requested ranges of the program NCA's `RomFS`
/// section straight from the memory-mapped package -- the multi-GB section is
/// never read or decrypted whole. Holds an `Arc` to the package so it stays
/// mapped.
pub struct NcaRomFsStorage {
    location: RomFsLocation,
    package: Arc<dyn AsRef<[u8]> + Send + Sync>,
    block_cache: parking_lot::Mutex<CompressedBlockCache>,
}

impl NcaRomFsStorage {
    /// Build the storage from a `RomFS` `location` and the package bytes it
    /// indexes into (typically an `Arc<memmap2::Mmap>` of the NSP).
    #[must_use]
    pub fn new(location: RomFsLocation, package: Arc<dyn AsRef<[u8]> + Send + Sync>) -> Self {
        Self {
            location,
            package,
            block_cache: parking_lot::Mutex::new(CompressedBlockCache::default()),
        }
    }
}

impl DataStorage for NcaRomFsStorage {
    fn size(&self) -> u64 {
        self.location.size
    }

    fn read(&self, offset: u64, buf: &mut [u8]) -> bool {
        let whole: &[u8] = (*self.package).as_ref();
        let Some(nca) =
            whole.get(self.location.nca_offset..self.location.nca_offset + self.location.nca_len)
        else {
            return false;
        };
        if let Some(comp) = &self.location.compressed {
            let mut cache = self.block_cache.lock();
            return comp
                .read_fs_range_cached(&self.location.nca, nca, offset, buf, &mut cache)
                .is_ok();
        }
        self.location
            .nca
            .read_section_fs_range(nca, self.location.section_index, offset, buf)
            .is_ok()
    }
}

/// Reference to a Zstd-compressed `.ncz` inside a mapped `.nsz` package,
/// with a lazy on-disk decompressed cache file for solid Zstd streams so
/// random `RomFS` / `BKTR` reads stay O(1) instead of O(N^2) with zero `unsafe`.
#[derive(Debug, Clone)]
struct NczSliceRef {
    ncz: Ncz,
    ncz_offset: usize,
    ncz_len: usize,
    solid_cache: Arc<OnceLock<Option<std::fs::File>>>,
}

impl NczSliceRef {
    fn new(ncz: Ncz, ncz_offset: usize, ncz_len: usize) -> Self {
        Self {
            ncz,
            ncz_offset,
            ncz_len,
            solid_cache: Arc::new(OnceLock::new()),
        }
    }

    fn read_plaintext_range(&self, package: &[u8], nca_offset: u64, out: &mut [u8]) -> bool {
        let Some(ncz_bytes) = package.get(self.ncz_offset..self.ncz_offset + self.ncz_len) else {
            return false;
        };
        if matches!(self.ncz.compression, NczCompression::Solid { .. }) {
            if let Some(file) = self
                .solid_cache
                .get_or_init(|| materialize_solid_ncz(&self.ncz, ncz_bytes))
            {
                return read_file_exact_at(file, nca_offset, out);
            }
        }
        self.ncz
            .read_decompressed_range(ncz_bytes, nca_offset, out)
            .is_ok()
    }
}

/// Positional thread-safe exact read from an immutable `File` without `unsafe`.
fn read_file_exact_at(file: &std::fs::File, mut offset: u64, mut buf: &mut [u8]) -> bool {
    #[cfg(unix)]
    use std::os::unix::fs::FileExt;
    #[cfg(windows)]
    use std::os::windows::fs::FileExt;

    while !buf.is_empty() {
        #[cfg(windows)]
        let res = file.seek_read(buf, offset);
        #[cfg(unix)]
        let res = file.read_at(buf, offset);
        match res {
            Ok(0) | Err(_) => return false,
            Ok(n) => {
                offset = offset.saturating_add(n as u64);
                buf = &mut buf[n..];
            }
        }
    }
    true
}

/// Decompresses a solid `.ncz` stream once into a deterministic cache file
/// under `%TEMP%/ryujinx_ncz_cache` and opens it read-only.
fn materialize_solid_ncz(ncz: &Ncz, ncz_bytes: &[u8]) -> Option<std::fs::File> {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let prefix_len = ncz_bytes.len().min(4096);
    for &b in &ncz_bytes[..prefix_len] {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    for b in (ncz_bytes.len() as u64)
        .to_le_bytes()
        .into_iter()
        .chain(ncz.uncompressed_size.to_le_bytes())
    {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }

    let cache_dir = std::env::temp_dir().join("ryujinx_ncz_cache");
    std::fs::create_dir_all(&cache_dir).ok()?;
    let final_path = cache_dir.join(format!("ncz_{hash:016x}.raw"));
    let needs_write =
        std::fs::metadata(&final_path).map_or(true, |m| m.len() < ncz.uncompressed_size);

    if needs_write {
        let tmp_path = cache_dir.join(format!("ncz_{hash:016x}.{}.tmp", std::process::id()));
        let file = std::fs::File::create(&tmp_path).ok()?;
        let mut writer = BufWriter::with_capacity(1024 * 1024, file);
        if ncz.decompress_to_writer(ncz_bytes, &mut writer).is_err() {
            let _ = std::fs::remove_file(&tmp_path);
            return None;
        }
        if std::io::Write::flush(&mut writer).is_err() {
            let _ = std::fs::remove_file(&tmp_path);
            return None;
        }
        drop(writer);
        if std::fs::rename(&tmp_path, &final_path).is_err() {
            // Another run may have populated `final_path`; clean up our temp file.
            let _ = std::fs::remove_file(&tmp_path);
        }
    }

    std::fs::File::open(&final_path).ok()
}

/// Location of a BKTR-patched `RomFS` across a base package and an update package.
#[derive(Debug, Clone)]
pub struct BktrRomFsLocation {
    bktr: BktrSection,
    base_nca_offset: usize,
    base_nca_len: usize,
    base_ncz: Option<NczSliceRef>,
    patch_nca_offset: usize,
    patch_nca_len: usize,
    patch_ncz: Option<NczSliceRef>,
    /// Optional FW 14.0.0+ LZ4 compression table layered on top of the BKTR
    /// `IndirectStorage` (matching HOS `CreateStorageByRawStorage`).
    compressed: Option<CompressedSection>,
}

impl BktrRomFsLocation {
    /// Size of the patched `RomFS` in bytes (logical uncompressed size when
    /// `NcaCompressionInfo` is present).
    #[must_use]
    pub const fn size(&self) -> u64 {
        match &self.compressed {
            Some(comp) => comp.fs_size(),
            None => self.bktr.fs_size(),
        }
    }

    /// Number of relocation entries in the BKTR tree.
    #[must_use]
    pub fn relocation_entry_count(&self) -> usize {
        self.bktr.relocation_entry_count()
    }

    /// Number of encryption entries in the BKTR tree.
    #[must_use]
    pub fn encryption_entry_count(&self) -> usize {
        self.bktr.encryption_entry_count()
    }
}

/// On-demand BKTR-patched `RomFS` storage layering an update NCA over a base NCA
/// (plus optional FW 14.0.0+ LZ4 [`CompressedSection`] decompression on top).
pub struct BktrRomFsStorage {
    location: BktrRomFsLocation,
    base_package: Arc<dyn AsRef<[u8]> + Send + Sync>,
    patch_package: Arc<dyn AsRef<[u8]> + Send + Sync>,
    block_cache: parking_lot::Mutex<CompressedBlockCache>,
}

impl BktrRomFsStorage {
    /// Build on-demand patched `RomFS` storage backed by both mapped packages.
    #[must_use]
    pub fn new(
        location: BktrRomFsLocation,
        base_package: Arc<dyn AsRef<[u8]> + Send + Sync>,
        patch_package: Arc<dyn AsRef<[u8]> + Send + Sync>,
    ) -> Self {
        Self {
            location,
            base_package,
            patch_package,
            block_cache: parking_lot::Mutex::new(CompressedBlockCache::default()),
        }
    }
}

impl DataStorage for BktrRomFsStorage {
    fn size(&self) -> u64 {
        self.location.size()
    }

    fn read(&self, offset: u64, buf: &mut [u8]) -> bool {
        let base_whole: &[u8] = (*self.base_package).as_ref();
        let patch_whole: &[u8] = (*self.patch_package).as_ref();
        let base_sec_off = self.location.bktr.base_section_offset();
        let patch_sec_off = self.location.bktr.patch_section_offset();
        let read_bktr = |off: u64, out: &mut [u8]| -> Result<(), NcaError> {
            self.location.bktr.read_fs_range_with_readers(
                off,
                out,
                |phys, slice| {
                    if let Some(ref base_ncz) = self.location.base_ncz {
                        let abs = base_sec_off.checked_add(phys).ok_or(NcaError::Truncated)?;
                        if base_ncz.read_plaintext_range(base_whole, abs, slice) {
                            Ok(())
                        } else {
                            Err(NcaError::Truncated)
                        }
                    } else {
                        let base_nca = base_whole
                            .get(
                                self.location.base_nca_offset
                                    ..self.location.base_nca_offset + self.location.base_nca_len,
                            )
                            .ok_or(NcaError::Truncated)?;
                        self.location
                            .bktr
                            .read_base_nca_range(base_nca, phys, slice)
                    }
                },
                |phys, slice| {
                    if let Some(ref patch_ncz) = self.location.patch_ncz {
                        let abs = patch_sec_off.checked_add(phys).ok_or(NcaError::Truncated)?;
                        if patch_ncz.read_plaintext_range(patch_whole, abs, slice) {
                            Ok(())
                        } else {
                            Err(NcaError::Truncated)
                        }
                    } else {
                        let patch_nca = patch_whole
                            .get(
                                self.location.patch_nca_offset
                                    ..self.location.patch_nca_offset + self.location.patch_nca_len,
                            )
                            .ok_or(NcaError::Truncated)?;
                        self.location
                            .bktr
                            .read_patch_ctrex_range(patch_nca, phys, slice)
                    }
                },
            )
        };
        if let Some(comp) = &self.location.compressed {
            let mut cache = self.block_cache.lock();
            return comp
                .read_range_with_reader(offset, buf, &mut cache, read_bktr)
                .is_ok();
        }
        read_bktr(offset, buf).is_ok()
    }
}

/// Location of a Zstd-compressed `.ncz` `RomFS` inside an `.nsz` package.
#[derive(Debug, Clone)]
pub struct NczRomFsLocation {
    nca: Nca,
    section_index: usize,
    slice: NczSliceRef,
    fs_nca_offset: u64,
    size: u64,
}

/// On-demand `RomFS` storage over an `.ncz` inside a mapped `.nsz` package.
pub struct NczRomFsStorage {
    location: NczRomFsLocation,
    package: Arc<dyn AsRef<[u8]> + Send + Sync>,
}

impl NczRomFsStorage {
    /// Build on-demand storage for an `.ncz` `RomFS`.
    #[must_use]
    pub fn new(location: NczRomFsLocation, package: Arc<dyn AsRef<[u8]> + Send + Sync>) -> Self {
        Self { location, package }
    }
}

impl DataStorage for NczRomFsStorage {
    fn size(&self) -> u64 {
        self.location.size
    }

    fn read(&self, offset: u64, buf: &mut [u8]) -> bool {
        let len = u64::try_from(buf.len()).unwrap_or(u64::MAX);
        if offset.saturating_add(len) > self.location.size {
            return false;
        }
        let whole: &[u8] = (*self.package).as_ref();
        // NCZ stores CTR-encrypted sections as plaintext after decompression!
        let abs = self.location.fs_nca_offset.saturating_add(offset);
        self.location.slice.read_plaintext_range(whole, abs, buf)
    }
}

/// On-demand `RomFS` storage over a plain uncompressed slice (e.g. NRO `ASET`).
pub struct SliceRomFsStorage {
    offset: usize,
    len: usize,
    package: Arc<dyn AsRef<[u8]> + Send + Sync>,
}

impl SliceRomFsStorage {
    /// Build storage backed by `package[offset..offset + len]`.
    #[must_use]
    pub fn new(offset: usize, len: usize, package: Arc<dyn AsRef<[u8]> + Send + Sync>) -> Self {
        Self {
            offset,
            len,
            package,
        }
    }
}

impl DataStorage for SliceRomFsStorage {
    fn size(&self) -> u64 {
        self.len as u64
    }

    fn read(&self, offset: u64, buf: &mut [u8]) -> bool {
        let Ok(off) = usize::try_from(offset) else {
            return false;
        };
        let Some(end) = off.checked_add(buf.len()) else {
            return false;
        };
        if end > self.len {
            return false;
        }
        let whole: &[u8] = (*self.package).as_ref();
        let Some(src) = whole.get(self.offset + off..self.offset + end) else {
            return false;
        };
        buf.copy_from_slice(src);
        true
    }
}

/// Load an application from an NSP package's bytes (typically a memory-mapped
/// file), laying out its program `ExeFS` at guest base `base`.
///
/// Imports every ticket's common title key into `key_set` (so title-key-crypto
/// NCAs decrypt), selects the **Application** content-meta, and builds a
/// [`ProgramImage`] from the program NCA it names. Mirrors C#
/// `ProcessLoader.LoadNsp`.
///
/// # Errors
///
/// Returns an [`AppLoadError`] if the package/meta/program NCA is malformed,
/// absent, or cannot be decrypted (e.g. a missing title key).
pub fn load_application_from_nsp(
    nsp_data: &[u8],
    key_set: &mut KeySet,
    base: u64,
) -> Result<ApplicationImage, AppLoadError> {
    load_application_from_nsp_at_index(nsp_data, key_set, base, 0)
}

/// Load a specific sub-program (`program_index`, matching CNMT `id_offset`)
/// from a Nintendo Submission Package (`.nsp`).
///
/// Multi-program titles such as *Super Mario 3D All-Stars* store the launcher
/// at `program_index = 0` and each bundled game at `1, 2, 3, ...`.
///
/// # Errors
///
/// Returns an [`AppLoadError`] if the package/meta/program NCA is malformed,
/// absent, or cannot be decrypted.
pub fn load_application_from_nsp_at_index(
    nsp_data: &[u8],
    key_set: &mut KeySet,
    base: u64,
    program_index: u8,
) -> Result<ApplicationImage, AppLoadError> {
    let nsp = Nsp::read(nsp_data).map_err(|e| AppLoadError::Nsp(e.to_string()))?;

    // 1. Import each ticket's common title key (keyed by rights id), so the
    //    program NCA's title-key-crypto sections decrypt. (No-op for packages
    //    whose NCAs use plain key-area crypto.)
    for entry in nsp.ticket_entries() {
        let Some(bytes) = nsp.open(nsp_data, &entry.name) else {
            continue;
        };
        let Ok(ticket) = Ticket::read(bytes) else {
            continue;
        };
        if let Some(key) = ticket.common_title_key() {
            key_set.add_title_key(ticket.rights_id, key);
        }
    }

    // 2. The Application content-meta (ignore Patch/AddOnContent metas a package
    //    may also carry).
    let cnmt = nsp
        .nca_entries()
        .filter(|e| e.name.ends_with(".cnmt.nca"))
        .filter_map(|e| nsp.open(nsp_data, &e.name))
        .filter_map(|data| parse_meta_nca(data, key_set))
        .find(|cnmt| cnmt.meta_type == ContentMetaType::Application)
        .ok_or(AppLoadError::NoApplicationMeta)?;

    // 3. The program NCA at `program_index` (fallback to first program when index == 0).
    let program_entry = cnmt
        .content_of_index(ContentType::Program, program_index)
        .or_else(|| {
            (program_index == 0)
                .then(|| cnmt.content_of(ContentType::Program))
                .flatten()
        })
        .ok_or(AppLoadError::NoProgram)?;
    let program_nca_name = program_entry.nca_file_name();
    let program_nca_data = nsp
        .open(nsp_data, &program_nca_name)
        .ok_or_else(|| AppLoadError::ProgramNcaMissing(program_nca_name.clone()))?;
    let program_nca =
        Nca::read(program_nca_data, key_set).map_err(|e| AppLoadError::Nca(e.to_string()))?;
    let title_id = if program_index == 0 || program_nca.title_id == 0 {
        cnmt.title_id | u64::from(program_index)
    } else {
        program_nca.title_id
    };

    // 4. Lay out the ExeFS (NSOs + NPDM) -- the only part decrypted here.
    let program = ProgramImage::from_program_nca(&program_nca, program_nca_data, base)?;

    // 5. Record where the program's RomFS lives so the data-storage layer can
    //    read it on demand (the multi-GB section is never decrypted here). The
    //    NCA bytes are a sub-slice of `nsp_data`, so its package offset is the
    //    distance between the two slice starts.
    let romfs = build_romfs_location(&program_nca, program_nca_data, nsp_data);

    let (control, icon_jpeg) = cnmt
        .content_of_index(ContentType::Control, program_index)
        .or_else(|| cnmt.content_of(ContentType::Control))
        .and_then(|entry| nsp.open(nsp_data, &entry.nca_file_name()))
        .map_or((None, None), |data| {
            read_control_nacp_and_icon(data, key_set)
        });

    Ok(ApplicationImage {
        program,
        title_id,
        romfs,
        romfs_from_update: false,
        ncz_romfs: None,
        bktr_romfs: None,
        slice_romfs: None,
        control,
        icon_jpeg,
    })
}

/// Load an application from an XCI gamecard image's bytes (typically memory-mapped),
/// laying out its program `ExeFS` at guest base `base`. Mirrors C# `ProcessLoader.LoadXci`.
///
/// # Errors
///
/// Returns an [`AppLoadError`] if the XCI or its secure partition NCAs are malformed.
pub fn load_application_from_xci(
    xci_data: &[u8],
    key_set: &mut KeySet,
    base: u64,
) -> Result<ApplicationImage, AppLoadError> {
    load_application_from_xci_at_index(xci_data, key_set, base, 0)
}

/// Load a specific sub-program (`program_index`, matching CNMT `id_offset`)
/// from an XCI gamecard image.
///
/// # Errors
///
/// Returns an [`AppLoadError`] if the XCI or its secure partition NCAs are malformed.
pub fn load_application_from_xci_at_index(
    xci_data: &[u8],
    key_set: &mut KeySet,
    base: u64,
    program_index: u8,
) -> Result<ApplicationImage, AppLoadError> {
    let xci = Xci::read(xci_data).map_err(|e| AppLoadError::Xci(e.to_string()))?;

    // Import any tickets bundled inside the secure partition (rare on cart dumps,
    // present on custom XCIs).
    for entry in xci.entries() {
        if Path::new(&entry.name)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("tik"))
        {
            if let Some(bytes) = xci.open(xci_data, &entry.name) {
                if let Ok(ticket) = Ticket::read(bytes) {
                    if let Some(key) = ticket.common_title_key() {
                        key_set.add_title_key(ticket.rights_id, key);
                    }
                }
            }
        }
    }

    let cnmt = xci
        .nca_entries()
        .filter(|e| e.name.ends_with(".cnmt.nca"))
        .filter_map(|e| xci.open(xci_data, &e.name))
        .filter_map(|data| parse_meta_nca(data, key_set))
        .find(|cnmt| cnmt.meta_type == ContentMetaType::Application)
        .ok_or(AppLoadError::NoApplicationMeta)?;

    let program_entry = cnmt
        .content_of_index(ContentType::Program, program_index)
        .or_else(|| {
            (program_index == 0)
                .then(|| cnmt.content_of(ContentType::Program))
                .flatten()
        })
        .ok_or(AppLoadError::NoProgram)?;
    let program_nca_name = program_entry.nca_file_name();
    let program_nca_data = xci
        .open(xci_data, &program_nca_name)
        .ok_or_else(|| AppLoadError::ProgramNcaMissing(program_nca_name.clone()))?;
    let program_nca =
        Nca::read(program_nca_data, key_set).map_err(|e| AppLoadError::Nca(e.to_string()))?;
    let title_id = if program_index == 0 || program_nca.title_id == 0 {
        cnmt.title_id | u64::from(program_index)
    } else {
        program_nca.title_id
    };

    let program = ProgramImage::from_program_nca(&program_nca, program_nca_data, base)?;

    let romfs = build_romfs_location(&program_nca, program_nca_data, xci_data);

    let (control, icon_jpeg) = cnmt
        .content_of_index(ContentType::Control, program_index)
        .or_else(|| cnmt.content_of(ContentType::Control))
        .and_then(|entry| xci.open(xci_data, &entry.nca_file_name()))
        .map_or((None, None), |data| {
            read_control_nacp_and_icon(data, key_set)
        });

    Ok(ApplicationImage {
        program,
        title_id,
        romfs,
        romfs_from_update: false,
        ncz_romfs: None,
        bktr_romfs: None,
        slice_romfs: None,
        control,
        icon_jpeg,
    })
}

/// Load an application from a Zstd-compressed `.nsz` package's bytes.
///
/// Decompresses only the `ExeFS` prefix of the `.ncz` program archive (so multi-GB
/// `RomFS` payloads are never decompressed at load time) and records an on-demand
/// [`NczRomFsLocation`] for `RomFS` reads.
///
/// # Errors
///
/// Returns [`AppLoadError`] if the NSZ/NCZ container or NCA fails to parse.
pub fn load_application_from_nsz(
    nsz_data: &[u8],
    key_set: &mut KeySet,
    base: u64,
) -> Result<ApplicationImage, AppLoadError> {
    load_application_from_nsz_at_index(nsz_data, key_set, base, 0)
}

/// Load a specific sub-program (`program_index`, matching CNMT `id_offset`)
/// from a `.nsp` or `.nsz` package.
///
/// # Errors
///
/// Returns [`AppLoadError`] if the NSZ/NCZ container or NCA fails to parse.
pub fn load_application_from_nsz_at_index(
    nsz_data: &[u8],
    key_set: &mut KeySet,
    base: u64,
    program_index: u8,
) -> Result<ApplicationImage, AppLoadError> {
    let nsz = Nsz::read(nsz_data).map_err(|e| AppLoadError::Nsz(e.to_string()))?;

    for entry in nsz.ticket_entries() {
        if let Some(bytes) = nsz.open(nsz_data, &entry.name) {
            if let Ok(ticket) = Ticket::read(bytes) {
                if let Some(key) = ticket.common_title_key() {
                    key_set.add_title_key(ticket.rights_id, key);
                }
            }
        }
    }

    let cnmt = nsz
        .nca_entries()
        .filter(|e| e.name.ends_with(".cnmt.nca"))
        .filter_map(|e| nsz.open(nsz_data, &e.name))
        .filter_map(|data| parse_meta_nca(data, key_set))
        .find(|cnmt| cnmt.meta_type == ContentMetaType::Application)
        .ok_or(AppLoadError::NoApplicationMeta)?;

    let program_entry = cnmt
        .content_of_index(ContentType::Program, program_index)
        .or_else(|| {
            (program_index == 0)
                .then(|| cnmt.content_of(ContentType::Program))
                .flatten()
        })
        .ok_or(AppLoadError::NoProgram)?;
    let program_nca_name = program_entry.nca_file_name();
    let (is_ncz, program_raw) = nsz
        .open_nca_or_ncz(nsz_data, &program_nca_name)
        .ok_or_else(|| AppLoadError::ProgramNcaMissing(program_nca_name.clone()))?;

    let (control, icon_jpeg) =
        read_nsz_control_at_index(&nsz, nsz_data, key_set, &cnmt, program_index);

    if !is_ncz {
        let program_nca =
            Nca::read(program_raw, key_set).map_err(|e| AppLoadError::Nca(e.to_string()))?;
        let title_id = if program_index == 0 || program_nca.title_id == 0 {
            cnmt.title_id | u64::from(program_index)
        } else {
            program_nca.title_id
        };
        let program = ProgramImage::from_program_nca(&program_nca, program_raw, base)?;
        let romfs = build_romfs_location(&program_nca, program_raw, nsz_data);
        return Ok(ApplicationImage {
            program,
            title_id,
            romfs,
            romfs_from_update: false,
            ncz_romfs: None,
            bktr_romfs: None,
            slice_romfs: None,
            control,
            icon_jpeg,
        });
    }

    // NCZ: first 0x4000 bytes are the raw uncompressed NCA header.
    let program_nca =
        Nca::read(program_raw, key_set).map_err(|e| AppLoadError::Nca(e.to_string()))?;
    let title_id = if program_index == 0 || program_nca.title_id == 0 {
        cnmt.title_id | u64::from(program_index)
    } else {
        program_nca.title_id
    };
    let ncz = Ncz::parse(program_raw).map_err(|e| AppLoadError::Nsz(e.to_string()))?;
    let exefs_sec = program_nca
        .sections
        .iter()
        .find(|s| s.fs_type == FsType::PartitionFs)
        .ok_or(LoaderError::NoExeFs)?;
    let exefs_abs = exefs_sec.offset.saturating_add(exefs_sec.data_offset);
    let exefs_len = usize::try_from(exefs_sec.data_size)
        .map_err(|_| AppLoadError::Nsz("ExeFS too large".to_owned()))?;
    let mut exefs_bytes = vec![0u8; exefs_len];
    // NCZ stores CTR-encrypted sections as plaintext directly in the Zstd stream!
    ncz.read_decompressed_range(program_raw, exefs_abs, &mut exefs_bytes)
        .map_err(|e| AppLoadError::Nsz(e.to_string()))?;
    let program = ProgramImage::from_exefs_bytes(&exefs_bytes, base, &[])?;

    let ncz_romfs = program_nca.romfs_section_index().and_then(|sec_idx| {
        let sec = program_nca.sections.iter().find(|s| s.index == sec_idx)?;
        let ncz_offset = program_raw.as_ptr().addr() - nsz_data.as_ptr().addr();
        Some(NczRomFsLocation {
            nca: program_nca.clone(),
            section_index: sec_idx,
            slice: NczSliceRef::new(ncz.clone(), ncz_offset, program_raw.len()),
            fs_nca_offset: sec.offset.saturating_add(sec.data_offset),
            size: sec.data_size,
        })
    });

    Ok(ApplicationImage {
        program,
        title_id,
        romfs: None,
        romfs_from_update: false,
        ncz_romfs,
        bktr_romfs: None,
        slice_romfs: None,
        control,
        icon_jpeg,
    })
}

/// Load a standalone homebrew `.nro` executable (plus optional `ASET` NACP,
/// icon, and embedded `RomFS`).
///
/// # Errors
///
/// Returns [`AppLoadError::Executable`] if the `.nro` header is invalid.
pub fn load_application_from_nro(
    nro_data: &[u8],
    base: u64,
) -> Result<ApplicationImage, AppLoadError> {
    let nro = Nro::read(nro_data).map_err(|e| AppLoadError::Executable(e.to_string()))?;
    let program = ProgramImage::from_nro(&nro, base);
    let (control, icon_jpeg, slice_romfs) = nro.assets(nro_data).map_or((None, None, None), |a| {
        let icon = a.icon.map(<[u8]>::to_vec);
        let nacp = a.nacp.and_then(|b| Nacp::from_bytes(b).ok());
        let romfs = a
            .romfs
            .map(|r| (r.as_ptr().addr() - nro_data.as_ptr().addr(), r.len()));
        (nacp, icon, romfs)
    });
    Ok(ApplicationImage {
        program,
        title_id: 0x0100_0000_0000_100D,
        romfs: None,
        romfs_from_update: false,
        ncz_romfs: None,
        bktr_romfs: None,
        slice_romfs,
        control,
        icon_jpeg,
    })
}

/// Load a standalone bare `.nso` executable.
///
/// # Errors
///
/// Returns [`AppLoadError::Executable`] if the `.nso` fails to parse.
pub fn load_application_from_nso(
    nso_data: &[u8],
    base: u64,
) -> Result<ApplicationImage, AppLoadError> {
    let nso = Nso::read(nso_data).map_err(|e| AppLoadError::Executable(e.to_string()))?;
    let program = ProgramImage::from_nso(&nso, base);
    Ok(ApplicationImage {
        program,
        title_id: 0,
        romfs: None,
        romfs_from_update: false,
        ncz_romfs: None,
        bktr_romfs: None,
        slice_romfs: None,
        control: None,
        icon_jpeg: None,
    })
}

/// Validates that a Patch CNMT's `title_id` targets the same base application
/// as `base_title_id` (upper 52 bits must match; Horizon derives patch title
/// IDs as `(base_title_id & !0xFFF) | 0x800`).
const fn validate_update_title_id(
    base_title_id: u64,
    patch_title_id: u64,
) -> Result<(), AppLoadError> {
    if (base_title_id & !0xFFF) != (patch_title_id & !0xFFF) {
        return Err(AppLoadError::UpdateTitleMismatch {
            base_title_id,
            update_title_id: patch_title_id,
        });
    }
    Ok(())
}

/// Load a base NSP, XCI, or NSZ application layered with an update (Patch) NSP or NSZ.
///
/// Uses the update's `ExeFS` (`NSO`s + `main.npdm`), the update's `Control`
/// NACP + icon, and layers the update's BKTR `RomFS` section over the base
/// program NCA/NCZ's `RomFS` section via [`BktrRomFsLocation`].
///
/// # Errors
///
/// Returns [`AppLoadError`] if either package is malformed or missing its meta/program NCA.
#[allow(clippy::too_many_lines)]
pub fn load_application_with_update(
    base_data: &[u8],
    base_is_xci: bool,
    update_nsp_data: &[u8],
    key_set: &mut KeySet,
    base: u64,
) -> Result<ApplicationImage, AppLoadError> {
    load_application_with_update_at_index(base_data, base_is_xci, update_nsp_data, key_set, base, 0)
}

/// Load a specific sub-program (`program_index`, matching CNMT `id_offset`) of
/// a base NSP/XCI/NSZ layered with an update (Patch) NSP/NSZ.
///
/// If the update patch does not contain a Program NCA for `program_index`,
/// returns the unpatched base sub-program (still applying any updated Control
/// NACP metadata when present).
///
/// # Errors
///
/// Returns [`AppLoadError`] if either package is malformed or missing its meta/program NCA.
#[allow(clippy::too_many_lines)]
pub fn load_application_with_update_at_index(
    base_data: &[u8],
    base_is_xci: bool,
    update_nsp_data: &[u8],
    key_set: &mut KeySet,
    base: u64,
    program_index: u8,
) -> Result<ApplicationImage, AppLoadError> {
    // 1. Load base application first (populates base tickets + base Program NCA/NCZ RomFS).
    let base_app = if base_is_xci {
        load_application_from_xci_at_index(base_data, key_set, base, program_index)?
    } else {
        // `load_application_from_nsz_at_index` handles both plain `.nca` (NSP) and `.ncz` (NSZ)!
        load_application_from_nsz_at_index(base_data, key_set, base, program_index)?
    };

    // 2. Open update NSP/NSZ, import update tickets, and find its Patch CNMT.
    let upd_nsz = Nsz::read(update_nsp_data).map_err(|e| AppLoadError::Nsp(e.to_string()))?;
    for entry in upd_nsz.ticket_entries() {
        if let Some(bytes) = upd_nsz.open(update_nsp_data, &entry.name) {
            if let Ok(ticket) = Ticket::read(bytes) {
                if let Some(key) = ticket.common_title_key() {
                    key_set.add_title_key(ticket.rights_id, key);
                }
            }
        }
    }
    let patch_cnmt = upd_nsz
        .nca_entries()
        .filter(|e| e.name.ends_with(".cnmt.nca"))
        .filter_map(|e| upd_nsz.open(update_nsp_data, &e.name))
        .filter_map(|data| parse_meta_nca(data, key_set))
        .find(|cnmt| cnmt.meta_type == ContentMetaType::Patch)
        .ok_or(AppLoadError::NoPatchMeta)?;
    validate_update_title_id(base_app.title_id, patch_cnmt.title_id)?;

    let (upd_control, upd_icon) = read_nsz_control_at_index(
        &upd_nsz,
        update_nsp_data,
        key_set,
        &patch_cnmt,
        program_index,
    );

    let Some(patch_prog_entry) = patch_cnmt
        .content_of_index(ContentType::Program, program_index)
        .or_else(|| {
            (program_index == 0)
                .then(|| patch_cnmt.content_of(ContentType::Program))
                .flatten()
        })
    else {
        // Update patch only touches other sub-program indices; keep this base sub-program.
        return Ok(ApplicationImage {
            control: upd_control.or(base_app.control),
            icon_jpeg: upd_icon.or(base_app.icon_jpeg),
            ..base_app
        });
    };
    let patch_prog_name = patch_prog_entry.nca_file_name();
    let (patch_is_ncz, patch_prog_data) = upd_nsz
        .open_nca_or_ncz(update_nsp_data, &patch_prog_name)
        .ok_or_else(|| AppLoadError::ProgramNcaMissing(patch_prog_name.clone()))?;
    let patch_prog_nca =
        Nca::read(patch_prog_data, key_set).map_err(|e| AppLoadError::Nca(e.to_string()))?;
    let patch_ncz_ref = if patch_is_ncz {
        let ncz = Ncz::parse(patch_prog_data).map_err(|e| AppLoadError::Nsz(e.to_string()))?;
        let ncz_offset = patch_prog_data.as_ptr().addr() - update_nsp_data.as_ptr().addr();
        Some(NczSliceRef::new(ncz, ncz_offset, patch_prog_data.len()))
    } else {
        None
    };

    // 3. Decrypt updated ExeFS (falls back to base ExeFS if patch NCA/NCZ omits ExeFS).
    let program = if let Some(exefs_sec) = patch_prog_nca
        .sections
        .iter()
        .find(|s| s.fs_type == FsType::PartitionFs)
    {
        if let Some(ref patch_ncz) = patch_ncz_ref {
            let exefs_abs = exefs_sec.offset.saturating_add(exefs_sec.data_offset);
            let exefs_len = usize::try_from(exefs_sec.data_size)
                .map_err(|_| AppLoadError::Nsz("Update ExeFS too large".to_owned()))?;
            let mut exefs_bytes = vec![0u8; exefs_len];
            if !patch_ncz.read_plaintext_range(update_nsp_data, exefs_abs, &mut exefs_bytes) {
                return Err(AppLoadError::Nsz(
                    "failed to decompress update NCZ ExeFS".to_owned(),
                ));
            }
            ProgramImage::from_exefs_bytes(&exefs_bytes, base, &[])?
        } else {
            ProgramImage::from_program_nca(&patch_prog_nca, patch_prog_data, base)?
        }
    } else {
        base_app.program
    };

    // 4. Pair BKTR RomFS over base RomFS (or use full update RomFS if non-BKTR CTR).
    let mut romfs = base_app.romfs.clone();
    let mut ncz_romfs = base_app.ncz_romfs.clone();
    let mut romfs_from_update = false;
    let mut bktr_romfs = None;
    if let Some(patch_romfs_idx) = patch_prog_nca.romfs_section_index() {
        let patch_sec = patch_prog_nca
            .sections
            .iter()
            .find(|s| s.index == patch_romfs_idx);
        if let Some(patch_sec) = patch_sec.filter(|s| s.encryption == EncryptionType::Bktr) {
            let (base_nca_ref, base_sec_idx, base_nca_offset, base_nca_len, base_ncz_slice) =
                if let Some(base_loc) = base_app.romfs.as_ref() {
                    (
                        &base_loc.nca,
                        base_loc.section_index,
                        base_loc.nca_offset,
                        base_loc.nca_len,
                        None,
                    )
                } else if let Some(base_ncz_loc) = base_app.ncz_romfs.as_ref() {
                    (
                        &base_ncz_loc.nca,
                        base_ncz_loc.section_index,
                        0,
                        0,
                        Some(base_ncz_loc.slice.clone()),
                    )
                } else {
                    return Err(AppLoadError::Bktr(
                        "base application has no RomFS section to patch".to_owned(),
                    ));
                };

            let bktr = if let Some(ref patch_ncz) = patch_ncz_ref {
                BktrSection::open_with_plaintext_reader(
                    &patch_prog_nca,
                    patch_romfs_idx,
                    base_nca_ref,
                    base_sec_idx,
                    |abs, out| {
                        if patch_ncz.read_plaintext_range(update_nsp_data, abs, out) {
                            Ok(())
                        } else {
                            Err(NcaError::Truncated)
                        }
                    },
                )
                .map_err(|e| AppLoadError::Bktr(e.to_string()))?
            } else {
                patch_prog_nca
                    .open_bktr_section(patch_prog_data, patch_romfs_idx, base_nca_ref, base_sec_idx)
                    .map_err(|e| AppLoadError::Bktr(e.to_string()))?
            };

            let base_sec_off = bktr.base_section_offset();
            let patch_sec_off = bktr.patch_section_offset();
            let compressed = patch_sec
                .compression_info
                .map(|info| {
                    CompressedSection::open_with_reader(patch_romfs_idx, info, |off, out| {
                        bktr.read_fs_range_with_readers(
                            off,
                            out,
                            |phys, slice| {
                                if let Some(ref base_ncz) = base_ncz_slice {
                                    let abs = base_sec_off
                                        .checked_add(phys)
                                        .ok_or(NcaError::Truncated)?;
                                    if base_ncz.read_plaintext_range(base_data, abs, slice) {
                                        Ok(())
                                    } else {
                                        Err(NcaError::Truncated)
                                    }
                                } else {
                                    let base_nca_bytes = base_data
                                        .get(base_nca_offset..base_nca_offset + base_nca_len)
                                        .ok_or(NcaError::Truncated)?;
                                    bktr.read_base_nca_range(base_nca_bytes, phys, slice)
                                }
                            },
                            |phys, slice| {
                                if let Some(ref patch_ncz) = patch_ncz_ref {
                                    let abs = patch_sec_off
                                        .checked_add(phys)
                                        .ok_or(NcaError::Truncated)?;
                                    if patch_ncz.read_plaintext_range(update_nsp_data, abs, slice) {
                                        Ok(())
                                    } else {
                                        Err(NcaError::Truncated)
                                    }
                                } else {
                                    bktr.read_patch_ctrex_range(patch_prog_data, phys, slice)
                                }
                            },
                        )
                    })
                })
                .transpose()
                .map_err(|e| AppLoadError::Bktr(e.to_string()))?;

            let patch_nca_offset =
                patch_prog_data.as_ptr().addr() - update_nsp_data.as_ptr().addr();
            bktr_romfs = Some(BktrRomFsLocation {
                bktr,
                base_nca_offset,
                base_nca_len,
                base_ncz: base_ncz_slice,
                patch_nca_offset,
                patch_nca_len: patch_prog_data.len(),
                patch_ncz: patch_ncz_ref,
                compressed,
            });
            romfs = None;
            ncz_romfs = None;
        } else if let Some(patch_sec) = patch_sec {
            if let Some(patch_ncz) = patch_ncz_ref {
                ncz_romfs = Some(NczRomFsLocation {
                    nca: patch_prog_nca.clone(),
                    section_index: patch_romfs_idx,
                    slice: patch_ncz,
                    fs_nca_offset: patch_sec.offset.saturating_add(patch_sec.data_offset),
                    size: patch_sec.data_size,
                });
                romfs = None;
                romfs_from_update = true;
            } else if let Some(loc) =
                build_romfs_location(&patch_prog_nca, patch_prog_data, update_nsp_data)
            {
                romfs = Some(loc);
                ncz_romfs = None;
                romfs_from_update = true;
            }
        }
    }

    // 5. Prefer update's Control NACP + icon when present (already read above).
    Ok(ApplicationImage {
        program,
        title_id: base_app.title_id,
        romfs,
        romfs_from_update,
        ncz_romfs,
        bktr_romfs,
        slice_romfs: None,
        control: upd_control.or(base_app.control),
        icon_jpeg: upd_icon.or(base_app.icon_jpeg),
    })
}

/// Lightweight metadata scanner for the game library (never decrypts `ExeFS` or
/// `RomFS` -- only reads CNMT + small Control NCA or NRO `ASET`).
#[must_use]
pub fn scan_package_metadata(
    path: &Path,
    data: &[u8],
    key_set: &mut KeySet,
) -> Option<TitleMetadata> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)?;
    let fallback_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Unknown")
        .to_owned();

    match ext.as_str() {
        "nro" => {
            let nro = Nro::read(data).ok()?;
            let assets = nro.assets(data);
            let nacp = assets
                .and_then(|a| a.nacp)
                .and_then(|b| Nacp::from_bytes(b).ok());
            let icon_jpeg = assets.and_then(|a| a.icon).map(<[u8]>::to_vec);
            Some(TitleMetadata {
                title_id: 0,
                name: nacp
                    .as_ref()
                    .and_then(Nacp::first_named_title)
                    .map_or(fallback_name, |t| t.name.clone()),
                publisher: nacp
                    .as_ref()
                    .and_then(Nacp::first_named_title)
                    .map(|t| t.publisher.clone())
                    .unwrap_or_default(),
                display_version: nacp
                    .as_ref()
                    .map(|n| n.display_version().to_owned())
                    .unwrap_or_default(),
                format: "NRO",
                icon_jpeg,
            })
        }
        "nso" => {
            let _ = Nso::read(data).ok()?;
            Some(TitleMetadata {
                title_id: 0,
                name: fallback_name,
                publisher: String::new(),
                display_version: String::new(),
                format: "NSO",
                icon_jpeg: None,
            })
        }
        "xci" => {
            let xci = Xci::read(data).ok()?;
            let cnmt = xci
                .nca_entries()
                .filter(|e| e.name.ends_with(".cnmt.nca"))
                .filter_map(|e| xci.open(data, &e.name))
                .filter_map(|b| parse_meta_nca(b, key_set))
                .find(|c| c.meta_type == ContentMetaType::Application)?;
            let (nacp, icon_jpeg) = cnmt
                .content_of(ContentType::Control)
                .and_then(|e| xci.open(data, &e.nca_file_name()))
                .map_or((None, None), |b| read_control_nacp_and_icon(b, key_set));
            Some(metadata_from_control(
                cnmt.title_id,
                nacp.as_ref(),
                icon_jpeg,
                "XCI",
                fallback_name,
            ))
        }
        "nsp" | "nsz" => {
            let format = if ext == "nsz" { "NSZ" } else { "NSP" };
            let nsz = Nsz::read(data).ok()?;
            for entry in nsz.ticket_entries() {
                if let Some(bytes) = nsz.open(data, &entry.name) {
                    if let Ok(ticket) = Ticket::read(bytes) {
                        if let Some(key) = ticket.common_title_key() {
                            key_set.add_title_key(ticket.rights_id, key);
                        }
                    }
                }
            }
            let cnmt = nsz
                .nca_entries()
                .filter(|e| e.name.ends_with(".cnmt.nca"))
                .filter_map(|e| nsz.open(data, &e.name))
                .filter_map(|b| parse_meta_nca(b, key_set))
                .find(|c| c.meta_type == ContentMetaType::Application)?;
            let (nacp, icon_jpeg) = cnmt
                .content_of(ContentType::Control)
                .and_then(|e| nsz.open_nca_or_ncz(data, &e.nca_file_name()))
                .and_then(|(is_ncz, b)| {
                    if is_ncz {
                        let ncz = Ncz::parse(b).ok()?;
                        let len = usize::try_from(ncz.uncompressed_size).ok()?;
                        let raw = ncz.reconstruct_nca_prefix(b, len).ok()?;
                        Some(read_control_nacp_and_icon(&raw, key_set))
                    } else {
                        Some(read_control_nacp_and_icon(b, key_set))
                    }
                })
                .unwrap_or((None, None));
            Some(metadata_from_control(
                cnmt.title_id,
                nacp.as_ref(),
                icon_jpeg,
                format,
                fallback_name,
            ))
        }
        _ => None,
    }
}

fn metadata_from_control(
    title_id: u64,
    nacp: Option<&Nacp>,
    icon_jpeg: Option<Vec<u8>>,
    format: &'static str,
    fallback_name: String,
) -> TitleMetadata {
    TitleMetadata {
        title_id,
        name: nacp
            .and_then(Nacp::first_named_title)
            .map_or(fallback_name, |t| t.name.clone()),
        publisher: nacp
            .and_then(Nacp::first_named_title)
            .map(|t| t.publisher.clone())
            .unwrap_or_default(),
        display_version: nacp
            .map(|n| n.display_version().to_owned())
            .unwrap_or_default(),
        format,
        icon_jpeg,
    }
}

/// Read Control NCA NACP + icon from an NSZ package (handling `.nca` or `.ncz`).
fn read_nsz_control_at_index(
    nsz: &Nsz,
    nsz_data: &[u8],
    key_set: &KeySet,
    cnmt: &ryujinx_libhac::cnmt::Cnmt,
    program_index: u8,
) -> (Option<Nacp>, Option<Vec<u8>>) {
    cnmt.content_of_index(ContentType::Control, program_index)
        .or_else(|| cnmt.content_of(ContentType::Control))
        .and_then(|entry| nsz.open_nca_or_ncz(nsz_data, &entry.nca_file_name()))
        .and_then(|(ctrl_ncz, data)| {
            if ctrl_ncz {
                let ncz = Ncz::parse(data).ok()?;
                let full = usize::try_from(ncz.uncompressed_size).ok()?;
                let raw = ncz.reconstruct_nca_prefix(data, full).ok()?;
                Some(read_control_nacp_and_icon(&raw, key_set))
            } else {
                Some(read_control_nacp_and_icon(data, key_set))
            }
        })
        .unwrap_or((None, None))
}

/// Read `control.nacp` and the first `icon_*.dat` JPEG from a Control NCA's `RomFS`.
fn read_control_nacp_and_icon(
    nca_data: &[u8],
    key_set: &KeySet,
) -> (Option<Nacp>, Option<Vec<u8>>) {
    let Ok(nca) = Nca::read(nca_data, key_set) else {
        return (None, None);
    };
    let Some(section) = nca.sections.iter().find(|s| s.fs_type == FsType::RomFs) else {
        return (None, None);
    };
    let Ok(romfs_bytes) = nca.decrypt_section_fs(nca_data, section.index) else {
        return (None, None);
    };
    let Ok(romfs) = RomFs::read(&romfs_bytes) else {
        return (None, None);
    };
    let nacp = romfs
        .open(&romfs_bytes, "/control.nacp")
        .or_else(|| romfs.open(&romfs_bytes, "control.nacp"))
        .and_then(|b| Nacp::from_bytes(b).ok());
    let icon = [
        "/icon_AmericanEnglish.dat",
        "/icon_BritishEnglish.dat",
        "/icon_Japanese.dat",
        "icon_AmericanEnglish.dat",
    ]
    .iter()
    .find_map(|p| romfs.open(&romfs_bytes, p))
    .map(<[u8]>::to_vec);
    (nacp, icon)
}

/// Loads an Add-On Content (DLC) `.nsp` package, returning its 64-bit AOC title
/// ID and optional on-demand [`RomFsLocation`] for its `PublicData`/`Data` NCA.
///
/// # Errors
///
/// Returns [`AppLoadError`] if the NSP container or `AddOnContent` CNMT/NCA fails
/// to parse.
pub fn load_dlc_from_nsp(
    nsp_data: &[u8],
    key_set: &mut KeySet,
) -> Result<(u64, Option<RomFsLocation>), AppLoadError> {
    let nsp = Nsp::read(nsp_data).map_err(|e| AppLoadError::Nsp(e.to_string()))?;

    for entry in nsp.ticket_entries() {
        if let Some(bytes) = nsp.open(nsp_data, &entry.name) {
            if let Ok(ticket) = Ticket::read(bytes) {
                if let Some(key) = ticket.common_title_key() {
                    key_set.add_title_key(ticket.rights_id, key);
                }
            }
        }
    }

    let cnmt = nsp
        .nca_entries()
        .filter(|e| e.name.ends_with(".cnmt.nca"))
        .filter_map(|e| nsp.open(nsp_data, &e.name))
        .filter_map(|data| parse_meta_nca(data, key_set))
        .find(|c| c.meta_type == ContentMetaType::AddOnContent)
        .ok_or(AppLoadError::NoApplicationMeta)?;

    let romfs = cnmt
        .content_of(ContentType::Data)
        .and_then(|entry| nsp.open(nsp_data, &entry.nca_file_name()))
        .and_then(|nca_data| {
            let nca = Nca::read(nca_data, key_set).ok()?;
            build_romfs_location(&nca, nca_data, nsp_data)
        });

    Ok((cnmt.title_id, romfs))
}

/// Applies Atmosphere/Ryujinx binary IPS (`PATCH` 24-bit) and IPS32 (`IPS32`
/// 32-bit) executable patches found under `<mod_dir>/exefs/` or
/// `<mod_dir>/exefs_patches/` directly onto `program.bytes`.
///
/// Returns the total number of IPS patch records applied.
pub fn apply_ips_mod_patches(program: &mut ProgramImage, mod_dirs: &[std::path::PathBuf]) -> usize {
    let mut applied = 0usize;
    for mod_dir in mod_dirs {
        for sub in ["exefs", "exefs_patches"] {
            let dir = mod_dir.join(sub);
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            let mut files: Vec<std::path::PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .and_then(|s| s.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("ips"))
                })
                .collect();
            files.sort();
            for path in files {
                if let Ok(patch_bytes) = std::fs::read(&path) {
                    let target_offset = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .and_then(|stem| program.find_module_by_build_id(stem))
                        .or_else(|| program.main_module())
                        .map_or(0, |m| m.offset);
                    if let Some(mod_slice) = program.bytes.get_mut(target_offset..) {
                        applied += apply_single_ips(mod_slice, &patch_bytes);
                    }
                }
            }
        }
    }
    applied
}

/// Applies one standard `PATCH` (24-bit) or `IPS32` (32-bit) patch stream to
/// `target`, returning the number of hunk records written.
fn apply_single_ips(target: &mut [u8], patch: &[u8]) -> usize {
    let (is_32, mut pos) = if patch.starts_with(b"IPS32") {
        (true, 5usize)
    } else if patch.starts_with(b"PATCH") {
        (false, 5usize)
    } else {
        return 0;
    };
    let eof: &[u8] = if is_32 { b"EEOF" } else { b"EOF" };
    let off_len = if is_32 { 4usize } else { 3usize };
    let mut records = 0usize;

    while pos + off_len <= patch.len() {
        if &patch[pos..pos + off_len] == eof {
            break;
        }
        let raw_off = if is_32 {
            u32::from_be_bytes([patch[pos], patch[pos + 1], patch[pos + 2], patch[pos + 3]])
                as usize
        } else {
            (usize::from(patch[pos]) << 16)
                | (usize::from(patch[pos + 1]) << 8)
                | usize::from(patch[pos + 2])
        };
        pos += off_len;
        if pos + 2 > patch.len() {
            break;
        }
        // Switch IPS patches offset past the 0x100-byte NSO header.
        let dst_off = raw_off.saturating_sub(0x100);
        let size = usize::from(u16::from_be_bytes([patch[pos], patch[pos + 1]]));
        pos += 2;
        if size == 0 {
            if pos + 3 > patch.len() {
                break;
            }
            let rle_len = usize::from(u16::from_be_bytes([patch[pos], patch[pos + 1]]));
            let fill = patch[pos + 2];
            pos += 3;
            if let Some(slice) = target.get_mut(dst_off..dst_off.saturating_add(rle_len)) {
                slice.fill(fill);
                records += 1;
            }
        } else {
            if pos + size > patch.len() {
                break;
            }
            if let Some(slice) = target.get_mut(dst_off..dst_off.saturating_add(size)) {
                slice.copy_from_slice(&patch[pos..pos + size]);
                records += 1;
            }
            pos += size;
        }
    }
    records
}

#[cfg(test)]
mod tests {
    use super::load_application_from_nsp;

    /// Manual probe: load a retail game's NSP and lay out its program image,
    /// exercising the full `ProcessLoader.LoadNsp` pipeline (ticket title key ->
    /// Application content-meta -> program NCA -> `ExeFS` + NPDM). The package is
    /// memory-mapped, so the multi-GB file is never read whole into memory.
    #[test]
    #[ignore = "manual: set RYUJINX_TEST_NSP=<game.nsp> and RYUJINX_KEYS=<dir with prod.keys>"]
    #[allow(unsafe_code)] // memory-mapping the read-only package file
    fn loads_a_retail_application_from_nsp() {
        let Some(nsp_path) = std::env::var_os("RYUJINX_TEST_NSP") else {
            eprintln!("RYUJINX_TEST_NSP not set -- skipping");
            return;
        };
        let Some(keys_dir) = std::env::var_os("RYUJINX_KEYS") else {
            eprintln!("RYUJINX_KEYS not set -- skipping");
            return;
        };
        let mut keys =
            crate::firmware::load_key_set(std::path::Path::new(&keys_dir)).expect("load keys");
        let file = std::fs::File::open(&nsp_path).expect("open NSP");
        // SAFETY: the package file is opened read-only and not mutated for the
        // lifetime of the mapping (it is only parsed/decrypted from).
        let mmap = unsafe { memmap2::Mmap::map(&file) }.expect("mmap NSP");

        let app = load_application_from_nsp(&mmap, &mut keys, 0).expect("load application");
        eprintln!(
            "loaded application {:016x}: {} module(s), {} ExeFS bytes, is_64bit={}, prio={} stack={:#x}",
            app.title_id,
            app.program.modules,
            app.program.bytes.len(),
            app.program.is_64bit,
            app.program.main_thread_priority,
            app.program.main_thread_stack_size,
        );
        assert!(app.program.modules >= 1, "at least one NSO module");
        assert!(!app.program.bytes.is_empty(), "program has code");
        assert_ne!(
            app.title_id, 0,
            "title id from the Application content-meta"
        );
        assert!(
            !app.program.kernel_capabilities.is_empty(),
            "NPDM kernel capabilities present (allowed cores/priorities/SVCs)"
        );

        // The Control NCA's control.nacp is parsed into the fields services surface.
        let control = app.application_control();
        let nacp = app
            .control
            .as_ref()
            .expect("retail base game carries a Control NCA");
        eprintln!(
            "control: name={:?} display_version={:?} switch_lock={}",
            nacp.first_named_title().map(|t| t.name.as_str()),
            control.display_version,
            control.user_account_switch_lock,
        );
        assert!(
            nacp.first_named_title().is_some(),
            "the NACP has a named title"
        );
        assert!(
            !control.display_version.is_empty(),
            "the NACP has a display version"
        );
    }

    /// Manual probe: load a retail game from its NSP and run it on the
    /// host-thread executor against the firmware-backed service host -- the
    /// "boot a game" path. Bounded by `RYUJINX_EXEC_CAP_MS` (a game runs forever
    /// otherwise). Observes how far the title's own boot gets before it needs a
    /// capability the emulator does not yet provide (the GPU).
    #[test]
    #[ignore = "manual: set RYUJINX_TEST_NSP + RYUJINX_FIRMWARE + RYUJINX_KEYS (+ RYUJINX_EXEC_CAP_MS)"]
    #[allow(unsafe_code)] // memory-mapping the read-only package file
    fn boots_a_retail_application_on_the_executor() {
        use crate::exec::SysmoduleExecutor;
        use crate::firmware::Firmware;

        let (Some(nsp_path), Some(fw_dir), Some(keys_dir)) = (
            std::env::var_os("RYUJINX_TEST_NSP"),
            std::env::var_os("RYUJINX_FIRMWARE"),
            std::env::var_os("RYUJINX_KEYS"),
        ) else {
            eprintln!("set RYUJINX_TEST_NSP + RYUJINX_FIRMWARE + RYUJINX_KEYS -- skipping");
            return;
        };
        let mut keys =
            crate::firmware::load_key_set(std::path::Path::new(&keys_dir)).expect("load keys");
        let fw = Firmware::load(std::path::Path::new(&fw_dir), &keys).expect("load firmware");

        let file = std::fs::File::open(&nsp_path).expect("open NSP");
        // SAFETY: the package file is opened read-only and not mutated for the
        // lifetime of the mapping. `Arc`-wrapped so the on-demand RomFS storage
        // keeps it mapped after the loader returns.
        let mmap = std::sync::Arc::new(unsafe { memmap2::Mmap::map(&file) }.expect("mmap NSP"));
        let app = load_application_from_nsp(&mmap, &mut keys, 0).expect("load application");
        eprintln!(
            "running application {:016x} ({} modules, {} ExeFS bytes, romfs={}, is_64bit={})",
            app.title_id,
            app.program.modules,
            app.program.bytes.len(),
            app.romfs.is_some(),
            app.program.is_64bit,
        );

        let exec = SysmoduleExecutor::load(&app.program);
        // The host GPU executor over the guest's memory (C# constructs the Gpu
        // before Horizon services): SubmitGpfifo defers to its GPU thread and
        // fences signal from real pushbuffer execution.
        let gpu = crate::gpu_executor::start(exec.space().memory_view());
        let mut boot_config = fw.boot_config();
        boot_config.app_control = app.application_control();
        boot_config.audio_driver = crate::audio::default_audio_driver();
        boot_config.audio_memory = std::sync::Arc::new(crate::audio::GuestAudioMemory::new(
            exec.space().memory_view(),
        ));
        if std::env::var("RYUJINX_INPUT").as_deref() != Ok("dummy") {
            if let Ok(driver) = ryujinx_input::backends::gilrs::GilrsGamepadDriver::new() {
                boot_config.gamepad_driver = Some(std::sync::Arc::new(driver));
            }
        }
        boot_config.gpu_syncpoints = Some(gpu.syncpoints());
        boot_config.gpu_backend = Some(std::sync::Arc::clone(&gpu)
            as std::sync::Arc<dyn ryujinx_horizon::services::gpu_backend::GpuChannelBackend>);
        let host = ryujinx_horizon::boot::ServiceHost::boot(boot_config);
        // Bind the real firmware fonts so pl:u/pl:s serve the system UI font block
        // (a game requests pl:u during init and aborts if it is unanswered).
        if let Ok(Some(font)) =
            crate::firmware::load_shared_font(std::path::Path::new(&fw_dir), &keys)
        {
            host.set_shared_font(font);
        }
        // Install the firmware TimeZoneBinary database and set the device zone
        // (C# TimeZoneContentManager.Initialize with the configured location --
        // "UTC", the emulator default). A guest parses LoadTimeZoneRule's output
        // CLIENT-SIDE, so serving a zeroed rule breaks its calendar math.
        if let Ok(Some(db)) =
            crate::firmware::load_time_zone_database(std::path::Path::new(&fw_dir), &keys)
        {
            assert!(
                host.set_time_zone_database(db.location_names, db.blobs, "UTC"),
                "device time-zone rule must parse"
            );
        }
        // Bind the program's RomFS as on-demand data storage so fsp-srv's
        // OpenDataStorageByCurrentProcess hands back the real asset storage.
        if let Some(location) = app.romfs.clone() {
            let package: std::sync::Arc<dyn AsRef<[u8]> + Send + Sync> = mmap.clone();
            host.set_program_data_storage(std::sync::Arc::new(super::NcaRomFsStorage::new(
                location, package,
            )));
        }
        // Bind the application: its program id feeds save-attribute resolution,
        // and the saves its control property declares (account + device + cache
        // storage) are ensured up front (C# ProcessLoaderHelper.EnsureSaveData at
        // launch); without a NACP the C# dummy account-save sizing applies.
        // Clamp the unsigned NACP size fields into the signed wire type the
        // save-data creation info carries (`LibHac` sizes are `long`).
        let to_i64 = |value: u64| i64::try_from(value).unwrap_or(i64::MAX);
        let save_sizes = app.control.as_ref().map_or_else(
            ryujinx_horizon::boot::ApplicationSaveSizes::default,
            |nacp| ryujinx_horizon::boot::ApplicationSaveSizes {
                save_data_owner_id: nacp.save_data_owner_id(),
                user_account_save_data_size: to_i64(nacp.user_account_save_data_size()),
                user_account_save_data_journal_size: to_i64(
                    nacp.user_account_save_data_journal_size(),
                ),
                device_save_data_size: to_i64(nacp.device_save_data_size()),
                device_save_data_journal_size: to_i64(nacp.device_save_data_journal_size()),
                bcat_delivery_cache_storage_size: to_i64(nacp.bcat_delivery_cache_storage_size()),
                temporary_storage_size: to_i64(nacp.temporary_storage_size()),
                cache_storage_size: to_i64(nacp.cache_storage_size()),
                cache_storage_journal_size: to_i64(nacp.cache_storage_journal_size()),
            },
        );
        host.bind_application(app.title_id, &save_sizes)
            .expect("ensure application save data");
        // Drive the display vsync at 60 Hz for the duration of the run (the
        // SurfaceFlinger compositor analogue), so a guest that clears and then
        // waits on the vsync event is re-signalled each frame.
        let _vsync = ryujinx_horizon::services::display::VsyncCompositor::start_for_displays(
            host.displays(),
        );
        let (reason, _space) = exec.run_threaded(host.into_server());
        // Join `GPU.MainThread` explicitly before unwinding device-owned
        // resources and the guest memory mapping.
        let presented = gpu.presented_frames();
        gpu.stop();
        eprintln!(
            "application {:016x} stopped at: {reason:?} (presented_frames={presented})",
            app.title_id
        );
        assert!(
            !matches!(
                reason,
                crate::exec::ExitReason::SvcError(_, _)
                    | crate::exec::ExitReason::TranslateError(_, _)
            ),
            "retail application hit an unexpected fatal executor error: {reason:?}"
        );
    }

    #[allow(unsafe_code)]
    fn test_mmap(p: &std::path::Path) -> std::sync::Arc<memmap2::Mmap> {
        let f = std::fs::File::open(p).expect("open ROM");
        // SAFETY: read-only ROM file mapping for test duration.
        std::sync::Arc::new(unsafe { memmap2::Mmap::map(&f) }.expect("mmap ROM"))
    }

    fn assert_bktr_pair(
        bp: &std::path::Path,
        up: &std::path::Path,
        base_is_xci: bool,
        keys: &mut ryujinx_libhac::keys::KeySet,
    ) {
        use super::{BktrRomFsStorage, load_application_with_update};
        use ryujinx_horizon::services::fs_proxy::DataStorage;
        if !bp.exists() || !up.exists() {
            return;
        }
        let bm = test_mmap(bp);
        let um = test_mmap(up);
        let app =
            load_application_with_update(&bm, base_is_xci, &um, keys, 0).expect("load BKTR update");
        let bktr_loc = app.bktr_romfs.expect("update uses BKTR RomFS");
        eprintln!(
            "[BKTR xci={base_is_xci}] {:016x} {:?} v{} is_64bit={} relocs={} enc={} romfs={}B",
            app.title_id,
            app.control
                .as_ref()
                .and_then(|n| n.first_named_title())
                .map(|t| t.name.clone()),
            app.control.as_ref().map_or("", |n| n.display_version()),
            app.program.is_64bit,
            bktr_loc.relocation_entry_count(),
            bktr_loc.encryption_entry_count(),
            bktr_loc.size(),
        );
        let st = BktrRomFsStorage::new(bktr_loc, bm, um);
        let mut hdr = [0u8; 8];
        assert!(st.read(0, &mut hdr));
        assert_eq!(
            u64::from_le_bytes(hdr),
            0x50,
            "BKTR patched RomFS header must be 0x50"
        );
    }

    /// Real-asset verification across all Switch container formats: XCI, NSZ,
    /// homebrew NRO, and Base+Update BKTR patching (NSP+NSP and XCI+NSP).
    #[test]
    #[ignore = "manual: verifies real ROMs in temp/ and $RYUJINX_TEST_ROMS"]
    fn verifies_real_xci_nsz_nro_and_bktr_updates() {
        use super::{
            NcaRomFsStorage, NczRomFsStorage, SliceRomFsStorage, load_application_from_nro,
            load_application_from_nsz, load_application_from_xci, scan_package_metadata,
        };
        use ryujinx_horizon::services::fs_proxy::DataStorage;
        use std::path::{Path, PathBuf};
        use std::sync::Arc;

        let temp_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("temp");
        let roms_dir = std::env::var_os("RYUJINX_TEST_ROMS").map(PathBuf::from);
        let keys_dir = std::env::var_os("RYUJINX_KEYS")
            .map_or_else(|| temp_dir.join("All keys"), PathBuf::from);
        let mut keys = crate::firmware::load_key_set(&keys_dir).expect("load keys");

        // 1. Homebrew NRO (`temp/homebrew/hbmenu_extracted/hbmenu.nro`)
        let hbmenu = temp_dir.join("homebrew/hbmenu_extracted/hbmenu.nro");
        if hbmenu.exists() {
            let raw = Arc::new(std::fs::read(&hbmenu).expect("read hbmenu.nro"));
            let app = load_application_from_nro(&raw, 0).expect("load hbmenu.nro");
            assert_ne!(app.program.bytes, [] as [u8; 0]);
            let meta = scan_package_metadata(&hbmenu, &raw, &mut keys).expect("scan hbmenu.nro");
            eprintln!(
                "[NRO] {} v{} icon={}",
                meta.name,
                meta.display_version,
                meta.icon_jpeg.is_some()
            );
            if let Some((off, len)) = app.slice_romfs {
                let st = SliceRomFsStorage::new(off, len, raw);
                let mut hdr = [0u8; 8];
                assert!(st.read(0, &mut hdr));
                assert_eq!(u64::from_le_bytes(hdr), 0x50, "NRO ASET RomFS header size");
            }
        }

        // 2. Real retail XCI (`Metroid Prime Remastered.xci`)
        let xci_path = temp_dir
            .join("Metroid Prime Remastered (World) (En,Ja,Fr,De,Es,It,Nl,Zh-Hant,Zh-Hans,Ko).xci");
        if xci_path.exists() {
            let map = test_mmap(&xci_path);
            let app =
                load_application_from_xci(&map, &mut keys, 0).expect("load Metroid Prime XCI");
            let name = app
                .control
                .as_ref()
                .and_then(|n| n.first_named_title())
                .map(|t| t.name.clone());
            eprintln!(
                "[XCI] {:016x} {:?} v{} mods={} exefs={}B icon={}",
                app.title_id,
                name,
                app.application_control().display_version,
                app.program.modules,
                app.program.bytes.len(),
                app.icon_jpeg.is_some(),
            );
            assert!(app.program.modules >= 2);
            let st = NcaRomFsStorage::new(app.romfs.expect("XCI has RomFS"), map);
            let mut hdr = [0u8; 8];
            assert!(st.read(0, &mut hdr));
            assert_eq!(u64::from_le_bytes(hdr), 0x50, "XCI RomFS header size 0x50");
        }

        // 3. Real retail NSZ and Base+Update BKTR pairs under `$RYUJINX_TEST_ROMS`
        if let Some(roms_dir) = roms_dir {
            let nsz_path = roms_dir.join("Ori and the Will of the Wisps.nsz");
            if nsz_path.exists() {
                let map = test_mmap(&nsz_path);
                let app = load_application_from_nsz(&map, &mut keys, 0).expect("load Ori NSZ");
                let name = app
                    .control
                    .as_ref()
                    .and_then(|n| n.first_named_title())
                    .map(|t| t.name.clone());
                eprintln!(
                    "[NSZ] {:016x} {:?} v{} mods={} exefs={}B icon={}",
                    app.title_id,
                    name,
                    app.application_control().display_version,
                    app.program.modules,
                    app.program.bytes.len(),
                    app.icon_jpeg.is_some(),
                );
                assert!(app.program.modules >= 2);
                let st = NczRomFsStorage::new(app.ncz_romfs.expect("NSZ has NCZ RomFS"), map);
                assert!(st.size() > 0x50);
            }

            assert_bktr_pair(
                &temp_dir.join("Mario Kart 8 Deluxe[0100152000022000][US][v0].nsp"),
                &roms_dir.join("Mario Kart 8 Deluxe[0100152000022800][US][v589824].nsp"),
                false,
                &mut keys,
            );
            assert_bktr_pair(
                &roms_dir.join("Dark Souls - Remastered (USA, Europe) (En,Ja,Fr,De,Es,It,Pt,Ru).xci"),
                &roms_dir.join("Dark Souls - Remastered (Europe) (En,Ja,Fr,De,Es,It,Pt,Ru) (v196608) (Update) (eShop).nsp"),
                true,
                &mut keys,
            );
            assert_bktr_pair(
                &roms_dir.join("Pokemon Brilliant Diamond (World) (En,Ja,Fr,De,Es,It,Zh-Hant,Zh-Hans,Ko) (Rev 1).xci"),
                &roms_dir.join("Pokemon Brilliant Diamond (World) (En,Ja,Fr,De,Es,It,Zh-Hant,Zh-Hans,Ko) (v393216) (v1.3.0) (Update) (eShop).nsp"),
                true,
                &mut keys,
            );
        }
    }

    #[test]
    fn validate_update_title_id_accepts_matching_patch_and_rejects_mismatch() {
        // Hollow Knight base + matching Patch title ID (`| 0x800`) succeeds.
        assert!(
            super::validate_update_title_id(0x0100_6330_07d4_8000, 0x0100_6330_07d4_8800).is_ok()
        );
        // Mismatched update (e.g. Horizon Chase 2 patch applied to Hollow Knight) fails cleanly.
        let err = super::validate_update_title_id(0x0100_6330_07d4_8000, 0x0100_0010_19f6_e800)
            .expect_err("mismatched patch title ID must be rejected");
        assert!(matches!(
            err,
            super::AppLoadError::UpdateTitleMismatch {
                base_title_id: 0x0100_6330_07d4_8000,
                update_title_id: 0x0100_0010_19f6_e800,
            }
        ));
    }
}
