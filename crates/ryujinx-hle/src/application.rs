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

use std::io::{BufReader, BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
#[cfg(windows)]
use std::sync::atomic::{AtomicU8, AtomicUsize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::SystemTime;

use ryujinx_horizon::boot::ApplicationControl;
use ryujinx_horizon::services::fs_proxy::DataStorage;
use ryujinx_libhac::bktr::{BktrSection, CompressedBlockCache, CompressedSection};
use ryujinx_libhac::cnmt::{ContentMetaType, ContentType};
use ryujinx_libhac::keys::KeySet;
use ryujinx_libhac::nacp::Nacp;
use ryujinx_libhac::nca::{EncryptionType, FsType, Nca, NcaError};
use ryujinx_libhac::nro::Nro;
use ryujinx_libhac::nso::Nso;
use ryujinx_libhac::package::{
    NUP_MAGIC, Ncz, NczCompression, Nsp, Nsz, Nup, NupCodec, VirtualRomFsLayout, Xci,
    copy_nup_extent_from_reader, copy_nup_extent_to_writer, read_nup_extent,
};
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
    /// The outer NUP (`NUP\x01`) container could not be parsed or read.
    #[error("NUP parse failed: {0}")]
    Nup(String),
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
    /// Virtual `RomFS` layout synthesized for a Switch / Switch 2 `.nup` container.
    pub nup_romfs: Option<NupRomFsLocation>,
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
        crate::storage_timing::note_read(buf.len());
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
        crate::storage_timing::note_read(buf.len());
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
        crate::storage_timing::note_read(buf.len());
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
        crate::storage_timing::note_read(buf.len());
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

/// Synthesized virtual `RomFS` location inside a Switch / Switch 2 `.nup` container.
#[derive(Debug, Clone)]
pub struct NupRomFsLocation {
    layout: Arc<VirtualRomFsLayout>,
}

impl NupRomFsLocation {
    /// Total virtual `RomFS` size in bytes.
    #[must_use]
    pub fn size(&self) -> u64 {
        self.layout.total_size
    }

    /// Number of non-empty virtual file extents mapped into this `RomFS`.
    #[must_use]
    pub fn file_count(&self) -> usize {
        self.layout.extents.len()
    }
}

/// Default uncompressed size above which a compressed `.nup` `RomFS` extent is
/// streamed once into a disk-backed cache file instead of being materialized in
/// host RAM (32 MiB). Prevents large Switch 2 archives from exhausting host RAM
/// or re-decompressing across runs.
const NUP_DISK_CACHE_THRESHOLD_BYTES: u64 = 32 * 1024 * 1024;

/// Minimum uncompressed extent size eligible for the persistent on-disk `.nup`
/// extent cache (32 MiB).
const NUP_PERSISTENT_CACHE_MIN_BYTES: u64 = 32 * 1024 * 1024;

/// Strict LRU total-size cap for the persistent `.nup` extent disk cache
/// (24 GiB). Oldest-`mtime` cached files are pruned before writing new entries.
const NUP_PERSISTENT_CACHE_MAX_BYTES: u64 = 24 * 1024 * 1024 * 1024;

/// Minimum free disk space required on the persistent cache volume after
/// materializing a new extent (10 GiB); falls back to ephemeral temp if below.
const NUP_PERSISTENT_CACHE_MIN_FREE_BYTES: u64 = 10 * 1024 * 1024 * 1024;

/// Number of independent read-only Windows file handles pooled per `.nup` /
/// cached extent so concurrent `seek_read` calls avoid NT `FILE_OBJECT` lock
/// serialization (tracked via a collision-free 8-bit `AtomicU8` checkout mask).
#[cfg(windows)]
const WIN_READ_HANDLE_POOL_SIZE: usize = 8;

/// Process-unique counter for ephemeral/staging disk-backed `.nup` cache files.
static NEXT_NUP_TEMP_ID: AtomicU64 = AtomicU64::new(0);

/// Serializes persistent `.nup` cache directory LRU pruning checks.
static NUP_CACHE_PRUNE_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

fn sha256_hex(hash: &[u8; 32]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(64);
    for b in hash {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Resolves `<cache_dir>/ryujinx_nup_cache` for persistent decompressed `.nup`
/// extents, or `None` if explicitly disabled (`RYUJINX_NUP_CACHE_DIR=0`).
fn select_nup_persistent_cache_dir() -> Option<PathBuf> {
    if let Some(override_dir) = std::env::var_os("RYUJINX_NUP_CACHE_DIR") {
        if override_dir.is_empty() || override_dir == "0" {
            return None;
        }
        return Some(PathBuf::from(override_dir));
    }

    #[cfg(windows)]
    {
        if let Some(local) = std::env::var_os("LOCALAPPDATA").filter(|s| !s.is_empty()) {
            return Some(PathBuf::from(local).join("ryujinx_nup_cache"));
        }
        Some(std::env::temp_dir().join("ryujinx_nup_cache"))
    }

    #[cfg(not(windows))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME").filter(|s| !s.is_empty()) {
            return Some(PathBuf::from(xdg).join("ryujinx_nup_cache"));
        }
        if let Some(home) = std::env::var_os("HOME").filter(|s| !s.is_empty()) {
            return Some(PathBuf::from(home).join(".cache").join("ryujinx_nup_cache"));
        }
        Some(std::env::temp_dir().join("ryujinx_nup_cache"))
    }
}

/// Best-effort `mtime` bump on persistent cache hits so LRU pruning retains
/// recently-used extents.
fn touch_file_mtime(path: &Path) {
    if let Ok(file) = std::fs::OpenOptions::new().write(true).open(path) {
        let _ = file.set_modified(SystemTime::now());
    }
}

/// Enforces the persistent `.nup` disk cache's strict total-size cap and
/// minimum free-space guard by pruning oldest-`mtime` `ext_*.raw` files.
///
/// Returns `true` iff `needed_bytes` fits within `max_total_bytes` AND the
/// backing volume has at least `min_free_bytes + needed_bytes` available.
fn prune_persistent_nup_cache(
    dir: &Path,
    needed_bytes: u64,
    max_total_bytes: u64,
    min_free_bytes: u64,
) -> bool {
    if needed_bytes > max_total_bytes {
        return false;
    }
    let Ok(read_dir) = std::fs::read_dir(dir) else {
        return false;
    };
    let mut entries: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
    let mut total_size = 0u64;
    for entry in read_dir.flatten() {
        let path = entry.path();
        let is_cache_raw = path
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .is_some_and(|n| {
                n.starts_with("ext_")
                    && std::path::Path::new(n)
                        .extension()
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("raw"))
            });
        if !is_cache_raw {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let size = meta.len();
        let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        total_size = total_size.saturating_add(size);
        entries.push((path, size, mtime));
    }
    entries.sort_unstable_by_key(|&(_, _, mtime)| mtime);

    let mut pruned_idx = 0usize;
    while total_size.saturating_add(needed_bytes) > max_total_bytes && pruned_idx < entries.len() {
        let (ref path, size, _) = entries[pruned_idx];
        pruned_idx += 1;
        if std::fs::remove_file(path).is_ok() {
            total_size = total_size.saturating_sub(size);
        }
    }
    if total_size.saturating_add(needed_bytes) > max_total_bytes {
        return false;
    }

    let required_free = min_free_bytes.saturating_add(needed_bytes);
    let Some(mut free) = ryujinx_common::system_interop::host_volume_space(dir, true) else {
        return false;
    };
    if free < required_free {
        while free < required_free && pruned_idx < entries.len() {
            let (ref path, size, _) = entries[pruned_idx];
            pruned_idx += 1;
            if std::fs::remove_file(path).is_ok() {
                free = free.saturating_add(size);
            }
        }
        let Some(actual_free) = ryujinx_common::system_interop::host_volume_space(dir, true) else {
            return false;
        };
        if actual_free < required_free {
            return false;
        }
    }
    true
}

/// Pool of read-only OS file handles for concurrent positioned reads.
///
/// On Windows, synchronous `seek_read` serializes on the kernel `FILE_OBJECT`
/// lock when multiple threads share a single handle; opening up to 8
/// independent read handles to the same path with an `AtomicU8` busy-bitmask
/// checkout guard ensures parallel `StorageObject::read` calls never collide on
/// the same handle. On Unix, `pread` (`read_at`) is already lock-free on a
/// single descriptor.
struct ReadFilePool {
    #[cfg(windows)]
    handles: Vec<std::fs::File>,
    #[cfg(windows)]
    busy_mask: AtomicU8,
    #[cfg(windows)]
    next: AtomicUsize,
    #[cfg(not(windows))]
    file: std::fs::File,
}

#[cfg(windows)]
struct ReadFileGuard<'a> {
    pool: &'a ReadFilePool,
    slot_bit: u8,
    file: &'a std::fs::File,
}

#[cfg(windows)]
impl Drop for ReadFileGuard<'_> {
    fn drop(&mut self) {
        if self.slot_bit != 0 {
            self.pool
                .busy_mask
                .fetch_and(!self.slot_bit, Ordering::Release);
        }
    }
}

impl ReadFilePool {
    #[cfg(windows)]
    #[allow(clippy::missing_const_for_fn)]
    fn from_single(file: std::fs::File) -> Self {
        Self {
            handles: vec![file],
            busy_mask: AtomicU8::new(0),
            next: AtomicUsize::new(0),
        }
    }

    #[cfg(not(windows))]
    const fn from_single(file: std::fs::File) -> Self {
        Self { file }
    }

    #[allow(clippy::missing_const_for_fn)]
    fn from_file_and_path(file: std::fs::File, path: &Path) -> Self {
        #[cfg(windows)]
        {
            let mut handles = Vec::with_capacity(WIN_READ_HANDLE_POOL_SIZE);
            handles.push(file);
            for _ in 1..WIN_READ_HANDLE_POOL_SIZE {
                if let Ok(extra) = std::fs::File::open(path) {
                    handles.push(extra);
                } else {
                    break;
                }
            }
            Self {
                handles,
                busy_mask: AtomicU8::new(0),
                next: AtomicUsize::new(0),
            }
        }
        #[cfg(not(windows))]
        {
            let _ = path;
            Self { file }
        }
    }

    fn open_path(path: &Path) -> std::io::Result<Self> {
        let primary = std::fs::File::open(path)?;
        Ok(Self::from_file_and_path(primary, path))
    }

    #[inline]
    #[allow(clippy::missing_const_for_fn)]
    fn get(&self) -> &std::fs::File {
        #[cfg(windows)]
        {
            &self.handles[0]
        }
        #[cfg(not(windows))]
        {
            &self.file
        }
    }

    /// Checks out an idle Windows file handle slot using a lock-free `AtomicU8`
    /// bitmask so concurrent readers never serialize on the same `FILE_OBJECT`.
    #[cfg(windows)]
    fn checkout(&self) -> ReadFileGuard<'_> {
        let count = self.handles.len().min(WIN_READ_HANDLE_POOL_SIZE);
        if count <= 1 {
            return ReadFileGuard {
                pool: self,
                slot_bit: 0,
                file: &self.handles[0],
            };
        }
        let valid_mask = if count >= 8 {
            u8::MAX
        } else {
            (1u8 << count) - 1
        };
        let start = self.next.fetch_add(1, Ordering::Relaxed) % count;
        let mut mask = self.busy_mask.load(Ordering::Relaxed);
        loop {
            let free = !mask & valid_mask;
            if free == 0 {
                // All 8 slots are simultaneously busy; fall back to round-robin
                // without blocking.
                return ReadFileGuard {
                    pool: self,
                    slot_bit: 0,
                    file: &self.handles[start],
                };
            }
            let hi_mask = free & !((1u8 << start) - 1);
            let slot = if hi_mask == 0 {
                usize::try_from(free.trailing_zeros()).unwrap_or(0)
            } else {
                usize::try_from(hi_mask.trailing_zeros()).unwrap_or(0)
            };
            let bit = 1u8 << slot;
            match self.busy_mask.compare_exchange_weak(
                mask,
                mask | bit,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    return ReadFileGuard {
                        pool: self,
                        slot_bit: bit,
                        file: &self.handles[slot],
                    };
                }
                Err(actual) => mask = actual,
            }
        }
    }

    fn read_exact_at(&self, mut offset: u64, file_len: u64, mut dst: &mut [u8]) -> bool {
        #[cfg(unix)]
        use std::os::unix::fs::FileExt;
        #[cfg(windows)]
        use std::os::windows::fs::FileExt;

        let end = offset.saturating_add(u64::try_from(dst.len()).unwrap_or(u64::MAX));
        if end > file_len {
            return false;
        }
        #[cfg(windows)]
        let guard = self.checkout();
        #[cfg(windows)]
        let file = guard.file;
        #[cfg(not(windows))]
        let file = &self.file;
        while !dst.is_empty() {
            #[cfg(windows)]
            let res = file.seek_read(dst, offset);
            #[cfg(unix)]
            let res = file.read_at(dst, offset);
            #[cfg(not(any(windows, unix)))]
            let res: std::io::Result<usize> = Err(std::io::Error::other("unsupported"));

            match res {
                Ok(0) | Err(_) => return false,
                Ok(n) => {
                    offset = offset.saturating_add(u64::try_from(n).unwrap_or(u64::MAX));
                    dst = &mut dst[n..];
                }
            }
        }
        true
    }
}

/// Selects a temp directory suitable for materializing a decompressed `.nup`
/// extent of `uncompressed_size` bytes.
///
/// On Linux/Unix, `std::env::temp_dir()` is commonly `/tmp` on a RAM-backed
/// `tmpfs` capped at 50% of physical RAM (e.g. 7.8 GiB on a 16 GiB host).
/// Streaming a 10-20 GiB Switch 2 archive (such as *Orbitals*) into `/tmp`
/// exhausts `tmpfs` with `ENOSPC` and starves host RAM. Prefer disk-backed
/// directories (`/var/tmp`, `$XDG_CACHE_HOME`, `$HOME/.cache`) that have
/// sufficient free space (`uncompressed_size + 256 MiB` headroom) before
/// falling back to `std::env::temp_dir()`.
fn select_nup_temp_dir(uncompressed_size: u64) -> PathBuf {
    if let Some(override_dir) = std::env::var_os("RYUJINX_NUP_TEMP_DIR") {
        let p = PathBuf::from(override_dir);
        if p.is_dir() {
            return p;
        }
    }

    #[cfg(unix)]
    {
        const HEADROOM_BYTES: u64 = 256 * 1024 * 1024;
        let required = uncompressed_size.saturating_add(HEADROOM_BYTES);

        let mut candidates: Vec<PathBuf> = Vec::with_capacity(5);
        // Honor an explicit non-`/tmp` `TMPDIR` first, then FHS disk-backed
        // `/var/tmp`, then user cache directories, and finally `temp_dir()`.
        if let Some(tmpdir) = std::env::var_os("TMPDIR") {
            let p = PathBuf::from(tmpdir);
            if p != std::path::Path::new("/tmp") && p.is_dir() {
                candidates.push(p);
            }
        }
        let var_tmp = PathBuf::from("/var/tmp");
        if var_tmp.is_dir() && !candidates.contains(&var_tmp) {
            candidates.push(var_tmp);
        }
        if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
            let p = PathBuf::from(xdg);
            if p.is_dir() && !candidates.contains(&p) {
                candidates.push(p);
            }
        } else if let Some(home) = std::env::var_os("HOME") {
            let p = PathBuf::from(home).join(".cache");
            if p.is_dir() && !candidates.contains(&p) {
                candidates.push(p);
            }
        }
        let fallback = std::env::temp_dir();
        if fallback.is_dir() && !candidates.contains(&fallback) {
            candidates.push(fallback.clone());
        }

        let mut best: Option<(PathBuf, u64)> = None;
        for dir in candidates {
            let free = ryujinx_common::system_interop::host_volume_space(&dir, true).unwrap_or(0);
            if free >= required {
                return dir;
            }
            if best.as_ref().is_none_or(|(_, best_free)| free > *best_free) {
                best = Some((dir, free));
            }
        }
        if let Some((dir, _)) = best {
            return dir;
        }
        fallback
    }

    #[cfg(not(unix))]
    {
        let _ = uncompressed_size;
        std::env::temp_dir()
    }
}

/// A disk-backed, OS-page-cached file holding a decompressed multi-megabyte or
/// multi-GB `.nup` extent, served via lock-free positioned reads (`seek_read` /
/// `read_at`) with zero `unsafe` code. May be backed either by a bounded
/// persistent cache entry (`ephemeral = false`) or an auto-deleted ephemeral
/// temp file (`ephemeral = true`).
struct DiskCachedExtent {
    /// Stored inside `Option` so `Drop` closes all file handles *before*
    /// attempting to delete `path` (required on Windows for ephemeral files).
    pool: Option<ReadFilePool>,
    len: u64,
    path: PathBuf,
    ephemeral: bool,
}

impl DiskCachedExtent {
    fn open_temp_file(uncompressed_size: u64) -> Option<(std::fs::File, PathBuf)> {
        let mut opts = std::fs::OpenOptions::new();
        opts.read(true).write(true).create_new(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            // `FILE_FLAG_DELETE_ON_CLOSE`: Windows automatically deletes the
            // temp file once all handles close, even on abrupt termination.
            const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
            opts.custom_flags(FILE_FLAG_DELETE_ON_CLOSE);
        }

        let temp_dir = select_nup_temp_dir(uncompressed_size);
        let pid = std::process::id();
        for _ in 0..16 {
            let id = NEXT_NUP_TEMP_ID.fetch_add(1, Ordering::Relaxed);
            let path = temp_dir.join(format!("switchemu_nup_{pid}_{id}.bin"));
            match opts.open(&path) {
                Ok(file) => return Some((file, path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => {
                    tracing::warn!(
                        dir = %temp_dir.display(),
                        uncompressed_size,
                        error = %e,
                        "failed to open ephemeral disk cache file for NUP extent"
                    );
                    return None;
                }
            }
        }
        None
    }

    fn write_backing_to_file(
        backing: &NupPackageBacking,
        extent_offset: u64,
        extent_size: u64,
        uncompressed_size: u64,
        codec: NupCodec,
        dst_file: &std::fs::File,
    ) -> Result<(), String> {
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, dst_file);
        match backing {
            NupPackageBacking::Memory(pkg) => copy_nup_extent_to_writer(
                (**pkg).as_ref(),
                extent_offset,
                extent_size,
                uncompressed_size,
                codec,
                &mut writer,
            )
            .map_err(|e| e.to_string())?,
            NupPackageBacking::File { pool, len } => {
                if extent_offset.saturating_add(extent_size) > *len {
                    return Err("extent out of bounds".to_owned());
                }
                let reader = BufReader::with_capacity(
                    4 * 1024 * 1024,
                    FileSliceReader {
                        file: pool.get(),
                        offset: extent_offset,
                        remaining: extent_size,
                    },
                );
                copy_nup_extent_from_reader(
                    reader,
                    extent_size,
                    uncompressed_size,
                    codec,
                    &mut writer,
                )
                .map_err(|e| e.to_string())?;
            }
        }
        writer.flush().map_err(|e| e.to_string())
    }

    fn open_or_create_persistent(
        backing: &NupPackageBacking,
        extent_offset: u64,
        extent_size: u64,
        uncompressed_size: u64,
        codec: NupCodec,
        sha256: &[u8; 32],
    ) -> Option<Self> {
        if *sha256 == [0u8; 32]
            || uncompressed_size <= NUP_PERSISTENT_CACHE_MIN_BYTES
            || uncompressed_size > NUP_PERSISTENT_CACHE_MAX_BYTES
        {
            return None;
        }
        let cache_dir = select_nup_persistent_cache_dir()?;
        std::fs::create_dir_all(&cache_dir).ok()?;
        let hex = sha256_hex(sha256);
        let final_path = cache_dir.join(format!("ext_{hex}.raw"));

        // Fast persistent cache hit.
        if let Some(pool) = ReadFilePool::open_path(&final_path).ok().filter(|p| {
            p.get()
                .metadata()
                .is_ok_and(|m| m.len() == uncompressed_size)
        }) {
            touch_file_mtime(&final_path);
            return Some(Self {
                pool: Some(pool),
                len: uncompressed_size,
                path: final_path,
                ephemeral: false,
            });
        }

        // Enforce strict 24 GiB LRU cap & 10 GiB minimum free disk guard.
        {
            let _prune_guard = NUP_CACHE_PRUNE_LOCK.lock();
            if !prune_persistent_nup_cache(
                &cache_dir,
                uncompressed_size,
                NUP_PERSISTENT_CACHE_MAX_BYTES,
                NUP_PERSISTENT_CACHE_MIN_FREE_BYTES,
            ) {
                return None;
            }
        }

        let pid = std::process::id();
        let id = NEXT_NUP_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let tmp_path = cache_dir.join(format!("ext_{hex}.{pid}_{id}.tmp"));
        let mut tmp_file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .ok()?;
        let _ = tmp_file.set_len(uncompressed_size);
        if tmp_file.seek(SeekFrom::Start(0)).is_err() {
            drop(tmp_file);
            let _ = std::fs::remove_file(&tmp_path);
            return None;
        }
        if let Err(e) = Self::write_backing_to_file(
            backing,
            extent_offset,
            extent_size,
            uncompressed_size,
            codec,
            &tmp_file,
        ) {
            tracing::warn!(
                path = %tmp_path.display(),
                uncompressed_size,
                error = %e,
                "failed to populate persistent NUP extent cache; falling back to ephemeral"
            );
            drop(tmp_file);
            let _ = std::fs::remove_file(&tmp_path);
            return None;
        }
        drop(tmp_file);

        if std::fs::rename(&tmp_path, &final_path).is_err() {
            let _ = std::fs::remove_file(&tmp_path);
        }
        let pool = ReadFilePool::open_path(&final_path).ok()?;
        if !pool
            .get()
            .metadata()
            .is_ok_and(|m| m.len() == uncompressed_size)
        {
            return None;
        }
        Some(Self {
            pool: Some(pool),
            len: uncompressed_size,
            path: final_path,
            ephemeral: false,
        })
    }

    fn create_ephemeral(
        backing: &NupPackageBacking,
        extent_offset: u64,
        extent_size: u64,
        uncompressed_size: u64,
        codec: NupCodec,
    ) -> Option<Self> {
        let (mut dst_file, path) = Self::open_temp_file(uncompressed_size)?;
        #[cfg(unix)]
        {
            // Unlink immediately on Unix so the kernel reclaims the inode
            // automatically even if the process is killed with SIGKILL.
            let _ = std::fs::remove_file(&path);
        }
        let _ = dst_file.set_len(uncompressed_size);
        if dst_file.seek(SeekFrom::Start(0)).is_err() {
            drop(dst_file);
            let _ = std::fs::remove_file(&path);
            return None;
        }
        if let Err(e) = Self::write_backing_to_file(
            backing,
            extent_offset,
            extent_size,
            uncompressed_size,
            codec,
            &dst_file,
        ) {
            tracing::warn!(
                path = %path.display(),
                uncompressed_size,
                error = %e,
                "failed to stream compressed NUP extent to ephemeral disk cache"
            );
            drop(dst_file);
            let _ = std::fs::remove_file(&path);
            return None;
        }
        let pool = ReadFilePool::from_file_and_path(dst_file, &path);
        Some(Self {
            pool: Some(pool),
            len: uncompressed_size,
            path,
            ephemeral: true,
        })
    }

    fn create_from_backing(
        backing: &NupPackageBacking,
        extent_offset: u64,
        extent_size: u64,
        uncompressed_size: u64,
        codec: NupCodec,
        sha256: &[u8; 32],
    ) -> Option<Self> {
        if let Some(persistent) = Self::open_or_create_persistent(
            backing,
            extent_offset,
            extent_size,
            uncompressed_size,
            codec,
            sha256,
        ) {
            return Some(persistent);
        }
        Self::create_ephemeral(
            backing,
            extent_offset,
            extent_size,
            uncompressed_size,
            codec,
        )
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> bool {
        let Some(ref pool) = self.pool else {
            return false;
        };
        pool.read_exact_at(offset, self.len, dst)
    }
}

impl Drop for DiskCachedExtent {
    fn drop(&mut self) {
        self.pool.take();
        if self.ephemeral {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Backing storage for a decompressed `.nup` `RomFS` extent.
enum CachedNupExtent {
    /// Small/medium extent stored in the bounded RAM LRU cache.
    Ram(Vec<u8>),
    /// Large extent streamed once into an ephemeral OS-cached temp file.
    Disk(DiskCachedExtent),
}

impl CachedNupExtent {
    fn ram_len(&self) -> usize {
        match self {
            Self::Ram(v) => v.len(),
            Self::Disk(_) => 0,
        }
    }

    fn read_at(&self, rel: u64, dst: &mut [u8]) -> bool {
        match self {
            Self::Ram(v) => {
                let Ok(start) = usize::try_from(rel) else {
                    return false;
                };
                let Some(end) = start.checked_add(dst.len()) else {
                    return false;
                };
                let Some(src) = v.get(start..end) else {
                    return false;
                };
                dst.copy_from_slice(src);
                true
            }
            Self::Disk(d) => d.read_at(rel, dst),
        }
    }
}

/// Hybrid RAM LRU + ephemeral disk-mapped cache for compressed `.nup` `RomFS`
/// extents (`NupCodec::Zstd` / `NupCodec::Lz4Block`). Small/medium files stay
/// in a bounded RAM LRU cache, while large archives (`> disk_threshold`) stream
/// once into an auto-deleted memory-mapped temp file so multi-GB files never
/// exhaust host RAM or re-decompress per read.
struct NupExtentCache {
    ram_entries: std::collections::HashMap<usize, Arc<CachedNupExtent>>,
    disk_entries: std::collections::HashMap<usize, Arc<CachedNupExtent>>,
    inflight:
        std::collections::HashMap<usize, Arc<parking_lot::Mutex<Option<Arc<CachedNupExtent>>>>>,
    order: std::collections::VecDeque<usize>,
    total_ram_bytes: usize,
    max_ram_bytes: usize,
    disk_threshold: u64,
}

impl NupExtentCache {
    fn new(max_ram_bytes: usize, disk_threshold: u64) -> Self {
        Self {
            ram_entries: std::collections::HashMap::new(),
            disk_entries: std::collections::HashMap::new(),
            inflight: std::collections::HashMap::new(),
            order: std::collections::VecDeque::new(),
            total_ram_bytes: 0,
            max_ram_bytes,
            disk_threshold,
        }
    }

    fn touch_lru(&mut self, idx: usize) {
        // Hot extents almost always sit near the MRU back of `order`; checking
        // the trailing 8 entries in O(1) avoids O(N) scans + `VecDeque` shifts
        // on repeated sequential reads into the same extent.
        const LRU_HOT_TAIL: usize = 8;
        if self
            .order
            .iter()
            .rev()
            .take(LRU_HOT_TAIL)
            .any(|&k| k == idx)
        {
            return;
        }
        if let Some(pos) = self.order.iter().position(|&k| k == idx) {
            self.order.remove(pos);
            self.order.push_back(idx);
        }
    }

    fn get(&mut self, idx: usize) -> Option<Arc<CachedNupExtent>> {
        if let Some(hit) = self.disk_entries.get(&idx) {
            return Some(Arc::clone(hit));
        }
        let hit = self.ram_entries.get(&idx).map(Arc::clone)?;
        self.touch_lru(idx);
        Some(hit)
    }

    fn acquire_inflight(
        &mut self,
        idx: usize,
    ) -> Arc<parking_lot::Mutex<Option<Arc<CachedNupExtent>>>> {
        Arc::clone(
            self.inflight
                .entry(idx)
                .or_insert_with(|| Arc::new(parking_lot::Mutex::new(None))),
        )
    }

    fn insert(&mut self, idx: usize, data: Arc<CachedNupExtent>) {
        self.inflight.remove(&idx);
        match data.as_ref() {
            CachedNupExtent::Disk(_) => {
                self.disk_entries.insert(idx, data);
            }
            CachedNupExtent::Ram(v) => {
                let len = v.len();
                if len > self.max_ram_bytes {
                    return;
                }
                if self.ram_entries.contains_key(&idx) {
                    self.touch_lru(idx);
                    return;
                }
                while self.total_ram_bytes.saturating_add(len) > self.max_ram_bytes {
                    let Some(evict) = self.order.pop_front() else {
                        break;
                    };
                    if let Some(old) = self.ram_entries.remove(&evict) {
                        self.total_ram_bytes = self.total_ram_bytes.saturating_sub(old.ram_len());
                    }
                }
                self.total_ram_bytes = self.total_ram_bytes.saturating_add(len);
                self.ram_entries.insert(idx, data);
                self.order.push_back(idx);
            }
        }
    }

    fn cancel_inflight(&mut self, idx: usize) {
        self.inflight.remove(&idx);
    }
}

/// Positioned slice reader over an OS [`std::fs::File`] (`seek_read`/`read_at`).
struct FileSliceReader<'a> {
    file: &'a std::fs::File,
    offset: u64,
    remaining: u64,
}

impl std::io::Read for FileSliceReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        #[cfg(unix)]
        use std::os::unix::fs::FileExt;
        #[cfg(windows)]
        use std::os::windows::fs::FileExt;

        if self.remaining == 0 || buf.is_empty() {
            return Ok(0);
        }
        let max_len = usize::try_from(self.remaining)
            .unwrap_or(usize::MAX)
            .min(buf.len());
        let dst = &mut buf[..max_len];
        #[cfg(windows)]
        let n = self.file.seek_read(dst, self.offset)?;
        #[cfg(unix)]
        let n = self.file.read_at(dst, self.offset)?;
        #[cfg(not(any(windows, unix)))]
        let n = return Err(std::io::Error::other("unsupported"));

        let n_u64 = u64::try_from(n).unwrap_or(u64::MAX);
        self.offset = self.offset.saturating_add(n_u64);
        self.remaining = self.remaining.saturating_sub(n_u64);
        Ok(n)
    }
}

/// Backing store for a `.nup` container: either an in-memory/mmap slice or a
/// positioned OS file handle (keeping 15-30 GiB Switch 2 ROMs out of process
/// working-set RAM while retaining OS page-cache speed).
enum NupPackageBacking {
    Memory(Arc<dyn AsRef<[u8]> + Send + Sync>),
    File { pool: ReadFilePool, len: u64 },
}

impl NupPackageBacking {
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> bool {
        match self {
            Self::Memory(pkg) => {
                let whole: &[u8] = (**pkg).as_ref();
                let Ok(start) = usize::try_from(offset) else {
                    return false;
                };
                let Some(end) = start.checked_add(dst.len()) else {
                    return false;
                };
                let Some(src) = whole.get(start..end) else {
                    return false;
                };
                dst.copy_from_slice(src);
                true
            }
            Self::File { pool, len } => pool.read_exact_at(offset, *len, dst),
        }
    }

    fn decompress_extent(
        &self,
        extent_offset: u64,
        extent_size: u64,
        uncompressed_size: u64,
        codec: NupCodec,
    ) -> Option<Vec<u8>> {
        match self {
            Self::Memory(pkg) => read_nup_extent(
                (**pkg).as_ref(),
                extent_offset,
                extent_size,
                uncompressed_size,
                codec,
            )
            .ok(),
            Self::File { .. } => {
                let stored_len = usize::try_from(extent_size).ok()?;
                let mut raw = vec![0u8; stored_len];
                if !self.read_exact_at(extent_offset, &mut raw) {
                    return None;
                }
                read_nup_extent(&raw, 0, extent_size, uncompressed_size, codec).ok()
            }
        }
    }
}

/// Process-unique monotonic ID generator for [`NupRomFsStorage`] instances so
/// per-thread weak RAM-extent caches never alias across distinct storages.
static NEXT_NUP_STORAGE_ID: AtomicU64 = AtomicU64::new(1);

fn next_nup_storage_id() -> u64 {
    NEXT_NUP_STORAGE_ID.fetch_add(1, Ordering::Relaxed)
}

/// Capacity of the per-thread weak cache for hot RAM-backed `.nup` extents.
const NUP_TLS_RAM_CACHE_LEN: usize = 8;

/// One slot in [`TlsNupRamCache`], holding only a [`std::sync::Weak`] so
/// thread-local caching never pins evicted RAM extents or temp files past drop.
struct TlsNupRamSlot {
    storage_id: u64,
    ext_idx: usize,
    extent: std::sync::Weak<CachedNupExtent>,
}

struct TlsNupRamCache {
    slots: [TlsNupRamSlot; NUP_TLS_RAM_CACHE_LEN],
    next_evict: usize,
}

impl TlsNupRamCache {
    const fn new() -> Self {
        Self {
            slots: [const {
                TlsNupRamSlot {
                    storage_id: 0,
                    ext_idx: 0,
                    extent: std::sync::Weak::new(),
                }
            }; NUP_TLS_RAM_CACHE_LEN],
            next_evict: 0,
        }
    }

    fn get(&mut self, storage_id: u64, ext_idx: usize) -> Option<Arc<CachedNupExtent>> {
        for slot in &mut self.slots {
            if slot.storage_id == storage_id && slot.ext_idx == ext_idx {
                if let Some(hit) = slot.extent.upgrade() {
                    return Some(hit);
                }
                slot.storage_id = 0;
                return None;
            }
        }
        None
    }

    fn insert(&mut self, storage_id: u64, ext_idx: usize, extent: &Arc<CachedNupExtent>) {
        let mut empty_idx = None;
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if slot.storage_id == storage_id && slot.ext_idx == ext_idx {
                slot.extent = Arc::downgrade(extent);
                return;
            }
            if empty_idx.is_none() && slot.storage_id == 0 {
                empty_idx = Some(i);
            }
        }
        let target = empty_idx.unwrap_or_else(|| {
            let idx = self.next_evict;
            self.next_evict = (self.next_evict + 1) % NUP_TLS_RAM_CACHE_LEN;
            idx
        });
        self.slots[target] = TlsNupRamSlot {
            storage_id,
            ext_idx,
            extent: Arc::downgrade(extent),
        };
    }
}

thread_local! {
    static NUP_TLS_RAM_CACHE: std::cell::RefCell<TlsNupRamCache> =
        const { std::cell::RefCell::new(TlsNupRamCache::new()) };
}

fn tls_nup_ram_get(storage_id: u64, ext_idx: usize) -> Option<Arc<CachedNupExtent>> {
    NUP_TLS_RAM_CACHE.with(|cell| cell.borrow_mut().get(storage_id, ext_idx))
}

fn tls_nup_ram_insert(storage_id: u64, ext_idx: usize, extent: &Arc<CachedNupExtent>) {
    if matches!(extent.as_ref(), CachedNupExtent::Ram(_)) {
        NUP_TLS_RAM_CACHE.with(|cell| cell.borrow_mut().insert(storage_id, ext_idx, extent));
    }
}

/// On-demand virtual `RomFS` storage over a `.nup` container.
///
/// Serves the synthesized `RomFS` header/hash/metadata tables directly from
/// RAM, raw uncompressed file extents via positioned file reads (or borrowed
/// memory slices in tests), small/medium Zstd/LZ4 extents through a bounded
/// RAM LRU cache, and large compressed archives (`> 128 MiB`) through
/// ephemeral OS-cached temp files.
pub struct NupRomFsStorage {
    storage_id: u64,
    location: NupRomFsLocation,
    backing: NupPackageBacking,
    /// Lock-free direct slot table for immutable disk-backed extents
    /// (`.pak`/`.ucas` archives `> disk_threshold`), bypassing `self.cache.lock()`
    /// and `Arc` refcount churn on every steady-state read.
    disk_slots: Box<[OnceLock<Arc<CachedNupExtent>>]>,
    cache: parking_lot::Mutex<NupExtentCache>,
}

impl NupRomFsStorage {
    fn make_disk_slots(count: usize) -> Box<[OnceLock<Arc<CachedNupExtent>>]> {
        (0..count)
            .map(|_| OnceLock::new())
            .collect::<Vec<_>>()
            .into_boxed_slice()
    }

    /// Build on-demand virtual `RomFS` storage for a `.nup` package backed by
    /// an in-memory or memory-mapped buffer.
    #[must_use]
    pub fn new(location: NupRomFsLocation, package: Arc<dyn AsRef<[u8]> + Send + Sync>) -> Self {
        let total_ram =
            usize::try_from(ryujinx_common::system_interop::total_physical_memory_bytes())
                .unwrap_or(16 * 1024 * 1024 * 1024);
        let max_bytes = (total_ram / 32).clamp(256 * 1024 * 1024, 512 * 1024 * 1024);
        Self::with_cache_limits(location, package, max_bytes, NUP_DISK_CACHE_THRESHOLD_BYTES)
    }

    /// Build on-demand virtual `RomFS` storage backed directly by an OS file
    /// handle via positioned `seek_read` / `read_at` (avoids mapping 15-30 GiB
    /// Switch 2 `.nup` files into the process working set).
    #[must_use]
    pub fn from_file(location: NupRomFsLocation, file: std::fs::File, file_len: u64) -> Self {
        let total_ram =
            usize::try_from(ryujinx_common::system_interop::total_physical_memory_bytes())
                .unwrap_or(16 * 1024 * 1024 * 1024);
        let max_bytes = (total_ram / 32).clamp(256 * 1024 * 1024, 512 * 1024 * 1024);
        let disk_slots = Self::make_disk_slots(location.layout.extents.len());
        Self {
            storage_id: next_nup_storage_id(),
            location,
            backing: NupPackageBacking::File {
                pool: ReadFilePool::from_single(file),
                len: file_len,
            },
            disk_slots,
            cache: parking_lot::Mutex::new(NupExtentCache::new(
                max_bytes,
                NUP_DISK_CACHE_THRESHOLD_BYTES,
            )),
        }
    }

    /// Build on-demand virtual `RomFS` storage backed by positioned OS file I/O
    /// at `path`, pooling independent read-only handles on Windows so
    /// concurrent reads never serialize on one `FILE_OBJECT`.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if `path` cannot be opened or stat'd.
    pub fn from_path(location: NupRomFsLocation, path: &Path) -> std::io::Result<Self> {
        let pool = ReadFilePool::open_path(path)?;
        let file_len = pool.get().metadata()?.len();
        let total_ram =
            usize::try_from(ryujinx_common::system_interop::total_physical_memory_bytes())
                .unwrap_or(16 * 1024 * 1024 * 1024);
        let max_bytes = (total_ram / 32).clamp(256 * 1024 * 1024, 512 * 1024 * 1024);
        let disk_slots = Self::make_disk_slots(location.layout.extents.len());
        Ok(Self {
            storage_id: next_nup_storage_id(),
            location,
            backing: NupPackageBacking::File {
                pool,
                len: file_len,
            },
            disk_slots,
            cache: parking_lot::Mutex::new(NupExtentCache::new(
                max_bytes,
                NUP_DISK_CACHE_THRESHOLD_BYTES,
            )),
        })
    }

    /// Build on-demand virtual `RomFS` storage with explicit RAM LRU budget and
    /// disk-backed streaming threshold (primarily for deterministic testing).
    #[must_use]
    pub fn with_cache_limits(
        location: NupRomFsLocation,
        package: Arc<dyn AsRef<[u8]> + Send + Sync>,
        max_ram_bytes: usize,
        disk_threshold: u64,
    ) -> Self {
        let disk_slots = Self::make_disk_slots(location.layout.extents.len());
        Self {
            storage_id: next_nup_storage_id(),
            location,
            backing: NupPackageBacking::Memory(package),
            disk_slots,
            cache: parking_lot::Mutex::new(NupExtentCache::new(max_ram_bytes, disk_threshold)),
        }
    }

    fn read_compressed_extent(
        &self,
        ext_idx: usize,
        ext: &ryujinx_libhac::package::VirtualRomFsExtent,
        rel: u64,
        dst: &mut [u8],
    ) -> bool {
        // Lock-free fast path for immutable disk-backed extents (large Switch 2
        // `.pak`/`.ucas` archives): bypasses `self.cache.lock()` and avoids
        // `Arc` refcount churn.
        if let Some(disk_hit) = self.disk_slots.get(ext_idx).and_then(OnceLock::get) {
            return disk_hit.read_at(rel, dst);
        }
        // Lock-free per-thread weak cache for hot RAM-backed compressed extents
        // (keyed by `storage_id` so distinct storages never alias and `Weak`
        // never pins evicted RAM past LRU eviction or drop).
        if let Some(ram_hit) = tls_nup_ram_get(self.storage_id, ext_idx) {
            return ram_hit.read_at(rel, dst);
        }
        let (hit_or_slot, disk_threshold, max_ram_bytes) = {
            let mut cache = self.cache.lock();
            let thresh = cache.disk_threshold;
            let max_ram = cache.max_ram_bytes;
            let res = cache
                .get(ext_idx)
                .map_or_else(|| Err(cache.acquire_inflight(ext_idx)), Ok);
            drop(cache);
            (res, thresh, max_ram)
        };
        let plain = match hit_or_slot {
            Ok(hit) => hit,
            Err(slot) => {
                let mut slot_guard = slot.lock();
                if let Some(hit) = slot_guard.as_ref() {
                    Arc::clone(hit)
                } else {
                    let cached = if ext.size > disk_threshold {
                        if let Some(mapped) = DiskCachedExtent::create_from_backing(
                            &self.backing,
                            ext.extent_offset,
                            ext.extent_size,
                            ext.size,
                            ext.codec,
                            &ext.sha256,
                        ) {
                            CachedNupExtent::Disk(mapped)
                        } else if ext.size <= u64::try_from(max_ram_bytes).unwrap_or(u64::MAX) {
                            let Some(dec) = self.backing.decompress_extent(
                                ext.extent_offset,
                                ext.extent_size,
                                ext.size,
                                ext.codec,
                            ) else {
                                self.cache.lock().cancel_inflight(ext_idx);
                                return false;
                            };
                            CachedNupExtent::Ram(dec)
                        } else {
                            tracing::error!(
                                ext_idx,
                                uncompressed_size = ext.size,
                                max_ram_bytes,
                                "disk-backed NUP extent cache failed and extent exceeds RAM cache budget"
                            );
                            self.cache.lock().cancel_inflight(ext_idx);
                            return false;
                        }
                    } else {
                        let Some(dec) = self.backing.decompress_extent(
                            ext.extent_offset,
                            ext.extent_size,
                            ext.size,
                            ext.codec,
                        ) else {
                            self.cache.lock().cancel_inflight(ext_idx);
                            return false;
                        };
                        CachedNupExtent::Ram(dec)
                    };
                    let arc = Arc::new(cached);
                    if matches!(arc.as_ref(), CachedNupExtent::Disk(_)) {
                        if let Some(disk_slot) = self.disk_slots.get(ext_idx) {
                            let _ = disk_slot.set(Arc::clone(&arc));
                        }
                    }
                    *slot_guard = Some(Arc::clone(&arc));
                    drop(slot_guard);
                    self.cache.lock().insert(ext_idx, Arc::clone(&arc));
                    arc
                }
            }
        };
        tls_nup_ram_insert(self.storage_id, ext_idx, &plain);
        plain.read_at(rel, dst)
    }
}

impl DataStorage for NupRomFsStorage {
    fn size(&self) -> u64 {
        self.location.layout.total_size
    }

    fn read(&self, offset: u64, buf: &mut [u8]) -> bool {
        crate::storage_timing::note_read(buf.len());
        let layout = &self.location.layout;
        let len = u64::try_from(buf.len()).unwrap_or(u64::MAX);
        if offset.saturating_add(len) > layout.total_size {
            return false;
        }
        let mut cur = offset;
        let mut dst_pos = 0usize;

        // 1. Synthesized RomFS header + hash/metadata tables in RAM.
        if cur < layout.data_offset {
            let hdr_end = layout.data_offset.min(offset + len);
            let take = usize::try_from(hdr_end - cur).unwrap_or(0);
            let src_start = usize::try_from(cur).unwrap_or(0);
            let Some(src) = layout.header_and_tables.get(src_start..src_start + take) else {
                return false;
            };
            buf[dst_pos..dst_pos + take].copy_from_slice(src);
            cur = hdr_end;
            dst_pos += take;
        }

        // 2. Virtual file data region backed by `.nup` extents.
        let extents = &layout.extents;
        while dst_pos < buf.len() {
            let rem = buf.len() - dst_pos;
            let idx = extents.partition_point(|e| e.virt_offset <= cur);
            if idx > 0 {
                let ext_idx = idx - 1;
                let ext = &extents[ext_idx];
                let ext_end = ext.virt_offset.saturating_add(ext.size);
                if cur < ext_end {
                    let take = usize::try_from((ext_end - cur).min(rem as u64)).unwrap_or(0);
                    let rel = cur - ext.virt_offset;
                    match ext.codec {
                        NupCodec::Raw => {
                            let Some(abs_off) = ext.extent_offset.checked_add(rel) else {
                                return false;
                            };
                            if !self
                                .backing
                                .read_exact_at(abs_off, &mut buf[dst_pos..dst_pos + take])
                            {
                                return false;
                            }
                        }
                        NupCodec::Zstd | NupCodec::Lz4Block => {
                            if !self.read_compressed_extent(
                                ext_idx,
                                ext,
                                rel,
                                &mut buf[dst_pos..dst_pos + take],
                            ) {
                                return false;
                            }
                        }
                    }
                    cur = cur.saturating_add(take as u64);
                    dst_pos += take;
                    continue;
                }
            }

            // Alignment padding gap between files (or trailing padding).
            let next_start = extents
                .get(idx)
                .map_or(layout.total_size, |e| e.virt_offset);
            let gap = usize::try_from(next_start.saturating_sub(cur).min(rem as u64)).unwrap_or(0);
            if gap == 0 {
                return false;
            }
            buf[dst_pos..dst_pos + gap].fill(0);
            cur = cur.saturating_add(gap as u64);
            dst_pos += gap;
        }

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
    let (nsp, cnmts, base_app) =
        load_application_from_nsp_base_at_index(nsp_data, key_set, base, program_index)?;
    let Some(patch_cnmt) = select_bundled_patch_cnmt(&cnmts, base_app.title_id) else {
        return Ok(base_app);
    };
    let (upd_control, upd_icon) = patch_cnmt
        .content_of_index(ContentType::Control, program_index)
        .or_else(|| patch_cnmt.content_of(ContentType::Control))
        .and_then(|entry| nsp.open(nsp_data, &entry.nca_file_name()))
        .map_or((None, None), |data| {
            read_control_nacp_and_icon(data, key_set)
        });
    let Some(patch_prog_entry) = patch_cnmt
        .content_of_index(ContentType::Program, program_index)
        .or_else(|| {
            (program_index == 0)
                .then(|| patch_cnmt.content_of(ContentType::Program))
                .flatten()
        })
    else {
        return Ok(ApplicationImage {
            control: upd_control.or(base_app.control),
            icon_jpeg: upd_icon.or(base_app.icon_jpeg),
            ..base_app
        });
    };
    let patch_prog_name = patch_prog_entry.nca_file_name();
    let patch_prog_data = nsp
        .open(nsp_data, &patch_prog_name)
        .ok_or_else(|| AppLoadError::ProgramNcaMissing(patch_prog_name.clone()))?;
    apply_patch_program_to_base(
        base_app,
        nsp_data,
        nsp_data,
        patch_prog_data,
        false,
        upd_control,
        upd_icon,
        key_set,
        base,
    )
}

fn select_bundled_patch_cnmt(
    cnmts: &[ryujinx_libhac::cnmt::Cnmt],
    base_title_id: u64,
) -> Option<&ryujinx_libhac::cnmt::Cnmt> {
    cnmts
        .iter()
        .filter(|c| {
            c.meta_type == ContentMetaType::Patch
                && (c.title_id & !0xFFF) == (base_title_id & !0xFFF)
        })
        .max_by_key(|c| c.version)
}

fn load_application_from_nsp_base_at_index(
    nsp_data: &[u8],
    key_set: &mut KeySet,
    base: u64,
    program_index: u8,
) -> Result<(Nsp, Vec<ryujinx_libhac::cnmt::Cnmt>, ApplicationImage), AppLoadError> {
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

    // 2. Parse all CNMTs so callers can both load the Application and layer any
    //    bundled Patch CNMT (e.g. Super-NSPs).
    let cnmts: Vec<_> = nsp
        .nca_entries()
        .filter(|e| e.name.ends_with(".cnmt.nca"))
        .filter_map(|e| nsp.open(nsp_data, &e.name))
        .filter_map(|data| parse_meta_nca(data, key_set))
        .collect();
    let cnmt = cnmts
        .iter()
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

    let base_app = ApplicationImage {
        program,
        title_id,
        romfs,
        romfs_from_update: false,
        ncz_romfs: None,
        bktr_romfs: None,
        slice_romfs: None,
        nup_romfs: None,
        control,
        icon_jpeg,
    };
    Ok((nsp, cnmts, base_app))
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
    let (xci, cnmts, base_app) =
        load_application_from_xci_base_at_index(xci_data, key_set, base, program_index)?;
    // Revised retail Switch cartridges (Rev 1..Rev N) and Super-XCIs bundle a
    // matching `Patch` CNMT + BKTR update NCA directly inside the `secure`
    // partition alongside the base `Application` NCA. Layer the highest-version
    // bundled patch automatically unless an explicit external update overrides it.
    let Some(patch_cnmt) = select_bundled_patch_cnmt(&cnmts, base_app.title_id) else {
        return Ok(base_app);
    };
    let (upd_control, upd_icon) = patch_cnmt
        .content_of_index(ContentType::Control, program_index)
        .or_else(|| patch_cnmt.content_of(ContentType::Control))
        .and_then(|entry| xci.open(xci_data, &entry.nca_file_name()))
        .map_or((None, None), |data| {
            read_control_nacp_and_icon(data, key_set)
        });
    let Some(patch_prog_entry) = patch_cnmt
        .content_of_index(ContentType::Program, program_index)
        .or_else(|| {
            (program_index == 0)
                .then(|| patch_cnmt.content_of(ContentType::Program))
                .flatten()
        })
    else {
        return Ok(ApplicationImage {
            control: upd_control.or(base_app.control),
            icon_jpeg: upd_icon.or(base_app.icon_jpeg),
            ..base_app
        });
    };
    let patch_prog_name = patch_prog_entry.nca_file_name();
    let patch_prog_data = xci
        .open(xci_data, &patch_prog_name)
        .ok_or_else(|| AppLoadError::ProgramNcaMissing(patch_prog_name.clone()))?;
    apply_patch_program_to_base(
        base_app,
        xci_data,
        xci_data,
        patch_prog_data,
        false,
        upd_control,
        upd_icon,
        key_set,
        base,
    )
}

fn load_application_from_xci_base_at_index(
    xci_data: &[u8],
    key_set: &mut KeySet,
    base: u64,
    program_index: u8,
) -> Result<(Xci, Vec<ryujinx_libhac::cnmt::Cnmt>, ApplicationImage), AppLoadError> {
    let xci = Xci::read(xci_data).map_err(|e| AppLoadError::Xci(e.to_string()))?;

    // Import any tickets bundled inside the secure partition (present on
    // revised cartridges with bundled updates and custom Super-XCIs).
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

    let cnmts: Vec<_> = xci
        .nca_entries()
        .filter(|e| e.name.ends_with(".cnmt.nca"))
        .filter_map(|e| xci.open(xci_data, &e.name))
        .filter_map(|data| parse_meta_nca(data, key_set))
        .collect();
    let cnmt = cnmts
        .iter()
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

    let base_app = ApplicationImage {
        program,
        title_id,
        romfs,
        romfs_from_update: false,
        ncz_romfs: None,
        bktr_romfs: None,
        slice_romfs: None,
        nup_romfs: None,
        control,
        icon_jpeg,
    };
    Ok((xci, cnmts, base_app))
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
    let (nsz, cnmts, base_app) =
        load_application_from_nsz_base_at_index(nsz_data, key_set, base, program_index)?;
    let Some(patch_cnmt) = select_bundled_patch_cnmt(&cnmts, base_app.title_id) else {
        return Ok(base_app);
    };
    let (upd_control, upd_icon) =
        read_nsz_control_at_index(&nsz, nsz_data, key_set, patch_cnmt, program_index);
    let Some(patch_prog_entry) = patch_cnmt
        .content_of_index(ContentType::Program, program_index)
        .or_else(|| {
            (program_index == 0)
                .then(|| patch_cnmt.content_of(ContentType::Program))
                .flatten()
        })
    else {
        return Ok(ApplicationImage {
            control: upd_control.or(base_app.control),
            icon_jpeg: upd_icon.or(base_app.icon_jpeg),
            ..base_app
        });
    };
    let patch_prog_name = patch_prog_entry.nca_file_name();
    let (patch_is_ncz, patch_prog_data) = nsz
        .open_nca_or_ncz(nsz_data, &patch_prog_name)
        .ok_or_else(|| AppLoadError::ProgramNcaMissing(patch_prog_name.clone()))?;
    apply_patch_program_to_base(
        base_app,
        nsz_data,
        nsz_data,
        patch_prog_data,
        patch_is_ncz,
        upd_control,
        upd_icon,
        key_set,
        base,
    )
}

fn load_application_from_nsz_base_at_index(
    nsz_data: &[u8],
    key_set: &mut KeySet,
    base: u64,
    program_index: u8,
) -> Result<(Nsz, Vec<ryujinx_libhac::cnmt::Cnmt>, ApplicationImage), AppLoadError> {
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

    let cnmts: Vec<_> = nsz
        .nca_entries()
        .filter(|e| e.name.ends_with(".cnmt.nca"))
        .filter_map(|e| nsz.open(nsz_data, &e.name))
        .filter_map(|data| parse_meta_nca(data, key_set))
        .collect();
    let cnmt = cnmts
        .iter()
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
        read_nsz_control_at_index(&nsz, nsz_data, key_set, cnmt, program_index);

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
        let base_app = ApplicationImage {
            program,
            title_id,
            romfs,
            romfs_from_update: false,
            ncz_romfs: None,
            bktr_romfs: None,
            slice_romfs: None,
            nup_romfs: None,
            control,
            icon_jpeg,
        };
        return Ok((nsz, cnmts, base_app));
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

    let base_app = ApplicationImage {
        program,
        title_id,
        romfs: None,
        romfs_from_update: false,
        ncz_romfs,
        bktr_romfs: None,
        slice_romfs: None,
        nup_romfs: None,
        control,
        icon_jpeg,
    };
    Ok((nsz, cnmts, base_app))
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
        nup_romfs: None,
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
        nup_romfs: None,
        control: None,
        icon_jpeg: None,
    })
}

/// Load an application from a Switch / Switch 2 `.nup` (`NUP\x01`) unencrypted
/// multi-package container, merging any bundled base + update `ExeFS`, `RomFS`,
/// and TLV metadata (`control.nacp`, icon, `main.npdm`).
///
/// # Errors
///
/// Returns [`AppLoadError::Nup`] or [`AppLoadError::Loader`] if the container
/// TOC, `ExeFS` `NSO`s, or virtual `RomFS` layout are malformed.
pub fn load_application_from_nup(
    nup_data: &[u8],
    base: u64,
) -> Result<ApplicationImage, AppLoadError> {
    let nup = Nup::read(nup_data).map_err(|e| AppLoadError::Nup(e.to_string()))?;
    let meta = nup.merged_metadata(nup_data);
    let mut exefs_entries = nup
        .read_merged_exefs_entries(nup_data)
        .map_err(|e| AppLoadError::Nup(e.to_string()))?;
    if !exefs_entries.iter().any(|(name, _)| name == "main.npdm") {
        if let Some(npdm_bytes) = meta.npdm.clone() {
            exefs_entries.push(("main.npdm".to_owned(), npdm_bytes));
        }
    }
    let mut program = ProgramImage::from_exefs_entries(&exefs_entries, base, &[])?;
    let title_id = nup
        .application_title_id()
        .filter(|&id| id != 0)
        .unwrap_or(program.title_id);
    if program.title_id == 0 {
        program.title_id = title_id;
    }
    let nup_romfs = nup
        .build_merged_virtual_romfs_layout()
        .map_err(|e| AppLoadError::Nup(e.to_string()))?
        .map(|layout| NupRomFsLocation {
            layout: Arc::new(layout),
        });
    let control = meta
        .nacp
        .as_deref()
        .filter(|b| Nacp::looks_plaintext(b))
        .and_then(|b| Nacp::from_bytes(b).ok())
        .or_else(|| {
            (meta.title_name.is_some()
                || meta.publisher.is_some()
                || meta.display_version.is_some())
            .then(|| {
                Nacp::from_metadata(
                    meta.title_name.as_deref(),
                    meta.publisher.as_deref(),
                    meta.display_version.as_deref(),
                )
            })
        });
    Ok(ApplicationImage {
        program,
        title_id,
        romfs: None,
        romfs_from_update: false,
        ncz_romfs: None,
        bktr_romfs: None,
        slice_romfs: None,
        nup_romfs,
        control,
        icon_jpeg: meta.icon,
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
    // 1. Load unpatched base application first (populates base tickets + base Program NCA/NCZ RomFS).
    //    External updates always delta directly against the base `Application` NCA, never a bundled patch.
    let base_app = if base_is_xci {
        load_application_from_xci_base_at_index(base_data, key_set, base, program_index)?.2
    } else {
        // `load_application_from_nsz_base_at_index` handles both plain `.nca` (NSP) and `.ncz` (NSZ)!
        load_application_from_nsz_base_at_index(base_data, key_set, base, program_index)?.2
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

    apply_patch_program_to_base(
        base_app,
        base_data,
        update_nsp_data,
        patch_prog_data,
        patch_is_ncz,
        upd_control,
        upd_icon,
        key_set,
        base,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn apply_patch_program_to_base(
    base_app: ApplicationImage,
    base_data: &[u8],
    update_nsp_data: &[u8],
    patch_prog_data: &[u8],
    patch_is_ncz: bool,
    upd_control: Option<Nacp>,
    upd_icon: Option<Vec<u8>>,
    key_set: &KeySet,
    base: u64,
) -> Result<ApplicationImage, AppLoadError> {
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
        nup_romfs: None,
        control: upd_control.or(base_app.control),
        icon_jpeg: upd_icon.or(base_app.icon_jpeg),
    })
}

/// Lightweight metadata scanner for the game library (never decrypts `ExeFS` or
/// `RomFS` -- only reads CNMT + small Control NCA or NRO `ASET`).
#[must_use]
#[allow(clippy::too_many_lines)]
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

    let ext_str = if data.get(0..4) == Some(NUP_MAGIC.as_slice()) {
        "nup"
    } else {
        ext.as_str()
    };

    match ext_str {
        "nup" => {
            let nup = Nup::read(data).ok()?;
            let meta = nup.merged_metadata(data);
            let title_id = nup.application_title_id().unwrap_or(0);
            let nacp = meta.nacp.as_deref().and_then(|b| Nacp::from_bytes(b).ok());
            let name = meta
                .title_name
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    nacp.as_ref()
                        .and_then(Nacp::first_named_title)
                        .map(|t| t.name.clone())
                })
                .unwrap_or(fallback_name);
            let publisher = meta
                .publisher
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    nacp.as_ref()
                        .and_then(Nacp::first_named_title)
                        .map(|t| t.publisher.clone())
                })
                .unwrap_or_default();
            let display_version = meta
                .display_version
                .filter(|s| !s.is_empty())
                .or_else(|| nacp.as_ref().map(|n| n.display_version().to_owned()))
                .unwrap_or_default();
            Some(TitleMetadata {
                title_id,
                name,
                publisher,
                display_version,
                format: if title_id >= 0x0400_0000_0000_0000 {
                    "NUP (S2)"
                } else {
                    "NUP"
                },
                icon_jpeg: meta.icon,
            })
        }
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
            for entry in xci.entries() {
                if Path::new(&entry.name)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("tik"))
                {
                    if let Some(bytes) = xci.open(data, &entry.name) {
                        if let Ok(ticket) = Ticket::read(bytes) {
                            if let Some(key) = ticket.common_title_key() {
                                key_set.add_title_key(ticket.rights_id, key);
                            }
                        }
                    }
                }
            }
            let cnmts: Vec<_> = xci
                .nca_entries()
                .filter(|e| e.name.ends_with(".cnmt.nca"))
                .filter_map(|e| xci.open(data, &e.name))
                .filter_map(|b| parse_meta_nca(b, key_set))
                .collect();
            let cnmt = cnmts
                .iter()
                .find(|c| c.meta_type == ContentMetaType::Application)?;
            let patch_ctrl = select_bundled_patch_cnmt(&cnmts, cnmt.title_id)
                .and_then(|p| p.content_of(ContentType::Control))
                .and_then(|e| xci.open(data, &e.nca_file_name()))
                .map(|b| read_control_nacp_and_icon(b, key_set));
            let (base_nacp, base_icon) = cnmt
                .content_of(ContentType::Control)
                .and_then(|e| xci.open(data, &e.nca_file_name()))
                .map_or((None, None), |b| read_control_nacp_and_icon(b, key_set));
            let (nacp, icon_jpeg) = match patch_ctrl {
                Some((p_nacp, p_icon)) => (p_nacp.or(base_nacp), p_icon.or(base_icon)),
                None => (base_nacp, base_icon),
            };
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
            let cnmts: Vec<_> = nsz
                .nca_entries()
                .filter(|e| e.name.ends_with(".cnmt.nca"))
                .filter_map(|e| nsz.open(data, &e.name))
                .filter_map(|b| parse_meta_nca(b, key_set))
                .collect();
            let cnmt = cnmts
                .iter()
                .find(|c| c.meta_type == ContentMetaType::Application)?;
            let patch_ctrl = select_bundled_patch_cnmt(&cnmts, cnmt.title_id)
                .map(|p| read_nsz_control_at_index(&nsz, data, key_set, p, 0));
            let (base_nacp, base_icon) = read_nsz_control_at_index(&nsz, data, key_set, cnmt, 0);
            let (nacp, icon_jpeg) = match patch_ctrl {
                Some((p_nacp, p_icon)) => (p_nacp.or(base_nacp), p_icon.or(base_icon)),
                None => (base_nacp, base_icon),
            };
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
    use super::{DataStorage, SliceRomFsStorage, load_application_from_nsp};
    use crate::storage_timing::take_read_bytes;

    #[test]
    fn reading_game_data_takes_time_on_the_emulated_medium() {
        let package = std::sync::Arc::new((0..64).collect::<Vec<u8>>());
        let storage = SliceRomFsStorage::new(8, 32, package);
        let _ = take_read_bytes();
        let mut buf = [0u8; 16];
        assert!(storage.read(4, &mut buf));
        assert_eq!(buf[0], 12);
        assert!(storage.read(20, &mut buf[..3]));
        assert_eq!(take_read_bytes(), 19);
    }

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

    #[test]
    #[ignore = "manual: audits real Switch 2 .nup packages in $RYUJINX_TEST_S2ROMS"]
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    fn verifies_real_switch2_nup_packages_and_audits_isa() {
        use ryujinx_horizon::services::fs_proxy::DataStorage as _;
        use std::collections::{BTreeMap, BTreeSet};
        use std::path::PathBuf;

        fn collect_nups(dir: &std::path::Path, out: &mut Vec<PathBuf>) {
            if let Ok(rd) = std::fs::read_dir(dir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.is_dir() {
                        collect_nups(&p, out);
                    } else if p
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("nup"))
                    {
                        out.push(p);
                    }
                }
            }
        }

        let s2_dir = PathBuf::from(std::env::var("RYUJINX_TEST_S2ROMS").unwrap_or_else(|_| {
            r"D:\Emulation\Handheld Emulation\Nintendo Switch Emulation\S2Roms".to_string()
        }));
        if !s2_dir.exists() {
            eprintln!("S2Roms directory missing: {}", s2_dir.display());
            return;
        }

        let mut nups = Vec::new();
        collect_nups(&s2_dir, &mut nups);
        nups.sort();
        assert!(!nups.is_empty(), "expected at least one .nup in S2Roms");

        let table = armeilleure::decoders::OpCodeTable::new_a64();

        for path in &nups {
            eprintln!("\n============================================================");
            eprintln!("[NUP] {}", path.display());
            let map = test_mmap(path);
            let nup = ryujinx_libhac::package::Nup::read(&map).expect("parse NUP header/TOC");
            assert!(nup.verify_toc_hash(&map), "TOC SHA-256 mismatch");
            let meta = nup.merged_metadata(&map);
            let tid = nup.application_title_id().unwrap_or(0);
            let exefs = nup.read_merged_exefs_entries(&map).expect("merged exefs");
            let total_romfs = nup.files().len();
            eprintln!(
                "  tid={tid:016x} packages={} toc_entries={total_romfs} exefs_files={:?} nacp={} npdm={} icon={}",
                nup.packages().len(),
                exefs
                    .iter()
                    .map(|(n, b)| (n.as_str(), b.len()))
                    .collect::<Vec<_>>(),
                meta.nacp.is_some(),
                meta.npdm.is_some(),
                meta.icon.is_some(),
            );
            if let Some(nacp_bytes) = &meta.nacp {
                if let Ok(nacp) = ryujinx_libhac::nacp::Nacp::from_bytes(nacp_bytes) {
                    let name = nacp.first_named_title().map(|t| t.name.clone());
                    eprintln!("  NACP title={name:?} version={:?}", nacp.display_version());
                }
            }
            if let Some(npdm_bytes) = &meta.npdm {
                if let Ok(npdm) = ryujinx_libhac::npdm::Npdm::read(npdm_bytes) {
                    eprintln!(
                        "  NPDM title={:?} 64bit={} as_type={} sys_res={:#x} stack={:#x} prio={} core={}",
                        npdm.title_name,
                        npdm.is_64bit,
                        npdm.address_space_type,
                        npdm.system_resource_size,
                        npdm.main_thread_stack_size,
                        npdm.main_thread_priority,
                        npdm.main_thread_core
                    );
                }
            }

            // Decompress & SHA-256 verify EVERY NSO module, and audit AArch64 opcodes + dynamic symbols.
            let mut total_insts: u64 = 0;
            let mut unknown_groups: BTreeMap<u32, (u64, u32)> = BTreeMap::new();
            let mut nvn_syms: BTreeSet<String> = BTreeSet::new();
            let mut service_hints: BTreeSet<String> = BTreeSet::new();

            for (name, raw) in &exefs {
                if raw.len() >= 4 && &raw[..4] == b"NSO0" {
                    let nso = ryujinx_libhac::nso::Nso::read(raw)
                        .unwrap_or_else(|e| panic!("NSO::read failed on {name}: {e:?}"));
                    let hash_ok = nso.verify_hashes();
                    eprintln!(
                        "  NSO {name:10} flags={:#04x} text={}B rodata={}B data={}B bss={}B hash_ok={hash_ok}",
                        nso.flags,
                        nso.text.data.len(),
                        nso.rodata.data.len(),
                        nso.data.data.len(),
                        nso.bss_size
                    );
                    assert!(hash_ok, "SHA-256 hash check failed for {name}");

                    for chunk in nso.text.data.chunks_exact(4) {
                        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        total_insts += 1;
                        let op = table.decode(0, word);
                        if matches!(op, armeilleure::decoders::OpCode::Undefined(_)) {
                            // Group by top 11 bits (`[31:21]`) + low bit pattern fingerprint.
                            let key = (word >> 21) & 0x7FF;
                            let entry = unknown_groups.entry(key).or_insert((0, word));
                            entry.0 += 1;
                        }
                    }

                    // Extract printable ASCII strings from `.rodata` to inspect imported symbols & services.
                    for run in nso.rodata.data.split(|&b| !(0x20..=0x7E).contains(&b)) {
                        if run.len() < 4 || run.len() > 96 {
                            continue;
                        }
                        if let Ok(s) = std::str::from_utf8(run) {
                            if s.starts_with("nvn")
                                || s.starts_with("_ZN2nv")
                                || s.starts_with("_ZN2nn2gs")
                                || s.starts_with("_ZN2nn2vi")
                                || s.starts_with("_ZN2nn3hid")
                                || s.starts_with("_ZN2nn5audio")
                                || s.starts_with("_ZN2nn6camera")
                                || s.starts_with("_ZN2nn10streamplay")
                                || s.starts_with("_ZN2nn5codec")
                                || s.starts_with("_ZN2nn5album")
                            {
                                nvn_syms.insert(s.to_string());
                            }
                            if matches!(
                                s,
                                "aud:u"
                                    | "auddmg:u"
                                    | "audsmx:u"
                                    | "banana"
                                    | "chat:u"
                                    | "ectx:aw"
                                    | "imf"
                                    | "mnpp:app"
                                    | "stpl:u"
                                    | "nvdrv"
                                    | "nvdrv:a"
                                    | "nvdrv:s"
                                    | "nvdrv:t"
                                    | "nvgem:c"
                                    | "nvgem:cd"
                                    | "nvmemp"
                                    | "vi:u"
                                    | "vi:s"
                                    | "vi:m"
                                    | "hid"
                                    | "hid:sys"
                                    | "audren:u"
                                    | "audout:u"
                                    | "audin:u"
                                    | "cam:u"
                                    | "nmouse"
                            ) {
                                service_hints.insert(s.to_string());
                            }
                        }
                    }
                }
            }

            let mut unk_sorted: Vec<(u64, u32, u32)> = unknown_groups
                .into_iter()
                .map(|(k, (cnt, sample))| (cnt, k, sample))
                .collect();
            unk_sorted.sort_by_key(|a| std::cmp::Reverse(a.0));
            let total_unk: u64 = unk_sorted.iter().map(|x| x.0).sum();
            eprintln!(
                "  ISA audit: total_insts={total_insts} unknown={total_unk} ({:.3}%) unique_top11={}",
                (total_unk as f64 / total_insts.max(1) as f64) * 100.0,
                unk_sorted.len()
            );
            for (cnt, key, sample) in unk_sorted.iter().take(25) {
                eprintln!("    top11={key:#05x} ({key:011b}) count={cnt:8} sample={sample:#010x}");
            }
            eprintln!(
                "  Service string hits ({}): {:?}",
                service_hints.len(),
                service_hints
            );
            eprintln!(
                "  NVN/SDK symbol hits ({}) sample: {:?}",
                nvn_syms.len(),
                nvn_syms.iter().take(40).collect::<Vec<_>>()
            );

            // Full application load + virtual RomFS mount verification.
            let app = super::load_application_from_nup(&map, 0).expect("load_application_from_nup");
            assert_eq!(app.title_id, tid);
            let loc = app.nup_romfs.expect("NUP has virtual RomFS");
            let storage = super::NupRomFsStorage::new(loc, map);
            let mut hdr = [0u8; 8];
            assert!(storage.read(0, &mut hdr));
            assert_eq!(
                u64::from_le_bytes(hdr),
                0x50,
                "Virtual RomFS header size 0x50"
            );
            eprintln!(
                "  Virtual RomFS mounted OK: total_size={} MiB, entries={total_romfs}",
                storage.size() / (1024 * 1024),
            );
        }
    }

    #[test]
    fn nup_disk_mapped_extent_streams_zstd_and_cleans_up_on_drop() {
        use super::{CachedNupExtent, NupRomFsLocation, NupRomFsStorage};
        use ryujinx_horizon::services::fs_proxy::DataStorage;
        use ryujinx_libhac::package::{NupCodec, VirtualRomFsExtent, VirtualRomFsLayout};
        use std::sync::Arc;

        // Build a valid RFC 8878 single-segment Zstd frame with one raw last
        // block carrying 4096 deterministic bytes (tests the full Zstd stream
        // decoder -> disk temp file -> seek_read/read_at -> Drop cleanup).
        let plain: Vec<u8> = (0..4096u32)
            .map(|i| ((i.wrapping_mul(37)) & 0xFF) as u8)
            .collect();
        let mut zstd_frame = Vec::with_capacity(4 + 1 + 2 + 3 + plain.len());
        zstd_frame.extend_from_slice(&[0x28, 0xB5, 0x2F, 0xFD]); // Zstd magic
        zstd_frame.push(0x60); // FHD: FCS_Field_Size=1 (2 bytes, +256), Single_Segment=1
        zstd_frame.extend_from_slice(&u16::try_from(plain.len() - 256).unwrap().to_le_bytes());
        let block_hdr: u32 = ((u32::try_from(plain.len()).unwrap()) << 3) | 1; // Last_Block=1, Raw=0
        zstd_frame.extend_from_slice(&block_hdr.to_le_bytes()[..3]);
        zstd_frame.extend_from_slice(&plain);

        let extent = VirtualRomFsExtent {
            virt_offset: 0x50,
            size: u64::try_from(plain.len()).unwrap(),
            extent_offset: 0,
            extent_size: u64::try_from(zstd_frame.len()).unwrap(),
            codec: NupCodec::Zstd,
            sha256: [0u8; 32],
        };
        let layout = VirtualRomFsLayout {
            header_and_tables: vec![0xAA; 0x50],
            data_offset: 0x50,
            total_size: 0x50 + u64::try_from(plain.len()).unwrap(),
            extents: vec![extent],
        };
        // Set `disk_threshold = 1024` so the 4096-byte Zstd extent takes the
        // ephemeral disk-backed path rather than the RAM LRU.
        let storage = NupRomFsStorage::with_cache_limits(
            NupRomFsLocation {
                layout: Arc::new(layout),
            },
            Arc::new(zstd_frame),
            2048,
            1024,
        );

        let mut slice1 = [0u8; 512];
        assert!(storage.read(0x50 + 100, &mut slice1));
        assert_eq!(&slice1[..], &plain[100..612]);

        let mut slice2 = [0u8; 768];
        assert!(storage.read(0x50 + 3000, &mut slice2));
        assert_eq!(&slice2[..], &plain[3000..3768]);

        // Verify the extent landed in both the lock-free `disk_slots` table
        // and `cache.disk_entries` (not RAM), and capture its path.
        assert!(
            storage.disk_slots[0].get().is_some(),
            "disk-backed extent must populate lock-free disk_slots"
        );
        let temp_path = {
            let cache = storage.cache.lock();
            assert_eq!(cache.ram_entries.len(), 0);
            assert_eq!(cache.disk_entries.len(), 1);
            match cache.disk_entries.get(&0).unwrap().as_ref() {
                CachedNupExtent::Disk(d) => d.path.clone(),
                CachedNupExtent::Ram(_) => panic!("expected disk-backed extent"),
            }
        };

        // Dropping storage must close and remove the temp file cleanly on Windows & Unix.
        drop(storage);
        assert!(
            !temp_path.exists(),
            "ephemeral disk-backed NUP cache file {} was not cleaned up on drop",
            temp_path.display()
        );
    }

    #[test]
    fn select_bundled_patch_cnmt_picks_highest_matching_version() {
        use ryujinx_libhac::cnmt::{Cnmt, ContentMetaType};

        let base_tid = 0x0100_6F80_0232_6000_u64;
        let cnmts = vec![
            Cnmt {
                title_id: base_tid,
                version: 0,
                meta_type: ContentMetaType::Application,
                contents: Vec::new(),
            },
            Cnmt {
                title_id: base_tid | 0x800,
                version: 65_536,
                meta_type: ContentMetaType::Patch,
                contents: Vec::new(),
            },
            Cnmt {
                title_id: 0x0100_9999_0000_0800,
                version: 9_999_999,
                meta_type: ContentMetaType::Patch,
                contents: Vec::new(),
            },
            Cnmt {
                title_id: base_tid | 0x800,
                version: 1_835_008,
                meta_type: ContentMetaType::Patch,
                contents: Vec::new(),
            },
            Cnmt {
                title_id: base_tid | 0x001,
                version: 9_999_999,
                meta_type: ContentMetaType::AddOnContent,
                contents: Vec::new(),
            },
        ];

        let picked =
            super::select_bundled_patch_cnmt(&cnmts, base_tid).expect("matching bundled patch");
        assert_eq!(picked.title_id, base_tid | 0x800);
        assert_eq!(picked.version, 1_835_008);

        assert!(super::select_bundled_patch_cnmt(&cnmts, 0x0100_1111_2222_0000).is_none());
    }

    #[test]
    fn select_nup_temp_dir_returns_existing_disk_dir() {
        let dir = super::select_nup_temp_dir(16 * 1024 * 1024 * 1024);
        assert!(
            dir.is_dir(),
            "selected NUP temp dir {} does not exist",
            dir.display()
        );
        #[cfg(unix)]
        if std::path::Path::new("/var/tmp").is_dir()
            && std::env::var_os("RYUJINX_NUP_TEMP_DIR").is_none()
            && std::env::var_os("TMPDIR").is_none()
        {
            // When `/var/tmp` exists on Unix, multi-GB extents should avoid
            // RAM-backed `/tmp` `tmpfs` if `/var/tmp` has more or sufficient space.
            let var_tmp_free = ryujinx_common::system_interop::host_volume_space(
                std::path::Path::new("/var/tmp"),
                true,
            )
            .unwrap_or(0);
            let tmp_free = ryujinx_common::system_interop::host_volume_space(
                std::path::Path::new("/tmp"),
                true,
            )
            .unwrap_or(0);
            if var_tmp_free >= tmp_free {
                assert_ne!(dir, std::path::Path::new("/tmp"));
            }
        }
    }

    #[test]
    fn nup_ram_extent_tls_cache_isolates_storage_ids_and_respects_eviction() {
        use super::{NupRomFsLocation, NupRomFsStorage};
        use ryujinx_horizon::services::fs_proxy::DataStorage;
        use ryujinx_libhac::package::{NupCodec, VirtualRomFsExtent, VirtualRomFsLayout};
        use std::sync::Arc;

        let make_zstd = |seed: u8| -> (Vec<u8>, Vec<u8>) {
            let plain: Vec<u8> = (0..1024u32)
                .map(|i| seed.wrapping_add(u8::try_from((i.wrapping_mul(13)) & 0xFF).unwrap()))
                .collect();
            let mut frame = Vec::with_capacity(4 + 1 + 2 + 3 + plain.len());
            frame.extend_from_slice(&[0x28, 0xB5, 0x2F, 0xFD]);
            frame.push(0x60);
            frame.extend_from_slice(&u16::try_from(plain.len() - 256).unwrap().to_le_bytes());
            let block_hdr: u32 = ((u32::try_from(plain.len()).unwrap()) << 3) | 1;
            frame.extend_from_slice(&block_hdr.to_le_bytes()[..3]);
            frame.extend_from_slice(&plain);
            (plain, frame)
        };

        let (plain_a, frame_a) = make_zstd(0x10);
        let (plain_b, frame_b) = make_zstd(0x70);
        let make_storage = |frame: Vec<u8>| {
            let extent = VirtualRomFsExtent {
                virt_offset: 0x50,
                size: 1024,
                extent_offset: 0,
                extent_size: u64::try_from(frame.len()).unwrap(),
                codec: NupCodec::Zstd,
                sha256: [0u8; 32],
            };
            let layout = VirtualRomFsLayout {
                header_and_tables: vec![0; 0x50],
                data_offset: 0x50,
                total_size: 0x50 + 1024,
                extents: vec![extent],
            };
            NupRomFsStorage::with_cache_limits(
                NupRomFsLocation {
                    layout: Arc::new(layout),
                },
                Arc::new(frame),
                4096,
                1024 * 1024,
            )
        };

        let storage_a = make_storage(frame_a);
        let storage_b = make_storage(frame_b);
        assert_ne!(storage_a.storage_id, storage_b.storage_id);

        // Warm TLS cache for `storage_a` ext 0, then verify `storage_b` ext 0
        // never aliases `storage_a`'s cached bytes.
        let mut out_a1 = [0u8; 256];
        let mut out_a2 = [0u8; 256];
        let mut out_b = [0u8; 256];
        assert!(storage_a.read(0x50, &mut out_a1));
        assert!(storage_a.read(0x50 + 128, &mut out_a2));
        assert!(storage_b.read(0x50, &mut out_b));
        assert_eq!(&out_a1[..], &plain_a[..256]);
        assert_eq!(&out_a2[..], &plain_a[128..384]);
        assert_eq!(&out_b[..], &plain_b[..256]);
        assert!(super::tls_nup_ram_get(storage_a.storage_id, 0).is_some());

        // Evicting `storage_a` ext 0 from the RAM LRU must immediately expire
        // its `Weak` TLS slot without pinning RAM.
        {
            let mut cache = storage_a.cache.lock();
            cache.ram_entries.clear();
            cache.order.clear();
            cache.total_ram_bytes = 0;
        }
        assert!(super::tls_nup_ram_get(storage_a.storage_id, 0).is_none());
        // Re-reading transparently decompresses and repopulates the cache.
        let mut out_a3 = [0u8; 256];
        assert!(storage_a.read(0x50 + 256, &mut out_a3));
        assert_eq!(&out_a3[..], &plain_a[256..512]);
    }
}
