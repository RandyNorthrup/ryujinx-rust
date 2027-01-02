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

use std::collections::HashMap;
use std::io::{BufReader, BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
#[cfg(windows)]
use std::sync::atomic::{AtomicU8, AtomicUsize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::SystemTime;

use ryujinx_horizon::boot::ApplicationControl;
use ryujinx_horizon::services::fs_proxy::DataStorage;
use ryujinx_libhac::bktr::{
    BktrSection, CompressedBlockCache, CompressedSection, CompressionInfo, HEADER_SIZE, NODE_SIZE,
    PatchInfo, SparseInfo, SparseSection,
};
use ryujinx_libhac::cnmt::{ContentMetaType, ContentType};
use ryujinx_libhac::crypto::aes128_ctr;
use ryujinx_libhac::keys::KeySet;
use ryujinx_libhac::nacp::Nacp;
use ryujinx_libhac::nca::{EncryptionType, FsType, Nca, NcaError};
use ryujinx_libhac::nro::Nro;
use ryujinx_libhac::nso::Nso;
use ryujinx_libhac::package::{
    NCZ_HEADER_SIZE, NUP_MAGIC, Ncz, NczCompression, Nsp, Nsz, Nup, NupChild, NupCodec,
    VirtualRomFsLayout, Xci, copy_nup_extent_from_reader, copy_nup_extent_to_writer,
    read_nup_extent,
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
    /// An NCA header or section could not be decrypted/parsed.
    #[error("NCA decrypt/parse failed: {0}")]
    Nca(String),
    /// BKTR patch storage initialization failed.
    #[error("BKTR update RomFS setup failed: {0}")]
    Bktr(String),
    /// A header gives a part of the package that is loaded into memory a size
    /// no title uses, or more than there is memory for.
    #[error("{what} is too large to load ({size} bytes)")]
    TooLarge {
        /// The part in question.
        what: &'static str,
        /// Its size in bytes.
        size: u64,
    },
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

/// Largest `ExeFS` a program may have. Like the limits below, it is far above
/// what titles use and only there to turn a corrupt header into an error before
/// it becomes an allocation the process cannot survive.
const MAX_EXEFS_SIZE: u64 = 512 * 1024 * 1024;

/// Largest Control NCA (`control.nacp` and the icons) to load into memory.
const MAX_CONTROL_NCA_SIZE: u64 = 64 * 1024 * 1024;

/// Largest `NCZBLOCK` block size, which every block read allocates.
const MAX_NCZ_BLOCK_SIZE: u64 = 256 * 1024 * 1024;

/// Largest bucket tree of a compressed or sparse section.
const MAX_BUCKET_TREE_SIZE: u64 = 256 * 1024 * 1024;

/// Largest LZ4 block of a compressed section, before and after compression.
const MAX_COMPRESSED_BLOCK_SIZE: u64 = 16 * 1024 * 1024;

/// Allocates a zeroed buffer for `what`, whose `size` comes from a file header
/// and must not exceed `limit`.
fn alloc_checked(what: &'static str, size: u64, limit: u64) -> Result<Vec<u8>, AppLoadError> {
    let too_large = || AppLoadError::TooLarge { what, size };
    if size > limit {
        return Err(too_large());
    }
    let len = usize::try_from(size).map_err(|_| too_large())?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|_| too_large())?;
    buf.resize(len, 0);
    Ok(buf)
}

/// Parses `.ncz` metadata, after checking the sizes [`Ncz`] allocates from it.
fn parse_ncz(ncz_data: &[u8]) -> Result<Ncz, AppLoadError> {
    /// Size of one `NCZSECTN` entry.
    const SECTION_ENTRY_SIZE: u64 = 0x40;

    // The section count follows the 8-byte magic.
    let sections = ncz_data
        .get(NCZ_HEADER_SIZE + 8..NCZ_HEADER_SIZE + 16)
        .and_then(|count| count.try_into().ok())
        .map(u64::from_le_bytes);
    if sections.is_none_or(|count| count > ncz_data.len() as u64 / SECTION_ENTRY_SIZE) {
        return Err(AppLoadError::Nsz("truncated NCZ section table".to_owned()));
    }
    let ncz = Ncz::parse(ncz_data).map_err(|e| AppLoadError::Nsz(e.to_string()))?;
    if let NczCompression::Block { block_size, .. } = ncz.compression {
        let size = block_size as u64;
        if size > MAX_NCZ_BLOCK_SIZE {
            return Err(AppLoadError::TooLarge {
                what: "NCZ block",
                size,
            });
        }
    }
    Ok(ncz)
}

/// Lays out the `ExeFS` of a plain (not `.ncz`) program NCA at guest base `base`.
fn program_image_from_nca(
    nca: &Nca,
    nca_data: &[u8],
    base: u64,
) -> Result<ProgramImage, AppLoadError> {
    let exefs = nca
        .sections
        .iter()
        .find(|s| s.fs_type == FsType::PartitionFs)
        .ok_or(LoaderError::NoExeFs)?;
    let exefs_bytes = read_nca_section("ExeFS", nca, nca_data, exefs.index, MAX_EXEFS_SIZE)?;
    Ok(ProgramImage::from_exefs_bytes(&exefs_bytes, base, &[])?)
}

/// Reads the whole file system of a section of a plain NCA that should not be
/// larger than `limit`.
fn read_nca_section(
    what: &'static str,
    nca: &Nca,
    nca_data: &[u8],
    section_index: usize,
    limit: u64,
) -> Result<Vec<u8>, AppLoadError> {
    let error = |e| AppLoadError::Nca(format!("{what} section: {e}"));
    let source = RomFsSource::Nca {
        offset: 0,
        len: nca_data.len(),
    };
    let section = RomFsLocation::open(nca, section_index, source, nca_data).map_err(error)?;
    let mut data = alloc_checked(what, section.size, limit)?;
    section
        .read(nca_data, 0, &mut data, &RomFsBlockCache::default())
        .map_err(error)?;
    Ok(data)
}

/// Decompressed `RomFS` blocks shared by all readers of one storage, evicted in
/// clock order.
///
/// The lock covers looking a block up and adding one, never the decryption and
/// decompression in between, so a cache miss does not hold up other readers.
#[derive(Default)]
struct RomFsBlockCache(parking_lot::Mutex<RomFsBlocks>);

#[derive(Default)]
struct RomFsBlocks {
    slots: Vec<RomFsBlockSlot>,
    /// Slot of every cached block.
    index: HashMap<usize, usize>,
    hand: usize,
}

struct RomFsBlockSlot {
    block: usize,
    data: Arc<Vec<u8>>,
    referenced: bool,
}

impl RomFsBlockCache {
    const CAPACITY: usize = 128;

    /// Returns `block` from the cache, or from `load` if it is not there yet.
    fn get_or_load(
        &self,
        block: usize,
        load: impl FnOnce() -> Result<Vec<u8>, NcaError>,
    ) -> Result<Arc<Vec<u8>>, NcaError> {
        let cached = self.0.lock().get(block);
        if let Some(data) = cached {
            return Ok(data);
        }
        let data = Arc::new(load()?);
        self.0.lock().insert(block, Arc::clone(&data));
        Ok(data)
    }
}

impl RomFsBlocks {
    fn get(&mut self, block: usize) -> Option<Arc<Vec<u8>>> {
        let slot = self.slots.get_mut(*self.index.get(&block)?)?;
        slot.referenced = true;
        Some(Arc::clone(&slot.data))
    }

    fn insert(&mut self, block: usize, data: Arc<Vec<u8>>) {
        if self.index.contains_key(&block) {
            // Another reader loaded the same block in the meantime.
            return;
        }
        let new = RomFsBlockSlot {
            block,
            data,
            referenced: true,
        };
        if self.slots.len() < RomFsBlockCache::CAPACITY {
            self.index.insert(block, self.slots.len());
            self.slots.push(new);
            return;
        }
        while std::mem::take(&mut self.slots[self.hand].referenced) {
            self.hand = (self.hand + 1) % self.slots.len();
        }
        let old = std::mem::replace(&mut self.slots[self.hand], new);
        self.index.remove(&old.block);
        self.index.insert(block, self.hand);
        self.hand = (self.hand + 1) % self.slots.len();
    }
}

/// The FW 14.0.0+ compression table of a `RomFS` section, along with the block
/// boundaries [`RomFsBlockCache`] needs.
#[derive(Debug, Clone)]
struct CompressedRomFs {
    section: CompressedSection,
    /// Every table entry, in order.
    blocks: Vec<CompressedRomFsBlock>,
}

#[derive(Debug, Clone, Copy)]
struct CompressedRomFsBlock {
    /// Offset in the decompressed file system.
    start: u64,
    /// Whether the block has to be decompressed as a whole.
    is_lz4: bool,
}

impl CompressedRomFs {
    /// Parses the table `info` describes, where `read_raw` reads the
    /// `data_size` bytes of the section's file-system data before decompression.
    fn open(
        section_index: usize,
        info: CompressionInfo,
        data_size: u64,
        mut read_raw: impl FnMut(u64, &mut [u8]) -> Result<(), NcaError>,
    ) -> Result<Self, NcaError> {
        check_bucket_tree(
            info.table_size,
            info.entry_count,
            Self::ENTRY_SIZE as u64,
            data_size,
        )?;
        let mut table = Vec::new();
        let section = CompressedSection::open_with_reader(section_index, info, |offset, buf| {
            read_raw(offset, buf)?;
            table.extend_from_slice(buf);
            Ok(())
        })?;
        let blocks = Self::parse_blocks(&table, info.entry_count as usize, data_size)
            .filter(|blocks| blocks.len() == section.entry_count())
            .filter(|blocks| {
                let ends = blocks.iter().skip(1).map(|next| next.start);
                blocks
                    .iter()
                    .zip(ends.chain([section.fs_size()]))
                    .all(|(block, end)| {
                        end.checked_sub(block.start)
                            .is_some_and(|len| !block.is_lz4 || len <= MAX_COMPRESSED_BLOCK_SIZE)
                    })
            })
            .ok_or(NcaError::Truncated)?;
        Ok(Self { section, blocks })
    }

    /// Size of one table entry: virtual offset (`u64`), physical offset (`u64`),
    /// type (`u8`), level (`u8`), padding and physical size (`u32`).
    const ENTRY_SIZE: usize = 0x18;

    /// Reads the block boundaries out of the bucket tree of `entry_count` entries
    /// that [`CompressedSection`] parsed, as it keeps its entries to itself.
    /// Returns `None` if an LZ4 block lies outside `data_size`.
    fn parse_blocks(
        table: &[u8],
        entry_count: usize,
        data_size: u64,
    ) -> Option<Vec<CompressedRomFsBlock>> {
        const LZ4: u8 = 3;
        const ENTRIES_PER_SET: usize = (NODE_SIZE - HEADER_SIZE) / CompressedRomFs::ENTRY_SIZE;
        const OFFSETS_PER_NODE: usize = (NODE_SIZE - HEADER_SIZE) / 8;

        // The entry sets follow the root node, and the second-level nodes of a
        // tree with more sets than the root node has room for.
        let sets = if entry_count == 0 {
            u32::from_le_bytes(table.get(4..8)?.try_into().ok()?) as usize
        } else {
            entry_count.div_ceil(ENTRIES_PER_SET)
        };
        let l2_nodes = if entry_count == 0 || sets <= OFFSETS_PER_NODE {
            0
        } else {
            let roots = sets.div_ceil(OFFSETS_PER_NODE);
            (sets - (OFFSETS_PER_NODE - (roots - 1))).div_ceil(OFFSETS_PER_NODE)
        };
        let mut blocks = Vec::with_capacity(entry_count);
        for set in table.chunks_exact(NODE_SIZE).skip(1 + l2_nodes).take(sets) {
            let count = u32::from_le_bytes(set.get(4..8)?.try_into().ok()?) as usize;
            let entries = set[HEADER_SIZE..].chunks_exact(Self::ENTRY_SIZE);
            for entry in entries.take(count) {
                let start = u64::from_le_bytes(entry[..8].try_into().ok()?);
                let is_lz4 = entry[16] == LZ4;
                if is_lz4 {
                    let offset = u64::from_le_bytes(entry[8..16].try_into().ok()?);
                    let size = u64::from(u32::from_le_bytes(entry[20..24].try_into().ok()?));
                    if size > MAX_COMPRESSED_BLOCK_SIZE || offset.checked_add(size)? > data_size {
                        return None;
                    }
                }
                blocks.push(CompressedRomFsBlock { start, is_lz4 });
            }
        }
        Some(blocks)
    }

    /// Size of the decompressed file system.
    const fn fs_size(&self) -> u64 {
        self.section.fs_size()
    }

    /// Reads decompressed bytes at `offset`, keeping LZ4 blocks in `cache`.
    fn read(
        &self,
        offset: u64,
        buf: &mut [u8],
        cache: &RomFsBlockCache,
        mut read_raw: impl FnMut(u64, &mut [u8]) -> Result<(), NcaError>,
    ) -> Result<(), NcaError> {
        let end = offset.checked_add(buf.len() as u64);
        if end.is_none_or(|end| end > self.fs_size()) {
            return Err(NcaError::Truncated);
        }
        // `CompressedSection` does the decompressing. Its own cache would have to
        // stay locked meanwhile, so it only gets a throwaway one.
        let mut read_section = |offset: u64, out: &mut [u8]| {
            let mut no_cache = CompressedBlockCache::default();
            self.section
                .read_range_with_reader(offset, out, &mut no_cache, &mut read_raw)
        };
        let mut done = 0usize;
        while done < buf.len() {
            let pos = offset + done as u64;
            let index = self
                .blocks
                .partition_point(|block| block.start <= pos)
                .checked_sub(1)
                .ok_or(NcaError::Truncated)?;
            let block = self.blocks[index];
            let block_end = self
                .blocks
                .get(index + 1)
                .map_or_else(|| self.fs_size(), |next| next.start);
            let len = usize::try_from(block_end - pos)
                .unwrap_or(usize::MAX)
                .min(buf.len() - done);
            let out = &mut buf[done..done + len];
            if block.is_lz4 {
                let data = cache.get_or_load(index, || {
                    let block_len = usize::try_from(block_end - block.start)
                        .map_err(|_| NcaError::Truncated)?;
                    let mut data = vec![0u8; block_len];
                    read_section(block.start, &mut data)?;
                    Ok(data)
                })?;
                let start = usize::try_from(pos - block.start).map_err(|_| NcaError::Truncated)?;
                out.copy_from_slice(&data[start..start + len]);
            } else {
                read_section(pos, out)?;
            }
            done += len;
        }
        Ok(())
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
    /// Where the package holds that NCA.
    source: RomFsSource,
    /// Index of the `RomFS` section in the NCA.
    section_index: usize,
    /// Size of the `RomFS` file-system data (the `IStorage` size).
    size: u64,
    /// Optional FW 14.0.0+ LZ4 compression table layered over the section.
    compressed: Option<CompressedRomFs>,
}

/// How a package stores the NCA of a [`RomFsLocation`].
#[derive(Debug, Clone)]
enum RomFsSource {
    /// As a plain `.nca`, at this byte range of the package.
    Nca { offset: usize, len: usize },
    /// Zstd-compressed, as an `.ncz`.
    Ncz(Arc<NczSectionRef>),
}

impl RomFsLocation {
    /// Locates the `RomFS` section `section_index` of `nca` in `package`,
    /// transparently parsing `NcaCompressionInfo` when present.
    fn open(
        nca: &Nca,
        section_index: usize,
        source: RomFsSource,
        package: &[u8],
    ) -> Result<Self, NcaError> {
        let section = nca
            .sections
            .iter()
            .find(|s| s.index == section_index)
            .ok_or(NcaError::NoSection)?;
        if let Some(info) = section.sparse_info {
            check_sparse_table(info, package.len() as u64)?;
        }
        let mut location = Self {
            nca: nca.clone(),
            source,
            section_index,
            size: section.data_size,
            compressed: None,
        };
        if let Some(info) = section.compression_info {
            let compressed =
                CompressedRomFs::open(section_index, info, section.data_size, |offset, buf| {
                    location.read_raw(package, offset, buf)
                })?;
            location.size = compressed.fs_size();
            location.compressed = Some(compressed);
        }
        Ok(location)
    }

    /// Reads decrypted file-system data at `offset`, before LZ4 decompression.
    fn read_raw(&self, package: &[u8], offset: u64, buf: &mut [u8]) -> Result<(), NcaError> {
        match &self.source {
            RomFsSource::Nca { offset: start, len } => {
                let nca = package
                    .get(*start..*start + *len)
                    .ok_or(NcaError::Truncated)?;
                self.nca
                    .read_section_fs_raw_range(nca, self.section_index, offset, buf)
            }
            RomFsSource::Ncz(section) => section.read_fs(package, offset, buf),
        }
    }

    /// Reads file-system data at `offset`, keeping decompressed blocks in `cache`.
    fn read(
        &self,
        package: &[u8],
        offset: u64,
        buf: &mut [u8],
        cache: &RomFsBlockCache,
    ) -> Result<(), NcaError> {
        let read_raw = |offset: u64, buf: &mut [u8]| self.read_raw(package, offset, buf);
        match &self.compressed {
            Some(compressed) => compressed.read(offset, buf, cache, read_raw),
            None => read_raw(offset, buf),
        }
    }
}

/// Builds a [`RomFsLocation`] for `program_nca` inside `container_data`, or
/// `None` if it has no `RomFS`.
fn build_romfs_location(
    program_nca: &Nca,
    program_nca_data: &[u8],
    container_data: &[u8],
) -> Result<Option<RomFsLocation>, AppLoadError> {
    let Some(section_index) = program_nca.romfs_section_index() else {
        return Ok(None);
    };
    let source = RomFsSource::Nca {
        offset: program_nca_data.as_ptr().addr() - container_data.as_ptr().addr(),
        len: program_nca_data.len(),
    };
    RomFsLocation::open(program_nca, section_index, source, container_data)
        .map(Some)
        .map_err(|e| AppLoadError::Nca(format!("RomFS section: {e}")))
}

/// Builds a [`NczRomFsLocation`] for `nca`, stored in `container_data` as the
/// `.ncz` in `slice`, or `None` if it has no `RomFS`.
fn build_ncz_romfs_location(
    nca: &Nca,
    slice: NczSliceRef,
    container_data: &[u8],
) -> Result<Option<NczRomFsLocation>, AppLoadError> {
    let Some(section_index) = nca.romfs_section_index() else {
        return Ok(None);
    };
    NczSectionRef::open(nca, section_index, slice, container_data)
        .and_then(|section| {
            let source = RomFsSource::Ncz(Arc::new(section));
            RomFsLocation::open(nca, section_index, source, container_data)
        })
        .map(|location| Some(NczRomFsLocation(location)))
        .map_err(|e| AppLoadError::Nsz(format!("RomFS section: {e}")))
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
    block_cache: RomFsBlockCache,
}

impl NcaRomFsStorage {
    /// Build the storage from a `RomFS` `location` and the package bytes it
    /// indexes into (typically an `Arc<memmap2::Mmap>` of the NSP).
    #[must_use]
    pub fn new(location: RomFsLocation, package: Arc<dyn AsRef<[u8]> + Send + Sync>) -> Self {
        Self {
            location,
            package,
            block_cache: RomFsBlockCache::default(),
        }
    }
}

impl DataStorage for NcaRomFsStorage {
    fn size(&self) -> u64 {
        self.location.size
    }

    fn read(&self, offset: u64, buf: &mut [u8]) -> bool {
        crate::storage_timing::note_read(buf.len());
        let package: &[u8] = (*self.package).as_ref();
        self.location
            .read(package, offset, buf, &self.block_cache)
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

    /// Reads decompressed bytes at `nca_offset`. CTR sections are plaintext in
    /// an `.ncz` (past [`Self::verbatim_len`]), so these are not the bytes of the
    /// original NCA.
    fn read_plaintext_range(
        &self,
        package: &[u8],
        nca_offset: u64,
        out: &mut [u8],
    ) -> Result<(), NcaError> {
        let ncz_bytes = package
            .get(self.ncz_offset..self.ncz_offset + self.ncz_len)
            .ok_or(NcaError::Truncated)?;
        if matches!(self.ncz.compression, NczCompression::Solid { .. }) {
            if let Some(file) = self
                .solid_cache
                .get_or_init(|| materialize_solid_ncz(&self.ncz, ncz_bytes))
            {
                return if read_file_exact_at(file, nca_offset, out) {
                    Ok(())
                } else {
                    Err(NcaError::Truncated)
                };
            }
        }
        self.ncz
            .read_decompressed_range(ncz_bytes, nca_offset, out)
            .map_err(|_| NcaError::Truncated)
    }

    /// Reads the bytes of the original NCA at `nca_offset`, re-encrypting CTR
    /// sections.
    fn read_nca_range(
        &self,
        package: &[u8],
        nca_offset: u64,
        out: &mut [u8],
    ) -> Result<(), NcaError> {
        self.read_plaintext_range(package, nca_offset, out)?;
        let verbatim = Self::verbatim_len(nca_offset, out.len());
        self.ncz
            .apply_section_crypto(nca_offset + verbatim as u64, &mut out[verbatim..]);
        Ok(())
    }

    /// How many of the `len` bytes at `nca_offset` are in the part of the NCA
    /// an `.ncz` keeps as it is, encryption included.
    fn verbatim_len(nca_offset: u64, len: usize) -> usize {
        usize::try_from((NCZ_HEADER_SIZE as u64).saturating_sub(nca_offset))
            .unwrap_or(usize::MAX)
            .min(len)
    }
}

/// One section of an NCA stored as an `.ncz`.
#[derive(Debug, Clone)]
struct NczSectionRef {
    slice: NczSliceRef,
    /// Range of the section in the NCA.
    offset: u64,
    size: u64,
    /// Range of the file-system data in the section (past the hash layer).
    data_offset: u64,
    data_size: u64,
    /// Key and section counter, unless the section is not encrypted.
    cipher: Option<([u8; 16], u64)>,
    /// The FW 9.0.0+ sparse layer. It sits below the section cipher: the NCA
    /// only has pieces of the encrypted section, and what it leaves out is zero
    /// before, not after, decryption.
    sparse: Option<SparseSection>,
}

impl NczSectionRef {
    fn open(
        nca: &Nca,
        section_index: usize,
        slice: NczSliceRef,
        package: &[u8],
    ) -> Result<Self, NcaError> {
        let section = nca
            .sections
            .iter()
            .find(|s| s.index == section_index)
            .ok_or(NcaError::NoSection)?;
        let cipher = match section.encryption {
            EncryptionType::None => None,
            EncryptionType::Ctr => Some((*nca.body_key_bytes(), section.section_ctr_raw())),
            _ => return Err(NcaError::UnsupportedEncryption),
        };
        let sparse = section
            .sparse_info
            .map(|info| Self::open_sparse(info, cipher, &slice, package))
            .transpose()?;
        Ok(Self {
            slice,
            offset: section.offset,
            size: section.size,
            data_offset: section.data_offset,
            data_size: section.data_size,
            cipher,
            sparse,
        })
    }

    /// Parses the sparse table `info` describes.
    fn open_sparse(
        info: SparseInfo,
        cipher: Option<([u8; 16], u64)>,
        slice: &NczSliceRef,
        package: &[u8],
    ) -> Result<SparseSection, NcaError> {
        check_sparse_table(info, slice.ncz.uncompressed_size)?;
        SparseSection::open_with_reader(info, |offset, out| {
            let nca_offset = info
                .physical_offset
                .checked_add(offset)
                .ok_or(NcaError::Truncated)?;
            slice.read_nca_range(package, nca_offset, out)?;
            if let Some((key, section_ctr)) = &cipher {
                // The table has a counter of its own.
                let table_ctr =
                    (section_ctr & 0xFFFF_FFFF_0000_0000) | (u64::from(info.generation) << 16);
                decrypt_ctr(key, table_ctr, nca_offset, out);
            }
            Ok(())
        })
    }

    /// Reads decrypted bytes at `offset` in the section, hash layer included.
    fn read_section(&self, package: &[u8], offset: u64, out: &mut [u8]) -> Result<(), NcaError> {
        let nca_offset = self.offset.checked_add(offset).ok_or(NcaError::Truncated)?;
        let encrypted = if let Some(sparse) = &self.sparse {
            sparse.read_range_with_reader(offset, out, |physical, chunk| {
                self.slice.read_nca_range(package, physical, chunk)
            })?;
            out.len()
        } else {
            check_range(offset, out.len(), self.size)?;
            self.slice.read_plaintext_range(package, nca_offset, out)?;
            NczSliceRef::verbatim_len(nca_offset, out.len())
        };
        if let Some((key, section_ctr)) = &self.cipher {
            decrypt_ctr(key, *section_ctr, nca_offset, &mut out[..encrypted]);
        }
        Ok(())
    }

    /// Reads decrypted file-system data at `offset`.
    fn read_fs(&self, package: &[u8], offset: u64, out: &mut [u8]) -> Result<(), NcaError> {
        check_range(offset, out.len(), self.data_size)?;
        let offset = self
            .data_offset
            .checked_add(offset)
            .ok_or(NcaError::Truncated)?;
        self.read_section(package, offset, out)
    }
}

/// Checks that a bucket tree, which is read into memory as a whole, fits into the
/// `available` bytes and has room for the entries it is said to have.
fn check_bucket_tree(
    size: u64,
    entry_count: u32,
    entry_size: u64,
    available: u64,
) -> Result<(), NcaError> {
    if size > available.min(MAX_BUCKET_TREE_SIZE) || u64::from(entry_count) > size / entry_size {
        return Err(NcaError::Truncated);
    }
    Ok(())
}

/// [`check_bucket_tree`] for the table of a sparse section.
fn check_sparse_table(info: SparseInfo, available: u64) -> Result<(), NcaError> {
    check_bucket_tree(info.meta_size, info.entry_count, 0x14, available)
}

/// [`check_bucket_tree`] for the relocation and encryption trees of an update.
fn check_patch_tables(info: PatchInfo, available: u64) -> Result<(), NcaError> {
    check_bucket_tree(
        info.relocation_size,
        info.relocation_entry_count,
        0x14,
        available,
    )?;
    check_bucket_tree(
        info.encryption_size,
        info.encryption_entry_count,
        0x10,
        available,
    )
}

/// Checks that `len` bytes at `offset` are within `size`.
const fn check_range(offset: u64, len: usize, size: u64) -> Result<(), NcaError> {
    match offset.checked_add(len as u64) {
        Some(end) if end <= size => Ok(()),
        _ => Err(NcaError::Truncated),
    }
}

/// Decrypts `buf`, the bytes of a CTR section at `nca_offset`, in place.
fn decrypt_ctr(key: &[u8; 16], section_ctr: u64, nca_offset: u64, buf: &mut [u8]) {
    let block = nca_offset >> 4;
    let counter = ((u128::from(section_ctr) << 64) | u128::from(block)).to_be_bytes();
    let lead = usize::from(nca_offset.to_le_bytes()[0] & 0xF);
    if lead == 0 {
        aes128_ctr(key, &counter, buf);
        return;
    }
    let mut blocks = vec![0u8; lead + buf.len()];
    blocks[lead..].copy_from_slice(buf);
    aes128_ctr(key, &counter, &mut blocks);
    buf.copy_from_slice(&blocks[lead..]);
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
    /// Where the base package holds the section being patched.
    base: RomFsSource,
    patch_nca_offset: usize,
    patch_nca_len: usize,
    patch_ncz: Option<NczSliceRef>,
    /// Optional FW 14.0.0+ LZ4 compression table layered on top of the BKTR
    /// `IndirectStorage` (matching HOS `CreateStorageByRawStorage`).
    compressed: Option<CompressedRomFs>,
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

    /// Reads patched file-system data at `offset`, before LZ4 decompression.
    fn read_raw(
        &self,
        base_package: &[u8],
        patch_package: &[u8],
        offset: u64,
        buf: &mut [u8],
    ) -> Result<(), NcaError> {
        self.bktr.read_fs_range_with_readers(
            offset,
            buf,
            |phys, out| match &self.base {
                RomFsSource::Nca { offset, len } => {
                    let base_nca = base_package
                        .get(*offset..*offset + *len)
                        .ok_or(NcaError::Truncated)?;
                    self.bktr.read_base_nca_range(base_nca, phys, out)
                }
                RomFsSource::Ncz(section) => section.read_section(base_package, phys, out),
            },
            |phys, out| {
                if let Some(patch_ncz) = &self.patch_ncz {
                    let abs = self
                        .bktr
                        .patch_section_offset()
                        .checked_add(phys)
                        .ok_or(NcaError::Truncated)?;
                    patch_ncz.read_plaintext_range(patch_package, abs, out)
                } else {
                    let patch_nca = patch_package
                        .get(self.patch_nca_offset..self.patch_nca_offset + self.patch_nca_len)
                        .ok_or(NcaError::Truncated)?;
                    self.bktr.read_patch_ctrex_range(patch_nca, phys, out)
                }
            },
        )
    }
}

/// On-demand BKTR-patched `RomFS` storage layering an update NCA over a base NCA
/// (plus optional FW 14.0.0+ LZ4 [`CompressedSection`] decompression on top).
pub struct BktrRomFsStorage {
    location: BktrRomFsLocation,
    base_package: Arc<dyn AsRef<[u8]> + Send + Sync>,
    patch_package: Arc<dyn AsRef<[u8]> + Send + Sync>,
    block_cache: RomFsBlockCache,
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
            block_cache: RomFsBlockCache::default(),
        }
    }
}

impl DataStorage for BktrRomFsStorage {
    fn size(&self) -> u64 {
        self.location.size()
    }

    fn read(&self, offset: u64, buf: &mut [u8]) -> bool {
        crate::storage_timing::note_read(buf.len());
        let base_package: &[u8] = (*self.base_package).as_ref();
        let patch_package: &[u8] = (*self.patch_package).as_ref();
        let read_raw = |offset: u64, out: &mut [u8]| {
            self.location
                .read_raw(base_package, patch_package, offset, out)
        };
        match &self.location.compressed {
            Some(comp) => comp.read(offset, buf, &self.block_cache, read_raw),
            None => read_raw(offset, buf),
        }
        .is_ok()
    }
}

/// Location of a Zstd-compressed `.ncz` `RomFS` inside an `.nsz` package.
#[derive(Debug, Clone)]
pub struct NczRomFsLocation(RomFsLocation);

/// On-demand `RomFS` storage over an `.ncz` inside a mapped `.nsz` package.
pub struct NczRomFsStorage(NcaRomFsStorage);

impl NczRomFsStorage {
    /// Build on-demand storage for an `.ncz` `RomFS`.
    #[must_use]
    pub fn new(location: NczRomFsLocation, package: Arc<dyn AsRef<[u8]> + Send + Sync>) -> Self {
        Self(NcaRomFsStorage::new(location.0, package))
    }
}

impl DataStorage for NczRomFsStorage {
    fn size(&self) -> u64 {
        self.0.size()
    }

    fn read(&self, offset: u64, buf: &mut [u8]) -> bool {
        self.0.read(offset, buf)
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
        if !backing.holds_extent(extent_offset, extent_size, uncompressed_size, codec) {
            return None;
        }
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

    /// Whether the extent lies within the package and can possibly decompress
    /// to `uncompressed_size`, to check before allocating either size.
    fn holds_extent(
        &self,
        extent_offset: u64,
        extent_size: u64,
        uncompressed_size: u64,
        codec: NupCodec,
    ) -> bool {
        let package_len = match self {
            Self::Memory(pkg) => (**pkg).as_ref().len() as u64,
            Self::File { len, .. } => *len,
        };
        extent_offset
            .checked_add(extent_size)
            .is_some_and(|end| end <= package_len)
            && match codec {
                NupCodec::Raw => extent_size == uncompressed_size,
                // A byte of an LZ4 block stands for at most 255 bytes.
                NupCodec::Lz4Block => uncompressed_size / 255 <= extent_size,
                NupCodec::Zstd => true,
            }
    }

    fn decompress_extent(
        &self,
        extent_offset: u64,
        extent_size: u64,
        uncompressed_size: u64,
        codec: NupCodec,
    ) -> Option<Vec<u8>> {
        if !self.holds_extent(extent_offset, extent_size, uncompressed_size, codec) {
            return None;
        }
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
                // Compressing may make an extent larger, but not by this much.
                let limit = uncompressed_size.saturating_mul(2).saturating_add(0x1_0000);
                let mut raw = alloc_checked("NUP extent", extent_size, limit).ok()?;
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

/// Computes the RAM LRU byte cap for `NupExtentCache` from total host RAM.
///
/// Tight hosts (`<= 18 GiB`, e.g. 12–16 GiB machines running 12 GiB Switch 2
/// titles) cap `.nup` extent caching to `128–192 MiB` so host RAM stays free
/// for guest DRAM and GPU driver allocations; larger hosts use `total_ram / 32`
/// clamped to `256–512 MiB`.
const fn nup_extent_cache_max_bytes(total_ram_bytes: u64) -> usize {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    const TIGHT_HOST_RAM_BYTES: u64 = 18 * GIB;
    let bytes = if total_ram_bytes == 0 {
        192 * MIB
    } else if total_ram_bytes <= TIGHT_HOST_RAM_BYTES {
        let scaled = total_ram_bytes / 96;
        if scaled < 128 * MIB {
            128 * MIB
        } else if scaled > 192 * MIB {
            192 * MIB
        } else {
            scaled
        }
    } else {
        let scaled = total_ram_bytes / 32;
        if scaled < 256 * MIB {
            256 * MIB
        } else if scaled > 512 * MIB {
            512 * MIB
        } else {
            scaled
        }
    };
    #[allow(clippy::cast_possible_truncation)]
    {
        bytes as usize
    }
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
        let max_bytes = nup_extent_cache_max_bytes(
            ryujinx_common::system_interop::total_physical_memory_bytes(),
        );
        Self::with_cache_limits(location, package, max_bytes, NUP_DISK_CACHE_THRESHOLD_BYTES)
    }

    /// Build on-demand virtual `RomFS` storage backed directly by an OS file
    /// handle via positioned `seek_read` / `read_at` (avoids mapping 15-30 GiB
    /// Switch 2 `.nup` files into the process working set).
    #[must_use]
    pub fn from_file(location: NupRomFsLocation, file: std::fs::File, file_len: u64) -> Self {
        let max_bytes = nup_extent_cache_max_bytes(
            ryujinx_common::system_interop::total_physical_memory_bytes(),
        );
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
        let max_bytes = nup_extent_cache_max_bytes(
            ryujinx_common::system_interop::total_physical_memory_bytes(),
        );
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
    let program = program_image_from_nca(&program_nca, program_nca_data, base)?;

    // 5. Record where the program's RomFS lives so the data-storage layer can
    //    read it on demand (the multi-GB section is never decrypted here). The
    //    NCA bytes are a sub-slice of `nsp_data`, so its package offset is the
    //    distance between the two slice starts.
    let romfs = build_romfs_location(&program_nca, program_nca_data, nsp_data)?;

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

    let program = program_image_from_nca(&program_nca, program_nca_data, base)?;

    let romfs = build_romfs_location(&program_nca, program_nca_data, xci_data)?;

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
        let program = program_image_from_nca(&program_nca, program_raw, base)?;
        let romfs = build_romfs_location(&program_nca, program_raw, nsz_data)?;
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
    let ncz = parse_ncz(program_raw)?;
    let exefs_sec = program_nca
        .sections
        .iter()
        .find(|s| s.fs_type == FsType::PartitionFs)
        .ok_or(LoaderError::NoExeFs)?;
    let exefs_abs = exefs_sec.offset.saturating_add(exefs_sec.data_offset);
    let exefs_limit = MAX_EXEFS_SIZE.min(ncz.uncompressed_size);
    let mut exefs_bytes = alloc_checked("ExeFS", exefs_sec.data_size, exefs_limit)?;
    // NCZ stores CTR-encrypted sections as plaintext directly in the Zstd stream!
    ncz.read_decompressed_range(program_raw, exefs_abs, &mut exefs_bytes)
        .map_err(|e| AppLoadError::Nsz(e.to_string()))?;
    let program = ProgramImage::from_exefs_bytes(&exefs_bytes, base, &[])?;

    let ncz_offset = program_raw.as_ptr().addr() - nsz_data.as_ptr().addr();
    let ncz_slice = NczSliceRef::new(ncz, ncz_offset, program_raw.len());
    let ncz_romfs = build_ncz_romfs_location(&program_nca, ncz_slice, nsz_data)?;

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
    check_nup_exefs_size(&nup)?;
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

/// Checks the total size of the `ExeFS` files [`Nup::read_merged_exefs_entries`]
/// would load.
fn check_nup_exefs_size(nup: &Nup) -> Result<(), AppLoadError> {
    let Some((_, package)) = nup.select_primary_package() else {
        return Ok(());
    };
    let size = nup
        .dir_children(package.exefs_dir as usize)
        .into_iter()
        .filter_map(|child| match child {
            NupChild::File(index) => nup.files().get(index),
            NupChild::Dir(_) => None,
        })
        .fold(0u64, |size, file| size.saturating_add(file.size));
    if size > MAX_EXEFS_SIZE {
        return Err(AppLoadError::TooLarge {
            what: "ExeFS",
            size,
        });
    }
    Ok(())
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
        let ncz = parse_ncz(patch_prog_data)?;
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
            let exefs_limit = MAX_EXEFS_SIZE.min(patch_ncz.ncz.uncompressed_size);
            let mut exefs_bytes = alloc_checked("update ExeFS", exefs_sec.data_size, exefs_limit)?;
            patch_ncz
                .read_plaintext_range(update_nsp_data, exefs_abs, &mut exefs_bytes)
                .map_err(|_| {
                    AppLoadError::Nsz("failed to decompress update NCZ ExeFS".to_owned())
                })?;
            ProgramImage::from_exefs_bytes(&exefs_bytes, base, &[])?
        } else {
            program_image_from_nca(&patch_prog_nca, patch_prog_data, base)?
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
            let base_romfs = base_app
                .romfs
                .as_ref()
                .or_else(|| base_app.ncz_romfs.as_ref().map(|loc| &loc.0))
                .ok_or_else(|| {
                    AppLoadError::Bktr("base application has no RomFS section to patch".to_owned())
                })?;

            if let Some(info) = patch_sec.patch_info {
                check_patch_tables(info, patch_sec.size)
                    .map_err(|e| AppLoadError::Bktr(e.to_string()))?;
            }
            let bktr = if let Some(ref patch_ncz) = patch_ncz_ref {
                BktrSection::open_with_plaintext_reader(
                    &patch_prog_nca,
                    patch_romfs_idx,
                    &base_romfs.nca,
                    base_romfs.section_index,
                    |abs, out| patch_ncz.read_plaintext_range(update_nsp_data, abs, out),
                )
                .map_err(|e| AppLoadError::Bktr(e.to_string()))?
            } else {
                patch_prog_nca
                    .open_bktr_section(
                        patch_prog_data,
                        patch_romfs_idx,
                        &base_romfs.nca,
                        base_romfs.section_index,
                    )
                    .map_err(|e| AppLoadError::Bktr(e.to_string()))?
            };

            let mut location = BktrRomFsLocation {
                bktr,
                base: base_romfs.source.clone(),
                patch_nca_offset: patch_prog_data.as_ptr().addr() - update_nsp_data.as_ptr().addr(),
                patch_nca_len: patch_prog_data.len(),
                patch_ncz: patch_ncz_ref,
                compressed: None,
            };
            location.compressed = patch_sec
                .compression_info
                .map(|info| {
                    CompressedRomFs::open(patch_romfs_idx, info, location.size(), |off, out| {
                        location.read_raw(base_data, update_nsp_data, off, out)
                    })
                })
                .transpose()
                .map_err(|e| AppLoadError::Bktr(e.to_string()))?;
            bktr_romfs = Some(location);
            romfs = None;
            ncz_romfs = None;
        } else {
            if let Some(patch_ncz) = patch_ncz_ref {
                ncz_romfs = build_ncz_romfs_location(&patch_prog_nca, patch_ncz, update_nsp_data)?;
                romfs = None;
            } else {
                romfs = build_romfs_location(&patch_prog_nca, patch_prog_data, update_nsp_data)?;
                ncz_romfs = None;
            }
            romfs_from_update = true;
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
        .map_or((None, None), |(ctrl_ncz, data)| {
            if ctrl_ncz {
                control_or_warn(read_ncz_control(data, key_set))
            } else {
                read_control_nacp_and_icon(data, key_set)
            }
        })
}

/// Read `control.nacp` and the first `icon_*.dat` JPEG from a Control NCA's `RomFS`.
fn read_control_nacp_and_icon(
    nca_data: &[u8],
    key_set: &KeySet,
) -> (Option<Nacp>, Option<Vec<u8>>) {
    control_or_warn(read_control(nca_data, key_set))
}

/// A title runs without its NACP and icon, so failing to read them is not fatal.
fn control_or_warn(
    control: Result<(Option<Nacp>, Option<Vec<u8>>), AppLoadError>,
) -> (Option<Nacp>, Option<Vec<u8>>) {
    control.unwrap_or_else(|e| {
        tracing::warn!(error = %e, "failed to read Control NCA");
        (None, None)
    })
}

/// [`read_control`] for a Control NCA stored as an `.ncz`.
fn read_ncz_control(
    ncz_data: &[u8],
    key_set: &KeySet,
) -> Result<(Option<Nacp>, Option<Vec<u8>>), AppLoadError> {
    let ncz = parse_ncz(ncz_data)?;
    let mut control_nca =
        alloc_checked("Control NCA", ncz.uncompressed_size, MAX_CONTROL_NCA_SIZE)?;
    ncz.read_decompressed_range(ncz_data, 0, &mut control_nca)
        .map_err(|e| AppLoadError::Nsz(e.to_string()))?;
    // What comes before is stored as it is, encryption included.
    if let Some(body) = control_nca.get_mut(NCZ_HEADER_SIZE..) {
        ncz.apply_section_crypto(NCZ_HEADER_SIZE as u64, body);
    }
    read_control(&control_nca, key_set)
}

fn read_control(
    nca_data: &[u8],
    key_set: &KeySet,
) -> Result<(Option<Nacp>, Option<Vec<u8>>), AppLoadError> {
    let nca = Nca::read(nca_data, key_set).map_err(|e| AppLoadError::Nca(e.to_string()))?;
    let section_index = nca
        .romfs_section_index()
        .ok_or_else(|| AppLoadError::Nca("Control NCA has no RomFS".to_owned()))?;
    let romfs_bytes = read_nca_section(
        "Control NCA",
        &nca,
        nca_data,
        section_index,
        MAX_CONTROL_NCA_SIZE,
    )?;
    let romfs = RomFs::read(&romfs_bytes)
        .map_err(|e| AppLoadError::Nca(format!("Control NCA RomFS: {e}")))?;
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
    Ok((nacp, icon))
}

/// Loads an Add-On Content (DLC) `.nsp` / `.nsz` package, returning its 64-bit
/// AOC title ID and optional on-demand [`RomFsLocation`] for its
/// `PublicData`/`Data` NCA.
///
/// Of a package with several add-ons, this is the first one
/// [`load_all_dlc_from_nsp`] can load.
///
/// # Errors
///
/// Returns [`AppLoadError`] if the NSP container or `AddOnContent` CNMT/NCA fails
/// to parse.
pub fn load_dlc_from_nsp(
    nsp_data: &[u8],
    key_set: &mut KeySet,
) -> Result<(u64, Option<RomFsLocation>), AppLoadError> {
    let mut add_ons = load_all_dlc_from_nsp(nsp_data, key_set)?;
    if add_ons.len() > 1 {
        tracing::warn!(
            add_ons = add_ons.len(),
            "DLC package has several add-ons, loading only the first"
        );
    }
    Ok(add_ons.swap_remove(0))
}

/// Loads every add-on of a (multi-)DLC `.nsp` / `.nsz` package, each like
/// [`load_dlc_from_nsp`].
///
/// The result is never empty: an add-on that fails to load is logged and left out
/// as long as there is another.
///
/// # Errors
///
/// Returns [`AppLoadError`] if the NSP container fails to parse, or the error of
/// the first add-on if none of them loads.
pub fn load_all_dlc_from_nsp(
    nsp_data: &[u8],
    key_set: &mut KeySet,
) -> Result<Vec<(u64, Option<RomFsLocation>)>, AppLoadError> {
    let nsz = Nsz::read(nsp_data).map_err(|e| AppLoadError::Nsp(e.to_string()))?;

    for entry in nsz.ticket_entries() {
        if let Some(bytes) = nsz.open(nsp_data, &entry.name) {
            if let Ok(ticket) = Ticket::read(bytes) {
                if let Some(key) = ticket.common_title_key() {
                    key_set.add_title_key(ticket.rights_id, key);
                }
            }
        }
    }

    let mut add_ons = Vec::new();
    let mut first_error = None;
    for entry in nsz.nca_entries() {
        if !entry.name.ends_with(".cnmt.nca") {
            continue;
        }
        let Some(meta_nca) = nsz.open(nsp_data, &entry.name) else {
            continue;
        };
        match load_add_on(&nsz, nsp_data, meta_nca, key_set) {
            Ok(add_on) => add_ons.extend(add_on),
            Err(e) => {
                tracing::warn!(meta = %entry.name, error = %e, "failed to load add-on");
                first_error.get_or_insert(e);
            }
        }
    }
    if add_ons.is_empty() {
        return Err(first_error.unwrap_or(AppLoadError::NoApplicationMeta));
    }
    Ok(add_ons)
}

/// Loads the add-on `meta_nca` describes, or `None` if it is for other content.
fn load_add_on(
    nsz: &Nsz,
    nsp_data: &[u8],
    meta_nca: &[u8],
    key_set: &KeySet,
) -> Result<Option<(u64, Option<RomFsLocation>)>, AppLoadError> {
    // `parse_meta_nca` does not tell why, such as which key is missing.
    Nca::read(meta_nca, key_set).map_err(|e| AppLoadError::Nca(format!("meta NCA: {e}")))?;
    let cnmt = parse_meta_nca(meta_nca, key_set)
        .ok_or_else(|| AppLoadError::Nca("meta NCA has no valid CNMT".to_owned()))?;
    if cnmt.meta_type != ContentMetaType::AddOnContent {
        return Ok(None);
    }
    let Some(entry) = cnmt.content_of(ContentType::Data) else {
        return Ok(Some((cnmt.title_id, None)));
    };
    let name = entry.nca_file_name();
    let Some((is_ncz, data)) = nsz.open_nca_or_ncz(nsp_data, &name) else {
        tracing::warn!(nca = %name, "data NCA of add-on is not in the package");
        return Ok(Some((cnmt.title_id, None)));
    };
    let nca =
        Nca::read(data, key_set).map_err(|e| AppLoadError::Nca(format!("data NCA {name}: {e}")))?;
    let romfs = if is_ncz {
        let offset = data.as_ptr().addr() - nsp_data.as_ptr().addr();
        let slice = NczSliceRef::new(parse_ncz(data)?, offset, data.len());
        build_ncz_romfs_location(&nca, slice, nsp_data)?.map(|location| location.0)
    } else {
        build_romfs_location(&nca, data, nsp_data)?
    };
    Ok(Some((cnmt.title_id, romfs)))
}

/// Applies Atmosphere/Ryujinx binary IPS (`PATCH` 24-bit) and IPS32 (`IPS32`
/// 32-bit) executable patches found under `<mod_dir>/exefs/` or
/// `<mod_dir>/exefs_patches/` directly onto `program.bytes`.
///
/// A file named after a build ID only ever patches the module with that build
/// ID, and is skipped when no loaded module has it (the patch is for another
/// game version); any other name patches `main`. Malformed files are skipped
/// whole, so a program is never left half patched.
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
                let Ok(patch_bytes) = std::fs::read(&path) else {
                    continue;
                };
                let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
                let Some(range) = ips_target_range(program, stem) else {
                    tracing::info!(
                        path = %path.display(),
                        "skipped ExeFS IPS patch: its build ID matches no loaded module"
                    );
                    continue;
                };
                let Some(module) = program.bytes.get_mut(range) else {
                    continue;
                };
                match apply_single_ips(module, &patch_bytes) {
                    Ok(records) => applied += records,
                    Err(reason) => tracing::warn!(
                        path = %path.display(),
                        reason,
                        "skipped ExeFS IPS patch"
                    ),
                }
            }
        }
    }
    applied
}

/// The range of `program.bytes` an IPS file named `stem` may write to, or `None`
/// if `stem` is a build ID no loaded module has.
fn ips_target_range(program: &ProgramImage, stem: &str) -> Option<std::ops::Range<usize>> {
    let module = if let Some(build_id) = ips_build_id(stem) {
        Some(program.find_module_by_build_id(build_id)?)
    } else {
        program
            .find_module_by_build_id(stem)
            .or_else(|| program.main_module())
    };
    Some(module.map_or(0..program.bytes.len(), |m| {
        m.offset..m.offset.saturating_add(m.size).min(program.bytes.len())
    }))
}

/// The build ID an IPS file stem names, if it looks like one: nothing but hex
/// (at least the 8 digits [`crate::loader::LoadedModule::matches_build_id`]
/// needs), or a longer run of hex digits set off from a description, as in
/// `<build id>_60fps`. Takes the same optional `@nsobid-` prefix as `.pchtxt`.
fn ips_build_id(stem: &str) -> Option<&str> {
    let stem = stem.trim();
    let stem = match stem.get(..8) {
        Some(prefix) if prefix.eq_ignore_ascii_case("@nsobid-") => &stem[8..],
        _ => stem,
    };
    let stem = stem
        .strip_prefix("0x")
        .or_else(|| stem.strip_prefix("0X"))
        .unwrap_or(stem);
    let digits = stem
        .find(|c: char| !c.is_ascii_hexdigit())
        .unwrap_or(stem.len());
    let (id, rest) = stem.split_at(digits);
    let min_digits = match rest.chars().next() {
        None => 8,
        Some(c) if c.is_alphanumeric() => return None,
        Some(_) => 16,
    };
    (digits >= min_digits).then_some(id)
}

/// Size of the NSO header. Switch IPS offsets count from the start of the NSO
/// file, but the header is not part of the laid-out module.
const IPS_NSO_HEADER_SIZE: usize = 0x100;

/// One parsed IPS record.
struct IpsRecord<'a> {
    /// Destination offset in the NSO file.
    offset: usize,
    data: IpsData<'a>,
}

/// What an [`IpsRecord`] writes.
#[derive(Clone, Copy)]
enum IpsData<'a> {
    Bytes(&'a [u8]),
    Fill { len: usize, value: u8 },
}

impl IpsData<'_> {
    const fn len(self) -> usize {
        match self {
            Self::Bytes(bytes) => bytes.len(),
            Self::Fill { len, .. } => len,
        }
    }
}

/// Parses a whole `PATCH` (24-bit) or `IPS32` (32-bit) patch stream, which must
/// run up to its end-of-file marker.
fn parse_ips(patch: &[u8]) -> Result<Vec<IpsRecord<'_>>, &'static str> {
    const TRUNCATED: &str = "truncated IPS record";

    let (mut rest, eof): (&[u8], &[u8]) = if let Some(rest) = patch.strip_prefix(b"IPS32") {
        (rest, b"EEOF")
    } else if let Some(rest) = patch.strip_prefix(b"PATCH") {
        (rest, b"EOF")
    } else {
        return Err("not an IPS or IPS32 file");
    };
    let mut take = |len: usize| {
        let (head, tail) = rest.split_at_checked(len)?;
        rest = tail;
        Some(head)
    };
    let be = |bytes: &[u8]| {
        bytes
            .iter()
            .fold(0usize, |value, &b| (value << 8) | usize::from(b))
    };

    let mut records = Vec::new();
    loop {
        let offset = take(eof.len()).ok_or("missing IPS end-of-file marker")?;
        if offset == eof {
            return Ok(records);
        }
        let size = be(take(2).ok_or(TRUNCATED)?);
        let data = if size == 0 {
            let run = take(3).ok_or(TRUNCATED)?;
            IpsData::Fill {
                len: be(&run[..2]),
                value: run[2],
            }
        } else {
            IpsData::Bytes(take(size).ok_or(TRUNCATED)?)
        };
        records.push(IpsRecord {
            offset: be(offset),
            data,
        });
    }
}

/// Applies one standard `PATCH` (24-bit) or `IPS32` (32-bit) patch stream to
/// the `module` it targets, returning the number of hunk records written.
///
/// Every record is checked before the first byte is written. Records in the NSO
/// header are left out, as there is no memory to patch for them; a record
/// outside the module means the patch is for another build, so nothing is
/// applied.
fn apply_single_ips(module: &mut [u8], patch: &[u8]) -> Result<usize, &'static str> {
    let mut writes = Vec::new();
    for record in parse_ips(patch)? {
        let Some(start) = record.offset.checked_sub(IPS_NSO_HEADER_SIZE) else {
            tracing::debug!(
                offset = record.offset,
                "ignored IPS record in the NSO header"
            );
            continue;
        };
        let range = start..start.saturating_add(record.data.len());
        if module.get(range.clone()).is_none() {
            return Err("IPS record outside the target module");
        }
        writes.push((range, record.data));
    }
    let records = writes.len();
    for (range, data) in writes {
        match data {
            IpsData::Bytes(bytes) => module[range].copy_from_slice(bytes),
            IpsData::Fill { value, .. } => module[range].fill(value),
        }
    }
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage_timing::take_read_bytes;
    use ryujinx_libhac::crypto::{aes128_ecb_encrypt_block, aes128_xts_encrypt_nintendo};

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

    #[test]
    fn nup_extent_cache_max_bytes_caps_tight_hosts() {
        const MIB: usize = 1024 * 1024;
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(super::nup_extent_cache_max_bytes(8 * GIB), 128 * MIB);
        assert_eq!(super::nup_extent_cache_max_bytes(12 * GIB), 128 * MIB);
        let cap_16g = super::nup_extent_cache_max_bytes(16 * GIB);
        assert!(
            (128 * MIB..=192 * MIB).contains(&cap_16g),
            "16 GiB host cap {cap_16g} should stay in 128..=192 MiB"
        );
        assert_eq!(super::nup_extent_cache_max_bytes(18 * GIB), 192 * MIB);
        assert_eq!(super::nup_extent_cache_max_bytes(24 * GIB), 512 * MIB);
        assert_eq!(super::nup_extent_cache_max_bytes(32 * GIB), 512 * MIB);
    }

    const MAIN_BUILD_ID: u8 = 0xA1;
    const SDK_BUILD_ID: u8 = 0x5D;

    /// A program with a `main` module at 0x1000..0x1400 and an `sdk` module at
    /// 0x2000..0x2400, every byte 0x11.
    fn two_module_program() -> crate::loader::ProgramImage {
        let base = 0x0800_0000u64;
        let module = |name: &str, build_id: u8, offset: usize| crate::loader::LoadedModule {
            name: name.to_owned(),
            build_id: [build_id; 32],
            offset,
            size: 0x400,
            base_addr: base + offset as u64,
        };
        crate::loader::ProgramImage {
            base,
            entry: base,
            bytes: vec![0x11; 0x3000],
            segments: Vec::new(),
            loaded_modules: vec![
                module("main", MAIN_BUILD_ID, 0x1000),
                module("sdk", SDK_BUILD_ID, 0x2000),
            ],
            modules: 2,
            kernel_capabilities: Vec::new(),
            main_thread_stack_size: 0,
            main_thread_priority: 0,
            main_thread_core: 0,
            is_64bit: true,
            address_space_type: 3,
            title_id: 0x0100_0000_0001_0000,
            system_resource_size: 0,
            is_application: true,
        }
    }

    /// Writes `patch` as `exefs_patches/<stem>.ips` in a fresh mod directory and
    /// applies it, returning the record count and the patched program bytes.
    fn apply_ips_file(stem: &str, patch: &[u8]) -> (usize, Vec<u8>) {
        static NEXT_DIR_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = NEXT_DIR_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("ryujinx_ips_{}_{}", std::process::id(), seq));
        let _ = std::fs::remove_dir_all(&dir);
        let patches = dir.join("exefs_patches");
        std::fs::create_dir_all(&patches).unwrap();
        std::fs::write(patches.join(format!("{stem}.ips")), patch).unwrap();
        let mut program = two_module_program();
        let applied = super::apply_ips_mod_patches(&mut program, std::slice::from_ref(&dir));
        let _ = std::fs::remove_dir_all(&dir);
        (applied, program.bytes)
    }

    fn untouched_program() -> Vec<u8> {
        two_module_program().bytes
    }

    /// Encodes `PATCH` records of `(NSO file offset, bytes)`.
    fn ips(records: &[(u32, &[u8])]) -> Vec<u8> {
        let mut out = b"PATCH".to_vec();
        for (offset, bytes) in records {
            out.extend_from_slice(&offset.to_be_bytes()[1..]);
            out.extend_from_slice(&u16::try_from(bytes.len()).unwrap().to_be_bytes());
            out.extend_from_slice(bytes);
        }
        out.extend_from_slice(b"EOF");
        out
    }

    fn build_id_stem(build_id: u8) -> String {
        format!("{build_id:02X}").repeat(20)
    }

    #[test]
    fn ips_with_an_unknown_build_id_modifies_nothing() {
        let patch = ips(&[(0x110, &[1, 2, 3, 4])]);
        for stem in [
            build_id_stem(0xBC),
            build_id_stem(0xBC).to_lowercase(),
            "B".repeat(64),
            "0xDEADBEEF".to_owned(),
            format!("{}_60fps", build_id_stem(0xBC)),
            format!("@nsobid-{}", build_id_stem(0xBC)),
        ] {
            let (applied, bytes) = apply_ips_file(&stem, &patch);
            assert_eq!(applied, 0, "{stem}");
            assert!(bytes == untouched_program(), "{stem}");
        }
    }

    #[test]
    fn ips_patches_the_module_it_names_or_main_for_a_generic_name() {
        let patch = ips(&[(0x110, &[1, 2, 3, 4])]);
        for (stem, patched) in [
            (build_id_stem(SDK_BUILD_ID), 0x2010),
            (
                format!("{}00000000", build_id_stem(SDK_BUILD_ID).repeat(2)),
                0x2010,
            ),
            (format!("{}_60fps", build_id_stem(SDK_BUILD_ID)), 0x2010),
            (build_id_stem(MAIN_BUILD_ID).to_lowercase(), 0x1010),
            ("main".to_owned(), 0x1010),
            ("60fps".to_owned(), 0x1010),
            ("decade_fade".to_owned(), 0x1010),
        ] {
            // Build IDs are 32 bytes, so the longest stem is cut to 64 digits.
            let stem = &stem[..stem.len().min(64)];
            let (applied, bytes) = apply_ips_file(stem, &patch);
            let mut expected = untouched_program();
            expected[patched..patched + 4].copy_from_slice(&[1, 2, 3, 4]);
            assert_eq!(applied, 1, "{stem}");
            assert!(bytes == expected, "{stem}");
        }
    }

    #[test]
    fn ips_records_outside_the_module_are_rejected_without_mutation() {
        let in_bounds: (u32, &[u8]) = (0x110, &[1, 2, 3, 4]);
        // One byte over the end of `main`, the start of `sdk`, and past the image.
        for offset in [0x4FD, 0x1100, 0x1100 + 0x1000, 0x00FF_FFFF] {
            let patch = ips(&[in_bounds, (offset, &[9, 9, 9, 9])]);
            let (applied, bytes) = apply_ips_file(&build_id_stem(MAIN_BUILD_ID), &patch);
            assert_eq!(applied, 0, "{offset:#x}");
            assert!(bytes == untouched_program(), "{offset:#x}");
        }
        // The last four bytes of `main` are still fine.
        let (applied, bytes) = apply_ips_file(
            &build_id_stem(MAIN_BUILD_ID),
            &ips(&[(0x4FC, &[9, 9, 9, 9])]),
        );
        assert_eq!(applied, 1);
        assert_eq!(bytes[0x13FB..0x1401], [0x11, 9, 9, 9, 9, 0x11]);
    }

    #[test]
    fn ips_records_in_the_nso_header_are_ignored() {
        let (applied, bytes) = apply_ips_file(
            "main",
            &ips(&[(0, &[9; 4]), (0x40, &[9; 32]), (0xFF, &[9; 2])]),
        );
        assert_eq!(applied, 0);
        assert!(bytes == untouched_program());

        // They do not get in the way of the records that patch code.
        let (applied, bytes) = apply_ips_file("main", &ips(&[(0x40, &[9; 32]), (0x100, &[7, 8])]));
        let mut expected = untouched_program();
        expected[0x1000..0x1002].copy_from_slice(&[7, 8]);
        assert_eq!(applied, 1);
        assert!(bytes == expected);
    }

    #[test]
    fn truncated_ips_leaves_memory_untouched() {
        let mut patch = ips(&[(0x110, &[1, 2, 3, 4]), (0x120, &[5, 6, 7, 8])]);
        // An RLE record: size 0, then the run length and the fill byte.
        patch.truncate(patch.len() - 3);
        patch.extend_from_slice(&[0, 0x01, 0x30, 0, 0, 0, 8, 0xEE]);
        patch.extend_from_slice(b"EOF");
        for len in 0..patch.len() {
            let (applied, bytes) = apply_ips_file("main", &patch[..len]);
            assert_eq!(applied, 0, "{len} bytes");
            assert!(bytes == untouched_program(), "{len} bytes");
        }

        let (applied, bytes) = apply_ips_file("main", &patch);
        let mut expected = untouched_program();
        expected[0x1010..0x1014].copy_from_slice(&[1, 2, 3, 4]);
        expected[0x1020..0x1024].copy_from_slice(&[5, 6, 7, 8]);
        expected[0x1030..0x1038].fill(0xEE);
        assert_eq!(applied, 3);
        assert!(bytes == expected);
    }

    #[test]
    fn valid_ips32_applies_cleanly() {
        let mut patch = b"IPS32".to_vec();
        patch.extend_from_slice(&[0, 0, 0x01, 0x10, 0, 2, 0xAA, 0xBB]);
        patch.extend_from_slice(&[0, 0, 0x02, 0x00, 0, 0, 0, 3, 0xCC]);
        // 0x454F46, which would end a 24-bit patch, is an ordinary offset here.
        let mut out_of_module = patch.clone();
        patch.extend_from_slice(b"EEOF");
        let (applied, bytes) = apply_ips_file(&build_id_stem(SDK_BUILD_ID), &patch);
        let mut expected = untouched_program();
        expected[0x2010..0x2012].copy_from_slice(&[0xAA, 0xBB]);
        expected[0x2100..0x2103].fill(0xCC);
        assert_eq!(applied, 2);
        assert!(bytes == expected);

        out_of_module.extend_from_slice(&[0, 0x45, 0x4F, 0x46, 0, 1, 0xDD]);
        out_of_module.extend_from_slice(b"EEOF");
        let (applied, bytes) = apply_ips_file(&build_id_stem(SDK_BUILD_ID), &out_of_module);
        assert_eq!(applied, 0);
        assert!(bytes == untouched_program());
    }

    /// Derives deterministic non-secret synthetic bytes for unit-test fixtures.
    fn synthetic_test_key(seed: u8) -> [u8; 16] {
        std::array::from_fn(|i| seed.wrapping_add(u8::try_from(i).unwrap_or(0)))
    }

    /// Formats a byte slice as lowercase hex for synthetic `KeySet` fixtures.
    fn format_hex(bytes: &[u8]) -> String {
        use std::fmt::Write;
        let mut out = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }

    /// The upper half is the section's, the lower half the generation.
    const SECTION_CTR: u64 = 0x0102_0304_0000_0000;
    const APP_TITLE_ID: u64 = 0x0100_0000_0001_0000;
    const PROGRAM_ID: u8 = 0xA0;
    const CONTROL_ID: u8 = 0xC0;

    fn test_keys() -> KeySet {
        let mut keys = KeySet::new();
        let header_half = format_hex(&synthetic_test_key(0x11));
        let area = format_hex(&synthetic_test_key(0x22));
        let text = format!(
            "header_key = {header_half}{header_half}\nkey_area_key_application_00 = {area}\n",
        );
        keys.load_keys(&text).unwrap();
        keys
    }

    /// `SplitMix64`, for reproducible test data.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn below(&mut self, n: usize) -> usize {
            usize::try_from(self.next() % n as u64).unwrap()
        }

        fn bytes(&mut self, len: usize) -> Vec<u8> {
            let words = (0..len.div_ceil(8)).flat_map(|_| self.next().to_le_bytes());
            words.take(len).collect()
        }
    }

    /// A section of a [`build_nca`] NCA. Unless `fs_header` says otherwise, it has
    /// no hash layer, so all of its data is file-system data.
    struct TestSection {
        fs_type: u8,
        encryption: u8,
        data: Vec<u8>,
        /// Section counters, each from an offset in `data` on.
        ctrs: Vec<(usize, u64)>,
        /// Values to put into the FS header.
        fs_header: Vec<(usize, Vec<u8>)>,
        /// Whether to leave every other [`SPARSE_PIECE`] out of the NCA. Such a
        /// section has to be the last one.
        sparse: bool,
    }

    const SPARSE_PIECE: usize = 0x4000;

    impl TestSection {
        fn new(fs_type: u8, mut data: Vec<u8>) -> Self {
            data.resize(data.len().next_multiple_of(0x200), 0);
            Self {
                fs_type,
                encryption: 3,
                data,
                ctrs: vec![(0, SECTION_CTR)],
                fs_header: Vec::new(),
                sparse: false,
            }
        }

        fn romfs(data: Vec<u8>) -> Self {
            Self::new(0, data)
        }

        fn partition(files: &[(&str, &[u8])]) -> Self {
            Self::new(1, build_pfs0(files))
        }

        /// Adds an integrity layer that gives the file system this size.
        fn with_fs_size(mut self, size: u64) -> Self {
            let levels = [2u32.to_le_bytes(), [0; 4], [0; 4]].concat();
            self.fs_header.extend([
                (0x03, vec![3]),
                (0x14, levels),
                (0x20, size.to_le_bytes().to_vec()),
            ]);
            self
        }
    }

    struct TestNca {
        bytes: Vec<u8>,
        /// Offset, size and section counter of everything encrypted.
        ctr_ranges: Vec<(usize, usize, u64)>,
    }

    fn put(data: &mut [u8], offset: usize, value: &[u8]) {
        data[offset..offset + value.len()].copy_from_slice(value);
    }

    /// Builds an encrypted NCA with its first section at `start`.
    fn build_nca(start: usize, sections: &[TestSection]) -> TestNca {
        let mut header = vec![0u8; 0xC00];
        put(&mut header, 0x200, b"NCA3");
        let keys = test_keys();
        let header_key = keys.header_key().expect("synthetic test header key");
        let header_k1: &[u8; 16] = header_key[..16].try_into().expect("header key half 1");
        let header_k2: &[u8; 16] = header_key[16..].try_into().expect("header key half 2");
        let area_key = synthetic_test_key(0x22);
        let raw_body_key = synthetic_test_key(0x33);
        let mut body_key = raw_body_key;
        aes128_ecb_encrypt_block(&area_key, &mut body_key);
        put(&mut header, 0x320, &body_key);

        let mut bytes = vec![0u8; start];
        let mut ctr_ranges = Vec::new();
        for (i, section) in sections.iter().enumerate() {
            let offset = bytes.len();
            let blocks = [offset, offset + section.data.len()]
                .map(|end| u32::try_from(end / 0x200).unwrap().to_le_bytes());
            put(&mut header, 0x240 + i * 0x10, &blocks.concat());
            let fs_header = &mut header[0x400 + i * 0x200..][..0x200];
            put(fs_header, 2, &[section.fs_type, 0, section.encryption]);
            put(fs_header, 0x140, &SECTION_CTR.to_le_bytes());

            let mut data = section.data.clone();
            let ends = section.ctrs.iter().skip(1).map(|&(start, _)| start);
            for (&(start, ctr), end) in section.ctrs.iter().zip(ends.chain([data.len()])) {
                decrypt_ctr(
                    &raw_body_key,
                    ctr,
                    (offset + start) as u64,
                    &mut data[start..end],
                );
                ctr_ranges.push((offset + start, end - start, ctr));
            }
            if section.sparse {
                data = sparse_data(&data, offset, fs_header);
                ctr_ranges.pop();
                ctr_ranges.push((offset, data.len(), SECTION_CTR));
            }
            for (at, value) in &section.fs_header {
                put(fs_header, *at, value);
            }
            bytes.extend(data);
        }

        let (main, fs_headers) = header.split_at_mut(0x400);
        aes128_xts_encrypt_nintendo(header_k1, header_k2, main, 0, 0x200).unwrap();
        aes128_xts_encrypt_nintendo(header_k1, header_k2, fs_headers, 2, 0x200).unwrap();
        put(&mut bytes, 0, &header);
        TestNca { bytes, ctr_ranges }
    }

    /// Returns what an NCA has of the encrypted section `data` when sparse.
    fn sparse_data(data: &[u8], nca_offset: usize, fs_header: &mut [u8]) -> Vec<u8> {
        const GENERATION: u16 = 7;
        let mut stored = Vec::new();
        let mut entries = Vec::new();
        for (i, piece) in data.chunks(SPARSE_PIECE).enumerate() {
            let hole = i % 2 == 1;
            entries.push(indirect_entry(
                i * SPARSE_PIECE,
                stored.len(),
                if hole { u32::MAX } else { 0 },
            ));
            if !hole {
                stored.extend_from_slice(piece);
            }
        }
        let table_offset = stored.len();
        let mut table = bucket_tree(&entries, data.len());
        let info = tree_info(table_offset, &entries);
        put(fs_header, 0x148, &info);
        put(fs_header, 0x168, &(nca_offset as u64).to_le_bytes());
        put(fs_header, 0x170, &GENERATION.to_le_bytes());
        let raw_body_key = synthetic_test_key(0x33);
        decrypt_ctr(
            &raw_body_key,
            SECTION_CTR | (u64::from(GENERATION) << 16),
            (nca_offset + table_offset) as u64,
            &mut table,
        );
        stored.extend(table);
        stored
    }

    fn indirect_entry(start: usize, physical: usize, storage: u32) -> Vec<u8> {
        let mut entry = (start as u64).to_le_bytes().to_vec();
        entry.extend((physical as u64).to_le_bytes());
        entry.extend(storage.to_le_bytes());
        entry
    }

    /// A bucket tree with a single entry set.
    fn bucket_tree(entries: &[Vec<u8>], end: usize) -> Vec<u8> {
        let mut tree = vec![0u8; 2 * NODE_SIZE];
        for (node, count) in [(0, 1), (NODE_SIZE, entries.len())] {
            put(&mut tree, node + 4, &(count as u64).to_le_bytes()[..4]);
            put(&mut tree, node + 8, &(end as u64).to_le_bytes());
        }
        put(&mut tree, NODE_SIZE + HEADER_SIZE, &entries.concat());
        tree
    }

    /// The FS header's description of a [`bucket_tree`].
    fn tree_info(offset: usize, entries: &[Vec<u8>]) -> Vec<u8> {
        let mut info = (offset as u64).to_le_bytes().to_vec();
        info.extend((2 * NODE_SIZE as u64).to_le_bytes());
        info.extend(b"BKTR");
        info.extend(1u32.to_le_bytes());
        info.extend((entries.len() as u64).to_le_bytes());
        info
    }

    /// An LZ4 block that decompresses to `unit` over and over, `len` bytes of it.
    fn lz4_repeated(unit: &[u8], len: usize) -> Vec<u8> {
        fn push_len(out: &mut Vec<u8>, mut n: usize) {
            while n >= 255 {
                out.push(255);
                n -= 255;
            }
            out.push(u8::try_from(n).unwrap());
        }
        const TAIL: usize = 16;
        let mut block = vec![0xFF];
        push_len(&mut block, unit.len() - 15);
        block.extend_from_slice(unit);
        block.extend(u16::try_from(unit.len()).unwrap().to_le_bytes());
        push_len(&mut block, len - unit.len() - TAIL - 4 - 15);
        block.push(0xF0);
        push_len(&mut block, TAIL - 15);
        block.extend(
            unit.iter()
                .cycle()
                .skip((len - TAIL) % unit.len())
                .take(TAIL),
        );
        block
    }

    /// Builds a compressed `RomFS` section of stored, LZ4 and zero blocks, along
    /// with the file system it decompresses to.
    fn compressed_romfs(blocks: usize) -> (Vec<u8>, TestSection) {
        let mut rng = Rng(blocks as u64);
        let (mut plain, mut stored, mut entries) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..blocks {
            let len = 0x1000 + rng.below(0x800);
            let (kind, block) = match i % 4 {
                0 => {
                    let block = rng.bytes(len);
                    plain.extend_from_slice(&block);
                    (0u8, block)
                }
                2 => {
                    plain.resize(plain.len() + len, 0);
                    (1, Vec::new())
                }
                _ => {
                    let unit = rng.bytes(0x40);
                    plain.extend(unit.iter().cycle().take(len));
                    (3, lz4_repeated(&unit, len))
                }
            };
            let mut entry = ((plain.len() - len) as u64).to_le_bytes().to_vec();
            entry.extend((stored.len() as u64).to_le_bytes());
            entry.extend([kind, 0, 0, 0]);
            entry.extend(u32::try_from(block.len()).unwrap().to_le_bytes());
            entries.push(entry);
            stored.extend(block);
        }
        let info = tree_info(stored.len(), &entries);
        stored.extend(bucket_tree(&entries, plain.len()));
        let mut section = TestSection::romfs(stored);
        section.fs_header.push((0x178, info));
        (plain, section)
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Packing {
        Nca,
        BlockNcz,
        SolidNcz,
    }

    const PACKINGS: [Packing; 3] = [Packing::Nca, Packing::BlockNcz, Packing::SolidNcz];

    impl Packing {
        const fn extension(self) -> &'static str {
            match self {
                Self::Nca => "nca",
                Self::BlockNcz | Self::SolidNcz => "ncz",
            }
        }
    }

    impl TestNca {
        /// The NCA as a file of a package. The Zstd data of an `.ncz` is stored,
        /// not compressed.
        fn pack(&self, packing: Packing) -> Vec<u8> {
            if packing == Packing::Nca {
                return self.bytes.clone();
            }
            let (header, body) = self.bytes.split_at(NCZ_HEADER_SIZE);
            let mut ncz = header.to_vec();
            ncz.extend(b"NCZSECTN");
            ncz.extend((self.ctr_ranges.len() as u64).to_le_bytes());
            for &(offset, size, ctr) in &self.ctr_ranges {
                for field in [offset as u64, size as u64, 3, 0] {
                    ncz.extend(field.to_le_bytes());
                }
                ncz.extend(synthetic_test_key(0x33));
                ncz.extend((u128::from(ctr) << 64).to_be_bytes());
            }
            let mut body = body.to_vec();
            Ncz::parse(&ncz)
                .unwrap()
                .apply_section_crypto(NCZ_HEADER_SIZE as u64, &mut body);

            let chunks = body.chunks(0x1_0000);
            if packing == Packing::BlockNcz {
                ncz.extend(b"NCZBLOCK");
                ncz.extend([2, 1, 0, 16]);
                ncz.extend(u32::try_from(chunks.len()).unwrap().to_le_bytes());
                ncz.extend((body.len() as u64).to_le_bytes());
                for chunk in chunks {
                    ncz.extend(u32::try_from(chunk.len()).unwrap().to_le_bytes());
                }
                ncz.extend(body);
            } else {
                // Zstd magic, and a frame header with just the window size.
                ncz.extend([0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x50]);
                let last = chunks.len() - 1;
                for (i, chunk) in chunks.enumerate() {
                    let block = u32::try_from(chunk.len()).unwrap() << 3 | u32::from(i == last);
                    ncz.extend(&block.to_le_bytes()[..3]);
                    ncz.extend(chunk);
                }
            }
            ncz
        }

        /// Opens the `RomFS` of the NCA inside of a larger package.
        fn open_romfs(&self, packing: Packing) -> NcaRomFsStorage {
            const OFFSET: usize = 0x30;
            let mut package = vec![0xEE; OFFSET];
            package.extend(self.pack(packing));
            let data = &package[OFFSET..];
            let nca = Nca::read(data, &test_keys()).unwrap();
            let location = if packing == Packing::Nca {
                build_romfs_location(&nca, data, &package).unwrap()
            } else {
                let slice = NczSliceRef::new(parse_ncz(data).unwrap(), OFFSET, data.len());
                build_ncz_romfs_location(&nca, slice, &package)
                    .unwrap()
                    .map(|location| location.0)
            };
            NcaRomFsStorage::new(location.unwrap(), Arc::new(package))
        }
    }

    fn build_pfs0(files: &[(&str, &[u8])]) -> Vec<u8> {
        let (mut entries, mut names, mut data) = (Vec::new(), Vec::new(), Vec::new());
        for (name, bytes) in files {
            entries.extend((data.len() as u64).to_le_bytes());
            entries.extend((bytes.len() as u64).to_le_bytes());
            entries.extend((names.len() as u64).to_le_bytes());
            names.extend(name.as_bytes());
            names.push(0);
            data.extend_from_slice(bytes);
        }
        let mut pfs = b"PFS0".to_vec();
        pfs.extend(u32::try_from(files.len()).unwrap().to_le_bytes());
        pfs.extend((names.len() as u64).to_le_bytes());
        [pfs, entries, names, data].concat()
    }

    /// Content IDs are this byte, repeated.
    fn content_file_name(id: u8, extension: &str) -> String {
        format!("{}.{extension}", format!("{id:02x}").repeat(16))
    }

    /// Builds the meta NCA of a title with these contents (type and ID).
    fn meta_nca(meta_type: u8, title_id: u64, contents: &[(u8, u8)]) -> Vec<u8> {
        let mut cnmt = vec![0u8; 0x20 + contents.len() * 0x38];
        put(&mut cnmt, 0, &title_id.to_le_bytes());
        put(&mut cnmt, 0x0C, &[meta_type]);
        put(&mut cnmt, 0x10, &[u8::try_from(contents.len()).unwrap()]);
        for (i, &(content_type, id)) in contents.iter().enumerate() {
            put(&mut cnmt, 0x40 + i * 0x38, &[id; 16]);
            put(&mut cnmt, 0x56 + i * 0x38, &[content_type]);
        }
        build_nca(0xC00, &[TestSection::partition(&[("title.cnmt", &cnmt)])]).bytes
    }

    /// An `ExeFS` with a `main` module that starts with `marker`.
    fn exefs(marker: u8) -> TestSection {
        let mut nso = vec![0u8; 0x200];
        put(&mut nso, 0, b"NSO0");
        for (field, value) in [
            (0x10, 0x100u32), // .text, 0x100 bytes
            (0x18, 0x100),
            (0x60, 0x100),
            (0x20, 0x200), // .rodata and .data, both empty
            (0x24, 0x1000),
            (0x30, 0x200),
            (0x34, 0x2000),
        ] {
            put(&mut nso, field, &value.to_le_bytes());
        }
        nso[0x100..].fill(marker);
        TestSection::partition(&[("main", &nso)])
    }

    /// Packs a title with a program NCA.
    fn program_package(
        meta_type: u8,
        title_id: u64,
        program: &TestNca,
        packing: Packing,
    ) -> Vec<u8> {
        build_pfs0(&[
            (
                "meta.cnmt.nca",
                &meta_nca(meta_type, title_id, &[(1, PROGRAM_ID)]),
            ),
            (
                &content_file_name(PROGRAM_ID, packing.extension()),
                &program.pack(packing),
            ),
        ])
    }

    fn assert_reads(storage: &dyn DataStorage, expected: &[u8], rng: &mut Rng, reads: usize) {
        assert_eq!(storage.size(), expected.len() as u64);
        for _ in 0..reads {
            let start = rng.below(expected.len());
            let len = rng.below((expected.len() - start).min(0x3000)) + 1;
            let mut buf = vec![0u8; len];
            assert!(storage.read(start as u64, &mut buf));
            assert!(buf == expected[start..start + len], "{start:#x}+{len:#x}");
        }
        let mut all = vec![0u8; expected.len()];
        assert!(storage.read(0, &mut all));
        assert!(all == expected);
        assert!(!storage.read(expected.len() as u64, &mut [0]));
        assert!(!storage.read(u64::MAX, &mut [0; 2]));
    }

    #[test]
    fn compressed_romfs_reads_the_same_from_nca_and_ncz() {
        for blocks in [5, 300] {
            let (plain, romfs) = compressed_romfs(blocks);
            let sections = [exefs(0), romfs];
            // An `.ncz` leaves the first 0x4000 bytes encrypted, which is part of
            // the RomFS in the first case.
            for (start, sections) in [(0xC00, &sections[1..]), (0x4000, &sections[..])] {
                let nca = build_nca(start, sections);
                for packing in PACKINGS {
                    let storage = nca.open_romfs(packing);
                    assert_reads(&storage, &plain, &mut Rng(1), 300);
                }
            }
        }
    }

    #[test]
    fn sparse_romfs_reads_the_same_from_nca_and_ncz() {
        let mut rng = Rng(2);
        let plain = rng.bytes(7 * SPARSE_PIECE + 0x600);
        let mut romfs = TestSection::romfs(plain.clone());
        romfs.sparse = true;
        for start in [0xC00, 0x4000] {
            let nca = build_nca(start, std::slice::from_ref(&romfs));
            let mut expected = vec![0u8; plain.len()];
            assert!(nca.open_romfs(Packing::Nca).read(0, &mut expected));
            for (i, piece) in plain.chunks(SPARSE_PIECE).enumerate().step_by(2) {
                let at = i * SPARSE_PIECE;
                assert!(expected[at..at + piece.len()] == *piece, "piece {i}");
            }
            for packing in PACKINGS {
                assert_reads(&nca.open_romfs(packing), &expected, &mut rng, 200);
            }
        }
    }

    #[test]
    fn broken_compression_table_is_an_error() {
        let (_, mut romfs) = compressed_romfs(5);
        let (_, info) = romfs.fs_header.last_mut().unwrap();
        for (field, value) in [
            (0x08, u64::MAX),            // table size
            (0x08, 1 << 40),             // table size
            (0x00, 1 << 40),             // table offset
            (0x18, u64::from(u32::MAX)), // entry count
        ] {
            let valid = info.clone();
            put(info, field, &value.to_le_bytes());
            let nca = build_nca(
                0xC00,
                &[TestSection {
                    fs_header: vec![(0x178, info.clone())],
                    ..TestSection::romfs(romfs.data.clone())
                }],
            );
            let parsed = Nca::read(&nca.bytes, &test_keys()).unwrap();
            let location = build_romfs_location(&parsed, &nca.bytes, &nca.bytes);
            assert!(matches!(location, Err(AppLoadError::Nca(_))), "{value:#x}");
            let ncz = nca.pack(Packing::BlockNcz);
            let slice = NczSliceRef::new(parse_ncz(&ncz).unwrap(), 0, ncz.len());
            let location = build_ncz_romfs_location(&parsed, slice, &ncz);
            assert!(matches!(location, Err(AppLoadError::Nsz(_))), "{value:#x}");
            *info = valid;
        }
    }

    /// Builds a program NCA with a BKTR `RomFS` that takes every other piece of
    /// `romfs` from `base_offset` in the base section.
    fn bktr_program(romfs: TestSection, base_offset: usize) -> TestNca {
        const PIECE: usize = 0x3000;
        let (mut stored, mut relocations) = (Vec::new(), Vec::new());
        for (i, piece) in romfs.data.chunks(PIECE).enumerate() {
            let start = i * PIECE;
            if i % 2 == 0 {
                relocations.push(indirect_entry(start, base_offset + start, 0));
            } else {
                relocations.push(indirect_entry(start, stored.len(), 1));
                stored.extend_from_slice(piece);
            }
        }
        let stored_len = stored.len();
        let generations = [(0, 1), ((stored_len / 2) & !0xF, 2)];
        let encryption = generations.map(|(start, generation)| {
            let mut entry = (start as u64).to_le_bytes().to_vec();
            entry.extend(0u32.to_le_bytes());
            entry.extend(u32::to_le_bytes(generation));
            entry
        });
        let relocation_info = tree_info(stored_len, &relocations);
        let encryption_info = tree_info(stored_len + 2 * NODE_SIZE, &encryption);
        stored.extend(bucket_tree(&relocations, romfs.data.len()));
        stored.extend(bucket_tree(&encryption, stored_len));

        let mut patch = TestSection::romfs(stored).with_fs_size(romfs.data.len() as u64);
        patch.encryption = 4;
        patch.ctrs = generations
            .map(|(start, generation)| (start, SECTION_CTR | u64::from(generation)))
            .to_vec();
        patch.ctrs.push((stored_len, SECTION_CTR));
        patch.fs_header.extend(romfs.fs_header);
        patch.fs_header.push((0x100, relocation_info));
        patch.fs_header.push((0x120, encryption_info));
        build_nca(0x4000, &[exefs(2), patch])
    }

    #[test]
    fn updates_read_the_same_over_nca_and_ncz() {
        const BASE_OFFSET: usize = 0x8000;
        let mut rng = Rng(3);
        let (plain, romfs) = compressed_romfs(60);
        let mut base_romfs = rng.bytes(BASE_OFFSET);
        base_romfs.extend_from_slice(&romfs.data);
        let base = build_nca(0x4000, &[exefs(1), TestSection::romfs(base_romfs.clone())]);
        let update = bktr_program(romfs, BASE_OFFSET);

        for base_packing in PACKINGS {
            let base_package = program_package(0x80, APP_TITLE_ID, &base, base_packing);
            let app = load_application_from_nsz(&base_package, &mut test_keys(), 0).unwrap();
            assert_eq!(app.program.bytes[0], 1);
            let storage: Box<dyn DataStorage> = match (app.romfs, app.ncz_romfs) {
                (Some(romfs), None) => {
                    Box::new(NcaRomFsStorage::new(romfs, Arc::new(base_package.clone())))
                }
                (None, Some(romfs)) => {
                    Box::new(NczRomFsStorage::new(romfs, Arc::new(base_package.clone())))
                }
                _ => panic!("{base_packing:?}"),
            };
            assert_reads(&*storage, &base_romfs, &mut rng, 50);

            for packing in PACKINGS {
                let package = program_package(0x81, APP_TITLE_ID | 0x800, &update, packing);
                let app = load_application_with_update(
                    &base_package,
                    false,
                    &package,
                    &mut test_keys(),
                    0,
                )
                .unwrap();
                assert_eq!(app.program.bytes[0], 2);
                let storage = BktrRomFsStorage::new(
                    app.bktr_romfs.unwrap(),
                    Arc::new(base_package.clone()),
                    Arc::new(package),
                );
                assert_reads(&storage, &plain, &mut rng, 200);
            }
        }
    }

    #[test]
    fn oversized_update_table_is_an_error() {
        let base = build_nca(0x4000, &[exefs(1), TestSection::romfs(vec![1; 0x8000])]);
        let base_package = program_package(0x80, APP_TITLE_ID, &base, Packing::Nca);
        let mut patch = TestSection::romfs(vec![2; 0x8000]);
        patch.encryption = 4;
        let mut info = tree_info(0, &[]);
        put(&mut info, 8, &(1u64 << 40).to_le_bytes());
        patch.fs_header = vec![(0x100, info.clone()), (0x120, info)];
        let update = build_nca(0x4000, &[patch]);
        for packing in PACKINGS {
            let package = program_package(0x81, APP_TITLE_ID | 0x800, &update, packing);
            let app =
                load_application_with_update(&base_package, false, &package, &mut test_keys(), 0);
            assert!(matches!(app, Err(AppLoadError::Bktr(_))), "{packing:?}");
        }
    }

    /// Loads blocks and counts how often that happens.
    fn load_block(cache: &RomFsBlockCache, block: usize, loads: &mut usize) -> Arc<Vec<u8>> {
        cache
            .get_or_load(block, || {
                assert!(cache.0.try_lock().is_some(), "locked while loading");
                *loads += 1;
                Ok(block.to_le_bytes().to_vec())
            })
            .unwrap()
    }

    #[test]
    fn block_cache_is_bounded_and_not_locked_while_loading() {
        let cache = RomFsBlockCache::default();
        let mut loads = 0;
        for block in (0..1000).chain(900..1000) {
            let data = load_block(&cache, block, &mut loads);
            assert_eq!(*data, block.to_le_bytes());
        }
        // The last 128 blocks are still there.
        assert_eq!(loads, 1000);
        let blocks = cache.0.lock();
        assert_eq!(blocks.slots.len(), RomFsBlockCache::CAPACITY);
        assert_eq!(blocks.index.len(), RomFsBlockCache::CAPACITY);
        drop(blocks);

        // A failed load is not cached.
        let failed = cache.get_or_load(5000, || Err(NcaError::Truncated));
        assert_eq!(failed, Err(NcaError::Truncated));
        load_block(&cache, 5000, &mut loads);
        assert_eq!(loads, 1001);
    }

    #[test]
    fn romfs_is_decrypted_and_decompressed_outside_the_cache_lock() {
        let (plain, romfs) = compressed_romfs(40);
        let nca = build_nca(0xC00, &[romfs]);
        for packing in PACKINGS {
            let storage = nca.open_romfs(packing);
            let package: &[u8] = (*storage.package).as_ref();
            let compressed = storage.location.compressed.as_ref().unwrap();
            let cache = RomFsBlockCache::default();
            let mut raw_reads = 0;
            for _ in 0..2 {
                let mut buf = vec![0u8; plain.len()];
                let read_raw = |offset: u64, out: &mut [u8]| {
                    assert!(cache.0.try_lock().is_some(), "locked while decrypting");
                    raw_reads += 1;
                    storage.location.read_raw(package, offset, out)
                };
                compressed.read(0, &mut buf, &cache, read_raw).unwrap();
                assert!(buf == plain);
            }
            // 10 stored blocks, read twice, and 20 cached LZ4 blocks.
            assert_eq!(raw_reads, 40);
        }
    }

    #[test]
    fn concurrent_romfs_reads_are_bit_identical() {
        // 200 LZ4 blocks, so the threads also keep evicting each other's.
        let (plain, romfs) = compressed_romfs(400);
        let nca = build_nca(0xC00, &[romfs]);
        for packing in PACKINGS {
            let storage = nca.open_romfs(packing);
            let start = std::sync::Barrier::new(8);
            std::thread::scope(|scope| {
                for seed in 0..8 {
                    let (storage, plain, start) = (&storage, &plain, &start);
                    scope.spawn(move || {
                        start.wait();
                        assert_reads(storage, plain, &mut Rng(seed), 500);
                    });
                }
            });
            let blocks = storage.block_cache.0.lock();
            assert_eq!(blocks.slots.len(), RomFsBlockCache::CAPACITY);
            assert_eq!(blocks.index.len(), RomFsBlockCache::CAPACITY);
        }
    }

    /// Builds the meta and the packed data NCA of an add-on, as package files.
    fn add_on_files(
        title_id: u64,
        id: u8,
        data: &TestNca,
        packing: Packing,
    ) -> [(String, Vec<u8>); 2] {
        [
            (
                content_file_name(id, "cnmt.nca"),
                meta_nca(0x82, title_id, &[(2, id)]),
            ),
            (
                content_file_name(id, packing.extension()),
                data.pack(packing),
            ),
        ]
    }

    fn package(files: &[(String, Vec<u8>)]) -> Vec<u8> {
        let files: Vec<_> = files
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        build_pfs0(&files)
    }

    #[test]
    fn dlc_loads_from_nca_and_ncz() {
        let (plain, romfs) = compressed_romfs(9);
        let uncompressed = Rng(4).bytes(0x9000);
        let data = [
            (&plain, build_nca(0xC00, &[romfs])),
            (
                &uncompressed,
                build_nca(0xC00, &[TestSection::romfs(uncompressed.clone())]),
            ),
        ];
        for (expected, data) in data {
            for packing in PACKINGS {
                let nsp = package(&add_on_files(APP_TITLE_ID + 0x1001, 1, &data, packing));
                let (title_id, romfs) = load_dlc_from_nsp(&nsp, &mut test_keys()).unwrap();
                assert_eq!(title_id, APP_TITLE_ID + 0x1001);
                let storage = NcaRomFsStorage::new(romfs.unwrap(), Arc::new(nsp));
                assert_reads(&storage, expected, &mut Rng(5), 50);
            }
        }
    }

    #[test]
    fn multi_dlc_package_loads_every_add_on() {
        let contents = [1, 2, 3].map(|seed| Rng(seed).bytes(0x6000));
        let mut files = Vec::new();
        for ((content, packing), id) in contents.iter().zip(PACKINGS).zip(1..) {
            let data = build_nca(0xC00, &[TestSection::romfs(content.clone())]);
            files.extend(add_on_files(u64::from(id), id, &data, packing));
        }
        let nsp = package(&files);
        let add_ons = load_all_dlc_from_nsp(&nsp, &mut test_keys()).unwrap();
        let title_ids: Vec<_> = add_ons.iter().map(|(title_id, _)| *title_id).collect();
        assert_eq!(title_ids, [1, 2, 3]);
        let shared = Arc::new(nsp);
        for ((_, romfs), content) in add_ons.into_iter().zip(&contents) {
            let storage = NcaRomFsStorage::new(romfs.unwrap(), shared.clone());
            assert_reads(&storage, content, &mut Rng(6), 50);
        }
        let (title_id, _) = load_dlc_from_nsp(&shared, &mut test_keys()).unwrap();
        assert_eq!(title_id, 1);

        // A broken add-on does not take the others with it.
        files[1].1[..0xC00].fill(0);
        let add_ons = load_all_dlc_from_nsp(&package(&files), &mut test_keys()).unwrap();
        let title_ids: Vec<_> = add_ons.iter().map(|(title_id, _)| *title_id).collect();
        assert_eq!(title_ids, [2, 3]);
    }

    #[test]
    fn dlc_errors_are_reported() {
        fn error(nsp: &[u8], keys: &mut KeySet) -> String {
            match load_dlc_from_nsp(nsp, keys) {
                Ok((title_id, romfs)) => panic!("{title_id:#x}, RomFS: {}", romfs.is_some()),
                Err(e) => e.to_string(),
            }
        }
        let data = build_nca(0xC00, &[TestSection::romfs(vec![1; 0x6000])]);
        for packing in PACKINGS {
            let files = add_on_files(7, 1, &data, packing);
            let nsp = package(&files);
            let missing_header_key = error(&nsp, &mut KeySet::new());
            assert!(
                missing_header_key.contains("header_key"),
                "{missing_header_key}"
            );
            let mut keys = KeySet::new();
            let header_half = format_hex(&synthetic_test_key(0x11));
            keys.load_keys(&format!("header_key = {header_half}{header_half}"))
                .unwrap();
            let missing_area_key = error(&nsp, &mut keys);
            assert!(
                missing_area_key.contains("key-area key"),
                "{missing_area_key}"
            );

            let mut broken = files.clone();
            broken[1].1[..0xC00].fill(0);
            let bad_magic = error(&package(&broken), &mut test_keys());
            assert!(bad_magic.contains("data NCA 0101"), "{bad_magic}");
            assert!(bad_magic.contains("bad magic"), "{bad_magic}");

            // The add-on exists even if it has no data to mount.
            let add_on = load_dlc_from_nsp(&package(&files[..1]), &mut test_keys()).unwrap();
            assert!(matches!(add_on, (7, None)));
        }
        let mut truncated = add_on_files(7, 1, &data, Packing::BlockNcz);
        truncated[1].1.truncate(NCZ_HEADER_SIZE + 0x20);
        let truncated = load_dlc_from_nsp(&package(&truncated), &mut test_keys());
        assert!(matches!(truncated, Err(AppLoadError::Nsz(_))));

        let no_add_on = package(&[("a.cnmt.nca".to_owned(), meta_nca(0x80, 7, &[]))]);
        for nsp in [no_add_on, package(&[])] {
            let result = load_dlc_from_nsp(&nsp, &mut test_keys());
            assert!(matches!(result, Err(AppLoadError::NoApplicationMeta)));
        }
    }

    #[test]
    fn oversized_exefs_is_an_error() {
        for size in [1 << 29 | 1, 1 << 40, u64::MAX] {
            let program = build_nca(0x4000, &[exefs(1).with_fs_size(size)]);
            let base = build_nca(0x4000, &[exefs(1), TestSection::romfs(vec![1; 0x200])]);
            let base = program_package(0x80, APP_TITLE_ID, &base, Packing::Nca);
            for packing in PACKINGS {
                let nsp = program_package(0x80, APP_TITLE_ID, &program, packing);
                let update = program_package(0x81, APP_TITLE_ID | 0x800, &program, packing);
                let keys = &mut test_keys();
                let mut apps = vec![
                    load_application_from_nsz(&nsp, keys, 0),
                    load_application_with_update(&base, false, &update, keys, 0),
                ];
                if packing == Packing::Nca {
                    apps.push(load_application_from_nsp(&nsp, keys, 0));
                }
                for app in apps {
                    assert!(
                        matches!(app, Err(AppLoadError::TooLarge { size: s, .. }) if s == size),
                        "{packing:?}, {size:#x}"
                    );
                }
            }
        }
        // Within the limit, but more than the `.ncz` has.
        let program = build_nca(0x4000, &[exefs(1).with_fs_size(1 << 28)]);
        let nsz = program_package(0x80, APP_TITLE_ID, &program, Packing::BlockNcz);
        let app = load_application_from_nsz(&nsz, &mut test_keys(), 0);
        assert!(matches!(app, Err(AppLoadError::TooLarge { .. })));
    }

    fn control_nca(fs_size: Option<u64>) -> TestNca {
        let romfs = RomFs::build_flat(&[
            ("control.nacp", &[0; 0x4000]),
            ("icon_AmericanEnglish.dat", b"icon"),
        ]);
        let romfs = TestSection::romfs(romfs);
        let romfs = match fs_size {
            Some(size) => romfs.with_fs_size(size),
            None => romfs,
        };
        build_nca(0xC00, &[romfs])
    }

    #[test]
    fn control_reads_the_same_from_nca_and_ncz() {
        let control = control_nca(None);
        for packing in PACKINGS {
            let nsp = build_pfs0(&[(
                &content_file_name(CONTROL_ID, packing.extension()),
                &control.pack(packing),
            )]);
            let cnmt_nca = meta_nca(0x80, APP_TITLE_ID, &[(3, CONTROL_ID)]);
            let cnmt = parse_meta_nca(&cnmt_nca, &test_keys()).unwrap();
            let nsz = Nsz::read(&nsp).unwrap();
            let (nacp, icon) = read_nsz_control_at_index(&nsz, &nsp, &test_keys(), &cnmt, 0);
            assert!(nacp.is_some(), "{packing:?}");
            assert_eq!(icon.as_deref(), Some(&b"icon"[..]), "{packing:?}");
        }
    }

    #[test]
    fn oversized_control_is_an_error() {
        let keys = test_keys();
        for size in [MAX_CONTROL_NCA_SIZE + 1, 1 << 40, u64::MAX] {
            // The RomFS is too large.
            let control = control_nca(Some(size));
            let result = read_control(&control.bytes, &keys);
            assert!(matches!(result, Err(AppLoadError::TooLarge { .. })));
            let result = read_ncz_control(&control.pack(Packing::BlockNcz), &keys);
            assert!(matches!(result, Err(AppLoadError::TooLarge { .. })));

            // The NCA is, going by its only NCZ section.
            let mut ncz = control_nca(None).pack(Packing::BlockNcz);
            put(&mut ncz, NCZ_HEADER_SIZE + 0x18, &size.to_le_bytes());
            let result = read_ncz_control(&ncz, &keys);
            assert!(matches!(result, Err(AppLoadError::TooLarge { .. })));
        }
    }

    #[test]
    fn corrupt_ncz_header_is_an_error() {
        let valid = control_nca(None).pack(Packing::BlockNcz);
        assert!(parse_ncz(&valid).is_ok());
        assert!(parse_ncz(&valid[..NCZ_HEADER_SIZE]).is_err());
        for count in [u64::MAX, 1 << 58, 1 << 40, 1 << 16] {
            let mut ncz = valid.clone();
            put(&mut ncz, NCZ_HEADER_SIZE + 8, &count.to_le_bytes());
            assert!(matches!(parse_ncz(&ncz), Err(AppLoadError::Nsz(_))));
        }
        // The block size follows the single section entry.
        for exponent in [29, 40, 63, 64, 255] {
            let mut ncz = valid.clone();
            put(&mut ncz, NCZ_HEADER_SIZE + 0x50 + 11, &[exponent]);
            assert!(parse_ncz(&ncz).is_err(), "{exponent}");
        }
    }

    /// Builds a NUP with an `ExeFS` of two files of this size.
    fn build_nup(file_size: u64) -> Vec<u8> {
        const TOC: usize = 0x80;
        const NAMES: &[u8] = b"exefsmainsdk";
        // Directories 0 to 2 (root, ExeFS and RomFS), then files 3 and 4.
        let children = [1u32, 2, 3, 4];
        let mut toc = b"TOC\x01".to_vec();
        toc.extend(1u32.to_le_bytes());
        let names_offset = 0x30 + 0x40 + 3 * 0x18 + 2 * 0x50 + 4 * children.len();
        for field in [3, 2, names_offset as u64, NAMES.len() as u64, 0] {
            toc.extend(field.to_le_bytes());
        }
        let mut package = vec![0u8; 0x40];
        put(&mut package, 0, &APP_TITLE_ID.to_le_bytes());
        put(&mut package, 0x0C, &[1, 0, 0, 0, 2]);
        toc.extend(package);
        for [name, name_len, first_child, child_count] in
            [[0u32, 0, 0, 2], [0, 5, 2, 2], [0, 0, 4, 0]]
        {
            for field in [name, name_len, first_child, child_count, 0, 0] {
                toc.extend(field.to_le_bytes());
            }
        }
        for [name, name_len] in [[5u32, 4], [9, 3]] {
            let mut file = vec![0u8; 0x50];
            put(&mut file, 0, &name.to_le_bytes());
            put(&mut file, 4, &name_len.to_le_bytes());
            put(&mut file, 8, &file_size.to_le_bytes());
            put(&mut file, 0x18, &4u64.to_le_bytes());
            put(&mut file, 0x40, &[1]);
            toc.extend(file);
        }
        for child in children {
            toc.extend(child.to_le_bytes());
        }
        toc.extend(NAMES);

        let mut nup = vec![0u8; TOC];
        put(&mut nup, 0, NUP_MAGIC);
        put(&mut nup, 8, &(TOC as u64).to_le_bytes());
        put(&mut nup, 0x10, &(toc.len() as u64).to_le_bytes());
        put(&mut nup, 0x48, &[1]);
        nup.extend(toc);
        nup
    }

    #[test]
    fn oversized_nup_exefs_is_an_error() {
        let nup = Nup::read(&build_nup(0x1000)).unwrap();
        assert!(check_nup_exefs_size(&nup).is_ok());
        // The first is only too large for both files together.
        for size in [MAX_EXEFS_SIZE / 2 + 1, 1 << 40, u64::MAX] {
            let app = load_application_from_nup(&build_nup(size), 0);
            assert!(matches!(
                app,
                Err(AppLoadError::TooLarge { what: "ExeFS", .. })
            ));
        }
    }

    #[test]
    fn corrupt_nup_extent_does_not_decompress() {
        let path = std::env::temp_dir().join(format!("ryujinx_nup_ext_{}", std::process::id()));
        std::fs::write(&path, [7u8; 0x100]).unwrap();
        let backings = [
            NupPackageBacking::Memory(Arc::new(vec![7u8; 0x100])),
            NupPackageBacking::File {
                pool: ReadFilePool::open_path(&path).unwrap(),
                len: 0x100,
            },
        ];
        for backing in &backings {
            let raw = backing.decompress_extent(0xF0, 0x10, 0x10, NupCodec::Raw);
            assert_eq!(raw, Some(vec![7u8; 0x10]));
            for (offset, size, uncompressed, codec) in [
                (0xF8, 0x10, 0x10, NupCodec::Raw),
                (u64::MAX, 0x10, 0x10, NupCodec::Raw),
                (0, 1 << 40, 1 << 40, NupCodec::Raw),
                (0, 0x10, 1 << 40, NupCodec::Raw),
                (0, 0x10, 1 << 40, NupCodec::Lz4Block),
                (0, 1 << 40, 0x10, NupCodec::Zstd),
            ] {
                let data = backing.decompress_extent(offset, size, uncompressed, codec);
                assert_eq!(data, None, "{offset:#x}+{size:#x} {codec:?}");
                let disk = DiskCachedExtent::create_from_backing(
                    backing,
                    offset,
                    size,
                    uncompressed,
                    codec,
                    &[0; 32],
                );
                assert!(disk.is_none(), "{offset:#x}+{size:#x} {codec:?}");
            }
        }
        drop(backings);
        std::fs::remove_file(&path).unwrap();
    }
}
