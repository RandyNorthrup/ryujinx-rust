// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! NUP (NX Unencrypted Package, `NUP\x01`) container reader and virtual `RomFS`
//! layout synthesizer.
//!
//! Clean-room MIT implementation following the public `NUP\x01` container
//! specification used by unencrypted Nintendo Switch and Switch 2 (`Ounce`)
//! multi-package dumps (base + updates + DLC in a single file with optional
//! per-file Zstd compression and TLV metadata records).

use std::io::Read;

use crate::crypto::sha256;
use crate::fs::{read_u16, read_u32, read_u64};
use crate::zbic::decompress_lz4_block;

/// Superblock magic bytes (`NUP\x01`).
pub const NUP_MAGIC: &[u8; 4] = b"NUP\x01";
/// Table-of-contents magic bytes (`TOC\x01`).
pub const NUP_TOC_MAGIC: &[u8; 4] = b"TOC\x01";
/// Size of the v1 superblock in bytes.
pub const NUP_SUPERBLOCK_SIZE: usize = 0x80;
/// Size of the fixed TOC header in bytes.
const NUP_TOC_HEADER_SIZE: usize = 0x30;
/// Size of one `NupPackage` record in bytes.
const NUP_PACKAGE_SIZE: usize = 0x40;
/// Size of one `NupDir` record in bytes.
const NUP_DIR_SIZE: usize = 0x18;
/// Size of one `NupFile` record in bytes.
const NUP_FILE_SIZE: usize = 0x50;
/// Sentinel directory index meaning "absent".
pub const NUP_NO_DIR: u32 = u32::MAX;

/// TLV tag: raw `main.npdm` bytes.
pub const TLV_NPDM: u16 = 0x0001;
/// TLV tag: raw `control.nacp` bytes.
pub const TLV_NACP: u16 = 0x0002;
/// TLV tag: default-language icon image bytes (JPEG/PNG).
pub const TLV_ICON: u16 = 0x0003;
/// TLV tag: UTF-8 display version string.
pub const TLV_DISPLAY_VERSION: u16 = 0x0004;
/// TLV tag: UTF-8 default-language title name.
pub const TLV_TITLE_NAME: u16 = 0x0005;
/// TLV tag: UTF-8 publisher string.
pub const TLV_PUBLISHER: u16 = 0x0006;

/// Errors from parsing or reading an NUP container.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum NupError {
    /// Magic at offset 0 was not `NUP\x01`.
    #[error("not a NUP container (bad magic)")]
    BadMagic,
    /// Data ended before a required structure or extent.
    #[error("NUP container is truncated")]
    Truncated,
    /// TOC header, counts, or node indices are inconsistent.
    #[error("NUP table of contents is malformed: {0}")]
    BadToc(&'static str),
    /// TOC SHA-256 hash did not match the superblock.
    #[error("NUP TOC SHA-256 hash mismatch")]
    TocHashMismatch,
    /// Encountered an unsupported per-file compression codec.
    #[error("unsupported NUP file codec {0}")]
    UnsupportedCodec(u8),
    /// Decompression of a stored file extent failed.
    #[error("NUP file decompression failed: {0}")]
    Decompress(String),
    /// Requested directory or file node was not found.
    #[error("NUP entry not found")]
    NotFound,
}

/// Package classification stored in `NupPackage::kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NupPackageKind {
    /// Base application (`0`).
    Base,
    /// Application update/patch (`1`).
    Update,
    /// Add-on content / DLC (`2`).
    Addon,
    /// Add-on content update (`3`).
    AddonUpdate,
    /// System title or archive (`4`).
    System,
    /// Any future/unknown kind byte.
    Unknown(u8),
}

impl NupPackageKind {
    const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::Base,
            1 => Self::Update,
            2 => Self::Addon,
            3 => Self::AddonUpdate,
            4 => Self::System,
            other => Self::Unknown(other),
        }
    }
}

/// Per-file storage codec returned by [`NupFile::codec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NupCodec {
    /// Raw uncompressed extent (`0`).
    Raw,
    /// Single-frame Zstandard stream (`1`).
    Zstd,
    /// LZ4 block (`2`).
    Lz4Block,
}

impl NupCodec {
    const fn from_raw(raw: u8) -> Result<Self, NupError> {
        match raw {
            0 => Ok(Self::Raw),
            1 => Ok(Self::Zstd),
            2 => Ok(Self::Lz4Block),
            other => Err(NupError::UnsupportedCodec(other)),
        }
    }
}

/// Parsed 0x80-byte NUP v1 superblock.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NupSuperblock {
    /// Header size in bytes (`0x80` for v1).
    pub header_size: u16,
    /// Header format version (`1`).
    pub header_version: u16,
    /// Byte offset of the TOC region.
    pub toc_offset: u64,
    /// Byte size of the TOC region.
    pub toc_size: u64,
    /// SHA-256 digest of the TOC region.
    pub toc_sha256: [u8; 32],
    /// 16-byte-aligned start offset of the blob region.
    pub blob_offset: u64,
    /// Declared total container size in bytes.
    pub file_size: u64,
    /// Number of packages listed in the TOC.
    pub package_count: u32,
    /// Superblock flags.
    pub flags: u32,
    /// Content-derived 16-byte UUID.
    pub uuid: [u8; 16],
}

/// One package record (`0x40` bytes) inside the TOC.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NupPackage {
    /// Raw 64-bit Switch / Switch 2 application or add-on ID.
    pub title_id: u64,
    /// Root directory index in [`Nup::dirs`].
    pub root_dir: u32,
    /// `ExeFS` directory index in [`Nup::dirs`], or [`NUP_NO_DIR`].
    pub exefs_dir: u32,
    /// `RomFS` directory index in [`Nup::dirs`], or [`NUP_NO_DIR`].
    pub romfs_dir: u32,
    /// NCM content version (e.g. `0`, `0x20000`).
    pub version: u32,
    /// Package role (base, update, addon, etc.).
    pub kind: NupPackageKind,
    /// Package flags (`bit 0` = standalone update).
    pub flags: u8,
    /// Absolute file offset of the TLV metadata block, or `0` if absent.
    pub meta_offset: u64,
    /// Size of the TLV metadata block in bytes, or `0` if absent.
    pub meta_size: u32,
}

impl NupPackage {
    /// Whether this update replaces the base package instead of overlaying it.
    #[must_use]
    pub const fn is_standalone(&self) -> bool {
        self.flags & 1 != 0
    }

    /// Application ID shared by a base package and its updates: an update is
    /// `(base & !0xFFF) | 0x800`.
    const fn application_id(&self) -> u64 {
        self.title_id & !0xFFF
    }
}

/// One directory record (`0x18` bytes) inside the TOC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NupDir {
    /// Byte offset of the directory name inside the TOC string pool.
    pub name_off: u32,
    /// Byte length of the directory name.
    pub name_len: u32,
    /// Starting index inside [`Nup::children`].
    pub first_child: u32,
    /// Number of child node IDs owned by this directory.
    pub child_count: u32,
}

/// One file record (`0x50` bytes) inside the TOC.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NupFile {
    /// Byte offset of the file name inside the TOC string pool.
    pub name_off: u32,
    /// Byte length of the file name.
    pub name_len: u32,
    /// Uncompressed file size in bytes.
    pub size: u64,
    /// Absolute byte offset of the stored extent in the container file.
    pub extent_offset: u64,
    /// Stored (possibly compressed) extent size in bytes.
    pub extent_size: u64,
    /// SHA-256 hash of the uncompressed file bytes.
    pub sha256: [u8; 32],
    /// Raw storage codec byte; see [`Self::codec`].
    pub raw_codec: u8,
    /// Codec-specific flags.
    pub codec_flags: u8,
}

impl NupFile {
    /// Storage compression codec.
    ///
    /// # Errors
    ///
    /// Returns [`NupError::UnsupportedCodec`] for an unknown codec. Resolving
    /// it on use keeps the container's other files readable.
    pub const fn codec(&self) -> Result<NupCodec, NupError> {
        NupCodec::from_raw(self.raw_codec)
    }
}

/// A resolved child node inside a [`NupDir`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NupChild {
    /// Subdirectory index into [`Nup::dirs`].
    Dir(usize),
    /// File index into [`Nup::files`].
    File(usize),
}

/// Decoded TLV metadata extracted from one or more packages in a `.nup`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct NupMeta {
    /// Verbatim `main.npdm` bytes, if present.
    pub npdm: Option<Vec<u8>>,
    /// Verbatim `control.nacp` bytes, if present.
    pub nacp: Option<Vec<u8>>,
    /// Default-language title icon bytes (JPEG/PNG), if present.
    pub icon: Option<Vec<u8>>,
    /// Display version string (e.g. `"1.2.0"`), if present.
    pub display_version: Option<String>,
    /// Default-language title name, if present.
    pub title_name: Option<String>,
    /// Publisher string, if present.
    pub publisher: Option<String>,
}

/// One file extent in a synthesized virtual Nintendo `RomFS` image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirtualRomFsExtent {
    /// Virtual byte offset inside the synthesized `RomFS` data region
    /// (absolute offset from byte 0 of the virtual `RomFS` image).
    pub virt_offset: u64,
    /// Uncompressed file size in bytes.
    pub size: u64,
    /// Absolute byte offset of the stored extent inside the backing `.nup`.
    pub extent_offset: u64,
    /// Stored (compressed or raw) byte length inside the backing `.nup`.
    pub extent_size: u64,
    /// Compression codec for this file's backing extent.
    pub codec: NupCodec,
    /// SHA-256 hash of the uncompressed file bytes (all zeros if unavailable).
    pub sha256: [u8; 32],
}

/// Synthesized virtual Nintendo `RomFS` layout backed on demand by a `.nup`.
///
/// The `RomFS` header and hash/metadata tables live in [`Self::header_and_tables`]
/// (a few KB to a few MB even for 300k+ files), while multi-GB file payloads
/// stay untouched in the `.nup` and are served on demand via [`Self::extents`].
#[derive(Debug, Clone)]
pub struct VirtualRomFsLayout {
    /// Complete `RomFS` header (`0x50` bytes) + dir/file hash & metadata tables,
    /// padded up to [`Self::data_offset`].
    pub header_and_tables: Vec<u8>,
    /// Byte offset where the virtual file-data region begins (16-byte aligned).
    pub data_offset: u64,
    /// Total virtual `RomFS` size in bytes (`IStorage::GetSize`).
    pub total_size: u64,
    /// Sorted, non-overlapping file data extents (`virt_offset >= data_offset`).
    pub extents: Vec<VirtualRomFsExtent>,
}

/// Parsed `.nup` container metadata (superblock + TOC + string pool).
#[derive(Debug, Clone)]
pub struct Nup {
    superblock: NupSuperblock,
    packages: Vec<NupPackage>,
    dirs: Vec<NupDir>,
    files: Vec<NupFile>,
    children: Vec<u32>,
    string_pool: Vec<u8>,
    /// Actual container length, which bounds every stored extent.
    container_len: u64,
}

impl Nup {
    /// Parses the superblock and Table of Contents from a memory-mapped or
    /// in-memory `.nup` byte slice without reading file payloads.
    ///
    /// # Errors
    ///
    /// Returns [`NupError`] if the magic, header, or TOC tables are invalid or
    /// out of bounds.
    #[allow(clippy::too_many_lines)]
    pub fn read(data: &[u8]) -> Result<Self, NupError> {
        if data.len() < NUP_SUPERBLOCK_SIZE {
            return Err(NupError::Truncated);
        }
        if &data[0..4] != NUP_MAGIC {
            return Err(NupError::BadMagic);
        }

        let header_size = read_u16(data, 0x04).ok_or(NupError::Truncated)?;
        let header_version = read_u16(data, 0x06).ok_or(NupError::Truncated)?;
        let toc_offset = read_u64(data, 0x08).ok_or(NupError::Truncated)?;
        let toc_size = read_u64(data, 0x10).ok_or(NupError::Truncated)?;
        let toc_sha256: [u8; 32] = data
            .get(0x18..0x38)
            .and_then(|s| s.try_into().ok())
            .ok_or(NupError::Truncated)?;
        let blob_offset = read_u64(data, 0x38).ok_or(NupError::Truncated)?;
        let file_size = read_u64(data, 0x40).ok_or(NupError::Truncated)?;
        let sb_package_count = read_u32(data, 0x48).ok_or(NupError::Truncated)?;
        let flags = read_u32(data, 0x4C).ok_or(NupError::Truncated)?;
        let uuid: [u8; 16] = data
            .get(0x50..0x60)
            .and_then(|s| s.try_into().ok())
            .ok_or(NupError::Truncated)?;

        let superblock = NupSuperblock {
            header_size,
            header_version,
            toc_offset,
            toc_size,
            toc_sha256,
            blob_offset,
            file_size,
            package_count: sb_package_count,
            flags,
            uuid,
        };

        let toc_start = usize::try_from(toc_offset).map_err(|_| NupError::Truncated)?;
        let toc_len = usize::try_from(toc_size).map_err(|_| NupError::Truncated)?;
        let toc_end = toc_start.checked_add(toc_len).ok_or(NupError::Truncated)?;
        let toc = data.get(toc_start..toc_end).ok_or(NupError::Truncated)?;

        if toc.len() < NUP_TOC_HEADER_SIZE {
            return Err(NupError::Truncated);
        }
        if &toc[0..4] != NUP_TOC_MAGIC {
            return Err(NupError::BadToc("bad TOC magic"));
        }

        let pkg_count = usize::try_from(read_u32(toc, 0x04).ok_or(NupError::Truncated)?)
            .map_err(|_| NupError::BadToc("package count overflow"))?;
        let dir_count = usize::try_from(read_u64(toc, 0x08).ok_or(NupError::Truncated)?)
            .map_err(|_| NupError::BadToc("dir count overflow"))?;
        let file_count = usize::try_from(read_u64(toc, 0x10).ok_or(NupError::Truncated)?)
            .map_err(|_| NupError::BadToc("file count overflow"))?;
        let str_pool_off = usize::try_from(read_u64(toc, 0x18).ok_or(NupError::Truncated)?)
            .map_err(|_| NupError::BadToc("string pool offset overflow"))?;
        let str_pool_size = usize::try_from(read_u64(toc, 0x20).ok_or(NupError::Truncated)?)
            .map_err(|_| NupError::BadToc("string pool size overflow"))?;

        let str_pool_end = str_pool_off
            .checked_add(str_pool_size)
            .ok_or(NupError::BadToc("string pool range overflow"))?;
        let string_pool = toc
            .get(str_pool_off..str_pool_end)
            .ok_or(NupError::Truncated)?
            .to_vec();

        let pkgs_start = NUP_TOC_HEADER_SIZE;
        let pkgs_bytes = pkg_count
            .checked_mul(NUP_PACKAGE_SIZE)
            .ok_or(NupError::BadToc("packages byte size overflow"))?;
        let dirs_start = pkgs_start
            .checked_add(pkgs_bytes)
            .ok_or(NupError::BadToc("dirs offset overflow"))?;
        let dirs_bytes = dir_count
            .checked_mul(NUP_DIR_SIZE)
            .ok_or(NupError::BadToc("dirs byte size overflow"))?;
        let files_start = dirs_start
            .checked_add(dirs_bytes)
            .ok_or(NupError::BadToc("files offset overflow"))?;
        let files_bytes = file_count
            .checked_mul(NUP_FILE_SIZE)
            .ok_or(NupError::BadToc("files byte size overflow"))?;
        let children_start = files_start
            .checked_add(files_bytes)
            .ok_or(NupError::BadToc("children offset overflow"))?;

        if children_start > str_pool_off {
            return Err(NupError::BadToc("TOC arrays overlap string pool"));
        }

        let mut packages = Vec::with_capacity(pkg_count);
        for i in 0..pkg_count {
            let off = pkgs_start + i * NUP_PACKAGE_SIZE;
            let rec = toc
                .get(off..off + NUP_PACKAGE_SIZE)
                .ok_or(NupError::Truncated)?;
            packages.push(NupPackage {
                title_id: read_u64(rec, 0x00).ok_or(NupError::Truncated)?,
                root_dir: read_u32(rec, 0x08).ok_or(NupError::Truncated)?,
                exefs_dir: read_u32(rec, 0x0C).ok_or(NupError::Truncated)?,
                romfs_dir: read_u32(rec, 0x10).ok_or(NupError::Truncated)?,
                version: read_u32(rec, 0x14).ok_or(NupError::Truncated)?,
                kind: NupPackageKind::from_raw(rec[0x18]),
                flags: rec[0x19],
                meta_offset: read_u64(rec, 0x20).ok_or(NupError::Truncated)?,
                meta_size: read_u32(rec, 0x28).ok_or(NupError::Truncated)?,
            });
        }

        let mut dirs = Vec::with_capacity(dir_count);
        let mut max_child_end = 0usize;
        for i in 0..dir_count {
            let off = dirs_start + i * NUP_DIR_SIZE;
            let rec = toc
                .get(off..off + NUP_DIR_SIZE)
                .ok_or(NupError::Truncated)?;
            let first_child = read_u32(rec, 0x08).ok_or(NupError::Truncated)?;
            let child_count = read_u32(rec, 0x0C).ok_or(NupError::Truncated)?;
            let child_end = (first_child as usize)
                .checked_add(child_count as usize)
                .ok_or(NupError::BadToc("child range overflow"))?;
            if child_end > max_child_end {
                max_child_end = child_end;
            }
            dirs.push(NupDir {
                name_off: read_u32(rec, 0x00).ok_or(NupError::Truncated)?,
                name_len: read_u32(rec, 0x04).ok_or(NupError::Truncated)?,
                first_child,
                child_count,
            });
        }

        let mut files = Vec::with_capacity(file_count);
        for i in 0..file_count {
            let off = files_start + i * NUP_FILE_SIZE;
            let rec = toc
                .get(off..off + NUP_FILE_SIZE)
                .ok_or(NupError::Truncated)?;
            let hash: [u8; 32] = rec
                .get(0x20..0x40)
                .and_then(|s| s.try_into().ok())
                .ok_or(NupError::Truncated)?;
            files.push(NupFile {
                name_off: read_u32(rec, 0x00).ok_or(NupError::Truncated)?,
                name_len: read_u32(rec, 0x04).ok_or(NupError::Truncated)?,
                size: read_u64(rec, 0x08).ok_or(NupError::Truncated)?,
                extent_offset: read_u64(rec, 0x10).ok_or(NupError::Truncated)?,
                extent_size: read_u64(rec, 0x18).ok_or(NupError::Truncated)?,
                sha256: hash,
                raw_codec: rec[0x40],
                codec_flags: rec[0x41],
            });
        }

        let children_region_bytes = str_pool_off - children_start;
        let child_slots = children_region_bytes / 4;
        if max_child_end > child_slots {
            return Err(NupError::BadToc(
                "directory child range exceeds children table",
            ));
        }

        let mut children = Vec::with_capacity(child_slots);
        for i in 0..child_slots {
            let word = read_u32(toc, children_start + i * 4).ok_or(NupError::Truncated)?;
            children.push(word);
        }

        Ok(Self {
            superblock,
            packages,
            dirs,
            files,
            children,
            string_pool,
            container_len: data.len() as u64,
        })
    }

    /// Verifies the TOC region's SHA-256 digest against the superblock.
    #[must_use]
    pub fn verify_toc_hash(&self, data: &[u8]) -> bool {
        let Ok(start) = usize::try_from(self.superblock.toc_offset) else {
            return false;
        };
        let Ok(len) = usize::try_from(self.superblock.toc_size) else {
            return false;
        };
        let Some(end) = start.checked_add(len) else {
            return false;
        };
        data.get(start..end)
            .is_some_and(|toc| sha256(toc) == self.superblock.toc_sha256)
    }

    /// Superblock metadata.
    #[must_use]
    pub const fn superblock(&self) -> &NupSuperblock {
        &self.superblock
    }

    /// All packages in the container.
    #[must_use]
    pub fn packages(&self) -> &[NupPackage] {
        &self.packages
    }

    /// All directory records in the TOC.
    #[must_use]
    pub fn dirs(&self) -> &[NupDir] {
        &self.dirs
    }

    /// All file records in the TOC.
    #[must_use]
    pub fn files(&self) -> &[NupFile] {
        &self.files
    }

    /// Flat child node ID array.
    #[must_use]
    pub fn children(&self) -> &[u32] {
        &self.children
    }

    /// Returns the UTF-8 string slice from the TOC string pool.
    #[must_use]
    pub fn string_at(&self, off: u32, len: u32) -> Option<&str> {
        let start = off as usize;
        let end = start.checked_add(len as usize)?;
        std::str::from_utf8(self.string_pool.get(start..end)?).ok()
    }

    /// Returns the name of directory `dir_idx`.
    #[must_use]
    pub fn dir_name(&self, dir_idx: usize) -> Option<&str> {
        let d = self.dirs.get(dir_idx)?;
        self.string_at(d.name_off, d.name_len)
    }

    /// Returns the name of file `file_idx`.
    #[must_use]
    pub fn file_name(&self, file_idx: usize) -> Option<&str> {
        let f = self.files.get(file_idx)?;
        self.string_at(f.name_off, f.name_len)
    }

    /// Resolves all child nodes of `dir_idx` into [`NupChild::Dir`] / [`NupChild::File`].
    #[must_use]
    pub fn dir_children(&self, dir_idx: usize) -> Vec<NupChild> {
        let Some(dir) = self.dirs.get(dir_idx) else {
            return Vec::new();
        };
        let start = dir.first_child as usize;
        let end = start.saturating_add(dir.child_count as usize);
        let Some(slice) = self.children.get(start..end) else {
            return Vec::new();
        };
        let dir_count = self.dirs.len();
        let mut out = Vec::with_capacity(slice.len());
        for &node_id in slice {
            let id = node_id as usize;
            if id < dir_count {
                out.push(NupChild::Dir(id));
            } else {
                let fidx = id - dir_count;
                if fidx < self.files.len() {
                    out.push(NupChild::File(fidx));
                }
            }
        }
        out
    }

    /// Selects the primary runnable package in the container: the
    /// highest-version `Update` carrying an `ExeFS` for the first `Base`
    /// package's title (for any title if there is no `Base`), else that `Base`
    /// package, else the first package.
    #[must_use]
    pub fn select_primary_package(&self) -> Option<(usize, &NupPackage)> {
        let packages = || self.packages.iter().enumerate();
        let base = packages().find(|(_, p)| p.kind == NupPackageKind::Base);
        packages()
            .filter(|(_, p)| p.kind == NupPackageKind::Update && p.exefs_dir != NUP_NO_DIR)
            .filter(|(_, p)| base.is_none_or(|(_, b)| b.application_id() == p.application_id()))
            .max_by_key(|(_, p)| p.version)
            .or_else(|| base.filter(|(_, b)| b.exefs_dir != NUP_NO_DIR))
            .or_else(|| {
                packages()
                    .find(|(_, p)| p.kind != NupPackageKind::Update && p.exefs_dir != NUP_NO_DIR)
            })
            .or_else(|| packages().next())
    }

    /// Packages of the title [`Self::select_primary_package`] runs.
    fn primary_title_packages(&self) -> impl Iterator<Item = &NupPackage> {
        let application_id = self
            .select_primary_package()
            .map(|(_, p)| p.application_id());
        self.packages
            .iter()
            .filter(move |p| Some(p.application_id()) == application_id)
    }

    /// Parses the TLV metadata block of a single package.
    #[must_use]
    #[allow(clippy::unused_self)]
    pub fn package_metadata(&self, data: &[u8], pkg: &NupPackage) -> NupMeta {
        let mut meta = NupMeta::default();
        if pkg.meta_offset == 0 || pkg.meta_size == 0 {
            return meta;
        }
        let Ok(start) = usize::try_from(pkg.meta_offset) else {
            return meta;
        };
        let Some(end) = start.checked_add(pkg.meta_size as usize) else {
            return meta;
        };
        let Some(block) = data.get(start..end) else {
            return meta;
        };
        let mut pos = 0usize;
        while pos + 8 <= block.len() {
            let Some(tag) = read_u16(block, pos) else {
                break;
            };
            let Some(size) = read_u32(block, pos + 4) else {
                break;
            };
            let payload_start = pos + 8;
            let Some(payload_end) = payload_start.checked_add(size as usize) else {
                break;
            };
            let Some(payload) = block.get(payload_start..payload_end) else {
                break;
            };
            match tag {
                TLV_NPDM => meta.npdm = Some(payload.to_vec()),
                TLV_NACP => meta.nacp = Some(payload.to_vec()),
                TLV_ICON => meta.icon = Some(payload.to_vec()),
                TLV_DISPLAY_VERSION => {
                    if let Ok(s) = std::str::from_utf8(payload) {
                        meta.display_version = Some(s.trim_end_matches('\0').to_owned());
                    }
                }
                TLV_TITLE_NAME => {
                    if let Ok(s) = std::str::from_utf8(payload) {
                        meta.title_name = Some(s.trim_end_matches('\0').to_owned());
                    }
                }
                TLV_PUBLISHER => {
                    if let Ok(s) = std::str::from_utf8(payload) {
                        meta.publisher = Some(s.trim_end_matches('\0').to_owned());
                    }
                }
                _ => {}
            }
            pos = payload_end;
        }
        meta
    }

    /// Merges base-package metadata (title name, icon, publisher, NACP) with
    /// any overrides from the selected primary package (e.g. updated NPDM /
    /// display version / NACP).
    #[must_use]
    pub fn merged_metadata(&self, data: &[u8]) -> NupMeta {
        let mut out = NupMeta::default();
        let base_pkg = self
            .primary_title_packages()
            .find(|p| p.kind == NupPackageKind::Base)
            .or_else(|| self.primary_title_packages().next());
        if let Some(base) = base_pkg {
            out = self.package_metadata(data, base);
        }
        if let Some((_, primary)) = self.select_primary_package() {
            let overlay = self.package_metadata(data, primary);
            if overlay.npdm.is_some() {
                out.npdm = overlay.npdm;
            }
            if overlay.nacp.is_some() {
                out.nacp = overlay.nacp;
            }
            if overlay.icon.is_some() {
                out.icon = overlay.icon;
            }
            if overlay.display_version.is_some() {
                out.display_version = overlay.display_version;
            }
            if overlay.title_name.is_some() {
                out.title_name = overlay.title_name;
            }
            if overlay.publisher.is_some() {
                out.publisher = overlay.publisher;
            }
        }
        out
    }

    /// Checks that `file`'s stored extent lies inside the container and returns
    /// its codec. Empty files store no extent.
    fn checked_codec(&self, file: &NupFile) -> Result<NupCodec, NupError> {
        if file.size == 0 {
            return Ok(NupCodec::Raw);
        }
        let in_container = file
            .extent_offset
            .checked_add(file.extent_size)
            .is_some_and(|end| end <= self.container_len);
        let codec = file.codec()?;
        if !in_container || (codec == NupCodec::Raw && file.size > file.extent_size) {
            return Err(NupError::Truncated);
        }
        Ok(codec)
    }

    /// Reads and decompresses file `file_idx` from the container bytes `data`.
    ///
    /// # Errors
    ///
    /// Returns [`NupError`] if the file index or extent is out of bounds, its
    /// codec is unknown, or decompression fails.
    pub fn read_file(&self, data: &[u8], file_idx: usize) -> Result<Vec<u8>, NupError> {
        let file = self.files.get(file_idx).ok_or(NupError::NotFound)?;
        read_nup_extent(
            data,
            file.extent_offset,
            file.extent_size,
            file.size,
            self.checked_codec(file)?,
        )
    }

    /// Reads every direct file inside `pkg.exefs_dir` as `(name, bytes)`.
    ///
    /// # Errors
    ///
    /// Returns [`NupError`] if `pkg` has no `ExeFS` directory or reading any
    /// `ExeFS` entry fails.
    pub fn read_exefs_entries(
        &self,
        data: &[u8],
        pkg: &NupPackage,
    ) -> Result<Vec<(String, Vec<u8>)>, NupError> {
        if pkg.exefs_dir == NUP_NO_DIR {
            return Err(NupError::NotFound);
        }
        let dir_idx = pkg.exefs_dir as usize;
        if dir_idx >= self.dirs.len() {
            return Err(NupError::BadToc("exefs_dir out of range"));
        }
        let mut out = Vec::new();
        for child in self.dir_children(dir_idx) {
            if let NupChild::File(fidx) = child {
                let name = self
                    .file_name(fidx)
                    .ok_or(NupError::BadToc("invalid exefs file name"))?
                    .to_owned();
                let bytes = self.read_file(data, fidx)?;
                out.push((name, bytes));
            }
        }
        Ok(out)
    }

    /// Returns the base application title ID (the primary title's `Base` package
    /// if present, otherwise the primary package's `title_id`).
    #[must_use]
    pub fn application_title_id(&self) -> Option<u64> {
        self.primary_title_packages()
            .find(|p| p.kind == NupPackageKind::Base)
            .map(|p| p.title_id)
            .or_else(|| self.select_primary_package().map(|(_, p)| p.title_id))
    }

    /// Reads merged `ExeFS` entries from the highest-version `Update` carrying
    /// an `ExeFS` (or `Base` if no update has one), injecting `main.npdm` from
    /// merged TLV metadata if absent from the `ExeFS` directory.
    ///
    /// # Errors
    ///
    /// Returns [`NupError`] if no package has an `ExeFS` or reading fails.
    pub fn read_merged_exefs_entries(
        &self,
        data: &[u8],
    ) -> Result<Vec<(String, Vec<u8>)>, NupError> {
        let (_, primary) = self.select_primary_package().ok_or(NupError::NotFound)?;
        let mut entries = self.read_exefs_entries(data, primary)?;
        if !entries.iter().any(|(name, _)| name == "main.npdm") {
            if let Some(npdm) = self.merged_metadata(data).npdm {
                entries.push(("main.npdm".to_owned(), npdm));
            }
        }
        Ok(entries)
    }

    /// Builds a virtual `RomFS` layout merging the primary title's `Base` and
    /// highest-version `Update` `RomFS` trees (update files override base files
    /// at matching paths). A standalone update replaces the base tree, so files
    /// it removed stay removed.
    ///
    /// Returns `Ok(None)` if no package contains a `RomFS` directory.
    ///
    /// # Errors
    ///
    /// Returns [`NupError`] if any `RomFS` directory reference is malformed, or
    /// a file's extent is out of bounds or uses an unknown codec.
    pub fn build_merged_virtual_romfs_layout(
        &self,
    ) -> Result<Option<VirtualRomFsLayout>, NupError> {
        let update = self
            .primary_title_packages()
            .filter(|p| p.kind == NupPackageKind::Update && p.romfs_dir != NUP_NO_DIR)
            .max_by_key(|p| p.version);
        let base_dir = self
            .primary_title_packages()
            .find(|p| p.kind == NupPackageKind::Base && p.romfs_dir != NUP_NO_DIR)
            .filter(|_| !update.is_some_and(NupPackage::is_standalone))
            .map(|p| p.romfs_dir);
        let mut roots = Vec::new();
        if let Some(d) = base_dir {
            roots.push(d);
        }
        if let Some(d) = update.map(|p| p.romfs_dir) {
            if !roots.contains(&d) {
                roots.push(d);
            }
        }
        if roots.is_empty() {
            if let Some((_, p)) = self.select_primary_package() {
                if p.romfs_dir != NUP_NO_DIR {
                    roots.push(p.romfs_dir);
                }
            }
        }
        if roots.is_empty() {
            return Ok(None);
        }
        if roots.len() == 1 {
            return self.build_virtual_romfs_layout(roots[0]).map(Some);
        }
        self.build_overlay_virtual_romfs_layout(&roots).map(Some)
    }

    /// Synthesizes a valid Nintendo Switch / Switch 2 `RomFS` layout by
    /// overlaying multiple `romfs_dir` roots in order (later roots override
    /// earlier files at the same path).
    #[allow(clippy::too_many_lines)]
    fn build_overlay_virtual_romfs_layout(
        &self,
        romfs_dirs: &[u32],
    ) -> Result<VirtualRomFsLayout, NupError> {
        use std::collections::BTreeMap;

        const ROMFS_HEADER_SIZE: usize = 0x50;
        const DIR_ENTRY_FIXED: usize = 0x18;
        const FILE_ENTRY_FIXED: usize = 0x20;
        const NONE: u32 = u32::MAX;

        #[derive(Default)]
        struct MergedDir {
            subdirs: BTreeMap<String, usize>,
            files: BTreeMap<String, usize>,
        }
        struct PendingDir {
            m_idx: usize,
            parent_off: u32,
            meta_off: u32,
            name: Vec<u8>,
            sibling_off: u32,
            first_child_dir_off: u32,
            first_child_file_off: u32,
            hash_next_off: u32,
        }
        struct PendingFile {
            parent_off: u32,
            meta_off: u32,
            name: Vec<u8>,
            sibling_off: u32,
            hash_next_off: u32,
            data_rel_off: u64,
            size: u64,
            extent_offset: u64,
            extent_size: u64,
            codec: NupCodec,
            sha256: [u8; 32],
        }

        let mut merged_dirs = vec![MergedDir::default()];
        for &root in romfs_dirs {
            let root_idx = root as usize;
            if root_idx >= self.dirs.len() {
                return Err(NupError::BadToc("romfs_dir out of range"));
            }
            let mut visited = vec![false; self.dirs.len()];
            visited[root_idx] = true;
            let mut stack = vec![(root_idx, 0usize)];
            while let Some((nup_dir, m_idx)) = stack.pop() {
                for child in self.dir_children(nup_dir) {
                    match child {
                        NupChild::Dir(cd) => {
                            visit_dir(&mut visited, cd)?;
                            let name = self
                                .dir_name(cd)
                                .ok_or(NupError::BadToc("invalid romfs dir name"))?
                                .to_owned();
                            let next_m =
                                if let Some(&existing) = merged_dirs[m_idx].subdirs.get(&name) {
                                    existing
                                } else {
                                    let new_m = merged_dirs.len();
                                    merged_dirs.push(MergedDir::default());
                                    merged_dirs[m_idx].subdirs.insert(name, new_m);
                                    new_m
                                };
                            stack.push((cd, next_m));
                        }
                        NupChild::File(cf) => {
                            let name = self
                                .file_name(cf)
                                .ok_or(NupError::BadToc("invalid romfs file name"))?
                                .to_owned();
                            merged_dirs[m_idx].files.insert(name, cf);
                        }
                    }
                }
            }
        }

        let mut pdirs = vec![PendingDir {
            m_idx: 0,
            parent_off: 0,
            meta_off: 0,
            name: Vec::new(),
            sibling_off: NONE,
            first_child_dir_off: NONE,
            first_child_file_off: NONE,
            hash_next_off: NONE,
        }];
        let mut pfiles: Vec<PendingFile> = Vec::new();
        let mut dir_table_len = u32::try_from(DIR_ENTRY_FIXED).unwrap_or(u32::MAX);
        let mut file_table_len = 0u32;
        let mut data_cursor = 0u64;

        let mut cursor = 0usize;
        while cursor < pdirs.len() {
            let m_idx = pdirs[cursor].m_idx;
            let cur_meta_off = pdirs[cursor].meta_off;
            let mut prev_dir_idx: Option<usize> = None;
            let mut first_dir_off = NONE;
            let mut prev_file_idx: Option<usize> = None;
            let mut first_file_off = NONE;

            let subdirs: Vec<(String, usize)> = merged_dirs[m_idx]
                .subdirs
                .iter()
                .map(|(k, &v)| (k.clone(), v))
                .collect();
            for (name, child_m) in subdirs {
                let name_bytes = name.into_bytes();
                let entry_off = dir_table_len;
                let padded_name = (name_bytes.len() + 3) & !3;
                let entry_sz = u32::try_from(DIR_ENTRY_FIXED + padded_name)
                    .map_err(|_| NupError::BadToc("romfs dir entry too large"))?;
                dir_table_len = dir_table_len
                    .checked_add(entry_sz)
                    .ok_or(NupError::BadToc("romfs dir table overflow"))?;
                let new_idx = pdirs.len();
                if let Some(prev) = prev_dir_idx {
                    pdirs[prev].sibling_off = entry_off;
                } else {
                    first_dir_off = entry_off;
                }
                prev_dir_idx = Some(new_idx);
                pdirs.push(PendingDir {
                    m_idx: child_m,
                    parent_off: cur_meta_off,
                    meta_off: entry_off,
                    name: name_bytes,
                    sibling_off: NONE,
                    first_child_dir_off: NONE,
                    first_child_file_off: NONE,
                    hash_next_off: NONE,
                });
            }

            for (name, &fidx) in &merged_dirs[m_idx].files {
                let f = self
                    .files
                    .get(fidx)
                    .ok_or(NupError::BadToc("romfs file index out of range"))?;
                let codec = self.checked_codec(f)?;
                let name_bytes = name.as_bytes().to_vec();
                let entry_off = file_table_len;
                let padded_name = (name_bytes.len() + 3) & !3;
                let entry_sz = u32::try_from(FILE_ENTRY_FIXED + padded_name)
                    .map_err(|_| NupError::BadToc("romfs file entry too large"))?;
                file_table_len = file_table_len
                    .checked_add(entry_sz)
                    .ok_or(NupError::BadToc("romfs file table overflow"))?;
                let data_rel_off = data_cursor;
                data_cursor = data_cursor
                    .checked_add((f.size.saturating_add(15)) & !15)
                    .ok_or(NupError::BadToc("romfs data size overflow"))?;
                let new_idx = pfiles.len();
                if let Some(prev) = prev_file_idx {
                    pfiles[prev].sibling_off = entry_off;
                } else {
                    first_file_off = entry_off;
                }
                prev_file_idx = Some(new_idx);
                pfiles.push(PendingFile {
                    parent_off: cur_meta_off,
                    meta_off: entry_off,
                    name: name_bytes,
                    sibling_off: NONE,
                    hash_next_off: NONE,
                    data_rel_off,
                    size: f.size,
                    extent_offset: f.extent_offset,
                    extent_size: f.extent_size,
                    codec,
                    sha256: f.sha256,
                });
            }

            pdirs[cursor].first_child_dir_off = first_dir_off;
            pdirs[cursor].first_child_file_off = first_file_off;
            cursor += 1;
        }

        let dir_bucket_count = romfs_hash_table_size(pdirs.len());
        let file_bucket_count = romfs_hash_table_size(pfiles.len());
        let mut dir_hash_buckets = vec![NONE; dir_bucket_count];
        let mut file_hash_buckets = vec![NONE; file_bucket_count];
        for d in &mut pdirs {
            let h = (romfs_calc_hash(d.parent_off, &d.name) as usize) % dir_bucket_count;
            d.hash_next_off = dir_hash_buckets[h];
            dir_hash_buckets[h] = d.meta_off;
        }
        for f in &mut pfiles {
            let h = (romfs_calc_hash(f.parent_off, &f.name) as usize) % file_bucket_count;
            f.hash_next_off = file_hash_buckets[h];
            file_hash_buckets[h] = f.meta_off;
        }

        let dir_hash_off = ROMFS_HEADER_SIZE as u64;
        let dir_hash_size = (dir_bucket_count as u64) * 4;
        let dir_meta_off = dir_hash_off + dir_hash_size;
        let dir_meta_size = u64::from(dir_table_len);
        let file_hash_off = dir_meta_off + dir_meta_size;
        let file_hash_size = (file_bucket_count as u64) * 4;
        let file_meta_off = file_hash_off + file_hash_size;
        let file_meta_size = u64::from(file_table_len);
        let raw_end = file_meta_off + file_meta_size;
        let data_offset = (raw_end + 15) & !15;
        let total_size = data_offset
            .checked_add(data_cursor)
            .ok_or(NupError::BadToc("romfs total size overflow"))?;
        let header_cap = usize::try_from(data_offset)
            .map_err(|_| NupError::BadToc("romfs metadata too large"))?;
        let mut buf = Vec::with_capacity(header_cap);
        buf.extend_from_slice(&(ROMFS_HEADER_SIZE as u64).to_le_bytes());
        buf.extend_from_slice(&dir_hash_off.to_le_bytes());
        buf.extend_from_slice(&dir_hash_size.to_le_bytes());
        buf.extend_from_slice(&dir_meta_off.to_le_bytes());
        buf.extend_from_slice(&dir_meta_size.to_le_bytes());
        buf.extend_from_slice(&file_hash_off.to_le_bytes());
        buf.extend_from_slice(&file_hash_size.to_le_bytes());
        buf.extend_from_slice(&file_meta_off.to_le_bytes());
        buf.extend_from_slice(&file_meta_size.to_le_bytes());
        buf.extend_from_slice(&data_offset.to_le_bytes());
        for b in &dir_hash_buckets {
            buf.extend_from_slice(&b.to_le_bytes());
        }
        for d in &pdirs {
            buf.extend_from_slice(&d.parent_off.to_le_bytes());
            buf.extend_from_slice(&d.sibling_off.to_le_bytes());
            buf.extend_from_slice(&d.first_child_dir_off.to_le_bytes());
            buf.extend_from_slice(&d.first_child_file_off.to_le_bytes());
            buf.extend_from_slice(&d.hash_next_off.to_le_bytes());
            let name_len = u32::try_from(d.name.len()).unwrap_or(0);
            buf.extend_from_slice(&name_len.to_le_bytes());
            buf.extend_from_slice(&d.name);
            while buf.len() % 4 != 0 {
                buf.push(0);
            }
        }
        for b in &file_hash_buckets {
            buf.extend_from_slice(&b.to_le_bytes());
        }
        let mut extents = Vec::with_capacity(pfiles.len());
        for f in &pfiles {
            buf.extend_from_slice(&f.parent_off.to_le_bytes());
            buf.extend_from_slice(&f.sibling_off.to_le_bytes());
            buf.extend_from_slice(&f.data_rel_off.to_le_bytes());
            buf.extend_from_slice(&f.size.to_le_bytes());
            buf.extend_from_slice(&f.hash_next_off.to_le_bytes());
            let name_len = u32::try_from(f.name.len()).unwrap_or(0);
            buf.extend_from_slice(&name_len.to_le_bytes());
            buf.extend_from_slice(&f.name);
            while buf.len() % 4 != 0 {
                buf.push(0);
            }
            if f.size > 0 {
                extents.push(VirtualRomFsExtent {
                    virt_offset: data_offset + f.data_rel_off,
                    size: f.size,
                    extent_offset: f.extent_offset,
                    extent_size: f.extent_size,
                    codec: f.codec,
                    sha256: f.sha256,
                });
            }
        }
        buf.resize(header_cap, 0);
        Ok(VirtualRomFsLayout {
            header_and_tables: buf,
            data_offset,
            total_size,
            extents,
        })
    }

    /// Synthesizes a valid Nintendo Switch / Switch 2 `RomFS` metadata image +
    /// sorted virtual file extent map for `romfs_dir`, allowing multi-GB `.nup`
    /// `RomFS` trees to be mounted on demand with zero extraction.
    ///
    /// # Errors
    ///
    /// Returns [`NupError`] if `romfs_dir` is out of bounds or contains malformed
    /// node references.
    #[allow(clippy::too_many_lines)]
    pub fn build_virtual_romfs_layout(
        &self,
        romfs_dir: u32,
    ) -> Result<VirtualRomFsLayout, NupError> {
        const ROMFS_HEADER_SIZE: usize = 0x50;
        const DIR_ENTRY_FIXED: usize = 0x18;
        const FILE_ENTRY_FIXED: usize = 0x20;
        const NONE: u32 = u32::MAX;

        struct PendingDir {
            nup_dir_idx: usize,
            parent_off: u32,
            meta_off: u32,
            name: Vec<u8>,
            sibling_off: u32,
            first_child_dir_off: u32,
            first_child_file_off: u32,
            hash_next_off: u32,
        }

        struct PendingFile {
            parent_off: u32,
            meta_off: u32,
            name: Vec<u8>,
            sibling_off: u32,
            hash_next_off: u32,
            data_rel_off: u64,
            size: u64,
            extent_offset: u64,
            extent_size: u64,
            codec: NupCodec,
            sha256: [u8; 32],
        }

        if romfs_dir == NUP_NO_DIR {
            return Err(NupError::NotFound);
        }
        let root_nup_dir = romfs_dir as usize;
        if root_nup_dir >= self.dirs.len() {
            return Err(NupError::BadToc("romfs_dir out of range"));
        }

        let mut pdirs: Vec<PendingDir> = Vec::new();
        let mut pfiles: Vec<PendingFile> = Vec::new();
        let mut dir_table_len = 0u32;
        let mut file_table_len = 0u32;
        let mut data_cursor = 0u64;

        // Root directory lives at metadata offset 0 with empty name and parent 0.
        pdirs.push(PendingDir {
            nup_dir_idx: root_nup_dir,
            parent_off: 0,
            meta_off: 0,
            name: Vec::new(),
            sibling_off: NONE,
            first_child_dir_off: NONE,
            first_child_file_off: NONE,
            hash_next_off: NONE,
        });
        dir_table_len = dir_table_len
            .checked_add(u32::try_from(DIR_ENTRY_FIXED).unwrap_or(u32::MAX))
            .ok_or(NupError::BadToc("romfs dir table overflow"))?;

        let mut visited = vec![false; self.dirs.len()];
        visited[root_nup_dir] = true;

        // Breadth-first traversal guarantees bounded stack depth even on deep trees.
        let mut cursor = 0usize;
        while cursor < pdirs.len() {
            let cur_nup_dir = pdirs[cursor].nup_dir_idx;
            let cur_meta_off = pdirs[cursor].meta_off;
            let children = self.dir_children(cur_nup_dir);

            let mut prev_dir_idx: Option<usize> = None;
            let mut first_dir_off = NONE;
            let mut prev_file_idx: Option<usize> = None;
            let mut first_file_off = NONE;

            for child in children {
                match child {
                    NupChild::Dir(child_nup_dir) => {
                        visit_dir(&mut visited, child_nup_dir)?;
                        let name_bytes = self
                            .dir_name(child_nup_dir)
                            .ok_or(NupError::BadToc("invalid romfs dir name"))?
                            .as_bytes()
                            .to_vec();
                        let entry_off = dir_table_len;
                        let padded_name = (name_bytes.len() + 3) & !3;
                        let entry_sz = u32::try_from(DIR_ENTRY_FIXED + padded_name)
                            .map_err(|_| NupError::BadToc("romfs dir entry too large"))?;
                        dir_table_len = dir_table_len
                            .checked_add(entry_sz)
                            .ok_or(NupError::BadToc("romfs dir table overflow"))?;

                        let new_idx = pdirs.len();
                        if let Some(prev) = prev_dir_idx {
                            pdirs[prev].sibling_off = entry_off;
                        } else {
                            first_dir_off = entry_off;
                        }
                        prev_dir_idx = Some(new_idx);

                        pdirs.push(PendingDir {
                            nup_dir_idx: child_nup_dir,
                            parent_off: cur_meta_off,
                            meta_off: entry_off,
                            name: name_bytes,
                            sibling_off: NONE,
                            first_child_dir_off: NONE,
                            first_child_file_off: NONE,
                            hash_next_off: NONE,
                        });
                    }
                    NupChild::File(child_file_idx) => {
                        let f = self
                            .files
                            .get(child_file_idx)
                            .ok_or(NupError::BadToc("romfs file index out of range"))?;
                        let codec = self.checked_codec(f)?;
                        let name_bytes = self
                            .file_name(child_file_idx)
                            .ok_or(NupError::BadToc("invalid romfs file name"))?
                            .as_bytes()
                            .to_vec();
                        let entry_off = file_table_len;
                        let padded_name = (name_bytes.len() + 3) & !3;
                        let entry_sz = u32::try_from(FILE_ENTRY_FIXED + padded_name)
                            .map_err(|_| NupError::BadToc("romfs file entry too large"))?;
                        file_table_len = file_table_len
                            .checked_add(entry_sz)
                            .ok_or(NupError::BadToc("romfs file table overflow"))?;

                        let data_rel_off = data_cursor;
                        data_cursor = data_cursor
                            .checked_add((f.size.saturating_add(15)) & !15)
                            .ok_or(NupError::BadToc("romfs data size overflow"))?;

                        let new_idx = pfiles.len();
                        if let Some(prev) = prev_file_idx {
                            pfiles[prev].sibling_off = entry_off;
                        } else {
                            first_file_off = entry_off;
                        }
                        prev_file_idx = Some(new_idx);

                        pfiles.push(PendingFile {
                            parent_off: cur_meta_off,
                            meta_off: entry_off,
                            name: name_bytes,
                            sibling_off: NONE,
                            hash_next_off: NONE,
                            data_rel_off,
                            size: f.size,
                            extent_offset: f.extent_offset,
                            extent_size: f.extent_size,
                            codec,
                            sha256: f.sha256,
                        });
                    }
                }
            }

            pdirs[cursor].first_child_dir_off = first_dir_off;
            pdirs[cursor].first_child_file_off = first_file_off;
            cursor += 1;
        }

        // Build Nintendo RomFS directory and file hash tables.
        let dir_bucket_count = romfs_hash_table_size(pdirs.len());
        let file_bucket_count = romfs_hash_table_size(pfiles.len());
        let mut dir_hash_buckets = vec![NONE; dir_bucket_count];
        let mut file_hash_buckets = vec![NONE; file_bucket_count];

        for d in &mut pdirs {
            let h = (romfs_calc_hash(d.parent_off, &d.name) as usize) % dir_bucket_count;
            d.hash_next_off = dir_hash_buckets[h];
            dir_hash_buckets[h] = d.meta_off;
        }
        for f in &mut pfiles {
            let h = (romfs_calc_hash(f.parent_off, &f.name) as usize) % file_bucket_count;
            f.hash_next_off = file_hash_buckets[h];
            file_hash_buckets[h] = f.meta_off;
        }

        // Compute table offsets inside the RomFS header region.
        let dir_hash_off = ROMFS_HEADER_SIZE as u64;
        let dir_hash_size = (dir_bucket_count as u64) * 4;
        let dir_meta_off = dir_hash_off + dir_hash_size;
        let dir_meta_size = u64::from(dir_table_len);
        let file_hash_off = dir_meta_off + dir_meta_size;
        let file_hash_size = (file_bucket_count as u64) * 4;
        let file_meta_off = file_hash_off + file_hash_size;
        let file_meta_size = u64::from(file_table_len);
        let raw_end = file_meta_off + file_meta_size;
        let data_offset = (raw_end + 15) & !15;
        let total_size = data_offset
            .checked_add(data_cursor)
            .ok_or(NupError::BadToc("romfs total size overflow"))?;

        let header_cap = usize::try_from(data_offset)
            .map_err(|_| NupError::BadToc("romfs metadata too large"))?;
        let mut buf = Vec::with_capacity(header_cap);

        // 0x50-byte RomFS header.
        buf.extend_from_slice(&(ROMFS_HEADER_SIZE as u64).to_le_bytes());
        buf.extend_from_slice(&dir_hash_off.to_le_bytes());
        buf.extend_from_slice(&dir_hash_size.to_le_bytes());
        buf.extend_from_slice(&dir_meta_off.to_le_bytes());
        buf.extend_from_slice(&dir_meta_size.to_le_bytes());
        buf.extend_from_slice(&file_hash_off.to_le_bytes());
        buf.extend_from_slice(&file_hash_size.to_le_bytes());
        buf.extend_from_slice(&file_meta_off.to_le_bytes());
        buf.extend_from_slice(&file_meta_size.to_le_bytes());
        buf.extend_from_slice(&data_offset.to_le_bytes());

        // Dir hash table.
        for b in &dir_hash_buckets {
            buf.extend_from_slice(&b.to_le_bytes());
        }
        // Dir metadata table.
        for d in &pdirs {
            buf.extend_from_slice(&d.parent_off.to_le_bytes());
            buf.extend_from_slice(&d.sibling_off.to_le_bytes());
            buf.extend_from_slice(&d.first_child_dir_off.to_le_bytes());
            buf.extend_from_slice(&d.first_child_file_off.to_le_bytes());
            buf.extend_from_slice(&d.hash_next_off.to_le_bytes());
            let name_len = u32::try_from(d.name.len()).unwrap_or(0);
            buf.extend_from_slice(&name_len.to_le_bytes());
            buf.extend_from_slice(&d.name);
            while buf.len() % 4 != 0 {
                buf.push(0);
            }
        }
        // File hash table.
        for b in &file_hash_buckets {
            buf.extend_from_slice(&b.to_le_bytes());
        }
        // File metadata table + sorted virtual extents.
        let mut extents = Vec::with_capacity(pfiles.len());
        for f in &pfiles {
            buf.extend_from_slice(&f.parent_off.to_le_bytes());
            buf.extend_from_slice(&f.sibling_off.to_le_bytes());
            buf.extend_from_slice(&f.data_rel_off.to_le_bytes());
            buf.extend_from_slice(&f.size.to_le_bytes());
            buf.extend_from_slice(&f.hash_next_off.to_le_bytes());
            let name_len = u32::try_from(f.name.len()).unwrap_or(0);
            buf.extend_from_slice(&name_len.to_le_bytes());
            buf.extend_from_slice(&f.name);
            while buf.len() % 4 != 0 {
                buf.push(0);
            }
            if f.size > 0 {
                extents.push(VirtualRomFsExtent {
                    virt_offset: data_offset + f.data_rel_off,
                    size: f.size,
                    extent_offset: f.extent_offset,
                    extent_size: f.extent_size,
                    codec: f.codec,
                    sha256: f.sha256,
                });
            }
        }
        buf.resize(header_cap, 0);

        Ok(VirtualRomFsLayout {
            header_and_tables: buf,
            data_offset,
            total_size,
            extents,
        })
    }
}

/// Marks `dir` as visited during a `RomFS` directory walk. A directory has one
/// parent, so reaching it twice means the table of contents has a cycle.
const fn visit_dir(visited: &mut [bool], dir: usize) -> Result<(), NupError> {
    if std::mem::replace(&mut visited[dir], true) {
        return Err(NupError::BadToc("romfs directory is reachable twice"));
    }
    Ok(())
}

/// Decompresses a Zstd stream into `writer`, which never receives more than the
/// `expected` bytes the stream must yield.
fn copy_zstd_to_writer<R: std::io::Read, W: std::io::Write>(
    source: R,
    expected: u64,
    writer: &mut W,
) -> Result<(), NupError> {
    let mut decoder = zstd::stream::read::Decoder::new(source)
        .map_err(|e| NupError::Decompress(e.to_string()))?
        .take(expected.saturating_add(1));
    let mut chunk = vec![0u8; 1024 * 1024];
    let mut total: u64 = 0;
    loop {
        let n = decoder
            .read(&mut chunk)
            .map_err(|e| NupError::Decompress(e.to_string()))?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(u64::try_from(n).unwrap_or(u64::MAX));
        if total > expected {
            return Err(NupError::Decompress(format!(
                "decompressed stream exceeded expected {expected} bytes"
            )));
        }
        writer
            .write_all(&chunk[..n])
            .map_err(|e| NupError::Decompress(e.to_string()))?;
    }
    if total != expected {
        return Err(NupError::Decompress(format!(
            "expected {expected} bytes, got {total}"
        )));
    }
    Ok(())
}

/// Decompresses an LZ4 block that must yield `uncompressed_size` bytes.
fn decompress_lz4(raw: &[u8], uncompressed_size: u64) -> Result<Vec<u8>, NupError> {
    usize::try_from(uncompressed_size)
        .ok()
        .and_then(|expected| decompress_lz4_block(raw, expected))
        .ok_or_else(|| {
            NupError::Decompress(format!(
                "LZ4 block does not yield {uncompressed_size} bytes"
            ))
        })
}

/// Streams a single stored extent from a `.nup` container into `writer` without
/// materializing multi-gigabyte extents in RAM.
///
/// # Errors
///
/// Returns [`NupError`] if the extent is out of bounds, fails to decompress, or
/// `writer` returns an I/O error.
pub fn copy_nup_extent_to_writer<W: std::io::Write>(
    data: &[u8],
    extent_offset: u64,
    extent_size: u64,
    uncompressed_size: u64,
    codec: NupCodec,
    writer: &mut W,
) -> Result<(), NupError> {
    if uncompressed_size == 0 {
        return Ok(());
    }
    let start = usize::try_from(extent_offset).map_err(|_| NupError::Truncated)?;
    let stored_len = usize::try_from(extent_size).map_err(|_| NupError::Truncated)?;
    let end = start.checked_add(stored_len).ok_or(NupError::Truncated)?;
    let raw = data.get(start..end).ok_or(NupError::Truncated)?;

    match codec {
        NupCodec::Raw => {
            if u64::try_from(raw.len()).unwrap_or(u64::MAX) != uncompressed_size {
                return Err(NupError::Truncated);
            }
            writer
                .write_all(raw)
                .map_err(|e| NupError::Decompress(e.to_string()))
        }
        NupCodec::Zstd => copy_zstd_to_writer(raw, uncompressed_size, writer),
        NupCodec::Lz4Block => writer
            .write_all(&decompress_lz4(raw, uncompressed_size)?)
            .map_err(|e| NupError::Decompress(e.to_string())),
    }
}

/// Streams a single stored `.nup` extent from an arbitrary [`std::io::Read`]
/// source directly into `writer` without memory-mapping or loading the entire
/// container into host RAM.
///
/// # Errors
///
/// Returns [`NupError`] if the stream ends prematurely, fails to decompress,
/// or `writer` returns an I/O error.
pub fn copy_nup_extent_from_reader<R: std::io::Read, W: std::io::Write>(
    reader: R,
    extent_size: u64,
    uncompressed_size: u64,
    codec: NupCodec,
    writer: &mut W,
) -> Result<(), NupError> {
    if uncompressed_size == 0 {
        return Ok(());
    }
    match codec {
        NupCodec::Raw => {
            if extent_size != uncompressed_size {
                return Err(NupError::Truncated);
            }
            let mut limited = reader.take(extent_size);
            let copied = std::io::copy(&mut limited, writer)
                .map_err(|e| NupError::Decompress(e.to_string()))?;
            if copied != uncompressed_size {
                return Err(NupError::Truncated);
            }
            Ok(())
        }
        NupCodec::Zstd => copy_zstd_to_writer(reader.take(extent_size), uncompressed_size, writer),
        NupCodec::Lz4Block => {
            // Grows with the bytes that exist, not with the declared size.
            let mut raw = Vec::new();
            let stored = reader
                .take(extent_size)
                .read_to_end(&mut raw)
                .map_err(|_| NupError::Truncated)?;
            if stored as u64 != extent_size {
                return Err(NupError::Truncated);
            }
            writer
                .write_all(&decompress_lz4(&raw, uncompressed_size)?)
                .map_err(|e| NupError::Decompress(e.to_string()))
        }
    }
}

/// Decompresses (or slices) a single stored extent from a `.nup` container.
///
/// # Errors
///
/// Returns [`NupError`] if the extent is out of bounds or fails to decompress.
pub fn read_nup_extent(
    data: &[u8],
    extent_offset: u64,
    extent_size: u64,
    uncompressed_size: u64,
    codec: NupCodec,
) -> Result<Vec<u8>, NupError> {
    if uncompressed_size == 0 {
        return Ok(Vec::new());
    }
    let start = usize::try_from(extent_offset).map_err(|_| NupError::Truncated)?;
    let stored_len = usize::try_from(extent_size).map_err(|_| NupError::Truncated)?;
    let end = start.checked_add(stored_len).ok_or(NupError::Truncated)?;
    let raw = data.get(start..end).ok_or(NupError::Truncated)?;
    let expected = usize::try_from(uncompressed_size).map_err(|_| NupError::Truncated)?;

    match codec {
        NupCodec::Raw => {
            if raw.len() != expected {
                return Err(NupError::Truncated);
            }
            Ok(raw.to_vec())
        }
        NupCodec::Zstd => {
            const MAX_INITIAL_RESERVE: usize = 16 * 1024 * 1024;
            let mut out = Vec::new();
            out.try_reserve_exact(expected.min(MAX_INITIAL_RESERVE))
                .map_err(|e| NupError::Decompress(e.to_string()))?;
            zstd::stream::read::Decoder::new(raw)
                .map_err(|e| NupError::Decompress(e.to_string()))?
                .take(uncompressed_size.saturating_add(1))
                .read_to_end(&mut out)
                .map_err(|e| NupError::Decompress(e.to_string()))?;
            if out.len() != expected {
                return Err(NupError::Decompress(format!(
                    "expected {expected} bytes, got {}",
                    out.len()
                )));
            }
            Ok(out)
        }
        NupCodec::Lz4Block => decompress_lz4(raw, uncompressed_size),
    }
}

/// Nintendo Switch / Switch 2 `RomFS` path-entry hash (`LibHac` / `nn::fs`).
#[must_use]
const fn romfs_calc_hash(parent: u32, name: &[u8]) -> u32 {
    let mut hash = parent ^ 0x075b_cd15;
    let mut i = 0usize;
    while i < name.len() {
        hash = hash.rotate_right(5) ^ (name[i] as u32);
        i += 1;
    }
    hash
}

/// Nintendo Switch / Switch 2 `RomFS` hash-bucket count heuristic (`LibHac`).
#[must_use]
const fn romfs_hash_table_size(num_entries: usize) -> usize {
    if num_entries < 3 {
        return 3;
    }
    if num_entries < 19 {
        return num_entries | 1;
    }
    let mut count = num_entries | 1;
    while count % 2 == 0
        || count % 3 == 0
        || count % 5 == 0
        || count % 7 == 0
        || count % 11 == 0
        || count % 13 == 0
        || count % 17 == 0
    {
        count += 2;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::romfs::RomFs;

    fn build_synthetic_nup() -> Vec<u8> {
        let exefs_main = b"NSO0_DUMMY_MAIN_PAYLOAD".to_vec();
        let romfs_raw = b"hello raw romfs".to_vec();
        let romfs_zstd_plain =
            b"hello compressed zstd romfs data repeated repeated repeated".to_vec();
        let romfs_zstd_comp = zstd::stream::encode_all(&romfs_zstd_plain[..], 3).unwrap();

        // String pool: "", "exefs", "romfs", "sub", "main", "a.txt", "b.bin"
        let mut pool = Vec::new();
        let mut add_str = |s: &str| -> (u32, u32) {
            let off = u32::try_from(pool.len()).unwrap();
            pool.extend_from_slice(s.as_bytes());
            (off, u32::try_from(s.len()).unwrap())
        };
        let s_empty = add_str("");
        let s_exefs = add_str("exefs");
        let s_romfs = add_str("romfs");
        let s_sub = add_str("sub");
        let s_main = add_str("main");
        let s_a = add_str("a.txt");
        let s_b = add_str("b.bin");

        // TLV meta block: title name + display version.
        let mut meta = Vec::new();
        let title = b"Test Switch 2 Title";
        meta.extend_from_slice(&TLV_TITLE_NAME.to_le_bytes());
        meta.extend_from_slice(&0u16.to_le_bytes());
        meta.extend_from_slice(&u32::try_from(title.len()).unwrap().to_le_bytes());
        meta.extend_from_slice(title);
        let ver = b"1.2.0";
        meta.extend_from_slice(&TLV_DISPLAY_VERSION.to_le_bytes());
        meta.extend_from_slice(&0u16.to_le_bytes());
        meta.extend_from_slice(&u32::try_from(ver.len()).unwrap().to_le_bytes());
        meta.extend_from_slice(ver);

        // Dirs: 0=root, 1=exefs, 2=romfs, 3=sub
        // Files (node_id = 4 + file_idx): 0=main (id 4), 1=a.txt (id 5), 2=b.bin (id 6)
        // Children: root=[1,2], exefs=[4], romfs=[5,3], sub=[6]
        let children: [u32; 6] = [1, 2, 4, 5, 3, 6];
        let dir_count = 4u64;
        let file_count = 3u64;
        let pkg_count = 1u32;

        let toc_arrays_len = NUP_TOC_HEADER_SIZE
            + (pkg_count as usize) * NUP_PACKAGE_SIZE
            + usize::try_from(dir_count).unwrap() * NUP_DIR_SIZE
            + usize::try_from(file_count).unwrap() * NUP_FILE_SIZE
            + children.len() * 4;
        let toc_size = toc_arrays_len + pool.len();
        let toc_offset = NUP_SUPERBLOCK_SIZE as u64;
        let meta_offset = ((toc_offset + toc_size as u64) + 15) & !15;
        let blob_offset = ((meta_offset + meta.len() as u64) + 15) & !15;

        let off_main = blob_offset;
        let off_a = ((off_main + exefs_main.len() as u64) + 15) & !15;
        let off_b = ((off_a + romfs_raw.len() as u64) + 15) & !15;
        let total_size = off_b + romfs_zstd_comp.len() as u64;

        let mut toc = Vec::with_capacity(toc_size);
        toc.extend_from_slice(NUP_TOC_MAGIC);
        toc.extend_from_slice(&pkg_count.to_le_bytes());
        toc.extend_from_slice(&dir_count.to_le_bytes());
        toc.extend_from_slice(&file_count.to_le_bytes());
        toc.extend_from_slice(&(toc_arrays_len as u64).to_le_bytes());
        toc.extend_from_slice(&(pool.len() as u64).to_le_bytes());
        toc.extend_from_slice(&0u64.to_le_bytes());

        // Package 0 (0x40 bytes)
        let mut pkg = vec![0u8; NUP_PACKAGE_SIZE];
        pkg[0x00..0x08].copy_from_slice(&0x0400_E880_25B1_A000u64.to_le_bytes());
        pkg[0x08..0x0C].copy_from_slice(&0u32.to_le_bytes()); // root_dir
        pkg[0x0C..0x10].copy_from_slice(&1u32.to_le_bytes()); // exefs_dir
        pkg[0x10..0x14].copy_from_slice(&2u32.to_le_bytes()); // romfs_dir
        pkg[0x14..0x18].copy_from_slice(&0x20000u32.to_le_bytes()); // version
        pkg[0x18] = 0; // Base
        pkg[0x20..0x28].copy_from_slice(&meta_offset.to_le_bytes());
        pkg[0x28..0x2C].copy_from_slice(&u32::try_from(meta.len()).unwrap().to_le_bytes());
        toc.extend_from_slice(&pkg);

        // Dirs
        let push_dir = |buf: &mut Vec<u8>, s: (u32, u32), fc: u32, cc: u32| {
            buf.extend_from_slice(&s.0.to_le_bytes());
            buf.extend_from_slice(&s.1.to_le_bytes());
            buf.extend_from_slice(&fc.to_le_bytes());
            buf.extend_from_slice(&cc.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
        };
        push_dir(&mut toc, s_empty, 0, 2);
        push_dir(&mut toc, s_exefs, 2, 1);
        push_dir(&mut toc, s_romfs, 3, 2);
        push_dir(&mut toc, s_sub, 5, 1);

        // Files
        let push_file =
            |buf: &mut Vec<u8>, s: (u32, u32), plain: &[u8], off: u64, stored: usize, codec: u8| {
                buf.extend_from_slice(&s.0.to_le_bytes());
                buf.extend_from_slice(&s.1.to_le_bytes());
                buf.extend_from_slice(&(plain.len() as u64).to_le_bytes());
                buf.extend_from_slice(&off.to_le_bytes());
                buf.extend_from_slice(&(stored as u64).to_le_bytes());
                buf.extend_from_slice(&sha256(plain));
                buf.push(codec);
                buf.extend_from_slice(&[0u8; 15]);
            };
        push_file(&mut toc, s_main, &exefs_main, off_main, exefs_main.len(), 0);
        push_file(&mut toc, s_a, &romfs_raw, off_a, romfs_raw.len(), 0);
        push_file(
            &mut toc,
            s_b,
            &romfs_zstd_plain,
            off_b,
            romfs_zstd_comp.len(),
            1,
        );

        for c in children {
            toc.extend_from_slice(&c.to_le_bytes());
        }
        toc.extend_from_slice(&pool);

        let mut out = vec![0u8; usize::try_from(total_size).unwrap()];
        // Superblock
        out[0x00..0x04].copy_from_slice(NUP_MAGIC);
        out[0x04..0x06].copy_from_slice(&u16::try_from(NUP_SUPERBLOCK_SIZE).unwrap().to_le_bytes());
        out[0x06..0x08].copy_from_slice(&1u16.to_le_bytes());
        out[0x08..0x10].copy_from_slice(&toc_offset.to_le_bytes());
        out[0x10..0x18].copy_from_slice(&(toc.len() as u64).to_le_bytes());
        out[0x18..0x38].copy_from_slice(&sha256(&toc));
        out[0x38..0x40].copy_from_slice(&blob_offset.to_le_bytes());
        out[0x40..0x48].copy_from_slice(&total_size.to_le_bytes());
        out[0x48..0x4C].copy_from_slice(&pkg_count.to_le_bytes());

        let t_off = usize::try_from(toc_offset).unwrap();
        out[t_off..t_off + toc.len()].copy_from_slice(&toc);
        let m_off = usize::try_from(meta_offset).unwrap();
        out[m_off..m_off + meta.len()].copy_from_slice(&meta);
        let o_m = usize::try_from(off_main).unwrap();
        out[o_m..o_m + exefs_main.len()].copy_from_slice(&exefs_main);
        let o_a = usize::try_from(off_a).unwrap();
        out[o_a..o_a + romfs_raw.len()].copy_from_slice(&romfs_raw);
        let o_b = usize::try_from(off_b).unwrap();
        out[o_b..o_b + romfs_zstd_comp.len()].copy_from_slice(&romfs_zstd_comp);
        out
    }

    #[test]
    fn parses_nup_toc_metadata_exefs_and_virtual_romfs() {
        let raw = build_synthetic_nup();
        let nup = Nup::read(&raw).unwrap();
        assert!(nup.verify_toc_hash(&raw));

        let (_, pkg) = nup.select_primary_package().unwrap();
        assert_eq!(pkg.title_id, 0x0400_E880_25B1_A000);

        let meta = nup.merged_metadata(&raw);
        assert_eq!(meta.title_name.as_deref(), Some("Test Switch 2 Title"));
        assert_eq!(meta.display_version.as_deref(), Some("1.2.0"));

        let exefs = nup.read_exefs_entries(&raw, pkg).unwrap();
        assert_eq!(exefs.len(), 1);
        assert_eq!(exefs[0].0, "main");
        assert_eq!(exefs[0].1, b"NSO0_DUMMY_MAIN_PAYLOAD");

        // Synthesize virtual RomFS and materialize into a buffer to verify
        // byte-for-byte compatibility with our standard RomFS parser.
        let vrom = nup.build_virtual_romfs_layout(pkg.romfs_dir).unwrap();
        let mut flat = vec![0u8; usize::try_from(vrom.total_size).unwrap()];
        flat[..vrom.header_and_tables.len()].copy_from_slice(&vrom.header_and_tables);
        for ext in &vrom.extents {
            let bytes = read_nup_extent(
                &raw,
                ext.extent_offset,
                ext.extent_size,
                ext.size,
                ext.codec,
            )
            .unwrap();
            let dst = usize::try_from(ext.virt_offset).unwrap();
            flat[dst..dst + bytes.len()].copy_from_slice(&bytes);
        }

        let parsed_romfs = RomFs::read(&flat).unwrap();
        assert_eq!(
            parsed_romfs.open(&flat, "/a.txt"),
            Some(&b"hello raw romfs"[..])
        );
        assert_eq!(
            parsed_romfs.open(&flat, "/sub/b.bin"),
            Some(&b"hello compressed zstd romfs data repeated repeated repeated"[..])
        );
    }

    /// Offsets of the file records and the children table in
    /// [`build_synthetic_nup`].
    const FILES_AT: usize =
        NUP_SUPERBLOCK_SIZE + NUP_TOC_HEADER_SIZE + NUP_PACKAGE_SIZE + 4 * NUP_DIR_SIZE;
    const CHILDREN_AT: usize = FILES_AT + 3 * NUP_FILE_SIZE;

    #[test]
    fn unknown_codec_only_fails_the_file_that_uses_it() {
        let mut raw = build_synthetic_nup();
        raw[FILES_AT + 2 * NUP_FILE_SIZE + 0x40] = 9; // sub/b.bin
        let nup = Nup::read(&raw).unwrap();
        assert_eq!(nup.read_merged_exefs_entries(&raw).unwrap().len(), 1);
        assert_eq!(nup.read_file(&raw, 1).unwrap(), b"hello raw romfs");
        assert_eq!(nup.read_file(&raw, 2), Err(NupError::UnsupportedCodec(9)));
        assert_eq!(
            nup.build_virtual_romfs_layout(2).unwrap_err(),
            NupError::UnsupportedCodec(9)
        );
    }

    #[test]
    fn rejects_extents_past_the_end_of_the_container() {
        // `extent_offset` and `extent_size` of a raw and a Zstd file.
        for file in [1, 2] {
            for field in [0x10, 0x18] {
                for value in [1u64 << 40, u64::MAX] {
                    let mut raw = build_synthetic_nup();
                    let at = FILES_AT + file * NUP_FILE_SIZE + field;
                    raw[at..at + 8].copy_from_slice(&value.to_le_bytes());
                    let nup = Nup::read(&raw).unwrap();
                    assert_eq!(nup.read_file(&raw, file), Err(NupError::Truncated));
                    assert_eq!(
                        nup.build_virtual_romfs_layout(2).unwrap_err(),
                        NupError::Truncated
                    );
                    assert_eq!(
                        nup.build_overlay_virtual_romfs_layout(&[2, 2]).unwrap_err(),
                        NupError::Truncated
                    );
                }
            }
        }
    }

    #[test]
    fn rejects_romfs_directory_cycles() {
        // The last children slot is `sub`'s only child. Point it at `sub` itself
        // (directory 3), then at its parent `romfs` (directory 2).
        for child in [3u32, 2] {
            let mut raw = build_synthetic_nup();
            let at = CHILDREN_AT + 5 * 4;
            raw[at..at + 4].copy_from_slice(&child.to_le_bytes());
            let nup = Nup::read(&raw).unwrap();
            assert!(matches!(
                nup.build_virtual_romfs_layout(2),
                Err(NupError::BadToc(_))
            ));
            assert!(matches!(
                nup.build_overlay_virtual_romfs_layout(&[2, 2]),
                Err(NupError::BadToc(_))
            ));
        }
    }

    #[test]
    fn extents_must_decompress_to_their_declared_size() {
        let plain = vec![0x5Au8; 3 * 1024 * 1024];
        let size = plain.len() as u64;
        let stored = [
            (NupCodec::Raw, plain.clone()),
            (
                NupCodec::Zstd,
                zstd::stream::encode_all(plain.as_slice(), 3).unwrap(),
            ),
            (NupCodec::Lz4Block, lz4_flex::block::compress(&plain)),
        ];
        for (codec, raw) in stored {
            let stored_len = raw.len() as u64;
            assert!(
                read_nup_extent(&raw, 0, stored_len, size, codec).is_ok_and(|out| out == plain)
            );

            for wrong in [1, size - 1, size + 1, 1 << 40, u64::MAX] {
                let mut to_writer = Vec::new();
                let mut from_reader = Vec::new();
                assert!(read_nup_extent(&raw, 0, stored_len, wrong, codec).is_err());
                assert!(
                    copy_nup_extent_to_writer(&raw, 0, stored_len, wrong, codec, &mut to_writer)
                        .is_err()
                );
                assert!(
                    copy_nup_extent_from_reader(
                        raw.as_slice(),
                        stored_len,
                        wrong,
                        codec,
                        &mut from_reader
                    )
                    .is_err()
                );
                assert!(to_writer.len() as u64 <= wrong);
                assert!(from_reader.len() as u64 <= wrong);
            }

            let mut to_writer = Vec::new();
            copy_nup_extent_to_writer(&raw, 0, stored_len, size, codec, &mut to_writer).unwrap();
            let mut from_reader = Vec::new();
            copy_nup_extent_from_reader(raw.as_slice(), stored_len, size, codec, &mut from_reader)
                .unwrap();
            assert!(to_writer == plain && from_reader == plain);

            // A reader shorter than the declared extent. A Zstd frame marks its
            // own end, so only the other codecs depend on the extent length.
            if codec != NupCodec::Zstd {
                let mut sink = std::io::sink();
                assert_eq!(
                    copy_nup_extent_from_reader(raw.as_slice(), size + 1, size, codec, &mut sink),
                    Err(NupError::Truncated)
                );
            }
        }
    }

    /// Builds a container from `(kind, title_id, version, flags, romfs_files)`
    /// packages. Package `i` has its `RomFS` in directory `i`; all of them share
    /// an empty `ExeFS`.
    fn nup_with_packages(packages: &[(NupPackageKind, u64, u32, u8, &[&str])]) -> Nup {
        let index = |n: usize| u32::try_from(n).unwrap();
        let mut nup = Nup::read(&build_synthetic_nup()).unwrap();
        let exefs_dir = index(packages.len());
        nup.packages.clear();
        nup.dirs.clear();
        nup.files.clear();
        nup.children.clear();
        nup.string_pool.clear();
        for &(kind, title_id, version, flags, romfs_files) in packages {
            nup.packages.push(NupPackage {
                title_id,
                root_dir: NUP_NO_DIR,
                exefs_dir,
                romfs_dir: index(nup.dirs.len()),
                version,
                kind,
                flags,
                meta_offset: 0,
                meta_size: 0,
            });
            nup.dirs.push(NupDir {
                name_off: 0,
                name_len: 0,
                first_child: index(nup.children.len()),
                child_count: index(romfs_files.len()),
            });
            for name in romfs_files {
                // Node IDs count the directories first, including the `ExeFS`.
                nup.children.push(exefs_dir + 1 + index(nup.files.len()));
                nup.files.push(NupFile {
                    name_off: index(nup.string_pool.len()),
                    name_len: index(name.len()),
                    size: 1,
                    extent_offset: 0,
                    extent_size: 1,
                    sha256: [0; 32],
                    raw_codec: 0,
                    codec_flags: 0,
                });
                nup.string_pool.extend_from_slice(name.as_bytes());
            }
        }
        nup.dirs.push(NupDir {
            name_off: 0,
            name_len: 0,
            first_child: 0,
            child_count: 0,
        });
        nup
    }

    fn merged_romfs_paths(nup: &Nup) -> Vec<String> {
        let layout = nup.build_merged_virtual_romfs_layout().unwrap().unwrap();
        let romfs = RomFs::read(&layout.header_and_tables).unwrap();
        let mut paths: Vec<String> = romfs.files().iter().map(|f| f.path.clone()).collect();
        paths.sort();
        paths
    }

    const TITLE_A: u64 = 0x0100_0000_0001_0000;
    const TITLE_B: u64 = 0x0100_0000_0002_0000;

    #[test]
    fn two_title_container_pairs_the_base_with_its_own_update() {
        let nup = nup_with_packages(&[
            (NupPackageKind::Update, TITLE_B | 0x800, 9, 0, &["b9.bin"]),
            (NupPackageKind::Base, TITLE_A, 0, 0, &["a.bin"]),
            (NupPackageKind::Base, TITLE_B, 0, 0, &["b.bin"]),
            (NupPackageKind::Update, TITLE_A | 0x800, 1, 0, &["a1.bin"]),
            (NupPackageKind::Update, TITLE_A | 0x800, 2, 0, &["a2.bin"]),
        ]);
        assert_eq!(nup.select_primary_package().unwrap().0, 4);
        assert_eq!(nup.application_title_id(), Some(TITLE_A));
        assert_eq!(merged_romfs_paths(&nup), ["/a.bin", "/a2.bin"]);

        // Another title's update never stands in for a missing one.
        let nup = nup_with_packages(&[
            (NupPackageKind::Base, TITLE_A, 0, 0, &["a.bin"]),
            (NupPackageKind::Update, TITLE_B | 0x800, 9, 0, &["b9.bin"]),
        ]);
        assert_eq!(nup.select_primary_package().unwrap().0, 0);
        assert_eq!(merged_romfs_paths(&nup), ["/a.bin"]);

        // Without a base package the newest update is still runnable.
        let nup = nup_with_packages(&[
            (NupPackageKind::Update, TITLE_A | 0x800, 1, 0, &["a1.bin"]),
            (NupPackageKind::Update, TITLE_A | 0x800, 2, 0, &["a2.bin"]),
        ]);
        assert_eq!(nup.select_primary_package().unwrap().0, 1);
        assert_eq!(merged_romfs_paths(&nup), ["/a2.bin"]);
    }

    #[test]
    fn standalone_update_omits_base_files() {
        let packages = |flags| {
            nup_with_packages(&[
                (
                    NupPackageKind::Base,
                    TITLE_A,
                    0,
                    0,
                    &["kept.bin", "removed.bin"],
                ),
                (
                    NupPackageKind::Update,
                    TITLE_A | 0x800,
                    1,
                    flags,
                    &["kept.bin"],
                ),
            ])
        };
        assert_eq!(merged_romfs_paths(&packages(1)), ["/kept.bin"]);
        assert_eq!(
            merged_romfs_paths(&packages(0)),
            ["/kept.bin", "/removed.bin"]
        );
    }
}
