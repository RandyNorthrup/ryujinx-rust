// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! BKTR (Bucket Tree) update/patch NCA storage: `BucketTree`, `AesCtrExStorage`,
//! and `IndirectStorage` (`BktrStorage`).
//!
//! Corresponds to C# `LibHac.FsSystem.BucketTree`, `AesCtrCounterExtendedStorage`,
//! and `IndirectStorage`.
//!
//! Nintendo Switch title updates ship as Patch NCAs whose `RomFS` section uses
//! [`crate::nca::EncryptionType::Bktr`]. Two BKTR trees live at the end of the
//! patch section:
//! - **Encryption tree** (`AesCtrExStorage`, 16-byte entries): assigns a per-range
//!   CTR `generation` for bytes stored inside the patch NCA.
//! - **Relocation tree** (`IndirectStorage`, 20-byte entries): maps each virtual
//!   offset in the patched section to either the **base** NCA section (`storage 0`)
//!   or the **patch** NCA section (`storage 1`).

use aes::Aes128;
use cipher::{InnerIvInit, KeyInit, StreamCipher, StreamCipherSeek};
use ctr::{Ctr128BE, CtrCore};

use crate::fs::{read_u32, read_u64};
use crate::nca::{Nca, NcaError};
use crate::zbic::LZ4_MAX_RATIO;

/// Bucket tree node size on Nintendo Switch (`16 KiB`).
pub const NODE_SIZE: usize = 0x4000;
/// Size of the BKTR tree header embedded in `NcaFsPatchInfo` (`0x10` bytes).
pub const HEADER_SIZE: usize = 0x10;
/// Magic bytes of a BKTR header.
const BKTR_MAGIC: &[u8; 4] = b"BKTR";
/// On-disk size of an [`IndirectEntry`].
const INDIRECT_ENTRY_SIZE: usize = 0x14;
/// On-disk size of a [`CtrExEntry`].
const CTR_EX_ENTRY_SIZE: usize = 0x10;
/// On-disk size of a [`CompressedEntry`].
const COMPRESSED_ENTRY_SIZE: usize = 0x18;
/// Bytes [`read_to_vec`] reads per step.
const READ_STEP: usize = 1024 * 1024;

/// Patch-info metadata parsed from `NcaFsHeader + 0x100` (`0x40` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatchInfo {
    /// Section-relative byte offset of the relocation (`IndirectStorage`) tree.
    pub relocation_offset: u64,
    /// Size in bytes of the relocation tree.
    pub relocation_size: u64,
    /// Number of entries recorded in the relocation `BucketTree::Header` (`+0x18`).
    pub relocation_entry_count: u32,
    /// Section-relative byte offset of the encryption (`AesCtrExStorage`) tree.
    pub encryption_offset: u64,
    /// Size in bytes of the encryption tree.
    pub encryption_size: u64,
    /// Number of entries recorded in the encryption `BucketTree::Header` (`+0x38`).
    pub encryption_entry_count: u32,
}

impl PatchInfo {
    /// Parses `NcaFsPatchInfo` from `fs_header[0x100..0x140]`. Returns `None`
    /// if there are no trees or a tree's header lacks the `BKTR` magic.
    #[must_use]
    pub fn parse(slice: &[u8]) -> Option<Self> {
        if slice.len() < 0x40 {
            return None;
        }
        let relocation_offset = read_u64(slice, 0x00)?;
        let relocation_size = read_u64(slice, 0x08)?;
        let relocation_entry_count =
            tree_entry_count(&slice[0x10..0x20]).or_else(|| (relocation_size == 0).then_some(0))?;
        let encryption_offset = read_u64(slice, 0x20)?;
        let encryption_size = read_u64(slice, 0x28)?;
        let encryption_entry_count =
            tree_entry_count(&slice[0x30..0x40]).or_else(|| (encryption_size == 0).then_some(0))?;
        if relocation_size == 0 && encryption_size == 0 {
            return None;
        }
        Some(Self {
            relocation_offset,
            relocation_size,
            relocation_entry_count,
            encryption_offset,
            encryption_size,
            encryption_entry_count,
        })
    }

    /// Checks that both trees lie inside a section of `section_size` bytes and
    /// are large enough for the entries they declare.
    fn validate(&self, section_size: u64) -> Result<(), NcaError> {
        let fits = |offset: u64, size: u64, entry_count: u32, entry_size: usize| {
            offset
                .checked_add(size)
                .is_some_and(|end| end <= section_size)
                && u64::from(entry_count) <= size / entry_size as u64
        };
        if fits(
            self.relocation_offset,
            self.relocation_size,
            self.relocation_entry_count,
            INDIRECT_ENTRY_SIZE,
        ) && fits(
            self.encryption_offset,
            self.encryption_size,
            self.encryption_entry_count,
            CTR_EX_ENTRY_SIZE,
        ) {
            Ok(())
        } else {
            Err(NcaError::Truncated)
        }
    }
}

/// Entry count from a `BucketTree::Header`, or `None` without the `BKTR` magic.
fn tree_entry_count(header: &[u8]) -> Option<u32> {
    is_valid_bktr_header(header)
        .then(|| read_u32(header, 8))
        .flatten()
}

/// Reads `size` bytes at `offset` via `read`. The buffer is filled in steps and
/// allocated fallibly, so a bogus `size` from a header yields an error instead
/// of an abort or a multi-GB zero-fill.
pub(crate) fn read_to_vec(
    offset: u64,
    size: u64,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), NcaError>,
) -> Result<Vec<u8>, NcaError> {
    let len = usize::try_from(size).map_err(|_| NcaError::Truncated)?;
    let mut bytes = Vec::new();
    while bytes.len() < len {
        let start = bytes.len();
        let step = (len - start).min(READ_STEP);
        bytes.try_reserve(step).map_err(|_| NcaError::Truncated)?;
        bytes.resize(start + step, 0);
        let at = offset
            .checked_add(start as u64)
            .ok_or(NcaError::Truncated)?;
        read(at, &mut bytes[start..])?;
    }
    Ok(bytes)
}

/// One entry in an `AesCtrExStorage` encryption bucket tree (`0x10` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CtrExEntry {
    /// Section-relative byte offset where this generation starts.
    pub offset: u64,
    /// Encryption flag (`0` = AES-CTR encrypted, `1` = plaintext/unencrypted,
    /// matching HOS `AesCtrCounterExtendedStorage::Encryption`).
    pub encryption_value: u8,
    /// Per-range CTR generation (placed into counter bytes `4..8` big-endian).
    pub generation: u32,
}

/// Sparse-storage metadata parsed from `NcaFsHeader + 0x148` (`0x30` bytes, FW 9.0.0+).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseInfo {
    /// Physical-offset-relative byte offset of the sparse bucket tree metadata.
    pub meta_offset: u64,
    /// Size in bytes of the sparse bucket tree metadata.
    pub meta_size: u64,
    /// Number of entries recorded in the sparse `BucketTree::Header` (`+0x18`).
    pub entry_count: u32,
    /// Base physical offset in the NCA where sparse data chunks start.
    pub physical_offset: u64,
    /// CTR generation used when encrypting the sparse bucket tree metadata (`<< 16`).
    pub generation: u16,
}

impl SparseInfo {
    /// Parses `NcaSparseInfo` from `fs_header[0x148..0x178]`.
    #[must_use]
    pub fn parse(slice: &[u8]) -> Option<Self> {
        if slice.len() < 0x2A {
            return None;
        }
        let meta_offset = read_u64(slice, 0x00)?;
        let meta_size = read_u64(slice, 0x08)?;
        if meta_size == 0 || !is_valid_bktr_header(&slice[0x10..0x20]) {
            return None;
        }
        let entry_count = read_u32(slice, 0x18)?;
        let physical_offset = read_u64(slice, 0x20)?;
        let generation = u16::from_le_bytes([slice[0x28], slice[0x29]]);
        Some(Self {
            meta_offset,
            meta_size,
            entry_count,
            physical_offset,
            generation,
        })
    }
}

/// Parsed sparse bucket tree for an FW 9.0.0+ sparse NCA section.
/// Mirrors C# `LibHac.FsSystem.SparseStorage`.
#[derive(Debug, Clone)]
pub struct SparseSection {
    physical_offset: u64,
    table: ParsedTree<IndirectEntry>,
}

impl SparseSection {
    /// Storage index marking a zero-filled sparse hole (`-1` as `u32`).
    const ZERO_STORAGE_INDEX: u32 = u32::MAX;

    /// Parses a sparse section bucket tree via `read_meta(offset, buf)`.
    ///
    /// # Errors
    ///
    /// Returns [`NcaError`] if the bucket tree metadata is truncated or malformed.
    pub fn open_with_reader(
        info: SparseInfo,
        read_meta: impl FnMut(u64, &mut [u8]) -> Result<(), NcaError>,
    ) -> Result<Self, NcaError> {
        if info.entry_count == 0 {
            return Ok(Self {
                physical_offset: info.physical_offset,
                table: ParsedTree {
                    end_offset: u64::MAX,
                    entries: Vec::new(),
                },
            });
        }
        let bytes = read_to_vec(info.meta_offset, info.meta_size, read_meta)?;
        let table = ParsedTree::parse_with_entry_count(
            &bytes,
            INDIRECT_ENTRY_SIZE,
            Some(info.entry_count),
            |raw| {
                Some(IndirectEntry {
                    virtual_offset: read_u64(raw, 0)?,
                    physical_offset: read_u64(raw, 8)?,
                    storage_index: read_u32(raw, 16)?,
                })
            },
        )?;
        Ok(Self {
            physical_offset: info.physical_offset,
            table,
        })
    }

    /// Reads `[offset, offset + buf.len())` through the sparse bucket tree,
    /// zero-filling sparse holes and forwarding populated chunks to `read_phys`.
    ///
    /// # Errors
    ///
    /// Returns [`NcaError`] if `offset + buf.len()` exceeds the sparse table or
    /// `read_phys` fails.
    pub fn read_range_with_reader(
        &self,
        offset: u64,
        buf: &mut [u8],
        mut read_phys: impl FnMut(u64, &mut [u8]) -> Result<(), NcaError>,
    ) -> Result<(), NcaError> {
        if self.table.entries.is_empty() {
            buf.fill(0);
            return Ok(());
        }
        let len = u64::try_from(buf.len()).map_err(|_| NcaError::Truncated)?;
        let end = offset.checked_add(len).ok_or(NcaError::Truncated)?;
        if end > self.table.end_offset {
            return Err(NcaError::Truncated);
        }
        let mut virt = offset;
        let mut written = 0usize;
        while written < buf.len() {
            let idx = find_entry_index(&self.table.entries, |e| e.virtual_offset, virt)
                .ok_or(NcaError::Truncated)?;
            let entry = self.table.entries[idx];
            let next_virt = self
                .table
                .entries
                .get(idx + 1)
                .map_or(self.table.end_offset, |e| e.virtual_offset);
            if virt >= next_virt {
                return Err(NcaError::Truncated);
            }
            let avail = usize::try_from(next_virt - virt).unwrap_or(usize::MAX);
            let chunk = (buf.len() - written).min(avail);
            if entry.storage_index == Self::ZERO_STORAGE_INDEX {
                buf[written..written + chunk].fill(0);
            } else {
                let phys = self
                    .physical_offset
                    .checked_add(entry.physical_offset)
                    .and_then(|p| p.checked_add(virt - entry.virtual_offset))
                    .ok_or(NcaError::Truncated)?;
                read_phys(phys, &mut buf[written..written + chunk])?;
            }
            written += chunk;
            virt = virt.checked_add(chunk as u64).ok_or(NcaError::Truncated)?;
        }
        Ok(())
    }
}

/// One entry in an `IndirectStorage` relocation bucket tree (`0x14` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndirectEntry {
    /// Virtual offset inside the patched section.
    pub virtual_offset: u64,
    /// Physical offset inside the target section (`0` = base, `1` = patch).
    pub physical_offset: u64,
    /// Target storage index (`0` = base NCA, `1` = patch NCA).
    pub storage_index: u32,
}

/// Flattened, sorted list of entries parsed from a BKTR bucket tree.
#[derive(Debug, Clone)]
struct ParsedTree<T> {
    end_offset: u64,
    entries: Vec<T>,
}

/// Computes `(entry_storage_offset, entry_set_count)` for a Horizon OS
/// `BucketTree` (matching `BucketTree::QueryNodeStorageSize` / `GetNodeL2Count`
/// / `GetEntrySetCount`), supporting both 1-level (`<= 2046` buckets) and
/// 2-level (`> 2046` buckets) trees.
const fn bucket_tree_layout(entry_size: usize, entry_count: usize) -> (usize, usize) {
    if entry_count == 0 {
        return (0, 0);
    }
    let entries_per_node = (NODE_SIZE - HEADER_SIZE) / entry_size;
    let offsets_per_node = (NODE_SIZE - HEADER_SIZE) / 8;
    let entry_set_count = entry_count.div_ceil(entries_per_node);
    let node_l2_count = if entry_set_count <= offsets_per_node {
        0
    } else {
        let n = entry_set_count.div_ceil(offsets_per_node);
        (entry_set_count - (offsets_per_node - (n - 1))).div_ceil(offsets_per_node)
    };
    ((1 + node_l2_count) * NODE_SIZE, entry_set_count)
}

impl<T: Copy> ParsedTree<T> {
    #[cfg(test)]
    fn parse(
        data: &[u8],
        entry_size: usize,
        parse_entry: impl Fn(&[u8]) -> Option<T>,
    ) -> Result<Self, NcaError> {
        Self::parse_with_entry_count(data, entry_size, None, parse_entry)
    }

    fn parse_with_entry_count(
        data: &[u8],
        entry_size: usize,
        header_entry_count: Option<u32>,
        parse_entry: impl Fn(&[u8]) -> Option<T>,
    ) -> Result<Self, NcaError> {
        if header_entry_count == Some(0) {
            return Ok(Self {
                end_offset: 0,
                entries: Vec::new(),
            });
        }
        if data.len() < NODE_SIZE {
            return Err(NcaError::Truncated);
        }
        // Node header (L1 offset table) at byte 0:
        // +0x00: index u32, +0x04: l1_count u32, +0x08: end_offset u64.
        let l1_count = read_u32(data, 4).ok_or(NcaError::Truncated)? as usize;
        let end_offset = read_u64(data, 8).ok_or(NcaError::Truncated)?;

        let expected_entries = header_entry_count.map_or(0, |c| c as usize);
        if expected_entries > data.len() / entry_size {
            return Err(NcaError::Truncated);
        }

        let (entry_storage_offset, bucket_count) = match header_entry_count {
            Some(ec) if ec > 0 => bucket_tree_layout(entry_size, ec as usize),
            _ => (NODE_SIZE, l1_count),
        };

        let mut entries = Vec::with_capacity(expected_entries);
        for b in 0..bucket_count {
            let bucket_off = entry_storage_offset
                .checked_add(b.checked_mul(NODE_SIZE).ok_or(NcaError::Truncated)?)
                .ok_or(NcaError::Truncated)?;
            let bucket = data
                .get(bucket_off..bucket_off + NODE_SIZE)
                .ok_or(NcaError::Truncated)?;
            let count = read_u32(bucket, 4).ok_or(NcaError::Truncated)? as usize;
            let entries_start = HEADER_SIZE;
            for i in 0..count {
                let off = entries_start
                    .checked_add(i.checked_mul(entry_size).ok_or(NcaError::Truncated)?)
                    .ok_or(NcaError::Truncated)?;
                let raw = bucket
                    .get(off..off + entry_size)
                    .ok_or(NcaError::Truncated)?;
                entries.push(parse_entry(raw).ok_or(NcaError::Truncated)?);
            }
        }
        Ok(Self {
            end_offset,
            entries,
        })
    }
}

/// Decrypted BKTR patch metadata (relocation + encryption tables) for one patch NCA section.
///
/// Enables O(log N) on-demand random-access reads of patched `RomFS` without
/// decompressing or copying multi-GB files.
#[derive(Debug, Clone)]
pub struct BktrSection {
    base_nca: Nca,
    base_section_index: usize,
    base_section_offset: u64,
    patch_nca: Nca,
    patch_section_index: usize,
    patch_section_offset: u64,
    patch_section_ctr: u64,
    patch_body_key: [u8; 16],
    fs_data_offset: u64,
    fs_data_size: u64,
    relocation: ParsedTree<IndirectEntry>,
    encryption: ParsedTree<CtrExEntry>,
}

impl BktrSection {
    /// Parses the BKTR relocation and encryption bucket trees from a patch NCA's
    /// section and pairs it with the base NCA's matching section.
    ///
    /// # Errors
    ///
    /// Returns [`NcaError`] if the patch section has no BKTR patch info, the
    /// trees are truncated, or either section is missing.
    pub fn open(
        patch_nca: &Nca,
        patch_data: &[u8],
        patch_section_index: usize,
        base_nca: &Nca,
        base_section_index: usize,
    ) -> Result<Self, NcaError> {
        let base_sec = base_nca
            .sections
            .iter()
            .find(|s| s.index == base_section_index)
            .ok_or(NcaError::NoSection)?;
        let patch_sec = patch_nca
            .sections
            .iter()
            .find(|s| s.index == patch_section_index)
            .ok_or(NcaError::NoSection)?;
        let patch_info = patch_sec
            .patch_info
            .ok_or(NcaError::UnsupportedEncryption)?;

        patch_info.validate(patch_sec.size)?;

        // 1. Decrypt and parse the AesCtrEx encryption tree first using standard
        // AES-CTR with the section's upper IV at its NCA-absolute offset.
        let cipher = Aes128::new(patch_nca.body_key_bytes().into());
        let read_ctr = |offset: u64, out: &mut [u8]| {
            let abs = patch_sec
                .offset
                .checked_add(offset)
                .ok_or(NcaError::Truncated)?;
            ctr_read_exact(&cipher, patch_sec.section_ctr_raw(), patch_data, abs, out)
        };
        let enc_bytes = read_to_vec(
            patch_info.encryption_offset,
            patch_info.encryption_size,
            read_ctr,
        )?;
        let enc_count =
            (patch_info.encryption_entry_count > 0).then_some(patch_info.encryption_entry_count);
        let encryption =
            ParsedTree::parse_with_entry_count(&enc_bytes, CTR_EX_ENTRY_SIZE, enc_count, |raw| {
                Some(CtrExEntry {
                    offset: read_u64(raw, 0)?,
                    encryption_value: *raw.get(8)?,
                    generation: read_u32(raw, 12)?,
                })
            })?;

        // 2. Decrypt the relocation (`IndirectStorage`) tree:
        //    - When `meta_data_hash_type != 0` (`ExistsPatchMetaHashLayer`),
        //      HOS decrypts the patch-meta region with standard AES-CTR (`upper_iv`).
        //    - Otherwise (standard BKTR update), HOS reads the indirect meta
        //      through `AesCtrCounterExtendedStorage` (`CreateIndirectStorageMetaStorage`),
        //      applying per-range CTR generations from the encryption tree.
        let reloc_end = patch_info
            .relocation_offset
            .checked_add(patch_info.relocation_size)
            .ok_or(NcaError::Truncated)?;
        let use_ctrex_for_reloc = patch_sec.meta_data_hash_type == 0
            && !encryption.entries.is_empty()
            && reloc_end <= encryption.end_offset;
        let reloc_bytes = if use_ctrex_for_reloc {
            read_to_vec(
                patch_info.relocation_offset,
                patch_info.relocation_size,
                |offset, out| {
                    decrypt_ctrex_range(
                        &encryption,
                        patch_nca.body_key_bytes(),
                        patch_sec.section_ctr_raw(),
                        patch_sec.offset,
                        patch_data,
                        offset,
                        out,
                    )
                },
            )?
        } else {
            read_to_vec(
                patch_info.relocation_offset,
                patch_info.relocation_size,
                read_ctr,
            )?
        };

        let reloc_count =
            (patch_info.relocation_entry_count > 0).then_some(patch_info.relocation_entry_count);
        let relocation = ParsedTree::parse_with_entry_count(
            &reloc_bytes,
            INDIRECT_ENTRY_SIZE,
            reloc_count,
            |raw| {
                Some(IndirectEntry {
                    virtual_offset: read_u64(raw, 0)?,
                    physical_offset: read_u64(raw, 8)?,
                    storage_index: read_u32(raw, 16)?,
                })
            },
        )?;

        Ok(Self {
            base_nca: base_nca.clone(),
            base_section_index,
            base_section_offset: base_sec.offset,
            patch_nca: patch_nca.clone(),
            patch_section_index,
            patch_section_offset: patch_sec.offset,
            patch_section_ctr: patch_sec.section_ctr_raw(),
            patch_body_key: *patch_nca.body_key_bytes(),
            fs_data_offset: patch_sec.data_offset,
            fs_data_size: patch_sec.data_size,
            relocation,
            encryption,
        })
    }

    /// Parses the BKTR relocation and encryption trees from an already-decrypted
    /// plaintext patch NCA reader (such as a decompressed `.ncz` stream).
    ///
    /// # Errors
    ///
    /// Returns [`NcaError`] if the patch section has no BKTR patch info, the
    /// reader fails, or the trees are malformed.
    pub fn open_with_plaintext_reader<F>(
        patch_nca: &Nca,
        patch_section_index: usize,
        base_nca: &Nca,
        base_section_index: usize,
        mut read_patch_plaintext: F,
    ) -> Result<Self, NcaError>
    where
        F: FnMut(u64, &mut [u8]) -> Result<(), NcaError>,
    {
        let base_sec = base_nca
            .sections
            .iter()
            .find(|s| s.index == base_section_index)
            .ok_or(NcaError::NoSection)?;
        let patch_sec = patch_nca
            .sections
            .iter()
            .find(|s| s.index == patch_section_index)
            .ok_or(NcaError::NoSection)?;
        let patch_info = patch_sec
            .patch_info
            .ok_or(NcaError::UnsupportedEncryption)?;

        patch_info.validate(patch_sec.size)?;

        let reloc_abs = patch_sec
            .offset
            .checked_add(patch_info.relocation_offset)
            .ok_or(NcaError::Truncated)?;
        let enc_abs = patch_sec
            .offset
            .checked_add(patch_info.encryption_offset)
            .ok_or(NcaError::Truncated)?;

        let reloc_bytes = read_to_vec(
            reloc_abs,
            patch_info.relocation_size,
            &mut read_patch_plaintext,
        )?;
        let enc_bytes = read_to_vec(
            enc_abs,
            patch_info.encryption_size,
            &mut read_patch_plaintext,
        )?;

        let reloc_count =
            (patch_info.relocation_entry_count > 0).then_some(patch_info.relocation_entry_count);
        let enc_count =
            (patch_info.encryption_entry_count > 0).then_some(patch_info.encryption_entry_count);
        Self::from_tree_bytes(
            patch_nca,
            patch_section_index,
            base_nca,
            base_section_index,
            base_sec.offset,
            patch_sec.offset,
            patch_sec.section_ctr_raw(),
            patch_sec.data_offset,
            patch_sec.data_size,
            reloc_count,
            enc_count,
            &reloc_bytes,
            &enc_bytes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_tree_bytes(
        patch_nca: &Nca,
        patch_section_index: usize,
        base_nca: &Nca,
        base_section_index: usize,
        base_section_offset: u64,
        patch_section_offset: u64,
        patch_section_ctr: u64,
        fs_data_offset: u64,
        fs_data_size: u64,
        reloc_entry_count: Option<u32>,
        enc_entry_count: Option<u32>,
        reloc_bytes: &[u8],
        enc_bytes: &[u8],
    ) -> Result<Self, NcaError> {
        let relocation = ParsedTree::parse_with_entry_count(
            reloc_bytes,
            INDIRECT_ENTRY_SIZE,
            reloc_entry_count,
            |raw| {
                Some(IndirectEntry {
                    virtual_offset: read_u64(raw, 0)?,
                    physical_offset: read_u64(raw, 8)?,
                    storage_index: read_u32(raw, 16)?,
                })
            },
        )?;

        let encryption = ParsedTree::parse_with_entry_count(
            enc_bytes,
            CTR_EX_ENTRY_SIZE,
            enc_entry_count,
            |raw| {
                Some(CtrExEntry {
                    offset: read_u64(raw, 0)?,
                    encryption_value: *raw.get(8)?,
                    generation: read_u32(raw, 12)?,
                })
            },
        )?;

        Ok(Self {
            base_nca: base_nca.clone(),
            base_section_index,
            base_section_offset,
            patch_nca: patch_nca.clone(),
            patch_section_index,
            patch_section_offset,
            patch_section_ctr,
            patch_body_key: *patch_nca.body_key_bytes(),
            fs_data_offset,
            fs_data_size,
            relocation,
            encryption,
        })
    }

    /// Byte offset of the base NCA's patched section within the base NCA image.
    #[must_use]
    pub const fn base_section_offset(&self) -> u64 {
        self.base_section_offset
    }

    /// Byte offset of the patch NCA's BKTR section within the patch NCA image.
    #[must_use]
    pub const fn patch_section_offset(&self) -> u64 {
        self.patch_section_offset
    }

    /// Size of the patched file-system data (`RomFS`) in bytes.
    #[must_use]
    pub const fn fs_size(&self) -> u64 {
        self.fs_data_size
    }

    /// Returns the number of relocation entries parsed from the BKTR tree.
    #[must_use]
    pub fn relocation_entry_count(&self) -> usize {
        self.relocation.entries.len()
    }

    /// Returns the number of encryption entries parsed from the BKTR tree.
    #[must_use]
    pub fn encryption_entry_count(&self) -> usize {
        self.encryption.entries.len()
    }

    /// Reads `[offset, offset + buf.len())` of the patched `RomFS` (past the
    /// IVFC `data_offset`), transparently routing each sub-range through the
    /// BKTR relocation tree to either `base_data` or `patch_data` (decrypted
    /// with the BKTR encryption tree's per-range CTR generation).
    ///
    /// # Errors
    ///
    /// Returns [`NcaError`] if the requested range exceeds the patched section
    /// or underlying NCA data is truncated.
    pub fn read_fs_range(
        &self,
        base_data: &[u8],
        patch_data: &[u8],
        offset: u64,
        buf: &mut [u8],
    ) -> Result<(), NcaError> {
        self.read_fs_range_with_readers(
            offset,
            buf,
            |phys, out| self.read_base_nca_range(base_data, phys, out),
            |phys, out| self.read_patch_ctrex_range(patch_data, phys, out),
        )
    }

    /// Reads `[offset, offset + buf.len())` of the patched `RomFS` using caller-
    /// supplied section-relative plaintext readers for storage 0 (base) and
    /// storage 1 (patch). Enables seamless BKTR layering over plaintext `.ncz`
    /// streams as well as encrypted `.nca` slices.
    ///
    /// # Errors
    ///
    /// Returns [`NcaError`] if the range exceeds the patched section or either
    /// underlying reader returns an error.
    pub fn read_fs_range_with_readers<FB, FP>(
        &self,
        offset: u64,
        buf: &mut [u8],
        mut read_base_section: FB,
        mut read_patch_section: FP,
    ) -> Result<(), NcaError>
    where
        FB: FnMut(u64, &mut [u8]) -> Result<(), NcaError>,
        FP: FnMut(u64, &mut [u8]) -> Result<(), NcaError>,
    {
        let len = u64::try_from(buf.len()).map_err(|_| NcaError::Truncated)?;
        let end = offset.checked_add(len).ok_or(NcaError::Truncated)?;
        if end > self.fs_data_size {
            return Err(NcaError::Truncated);
        }
        let mut virt = self
            .fs_data_offset
            .checked_add(offset)
            .ok_or(NcaError::Truncated)?;
        let mut written = 0usize;
        while written < buf.len() {
            let idx = find_entry_index(&self.relocation.entries, |e| e.virtual_offset, virt)
                .ok_or(NcaError::Truncated)?;
            let entry = self.relocation.entries[idx];
            let next_virt = self
                .relocation
                .entries
                .get(idx + 1)
                .map_or(self.relocation.end_offset, |e| e.virtual_offset);
            if virt >= next_virt {
                return Err(NcaError::Truncated);
            }
            let avail = usize::try_from(next_virt - virt).unwrap_or(usize::MAX);
            let chunk = (buf.len() - written).min(avail);
            let phys = entry
                .physical_offset
                .checked_add(virt - entry.virtual_offset)
                .ok_or(NcaError::Truncated)?;

            if entry.storage_index == 0 {
                read_base_section(phys, &mut buf[written..written + chunk])?;
            } else {
                read_patch_section(phys, &mut buf[written..written + chunk])?;
            }

            written += chunk;
            virt = virt.checked_add(chunk as u64).ok_or(NcaError::Truncated)?;
        }
        Ok(())
    }

    /// Reads section-relative plaintext bytes from an encrypted base `.nca`.
    ///
    /// # Errors
    ///
    /// Returns [`NcaError`] if the read is out of bounds.
    pub fn read_base_nca_range(
        &self,
        base_data: &[u8],
        phys: u64,
        buf: &mut [u8],
    ) -> Result<(), NcaError> {
        self.base_nca
            .read_section_raw_range(base_data, self.base_section_index, phys, buf)
    }

    /// Reads section-relative physical bytes from an encrypted patch `.nca`
    /// through `AesCtrExStorage`, applying the per-entry CTR `generation`.
    ///
    /// # Errors
    ///
    /// Returns [`NcaError`] if the encryption tree or NCA data is truncated.
    pub fn read_patch_ctrex_range(
        &self,
        patch_data: &[u8],
        phys: u64,
        buf: &mut [u8],
    ) -> Result<(), NcaError> {
        decrypt_ctrex_range(
            &self.encryption,
            &self.patch_body_key,
            self.patch_section_ctr,
            self.patch_section_offset,
            patch_data,
            phys,
            buf,
        )
    }

    /// Reference to the underlying patch NCA metadata.
    #[must_use]
    pub const fn patch_nca(&self) -> &Nca {
        &self.patch_nca
    }

    /// Patch section index.
    #[must_use]
    pub const fn patch_section_index(&self) -> usize {
        self.patch_section_index
    }
}

/// Decrypts `[phys, phys + buf.len())` within a patch section using the parsed
/// `AesCtrExStorage` encryption bucket tree.
fn decrypt_ctrex_range(
    encryption: &ParsedTree<CtrExEntry>,
    patch_body_key: &[u8; 16],
    patch_section_ctr: u64,
    patch_section_offset: u64,
    patch_data: &[u8],
    mut phys: u64,
    buf: &mut [u8],
) -> Result<(), NcaError> {
    // Small reads arrive in bulk from `RomFS`, so expand the key once per call
    // and give every fragment its own counter.
    let cipher = Aes128::new(patch_body_key.into());
    let mut written = 0usize;
    while written < buf.len() {
        let idx =
            find_entry_index(&encryption.entries, |e| e.offset, phys).ok_or(NcaError::Truncated)?;
        let entry = encryption.entries[idx];
        let next_off = encryption
            .entries
            .get(idx + 1)
            .map_or(encryption.end_offset, |e| e.offset);
        if phys >= next_off {
            return Err(NcaError::Truncated);
        }
        let avail = usize::try_from(next_off - phys).unwrap_or(usize::MAX);
        let chunk = (buf.len() - written).min(avail);

        let abs = patch_section_offset
            .checked_add(phys)
            .ok_or(NcaError::Truncated)?;
        if entry.encryption_value != 0 {
            // `Encryption::NotEncrypted` (`1`, or any non-zero value): plaintext
            // range inside the patch NCA (copied verbatim without AES-CTR).
            let start = usize::try_from(abs).map_err(|_| NcaError::Truncated)?;
            let stop = start.checked_add(chunk).ok_or(NcaError::Truncated)?;
            let src = patch_data.get(start..stop).ok_or(NcaError::Truncated)?;
            buf[written..written + chunk].copy_from_slice(src);
        } else {
            // `Encryption::Encrypted` (`0`): AES-128-CTR where counter upper
            // 32 bits = section secure_value (high 32 bits of section_ctr) and
            // lower 32 bits = per-entry `generation`.
            let ctr_upper =
                (patch_section_ctr & 0xFFFF_FFFF_0000_0000) | u64::from(entry.generation);
            ctr_read_exact(
                &cipher,
                ctr_upper,
                patch_data,
                abs,
                &mut buf[written..written + chunk],
            )?;
        }

        written += chunk;
        phys = phys.checked_add(chunk as u64).ok_or(NcaError::Truncated)?;
    }
    Ok(())
}

/// Binary searches sorted BKTR entries for the last entry whose key is `<= target`.
fn find_entry_index<T>(entries: &[T], key: impl Fn(&T) -> u64, target: u64) -> Option<usize> {
    if entries.is_empty() {
        return None;
    }
    let pos = entries.partition_point(|e| key(e) <= target);
    pos.checked_sub(1)
}

/// Compression-info metadata parsed from `NcaFsHeader + 0x178` (`0x28` bytes,
/// FW 14.0.0+ `NcaCompressionInfo`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompressionInfo {
    /// FS-data-relative byte offset of the compression `BucketTree`.
    pub table_offset: u64,
    /// Size in bytes of the compression `BucketTree`.
    pub table_size: u64,
    /// Number of entries recorded in the compression `BucketTree::Header` (`+0x18`).
    pub entry_count: u32,
}

impl CompressionInfo {
    /// Parses `NcaCompressionInfo` from `fs_header[0x178..0x1A0]`.
    #[must_use]
    pub fn parse(slice: &[u8]) -> Option<Self> {
        if slice.len() < 0x20 {
            return None;
        }
        let table_offset = read_u64(slice, 0x00)?;
        let table_size = read_u64(slice, 0x08)?;
        if table_size == 0 || !is_valid_bktr_header(&slice[0x10..0x20]) {
            return None;
        }
        let entry_count = read_u32(slice, 0x18)?;
        Some(Self {
            table_offset,
            table_size,
            entry_count,
        })
    }
}

/// One entry in a `CompressedStorage` bucket tree (`0x18` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompressedEntry {
    /// Uncompressed FS-data-relative byte offset.
    pub virtual_offset: u64,
    /// Compressed FS-data-relative byte offset (inside `[0..table_offset)`).
    pub physical_offset: u64,
    /// Compression algorithm (`0` = None, `1` = Zeroed, `3` = LZ4).
    pub compression_type: u8,
    /// Compression level recorded by the packer.
    pub compression_level: i8,
    /// Compressed payload size in bytes.
    pub physical_size: u32,
}

#[derive(Debug)]
struct CompressedBlockSlot {
    block_index: usize,
    data: Vec<u8>,
    referenced: bool,
}

/// O(1) clock-eviction cache of decompressed LZ4 blocks for [`CompressedSection`].
#[derive(Debug, Default)]
pub struct CompressedBlockCache {
    entries: Vec<CompressedBlockSlot>,
    index: std::collections::HashMap<usize, usize>,
    hand: usize,
}

impl CompressedBlockCache {
    const CAPACITY: usize = 128;

    fn get(&mut self, block_index: usize) -> Option<&[u8]> {
        let &slot_idx = self.index.get(&block_index)?;
        let slot = self.entries.get_mut(slot_idx)?;
        slot.referenced = true;
        Some(slot.data.as_slice())
    }

    fn insert(&mut self, block_index: usize, data: Vec<u8>) -> &[u8] {
        let out_idx = if let Some(&slot_idx) = self.index.get(&block_index) {
            if let Some(slot) = self.entries.get_mut(slot_idx) {
                slot.data = data;
                slot.referenced = true;
                Some(slot_idx)
            } else {
                None
            }
        } else if self.entries.len() < Self::CAPACITY {
            let slot_idx = self.entries.len();
            self.entries.push(CompressedBlockSlot {
                block_index,
                data,
                referenced: true,
            });
            self.index.insert(block_index, slot_idx);
            Some(slot_idx)
        } else {
            let len = self.entries.len();
            let victim = loop {
                let idx = self.hand % len;
                self.hand = (idx + 1) % len;
                if let Some(slot) = self.entries.get_mut(idx) {
                    if slot.referenced {
                        slot.referenced = false;
                    } else {
                        break idx;
                    }
                } else {
                    break 0;
                }
            };
            if let Some(slot) = self.entries.get_mut(victim) {
                self.index.remove(&slot.block_index);
                slot.block_index = block_index;
                slot.data = data;
                slot.referenced = true;
                self.index.insert(block_index, victim);
                Some(victim)
            } else {
                None
            }
        };
        out_idx
            .and_then(|idx| self.entries.get(idx))
            .map_or(&[], |s| s.data.as_slice())
    }
}

/// Parsed compression bucket tree for an FW 14.0.0+ LZ4-compressed NCA section.
/// Mirrors C# `LibHac.FsSystem.CompressedStorage`.
#[derive(Debug, Clone)]
pub struct CompressedSection {
    section_index: usize,
    /// End of the compressed data, where the bucket tree starts.
    data_end: u64,
    table: ParsedTree<CompressedEntry>,
}

impl CompressedSection {
    /// Parses the compression bucket tree using an arbitrary FS-data-relative
    /// reader closure (supports standard CTR/XTS/None NCA sections as well as
    /// BKTR-layered sections).
    ///
    /// # Errors
    ///
    /// Returns [`NcaError`] if reading or parsing the compression table fails.
    pub fn open_with_reader(
        section_index: usize,
        info: CompressionInfo,
        read_raw: impl FnMut(u64, &mut [u8]) -> Result<(), NcaError>,
    ) -> Result<Self, NcaError> {
        let table_bytes = read_to_vec(info.table_offset, info.table_size, read_raw)?;
        let entry_count = (info.entry_count > 0).then_some(info.entry_count);
        let table = ParsedTree::parse_with_entry_count(
            &table_bytes,
            COMPRESSED_ENTRY_SIZE,
            entry_count,
            |raw| {
                Some(CompressedEntry {
                    virtual_offset: read_u64(raw, 0)?,
                    physical_offset: read_u64(raw, 8)?,
                    compression_type: raw[16],
                    compression_level: i8::from_le_bytes([raw[17]]),
                    physical_size: read_u32(raw, 20)?,
                })
            },
        )?;
        Ok(Self {
            section_index,
            data_end: info.table_offset,
            table,
        })
    }

    /// Parses the compression bucket tree from an NCA section.
    ///
    /// # Errors
    ///
    /// Returns [`NcaError`] if the section is missing, has no compression info,
    /// or its compression table is truncated.
    pub fn open(nca: &Nca, data: &[u8], section_index: usize) -> Result<Self, NcaError> {
        let section = nca
            .sections
            .iter()
            .find(|s| s.index == section_index)
            .ok_or(NcaError::NoSection)?;
        let info = section
            .compression_info
            .ok_or(NcaError::UnsupportedEncryption)?;
        Self::open_with_reader(section_index, info, |off, buf| {
            nca.read_section_fs_raw_range(data, section_index, off, buf)
        })
    }

    /// Uncompressed logical file-system size in bytes (`BucketTree.EndOffset`).
    #[must_use]
    pub const fn fs_size(&self) -> u64 {
        self.table.end_offset
    }

    /// Number of compression entries in the bucket tree.
    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.table.entries.len()
    }

    /// Reads uncompressed FS bytes `[offset, offset + buf.len())` from `nca`
    /// using `cache` to avoid re-decompressing hot LZ4 blocks.
    ///
    /// # Errors
    ///
    /// Returns [`NcaError`] if the range is out of bounds, decompression fails,
    /// or an unsupported compression algorithm is encountered.
    pub fn read_fs_range_cached(
        &self,
        nca: &Nca,
        data: &[u8],
        offset: u64,
        buf: &mut [u8],
        cache: &mut CompressedBlockCache,
    ) -> Result<(), NcaError> {
        self.read_range_with_reader(offset, buf, cache, |off, out| {
            nca.read_section_fs_raw_range(data, self.section_index, off, out)
        })
    }

    /// Reads uncompressed FS bytes `[offset, offset + buf.len())` via `read_raw`.
    ///
    /// # Errors
    ///
    /// Returns [`NcaError`] if the range is out of bounds, decompression fails,
    /// or an unsupported compression algorithm is encountered.
    pub fn read_range_with_reader(
        &self,
        offset: u64,
        buf: &mut [u8],
        cache: &mut CompressedBlockCache,
        mut read_raw: impl FnMut(u64, &mut [u8]) -> Result<(), NcaError>,
    ) -> Result<(), NcaError> {
        let len = u64::try_from(buf.len()).map_err(|_| NcaError::Truncated)?;
        let end = offset.checked_add(len).ok_or(NcaError::Truncated)?;
        if end > self.table.end_offset {
            return Err(NcaError::Truncated);
        }
        let mut virt = offset;
        let mut written = 0usize;
        while written < buf.len() {
            let idx = find_entry_index(&self.table.entries, |e| e.virtual_offset, virt)
                .ok_or(NcaError::Truncated)?;
            let entry = self.table.entries[idx];
            let next_virt = self
                .table
                .entries
                .get(idx + 1)
                .map_or(self.table.end_offset, |e| e.virtual_offset);
            if virt >= next_virt {
                return Err(NcaError::Truncated);
            }
            let in_block =
                usize::try_from(virt - entry.virtual_offset).map_err(|_| NcaError::Truncated)?;
            let avail = usize::try_from(next_virt - virt).unwrap_or(usize::MAX);
            let chunk = (buf.len() - written).min(avail);
            match entry.compression_type {
                // 0 = None (stored uncompressed verbatim).
                0 => {
                    let phys = entry
                        .physical_offset
                        .checked_add(virt - entry.virtual_offset)
                        .ok_or(NcaError::Truncated)?;
                    read_raw(phys, &mut buf[written..written + chunk])?;
                }
                // 1 = Zeroed.
                1 => {
                    buf[written..written + chunk].fill(0);
                }
                // 3 = LZ4 raw block.
                3 => {
                    let slice = if let Some(cached) = cache.get(idx) {
                        cached
                    } else {
                        let comp_len = usize::try_from(entry.physical_size)
                            .map_err(|_| NcaError::Truncated)?;
                        let block_virt_len = usize::try_from(next_virt - entry.virtual_offset)
                            .map_err(|_| NcaError::Truncated)?;
                        // Both lengths are untrusted and sized allocations.
                        let in_data = entry
                            .physical_offset
                            .checked_add(u64::from(entry.physical_size))
                            .is_some_and(|end| end <= self.data_end);
                        if !in_data || block_virt_len > comp_len.saturating_mul(LZ4_MAX_RATIO) {
                            return Err(NcaError::Truncated);
                        }
                        let compressed = read_to_vec(
                            entry.physical_offset,
                            u64::from(entry.physical_size),
                            &mut read_raw,
                        )?;
                        let decompressed = lz4_flex::block::decompress(&compressed, block_virt_len)
                            .map_err(|_| NcaError::Truncated)?;
                        cache.insert(idx, decompressed)
                    };
                    let src = slice
                        .get(in_block..in_block + chunk)
                        .ok_or(NcaError::Truncated)?;
                    buf[written..written + chunk].copy_from_slice(src);
                }
                _ => return Err(NcaError::UnsupportedEncryption),
            }
            written += chunk;
            virt = virt.checked_add(chunk as u64).ok_or(NcaError::Truncated)?;
        }
        Ok(())
    }
}

/// Checks whether a 16-byte BKTR header slice starts with `BKTR`.
#[must_use]
pub fn is_valid_bktr_header(header: &[u8]) -> bool {
    header.len() >= HEADER_SIZE && &header[0..4] == BKTR_MAGIC
}

/// Seekable AES-128-CTR read of `out.len()` bytes starting at NCA-absolute
/// `abs`, decrypting in place in `out`.
fn ctr_read_exact(
    cipher: &Aes128,
    section_ctr: u64,
    data: &[u8],
    abs: u64,
    out: &mut [u8],
) -> Result<(), NcaError> {
    let start = usize::try_from(abs).map_err(|_| NcaError::Truncated)?;
    let stop = start.checked_add(out.len()).ok_or(NcaError::Truncated)?;
    out.copy_from_slice(data.get(start..stop).ok_or(NcaError::Truncated)?);

    let iv = (u128::from(section_ctr) << 64).to_be_bytes();
    let mut ctr = Ctr128BE::from_core(CtrCore::inner_iv_init(cipher, &iv.into()));
    // Sets the counter to `abs >> 4` and skips `abs & 0xF` keystream bytes.
    ctr.try_seek(abs).map_err(|_| NcaError::Truncated)?;
    ctr.try_apply_keystream(out)
        .map_err(|_| NcaError::Truncated)
}

#[cfg(test)]
mod tests {
    use super::{
        BktrSection, CompressedBlockCache, CompressedEntry, CompressedSection, CompressionInfo,
        CtrExEntry, IndirectEntry, NODE_SIZE, ParsedTree, PatchInfo, SparseInfo, SparseSection,
        find_entry_index, is_valid_bktr_header, read_to_vec,
    };
    use crate::crypto::aes128_ctr;
    use crate::nca::{Nca, NcaError, NcaSection};

    /// Builds `NcaFsPatchInfo` bytes with valid `BKTR` headers.
    fn patch_info_bytes(
        (reloc_offset, reloc_size, reloc_count): (u64, u64, u32),
        (enc_offset, enc_size, enc_count): (u64, u64, u32),
    ) -> [u8; 0x40] {
        let mut raw = [0u8; 0x40];
        for (base, offset, size, count) in [
            (0x00, reloc_offset, reloc_size, reloc_count),
            (0x20, enc_offset, enc_size, enc_count),
        ] {
            raw[base..base + 8].copy_from_slice(&offset.to_le_bytes());
            raw[base + 8..base + 0x10].copy_from_slice(&size.to_le_bytes());
            raw[base + 0x10..base + 0x14].copy_from_slice(b"BKTR");
            raw[base + 0x18..base + 0x1C].copy_from_slice(&count.to_le_bytes());
        }
        raw
    }

    /// An [`Nca`] whose only section has the given size and patch info.
    fn nca_with_section(size: u64, patch_info: Option<PatchInfo>) -> Nca {
        let mut nca = Nca::test_dummy([0x42; 16]);
        let mut section = NcaSection::test_dummy(size);
        section.patch_info = patch_info;
        nca.sections.push(section);
        nca
    }

    #[test]
    fn patch_info_rejects_non_empty_trees_without_magic() {
        let good = patch_info_bytes((0, 0x8000, 3), (0x8000, 0x8000, 2));
        let info = PatchInfo::parse(&good).unwrap();
        assert_eq!(info.relocation_entry_count, 3);
        assert_eq!(info.encryption_entry_count, 2);

        for magic_at in [0x10, 0x30] {
            let mut bad = good;
            bad[magic_at..magic_at + 4].copy_from_slice(b"XXXX");
            assert_eq!(PatchInfo::parse(&bad), None, "magic at {magic_at:#x}");
        }

        // An absent tree has no header to check.
        let mut only_encryption = good;
        only_encryption[..0x20].fill(0);
        let info = PatchInfo::parse(&only_encryption).unwrap();
        assert_eq!(info.relocation_size, 0);
        assert_eq!(info.encryption_entry_count, 2);
        assert_eq!(PatchInfo::parse(&[0u8; 0x40]), None);
    }

    #[test]
    fn bktr_open_rejects_trees_outside_the_section() {
        const SECTION: u64 = 0x1_0000;
        let base = nca_with_section(SECTION, None);
        let ok = (0, 0x8000, 1);
        for (reloc, enc) in [
            ((0, u64::MAX, 1), ok),
            ((u64::MAX, 0x8000, 1), ok),
            ((SECTION - 0x7FFF, 0x8000, 1), ok),
            ((0, 1 << 40, 1), ok),
            (ok, (0, u64::MAX, 1)),
            (ok, (1, SECTION, 1)),
            // More entries than the table has room for.
            ((0, 0x8000, 0x8000 / 0x14 + 1), ok),
            ((0, 0x8000, u32::MAX), ok),
            (ok, (0, 0x8000, 0x8000 / 0x10 + 1)),
            (ok, (0, 0x8000, u32::MAX)),
        ] {
            let info = PatchInfo::parse(&patch_info_bytes(reloc, enc));
            assert!(info.is_some());
            let patch = nca_with_section(SECTION, info);
            let opened = BktrSection::open(&patch, &vec![0u8; 0x1_0000], 0, &base, 0);
            assert_eq!(opened.unwrap_err(), NcaError::Truncated);

            let mut reads = 0;
            let opened = BktrSection::open_with_plaintext_reader(&patch, 0, &base, 0, |_, out| {
                reads += 1;
                out.fill(0);
                Ok(())
            });
            assert_eq!(opened.unwrap_err(), NcaError::Truncated);
            assert_eq!(reads, 0, "rejected before reading");
        }
    }

    #[test]
    fn oversized_tree_sizes_fail_without_reading_them_whole() {
        let data = vec![0u8; 0x1_0000];
        let mut largest = 0;
        let mut read = |off: u64, out: &mut [u8]| {
            largest = largest.max(out.len());
            let start = usize::try_from(off).map_err(|_| NcaError::Truncated)?;
            let src = data
                .get(start..start + out.len())
                .ok_or(NcaError::Truncated)?;
            out.copy_from_slice(src);
            Ok(())
        };
        for meta_size in [u64::MAX, 1 << 60, 1 << 32] {
            let sparse = SparseInfo {
                meta_offset: 0,
                meta_size,
                entry_count: 1,
                physical_offset: 0,
                generation: 0,
            };
            assert_eq!(
                SparseSection::open_with_reader(sparse, &mut read).unwrap_err(),
                NcaError::Truncated
            );
            let compression = CompressionInfo {
                table_offset: 0,
                table_size: meta_size,
                entry_count: 1,
            };
            assert_eq!(
                CompressedSection::open_with_reader(0, compression, &mut read).unwrap_err(),
                NcaError::Truncated
            );
        }
        // A readable table that declares more entries than fit in it.
        let sparse = SparseInfo {
            meta_offset: 0,
            meta_size: data.len() as u64,
            entry_count: u32::MAX,
            physical_offset: 0,
            generation: 0,
        };
        assert_eq!(
            SparseSection::open_with_reader(sparse, &mut read).unwrap_err(),
            NcaError::Truncated
        );
        assert!(largest <= super::READ_STEP);
    }

    #[test]
    fn read_to_vec_covers_ranges_longer_than_one_step() {
        let data: Vec<u8> = (0..super::READ_STEP * 2 + 5)
            .map(|i| u8::try_from(i % 253).unwrap())
            .collect();
        let out = read_to_vec(3, data.len() as u64 - 3, |off, out| {
            let start = usize::try_from(off).unwrap();
            out.copy_from_slice(&data[start..start + out.len()]);
            Ok(())
        })
        .unwrap();
        assert_eq!(out, data[3..]);
    }

    #[test]
    fn compressed_section_rejects_bogus_lz4_block_lengths() {
        let plain = vec![7u8; 4096];
        let comp = lz4_flex::block::compress(&plain);
        let comp_len = u32::try_from(comp.len()).unwrap();
        let section = |physical_offset: u64, physical_size: u32, virt_len: u64| CompressedSection {
            section_index: 0,
            data_end: comp.len() as u64,
            table: ParsedTree {
                end_offset: virt_len,
                entries: vec![CompressedEntry {
                    virtual_offset: 0,
                    physical_offset,
                    compression_type: 3,
                    compression_level: 0,
                    physical_size,
                }],
            },
        };
        let read = |section: &CompressedSection, reads: &mut usize| {
            let mut out = [0u8; 16];
            let mut cache = CompressedBlockCache::default();
            section
                .read_range_with_reader(0, &mut out, &mut cache, |off, out| {
                    *reads += 1;
                    let start = usize::try_from(off).unwrap();
                    out.copy_from_slice(&comp[start..start + out.len()]);
                    Ok(())
                })
                .map(|()| out)
        };

        let mut reads = 0;
        assert_eq!(read(&section(0, comp_len, 4096), &mut reads), Ok([7u8; 16]));
        assert_eq!(reads, 1);
        for bad in [
            section(0, u32::MAX, 4096),
            section(1, comp_len, 4096),
            section(u64::MAX, comp_len, 4096),
            section(0, comp_len, 1 << 40),
            section(0, comp_len, u64::from(comp_len) * 255 + 1),
        ] {
            assert_eq!(read(&bad, &mut reads), Err(NcaError::Truncated));
        }
        assert_eq!(reads, 1, "rejected before reading");
    }

    #[test]
    fn unaligned_ctrex_reads_across_fragments_match_reference_decryption() {
        const SECTION_OFFSET: usize = 0x130;
        let key: [u8; 16] = std::array::from_fn(|i| u8::try_from(i * 11 + 1).unwrap());
        // The low 32 bits are replaced by each entry's generation.
        let section_ctr: u64 = 0x1122_3344_DEAD_BEEF;
        let plain: Vec<u8> = (0..0x400u32)
            .map(|i| u8::try_from(i % 251).unwrap())
            .collect();
        // Fragment boundaries off the 16-byte grid, fragments shorter than one
        // AES block, and a plaintext fragment between encrypted ones.
        let fragments: [(usize, u8, u32); 7] = [
            (0x000, 0, 1),
            (0x025, 0, 0xFFFF_FFFF),
            (0x02B, 0, 3),
            (0x02C, 1, 0),
            (0x0F3, 0, 4),
            (0x200, 0, 5),
            (0x3FF, 0, 6),
        ];

        // Reference: encrypt the whole section per generation with the
        // independent one-shot helper, then take each fragment from its own.
        let mut patch_data = vec![0u8; SECTION_OFFSET + plain.len()];
        for (i, &(start, encryption_value, generation)) in fragments.iter().enumerate() {
            let end = fragments.get(i + 1).map_or(plain.len(), |f| f.0);
            let mut image = vec![0u8; SECTION_OFFSET + plain.len()];
            image[SECTION_OFFSET..].copy_from_slice(&plain);
            if encryption_value == 0 {
                let upper = (section_ctr & 0xFFFF_FFFF_0000_0000) | u64::from(generation);
                aes128_ctr(&key, &(u128::from(upper) << 64).to_be_bytes(), &mut image);
            }
            let range = SECTION_OFFSET + start..SECTION_OFFSET + end;
            patch_data[range.clone()].copy_from_slice(&image[range]);
        }

        let encryption = ParsedTree {
            end_offset: plain.len() as u64,
            entries: fragments
                .iter()
                .map(|&(start, encryption_value, generation)| CtrExEntry {
                    offset: start as u64,
                    encryption_value,
                    generation,
                })
                .collect(),
        };
        let read = |start: usize, out: &mut [u8]| {
            super::decrypt_ctrex_range(
                &encryption,
                &key,
                section_ctr,
                SECTION_OFFSET as u64,
                &patch_data,
                start as u64,
                out,
            )
        };
        for start in (0..0x40).chain(0xE0..0x110).chain(0x1F0..0x210) {
            for len in [1, 5, 15, 16, 17, 33, 0x1E0] {
                let mut out = vec![0u8; len];
                read(start, &mut out).unwrap();
                assert_eq!(out, plain[start..start + len], "{start:#x}+{len:#x}");
            }
        }
        let mut whole = vec![0u8; plain.len()];
        read(0, &mut whole).unwrap();
        assert_eq!(whole, plain);

        // Past the last fragment, and past the end of the NCA.
        assert!(read(plain.len() - 1, &mut [0u8; 2]).is_err());
        assert!(
            super::decrypt_ctrex_range(
                &encryption,
                &key,
                section_ctr,
                SECTION_OFFSET as u64,
                &patch_data[..SECTION_OFFSET + 0x10],
                0,
                &mut [0u8; 0x11],
            )
            .is_err()
        );
    }

    #[test]
    fn compressed_section_reads_uncompressed_zeroed_and_lz4_blocks() {
        // Block 0: uncompressed [0..16], Block 1: zeroed [16..32], Block 2: LZ4 [32..96].
        let block0 = b"0123456789ABCDEF".to_vec();
        let block2_plain: Vec<u8> = (0..64u8).map(|i| i % 7).collect();
        let block2_lz4 = lz4_flex::block::compress(&block2_plain);

        let mut raw = Vec::new();
        let b0_phys = 0u64;
        raw.extend_from_slice(&block0);
        let b2_phys = raw.len() as u64;
        raw.extend_from_slice(&block2_lz4);
        let table_off = raw.len() as u64;

        let mut tree = vec![0u8; NODE_SIZE * 2];
        tree[4..8].copy_from_slice(&1u32.to_le_bytes());
        tree[8..16].copy_from_slice(&96u64.to_le_bytes());
        tree[NODE_SIZE + 4..NODE_SIZE + 8].copy_from_slice(&3u32.to_le_bytes());
        tree[NODE_SIZE + 8..NODE_SIZE + 16].copy_from_slice(&96u64.to_le_bytes());

        let write_entry = |dst: &mut [u8], virt: u64, phys: u64, ty: u8, ps: u32| {
            dst[0..8].copy_from_slice(&virt.to_le_bytes());
            dst[8..16].copy_from_slice(&phys.to_le_bytes());
            dst[16] = ty;
            dst[17] = 0;
            dst[20..24].copy_from_slice(&ps.to_le_bytes());
        };
        write_entry(
            &mut tree[NODE_SIZE + 0x10..NODE_SIZE + 0x28],
            0,
            b0_phys,
            0,
            16,
        );
        write_entry(&mut tree[NODE_SIZE + 0x28..NODE_SIZE + 0x40], 16, 0, 1, 0);
        write_entry(
            &mut tree[NODE_SIZE + 0x40..NODE_SIZE + 0x58],
            32,
            b2_phys,
            3,
            u32::try_from(block2_lz4.len()).unwrap(),
        );
        raw.extend_from_slice(&tree);

        let info = CompressionInfo {
            table_offset: table_off,
            table_size: tree.len() as u64,
            entry_count: 3,
        };
        let reader = |off: u64, out: &mut [u8]| {
            let s = usize::try_from(off).unwrap();
            out.copy_from_slice(&raw[s..s + out.len()]);
            Ok(())
        };
        let comp = CompressedSection::open_with_reader(1, info, reader).unwrap();
        assert_eq!(comp.fs_size(), 96);
        assert_eq!(comp.entry_count(), 3);

        // Cross-boundary read spanning all 3 blocks + cached re-read of LZ4 block.
        let mut cache = CompressedBlockCache::default();
        let mut out = vec![0u8; 96];
        comp.read_range_with_reader(0, &mut out, &mut cache, reader)
            .unwrap();
        assert_eq!(&out[0..16], block0.as_slice());
        assert_eq!(&out[16..32], &[0u8; 16]);
        assert_eq!(&out[32..96], block2_plain.as_slice());

        let mut slice = [0u8; 10];
        comp.read_range_with_reader(40, &mut slice, &mut cache, reader)
            .unwrap();
        assert_eq!(&slice, &block2_plain[8..18]);
    }

    #[test]
    fn parses_synthetic_bucket_tree_and_binary_searches() {
        let mut data = vec![0u8; NODE_SIZE * 2];
        // L1 header: bucket_count=1, end_offset=0x2000
        data[4..8].copy_from_slice(&1u32.to_le_bytes());
        data[8..16].copy_from_slice(&0x2000u64.to_le_bytes());
        // L2 bucket 0 at NODE_SIZE: entry_count=2, end_offset=0x2000
        data[NODE_SIZE + 4..NODE_SIZE + 8].copy_from_slice(&2u32.to_le_bytes());
        data[NODE_SIZE + 8..NODE_SIZE + 16].copy_from_slice(&0x2000u64.to_le_bytes());
        // Entry 0: offset=0, gen=1
        data[NODE_SIZE + 0x10..NODE_SIZE + 0x18].copy_from_slice(&0u64.to_le_bytes());
        data[NODE_SIZE + 0x1C..NODE_SIZE + 0x20].copy_from_slice(&1u32.to_le_bytes());
        // Entry 1: offset=0x1000, gen=2
        data[NODE_SIZE + 0x20..NODE_SIZE + 0x28].copy_from_slice(&0x1000u64.to_le_bytes());
        data[NODE_SIZE + 0x2C..NODE_SIZE + 0x30].copy_from_slice(&2u32.to_le_bytes());

        let tree = ParsedTree::parse(&data, 0x10, |raw| {
            Some(CtrExEntry {
                offset: u64::from_le_bytes(raw[0..8].try_into().ok()?),
                encryption_value: raw[8],
                generation: u32::from_le_bytes(raw[12..16].try_into().ok()?),
            })
        })
        .unwrap();

        assert_eq!(tree.end_offset, 0x2000);
        assert_eq!(tree.entries.len(), 2);
        assert_eq!(tree.entries[0].encryption_value, 0);
        assert_eq!(
            find_entry_index(&tree.entries, |e| e.offset, 0x500),
            Some(0)
        );
        assert_eq!(
            find_entry_index(&tree.entries, |e| e.offset, 0x1000),
            Some(1)
        );
        assert_eq!(
            find_entry_index(&tree.entries, |e| e.offset, 0x1FFF),
            Some(1)
        );
        assert!(is_valid_bktr_header(b"BKTR\x01\0\0\0\0\0\0\0\0\0\0\0"));
        assert!(!is_valid_bktr_header(b"NOPE000000000000"));
    }

    #[test]
    fn ctrex_encryption_value_zero_decrypts_and_one_reads_plaintext() {
        use super::ctr_read_exact;
        use aes::Aes128;
        use cipher::KeyInit;

        let seed = std::process::id().to_le_bytes();
        let key: [u8; 16] =
            std::array::from_fn(|i| seed[i % 4].wrapping_add(u8::try_from(i).unwrap_or(0)));
        let secure_value: u64 = 0x1122_3344_0000_0000;
        let gen0: u32 = 7;

        let plain0 = b"ENCRYPTED_RANGE!";
        let plain1 = b"PLAINTEXT_RANGE!";
        let mut patch_data = vec![0u8; 0x200];
        // Encrypt [0x100..0x110] with CTR (secure_value | gen0, offset 0x100 >> 4).
        let mut enc0 = *plain0;
        let ctr = ((u128::from(secure_value | u64::from(gen0)) << 64) | u128::from(0x100u64 >> 4))
            .to_be_bytes();
        aes128_ctr(&key, &ctr, &mut enc0);
        patch_data[0x100..0x110].copy_from_slice(&enc0);
        // Leave [0x110..0x120] unencrypted (Encryption::NotEncrypted == 1).
        patch_data[0x110..0x120].copy_from_slice(plain1);

        let dummy_nca = Nca::test_dummy(key);
        let bktr = BktrSection {
            base_nca: dummy_nca.clone(),
            base_section_index: 0,
            base_section_offset: 0,
            patch_nca: dummy_nca,
            patch_section_index: 0,
            patch_section_offset: 0x100,
            patch_section_ctr: secure_value,
            patch_body_key: key,
            fs_data_offset: 0,
            fs_data_size: 0x20,
            relocation: ParsedTree {
                end_offset: 0x20,
                entries: vec![IndirectEntry {
                    virtual_offset: 0,
                    physical_offset: 0,
                    storage_index: 1,
                }],
            },
            encryption: ParsedTree {
                end_offset: 0x20,
                entries: vec![
                    CtrExEntry {
                        offset: 0,
                        encryption_value: 0, // Encrypted
                        generation: gen0,
                    },
                    CtrExEntry {
                        offset: 0x10,
                        encryption_value: 1, // NotEncrypted (plaintext)
                        generation: 0,
                    },
                ],
            },
        };

        let mut out = [0u8; 0x20];
        bktr.read_patch_ctrex_range(&patch_data, 0, &mut out)
            .unwrap();
        assert_eq!(&out[0..0x10], plain0);
        assert_eq!(&out[0x10..0x20], plain1);

        // Sanity check ctr_read_exact helper directly too.
        let mut check = [0u8; 0x10];
        ctr_read_exact(
            &Aes128::new(&key.into()),
            secure_value | u64::from(gen0),
            &patch_data,
            0x100,
            &mut check,
        )
        .unwrap();
        assert_eq!(&check, plain0);
    }

    #[test]
    fn bucket_tree_layout_handles_single_and_two_level_trees() {
        use super::bucket_tree_layout;
        // 1-level tree: 0x14-byte IndirectEntry => 818 entries/node; 100 entries => 1 bucket, 0 L2 nodes.
        assert_eq!(bucket_tree_layout(0x14, 100), (NODE_SIZE, 1));
        // Exactly 2046 buckets fits in L1 with 0 L2 nodes.
        assert_eq!(bucket_tree_layout(0x14, 2046 * 818), (NODE_SIZE, 2046));
        // 2047 buckets spills into L2 (1 L2 node => entry storage starts at 2 * NODE_SIZE).
        assert_eq!(
            bucket_tree_layout(0x14, 2046 * 818 + 1),
            (2 * NODE_SIZE, 2047)
        );
        // CompressedEntry (0x18 bytes => 682 entries/node): 2047 buckets => 2 * NODE_SIZE.
        assert_eq!(
            bucket_tree_layout(0x18, 2046 * 682 + 1),
            (2 * NODE_SIZE, 2047)
        );
    }
}
