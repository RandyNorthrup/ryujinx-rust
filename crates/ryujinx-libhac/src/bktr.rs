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

use crate::crypto::aes128_ctr;
use crate::fs::{read_u32, read_u64};
use crate::nca::{Nca, NcaError};

/// Bucket tree node size on Nintendo Switch (`16 KiB`).
pub const NODE_SIZE: usize = 0x4000;
/// Size of the BKTR tree header embedded in `NcaFsPatchInfo` (`0x10` bytes).
pub const HEADER_SIZE: usize = 0x10;
/// Magic bytes of a BKTR header.
const BKTR_MAGIC: &[u8; 4] = b"BKTR";

/// Patch-info metadata parsed from `NcaFsHeader + 0x100` (`0x40` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatchInfo {
    /// Section-relative byte offset of the relocation (`IndirectStorage`) tree.
    pub relocation_offset: u64,
    /// Size in bytes of the relocation tree.
    pub relocation_size: u64,
    /// Section-relative byte offset of the encryption (`AesCtrExStorage`) tree.
    pub encryption_offset: u64,
    /// Size in bytes of the encryption tree.
    pub encryption_size: u64,
}

impl PatchInfo {
    /// Parses `NcaFsPatchInfo` from `fs_header[0x100..0x140]`.
    #[must_use]
    pub fn parse(slice: &[u8]) -> Option<Self> {
        if slice.len() < 0x40 {
            return None;
        }
        let relocation_offset = read_u64(slice, 0x00)?;
        let relocation_size = read_u64(slice, 0x08)?;
        let encryption_offset = read_u64(slice, 0x20)?;
        let encryption_size = read_u64(slice, 0x28)?;
        if relocation_size == 0 && encryption_size == 0 {
            return None;
        }
        Some(Self {
            relocation_offset,
            relocation_size,
            encryption_offset,
            encryption_size,
        })
    }
}

/// One entry in an `AesCtrExStorage` encryption bucket tree (`0x10` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CtrExEntry {
    /// Section-relative byte offset where this generation starts.
    pub offset: u64,
    /// Per-range CTR generation (placed into counter bytes `4..8` big-endian).
    pub generation: u32,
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

impl<T: Copy> ParsedTree<T> {
    fn parse(
        data: &[u8],
        entry_size: usize,
        parse_entry: impl Fn(&[u8]) -> Option<T>,
    ) -> Result<Self, NcaError> {
        if data.len() < NODE_SIZE {
            return Err(NcaError::Truncated);
        }
        // Node header (L1 offset table) at byte 0:
        // +0x00: unused u32, +0x04: bucket_count u32, +0x08: end_offset u64.
        let bucket_count = read_u32(data, 4).ok_or(NcaError::Truncated)? as usize;
        let end_offset = read_u64(data, 8).ok_or(NcaError::Truncated)?;

        let mut entries = Vec::new();
        for b in 0..bucket_count {
            let bucket_off = NODE_SIZE
                .checked_add(b.checked_mul(NODE_SIZE).ok_or(NcaError::Truncated)?)
                .ok_or(NcaError::Truncated)?;
            let bucket = data
                .get(bucket_off..bucket_off + NODE_SIZE)
                .ok_or(NcaError::Truncated)?;
            let count = read_u32(bucket, 4).ok_or(NcaError::Truncated)? as usize;
            let entries_start = 0x10usize;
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

        // Decrypt the relocation and encryption BKTR trees using AES-CTR with
        // the section's base counter at their NCA-absolute offsets.
        let reloc_bytes = decrypt_ctr_slice(
            patch_nca.body_key_bytes(),
            patch_sec.section_ctr_raw(),
            patch_data,
            patch_sec
                .offset
                .checked_add(patch_info.relocation_offset)
                .ok_or(NcaError::Truncated)?,
            patch_info.relocation_size,
        )?;
        let enc_bytes = decrypt_ctr_slice(
            patch_nca.body_key_bytes(),
            patch_sec.section_ctr_raw(),
            patch_data,
            patch_sec
                .offset
                .checked_add(patch_info.encryption_offset)
                .ok_or(NcaError::Truncated)?,
            patch_info.encryption_size,
        )?;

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
            &reloc_bytes,
            &enc_bytes,
        )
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

        let reloc_len =
            usize::try_from(patch_info.relocation_size).map_err(|_| NcaError::Truncated)?;
        let enc_len =
            usize::try_from(patch_info.encryption_size).map_err(|_| NcaError::Truncated)?;
        let reloc_abs = patch_sec
            .offset
            .checked_add(patch_info.relocation_offset)
            .ok_or(NcaError::Truncated)?;
        let enc_abs = patch_sec
            .offset
            .checked_add(patch_info.encryption_offset)
            .ok_or(NcaError::Truncated)?;

        let mut reloc_bytes = vec![0u8; reloc_len];
        read_patch_plaintext(reloc_abs, &mut reloc_bytes)?;
        let mut enc_bytes = vec![0u8; enc_len];
        read_patch_plaintext(enc_abs, &mut enc_bytes)?;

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
        reloc_bytes: &[u8],
        enc_bytes: &[u8],
    ) -> Result<Self, NcaError> {
        let relocation = ParsedTree::parse(reloc_bytes, 0x14, |raw| {
            Some(IndirectEntry {
                virtual_offset: read_u64(raw, 0)?,
                physical_offset: read_u64(raw, 8)?,
                storage_index: read_u32(raw, 16)?,
            })
        })?;

        let encryption = ParsedTree::parse(enc_bytes, 0x10, |raw| {
            Some(CtrExEntry {
                offset: read_u64(raw, 0)?,
                generation: read_u32(raw, 12)?,
            })
        })?;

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
        mut phys: u64,
        buf: &mut [u8],
    ) -> Result<(), NcaError> {
        let mut written = 0usize;
        while written < buf.len() {
            let idx = find_entry_index(&self.encryption.entries, |e| e.offset, phys)
                .ok_or(NcaError::Truncated)?;
            let entry = self.encryption.entries[idx];
            let next_off = self
                .encryption
                .entries
                .get(idx + 1)
                .map_or(self.encryption.end_offset, |e| e.offset);
            if phys >= next_off {
                return Err(NcaError::Truncated);
            }
            let avail = usize::try_from(next_off - phys).unwrap_or(usize::MAX);
            let chunk = (buf.len() - written).min(avail);

            let abs = self
                .patch_section_offset
                .checked_add(phys)
                .ok_or(NcaError::Truncated)?;
            // Counter upper 32 bits = section secure_value (high 32 bits of
            // section_ctr); lower 32 bits = per-entry `generation`.
            let ctr_upper =
                (self.patch_section_ctr & 0xFFFF_FFFF_0000_0000) | u64::from(entry.generation);
            ctr_read_exact(
                &self.patch_body_key,
                ctr_upper,
                patch_data,
                abs,
                &mut buf[written..written + chunk],
            )?;

            written += chunk;
            phys = phys.checked_add(chunk as u64).ok_or(NcaError::Truncated)?;
        }
        Ok(())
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
        Some(Self {
            table_offset,
            table_size,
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

/// Small LRU cache of decompressed LZ4 blocks for [`CompressedSection`].
#[derive(Debug, Default)]
pub struct CompressedBlockCache {
    slots: Vec<(usize, Vec<u8>)>,
}

impl CompressedBlockCache {
    const CAPACITY: usize = 8;

    fn get(&mut self, block_index: usize) -> Option<&[u8]> {
        let pos = self.slots.iter().position(|(idx, _)| *idx == block_index)?;
        if pos != 0 {
            let entry = self.slots.remove(pos);
            self.slots.insert(0, entry);
        }
        self.slots.first().map(|(_, data)| data.as_slice())
    }

    fn insert(&mut self, block_index: usize, data: Vec<u8>) -> &[u8] {
        if let Some(pos) = self.slots.iter().position(|(idx, _)| *idx == block_index) {
            self.slots.remove(pos);
        } else if self.slots.len() >= Self::CAPACITY {
            self.slots.pop();
        }
        self.slots.insert(0, (block_index, data));
        &self.slots[0].1
    }
}

/// Parsed compression bucket tree for an FW 14.0.0+ LZ4-compressed NCA section.
/// Mirrors C# `LibHac.FsSystem.CompressedStorage`.
#[derive(Debug, Clone)]
pub struct CompressedSection {
    section_index: usize,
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
        mut read_raw: impl FnMut(u64, &mut [u8]) -> Result<(), NcaError>,
    ) -> Result<Self, NcaError> {
        let table_len = usize::try_from(info.table_size).map_err(|_| NcaError::Truncated)?;
        let mut table_bytes = vec![0u8; table_len];
        read_raw(info.table_offset, &mut table_bytes)?;
        let table = ParsedTree::parse(&table_bytes, 0x18, |raw| {
            Some(CompressedEntry {
                virtual_offset: read_u64(raw, 0)?,
                physical_offset: read_u64(raw, 8)?,
                compression_type: raw[16],
                compression_level: i8::from_le_bytes([raw[17]]),
                physical_size: read_u32(raw, 20)?,
            })
        })?;
        Ok(Self {
            section_index,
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
            nca.read_section_fs_range(data, section_index, off, buf)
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
            nca.read_section_fs_range(data, self.section_index, off, out)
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
                        let mut compressed = vec![0u8; comp_len];
                        read_raw(entry.physical_offset, &mut compressed)?;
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

/// Decrypts `size` bytes at NCA-absolute `abs_offset` using standard AES-128-CTR.
fn decrypt_ctr_slice(
    key: &[u8; 16],
    section_ctr: u64,
    data: &[u8],
    abs_offset: u64,
    size: u64,
) -> Result<Vec<u8>, NcaError> {
    let len = usize::try_from(size).map_err(|_| NcaError::Truncated)?;
    let mut out = vec![0u8; len];
    ctr_read_exact(key, section_ctr, data, abs_offset, &mut out)?;
    Ok(out)
}

/// Seekable AES-128-CTR read of `out.len()` bytes starting at NCA-absolute `abs`.
fn ctr_read_exact(
    key: &[u8; 16],
    section_ctr: u64,
    data: &[u8],
    abs: u64,
    out: &mut [u8],
) -> Result<(), NcaError> {
    let aligned = abs & !0xF;
    let lead = usize::try_from(abs - aligned).map_err(|_| NcaError::Truncated)?;
    let start = usize::try_from(aligned).map_err(|_| NcaError::Truncated)?;
    let total = lead.checked_add(out.len()).ok_or(NcaError::Truncated)?;
    let stop = start.checked_add(total).ok_or(NcaError::Truncated)?;
    let mut tmp = data.get(start..stop).ok_or(NcaError::Truncated)?.to_vec();
    let mut ctr = [0u8; 16];
    ctr[0..8].copy_from_slice(&section_ctr.to_be_bytes());
    ctr[8..16].copy_from_slice(&(aligned >> 4).to_be_bytes());
    aes128_ctr(key, &ctr, &mut tmp);
    out.copy_from_slice(&tmp[lead..lead + out.len()]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        CompressedBlockCache, CompressedSection, CompressionInfo, CtrExEntry, NODE_SIZE,
        ParsedTree, find_entry_index, is_valid_bktr_header,
    };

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
                generation: u32::from_le_bytes(raw[12..16].try_into().ok()?),
            })
        })
        .unwrap();

        assert_eq!(tree.end_offset, 0x2000);
        assert_eq!(tree.entries.len(), 2);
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
}
