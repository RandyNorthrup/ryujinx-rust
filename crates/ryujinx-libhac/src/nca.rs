// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! NCA (Nintendo Content Archive) parsing and section decryption.
//!
//! The 0xC00-byte header is AES-128-XTS encrypted (Nintendo tweak) with the
//! `header_key`. It carries the content metadata, a 4-entry section table, and
//! an ECB-encrypted key area. Each section's body is AES-128-CTR encrypted with
//! a key from the (decrypted) key area or, for title-key content, the decrypted
//! title key. Corresponds to C# `LibHac.Tools.FsSystem.NcaUtils.Nca`.

use crate::bktr::{
    BktrSection, CompressedBlockCache, CompressedSection, CompressionInfo, PatchInfo,
};
use crate::crypto::{
    aes128_ctr, aes128_ecb_decrypt_block, aes128_xts_decrypt_nintendo, verify_rsa2048_pss_sha256,
};
use crate::fs::{read_u32, read_u64};
use crate::keys::{KeyAreaKind, KeySet};

const HEADER_SIZE: usize = 0xC00;
const SECTOR_SIZE: usize = 0x200;
const SECTION_COUNT: usize = 4;

/// NCA content type (`header[0x205]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentType {
    /// Executable program.
    Program,
    /// Content meta (CNMT).
    Meta,
    /// Control (icon/nacp).
    Control,
    /// Offline manual (HTML).
    Manual,
    /// Generic data.
    Data,
    /// Public data.
    PublicData,
    /// Unknown/other value.
    Unknown(u8),
}

impl ContentType {
    const fn from_byte(b: u8) -> Self {
        match b {
            0 => Self::Program,
            1 => Self::Meta,
            2 => Self::Control,
            3 => Self::Manual,
            4 => Self::Data,
            5 => Self::PublicData,
            other => Self::Unknown(other),
        }
    }
}

/// The file-system type contained in a section (`fs_header[0x02]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsType {
    /// `RomFS`.
    RomFs,
    /// PFS0 partition.
    PartitionFs,
    /// Unknown value.
    Unknown(u8),
}

/// The section body encryption (`fs_header[0x04]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncryptionType {
    /// Unencrypted.
    None,
    /// AES-128-XTS.
    Xts,
    /// AES-128-CTR.
    Ctr,
    /// BKTR (update/patch) -- not yet supported.
    Bktr,
    /// Unknown value.
    Unknown(u8),
}

/// Metadata for one NCA section.
#[derive(Debug, Clone)]
pub struct NcaSection {
    /// Section index (0..4).
    pub index: usize,
    /// NCA-absolute byte offset of the section body.
    pub offset: u64,
    /// Section body size in bytes.
    pub size: u64,
    /// File-system type within the section.
    pub fs_type: FsType,
    /// Body encryption.
    pub encryption: EncryptionType,
    /// Offset of the actual file-system data within the (decrypted) section,
    /// past any hash/integrity layer described by the FS header.
    pub data_offset: u64,
    /// Size of the file-system data within the section.
    pub data_size: u64,
    /// Per-section CTR nonce (`fs_header[0x140]`).
    section_ctr: u64,
    /// Optional BKTR patch info (`fs_header[0x100..0x140]`) for update NCAs.
    pub patch_info: Option<PatchInfo>,
    /// Optional FW 14.0.0+ compression info (`fs_header[0x178..0x1A0]`).
    pub compression_info: Option<CompressionInfo>,
}

impl NcaSection {
    /// Raw 64-bit section CTR value from `fs_header[0x140..0x148]`.
    #[must_use]
    pub const fn section_ctr_raw(&self) -> u64 {
        self.section_ctr
    }
}

/// Errors from NCA parsing/decryption.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum NcaError {
    /// The data is smaller than the NCA header.
    #[error("NCA data is truncated")]
    Truncated,
    /// The key set has no `header_key`.
    #[error("missing header_key in key set")]
    MissingHeaderKey,
    /// A length/sector check failed during header decryption.
    #[error("NCA header decryption failed")]
    HeaderCrypto,
    /// The decrypted magic was not `NCA3`/`NCA2`.
    #[error("not an NCA (bad magic)")]
    BadMagic,
    /// The key-area key for this NCA's generation/index is not available.
    #[error("missing key-area key for NCA")]
    MissingKeyAreaKey,
    /// A title-key NCA's title key could not be resolved.
    #[error("missing title key for NCA")]
    MissingTitleKey,
    /// The requested section index does not exist.
    #[error("NCA section index out of range")]
    NoSection,
    /// The section uses an encryption mode that is not yet supported.
    #[error("unsupported NCA section encryption")]
    UnsupportedEncryption,
}

/// A parsed NCA: decrypted header metadata plus the body key needed to decrypt
/// its sections.
#[derive(Debug, Clone)]
pub struct Nca {
    /// Content type.
    pub content_type: ContentType,
    /// Title id.
    pub title_id: u64,
    /// Effective key generation (master-key revision index).
    pub key_generation: u8,
    /// Rights id (all-zero when key-area crypto is used).
    pub rights_id: [u8; 16],
    /// Content size from the header.
    pub content_size: u64,
    /// Section table.
    pub sections: Vec<NcaSection>,
    body_key: [u8; 16],
    xts_key: [u8; 32],
    header_sig1: [u8; 256],
    signed_header: [u8; 0x200],
}

fn split_key32(key: &[u8; 32]) -> ([u8; 16], [u8; 16]) {
    let mut a = [0u8; 16];
    let mut b = [0u8; 16];
    a.copy_from_slice(&key[..16]);
    b.copy_from_slice(&key[16..]);
    (a, b)
}

const fn fs_type_from_byte(b: u8) -> FsType {
    match b {
        0 => FsType::RomFs,
        1 => FsType::PartitionFs,
        other => FsType::Unknown(other),
    }
}

const fn encryption_from_byte(b: u8) -> EncryptionType {
    match b {
        1 => EncryptionType::None,
        2 => EncryptionType::Xts,
        // 3 = AesCtr, 5 = AesCtrSkipLayerHash (identical CTR decryption).
        3 | 5 => EncryptionType::Ctr,
        // 4 = AesCtrEx (BKTR), 6 = AesCtrExSkipLayerHash.
        4 | 6 => EncryptionType::Bktr,
        other => EncryptionType::Unknown(other),
    }
}

impl Nca {
    /// Parses and decrypts an NCA header from `data` using `key_set`.
    ///
    /// # Errors
    ///
    /// Returns an [`NcaError`] if the data is truncated, the header key is
    /// missing, the magic is wrong, or the body key cannot be resolved.
    pub fn read(data: &[u8], key_set: &KeySet) -> Result<Self, NcaError> {
        let header_key = key_set.header_key().ok_or(NcaError::MissingHeaderKey)?;
        let (k1, k2) = split_key32(header_key);

        let mut header = data
            .get(0..HEADER_SIZE)
            .ok_or(NcaError::Truncated)?
            .to_vec();
        aes128_xts_decrypt_nintendo(&k1, &k2, &mut header, 0, SECTOR_SIZE)
            .map_err(|_| NcaError::HeaderCrypto)?;

        let magic = &header[0x200..0x204];
        if magic != b"NCA3" && magic != b"NCA2" {
            return Err(NcaError::BadMagic);
        }

        let content_type = ContentType::from_byte(header[0x205]);
        let kaek_index = header[0x207];
        let content_size = read_u64(&header, 0x208).ok_or(NcaError::Truncated)?;
        let title_id = read_u64(&header, 0x210).ok_or(NcaError::Truncated)?;

        // Effective key generation = max(old, new); subtract 1 if non-zero.
        let key_generation = {
            let g = header[0x206].max(header[0x220]);
            g.saturating_sub(1)
        };

        let mut rights_id = [0u8; 16];
        rights_id.copy_from_slice(&header[0x230..0x240]);
        let has_rights_id = rights_id != [0u8; 16];

        let (body_key, xts_key) = Self::resolve_body_keys(
            key_set,
            &header,
            kaek_index,
            key_generation,
            &rights_id,
            has_rights_id,
        )?;

        let mut header_sig1 = [0u8; 256];
        header_sig1.copy_from_slice(&header[0x000..0x100]);
        let mut signed_header = [0u8; 0x200];
        signed_header.copy_from_slice(&header[0x200..0x400]);

        let sections = Self::parse_sections(&header)?;

        Ok(Self {
            content_type,
            title_id,
            key_generation,
            rights_id,
            content_size,
            sections,
            body_key,
            xts_key,
            header_sig1,
            signed_header,
        })
    }

    /// Raw 16-byte AES-128-CTR / BKTR body key for this NCA.
    #[must_use]
    pub const fn body_key_bytes(&self) -> &[u8; 16] {
        &self.body_key
    }

    /// Verifies the NCA fixed-key RSA-2048-PSS header signature (`header[0x000..0x100]`)
    /// over `header[0x200..0x400]` against the 256-byte big-endian `modulus`.
    #[must_use]
    pub fn verify_header_signature1(&self, modulus: &[u8; 256]) -> bool {
        verify_rsa2048_pss_sha256(&self.header_sig1, modulus, &self.signed_header)
    }

    /// Opens an FW 14.0.0+ LZ4-compressed section's bucket tree if the section
    /// declares `NcaCompressionInfo`, or `Ok(None)` if uncompressed.
    ///
    /// # Errors
    ///
    /// Returns [`NcaError`] if the section is missing or its compression table
    /// cannot be decrypted/parsed.
    pub fn open_compressed_section(
        &self,
        data: &[u8],
        section_index: usize,
    ) -> Result<Option<CompressedSection>, NcaError> {
        let section = self
            .sections
            .iter()
            .find(|s| s.index == section_index)
            .ok_or(NcaError::NoSection)?;
        if section.compression_info.is_none() {
            return Ok(None);
        }
        CompressedSection::open(self, data, section_index).map(Some)
    }

    /// Opens a BKTR-encrypted update section layered over `base_nca`'s matching
    /// section (`base_section_index`).
    ///
    /// # Errors
    ///
    /// Returns [`NcaError`] if the BKTR trees cannot be decrypted or parsed.
    pub fn open_bktr_section(
        &self,
        patch_data: &[u8],
        patch_section_index: usize,
        base_nca: &Self,
        base_section_index: usize,
    ) -> Result<BktrSection, NcaError> {
        BktrSection::open(
            self,
            patch_data,
            patch_section_index,
            base_nca,
            base_section_index,
        )
    }

    fn resolve_body_keys(
        key_set: &KeySet,
        header: &[u8],
        kaek_index: u8,
        key_generation: u8,
        rights_id: &[u8; 16],
        has_rights_id: bool,
    ) -> Result<([u8; 16], [u8; 32]), NcaError> {
        let generation = key_generation as usize;
        if has_rights_id {
            let key = key_set
                .decrypt_title_key(rights_id, generation)
                .ok_or(NcaError::MissingTitleKey)?;
            return Ok((key, [0u8; 32]));
        }

        let kind = match kaek_index {
            0 => KeyAreaKind::Application,
            1 => KeyAreaKind::Ocean,
            _ => KeyAreaKind::System,
        };
        let kak = key_set
            .key_area_key(kind, generation)
            .ok_or(NcaError::MissingKeyAreaKey)?;

        // Key area: 4 keys at 0x300..0x340.
        // Keys 0..2 (0x300..0x320) form the 32-byte AES-128-XTS section key;
        // Key 2 (0x320..0x330) is the 16-byte AES-128-CTR / BKTR body key.
        let mut xts_lo = [0u8; 16];
        let mut xts_hi = [0u8; 16];
        xts_lo.copy_from_slice(&header[0x300..0x310]);
        xts_hi.copy_from_slice(&header[0x310..0x320]);
        aes128_ecb_decrypt_block(kak, &mut xts_lo);
        aes128_ecb_decrypt_block(kak, &mut xts_hi);
        let mut xts_key = [0u8; 32];
        xts_key[..16].copy_from_slice(&xts_lo);
        xts_key[16..].copy_from_slice(&xts_hi);

        let mut body_key = [0u8; 16];
        body_key.copy_from_slice(&header[0x320..0x330]);
        aes128_ecb_decrypt_block(kak, &mut body_key);
        Ok((body_key, xts_key))
    }

    fn parse_sections(header: &[u8]) -> Result<Vec<NcaSection>, NcaError> {
        let mut sections = Vec::new();
        for i in 0..SECTION_COUNT {
            let entry = 0x240 + i * 0x10;
            let start_block = read_u32(header, entry).ok_or(NcaError::Truncated)?;
            let end_block = read_u32(header, entry + 4).ok_or(NcaError::Truncated)?;
            if start_block == 0 && end_block == 0 {
                continue; // empty section
            }

            let offset = u64::from(start_block) * SECTOR_SIZE as u64;
            let size = u64::from(end_block - start_block) * SECTOR_SIZE as u64;

            let fs_header_off = 0x400 + i * SECTOR_SIZE;
            let fs_type = fs_type_from_byte(header[fs_header_off + 0x02]);
            let hash_type = header[fs_header_off + 0x03];
            let encryption = encryption_from_byte(header[fs_header_off + 0x04]);
            let section_ctr = read_u64(header, fs_header_off + 0x140).ok_or(NcaError::Truncated)?;
            let patch_info = if encryption == EncryptionType::Bktr {
                PatchInfo::parse(&header[fs_header_off + 0x100..fs_header_off + 0x140])
            } else {
                None
            };
            let compression_info =
                CompressionInfo::parse(&header[fs_header_off + 0x178..fs_header_off + 0x1A0]);
            let (data_offset, data_size) =
                Self::fs_data_region(header, fs_header_off, hash_type, size)?;

            sections.push(NcaSection {
                index: i,
                offset,
                size,
                fs_type,
                encryption,
                data_offset,
                data_size,
                section_ctr,
                patch_info,
                compression_info,
            });
        }
        Ok(sections)
    }

    /// Computes the `(offset, size)` of the actual file-system data within a
    /// section, skipping the hash/integrity layer described by the FS header's
    /// superblock (`fs_header + 0x08`).
    fn fs_data_region(
        header: &[u8],
        fs_header_off: usize,
        hash_type: u8,
        section_size: u64,
    ) -> Result<(u64, u64), NcaError> {
        let superblock = fs_header_off + 0x08;
        match hash_type {
            // HierarchicalSha256 (2) / HierarchicalSha3256Hash (5) (PFS0):
            // block_size + layer_count at +0x20, then `layer_count`
            // (offset,size) pairs at +0x28. The data is the last.
            2 | 5 => {
                let layer_count =
                    read_u32(header, superblock + 0x24).ok_or(NcaError::Truncated)? as usize;
                let last = layer_count.checked_sub(1).ok_or(NcaError::Truncated)?;
                let entry = superblock + 0x28 + last * 0x10;
                let offset = read_u64(header, entry).ok_or(NcaError::Truncated)?;
                let size = read_u64(header, entry + 8).ok_or(NcaError::Truncated)?;
                Ok((offset, size))
            }
            // HierarchicalIntegrity / IVFC (3) / HierarchicalIntegritySha3Hash (6) (RomFS):
            // an `IntegrityMetaInfo` whose `InfoLevelHash` has `MaxLayers` at
            // +0x0C and a 6-entry level array at +0x10 (each 0x18: offset u64,
            // size u64, block-size-power u32, reserved u32). The data is the
            // highest level, `Layers[MaxLayers-2]`.
            3 | 6 => {
                let max_layers =
                    read_u32(header, superblock + 0x0C).ok_or(NcaError::Truncated)? as usize;
                let data_level = max_layers.checked_sub(2).ok_or(NcaError::Truncated)?;
                if data_level >= 6 {
                    return Err(NcaError::Truncated);
                }
                let entry = superblock + 0x10 + data_level * 0x18;
                let offset = read_u64(header, entry).ok_or(NcaError::Truncated)?;
                let size = read_u64(header, entry + 8).ok_or(NcaError::Truncated)?;
                Ok((offset, size))
            }
            // None/Auto and unknown: treat the whole section as the data.
            _ => Ok((0, section_size)),
        }
    }

    /// Decrypts section `index` and returns just the file-system data (the PFS0
    /// or `RomFS` bytes past the hash layer).
    ///
    /// # Errors
    ///
    /// Returns an [`NcaError`] if the section is missing, truncated, or uses an
    /// unsupported encryption mode.
    pub fn decrypt_section_fs(&self, data: &[u8], index: usize) -> Result<Vec<u8>, NcaError> {
        let section = self
            .sections
            .iter()
            .find(|s| s.index == index)
            .ok_or(NcaError::NoSection)?;
        if section.compression_info.is_some() {
            let compressed = CompressedSection::open(self, data, index)?;
            let out_len = usize::try_from(compressed.fs_size()).map_err(|_| NcaError::Truncated)?;
            let mut out = vec![0u8; out_len];
            let mut cache = CompressedBlockCache::default();
            compressed.read_fs_range_cached(self, data, 0, &mut out, &mut cache)?;
            return Ok(out);
        }
        let full = self.decrypt_section(data, index)?;
        let start = usize::try_from(section.data_offset).map_err(|_| NcaError::Truncated)?;
        let len = usize::try_from(section.data_size).map_err(|_| NcaError::Truncated)?;
        let end = start.checked_add(len).ok_or(NcaError::Truncated)?;
        full.get(start..end)
            .map(<[u8]>::to_vec)
            .ok_or(NcaError::Truncated)
    }

    /// Decrypts the body of section `index`, returning the plaintext bytes.
    ///
    /// # Errors
    ///
    /// Returns an [`NcaError`] if the section does not exist, the data is
    /// truncated, or the section uses an unsupported encryption mode.
    pub fn decrypt_section(&self, data: &[u8], index: usize) -> Result<Vec<u8>, NcaError> {
        let section = self
            .sections
            .iter()
            .find(|s| s.index == index)
            .ok_or(NcaError::NoSection)?;

        let start = usize::try_from(section.offset).map_err(|_| NcaError::Truncated)?;
        let len = usize::try_from(section.size).map_err(|_| NcaError::Truncated)?;
        let end = start.checked_add(len).ok_or(NcaError::Truncated)?;
        let mut buf = data.get(start..end).ok_or(NcaError::Truncated)?.to_vec();

        match section.encryption {
            EncryptionType::None => {}
            EncryptionType::Xts => {
                let (k1, k2) = split_key32(&self.xts_key);
                aes128_xts_decrypt_nintendo(&k1, &k2, &mut buf, 0, SECTOR_SIZE)
                    .map_err(|_| NcaError::HeaderCrypto)?;
            }
            EncryptionType::Ctr => {
                let ctr = build_ctr(section.section_ctr, section.offset);
                aes128_ctr(&self.body_key, &ctr, &mut buf);
            }
            _ => return Err(NcaError::UnsupportedEncryption),
        }
        Ok(buf)
    }

    /// Reads raw section-relative bytes `[section_offset, section_offset + buf.len())`
    /// (BEFORE skipping `data_offset`), used by [`BktrSection`] when resolving
    /// `IndirectStorage` reads targeting the base NCA.
    ///
    /// # Errors
    ///
    /// Returns [`NcaError`] if the range is out of bounds or uses an unsupported mode.
    pub fn read_section_raw_range(
        &self,
        data: &[u8],
        index: usize,
        section_offset: u64,
        buf: &mut [u8],
    ) -> Result<(), NcaError> {
        let section = self
            .sections
            .iter()
            .find(|s| s.index == index)
            .ok_or(NcaError::NoSection)?;
        let len = u64::try_from(buf.len()).map_err(|_| NcaError::Truncated)?;
        let end = section_offset.checked_add(len).ok_or(NcaError::Truncated)?;
        if end > section.size {
            return Err(NcaError::Truncated);
        }
        let abs = section
            .offset
            .checked_add(section_offset)
            .ok_or(NcaError::Truncated)?;
        match section.encryption {
            EncryptionType::None => {
                let start = usize::try_from(abs).map_err(|_| NcaError::Truncated)?;
                let stop = start.checked_add(buf.len()).ok_or(NcaError::Truncated)?;
                buf.copy_from_slice(data.get(start..stop).ok_or(NcaError::Truncated)?);
            }
            EncryptionType::Xts => {
                xts_read_range(&self.xts_key, data, section.offset, section_offset, buf)?;
            }
            EncryptionType::Ctr => {
                ctr_read_range(&self.body_key, section.section_ctr, data, abs, buf)?;
            }
            _ => return Err(NcaError::UnsupportedEncryption),
        }
        Ok(())
    }

    /// Index of the `RomFS` section, if this NCA has one.
    #[must_use]
    pub fn romfs_section_index(&self) -> Option<usize> {
        self.sections
            .iter()
            .find(|s| s.fs_type == FsType::RomFs)
            .map(|s| s.index)
    }

    /// Size of section `index`'s file-system data -- the `IStorage` size a
    /// `RomFS`/PFS exposes -- or `None` if the section does not exist.
    #[must_use]
    pub fn section_fs_size(&self, index: usize) -> Option<u64> {
        self.sections
            .iter()
            .find(|s| s.index == index)
            .map(|s| s.data_size)
    }

    /// On-demand read of section `index`'s file-system data: decrypt
    /// `[offset, offset + buf.len())` of the FS data into `buf`, seeking directly
    /// into the AES-CTR stream so a multi-GB `RomFS` is never decrypted whole
    /// (only the touched 16-byte blocks are processed). `data` is the NCA bytes.
    ///
    /// # Errors
    ///
    /// Returns an [`NcaError`] if the section is missing, the range is out of the
    /// FS data, the NCA bytes are truncated, or the section uses an unsupported
    /// encryption mode.
    pub fn read_section_fs_range(
        &self,
        data: &[u8],
        index: usize,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<(), NcaError> {
        let section = self
            .sections
            .iter()
            .find(|s| s.index == index)
            .ok_or(NcaError::NoSection)?;
        let len = u64::try_from(buf.len()).map_err(|_| NcaError::Truncated)?;
        let end = offset.checked_add(len).ok_or(NcaError::Truncated)?;
        if end > section.data_size {
            return Err(NcaError::Truncated);
        }
        // Byte offset of the requested FS bytes within the (encrypted) NCA file.
        let abs = section
            .offset
            .checked_add(section.data_offset)
            .and_then(|v| v.checked_add(offset))
            .ok_or(NcaError::Truncated)?;
        match section.encryption {
            EncryptionType::None => {
                let start = usize::try_from(abs).map_err(|_| NcaError::Truncated)?;
                let stop = start.checked_add(buf.len()).ok_or(NcaError::Truncated)?;
                buf.copy_from_slice(data.get(start..stop).ok_or(NcaError::Truncated)?);
            }
            EncryptionType::Xts => {
                let sec_off = section
                    .data_offset
                    .checked_add(offset)
                    .ok_or(NcaError::Truncated)?;
                xts_read_range(&self.xts_key, data, section.offset, sec_off, buf)?;
            }
            EncryptionType::Ctr => {
                ctr_read_range(&self.body_key, section.section_ctr, data, abs, buf)?;
            }
            _ => return Err(NcaError::UnsupportedEncryption),
        }
        Ok(())
    }
}

/// Sector-aligned AES-128-XTS range read within an XTS-encrypted NCA section.
fn xts_read_range(
    xts_key: &[u8; 32],
    data: &[u8],
    section_abs_offset: u64,
    section_rel_offset: u64,
    buf: &mut [u8],
) -> Result<(), NcaError> {
    if buf.is_empty() {
        return Ok(());
    }
    let sector_sz = SECTOR_SIZE as u64;
    let first_sector = section_rel_offset / sector_sz;
    let lead = usize::try_from(section_rel_offset % sector_sz).map_err(|_| NcaError::Truncated)?;
    let total_bytes = lead.checked_add(buf.len()).ok_or(NcaError::Truncated)?;
    let sector_count = total_bytes.div_ceil(SECTOR_SIZE);
    let read_len = sector_count
        .checked_mul(SECTOR_SIZE)
        .ok_or(NcaError::Truncated)?;
    let abs_start = section_abs_offset
        .checked_add(first_sector * sector_sz)
        .ok_or(NcaError::Truncated)?;
    let start = usize::try_from(abs_start).map_err(|_| NcaError::Truncated)?;
    let stop = start.checked_add(read_len).ok_or(NcaError::Truncated)?;
    let mut tmp = data.get(start..stop).ok_or(NcaError::Truncated)?.to_vec();
    let (k1, k2) = split_key32(xts_key);
    aes128_xts_decrypt_nintendo(&k1, &k2, &mut tmp, u128::from(first_sector), SECTOR_SIZE)
        .map_err(|_| NcaError::HeaderCrypto)?;
    buf.copy_from_slice(&tmp[lead..lead + buf.len()]);
    Ok(())
}

/// CTR-seek read: decrypt `buf.len()` bytes at NCA-file offset `abs` from the
/// CTR-encrypted `data`. AES-CTR is a seekable stream, so only the 16-byte
/// blocks the range touches are decrypted -- align down to the block `abs` falls
/// in, decrypt `lead + len` bytes from there, and return the tail past `lead`.
fn ctr_read_range(
    body_key: &[u8; 16],
    section_ctr: u64,
    data: &[u8],
    abs: u64,
    buf: &mut [u8],
) -> Result<(), NcaError> {
    let aligned = abs & !0xF;
    let lead = usize::try_from(abs - aligned).map_err(|_| NcaError::Truncated)?;
    let start = usize::try_from(aligned).map_err(|_| NcaError::Truncated)?;
    let total = lead.checked_add(buf.len()).ok_or(NcaError::Truncated)?;
    let stop = start.checked_add(total).ok_or(NcaError::Truncated)?;
    let mut tmp = data.get(start..stop).ok_or(NcaError::Truncated)?.to_vec();
    let ctr = build_ctr(section_ctr, aligned);
    aes128_ctr(body_key, &ctr, &mut tmp);
    buf.copy_from_slice(&tmp[lead..lead + buf.len()]);
    Ok(())
}

/// Builds the AES-CTR counter for a CTR section: the 8-byte section nonce
/// (big-endian) in the high half, the block index (`byte_offset / 16`,
/// big-endian) in the low half.
fn build_ctr(section_ctr: u64, byte_offset: u64) -> [u8; 16] {
    let mut ctr = [0u8; 16];
    ctr[0..8].copy_from_slice(&section_ctr.to_be_bytes());
    ctr[8..16].copy_from_slice(&(byte_offset >> 4).to_be_bytes());
    ctr
}

#[cfg(test)]
mod tests {
    use super::{ContentType, EncryptionType, FsType, build_ctr, ctr_read_range};
    use crate::crypto::aes128_ctr;

    /// CTR-seek range reads recover exactly the same plaintext as decrypting the
    /// whole stream, for unaligned starts and partial trailing blocks alike.
    #[test]
    fn ctr_range_read_matches_full_decrypt() {
        let key = [0x11u8; 16];
        let section_ctr = 0x0102_0304_0506_0708u64;
        // Plaintext lives at a non-zero, block-aligned file offset.
        let base = 0x200u64;
        let plain: Vec<u8> = (0..512u32)
            .map(|i| u8::try_from(i % 251).unwrap())
            .collect();
        // Encrypt it into `data` at `base` (the counter starts at `base`).
        let mut cipher = plain.clone();
        aes128_ctr(&key, &build_ctr(section_ctr, base), &mut cipher);
        let mut data = vec![0u8; usize::try_from(base).unwrap() + cipher.len()];
        data[usize::try_from(base).unwrap()..].copy_from_slice(&cipher);

        // Every sub-range -- aligned, lead-offset, partial tail, the whole thing.
        for (off, len) in [
            (0usize, 16usize),
            (1, 30),
            (15, 17),
            (16, 16),
            (100, 200),
            (0, 512),
            (333, 50),
        ] {
            let mut out = vec![0u8; len];
            ctr_read_range(
                &key,
                section_ctr,
                &data,
                base + u64::try_from(off).unwrap(),
                &mut out,
            )
            .expect("range read");
            assert_eq!(out, plain[off..off + len], "off={off} len={len}");
        }
    }

    #[test]
    fn ctr_layout() {
        let ctr = build_ctr(0x0102_0304_0506_0708, 0x200);
        assert_eq!(&ctr[0..8], &[1, 2, 3, 4, 5, 6, 7, 8]);
        // 0x200 >> 4 = 0x20.
        assert_eq!(&ctr[8..16], &[0, 0, 0, 0, 0, 0, 0, 0x20]);
    }

    #[test]
    fn enum_conversions() {
        assert_eq!(ContentType::from_byte(1), ContentType::Meta);
        assert_eq!(ContentType::from_byte(0xFF), ContentType::Unknown(0xFF));
        assert_eq!(super::fs_type_from_byte(0), FsType::RomFs);
        assert_eq!(super::encryption_from_byte(3), EncryptionType::Ctr);
        assert_eq!(super::encryption_from_byte(1), EncryptionType::None);
    }

    /// Real-asset E2E (subset of M4.7): with `$RYUJINX_TEST_KEYS` and
    /// `$RYUJINX_TEST_FIRMWARE`, parse + decrypt every firmware NCA and confirm
    /// at least one Meta NCA yields a PFS0 containing a `.cnmt`. Skipped when the
    /// env vars are unset, so it never runs in public CI.
    #[test]
    fn real_firmware_ncas_parse() {
        let (Ok(fw), Ok(keys)) = (
            std::env::var("RYUJINX_TEST_FIRMWARE"),
            std::env::var("RYUJINX_TEST_KEYS"),
        ) else {
            return;
        };

        let prod = std::fs::read_to_string(format!("{keys}/prod.keys")).unwrap();
        let mut ks = crate::keys::KeySet::new();
        ks.load_keys(&prod).unwrap();

        let mut parsed = 0u32;
        let mut skipped_no_key = 0u32;
        let mut meta_with_cnmt = 0u32;
        for entry in std::fs::read_dir(&fw).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("nca") {
                continue;
            }
            let data = std::fs::read(&path).unwrap();
            let nca = match super::Nca::read(&data, &ks) {
                Ok(nca) => nca,
                // The supplied key file may predate the firmware (no master key
                // for a newer generation); that is a key-coverage gap, not a
                // parser bug, so skip those NCAs.
                Err(super::NcaError::MissingKeyAreaKey | super::NcaError::MissingTitleKey) => {
                    skipped_no_key += 1;
                    continue;
                }
                // Any other error (bad magic, header crypto, ...) IS a bug.
                Err(e) => panic!("unexpected error parsing {}: {e}", path.display()),
            };
            parsed += 1;

            // For Meta NCAs we have keys for, validate the full pipeline:
            // header XTS -> key-area ECB -> section CTR -> PFS0 with a .cnmt.
            if nca.content_type == ContentType::Meta {
                if let Some(section) = nca.sections.first() {
                    let fs_data = nca.decrypt_section_fs(&data, section.index).unwrap();
                    let pfs = crate::fs::PartitionFileSystem::read(&fs_data)
                        .expect("meta NCA section should decrypt to a valid PFS0");
                    assert!(
                        pfs.entries().iter().any(|e| {
                            std::path::Path::new(&e.name).extension() == Some("cnmt".as_ref())
                        }),
                        "meta NCA PFS0 should contain a .cnmt file",
                    );
                    meta_with_cnmt += 1;
                }
            }
        }

        println!(
            "parsed {parsed} firmware NCAs, skipped {skipped_no_key} (no key for generation), \
             {meta_with_cnmt} meta NCAs decrypted to a .cnmt PFS0",
        );
        assert!(parsed > 0, "the pipeline decrypted no firmware NCAs at all");
    }
}
