// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! CNMT (content meta) parsing.
//!
//! A `.cnmt` file lives inside a Meta NCA's PFS0 and describes a title: its
//! title id, version, meta type (application / patch / add-on / system), and the
//! set of content NCAs (program, control, data, …) that make it up, each given
//! by content id (the NCA file-name stem), size, and role. Corresponds to C#
//! `LibHac.Tools.FsSystem.NcaUtils` / `LibHac.Ncm` content-meta types.

use crate::fs::{read_u16, read_u32, read_u64};

const PACKAGED_CONTENT_INFO_SIZE: usize = 0x38;
const HEADER_SIZE: usize = 0x20;

/// Errors from parsing a CNMT.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum CnmtError {
    /// The data ended before a required field could be read.
    #[error("CNMT data is truncated")]
    Truncated,
}

/// The kind of title a CNMT describes (`meta_type` byte).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentMetaType {
    /// System program (sysmodule).
    SystemProgram,
    /// System data archive.
    SystemData,
    /// System update.
    SystemUpdate,
    /// Boot image package (NX bootloader package).
    BootImagePackage,
    /// Boot image package (safe mode).
    BootImagePackageSafe,
    /// A normal application (base game).
    Application,
    /// An update/patch for an application.
    Patch,
    /// Add-on content (DLC).
    AddOnContent,
    /// A delta between two patches.
    Delta,
    /// A data patch for add-on content (FW 15.0.0+, `0x84`).
    DataPatch,
    /// Any other value.
    Unknown(u8),
}

impl From<u8> for ContentMetaType {
    fn from(value: u8) -> Self {
        match value {
            0x01 => Self::SystemProgram,
            0x02 => Self::SystemData,
            0x03 => Self::SystemUpdate,
            0x04 => Self::BootImagePackage,
            0x05 => Self::BootImagePackageSafe,
            0x80 => Self::Application,
            0x81 => Self::Patch,
            0x82 => Self::AddOnContent,
            0x83 => Self::Delta,
            0x84 => Self::DataPatch,
            other => Self::Unknown(other),
        }
    }
}

/// The role of a content NCA within a title (`content_type` byte).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentType {
    /// The Meta NCA (holds this CNMT).
    Meta,
    /// The program (executable + `RomFS`) NCA.
    Program,
    /// A data NCA.
    Data,
    /// The control NCA (icon + NACP).
    Control,
    /// HTML manual/document NCA.
    HtmlDocument,
    /// Legal-information NCA.
    LegalInformation,
    /// A delta-fragment NCA.
    DeltaFragment,
    /// Any other value.
    Unknown(u8),
}

impl From<u8> for ContentType {
    fn from(value: u8) -> Self {
        match value {
            0 => Self::Meta,
            1 => Self::Program,
            2 => Self::Data,
            3 => Self::Control,
            4 => Self::HtmlDocument,
            5 => Self::LegalInformation,
            6 => Self::DeltaFragment,
            other => Self::Unknown(other),
        }
    }
}

/// One content NCA referenced by a CNMT.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContentEntry {
    /// Content id (the NCA file-name stem, 16 bytes).
    pub content_id: [u8; 16],
    /// NCA size in bytes (a 48-bit field).
    pub size: u64,
    /// Role of this content within the title.
    pub content_type: ContentType,
    /// Index offset used to disambiguate same-type contents.
    pub id_offset: u8,
}

impl ContentEntry {
    /// The NCA file name for this content (`<content_id-hex>.nca`).
    #[must_use]
    pub fn nca_file_name(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut name = String::with_capacity(36);
        for &byte in &self.content_id {
            name.push(HEX[(byte >> 4) as usize] as char);
            name.push(HEX[(byte & 0xf) as usize] as char);
        }
        name.push_str(".nca");
        name
    }
}

/// A parsed CNMT.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cnmt {
    /// Title id this metadata describes.
    pub title_id: u64,
    /// Title version.
    pub version: u32,
    /// Kind of title.
    pub meta_type: ContentMetaType,
    /// Content NCAs that make up the title.
    pub contents: Vec<ContentEntry>,
}

impl Cnmt {
    /// Parses a CNMT from the start of `data`.
    ///
    /// # Errors
    ///
    /// Returns [`CnmtError::Truncated`] if any field is out of bounds.
    pub fn read(data: &[u8]) -> Result<Self, CnmtError> {
        let title_id = read_u64(data, 0).ok_or(CnmtError::Truncated)?;
        let version = read_u32(data, 0x08).ok_or(CnmtError::Truncated)?;
        let meta_type = ContentMetaType::from(*data.get(0x0C).ok_or(CnmtError::Truncated)?);
        let ext_header_size = read_u16(data, 0x0E).ok_or(CnmtError::Truncated)? as usize;
        let content_count = read_u16(data, 0x10).ok_or(CnmtError::Truncated)? as usize;

        let contents_base = HEADER_SIZE
            .checked_add(ext_header_size)
            .ok_or(CnmtError::Truncated)?;

        let mut contents = Vec::with_capacity(content_count);
        for i in 0..content_count {
            let base = contents_base
                .checked_add(
                    i.checked_mul(PACKAGED_CONTENT_INFO_SIZE)
                        .ok_or(CnmtError::Truncated)?,
                )
                .ok_or(CnmtError::Truncated)?;
            // PackagedContentInfo: 0x20-byte hash, then ContentInfo:
            // content_id[0x10], size[6], type[1], id_offset[1].
            let content_id = data
                .get(base + 0x20..base + 0x30)
                .and_then(|s| s.try_into().ok())
                .ok_or(CnmtError::Truncated)?;
            let size_lo = u64::from(read_u32(data, base + 0x30).ok_or(CnmtError::Truncated)?);
            let size_hi = u64::from(read_u16(data, base + 0x34).ok_or(CnmtError::Truncated)?);
            let size = size_lo | (size_hi << 32);
            let content_type =
                ContentType::from(*data.get(base + 0x36).ok_or(CnmtError::Truncated)?);
            let id_offset = *data.get(base + 0x37).ok_or(CnmtError::Truncated)?;
            contents.push(ContentEntry {
                content_id,
                size,
                content_type,
                id_offset,
            });
        }

        Ok(Self {
            title_id,
            version,
            meta_type,
            contents,
        })
    }

    /// The content entry of a given role, if present.
    #[must_use]
    pub fn content_of(&self, content_type: ContentType) -> Option<&ContentEntry> {
        self.contents
            .iter()
            .find(|c| c.content_type == content_type)
    }

    /// The content entry of a given role and `id_offset` (program index), if present.
    ///
    /// Multi-program titles (e.g. *Super Mario 3D All-Stars*) carry one
    /// `ContentType::Program` (and optional `ContentType::Control`) entry per
    /// `id_offset` (`0, 1, 2, ...`).
    #[must_use]
    pub fn content_of_index(
        &self,
        content_type: ContentType,
        id_offset: u8,
    ) -> Option<&ContentEntry> {
        self.contents
            .iter()
            .find(|c| c.content_type == content_type && c.id_offset == id_offset)
    }
}

#[cfg(test)]
mod tests {
    use super::{Cnmt, ContentMetaType, ContentType};

    fn put(buf: &mut [u8], off: usize, bytes: &[u8]) {
        buf[off..off + bytes.len()].copy_from_slice(bytes);
    }

    /// Builds a CNMT with two contents (a Program and a Control) and no
    /// extended header.
    fn build_cnmt() -> Vec<u8> {
        let ext = 0u16;
        let count = 2u16;
        let mut buf = vec![0u8; 0x20 + 2 * 0x38];
        put(&mut buf, 0x00, &0x0100_0000_0000_8000u64.to_le_bytes());
        put(&mut buf, 0x08, &0x0007_0000u32.to_le_bytes()); // version
        buf[0x0C] = 0x80; // Application
        put(&mut buf, 0x0E, &ext.to_le_bytes());
        put(&mut buf, 0x10, &count.to_le_bytes());

        // Content 0: Program, id 0xAA.., size 0x1_2345_6789 (>32 bits).
        let c0 = 0x20;
        put(&mut buf, c0 + 0x20, &[0xAA; 16]);
        put(&mut buf, c0 + 0x30, &0x2345_6789u32.to_le_bytes());
        put(&mut buf, c0 + 0x34, &0x0001u16.to_le_bytes());
        buf[c0 + 0x36] = 1; // Program
        buf[c0 + 0x37] = 0;

        // Content 1: Control, id 0xBB.., size 0x1000.
        let c1 = 0x20 + 0x38;
        put(&mut buf, c1 + 0x20, &[0xBB; 16]);
        put(&mut buf, c1 + 0x30, &0x1000u32.to_le_bytes());
        buf[c1 + 0x36] = 3; // Control
        buf
    }

    #[test]
    fn parses_contents_and_sizes() {
        let cnmt = Cnmt::read(&build_cnmt()).unwrap();
        assert_eq!(cnmt.title_id, 0x0100_0000_0000_8000);
        assert_eq!(cnmt.version, 0x0007_0000);
        assert_eq!(cnmt.meta_type, ContentMetaType::Application);
        assert_eq!(cnmt.contents.len(), 2);

        let program = cnmt.content_of(ContentType::Program).unwrap();
        assert_eq!(program.content_id, [0xAA; 16]);
        assert_eq!(program.size, 0x0001_2345_6789);
        assert_eq!(
            program.nca_file_name(),
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.nca"
        );

        let control = cnmt.content_of(ContentType::Control).unwrap();
        assert_eq!(control.size, 0x1000);
    }

    #[test]
    fn content_of_index_selects_multi_program_entries() {
        let mut buf = vec![0u8; 0x20 + 3 * 0x38];
        put(&mut buf, 0x00, &0x0100_4990_0F54_6000u64.to_le_bytes());
        buf[0x0C] = 0x80; // Application
        put(&mut buf, 0x10, &3u16.to_le_bytes());

        for (i, id_byte) in [(0u8, 0x11u8), (1, 0x22), (2, 0x33)] {
            let base = 0x20 + usize::from(i) * 0x38;
            put(&mut buf, base + 0x20, &[id_byte; 16]);
            buf[base + 0x36] = 1; // Program
            buf[base + 0x37] = i; // id_offset
        }

        let cnmt = Cnmt::read(&buf).unwrap();
        assert_eq!(
            cnmt.content_of_index(ContentType::Program, 0)
                .unwrap()
                .content_id,
            [0x11; 16]
        );
        assert_eq!(
            cnmt.content_of_index(ContentType::Program, 1)
                .unwrap()
                .content_id,
            [0x22; 16]
        );
        assert_eq!(
            cnmt.content_of_index(ContentType::Program, 2)
                .unwrap()
                .content_id,
            [0x33; 16]
        );
        assert!(cnmt.content_of_index(ContentType::Program, 3).is_none());
    }

    #[test]
    fn rejects_truncation() {
        assert_eq!(
            Cnmt::read(&[0u8; 4]).unwrap_err(),
            super::CnmtError::Truncated
        );
        // Header promises 2 contents but the body is missing.
        let mut buf = vec![0u8; 0x20];
        buf[0x10] = 2;
        assert_eq!(Cnmt::read(&buf).unwrap_err(), super::CnmtError::Truncated);
    }
}
