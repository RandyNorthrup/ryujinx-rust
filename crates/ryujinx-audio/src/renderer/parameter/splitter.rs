// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Splitter update parameters. Port of C# `SplitterInParameterHeader` and
//! `SplitterInParameter`.
//!
//! A splitter fans one mix's output out to several destinations. The splitter
//! section of a `RequestUpdate` begins with a [`SplitterInParameterHeader`]
//! (counts of splitters and destinations), followed by one
//! [`SplitterInParameter`] per splitter (each immediately followed in the blob
//! by its destination ids).

use super::{read_i32, read_u32};

/// Per-splitter input header. Mirrors C# `SplitterInParameter` (the per-splitter
/// header; the destination ids follow it in the blob).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SplitterInParameter {
    /// Header magic (`"SNDI"`).
    pub magic: u32,
    /// Target splitter id.
    pub id: i32,
    /// Target sample rate.
    pub sample_rate: u32,
    /// Number of destination ids that follow this header.
    pub destination_count: i32,
}

impl SplitterInParameter {
    /// The packed wire size of the per-splitter header, in bytes.
    pub const SIZE: usize = 16;
    /// The expected magic (`"SNDI"` little-endian).
    pub const VALID_MAGIC: u32 = 0x4944_4E53;

    /// Whether the magic is valid.
    #[must_use]
    pub const fn is_magic_valid(&self) -> bool {
        self.magic == Self::VALID_MAGIC
    }

    /// Parses the per-splitter header from its packed wire bytes, or `None` if
    /// too short.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        Some(Self {
            magic: read_u32(bytes, 0)?,
            id: read_i32(bytes, 4)?,
            sample_rate: read_u32(bytes, 8)?,
            destination_count: read_i32(bytes, 12)?,
        })
    }

    /// Serialises the per-splitter header back to its packed wire bytes.
    #[must_use]
    pub fn to_bytes(self) -> [u8; Self::SIZE] {
        let mut bytes = [0u8; Self::SIZE];
        bytes[0..4].copy_from_slice(&self.magic.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.id.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.sample_rate.to_le_bytes());
        bytes[12..16].copy_from_slice(&self.destination_count.to_le_bytes());
        bytes
    }
}

/// The header of the splitter section of a `RequestUpdate`. Mirrors C#
/// `SplitterInParameterHeader` (32 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SplitterInParameterHeader {
    /// Section magic (`"SNDH"`).
    pub magic: u32,
    /// The count of [`SplitterInParameter`]s after the header.
    pub splitter_count: u32,
    /// The count of destination ids after the splitter headers.
    pub splitter_destination_count: u32,
}

impl SplitterInParameterHeader {
    /// The packed wire size of the header, in bytes (incl. 20 reserved).
    pub const SIZE: usize = 32;
    /// The expected magic (`"SNDH"` little-endian).
    pub const VALID_MAGIC: u32 = 0x4844_4E53;

    /// Whether the magic is valid.
    #[must_use]
    pub const fn is_magic_valid(&self) -> bool {
        self.magic == Self::VALID_MAGIC
    }

    /// Parses the section header from its packed wire bytes, or `None` if too
    /// short.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        Some(Self {
            magic: read_u32(bytes, 0)?,
            splitter_count: read_u32(bytes, 4)?,
            splitter_destination_count: read_u32(bytes, 8)?,
            // bytes 12..32 are reserved.
        })
    }

    /// Serialises the section header back to its packed wire bytes.
    #[must_use]
    pub fn to_bytes(self) -> [u8; Self::SIZE] {
        let mut bytes = [0u8; Self::SIZE];
        bytes[0..4].copy_from_slice(&self.magic.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.splitter_count.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.splitter_destination_count.to_le_bytes());
        // bytes 12..32 stay reserved (0).
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::{SplitterInParameter, SplitterInParameterHeader};

    #[test]
    fn splitter_magics_match_the_ascii() {
        assert_eq!(SplitterInParameter::VALID_MAGIC.to_le_bytes(), *b"SNDI");
        assert_eq!(
            SplitterInParameterHeader::VALID_MAGIC.to_le_bytes(),
            *b"SNDH"
        );
    }

    #[test]
    fn splitter_header_round_trip_and_magic() {
        assert_eq!(SplitterInParameterHeader::SIZE, 32);
        let header = SplitterInParameterHeader {
            magic: SplitterInParameterHeader::VALID_MAGIC,
            splitter_count: 2,
            splitter_destination_count: 5,
        };
        assert!(header.is_magic_valid());
        assert_eq!(
            SplitterInParameterHeader::from_bytes(&header.to_bytes()),
            Some(header)
        );
    }

    #[test]
    fn splitter_param_round_trip_and_magic() {
        assert_eq!(SplitterInParameter::SIZE, 16);
        let param = SplitterInParameter {
            magic: SplitterInParameter::VALID_MAGIC,
            id: 1,
            sample_rate: 48000,
            destination_count: 3,
        };
        assert!(param.is_magic_valid());
        assert_eq!(
            SplitterInParameter::from_bytes(&param.to_bytes()),
            Some(param)
        );
    }

    #[test]
    fn rejects_short_buffers() {
        assert_eq!(SplitterInParameter::from_bytes(&[0u8; 15]), None);
        assert_eq!(SplitterInParameterHeader::from_bytes(&[0u8; 31]), None);
    }
}
