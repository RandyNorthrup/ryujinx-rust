// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The `RequestUpdate` data header. Port of C# `Common/UpdateDataHeader`.
//!
//! Both the input and output blobs of the renderer's per-frame update begin with
//! this 64-byte header. Each `*_size` field gives the byte length of the section
//! that follows (behaviour, memory pools, voices, effects, mixes, sinks, ...),
//! so the marshaller can walk the blob section by section. `total_size` is the
//! whole blob length.

use super::read_u32;

/// The header at the start of a `RequestUpdate` input/output blob. Mirrors C#
/// `UpdateDataHeader`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UpdateDataHeader {
    /// The user revision magic.
    pub revision: i32,
    /// Byte length of the behaviour section.
    pub behaviour_size: u32,
    /// Byte length of the memory-pools section.
    pub memory_pools_size: u32,
    /// Byte length of the voices section.
    pub voices_size: u32,
    /// Byte length of the voice-resources section.
    pub voice_resources_size: u32,
    /// Byte length of the effects section.
    pub effects_size: u32,
    /// Byte length of the mixes section.
    pub mixes_size: u32,
    /// Byte length of the sinks section.
    pub sinks_size: u32,
    /// Byte length of the performance-buffer section.
    pub performance_buffer_size: u32,
    /// Byte length of the splitter section.
    pub splitter_size: u32,
    /// Byte length of the render-info section.
    pub render_info_size: u32,
    /// The total byte length of the blob (header + all sections).
    pub total_size: u32,
}

impl UpdateDataHeader {
    /// The packed wire size of the header, in bytes (including 16 reserved bytes).
    pub const SIZE: usize = 64;

    /// Creates an empty header for `revision` with `total_size` set to the
    /// header size (sections are appended by the marshaller). Mirrors C#
    /// `UpdateDataHeader.Initialize`.
    #[must_use]
    pub fn new(revision: i32) -> Self {
        Self {
            revision,
            // The size of an empty update is just the header itself.
            total_size: u32::try_from(Self::SIZE).unwrap_or(0),
            ..Self::default()
        }
    }

    /// Parses the header from its packed little-endian wire bytes, or `None` if
    /// the buffer is too short.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        Some(Self {
            revision: super::read_i32(bytes, 0)?,
            behaviour_size: read_u32(bytes, 4)?,
            memory_pools_size: read_u32(bytes, 8)?,
            voices_size: read_u32(bytes, 12)?,
            voice_resources_size: read_u32(bytes, 16)?,
            effects_size: read_u32(bytes, 20)?,
            mixes_size: read_u32(bytes, 24)?,
            sinks_size: read_u32(bytes, 28)?,
            performance_buffer_size: read_u32(bytes, 32)?,
            splitter_size: read_u32(bytes, 36)?,
            render_info_size: read_u32(bytes, 40)?,
            // bytes 44..60 are reserved (4 ints).
            total_size: read_u32(bytes, 60)?,
        })
    }

    /// Serialises the header back to its packed wire bytes (reserved bytes zero).
    #[must_use]
    pub fn to_bytes(self) -> [u8; Self::SIZE] {
        let mut bytes = [0u8; Self::SIZE];
        bytes[0..4].copy_from_slice(&self.revision.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.behaviour_size.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.memory_pools_size.to_le_bytes());
        bytes[12..16].copy_from_slice(&self.voices_size.to_le_bytes());
        bytes[16..20].copy_from_slice(&self.voice_resources_size.to_le_bytes());
        bytes[20..24].copy_from_slice(&self.effects_size.to_le_bytes());
        bytes[24..28].copy_from_slice(&self.mixes_size.to_le_bytes());
        bytes[28..32].copy_from_slice(&self.sinks_size.to_le_bytes());
        bytes[32..36].copy_from_slice(&self.performance_buffer_size.to_le_bytes());
        bytes[36..40].copy_from_slice(&self.splitter_size.to_le_bytes());
        bytes[40..44].copy_from_slice(&self.render_info_size.to_le_bytes());
        // bytes 44..60 stay reserved (0).
        bytes[60..64].copy_from_slice(&self.total_size.to_le_bytes());
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::UpdateDataHeader;

    #[test]
    fn size_is_sixty_four_bytes() {
        assert_eq!(UpdateDataHeader::SIZE, 64);
    }

    #[test]
    fn new_sets_revision_and_total_size() {
        let header = UpdateDataHeader::new(7);
        assert_eq!(header.revision, 7);
        assert_eq!(header.total_size, 64);
        // Everything else is zero.
        assert_eq!(header.voices_size, 0);
        assert_eq!(header.effects_size, 0);
    }

    #[test]
    fn round_trips_through_bytes() {
        let header = UpdateDataHeader {
            revision: i32::from_le_bytes(*b"REV8"),
            behaviour_size: 16,
            memory_pools_size: 32,
            voices_size: 48,
            voice_resources_size: 64,
            effects_size: 80,
            mixes_size: 96,
            sinks_size: 112,
            performance_buffer_size: 128,
            splitter_size: 144,
            render_info_size: 160,
            total_size: 1024,
        };
        assert_eq!(
            UpdateDataHeader::from_bytes(&header.to_bytes()),
            Some(header)
        );
    }

    #[test]
    fn parses_known_field_offsets() {
        let mut bytes = [0u8; 64];
        bytes[0..4].copy_from_slice(&5i32.to_le_bytes()); // revision
        bytes[12..16].copy_from_slice(&48u32.to_le_bytes()); // voices_size
        bytes[60..64].copy_from_slice(&1024u32.to_le_bytes()); // total_size
        let header = UpdateDataHeader::from_bytes(&bytes).unwrap();
        assert_eq!(header.revision, 5);
        assert_eq!(header.voices_size, 48);
        assert_eq!(header.total_size, 1024);
    }

    #[test]
    fn rejects_short_buffers() {
        assert_eq!(UpdateDataHeader::from_bytes(&[0u8; 63]), None);
    }
}
