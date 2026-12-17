// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Server-side splitter state. Port of the relevant parts of C#
//! `Server/Splitter/SplitterContext` + `SplitterState` + `SplitterDestination`.
//!
//! A splitter fans one source (a voice channel or a mix) out to several mix
//! destinations, each with its own per-mix-buffer volume matrix. The guest's
//! per-update splitter section (a header, then per-splitter parameters with their
//! ordered destination-id lists, then a flat array of destination parameters) is
//! folded into this context, which the render path reads to route splitter
//! sources.

use crate::renderer::parameter::{SplitterInParameter, SplitterInParameterHeader};
use crate::renderer::server::mix::MIX_BUFFER_COUNT_MAX;

/// `"SNDD"` little-endian -- the magic prefixing each destination parameter.
const DESTINATION_MAGIC: u32 = 0x4444_4E53;

/// One splitter destination: the target mix and the per-mix-buffer volume matrix
/// the source is scaled by into that mix. Mirrors the persistent fields of C#
/// `SplitterDestination`.
#[derive(Debug, Clone)]
pub struct SplitterDestinationState {
    /// The mix that receives this destination's output (`-1` = none).
    pub destination_mix_id: i32,
    /// Whether the destination is in use.
    pub is_used: bool,
    /// The per-mix-buffer volume matrix applied into the destination mix.
    pub mix_volume: [f32; MIX_BUFFER_COUNT_MAX],
}

impl Default for SplitterDestinationState {
    fn default() -> Self {
        Self {
            destination_mix_id: -1,
            is_used: false,
            mix_volume: [0.0; MIX_BUFFER_COUNT_MAX],
        }
    }
}

/// One splitter: its sample rate and the ordered list of destination indices it
/// fans its source out to. Mirrors the persistent fields of C# `SplitterState`.
#[derive(Debug, Clone, Default)]
pub struct SplitterState {
    /// The splitter's sample rate.
    pub sample_rate: u32,
    /// The ordered destination indices (into `SplitterContext::destinations`).
    pub destination_ids: Vec<usize>,
}

/// The wire size and `IsUsed` offset of a destination parameter, which depend on
/// the renderer revision (V1, V2a with `i16` biquads, or V2b with `f32` biquads).
#[derive(Debug, Clone, Copy)]
pub struct DestinationLayout {
    /// Total wire size of one destination parameter.
    pub size: usize,
    /// Byte offset of the `IsUsed` flag within the parameter.
    pub is_used_offset: usize,
}

impl DestinationLayout {
    /// The layout for the given revision capabilities.
    #[must_use]
    pub const fn new(biquad_for_splitter: bool, biquad_float: bool) -> Self {
        // Common prefix: magic(4) + id(4) + mix_volume(96) + destination_id(4) =
        // 108, then optional biquad filters, then is_used + reset_prev.
        if !biquad_for_splitter {
            Self {
                size: 110,
                is_used_offset: 108,
            } // V1: no biquad
        } else if biquad_float {
            Self {
                size: 158,
                is_used_offset: 156,
            } // V2b: 2x f32 biquads (48)
        } else {
            Self {
                size: 134,
                is_used_offset: 132,
            } // V2a: 2x i16 biquads (24)
        }
    }
}

/// The server-side splitter context: the destination pool and the splitters.
#[derive(Debug, Clone, Default)]
pub struct SplitterContext {
    destinations: Vec<SplitterDestinationState>,
    splitters: Vec<SplitterState>,
}

impl SplitterContext {
    /// Creates a context sized for the configuration.
    #[must_use]
    pub fn new(splitter_count: usize, destination_count: usize) -> Self {
        Self {
            destinations: vec![SplitterDestinationState::default(); destination_count],
            splitters: vec![SplitterState::default(); splitter_count],
        }
    }

    /// The splitter with id `id`, if any.
    #[must_use]
    pub fn splitter(&self, id: usize) -> Option<&SplitterState> {
        self.splitters.get(id)
    }

    /// The destination at index `index`, if any.
    #[must_use]
    pub fn destination(&self, index: usize) -> Option<&SplitterDestinationState> {
        self.destinations.get(index)
    }

    /// Folds the update blob's splitter `section` (the bytes the header sized) into
    /// this context. `layout` is the revision's destination-parameter layout.
    /// Faithful to `SplitterContext.Update` (header -> per-splitter state with its
    /// destination-id list -> the flat destination array).
    pub fn update(&mut self, section: &[u8], layout: DestinationLayout) {
        let Some(header) = SplitterInParameterHeader::from_bytes(section) else {
            return;
        };
        if !header.is_magic_valid() {
            return;
        }
        let mut offset = SplitterInParameterHeader::SIZE;
        self.update_splitters(section, &mut offset, header.splitter_count);
        self.update_destinations(
            section,
            &mut offset,
            header.splitter_destination_count,
            layout,
        );
    }

    /// Reads each splitter parameter and its ordered destination-id list.
    fn update_splitters(&mut self, section: &[u8], offset: &mut usize, splitter_count: u32) {
        for _ in 0..splitter_count {
            let Some(parameter) = section
                .get(*offset..*offset + SplitterInParameter::SIZE)
                .and_then(SplitterInParameter::from_bytes)
            else {
                return;
            };
            if !parameter.is_magic_valid() {
                return;
            }
            *offset += SplitterInParameter::SIZE;

            let count = usize::try_from(parameter.destination_count.max(0)).unwrap_or(0);
            let mut destination_ids = Vec::with_capacity(count);
            for _ in 0..count {
                let id = read_i32(section, *offset);
                *offset += 4;
                if let Ok(index) = usize::try_from(id) {
                    destination_ids.push(index);
                }
            }
            *offset += 0xC; // unused/unknown trailer after the destination ids

            if let Ok(id) = usize::try_from(parameter.id) {
                if let Some(splitter) = self.splitters.get_mut(id) {
                    splitter.sample_rate = parameter.sample_rate;
                    splitter.destination_ids = destination_ids;
                }
            }
        }
    }

    /// Reads the flat destination array, folding each into the destination pool.
    fn update_destinations(
        &mut self,
        section: &[u8],
        offset: &mut usize,
        destination_count: u32,
        layout: DestinationLayout,
    ) {
        for _ in 0..destination_count {
            let Some(block) = section.get(*offset..*offset + layout.size) else {
                return;
            };
            if read_u32(block, 0) != DESTINATION_MAGIC {
                return;
            }
            let id = read_i32(block, 4);
            let destination_mix_id = read_i32(block, 104);
            let is_used = block.get(layout.is_used_offset).is_some_and(|&b| b != 0);
            let mut mix_volume = [0.0f32; MIX_BUFFER_COUNT_MAX];
            for (i, slot) in mix_volume.iter_mut().enumerate() {
                *slot = read_f32(block, 8 + i * 4);
            }

            if let Ok(index) = usize::try_from(id) {
                if let Some(destination) = self.destinations.get_mut(index) {
                    destination.destination_mix_id = destination_mix_id;
                    destination.is_used = is_used;
                    destination.mix_volume = mix_volume;
                }
            }
            *offset += layout.size;
        }
    }
}

fn read_u32(data: &[u8], offset: usize) -> u32 {
    data.get(offset..offset + 4)
        .map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_i32(data: &[u8], offset: usize) -> i32 {
    data.get(offset..offset + 4)
        .map_or(0, |b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_f32(data: &[u8], offset: usize) -> f32 {
    data.get(offset..offset + 4)
        .map_or(0.0, |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

#[cfg(test)]
mod tests {
    use super::{DestinationLayout, SplitterContext};
    use crate::renderer::parameter::{SplitterInParameter, SplitterInParameterHeader};

    /// Builds a splitter section: one splitter with two destinations routing to
    /// mixes 3 and 5.
    fn section(layout: DestinationLayout) -> Vec<u8> {
        let mut blob = Vec::new();
        let header = SplitterInParameterHeader {
            magic: SplitterInParameterHeader::VALID_MAGIC,
            splitter_count: 1,
            splitter_destination_count: 2,
        };
        blob.extend_from_slice(&header.to_bytes());
        // Splitter 0 -> destination ids [0, 1].
        let param = SplitterInParameter {
            magic: SplitterInParameter::VALID_MAGIC,
            id: 0,
            sample_rate: 48000,
            destination_count: 2,
        };
        blob.extend_from_slice(&param.to_bytes());
        blob.extend_from_slice(&0i32.to_le_bytes());
        blob.extend_from_slice(&1i32.to_le_bytes());
        blob.extend_from_slice(&[0u8; 0xC]);
        // Two destinations.
        for (id, mix_id) in [(0i32, 3i32), (1, 5)] {
            let mut dest = vec![0u8; layout.size];
            dest[0..4].copy_from_slice(&0x4444_4E53u32.to_le_bytes()); // "SNDD"
            dest[4..8].copy_from_slice(&id.to_le_bytes());
            dest[8..12].copy_from_slice(&1.0f32.to_le_bytes()); // mix_volume[0] = 1.0
            dest[104..108].copy_from_slice(&mix_id.to_le_bytes());
            dest[layout.is_used_offset] = 1; // is_used
            blob.extend_from_slice(&dest);
        }
        blob
    }

    #[test]
    fn parses_splitter_and_destinations() {
        let layout = DestinationLayout::new(true, true); // V2b (REV15)
        let mut context = SplitterContext::new(1, 2);
        context.update(&section(layout), layout);

        let splitter = context.splitter(0).expect("splitter 0");
        assert_eq!(splitter.sample_rate, 48000);
        assert_eq!(splitter.destination_ids, vec![0, 1]);

        let dest0 = context.destination(0).expect("destination 0");
        assert_eq!(dest0.destination_mix_id, 3);
        assert!(dest0.is_used);
        assert!((dest0.mix_volume[0] - 1.0).abs() < 1e-6);

        let dest1 = context.destination(1).expect("destination 1");
        assert_eq!(dest1.destination_mix_id, 5);
    }

    #[test]
    fn version_layouts() {
        assert_eq!(DestinationLayout::new(false, false).size, 110); // V1
        assert_eq!(DestinationLayout::new(true, false).size, 134); // V2a
        assert_eq!(DestinationLayout::new(true, true).size, 158); // V2b
    }
}
