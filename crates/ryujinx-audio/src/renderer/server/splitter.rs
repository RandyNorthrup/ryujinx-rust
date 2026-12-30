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

use crate::renderer::dsp::BiquadState;
use crate::renderer::parameter::{
    BiquadFilterParameter1, BiquadFilterParameter2, SplitterInParameter, SplitterInParameterHeader,
};
use crate::renderer::server::mix::MIX_BUFFER_COUNT_MAX;

/// `"SNDD"` little-endian -- the magic prefixing each destination parameter.
const DESTINATION_MAGIC: u32 = 0x4444_4E53;

/// One splitter destination: the target mix, per-mix-buffer volume matrix
/// (with previous-frame state for click-free ramping), and REV12+/REV15+
/// biquad filter state. Mirrors C# `SplitterDestination`.
#[derive(Debug, Clone)]
pub struct SplitterDestinationState {
    /// The mix that receives this destination's output (`-1` = none).
    pub destination_mix_id: i32,
    /// Whether the destination is in use.
    pub is_used: bool,
    /// The per-mix-buffer volume matrix applied into the destination mix.
    pub mix_volume: [f32; MIX_BUFFER_COUNT_MAX],
    /// Previous frame's mix-buffer volume matrix for linear volume ramping.
    pub prev_mix_volume: [f32; MIX_BUFFER_COUNT_MAX],
    /// Whether `prev_mix_volume` has been initialized.
    pub volume_initialized: bool,
    /// Up to two REV12+/REV15+ per-destination biquad filters (normalized to `f32`).
    pub biquad_filters: [BiquadFilterParameter2; 2],
    /// Persistent filter state for the destination's two biquad filters.
    pub biquad_states: [BiquadState; 2],
}

impl Default for SplitterDestinationState {
    fn default() -> Self {
        Self {
            destination_mix_id: -1,
            is_used: false,
            mix_volume: [0.0; MIX_BUFFER_COUNT_MAX],
            prev_mix_volume: [0.0; MIX_BUFFER_COUNT_MAX],
            volume_initialized: false,
            biquad_filters: [BiquadFilterParameter2::default(); 2],
            biquad_states: [BiquadState::default(); 2],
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
    /// Whether REV12+ splitter destination biquads are present in the wire layout.
    pub biquad_for_splitter: bool,
    /// Whether REV15+ float biquads (24 bytes each) are used instead of V1 `i16` (12 bytes each).
    pub biquad_float: bool,
}

impl DestinationLayout {
    /// The layout for the given revision capabilities.
    ///
    /// Wire sizes match HOS / `nn::audio` packed structs:
    /// - V1 (pre-REV12): `108 + is_used(1) + reset_prev(1) + reserved(2) = 112`
    /// - V2a (REV12-14): `108 + 2*Biquad1(24) + is_used(1) + reset_prev(1) + reserved(10) = 144`
    /// - V2b (REV15+):   `108 + 2*Biquad2(48) + is_used(1) + reset_prev(1) + reserved(10) = 168`
    #[must_use]
    pub const fn new(biquad_for_splitter: bool, biquad_float: bool) -> Self {
        if !biquad_for_splitter {
            Self {
                size: 112,
                is_used_offset: 108,
                biquad_for_splitter: false,
                biquad_float: false,
            } // V1: no biquad + 2-byte reserved tail
        } else if biquad_float {
            Self {
                size: 168,
                is_used_offset: 156,
                biquad_for_splitter: true,
                biquad_float: true,
            } // V2b: 2x f32 biquads (48) + 10-byte reserved tail
        } else {
            Self {
                size: 144,
                is_used_offset: 132,
                biquad_for_splitter: true,
                biquad_float: false,
            } // V2a: 2x i16 biquads (24) + 10-byte reserved tail
        }
    }
}

/// The server-side splitter context: the destination pool and the splitters.
#[derive(Debug, Clone, Default)]
pub struct SplitterContext {
    destinations: Vec<SplitterDestinationState>,
    splitters: Vec<SplitterState>,
    /// Bumped whenever an update changes which mixes a splitter feeds.
    topology_generation: u64,
}

impl SplitterContext {
    /// Creates a context sized for the configuration.
    #[must_use]
    pub fn new(splitter_count: usize, destination_count: usize) -> Self {
        Self {
            destinations: vec![SplitterDestinationState::default(); destination_count],
            splitters: vec![SplitterState::default(); splitter_count],
            topology_generation: 0,
        }
    }

    /// A counter that changes whenever an update rewires a splitter (its
    /// destination list, or a destination's target mix or in-use flag), so
    /// callers can cache anything derived from the routing graph.
    #[must_use]
    pub const fn topology_generation(&self) -> u64 {
        self.topology_generation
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

    /// Mutable access to destination `index` (for biquad state & prev-volume updates).
    #[must_use]
    pub fn destination_mut(&mut self, index: usize) -> Option<&mut SplitterDestinationState> {
        self.destinations.get_mut(index)
    }

    /// Commits current volumes as previous volumes on all active destinations.
    pub fn commit_prev_volumes(&mut self) {
        for dest in &mut self.destinations {
            if dest.is_used {
                dest.prev_mix_volume = dest.mix_volume;
                dest.volume_initialized = true;
            }
        }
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
        if tracing::enabled!(tracing::Level::DEBUG) {
            static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if header.splitter_count > 0
                && LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3
            {
                let info_offs: Vec<usize> = section
                    .windows(4)
                    .enumerate()
                    .filter_map(|(i, w)| (w == b"SNDI").then_some(i))
                    .take(6)
                    .collect();
                let dest_offs: Vec<usize> = section
                    .windows(4)
                    .enumerate()
                    .filter_map(|(i, w)| (w == b"SNDD").then_some(i))
                    .take(6)
                    .collect();
                let dest_strides: Vec<usize> = dest_offs.windows(2).map(|w| w[1] - w[0]).collect();
                tracing::debug!(
                    sec_len = section.len(),
                    splitters = header.splitter_count,
                    dests = header.splitter_destination_count,
                    layout_size = layout.size,
                    ?info_offs,
                    ?dest_offs,
                    ?dest_strides,
                    "SplitterContext::update wire layout"
                );
            }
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
            let destination_ids = section
                .get(*offset..)
                .unwrap_or(&[])
                .chunks_exact(4)
                .take(count)
                .filter_map(|id| usize::try_from(read_i32(id, 0)).ok());
            // The ids, then an unused/unknown trailer.
            *offset += count * 4 + 0xC;

            if let Ok(id) = usize::try_from(parameter.id) {
                if let Some(splitter) = self.splitters.get_mut(id) {
                    splitter.sample_rate = parameter.sample_rate;
                    if !destination_ids
                        .clone()
                        .eq(splitter.destination_ids.iter().copied())
                    {
                        splitter.destination_ids.clear();
                        splitter.destination_ids.extend(destination_ids);
                        self.topology_generation = self.topology_generation.wrapping_add(1);
                    }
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
            let reset_prev_volume = block
                .get(layout.is_used_offset + 1)
                .is_some_and(|&b| b != 0);
            let mut mix_volume = [0.0f32; MIX_BUFFER_COUNT_MAX];
            for (i, slot) in mix_volume.iter_mut().enumerate() {
                *slot = read_f32(block, 8 + i * 4);
            }
            let mut biquad_filters = [BiquadFilterParameter2::default(); 2];
            if layout.biquad_for_splitter {
                if layout.biquad_float {
                    if let Some(f0) = block
                        .get(108..132)
                        .and_then(BiquadFilterParameter2::from_bytes)
                    {
                        biquad_filters[0] = f0;
                    }
                    if let Some(f1) = block
                        .get(132..156)
                        .and_then(BiquadFilterParameter2::from_bytes)
                    {
                        biquad_filters[1] = f1;
                    }
                } else {
                    if let Some(f0) = block
                        .get(108..120)
                        .and_then(BiquadFilterParameter1::from_bytes)
                    {
                        biquad_filters[0] = f0.to_float();
                    }
                    if let Some(f1) = block
                        .get(120..132)
                        .and_then(BiquadFilterParameter1::from_bytes)
                    {
                        biquad_filters[1] = f1.to_float();
                    }
                }
            }

            if let Ok(index) = usize::try_from(id) {
                if let Some(destination) = self.destinations.get_mut(index) {
                    let newly_used = is_used && !destination.is_used;
                    if destination.destination_mix_id != destination_mix_id
                        || destination.is_used != is_used
                    {
                        self.topology_generation = self.topology_generation.wrapping_add(1);
                    }
                    destination.destination_mix_id = destination_mix_id;
                    destination.is_used = is_used;
                    destination.mix_volume = mix_volume;
                    if newly_used || !destination.volume_initialized || reset_prev_volume {
                        destination.prev_mix_volume = mix_volume;
                        destination.volume_initialized = is_used;
                    }
                    for fi in 0..2 {
                        let was_enabled = destination.biquad_filters[fi].enable;
                        destination.biquad_filters[fi] = biquad_filters[fi];
                        if !was_enabled && biquad_filters[fi].enable {
                            destination.biquad_states[fi] = BiquadState::default();
                        }
                    }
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
        assert_eq!(DestinationLayout::new(false, false).size, 112); // V1 (0x70)
        assert_eq!(DestinationLayout::new(true, false).size, 144); // V2a (0x90)
        assert_eq!(DestinationLayout::new(true, true).size, 168); // V2b (0xA8)
    }

    #[test]
    fn parses_multiple_destinations_across_all_revisions() {
        for layout in [
            DestinationLayout::new(false, false),
            DestinationLayout::new(true, false),
            DestinationLayout::new(true, true),
        ] {
            let mut context = SplitterContext::new(1, 2);
            context.update(&section(layout), layout);
            let d0 = context.destination(0).expect("dest 0");
            let d1 = context.destination(1).expect("dest 1");
            assert!(d0.is_used && d0.destination_mix_id == 3);
            assert!(d1.is_used && d1.destination_mix_id == 5);
        }
    }
}
