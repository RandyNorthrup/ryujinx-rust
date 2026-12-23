// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Server-side mix state. Port of the relevant parts of C# `Server/Mix/MixState`
//! + `MixContext`.
//!
//! A mix sums its source buffers (scaled by its volume matrix) and routes the
//! result to another mix or a splitter. The guest's per-update [`MixParameter`]
//! is folded into this state, which the render path reads to build the mix
//! commands. (There is no per-mix update reply.)

use crate::renderer::parameter::MixParameter;

/// The maximum mix buffer count (`Constants.MixBufferCountMax`).
pub const MIX_BUFFER_COUNT_MAX: usize = 24;

/// The server-side state of one mix. Mirrors the persistent fields of C#
/// `MixState`.
#[derive(Debug, Clone, PartialEq)]
pub struct MixServerState {
    /// Whether the mix is in use.
    pub is_used: bool,
    /// Base volume of the mix.
    pub volume: f32,
    /// Previous frame's base volume (for click-free sample-by-sample ramping).
    pub prev_volume: f32,
    /// Whether this mix has already rendered at least one frame (for ramping).
    pub volume_initialized: bool,
    /// Target sample rate.
    pub sample_rate: u32,
    /// Active buffer count.
    pub buffer_count: u32,
    /// The mix-buffer volume matrix (`source * destination`).
    pub mix_buffer_volume: [f32; MIX_BUFFER_COUNT_MAX * MIX_BUFFER_COUNT_MAX],
    /// Previous frame's mix-buffer volume matrix (for smooth routing ramps).
    pub prev_mix_buffer_volume: [f32; MIX_BUFFER_COUNT_MAX * MIX_BUFFER_COUNT_MAX],
    /// The mix that receives this mix's output (`-1` = the final mix / none).
    pub destination_mix_id: i32,
    /// The splitter that receives this mix's output (`u32::MAX` = none).
    pub destination_splitter_id: u32,
    /// The mix node id.
    pub node_id: i32,
}

impl Default for MixServerState {
    fn default() -> Self {
        Self {
            is_used: false,
            volume: 0.0,
            prev_volume: 0.0,
            volume_initialized: false,
            sample_rate: 0,
            buffer_count: 0,
            mix_buffer_volume: [0.0; MIX_BUFFER_COUNT_MAX * MIX_BUFFER_COUNT_MAX],
            prev_mix_buffer_volume: [0.0; MIX_BUFFER_COUNT_MAX * MIX_BUFFER_COUNT_MAX],
            destination_mix_id: -1,
            destination_splitter_id: u32::MAX,
            node_id: 0,
        }
    }
}

impl MixServerState {
    /// Folds a guest update parameter into this mix state. Mirrors
    /// `StateUpdater.UpdateMixes`.
    pub const fn update(&mut self, parameter: &MixParameter) {
        let newly_used = parameter.is_used && !self.is_used;
        self.is_used = parameter.is_used;
        self.volume = parameter.volume;
        self.sample_rate = parameter.sample_rate;
        self.buffer_count = parameter.buffer_count;
        self.mix_buffer_volume = parameter.mix_buffer_volume;
        self.destination_mix_id = parameter.destination_mix_id;
        self.destination_splitter_id = parameter.destination_splitter_id;
        self.node_id = parameter.node_id;
        if newly_used || !self.volume_initialized {
            self.prev_volume = parameter.volume;
            self.prev_mix_buffer_volume = parameter.mix_buffer_volume;
            self.volume_initialized = parameter.is_used;
        }
    }

    /// Commits current volumes as previous volumes after one rendered frame.
    pub const fn commit_prev_volumes(&mut self) {
        self.prev_volume = self.volume;
        self.prev_mix_buffer_volume = self.mix_buffer_volume;
        self.volume_initialized = true;
    }

    /// The volume applied from source buffer `source` to destination buffer
    /// `destination` (an entry of the mix matrix).
    #[must_use]
    pub const fn volume_at(&self, source: usize, destination: usize) -> f32 {
        self.mix_buffer_volume[source * MIX_BUFFER_COUNT_MAX + destination]
    }

    /// Previous frame's volume from `source` to `destination`.
    #[must_use]
    pub const fn prev_volume_at(&self, source: usize, destination: usize) -> f32 {
        self.prev_mix_buffer_volume[source * MIX_BUFFER_COUNT_MAX + destination]
    }
}

#[cfg(test)]
mod tests {
    use super::{MIX_BUFFER_COUNT_MAX, MixServerState};
    use crate::renderer::parameter::MixParameter;

    #[test]
    fn update_folds_parameter() {
        let mut mix_buffer_volume = [0.0f32; MIX_BUFFER_COUNT_MAX * MIX_BUFFER_COUNT_MAX];
        mix_buffer_volume[MIX_BUFFER_COUNT_MAX + 1] = 0.75; // source 1 -> destination 1
        let param = MixParameter {
            is_used: true,
            volume: 1.0,
            sample_rate: 48000,
            buffer_count: 2,
            mix_buffer_volume,
            destination_mix_id: 3,
            destination_splitter_id: u32::MAX,
            node_id: 9,
            ..MixParameter::default()
        };
        let mut mix = MixServerState::default();
        mix.update(&param);
        assert!(mix.is_used);
        assert_eq!(mix.destination_mix_id, 3);
        assert!((mix.volume_at(1, 1) - 0.75).abs() < 1e-6);
        assert!((mix.volume_at(0, 0) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn default_routes_to_the_final_mix() {
        let mix = MixServerState::default();
        assert_eq!(mix.destination_mix_id, -1);
        assert_eq!(mix.destination_splitter_id, u32::MAX);
        assert!(!mix.is_used);
    }
}
