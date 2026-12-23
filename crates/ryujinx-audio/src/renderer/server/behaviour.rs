// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The audio-renderer revision and feature-gating system. Port of C#
//! `Renderer/Server/BehaviourInfo`.
//!
//! The guest opens the renderer with a revision magic (`"REV<n>"`, little-endian
//! ASCII). Every behavioural difference between firmware versions -- which
//! effects exist, which bug fixes are active, which parameter layouts are used,
//! how big the work buffer is -- is gated on that revision through the
//! `is_*`/`get_*` queries here. The DSP layer already consumes one of these
//! (the reverb's `is_long_size_pre_delay_supported`).

/// The base of every revision magic: `"REV0"` little-endian.
const BASE_REVISION_MAGIC: i32 = i32::from_le_bytes(*b"REV0");
/// Switch 2 (`Ounce`) audio renderer revision prefix (`"REv"` in the low 24 bits).
const SWITCH2_REVISION_PREFIX: i32 = 0x0076_4552;
/// Switch 1 audio renderer revision prefix (`"REV"` in the low 24 bits).
const SWITCH1_REVISION_PREFIX: i32 = 0x0056_4552;

/// REV2: splitter support + the GC-ADPCM DSP-context fix (system update 2.0.0).
const REVISION_2: i32 = 2 << 24;
/// REV3: reverb max pre-delay raised 150 -> 350 (system update 3.0.0).
const REVISION_3: i32 = 3 << 24;
/// REV4: USB audio device support (system update 4.0.0).
const REVISION_4: i32 = 4 << 24;
/// REV5: voice decoding-behaviour/flush, perf format v2, etc. (update 6.0.0).
const REVISION_5: i32 = 5 << 24;
/// REV6: biquad-filter effect-state clear fix (system update 6.1.0).
const REVISION_6: i32 = 6 << 24;
/// REV7: partial ("dirty only") mix updates (system update 8.0.0).
const REVISION_7: i32 = 7 << 24;
/// REV8: wavebuffer v2 + PCM-float + SRC quality (system update 9.0.0).
const REVISION_8: i32 = 8 << 24;
/// REV9: effect info v2 + the Limiter effect (system update 12.0.0).
const REVISION_9: i32 = 9 << 24;
/// REV10: Bluetooth devices, Capture effect, double-biquad command (13.0.0).
const REVISION_10: i32 = 10 << 24;
/// REV11: legacy-effect channel-mapping fix + the Compressor effect (14.0.0).
const REVISION_11: i32 = 11 << 24;
/// REV12: biquad-filter parameters on splitter destinations (17.0.0).
const REVISION_12: i32 = 12 << 24;
/// REV13: compressor statistics + explicit splitter volume reset (18.0.0).
const REVISION_13: i32 = 13 << 24;
/// REV14: the depop bug fix (system update 19.0.0).
const REVISION_14: i32 = 14 << 24;
/// REV15: float biquad-filter coefficients (system update 19.0.0).
const REVISION_15: i32 = 15 << 24;
/// REV16: Switch firmware 22.0–23.6 audio renderer revision (`"REV@"` = `0x40564552`).
const REVISION_16: i32 = 16 << 24;

/// The last revision this implementation supports.
const LAST_REVISION: i32 = REVISION_16;

/// The target revision magic supported by this implementation.
const PROCESS_REVISION: i32 = BASE_REVISION_MAGIC + LAST_REVISION;

/// Tracks the renderer's active revision and feature flags, answering the
/// feature-gating queries the rest of the renderer asks. Mirrors C#
/// `BehaviourInfo`.
#[derive(Debug, Clone, Copy, Default)]
pub struct BehaviourInfo {
    user_revision: i32,
    flags: u64,
}

impl BehaviourInfo {
    /// Creates a behaviour context with no revision set (revision `0`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            user_revision: 0,
            flags: 0,
        }
    }

    /// The revision magic for revision `number` (e.g. `8` -> the `"REV8"` magic).
    #[must_use]
    pub const fn revision_magic(number: i32) -> i32 {
        BASE_REVISION_MAGIC + (number << 24)
    }

    /// Normalizes a Switch 2 `"REv<n>"` revision magic to its equivalent
    /// Switch 1 `"REV<n>"` magic while leaving all other values unchanged.
    #[must_use]
    pub const fn normalize_revision(revision: i32) -> i32 {
        if (revision & 0x00FF_FFFF) == SWITCH2_REVISION_PREFIX {
            (revision & !0x00FF_FFFF) | SWITCH1_REVISION_PREFIX
        } else {
            revision
        }
    }

    /// The revision number encoded in a revision magic. Mirrors
    /// `GetRevisionNumber` (accepting both Switch 1 `"REV<n>"` and Switch 2
    /// `"REv<n>"` magics).
    #[must_use]
    pub const fn revision_number(revision: i32) -> i32 {
        (Self::normalize_revision(revision) - BASE_REVISION_MAGIC) >> 24
    }

    /// Sets the active (user) revision magic.
    pub const fn set_user_revision(&mut self, revision: i32) {
        self.user_revision = Self::normalize_revision(revision);
    }

    /// The active (user) revision magic.
    #[must_use]
    pub const fn user_revision(&self) -> i32 {
        self.user_revision
    }

    /// Updates the behaviour flags.
    pub const fn update_flags(&mut self, flags: u64) {
        self.flags = flags;
    }

    /// Whether `revision` is valid (in `1..=max_supported_revision`).
    #[must_use]
    pub const fn check_valid_revision(revision: i32) -> bool {
        let num = Self::revision_number(revision);
        num >= 1 && num <= Self::revision_number(PROCESS_REVISION)
    }

    /// Whether `revision` is at or above `supported_revision`. Mirrors
    /// `CheckFeatureSupported` (including its clamp of out-of-range revisions
    /// to `1`).
    #[must_use]
    pub const fn check_feature_supported(revision: i32, supported_revision: i32) -> bool {
        let max_rev = Self::revision_number(PROCESS_REVISION);
        let mut rev_a = Self::revision_number(revision);
        let mut rev_b = Self::revision_number(supported_revision);
        if rev_a < 1 || rev_a > max_rev {
            rev_a = 1;
        }
        if rev_b < 1 || rev_b > max_rev {
            rev_b = 1;
        }
        rev_a >= rev_b
    }

    const fn supports(self, supported_revision: i32) -> bool {
        Self::check_feature_supported(self.user_revision, BASE_REVISION_MAGIC + supported_revision)
    }

    /// Whether the memory-pool force-mapping flag is set.
    #[must_use]
    pub const fn is_memory_pool_force_mapping_enabled(self) -> bool {
        self.flags & 1 != 0
    }

    /// Whether the GC-ADPCM loop-context bug fix is active (REV2).
    #[must_use]
    pub const fn is_adpcm_loop_context_bug_fixed(self) -> bool {
        self.supports(REVISION_2)
    }

    /// Whether splitters are accepted (REV2).
    #[must_use]
    pub const fn is_splitter_supported(self) -> bool {
        self.supports(REVISION_2)
    }

    /// Whether the reverb max pre-delay is 350 ms instead of 150 ms (REV3).
    #[must_use]
    pub const fn is_long_size_pre_delay_supported(self) -> bool {
        self.supports(REVISION_3)
    }

    /// Whether USB audio output devices are exposed (REV4).
    #[must_use]
    pub const fn is_audio_usb_device_output_supported(self) -> bool {
        self.supports(REVISION_4)
    }

    /// The fraction of the DSP frame budget the renderer may use.
    #[must_use]
    pub const fn audio_renderer_processing_time_limit(self) -> f32 {
        if self.supports(REVISION_5) {
            0.80
        } else if self.supports(REVISION_4) {
            0.75
        } else {
            0.70
        }
    }

    /// Whether voice wave-buffer flushing is supported (REV5).
    #[must_use]
    pub const fn is_flush_voice_wave_buffers_supported(self) -> bool {
        self.supports(REVISION_5)
    }

    /// Whether the splitter destination-count bug is fixed (REV5).
    #[must_use]
    pub const fn is_splitter_bug_fixed(self) -> bool {
        self.supports(REVISION_5)
    }

    /// Whether the elapsed frame count is reported to the guest (REV5).
    #[must_use]
    pub const fn is_elapsed_frame_count_supported(self) -> bool {
        self.supports(REVISION_5)
    }

    /// The performance-metrics data format version (`2` from REV5, else `1`).
    #[must_use]
    pub const fn performance_metrics_data_format(self) -> u32 {
        if self.supports(REVISION_5) { 2 } else { 1 }
    }

    /// Whether the voice decoding-behaviour flag is supported (REV5).
    #[must_use]
    pub const fn is_decoding_behaviour_flag_supported(self) -> bool {
        self.supports(REVISION_5)
    }

    /// Whether the biquad-filter effect-state clear bug is fixed (REV6).
    #[must_use]
    pub const fn is_biquad_filter_effect_state_clear_bug_fixed(self) -> bool {
        self.supports(REVISION_6)
    }

    /// Whether partial ("dirty only") mix updates are accepted (REV7).
    #[must_use]
    pub const fn is_mix_in_parameter_dirty_only_update_supported(self) -> bool {
        self.supports(REVISION_7)
    }

    /// Whether the version-2 wavebuffer format is used (REV8).
    #[must_use]
    pub const fn is_wave_buffer_version2_supported(self) -> bool {
        self.supports(REVISION_8)
    }

    /// Whether the version-2 effect-info format is used (REV9).
    #[must_use]
    pub const fn is_effect_info_version2_supported(self) -> bool {
        self.supports(REVISION_9)
    }

    /// Whether the optimised double-biquad (direct-form-1) processing is used
    /// (REV10).
    #[must_use]
    pub const fn use_multi_tap_biquad_filter_processing(self) -> bool {
        self.supports(REVISION_10)
    }

    /// Whether the new 5.1 channel mapping on the legacy effects is used (REV11).
    #[must_use]
    pub const fn is_new_effect_channel_mapping_supported(self) -> bool {
        self.supports(REVISION_11)
    }

    /// Whether biquad-filter parameters on splitter destinations are enabled
    /// (REV12).
    #[must_use]
    pub const fn is_biquad_filter_parameter_for_splitter_enabled(self) -> bool {
        self.supports(REVISION_12)
    }

    /// Whether explicit previous-mix-volume reset on splitters is supported
    /// (REV13).
    #[must_use]
    pub const fn is_splitter_prev_volume_reset_supported(self) -> bool {
        self.supports(REVISION_13)
    }

    /// Whether the splitter depop bug fix is active (REV14).
    #[must_use]
    pub const fn is_splitter_depop_bug_fix_enabled(self) -> bool {
        self.supports(REVISION_14)
    }

    /// Whether biquad-filter float coefficients are supported (REV15).
    #[must_use]
    pub const fn is_biquad_filter_parameter_float_supported(self) -> bool {
        self.supports(REVISION_15)
    }

    /// The command-processing-time-estimator version for the active revision.
    #[must_use]
    pub const fn command_processing_time_estimator_version(self) -> i32 {
        if self.supports(REVISION_11) {
            5
        } else if self.supports(REVISION_10) {
            4
        } else if self.supports(REVISION_8) {
            3
        } else if self.supports(REVISION_5) {
            2
        } else {
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{BASE_REVISION_MAGIC, BehaviourInfo};

    #[test]
    fn revision_magic_round_trips_and_matches_the_ascii_format() {
        // The base magic is literally "REV0" little-endian.
        assert_eq!(BASE_REVISION_MAGIC.to_le_bytes(), *b"REV0");
        // revision_magic(8) is "REV8"; the number round-trips.
        assert_eq!(BehaviourInfo::revision_magic(8).to_le_bytes(), *b"REV8");
        for n in 1..=15 {
            let magic = BehaviourInfo::revision_magic(n);
            assert_eq!(BehaviourInfo::revision_number(magic), n);
        }
    }

    #[test]
    fn valid_revision_is_capped_at_the_supported_revision() {
        assert!(BehaviourInfo::check_valid_revision(
            BehaviourInfo::revision_magic(1)
        ));
        assert!(BehaviourInfo::check_valid_revision(
            BehaviourInfo::revision_magic(15)
        ));
        assert!(BehaviourInfo::check_valid_revision(
            BehaviourInfo::revision_magic(16)
        ));
        assert!(!BehaviourInfo::check_valid_revision(
            BehaviourInfo::revision_magic(17)
        ));
    }

    fn at(revision: i32) -> BehaviourInfo {
        let mut info = BehaviourInfo::new();
        info.set_user_revision(BehaviourInfo::revision_magic(revision));
        info
    }

    #[test]
    fn feature_gates_track_their_revision() {
        // Splitter needs REV2; long pre-delay needs REV3.
        assert!(!at(1).is_splitter_supported());
        assert!(at(2).is_splitter_supported());
        assert!(!at(2).is_long_size_pre_delay_supported());
        assert!(at(3).is_long_size_pre_delay_supported());
        // The newest features need REV15 / REV11.
        assert!(!at(14).is_biquad_filter_parameter_float_supported());
        assert!(at(15).is_biquad_filter_parameter_float_supported());
        // REV15 (the latest) supports everything earlier.
        assert!(at(15).is_splitter_supported());
        assert!(at(15).is_new_effect_channel_mapping_supported());
    }

    #[test]
    fn processing_time_limit_steps_with_the_revision() {
        let approx = |a: f32, b: f32| assert!((a - b).abs() < 1e-6, "{a} != {b}");
        approx(at(1).audio_renderer_processing_time_limit(), 0.70);
        approx(at(4).audio_renderer_processing_time_limit(), 0.75);
        approx(at(5).audio_renderer_processing_time_limit(), 0.80);
        approx(at(15).audio_renderer_processing_time_limit(), 0.80);
    }

    #[test]
    fn command_estimator_and_perf_format_versions_step_with_the_revision() {
        assert_eq!(at(1).command_processing_time_estimator_version(), 1);
        assert_eq!(at(5).command_processing_time_estimator_version(), 2);
        assert_eq!(at(8).command_processing_time_estimator_version(), 3);
        assert_eq!(at(10).command_processing_time_estimator_version(), 4);
        assert_eq!(at(11).command_processing_time_estimator_version(), 5);
        assert_eq!(at(15).command_processing_time_estimator_version(), 5);

        assert_eq!(at(1).performance_metrics_data_format(), 1);
        assert_eq!(at(5).performance_metrics_data_format(), 2);
    }

    #[test]
    fn memory_pool_force_mapping_reads_the_flag() {
        let mut info = BehaviourInfo::new();
        assert!(!info.is_memory_pool_force_mapping_enabled());
        info.update_flags(1);
        assert!(info.is_memory_pool_force_mapping_enabled());
        info.update_flags(0);
        assert!(!info.is_memory_pool_force_mapping_enabled());
    }
}
