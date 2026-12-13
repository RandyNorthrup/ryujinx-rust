//! Server-side voice state. Port of the relevant parts of C#
//! `Server/Voice/VoiceState` + `VoiceContext`.
//!
//! A voice is the renderer's source node. The guest's per-update
//! [`VoiceInParameter`] is folded into this server state, which tracks the
//! voice's configuration and playback progress; the render path decodes its
//! wave buffers and mixes the result. The per-update reply is a
//! [`VoiceOutStatus`].

use crate::renderer::dsp::BiquadState;
use crate::renderer::parameter::{
    BiquadFilterParameter2, PlayState, SampleFormat, SampleRateConversionQuality, VoiceInParameter,
    VoiceOutStatus, WaveBufferInternal,
};
use crate::renderer::voice::VoiceState as PlaybackState;

/// The number of wave buffers a voice can queue.
pub const WAVE_BUFFER_COUNT: usize = 4;
/// The maximum channel count of a voice.
pub const CHANNEL_COUNT_MAX: usize = 6;

/// The server-side state of one voice. Mirrors the persistent fields of C#
/// `VoiceState`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct VoiceServerState {
    /// Whether the voice slot is in use.
    pub in_use: bool,
    /// The requested play state.
    pub play_state: PlayState,
    /// The voice's sample format.
    pub sample_format: SampleFormat,
    /// The voice's source sample rate.
    pub sample_rate: u32,
    /// The channel count.
    pub channel_count: u32,
    /// Playback pitch.
    pub pitch: f32,
    /// Output volume.
    pub volume: f32,
    /// Target mix id (`-1` = none).
    pub mix_id: i32,
    /// Target splitter id (`u32::MAX` = none).
    pub splitter_id: u32,
    /// The voice's biquad filters (normalised to floating-point coefficients).
    pub biquad_filters: [BiquadFilterParameter2; 2],
    /// Channel-resource ids for the voice's channels.
    pub channel_resource_ids: [i32; CHANNEL_COUNT_MAX],
    /// The voice's queued wave buffers.
    pub wave_buffers: [WaveBufferInternal; WAVE_BUFFER_COUNT],
    /// Total queued wave-buffer count.
    pub wave_buffers_count: u32,
    /// Decoder-state guest address (GC-ADPCM coefficients).
    pub data_source_state_address: u64,
    /// Sample-rate-conversion quality.
    pub src_quality: SampleRateConversionQuality,
    /// Total samples played so far.
    pub played_sample_count: u64,
    /// Total wave buffers consumed so far.
    pub played_wave_buffers_count: u32,
    /// Whether the voice was dropped this frame.
    pub voice_drop_flag: bool,
    /// The per-channel playback cursors (wave-buffer index, sample offset,
    /// resampler phase) carried across render frames. Channels advance in
    /// lockstep over the de-interleaved source.
    pub playback: [PlaybackState; CHANNEL_COUNT_MAX],
    /// Persistent per-channel state for the voice's two biquad filters.
    pub biquad_states: [[BiquadState; 2]; CHANNEL_COUNT_MAX],
}

impl VoiceServerState {
    /// Folds a guest update parameter into this voice state. A new voice
    /// (`is_new`) resets the playback progress. Mirrors `StateUpdater.UpdateVoices`.
    pub fn update(&mut self, parameter: &VoiceInParameter) {
        if parameter.is_new {
            self.played_sample_count = 0;
            self.played_wave_buffers_count = 0;
            self.voice_drop_flag = false;
            self.playback = [PlaybackState::default(); CHANNEL_COUNT_MAX];
            self.biquad_states = [[BiquadState::default(); 2]; CHANNEL_COUNT_MAX];
        }
        if parameter.reset_voice_drop_flag {
            self.voice_drop_flag = false;
        }

        self.in_use = parameter.in_use;
        self.play_state = parameter.play_state;
        self.sample_format = parameter.sample_format;
        self.sample_rate = parameter.sample_rate;
        self.channel_count = parameter.channel_count;
        self.pitch = parameter.pitch;
        self.volume = parameter.volume;
        self.mix_id = parameter.mix_id;
        self.splitter_id = parameter.splitter_id;
        self.biquad_filters = parameter.effective_biquad_filters();
        self.channel_resource_ids = parameter.channel_resource_ids;
        self.wave_buffers = parameter.wave_buffers;
        self.wave_buffers_count = parameter.wave_buffers_count;
        self.data_source_state_address = parameter.data_source_state_address;
        self.src_quality = parameter.src_quality;
    }

    /// Whether the voice should currently produce output.
    #[must_use]
    pub fn is_playing(&self) -> bool {
        self.in_use && self.play_state == PlayState::Start
    }

    /// The per-update reply for this voice.
    #[must_use]
    pub const fn out_status(&self) -> VoiceOutStatus {
        VoiceOutStatus {
            played_sample_count: self.played_sample_count,
            played_wave_buffers_count: self.played_wave_buffers_count,
            voice_drop_flag: self.voice_drop_flag,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::VoiceServerState;
    use crate::renderer::parameter::{PlayState, SampleFormat, VoiceInParameter};

    fn voice_param() -> VoiceInParameter {
        VoiceInParameter {
            in_use: true,
            is_new: true,
            play_state: PlayState::Start,
            sample_format: SampleFormat::PcmInt16,
            sample_rate: 48000,
            channel_count: 2,
            pitch: 1.0,
            volume: 0.5,
            mix_id: 0,
            ..VoiceInParameter::default()
        }
    }

    #[test]
    fn update_folds_parameter_and_marks_playing() {
        let mut voice = VoiceServerState::default();
        assert!(!voice.is_playing());
        voice.update(&voice_param());
        assert!(voice.is_playing());
        assert_eq!(voice.sample_rate, 48000);
        assert_eq!(voice.channel_count, 2);
        assert!((voice.volume - 0.5).abs() < 1e-6);
    }

    #[test]
    fn new_voice_resets_playback_progress() {
        let mut voice = VoiceServerState {
            played_sample_count: 1000,
            played_wave_buffers_count: 4,
            voice_drop_flag: true,
            ..VoiceServerState::default()
        };
        voice.update(&voice_param()); // is_new = true
        assert_eq!(voice.played_sample_count, 0);
        assert_eq!(voice.played_wave_buffers_count, 0);
        assert!(!voice.voice_drop_flag);
    }

    #[test]
    fn stopped_voice_is_not_playing() {
        let mut voice = VoiceServerState::default();
        let mut param = voice_param();
        param.play_state = PlayState::Stop;
        voice.update(&param);
        assert!(!voice.is_playing());
    }

    #[test]
    fn out_status_reports_progress() {
        let voice = VoiceServerState {
            played_sample_count: 96_000,
            played_wave_buffers_count: 2,
            voice_drop_flag: false,
            ..VoiceServerState::default()
        };
        let status = voice.out_status();
        assert_eq!(status.played_sample_count, 96_000);
        assert_eq!(status.played_wave_buffers_count, 2);
    }
}
