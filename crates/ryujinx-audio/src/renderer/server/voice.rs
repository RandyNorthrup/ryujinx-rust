// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Server-side voice state. Port of the relevant parts of C#
//! `Server/Voice/VoiceState` + `VoiceContext`.
//!
//! A voice is the renderer's source node. The guest's per-update
//! [`VoiceInParameter`] is folded into this server state, which tracks the
//! voice's configuration and playback progress; the render path decodes its
//! wave buffers and mixes the result. The per-update reply is a
//! [`VoiceOutStatus`].

use crate::renderer::dsp::{AdpcmLoopContext, BiquadState};
use crate::renderer::parameter::{
    BiquadFilterParameter2, PlayState, SampleFormat, SampleRateConversionQuality,
    VoiceChannelResourceInParameter, VoiceInParameter, VoiceOutStatus, WaveBufferInternal,
};
use crate::renderer::server::mix::MIX_BUFFER_COUNT_MAX;
use crate::renderer::voice::VoiceState as PlaybackState;

/// The number of wave buffers a voice can queue.
pub const WAVE_BUFFER_COUNT: usize = 4;
/// The maximum channel count of a voice.
pub const CHANNEL_COUNT_MAX: usize = 6;

/// The server-side state of one voice channel's output volumes, with the
/// previous frame's volumes for click-free ramping. Mirrors C#
/// `VoiceChannelResource`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VoiceChannelResource {
    /// Whether the resource is in use.
    pub is_used: bool,
    /// The per-mix-buffer output volumes for this channel.
    pub mix: [f32; MIX_BUFFER_COUNT_MAX],
    /// Previous frame's output volumes for linear volume ramping.
    pub prev_mix: [f32; MIX_BUFFER_COUNT_MAX],
    /// Whether `prev_mix` has been initialized.
    pub volume_initialized: bool,
    /// Whether whatever this resource feeds started over since the last frame,
    /// so it must not ramp from the `prev_mix` its predecessor was heard at.
    pub restarted: bool,
}

impl VoiceChannelResource {
    /// Folds a guest update parameter into this resource. One that was unused
    /// starts at its new volumes instead of ramping from whatever its slot last
    /// held.
    pub const fn update(&mut self, parameter: &VoiceChannelResourceInParameter) {
        if parameter.is_used && !self.is_used {
            self.restarted = true;
        }
        self.is_used = parameter.is_used;
        self.mix = parameter.mix;
    }

    /// Previous frame's volume into mix buffer `index`, or the current one when
    /// there is no frame to ramp from.
    #[must_use]
    pub const fn prev_volume_at(&self, index: usize) -> f32 {
        if self.volume_initialized {
            self.prev_mix[index]
        } else {
            self.mix[index]
        }
    }

    /// The volume into mix buffer `index` this frame's ramp starts from.
    #[must_use]
    pub const fn ramp_start_at(&self, index: usize) -> f32 {
        if self.restarted {
            self.mix[index]
        } else {
            self.prev_volume_at(index)
        }
    }

    /// Commits current volumes as previous volumes after one rendered frame.
    pub const fn commit_prev_volumes(&mut self) {
        if self.is_used {
            self.prev_mix = self.mix;
        }
        self.volume_initialized = self.is_used;
        self.restarted = false;
    }
}

/// Where a voice's last rendered frame went. The guest may point the voice
/// elsewhere in the update that cuts it off, but the depop decay belongs where
/// the voice was heard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VoiceRoute {
    /// Target mix id (`-1` = none).
    pub mix_id: i32,
    /// Target splitter id (`u32::MAX` = none).
    pub splitter_id: u32,
    /// Channel-resource ids for the voice's channels.
    pub channel_resource_ids: [i32; CHANNEL_COUNT_MAX],
    /// How many channels were rendered.
    pub channel_count: usize,
}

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
    /// Previous frame's output volume (for click-free sample-by-sample ramping).
    pub prev_volume: f32,
    /// Whether `prev_volume` has been initialized for this voice playback.
    pub prev_volume_initialized: bool,
    /// Target mix id (`-1` = none).
    pub mix_id: i32,
    /// Target splitter id (`u32::MAX` = none).
    pub splitter_id: u32,
    /// The voice's biquad filters (normalised to floating-point coefficients).
    pub biquad_filters: [BiquadFilterParameter2; 2],
    /// Channel-resource ids for the voice's channels.
    pub channel_resource_ids: [i32; CHANNEL_COUNT_MAX],
    /// The voice's queued wave buffers (4-slot circular ring).
    pub wave_buffers: [WaveBufferInternal; WAVE_BUFFER_COUNT],
    /// Per-slot validity flags in the 4-slot wave-buffer ring.
    pub wave_buffer_valid: [bool; WAVE_BUFFER_COUNT],
    /// Total queued wave-buffer count.
    pub wave_buffers_count: u32,
    /// Decoding-behaviour flags (REV5+; `DECODING_BEHAVIOUR_*`).
    pub decoding_behaviour: u16,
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
    /// Persistent per-channel GC-ADPCM streaming/loop predictor state carried
    /// across 5 ms render frames so only the current frame's samples are read
    /// and decoded from guest memory.
    pub adpcm_contexts: [AdpcmLoopContext; CHANNEL_COUNT_MAX],
    /// Trailing 4 decoded source samples per channel carried across 5 ms render
    /// frames as lookbehind history for 4-tap / 8-tap polyphase SRC (eliminates
    /// 200 Hz frame-boundary clicks on resampled voices).
    pub resampler_history: [[i16; 4]; CHANNEL_COUNT_MAX],
    /// Last rendered post-volume sample per channel for zero-pop stop/underrun depop.
    pub last_output_sample: [f32; CHANNEL_COUNT_MAX],
    /// Pending depop impulse amplitude per channel injected into target mix on stop/starve.
    pub pending_depop: [f32; CHANNEL_COUNT_MAX],
    /// The route `last_output_sample` and `pending_depop` were heard on.
    pub last_route: VoiceRoute,
}

impl VoiceServerState {
    /// Folds a guest update parameter into this voice state. A new voice
    /// (`is_new`) resets playback progress; streaming wave buffers are latched
    /// into the 4-slot circular ring whenever `sent_to_server == false`, and
    /// `flush_wave_buffer_count` / `PlayState::Stop` consume active slots.
    /// Mirrors `VoiceInfo.UpdateParameters` + `UpdateWaveBuffers`.
    ///
    /// Returns whether playback starts over, in which case no volume may ramp
    /// from what the voice played before.
    pub fn update(&mut self, parameter: &VoiceInParameter) -> bool {
        // Cutting a voice off, by stopping or pausing it or by handing its slot
        // to a new one, leaves its last output sample to decay.
        let keeps_playing =
            !parameter.is_new && parameter.in_use && parameter.play_state == PlayState::Start;
        if self.is_playing() && !keeps_playing {
            self.capture_depop();
        }

        let prev_play_state = self.play_state;
        let had_valid_buffers = self.wave_buffer_valid.iter().any(|&v| v);
        if parameter.is_new {
            self.played_sample_count = 0;
            self.played_wave_buffers_count = 0;
            self.voice_drop_flag = false;
            self.wave_buffers = [WaveBufferInternal::default(); WAVE_BUFFER_COUNT];
            self.wave_buffer_valid = [false; WAVE_BUFFER_COUNT];
            self.playback = [PlaybackState::default(); CHANNEL_COUNT_MAX];
            let start_idx =
                usize::try_from(parameter.wave_buffers_index).unwrap_or(0) % WAVE_BUFFER_COUNT;
            for pb in &mut self.playback {
                pb.buffer_index = start_idx;
            }
            self.biquad_states = [[BiquadState::default(); 2]; CHANNEL_COUNT_MAX];
            self.adpcm_contexts = [AdpcmLoopContext::default(); CHANNEL_COUNT_MAX];
            self.resampler_history = [[0; 4]; CHANNEL_COUNT_MAX];
            self.last_output_sample = [0.0; CHANNEL_COUNT_MAX];
            self.prev_volume = parameter.volume;
            self.prev_volume_initialized = true;
        }
        if parameter.reset_voice_drop_flag {
            self.voice_drop_flag = false;
        }

        // Restarting a previously stopped voice without `is_new` must resync
        // the ring read cursor to the guest's `wave_buffers_index` when no
        // prior buffers remain active, otherwise playback stays stuck on a
        // consumed slot.
        let restarted = !parameter.is_new
            && prev_play_state == PlayState::Stop
            && parameter.play_state == PlayState::Start
            && !had_valid_buffers;
        if restarted {
            let start_idx =
                usize::try_from(parameter.wave_buffers_index).unwrap_or(0) % WAVE_BUFFER_COUNT;
            for pb in &mut self.playback {
                pb.buffer_index = start_idx;
                pb.offset = 0;
                pb.loops_done = 0;
                pb.fraction = 0.0;
            }
            self.resampler_history = [[0; 4]; CHANNEL_COUNT_MAX];
            self.prev_volume = parameter.volume;
            self.prev_volume_initialized = true;
        }

        self.in_use = parameter.in_use;
        self.play_state = parameter.play_state;
        self.sample_format = parameter.sample_format;
        self.sample_rate = parameter.sample_rate;
        self.channel_count = parameter.channel_count;
        self.pitch = parameter.pitch;
        self.volume = parameter.volume;
        if !self.prev_volume_initialized {
            self.prev_volume = parameter.volume;
            self.prev_volume_initialized = true;
        }
        self.mix_id = parameter.mix_id;
        self.splitter_id = parameter.splitter_id;
        self.biquad_filters = parameter.effective_biquad_filters();
        self.channel_resource_ids = parameter.channel_resource_ids;
        self.wave_buffers_count = parameter.wave_buffers_count;
        self.decoding_behaviour = parameter.decoding_behaviour;
        self.data_source_state_address = parameter.data_source_state_address;
        self.src_quality = parameter.src_quality;

        // Latch newly submitted wave buffers (guest clears `sent_to_server`
        // when pushing a new or refilled slot into the 4-entry ring). Also
        // accept zero-size `is_end_of_stream` sentinel buffers so games
        // waiting on `played_wave_buffers_count` never stall.
        for (i, in_wb) in parameter.wave_buffers.iter().enumerate() {
            let valid_payload = (in_wb.address != 0 && in_wb.size != 0) || in_wb.is_end_of_stream;
            if !in_wb.sent_to_server && !self.wave_buffer_valid[i] && valid_payload {
                self.wave_buffers[i] = *in_wb;
                self.wave_buffer_valid[i] = true;
            }
        }

        // Flush requested wave buffers (REV5+).
        let flush_count = usize::from(parameter.flush_wave_buffer_count).min(WAVE_BUFFER_COUNT);
        if flush_count > 0 {
            let mut idx = self.playback[0].buffer_index % WAVE_BUFFER_COUNT;
            for _ in 0..flush_count {
                if self.wave_buffer_valid[idx] {
                    self.wave_buffer_valid[idx] = false;
                    for pb in &mut self.playback {
                        pb.buffer_index = (pb.buffer_index + 1) % WAVE_BUFFER_COUNT;
                        pb.completed_wave_buffers = pb.completed_wave_buffers.wrapping_add(1);
                        pb.offset = 0;
                        pb.loops_done = 0;
                    }
                    self.adpcm_contexts = [AdpcmLoopContext::default(); CHANNEL_COUNT_MAX];
                    self.resampler_history = [[0; 4]; CHANNEL_COUNT_MAX];
                }
                idx = (idx + 1) % WAVE_BUFFER_COUNT;
            }
            self.played_wave_buffers_count = self.playback[0].completed_wave_buffers;
        }

        // Transitioning into `PlayState::Stop` flushes queued wave buffers and
        // resets playback cursors (mirrors `PlayState.Stopping`).
        if self.play_state == PlayState::Stop && prev_play_state != PlayState::Stop {
            for i in 0..WAVE_BUFFER_COUNT {
                if self.wave_buffer_valid[i] {
                    self.wave_buffer_valid[i] = false;
                    for pb in &mut self.playback {
                        pb.buffer_index = (pb.buffer_index + 1) % WAVE_BUFFER_COUNT;
                        pb.completed_wave_buffers = pb.completed_wave_buffers.wrapping_add(1);
                    }
                }
            }
            for pb in &mut self.playback {
                pb.offset = 0;
                pb.played_sample_count = 0;
                pb.loops_done = 0;
                pb.fraction = 0.0;
            }
            self.adpcm_contexts = [AdpcmLoopContext::default(); CHANNEL_COUNT_MAX];
            self.resampler_history = [[0; 4]; CHANNEL_COUNT_MAX];
            self.played_sample_count = 0;
            self.played_wave_buffers_count = self.playback[0].completed_wave_buffers;
        }
        parameter.is_new || restarted
    }

    /// Moves the last output samples into the pending depop, so the next frame
    /// decays from them instead of dropping to silence.
    pub fn capture_depop(&mut self) {
        for (pending, last) in self
            .pending_depop
            .iter_mut()
            .zip(&mut self.last_output_sample)
        {
            *pending += std::mem::take(last);
        }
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
