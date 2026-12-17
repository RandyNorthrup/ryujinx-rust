// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The audio render pipeline: mixes a set of [`Voice`]s into mix buffers.
//!
//! Composes the [`voice`](super::voice) data source, the
//! [`command`](super::command) mix buffers, and the [`dsp`](super::dsp)
//! primitives into one working software renderer that produces output samples.
//!
//! This is the host-side render core that the `audren:u` service drives: the
//! exact `RequestUpdate` parameter marshalling and the upstream command
//! generator/state model build on this pipeline (a follow-up). Each
//! [`render_frame`](AudioRenderer::render_frame) clears the mix buffers, renders
//! every playing voice (decode/resample) into a scratch buffer, and mixes it
//! into its destination mix buffer at the voice volume.

use super::command::{Command, CommandList};
use super::dsp::saturate_to_i16;
use super::voice::{VoiceState, WaveBuffer, render_resampled};

/// A sample rate (Hz) as `f32`. Rates are well under f32's 24-bit exact range.
fn rate_hz(rate: u32) -> f32 {
    num_traits::cast::<u32, f32>(rate).unwrap_or(1.0)
}

/// A single audio voice: a queue of wave buffers plus its routing and gain.
#[derive(Debug, Clone)]
pub struct Voice {
    /// The wave buffers this voice plays (decoded `i16` samples).
    pub wave_buffers: Vec<WaveBuffer>,
    /// The playback state (advanced each frame).
    pub state: VoiceState,
    /// Linear output gain.
    pub volume: f32,
    /// Destination mix-buffer index.
    pub mix_index: usize,
    /// Source sample rate of the voice's data (Hz).
    pub sample_rate: u32,
    /// Whether the voice is currently playing.
    pub playing: bool,
}

impl Voice {
    /// Creates a playing voice over `wave_buffers` at `sample_rate`, routed to
    /// mix buffer `mix_index` with unity gain.
    #[must_use]
    pub fn new(wave_buffers: Vec<WaveBuffer>, sample_rate: u32, mix_index: usize) -> Self {
        let state = VoiceState::started(&wave_buffers);
        Self {
            wave_buffers,
            state,
            volume: 1.0,
            mix_index,
            sample_rate,
            playing: true,
        }
    }
}

/// The audio render system: owns the voices and the mix buffers, and renders one
/// audio frame at a time at the target sample rate.
#[derive(Debug)]
pub struct AudioRenderer {
    command_list: CommandList,
    voices: Vec<Voice>,
    mix_buffer_count: usize,
    scratch_index: usize,
    target_sample_rate: u32,
}

impl AudioRenderer {
    /// Creates a renderer with `mix_buffer_count` mix buffers of `sample_count`
    /// samples each, rendering at `target_sample_rate`.
    #[must_use]
    pub fn new(mix_buffer_count: usize, sample_count: usize, target_sample_rate: u32) -> Self {
        // One extra buffer is reserved as the per-voice scratch.
        let command_list = CommandList::new(mix_buffer_count + 1, sample_count);
        Self {
            command_list,
            voices: Vec::new(),
            mix_buffer_count,
            scratch_index: mix_buffer_count,
            target_sample_rate,
        }
    }

    /// Number of samples per mix buffer (one frame).
    #[must_use]
    pub const fn sample_count(&self) -> usize {
        self.command_list.sample_count()
    }

    /// Adds `voice`, returning its index.
    ///
    /// # Panics
    ///
    /// Panics if the voice routes to a mix buffer outside `mix_buffer_count`.
    pub fn add_voice(&mut self, voice: Voice) -> usize {
        assert!(
            voice.mix_index < self.mix_buffer_count,
            "mix index out of range"
        );
        self.voices.push(voice);
        self.voices.len() - 1
    }

    /// Mutable access to a voice.
    pub fn voice_mut(&mut self, index: usize) -> &mut Voice {
        &mut self.voices[index]
    }

    /// Renders one frame: clears the mix buffers, then decodes/resamples and
    /// mixes every playing voice into its destination buffer.
    pub fn render_frame(&mut self) {
        for index in 0..=self.mix_buffer_count {
            self.command_list.buffer_mut(index).fill(0.0);
        }

        let sample_count = self.command_list.sample_count();
        for index in 0..self.voices.len() {
            if !self.voices[index].playing {
                continue;
            }
            let ratio = rate_hz(self.voices[index].sample_rate) / rate_hz(self.target_sample_rate);
            let (volume, mix_index) = (self.voices[index].volume, self.voices[index].mix_index);

            let mut scratch = vec![0.0f32; sample_count];
            {
                let voice = &mut self.voices[index];
                render_resampled(&voice.wave_buffers, &mut voice.state, &mut scratch, ratio);
                if voice.state.finished {
                    voice.playing = false;
                }
            }

            // Mix the rendered voice into its destination via the mix command.
            self.command_list
                .buffer_mut(self.scratch_index)
                .copy_from_slice(&scratch);
            self.command_list.run(&[Command::Mix {
                input: self.scratch_index,
                output: mix_index,
                volume,
            }]);
        }
    }

    /// The rendered samples of mix buffer `index` (the value-preserving `f32`).
    #[must_use]
    pub fn mix_buffer(&self, index: usize) -> &[f32] {
        self.command_list.buffer(index)
    }

    /// The rendered output of mix buffer `index` as saturated `i16` PCM (the sink
    /// conversion).
    #[must_use]
    pub fn output_pcm16(&self, index: usize) -> Vec<i16> {
        self.command_list
            .buffer(index)
            .iter()
            .map(|&s| saturate_to_i16(s))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{AudioRenderer, Voice};
    use crate::renderer::voice::WaveBuffer;

    #[test]
    fn single_voice_renders_into_its_mix_buffer() {
        let mut renderer = AudioRenderer::new(2, 4, 48_000);
        let voice = Voice::new(vec![WaveBuffer::new(vec![100, 200, 300, 400])], 48_000, 0);
        renderer.add_voice(voice);
        renderer.render_frame();
        assert_eq!(renderer.output_pcm16(0), vec![100, 200, 300, 400]);
        // The other mix buffer is untouched (silent).
        assert_eq!(renderer.output_pcm16(1), vec![0, 0, 0, 0]);
    }

    #[test]
    fn voice_volume_scales_with_round_to_even() {
        let mut renderer = AudioRenderer::new(1, 4, 48_000);
        let mut voice = Voice::new(vec![WaveBuffer::new(vec![100, 200, 300, 401])], 48_000, 0);
        voice.volume = 0.5;
        renderer.add_voice(voice);
        renderer.render_frame();
        // round_half_to_even(x * 0.5).
        assert_eq!(renderer.output_pcm16(0), vec![50, 100, 150, 200]);
    }

    #[test]
    fn two_voices_mix_into_the_same_buffer() {
        let mut renderer = AudioRenderer::new(1, 4, 48_000);
        renderer.add_voice(Voice::new(
            vec![WaveBuffer::new(vec![10, 20, 30, 40])],
            48_000,
            0,
        ));
        let mut v2 = Voice::new(vec![WaveBuffer::new(vec![1, 2, 3, 4])], 48_000, 0);
        v2.volume = 2.0;
        renderer.add_voice(v2);
        renderer.render_frame();
        // 10+2, 20+4, 30+6, 40+8.
        assert_eq!(renderer.output_pcm16(0), vec![12, 24, 36, 48]);
    }

    #[test]
    fn a_half_rate_voice_is_upsampled_to_the_target() {
        // Source 24 kHz into a 48 kHz target -> ratio 0.5 (each source sample
        // held for ~2 outputs). The output stays within the source range.
        let mut renderer = AudioRenderer::new(1, 8, 48_000);
        renderer.add_voice(Voice::new(
            vec![WaveBuffer::new(vec![1000, 2000, 3000, 4000])],
            24_000,
            0,
        ));
        renderer.render_frame();
        let out = renderer.output_pcm16(0);
        assert_eq!(out[0], 1000);
        assert!(out.iter().all(|&s| (0..=4000).contains(&s)));
    }

    #[test]
    fn output_saturates_to_i16_range() {
        let mut renderer = AudioRenderer::new(1, 2, 48_000);
        let mut voice = Voice::new(vec![WaveBuffer::new(vec![20000, 20000])], 48_000, 0);
        voice.volume = 4.0; // 80000 -> saturates to i16::MAX
        renderer.add_voice(voice);
        renderer.render_frame();
        assert_eq!(renderer.output_pcm16(0), vec![i16::MAX, i16::MAX]);
    }

    #[test]
    fn finished_voice_stops_playing() {
        let mut renderer = AudioRenderer::new(1, 4, 48_000);
        renderer.add_voice(Voice::new(vec![WaveBuffer::new(vec![5, 6])], 48_000, 0));
        renderer.render_frame();
        assert_eq!(renderer.output_pcm16(0), vec![5, 6, 0, 0]);
        // Second frame: the voice finished, so it contributes silence.
        renderer.render_frame();
        assert_eq!(renderer.output_pcm16(0), vec![0, 0, 0, 0]);
        assert!(!renderer.voice_mut(0).playing);
    }
}
