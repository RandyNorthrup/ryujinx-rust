// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The voice data source: plays a queue of decoded wave buffers into a mix
//! buffer.
//!
//! Plays the buffers in order (with looping) and renders them, optionally
//! resampling. Mirrors the voice playback core of C#
//! `Renderer/Dsp/DataSourceHelper.ProcessWaveBuffers`.
//!
//! A voice owns a list of [`WaveBuffer`]s (each a region of decoded `i16`
//! samples -- the caller decodes PCM/ADPCM via [`dsp`](super::dsp)); a
//! [`VoiceState`] tracks the current buffer, the play offset, the loop count,
//! and the resampler fraction so playback continues seamlessly frame to frame.

use super::dsp::resample_low_quality;

/// One queued wave buffer: a region `[start, end)` of decoded `samples`.
///
/// Plays `[start, end)`, optionally looping back to `loop_start`. Mirrors C#
/// `Server.Voice.WaveBuffer` (the playback-relevant fields, over already-decoded
/// samples).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WaveBuffer {
    /// Decoded source samples.
    pub samples: Vec<i16>,
    /// First sample offset to play.
    pub start: usize,
    /// One-past-the-last sample offset to play (clamped to `samples.len()`).
    pub end: usize,
    /// Whether the buffer loops on reaching its end.
    pub should_loop: bool,
    /// Sample offset to jump back to when looping.
    pub loop_start: usize,
    /// One-past-the-last sample offset of the loop region (0 = use `end`).
    pub loop_end: usize,
    /// Number of additional loops (`-1` = loop forever).
    pub loop_count: i32,
    /// Whether this is the last buffer of the stream (voice finishes after it).
    pub is_end_of_stream: bool,
}

impl WaveBuffer {
    /// Convenience constructor for a non-looping buffer playing all of `samples`.
    #[must_use]
    pub fn new(samples: Vec<i16>) -> Self {
        let end = samples.len();
        Self {
            samples,
            start: 0,
            end,
            ..Self::default()
        }
    }

    /// The first-pass play end, clamped to the sample count.
    fn play_end(&self) -> usize {
        let end = if self.end == 0 {
            self.samples.len()
        } else {
            self.end
        };
        end.min(self.samples.len())
    }

    /// The end of the loop region, clamped (`loop_end == 0` falls back to the
    /// play end).
    fn loop_region_end(&self) -> usize {
        if self.loop_end > self.loop_start && self.loop_end <= self.samples.len() {
            self.loop_end
        } else {
            self.play_end()
        }
    }
}

/// The mutable playback state of a voice. `Copy` so it can be probed (read
/// ahead) without committing. Mirrors the playback fields of C# `VoiceState`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceState {
    /// Index of the wave buffer currently playing.
    pub buffer_index: usize,
    /// Sample offset within the current buffer.
    pub offset: usize,
    /// Total source samples played.
    pub played_sample_count: u64,
    /// Total wave buffers fully consumed (incremented when a buffer finishes without looping).
    pub completed_wave_buffers: u32,
    /// Loops completed in the current buffer.
    pub loops_done: i32,
    /// Resampler sub-sample position carried across frames.
    pub fraction: f32,
    /// Whether playback has finished (all buffers consumed).
    pub finished: bool,
}

impl Default for VoiceState {
    fn default() -> Self {
        Self {
            buffer_index: 0,
            offset: 0,
            played_sample_count: 0,
            completed_wave_buffers: 0,
            loops_done: 0,
            fraction: 0.0,
            finished: false,
        }
    }
}

impl VoiceState {
    /// Starts the voice at the first wave buffer's `start` offset.
    #[must_use]
    pub fn started(wave_buffers: &[WaveBuffer]) -> Self {
        Self {
            offset: wave_buffers.first().map_or(0, |w| w.start),
            ..Self::default()
        }
    }
}

/// Advances the voice by one source sample, returning it, or `None` once the
/// stream is finished. The single source of truth for the playback FSM (used by
/// both reading and committing).
fn next_sample(wave_buffers: &[WaveBuffer], state: &mut VoiceState) -> Option<i16> {
    // Bounded by the number of buffers: each iteration either yields a sample,
    // loops within a buffer, or advances to the next -- empty regions cannot
    // spin because looping requires a non-empty loop region.
    loop {
        if state.finished || state.buffer_index >= wave_buffers.len() {
            state.finished = true;
            return None;
        }
        let wave = &wave_buffers[state.buffer_index];
        let region_end = if state.loops_done == 0 {
            wave.play_end()
        } else {
            wave.loop_region_end()
        };

        if state.offset < region_end {
            let sample = wave.samples.get(state.offset).copied().unwrap_or(0);
            state.offset += 1;
            state.played_sample_count += 1;
            return Some(sample);
        }

        // Reached the region end: loop, or advance to the next buffer.
        let can_loop = wave.should_loop
            && (wave.loop_count < 0 || state.loops_done < wave.loop_count)
            && wave.loop_region_end() > wave.loop_start;
        if can_loop {
            state.loops_done += 1;
            state.offset = wave.loop_start;
        } else if wave.is_end_of_stream {
            state.completed_wave_buffers = state.completed_wave_buffers.wrapping_add(1);
            state.finished = true;
            return None;
        } else {
            state.completed_wave_buffers = state.completed_wave_buffers.wrapping_add(1);
            state.buffer_index += 1;
            state.loops_done = 0;
            state.offset = wave_buffers.get(state.buffer_index).map_or(0, |w| w.start);
        }
    }
}

/// Reads up to `out.len()` source samples into `out`, advancing `state`.
///
/// Zero-fills once the stream finishes. Returns the number of real samples
/// produced before finishing.
pub fn read_source_samples(
    wave_buffers: &[WaveBuffer],
    state: &mut VoiceState,
    out: &mut [i16],
) -> usize {
    let mut produced = 0;
    for slot in out.iter_mut() {
        match next_sample(wave_buffers, state) {
            Some(sample) => {
                *slot = sample;
                produced += 1;
            }
            None => *slot = 0,
        }
    }
    produced
}

/// Renders `out.len()` samples into the mix buffer `out` at the source rate.
///
/// No resampling -- the `SkipPitchAndSampleRateConversion` path -- advancing
/// `state`. Mix buffers hold the sample value as `f32` (not normalized).
pub fn render(wave_buffers: &[WaveBuffer], state: &mut VoiceState, out: &mut [f32]) {
    let mut source = vec![0i16; out.len()];
    read_source_samples(wave_buffers, state, &mut source);
    for (slot, &sample) in out.iter_mut().zip(&source) {
        *slot = f32::from(sample);
    }
}

/// Renders `out.len()` samples into the mix buffer `out`, resampling from the
/// source rate by `ratio = source_rate / target_rate`, advancing `state`.
///
/// Reads ahead (a probe over a copy of `state`) so the resampler has its
/// look-ahead sample, then commits the voice by exactly the number of source
/// samples the resampler consumed -- so successive frames never drift.
pub fn render_resampled(
    wave_buffers: &[WaveBuffer],
    state: &mut VoiceState,
    out: &mut [f32],
    ratio: f32,
) {
    if (ratio - 1.0).abs() < f32::EPSILON {
        render(wave_buffers, state, out);
        return;
    }

    let count_f = f32::from(u16::try_from(out.len()).unwrap_or(u16::MAX));
    let needed = num_traits::cast::<f32, usize>((count_f * ratio).ceil()).unwrap_or(0) + 2;

    // Probe: read the needed source window without committing the real state.
    let mut probe = *state;
    let mut source = vec![0i16; needed];
    read_source_samples(wave_buffers, &mut probe, &mut source);

    // Resample into the output (advances the carried fraction in `state`).
    let consumed = resample_low_quality(out, &source, ratio, &mut state.fraction);

    // Commit: advance the real voice by exactly the samples the resampler used.
    for _ in 0..consumed {
        if next_sample(wave_buffers, state).is_none() {
            break;
        }
    }
}

/// Advances a 4-slot circular wave-buffer ring by one source sample, clearing
/// each slot's validity flag and wrapping `buffer_index` modulo 4 as buffers
/// complete. Unlike [`next_sample`], hitting an empty/starved slot returns
/// `None` without permanently freezing `state.finished`, so streaming voices
/// seamlessly resume when the guest appends new wave buffers.
fn next_ring_sample<const N: usize>(
    wave_buffers: &[WaveBuffer; N],
    valid: &mut [bool; N],
    state: &mut VoiceState,
    reset_played_on_loop: bool,
) -> Option<i16> {
    if N == 0 {
        return None;
    }
    for _ in 0..(N * 2) {
        let idx = state.buffer_index % N;
        if !valid[idx] {
            return None;
        }
        let wave = &wave_buffers[idx];
        let (region_start, region_end) = if state.loops_done > 0
            && wave.loop_end > wave.loop_start
            && wave.loop_end <= wave.samples.len()
        {
            (wave.loop_start, wave.loop_end)
        } else {
            let start = wave.start.min(wave.samples.len());
            let end = wave.play_end().max(start);
            (start, end)
        };
        let region_len = region_end.saturating_sub(region_start);

        if state.offset < region_len {
            let sample = wave
                .samples
                .get(region_start + state.offset)
                .copied()
                .unwrap_or(0);
            state.offset += 1;
            state.played_sample_count += 1;
            // Immediately finalize/loop when the last sample of the region is
            // consumed so `completed_wave_buffers` and `valid[idx]` reflect
            // buffer completion on the very frame it finishes (matching HOS
            // `DataSourceHelper.ProcessWaveBuffers`).
            if state.offset >= region_len {
                state.offset = 0;
                let can_loop =
                    wave.should_loop && (wave.loop_count < 0 || state.loops_done < wave.loop_count);
                if can_loop {
                    state.loops_done += 1;
                    if reset_played_on_loop {
                        state.played_sample_count = 0;
                    }
                } else {
                    valid[idx] = false;
                    state.loops_done = 0;
                    state.completed_wave_buffers = state.completed_wave_buffers.wrapping_add(1);
                    state.buffer_index = (idx + 1) % N;
                    if wave.is_end_of_stream {
                        state.played_sample_count = 0;
                    }
                }
            }
            return Some(sample);
        }

        // Empty play region: mark consumed immediately and advance to next slot.
        state.offset = 0;
        valid[idx] = false;
        state.loops_done = 0;
        state.completed_wave_buffers = state.completed_wave_buffers.wrapping_add(1);
        state.buffer_index = (idx + 1) % N;
        if wave.is_end_of_stream {
            state.played_sample_count = 0;
        }
    }
    None
}

/// Renders `out.len()` samples from a circular wave-buffer ring into `out`.
///
/// Resamples by `ratio = (source_rate * pitch) / render_rate` when needed and
/// updates `state` + `valid` without permanently stalling on buffer starvation.
pub fn render_ring_resampled<const N: usize>(
    wave_buffers: &[WaveBuffer; N],
    valid: &mut [bool; N],
    state: &mut VoiceState,
    out: &mut [f32],
    ratio: f32,
    skip_src: bool,
    reset_played_on_loop: bool,
) {
    if skip_src || (ratio - 1.0).abs() < f32::EPSILON {
        for slot in out.iter_mut() {
            *slot = f32::from(
                next_ring_sample(wave_buffers, valid, state, reset_played_on_loop).unwrap_or(0),
            );
        }
        return;
    }

    let count_f = f32::from(u16::try_from(out.len()).unwrap_or(u16::MAX));
    let needed = num_traits::cast::<f32, usize>((count_f * ratio).ceil()).unwrap_or(0) + 2;

    // Probe without mutating real state so resampler look-ahead stays exact.
    let mut probe_state = *state;
    let mut probe_valid = *valid;
    let mut source = vec![0i16; needed];
    for slot in &mut source {
        *slot = next_ring_sample(
            wave_buffers,
            &mut probe_valid,
            &mut probe_state,
            reset_played_on_loop,
        )
        .unwrap_or(0);
    }

    let consumed = resample_low_quality(out, &source, ratio, &mut state.fraction);

    for _ in 0..consumed {
        if next_ring_sample(wave_buffers, valid, state, reset_played_on_loop).is_none() {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{VoiceState, WaveBuffer, read_source_samples, render, render_resampled};

    fn approx(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-4, "{x} != {y}");
        }
    }

    #[test]
    fn plays_a_single_buffer_then_silence() {
        let buffers = [WaveBuffer::new(vec![1, 2, 3])];
        let mut state = VoiceState::started(&buffers);
        let mut out = [0i16; 5];
        let produced = read_source_samples(&buffers, &mut state, &mut out);
        assert_eq!(produced, 3);
        assert_eq!(out, [1, 2, 3, 0, 0]);
        assert!(state.finished);
        assert_eq!(state.played_sample_count, 3);
    }

    #[test]
    fn plays_multiple_buffers_in_sequence() {
        let buffers = [WaveBuffer::new(vec![1, 2]), WaveBuffer::new(vec![3, 4, 5])];
        let mut state = VoiceState::started(&buffers);
        let mut out = [0i16; 5];
        read_source_samples(&buffers, &mut state, &mut out);
        assert_eq!(out, [1, 2, 3, 4, 5]);
    }

    #[test]
    fn finite_loop_repeats_then_advances() {
        // [10,20] looping twice, then a trailing buffer [99].
        let looped = WaveBuffer {
            should_loop: true,
            loop_start: 0,
            loop_count: 2, // plays the region 1 + 2 = 3 times
            ..WaveBuffer::new(vec![10, 20])
        };
        let buffers = [looped, WaveBuffer::new(vec![99])];
        let mut state = VoiceState::started(&buffers);
        let mut out = [0i16; 8];
        read_source_samples(&buffers, &mut state, &mut out);
        // 10,20 x3 then 99 then silence.
        assert_eq!(out, [10, 20, 10, 20, 10, 20, 99, 0]);
    }

    #[test]
    fn infinite_loop_never_finishes() {
        let buffers = [WaveBuffer {
            should_loop: true,
            loop_start: 0,
            loop_count: -1,
            ..WaveBuffer::new(vec![7, 8])
        }];
        let mut state = VoiceState::started(&buffers);
        let mut out = [0i16; 6];
        let produced = read_source_samples(&buffers, &mut state, &mut out);
        assert_eq!(produced, 6);
        assert_eq!(out, [7, 8, 7, 8, 7, 8]);
        assert!(!state.finished);
    }

    #[test]
    fn end_of_stream_stops_even_without_loop() {
        let buffers = [
            WaveBuffer {
                is_end_of_stream: true,
                ..WaveBuffer::new(vec![5, 6])
            },
            WaveBuffer::new(vec![100]), // never reached
        ];
        let mut state = VoiceState::started(&buffers);
        let mut out = [0i16; 4];
        read_source_samples(&buffers, &mut state, &mut out);
        assert_eq!(out, [5, 6, 0, 0]);
        assert!(state.finished);
    }

    #[test]
    fn render_writes_value_preserving_floats() {
        let buffers = [WaveBuffer::new(vec![100, -200, 300])];
        let mut state = VoiceState::started(&buffers);
        let mut out = [0.0f32; 3];
        render(&buffers, &mut state, &mut out);
        approx(&out, &[100.0, -200.0, 300.0]);
    }

    #[test]
    fn resampled_render_matches_manual_downsample_and_does_not_drift() {
        // ratio 2.0: every other source sample, across two frames seamlessly.
        let buffers = [WaveBuffer::new((1..=16).collect())];
        let mut state = VoiceState::started(&buffers);
        let mut frame_a = [0.0f32; 4];
        render_resampled(&buffers, &mut state, &mut frame_a, 2.0);
        approx(&frame_a, &[1.0, 3.0, 5.0, 7.0]);
        let mut frame_b = [0.0f32; 4];
        render_resampled(&buffers, &mut state, &mut frame_b, 2.0);
        // Seamless continuation (no repeated/skipped samples at the boundary).
        approx(&frame_b, &[9.0, 11.0, 13.0, 15.0]);
    }
}
