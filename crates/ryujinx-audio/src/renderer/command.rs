// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The audio-renderer command list and its mix-buffer commands. Mirrors the
//! per-frame DSP graph of C# `Renderer/Dsp/Command`.
//!
//! The renderer expresses one audio frame as an ordered list of [`Command`]s
//! over a flat array of equal-length **mix buffers** (the [`CommandList`]'s
//! working memory). Commands clear, copy, scale, mix, and filter those buffers;
//! voices decode into them (data-source commands, a follow-up) and sinks read
//! the final buffers out. This module implements the foundational buffer
//! commands that compose the [`dsp`](super::dsp) primitives.

use super::dsp::math::madd;
use super::dsp::{BiquadFilter, BiquadState};

/// `MultiplyRoundUp`: `round_half_to_even(a * b)`. Mirrors C#
/// `FloatingPointHelper.MultiplyRoundUp` (the scalar reference path,
/// `MathF.Round`).
fn multiply_round_up(a: f32, b: f32) -> f32 {
    (a * b).round_ties_even()
}

/// Per-sample decay factor of the depop tail at a 48 kHz render rate.
/// (`DepopForMixBuffersCommand`.)
const DEPOP_DECAY_48K: f32 = 0.962_189;
/// Per-sample decay factor of the depop tail at a 32 kHz render rate.
const DEPOP_DECAY_32K: f32 = 0.943_695;

/// Decays `depop_value` into `buffer` sample-by-sample and returns the residual
/// to carry into the next frame. Mirrors `DepopForMixBuffersCommand`'s
/// `ProcessDepopMix`: a negative residual subtracts the decaying tail, a
/// positive one adds it.
///
/// Every step truncates toward zero. Rounding to nearest, as C#'s
/// `MultiplyRoundDown` does, stalls the decay at a small DC offset that never
/// goes away.
fn process_depop_mix(buffer: &mut [f32], depop_value: f32, decay: f32) -> f32 {
    if depop_value < 0.0 {
        let mut value = -depop_value;
        for sample in buffer.iter_mut() {
            value = (decay * value).trunc();
            *sample -= value;
        }
        -value
    } else {
        let mut value = depop_value;
        for sample in buffer.iter_mut() {
            value = (decay * value).trunc();
            *sample += value;
        }
        value
    }
}

/// One operation over the mix buffers. Buffer operands are buffer indices into
/// the [`CommandList`]; `volume` operands are linear gains. Mirrors the
/// corresponding C# `*Command` types.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Command {
    /// Zero the buffer at `index`. (`ClearMixBufferCommand`.)
    ClearMixBuffer {
        /// Buffer to clear.
        index: usize,
    },
    /// Copy `input` to `output`. (`CopyMixBufferCommand`.)
    CopyMixBuffer {
        /// Source buffer.
        input: usize,
        /// Destination buffer.
        output: usize,
    },
    /// `output[i] += round(input[i] * volume)`. (`MixCommand`.)
    Mix {
        /// Source buffer.
        input: usize,
        /// Accumulator buffer.
        output: usize,
        /// Linear gain.
        volume: f32,
    },
    /// `output[i] += round(input[i] * volume)` with `volume` ramping linearly
    /// from `volume0` to `volume1`. (`MixRampCommand`.)
    MixRamp {
        /// Source buffer.
        input: usize,
        /// Accumulator buffer.
        output: usize,
        /// Starting gain.
        volume0: f32,
        /// Ending gain.
        volume1: f32,
    },
    /// `output[i] = round(input[i] * volume)`. (`VolumeCommand`.)
    Volume {
        /// Source buffer.
        input: usize,
        /// Destination buffer.
        output: usize,
        /// Linear gain.
        volume: f32,
    },
    /// `output[i] = round(input[i] * volume)` with `volume` ramping linearly
    /// from `volume0` to `volume1`. (`VolumeRampCommand`.)
    VolumeRamp {
        /// Source buffer.
        input: usize,
        /// Destination buffer.
        output: usize,
        /// Starting gain.
        volume0: f32,
        /// Ending gain.
        volume1: f32,
    },
    /// Applies a biquad `filter` (with persistent state at `state_index`) from
    /// `input` to `output`, resetting the state first when `reset`.
    /// (`BiquadFilterCommand`.)
    BiquadFilter {
        /// Source buffer.
        input: usize,
        /// Destination buffer.
        output: usize,
        /// The filter coefficients.
        filter: BiquadFilter,
        /// Index into the command list's biquad-state pool.
        state_index: usize,
        /// Reset the filter state before processing.
        reset: bool,
    },
    /// Downmixes a 6-channel surround `inputs` (front-left, front-right,
    /// front-centre, low-frequency, back-left, back-right) to stereo in
    /// `outputs[0]`/`outputs[1]`, clearing the remaining four output channels.
    /// (`DownMixSurroundToStereoCommand`.)
    DownMixSurroundToStereo {
        /// The six surround source buffers (FL, FR, FC, LFE, BL, BR).
        inputs: [usize; 6],
        /// The six destination buffers (L, R, then four cleared channels).
        outputs: [usize; 6],
        /// Downmix coefficients `[front, centre, lfe, back]`.
        coefficients: [f32; 4],
    },
    /// Applies the decaying depop tail (accumulated by
    /// [`CommandList::prepare_depop`]) into the mix buffers
    /// `[mix_buffer_offset, mix_buffer_offset + mix_buffer_count)`, carrying each
    /// buffer's residual to the next frame. Removes the click that would
    /// otherwise occur when a voice stops mid-buffer with a non-zero last sample.
    /// (`DepopForMixBuffersCommand`.)
    DepopForMixBuffers {
        /// First mix buffer to apply the depop tail to.
        mix_buffer_offset: usize,
        /// Number of consecutive mix buffers to process.
        mix_buffer_count: usize,
        /// Render sample rate; selects the decay constant (48000 vs 32000 Hz).
        sample_rate: u32,
    },
}

/// The renderer's per-frame working memory: a flat array of `buffer_count`
/// mix buffers, each `sample_count` samples long, plus a pool of persistent
/// biquad-filter states. Mirrors C# `CommandList`.
#[derive(Debug, Clone)]
pub struct CommandList {
    buffers: Vec<f32>,
    sample_count: usize,
    buffer_count: usize,
    biquad_states: Vec<BiquadState>,
    /// Per-mix-buffer depop residual, carried across frames (one entry per mix
    /// buffer). Mirrors C# `MixState`/`DepopBuffer`.
    depop_buffer: Vec<f32>,
}

impl CommandList {
    /// Creates a command list with `buffer_count` zeroed mix buffers of
    /// `sample_count` samples each.
    ///
    /// # Panics
    ///
    /// Panics if `buffer_count` or `sample_count` is zero.
    #[must_use]
    pub fn new(buffer_count: usize, sample_count: usize) -> Self {
        assert!(buffer_count > 0 && sample_count > 0);
        Self {
            buffers: vec![0.0; buffer_count * sample_count],
            sample_count,
            buffer_count,
            biquad_states: Vec::new(),
            depop_buffer: vec![0.0; buffer_count],
        }
    }

    /// The number of samples in each mix buffer.
    #[must_use]
    pub const fn sample_count(&self) -> usize {
        self.sample_count
    }

    /// The number of mix buffers.
    #[must_use]
    pub const fn buffer_count(&self) -> usize {
        self.buffer_count
    }

    const fn range(&self, index: usize) -> std::ops::Range<usize> {
        let start = index * self.sample_count;
        start..start + self.sample_count
    }

    /// The mix buffer at `index`.
    #[must_use]
    pub fn buffer(&self, index: usize) -> &[f32] {
        &self.buffers[self.range(index)]
    }

    /// Mutable access to the mix buffer at `index`.
    pub fn buffer_mut(&mut self, index: usize) -> &mut [f32] {
        let range = self.range(index);
        &mut self.buffers[range]
    }

    /// Reserves at least `count` persistent biquad-filter states (for
    /// [`Command::BiquadFilter`] operands). States persist across frames.
    pub fn reserve_biquad_states(&mut self, count: usize) {
        if self.biquad_states.len() < count {
            self.biquad_states.resize(count, BiquadState::default());
        }
    }

    /// Executes `commands` in order against the mix buffers.
    pub fn run(&mut self, commands: &[Command]) {
        for &command in commands {
            self.run_one(command);
        }
    }

    /// Copies mix buffer `input` over mix buffer `output`.
    fn copy_buffer(&mut self, input: usize, output: usize) {
        let source = self.range(input);
        let target = self.range(output);
        self.buffers.copy_within(source, target.start);
    }

    /// Hands every sample of mix buffer `output` to `apply` along with the sample
    /// of `input` at the same position. The two may be the same buffer.
    fn combine(&mut self, input: usize, output: usize, mut apply: impl FnMut(&mut f32, f32)) {
        for (source, target) in self.range(input).zip(self.range(output)) {
            let sample = self.buffers[source];
            apply(&mut self.buffers[target], sample);
        }
    }

    fn run_one(&mut self, command: Command) {
        match command {
            Command::ClearMixBuffer { index } => self.buffer_mut(index).fill(0.0),
            Command::CopyMixBuffer { input, output } => {
                self.copy_buffer(input, output);
            }
            Command::Mix {
                input,
                output,
                volume,
            } => {
                self.combine(input, output, |o, s| *o += multiply_round_up(s, volume));
            }
            Command::MixRamp {
                input,
                output,
                volume0,
                volume1,
            } => self.ramp(input, output, volume0, volume1, true),
            Command::Volume {
                input,
                output,
                volume,
            } => {
                self.combine(input, output, |o, s| *o = multiply_round_up(s, volume));
            }
            Command::VolumeRamp {
                input,
                output,
                volume0,
                volume1,
            } => self.ramp(input, output, volume0, volume1, false),
            Command::BiquadFilter {
                input,
                output,
                filter,
                state_index,
                reset,
            } => {
                self.reserve_biquad_states(state_index + 1);
                if reset {
                    self.biquad_states[state_index].reset();
                }
                self.copy_buffer(input, output);
                let range = self.range(output);
                filter.process_in_place(
                    &mut self.biquad_states[state_index],
                    &mut self.buffers[range],
                );
            }
            Command::DownMixSurroundToStereo {
                inputs,
                outputs,
                coefficients,
            } => self.down_mix_surround_to_stereo(inputs, outputs, coefficients),
            Command::DepopForMixBuffers {
                mix_buffer_offset,
                mix_buffer_count,
                sample_rate,
            } => self.depop_for_mix_buffers(mix_buffer_offset, mix_buffer_count, sample_rate),
        }
    }

    /// Accumulates each non-zero voice last sample in `last_samples` into the
    /// persistent depop buffer (mix buffer `buffer_offset + i`), zeroing the
    /// consumed entries. Mirrors `DepopPrepareCommand`: the renderer calls this
    /// after rendering a voice, then enqueues a [`Command::DepopForMixBuffers`]
    /// to bleed the accumulated residual out over the next frame.
    ///
    /// # Panics
    ///
    /// Panics if `buffer_offset + last_samples.len()` exceeds the mix buffer
    /// count.
    pub fn prepare_depop(&mut self, buffer_offset: usize, last_samples: &mut [f32]) {
        for (i, sample) in last_samples.iter_mut().enumerate() {
            if *sample != 0.0 {
                self.depop_buffer[buffer_offset + i] += *sample;
                *sample = 0.0;
            }
        }
    }

    /// The current depop residual for the mix buffer at `index`.
    #[must_use]
    pub fn depop_value(&self, index: usize) -> f32 {
        self.depop_buffer[index]
    }

    /// Bleeds the depop residual out of buffers `[offset, offset + count)` over
    /// this frame (mirrors `DepopForMixBuffersCommand`), carrying each buffer's
    /// remaining residual forward.
    fn depop_for_mix_buffers(&mut self, offset: usize, count: usize, sample_rate: u32) {
        let decay = if sample_rate == 48_000 {
            DEPOP_DECAY_48K
        } else {
            DEPOP_DECAY_32K
        };
        let end = (offset + count).min(self.buffer_count);
        for i in offset..end {
            let depop_value = self.depop_buffer[i];
            if depop_value != 0.0 {
                let range = self.range(i);
                let residual = process_depop_mix(&mut self.buffers[range], depop_value, decay);
                self.depop_buffer[i] = residual;
            }
        }
    }

    /// Downmixes 6 surround channels to stereo (mirrors C#
    /// `DownMixSurroundToStereoCommand`): `out = round(back*c3 + lfe*c2 +
    /// centre*c1 + front*c0)` for each of L/R, then clears the four remaining
    /// output channels.
    fn down_mix_surround_to_stereo(
        &mut self,
        inputs: [usize; 6],
        outputs: [usize; 6],
        coefficients: [f32; 4],
    ) {
        let [front, centre, lfe, back] = coefficients;
        let mix = |b: f32, l: f32, c: f32, f: f32| {
            madd(back, b, madd(lfe, l, madd(centre, c, front * f))).round_ties_even()
        };

        let inputs = inputs.map(|index| self.range(index).start);
        let [left, right] = [outputs[0], outputs[1]].map(|index| self.range(index).start);
        for i in 0..self.sample_count {
            // All six are read before either is written: an output may be an input.
            let [fl, fr, fc, lf, bl, br] = inputs.map(|start| self.buffers[start + i]);
            self.buffers[left + i] = mix(bl, lf, fc, fl);
            self.buffers[right + i] = mix(br, lf, fc, fr);
        }
        for &output in &outputs[2..6] {
            self.buffer_mut(output).fill(0.0);
        }
    }

    /// Shared body of `MixRamp` (accumulate) and `VolumeRamp` (replace).
    fn ramp(&mut self, input: usize, output: usize, volume0: f32, volume1: f32, mix: bool) {
        // Audio frames are short (<= a few hundred samples), so the count is
        // exactly representable as f32 via u16.
        let count = f32::from(u16::try_from(self.sample_count).unwrap_or(1));
        let step = (volume1 - volume0) / count;
        let mut volume = volume0;
        self.combine(input, output, |o, s| {
            let value = multiply_round_up(s, volume);
            if mix {
                *o += value;
            } else {
                *o = value;
            }
            volume += step;
        });
    }
}

#[cfg(test)]
mod tests {
    use super::{Command, CommandList};
    use crate::renderer::dsp::BiquadFilter;

    fn list() -> CommandList {
        CommandList::new(4, 8)
    }

    #[test]
    fn clear_and_copy() {
        let mut cl = list();
        cl.buffer_mut(0)
            .copy_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        cl.run(&[Command::CopyMixBuffer {
            input: 0,
            output: 1,
        }]);
        assert_eq!(cl.buffer(1), cl.buffer(0));
        cl.run(&[Command::ClearMixBuffer { index: 0 }]);
        assert!(cl.buffer(0).iter().all(|&s| s == 0.0));
    }

    #[test]
    fn volume_replaces_and_rounds() {
        let mut cl = list();
        cl.buffer_mut(0)
            .copy_from_slice(&[10.0, 20.0, 30.0, 40.0, -10.0, 0.4, 0.5, 1.5]);
        cl.run(&[Command::Volume {
            input: 0,
            output: 1,
            volume: 0.5,
        }]);
        // round_half_to_even(x * 0.5).
        let approx = |a: f32, b: f32| assert!((a - b).abs() < 1e-4, "{a} != {b}");
        approx(cl.buffer(1)[0], 5.0);
        approx(cl.buffer(1)[5], 0.0); // round(0.2) = 0
        approx(cl.buffer(1)[6], 0.0); // round(0.25) = 0
        approx(cl.buffer(1)[7], 1.0); // round(0.75) = 1
    }

    #[test]
    fn mix_accumulates() {
        let mut cl = list();
        cl.buffer_mut(0).fill(100.0);
        cl.buffer_mut(1).fill(8.0); // mix buffer 1 into 2
        cl.buffer_mut(2).fill(0.0);
        cl.run(&[
            Command::Mix {
                input: 0,
                output: 2,
                volume: 0.5,
            }, // += 50
            Command::Mix {
                input: 1,
                output: 2,
                volume: 0.25,
            }, // += 2
        ]);
        assert!(cl.buffer(2).iter().all(|&s| (s - 52.0).abs() < 1e-3));
    }

    #[test]
    fn volume_ramp_interpolates() {
        let mut cl = CommandList::new(2, 4);
        cl.buffer_mut(0).fill(100.0);
        // ramp 0.0 -> 1.0 over 4 samples: step 0.25; volumes 0, .25, .5, .75.
        cl.run(&[Command::VolumeRamp {
            input: 0,
            output: 1,
            volume0: 0.0,
            volume1: 1.0,
        }]);
        let approx = |a: f32, b: f32| assert!((a - b).abs() < 1e-4, "{a} != {b}");
        approx(cl.buffer(1)[0], 0.0); // round(0)
        approx(cl.buffer(1)[1], 25.0); // round(25)
        approx(cl.buffer(1)[2], 50.0);
        approx(cl.buffer(1)[3], 75.0);
    }

    #[test]
    fn biquad_state_persists_across_runs() {
        // A one-pole low-pass (unity DC gain): feeding DC across two frames lets
        // the output keep converging -- only possible if the state carries over.
        let a = 0.9f32;
        let filter = BiquadFilter::new([1.0 - a, 0.0, 0.0], [a, 0.0]);
        let mut cl = CommandList::new(2, 64);
        cl.buffer_mut(0).fill(1000.0);

        let cmd = Command::BiquadFilter {
            input: 0,
            output: 1,
            filter,
            state_index: 0,
            reset: false,
        };
        cl.run(&[cmd]);
        let after_first = cl.buffer(1)[63];
        // Second frame continues from the carried state -> closer to 1000.
        cl.run(&[cmd]);
        let after_second = cl.buffer(1)[63];
        assert!(after_second > after_first);
        assert!(after_second <= 1000.5);
    }

    #[test]
    fn a_small_mix_graph() {
        // Two source buffers mixed into an output: clear, then mix each.
        let mut cl = CommandList::new(3, 16);
        cl.buffer_mut(0).fill(40.0);
        cl.buffer_mut(1).fill(80.0);
        cl.run(&[
            Command::ClearMixBuffer { index: 2 },
            Command::Mix {
                input: 0,
                output: 2,
                volume: 1.0,
            }, // +40
            Command::Mix {
                input: 1,
                output: 2,
                volume: 0.5,
            }, // +40
        ]);
        assert!(cl.buffer(2).iter().all(|&s| (s - 80.0).abs() < 1e-3));
    }

    #[test]
    fn downmix_surround_to_stereo_combines_and_clears() {
        // 12 buffers: 0..6 = surround inputs, 6..12 = outputs.
        let mut cl = CommandList::new(12, 4);
        cl.buffer_mut(0).fill(100.0); // FL
        cl.buffer_mut(1).fill(200.0); // FR
        cl.buffer_mut(2).fill(40.0); // FC
        cl.buffer_mut(3).fill(20.0); // LFE
        cl.buffer_mut(4).fill(10.0); // BL
        cl.buffer_mut(5).fill(30.0); // BR
        // Mark the output channels so we can confirm 8..12 get cleared.
        for o in 6..12 {
            cl.buffer_mut(o).fill(7.0);
        }
        // coefficients [front, centre, lfe, back].
        let coefficients = [1.0, 0.5, 0.25, 0.5];
        cl.run(&[Command::DownMixSurroundToStereo {
            inputs: [0, 1, 2, 3, 4, 5],
            outputs: [6, 7, 8, 9, 10, 11],
            coefficients,
        }]);
        // L = round(0.5*BL + 0.25*LFE + 0.5*FC + 1*FL) = 5 + 5 + 20 + 100 = 130.
        assert!((cl.buffer(6)[0] - 130.0).abs() < 1e-3);
        // R = round(0.5*BR + 0.25*LFE + 0.5*FC + 1*FR) = 15 + 5 + 20 + 200 = 240.
        assert!((cl.buffer(7)[0] - 240.0).abs() < 1e-3);
        // The four surround output channels are cleared.
        for o in 8..12 {
            assert!(
                cl.buffer(o).iter().all(|&s| s == 0.0),
                "channel {o} cleared"
            );
        }
    }

    #[test]
    fn prepare_depop_accumulates_nonzero_last_samples_and_clears_them() {
        let mut cl = list();
        // Voice last samples for mix buffers 0..4; 0 and 2 are silent.
        let mut last_samples = [0.0f32, 5.0, 0.0, -3.0];
        cl.prepare_depop(0, &mut last_samples);
        assert!((cl.depop_value(0) - 0.0).abs() < 1e-6);
        assert!((cl.depop_value(1) - 5.0).abs() < 1e-6);
        assert!((cl.depop_value(2) - 0.0).abs() < 1e-6);
        assert!((cl.depop_value(3) - (-3.0)).abs() < 1e-6);
        // Consumed entries are zeroed; untouched (silent) ones stay zero.
        assert!(last_samples.iter().all(|&s| s == 0.0));

        // A second voice into the same buffers accumulates.
        let mut more = [1.0f32, 2.0, 0.0, 0.0];
        cl.prepare_depop(0, &mut more);
        assert!((cl.depop_value(0) - 1.0).abs() < 1e-6);
        assert!((cl.depop_value(1) - 7.0).abs() < 1e-6);
    }

    #[test]
    fn depop_for_mix_buffers_bleeds_residual_into_buffer() {
        let mut cl = CommandList::new(2, 4);
        // Seed a positive residual of 100 into buffer 0 via the prepare step.
        let mut last_samples = [100.0f32];
        cl.prepare_depop(0, &mut last_samples);
        cl.run(&[Command::DepopForMixBuffers {
            mix_buffer_offset: 0,
            mix_buffer_count: 1,
            sample_rate: 48_000,
        }]);
        // decay = 0.962189, truncated toward zero each step:
        // trunc(96.2189)=96, trunc(92.370)=92, trunc(88.521)=88, trunc(84.673)=84.
        let approx = |a: f32, b: f32| assert!((a - b).abs() < 1e-3, "{a} != {b}");
        approx(cl.buffer(0)[0], 96.0);
        approx(cl.buffer(0)[1], 92.0);
        approx(cl.buffer(0)[2], 88.0);
        approx(cl.buffer(0)[3], 84.0);
        // The residual carried to the next frame is the final decayed value.
        approx(cl.depop_value(0), 84.0);
    }

    #[test]
    fn depop_residual_decays_to_exactly_zero() {
        for (sample_rate, amplitude) in [(48_000, 32_767.0f32), (32_000, -32_768.0)] {
            let mut cl = CommandList::new(1, 240);
            cl.prepare_depop(0, &mut [amplitude]);
            for _ in 0..2 {
                cl.buffer_mut(0).fill(0.0);
                cl.run(&[Command::DepopForMixBuffers {
                    mix_buffer_offset: 0,
                    mix_buffer_count: 1,
                    sample_rate,
                }]);
            }
            assert_eq!(cl.depop_value(0), 0.0, "{sample_rate} Hz");
            assert_eq!(cl.buffer(0)[239], 0.0, "{sample_rate} Hz");
        }
    }

    #[test]
    fn depop_for_mix_buffers_negative_residual_subtracts() {
        let mut cl = CommandList::new(2, 4);
        let mut last_samples = [-100.0f32];
        cl.prepare_depop(0, &mut last_samples);
        cl.run(&[Command::DepopForMixBuffers {
            mix_buffer_offset: 0,
            mix_buffer_count: 1,
            sample_rate: 48_000,
        }]);
        // Mirror image of the positive case: the tail subtracts.
        let approx = |a: f32, b: f32| assert!((a - b).abs() < 1e-3, "{a} != {b}");
        approx(cl.buffer(0)[0], -96.0);
        approx(cl.buffer(0)[3], -84.0);
        approx(cl.depop_value(0), -84.0);
        // A zero residual is a no-op and does not panic on an out-of-range count.
        cl.run(&[Command::DepopForMixBuffers {
            mix_buffer_offset: 1,
            mix_buffer_count: 99,
            sample_rate: 32_000,
        }]);
        assert!(cl.buffer(1).iter().all(|&s| s == 0.0));
    }
}
