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

use super::dsp::{BiquadFilter, BiquadState};

/// `MultiplyRoundUp`: `round_half_to_even(a * b)`. Mirrors C#
/// `FloatingPointHelper.MultiplyRoundUp` (the scalar reference path,
/// `MathF.Round`).
///
/// C# `FloatingPointHelper.MultiplyRoundDown` is `MathF.Round(a * b, 0)`, which
/// is the *same* round-half-to-even operation, so the depop decay path reuses
/// this helper too.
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
fn process_depop_mix(buffer: &mut [f32], depop_value: f32, decay: f32) -> f32 {
    if depop_value < 0.0 {
        let mut value = -depop_value;
        for sample in buffer.iter_mut() {
            // C# MultiplyRoundDown == round-half-to-even (see multiply_round_up).
            value = multiply_round_up(decay, value);
            *sample -= value;
        }
        -value
    } else {
        let mut value = depop_value;
        for sample in buffer.iter_mut() {
            value = multiply_round_up(decay, value);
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

    fn run_one(&mut self, command: Command) {
        match command {
            Command::ClearMixBuffer { index } => self.buffer_mut(index).fill(0.0),
            Command::CopyMixBuffer { input, output } => {
                let source = self.buffer(input).to_vec();
                self.buffer_mut(output).copy_from_slice(&source);
            }
            Command::Mix {
                input,
                output,
                volume,
            } => {
                let source = self.buffer(input).to_vec();
                for (o, &s) in self.buffer_mut(output).iter_mut().zip(&source) {
                    *o += multiply_round_up(s, volume);
                }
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
                let source = self.buffer(input).to_vec();
                for (o, &s) in self.buffer_mut(output).iter_mut().zip(&source) {
                    *o = multiply_round_up(s, volume);
                }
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
                let source = self.buffer(input).to_vec();
                let range = self.range(output);
                filter.process(
                    &mut self.biquad_states[state_index],
                    &source,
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
        let channels: Vec<Vec<f32>> = inputs.iter().map(|&i| self.buffer(i).to_vec()).collect();
        let [front, centre, lfe, back] = coefficients;
        // FL=0, FR=1, FC=2, LFE=3, BL=4, BR=5.
        let mix = |b: f32, l: f32, c: f32, f: f32| {
            back.mul_add(b, lfe.mul_add(l, centre.mul_add(c, front * f)))
                .round_ties_even()
        };

        let mut left = vec![0.0f32; self.sample_count];
        let mut right = vec![0.0f32; self.sample_count];
        for (i, (l, r)) in left.iter_mut().zip(right.iter_mut()).enumerate() {
            *l = mix(
                channels[4][i],
                channels[3][i],
                channels[2][i],
                channels[0][i],
            );
            *r = mix(
                channels[5][i],
                channels[3][i],
                channels[2][i],
                channels[1][i],
            );
        }
        self.buffer_mut(outputs[0]).copy_from_slice(&left);
        self.buffer_mut(outputs[1]).copy_from_slice(&right);
        for &output in &outputs[2..6] {
            self.buffer_mut(output).fill(0.0);
        }
    }

    /// Shared body of `MixRamp` (accumulate) and `VolumeRamp` (replace).
    fn ramp(&mut self, input: usize, output: usize, volume0: f32, volume1: f32, mix: bool) {
        let source = self.buffer(input).to_vec();
        // Audio frames are short (<= a few hundred samples), so the count is
        // exactly representable as f32 via u16.
        let count = f32::from(u16::try_from(self.sample_count).unwrap_or(1));
        let step = (volume1 - volume0) / count;
        let mut volume = volume0;
        for (o, &s) in self.buffer_mut(output).iter_mut().zip(&source) {
            let value = multiply_round_up(s, volume);
            if mix {
                *o += value;
            } else {
                *o = value;
            }
            volume += step;
        }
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
        // decay = 0.962189, round-half-to-even each step:
        // round(96.2189)=96, round(92.370)=92, round(88.521)=89, round(85.635)=86.
        let approx = |a: f32, b: f32| assert!((a - b).abs() < 1e-3, "{a} != {b}");
        approx(cl.buffer(0)[0], 96.0);
        approx(cl.buffer(0)[1], 92.0);
        approx(cl.buffer(0)[2], 89.0);
        approx(cl.buffer(0)[3], 86.0);
        // The residual carried to the next frame is the final decayed value.
        approx(cl.depop_value(0), 86.0);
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
        approx(cl.buffer(0)[3], -86.0);
        approx(cl.depop_value(0), -86.0);
        // A zero residual is a no-op and does not panic on an out-of-range count.
        cl.run(&[Command::DepopForMixBuffers {
            mix_buffer_offset: 1,
            mix_buffer_count: 99,
            sample_rate: 32_000,
        }]);
        assert!(cl.buffer(1).iter().all(|&s| s == 0.0));
    }
}
