// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Sample-rate conversion for voice playback. Mirrors C#
//! `Renderer/Dsp/ResamplerHelper`:
//! - `Low` (`resample_low_quality`): linear interpolation / zero-lag fast path.
//! - `Default` (`resample_default_quality`): 4-point windowed-sinc polyphase
//!   interpolation (matching Switch's 4-tap `ResamplerHelper.ResampleDefault`).
//! - `High` (`resample_high_quality`): 8-point windowed-sinc polyphase
//!   interpolation (matching Switch's 8-tap `ResamplerHelper.ResampleHigh`).
//!
//! The renderer's mix buffers hold sample values as `f32` (the `i16` value
//! carried as a float, not normalized), so the resampler reads `i16` source
//! samples and writes value-preserving `f32`.
//!
//! The windowed-sinc kernels are tabulated once per process: evaluating them per
//! tap costs three libm trig calls, which at 200 frames/s across a few dozen
//! voices is enough to saturate a CPU core.

use core::f64::consts::PI;
use std::sync::OnceLock;

use super::math::{madd, split_position};

/// Tabulated sub-sample phases per source sample. Weights are linearly
/// interpolated between neighbouring phases, so the kernel tracks the analytic
/// windowed sinc to about `1e-5`.
const PHASE_COUNT: usize = 256;
/// `PHASE_COUNT` as `f32` (kept in step with the constant above).
const PHASE_COUNT_F: f32 = 256.0;
/// Rows per table: every phase plus the closing `frac == 1.0` row, so
/// interpolating from any phase never needs a wrap.
const PHASE_ROWS: usize = PHASE_COUNT + 1;
/// Tabulated low-pass cutoffs for downsampling (`ratio > 1.0`). The filter for a
/// given ratio is interpolated between the two neighbouring bands, so a pitch
/// sweep changes its cutoff smoothly.
const CUTOFF_BANDS: u16 = 32;
/// Lowest tabulated cutoff (reached at `ratio ~ 6.1` and held beyond it).
const CUTOFF_MIN: f32 = 0.15;
/// Highest downsampling cutoff (approached as `ratio` falls to `1.0`).
const CUTOFF_MAX: f32 = 0.92;

/// One polyphase filter: `TAPS` weights for each tabulated phase.
type PhaseTable<const TAPS: usize> = [[f32; TAPS]; PHASE_ROWS];

/// Every kernel for one tap count: the full-band filter used for
/// `ratio <= 1.0`, and one low-pass filter per downsampling cutoff band.
struct KernelBank<const TAPS: usize> {
    full_band: PhaseTable<TAPS>,
    low_pass: Vec<PhaseTable<TAPS>>,
}

impl<const TAPS: usize> KernelBank<TAPS> {
    fn new() -> Self {
        Self {
            full_band: phase_table(1.0),
            low_pass: (0..CUTOFF_BANDS)
                .map(|band| phase_table(band_cutoff(band)))
                .collect(),
        }
    }

    /// The two cutoff bands around the ideal `0.92 / ratio`, and how far the
    /// cutoff lies from the first towards the second.
    fn low_pass_bands(&self, ratio: f32) -> (&PhaseTable<TAPS>, &PhaseTable<TAPS>, f32) {
        let cutoff = (CUTOFF_MAX / ratio).clamp(CUTOFF_MIN, CUTOFF_MAX);
        let position =
            (cutoff - CUTOFF_MIN) / (CUTOFF_MAX - CUTOFF_MIN) * f32::from(CUTOFF_BANDS - 1);
        let last = self.low_pass.len() - 1;
        let (band, blend) = split_position(position);
        let band = band.min(last);
        (
            &self.low_pass[band],
            &self.low_pass[(band + 1).min(last)],
            blend,
        )
    }
}

/// The low-pass cutoff tabulated for downsampling `band`.
fn band_cutoff(band: u16) -> f64 {
    let position = f64::from(band) / f64::from(CUTOFF_BANDS - 1);
    f64::from(CUTOFF_MAX - CUTOFF_MIN).mul_add(position, f64::from(CUTOFF_MIN))
}

/// The Blackman-windowed sinc weights at sub-sample offset `frac`, normalized to
/// unity DC gain.
fn kernel_row<const TAPS: usize>(frac: f64, cutoff: f64) -> [f32; TAPS] {
    let half = f64::from(u8::try_from(TAPS / 2).unwrap_or(2));
    let mut weights = [0.0f64; TAPS];
    // Tap positions run from `-(half - 1)` to `half` around the source sample.
    let mut offset = 1.0 - half;
    for weight in &mut weights {
        let x = offset - frac;
        let sinc = if x.abs() < 1.0e-9 {
            1.0
        } else {
            let px = PI * cutoff * x;
            px.sin() / px
        };
        // Blackman window over `[-half, +half]`.
        let u = (x + half) / (2.0 * half);
        let window = if (0.0..=1.0).contains(&u) {
            0.08f64.mul_add(
                (4.0 * PI * u).cos(),
                0.5f64.mul_add(-(2.0 * PI * u).cos(), 0.42),
            )
        } else {
            0.0
        };
        *weight = sinc * window;
        offset += 1.0;
    }
    let sum: f64 = weights.iter().sum();
    weights.map(|weight| num_traits::cast::<f64, f32>(weight / sum).unwrap_or(0.0))
}

/// Tabulates [`kernel_row`] for every phase in `0..=PHASE_COUNT`.
fn phase_table<const TAPS: usize>(cutoff: f64) -> PhaseTable<TAPS> {
    std::array::from_fn(|phase| {
        let phase = f64::from(u16::try_from(phase).unwrap_or(0));
        kernel_row(phase / f64::from(PHASE_COUNT_F), cutoff)
    })
}

/// The 4-tap (`Default` quality) kernels.
fn default_kernels() -> &'static KernelBank<4> {
    static BANK: OnceLock<KernelBank<4>> = OnceLock::new();
    BANK.get_or_init(KernelBank::new)
}

/// The 8-tap (`High` quality) kernels.
fn high_kernels() -> &'static KernelBank<8> {
    static BANK: OnceLock<KernelBank<8>> = OnceLock::new();
    BANK.get_or_init(KernelBank::new)
}

/// Builds the polyphase tables now, so the first resampled voice does not pay
/// for them inside a 5 ms audio frame. Idempotent.
pub fn prepare_polyphase_tables() {
    default_kernels();
    high_kernels();
}

/// Walks the source position of successive output samples: a whole source index
/// plus the sub-sample fraction carried across calls.
///
/// Each step is `(fraction + ratio)` split into its whole and fractional parts.
/// Every position depends on the previous one, so the latency of a step bounds
/// the whole walk. Splitting by comparing against the two whole values a sum can
/// reach takes roughly half as long as a float -> int -> float round trip.
struct PositionStepper {
    index: usize,
    fraction: f32,
    ratio: f32,
    /// `ratio.trunc()`, the smaller whole step.
    whole: f32,
    /// `whole` as a count of source samples.
    whole_steps: usize,
}

impl PositionStepper {
    fn new(index: usize, fraction: f32, ratio: f32) -> Self {
        let (whole_steps, rest) = split_position(ratio);
        Self {
            index,
            fraction,
            ratio,
            whole: ratio - rest,
            whole_steps,
        }
    }
}

impl Iterator for PositionStepper {
    type Item = (usize, f32);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let current = (self.index, self.fraction);
        let position = self.fraction + self.ratio;
        let above_low = position - self.whole;
        let above_high = position - (self.whole + 1.0);
        let carry = above_high >= 0.0;
        self.fraction = if carry { above_high } else { above_low };
        self.index += self.whole_steps + usize::from(carry);
        if !(0.0..1.0).contains(&self.fraction) {
            // The sum itself rounded up to the next whole sample (or the ratio
            // is degenerate): split it the general way.
            let (steps, rest) = split_position(position);
            self.index = current.0 + steps;
            self.fraction = rest;
        }
        Some(current)
    }
}

/// Advances a resampler position by `count` output samples without producing any.
///
/// Returns the source samples consumed and the resulting sub-sample fraction,
/// exactly as the resamplers below would leave them.
#[must_use]
pub fn advance_resampler(fraction: f32, ratio: f32, count: usize) -> (usize, f32) {
    let mut stepper = PositionStepper::new(0, fraction, ratio);
    stepper.by_ref().take(count).for_each(drop);
    (stepper.index, stepper.fraction)
}

/// The source positions of one output frame, computed once and shared by every
/// channel of a voice.
///
/// Each position depends on the previous one, so walking them is a serial chain;
/// tabulating it up front leaves the per-channel filter loops free of
/// loop-carried dependencies. The allocation is reused from frame to frame.
#[derive(Debug, Clone, Default)]
pub struct ResamplePlan {
    positions: Vec<(usize, f32)>,
    start_fraction: f32,
    end_fraction: f32,
    ratio: f32,
    consumed: usize,
}

impl ResamplePlan {
    /// Plans `count` output samples at `ratio` from sub-sample offset `fraction`.
    pub fn prepare(&mut self, fraction: f32, ratio: f32, count: usize) {
        let mut stepper = PositionStepper::new(0, fraction, ratio);
        self.positions.resize(count, (0, 0.0));
        for (slot, position) in self.positions.iter_mut().zip(stepper.by_ref()) {
            *slot = position;
        }
        self.start_fraction = fraction;
        self.end_fraction = stepper.fraction;
        self.ratio = ratio;
        self.consumed = stepper.index;
    }

    /// Whether this plan already describes `count` samples at `ratio` from
    /// `fraction`, so [`prepare`](Self::prepare) can be skipped.
    #[must_use]
    pub fn describes(&self, fraction: f32, ratio: f32, count: usize) -> bool {
        self.positions.len() == count
            && self.start_fraction.to_bits() == fraction.to_bits()
            && self.ratio.to_bits() == ratio.to_bits()
    }

    /// Source samples the frame consumes.
    #[must_use]
    pub const fn consumed(&self) -> usize {
        self.consumed
    }

    /// The sub-sample offset to resume from on the next frame.
    #[must_use]
    pub const fn end_fraction(&self) -> f32 {
        self.end_fraction
    }

    /// Fills `output` by 2-point linear interpolation; source sample 0 of the
    /// frame is `input[start_offset]`.
    pub fn resample_linear(&self, output: &mut [f32], input: &[i16], start_offset: usize) {
        linear_filter(output, &input[start_offset.min(input.len())..], self.iter());
    }

    /// Fills `output` with the windowed-sinc filter `taps` selects (see
    /// [`resample_polyphase_with_offset`]); source sample 0 of the frame is
    /// `input[start_offset]`, and earlier samples serve as filter history.
    pub fn resample_polyphase(
        &self,
        output: &mut [f32],
        input: &[i16],
        start_offset: usize,
        taps: usize,
    ) {
        let positions = self
            .iter()
            .map(|(index, fraction)| (index + start_offset, fraction));
        polyphase_filter(output, input, self.ratio, positions, taps);
    }

    fn iter(&self) -> impl Iterator<Item = (usize, f32)> + '_ {
        self.positions.iter().copied()
    }
}

/// The 2-point linear interpolation loop over `positions`.
#[inline]
fn linear_filter(output: &mut [f32], input: &[i16], positions: impl Iterator<Item = (usize, f32)>) {
    for (slot, (index, fraction)) in output.iter_mut().zip(positions) {
        let s0 = f32::from(input.get(index).copied().unwrap_or(0));
        let s1 = f32::from(input.get(index + 1).copied().unwrap_or(0));
        *slot = madd(s1 - s0, fraction.clamp(0.0, 1.0), s0);
    }
}

/// The kernel weights at sub-sample offset `frac` (in `[0, 1]`), interpolated
/// between the two neighbouring tabulated phases.
#[inline]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn interpolated_weights<const TAPS: usize>(table: &PhaseTable<TAPS>, frac: f32) -> [f32; TAPS] {
    let position = frac * PHASE_COUNT_F;
    // `frac == 1.0` blends fully into the closing row, which has no successor.
    let phase = (position as i32 as usize).min(PHASE_COUNT - 1);
    let blend = position - phase as f32;
    lerp(&table[phase], &table[phase + 1], blend)
}

/// Interpolates from `low` to `high`, tap by tap.
#[inline]
fn lerp<const TAPS: usize>(low: &[f32; TAPS], high: &[f32; TAPS], blend: f32) -> [f32; TAPS] {
    std::array::from_fn(|tap| madd(blend, high[tap] - low[tap], low[tap]))
}

/// Gathers the `TAPS` source samples around `index`, holding the first/last
/// sample where the kernel overhangs the ends of `input`.
#[cold]
fn clamped_window<const TAPS: usize>(input: &[i16], index: usize) -> [i16; TAPS] {
    let last = input.len().saturating_sub(1);
    std::array::from_fn(|tap| {
        let position = (index + tap).saturating_sub(TAPS / 2 - 1).min(last);
        input.get(position).copied().unwrap_or(0)
    })
}

/// The dot product of a source window and its kernel weights.
#[inline]
fn dot<const TAPS: usize>(samples: &[i16; TAPS], weights: &[f32; TAPS]) -> f32 {
    let mut products = [0.0f32; TAPS];
    for ((product, &sample), &weight) in products.iter_mut().zip(samples).zip(weights) {
        *product = f32::from(sample) * weight;
    }
    // Fold the upper half onto the lower one, so the first additions vectorise.
    let (front, back) = products.split_at(TAPS / 2);
    front.iter().zip(back).map(|(a, b)| a + b).sum()
}

/// The windowed-sinc loop for one tap count; `weights` yields the kernel at a
/// sub-sample offset.
#[inline]
fn sinc_filter<const TAPS: usize>(
    output: &mut [f32],
    input: &[i16],
    positions: impl Iterator<Item = (usize, f32)>,
    weights: impl Fn(f32) -> [f32; TAPS],
) {
    for (slot, (index, fraction)) in output.iter_mut().zip(positions) {
        let weights = weights(fraction.clamp(0.0, 1.0));
        // One bounds check selects the whole window; the dot product then has a
        // fixed length and compiles to straight SIMD.
        let window = index
            .checked_sub(TAPS / 2 - 1)
            .and_then(|start| input.get(start..))
            .and_then(<[i16]>::first_chunk::<TAPS>);
        *slot = window.map_or_else(
            || dot(&clamped_window(input, index), &weights),
            |samples| dot(samples, &weights),
        );
    }
}

/// Runs the filter `bank` provides for `ratio` over `positions`.
#[inline]
fn bank_filter<const TAPS: usize>(
    output: &mut [f32],
    input: &[i16],
    ratio: f32,
    positions: impl Iterator<Item = (usize, f32)>,
    bank: &KernelBank<TAPS>,
) {
    if ratio > 1.0 {
        let (low, high, blend) = bank.low_pass_bands(ratio);
        sinc_filter(output, input, positions, |fraction| {
            let low = interpolated_weights(low, fraction);
            let high = interpolated_weights(high, fraction);
            lerp(&low, &high, blend)
        });
    } else {
        sinc_filter(output, input, positions, |fraction| {
            interpolated_weights(&bank.full_band, fraction)
        });
    }
}

/// Runs the windowed-sinc filter that `taps` and `ratio` select over `positions`.
fn polyphase_filter(
    output: &mut [f32],
    input: &[i16],
    ratio: f32,
    positions: impl Iterator<Item = (usize, f32)>,
    taps: usize,
) {
    if taps <= 4 {
        bank_filter(output, input, ratio, positions, default_kernels());
    } else {
        bank_filter(output, input, ratio, positions, high_kernels());
    }
}

/// Resamples `input` (`i16` source samples) into `output` at `ratio` starting
/// at `start_offset` using fast 2-point linear interpolation.
pub fn resample_low_quality_with_offset(
    output: &mut [f32],
    input: &[i16],
    start_offset: usize,
    ratio: f32,
    fraction: &mut f32,
) -> usize {
    let mut stepper = PositionStepper::new(start_offset, *fraction, ratio);
    linear_filter(output, input, stepper.by_ref());
    *fraction = stepper.fraction;
    stepper.index.saturating_sub(start_offset)
}

/// Resamples `input` (`i16` source samples) into `output` at `ratio` using
/// fast 2-point linear interpolation (`SampleRateConversionQuality::Low`).
///
/// `ratio = source_rate / target_rate`; `fraction` is the sub-sample position
/// carried across calls for drift-free continuity. One output sample is produced
/// per `output` slot. Returns the number of `input` samples consumed.
pub fn resample_low_quality(
    output: &mut [f32],
    input: &[i16],
    ratio: f32,
    fraction: &mut f32,
) -> usize {
    resample_low_quality_with_offset(output, input, 0, ratio, fraction)
}

/// Resamples `input` starting at `start_offset` with a windowed-sinc filter.
///
/// `taps` selects the kernel: up to 4 is the `Default` 4-tap filter, anything
/// longer the `High` 8-tap one. Allowing `start_offset` lookbehind samples from
/// the preceding 5 ms frame prevents polyphase taps from clamping across frame
/// boundaries.
pub fn resample_polyphase_with_offset(
    output: &mut [f32],
    input: &[i16],
    start_offset: usize,
    ratio: f32,
    fraction: &mut f32,
    taps: usize,
) -> usize {
    // At unity ratio on a whole-sample phase every kernel is a unit impulse.
    if ratio.to_bits() == 1.0f32.to_bits() && *fraction == 0.0 {
        let source = input.get(start_offset..).unwrap_or(&[]);
        if let Some(source) = source.get(..output.len()) {
            for (slot, &sample) in output.iter_mut().zip(source) {
                *slot = f32::from(sample);
            }
            return output.len();
        }
    }
    let mut stepper = PositionStepper::new(start_offset, *fraction, ratio);
    polyphase_filter(output, input, ratio, stepper.by_ref(), taps);
    *fraction = stepper.fraction;
    stepper.index.saturating_sub(start_offset)
}

/// Resamples `input` into `output` using an `N`-tap Blackman-windowed sinc
/// polyphase filter (`taps = 4` for `Default`, `taps = 8` for `High`).
///
/// Lowers the cutoff to `0.92 / ratio` (floored at `0.15`) when downsampling (`ratio > 1.0`) to suppress high-frequency aliasing while
/// preserving DC unity gain and exact sample consumption.
pub fn resample_polyphase(
    output: &mut [f32],
    input: &[i16],
    ratio: f32,
    fraction: &mut f32,
    taps: usize,
) -> usize {
    resample_polyphase_with_offset(output, input, 0, ratio, fraction, taps)
}

/// 4-point windowed-sinc resampling (`SampleRateConversionQuality::Default`).
pub fn resample_default_quality(
    output: &mut [f32],
    input: &[i16],
    ratio: f32,
    fraction: &mut f32,
) -> usize {
    resample_polyphase(output, input, ratio, fraction, 4)
}

/// 8-point windowed-sinc resampling (`SampleRateConversionQuality::High`).
pub fn resample_high_quality(
    output: &mut [f32],
    input: &[i16],
    ratio: f32,
    fraction: &mut f32,
) -> usize {
    resample_polyphase(output, input, ratio, fraction, 8)
}

#[cfg(test)]
mod tests {
    use super::{
        CUTOFF_BANDS, CUTOFF_MAX, KernelBank, PHASE_COUNT, ResamplePlan, advance_resampler,
        band_cutoff, default_kernels, high_kernels, interpolated_weights, lerp,
        resample_default_quality, resample_high_quality, resample_low_quality,
        resample_polyphase_with_offset,
    };

    /// The direct per-tap evaluation the tables replace: normalized
    /// Blackman-windowed sinc weights at `frac`, computed in `f32`.
    fn reference_weights<const TAPS: usize>(frac: f32, cutoff: f32) -> [f32; TAPS] {
        use core::f32::consts::PI;
        let half = f32::from(u8::try_from(TAPS / 2).unwrap());
        let raw: [f32; TAPS] = std::array::from_fn(|tap| {
            let x = f32::from(u8::try_from(tap).unwrap()) - (half - 1.0) - frac;
            let sinc = if x.abs() < 1.0e-5 {
                1.0
            } else {
                let px = PI * cutoff * x;
                px.sin() / px
            };
            let u = (x + half) / (2.0 * half);
            let window = if (0.0..=1.0).contains(&u) {
                0.08f32.mul_add(
                    (4.0 * PI * u).cos(),
                    0.5f32.mul_add(-(2.0 * PI * u).cos(), 0.42),
                )
            } else {
                0.0
            };
            sinc * window
        });
        let sum: f32 = raw.iter().sum();
        raw.map(|w| w / sum)
    }

    /// The low-pass cutoff the renderer specifies for `ratio`.
    fn ideal_cutoff(ratio: f32) -> f32 {
        if ratio > 1.0 {
            (0.92 / ratio).clamp(0.15, 1.0)
        } else {
            1.0
        }
    }

    /// Sub-sample offsets that fall on, between, and at the ends of the phases.
    fn probe_fractions() -> impl Iterator<Item = f32> {
        (0u16..=2000)
            .map(|i| f32::from(i) / 2000.0)
            .chain([0.999_999_9, f32::EPSILON])
    }

    /// Largest per-tap deviation of `bank` at `ratio` from the reference kernel.
    fn worst_weight_error<const TAPS: usize>(bank: &KernelBank<TAPS>, ratio: f32) -> f32 {
        let mut worst = 0.0f32;
        for frac in probe_fractions() {
            let got = if ratio > 1.0 {
                let (low, high, blend) = bank.low_pass_bands(ratio);
                lerp(
                    &interpolated_weights(low, frac),
                    &interpolated_weights(high, frac),
                    blend,
                )
            } else {
                interpolated_weights(&bank.full_band, frac)
            };
            let want = reference_weights::<TAPS>(frac, ideal_cutoff(ratio));
            for (g, w) in got.iter().zip(&want) {
                assert!(g.is_finite());
                worst = worst.max((g - w).abs());
            }
            let sum: f32 = got.iter().sum();
            assert!((sum - 1.0).abs() < 5.0e-7, "sum {sum} at frac {frac}");
        }
        worst
    }

    #[test]
    fn full_band_kernels_match_the_analytic_filter() {
        for ratio in [0.1f32, 0.5, 2.0 / 3.0, 0.918_75, 1.0] {
            let e4 = worst_weight_error(default_kernels(), ratio);
            let e8 = worst_weight_error(high_kernels(), ratio);
            assert!(e4 < 2.0e-5, "4-tap error {e4} at ratio {ratio}");
            assert!(e8 < 2.0e-5, "8-tap error {e8} at ratio {ratio}");
        }
    }

    #[test]
    fn low_pass_kernels_match_the_analytic_filter() {
        // On, between, and beyond the tabulated cutoffs.
        let on_band = num_traits::cast::<f64, f32>(band_cutoff(17)).unwrap();
        for ratio in [
            1.000_001f32,
            1.088_435,
            CUTOFF_MAX / on_band,
            1.5,
            2.0,
            3.0,
            4.7,
            6.2,
            40.0,
            f32::MAX,
        ] {
            let e4 = worst_weight_error(default_kernels(), ratio);
            let e8 = worst_weight_error(high_kernels(), ratio);
            assert!(e4 < 2.0e-4, "4-tap error {e4} at ratio {ratio}");
            assert!(e8 < 4.0e-4, "8-tap error {e8} at ratio {ratio}");
        }
        assert_eq!(default_kernels().low_pass.len(), usize::from(CUTOFF_BANDS));
    }

    #[test]
    fn every_tabulated_row_has_unity_dc_gain() {
        fn check<const TAPS: usize>(bank: &KernelBank<TAPS>) {
            for table in bank.low_pass.iter().chain([&bank.full_band]) {
                assert_eq!(table.len(), PHASE_COUNT + 1);
                for row in table {
                    let sum: f32 = row.iter().sum();
                    assert!((sum - 1.0).abs() < 5.0e-7, "row sums to {sum}");
                }
            }
        }
        check(default_kernels());
        check(high_kernels());
    }

    /// Resampling full-scale audio reproduces the direct evaluation to within a
    /// fraction of one PCM16 step, through in-bounds and edge-clamped windows.
    #[test]
    fn resampled_audio_matches_direct_evaluation() {
        fn reference<const TAPS: usize>(input: &[i16], index: usize, frac: f32) -> f32 {
            reference_weights::<TAPS>(frac, 1.0)
                .iter()
                .enumerate()
                .map(|(tap, w)| {
                    let at = (index + tap).saturating_sub(TAPS / 2 - 1);
                    f32::from(input[at.min(input.len() - 1)]) * w
                })
                .sum()
        }
        let mut noise = 0x1234_5678u32;
        let input: Vec<i16> = (0..256)
            .map(|_| {
                noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                i16::from_le_bytes([noise.to_le_bytes()[2], noise.to_le_bytes()[3]])
            })
            .collect();
        for ratio in [0.25f32, 0.666_7, 0.918_75, 0.999] {
            let mut out4 = [0.0f32; 280];
            let mut out8 = [0.0f32; 280];
            let (mut f4, mut f8) = (0.3f32, 0.3f32);
            resample_polyphase_with_offset(&mut out4, &input, 0, ratio, &mut f4, 4);
            resample_polyphase_with_offset(&mut out8, &input, 0, ratio, &mut f8, 8);
            let (mut index, mut frac) = (0usize, 0.3f32);
            for (a, b) in out4.iter().zip(&out8) {
                assert!((a - reference::<4>(&input, index, frac)).abs() < 0.75);
                assert!((b - reference::<8>(&input, index, frac)).abs() < 0.75);
                let (step, rest) = advance_resampler(frac, ratio, 1);
                index += step;
                frac = rest;
            }
            assert_eq!(f4.to_bits(), frac.to_bits());
        }
    }

    #[test]
    fn unity_ratio_on_a_whole_phase_is_bit_exact() {
        let input: Vec<i16> = (0..64).map(|i: i16| i * 500 - 16_000).collect();
        for taps in [4, 8] {
            let mut out = [0.0f32; 32];
            let mut fraction = 0.0;
            let used =
                resample_polyphase_with_offset(&mut out, &input, 4, 1.0, &mut fraction, taps);
            assert_eq!(used, 32);
            assert_eq!(fraction, 0.0);
            for (o, &i) in out.iter().zip(&input[4..]) {
                assert_eq!(*o, f32::from(i));
            }
        }
    }

    #[test]
    fn plan_matches_the_streaming_resamplers() {
        let input: Vec<i16> = (0..2000i32)
            .map(|i| i16::try_from((i * 7919) % 60_000 - 30_000).unwrap())
            .collect();
        for ratio in [0.31f32, 0.918_75, 1.0, 1.37, 2.0, 5.5] {
            let fraction = 0.625f32;
            let mut plan = ResamplePlan::default();
            plan.prepare(fraction, ratio, 240);
            assert!(plan.describes(fraction, ratio, 240));
            assert!(!plan.describes(fraction, ratio, 160));
            assert!(!plan.describes(0.5, ratio, 240));
            assert_eq!(
                (plan.consumed(), plan.end_fraction()),
                advance_resampler(fraction, ratio, 240)
            );
            for taps in [2, 4, 8] {
                let mut planned = [0.0f32; 240];
                let mut streamed = [0.0f32; 240];
                let mut f = fraction;
                let used = if taps == 2 {
                    plan.resample_linear(&mut planned, &input, 4);
                    super::resample_low_quality_with_offset(&mut streamed, &input, 4, ratio, &mut f)
                } else {
                    plan.resample_polyphase(&mut planned, &input, 4, taps);
                    resample_polyphase_with_offset(&mut streamed, &input, 4, ratio, &mut f, taps)
                };
                assert_eq!(planned, streamed, "taps {taps} ratio {ratio}");
                assert_eq!(used, plan.consumed());
                assert_eq!(f.to_bits(), plan.end_fraction().to_bits());
            }
        }
    }

    #[test]
    fn empty_input_resamples_to_silence() {
        for taps in [4, 8] {
            let mut out = [1.0f32; 8];
            resample_polyphase_with_offset(&mut out, &[], 0, 0.5, &mut 0.0, taps);
            assert_eq!(out, [0.0; 8]);
        }
    }

    fn approx(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-4, "{x} != {y}");
        }
    }

    #[test]
    fn unit_ratio_passes_samples_through() {
        let input = [10i16, 20, 30, 40];
        let mut output = [0.0f32; 4];
        let mut fraction = 0.0;
        let consumed = resample_low_quality(&mut output, &input, 1.0, &mut fraction);
        approx(&output, &[10.0, 20.0, 30.0, 40.0]);
        assert_eq!(consumed, 4);
    }

    #[test]
    fn downsample_by_two_skips_every_other_sample() {
        let input = [1i16, 2, 3, 4, 5, 6, 7, 8];
        let mut output = [0.0f32; 4];
        let mut fraction = 0.0;
        let consumed = resample_low_quality(&mut output, &input, 2.0, &mut fraction);
        assert_eq!(consumed, 8);
        approx(&output, &[1.0, 3.0, 5.0, 7.0]);
    }

    #[test]
    fn upsample_interpolates_smoothly() {
        let input = [100i16, 200, 300, 400];
        let mut output = [0.0f32; 6];
        let mut fraction = 0.0;
        resample_low_quality(&mut output, &input, 0.5, &mut fraction);
        assert!(output.iter().all(|&s| (100.0..=400.0).contains(&s)));
        assert!((output[0] - 100.0).abs() < 1e-4);
        assert!((output[1] - 150.0).abs() < 1e-4);
    }

    #[test]
    fn polyphase_preserves_dc_and_matches_sample_consumption() {
        let dc = [1234i16; 32];
        let mut out4 = [0.0f32; 12];
        let mut out8 = [0.0f32; 12];
        let mut f4 = 0.0;
        let mut f8 = 0.0;
        let c4 = resample_default_quality(&mut out4, &dc, 1.5, &mut f4);
        let c8 = resample_high_quality(&mut out8, &dc, 1.5, &mut f8);
        assert_eq!(c4, 18);
        assert_eq!(c8, 18);
        for (&a, &b) in out4.iter().zip(&out8) {
            assert!((a - 1234.0).abs() < 1e-2, "4-tap DC drift: {a}");
            assert!((b - 1234.0).abs() < 1e-2, "8-tap DC drift: {b}");
        }
    }

    #[test]
    fn fraction_carries_across_calls() {
        let input: Vec<i16> = (0..16).collect();
        let mut frac_split = 0.0;
        let mut out_a = [0.0f32; 4];
        let consumed_a = resample_low_quality(&mut out_a, &input, 1.5, &mut frac_split);
        let mut out_b = [0.0f32; 4];
        let consumed_b =
            resample_low_quality(&mut out_b, &input[consumed_a..], 1.5, &mut frac_split);

        let mut frac_whole = 0.0;
        let mut out_whole = [0.0f32; 8];
        resample_low_quality(&mut out_whole, &input, 1.5, &mut frac_whole);

        let combined: Vec<f32> = out_a.iter().chain(&out_b).copied().collect();
        approx(&combined, &out_whole);
        assert!(consumed_b > 0);
    }
}
