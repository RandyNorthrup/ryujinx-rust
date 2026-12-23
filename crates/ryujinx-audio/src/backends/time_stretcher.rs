// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Pure-Rust adaptive WSOLA (Waveform Similarity Overlap-Add) audio
//! time-stretcher and rate converter.
//!
//! Eliminates audio crackling/pops during frame-rate dips (<100% speed),
//! keeps audio pitch-accurate and synchronized during Turbo Mode (>100% speed),
//! handles guest/host sample-rate mismatches (e.g. 48 kHz -> 44.1 kHz), and
//! caps maximum audio latency so cutscenes never drift behind video.

#![deny(unsafe_code)]

use std::collections::VecDeque;

/// Target buffered latency in milliseconds (healthy operating point).
const TARGET_LATENCY_MS: f32 = 40.0;
/// Lower bound of the unity-speed deadband (ms): kept comfortably above a full
/// WSOLA synthesis window (`2 * WSOLA_HOP_MS = 12 ms`) so slow-down stretching
/// activates while ample frames remain for seamless overlap-add.
const DEADBAND_LOW_MS: f32 = 24.0;
/// Upper bound of the unity-speed deadband (ms).
const DEADBAND_HIGH_MS: f32 = 85.0;
/// Maximum retained input backlog (ms); excess samples beyond this are dropped
/// cleanly so audio never drifts seconds behind video.
const MAX_BACKLOG_MS: f32 = 220.0;
/// Minimum allowed playback speed multiplier (slow-down floor).
const MIN_RATIO: f32 = 0.50;
/// Maximum allowed playback speed multiplier (fast-forward / Turbo ceiling).
const MAX_RATIO: f32 = 2.00;
/// Exponential smoothing coefficient for speed ratio adjustments per callback.
const RATIO_SMOOTH_ALPHA: f32 = 0.12;
/// WSOLA synthesis hop size in milliseconds (`win = 2 * hop = 12 ms`).
const WSOLA_HOP_MS: f32 = 6.0;
/// WSOLA search half-window in milliseconds for phase-coherent overlap matching.
const WSOLA_SEARCH_MS: f32 = 4.0;

/// Real-time adaptive WSOLA audio time-stretcher with zero-pop underrun decay
/// and optional guest-to-host sample-rate adaptation.
pub struct AdaptiveTimeStretcher {
    guest_rate: u32,
    host_rate: u32,
    channels: usize,
    /// Interleaved guest `f32` input queue.
    input: VecDeque<f32>,
    /// Pre-synthesized interleaved `f32` output queue (at `guest_rate`, before
    /// any host sample-rate conversion).
    ola_out: VecDeque<f32>,
    /// Overlap-add tail from the previous synthesis window (`hop_frames * channels`).
    prev_tail: Vec<f32>,
    /// Precomputed Hann window (`2 * hop_frames` entries).
    hann: Vec<f32>,
    /// Synthesis hop length in frames.
    hop_frames: usize,
    /// WSOLA cross-correlation search tolerance in frames.
    search_frames: usize,
    /// Smoothed time-stretch ratio (`1.0` = real-time, `< 1.0` = slower, `> 1.0` = faster).
    smoothed_ratio: f32,
    /// Fractional read cursor for sample-rate conversion (`guest_rate != host_rate`).
    resample_phase: f64,
    /// Last output frame (for smooth exponential decay on genuine underrun).
    last_frame: [f32; 8],
    /// Pre-allocated linear working slice for WSOLA search (zero callback allocations).
    work_in: Vec<f32>,
    /// True while `prev_tail` holds valid overlap-add state from WSOLA mode so
    /// transitions between unity passthrough and WSOLA crossfade seamlessly.
    wsola_active: bool,
}

impl AdaptiveTimeStretcher {
    /// Creates a new time-stretcher converting `guest_rate` -> `host_rate` for
    /// `channels` interleaved channels (`1..=8`).
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn new(guest_rate: u32, host_rate: u32, channels: usize) -> Self {
        let guest_rate = guest_rate.max(8_000);
        let host_rate = host_rate.max(8_000);
        let channels = channels.clamp(1, 8);
        let hop_frames = (((guest_rate as f32) * WSOLA_HOP_MS / 1000.0).round() as usize).max(64);
        let win_frames = hop_frames * 2;
        let search_frames =
            (((guest_rate as f32) * WSOLA_SEARCH_MS / 1000.0).round() as usize).max(16);

        let mut hann = Vec::with_capacity(win_frames);
        for i in 0..win_frames {
            let phase = core::f32::consts::TAU * (i as f32) / (win_frames as f32);
            hann.push(0.5 * (1.0 - phase.cos()));
        }

        let max_buf_samples = ((guest_rate as usize) / 2) * channels;
        Self {
            guest_rate,
            host_rate,
            channels,
            input: VecDeque::with_capacity(max_buf_samples),
            ola_out: VecDeque::with_capacity(win_frames * 4 * channels),
            prev_tail: vec![0.0; hop_frames * channels],
            hann,
            hop_frames,
            search_frames,
            smoothed_ratio: 1.0,
            resample_phase: 0.0,
            last_frame: [0.0; 8],
            work_in: Vec::with_capacity((win_frames + search_frames * 3) * channels),
            wsola_active: false,
        }
    }

    /// Current smoothed time-stretch ratio (`1.0` = unity).
    #[must_use]
    pub const fn current_ratio(&self) -> f32 {
        self.smoothed_ratio
    }

    /// Number of guest frames currently queued inside the stretcher's input buffer.
    #[must_use]
    pub fn buffered_input_frames(&self) -> usize {
        self.input.len() / self.channels
    }

    /// Pushes interleaved guest `f32` samples into the stretcher.
    pub fn push_input(&mut self, samples: &[f32]) {
        self.input.extend(samples.iter().copied());
    }

    /// Discards excess backlog above `MAX_BACKLOG_MS` so audio latency never
    /// grows unboundedly during heavy Turbo / pause bursts, returning the number
    /// of guest frames dropped.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn trim_excess_backlog(&mut self) -> usize {
        let max_frames = ((self.guest_rate as f32) * MAX_BACKLOG_MS / 1000.0) as usize;
        let cur_frames = self.buffered_input_frames();
        if cur_frames <= max_frames {
            return 0;
        }
        let target_frames = ((self.guest_rate as f32) * TARGET_LATENCY_MS / 1000.0) as usize;
        let drop_frames = cur_frames.saturating_sub(target_frames);
        let drop_samples = (drop_frames * self.channels).min(self.input.len());
        self.input.drain(..drop_samples);
        drop_frames
    }

    /// Updates [`smoothed_ratio`](Self::current_ratio) from total pending guest
    /// frames (`ring_buffer_frames + internal_frames`) when `stretching_enabled`.
    #[allow(clippy::cast_precision_loss)]
    pub fn update_ratio(&mut self, total_pending_frames: usize, stretching_enabled: bool) {
        if !stretching_enabled {
            self.smoothed_ratio = 1.0;
            return;
        }
        let pending_ms = (total_pending_frames as f32) * 1000.0 / (self.guest_rate as f32);
        let desired = if (DEADBAND_LOW_MS..=DEADBAND_HIGH_MS).contains(&pending_ms) {
            1.0
        } else if pending_ms < DEADBAND_LOW_MS {
            // Smoothly slow down as buffer nears empty to prevent crackling.
            let t = (pending_ms / DEADBAND_LOW_MS).clamp(0.0, 1.0);
            (1.0 - MIN_RATIO)
                .mul_add(t, MIN_RATIO)
                .clamp(MIN_RATIO, 1.0)
        } else {
            // Smoothly speed up when Turbo Mode or catch-up fills the buffer.
            let excess = (pending_ms - TARGET_LATENCY_MS) / TARGET_LATENCY_MS;
            0.35f32.mul_add(excess, 1.0).clamp(1.0, MAX_RATIO)
        };
        self.smoothed_ratio =
            (desired - self.smoothed_ratio).mul_add(RATIO_SMOOTH_ALPHA, self.smoothed_ratio);
        if (self.smoothed_ratio - 1.0).abs() < 0.015
            && (DEADBAND_LOW_MS..=DEADBAND_HIGH_MS).contains(&pending_ms)
        {
            self.smoothed_ratio = 1.0;
        }
    }

    /// Generates `out_frames` interleaved frames into `out` (`out.len() >= out_frames * channels`),
    /// returning `(guest_frames_consumed, produced_non_silent_frames)`.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn process(&mut self, out: &mut [f32], stretching_enabled: bool) -> usize {
        let ch = self.channels;
        let out_frames = out.len() / ch;
        if out_frames == 0 {
            return 0;
        }

        let rate_match = self.guest_rate == self.host_rate;
        let unity_stretch = !stretching_enabled || (self.smoothed_ratio - 1.0).abs() < 1e-4;

        // Fast 1:1 passthrough path when rates match, ratio is unity, and WSOLA
        // has no active tail to crossfade out.
        if rate_match && unity_stretch && self.ola_out.is_empty() && !self.wsola_active {
            let avail_frames = self.input.len() / ch;
            let take_frames = out_frames.min(avail_frames);
            for frame in 0..take_frames {
                let base = frame * ch;
                for c in 0..ch {
                    let s = self.input.pop_front().unwrap_or(0.0);
                    out[base + c] = s;
                    self.last_frame[c] = s;
                }
            }
            self.fill_underrun_decay(&mut out[take_frames * ch..out_frames * ch]);
            return take_frames;
        }

        // Compute how many guest-rate frames we need in `ola_out` to produce `out_frames`.
        let rate_step = f64::from(self.guest_rate) / f64::from(self.host_rate);
        let needed_guest_frames = if rate_match {
            out_frames
        } else {
            ((out_frames as f64).mul_add(rate_step, self.resample_phase) + 4.0).ceil() as usize
        };

        let mut consumed_guest_frames = 0usize;
        if unity_stretch {
            if self.wsola_active {
                // Crossfade out of WSOLA using the stored `prev_tail` so exiting
                // time-stretch back to 1:1 never jumps phase.
                let hop = self.hop_frames;
                let avail = (self.input.len() / ch).min(hop);
                for j in 0..avail {
                    let w_in = self.hann[j];
                    let w_prev = 1.0 - w_in;
                    let tail_base = j * ch;
                    for c in 0..ch {
                        let s_in = self.input.pop_front().unwrap_or(0.0);
                        let s = s_in.mul_add(w_in, self.prev_tail[tail_base + c] * w_prev);
                        self.ola_out.push_back(s);
                    }
                }
                consumed_guest_frames += avail;
                self.wsola_active = false;
            }
            while self.ola_out.len() / ch < needed_guest_frames {
                if self.input.len() < ch {
                    break;
                }
                for _ in 0..ch {
                    if let Some(s) = self.input.pop_front() {
                        self.ola_out.push_back(s);
                    }
                }
                consumed_guest_frames += 1;
            }
        } else {
            consumed_guest_frames += self.synthesize_wsola_until(needed_guest_frames);
        }

        // Emit to `out` (direct pop if `rate_match`, or 4-point Catmull-Rom cubic
        // resampling for `guest_rate != host_rate` to avoid linear aliasing).
        if rate_match {
            let avail = self.ola_out.len() / ch;
            let take = out_frames.min(avail);
            for frame in 0..take {
                let base = frame * ch;
                for c in 0..ch {
                    let s = self.ola_out.pop_front().unwrap_or(0.0);
                    out[base + c] = s;
                    self.last_frame[c] = s;
                }
            }
            self.fill_underrun_decay(&mut out[take * ch..out_frames * ch]);
        } else {
            let mut produced = 0usize;
            for frame in 0..out_frames {
                let idx1 = self.resample_phase.floor() as usize;
                let t = (self.resample_phase - (idx1 as f64)) as f32;
                let avail_frames = self.ola_out.len() / ch;
                if idx1 + 1 >= avail_frames {
                    break;
                }
                let idx0 = idx1.saturating_sub(1);
                let idx2 = (idx1 + 1).min(avail_frames - 1);
                let idx3 = (idx1 + 2).min(avail_frames - 1);
                let base = frame * ch;
                for c in 0..ch {
                    let y0 = self.ola_out[idx0 * ch + c];
                    let y1 = self.ola_out[idx1 * ch + c];
                    let y2 = self.ola_out[idx2 * ch + c];
                    let y3 = self.ola_out[idx3 * ch + c];
                    // Catmull-Rom cubic spline (C1 continuous, unity DC gain).
                    let a0 = 0.5f32.mul_add(y3, 1.5f32.mul_add(-y2, 1.5f32.mul_add(y1, -0.5 * y0)));
                    let a1 = 0.5f32.mul_add(-y3, 2.0f32.mul_add(y2, 2.5f32.mul_add(-y1, y0)));
                    let a2 = 0.5f32.mul_add(y2, -0.5 * y0);
                    let s = a0.mul_add(t, a1).mul_add(t, a2).mul_add(t, y1);
                    out[base + c] = s;
                    self.last_frame[c] = s;
                }
                self.resample_phase += rate_step;
                produced += 1;
            }
            let drop_frames = (self.resample_phase.floor() as usize)
                .saturating_sub(1)
                .min(self.ola_out.len() / ch);
            if drop_frames > 0 {
                self.ola_out.drain(..drop_frames * ch);
                self.resample_phase -= drop_frames as f64;
            }
            self.fill_underrun_decay(&mut out[produced * ch..out_frames * ch]);
        }

        consumed_guest_frames
    }

    /// Synthesizes Hann-windowed WSOLA overlap-add hops into `self.ola_out`
    /// until `self.ola_out` holds at least `target_frames` frames (or input is
    /// exhausted), returning the number of guest input frames consumed.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn synthesize_wsola_until(&mut self, target_frames: usize) -> usize {
        let ch = self.channels;
        let hop = self.hop_frames;
        let win = hop * 2;
        let analysis_hop = (((hop as f32) * self.smoothed_ratio).round() as usize).max(16);
        let mut total_consumed = 0usize;

        while self.ola_out.len() / ch < target_frames {
            let avail_frames = self.input.len() / ch;
            if avail_frames < win {
                // Not enough frames for a full WSOLA window; crossfade `prev_tail`
                // smoothly into whatever frames remain so there is never a hard jump.
                if avail_frames > 0 && self.ola_out.is_empty() {
                    if self.wsola_active {
                        let fade = avail_frames.min(hop);
                        for j in 0..fade {
                            let weight_in = self.hann[j];
                            let weight_prev = 1.0 - weight_in;
                            let tail_base = j * ch;
                            for c in 0..ch {
                                let s_in = self.input.pop_front().unwrap_or(0.0);
                                self.ola_out.push_back(s_in.mul_add(
                                    weight_in,
                                    self.prev_tail[tail_base + c] * weight_prev,
                                ));
                            }
                        }
                        for _ in fade..avail_frames {
                            for _ in 0..ch {
                                if let Some(s) = self.input.pop_front() {
                                    self.ola_out.push_back(s);
                                }
                            }
                        }
                        self.wsola_active = false;
                    } else {
                        for _ in 0..(avail_frames * ch) {
                            if let Some(s) = self.input.pop_front() {
                                self.ola_out.push_back(s);
                            }
                        }
                    }
                    total_consumed += avail_frames;
                }
                break;
            }

            // On fresh entry from unity passthrough, prime `prev_tail` from the
            // leading `hop` input frames rather than overlapping stale/zero history.
            if !self.wsola_active {
                for j in 0..hop {
                    for c in 0..ch {
                        self.prev_tail[j * ch + c] = self.input[j * ch + c];
                    }
                }
                self.wsola_active = true;
            }

            let max_search = self.search_frames.min(avail_frames.saturating_sub(win));
            let copy_frames = (win + max_search).min(avail_frames);
            self.work_in.clear();
            for i in 0..(copy_frames * ch) {
                self.work_in.push(self.input[i]);
            }

            // Pick the offset in `0..=max_search` maximizing normalized waveform
            // similarity against `prev_tail` using a mono downmix across ALL
            // channels (so right-panned audio and center-channel speech match accurately).
            let mut best_off = 0usize;
            if max_search > 0 {
                let mut best_score = f32::NEG_INFINITY;
                for off in (0..=max_search).step_by(2) {
                    let mut corr = 0.0f32;
                    let mut energy = 1e-6f32;
                    for j in (0..hop).step_by(2) {
                        let mut a = 0.0f32;
                        let mut b = 0.0f32;
                        let tb = j * ch;
                        let wb = (off + j) * ch;
                        for c in 0..ch {
                            a += self.prev_tail[tb + c];
                            b += self.work_in[wb + c];
                        }
                        corr = a.mul_add(b, corr);
                        energy = b.mul_add(b, energy);
                    }
                    let score = corr / energy.sqrt();
                    if score > best_score {
                        best_score = score;
                        best_off = off;
                    }
                }
            }

            // Overlap-add first half (`0..hop`) with `prev_tail` using Hann window.
            for j in 0..hop {
                let weight_in = self.hann[j];
                let weight_prev = 1.0 - weight_in;
                let src_base = (best_off + j) * ch;
                let tail_base = j * ch;
                for c in 0..ch {
                    let sample = self.work_in[src_base + c]
                        .mul_add(weight_in, self.prev_tail[tail_base + c] * weight_prev);
                    self.ola_out.push_back(sample);
                }
            }

            // Save second half (`hop..win`) as the next hop's overlap tail.
            for j in 0..hop {
                let src_base = (best_off + hop + j) * ch;
                let tail_base = j * ch;
                for c in 0..ch {
                    self.prev_tail[tail_base + c] = self.work_in[src_base + c];
                }
            }

            // Advance input queue forward relative to the matched phase so slow-down
            // hops never re-match the same pitch cycle into a metallic stutter.
            let target_advance = if self.smoothed_ratio < 1.0 {
                analysis_hop.max(best_off / 2 + analysis_hop / 2)
            } else {
                analysis_hop
            };
            let advance = target_advance.min(avail_frames);
            self.input.drain(..advance * ch);
            total_consumed += advance;
        }

        total_consumed
    }

    /// Fills any trailing underrun region with a short exponential decay from
    /// `last_frame` to `0.0` so genuine silence transitions never produce a click.
    fn fill_underrun_decay(&mut self, tail: &mut [f32]) {
        if tail.is_empty() {
            return;
        }
        let ch = self.channels;
        let frames = tail.len() / ch;
        for f in 0..frames {
            let base = f * ch;
            for c in 0..ch {
                self.last_frame[c] *= 0.96;
                if self.last_frame[c].abs() < 1e-5 {
                    self.last_frame[c] = 0.0;
                }
                tail[base + c] = self.last_frame[c];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::AdaptiveTimeStretcher;

    fn sine_stereo(rate: u32, frames: usize, freq_hz: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            #[allow(clippy::cast_precision_loss)]
            let s = (core::f32::consts::TAU * freq_hz * (i as f32) / (rate as f32)).sin() * 0.5;
            out.push(s);
            out.push(s);
        }
        out
    }

    #[test]
    fn unity_passthrough_is_bit_exact() {
        let mut st = AdaptiveTimeStretcher::new(48_000, 48_000, 2);
        let src = sine_stereo(48_000, 2048, 440.0);
        st.push_input(&src);
        st.update_ratio(2048, true);
        assert!((st.current_ratio() - 1.0).abs() < 1e-4);

        let mut out = vec![0.0f32; 512 * 2];
        let consumed = st.process(&mut out, true);
        assert_eq!(consumed, 512);
        assert_eq!(&out[..], &src[..512 * 2]);
    }

    #[test]
    fn slow_down_stretches_smoothly_without_clicks() {
        let mut st = AdaptiveTimeStretcher::new(48_000, 48_000, 2);
        let src = sine_stereo(48_000, 4800, 440.0);
        st.push_input(&src);
        // Simulate low buffer (5 ms) several times so ratio smoothly drops below 1.0.
        for _ in 0..15 {
            st.update_ratio(240, true);
        }
        assert!(
            st.current_ratio() < 0.85,
            "expected slow-down ratio < 0.85, got {}",
            st.current_ratio()
        );

        let mut out = vec![0.0f32; 1920 * 2];
        let consumed = st.process(&mut out, true);
        assert!(
            consumed < 1920,
            "stretching should consume fewer guest frames ({consumed}) than output (1920)"
        );
        // Check waveform stays bounded and smooth (no wild spike > 1.0).
        assert!(out.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
    }

    #[test]
    fn turbo_fast_forward_and_backlog_trim_bound_latency() {
        let mut st = AdaptiveTimeStretcher::new(48_000, 48_000, 2);
        let huge = sine_stereo(48_000, 24_000, 440.0); // 500 ms
        st.push_input(&huge);
        let dropped = st.trim_excess_backlog();
        assert!(
            dropped > 10_000,
            "excess backlog above 220ms must be trimmed"
        );
        assert!(st.buffered_input_frames() <= 4800);

        for _ in 0..15 {
            st.update_ratio(6000, true); // 125 ms buffered -> speed up
        }
        assert!(
            st.current_ratio() > 1.2,
            "expected speedup ratio > 1.2, got {}",
            st.current_ratio()
        );
    }

    #[test]
    fn sample_rate_mismatch_48khz_to_44100hz_produces_clean_audio() {
        let mut st = AdaptiveTimeStretcher::new(48_000, 44_100, 2);
        let src = sine_stereo(48_000, 4800, 440.0);
        st.push_input(&src);
        let mut out = vec![0.0f32; 1024 * 2];
        let consumed = st.process(&mut out, false);
        assert!(consumed >= 1100);
        let energy: f32 = out.iter().map(|s| s * s).sum();
        assert!(energy > 10.0, "expected audible resampled signal");
    }

    #[test]
    fn underrun_fades_smoothly_to_zero() {
        let mut st = AdaptiveTimeStretcher::new(48_000, 48_000, 2);
        st.push_input(&[0.8, 0.8, 0.8, 0.8]);
        let mut out = vec![0.0f32; 256 * 2];
        let _ = st.process(&mut out, true);
        assert!((out[0] - 0.8).abs() < 1e-4);
        assert!(out[4].abs() > 0.5 && out[4].abs() < 0.8);
        assert!(out[out.len() - 1].abs() < 1e-3);
    }
}
