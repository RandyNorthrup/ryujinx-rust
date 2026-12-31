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
/// Lower bound of the unity-speed deadband (ms): Switch `AudioRenderer`
/// normally queues 2-4 five-millisecond packets (10-20 ms) ahead of playback,
/// so keeping the lower deadband at 10 ms ensures healthy games stay in
/// bit-exact 1:1 passthrough instead of engaging WSOLA unnecessarily.
const DEADBAND_LOW_MS: f32 = 10.0;
/// Upper bound of the unity-speed deadband (ms).
const DEADBAND_HIGH_MS: f32 = 90.0;
/// Maximum retained input backlog (ms); excess samples beyond this are dropped
/// with a short crossfade so audio never drifts seconds behind video or clicks.
const MAX_BACKLOG_MS: f32 = 220.0;
/// Minimum allowed playback speed multiplier (slow-down floor).
const MIN_RATIO: f32 = 0.50;
/// Maximum allowed playback speed multiplier (fast-forward / Turbo ceiling).
const MAX_RATIO: f32 = 2.00;
/// Exponential smoothing coefficient for speed ratio adjustments per callback.
const RATIO_SMOOTH_ALPHA: f32 = 0.12;
/// WSOLA synthesis hop size in milliseconds (`win = 2 * hop = 36 ms`, spanning
/// multiple pitch periods down to ~85 Hz to avoid metallic buzz on speech/music).
const WSOLA_HOP_MS: f32 = 18.0;
/// WSOLA search half-window in milliseconds for phase-coherent overlap matching.
const WSOLA_SEARCH_MS: f32 = 9.0;
/// Short crossfade length (frames) used when trimming excess backlog.
const TRIM_XFADE_FRAMES: usize = 128;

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
    /// Nominal frame offset inside `self.input` for the next Verhelst-Roelands
    /// WSOLA analysis window (keeps average advance locked to `hop * ratio`).
    wsola_nominal_off: usize,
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
            wsola_nominal_off: 0,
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

    /// Total guest frames currently buffered across both the raw input queue
    /// and pre-synthesized WSOLA output queue (prevents ratio oscillation when
    /// a large synthesis hop moves frames from `input` into `ola_out`).
    #[must_use]
    pub fn total_buffered_frames(&self) -> usize {
        (self.input.len() + self.ola_out.len()) / self.channels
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
        let ch = self.channels;
        let remaining_frames = cur_frames.saturating_sub(drop_frames);
        let xfade = TRIM_XFADE_FRAMES.min(drop_frames).min(remaining_frames);
        if xfade > 0 {
            for j in 0..xfade {
                let phase = core::f32::consts::PI * (j as f32) / (xfade as f32);
                let w_new = 0.5 * (1.0 - phase.cos());
                let w_old = 1.0 - w_new;
                for c in 0..ch {
                    let old_s = self.input[j * ch + c];
                    let dst_idx = (drop_frames + j) * ch + c;
                    self.input[dst_idx] = self.input[dst_idx].mul_add(w_new, old_s * w_old);
                }
            }
        }
        let drop_samples = (drop_frames * ch).min(self.input.len());
        self.input.drain(..drop_samples);
        self.wsola_active = false;
        self.wsola_nominal_off = 0;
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
                // Crossfade out of WSOLA using the stored `prev_tail` aligned
                // to the current nominal offset so exiting time-stretch back
                // to 1:1 never jumps phase.
                let hop = self.hop_frames;
                let avail_total = self.input.len() / ch;
                let skip = self.wsola_nominal_off.min(avail_total);
                if skip > 0 {
                    self.input.drain(..skip * ch);
                    consumed_guest_frames += skip;
                }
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
                self.wsola_nominal_off = 0;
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

    /// Finds the relative frame offset in `0..=max_rel` within `self.work_in`
    /// that maximizes normalized mono cross-correlation against `self.prev_tail`,
    /// using a 4-sample coarse sweep followed by a 1-sample fine search.
    fn find_best_wsola_offset(&self, nominal_rel: usize, max_rel: usize) -> usize {
        let ch = self.channels;
        let hop = self.hop_frames;
        let mut tail_energy = 0.0f32;
        for j in (0..hop).step_by(4) {
            let mut a = 0.0f32;
            let tb = j * ch;
            for c in 0..ch {
                a += self.prev_tail[tb + c];
            }
            tail_energy = a.mul_add(a, tail_energy);
        }

        let mut best_rel = nominal_rel.min(max_rel);
        if max_rel == 0 || tail_energy <= 1e-10 {
            return best_rel;
        }

        let score_offset = |rel: usize, step: usize| -> f32 {
            let mut corr = 0.0f32;
            let mut energy = 1e-9f32;
            let mut j = 0usize;
            while j < hop {
                let mut a = 0.0f32;
                let mut b = 0.0f32;
                let tb = j * ch;
                let wb = (rel + j) * ch;
                for c in 0..ch {
                    a += self.prev_tail[tb + c];
                    b += self.work_in[wb + c];
                }
                corr = a.mul_add(b, corr);
                energy = b.mul_add(b, energy);
                j += step;
            }
            corr / energy.sqrt()
        };

        let mut best_score = f32::NEG_INFINITY;
        let mut coarse_best = best_rel;
        for rel in (0..=max_rel).step_by(4) {
            let score = score_offset(rel, 4);
            if score > best_score {
                best_score = score;
                coarse_best = rel;
            }
        }
        let fine_lo = coarse_best.saturating_sub(3);
        let fine_hi = (coarse_best + 3).min(max_rel);
        best_score = f32::NEG_INFINITY;
        for rel in fine_lo..=fine_hi {
            let score = score_offset(rel, 2);
            if score > best_score {
                best_score = score;
                best_rel = rel;
            }
        }
        best_rel
    }

    /// Synthesizes Hann-windowed Verhelst-Roelands WSOLA overlap-add hops into
    /// `self.ola_out` until `self.ola_out` holds at least `target_frames` frames
    /// (or input is exhausted), returning the number of guest input frames
    /// drained from `self.input`.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn synthesize_wsola_until(&mut self, target_frames: usize) -> usize {
        let ch = self.channels;
        let hop = self.hop_frames;
        let win = hop * 2;
        let search = self.search_frames;
        let analysis_hop = (((hop as f32) * self.smoothed_ratio).round() as usize).max(32);
        let mut total_consumed = 0usize;

        while self.ola_out.len() / ch < target_frames {
            let avail_frames = self.input.len() / ch;

            // On fresh entry from unity passthrough, emit the leading `hop`
            // frames directly into `ola_out` and capture `[hop..2*hop)` as
            // `prev_tail`, advancing the nominal cursor to `analysis_hop`.
            if !self.wsola_active {
                if avail_frames < win {
                    if avail_frames > 0 && self.ola_out.is_empty() {
                        for _ in 0..(avail_frames * ch) {
                            if let Some(s) = self.input.pop_front() {
                                self.ola_out.push_back(s);
                            }
                        }
                        total_consumed += avail_frames;
                    }
                    break;
                }
                for i in 0..(hop * ch) {
                    self.ola_out.push_back(self.input[i]);
                }
                for j in 0..hop {
                    for c in 0..ch {
                        self.prev_tail[j * ch + c] = self.input[(hop + j) * ch + c];
                    }
                }
                let drain_frames = analysis_hop.saturating_sub(search).min(avail_frames);
                if drain_frames > 0 {
                    self.input.drain(..drain_frames * ch);
                    total_consumed += drain_frames;
                }
                self.wsola_nominal_off = analysis_hop - drain_frames;
                self.wsola_active = true;
                continue;
            }

            let lo = self.wsola_nominal_off.saturating_sub(search);
            if avail_frames < lo + win {
                // Not enough frames for a full WSOLA hop right now. Wait for
                // more guest audio if `ola_out` already has buffered output;
                // only flush out of WSOLA on genuine underrun.
                if avail_frames > 0 && self.ola_out.is_empty() {
                    let skip = self.wsola_nominal_off.min(avail_frames);
                    if skip > 0 {
                        self.input.drain(..skip * ch);
                        total_consumed += skip;
                    }
                    let rem = self.input.len() / ch;
                    let fade = rem.min(hop);
                    for j in 0..fade {
                        let weight_in = self.hann[j];
                        let weight_prev = 1.0 - weight_in;
                        let tail_base = j * ch;
                        for c in 0..ch {
                            let s_in = self.input.pop_front().unwrap_or(0.0);
                            self.ola_out.push_back(
                                s_in.mul_add(
                                    weight_in,
                                    self.prev_tail[tail_base + c] * weight_prev,
                                ),
                            );
                        }
                    }
                    for _ in fade..rem {
                        for _ in 0..ch {
                            if let Some(s) = self.input.pop_front() {
                                self.ola_out.push_back(s);
                            }
                        }
                    }
                    total_consumed += rem;
                    self.wsola_active = false;
                    self.wsola_nominal_off = 0;
                }
                break;
            }

            let hi = self
                .wsola_nominal_off
                .saturating_add(search)
                .min(avail_frames - win);
            let max_rel = hi - lo;
            let copy_frames = max_rel + win;
            self.work_in.clear();
            for i in (lo * ch)..((lo + copy_frames) * ch) {
                self.work_in.push(self.input[i]);
            }

            let best_rel =
                self.find_best_wsola_offset(self.wsola_nominal_off.saturating_sub(lo), max_rel);

            // Overlap-add first half (`0..hop`) with `prev_tail` using Hann window.
            for j in 0..hop {
                let weight_in = self.hann[j];
                let weight_prev = 1.0 - weight_in;
                let src_base = (best_rel + j) * ch;
                let tail_base = j * ch;
                for c in 0..ch {
                    let sample = self.work_in[src_base + c]
                        .mul_add(weight_in, self.prev_tail[tail_base + c] * weight_prev);
                    self.ola_out.push_back(sample);
                }
            }

            // Save second half (`hop..win`) as the next hop's overlap tail.
            for j in 0..hop {
                let src_base = (best_rel + hop + j) * ch;
                let tail_base = j * ch;
                for c in 0..ch {
                    self.prev_tail[tail_base + c] = self.work_in[src_base + c];
                }
            }

            // Advance the nominal cursor by `analysis_hop` and discard input
            // frames strictly before the next hop's search window.
            let next_nom = self.wsola_nominal_off + analysis_hop;
            let drain_frames = next_nom.saturating_sub(search).min(avail_frames);
            if drain_frames > 0 {
                self.input.drain(..drain_frames * ch);
                total_consumed += drain_frames;
            }
            self.wsola_nominal_off = next_nom - drain_frames;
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

    #[test]
    fn switch_15ms_normal_buffer_stays_bit_exact_passthrough() {
        // Switch `AudioRenderer` normally queues 10-20 ms ahead of playback.
        // At 15 ms (720 frames @ 48 kHz), WSOLA must stay inactive (ratio 1.0)
        // so normal playback is 100% bit-exact without time-stretch coloration.
        let mut st = AdaptiveTimeStretcher::new(48_000, 48_000, 2);
        let src = sine_stereo(48_000, 720, 440.0);
        st.push_input(&src);
        for _ in 0..20 {
            st.update_ratio(st.total_buffered_frames(), true);
        }
        assert!(
            (st.current_ratio() - 1.0).abs() < 1e-4,
            "15 ms buffer must stay unity passthrough, got {}",
            st.current_ratio()
        );
        let mut out = vec![0.0f32; 480 * 2];
        let consumed = st.process(&mut out, true);
        assert_eq!(consumed, 480);
        assert_eq!(&out[..], &src[..480 * 2]);
    }

    #[test]
    fn wsola_slowdown_preserves_440hz_phase_continuity_without_clicks() {
        // Stretching a 440 Hz stereo sine wave at ~0.75x must lock phase across
        // every overlap-add hop with zero clicks (max sample-to-sample step
        // stays close to the natural 440 Hz slope ~0.029).
        let mut st = AdaptiveTimeStretcher::new(48_000, 48_000, 2);
        let src = sine_stereo(48_000, 12_000, 440.0);
        st.push_input(&src);
        for _ in 0..20 {
            st.update_ratio(240, true); // 5 ms -> ~0.75x ratio
        }
        assert!(st.current_ratio() < 0.80);

        let mut out = vec![0.0f32; 6000 * 2];
        let consumed = st.process(&mut out, true);
        assert!(
            consumed < 5200 && consumed > 3000,
            "expected ~0.75x consumption for 6000 output frames, got {consumed}"
        );
        let mut max_delta = 0.0f32;
        for f in 1..6000 {
            let d = (out[f * 2] - out[(f - 1) * 2]).abs();
            if d > max_delta {
                max_delta = d;
            }
        }
        assert!(
            max_delta < 0.06,
            "WSOLA overlap-add must stay phase-continuous without clicks, max_delta={max_delta}"
        );
    }
}
