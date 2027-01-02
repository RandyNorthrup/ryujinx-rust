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
const TARGET_LATENCY_MS: f32 = 45.0;
/// Lower bound of the unity-speed deadband (ms): strictly above
/// `win + search` (`25 ms`) so WSOLA always engages while enough buffered audio
/// remains for a full overlap-add window instead of deadlocking below `win`.
const DEADBAND_LOW_MS: f32 = 28.0;
/// Upper bound of the unity-speed deadband (ms).
const DEADBAND_HIGH_MS: f32 = 90.0;
/// Backlog above `DEADBAND_HIGH_MS` (ms) over which the catch-up speed fades in,
/// so crossing the bound does not jump straight to 1.35x.
const SPEEDUP_FADE_IN_MS: f32 = 20.0;
/// Maximum retained input backlog (ms); excess samples beyond this are dropped
/// with a short crossfade so audio never drifts seconds behind video or clicks.
const MAX_BACKLOG_MS: f32 = 220.0;
/// Minimum allowed playback speed multiplier (slow-down floor, supporting
/// 10-20 FPS gameplay without continuous underruns).
const MIN_RATIO: f32 = 0.25;
/// Maximum allowed playback speed multiplier (fast-forward / Turbo ceiling).
const MAX_RATIO: f32 = 2.00;
/// Fast attack time constant (ms) when slowing down (`desired < smoothed_ratio`).
const TAU_ATTACK_MS: f64 = 35.0;
/// Gentler release time constant (ms) when recovering toward `1.0` or speeding up.
const TAU_RELEASE_MS: f64 = 120.0;
/// WSOLA synthesis hop size in milliseconds (`win = 2 * hop = 20 ms`, fitting
/// cleanly inside Switch `audren`/`audout` buffer depths).
const WSOLA_HOP_MS: f32 = 10.0;
/// WSOLA search half-window in milliseconds for phase-coherent overlap matching
/// (`win + search = 25 ms`).
const WSOLA_SEARCH_MS: f32 = 5.0;
/// Minimum prefill depth (ms) required before resuming output after a genuine
/// underrun (`>= win = 20 ms`), eliminating 50-100 Hz crackle during stalls.
const UNDERRUN_PREFILL_MS: f32 = 24.0;
/// Raised-cosine fade-in duration (ms) applied when audio resumes after an underrun.
const UNDERRUN_FADE_IN_MS: usize = 4;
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
    /// Circular history of the last `win` (`2 * hop_frames`) consumed guest
    /// frames so WSOLA can enter or continue seamlessly even on modest buffers.
    history_tail: VecDeque<f32>,
    /// Overlap-add tail from the previous synthesis window (`hop_frames * channels`).
    prev_tail: Vec<f32>,
    /// Precomputed Hann window (`2 * hop_frames` entries).
    hann: Vec<f32>,
    /// Synthesis hop length in frames.
    hop_frames: usize,
    /// WSOLA cross-correlation search tolerance in frames.
    search_frames: usize,
    /// Minimum buffered guest frames required before exiting genuine underrun.
    prefill_frames: usize,
    /// Frames the guest can be relied on to keep queued
    /// ([`set_queue_depth`](Self::set_queue_depth)).
    queue_depth_frames: usize,
    /// Total length (in host output frames) of the post-underrun fade-in ramp.
    recovery_ramp_total: usize,
    /// Remaining frames in the post-underrun raised-cosine fade-in ramp.
    underrun_recovery_frames: usize,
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
    /// True after a genuine underrun until `buffered_input_frames() >= prefill_frames`
    /// or the bounded recovery wait expires with non-empty input.
    in_underrun: bool,
    /// Host output frames held silent while waiting for post-underrun prefill
    /// with non-empty guest input queued (bounds wait so short guest buffers
    /// still release cleanly).
    underrun_prefill_wait_frames: usize,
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
        let prefill_frames =
            (((guest_rate as f32) * UNDERRUN_PREFILL_MS / 1000.0).round() as usize).max(win_frames);
        let recovery_ramp_total = ((host_rate as usize) * UNDERRUN_FADE_IN_MS / 1000).max(16);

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
            history_tail: VecDeque::with_capacity((win_frames + 1) * channels),
            prev_tail: vec![0.0; hop_frames * channels],
            hann,
            hop_frames,
            search_frames,
            prefill_frames,
            queue_depth_frames: usize::MAX,
            recovery_ramp_total,
            underrun_recovery_frames: 0,
            smoothed_ratio: 1.0,
            resample_phase: 0.0,
            last_frame: [0.0; 8],
            work_in: Vec::with_capacity((win_frames + search_frames * 3) * channels),
            wsola_active: false,
            in_underrun: false,
            underrun_prefill_wait_frames: 0,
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

    /// Sets how many frames the guest can be relied on to keep queued, or
    /// `usize::MAX` (the default) when nothing limits it.
    ///
    /// A guest that waits for its buffers to come back cannot build up more, so
    /// waiting for a deeper queue would slow its audio down for good.
    pub const fn set_queue_depth(&mut self, frames: usize) {
        self.queue_depth_frames = frames;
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
        self.history_tail.clear();
        drop_frames
    }

    /// Updates [`smoothed_ratio`](Self::current_ratio) from total pending guest
    /// frames (`total_buffered_frames()`) and the upcoming host callback demand
    /// (`requested_frames`) when `stretching_enabled`.
    ///
    /// Subtracting the upcoming callback demand prevents reacting one full
    /// callback too late, while callback-duration-normalized asymmetric
    /// smoothing (`TAU_ATTACK_MS` down, `TAU_RELEASE_MS` up) reacts swiftly to
    /// frame-rate dips without pitch wobble during recovery.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn update_ratio(
        &mut self,
        total_pending_frames: usize,
        requested_frames: usize,
        stretching_enabled: bool,
    ) {
        if !stretching_enabled {
            self.smoothed_ratio = 1.0;
            return;
        }

        let requested_guest_frames = if self.guest_rate == self.host_rate {
            requested_frames
        } else {
            ((requested_frames as f64) * f64::from(self.guest_rate) / f64::from(self.host_rate))
                .round() as usize
        };
        let pending_after = total_pending_frames.saturating_sub(requested_guest_frames);
        let pending_ms = (pending_after as f32) * 1000.0 / (self.guest_rate as f32);
        // A limited queue is at most this deep once the callback took its share.
        let reachable = self
            .queue_depth_frames
            .saturating_sub(requested_guest_frames);
        let deadband_low_ms =
            ((reachable as f32) * 1000.0 / (self.guest_rate as f32)).min(DEADBAND_LOW_MS);

        let desired = if (deadband_low_ms..=DEADBAND_HIGH_MS).contains(&pending_ms) {
            1.0
        } else if pending_ms < deadband_low_ms {
            // Smoothly slow down as post-callback buffer drops below the deadband.
            let t = (pending_ms / deadband_low_ms).clamp(0.0, 1.0);
            (1.0 - MIN_RATIO)
                .mul_add(t, MIN_RATIO)
                .clamp(MIN_RATIO, 1.0)
        } else {
            // Smoothly speed up when Turbo Mode or catch-up fills the buffer.
            let excess = (pending_ms - TARGET_LATENCY_MS) / TARGET_LATENCY_MS;
            let fade_in = ((pending_ms - DEADBAND_HIGH_MS) / SPEEDUP_FADE_IN_MS).min(1.0);
            0.35f32.mul_add(excess * fade_in, 1.0).clamp(1.0, MAX_RATIO)
        };

        let callback_ms = if requested_frames > 0 {
            (requested_frames as f64) * 1000.0 / f64::from(self.host_rate)
        } else {
            10.0
        };
        let tau_ms = if desired < self.smoothed_ratio {
            TAU_ATTACK_MS
        } else {
            TAU_RELEASE_MS
        };
        let alpha = (-(-callback_ms / tau_ms).exp_m1()) as f32;
        let alpha = alpha.clamp(0.0, 1.0);
        self.smoothed_ratio = (desired - self.smoothed_ratio).mul_add(alpha, self.smoothed_ratio);

        if (self.smoothed_ratio - 1.0).abs() < 0.015
            && (deadband_low_ms..=DEADBAND_HIGH_MS).contains(&pending_ms)
        {
            self.smoothed_ratio = 1.0;
        }
    }

    /// Generates `out_frames` interleaved frames into `out` (`out.len() >= out_frames * channels`),
    /// returning the number of guest input frames consumed.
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

        // Underrun prefill hysteresis: hold silence until at least
        // `prefill_frames` (~24 ms >= win) are queued before resuming, or as
        // much as the guest can queue. Bound the wait once non-empty guest data
        // is queued so guests that submit less and block on buffer release
        // cannot stall indefinitely.
        if self.in_underrun {
            let buffered = self.buffered_input_frames();
            if buffered == 0 {
                self.underrun_prefill_wait_frames = 0;
                self.fill_underrun_decay(&mut out[..out_frames * ch]);
                return 0;
            }
            if buffered < self.prefill_frames.min(self.queue_depth_frames) {
                let max_wait = self.prefill_max_wait_frames();
                if self.underrun_prefill_wait_frames < max_wait {
                    self.underrun_prefill_wait_frames =
                        self.underrun_prefill_wait_frames.saturating_add(out_frames);
                    self.fill_underrun_decay(&mut out[..out_frames * ch]);
                    return 0;
                }
            }
            self.in_underrun = false;
            self.underrun_prefill_wait_frames = 0;
        }

        let rate_match = self.guest_rate == self.host_rate;
        let unity_stretch = !stretching_enabled || (self.smoothed_ratio - 1.0).abs() < 1e-4;

        // Fast 1:1 passthrough path when rates match, ratio is unity, and WSOLA
        // has no active tail to crossfade out.
        if rate_match && unity_stretch && self.ola_out.is_empty() && !self.wsola_active {
            return self.process_passthrough(out, out_frames);
        }

        // Compute how many guest-rate frames we need in `ola_out` to produce `out_frames`.
        let rate_step = f64::from(self.guest_rate) / f64::from(self.host_rate);
        let needed_guest_frames = if rate_match {
            out_frames
        } else {
            ((out_frames as f64).mul_add(rate_step, self.resample_phase) + 4.0).ceil() as usize
        };

        let consumed_guest_frames = if unity_stretch {
            self.fill_ola_unity(needed_guest_frames)
        } else {
            self.synthesize_wsola_until(needed_guest_frames)
        };

        // Emit to `out` (direct pop if `rate_match`, or 4-point Catmull-Rom cubic
        // resampling for `guest_rate != host_rate` to avoid linear aliasing).
        if rate_match {
            self.emit_direct(out, out_frames);
        } else {
            self.emit_resampled(out, out_frames, rate_step);
        }

        consumed_guest_frames
    }

    /// Fast 1:1 passthrough emission when sample rates match and WSOLA is inactive.
    fn process_passthrough(&mut self, out: &mut [f32], out_frames: usize) -> usize {
        let ch = self.channels;
        let avail_frames = self.input.len() / ch;
        let take_frames = out_frames.min(avail_frames);
        for frame in 0..take_frames {
            let base = frame * ch;
            for c in 0..ch {
                let s = self.pop_input_sample_to_history();
                out[base + c] = s;
                self.last_frame[c] = s;
            }
        }
        self.apply_recovery_fade_in(out, take_frames);
        self.fill_underrun_decay(&mut out[take_frames * ch..out_frames * ch]);
        take_frames
    }

    /// Drains guest input directly into `ola_out` at unity speed, smoothly
    /// crossfading out any active WSOLA tail first.
    fn fill_ola_unity(&mut self, needed_guest_frames: usize) -> usize {
        let ch = self.channels;
        let mut consumed = 0usize;
        if self.wsola_active {
            // Crossfade out of WSOLA using the stored `prev_tail` (which is
            // already aligned with `input[0]` when exiting near unity ratio).
            let avail = (self.input.len() / ch).min(self.hop_frames);
            for j in 0..avail {
                let w_in = self.hann[j];
                let w_prev = 1.0 - w_in;
                let tail_base = j * ch;
                for c in 0..ch {
                    let s_in = self.pop_input_sample_to_history();
                    let s = s_in.mul_add(w_in, self.prev_tail[tail_base + c] * w_prev);
                    self.ola_out.push_back(s);
                }
            }
            consumed += avail;
            self.wsola_active = false;
        }
        while self.ola_out.len() / ch < needed_guest_frames {
            if self.input.len() < ch {
                break;
            }
            for _ in 0..ch {
                let s = self.pop_input_sample_to_history();
                self.ola_out.push_back(s);
            }
            consumed += 1;
        }
        consumed
    }

    /// Emits `ola_out` directly into `out` when `guest_rate == host_rate`.
    fn emit_direct(&mut self, out: &mut [f32], out_frames: usize) {
        let ch = self.channels;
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
        self.apply_recovery_fade_in(out, take);
        self.fill_underrun_decay(&mut out[take * ch..out_frames * ch]);
    }

    /// Resamples `ola_out` into `out` using a 4-point Catmull-Rom cubic spline.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn emit_resampled(&mut self, out: &mut [f32], out_frames: usize, rate_step: f64) {
        let ch = self.channels;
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
        self.apply_recovery_fade_in(out, produced);
        self.fill_underrun_decay(&mut out[produced * ch..out_frames * ch]);
    }

    /// Pops one sample from `self.input` and appends it to the bounded `history_tail`.
    fn pop_input_sample_to_history(&mut self) -> f32 {
        let s = self.input.pop_front().unwrap_or(0.0);
        let max_samples = self.hop_frames * 2 * self.channels;
        if self.history_tail.len() >= max_samples {
            self.history_tail.pop_front();
        }
        self.history_tail.push_back(s);
        s
    }

    /// Drains `frames` guest frames from `self.input` into the bounded `history_tail`.
    fn drain_input_to_history(&mut self, frames: usize) {
        let samples = (frames * self.channels).min(self.input.len());
        if samples == 0 {
            return;
        }
        let max_samples = self.hop_frames * 2 * self.channels;
        if samples >= max_samples {
            let skip = samples - max_samples;
            self.input.drain(..skip);
            self.history_tail.clear();
            for _ in 0..max_samples {
                if let Some(s) = self.input.pop_front() {
                    self.history_tail.push_back(s);
                }
            }
        } else {
            let new_len = self.history_tail.len() + samples;
            if new_len > max_samples {
                self.history_tail.drain(..new_len - max_samples);
            }
            for _ in 0..samples {
                if let Some(s) = self.input.pop_front() {
                    self.history_tail.push_back(s);
                }
            }
        }
    }

    /// Copies `copy_frames` starting at virtual frame index `lo_virt` across the
    /// concatenated `[history_tail | input]` timeline into `self.work_in`.
    fn fill_work_in(&mut self, lo_virt: usize, copy_frames: usize) {
        let ch = self.channels;
        let hist_samples = self.history_tail.len();
        let start_sample = lo_virt * ch;
        let total_samples = copy_frames * ch;

        self.work_in.clear();
        if start_sample < hist_samples {
            let from_hist = (hist_samples - start_sample).min(total_samples);
            for i in start_sample..(start_sample + from_hist) {
                self.work_in.push(self.history_tail[i]);
            }
            let rem = total_samples - from_hist;
            for i in 0..rem {
                self.work_in.push(self.input[i]);
            }
        } else {
            let in_start = start_sample - hist_samples;
            for i in in_start..(in_start + total_samples) {
                self.work_in.push(self.input[i]);
            }
        }
    }

    /// Flushes any residual input frames out of WSOLA when input genuinely
    /// starves with an empty `ola_out`.
    fn flush_wsola_on_starve(&mut self) -> usize {
        let ch = self.channels;
        let hop = self.hop_frames;
        let rem = self.input.len() / ch;
        if self.wsola_active {
            let fade = rem.min(hop);
            for j in 0..fade {
                let weight_in = self.hann[j];
                let weight_prev = 1.0 - weight_in;
                let tail_base = j * ch;
                for c in 0..ch {
                    let s_in = self.pop_input_sample_to_history();
                    self.ola_out.push_back(
                        s_in.mul_add(weight_in, self.prev_tail[tail_base + c] * weight_prev),
                    );
                }
            }
            for _ in fade..rem {
                for _ in 0..ch {
                    let s = self.pop_input_sample_to_history();
                    self.ola_out.push_back(s);
                }
            }
            self.wsola_active = false;
        } else {
            for _ in 0..(rem * ch) {
                let s = self.pop_input_sample_to_history();
                self.ola_out.push_back(s);
            }
        }
        rem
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
        let analysis_hop = (((hop as f32) * self.smoothed_ratio).round() as usize).max(16);
        let mut total_consumed = 0usize;

        while self.ola_out.len() / ch < target_frames {
            let avail_frames = self.input.len() / ch;
            let hist_frames = self.history_tail.len() / ch;

            if !self.wsola_active {
                if avail_frames >= win {
                    // Fresh entry with full window: emit leading `hop` verbatim
                    // and capture `[hop..2*hop)` as `prev_tail`.
                    for i in 0..(hop * ch) {
                        self.ola_out.push_back(self.input[i]);
                    }
                    for j in 0..hop {
                        for c in 0..ch {
                            self.prev_tail[j * ch + c] = self.input[(hop + j) * ch + c];
                        }
                    }
                    let drain_frames = analysis_hop.min(avail_frames);
                    self.drain_input_to_history(drain_frames);
                    total_consumed += drain_frames;
                    self.wsola_active = true;
                    continue;
                }
                if avail_frames >= hop && hist_frames + avail_frames >= win {
                    // Modest buffer entry: seed `prev_tail` with the natural
                    // continuation `[0..hop)` and immediately run overlap-add
                    // against `[history_tail | input]` so WSOLA never deadlocks.
                    for j in 0..hop {
                        for c in 0..ch {
                            self.prev_tail[j * ch + c] = self.input[j * ch + c];
                        }
                    }
                    self.wsola_active = true;
                    continue;
                }
                if avail_frames > 0 && self.ola_out.is_empty() {
                    total_consumed += self.flush_wsola_on_starve();
                }
                break;
            }

            let total_virt = hist_frames + avail_frames;
            if avail_frames == 0 || total_virt < win {
                if self.ola_out.is_empty() {
                    total_consumed += self.flush_wsola_on_starve();
                }
                break;
            }

            let max_start = total_virt - win;
            let nom_virt = hist_frames;
            let hi_virt = nom_virt.saturating_add(search).min(max_start);
            let lo_virt = nom_virt
                .saturating_sub(search)
                .min(hi_virt.saturating_sub(search));
            let max_rel = hi_virt - lo_virt;
            self.fill_work_in(lo_virt, max_rel + win);

            let nominal_rel = nom_virt.saturating_sub(lo_virt).min(max_rel);
            let best_rel = self.find_best_wsola_offset(nominal_rel, max_rel);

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
            self.prev_tail
                .copy_from_slice(&self.work_in[(best_rel + hop) * ch..(best_rel + win) * ch]);

            let drain_frames = analysis_hop.min(avail_frames);
            self.drain_input_to_history(drain_frames);
            total_consumed += drain_frames;
        }

        total_consumed
    }

    /// Applies a raised-cosine fade-in ramp over `UNDERRUN_FADE_IN_MS` when
    /// audio resumes after a genuine underrun, eliminating hard-step clicks.
    fn apply_recovery_fade_in(&mut self, buf: &mut [f32], produced_frames: usize) {
        if self.underrun_recovery_frames == 0 || produced_frames == 0 {
            return;
        }
        let ch = self.channels;
        let total = self.recovery_ramp_total.max(1);
        let ramp_frames = produced_frames.min(self.underrun_recovery_frames);
        for frame in 0..ramp_frames {
            let elapsed = total - self.underrun_recovery_frames;
            #[allow(clippy::cast_precision_loss)]
            let progress = (elapsed as f32) / (total as f32);
            let gain = 0.5 * (1.0 - (core::f32::consts::PI * progress).cos());
            let base = frame * ch;
            for c in 0..ch {
                buf[base + c] *= gain;
            }
            self.underrun_recovery_frames -= 1;
        }
        // Keep `last_frame` aligned with the final (possibly faded) emitted frame.
        let last_base = (produced_frames - 1) * ch;
        self.last_frame[..ch].copy_from_slice(&buf[last_base..last_base + ch]);
    }

    /// Fills any trailing underrun region with a short exponential decay from
    /// `last_frame` to `0.0`, arming prefill hysteresis and smooth fade-in on
    /// recovery so genuine silence transitions never click or buzz.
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
        if !self.in_underrun {
            self.underrun_prefill_wait_frames = 0;
        }
        self.in_underrun = true;
        self.underrun_recovery_frames = self.recovery_ramp_total;
        self.wsola_active = false;
        self.history_tail.clear();
        self.ola_out.clear();
        self.resample_phase = 0.0;
    }

    /// Maximum host output frames to wait for post-underrun prefill once at
    /// least one guest frame is queued (~`UNDERRUN_PREFILL_MS`).
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn prefill_max_wait_frames(&self) -> usize {
        (((self.host_rate as f32) * UNDERRUN_PREFILL_MS / 1000.0).round() as usize)
            .max(self.prefill_frames)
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
        // 2048 - 512 = 1536 frames (32 ms) remaining -> inside [28, 90] ms deadband.
        st.update_ratio(2048, 512, true);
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
        // Simulate low post-callback buffer (5 ms) so ratio drops smoothly below 1.0.
        for _ in 0..15 {
            st.update_ratio(720, 480, true);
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
            st.update_ratio(6000, 480, true); // 115 ms post-callback -> speed up
        }
        assert!(
            st.current_ratio() > 1.2,
            "expected speedup ratio > 1.2, got {}",
            st.current_ratio()
        );
    }

    /// The ratio [`AdaptiveTimeStretcher::update_ratio`] settles at for a
    /// constant post-callback backlog of `pending` frames.
    fn settled_ratio(pending: usize, queue_depth: usize) -> f32 {
        let mut st = AdaptiveTimeStretcher::new(48_000, 48_000, 2);
        st.set_queue_depth(queue_depth);
        for _ in 0..400 {
            st.update_ratio(pending + 480, 480, true);
        }
        st.current_ratio()
    }

    #[test]
    fn speed_is_continuous_in_the_backlog() {
        // 0..=200 ms in 1 ms steps: no step may change the speed by much.
        let mut previous = settled_ratio(0, usize::MAX);
        for ms in 1..=200 {
            let ratio = settled_ratio(ms * 48, usize::MAX);
            assert!(
                ratio >= previous - 1e-3 && ratio - previous < 0.06,
                "{previous} -> {ratio} at {ms} ms"
            );
            previous = ratio;
        }
        assert!((settled_ratio(90 * 48, usize::MAX) - 1.0).abs() < 1e-3);
        assert!(settled_ratio(115 * 48, usize::MAX) > 1.5);
    }

    #[test]
    fn a_short_queue_scales_the_deadband_down() {
        // 15 ms of reliable queue less a 10 ms callback leaves 5 ms.
        let depth = 15 * 48;
        assert!((settled_ratio(5 * 48, depth) - 1.0).abs() < 1e-3);
        assert!(settled_ratio(5 * 48, usize::MAX) < 0.5);
        // Falling behind what the guest can queue still slows down.
        assert!(settled_ratio(2 * 48, depth) < 0.8);
        // A callback larger than the whole queue leaves nothing to react to.
        assert!((settled_ratio(0, 240) - 1.0).abs() < 1e-3);
        // A deep queue keeps the regular bound.
        assert!(settled_ratio(20 * 48, 100 * 48) < 0.9);
    }

    #[test]
    fn a_short_queue_shortens_the_underrun_prefill() {
        let mut st = AdaptiveTimeStretcher::new(48_000, 48_000, 2);
        st.set_queue_depth(720);
        let mut out = vec![0.0f32; 480 * 2];
        assert_eq!(st.process(&mut out, true), 0);
        st.push_input(&[0.5; 719 * 2]);
        assert_eq!(st.process(&mut out, true), 0);
        st.push_input(&[0.5; 2]);
        assert_eq!(st.process(&mut out, true), 480);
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
    fn healthy_target_buffer_stays_bit_exact_passthrough() {
        // At TARGET_LATENCY_MS (45 ms = 2160 frames @ 48 kHz) with a 10 ms
        // (480-frame) callback, post-callback depth is 35 ms (inside [28, 90] ms),
        // so WSOLA must stay inactive and output 100% bit-exact audio.
        let mut st = AdaptiveTimeStretcher::new(48_000, 48_000, 2);
        let src = sine_stereo(48_000, 2160, 440.0);
        st.push_input(&src);
        for _ in 0..20 {
            st.update_ratio(st.total_buffered_frames(), 480, true);
        }
        assert!(
            (st.current_ratio() - 1.0).abs() < 1e-4,
            "45 ms healthy buffer must stay unity passthrough, got {}",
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
            // 1376 - 480 = 896 frames (~18.67 ms) -> desired ~0.75x.
            st.update_ratio(1376, 480, true);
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

    #[test]
    fn wsola_activates_and_stretches_at_25_percent_realtime_without_deadlock() {
        // Simulate a 60 FPS game dropping to 15 FPS (25% real-time audio rate:
        // 120 guest frames arriving per 480-frame / 10 ms host callback).
        // WSOLA must engage before starving, stretch smoothly down toward 0.25x,
        // stay active without underrunning or deadlocking, and avoid clicks.
        let mut st = AdaptiveTimeStretcher::new(48_000, 48_000, 2);
        let src = sine_stereo(48_000, 16_000, 440.0);
        let initial_frames = 1440; // 30 ms initial buffer
        st.push_input(&src[..initial_frames * 2]);
        let mut src_cursor = initial_frames;

        let mut all_out = Vec::with_capacity(50 * 480 * 2);
        let mut out = vec![0.0f32; 480 * 2];
        let mut total_consumed = 0usize;
        let mut ever_active = false;

        for cb in 0..50 {
            let feed = 120; // 25% of 480 frames
            st.push_input(&src[src_cursor * 2..(src_cursor + feed) * 2]);
            src_cursor += feed;

            st.update_ratio(st.total_buffered_frames(), 480, true);
            total_consumed += st.process(&mut out, true);

            assert!(
                !st.in_underrun,
                "must not drop into underrun at 25% real-time feed (callback {cb})"
            );
            if st.wsola_active {
                ever_active = true;
            }
            let cb_energy: f32 = out.iter().map(|s| s * s).sum();
            assert!(
                cb_energy > 1.0,
                "callback {cb} must emit audible stretched audio, energy={cb_energy}"
            );
            all_out.extend_from_slice(&out);
        }

        assert!(ever_active, "WSOLA must activate during 25% real-time feed");
        assert!(
            st.wsola_active,
            "WSOLA must remain active without deadlocking out"
        );
        let final_ratio = st.current_ratio();
        assert!(
            (0.24..0.35).contains(&final_ratio),
            "expected smoothed ratio near 0.25x at 25% feed, got {final_ratio}"
        );
        let total_output_frames = all_out.len() / 2;
        assert!(
            total_consumed < total_output_frames / 2,
            "expected stretched consumption ({total_consumed}) << output ({total_output_frames})"
        );

        let mut max_delta = 0.0f32;
        for f in 1..total_output_frames {
            let d = (all_out[f * 2] - all_out[(f - 1) * 2]).abs();
            if d > max_delta {
                max_delta = d;
            }
        }
        assert!(
            max_delta < 0.08,
            "25% real-time WSOLA output must remain click-free, max_delta={max_delta}"
        );
    }

    #[test]
    fn wsola_enters_from_modest_buffer_using_history_tail() {
        // Populate `history_tail` via normal 1:1 playback, then enter WSOLA with
        // only 600 frames (12.5 ms: >= hop 10 ms, < win 20 ms). WSOLA must engage
        // immediately via `history_tail` instead of dumping raw samples.
        let mut st = AdaptiveTimeStretcher::new(48_000, 48_000, 2);
        let src = sine_stereo(48_000, 4800, 440.0);
        st.push_input(&src[..960 * 2]);
        let mut out = vec![0.0f32; 480 * 2];
        assert_eq!(st.process(&mut out, true), 480);
        assert_eq!(st.process(&mut out, true), 480);
        assert!(!st.wsola_active);

        // Push 600 frames (< win = 960) and trigger slowdown.
        st.push_input(&src[960 * 2..1560 * 2]);
        st.update_ratio(st.total_buffered_frames(), 480, true);
        assert!(st.current_ratio() < 1.0);

        let _ = st.process(&mut out, true);
        assert!(
            st.wsola_active,
            "WSOLA must enter from a 12.5 ms buffer using history_tail"
        );
        assert!(!st.in_underrun);
    }

    #[test]
    fn underrun_recovery_respects_prefill_hysteresis_and_fades_in_smoothly() {
        let dc_10ms = [0.8f32; 480 * 2];

        // 1. Trigger a genuine underrun in 1:1 passthrough mode.
        let mut st = AdaptiveTimeStretcher::new(48_000, 48_000, 2);
        st.push_input(&dc_10ms);
        let mut out = vec![0.0f32; 960 * 2];
        let _ = st.process(&mut out, false);
        assert!(st.in_underrun);
        assert!(out[out.len() - 1].abs() < 1e-4);

        // 2. Feed < prefill_frames (24 ms = 1152 frames): must hold silence.
        let mut cb_out = vec![0.0f32; 480 * 2];
        st.push_input(&dc_10ms);
        assert_eq!(st.process(&mut cb_out, false), 0);
        assert!(st.in_underrun);
        assert!(cb_out.iter().all(|s| s.abs() < 1e-4));

        st.push_input(&dc_10ms); // total 960 < 1152
        assert_eq!(st.process(&mut cb_out, false), 0);
        assert!(st.in_underrun);
        assert!(cb_out.iter().all(|s| s.abs() < 1e-4));

        // 3. Cross prefill threshold (total 1440 >= 1152): resumes with 4 ms raised-cosine fade-in.
        st.push_input(&dc_10ms);
        let consumed = st.process(&mut cb_out, false);
        assert_eq!(consumed, 480);
        assert!(!st.in_underrun);
        assert!(
            cb_out[0].abs() < 0.02,
            "first recovered passthrough sample must start near 0, got {}",
            cb_out[0]
        );
        // Midpoint of 4 ms (192 frames) ramp is frame 96 -> gain ~0.5 -> ~0.4.
        assert!(
            (0.30..0.50).contains(&cb_out[96 * 2]),
            "fade-in midpoint should be near 0.4, got {}",
            cb_out[96 * 2]
        );
        // Past 4 ms (frame 220), ramp is complete at full 0.8 amplitude.
        assert!((cb_out[220 * 2] - 0.8).abs() < 1e-4);

        let mut max_step = 0.0f32;
        for f in 1..480 {
            let d = (cb_out[f * 2] - cb_out[(f - 1) * 2]).abs();
            if d > max_step {
                max_step = d;
            }
        }
        assert!(
            max_step < 0.02,
            "passthrough underrun recovery must not hard-step, max_step={max_step}"
        );

        // 4. Verify the WSOLA output path also applies the 4 ms fade-in ramp.
        let mut st_wsola = AdaptiveTimeStretcher::new(48_000, 48_000, 2);
        st_wsola.push_input(&dc_10ms[..240 * 2]);
        let _ = st_wsola.process(&mut out, true);
        assert!(st_wsola.in_underrun);
        for _ in 0..10 {
            st_wsola.update_ratio(0, 480, true);
        }
        assert!(st_wsola.current_ratio() < 0.6);

        for _ in 0..3 {
            st_wsola.push_input(&dc_10ms); // 1440 frames >= prefill_frames (1152)
        }
        st_wsola.update_ratio(st_wsola.total_buffered_frames(), 480, true);
        let _ = st_wsola.process(&mut cb_out, true);
        assert!(!st_wsola.in_underrun);
        assert!(st_wsola.wsola_active);
        assert!(
            cb_out[0].abs() < 0.02,
            "first recovered WSOLA sample must start near 0, got {}",
            cb_out[0]
        );
        assert!((cb_out[220 * 2] - 0.8).abs() < 0.05);
    }

    #[test]
    fn asymmetric_ratio_smoothing_is_callback_duration_invariant() {
        // Two 5 ms callbacks (240 frames) must produce the same smoothed ratio
        // as one 10 ms callback (480 frames) at equal post-callback pending depth.
        let mut st_10ms = AdaptiveTimeStretcher::new(48_000, 48_000, 2);
        let mut st_5ms = AdaptiveTimeStretcher::new(48_000, 48_000, 2);
        st_10ms.update_ratio(480, 480, true); // pending_after = 0, dt = 10 ms
        st_5ms.update_ratio(240, 240, true); // pending_after = 0, dt = 5 ms
        st_5ms.update_ratio(240, 240, true); // pending_after = 0, dt = 5 ms
        assert!(
            (st_10ms.current_ratio() - st_5ms.current_ratio()).abs() < 1e-4,
            "smoothing must be callback-duration invariant: 10ms={} vs 2x5ms={}",
            st_10ms.current_ratio(),
            st_5ms.current_ratio()
        );

        // Attack (slowing down, tau = 35 ms) must move faster than release
        // (recovering toward 1.0, tau = 120 ms) over the same 10 ms callback.
        let drop_10ms = 1.0 - st_10ms.current_ratio();
        let mut st_rec = AdaptiveTimeStretcher::new(48_000, 48_000, 2);
        for _ in 0..30 {
            st_rec.update_ratio(0, 480, true);
        }
        let low = st_rec.current_ratio();
        st_rec.update_ratio(2400, 480, true); // pending_after = 40 ms -> desired = 1.0
        let rise_10ms = st_rec.current_ratio() - low;
        assert!(
            drop_10ms > rise_10ms * 2.0,
            "attack ({drop_10ms}) must be substantially faster than release ({rise_10ms})"
        );
    }

    #[test]
    fn underrun_prefill_wait_is_bounded_for_short_single_buffer_guests() {
        // Reproduces a guest that triggers an underrun, then queues a single
        // 10 ms (480-frame) buffer (< 24 ms prefill) and waits for its release
        // before submitting more audio.
        let mut st = AdaptiveTimeStretcher::new(48_000, 48_000, 2);
        let mut cb_out = vec![0.0f32; 480 * 2];

        // 1. Initial empty callback puts the stretcher into underrun.
        assert_eq!(st.process(&mut cb_out, false), 0);
        assert!(st.in_underrun);

        // 2. Guest queues one 480-frame buffer (< 1152-frame prefill).
        let buf_10ms = [0.6f32; 480 * 2];
        st.push_input(&buf_10ms);

        // 3. Within a small bounded number of callbacks (~30-40 ms), the
        //    stretcher must exit prefill wait and consume all 480 frames so
        //    the guest's buffer release event fires.
        let mut consumed_total = 0usize;
        for _ in 0..8 {
            consumed_total += st.process(&mut cb_out, false);
            if consumed_total == 480 {
                break;
            }
        }
        assert_eq!(
            consumed_total, 480,
            "short buffer must drain within bounded prefill wait"
        );
        assert!(!st.in_underrun);
    }
}
