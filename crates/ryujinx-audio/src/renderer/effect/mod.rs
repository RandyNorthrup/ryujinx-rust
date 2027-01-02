// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Audio-renderer effects: stateful DSP processors applied to mix buffers.
//! Mirrors the effect commands of C# `Renderer/Dsp/Command` plus their
//! `Renderer/Dsp/Effect` primitives.
//!
//! Effects own persistent state (delay lines, filter memory) across frames, so
//! they are processors rather than the stateless [`Command`](super::command)
//! variants. Currently: the [`delay`] effect (mono/stereo), the [`limiter`] and
//! [`compressor`] dynamics effects, and the shared [`delay_line`] primitives
//! ([`DelayLine`]/[`DecayDelay`])
//! that the delay and reverb effects build on.

pub mod compressor;
pub mod delay;
pub mod delay_line;
pub mod limiter;
pub mod reverb;

pub use compressor::{CompressorEffect, CompressorParameters};
pub use delay::{DelayEffect, DelayParameters};
pub use delay_line::{DecayDelay, DelayLine};
pub use limiter::{LimiterEffect, LimiterParameters};
pub use reverb::{ReverbEarlyMode, ReverbEffect, ReverbLateMode, ReverbParameter, ReverbState};

/// The maximum channel count an effect supports. Mirrors C#
/// `Constants.ChannelCountMax`.
pub(crate) const CHANNEL_COUNT_MAX: usize = 6;
