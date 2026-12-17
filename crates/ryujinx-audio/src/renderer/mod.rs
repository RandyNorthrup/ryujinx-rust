// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The audio renderer (`audren`) -- the DSP graph that decodes voices, applies
//! filters/effects, mixes, and writes to sinks. Port of C#
//! `Ryujinx.Audio.Renderer`.
//!
//! This module provides the pure DSP primitives ([`dsp`]) the renderer is built
//! from (sample-format conversion, GC-ADPCM decoding, the biquad filter), the
//! per-frame [`command`] list that composes them over mix buffers
//! (clear/copy/mix/volume/ramp/biquad), the stateful [`effect`]s (delay,
//! limiter, compressor, reverb), and the output [`sink`]s. The server-side
//! state model is the larger follow-up.

pub mod command;
pub mod dsp;
pub mod effect;
pub mod parameter;
pub mod server;
pub mod sink;
pub mod system;
pub mod voice;

pub use command::{Command, CommandList};
pub use parameter::{
    AudioRendererConfiguration, MemoryPoolInParameter, MemoryPoolOutStatus, UpdateDataHeader,
};
pub use server::BehaviourInfo;
pub use sink::{interleave_pcm16, write_circular_buffer};
pub use system::{AudioRenderer, Voice};
pub use voice::{VoiceState, WaveBuffer};
