// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Audio output (`audout`) session management.
//!
//! The per-session output system and the session manager, built on the shared
//! [`session`](crate::session) buffer-lifecycle machine. Mirrors C#
//! `Ryujinx.Audio.Output`.

mod manager;
mod system;

pub use manager::AudioOutputManager;
pub use system::{AudioOutputConfiguration, AudioOutputSystem};

/// Maximum concurrent `audout` sessions. Mirrors C#
/// `Constants.AudioOutSessionCountMax`.
pub const AUDIO_OUT_SESSION_COUNT_MAX: usize = 12;
