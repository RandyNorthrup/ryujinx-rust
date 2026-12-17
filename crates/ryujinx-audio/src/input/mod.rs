// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Audio input (`audin`) session management.
//!
//! The per-session input system and the session manager, built on the same
//! shared [`session`](crate::session) buffer-lifecycle machine as output.
//! Mirrors C# `Ryujinx.Audio.Input`.

mod manager;
mod system;

pub use manager::AudioInputManager;
pub use system::{AudioInputConfiguration, AudioInputSystem};

/// Maximum concurrent `audin` sessions. Mirrors C#
/// `Constants.AudioInSessionCountMax`.
pub const AUDIO_IN_SESSION_COUNT_MAX: usize = 4;
