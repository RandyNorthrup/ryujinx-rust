// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Audio device state. Mirrors C# `Ryujinx.Audio.Common.AudioDeviceState`.

/// Whether an audio device session is currently playing/capturing or halted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum AudioDeviceState {
    /// The session is started (playing or capturing).
    Started = 0,
    /// The session is stopped.
    #[default]
    Stopped = 1,
}
