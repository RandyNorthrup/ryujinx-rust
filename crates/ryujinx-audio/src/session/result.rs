// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Result codes shared by the audio output and input systems. Mirrors the
//! subset of C# `Ryujinx.Audio.ResultCode` the session paths use.

/// The outcome of an audio output/input session operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum AudioSessionResult {
    /// The requested device name does not exist.
    #[error("audio device not found")]
    DeviceNotFound,
    /// The requested sample rate is not supported (only 48 kHz is valid).
    #[error("unsupported sample rate")]
    UnsupportedSampleRate,
    /// The requested channel configuration is not supported.
    #[error("unsupported channel configuration")]
    UnsupportedChannelConfiguration,
    /// The session's buffer ring is full; the buffer was not appended.
    #[error("audio buffer ring is full")]
    BufferRingFull,
    /// The operation could not be performed in the current state.
    #[error("audio operation failed")]
    OperationFailed,
}
