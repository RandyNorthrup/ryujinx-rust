// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Audio subsystem error type.

use crate::common::SampleFormat;
use crate::integration::Direction;

/// An error from opening or driving an audio device session.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum AudioError {
    /// The backend does not support the requested playback/capture direction.
    #[error("audio backend does not support {0:?}")]
    UnsupportedDirection(Direction),
    /// The backend does not support the requested sample format.
    #[error("audio backend does not support sample format {0:?}")]
    UnsupportedSampleFormat(SampleFormat),
    /// The backend does not support the requested channel count.
    #[error("audio backend does not support {0} channel(s)")]
    UnsupportedChannelCount(u32),
    /// The host audio device could not be opened.
    #[error("failed to open the host audio device: {0}")]
    DeviceUnavailable(String),
}
