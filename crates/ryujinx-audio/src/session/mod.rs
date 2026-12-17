// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shared audio session machinery used by both output (`audout`) and input
//! (`audin`).
//!
//! The buffer-lifecycle state machine, the release event, and the shared result
//! codes. Mirrors C# `Common.AudioDeviceSession` plus the parts of
//! `ResultCode`/`IWritableEvent` both directions share.

mod device_session;
mod event;
mod result;

pub use device_session::AudioDeviceSession;
pub use event::{ReleaseEvent, SignalCounter};
pub use result::AudioSessionResult;

/// Maximum buffers tracked per session (server + driver + released). Mirrors C#
/// `Constants.AudioDeviceBufferCountMax`.
pub const AUDIO_DEVICE_BUFFER_COUNT_MAX: u32 = 32;
