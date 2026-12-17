// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! An audio buffer queued by a game on a device session. Mirrors C#
//! `Ryujinx.Audio.Common.AudioBuffer`.

/// A unit of audio data a game submits to (or receives from) a session.
///
/// The game references its sample memory by guest address ([`data_pointer`] /
/// [`data_size`]); when the buffer is registered, the host copies those samples
/// into [`data`]. Each buffer carries a session-unique [`buffer_tag`] the game
/// uses to poll for completion.
///
/// [`data_pointer`]: AudioBuffer::data_pointer
/// [`data_size`]: AudioBuffer::data_size
/// [`data`]: AudioBuffer::data
/// [`buffer_tag`]: AudioBuffer::buffer_tag
#[derive(Debug, Clone, Default)]
pub struct AudioBuffer {
    /// Session-unique tag identifying this buffer.
    pub buffer_tag: u64,
    /// Guest address of the game's sample data.
    pub data_pointer: u64,
    /// Size in bytes of the game's sample region.
    pub data_size: u64,
    /// Host timestamp (ns) at which the buffer finished playing (diagnostics).
    pub played_timestamp: u64,
    /// The host-side copy of the samples (filled when the buffer is registered).
    pub data: Vec<u8>,
}

impl AudioBuffer {
    /// Creates a buffer referencing guest sample memory at `data_pointer`.
    #[must_use]
    pub const fn new(buffer_tag: u64, data_pointer: u64, data_size: u64) -> Self {
        Self {
            buffer_tag,
            data_pointer,
            data_size,
            played_timestamp: 0,
            data: Vec::new(),
        }
    }
}
