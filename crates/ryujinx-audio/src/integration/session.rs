// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The per-session interface a game uses to play (or capture) audio through a
//! hardware device. Mirrors C# `IHardwareDeviceSession`.

use crate::common::AudioBuffer;

/// A live audio device session: buffers are registered, queued, and polled for
/// completion while the backend plays or captures them.
///
/// All methods take `&self`: the backend's audio-callback thread and the game's
/// service thread both touch the session concurrently, so implementors provide
/// interior synchronization.
pub trait HardwareDeviceSession: Send + Sync {
    /// Registers `buffer`, copying its guest samples into [`AudioBuffer::data`].
    /// Returns `false` if the buffer has no backing data.
    fn register_buffer(&self, buffer: &mut AudioBuffer) -> bool;

    /// Releases any resources held for a previously registered `buffer`.
    fn unregister_buffer(&self, buffer: &AudioBuffer);

    /// Submits `buffer` to be played (output) or filled (input).
    fn queue_buffer(&self, buffer: AudioBuffer);

    /// [`queue_buffer`](Self::queue_buffer), handing back the storage behind
    /// [`AudioBuffer::data`] once the backend has copied the samples out, so a
    /// caller producing one buffer per audio frame can refill it instead of
    /// allocating. Backends that keep the buffer return an empty `Vec`.
    fn queue_buffer_reclaim(&self, buffer: AudioBuffer) -> Vec<u8> {
        self.queue_buffer(buffer);
        Vec::new()
    }

    /// Returns whether `buffer` has finished playing/capturing.
    fn was_buffer_fully_consumed(&self, buffer: &AudioBuffer) -> bool;

    /// Sets this session's playback/capture volume (`0.0`..=`1.0`+).
    fn set_volume(&self, volume: f32);

    /// Returns this session's volume.
    fn get_volume(&self) -> f32;

    /// Returns the total number of frames played/captured since `start`.
    fn get_played_sample_count(&self) -> u64;

    /// Starts playback/capture.
    fn start(&self);

    /// Stops playback/capture.
    fn stop(&self);

    /// Signals that the session is about to be closed (flush/drain).
    fn prepare_to_close(&self);
}
