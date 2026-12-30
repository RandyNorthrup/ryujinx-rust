// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The renderer's output sinks: the boundary where rendered mix buffers leave
//! the DSP graph. Mirrors C# `Renderer/Dsp/Command/DeviceSinkCommand` and
//! `CircularBufferSinkCommand`.
//!
//! Both sinks saturate the value-preserving mix-buffer floats to PCM16. The
//! [device sink](interleave_pcm16) interleaves the channels for a hardware
//! device's `append_buffer`; the [circular-buffer sink](write_circular_buffer)
//! writes them, planar, into a guest circular buffer through an
//! [`AudioMemoryManager`]. These are the pure cores; the device handle and the
//! guest buffer bookkeeping live in the layer that drives the renderer.

use crate::integration::AudioMemoryManager;
use crate::renderer::dsp::saturate_to_i16;

/// Two bytes per PCM16 sample (the stride the circular-buffer sink advances by).
const BYTES_PER_SAMPLE: u64 = 2;

/// Interleaves `inputs` into a `channel_count`-interleaved PCM16 buffer.
///
/// One mix buffer per channel (all the same length), for a hardware device's
/// `append_buffer`. Mirrors the body of C# `DeviceSinkCommand.Process`.
///
/// The result always has `channel_count` interleaved channels (so a device with
/// more channels than the renderer produced gets the extra channels as silence,
/// e.g. upmixing a stereo mix to 5.1). Only the first `min(channel_count,
/// inputs.len())` channels are filled. (Upstream sizes the buffer from a derived
/// `inputCount` instead, which has an out-of-bounds edge case when the input
/// count is below a non-6 channel count; producing a full channel-interleaved
/// frame avoids it.)
#[must_use]
pub fn interleave_pcm16(inputs: &[&[f32]], channel_count: usize) -> Vec<i16> {
    let sample_count = inputs.first().map_or(0, |b| b.len());
    let buffer_count = channel_count.min(inputs.len());
    let mut output = vec![0i16; channel_count * sample_count];
    for (channel, input) in inputs.iter().take(buffer_count).enumerate() {
        for (sample, &value) in input.iter().enumerate() {
            output[channel + sample * channel_count] = saturate_to_i16(value);
        }
    }
    output
}

/// Writes `inputs` as PCM16 into a guest circular buffer, returning the new
/// write offset.
///
/// `inputs` are the mix buffers to route; they are written through `memory`
/// starting at `circular_buffer_address`. Mirrors C#
/// `CircularBufferSinkCommand.Process`.
///
/// Each channel is written contiguously (planar) starting at the current offset;
/// the offset then advances by one channel's worth of bytes and wraps to `0`
/// once it reaches `circular_buffer_size`. A zero-sized buffer writes nothing.
#[must_use]
pub fn write_circular_buffer(
    inputs: &[&[f32]],
    memory: &dyn AudioMemoryManager,
    circular_buffer_address: u64,
    circular_buffer_size: u64,
    current_offset: u64,
) -> u64 {
    write_circular_buffer_with(
        inputs,
        memory,
        circular_buffer_address,
        circular_buffer_size,
        current_offset,
        &mut Vec::new(),
    )
}

/// [`write_circular_buffer`] encoding through a caller-owned `bytes` buffer, so
/// a per-frame caller does not allocate.
pub(crate) fn write_circular_buffer_with(
    inputs: &[&[f32]],
    memory: &dyn AudioMemoryManager,
    circular_buffer_address: u64,
    circular_buffer_size: u64,
    current_offset: u64,
    bytes: &mut Vec<u8>,
) -> u64 {
    let mut offset = current_offset;
    if circular_buffer_size == 0 {
        return offset;
    }

    for input in inputs {
        bytes.clear();
        bytes.extend(
            input
                .iter()
                .flat_map(|&value| saturate_to_i16(value).to_le_bytes()),
        );
        memory.write(circular_buffer_address + offset, bytes);

        offset += u64::try_from(input.len()).unwrap_or(0) * BYTES_PER_SAMPLE;
        if offset >= circular_buffer_size {
            offset = 0;
        }
    }
    offset
}

#[cfg(test)]
mod tests {
    use super::{interleave_pcm16, write_circular_buffer};
    use crate::integration::AudioMemoryManager;
    use std::sync::Mutex;

    /// Records every write so tests can inspect the bytes delivered to "guest"
    /// memory.
    struct MockMemory {
        writes: Mutex<Vec<(u64, Vec<u8>)>>,
    }

    impl MockMemory {
        fn new() -> Self {
            Self {
                writes: Mutex::new(Vec::new()),
            }
        }
    }

    impl AudioMemoryManager for MockMemory {
        fn read(&self, _address: u64, _data: &mut [u8]) {}
        fn write(&self, address: u64, data: &[u8]) {
            self.writes.lock().unwrap().push((address, data.to_vec()));
        }
    }

    fn shorts(bytes: &[u8]) -> Vec<i16> {
        bytes
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect()
    }

    #[test]
    fn interleave_stereo_alternates_channels_and_saturates() {
        let left = [100.0f32, 200.0, 40000.0]; // last saturates to i16::MAX
        let right = [-100.0f32, -200.0, -40000.0]; // last saturates to i16::MIN
        let out = interleave_pcm16(&[&left, &right], 2);
        assert_eq!(out.len(), 6);
        // Interleaved L,R,L,R,L,R.
        assert_eq!(out, [100, -100, 200, -200, i16::MAX, i16::MIN]);
    }

    #[test]
    fn interleave_upmixes_extra_channels_to_silence() {
        // A stereo mix into a 6-channel device: 6 interleaved channels, the
        // last four silent.
        let left = [10.0f32, 20.0];
        let right = [30.0f32, 40.0];
        let out = interleave_pcm16(&[&left, &right], 6);
        assert_eq!(out.len(), 12);
        // Frame 0: L,R,0,0,0,0 then frame 1.
        assert_eq!(out[0..6], [10, 30, 0, 0, 0, 0]);
        assert_eq!(out[6..12], [20, 40, 0, 0, 0, 0]);
    }

    #[test]
    fn circular_buffer_writes_each_channel_planar_and_advances() {
        let memory = MockMemory::new();
        let ch0 = [1.0f32, 2.0, 3.0];
        let ch1 = [4.0f32, 5.0, 6.0];
        // Size large enough that no wrap occurs.
        let new_offset = write_circular_buffer(&[&ch0, &ch1], &memory, 0x1000, 0x1000, 0);
        // Each channel = 3 samples * 2 bytes = 6 bytes; two channels advance 12.
        assert_eq!(new_offset, 12);
        let writes = memory.writes.lock().unwrap().clone();
        assert_eq!(writes.len(), 2);
        // Channel 0 at base+0, channel 1 at base+6.
        assert_eq!(writes[0].0, 0x1000);
        assert_eq!(shorts(&writes[0].1), [1, 2, 3]);
        assert_eq!(writes[1].0, 0x1000 + 6);
        assert_eq!(shorts(&writes[1].1), [4, 5, 6]);
    }

    #[test]
    fn circular_buffer_wraps_the_offset_at_the_size() {
        let memory = MockMemory::new();
        let ch0 = [1.0f32, 2.0, 3.0]; // 6 bytes
        let ch1 = [4.0f32, 5.0, 6.0];
        // Size 6: after channel 0 the offset reaches 6 (>= size) -> wraps to 0,
        // so channel 1 also writes at base+0.
        let new_offset = write_circular_buffer(&[&ch0, &ch1], &memory, 0x2000, 6, 0);
        assert_eq!(new_offset, 0);
        let writes = memory.writes.lock().unwrap().clone();
        assert_eq!(writes[0].0, 0x2000);
        assert_eq!(writes[1].0, 0x2000); // wrapped back to the start
    }

    #[test]
    fn circular_buffer_of_zero_size_writes_nothing() {
        let memory = MockMemory::new();
        let ch0 = [1.0f32, 2.0];
        let new_offset = write_circular_buffer(&[&ch0], &memory, 0x3000, 0, 4);
        assert_eq!(new_offset, 4); // unchanged
        assert!(memory.writes.lock().unwrap().is_empty());
    }
}
