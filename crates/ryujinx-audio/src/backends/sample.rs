// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Sample reading and format conversion shared by the backends.
//!
//! Combines C# `BackendHelper`,
//! `HardwareDeviceSessionOutputBase.GetBufferSamples`, and the backend sample
//! converters.

use crate::common::{AudioBuffer, SampleFormat};
use crate::integration::AudioMemoryManager;

/// Copies the guest samples referenced by `buffer` into [`AudioBuffer::data`].
///
/// Reads through `memory`; returns `false` (without modifying the buffer) when
/// the buffer has no backing pointer. Mirrors C#
/// `HardwareDeviceSessionOutputBase.RegisterBuffer`.
#[must_use]
pub fn read_buffer_samples(memory: &dyn AudioMemoryManager, buffer: &mut AudioBuffer) -> bool {
    if buffer.data_pointer == 0 {
        return false;
    }
    if buffer.data.is_empty() {
        let size = usize::try_from(buffer.data_size).unwrap_or(usize::MAX);
        let mut data = vec![0u8; size];
        memory.read(buffer.data_pointer, &mut data);
        buffer.data = data;
    }
    true
}

/// Converts interleaved PCM samples in `format` to `f32` in `[-1.0, 1.0]`, which
/// is what host backends (e.g. cpal) consume. Unsupported/compressed formats
/// yield an empty vector.
#[must_use]
pub fn to_f32_samples(format: SampleFormat, data: &[u8]) -> Vec<f32> {
    match format {
        SampleFormat::PcmInt8 => data
            .iter()
            .map(|&b| (f32::from(i8::from_le_bytes([b])) / 128.0).clamp(-1.0, 1.0))
            .collect(),
        SampleFormat::PcmInt16 => data
            .chunks_exact(2)
            .map(|c| (f32::from(i16::from_le_bytes([c[0], c[1]])) / 32_768.0).clamp(-1.0, 1.0))
            .collect(),
        SampleFormat::PcmInt24 => data
            .chunks_exact(3)
            .map(|c| {
                let raw = (i32::from(c[0]) | (i32::from(c[1]) << 8) | (i32::from(c[2]) << 16)) << 8;
                let signed = raw >> 8;
                let normalized = (f64::from(signed) / 8_388_608.0).clamp(-1.0, 1.0);
                num_traits::cast::<f64, f32>(normalized).unwrap_or(0.0)
            })
            .collect(),
        SampleFormat::PcmInt32 => data
            .chunks_exact(4)
            .map(|c| {
                let v = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let normalized = (f64::from(v) / 2_147_483_648.0).clamp(-1.0, 1.0);
                num_traits::cast::<f64, f32>(normalized).unwrap_or(0.0)
            })
            .collect(),
        SampleFormat::PcmFloat => data
            .chunks_exact(4)
            .map(|c| {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if v.is_finite() {
                    v.clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect(),
        SampleFormat::Invalid | SampleFormat::Adpcm => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::{read_buffer_samples, to_f32_samples};
    use crate::common::{AudioBuffer, SampleFormat};
    use crate::integration::AudioMemoryManager;
    use parking_lot::Mutex;

    struct VecMemory {
        bytes: Mutex<Vec<u8>>,
        base: u64,
    }

    impl AudioMemoryManager for VecMemory {
        fn read(&self, address: u64, data: &mut [u8]) {
            let start = usize::try_from(address - self.base).unwrap();
            let mem = self.bytes.lock();
            data.copy_from_slice(&mem[start..start + data.len()]);
        }
        fn write(&self, address: u64, data: &[u8]) {
            let start = usize::try_from(address - self.base).unwrap();
            let mut mem = self.bytes.lock();
            mem[start..start + data.len()].copy_from_slice(data);
        }
    }

    #[test]
    fn read_samples_copies_guest_memory() {
        let memory = VecMemory {
            bytes: Mutex::new(vec![10, 20, 30, 40]),
            base: 0x1000,
        };
        let mut buffer = AudioBuffer::new(1, 0x1000, 4);
        assert!(read_buffer_samples(&memory, &mut buffer));
        assert_eq!(buffer.data, vec![10, 20, 30, 40]);
    }

    #[test]
    fn read_samples_rejects_null_pointer() {
        let memory = VecMemory {
            bytes: Mutex::new(vec![0; 4]),
            base: 0,
        };
        let mut buffer = AudioBuffer::new(1, 0, 4);
        assert!(!read_buffer_samples(&memory, &mut buffer));
        assert_eq!(buffer.data, [] as [u8; 0]);
    }

    #[test]
    fn pcm16_converts_to_normalized_float() {
        // max positive, zero, min negative.
        let data = [0xFF, 0x7F, 0x00, 0x00, 0x00, 0x80];
        let f = to_f32_samples(SampleFormat::PcmInt16, &data);
        assert!((f[0] - 1.0).abs() < 1e-4);
        assert!(f[1].abs() < 1e-6);
        assert!((f[2] + 1.0).abs() < 1e-3);
    }

    #[test]
    fn float_format_passes_through() {
        let data = 0.5f32.to_le_bytes();
        assert_eq!(to_f32_samples(SampleFormat::PcmFloat, &data), vec![0.5]);
    }
}
