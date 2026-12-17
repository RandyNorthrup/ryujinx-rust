// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! End-to-end audio output test (M11.4): a generated tone is played through the
//! full `audout` stack (manager -> output system -> device session -> cpal) on
//! real hardware.
//!
//! Gated behind `RYUJINX_TEST_AUDIO=1` so the normal test run stays silent and
//! works on headless CI; it also self-skips when no output device is present.

#![cfg(feature = "backend-cpal")]
#![allow(clippy::missing_docs_in_private_items)]

use std::f32::consts::TAU;
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use ryujinx_audio::backends::cpal::CpalHardwareDeviceDriver;
use ryujinx_audio::common::SampleFormat;
use ryujinx_audio::integration::{AudioMemoryManager, HardwareDeviceDriver};
use ryujinx_audio::output::AudioOutputManager;
use ryujinx_audio::session::SignalCounter;

/// Guest memory holding the generated tone at offset 0.
struct ToneMemory(Mutex<Vec<u8>>);

impl AudioMemoryManager for ToneMemory {
    fn read(&self, address: u64, data: &mut [u8]) {
        let start = usize::try_from(address).unwrap();
        data.copy_from_slice(&self.0.lock()[start..start + data.len()]);
    }
    fn write(&self, _address: u64, _data: &[u8]) {}
}

/// Builds `millis` ms of a stereo PCM16 sine tone at `freq` Hz / 48 kHz.
fn sine_tone_pcm16(freq: f32, millis: u32) -> Vec<u8> {
    let sample_rate = 48_000u32;
    let frames = sample_rate * millis / 1000;
    let mut bytes = Vec::with_capacity(frames as usize * 4);
    for n in 0..frames {
        let t = n as f32 / sample_rate as f32;
        let amplitude = 0.15; // quiet
        let value = (amplitude * (TAU * freq * t).sin() * f32::from(i16::MAX)) as i16;
        // Stereo: same sample on both channels.
        bytes.extend_from_slice(&value.to_le_bytes());
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

#[test]
fn tone_plays_through_audout_to_cpal() {
    if std::env::var("RYUJINX_TEST_AUDIO").is_err() {
        eprintln!("skipping: set RYUJINX_TEST_AUDIO=1 to run the real-playback test");
        return;
    }
    if !CpalHardwareDeviceDriver::is_supported() {
        eprintln!("skipping: no default audio output device");
        return;
    }

    let driver: Arc<dyn HardwareDeviceDriver> = Arc::new(CpalHardwareDeviceDriver::new());
    let manager = AudioOutputManager::new(driver);

    let tone = sine_tone_pcm16(440.0, 300);
    let memory: Arc<dyn AudioMemoryManager> = Arc::new(ToneMemory(Mutex::new(tone.clone())));
    let event = Arc::new(SignalCounter::new());

    let (system, config) = manager
        .open_audio_out(memory, event, "", SampleFormat::PcmInt16, 48_000, 2)
        .expect("open audio out");
    assert_eq!(config.sample_rate, 48_000);

    system.start().expect("start playback");
    // Append the tone in chunks the way a game streams audio. Every loop is
    // bounded so the test never hangs even if the host audio server is not
    // actually rendering (then buffers are simply never released).
    let chunk = 1920u64; // 480 stereo frames
    let mut offset = 0u64;
    let mut tag = 1u64;
    while offset < tone.len() as u64 {
        let size = chunk.min(tone.len() as u64 - offset);
        let mut appended = false;
        for _ in 0..32 {
            if system.append_buffer(tag, offset, size).is_ok() {
                appended = true;
                break;
            }
            manager.update();
            std::thread::sleep(Duration::from_millis(2));
        }
        if !appended {
            // Ring stayed full: the device is not draining in this environment.
            break;
        }
        manager.update();
        offset += size;
        tag += 1;
        std::thread::sleep(Duration::from_millis(5));
    }

    // Let the device drain (bounded).
    for _ in 0..40 {
        manager.update();
        std::thread::sleep(Duration::from_millis(10));
    }

    let played = system.played_sample_count();
    eprintln!("audout E2E: device played {played} frames");
    assert!(
        played > 0,
        "expected cpal output device to play > 0 frames when RYUJINX_TEST_AUDIO=1 (got 0)"
    );

    system.stop();
    manager.close(system.session_id());
    assert_eq!(manager.active_session_count(), 0);
}
