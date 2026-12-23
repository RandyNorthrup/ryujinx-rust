// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The `audren:u` audio-renderer service: `IAudioRendererManager` and its
//! `IAudioRenderer`/`IAudioDevice` sub-objects.
//!
//! A guest queries the work-buffer size, opens an `IAudioRenderer` for a
//! configuration, then drives it with `RequestUpdate` each audio frame (the DSP
//! graph parsed + folded by [`AudioRenderSystem`]). The actual mixing/decoding
//! lives in `ryujinx-audio`; this is the IPC surface over it.
//!
//! Rendered frames are routed to a hardware device session: on `Start` the
//! renderer opens an output session on the host driver, and each render tick
//! interleaves the final mix to PCM16 and queues it for playback. The per-frame
//! `QuerySystemEvent` hands the guest a real waitable event that is signalled on
//! `Start` and on every 5 ms host renderer tick while started (matching C#
//! `AudioRendererManager.Worker`), so guest audio threads waiting on the event
//! before issuing `RequestUpdate` wake cleanly and pace at 200 Hz.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;
use ryujinx_audio::backends::DummyHardwareDeviceDriver;
use ryujinx_audio::common::{AudioBuffer, SampleFormat};
use ryujinx_audio::integration::{
    AudioMemoryManager, Direction, HardwareDeviceDriver, HardwareDeviceSession,
};
use ryujinx_audio::renderer::interleave_pcm16;
use ryujinx_audio::renderer::parameter::{AudioRendererConfiguration, ExecutionMode};
use ryujinx_audio::renderer::server::AudioRenderSystem;
use ryujinx_audio::renderer::server::behaviour::BehaviourInfo;

/// The output device channel count (the stereo jack the HLE renderer exposes).
const OUTPUT_CHANNEL_COUNT: usize = 2;

use crate::services::{INVALID_REQUEST, UNKNOWN_COMMAND};
use crate::sf::event::ServiceEvent;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

mod rc {
    use crate::services::result;
    const MODULE: u32 = 153; // Audio.
    pub const OPERATION_FAILED: u32 = result(MODULE, 2);
    pub const INVALID_UPDATE_INFO: u32 = result(MODULE, 41);
}

/// Size in bytes of a `DeviceName` entry.
const DEVICE_NAME_SIZE: usize = 0x100;

/// Encodes a single `DeviceName` (up to `len` bytes, NUL-padded).
fn encode_device_name(name: &str, len: usize) -> Vec<u8> {
    let mut buffer = vec![0u8; len];
    if len == 0 {
        return buffer;
    }
    let bytes = name.as_bytes();
    let n = bytes.len().min(len.saturating_sub(1));
    buffer[..n].copy_from_slice(&bytes[..n]);
    buffer
}

/// Decodes a NUL-terminated `DeviceName` from an IPC send buffer.
fn decode_device_name(bytes: &[u8]) -> &str {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    std::str::from_utf8(&bytes[..end]).unwrap_or("")
}

/// An `IAudioRenderer` instance: wraps an [`AudioRenderSystem`] and drives it
/// from guest `RequestUpdate` blobs. Mirrors C# `IAudioRenderer`.
pub struct AudioRenderer {
    system: AudioRenderSystem,
    memory: Arc<dyn AudioMemoryManager>,
    driver: Arc<dyn HardwareDeviceDriver>,
    /// The output session, opened lazily on the first `Start`.
    session: Option<Arc<dyn HardwareDeviceSession>>,
    next_buffer_tag: u64,
    /// The per-frame event signalled on `Start` and every audio-renderer tick
    /// while active (matching C# `AudioRendererManager.SendCommands`); handed
    /// to the guest (as a real handle) by `QuerySystemEvent`.
    system_event: ServiceEvent,
    /// Shared with [`AudioRendererManager`]'s tick hook so the coordinator can
    /// drive `system_event` at the 5 ms audio-frame cadence whenever the
    /// renderer is started, even if the guest audio thread waits on
    /// `QuerySystemEvent` before issuing its first `RequestUpdate`.
    active_flag: Arc<AtomicBool>,
    pending_events: Vec<ServiceEvent>,
    execution_mode: ExecutionMode,
    rendering_time_limit: u32,
    voice_drop_parameter: f32,
}

impl Drop for AudioRenderer {
    fn drop(&mut self) {
        self.active_flag.store(false, Ordering::Release);
    }
}

impl AudioRenderer {
    /// Command 4/10: `RequestUpdate` -- parse the input blob (a send buffer),
    /// fold it into the renderer state, write the reply blob (a receive buffer),
    /// and advance one render frame (routing its output to the device session).
    fn request_update(&mut self, ctx: &ServiceContext) -> ServiceReply {
        // The input blob is the first send buffer, resolved from real guest memory
        // by the CPU<->service bridge (`send_data`) -- like every other buffer-taking
        // service. `self.memory` is the audio-output backing (the unbound
        // `NullAudioMemory` placeholder host-side), NOT the IPC buffers, so reading
        // the blob from it yielded zeros and rejected every update (`InvalidUpdateInfo`).
        let input = ctx.request.send_data.first().map_or(&[][..], Vec::as_slice);
        let output_len = ctx
            .request
            .out_buffer(0)
            .map_or(0, |(_, size)| usize::try_from(size).unwrap_or(0));
        let mut output = vec![0u8; output_len];

        match self.system.update(input, &mut output) {
            Ok(()) => {
                // Only render automatically when started AND in Auto execution mode
                // (Manual mode renders explicitly via cmd 11 `ExecuteAudioRenderer`;
                // rendering unconditionally caused double-speed audio in Manual mode
                // and stray renders while Stopped).
                if self.system.is_active() && self.execution_mode == ExecutionMode::Auto {
                    self.render_frame();
                }
                // The reply blob goes back through the bridge into the guest's
                // receive buffer. The system event is driven on `Start` and on
                // each 5 ms renderer tick so guest audio threads pace properly
                // instead of spinning at 0 ms.
                ServiceReply {
                    recv_data: output,
                    ..ServiceReply::ok(vec![])
                }
            }
            Err(_) => ServiceReply::err(rc::INVALID_UPDATE_INFO),
        }
    }

    /// Renders one frame (executing sinks, 5.1->stereo downmix, and upsampling)
    /// and, if playback is active, queues its interleaved PCM16 output to the
    /// device session.
    fn render_frame(&mut self) {
        let mix = self.system.render_device_output(self.memory.as_ref());
        if tracing::enabled!(tracing::Level::DEBUG) && self.next_buffer_tag % 500 == 0 {
            let active_voices: Vec<_> = self
                .system
                .voices()
                .iter()
                .enumerate()
                .filter(|(_, v)| v.in_use)
                .take(8)
                .map(|(i, v)| {
                    let mut sample_head = [0u8; 8];
                    if let Some(wb) = v.wave_buffers.iter().find(|w| w.address != 0) {
                        self.memory.read(wb.address, &mut sample_head);
                    }
                    format!(
                        "v{i}(st={:?},fmt={:?},sr={},ch={},p={:.2},vol={:.2},mix={},spl={},valid={:?},wbc={},played={},head={:02x?})",
                        v.play_state,
                        v.sample_format,
                        v.sample_rate,
                        v.channel_count,
                        v.pitch,
                        v.volume,
                        v.mix_id,
                        v.splitter_id,
                        v.wave_buffer_valid,
                        v.wave_buffers_count,
                        v.played_sample_count,
                        sample_head,
                    )
                })
                .collect();
            let active_effects: Vec<_> = self
                .system
                .effects()
                .iter()
                .enumerate()
                .filter(|(_, e)| e.is_active())
                .map(|(i, e)| format!("e{i}({:?},mix={})", e.effect_type, e.mix_id))
                .collect();
            let active_mixes: Vec<_> = self
                .system
                .mixes()
                .iter()
                .enumerate()
                .filter(|(_, m)| m.is_used)
                .map(|(i, m)| {
                    format!(
                        "m{i}(vol={:.2},bufs={},dst={},spl={})",
                        m.volume, m.buffer_count, m.destination_mix_id, m.destination_splitter_id
                    )
                })
                .collect();
            let peak = mix
                .iter()
                .flat_map(|ch| ch.iter())
                .fold(0.0f32, |acc, &s| acc.max(s.abs()));
            tracing::debug!(
                tag = self.next_buffer_tag,
                peak,
                ?active_voices,
                ?active_effects,
                ?active_mixes,
                "AudioRenderer frame snapshot"
            );
        }
        self.push_output(&mix);
    }

    /// Interleaves the final mix buffers to stereo PCM16 (duplicating mono to
    /// both channels and downmixing quad/5.1 cleanly so center/surround channels
    /// are never dropped), applies a transparent `-0.5 dBFS` `C^1` soft-knee
    /// peak safety limiter so loud multi-channel transients never hard-clip,
    /// and queues them on the output session.
    fn push_output(&mut self, mix: &[Vec<f32>]) {
        let Some(session) = self.session.clone() else {
            return;
        };
        if mix.is_empty() {
            return;
        }
        let mut downmixed_l: Vec<f32>;
        let mut downmixed_r: Vec<f32>;
        let inputs: Vec<&[f32]> = match mix.len() {
            1 => vec![mix[0].as_slice(), mix[0].as_slice()],
            4 => {
                // Quad (FL, FR, RL, RR) -> stereo with -3 dB surround fold.
                let n = mix.iter().map(Vec::len).min().unwrap_or(0);
                let s = core::f32::consts::FRAC_1_SQRT_2;
                downmixed_l = Vec::with_capacity(n);
                downmixed_r = Vec::with_capacity(n);
                for i in 0..n {
                    downmixed_l.push(mix[2][i].mul_add(s, mix[0][i]));
                    downmixed_r.push(mix[3][i].mul_add(s, mix[1][i]));
                }
                vec![downmixed_l.as_slice(), downmixed_r.as_slice()]
            }
            6.. => {
                // 5.1 (FL, FR, FC, LFE, RL, RR) -> ITU-R BS.775 stereo downmix.
                let n = mix.iter().take(6).map(Vec::len).min().unwrap_or(0);
                let s = core::f32::consts::FRAC_1_SQRT_2;
                downmixed_l = Vec::with_capacity(n);
                downmixed_r = Vec::with_capacity(n);
                for i in 0..n {
                    let fc = mix[2][i] * s;
                    downmixed_l.push(mix[4][i].mul_add(s, mix[0][i] + fc));
                    downmixed_r.push(mix[5][i].mul_add(s, mix[1][i] + fc));
                }
                vec![downmixed_l.as_slice(), downmixed_r.as_slice()]
            }
            _ => mix
                .iter()
                .take(OUTPUT_CHANNEL_COUNT)
                .map(Vec::as_slice)
                .collect(),
        };
        let limited: Vec<Vec<f32>> = inputs
            .iter()
            .map(|ch| ch.iter().copied().map(soft_limit_mix_sample).collect())
            .collect();
        let limited_refs: Vec<&[f32]> = limited.iter().map(Vec::as_slice).collect();
        let interleaved = interleave_pcm16(&limited_refs, OUTPUT_CHANNEL_COUNT);
        let mut data = Vec::with_capacity(interleaved.len() * 2);
        for sample in interleaved {
            data.extend_from_slice(&sample.to_le_bytes());
        }
        let data_size = u64::try_from(data.len()).unwrap_or(0);
        self.next_buffer_tag += 1;
        // `data_pointer` is a non-zero sentinel so the session uses the host-side
        // `data` directly instead of reading guest memory.
        let mut buffer = AudioBuffer {
            buffer_tag: self.next_buffer_tag,
            data_pointer: 1,
            data_size,
            played_timestamp: 0,
            data,
        };
        session.register_buffer(&mut buffer);
        session.queue_buffer(buffer);
    }

    /// Command 5: `Start` -- mark the renderer active, open the output session
    /// on the first start, and signal the system event immediately so any
    /// audio worker thread waiting on `QuerySystemEvent` before its first
    /// `RequestUpdate` wakes up (matching C# `AudioRenderSystem.SendCommands`).
    fn start(&mut self) {
        self.system.set_active(true);
        self.active_flag.store(true, Ordering::Release);
        if let Some(session) = &self.session {
            // Restarting after a prior `Stop` must call `session.start()` again;
            // skipping this branch permanently silenced audio after any Stop->Start.
            session.start();
        } else {
            let channels = u32::try_from(OUTPUT_CHANNEL_COUNT).unwrap_or(2);
            let output_rate = if matches!(self.system.sample_count(), 40 | 80 | 160) {
                ryujinx_audio::constants::TARGET_SAMPLE_RATE
            } else {
                self.system.sample_rate()
            };
            if let Ok(session) = self.driver.open_device_session(
                Direction::Output,
                Arc::clone(&self.memory),
                SampleFormat::PcmInt16,
                output_rate,
                channels,
            ) {
                session.start();
                self.session = Some(session);
            }
        }
        self.system_event.signal();
    }

    /// Command 6: `Stop` -- mark the renderer inactive and stop the session.
    fn stop(&mut self) {
        self.active_flag.store(false, Ordering::Release);
        self.system.set_active(false);
        if let Some(session) = &self.session {
            session.stop();
        }
    }
}

impl IpcService for AudioRenderer {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetSampleRate.
            0 => ServiceReply::ok(self.system.sample_rate().to_le_bytes().to_vec()),
            // GetSampleCount.
            1 => {
                let count = u32::try_from(self.system.sample_count()).unwrap_or(0);
                ServiceReply::ok(count.to_le_bytes().to_vec())
            }
            // GetMixBufferCount.
            2 => {
                let count = u32::try_from(self.system.mix_buffer_count()).unwrap_or(0);
                ServiceReply::ok(count.to_le_bytes().to_vec())
            }
            // GetState: 0 = Started, 1 = Stopped.
            3 => {
                let state = u32::from(!self.system.is_active());
                ServiceReply::ok(state.to_le_bytes().to_vec())
            }
            // RequestUpdate / RequestUpdateAuto.
            4 | 10 => self.request_update(ctx),
            // Start.
            5 => {
                self.start();
                ServiceReply::ok(vec![])
            }
            // Stop.
            6 => {
                self.stop();
                ServiceReply::ok(vec![])
            }
            // QuerySystemEvent -> a copy handle to the per-frame event.
            7 => {
                self.pending_events.push(self.system_event.clone());
                ServiceReply::ok(vec![])
            }
            // SetRenderingTimeLimit.
            8 => {
                if ctx.input.len() >= 4 {
                    self.rendering_time_limit =
                        u32::from_le_bytes(ctx.input[0..4].try_into().unwrap_or([0; 4]));
                }
                ServiceReply::ok(vec![])
            }
            // GetRenderingTimeLimit.
            9 => ServiceReply::ok(self.rendering_time_limit.to_le_bytes().to_vec()),
            // ExecuteAudioRenderer (manual-execution render tick).
            11 => {
                self.render_frame();
                ServiceReply::ok(vec![])
            }
            // SetVoiceDropParameter (15.0.0+).
            12 => {
                if ctx.input.len() >= 4 {
                    self.voice_drop_parameter =
                        f32::from_le_bytes(ctx.input[0..4].try_into().unwrap_or([0; 4]));
                }
                ServiceReply::ok(vec![])
            }
            // GetVoiceDropParameter (15.0.0+).
            13 => ServiceReply::ok(self.voice_drop_parameter.to_le_bytes().to_vec()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// A virtual output device entry exposed by [`AudioDevice`], mirroring C#
/// `VirtualDevice` + per-session volume state.
struct VirtualDeviceEntry {
    name: &'static str,
    is_external_output: bool,
    is_usb: bool,
    volume: f32,
}

impl VirtualDeviceEntry {
    const fn output_device_name(&self) -> &'static str {
        if self.is_external_output {
            "AudioExternalOutput"
        } else {
            self.name
        }
    }
}

/// An `IAudioDevice` instance: device enumeration, volume tracking, and
/// notification event queries. Mirrors C# `AudioDevice`.
pub struct AudioDevice {
    devices: [VirtualDeviceEntry; 5],
    driver: Option<Arc<dyn HardwareDeviceDriver>>,
    is_usb_device_supported: bool,
    auto_tune_enabled: bool,
    /// System / input / output device-change events handed to the guest.
    audio_event: ServiceEvent,
    audio_input_event: ServiceEvent,
    audio_output_event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
}

impl AudioDevice {
    /// The active output device this HLE renderer exposes (mirrors C#
    /// `VirtualDeviceSessionRegistry.ActiveDevice`).
    const ACTIVE_DEVICE_NAME: &'static str = "AudioTvOutput";

    fn new(revision: i32, driver: Option<Arc<dyn HardwareDeviceDriver>>) -> Self {
        let mut info = BehaviourInfo::new();
        info.set_user_revision(revision);
        Self {
            devices: [
                VirtualDeviceEntry {
                    name: "AudioStereoJackOutput",
                    is_external_output: true,
                    is_usb: false,
                    volume: 1.0,
                },
                VirtualDeviceEntry {
                    name: "AudioBuiltInSpeakerOutput",
                    is_external_output: false,
                    is_usb: false,
                    volume: 1.0,
                },
                VirtualDeviceEntry {
                    name: "AudioTvOutput",
                    is_external_output: false,
                    is_usb: false,
                    volume: 1.0,
                },
                VirtualDeviceEntry {
                    name: "AudioUsbDeviceOutput",
                    is_external_output: true,
                    is_usb: true,
                    volume: 1.0,
                },
                VirtualDeviceEntry {
                    name: "AudioExternalOutput",
                    is_external_output: true,
                    is_usb: false,
                    volume: 1.0,
                },
            ],
            driver,
            is_usb_device_supported: info.is_audio_usb_device_output_supported(),
            auto_tune_enabled: false,
            audio_event: ServiceEvent::new(),
            audio_input_event: ServiceEvent::new(),
            audio_output_event: ServiceEvent::new(),
            pending_events: Vec::new(),
        }
    }

    fn list_devices(&self, ctx: &ServiceContext, output_names: bool) -> ServiceReply {
        let out_len = ctx
            .request
            .out_buffer(0)
            .map_or(0, |(_, size)| usize::try_from(size).unwrap_or(0));
        let max_count = out_len / DEVICE_NAME_SIZE;
        let mut count = 0u32;
        let mut recv_data = Vec::new();

        for device in &self.devices {
            if !self.is_usb_device_supported && device.is_usb {
                continue;
            }
            if usize::try_from(count).unwrap_or(usize::MAX) >= max_count {
                break;
            }
            let name = if output_names {
                device.output_device_name()
            } else {
                device.name
            };
            recv_data.extend_from_slice(&encode_device_name(name, DEVICE_NAME_SIZE));
            count += 1;
        }

        ServiceReply {
            recv_data,
            ..ServiceReply::ok(count.to_le_bytes().to_vec())
        }
    }

    fn active_device_name(ctx: &ServiceContext) -> ServiceReply {
        let out_len = ctx
            .request
            .out_buffer(0)
            .map_or(0, |(_, size)| usize::try_from(size).unwrap_or(0));
        let recv_data = encode_device_name(Self::ACTIVE_DEVICE_NAME, out_len.min(DEVICE_NAME_SIZE));
        ServiceReply {
            recv_data,
            ..ServiceReply::ok(vec![])
        }
    }

    fn find_device_index(&self, name: &str, ignore_rev_limitation: bool) -> Option<usize> {
        self.devices.iter().position(|d| {
            d.name == name && (ignore_rev_limitation || self.is_usb_device_supported || !d.is_usb)
        })
    }

    fn set_volume(&mut self, ctx: &ServiceContext) -> ServiceReply {
        if ctx.input.len() >= 4 {
            let volume = f32::from_le_bytes(ctx.input[0..4].try_into().unwrap_or([0; 4]));
            if let Some(raw_name) = ctx.request.send_data.first() {
                let name = decode_device_name(raw_name);
                if let Some(mut idx) = self.find_device_index(name, true) {
                    if !self.is_usb_device_supported && self.devices[idx].is_usb {
                        idx = 0;
                    }
                    self.devices[idx].volume = volume;
                    if self.devices[idx].name == Self::ACTIVE_DEVICE_NAME {
                        if let Some(ref drv) = self.driver {
                            drv.set_volume(volume);
                        }
                    }
                }
            }
        }
        ServiceReply::ok(vec![])
    }

    fn get_volume(&self, ctx: &ServiceContext) -> ServiceReply {
        let volume = ctx.request.send_data.first().map_or(1.0f32, |raw_name| {
            let name = decode_device_name(raw_name);
            self.find_device_index(name, false)
                .map_or(0.0f32, |idx| self.devices[idx].volume)
        });
        ServiceReply::ok(volume.to_le_bytes().to_vec())
    }
}

impl IpcService for AudioDevice {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // ListAudioDeviceName / ListAudioDeviceNameAuto.
            0 | 6 => self.list_devices(ctx, false),
            // SetAudioDeviceOutputVolume / SetAudioDeviceOutputVolumeAuto.
            1 | 7 => self.set_volume(ctx),
            // GetAudioDeviceOutputVolume / GetAudioDeviceOutputVolumeAuto.
            2 | 8 => self.get_volume(ctx),
            // GetActiveAudioDeviceName / *Auto / GetActiveAudioOutputDeviceName (13.0.0+).
            3 | 10 | 13 => Self::active_device_name(ctx),
            // QueryAudioDeviceSystemEvent.
            4 => {
                self.pending_events.push(self.audio_event.clone());
                ServiceReply::ok(vec![])
            }
            // GetActiveChannelCount -> stereo.
            5 => {
                let channels = u32::try_from(OUTPUT_CHANNEL_COUNT).unwrap_or(2);
                ServiceReply::ok(channels.to_le_bytes().to_vec())
            }
            // QueryAudioDeviceInputEvent (3.0.0+) / AcquireAudioInputDeviceNotification (17.0.0+).
            11 | 15 => {
                self.pending_events.push(self.audio_input_event.clone());
                ServiceReply::ok(vec![])
            }
            // QueryAudioDeviceOutputEvent (3.0.0+) / AcquireAudioOutputDeviceNotification (17.0.0+).
            12 | 17 => {
                self.pending_events.push(self.audio_output_event.clone());
                ServiceReply::ok(vec![])
            }
            // ListAudioOutputDeviceName (13.0.0+).
            14 => self.list_devices(ctx, true),
            // ReleaseAudioInputDeviceNotification / ReleaseAudioOutputDeviceNotification (17.0.0+).
            16 | 18 => ServiceReply::ok(vec![]),
            // SetAudioDeviceOutputVolumeAutoTuneEnabled (18.0.0+).
            19 => {
                if let Some(&b) = ctx.input.first() {
                    self.auto_tune_enabled = b != 0;
                }
                ServiceReply::ok(vec![])
            }
            // IsAudioDeviceOutputVolumeAutoTuneEnabled (18.0.0+).
            20 => ServiceReply::ok(vec![u8::from(self.auto_tune_enabled)]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// Shared table of live `AudioRenderer` sessions for the host tick hook to
/// signal their `QuerySystemEvent` handles every audio frame (~5 ms).
pub type RendererEventTable = Arc<Mutex<Vec<(Arc<AtomicBool>, ServiceEvent)>>>;

/// The `audren:u` service: `IAudioRendererManager`. Mirrors C#
/// `IAudioRendererManager`.
pub struct AudioRendererManager {
    driver: Arc<dyn HardwareDeviceDriver>,
    memory: Arc<dyn AudioMemoryManager>,
    active_renderers: RendererEventTable,
    pending: Vec<Box<dyn IpcService>>,
}

impl AudioRendererManager {
    /// Creates the manager over the host audio `driver` (used to open each
    /// renderer's output session) and the guest-memory accessor the renderers use
    /// to read voice data and the update blobs.
    #[must_use]
    pub fn new(driver: Arc<dyn HardwareDeviceDriver>, memory: Arc<dyn AudioMemoryManager>) -> Self {
        Self {
            driver,
            memory,
            active_renderers: Arc::new(Mutex::new(Vec::new())),
            pending: Vec::new(),
        }
    }

    /// Creates a manager sharing an existing [`RendererEventTable`] so sessions
    /// opened via Switch 2 `aud:u` share the exact same host 5 ms pacing hook.
    #[must_use]
    pub fn with_shared_renderers(
        driver: Arc<dyn HardwareDeviceDriver>,
        memory: Arc<dyn AudioMemoryManager>,
        active_renderers: RendererEventTable,
    ) -> Self {
        Self {
            driver,
            memory,
            active_renderers,
            pending: Vec::new(),
        }
    }

    /// Clones the shared live-renderer table for [`AudioUserService`] (`aud:u`).
    #[must_use]
    pub fn shared_renderers(&self) -> RendererEventTable {
        Arc::clone(&self.active_renderers)
    }

    /// Returns a host-side per-tick callback (for [`crate::sf::server::ServerManager::register_tick_hook`])
    /// that signals `QuerySystemEvent` for every started [`AudioRenderer`] and
    /// prunes closed sessions (mirrors C# `AudioRendererManager.Worker`).
    pub fn tick_hook(&self) -> Box<dyn FnMut() + Send> {
        let renderers = Arc::clone(&self.active_renderers);
        Box::new(move || {
            let mut list = renderers.lock();
            list.retain(|(active, _)| Arc::strong_count(active) > 1);
            for (active, event) in list.iter() {
                if active.load(Ordering::Acquire) {
                    event.signal();
                }
            }
        })
    }

    /// Command 0: `OpenAudioRenderer` -- create an `IAudioRenderer` for the
    /// configuration in the request (the work-buffer handle and process handle
    /// are accepted but unused, as the HLE renderer keeps its state host-side).
    fn open_audio_renderer(&mut self, ctx: &ServiceContext) -> ServiceReply {
        let Some(config) = AudioRendererConfiguration::from_bytes(ctx.input) else {
            return ServiceReply::err(INVALID_REQUEST);
        };
        if !config.is_sample_rate_valid() {
            return ServiceReply::err(rc::OPERATION_FAILED);
        }
        let system_event = ServiceEvent::new();
        let active_flag = Arc::new(AtomicBool::new(false));
        self.active_renderers
            .lock()
            .push((Arc::clone(&active_flag), system_event.clone()));
        self.pending.push(Box::new(AudioRenderer {
            system: AudioRenderSystem::new(&config),
            memory: Arc::clone(&self.memory),
            driver: Arc::clone(&self.driver),
            session: None,
            next_buffer_tag: 0,
            system_event,
            active_flag,
            pending_events: Vec::new(),
            execution_mode: config.execution_mode,
            rendering_time_limit: 100,
            voice_drop_parameter: 1.0,
        }));
        ServiceReply::ok(vec![])
    }

    /// Command 1: `GetWorkBufferSize` -- the buffer size the guest must allocate
    /// for the configuration.
    fn get_work_buffer_size(ctx: &ServiceContext) -> ServiceReply {
        let Some(config) = AudioRendererConfiguration::from_bytes(ctx.input) else {
            return ServiceReply::err(INVALID_REQUEST);
        };
        let size = AudioRenderSystem::work_buffer_size(&config);
        ServiceReply::ok(size.to_le_bytes().to_vec())
    }

    /// Command 2/4: `GetAudioDeviceService` / `GetAudioDeviceServiceWithRevisionInfo`
    /// -- create an `IAudioDevice`.
    fn get_audio_device_service(&mut self, ctx: &ServiceContext) -> ServiceReply {
        let revision = if ctx.command_id == 4 && ctx.input.len() >= 12 {
            i32::from_le_bytes(ctx.input[8..12].try_into().unwrap_or([0; 4]))
        } else {
            BehaviourInfo::revision_magic(1)
        };
        self.pending.push(Box::new(AudioDevice::new(
            revision,
            Some(Arc::clone(&self.driver)),
        )));
        ServiceReply::ok(vec![])
    }
}

impl IpcService for AudioRendererManager {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        tracing::debug!(
            cmd = ctx.command_id,
            in_len = ctx.input.len(),
            in_hex = format_args!("{:02x?}", &ctx.input[..ctx.input.len().min(32)]),
            "AudioRendererManager dispatch"
        );
        match ctx.command_id {
            0 | 3 => self.open_audio_renderer(ctx),
            1 => Self::get_work_buffer_size(ctx),
            2 | 4 => self.get_audio_device_service(ctx),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// Switch 2 (`Ounce`) unified user audio entrypoint (`aud:u`).
///
/// Vends the per-subsystem audio managers on plain CMIF commands:
/// - `0`: `IAudioInManager` (`audin:u`)
/// - `1`: `IAudioOutManager` (`audout:u`)
/// - `2`: `IAudioRendererManager` (`audren:u`)
pub struct AudioUserService {
    driver: Arc<dyn HardwareDeviceDriver>,
    memory: Arc<dyn AudioMemoryManager>,
    active_renderers: RendererEventTable,
    pending: Vec<Box<dyn IpcService>>,
}

impl AudioUserService {
    /// Creates `aud:u` sharing the host audio driver, guest memory accessor,
    /// and live audio-renderer event table with `audren:u`.
    #[must_use]
    pub fn new(
        driver: Arc<dyn HardwareDeviceDriver>,
        memory: Arc<dyn AudioMemoryManager>,
        active_renderers: RendererEventTable,
    ) -> Self {
        Self {
            driver,
            memory,
            active_renderers,
            pending: Vec::new(),
        }
    }
}

impl IpcService for AudioUserService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        tracing::debug!(
            cmd = ctx.command_id,
            in_len = ctx.input.len(),
            in_hex = format_args!("{:02x?}", &ctx.input[..ctx.input.len().min(32)]),
            "aud:u dispatch"
        );
        match ctx.command_id {
            0 => {
                let in_driver: Arc<dyn HardwareDeviceDriver> =
                    if self.driver.supports_direction(Direction::Input) {
                        Arc::clone(&self.driver)
                    } else {
                        Arc::new(DummyHardwareDeviceDriver::new_paced())
                    };
                self.pending
                    .push(Box::new(crate::services::audio_in::AudioInManager::new(
                        in_driver,
                        Arc::clone(&self.memory),
                    )));
                ServiceReply::ok(vec![])
            }
            1 => {
                self.pending
                    .push(Box::new(crate::services::audio_out::AudioOutManager::new(
                        Arc::clone(&self.driver),
                        Arc::clone(&self.memory),
                    )));
                ServiceReply::ok(vec![])
            }
            2 => {
                self.pending
                    .push(Box::new(AudioRendererManager::with_shared_renderers(
                        Arc::clone(&self.driver),
                        Arc::clone(&self.memory),
                        Arc::clone(&self.active_renderers),
                    )));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// Transparent `-0.5 dBFS` `C^1`-continuous soft-knee safety limiter for
/// `i16`-scaled `AudioRenderer` mix-buffer samples.
///
/// Leaves all normal audio within `[-30900, 30900]` (`94.3%` full scale)
/// bit-exact untouched while smoothly curving louder transients and 5.1-to-stereo
/// downmix peaks asymptotically into `[-32700, 32700]` so digital hard-clipping
/// never occurs at the PCM16 output rail.
#[inline]
fn soft_limit_mix_sample(sample: f32) -> f32 {
    const KNEE: f32 = 30_900.0;
    const HEADROOM: f32 = 1_800.0;
    if !sample.is_finite() {
        return 0.0;
    }
    let abs = sample.abs();
    if abs <= KNEE {
        return sample;
    }
    let limited = HEADROOM.mul_add(((abs - KNEE) / HEADROOM).tanh(), KNEE);
    limited.min(KNEE + HEADROOM).copysign(sample)
}

#[cfg(test)]
mod tests {
    use super::AudioRendererManager;
    use crate::sf::cmif::{self, CmifOutHeader};
    use crate::sf::hipc::{HipcBufferDescriptor, HipcMessage};
    use crate::sf::server::{SM_HANDLE, ServerManager, service_name};
    use parking_lot::Mutex;
    use ryujinx_audio::backends::DummyHardwareDeviceDriver;
    use ryujinx_audio::common::{AudioBuffer, SampleFormat};
    use ryujinx_audio::integration::{
        AudioError, AudioMemoryManager, Direction, HardwareDeviceDriver, HardwareDeviceSession,
        ResetEvent,
    };
    use ryujinx_audio::renderer::parameter::{
        AudioRendererConfiguration, ExecutionMode, MixParameter, RenderingDevice, UpdateDataHeader,
    };
    use ryujinx_audio::renderer::server::behaviour::BehaviourInfo;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn dummy_driver() -> Arc<dyn HardwareDeviceDriver> {
        Arc::new(DummyHardwareDeviceDriver::new())
    }

    /// A test driver whose sessions accumulate the byte size of every queued
    /// buffer, so a test can assert that rendered frames reached the device.
    struct CountingDriver {
        queued_bytes: Arc<AtomicU64>,
        event: Arc<ResetEvent>,
    }

    struct CountingSession {
        queued_bytes: Arc<AtomicU64>,
    }

    impl HardwareDeviceDriver for CountingDriver {
        fn open_device_session(
            &self,
            _direction: Direction,
            _memory_manager: Arc<dyn AudioMemoryManager>,
            _sample_format: SampleFormat,
            _sample_rate: u32,
            _channel_count: u32,
        ) -> Result<Arc<dyn HardwareDeviceSession>, AudioError> {
            Ok(Arc::new(CountingSession {
                queued_bytes: Arc::clone(&self.queued_bytes),
            }))
        }
        fn update_required_event(&self) -> Arc<ResetEvent> {
            Arc::clone(&self.event)
        }
        fn pause_event(&self) -> Arc<ResetEvent> {
            Arc::clone(&self.event)
        }
        fn supports_direction(&self, _direction: Direction) -> bool {
            true
        }
        fn supports_sample_rate(&self, _sample_rate: u32) -> bool {
            true
        }
        fn supports_sample_format(&self, _sample_format: SampleFormat) -> bool {
            true
        }
        fn supports_channel_count(&self, _channel_count: u32) -> bool {
            true
        }
        fn volume(&self) -> f32 {
            1.0
        }
        fn set_volume(&self, _volume: f32) {}
    }

    impl HardwareDeviceSession for CountingSession {
        fn register_buffer(&self, _buffer: &mut AudioBuffer) -> bool {
            true
        }
        fn unregister_buffer(&self, _buffer: &AudioBuffer) {}
        fn queue_buffer(&self, buffer: AudioBuffer) {
            self.queued_bytes
                .fetch_add(buffer.data_size, Ordering::AcqRel);
        }
        fn was_buffer_fully_consumed(&self, _buffer: &AudioBuffer) -> bool {
            true
        }
        fn set_volume(&self, _volume: f32) {}
        fn get_volume(&self) -> f32 {
            1.0
        }
        fn get_played_sample_count(&self) -> u64 {
            0
        }
        fn start(&self) {}
        fn stop(&self) {}
        fn prepare_to_close(&self) {}
    }

    struct FlatMemory(Mutex<Vec<u8>>);
    impl AudioMemoryManager for FlatMemory {
        fn read(&self, address: u64, data: &mut [u8]) {
            let start = usize::try_from(address).unwrap();
            data.copy_from_slice(&self.0.lock()[start..start + data.len()]);
        }
        fn write(&self, address: u64, data: &[u8]) {
            let start = usize::try_from(address).unwrap();
            self.0.lock()[start..start + data.len()].copy_from_slice(data);
        }
    }

    fn config() -> AudioRendererConfiguration {
        AudioRendererConfiguration {
            sample_rate: 48000,
            sample_count: 240,
            mix_buffer_count: 2,
            sub_mix_buffer_count: 0,
            voice_count: 0,
            sink_count: 0,
            effect_count: 0,
            performance_metric_frames_count: 0,
            voice_drop_enabled: false,
            rendering_device: RenderingDevice::Dsp,
            execution_mode: ExecutionMode::Auto,
            splitter_count: 0,
            splitter_destination_count: 0,
            external_context_size: 0,
            revision: BehaviourInfo::revision_magic(15),
        }
    }

    /// A minimal `RequestUpdate` input blob for the empty (0-voice/effect/sink,
    /// 1-mix) config: header + behaviour + one mix (with REV7+ dirty header) + performance.
    fn update_blob(revision: i32) -> Vec<u8> {
        let mut info = BehaviourInfo::new();
        info.set_user_revision(revision);
        let dirty_mix = info.is_mix_in_parameter_dirty_only_update_supported();

        let mut header = UpdateDataHeader::new(revision);
        header.behaviour_size = 16;
        header.mixes_size = u32::try_from(if dirty_mix {
            32 + MixParameter::SIZE
        } else {
            MixParameter::SIZE
        })
        .unwrap();
        header.performance_buffer_size = 16;

        let mut blob = Vec::new();
        blob.extend_from_slice(&header.to_bytes());
        let mut behaviour = [0u8; 16];
        behaviour[0..4].copy_from_slice(&revision.to_le_bytes());
        blob.extend_from_slice(&behaviour);
        if dirty_mix {
            let mut dirty_hdr = [0u8; 32];
            dirty_hdr[4..8].copy_from_slice(&1u32.to_le_bytes());
            blob.extend_from_slice(&dirty_hdr);
        }
        blob.extend_from_slice(&MixParameter::default().to_bytes());
        blob.extend_from_slice(&[0u8; 16]);
        let total = u32::try_from(blob.len()).unwrap();
        blob[60..64].copy_from_slice(&total.to_le_bytes());
        blob
    }

    fn req(command_id: u32, args: &[u8]) -> Vec<u8> {
        HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(command_id, args),
            ..HipcMessage::default()
        }
        .encode()
    }

    fn buf(address: u64, size: u64) -> HipcBufferDescriptor {
        HipcBufferDescriptor {
            address,
            size,
            mode: 0,
        }
    }

    fn out_result(reply: &[u8]) -> u32 {
        CmifOutHeader::parse(&HipcMessage::parse(reply).unwrap().raw_data)
            .unwrap()
            .result
    }

    fn out_u32(reply: &[u8]) -> u32 {
        u32::from_le_bytes(
            HipcMessage::parse(reply).unwrap().raw_data[16..20]
                .try_into()
                .unwrap(),
        )
    }

    /// E2E: a guest opens `audren:u`, sizes the work buffer, opens a renderer,
    /// queries it, runs a `RequestUpdate`, and starts/stops -- all over the full
    /// sm -> service -> sub-object IPC path.
    #[test]
    fn guest_drives_audio_renderer_over_ipc() {
        let memory: Arc<dyn AudioMemoryManager> =
            Arc::new(FlatMemory(Mutex::new(vec![0u8; 0x10_000])));
        let mut server = ServerManager::new();
        server.register_service(
            "audren:u",
            Box::new(AudioRendererManager::new(
                dummy_driver(),
                Arc::clone(&memory),
            )),
        );

        // 1) Obtain audren:u.
        let get = req(1, &service_name("audren:u").to_le_bytes());
        let audren = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];

        // 2) GetWorkBufferSize(config) -> non-zero, page-aligned.
        let reply = server
            .process(audren, &req(1, &config().to_bytes()))
            .unwrap();
        assert_eq!(out_result(&reply), 0);
        let size = u64::from_le_bytes(
            HipcMessage::parse(&reply).unwrap().raw_data[16..24]
                .try_into()
                .unwrap(),
        );
        assert!(size > 0 && size % 0x1000 == 0);

        // 3) OpenAudioRenderer(config) -> IAudioRenderer handle.
        let reply = server
            .process(audren, &req(0, &config().to_bytes()))
            .unwrap();
        assert_eq!(out_result(&reply), 0);
        let renderer = HipcMessage::parse(&reply).unwrap().move_handles[0];
        assert_ne!(renderer, audren);

        // 4) Getters.
        assert_eq!(
            out_u32(&server.process(renderer, &req(0, &[])).unwrap()),
            48_000
        );
        assert_eq!(
            out_u32(&server.process(renderer, &req(1, &[])).unwrap()),
            240
        );
        assert_eq!(out_u32(&server.process(renderer, &req(2, &[])).unwrap()), 2);

        // 5) Start -> State == 0 (Started).
        assert_eq!(
            out_result(&server.process(renderer, &req(5, &[])).unwrap()),
            0
        );
        assert_eq!(out_u32(&server.process(renderer, &req(3, &[])).unwrap()), 0);

        // 6) RequestUpdate: the input blob arrives as a send buffer (the bridge
        //    resolves it into `send_data`); the reply blob comes back in recv_data.
        let blob = update_blob(BehaviourInfo::revision_magic(15));
        let update = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(4, &[]),
            recv_buffers: vec![buf(0x4000, 0x2000)],
            ..HipcMessage::default()
        }
        .encode();
        let reply = server
            .process_with_send_buffers(renderer, &update, vec![blob], None)
            .unwrap();
        assert_eq!(out_result(&reply.reply), 0);
        // The reply blob's header was written (revision echoed at offset 0).
        assert_eq!(
            i32::from_le_bytes(reply.recv_data[0..4].try_into().unwrap()),
            BehaviourInfo::revision_magic(15)
        );

        // 7) QuerySystemEvent -> a copy handle.
        let reply = server.process(renderer, &req(7, &[])).unwrap();
        assert_eq!(HipcMessage::parse(&reply).unwrap().copy_handles.len(), 1);

        // 8) Stop -> State == 1 (Stopped).
        assert_eq!(
            out_result(&server.process(renderer, &req(6, &[])).unwrap()),
            0
        );
        assert_eq!(out_u32(&server.process(renderer, &req(3, &[])).unwrap()), 1);
    }

    /// After `Start`, a `RequestUpdate` routes its rendered frame to the device
    /// session; before `Start` (no session) nothing is queued.
    #[test]
    fn started_renderer_routes_frames_to_the_device_session() {
        let memory: Arc<dyn AudioMemoryManager> =
            Arc::new(FlatMemory(Mutex::new(vec![0u8; 0x10_000])));
        let queued = Arc::new(AtomicU64::new(0));
        let driver: Arc<dyn HardwareDeviceDriver> = Arc::new(CountingDriver {
            queued_bytes: Arc::clone(&queued),
            event: Arc::new(ResetEvent::new(false)),
        });
        let mut server = ServerManager::new();
        server.register_service(
            "audren:u",
            Box::new(AudioRendererManager::new(driver, Arc::clone(&memory))),
        );

        let get = req(1, &service_name("audren:u").to_le_bytes());
        let audren = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];

        let reply = server
            .process(audren, &req(0, &config().to_bytes()))
            .unwrap();
        let renderer = HipcMessage::parse(&reply).unwrap().move_handles[0];

        let blob = update_blob(BehaviourInfo::revision_magic(15));
        let update = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(4, &[]),
            recv_buffers: vec![buf(0x4000, 0x2000)],
            ..HipcMessage::default()
        }
        .encode();
        let run_update = |server: &mut ServerManager, blob: Vec<u8>| {
            out_result(
                &server
                    .process_with_send_buffers(renderer, &update, vec![blob], None)
                    .unwrap()
                    .reply,
            )
        };

        // Before Start there is no session, so nothing is routed.
        assert_eq!(run_update(&mut server, blob.clone()), 0);
        assert_eq!(queued.load(Ordering::Acquire), 0);

        // Start opens the session; the next RequestUpdate routes one stereo frame
        // of sample_count(240) * 2 channels * 2 bytes = 960 bytes.
        assert_eq!(
            out_result(&server.process(renderer, &req(5, &[])).unwrap()),
            0
        );
        assert_eq!(run_update(&mut server, blob), 0);
        assert_eq!(queued.load(Ordering::Acquire), 960);
    }

    #[test]
    fn open_renderer_rejects_bad_sample_rate() {
        let memory: Arc<dyn AudioMemoryManager> =
            Arc::new(FlatMemory(Mutex::new(vec![0u8; 0x100])));
        let mut server = ServerManager::new();
        server.register_service(
            "audren:u",
            Box::new(AudioRendererManager::new(dummy_driver(), memory)),
        );
        let get = req(1, &service_name("audren:u").to_le_bytes());
        let audren = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];

        let mut bad = config();
        bad.sample_rate = 44_100;
        let reply = server.process(audren, &req(0, &bad.to_bytes())).unwrap();
        assert_ne!(out_result(&reply), 0);
        assert_eq!(
            HipcMessage::parse(&reply).unwrap().move_handles,
            [] as [u32; 0]
        );
    }

    /// `GetAudioDeviceService` and `GetAudioDeviceServiceWithRevisionInfo`
    /// return an `IAudioDevice` supporting FW 13.0.0+ output device listing,
    /// active device queries, volume persistence, and voice-drop parameters.
    #[test]
    fn audio_device_service_answers_queries() {
        let memory: Arc<dyn AudioMemoryManager> =
            Arc::new(FlatMemory(Mutex::new(vec![0u8; 0x1000])));
        let mut server = ServerManager::new();
        server.register_service(
            "audren:u",
            Box::new(AudioRendererManager::new(dummy_driver(), memory)),
        );
        let get = req(1, &service_name("audren:u").to_le_bytes());
        let audren = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];

        // Open with REV10 (13.0.0+, USB supported).
        let mut args = Vec::new();
        args.extend_from_slice(&1u64.to_le_bytes());
        args.extend_from_slice(&BehaviourInfo::revision_magic(10).to_le_bytes());
        let reply = server.process(audren, &req(4, &args)).unwrap();
        let device = HipcMessage::parse(&reply).unwrap().move_handles[0];
        // GetActiveChannelCount -> 2.
        assert_eq!(out_u32(&server.process(device, &req(5, &[])).unwrap()), 2);

        // cmd 14: ListAudioOutputDeviceName -> 5 entries written to recv_data.
        let list_req = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(14, &[]),
            recv_buffers: vec![buf(0x4000, 0x800)],
            ..HipcMessage::default()
        }
        .encode();
        let list_reply = server
            .process_with_send_buffers(device, &list_req, vec![], None)
            .unwrap();
        assert_eq!(out_result(&list_reply.reply), 0);
        assert_eq!(out_u32(&list_reply.reply), 5);
        assert_eq!(list_reply.recv_data.len(), 5 * 0x100);
        assert!(list_reply.recv_data[..0x100].starts_with(b"AudioExternalOutput\0"));
        assert!(list_reply.recv_data[0x200..0x300].starts_with(b"AudioTvOutput\0"));

        // cmd 13: GetActiveAudioOutputDeviceName -> "AudioTvOutput".
        let active_req = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(13, &[]),
            recv_buffers: vec![buf(0x4000, 0x100)],
            ..HipcMessage::default()
        }
        .encode();
        let active_reply = server
            .process_with_send_buffers(device, &active_req, vec![], None)
            .unwrap();
        assert_eq!(out_result(&active_reply.reply), 0);
        assert!(active_reply.recv_data.starts_with(b"AudioTvOutput\0"));

        // Set / Get volume round-trip.
        let mut dev_name = vec![0u8; 0x100];
        dev_name[..13].copy_from_slice(b"AudioTvOutput");
        let set_vol = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(7, &0.5f32.to_le_bytes()),
            send_buffers: vec![buf(0x2000, 0x100)],
            ..HipcMessage::default()
        }
        .encode();
        assert_eq!(
            out_result(
                &server
                    .process_with_send_buffers(device, &set_vol, vec![dev_name.clone()], None)
                    .unwrap()
                    .reply
            ),
            0
        );
        let get_vol = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(8, &[]),
            send_buffers: vec![buf(0x2000, 0x100)],
            ..HipcMessage::default()
        }
        .encode();
        let vol_reply = server
            .process_with_send_buffers(device, &get_vol, vec![dev_name], None)
            .unwrap();
        assert_eq!(out_result(&vol_reply.reply), 0);
        assert_eq!(
            f32::from_bits(out_u32(&vol_reply.reply)).to_bits(),
            0.5f32.to_bits()
        );

        // Renderer cmd 12/13 (Set/GetVoiceDropParameter) + Manager cmd 3.
        let manual = server
            .process(audren, &req(3, &config().to_bytes()))
            .unwrap();
        assert_eq!(out_result(&manual), 0);
        let renderer = HipcMessage::parse(&manual).unwrap().move_handles[0];
        assert_eq!(
            out_result(
                &server
                    .process(renderer, &req(12, &0.75f32.to_le_bytes()))
                    .unwrap()
            ),
            0
        );
        assert_eq!(
            f32::from_bits(out_u32(&server.process(renderer, &req(13, &[])).unwrap())).to_bits(),
            0.75f32.to_bits()
        );
    }

    /// `Start` immediately signals the `QuerySystemEvent` handle, and the
    /// manager's tick hook keeps signaling it while started (stopping once
    /// `Stop` is called) so guest audio threads waiting on the event before
    /// issuing their first `RequestUpdate` never deadlock.
    #[test]
    fn start_and_tick_hook_signal_system_event_until_stopped() {
        let memory: Arc<dyn AudioMemoryManager> =
            Arc::new(FlatMemory(Mutex::new(vec![0u8; 0x1000])));
        let audren = AudioRendererManager::new(dummy_driver(), memory);
        let tick = audren.tick_hook();
        let mut server = ServerManager::new();
        server.register_service("audren:u", Box::new(audren));
        server.register_tick_hook(tick);

        let get = req(1, &service_name("audren:u").to_le_bytes());
        let mgr = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];
        let renderer =
            HipcMessage::parse(&server.process(mgr, &req(0, &config().to_bytes())).unwrap())
                .unwrap()
                .move_handles[0];
        let ev = HipcMessage::parse(&server.process(renderer, &req(7, &[])).unwrap())
            .unwrap()
            .copy_handles[0];

        // Before Start: not signaled, even after ticks.
        server.tick();
        assert_eq!(server.event_is_signaled(ev), Some(false));

        // Start signals immediately so a parked audio thread wakes right away.
        assert_eq!(
            out_result(&server.process(renderer, &req(5, &[])).unwrap()),
            0
        );
        assert_eq!(server.event_is_signaled(ev), Some(true));

        // After guest clears the event, the next host tick signals it again.
        assert!(server.clear_event(ev));
        assert_eq!(server.event_is_signaled(ev), Some(false));
        server.tick();
        assert_eq!(server.event_is_signaled(ev), Some(true));

        // After Stop, ticks no longer signal the event.
        assert_eq!(
            out_result(&server.process(renderer, &req(6, &[])).unwrap()),
            0
        );
        assert!(server.clear_event(ev));
        server.tick();
        assert_eq!(server.event_is_signaled(ev), Some(false));
    }

    #[test]
    fn soft_limiter_preserves_normal_audio_and_prevents_hard_clipping() {
        // Below the -0.5 dBFS knee (30900), audio is bit-exact untouched.
        for s in [-30_900.0f32, -16_384.0, -1.0, 0.0, 1.0, 16_384.0, 30_900.0] {
            assert_eq!(super::soft_limit_mix_sample(s), s);
        }
        // Non-finite samples sanitize cleanly to 0.
        assert_eq!(super::soft_limit_mix_sample(f32::NAN), 0.0);
        assert_eq!(super::soft_limit_mix_sample(f32::INFINITY), 0.0);
        assert_eq!(super::soft_limit_mix_sample(f32::NEG_INFINITY), 0.0);
        // Loud transients / 5.1 downmix peaks compress smoothly without hitting i16 rails.
        let mut prev = 30_900.0f32;
        for peak in [31_500.0f32, 32_768.0, 48_000.0, 100_000.0, 1_000_000.0] {
            let out = super::soft_limit_mix_sample(peak);
            assert!(out >= prev && out <= 32_700.0, "peak={peak} -> out={out}");
            let neg = super::soft_limit_mix_sample(-peak);
            assert_eq!(neg, -out);
            prev = out;
        }
    }
}
