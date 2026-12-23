// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Switch 2 (`Ounce`) system service HLE modules (`chat:u`, `cam:u`, `stpl:u`,
//! `vi2:u`, `auddmg:u`, `audsmx:u`).
//!
//! Reference: public Nintendo `SwitchBrew` `Switch 2: Chat services`,
//! `Switch 2: Camera services`, and `Switch 2: VI2 services` documentation.

use std::sync::Arc;
use std::time::Instant;

use parking_lot::Mutex;
use ryujinx_audio::backends::DummyHardwareDeviceDriver;
use ryujinx_audio::common::{AudioBuffer, SampleFormat};
use ryujinx_audio::integration::{
    AudioMemoryManager, Direction, HardwareDeviceDriver, HardwareDeviceSession,
};

use crate::boot::NullAudioMemory;
use crate::services::UNKNOWN_COMMAND;
use crate::sf::event::ServiceEvent;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// Switch 2 `GameChat` `chat:u` (`nn::chat::IUserService`).
#[derive(Default)]
pub struct ChatUserService {
    pending_objects: Vec<Box<dyn IpcService>>,
}

impl IpcService for ChatUserService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // 0 / 1 OpenUserShim -> IUserShimScopedObject.
            0 | 1 => {
                self.pending_objects
                    .push(Box::new(ChatUserShimScopedObject::default()));
                ServiceReply::ok(vec![])
            }
            // 2 OpenLayoutCustomizationShim -> IUserLayoutCustomizationShimScopedObject.
            2 => {
                self.pending_objects
                    .push(Box::new(ChatLayoutCustomizationShim::default()));
                ServiceReply::ok(vec![])
            }
            // 3 OpenVirtualCameraShim / 4 OpenSelectiveTalkShim -> scoped shim.
            3 | 4 => {
                self.pending_objects
                    .push(Box::new(ChatGenericShimScopedObject));
                ServiceReply::ok(vec![])
            }
            // 10 IsChatting / 70..=72 applet launch preconditions -> u8(0) (not in chat).
            10 | 70..=72 => ServiceReply::ok(vec![0u8]),
            // 11 GetRoomInfo(out buffer<0x1A>) -> zeroed RoomInfo.
            11 => {
                let len = ctx
                    .request
                    .out_buffer(0)
                    .map_or(0, |(_, s)| usize::try_from(s).unwrap_or(0));
                let mut reply = ServiceReply::ok(vec![]);
                if len > 0 {
                    reply.recv_data = vec![0u8; len];
                }
                reply
            }
            // 14 GetLocalCameraImageProcessingMode -> u32(0).
            // 16 GetLocalCameraZoomMagnification -> f32(1.0).
            14 => ServiceReply::ok(0u32.to_le_bytes().to_vec()),
            16 => ServiceReply::ok(1.0f32.to_le_bytes().to_vec()),
            // 12..=13 / 15 / 17 / 20..=25 / 40 / 60..=61 -> empty ok.
            12 | 13 | 15 | 17 | 20..=25 | 40 | 60 | 61 => ServiceReply::ok(vec![]),
            // 51 CalculateRequiredAudioStreamWorkBufferSize -> u64(64 KiB).
            51 => ServiceReply::ok((64u64 * 1024).to_le_bytes().to_vec()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending_objects)
    }
}

/// `nn::chat::IUserShimScopedObject`.
#[derive(Default)]
struct ChatUserShimScopedObject {
    pending_events: Vec<ServiceEvent>,
}

impl IpcService for ChatUserShimScopedObject {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // 1..=8 Event attachment commands -> copy event handle (EventClearMode=0).
            1..=8 => {
                self.pending_events.push(ServiceEvent::new());
                ServiceReply::ok(vec![])
            }
            // 10..=11 / 20..=23 / 30..=31 / 33..=34 / 40 / 50..=51 -> empty ok.
            10 | 11 | 20..=23 | 30 | 31 | 33 | 34 | 40 | 50 | 51 => ServiceReply::ok(vec![]),
            // 32 / 35 / 36 / 37 audio stream counts -> u32(0).
            32 | 35..=37 => ServiceReply::ok(0u32.to_le_bytes().to_vec()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// `nn::chat::IUserLayoutCustomizationShimScopedObject`.
#[derive(Default)]
struct ChatLayoutCustomizationShim {
    pending_events: Vec<ServiceEvent>,
}

impl IpcService for ChatLayoutCustomizationShim {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // 0 Initialize(pid) / 10 / 12 EndFullScreenWithLocalCameraAvailableSection -> ok.
            0 | 10 | 12 => ServiceReply::ok(vec![]),
            // 1 AttachEvent -> copy event handle.
            1 => {
                self.pending_events.push(ServiceEvent::new());
                ServiceReply::ok(vec![])
            }
            // 11 -> u64(0).
            11 => ServiceReply::ok(0u64.to_le_bytes().to_vec()),
            // 13 -> u8(0) + 0x10-byte zeroed struct.
            13 => ServiceReply::ok(vec![0u8; 20]),
            // 20 -> u8(0).
            20 => ServiceReply::ok(vec![0u8]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// Generic scoped shim for `IVirtualCameraShimScopedObject` /
/// `IUserSelectiveTalkShimScopedObject`.
struct ChatGenericShimScopedObject;

impl IpcService for ChatGenericShimScopedObject {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            0..=15 => ServiceReply::ok(vec![]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// Switch 2 USB camera `cam:u` (`nn::camera::GsvRootInterface`).
#[derive(Default)]
pub struct CameraUserService {
    pending_objects: Vec<Box<dyn IpcService>>,
}

impl IpcService for CameraUserService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // 1 -> GsvInterface.
            1 => {
                self.pending_objects
                    .push(Box::new(CameraGsvInterface::default()));
                ServiceReply::ok(vec![])
            }
            601 => ServiceReply::ok(vec![]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending_objects)
    }
}

/// `nn::camera::GsvInterface`.
#[derive(Default)]
struct CameraGsvInterface {
    pending_objects: Vec<Box<dyn IpcService>>,
    pending_events: Vec<ServiceEvent>,
}

impl IpcService for CameraGsvInterface {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // 1 -> event handle + UserInterface.
            1 => {
                self.pending_events.push(ServiceEvent::new());
                self.pending_objects
                    .push(Box::new(ChatGenericShimScopedObject));
                ServiceReply::ok(vec![])
            }
            2..=4 => ServiceReply::ok(vec![]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending_objects)
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// Switch 2 audio device manager `auddmg:u`
/// (`nn::audio::devmgr::IUserSessionManager`).
#[derive(Default)]
pub struct AudioDeviceManagerService {
    pending_objects: Vec<Box<dyn IpcService>>,
}

impl IpcService for AudioDeviceManagerService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // 0 OpenUserSession(pid, u32, u64) -> nn::audio::devmgr::IUserSession.
            0 => {
                self.pending_objects
                    .push(Box::new(AudioDeviceManagerUserSession::default()));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending_objects)
    }
}

/// `nn::audio::devmgr::IUserSession`.
#[derive(Default)]
struct AudioDeviceManagerUserSession {
    pending_events: Vec<ServiceEvent>,
}

impl IpcService for AudioDeviceManagerUserSession {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        let out_len = ctx
            .request
            .out_buffer(0)
            .map_or(0, |(_, s)| usize::try_from(s).unwrap_or(0));
        let in_buf_len = ctx.request.send_data.first().map_or(0, Vec::len);
        tracing::debug!(
            cmd = ctx.command_id,
            in_len = ctx.input.len(),
            in_hex = format_args!("{:02x?}", &ctx.input[..ctx.input.len().min(32)]),
            in_buf_len,
            out_len,
            "auddmg IUserSession dispatch"
        );
        match ctx.command_id {
            // 0 GetDefaultVirtualDeviceName -> 0x100-byte NUL-terminated device name.
            0 => {
                let mut reply = ServiceReply::ok(vec![0u8; 8]);
                if out_len > 0 {
                    let mut buf = vec![0u8; out_len];
                    let name = b"AudioTvOutput";
                    let n = name.len().min(out_len.saturating_sub(1));
                    buf[..n].copy_from_slice(&name[..n]);
                    reply.recv_data = buf;
                }
                reply
            }
            // 300 IsVirtualDeviceAvailable / IsVirtualDeviceStreamFormatSupported -> bool true.
            300 => {
                let mut out = vec![0u8; 8];
                out[0] = 1;
                ServiceReply::ok(out)
            }
            // 401 GetVirtualDeviceProfile -> 0x228-byte VirtualDeviceProfile:
            //   +0x000..+0x100: virtual device NameStorage<255> ("AudioTvOutput")
            //   +0x100..+0x108: name length (u64)
            //   +0x108..+0x10C: channel count / capability word (u32 = 2)
            //   +0x110..+0x210: physical device NameStorage<255> ("AudioTvOutput")
            //   +0x210..+0x218: physical name length (u64)
            //   +0x218..+0x220: minimum stream period in ns (u64 = 5_000_000 = 5 ms)
            //   +0x220..+0x224: non-zero sysmix device/node id (u32 = 1; 0 triggers
            //                   `nn::audio::sysmix::CreateStream` error `0xc8899`)
            //   +0x224..+0x228: flags (u32 = 1)
            401 => {
                let mut reply = ServiceReply::ok(vec![0u8; 8]);
                if out_len > 0 {
                    let mut buf = vec![0u8; out_len];
                    let name = b"AudioTvOutput";
                    let n = name.len().min(out_len.saturating_sub(1));
                    buf[..n].copy_from_slice(&name[..n]);
                    if out_len >= 0x108 {
                        buf[0x100..0x108].copy_from_slice(&(name.len() as u64).to_le_bytes());
                    }
                    if out_len >= 0x10C {
                        buf[0x108..0x10C].copy_from_slice(&2u32.to_le_bytes());
                    }
                    if out_len >= 0x210 {
                        let pn = name.len().min(0xFF);
                        buf[0x110..0x110 + pn].copy_from_slice(&name[..pn]);
                    }
                    if out_len >= 0x218 {
                        buf[0x210..0x218].copy_from_slice(&(name.len() as u64).to_le_bytes());
                    }
                    if out_len >= 0x220 {
                        buf[0x218..0x220].copy_from_slice(&5_000_000u64.to_le_bytes());
                    }
                    if out_len >= 0x224 {
                        buf[0x220..0x224].copy_from_slice(&1u32.to_le_bytes());
                    }
                    if out_len >= 0x228 {
                        buf[0x224..0x228].copy_from_slice(&1u32.to_le_bytes());
                    }
                    reply.recv_data = buf;
                }
                reply
            }
            // Other device listing / profile / gain / feature queries.
            100 | 200 | 500 | 600 | 700 | 800 | 900 | 1000 | 1500 | 1550 | 1600 | 2000 | 2100
            | 2200 | 2301 => {
                let mut reply = ServiceReply::ok(vec![0u8; 8]);
                if out_len > 0 {
                    reply.recv_data = vec![0u8; out_len];
                }
                reply
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// Shared state for all active `audsmx:u` (`nn::audio::sysmix`) streams.
///
/// Pumped from `ServerManager::tick` so client ring buffers drain at real-time
/// sample rate, forward real PCM samples to the host audio backend, and signal
/// `StreamDataEvent` for A/V playback synchronization.
pub struct AudioSystemMixerShared {
    memory: Arc<dyn AudioMemoryManager>,
    driver: Arc<dyn HardwareDeviceDriver>,
    next_stream_id: Mutex<u32>,
    streams: Mutex<Vec<Arc<Mutex<SysmixStreamState>>>>,
}

impl AudioSystemMixerShared {
    /// Creates shared `audsmx:u` state backed by guest memory `memory` and a
    /// default silent host audio driver (useful for unit tests).
    #[must_use]
    pub fn new(memory: Arc<dyn AudioMemoryManager>) -> Self {
        Self::with_driver(memory, Arc::new(DummyHardwareDeviceDriver::new()))
    }

    /// Creates shared `audsmx:u` state backed by guest memory `memory` and
    /// real host audio output `driver`.
    #[must_use]
    pub fn with_driver(
        memory: Arc<dyn AudioMemoryManager>,
        driver: Arc<dyn HardwareDeviceDriver>,
    ) -> Self {
        Self {
            memory,
            driver,
            next_stream_id: Mutex::new(1),
            streams: Mutex::new(Vec::new()),
        }
    }

    fn alloc_stream_id(&self) -> u32 {
        let mut guard = self.next_stream_id.lock();
        let id = *guard;
        *guard = id.wrapping_add(1).max(1);
        id
    }

    fn register_stream(&self, stream: Arc<Mutex<SysmixStreamState>>) {
        self.streams.lock().push(stream);
    }

    /// Advances all open output streams according to elapsed time, reads real
    /// PCM spans from each client's ring buffer (`buffer_va + 0x2000`,
    /// `+0x1004` `write_index` -> `+0x0044` `read_index`), forwards them to
    /// the host audio device session, and signals `StreamDataEvent`.
    pub fn tick(&self) {
        self.tick_at(Instant::now());
    }

    /// Deterministic tick helper accepting an explicit timestamp `now` (used by unit tests).
    pub fn tick_at(&self, now: Instant) {
        let streams = {
            let mut guard = self.streams.lock();
            guard.retain(|s| !s.lock().closed);
            guard.clone()
        };
        for stream_arc in streams {
            let mut st = stream_arc.lock();
            if st.closed
                || !st.opened
                || st.disengaged
                || !st.is_output
                || st.buffer_va == 0
                || st.buffer_size < 0x2000
                || st.capacity <= 1
            {
                continue;
            }
            let dt = now
                .saturating_duration_since(st.last_tick)
                .min(std::time::Duration::from_millis(200));
            st.last_tick = now;
            if dt.is_zero() {
                continue;
            }
            let sample_rate = u128::from(st.sample_rate.max(8_000));
            let cycles = dt
                .as_nanos()
                .saturating_mul(sample_rate)
                .saturating_add(st.frac_cycles);
            let frames_due = u32::try_from(cycles / 1_000_000_000).unwrap_or(u32::MAX);
            st.frac_cycles = cycles % 1_000_000_000;
            if frames_due == 0 {
                continue;
            }

            let mut w_buf = [0u8; 4];
            let mut r_buf = [0u8; 4];
            self.memory
                .read(st.buffer_va.wrapping_add(0x1004), &mut w_buf);
            self.memory
                .read(st.buffer_va.wrapping_add(0x0044), &mut r_buf);
            let write_idx = u32::from_le_bytes(w_buf);
            let read_idx = u32::from_le_bytes(r_buf);
            let cap = st.capacity;
            if write_idx >= cap || read_idx >= cap {
                continue;
            }

            let filled = if write_idx >= read_idx {
                write_idx - read_idx
            } else {
                write_idx.saturating_add(cap).saturating_sub(read_idx)
            };
            let consume = filled.min(frames_due);
            if consume > 0 {
                // Read interleaved PCM frames from `buffer_va + 0x2000` (handling
                // circular ring wrap at `cap`) and forward them to the host audio session.
                let sample_bytes = match st.sample_format {
                    SampleFormat::PcmInt8 => 1usize,
                    SampleFormat::PcmInt24 => 3usize,
                    SampleFormat::PcmInt32 | SampleFormat::PcmFloat => 4usize,
                    _ => 2usize,
                };
                let frame_bytes = sample_bytes.saturating_mul(st.channel_count.max(1) as usize);
                let data_region_size =
                    usize::try_from(st.buffer_size.saturating_sub(0x2000)).unwrap_or(0);
                let consume_usize = usize::try_from(consume).unwrap_or(0);
                let total_bytes = consume_usize.saturating_mul(frame_bytes);
                if let Some(hw) = st.hw_session.clone() {
                    let data_frames = data_region_size / frame_bytes.max(1);
                    if total_bytes > 0 && data_frames > 0 {
                        let data_base = st.buffer_va.wrapping_add(0x2000);
                        let mut pcm = vec![0u8; total_bytes];
                        let start_slot = (read_idx as usize) % data_frames;
                        let first_frames = consume_usize.min(data_frames - start_slot);
                        let first_bytes = first_frames.saturating_mul(frame_bytes);
                        let first_off = start_slot.saturating_mul(frame_bytes);
                        if first_bytes > 0
                            && first_off.saturating_add(first_bytes) <= data_region_size
                        {
                            self.memory.read(
                                data_base.wrapping_add(first_off as u64),
                                &mut pcm[..first_bytes],
                            );
                        }
                        let second_bytes = total_bytes.saturating_sub(first_bytes);
                        if second_bytes > 0 && second_bytes <= data_region_size {
                            self.memory
                                .read(data_base, &mut pcm[first_bytes..first_bytes + second_bytes]);
                        }
                        let first_bytes_nonzero = pcm.iter().any(|&b| b != 0);
                        if tracing::enabled!(tracing::Level::DEBUG) && st.next_tag % 500 == 0 {
                            let scan_len =
                                usize::try_from(st.buffer_size).unwrap_or(0).min(0x40000);
                            let mut scan = vec![0u8; scan_len];
                            self.memory.read(st.buffer_va, &mut scan);
                            let mut nonzero_pages = Vec::new();
                            for (pg, chunk) in scan.chunks(0x1000).enumerate() {
                                if let Some(pos) = chunk.iter().position(|&b| b != 0) {
                                    let off = pg * 0x1000 + pos;
                                    let sample_hex: Vec<u8> =
                                        scan[off..(off + 16).min(scan.len())].to_vec();
                                    nonzero_pages.push((off, sample_hex));
                                    if nonzero_pages.len() >= 8 {
                                        break;
                                    }
                                }
                            }
                            tracing::debug!(
                                stream_id = st.stream_id,
                                va = format_args!("{:#x}", st.buffer_va),
                                size = format_args!("{:#x}", st.buffer_size),
                                fmt = ?st.sample_format,
                                ch = st.channel_count,
                                sr = st.sample_rate,
                                cap,
                                read_idx,
                                write_idx,
                                consume,
                                pcm_nonzero = first_bytes_nonzero,
                                ?nonzero_pages,
                                "audsmx tick snapshot"
                            );
                        }
                        st.next_tag = st.next_tag.wrapping_add(1);
                        let mut buf = AudioBuffer {
                            buffer_tag: st.next_tag,
                            data_pointer: 1,
                            data_size: u64::try_from(pcm.len()).unwrap_or(0),
                            played_timestamp: 0,
                            data: pcm,
                        };
                        hw.register_buffer(&mut buf);
                        hw.queue_buffer(buf);
                    }
                }

                let new_read = read_idx.wrapping_add(consume) % cap;
                self.memory
                    .write(st.buffer_va.wrapping_add(0x0044), &new_read.to_le_bytes());
                st.total_consumed = st.total_consumed.saturating_add(u64::from(consume));
            }
            let remaining_filled = filled.saturating_sub(consume);
            let free_frames = cap.saturating_sub(1).saturating_sub(remaining_filled);
            if free_frames >= st.notify_threshold {
                if let Some(ref ev) = st.data_event {
                    ev.signal();
                }
            }
        }
    }
}

impl Default for AudioSystemMixerShared {
    fn default() -> Self {
        Self::new(Arc::new(NullAudioMemory))
    }
}

/// Per-stream state for `nn::audio::sysmix::IExternalStreamSession`.
#[allow(clippy::struct_excessive_bools)]
struct SysmixStreamState {
    stream_id: u32,
    buffer_va: u64,
    buffer_size: u64,
    is_output: bool,
    opened: bool,
    closed: bool,
    engaged: bool,
    disengaged: bool,
    sample_format: SampleFormat,
    channel_count: u32,
    sample_rate: u32,
    capacity: u32,
    notify_threshold: u32,
    last_tick: Instant,
    frac_cycles: u128,
    total_consumed: u64,
    next_tag: u64,
    hw_session: Option<Arc<dyn HardwareDeviceSession>>,
    data_event: Option<ServiceEvent>,
}

/// Switch 2 audio system mixer `audsmx:u`
/// (`nn::audio::sysmix::IUserSessionManager`).
#[derive(Default)]
pub struct AudioSystemMixerService {
    shared: Arc<AudioSystemMixerShared>,
    pending_objects: Vec<Box<dyn IpcService>>,
}

impl AudioSystemMixerService {
    /// Creates `audsmx:u` bound to the shared mixer state.
    #[must_use]
    pub const fn with_shared(shared: Arc<AudioSystemMixerShared>) -> Self {
        Self {
            shared,
            pending_objects: Vec::new(),
        }
    }
}

impl IpcService for AudioSystemMixerService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // 0 OpenUserSession(pid, process_handle, u32, u64) -> nn::audio::sysmix::IUserSession.
            0 => {
                self.pending_objects
                    .push(Box::new(AudioSystemMixerUserSession {
                        shared: Arc::clone(&self.shared),
                        pending_objects: Vec::new(),
                    }));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending_objects)
    }
}

/// `nn::audio::sysmix::IUserSession`.
struct AudioSystemMixerUserSession {
    shared: Arc<AudioSystemMixerShared>,
    pending_objects: Vec<Box<dyn IpcService>>,
}

fn read_le_u32(buf: &[u8], off: usize) -> u32 {
    buf.get(off..off + 4)
        .and_then(|s| s.try_into().ok())
        .map_or(0, u32::from_le_bytes)
}

fn read_le_u64(buf: &[u8], off: usize) -> u64 {
    buf.get(off..off + 8)
        .and_then(|s| s.try_into().ok())
        .map_or(0, u64::from_le_bytes)
}

impl IpcService for AudioSystemMixerUserSession {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // 1 OpenExternalStreamSession(u32 device_id, u32 creation_flags, u64 pid,
            //   u64 buffer_va, u64 buffer_size) -> (u32 stream_id, IExternalStreamSession).
            1 => {
                let creation_flags = read_le_u32(ctx.input, 4);
                let buffer_va = read_le_u64(ctx.input, 16);
                let buffer_size = read_le_u64(ctx.input, 24);
                let stream_id = self.shared.alloc_stream_id();
                let is_output = (creation_flags & 7) == 4 || creation_flags == 0;
                tracing::debug!(
                    stream_id,
                    dev = read_le_u32(ctx.input, 0),
                    creation_flags,
                    is_output,
                    va = format_args!("{buffer_va:#x}"),
                    size = format_args!("{buffer_size:#x}"),
                    raw_in_len = ctx.input.len(),
                    "audsmx OpenExternalStreamSession"
                );
                let state = Arc::new(Mutex::new(SysmixStreamState {
                    stream_id,
                    buffer_va,
                    buffer_size,
                    is_output,
                    opened: false,
                    closed: false,
                    engaged: false,
                    disengaged: false,
                    sample_format: SampleFormat::PcmInt16,
                    channel_count: 2,
                    sample_rate: 48_000,
                    capacity: 0,
                    notify_threshold: 1,
                    last_tick: Instant::now(),
                    frac_cycles: 0,
                    total_consumed: 0,
                    next_tag: 0,
                    hw_session: None,
                    data_event: None,
                }));
                self.shared.register_stream(Arc::clone(&state));
                self.pending_objects
                    .push(Box::new(AudioSystemMixerExternalStreamSession {
                        shared: Arc::clone(&self.shared),
                        state,
                        pending_events: Vec::new(),
                    }));
                ServiceReply::ok(stream_id.to_le_bytes().to_vec())
            }
            // 2 EngageStreams(in buf stream_ids) / 3 DisengageStreams(in buf stream_ids).
            2 | 3 => {
                let engage = ctx.command_id == 2;
                let ids_bytes = ctx.request.send_data.first().map_or(&[][..], Vec::as_slice);
                tracing::debug!(
                    engage,
                    id_count = ids_bytes.len() / 4,
                    "audsmx Engage/DisengageStreams"
                );
                let streams = self.shared.streams.lock().clone();
                for chunk in ids_bytes.chunks_exact(4) {
                    let id = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    for s in &streams {
                        let mut st = s.lock();
                        if st.stream_id == id {
                            st.engaged = engage;
                            st.disengaged = !engage;
                            if engage {
                                st.last_tick = Instant::now();
                            }
                            let hw = st.hw_session.clone();
                            drop(st);
                            if let Some(hw) = hw {
                                if engage {
                                    hw.start();
                                } else {
                                    hw.stop();
                                }
                            }
                        }
                    }
                }
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending_objects)
    }
}

/// `nn::audio::sysmix::IExternalStreamSession`.
struct AudioSystemMixerExternalStreamSession {
    shared: Arc<AudioSystemMixerShared>,
    state: Arc<Mutex<SysmixStreamState>>,
    pending_events: Vec<ServiceEvent>,
}

impl Drop for AudioSystemMixerExternalStreamSession {
    fn drop(&mut self) {
        let mut st = self.state.lock();
        st.closed = true;
        if let Some(hw) = st.hw_session.take() {
            hw.stop();
        }
    }
}

impl IpcService for AudioSystemMixerExternalStreamSession {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // 0 OpenStream(u32 sample_format, u32 channels, u32 sample_rate,
            //   u32 frame_count, u32 initial_prime_frames, u32 open_flags).
            0 => {
                let raw_fmt = read_le_u32(ctx.input, 0);
                let raw_ch = read_le_u32(ctx.input, 4);
                let sample_rate = read_le_u32(ctx.input, 8);
                let frame_count = read_le_u32(ctx.input, 12);
                tracing::debug!(
                    raw_fmt,
                    raw_ch,
                    sample_rate,
                    frame_count,
                    prime = read_le_u32(ctx.input, 16),
                    flags = read_le_u32(ctx.input, 20),
                    "audsmx OpenStream"
                );
                let sample_format = match raw_fmt {
                    1 => SampleFormat::PcmInt8,
                    3 => SampleFormat::PcmInt24,
                    4 => SampleFormat::PcmInt32,
                    5 => SampleFormat::PcmFloat,
                    _ => SampleFormat::PcmInt16,
                };
                let channel_count = if matches!(raw_ch, 1 | 2 | 4 | 6) {
                    raw_ch
                } else {
                    2
                };
                let mut st = self.state.lock();
                st.sample_format = sample_format;
                st.channel_count = channel_count;
                if sample_rate > 0 {
                    st.sample_rate = sample_rate;
                }
                let eff_rate = st.sample_rate.max(8_000);
                let is_output = st.is_output;
                st.capacity = frame_count.saturating_add(1);
                st.opened = true;
                st.closed = false;
                st.disengaged = false;
                st.last_tick = Instant::now();
                st.frac_cycles = 0;
                if is_output {
                    if let Some(prev) = st.hw_session.take() {
                        prev.stop();
                    }
                    if let Ok(hw) = self.shared.driver.open_device_session(
                        Direction::Output,
                        Arc::clone(&self.shared.memory),
                        sample_format,
                        eff_rate,
                        channel_count,
                    ) {
                        hw.start();
                        st.hw_session = Some(hw);
                    }
                }
                drop(st);
                ServiceReply::ok(vec![])
            }
            // 1 CloseStream.
            1 => {
                let mut st = self.state.lock();
                st.opened = false;
                st.engaged = false;
                st.disengaged = false;
                if let Some(hw) = st.hw_session.take() {
                    hw.stop();
                }
                drop(st);
                ServiceReply::ok(vec![])
            }
            // 2 GetStreamState -> u32 (0=Closed, 1=Open, 2=Engaged).
            2 => {
                let st = self.state.lock();
                let code: u32 = if !st.opened {
                    0
                } else if st.engaged {
                    2
                } else {
                    1
                };
                drop(st);
                ServiceReply::ok(code.to_le_bytes().to_vec())
            }
            // 7 AcquireStreamDataEvent(u32 notification_mode, u32 threshold_frames) -> handle<copy> Event.
            7 => {
                let threshold = read_le_u32(ctx.input, 4);
                let mut st = self.state.lock();
                st.notify_threshold = threshold.max(1);
                let ev = st
                    .data_event
                    .get_or_insert_with(|| {
                        let e = ServiceEvent::new();
                        e.signal();
                        e
                    })
                    .clone();
                drop(st);
                self.pending_events.push(ev);
                ServiceReply::ok(vec![])
            }
            // 8 ReleaseStreamDataEvent.
            8 => {
                self.state.lock().data_event = None;
                ServiceReply::ok(vec![])
            }
            3..=6 | 9..=12 => {
                let in_buf_len = ctx.request.send_data.first().map_or(0, Vec::len);
                let out_len = ctx
                    .request
                    .out_buffer(0)
                    .map_or(0, |(_, s)| usize::try_from(s).unwrap_or(0));
                tracing::debug!(
                    cmd = ctx.command_id,
                    in_len = ctx.input.len(),
                    in_hex = format_args!("{:02x?}", &ctx.input[..ctx.input.len().min(32)]),
                    in_buf_len,
                    out_len,
                    "audsmx IExternalStreamSession unhandled cmd"
                );
                ServiceReply::ok(vec![0u8; 8])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// Switch 2 `GameShare` / `StreamPlay` (`stpl:u`) root service.
///
/// Command 0 opens a per-client `StplUserSession` returned as a moved
/// sub-session handle (required by Switch 2 SDK titles such as *Pokémon
/// Pokopia* and *Donkey Kong Bananza* before calling session cmd `300`).
#[derive(Default)]
pub struct StplService {
    pending_objects: Vec<Box<dyn IpcService>>,
}

impl IpcService for StplService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // 0 OpenUserSession() -> IStplUserSession.
            0 => {
                self.pending_objects
                    .push(Box::new(StplUserSession::default()));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::ok(vec![0u8; 8]),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending_objects)
    }
}

/// Switch 2 `GameShare` / `StreamPlay` (`stpl:u`) user session (`IStplUserSession`).
#[derive(Default)]
struct StplUserSession {
    pending_objects: Vec<Box<dyn IpcService>>,
    pending_events: Vec<ServiceEvent>,
}

impl IpcService for StplUserSession {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // 300 QueryGameShareState / IsGameShareActive -> u32(0) / bool(false).
            300 => ServiceReply::ok(vec![0u8; 8]),
            _ => ServiceReply::ok(vec![0u8; 16]),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending_objects)
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// Switch 2 auxiliary display stub (`vi2:u`).
#[derive(Default)]
pub struct Switch2AuxService {
    pending_objects: Vec<Box<dyn IpcService>>,
    pending_events: Vec<ServiceEvent>,
}

impl IpcService for Switch2AuxService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        let _ = ctx;
        ServiceReply::ok(vec![0u8; 8])
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending_objects)
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sf::hipc::HipcMessage;
    use std::time::Duration;

    struct VecAudioMem(Mutex<Vec<u8>>);

    impl AudioMemoryManager for VecAudioMem {
        fn read(&self, address: u64, data: &mut [u8]) {
            let mem = self.0.lock();
            let off = usize::try_from(address).unwrap_or(usize::MAX);
            if off.saturating_add(data.len()) <= mem.len() {
                data.copy_from_slice(&mem[off..off + data.len()]);
            }
        }

        fn write(&self, address: u64, data: &[u8]) {
            let mut mem = self.0.lock();
            let off = usize::try_from(address).unwrap_or(usize::MAX);
            if off.saturating_add(data.len()) <= mem.len() {
                mem[off..off + data.len()].copy_from_slice(data);
            }
        }
    }

    #[test]
    fn audsmx_consumes_ring_buffer_and_signals_event() {
        let mem = Arc::new(VecAudioMem(Mutex::new(vec![0u8; 0x8000])));
        let shared = Arc::new(AudioSystemMixerShared::new(
            Arc::clone(&mem) as Arc<dyn AudioMemoryManager>
        ));
        let mut root = AudioSystemMixerService::with_shared(Arc::clone(&shared));

        let req = HipcMessage::default();
        let reply = root.dispatch(&ServiceContext {
            command_id: 0,
            input: &[],
            request: &req,
        });
        assert_eq!(reply.result, 0);
        let mut user = root.take_pending_objects().pop().expect("user session");

        // OpenExternalStreamSession: dev=1, creation_flags=4 (output), pid=0, va=0x1000, size=0x4000.
        let mut open_ext = Vec::new();
        open_ext.extend_from_slice(&1u32.to_le_bytes());
        open_ext.extend_from_slice(&4u32.to_le_bytes());
        open_ext.extend_from_slice(&0u64.to_le_bytes());
        open_ext.extend_from_slice(&0x1000u64.to_le_bytes());
        open_ext.extend_from_slice(&0x4000u64.to_le_bytes());
        let reply = user.dispatch(&ServiceContext {
            command_id: 1,
            input: &open_ext,
            request: &req,
        });
        assert_eq!(reply.result, 0);
        assert_eq!(u32::from_le_bytes(reply.output[..4].try_into().unwrap()), 1);
        let mut ext = user.take_pending_objects().pop().expect("ext session");

        // OpenStream: fmt=2, ch=2, sr=48000, frame_count=960 (cap=961), prime=0, flags=0.
        let mut open_stream = Vec::new();
        for v in [2u32, 2, 48_000, 960, 0, 0] {
            open_stream.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(
            ext.dispatch(&ServiceContext {
                command_id: 0,
                input: &open_stream,
                request: &req,
            })
            .result,
            0
        );

        // AcquireStreamDataEvent: mode=1, threshold=240.
        let mut acq = Vec::new();
        acq.extend_from_slice(&1u32.to_le_bytes());
        acq.extend_from_slice(&240u32.to_le_bytes());
        assert_eq!(
            ext.dispatch(&ServiceContext {
                command_id: 7,
                input: &acq,
                request: &req,
            })
            .result,
            0
        );
        let ev = ext.take_pending_events().pop().expect("data event");
        ev.clear();
        assert!(!ev.is_signaled());

        // Client writes 800 frames into ring buffer (write_idx @ va+0x1004 = 800, read_idx @ va+0x44 = 0).
        mem.write(0x2004, &800u32.to_le_bytes());
        let base_t = Instant::now();
        shared.streams.lock()[0].lock().last_tick = base_t;

        // Advance 10 ms -> 480 frames @ 48 kHz consumed; free = 960 - 320 = 640 >= 240 -> event signaled.
        shared.tick_at(base_t + Duration::from_millis(10));
        let mut r_bytes = [0u8; 4];
        mem.read(0x1044, &mut r_bytes);
        assert_eq!(u32::from_le_bytes(r_bytes), 480);
        assert!(ev.is_signaled());

        // Wrap-around: write_idx wraps to 200 (filled = 200 + 961 - 480 = 681), advance 15 ms -> 720 due, consumes 681 -> read_idx == 200.
        ev.clear();
        mem.write(0x2004, &200u32.to_le_bytes());
        shared.tick_at(base_t + Duration::from_millis(25));
        mem.read(0x1044, &mut r_bytes);
        assert_eq!(u32::from_le_bytes(r_bytes), 200);
        assert!(ev.is_signaled());
    }
}
