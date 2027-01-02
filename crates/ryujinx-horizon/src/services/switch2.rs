// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Switch 2 (`Ounce`) system service HLE modules (`chat:u`, `cam:u`, `stpl:u`,
//! `vi2:u`, `auddmg:u`, `audsmx:u`).
//!
//! Reference: public Nintendo `SwitchBrew` `Switch 2: Chat services`,
//! `Switch 2: Camera services`, and `Switch 2: VI2 services` documentation.

use std::collections::BTreeSet;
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

/// The (service, command id) pairs already reported as unimplemented. Bounded,
/// so a guest probing random ids can neither flood the log nor grow the set.
struct UnknownCommandLog(Mutex<BTreeSet<(&'static str, u32)>>);

impl UnknownCommandLog {
    /// The number of distinct commands reported before going quiet.
    const CAPACITY: usize = 64;

    const fn new() -> Self {
        Self(Mutex::new(BTreeSet::new()))
    }

    /// Whether this is the first sighting of the command, and worth a log line.
    fn is_first(&self, service: &'static str, command_id: u32) -> bool {
        let mut seen = self.0.lock();
        seen.len() < Self::CAPACITY && seen.insert((service, command_id))
    }
}

/// Warns, once per command id, that `service` does not implement the command it
/// was just asked for, so a stubbed reply never goes unnoticed.
fn warn_unknown_command(service: &'static str, ctx: &ServiceContext) {
    static REPORTED: UnknownCommandLog = UnknownCommandLog::new();
    if REPORTED.is_first(service, ctx.command_id) {
        tracing::warn!(
            in_len = ctx.input.len(),
            "{service}: unimplemented command {}",
            ctx.command_id
        );
    }
}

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

/// The PCM data region of an `audsmx:u` stream: a ring of `slots` frames.
struct PcmRing {
    /// Guest address of slot 0.
    base: u64,
    frame_bytes: usize,
    /// Frames the guest's read and write indices cycle through.
    slots: usize,
    /// Frames the mapped region has room for, normally more than `slots`.
    mapped_frames: usize,
}

impl PcmRing {
    /// Fills `out` with consecutive frames starting at slot `start`, wrapping
    /// where the guest's indices wrap. Slots beyond the mapped region read as
    /// silence.
    fn read(&self, memory: &dyn AudioMemoryManager, start: usize, out: &mut [u8]) {
        out.fill(0);
        let until_wrap = self.slots.saturating_sub(start) * self.frame_bytes;
        let (first, second) = out.split_at_mut(until_wrap.min(out.len()));
        for (slot, span) in [(start, first), (0, second)] {
            let mapped = self.mapped_frames.saturating_sub(slot) * self.frame_bytes;
            let len = mapped.min(span.len());
            if len > 0 {
                let offset = (slot * self.frame_bytes) as u64;
                memory.read(self.base.wrapping_add(offset), &mut span[..len]);
            }
        }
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
            // Streams opened via `OpenStream` drain immediately (matching titles
            // that activate via `IExternalStreamSession` rather than calling
            // `EngageStreams`). Once explicitly disengaged via `DisengageStreams`,
            // consumption pauses so primed audio stays intact until re-engaged,
            // while the data event continues signaling available free space.
            let active = !st.disengaged;
            let frames_due = if active {
                let sample_rate = u128::from(st.sample_rate.max(8_000));
                let cycles = dt
                    .as_nanos()
                    .saturating_mul(sample_rate)
                    .saturating_add(st.frac_cycles);
                st.frac_cycles = cycles % 1_000_000_000;
                u32::try_from(cycles / 1_000_000_000).unwrap_or(u32::MAX)
            } else {
                0
            };
            if active && frames_due == 0 {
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
                let ring = st.ring();
                let total_bytes = (consume as usize).saturating_mul(ring.frame_bytes);
                if let Some(hw) = st.hw_session.clone() {
                    if total_bytes > 0 && ring.mapped_frames > 0 {
                        let mut pcm = vec![0u8; total_bytes];
                        ring.read(self.memory.as_ref(), read_idx as usize, &mut pcm);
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

impl SysmixStreamState {
    /// The PCM ring behind the two index pages of the stream's shared buffer.
    fn ring(&self) -> PcmRing {
        let sample_bytes = match self.sample_format {
            SampleFormat::PcmInt8 => 1usize,
            SampleFormat::PcmInt24 => 3usize,
            SampleFormat::PcmInt32 | SampleFormat::PcmFloat => 4usize,
            _ => 2usize,
        };
        let frame_bytes = sample_bytes * self.channel_count.max(1) as usize;
        let region_size = usize::try_from(self.buffer_size.saturating_sub(0x2000)).unwrap_or(0);
        let mapped_frames = region_size / frame_bytes;
        let capacity = self.capacity as usize;
        // `capacity` is `frame_count + 1` (one sentinel slot to distinguish full
        // from empty). Titles that allocate an exact `frame_count`-frame PCM
        // region (e.g., 2048 frames in 8 KiB) wrap their physical PCM ring at
        // `mapped_frames`, whereas larger page-rounded regions wrap at `capacity`.
        let slots = if mapped_frames > 0 && capacity == mapped_frames.saturating_add(1) {
            mapped_frames
        } else {
            capacity
        };
        PcmRing {
            base: self.buffer_va.wrapping_add(0x2000),
            frame_bytes,
            slots,
            mapped_frames,
        }
    }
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
        // 0 OpenUserSession(pid, process_handle, u32, u64) -> nn::audio::sysmix::IUserSession.
        if ctx.command_id == 0 {
            self.pending_objects
                .push(Box::new(AudioSystemMixerUserSession {
                    shared: Arc::clone(&self.shared),
                    pending_objects: Vec::new(),
                }));
            ServiceReply::ok(vec![])
        } else {
            warn_unknown_command("audsmx:u", ctx);
            ServiceReply::err(UNKNOWN_COMMAND)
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
                            if engage && st.disengaged {
                                // Time spent disengaged owes no frames on resume.
                                st.last_tick = Instant::now();
                                st.frac_cycles = 0;
                            }
                            st.engaged = engage;
                            st.disengaged = !engage;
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
            _ => {
                warn_unknown_command("audsmx:u IUserSession", ctx);
                ServiceReply::err(UNKNOWN_COMMAND)
            }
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
                let ring = st.ring();
                if (frame_count as usize) > ring.mapped_frames {
                    tracing::warn!(
                        stream_id = st.stream_id,
                        frame_count,
                        mapped_frames = ring.mapped_frames,
                        "audsmx:u stream is larger than its buffer; the excess plays as silence"
                    );
                }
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
                warn_unknown_command("audsmx:u IExternalStreamSession", ctx);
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
            _ => {
                warn_unknown_command("audsmx:u IExternalStreamSession", ctx);
                ServiceReply::err(UNKNOWN_COMMAND)
            }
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
        // 0 OpenUserSession() -> IStplUserSession.
        if ctx.command_id == 0 {
            self.pending_objects
                .push(Box::new(StplUserSession::default()));
            ServiceReply::ok(vec![])
        } else {
            warn_unknown_command("stpl:u", ctx);
            ServiceReply::ok(vec![0u8; 8])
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
        // 300 QueryGameShareState / IsGameShareActive -> u32(0) / bool(false).
        if ctx.command_id == 300 {
            ServiceReply::ok(vec![0u8; 8])
        } else {
            warn_unknown_command("stpl:u IStplUserSession", ctx);
            ServiceReply::ok(vec![0u8; 16])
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
        warn_unknown_command("vi2:u", ctx);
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
    use ryujinx_audio::integration::{AudioError, ResetEvent};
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

    /// A host driver whose sessions append every queued buffer to one recording.
    #[derive(Default)]
    struct RecordingDriver {
        pcm: Arc<Mutex<Vec<u8>>>,
        event: Arc<ResetEvent>,
    }

    impl HardwareDeviceDriver for RecordingDriver {
        fn open_device_session(
            &self,
            _direction: Direction,
            _memory_manager: Arc<dyn AudioMemoryManager>,
            _sample_format: SampleFormat,
            _sample_rate: u32,
            _channel_count: u32,
        ) -> Result<Arc<dyn HardwareDeviceSession>, AudioError> {
            Ok(Arc::new(RecordingSession(Arc::clone(&self.pcm))))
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

    struct RecordingSession(Arc<Mutex<Vec<u8>>>);

    impl HardwareDeviceSession for RecordingSession {
        fn register_buffer(&self, _buffer: &mut AudioBuffer) -> bool {
            true
        }
        fn unregister_buffer(&self, _buffer: &AudioBuffer) {}
        fn queue_buffer(&self, buffer: AudioBuffer) {
            self.0.lock().extend_from_slice(&buffer.data);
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

    /// Guest address of the stream's shared buffer: the read index lives at
    /// `+0x44`, the write index at `+0x1004`, and the PCM ring at `+0x2000`.
    const BUFFER_VA: u32 = 0x1000;

    /// An `audsmx:u` output stream as a guest opens it: stereo PCM16 at 48 kHz.
    struct Stream {
        mem: Arc<VecAudioMem>,
        shared: Arc<AudioSystemMixerShared>,
        pcm: Arc<Mutex<Vec<u8>>>,
        user: Box<dyn IpcService>,
        ext: Box<dyn IpcService>,
    }

    impl Stream {
        /// Opens a stream of `frame_count` frames in `buffer_size` bytes of
        /// shared memory, without engaging it.
        fn open(buffer_size: u32, frame_count: u32) -> Self {
            let mem = Arc::new(VecAudioMem(Mutex::new(vec![0u8; 0x10_000])));
            let driver = RecordingDriver::default();
            let pcm = Arc::clone(&driver.pcm);
            let shared = Arc::new(AudioSystemMixerShared::with_driver(
                Arc::clone(&mem) as Arc<dyn AudioMemoryManager>,
                Arc::new(driver),
            ));
            let mut root = AudioSystemMixerService::with_shared(Arc::clone(&shared));
            send(&mut root, 0, &[], vec![]);
            let mut user = root.take_pending_objects().pop().expect("user session");

            // OpenExternalStreamSession: dev=1, creation_flags=4 (output), pid=0.
            let words = [1, 4, 0, 0, BUFFER_VA, 0, buffer_size, 0];
            let reply = send(user.as_mut(), 1, &words, vec![]);
            assert_eq!(u32::from_le_bytes(reply.output[..4].try_into().unwrap()), 1);
            let mut ext = user.take_pending_objects().pop().expect("ext session");

            // OpenStream: fmt=2, ch=2, sr=48000, prime=0, flags=0.
            send(ext.as_mut(), 0, &[2, 2, 48_000, frame_count, 0, 0], vec![]);
            Self {
                mem,
                shared,
                pcm,
                user,
                ext,
            }
        }

        /// `EngageStreams` for stream 1, then restarts its clock at `now`.
        fn engage(&mut self, now: Instant) {
            let ids = 1u32.to_le_bytes().to_vec();
            send(self.user.as_mut(), 2, &[], vec![ids]);
            self.shared.streams.lock()[0].lock().last_tick = now;
        }

        /// `AcquireStreamDataEvent`: mode=1.
        fn data_event(&mut self, threshold: u32) -> ServiceEvent {
            send(self.ext.as_mut(), 7, &[1, threshold], vec![]);
            self.ext.take_pending_events().pop().expect("data event")
        }

        fn set_write_index(&self, index: u32) {
            self.mem
                .write(u64::from(BUFFER_VA) + 0x1004, &index.to_le_bytes());
        }

        fn read_index(&self) -> u32 {
            let mut bytes = [0u8; 4];
            self.mem.read(u64::from(BUFFER_VA) + 0x44, &mut bytes);
            u32::from_le_bytes(bytes)
        }

        /// Stores `value` in both channels of ring slot `slot`.
        fn write_frame(&self, slot: u32, value: i16) {
            let [lo, hi] = value.to_le_bytes();
            let address = u64::from(BUFFER_VA + 0x2000 + slot * 4);
            self.mem.write(address, &[lo, hi, lo, hi]);
        }

        /// The left channel of everything sent to the host so far.
        fn played(&self) -> Vec<i16> {
            self.pcm
                .lock()
                .chunks_exact(4)
                .map(|f| i16::from_le_bytes([f[0], f[1]]))
                .collect()
        }
    }

    /// Sends a command whose input is `words`, and expects it to succeed.
    fn send(
        service: &mut dyn IpcService,
        command_id: u32,
        words: &[u32],
        send_data: Vec<Vec<u8>>,
    ) -> ServiceReply {
        let input: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let reply = service.dispatch(&ServiceContext {
            command_id,
            input: &input,
            request: &HipcMessage {
                send_data,
                ..HipcMessage::default()
            },
        });
        assert_eq!(reply.result, 0, "command {command_id}");
        reply
    }

    #[test]
    fn audsmx_consumes_ring_buffer_and_signals_event() {
        // frame_count=960 -> cap=961.
        let mut stream = Stream::open(0x4000, 960);
        let ev = stream.data_event(240);
        ev.clear();
        assert!(!ev.is_signaled());

        // Client writes 800 frames into the ring buffer.
        stream.set_write_index(800);
        let base_t = Instant::now();
        stream.engage(base_t);

        // Advance 10 ms -> 480 frames @ 48 kHz consumed; free = 960 - 320 = 640 >= 240 -> event signaled.
        stream.shared.tick_at(base_t + Duration::from_millis(10));
        assert_eq!(stream.read_index(), 480);
        assert!(ev.is_signaled());

        // Wrap-around: write_idx wraps to 200 (filled = 200 + 961 - 480 = 681), advance 15 ms -> 720 due, consumes 681 -> read_idx == 200.
        ev.clear();
        stream.set_write_index(200);
        stream.shared.tick_at(base_t + Duration::from_millis(25));
        assert_eq!(stream.read_index(), 200);
        assert!(ev.is_signaled());
    }

    /// The mapped region is rounded up to whole pages, so it usually holds more
    /// frames than the ring. Playback has to wrap with the guest's indices, not
    /// at the end of the region.
    #[test]
    fn audsmx_wraps_at_the_ring_capacity_not_at_the_region_end() {
        const CAP: u32 = 961;
        // 0x4000 bytes of PCM hold 4096 frames, far more than the ring's 961.
        let mut stream = Stream::open(0x6000, CAP - 1);
        for slot in CAP..4096 {
            stream.write_frame(slot, -1);
        }
        let base_t = Instant::now();
        stream.engage(base_t);

        // A guest producing a ramp, 480 frames every 10 ms, over several laps.
        let mut produced = 0u32;
        for lap in 1..=10u64 {
            for _ in 0..480 {
                let value = i16::try_from(produced + 1).unwrap();
                stream.write_frame(produced % CAP, value);
                produced += 1;
            }
            stream.set_write_index(produced % CAP);
            stream
                .shared
                .tick_at(base_t + Duration::from_millis(10 * lap));
            assert_eq!(stream.read_index(), produced % CAP);
        }
        assert!(stream.played().into_iter().eq(1..=4800));
    }

    /// A ring larger than its region keeps advancing: what fits plays, the rest
    /// is silence, and nothing is read from beyond the region.
    #[test]
    fn audsmx_ring_larger_than_its_region_plays_the_excess_as_silence() {
        // 0x400 bytes of PCM hold 256 frames; the ring claims 401.
        let mut stream = Stream::open(0x2400, 400);
        for slot in 0..401 {
            stream.write_frame(slot, 7);
        }
        stream.set_write_index(400);
        let base_t = Instant::now();
        stream.engage(base_t);
        stream.shared.tick_at(base_t + Duration::from_millis(10));
        assert_eq!(stream.read_index(), 400);
        let played = stream.played();
        assert_eq!(played[..256], [7; 256]);
        assert_eq!(played[256..], [0; 144]);
    }

    #[test]
    fn audsmx_drains_after_open_and_pauses_while_disengaged() {
        let mut stream = Stream::open(0x4000, 960);
        let ev = stream.data_event(240);
        for slot in 0..480 {
            stream.write_frame(slot, i16::try_from(slot + 1).unwrap());
        }
        stream.set_write_index(480);
        let base_t = Instant::now();
        stream.shared.streams.lock()[0].lock().last_tick = base_t;

        // OpenStream starts active even before EngageStreams is called (matching
        // titles that activate via IExternalStreamSession commands).
        stream.shared.tick_at(base_t + Duration::from_millis(5));
        assert_eq!(stream.read_index(), 240);
        assert!(stream.played().into_iter().eq(1..=240));

        // Disengaged: remaining primed audio stays intact, while the event still
        // signals available free space so the guest can keep priming.
        let ids = 1u32.to_le_bytes().to_vec();
        send(stream.user.as_mut(), 3, &[], vec![ids]);
        for ms in 6..=100 {
            ev.clear();
            stream.shared.tick_at(base_t + Duration::from_millis(ms));
            assert!(ev.is_signaled(), "tick {ms}");
        }
        assert_eq!(stream.read_index(), 240);
        assert_eq!(stream.played().len(), 240);

        // Re-engaged: playback resumes from slot 240 at normal rate without
        // burst-draining the disengaged interval.
        let resumed_t = base_t + Duration::from_millis(150);
        stream.engage(resumed_t);
        stream.shared.tick_at(resumed_t + Duration::from_millis(5));
        assert_eq!(stream.read_index(), 480);
        assert!(stream.played().into_iter().eq(1..=480));
    }

    /// Re-engaging from disengaged restarts the clock; engaging while active does not.
    #[test]
    fn audsmx_resets_its_clock_only_when_resuming_from_disengaged() {
        let stream = &mut Stream::open(0x4000, 960);
        let long_ago = Instant::now()
            .checked_sub(Duration::from_millis(50))
            .unwrap();
        let ids = || vec![1u32.to_le_bytes().to_vec()];
        let state = |stream: &Stream| Arc::clone(&stream.shared.streams.lock()[0]);
        let clock = |stream: &Stream| {
            let state = state(stream);
            let st = state.lock();
            (st.last_tick, st.frac_cycles)
        };
        let set_clock = |stream: &Stream| {
            let state = state(stream);
            let mut st = state.lock();
            (st.last_tick, st.frac_cycles) = (long_ago, 5);
        };

        // Already active from OpenStream: EngageStreams leaves clock alone.
        set_clock(stream);
        send(stream.user.as_mut(), 2, &[], ids());
        assert_eq!(clock(stream), (long_ago, 5));

        // Disengage then re-engage: clock resets so idle pause owes no frames.
        send(stream.user.as_mut(), 3, &[], ids());
        set_clock(stream);
        send(stream.user.as_mut(), 2, &[], ids());
        let (last_tick, frac_cycles) = clock(stream);
        assert!(last_tick > long_ago);
        assert_eq!(frac_cycles, 0);

        // Engaging again while already engaged leaves clock alone.
        set_clock(stream);
        send(stream.user.as_mut(), 2, &[], ids());
        assert_eq!(clock(stream), (long_ago, 5));
    }

    /// Titles that size their PCM buffer to exactly `frame_count` frames (like
    /// 2048 frames in 8 KiB) wrap cleanly at `mapped_frames` without silence gaps.
    #[test]
    fn audsmx_exact_frame_count_buffer_wraps_without_silence_gap() {
        // 0x2000 header + 0x2000 PCM = 0x4000 bytes -> 2048 stereo PCM16 frames.
        let stream = Stream::open(0x4000, 2048);
        let state = Arc::clone(&stream.shared.streams.lock()[0]);
        let ring = state.lock().ring();
        assert_eq!(ring.mapped_frames, 2048);
        assert_eq!(ring.slots, 2048);
    }

    #[test]
    fn unknown_commands_are_reported_once_each_up_to_a_limit() {
        let log = UnknownCommandLog::new();
        assert!(log.is_first("vi2:u", 7));
        assert!(!log.is_first("vi2:u", 7));
        assert!(log.is_first("vi2:u", 8));
        assert!(log.is_first("stpl:u", 7), "ids are tracked per service");

        let reported = (100..10_000)
            .filter(|&id| log.is_first("vi2:u", id))
            .count();
        assert_eq!(reported, UnknownCommandLog::CAPACITY - 3);
        assert_eq!(log.0.lock().len(), UnknownCommandLog::CAPACITY);
    }

    /// Titles depend on these stubs succeeding, so reporting a command must not
    /// change its reply.
    #[test]
    fn stubbed_services_still_answer_unknown_commands_with_zeros() {
        let mut stream = Stream::open(0x4000, 960);
        for (service, command_id, len) in [
            (&mut StplService::default() as &mut dyn IpcService, 9, 8),
            (&mut StplUserSession::default(), 9, 16),
            (&mut StplUserSession::default(), 300, 8),
            (&mut Switch2AuxService::default(), 9, 8),
            (stream.ext.as_mut(), 12, 8),
        ] {
            for _ in 0..2 {
                let reply = send(service, command_id, &[], vec![]);
                assert_eq!(reply.output, vec![0u8; len]);
            }
        }
    }
}
