// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `audout:u` -- the audio output service. Mirrors C#
//! `Ryujinx.Horizon.Sdk.Audio.Detail` `AudioOutManager`/`AudioOut`.
//!
//! [`AudioOutManager`] is the named service a game opens; its `OpenAudioOut`
//! command creates an [`AudioOut`] **sub-object** (returned as a session handle
//! via the [`crate::sf`] sub-object mechanism) that the game then drives to
//! queue and reclaim audio buffers. The actual mixing/output is the
//! `ryujinx-audio` [`AudioOutputManager`]/[`AudioOutputSystem`] underneath.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use ryujinx_audio::common::SampleFormat;
use ryujinx_audio::integration::{AudioMemoryManager, HardwareDeviceDriver};
use ryujinx_audio::output::{AudioOutputManager, AudioOutputSystem};
use ryujinx_audio::session::{AudioSessionResult, ReleaseEvent};

use crate::services::{INVALID_REQUEST, UNKNOWN_COMMAND};
use crate::sf::event::ServiceEvent;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// `AudioUserBuffer` size in bytes (the guest struct an append references).
const AUDIO_USER_BUFFER_SIZE: usize = 0x28;
/// Offset of the `Data` (sample pointer) field in `AudioUserBuffer`.
const USER_BUFFER_DATA_OFFSET: usize = 0x8;
/// Offset of the `DataSize` field in `AudioUserBuffer`.
const USER_BUFFER_SIZE_OFFSET: usize = 0x18;
/// Size in bytes of a `DeviceName` entry.
const DEVICE_NAME_SIZE: usize = 0x100;

mod rc {
    use crate::services::result;
    const MODULE: u32 = 153; // Audio.
    pub const DEVICE_NOT_FOUND: u32 = result(MODULE, 1);
    pub const OPERATION_FAILED: u32 = result(MODULE, 2);
    pub const UNSUPPORTED_SAMPLE_RATE: u32 = result(MODULE, 3);
    pub const UNSUPPORTED_CHANNEL: u32 = result(MODULE, 10);
    pub const BUFFER_RING_FULL: u32 = result(MODULE, 8);
}

const fn map_err(err: AudioSessionResult) -> u32 {
    match err {
        AudioSessionResult::DeviceNotFound => rc::DEVICE_NOT_FOUND,
        AudioSessionResult::UnsupportedSampleRate => rc::UNSUPPORTED_SAMPLE_RATE,
        AudioSessionResult::UnsupportedChannelConfiguration => rc::UNSUPPORTED_CHANNEL,
        AudioSessionResult::BufferRingFull => rc::BUFFER_RING_FULL,
        AudioSessionResult::OperationFailed => rc::OPERATION_FAILED,
    }
}

/// Encodes a device name (NUL-padded to `len` bytes) and writes it into the
/// first non-zero receive buffer in `memory` when invoked directly without the
/// IPC bridge.
fn encode_device_name(
    memory: &dyn AudioMemoryManager,
    ctx: &ServiceContext,
    name: &str,
) -> Vec<u8> {
    let Some((addr, size)) = ctx.request.out_buffer(0) else {
        return Vec::new();
    };
    let len = usize::try_from(size).unwrap_or(0).min(DEVICE_NAME_SIZE);
    let mut buffer = vec![0u8; len];
    let bytes = name.as_bytes();
    let n = bytes.len().min(len);
    buffer[..n].copy_from_slice(&bytes[..n]);
    if ctx
        .request
        .recv_buffers
        .first()
        .is_some_and(|b| b.address != 0 && b.address == addr)
    {
        memory.write(addr, &buffer);
    }
    buffer
}

/// `IAudioOut` -- a single opened audio output session (a sub-object).
pub struct AudioOut {
    system: Arc<AudioOutputSystem>,
    memory: Arc<dyn AudioMemoryManager>,
    /// The buffer-release event the audio session signals when buffers complete;
    /// handed to the guest (as a real handle) by `RegisterBufferEvent`.
    buffer_event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
    /// Background 5ms update worker so `buffer_event` signals automatically as
    /// soon as the hardware backend consumes queued buffers (even while the
    /// guest thread is blocked in `svcWaitSynchronization`).
    worker_stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl AudioOut {
    fn start_worker(&mut self) {
        if self.worker.is_some() {
            return;
        }
        self.worker_stop.store(false, Ordering::Release);
        let system = Arc::clone(&self.system);
        let stop = Arc::clone(&self.worker_stop);
        self.worker = std::thread::Builder::new()
            .name("AudioOut.Update".into())
            .spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    system.update();
                    std::thread::sleep(Duration::from_millis(5));
                }
            })
            .ok();
    }

    fn stop_worker(&mut self) {
        self.worker_stop.store(true, Ordering::Release);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
    /// Command 3/7: read the `AudioUserBuffer` referenced by the input buffer
    /// (`MapAlias` `A` or `AutoSelect` `X` pointer) and queue it on the output session.
    fn append_buffer(&self, ctx: &ServiceContext) -> ServiceReply {
        if ctx.input.len() < 8 {
            return ServiceReply::err(INVALID_REQUEST);
        }
        let tag = u64::from_le_bytes(ctx.input[0..8].try_into().expect("8 bytes"));
        let mut user_buffer = [0u8; AUDIO_USER_BUFFER_SIZE];
        if let Some(data) = ctx
            .request
            .send_data
            .first()
            .filter(|d| d.len() >= AUDIO_USER_BUFFER_SIZE)
        {
            user_buffer.copy_from_slice(&data[..AUDIO_USER_BUFFER_SIZE]);
        } else if let Some((addr, size)) = ctx.request.in_buffer(0) {
            if addr == 0 || size < AUDIO_USER_BUFFER_SIZE as u64 {
                return ServiceReply::err(INVALID_REQUEST);
            }
            self.memory.read(addr, &mut user_buffer);
        } else {
            return ServiceReply::err(INVALID_REQUEST);
        }

        let data_pointer = u64::from_le_bytes(
            user_buffer[USER_BUFFER_DATA_OFFSET..USER_BUFFER_DATA_OFFSET + 8]
                .try_into()
                .expect("8 bytes"),
        );
        let data_size = u64::from_le_bytes(
            user_buffer[USER_BUFFER_SIZE_OFFSET..USER_BUFFER_SIZE_OFFSET + 8]
                .try_into()
                .expect("8 bytes"),
        );

        match self.system.append_buffer(tag, data_pointer, data_size) {
            Ok(()) => ServiceReply::ok(vec![]),
            Err(err) => ServiceReply::err(map_err(err)),
        }
    }

    /// Command 5/8: pop released buffer tags into the guest output buffer
    /// (`MapAlias` `B` or `AutoSelect` `C` recv-list).
    fn get_released_buffers(&self, ctx: &ServiceContext) -> ServiceReply {
        // With no receive buffer the C# `GetReleasedBuffer` writes into an empty
        // span and reports a zero count (Success), so mirror that.
        let Some((addr, size)) = ctx.request.out_buffer(0) else {
            return ServiceReply::ok(0u32.to_le_bytes().to_vec());
        };
        // Pop up to `max` already-released buffer tags and synchronize
        // `buffer_event` under a single lock (matching C# `AudioOutputSystem.GetReleasedBuffer`).
        // Buffer consumption is paced by the 5 ms `AudioOut.Update` worker thread.
        let max = usize::try_from(size / 8).unwrap_or(0);
        let tags = self.system.released_buffer_tags_and_sync_event(max);

        // Mirror C# `AudioOutputSystem.GetReleasedBuffer`: zero the first entry
        // when no buffers are returned so callers never observe stale bytes.
        let mut bytes = if tags.is_empty() && max > 0 {
            vec![0u8; 8]
        } else {
            Vec::with_capacity(tags.len() * 8)
        };
        for tag in &tags {
            bytes.extend_from_slice(&tag.to_le_bytes());
        }
        if ctx
            .request
            .recv_buffers
            .first()
            .is_some_and(|b| b.address != 0 && b.address == addr)
        {
            self.memory.write(addr, &bytes);
        }

        let count = u32::try_from(tags.len()).unwrap_or(0);
        ServiceReply {
            recv_data: bytes,
            ..ServiceReply::ok(count.to_le_bytes().to_vec())
        }
    }
}

impl IpcService for AudioOut {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetAudioOutState.
            0 => ServiceReply::ok((self.system.state() as u32).to_le_bytes().to_vec()),
            // Start.
            1 => match self.system.start() {
                Ok(()) => {
                    self.start_worker();
                    ServiceReply::ok(vec![])
                }
                Err(err) => ServiceReply::err(map_err(err)),
            },
            // Stop.
            2 => {
                self.stop_worker();
                self.system.stop();
                ServiceReply::ok(vec![])
            }
            // AppendAudioOutBuffer / AppendAudioOutBufferAuto.
            3 | 7 => self.append_buffer(ctx),
            // RegisterBufferEvent -> a copy handle to the buffer-release event.
            4 => {
                self.pending_events.push(self.buffer_event.clone());
                ServiceReply::ok(vec![])
            }
            // GetReleasedAudioOutBuffers / ...Auto.
            5 | 8 => self.get_released_buffers(ctx),
            // ContainsAudioOutBuffer.
            6 => {
                if ctx.input.len() < 8 {
                    return ServiceReply::err(INVALID_REQUEST);
                }
                let tag = u64::from_le_bytes(ctx.input[0..8].try_into().expect("8 bytes"));
                let contains = self.system.contains_buffer(tag);
                ServiceReply::ok(vec![u8::from(contains)])
            }
            // GetAudioOutBufferCount.
            9 => ServiceReply::ok(self.system.buffer_count().to_le_bytes().to_vec()),
            // GetAudioOutPlayedSampleCount.
            10 => ServiceReply::ok(self.system.played_sample_count().to_le_bytes().to_vec()),
            // FlushAudioOutBuffers.
            11 => ServiceReply::ok(vec![u8::from(self.system.flush_buffers())]),
            // SetAudioOutVolume.
            12 => {
                if ctx.input.len() < 4 {
                    return ServiceReply::err(INVALID_REQUEST);
                }
                let volume = f32::from_le_bytes(ctx.input[0..4].try_into().expect("4 bytes"));
                self.system.set_volume(volume);
                ServiceReply::ok(vec![])
            }
            // GetAudioOutVolume.
            13 => ServiceReply::ok(self.system.volume().to_le_bytes().to_vec()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

impl Drop for AudioOut {
    fn drop(&mut self) {
        self.stop_worker();
    }
}

/// `IAudioOutManager` -- the named `audout:u` service.
pub struct AudioOutManager {
    manager: AudioOutputManager,
    memory: Arc<dyn AudioMemoryManager>,
    pending: Vec<Box<dyn IpcService>>,
}

impl AudioOutManager {
    /// Creates the manager over a host audio `driver`, reading/writing guest
    /// sample memory through `memory`.
    #[must_use]
    pub fn new(driver: Arc<dyn HardwareDeviceDriver>, memory: Arc<dyn AudioMemoryManager>) -> Self {
        Self {
            manager: AudioOutputManager::new(driver),
            memory,
            pending: Vec::new(),
        }
    }

    /// Command 0/2: write the available output device names; report the count.
    fn list_audio_outs(&self, ctx: &ServiceContext) -> ServiceReply {
        let recv_data = encode_device_name(
            self.memory.as_ref(),
            ctx,
            AudioOutputSystem::default_device_name(),
        );
        ServiceReply {
            recv_data,
            ..ServiceReply::ok(1u32.to_le_bytes().to_vec())
        }
    }

    /// Command 1/3: open a new output session and return its configuration plus
    /// an `IAudioOut` sub-object.
    fn open_audio_out(&mut self, ctx: &ServiceContext) -> ServiceReply {
        if ctx.input.len() < 6 {
            return ServiceReply::err(INVALID_REQUEST);
        }
        // AudioInputConfiguration: SampleRate (u32), ChannelCount (u16).
        let sample_rate = u32::from_le_bytes(ctx.input[0..4].try_into().expect("4 bytes"));
        let channel_count = u32::from(u16::from_le_bytes(
            ctx.input[4..6].try_into().expect("2 bytes"),
        ));

        // One real waitable event, shared between the audio session (which
        // signals it on buffer completion) and the guest (which gets its handle).
        let buffer_event = ServiceEvent::new();
        let opened = self.manager.open_audio_out(
            Arc::clone(&self.memory),
            Arc::new(buffer_event.clone()) as Arc<dyn ReleaseEvent>,
            "",
            SampleFormat::PcmInt16,
            sample_rate,
            channel_count,
        );

        let (system, config) = match opened {
            Ok(opened) => opened,
            Err(err) => return ServiceReply::err(map_err(err)),
        };

        let recv_data = encode_device_name(self.memory.as_ref(), ctx, system.device_name());

        self.pending.push(Box::new(AudioOut {
            system,
            memory: Arc::clone(&self.memory),
            buffer_event,
            pending_events: Vec::new(),
            worker_stop: Arc::new(AtomicBool::new(false)),
            worker: None,
        }));

        // AudioOutputConfiguration: SampleRate, ChannelCount, SampleFormat(+pad),
        // AudioOutState.
        let mut output = Vec::with_capacity(16);
        output.extend_from_slice(&config.sample_rate.to_le_bytes());
        output.extend_from_slice(&config.channel_count.to_le_bytes());
        output.push(config.sample_format as u8);
        output.extend_from_slice(&[0u8; 3]);
        output.extend_from_slice(&(config.state as u32).to_le_bytes());
        ServiceReply {
            recv_data,
            ..ServiceReply::ok(output)
        }
    }
}

impl IpcService for AudioOutManager {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            0 | 2 => self.list_audio_outs(ctx),
            1 | 3 => self.open_audio_out(ctx),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

#[cfg(test)]
mod tests {
    use super::AudioOutManager;
    use crate::sf::cmif::{self, CmifOutHeader};
    use crate::sf::hipc::{HipcBufferDescriptor, HipcMessage};
    use crate::sf::server::{SM_HANDLE, ServerManager, service_name};
    use parking_lot::Mutex;
    use ryujinx_audio::backends::DummyHardwareDeviceDriver;
    use ryujinx_audio::integration::{AudioMemoryManager, HardwareDeviceDriver};
    use std::sync::Arc;

    /// A flat guest-memory mock (address == byte offset).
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

    fn req(command_id: u32, args: &[u8]) -> Vec<u8> {
        HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(command_id, args),
            ..HipcMessage::default()
        }
        .encode()
    }

    fn req_buffers(
        command_id: u32,
        args: &[u8],
        send: Vec<HipcBufferDescriptor>,
        recv: Vec<HipcBufferDescriptor>,
    ) -> Vec<u8> {
        HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(command_id, args),
            send_buffers: send,
            recv_buffers: recv,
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
        let msg = HipcMessage::parse(reply).unwrap();
        CmifOutHeader::parse(&msg.raw_data).unwrap().result
    }

    /// M11.4-style E2E: a guest opens `audout`, opens an output, starts it,
    /// queues a buffer, and reclaims it -- all over the full sm -> service ->
    /// sub-object IPC path, against the dummy backend.
    #[test]
    fn guest_drives_audio_out_over_ipc() {
        // Guest memory: AudioUserBuffer @ 0x1000 -> samples @ 0x2000 (1920 bytes
        // = 480 stereo PCM16 frames); released-tags recv buffer @ 0x3000.
        let memory_bytes = vec![0u8; 0x1_0000];
        let memory: Arc<dyn AudioMemoryManager> = Arc::new(FlatMemory(Mutex::new(memory_bytes)));
        // AudioUserBuffer: Data (offset 8) = 0x2000, DataSize (offset 0x18) = 1920.
        memory.write(0x1000 + 0x8, &0x2000u64.to_le_bytes());
        memory.write(0x1000 + 0x18, &1920u64.to_le_bytes());

        let driver: Arc<dyn HardwareDeviceDriver> = Arc::new(DummyHardwareDeviceDriver::new());
        let mut server = ServerManager::new();
        server.register_service(
            "audout:u",
            Box::new(AudioOutManager::new(driver, Arc::clone(&memory))),
        );

        // 1) Guest obtains a handle to audout:u.
        let get = req(1, &service_name("audout:u").to_le_bytes());
        let reply = server.process(SM_HANDLE, &get).unwrap();
        let audout = HipcMessage::parse(&reply).unwrap().move_handles[0];

        // 2) OpenAudioOut(rate=48000, channels=2) -> config + IAudioOut handle.
        let mut args = Vec::new();
        args.extend_from_slice(&48_000u32.to_le_bytes());
        args.extend_from_slice(&2u16.to_le_bytes());
        args.extend_from_slice(&0u16.to_le_bytes()); // reserved
        let reply = server.process(audout, &req(1, &args)).unwrap();
        assert_eq!(out_result(&reply), 0);
        let msg = HipcMessage::parse(&reply).unwrap();
        // Config: sample_rate, channel_count at the start of the raw output.
        assert_eq!(
            u32::from_le_bytes(msg.raw_data[16..20].try_into().unwrap()),
            48_000
        );
        assert_eq!(
            u32::from_le_bytes(msg.raw_data[20..24].try_into().unwrap()),
            2
        );
        let audio_out = msg.move_handles[0];
        assert_ne!(audio_out, audout);

        // 3) Start.
        assert_eq!(
            out_result(&server.process(audio_out, &req(1, &[])).unwrap()),
            0
        );

        // 4) AppendAudioOutBuffer(tag=42) with the AudioUserBuffer in a send buffer.
        let reply = server
            .process(
                audio_out,
                &req_buffers(3, &42u64.to_le_bytes(), vec![buf(0x1000, 0x28)], vec![]),
            )
            .unwrap();
        assert_eq!(out_result(&reply), 0);

        // 5) GetAudioOutPlayedSampleCount -> 480 frames (dummy consumed instantly).
        let reply = server.process(audio_out, &req(10, &[])).unwrap();
        let played = u64::from_le_bytes(
            HipcMessage::parse(&reply).unwrap().raw_data[16..24]
                .try_into()
                .unwrap(),
        );
        assert_eq!(played, 480);

        // 6) GetReleasedAudioOutBuffers -> wait for the 5 ms worker to release
        // tag 42 and write it to guest memory.
        let mut count = 0u32;
        for _ in 0..50 {
            let reply = server
                .process(
                    audio_out,
                    &req_buffers(5, &[], vec![], vec![buf(0x3000, 64)]),
                )
                .unwrap();
            count = u32::from_le_bytes(
                HipcMessage::parse(&reply).unwrap().raw_data[16..20]
                    .try_into()
                    .unwrap(),
            );
            if count > 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(count, 1);
        let mut tag_bytes = [0u8; 8];
        memory.read(0x3000, &mut tag_bytes);
        assert_eq!(u64::from_le_bytes(tag_bytes), 42);

        // 7) Stop.
        assert_eq!(
            out_result(&server.process(audio_out, &req(2, &[])).unwrap()),
            0
        );
    }

    #[test]
    fn unsupported_sample_rate_is_rejected() {
        let memory: Arc<dyn AudioMemoryManager> =
            Arc::new(FlatMemory(Mutex::new(vec![0u8; 0x100])));
        let driver: Arc<dyn HardwareDeviceDriver> = Arc::new(DummyHardwareDeviceDriver::new());
        let mut server = ServerManager::new();
        server.register_service("audout:u", Box::new(AudioOutManager::new(driver, memory)));

        let get = req(1, &service_name("audout:u").to_le_bytes());
        let audout = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];

        let mut args = Vec::new();
        args.extend_from_slice(&44_100u32.to_le_bytes());
        args.extend_from_slice(&2u16.to_le_bytes());
        args.extend_from_slice(&0u16.to_le_bytes());
        let reply = server.process(audout, &req(1, &args)).unwrap();
        assert_ne!(out_result(&reply), 0, "44.1 kHz is rejected");
        assert_eq!(
            HipcMessage::parse(&reply).unwrap().move_handles,
            [] as [u32; 0]
        );
    }

    /// `AutoSelect` (`cmd=7` `AppendAudioOutBufferAuto` + `cmd=8`
    /// `GetReleasedAudioOutBuffersAuto`) uses `X` pointer / `C` recv-list
    /// descriptors with zero `A`/`B` placeholders, routed via `send_data` and
    /// `recv_data`.
    #[test]
    fn append_and_reclaim_over_auto_select_buffers() {
        use crate::sf::hipc::{HipcRecvListDescriptor, HipcStaticDescriptor};

        let memory: Arc<dyn AudioMemoryManager> =
            Arc::new(FlatMemory(Mutex::new(vec![0u8; 0x1_0000])));
        let driver: Arc<dyn HardwareDeviceDriver> = Arc::new(DummyHardwareDeviceDriver::new());
        let mut server = ServerManager::new();
        server.register_service("audout:u", Box::new(AudioOutManager::new(driver, memory)));

        let get = req(1, &service_name("audout:u").to_le_bytes());
        let audout = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];

        let mut open_args = Vec::new();
        open_args.extend_from_slice(&48_000u32.to_le_bytes());
        open_args.extend_from_slice(&2u16.to_le_bytes());
        open_args.extend_from_slice(&0u16.to_le_bytes());
        let audio_out = HipcMessage::parse(&server.process(audout, &req(1, &open_args)).unwrap())
            .unwrap()
            .move_handles[0];

        // AppendAudioOutBufferAuto (cmd 7) with zero A-buffer and AudioUserBuffer in send_data.
        let mut user_buf = vec![0u8; 0x28];
        user_buf[0x08..0x10].copy_from_slice(&0x2000u64.to_le_bytes());
        user_buf[0x18..0x20].copy_from_slice(&1920u64.to_le_bytes());
        let append_msg = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(7, &0xDEAD_BEEFu64.to_le_bytes()),
            send_statics: vec![HipcStaticDescriptor {
                address: 0x1000,
                size: 0x28,
                index: 0,
            }],
            send_buffers: vec![buf(0, 0)],
            ..HipcMessage::default()
        }
        .encode();
        let append_res = server
            .process_with_send_buffers(audio_out, &append_msg, vec![user_buf], None)
            .unwrap();
        assert_eq!(out_result(&append_res.reply), 0);

        // Start playback so dummy backend consumes the buffer.
        assert_eq!(
            out_result(&server.process(audio_out, &req(1, &[])).unwrap()),
            0
        );

        // GetReleasedAudioOutBuffersAuto (cmd 8) with zero B-buffer and C recv-list.
        let release_msg = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(8, &[]),
            recv_buffers: vec![buf(0, 0)],
            recv_list: vec![HipcRecvListDescriptor {
                address: 0x3000,
                size: 64,
            }],
            ..HipcMessage::default()
        }
        .encode();
        let mut release_res = None;
        let mut count = 0u32;
        for _ in 0..50 {
            let res = server
                .process_with_send_buffers(audio_out, &release_msg, vec![], None)
                .unwrap();
            assert_eq!(out_result(&res.reply), 0);
            count = u32::from_le_bytes(
                HipcMessage::parse(&res.reply).unwrap().raw_data[16..20]
                    .try_into()
                    .unwrap(),
            );
            if count > 0 {
                release_res = Some(res);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let release_res = release_res.expect("worker released buffer within 250 ms");
        assert_eq!(count, 1);
        assert_eq!(release_res.recv_data, 0xDEAD_BEEFu64.to_le_bytes());

        // Subsequent poll with no more released buffers returns count=0 and
        // zeros the first output slot (matching C# AudioOutputSystem).
        let empty_res = server
            .process_with_send_buffers(audio_out, &release_msg, vec![], None)
            .unwrap();
        assert_eq!(out_result(&empty_res.reply), 0);
        let empty_count = u32::from_le_bytes(
            HipcMessage::parse(&empty_res.reply).unwrap().raw_data[16..20]
                .try_into()
                .unwrap(),
        );
        assert_eq!(empty_count, 0);
        assert_eq!(empty_res.recv_data, 0u64.to_le_bytes());

        let _ = server.process(audio_out, &req(2, &[]));
    }
}
