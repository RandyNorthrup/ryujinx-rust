// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `audin:u` -- the audio input (microphone capture) service. Mirrors C#
//! `Ryujinx.Horizon.Sdk.Audio.Detail` `AudioInManager`/`AudioIn`.
//!
//! Structurally identical to [`audio_out`](super::audio_out): the named
//! [`AudioInManager`] opens an [`AudioIn`] sub-object that the game drives to
//! queue capture buffers and reclaim them. With the host no-op backend there is
//! no real microphone, so released buffers are filled with silence (the faithful
//! "no input device" behaviour).

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use ryujinx_audio::common::SampleFormat;
use ryujinx_audio::input::{AudioInputManager, AudioInputSystem};
use ryujinx_audio::integration::{AudioMemoryManager, HardwareDeviceDriver};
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

/// `IAudioIn` -- a single opened capture session (a sub-object).
pub struct AudioIn {
    system: Arc<AudioInputSystem>,
    memory: Arc<dyn AudioMemoryManager>,
    /// The buffer-release event the capture session signals on buffer
    /// completion; handed to the guest (as a real handle) by `RegisterBufferEvent`.
    buffer_event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
    /// `buffer_tag -> (data_pointer, data_size)`, so a released capture buffer's
    /// guest memory can be filled with the captured samples (silence here).
    pending: HashMap<u64, (u64, u64)>,
    /// Background 5 ms worker polling `AudioInputSystem::update` so
    /// `buffer_event` signals while the guest blocks in `svcWaitSynchronization`.
    worker_stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl AudioIn {
    fn start_worker(&mut self) {
        if self.worker.is_some() {
            return;
        }
        self.worker_stop.store(false, Ordering::Release);
        let system = Arc::clone(&self.system);
        let stop = Arc::clone(&self.worker_stop);
        self.worker = std::thread::Builder::new()
            .name("AudioIn.Update".into())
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
    /// Command 3/7/8/10: queue a capture buffer (read its `AudioUserBuffer`
    /// from `MapAlias` `A` or `AutoSelect` `X` pointer).
    fn append_buffer(&mut self, ctx: &ServiceContext) -> ServiceReply {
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
            Ok(()) => {
                self.pending.insert(tag, (data_pointer, data_size));
                ServiceReply::ok(vec![])
            }
            Err(err) => ServiceReply::err(map_err(err)),
        }
    }

    /// Command 5/9: pop released capture buffers, filling each with silence (no
    /// real microphone), and write their tags to the guest output buffer
    /// (`MapAlias` `B` or `AutoSelect` `C` recv-list).
    fn get_released_buffers(&mut self, ctx: &ServiceContext) -> ServiceReply {
        // With no receive buffer the C# `GetReleasedBuffers` writes into an empty
        // span and reports a zero count (Success), so mirror that.
        let Some((addr, size)) = ctx.request.out_buffer(0) else {
            return ServiceReply::ok(0u32.to_le_bytes().to_vec());
        };
        let max = usize::try_from(size / 8).unwrap_or(0);
        let tags = self.system.update_and_released_buffer_tags(max);

        let mut bytes = if tags.is_empty() && max > 0 {
            vec![0u8; 8]
        } else {
            Vec::with_capacity(tags.len() * 8)
        };
        for tag in &tags {
            bytes.extend_from_slice(&tag.to_le_bytes());
            if let Some((data_pointer, data_size)) = self.pending.remove(tag) {
                if data_pointer != 0 && data_size != 0 {
                    let silence = vec![0u8; usize::try_from(data_size).unwrap_or(0)];
                    self.memory.write(data_pointer, &silence);
                }
            }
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

impl IpcService for AudioIn {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetAudioInState.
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
            // AppendAudioInBuffer / ...Auto / AppendUacInBuffer / ...Auto.
            3 | 7 | 8 | 10 => self.append_buffer(ctx),
            // RegisterBufferEvent -> a copy handle to the buffer-release event.
            4 => {
                self.pending_events.push(self.buffer_event.clone());
                ServiceReply::ok(vec![])
            }
            // GetReleasedAudioInBuffers / ...Auto.
            5 | 9 => self.get_released_buffers(ctx),
            // ContainsAudioInBuffer.
            6 => {
                if ctx.input.len() < 8 {
                    return ServiceReply::err(INVALID_REQUEST);
                }
                let tag = u64::from_le_bytes(ctx.input[0..8].try_into().expect("8 bytes"));
                ServiceReply::ok(vec![u8::from(self.system.contains_buffer(tag))])
            }
            // GetAudioInBufferCount.
            11 => ServiceReply::ok(self.system.buffer_count().to_le_bytes().to_vec()),
            // SetDeviceGain.
            12 => {
                if ctx.input.len() < 4 {
                    return ServiceReply::err(INVALID_REQUEST);
                }
                let gain = f32::from_le_bytes(ctx.input[0..4].try_into().expect("4 bytes"));
                self.system.set_volume(gain);
                ServiceReply::ok(vec![])
            }
            // GetDeviceGain.
            13 => ServiceReply::ok(self.system.volume().to_le_bytes().to_vec()),
            // FlushAudioInBuffers.
            14 => ServiceReply::ok(vec![u8::from(self.system.flush_buffers())]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

impl Drop for AudioIn {
    fn drop(&mut self) {
        self.stop_worker();
    }
}

/// `IAudioInManager` -- the named `audin:u` service.
pub struct AudioInManager {
    manager: AudioInputManager,
    memory: Arc<dyn AudioMemoryManager>,
    pending: Vec<Box<dyn IpcService>>,
}

impl AudioInManager {
    /// Creates the manager over a host audio `driver`, reading/writing guest
    /// sample memory through `memory`.
    #[must_use]
    pub fn new(driver: Arc<dyn HardwareDeviceDriver>, memory: Arc<dyn AudioMemoryManager>) -> Self {
        Self {
            manager: AudioInputManager::new(driver),
            memory,
            pending: Vec::new(),
        }
    }

    /// Command 0/2/4: write the available input device names; report the count.
    fn list_audio_ins(&self, ctx: &ServiceContext) -> ServiceReply {
        let recv_data = encode_device_name(
            self.memory.as_ref(),
            ctx,
            AudioInputSystem::default_device_name(),
        );
        ServiceReply {
            recv_data,
            ..ServiceReply::ok(1u32.to_le_bytes().to_vec())
        }
    }

    /// Command 1/3/5: open a capture session and return its configuration plus
    /// an `IAudioIn` sub-object.
    fn open_audio_in(&mut self, ctx: &ServiceContext) -> ServiceReply {
        if ctx.input.len() < 6 {
            return ServiceReply::err(INVALID_REQUEST);
        }
        let sample_rate = u32::from_le_bytes(ctx.input[0..4].try_into().expect("4 bytes"));
        let channel_count = u32::from(u16::from_le_bytes(
            ctx.input[4..6].try_into().expect("2 bytes"),
        ));

        // One real waitable event, shared between the capture session (which
        // signals it on buffer completion) and the guest (which gets its handle).
        let buffer_event = ServiceEvent::new();
        let opened = self.manager.open_audio_in(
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

        self.pending.push(Box::new(AudioIn {
            system,
            memory: Arc::clone(&self.memory),
            buffer_event,
            pending_events: Vec::new(),
            pending: HashMap::new(),
            worker_stop: Arc::new(AtomicBool::new(false)),
            worker: None,
        }));

        // AudioInputConfiguration: SampleRate, ChannelCount, SampleFormat(+pad),
        // AudioInState.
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

impl IpcService for AudioInManager {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            0 | 2 | 4 => self.list_audio_ins(ctx),
            1 | 3 | 5 => self.open_audio_in(ctx),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

#[cfg(test)]
mod tests {
    use super::AudioInManager;
    use crate::sf::cmif::{self, CmifOutHeader};
    use crate::sf::hipc::{HipcBufferDescriptor, HipcMessage};
    use crate::sf::server::{SM_HANDLE, ServerManager, service_name};
    use parking_lot::Mutex;
    use ryujinx_audio::backends::DummyHardwareDeviceDriver;
    use ryujinx_audio::integration::{AudioMemoryManager, HardwareDeviceDriver};
    use std::sync::Arc;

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

    /// E2E: a guest opens `audin`, opens a capture, starts it, queues a buffer,
    /// and reclaims it filled with silence -- over the full sm -> service ->
    /// sub-object IPC path.
    #[test]
    fn guest_drives_audio_in_over_ipc() {
        let memory_bytes = vec![0xAAu8; 0x1_0000]; // non-zero, so we can see silence written
        let memory: Arc<dyn AudioMemoryManager> = Arc::new(FlatMemory(Mutex::new(memory_bytes)));
        // AudioUserBuffer @ 0x1000 -> capture region @ 0x2000 (1920 bytes).
        memory.write(0x1000 + 0x8, &0x2000u64.to_le_bytes());
        memory.write(0x1000 + 0x18, &1920u64.to_le_bytes());

        let driver: Arc<dyn HardwareDeviceDriver> = Arc::new(DummyHardwareDeviceDriver::new());
        let mut server = ServerManager::new();
        server.register_service(
            "audin:u",
            Box::new(AudioInManager::new(driver, Arc::clone(&memory))),
        );

        // sm -> audin:u handle.
        let get = req(1, &service_name("audin:u").to_le_bytes());
        let audin = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];

        // OpenAudioIn(rate=48000, channels=2) -> config + IAudioIn handle.
        let mut args = Vec::new();
        args.extend_from_slice(&48_000u32.to_le_bytes());
        args.extend_from_slice(&2u16.to_le_bytes());
        args.extend_from_slice(&0u16.to_le_bytes());
        let reply = server.process(audin, &req(1, &args)).unwrap();
        assert_eq!(out_result(&reply), 0);
        let msg = HipcMessage::parse(&reply).unwrap();
        assert_eq!(
            u32::from_le_bytes(msg.raw_data[16..20].try_into().unwrap()),
            48_000
        );
        let audio_in = msg.move_handles[0];

        // Start, then append a capture buffer (tag 7).
        assert_eq!(
            out_result(&server.process(audio_in, &req(1, &[])).unwrap()),
            0
        );
        let reply = server
            .process(
                audio_in,
                &req_buffers(3, &7u64.to_le_bytes(), vec![buf(0x1000, 0x28)], vec![]),
            )
            .unwrap();
        assert_eq!(out_result(&reply), 0);

        // GetReleasedAudioInBuffers -> count 1, tag 7, capture region zeroed.
        let reply = server
            .process(
                audio_in,
                &req_buffers(5, &[], vec![], vec![buf(0x3000, 64)]),
            )
            .unwrap();
        let count = u32::from_le_bytes(
            HipcMessage::parse(&reply).unwrap().raw_data[16..20]
                .try_into()
                .unwrap(),
        );
        assert_eq!(count, 1);
        let mut tag = [0u8; 8];
        memory.read(0x3000, &mut tag);
        assert_eq!(u64::from_le_bytes(tag), 7);
        // The capture region was filled with silence (no real microphone).
        let mut captured = [0xAAu8; 8];
        memory.read(0x2000, &mut captured);
        assert_eq!(captured, [0u8; 8]);

        // Stop, and the device-gain round-trips.
        let _ = server
            .process(audio_in, &req(12, &0.5f32.to_le_bytes()))
            .unwrap();
        let reply = server.process(audio_in, &req(13, &[])).unwrap();
        let gain = f32::from_le_bytes(
            HipcMessage::parse(&reply).unwrap().raw_data[16..20]
                .try_into()
                .unwrap(),
        );
        assert!((gain - 0.5).abs() < 1e-6);
        assert_eq!(
            out_result(&server.process(audio_in, &req(2, &[])).unwrap()),
            0
        );
    }

    #[test]
    fn list_audio_ins_reports_the_builtin_headset() {
        let memory: Arc<dyn AudioMemoryManager> =
            Arc::new(FlatMemory(Mutex::new(vec![0u8; 0x400])));
        let driver: Arc<dyn HardwareDeviceDriver> = Arc::new(DummyHardwareDeviceDriver::new());
        let mut server = ServerManager::new();
        server.register_service(
            "audin:u",
            Box::new(AudioInManager::new(driver, Arc::clone(&memory))),
        );

        let get = req(1, &service_name("audin:u").to_le_bytes());
        let audin = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];

        let reply = server
            .process(audin, &req_buffers(0, &[], vec![], vec![buf(0x100, 0x100)]))
            .unwrap();
        assert_eq!(
            u32::from_le_bytes(
                HipcMessage::parse(&reply).unwrap().raw_data[16..20]
                    .try_into()
                    .unwrap()
            ),
            1
        );
        let mut name = [0u8; 14];
        memory.read(0x100, &mut name);
        assert_eq!(&name, b"BuiltInHeadset");
    }
}
