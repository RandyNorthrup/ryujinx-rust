//! Joy-Con IR Motion Camera (`irs`, `irs:sys`), external HID bus (`hidbus`),
//! and HID debug (`hid:dbg`) services.
//!
//! Port of C# `Ryujinx.Horizon.Services.Hid.Irsensor` and
//! `Ryujinx.Horizon.Services.Hid.Hidbus`. Required by titles such as
//! *Super Mario Party Jamboree*, *Super Mario Party*, and *Ring Fit Adventure*.

use std::sync::Arc;

use super::npad_devices::npad_id_to_index;
use crate::services::UNKNOWN_COMMAND;
use crate::sf::event::ServiceEvent;
use crate::sf::memory::{MemorySource, ServiceMemory};
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// Size of the `irs` shared-memory region (C# `HidService.IrSensorSize`).
pub const IRSENSOR_SHARED_MEMORY_SIZE: usize = 0x8000;

/// Size of the `hidbus` shared-memory region (1 page).
pub const HIDBUS_SHARED_MEMORY_SIZE: usize = 0x1000;

/// Module ID for `nn::irsensor` results (`205`).
const IRS_MODULE_ID: u32 = 205;

const fn irs_result(description: u32) -> u32 {
    (description << 9) | IRS_MODULE_ID
}

/// `IrsensorResult::InvalidBufferSize` (module 205, description 207).
pub const IRS_INVALID_BUFFER_SIZE: u32 = irs_result(207);

/// `IrsensorResult::NpadIdOutOfRange` (module 205, description 709).
pub const IRS_NPAD_ID_OUT_OF_RANGE: u32 = irs_result(709);

/// Zero-initialized static shared-memory source of fixed size.
struct ZeroSharedMemory(usize);

impl MemorySource for ZeroSharedMemory {
    fn read(&self) -> Vec<u8> {
        vec![0u8; self.0]
    }

    fn is_static(&self) -> bool {
        true
    }

    fn copy_into(&self, dst: &mut [u8]) {
        let n = self.0.min(dst.len());
        dst[..n].fill(0);
    }
}

/// The `irs` (`IIrSensorServer`) service.
pub struct IrSensorServer {
    shared_memory: ServiceMemory,
    pending_memories: Vec<ServiceMemory>,
}

impl IrSensorServer {
    /// Creates a new `irs` server backed by a `0x8000`-byte zeroed shared-memory block.
    #[must_use]
    pub fn new() -> Self {
        let shared_memory =
            ServiceMemory::shared(Arc::new(ZeroSharedMemory(IRSENSOR_SHARED_MEMORY_SIZE)));
        Self {
            shared_memory,
            pending_memories: Vec::new(),
        }
    }
}

impl Default for IrSensorServer {
    fn default() -> Self {
        Self::new()
    }
}

impl IpcService for IrSensorServer {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // 302: ActivateIrsensor(AppletResourceUserId, pid)
            // 303: DeactivateIrsensor(AppletResourceUserId, pid)
            // 305: StopImageProcessor(pid, IrCameraHandle, AppletResourceUserId)
            // 306: RunMomentProcessor(...)
            // 307: RunClusteringProcessor(...)
            // 308: RunImageTransferProcessor(...)
            // 310: RunTeraPluginProcessor(...)
            // 312: RunPointingProcessor(...)
            // 313: SuspendImageProcessor(...)
            // 314: CheckFirmwareVersion(...)
            // 315: SetFunctionLevel(...)
            // 316: RunImageTransferExProcessor(...)
            // 317: RunIrLedProcessor(...)
            // 318: StopImageProcessorAsync(...)
            // 319: ActivateIrsensorWithFunctionLevel(...)
            302 | 303 | 305..=308 | 310 | 312..=319 => ServiceReply::ok(vec![]),

            // 304: GetIrsensorSharedMemoryHandle(AppletResourceUserId, pid) -> handle<copy>
            304 => {
                self.pending_memories.push(self.shared_memory.clone());
                ServiceReply::ok(vec![])
            }

            // 309: GetImageTransferProcessorState(...) -> ImageTransferProcessorState (16B) + out buffer
            309 => {
                let out_len =
                    usize::try_from(ctx.request.recv_buffers.first().map_or(0, |b| b.size))
                        .unwrap_or(0);
                if out_len == 0 {
                    return ServiceReply::err(IRS_INVALID_BUFFER_SIZE);
                }
                // ImageTransferProcessorState: sampling_number(u64)=0, ambient_noise_level(u32)=0, reserved(u32)=0.
                let mut reply = ServiceReply::ok(vec![0u8; 16]);
                reply.recv_data = vec![0u8; out_len];
                reply
            }

            // 311: GetNpadIrCameraHandle(NpadIdType) -> IrCameraHandle (4B)
            311 => {
                let Some(raw) = ctx.input.get(0..4) else {
                    return ServiceReply::err(IRS_NPAD_ID_OUT_OF_RANGE);
                };
                let npad_id = u32::from_le_bytes(raw.try_into().unwrap_or([0; 4]));
                // Valid NpadIdType: Player1..=Player8 (0..=7), Unknown (0x10), Handheld (0x20).
                if npad_id > 7 && npad_id != 0x10 && npad_id != 0x20 {
                    return ServiceReply::err(IRS_NPAD_ID_OUT_OF_RANGE);
                }
                let player_idx = npad_id_to_index(npad_id);
                let player_byte = u8::try_from(player_idx).unwrap_or(0);
                // IrCameraHandle: { player_number: u8, device_type: u8 = 0, reserved: u16 = 0 }.
                ServiceReply::ok(vec![player_byte, 0, 0, 0])
            }

            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_memories(&mut self) -> Vec<ServiceMemory> {
        std::mem::take(&mut self.pending_memories)
    }
}

/// The `irs:sys` (`IIrSensorSystemServer`) system-level IR sensor service.
#[derive(Default)]
pub struct IrSensorSystemServer;

impl IpcService for IrSensorSystemServer {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // 500: SetAppletResourceUserId
            // 501: RegisterAppletResourceUserId
            // 502: UnregisterAppletResourceUserId
            // 503: EnableAppletToGetInput
            500..=503 => ServiceReply::ok(vec![]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// The `hidbus` (`IHidbusServer`) external Joy-Con bus service (Ring-Con, Starlink, etc.).
pub struct HidbusServer {
    shared_memory: ServiceMemory,
    send_event: ServiceEvent,
    pending_memories: Vec<ServiceMemory>,
    pending_events: Vec<ServiceEvent>,
}

impl HidbusServer {
    /// Creates a new `hidbus` server with no external Joy-Con attachment connected.
    #[must_use]
    pub fn new() -> Self {
        Self {
            shared_memory: ServiceMemory::shared(Arc::new(ZeroSharedMemory(
                HIDBUS_SHARED_MEMORY_SIZE,
            ))),
            send_event: ServiceEvent::new(),
            pending_memories: Vec::new(),
            pending_events: Vec::new(),
        }
    }
}

impl Default for HidbusServer {
    fn default() -> Self {
        Self::new()
    }
}

impl IpcService for HidbusServer {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // 1: GetBusHandle(NpadIdType, BusType, AppletResourceUserId) -> (bool has_handle, pad[7], BusHandle(8B))
            // Matches upstream Ryujinx `HidbusServer.GetBusHandle`: hasHandle = false, busHandle = 0.
            1 => ServiceReply::ok(vec![0u8; 16]),
            // 2: IsExternalDeviceConnected(BusHandle) -> bool (false)
            2 => ServiceReply::ok(vec![0u8; 4]),
            // 3: Initialize, 4: Finalize, 5: EnableExternalDevice, 7: SendCommandAsync,
            // 11: EnableJoyPollingReceiveMode, 12: DisableJoyPollingReceiveMode, 14: SetStatusManagerType
            3..=5 | 7 | 11 | 12 | 14 => ServiceReply::ok(vec![]),
            // 6: GetExternalDeviceId(BusHandle) -> u32 device_id (0)
            6 => ServiceReply::ok(vec![0u8; 4]),
            // 8: GetSendCommandAsynceResult(BusHandle) -> (u64 out_size = 0)
            8 => ServiceReply::ok(vec![0u8; 8]),
            // 9: SetEventForSendCommandAsycResult(BusHandle) -> handle<copy> event
            9 => {
                self.send_event.signal();
                self.pending_events.push(self.send_event.clone());
                ServiceReply::ok(vec![])
            }
            // 10: GetSharedMemoryHandle() -> handle<copy> shmem
            10 => {
                self.pending_memories.push(self.shared_memory.clone());
                ServiceReply::ok(vec![])
            }
            // 13: GetPollingData(BusHandle) -> u64 count = 0
            13 => ServiceReply::ok(vec![0u8; 8]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_memories(&mut self) -> Vec<ServiceMemory> {
        std::mem::take(&mut self.pending_memories)
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// The `hid:dbg` (`IHidDebugServer`) debug service (stubbed to match upstream Ryujinx).
#[derive(Default)]
pub struct HidDebugServer;

impl IpcService for HidDebugServer {
    fn dispatch(&mut self, _ctx: &ServiceContext) -> ServiceReply {
        ServiceReply::ok(vec![])
    }
}

#[cfg(test)]
mod tests {
    use super::{
        HIDBUS_SHARED_MEMORY_SIZE, HidbusServer, IRS_INVALID_BUFFER_SIZE, IRS_NPAD_ID_OUT_OF_RANGE,
        IRSENSOR_SHARED_MEMORY_SIZE, IrSensorServer,
    };
    use crate::sf::cmif::{self, CmifOutHeader};
    use crate::sf::hipc::HipcMessage;
    use crate::sf::server::{SM_HANDLE, ServerManager, service_name};

    fn req(command_id: u32, args: &[u8]) -> Vec<u8> {
        HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(command_id, args),
            ..HipcMessage::default()
        }
        .encode()
    }

    fn open_svc(server: &mut ServerManager, name: &str) -> u32 {
        let get = req(1, &service_name(name).to_le_bytes());
        HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0]
    }

    #[test]
    fn irs_camera_handle_and_shared_memory() {
        let mut server = ServerManager::new();
        server.register_service("irs", Box::new(IrSensorServer::new()));
        let irs = open_svc(&mut server, "irs");

        // ActivateIrsensorWithFunctionLevel (319) succeeds.
        let reply = server.process(irs, &req(319, &[0u8; 16])).unwrap();
        let msg = HipcMessage::parse(&reply).unwrap();
        assert_eq!(CmifOutHeader::parse(&msg.raw_data).unwrap().result, 0);

        // GetIrsensorSharedMemoryHandle (304) hands back a 0x8000-byte shared memory handle.
        let reply = server.process(irs, &req(304, &[0u8; 8])).unwrap();
        let msg = HipcMessage::parse(&reply).unwrap();
        assert_eq!(CmifOutHeader::parse(&msg.raw_data).unwrap().result, 0);
        let shm = msg.copy_handles[0];
        assert_eq!(
            server.read_memory(shm).unwrap().len(),
            IRSENSOR_SHARED_MEMORY_SIZE
        );

        // GetNpadIrCameraHandle (311): Player1 (0) -> index 0, Handheld (0x20) -> index 8.
        let reply = server.process(irs, &req(311, &0u32.to_le_bytes())).unwrap();
        let msg = HipcMessage::parse(&reply).unwrap();
        assert_eq!(CmifOutHeader::parse(&msg.raw_data).unwrap().result, 0);
        assert_eq!(msg.raw_data[16..20], [0, 0, 0, 0]);

        let reply = server
            .process(irs, &req(311, &0x20u32.to_le_bytes()))
            .unwrap();
        let msg = HipcMessage::parse(&reply).unwrap();
        assert_eq!(CmifOutHeader::parse(&msg.raw_data).unwrap().result, 0);
        assert_eq!(msg.raw_data[16..20], [8, 0, 0, 0]);

        // Out-of-range NpadIdType returns NpadIdOutOfRange.
        let reply = server
            .process(irs, &req(311, &99u32.to_le_bytes()))
            .unwrap();
        let msg = HipcMessage::parse(&reply).unwrap();
        assert_eq!(
            CmifOutHeader::parse(&msg.raw_data).unwrap().result,
            IRS_NPAD_ID_OUT_OF_RANGE
        );

        // GetImageTransferProcessorState (309) rejects empty output buffer.
        let reply = server.process(irs, &req(309, &[0u8; 16])).unwrap();
        let msg = HipcMessage::parse(&reply).unwrap();
        assert_eq!(
            CmifOutHeader::parse(&msg.raw_data).unwrap().result,
            IRS_INVALID_BUFFER_SIZE
        );
    }

    #[test]
    fn hidbus_returns_no_handle_and_valid_shmem() {
        let mut server = ServerManager::new();
        server.register_service("hidbus", Box::new(HidbusServer::new()));
        let hb = open_svc(&mut server, "hidbus");

        let reply = server.process(hb, &req(1, &[0u8; 16])).unwrap();
        let msg = HipcMessage::parse(&reply).unwrap();
        assert_eq!(CmifOutHeader::parse(&msg.raw_data).unwrap().result, 0);
        assert_eq!(msg.raw_data[16], 0); // has_handle = false

        let reply = server.process(hb, &req(10, &[])).unwrap();
        let msg = HipcMessage::parse(&reply).unwrap();
        let shm = msg.copy_handles[0];
        assert_eq!(
            server.read_memory(shm).unwrap().len(),
            HIDBUS_SHARED_MEMORY_SIZE
        );
    }
}
