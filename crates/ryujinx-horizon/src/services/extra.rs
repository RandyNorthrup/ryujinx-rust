//! Remaining Horizon OS system services frequently queried by retail titles:
//! - `mii:u` / `mii:e` (Mii character database + default Mii generator)
//! - `ldr:ro` / `ro:1` (dynamic NRO/NRR loader interface)
//! - `ncm` & `lr` (content manager & location resolver)
//! - `nfp:user` / `nfp:sys` / `nfc:user` (Amiibo / NFC tag interface)
//! - `nim` / `nim:eca`, `olsc:u`, `usb:hs`, `wlan:inf`, `es`

use std::collections::BTreeMap;

use crate::services::UNKNOWN_COMMAND;
use crate::sf::event::ServiceEvent;
use crate::sf::service::{IpcService, RequestMemory, ServiceContext, ServiceReply};

// ---------------------------------------------------------------------------
// mii:u / mii:e -- Mii Database Service
// ---------------------------------------------------------------------------

/// Wire size of `nn::mii::CharInfo` (88 bytes).
const MII_CHAR_INFO_SIZE: usize = 88;
/// Wire size of `nn::mii::StoreData` (68 bytes).
const MII_STORE_DATA_SIZE: usize = 68;

/// `mii:u` / `mii:e` root service (`IStaticService`).
#[derive(Default)]
pub struct MiiStaticService {
    pending: Vec<Box<dyn IpcService>>,
}

impl IpcService for MiiStaticService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetDatabaseService(u32 key_code) -> object<IDatabaseService>
            0 => {
                self.pending.push(Box::new(MiiDatabaseService::new()));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `nn::mii::detail::IDatabaseService` holding stored Miis + default Mii builder.
pub struct MiiDatabaseService {
    miis: Vec<[u8; MII_CHAR_INFO_SIZE]>,
    updated: bool,
    interface_version: u32,
}

impl MiiDatabaseService {
    fn new() -> Self {
        Self {
            miis: vec![Self::build_default_char_info(0)],
            updated: false,
            interface_version: 1,
        }
    }

    /// Build a deterministic valid 88-byte `CharInfo` for default index `idx`.
    #[must_use]
    pub fn build_default_char_info(index: u32) -> [u8; MII_CHAR_INFO_SIZE] {
        let mut info = [0u8; MII_CHAR_INFO_SIZE];
        // CreateId (16-byte UUID)
        info[0..4].copy_from_slice(&(index.wrapping_add(1)).to_le_bytes());
        info[15] = 0x4D;
        // Nickname (UTF-16LE, 11 chars at offset 0x10..0x26): "Mii"
        for (i, ch) in ['M', 'i', 'i'].iter().enumerate() {
            let code = *ch as u16;
            info[0x10 + i * 2..0x10 + i * 2 + 2].copy_from_slice(&code.to_le_bytes());
        }
        // Build / Height defaults at 0x28..0x2A
        info[0x28] = 64;
        info[0x29] = 64;
        info
    }
}

impl IpcService for MiiDatabaseService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // IsUpdated(0) -> bool
            0 => {
                let was = std::mem::replace(&mut self.updated, false);
                ServiceReply::ok(vec![u8::from(was)])
            }
            // IsFullDatabase(1) -> bool
            1 => ServiceReply::ok(vec![u8::from(self.miis.len() >= 100)]),
            // GetCount(2) -> u32
            2 => ServiceReply::ok(
                u32::try_from(self.miis.len())
                    .unwrap_or(0)
                    .to_le_bytes()
                    .to_vec(),
            ),
            // Get(3) / Get1(4) -> (i32 count, buffer<CharInfo, 6>)
            3 | 4 => {
                let count = i32::try_from(self.miis.len()).unwrap_or(0);
                let mut data = Vec::with_capacity(self.miis.len() * MII_CHAR_INFO_SIZE);
                for m in &self.miis {
                    data.extend_from_slice(m);
                }
                let mut reply = ServiceReply::ok(count.to_le_bytes().to_vec());
                reply.recv_data = data;
                reply
            }
            // UpdateLatest(5) -> CharInfo
            5 => {
                let info = self
                    .miis
                    .first()
                    .copied()
                    .unwrap_or_else(|| Self::build_default_char_info(0));
                ServiceReply::ok(info.to_vec())
            }
            // BuildRandom(6) / BuildDefault(7) -> CharInfo
            6 | 7 => {
                let idx = ctx
                    .input
                    .get(0..4)
                    .and_then(|b| b.try_into().ok())
                    .map_or(0, u32::from_le_bytes);
                ServiceReply::ok(Self::build_default_char_info(idx).to_vec())
            }
            // Get2(8) / Get3(9) -> (u32 count, buffer<StoreData, 6>)
            8 | 9 => {
                let count = u32::try_from(self.miis.len()).unwrap_or(0);
                let mut data = Vec::with_capacity(self.miis.len() * MII_STORE_DATA_SIZE);
                for m in &self.miis {
                    data.extend_from_slice(&m[..MII_STORE_DATA_SIZE]);
                }
                let mut reply = ServiceReply::ok(count.to_le_bytes().to_vec());
                reply.recv_data = data;
                reply
            }
            // FindIndex(11) / GetIndex(21) -> i32
            11 | 21 => ServiceReply::ok(0i32.to_le_bytes().to_vec()),
            // Move(12) / AddOrReplace(13) / Delete(14) / DestroyFile(15) / DeleteFile(16) / Format(17)
            12..=17 => {
                if ctx.command_id == 17 {
                    self.miis.clear();
                    self.updated = true;
                }
                ServiceReply::ok(vec![])
            }
            // IsBrokenDatabaseWithClearFlag(20) -> bool
            20 => ServiceReply::ok(vec![0]),
            // SetInterfaceVersion(22)
            22 => {
                if let Some(bytes) = ctx.input.get(0..4).and_then(|b| b.try_into().ok()) {
                    self.interface_version = u32::from_le_bytes(bytes);
                }
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

// ---------------------------------------------------------------------------
// ldr:ro / ro:1 -- Dynamic NRO / NRR Loader Interface
// ---------------------------------------------------------------------------

/// `ldr:ro` / `ro:1` (`IRoInterface`) tracking registered NRR/NRO modules.
#[derive(Default)]
pub struct RoInterface {
    initialized: bool,
    nrr_addresses: Vec<u64>,
    loaded_nros: BTreeMap<u64, (u64, u64)>,
}

impl IpcService for RoInterface {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        let read_u64 = |off: usize| -> u64 {
            ctx.input
                .get(off..off + 8)
                .and_then(|b| b.try_into().ok())
                .map_or(0, u64::from_le_bytes)
        };
        match ctx.command_id {
            // LoadNro(0)(pid_ph, nro_addr, nro_size, bss_addr, bss_size) -> u64 mapped_addr
            0 => {
                let nro_addr = read_u64(8);
                let nro_size = read_u64(16);
                let bss_addr = read_u64(24);
                self.loaded_nros.insert(nro_addr, (nro_size, bss_addr));
                ServiceReply::ok(nro_addr.to_le_bytes().to_vec())
            }
            // UnloadNro(1)(pid_ph, nro_addr)
            1 => {
                let nro_addr = read_u64(8);
                self.loaded_nros.remove(&nro_addr);
                ServiceReply::ok(vec![])
            }
            // LoadNrr(2) / LoadNrr2(10)(pid_ph, nrr_addr, nrr_size)
            2 | 10 => {
                let nrr_addr = read_u64(8);
                if !self.nrr_addresses.contains(&nrr_addr) {
                    self.nrr_addresses.push(nrr_addr);
                }
                ServiceReply::ok(vec![])
            }
            // UnloadNrr(3)(pid_ph, nrr_addr)
            3 => {
                let nrr_addr = read_u64(8);
                self.nrr_addresses.retain(|&a| a != nrr_addr);
                ServiceReply::ok(vec![])
            }
            // Initialize(4)
            4 => {
                self.initialized = true;
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

// ---------------------------------------------------------------------------
// ncm / lr -- Content Manager & Location Resolver
// ---------------------------------------------------------------------------

/// `ncm` (`IContentManager`) root service.
#[derive(Default)]
pub struct NcmContentManager {
    pending: Vec<Box<dyn IpcService>>,
}

impl IpcService for NcmContentManager {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // CreateContentStorage(0) / CreateContentMetaDatabase(1) / VerifyContentStorage(2) / ...
            0..=3 => ServiceReply::ok(vec![]),
            // OpenContentStorage(4) / OpenContentMetaDatabase(5)
            4 | 5 => {
                self.pending.push(Box::new(NcmStorageSession));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

struct NcmStorageSession;

impl IpcService for NcmStorageSession {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetFreeSpaceSize / GetTotalSpaceSize
            25 | 26 => ServiceReply::ok((64u64 * 1024 * 1024 * 1024).to_le_bytes().to_vec()),
            _ => ServiceReply::ok(vec![]),
        }
    }
}

/// `lr` (`ILocationResolverManager`) root service.
#[derive(Default)]
pub struct LrLocationResolverManager {
    pending: Vec<Box<dyn IpcService>>,
}

impl IpcService for LrLocationResolverManager {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // OpenLocationResolver(0) / OpenRegisteredLocationResolver(1) / OpenAddOnContentLocationResolver(3)
            0 | 1 | 3 => {
                self.pending.push(Box::new(LrLocationResolver::default()));
                ServiceReply::ok(vec![])
            }
            // RefreshLocationResolver(2)
            2 => ServiceReply::ok(vec![]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

#[derive(Default)]
struct LrLocationResolver {
    paths: BTreeMap<u64, String>,
}

impl IpcService for LrLocationResolver {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // ResolveProgramPath(0) / ResolveDataPath(2) / ResolveApplicationControlPath(3) / ...
            0 | 2 | 3 | 4 | 5 | 6 => {
                let tid = ctx
                    .input
                    .get(0..8)
                    .and_then(|b| b.try_into().ok())
                    .map_or(0, u64::from_le_bytes);
                let path = self
                    .paths
                    .get(&tid)
                    .cloned()
                    .unwrap_or_else(|| format!("@SystemContent:/{tid:016x}.nca"));
                let mut buf = vec![0u8; 0x300];
                let bytes = path.as_bytes();
                let len = bytes.len().min(buf.len() - 1);
                buf[..len].copy_from_slice(&bytes[..len]);
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = buf;
                reply
            }
            // RedirectProgramPath(1) / ClearLocationResolver(9) / EraseProgramRedirection(10)
            1 | 9 | 10 => ServiceReply::ok(vec![]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

// ---------------------------------------------------------------------------
// nfp:user / nfp:sys / nfc:user -- NFC / Amiibo Service
// ---------------------------------------------------------------------------

/// `nfp:user` / `nfp:sys` / `nfc:user` root manager.
#[derive(Default)]
pub struct NfpManager {
    pending: Vec<Box<dyn IpcService>>,
}

impl IpcService for NfpManager {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // CreateUserInterface(0) / CreateSystemInterface(0)
            0 => {
                self.pending.push(Box::new(NfpInterface::new()));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `nn::nfp::detail::IUser` / `ISystem` state machine + Amiibo app area store.
pub struct NfpInterface {
    initialized: bool,
    device_state: u32,
    activate_event: ServiceEvent,
    deactivate_event: ServiceEvent,
    availability_event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
    app_area: Vec<u8>,
}

impl NfpInterface {
    fn new() -> Self {
        Self {
            initialized: false,
            device_state: 0, // Initialized
            activate_event: ServiceEvent::new(),
            deactivate_event: ServiceEvent::new(),
            availability_event: ServiceEvent::new(),
            pending_events: Vec::new(),
            app_area: vec![0u8; 0xD8],
        }
    }
}

impl IpcService for NfpInterface {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        self.dispatch_with_memory(ctx, &[], None)
    }

    fn dispatch_with_memory(
        &mut self,
        ctx: &ServiceContext,
        _in_objects: &[&dyn IpcService],
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        match ctx.command_id {
            // Initialize(0)
            0 => {
                self.initialized = true;
                self.device_state = 0;
                ServiceReply::ok(vec![])
            }
            // Finalize(1)
            1 => {
                self.initialized = false;
                ServiceReply::ok(vec![])
            }
            // ListDevices(2) -> (u32 count, buffer<DeviceHandle[1]>)
            2 => {
                let mut reply = ServiceReply::ok(1u32.to_le_bytes().to_vec());
                reply.recv_data = 1u64.to_le_bytes().to_vec();
                reply
            }
            // StartDetection(3)
            3 => {
                self.device_state = 1; // SearchingForTag
                ServiceReply::ok(vec![])
            }
            // StopDetection(4)
            4 => {
                self.device_state = 0;
                ServiceReply::ok(vec![])
            }
            // Mount(5)
            5 => {
                self.device_state = 3; // TagMounted
                ServiceReply::ok(vec![])
            }
            // Unmount(6) / OpenApplicationArea(7) / Flush(10) / Restore(11)
            6 | 7 | 10 | 11 => {
                if ctx.command_id == 6 {
                    self.device_state = 2;
                }
                ServiceReply::ok(vec![])
            }
            // GetApplicationArea(8) -> (u32 size, buf)
            8 => {
                let size = u32::try_from(self.app_area.len()).unwrap_or(0xD8);
                let mut reply = ServiceReply::ok(size.to_le_bytes().to_vec());
                reply.recv_data.clone_from(&self.app_area);
                reply
            }
            // SetApplicationArea(9) / CreateApplicationArea(12) / RecreateApplicationArea(24)
            9 | 12 | 24 => {
                let raw = ctx.request.send_data.first().cloned().unwrap_or_else(|| {
                    memory.map_or_else(Vec::new, |mem| {
                        ctx.request.send_buffers.first().map_or_else(Vec::new, |d| {
                            mem.read(d.address, usize::try_from(d.size).unwrap_or(0))
                        })
                    })
                });
                if !raw.is_empty() {
                    self.app_area = raw;
                }
                ServiceReply::ok(vec![])
            }
            // GetTagInfo(13) -> 0x58 bytes
            13 => {
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = vec![0u8; 0x58];
                reply
            }
            // GetRegisterInfo(14) / GetRegisterInfo2(102) -> 0x100 bytes
            14 | 102 => {
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = vec![0u8; 0x100];
                reply
            }
            // GetCommonInfo(15) / GetModelInfo(16) -> 0x40 bytes
            15 | 16 => {
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = vec![0u8; 0x40];
                reply
            }
            // AttachActivateEvent(17) / AttachDeactivateEvent(18) / AttachAvailabilityChangeEvent(23)
            17 => {
                self.pending_events.push(self.activate_event.clone());
                ServiceReply::ok(vec![])
            }
            18 => {
                self.pending_events.push(self.deactivate_event.clone());
                ServiceReply::ok(vec![])
            }
            23 => {
                self.pending_events.push(self.availability_event.clone());
                ServiceReply::ok(vec![])
            }
            // GetState(19) -> u32 (0=NonInitialized, 1=Initialized)
            19 => ServiceReply::ok(u32::from(self.initialized).to_le_bytes().to_vec()),
            // GetDeviceState(20) -> u32
            20 => ServiceReply::ok(self.device_state.to_le_bytes().to_vec()),
            // GetNpadId(21) -> u32 (Player 1 = 0)
            21 => ServiceReply::ok(0u32.to_le_bytes().to_vec()),
            // GetApplicationAreaSize(22) -> u32 (0xD8 = 216 bytes)
            22 => ServiceReply::ok(0xD8u32.to_le_bytes().to_vec()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

// ---------------------------------------------------------------------------
// olsc:u -- Online Save Data Cloud
// ---------------------------------------------------------------------------

/// `olsc:u` (`IOlscServiceForApplication`) tracking per-user cloud backup flags.
#[derive(Default)]
pub struct OlscService {
    initialized: bool,
    backup_enabled: BTreeMap<u128, u8>,
}

impl IpcService for OlscService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        let uid = ctx
            .input
            .get(0..16)
            .and_then(|b| b.try_into().ok())
            .map_or(0, u128::from_le_bytes);
        match ctx.command_id {
            // Initialize(0)
            0 => {
                self.initialized = true;
                ServiceReply::ok(vec![])
            }
            // GetSaveDataBackupSetting(13)(uid) -> u8
            13 => {
                let v = self.backup_enabled.get(&uid).copied().unwrap_or(0);
                ServiceReply::ok(vec![v])
            }
            // SetSaveDataBackupSettingEnabled(14)(uid, bool)
            14 => {
                let enabled = ctx.input.get(16).copied().unwrap_or(0);
                self.backup_enabled.insert(uid, enabled);
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

// ---------------------------------------------------------------------------
// nim / usb:hs / wlan:inf / es -- Lightweight System Services
// ---------------------------------------------------------------------------

/// `nim` / `nim:eca` (Network Install Manager) service.
#[derive(Default)]
pub struct NimService;

impl IpcService for NimService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // ListSystemUpdateTask / ListNetworkInstallTask -> 0 items
            0..=10 => ServiceReply::ok(0u32.to_le_bytes().to_vec()),
            _ => ServiceReply::ok(vec![]),
        }
    }
}

/// `usb:hs` (USB Host Stack) service reporting no attached USB peripherals.
#[derive(Default)]
pub struct UsbHsService;

impl IpcService for UsbHsService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // QueryAllInterfaces(1) / QueryAvailableInterfaces(2) -> 0 count
            1 | 2 => ServiceReply::ok(0i32.to_le_bytes().to_vec()),
            _ => ServiceReply::ok(vec![]),
        }
    }
}

/// `wlan:inf` (Wireless LAN Infrastructure) service reporting connected Wi-Fi.
#[derive(Default)]
pub struct WlanInfService;

impl IpcService for WlanInfService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetState(10) -> u32 (Connected = 3)
            10 => ServiceReply::ok(3u32.to_le_bytes().to_vec()),
            // GetRssi(12) -> i32 (-40 dBm strong signal)
            12 => ServiceReply::ok((-40i32).to_le_bytes().to_vec()),
            // GetMacAddress(14) -> 6 bytes
            14 => ServiceReply::ok(vec![0x02, 0x00, 0x52, 0x59, 0x55, 0x00]),
            _ => ServiceReply::ok(vec![]),
        }
    }
}

/// `es` (`ETicket` Service) reporting installed ticket counts.
#[derive(Default)]
pub struct EsService;

impl IpcService for EsService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // CountCommonTicket(9) / CountPersonalizedTicket(10) -> u32
            9 | 10 => ServiceReply::ok(0u32.to_le_bytes().to_vec()),
            _ => ServiceReply::ok(vec![]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sf::hipc::HipcMessage;

    fn call(svc: &mut dyn IpcService, cmd: u32, input: &[u8]) -> ServiceReply {
        let req = HipcMessage::default();
        svc.dispatch(&ServiceContext {
            command_id: cmd,
            input,
            request: &req,
        })
    }

    #[test]
    fn mii_ro_nfp_and_olsc_commands_work() {
        let mut mii_root = MiiStaticService::default();
        assert_eq!(call(&mut mii_root, 0, &0u32.to_le_bytes()).result, 0);
        let mut mii = mii_root.take_pending_objects().pop().unwrap();
        let count = call(mii.as_mut(), 2, &[]);
        assert_eq!(
            u32::from_le_bytes(count.output[0..4].try_into().unwrap()),
            1
        );
        let built = call(mii.as_mut(), 7, &3u32.to_le_bytes());
        assert_eq!(built.output.len(), MII_CHAR_INFO_SIZE);

        let mut ro = RoInterface::default();
        assert_eq!(call(&mut ro, 4, &[]).result, 0);
        let mut load_in = vec![0u8; 40];
        load_in[8..16].copy_from_slice(&0x8000_0000_u64.to_le_bytes());
        let loaded = call(&mut ro, 0, &load_in);
        assert_eq!(
            u64::from_le_bytes(loaded.output[0..8].try_into().unwrap()),
            0x8000_0000
        );

        let mut nfp_root = NfpManager::default();
        assert_eq!(call(&mut nfp_root, 0, &[]).result, 0);
        let mut nfp = nfp_root.take_pending_objects().pop().unwrap();
        assert_eq!(call(nfp.as_mut(), 0, &[]).result, 0);
        assert_eq!(
            u32::from_le_bytes(call(nfp.as_mut(), 19, &[]).output[0..4].try_into().unwrap()),
            1
        );

        let mut olsc = OlscService::default();
        assert_eq!(call(&mut olsc, 0, &[]).result, 0);
        let mut set_in = vec![0u8; 17];
        set_in[0..16].copy_from_slice(&42u128.to_le_bytes());
        set_in[16] = 1;
        assert_eq!(call(&mut olsc, 14, &set_in).result, 0);
        let got = call(&mut olsc, 13, &42u128.to_le_bytes());
        assert_eq!(got.output, vec![1]);
    }
}
