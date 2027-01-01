// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The `ldn` Local Wireless / LAN multiplayer service (`ldn:u`, `ldn:s`, `ldn:m`).
//!
//! Port of C# `Ryujinx.HLE.HOS.Services.Ldn` (`IUserServiceCreator` and
//! `IUserLocalCommunicationService`) with a real UDP LAN discovery responder
//! and TCP room server/client transport (loopback- and LAN-capable).

use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, TcpListener, TcpStream, UdpSocket};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use parking_lot::Mutex;

use crate::services::nifm::detect_local_ipv4;
use crate::services::{UNKNOWN_COMMAND, result};
use crate::sf::event::ServiceEvent;
use crate::sf::service::{IpcService, RequestMemory, ServiceContext, ServiceReply};

/// Default UDP discovery port for Ryujinx LAN LDN rooms.
pub const DEFAULT_LDN_DISCOVERY_PORT: u16 = 30456;
/// Wire size of Switch `nn::ldn::NetworkInfo` (`0x480` bytes).
pub const NETWORK_INFO_SIZE: usize = 0x480;
/// Wire size of Switch `nn::ldn::NodeInfo` (`0x40` bytes).
pub const NODE_INFO_SIZE: usize = 0x40;
/// Maximum nodes in an LDN room.
pub const MAX_LDN_NODES: usize = 8;

const SCAN_PROBE_MAGIC: &[u8] = b"RYULDN_SCAN1";
const SCAN_REPLY_MAGIC: &[u8] = b"RYULDN_INFO1";
const JOIN_REQ_MAGIC: &[u8] = b"RYULDN_JOIN1";

/// LDN module result codes (`module = 203`).
pub mod ldn_result {
    use super::result;

    /// Operation invalid in the current [`NetworkState`](super::NetworkState).
    pub const INVALID_STATE: u32 = result(203, 32);
    /// Requested node not found.
    pub const NODE_NOT_FOUND: u32 = result(203, 48);
    /// Failed to connect to target room.
    pub const CONNECT_FAILURE: u32 = result(203, 64);
    /// Target room not found.
    pub const CONNECT_NOT_FOUND: u32 = result(203, 65);
    /// Invalid input argument.
    pub const INVALID_ARGUMENT: u32 = result(203, 96);
    /// Room is already at `node_count_max`.
    pub const TOO_MANY_PLAYERS: u32 = result(203, 144);
}

/// LDN state machine (`nn::ldn::State`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NetworkState {
    /// Uninitialized.
    None = 0,
    /// Initialized (idle).
    Initialized = 1,
    /// Access point opened, no network created yet.
    AccessPoint = 2,
    /// Hosting an active LDN room.
    AccessPointCreated = 3,
    /// Station opened, ready to scan or connect.
    Station = 4,
    /// Connected to a host LDN room.
    StationConnected = 5,
    /// Error state.
    Error = 6,
}

/// One node slot inside `LdnNetworkInfo::nodes` (`0x40` bytes).
#[derive(Debug, Clone)]
pub struct NodeInfo {
    /// Host IPv4 address (host byte order / u32).
    pub ipv4_address: u32,
    /// 6-byte synthetic MAC address.
    pub mac_address: [u8; 6],
    /// Slot id (`0..8`).
    pub node_id: u8,
    /// `1` if connected, `0` if free.
    pub is_connected: u8,
    /// UTF-8 NUL-terminated player name (33 bytes).
    pub user_name: [u8; 33],
    /// Local communication version.
    pub local_communication_version: u16,
}

impl Default for NodeInfo {
    fn default() -> Self {
        Self {
            ipv4_address: 0,
            mac_address: [0; 6],
            node_id: 0,
            is_connected: 0,
            user_name: [0; 33],
            local_communication_version: 0,
        }
    }
}

impl NodeInfo {
    /// Serialize to exact Switch `NodeInfo` layout (`0x40` bytes).
    #[must_use]
    pub fn to_bytes(&self) -> [u8; NODE_INFO_SIZE] {
        let mut out = [0u8; NODE_INFO_SIZE];
        out[0..4].copy_from_slice(&self.ipv4_address.to_le_bytes());
        out[4..10].copy_from_slice(&self.mac_address);
        out[10] = self.node_id;
        out[11] = self.is_connected;
        out[12..45].copy_from_slice(&self.user_name);
        out[46..48].copy_from_slice(&self.local_communication_version.to_le_bytes());
        out
    }

    /// Deserialize from `0x40` bytes.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < NODE_INFO_SIZE {
            return None;
        }
        let mut mac_address = [0u8; 6];
        mac_address.copy_from_slice(&bytes[4..10]);
        let mut user_name = [0u8; 33];
        user_name.copy_from_slice(&bytes[12..45]);
        Some(Self {
            ipv4_address: u32::from_le_bytes(bytes[0..4].try_into().ok()?),
            mac_address,
            node_id: bytes[10],
            is_connected: bytes[11],
            user_name,
            local_communication_version: u16::from_le_bytes(bytes[46..48].try_into().ok()?),
        })
    }
}

/// Complete Switch `nn::ldn::NetworkInfo` (`0x480` bytes).
#[derive(Debug, Clone)]
pub struct NetworkInfo {
    /// Local communication id (`IntentId::local_communication_id`).
    pub local_communication_id: u64,
    /// Scene id (`IntentId::scene_id`).
    pub scene_id: u16,
    /// Random 16-byte session id.
    pub session_id: [u8; 16],
    /// Host MAC address.
    pub mac_address: [u8; 6],
    /// SSID string (max 32 bytes).
    pub ssid: Vec<u8>,
    /// Wi-Fi channel (`1`, `6`, `11`).
    pub channel: u16,
    /// Security parameter (16 bytes).
    pub security_parameter: [u8; 16],
    /// Security mode (`1` = retail).
    pub security_mode: u16,
    /// Station accept policy (`0` = always accept).
    pub station_accept_policy: u8,
    /// Max player slots (`1..=8`).
    pub node_count_max: u8,
    /// Connected player count.
    pub node_count: u8,
    /// 8 node descriptors.
    pub nodes: [NodeInfo; MAX_LDN_NODES],
    /// Application advertise payload (up to 384 bytes).
    pub advertise_data: Vec<u8>,
}

impl Default for NetworkInfo {
    fn default() -> Self {
        Self {
            local_communication_id: 0,
            scene_id: 0,
            session_id: [0; 16],
            mac_address: [0x02, 0x00, 0x52, 0x59, 0x55, 0x01],
            ssid: b"SwitchEmuLDN".to_vec(),
            channel: 6,
            security_parameter: [0; 16],
            security_mode: 1,
            station_accept_policy: 0,
            node_count_max: 8,
            node_count: 0,
            nodes: std::array::from_fn(|i| NodeInfo {
                node_id: u8::try_from(i).unwrap_or(0),
                ..NodeInfo::default()
            }),
            advertise_data: Vec::new(),
        }
    }
}

impl NetworkInfo {
    /// Serialize to exact `0x480`-byte Switch `NetworkInfo` wire layout:
    /// - `0x000..0x020`: `NetworkId` (`IntentId` 0x10 + `SessionId` 0x10)
    /// - `0x020..0x050`: `CommonNetworkInfo` (MAC 6, SSID len 1 + 33, channel 2, link 1, type 1, pad 4)
    /// - `0x050..0x480`: `LdnNetworkInfo` (`sec_param` 16, `sec_mode` 2, policy 1, pad 3, max 1, count 1, 8*`NodeInfo` 0x200, pad 2, `adv_len` 2, adv 384, ...)
    #[must_use]
    pub fn to_bytes(&self) -> [u8; NETWORK_INFO_SIZE] {
        let mut out = [0u8; NETWORK_INFO_SIZE];
        // NetworkId (0x00..0x20)
        out[0x00..0x08].copy_from_slice(&self.local_communication_id.to_le_bytes());
        out[0x0A..0x0C].copy_from_slice(&self.scene_id.to_le_bytes());
        out[0x10..0x20].copy_from_slice(&self.session_id);

        // CommonNetworkInfo (0x20..0x50)
        out[0x20..0x26].copy_from_slice(&self.mac_address);
        let ssid_len = self.ssid.len().min(32);
        out[0x26] = u8::try_from(ssid_len).unwrap_or(0);
        out[0x27..0x27 + ssid_len].copy_from_slice(&self.ssid[..ssid_len]);
        out[0x48..0x4A].copy_from_slice(&self.channel.to_le_bytes());
        out[0x4A] = 3; // LinkLevel::Good
        out[0x4B] = 2; // NetworkType::Ldn

        // LdnNetworkInfo (0x50..0x480)
        out[0x50..0x60].copy_from_slice(&self.security_parameter);
        out[0x60..0x62].copy_from_slice(&self.security_mode.to_le_bytes());
        out[0x62] = self.station_accept_policy;
        out[0x66] = self.node_count_max;
        out[0x67] = self.node_count;
        for (i, node) in self.nodes.iter().enumerate() {
            let off = 0x68 + i * NODE_INFO_SIZE;
            out[off..off + NODE_INFO_SIZE].copy_from_slice(&node.to_bytes());
        }
        let adv_len = self.advertise_data.len().min(384);
        out[0x26A..0x26C].copy_from_slice(&u16::try_from(adv_len).unwrap_or(0).to_le_bytes());
        out[0x26C..0x26C + adv_len].copy_from_slice(&self.advertise_data[..adv_len]);
        out
    }

    /// Deserialize from `0x480` wire bytes.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < NETWORK_INFO_SIZE {
            return None;
        }
        let mut session_id = [0u8; 16];
        session_id.copy_from_slice(&bytes[0x10..0x20]);
        let mut mac_address = [0u8; 6];
        mac_address.copy_from_slice(&bytes[0x20..0x26]);
        let ssid_len = usize::from(bytes[0x26]).min(32);
        let ssid = bytes[0x27..0x27 + ssid_len].to_vec();
        let mut security_parameter = [0u8; 16];
        security_parameter.copy_from_slice(&bytes[0x50..0x60]);
        let mut nodes: [NodeInfo; MAX_LDN_NODES] = std::array::from_fn(|_| NodeInfo::default());
        for (i, slot) in nodes.iter_mut().enumerate() {
            let off = 0x68 + i * NODE_INFO_SIZE;
            *slot = NodeInfo::from_bytes(&bytes[off..off + NODE_INFO_SIZE])?;
        }
        let adv_len =
            usize::from(u16::from_le_bytes(bytes[0x26A..0x26C].try_into().ok()?)).min(384);
        let advertise_data = bytes[0x26C..0x26C + adv_len].to_vec();
        Some(Self {
            local_communication_id: u64::from_le_bytes(bytes[0x00..0x08].try_into().ok()?),
            scene_id: u16::from_le_bytes(bytes[0x0A..0x0C].try_into().ok()?),
            session_id,
            mac_address,
            ssid,
            channel: u16::from_le_bytes(bytes[0x48..0x4A].try_into().ok()?),
            security_parameter,
            security_mode: u16::from_le_bytes(bytes[0x60..0x62].try_into().ok()?),
            station_accept_policy: bytes[0x62],
            node_count_max: bytes[0x66],
            node_count: bytes[0x67],
            nodes,
            advertise_data,
        })
    }
}

/// Configuration for the LAN LDN discovery/transport endpoint.
#[derive(Debug, Clone, Copy)]
pub struct LdnLanConfig {
    /// Bind address for the UDP discovery listener (`127.0.0.1` for loopback tests,
    /// `0.0.0.0` for LAN).
    pub bind_ip: Ipv4Addr,
    /// Target address for UDP scan probes (`127.0.0.1` for loopback, `255.255.255.255` for LAN).
    pub scan_target: Ipv4Addr,
    /// UDP discovery port.
    pub discovery_port: u16,
}

impl Default for LdnLanConfig {
    fn default() -> Self {
        Self {
            bind_ip: Ipv4Addr::UNSPECIFIED,
            scan_target: Ipv4Addr::BROADCAST,
            discovery_port: DEFAULT_LDN_DISCOVERY_PORT,
        }
    }
}

/// `ldn:u` / `ldn:s` / `ldn:m` root service (`IUserServiceCreator`).
pub struct LdnUserServiceCreator {
    lan_config: LdnLanConfig,
    pending: Vec<Box<dyn IpcService>>,
}

impl Default for LdnUserServiceCreator {
    fn default() -> Self {
        Self::new(LdnLanConfig::default())
    }
}

impl LdnUserServiceCreator {
    /// Create an LDN creator using `lan_config`.
    #[must_use]
    pub const fn new(lan_config: LdnLanConfig) -> Self {
        Self {
            lan_config,
            pending: Vec::new(),
        }
    }
}

impl IpcService for LdnUserServiceCreator {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // CreateUserLocalCommunicationService(0)
            0 => {
                self.pending
                    .push(Box::new(UserLocalCommunicationService::new(
                        self.lan_config,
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

struct SharedRoomState {
    network_info: NetworkInfo,
    latest_updates: [u8; MAX_LDN_NODES],
    state_event: ServiceEvent,
}

struct HostWorkers {
    stop: Arc<AtomicBool>,
    udp_thread: Option<JoinHandle<()>>,
    tcp_thread: Option<JoinHandle<()>>,
}

impl HostWorkers {
    fn shutdown(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.udp_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.tcp_thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for HostWorkers {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// `nn::ldn::detail::IUserLocalCommunicationService`.
pub struct UserLocalCommunicationService {
    lan_config: LdnLanConfig,
    state: NetworkState,
    disconnect_reason: u16,
    state_event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
    room: Arc<Mutex<SharedRoomState>>,
    host_workers: Option<HostWorkers>,
    discovered_endpoints: Vec<([u8; 6], SocketAddrV4)>,
}

impl UserLocalCommunicationService {
    /// Construct a new LDN user communication session.
    #[must_use]
    pub fn new(lan_config: LdnLanConfig) -> Self {
        let state_event = ServiceEvent::new();
        Self {
            lan_config,
            state: NetworkState::None,
            disconnect_reason: 0,
            state_event: state_event.clone(),
            pending_events: Vec::new(),
            room: Arc::new(Mutex::new(SharedRoomState {
                network_info: NetworkInfo::default(),
                latest_updates: [0; MAX_LDN_NODES],
                state_event,
            })),
            host_workers: None,
            discovered_endpoints: Vec::new(),
        }
    }

    fn set_state(&mut self, next: NetworkState) {
        self.state = next;
        self.state_event.signal();
    }

    fn read_send_buf(
        ctx: &ServiceContext,
        memory: Option<&dyn RequestMemory>,
        idx: usize,
    ) -> Vec<u8> {
        if let Some(buf) = ctx.request.send_data.get(idx) {
            if !buf.is_empty() {
                return buf.clone();
            }
        }
        if let Some(mem) = memory {
            if let Some(desc) = ctx.request.send_buffers.get(idx) {
                if desc.size > 0 {
                    return mem.read(desc.address, usize::try_from(desc.size).unwrap_or(0));
                }
            }
            if let Some(stat) = ctx.request.send_statics.get(idx) {
                if stat.size > 0 {
                    return mem.read(stat.address, usize::from(stat.size));
                }
            }
        }
        Vec::new()
    }

    #[allow(clippy::too_many_lines)]
    fn start_host_network(&mut self, input: &[u8]) -> Result<(), u32> {
        if self.state != NetworkState::AccessPoint {
            return Err(ldn_result::INVALID_STATE);
        }
        // CreateNetwork layout: SecurityConfig (0x44), UserConfig (0x30), NetworkConfig (0x20)
        // Compact parsing: accept either exact Switch offsets or short test payloads.
        let mut user_name = [0u8; 33];
        if let Some(slice) = input.get(0x44..0x65) {
            user_name.copy_from_slice(slice);
        } else {
            user_name[..4].copy_from_slice(b"Host");
        }
        let local_comm_id = input
            .get(0x74..0x7C)
            .and_then(|b| b.try_into().ok())
            .map_or(0x0100_0000_0000_0001, u64::from_le_bytes);
        let scene_id = input
            .get(0x7E..0x80)
            .and_then(|b| b.try_into().ok())
            .map_or(1, u16::from_le_bytes);
        let channel = input
            .get(0x84..0x86)
            .and_then(|b| b.try_into().ok())
            .map_or(6, u16::from_le_bytes);
        let max_nodes = input.get(0x86).copied().unwrap_or(8).clamp(1, 8);
        let version = input
            .get(0x88..0x8A)
            .and_then(|b| b.try_into().ok())
            .map_or(1, u16::from_le_bytes);

        let host_ip = if self.lan_config.bind_ip == Ipv4Addr::LOCALHOST {
            Ipv4Addr::LOCALHOST
        } else {
            detect_local_ipv4()
        };
        let host_ip_u32 = u32::from(host_ip);

        // Bind TCP room server on an OS-assigned ephemeral port.
        let tcp_listener = TcpListener::bind(SocketAddrV4::new(self.lan_config.bind_ip, 0))
            .map_err(|_| ldn_result::CONNECT_FAILURE)?;
        let tcp_port = tcp_listener
            .local_addr()
            .map_err(|_| ldn_result::CONNECT_FAILURE)?
            .port();
        let _ = tcp_listener.set_nonblocking(true);

        // Bind UDP discovery socket on configured discovery port.
        let udp_socket = UdpSocket::bind(SocketAddrV4::new(
            self.lan_config.bind_ip,
            self.lan_config.discovery_port,
        ))
        .map_err(|_| ldn_result::CONNECT_FAILURE)?;
        let _ = udp_socket.set_read_timeout(Some(Duration::from_millis(50)));

        {
            let mut room = self.room.lock();
            let mut info = NetworkInfo {
                local_communication_id: local_comm_id,
                scene_id,
                channel,
                node_count_max: max_nodes,
                node_count: 1,
                ..NetworkInfo::default()
            };
            info.nodes[0] = NodeInfo {
                ipv4_address: host_ip_u32,
                mac_address: info.mac_address,
                node_id: 0,
                is_connected: 1,
                user_name,
                local_communication_version: version,
            };
            room.network_info = info;
            room.latest_updates = [0; MAX_LDN_NODES];
        }

        let stop = Arc::new(AtomicBool::new(false));

        let stop_udp = Arc::clone(&stop);
        let room_udp = Arc::clone(&self.room);
        let udp_thread = std::thread::spawn(move || {
            let mut buf = [0u8; 256];
            while !stop_udp.load(Ordering::Acquire) {
                if let Ok((n, from)) = udp_socket.recv_from(&mut buf) {
                    if n >= SCAN_PROBE_MAGIC.len()
                        && &buf[..SCAN_PROBE_MAGIC.len()] == SCAN_PROBE_MAGIC
                    {
                        let info_bytes = room_udp.lock().network_info.to_bytes();
                        let mut reply =
                            Vec::with_capacity(SCAN_REPLY_MAGIC.len() + 2 + NETWORK_INFO_SIZE);
                        reply.extend_from_slice(SCAN_REPLY_MAGIC);
                        reply.extend_from_slice(&tcp_port.to_le_bytes());
                        reply.extend_from_slice(&info_bytes);
                        let _ = udp_socket.send_to(&reply, from);
                    }
                }
            }
        });

        let stop_tcp = Arc::clone(&stop);
        let room_tcp = Arc::clone(&self.room);
        let tcp_thread = std::thread::spawn(move || {
            while !stop_tcp.load(Ordering::Acquire) {
                match tcp_listener.accept() {
                    Ok((mut stream, peer)) => {
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let mut req = [0u8; JOIN_REQ_MAGIC.len() + 33 + 2];
                        if stream.read_exact(&mut req).is_ok()
                            && &req[..JOIN_REQ_MAGIC.len()] == JOIN_REQ_MAGIC
                        {
                            let mut uname = [0u8; 33];
                            uname.copy_from_slice(
                                &req[JOIN_REQ_MAGIC.len()..JOIN_REQ_MAGIC.len() + 33],
                            );
                            let ver = u16::from_le_bytes([
                                req[JOIN_REQ_MAGIC.len() + 33],
                                req[JOIN_REQ_MAGIC.len() + 34],
                            ]);
                            let peer_ip = match peer {
                                SocketAddr::V4(v4) => u32::from(*v4.ip()),
                                SocketAddr::V6(_) => u32::from(Ipv4Addr::LOCALHOST),
                            };

                            let resp = {
                                let mut room = room_tcp.lock();
                                let max_n = usize::from(room.network_info.node_count_max)
                                    .min(MAX_LDN_NODES);
                                let free_slot = (1..max_n)
                                    .find(|&i| room.network_info.nodes[i].is_connected == 0);
                                let reply_bytes = free_slot.map_or_else(
                                    || vec![1u8],
                                    |slot| {
                                        let slot_u8 = u8::try_from(slot).unwrap_or(1);
                                        room.network_info.nodes[slot] = NodeInfo {
                                            ipv4_address: peer_ip,
                                            mac_address: [
                                                0x02,
                                                0x00,
                                                0x52,
                                                0x59,
                                                0x55,
                                                slot_u8 + 1,
                                            ],
                                            node_id: slot_u8,
                                            is_connected: 1,
                                            user_name: uname,
                                            local_communication_version: ver,
                                        };
                                        room.network_info.node_count = room
                                            .network_info
                                            .nodes
                                            .iter()
                                            .filter(|n| n.is_connected != 0)
                                            .count()
                                            .try_into()
                                            .unwrap_or(8);
                                        room.latest_updates[slot] |= 1; // Connect flag
                                        room.state_event.signal();
                                        let mut out = vec![0u8; 1 + NETWORK_INFO_SIZE];
                                        out[0] = 0; // OK
                                        out[1..].copy_from_slice(&room.network_info.to_bytes());
                                        out
                                    },
                                );
                                drop(room);
                                reply_bytes
                            };
                            let _ = stream.write_all(&resp);
                            let _ = stream.flush();
                        }
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        self.host_workers = Some(HostWorkers {
            stop,
            udp_thread: Some(udp_thread),
            tcp_thread: Some(tcp_thread),
        });
        self.set_state(NetworkState::AccessPointCreated);
        Ok(())
    }

    fn handle_scan(&mut self) -> ServiceReply {
        if self.state != NetworkState::Station {
            return ServiceReply::err(ldn_result::INVALID_STATE);
        }
        self.discovered_endpoints.clear();
        let mut found: Vec<NetworkInfo> = Vec::new();
        if let Ok(sock) = UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0)) {
            let _ = sock.set_broadcast(true);
            let _ = sock.set_read_timeout(Some(Duration::from_millis(120)));
            let target =
                SocketAddrV4::new(self.lan_config.scan_target, self.lan_config.discovery_port);
            let _ = sock.send_to(SCAN_PROBE_MAGIC, target);
            let mut buf = vec![0u8; SCAN_REPLY_MAGIC.len() + 2 + NETWORK_INFO_SIZE + 64];
            for _ in 0..8 {
                match sock.recv_from(&mut buf) {
                    Ok((n, from)) => {
                        let min_len = SCAN_REPLY_MAGIC.len() + 2 + NETWORK_INFO_SIZE;
                        if n >= min_len && &buf[..SCAN_REPLY_MAGIC.len()] == SCAN_REPLY_MAGIC {
                            let port = u16::from_le_bytes([
                                buf[SCAN_REPLY_MAGIC.len()],
                                buf[SCAN_REPLY_MAGIC.len() + 1],
                            ]);
                            let info_start = SCAN_REPLY_MAGIC.len() + 2;
                            if let Some(info) = NetworkInfo::from_bytes(
                                &buf[info_start..info_start + NETWORK_INFO_SIZE],
                            ) {
                                let ip = match from {
                                    SocketAddr::V4(v4) => *v4.ip(),
                                    SocketAddr::V6(_) => Ipv4Addr::LOCALHOST,
                                };
                                self.discovered_endpoints
                                    .push((info.mac_address, SocketAddrV4::new(ip, port)));
                                found.push(info);
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
        }

        let count = u16::try_from(found.len()).unwrap_or(0);
        let mut recv_data = Vec::with_capacity(found.len() * NETWORK_INFO_SIZE);
        for info in &found {
            recv_data.extend_from_slice(&info.to_bytes());
        }
        let mut reply = ServiceReply::ok(count.to_le_bytes().to_vec());
        reply.recv_data = recv_data;
        reply
    }

    fn handle_connect(
        &mut self,
        ctx: &ServiceContext,
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        if self.state != NetworkState::Station {
            return ServiceReply::err(ldn_result::INVALID_STATE);
        }
        let net_buf = Self::read_send_buf(ctx, memory, 0);
        let target_mac = NetworkInfo::from_bytes(&net_buf).map(|n| n.mac_address);
        let endpoint = target_mac
            .and_then(|mac| {
                self.discovered_endpoints
                    .iter()
                    .find(|(m, _)| *m == mac)
                    .map(|(_, ep)| *ep)
            })
            .or_else(|| self.discovered_endpoints.first().map(|(_, ep)| *ep));
        let Some(ep) = endpoint else {
            return ServiceReply::err(ldn_result::CONNECT_NOT_FOUND);
        };

        let mut user_name = [0u8; 33];
        if let Some(slice) = ctx.input.get(0x44..0x65) {
            user_name.copy_from_slice(slice);
        } else {
            user_name[..6].copy_from_slice(b"Player");
        }
        let version = ctx
            .input
            .get(0x74..0x76)
            .and_then(|b| b.try_into().ok())
            .map_or(1, u16::from_le_bytes);

        let Ok(mut stream) =
            TcpStream::connect_timeout(&SocketAddr::V4(ep), Duration::from_secs(2))
        else {
            return ServiceReply::err(ldn_result::CONNECT_FAILURE);
        };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));

        let mut req = Vec::with_capacity(JOIN_REQ_MAGIC.len() + 33 + 2);
        req.extend_from_slice(JOIN_REQ_MAGIC);
        req.extend_from_slice(&user_name);
        req.extend_from_slice(&version.to_le_bytes());
        if stream.write_all(&req).is_err() || stream.flush().is_err() {
            return ServiceReply::err(ldn_result::CONNECT_FAILURE);
        }

        let mut status = [0u8; 1];
        if stream.read_exact(&mut status).is_err() {
            return ServiceReply::err(ldn_result::CONNECT_FAILURE);
        }
        if status[0] != 0 {
            return ServiceReply::err(ldn_result::TOO_MANY_PLAYERS);
        }
        let mut info_buf = vec![0u8; NETWORK_INFO_SIZE];
        if stream.read_exact(&mut info_buf).is_err() {
            return ServiceReply::err(ldn_result::CONNECT_FAILURE);
        }
        let Some(info) = NetworkInfo::from_bytes(&info_buf) else {
            return ServiceReply::err(ldn_result::CONNECT_FAILURE);
        };
        {
            let mut room = self.room.lock();
            room.network_info = info;
            room.latest_updates = [0; MAX_LDN_NODES];
        }
        self.set_state(NetworkState::StationConnected);
        ServiceReply::ok(vec![])
    }
}

impl IpcService for UserLocalCommunicationService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        self.dispatch_with_memory(ctx, &[], None)
    }

    #[allow(clippy::too_many_lines)]
    fn dispatch_with_memory(
        &mut self,
        ctx: &ServiceContext,
        _in_objects: &[&dyn IpcService],
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        match ctx.command_id {
            // GetState(0) -> i32
            0 => ServiceReply::ok((self.state as i32).to_le_bytes().to_vec()),
            // GetNetworkInfo(1) -> buffer<NetworkInfo, 0x1a>
            1 => {
                if !matches!(
                    self.state,
                    NetworkState::AccessPointCreated | NetworkState::StationConnected
                ) {
                    return ServiceReply::err(ldn_result::INVALID_STATE);
                }
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = self.room.lock().network_info.to_bytes().to_vec();
                reply
            }
            // GetIpv4Address(2) -> (u32 ip, u32 subnet)
            2 => {
                if !matches!(
                    self.state,
                    NetworkState::AccessPointCreated | NetworkState::StationConnected
                ) {
                    return ServiceReply::err(ldn_result::INVALID_STATE);
                }
                let ip = u32::from(detect_local_ipv4());
                let mask = u32::from(Ipv4Addr::new(255, 255, 255, 0));
                let mut out = Vec::with_capacity(8);
                out.extend_from_slice(&ip.to_le_bytes());
                out.extend_from_slice(&mask.to_le_bytes());
                ServiceReply::ok(out)
            }
            // GetDisconnectReason(3) -> u16
            3 => ServiceReply::ok(self.disconnect_reason.to_le_bytes().to_vec()),
            // GetSecurityParameter(4) -> 0x20 bytes
            4 => {
                let mut out = vec![0u8; 0x20];
                out[0..16].copy_from_slice(&self.room.lock().network_info.security_parameter);
                ServiceReply::ok(out)
            }
            // GetNetworkConfig(5) -> 0x20 bytes
            5 => {
                let room = self.room.lock();
                let mut out = vec![0u8; 0x20];
                out[0..8].copy_from_slice(&room.network_info.local_communication_id.to_le_bytes());
                out[0x0A..0x0C].copy_from_slice(&room.network_info.scene_id.to_le_bytes());
                out[0x10..0x12].copy_from_slice(&room.network_info.channel.to_le_bytes());
                out[0x12] = room.network_info.node_count_max;
                drop(room);
                ServiceReply::ok(out)
            }
            // AttachStateChangeEvent(100) -> handle<copy>
            100 => {
                self.pending_events.push(self.state_event.clone());
                ServiceReply::ok(vec![])
            }
            // GetNetworkInfoLatestUpdate(101) -> (NetworkInfo, NodeLatestUpdate[8])
            101 => {
                if !matches!(
                    self.state,
                    NetworkState::AccessPointCreated | NetworkState::StationConnected
                ) {
                    return ServiceReply::err(ldn_result::INVALID_STATE);
                }
                let mut room = self.room.lock();
                let info_bytes = room.network_info.to_bytes().to_vec();
                let mut updates = Vec::with_capacity(MAX_LDN_NODES * 8);
                for slot in &mut room.latest_updates {
                    let state_change = std::mem::take(slot);
                    updates.push(state_change);
                    updates.extend_from_slice(&[0u8; 7]);
                }
                drop(room);
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = info_bytes;
                reply.inline_recv_data = updates;
                reply
            }
            // Scan(102) / ScanPrivate(103)
            102 | 103 => self.handle_scan(),
            // SetWirelessControllerRestriction(104) / SetProtocol(106) / AddAcceptFilterEntry(208) / ClearAcceptFilter(209)
            104 | 106 | 208 | 209 => ServiceReply::ok(vec![]),
            // OpenAccessPoint(200)
            200 => {
                if self.state != NetworkState::Initialized {
                    return ServiceReply::err(ldn_result::INVALID_STATE);
                }
                self.set_state(NetworkState::AccessPoint);
                ServiceReply::ok(vec![])
            }
            // CloseAccessPoint(201)
            201 => {
                if let Some(mut w) = self.host_workers.take() {
                    w.shutdown();
                }
                self.set_state(NetworkState::Initialized);
                ServiceReply::ok(vec![])
            }
            // CreateNetwork(202) / CreateNetworkPrivate(203)
            202 | 203 => match self.start_host_network(ctx.input) {
                Ok(()) => ServiceReply::ok(vec![]),
                Err(code) => ServiceReply::err(code),
            },
            // DestroyNetwork(204)
            204 => {
                if let Some(mut w) = self.host_workers.take() {
                    w.shutdown();
                }
                self.set_state(NetworkState::AccessPoint);
                ServiceReply::ok(vec![])
            }
            // Reject(205)(u32 node_id)
            205 => {
                let node_id = ctx
                    .input
                    .get(0..4)
                    .and_then(|b| b.try_into().ok())
                    .map_or(0, u32::from_le_bytes) as usize;
                if node_id == 0 || node_id >= MAX_LDN_NODES {
                    return ServiceReply::err(ldn_result::NODE_NOT_FOUND);
                }
                let mut room = self.room.lock();
                room.network_info.nodes[node_id].is_connected = 0;
                room.network_info.node_count = room
                    .network_info
                    .nodes
                    .iter()
                    .filter(|n| n.is_connected != 0)
                    .count()
                    .try_into()
                    .unwrap_or(1);
                drop(room);
                self.state_event.signal();
                ServiceReply::ok(vec![])
            }
            // SetAdvertiseData(206)(buffer)
            206 => {
                let data = Self::read_send_buf(ctx, memory, 0);
                if data.len() > 384 {
                    return ServiceReply::err(ldn_result::INVALID_ARGUMENT);
                }
                self.room.lock().network_info.advertise_data = data;
                ServiceReply::ok(vec![])
            }
            // SetStationAcceptPolicy(207)
            207 => {
                if let Some(&policy) = ctx.input.first() {
                    self.room.lock().network_info.station_accept_policy = policy;
                }
                ServiceReply::ok(vec![])
            }
            // OpenStation(300)
            300 => {
                if self.state != NetworkState::Initialized {
                    return ServiceReply::err(ldn_result::INVALID_STATE);
                }
                self.set_state(NetworkState::Station);
                ServiceReply::ok(vec![])
            }
            // CloseStation(301) / InitializeOld(400) / Initialize(402)
            301 | 400 | 402 => {
                self.set_state(NetworkState::Initialized);
                ServiceReply::ok(vec![])
            }
            // Connect(302) / ConnectPrivate(303)
            302 | 303 => self.handle_connect(ctx, memory),
            // Disconnect(304)
            304 => {
                self.disconnect_reason = 1;
                self.set_state(NetworkState::Station);
                ServiceReply::ok(vec![])
            }
            // Finalize(401)
            401 => {
                if let Some(mut w) = self.host_workers.take() {
                    w.shutdown();
                }
                self.set_state(NetworkState::None);
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sf::hipc::HipcMessage;

    fn call(svc: &mut dyn IpcService, cmd: u32, input: &[u8], send: Vec<Vec<u8>>) -> ServiceReply {
        let req = HipcMessage {
            send_data: send,
            ..HipcMessage::default()
        };
        svc.dispatch(&ServiceContext {
            command_id: cmd,
            input,
            request: &req,
        })
    }

    #[test]
    fn two_instance_ldn_loopback_discovery_and_room_join() {
        // Pick an ephemeral free UDP port so parallel test runs never collide.
        let probe = UdpSocket::bind("127.0.0.1:0").expect("pick free port");
        let port = probe.local_addr().unwrap().port();
        drop(probe);

        let cfg = LdnLanConfig {
            bind_ip: Ipv4Addr::LOCALHOST,
            scan_target: Ipv4Addr::LOCALHOST,
            discovery_port: port,
        };

        // Instance 1 (Host AP)
        let mut host_creator = LdnUserServiceCreator::new(cfg);
        assert_eq!(call(&mut host_creator, 0, &[], vec![]).result, 0);
        let mut host = host_creator.take_pending_objects().pop().unwrap();

        assert_eq!(call(host.as_mut(), 402, &[0u8; 8], vec![]).result, 0); // Initialize
        assert_eq!(call(host.as_mut(), 200, &[], vec![]).result, 0); // OpenAccessPoint

        let mut create_in = vec![0u8; 0x94];
        create_in[0x44..0x4B].copy_from_slice(b"Player1");
        create_in[0x74..0x7C].copy_from_slice(&0x0100_1520_0002_2000_u64.to_le_bytes());
        create_in[0x86] = 4; // max 4 players
        assert_eq!(call(host.as_mut(), 202, &create_in, vec![]).result, 0); // CreateNetwork
        assert_eq!(
            call(host.as_mut(), 206, &[], vec![b"MK8D-ROOM".to_vec()]).result,
            0
        );

        // Instance 2 (Client Station)
        let mut cli_creator = LdnUserServiceCreator::new(cfg);
        assert_eq!(call(&mut cli_creator, 0, &[], vec![]).result, 0);
        let mut cli = cli_creator.take_pending_objects().pop().unwrap();

        assert_eq!(call(cli.as_mut(), 402, &[0u8; 8], vec![]).result, 0); // Initialize
        assert_eq!(call(cli.as_mut(), 300, &[], vec![]).result, 0); // OpenStation

        // Scan over real UDP loopback and verify Host's 0x480 NetworkInfo + advertise payload.
        let scan = call(cli.as_mut(), 102, &[], vec![]);
        assert_eq!(scan.result, 0);
        let found_count = u16::from_le_bytes(scan.output[0..2].try_into().unwrap());
        assert_eq!(found_count, 1);
        assert_eq!(scan.recv_data.len(), NETWORK_INFO_SIZE);
        let discovered = NetworkInfo::from_bytes(&scan.recv_data).expect("parse NetworkInfo");
        assert_eq!(discovered.local_communication_id, 0x0100_1520_0002_2000);
        assert_eq!(discovered.advertise_data, b"MK8D-ROOM");
        assert_eq!(discovered.node_count, 1);

        // Connect over real TCP loopback.
        let mut conn_in = vec![0u8; 0x7C];
        conn_in[0x44..0x4B].copy_from_slice(b"Player2");
        let conn_reply = call(cli.as_mut(), 302, &conn_in, vec![scan.recv_data]);
        assert_eq!(conn_reply.result, 0);

        // Both Host and Client observe 2 connected nodes!
        let cli_info_reply = call(cli.as_mut(), 1, &[], vec![]);
        let cli_info = NetworkInfo::from_bytes(&cli_info_reply.recv_data).unwrap();
        assert_eq!(cli_info.node_count, 2);
        assert_eq!(cli_info.nodes[0].is_connected, 1);
        assert_eq!(cli_info.nodes[1].is_connected, 1);
        assert!(cli_info.nodes[1].user_name.starts_with(b"Player2"));

        let host_info_reply = call(host.as_mut(), 1, &[], vec![]);
        let host_info = NetworkInfo::from_bytes(&host_info_reply.recv_data).unwrap();
        assert_eq!(host_info.node_count, 2);

        // Clean shutdown.
        assert_eq!(call(cli.as_mut(), 304, &[], vec![]).result, 0);
        assert_eq!(call(host.as_mut(), 204, &[], vec![]).result, 0);
        assert_eq!(call(host.as_mut(), 401, &[], vec![]).result, 0);
    }
}
