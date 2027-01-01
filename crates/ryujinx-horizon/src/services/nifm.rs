// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The `nifm` network interface manager (`nifm:u`, `nifm:a`, `nifm:s`).
//!
//! Port of C# `Ryujinx.HLE.HOS.Services.Nifm.{IStaticService,IGeneralService,IRequest}`.
//! Probes the host's active local IPv4 address (falling back to `127.0.0.1`),
//! reports Wi-Fi connected status, and manages `IRequest` lifecycle events.

use std::net::{Ipv4Addr, SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicU32, Ordering};

use crate::services::UNKNOWN_COMMAND;
use crate::sf::event::ServiceEvent;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

static NEXT_CLIENT_ID: AtomicU32 = AtomicU32::new(1);

/// Determine the host's primary outbound IPv4 address via a non-transmitting
/// UDP `connect` probe (fallback `127.0.0.1`).
#[must_use]
pub fn detect_local_ipv4() -> Ipv4Addr {
    UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))
        .and_then(|s| {
            s.connect("8.8.8.8:80")?;
            s.local_addr()
        })
        .ok()
        .and_then(|addr| match addr {
            SocketAddr::V4(v4) => Some(*v4.ip()),
            SocketAddr::V6(_) => None,
        })
        .unwrap_or(Ipv4Addr::LOCALHOST)
}

/// `nifm:u` / `nifm:a` / `nifm:s` root static service.
#[derive(Default)]
pub struct NifmStaticService {
    pending: Vec<Box<dyn IpcService>>,
}

impl NifmStaticService {
    /// Construct a new `nifm` static service.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }
}

impl IpcService for NifmStaticService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // CreateGeneralServiceOld(4) / CreateGeneralService(5)
            4 | 5 => {
                self.pending.push(Box::new(NifmGeneralService::new()));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `nn::nifm::detail::IGeneralService`.
pub struct NifmGeneralService {
    client_id: u32,
    pending: Vec<Box<dyn IpcService>>,
}

impl NifmGeneralService {
    fn new() -> Self {
        let client_id = NEXT_CLIENT_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            client_id,
            pending: Vec::new(),
        }
    }

    fn write_ip_and_dns_settings(ip: Ipv4Addr) -> Vec<u8> {
        let octets = ip.octets();
        let mut out = Vec::with_capacity(24);
        // IpAddressSetting (13 bytes): is_automatic(1), ip(4), subnet(4), gateway(4)
        out.push(1);
        out.extend_from_slice(&octets);
        out.extend_from_slice(&[255, 255, 255, 0]);
        out.extend_from_slice(&[octets[0], octets[1], octets[2], 1]);
        // DnsSetting (9 bytes): is_automatic(1), primary(4), secondary(4)
        out.push(1);
        out.extend_from_slice(&[1, 1, 1, 1]);
        out.extend_from_slice(&[8, 8, 8, 8]);
        out
    }
}

impl IpcService for NifmGeneralService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetClientId() -> buffer<u32, 0x1a>
            1 => {
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = self.client_id.to_le_bytes().to_vec();
                reply
            }
            // CreateScanRequest(2) -> object<IScanRequest>
            2 => {
                self.pending.push(Box::new(NifmScanRequest::default()));
                ServiceReply::ok(vec![])
            }
            // CreateRequest(u32 version) -> object<IRequest>
            4 => {
                self.pending.push(Box::new(NifmRequest::new()));
                ServiceReply::ok(vec![])
            }
            // GetCurrentNetworkProfile(5) / GetNetworkProfile(6) -> buffer<NetworkProfileData, 0x1a, 0x17c>
            // GetCurrentNetworkProfileV2(101) [Switch 2] -> buffer<NetworkProfileDataV2, 0x1a, 0x1b4>
            5 | 6 | 101 => {
                let ip = detect_local_ipv4();
                let size = if ctx.command_id == 101 { 0x1B4 } else { 0x17C };
                let mut profile = vec![0u8; size];
                let name = b"SwitchEmuNetwork";
                // UUID at 0x00..0x10, Name at 0x10..0x50
                profile[0] = 0x52;
                profile[1] = 0x59;
                profile[0x10..0x10 + name.len()].copy_from_slice(name);
                let settings = Self::write_ip_and_dns_settings(ip);
                // IpSettingData near end of profile (0x114)
                profile[0x114..0x114 + settings.len()].copy_from_slice(&settings);
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = profile;
                reply
            }
            // GetCurrentIpAddress() -> IpV4Address (4 bytes)
            12 => {
                let ip = detect_local_ipv4();
                ServiceReply::ok(ip.octets().to_vec())
            }
            // GetCurrentAccessPoint(13) -> buffer<0x48>
            13 => {
                let mut ap = vec![0u8; 0x48];
                let ssid = b"SwitchEmuNetwork";
                ap[0x06] = u8::try_from(ssid.len()).unwrap_or(0);
                ap[0x07..0x07 + ssid.len()].copy_from_slice(ssid);
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = ap;
                reply
            }
            // GetCurrentIpConfigInfo() -> (IpAddressSetting, DnsSetting)
            15 => {
                let ip = detect_local_ipv4();
                ServiceReply::ok(Self::write_ip_and_dns_settings(ip))
            }
            // IsWirelessCommunicationEnabled(17) / IsAnyInternetRequestAccepted(21) /
            // IsAnyForegroundRequestAccepted(22) -> bool (true).
            17 | 21 | 22 => ServiceReply::ok(vec![1]),
            // GetInternetConnectionStatus() -> (type=WiFi(1), strength=3, state=Connected(4))
            18 => ServiceReply::ok(vec![1, 3, 4, 0]),
            // IsEthernetCommunicationEnabled(20) -> bool
            20 => ServiceReply::ok(vec![0]),
            // ConfirmSystemAvailability(28)
            28 => ServiceReply::ok(vec![]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `nn::nifm::detail::IScanRequest`.
#[derive(Default)]
struct NifmScanRequest {
    event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
}

impl IpcService for NifmScanRequest {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // Submit(0)
            0 => {
                self.event.signal();
                ServiceReply::ok(vec![])
            }
            // IsProcessing(1) -> bool (false: finished)
            1 => ServiceReply::ok(vec![0]),
            // GetResult(2) / SetChannels(4)
            2 | 4 => ServiceReply::ok(vec![]),
            // GetSystemEventReadableHandle(3) -> handle<copy>
            3 => {
                self.pending_events.push(self.event.clone());
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// `nifm` Horizon error module (110).
const NIFM_MODULE: u32 = 110;
/// `ResultPendingConnection` (module 110, desc 111): returned by `IRequest::GetResult`
/// while transitioning `OnHold` -> `Accepted` (Horizon OS `nifm` IPC contract).
const RESULT_PENDING_CONNECTION: u32 = (111 << 9) | NIFM_MODULE;
/// `NifmResult::Unknown180` (module 110, desc 180): returned by `IRequest::GetAppletInfo`
/// when `GetResult()` is `Success` (matching Ryubing `Request.cs:113`).
const RESULT_APPLET_INFO_UNAVAILABLE: u32 = (180 << 9) | NIFM_MODULE;

/// Request state matching Switch `nn::nifm::RequestState`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestState {
    /// Not yet submitted (or error/free).
    NotSubmitted = 1,
    /// Submitted and pending connection.
    OnHold = 2,
    /// Accepted and online.
    Accepted = 3,
}

/// `nn::nifm::detail::IRequest`.
pub struct NifmRequest {
    state: RequestState,
    event0: ServiceEvent,
    event1: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
}

impl NifmRequest {
    fn new() -> Self {
        Self {
            state: RequestState::NotSubmitted,
            event0: ServiceEvent::new(),
            event1: ServiceEvent::new(),
            pending_events: Vec::new(),
        }
    }

    fn update_state(&mut self, new_state: RequestState) {
        self.state = new_state;
        self.event0.signal();
    }
}

impl IpcService for NifmRequest {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetRequestState() -> u32
            0 => ServiceReply::ok((self.state as u32).to_le_bytes().to_vec()),
            // GetResult()
            1 => match self.state {
                RequestState::OnHold => {
                    self.update_state(RequestState::Accepted);
                    ServiceReply::err(RESULT_PENDING_CONNECTION)
                }
                RequestState::NotSubmitted | RequestState::Accepted => ServiceReply::ok(vec![]),
            },
            // GetSystemEventReadableHandles() -> (handle<copy>, handle<copy>)
            2 => {
                self.pending_events.push(self.event0.clone());
                self.pending_events.push(self.event1.clone());
                ServiceReply::ok(vec![])
            }
            // Cancel()
            3 => {
                self.update_state(RequestState::NotSubmitted);
                ServiceReply::ok(vec![])
            }
            // Submit() -- transition straight to `Accepted` and signal `event0`
            // (matching Ryujinx `Request.Submit`) so guests polling `GetRequestState`
            // without calling `GetResult` first never deadlock in `OnHold`.
            4 => {
                if self.state == RequestState::NotSubmitted {
                    self.update_state(RequestState::Accepted);
                }
                ServiceReply::ok(vec![])
            }
            // SetRequirement / SetRequirementPreset / SetConnectionConfirmationOption / etc.
            5..=18 | 23..=25 => ServiceReply::ok(vec![]),
            // GetAppletInfo(u32 theme_color) -> (u32, u32, u32, buffer)
            21 => ServiceReply::err(RESULT_APPLET_INFO_UNAVAILABLE),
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

    fn call(svc: &mut dyn IpcService, cmd: u32) -> ServiceReply {
        let req = HipcMessage::default();
        let ctx = ServiceContext {
            command_id: cmd,
            input: &[],
            request: &req,
        };
        svc.dispatch(&ctx)
    }

    #[test]
    fn nifm_request_lifecycle_and_ip_queries() {
        let mut root = NifmStaticService::new();
        assert_eq!(call(&mut root, 5).result, 0);
        let mut general = root.take_pending_objects().pop().expect("IGeneralService");

        let ip_reply = call(general.as_mut(), 12);
        assert_eq!(ip_reply.result, 0);
        assert_eq!(ip_reply.output.len(), 4);

        let status = call(general.as_mut(), 18);
        assert_eq!(status.output[0..3], [1, 3, 4]); // WiFi, strength 3, Connected

        assert_eq!(call(general.as_mut(), 4).result, 0);
        let mut req = general.take_pending_objects().pop().expect("IRequest");
        assert_eq!(
            u32::from_le_bytes(call(req.as_mut(), 0).output[0..4].try_into().unwrap()),
            RequestState::NotSubmitted as u32
        );
        assert_eq!(call(req.as_mut(), 4).result, 0);
        assert_eq!(
            u32::from_le_bytes(call(req.as_mut(), 0).output[0..4].try_into().unwrap()),
            RequestState::Accepted as u32
        );
        assert_eq!(call(req.as_mut(), 1).result, 0);
    }
}
