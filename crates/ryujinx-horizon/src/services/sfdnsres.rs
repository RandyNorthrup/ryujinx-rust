// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The `sfdnsres` DNS resolution service.
//!
//! Port of C# `Ryujinx.HLE.HOS.Services.Sockets.Sfdnsres.IResolver`. Performs
//! real host DNS lookups via [`std::net::ToSocketAddrs`] and packs results into
//! Switch's `0xBEEFCAFE` `AddrInfoSerialized` wire format.

use std::net::{Ipv4Addr, SocketAddr, ToSocketAddrs};

use crate::services::UNKNOWN_COMMAND;
use crate::sf::service::{IpcService, RequestMemory, ServiceContext, ServiceReply};

/// Nintendo Switch serialized `addrinfo` header magic (`0xBEEFCAFE`).
pub const ADDRINFO_MAGIC: u32 = 0xBEEF_CAFE;

/// `sfdnsres` CMIF command ids.
pub mod command {
    /// `GetHostByNameRequest`.
    pub const GET_HOST_BY_NAME: u32 = 2;
    /// `GetHostByAddrRequest`.
    pub const GET_HOST_BY_ADDR: u32 = 3;
    /// `GetHostStringErrorRequest`.
    pub const GET_HOST_STRING_ERROR: u32 = 4;
    /// `GetGaiStringErrorRequest`.
    pub const GET_GAI_STRING_ERROR: u32 = 5;
    /// `GetAddrInfoRequest`.
    pub const GET_ADDR_INFO: u32 = 6;
    /// `GetNameInfoRequest`.
    pub const GET_NAME_INFO: u32 = 7;
    /// `GetCancelHandleRequest`.
    pub const GET_CANCEL_HANDLE: u32 = 8;
    /// `CancelRequest`.
    pub const CANCEL_REQUEST: u32 = 9;
    /// `GetHostByNameRequestWithOptions`.
    pub const GET_HOST_BY_NAME_WITH_OPTIONS: u32 = 10;
    /// `GetHostByAddrRequestWithOptions`.
    pub const GET_HOST_BY_ADDR_WITH_OPTIONS: u32 = 11;
    /// `GetAddrInfoRequestWithOptions`.
    pub const GET_ADDR_INFO_WITH_OPTIONS: u32 = 12;
    /// `GetNameInfoRequestWithOptions`.
    pub const GET_NAME_INFO_WITH_OPTIONS: u32 = 13;
    /// `ResolverSetOptionRequest`.
    pub const RESOLVER_SET_OPTION: u32 = 14;
}

/// `sfdnsres` (`IResolver`) IPC service.
#[derive(Debug, Default)]
pub struct SfdnsresResolver {
    next_cancel_handle: u32,
}

impl SfdnsresResolver {
    /// Create a new DNS resolver instance.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            next_cancel_handle: 1,
        }
    }

    fn read_cstr(ctx: &ServiceContext, memory: Option<&dyn RequestMemory>, idx: usize) -> String {
        let raw = ctx.request.send_data.get(idx).cloned().unwrap_or_else(|| {
            memory.map_or_else(Vec::new, |mem| {
                ctx.request
                    .send_buffers
                    .get(idx)
                    .map_or_else(Vec::new, |desc| {
                        mem.read(desc.address, usize::try_from(desc.size).unwrap_or(0))
                    })
            })
        });
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        String::from_utf8_lossy(&raw[..end]).into_owned()
    }

    /// Resolve IPv4 addresses for `host` using the host OS resolver.
    fn resolve_ipv4(host: &str, port: u16) -> Vec<Ipv4Addr> {
        if host.is_empty() {
            return Vec::new();
        }
        if let Ok(ip) = host.parse::<Ipv4Addr>() {
            return vec![ip];
        }
        let Ok(iter) = (host, port).to_socket_addrs() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for addr in iter {
            if let SocketAddr::V4(v4) = addr {
                if !out.contains(v4.ip()) {
                    out.push(*v4.ip());
                }
            }
        }
        out
    }

    /// Pack resolved IPv4 addresses into Switch's big-endian `AddrInfoSerialized`
    /// binary stream terminated by a `0u32` sentinel.
    #[must_use]
    pub fn serialize_addrinfos(host: &str, addrs: &[Ipv4Addr], port: u16) -> Vec<u8> {
        Self::serialize_addrinfos_with_hints(host, addrs, port, 0, 0)
    }

    /// Pack resolved IPv4 addresses into Switch's big-endian `AddrInfoSerialized`
    /// format propagating `socktype` and `protocol` from the caller's hints.
    #[must_use]
    pub fn serialize_addrinfos_with_hints(
        host: &str,
        addrs: &[Ipv4Addr],
        port: u16,
        socktype: i32,
        protocol: i32,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        for &ip in addrs {
            // AddrInfoSerializedHeader (6 * u32, big-endian network order):
            // magic, flags, family (AF_INET=2), socktype, protocol, addrlen (16)
            out.extend_from_slice(&ADDRINFO_MAGIC.to_be_bytes());
            out.extend_from_slice(&0i32.to_be_bytes());
            out.extend_from_slice(&2i32.to_be_bytes());
            out.extend_from_slice(&socktype.to_be_bytes());
            out.extend_from_slice(&protocol.to_be_bytes());
            out.extend_from_slice(&16u32.to_be_bytes());

            // AddrInfo4 (16 bytes): len(4), family(2), port(u16 BE), reversed-endian IPv4, pad(8)
            out.push(4);
            out.push(2);
            out.extend_from_slice(&port.to_be_bytes());
            let mut octets = ip.octets();
            octets.reverse();
            out.extend_from_slice(&octets);
            out.extend_from_slice(&[0u8; 8]);

            // NUL-terminated canonical host name.
            out.extend_from_slice(host.as_bytes());
            out.push(0);
        }
        // End-of-list 0u32 sentinel.
        out.extend_from_slice(&0u32.to_be_bytes());
        out
    }

    /// Pack resolved IPv4 addresses into Switch's `HostEnt` serialized format.
    #[must_use]
    pub fn serialize_hostent(host: &str, addrs: &[Ipv4Addr]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(host.as_bytes());
        out.push(0);
        // 0 aliases (big-endian u32).
        out.extend_from_slice(&0u32.to_be_bytes());
        // addrtype = AF_INET (2), addrlen = 4 (both big-endian u16).
        out.extend_from_slice(&2u16.to_be_bytes());
        out.extend_from_slice(&4u16.to_be_bytes());
        // Address count (big-endian u32) followed by IPv4 bytes.
        let count = u32::try_from(addrs.len()).unwrap_or(u32::MAX);
        out.extend_from_slice(&count.to_be_bytes());
        for ip in addrs {
            out.extend_from_slice(&ip.octets());
        }
        out
    }

    fn write_response(
        with_options: bool,
        serialized_len: usize,
        gai_err: i32,
        h_err: i32,
    ) -> Vec<u8> {
        let len_i32 = i32::try_from(serialized_len).unwrap_or(i32::MAX);
        let mut out = Vec::with_capacity(16);
        if with_options {
            out.extend_from_slice(&len_i32.to_le_bytes());
            out.extend_from_slice(&gai_err.to_le_bytes());
            out.extend_from_slice(&h_err.to_le_bytes());
            out.extend_from_slice(&0i32.to_le_bytes());
        } else {
            out.extend_from_slice(&h_err.to_le_bytes());
            out.extend_from_slice(&gai_err.to_le_bytes());
            out.extend_from_slice(&len_i32.to_le_bytes());
        }
        out
    }

    /// Parse a numeric or well-known IANA service name (e.g. `"https"`, `"http"`).
    fn parse_service_port(service: &str) -> Option<u16> {
        if service.is_empty() {
            return Some(0);
        }
        if let Ok(p) = service.parse::<u16>() {
            return Some(p);
        }
        match service.to_ascii_lowercase().as_str() {
            "http" | "www" | "ws" => Some(80),
            "https" | "wss" => Some(443),
            "ftp" => Some(21),
            "ssh" => Some(22),
            "domain" | "dns" => Some(53),
            "ntp" => Some(123),
            "irc" => Some(6667),
            _ => None,
        }
    }

    fn handle_get_addr_info(
        ctx: &ServiceContext,
        memory: Option<&dyn RequestMemory>,
        with_options: bool,
    ) -> ServiceReply {
        let host = Self::read_cstr(ctx, memory, 0);
        let service = Self::read_cstr(ctx, memory, 1);
        let Some(port) = Self::parse_service_port(&service) else {
            // GaiError::Service = 9
            return ServiceReply::ok(Self::write_response(with_options, 0, 9, 4));
        };

        // Optional serialized hints in send buffer 2 (big-endian AddrInfoSerializedHeader).
        let hints_raw = ctx.request.send_data.get(2).cloned().unwrap_or_else(|| {
            memory.map_or_else(Vec::new, |mem| {
                ctx.request
                    .send_buffers
                    .get(2)
                    .map_or_else(Vec::new, |desc| {
                        mem.read(desc.address, usize::try_from(desc.size).unwrap_or(0))
                    })
            })
        });
        let (hint_socktype, hint_proto) = if hints_raw.len() >= 20
            && u32::from_be_bytes(hints_raw[0..4].try_into().unwrap_or([0; 4])) == ADDRINFO_MAGIC
        {
            (
                i32::from_be_bytes(hints_raw[12..16].try_into().unwrap_or([0; 4])),
                i32::from_be_bytes(hints_raw[16..20].try_into().unwrap_or([0; 4])),
            )
        } else {
            (0, 0)
        };

        let addrs = Self::resolve_ipv4(&host, port);
        if addrs.is_empty() {
            // GaiError::NoName = 8, NetDbError::HostNotFound = 1
            return ServiceReply::ok(Self::write_response(with_options, 0, 8, 1));
        }
        let packed =
            Self::serialize_addrinfos_with_hints(&host, &addrs, port, hint_socktype, hint_proto);
        let mut reply = ServiceReply::ok(Self::write_response(with_options, packed.len(), 0, 0));
        reply.recv_data = packed;
        reply
    }

    fn handle_get_host_by_name(
        ctx: &ServiceContext,
        memory: Option<&dyn RequestMemory>,
        with_options: bool,
    ) -> ServiceReply {
        let host = Self::read_cstr(ctx, memory, 0);
        let addrs = Self::resolve_ipv4(&host, 0);
        if addrs.is_empty() {
            return ServiceReply::ok(Self::write_response(with_options, 0, 8, 1));
        }
        let packed = Self::serialize_hostent(&host, &addrs);
        let mut reply = ServiceReply::ok(Self::write_response(with_options, packed.len(), 0, 0));
        reply.recv_data = packed;
        reply
    }
}

impl IpcService for SfdnsresResolver {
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
            command::GET_HOST_BY_NAME => Self::handle_get_host_by_name(ctx, memory, false),
            command::GET_HOST_BY_NAME_WITH_OPTIONS => {
                Self::handle_get_host_by_name(ctx, memory, true)
            }
            command::GET_HOST_BY_ADDR | command::GET_HOST_BY_ADDR_WITH_OPTIONS => {
                let with_opts = ctx.command_id == command::GET_HOST_BY_ADDR_WITH_OPTIONS;
                ServiceReply::ok(Self::write_response(with_opts, 0, 8, 1))
            }
            command::GET_HOST_STRING_ERROR => {
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = b"Resolver Error\0".to_vec();
                reply
            }
            command::GET_GAI_STRING_ERROR => {
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = b"Success\0".to_vec();
                reply
            }
            command::GET_ADDR_INFO => Self::handle_get_addr_info(ctx, memory, false),
            command::GET_ADDR_INFO_WITH_OPTIONS => Self::handle_get_addr_info(ctx, memory, true),
            command::GET_NAME_INFO | command::GET_NAME_INFO_WITH_OPTIONS => {
                ServiceReply::ok(vec![0u8; 8])
            }
            command::GET_CANCEL_HANDLE => {
                let h = self.next_cancel_handle;
                self.next_cancel_handle = self.next_cancel_handle.wrapping_add(1).max(1);
                ServiceReply::ok(h.to_le_bytes().to_vec())
            }
            command::CANCEL_REQUEST | command::RESOLVER_SET_OPTION => ServiceReply::ok(vec![]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sf::hipc::HipcMessage;

    #[test]
    fn resolves_localhost_into_packed_addrinfo() {
        let mut resolver = SfdnsresResolver::new();
        let req = HipcMessage {
            send_data: vec![b"localhost\0".to_vec(), b"443\0".to_vec()],
            ..HipcMessage::default()
        };
        let ctx = ServiceContext {
            command_id: command::GET_ADDR_INFO,
            input: &[0u8; 16],
            request: &req,
        };
        let reply = resolver.dispatch(&ctx);
        assert_eq!(reply.result, 0);
        let gai_err = i32::from_le_bytes(reply.output[4..8].try_into().unwrap());
        let packed_len = i32::from_le_bytes(reply.output[8..12].try_into().unwrap());
        assert_eq!(gai_err, 0);
        assert!(packed_len > 40);
        assert_eq!(&reply.recv_data[0..4], &ADDRINFO_MAGIC.to_be_bytes());
        // Port 443 in big-endian at offset 24 + 2 = 26.
        assert_eq!(
            u16::from_be_bytes([reply.recv_data[26], reply.recv_data[27]]),
            443
        );
    }
}
