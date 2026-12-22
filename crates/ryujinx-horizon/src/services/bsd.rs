// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The BSD sockets service (`bsd:u`, `bsd:s`, `bsdcfg`).
//!
//! Port of C# `Ryujinx.HLE.HOS.Services.Sockets.Bsd.IClient`. Backed by real
//! host OS TCP and UDP sockets (`std::net::{TcpListener, TcpStream, UdpSocket}`)
//! managed inside a shared [`BsdSocketTable`] so [`super::ssl`] can attach TLS
//! connections directly to live BSD file descriptors.

use std::collections::BTreeMap;
use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, Shutdown, SocketAddr, SocketAddrV4, TcpListener, TcpStream, UdpSocket};
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;

use crate::services::UNKNOWN_COMMAND;
use crate::sf::service::{IpcService, RequestMemory, ServiceContext, ServiceReply};

/// `AF_INET` (IPv4) address family.
pub const AF_INET: i32 = 2;
/// `SOCK_STREAM` (TCP).
pub const SOCK_STREAM: i32 = 1;
/// `SOCK_DGRAM` (UDP).
pub const SOCK_DGRAM: i32 = 2;
/// Non-blocking socket creation flag (`SOCK_NONBLOCK` shifted in Nintendo SDK).
const SOCK_NONBLOCK_BIT: i32 = 0x2000_0000;
/// Mask for base socket type bits.
const SOCK_TYPE_MASK: i32 = 0x0FFF_FFFF;

/// BSD/Linux errno constants returned by `bsd:u`/`bsd:s`.
pub mod errno {
    /// Success (`0`).
    pub const SUCCESS: i32 = 0;
    /// Bad file descriptor (`EBADF`).
    pub const EBADF: i32 = 9;
    /// Resource temporarily unavailable / would block (`EAGAIN`/`EWOULDBLOCK`).
    pub const EAGAIN: i32 = 11;
    /// Invalid argument (`EINVAL`).
    pub const EINVAL: i32 = 22;
    /// Too many open files (`EMFILE`).
    pub const EMFILE: i32 = 24;
    /// Broken pipe (`EPIPE`).
    pub const EPIPE: i32 = 32;
    /// Operation not supported (`EOPNOTSUPP`).
    pub const EOPNOTSUPP: i32 = 95;
    /// Address family not supported (`EAFNOSUPPORT`).
    pub const EAFNOSUPPORT: i32 = 97;
    /// Address already in use (`EADDRINUSE`).
    pub const EADDRINUSE: i32 = 98;
    /// Cannot assign requested address (`EADDRNOTAVAIL`).
    pub const EADDRNOTAVAIL: i32 = 99;
    /// Connection reset by peer (`ECONNRESET`).
    pub const ECONNRESET: i32 = 104;
    /// Transport endpoint is not connected (`ENOTCONN`).
    pub const ENOTCONN: i32 = 107;
    /// Connection timed out (`ETIMEDOUT`).
    pub const ETIMEDOUT: i32 = 110;
    /// Connection refused (`ECONNREFUSED`).
    pub const ECONNREFUSED: i32 = 111;
    /// Operation now in progress (`EINPROGRESS`).
    pub const EINPROGRESS: i32 = 115;
}

/// Convert a host [`io::Error`] into a Switch/Linux BSD errno.
#[must_use]
pub fn io_error_to_errno(err: &io::Error) -> i32 {
    match err.kind() {
        io::ErrorKind::WouldBlock => errno::EAGAIN,
        io::ErrorKind::ConnectionRefused => errno::ECONNREFUSED,
        io::ErrorKind::ConnectionReset | io::ErrorKind::ConnectionAborted => errno::ECONNRESET,
        io::ErrorKind::NotConnected => errno::ENOTCONN,
        io::ErrorKind::AddrInUse => errno::EADDRINUSE,
        io::ErrorKind::AddrNotAvailable => errno::EADDRNOTAVAIL,
        io::ErrorKind::BrokenPipe => errno::EPIPE,
        io::ErrorKind::TimedOut => errno::ETIMEDOUT,
        _ => errno::EINVAL,
    }
}

/// 16-byte Nintendo/BSD `sockaddr_in` wire representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BsdSockAddr {
    /// Structure length (0 or 16).
    pub length: u8,
    /// Address family (`AF_INET = 2`).
    pub family: u8,
    /// Port in host byte order (serialized big-endian on wire).
    pub port: u16,
    /// IPv4 octets.
    pub ip: [u8; 4],
}

impl BsdSockAddr {
    /// Wire size of `sockaddr_in`.
    pub const SIZE: usize = 16;

    /// Parse a 16-byte `sockaddr_in` buffer.
    #[must_use]
    pub const fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 8 {
            return None;
        }
        Some(Self {
            length: bytes[0],
            family: bytes[1],
            port: u16::from_be_bytes([bytes[2], bytes[3]]),
            ip: [bytes[4], bytes[5], bytes[6], bytes[7]],
        })
    }

    /// Encode to 16 wire bytes.
    #[must_use]
    pub fn to_bytes(self) -> [u8; Self::SIZE] {
        let mut out = [0u8; Self::SIZE];
        out[0] = self.length;
        out[1] = self.family;
        out[2..4].copy_from_slice(&self.port.to_be_bytes());
        out[4..8].copy_from_slice(&self.ip);
        out
    }

    /// Convert to a Rust [`SocketAddrV4`].
    #[must_use]
    pub const fn to_v4(self) -> SocketAddrV4 {
        SocketAddrV4::new(
            Ipv4Addr::new(self.ip[0], self.ip[1], self.ip[2], self.ip[3]),
            self.port,
        )
    }

    /// Construct from a [`SocketAddr`].
    #[must_use]
    pub const fn from_socket_addr(addr: SocketAddr) -> Self {
        match addr {
            SocketAddr::V4(v4) => Self {
                length: 0,
                family: 2, // AF_INET
                port: v4.port(),
                ip: v4.ip().octets(),
            },
            SocketAddr::V6(_) => Self {
                length: 0,
                family: 0,
                port: 0,
                ip: [0; 4],
            },
        }
    }
}

/// Live socket or eventfd entry owned by [`BsdSocketTable`].
pub enum BsdEntry {
    /// Unbound/unconnected TCP socket waiting for `bind` or `connect`.
    TcpUnbound {
        /// Optional address recorded by `bind()` before `listen()`.
        bound: Option<SocketAddrV4>,
        /// Non-blocking flag.
        nonblocking: bool,
    },
    /// Listening TCP server socket.
    TcpListener {
        /// Host TCP listener.
        listener: TcpListener,
        /// Non-blocking flag.
        nonblocking: bool,
    },
    /// Connected TCP stream socket.
    TcpStream {
        /// Host TCP stream.
        stream: TcpStream,
        /// Non-blocking flag.
        nonblocking: bool,
    },
    /// UDP datagram socket.
    Udp {
        /// Host UDP socket.
        socket: UdpSocket,
        /// Optional connected peer address (`connect()` on UDP).
        peer: Option<SocketAddrV4>,
        /// Non-blocking flag.
        nonblocking: bool,
    },
    /// Linux-style `eventfd` counter.
    EventFd {
        /// Counter value.
        counter: u64,
        /// Non-blocking flag.
        nonblocking: bool,
    },
}

/// Process-wide BSD descriptor table shared between `bsd:u`/`bsd:s` and `ssl`.
#[derive(Default)]
pub struct BsdSocketTable {
    entries: BTreeMap<i32, BsdEntry>,
    next_fd: i32,
}

impl BsdSocketTable {
    /// Maximum descriptors allowed per process (matching Switch `FD_SETSIZE`).
    const MAX_FDS: usize = 128;

    /// Allocate a new empty table.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            next_fd: 1,
        }
    }

    /// Insert a new entry and return its file descriptor (or `None` if full).
    pub fn insert(&mut self, entry: BsdEntry) -> Option<i32> {
        if self.entries.len() >= Self::MAX_FDS {
            return None;
        }
        let mut fd = self.next_fd.max(1);
        while self.entries.contains_key(&fd) {
            fd = if fd >= 1024 { 1 } else { fd + 1 };
        }
        self.next_fd = fd + 1;
        self.entries.insert(fd, entry);
        Some(fd)
    }

    /// Look up an entry immutably.
    #[must_use]
    pub fn get(&self, fd: i32) -> Option<&BsdEntry> {
        self.entries.get(&fd)
    }

    /// Look up an entry mutably.
    pub fn get_mut(&mut self, fd: i32) -> Option<&mut BsdEntry> {
        self.entries.get_mut(&fd)
    }

    /// Remove and drop an entry.
    pub fn remove(&mut self, fd: i32) -> Option<BsdEntry> {
        self.entries.remove(&fd)
    }

    /// Clone a connected [`TcpStream`] handle for `ssl` (`SetSocketDescriptor`).
    #[must_use]
    pub fn try_clone_tcp_stream(&self, fd: i32) -> Option<TcpStream> {
        match self.entries.get(&fd) {
            Some(BsdEntry::TcpStream { stream, .. }) => stream.try_clone().ok(),
            _ => None,
        }
    }

    /// Duplicate an existing file descriptor (used by `DuplicateSocket`).
    pub fn duplicate(&mut self, fd: i32) -> Option<i32> {
        let cloned = match self.entries.get(&fd)? {
            BsdEntry::TcpUnbound { bound, nonblocking } => BsdEntry::TcpUnbound {
                bound: *bound,
                nonblocking: *nonblocking,
            },
            BsdEntry::TcpListener {
                listener,
                nonblocking,
            } => BsdEntry::TcpListener {
                listener: listener.try_clone().ok()?,
                nonblocking: *nonblocking,
            },
            BsdEntry::TcpStream {
                stream,
                nonblocking,
            } => BsdEntry::TcpStream {
                stream: stream.try_clone().ok()?,
                nonblocking: *nonblocking,
            },
            BsdEntry::Udp {
                socket,
                peer,
                nonblocking,
            } => BsdEntry::Udp {
                socket: socket.try_clone().ok()?,
                peer: *peer,
                nonblocking: *nonblocking,
            },
            BsdEntry::EventFd {
                counter,
                nonblocking,
            } => BsdEntry::EventFd {
                counter: *counter,
                nonblocking: *nonblocking,
            },
        };
        self.insert(cloned)
    }
}

/// Shared handle to a [`BsdSocketTable`].
pub type SharedBsdTable = Arc<Mutex<BsdSocketTable>>;

/// CMIF command ids for `bsd:u` / `bsd:s`.
pub mod command {
    /// `RegisterClient` (`Initialize`).
    pub const REGISTER_CLIENT: u32 = 0;
    /// `StartMonitoring`.
    pub const START_MONITORING: u32 = 1;
    /// `Socket(domain, type, protocol) -> (fd, errno)`.
    pub const SOCKET: u32 = 2;
    /// `SocketExempt(domain, type, protocol) -> (fd, errno)`.
    pub const SOCKET_EXEMPT: u32 = 3;
    /// `Select`.
    pub const SELECT: u32 = 5;
    /// `Poll(nfds, timeout, fds_in) -> (ret, errno, fds_out)`.
    pub const POLL: u32 = 6;
    /// `Recv(fd, flags) -> (ret, errno, buf)`.
    pub const RECV: u32 = 8;
    /// `RecvFrom(fd, flags) -> (ret, errno, addrlen, buf, addr)`.
    pub const RECV_FROM: u32 = 9;
    /// `Send(fd, flags, buf) -> (ret, errno)`.
    pub const SEND: u32 = 10;
    /// `SendTo(fd, flags, buf, addr) -> (ret, errno)`.
    pub const SEND_TO: u32 = 11;
    /// `Accept(fd) -> (new_fd, errno, addrlen, addr)`.
    pub const ACCEPT: u32 = 12;
    /// `Bind(fd, addr) -> (ret, errno)`.
    pub const BIND: u32 = 13;
    /// `Connect(fd, addr) -> (ret, errno)`.
    pub const CONNECT: u32 = 14;
    /// `GetPeerName(fd) -> (ret, errno, addrlen, addr)`.
    pub const GET_PEER_NAME: u32 = 15;
    /// `GetSockName(fd) -> (ret, errno, addrlen, addr)`.
    pub const GET_SOCK_NAME: u32 = 16;
    /// `GetSockOpt(fd, level, opt) -> (ret, errno, optlen, val)`.
    pub const GET_SOCK_OPT: u32 = 17;
    /// `Listen(fd, backlog) -> (ret, errno)`.
    pub const LISTEN: u32 = 18;
    /// `Ioctl(fd, request, bufcount, ...)`.
    pub const IOCTL: u32 = 19;
    /// `Fcntl(fd, cmd, arg) -> (ret, errno)`.
    pub const FCNTL: u32 = 20;
    /// `SetSockOpt(fd, level, opt, val) -> (ret, errno)`.
    pub const SET_SOCK_OPT: u32 = 21;
    /// `Shutdown(fd, how) -> (ret, errno)`.
    pub const SHUTDOWN: u32 = 22;
    /// `ShutdownAllSockets(how) -> (ret, errno)`.
    pub const SHUTDOWN_ALL_SOCKETS: u32 = 23;
    /// `Write(fd, buf) -> (ret, errno)`.
    pub const WRITE: u32 = 24;
    /// `Read(fd) -> (ret, errno, buf)`.
    pub const READ: u32 = 25;
    /// `Close(fd) -> (ret, errno)`.
    pub const CLOSE: u32 = 26;
    /// `DuplicateSocket(fd, reserved) -> (new_fd, errno)`.
    pub const DUPLICATE_SOCKET: u32 = 27;
    /// `EventFd(flags, initval) -> (fd, errno)`.
    pub const EVENT_FD: u32 = 31;
    /// `RegisterClientShared` (10.0.0+ sysmodule-backed work buffer variant of `RegisterClient`).
    pub const REGISTER_CLIENT_SHARED: u32 = 33;
    /// Switch 2 (`Ounce`) `RegisterClient` v2 (`pid, u32 version, u64 pid_reserved -> errno`).
    pub const REGISTER_CLIENT_S2: u32 = 36;
    /// Firmware 18+ `Cmd38` (`u32, type-0x21 buf -> (ret, errno)`).
    pub const CMD_38: u32 = 38;
    /// Firmware 18+ / Switch 2 `NoSfEventFd(flags, initval) -> (fd, errno)`.
    pub const NO_SF_EVENT_FD: u32 = 40;
}

/// `bsd:u` / `bsd:s` IPC service implementation.
pub struct BsdClient {
    table: SharedBsdTable,
    privileged: bool,
}

impl BsdClient {
    /// Construct a BSD client sharing `table`.
    #[must_use]
    pub const fn new(table: SharedBsdTable, privileged: bool) -> Self {
        Self { table, privileged }
    }

    fn read_i32(input: &[u8], off: usize) -> Option<i32> {
        Some(i32::from_le_bytes(
            input.get(off..off + 4)?.try_into().ok()?,
        ))
    }

    fn read_u64(input: &[u8], off: usize) -> Option<u64> {
        Some(u64::from_le_bytes(
            input.get(off..off + 8)?.try_into().ok()?,
        ))
    }

    /// Read input buffer `index` from `send_data`, `send_buffers`, or `send_statics`.
    fn read_send_buf(
        ctx: &ServiceContext,
        memory: Option<&dyn RequestMemory>,
        index: usize,
    ) -> Vec<u8> {
        if let Some(buf) = ctx.request.send_data.get(index) {
            if !buf.is_empty() {
                return buf.clone();
            }
        }
        if let Some(mem) = memory {
            if let Some(desc) = ctx.request.send_buffers.get(index) {
                if desc.size > 0 {
                    return mem.read(desc.address, usize::try_from(desc.size).unwrap_or(0));
                }
            }
            if let Some(stat) = ctx.request.send_statics.get(index) {
                if stat.size > 0 {
                    return mem.read(stat.address, usize::from(stat.size));
                }
            }
        }
        Vec::new()
    }

    fn recv_buf_cap(ctx: &ServiceContext, index: usize) -> usize {
        if let Some(desc) = ctx.request.recv_buffers.get(index) {
            if desc.size > 0 {
                return usize::try_from(desc.size).unwrap_or(4096).min(1 << 20);
            }
        }
        if let Some(desc) = ctx.request.recv_list.get(index) {
            if desc.size > 0 {
                return usize::try_from(desc.size).unwrap_or(4096).min(1 << 20);
            }
        }
        4096
    }

    fn bsd_reply(ret: i32, err: i32) -> ServiceReply {
        let actual_ret = if err == errno::SUCCESS { ret } else { -1 };
        let mut out = Vec::with_capacity(8);
        out.extend_from_slice(&actual_ret.to_le_bytes());
        out.extend_from_slice(&err.to_le_bytes());
        ServiceReply::ok(out)
    }

    fn bsd_reply_with_addr(ret: i32, err: i32, addr: Option<BsdSockAddr>) -> ServiceReply {
        let actual_ret = if err == errno::SUCCESS { ret } else { -1 };
        let addr_bytes = addr.map_or([0u8; 16], BsdSockAddr::to_bytes);
        let addr_len: u32 = if addr.is_some() && err == errno::SUCCESS {
            16
        } else {
            0
        };
        let mut out = Vec::with_capacity(12);
        out.extend_from_slice(&actual_ret.to_le_bytes());
        out.extend_from_slice(&err.to_le_bytes());
        out.extend_from_slice(&addr_len.to_le_bytes());
        let mut reply = ServiceReply::ok(out);
        reply.recv_data = addr_bytes.to_vec();
        reply
    }

    fn handle_socket(&self, ctx: &ServiceContext) -> ServiceReply {
        let _ = self.privileged;
        let domain = Self::read_i32(ctx.input, 0).unwrap_or(0);
        let raw_type = Self::read_i32(ctx.input, 4).unwrap_or(0);
        if domain != AF_INET {
            return Self::bsd_reply(-1, errno::EAFNOSUPPORT);
        }
        let nonblocking = (raw_type & SOCK_NONBLOCK_BIT) != 0;
        let sock_type = raw_type & SOCK_TYPE_MASK;
        let entry = match sock_type {
            SOCK_STREAM => BsdEntry::TcpUnbound {
                bound: None,
                nonblocking,
            },
            SOCK_DGRAM => match UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0)) {
                Ok(socket) => {
                    let _ = socket.set_nonblocking(nonblocking);
                    BsdEntry::Udp {
                        socket,
                        peer: None,
                        nonblocking,
                    }
                }
                Err(e) => return Self::bsd_reply(-1, io_error_to_errno(&e)),
            },
            _ => return Self::bsd_reply(-1, errno::EOPNOTSUPP),
        };
        self.table.lock().insert(entry).map_or_else(
            || Self::bsd_reply(-1, errno::EMFILE),
            |fd| Self::bsd_reply(fd, errno::SUCCESS),
        )
    }

    fn handle_bind(
        &self,
        ctx: &ServiceContext,
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        let Some(fd) = Self::read_i32(ctx.input, 0) else {
            return Self::bsd_reply(-1, errno::EINVAL);
        };
        let addr_buf = Self::read_send_buf(ctx, memory, 0);
        let Some(addr) = BsdSockAddr::from_bytes(&addr_buf) else {
            return Self::bsd_reply(-1, errno::EINVAL);
        };
        let target = addr.to_v4();
        let res = {
            let mut table = self.table.lock();
            match table.get_mut(fd) {
                None => Err(errno::EBADF),
                Some(BsdEntry::TcpUnbound { bound, .. }) => {
                    *bound = Some(target);
                    Ok(())
                }
                Some(BsdEntry::Udp {
                    socket,
                    nonblocking,
                    ..
                }) => match UdpSocket::bind(target) {
                    Ok(new_sock) => {
                        let _ = new_sock.set_nonblocking(*nonblocking);
                        *socket = new_sock;
                        Ok(())
                    }
                    Err(e) => Err(io_error_to_errno(&e)),
                },
                Some(_) => Err(errno::EINVAL),
            }
        };
        match res {
            Ok(()) => Self::bsd_reply(0, errno::SUCCESS),
            Err(e) => Self::bsd_reply(-1, e),
        }
    }

    fn handle_listen(&self, ctx: &ServiceContext) -> ServiceReply {
        let Some(fd) = Self::read_i32(ctx.input, 0) else {
            return Self::bsd_reply(-1, errno::EINVAL);
        };
        let mut table = self.table.lock();
        let (bind_addr, nonblocking) = match table.get(fd) {
            Some(BsdEntry::TcpUnbound { bound, nonblocking }) => (
                bound.unwrap_or_else(|| SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0)),
                *nonblocking,
            ),
            Some(BsdEntry::TcpListener { .. }) => return Self::bsd_reply(0, errno::SUCCESS),
            Some(_) => return Self::bsd_reply(-1, errno::EOPNOTSUPP),
            None => return Self::bsd_reply(-1, errno::EBADF),
        };
        match TcpListener::bind(bind_addr) {
            Ok(listener) => {
                let _ = listener.set_nonblocking(nonblocking);
                table.entries.insert(
                    fd,
                    BsdEntry::TcpListener {
                        listener,
                        nonblocking,
                    },
                );
                drop(table);
                Self::bsd_reply(0, errno::SUCCESS)
            }
            Err(e) => {
                drop(table);
                Self::bsd_reply(-1, io_error_to_errno(&e))
            }
        }
    }

    fn handle_accept(&self, ctx: &ServiceContext) -> ServiceReply {
        let Some(fd) = Self::read_i32(ctx.input, 0) else {
            return Self::bsd_reply_with_addr(-1, errno::EINVAL, None);
        };
        let (listener, nonblocking) = {
            let table = self.table.lock();
            match table.get(fd) {
                Some(BsdEntry::TcpListener {
                    listener,
                    nonblocking,
                }) => {
                    let Some(cloned) = listener.try_clone().ok() else {
                        return Self::bsd_reply_with_addr(-1, errno::EBADF, None);
                    };
                    (cloned, *nonblocking)
                }
                Some(_) => return Self::bsd_reply_with_addr(-1, errno::EINVAL, None),
                None => return Self::bsd_reply_with_addr(-1, errno::EBADF, None),
            }
        };
        // Never block indefinitely inside synchronous IPC dispatch while global
        // kernel/server locks are held: poll non-blockingly with a short cap.
        let _ = listener.set_nonblocking(true);
        let deadline =
            std::time::Instant::now() + Duration::from_millis(if nonblocking { 0 } else { 50 });
        let accepted = loop {
            match listener.accept() {
                Ok(pair) => break Ok(pair),
                Err(e)
                    if e.kind() == io::ErrorKind::WouldBlock
                        && std::time::Instant::now() < deadline =>
                {
                    std::thread::sleep(Duration::from_millis(2));
                }
                Err(e) => break Err(e),
            }
        };
        let _ = listener.set_nonblocking(nonblocking);
        match accepted {
            Ok((stream, peer)) => {
                let bsd_addr = BsdSockAddr::from_socket_addr(peer);
                let new_fd = self.table.lock().insert(BsdEntry::TcpStream {
                    stream,
                    nonblocking: false,
                });
                new_fd.map_or_else(
                    || Self::bsd_reply_with_addr(-1, errno::EMFILE, None),
                    |nfd| Self::bsd_reply_with_addr(nfd, errno::SUCCESS, Some(bsd_addr)),
                )
            }
            Err(e) => Self::bsd_reply_with_addr(-1, io_error_to_errno(&e), None),
        }
    }

    fn handle_connect(
        &self,
        ctx: &ServiceContext,
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        let Some(fd) = Self::read_i32(ctx.input, 0) else {
            return Self::bsd_reply(-1, errno::EINVAL);
        };
        let addr_buf = Self::read_send_buf(ctx, memory, 0);
        let Some(addr) = BsdSockAddr::from_bytes(&addr_buf) else {
            return Self::bsd_reply(-1, errno::EINVAL);
        };
        let target = addr.to_v4();
        let kind = {
            let table = self.table.lock();
            match table.get(fd) {
                Some(BsdEntry::TcpUnbound { nonblocking, .. }) => Some((true, *nonblocking)),
                Some(BsdEntry::Udp { nonblocking, .. }) => Some((false, *nonblocking)),
                Some(_) => return Self::bsd_reply(-1, errno::EINVAL),
                None => return Self::bsd_reply(-1, errno::EBADF),
            }
        };
        let Some((is_tcp, nonblocking)) = kind else {
            return Self::bsd_reply(-1, errno::EBADF);
        };
        if is_tcp {
            let timeout = if nonblocking {
                Duration::from_millis(50)
            } else {
                Duration::from_secs(5)
            };
            match TcpStream::connect_timeout(&SocketAddr::V4(target), timeout) {
                Ok(stream) => {
                    let _ = stream.set_nonblocking(nonblocking);
                    self.table.lock().entries.insert(
                        fd,
                        BsdEntry::TcpStream {
                            stream,
                            nonblocking,
                        },
                    );
                    Self::bsd_reply(0, errno::SUCCESS)
                }
                Err(e) if nonblocking && e.kind() == io::ErrorKind::TimedOut => {
                    Self::bsd_reply(-1, errno::EINPROGRESS)
                }
                Err(e) => Self::bsd_reply(-1, io_error_to_errno(&e)),
            }
        } else {
            let mut table = self.table.lock();
            if let Some(BsdEntry::Udp { socket, peer, .. }) = table.get_mut(fd) {
                match socket.connect(target) {
                    Ok(()) => {
                        *peer = Some(target);
                        Self::bsd_reply(0, errno::SUCCESS)
                    }
                    Err(e) => Self::bsd_reply(-1, io_error_to_errno(&e)),
                }
            } else {
                Self::bsd_reply(-1, errno::EBADF)
            }
        }
    }

    fn handle_send(
        &self,
        ctx: &ServiceContext,
        memory: Option<&dyn RequestMemory>,
        with_addr: bool,
    ) -> ServiceReply {
        let Some(fd) = Self::read_i32(ctx.input, 0) else {
            return Self::bsd_reply(-1, errno::EINVAL);
        };
        let payload = Self::read_send_buf(ctx, memory, 0);
        let to_addr = if with_addr {
            let abuf = Self::read_send_buf(ctx, memory, 1);
            BsdSockAddr::from_bytes(&abuf).map(BsdSockAddr::to_v4)
        } else {
            None
        };
        let outcome: Result<i32, i32> = {
            let mut table = self.table.lock();
            match table.get_mut(fd) {
                None => Err(errno::EBADF),
                Some(BsdEntry::TcpStream { stream, .. }) => match stream.write(&payload) {
                    Ok(n) => Ok(i32::try_from(n).unwrap_or(i32::MAX)),
                    Err(e) => Err(io_error_to_errno(&e)),
                },
                Some(BsdEntry::Udp { socket, .. }) => {
                    let res = to_addr.map_or_else(
                        || socket.send(&payload),
                        |addr| socket.send_to(&payload, addr),
                    );
                    match res {
                        Ok(n) => Ok(i32::try_from(n).unwrap_or(i32::MAX)),
                        Err(e) => Err(io_error_to_errno(&e)),
                    }
                }
                Some(BsdEntry::EventFd { counter, .. }) => {
                    if payload.len() >= 8 {
                        let add = u64::from_le_bytes(payload[0..8].try_into().unwrap_or([0; 8]));
                        *counter = counter.saturating_add(add);
                        Ok(8)
                    } else {
                        Err(errno::EINVAL)
                    }
                }
                Some(_) => Err(errno::ENOTCONN),
            }
        };
        match outcome {
            Ok(n) => Self::bsd_reply(n, errno::SUCCESS),
            Err(e) => Self::bsd_reply(-1, e),
        }
    }

    fn handle_recv(&self, ctx: &ServiceContext, with_addr: bool) -> ServiceReply {
        const MSG_PEEK: i32 = 0x2;
        const MSG_DONTWAIT: i32 = 0x80;
        let Some(fd) = Self::read_i32(ctx.input, 0) else {
            return Self::bsd_reply(-1, errno::EINVAL);
        };
        let flags = Self::read_i32(ctx.input, 4).unwrap_or(0);
        let is_peek = (flags & MSG_PEEK) != 0;
        let is_dontwait = (flags & MSG_DONTWAIT) != 0;
        let cap = Self::recv_buf_cap(ctx, 0);
        let mut buf = vec![0u8; cap];
        let mut table = self.table.lock();
        let Some(entry) = table.get_mut(fd) else {
            return Self::bsd_reply(-1, errno::EBADF);
        };
        let (res, from_addr) = match entry {
            BsdEntry::TcpStream {
                stream,
                nonblocking,
            } => {
                let effective_nb = *nonblocking || is_dontwait;
                if is_dontwait && !*nonblocking {
                    let _ = stream.set_nonblocking(true);
                }
                let prev_timeout = if effective_nb {
                    None
                } else {
                    let prev = stream.read_timeout().ok().flatten();
                    let _ = stream.set_read_timeout(Some(Duration::from_millis(100)));
                    Some(prev)
                };
                let peer = stream.peer_addr().ok().map(BsdSockAddr::from_socket_addr);
                let io_res = if is_peek {
                    stream.peek(&mut buf)
                } else {
                    stream.read(&mut buf)
                };
                if let Some(prev) = prev_timeout {
                    let _ = stream.set_read_timeout(prev);
                }
                if is_dontwait && !*nonblocking {
                    let _ = stream.set_nonblocking(false);
                }
                (io_res, peer)
            }
            BsdEntry::Udp {
                socket,
                nonblocking,
                ..
            } => {
                let effective_nb = *nonblocking || is_dontwait;
                if is_dontwait && !*nonblocking {
                    let _ = socket.set_nonblocking(true);
                }
                let prev_timeout = if effective_nb {
                    None
                } else {
                    let prev = socket.read_timeout().ok().flatten();
                    let _ = socket.set_read_timeout(Some(Duration::from_millis(100)));
                    Some(prev)
                };
                let io_res = if is_peek {
                    socket.peek_from(&mut buf)
                } else {
                    socket.recv_from(&mut buf)
                };
                let out = match io_res {
                    Ok((n, addr)) => (Ok(n), Some(BsdSockAddr::from_socket_addr(addr))),
                    Err(e) => (Err(e), None),
                };
                if let Some(prev) = prev_timeout {
                    let _ = socket.set_read_timeout(prev);
                }
                if is_dontwait && !*nonblocking {
                    let _ = socket.set_nonblocking(false);
                }
                out
            }
            BsdEntry::EventFd { counter, .. } => {
                if *counter == 0 {
                    (Err(io::Error::from(io::ErrorKind::WouldBlock)), None)
                } else {
                    let val = std::mem::take(counter);
                    let bytes = val.to_le_bytes();
                    let n = bytes.len().min(buf.len());
                    buf[..n].copy_from_slice(&bytes[..n]);
                    (Ok(n), None)
                }
            }
            _ => return Self::bsd_reply(-1, errno::ENOTCONN),
        };
        drop(table);
        match res {
            Ok(n) => {
                buf.truncate(n);
                let mut reply = if with_addr {
                    let mut out = Vec::with_capacity(12);
                    out.extend_from_slice(&i32::try_from(n).unwrap_or(i32::MAX).to_le_bytes());
                    out.extend_from_slice(&errno::SUCCESS.to_le_bytes());
                    let addr_len: u32 = if from_addr.is_some() { 16 } else { 0 };
                    out.extend_from_slice(&addr_len.to_le_bytes());
                    let mut r = ServiceReply::ok(out);
                    r.inline_recv_data =
                        from_addr.map_or([0u8; 16], BsdSockAddr::to_bytes).to_vec();
                    r
                } else {
                    Self::bsd_reply(i32::try_from(n).unwrap_or(i32::MAX), errno::SUCCESS)
                };
                reply.recv_data = buf;
                reply
            }
            Err(e) => {
                if with_addr {
                    Self::bsd_reply_with_addr(-1, io_error_to_errno(&e), None)
                } else {
                    Self::bsd_reply(-1, io_error_to_errno(&e))
                }
            }
        }
    }

    fn handle_sock_or_peer_name(&self, ctx: &ServiceContext, peer: bool) -> ServiceReply {
        let Some(fd) = Self::read_i32(ctx.input, 0) else {
            return Self::bsd_reply_with_addr(-1, errno::EINVAL, None);
        };
        let table = self.table.lock();
        let Some(entry) = table.get(fd) else {
            return Self::bsd_reply_with_addr(-1, errno::EBADF, None);
        };
        let addr: Option<SocketAddr> = match (entry, peer) {
            (BsdEntry::TcpUnbound { bound: Some(b), .. }, false) => Some(SocketAddr::V4(*b)),
            (BsdEntry::TcpListener { listener, .. }, false) => listener.local_addr().ok(),
            (BsdEntry::TcpStream { stream, .. }, false) => stream.local_addr().ok(),
            (BsdEntry::TcpStream { stream, .. }, true) => stream.peer_addr().ok(),
            (BsdEntry::Udp { socket, .. }, false) => socket.local_addr().ok(),
            (BsdEntry::Udp { peer: Some(p), .. }, true) => Some(SocketAddr::V4(*p)),
            _ => None,
        };
        drop(table);
        addr.map_or_else(
            || Self::bsd_reply_with_addr(-1, errno::ENOTCONN, None),
            |a| {
                Self::bsd_reply_with_addr(0, errno::SUCCESS, Some(BsdSockAddr::from_socket_addr(a)))
            },
        )
    }

    fn handle_fcntl(&self, ctx: &ServiceContext) -> ServiceReply {
        const F_GETFL: i32 = 3;
        const F_SETFL: i32 = 4;
        const O_NONBLOCK: i32 = 0x800;

        let Some(fd) = Self::read_i32(ctx.input, 0) else {
            return Self::bsd_reply(-1, errno::EINVAL);
        };
        let cmd = Self::read_i32(ctx.input, 4).unwrap_or(0);
        let arg = Self::read_i32(ctx.input, 8).unwrap_or(0);
        let outcome: Result<i32, i32> = {
            let mut table = self.table.lock();
            table
                .get_mut(fd)
                .map_or(Err(errno::EBADF), |entry| match cmd {
                    F_GETFL => {
                        let nb = match entry {
                            BsdEntry::TcpUnbound { nonblocking, .. }
                            | BsdEntry::TcpListener { nonblocking, .. }
                            | BsdEntry::TcpStream { nonblocking, .. }
                            | BsdEntry::Udp { nonblocking, .. }
                            | BsdEntry::EventFd { nonblocking, .. } => *nonblocking,
                        };
                        Ok(if nb { O_NONBLOCK } else { 0 })
                    }
                    F_SETFL => {
                        let nb = (arg & O_NONBLOCK) != 0;
                        match entry {
                            BsdEntry::TcpUnbound { nonblocking, .. }
                            | BsdEntry::EventFd { nonblocking, .. } => *nonblocking = nb,
                            BsdEntry::TcpListener {
                                listener,
                                nonblocking,
                            } => {
                                *nonblocking = nb;
                                let _ = listener.set_nonblocking(nb);
                            }
                            BsdEntry::TcpStream {
                                stream,
                                nonblocking,
                            } => {
                                *nonblocking = nb;
                                let _ = stream.set_nonblocking(nb);
                            }
                            BsdEntry::Udp {
                                socket,
                                nonblocking,
                                ..
                            } => {
                                *nonblocking = nb;
                                let _ = socket.set_nonblocking(nb);
                            }
                        }
                        Ok(0)
                    }
                    _ => Ok(0),
                })
        };
        match outcome {
            Ok(v) => Self::bsd_reply(v, errno::SUCCESS),
            Err(e) => Self::bsd_reply(-1, e),
        }
    }

    fn handle_poll(
        &self,
        ctx: &ServiceContext,
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        const POLLIN: i16 = 0x0001;
        const POLLOUT: i16 = 0x0004;
        const POLLNVAL: i16 = 0x0020;

        let nfds_raw = Self::read_i32(ctx.input, 0).unwrap_or(0);
        let timeout_ms = Self::read_i32(ctx.input, 4).unwrap_or(0);
        if timeout_ms < -1 || nfds_raw < 0 {
            return Self::bsd_reply(-1, errno::EINVAL);
        }
        let nfds = usize::try_from(nfds_raw).unwrap_or(0);
        let mut fds_bytes = Self::read_send_buf(ctx, memory, 0);
        if nfds > fds_bytes.len() / 8 {
            return Self::bsd_reply(-1, errno::EINVAL);
        }
        let mut ready = 0i32;
        let table = self.table.lock();
        for i in 0..nfds {
            let base = i * 8;
            let fd = i32::from_le_bytes(fds_bytes[base..base + 4].try_into().unwrap_or([0; 4]));
            let events =
                i16::from_le_bytes(fds_bytes[base + 4..base + 6].try_into().unwrap_or([0; 2]));
            let revents: i16 = if fd < 0 {
                0
            } else {
                match table.get(fd) {
                    None => POLLNVAL,
                    Some(BsdEntry::EventFd { counter, .. }) => {
                        let mut r = events & POLLOUT;
                        if *counter > 0 {
                            r |= events & POLLIN;
                        }
                        r
                    }
                    Some(BsdEntry::TcpStream {
                        stream,
                        nonblocking,
                    }) => {
                        let mut r = events & POLLOUT;
                        if (events & POLLIN) != 0 {
                            let _ = stream.set_nonblocking(true);
                            let mut peek = [0u8; 1];
                            if stream.peek(&mut peek).is_ok() {
                                r |= POLLIN;
                            }
                            let _ = stream.set_nonblocking(*nonblocking);
                        }
                        r
                    }
                    Some(BsdEntry::Udp {
                        socket,
                        nonblocking,
                        ..
                    }) => {
                        let mut r = events & POLLOUT;
                        if (events & POLLIN) != 0 {
                            let _ = socket.set_nonblocking(true);
                            let mut peek = [0u8; 1];
                            if socket.peek(&mut peek).is_ok() {
                                r |= POLLIN;
                            }
                            let _ = socket.set_nonblocking(*nonblocking);
                        }
                        r
                    }
                    Some(_) => events & (POLLIN | POLLOUT),
                }
            };
            fds_bytes[base + 6..base + 8].copy_from_slice(&revents.to_le_bytes());
            if revents != 0 {
                ready += 1;
            }
        }
        drop(table);
        let mut reply = Self::bsd_reply(ready, errno::SUCCESS);
        reply.recv_data = fds_bytes;
        // Mirror Horizon `bsd:u` `Client.Poll`: when no descriptor is ready and
        // a non-zero timeout (or infinite `-1`) was requested, sleep the guest
        // thread off-core via `defer_sleep_ns` instead of returning immediately
        // in a busy loop that starves equal-priority threads on the same core.
        if ready == 0 && timeout_ms != 0 {
            let sleep_ms = if timeout_ms < 0 {
                50u64
            } else if nfds == 0 {
                u64::try_from(timeout_ms).unwrap_or(50).min(1000)
            } else {
                u64::try_from(timeout_ms).unwrap_or(50).min(50)
            };
            reply.defer_sleep_ns = sleep_ms.saturating_mul(1_000_000);
        }
        reply
    }

    fn handle_select(
        &self,
        ctx: &ServiceContext,
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        let nfds =
            usize::try_from(Self::read_i32(ctx.input, 0).unwrap_or(0).clamp(0, 1024)).unwrap_or(0);
        let mut readfds = Self::read_send_buf(ctx, memory, 0);
        let mut writefds = Self::read_send_buf(ctx, memory, 1);
        let mut exceptfds = Self::read_send_buf(ctx, memory, 2);
        let mut ready = 0i32;

        let test_bit = |set: &[u8], fd: usize| -> bool {
            set.get(fd / 8)
                .is_some_and(|&b| (b & (1u8 << (fd & 7))) != 0)
        };
        let clear_bit = |set: &mut [u8], fd: usize| {
            if let Some(b) = set.get_mut(fd / 8) {
                *b &= !(1u8 << (fd & 7));
            }
        };

        let table = self.table.lock();
        for fd_u in 0..nfds {
            let want_r = test_bit(&readfds, fd_u);
            let want_w = test_bit(&writefds, fd_u);
            let want_e = test_bit(&exceptfds, fd_u);
            if !want_r && !want_w && !want_e {
                continue;
            }
            let fd = i32::try_from(fd_u).unwrap_or(-1);
            let (is_r, is_w) = match table.get(fd) {
                None => (false, false),
                Some(BsdEntry::EventFd { counter, .. }) => (*counter > 0, true),
                Some(BsdEntry::TcpStream {
                    stream,
                    nonblocking,
                }) => {
                    let r = if want_r {
                        let _ = stream.set_nonblocking(true);
                        let mut p = [0u8; 1];
                        let ok = stream.peek(&mut p).is_ok();
                        let _ = stream.set_nonblocking(*nonblocking);
                        ok
                    } else {
                        false
                    };
                    (r, true)
                }
                Some(BsdEntry::Udp {
                    socket,
                    nonblocking,
                    ..
                }) => {
                    let r = if want_r {
                        let _ = socket.set_nonblocking(true);
                        let mut p = [0u8; 1];
                        let ok = socket.peek(&mut p).is_ok();
                        let _ = socket.set_nonblocking(*nonblocking);
                        ok
                    } else {
                        false
                    };
                    (r, true)
                }
                Some(_) => (want_r, want_w),
            };
            if want_r {
                if is_r {
                    ready += 1;
                } else {
                    clear_bit(&mut readfds, fd_u);
                }
            }
            if want_w {
                if is_w {
                    ready += 1;
                } else {
                    clear_bit(&mut writefds, fd_u);
                }
            }
            if want_e {
                clear_bit(&mut exceptfds, fd_u);
            }
        }
        drop(table);
        let mut reply = Self::bsd_reply(ready, errno::SUCCESS);
        reply.recv_data = readfds;
        if ready == 0 {
            reply.defer_sleep_ns = 10_000_000;
        }
        reply
    }

    fn handle_set_sock_opt(
        &self,
        ctx: &ServiceContext,
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        const SOL_SOCKET: i32 = 0xFFFF;
        const IPPROTO_TCP: i32 = 6;
        const SO_BROADCAST: i32 = 0x20;
        const SO_SNDTIMEO: i32 = 0x1005;
        const SO_RCVTIMEO: i32 = 0x1006;
        const TCP_NODELAY: i32 = 1;

        let Some(fd) = Self::read_i32(ctx.input, 0) else {
            return Self::bsd_reply(-1, errno::EINVAL);
        };
        let level = Self::read_i32(ctx.input, 4).unwrap_or(0);
        let opt = Self::read_i32(ctx.input, 8).unwrap_or(0);
        let val = Self::read_send_buf(ctx, memory, 0);
        let val_i32 = val
            .get(0..4)
            .and_then(|b| b.try_into().ok())
            .map_or(0, i32::from_le_bytes);

        let parse_timeval = |b: &[u8]| -> Option<Duration> {
            if b.len() < 16 {
                return None;
            }
            let sec = u64::from_le_bytes(b[0..8].try_into().ok()?);
            let usec = u64::from_le_bytes(b[8..16].try_into().ok()?);
            let d = Duration::new(sec, u32::try_from(usec.saturating_mul(1000)).unwrap_or(0));
            (!d.is_zero()).then_some(d)
        };

        let table = self.table.lock();
        let Some(entry) = table.get(fd) else {
            return Self::bsd_reply(-1, errno::EBADF);
        };
        let res = match (level, opt, entry) {
            (SOL_SOCKET, SO_BROADCAST, BsdEntry::Udp { socket, .. }) => {
                socket.set_broadcast(val_i32 != 0)
            }
            (IPPROTO_TCP, TCP_NODELAY, BsdEntry::TcpStream { stream, .. }) => {
                stream.set_nodelay(val_i32 != 0)
            }
            (SOL_SOCKET, SO_RCVTIMEO, BsdEntry::TcpStream { stream, .. }) => {
                stream.set_read_timeout(parse_timeval(&val))
            }
            (SOL_SOCKET, SO_SNDTIMEO, BsdEntry::TcpStream { stream, .. }) => {
                stream.set_write_timeout(parse_timeval(&val))
            }
            (SOL_SOCKET, SO_RCVTIMEO, BsdEntry::Udp { socket, .. }) => {
                socket.set_read_timeout(parse_timeval(&val))
            }
            (SOL_SOCKET, SO_SNDTIMEO, BsdEntry::Udp { socket, .. }) => {
                socket.set_write_timeout(parse_timeval(&val))
            }
            _ => Ok(()),
        };
        drop(table);
        match res {
            Ok(()) => Self::bsd_reply(0, errno::SUCCESS),
            Err(e) => Self::bsd_reply(-1, io_error_to_errno(&e)),
        }
    }

    fn handle_get_sock_opt(&self, ctx: &ServiceContext) -> ServiceReply {
        const SOL_SOCKET: i32 = 0xFFFF;
        const IPPROTO_TCP: i32 = 6;
        const SO_BROADCAST: i32 = 0x20;
        const SO_ERROR: i32 = 0x1007;
        const SO_TYPE: i32 = 0x1008;
        const TCP_NODELAY: i32 = 1;

        let Some(fd) = Self::read_i32(ctx.input, 0) else {
            return Self::bsd_reply(-1, errno::EINVAL);
        };
        let level = Self::read_i32(ctx.input, 4).unwrap_or(0);
        let opt = Self::read_i32(ctx.input, 8).unwrap_or(0);
        let table = self.table.lock();
        let Some(entry) = table.get(fd) else {
            return Self::bsd_reply(-1, errno::EBADF);
        };
        let value: i32 = match (level, opt, entry) {
            (SOL_SOCKET, SO_ERROR, BsdEntry::TcpStream { stream, .. }) => stream
                .take_error()
                .ok()
                .flatten()
                .map_or(0, |e| io_error_to_errno(&e)),
            (SOL_SOCKET, SO_ERROR, BsdEntry::Udp { socket, .. }) => socket
                .take_error()
                .ok()
                .flatten()
                .map_or(0, |e| io_error_to_errno(&e)),
            (SOL_SOCKET, SO_TYPE, BsdEntry::Udp { .. }) => SOCK_DGRAM,
            (SOL_SOCKET, SO_TYPE, _) => SOCK_STREAM,
            (SOL_SOCKET, SO_BROADCAST, BsdEntry::Udp { socket, .. }) => {
                i32::from(socket.broadcast().unwrap_or(false))
            }
            (IPPROTO_TCP, TCP_NODELAY, BsdEntry::TcpStream { stream, .. }) => {
                i32::from(stream.nodelay().unwrap_or(false))
            }
            _ => 0,
        };
        drop(table);
        let mut out = Vec::with_capacity(12);
        out.extend_from_slice(&0i32.to_le_bytes());
        out.extend_from_slice(&errno::SUCCESS.to_le_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        let mut r = ServiceReply::ok(out);
        r.recv_data = value.to_le_bytes().to_vec();
        r
    }

    fn handle_ioctl(
        &self,
        ctx: &ServiceContext,
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        const FIONREAD: u32 = 0x4004_667F;
        const FIONBIO: u32 = 0x8004_667E;

        let Some(fd) = Self::read_i32(ctx.input, 0) else {
            return Self::bsd_reply(-1, errno::EINVAL);
        };
        let req = u32::from_ne_bytes(Self::read_i32(ctx.input, 4).unwrap_or(0).to_ne_bytes());
        let mut table = self.table.lock();
        let Some(entry) = table.get_mut(fd) else {
            return Self::bsd_reply(-1, errno::EBADF);
        };
        match req {
            FIONBIO => {
                let arg_buf = Self::read_send_buf(ctx, memory, 0);
                let nb = arg_buf
                    .get(0..4)
                    .and_then(|b| b.try_into().ok())
                    .map_or(0, i32::from_le_bytes)
                    != 0;
                match entry {
                    BsdEntry::TcpUnbound { nonblocking, .. }
                    | BsdEntry::EventFd { nonblocking, .. } => *nonblocking = nb,
                    BsdEntry::TcpListener {
                        listener,
                        nonblocking,
                    } => {
                        *nonblocking = nb;
                        let _ = listener.set_nonblocking(nb);
                    }
                    BsdEntry::TcpStream {
                        stream,
                        nonblocking,
                    } => {
                        *nonblocking = nb;
                        let _ = stream.set_nonblocking(nb);
                    }
                    BsdEntry::Udp {
                        socket,
                        nonblocking,
                        ..
                    } => {
                        *nonblocking = nb;
                        let _ = socket.set_nonblocking(nb);
                    }
                }
                drop(table);
                Self::bsd_reply(0, errno::SUCCESS)
            }
            FIONREAD => {
                let avail: i32 = match entry {
                    BsdEntry::TcpStream {
                        stream,
                        nonblocking,
                    } => {
                        let _ = stream.set_nonblocking(true);
                        let mut buf = [0u8; 4096];
                        let n = stream.peek(&mut buf).unwrap_or(0);
                        let _ = stream.set_nonblocking(*nonblocking);
                        i32::try_from(n).unwrap_or(i32::MAX)
                    }
                    BsdEntry::Udp {
                        socket,
                        nonblocking,
                        ..
                    } => {
                        let _ = socket.set_nonblocking(true);
                        let mut buf = [0u8; 4096];
                        let n = socket.peek(&mut buf).unwrap_or(0);
                        let _ = socket.set_nonblocking(*nonblocking);
                        i32::try_from(n).unwrap_or(i32::MAX)
                    }
                    BsdEntry::EventFd { counter, .. } if *counter > 0 => 8,
                    _ => 0,
                };
                drop(table);
                let mut reply = Self::bsd_reply(0, errno::SUCCESS);
                reply.recv_data = avail.to_le_bytes().to_vec();
                reply
            }
            _ => {
                drop(table);
                Self::bsd_reply(0, errno::SUCCESS)
            }
        }
    }

    fn handle_shutdown(&self, ctx: &ServiceContext) -> ServiceReply {
        let Some(fd) = Self::read_i32(ctx.input, 0) else {
            return Self::bsd_reply(-1, errno::EINVAL);
        };
        let how = match Self::read_i32(ctx.input, 4).unwrap_or(2) {
            0 => Shutdown::Read,
            1 => Shutdown::Write,
            _ => Shutdown::Both,
        };
        let table = self.table.lock();
        match table.get(fd) {
            Some(BsdEntry::TcpStream { stream, .. }) => match stream.shutdown(how) {
                Ok(()) => Self::bsd_reply(0, errno::SUCCESS),
                Err(e) => Self::bsd_reply(-1, io_error_to_errno(&e)),
            },
            Some(_) => Self::bsd_reply(0, errno::SUCCESS),
            None => Self::bsd_reply(-1, errno::EBADF),
        }
    }
}

impl IpcService for BsdClient {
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
            command::REGISTER_CLIENT
            | command::REGISTER_CLIENT_SHARED
            | command::REGISTER_CLIENT_S2 => {
                ServiceReply::ok(errno::SUCCESS.to_le_bytes().to_vec())
            }
            command::START_MONITORING => ServiceReply::ok(vec![]),
            command::CMD_38 => Self::bsd_reply(0, errno::SUCCESS),
            command::SOCKET | command::SOCKET_EXEMPT => self.handle_socket(ctx),
            command::SELECT => self.handle_select(ctx, memory),
            command::IOCTL => self.handle_ioctl(ctx, memory),
            command::SET_SOCK_OPT => self.handle_set_sock_opt(ctx, memory),
            command::POLL => self.handle_poll(ctx, memory),
            command::RECV | command::READ => self.handle_recv(ctx, false),
            command::RECV_FROM => self.handle_recv(ctx, true),
            command::SEND | command::WRITE => self.handle_send(ctx, memory, false),
            command::SEND_TO => self.handle_send(ctx, memory, true),
            command::ACCEPT => self.handle_accept(ctx),
            command::BIND => self.handle_bind(ctx, memory),
            command::CONNECT => self.handle_connect(ctx, memory),
            command::GET_PEER_NAME => self.handle_sock_or_peer_name(ctx, true),
            command::GET_SOCK_NAME => self.handle_sock_or_peer_name(ctx, false),
            command::GET_SOCK_OPT => self.handle_get_sock_opt(ctx),
            command::LISTEN => self.handle_listen(ctx),
            command::FCNTL => self.handle_fcntl(ctx),
            command::SHUTDOWN => self.handle_shutdown(ctx),
            command::SHUTDOWN_ALL_SOCKETS => {
                self.table.lock().entries.clear();
                Self::bsd_reply(0, errno::SUCCESS)
            }
            command::CLOSE => {
                let Some(fd) = Self::read_i32(ctx.input, 0) else {
                    return Self::bsd_reply(-1, errno::EINVAL);
                };
                if self.table.lock().remove(fd).is_some() {
                    Self::bsd_reply(0, errno::SUCCESS)
                } else {
                    Self::bsd_reply(-1, errno::EBADF)
                }
            }
            command::DUPLICATE_SOCKET => {
                let Some(fd) = Self::read_i32(ctx.input, 0) else {
                    return Self::bsd_reply(-1, errno::EINVAL);
                };
                self.table.lock().duplicate(fd).map_or_else(
                    || Self::bsd_reply(-1, errno::EBADF),
                    |nfd| Self::bsd_reply(nfd, errno::SUCCESS),
                )
            }
            command::EVENT_FD | command::NO_SF_EVENT_FD => {
                let flags = Self::read_i32(ctx.input, 0).unwrap_or(0);
                let initval = Self::read_u64(ctx.input, 8).unwrap_or(0);
                let nonblocking = (flags & 0x800) != 0;
                self.table
                    .lock()
                    .insert(BsdEntry::EventFd {
                        counter: initval,
                        nonblocking,
                    })
                    .map_or_else(
                        || Self::bsd_reply(-1, errno::EMFILE),
                        |fd| Self::bsd_reply(fd, errno::SUCCESS),
                    )
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sf::hipc::HipcMessage;

    fn call(svc: &mut BsdClient, cmd: u32, input: &[u8], send_data: Vec<Vec<u8>>) -> ServiceReply {
        let req = HipcMessage {
            send_data,
            ..HipcMessage::default()
        };
        let ctx = ServiceContext {
            command_id: cmd,
            input,
            request: &req,
        };
        svc.dispatch(&ctx)
    }

    fn ret_errno(reply: &ServiceReply) -> (i32, i32) {
        assert_eq!(reply.result, 0);
        let ret = i32::from_le_bytes(reply.output[0..4].try_into().unwrap());
        let err = i32::from_le_bytes(reply.output[4..8].try_into().unwrap());
        (ret, err)
    }

    #[test]
    fn bsd_tcp_and_udp_loopback_round_trip() {
        let table = Arc::new(Mutex::new(BsdSocketTable::new()));
        let mut bsd = BsdClient::new(table, false);

        // 1. Create listening TCP server on 127.0.0.1:0.
        let mut args = Vec::new();
        args.extend_from_slice(&AF_INET.to_le_bytes());
        args.extend_from_slice(&SOCK_STREAM.to_le_bytes());
        args.extend_from_slice(&0i32.to_le_bytes());
        let (srv_fd, err) = ret_errno(&call(&mut bsd, command::SOCKET, &args, vec![]));
        assert_eq!(err, 0);

        let bind_addr = BsdSockAddr {
            length: 16,
            family: 2, // AF_INET
            port: 0,
            ip: [127, 0, 0, 1],
        };
        let (_, err) = ret_errno(&call(
            &mut bsd,
            command::BIND,
            &srv_fd.to_le_bytes(),
            vec![bind_addr.to_bytes().to_vec()],
        ));
        assert_eq!(err, 0);

        let mut listen_in = srv_fd.to_le_bytes().to_vec();
        listen_in.extend_from_slice(&4i32.to_le_bytes());
        let (_, err) = ret_errno(&call(&mut bsd, command::LISTEN, &listen_in, vec![]));
        assert_eq!(err, 0);

        // Query assigned ephemeral port via GetSockName.
        let name_reply = call(
            &mut bsd,
            command::GET_SOCK_NAME,
            &srv_fd.to_le_bytes(),
            vec![],
        );
        let (_, err) = ret_errno(&name_reply);
        assert_eq!(err, 0);
        let bound_addr = BsdSockAddr::from_bytes(&name_reply.recv_data).expect("sockaddr");
        assert_ne!(bound_addr.port, 0);

        // 2. Connect client TCP socket and exchange payload.
        let (cli_fd, err) = ret_errno(&call(&mut bsd, command::SOCKET, &args, vec![]));
        assert_eq!(err, 0);
        let (_, err) = ret_errno(&call(
            &mut bsd,
            command::CONNECT,
            &cli_fd.to_le_bytes(),
            vec![bound_addr.to_bytes().to_vec()],
        ));
        assert_eq!(err, 0);

        let accept_reply = call(&mut bsd, command::ACCEPT, &srv_fd.to_le_bytes(), vec![]);
        let (acc_fd, err) = ret_errno(&accept_reply);
        assert_eq!(err, 0);

        let mut send_in = cli_fd.to_le_bytes().to_vec();
        send_in.extend_from_slice(&0i32.to_le_bytes());
        let (sent, err) = ret_errno(&call(
            &mut bsd,
            command::SEND,
            &send_in,
            vec![b"hello-switch-tcp".to_vec()],
        ));
        assert_eq!((sent, err), (16, 0));

        let mut recv_in = acc_fd.to_le_bytes().to_vec();
        recv_in.extend_from_slice(&0i32.to_le_bytes());
        let recv_reply = call(&mut bsd, command::RECV, &recv_in, vec![]);
        let (n, err) = ret_errno(&recv_reply);
        assert_eq!((n, err), (16, 0));
        assert_eq!(recv_reply.recv_data, b"hello-switch-tcp");

        // 3. UDP loopback SendTo / RecvFrom.
        let mut udp_args = Vec::new();
        udp_args.extend_from_slice(&AF_INET.to_le_bytes());
        udp_args.extend_from_slice(&SOCK_DGRAM.to_le_bytes());
        udp_args.extend_from_slice(&0i32.to_le_bytes());
        let (u1, err) = ret_errno(&call(&mut bsd, command::SOCKET, &udp_args, vec![]));
        assert_eq!(err, 0);
        let (u2, err) = ret_errno(&call(&mut bsd, command::SOCKET, &udp_args, vec![]));
        assert_eq!(err, 0);
        let (_, err) = ret_errno(&call(
            &mut bsd,
            command::BIND,
            &u1.to_le_bytes(),
            vec![bind_addr.to_bytes().to_vec()],
        ));
        assert_eq!(err, 0);
        let u1_name = call(&mut bsd, command::GET_SOCK_NAME, &u1.to_le_bytes(), vec![]);
        let u1_addr = BsdSockAddr::from_bytes(&u1_name.recv_data).unwrap();

        let mut sendto_in = u2.to_le_bytes().to_vec();
        sendto_in.extend_from_slice(&0i32.to_le_bytes());
        let (n, err) = ret_errno(&call(
            &mut bsd,
            command::SEND_TO,
            &sendto_in,
            vec![b"udp-ping".to_vec(), u1_addr.to_bytes().to_vec()],
        ));
        assert_eq!((n, err), (8, 0));

        let mut rf_in = u1.to_le_bytes().to_vec();
        rf_in.extend_from_slice(&0i32.to_le_bytes());
        let rf_reply = call(&mut bsd, command::RECV_FROM, &rf_in, vec![]);
        let (n, err) = ret_errno(&rf_reply);
        assert_eq!((n, err), (8, 0));
        assert_eq!(rf_reply.recv_data, b"udp-ping");
    }

    #[test]
    fn bsd_poll_honors_timeout_with_deferred_sleep() {
        let table = Arc::new(Mutex::new(BsdSocketTable::new()));
        let mut bsd = BsdClient::new(table, false);

        // nfds=0, timeout=16ms -> returns (0, SUCCESS) with 16ms deferred sleep.
        let mut poll_in = Vec::new();
        poll_in.extend_from_slice(&0i32.to_le_bytes());
        poll_in.extend_from_slice(&16i32.to_le_bytes());
        let reply = call(&mut bsd, command::POLL, &poll_in, vec![]);
        assert_eq!(ret_errno(&reply), (0, errno::SUCCESS));
        assert_eq!(reply.defer_sleep_ns, 16_000_000);

        // nfds=0, timeout=0ms -> returns immediately without sleeping.
        let mut poll_zero = Vec::new();
        poll_zero.extend_from_slice(&0i32.to_le_bytes());
        poll_zero.extend_from_slice(&0i32.to_le_bytes());
        let reply_zero = call(&mut bsd, command::POLL, &poll_zero, vec![]);
        assert_eq!(ret_errno(&reply_zero), (0, errno::SUCCESS));
        assert_eq!(reply_zero.defer_sleep_ns, 0);

        // Unsignaled eventfd with infinite timeout (-1) -> capped 50ms sleep.
        let mut efd_in = Vec::new();
        efd_in.extend_from_slice(&0i32.to_le_bytes());
        efd_in.extend_from_slice(&0i32.to_le_bytes());
        efd_in.extend_from_slice(&0u64.to_le_bytes());
        let (efd, err) = ret_errno(&call(&mut bsd, command::EVENT_FD, &efd_in, vec![]));
        assert_eq!(err, errno::SUCCESS);

        let mut poll_efd = Vec::new();
        poll_efd.extend_from_slice(&1i32.to_le_bytes());
        poll_efd.extend_from_slice(&(-1i32).to_le_bytes());
        let mut pfd = Vec::new();
        pfd.extend_from_slice(&efd.to_le_bytes());
        pfd.extend_from_slice(&1i16.to_le_bytes()); // POLLIN
        pfd.extend_from_slice(&0i16.to_le_bytes());
        let reply_efd = call(&mut bsd, command::POLL, &poll_efd, vec![pfd]);
        assert_eq!(ret_errno(&reply_efd), (0, errno::SUCCESS));
        assert_eq!(reply_efd.defer_sleep_ns, 50_000_000);
    }
}
