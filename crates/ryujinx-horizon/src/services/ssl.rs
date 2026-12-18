// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The `ssl` / `ssl:s` TLS service backed by real [`rustls`].
//!
//! Port of C# `Ryujinx.HLE.HOS.Services.Ssl.{ISslService,ISslContext,ISslConnection}`.
//! Wraps live [`std::net::TcpStream`] descriptors from [`SharedBsdTable`] in a
//! real `rustls::ClientConnection` supporting custom imported CA certificates
//! (`ImportServerPki`), SNI hostnames (`SetHostName`), verification options,
//! TLS handshake (`DoHandshake`), and encrypted `Read`/`Write`/`Pending`.

use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::Arc;

use parking_lot::Mutex;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{
    ClientConfig, ClientConnection, DigitallySignedStruct, Error as TlsError, RootCertStore,
    SignatureScheme, StreamOwned,
};

use crate::services::bsd::SharedBsdTable;
use crate::services::{UNKNOWN_COMMAND, result};
use crate::sf::service::{IpcService, RequestMemory, ServiceContext, ServiceReply};

/// SSL module result codes (`module = 123`).
pub mod ssl_result {
    use super::result;

    /// No socket descriptor attached.
    pub const NO_SOCKET: u32 = result(123, 103);
    /// Invalid BSD socket descriptor.
    pub const INVALID_SOCKET: u32 = result(123, 106);
    /// Socket already attached.
    pub const ALREADY_IN_USE: u32 = result(123, 203);
    /// Non-blocking operation would block.
    pub const WOULD_BLOCK: u32 = result(123, 204);
    /// Connection reset or handshake failure.
    pub const CONNECTION_RESET: u32 = result(123, 209);
}

/// `ssl` / `ssl:s` root service (`ISslService`).
pub struct SslService {
    bsd: SharedBsdTable,
    context_count: u32,
    interface_version: u32,
    thread_core_mask: u64,
    pending: Vec<Box<dyn IpcService>>,
}

impl SslService {
    /// Create a new SSL root service bound to `bsd`.
    #[must_use]
    pub const fn new(bsd: SharedBsdTable) -> Self {
        Self {
            bsd,
            context_count: 0,
            interface_version: 1,
            thread_core_mask: 0,
            pending: Vec::new(),
        }
    }
}

impl IpcService for SslService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // CreateContext(0) / CreateContextForSystem(100)
            0 | 100 => {
                let ssl_version = ctx
                    .input
                    .get(0..4)
                    .and_then(|b| b.try_into().ok())
                    .map_or(0, u32::from_le_bytes);
                self.context_count = self.context_count.saturating_add(1);
                self.pending.push(Box::new(SslContext::new(
                    Arc::clone(&self.bsd),
                    ssl_version,
                )));
                ServiceReply::ok(vec![])
            }
            // GetContextCount(1)
            1 => ServiceReply::ok(self.context_count.to_le_bytes().to_vec()),
            // GetCertificates(2) -> (u32 count, buffer)
            2 => {
                let mut reply = ServiceReply::ok(0u32.to_le_bytes().to_vec());
                reply.recv_data = Vec::new();
                reply
            }
            // GetCertificateBufSize(3) -> u32 size
            3 => ServiceReply::ok(0u32.to_le_bytes().to_vec()),
            // SetInterfaceVersion(5)
            5 => {
                if let Some(bytes) = ctx.input.get(0..4).and_then(|b| b.try_into().ok()) {
                    self.interface_version = u32::from_le_bytes(bytes);
                }
                ServiceReply::ok(vec![])
            }
            // SetThreadCoreMask(101)
            101 => {
                if let Some(bytes) = ctx.input.get(0..8).and_then(|b| b.try_into().ok()) {
                    self.thread_core_mask = u64::from_le_bytes(bytes);
                }
                ServiceReply::ok(vec![])
            }
            // GetThreadCoreMask(102)
            102 => ServiceReply::ok(self.thread_core_mask.to_le_bytes().to_vec()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// Shared imported server PKI store for an [`SslContext`] and its connections.
#[derive(Default)]
struct ContextPkiStore {
    next_id: u64,
    server_certs: Vec<(u64, Vec<u8>)>,
}

/// `nn::ssl::sf::ISslContext`.
pub struct SslContext {
    bsd: SharedBsdTable,
    ssl_version: u32,
    connection_count: u32,
    pki: Arc<Mutex<ContextPkiStore>>,
    pending: Vec<Box<dyn IpcService>>,
}

impl SslContext {
    fn new(bsd: SharedBsdTable, ssl_version: u32) -> Self {
        Self {
            bsd,
            ssl_version,
            connection_count: 0,
            pki: Arc::new(Mutex::new(ContextPkiStore {
                next_id: 1,
                server_certs: Vec::new(),
            })),
            pending: Vec::new(),
        }
    }

    fn read_send_buf(ctx: &ServiceContext, memory: Option<&dyn RequestMemory>) -> Vec<u8> {
        if let Some(buf) = ctx.request.send_data.first() {
            if !buf.is_empty() {
                return buf.clone();
            }
        }
        if let Some(mem) = memory {
            if let Some(desc) = ctx.request.send_buffers.first() {
                if desc.size > 0 {
                    return mem.read(desc.address, usize::try_from(desc.size).unwrap_or(0));
                }
            }
        }
        Vec::new()
    }
}

impl IpcService for SslContext {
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
            // SetOption(0) / RemoveClientPki(7)
            0 | 7 => ServiceReply::ok(vec![]),
            // GetOption(1)
            1 => ServiceReply::ok(0u32.to_le_bytes().to_vec()),
            // CreateConnection(2) -> object<ISslConnection>
            2 => {
                self.connection_count = self.connection_count.saturating_add(1);
                self.pending.push(Box::new(SslConnection::new(
                    Arc::clone(&self.bsd),
                    Arc::clone(&self.pki),
                    self.ssl_version,
                )));
                ServiceReply::ok(vec![])
            }
            // GetConnectionCount(3) -> u32
            3 => ServiceReply::ok(self.connection_count.to_le_bytes().to_vec()),
            // ImportServerPki(4)(u32 format, buf cert) -> u64 cert_id
            // format: 1 = PEM, 2 = DER
            4 => {
                let format = ctx
                    .input
                    .get(0..4)
                    .and_then(|b| b.try_into().ok())
                    .map_or(2, u32::from_le_bytes);
                let raw = Self::read_send_buf(ctx, memory);
                let der_certs = decode_certs(format, &raw);
                let mut store = self.pki.lock();
                let id = store.next_id;
                store.next_id += 1;
                for der in der_certs {
                    store.server_certs.push((id, der));
                }
                drop(store);
                ServiceReply::ok(id.to_le_bytes().to_vec())
            }
            // ImportClientPki(5) -> u64 cert_id
            5 => {
                let mut store = self.pki.lock();
                let id = store.next_id;
                store.next_id += 1;
                drop(store);
                ServiceReply::ok(id.to_le_bytes().to_vec())
            }
            // RemoveServerPki(6)
            6 => {
                if let Some(bytes) = ctx.input.get(0..8).and_then(|b| b.try_into().ok()) {
                    let id = u64::from_le_bytes(bytes);
                    self.pki.lock().server_certs.retain(|(cid, _)| *cid != id);
                }
                ServiceReply::ok(vec![])
            }
            // RegisterInternalPki(8)
            8 => ServiceReply::ok(1u64.to_le_bytes().to_vec()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// Extract DER certificate payloads from either Switch `CertificateFormat::Pem` (1)
/// or `CertificateFormat::Der` (2).
fn decode_certs(format: u32, raw: &[u8]) -> Vec<Vec<u8>> {
    if format == 1 {
        let text = String::from_utf8_lossy(raw);
        let mut out = Vec::new();
        let mut rest = text.as_ref();
        while let Some(start) = rest.find("-----BEGIN CERTIFICATE-----") {
            let after = &rest[start + 27..];
            let Some(end) = after.find("-----END CERTIFICATE-----") else {
                break;
            };
            let b64: String = after[..end]
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect();
            if let Some(der) = decode_base64(&b64) {
                out.push(der);
            }
            rest = &after[end + 25..];
        }
        return out;
    }
    if raw.is_empty() {
        Vec::new()
    } else {
        vec![raw.to_vec()]
    }
}

/// Minimal RFC 4648 base64 decoder for PEM certificates.
fn decode_base64(input: &str) -> Option<Vec<u8>> {
    const fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() * 3 / 4);
    for chunk in bytes.chunks(4) {
        if chunk.len() < 2 {
            break;
        }
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk.len() >= 3 && chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk.len() == 4 && chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }
    Some(out)
}

/// Custom certificate verifier used ONLY when the guest explicitly clears
/// `VerifyOption::PeerCa` (bit 0) via `ISslConnection::SetVerifyOption`.
#[derive(Debug)]
struct GuestNoVerifyCertVerifier;

impl ServerCertVerifier for GuestNoVerifyCertVerifier {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, TlsError> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, TlsError> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn verify_tls13_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, TlsError> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        vec![
            SignatureScheme::RSA_PKCS1_SHA256,
            SignatureScheme::RSA_PKCS1_SHA384,
            SignatureScheme::RSA_PKCS1_SHA512,
            SignatureScheme::ECDSA_NISTP256_SHA256,
            SignatureScheme::ECDSA_NISTP384_SHA384,
            SignatureScheme::ECDSA_NISTP521_SHA512,
            SignatureScheme::RSA_PSS_SHA256,
            SignatureScheme::RSA_PSS_SHA384,
            SignatureScheme::RSA_PSS_SHA512,
            SignatureScheme::ED25519,
        ]
    }
}

/// Load system PEM CA certificates when available (Linux/Unix standard bundle
/// locations) so HTTPS works even when the guest relies on built-in system CAs.
fn load_system_root_certs(roots: &mut RootCertStore) {
    const SYSTEM_CA_PATHS: &[&str] = &[
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/pki/tls/certs/ca-bundle.crt",
        "/etc/ssl/ca-bundle.pem",
        "/etc/ssl/cert.pem",
    ];
    for path in SYSTEM_CA_PATHS {
        if let Ok(bytes) = std::fs::read(path) {
            for der in decode_certs(1, &bytes) {
                let _ = roots.add(CertificateDer::from(der));
            }
            if !roots.is_empty() {
                break;
            }
        }
    }
}

/// `nn::ssl::sf::ISslConnection` backed by [`rustls::StreamOwned`].
pub struct SslConnection {
    bsd: SharedBsdTable,
    pki: Arc<Mutex<ContextPkiStore>>,
    _ssl_version: u32,
    socket_fd: Option<i32>,
    raw_stream: Option<TcpStream>,
    tls_stream: Option<StreamOwned<ClientConnection, TcpStream>>,
    peek_buf: Vec<u8>,
    host_name: String,
    verify_option: u32,
    io_mode: u32,
    session_cache_mode: u32,
    renegotiation_mode: u32,
    alpn_protocols: Vec<Vec<u8>>,
    io_timeout_ms: u32,
    do_not_close_socket: bool,
}

impl SslConnection {
    const fn new(bsd: SharedBsdTable, pki: Arc<Mutex<ContextPkiStore>>, ssl_version: u32) -> Self {
        Self {
            bsd,
            pki,
            _ssl_version: ssl_version,
            socket_fd: None,
            raw_stream: None,
            tls_stream: None,
            peek_buf: Vec::new(),
            host_name: String::new(),
            verify_option: 3, // PeerCa | HostName
            io_mode: 1,       // Blocking
            session_cache_mode: 0,
            renegotiation_mode: 0,
            alpn_protocols: Vec::new(),
            io_timeout_ms: 0,
            do_not_close_socket: false,
        }
    }

    fn read_send_buf(ctx: &ServiceContext, memory: Option<&dyn RequestMemory>) -> Vec<u8> {
        if let Some(buf) = ctx.request.send_data.first() {
            if !buf.is_empty() {
                return buf.clone();
            }
        }
        if let Some(mem) = memory {
            if let Some(desc) = ctx.request.send_buffers.first() {
                if desc.size > 0 {
                    return mem.read(desc.address, usize::try_from(desc.size).unwrap_or(0));
                }
            }
        }
        Vec::new()
    }

    fn recv_buf_cap(ctx: &ServiceContext) -> usize {
        if let Some(desc) = ctx.request.recv_buffers.first() {
            if desc.size > 0 {
                return usize::try_from(desc.size).unwrap_or(4096).min(1 << 20);
            }
        }
        4096
    }

    fn do_handshake(&mut self) -> Result<(), u32> {
        // Initialize the `StreamOwned` once and store it BEFORE driving
        // `complete_io`, so a non-blocking `WouldBlock` never drops the live
        // socket/handshake state on subsequent retries.
        if self.tls_stream.is_none() {
            let Some(tcp) = self.raw_stream.take() else {
                return Err(ssl_result::NO_SOCKET);
            };

            let mut roots = RootCertStore::empty();
            for (_, der) in &self.pki.lock().server_certs {
                let _ = roots.add(CertificateDer::from(der.clone()));
            }
            if roots.is_empty() {
                load_system_root_certs(&mut roots);
            }

            #[allow(deprecated)]
            let provider = Arc::new(rustls::crypto::ring::default_provider());
            let builder = ClientConfig::builder_with_provider(provider)
                .with_safe_default_protocol_versions()
                .map_err(|_| ssl_result::CONNECTION_RESET)?;
            let mut config = if (self.verify_option & 1) == 0 {
                builder
                    .dangerous()
                    .with_custom_certificate_verifier(Arc::new(GuestNoVerifyCertVerifier))
                    .with_no_client_auth()
            } else {
                builder.with_root_certificates(roots).with_no_client_auth()
            };
            if !self.alpn_protocols.is_empty() {
                config.alpn_protocols.clone_from(&self.alpn_protocols);
            }

            let host = if self.host_name.is_empty() {
                "localhost".to_owned()
            } else {
                self.host_name.clone()
            };
            let server_name =
                ServerName::try_from(host).map_err(|_| ssl_result::CONNECTION_RESET)?;
            let conn = ClientConnection::new(Arc::new(config), server_name)
                .map_err(|_| ssl_result::CONNECTION_RESET)?;
            self.tls_stream = Some(StreamOwned::new(conn, tcp));
        }

        let Some(ref mut tls) = self.tls_stream else {
            return Err(ssl_result::NO_SOCKET);
        };
        while tls.conn.is_handshaking() {
            if let Err(err) = tls.conn.complete_io(&mut tls.sock) {
                return Err(if err.kind() == io::ErrorKind::WouldBlock {
                    ssl_result::WOULD_BLOCK
                } else {
                    ssl_result::CONNECTION_RESET
                });
            }
        }
        Ok(())
    }
}

impl IpcService for SslConnection {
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
            // SetSocketDescriptor(0)(i32 fd) -> i32 out_fd
            0 => {
                if self.socket_fd.is_some() {
                    return ServiceReply::err(ssl_result::ALREADY_IN_USE);
                }
                let Some(fd) = ctx
                    .input
                    .get(0..4)
                    .and_then(|b| b.try_into().ok())
                    .map(i32::from_le_bytes)
                else {
                    return ServiceReply::err(ssl_result::INVALID_SOCKET);
                };
                let Some(stream) = self.bsd.lock().try_clone_tcp_stream(fd) else {
                    return ServiceReply::err(ssl_result::INVALID_SOCKET);
                };
                self.socket_fd = Some(fd);
                self.raw_stream = Some(stream);
                let out_fd = if self.do_not_close_socket { -1 } else { fd };
                ServiceReply::ok(out_fd.to_le_bytes().to_vec())
            }
            // SetHostName(1)(buf)
            1 => {
                let raw = Self::read_send_buf(ctx, memory);
                let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
                self.host_name = String::from_utf8_lossy(&raw[..end]).into_owned();
                ServiceReply::ok(vec![])
            }
            // SetVerifyOption(2)(u32)
            2 => {
                if let Some(bytes) = ctx.input.get(0..4).and_then(|b| b.try_into().ok()) {
                    self.verify_option = u32::from_le_bytes(bytes);
                }
                ServiceReply::ok(vec![])
            }
            // SetIoMode(3)(u32)
            3 => {
                if self.socket_fd.is_none() {
                    return ServiceReply::err(ssl_result::NO_SOCKET);
                }
                if let Some(bytes) = ctx.input.get(0..4).and_then(|b| b.try_into().ok()) {
                    self.io_mode = u32::from_le_bytes(bytes);
                    let nb = self.io_mode == 2;
                    if let Some(ref s) = self.raw_stream {
                        let _ = s.set_nonblocking(nb);
                    }
                    if let Some(ref s) = self.tls_stream {
                        let _ = s.sock.set_nonblocking(nb);
                    }
                }
                ServiceReply::ok(vec![])
            }
            // GetSocketDescriptor(4) -> i32
            4 => ServiceReply::ok(self.socket_fd.unwrap_or(-1).to_le_bytes().to_vec()),
            // GetHostName(5) -> (u32 len, buf)
            5 => {
                let len = u32::try_from(self.host_name.len()).unwrap_or(u32::MAX);
                let mut reply = ServiceReply::ok(len.to_le_bytes().to_vec());
                reply.recv_data = self.host_name.as_bytes().to_vec();
                reply
            }
            // GetVerifyOption(6) -> u32
            6 => ServiceReply::ok(self.verify_option.to_le_bytes().to_vec()),
            // GetIoMode(7) -> u32
            7 => ServiceReply::ok(self.io_mode.to_le_bytes().to_vec()),
            // DoHandshake(8)
            8 => match self.do_handshake() {
                Ok(()) => ServiceReply::ok(vec![]),
                Err(code) => ServiceReply::err(code),
            },
            // DoHandshakeGetServerCert(9) -> (u32 cert_size, u32 cert_count, buf)
            9 => match self.do_handshake() {
                Ok(()) => {
                    let certs_data: Vec<u8> = self
                        .tls_stream
                        .as_ref()
                        .and_then(|t| t.conn.peer_certificates())
                        .and_then(|list| list.first())
                        .map(|c| c.as_ref().to_vec())
                        .unwrap_or_default();
                    let size = u32::try_from(certs_data.len()).unwrap_or(0);
                    let count: u32 = u32::from(!certs_data.is_empty());
                    let mut out = Vec::with_capacity(8);
                    out.extend_from_slice(&size.to_le_bytes());
                    out.extend_from_slice(&count.to_le_bytes());
                    let mut reply = ServiceReply::ok(out);
                    reply.recv_data = certs_data;
                    reply
                }
                Err(code) => ServiceReply::err(code),
            },
            // Read(10) -> (u32 read_count, buf)
            10 => {
                let cap = Self::recv_buf_cap(ctx);
                if !self.peek_buf.is_empty() {
                    let take = cap.min(self.peek_buf.len());
                    let data: Vec<u8> = self.peek_buf.drain(..take).collect();
                    let mut reply = ServiceReply::ok(
                        u32::try_from(take)
                            .unwrap_or(u32::MAX)
                            .to_le_bytes()
                            .to_vec(),
                    );
                    reply.recv_data = data;
                    return reply;
                }
                let Some(ref mut tls) = self.tls_stream else {
                    return ServiceReply::err(ssl_result::NO_SOCKET);
                };
                let mut buf = vec![0u8; cap];
                match tls.read(&mut buf) {
                    Ok(n) => {
                        buf.truncate(n);
                        let mut reply = ServiceReply::ok(
                            u32::try_from(n).unwrap_or(u32::MAX).to_le_bytes().to_vec(),
                        );
                        reply.recv_data = buf;
                        reply
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        ServiceReply::err(ssl_result::WOULD_BLOCK)
                    }
                    Err(_) => ServiceReply::err(ssl_result::CONNECTION_RESET),
                }
            }
            // Write(11)(buf) -> u32 written
            11 => {
                let Some(ref mut tls) = self.tls_stream else {
                    return ServiceReply::err(ssl_result::NO_SOCKET);
                };
                let data = Self::read_send_buf(ctx, memory);
                match tls.write(&data).and_then(|n| tls.flush().map(|()| n)) {
                    Ok(n) => ServiceReply::ok(
                        u32::try_from(n).unwrap_or(u32::MAX).to_le_bytes().to_vec(),
                    ),
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        ServiceReply::err(ssl_result::WOULD_BLOCK)
                    }
                    Err(_) => ServiceReply::err(ssl_result::CONNECTION_RESET),
                }
            }
            // Pending(12) -> u32
            12 => {
                let pending = u32::try_from(self.peek_buf.len()).unwrap_or(u32::MAX).max(
                    self.tls_stream
                        .as_ref()
                        .map_or(0u32, |t| u32::from(t.conn.wants_read())),
                );
                ServiceReply::ok(pending.to_le_bytes().to_vec())
            }
            // Peek(13) -> (u32 peek_count, buf)
            13 => {
                let cap = Self::recv_buf_cap(ctx);
                if self.peek_buf.is_empty() {
                    let Some(ref mut tls) = self.tls_stream else {
                        return ServiceReply::err(ssl_result::NO_SOCKET);
                    };
                    let mut buf = vec![0u8; cap];
                    match tls.read(&mut buf) {
                        Ok(n) => {
                            buf.truncate(n);
                            self.peek_buf = buf;
                        }
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                            return ServiceReply::err(ssl_result::WOULD_BLOCK);
                        }
                        Err(_) => return ServiceReply::err(ssl_result::CONNECTION_RESET),
                    }
                }
                let take = cap.min(self.peek_buf.len());
                let mut reply = ServiceReply::ok(
                    u32::try_from(take)
                        .unwrap_or(u32::MAX)
                        .to_le_bytes()
                        .to_vec(),
                );
                reply.recv_data = self.peek_buf[..take].to_vec();
                reply
            }
            // Poll(14)(u32 poll_event, u32 timeout_ms) -> u32 out_event
            14 => {
                let requested = ctx
                    .input
                    .get(0..4)
                    .and_then(|b| b.try_into().ok())
                    .map_or(0, u32::from_le_bytes);
                let mut ready = requested & 2; // Write ready
                if (requested & 1) != 0 && (!self.peek_buf.is_empty() || self.tls_stream.is_some())
                {
                    ready |= 1;
                }
                ServiceReply::ok(ready.to_le_bytes().to_vec())
            }
            // GetVerifyCertError(15) / FlushSessionCache(19) / GetCipherInfo(25)
            15 | 19 | 25 => ServiceReply::ok(vec![]),
            // GetNeededServerCertBufferSize(16) -> u32
            16 => ServiceReply::ok(4096u32.to_le_bytes().to_vec()),
            // SetSessionCacheMode(17) / GetSessionCacheMode(18)
            17 => {
                if let Some(bytes) = ctx.input.get(0..4).and_then(|b| b.try_into().ok()) {
                    self.session_cache_mode = u32::from_le_bytes(bytes);
                }
                ServiceReply::ok(vec![])
            }
            18 => ServiceReply::ok(self.session_cache_mode.to_le_bytes().to_vec()),
            // SetRenegotiationMode(20) / GetRenegotiationMode(21)
            20 => {
                if let Some(bytes) = ctx.input.get(0..4).and_then(|b| b.try_into().ok()) {
                    self.renegotiation_mode = u32::from_le_bytes(bytes);
                }
                ServiceReply::ok(vec![])
            }
            21 => ServiceReply::ok(self.renegotiation_mode.to_le_bytes().to_vec()),
            // SetOption(22) / GetOption(23)
            22 => {
                if let (Some(opt), Some(val)) = (
                    ctx.input
                        .get(0..4)
                        .and_then(|b| b.try_into().ok())
                        .map(u32::from_le_bytes),
                    ctx.input.get(4).copied(),
                ) {
                    if opt == 0 {
                        self.do_not_close_socket = val != 0;
                    }
                }
                ServiceReply::ok(vec![])
            }
            23 => ServiceReply::ok(vec![u8::from(self.do_not_close_socket)]),
            // GetVerifyCertErrors(24) -> (u32 total, u32 written)
            24 => ServiceReply::ok(vec![0u8; 8]),
            // SetNextAlpnProto(26)(buf length-prefixed ALPN list)
            26 => {
                let raw = Self::read_send_buf(ctx, memory);
                self.alpn_protocols.clear();
                let mut i = 0;
                while i < raw.len() {
                    let len = usize::from(raw[i]);
                    i += 1;
                    if len == 0 || i + len > raw.len() {
                        break;
                    }
                    self.alpn_protocols.push(raw[i..i + len].to_vec());
                    i += len;
                }
                ServiceReply::ok(vec![])
            }
            // GetNextAlpnProto(27) -> (u32 state, u32 len, buf)
            27 => {
                let proto = self
                    .tls_stream
                    .as_ref()
                    .and_then(|t| t.conn.alpn_protocol())
                    .unwrap_or(&[]);
                let state = u32::from(!proto.is_empty());
                let len = u32::try_from(proto.len()).unwrap_or(0);
                let mut out = Vec::with_capacity(8);
                out.extend_from_slice(&state.to_le_bytes());
                out.extend_from_slice(&len.to_le_bytes());
                let mut reply = ServiceReply::ok(out);
                reply.recv_data = proto.to_vec();
                reply
            }
            // SetIoTimeout(34) / GetIoTimeout(35)
            34 => {
                if let Some(bytes) = ctx.input.get(0..4).and_then(|b| b.try_into().ok()) {
                    self.io_timeout_ms = u32::from_le_bytes(bytes);
                }
                ServiceReply::ok(vec![])
            }
            35 => ServiceReply::ok(self.io_timeout_ms.to_le_bytes().to_vec()),
            // Shutdown / close-notify (28..=33, 36)
            28..=33 | 36 => {
                if let Some(ref mut tls) = self.tls_stream {
                    tls.conn.send_close_notify();
                    let _ = tls.flush();
                }
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::bsd::{BsdEntry, BsdSocketTable};
    use crate::sf::hipc::HipcMessage;
    use rustls::pki_types::PrivateKeyDer;
    use rustls::{ServerConfig, ServerConnection};
    use std::net::TcpListener;

    // ECDSA P-256 test CA + leaf certificate for `DNS:localhost` (valid 2026..2126).
    const TEST_CA_HEX: &str = "308201973082013da0030201020214567ce40ff89c046d01e9b3a88a3d9bfbc4cdc640300a06082a8648ce3d04030230183116301406035504030c0d5279756a696e785465737443413020170d3236313231333037303134345a180f32313236313131393037303134345a30183116301406035504030c0d5279756a696e785465737443413059301306072a8648ce3d020106082a8648ce3d03010703420004a5ec96959c60e311505d000e4f75d86f187d07ce1dcc5dbc7d20822741ff4fdd4db79d9d5fe2fd9ea21b0f4ab613346bf1d616bc67d715f82aed2fc46d7dbbf5a3633061301d0603551d0e04160414aa3e7bb1853e005de2a1f1e4b5dd4d7a0e102162301f0603551d23041830168014aa3e7bb1853e005de2a1f1e4b5dd4d7a0e102162300f0603551d130101ff040530030101ff300e0603551d0f0101ff040403020204300a06082a8648ce3d040302034800304502205480a70b621fa7be08a7c13944870407f7fd61a5b27bee027c39fd3ddf4b8c7b022100e7938841642d48fcd046b8d5b27630a671b6f49d0dcd6976ca3c443fb0f9c8e8";
    const TEST_SRV_HEX: &str = "308201be30820163a0030201020214282a56a7806919b296b789a7d4471259734d198d300a06082a8648ce3d04030230183116301406035504030c0d5279756a696e785465737443413020170d3236313231333037303134345a180f32313236313131393037303134345a30143112301006035504030c096c6f63616c686f73743059301306072a8648ce3d020106082a8648ce3d03010703420004bf95c62b0527214c7def0a4ec08384f85ddafa0fad0e8b80ab05d6e05a628d219967b38dc87a137985a7d40b0dffc44c9b1c330e7b9ebc3760a2fe3a0bba97e3a3818c308189300c0603551d130101ff04023000300e0603551d0f0101ff04040302078030130603551d25040c300a06082b0601050507030130140603551d11040d300b82096c6f63616c686f7374301d0603551d0e041604140515fce1f77b67cfd40f17e9d9d23d6d06804f42301f0603551d23041830168014aa3e7bb1853e005de2a1f1e4b5dd4d7a0e102162300a06082a8648ce3d0403020349003046022100cfdf303c077cd2b9251f77a93bddf171f1abb4aeee084218af152f32660c9b6b0221009f844161a017ce185d353b08e4c7574143cbcad6bef2d959e36b51fcddd02884";
    const TEST_KEY_HEX: &str = "308187020100301306072a8648ce3d020106082a8648ce3d030107046d306b020101042064b5fbf2fb6e8448a3526a6d03e2b6c7547296c04760cff2fe9e05248ed46785a14403420004bf95c62b0527214c7def0a4ec08384f85ddafa0fad0e8b80ab05d6e05a628d219967b38dc87a137985a7d40b0dffc44c9b1c330e7b9ebc3760a2fe3a0bba97e3";

    fn hex_decode(hex: &str) -> Vec<u8> {
        hex.as_bytes()
            .chunks_exact(2)
            .map(|c| {
                let s = std::str::from_utf8(c).unwrap();
                u8::from_str_radix(s, 16).unwrap()
            })
            .collect()
    }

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
    fn ssl_rustls_handshake_and_encrypted_echo_over_bsd_socket() {
        let ca_der = hex_decode(TEST_CA_HEX);
        let srv_der = hex_decode(TEST_SRV_HEX);
        let key_der = hex_decode(TEST_KEY_HEX);

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind tls server");
        let addr = listener.local_addr().unwrap();

        let srv_cert = CertificateDer::from(srv_der);
        let srv_key = PrivateKeyDer::try_from(key_der).expect("parse pkcs8 key");
        #[allow(deprecated)]
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let srv_cfg = Arc::new(
            ServerConfig::builder_with_provider(provider)
                .with_safe_default_protocol_versions()
                .unwrap()
                .with_no_client_auth()
                .with_single_cert(vec![srv_cert], srv_key)
                .expect("server config"),
        );

        let server_thread = std::thread::spawn(move || {
            let (sock, _) = listener.accept().expect("accept");
            let conn = ServerConnection::new(srv_cfg).expect("server conn");
            let mut tls = StreamOwned::new(conn, sock);
            let mut buf = [0u8; 64];
            let n = tls.read(&mut buf).expect("server read");
            tls.write_all(&buf[..n]).expect("server echo");
            tls.flush().expect("flush");
        });

        let bsd = Arc::new(Mutex::new(BsdSocketTable::new()));
        let client_tcp = TcpStream::connect(addr).expect("connect");
        let fd = bsd
            .lock()
            .insert(BsdEntry::TcpStream {
                stream: client_tcp,
                nonblocking: false,
            })
            .unwrap();

        let mut ssl_root = SslService::new(bsd);
        assert_eq!(
            call(&mut ssl_root, 0, &0u32.to_le_bytes(), vec![]).result,
            0
        );
        let mut ctx = ssl_root.take_pending_objects().pop().expect("ISslContext");

        // Import test CA certificate (DER format = 2).
        let imp = call(ctx.as_mut(), 4, &2u32.to_le_bytes(), vec![ca_der]);
        assert_eq!(imp.result, 0);

        assert_eq!(call(ctx.as_mut(), 2, &[], vec![]).result, 0);
        let mut conn = ctx.take_pending_objects().pop().expect("ISslConnection");

        assert_eq!(call(conn.as_mut(), 0, &fd.to_le_bytes(), vec![]).result, 0);
        assert_eq!(
            call(conn.as_mut(), 1, &[], vec![b"localhost\0".to_vec()]).result,
            0
        );
        assert_eq!(call(conn.as_mut(), 8, &[], vec![]).result, 0);

        let w = call(conn.as_mut(), 11, &[], vec![b"ryujinx-tls-ok".to_vec()]);
        assert_eq!(w.result, 0);
        assert_eq!(u32::from_le_bytes(w.output[0..4].try_into().unwrap()), 14);

        let r = call(conn.as_mut(), 10, &[], vec![]);
        assert_eq!(r.result, 0);
        assert_eq!(r.recv_data, b"ryujinx-tls-ok");

        server_thread
            .join()
            .expect("server thread finished cleanly");
    }
}
