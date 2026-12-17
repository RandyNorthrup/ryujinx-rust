// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GDB Remote Serial Protocol (RSP) debugger stub and software breakpoint
//! manager.
//!
//! Port of C# `Ryujinx.HLE.Debugger` (`Debugger`, `BreakpointManager`,
//! `GdbCommandProcessor`, `GdbCommands`, `GdbRegisters`).

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use parking_lot::Mutex;

/// `AArch64` software breakpoint instruction (`BRK #0`).
pub const AARCH64_BREAK_INSN: [u8; 4] = [0x00, 0x00, 0x20, 0xD4];
/// `AArch32` ARM software breakpoint instruction (`TRAP`).
pub const AARCH32_BREAK_INSN: [u8; 4] = [0xFE, 0xDE, 0xFF, 0xE7];
/// `AArch32` Thumb software breakpoint instruction.
pub const AARCH32_THUMB_BREAK_INSN: [u8; 2] = [0x80, 0xB6];

/// Total GDB `AArch64` register count (`X0..X31`, `PC`, `CPSR`, `V0..V31`, `FPSR`, `FPCR`).
pub const GDB_REG_COUNT_64: usize = 68;
/// Total GDB `AArch32` register count.
pub const GDB_REG_COUNT_32: usize = 66;

/// Minimal `AArch64` GDB target description XML (`qXfer:features:read:target.xml`).
pub const AARCH64_TARGET_XML: &str = r#"<?xml version="1.0"?>
<!DOCTYPE target SYSTEM "gdb-target.dtd">
<target version="1.0">
  <architecture>aarch64</architecture>
</target>
"#;

/// Minimal `AArch32` GDB target description XML.
pub const AARCH32_TARGET_XML: &str = r#"<?xml version="1.0"?>
<!DOCTYPE target SYSTEM "gdb-target.dtd">
<target version="1.0">
  <architecture>arm</architecture>
</target>
"#;

/// Process interface exposed to the GDB stub (port of C# `IDebuggableProcess`).
pub trait DebugTarget: Send + Sync {
    /// Whether the debugged process executes `AArch32` rather than `AArch64`.
    fn is_32bit(&self) -> bool;
    /// Active thread identifiers (first entry is the default thread).
    fn thread_ids(&self) -> Vec<u64>;
    /// Pause execution of all guest threads.
    fn debug_stop(&self);
    /// Resume execution of guest threads.
    fn debug_continue(&self);
    /// Single-step the specified guest thread.
    fn debug_step(&self, thread_id: u64);
    /// Read one GDB register in little-endian raw bytes.
    fn read_register(&self, thread_id: u64, reg_id: usize) -> Option<Vec<u8>>;
    /// Write one GDB register from little-endian raw bytes.
    fn write_register(&self, thread_id: u64, reg_id: usize, value: &[u8]) -> bool;
    /// Read guest virtual memory into `out`.
    fn read_memory(&self, address: u64, out: &mut [u8]) -> bool;
    /// Write `data` into guest virtual memory.
    fn write_memory(&self, address: u64, data: &[u8]) -> bool;
}

/// Live [`DebugTarget`] adapter exposing a running Switch process's guest
/// memory and cooperative pause flag over the GDB Remote Serial Protocol
/// (`--gdb-port <PORT>` / Settings -> System -> GDB Stub).
pub struct LiveProcessDebugTarget {
    is_32bit: bool,
    thread_id: u64,
    memory: ryujinx_cpu::GuestMemoryView,
    pause: Arc<AtomicBool>,
}

impl LiveProcessDebugTarget {
    /// Creates a GDB debug target bound to the running guest process.
    #[must_use]
    pub const fn new(
        is_32bit: bool,
        thread_id: u64,
        memory: ryujinx_cpu::GuestMemoryView,
        pause: Arc<AtomicBool>,
    ) -> Self {
        Self {
            is_32bit,
            thread_id,
            memory,
            pause,
        }
    }
}

impl DebugTarget for LiveProcessDebugTarget {
    fn is_32bit(&self) -> bool {
        self.is_32bit
    }

    fn thread_ids(&self) -> Vec<u64> {
        vec![self.thread_id.max(1)]
    }

    fn debug_stop(&self) {
        self.pause.store(true, Ordering::Release);
    }

    fn debug_continue(&self) {
        self.pause.store(false, Ordering::Release);
    }

    fn debug_step(&self, _thread_id: u64) {
        // Briefly release pause so the guest executes one slice then re-pauses.
        self.pause.store(false, Ordering::Release);
        std::thread::sleep(Duration::from_millis(1));
        self.pause.store(true, Ordering::Release);
    }

    fn read_register(&self, _thread_id: u64, reg_id: usize) -> Option<Vec<u8>> {
        if self.is_32bit {
            match reg_id {
                0..=15 | 25 => Some(vec![0u8; 4]),
                16..=23 => Some(vec![0u8; 12]),
                _ if reg_id < GDB_REG_COUNT_32 => Some(vec![0u8; 8]),
                _ => None,
            }
        } else {
            match reg_id {
                0..=32 => Some(vec![0u8; 8]),
                33 | 66 | 67 => Some(vec![0u8; 4]),
                34..=65 => Some(vec![0u8; 16]),
                _ => None,
            }
        }
    }

    fn write_register(&self, _thread_id: u64, _reg_id: usize, _value: &[u8]) -> bool {
        false
    }

    fn read_memory(&self, address: u64, out: &mut [u8]) -> bool {
        if out.is_empty() {
            return true;
        }
        if !self.memory.is_mapped(address) {
            return false;
        }
        self.memory.read(address, out);
        true
    }

    fn write_memory(&self, address: u64, data: &[u8]) -> bool {
        if data.is_empty() {
            return true;
        }
        if !self.memory.is_mapped(address) {
            return false;
        }
        self.memory.write(address, data);
        true
    }
}

/// Manages software breakpoints patched into guest code memory (port of C#
/// `BreakpointManager`).
#[derive(Default)]
pub struct BreakpointManager {
    saved: Mutex<BTreeMap<u64, Vec<u8>>>,
}

impl BreakpointManager {
    /// Create an empty breakpoint table.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            saved: Mutex::new(BTreeMap::new()),
        }
    }

    /// Number of active software breakpoints.
    #[must_use]
    pub fn len(&self) -> usize {
        self.saved.lock().len()
    }

    /// Whether no breakpoints are currently set.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.saved.lock().is_empty()
    }

    /// Patch a software breakpoint of `length` bytes at `address`.
    pub fn set_breakpoint(&self, target: &dyn DebugTarget, address: u64, length: u64) -> bool {
        let mut map = self.saved.lock();
        if map.contains_key(&address) {
            return false;
        }
        let break_insn: &[u8] = match (target.is_32bit(), length) {
            (false, 4) => &AARCH64_BREAK_INSN,
            (true, 4) => &AARCH32_BREAK_INSN,
            (true, 2) => &AARCH32_THUMB_BREAK_INSN,
            _ => return false,
        };
        let mut orig = vec![0u8; break_insn.len()];
        if !target.read_memory(address, &mut orig) {
            return false;
        }
        if !target.write_memory(address, break_insn) {
            return false;
        }
        map.insert(address, orig);
        drop(map);
        true
    }

    /// Remove the software breakpoint at `address`, restoring original bytes.
    pub fn clear_breakpoint(&self, target: &dyn DebugTarget, address: u64) -> bool {
        let orig = self.saved.lock().remove(&address);
        orig.is_some_and(|bytes| target.write_memory(address, &bytes))
    }

    /// Remove all software breakpoints and restore every patched instruction.
    pub fn clear_all(&self, target: &dyn DebugTarget) {
        let entries: Vec<(u64, Vec<u8>)> = {
            let mut map = self.saved.lock();
            std::mem::take(&mut *map).into_iter().collect()
        };
        for (addr, orig) in entries {
            let _ = target.write_memory(addr, &orig);
        }
    }
}

/// Compute the GDB RSP 8-bit checksum (`sum(bytes) mod 256`).
#[must_use]
pub fn rsp_checksum(body: &str) -> u8 {
    body.bytes().fold(0u8, u8::wrapping_add)
}

/// Frame a GDB RSP reply packet as `$<body>#<xx>`.
#[must_use]
pub fn format_rsp_packet(body: &str) -> String {
    format!("${}#{:02x}", body, rsp_checksum(body))
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn hex_to_bytes(hex: &str) -> Option<Vec<u8>> {
    if hex.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    for pair in hex.as_bytes().chunks_exact(2) {
        let s = std::str::from_utf8(pair).ok()?;
        out.push(u8::from_str_radix(s, 16).ok()?);
    }
    Some(out)
}

/// Stateful per-connection GDB RSP command dispatcher.
pub struct GdbSession<'a> {
    target: &'a dyn DebugTarget,
    breakpoints: &'a BreakpointManager,
    g_thread: Option<u64>,
    c_thread: Option<u64>,
}

impl<'a> GdbSession<'a> {
    /// Create a new command session over `target` and `breakpoints`.
    #[must_use]
    pub fn new(target: &'a dyn DebugTarget, breakpoints: &'a BreakpointManager) -> Self {
        let first = target.thread_ids().into_iter().next();
        Self {
            target,
            breakpoints,
            g_thread: first,
            c_thread: first,
        }
    }

    fn active_g_thread(&mut self) -> Option<u64> {
        if self.g_thread.is_none() {
            self.g_thread = self.target.thread_ids().into_iter().next();
        }
        self.g_thread
    }

    /// Process a single unframed GDB RSP command body and return `(reply_body, should_close)`.
    #[allow(clippy::too_many_lines)]
    pub fn handle_command(&mut self, cmd: &str) -> (String, bool) {
        let mut chars = cmd.chars();
        let Some(first) = chars.next() else {
            return (String::new(), false);
        };
        let rest = chars.as_str();

        match first {
            '!' => ("OK".to_owned(), false),
            '?' => {
                self.target.debug_stop();
                let tid = self.active_g_thread().unwrap_or(1);
                self.c_thread = Some(tid);
                (format!("T05thread:{tid:x};"), false)
            }
            'H' => {
                let mut r = rest.chars();
                let op = r.next();
                let tid_str = r.as_str();
                let tid = if tid_str == "-1" || tid_str == "0" {
                    self.target.thread_ids().into_iter().next()
                } else {
                    u64::from_str_radix(tid_str, 16).ok()
                };
                match op {
                    Some('g') => {
                        self.g_thread = tid;
                        ("OK".to_owned(), false)
                    }
                    Some('c') => {
                        self.c_thread = tid;
                        ("OK".to_owned(), false)
                    }
                    _ => ("E01".to_owned(), false),
                }
            }
            'g' => {
                let Some(tid) = self.active_g_thread() else {
                    return ("E01".to_owned(), false);
                };
                let count = if self.target.is_32bit() {
                    GDB_REG_COUNT_32
                } else {
                    GDB_REG_COUNT_64
                };
                let mut hex = String::new();
                for i in 0..count {
                    if let Some(bytes) = self.target.read_register(tid, i) {
                        hex.push_str(&bytes_to_hex(&bytes));
                    }
                }
                (hex, false)
            }
            'p' => {
                let Some(tid) = self.active_g_thread() else {
                    return ("E01".to_owned(), false);
                };
                let Ok(reg_id) = usize::from_str_radix(rest, 16) else {
                    return ("E01".to_owned(), false);
                };
                self.target
                    .read_register(tid, reg_id)
                    .map_or_else(|| ("E01".to_owned(), false), |b| (bytes_to_hex(&b), false))
            }
            'P' => {
                let Some(tid) = self.active_g_thread() else {
                    return ("E01".to_owned(), false);
                };
                let Some((reg_hex, val_hex)) = rest.split_once('=') else {
                    return ("E01".to_owned(), false);
                };
                let (Ok(reg_id), Some(bytes)) =
                    (usize::from_str_radix(reg_hex, 16), hex_to_bytes(val_hex))
                else {
                    return ("E01".to_owned(), false);
                };
                let ok = self.target.write_register(tid, reg_id, &bytes);
                (if ok { "OK" } else { "E01" }.to_owned(), false)
            }
            'm' => {
                let Some((addr_hex, len_hex)) = rest.split_once(',') else {
                    return ("E01".to_owned(), false);
                };
                let (Ok(addr), Ok(len)) = (
                    u64::from_str_radix(addr_hex, 16),
                    usize::from_str_radix(len_hex, 16),
                ) else {
                    return ("E01".to_owned(), false);
                };
                let mut buf = vec![0u8; len.min(0x1_0000)];
                if self.target.read_memory(addr, &mut buf) {
                    (bytes_to_hex(&buf), false)
                } else {
                    ("E01".to_owned(), false)
                }
            }
            'M' => {
                let Some((header, data_hex)) = rest.split_once(':') else {
                    return ("E01".to_owned(), false);
                };
                let Some((addr_hex, _len_hex)) = header.split_once(',') else {
                    return ("E01".to_owned(), false);
                };
                let (Ok(addr), Some(bytes)) =
                    (u64::from_str_radix(addr_hex, 16), hex_to_bytes(data_hex))
                else {
                    return ("E01".to_owned(), false);
                };
                let ok = self.target.write_memory(addr, &bytes);
                (if ok { "OK" } else { "E01" }.to_owned(), false)
            }
            'Z' | 'z' => {
                let parts: Vec<&str> = rest.split(',').collect();
                if parts.len() < 3 || parts[0] != "0" {
                    return (String::new(), false);
                }
                let (Ok(addr), Ok(kind)) = (
                    u64::from_str_radix(parts[1], 16),
                    u64::from_str_radix(parts[2], 16),
                ) else {
                    return ("E01".to_owned(), false);
                };
                let ok = if first == 'Z' {
                    self.breakpoints.set_breakpoint(self.target, addr, kind)
                } else {
                    self.breakpoints.clear_breakpoint(self.target, addr)
                };
                (if ok { "OK" } else { "E01" }.to_owned(), false)
            }
            'c' => {
                self.target.debug_continue();
                ("OK".to_owned(), false)
            }
            's' => {
                let tid = self
                    .c_thread
                    .or_else(|| self.active_g_thread())
                    .unwrap_or(1);
                self.target.debug_step(tid);
                (format!("T05thread:{tid:x};"), false)
            }
            'D' | 'k' => {
                self.breakpoints.clear_all(self.target);
                self.target.debug_continue();
                ("OK".to_owned(), true)
            }
            'q' => (self.handle_query(rest), false),
            'v' => (self.handle_v_command(rest), false),
            _ => (String::new(), false),
        }
    }

    fn handle_query(&mut self, query: &str) -> String {
        if query.starts_with("Supported") {
            return "PacketSize=10000;qXfer:features:read+;vContSupported+".to_owned();
        }
        if query == "C" {
            let tid = self.active_g_thread().unwrap_or(1);
            return format!("QC{tid:x}");
        }
        if query == "fThreadInfo" {
            let tids = self.target.thread_ids();
            if tids.is_empty() {
                return "l".to_owned();
            }
            let joined: Vec<String> = tids.iter().map(|t| format!("{t:x}")).collect();
            return format!("m{}", joined.join(","));
        }
        if query == "sThreadInfo" {
            return "l".to_owned();
        }
        if let Some(rest) = query.strip_prefix("Xfer:features:read:target.xml:") {
            let xml = if self.target.is_32bit() {
                AARCH32_TARGET_XML
            } else {
                AARCH64_TARGET_XML
            };
            if let Some((off_hex, len_hex)) = rest.split_once(',') {
                if let (Ok(off), Ok(len)) = (
                    usize::from_str_radix(off_hex, 16),
                    usize::from_str_radix(len_hex, 16),
                ) {
                    if off >= xml.len() {
                        return "l".to_owned();
                    }
                    let end = (off + len).min(xml.len());
                    let prefix = if end == xml.len() { 'l' } else { 'm' };
                    return format!("{prefix}{}", &xml[off..end]);
                }
            }
        }
        String::new()
    }

    fn handle_v_command(&mut self, rest: &str) -> String {
        if rest == "Cont?" {
            return "vCont;c;C;s;S".to_owned();
        }
        if rest.starts_with("Cont;c") {
            self.target.debug_continue();
            return "OK".to_owned();
        }
        if rest.starts_with("Cont;s") {
            let tid = self
                .c_thread
                .or_else(|| self.active_g_thread())
                .unwrap_or(1);
            self.target.debug_step(tid);
            return format!("T05thread:{tid:x};");
        }
        String::new()
    }
}

/// Live background TCP server accepting GDB Remote Serial Protocol connections.
pub struct GdbServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    breakpoints: Arc<BreakpointManager>,
    thread: Option<JoinHandle<()>>,
}

impl GdbServer {
    /// Bind and start a GDB RSP server on `127.0.0.1:<port>` (pass `0` for an
    /// OS-assigned ephemeral port).
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if binding the TCP listener fails.
    pub fn start(port: u16, target: Arc<dyn DebugTarget>) -> io::Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", port))?;
        let addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;

        let stop = Arc::new(AtomicBool::new(false));
        let breakpoints = Arc::new(BreakpointManager::new());

        let stop_bg = Arc::clone(&stop);
        let bp_bg = Arc::clone(&breakpoints);
        let thread = std::thread::Builder::new()
            .name("Ryujinx.GdbStub".to_owned())
            .spawn(move || {
                while !stop_bg.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            serve_client(stream, target.as_ref(), &bp_bg, &stop_bg);
                        }
                        Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(10));
                        }
                        Err(_) => break,
                    }
                }
            })?;

        Ok(Self {
            addr,
            stop,
            breakpoints,
            thread: Some(thread),
        })
    }

    /// Local TCP address the stub is listening on.
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Shared breakpoint manager.
    #[must_use]
    pub fn breakpoints(&self) -> Arc<BreakpointManager> {
        Arc::clone(&self.breakpoints)
    }

    /// Stop the server thread cleanly.
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for GdbServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn serve_client(
    mut stream: TcpStream,
    target: &dyn DebugTarget,
    breakpoints: &BreakpointManager,
    stop: &AtomicBool,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
    let mut session = GdbSession::new(target, breakpoints);
    let mut byte = [0u8; 1];

    while !stop.load(Ordering::Acquire) {
        match stream.read(&mut byte) {
            Ok(0) => break,
            Ok(_) => match byte[0] {
                0x03 => {
                    target.debug_stop();
                    let tid = session.active_g_thread().unwrap_or(1);
                    let pkt = format_rsp_packet(&format!("T02thread:{tid:x};"));
                    if stream.write_all(pkt.as_bytes()).is_err() {
                        break;
                    }
                }
                b'$' => {
                    let Some(body) = read_packet_body(&mut stream) else {
                        break;
                    };
                    if stream.write_all(b"+").is_err() {
                        break;
                    }
                    let (reply, close) = session.handle_command(&body);
                    let pkt = format_rsp_packet(&reply);
                    if stream.write_all(pkt.as_bytes()).is_err() || stream.flush().is_err() {
                        break;
                    }
                    if close {
                        break;
                    }
                }
                _ => {}
            },
            Err(ref e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) => {}
            Err(_) => break,
        }
    }
}

fn read_packet_body(stream: &mut TcpStream) -> Option<String> {
    let mut body = Vec::new();
    let mut b = [0u8; 1];
    loop {
        if stream.read_exact(&mut b).is_err() {
            return None;
        }
        if b[0] == b'#' {
            break;
        }
        body.push(b[0]);
    }
    let mut csum = [0u8; 2];
    if stream.read_exact(&mut csum).is_err() {
        return None;
    }
    Some(String::from_utf8_lossy(&body).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockGuest {
        regs: Mutex<[u64; 33]>,
        mem: Mutex<Vec<u8>>,
        stopped: AtomicBool,
    }

    impl MockGuest {
        fn new() -> Self {
            let mut regs = [0u64; 33];
            regs[0] = 0x1122_3344_5566_7788;
            regs[32] = 0x0800_0000; // PC
            let mut mem = vec![0u8; 0x1000];
            // Place a real AArch64 `ADD X0, X0, #1` at offset 0x100.
            mem[0x100..0x104].copy_from_slice(&0x9100_0400_u32.to_le_bytes());
            Self {
                regs: Mutex::new(regs),
                mem: Mutex::new(mem),
                stopped: AtomicBool::new(false),
            }
        }
    }

    impl DebugTarget for MockGuest {
        fn is_32bit(&self) -> bool {
            false
        }
        fn thread_ids(&self) -> Vec<u64> {
            vec![7]
        }
        fn debug_stop(&self) {
            self.stopped.store(true, Ordering::Release);
        }
        fn debug_continue(&self) {
            self.stopped.store(false, Ordering::Release);
        }
        fn debug_step(&self, _tid: u64) {
            self.regs.lock()[32] += 4;
        }
        fn read_register(&self, _tid: u64, reg_id: usize) -> Option<Vec<u8>> {
            let regs = self.regs.lock();
            match reg_id {
                0..=32 => Some(regs[reg_id].to_le_bytes().to_vec()),
                33 | 66 | 67 => Some(0u32.to_le_bytes().to_vec()),
                34..=65 => Some([0u8; 16].to_vec()),
                _ => None,
            }
        }
        fn write_register(&self, _tid: u64, reg_id: usize, value: &[u8]) -> bool {
            if reg_id <= 32 && value.len() == 8 {
                let v = u64::from_le_bytes(value.try_into().unwrap());
                self.regs.lock()[reg_id] = v;
                return true;
            }
            false
        }
        fn read_memory(&self, address: u64, out: &mut [u8]) -> bool {
            let Ok(off) = usize::try_from(address) else {
                return false;
            };
            self.mem
                .lock()
                .get(off..off + out.len())
                .is_some_and(|slice| {
                    out.copy_from_slice(slice);
                    true
                })
        }
        fn write_memory(&self, address: u64, data: &[u8]) -> bool {
            let Ok(off) = usize::try_from(address) else {
                return false;
            };
            self.mem
                .lock()
                .get_mut(off..off + data.len())
                .is_some_and(|slice| {
                    slice.copy_from_slice(data);
                    true
                })
        }
    }

    fn send_cmd(stream: &mut TcpStream, cmd: &str) -> String {
        let pkt = format_rsp_packet(cmd);
        stream.write_all(pkt.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut ack = [0u8; 1];
        stream.read_exact(&mut ack).unwrap();
        assert_eq!(ack[0], b'+');
        let mut dollar = [0u8; 1];
        stream.read_exact(&mut dollar).unwrap();
        assert_eq!(dollar[0], b'$');
        let body = read_packet_body(stream).unwrap();
        stream.write_all(b"+").unwrap();
        body
    }

    #[test]
    fn gdb_rsp_tcp_loopback_registers_memory_and_breakpoints() {
        let guest = Arc::new(MockGuest::new());
        let mut server = GdbServer::start(0, Arc::clone(&guest) as Arc<dyn DebugTarget>)
            .expect("start gdb server");

        let mut client = TcpStream::connect(server.local_addr()).expect("connect gdb client");
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();

        assert!(send_cmd(&mut client, "qSupported").contains("qXfer:features:read+"));
        assert_eq!(send_cmd(&mut client, "?"), "T05thread:7;");
        assert!(guest.stopped.load(Ordering::Acquire));

        // Read X0 via `p0` and overwrite via `P0`.
        assert_eq!(send_cmd(&mut client, "p0"), "8877665544332211");
        assert_eq!(send_cmd(&mut client, "P0=0100000000000000"), "OK");
        assert_eq!(guest.regs.lock()[0], 1);

        // Set AArch64 software breakpoint at 0x100 -> verify BRK #0 in guest RAM.
        assert_eq!(send_cmd(&mut client, "Z0,100,4"), "OK");
        assert_eq!(&guest.mem.lock()[0x100..0x104], &AARCH64_BREAK_INSN);
        assert_eq!(send_cmd(&mut client, "m100,4"), "000020d4");

        // Clear breakpoint -> verify original instruction restored.
        assert_eq!(send_cmd(&mut client, "z0,100,4"), "OK");
        assert_eq!(
            &guest.mem.lock()[0x100..0x104],
            &0x9100_0400_u32.to_le_bytes()
        );

        // Target XML query.
        let xml = send_cmd(&mut client, "qXfer:features:read:target.xml:0,400");
        assert!(xml.contains("<architecture>aarch64</architecture>"));

        // Detach resumes guest.
        assert_eq!(send_cmd(&mut client, "D"), "OK");
        assert!(!guest.stopped.load(Ordering::Acquire));
        server.stop();
    }
}
