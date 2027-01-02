// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The CPU <-> service-host seam: routes a guest `svcSendSyncRequest` into the
//! HLE [`ServerManager`].
//!
//! When guest code executes `SVC #0x21` (`SendSyncRequest`), the kernel must
//! read the HIPC request the guest wrote into its IPC message buffer (in guest
//! memory, at the thread's TLS), hand it to the addressed session's service,
//! and write the reply back into the same buffer. [`dispatch_send_sync_request`]
//! is that bridge; it ties Phase-6 execution (the JIT + guest address space) to
//! the Phase-7 IPC framework ([`ryujinx_horizon::sf`]).

use std::borrow::Cow;
use std::cell::RefCell;
use std::sync::{Arc, RwLock};

use armeilleure::memory::MemoryManager;
use ryujinx_horizon::sf::hipc::{HipcError, HipcMessage};
use ryujinx_horizon::sf::server::{ServerManager, TimeoutReply};
use ryujinx_horizon::sf::service::RequestMemory;
use ryujinx_kernel::kernel::KernelContext;
use ryujinx_kernel::memory::KMemoryPermission;

/// Shared list of dynamically mapped executable code ranges `(start_va, end_va)`
/// (populated by `ldr:ro` `LoadNro` and consulted by the JIT instruction reader).
pub type DynamicCodeRanges = Arc<RwLock<Vec<(u64, u64)>>>;

/// Callback invoked whenever dynamic guest code is mapped or unmapped.
///
/// Triggered by `ldr:ro` (`LoadNro`/`UnloadNro`) so the JIT evicts any stale
/// compiled blocks covering `[start_va, end_va)` across L1, L2, fast-table,
/// and Tier-1 caches.
pub type JitRangeInvalidator<'a> = dyn Fn(u64, u64) + Send + Sync + 'a;

/// `NRO0` magic (`"NRO0"` little-endian).
const NRO0_MAGIC: u32 = 0x304F_524E;
/// Guard page size placed on both sides of mapped NRO modules.
const NRO_GUARD_SIZE: u64 = 0x4000;
/// `RoResult::InsufficientAddressSpace` (module 22, description 2).
const RO_INSUFFICIENT_ADDRESS_SPACE: u32 = (2 << 9) | 0x16;
/// `RoResult::InvalidSize` (module 22, description 1025).
const RO_INVALID_SIZE: u32 = (1025 << 9) | 0x16;
/// `RoResult::InvalidAddress` (module 22, description 1026).
const RO_INVALID_ADDRESS: u32 = (1026 << 9) | 0x16;

/// Size of the per-thread IPC message buffer (Switch TLS message region).
pub const IPC_BUFFER_SIZE: usize = 0x100;

/// Read-only [`RequestMemory`] over the calling process's [`MemoryManager`] for
/// the duration of one `svcSendSyncRequest`. A service whose command must read
/// guest memory beyond its declared IPC buffers (e.g. `nvdrv` `SubmitGpfifo`
/// following each GPFIFO entry to its pushbuffer at a GPU virtual address) reads
/// it through this; writes it produces flow back via `ServiceReply::guest_writes`,
/// which the bridge applies with the writable `&mut M` after dispatch.
struct BridgeMemory<'a, M: MemoryManager> {
    memory: RefCell<&'a mut M>,
    kernel: RefCell<&'a mut KernelContext>,
    pid: u64,
    dynamic_code_ranges: Option<&'a DynamicCodeRanges>,
    invalidate_jit: Option<&'a JitRangeInvalidator<'a>>,
}

impl<M: MemoryManager> RequestMemory for BridgeMemory<'_, M> {
    fn read(&self, address: u64, size: usize) -> Vec<u8> {
        let memory = self.memory.borrow();
        let mut bytes = vec![0u8; size];
        memory.read_bytes(address, &mut bytes);
        bytes
    }

    fn map_nro(
        &self,
        nro_addr: u64,
        nro_size: u64,
        bss_addr: u64,
        bss_size: u64,
    ) -> Result<u64, u32> {
        if nro_size == 0 || (nro_size & 0xFFF) != 0 || (bss_size & 0xFFF) != 0 {
            return Err(RO_INVALID_SIZE);
        }
        if (nro_addr & 0xFFF) != 0 || (bss_size != 0 && (bss_addr & 0xFFF) != 0) {
            return Err(RO_INVALID_ADDRESS);
        }
        let total_size = nro_size.checked_add(bss_size).ok_or(RO_INVALID_SIZE)?;

        // Inspect NRO0 header while `nro_addr` is still readable (before borrowing).
        let (text_off, text_sz, ro_off, ro_sz, data_off, data_sz) = {
            let mem = self.memory.borrow();
            let magic = mem.read_u32(nro_addr + 0x10);
            if magic == NRO0_MAGIC {
                (
                    u64::from(mem.read_u32(nro_addr + 0x20)),
                    u64::from(mem.read_u32(nro_addr + 0x24)),
                    u64::from(mem.read_u32(nro_addr + 0x28)),
                    u64::from(mem.read_u32(nro_addr + 0x2C)),
                    u64::from(mem.read_u32(nro_addr + 0x30)),
                    u64::from(mem.read_u32(nro_addr + 0x34)),
                )
            } else {
                (0, nro_size, nro_size, 0, nro_size, 0)
            }
        };

        let mut kernel = self.kernel.borrow_mut();
        let Some(proc) = kernel.process_mut(self.pid) else {
            return Ok(nro_addr);
        };
        let mapped_addr = proc
            .page_table
            .find_free_code_region(total_size, NRO_GUARD_SIZE)
            .ok_or(RO_INSUFFICIENT_ADDRESS_SPACE)?;

        proc.page_table
            .map_process_code_memory(mapped_addr, nro_addr, nro_size)
            .map_err(|e| u32::from_ne_bytes(e.error_code().to_ne_bytes()))?;

        if bss_size > 0 {
            if let Err(err) =
                proc.page_table
                    .map_process_code_memory(mapped_addr + nro_size, bss_addr, bss_size)
            {
                let _ = proc
                    .page_table
                    .unmap_process_code_memory(mapped_addr, nro_addr, nro_size);
                return Err(u32::from_ne_bytes(err.error_code().to_ne_bytes()));
            }
            // Zero the newly mapped BSS region (mirrors C# `RoInterface.SetNroMemoryPermissions`).
            let mut mem = self.memory.borrow_mut();
            let bss_start = mapped_addr + nro_size;
            for off in (0..bss_size).step_by(8) {
                mem.write_u64(bss_start + off, 0);
            }
        }

        if text_sz > 0 {
            let _ = proc.page_table.set_process_memory_permission(
                mapped_addr + text_off,
                text_sz,
                KMemoryPermission::READ_AND_EXECUTE,
            );
        }
        if ro_sz > 0 {
            let _ = proc.page_table.set_process_memory_permission(
                mapped_addr + ro_off,
                ro_sz,
                KMemoryPermission::READ,
            );
        }
        let rw_size = data_sz.saturating_add(bss_size);
        if rw_size > 0 {
            let _ = proc.page_table.set_process_memory_permission(
                mapped_addr + data_off,
                rw_size,
                KMemoryPermission::READ_AND_WRITE,
            );
        }

        if let Some(ranges) = self.dynamic_code_ranges {
            let exec_start = mapped_addr + text_off;
            let exec_end = exec_start.saturating_add(if text_sz > 0 { text_sz } else { nro_size });
            if let Ok(mut guard) = ranges.write() {
                guard.push((exec_start, exec_end));
            }
        }
        if let Some(invalidate) = self.invalidate_jit {
            invalidate(mapped_addr, mapped_addr.saturating_add(total_size));
        }

        Ok(mapped_addr)
    }

    fn unmap_nro(
        &self,
        mapped_addr: u64,
        nro_addr: u64,
        nro_size: u64,
        bss_addr: u64,
        bss_size: u64,
    ) -> Result<(), u32> {
        let end = mapped_addr.saturating_add(nro_size.saturating_add(bss_size));
        if let Some(ranges) = self.dynamic_code_ranges {
            if let Ok(mut guard) = ranges.write() {
                guard.retain(|&(s, _)| s < mapped_addr || s >= end);
            }
        }
        if let Some(invalidate) = self.invalidate_jit {
            invalidate(mapped_addr, end);
        }
        let mut kernel = self.kernel.borrow_mut();
        let Some(proc) = kernel.process_mut(self.pid) else {
            return Ok(());
        };
        if bss_size > 0 {
            let _ = proc.page_table.unmap_process_code_memory(
                mapped_addr + nro_size,
                bss_addr,
                bss_size,
            );
        }
        if nro_size > 0 {
            let _ = proc
                .page_table
                .unmap_process_code_memory(mapped_addr, nro_addr, nro_size);
        }
        Ok(())
    }

    fn resolve_transfer_memory(&self, handle: i32) -> Option<(u64, u64)> {
        self.kernel
            .borrow()
            .transfer_memory_region(self.pid, handle)
    }

    fn map_jit_code_memory(
        &self,
        handle: i32,
        size: u64,
        executable: bool,
    ) -> Result<(u64, u64), u32> {
        let (user_va, sys_va) = self
            .kernel
            .borrow_mut()
            .map_jit_code_memory(self.pid, handle, size, executable)
            .map_err(|e| u32::from_ne_bytes(e.error_code().to_ne_bytes()))?;
        if executable {
            let end = user_va.saturating_add(size);
            if let Some(ranges) = self.dynamic_code_ranges {
                if let Ok(mut guard) = ranges.write() {
                    guard.push((user_va, end));
                }
            }
            if let Some(invalidate) = self.invalidate_jit {
                invalidate(user_va, end);
            }
        }
        Ok((user_va, sys_va))
    }

    fn map_jit_transfer_memory(&self, handle: i32, size: u64) -> Result<u64, u32> {
        self.kernel
            .borrow_mut()
            .map_jit_transfer_memory(self.pid, handle, size)
            .map_err(|e| u32::from_ne_bytes(e.error_code().to_ne_bytes()))
    }

    fn alloc_jit_sandbox(&self, size: u64) -> Result<u64, u32> {
        self.kernel
            .borrow_mut()
            .alloc_jit_sandbox(self.pid, size)
            .map_err(|e| u32::from_ne_bytes(e.error_code().to_ne_bytes()))
    }

    fn invalidate_jit_range(&self, start: u64, end: u64) {
        if let Some(invalidate) = self.invalidate_jit {
            invalidate(start, end);
        }
    }
}

/// `svcSendSyncRequest`.
pub const SVC_SEND_SYNC_REQUEST: u32 = 0x21;

/// `svcConnectToNamedPort`.
pub const SVC_CONNECT_TO_NAMED_PORT: u32 = 0x1F;

/// Maximum length of a named-port string (`KObjectName`), excluding the null.
const PORT_NAME_MAX: u64 = 11;

/// Service a guest `svcConnectToNamedPort`.
///
/// Reads the null-terminated port name the guest placed at `name_addr` and
/// resolves it to a session handle through the service host's port namespace.
/// Returns `Some(handle)` if the port exists (e.g. `"sm:"`), else `None` (an
/// unknown / malformed port name).
pub fn dispatch_connect_to_named_port<M: MemoryManager>(memory: &M, name_addr: u64) -> Option<u32> {
    let mut bytes = Vec::new();
    for i in 0..PORT_NAME_MAX {
        let byte = memory.read_u8(name_addr + i);
        if byte == 0 {
            break;
        }
        bytes.push(byte);
    }
    let name = core::str::from_utf8(&bytes).ok()?;
    ServerManager::connect_to_named_port(name)
}

/// Service a guest `svcSendSyncRequest`.
///
/// Reads the HIPC request from the guest's IPC buffer at `ipc_buffer_addr`,
/// routes it to the session `handle` via `server`, writes the HIPC reply back
/// into the buffer, and copies any receive-buffer output (e.g. `IStorage::Read`
/// bytes) into guest memory at the request's first receive-buffer address.
/// Returns the SVC result code (0 on success).
///
/// Any service event the reply hands back as a copy handle is registered in the
/// guest process (`pid`)'s kernel handle table via `kernel`, and its copy handle
/// in the reply is rewritten to that kernel handle -- so the guest can wait on it
/// through `svcWaitSynchronization` (the server's own handle space is not visible
/// to the kernel).
pub fn dispatch_send_sync_request<M: MemoryManager>(
    server: &mut ServerManager,
    kernel: &mut KernelContext,
    pid: u64,
    memory: &mut M,
    ipc_buffer_addr: u64,
    handle: u32,
) -> u32 {
    dispatch_send_sync_request_with_code_ranges(
        server,
        kernel,
        pid,
        memory,
        ipc_buffer_addr,
        handle,
        None,
        None,
    )
}

/// Outcome of a dispatched guest `svcSendSyncRequest`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SendSyncRequestOutcome {
    /// Horizon SVC result code (`0` on success, `0xF601` if unrouted).
    pub result: u32,
    /// Optional non-zero sleep duration (nanoseconds) requested by a blocking
    /// service command (`ProcessReply::defer_sleep_ns`).
    pub defer_sleep_ns: u64,
    /// Optional event the calling guest thread should park on off-core after
    /// writing the reply (`ProcessReply::defer_wait_event`).
    pub defer_wait_event: Option<ryujinx_horizon::sf::event::ServiceEvent>,
    /// `(address, bytes)` guest writes replacing the reply if that wait times
    /// out (`ProcessReply::defer_timeout`). Empty when the reply stands either
    /// way.
    pub defer_timeout_writes: Vec<(u64, Vec<u8>)>,
}

impl SendSyncRequestOutcome {
    /// A request no session could serve.
    const fn unrouted() -> Self {
        Self {
            result: 0xF601,
            defer_sleep_ns: 0,
            defer_wait_event: None,
            defer_timeout_writes: Vec::new(),
        }
    }
}

/// Lays a [`TimeoutReply`] out as guest writes: the packet over the IPC buffer
/// and its receive data over the request's first output buffer.
fn timeout_writes(
    timeout: Option<TimeoutReply>,
    ipc_buffer_addr: u64,
    out_buffer: Option<(u64, u64)>,
) -> Vec<(u64, Vec<u8>)> {
    let Some(mut timeout) = timeout else {
        return Vec::new();
    };
    let mut writes = vec![(ipc_buffer_addr, timeout.reply.to_vec())];
    if let Some((address, size)) = out_buffer {
        timeout
            .recv_data
            .truncate(usize::try_from(size).unwrap_or(usize::MAX));
        writes.push((address, timeout.recv_data));
    }
    writes
}

/// Variant of [`dispatch_send_sync_request`] that also updates
/// `dynamic_code_ranges` and invokes `invalidate_jit` when `ldr:ro` maps or
/// unmaps an NRO module so the JIT instruction reader and caches stay coherent.
#[allow(clippy::too_many_arguments, clippy::needless_pass_by_ref_mut)]
pub fn dispatch_send_sync_request_with_code_ranges<'a, M: MemoryManager>(
    server: &mut ServerManager,
    kernel: &mut KernelContext,
    pid: u64,
    memory: &mut M,
    ipc_buffer_addr: u64,
    handle: u32,
    dynamic_code_ranges: Option<&DynamicCodeRanges>,
    invalidate_jit: Option<&'a JitRangeInvalidator<'a>>,
) -> u32 {
    dispatch_send_sync_request_ex(
        server,
        kernel,
        pid,
        memory,
        ipc_buffer_addr,
        handle,
        dynamic_code_ranges,
        invalidate_jit,
    )
    .result
}

/// Extended variant of [`dispatch_send_sync_request_with_code_ranges`] that
/// returns both the SVC result code and any deferred sleep duration requested
/// by a blocking IPC service command (such as `bsd:u` `Poll`).
#[allow(clippy::too_many_arguments)]
pub fn dispatch_send_sync_request_ex<'a, M: MemoryManager>(
    server: &ServerManager,
    kernel: &mut KernelContext,
    pid: u64,
    memory: &mut M,
    ipc_buffer_addr: u64,
    handle: u32,
    dynamic_code_ranges: Option<&DynamicCodeRanges>,
    invalidate_jit: Option<&'a JitRangeInvalidator<'a>>,
) -> SendSyncRequestOutcome {
    let mut request = [0u8; IPC_BUFFER_SIZE];
    memory.read_bytes(ipc_buffer_addr, &mut request);

    // Resolve the request's input buffers from guest memory (their bytes live at
    // the descriptor addresses, not in the message buffer) so the service can read
    // its input buffer -- e.g. the binder `TransactParcel`'s input parcel, or an
    // `nvdrv` ioctl's argument struct. `in_buffer` mirrors C# `GetBufferType0x21`:
    // an auto-select buffer small enough to travel by pointer arrives as an `X`
    // (send-static) descriptor with a zero `A` placeholder, so a service that
    // looked only at the `A` descriptors would see an empty buffer.
    let send_data = ryujinx_horizon::sf::hipc::HipcMessage::parse(&request)
        .map(|m| {
            (0..m.in_buffer_count())
                .map(|i| {
                    let (address, size) = m.in_buffer(i).unwrap_or((0, 0));
                    let len = usize::try_from(size).unwrap_or(0);
                    let mut bytes = vec![0u8; len];
                    memory.read_bytes(address, &mut bytes);
                    bytes
                })
                .collect::<Vec<Vec<u8>>>()
        })
        .unwrap_or_default();

    // On success, write the reply back into the message buffer; otherwise a
    // generic "session closed"-style result. The service reads any guest memory
    // beyond its IPC buffers (e.g. `SubmitGpfifo`'s pushbuffers) through a
    // read-only view over this process's memory; the immutable borrow ends with
    // the call, freeing `memory` for the write-back below.
    let dispatched = {
        let bridge_memory = BridgeMemory {
            memory: RefCell::new(&mut *memory),
            kernel: RefCell::new(&mut *kernel),
            pid,
            dynamic_code_ranges,
            invalidate_jit,
        };
        server.process_with_send_buffers_shared(handle, &request, send_data, Some(&bridge_memory))
    };
    let Ok(out) = dispatched else {
        if ipc_trace_enabled() {
            let parsed = HipcMessage::parse(&request);
            let (obj, cmd) = parsed
                .as_ref()
                .map_or((None, 0xFFFF_FFFF), |m| cmif_in_command(&m.raw_data));
            let kind = parsed.as_ref().map_or(0, |m| m.kind);
            eprintln!(
                "[ipc] h={handle:#x} kind={kind} obj={obj:?} cmd={cmd:#x} -> UNROUTED (0xF601)"
            );
        }
        return SendSyncRequestOutcome::unrouted();
    };
    if ipc_trace_enabled() {
        if let Ok(m) = HipcMessage::parse(&out.reply) {
            if !m.move_handles.is_empty() || !m.copy_handles.is_empty() {
                let (obj, cmd) = HipcMessage::parse(&request)
                    .map_or((None, 0xFFFF_FFFF), |r| cmif_in_command(&r.raw_data));
                eprintln!(
                    "[ipc-handles] from h={handle:#x} obj={obj:?} cmd={cmd:#x}: move={:x?} copy={:x?}",
                    m.move_handles, m.copy_handles
                );
            }
        }
    }
    let mut reply_buffer = [0u8; IPC_BUFFER_SIZE];
    let reply = bridge_event_handles(
        server,
        kernel,
        pid,
        &request,
        out.reply.as_slice(),
        &mut reply_buffer,
    );
    memory.write_bytes(ipc_buffer_addr, &reply);
    ipc_trace(handle, &request, &reply);
    // Copy receive-buffer output into guest memory at the request's output-buffer
    // addresses (each truncated to its declared size): `recv_data` -> the first
    // output buffer, `inline_recv_data` -> the second (e.g. `nvdrv` `Ioctl3`'s
    // inline output). `out_buffer` mirrors C# `GetBufferType0x22`: an auto-select
    // output buffer small enough to travel by pointer arrives as a `C` recv-list
    // descriptor with a zero `B` placeholder, so writing only to the `B`
    // descriptors would drop the reply (the `nvdrv` GPU-characteristics bug).
    if !out.recv_data.is_empty() || !out.inline_recv_data.is_empty() {
        let parsed = ryujinx_horizon::sf::hipc::HipcMessage::parse(&request).ok();
        for (index, data) in [out.recv_data, out.inline_recv_data]
            .into_iter()
            .enumerate()
        {
            if data.is_empty() {
                continue;
            }
            let Some((address, size)) = parsed.as_ref().and_then(|m| m.out_buffer(index)) else {
                continue;
            };
            let limit = usize::try_from(size).unwrap_or(data.len());
            if ipc_trace_enabled() {
                use std::fmt::Write as _;
                let head = data.iter().take(16).fold(String::new(), |mut acc, b| {
                    let _ = write!(acc, "{b:02x}");
                    acc
                });
                eprintln!(
                    "[bridge-recv] out[{index}] -> {address:#x} limit={limit:#x} len={:#x} head={head}",
                    data.len()
                );
            }
            let write_len = data.len().min(limit);
            memory.write_bytes(address, &data[..write_len]);
        }
    }
    // Apply any absolute guest-memory writes the command produced beyond the HIPC
    // reply and receive buffers (e.g. `SubmitGpfifo` releasing the semaphore an
    // executed pushbuffer targets, at a GPU VA the service already translated to a
    // process address).
    for (address, bytes) in &out.guest_writes {
        memory.write_bytes(*address, bytes);
    }
    let out_buffer = out
        .defer_timeout
        .as_ref()
        .and_then(|_| HipcMessage::parse(&request).ok()?.out_buffer(0));
    SendSyncRequestOutcome {
        result: 0,
        defer_sleep_ns: out.defer_sleep_ns,
        defer_wait_event: out.defer_wait_event,
        defer_timeout_writes: timeout_writes(out.defer_timeout, ipc_buffer_addr, out_buffer),
    }
}

/// Lock-on-demand [`RequestMemory`] backed by lock-free [`ryujinx_cpu::GuestMemoryView`]
/// so `svcSendSyncRequest` runs `ServerManager` dispatch (audio DSP, `RomFS` I/O,
/// `nvdrv` pushbuffer prefetch, `vi` binder) without holding `KernelContext` or
/// `HostMappedAddressSpace` locks except during rare `ldr:ro` / `jit:u` / `am`
/// page-table calls (`server -> kernel` lock order).
struct ThreadedBridgeMemory<'a> {
    memory: &'a ryujinx_cpu::GuestMemoryView,
    kernel: &'a parking_lot::Mutex<KernelContext>,
    pid: u64,
    dynamic_code_ranges: Option<&'a DynamicCodeRanges>,
    invalidate_jit: Option<&'a JitRangeInvalidator<'a>>,
}

impl RequestMemory for ThreadedBridgeMemory<'_> {
    fn read(&self, address: u64, size: usize) -> Vec<u8> {
        self.memory.read_vec(address, size)
    }

    fn write(&self, address: u64, data: &[u8]) -> bool {
        self.memory.write(address, data);
        true
    }

    fn with_write_slice(
        &self,
        address: u64,
        len: usize,
        writer: &mut dyn FnMut(&mut [u8]) -> bool,
    ) -> Option<bool> {
        self.memory.with_write_slice(address, len, writer)
    }

    fn map_nro(
        &self,
        nro_addr: u64,
        nro_size: u64,
        bss_addr: u64,
        bss_size: u64,
    ) -> Result<u64, u32> {
        if nro_size == 0 || (nro_size & 0xFFF) != 0 || (bss_size & 0xFFF) != 0 {
            return Err(RO_INVALID_SIZE);
        }
        if (nro_addr & 0xFFF) != 0 || (bss_size != 0 && (bss_addr & 0xFFF) != 0) {
            return Err(RO_INVALID_ADDRESS);
        }
        let total_size = nro_size.checked_add(bss_size).ok_or(RO_INVALID_SIZE)?;

        let mut hdr = [0u8; 0x38];
        self.memory.read(nro_addr, &mut hdr);
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([hdr[off], hdr[off + 1], hdr[off + 2], hdr[off + 3]])
        };
        let (text_off, text_sz, ro_off, ro_sz, data_off, data_sz) = if read_u32(0x10) == NRO0_MAGIC
        {
            (
                u64::from(read_u32(0x20)),
                u64::from(read_u32(0x24)),
                u64::from(read_u32(0x28)),
                u64::from(read_u32(0x2C)),
                u64::from(read_u32(0x30)),
                u64::from(read_u32(0x34)),
            )
        } else {
            (0, nro_size, nro_size, 0, nro_size, 0)
        };

        let mut kernel = self.kernel.lock();
        let Some(proc) = kernel.process_mut(self.pid) else {
            return Ok(nro_addr);
        };
        let mapped_addr = proc
            .page_table
            .find_free_code_region(total_size, NRO_GUARD_SIZE)
            .ok_or(RO_INSUFFICIENT_ADDRESS_SPACE)?;

        proc.page_table
            .map_process_code_memory(mapped_addr, nro_addr, nro_size)
            .map_err(|e| u32::from_ne_bytes(e.error_code().to_ne_bytes()))?;

        if bss_size > 0 {
            if let Err(err) =
                proc.page_table
                    .map_process_code_memory(mapped_addr + nro_size, bss_addr, bss_size)
            {
                let _ = proc
                    .page_table
                    .unmap_process_code_memory(mapped_addr, nro_addr, nro_size);
                return Err(u32::from_ne_bytes(err.error_code().to_ne_bytes()));
            }
            let zeros = vec![0u8; usize::try_from(bss_size).unwrap_or(0)];
            self.memory.write(mapped_addr + nro_size, &zeros);
        }

        if text_sz > 0 {
            let _ = proc.page_table.set_process_memory_permission(
                mapped_addr + text_off,
                text_sz,
                KMemoryPermission::READ_AND_EXECUTE,
            );
        }
        if ro_sz > 0 {
            let _ = proc.page_table.set_process_memory_permission(
                mapped_addr + ro_off,
                ro_sz,
                KMemoryPermission::READ,
            );
        }
        let rw_size = data_sz.saturating_add(bss_size);
        if rw_size > 0 {
            let _ = proc.page_table.set_process_memory_permission(
                mapped_addr + data_off,
                rw_size,
                KMemoryPermission::READ_AND_WRITE,
            );
        }
        drop(kernel);

        if let Some(ranges) = self.dynamic_code_ranges {
            let exec_start = mapped_addr + text_off;
            let exec_end = exec_start.saturating_add(if text_sz > 0 { text_sz } else { nro_size });
            if let Ok(mut guard) = ranges.write() {
                guard.push((exec_start, exec_end));
            }
        }
        if let Some(invalidate) = self.invalidate_jit {
            invalidate(mapped_addr, mapped_addr.saturating_add(total_size));
        }

        Ok(mapped_addr)
    }

    fn unmap_nro(
        &self,
        mapped_addr: u64,
        nro_addr: u64,
        nro_size: u64,
        bss_addr: u64,
        bss_size: u64,
    ) -> Result<(), u32> {
        let end = mapped_addr.saturating_add(nro_size.saturating_add(bss_size));
        if let Some(ranges) = self.dynamic_code_ranges {
            if let Ok(mut guard) = ranges.write() {
                guard.retain(|&(s, _)| s < mapped_addr || s >= end);
            }
        }
        if let Some(invalidate) = self.invalidate_jit {
            invalidate(mapped_addr, end);
        }
        if let Some(proc) = self.kernel.lock().process_mut(self.pid) {
            if bss_size > 0 {
                let _ = proc.page_table.unmap_process_code_memory(
                    mapped_addr + nro_size,
                    bss_addr,
                    bss_size,
                );
            }
            if nro_size > 0 {
                let _ = proc
                    .page_table
                    .unmap_process_code_memory(mapped_addr, nro_addr, nro_size);
            }
        }
        Ok(())
    }

    fn resolve_transfer_memory(&self, handle: i32) -> Option<(u64, u64)> {
        self.kernel.lock().transfer_memory_region(self.pid, handle)
    }

    fn map_jit_code_memory(
        &self,
        handle: i32,
        size: u64,
        executable: bool,
    ) -> Result<(u64, u64), u32> {
        let (user_va, sys_va) = self
            .kernel
            .lock()
            .map_jit_code_memory(self.pid, handle, size, executable)
            .map_err(|e| u32::from_ne_bytes(e.error_code().to_ne_bytes()))?;
        if executable {
            let end = user_va.saturating_add(size);
            if let Some(ranges) = self.dynamic_code_ranges {
                if let Ok(mut guard) = ranges.write() {
                    guard.push((user_va, end));
                }
            }
            if let Some(invalidate) = self.invalidate_jit {
                invalidate(user_va, end);
            }
        }
        Ok((user_va, sys_va))
    }

    fn map_jit_transfer_memory(&self, handle: i32, size: u64) -> Result<u64, u32> {
        self.kernel
            .lock()
            .map_jit_transfer_memory(self.pid, handle, size)
            .map_err(|e| u32::from_ne_bytes(e.error_code().to_ne_bytes()))
    }

    fn alloc_jit_sandbox(&self, size: u64) -> Result<u64, u32> {
        self.kernel
            .lock()
            .alloc_jit_sandbox(self.pid, size)
            .map_err(|e| u32::from_ne_bytes(e.error_code().to_ne_bytes()))
    }

    fn invalidate_jit_range(&self, start: u64, end: u64) {
        if let Some(invalidate) = self.invalidate_jit {
            invalidate(start, end);
        }
    }
}

/// Most send buffers a host thread keeps for reuse.
const SEND_BUFFER_POOL_LEN: usize = 8;
/// Largest send buffer worth keeping; anything bigger is freed after its request.
const SEND_BUFFER_POOL_MAX_CAPACITY: usize = 64 * 1024;

/// Allocations a host thread carries over from one request to the next.
#[derive(Default)]
struct RequestPool {
    /// The last decoded request, kept for what its fields allocated.
    message: HipcMessage,
    /// Recycled send buffers retaining their initialized high-water lengths so
    /// steady-state reuse skips zero-filling before `GuestMemoryView::read`.
    send_buffers: Vec<Vec<u8>>,
}

thread_local! {
    static REQUEST_POOL: RefCell<RequestPool> = RefCell::default();
}

impl RequestPool {
    /// Returns a `len`-byte buffer recycled without zero-filling when an
    /// initialized buffer is available; callers must overwrite all `len` bytes
    /// before reading (as [`ryujinx_cpu::GuestMemoryView::read`] guarantees).
    fn take_send_buffer(&mut self, len: usize) -> Vec<u8> {
        if len == 0 || len > SEND_BUFFER_POOL_MAX_CAPACITY {
            return vec![0; len];
        }
        // Best-fit reuse: pick the smallest buffer with `len() >= len` so
        // steady-state IPCs do zero memset without shrinking larger buffers;
        // otherwise pick the buffer with the largest initialized length to
        // minimize tail zero-fill on growth.
        let best_fit = self
            .send_buffers
            .iter()
            .enumerate()
            .filter(|(_, b)| b.len() >= len)
            .min_by_key(|(_, b)| b.len())
            .map(|(i, _)| i);
        let chosen = best_fit.or_else(|| {
            self.send_buffers
                .iter()
                .enumerate()
                .max_by_key(|(_, b)| (b.len(), b.capacity()))
                .map(|(i, _)| i)
        });
        let mut buffer = chosen.map_or_else(Vec::new, |i| self.send_buffers.swap_remove(i));
        if len <= buffer.len() {
            buffer.truncate(len);
        } else {
            // `reserve_exact` takes additional elements beyond `buffer.len()`,
            // preventing `resize` from over-allocating past the pool cap.
            buffer.reserve_exact(len - buffer.len());
            buffer.resize(len, 0);
        }
        buffer
    }

    fn recycle_send_buffer(&mut self, buffer: Vec<u8>) {
        if (1..=SEND_BUFFER_POOL_MAX_CAPACITY).contains(&buffer.capacity())
            && self.send_buffers.len() < SEND_BUFFER_POOL_LEN
        {
            self.send_buffers.push(buffer);
        }
    }
}

/// A decoded request whose allocations come from the thread's [`RequestPool`]
/// and return to it on drop.
struct PooledRequest {
    message: HipcMessage,
}

impl PooledRequest {
    fn parse(packet: &[u8]) -> Result<Self, HipcError> {
        let mut request = Self {
            message: REQUEST_POOL.with_borrow_mut(|pool| std::mem::take(&mut pool.message)),
        };
        request.message.parse_in_place(packet)?;
        Ok(request)
    }

    /// Fills [`HipcMessage::send_data`] with the contents of the input buffers.
    fn read_send_data(&mut self, memory: &ryujinx_cpu::GuestMemoryView) {
        for i in 0..self.message.in_buffer_count() {
            let (address, size) = self.message.in_buffer(i).unwrap_or((0, 0));
            let len = usize::try_from(size).unwrap_or(0);
            let mut buffer = REQUEST_POOL.with_borrow_mut(|pool| pool.take_send_buffer(len));
            memory.read(address, &mut buffer);
            self.message.send_data.push(buffer);
        }
    }
}

impl Drop for PooledRequest {
    fn drop(&mut self) {
        let mut message = std::mem::take(&mut self.message);
        // Fails only while the thread is exiting, when there is nothing to keep.
        let _ = REQUEST_POOL.try_with(|pool| {
            let mut pool = pool.borrow_mut();
            for buffer in message.send_data.drain(..) {
                pool.recycle_send_buffer(buffer);
            }
            pool.message = message;
        });
    }
}

/// Encodes `message` into `buffer`, or on the heap in the case that it is larger
/// than the IPC buffer.
fn encode_message<'a>(
    message: &HipcMessage,
    buffer: &'a mut [u8; IPC_BUFFER_SIZE],
) -> Cow<'a, [u8]> {
    let len = message.encode_into(buffer);
    buffer
        .get(..len)
        .map_or_else(|| Cow::Owned(message.encode()), Cow::Borrowed)
}

/// Multi-core lock-decoupled `svcSendSyncRequest` dispatcher.
///
/// Executes service commands (`audren`, `fs`, `nvdrv`, `vi`, `hid`) over
/// lock-free [`ryujinx_cpu::GuestMemoryView`] with fine-grained per-service
/// locking (`ServerManager::process_message_shared`) and without holding
/// `kernel` or `space` locks (locking `kernel` briefly on demand only when an
/// IPC reply hands back event handles or invokes `ldr:ro` / `jit:u` / `am`
/// memory mapping). Guest IPC buffer reads and writes happen outside the
/// service lock.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_send_sync_request_threaded<'a>(
    server: &ServerManager,
    kernel: &parking_lot::Mutex<KernelContext>,
    pid: u64,
    memory: &ryujinx_cpu::GuestMemoryView,
    ipc_buffer_addr: u64,
    handle: u32,
    dynamic_code_ranges: Option<&DynamicCodeRanges>,
    invalidate_jit: Option<&'a JitRangeInvalidator<'a>>,
) -> SendSyncRequestOutcome {
    let mut request = [0u8; IPC_BUFFER_SIZE];
    memory.read(ipc_buffer_addr, &mut request);

    let Ok(mut pooled) = PooledRequest::parse(&request) else {
        if ipc_trace_enabled() {
            eprintln!("[ipc] h={handle:#x} -> MALFORMED (0xF601)");
        }
        return SendSyncRequestOutcome::unrouted();
    };
    pooled.read_send_data(memory);
    let message = &mut pooled.message;
    // Dispatching a domain request strips its domain header, so decode the
    // command for the trace beforehand.
    let traced_command = ipc_trace_enabled().then(|| cmif_in_command(&message.raw_data));

    let dispatched = {
        let bridge_memory = ThreadedBridgeMemory {
            memory,
            kernel,
            pid,
            dynamic_code_ranges,
            invalidate_jit,
        };
        server.process_message_shared(handle, message, Some(&bridge_memory))
    };
    let Ok(out) = dispatched else {
        if let Some((obj, cmd)) = traced_command {
            let kind = message.kind;
            eprintln!(
                "[ipc] h={handle:#x} kind={kind} obj={obj:?} cmd={cmd:#x} -> UNROUTED (0xF601)"
            );
        }
        return SendSyncRequestOutcome::unrouted();
    };

    // Only replies carrying handles need decoding: resolve service events
    // outside `kernel.lock()`, then lock `kernel` solely to register them.
    let mut reply_buffer = [0u8; IPC_BUFFER_SIZE];
    let mut rewritten_reply: Option<Cow<'_, [u8]>> = None;
    if HipcMessage::packet_has_handles(&out.reply) {
        if let Ok(mut m) = HipcMessage::parse(&out.reply) {
            if let Some((obj, cmd)) = traced_command {
                eprintln!(
                    "[ipc-handles] from h={handle:#x} obj={obj:?} cmd={cmd:#x}: move={:x?} copy={:x?}",
                    m.move_handles, m.copy_handles
                );
            }
            let copy_len = m.copy_handles.len();
            let resolved: Vec<(usize, _)> = m
                .copy_handles
                .iter()
                .chain(m.move_handles.iter())
                .enumerate()
                .filter_map(|(idx, &h)| server.event_readable(h).map(|ev| (idx, ev)))
                .collect();
            if !resolved.is_empty() {
                let mut bridged = Vec::with_capacity(resolved.len());
                {
                    let mut kernel_guard = kernel.lock();
                    for (idx, readable) in resolved {
                        let slot = if idx < copy_len {
                            &mut m.copy_handles[idx]
                        } else {
                            &mut m.move_handles[idx - copy_len]
                        };
                        let sig = readable.lock().is_ok_and(|e| e.is_signaled());
                        if let Ok(kernel_handle) =
                            kernel_guard.register_service_event(pid, readable)
                        {
                            if let Some((obj, cmd)) = traced_command {
                                eprintln!(
                                    "[bridge] event from obj={obj:?} cmd={cmd:#x}: handle {:#x} -> kernel handle {kernel_handle:#x} signaled={sig}",
                                    *slot
                                );
                            }
                            bridged.push(*slot);
                            *slot = u32::from_ne_bytes(kernel_handle.to_ne_bytes());
                        }
                    }
                }
                if !bridged.is_empty() {
                    rewritten_reply = Some(encode_message(&m, &mut reply_buffer));
                }
                for handle in bridged {
                    drop(server.take_event_or_memory(handle));
                }
            }
        }
    }
    let reply_slice: &[u8] = rewritten_reply.as_deref().unwrap_or(out.reply.as_slice());
    memory.write(ipc_buffer_addr, reply_slice);
    ipc_trace(handle, &request, reply_slice);

    if !out.recv_data.is_empty() || !out.inline_recv_data.is_empty() {
        for (index, data) in [out.recv_data, out.inline_recv_data]
            .into_iter()
            .enumerate()
        {
            if data.is_empty() {
                continue;
            }
            let Some((address, size)) = message.out_buffer(index) else {
                continue;
            };
            let limit = usize::try_from(size).unwrap_or(data.len());
            if ipc_trace_enabled() {
                use std::fmt::Write as _;
                let head = data.iter().take(16).fold(String::new(), |mut acc, b| {
                    let _ = write!(acc, "{b:02x}");
                    acc
                });
                eprintln!(
                    "[bridge-recv] out[{index}] -> {address:#x} limit={limit:#x} len={:#x} head={head}",
                    data.len()
                );
            }
            let write_len = data.len().min(limit);
            memory.write(address, &data[..write_len]);
        }
    }
    for (address, bytes) in &out.guest_writes {
        memory.write(*address, bytes);
    }
    SendSyncRequestOutcome {
        result: 0,
        defer_sleep_ns: out.defer_sleep_ns,
        defer_wait_event: out.defer_wait_event,
        defer_timeout_writes: timeout_writes(
            out.defer_timeout,
            ipc_buffer_addr,
            message.out_buffer(0),
        ),
    }
}

/// Rewrite any service-event copy handle in a HIPC `reply` to a kernel handle.
///
/// A service hands events back as copy handles allocated in the service host's
/// own handle space, which `svcWaitSynchronization` (a kernel SVC) cannot
/// resolve. For each copy handle that names a service event, register the event's
/// shared readable half in the guest process (`pid`)'s kernel handle table and
/// replace the copy handle with that kernel handle, encoding the result into
/// `buffer`. The guest never learns the service host's handle, so the host
/// forgets it. Returns the original bytes unchanged when the reply carries no such
/// handle (the common case) or cannot be parsed.
fn bridge_event_handles<'a>(
    server: &ServerManager,
    kernel: &mut KernelContext,
    pid: u64,
    request: &[u8],
    reply: &'a [u8],
    buffer: &'a mut [u8; IPC_BUFFER_SIZE],
) -> Cow<'a, [u8]> {
    let Ok(mut message) = HipcMessage::parse(reply) else {
        return Cow::Borrowed(reply);
    };
    let (obj, cmd) =
        HipcMessage::parse(request).map_or((None, 0xFFFF_FFFF), |m| cmif_in_command(&m.raw_data));
    let mut rewrote = false;
    for handle in message
        .copy_handles
        .iter_mut()
        .chain(message.move_handles.iter_mut())
    {
        let Some(readable) = server.event_readable(*handle) else {
            continue;
        };
        let sig = readable.lock().is_ok_and(|e| e.is_signaled());
        if let Ok(kernel_handle) = kernel.register_service_event(pid, readable) {
            if ipc_trace_enabled() {
                eprintln!(
                    "[bridge] event from obj={obj:?} cmd={cmd:#x}: handle {:#x} -> kernel handle {kernel_handle:#x} signaled={sig}",
                    *handle
                );
            }
            drop(server.take_event_or_memory(*handle));
            *handle = u32::from_ne_bytes(kernel_handle.to_ne_bytes());
            rewrote = true;
        }
    }
    if rewrote {
        encode_message(&message, buffer)
    } else {
        Cow::Borrowed(reply)
    }
}

fn ipc_trace_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_IPC_TRACE").is_some())
}

/// Env-gated (`RYUJINX_IPC_TRACE`) trace of one `svcSendSyncRequest`: the session
/// handle, the HIPC message type, the CMIF command id (from the request), and the
/// CMIF result (from the reply). A bring-up aid for following which service a stuck
/// boot is calling and what it returns; off (zero cost) by default.
fn ipc_trace(handle: u32, request: &[u8], reply: &[u8]) {
    use ryujinx_horizon::sf::hipc::HipcMessage;
    if !ipc_trace_enabled() {
        return;
    }
    let (kind, object, cmd) = HipcMessage::parse(request).map_or((0, None, 0xFFFF_FFFF), |m| {
        if m.kind >= 16 {
            (m.kind, None, u32::from(m.kind - 16))
        } else {
            let (object, cmd) = cmif_in_command(&m.raw_data);
            (m.kind, object, cmd)
        }
    });
    let reply_msg = HipcMessage::parse(reply).ok();
    let result = reply_msg.as_ref().map_or(0xFFFF_FFFF, |m| {
        if kind >= 16 && m.kind == 0 {
            m.raw_data.get(0..4).map_or(0xFFFF_FFFF, |b| {
                u32::from_le_bytes([b[0], b[1], b[2], b[3]])
            })
        } else {
            cmif_out_result(&m.raw_data)
        }
    });
    // Surface the reply's moved/copied handles -- a moved session handle of 0 (or a
    // command that should move an object but moves none) is how the guest ends up
    // with a null session it then aborts on.
    let handles = reply_msg.as_ref().map_or_else(String::new, |m| {
        if m.move_handles.is_empty() && m.copy_handles.is_empty() {
            String::new()
        } else {
            format!(" move={:#x?} copy={:#x?}", m.move_handles, m.copy_handles)
        }
    });
    match object {
        Some(obj) => eprintln!(
            "[ipc] h={handle:#x} type={kind} obj={obj} cmd={cmd:#x} -> result={result:#x}{handles}"
        ),
        None => {
            eprintln!(
                "[ipc] h={handle:#x} type={kind} cmd={cmd:#x} -> result={result:#x}{handles}"
            );
        }
    }
}

/// The CMIF command id from a request's data section, transparently handling the
/// **domain** form: a domain `SendMessage` prefixes the CMIF header with a 16-byte
/// `CmifDomainInHeader` (`[0]`=type, `[1]`=in-object count, `[2..4]`=data size,
/// `[4..8]`=object id). Returns the domain object id (if domain-form) and the
/// command id, or `(None, 0xFFFF_FFFF)` if neither offset holds a CMIF header.
pub(crate) fn cmif_in_command(raw: &[u8]) -> (Option<i32>, u32) {
    use ryujinx_horizon::sf::cmif::CmifInHeader;
    if let Ok(h) = CmifInHeader::parse(raw) {
        return (None, h.command_id);
    }
    if raw.len() >= 16 {
        if let Ok(h) = CmifInHeader::parse(&raw[16..]) {
            let object_id = i32::from_le_bytes(raw[4..8].try_into().unwrap_or([0; 4]));
            return (Some(object_id), h.command_id);
        }
    }
    (None, 0xFFFF_FFFF)
}

/// The CMIF result from a reply's data section, transparently handling the domain
/// form (a 16-byte `CmifDomainOutHeader` precedes the `SFCO` header).
fn cmif_out_result(raw: &[u8]) -> u32 {
    use ryujinx_horizon::sf::cmif::CmifOutHeader;
    if let Ok(h) = CmifOutHeader::parse(raw) {
        return h.result;
    }
    if raw.len() >= 16 {
        if let Ok(h) = CmifOutHeader::parse(&raw[16..]) {
            return h.result;
        }
    }
    0xFFFF_FFFF
}

#[cfg(test)]
mod tests {
    use super::{
        IPC_BUFFER_SIZE, PooledRequest, REQUEST_POOL, RequestPool, SEND_BUFFER_POOL_LEN,
        SEND_BUFFER_POOL_MAX_CAPACITY, SVC_SEND_SYNC_REQUEST, dispatch_send_sync_request,
        dispatch_send_sync_request_threaded, encode_message,
    };
    use armeilleure::instructions::{clear_supervisor_call_handler, set_supervisor_call_handler};
    use armeilleure::memory::MemoryManager;
    use armeilleure::state::NativeContext;
    use armeilleure::translation::Translator;
    use ryujinx_cpu::HostMappedAddressSpace;
    use ryujinx_horizon::sf::cmif::{self, CmifOutHeader};
    use ryujinx_horizon::sf::event::ServiceEvent;
    use ryujinx_horizon::sf::hipc::{HipcBufferDescriptor, HipcMessage};
    use ryujinx_horizon::sf::server::{FnService, SM_HANDLE, ServerManager, service_name};
    use ryujinx_horizon::sf::service::{IpcService, ServiceContext, ServiceReply};
    use ryujinx_kernel::kernel::KernelContext;
    use ryujinx_kernel::memory::KMemoryPermission;
    use ryujinx_kernel::process::KProcessCapabilities;

    /// Echo service: command 1 returns its `u32` input + 100.
    fn echo(ctx: &ServiceContext) -> ServiceReply {
        if ctx.command_id == 1 {
            let x = u32::from_le_bytes(ctx.input[0..4].try_into().unwrap());
            ServiceReply::ok((x + 100).to_le_bytes().to_vec())
        } else {
            ServiceReply::err(0xF601)
        }
    }

    fn hipc_request(command_id: u32, args: &[u8]) -> Vec<u8> {
        HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(command_id, args),
            ..HipcMessage::default()
        }
        .encode()
    }

    /// Encodes a request with one `A` buffer per `(address, size)`.
    fn request_with_send_buffers(buffers: &[(u64, u64)]) -> Vec<u8> {
        HipcMessage {
            kind: 4,
            send_buffers: buffers
                .iter()
                .map(|&(address, size)| HipcBufferDescriptor {
                    address,
                    size,
                    mode: 0,
                })
                .collect(),
            raw_data: cmif::build_request(1, &[]),
            ..HipcMessage::default()
        }
        .encode()
    }

    #[test]
    fn tls_send_data_pool_reuses_buffers_and_caps_oversized_allocations() {
        // Tests may share a thread, so start from an empty pool.
        REQUEST_POOL.set(RequestPool::default());
        let pooled_capacities = || {
            REQUEST_POOL.with_borrow(|pool| {
                assert!(
                    pool.send_buffers
                        .iter()
                        .all(|b| (1..=SEND_BUFFER_POOL_MAX_CAPACITY).contains(&b.capacity()))
                );
                pool.send_buffers
                    .iter()
                    .map(Vec::capacity)
                    .collect::<Vec<_>>()
            })
        };

        let mut space = HostMappedAddressSpace::new(64);
        let base = space.guest_base();
        space
            .map_heap(base, 32, KMemoryPermission::READ_AND_WRITE)
            .expect("map heap");
        let memory = space.memory_view();
        let (ipc_buffer, data) = (base, base + 0x1000);
        memory.write(data, &[0xAB; 0x200]);
        let unmapped = 0x1000;
        assert!(!memory.is_mapped(unmapped));

        let first = {
            let mut request =
                PooledRequest::parse(&request_with_send_buffers(&[(data, 0x200)])).expect("parse");
            request.read_send_data(&memory);
            assert_eq!(request.message.send_data, [vec![0xAB; 0x200]]);
            request.message.send_data[0].as_ptr()
        };
        assert_eq!(pooled_capacities(), [0x200]);

        // The next request gets the same buffer, without the old contents.
        {
            let mut request =
                PooledRequest::parse(&request_with_send_buffers(&[(unmapped, 0x100)]))
                    .expect("parse");
            request.read_send_data(&memory);
            assert_eq!(request.message.send_data, [vec![0; 0x100]]);
            assert_eq!(request.message.send_data[0].as_ptr(), first);
        }

        // Buffers over the limit are served but not kept, and neither are empty ones.
        let limit = SEND_BUFFER_POOL_MAX_CAPACITY;
        {
            let mut request = PooledRequest::parse(&request_with_send_buffers(&[
                (data, limit as u64 + 1),
                (0, 0),
                (data, limit as u64),
            ]))
            .expect("parse");
            request.read_send_data(&memory);
            let lengths: Vec<_> = request.message.send_data.iter().map(Vec::len).collect();
            assert_eq!(lengths, [limit + 1, 0, limit]);
            assert_eq!(request.message.send_data[0][..0x200], [0xAB; 0x200]);
        }
        assert_eq!(pooled_capacities(), [limit]);

        // A request dispatched to nowhere returns early and still recycles, up to
        // the most buffers a thread keeps.
        let packet = request_with_send_buffers(&[(data, 0x10); SEND_BUFFER_POOL_LEN + 3]);
        assert!(packet.len() <= IPC_BUFFER_SIZE);
        memory.write(ipc_buffer, &packet);
        let outcome = dispatch_send_sync_request_threaded(
            &ServerManager::new(),
            &parking_lot::Mutex::new(ryujinx_kernel::kernel::KernelContext::new(1)),
            0,
            &memory,
            ipc_buffer,
            0xDEAD,
            None,
            None,
        );
        assert_eq!(outcome.result, 0xF601);
        assert_eq!(pooled_capacities().len(), SEND_BUFFER_POOL_LEN);

        // So does a packet that fails to decode.
        assert!(PooledRequest::parse(&packet[..32]).is_err());
        assert_eq!(pooled_capacities().len(), SEND_BUFFER_POOL_LEN);
    }

    #[test]
    fn request_pool_reuses_buffers_without_zero_fill_and_best_fit() {
        let mut pool = RequestPool::default();
        pool.recycle_send_buffer(vec![0x5Au8; 0x100]);
        pool.recycle_send_buffer(vec![0xA5u8; 0x1000]);

        // Best-fit picks the 0x100 buffer for a 0x80 request without zero-fill,
        // leaving the 0x1000 buffer intact for the larger request.
        let small = pool.take_send_buffer(0x80);
        assert_eq!(small.len(), 0x80);
        assert!(small.iter().all(|&b| b == 0x5A), "reused without zero-fill");

        let large = pool.take_send_buffer(0x1000);
        assert_eq!(large.len(), 0x1000);
        assert!(
            large.iter().all(|&b| b == 0xA5),
            "best-fit preserved large buffer without zero-fill"
        );
    }

    #[test]
    fn encode_message_uses_the_buffer_unless_the_packet_outgrows_it() {
        let mut message = HipcMessage {
            raw_data: vec![5; IPC_BUFFER_SIZE - 8],
            ..HipcMessage::default()
        };
        let mut buffer = [0xFF; IPC_BUFFER_SIZE];
        let encoded = encode_message(&message, &mut buffer);
        assert!(matches!(encoded, std::borrow::Cow::Borrowed(_)));
        assert_eq!(*encoded, message.encode());

        message.raw_data.push(5);
        let encoded = encode_message(&message, &mut buffer);
        assert_eq!(*encoded, message.encode());
        assert!(encoded.len() > IPC_BUFFER_SIZE);
    }

    /// The guest gets a kernel handle to each event it asks for, and the service
    /// host keeps no entry for the handle that one replaced.
    #[test]
    fn bridged_events_do_not_accumulate_in_the_server() {
        const REQUESTS: u32 = 1000;

        struct EventVendor;
        impl IpcService for EventVendor {
            fn dispatch(&mut self, _ctx: &ServiceContext) -> ServiceReply {
                ServiceReply::ok(vec![])
            }
            fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
                vec![ServiceEvent::new()]
            }
        }

        let mut space = HostMappedAddressSpace::new(8);
        let ipc_buffer = space.guest_base();
        space
            .map_heap(ipc_buffer, 1, KMemoryPermission::READ_AND_WRITE)
            .expect("map ipc page");
        let view = space.memory_view();

        let mut server = ServerManager::new();
        server.register_service("evt", Box::new(EventVendor));
        let get = hipc_request(1, &service_name("evt").to_le_bytes());
        let sm_reply = server.process(SM_HANDLE, &get).expect("sm");
        let session = HipcMessage::parse(&sm_reply).unwrap().move_handles[0];

        let mut kernel = KernelContext::new(1);
        let pid = kernel
            .create_process(1, "title", KProcessCapabilities::default())
            .expect("process");
        let kernel = parking_lot::Mutex::new(kernel);
        let request = hipc_request(1, &[]);
        for round in 0..REQUESTS {
            space.write_bytes(ipc_buffer, &request);
            let result = if round % 2 == 0 {
                let kernel = &mut kernel.lock();
                dispatch_send_sync_request(
                    &mut server,
                    kernel,
                    pid,
                    &mut space,
                    ipc_buffer,
                    session,
                )
            } else {
                dispatch_send_sync_request_threaded(
                    &server, &kernel, pid, &view, ipc_buffer, session, None, None,
                )
                .result
            };
            assert_eq!(result, 0);

            let mut reply = [0u8; IPC_BUFFER_SIZE];
            space.read_bytes(ipc_buffer, &mut reply);
            let handle = HipcMessage::parse(&reply).unwrap().copy_handles[0];
            let handle = i32::from_ne_bytes(handle.to_ne_bytes());
            assert!(kernel.lock().close_handle(pid, handle));
        }
        // The server hands out its handles in ascending order.
        assert!((0..4 * REQUESTS).all(|handle| server.event_readable(handle).is_none()));
    }

    /// The M6<->M7 seam: a JIT'd guest executes `svcSendSyncRequest`; the handler
    /// reads the request from guest memory, routes it through `sm` + the echo
    /// service, and writes the reply back -- all observed in guest memory.
    #[test]
    #[allow(unsafe_code)] // JIT execution + the synchronous SVC handler.
    fn jit_guest_send_sync_request_invokes_service() {
        const CODE_ADDR: u64 = 0x9000_0000;
        // SVC #0x21 ; RET   (0xD400_0001 | (0x21 << 5) = 0xD400_0421)
        const CODE: [u32; 2] = [0xD400_0421, 0xD65F_03C0];

        // Guest address space; the IPC buffer lives at the heap base.
        let mut space = HostMappedAddressSpace::new(8);
        let ipc_buffer = space.guest_base();
        space
            .map_heap(ipc_buffer, 1, KMemoryPermission::READ_AND_WRITE)
            .expect("map ipc page");

        // Host registers the echo service and resolves its handle through sm.
        let mut server = ServerManager::new();
        server.register_service("echo", Box::new(FnService(echo)));
        let get = hipc_request(1, &service_name("echo").to_le_bytes());
        let sm_reply = server.process(SM_HANDLE, &get).expect("sm");
        let echo_handle = HipcMessage::parse(&sm_reply).unwrap().move_handles[0];

        // The guest's IPC stub would marshal this; we write the request directly
        // into the guest IPC buffer (echo, command 1, input = 7).
        let request = hipc_request(1, &7u32.to_le_bytes());
        for (i, &b) in request.iter().enumerate() {
            space.write_u8(ipc_buffer + i as u64, b);
        }

        let ctx = NativeContext::new();
        ctx.set_memory_base(space.native_memory_base());
        ctx.set_x(0, u64::from(echo_handle)); // session handle for SendSyncRequest
        ctx.set_x(30, 0);

        let server_ptr: *mut ServerManager = &raw mut server;
        let space_ptr: *mut HostMappedAddressSpace = &raw mut space;
        let ctx_ptr: *const NativeContext = &raw const ctx;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        set_supervisor_call_handler(Box::new(move |_addr, imm| {
            if imm as u32 == SVC_SEND_SYNC_REQUEST {
                // SAFETY: server/space/ctx outlive this synchronous call.
                let server = unsafe { &mut *server_ptr };
                let space = unsafe { &mut *space_ptr };
                let ctx = unsafe { &*ctx_ptr };
                let handle = ctx.get_x(0) as u32;
                // The echo service vends no events, so the kernel bridge is inert
                // here; a fresh context with no process is sufficient.
                let mut kernel = ryujinx_kernel::kernel::KernelContext::new(1);
                let result =
                    dispatch_send_sync_request(server, &mut kernel, 0, space, ipc_buffer, handle);
                ctx.set_x(0, u64::from(result));
            }
        }));

        let translator = Translator::new();
        let func = translator
            .translate(CODE_ADDR, true, |a: u64| {
                usize::try_from(a.checked_sub(CODE_ADDR)? / 4)
                    .ok()
                    .and_then(|i| CODE.get(i).copied())
            })
            .expect("translate");
        // SAFETY: matching guest ABI; ctx/space/server live for the call.
        unsafe { func.execute(ctx.base_ptr()) };
        clear_supervisor_call_handler();

        assert_eq!(ctx.get_x(0), 0, "svcSendSyncRequest returned success");

        // Read the reply the service wrote back into the guest IPC buffer.
        let mut reply = vec![0u8; IPC_BUFFER_SIZE];
        for (i, byte) in reply.iter_mut().enumerate() {
            *byte = space.read_u8(ipc_buffer + i as u64);
        }
        let msg = HipcMessage::parse(&reply).unwrap();
        assert_eq!(CmifOutHeader::parse(&msg.raw_data).unwrap().result, 0);
        let value = u32::from_le_bytes(msg.raw_data[16..20].try_into().unwrap());
        assert_eq!(
            value, 107,
            "echo(7) = 107 via guest svcSendSyncRequest -> sm -> service"
        );
    }
}
