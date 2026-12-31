// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `IpcService` trait and the HIPC request -> command-dispatch -> reply glue.
//!
//! A host-side HLE service implements [`IpcService::dispatch`], keyed by CMIF
//! command id. [`process_request`] drives the full path: decode the HIPC packet
//! and its CMIF in-header, invoke the service, then marshal the CMIF response
//! into a HIPC reply packet. Mirrors C# `Ryujinx.Horizon.Sf` `IServiceObject`
//! dispatch.

use core::fmt;
use std::sync::Arc;

use super::cmif::{self, CmifInHeader, CmifOutHeader};
use super::hipc::{HIPC_PACKET_SIZE, HipcError, HipcMessage, HipcStaticDescriptor, InlineVec};

/// Encoded HIPC reply packet stored inline up to [`HIPC_PACKET_SIZE`] (256
/// bytes, the Switch TLS IPC buffer size), spilling to the heap only for
/// oversized synthetic packets.
pub type ReplyPacket = InlineVec<u8, HIPC_PACKET_SIZE>;

/// Compact inline byte storage for small CMIF/TIPC reply outputs (`<= 64`
/// bytes), avoiding per-reply heap allocations on hot IPC paths.
#[derive(Clone, Copy)]
pub struct InlineOutput {
    bytes: [u8; Self::CAP],
    len: u8,
}

impl InlineOutput {
    /// Maximum number of output bytes stored inline without heap allocation.
    pub const CAP: usize = 64;

    /// Creates an empty inline output buffer.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bytes: [0u8; Self::CAP],
            len: 0,
        }
    }

    /// Copies `src` into inline storage, returning `None` if `src.len() > Self::CAP`.
    #[must_use]
    pub fn from_slice(src: &[u8]) -> Option<Self> {
        if src.len() > Self::CAP {
            return None;
        }
        let mut out = Self::new();
        out.bytes[..src.len()].copy_from_slice(src);
        out.len = u8::try_from(src.len()).unwrap_or(0);
        Some(out)
    }

    /// Returns the stored output bytes as a slice.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes[..usize::from(self.len)]
    }

    /// Returns `true` when no inline bytes are stored.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the number of stored bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        usize::from(self.len)
    }
}

impl Default for InlineOutput {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for InlineOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_slice().fmt(f)
    }
}

impl PartialEq for InlineOutput {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for InlineOutput {}

/// The decoded request handed to a service command handler.
pub struct ServiceContext<'a> {
    /// CMIF command id being invoked.
    pub command_id: u32,
    /// CMIF input arguments (the raw data after the 16-byte in-header).
    pub input: &'a [u8],
    /// The full HIPC request (for buffer descriptors and incoming handles).
    pub request: &'a HipcMessage,
}

/// Request-scoped read access to the calling guest process's memory.
///
/// The CPU<->service bridge provides this over the process's `MemoryManager` for
/// the duration of one request, so a service whose command references guest
/// memory beyond its declared IPC buffers -- e.g. `nvdrv` `SubmitGpfifo`, which
/// must follow each GPFIFO entry to its pushbuffer at a GPU virtual address --
/// can read it. Writes flow back the other way via [`ServiceReply::guest_writes`]
/// (the bridge holds the writable `&mut` memory and applies them after dispatch),
/// so this reader is read-only and needs neither `&mut` nor `Send`/`Sync`.
pub trait RequestMemory {
    /// Read `size` bytes at guest `address` (absent bytes read as 0).
    fn read(&self, address: u64, size: usize) -> Vec<u8>;

    /// Write `data` directly into guest memory at `address` (returns `true` if
    /// supported and written, or `false` if the caller must fall back to
    /// [`ServiceReply::recv_data`] / [`ServiceReply::guest_writes`]).
    fn write(&self, _address: u64, _data: &[u8]) -> bool {
        false
    }

    /// Invoke `writer` with a direct mutable slice over guest memory
    /// `[address, address + len)` when the target range is mapped, contiguous
    /// in host memory, and currently writable without bypassing write-tracking
    /// (zero `RO`/`NONE` tracked pages).
    ///
    /// Returns `Some(true)` if `writer` succeeded in place, `Some(false)` if
    /// `writer` ran and returned `false`, or `None` if direct in-place access
    /// is unsupported or unsafe for `[address, address + len)` (in which case
    /// the caller must fall back to a scratch buffer + [`write`](Self::write)).
    fn with_write_slice(
        &self,
        _address: u64,
        _len: usize,
        _writer: &mut dyn FnMut(&mut [u8]) -> bool,
    ) -> Option<bool> {
        None
    }

    /// Resolve a guest `KTransferMemory` handle (`CopyHandle`) in the calling
    /// process to its `(guest_va, byte_size)` backing region, returning `None`
    /// if the handle does not reference a valid transfer memory.
    fn resolve_transfer_memory(&self, _handle: i32) -> Option<(u64, u64)> {
        None
    }

    /// Map a guest NRO image (`nro_addr..nro_addr+nro_size`) and optional
    /// contiguous BSS (`bss_addr..bss_addr+bss_size`) into executable process
    /// code memory, returning the mapped base VA (`ldr:ro` `LoadNro`).
    ///
    /// # Errors
    ///
    /// Returns a Horizon result code if mapping fails.
    fn map_nro(
        &self,
        nro_addr: u64,
        _nro_size: u64,
        _bss_addr: u64,
        _bss_size: u64,
    ) -> Result<u64, u32> {
        Ok(nro_addr)
    }

    /// Unmap a previously mapped NRO image (`ldr:ro` `UnloadNro`).
    ///
    /// # Errors
    ///
    /// Returns a Horizon result code if unmapping fails.
    fn unmap_nro(
        &self,
        _mapped_addr: u64,
        _nro_addr: u64,
        _nro_size: u64,
        _bss_addr: u64,
        _bss_size: u64,
    ) -> Result<(), u32> {
        Ok(())
    }

    /// Map a guest `KCodeMemory` handle for `jit:u` (`CreateJitEnvironment`),
    /// returning `(user_va, sys_rw_va)`.
    ///
    /// # Errors
    ///
    /// Returns a Horizon result code if mapping fails.
    fn map_jit_code_memory(
        &self,
        _handle: i32,
        _size: u64,
        _executable: bool,
    ) -> Result<(u64, u64), u32> {
        Err(0xD201)
    }

    /// Map a guest `KTransferMemory` handle as `RW` for `jit:u` (`LoadPlugin`),
    /// returning the mapped `sys_va`.
    ///
    /// # Errors
    ///
    /// Returns a Horizon result code if mapping fails.
    fn map_jit_transfer_memory(&self, _handle: i32, _size: u64) -> Result<u64, u32> {
        Err(0xD201)
    }

    /// Allocate `size` bytes of `RW` guest-backed memory for a `jit:u` plugin
    /// sandbox (NRO image, helpers, stack, scratch heap), returning its base VA.
    ///
    /// # Errors
    ///
    /// Returns a Horizon result code if allocation or mapping fails.
    fn alloc_jit_sandbox(&self, _size: u64) -> Result<u64, u32> {
        Err(0xD201)
    }

    /// Invalidate the host JIT cache over `[start, end)` after `jit:u` generates
    /// new guest executable code.
    fn invalidate_jit_range(&self, _start: u64, _end: u64) {}
}

/// A service command's result: a `Result` code plus CMIF output and any
/// transferred handles.
#[derive(Debug, Clone, Default)]
pub struct ServiceReply {
    /// Result code (0 = success).
    pub result: u32,
    /// Heap-backed CMIF output arguments (placed after the out-header).
    ///
    /// Small hot-path outputs (`<= 64` bytes) may instead live in
    /// [`inline_output`](Self::inline_output) via [`ServiceReply::ok_inline`],
    /// [`ServiceReply::ok_u32`], or [`ServiceReply::ok_u64`]. Use
    /// [`output_bytes`](Self::output_bytes) to read the effective payload.
    pub output: Vec<u8>,
    /// Zero-allocation inline CMIF/TIPC output payload (`<= 64` bytes), read
    /// when [`output`](Self::output) is empty.
    pub inline_output: InlineOutput,
    /// Handles copied (borrowed) to the caller.
    pub copy_handles: Vec<u32>,
    /// Handles moved (transferred) to the caller.
    pub move_handles: Vec<u32>,
    /// Bytes to copy into the caller's first receive buffer (a `B`/type-0x46 out
    /// buffer in guest memory), e.g. `IStorage::Read` output. Not part of the
    /// HIPC reply packet; the CPU<->service bridge writes it into guest memory at
    /// the request's receive-buffer address, truncated to that buffer's size.
    pub recv_data: Vec<u8>,
    /// Bytes for the caller's *second* receive buffer, e.g. the `nvdrv` `Ioctl3`
    /// inline output buffer (`GetCharacteristics`). Written by the bridge to the
    /// request's second receive-buffer address, truncated to its size.
    pub inline_recv_data: Vec<u8>,
    /// Absolute guest-memory writes the command produced beyond the HIPC reply and
    /// receive buffers (e.g. `nvdrv` `SubmitGpfifo` releasing a semaphore the
    /// executed pushbuffer targets). Each `(address, bytes)` is applied by the
    /// CPU<->service bridge -- which holds the writable process memory -- after
    /// dispatch. Empty for the common case.
    pub guest_writes: Vec<(u64, Vec<u8>)>,
    /// Optional non-zero sleep duration (in nanoseconds) to apply to the calling
    /// guest thread in the kernel scheduler after writing the reply, releasing its
    /// virtual core without holding global IPC/kernel locks (used by blocking
    /// services such as `bsd:u` `Poll` / `Select`, and as a safety timeout cap
    /// when combined with [`defer_wait_event`](Self::defer_wait_event)).
    pub defer_sleep_ns: u64,
    /// Optional event to park the calling guest thread on off-core in the kernel
    /// scheduler after writing the reply (waking immediately when the event
    /// signals, or when [`defer_sleep_ns`](Self::defer_sleep_ns) expires). Used
    /// by blocking GPU fence waits (Switch 2 `GsvSyncptSession` failing-fence
    /// fallback) so a guest thread waits out shader compilation without holding
    /// global IPC/kernel locks or exhausting `nvnSyncWait` timeouts.
    pub defer_wait_event: Option<super::event::ServiceEvent>,
    /// What to answer instead if [`defer_sleep_ns`](Self::defer_sleep_ns) expires
    /// before [`defer_wait_event`](Self::defer_wait_event) signals, for commands
    /// whose result depends on how the wait ended. Such a command must not
    /// transfer handles. `None` leaves the reply standing either way.
    pub defer_timeout: Option<DeferredTimeoutReply>,
}

impl PartialEq for ServiceReply {
    fn eq(&self, other: &Self) -> bool {
        self.result == other.result
            && self.output_bytes() == other.output_bytes()
            && self.copy_handles == other.copy_handles
            && self.move_handles == other.move_handles
            && self.recv_data == other.recv_data
            && self.inline_recv_data == other.inline_recv_data
            && self.guest_writes == other.guest_writes
            && self.defer_sleep_ns == other.defer_sleep_ns
            && self.defer_wait_event == other.defer_wait_event
            && self.defer_timeout == other.defer_timeout
    }
}

impl Eq for ServiceReply {}

/// The parts of a [`ServiceReply`] that differ when a deferred wait times out.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeferredTimeoutReply {
    /// Replaces [`ServiceReply::output`].
    pub output: Vec<u8>,
    /// Replaces [`ServiceReply::recv_data`].
    pub recv_data: Vec<u8>,
}

impl ServiceReply {
    /// A success reply carrying `output` bytes and no handles.
    #[must_use]
    pub fn ok(output: Vec<u8>) -> Self {
        Self {
            result: 0,
            output,
            ..Self::default()
        }
    }

    /// A zero-allocation success reply carrying no output bytes and no handles.
    #[must_use]
    pub fn ok_empty() -> Self {
        Self::default()
    }

    /// A success reply storing `output` inline when `output.len() <= 64`
    /// (zero heap allocations), spilling to [`Self::output`] only if larger.
    #[must_use]
    pub fn ok_inline(output: &[u8]) -> Self {
        InlineOutput::from_slice(output).map_or_else(
            || Self::ok(output.to_vec()),
            |inline_output| Self {
                result: 0,
                inline_output,
                ..Self::default()
            },
        )
    }

    /// A zero-allocation success reply carrying a single little-endian `u32`.
    #[must_use]
    pub fn ok_u32(value: u32) -> Self {
        Self::ok_inline(&value.to_le_bytes())
    }

    /// A zero-allocation success reply carrying a single little-endian `u64`.
    #[must_use]
    pub fn ok_u64(value: u64) -> Self {
        Self::ok_inline(&value.to_le_bytes())
    }

    /// Returns the effective output payload slice, whether stored inline or on
    /// the heap.
    #[must_use]
    pub fn output_bytes(&self) -> &[u8] {
        if self.output.is_empty() {
            self.inline_output.as_slice()
        } else {
            &self.output
        }
    }

    /// An error reply with the given result code and no output.
    #[must_use]
    pub fn err(result: u32) -> Self {
        Self {
            result,
            ..Self::default()
        }
    }
}

/// A host-side HLE IPC service: dispatches a decoded request to the handler for
/// its command id.
///
/// `Send` because, under the host-thread execution model, the `ServerManager` that
/// owns these services is shared across guest threads (each on its own host thread)
/// to serve their concurrent `svcSendSyncRequest`s -- mirroring how Switch services
/// serve many client threads.
pub trait IpcService: Send {
    /// Concrete type name of this service for diagnostic logging.
    fn service_type_name(&self) -> &'static str {
        std::any::type_name::<Self>()
    }

    /// Handle the command identified by `ctx.command_id`.
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply;

    /// Sub-objects created during the most recent [`dispatch`](Self::dispatch),
    /// to be registered by the [`ServerManager`] which assigns each a fresh
    /// session handle and appends it to the reply's move handles. The default is
    /// none. Mirrors how a CMIF command returns an "out object" (e.g.
    /// `OpenAudioOut` returning an `IAudioOut`).
    ///
    /// [`ServerManager`]: super::server::ServerManager
    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        Vec::new()
    }

    /// Handle a command, with the caller's *input objects* (`object<...>`
    /// arguments) resolved to their services. The default ignores them and calls
    /// [`dispatch`](Self::dispatch); a service whose command takes an object
    /// argument (e.g. `PushInData(object<IStorage>)`) overrides this and reads
    /// the object via [`as_any`](Self::as_any) + `downcast_ref`.
    fn dispatch_with_in_objects(
        &mut self,
        ctx: &ServiceContext,
        in_objects: &[&dyn IpcService],
    ) -> ServiceReply {
        let _ = in_objects;
        self.dispatch(ctx)
    }

    /// Handle a command with the caller's resolved input objects *and*
    /// request-scoped read access to its guest memory ([`RequestMemory`]). The
    /// default ignores the memory and calls
    /// [`dispatch_with_in_objects`](Self::dispatch_with_in_objects); a service
    /// whose command reads guest memory beyond its IPC buffers (e.g. `nvdrv`
    /// `SubmitGpfifo`, which follows each GPFIFO entry to its pushbuffer) overrides
    /// this. The CPU<->service bridge passes `Some` memory; in-process callers
    /// (and the tests) pass `None`.
    fn dispatch_with_memory(
        &mut self,
        ctx: &ServiceContext,
        in_objects: &[&dyn IpcService],
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        let _ = memory;
        self.dispatch_with_in_objects(ctx, in_objects)
    }

    /// Returns this service as `&dyn Any` when it may be passed as an input
    /// object (so the receiving command can `downcast_ref` it). The default
    /// returns `None` (the service cannot be consumed as an input object).
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }

    /// Standalone sub-sessions created during the most recent
    /// [`dispatch`](Self::dispatch) that must be returned as **moved** session
    /// handles (`move_handles`) even when the parent service runs inside a
    /// CMIF domain. Default is none.
    fn take_pending_sessions(&mut self) -> Vec<Box<dyn IpcService>> {
        Vec::new()
    }

    /// Standalone sub-sessions created during the most recent
    /// [`dispatch`](Self::dispatch) that must be returned as **copied** session
    /// handles (`copy_handles`) even when the parent service runs inside a CMIF
    /// domain (e.g. Switch 2 `ISelfController::GetGraphicsSupervisor`, which
    /// returns `OutCopyHandle` to the TIPC `GsvUserSession`). Default is none.
    fn take_pending_copy_sessions(&mut self) -> Vec<Box<dyn IpcService>> {
        Vec::new()
    }

    /// Waitable events created during the most recent [`dispatch`](Self::dispatch)
    /// (e.g. `GetAppletStateChangedEvent`), to be registered by the
    /// [`ServerManager`] which assigns each a real handle and appends it to the
    /// reply's *copy* handles. The default is none.
    ///
    /// [`ServerManager`]: super::server::ServerManager
    fn take_pending_events(&mut self) -> Vec<super::event::ServiceEvent> {
        Vec::new()
    }

    /// Waitable events created during the most recent [`dispatch`](Self::dispatch)
    /// that must be transferred as **move** handles (e.g. Switch 2 `GSV` TIPC
    /// commands returning owned readable events). Default is none.
    fn take_pending_move_events(&mut self) -> Vec<super::event::ServiceEvent> {
        Vec::new()
    }

    /// Memory regions (shared or transfer) exposed during the most recent
    /// [`dispatch`](Self::dispatch) (e.g. `GetSharedMemoryHandle`, the applet
    /// capture-buffer acquire), registered by the [`ServerManager`] which assigns
    /// each a real handle (a *copy* handle). The default is none.
    ///
    /// [`ServerManager`]: super::server::ServerManager
    fn take_pending_memories(&mut self) -> Vec<super::memory::ServiceMemory> {
        Vec::new()
    }

    /// Optionally returns a lock-free concurrent view of this service so
    /// [`ServerManager`](super::server::ServerManager) can dispatch requests
    /// across multiple guest threads without holding a per-object mutex
    /// (e.g. read-only `IStorage` / `StorageObject`).
    ///
    /// Services opting into concurrent dispatch must not produce pending
    /// sub-objects, sessions, events, or memory handles during dispatch.
    fn as_concurrent(&self) -> Option<Arc<dyn ConcurrentIpcService>> {
        None
    }
}

/// An immutable, thread-safe IPC service whose commands execute concurrently
/// across guest threads without holding a per-object mutex.
pub trait ConcurrentIpcService: IpcService + Sync {
    /// Returns this service as a shared `&dyn IpcService` (for input-object
    /// resolution and diagnostic type-name queries on MSRV 1.85).
    fn as_service(&self) -> &dyn IpcService;

    /// Handle the command identified by `ctx.command_id` concurrently without
    /// exclusive mutation.
    fn dispatch_concurrent(
        &self,
        ctx: &ServiceContext,
        in_objects: &[&dyn IpcService],
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply;
}

/// Errors processing a HIPC request end-to-end.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum DispatchError {
    /// The HIPC packet could not be decoded.
    #[error("HIPC decode: {0}")]
    Hipc(#[from] HipcError),
    /// The CMIF in-header was missing or malformed.
    #[error("CMIF decode: {0}")]
    Cmif(#[from] cmif::CmifError),
}

/// Decode a HIPC request packet, dispatch it to `service`, and encode the HIPC
/// reply packet (containing the CMIF response).
///
/// # Errors
///
/// Returns [`DispatchError`] if the request packet or its CMIF header is
/// malformed.
pub fn process_request(
    service: &mut dyn IpcService,
    request_bytes: &[u8],
) -> Result<Vec<u8>, DispatchError> {
    let (kind, reply) = dispatch_request(service, request_bytes)?;
    Ok(encode_reply(kind, &reply))
}

/// Decode a HIPC request and dispatch it to `service`, returning the request's
/// HIPC kind and the service's [`ServiceReply`] (before encoding).
///
/// Used by the [`ServerManager`] so it can register any sub-objects the reply
/// produced before encoding.
///
/// [`ServerManager`]: super::server::ServerManager
///
/// # Errors
///
/// Returns [`DispatchError`] if the request packet or its CMIF header is
/// malformed.
pub fn dispatch_request(
    service: &mut dyn IpcService,
    request_bytes: &[u8],
) -> Result<(u16, ServiceReply), DispatchError> {
    let request = HipcMessage::parse(request_bytes)?;
    let header = CmifInHeader::parse(&request.raw_data)?;
    let reply = {
        let ctx = ServiceContext {
            command_id: header.command_id,
            input: &request.raw_data[cmif::CMIF_HEADER_SIZE..],
            request: &request,
        };
        service.dispatch(&ctx)
    };
    Ok((request.kind, reply))
}

/// HIPC message type at which **TIPC** (Tiny IPC) requests begin.
const TIPC_COMMAND_BASE: u16 = 16;

/// Like [`dispatch_request`], but for an already-parsed request, passing the
/// caller's resolved `in_objects` and request-scoped guest `memory` to
/// [`IpcService::dispatch_with_memory`].
///
/// Supports both CMIF (`request.kind < 16`, leading `SFCI` header) and TIPC
/// (`request.kind >= 16`, command id `request.kind - 16` with raw input).
///
/// Used by the [`ServerManager`] which parses the request once to resolve the
/// input-object handles before dispatching.
///
/// [`ServerManager`]: super::server::ServerManager
///
/// # Errors
///
/// Returns [`DispatchError`] if a CMIF request's in-header is missing or malformed.
pub fn dispatch_parsed(
    service: &mut dyn IpcService,
    request: &HipcMessage,
    in_objects: &[&dyn IpcService],
    memory: Option<&dyn RequestMemory>,
) -> Result<(u16, ServiceReply), DispatchError> {
    let is_tipc = request.kind >= TIPC_COMMAND_BASE;
    let (command_id, input) = if is_tipc {
        (
            u32::from(request.kind - TIPC_COMMAND_BASE),
            request.raw_data.as_slice(),
        )
    } else {
        let header = CmifInHeader::parse(&request.raw_data)?;
        (
            header.command_id,
            &request.raw_data[cmif::CMIF_HEADER_SIZE..],
        )
    };
    let reply = {
        let ctx = ServiceContext {
            command_id,
            input,
            request,
        };
        service.dispatch_with_memory(&ctx, in_objects, memory)
    };
    if reply.result == crate::services::UNKNOWN_COMMAND {
        tracing::warn!(
            service = service.service_type_name(),
            protocol = if is_tipc { "tipc" } else { "cmif" },
            command_id,
            input_len = input.len(),
            send_bufs = request.send_buffers.len(),
            recv_bufs = request.recv_buffers.len(),
            copy_handles = request.copy_handles.len(),
            move_handles = request.move_handles.len(),
            "unimplemented IPC command"
        );
    }
    Ok((request.kind, reply))
}

/// Like [`dispatch_parsed`], but dispatches concurrently to an immutable
/// [`ConcurrentIpcService`] without acquiring a per-service mutex.
///
/// # Errors
///
/// Returns [`DispatchError`] if a CMIF request's in-header is missing or malformed.
pub fn dispatch_parsed_concurrent(
    service: &dyn ConcurrentIpcService,
    request: &HipcMessage,
    in_objects: &[&dyn IpcService],
    memory: Option<&dyn RequestMemory>,
) -> Result<(u16, ServiceReply), DispatchError> {
    let is_tipc = request.kind >= TIPC_COMMAND_BASE;
    let (command_id, input) = if is_tipc {
        (
            u32::from(request.kind - TIPC_COMMAND_BASE),
            request.raw_data.as_slice(),
        )
    } else {
        let header = CmifInHeader::parse(&request.raw_data)?;
        (
            header.command_id,
            &request.raw_data[cmif::CMIF_HEADER_SIZE..],
        )
    };
    let reply = {
        let ctx = ServiceContext {
            command_id,
            input,
            request,
        };
        service.dispatch_concurrent(&ctx, in_objects, memory)
    };
    if reply.result == crate::services::UNKNOWN_COMMAND {
        tracing::warn!(
            service = service.as_service().service_type_name(),
            protocol = if is_tipc { "tipc" } else { "cmif" },
            command_id,
            input_len = input.len(),
            send_bufs = request.send_buffers.len(),
            recv_bufs = request.recv_buffers.len(),
            copy_handles = request.copy_handles.len(),
            move_handles = request.move_handles.len(),
            "unimplemented IPC command"
        );
    }
    Ok((request.kind, reply))
}

/// Encodes a [`HipcMessage`] into inline [`ReplyPacket`] storage when it fits
/// inside [`HIPC_PACKET_SIZE`], spilling to the heap only if oversized.
fn encode_hipc_to_packet(msg: &HipcMessage) -> ReplyPacket {
    let mut buf = [0u8; HIPC_PACKET_SIZE];
    let len = msg.encode_into(&mut buf);
    buf.get(..len).map_or_else(
        || ReplyPacket::from(msg.encode()),
        |slice| {
            let mut packet = ReplyPacket::new();
            packet.extend_from_slice(slice);
            packet
        },
    )
}

/// Encodes a HIPC reply with no `X`/`A`/`B`/`W`/`C` descriptors directly into
/// inline [`ReplyPacket`] storage with zero heap allocations. Returns `None`
/// when the encoded packet exceeds [`HIPC_PACKET_SIZE`].
fn try_encode_reply_inline(
    kind: u16,
    copy_handles: &[u32],
    move_handles: &[u32],
    raw_len: usize,
    write_raw: impl FnOnce(&mut [u8]),
) -> Option<ReplyPacket> {
    let has_special = !copy_handles.is_empty() || !move_handles.is_empty();
    let cmif = (1..TIPC_COMMAND_BASE).contains(&kind);
    let special_len = if has_special {
        4 + 4 * (copy_handles.len() + move_handles.len())
    } else {
        0
    };
    let descriptors_end = 8 + special_len;
    let raw_aligned = raw_len.next_multiple_of(4);
    let (pad0, pad1) = if cmif {
        let pad0 = descriptors_end.next_multiple_of(16) - descriptors_end;
        (pad0, 16 - pad0)
    } else {
        (0, 0)
    };
    let raw_words = (raw_aligned + pad0 + pad1) / 4;
    let recv_list_count = usize::from(cmif);
    let packet_len = descriptors_end + raw_words * 4 + recv_list_count * 8;
    if packet_len > HIPC_PACKET_SIZE {
        return None;
    }

    let mut buf = [0u8; HIPC_PACKET_SIZE];
    let recv_list_flags: u32 = if cmif { 2 } else { 0 };
    let word0 = u32::from(kind);
    let word1 = (u32::try_from(raw_words).ok()? & 0x3FF)
        | (recv_list_flags << 10)
        | (u32::from(has_special) << 31);
    buf[0..4].copy_from_slice(&word0.to_le_bytes());
    buf[4..8].copy_from_slice(&word1.to_le_bytes());

    let mut pos = 8;
    if has_special {
        let special = ((u32::try_from(copy_handles.len()).ok()? & 0xF) << 1)
            | ((u32::try_from(move_handles.len()).ok()? & 0xF) << 5);
        buf[pos..pos + 4].copy_from_slice(&special.to_le_bytes());
        pos += 4;
        for &h in copy_handles.iter().chain(move_handles) {
            buf[pos..pos + 4].copy_from_slice(&h.to_le_bytes());
            pos += 4;
        }
    }
    pos += pad0;
    write_raw(&mut buf[pos..pos + raw_len]);

    let mut packet = ReplyPacket::new();
    packet.extend_from_slice(&buf[..packet_len]);
    Some(packet)
}

/// Encode a [`ServiceReply`] into a **TIPC** HIPC reply packet (`kind = 0`,
/// raw data = `result` followed immediately by `output`, with any copy/move
/// handles in the special header).
#[must_use]
pub fn encode_tipc_reply(reply: &ServiceReply) -> Vec<u8> {
    encode_reply_parts(
        TIPC_COMMAND_BASE,
        reply.result,
        reply.output_bytes(),
        reply.copy_handles.clone(),
        reply.move_handles.clone(),
        Vec::new(),
    )
    .to_vec()
}

/// Encode a [`ServiceReply`] into a CMIF HIPC reply packet of the given `kind`,
/// keeping standard (`<= 256`-byte) replies inline with zero heap allocations.
pub(crate) fn encode_reply_packet(kind: u16, reply: &ServiceReply) -> ReplyPacket {
    let output = reply.output_bytes();
    let raw_len = cmif::CMIF_HEADER_SIZE + output.len();
    if let Some(packet) = try_encode_reply_inline(
        kind,
        &reply.copy_handles,
        &reply.move_handles,
        raw_len,
        |dst| {
            CmifOutHeader {
                version: 0,
                result: reply.result,
                token: 0,
            }
            .write(dst);
            dst[cmif::CMIF_HEADER_SIZE..].copy_from_slice(output);
        },
    ) {
        return packet;
    }
    let response_raw = cmif::build_response(reply.result, output);
    encode_hipc_to_packet(&HipcMessage {
        kind,
        raw_data: response_raw,
        copy_handles: reply.copy_handles.clone(),
        move_handles: reply.move_handles.clone(),
        send_pid: None,
        ..HipcMessage::default()
    })
}

/// Encode a [`ServiceReply`] into a HIPC reply packet of the given `kind`.
#[must_use]
pub fn encode_reply(kind: u16, reply: &ServiceReply) -> Vec<u8> {
    encode_reply_packet(kind, reply).to_vec()
}

/// Encode the reply to a request of `request_kind` (CMIF, or TIPC from
/// [`TIPC_COMMAND_BASE`]) in one pass, consuming the handles and the `X`
/// descriptors it carries.
pub(crate) fn encode_reply_parts(
    request_kind: u16,
    result: u32,
    output: &[u8],
    copy_handles: Vec<u32>,
    move_handles: Vec<u32>,
    send_statics: Vec<HipcStaticDescriptor>,
) -> ReplyPacket {
    if send_statics.is_empty() {
        let encoded = if request_kind >= TIPC_COMMAND_BASE {
            try_encode_reply_inline(0, &copy_handles, &move_handles, 4 + output.len(), |dst| {
                dst[0..4].copy_from_slice(&result.to_le_bytes());
                dst[4..].copy_from_slice(output);
            })
        } else {
            try_encode_reply_inline(
                request_kind,
                &copy_handles,
                &move_handles,
                cmif::CMIF_HEADER_SIZE + output.len(),
                |dst| {
                    CmifOutHeader {
                        version: 0,
                        result,
                        token: 0,
                    }
                    .write(dst);
                    dst[cmif::CMIF_HEADER_SIZE..].copy_from_slice(output);
                },
            )
        };
        if let Some(packet) = encoded {
            return packet;
        }
    }

    let (kind, raw_data) = if request_kind >= TIPC_COMMAND_BASE {
        let mut raw = Vec::with_capacity(4 + output.len());
        raw.extend_from_slice(&result.to_le_bytes());
        raw.extend_from_slice(output);
        (0, raw)
    } else {
        (request_kind, cmif::build_response(result, output))
    };
    encode_hipc_to_packet(&HipcMessage {
        kind,
        send_statics,
        copy_handles,
        move_handles,
        raw_data,
        ..HipcMessage::default()
    })
}

/// Encode a CMIF domain reply (`CmifDomainOutHeader` + `CmifOutHeader` +
/// `output` + `out_ids`) in one pass, staying inline with zero heap allocations
/// whenever `send_statics` is empty and the packet fits in [`HIPC_PACKET_SIZE`].
pub(crate) fn encode_domain_reply_parts(
    kind: u16,
    result: u32,
    output: &[u8],
    out_ids: &[i32],
    copy_handles: Vec<u32>,
    move_handles: Vec<u32>,
    send_statics: Vec<HipcStaticDescriptor>,
) -> ReplyPacket {
    const DOMAIN_HEADER_SIZE: usize = 16;
    if send_statics.is_empty() {
        let raw_len =
            DOMAIN_HEADER_SIZE + cmif::CMIF_HEADER_SIZE + output.len() + out_ids.len() * 4;
        if let Some(packet) =
            try_encode_reply_inline(kind, &copy_handles, &move_handles, raw_len, |dst| {
                dst[0..4].copy_from_slice(
                    &u32::try_from(out_ids.len())
                        .unwrap_or_default()
                        .to_le_bytes(),
                );
                CmifOutHeader {
                    version: 0,
                    result,
                    token: 0,
                }
                .write(&mut dst[DOMAIN_HEADER_SIZE..]);
                let out_start = DOMAIN_HEADER_SIZE + cmif::CMIF_HEADER_SIZE;
                dst[out_start..out_start + output.len()].copy_from_slice(output);
                let mut id_pos = out_start + output.len();
                for id in out_ids {
                    dst[id_pos..id_pos + 4].copy_from_slice(&id.to_le_bytes());
                    id_pos += 4;
                }
            })
        {
            return packet;
        }
    }

    let mut raw = Vec::with_capacity(
        DOMAIN_HEADER_SIZE + cmif::CMIF_HEADER_SIZE + output.len() + out_ids.len() * 4,
    );
    raw.extend_from_slice(
        &u32::try_from(out_ids.len())
            .unwrap_or_default()
            .to_le_bytes(),
    );
    raw.resize(DOMAIN_HEADER_SIZE, 0);
    raw.extend_from_slice(&cmif::build_response(result, output));
    for id in out_ids {
        raw.extend_from_slice(&id.to_le_bytes());
    }
    encode_hipc_to_packet(&HipcMessage {
        kind,
        raw_data: raw,
        send_statics,
        copy_handles,
        move_handles,
        ..HipcMessage::default()
    })
}

#[cfg(test)]
mod tests {
    use super::{IpcService, ServiceContext, ServiceReply, process_request};
    use crate::sf::cmif::{self, CmifOutHeader};
    use crate::sf::hipc::HipcMessage;

    /// A trivial service: command 1 doubles the input `u32`; command 2 returns a
    /// moved handle; anything else errors.
    struct DoublerService;
    impl IpcService for DoublerService {
        fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
            match ctx.command_id {
                1 => {
                    let x = u32::from_le_bytes(ctx.input[0..4].try_into().unwrap());
                    ServiceReply::ok((x * 2).to_le_bytes().to_vec())
                }
                2 => ServiceReply {
                    result: 0,
                    move_handles: vec![0x4242],
                    ..ServiceReply::default()
                },
                _ => ServiceReply::err(0xF601),
            }
        }
    }

    fn request_bytes(command_id: u32, args: &[u8]) -> Vec<u8> {
        HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(command_id, args),
            ..HipcMessage::default()
        }
        .encode()
    }

    #[test]
    fn dispatches_command_and_returns_output() {
        let req = request_bytes(1, &21u32.to_le_bytes());
        let reply = process_request(&mut DoublerService, &req).unwrap();
        let msg = HipcMessage::parse(&reply).unwrap();
        let out = CmifOutHeader::parse(&msg.raw_data).unwrap();
        assert_eq!(out.result, 0);
        let value = u32::from_le_bytes(msg.raw_data[16..20].try_into().unwrap());
        assert_eq!(value, 42);
    }

    #[test]
    fn transfers_a_move_handle_in_the_reply() {
        let req = request_bytes(2, &[]);
        let reply = process_request(&mut DoublerService, &req).unwrap();
        let msg = HipcMessage::parse(&reply).unwrap();
        assert_eq!(msg.move_handles, vec![0x4242]);
    }

    #[test]
    fn unknown_command_returns_error_result() {
        let req = request_bytes(99, &[]);
        let reply = process_request(&mut DoublerService, &req).unwrap();
        let msg = HipcMessage::parse(&reply).unwrap();
        let out = CmifOutHeader::parse(&msg.raw_data).unwrap();
        assert_eq!(out.result, 0xF601);
    }

    /// A mock input object carrying bytes, exposed via `as_any`.
    struct DataObject(Vec<u8>);
    impl IpcService for DataObject {
        fn dispatch(&mut self, _ctx: &ServiceContext) -> ServiceReply {
            ServiceReply::ok(vec![])
        }
        fn as_any(&self) -> Option<&dyn std::any::Any> {
            Some(self)
        }
    }

    /// A service whose command returns the bytes of its first input object.
    struct ObjectReader;
    impl IpcService for ObjectReader {
        fn dispatch(&mut self, _ctx: &ServiceContext) -> ServiceReply {
            ServiceReply::err(0xF601) // no input object provided
        }
        fn dispatch_with_in_objects(
            &mut self,
            _ctx: &ServiceContext,
            in_objects: &[&dyn IpcService],
        ) -> ServiceReply {
            let data = in_objects
                .first()
                .and_then(|object| object.as_any())
                .and_then(|any| any.downcast_ref::<DataObject>())
                .map(|object| object.0.clone())
                .unwrap_or_default();
            ServiceReply::ok(data)
        }
    }

    #[test]
    fn dispatch_parsed_resolves_input_objects() {
        use super::dispatch_parsed;
        let object = DataObject(vec![1, 2, 3]);
        let request = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(0, &[]),
            ..HipcMessage::default()
        };

        // The reader downcasts the input object and returns its bytes.
        let mut reader = ObjectReader;
        let (_, reply) = dispatch_parsed(&mut reader, &request, &[&object], None).unwrap();
        assert_eq!(reply.output, vec![1, 2, 3]);

        // With no input object, the override sees none and returns empty data.
        let (_, none) = dispatch_parsed(&mut reader, &request, &[], None).unwrap();
        assert_eq!(none.output, [] as [u8; 0]);
    }

    #[test]
    fn dispatch_parsed_default_ignores_input_objects() {
        use super::dispatch_parsed;
        // A service that doesn't override `dispatch_with_in_objects` just runs
        // `dispatch`, ignoring any input objects.
        let object = DataObject(vec![1, 2, 3]);
        let request = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(1, &21u32.to_le_bytes()),
            ..HipcMessage::default()
        };
        let (_, reply) = dispatch_parsed(&mut DoublerService, &request, &[&object], None).unwrap();
        assert_eq!(
            u32::from_le_bytes(reply.output[0..4].try_into().unwrap()),
            42
        );
    }

    #[test]
    fn inline_output_and_reply_packet_match_hipc_encode() {
        use super::{InlineOutput, encode_domain_reply_parts, encode_reply_parts};
        use crate::sf::hipc::HipcStaticDescriptor;

        let u32_reply = ServiceReply::ok_u32(0x1234_5678);
        assert_eq!(u32_reply.output, [] as [u8; 0]);
        assert_eq!(u32_reply.output_bytes(), &0x1234_5678u32.to_le_bytes());
        assert_eq!(
            u32_reply,
            ServiceReply::ok(0x1234_5678u32.to_le_bytes().to_vec())
        );

        let large = vec![0xABu8; InlineOutput::CAP + 1];
        let spilled = ServiceReply::ok_inline(&large);
        assert_eq!(spilled.output, large);
        assert!(spilled.inline_output.is_empty());
        assert_eq!(spilled.output_bytes(), large.as_slice());

        // Compare direct CMIF, TIPC, and domain fast encoders bit-for-bit
        // against `HipcMessage::encode()`.
        for kind in [0u16, 2, 4, 5, 6, 7, 16, 17] {
            for len in [0usize, 1, 3, 4, 8, 16, 64, 200, 300] {
                let payload: Vec<u8> = (0..len)
                    .map(|i| u8::try_from(i & 0xFF).unwrap_or(0))
                    .collect();
                for (copy, mv) in [
                    (Vec::new(), Vec::new()),
                    (vec![0x11], Vec::new()),
                    (vec![0x11, 0x22], vec![0x33]),
                ] {
                    let fast = encode_reply_parts(
                        kind,
                        0x1234,
                        &payload,
                        copy.clone(),
                        mv.clone(),
                        Vec::new(),
                    );
                    let (ref_kind, ref_raw) = if kind >= 16 {
                        let mut raw = 0x1234u32.to_le_bytes().to_vec();
                        raw.extend_from_slice(&payload);
                        (0u16, raw)
                    } else {
                        (kind, cmif::build_response(0x1234, &payload))
                    };
                    let expected = HipcMessage {
                        kind: ref_kind,
                        copy_handles: copy,
                        move_handles: mv,
                        raw_data: ref_raw,
                        ..HipcMessage::default()
                    }
                    .encode();
                    assert_eq!(
                        fast.as_slice(),
                        expected.as_slice(),
                        "direct kind={kind} len={len}"
                    );
                }
            }
        }

        for out_ids in [&[][..], &[2i32][..], &[2i32, 3, 4][..]] {
            let payload = [9u8; 12];
            let fast = encode_domain_reply_parts(
                4,
                0,
                &payload,
                out_ids,
                vec![0xAA],
                vec![0xBB],
                Vec::new(),
            );
            let mut raw = u32::try_from(out_ids.len()).unwrap().to_le_bytes().to_vec();
            raw.resize(16, 0);
            raw.extend_from_slice(&cmif::build_response(0, &payload));
            for id in out_ids {
                raw.extend_from_slice(&id.to_le_bytes());
            }
            let expected = HipcMessage {
                kind: 4,
                raw_data: raw,
                copy_handles: vec![0xAA],
                move_handles: vec![0xBB],
                ..HipcMessage::default()
            }
            .encode();
            assert_eq!(fast.as_slice(), expected.as_slice());
        }

        // With send_statics present, fallback still produces exact bytes.
        let statics = vec![HipcStaticDescriptor {
            address: 0x5000,
            size: 0x20,
            index: 0,
        }];
        let fast = encode_reply_parts(4, 0, &[1, 2, 3, 4], Vec::new(), Vec::new(), statics.clone());
        let expected = HipcMessage {
            kind: 4,
            send_statics: statics,
            raw_data: cmif::build_response(0, &[1, 2, 3, 4]),
            ..HipcMessage::default()
        }
        .encode();
        assert_eq!(fast.as_slice(), expected.as_slice());
    }
}

/// M7.1: the `#[commands]` proc macro generates `IpcService::dispatch` from
/// `#[command(N)]`-tagged methods.
#[cfg(test)]
mod macro_tests {
    use super::{IpcService, ServiceContext, ServiceReply, process_request};
    use crate::sf::cmif::{self, CmifOutHeader};
    use crate::sf::hipc::HipcMessage;
    use ryujinx_horizon_macros::commands;

    struct Calc {
        base: u32,
    }

    #[commands]
    impl Calc {
        #[command(0)]
        fn add_base(&self, ctx: &ServiceContext) -> ServiceReply {
            let x = u32::from_le_bytes(ctx.input[0..4].try_into().unwrap());
            ServiceReply::ok((x + self.base).to_le_bytes().to_vec())
        }

        #[command(5)]
        fn get_base(&self, _ctx: &ServiceContext) -> ServiceReply {
            ServiceReply::ok(self.base.to_le_bytes().to_vec())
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

    #[test]
    fn macro_generated_dispatch_routes_commands() {
        let mut svc = Calc { base: 1000 };

        // command 0: 23 + base(1000) = 1023.
        let reply = process_request(&mut svc, &req(0, &23u32.to_le_bytes())).unwrap();
        let msg = HipcMessage::parse(&reply).unwrap();
        assert_eq!(
            u32::from_le_bytes(msg.raw_data[16..20].try_into().unwrap()),
            1023
        );

        // command 5: returns base.
        let reply = process_request(&mut svc, &req(5, &[])).unwrap();
        let msg = HipcMessage::parse(&reply).unwrap();
        assert_eq!(
            u32::from_le_bytes(msg.raw_data[16..20].try_into().unwrap()),
            1000
        );

        // unknown command -> generated default error arm.
        let reply = process_request(&mut svc, &req(42, &[])).unwrap();
        let msg = HipcMessage::parse(&reply).unwrap();
        assert_eq!(CmifOutHeader::parse(&msg.raw_data).unwrap().result, 0xF601);
    }
}
