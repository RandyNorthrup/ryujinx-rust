// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `IpcService` trait and the HIPC request -> command-dispatch -> reply glue.
//!
//! A host-side HLE service implements [`IpcService::dispatch`], keyed by CMIF
//! command id. [`process_request`] drives the full path: decode the HIPC packet
//! and its CMIF in-header, invoke the service, then marshal the CMIF response
//! into a HIPC reply packet. Mirrors C# `Ryujinx.Horizon.Sf` `IServiceObject`
//! dispatch.

use std::sync::Arc;

use super::cmif::{self, CmifInHeader};
use super::hipc::{HipcError, HipcMessage, HipcStaticDescriptor};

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
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ServiceReply {
    /// Result code (0 = success).
    pub result: u32,
    /// CMIF output arguments (placed after the out-header).
    pub output: Vec<u8>,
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

/// Encode a [`ServiceReply`] into a **TIPC** HIPC reply packet (`kind = 0`,
/// raw data = `result` followed immediately by `output`, with any copy/move
/// handles in the special header).
#[must_use]
pub fn encode_tipc_reply(reply: &ServiceReply) -> Vec<u8> {
    encode_reply_parts(
        TIPC_COMMAND_BASE,
        reply.result,
        &reply.output,
        reply.copy_handles.clone(),
        reply.move_handles.clone(),
        Vec::new(),
    )
}

/// Encode a [`ServiceReply`] into a HIPC reply packet of the given `kind`.
#[must_use]
pub fn encode_reply(kind: u16, reply: &ServiceReply) -> Vec<u8> {
    let response_raw = cmif::build_response(reply.result, &reply.output);
    // A reply with moved/copied handles needs the special header; `encode`
    // emits it automatically when any are present.
    HipcMessage {
        kind,
        raw_data: response_raw,
        copy_handles: reply.copy_handles.clone(),
        move_handles: reply.move_handles.clone(),
        send_pid: None,
        ..HipcMessage::default()
    }
    .encode()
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
) -> Vec<u8> {
    let (kind, raw_data) = if request_kind >= TIPC_COMMAND_BASE {
        let mut raw = Vec::with_capacity(4 + output.len());
        raw.extend_from_slice(&result.to_le_bytes());
        raw.extend_from_slice(output);
        (0, raw)
    } else {
        (request_kind, cmif::build_response(result, output))
    };
    HipcMessage {
        kind,
        send_statics,
        copy_handles,
        move_handles,
        raw_data,
        ..HipcMessage::default()
    }
    .encode()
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
