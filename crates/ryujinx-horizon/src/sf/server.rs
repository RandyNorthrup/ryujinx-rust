// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Server manager + the service manager (`sm`) protocol.
//!
//! The [`ServerManager`] owns the host-side HLE services (registered by name)
//! and routes incoming HIPC requests to them by handle. The well-known `sm`
//! port (handle [`SM_HANDLE`]) is handled specially: a guest connects to it
//! first and calls `GetServiceHandle` to obtain a handle to another registered
//! service, which it then sends requests to.
//!
//! Mirrors C# `Ryujinx.Horizon.Sm` (`ServiceManager`) + `ServerManager`.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};
use std::time::Instant;

use parking_lot::{Mutex as PlMutex, MutexGuard as PlMutexGuard, RwLock as PlRwLock};

use super::cmif::CmifInHeader;
use super::event::ServiceEvent;
use super::hipc::{HipcMessage, HipcStaticDescriptor};
use super::memory::ServiceMemory;
use super::service::{
    ConcurrentIpcService, DispatchError, IpcService, ReplyPacket, RequestMemory, ServiceContext,
    ServiceReply, dispatch_parsed, dispatch_parsed_concurrent, encode_domain_reply_parts,
    encode_reply_packet, encode_reply_parts,
};

/// Factory producing an independent per-session [`IpcService`] instance for
/// each `sm.GetServiceHandle` connection (e.g. `nvdrv:*` per-session fd tables,
/// `fsp-srv` per-session PIDs).
pub type ServiceFactory = Box<dyn Fn() -> Box<dyn IpcService> + Send>;

/// A host-side hook run on every service tick.
type TickHook = Box<dyn FnMut() + Send>;

/// The host-side per-tick hooks registered with a [`ServerManager`], runnable
/// without holding whatever lock guards the manager.
///
/// Each hook works on state behind its own lock (the hid block, the renderer
/// table, ...), so running one alongside IPC dispatch is safe, and a slow
/// command never delays input or audio pacing.
#[derive(Clone, Default)]
pub struct TickHooks(Arc<Mutex<Vec<TickHook>>>);

impl TickHooks {
    fn push(&self, hook: TickHook) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(hook);
    }

    /// Runs every registered hook, in registration order. Hooks must not
    /// register further hooks.
    pub fn run(&self) {
        let mut hooks = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        for hook in hooks.iter_mut() {
            hook();
        }
    }
}

/// Per-service lock cell enabling concurrent IPC dispatch across independent
/// Horizon services (`audren:u`, `fsp-srv`, `hwopus`, `nvdrv`/`gsv`, `vi`), and
/// lock-free parallel dispatch on stateless/immutable services (`IStorage`).
#[derive(Clone)]
enum ServiceCell {
    Locked(Arc<PlMutex<Box<dyn IpcService>>>),
    Concurrent(Arc<dyn ConcurrentIpcService>),
}

impl ServiceCell {
    fn new(service: Box<dyn IpcService>) -> Self {
        service.as_concurrent().map_or_else(
            || Self::Locked(Arc::new(PlMutex::new(service))),
            Self::Concurrent,
        )
    }

    fn downgrade(&self) -> WeakServiceCell {
        match self {
            Self::Locked(cell) => WeakServiceCell::Locked(Arc::downgrade(cell)),
            Self::Concurrent(svc) => WeakServiceCell::Concurrent(Arc::downgrade(svc)),
        }
    }
}

/// Non-owning counterpart of [`ServiceCell`] stored in the per-thread lookup
/// cache so closing a session drops the underlying [`IpcService`] immediately.
enum WeakServiceCell {
    Locked(Weak<PlMutex<Box<dyn IpcService>>>),
    Concurrent(Weak<dyn ConcurrentIpcService>),
}

impl WeakServiceCell {
    fn upgrade(&self) -> Option<ServiceCell> {
        match self {
            Self::Locked(cell) => cell.upgrade().map(ServiceCell::Locked),
            Self::Concurrent(svc) => svc.upgrade().map(ServiceCell::Concurrent),
        }
    }
}

/// Monotonic unique ID assigned to each [`ServerManager`] instance so entries
/// in the thread-local lookup cache never alias across managers.
static NEXT_SERVER_ID: AtomicU64 = AtomicU64::new(1);

/// Number of direct-mapped slots in the per-thread [`ServiceCell`] lookup cache.
const TLS_SERVICE_CACHE_SLOTS: usize = 8;

/// One slot in the thread-local direct-mapped [`ServiceCell`] cache.
struct TlsServiceCacheEntry {
    server_id: u64,
    topology_gen: u64,
    handle: u32,
    /// `0` for direct sessions; positive domain object id (`>= 1`) for domain objects.
    domain_obj_id: i32,
    /// `None` for direct sessions; `Some(domain_id)` for domain objects.
    domain_id: Option<u64>,
    cell: WeakServiceCell,
}

thread_local! {
    static TLS_SERVICE_CACHE: RefCell<[Option<TlsServiceCacheEntry>; TLS_SERVICE_CACHE_SLOTS]> =
        const { RefCell::new([const { None }; TLS_SERVICE_CACHE_SLOTS]) };
}

#[inline]
const fn tls_cache_slot(handle: u32, domain_obj_id: i32) -> usize {
    let obj = u32::from_ne_bytes(domain_obj_id.to_ne_bytes());
    let mixed = handle.wrapping_mul(0x9E37_79B9) ^ obj.wrapping_mul(0x85EB_CA6B);
    ((mixed ^ (mixed >> 16)) as usize) & (TLS_SERVICE_CACHE_SLOTS - 1)
}

#[inline]
fn tls_cache_lookup(
    server_id: u64,
    topology_gen: u64,
    handle: u32,
    domain_obj_id: i32,
) -> Option<(Option<u64>, ServiceCell)> {
    let idx = tls_cache_slot(handle, domain_obj_id);
    TLS_SERVICE_CACHE.with(|cache| {
        let slots = cache.borrow();
        let entry = slots[idx].as_ref()?;
        if entry.server_id == server_id
            && entry.topology_gen == topology_gen
            && entry.handle == handle
            && entry.domain_obj_id == domain_obj_id
        {
            entry.cell.upgrade().map(|cell| (entry.domain_id, cell))
        } else {
            None
        }
    })
}

#[inline]
fn tls_cache_store(
    server_id: u64,
    topology_gen: u64,
    handle: u32,
    domain_obj_id: i32,
    domain_id: Option<u64>,
    cell: WeakServiceCell,
) {
    let idx = tls_cache_slot(handle, domain_obj_id);
    let entry = TlsServiceCacheEntry {
        server_id,
        topology_gen,
        handle,
        domain_obj_id,
        domain_id,
        cell,
    };
    TLS_SERVICE_CACHE.with(|cache| {
        cache.borrow_mut()[idx] = Some(entry);
    });
}

/// A reference-counted slot storing a live [`ServiceCell`] or [`Domain`].
///
/// Used so `CloneCurrentObject`, `ConvertCurrentObjectToDomain`, and
/// `CopyFromCurrentDomain` can share an object across multiple session handles
/// without dangling when the original handle is closed first.
struct RefSlot<T> {
    value: T,
    refs: usize,
}

/// What a client session handle points to inside [`ServerManager`].
#[derive(Clone, Copy)]
enum SessionRef {
    /// A singleton registered named service in [`ServerRegistry::services`].
    Named(u64),
    /// A refcounted service or sub-object slot in [`ServerRegistry::object_slots`].
    Object(u64),
    /// A refcounted domain slot in [`ServerRegistry::domain_slots`].
    Domain(u64),
}

/// Per-`(service_type_name, command_id)` call count and active dispatch
/// duration (ns), populated only when `RYUJINX_CPU_PROF` is enabled.
type IpcProfMap = HashMap<(&'static str, u32), (u64, u64)>;
static IPC_PROF_TABLE: OnceLock<PlMutex<IpcProfMap>> = OnceLock::new();

#[inline]
fn ipc_prof_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_CPU_PROF").is_some())
}

fn record_ipc_prof(service_type: &'static str, command_id: u32, elapsed_ns: u64) {
    let table = IPC_PROF_TABLE.get_or_init(|| PlMutex::new(HashMap::new()));
    let mut map = table.lock();
    let entry = map.entry((service_type, command_id)).or_insert((0, 0));
    entry.0 += 1;
    entry.1 = entry.1.saturating_add(elapsed_ns);
    drop(map);
}

/// Returns `(service_type_name, command_id, count, active_ns)` entries
/// recorded under `RYUJINX_CPU_PROF`, sorted by descending `active_ns`.
///
/// Returns an empty vector with zero profiling overhead when `RYUJINX_CPU_PROF`
/// is not set.
#[must_use]
pub fn ipc_prof_snapshot() -> Vec<(&'static str, u32, u64, u64)> {
    let Some(table) = IPC_PROF_TABLE.get() else {
        return Vec::new();
    };
    let mut entries: Vec<(&'static str, u32, u64, u64)> = {
        let map = table.lock();
        map.iter()
            .map(|(&(svc, cmd), &(cnt, ns))| (svc, cmd, cnt, ns))
            .collect()
    };
    entries.sort_unstable_by_key(|e| std::cmp::Reverse(e.3));
    entries
}

/// Dispatch `message` against `target` (and optional `in_objects`) while locking
/// only the involved [`ServiceCell`]s in canonical ascending `Arc::as_ptr` order
/// to guarantee deadlock freedom and zero cross-service serialization.
fn dispatch_service_cells(
    target: &ServiceCell,
    in_objects: &[ServiceCell],
    message: &HipcMessage,
    memory: Option<&dyn RequestMemory>,
) -> Result<(u16, ServiceReply, Pending), ServerError> {
    let prof_t0 = ipc_prof_enabled().then(Instant::now);
    let prof_cmd = if prof_t0.is_some() {
        if message.kind >= TIPC_COMMAND_BASE {
            u32::from(message.kind - TIPC_COMMAND_BASE)
        } else {
            CmifInHeader::parse(&message.raw_data).map_or(u32::MAX, |h| h.command_id)
        }
    } else {
        0
    };
    if in_objects.is_empty() {
        let (service_type, result) = match target {
            ServiceCell::Concurrent(service) => {
                let service_type = if prof_t0.is_some() {
                    service.as_service().service_type_name()
                } else {
                    ""
                };
                let result = dispatch_parsed_concurrent(service.as_ref(), message, &[], memory)
                    .map(|(kind, reply)| (kind, reply, Pending::default()));
                (service_type, result)
            }
            ServiceCell::Locked(cell) => {
                let mut guard = cell.lock();
                let service: &mut dyn IpcService = guard.as_mut();
                let service_type = if prof_t0.is_some() {
                    service.service_type_name()
                } else {
                    ""
                };
                let dispatched = dispatch_parsed(service, message, &[], memory);
                let result =
                    dispatched.map(|(kind, reply)| (kind, reply, Pending::take_from(service)));
                drop(guard);
                (service_type, result)
            }
        };
        if let Some(t0) = prof_t0 {
            let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            record_ipc_prof(service_type, prof_cmd, ns);
        }
        return result.map_err(ServerError::from);
    }

    let (service_type, result) =
        dispatch_with_in_objects(target, in_objects, message, memory, prof_t0.is_some());
    if let Some(t0) = prof_t0 {
        let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        record_ipc_prof(service_type, prof_cmd, ns);
    }
    result.map_err(ServerError::from)
}

/// Multi-object dispatch helper acquiring locked [`ServiceCell`]s in canonical
/// ascending pointer order while passing [`ServiceCell::Concurrent`] services
/// directly without locking.
fn dispatch_with_in_objects(
    target: &ServiceCell,
    in_objects: &[ServiceCell],
    message: &HipcMessage,
    memory: Option<&dyn RequestMemory>,
    want_type_name: bool,
) -> (
    &'static str,
    Result<(u16, ServiceReply, Pending), DispatchError>,
) {
    type LockedCellRef<'a> = &'a Arc<PlMutex<Box<dyn IpcService>>>;
    enum InObjectSlot<'a> {
        Locked(usize),
        Concurrent(&'a dyn ConcurrentIpcService),
    }

    let target_locked_ptr = match target {
        ServiceCell::Locked(cell) => Some(Arc::as_ptr(cell).addr()),
        ServiceCell::Concurrent(_) => None,
    };
    // Skip any input object aliasing a locked `target` (matches removing
    // `target`'s slot before resolving input handles and avoids self-deadlock).
    let mut in_slots: Vec<InObjectSlot<'_>> = Vec::with_capacity(in_objects.len());
    let mut lock_set: Vec<(usize, LockedCellRef<'_>)> = Vec::with_capacity(in_objects.len() + 1);
    if let ServiceCell::Locked(cell) = target {
        lock_set.push((Arc::as_ptr(cell).addr(), cell));
    }
    for obj in in_objects {
        match obj {
            ServiceCell::Locked(cell) => {
                let ptr = Arc::as_ptr(cell).addr();
                if target_locked_ptr == Some(ptr) {
                    continue;
                }
                in_slots.push(InObjectSlot::Locked(ptr));
                if !lock_set.iter().any(|&(p, _)| p == ptr) {
                    lock_set.push((ptr, cell));
                }
            }
            ServiceCell::Concurrent(svc) => {
                in_slots.push(InObjectSlot::Concurrent(svc.as_ref()));
            }
        }
    }
    lock_set.sort_unstable_by_key(|&(ptr, _)| ptr);

    let mut guards: Vec<(usize, PlMutexGuard<'_, Box<dyn IpcService>>)> =
        Vec::with_capacity(lock_set.len());
    for (ptr, cell) in lock_set {
        guards.push((ptr, cell.lock()));
    }

    match target {
        ServiceCell::Concurrent(svc) => {
            let service_type = if want_type_name {
                svc.as_service().service_type_name()
            } else {
                ""
            };
            let in_refs: Vec<&dyn IpcService> = in_slots
                .iter()
                .filter_map(|slot| match slot {
                    InObjectSlot::Locked(ptr) => guards
                        .iter()
                        .find(|(p, _)| *p == *ptr)
                        .map(|(_, g)| g.as_ref()),
                    InObjectSlot::Concurrent(s) => Some(s.as_service()),
                })
                .collect();
            let result = dispatch_parsed_concurrent(svc.as_ref(), message, &in_refs, memory)
                .map(|(kind, reply)| (kind, reply, Pending::default()));
            drop(in_refs);
            drop(guards);
            (service_type, result)
        }
        ServiceCell::Locked(_) => {
            let target_ptr = target_locked_ptr.expect("locked target pointer");
            let target_pos = guards
                .iter()
                .position(|&(ptr, _)| ptr == target_ptr)
                .expect("target included in lock set");
            let (before, rest) = guards.split_at_mut(target_pos);
            let (target_entry, after) = rest.split_first_mut().expect("target entry");
            let target_service: &mut dyn IpcService = target_entry.1.as_mut();
            let service_type = if want_type_name {
                target_service.service_type_name()
            } else {
                ""
            };
            let in_refs: Vec<&dyn IpcService> = in_slots
                .iter()
                .filter_map(|slot| match slot {
                    InObjectSlot::Locked(ptr) => before
                        .iter()
                        .chain(after.iter())
                        .find(|(p, _)| *p == *ptr)
                        .map(|(_, g)| g.as_ref()),
                    InObjectSlot::Concurrent(s) => Some(s.as_service()),
                })
                .collect();
            let dispatched = dispatch_parsed(target_service, message, &in_refs, memory);
            let result =
                dispatched.map(|(kind, reply)| (kind, reply, Pending::take_from(target_service)));
            drop(in_refs);
            drop(guards);
            (service_type, result)
        }
    }
}

/// The sub-objects / events / memory regions a command produced, drained from
/// the dispatched service for the [`ServerManager`] to register and hand back.
#[derive(Default)]
struct Pending {
    objects: Vec<Box<dyn IpcService>>,
    sessions: Vec<Box<dyn IpcService>>,
    copy_sessions: Vec<Box<dyn IpcService>>,
    events: Vec<ServiceEvent>,
    move_events: Vec<ServiceEvent>,
    memories: Vec<ServiceMemory>,
}

impl Pending {
    fn take_from(service: &mut dyn IpcService) -> Self {
        Self {
            objects: service.take_pending_objects(),
            sessions: service.take_pending_sessions(),
            copy_sessions: service.take_pending_copy_sessions(),
            events: service.take_pending_events(),
            move_events: service.take_pending_move_events(),
            memories: service.take_pending_memories(),
        }
    }

    fn is_empty(&self) -> bool {
        self.objects.is_empty()
            && self.sessions.is_empty()
            && self.copy_sessions.is_empty()
            && self.events.is_empty()
            && self.move_events.is_empty()
            && self.memories.is_empty()
    }
}

/// The reserved handle for the `sm:` service-manager port.
pub const SM_HANDLE: u32 = 1;

/// HIPC message type at which **TIPC** (Tiny IPC) requests begin.
///
/// A TIPC request encodes its command id in the message type as
/// `TIPC_COMMAND_BASE + command`, with no CMIF header. Modern firmware uses TIPC
/// for `sm:`.
pub const TIPC_COMMAND_BASE: u16 = 16;

/// Env-gated (`RYUJINX_IPC_TRACE`) trace of one `sm.GetServiceHandle`: the decoded
/// service name and whether it resolved. A bring-up aid for spotting a service a
/// stuck boot needs but that is not registered; off (zero cost) by default.
fn sm_trace(name: u64, handle: Option<u32>) {
    static IPC_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*IPC_TRACE.get_or_init(|| std::env::var_os("RYUJINX_IPC_TRACE").is_some()) {
        return;
    }
    let bytes = name.to_le_bytes();
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let decoded = String::from_utf8_lossy(&bytes[..end]);
    match handle {
        Some(h) => eprintln!("[sm] GetServiceHandle(\"{decoded}\") -> handle {h:#x}"),
        None => eprintln!("[sm] GetServiceHandle(\"{decoded}\") -> NOT REGISTERED"),
    }
}

/// Encode an up-to-8-byte service name (as Switch does) into a `u64`.
#[must_use]
pub fn service_name(name: &str) -> u64 {
    let mut bytes = [0u8; 8];
    let n = name.len().min(8);
    bytes[..n].copy_from_slice(&name.as_bytes()[..n]);
    u64::from_le_bytes(bytes)
}

/// Whether a HIPC message of the given `kind` is a framework **Control**
/// (session-management) request rather than a service command.
///
/// `CommandType::Control` (5) and `ControlWithContext` (7) carry the
/// object-management commands (domain conversion, object cloning, pointer-buffer
/// query) that the session manager handles itself -- not the target service.
/// `Request` (4) / `RequestWithContext` (6) go to the service. Mirrors C#
/// `ServerSessionManager.ProcessRequest`'s dispatch on the command type.
const fn is_control_request(kind: u16) -> bool {
    kind == 5 || kind == 7
}

/// The HIPC `CommandType::Close` (2): the client's `hipcClose` sends this on a
/// session before dropping its handle, asking the server to tear the session
/// down. C# `ServerSessionManager.ProcessRequest` closes the session and replies
/// `Success`.
const HIPC_CLOSE_COMMAND: u16 = 2;

/// HIPC control (session-management) command ids, dispatched to the framework's
/// session manager (the analogue of C# `HipcManager`).
mod control_cmd {
    /// `ConvertCurrentObjectToDomain` -- promote the session to a domain.
    pub const CONVERT_CURRENT_OBJECT_TO_DOMAIN: u32 = 0;
    /// `CopyFromCurrentDomain` -- copy a domain object into a standalone session handle.
    pub const COPY_FROM_CURRENT_DOMAIN: u32 = 1;
    /// `CloneCurrentObject` -- duplicate the session into a new handle.
    pub const CLONE_CURRENT_OBJECT: u32 = 2;
    /// `QueryPointerBufferSize` -- the receive pointer-buffer capacity (`u16`).
    pub const QUERY_POINTER_BUFFER_SIZE: u32 = 3;
    /// `CloneCurrentObjectEx` -- `CloneCurrentObject` with a session-manager tag.
    pub const CLONE_CURRENT_OBJECT_EX: u32 = 4;
}

/// A domain message's request type (the leading byte of [`CmifDomainInHeader`]).
mod domain_request {
    /// `SendMessage` -- dispatch a command to one of the domain's objects.
    pub const SEND_MESSAGE: u8 = 1;
    /// `Close` -- release one of the domain's objects.
    pub const CLOSE: u8 = 2;
}

/// Size of the `CmifDomainInHeader` / `CmifDomainOutHeader` (both 16 bytes).
const DOMAIN_HEADER_SIZE: usize = 16;

/// A decoded `CmifDomainInHeader`.
struct DomainInHeader {
    /// One of [`domain_request`].
    request_type: u8,
    /// Number of in-object ids following the inner message.
    in_object_count: usize,
    /// Byte length of the inner CMIF message.
    data_size: usize,
    /// The addressed object.
    object_id: i32,
}

impl DomainInHeader {
    /// Decodes the header leading a domain request's raw data, or `None` if the
    /// data is too short to hold one.
    fn parse(raw: &[u8]) -> Option<Self> {
        let header: &[u8; DOMAIN_HEADER_SIZE] = raw.get(..DOMAIN_HEADER_SIZE)?.try_into().ok()?;
        Some(Self {
            request_type: header[0],
            in_object_count: usize::from(header[1]),
            data_size: usize::from(u16::from_le_bytes([header[2], header[3]])),
            object_id: i32::from_le_bytes([header[4], header[5], header[6], header[7]]),
        })
    }
}

/// One object multiplexed within a [`Domain`]: either a singleton registered
/// named service or a refcounted object slot in [`ServerManager::object_slots`].
#[derive(Clone, Copy)]
enum DomainObject {
    /// A registered singleton named service, dispatched through [`ServerManager::services`].
    Named(u64),
    /// A refcounted service or sub-object slot in [`ServerManager::object_slots`].
    Object(u64),
}

/// A domain: several service objects multiplexed over one session handle, each
/// addressed by an object id in the domain message header. Modern firmware
/// converts most sessions to domains to conserve kernel handles. Mirrors C#
/// `ServerDomainBase` / `DomainServiceObject`.
struct Domain {
    /// Object id -> the object it dispatches to.
    objects: HashMap<i32, DomainObject>,
    /// Next object id to hand out for a sub-object created within the domain
    /// (ids start at 1, which the converted object always takes).
    next_object_id: i32,
}

impl Domain {
    /// A new domain whose object id 1 is `object` (the session's original
    /// object), with subsequent ids starting at 2.
    fn new(object: DomainObject) -> Self {
        let mut objects = HashMap::new();
        objects.insert(1, object);
        Self {
            objects,
            next_object_id: 2,
        }
    }

    /// Register `object` under a fresh object id, returning the id.
    fn register(&mut self, object: DomainObject) -> i32 {
        let id = self.next_object_id;
        self.next_object_id += 1;
        self.objects.insert(id, object);
        id
    }
}

/// Receive pointer-buffer capacity this host reports for `QueryPointerBufferSize`.
///
/// On hardware each service server reserves a pointer buffer into which the
/// kernel copies small `AutoSelect`/`Pointer` IPC buffers; the value tells the
/// client how large a buffer the pointer (type-X send / type-C receive) path can
/// carry. The client's SDK marshalling code checks `requiredSize <=
/// pointerBufferSize` *before sending* a command that uses a pointer buffer, so
/// reporting `0` makes it fail any such command with
/// `InsufficientPointerTransferBuffer` (HIPC `0x11A0B`) -- which aborted retail
/// boots (e.g. Pokémon Scarlet) that use them.
///
/// Mirror C# `ServerBase`, which reports a fixed `0x8000` for every service ("the
/// maximum value used by services"); our framework resolves the resulting type-X
/// send statics / type-C receive lists straight from guest memory through their
/// descriptors, so the size is purely the client-side capacity that check uses.
const POINTER_BUFFER_SIZE: u16 = 0x8000;

/// `sm` command ids.
mod sm_cmd {
    pub const REGISTER_CLIENT: u32 = 0;
    pub const GET_SERVICE_HANDLE: u32 = 1;
}

/// Interior lookup tables guarded by [`ServerManager::registry`].
///
/// Hot IPC dispatch takes only a brief `read()` lock (~20 ns) to clone the
/// target [`ServiceCell`], then drops the registry lock before acquiring the
/// target service's own mutex. `write()` is taken only when handles, sessions,
/// domains, events, or shared memories are created or torn down.
struct ServerRegistry {
    /// Registered singleton services, keyed by their packed 8-byte name.
    services: HashMap<u64, ServiceCell>,
    /// Registered per-session service factories, keyed by packed 8-byte name.
    /// Each `sm.GetServiceHandle` creates a fresh independent service object.
    factories: HashMap<u64, Arc<PlMutex<ServiceFactory>>>,
    /// Live session handles -> target (singleton service, refcounted object, or domain).
    sessions: HashMap<u32, SessionRef>,
    /// Refcounted per-session service objects and sub-objects (shared across
    /// standalone handles, clones, and domains).
    object_slots: HashMap<u64, RefSlot<ServiceCell>>,
    /// Refcounted domains (shared across cloned domain handles).
    domain_slots: HashMap<u64, RefSlot<Domain>>,
    /// Waitable events returned to callers (e.g. buffer-release / applet
    /// state-changed events), keyed by the handle handed back.
    events: HashMap<u32, ServiceEvent>,
    /// Memory regions returned to callers (e.g. the `hid` input block, the applet
    /// capture buffer), keyed by the handle handed back.
    memories: HashMap<u32, ServiceMemory>,
    /// Session handles whose server-side session was already torn down by an
    /// IPC `Close` (`type = 2`) message and are awaiting the guest's matching
    /// `svcCloseHandle` call to release the kernel handle itself.
    closed_by_ipc: HashSet<u32>,
    next_handle: u32,
    next_slot_id: u64,
}

impl ServerRegistry {
    fn new() -> Self {
        Self {
            services: HashMap::new(),
            factories: HashMap::new(),
            sessions: HashMap::new(),
            object_slots: HashMap::new(),
            domain_slots: HashMap::new(),
            events: HashMap::new(),
            memories: HashMap::new(),
            closed_by_ipc: HashSet::new(),
            // Handles start above the reserved `sm` port.
            next_handle: SM_HANDLE + 1,
            next_slot_id: 1,
        }
    }

    fn alloc_object_slot(&mut self, object: Box<dyn IpcService>) -> u64 {
        let id = self.next_slot_id;
        self.next_slot_id += 1;
        self.object_slots.insert(
            id,
            RefSlot {
                value: ServiceCell::new(object),
                refs: 1,
            },
        );
        id
    }

    fn retain_object_slot(&mut self, slot_id: u64) {
        if let Some(slot) = self.object_slots.get_mut(&slot_id) {
            slot.refs += 1;
        }
    }

    fn release_object_slot(&mut self, slot_id: u64) -> Option<ServiceCell> {
        let drop_slot = match self.object_slots.get_mut(&slot_id) {
            Some(slot) if slot.refs > 1 => {
                slot.refs -= 1;
                false
            }
            Some(_) => true,
            None => false,
        };
        if drop_slot {
            self.object_slots.remove(&slot_id).map(|slot| slot.value)
        } else {
            None
        }
    }

    fn alloc_domain_slot(&mut self, domain: Domain) -> u64 {
        let id = self.next_slot_id;
        self.next_slot_id += 1;
        self.domain_slots.insert(
            id,
            RefSlot {
                value: domain,
                refs: 1,
            },
        );
        id
    }

    fn retain_domain_slot(&mut self, slot_id: u64) {
        if let Some(slot) = self.domain_slots.get_mut(&slot_id) {
            slot.refs += 1;
        }
    }

    fn release_domain_slot(&mut self, slot_id: u64) -> Vec<ServiceCell> {
        let drop_slot = match self.domain_slots.get_mut(&slot_id) {
            Some(slot) if slot.refs > 1 => {
                slot.refs -= 1;
                false
            }
            Some(_) => true,
            None => false,
        };
        let mut released = Vec::new();
        if drop_slot {
            if let Some(slot) = self.domain_slots.remove(&slot_id) {
                for obj in slot.value.objects.into_values() {
                    if let DomainObject::Object(obj_id) = obj {
                        if let Some(cell) = self.release_object_slot(obj_id) {
                            released.push(cell);
                        }
                    }
                }
            }
        }
        released
    }

    /// Allocates a fresh HLE handle guaranteed disjoint from `KHandleTable`
    /// kernel handles (`0x0000_8000..=0x3FFF_83FF`) and pseudo-handles
    /// (`0xFFFF_8000`/`0xFFFF_8001`).
    ///
    /// Allocates `2..=0x7FFF` first, then jumps straight to
    /// `0x4000_0000..=0x7FFF_FFFE` (bit 30 set, bit 31 clear), wrapping safely
    /// while skipping any still-live session/event/memory handle.
    fn alloc_handle(&mut self) -> u32 {
        const KERNEL_RANGE_START: u32 = 0x8000;
        const HIGH_START: u32 = 0x4000_0000;
        const HIGH_END: u32 = 0x7FFF_FFFE;
        loop {
            let mut candidate = self.next_handle;
            if (KERNEL_RANGE_START..HIGH_START).contains(&candidate)
                || candidate > HIGH_END
                || candidate <= SM_HANDLE
            {
                candidate = HIGH_START;
            }
            self.next_handle = if candidate == HIGH_END {
                HIGH_START
            } else {
                candidate + 1
            };
            if !self.sessions.contains_key(&candidate)
                && !self.events.contains_key(&candidate)
                && !self.memories.contains_key(&candidate)
            {
                return candidate;
            }
        }
    }

    fn register_event(&mut self, event: ServiceEvent) -> u32 {
        let handle = self.alloc_handle();
        self.events.insert(handle, event);
        handle
    }

    fn register_memory(&mut self, memory: ServiceMemory) -> u32 {
        let handle = self.alloc_handle();
        self.memories.insert(handle, memory);
        handle
    }

    fn register_object(&mut self, object: Box<dyn IpcService>) -> u32 {
        let slot_id = self.alloc_object_slot(object);
        let handle = self.alloc_handle();
        self.sessions.insert(handle, SessionRef::Object(slot_id));
        handle
    }

    fn close_session(&mut self, handle: u32) -> (bool, Vec<ServiceCell>) {
        let Some(session) = self.sessions.remove(&handle) else {
            return (false, Vec::new());
        };
        let released = match session {
            SessionRef::Named(_) => Vec::new(),
            SessionRef::Object(slot_id) => self.release_object_slot(slot_id).into_iter().collect(),
            SessionRef::Domain(domain_id) => self.release_domain_slot(domain_id),
        };
        (true, released)
    }

    fn resolve_in_objects(&self, handles: &[u32]) -> Vec<ServiceCell> {
        if handles.is_empty() {
            return Vec::new();
        }
        handles
            .iter()
            .filter_map(|h| match self.sessions.get(h) {
                Some(SessionRef::Object(slot_id)) => self
                    .object_slots
                    .get(slot_id)
                    .map(|slot| slot.value.clone()),
                _ => None,
            })
            .collect()
    }

    fn resolve_domain_in_objects(&self, domain: &Domain, ids: &[i32]) -> Vec<ServiceCell> {
        if ids.is_empty() {
            return Vec::new();
        }
        ids.iter()
            .filter_map(|id| match domain.objects.get(id) {
                Some(DomainObject::Object(slot_id)) => self
                    .object_slots
                    .get(slot_id)
                    .map(|slot| slot.value.clone()),
                _ => None,
            })
            .collect()
    }

    fn register_pending_handles(
        &mut self,
        pending: Pending,
        move_handles: &mut Vec<u32>,
        copy_handles: &mut Vec<u32>,
    ) {
        for object in pending.objects.into_iter().chain(pending.sessions) {
            move_handles.push(self.register_object(object));
        }
        for session in pending.copy_sessions {
            copy_handles.push(self.register_object(session));
        }
        for event in pending.events {
            copy_handles.push(self.register_event(event));
        }
        for event in pending.move_events {
            move_handles.push(self.register_event(event));
        }
        for memory in pending.memories {
            copy_handles.push(self.register_memory(memory));
        }
    }

    fn register_pending_domain(
        &mut self,
        domain_id: u64,
        pending: Pending,
        move_handles: &mut Vec<u32>,
        copy_handles: &mut Vec<u32>,
    ) -> (Vec<i32>, Vec<Box<dyn IpcService>>) {
        let mut out_ids = Vec::with_capacity(pending.objects.len());
        let mut orphaned = Vec::new();
        if !pending.objects.is_empty() {
            if self.domain_slots.contains_key(&domain_id) {
                let mut slot_ids = Vec::with_capacity(pending.objects.len());
                for object in pending.objects {
                    slot_ids.push(self.alloc_object_slot(object));
                }
                if let Some(domain_slot) = self.domain_slots.get_mut(&domain_id) {
                    for slot_id in slot_ids {
                        out_ids.push(domain_slot.value.register(DomainObject::Object(slot_id)));
                    }
                }
            } else {
                orphaned = pending.objects;
            }
        }
        for session in pending.sessions {
            move_handles.push(self.register_object(session));
        }
        for event in pending.move_events {
            move_handles.push(self.register_event(event));
        }
        for session in pending.copy_sessions {
            copy_handles.push(self.register_object(session));
        }
        for event in pending.events {
            copy_handles.push(self.register_event(event));
        }
        for memory in pending.memories {
            copy_handles.push(self.register_memory(memory));
        }
        (out_ids, orphaned)
    }
}

/// Target resolved under a brief `registry.read()` lock so dispatch runs with
/// only the target service's mutex held.
enum ResolvedTarget {
    Direct {
        target: ServiceCell,
        in_objects: Vec<ServiceCell>,
    },
    DomainClose {
        domain_id: u64,
        object_id: i32,
    },
    DomainSend {
        domain_id: u64,
        data_end: usize,
        target: ServiceCell,
        in_objects: Vec<ServiceCell>,
    },
}

/// Hosts the registered HLE services and routes HIPC requests to them.
///
/// Interior-mutable with fine-grained per-service locking so independent
/// services (`audren:u`, `fsp-srv`, `hwopus`, `nvdrv`/`gsv`, `vi`) execute
/// concurrently across all guest cores without a global IPC bottleneck.
pub struct ServerManager {
    /// Unique identifier for this manager (keys the thread-local lookup cache).
    server_id: u64,
    /// Bumped under `self.registry.write()` whenever a session or domain closes
    /// or converts to a domain, and in [`Drop`], invalidating stale TLS entries.
    topology_gen: AtomicU64,
    registry: PlRwLock<ServerRegistry>,
    /// Host-side per-tick hooks (the C# frontend's `AppHost.UpdateFrame` work:
    /// input polling into the hid shared memory). The executor runs
    /// [`Self::tick_hooks`] periodically while the guest runs.
    tick_hooks: TickHooks,
}

impl Drop for ServerManager {
    fn drop(&mut self) {
        self.bump_topology_gen();
    }
}

impl Default for ServerManager {
    fn default() -> Self {
        Self::new()
    }
}

/// The outcome of servicing one request.
///
/// Carries the encoded HIPC reply destined for the guest's message buffer, plus
/// any data destined for a receive buffer in guest memory (e.g. `IStorage::Read`
/// output) that the CPU<->service bridge copies in separately.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ProcessReply {
    /// The encoded HIPC reply packet (for the thread's IPC message buffer),
    /// stored inline up to 256 bytes to avoid per-IPC heap allocations.
    pub reply: ReplyPacket,
    /// Bytes to copy into the request's first receive buffer (empty for the
    /// common case of a command with no out buffer).
    pub recv_data: Vec<u8>,
    /// Bytes to copy into the request's second receive buffer (e.g. the `nvdrv`
    /// `Ioctl3` inline output buffer); empty for the common case.
    pub inline_recv_data: Vec<u8>,
    /// Absolute guest-memory writes the command produced (e.g. `nvdrv`
    /// `SubmitGpfifo` releasing a semaphore); applied by the CPU<->service bridge
    /// after the reply. Empty for the common case.
    pub guest_writes: Vec<(u64, Vec<u8>)>,
    /// Optional guest-thread sleep duration (nanoseconds) requested by a blocking
    /// service command (`ServiceReply::defer_sleep_ns`). Zero for non-blocking IPC.
    pub defer_sleep_ns: u64,
    /// Optional event the calling guest thread should park on off-core after
    /// writing the reply (`ServiceReply::defer_wait_event`).
    pub defer_wait_event: Option<ServiceEvent>,
    /// What the bridge must write over the reply if that wait times out
    /// (`ServiceReply::defer_timeout`).
    pub defer_timeout: Option<TimeoutReply>,
}

/// The encoded alternative to a [`ProcessReply`] whose deferred wait timed out.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct TimeoutReply {
    /// Replaces [`ProcessReply::reply`].
    pub reply: ReplyPacket,
    /// Replaces [`ProcessReply::recv_data`].
    pub recv_data: Vec<u8>,
}

impl ProcessReply {
    /// A reply with no receive-buffer data (the common case).
    #[must_use]
    const fn reply_only(reply: ReplyPacket) -> Self {
        Self {
            reply,
            recv_data: Vec::new(),
            inline_recv_data: Vec::new(),
            guest_writes: Vec::new(),
            defer_sleep_ns: 0,
            defer_wait_event: None,
            defer_timeout: None,
        }
    }
}

impl ServerManager {
    /// Create an empty server manager.
    #[must_use]
    pub fn new() -> Self {
        Self {
            server_id: NEXT_SERVER_ID.fetch_add(1, Ordering::Relaxed),
            topology_gen: AtomicU64::new(1),
            registry: PlRwLock::new(ServerRegistry::new()),
            tick_hooks: TickHooks::default(),
        }
    }

    #[inline]
    fn bump_topology_gen(&self) {
        self.topology_gen.fetch_add(1, Ordering::AcqRel);
    }

    /// Registers a host-side per-tick hook (see the `tick_hooks` field).
    pub fn register_tick_hook(&self, hook: Box<dyn FnMut() + Send>) {
        self.tick_hooks.push(hook);
    }

    /// A shared handle to the registered per-tick hooks, for running them
    /// without exclusive access to this manager.
    #[must_use]
    pub fn tick_hooks(&self) -> TickHooks {
        self.tick_hooks.clone()
    }

    /// Runs every registered per-tick hook. The executor calls this
    /// periodically while the guest runs — the analogue of the C# frontend's
    /// input loop calling `NpadManager.Update` between frames.
    pub fn tick(&self) {
        self.tick_hooks.run();
    }

    /// Whether the event registered under `handle` is currently signalled
    /// (`None` if the handle is not a known event). The HLE analogue of a guest
    /// polling / waiting on the event through `svcWaitSynchronization`.
    #[must_use]
    pub fn event_is_signaled(&self, handle: u32) -> Option<bool> {
        let event = self.registry.read().events.get(&handle).cloned()?;
        Some(event.is_signaled())
    }

    /// The shared readable half of the service event registered under `handle`,
    /// if any. The CPU<->service bridge uses this to register the event in the
    /// guest process's kernel handle table, so the copy handle an IPC reply hands
    /// back resolves through `svcWaitSynchronization`.
    #[must_use]
    pub fn event_readable(
        &self,
        handle: u32,
    ) -> Option<std::sync::Arc<std::sync::Mutex<ryujinx_kernel::threading::event::KReadableEvent>>>
    {
        self.registry
            .read()
            .events
            .get(&handle)
            .map(super::event::ServiceEvent::readable)
    }

    /// Clears the event registered under `handle`, returning whether it existed.
    #[must_use]
    pub fn clear_event(&self, handle: u32) -> bool {
        let Some(event) = self.registry.read().events.get(&handle).cloned() else {
            return false;
        };
        event.clear();
        true
    }

    /// The current bytes of the memory region registered under `handle` (`None`
    /// if it is not a known memory handle). The HLE analogue of a guest mapping
    /// and reading the region.
    #[must_use]
    pub fn read_memory(&self, handle: u32) -> Option<Vec<u8>> {
        let mem = self.registry.read().memories.get(&handle).cloned()?;
        Some(mem.read())
    }

    /// Clones the [`ServiceMemory`] handle registered under `handle`, if any.
    #[must_use]
    pub fn memory(&self, handle: u32) -> Option<ServiceMemory> {
        self.registry.read().memories.get(&handle).cloned()
    }

    /// Forgets the event or memory region registered under `handle`: the bridge
    /// calls this once the guest holds a kernel handle to the event instead, and
    /// `svcCloseHandle` for handles that were never bridged.
    ///
    /// Returns the entry (`None` if the handle is neither) so callers holding
    /// global kernel/address-space locks can drop it after unlocking.
    pub fn take_event_or_memory(&self, handle: u32) -> Option<Box<dyn std::any::Any + Send>> {
        let mut reg = self.registry.write();
        if let Some(event) = reg.events.remove(&handle) {
            return Some(Box::new(event));
        }
        let memory = reg.memories.remove(&handle);
        drop(reg);
        memory.map(|memory| Box::new(memory) as Box<dyn std::any::Any + Send>)
    }

    /// Register singleton `service` under `name` (an up-to-8-character Switch
    /// service name, e.g. `"echo"`).
    pub fn register_service(&mut self, name: &str, service: Box<dyn IpcService>) {
        self.registry
            .get_mut()
            .services
            .insert(service_name(name), ServiceCell::new(service));
        self.bump_topology_gen();
    }

    /// Register a per-session factory under `name`. Each `sm.GetServiceHandle`
    /// call constructs a fresh independent [`IpcService`] instance for the
    /// opened session (used for stateful-per-session services like `nvdrv:*`
    /// and `fsp-srv`).
    pub fn register_service_factory(&mut self, name: &str, factory: ServiceFactory) {
        self.registry
            .get_mut()
            .factories
            .insert(service_name(name), Arc::new(PlMutex::new(factory)));
    }

    /// `true` if a handle refers to a live session (a named service, sub-object,
    /// or domain).
    #[must_use]
    pub fn has_handle(&self, handle: u32) -> bool {
        self.registry.read().sessions.contains_key(&handle)
    }

    /// Resolve a named IPC port to a session handle -- the guest's
    /// `svcConnectToNamedPort`. The HLE host exposes the service-manager port
    /// `"sm:"` (handle [`SM_HANDLE`]); every service is reached through it, so no
    /// other named port exists. Returns `None` for an unknown port.
    #[must_use]
    pub fn connect_to_named_port(name: &str) -> Option<u32> {
        (name == "sm:").then_some(SM_HANDLE)
    }

    /// Assign a fresh session handle to the service named `name`, if registered.
    fn assign_handle_shared(&self, name: u64) -> Option<u32> {
        let factory = {
            let reg = self.registry.read();
            if let Some(factory) = reg.factories.get(&name) {
                Some(Arc::clone(factory))
            } else if reg.services.contains_key(&name) {
                None
            } else {
                return None;
            }
        };
        if let Some(factory) = factory {
            let service = (factory.lock())();
            let mut reg = self.registry.write();
            let slot_id = reg.alloc_object_slot(service);
            let handle = reg.alloc_handle();
            reg.sessions.insert(handle, SessionRef::Object(slot_id));
            drop(reg);
            return Some(handle);
        }
        let mut reg = self.registry.write();
        if !reg.services.contains_key(&name) {
            return None;
        }
        let handle = reg.alloc_handle();
        reg.sessions.insert(handle, SessionRef::Named(name));
        drop(reg);
        Some(handle)
    }

    /// Process a HIPC request sent to `handle`, returning the HIPC reply.
    ///
    /// `handle` [`SM_HANDLE`] is the `sm` port; any other handle routes to the
    /// service its session was opened for.
    ///
    /// # Errors
    ///
    /// Returns [`DispatchError`] if the request packet is malformed, or
    /// [`ServerError`] if the handle/service is unknown.
    #[allow(clippy::needless_pass_by_ref_mut)]
    pub fn process(&mut self, handle: u32, request: &[u8]) -> Result<Vec<u8>, ServerError> {
        self.process_shared(handle, request)
    }

    /// Shared-reference counterpart of [`process`](Self::process), enabling
    /// concurrent IPC calls across independent services from multiple threads.
    ///
    /// # Errors
    ///
    /// Returns [`ServerError`] for an unknown handle/service or a malformed
    /// request, as [`process`](Self::process).
    pub fn process_shared(&self, handle: u32, request: &[u8]) -> Result<Vec<u8>, ServerError> {
        self.process_with_send_buffers_shared(handle, request, Vec::new(), None)
            .map(|r| r.reply.to_vec())
    }

    /// Service a request, returning the encoded HIPC reply **and** any
    /// receive-buffer data (e.g. `IStorage::Read` output) the CPU<->service
    /// bridge must copy into guest memory at the request's receive-buffer
    /// address. [`process`](Self::process) is the reply-only convenience wrapper.
    ///
    /// # Errors
    ///
    /// Returns [`ServerError`] for an unknown handle/service or a malformed
    /// request, as [`process`](Self::process).
    #[allow(clippy::needless_pass_by_ref_mut)]
    pub fn process_collecting(
        &mut self,
        handle: u32,
        request: &[u8],
    ) -> Result<ProcessReply, ServerError> {
        self.process_with_send_buffers_shared(handle, request, Vec::new(), None)
    }

    /// Like [`process_collecting`](Self::process_collecting), but with the request's
    /// `A` send-buffer contents already resolved from guest memory (one entry per
    /// send-buffer descriptor). The CPU<->service bridge resolves these so a
    /// service (e.g. the binder `TransactParcel`'s input parcel) can read its
    /// input buffer; in-process callers with no guest memory use the empty-buffer
    /// wrapper.
    ///
    /// # Errors
    ///
    /// Returns [`ServerError`] for an unknown handle/service or a malformed
    /// request, as [`process`](Self::process).
    #[allow(clippy::needless_pass_by_ref_mut)]
    pub fn process_with_send_buffers(
        &mut self,
        handle: u32,
        request: &[u8],
        send_data: Vec<Vec<u8>>,
        memory: Option<&dyn RequestMemory>,
    ) -> Result<ProcessReply, ServerError> {
        self.process_with_send_buffers_shared(handle, request, send_data, memory)
    }

    /// Shared-reference counterpart of
    /// [`process_with_send_buffers`](Self::process_with_send_buffers).
    ///
    /// # Errors
    ///
    /// Returns [`ServerError`] for an unknown handle/service or a malformed
    /// request, as [`process`](Self::process).
    pub fn process_with_send_buffers_shared(
        &self,
        handle: u32,
        request: &[u8],
        send_data: Vec<Vec<u8>>,
        memory: Option<&dyn RequestMemory>,
    ) -> Result<ProcessReply, ServerError> {
        let mut message = HipcMessage::parse(request).map_err(DispatchError::from)?;
        message.send_data = send_data;
        self.process_message_shared(handle, &mut message, memory)
    }

    /// Like [`process_with_send_buffers`](Self::process_with_send_buffers), for a
    /// caller that already decoded the request, with the resolved send-buffer
    /// contents in [`HipcMessage::send_data`].
    ///
    /// A domain request is unwrapped in place instead of copied: `message` keeps
    /// its kind and buffer descriptors, but its raw data comes back reduced to the
    /// inner CMIF message.
    ///
    /// # Errors
    ///
    /// Returns [`ServerError`] for an unknown handle/service or a malformed
    /// request, as [`process`](Self::process).
    #[allow(clippy::needless_pass_by_ref_mut)]
    pub fn process_message(
        &mut self,
        handle: u32,
        message: &mut HipcMessage,
        memory: Option<&dyn RequestMemory>,
    ) -> Result<ProcessReply, ServerError> {
        self.process_message_shared(handle, message, memory)
    }

    /// Concurrent fine-grained IPC dispatcher using interior-mutable registry
    /// and per-service mutexes.
    ///
    /// Takes `registry.read()` only long enough (~20 ns) to resolve and clone
    /// the target `ServiceCell` (plus any rare `in_objects`), drops
    /// `registry.read()`, locks only the target service's mutex to run
    /// `dispatch_parsed` + `Pending::take_from`, and acquires `registry.write()`
    /// only if `Pending` produced new objects/events/memories to register.
    ///
    /// # Errors
    ///
    /// Returns [`ServerError`] for an unknown handle/service or a malformed
    /// request, as [`process`](Self::process).
    #[allow(clippy::too_many_lines)]
    pub fn process_message_shared(
        &self,
        handle: u32,
        message: &mut HipcMessage,
        memory: Option<&dyn RequestMemory>,
    ) -> Result<ProcessReply, ServerError> {
        if handle == SM_HANDLE {
            return Ok(ProcessReply::reply_only(self.process_sm_shared(message)?));
        }

        // A Close (CommandType.Close, type 2) tears down this session handle and
        // replies Success, mirroring C# `ServerSessionManager.ProcessRequest`.
        // Refcounted objects/domains stay alive while any clone or domain copy
        // still references them and are dropped when the last handle closes.
        if message.kind == HIPC_CLOSE_COMMAND {
            self.close_ipc_session_shared(handle);
            return Ok(ProcessReply::reply_only(encode_reply_packet(
                message.kind,
                &ServiceReply::ok_empty(),
            )));
        }

        // A framework Control request (session management) is serviced by the
        // manager itself, not the target service.
        if is_control_request(message.kind) {
            if !self.has_handle(handle) {
                return Err(ServerError::UnknownHandle);
            }
            return Ok(ProcessReply::reply_only(
                self.process_control_shared(handle, message),
            ));
        }

        // A command whose out-pointer data travels by `C` recv-list needs the
        // reply to carry matching `X` descriptors (see [`reply_pointer_statics`]).
        let reply_statics = reply_pointer_statics(message);

        // Fast path: check the per-thread Weak `ServiceCell` cache BEFORE
        // acquiring `self.registry.read()` so hot repeated IPC calls skip the
        // `RwLock` and `HashMap` lookups completely.
        let topo_gen = self.topology_gen.load(Ordering::Acquire);
        let cached_target = if message.move_handles.is_empty() {
            tls_cache_lookup(self.server_id, topo_gen, handle, 0).and_then(|(domain_id, target)| {
                domain_id.is_none().then_some(ResolvedTarget::Direct {
                    target,
                    in_objects: Vec::new(),
                })
            })
        } else {
            None
        }
        .or_else(|| {
            let header = DomainInHeader::parse(&message.raw_data)?;
            if header.request_type != domain_request::SEND_MESSAGE
                || header.in_object_count != 0
                || header.object_id <= 0
            {
                return None;
            }
            let data_end = DOMAIN_HEADER_SIZE + header.data_size;
            if data_end > message.raw_data.len() {
                return None;
            }
            tls_cache_lookup(self.server_id, topo_gen, handle, header.object_id).and_then(
                |(domain_id, target)| {
                    domain_id.map(|domain_id| ResolvedTarget::DomainSend {
                        domain_id,
                        data_end,
                        target,
                        in_objects: Vec::new(),
                    })
                },
            )
        });

        let resolved = if let Some(cached) = cached_target {
            cached
        } else {
            let (resolved, cache_meta) = {
                let reg = self.registry.read();
                let reg_topo_gen = self.topology_gen.load(Ordering::Acquire);
                let session_ref = *reg
                    .sessions
                    .get(&handle)
                    .ok_or(ServerError::UnknownHandle)?;
                match session_ref {
                    SessionRef::Named(name) => {
                        let target = reg
                            .services
                            .get(&name)
                            .cloned()
                            .ok_or(ServerError::UnknownService)?;
                        let in_objects = reg.resolve_in_objects(&message.move_handles);
                        (
                            ResolvedTarget::Direct { target, in_objects },
                            Some((reg_topo_gen, 0, None)),
                        )
                    }
                    SessionRef::Object(slot_id) => {
                        let target = reg
                            .object_slots
                            .get(&slot_id)
                            .map(|slot| slot.value.clone())
                            .ok_or(ServerError::UnknownHandle)?;
                        let in_objects = reg.resolve_in_objects(&message.move_handles);
                        (
                            ResolvedTarget::Direct { target, in_objects },
                            Some((reg_topo_gen, 0, None)),
                        )
                    }
                    SessionRef::Domain(domain_id) => {
                        let Some(header) = DomainInHeader::parse(&message.raw_data) else {
                            return Ok(domain_status_reply(
                                message.kind,
                                ResultModule::SF_INVALID_HEADER_SIZE,
                                reply_statics,
                            ));
                        };
                        let domain_slot = reg
                            .domain_slots
                            .get(&domain_id)
                            .ok_or(ServerError::UnknownHandle)?;
                        match header.request_type {
                            domain_request::CLOSE => (
                                ResolvedTarget::DomainClose {
                                    domain_id,
                                    object_id: header.object_id,
                                },
                                None,
                            ),
                            domain_request::SEND_MESSAGE => {
                                let data_end = DOMAIN_HEADER_SIZE + header.data_size;
                                let Some(id_bytes) = message
                                    .raw_data
                                    .get(data_end..data_end + header.in_object_count * 4)
                                else {
                                    return Ok(domain_status_reply(
                                        message.kind,
                                        ResultModule::SF_INVALID_HEADER_SIZE,
                                        reply_statics,
                                    ));
                                };
                                let Some(target_obj) =
                                    domain_slot.value.objects.get(&header.object_id).copied()
                                else {
                                    return Ok(domain_status_reply(
                                        message.kind,
                                        ResultModule::SF_TARGET_NOT_FOUND,
                                        reply_statics,
                                    ));
                                };
                                let target = match target_obj {
                                    DomainObject::Named(name) => {
                                        reg.services
                                            .get(&name)
                                            .cloned()
                                            .ok_or(ServerError::UnknownService)?
                                    }
                                    DomainObject::Object(slot_id) => reg
                                        .object_slots
                                        .get(&slot_id)
                                        .map(|slot| slot.value.clone())
                                        .ok_or(ServerError::UnknownHandle)?,
                                };
                                let in_objects = if header.in_object_count == 0 {
                                    Vec::new()
                                } else {
                                    let in_ids: Vec<i32> = id_bytes
                                        .chunks_exact(4)
                                        .map(|id| i32::from_le_bytes([id[0], id[1], id[2], id[3]]))
                                        .collect();
                                    reg.resolve_domain_in_objects(&domain_slot.value, &in_ids)
                                };
                                let meta = (header.object_id > 0).then_some((
                                    reg_topo_gen,
                                    header.object_id,
                                    Some(domain_id),
                                ));
                                (
                                    ResolvedTarget::DomainSend {
                                        domain_id,
                                        data_end,
                                        target,
                                        in_objects,
                                    },
                                    meta,
                                )
                            }
                            _ => {
                                return Ok(domain_status_reply(
                                    message.kind,
                                    ResultModule::SF_INVALID_IN_HEADER,
                                    reply_statics,
                                ));
                            }
                        }
                    }
                }
            };
            if let Some((entry_gen, obj_id, domain_id)) = cache_meta {
                match &resolved {
                    ResolvedTarget::Direct { target, .. }
                    | ResolvedTarget::DomainSend { target, .. } => {
                        tls_cache_store(
                            self.server_id,
                            entry_gen,
                            handle,
                            obj_id,
                            domain_id,
                            target.downgrade(),
                        );
                    }
                    ResolvedTarget::DomainClose { .. } => {}
                }
            }
            resolved
        };

        match resolved {
            ResolvedTarget::Direct { target, in_objects } => {
                let (kind, mut reply, pending) =
                    dispatch_service_cells(&target, &in_objects, message, memory)?;
                let mut move_handles = std::mem::take(&mut reply.move_handles);
                let mut copy_handles = std::mem::take(&mut reply.copy_handles);
                if !pending.is_empty() {
                    self.registry.write().register_pending_handles(
                        pending,
                        &mut move_handles,
                        &mut copy_handles,
                    );
                }
                let defer_timeout = reply.defer_timeout.take().map(|timeout| TimeoutReply {
                    reply: encode_reply_parts(
                        kind,
                        reply.result,
                        &timeout.output,
                        Vec::new(),
                        Vec::new(),
                        reply_statics.clone(),
                    ),
                    recv_data: timeout.recv_data,
                });
                let encoded = encode_reply_parts(
                    kind,
                    reply.result,
                    reply.output_bytes(),
                    copy_handles,
                    move_handles,
                    reply_statics,
                );
                Ok(ProcessReply {
                    reply: encoded,
                    recv_data: reply.recv_data,
                    inline_recv_data: reply.inline_recv_data,
                    guest_writes: reply.guest_writes,
                    defer_sleep_ns: reply.defer_sleep_ns,
                    defer_wait_event: reply.defer_wait_event,
                    defer_timeout,
                })
            }
            ResolvedTarget::DomainClose {
                domain_id,
                object_id,
            } => {
                let released = {
                    let mut reg = self.registry.write();
                    let removed = reg
                        .domain_slots
                        .get_mut(&domain_id)
                        .ok_or(ServerError::UnknownHandle)?
                        .value
                        .objects
                        .remove(&object_id);
                    if removed.is_some() {
                        self.bump_topology_gen();
                    }
                    if let Some(DomainObject::Object(obj_id)) = removed {
                        reg.release_object_slot(obj_id)
                    } else {
                        None
                    }
                };
                drop(released);
                Ok(domain_status_reply(message.kind, 0, reply_statics))
            }
            ResolvedTarget::DomainSend {
                domain_id,
                data_end,
                target,
                in_objects,
            } => {
                let kind = message.kind;
                // Strip the domain framing to leave the inner CMIF message, which
                // keeps ALL the outer message's buffer descriptors and contents,
                // pid, AND copy/move handles (domain commands accept transfer
                // memory / event handles too, e.g. nvdrv::Initialize over a domain).
                message.raw_data.truncate(data_end);
                message.raw_data.drain(..DOMAIN_HEADER_SIZE);
                message.kind = 4;
                let dispatched = dispatch_service_cells(&target, &in_objects, message, memory);
                message.kind = kind;
                let (_, reply, pending) = dispatched?;

                let mut reply = reply;
                let mut move_handles = std::mem::take(&mut reply.move_handles);
                let mut copy_handles = std::mem::take(&mut reply.copy_handles);
                let (out_ids, orphaned) = if pending.is_empty() {
                    (Vec::new(), Vec::new())
                } else {
                    self.registry.write().register_pending_domain(
                        domain_id,
                        pending,
                        &mut move_handles,
                        &mut copy_handles,
                    )
                };
                drop(orphaned);

                let defer_timeout = reply.defer_timeout.take().map(|timeout| TimeoutReply {
                    reply: domain_reply(
                        kind,
                        reply.result,
                        &timeout.output,
                        &[],
                        Vec::new(),
                        Vec::new(),
                        reply_statics.clone(),
                    ),
                    recv_data: timeout.recv_data,
                });
                let encoded = domain_reply(
                    kind,
                    reply.result,
                    reply.output_bytes(),
                    &out_ids,
                    copy_handles,
                    move_handles,
                    reply_statics,
                );
                Ok(ProcessReply {
                    reply: encoded,
                    recv_data: reply.recv_data,
                    inline_recv_data: reply.inline_recv_data,
                    guest_writes: reply.guest_writes,
                    defer_sleep_ns: reply.defer_sleep_ns,
                    defer_wait_event: reply.defer_wait_event,
                    defer_timeout,
                })
            }
        }
    }

    /// Closes a session handle on an incoming IPC `Close` command while keeping
    /// `bump_topology_gen()` linearizable under the registry write lock.
    #[allow(clippy::significant_drop_tightening)]
    fn close_ipc_session_shared(&self, handle: u32) {
        let released = {
            let mut reg = self.registry.write();
            let (closed, released) = reg.close_session(handle);
            if closed {
                reg.closed_by_ipc.insert(handle);
                self.bump_topology_gen();
            }
            released
        };
        drop(released);
    }

    /// Closes a session handle (the guest's `CloseSession` or `svcCloseHandle`).
    #[allow(clippy::needless_pass_by_ref_mut, clippy::significant_drop_tightening)]
    pub fn close_object(&mut self, handle: u32) {
        let released = {
            let mut reg = self.registry.write();
            let (closed, released) = reg.close_session(handle);
            if closed {
                // Publish generation while still holding `reg` so concurrent TLS
                // readers cannot cache a stale handle past close.
                self.bump_topology_gen();
            }
            released
        };
        drop(released);
    }

    /// Closes a session handle if present (returns `true` if a live session or
    /// a handle previously torn down via IPC `Close` was released, or if the
    /// reserved `sm:` handle was closed).
    pub fn close_session_handle(&self, handle: u32) -> bool {
        let (closed, released) = self.take_session_handle_for_close(handle);
        drop(released);
        closed
    }

    /// Removes a session handle from the registry and returns any released
    /// service objects so callers holding global kernel/address-space locks can
    /// drop them (and join any worker threads in `Drop`) after unlocking.
    pub fn take_session_handle_for_close(
        &self,
        handle: u32,
    ) -> (bool, Option<Box<dyn std::any::Any + Send>>) {
        if handle == SM_HANDLE {
            return (true, None);
        }
        let mut reg = self.registry.write();
        let (closed_live, released) = reg.close_session(handle);
        if closed_live {
            self.bump_topology_gen();
        }
        let closed = closed_live || reg.closed_by_ipc.remove(&handle);
        drop(reg);
        let deferred: Option<Box<dyn std::any::Any + Send>> = if released.is_empty() {
            None
        } else {
            Some(Box::new(released))
        };
        (closed, deferred)
    }

    /// Handle a request to the `sm` port itself.
    ///
    /// Modern firmware (incl. 22.1.0) speaks **TIPC** to `sm:` -- the command id is
    /// the HIPC message type minus [`TIPC_COMMAND_BASE`] and there is no CMIF
    /// (`SFCI`) header, the request args follow the headers directly. Older callers
    /// (and the in-tree tests) use CMIF (type 4). Detect by the message type.
    fn process_sm_shared(&self, msg: &HipcMessage) -> Result<ReplyPacket, ServerError> {
        if msg.kind == HIPC_CLOSE_COMMAND {
            return Ok(encode_reply_packet(msg.kind, &ServiceReply::ok_empty()));
        }
        if is_control_request(msg.kind) {
            return Ok(self.process_control_shared(SM_HANDLE, msg));
        }
        if msg.kind >= TIPC_COMMAND_BASE {
            return Ok(self.process_sm_tipc_shared(msg));
        }

        let header = CmifInHeader::parse(&msg.raw_data).map_err(DispatchError::from)?;
        let input = &msg.raw_data[super::cmif::CMIF_HEADER_SIZE..];

        let mut reply = match header.command_id {
            sm_cmd::REGISTER_CLIENT => ServiceReply::ok_empty(),
            sm_cmd::GET_SERVICE_HANDLE => self.sm_get_service_shared(input),
            _ => ServiceReply::err(ResultModule::SM_UNKNOWN_COMMAND),
        };

        let move_handles = std::mem::take(&mut reply.move_handles);
        Ok(encode_reply_parts(
            msg.kind,
            reply.result,
            reply.output_bytes(),
            Vec::new(),
            move_handles,
            Vec::new(),
        ))
    }

    /// Resolve a `GetServiceHandle` for the 8-byte service name in `input`,
    /// returning the session handle as a move handle (or an `sm` error).
    fn sm_get_service_shared(&self, input: &[u8]) -> ServiceReply {
        if input.len() < 8 {
            return ServiceReply::err(ResultModule::SM_INVALID_CLIENT);
        }
        let name = u64::from_le_bytes(input[0..8].try_into().expect("8 bytes"));
        let handle = self.assign_handle_shared(name);
        sm_trace(name, handle);
        handle.map_or_else(
            || ServiceReply::err(ResultModule::SM_NOT_REGISTERED),
            |h| ServiceReply {
                result: 0,
                move_handles: vec![h],
                ..ServiceReply::default()
            },
        )
    }

    /// Handle a TIPC request to the `sm:` port (the modern transport). The command
    /// is `msg.kind - TIPC_COMMAND_BASE`; the response is a HIPC message of type 0
    /// whose data begins with the result code, with any session handle returned as
    /// a move handle.
    fn process_sm_tipc_shared(&self, msg: &HipcMessage) -> ReplyPacket {
        let reply = match u32::from(msg.kind - TIPC_COMMAND_BASE) {
            // RegisterClient/Initialize: the client just registers (its pid arrives
            // via the special header); acknowledge with success.
            sm_cmd::REGISTER_CLIENT => ServiceReply::ok_empty(),
            sm_cmd::GET_SERVICE_HANDLE => self.sm_get_service_shared(&msg.raw_data),
            _ => ServiceReply::err(ResultModule::SM_UNKNOWN_COMMAND),
        };

        // TIPC response: type 0, the result code as the leading data word, then any
        // move handle.
        encode_reply_parts(
            TIPC_COMMAND_BASE,
            reply.result,
            &[],
            Vec::new(),
            reply.move_handles,
            Vec::new(),
        )
    }

    /// Service a framework **Control** (session-management) request -- the
    /// analogue of C# `HipcManager`. These HIPC type-5/7 messages are handled by
    /// the manager itself, not the target service: a fresh session queries its
    /// pointer-buffer capacity or promotes itself to a domain.
    ///
    /// `QueryPointerBufferSize` (see [`POINTER_BUFFER_SIZE`]) and
    /// `ConvertCurrentObjectToDomain` are serviced; the copy/clone commands return
    /// `UnknownCommandType` until a booted guest needs them. The reply echoes the
    /// request's `kind` so the CMIF response stays 16-byte aligned, as the client
    /// expects for the request it sent.
    fn process_control_shared(&self, handle: u32, message: &HipcMessage) -> ReplyPacket {
        let Ok(header) = CmifInHeader::parse(&message.raw_data) else {
            return encode_reply_packet(
                message.kind,
                &ServiceReply::err(ResultModule::HIPC_INVALID_CMIF_REQUEST),
            );
        };
        let input = &message.raw_data[super::cmif::CMIF_HEADER_SIZE..];
        match header.command_id {
            control_cmd::QUERY_POINTER_BUFFER_SIZE => encode_reply_packet(
                message.kind,
                &ServiceReply::ok_inline(&POINTER_BUFFER_SIZE.to_le_bytes()),
            ),
            control_cmd::CONVERT_CURRENT_OBJECT_TO_DOMAIN => {
                self.convert_to_domain_shared(handle, message.kind)
            }
            control_cmd::COPY_FROM_CURRENT_DOMAIN => {
                self.copy_from_domain_shared(handle, message.kind, input)
            }
            // CloneCurrentObject / ...Ex duplicate the session into a fresh
            // handle sharing the same underlying object/domain via refcounting.
            control_cmd::CLONE_CURRENT_OBJECT | control_cmd::CLONE_CURRENT_OBJECT_EX => {
                self.clone_session_shared(handle, message.kind)
            }
            _ => encode_reply_packet(
                message.kind,
                &ServiceReply::err(ResultModule::HIPC_UNKNOWN_COMMAND_TYPE),
            ),
        }
    }

    /// Service `CopyFromCurrentDomain` (control cmd 1): extract an object by
    /// `object_id` from a domain session and return a fresh standalone session
    /// handle to the same refcounted object as a move handle. Mirrors C#
    /// `HipcManager.CopyFromCurrentDomain`.
    fn copy_from_domain_shared(&self, handle: u32, kind: u16, input: &[u8]) -> ReplyPacket {
        if input.len() < 4 {
            return encode_reply_packet(
                kind,
                &ServiceReply::err(ResultModule::HIPC_INVALID_CMIF_REQUEST),
            );
        }
        let object_id = i32::from_le_bytes(input[0..4].try_into().expect("4 bytes"));
        let new_handle = {
            let mut reg = self.registry.write();
            let Some(SessionRef::Domain(domain_id)) = reg.sessions.get(&handle).copied() else {
                return encode_reply_packet(
                    kind,
                    &ServiceReply::err(ResultModule::HIPC_TARGET_NOT_DOMAIN),
                );
            };
            let target = reg
                .domain_slots
                .get(&domain_id)
                .and_then(|slot| slot.value.objects.get(&object_id).copied());
            let Some(target) = target else {
                return encode_reply_packet(
                    kind,
                    &ServiceReply::err(ResultModule::HIPC_DOMAIN_OBJECT_NOT_FOUND),
                );
            };
            let new_ref = match target {
                DomainObject::Named(name) => SessionRef::Named(name),
                DomainObject::Object(slot_id) => {
                    reg.retain_object_slot(slot_id);
                    SessionRef::Object(slot_id)
                }
            };
            let new_handle = reg.alloc_handle();
            reg.sessions.insert(new_handle, new_ref);
            new_handle
        };
        encode_reply_packet(
            kind,
            &ServiceReply {
                result: 0,
                move_handles: vec![new_handle],
                ..ServiceReply::default()
            },
        )
    }

    /// Service `CloneCurrentObject`/`CloneCurrentObjectEx`: hand back a fresh
    /// session handle to the **same** underlying object or domain (returned as a
    /// *move* handle in the reply), incrementing its reference count so closing
    /// either handle never dangles the other. Mirrors C#
    /// `HipcManager.CloneCurrentObject`.
    fn clone_session_shared(&self, handle: u32, kind: u16) -> ReplyPacket {
        let clone_handle = {
            let mut reg = self.registry.write();
            let Some(session_ref) = reg.sessions.get(&handle).copied() else {
                return encode_reply_packet(
                    kind,
                    &ServiceReply::err(ResultModule::HIPC_DOMAIN_OBJECT_NOT_FOUND),
                );
            };
            match session_ref {
                SessionRef::Named(_) => {}
                SessionRef::Object(slot_id) => reg.retain_object_slot(slot_id),
                SessionRef::Domain(domain_id) => reg.retain_domain_slot(domain_id),
            }
            let clone_handle = reg.alloc_handle();
            reg.sessions.insert(clone_handle, session_ref);
            clone_handle
        };
        encode_reply_packet(
            kind,
            &ServiceReply {
                result: 0,
                move_handles: vec![clone_handle],
                ..ServiceReply::default()
            },
        )
    }

    /// Service `ConvertCurrentObjectToDomain`: promote the session at `handle` to
    /// a domain whose object id 1 is the object the handle currently refers to
    /// (a named service or a refcounted object slot), and return that id.
    #[allow(clippy::significant_drop_tightening)]
    fn convert_to_domain_shared(&self, handle: u32, kind: u16) -> ReplyPacket {
        {
            let mut reg = self.registry.write();
            let Some(current) = reg.sessions.get(&handle).copied() else {
                return encode_reply_packet(
                    kind,
                    &ServiceReply::err(ResultModule::HIPC_UNKNOWN_COMMAND_TYPE),
                );
            };
            let domain_obj = match current {
                SessionRef::Named(name) => DomainObject::Named(name),
                SessionRef::Object(slot_id) => DomainObject::Object(slot_id),
                // Already a domain: nothing to convert.
                SessionRef::Domain(_) => {
                    return encode_reply_packet(
                        kind,
                        &ServiceReply::err(ResultModule::HIPC_UNKNOWN_COMMAND_TYPE),
                    );
                }
            };
            // Ownership of `handle`'s reference to `slot_id` transfers directly into
            // the new domain's object id 1 (refcount stays balanced).
            let domain_id = reg.alloc_domain_slot(Domain::new(domain_obj));
            reg.sessions.insert(handle, SessionRef::Domain(domain_id));
            // Publish generation under `reg` write lock before readers can observe
            // the promoted domain handle.
            self.bump_topology_gen();
        }
        // The reserved object id (always 1) is the reply's i32 output.
        encode_reply_packet(kind, &ServiceReply::ok_inline(&1i32.to_le_bytes()))
    }
}

/// The `X` (send-static) descriptors a reply must carry for a request whose
/// out-pointer data travels by `C` recv-list.
///
/// Port of C# `ServerBase` (the block before `IpcCall`): when every `B`
/// receive buffer is a zero placeholder and the request has recv-list
/// descriptors, the response is pre-populated with one pointer descriptor per
/// recv-list entry -- the guest's cmif client locates its out-pointer data
/// through them and fails the whole call when they are missing (Let's Go
/// aborted 2162-0001 in `nn::applet::ReadFromStorage` exactly this way). The
/// data itself is written directly to the client's `C` buffer address, so each
/// descriptor points there.
fn reply_pointer_statics(message: &HipcMessage) -> Vec<HipcStaticDescriptor> {
    if message.recv_list.is_empty()
        || !message.recv_buffers.iter().all(|b| b.address == 0)
        || !matches!(message.kind, 4 | 6)
    {
        return Vec::new();
    }
    message
        .recv_list
        .iter()
        .enumerate()
        .map(|(i, c)| HipcStaticDescriptor {
            address: c.address,
            size: u16::try_from(c.size).unwrap_or(u16::MAX),
            index: u8::try_from(i).unwrap_or(u8::MAX),
        })
        .collect()
}

/// Frame a domain reply carrying only a `result` (and the request's `X`
/// descriptors, see [`reply_pointer_statics`]).
fn domain_status_reply(
    kind: u16,
    result: u32,
    send_statics: Vec<HipcStaticDescriptor>,
) -> ProcessReply {
    ProcessReply::reply_only(domain_reply(
        kind,
        result,
        &[],
        &[],
        Vec::new(),
        Vec::new(),
        send_statics,
    ))
}

/// Frame a domain reply as the client parses it: the 16-byte domain out header
/// (the out-object count), the CMIF response, then the out-object ids.
fn domain_reply(
    kind: u16,
    result: u32,
    output: &[u8],
    out_ids: &[i32],
    copy_handles: Vec<u32>,
    move_handles: Vec<u32>,
    send_statics: Vec<HipcStaticDescriptor>,
) -> ReplyPacket {
    encode_domain_reply_parts(
        kind,
        result,
        output,
        out_ids,
        copy_handles,
        move_handles,
        send_statics,
    )
}

/// A small set of result codes used by the server manager.
struct ResultModule;
impl ResultModule {
    /// Horizon result code: `module | (description << 9)`.
    const fn make(module: u16, description: u16) -> u32 {
        (module as u32) | ((description as u32) << 9)
    }
    /// `sm` (module 21) service not registered.
    const SM_NOT_REGISTERED: u32 = Self::make(21, 1023);
    /// Invalid `sm` (module 21) client request.
    const SM_INVALID_CLIENT: u32 = Self::make(21, 2);
    /// Unknown `sm` (module 21) command.
    const SM_UNKNOWN_COMMAND: u32 = Self::make(21, 1022);
    /// HIPC (module 11) unknown control command type.
    const HIPC_UNKNOWN_COMMAND_TYPE: u32 = Self::make(11, 403);
    /// HIPC (module 11) invalid CMIF request (a malformed control message).
    const HIPC_INVALID_CMIF_REQUEST: u32 = Self::make(11, 420);
    /// HIPC (module 11) `CopyFromCurrentDomain` target is not a domain.
    const HIPC_TARGET_NOT_DOMAIN: u32 = Self::make(11, 491);
    /// HIPC (module 11) the object a clone/copy targeted could not be resolved.
    const HIPC_DOMAIN_OBJECT_NOT_FOUND: u32 = Self::make(11, 492);
    /// sf (module 10) domain header size invalid.
    const SF_INVALID_HEADER_SIZE: u32 = Self::make(10, 202);
    /// sf (module 10) domain in-header invalid (unknown request type).
    const SF_INVALID_IN_HEADER: u32 = Self::make(10, 211);
    /// sf (module 10) domain target object id not found.
    const SF_TARGET_NOT_FOUND: u32 = Self::make(10, 261);
}

/// Errors routing a request through the server manager.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ServerError {
    /// No session is open for the given handle.
    #[error("unknown session handle")]
    UnknownHandle,
    /// The handle's service is no longer registered.
    #[error("unknown service")]
    UnknownService,
    /// The request packet could not be processed.
    #[error("dispatch: {0}")]
    Dispatch(#[from] DispatchError),
}

/// Convenience: a closure-backed [`IpcService`].
pub struct FnService<F>(pub F);
impl<F: FnMut(&ServiceContext) -> ServiceReply + Send> IpcService for FnService<F> {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        (self.0)(ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::{FnService, SM_HANDLE, ServerManager, service_name};
    use crate::sf::cmif::{self, CmifOutHeader};
    use crate::sf::hipc::HipcMessage;
    use crate::sf::service::{ServiceContext, ServiceReply};

    /// Echo service: command 1 returns its `u32` input + 100.
    fn echo(ctx: &ServiceContext) -> ServiceReply {
        if ctx.command_id == 1 {
            let x = u32::from_le_bytes(ctx.input[0..4].try_into().unwrap());
            ServiceReply::ok((x + 100).to_le_bytes().to_vec())
        } else {
            ServiceReply::err(0xF601)
        }
    }

    /// Build a HIPC request packet for `command_id` with `args`.
    fn req(command_id: u32, args: &[u8]) -> Vec<u8> {
        HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(command_id, args),
            ..HipcMessage::default()
        }
        .encode()
    }

    /// Modern firmware speaks TIPC to `sm:`: `Initialize` (type 16) then
    /// `GetServiceHandle` (type 17, the 8-byte service name as the body) returning
    /// the session as a move handle -- the handshake the real 22.1.0 sysmodules do.
    #[test]
    fn tipc_sm_handshake_initialize_then_get_service() {
        use super::TIPC_COMMAND_BASE;

        let mut server = ServerManager::new();
        server.register_service("echo", Box::new(FnService(echo)));

        // TIPC RegisterClient/Initialize (command 0): pid via the special header.
        let init = HipcMessage {
            kind: TIPC_COMMAND_BASE,
            send_pid: Some(0),
            ..HipcMessage::default()
        }
        .encode();
        let reply = HipcMessage::parse(&server.process(SM_HANDLE, &init).expect("init")).unwrap();
        assert_eq!(
            &reply.raw_data[0..4],
            &[0, 0, 0, 0],
            "Initialize succeeds (result 0)"
        );

        // TIPC GetServiceHandle (command 1): the 8-byte name is the request body.
        let get = HipcMessage {
            kind: TIPC_COMMAND_BASE + 1,
            raw_data: service_name("echo").to_le_bytes().to_vec(),
            ..HipcMessage::default()
        }
        .encode();
        let reply = HipcMessage::parse(&server.process(SM_HANDLE, &get).expect("get")).unwrap();
        assert_eq!(
            &reply.raw_data[0..4],
            &[0, 0, 0, 0],
            "GetServiceHandle succeeds"
        );
        assert_eq!(
            reply.move_handles.len(),
            1,
            "the session is returned as a move handle"
        );

        // The returned handle reaches the echo service over a normal CMIF request.
        let handle = reply.move_handles[0];
        let call = req(1, &7u32.to_le_bytes());
        let echo_reply = HipcMessage::parse(&server.process(handle, &call).unwrap()).unwrap();
        let value = u32::from_le_bytes(echo_reply.raw_data[16..20].try_into().unwrap());
        assert_eq!(
            value, 107,
            "echo(7) = 107 through the TIPC-acquired session"
        );
    }

    /// M7.5 [E2E]: guest -> sm.GetServiceHandle("echo") -> service.cmd1 -> reply.
    #[test]
    fn full_ipc_round_trip_through_sm_to_a_service() {
        let mut server = ServerManager::new();

        // Host registers an "echo" service: command 1 returns input + 100.
        server.register_service("echo", Box::new(FnService(echo)));

        // 1) Guest asks sm for a handle to "echo".
        let get = req(1, &service_name("echo").to_le_bytes());
        let sm_reply = server.process(SM_HANDLE, &get).expect("sm reply");
        let sm_msg = HipcMessage::parse(&sm_reply).unwrap();
        assert_eq!(CmifOutHeader::parse(&sm_msg.raw_data).unwrap().result, 0);
        let echo_handle = sm_msg.move_handles[0];
        assert!(server.has_handle(echo_handle));

        // 2) Guest sends command 1 to the echo service via that handle.
        let call = req(1, &7u32.to_le_bytes());
        let reply = server.process(echo_handle, &call).expect("service reply");
        let msg = HipcMessage::parse(&reply).unwrap();
        assert_eq!(CmifOutHeader::parse(&msg.raw_data).unwrap().result, 0);
        let value = u32::from_le_bytes(msg.raw_data[16..20].try_into().unwrap());
        assert_eq!(
            value, 107,
            "echo service computed 7 + 100 over the full IPC path"
        );
    }

    #[test]
    fn get_handle_for_unregistered_service_errors() {
        let mut server = ServerManager::new();
        let get = req(1, &service_name("nope").to_le_bytes());
        let reply = server.process(SM_HANDLE, &get).unwrap();
        let msg = HipcMessage::parse(&reply).unwrap();
        assert_ne!(CmifOutHeader::parse(&msg.raw_data).unwrap().result, 0);
        assert_eq!(msg.move_handles, [] as [u32; 0]);
    }

    #[test]
    fn unknown_handle_is_an_error() {
        let mut server = ServerManager::new();
        assert!(server.process(0x9999, &req(1, &[])).is_err());
    }

    /// A HIPC Close (type 2) on a session acks Success and tears the session down,
    /// mirroring C# `ServerSessionManager.ProcessRequest`. A client's `hipcClose`
    /// sends this before dropping its handle; returning an error would make the
    /// client's `nn::sf` layer abort (the `pl:u` boot regression).
    #[test]
    fn close_request_acks_and_drops_the_session() {
        let mut server = ServerManager::new();
        server.register_service("echo", Box::new(FnService(echo)));
        let handle = HipcMessage::parse(
            &server
                .process(SM_HANDLE, &req(1, &service_name("echo").to_le_bytes()))
                .unwrap(),
        )
        .unwrap()
        .move_handles[0];

        // The session answers commands (echo handles command 1), then a Close
        // acks Success.
        assert_eq!(
            CmifOutHeader::parse(
                &HipcMessage::parse(
                    &server
                        .process(handle, &req(1, &7u32.to_le_bytes()))
                        .unwrap()
                )
                .unwrap()
                .raw_data
            )
            .unwrap()
            .result,
            0
        );
        let close = HipcMessage {
            kind: 2,
            ..HipcMessage::default()
        }
        .encode();
        let reply = server.process(handle, &close).expect("close acked");
        assert_eq!(
            CmifOutHeader::parse(&HipcMessage::parse(&reply).unwrap().raw_data)
                .unwrap()
                .result,
            0
        );
        // After Close the session is gone: further requests fail as an unknown handle.
        assert!(
            server
                .process(handle, &req(1, &7u32.to_le_bytes()))
                .is_err()
        );
    }

    /// Build a HIPC framework **Control** request (type 7, `ControlWithContext`).
    fn control_req(command_id: u32) -> Vec<u8> {
        HipcMessage {
            kind: 7,
            raw_data: cmif::build_request(command_id, &[]),
            ..HipcMessage::default()
        }
        .encode()
    }

    /// A Control `QueryPointerBufferSize` (type 7, command 3) on a session is
    /// serviced by the framework, not the target service: it returns success and
    /// the pointer-buffer size even though the `echo` service has no command 3.
    #[test]
    fn control_query_pointer_buffer_size_is_serviced_by_the_framework() {
        let mut server = ServerManager::new();
        server.register_service("echo", Box::new(FnService(echo)));
        let handle = HipcMessage::parse(
            &server
                .process(SM_HANDLE, &req(1, &service_name("echo").to_le_bytes()))
                .unwrap(),
        )
        .unwrap()
        .move_handles[0];

        let reply = server
            .process(handle, &control_req(3))
            .expect("control reply");
        let msg = HipcMessage::parse(&reply).unwrap();
        assert_eq!(
            CmifOutHeader::parse(&msg.raw_data).unwrap().result,
            0,
            "QueryPointerBufferSize ok"
        );
        let size = u16::from_le_bytes(msg.raw_data[16..18].try_into().unwrap());
        assert_eq!(
            size,
            super::POINTER_BUFFER_SIZE,
            "reports the pointer-buffer size"
        );
        // Must be the faithful C# `ServerBase` value (`0x8000`), not `0`: a `0`
        // makes the client SDK reject any pointer-buffer command with
        // `InsufficientPointerTransferBuffer`, which aborted retail boots.
        assert_eq!(
            size, 0x8000,
            "matches the firmware-faithful pointer-buffer size"
        );
    }

    /// An unknown Control command returns HIPC `UnknownCommandType` (and is not
    /// routed to the target service), while `CopyFromCurrentDomain` on a
    /// non-domain session returns `TargetNotDomain`.
    #[test]
    fn unimplemented_control_command_returns_unknown_command_type() {
        let mut server = ServerManager::new();
        server.register_service("echo", Box::new(FnService(echo)));
        let handle = HipcMessage::parse(
            &server
                .process(SM_HANDLE, &req(1, &service_name("echo").to_le_bytes()))
                .unwrap(),
        )
        .unwrap()
        .move_handles[0];

        let not_dom = server
            .process(handle, &control_req(1))
            .expect("control reply");
        let not_dom_msg = HipcMessage::parse(&not_dom).unwrap();
        assert_eq!(
            CmifOutHeader::parse(&not_dom_msg.raw_data).unwrap().result,
            super::ResultModule::HIPC_TARGET_NOT_DOMAIN,
        );

        let reply = server
            .process(handle, &control_req(99))
            .expect("control reply");
        let msg = HipcMessage::parse(&reply).unwrap();
        assert_eq!(
            CmifOutHeader::parse(&msg.raw_data).unwrap().result,
            super::ResultModule::HIPC_UNKNOWN_COMMAND_TYPE,
        );
    }

    /// A Control request to a handle with no open session is an error (the session
    /// must exist even though the command is framework-serviced).
    #[test]
    fn control_request_on_unknown_handle_errors() {
        let mut server = ServerManager::new();
        assert!(server.process(0x9999, &control_req(3)).is_err());
    }

    /// `process_with_send_buffers` makes the resolved `A` send-buffer contents
    /// available to the service through `ctx.request.send_data` -- the input
    /// analogue of the receive-buffer bridge.
    #[test]
    fn send_buffer_contents_reach_the_service() {
        use crate::sf::hipc::HipcBufferDescriptor;
        use crate::sf::service::IpcService;

        // A service that echoes its first send buffer back as receive-buffer data.
        struct Echoer;
        impl IpcService for Echoer {
            fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
                let data = ctx.request.send_data.first().cloned().unwrap_or_default();
                ServiceReply {
                    recv_data: data,
                    ..ServiceReply::ok(vec![])
                }
            }
        }

        let mut server = ServerManager::new();
        server.register_service("echo", Box::new(Echoer));
        let handle = handle_for(&mut server, "echo");

        // A request declaring one send buffer; its bytes are supplied separately
        // (as the CPU<->service bridge resolves them from guest memory).
        let request = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(0, &[]),
            send_buffers: vec![HipcBufferDescriptor {
                address: 0x1000,
                size: 4,
                mode: 0,
            }],
            ..HipcMessage::default()
        }
        .encode();
        let payload = vec![0xAAu8, 0xBB, 0xCC, 0xDD];
        let out = server
            .process_with_send_buffers(handle, &request, vec![payload.clone()], None)
            .expect("dispatch");
        assert_eq!(
            out.recv_data, payload,
            "the send buffer reached the service"
        );
    }

    /// `CloneCurrentObjectEx` (control command 4) hands back a fresh *move* handle
    /// to the **same** service object: both handles dispatch to the one `echo`.
    #[test]
    fn control_clone_current_object_returns_a_second_handle_to_the_same_service() {
        let mut server = ServerManager::new();
        server.register_service("echo", Box::new(FnService(echo)));
        let handle = handle_for(&mut server, "echo");

        // Clone (command 4): success, with the new handle in the move list.
        let reply = server
            .process(handle, &control_req(4))
            .expect("control reply");
        let msg = HipcMessage::parse(&reply).unwrap();
        assert_eq!(
            CmifOutHeader::parse(&msg.raw_data).unwrap().result,
            0,
            "clone ok"
        );
        let clone = msg.move_handles[0];
        assert_ne!(clone, handle, "a distinct handle");

        // Both the original and the clone reach the echo service (command 1: +100).
        for h in [handle, clone] {
            let out = server.process(h, &req(1, &7u32.to_le_bytes())).unwrap();
            let raw = HipcMessage::parse(&out).unwrap().raw_data;
            assert_eq!(CmifOutHeader::parse(&raw).unwrap().result, 0);
            assert_eq!(u32::from_le_bytes(raw[16..20].try_into().unwrap()), 107);
        }
    }

    /// Cloning a **sub-object** session hands back a fresh handle aliased to the
    /// same object (matching C# `ServiceObjectHolder.Clone`): both dispatch to the
    /// one object, and closing the clone leaves the original working. A retail boot
    /// clones a sub-object early; rejecting it (the old behaviour) aborted the game.
    #[test]
    fn control_clone_of_a_sub_object_handle_shares_the_object() {
        let mut server = ServerManager::new();
        let object_handle = server
            .registry
            .get_mut()
            .register_object(Box::new(FnService(echo)));

        // Clone (command 4): success, with a distinct handle.
        let reply = server
            .process(object_handle, &control_req(4))
            .expect("control reply");
        let msg = HipcMessage::parse(&reply).unwrap();
        assert_eq!(
            CmifOutHeader::parse(&msg.raw_data).unwrap().result,
            0,
            "clone ok"
        );
        let clone = msg.move_handles[0];
        assert_ne!(clone, object_handle, "a distinct handle");

        // Both the original and the clone reach the same object (echo cmd 1: +100).
        for h in [object_handle, clone] {
            let raw = HipcMessage::parse(&server.process(h, &req(1, &7u32.to_le_bytes())).unwrap())
                .unwrap()
                .raw_data;
            assert_eq!(u32::from_le_bytes(raw[16..20].try_into().unwrap()), 107);
        }

        // Closing the clone (HIPC type 2) drops only the alias; the original works.
        let close_msg = HipcMessage {
            kind: 2,
            ..HipcMessage::default()
        }
        .encode();
        assert_eq!(
            CmifOutHeader::parse(
                &HipcMessage::parse(&server.process(clone, &close_msg).unwrap())
                    .unwrap()
                    .raw_data
            )
            .unwrap()
            .result,
            0
        );
        assert!(
            server.process(clone, &req(1, &7u32.to_le_bytes())).is_err(),
            "clone handle gone"
        );
        let raw = HipcMessage::parse(
            &server
                .process(object_handle, &req(1, &7u32.to_le_bytes()))
                .unwrap(),
        )
        .unwrap()
        .raw_data;
        assert_eq!(
            u32::from_le_bytes(raw[16..20].try_into().unwrap()),
            107,
            "original still works"
        );
    }

    /// Resolve a service handle through `sm`.
    fn handle_for(server: &mut ServerManager, name: &str) -> u32 {
        HipcMessage::parse(
            &server
                .process(SM_HANDLE, &req(1, &service_name(name).to_le_bytes()))
                .unwrap(),
        )
        .unwrap()
        .move_handles[0]
    }

    /// Build a domain `SendMessage` request: the 16-byte domain header (targeting
    /// `object_id`) then the inner CMIF request.
    fn domain_send(object_id: i32, command_id: u32, args: &[u8]) -> Vec<u8> {
        let inner = cmif::build_request(command_id, args);
        let mut raw = vec![0u8; super::DOMAIN_HEADER_SIZE];
        raw[0] = super::domain_request::SEND_MESSAGE;
        raw[2..4].copy_from_slice(&u16::try_from(inner.len()).unwrap().to_le_bytes());
        raw[4..8].copy_from_slice(&object_id.to_le_bytes());
        raw.extend_from_slice(&inner);
        HipcMessage {
            kind: 4,
            raw_data: raw,
            ..HipcMessage::default()
        }
        .encode()
    }

    /// A domain request whose out-pointer data travels by `C` recv-list (a zero
    /// `B` placeholder) gets the recv-list carried into the inner message AND a
    /// matching `X` (send-static) descriptor on the reply -- the guest's cmif
    /// client locates its out-pointer data through it (C# `ServerBase`
    /// pre-populates `response.PtrBuff`; missing descriptors aborted Let's Go's
    /// `nn::applet::ReadFromStorage` with 2162-0001).
    #[test]
    fn domain_reply_carries_pointer_statics_for_recv_list_requests() {
        use crate::sf::hipc::{HipcBufferDescriptor, HipcRecvListDescriptor};

        /// Replies 4 bytes of receive-buffer data sized by the effective out buffer.
        fn pointer_reply(ctx: &ServiceContext) -> ServiceReply {
            assert_eq!(
                ctx.request.out_buffer(0),
                Some((0x100c_2ff1a0, 0x88)),
                "the C recv-list rides into the inner domain message"
            );
            ServiceReply {
                recv_data: vec![0xAA; 0x88],
                ..ServiceReply::ok(vec![])
            }
        }

        let mut server = ServerManager::new();
        server.register_service("ptr", Box::new(FnService(pointer_reply)));
        let handle = handle_for(&mut server, "ptr");
        server.process(handle, &control_req(0)).unwrap(); // convert to domain

        // Rebuild the domain request with a zero-B placeholder + C descriptor.
        let mut message = HipcMessage::parse(&domain_send(1, 11, &0u64.to_le_bytes())).unwrap();
        message.recv_buffers = vec![HipcBufferDescriptor {
            address: 0,
            size: 0,
            mode: 0,
        }];
        message.recv_list = vec![HipcRecvListDescriptor {
            address: 0x100c_2ff1a0,
            size: 0x88,
        }];
        let out = server
            .process_collecting(handle, &message.encode())
            .unwrap();

        let reply = HipcMessage::parse(&out.reply).unwrap();
        assert_eq!(reply.send_statics.len(), 1, "one X descriptor per C entry");
        assert_eq!(reply.send_statics[0].address, 0x100c_2ff1a0);
        assert_eq!(reply.send_statics[0].size, 0x88);
        assert_eq!(reply.send_statics[0].index, 0);
        assert_eq!(
            out.recv_data,
            vec![0xAA; 0x88],
            "the payload rides recv_data"
        );
        let cmif = &reply.raw_data[super::DOMAIN_HEADER_SIZE..];
        assert_eq!(CmifOutHeader::parse(cmif).unwrap().result, 0);
    }

    /// A decoded request dispatches without being copied, and keeps the kind and
    /// descriptors the CPU<->service bridge reads afterward.
    #[test]
    fn process_message_unwraps_a_domain_request_in_place() {
        use crate::sf::hipc::HipcBufferDescriptor;

        fn check_buffer(ctx: &ServiceContext) -> ServiceReply {
            assert_eq!(ctx.request.kind, 4);
            assert_eq!(ctx.request.send_data, vec![vec![7u8; 32]]);
            assert_eq!(ctx.request.copy_handles, vec![0x1234]);
            ServiceReply::ok(ctx.input[..4].to_vec())
        }

        let mut server = ServerManager::new();
        server.register_service("buf", Box::new(FnService(check_buffer)));
        let handle = handle_for(&mut server, "buf");
        server.process(handle, &control_req(0)).unwrap(); // convert to domain

        let mut message = HipcMessage::parse(&domain_send(1, 3, &9u32.to_le_bytes())).unwrap();
        message.kind = 6; // RequestWithContext
        message.copy_handles = vec![0x1234];
        message.recv_buffers = vec![HipcBufferDescriptor {
            address: 0x9000,
            size: 0x40,
            mode: 0,
        }];
        message.send_data = vec![vec![7u8; 32]];
        let out = server.process_message(handle, &mut message, None).unwrap();

        assert_eq!(message.kind, 6);
        assert_eq!(message.out_buffer(0), Some((0x9000, 0x40)));
        let reply = HipcMessage::parse(&out.reply).unwrap();
        assert_eq!(reply.kind, 6);
        let cmif = &reply.raw_data[super::DOMAIN_HEADER_SIZE..];
        assert_eq!(CmifOutHeader::parse(cmif).unwrap().result, 0);
        assert_eq!(&cmif[16..20], &9u32.to_le_bytes());
    }

    /// Tick hooks run through a shared handle while the manager is borrowed.
    #[test]
    fn tick_hooks_run_without_the_manager() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU32, Ordering};

        let ticks = Arc::new(AtomicU32::new(0));
        let mut server = ServerManager::new();
        let hooks = server.tick_hooks();
        let counter = Arc::clone(&ticks);
        server.register_tick_hook(Box::new(move || {
            counter.fetch_add(1, Ordering::Relaxed);
        }));
        let busy = &mut server;
        hooks.run();
        busy.tick();
        assert_eq!(ticks.load(Ordering::Relaxed), 2);
    }

    /// Build a domain `Close` request releasing `object_id`.
    fn domain_close(object_id: i32) -> Vec<u8> {
        let mut raw = vec![0u8; super::DOMAIN_HEADER_SIZE];
        raw[0] = super::domain_request::CLOSE;
        raw[4..8].copy_from_slice(&object_id.to_le_bytes());
        HipcMessage {
            kind: 4,
            raw_data: raw,
            ..HipcMessage::default()
        }
        .encode()
    }

    /// The CMIF response of a domain reply lives after the 16-byte domain out
    /// header; return `(result, the bytes after the CMIF out-header)`.
    fn parse_domain_reply(reply: &[u8]) -> (u32, Vec<u8>) {
        let msg = HipcMessage::parse(reply).unwrap();
        let cmif = &msg.raw_data[super::DOMAIN_HEADER_SIZE..];
        (
            CmifOutHeader::parse(cmif).unwrap().result,
            cmif[cmif::CMIF_HEADER_SIZE..].to_vec(),
        )
    }

    /// After `ConvertCurrentObjectToDomain`, the session is a domain whose object
    /// id 1 is the original service: a domain `SendMessage` to id 1 reaches it.
    #[test]
    fn converted_domain_dispatches_to_the_original_object() {
        let mut server = ServerManager::new();
        server.register_service("echo", Box::new(FnService(echo)));
        let handle = handle_for(&mut server, "echo");

        // ConvertCurrentObjectToDomain (control command 0) returns object id 1.
        let conv = HipcMessage::parse(&server.process(handle, &control_req(0)).unwrap()).unwrap();
        assert_eq!(CmifOutHeader::parse(&conv.raw_data).unwrap().result, 0);
        let object_id = i32::from_le_bytes(conv.raw_data[16..20].try_into().unwrap());
        assert_eq!(object_id, 1, "the converted object takes id 1");

        // A domain request to object id 1 reaches the echo service.
        let (result, out) = parse_domain_reply(
            &server
                .process(handle, &domain_send(1, 1, &7u32.to_le_bytes()))
                .unwrap(),
        );
        assert_eq!(result, 0);
        assert_eq!(
            u32::from_le_bytes(out[0..4].try_into().unwrap()),
            107,
            "echo(7) over the domain"
        );
    }

    /// A domain command that vends a sub-object registers it as a new domain
    /// object id (returned in the reply), reachable by a later domain request;
    /// `Close` then releases it.
    #[test]
    fn domain_vended_object_gets_an_id_and_can_be_closed() {
        use crate::sf::service::IpcService;

        /// A leaf object: command 1 returns `0xCAFE`.
        struct Leaf;
        impl IpcService for Leaf {
            fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
                assert_eq!(ctx.command_id, 1);
                ServiceReply::ok(0xCAFEu32.to_le_bytes().to_vec())
            }
        }
        /// A vendor: command 1 vends a `Leaf` sub-object.
        struct Vendor {
            pending: Vec<Box<dyn IpcService>>,
        }
        impl IpcService for Vendor {
            fn dispatch(&mut self, _ctx: &ServiceContext) -> ServiceReply {
                self.pending.push(Box::new(Leaf));
                ServiceReply::ok(vec![])
            }
            fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
                std::mem::take(&mut self.pending)
            }
        }

        let mut server = ServerManager::new();
        server.register_service("vend", Box::new(Vendor { pending: vec![] }));
        let handle = handle_for(&mut server, "vend");
        server.process(handle, &control_req(0)).unwrap(); // convert to domain

        // The vend command's out-object becomes a new domain object id.
        let reply = server.process(handle, &domain_send(1, 1, &[])).unwrap();
        let msg = HipcMessage::parse(&reply).unwrap();
        let out_count = u32::from_le_bytes(msg.raw_data[0..4].try_into().unwrap());
        assert_eq!(out_count, 1, "one out object");
        // The out-object id follows the CMIF response (no output args here).
        let id_off = super::DOMAIN_HEADER_SIZE + cmif::CMIF_HEADER_SIZE;
        let leaf_id = i32::from_le_bytes(msg.raw_data[id_off..id_off + 4].try_into().unwrap());
        assert_eq!(leaf_id, 2, "the vended object takes the next domain id");

        // The vended object is reachable at its domain id.
        let (result, out) = parse_domain_reply(
            &server
                .process(handle, &domain_send(leaf_id, 1, &[]))
                .unwrap(),
        );
        assert_eq!(result, 0);
        assert_eq!(u32::from_le_bytes(out[0..4].try_into().unwrap()), 0xCAFE);

        // Close it, then a request to it reports the target is gone.
        server.process(handle, &domain_close(leaf_id)).unwrap();
        let (result, _) = parse_domain_reply(
            &server
                .process(handle, &domain_send(leaf_id, 1, &[]))
                .unwrap(),
        );
        assert_eq!(result, super::ResultModule::SF_TARGET_NOT_FOUND);
    }

    /// A command that vends a [`ServiceEvent`] gets a real, queryable handle back
    /// (not a placeholder): the server registers the event, hands it back as a
    /// copy handle, and the service's host-side signal is observable through it.
    #[test]
    fn vended_events_become_real_queryable_handles() {
        use crate::sf::event::ServiceEvent;
        use crate::sf::service::IpcService;

        struct EventVendor {
            event: ServiceEvent,
            pending: Vec<ServiceEvent>,
        }
        impl IpcService for EventVendor {
            fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
                if ctx.command_id == 1 {
                    self.pending.push(self.event.clone());
                    ServiceReply::ok(vec![])
                } else {
                    ServiceReply::err(0xF601)
                }
            }
            fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
                std::mem::take(&mut self.pending)
            }
        }

        let event = ServiceEvent::new();
        let mut server = ServerManager::new();
        server.register_service(
            "evt",
            Box::new(EventVendor {
                event: event.clone(),
                pending: Vec::new(),
            }),
        );

        // Open the service, then fetch the event handle (returned as a copy handle).
        let get = req(1, &service_name("evt").to_le_bytes());
        let svc_handle = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];
        let reply = server.process(svc_handle, &req(1, &[])).unwrap();
        let event_handle = HipcMessage::parse(&reply).unwrap().copy_handles[0];

        // The handle is a real, queryable event: unsignalled, then the service
        // signals it host-side and the query reflects it, and it can be cleared.
        assert_eq!(server.event_is_signaled(event_handle), Some(false));
        event.signal();
        assert_eq!(server.event_is_signaled(event_handle), Some(true));
        assert!(server.clear_event(event_handle));
        assert_eq!(server.event_is_signaled(event_handle), Some(false));
        // An unknown handle is not an event.
        assert_eq!(server.event_is_signaled(0xDEAD), None);

        // Once taken, neither is this one; the service keeps its own half.
        assert!(server.take_event_or_memory(event_handle).is_some());
        assert_eq!(server.event_is_signaled(event_handle), None);
        assert!(server.take_event_or_memory(event_handle).is_none());
        event.signal();
        assert!(event.is_signaled());
    }

    /// Requesting and closing events and memory regions over and over leaves no
    /// entries behind.
    #[test]
    fn taken_events_and_memories_do_not_accumulate() {
        use std::sync::Arc;

        use crate::sf::event::ServiceEvent;
        use crate::sf::memory::{MemorySource, ServiceMemory};
        use crate::sf::service::IpcService;

        struct Region;
        impl MemorySource for Region {
            fn read(&self) -> Vec<u8> {
                vec![0; 16]
            }
        }

        struct Vendor;
        impl IpcService for Vendor {
            fn dispatch(&mut self, _ctx: &ServiceContext) -> ServiceReply {
                ServiceReply::ok(vec![])
            }
            fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
                vec![ServiceEvent::new()]
            }
            fn take_pending_memories(&mut self) -> Vec<ServiceMemory> {
                vec![ServiceMemory::shared(Arc::new(Region))]
            }
        }

        let mut server = ServerManager::new();
        server.register_service("vend", Box::new(Vendor));
        let get = req(1, &service_name("vend").to_le_bytes());
        let session = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];
        for _ in 0..1000 {
            let reply = server.process(session, &req(1, &[])).unwrap();
            let handles = HipcMessage::parse(&reply).unwrap().copy_handles;
            assert_eq!(handles.len(), 2);
            for handle in handles {
                assert!(server.take_event_or_memory(handle).is_some());
            }
            assert!(server.registry.read().events.is_empty());
            assert!(server.registry.read().memories.is_empty());
        }
    }

    /// A child sub-object: command 1 returns `0xC0DE`.
    struct Child;
    impl crate::sf::service::IpcService for Child {
        fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
            if ctx.command_id == 1 {
                ServiceReply::ok(0xC0DEu32.to_le_bytes().to_vec())
            } else {
                ServiceReply::err(0xF601)
            }
        }
    }

    /// A parent service whose command 1 creates a `Child` sub-object.
    #[derive(Default)]
    struct Parent {
        pending: Vec<Box<dyn crate::sf::service::IpcService>>,
    }
    impl crate::sf::service::IpcService for Parent {
        fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
            if ctx.command_id == 1 {
                self.pending.push(Box::new(Child));
                ServiceReply::ok(vec![])
            } else {
                ServiceReply::err(0xF601)
            }
        }
        fn take_pending_objects(&mut self) -> Vec<Box<dyn crate::sf::service::IpcService>> {
            std::mem::take(&mut self.pending)
        }
    }

    #[test]
    fn command_returns_a_sub_object_routed_by_its_own_handle() {
        let mut server = ServerManager::new();
        server.register_service("parent", Box::new(Parent::default()));

        // Open a session to the parent.
        let get = req(1, &service_name("parent").to_le_bytes());
        let sm_reply = server.process(SM_HANDLE, &get).unwrap();
        let parent_handle = HipcMessage::parse(&sm_reply).unwrap().move_handles[0];

        // Parent command 1 returns a child sub-object as a move handle.
        let reply = server.process(parent_handle, &req(1, &[])).unwrap();
        let child_handle = HipcMessage::parse(&reply).unwrap().move_handles[0];
        assert_ne!(child_handle, parent_handle);
        assert!(server.has_handle(child_handle));

        // Requests routed to the child handle hit the child object.
        let child_reply = server.process(child_handle, &req(1, &[])).unwrap();
        let msg = HipcMessage::parse(&child_reply).unwrap();
        assert_eq!(CmifOutHeader::parse(&msg.raw_data).unwrap().result, 0);
        assert_eq!(
            u32::from_le_bytes(msg.raw_data[16..20].try_into().unwrap()),
            0xC0DE
        );

        // Closing the child handle drops it.
        server.close_object(child_handle);
        assert!(!server.has_handle(child_handle));
    }

    /// A sub-object carrying a value, exposed as an input object via `as_any`.
    struct ValueObject(u32);
    impl crate::sf::service::IpcService for ValueObject {
        fn dispatch(&mut self, _ctx: &ServiceContext) -> ServiceReply {
            ServiceReply::ok(vec![])
        }
        fn as_any(&self) -> Option<&dyn std::any::Any> {
            Some(self)
        }
    }

    /// A service whose command 1 creates a `ValueObject(0xBEEF)` sub-object.
    #[derive(Default)]
    struct ValueProvider {
        pending: Vec<Box<dyn crate::sf::service::IpcService>>,
    }
    impl crate::sf::service::IpcService for ValueProvider {
        fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
            if ctx.command_id == 1 {
                self.pending.push(Box::new(ValueObject(0xBEEF)));
                ServiceReply::ok(vec![])
            } else {
                ServiceReply::err(0xF601)
            }
        }
        fn take_pending_objects(&mut self) -> Vec<Box<dyn crate::sf::service::IpcService>> {
            std::mem::take(&mut self.pending)
        }
    }

    /// A service whose command returns the value of its first input object.
    struct ValueReader;
    impl crate::sf::service::IpcService for ValueReader {
        fn dispatch(&mut self, _ctx: &ServiceContext) -> ServiceReply {
            ServiceReply::err(0xF601) // no input object provided
        }
        fn dispatch_with_in_objects(
            &mut self,
            _ctx: &ServiceContext,
            in_objects: &[&dyn crate::sf::service::IpcService],
        ) -> ServiceReply {
            let value = in_objects
                .first()
                .and_then(|object| object.as_any())
                .and_then(|any| any.downcast_ref::<ValueObject>())
                .map_or(0, |object| object.0);
            ServiceReply::ok(value.to_le_bytes().to_vec())
        }
    }

    fn open(server: &mut ServerManager, name: &str) -> u32 {
        let get = req(1, &service_name(name).to_le_bytes());
        HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0]
    }

    #[test]
    fn input_object_is_resolved_and_read_through_the_server() {
        let mut server = ServerManager::new();
        server.register_service("provider", Box::new(ValueProvider::default()));
        server.register_service("reader", Box::new(ValueReader));

        // The provider creates a value sub-object (registered under its handle).
        let provider_handle = open(&mut server, "provider");
        let create = server.process(provider_handle, &req(1, &[])).unwrap();
        let object_handle = HipcMessage::parse(&create).unwrap().move_handles[0];

        // Call the reader, passing the value object as an input (move) handle.
        let reader_handle = open(&mut server, "reader");
        let call = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(0, &[]),
            move_handles: vec![object_handle],
            ..HipcMessage::default()
        }
        .encode();
        let reply = server.process(reader_handle, &call).unwrap();
        let msg = HipcMessage::parse(&reply).unwrap();
        // The reader downcast the input object and returned its value.
        assert_eq!(
            u32::from_le_bytes(msg.raw_data[16..20].try_into().unwrap()),
            0xBEEF
        );
    }

    #[test]
    fn service_factory_isolates_per_session_state() {
        #[derive(Default)]
        struct CounterService(u32);
        impl crate::sf::service::IpcService for CounterService {
            fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
                if ctx.command_id == 0 {
                    self.0 += 1;
                    ServiceReply::ok(self.0.to_le_bytes().to_vec())
                } else {
                    ServiceReply::err(0xF601)
                }
            }
        }

        let mut server = ServerManager::new();
        server.register_service_factory("cnt", Box::new(|| Box::new(CounterService::default())));

        let h1 = open(&mut server, "cnt");
        let h2 = open(&mut server, "cnt");

        let read_u32 = |srv: &mut ServerManager, h: u32| {
            let r = srv.process(h, &req(0, &[])).unwrap();
            let msg = HipcMessage::parse(&r).unwrap();
            u32::from_le_bytes(msg.raw_data[16..20].try_into().unwrap())
        };

        assert_eq!(read_u32(&mut server, h1), 1);
        assert_eq!(read_u32(&mut server, h1), 2);
        // Second session has its own independent state starting at 1!
        assert_eq!(read_u32(&mut server, h2), 1);
    }

    #[test]
    fn clone_current_object_survives_closing_canonical_handle() {
        #[derive(Default)]
        struct CounterService(u32);
        impl crate::sf::service::IpcService for CounterService {
            fn dispatch(&mut self, _ctx: &ServiceContext) -> ServiceReply {
                self.0 += 1;
                ServiceReply::ok(self.0.to_le_bytes().to_vec())
            }
        }

        let mut server = ServerManager::new();
        server.register_service_factory("cnt", Box::new(|| Box::new(CounterService::default())));
        let h1 = open(&mut server, "cnt");

        // Clone h1 -> h2 sharing the SAME CounterService.
        let clone_reply = server.process(h1, &control_req(2)).unwrap();
        let h2 = HipcMessage::parse(&clone_reply).unwrap().move_handles[0];

        let read_u32 = |srv: &mut ServerManager, h: u32| {
            let r = srv.process(h, &req(0, &[])).unwrap();
            let msg = HipcMessage::parse(&r).unwrap();
            u32::from_le_bytes(msg.raw_data[16..20].try_into().unwrap())
        };
        assert_eq!(read_u32(&mut server, h1), 1);

        // Close canonical handle h1 first!
        let close = HipcMessage {
            kind: 2,
            ..HipcMessage::default()
        }
        .encode();
        server.process(h1, &close).unwrap();
        assert!(
            server.process(h1, &req(0, &[])).is_err(),
            "closed canonical handle rejects"
        );

        // Clone h2 MUST still be alive and observe counter == 2!
        assert_eq!(
            read_u32(&mut server, h2),
            2,
            "clone survives canonical close via refcount"
        );
    }

    #[test]
    fn copy_from_current_domain_and_domain_handle_preservation() {
        struct HandleEchoService;
        impl crate::sf::service::IpcService for HandleEchoService {
            fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
                let copy = ctx.request.copy_handles.first().copied().unwrap_or(0);
                let mv = ctx.request.move_handles.first().copied().unwrap_or(0);
                let mut out = Vec::with_capacity(8);
                out.extend_from_slice(&copy.to_le_bytes());
                out.extend_from_slice(&mv.to_le_bytes());
                ServiceReply::ok(out)
            }
        }

        let mut server = ServerManager::new();
        server.register_service_factory("hecho", Box::new(|| Box::new(HandleEchoService)));
        server.register_service("provider", Box::new(ValueProvider::default()));

        // 1) Convert hecho to domain and verify copy_handles/move_handles arrive intact.
        let h = open(&mut server, "hecho");
        let conv = server.process(h, &control_req(0)).unwrap();
        let conv_msg = HipcMessage::parse(&conv).unwrap();
        let obj_id = i32::from_le_bytes(conv_msg.raw_data[16..20].try_into().unwrap());
        assert_eq!(obj_id, 1);

        let inner_cmif = cmif::build_request(0, &[]);
        let mut dom_raw = vec![0u8; 16];
        dom_raw[0] = 1; // SendMessage
        dom_raw[2..4].copy_from_slice(&u16::try_from(inner_cmif.len()).unwrap().to_le_bytes());
        dom_raw[4..8].copy_from_slice(&obj_id.to_le_bytes());
        dom_raw.extend_from_slice(&inner_cmif);
        let dom_request = HipcMessage {
            kind: 4,
            raw_data: dom_raw,
            copy_handles: vec![0xCAFE],
            move_handles: vec![0xBABE],
            ..HipcMessage::default()
        }
        .encode();
        let dom_reply = HipcMessage::parse(&server.process(h, &dom_request).unwrap()).unwrap();
        let copy_got = u32::from_le_bytes(dom_reply.raw_data[32..36].try_into().unwrap());
        let move_got = u32::from_le_bytes(dom_reply.raw_data[36..40].try_into().unwrap());
        assert_eq!(
            copy_got, 0xCAFE,
            "domain SendMessage preserves copy_handles"
        );
        assert_eq!(
            move_got, 0xBABE,
            "domain SendMessage preserves move_handles"
        );

        // 2) CopyFromCurrentDomain extracts object id 2 (ValueObject) from a domain.
        let p = open(&mut server, "provider");
        server.process(p, &control_req(0)).unwrap();
        let create_cmif = cmif::build_request(1, &[]);
        let mut create_raw = vec![0u8; 16];
        create_raw[0] = 1;
        create_raw[2..4].copy_from_slice(&u16::try_from(create_cmif.len()).unwrap().to_le_bytes());
        create_raw[4..8].copy_from_slice(&1i32.to_le_bytes());
        create_raw.extend_from_slice(&create_cmif);
        let create_reply = HipcMessage::parse(
            &server
                .process(
                    p,
                    &HipcMessage {
                        kind: 4,
                        raw_data: create_raw,
                        ..HipcMessage::default()
                    }
                    .encode(),
                )
                .unwrap(),
        )
        .unwrap();
        let out_obj_id = i32::from_le_bytes(create_reply.raw_data[32..36].try_into().unwrap());
        assert_eq!(out_obj_id, 2);

        // Control cmd 1: CopyFromCurrentDomain(object_id = 2) -> standalone session handle.
        let copy_request = HipcMessage {
            kind: 7,
            raw_data: cmif::build_request(1, &out_obj_id.to_le_bytes()),
            ..HipcMessage::default()
        }
        .encode();
        let copy_reply = HipcMessage::parse(&server.process(p, &copy_request).unwrap()).unwrap();
        assert_eq!(
            CmifOutHeader::parse(&copy_reply.raw_data).unwrap().result,
            0
        );
        let copied_handle = copy_reply.move_handles[0];
        assert!(
            server.has_handle(copied_handle),
            "CopyFromCurrentDomain yields a live handle"
        );
    }

    #[test]
    fn alloc_handle_skips_kernel_handle_table_range() {
        let mut server = ServerManager::new();
        let reg = server.registry.get_mut();
        reg.next_handle = 0x7FFE;
        assert_eq!(reg.alloc_handle(), 0x7FFE);
        assert_eq!(reg.alloc_handle(), 0x7FFF);
        // Must skip 0x8000..0x4000_0000 (KHandleTable range, including main thread 0x8000).
        assert_eq!(reg.alloc_handle(), 0x4000_0000);
        assert_eq!(reg.alloc_handle(), 0x4000_0001);
        // Wraps cleanly at 0x7FFF_FFFE without entering kernel/pseudo-handle ranges.
        reg.next_handle = 0x7FFF_FFFE;
        assert_eq!(reg.alloc_handle(), 0x7FFF_FFFE);
        assert_eq!(reg.alloc_handle(), 0x4000_0000);
    }

    /// Fine-grained per-service locking proof: two independent services wait on
    /// a shared `Barrier(2)` inside `dispatch()`. If `ServerManager` serialized
    /// IPC calls behind one global lock, this test would deadlock; with
    /// per-service mutexes, both threads enter `dispatch()` concurrently, pass
    /// the barrier together, and return valid replies.
    #[test]
    fn two_different_services_execute_concurrently_without_blocking() {
        use std::sync::{Arc, Barrier};

        let barrier = Arc::new(Barrier::new(2));
        let b1 = Arc::clone(&barrier);
        let b2 = Arc::clone(&barrier);

        let mut server = ServerManager::new();
        server.register_service(
            "svc_a",
            Box::new(FnService(move |ctx: &ServiceContext| {
                b1.wait();
                let x = u32::from_le_bytes(ctx.input[0..4].try_into().unwrap());
                ServiceReply::ok((x + 10).to_le_bytes().to_vec())
            })),
        );
        server.register_service(
            "svc_b",
            Box::new(FnService(move |ctx: &ServiceContext| {
                b2.wait();
                let x = u32::from_le_bytes(ctx.input[0..4].try_into().unwrap());
                ServiceReply::ok((x + 20).to_le_bytes().to_vec())
            })),
        );

        let ha = open(&mut server, "svc_a");
        let hb = open(&mut server, "svc_b");
        let server = Arc::new(server);

        let sa = Arc::clone(&server);
        let sb = Arc::clone(&server);
        let ta = std::thread::spawn(move || {
            let reply = sa
                .process_shared(ha, &req(1, &5u32.to_le_bytes()))
                .expect("svc_a reply");
            let msg = HipcMessage::parse(&reply).unwrap();
            assert_eq!(CmifOutHeader::parse(&msg.raw_data).unwrap().result, 0);
            u32::from_le_bytes(msg.raw_data[16..20].try_into().unwrap())
        });
        let tb = std::thread::spawn(move || {
            let reply = sb
                .process_shared(hb, &req(1, &7u32.to_le_bytes()))
                .expect("svc_b reply");
            let msg = HipcMessage::parse(&reply).unwrap();
            assert_eq!(CmifOutHeader::parse(&msg.raw_data).unwrap().result, 0);
            u32::from_le_bytes(msg.raw_data[16..20].try_into().unwrap())
        });

        assert_eq!(ta.join().expect("svc_a thread"), 15);
        assert_eq!(tb.join().expect("svc_b thread"), 27);
    }

    /// Cross-locking `in_objects` concurrently in opposite directions (`A(B)` on
    /// thread 1, `B(A)` on thread 2) must never deadlock because
    /// `dispatch_service_cells` acquires mutexes in canonical `Arc::as_ptr` order.
    #[test]
    fn concurrent_cross_in_objects_locks_deadlock_free() {
        use std::sync::Arc;

        struct TaggedObj(u32);
        impl crate::sf::service::IpcService for TaggedObj {
            fn dispatch(&mut self, _ctx: &ServiceContext) -> ServiceReply {
                ServiceReply::ok(self.0.to_le_bytes().to_vec())
            }
            fn dispatch_with_in_objects(
                &mut self,
                _ctx: &ServiceContext,
                in_objects: &[&dyn crate::sf::service::IpcService],
            ) -> ServiceReply {
                let other = in_objects
                    .first()
                    .and_then(|o| o.as_any())
                    .and_then(|a| a.downcast_ref::<Self>())
                    .map_or(0, |o| o.0);
                ServiceReply::ok((self.0 + other).to_le_bytes().to_vec())
            }
            fn as_any(&self) -> Option<&dyn std::any::Any> {
                Some(self)
            }
        }

        let mut server = ServerManager::new();
        server.register_service_factory("obj_a", Box::new(|| Box::new(TaggedObj(100))));
        server.register_service_factory("obj_b", Box::new(|| Box::new(TaggedObj(200))));
        let ha = open(&mut server, "obj_a");
        let hb = open(&mut server, "obj_b");
        let server = Arc::new(server);

        let sa = Arc::clone(&server);
        let sb = Arc::clone(&server);
        let ta = std::thread::spawn(move || {
            for _ in 0..200 {
                let mut msg = HipcMessage {
                    kind: 4,
                    raw_data: cmif::build_request(1, &[]),
                    move_handles: vec![hb],
                    ..HipcMessage::default()
                };
                let out = sa.process_message_shared(ha, &mut msg, None).unwrap();
                let parsed = HipcMessage::parse(&out.reply).unwrap();
                let sum = u32::from_le_bytes(parsed.raw_data[16..20].try_into().unwrap());
                assert_eq!(sum, 300);
            }
        });
        let tb = std::thread::spawn(move || {
            for _ in 0..200 {
                let mut msg = HipcMessage {
                    kind: 4,
                    raw_data: cmif::build_request(1, &[]),
                    move_handles: vec![ha],
                    ..HipcMessage::default()
                };
                let out = sb.process_message_shared(hb, &mut msg, None).unwrap();
                let parsed = HipcMessage::parse(&out.reply).unwrap();
                let sum = u32::from_le_bytes(parsed.raw_data[16..20].try_into().unwrap());
                assert_eq!(sum, 300);
            }
        });

        ta.join().expect("thread A");
        tb.join().expect("thread B");
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn tls_weak_cache_hit_immediate_drop_and_topology_invalidation() {
        use super::{
            DOMAIN_HEADER_SIZE, HIPC_CLOSE_COMMAND, ResultModule, ServerError, domain_request,
            tls_cache_lookup,
        };
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        struct DropFlagService {
            tag: u32,
            dropped: Arc<AtomicBool>,
        }
        impl Drop for DropFlagService {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::Release);
            }
        }
        impl crate::sf::service::IpcService for DropFlagService {
            fn dispatch(&mut self, _ctx: &ServiceContext) -> ServiceReply {
                ServiceReply::ok_u32(self.tag)
            }
        }

        let dropped_a = Arc::new(AtomicBool::new(false));
        let dropped_a_clone = Arc::clone(&dropped_a);
        let dropped_dom = Arc::new(AtomicBool::new(false));
        let dropped_dom_clone = Arc::clone(&dropped_dom);

        let mut server = ServerManager::new();
        server.register_service_factory(
            "drop_a",
            Box::new(move || {
                Box::new(DropFlagService {
                    tag: 0xAA,
                    dropped: Arc::clone(&dropped_a_clone),
                })
            }),
        );
        server.register_service_factory(
            "drop_dom",
            Box::new(move || {
                Box::new(DropFlagService {
                    tag: 0xDD,
                    dropped: Arc::clone(&dropped_dom_clone),
                })
            }),
        );
        server.register_service(
            "named_s",
            Box::new(FnService(|_ctx: &ServiceContext| {
                ServiceReply::ok_u32(0x55)
            })),
        );

        // 1) Direct session: warm TLS cache, prove cache hit skips `self.registry.read()`
        //    by holding `self.registry.write()` across the cached dispatch.
        let h_a = open(&mut server, "drop_a");
        let gen0 = server.topology_gen.load(Ordering::Acquire);
        let r1 = server.process_shared(h_a, &req(1, &[])).expect("warm miss");
        assert_eq!(
            u32::from_le_bytes(
                HipcMessage::parse(&r1).unwrap().raw_data[16..20]
                    .try_into()
                    .unwrap()
            ),
            0xAA
        );
        assert!(
            tls_cache_lookup(server.server_id, gen0, h_a, 0).is_some(),
            "TLS cache populated on miss"
        );
        {
            let _write_guard = server.registry.write();
            let r2 = server
                .process_shared(h_a, &req(1, &[]))
                .expect("TLS hit must bypass registry.read()");
            assert_eq!(
                u32::from_le_bytes(
                    HipcMessage::parse(&r2).unwrap().raw_data[16..20]
                        .try_into()
                        .unwrap()
                ),
                0xAA
            );
        }
        assert!(!dropped_a.load(Ordering::Acquire));

        // 2) Immediate drop on `close_session_handle` (TLS cache holds only `Weak`)
        //    + `topology_gen` bump invalidates stale lookup.
        assert!(server.close_session_handle(h_a));
        assert!(
            dropped_a.load(Ordering::Acquire),
            "closed service must drop immediately despite TLS cache entry"
        );
        let gen1 = server.topology_gen.load(Ordering::Acquire);
        assert!(gen1 > gen0, "close_session_handle bumps topology_gen");
        assert!(tls_cache_lookup(server.server_id, gen1, h_a, 0).is_none());
        assert!(tls_cache_lookup(server.server_id, gen0, h_a, 0).is_none());
        assert!(matches!(
            server.process_shared(h_a, &req(1, &[])),
            Err(ServerError::UnknownHandle)
        ));

        // 3) Singleton `Named` service (strong `Arc` remains in `reg.services`):
        //    IPC `Close` bumps `topology_gen` so closed handle cannot stale-hit.
        let h_named = open(&mut server, "named_s");
        let _ = server
            .process_shared(h_named, &req(1, &[]))
            .expect("warm named");
        let gen_before_ipc_close = server.topology_gen.load(Ordering::Acquire);
        let close_pkt = HipcMessage {
            kind: HIPC_CLOSE_COMMAND,
            ..HipcMessage::default()
        }
        .encode();
        let _ = server
            .process_shared(h_named, &close_pkt)
            .expect("ipc close");
        assert!(server.topology_gen.load(Ordering::Acquire) > gen_before_ipc_close);
        assert!(matches!(
            server.process_shared(h_named, &req(1, &[])),
            Err(ServerError::UnknownHandle)
        ));

        // 4) `ConvertCurrentObjectToDomain` bumps `topology_gen`, domain object hits TLS
        //    cache without `registry.read()`, and `DomainClose` drops & invalidates it.
        let h_dom = open(&mut server, "drop_dom");
        let _ = server
            .process_shared(h_dom, &req(1, &[]))
            .expect("warm direct");
        let gen_before_conv = server.topology_gen.load(Ordering::Acquire);
        let _ = server
            .process(h_dom, &control_req(0))
            .expect("convert to domain");
        let gen_after_conv = server.topology_gen.load(Ordering::Acquire);
        assert!(gen_after_conv > gen_before_conv);

        let build_domain_send = |obj_id: i32| {
            let inner = cmif::build_request(1, &[]);
            let mut raw = vec![0u8; DOMAIN_HEADER_SIZE];
            raw[0] = domain_request::SEND_MESSAGE;
            raw[2..4].copy_from_slice(&u16::try_from(inner.len()).unwrap().to_le_bytes());
            raw[4..8].copy_from_slice(&obj_id.to_le_bytes());
            raw.extend_from_slice(&inner);
            HipcMessage {
                kind: 4,
                raw_data: raw,
                ..HipcMessage::default()
            }
            .encode()
        };

        let dom_req = build_domain_send(1);
        let dr1 = server.process_shared(h_dom, &dom_req).expect("warm domain");
        assert_eq!(
            u32::from_le_bytes(
                HipcMessage::parse(&dr1).unwrap().raw_data[32..36]
                    .try_into()
                    .unwrap()
            ),
            0xDD
        );
        {
            let _write_guard = server.registry.write();
            let dr2 = server
                .process_shared(h_dom, &dom_req)
                .expect("domain TLS hit must bypass registry.read()");
            assert_eq!(
                u32::from_le_bytes(
                    HipcMessage::parse(&dr2).unwrap().raw_data[32..36]
                        .try_into()
                        .unwrap()
                ),
                0xDD
            );
        }

        let mut close_dom_raw = vec![0u8; DOMAIN_HEADER_SIZE];
        close_dom_raw[0] = domain_request::CLOSE;
        close_dom_raw[4..8].copy_from_slice(&1i32.to_le_bytes());
        let close_dom_pkt = HipcMessage {
            kind: 4,
            raw_data: close_dom_raw,
            ..HipcMessage::default()
        }
        .encode();
        let _ = server
            .process_shared(h_dom, &close_dom_pkt)
            .expect("domain close");
        assert!(
            dropped_dom.load(Ordering::Acquire),
            "domain-closed object must drop immediately"
        );
        assert!(server.topology_gen.load(Ordering::Acquire) > gen_after_conv);
        let after_close =
            HipcMessage::parse(&server.process_shared(h_dom, &dom_req).unwrap()).unwrap();
        assert_eq!(
            CmifOutHeader::parse(&after_close.raw_data[DOMAIN_HEADER_SIZE..])
                .unwrap()
                .result,
            ResultModule::SF_TARGET_NOT_FOUND
        );
    }
}
