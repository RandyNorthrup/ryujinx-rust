// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `nvdrv` -- the NVIDIA driver multiplexer the guest talks to over IPC.
//!
//! The guest `Open`s a device node (`/dev/nvmap`, `/dev/nvhost-as-gpu`,
//! `/dev/nvhost-ctrl`, `/dev/nvhost-gpu`), then issues `Ioctl`s against the
//! returned fd. This router owns the per-session state (the [`NvMap`] handle
//! table, the [`GpuAddressSpace`], the syncpoints, the GPU channels) and
//! marshals each ioctl's byte buffer to/from the relevant core.
//!
//! Mirrors C# `Ryujinx.HLE.HOS.Services.Nv.NvDrvServices`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use super::gpu_address_space::{GpuAddressSpace, GpuMapping};
use super::gpu_backend::{GpuChannelBackend, GpuChannelSubmitter};
use super::guest_memory::GuestMemory;
use super::host1x::{Host1xEffect, ReductionOp};
use super::nvhost_gpu::GpuChannel;
use super::nvhost_syncpt::NvHostSyncpt;
use super::nvmap::NvMap;
use super::syncpoints::{GpuSyncpoints, LocalSyncpoints, WaitResult};
use crate::services::UNKNOWN_COMMAND;
use crate::sf::event::ServiceEvent;
use crate::sf::service::{
    DeferredTimeoutReply, IpcService, RequestMemory, ServiceContext, ServiceReply,
};

/// `INvDrvServices` inner result codes (`NvInnerResult` in Horizon / C#
/// `Ryujinx.Horizon.Sdk.Nvdrv.Types.NvInnerResult`).
///
/// The Switch `nvdrv` IPC commands (`Open`, `Ioctl`, `Ioctl2`, `Ioctl3`,
/// `Close`, `QueryEvent`, etc.) return this `u32` error word directly in the
/// CMIF output payload; NVN/NvOgl inspect exact numeric codes (notably
/// `Timeout = 5` for `TryAgain`/`TimedOut` syncpoint waits and
/// `InvalidValue = 11` for `InvalidInput`).
pub mod nv_result {
    /// Success (`NvInnerResult.Success`).
    pub const SUCCESS: u32 = 0;
    /// Operation not implemented (`NvInnerResult.NotImplemented`).
    pub const NOT_IMPLEMENTED: u32 = 1;
    /// Operation not supported (`NvInnerResult.NotSupported`).
    pub const NOT_SUPPORTED: u32 = 2;
    /// Invalid parameter (`NvInnerResult.InvalidParameter`).
    pub const INVALID_PARAMETER: u32 = 4;
    /// The wait did not complete within the requested time (`NvInnerResult.Timeout`).
    pub const TIMEOUT: u32 = 5;
    /// The operation would block; retry (`NvInternalResult.TryAgain` maps to
    /// `NvInnerResult.Timeout = 5` in Horizon `NvDrvServices.ConvertInternalErrorCode`).
    pub const TRY_AGAIN: u32 = 5;
    /// Insufficient memory (`NvInnerResult.InsufficientMemory = 6`).
    pub const OUT_OF_MEMORY: u32 = 6;
    /// Invalid argument / bad ioctl (`NvInternalResult.InvalidInput` maps to
    /// `NvInnerResult.InvalidValue = 11`).
    pub const INVALID_INPUT: u32 = 11;
    /// The resource is busy (`NvInnerResult.Busy`).
    pub const BUSY: u32 = 14;
    /// Generic ioctl failure (`NvInnerResult.IoctlFailed`).
    pub const IOCTL_FAILED: u32 = 0x3000F;
}

/// The device node an fd refers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NvDevice {
    Map,
    HostAsGpu,
    HostCtrl,
    HostGpu,
    HostCtrlGpu,
    HostTsgGpu,
    HostProfGpu,
    HostNvdec,
    HostVic,
}

/// Per-fd `/dev/nvhost-as-gpu` address space state (mirrors C# `NvHostAsGpuDeviceFile`).
#[derive(Debug)]
struct AsGpuFile {
    space: GpuAddressSpace,
    backend_id: Option<u64>,
    /// `true` when `backend_id` was adopted from Switch 2 `GsvGpuSession`
    /// (`InitializeEx(as_fd)`); `nvdrv::close` must not destroy a GSV-owned AS.
    gsv_owned: bool,
    big_page_shift: u32,
    va_start: u64,
    va_end: u64,
    va_split: u64,
}

impl AsGpuFile {
    fn new(backend_id: Option<u64>) -> Self {
        Self {
            // Spans the full range advertised via GetVaRegions (`AS_GPU_VA_REGIONS`):
            // 4 GiB small-page base up to 128 GiB big-page limit.
            space: GpuAddressSpace::new(0x1_0000_0000, 0x1F_0000_0000),
            backend_id,
            gsv_owned: false,
            big_page_shift: 16, // 64 KiB default big page size
            va_start: 0x1_0000_0000,
            va_end: 0x20_0000_0000,
            va_split: 0x4_0000_0000,
        }
    }
}

/// Single-entry MRU cache of the active GPU channel submitter so hot-path
/// `SubmitGpfifo` / `SubmitGpfifoEx` ioctls skip all `HashMap` lookups and
/// backend channel-table locks.
#[derive(Debug)]
struct CachedSubmitChannel {
    fd: u32,
    device: NvDevice,
    syncpoint_id: u32,
    submitter: Arc<dyn GpuChannelSubmitter>,
}

/// The `nvdrv` session: fd table + the per-session GPU resources.
#[derive(Debug)]
pub struct NvDrv {
    fds: HashMap<u32, NvDevice>,
    channels: HashMap<u32, GpuChannel>,
    /// fd -> GPU-executor channel id (the [`GpuChannelBackend`] path).
    backend_channels: HashMap<u32, u64>,
    /// fd -> direct bound channel submitter (bypasses per-call `RwLock` +
    /// `HashMap` + `Arc::clone` in `GpuExecutor::submit_gpfifo_batch`).
    channel_submitters: HashMap<u32, Arc<dyn GpuChannelSubmitter>>,
    /// Single-entry MRU submitter cache for the hot `SubmitGpfifoEx` channel.
    last_submit_channel: Option<CachedSubmitChannel>,
    /// fd -> Host1x/NVDEC decoder context id (C# `NvHostChannelDeviceFile._contextId`).
    host1x_contexts: HashMap<u32, i64>,
    next_fd: u32,
    /// Shared `nvmap` handle table (C# per-process `NvMapDeviceFile.Maps`),
    /// shared across `nvdrv` sessions and with the display compositor.
    nvmap: Arc<parking_lot::Mutex<NvMap>>,
    /// Per-fd `/dev/nvhost-as-gpu` address spaces (independent per open, destroyed on close).
    as_spaces: HashMap<u32, AsGpuFile>,
    /// `channel_fd` -> bound `as_gpu_fd` (recorded by `BindChannel` for accurate legacy VA lookup).
    channel_as_fd: HashMap<u32, u32>,
    syncpoints: Arc<dyn GpuSyncpoints>,
    /// The HLE min/max syncpoint mirror (C# `Horizon.HostSyncpoint`), shared
    /// across `nvdrv` sessions; the authority for fence expiry and submit-time
    /// max bookkeeping on the backend path.
    host_syncpt: Arc<NvHostSyncpt>,
    /// Device-scoped module syncpoints (C# `NvHostChannelDeviceFile
    /// .DeviceSyncpoints` -- `ChannelResourcePolicy` is `Device`): allocated
    /// once per index on first `GetSyncpoint`.
    device_syncpoints: [u32; MAX_MODULE_SYNCPOINT],
    /// The host GPU executor. `None` = the legacy synchronous path (work
    /// completes at submit); `Some` = real deferred execution on the GPU
    /// thread (C# semantics).
    gpu: Option<Arc<dyn GpuChannelBackend>>,
    /// Per-fd `/dev/nvhost-ctrl` syncpoint-event slots (C# creates a fresh
    /// `NvHostCtrlDeviceFile` with its own `NvHostEvent[64]` on every
    /// `Open("/dev/nvhost-ctrl")`, so e.g. NVN and `nn::movie` never collide
    /// on slot 0).
    ctrl_events: HashMap<u32, Box<[CtrlEvent; CTRL_EVENTS_COUNT]>>,
    /// Absolute guest-memory writes produced by the most recent ioctl (e.g.
    /// `SubmitGpfifo` releasing the semaphores its executed pushbuffers target),
    /// drained by the IPC service into the reply for the bridge to apply.
    pending_guest_writes: Vec<(u64, Vec<u8>)>,
    /// Set to `true` once a Switch 2 (`Ounce` / T239 `ga10f`) `0xD0`-byte
    /// `GetCharacteristics` query is observed on this session.
    is_switch2: bool,
    /// Shared Switch 2 `GsvGpuSession` address-space registry (`gsv_as_id -> backend_as_id`)
    /// so `/dev/nvhost-as-gpu` `InitializeEx(as_fd)` adopts the exact GPU page table
    /// populated by `GsvKUserWorkerSession`.
    gsv_as_registry: Option<super::gsv::GsvAsRegistry>,
    /// Whether the caller can park the guest thread after the ioctl returns, so a
    /// blocking fence wait is handed back in `deferred_wait`. Otherwise the wait
    /// blocks the calling host thread.
    can_defer_waits: bool,
    /// The wait the most recent ioctl asks its caller to finish.
    deferred_wait: Option<DeferredFenceWait>,
}

/// A fence wait to finish off-core, once the ioctl's reply is written and no
/// service lock is held.
#[derive(Debug)]
struct DeferredFenceWait {
    /// Signals when the fence is reached.
    reached: ServiceEvent,
    /// How long to wait at most.
    timeout_ns: u64,
    /// The syncpoint value to report, with [`nv_result::TIMEOUT`], if the wait
    /// times out. `None` when the ioctl succeeds regardless.
    timeout_value: Option<u32>,
}

/// Longest a guest thread stays parked on one fence.
///
/// Covers cold shader-compile bursts while keeping a fence the GPU never reaches
/// from parking the thread for good.
const DEFERRED_WAIT_CAP: std::time::Duration = std::time::Duration::from_secs(5);

/// `NvHostCtrlDeviceFile.EventsCount`: the syncpoint-event slot table size.
const CTRL_EVENTS_COUNT: usize = 64;

/// `NvHostChannelDeviceFile.MaxModuleSyncpoint`: the device syncpoint table size.
const MAX_MODULE_SYNCPOINT: usize = 16;

/// The size of a Host1x `Submit`'s command buffer descriptor.
const HOST1X_CMD_BUF_SIZE: usize = 12;

/// [`CtrlEvent`] states, the C# `NvHostEventState` machine (`Cancelling` /
/// `Signaling` are transient inside C# locks and collapse here).
mod ctrl_event_state {
    /// Registered, no wait armed (C# `Available`).
    pub const AVAILABLE: u8 = 0;
    /// A GPU-syncpoint waiter is armed (C# `Waiting`).
    pub const WAITING: u8 = 1;
    /// The fence fired and the guest event was signalled (C# `Signaled`).
    pub const SIGNALED: u8 = 2;
    /// The wait was cancelled via `EventSignal` (C# `Cancelled`).
    pub const CANCELLED: u8 = 3;
}

/// Pre-resolved `/dev/nvhost-as-gpu` remap operation (`0x0d` / `0x14`),
/// prepared under a single `nvmap` lock before touching GPU address spaces.
#[derive(Clone, Copy)]
enum PreparedRemapOp {
    Unmap {
        gpu_va: u64,
        size: u64,
    },
    Map {
        gpu_va: u64,
        mapping: GpuMapping,
        /// `(cpu_va, effective_kind)` when the backing `nvmap` handle is allocated.
        gpu_map: Option<(u64, u8)>,
    },
}

/// Stack-backed remap buffer (inline up to 16 entries, spilling to `Vec` only
/// for larger batches) to avoid per-ioctl heap allocations on the hot path.
struct RemapOpBuf {
    inline: [PreparedRemapOp; 16],
    inline_len: usize,
    spilled: Vec<PreparedRemapOp>,
}

impl RemapOpBuf {
    const fn new() -> Self {
        Self {
            inline: [PreparedRemapOp::Unmap { gpu_va: 0, size: 0 }; 16],
            inline_len: 0,
            spilled: Vec::new(),
        }
    }

    const fn is_empty(&self) -> bool {
        self.inline_len == 0
    }

    fn last_mut(&mut self) -> Option<&mut PreparedRemapOp> {
        self.spilled
            .last_mut()
            .or_else(|| (self.inline_len > 0).then(|| &mut self.inline[self.inline_len - 1]))
    }

    /// Appends `op`, coalescing adjacent contiguous `Unmap` runs and adjacent
    /// contiguous identical-kind `Map` runs in-place before emitting GPU page
    /// table updates (turning sparse 64 KiB tile batches into minimal
    /// contiguous runs).
    fn push(&mut self, op: PreparedRemapOp) {
        if let Some(prev) = self.last_mut() {
            match (prev, op) {
                (
                    PreparedRemapOp::Unmap {
                        gpu_va: prev_va,
                        size: prev_size,
                    },
                    PreparedRemapOp::Unmap { gpu_va, size },
                ) if prev_va.checked_add(*prev_size) == Some(gpu_va) => {
                    if let Some(merged) = prev_size.checked_add(size) {
                        *prev_size = merged;
                        return;
                    }
                }
                (
                    PreparedRemapOp::Map {
                        gpu_va: prev_va,
                        mapping: prev_map,
                        gpu_map: prev_gpu,
                    },
                    PreparedRemapOp::Map {
                        gpu_va,
                        mapping,
                        gpu_map,
                    },
                ) if prev_va.checked_add(prev_map.size) == Some(gpu_va) => {
                    let contiguous = match (*prev_gpu, gpu_map) {
                        (Some((p_cpu, p_kind)), Some((n_cpu, n_kind))) => {
                            p_kind == n_kind && p_cpu.checked_add(prev_map.size) == Some(n_cpu)
                        }
                        (None, None) => {
                            prev_map.nvmap_handle == mapping.nvmap_handle
                                && prev_map.buffer_offset.checked_add(prev_map.size)
                                    == Some(mapping.buffer_offset)
                        }
                        _ => false,
                    };
                    if contiguous {
                        if let Some(merged) = prev_map.size.checked_add(mapping.size) {
                            prev_map.size = merged;
                            return;
                        }
                    }
                }
                _ => {}
            }
        }
        if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = op;
            self.inline_len += 1;
        } else {
            self.spilled.push(op);
        }
    }

    fn iter(&self) -> impl Iterator<Item = &PreparedRemapOp> {
        self.inline[..self.inline_len].iter().chain(&self.spilled)
    }
}

/// Shared GPU-callback state for one [`CtrlEvent`] slot, grouped behind a
/// single `Arc` so arming a fence wait performs one atomic refcount bump
/// instead of four.
#[derive(Debug)]
struct CtrlEventShared {
    /// The `ctrl_event_state` machine, shared with the GPU-thread callback.
    state: AtomicU8,
    /// Monotonic waiter generation so stale GPU callbacks from a cancelled or
    /// superseded fence are ignored (mirrors C# `waiterInformation != _waiterInformation`).
    waiter_gen: AtomicU64,
    /// Set by the GPU callback when a wait succeeds so `failing_count` resets
    /// on the next CPU-side touch (mirrors C# `NvHostEvent.ResetFailingState`).
    gpu_signaled_reset: AtomicBool,
    /// The guest-visible event (C# `NvHostEvent.Event`).
    event: ServiceEvent,
}

impl Default for CtrlEventShared {
    fn default() -> Self {
        Self {
            state: AtomicU8::new(ctrl_event_state::AVAILABLE),
            waiter_gen: AtomicU64::new(0),
            gpu_signaled_reset: AtomicBool::new(false),
            event: ServiceEvent::new(),
        }
    }
}

/// One `/dev/nvhost-ctrl` syncpoint event slot -- the C# `NvHostEvent`.
///
/// The `shared` block is shared (`Arc`) with the armed syncpoint callback,
/// which runs on the GPU thread: it flips `WAITING -> SIGNALED` and signals
/// `event`, the same `ServiceEvent` `QueryEvent` handed the guest. Divergence
/// from C#: the per-slot `KEvent` persists across `EventRegister` cycles
/// instead of being recreated (a stale guest handle stays valid -- a benign
/// superset; C# closes and re-creates the handle).
#[derive(Debug)]
struct CtrlEvent {
    /// `true` between `EventRegister` and `EventUnregister` (C# non-null slot).
    registered: bool,
    /// The armed fence (C# `NvHostEvent.Fence`), checked by `QueryEvent`.
    fence_id: u32,
    /// The armed fence threshold.
    fence_value: u32,
    /// The registered syncpoint waiter, for cancellation
    /// (C# `_waiterInformation`).
    waiter: Option<crate::services::syncpoints::WaiterHandle>,
    /// Consecutive cancels of the same fence (C# `_failingCount`); at 2 the
    /// next wait falls back to a CPU-side wait.
    failing_count: u32,
    /// The fence of the last cancelled wait (C# `_previousFailingFence`).
    previous_failing_fence: (u32, u32),
    /// Callback-shared atomics and guest-visible event behind a single `Arc`.
    shared: Arc<CtrlEventShared>,
}

impl Default for CtrlEvent {
    fn default() -> Self {
        Self {
            registered: false,
            fence_id: 0,
            fence_value: 0,
            waiter: None,
            failing_count: 0,
            previous_failing_fence: (u32::MAX, 0),
            shared: Arc::new(CtrlEventShared::default()),
        }
    }
}

impl Default for NvDrv {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for NvDrv {
    /// Releases what the guest left open. None of it waits for the GPU: the
    /// backend only drops its references or queues the teardown.
    fn drop(&mut self) {
        let fds: Vec<u32> = self.fds.keys().copied().collect();
        for fd in fds {
            self.close(fd);
        }
        for id in std::mem::take(&mut self.device_syncpoints) {
            self.release_syncpoint(id);
        }
    }
}

impl NvDrv {
    /// Create a fresh `nvdrv` session.
    #[must_use]
    pub fn new() -> Self {
        Self {
            fds: HashMap::new(),
            channels: HashMap::new(),
            backend_channels: HashMap::new(),
            channel_submitters: HashMap::new(),
            last_submit_channel: None,
            host1x_contexts: HashMap::new(),
            next_fd: 0,
            nvmap: Arc::new(parking_lot::Mutex::new(NvMap::new())),
            ctrl_events: HashMap::new(),
            as_spaces: HashMap::new(),
            channel_as_fd: HashMap::new(),
            syncpoints: Arc::new(LocalSyncpoints::new()),
            host_syncpt: Arc::new(NvHostSyncpt::new()),
            device_syncpoints: [0; MAX_MODULE_SYNCPOINT],
            gpu: None,
            pending_guest_writes: Vec::new(),
            is_switch2: false,
            gsv_as_registry: None,
            can_defer_waits: false,
            deferred_wait: None,
        }
    }

    /// Share the Switch 2 `GSV` GPU address-space registry with this session.
    #[must_use]
    pub fn with_gsv_as_registry(mut self, registry: super::gsv::GsvAsRegistry) -> Self {
        self.gsv_as_registry = Some(registry);
        self
    }

    /// Share an `nvmap` table across `nvdrv` sessions (and the display stack).
    #[must_use]
    pub fn with_shared_nvmap(mut self, nvmap: Arc<parking_lot::Mutex<NvMap>>) -> Self {
        self.nvmap = nvmap;
        self
    }

    /// Share the device-global [`NvHostSyncpt`] state across `nvdrv` sessions.
    #[must_use]
    pub fn with_shared_host_syncpt(mut self, host_syncpt: Arc<NvHostSyncpt>) -> Self {
        self.host_syncpt = host_syncpt;
        self
    }

    /// Back this session's syncpoints with a shared [`GpuSyncpoints`] -- in the
    /// live executor, `ryujinx-graphics-gpu`'s real `SynchronizationManager`, so
    /// the host-side GPU and the guest's `nvdrv` view share one set. Defaults to a
    /// private [`LocalSyncpoints`].
    #[must_use]
    pub fn with_syncpoints(mut self, syncpoints: Arc<dyn GpuSyncpoints>) -> Self {
        self.syncpoints = syncpoints;
        self
    }

    /// Attach the host GPU executor: channels are created on the real GPU,
    /// `SubmitGpfifo` defers to the GPU thread with the C# fence contract, and
    /// `MapBufferEx` mirrors into the GPU page table. Without it, the legacy
    /// synchronous path stays in effect.
    #[must_use]
    pub fn with_gpu(mut self, gpu: Arc<dyn GpuChannelBackend>) -> Self {
        self.gpu = Some(gpu);
        self
    }

    /// Allocate a syncpoint whose max matches its current value, whatever its
    /// previous owner left in flight. Returns `None` if they are all taken.
    fn allocate_syncpoint(&self) -> Option<u32> {
        let id = self.host_syncpt.allocate_syncpoint(false);
        if id == 0 {
            return None;
        }
        let value = self.syncpoints.read(id as usize).unwrap_or(0);
        self.host_syncpt
            .set_syncpoint_min_equal_syncpoint_max(id, value);
        Some(id)
    }

    /// Release a syncpoint of [`allocate_syncpoint`](Self::allocate_syncpoint).
    fn release_syncpoint(&self, id: u32) {
        if self.host_syncpt.is_syncpoint_allocated(id) {
            let value = self.syncpoints.read(id as usize).unwrap_or(0);
            self.host_syncpt.release_syncpoint(id, value);
        }
    }

    /// Open a device node, returning its fd. Returns `None` for an unknown node,
    /// or a channel that no syncpoint is left for. Mirrors `Open`.
    pub fn open(&mut self, path: &str) -> Option<u32> {
        let device = match path {
            "/dev/nvmap" => NvDevice::Map,
            "/dev/nvhost-as-gpu" => NvDevice::HostAsGpu,
            "/dev/nvhost-ctrl" => NvDevice::HostCtrl,
            "/dev/nvhost-gpu" | "/dev/nvhost-gpu-channel" => NvDevice::HostGpu,
            "/dev/nvhost-ctrl-gpu" => NvDevice::HostCtrlGpu,
            "/dev/nvhost-tsg-gpu" => NvDevice::HostTsgGpu,
            "/dev/nvhost-prof-gpu" | "/dev/nvhost-prof-dev-gpu" => NvDevice::HostProfGpu,
            "/dev/nvhost-nvdec" => NvDevice::HostNvdec,
            "/dev/nvhost-vic" => NvDevice::HostVic,
            _ => return None,
        };
        // C# NvHostChannelDeviceFile's constructor: allocate the channel's
        // syncpoint (`HostSyncpoint.AllocateSyncpoint(false)`) and create the GPU
        // channel. In this order, since only the allocation can fail.
        let channel = if matches!(
            device,
            NvDevice::HostGpu | NvDevice::HostNvdec | NvDevice::HostVic
        ) {
            Some(GpuChannel::new(self.allocate_syncpoint()?))
        } else {
            None
        };
        self.next_fd += 1;
        let fd = self.next_fd;
        self.fds.insert(fd, device);
        if let Some(channel) = channel {
            if let Some(gpu) = &self.gpu {
                self.backend_channels.insert(fd, gpu.create_channel());
                if device == NvDevice::HostNvdec {
                    let ctx_id = gpu.create_host1x_context();
                    if ctx_id >= 0 {
                        self.host1x_contexts.insert(fd, ctx_id);
                    }
                }
            }
            self.channels.insert(fd, channel);
        }
        if device == NvDevice::HostCtrl {
            self.ctrl_events
                .insert(fd, Box::new(std::array::from_fn(|_| CtrlEvent::default())));
        }
        if device == NvDevice::HostAsGpu {
            let backend_id = self.gpu.as_ref().map(|gpu| gpu.create_address_space());
            self.as_spaces.insert(fd, AsGpuFile::new(backend_id));
        }
        Some(fd)
    }

    /// Close an fd. Mirrors `Close` (the channel path additionally destroys
    /// the GPU channel and releases its syncpoint, C#
    /// `NvHostChannelDeviceFile.Close`, and `/dev/nvhost-as-gpu` destroys its
    /// dedicated address space).
    pub fn close(&mut self, fd: u32) {
        self.fds.remove(&fd);
        if let Some(as_file) = self.as_spaces.remove(&fd) {
            if !as_file.gsv_owned {
                if let (Some(gpu), Some(as_id)) = (&self.gpu, as_file.backend_id) {
                    gpu.destroy_address_space(as_id);
                }
            }
            self.channel_as_fd.retain(|_, &mut as_fd| as_fd != fd);
        }
        self.channel_as_fd.remove(&fd);
        if let Some(mut events) = self.ctrl_events.remove(&fd) {
            for slot in &mut events {
                slot.shared.waiter_gen.fetch_add(1, Ordering::AcqRel);
                let old_state = slot
                    .shared
                    .state
                    .swap(ctrl_event_state::CANCELLED, Ordering::AcqRel);
                if let Some(handle) = slot.waiter.take() {
                    if old_state == ctrl_event_state::WAITING {
                        self.syncpoints
                            .unregister_callback(slot.fence_id as usize, handle);
                    }
                }
                slot.shared.event.clear();
            }
        }
        if let Some(ctx_id) = self.host1x_contexts.remove(&fd) {
            if let Some(gpu) = &self.gpu {
                gpu.destroy_host1x_context(ctx_id);
            }
        }
        if let Some(channel) = self.channels.remove(&fd) {
            self.channel_submitters.remove(&fd);
            if self
                .last_submit_channel
                .as_ref()
                .is_some_and(|cached| cached.fd == fd)
            {
                self.last_submit_channel = None;
            }
            if let Some(backend_id) = self.backend_channels.remove(&fd) {
                if let Some(gpu) = &self.gpu {
                    gpu.destroy_channel(backend_id);
                }
            }
            self.release_syncpoint(channel.syncpoint_id());
        }
    }

    /// Dispatch an ioctl `code` on `fd`, reading inputs from / writing outputs
    /// to `data` (the shared ioctl buffer). Returns an [`nv_result`] code.
    /// Mirrors `Ioctl`. Equivalent to [`ioctl_with_memory`](Self::ioctl_with_memory)
    /// with no guest memory (so `SubmitGpfifo` cannot reach its pushbuffers).
    pub fn ioctl(&mut self, fd: u32, code: u32, data: &mut [u8]) -> u32 {
        self.ioctl_with_memory(fd, code, data, None, &[])
    }

    /// Dispatch an ioctl `code` on `fd`, with request-scoped read access to the
    /// caller's guest memory so `SubmitGpfifo` can follow each GPFIFO entry to its
    /// pushbuffer (at a GPU virtual address) and execute it. `inline_in` is the
    /// `Ioctl2` inline-in buffer (`SubmitGpfifoEx`'s GPFIFO entries; empty
    /// otherwise). Any guest-memory writes the ioctl produces accumulate in
    /// [`take_pending_guest_writes`](Self::take_pending_guest_writes).
    pub fn ioctl_with_memory(
        &mut self,
        fd: u32,
        code: u32,
        data: &mut [u8],
        memory: Option<&dyn RequestMemory>,
        inline_in: &[u8],
    ) -> u32 {
        let nr = code & 0xFF;
        // Zero-lookup hot path for `SubmitGpfifo` (`0x08`) / `SubmitGpfifoEx`
        // (`0x1b`) on the active bound GPU channel.
        if ((code >> 8) & 0xFF) == NV_HOST_MAGIC && matches!(nr, 0x08 | 0x1b) {
            if let Some(cached) = &self.last_submit_channel {
                if cached.fd == fd {
                    let (hdr, trailing) = data.split_at_mut(data.len().min(24));
                    let entries_bytes: &[u8] = if nr == 0x1b { inline_in } else { trailing };
                    let submitter = &*cached.submitter;
                    let result = submit_gpfifo_with(
                        &self.host_syncpt,
                        cached.syncpoint_id,
                        hdr,
                        entries_bytes,
                        |wait_slice, entries, inc_slice| {
                            submitter.submit_gpfifo_batch(wait_slice, entries, inc_slice);
                        },
                    );
                    nv_trace(cached.device, nr, code, data, result);
                    return result;
                }
            }
        }
        let Some(&device) = self.fds.get(&fd) else {
            return nv_result::INVALID_INPUT;
        };
        let result = match device {
            NvDevice::Map => self.nvmap_ioctl(nr, data),
            NvDevice::HostAsGpu => self.as_gpu_ioctl(fd, nr, data, None),
            NvDevice::HostCtrl => self.ctrl_ioctl(fd, nr, data),
            NvDevice::HostGpu | NvDevice::HostNvdec | NvDevice::HostVic => {
                self.gpu_ioctl(fd, device, code, data, memory, inline_in)
            }
            NvDevice::HostCtrlGpu => self.ctrl_gpu_ioctl(nr, data),
            NvDevice::HostTsgGpu => self.tsg_gpu_ioctl(nr, data),
            NvDevice::HostProfGpu => nv_result::SUCCESS,
        };
        nv_trace(device, nr, code, data, result);
        result
    }

    /// Refreshes the cached direct submitter for `channel_fd` after `bind_channel`.
    fn refresh_channel_submitter(&mut self, channel_fd: u32, backend_channel: u64) {
        if self
            .last_submit_channel
            .as_ref()
            .is_some_and(|cached| cached.fd == channel_fd)
        {
            self.last_submit_channel = None;
        }
        if let Some(submitter) = self
            .gpu
            .as_ref()
            .and_then(|gpu| gpu.channel_submitter(backend_channel))
        {
            self.channel_submitters.insert(channel_fd, submitter);
        } else {
            self.channel_submitters.remove(&channel_fd);
        }
    }

    /// Take the guest-memory writes accumulated by the most recent ioctl (the
    /// semaphore releases executed pushbuffers produced), leaving the buffer empty.
    pub fn take_pending_guest_writes(&mut self) -> Vec<(u64, Vec<u8>)> {
        std::mem::take(&mut self.pending_guest_writes)
    }

    /// Dispatch an `Ioctl3` (an ioctl that also fills a caller-provided inline
    /// output buffer). Mirrors `Ioctl3`. Only `/dev/nvhost-ctrl-gpu` needs the
    /// inline buffer (`GetCharacteristics`/`GetTpcMasks`/`VsmsMapping`/`GetEngineInfo`);
    /// other devices ignore it and run the plain ioctl.
    pub fn ioctl3(&mut self, fd: u32, code: u32, data: &mut [u8], inline_out: &mut [u8]) -> u32 {
        let Some(&device) = self.fds.get(&fd) else {
            return nv_result::INVALID_INPUT;
        };
        let nr = code & 0xFF;
        match device {
            NvDevice::HostCtrlGpu => {
                let result = self.ctrl_gpu_ioctl3(nr, data, inline_out);
                nv_trace(device, nr, code, data, result);
                result
            }
            NvDevice::HostAsGpu => {
                let result = self.as_gpu_ioctl(fd, nr, data, Some(inline_out));
                nv_trace(device, nr, code, data, result);
                result
            }
            _ => self.ioctl(fd, code, data),
        }
    }

    /// `/dev/nvhost-ctrl-gpu` `Ioctl3`s: like [`ctrl_gpu_ioctl`](Self::ctrl_gpu_ioctl)
    /// but the result also goes to the caller's inline output buffer (the copy the
    /// NVN driver reads at the `buffer_address` it passed).
    fn ctrl_gpu_ioctl3(&mut self, nr: u32, data: &mut [u8], inline_out: &mut [u8]) -> u32 {
        match nr {
            // GetCharacteristics: fill both the main args' Characteristics and the
            // separate inline output buffer. Switch 2 (`Ounce` / T239 `ga10f`)
            // requests a 0xD0-byte characteristics struct (0xE0 total ioctl buf),
            // whereas Switch 1 (Maxwell GM20B) uses 0xA0 (0xB0 total ioctl buf).
            0x05 => {
                if inline_out.len() >= 0xd0 || data.len() >= 0xe0 {
                    self.is_switch2 = true;
                    write_u64(data, 0, 0xd0);
                    write_gpu_characteristics_s2(data, 16);
                    write_gpu_characteristics_s2(inline_out, 0);
                } else {
                    write_u64(data, 0, 0xa0);
                    write_gpu_characteristics(data, 16);
                    write_gpu_characteristics(inline_out, 0);
                }
                nv_result::SUCCESS
            }
            // GetTpcMasks: the tpc mask, into both the args and the inline buffer.
            0x06 => {
                if read_u32(data, 0) != 0 {
                    let mask = if self.is_switch2 { 0x3f } else { 0x3 };
                    write_u32(data, 16, mask);
                    write_u32(inline_out, 0, mask);
                }
                nv_result::SUCCESS
            }
            // VsmsMapping (Ioctl3 on Switch 2): write `{ u8 gpc_index, u8 tpc_index }`
            // pairs into `inline_out` (2 SMs per TPC across 6 TPCs on T239).
            0x13 => {
                if self.is_switch2 {
                    for (idx, pair) in inline_out.chunks_exact_mut(2).enumerate() {
                        pair[0] = 0; // gpc 0
                        pair[1] = u8::try_from((idx / 2) % 6).unwrap_or(0);
                    }
                    nv_result::SUCCESS
                } else {
                    if let Some(slot) = inline_out.get_mut(0..4) {
                        slot.copy_from_slice(&[0, 0, 0, 1]);
                    }
                    self.ctrl_gpu_ioctl(nr, data)
                }
            }
            // [S2] NVGPU_GPU_IOCTL_GET_ENGINE_INFO (0x1f): returns 16-byte
            // `engine_info_item { u32 engine_id, u32 engine_instance, s32 runlist_id, u32 reserved }`
            // entries for GR (0), GR_COPY (1), and ASYNC_CE (2).
            0x1f => {
                let items: [(u32, u32, i32, u32); 3] = [
                    (0, 0, 0, 0), // NVGPU_GPU_ENGINE_ID_GR
                    (1, 0, 0, 0), // NVGPU_GPU_ENGINE_ID_GR_COPY
                    (2, 0, 1, 0), // NVGPU_GPU_ENGINE_ID_ASYNC_CE
                ];
                let mut written = 0usize;
                for (i, &(eid, inst, runlist, res)) in items.iter().enumerate() {
                    let off = i * 16;
                    if off + 16 <= inline_out.len() {
                        write_u32(inline_out, off, eid);
                        write_u32(inline_out, off + 4, inst);
                        write_u32(
                            inline_out,
                            off + 8,
                            u32::from_ne_bytes(runlist.to_ne_bytes()),
                        );
                        write_u32(inline_out, off + 12, res);
                        written += 16;
                    }
                }
                write_u32(data, 0, u32::try_from(written).unwrap_or(0));
                nv_result::SUCCESS
            }
            _ => self.ctrl_gpu_ioctl(nr, data),
        }
    }

    /// `/dev/nvhost-ctrl-gpu` ioctls: the GPU's static characteristics + masks the
    /// NVN driver queries to build its device. Mirrors C#
    /// `NvHostCtrlGpuDeviceFile` (the same constants Ryujinx reports for a Maxwell
    /// Tegra X1 GM20B, with Switch 2 `ga10f` support when queried with 0xD0 buffer).
    fn ctrl_gpu_ioctl(&mut self, nr: u32, data: &mut [u8]) -> u32 {
        match nr {
            // ZcullGetCtxSize { out u32 size }
            0x01 => {
                write_u32(data, 0, 0x1);
                nv_result::SUCCESS
            }
            // ZcullGetInfo { out 10 u32 fields } (the GM20B zcull geometry)
            0x02 => {
                for (i, &v) in [0x20, 0x20, 0x400, 0x800, 0x20, 0x20, 0xc0, 0x20, 0x40, 0x10]
                    .iter()
                    .enumerate()
                {
                    write_u32(data, i * 4, v);
                }
                nv_result::SUCCESS
            }
            // ZbcSetTable (0x03) / ZbcQueryTable (0x04) / FlushL2 (0x07) / SetDeterministicOpts (0x1e).
            0x03 | 0x04 | 0x07 | 0x1e => nv_result::SUCCESS,
            // GetCharacteristics { u64 buffer_size; u64 buffer_address;
            //                      GpuCharacteristics[0xa0 or 0xd0] }.
            0x05 => {
                if data.len() >= 0xe0 {
                    self.is_switch2 = true;
                    write_u64(data, 0, 0xd0);
                    write_gpu_characteristics_s2(data, 16);
                } else {
                    write_u64(data, 0, 0xa0); // header.buffer_size
                    write_gpu_characteristics(data, 16);
                }
                nv_result::SUCCESS
            }
            // GetTpcMasks { u32 mask_buffer_size; ..; out u32 tpc_mask @0x10 }
            0x06 => {
                if read_u32(data, 0) != 0 {
                    let mask = if self.is_switch2 { 0x3f } else { 0x3 };
                    write_u32(data, 16, mask);
                }
                nv_result::SUCCESS
            }
            // NumVsms { out u32 num_vsms; u32 reserved }
            0x12 => {
                let count = if self.is_switch2 { 0xc } else { 0x2 };
                write_u32(data, 0, count);
                nv_result::SUCCESS
            }
            // VsmsMapping { u8 sm0_gpc, sm0_tpc, sm1_gpc, sm1_tpc; u32 reserved }
            0x13 => {
                if let Some(slot) = data.get_mut(0..4) {
                    slot.copy_from_slice(&[0, 0, 0, 1]);
                }
                nv_result::SUCCESS
            }
            // GetActiveSlotMask { out u32 slot; out u32 mask }
            0x14 => {
                write_u32(data, 0, 0x7);
                write_u32(data, 4, 0x1);
                nv_result::SUCCESS
            }
            // GetGpuTime { out u64 timestamp @0 } (monotonic nanoseconds masked to 56 bits,
            // matching C# `NvHostCtrlGpuDeviceFile.GetPTimerNanoSeconds`).
            0x1C => {
                static GPU_PTIMER: OnceLock<Instant> = OnceLock::new();
                let start = GPU_PTIMER.get_or_init(Instant::now);
                #[allow(clippy::cast_possible_truncation)]
                let ns = (start.elapsed().as_nanos() as u64) & 0x00ff_ffff_ffff_ffff;
                write_u64(data, 0, ns);
                nv_result::SUCCESS
            }
            _ => nv_result::NOT_SUPPORTED,
        }
    }

    /// Switch 2 `/dev/nvhost-tsg-gpu` (Time Slice Group) ioctls (magic `0x54` `'T'`).
    /// Per public Nintendo `SwitchBrew` `NV_services` documentation.
    #[allow(clippy::unused_self)]
    fn tsg_gpu_ioctl(&self, nr: u32, data: &mut [u8]) -> u32 {
        match nr {
            // 0x01 BIND_CHANNEL / 0x02 UNBIND_CHANNEL / 0x03 ENABLE / 0x04 DISABLE /
            // 0x05 PREEMPT / 0x07 SET_RUNLIST_INTERLEAVE / 0x08 SET_TIMESLICE /
            // 0x0b BIND_CHANNEL_EX / 0x0c READ_SINGLE_SM_ERROR_STATE /
            // 0x0d SET_L2_SECTOR_PROMOTION.
            0x01..=0x05 | 0x07 | 0x08 | 0x0b..=0x0d => nv_result::SUCCESS,
            // 0x09 EVENT_ID_CTRL { in u32 cmd, u32 event_id; out s32 event_fd; u32 pad }.
            0x09 => {
                write_u32(data, 8, 1);
                nv_result::SUCCESS
            }
            // 0x0a GET_TIMESLICE { out u32 timeslice_us } -> default 1300 us.
            0x0a => {
                write_u32(data, 0, 1300);
                nv_result::SUCCESS
            }
            _ => nv_result::NOT_SUPPORTED,
        }
    }

    fn nvmap_ioctl(&self, nr: u32, data: &mut [u8]) -> u32 {
        match nr {
            // Create { in u32 size; out u32 handle }
            0x01 => {
                let size = read_u32(data, 0);
                let created = self.nvmap.lock().create(size);
                created.map_or(nv_result::INVALID_INPUT, |handle| {
                    write_u32(data, 4, handle);
                    nv_result::SUCCESS
                })
            }
            // FromId { in u32 id; out u32 handle }
            0x03 => {
                let id = read_u32(data, 0);
                let found = self.nvmap.lock().handle_from_id(id);
                found.map_or(nv_result::INVALID_INPUT, |handle| {
                    write_u32(data, 4, handle);
                    nv_result::SUCCESS
                })
            }
            // Alloc { in u32 handle, heapmask, flags, align; u8 kind; ..pad..; u64 address }
            0x04 => {
                let handle = read_u32(data, 0);
                let align = read_u32(data, 12);
                let kind = data.get(16).copied().unwrap_or(0);
                let address = read_u64(data, 24);
                let (ok, size) = {
                    let mut nvmap = self.nvmap.lock();
                    let ok = nvmap.alloc(handle, align, kind, address);
                    let size = nvmap.get(handle).map_or(0, |h| h.size);
                    drop(nvmap);
                    (ok, size)
                };
                if ok {
                    if nv_trace_enabled() {
                        eprintln!(
                            "[nvmap-alloc] handle={handle} cpu={address:#x}..{:#x} size={size:#x}",
                            address + u64::from(size),
                        );
                    }
                    nv_result::SUCCESS
                } else {
                    nv_result::INVALID_INPUT
                }
            }
            // Free { in u32 handle; pad; out u64 address; out u32 size; out u32 flags }
            // Mirrors C# `NvMapDeviceFile.Free`: when `dupes > 1` remains, report
            // `address = 0`, `size = handle.size`, `flags = FlagNotFreedYet (1)`.
            0x05 => {
                const FLAG_NOT_FREED_YET: u32 = 1;
                let handle = read_u32(data, 0);
                let mut freed_dma = 0u32;
                let mut nvmap = self.nvmap.lock();
                if let Some(freed) = nvmap.free(handle) {
                    write_u64(data, 8, freed.address);
                    write_u32(data, 16, freed.size);
                    write_u32(data, 20, 0);
                    freed_dma = freed.dma_address;
                } else if let Some(still_alive) = nvmap.get(handle) {
                    write_u64(data, 8, 0);
                    write_u32(data, 16, still_alive.size);
                    write_u32(data, 20, FLAG_NOT_FREED_YET);
                }
                drop(nvmap);
                if freed_dma != 0 {
                    if let Some(gpu) = self.gpu.as_ref() {
                        gpu.unmap_host1x_buffer(freed_dma);
                    }
                }
                nv_result::SUCCESS
            }
            // GetId { out u32 id; in u32 handle }
            0x0E => {
                let handle = read_u32(data, 4);
                let id = self.nvmap.lock().get_id(handle);
                id.map_or(nv_result::INVALID_INPUT, |id| {
                    write_u32(data, 0, id);
                    nv_result::SUCCESS
                })
            }
            // Param { in u32 handle; in u32 param; out u32 result } -- the guest
            // queries a handle's size/alignment/heap/kind. Mirrors C#
            // `NvMapDeviceFile.Param`: an unknown handle or the unsupported `Base`
            // (3) parameter (and any other value) returns an error.
            0x09 => {
                let handle = self.nvmap.lock().get(read_u32(data, 0)).cloned();
                let Some(handle) = handle else {
                    return nv_result::INVALID_INPUT;
                };
                let result = match read_u32(data, 4) {
                    1 => handle.size,            // Size
                    2 => handle.align,           // Align
                    4 => 0x4000_0000,            // Heap (the constant C# reports)
                    5 => u32::from(handle.kind), // Kind
                    6 => 0,                      // Compr
                    _ => return nv_result::INVALID_INPUT,
                };
                write_u32(data, 8, result);
                nv_result::SUCCESS
            }
            _ => nv_result::NOT_SUPPORTED,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn as_gpu_ioctl(
        &mut self,
        fd: u32,
        nr: u32,
        data: &mut [u8],
        inline_out: Option<&mut [u8]>,
    ) -> u32 {
        if !self.as_spaces.contains_key(&fd) {
            return nv_result::INVALID_INPUT;
        }
        match nr {
            // AllocSpace { in u32 pages, page_size, flags; pad; in/out u64 offset }
            0x02 => {
                const FIXED_OFFSET: u32 = 0x1;
                let pages = u64::from(read_u32(data, 0));
                let page_size = u64::from(read_u32(data, 4)).max(0x1000);
                let flags = read_u32(data, 8);
                let offset_or_align = read_u64(data, 16);
                let size = pages.saturating_mul(page_size);
                let space = &mut self.as_spaces.get_mut(&fd).expect("as_gpu fd").space;
                let res = if (flags & FIXED_OFFSET) != 0 {
                    space.alloc_space_fixed(offset_or_align, size)
                } else {
                    let align = offset_or_align.max(page_size);
                    space.alloc_space(size, align)
                };
                if let Ok(va) = res {
                    write_u64(data, 16, va);
                    nv_result::SUCCESS
                } else {
                    write_u64(data, 16, 0);
                    nv_result::OUT_OF_MEMORY
                }
            }
            // FreeSpace { in u64 offset; u32 pages, page_size }
            0x03 => {
                let offset = read_u64(data, 0);
                let pages = u64::from(read_u32(data, 8));
                let page_size = u64::from(read_u32(data, 12)).max(0x1000);
                let size = pages.saturating_mul(page_size);
                let as_file = self.as_spaces.get_mut(&fd).expect("as_gpu fd");
                match as_file.space.free_space(offset, size) {
                    Ok(()) => {
                        if let (Some(gpu), Some(as_id)) = (&self.gpu, as_file.backend_id) {
                            gpu.as_unmap(as_id, offset, size);
                        }
                        nv_result::SUCCESS
                    }
                    Err(_) => nv_result::INVALID_INPUT,
                }
            }
            // MapBufferEx { u32 flags, kind, handle, page_size; u64 buffer_offset,
            //               mapping_size; in/out u64 offset }.
            0x06 => {
                const FIXED_OFFSET: u32 = 0x1;
                const REMAP_SUB_RANGE: u32 = 0x100;
                let flags = read_u32(data, 0);
                let handle = read_u32(data, 8);
                let buffer_offset = read_u64(data, 16);
                let offset = read_u64(data, 32);

                if (flags & REMAP_SUB_RANGE) != 0 {
                    let as_file = self.as_spaces.get_mut(&fd).expect("as_gpu fd");
                    let Some((nvmap_handle, base)) = as_file.space.translate(offset) else {
                        return nv_result::INVALID_INPUT;
                    };
                    let (Some(base), Some(va)) = (
                        base.checked_add(buffer_offset),
                        offset.checked_add(buffer_offset),
                    ) else {
                        return nv_result::INVALID_INPUT;
                    };
                    let mapping = GpuMapping {
                        nvmap_handle,
                        buffer_offset: base,
                        size: read_u64(data, 24),
                    };
                    let backend_id = as_file.backend_id;
                    return match as_file.space.map_fixed(va, mapping) {
                        Ok(()) => {
                            self.mirror_map_to_gpu(backend_id, va, &mapping, data);
                            nv_result::SUCCESS
                        }
                        Err(_) => nv_result::INVALID_INPUT,
                    };
                }

                let mut size = read_u64(data, 24);
                let Some((handle_size, handle_align)) = self
                    .nvmap
                    .lock()
                    .get(handle)
                    .map(|h| (u64::from(h.size), u64::from(h.align)))
                else {
                    return nv_result::INVALID_INPUT;
                };
                if size == 0 {
                    size = handle_size;
                }
                let mut page_size = u64::from(read_u32(data, 12));
                if page_size == 0 {
                    page_size = handle_align;
                }
                let mapping = GpuMapping {
                    nvmap_handle: handle,
                    buffer_offset,
                    size,
                };
                let as_file = self.as_spaces.get_mut(&fd).expect("as_gpu fd");
                let backend_id = as_file.backend_id;
                let mapped = if (flags & FIXED_OFFSET) != 0 {
                    as_file.space.map_fixed(offset, mapping).map(|()| offset)
                } else {
                    as_file.space.map_auto_aligned(mapping, page_size)
                };
                mapped.map_or(nv_result::INVALID_INPUT, |va| {
                    self.mirror_map_to_gpu(backend_id, va, &mapping, data);
                    write_u64(data, 32, va);
                    nv_result::SUCCESS
                })
            }
            // UnmapBuffer { in u64 offset }
            0x05 => {
                let offset = read_u64(data, 0);
                let as_file = self.as_spaces.get_mut(&fd).expect("as_gpu fd");
                match as_file.space.unmap(offset) {
                    Ok(mapping) => {
                        if let (Some(gpu), Some(as_id)) = (&self.gpu, as_file.backend_id) {
                            gpu.as_unmap(as_id, offset, mapping.size);
                        }
                        nv_result::SUCCESS
                    }
                    Err(_) => nv_result::INVALID_INPUT,
                }
            }
            // GetVaRegions { u64 unused; u32 buffer_size; u32 pad;
            //                VaRegion[2] regions } (+ optional Ioctl3 inline_out buffer).
            0x08 => {
                let (regions, total_bytes): (Vec<(u64, u64, u32)>, u32) = if self.is_switch2 {
                    let as_file = self.as_spaces.get(&fd).expect("as_gpu fd");
                    let start = as_file.va_start;
                    let end = as_file.va_end.max(start + 0x10_0000);
                    if as_file.va_split > start && as_file.va_split < end {
                        (
                            vec![
                                (start, as_file.va_split, 0x1000),
                                (as_file.va_split, end, 1u32 << as_file.big_page_shift),
                            ],
                            VA_REGIONS_TOTAL_SIZE,
                        )
                    } else {
                        // Switch 2 unified VA (`big_page_size = 0`, `va_range_split = 0`):
                        // single 4 KiB region spanning `[va_start .. va_end]`.
                        (
                            vec![(start, end, 0x1000)],
                            u32::try_from(VA_REGION_SIZE).unwrap_or(24),
                        )
                    }
                } else {
                    (AS_GPU_VA_REGIONS.to_vec(), VA_REGIONS_TOTAL_SIZE)
                };
                let write_entries = read_u32(data, 8) as usize / VA_REGION_SIZE;
                for (i, &(start, limit, page_size)) in
                    regions.iter().enumerate().take(write_entries)
                {
                    let base = 16 + i * VA_REGION_SIZE;
                    let pages = (limit - start) / u64::from(page_size);
                    write_u64(data, base, start);
                    write_u32(data, base + 8, page_size);
                    write_u32(data, base + 12, 0);
                    write_u64(data, base + 16, pages);
                }
                if let Some(inline) = inline_out {
                    let inline_entries = inline.len() / VA_REGION_SIZE;
                    for (i, &(start, limit, page_size)) in
                        regions.iter().enumerate().take(inline_entries)
                    {
                        let base = i * VA_REGION_SIZE;
                        let pages = (limit - start) / u64::from(page_size);
                        write_u64(inline, base, start);
                        write_u32(inline, base + 8, page_size);
                        write_u32(inline, base + 12, 0);
                        write_u64(inline, base + 16, pages);
                    }
                }
                write_u32(data, 8, total_bytes);
                nv_result::SUCCESS
            }
            // BindChannel (0x01) { in s32 channel_fd }
            0x01 => {
                let channel_fd = read_u32(data, 0);
                self.channel_as_fd.insert(channel_fd, fd);
                let backend_id = self.as_spaces.get(&fd).and_then(|a| a.backend_id);
                let mut bound_backend_channel = None;
                if let (Some(gpu), Some(as_id)) = (&self.gpu, backend_id) {
                    if let Some(&backend_channel) = self.backend_channels.get(&channel_fd) {
                        gpu.bind_channel(backend_channel, as_id);
                        bound_backend_channel = Some(backend_channel);
                    } else {
                        eprintln!("[nvdrv] BindChannel: fd {channel_fd} is not a GPU channel");
                    }
                }
                if let Some(backend_channel) = bound_backend_channel {
                    self.refresh_channel_submitter(channel_fd, backend_channel);
                }
                nv_result::SUCCESS
            }
            // InitializeEx (0x09) { in u32 flags, s32 as_fd, u32 big_page_size, u32 pad,
            //                       u64 va_range_start, u64 va_range_end, u64 va_range_split }
            0x09 => {
                let flags = read_u32(data, 0);
                let as_fd = read_u32(data, 4);
                let big_page_size = read_u32(data, 8);
                let va_start = read_u64(data, 16);
                let va_end = read_u64(data, 24);
                let va_split = read_u64(data, 32);
                if nv_trace_enabled() {
                    eprintln!(
                        "[nv-as-init] flags={flags:#x} as_fd={as_fd} big_page={big_page_size:#x} va={va_start:#x}..{va_end:#x} split={va_split:#x}"
                    );
                }
                let adopted_backend_as = self.gsv_as_registry.as_ref().and_then(|reg| {
                    let map = reg.lock();
                    map.get(&as_fd).copied().or_else(|| {
                        (as_fd == 0 && map.len() == 1).then(|| *map.values().next().unwrap())
                    })
                });
                if let Some(as_file) = self.as_spaces.get_mut(&fd) {
                    if let Some(shared_as) = adopted_backend_as {
                        if let Some(old_as) = as_file.backend_id {
                            if old_as != shared_as && !as_file.gsv_owned {
                                if let Some(gpu) = &self.gpu {
                                    gpu.destroy_address_space(old_as);
                                }
                            }
                        }
                        as_file.backend_id = Some(shared_as);
                        as_file.gsv_owned = true;
                        if nv_trace_enabled() {
                            eprintln!(
                                "[nv-as-init] adopted GSV address space gsv_as={as_fd} -> backend_as={shared_as}"
                            );
                        }
                    }
                    if big_page_size >= 0x1000 && big_page_size.is_power_of_two() {
                        as_file.big_page_shift = big_page_size.trailing_zeros();
                    } else if self.is_switch2 && big_page_size == 0 {
                        as_file.big_page_shift = 12; // 4 KiB unified pages
                    }
                    if va_end > va_start {
                        as_file.va_start = va_start;
                        as_file.va_end = va_end;
                        as_file.va_split = va_split;
                        as_file.space = GpuAddressSpace::new(va_start, va_end - va_start);
                    } else if self.is_switch2 {
                        as_file.va_start = 0x0800_0000;
                        as_file.va_end = 0xC0_0000_0000;
                        as_file.va_split = 0;
                        as_file.space = GpuAddressSpace::new(0x0800_0000, 0xBF_F800_0000);
                    }
                }
                let mut rebound = Vec::new();
                if let (Some(gpu), Some(shared_as)) = (&self.gpu, adopted_backend_as) {
                    for (&ch_fd, &bound_as_fd) in &self.channel_as_fd {
                        if bound_as_fd == fd {
                            if let Some(&backend_ch) = self.backend_channels.get(&ch_fd) {
                                gpu.bind_channel(backend_ch, shared_as);
                                rebound.push((ch_fd, backend_ch));
                            }
                        }
                    }
                }
                for (ch_fd, backend_ch) in rebound {
                    self.refresh_channel_submitter(ch_fd, backend_ch);
                }
                nv_result::SUCCESS
            }
            // [S2] NVGPU_AS_IOCTL_GET_SYNC_RO_MAP (0x0b): returns GPU VA of
            // read-only syncpoint shim (above user + GSV VA partitions).
            0x0b => {
                write_u64(data, 0, 0x0000_00F0_0000_0000); // base_gpuva
                write_u32(data, 8, 0x1000); // sync_size (4 KiB per syncpt)
                write_u32(data, 12, 512); // num_syncpoints
                nv_result::SUCCESS
            }
            // [S2] NVGPU_AS_IOCTL_MAPPING_MODIFY (0x0c): acknowledge kind update.
            0x0c => nv_result::SUCCESS,
            // [S2] NVGPU_AS_IOCTL_REMAP (0x0d): 40-byte Switch 2 remap entries.
            0x0d => {
                const S2_REMAP_SIZE: usize = 40;
                let (page_shift, backend_id) = {
                    let as_file = self.as_spaces.get(&fd).expect("as_gpu fd");
                    (as_file.big_page_shift, as_file.backend_id)
                };
                let need_gpu_map = self.gpu.is_some() && backend_id.is_some();
                let mut ops = RemapOpBuf::new();
                {
                    let mut nvmap_guard = None;
                    for chunk in data.chunks_exact(S2_REMAP_SIZE) {
                        let mem_handle = read_u32(chunk, 8);
                        let mem_off_pages = read_u64(chunk, 16);
                        let virt_off_pages = read_u64(chunk, 24);
                        let num_pages = read_u64(chunk, 32);
                        let gpu_va = virt_off_pages << page_shift;
                        let size = num_pages << page_shift;
                        if size == 0 {
                            continue;
                        }
                        if mem_handle == 0 {
                            ops.push(PreparedRemapOp::Unmap { gpu_va, size });
                        } else {
                            let buf_off = mem_off_pages << page_shift;
                            let gpu_map = if need_gpu_map {
                                let nvmap = nvmap_guard.get_or_insert_with(|| self.nvmap.lock());
                                nvmap.get(mem_handle).and_then(|backing| {
                                    backing
                                        .allocated
                                        .then_some((backing.address.wrapping_add(buf_off), 0u8))
                                })
                            } else {
                                None
                            };
                            ops.push(PreparedRemapOp::Map {
                                gpu_va,
                                mapping: GpuMapping {
                                    nvmap_handle: mem_handle,
                                    buffer_offset: buf_off,
                                    size,
                                },
                                gpu_map,
                            });
                        }
                    }
                    drop(nvmap_guard);
                }
                if !ops.is_empty() {
                    let as_file = self.as_spaces.get_mut(&fd).expect("as_gpu fd");
                    let gpu = self.gpu.as_deref();
                    for op in ops.iter() {
                        match *op {
                            PreparedRemapOp::Unmap { gpu_va, size } => {
                                let _ = as_file.space.unmap_range(gpu_va, size);
                                if let (Some(gpu), Some(as_id)) = (gpu, backend_id) {
                                    gpu.as_unmap(as_id, gpu_va, size);
                                }
                            }
                            PreparedRemapOp::Map {
                                gpu_va,
                                mapping,
                                gpu_map,
                            } => {
                                let _ = as_file.space.unmap_range(gpu_va, mapping.size);
                                let _ = as_file.space.map_fixed(gpu_va, mapping);
                                if let (Some(gpu), Some(as_id), Some((cpu_va, kind))) =
                                    (gpu, backend_id, gpu_map)
                                {
                                    gpu.as_map(as_id, cpu_va, gpu_va, mapping.size, kind);
                                }
                            }
                        }
                    }
                }
                nv_result::SUCCESS
            }
            // Remap (0x14): array of 20-byte RemapArguments { u16 flags, u16 kind,
            // s32 nvmap_handle, u32 map_offset, u32 gpu_offset, u32 pages }.
            0x14 => {
                let shift = self.as_spaces.get(&fd).map_or(16, |a| a.big_page_shift);
                let mut ops = RemapOpBuf::new();
                let mut result = nv_result::SUCCESS;
                {
                    let mut nvmap_guard = None;
                    for entry in data.chunks_exact(20) {
                        let kind = u8::try_from(u16::from_le_bytes([entry[2], entry[3]]) & 0xFF)
                            .expect("masked to byte");
                        let nvmap_handle =
                            u32::from_le_bytes([entry[4], entry[5], entry[6], entry[7]]);
                        let map_offset = u64::from(u32::from_le_bytes([
                            entry[8], entry[9], entry[10], entry[11],
                        ])) << shift;
                        let gpu_va = u64::from(u32::from_le_bytes([
                            entry[12], entry[13], entry[14], entry[15],
                        ])) << shift;
                        let size = u64::from(u32::from_le_bytes([
                            entry[16], entry[17], entry[18], entry[19],
                        ])) << shift;

                        if nvmap_handle == 0 {
                            if size != 0 {
                                ops.push(PreparedRemapOp::Unmap { gpu_va, size });
                            }
                        } else {
                            let Some((allocated, backing_kind, backing_addr)) = nvmap_guard
                                .get_or_insert_with(|| self.nvmap.lock())
                                .get(nvmap_handle)
                                .map(|b| (b.allocated, b.kind, b.address))
                            else {
                                result = nv_result::INVALID_INPUT;
                                break;
                            };
                            if size == 0 {
                                continue;
                            }
                            let gpu_map = allocated.then(|| {
                                let eff_kind = if kind == 0xFF { backing_kind } else { kind };
                                (backing_addr.wrapping_add(map_offset), eff_kind)
                            });
                            ops.push(PreparedRemapOp::Map {
                                gpu_va,
                                mapping: GpuMapping {
                                    nvmap_handle,
                                    buffer_offset: map_offset,
                                    size,
                                },
                                gpu_map,
                            });
                        }
                    }
                    drop(nvmap_guard);
                }
                if !ops.is_empty() {
                    let as_file = self.as_spaces.get_mut(&fd).expect("as_gpu fd");
                    let backend_id = as_file.backend_id;
                    let gpu = self.gpu.as_deref();
                    for op in ops.iter() {
                        match *op {
                            PreparedRemapOp::Unmap { gpu_va, size } => {
                                let _ = as_file.space.unmap_range(gpu_va, size);
                                if let (Some(gpu), Some(as_id)) = (gpu, backend_id) {
                                    gpu.as_unmap(as_id, gpu_va, size);
                                }
                            }
                            PreparedRemapOp::Map {
                                gpu_va,
                                mapping,
                                gpu_map,
                            } => {
                                let _ = as_file.space.unmap_range(gpu_va, mapping.size);
                                let _ = as_file.space.map_fixed(gpu_va, mapping);
                                if let (Some(gpu), Some(as_id), Some((cpu_va, eff_kind))) =
                                    (gpu, backend_id, gpu_map)
                                {
                                    gpu.as_map(as_id, cpu_va, gpu_va, mapping.size, eff_kind);
                                }
                            }
                        }
                    }
                }
                result
            }
            _ => nv_result::NOT_SUPPORTED,
        }
    }

    /// Mirror a successful `MapBufferEx` into the GPU executor's page table.
    fn mirror_map_to_gpu(
        &self,
        backend_id: Option<u64>,
        gpu_va: u64,
        mapping: &GpuMapping,
        data: &[u8],
    ) {
        let (Some(gpu), Some(as_id)) = (&self.gpu, backend_id) else {
            return;
        };
        let backing = {
            let nvmap = self.nvmap.lock();
            nvmap.get(mapping.nvmap_handle).cloned()
        };
        let Some(backing) = backing else {
            return;
        };
        if !backing.allocated {
            return;
        }
        let raw_kind = u8::try_from(read_u32(data, 4) & 0xFF).expect("masked to a byte");
        let kind = if raw_kind == 0xFF {
            backing.kind
        } else {
            raw_kind
        };
        let cpu_va = backing.address.wrapping_add(mapping.buffer_offset);
        gpu.as_map(as_id, cpu_va, gpu_va, mapping.size, kind);
    }

    fn ctrl_ioctl(&mut self, fd: u32, nr: u32, data: &mut [u8]) -> u32 {
        match nr {
            // SyncptRead (0x14) / SyncptReadMax (0x1a) { in u32 id; out u32 value }.
            // Both take an `NvFence` and write a syncpoint value (C#
            // `SyncptReadMinOrMax`): the read form refreshes and returns min
            // (C# `ReadSyncpointValue` = `UpdateMin`), the max form returns the
            // submit-side target. On the legacy path work completes at submit,
            // so the current value serves as both.
            0x14 | 0x1a => {
                let id = read_u32(data, 0) as usize;
                self.syncpoints
                    .read(id)
                    .map_or(nv_result::INVALID_INPUT, |value| {
                        let out = if self.gpu.is_some() {
                            let id32 = u32::try_from(id).unwrap_or(u32::MAX);
                            if nr == 0x1a {
                                self.host_syncpt.read_syncpoint_max_value(id32)
                            } else {
                                self.host_syncpt.update_min(id32, value)
                            }
                        } else {
                            value
                        };
                        write_u32(data, 4, out);
                        nv_result::SUCCESS
                    })
            }
            // SyncptIncr { in u32 id }: advance the syncpoint by one (C#
            // `HostSyncpoint.Increment`); an out-of-range id is rejected.
            0x15 => {
                let id = read_u32(data, 0) as usize;
                self.syncpoints
                    .increment(id)
                    .map_or(nv_result::INVALID_INPUT, |_| nv_result::SUCCESS)
            }
            // SyncptWait { in u32 id, thresh; in i32 timeout; out u32 value }
            0x16 => self.ctrl_syncpt_wait(data),
            // SyncptWaitEx { in NvFence { u32 id, value }; in i32 timeout; out u32 value }
            // (C# `NvHostCtrlDeviceFile.SyncptWaitEx` -> `EventWait(isAsync: false, isWaitEventCmd: false)`).
            0x19 => self.ctrl_event_wait(fd, data, false, false),
            // GetConfig (0x1b): in production mode Horizon returns
            // `NotAvailableInProduction` translated to `InvalidValue` (`INVALID_INPUT`),
            // matching C# `NvHostCtrlDeviceFile.GetConfig`.
            0x1b => nv_result::INVALID_INPUT,
            // EventSignal { in u32 user_event_id }: cancel the slot's armed
            // wait and clear its guest event (C# `EventSignal` ->
            // `NvHostEvent.Cancel` + `UpdateMin`).
            0x1c => {
                let slot = (read_u32(data, 0) & 0xFFFF) as usize;
                let Some(id) = self
                    .ctrl_events
                    .get(&fd)
                    .and_then(|ev| ev.get(slot).filter(|s| s.registered).map(|s| s.fence_id))
                else {
                    return nv_result::INVALID_INPUT;
                };
                self.ctrl_event_cancel(fd, slot);
                let gpu_value = self.syncpoints.read(id as usize).unwrap_or(0);
                // The refreshed min is only cached (C# `UpdateMin(hostEvent.Fence.Id)`).
                let _ = self.host_syncpt.update_min(id, gpu_value);
                nv_result::SUCCESS
            }
            // EventWait (0x1d) / EventWaitAsync (0x1e)
            // { in NvFence { u32 id, value }; in i32 timeout; inout u32 value }.
            0x1d => self.ctrl_event_wait(fd, data, false, true),
            0x1e => self.ctrl_event_wait(fd, data, true, false),
            // EventRegister { in u32 user_event_id }: (re)register the event
            // slot (C# unregisters any existing event first, then allocates).
            0x1f => {
                let user_event_id = read_u32(data, 0) as usize;
                let result = self.ctrl_event_unregister(fd, user_event_id);
                if result == nv_result::SUCCESS {
                    if let Some(slot) = self
                        .ctrl_events
                        .get_mut(&fd)
                        .and_then(|ev| ev.get_mut(user_event_id))
                    {
                        slot.registered = true;
                        slot.shared
                            .state
                            .store(ctrl_event_state::AVAILABLE, Ordering::Release);
                        slot.fence_id = 0;
                        slot.fence_value = 0;
                        slot.failing_count = 0;
                        slot.previous_failing_fence = (u32::MAX, 0);
                        slot.shared.waiter_gen.fetch_add(1, Ordering::AcqRel);
                        slot.shared
                            .gpu_signaled_reset
                            .store(false, Ordering::Release);
                        slot.shared.event.clear();
                    }
                }
                result
            }
            // EventUnregister { in u32 user_event_id }.
            0x20 => {
                let user_event_id = read_u32(data, 0) as usize;
                self.ctrl_event_unregister(fd, user_event_id)
            }
            // EventKill { in u64 event_mask }: unregister every event whose
            // mask bit is set (a `Waiting` event reports the failure through
            // the aggregated result, C# `EventKill`).
            0x21 => {
                let mask = u64::from(read_u32(data, 0)) | (u64::from(read_u32(data, 4)) << 32);
                let mut result = nv_result::SUCCESS;
                for event_id in 0..CTRL_EVENTS_COUNT {
                    if mask & (1 << event_id) != 0 {
                        let tmp = self.ctrl_event_unregister(fd, event_id);
                        if tmp != nv_result::SUCCESS {
                            result = tmp;
                        }
                    }
                }
                result
            }
            _ => nv_result::NOT_SUPPORTED,
        }
    }

    /// `/dev/nvhost-ctrl` `SyncptWait` (ioctl 0x16): waits up to `timeout` ms
    /// (off-core when the caller supports it) for `syncpoints[id]` to reach
    /// `thresh`, writing back the refreshed value.
    fn ctrl_syncpt_wait(&mut self, data: &mut [u8]) -> u32 {
        let id = read_u32(data, 0) as usize;
        let thresh = read_u32(data, 4);
        let timeout_ms = i32::from_ne_bytes(read_u32(data, 8).to_ne_bytes());
        if id >= crate::services::syncpoints::MAX_SYNCPOINTS {
            return nv_result::INVALID_INPUT;
        }
        let mut result = self.syncpoints.wait(id, thresh);
        if result == WaitResult::Pending && timeout_ms != 0 && self.can_defer_waits {
            let reached = ServiceEvent::new();
            let signal = reached.clone();
            if self
                .syncpoints
                .register_callback(id, thresh, Box::new(move || signal.signal()))
                .is_some()
            {
                let timeout = u64::try_from(timeout_ms).map_or(DEFERRED_WAIT_CAP, |ms| {
                    std::time::Duration::from_millis(ms).min(DEFERRED_WAIT_CAP)
                });
                self.deferred_wait = Some(DeferredFenceWait {
                    reached,
                    timeout_ns: u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX),
                    timeout_value: Some(self.syncpoints.read(id).unwrap_or(0)),
                });
                // The reply is written before the wait: answer for the fence
                // being reached, `timeout_value` covers the other outcome.
                write_u32(data, 12, thresh);
                return nv_result::SUCCESS;
            }
            result = WaitResult::Signalled;
        } else if result == WaitResult::Pending && timeout_ms != 0 {
            let duration = if timeout_ms < 0 {
                std::time::Duration::from_millis(250)
            } else {
                std::time::Duration::from_millis(u64::try_from(timeout_ms).unwrap_or(0).min(250))
            };
            let (tx, rx) = std::sync::mpsc::channel();
            match self.syncpoints.register_callback(
                id,
                thresh,
                Box::new(move || {
                    let _ = tx.send(());
                }),
            ) {
                None => {
                    result = WaitResult::Signalled;
                }
                Some(handle) => {
                    if rx.recv_timeout(duration).is_ok() {
                        result = WaitResult::Signalled;
                    } else {
                        self.syncpoints.unregister_callback(id, handle);
                        result = self.syncpoints.wait(id, thresh);
                    }
                }
            }
        }
        if let Some(value) = self.syncpoints.read(id) {
            let out = if self.gpu.is_some() {
                self.host_syncpt
                    .update_min(u32::try_from(id).unwrap_or(u32::MAX), value)
            } else {
                value
            };
            write_u32(data, 12, out);
        }
        match result {
            WaitResult::Signalled => nv_result::SUCCESS,
            WaitResult::Pending => nv_result::TIMEOUT,
        }
    }

    /// `NvHostCtrl` `EventWait`/`EventWaitAsync`/`SyncptWaitEx` core (C#
    /// `NvHostCtrlDeviceFile.EventWait`): `Success` with the syncpoint's
    /// current min when the fence has expired (checked against the cached min,
    /// then again after refreshing it from the GPU); a zero timeout polls
    /// (`TryAgain` = `Timeout`); otherwise arm an event slot -- registering a
    /// GPU-syncpoint callback that signals the slot's guest event -- and report
    /// `TryAgain` (`Timeout`) with the encoded event id the guest passes to
    /// `QueryEvent`.
    #[allow(clippy::too_many_lines)]
    fn ctrl_event_wait(
        &mut self,
        fd: u32,
        data: &mut [u8],
        is_async: bool,
        is_wait_event_cmd: bool,
    ) -> u32 {
        let id = read_u32(data, 0);
        let thresh = read_u32(data, 4);
        let timeout = i32::from_ne_bytes(read_u32(data, 8).to_ne_bytes());
        if id as usize >= crate::services::syncpoints::MAX_SYNCPOINTS {
            return nv_result::INVALID_INPUT;
        }

        // Legacy path (no GPU executor): work completed at submit, so the
        // shared-set value decides expiry directly.
        if self.gpu.is_none() {
            if self.syncpoints.wait(id as usize, thresh) == WaitResult::Signalled {
                if let Some(value) = self.syncpoints.read(id as usize) {
                    write_u32(data, 12, value);
                }
                return nv_result::SUCCESS;
            }
        } else {
            // C#: expired against the cached min?
            if self.host_syncpt.is_syncpoint_expired(id, thresh) {
                write_u32(data, 12, self.host_syncpt.read_syncpoint_min_value(id));
                return nv_result::SUCCESS;
            }
            // Refresh the cache from the GPU and re-check.
            let gpu_value = self.syncpoints.read(id as usize).unwrap_or(0);
            let new_min = self.host_syncpt.update_min(id, gpu_value);
            if self.host_syncpt.is_syncpoint_expired(id, thresh) {
                write_u32(data, 12, new_min);
                return nv_result::SUCCESS;
            }
        }

        if timeout == 0 {
            return nv_result::TRY_AGAIN;
        }

        // Arm a slot: the async form uses the caller-supplied slot (the
        // `value` field), the wait/SyncptWaitEx form picks a free slot
        // preferring one already bound to this fence id (C# `GetFreeEventLocked`).
        let slot = if is_async {
            let slot = read_u32(data, 12) as usize;
            let registered = self
                .ctrl_events
                .get(&fd)
                .and_then(|ev| ev.get(slot))
                .is_some_and(|s| s.registered);
            if !registered {
                return nv_result::INVALID_INPUT;
            }
            slot
        } else {
            match self.ctrl_get_free_event(fd, id) {
                Some(slot) => slot,
                None => return nv_result::INVALID_INPUT,
            }
        };
        let failing_fallback = {
            let Some(slot_ref) = self
                .ctrl_events
                .get_mut(&fd)
                .and_then(|ev| ev.get_mut(slot))
            else {
                return nv_result::INVALID_INPUT;
            };
            let state = slot_ref.shared.state.load(Ordering::Acquire);
            if !matches!(
                state,
                ctrl_event_state::AVAILABLE
                    | ctrl_event_state::SIGNALED
                    | ctrl_event_state::CANCELLED
            ) {
                return nv_result::INVALID_INPUT;
            }

            // If the previous wait on this slot was signaled by the GPU, reset the
            // consecutive-failure counter (mirrors C# `GpuSignaled -> ResetFailingState`).
            if slot_ref
                .shared
                .gpu_signaled_reset
                .swap(false, Ordering::AcqRel)
            {
                slot_ref.failing_count = 0;
                slot_ref.previous_failing_fence = (u32::MAX, 0);
            }
            slot_ref.failing_count >= 2
        };

        // C# NvHostEvent.Wait: record the fence, go Waiting, then either the
        // CPU-side fallback (a fence that timed out/cancelled twice while the
        // GPU compiles shaders) or a GPU callback that signals the guest event
        // when the threshold is crossed.
        if failing_fallback && self.can_defer_waits {
            self.defer_failing_fence_wait(fd, slot, id, thresh);
            write_u32(data, 12, thresh);
            return nv_result::SUCCESS;
        }
        if failing_fallback {
            self.blocking_syncpoint_wait(id as usize, thresh);
            if let Some(slot_ref) = self
                .ctrl_events
                .get_mut(&fd)
                .and_then(|ev| ev.get_mut(slot))
            {
                slot_ref.failing_count = 0;
                slot_ref.previous_failing_fence = (u32::MAX, 0);
                slot_ref
                    .shared
                    .state
                    .store(ctrl_event_state::SIGNALED, Ordering::Release);
                slot_ref.shared.event.signal();
            }
            write_u32(data, 12, thresh);
            return nv_result::SUCCESS;
        }
        let (shared, generation) = {
            let slot_ref = &mut self.ctrl_events.get_mut(&fd).expect("ctrl_events")[slot];
            slot_ref.fence_id = id;
            slot_ref.fence_value = thresh;
            slot_ref.waiter = None;
            // Clear any leftover signal from a prior completed wait before
            // registering the new syncpoint callback.
            slot_ref.shared.event.clear();
            let generation = slot_ref.shared.waiter_gen.fetch_add(1, Ordering::AcqRel) + 1;
            slot_ref
                .shared
                .state
                .store(ctrl_event_state::WAITING, Ordering::Release);
            (Arc::clone(&slot_ref.shared), generation)
        };
        let callback = Box::new(move || {
            if shared.waiter_gen.load(Ordering::Acquire) != generation {
                return;
            }
            if shared
                .state
                .compare_exchange(
                    ctrl_event_state::WAITING,
                    ctrl_event_state::SIGNALED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
            {
                shared.gpu_signaled_reset.store(true, Ordering::Release);
                shared.event.signal();
            }
        });
        let waiter = self
            .syncpoints
            .register_callback(id as usize, thresh, callback);
        if let Some(slot_ref) = self
            .ctrl_events
            .get_mut(&fd)
            .and_then(|ev| ev.get_mut(slot))
        {
            slot_ref.waiter = waiter;
        }

        // C# encodes where the guest finds the wait handle: `EventWait` packs
        // the fence id high with flag 0x10000000; `EventWaitAsync` /
        // `SyncptWaitEx` pack `id << 4`; both carry the event slot low.
        let encoded = if is_wait_event_cmd {
            ((id & 0xFFF) << 16) | 0x1000_0000 | u32::try_from(slot).unwrap_or(0)
        } else {
            (id << 4) | u32::try_from(slot).unwrap_or(0)
        };
        write_u32(data, 12, encoded);
        nv_result::TRY_AGAIN
    }

    /// Pick a free event slot for a wait-form `EventWait`, preferring a slot
    /// whose last fence used the same syncpoint, else auto-registering the
    /// first unregistered slot, else the last free registered slot (C#
    /// `GetFreeEventLocked`, with unregistered slots standing in for C#'s
    /// null entries).
    fn ctrl_get_free_event(&mut self, fd: u32, id: u32) -> Option<usize> {
        let events = self.ctrl_events.get_mut(&fd)?;
        let mut last_free = None;
        let mut first_unregistered = None;
        for (index, slot) in events.iter().enumerate() {
            if slot.registered {
                let state = slot.shared.state.load(Ordering::Acquire);
                if matches!(
                    state,
                    ctrl_event_state::AVAILABLE
                        | ctrl_event_state::SIGNALED
                        | ctrl_event_state::CANCELLED
                ) {
                    last_free = Some(index);
                    if slot.fence_id == id {
                        return Some(index);
                    }
                }
            } else if first_unregistered.is_none() {
                first_unregistered = Some(index);
            }
        }
        if let Some(index) = first_unregistered {
            let slot = &mut events[index];
            slot.registered = true;
            slot.shared
                .state
                .store(ctrl_event_state::AVAILABLE, Ordering::Release);
            slot.shared.event.clear();
            return Some(index);
        }
        last_free
    }

    /// Cancel a slot's armed wait (C# `NvHostEvent.Cancel`): unregister the
    /// GPU waiter, track the failing fence (two consecutive cancels of the
    /// same fence trigger the CPU-wait fallback on the next arm), flip a
    /// `Waiting` slot to `Cancelled`, and clear the guest event.
    fn ctrl_event_cancel(&mut self, fd: u32, slot: usize) {
        let Some(slot_ref) = self
            .ctrl_events
            .get_mut(&fd)
            .and_then(|ev| ev.get_mut(slot))
        else {
            return;
        };
        slot_ref.shared.waiter_gen.fetch_add(1, Ordering::AcqRel);
        let old_state = slot_ref
            .shared
            .state
            .swap(ctrl_event_state::CANCELLED, Ordering::AcqRel);
        if slot_ref
            .shared
            .gpu_signaled_reset
            .swap(false, Ordering::AcqRel)
        {
            slot_ref.failing_count = 0;
            slot_ref.previous_failing_fence = (u32::MAX, 0);
        }
        if let Some(handle) = slot_ref.waiter.take() {
            if old_state == ctrl_event_state::WAITING {
                self.syncpoints
                    .unregister_callback(slot_ref.fence_id as usize, handle);
                let fence = (slot_ref.fence_id, slot_ref.fence_value);
                if slot_ref.previous_failing_fence == fence {
                    slot_ref.failing_count += 1;
                } else {
                    slot_ref.failing_count = 1;
                    slot_ref.previous_failing_fence = fence;
                }
            }
        }
        slot_ref.shared.event.clear();
    }

    /// `EventUnregister`'s body (shared with register/kill): an out-of-range
    /// id is invalid, an unregistered slot is a no-op success, a free slot is
    /// released, and a `Waiting` slot is `Busy` (C# `EventUnregister`).
    fn ctrl_event_unregister(&mut self, fd: u32, user_event_id: usize) -> u32 {
        let Some(slot) = self
            .ctrl_events
            .get_mut(&fd)
            .and_then(|ev| ev.get_mut(user_event_id))
        else {
            return nv_result::INVALID_INPUT;
        };
        if !slot.registered {
            return nv_result::SUCCESS;
        }
        match slot.shared.state.load(Ordering::Acquire) {
            ctrl_event_state::AVAILABLE
            | ctrl_event_state::SIGNALED
            | ctrl_event_state::CANCELLED => {
                slot.registered = false;
                slot.shared.event.clear();
                nv_result::SUCCESS
            }
            _ => nv_result::BUSY,
        }
    }

    /// The off-core form of the failing-fence fallback: leaves `slot` signaled
    /// and hands the wait back to the caller. The slot is free again right away --
    /// only the parked thread could use it -- and its guest event signals once the
    /// fence is really reached, unless the slot has been re-armed by then.
    fn defer_failing_fence_wait(&mut self, fd: u32, slot: usize, id: u32, thresh: u32) {
        let Some(slot_ref) = self
            .ctrl_events
            .get_mut(&fd)
            .and_then(|ev| ev.get_mut(slot))
        else {
            return;
        };
        slot_ref.failing_count = 0;
        slot_ref.previous_failing_fence = (u32::MAX, 0);
        slot_ref.fence_id = id;
        slot_ref.fence_value = thresh;
        slot_ref.waiter = None;
        slot_ref.shared.event.clear();
        let generation = slot_ref.shared.waiter_gen.fetch_add(1, Ordering::AcqRel) + 1;
        slot_ref
            .shared
            .state
            .store(ctrl_event_state::SIGNALED, Ordering::Release);
        let shared = Arc::clone(&slot_ref.shared);

        let reached = ServiceEvent::new();
        let signal = reached.clone();
        let callback = Box::new(move || {
            if shared.waiter_gen.load(Ordering::Acquire) == generation {
                shared.event.signal();
            }
            signal.signal();
        });
        if self
            .syncpoints
            .register_callback(id as usize, thresh, callback)
            .is_some()
        {
            self.deferred_wait = Some(DeferredFenceWait {
                reached,
                timeout_ns: u64::try_from(DEFERRED_WAIT_CAP.as_nanos()).unwrap_or(u64::MAX),
                timeout_value: None,
            });
        }
    }

    /// Wait CPU-side for a syncpoint to reach `thresh`, clamped to 10 seconds --
    /// the C# `NvHostEvent.Wait` `_failingCount == 2` fallback
    /// (`Fence.Wait(gpuContext, Timeout.InfiniteTimeSpan)`). Built on the
    /// callback seam so it stays graphics-free.
    fn blocking_syncpoint_wait(&self, id: usize, thresh: u32) {
        let (tx, rx) = std::sync::mpsc::channel();
        if let Some(handle) = self.syncpoints.register_callback(
            id,
            thresh,
            Box::new(move || {
                let _ = tx.send(());
            }),
        ) {
            if rx
                .recv_timeout(std::time::Duration::from_millis(250))
                .is_err()
            {
                self.syncpoints.unregister_callback(id, handle);
            }
        }
    }

    /// Resolve a `QueryEvent` id for `/dev/nvhost-ctrl` to the slot's guest
    /// event: both encodings carry the slot and the syncpoint id, and the slot
    /// must be registered with a matching armed fence (C#
    /// `NvHostCtrlDeviceFile.QueryEvent`).
    #[must_use]
    pub fn ctrl_query_event(&self, fd: u32, event_id: u32) -> Option<ServiceEvent> {
        let (slot, syncpoint_id) = if (event_id >> 28) == 1 {
            (event_id & 0xFFFF, (event_id >> 16) & 0xFFF)
        } else {
            (event_id & 0xFF, event_id >> 4)
        };
        let slot = self.ctrl_events.get(&fd)?.get(slot as usize)?;
        (slot.registered && slot.fence_id == syncpoint_id).then(|| slot.shared.event.clone())
    }

    /// Whether `fd` names the `/dev/nvhost-ctrl` device (its `QueryEvent`
    /// resolves through the event-slot table rather than a per-device event).
    #[must_use]
    pub fn is_ctrl_fd(&self, fd: u32) -> bool {
        self.fds.get(&fd) == Some(&NvDevice::HostCtrl)
    }

    /// `/dev/nvhost-gpu` channel ioctls. The ioctl `code`'s magic byte
    /// (`(code >> 8) & 0xFF`) disambiguates numbers that collide across magic
    /// classes (e.g. nr `0x01` is `Submit` under `NvHostCustomMagic` but
    /// `SetNvMapFd` under `NvHostMagic`). Mirrors C# `NvHostChannelDeviceFile.Ioctl`
    /// / `NvHostGpuDeviceFile`. Most channel-setup ioctls are C# stubs (the GPU
    /// completes work synchronously here), so they ack; the ones with real state --
    /// the channel syncpoint/fence and the validated priority/timeslice -- are
    /// modelled. Without these, the guest's GPU channel setup fails after
    /// `BindChannel` and it never reaches `SubmitGpfifo`, so the GPU worker thread
    /// busy-waits forever on syncpoint progress.
    fn gpu_ioctl(
        &mut self,
        fd: u32,
        device: NvDevice,
        code: u32,
        data: &mut [u8],
        memory: Option<&dyn RequestMemory>,
        inline_in: &[u8],
    ) -> u32 {
        let magic = (code >> 8) & 0xFF;
        let nr = code & 0xFF;
        match (magic, nr) {
            // --- Acknowledged ioctls (C# returns Success without modelling state) ---
            // NvHostMagic (0x48): SetNvMapFd (0x01, channels read nvmap handles
            //   directly), SetTimeout (0x03), AllocObjCtx (0x09), ZcullBind (0x0b),
            //   SetErrorNotifier (0x0c).
            // NvHostCustomMagic (0x00): SetSubmitTimeout (0x07), MapCommandBuffer
            //   (0x09), UnmapCommandBuffer (0x0a) -- work completes synchronously
            //   here, so there is no DMA command-buffer mapping to track.
            // NvGpuMagic (0x47): SetUserData (0x14).
            // [S2] NVGPU_IOCTL_CHANNEL_SET_PREEMPTION_MODE (0x1f) / CHANNEL_OPEN (0x20)
            // share the same empty success acknowledgement as the Switch 1 no-op ioctls.
            (NV_HOST_MAGIC, 0x01 | 0x03 | 0x09 | 0x0b | 0x0c | 0x1f | 0x20)
            | (NV_HOST_CUSTOM_MAGIC, 0x07)
            | (NV_GPU_MAGIC, 0x14) => nv_result::SUCCESS,
            // --- NvHostCustomMagic (0x00) Host1x channel ioctls (NVDEC / VIC) ---
            (NV_HOST_CUSTOM_MAGIC, 0x01) => self.host1x_submit(fd, data, memory),
            (NV_HOST_CUSTOM_MAGIC, 0x09) => self.host1x_map_command_buffer(data),
            (NV_HOST_CUSTOM_MAGIC, 0x0a) => self.host1x_unmap_command_buffer(data),
            // --- NvHostMagic (0x48) ---
            // SubmitGpfifo (0x08) { in u64 address; in u32 num_entries, flags;
            //   in/out NvFence fence@16 } and SubmitGpfifoEx (0x1b): identical
            // 24-byte arg header. The `num_entries` GPFIFO entries (each a u64
            // `GPEntry`) follow the header for plain `SubmitGpfifo` (C# casts
            // `arguments[headerSize..]`) but ride in a SEPARATE inline-in buffer for
            // `SubmitGpfifoEx` (C# `CallIoctlMethod<.., ulong>(SubmitGpfifoEx,
            // arguments, inlineInBuffer)`, an `Ioctl2`) -- the form the guest
            // actually uses. Each entry points to a pushbuffer at a GPU VA:
            // `execute_gpfifo` follows it through the as-gpu mapping to guest memory,
            // decodes its host1x synchronization methods and applies them (semaphore
            // releases -> guest memory; syncpoint increments). The channel
            // completion fence is the channel's syncpoint; the value advances per
            // the C# flags (`FenceIncrement` -> +2, `IncrementWithValue` -> + the
            // input fence value), else the current value is returned unchanged.
            // Mirrors C# `SubmitGpfifo` + `Channel.PushEntries` + the GPU thread's
            // `GPFifoProcessor.Process`.
            (NV_HOST_MAGIC, 0x08 | 0x1b) => {
                const FENCE_INCREMENT: u32 = 1 << 1;
                const INCREMENT_WITH_VALUE: u32 = 1 << 8;
                const SUBMIT_GPFIFO_EX: u32 = 0x1b;
                // Only the header is written back, so the entries behind it can
                // be read in place.
                let (data, trailing) = data.split_at_mut(data.len().min(24));
                let entries_bytes: &[u8] = if nr == SUBMIT_GPFIFO_EX {
                    inline_in
                } else {
                    trailing
                };
                if self.gpu.is_some() {
                    return self.submit_gpfifo_deferred(fd, device, data, entries_bytes);
                }
                // Legacy synchronous path: decode the pushbuffers' host1x sync
                // methods inline and advance the fence immediately.
                let flags = read_u32(data, 12);
                let num_entries = read_u32(data, 8) as usize;
                let input_fence_value = read_u32(data, 20);
                let count = if flags & FENCE_INCREMENT != 0 { 2 } else { 0 }
                    + if flags & INCREMENT_WITH_VALUE != 0 {
                        input_fence_value
                    } else {
                        0
                    };
                let syncpoints = Arc::clone(&self.syncpoints);
                if !self.channels.contains_key(&fd) {
                    return nv_result::INVALID_INPUT;
                }
                self.execute_gpfifo(fd, entries_bytes, num_entries, memory, &*syncpoints);
                let channel = self.channels.get_mut(&fd).expect("channel present");
                let fence = channel.increment_fence(&*syncpoints, count);
                write_u32(data, 16, fence.syncpoint_id);
                write_u32(data, 20, fence.value);
                nv_result::SUCCESS
            }
            // SetPriority { in NvChannelPriority } -- Low=50/Medium=100/High=150;
            // any other value is rejected (C# `SetPriority`).
            (NV_HOST_MAGIC, 0x0d) => match read_u32(data, 0) {
                50 | 100 | 150 => nv_result::SUCCESS,
                _ => nv_result::INVALID_INPUT,
            },
            // AllocGpfifoEx { u32 num_entries, num_jobs, flags; NvFence fence@12 } /
            // AllocGpfifoEx2: refresh the channel's fence (syncpoint id + current
            // value) into the args so the guest can wait on submitted work (C#
            // `_channelSyncpoint.UpdateValue(HostSyncpoint)`).
            (NV_HOST_MAGIC, 0x18 | 0x1a) => {
                let syncpoints = Arc::clone(&self.syncpoints);
                let Some(channel) = self.channels.get(&fd) else {
                    return nv_result::INVALID_INPUT;
                };
                let fence = if self.gpu.is_some() {
                    let id = channel.syncpoint_id();
                    let gpu_value = syncpoints.read(id as usize).unwrap_or(0);
                    super::nvhost_gpu::Fence {
                        syncpoint_id: id,
                        value: self.host_syncpt.update_min(id, gpu_value),
                    }
                } else {
                    channel.fence(&*syncpoints)
                };
                write_u32(data, 12, fence.syncpoint_id);
                write_u32(data, 16, fence.value);
                nv_result::SUCCESS
            }
            // SetTimeslice { in u32 timeslice } -- valid range [1000, 50000] us
            // (C# `SetTimeslice`).
            (NV_HOST_MAGIC, 0x1d) => match read_u32(data, 0) {
                1000..=50000 => nv_result::SUCCESS,
                _ => nv_result::INVALID_INPUT,
            },
            // [S2] NVGPU_IOCTL_CHANNEL_GET_USER_SYNCPOINT (0x1e) -> { u64 gpu_va, u64 id, u64 max }.
            (NV_HOST_MAGIC, 0x1e) => {
                let id = self
                    .channels
                    .get(&fd)
                    .map_or(1, super::nvhost_gpu::GpuChannel::syncpoint_id);
                write_u64(data, 0, 0x0000_00F0_0000_0000 + u64::from(id) * 0x1000);
                write_u64(data, 8, u64::from(id));
                write_u64(data, 16, 0);
                nv_result::SUCCESS
            }
            // [S2] NVGPU_IOCTL_CHANNEL_SETUP_BIND (0x21).
            (NV_HOST_MAGIC, 0x21) => {
                write_u32(data, 20, fd); // work_submit_token
                write_u64(data, 40, 0x0000_00F1_0000_0000 + u64::from(fd) * 0x10_0000); // gpfifo_gpu_va
                write_u64(data, 48, 0x0000_00F2_0000_0000 + u64::from(fd) * 0x1000); // userd_gpu_va
                write_u64(data, 56, 0x0000_00F3_0000_0000 + u64::from(fd) * 0x1000); // usermode_mmio_gpu_va
                write_u32(data, 64, fd); // hw_channel_id
                nv_result::SUCCESS
            }
            // --- NvHostCustomMagic (0x00) ---
            // GetSyncpoint { in u32 parameter; out u32 value }. C#
            // (`ChannelResourcePolicy.Device`) vends a device-scoped module
            // syncpoint per index, allocated on first use; index >= 16 is
            // invalid and an exhausted allocator (id 0) is TryAgain. The
            // legacy path hands back the channel's own (always allocated)
            // syncpoint.
            (NV_HOST_CUSTOM_MAGIC, 0x02) => {
                if self.gpu.is_some() {
                    let param = read_u32(data, 0) as usize;
                    if param >= MAX_MODULE_SYNCPOINT {
                        return nv_result::INVALID_INPUT;
                    }
                    if self.device_syncpoints[param] == 0 {
                        self.device_syncpoints[param] = self.allocate_syncpoint().unwrap_or(0);
                    }
                    let id = self.device_syncpoints[param];
                    write_u32(data, 4, id);
                    return if id == 0 {
                        nv_result::TRY_AGAIN
                    } else {
                        nv_result::SUCCESS
                    };
                }
                let Some(channel) = self.channels.get(&fd) else {
                    return nv_result::INVALID_INPUT;
                };
                write_u32(data, 4, channel.syncpoint_id());
                nv_result::SUCCESS
            }
            // GetWaitBase { out u32 value } -- C# returns 0 here.
            (NV_HOST_CUSTOM_MAGIC, 0x03) => {
                write_u32(data, 4, 0);
                nv_result::SUCCESS
            }
            _ => nv_result::NOT_SUPPORTED,
        }
    }

    /// `MapCommandBuffer` (`NV_HOST_CUSTOM_MAGIC`, `0x09`): maps each `nvmap`
    /// handle into the Host1x 32-bit SMMU address space and writes back its DMA
    /// address. Mirrors C# `NvHostChannelDeviceFile.MapCommandBuffer`.
    fn host1x_map_command_buffer(&self, data: &mut [u8]) -> u32 {
        const HEADER_SIZE: usize = 12;
        const ENTRY_SIZE: usize = 8;
        if data.len() < HEADER_SIZE {
            return nv_result::INVALID_INPUT;
        }
        let num_entries = read_u32(data, 0) as usize;
        if HEADER_SIZE.saturating_add(num_entries.saturating_mul(ENTRY_SIZE)) > data.len() {
            return nv_result::INVALID_INPUT;
        }
        let mut nvmap = self.nvmap.lock();
        for i in 0..num_entries {
            let off = HEADER_SIZE + i * ENTRY_SIZE;
            let handle = read_u32(data, off);
            let Some(entry) = nvmap.get_mut(handle) else {
                return nv_result::INVALID_INPUT;
            };
            if entry.dma_address == 0 {
                let va = if let Some(gpu) = self.gpu.as_ref() {
                    let Some(va) = gpu.map_host1x_buffer(entry.address, u64::from(entry.size))
                    else {
                        return nv_result::OUT_OF_MEMORY;
                    };
                    va
                } else {
                    u32::try_from(entry.address & 0xFFFF_FFFF).unwrap_or(0)
                };
                entry.dma_address = va;
                entry.dma_map_count = 1;
            } else {
                entry.dma_map_count = entry.dma_map_count.saturating_add(1);
            }
            write_u32(data, off + 4, entry.dma_address);
        }
        drop(nvmap);
        nv_result::SUCCESS
    }

    /// `UnmapCommandBuffer` (`NV_HOST_CUSTOM_MAGIC`, `0x0A`): validates each
    /// handle exists in `nvmap` and releases its Host1x SMMU mapping once its
    /// last command-buffer reference is unmapped. Mirrors C#
    /// `NvHostChannelDeviceFile.UnmapCommandBuffer`.
    fn host1x_unmap_command_buffer(&self, data: &[u8]) -> u32 {
        const HEADER_SIZE: usize = 12;
        const ENTRY_SIZE: usize = 8;
        if data.len() < HEADER_SIZE {
            return nv_result::INVALID_INPUT;
        }
        let num_entries = read_u32(data, 0) as usize;
        if HEADER_SIZE.saturating_add(num_entries.saturating_mul(ENTRY_SIZE)) > data.len() {
            return nv_result::INVALID_INPUT;
        }
        let mut to_unmap = Vec::new();
        let mut nvmap = self.nvmap.lock();
        for i in 0..num_entries {
            let off = HEADER_SIZE + i * ENTRY_SIZE;
            let handle = read_u32(data, off);
            if nvmap.get(handle).is_none() {
                return nv_result::INVALID_INPUT;
            }
        }
        for i in 0..num_entries {
            let off = HEADER_SIZE + i * ENTRY_SIZE;
            let handle = read_u32(data, off);
            if let Some(entry) = nvmap.get_mut(handle) {
                entry.dma_map_count = entry.dma_map_count.saturating_sub(1);
                if entry.dma_map_count == 0 && entry.dma_address != 0 {
                    to_unmap.push(entry.dma_address);
                    entry.dma_address = 0;
                }
            }
        }
        drop(nvmap);
        if let Some(gpu) = self.gpu.as_ref() {
            for dma_va in to_unmap {
                gpu.unmap_host1x_buffer(dma_va);
            }
        }
        nv_result::SUCCESS
    }

    /// Resolve `Submit`'s `{ u32 mem, offset, words }` command buffers to the guest
    /// address and word count of each. Returns `None` if one does not lie within an
    /// allocated `nvmap` handle, or if they are too long altogether.
    fn host1x_command_buffers(&self, cmd_bufs: &[u8]) -> Option<Vec<(u64, usize)>> {
        /// 4 MiB of commands, where a frame takes a few KiB.
        const MAX_SUBMIT_WORDS: u64 = 1 << 20;

        let mut total_words = 0;
        cmd_bufs
            .chunks_exact(HOST1X_CMD_BUF_SIZE)
            .map(|cmd_buf| {
                let offset = u64::from(read_u32(cmd_buf, 4));
                let words = read_u32(cmd_buf, 8);
                let (address, size) = self
                    .nvmap
                    .lock()
                    .get(read_u32(cmd_buf, 0))
                    .filter(|map| map.allocated)
                    .map(|map| (map.address, u64::from(map.size)))?;
                total_words += u64::from(words);
                if total_words > MAX_SUBMIT_WORDS || offset + u64::from(words) * 4 > size {
                    return None;
                }
                Some((address.checked_add(offset)?, words as usize))
            })
            .collect()
    }

    /// `Submit` (`NV_HOST_CUSTOM_MAGIC`, `0x01`): increments syncpoint max
    /// thresholds and dispatches each Host1x command buffer to the Host1x
    /// engines (`NVDEC`, `VIC`, `Host1xClass`). Mirrors C#
    /// `NvHostChannelDeviceFile.Submit`.
    fn host1x_submit(&self, fd: u32, data: &mut [u8], memory: Option<&dyn RequestMemory>) -> u32 {
        const HEADER_SIZE: usize = 16;
        const RELOC_SIZE: usize = 16;
        const RELOC_SHIFT_SIZE: usize = 4;
        const SYNCPT_INCR_SIZE: usize = 20;
        const FENCE_SIZE: usize = 4;

        if data.len() < HEADER_SIZE {
            return nv_result::INVALID_INPUT;
        }
        let cmd_bufs_count = read_u32(data, 0) as usize;
        let relocs_count = read_u32(data, 4) as usize;
        let syncpt_incrs_count = read_u32(data, 8) as usize;
        let fences_count = read_u32(data, 12) as usize;

        let cmd_bufs_off = HEADER_SIZE;
        let relocs_off =
            cmd_bufs_off.saturating_add(cmd_bufs_count.saturating_mul(HOST1X_CMD_BUF_SIZE));
        let shifts_off = relocs_off.saturating_add(relocs_count.saturating_mul(RELOC_SIZE));
        let incrs_off = shifts_off.saturating_add(relocs_count.saturating_mul(RELOC_SHIFT_SIZE));
        let fences_off =
            incrs_off.saturating_add(syncpt_incrs_count.saturating_mul(SYNCPT_INCR_SIZE));
        let total = fences_off.saturating_add(fences_count.saturating_mul(FENCE_SIZE));
        if total > data.len() {
            return nv_result::INVALID_INPUT;
        }

        // Validate everything before touching a syncpoint: raising its max promises
        // increments that a rejected submission never makes, which hangs the waiters.
        let has_valid_syncpoints = data[incrs_off..fences_off]
            .chunks_exact(SYNCPT_INCR_SIZE)
            .all(|incr| (read_u32(incr, 0) as usize) < crate::services::syncpoints::MAX_SYNCPOINTS);
        if !has_valid_syncpoints {
            return nv_result::INVALID_INPUT;
        }
        let Some(buffers) = self.host1x_command_buffers(&data[cmd_bufs_off..relocs_off]) else {
            return nv_result::INVALID_INPUT;
        };

        // Advance host_syncpt max for each syncpoint increment and record the
        // resulting fence thresholds in `fence_thresholds`.
        let fence_pairs = syncpt_incrs_count.min(fences_count);
        for i in 0..fence_pairs {
            let id = read_u32(data, incrs_off + i * SYNCPT_INCR_SIZE);
            let incrs = read_u32(data, incrs_off + i * SYNCPT_INCR_SIZE + 4);
            let thresh = self.host_syncpt.increment_syncpoint_max(id, incrs);
            write_u32(data, fences_off + i * FENCE_SIZE, thresh);
        }

        // Submit each command buffer's 32-bit Host1x words to the backend Host1x
        // processor.
        let Some(gpu) = &self.gpu else {
            return nv_result::SUCCESS;
        };
        let context_id = self.host1x_contexts.get(&fd).copied().unwrap_or(-1);
        for (cpu_va, words_count) in buffers {
            if words_count == 0 {
                continue;
            }
            if let Some(mem) = memory {
                let bytes = mem.read(cpu_va, words_count.saturating_mul(4));
                if !bytes.is_empty() {
                    let words: Vec<i32> = bytes
                        .chunks_exact(4)
                        .map(|c| i32::from_le_bytes(c.try_into().expect("4 bytes")))
                        .collect();
                    gpu.submit_host1x_commands_with_context(&words, context_id);
                    continue;
                }
            }
            gpu.submit_host1x_guest_buffer_with_context(cpu_va, words_count, context_id);
        }

        nv_result::SUCCESS
    }

    /// `SubmitGpfifo` on the GPU-executor path: the exact C#
    /// `NvHostChannelDeviceFile.SubmitGpfifo` contract. No syncpoint value
    /// changes at ioctl time -- only the max-side bookkeeping moves; the real
    /// increments execute on the GPU thread, from the guest pushbuffer's own
    /// methods and/or the appended synthetic increment buffer.
    ///
    /// 1. `FenceWait` + `IncrementWithValue` together are invalid.
    /// 2. An unexpired `FenceWait` fence prepends a synthetic GPFIFO-class
    ///    wait buffer.
    /// 3. The returned fence id is the channel's syncpoint.
    /// 4. `FenceIncrement` books +2 (the appended buffer increments twice,
    ///    mitigating a hardware bug); `IncrementWithValue` books +input-value
    ///    (the guest pushbuffer carries those increments itself). Otherwise
    ///    the current max is returned unchanged.
    /// 5. The raw GPFIFO entries queue to the GPU thread.
    /// 6. `FenceIncrement` appends the synthetic increment buffer (with a WFI
    ///    unless `SuppressWfi`).
    /// 7. The GPU thread is signalled and the fence is written back (flags
    ///    cleared, as C# zeroes `header.Flags`).
    ///
    /// Everything pushed in between is one submission, which the signal ends: the
    /// GPU looks for what the guest CPU wrote once for all of it. So the synthetic
    /// buffers must go right before and behind the entries, which have to be pushed
    /// even if there are none, all on the calling thread.
    fn submit_gpfifo_deferred(
        &mut self,
        fd: u32,
        device: NvDevice,
        data: &mut [u8],
        entries_bytes: &[u8],
    ) -> u32 {
        let (Some(&backend_channel), Some(channel)) =
            (self.backend_channels.get(&fd), self.channels.get(&fd))
        else {
            return nv_result::INVALID_INPUT;
        };
        let fence_id = channel.syncpoint_id();

        if let Some(submitter) = self.channel_submitters.get(&fd).cloned() {
            let result = submit_gpfifo_with(
                &self.host_syncpt,
                fence_id,
                data,
                entries_bytes,
                |wait_slice, entries, inc_slice| {
                    submitter.submit_gpfifo_batch(wait_slice, entries, inc_slice);
                },
            );
            self.last_submit_channel = Some(CachedSubmitChannel {
                fd,
                device,
                syncpoint_id: fence_id,
                submitter,
            });
            return result;
        }

        let gpu = self.gpu.as_ref().expect("deferred path requires a backend");
        submit_gpfifo_with(
            &self.host_syncpt,
            fence_id,
            data,
            entries_bytes,
            |wait_slice, entries, inc_slice| {
                gpu.submit_gpfifo_batch(backend_channel, wait_slice, entries, inc_slice);
            },
        )
    }

    /// Translate a GPU virtual address for `channel_fd` to the backing guest CPU
    /// address through the channel's bound address space (falling back to any open
    /// address space if unbound).
    fn translate_gpu_for(&self, channel_fd: u32, gpu_va: u64) -> Option<u64> {
        let (handle, offset) = if let Some(&as_fd) = self.channel_as_fd.get(&channel_fd) {
            self.as_spaces.get(&as_fd)?.space.translate(gpu_va)?
        } else {
            self.as_spaces
                .values()
                .find_map(|a| a.space.translate(gpu_va))?
        };
        let (allocated, address) = self
            .nvmap
            .lock()
            .get(handle)
            .map(|m| (m.allocated, m.address))?;
        allocated.then(|| address.wrapping_add(offset))
    }

    /// Execute the `num_entries` GPFIFO `entries` (each a u64 `GPEntry`): follow
    /// each to its pushbuffer in guest memory, decode its host1x synchronization
    /// methods on the channel's FIFO processor, and apply the effects -- semaphore
    /// releases write guest memory (queued for the bridge), syncpoint increments
    /// advance the shared set. The `entries` slice is the inline-in buffer for
    /// `SubmitGpfifoEx` and the post-header tail of the arg buffer for plain
    /// `SubmitGpfifo` (the caller selects). With no guest `memory` (the in-process
    /// path) the pushbuffers cannot be read, so nothing executes. Mirrors the GPU
    /// thread's `GPFifoProcessor.Process` over `Channel.PushEntries`.
    fn execute_gpfifo(
        &mut self,
        fd: u32,
        entries: &[u8],
        num_entries: usize,
        memory: Option<&dyn RequestMemory>,
        syncpoints: &dyn GpuSyncpoints,
    ) {
        let Some(memory) = memory else { return };

        // Resolve each entry's pushbuffer words from guest memory.
        let mut pushbuffers: Vec<Vec<i32>> = Vec::new();
        for i in 0..num_entries {
            let entry = read_u64(entries, i * 8);
            let entry0 = entry & 0xFFFF_FFFF;
            let entry1 = entry >> 32;
            // GPEntry: a 4-byte-aligned 40-bit pushbuffer GPU VA + a 21-bit word count.
            let gpu_va = (entry0 & 0xFFFF_FFFC) | ((entry1 & 0xFF) << 32);
            let words = usize::try_from((entry1 >> 10) & 0x1F_FFFF).unwrap_or(0);
            if words == 0 {
                continue;
            }
            let Some(cpu_addr) = self.translate_gpu_for(fd, gpu_va) else {
                continue;
            };
            let push: Vec<i32> = memory
                .read(cpu_addr, words * 4)
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().expect("4 bytes")))
                .collect();
            pushbuffers.push(push);
        }

        // Decode the pushbuffers on the channel's FIFO processor (its register state
        // is sticky across entries, like the GPU FIFO class).
        let mut effects = Vec::new();
        if let Some(channel) = self.channels.get_mut(&fd) {
            for push in &pushbuffers {
                channel.process_pushbuffer(push, &mut effects);
            }
        }

        nv_gpfifo_trace(num_entries, &pushbuffers, &effects);

        // Apply the decoded effects against guest memory / the syncpoint set.
        for effect in effects {
            self.apply_host1x_effect(fd, effect, memory, syncpoints);
        }
    }

    /// Apply one decoded host1x effect: a semaphore release/reduction writes its
    /// payload to the translated guest address (queued in `pending_guest_writes`);
    /// a syncpoint increment advances the shared syncpoint. Mirrors C#
    /// `GPFifoClass.Semaphored` / `Syncpointb`.
    fn apply_host1x_effect(
        &mut self,
        fd: u32,
        effect: Host1xEffect,
        memory: &dyn RequestMemory,
        syncpoints: &dyn GpuSyncpoints,
    ) {
        match effect {
            Host1xEffect::SemaphoreRelease {
                address,
                payload,
                sixteen_bytes,
            } => {
                if let Some(cpu_addr) = self.translate_gpu_for(fd, address) {
                    self.write_semaphore(cpu_addr, payload, sixteen_bytes);
                }
            }
            Host1xEffect::SemaphoreReduction {
                address,
                payload,
                op,
                unsigned,
                sixteen_bytes,
            } => {
                if let Some(cpu_addr) = self.translate_gpu_for(fd, address) {
                    let current =
                        i32::from_le_bytes(memory.read(cpu_addr, 4).try_into().unwrap_or([0; 4]));
                    let value = reduce_semaphore(op, unsigned, current, payload);
                    self.write_semaphore(cpu_addr, value, sixteen_bytes);
                }
            }
            Host1xEffect::SyncpointIncrement { id } => {
                syncpoints.increment(id as usize);
            }
        }
    }

    /// Queue the guest-memory write for a semaphore at guest `cpu_addr`: the 4-byte
    /// `payload`, followed (in the 16-byte form) by a zero reserved word and a zero
    /// timestamp at `+4`/`+8` (we have no GPU clock). Mirrors C#
    /// `GPFifoClass.Semaphored`'s 16-byte/4-byte store.
    fn write_semaphore(&mut self, cpu_addr: u64, payload: i32, sixteen_bytes: bool) {
        let bytes = if sixteen_bytes {
            let mut b = vec![0u8; 16];
            b[0..4].copy_from_slice(&payload.to_le_bytes());
            b
        } else {
            payload.to_le_bytes().to_vec()
        };
        self.pending_guest_writes.push((cpu_addr, bytes));
    }

    /// Read access to the `nvmap` table (diagnostics/integration).
    pub fn nvmap(&self) -> parking_lot::MutexGuard<'_, NvMap> {
        self.nvmap.lock()
    }

    /// Clone the shared `nvmap` table handle (for sharing across sessions or
    /// with the display compositor).
    #[must_use]
    pub fn shared_nvmap(&self) -> Arc<parking_lot::Mutex<NvMap>> {
        Arc::clone(&self.nvmap)
    }
}

fn nv_trace_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_NV_TRACE").is_some())
}

/// Env-gated (`RYUJINX_NV_TRACE`) trace of one nvdrv ioctl: device, ioctl number,
/// raw code, the first four words of the (in/out) buffer, and the result code. A
/// bring-up aid for following the guest's GPU setup; off (zero cost) by default.
fn nv_trace(device: NvDevice, nr: u32, code: u32, data: &[u8], result: u32) {
    if !nv_trace_enabled() {
        return;
    }
    eprintln!(
        "[nv] {device:?} nr={nr:#04x} code={code:#010x} -> {result:#x}  data=[{:#x}, {:#x}, {:#x}, {:#x}] len={}",
        read_u32(data, 0),
        read_u32(data, 4),
        read_u32(data, 8),
        read_u32(data, 12),
        data.len(),
    );
}

/// Env-gated (`RYUJINX_NV_TRACE`) trace of one executed `SubmitGpfifo`: the entry
/// count, each pushbuffer's word count, and the decoded host1x sync effects. A
/// pushbuffer with many words but **zero** effects is all engine/macro methods
/// (3D/compute/DMA) -- which the FIFO-class decoder parses-and-skips -- so a guest
/// that then polls a value only those methods would write reveals the renderer /
/// engine-semaphore gap. Off (zero cost) by default.
fn nv_gpfifo_trace(num_entries: usize, pushbuffers: &[Vec<i32>], effects: &[Host1xEffect]) {
    if !nv_trace_enabled() {
        return;
    }
    let words: Vec<usize> = pushbuffers.iter().map(Vec::len).collect();
    eprintln!(
        "[nv-gpfifo] entries={num_entries} pushbuffers={} words={words:?} effects={}: {effects:x?}",
        pushbuffers.len(),
        effects.len(),
    );
}

/// Env-gated (`RYUJINX_NV_TRACE`) trace of one `INvDrvServices` IPC command (the
/// CMIF command id, the `fd`/`code` or device path, and the inline-payload head),
/// so the exact nvdrv command sequence -- not just the ioctls -- is visible while
/// following the guest's GPU setup. Off (zero cost) by default.
fn nv_cmd_trace(ctx: &ServiceContext) {
    if !nv_trace_enabled() {
        return;
    }
    let name = match ctx.command_id {
        nvdrv_command::OPEN => "Open",
        nvdrv_command::IOCTL => "Ioctl",
        nvdrv_command::CLOSE => "Close",
        nvdrv_command::INITIALIZE => "Initialize",
        nvdrv_command::QUERY_EVENT => "QueryEvent",
        nvdrv_command::SET_CLIENT_PID => "SetClientPID",
        nvdrv_command::IOCTL2 => "Ioctl2",
        nvdrv_command::IOCTL3 => "Ioctl3",
        nvdrv_command::FINISH_INITIALIZE => "FinishInitialize",
        _ => "?",
    };
    let send0 = ctx
        .request
        .send_data
        .first()
        .map_or(ctx.input, Vec::as_slice);
    let sb: Vec<String> = ctx
        .request
        .send_buffers
        .iter()
        .map(|d| format!("{:#x}/{:#x}", d.address, d.size))
        .collect();
    let rb: Vec<String> = ctx
        .request
        .recv_buffers
        .iter()
        .map(|d| format!("{:#x}/{:#x}", d.address, d.size))
        .collect();
    eprintln!(
        "[nv-cmd] {name}(#{}) in=[{:#x},{:#x}] send0_len={} buf=[{:#x},{:#x}] send_bufs={sb:?} recv_bufs={rb:?}",
        ctx.command_id,
        read_u32(ctx.input, 0),
        read_u32(ctx.input, 4),
        send0.len(),
        read_u32(send0, 0),
        read_u32(send0, 4),
    );
}

// -- little-endian byte helpers (the ioctl buffer is the guest's struct) --

fn read_u32(data: &[u8], offset: usize) -> u32 {
    data.get(offset..offset + 4)
        .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()))
}

fn read_u64(data: &[u8], offset: usize) -> u64 {
    data.get(offset..offset + 8)
        .map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap()))
}

fn write_u32(data: &mut [u8], offset: usize, value: u32) {
    if let Some(slot) = data.get_mut(offset..offset + 4) {
        slot.copy_from_slice(&value.to_le_bytes());
    }
}

fn write_u64(data: &mut [u8], offset: usize, value: u64) {
    if let Some(slot) = data.get_mut(offset..offset + 8) {
        slot.copy_from_slice(&value.to_le_bytes());
    }
}

/// Shared `SubmitGpfifo` / `SubmitGpfifoEx` deferred-execution core: validates
/// flags, updates `host_syncpt` max bookkeeping, decodes up to 64 GPFIFO
/// entries on the stack (spilling to `Vec` only for larger batches), invokes
/// `submit`, and writes back the channel fence.
fn submit_gpfifo_with(
    host_syncpt: &NvHostSyncpt,
    fence_id: u32,
    data: &mut [u8],
    entries_bytes: &[u8],
    submit: impl FnOnce(Option<&[u32]>, &[u64], Option<&[u32]>),
) -> u32 {
    const FENCE_WAIT: u32 = 1 << 0;
    const FENCE_INCREMENT: u32 = 1 << 1;
    const INCREMENT_WITH_VALUE: u32 = 1 << 8;
    /// Submissions of up to this many entries are decoded without allocating.
    const STACK_ENTRIES: usize = 64;

    let flags = read_u32(data, 12);
    let num_entries = read_u32(data, 8) as usize;
    let in_fence_id = read_u32(data, 16);
    let in_fence_value = read_u32(data, 20);

    if flags & FENCE_WAIT != 0 && flags & INCREMENT_WITH_VALUE != 0 {
        return nv_result::INVALID_INPUT;
    }

    let wait_buf = if flags & FENCE_WAIT != 0 {
        if in_fence_id as usize >= crate::services::syncpoints::MAX_SYNCPOINTS {
            return nv_result::INVALID_INPUT;
        }
        if host_syncpt.is_syncpoint_expired(in_fence_id, in_fence_value) {
            None
        } else {
            Some(wait_command_buffer(in_fence_id, in_fence_value))
        }
    } else {
        None
    };

    let fence_value = if flags & (FENCE_INCREMENT | INCREMENT_WITH_VALUE) != 0 {
        let mut count = if flags & FENCE_INCREMENT != 0 {
            2u32
        } else {
            0
        };
        if flags & INCREMENT_WITH_VALUE != 0 {
            count = count.wrapping_add(in_fence_value);
        }
        host_syncpt.increment_syncpoint_max(fence_id, count)
    } else {
        host_syncpt.read_syncpoint_max_value(fence_id)
    };

    let inc_buf = if flags & FENCE_INCREMENT != 0 {
        Some(increment_command_buffer(fence_id, flags))
    } else {
        None
    };
    let wait_slice = wait_buf.as_ref().map(<[u32; 4]>::as_slice);
    let inc_slice = inc_buf.as_ref().map(|(buf, len)| &buf[..*len]);

    // The buffer can hold fewer entries than the header declares.
    let entries = entries_bytes
        .chunks_exact(8)
        .take(num_entries)
        .map(|c| u64::from_le_bytes(c.try_into().expect("8 bytes")));
    let count = entries.len();
    if count <= STACK_ENTRIES {
        let mut stack_entries = [0u64; STACK_ENTRIES];
        for (slot, entry) in stack_entries.iter_mut().zip(entries) {
            *slot = entry;
        }
        submit(wait_slice, &stack_entries[..count], inc_slice);
    } else {
        let heap_entries: Vec<u64> = entries.collect();
        submit(wait_slice, &heap_entries, inc_slice);
    }

    write_u32(data, 12, 0);
    write_u32(data, 16, fence_id);
    write_u32(data, 20, fence_value);
    nv_result::SUCCESS
}

/// The synthetic GPFIFO-class wait buffer `SubmitGpfifo` prepends for an
/// unexpired `FenceWait` fence: `SyncpointValue = fence.value` (method 0x1C),
/// then `SyncpointAction(fence.id, increment: false, switch_en: true)`
/// (method 0x1D). Byte-for-byte C# `CreateWaitCommandBuffer`.
const fn wait_command_buffer(fence_id: u32, fence_value: u32) -> [u32; 4] {
    [
        0x2001_001C,
        fence_value,
        0x2001_001D,
        (fence_id << 8) | (1 << 4),
    ]
}

/// The synthetic GPFIFO-class increment buffer `SubmitGpfifo` appends for
/// `FenceIncrement`: an optional `WaitForInterrupt` (unless `SuppressWfi`,
/// bit 4), `SyncpointValue = 0`, then TWO
/// `SyncpointAction(fence.id, increment: true)` (mitigating a hardware bug).
/// Byte-for-byte C# `CreateIncrementCommandBuffer`.
const fn increment_command_buffer(fence_id: u32, flags: u32) -> ([u32; 8], usize) {
    const SUPPRESS_WFI: u32 = 1 << 4;
    let action = (fence_id << 8) | 1;
    if flags & SUPPRESS_WFI == 0 {
        (
            [
                0x2001_001E,
                0,
                0x2001_001C,
                0,
                0x2001_001D,
                action,
                0x2001_001D,
                action,
            ],
            8,
        )
    } else {
        (
            [
                0x2001_001C,
                0,
                0x2001_001D,
                action,
                0x2001_001D,
                action,
                0,
                0,
            ],
            6,
        )
    }
}

/// Apply a host1x semaphore reduction `op` to the current memory value `mem` and
/// the `payload` operand. `unsigned` selects the comparison for `Min`/`Max` (and
/// is implicit in the wrapping `Inc`/`Dec`). Mirrors C# `GPFifoClass.Semaphored`'s
/// reduction switch. The i32<->u32 reinterpretation uses byte transmutes
/// (MSRV-safe, no `cast_sign_loss`).
fn reduce_semaphore(op: ReductionOp, unsigned: bool, mem: i32, payload: i32) -> i32 {
    let mem_u = u32::from_ne_bytes(mem.to_ne_bytes());
    let payload_u = u32::from_ne_bytes(payload.to_ne_bytes());
    match op {
        ReductionOp::Min if unsigned => i32::from_ne_bytes(mem_u.min(payload_u).to_ne_bytes()),
        ReductionOp::Max if unsigned => i32::from_ne_bytes(mem_u.max(payload_u).to_ne_bytes()),
        ReductionOp::Min => mem.min(payload),
        ReductionOp::Max => mem.max(payload),
        ReductionOp::Xor => payload ^ mem,
        ReductionOp::And => payload & mem,
        ReductionOp::Or => payload | mem,
        ReductionOp::Add => payload.wrapping_add(mem),
        ReductionOp::Inc if mem_u < payload_u => mem.wrapping_add(1),
        ReductionOp::Inc => 0,
        ReductionOp::Dec if mem_u > 0 && mem_u <= payload_u => mem.wrapping_sub(1),
        ReductionOp::Dec => payload,
    }
}

/// Write the 0xa0-byte `GpuCharacteristics` (sequential, naturally aligned, no
/// padding) at `base`. The constants are Ryujinx's reported Maxwell GM20B values
/// (`NvHostCtrlGpuDeviceFile.GetCharacteristics`): the NVN driver reads these to
/// derive the GPU's class ids, page sizes and SM/TPC topology.
/// nvdrv ioctl `code` magic bytes (`(code >> 8) & 0xFF`), mirroring C# `NvIoctl`.
/// They disambiguate channel ioctl numbers that collide across classes.
const NV_HOST_CUSTOM_MAGIC: u32 = 0x00;
const NV_GPU_MAGIC: u32 = 0x47;
const NV_HOST_MAGIC: u32 = 0x48;

/// Size of one `VaRegion` entry (C# `Unsafe.SizeOf<VaRegion>()`).
const VA_REGION_SIZE: usize = 0x18;

/// Total size `GetVaRegions` reports for both `VaRegion` entries.
const VA_REGIONS_TOTAL_SIZE: u32 = 2 * 0x18;

/// The GPU address space's two managed VA sub-regions as `(start, limit,
/// page_size)`, mirroring C# `NvHostAsGpuDeviceFile._vmRegions` / `_pageSizes`:
/// a small-page (`0x1000`) region from `BigPageSize << 16` up to 16 GiB, and a
/// big-page (`0x10000`) region from 16 GiB up to the 128 GiB default user size.
const AS_GPU_VA_REGIONS: [(u64, u64, u32); 2] = [
    (0x1_0000_0000, 0x4_0000_0000, 0x1000),
    (0x4_0000_0000, 0x20_0000_0000, 0x1_0000),
];

fn write_gpu_characteristics(data: &mut [u8], base: usize) {
    let u32s: [(usize, u32); 30] = [
        (0x00, 0x120),    // Arch
        (0x04, 0xb),      // Impl
        (0x08, 0xa1),     // Rev
        (0x0c, 0x1),      // NumGpc
        (0x20, 0x2),      // NumTpcPerGpc
        (0x24, 0x20),     // BusType
        (0x28, 0x2_0000), // BigPageSize
        (0x2c, 0x2_0000), // CompressionPageSize
        (0x30, 0x1b),     // PdeCoverageBitCount
        (0x34, 0x3_0000), // AvailableBigPageSizes
        (0x38, 0x1),      // GpcMask
        (0x3c, 0x503),    // SmArchSmVersion
        (0x40, 0x503),    // SmArchSpaVersion
        (0x44, 0x80),     // SmArchWarpCount
        (0x48, 0x28),     // GpuVaBitCount
        (0x4c, 0x0),      // Reserved
        (0x58, 0x902d),   // TwodClass
        (0x5c, 0xb197),   // ThreedClass
        (0x60, 0xb1c0),   // ComputeClass
        (0x64, 0xb06f),   // GpfifoClass
        (0x68, 0xa140),   // InlineToMemoryClass
        (0x6c, 0xb0b5),   // DmaCopyClass
        (0x70, 0x1),      // MaxFbpsCount
        (0x74, 0x0),      // FbpEnMask
        (0x78, 0x2),      // MaxLtcPerFbp
        (0x7c, 0x1),      // MaxLtsPerLtc
        (0x80, 0x0),      // MaxTexPerTpc
        (0x84, 0x1),      // MaxGpcCount
        (0x88, 0x2_1d70), // RopL2EnMask0
        (0x8c, 0x0),      // RopL2EnMask1
    ];
    for (offset, value) in u32s {
        write_u32(data, base + offset, value);
    }
    write_u64(data, base + 0x10, 0x4_0000); // L2CacheSize
    write_u64(data, base + 0x18, 0x0); // OnBoardVideoMemorySize
    write_u64(data, base + 0x50, 0x55); // Flags
    write_u64(data, base + 0x90, 0x62_3032_6d67); // ChipName ("gm20b")
    write_u64(data, base + 0x98, 0x0); // GrCompbitStoreBaseHw
}

/// Write the 0xd0-byte Switch 2 (`Ounce` / T239 `ga10f` Ampere) `GpuCharacteristics`
/// at `base` (per public Nintendo `SwitchBrew` `NV_services` documentation).
fn write_gpu_characteristics_s2(data: &mut [u8], base: usize) {
    let u32s: [(usize, u32); 44] = [
        (0x00, 0x170),       // Arch (NVGPU_GPU_ARCH_GA100)
        (0x04, 0x0e),        // Impl (T239 / GA10F)
        (0x08, 0xa1),        // Rev (A1)
        (0x0c, 0x1),         // NumGpc
        (0x20, 0x6),         // NumTpcPerGpc (6 TPCs = 12 SMs)
        (0x24, 0x20),        // BusType (AXI)
        (0x28, 0x0),         // BigPageSize
        (0x2c, 0x1_0000),    // CompressionPageSize (64 KiB)
        (0x30, 0x15),        // PdeCoverageBitCount
        (0x34, 0x0),         // AvailableBigPageSizes
        (0x38, 0x1),         // GpcMask
        (0x3c, 0x808),       // SmArchSmVersion
        (0x40, 0x806),       // SmArchSpaVersion (SM 8.6 / 8.7)
        (0x44, 0x60),        // SmArchWarpCount
        (0x48, 0x28),        // GpuVaBitCount (40-bit)
        (0x4c, 0x0),         // Reserved
        (0x58, 0x902d),      // TwodClass (FERMI_TWOD_A)
        (0x5c, 0xc797),      // ThreedClass (AMPERE_B)
        (0x60, 0xc7c0),      // ComputeClass (AMPERE_COMPUTE_B)
        (0x64, 0xc76f),      // GpfifoClass (AMPERE_CHANNEL_GPFIFO_B)
        (0x68, 0xa140),      // InlineToMemoryClass (KEPLER_INLINE_TO_MEMORY_B)
        (0x6c, 0xc7b5),      // DmaCopyClass (AMPERE_DMA_COPY_B)
        (0x70, 0x000f_001f), // gpu_ioctl_nr_last=0x1F | tsg_ioctl_nr_last=0x0F
        (0x74, 0x0021_002b), // dbg_gpu_ioctl_nr_last=0x2B | ioctl_channel_nr_last=0x21
        (0x78, 0xffff_000d), // as_ioctl_nr_last=0x0D | unk0=-1
        (0x7c, 0xffff_ffff), // unk1=-1 | unk2=-1
        (0x80, 0x0),         // MaxFbpsCount
        (0x84, 0x1),         // FbpEnMask
        (0x88, 0x1),         // EmcEnMask
        (0x8c, 0x1),         // MaxLtcPerFbp
        (0x90, 0x4),         // MaxLtsPerLtc
        (0x94, 0x0),         // MaxTexPerTpc
        (0x98, 0x1),         // MaxGpcCount
        (0x9c, 0x0),         // RopL2EnMask0
        (0xa0, 0x0),         // RopL2EnMask1
        (0xac, 0x0),         // unk0
        (0xb0, 0x2),         // unk1
        (0xb4, 0x40),        // unk2
        (0xb8, 0x3),         // unk3
        (0xbc, 0x7),         // unk4
        (0xc0, 0x1),         // unk5
        (0xc4, 0x1),         // unk6
        (0xc8, 0x0),         // unk7
        (0xcc, 0x0),         // unk8
    ];
    for (offset, value) in u32s {
        write_u32(data, base + offset, value);
    }
    write_u64(data, base + 0x10, 0x10_0000); // L2CacheSize (1 MiB)
    write_u64(data, base + 0x18, 0x0); // OnBoardVideoMemorySize
    write_u64(data, base + 0x50, 0x0093_5faf_1edc_0155); // Flags
    if let Some(slot) = data.get_mut(base + 0xa4..base + 0xac) {
        slot.copy_from_slice(b"ga10f\0\0\0");
    }
}

/// `INvDrvServices` command ids (this HLE subset).
mod nvdrv_command {
    /// `Open(path) -> (fd, errno)`.
    pub const OPEN: u32 = 0;
    /// `Ioctl(fd, code, buffer) -> (errno, buffer)`.
    pub const IOCTL: u32 = 1;
    /// `Close(fd) -> errno`.
    pub const CLOSE: u32 = 2;
    /// `Initialize(...) -> result`.
    pub const INITIALIZE: u32 = 3;
    /// `QueryEvent(fd, event_id) -> (errno, handle<copy,event>)`.
    pub const QUERY_EVENT: u32 = 4;
    /// `MapSharedMem(fd, nvmap_handle, size, handle<copy>) -> errno`.
    pub const MAP_SHARED_MEM: u32 = 5;
    /// `GetStatus() -> (MemoryInfo, errno)`.
    pub const GET_STATUS: u32 = 6;
    /// `ForceSetClientPID(u64 pid) -> errno`.
    pub const FORCE_SET_CLIENT_PID: u32 = 7;
    /// `SetClientPID(u64 pid) -> errno`.
    pub const SET_CLIENT_PID: u32 = 8;
    /// `DumpGraphicsMemoryInfo()`.
    pub const DUMP_GRAPHICS_MEMORY_INFO: u32 = 9;
    /// `InitializeDevtools(...) -> errno`.
    pub const INITIALIZE_DEVTOOLS: u32 = 10;
    /// `Ioctl2(fd, code, buffer, inline_in) -> (errno, buffer)`.
    pub const IOCTL2: u32 = 11;
    /// `Ioctl3(fd, code, buffer) -> (errno, buffer, inline_out)`.
    pub const IOCTL3: u32 = 12;
    /// `FinishInitialize(unknown<8>)`.
    pub const FINISH_INITIALIZE: u32 = 13;
    /// `SetGraphicsFirmwareMemoryMarginEnabled()`.
    pub const SET_GRAPHICS_FIRMWARE_MEMORY_MARGIN_ENABLED: u32 = 14;
}

/// The `nvdrv` IPC service (`INvDrvServices`): wraps the [`NvDrv`] router as an
/// [`IpcService`].
///
/// In the live system the `Open` path and the `Ioctl` data buffer are passed by
/// guest-memory descriptor; here (and in the unit tests) they are carried inline
/// in the CMIF payload -- the substantive `(device, nr)` ioctl marshaling is the
/// tested [`NvDrv`] core this routes to. Mirrors C# `INvDrvServices`.
#[derive(Default)]
pub struct NvDrvService {
    nvdrv: NvDrv,
    /// Guest memory, for the descriptor-backed `Ioctl` path. When absent, the
    /// `Ioctl` buffer is carried inline (the test-harness form).
    guest_memory: Option<Arc<dyn GuestMemory>>,
    /// Events vended by `QueryEvent` during the most recent dispatch, registered
    /// by the [`ServerManager`](crate::sf::server::ServerManager) as copy handles.
    pending_events: Vec<ServiceEvent>,
    /// The persistent `QueryEvent` events, keyed by `(fd, event_id)`. C# creates a
    /// device's events once (e.g. `NvHostCtrlGpuDeviceFile._errorEvent`) and
    /// `QueryEvent` hands back the *same* event each call (as a copy handle), so
    /// the guest's repeated queries observe one shared signal state -- not a fresh,
    /// independent event per call.
    query_events: HashMap<(u32, u32), ServiceEvent>,
}

impl NvDrvService {
    /// Create a fresh `nvdrv` IPC session (inline payloads).
    #[must_use]
    pub fn new() -> Self {
        Self {
            nvdrv: NvDrv::new(),
            guest_memory: None,
            pending_events: Vec::new(),
            query_events: HashMap::new(),
        }
    }

    /// Attach the calling process's guest memory, so `Ioctl` resolves its buffer
    /// through the HIPC buffer descriptors instead of an inline payload.
    #[must_use]
    pub fn with_guest_memory(mut self, guest_memory: Arc<dyn GuestMemory>) -> Self {
        self.guest_memory = Some(guest_memory);
        self
    }

    /// Attach the host GPU executor and its shared syncpoint set (see
    /// [`NvDrv::with_gpu`] / [`NvDrv::with_syncpoints`]): submits defer to the
    /// GPU thread and fences signal from real pushbuffer execution.
    #[must_use]
    pub fn with_gpu_backend(
        mut self,
        gpu: Arc<dyn GpuChannelBackend>,
        syncpoints: Arc<dyn GpuSyncpoints>,
    ) -> Self {
        self.nvdrv = std::mem::take(&mut self.nvdrv)
            .with_syncpoints(syncpoints)
            .with_gpu(gpu);
        self
    }

    /// Share the process's `nvmap` handle table and device-global
    /// [`NvHostSyncpt`] state across independent `nvdrv` sessions.
    #[must_use]
    pub fn with_shared_state(
        mut self,
        nvmap: Arc<parking_lot::Mutex<NvMap>>,
        host_syncpt: Arc<NvHostSyncpt>,
    ) -> Self {
        self.nvdrv = std::mem::take(&mut self.nvdrv)
            .with_shared_nvmap(nvmap)
            .with_shared_host_syncpt(host_syncpt);
        self
    }

    /// Share the Switch 2 `GSV` address-space registry with this session.
    #[must_use]
    pub fn with_gsv_as_registry(mut self, registry: super::gsv::GsvAsRegistry) -> Self {
        self.nvdrv = std::mem::take(&mut self.nvdrv).with_gsv_as_registry(registry);
        self
    }

    /// The underlying router (diagnostics/integration).
    #[must_use]
    pub const fn router(&self) -> &NvDrv {
        &self.nvdrv
    }

    /// Run the `Ioctl`/`Ioctl2`/`Ioctl3` main in/out buffer through the core. All
    /// three carry `fd` + the encoded ioctl code in the request data and the main
    /// argument buffer at the A (send `0x21`) / B (recv `0x22`) descriptor; the
    /// extra inline buffer (`Ioctl2` input / `Ioctl3` output) is the second
    /// descriptor, threaded to the core when the ioctl consumes it.
    #[allow(clippy::too_many_lines)]
    fn run_ioctl(
        &mut self,
        ctx: &ServiceContext,
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        if ctx.input.len() < 8 {
            return ServiceReply::err(UNKNOWN_COMMAND);
        }
        let fd = u32::from_le_bytes(ctx.input[0..4].try_into().unwrap());
        let code = u32::from_le_bytes(ctx.input[4..8].try_into().unwrap());

        if let Some(guest_memory) = self.guest_memory.clone() {
            // Descriptor-backed: read the in/out ioctl buffer from guest memory at
            // the A (send) descriptor (or allocate zeroed buffer of B (recv) size
            // for output-only ioctls like ZcullGetCtxSize / ZcullGetInfo), run it,
            // and write the result to the B (recv) descriptor.
            let send = ctx.request.send_buffers.first();
            let recv = ctx.request.recv_buffers.first();
            let send_len = send.map_or(0, |d| usize::try_from(d.size).unwrap_or(0));
            let recv_len = recv.map_or(0, |d| usize::try_from(d.size).unwrap_or(0));
            let mut buffer = if send_len > 0 {
                let mut v = guest_memory.read(send.unwrap().address, send_len);
                if recv_len > v.len() {
                    v.resize(recv_len, 0);
                }
                v
            } else {
                vec![0u8; recv_len]
            };
            // The `Ioctl2` inline-in buffer (`SubmitGpfifoEx`'s GPFIFO entries) is the
            // second send descriptor, read from this session's guest memory.
            let inline_in = ctx.request.send_buffers.get(1).map_or_else(Vec::new, |d| {
                guest_memory.read(d.address, usize::try_from(d.size).unwrap_or(0))
            });
            let reader = GuestMemReader(&*guest_memory);
            let errno =
                self.nvdrv
                    .ioctl_with_memory(fd, code, &mut buffer, Some(&reader), &inline_in);
            if let Some(d) = recv.or(send) {
                guest_memory.write(d.address, &buffer);
            }
            for (address, bytes) in self.nvdrv.take_pending_guest_writes() {
                guest_memory.write(address, &bytes);
            }
            return ServiceReply::ok_u32(errno);
        }

        // Bridge-resolved buffers (the executor path): the in/out ioctl buffer
        // arrives as the first resolved send-buffer (`send_data`), or for output-
        // only ioctls (e.g. ZcullGetCtxSize / ZcullGetInfo) as `out_buffer(0)`
        // with empty `send_data`; the modified buffer returns via `recv_data` for
        // the bridge to write into the recv (`0x22`) buffer.
        // `Ioctl3` additionally fills an inline output buffer (the second recv
        // buffer), returned via `inline_recv_data`. The request-scoped `memory`
        // lets `SubmitGpfifo` follow its GPFIFO entries to their pushbuffers; the
        // semaphore writes it produces ride back on `guest_writes` for the bridge.
        let send_buf = ctx.request.send_data.first().filter(|b| !b.is_empty());
        let out_size = ctx
            .request
            .out_buffer(0)
            .map_or(0, |(_, size)| usize::try_from(size).unwrap_or(0));
        if send_buf.is_some() || out_size > 0 {
            // Fast stack path for `<= 64B` `IOCTL` / `IOCTL2` (covers 24B
            // `SubmitGpfifo`, syncpt reads, nvmap ops) with zero heap clone
            // when `RequestMemory::write` is available.
            let buf_len = send_buf.map_or(out_size, |b| b.len().max(out_size));
            if ctx.command_id != nvdrv_command::IOCTL3 && buf_len <= 64 {
                return self.run_ioctl_small_stack(ctx, fd, code, buf_len, memory);
            }
            let mut buffer = send_buf.map_or_else(
                || vec![0u8; out_size],
                |b| {
                    let mut v = b.clone();
                    if out_size > v.len() {
                        v.resize(out_size, 0);
                    }
                    v
                },
            );
            // `Ioctl2`'s inline-in buffer (`SubmitGpfifoEx`'s GPFIFO entries) is the
            // second resolved send-buffer.
            let inline_in: &[u8] = ctx.request.send_data.get(1).map_or(&[], Vec::as_slice);
            let mut reply;
            if ctx.command_id == nvdrv_command::IOCTL3 {
                let inline_size = ctx
                    .request
                    .out_buffer(1)
                    .map_or(0, |(_, size)| usize::try_from(size).unwrap_or(0));
                let mut inline = vec![0u8; inline_size];
                let errno = self.nvdrv.ioctl3(fd, code, &mut buffer, &mut inline);
                reply = ServiceReply::ok_u32(errno);
                reply.inline_recv_data = inline;
            } else {
                // Request memory means the executor bridge is calling, which
                // parks the guest thread on the reply's behalf.
                self.nvdrv.can_defer_waits = memory.is_some();
                let errno = self
                    .nvdrv
                    .ioctl_with_memory(fd, code, &mut buffer, memory, inline_in);
                self.nvdrv.can_defer_waits = false;
                reply = ServiceReply::ok_u32(errno);
            }
            if let Some(wait) = self.nvdrv.deferred_wait.take() {
                reply.defer_timeout = wait.timeout_value.map(|value| {
                    let mut recv_data = buffer.clone();
                    write_u32(&mut recv_data, 12, value);
                    DeferredTimeoutReply {
                        output: nv_result::TIMEOUT.to_le_bytes().to_vec(),
                        recv_data,
                    }
                });
                reply.defer_wait_event = Some(wait.reached);
                reply.defer_sleep_ns = wait.timeout_ns;
            }
            reply.recv_data = buffer;
            reply.guest_writes = self.nvdrv.take_pending_guest_writes();
            return reply;
        }

        // Inline fallback (the in-process test form): the remaining CMIF payload
        // is the ioctl buffer, returned appended to the error word.
        let mut buffer = ctx.input[8..].to_vec();
        let errno = self
            .nvdrv
            .ioctl_with_memory(fd, code, &mut buffer, memory, &[]);
        let mut out = errno.to_le_bytes().to_vec();
        out.extend_from_slice(&buffer);
        let mut reply = ServiceReply::ok(out);
        reply.guest_writes = self.nvdrv.take_pending_guest_writes();
        reply
    }

    /// Zero-allocation stack path for `<= 64B` `IOCTL` / `IOCTL2` commands
    /// (such as 24B `SubmitGpfifo` `cmd=11`), writing the response directly to
    /// guest memory when [`RequestMemory::write`] is supported and falling back
    /// to [`ServiceReply::recv_data`] otherwise.
    fn run_ioctl_small_stack(
        &mut self,
        ctx: &ServiceContext,
        fd: u32,
        code: u32,
        buf_len: usize,
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        let mut stack_buf = [0u8; 64];
        if let Some(src) = ctx.request.send_data.first().filter(|b| !b.is_empty()) {
            stack_buf[..src.len()].copy_from_slice(src);
        }
        let buf = &mut stack_buf[..buf_len];
        let inline_in: &[u8] = ctx.request.send_data.get(1).map_or(&[], Vec::as_slice);
        self.nvdrv.can_defer_waits = memory.is_some();
        let errno = self
            .nvdrv
            .ioctl_with_memory(fd, code, buf, memory, inline_in);
        self.nvdrv.can_defer_waits = false;
        let mut reply = ServiceReply::ok_u32(errno);
        if let Some(wait) = self.nvdrv.deferred_wait.take() {
            reply.defer_timeout = wait.timeout_value.map(|value| {
                let mut recv_data = buf.to_vec();
                write_u32(&mut recv_data, 12, value);
                DeferredTimeoutReply {
                    output: nv_result::TIMEOUT.to_le_bytes().to_vec(),
                    recv_data,
                }
            });
            reply.defer_wait_event = Some(wait.reached);
            reply.defer_sleep_ns = wait.timeout_ns;
        }
        let wrote_direct = match (memory, ctx.request.out_buffer(0)) {
            (Some(mem), Some((out_va, out_cap))) => {
                let limit = usize::try_from(out_cap).unwrap_or(buf.len());
                let write_len = buf.len().min(limit);
                mem.write(out_va, &buf[..write_len])
            }
            _ => false,
        };
        if !wrote_direct {
            reply.recv_data = buf.to_vec();
        }
        reply.guest_writes = self.nvdrv.take_pending_guest_writes();
        reply
    }
}

/// Adapts an owned [`GuestMemory`] handle (the descriptor-backed session's memory)
/// to the request-scoped [`RequestMemory`] reader `SubmitGpfifo` reads pushbuffers
/// through.
struct GuestMemReader<'a>(&'a dyn GuestMemory);

impl RequestMemory for GuestMemReader<'_> {
    fn read(&self, address: u64, size: usize) -> Vec<u8> {
        self.0.read(address, size)
    }
}

impl IpcService for NvDrvService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        self.dispatch_inner(ctx, None)
    }

    /// `nvdrv` `Ioctl` needs request-scoped guest memory to follow `SubmitGpfifo`'s
    /// GPFIFO entries to their pushbuffers, so the bridge's memory is threaded in.
    fn dispatch_with_memory(
        &mut self,
        ctx: &ServiceContext,
        _in_objects: &[&dyn IpcService],
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        self.dispatch_inner(ctx, memory)
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

impl NvDrvService {
    /// Dispatch a decoded `INvDrvServices` command, with the request-scoped guest
    /// `memory` the `Ioctl` path threads into `SubmitGpfifo`.
    fn dispatch_inner(
        &mut self,
        ctx: &ServiceContext,
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        nv_cmd_trace(ctx);
        match ctx.command_id {
            nvdrv_command::OPEN => {
                // `Open(buffer<bytes, 5> path)`: the device path is the first
                // resolved send-buffer (the bridge form); older inline callers
                // pass it as the CMIF payload. Read up to the first NUL.
                let path_bytes = ctx
                    .request
                    .send_data
                    .first()
                    .filter(|b| !b.is_empty())
                    .map_or(ctx.input, Vec::as_slice);
                let path_str = String::from_utf8_lossy(path_bytes);
                let path = path_str.split('\0').next().unwrap_or("").trim();
                let (fd, errno) = self
                    .nvdrv
                    .open(path)
                    .map_or((0, nv_result::NOT_SUPPORTED), |fd| (fd, nv_result::SUCCESS));
                if nv_trace_enabled() {
                    eprintln!("[nv-open] path={path:?} -> fd={fd} errno={errno:#x}");
                }
                let mut out = [0u8; 8];
                out[0..4].copy_from_slice(&fd.to_le_bytes());
                out[4..8].copy_from_slice(&errno.to_le_bytes());
                ServiceReply::ok_inline(&out)
            }
            nvdrv_command::IOCTL | nvdrv_command::IOCTL2 | nvdrv_command::IOCTL3 => {
                self.run_ioctl(ctx, memory)
            }
            nvdrv_command::QUERY_EVENT => {
                // QueryEvent(fd, event_id) -> (errno, handle<copy, event>). The
                // NVN driver queries a device's sync/error event; vend the device's
                // persistent event so repeated queries share one signal state
                // (C# returns the same pre-created `KEvent` as a copy each call).
                // `/dev/nvhost-ctrl` decodes the packed syncpoint-event id and
                // resolves through the event-slot table (the slot must be
                // registered with a matching armed fence, C#
                // `NvHostCtrlDeviceFile.QueryEvent`).
                if ctx.input.len() < 8 {
                    return ServiceReply::err(UNKNOWN_COMMAND);
                }
                let fd = u32::from_le_bytes(ctx.input[0..4].try_into().unwrap());
                let event_id = u32::from_le_bytes(ctx.input[4..8].try_into().unwrap());
                if self.nvdrv.is_ctrl_fd(fd) {
                    let Some(event) = self.nvdrv.ctrl_query_event(fd, event_id) else {
                        return ServiceReply::ok_u32(nv_result::INVALID_INPUT);
                    };
                    self.pending_events.push(event);
                    return ServiceReply::ok_u32(nv_result::SUCCESS);
                }
                let event = self.query_events.entry((fd, event_id)).or_default().clone();
                self.pending_events.push(event);
                ServiceReply::ok_u32(nv_result::SUCCESS)
            }
            nvdrv_command::CLOSE => {
                if ctx.input.len() >= 4 {
                    let fd = u32::from_le_bytes(ctx.input[0..4].try_into().unwrap());
                    self.nvdrv.close(fd);
                }
                ServiceReply::ok_u32(nv_result::SUCCESS)
            }
            nvdrv_command::INITIALIZE
            | nvdrv_command::MAP_SHARED_MEM
            | nvdrv_command::FORCE_SET_CLIENT_PID
            | nvdrv_command::SET_CLIENT_PID
            | nvdrv_command::INITIALIZE_DEVTOOLS => ServiceReply::ok_u32(nv_result::SUCCESS),
            nvdrv_command::GET_STATUS => ServiceReply::ok_inline(&[0u8; 0x24]),
            // FinishInitialize (3.0.0+) / DumpGraphicsMemoryInfo / SetGraphicsFirmwareMemoryMarginEnabled:
            // reply with NO raw data.
            nvdrv_command::FINISH_INITIALIZE
            | nvdrv_command::DUMP_GRAPHICS_MEMORY_INFO
            | nvdrv_command::SET_GRAPHICS_FIRMWARE_MEMORY_MARGIN_ENABLED => {
                ServiceReply::ok_empty()
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        GuestMemReader, NvDrv, NvDrvService, nv_result, read_u32, read_u64, wait_command_buffer,
        write_u32, write_u64,
    };
    use crate::services::gpu_backend::GpuChannelBackend;
    use crate::services::guest_memory::{GuestMemory, SparseGuestMemory};
    use crate::services::nvhost_syncpt::NvHostSyncpt;
    use crate::sf::hipc::{HipcBufferDescriptor, HipcMessage};
    use crate::sf::service::{IpcService, ServiceContext};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// nvmap ioctl numbers.
    const CREATE: u32 = 0x01;
    const ALLOC: u32 = 0x04;
    const FREE: u32 = 0x05;
    const GET_ID: u32 = 0x0E;
    const FROM_ID: u32 = 0x03;

    /// Creates an `nvmap` handle of `size` bytes backed by guest memory at `address`.
    fn allocated_handle(nv: &NvDrv, size: u32, address: u64) -> u32 {
        let handle = nv.nvmap().create(size).expect("create");
        assert!(nv.nvmap().alloc(handle, 0x1000, 0, address));
        handle
    }

    /// Counts what is open on the GPU, and records what the Host1x is given.
    #[derive(Debug, Default)]
    struct TrackingGpu {
        channels: AtomicUsize,
        host1x_contexts: AtomicUsize,
        address_spaces: AtomicUsize,
        host1x_buffers: parking_lot::Mutex<Vec<(u64, usize)>>,
    }

    impl TrackingGpu {
        fn open_objects(&self) -> [usize; 3] {
            [
                self.channels.load(Ordering::Relaxed),
                self.host1x_contexts.load(Ordering::Relaxed),
                self.address_spaces.load(Ordering::Relaxed),
            ]
        }
    }

    impl GpuChannelBackend for TrackingGpu {
        fn create_channel(&self) -> u64 {
            self.channels.fetch_add(1, Ordering::Relaxed) as u64
        }
        fn destroy_channel(&self, _: u64) {
            self.channels.fetch_sub(1, Ordering::Relaxed);
        }
        fn create_address_space(&self) -> u64 {
            self.address_spaces.fetch_add(1, Ordering::Relaxed) as u64
        }
        fn destroy_address_space(&self, _: u64) {
            self.address_spaces.fetch_sub(1, Ordering::Relaxed);
        }
        fn as_map(&self, _: u64, _: u64, _: u64, _: u64, _: u8) {}
        fn as_unmap(&self, _: u64, _: u64, _: u64) {}
        fn bind_channel(&self, _: u64, _: u64) {}
        fn push_entries(&self, _: u64, _: &[u64]) {}
        fn push_host_command_buffer(&self, _: u64, _: &[u32]) {}
        fn signal_new_entries(&self) {}
        fn interrupt(&self) {}
        fn create_host1x_context(&self) -> i64 {
            self.host1x_contexts.fetch_add(1, Ordering::Relaxed);
            0
        }
        fn destroy_host1x_context(&self, _: i64) {
            self.host1x_contexts.fetch_sub(1, Ordering::Relaxed);
        }
        fn submit_host1x_guest_buffer(&self, cpu_va: u64, words_count: usize) {
            self.host1x_buffers.lock().push((cpu_va, words_count));
        }
    }

    /// A Host1x `Submit` of `{ mem, offset, words }` command buffers and
    /// `(syncpoint, increments)` pairs, with a fence for each of the latter.
    fn host1x_submission(cmd_bufs: &[[u32; 3]], incrs: &[(u32, u32)]) -> Vec<u8> {
        let count = |len: usize| u32::try_from(len).unwrap();
        let mut words = vec![
            count(cmd_bufs.len()),
            0,
            count(incrs.len()),
            count(incrs.len()),
        ];
        words.extend(cmd_bufs.iter().flatten());
        for &(id, incrs) in incrs {
            words.extend([id, incrs, 0, 0, 0]);
        }
        words.extend(incrs.iter().map(|_| 0));
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    #[test]
    fn nvdrv_ipc_service_routes_open_then_ioctl() {
        let request = HipcMessage::default();
        let mut svc = NvDrvService::new();

        // Open("/dev/nvmap") -> fd at [0..4], errno SUCCESS at [4..8].
        let reply = svc.dispatch(&ServiceContext {
            command_id: 0,
            input: b"/dev/nvmap",
            request: &request,
        });
        assert_eq!(reply.result, 0);
        let fd = u32::from_le_bytes(reply.output_bytes()[0..4].try_into().unwrap());
        assert_ne!(fd, 0);
        assert_eq!(
            u32::from_le_bytes(reply.output_bytes()[4..8].try_into().unwrap()),
            nv_result::SUCCESS
        );

        // Ioctl(fd, Create nr=0x01, buffer{size=0x2000}) -> errno + buffer{handle}.
        let mut input = Vec::new();
        input.extend_from_slice(&fd.to_le_bytes());
        input.extend_from_slice(&CREATE.to_le_bytes());
        input.extend_from_slice(&0x2000u32.to_le_bytes()); // size @ buffer offset 0
        input.extend_from_slice(&0u32.to_le_bytes()); // handle @ buffer offset 4 (out)
        let reply = svc.dispatch(&ServiceContext {
            command_id: 1,
            input: &input,
            request: &request,
        });
        // output: [errno][buffer]; handle is at buffer offset 4 => output offset 8.
        assert_eq!(
            u32::from_le_bytes(reply.output_bytes()[0..4].try_into().unwrap()),
            nv_result::SUCCESS
        );
        let handle = u32::from_le_bytes(reply.output_bytes()[8..12].try_into().unwrap());
        assert_ne!(
            handle, 0,
            "nvmap Create returned a handle through the IPC service"
        );

        // Close(fd).
        let reply = svc.dispatch(&ServiceContext {
            command_id: 2,
            input: &fd.to_le_bytes(),
            request: &request,
        });
        assert_eq!(
            u32::from_le_bytes(reply.output_bytes()[0..4].try_into().unwrap()),
            nv_result::SUCCESS
        );
    }

    /// The `/dev/nvhost-ctrl` syncpoint-event family (C# `NvHostCtrlDeviceFile`):
    /// register/unregister manage the 64-slot table, and `EventWait` reports
    /// `Success` with the current value for an expired fence -- the path the NVN
    /// driver's `nvnSyncWait` takes when the (synchronous) GPU already passed the
    /// fence. An unreached threshold polls `TryAgain` at timeout 0, and a timed
    /// wait arms a registered slot, encoding it in the value word.
    #[test]
    fn nvhost_ctrl_event_family_registers_and_waits() {
        let mut nv = NvDrv::new();
        let ctrl = nv.open("/dev/nvhost-ctrl").unwrap();

        // EventRegister slot 3 -> Success; out-of-range -> InvalidInput.
        let mut reg = [0u8; 4];
        write_u32(&mut reg, 0, 3);
        assert_eq!(nv.ioctl(ctrl, 0xC004_001F, &mut reg), nv_result::SUCCESS);
        write_u32(&mut reg, 0, 64);
        assert_eq!(
            nv.ioctl(ctrl, 0xC004_001F, &mut reg),
            nv_result::INVALID_INPUT
        );

        // EventWait on an expired fence (syncpoint 1 at value 0, threshold 0):
        // Success and the current value written back.
        let mut wait = [0u8; 16];
        write_u32(&mut wait, 0, 1); // fence id
        write_u32(&mut wait, 4, 0); // threshold (already reached)
        write_u32(&mut wait, 8, 1000); // timeout
        assert_eq!(nv.ioctl(ctrl, 0xC010_001D, &mut wait), nv_result::SUCCESS);

        // A threshold ahead of the counter with timeout 0 polls TryAgain.
        write_u32(&mut wait, 4, 5);
        write_u32(&mut wait, 8, 0);
        assert_eq!(nv.ioctl(ctrl, 0xC010_001D, &mut wait), nv_result::TRY_AGAIN);

        // With a timeout, the wait arms a slot and encodes it in `value`
        // (wait-command form: fence id high, flag 0x10000000, slot low). Per
        // C# `GetFreeEventLocked`, an unregistered (null) slot is
        // auto-registered in preference to an existing free slot whose last
        // fence id differs -- slot 3 is registered but bound to fence id 0,
        // so slot 0 is taken.
        write_u32(&mut wait, 8, 1000);
        assert_eq!(nv.ioctl(ctrl, 0xC010_001D, &mut wait), nv_result::TRY_AGAIN);
        assert_eq!(read_u32(&wait, 12), (1 << 16) | 0x1000_0000);

        // A second wait while slot 0 is still armed (Waiting) cannot reuse
        // it: the next unregistered slot (1) is auto-registered instead --
        // C# `GetFreeEventLocked` only reuses free (non-Waiting) slots.
        write_u32(&mut wait, 8, 1000);
        write_u32(&mut wait, 12, 0);
        assert_eq!(nv.ioctl(ctrl, 0xC010_001D, &mut wait), nv_result::TRY_AGAIN);
        assert_eq!(read_u32(&wait, 12), (1 << 16) | 0x1000_0000 | 1);

        // EventUnregister frees slot 3 (never armed, still Available);
        // EventKill via mask succeeds too.
        write_u32(&mut reg, 0, 3);
        assert_eq!(nv.ioctl(ctrl, 0xC004_0020, &mut reg), nv_result::SUCCESS);
        let mut kill = [0u8; 8];
        write_u64(&mut kill, 0, 1 << 3);
        assert_eq!(nv.ioctl(ctrl, 0xC008_0021, &mut kill), nv_result::SUCCESS);
    }

    #[test]
    fn nvdrv_ioctl_resolves_the_guest_buffer_descriptor() {
        // The ioctl buffer lives in guest memory at 0x5000; only its descriptor
        // ({address, size}) travels in the HIPC packet.
        let guest = Arc::new(SparseGuestMemory::new());
        let mut create_buf = vec![0u8; 8];
        create_buf[0..4].copy_from_slice(&0x2000u32.to_le_bytes()); // Create size
        guest.write(0x5000, &create_buf);

        let mut svc =
            NvDrvService::new().with_guest_memory(Arc::clone(&guest) as Arc<dyn GuestMemory>);

        // Open the nvmap node.
        let empty = HipcMessage::default();
        let reply = svc.dispatch(&ServiceContext {
            command_id: 0,
            input: b"/dev/nvmap",
            request: &empty,
        });
        let fd = u32::from_le_bytes(reply.output_bytes()[0..4].try_into().unwrap());

        // Ioctl Create: fd+code inline, the buffer via the A/B descriptors @0x5000.
        let descriptor = HipcBufferDescriptor {
            address: 0x5000,
            size: 8,
            mode: 0,
        };
        let request = HipcMessage {
            send_buffers: vec![descriptor],
            recv_buffers: vec![descriptor],
            ..HipcMessage::default()
        };
        let mut input = Vec::new();
        input.extend_from_slice(&fd.to_le_bytes());
        input.extend_from_slice(&CREATE.to_le_bytes());
        let reply = svc.dispatch(&ServiceContext {
            command_id: 1,
            input: &input,
            request: &request,
        });
        assert_eq!(
            u32::from_le_bytes(reply.output_bytes()[0..4].try_into().unwrap()),
            nv_result::SUCCESS
        );

        // The handle was written BACK into the guest buffer (offset 4).
        let written = guest.read(0x5000, 8);
        let handle = u32::from_le_bytes(written[4..8].try_into().unwrap());
        assert_ne!(
            handle, 0,
            "Create handle written back through the buffer descriptor"
        );
        assert!(svc.router().nvmap().get(handle).is_some());
    }

    #[test]
    fn nvdrv_lifecycle_commands_acknowledge_with_success() {
        // Initialize (3), SetClientPID (8) and FinishInitialize (13) are session
        // bring-up acks that each return the NvResult success word.
        let request = HipcMessage::default();
        let mut svc = NvDrvService::new();
        // Initialize (3) and SetClientPID (8) write the NvResult success word;
        // FinishInitialize (13) writes NO raw data (C# `FinishInitialize` writes
        // nothing -- the guest CMIF client validates the out-payload size).
        for cmd in [3u32, 8] {
            let reply = svc.dispatch(&ServiceContext {
                command_id: cmd,
                input: &0u64.to_le_bytes(),
                request: &request,
            });
            assert_eq!(reply.result, 0, "command {cmd} dispatched");
            assert_eq!(
                u32::from_le_bytes(reply.output_bytes()[0..4].try_into().unwrap()),
                nv_result::SUCCESS,
                "command {cmd} returns NvResult::Success",
            );
        }
        let reply = svc.dispatch(&ServiceContext {
            command_id: 13,
            input: &0u64.to_le_bytes(),
            request: &request,
        });
        assert_eq!(reply.result, 0, "FinishInitialize dispatched");
        assert!(
            reply.output_bytes().is_empty(),
            "FinishInitialize replies with no raw data"
        );
    }

    #[test]
    fn unknown_device_node_is_rejected() {
        let mut nv = NvDrv::new();
        assert!(nv.open("/dev/nope").is_none());
        assert_eq!(
            nv.ioctl(999, CREATE, &mut [0u8; 8]),
            nv_result::INVALID_INPUT
        );
    }

    #[test]
    fn nvhost_ctrl_gpu_get_characteristics_fills_main_and_inline() {
        // The NVN driver opens `/dev/nvhost-ctrl-gpu` and `Ioctl3`s GetCharacteristics
        // (nr 0x05) to learn the GPU's class ids/topology; the result lands in both
        // the main args (header @0 + characteristics @0x10) and the inline buffer.
        let mut nv = NvDrv::new();
        let fd = nv
            .open("/dev/nvhost-ctrl-gpu")
            .expect("open nvhost-ctrl-gpu");

        let mut args = vec![0u8; 0xB0];
        let mut inline = vec![0u8; 0xA0];
        let code = 0xC0B0_4705; // type 'G', nr 0x05, size 0xb0, read|write
        assert_eq!(
            nv.ioctl3(fd, code, &mut args, &mut inline),
            nv_result::SUCCESS
        );

        assert_eq!(read_u64(&args, 0), 0xA0, "header.buffer_size");
        assert_eq!(read_u32(&args, 0x10), 0x120, "Arch in the main args");
        assert_eq!(read_u32(&inline, 0x00), 0x120, "Arch in the inline buffer");
        assert_eq!(
            read_u32(&inline, 0x5C),
            0xB197,
            "ThreedClass in the inline buffer"
        );
        assert_eq!(
            read_u32(&inline, 0x60),
            0xB1C0,
            "ComputeClass in the inline buffer"
        );
        assert_eq!(
            read_u64(&inline, 0x10),
            0x4_0000,
            "L2CacheSize in the inline buffer"
        );
    }

    #[test]
    fn nvhost_ctrl_gpu_zcull_vsms_and_slot_mask_match_reference() {
        let mut nv = NvDrv::new();
        let fd = nv
            .open("/dev/nvhost-ctrl-gpu")
            .expect("open nvhost-ctrl-gpu");

        // ZcullGetCtxSize (0x01) -> size 1.
        let mut buf = [0u8; 4];
        assert_eq!(nv.ioctl(fd, 0x01, &mut buf), nv_result::SUCCESS);
        assert_eq!(read_u32(&buf, 0), 1);

        // ZcullGetInfo (0x02) -> the GM20B zcull geometry (10 u32 fields).
        let mut buf = [0u8; 40];
        assert_eq!(nv.ioctl(fd, 0x02, &mut buf), nv_result::SUCCESS);
        assert_eq!(read_u32(&buf, 0), 0x20, "width_align_pixels");
        assert_eq!(read_u32(&buf, 8), 0x400, "pixel_squares_by_aliquots");
        assert_eq!(read_u32(&buf, 36), 0x10, "subregion_count");

        // NumVsms (0x12) -> 2.
        let mut buf = [0u8; 8];
        assert_eq!(nv.ioctl(fd, 0x12, &mut buf), nv_result::SUCCESS);
        assert_eq!(read_u32(&buf, 0), 2);

        // VsmsMapping (0x13) -> SM0 (gpc0,tpc0), SM1 (gpc0,tpc1).
        let mut buf = [0u8; 8];
        assert_eq!(nv.ioctl(fd, 0x13, &mut buf), nv_result::SUCCESS);
        assert_eq!(&buf[0..4], &[0, 0, 0, 1]);

        // GetActiveSlotMask (0x14) -> slot 0x07, mask 0x01.
        let mut buf = [0u8; 8];
        assert_eq!(nv.ioctl(fd, 0x14, &mut buf), nv_result::SUCCESS);
        assert_eq!(read_u32(&buf, 0), 0x7);
        assert_eq!(read_u32(&buf, 4), 0x1);
    }

    #[test]
    fn open_reads_path_from_send_buffer_and_query_event_vends_a_handle() {
        let mut svc = NvDrvService::new();

        // Open with the device path delivered as a resolved send buffer (the
        // executor/bridge form), not inline.
        let request = HipcMessage {
            send_data: vec![b"/dev/nvhost-ctrl-gpu\0".to_vec()],
            ..HipcMessage::default()
        };
        let reply = svc.dispatch(&ServiceContext {
            command_id: 0,
            input: &[],
            request: &request,
        });
        let fd = u32::from_le_bytes(reply.output_bytes()[0..4].try_into().unwrap());
        assert_ne!(fd, 0, "the ctrl-gpu node opened from the send buffer");
        assert_eq!(
            u32::from_le_bytes(reply.output_bytes()[4..8].try_into().unwrap()),
            nv_result::SUCCESS
        );

        // QueryEvent (4) vends a waitable event registered as a copy handle.
        let empty = HipcMessage::default();
        let mut input = fd.to_le_bytes().to_vec();
        input.extend_from_slice(&1u32.to_le_bytes()); // event_id
        let reply = svc.dispatch(&ServiceContext {
            command_id: 4,
            input: &input,
            request: &empty,
        });
        assert_eq!(reply.result, 0);
        assert_eq!(
            svc.take_pending_events().len(),
            1,
            "QueryEvent vended one event"
        );
    }

    #[test]
    fn ioctl3_get_characteristics_returns_the_inline_buffer() {
        let mut svc = NvDrvService::new();
        let empty = HipcMessage::default();
        let reply = svc.dispatch(&ServiceContext {
            command_id: 0,
            input: b"/dev/nvhost-ctrl-gpu",
            request: &empty,
        });
        let fd = u32::from_le_bytes(reply.output_bytes()[0..4].try_into().unwrap());

        // Ioctl3 (12): fd+code inline; the main buffer rides on `send_data`; the
        // inline output buffer is sized by the second recv descriptor.
        let mut input = fd.to_le_bytes().to_vec();
        input.extend_from_slice(&0xC0B0_4705u32.to_le_bytes());
        let request = HipcMessage {
            send_data: vec![vec![0u8; 0xB0]],
            recv_buffers: vec![
                HipcBufferDescriptor {
                    address: 0x1000,
                    size: 0xB0,
                    mode: 0,
                },
                HipcBufferDescriptor {
                    address: 0x2000,
                    size: 0xA0,
                    mode: 0,
                },
            ],
            ..HipcMessage::default()
        };
        let reply = svc.dispatch(&ServiceContext {
            command_id: 12,
            input: &input,
            request: &request,
        });
        assert_eq!(
            u32::from_le_bytes(reply.output_bytes()[0..4].try_into().unwrap()),
            nv_result::SUCCESS
        );
        assert_eq!(
            read_u32(&reply.recv_data, 0x10),
            0x120,
            "characteristics in the main out buffer"
        );
        assert_eq!(
            reply.inline_recv_data.len(),
            0xA0,
            "inline out buffer sized to GpuCharacteristics"
        );
        assert_eq!(
            read_u32(&reply.inline_recv_data, 0),
            0x120,
            "Arch in the inline out buffer"
        );
    }

    #[test]
    fn nvmap_create_alloc_getid_free_over_ioctl() {
        let mut nv = NvDrv::new();
        let fd = nv.open("/dev/nvmap").expect("open nvmap");

        // Create(size = 0x2000) -> handle written at offset 4.
        let mut buf = [0u8; 32];
        write_u32(&mut buf, 0, 0x2000);
        assert_eq!(nv.ioctl(fd, CREATE, &mut buf), nv_result::SUCCESS);
        let handle = read_u32(&buf, 4);
        assert_ne!(handle, 0);

        // Alloc(handle, align=0x1000, kind=0, address=0xDEAD_0000).
        let mut buf = [0u8; 40];
        write_u32(&mut buf, 0, handle);
        write_u32(&mut buf, 12, 0x1000);
        write_u64(&mut buf, 24, 0xDEAD_0000);
        assert_eq!(nv.ioctl(fd, ALLOC, &mut buf), nv_result::SUCCESS);
        assert!(nv.nvmap().get(handle).unwrap().allocated);

        // GetId -> id at offset 0 (handle in at offset 4).
        let mut buf = [0u8; 8];
        write_u32(&mut buf, 4, handle);
        assert_eq!(nv.ioctl(fd, GET_ID, &mut buf), nv_result::SUCCESS);
        let id = read_u32(&buf, 0);
        assert_ne!(id, 0);

        // FromId(id) -> handle at offset 4.
        let mut buf = [0u8; 8];
        write_u32(&mut buf, 0, id);
        assert_eq!(nv.ioctl(fd, FROM_ID, &mut buf), nv_result::SUCCESS);
        assert_eq!(read_u32(&buf, 4), handle);

        // Free (dupes were 2 after FromId, so the first Free keeps it alive).
        let mut buf = [0u8; 24];
        write_u32(&mut buf, 0, handle);
        assert_eq!(nv.ioctl(fd, FREE, &mut buf), nv_result::SUCCESS);
        assert!(nv.nvmap().get(handle).is_some());
        let mut buf = [0u8; 24];
        write_u32(&mut buf, 0, handle);
        assert_eq!(nv.ioctl(fd, FREE, &mut buf), nv_result::SUCCESS);
        assert_eq!(read_u64(&buf, 8), 0xDEAD_0000, "freed address reported");
        assert!(nv.nvmap().get(handle).is_none());
    }

    #[test]
    fn nvmap_param_reports_handle_geometry() {
        let mut nv = NvDrv::new();
        let fd = nv.open("/dev/nvmap").expect("open nvmap");

        // Create(size = 0x2000) then Alloc(align = 0x1000, kind = 7).
        let mut buf = [0u8; 32];
        write_u32(&mut buf, 0, 0x2000);
        assert_eq!(nv.ioctl(fd, CREATE, &mut buf), nv_result::SUCCESS);
        let handle = read_u32(&buf, 4);
        let mut buf = [0u8; 40];
        write_u32(&mut buf, 0, handle);
        write_u32(&mut buf, 12, 0x1000); // align
        buf[16] = 7; // kind
        assert_eq!(nv.ioctl(fd, ALLOC, &mut buf), nv_result::SUCCESS);

        // Param { in u32 handle; in u32 param; out u32 result }.
        let mut param = |p: u32| -> (u32, u32) {
            let mut buf = [0u8; 12];
            write_u32(&mut buf, 0, handle);
            write_u32(&mut buf, 4, p);
            let r = nv.ioctl(fd, 0x09, &mut buf);
            (r, read_u32(&buf, 8))
        };
        assert_eq!(param(1), (nv_result::SUCCESS, 0x2000), "Size");
        assert_eq!(param(2), (nv_result::SUCCESS, 0x1000), "Align");
        assert_eq!(param(4), (nv_result::SUCCESS, 0x4000_0000), "Heap");
        assert_eq!(param(5), (nv_result::SUCCESS, 7), "Kind");
        assert_eq!(param(6), (nv_result::SUCCESS, 0), "Compr");
        // Base (3) and any unknown parameter return an error.
        assert_eq!(param(3).0, nv_result::INVALID_INPUT, "Base unsupported");

        // An unknown handle is an error.
        let mut buf = [0u8; 12];
        write_u32(&mut buf, 0, 0xDEAD);
        write_u32(&mut buf, 4, 1);
        assert_eq!(nv.ioctl(fd, 0x09, &mut buf), nv_result::INVALID_INPUT);
    }

    #[test]
    fn as_gpu_free_space_acks() {
        let mut nv = NvDrv::new();
        let fd = nv.open("/dev/nvhost-as-gpu").expect("open as-gpu");
        // FreeSpace { u64 offset; u32 pages; u32 page_size } -- acknowledged (the
        // bump allocator does not reclaim, matching C#'s Success path).
        let mut buf = [0u8; 16];
        write_u64(&mut buf, 0, 0x1_0000_0000);
        write_u32(&mut buf, 8, 0x10);
        write_u32(&mut buf, 12, 0x1000);
        assert_eq!(nv.ioctl(fd, 0x03, &mut buf), nv_result::SUCCESS);
    }

    #[test]
    fn as_gpu_map_buffer_ex_fixed_offset_maps_at_the_requested_va() {
        let mut nv = NvDrv::new();
        let fd = nv.open("/dev/nvhost-as-gpu").expect("open as-gpu");
        let handle = allocated_handle(&nv, 0x2000, 0x4000_0000);
        // MapBufferEx with the FixedOffset flag (0x1): map at the guest-provided
        // GPU VA (offset @0x20), not an auto-allocated one.
        let mut buf = [0u8; 40];
        write_u32(&mut buf, 0, 0x1); // flags = FixedOffset
        write_u32(&mut buf, 8, handle);
        write_u64(&mut buf, 24, 0x2000); // mapping_size
        write_u64(&mut buf, 32, 0x1_2000_0000); // requested GPU VA
        assert_eq!(nv.ioctl(fd, 0x06, &mut buf), nv_result::SUCCESS);
        assert_eq!(
            read_u64(&buf, 32),
            0x1_2000_0000,
            "mapped at the requested VA"
        );
    }

    #[test]
    fn as_gpu_map_buffer_ex_auto_defaults_size_to_the_handle() {
        let mut nv = NvDrv::new();
        // Create an nvmap handle of 0x4000 bytes.
        let map_fd = nv.open("/dev/nvmap").expect("open nvmap");
        let mut buf = [0u8; 32];
        write_u32(&mut buf, 0, 0x4000);
        assert_eq!(nv.ioctl(map_fd, CREATE, &mut buf), nv_result::SUCCESS);
        let handle = read_u32(&buf, 4);

        // Auto-allocate (flags = 0) with mapping_size = 0 -> defaults to the
        // handle's 0x4000, and succeeds (the address space is large enough).
        let as_fd = nv.open("/dev/nvhost-as-gpu").expect("open as-gpu");
        let mut buf = [0u8; 40];
        write_u32(&mut buf, 8, handle);
        assert_eq!(nv.ioctl(as_fd, 0x06, &mut buf), nv_result::SUCCESS);
        assert_ne!(read_u64(&buf, 32), 0, "auto-allocated VA returned");
    }

    #[test]
    fn as_gpu_map_buffer_ex_remap_sub_range() {
        let mut nv = NvDrv::new();
        let fd = nv.open("/dev/nvhost-as-gpu").expect("open as-gpu");
        // Establish a base mapping at a fixed VA.
        let handle = allocated_handle(&nv, 0x4000, 0x4000_0000);
        let mut buf = [0u8; 40];
        write_u32(&mut buf, 0, 0x1); // FixedOffset
        write_u32(&mut buf, 8, handle);
        write_u64(&mut buf, 24, 0x4000);
        write_u64(&mut buf, 32, 0x1_0000_0000);
        assert_eq!(nv.ioctl(fd, 0x06, &mut buf), nv_result::SUCCESS);

        // RemapSubRange (0x100): re-map a sub-range at offset + buffer_offset.
        let mut buf = [0u8; 40];
        write_u32(&mut buf, 0, 0x100);
        write_u64(&mut buf, 16, 0x1000); // buffer_offset
        write_u64(&mut buf, 24, 0x1000); // size
        write_u64(&mut buf, 32, 0x1_0000_0000); // an existing mapping
        assert_eq!(nv.ioctl(fd, 0x06, &mut buf), nv_result::SUCCESS);

        // Remapping an unmapped VA is an error.
        let mut buf = [0u8; 40];
        write_u32(&mut buf, 0, 0x100);
        write_u64(&mut buf, 32, 0x5_0000_0000);
        assert_eq!(nv.ioctl(fd, 0x06, &mut buf), nv_result::INVALID_INPUT);

        // So is an offset that overflows.
        write_u64(&mut buf, 16, u64::MAX);
        write_u64(&mut buf, 32, 0x1_0000_0000);
        assert_eq!(nv.ioctl(fd, 0x06, &mut buf), nv_result::INVALID_INPUT);
    }

    #[test]
    fn as_gpu_map_buffer_ex_rejects_unknown_and_freed_handles() {
        let mut nv = NvDrv::new();
        let map_fd = nv.open("/dev/nvmap").expect("open nvmap");
        let as_fd = nv.open("/dev/nvhost-as-gpu").expect("open as-gpu");
        let map_buffer = |nv: &mut NvDrv, handle: u32| {
            let mut buf = [0u8; 40];
            write_u32(&mut buf, 0, 0x1); // flags = FixedOffset
            write_u32(&mut buf, 8, handle);
            write_u64(&mut buf, 24, 0x1000);
            write_u64(&mut buf, 32, 0x1_2000_0000);
            nv.ioctl(as_fd, 0x06, &mut buf)
        };

        let handle = allocated_handle(&nv, 0x1000, 0x4000_0000);
        assert_eq!(map_buffer(&mut nv, handle + 1), nv_result::INVALID_INPUT);
        let mut buf = [0u8; 24];
        write_u32(&mut buf, 0, handle);
        assert_eq!(nv.ioctl(map_fd, FREE, &mut buf), nv_result::SUCCESS);
        assert_eq!(map_buffer(&mut nv, handle), nv_result::INVALID_INPUT);
        assert_eq!(nv.translate_gpu_for(as_fd, 0x1_2000_0000), None);

        let handle = allocated_handle(&nv, 0x1000, 0x4000_0000);
        assert_eq!(map_buffer(&mut nv, handle), nv_result::SUCCESS);
        assert_eq!(
            nv.translate_gpu_for(as_fd, 0x1_2000_0000),
            Some(0x4000_0000)
        );
    }

    #[test]
    fn as_gpu_alloc_and_map_over_ioctl() {
        let mut nv = NvDrv::new();
        let fd = nv.open("/dev/nvhost-as-gpu").expect("open as-gpu");

        // AllocSpace(pages = 4, page_size = 0x1000).
        let mut buf = [0u8; 32];
        write_u32(&mut buf, 0, 4);
        write_u32(&mut buf, 4, 0x1000);
        assert_eq!(nv.ioctl(fd, 0x02, &mut buf), nv_result::SUCCESS);
        assert_eq!(read_u64(&buf, 16), 0x1_0000_0000, "first VA region");

        // MapBufferEx(mapping_size = 0x4000).
        let handle = allocated_handle(&nv, 0x4000, 0x4000_0000);
        let mut buf = [0u8; 48];
        write_u32(&mut buf, 8, handle);
        write_u64(&mut buf, 24, 0x4000);
        assert_eq!(nv.ioctl(fd, 0x06, &mut buf), nv_result::SUCCESS);
        assert_ne!(read_u64(&buf, 32), 0, "mapped VA returned");
    }

    #[test]
    fn as_gpu_bind_channel_acks() {
        // BindChannel(channel_fd) associates an nvhost-gpu channel with this
        // address space. Our single shared GPU address space makes the binding
        // implicit, so it must ack -- otherwise the guest closes the GPU channel
        // it just opened and never submits any GPU work.
        let mut nv = NvDrv::new();
        let as_gpu = nv.open("/dev/nvhost-as-gpu").expect("open as-gpu");
        let channel = nv.open("/dev/nvhost-gpu").expect("open gpu channel");
        let mut buf = [0u8; 4];
        write_u32(&mut buf, 0, channel); // the channel fd to bind
        assert_eq!(nv.ioctl(as_gpu, 0x01, &mut buf), nv_result::SUCCESS);
    }

    #[test]
    fn as_gpu_initialize_ex_acks() {
        let mut nv = NvDrv::new();
        let fd = nv.open("/dev/nvhost-as-gpu").expect("open as-gpu");
        // InitializeEx(flags, as_fd, big_page_size, ..) -- a stub that must ack so
        // the guest's GPU VA manager is considered set up.
        let mut buf = [0u8; 40];
        write_u32(&mut buf, 8, 0x1_0000); // big_page_size
        assert_eq!(nv.ioctl(fd, 0x09, &mut buf), nv_result::SUCCESS);
    }

    #[test]
    fn as_gpu_get_va_regions_reports_both_regions() {
        let mut nv = NvDrv::new();
        let fd = nv.open("/dev/nvhost-as-gpu").expect("open as-gpu");

        // GetVaRegions { u64 unused; u32 buffer_size; u32 pad; VaRegion[2] }.
        let mut buf = [0u8; 64];
        write_u32(&mut buf, 8, 2 * 0x18); // buffer_size: room for both regions
        assert_eq!(nv.ioctl(fd, 0x08, &mut buf), nv_result::SUCCESS);

        // buffer_size is rewritten to the full 2 * sizeof(VaRegion).
        assert_eq!(read_u32(&buf, 8), 2 * 0x18);

        // Region 0: small-page (0x1000) from 4 GiB up to 16 GiB.
        assert_eq!(read_u64(&buf, 16), 0x1_0000_0000, "region 0 offset");
        assert_eq!(read_u32(&buf, 24), 0x1000, "region 0 page size");
        assert_eq!(
            read_u64(&buf, 32),
            (0x4_0000_0000u64 - 0x1_0000_0000) / 0x1000,
            "region 0 pages"
        );

        // Region 1: big-page (0x10000) from 16 GiB up to 128 GiB.
        assert_eq!(read_u64(&buf, 40), 0x4_0000_0000, "region 1 offset");
        assert_eq!(read_u32(&buf, 48), 0x1_0000, "region 1 page size");
        assert_eq!(
            read_u64(&buf, 56),
            (0x20_0000_0000u64 - 0x4_0000_0000) / 0x1_0000,
            "region 1 pages"
        );
    }

    #[test]
    fn as_gpu_get_va_regions_writes_nothing_when_buffer_size_zero() {
        // A size probe (buffer_size = 0): write no entries, but still report the
        // required size and succeed (mirrors C#).
        let mut nv = NvDrv::new();
        let fd = nv.open("/dev/nvhost-as-gpu").expect("open as-gpu");
        let mut buf = [0u8; 64];
        assert_eq!(nv.ioctl(fd, 0x08, &mut buf), nv_result::SUCCESS);
        assert_eq!(read_u32(&buf, 8), 2 * 0x18, "required size reported");
        assert_eq!(read_u64(&buf, 16), 0, "no region written on a size probe");
    }

    #[test]
    fn gpu_channel_submit_advances_syncpoint_over_ioctl() {
        let mut nv = NvDrv::new();
        let fd = nv.open("/dev/nvhost-gpu").expect("open gpu");

        // SubmitGpfifo with the FenceIncrement flag (offset 12 = 1<<1) advances
        // the channel syncpoint by 2 (C# `IncrementSyncpointMaxExt`), writing the
        // fence at offsets 16/20. Code magic 0x48 (NvHostMagic) selects it.
        let mut buf = [0u8; 24];
        write_u32(&mut buf, 8, 16); // num_entries
        write_u32(&mut buf, 12, 1 << 1); // flags: FenceIncrement
        assert_eq!(nv.ioctl(fd, 0x4808, &mut buf), nv_result::SUCCESS);
        let fence_id = read_u32(&buf, 16);
        assert_ne!(fence_id, 0, "fence syncpoint id");
        assert_eq!(read_u32(&buf, 20), 2, "syncpoint advanced by 2");

        // The ctrl device can then read that very syncpoint's value back.
        let ctrl = nv.open("/dev/nvhost-ctrl").unwrap();
        let mut buf = [0u8; 8];
        write_u32(&mut buf, 0, fence_id);
        assert_eq!(nv.ioctl(ctrl, 0x14, &mut buf), nv_result::SUCCESS);
        assert_eq!(read_u32(&buf, 4), 2);

        // SyncptReadMax (0x1a) reports the same value (current == max here).
        let mut buf = [0u8; 8];
        write_u32(&mut buf, 0, fence_id);
        assert_eq!(nv.ioctl(ctrl, 0x1a, &mut buf), nv_result::SUCCESS);
        assert_eq!(read_u32(&buf, 4), 2);

        // A non-incrementing submit (no flags) returns the current value unchanged.
        let mut buf = [0u8; 24];
        write_u32(&mut buf, 8, 4);
        assert_eq!(nv.ioctl(fd, 0x4808, &mut buf), nv_result::SUCCESS);
        assert_eq!(
            read_u32(&buf, 20),
            2,
            "non-incrementing submit keeps the value"
        );

        // SyncptIncr (0x15) advances the syncpoint by one (done last so it does not
        // perturb the submit assertions above); SyncptRead then reports 3.
        let mut buf = fence_id.to_le_bytes();
        assert_eq!(nv.ioctl(ctrl, 0x15, &mut buf), nv_result::SUCCESS);
        let mut buf = [0u8; 8];
        write_u32(&mut buf, 0, fence_id);
        assert_eq!(nv.ioctl(ctrl, 0x14, &mut buf), nv_result::SUCCESS);
        assert_eq!(read_u32(&buf, 4), 3);
    }

    #[test]
    fn submit_gpfifo_executes_pushbuffer_semaphore_release() {
        // SubmitGpfifo follows each inline GPFIFO entry to its pushbuffer (at a GPU
        // VA, resolved through the as-gpu mapping to guest memory), decodes its
        // host1x methods, and applies them -- here a semaphore release that writes
        // the payload to a translated guest address.
        const CPU_BASE: u64 = 0x4000_0000;
        const GPU_BASE: u64 = 0x1_0000_0000;
        let mut nv = NvDrv::new();
        let mem = SparseGuestMemory::new();

        // An nvmap handle of 0x4000 bytes backed at guest CPU 0x4000_0000.
        let map_fd = nv.open("/dev/nvmap").expect("open nvmap");
        let mut buf = [0u8; 32];
        write_u32(&mut buf, 0, 0x4000);
        assert_eq!(nv.ioctl(map_fd, CREATE, &mut buf), nv_result::SUCCESS);
        let handle = read_u32(&buf, 4);
        let mut buf = [0u8; 40];
        write_u32(&mut buf, 0, handle);
        write_u32(&mut buf, 12, 0x1000); // align
        write_u64(&mut buf, 24, CPU_BASE); // backing CPU address
        assert_eq!(nv.ioctl(map_fd, ALLOC, &mut buf), nv_result::SUCCESS);

        // Map it at GPU VA GPU_BASE (FixedOffset), so GPU_BASE -> CPU_BASE.
        let as_fd = nv.open("/dev/nvhost-as-gpu").expect("open as-gpu");
        let mut buf = [0u8; 40];
        write_u32(&mut buf, 0, 0x1); // FixedOffset
        write_u32(&mut buf, 8, handle);
        write_u64(&mut buf, 24, 0x4000); // mapping_size
        write_u64(&mut buf, 32, GPU_BASE);
        assert_eq!(nv.ioctl(as_fd, 0x06, &mut buf), nv_result::SUCCESS);

        // Pushbuffer at GPU_BASE: release payload 0x42 to the semaphore at GPU VA
        // GPU_BASE + 0x1000. The host1x method writes SemaphoreA..D (methods 4..8):
        // A = upper VA bits (1), B = lower VA (0x1000), C = payload, D = release.
        let inc_sema = i32::from_ne_bytes((4u32 | (4u32 << 16) | (1u32 << 29)).to_ne_bytes());
        let release = 2 | (1 << 24); // Release op, 4-byte form
        let pushbuffer: [i32; 5] = [inc_sema, 0x1, 0x1000, 0x42, release];
        let mut pb_bytes = Vec::new();
        for word in pushbuffer {
            pb_bytes.extend_from_slice(&word.to_le_bytes());
        }
        mem.write(CPU_BASE, &pb_bytes);

        // One GPFIFO entry: pushbuffer at GPU_BASE, 5 words.
        let words = 5u64;
        let entry = (GPU_BASE & 0xFFFF_FFFC) | (((GPU_BASE >> 32) & 0xFF) << 32) | (words << 42);
        let mut data = vec![0u8; 32];
        write_u32(&mut data, 8, 1); // num_entries
        write_u32(&mut data, 12, 1 << 1); // flags: FenceIncrement
        data[24..32].copy_from_slice(&entry.to_le_bytes());

        let channel = nv.open("/dev/nvhost-gpu").expect("open gpu");
        let reader = GuestMemReader(&mem);
        assert_eq!(
            nv.ioctl_with_memory(channel, 0x4808, &mut data, Some(&reader), &[]),
            nv_result::SUCCESS
        );

        // The executed pushbuffer queued the semaphore release at the translated
        // address (GPU_BASE + 0x1000 -> CPU_BASE + 0x1000).
        assert_eq!(
            nv.take_pending_guest_writes(),
            vec![(CPU_BASE + 0x1000, 0x42i32.to_le_bytes().to_vec())]
        );
        // And the channel fence advanced by 2 (FenceIncrement).
        assert_eq!(read_u32(&data, 20), 2, "syncpoint advanced by 2");
    }

    #[test]
    fn submit_gpfifo_ex_reads_entries_from_the_inline_in_buffer() {
        // SubmitGpfifoEx (nr 0x1b, an Ioctl2) carries its GPFIFO entries in the
        // separate inline-in buffer, NOT after the 24-byte arg header. The 24-byte
        // arg buffer alone (entries elsewhere) must still execute the pushbuffer.
        const CPU_BASE: u64 = 0x4000_0000;
        const GPU_BASE: u64 = 0x1_0000_0000;
        let mut nv = NvDrv::new();
        let mem = SparseGuestMemory::new();

        let map_fd = nv.open("/dev/nvmap").expect("open nvmap");
        let mut buf = [0u8; 32];
        write_u32(&mut buf, 0, 0x4000);
        assert_eq!(nv.ioctl(map_fd, CREATE, &mut buf), nv_result::SUCCESS);
        let handle = read_u32(&buf, 4);
        let mut buf = [0u8; 40];
        write_u32(&mut buf, 0, handle);
        write_u32(&mut buf, 12, 0x1000);
        write_u64(&mut buf, 24, CPU_BASE);
        assert_eq!(nv.ioctl(map_fd, ALLOC, &mut buf), nv_result::SUCCESS);

        let as_fd = nv.open("/dev/nvhost-as-gpu").expect("open as-gpu");
        let mut buf = [0u8; 40];
        write_u32(&mut buf, 0, 0x1); // FixedOffset
        write_u32(&mut buf, 8, handle);
        write_u64(&mut buf, 24, 0x4000);
        write_u64(&mut buf, 32, GPU_BASE);
        assert_eq!(nv.ioctl(as_fd, 0x06, &mut buf), nv_result::SUCCESS);

        // Pushbuffer at GPU_BASE: release payload 0x99 to GPU_BASE + 0x800.
        let inc_sema = i32::from_ne_bytes((4u32 | (4u32 << 16) | (1u32 << 29)).to_ne_bytes());
        let pushbuffer: [i32; 5] = [inc_sema, 0x1, 0x800, 0x99, 2 | (1 << 24)];
        let mut pb_bytes = Vec::new();
        for word in pushbuffer {
            pb_bytes.extend_from_slice(&word.to_le_bytes());
        }
        mem.write(CPU_BASE, &pb_bytes);

        // The arg buffer is JUST the 24-byte header (num_entries=1, FenceIncrement);
        // the single GPFIFO entry rides in the inline-in buffer.
        let words = 5u64;
        let entry = (GPU_BASE & 0xFFFF_FFFC) | (((GPU_BASE >> 32) & 0xFF) << 32) | (words << 42);
        let mut data = vec![0u8; 24];
        write_u32(&mut data, 8, 1); // num_entries
        write_u32(&mut data, 12, 1 << 1); // FenceIncrement
        let inline_in = entry.to_le_bytes();

        let channel = nv.open("/dev/nvhost-gpu").expect("open gpu");
        let reader = GuestMemReader(&mem);
        // code magic 0x48, nr 0x1b (SubmitGpfifoEx).
        assert_eq!(
            nv.ioctl_with_memory(channel, 0x481b, &mut data, Some(&reader), &inline_in),
            nv_result::SUCCESS
        );

        assert_eq!(
            nv.take_pending_guest_writes(),
            vec![(CPU_BASE + 0x800, 0x99i32.to_le_bytes().to_vec())],
            "Ex entries came from the inline-in buffer and executed the pushbuffer",
        );
        assert_eq!(read_u32(&data, 20), 2, "syncpoint advanced by 2");
    }

    #[test]
    fn gpu_channel_setup_ioctls_are_serviced() {
        // The GPU channel bring-up sequence the guest issues before SubmitGpfifo.
        // The ioctl `code`'s magic byte disambiguates colliding numbers; a bare nr
        // (magic 0) must NOT be mistaken for a channel ioctl.
        let mut nv = NvDrv::new();
        let fd = nv.open("/dev/nvhost-gpu").expect("open gpu");

        // SetNvMapFd (NvHostMagic 0x48, nr 0x01) acks (vs. Submit, CustomMagic 0x01).
        let mut buf = [0u8; 4];
        write_u32(&mut buf, 0, 3); // nvmap fd
        assert_eq!(nv.ioctl(fd, 0x4801, &mut buf), nv_result::SUCCESS);

        // GetSyncpoint (NvHostCustomMagic 0x00, nr 0x02) -> the channel's syncpoint.
        let mut buf = [0u8; 8];
        assert_eq!(nv.ioctl(fd, 0x0002, &mut buf), nv_result::SUCCESS);
        let syncpoint = read_u32(&buf, 4);
        assert_ne!(syncpoint, 0, "channel has a non-zero syncpoint id");

        // SetPriority (nr 0x0d): Medium (100) accepted, a bogus value rejected.
        let mut buf = [0u8; 4];
        write_u32(&mut buf, 0, 100);
        assert_eq!(nv.ioctl(fd, 0x480d, &mut buf), nv_result::SUCCESS);
        write_u32(&mut buf, 0, 7);
        assert_eq!(nv.ioctl(fd, 0x480d, &mut buf), nv_result::INVALID_INPUT);

        // SetTimeslice (nr 0x1d): in-range accepted, out-of-range rejected.
        write_u32(&mut buf, 0, 2000);
        assert_eq!(nv.ioctl(fd, 0x481d, &mut buf), nv_result::SUCCESS);
        write_u32(&mut buf, 0, 100);
        assert_eq!(nv.ioctl(fd, 0x481d, &mut buf), nv_result::INVALID_INPUT);

        // AllocGpfifoEx2 (nr 0x1a): writes the channel fence at offsets 12/16.
        let mut buf = [0u8; 32];
        assert_eq!(nv.ioctl(fd, 0x481a, &mut buf), nv_result::SUCCESS);
        assert_eq!(
            read_u32(&buf, 12),
            syncpoint,
            "fence carries the channel syncpoint"
        );

        // SubmitGpfifoEx (nr 0x1b) with FenceIncrement: advances the syncpoint by
        // 2 and writes the fence at offsets 16/20, like SubmitGpfifo.
        let mut buf = [0u8; 24];
        write_u32(&mut buf, 8, 2); // num_entries
        write_u32(&mut buf, 12, 1 << 1); // flags: FenceIncrement
        assert_eq!(nv.ioctl(fd, 0x481b, &mut buf), nv_result::SUCCESS);
        assert_eq!(
            read_u32(&buf, 16),
            syncpoint,
            "submit fence carries the channel syncpoint"
        );
        assert_eq!(read_u32(&buf, 20), 2, "syncpoint advanced by 2");

        // Stubs that must ack: AllocObjCtx (0x09), ZcullBind (0x0b),
        // SetErrorNotifier (0x0c), SetUserData (NvGpuMagic 0x47, 0x14).
        let mut buf = [0u8; 32];
        for code in [0x4809u32, 0x480b, 0x480c, 0x4714] {
            assert_eq!(
                nv.ioctl(fd, code, &mut buf),
                nv_result::SUCCESS,
                "code {code:#x}"
            );
        }
    }

    /// `QueryEvent` hands back the *same* event for the same `(fd, event_id)`
    /// across calls (C# returns one pre-created `KEvent`), so repeated queries
    /// share a single signal state; a different `event_id` is independent.
    #[test]
    fn query_event_returns_a_consistent_event_per_id() {
        let request = HipcMessage::default();
        let mut svc = NvDrvService::new();
        let mut input = Vec::new();
        input.extend_from_slice(&1u32.to_le_bytes()); // fd
        input.extend_from_slice(&2u32.to_le_bytes()); // event_id

        let query = |svc: &mut NvDrvService, input: &[u8]| {
            svc.dispatch(&ServiceContext {
                command_id: 4,
                input,
                request: &request,
            });
            svc.take_pending_events()
        };

        let first = query(&mut svc, &input);
        let second = query(&mut svc, &input);
        assert_eq!(first.len(), 1);
        assert_eq!(second.len(), 1);
        // Signalling the event from the first query is visible through the second
        // query's event: they are one shared event, not two independent ones.
        first[0].signal();
        assert!(
            second[0].is_signaled(),
            "repeated QueryEvent shares one signal state"
        );

        // A different event id is an independent (unsignalled) event.
        let mut other = Vec::new();
        other.extend_from_slice(&1u32.to_le_bytes()); // fd
        other.extend_from_slice(&3u32.to_le_bytes()); // event_id
        let third = query(&mut svc, &other);
        assert!(
            !third[0].is_signaled(),
            "a different event id is an independent event"
        );
    }

    #[test]
    fn syncpt_wait_blocks_until_syncpoint_advances() {
        use crate::services::syncpoints::{GpuSyncpoints, LocalSyncpoints};

        let syncpoints = Arc::new(LocalSyncpoints::new());
        let mut nv =
            NvDrv::new().with_syncpoints(Arc::clone(&syncpoints) as Arc<dyn GpuSyncpoints>);
        let ctrl = nv.open("/dev/nvhost-ctrl").unwrap();

        let sp_clone = Arc::clone(&syncpoints);
        let worker = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            sp_clone.increment(1);
            sp_clone.increment(1);
        });

        let mut buf = [0u8; 16];
        write_u32(&mut buf, 0, 1); // syncpoint 1
        write_u32(&mut buf, 4, 2); // threshold 2
        write_u32(&mut buf, 8, 500); // 500ms timeout
        assert_eq!(nv.ioctl(ctrl, 0x16, &mut buf), nv_result::SUCCESS);
        assert_eq!(read_u32(&buf, 12), 2);
        worker.join().unwrap();

        // Out-of-range syncpoint id is rejected cleanly.
        let mut bad = [0u8; 16];
        write_u32(&mut bad, 0, 9999);
        assert_eq!(nv.ioctl(ctrl, 0x16, &mut bad), nv_result::INVALID_INPUT);
    }

    /// Issues ioctl `code` on `fd` the way the executor bridge does.
    fn bridge_ioctl(
        svc: &mut NvDrvService,
        fd: u32,
        code: u32,
        buffer: &[u8],
    ) -> crate::sf::service::ServiceReply {
        let guest = SparseGuestMemory::new();
        let mut input = fd.to_le_bytes().to_vec();
        input.extend_from_slice(&code.to_le_bytes());
        let request = HipcMessage {
            send_data: vec![buffer.to_vec()],
            ..HipcMessage::default()
        };
        svc.dispatch_with_memory(
            &ServiceContext {
                command_id: 1,
                input: &input,
                request: &request,
            },
            &[],
            Some(&GuestMemReader(&guest)),
        )
    }

    /// Through the bridge a pending `SyncptWait` returns at once, handing the wait
    /// back with both possible answers instead of blocking the service host.
    #[test]
    fn syncpt_wait_defers_off_core_through_the_bridge() {
        use crate::services::syncpoints::{GpuSyncpoints, LocalSyncpoints};

        let syncpoints = Arc::new(LocalSyncpoints::new());
        syncpoints.increment(1);
        let mut svc = NvDrvService::new();
        svc.nvdrv = NvDrv::new().with_syncpoints(Arc::clone(&syncpoints) as Arc<dyn GpuSyncpoints>);
        let ctrl = svc.nvdrv.open("/dev/nvhost-ctrl").unwrap();

        let mut wait = [0u8; 16];
        write_u32(&mut wait, 0, 1); // syncpoint 1
        write_u32(&mut wait, 4, 3); // threshold 3
        write_u32(&mut wait, 8, 100); // 100 ms
        let reply = bridge_ioctl(&mut svc, ctrl, 0x16, &wait);
        assert_eq!(read_u32(reply.output_bytes(), 0), nv_result::SUCCESS);
        assert_eq!(read_u32(&reply.recv_data, 12), 3);
        assert_eq!(reply.defer_sleep_ns, 100_000_000);
        let timed_out = reply.defer_timeout.expect("timeout answer");
        assert_eq!(read_u32(&timed_out.output, 0), nv_result::TIMEOUT);
        assert_eq!(read_u32(&timed_out.recv_data, 12), 1);

        let reached = reply.defer_wait_event.expect("wait event");
        syncpoints.increment(1);
        assert!(!reached.is_signaled());
        syncpoints.increment(1);
        assert!(reached.is_signaled());

        // A fence already reached, and a zero-timeout poll, need no wait.
        let reply = bridge_ioctl(&mut svc, ctrl, 0x16, &wait);
        assert_eq!(read_u32(reply.output_bytes(), 0), nv_result::SUCCESS);
        assert!(reply.defer_wait_event.is_none());
        write_u32(&mut wait, 4, 9);
        write_u32(&mut wait, 8, 0);
        let reply = bridge_ioctl(&mut svc, ctrl, 0x16, &wait);
        assert_eq!(read_u32(reply.output_bytes(), 0), nv_result::TIMEOUT);
        assert!(reply.defer_wait_event.is_none());
    }

    /// The third `EventWait` on a fence canceled twice parks the caller off-core
    /// until the fence is reached, and leaves the slot reusable.
    #[test]
    fn failing_fence_wait_defers_off_core_through_the_bridge() {
        use crate::services::syncpoints::{GpuSyncpoints, LocalSyncpoints};

        let syncpoints = Arc::new(LocalSyncpoints::new());
        let mut svc = NvDrvService::new();
        svc.nvdrv = NvDrv::new().with_syncpoints(Arc::clone(&syncpoints) as Arc<dyn GpuSyncpoints>);
        let ctrl = svc.nvdrv.open("/dev/nvhost-ctrl").unwrap();
        let mut wait = [0u8; 16];
        write_u32(&mut wait, 0, 2); // syncpoint 2
        write_u32(&mut wait, 4, 1); // threshold 1
        write_u32(&mut wait, 8, 1000);

        for _ in 0..2 {
            let reply = bridge_ioctl(&mut svc, ctrl, 0x1d, &wait);
            assert_eq!(read_u32(reply.output_bytes(), 0), nv_result::TRY_AGAIN);
            assert!(reply.defer_wait_event.is_none());
            let slot = read_u32(&reply.recv_data, 12) & 0xFFFF;
            let reply = bridge_ioctl(&mut svc, ctrl, 0x1c, &slot.to_le_bytes());
            assert_eq!(read_u32(reply.output_bytes(), 0), nv_result::SUCCESS);
        }

        let reply = bridge_ioctl(&mut svc, ctrl, 0x1d, &wait);
        assert_eq!(read_u32(reply.output_bytes(), 0), nv_result::SUCCESS);
        assert_eq!(read_u32(&reply.recv_data, 12), 1);
        assert!(reply.defer_timeout.is_none(), "succeeds either way");
        let reached = reply.defer_wait_event.expect("wait event");
        let slot_event = svc
            .nvdrv
            .ctrl_query_event(ctrl, (2 << 16) | 0x1000_0000)
            .expect("slot 0");
        assert!(!reached.is_signaled() && !slot_event.is_signaled());
        syncpoints.increment(2);
        assert!(reached.is_signaled() && slot_event.is_signaled());

        // EventUnregister succeeds: the slot is not stuck waiting.
        let reply = bridge_ioctl(&mut svc, ctrl, 0x20, &0u32.to_le_bytes());
        assert_eq!(read_u32(reply.output_bytes(), 0), nv_result::SUCCESS);
    }

    #[test]
    fn submit_gpfifo_deferred_rejects_out_of_range_wait_fence() {
        use crate::services::gpu_backend::GpuChannelBackend;
        use crate::services::syncpoints::LocalSyncpoints;

        #[derive(Debug)]
        struct StubGpu;
        impl GpuChannelBackend for StubGpu {
            fn create_channel(&self) -> u64 {
                1
            }
            fn destroy_channel(&self, _: u64) {}
            fn create_address_space(&self) -> u64 {
                1
            }
            fn as_map(&self, _: u64, _: u64, _: u64, _: u64, _: u8) {}
            fn as_unmap(&self, _: u64, _: u64, _: u64) {}
            fn bind_channel(&self, _: u64, _: u64) {}
            fn push_entries(&self, _: u64, _: &[u64]) {}
            fn push_host_command_buffer(&self, _: u64, _: &[u32]) {}
            fn signal_new_entries(&self) {}
            fn interrupt(&self) {}
        }

        let mut nv = NvDrv::new()
            .with_syncpoints(Arc::new(LocalSyncpoints::new()))
            .with_gpu(Arc::new(StubGpu));
        let ch = nv.open("/dev/nvhost-gpu").unwrap();
        let mut buf = [0u8; 24];
        write_u32(&mut buf, 12, 1 << 0); // FENCE_WAIT
        write_u32(&mut buf, 16, 0xFFFF); // out-of-range in_fence_id
        write_u32(&mut buf, 20, 1);
        assert_eq!(nv.ioctl(ch, 0x4808, &mut buf), nv_result::INVALID_INPUT);
    }

    #[test]
    fn submit_gpfifo_deferred_handles_stack_small_and_heap_large_batches() {
        use crate::services::gpu_backend::GpuChannelBackend;
        use crate::services::syncpoints::LocalSyncpoints;
        use std::sync::Mutex;

        #[derive(Debug, Default)]
        struct RecordingGpu(Mutex<Vec<(u64, Vec<u64>)>>);
        impl GpuChannelBackend for RecordingGpu {
            fn create_channel(&self) -> u64 {
                7
            }
            fn destroy_channel(&self, _: u64) {}
            fn create_address_space(&self) -> u64 {
                1
            }
            fn as_map(&self, _: u64, _: u64, _: u64, _: u64, _: u8) {}
            fn as_unmap(&self, _: u64, _: u64, _: u64) {}
            fn bind_channel(&self, _: u64, _: u64) {}
            fn push_entries(&self, channel: u64, entries: &[u64]) {
                self.0.lock().unwrap().push((channel, entries.to_vec()));
            }
            fn push_host_command_buffer(&self, _: u64, _: &[u32]) {}
            fn signal_new_entries(&self) {}
            fn interrupt(&self) {}
        }

        let gpu = Arc::new(RecordingGpu::default());
        let mut nv = NvDrv::new()
            .with_syncpoints(Arc::new(LocalSyncpoints::new()))
            .with_gpu(Arc::clone(&gpu) as Arc<dyn GpuChannelBackend>);
        let ch = nv.open("/dev/nvhost-gpu").unwrap();

        // (entries the header declares, entries present behind it)
        for (declared, present) in [
            (0, 0),
            (1, 1),
            (64, 64),
            (65, 65),
            (200, 200),
            (2, 100),
            (100, 3),
            (u32::MAX, 70),
        ] {
            let entries: Vec<u64> = (1..=present).map(|i| (i << 32) | 0xABCD).collect();
            let mut buf = vec![0u8; 24];
            write_u32(&mut buf, 8, declared);
            buf.extend(entries.iter().flat_map(|e| e.to_le_bytes()));
            assert_eq!(nv.ioctl(ch, 0x4808, &mut buf), nv_result::SUCCESS);

            let pushed = std::mem::take(&mut *gpu.0.lock().unwrap());
            let expected = &entries[..entries.len().min(declared as usize)];
            assert_eq!(
                pushed,
                [(7, expected.to_vec())],
                "{declared} declared, {present} present"
            );
        }
    }

    /// The backend tells by the order of the calls what belongs to a submission.
    #[test]
    fn submit_gpfifo_deferred_pushes_one_submission_ended_by_a_signal() {
        use crate::services::gpu_backend::GpuChannelBackend;
        use crate::services::syncpoints::LocalSyncpoints;
        use std::sync::Mutex;

        #[derive(Debug, Default)]
        struct RecordingGpu(Mutex<Vec<String>>);
        impl RecordingGpu {
            fn log(&self, call: String) {
                self.0.lock().unwrap().push(call);
            }
        }
        impl GpuChannelBackend for RecordingGpu {
            fn create_channel(&self) -> u64 {
                7
            }
            fn destroy_channel(&self, _: u64) {}
            fn create_address_space(&self) -> u64 {
                1
            }
            fn as_map(&self, _: u64, _: u64, _: u64, _: u64, _: u8) {}
            fn as_unmap(&self, _: u64, _: u64, _: u64) {}
            fn bind_channel(&self, _: u64, _: u64) {}
            fn push_entries(&self, channel: u64, entries: &[u64]) {
                self.log(format!("{channel}: {} entries", entries.len()));
            }
            fn push_host_command_buffer(&self, channel: u64, words: &[u32]) {
                let is_wait = words == wait_command_buffer(3, 1);
                self.log(format!("{channel}: wait={is_wait}"));
            }
            fn signal_new_entries(&self) {
                self.log("signal".into());
            }
            fn interrupt(&self) {}
        }

        const FENCE_WAIT: u32 = 1 << 0;
        const FENCE_INCREMENT: u32 = 1 << 1;

        let gpu = Arc::new(RecordingGpu::default());
        let mut nv = NvDrv::new()
            .with_syncpoints(Arc::new(LocalSyncpoints::new()))
            .with_gpu(Arc::clone(&gpu) as Arc<dyn GpuChannelBackend>);
        let ch = nv.open("/dev/nvhost-gpu").unwrap();
        // Arm syncpoint 3 with max=1 (> min=0) so threshold 1 is genuinely pending
        // and not elided by the expired-syncpoint fast path.
        let _ = nv.host_syncpt.increment_syncpoint_max_ext(3, 1);
        for entries in [0u32, 2] {
            for flags in [0, FENCE_WAIT, FENCE_INCREMENT, FENCE_WAIT | FENCE_INCREMENT] {
                let mut buf = vec![0u8; 24 + entries as usize * 8];
                write_u32(&mut buf, 8, entries);
                write_u32(&mut buf, 12, flags);
                write_u32(&mut buf, 16, 3);
                write_u32(&mut buf, 20, 1);
                assert_eq!(nv.ioctl(ch, 0x4808, &mut buf), nv_result::SUCCESS);

                let mut expected = Vec::new();
                if flags & FENCE_WAIT != 0 {
                    expected.push("7: wait=true".to_owned());
                }
                expected.push(format!("7: {entries} entries"));
                if flags & FENCE_INCREMENT != 0 {
                    expected.push("7: wait=false".to_owned());
                }
                expected.push("signal".to_owned());
                assert_eq!(std::mem::take(&mut *gpu.0.lock().unwrap()), expected);
            }
        }
        // Already-expired syncpoint (threshold 0 <= min 0) elides the wait buffer.
        let mut expired_buf = [0u8; 24];
        write_u32(&mut expired_buf, 8, 0);
        write_u32(&mut expired_buf, 12, FENCE_WAIT);
        write_u32(&mut expired_buf, 16, 3);
        write_u32(&mut expired_buf, 20, 0);
        assert_eq!(nv.ioctl(ch, 0x4808, &mut expired_buf), nv_result::SUCCESS);
        assert_eq!(
            std::mem::take(&mut *gpu.0.lock().unwrap()),
            ["7: 0 entries", "signal"]
        );
    }

    #[test]
    fn output_only_ioctl_zcull_get_info_succeeds_without_input_buffer() {
        let mut svc = NvDrvService::new();
        let fd = svc.nvdrv.open("/dev/nvhost-ctrl-gpu").unwrap();

        // Build an Ioctl (cmd 1) request for ZcullGetInfo (0x8028_4702): output-only,
        // so send_data is empty and only a 40-byte recv buffer is provided.
        let mut payload = Vec::with_capacity(8);
        payload.extend_from_slice(&fd.to_le_bytes());
        payload.extend_from_slice(&0x8028_4702u32.to_le_bytes());
        let mut msg = HipcMessage::default();
        msg.recv_buffers.push(HipcBufferDescriptor {
            address: 0x2000_0000,
            size: 40,
            mode: 0,
        });
        let ctx = ServiceContext {
            command_id: 1,
            input: &payload,
            request: &msg,
        };

        let reply = svc.dispatch(&ctx);
        assert_eq!(reply.result, 0);
        let errno = u32::from_le_bytes(reply.output_bytes()[0..4].try_into().unwrap());
        assert_eq!(errno, nv_result::SUCCESS);
        let out = &reply.recv_data;
        assert_eq!(out.len(), 40);
        assert_eq!(u32::from_le_bytes(out[0..4].try_into().unwrap()), 0x20);
        assert_eq!(u32::from_le_bytes(out[8..12].try_into().unwrap()), 0x400);
        assert_eq!(u32::from_le_bytes(out[12..16].try_into().unwrap()), 0x800);
    }

    #[test]
    fn ctrl_gpu_zbc_set_table_and_monotonic_gpu_time() {
        let mut nv = NvDrv::new();
        let fd = nv.open("/dev/nvhost-ctrl-gpu").unwrap();

        let mut zbc = [0u8; 44];
        assert_eq!(nv.ioctl(fd, 0x402c_4703, &mut zbc), nv_result::SUCCESS);

        let mut t1_buf = [0u8; 16];
        let mut t2_buf = [0u8; 16];
        assert_eq!(nv.ioctl(fd, 0x8010_471c, &mut t1_buf), nv_result::SUCCESS);
        std::thread::sleep(std::time::Duration::from_millis(2));
        assert_eq!(nv.ioctl(fd, 0x8010_471c, &mut t2_buf), nv_result::SUCCESS);
        let t1 = read_u64(&t1_buf, 0);
        let t2 = read_u64(&t2_buf, 0);
        assert!(
            t2 > t1,
            "GetGpuTime must advance monotonically ({t1} -> {t2})"
        );
    }

    #[test]
    fn separate_host_ctrl_fds_have_independent_event_slots() {
        let mut nv = NvDrv::new();
        let fd_nvn = nv.open("/dev/nvhost-ctrl").unwrap();
        let fd_movie = nv.open("/dev/nvhost-ctrl").unwrap();

        // Both clients register slot 0 independently.
        let mut reg = [0u8; 4];
        assert_eq!(nv.ioctl(fd_nvn, 0xc004_001f, &mut reg), nv_result::SUCCESS);
        assert_eq!(
            nv.ioctl(fd_movie, 0xc004_001f, &mut reg),
            nv_result::SUCCESS
        );

        // Movie client arms slot 0 on syncpoint 4, thresh 1 -> TryAgain (Waiting).
        let mut wait_movie = [0u8; 16];
        write_u32(&mut wait_movie, 0, 4);
        write_u32(&mut wait_movie, 4, 1);
        write_u32(&mut wait_movie, 8, u32::MAX);
        write_u32(&mut wait_movie, 12, 0);
        assert_eq!(
            nv.ioctl(fd_movie, 0xc010_001e, &mut wait_movie),
            nv_result::TRY_AGAIN
        );

        // NVN client arms ITS OWN slot 0 on syncpoint 1, thresh 1 -> must succeed
        // with TryAgain, NOT InvalidInput from colliding with fd_movie's slot 0!
        let mut wait_nvn = [0u8; 16];
        write_u32(&mut wait_nvn, 0, 1);
        write_u32(&mut wait_nvn, 4, 1);
        write_u32(&mut wait_nvn, 8, 100);
        write_u32(&mut wait_nvn, 12, 0);
        assert_eq!(
            nv.ioctl(fd_nvn, 0xc010_001e, &mut wait_nvn),
            nv_result::TRY_AGAIN
        );

        // Each fd's QueryEvent resolves its own armed event independently
        // (matching `QueryEvent(fd, 0x1000_0000 | (syncpt_id << 16) | slot)`).
        let ev_movie = nv
            .ctrl_query_event(fd_movie, 0x1000_0000 | (4 << 16))
            .expect("movie event");
        let ev_nvn = nv
            .ctrl_query_event(fd_nvn, 0x1000_0000 | (1 << 16))
            .expect("nvn event");
        assert!(!ev_movie.is_signaled());
        assert!(!ev_nvn.is_signaled());

        // Signaling syncpoint 4 wakes only fd_movie's event, not fd_nvn's.
        let _ = nv.syncpoints.increment(4);
        assert!(ev_movie.is_signaled());
        assert!(!ev_nvn.is_signaled());

        // Signaling syncpoint 1 wakes fd_nvn's event.
        let _ = nv.syncpoints.increment(1);
        assert!(ev_nvn.is_signaled());

        nv.close(fd_movie);
        nv.close(fd_nvn);
    }

    #[test]
    fn as_gpu_remap_0x0d_and_0x14_coalesce_contiguous_maps_and_unmaps() {
        use crate::services::gpu_backend::GpuChannelBackend;
        use std::sync::Mutex;

        #[derive(Debug, Default)]
        struct RecordingAsGpu {
            ops: Mutex<Vec<String>>,
        }
        impl GpuChannelBackend for RecordingAsGpu {
            fn create_channel(&self) -> u64 {
                1
            }
            fn destroy_channel(&self, _: u64) {}
            fn create_address_space(&self) -> u64 {
                42
            }
            fn as_map(&self, as_id: u64, cpu_va: u64, gpu_va: u64, size: u64, kind: u8) {
                self.ops.lock().unwrap().push(format!(
                    "map:{as_id}:{cpu_va:#x}:{gpu_va:#x}:{size:#x}:{kind}"
                ));
            }
            fn as_unmap(&self, as_id: u64, gpu_va: u64, size: u64) {
                self.ops
                    .lock()
                    .unwrap()
                    .push(format!("unmap:{as_id}:{gpu_va:#x}:{size:#x}"));
            }
            fn bind_channel(&self, _: u64, _: u64) {}
            fn push_entries(&self, _: u64, _: &[u64]) {}
            fn push_host_command_buffer(&self, _: u64, _: &[u32]) {}
            fn signal_new_entries(&self) {}
            fn interrupt(&self) {}
        }

        let gpu = Arc::new(RecordingAsGpu::default());
        let mut nv = NvDrv::new().with_gpu(Arc::clone(&gpu) as Arc<dyn GpuChannelBackend>);
        let map_fd = nv.open("/dev/nvmap").unwrap();
        let as_fd = nv.open("/dev/nvhost-as-gpu").unwrap();

        // Create & allocate a 1 MiB nvmap handle at CPU VA 0x2000_0000.
        let mut create = [0u8; 32];
        write_u32(&mut create, 0, 0x10_0000);
        assert_eq!(
            nv.ioctl(map_fd, 0xC008_0101, &mut create),
            nv_result::SUCCESS
        );
        let handle = read_u32(&create, 4);
        let mut alloc = [0u8; 40];
        write_u32(&mut alloc, 0, handle);
        write_u32(&mut alloc, 12, 0x1_0000);
        write_u64(&mut alloc, 24, 0x2000_0000);
        assert_eq!(
            nv.ioctl(map_fd, 0xC020_0104, &mut alloc),
            nv_result::SUCCESS
        );

        // 1. Switch 1 Remap (0x14, 20-byte entries, 64 KiB big pages):
        //    - 3 contiguous unmaps at 0x10_0000..0x13_0000 -> 1 coalesced unmap
        //    - 2 contiguous maps (kind 0xFE) at 0x10_0000..0x12_0000 -> 1 coalesced map
        //    - 1 contiguous GPU VA map with DIFFERENT kind (0xDB) -> separate map
        //    - 1 non-contiguous CPU VA map (kind 0xDB) -> separate map
        let encode_14 = |kind: u16, h: u32, map_off_pages: u32, gpu_off_pages: u32, pages: u32| {
            let mut e = [0u8; 20];
            e[2..4].copy_from_slice(&kind.to_le_bytes());
            e[4..8].copy_from_slice(&h.to_le_bytes());
            e[8..12].copy_from_slice(&map_off_pages.to_le_bytes());
            e[12..16].copy_from_slice(&gpu_off_pages.to_le_bytes());
            e[16..20].copy_from_slice(&pages.to_le_bytes());
            e
        };
        let mut batch14 = Vec::new();
        batch14.extend_from_slice(&encode_14(0, 0, 0, 0x10, 1));
        batch14.extend_from_slice(&encode_14(0, 0, 0, 0x11, 1));
        batch14.extend_from_slice(&encode_14(0, 0, 0, 0x12, 1));
        batch14.extend_from_slice(&encode_14(0xFE, handle, 0, 0x10, 1));
        batch14.extend_from_slice(&encode_14(0xFE, handle, 1, 0x11, 1));
        batch14.extend_from_slice(&encode_14(0xDB, handle, 2, 0x12, 1));
        batch14.extend_from_slice(&encode_14(0xDB, handle, 5, 0x13, 1));
        assert_eq!(nv.ioctl(as_fd, 0x4114, &mut batch14), nv_result::SUCCESS);
        assert_eq!(
            std::mem::take(&mut *gpu.ops.lock().unwrap()),
            vec![
                "unmap:42:0x100000:0x30000",
                "map:42:0x20000000:0x100000:0x20000:254",
                "map:42:0x20020000:0x120000:0x10000:219",
                "map:42:0x20050000:0x130000:0x10000:219",
            ]
        );

        // 2. Switch 2 Remap (0x0d, 40-byte entries, 64 KiB shift):
        //    - 4 contiguous maps -> 1 coalesced map
        //    - 2 contiguous unmaps + 1 gapped unmap -> 2 unmaps
        let encode_s2_remap = |h: u32, mem_off_pages: u64, virt_off_pages: u64, num_pages: u64| {
            let mut e = [0u8; 40];
            e[8..12].copy_from_slice(&h.to_le_bytes());
            e[16..24].copy_from_slice(&mem_off_pages.to_le_bytes());
            e[24..32].copy_from_slice(&virt_off_pages.to_le_bytes());
            e[32..40].copy_from_slice(&num_pages.to_le_bytes());
            e
        };
        let mut s2_remap_batch = Vec::new();
        for p in 0u64..4 {
            s2_remap_batch.extend_from_slice(&encode_s2_remap(handle, p, 0x20 + p, 1));
        }
        s2_remap_batch.extend_from_slice(&encode_s2_remap(0, 0, 0x20, 1));
        s2_remap_batch.extend_from_slice(&encode_s2_remap(0, 0, 0x21, 1));
        s2_remap_batch.extend_from_slice(&encode_s2_remap(0, 0, 0x23, 1));
        assert_eq!(
            nv.ioctl(as_fd, 0x410d, &mut s2_remap_batch),
            nv_result::SUCCESS
        );
        assert_eq!(
            std::mem::take(&mut *gpu.ops.lock().unwrap()),
            vec![
                "map:42:0x20000000:0x200000:0x40000:0",
                "unmap:42:0x200000:0x20000",
                "unmap:42:0x230000:0x10000",
            ]
        );
    }

    #[test]
    fn as_gpu_remap_in_range_partial_and_coalesced_unmaps_update_space() {
        let mut nv = NvDrv::new();
        let map_fd = nv.open("/dev/nvmap").unwrap();
        let as_fd = nv.open("/dev/nvhost-as-gpu").unwrap();

        let mut create = [0u8; 32];
        write_u32(&mut create, 0, 0x10_0000);
        assert_eq!(
            nv.ioctl(map_fd, 0xC008_0101, &mut create),
            nv_result::SUCCESS
        );
        let handle = read_u32(&create, 4);
        let mut alloc = [0u8; 40];
        write_u32(&mut alloc, 0, handle);
        write_u32(&mut alloc, 12, 0x1_0000);
        write_u64(&mut alloc, 24, 0x2000_0000);
        assert_eq!(
            nv.ioctl(map_fd, 0xC020_0104, &mut alloc),
            nv_result::SUCCESS
        );

        let encode_14 = |kind: u16, h: u32, map_off_pages: u32, gpu_off_pages: u32, pages: u32| {
            let mut e = [0u8; 20];
            e[2..4].copy_from_slice(&kind.to_le_bytes());
            e[4..8].copy_from_slice(&h.to_le_bytes());
            e[8..12].copy_from_slice(&map_off_pages.to_le_bytes());
            e[12..16].copy_from_slice(&gpu_off_pages.to_le_bytes());
            e[16..20].copy_from_slice(&pages.to_le_bytes());
            e
        };
        let encode_s2_remap = |h: u32, mem_off_pages: u64, virt_off_pages: u64, num_pages: u64| {
            let mut e = [0u8; 40];
            e[8..12].copy_from_slice(&h.to_le_bytes());
            e[16..24].copy_from_slice(&mem_off_pages.to_le_bytes());
            e[24..32].copy_from_slice(&virt_off_pages.to_le_bytes());
            e[32..40].copy_from_slice(&num_pages.to_le_bytes());
            e
        };

        // In-range mappings (`>= 0x1_0000_0000`, i.e. 64 KiB page index `>= 0x1_0000`):
        // verify software address-space registry stays exact across partial unmaps of
        // coalesced maps AND coalesced unmaps of separately-mapped adjacent regions.
        let mut s2_in_range = Vec::new();
        for p in 0u64..4 {
            s2_in_range.extend_from_slice(&encode_s2_remap(handle, p, 0x1_0020 + p, 1));
        }
        s2_in_range.extend_from_slice(&encode_s2_remap(0, 0, 0x1_0020, 1));
        s2_in_range.extend_from_slice(&encode_s2_remap(0, 0, 0x1_0021, 1));
        s2_in_range.extend_from_slice(&encode_s2_remap(0, 0, 0x1_0023, 1));
        assert_eq!(
            nv.ioctl(as_fd, 0x410d, &mut s2_in_range),
            nv_result::SUCCESS
        );
        assert_eq!(nv.translate_gpu_for(as_fd, 0x1_0020_0000), None);
        assert_eq!(nv.translate_gpu_for(as_fd, 0x1_0021_0000), None);
        assert_eq!(
            nv.translate_gpu_for(as_fd, 0x1_0022_0000),
            Some(0x2002_0000)
        );
        assert_eq!(nv.translate_gpu_for(as_fd, 0x1_0023_0000), None);

        for p in 0u32..3 {
            let mut single = encode_14(0xFE, handle, p, 0x1_0040 + p, 1).to_vec();
            assert_eq!(nv.ioctl(as_fd, 0x4114, &mut single), nv_result::SUCCESS);
        }
        let mut s1_unmap_batch = Vec::new();
        for p in 0u32..3 {
            s1_unmap_batch.extend_from_slice(&encode_14(0, 0, 0, 0x1_0040 + p, 1));
        }
        assert_eq!(
            nv.ioctl(as_fd, 0x4114, &mut s1_unmap_batch),
            nv_result::SUCCESS
        );
        assert_eq!(nv.translate_gpu_for(as_fd, 0x1_0040_0000), None);
        assert_eq!(nv.translate_gpu_for(as_fd, 0x1_0041_0000), None);
        assert_eq!(nv.translate_gpu_for(as_fd, 0x1_0042_0000), None);

        for p in 0u64..3 {
            let mut single = encode_s2_remap(handle, p, 0x1_0050 + p, 1).to_vec();
            assert_eq!(nv.ioctl(as_fd, 0x410d, &mut single), nv_result::SUCCESS);
        }
        let mut s2_unmap_batch = Vec::new();
        for p in 0u64..3 {
            s2_unmap_batch.extend_from_slice(&encode_s2_remap(0, 0, 0x1_0050 + p, 1));
        }
        assert_eq!(
            nv.ioctl(as_fd, 0x410d, &mut s2_unmap_batch),
            nv_result::SUCCESS
        );
        assert_eq!(nv.translate_gpu_for(as_fd, 0x1_0050_0000), None);
        assert_eq!(nv.translate_gpu_for(as_fd, 0x1_0051_0000), None);
        assert_eq!(nv.translate_gpu_for(as_fd, 0x1_0052_0000), None);
    }

    #[test]
    fn host1x_submit_validates_before_raising_syncpoint_maxes() {
        type Submission<'a> = (&'a [[u32; 3]], &'a [(u32, u32)]);

        const SUBMIT: u32 = 0x0001;
        let gpu = Arc::new(TrackingGpu::default());
        let mut nv = NvDrv::new().with_gpu(Arc::clone(&gpu) as Arc<dyn GpuChannelBackend>);
        let fd = nv.open("/dev/nvhost-nvdec").unwrap();
        let id = nv.channels[&fd].syncpoint_id();
        let handle = allocated_handle(&nv, 0x1000, 0x4000_0000);
        let large = allocated_handle(&nv, 0x80_0000, 0x5000_0000);
        let unallocated = nv.nvmap().create(0x1000).unwrap();

        let valid = [handle, 0xF00, 0x40];
        let rejected: [Submission<'_>; 8] = [
            (&[valid], &[(id, 1), (192, 1)]),
            (&[valid], &[(id, 1), (u32::MAX, 1)]),
            (&[valid, [0xDEAD, 0, 1]], &[(id, 1)]),
            (&[valid, [unallocated, 0, 1]], &[(id, 1)]),
            (&[valid, [handle, 0xF00, 0x41]], &[(id, 1)]),
            (&[valid, [handle, u32::MAX, u32::MAX]], &[(id, 1)]),
            (&[valid, [large, 0, 1 << 20]], &[(id, 1)]),
            (&[[large, 0, 1 << 19]; 3], &[(id, 1)]),
        ];
        for (case, (cmd_bufs, incrs)) in rejected.into_iter().enumerate() {
            let mut data = host1x_submission(cmd_bufs, incrs);
            let result = nv.ioctl(fd, SUBMIT, &mut data);
            assert_eq!(result, nv_result::INVALID_INPUT, "case {case}");
            assert_eq!(nv.host_syncpt.read_syncpoint_max_value(id), 0);
        }
        assert_eq!(*gpu.host1x_buffers.lock(), []);

        let mut data = host1x_submission(&[valid, [large, 0, 0]], &[(id, 3), (id, 2)]);
        assert_eq!(nv.ioctl(fd, SUBMIT, &mut data), nv_result::SUCCESS);
        let fences = data.len() - 8;
        assert_eq!(read_u32(&data, fences), 3);
        assert_eq!(read_u32(&data, fences + 4), 5);
        assert_eq!(*gpu.host1x_buffers.lock(), [(0x4000_0F00, 0x40)]);
    }

    #[test]
    fn huge_syncpoint_increments_are_booked_at_once() {
        let gpu = Arc::new(TrackingGpu::default());
        let mut nv = NvDrv::new().with_gpu(gpu);
        let fd = nv.open("/dev/nvhost-vic").unwrap();
        let id = nv.channels[&fd].syncpoint_id();

        // One by one, each of these would take seconds.
        let mut data = host1x_submission(&[], &[(id, u32::MAX); 50]);
        assert_eq!(nv.ioctl(fd, 0x0001, &mut data), nv_result::SUCCESS);
        assert_eq!(read_u32(&data, data.len() - 4), 50u32.wrapping_neg());

        let mut data = [0u8; 24];
        write_u32(&mut data, 12, 1 << 8); // flags: IncrementWithValue
        write_u32(&mut data, 20, 1 << 31);
        assert_eq!(nv.ioctl(fd, 0x4808, &mut data), nv_result::SUCCESS);
        assert_eq!(read_u32(&data, 20), (1u32 << 31) - 50);
    }

    #[test]
    fn open_fails_without_a_free_syncpoint() {
        let gpu = Arc::new(TrackingGpu::default());
        let host_syncpt = Arc::new(NvHostSyncpt::new());
        let sessions = [
            NvDrv::new().with_gpu(Arc::clone(&gpu) as Arc<dyn GpuChannelBackend>),
            NvDrv::new(),
        ];
        for nv in sessions {
            let mut nv = nv.with_shared_host_syncpt(Arc::clone(&host_syncpt));
            let fds: Vec<u32> = std::iter::from_fn(|| nv.open("/dev/nvhost-nvdec")).collect();
            // All but the invalid syncpoint 0 and the two VBlank ones.
            assert_eq!(fds.len(), 189);
            assert!(
                nv.channels
                    .values()
                    .all(|channel| channel.syncpoint_id() != 0)
            );
            assert_eq!(nv.fds.len(), fds.len());
            let open_objects = gpu.open_objects();
            assert!(nv.open("/dev/nvhost-gpu").is_none());
            assert_eq!(gpu.open_objects(), open_objects);
            // Nodes without a syncpoint still open, and closing a channel frees one.
            assert!(nv.open("/dev/nvmap").is_some());
            nv.close(fds[7]);
            assert!(nv.open("/dev/nvhost-gpu").is_some());
        }
        assert_eq!(gpu.open_objects(), [0; 3]);
    }

    #[test]
    fn a_reused_syncpoint_starts_from_its_current_value() {
        let gpu = Arc::new(TrackingGpu::default());
        let mut nv = NvDrv::new().with_gpu(gpu);
        let fd = nv.open("/dev/nvhost-gpu").unwrap();
        let id = nv.channels[&fd].syncpoint_id();
        nv.close(fd);
        // The GPU completes the closed channel's work.
        let _ = nv.syncpoints.increment(id as usize);

        let fd = nv.open("/dev/nvhost-gpu").unwrap();
        assert_eq!(nv.channels[&fd].syncpoint_id(), id);
        assert_eq!(nv.host_syncpt.read_syncpoint_min_value(id), 1);
        assert_eq!(nv.host_syncpt.read_syncpoint_max_value(id), 1);
    }

    #[test]
    fn dropping_a_session_releases_what_it_left_open() {
        let gpu = Arc::new(TrackingGpu::default());
        let host_syncpt = Arc::new(NvHostSyncpt::new());
        let mut nv = NvDrv::new()
            .with_gpu(Arc::clone(&gpu) as Arc<dyn GpuChannelBackend>)
            .with_shared_host_syncpt(Arc::clone(&host_syncpt));
        for path in [
            "/dev/nvhost-gpu",
            "/dev/nvhost-nvdec",
            "/dev/nvhost-vic",
            "/dev/nvhost-as-gpu",
            "/dev/nvhost-ctrl",
            "/dev/nvmap",
        ] {
            assert!(nv.open(path).is_some(), "{path}");
        }
        // A device-scoped module syncpoint, which belongs to no fd.
        let mut data = [0u8; 8];
        assert_eq!(nv.ioctl(1, 0x0002, &mut data), nv_result::SUCCESS);
        assert_eq!(read_u32(&data, 4), 4);
        assert_eq!(gpu.open_objects(), [3, 1, 1]);
        assert!((1..=4).all(|id| host_syncpt.is_syncpoint_allocated(id)));

        drop(nv);
        assert_eq!(gpu.open_objects(), [0; 3]);
        assert!((1..=4).all(|id| !host_syncpt.is_syncpoint_allocated(id)));
    }

    #[test]
    fn submit_gpfifo_ex_uses_cached_direct_submitter_and_invalidates_on_rebind_and_close() {
        use crate::services::gpu_backend::{GpuChannelBackend, GpuChannelSubmitter};
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};

        type SubmitCallLog = Arc<Mutex<Vec<(u32, Vec<u64>)>>>;

        #[derive(Debug)]
        struct RecordingSubmitter {
            tag: u32,
            calls: SubmitCallLog,
        }
        impl GpuChannelSubmitter for RecordingSubmitter {
            fn submit_gpfifo_batch(
                &self,
                _wait_words: Option<&[u32]>,
                entries: &[u64],
                _increment_words: Option<&[u32]>,
            ) {
                self.calls
                    .lock()
                    .unwrap()
                    .push((self.tag, entries.to_vec()));
            }
        }

        #[derive(Debug)]
        struct DirectBackend {
            next_tag: AtomicUsize,
            bound_tag: Mutex<u32>,
            direct_calls: SubmitCallLog,
            fallback_calls: AtomicUsize,
        }
        impl GpuChannelBackend for DirectBackend {
            fn create_channel(&self) -> u64 {
                9
            }
            fn destroy_channel(&self, _: u64) {}
            fn create_address_space(&self) -> u64 {
                1
            }
            fn as_map(&self, _: u64, _: u64, _: u64, _: u64, _: u8) {}
            fn as_unmap(&self, _: u64, _: u64, _: u64) {}
            fn bind_channel(&self, _: u64, _: u64) {
                let tag = u32::try_from(self.next_tag.fetch_add(1, Ordering::Relaxed) + 1).unwrap();
                *self.bound_tag.lock().unwrap() = tag;
            }
            fn channel_submitter(&self, _channel: u64) -> Option<Arc<dyn GpuChannelSubmitter>> {
                let tag = *self.bound_tag.lock().unwrap();
                (tag != 0).then(|| {
                    Arc::new(RecordingSubmitter {
                        tag,
                        calls: Arc::clone(&self.direct_calls),
                    }) as Arc<dyn GpuChannelSubmitter>
                })
            }
            fn push_entries(&self, _: u64, _: &[u64]) {}
            fn push_host_command_buffer(&self, _: u64, _: &[u32]) {}
            fn signal_new_entries(&self) {}
            fn submit_gpfifo_batch(&self, _: u64, _: Option<&[u32]>, _: &[u64], _: Option<&[u32]>) {
                self.fallback_calls.fetch_add(1, Ordering::Relaxed);
            }
            fn interrupt(&self) {}
        }

        let gpu = Arc::new(DirectBackend {
            next_tag: AtomicUsize::new(0),
            bound_tag: Mutex::new(0),
            direct_calls: Arc::new(Mutex::new(Vec::new())),
            fallback_calls: AtomicUsize::new(0),
        });
        let mut nv = NvDrv::new().with_gpu(Arc::clone(&gpu) as Arc<dyn GpuChannelBackend>);
        let as_fd = nv.open("/dev/nvhost-as-gpu").unwrap();
        let ch_fd = nv.open("/dev/nvhost-gpu").unwrap();

        let mut bind = [0u8; 4];
        write_u32(&mut bind, 0, ch_fd);
        assert_eq!(nv.ioctl(as_fd, 0x4101, &mut bind), nv_result::SUCCESS);

        // Two consecutive SubmitGpfifoEx calls: first populates MRU cache, second hits it.
        let entry1 = 0x1122_3344_5566_7788u64.to_le_bytes();
        let entry2 = 0x8877_6655_4433_2211u64.to_le_bytes();
        let mut hdr = [0u8; 24];
        write_u32(&mut hdr, 8, 1);
        assert_eq!(
            nv.ioctl_with_memory(ch_fd, 0xC018_481B, &mut hdr, None, &entry1),
            nv_result::SUCCESS
        );
        assert_eq!(
            nv.ioctl_with_memory(ch_fd, 0xC018_481B, &mut hdr, None, &entry2),
            nv_result::SUCCESS
        );

        // Re-binding channel invalidates the MRU cache and swaps in tag 2.
        assert_eq!(nv.ioctl(as_fd, 0x4101, &mut bind), nv_result::SUCCESS);
        assert_eq!(
            nv.ioctl_with_memory(ch_fd, 0xC018_481B, &mut hdr, None, &entry1),
            nv_result::SUCCESS
        );
        assert_eq!(gpu.fallback_calls.load(Ordering::Relaxed), 0);
        assert_eq!(
            *gpu.direct_calls.lock().unwrap(),
            vec![
                (1, vec![0x1122_3344_5566_7788]),
                (1, vec![0x8877_6655_4433_2211]),
                (2, vec![0x1122_3344_5566_7788]),
            ]
        );

        // Closing the channel invalidates the MRU cache so subsequent ioctls fail.
        nv.close(ch_fd);
        assert_eq!(
            nv.ioctl_with_memory(ch_fd, 0xC018_481B, &mut hdr, None, &entry1),
            nv_result::INVALID_INPUT
        );
    }
}
