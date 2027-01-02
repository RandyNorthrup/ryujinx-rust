// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Switch 2 (`Ounce`) Graphics Supervisor (`GSV`) TIPC services.
//!
//! Acquired by applications through `ISelfController::GetGraphicsSupervisor`
//! (command `2000`), which returns a standalone TIPC [`GsvUserSession`] handle.
//! All `GSV` sessions use TIPC framing (`msg.kind >= 16`, command id
//! `msg.kind - 16`, reply `kind = 0` with leading `u32` result code).
//!
//! Reference: public Nintendo `SwitchBrew` `Switch 2: GSV services` protocol
//! documentation (`UserSession`, `SyncptSession`, `DisplaySession`,
//! `GpuSession`, `KUserWorkerSession`, `INvDrv2User`).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use parking_lot::{Condvar, Mutex, RwLock};
use ryujinx_audio::integration::AudioMemoryManager;
use ryujinx_common::performance_counter::PerformanceCounter;

use crate::services::display::SharedDisplay;
use crate::services::gpu_backend::{DisplayFrameRequest, GpuChannelBackend};
use crate::services::nvdrv::NvDrvService;
use crate::services::syncpoints::{GpuSyncpoints, MAX_SYNCPOINTS, WaiterHandle};
use crate::services::{UNKNOWN_COMMAND, result};
use crate::sf::event::ServiceEvent;
use crate::sf::service::{IpcService, RequestMemory, ServiceContext, ServiceReply};

static VDEC_FMT2_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Returns `true` when an active GSV video decoder session is configured for
/// `output_format == 2` (NVN native block-linear RGBA8).
pub fn is_vdec_fmt2_active() -> bool {
    VDEC_FMT2_ACTIVE.load(Ordering::Acquire)
}

/// Shared factory creating per-session `INvDrvServices` (`nvdrv`) instances
/// backed by the host's shared `nvmap`, `NvHostSyncpt`, and GPU executor.
pub type NvDrvFactory = Arc<dyn Fn() -> Box<dyn IpcService> + Send + Sync>;

/// Shared map from Switch 2 `GsvGpuSession` address-space IDs (`gsv_as_id`) to
/// real `GpuChannelBackend` address-space IDs (`backend_as_id`).
///
/// On Switch 2 (`Ounce`), `nn::nv` routes GPU VA mappings through
/// `GsvKUserWorkerSession` (`NormalMapGpuMemory4K` / `NormalUnmapGpuMemory4K`)
/// rather than `/dev/nvhost-as-gpu` `MapBufferEx`, while `/dev/nvhost-as-gpu`
/// `InitializeEx` receives `as_fd = gsv_as_id` and `BindChannel` attaches
/// `/dev/nvhost-gpu` channels to it. Sharing this registry lets both services
/// operate on the exact same GPU `MemoryManager` page table.
pub type GsvAsRegistry = Arc<Mutex<HashMap<u32, u64>>>;

/// One registered Switch 2 `GsvUserSession::204` (`InitializeSyncptSharedMemory`)
/// client-GSV shared-memory doorbell channel.
struct SyncptShmBinding {
    rw_va: u64,
    ro_va: u64,
    doorbell: ServiceEvent,
    ack: ServiceEvent,
}

/// RAII seqlock guard keeping [`SyncptShmFastTable::sync_gen`] odd during a full SHM sync.
struct SyncGenGuard<'a>(&'a AtomicU64);

impl<'a> SyncGenGuard<'a> {
    fn enter(sync_gen: &'a AtomicU64) -> Self {
        sync_gen.fetch_add(1, Ordering::AcqRel);
        Self(sync_gen)
    }
}

impl Drop for SyncGenGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Release);
    }
}

/// Video codec requested by Switch 2 `GSV` `VideoDecoderSession`
/// (`InitializeVideoDecoderWithTransferMemory` / `InitializeVideoDecoderWithRemoteMemory`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GsvVideoCodec {
    /// H.264 / AVC (`id = 0`).
    H264,
    /// VP9 (`id = 1`).
    Vp9,
    /// H.265 / HEVC (`id = 2`).
    Hevc,
    /// AV1 (`id = 3`).
    Av1,
    /// VP8 (`id = 4`).
    Vp8,
}

impl GsvVideoCodec {
    /// Decode the wire codec identifier from `VDec::200` / `VDec::201` / `VDec::210`.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::H264),
            1 => Some(Self::Vp9),
            2 => Some(Self::Hevc),
            3 => Some(Self::Av1),
            4 => Some(Self::Vp8),
            _ => None,
        }
    }
}

/// Decoded video picture in Switch 2 `GSV` pitch-linear NV12 layout
/// (`User::961` format `0x0a`).
#[derive(Debug, Clone)]
pub struct GsvDecodedFrame {
    /// Visible width in pixels.
    pub width: u32,
    /// Visible height in pixels.
    pub height: u32,
    /// Pitch-linear NV12 bytes (`Y` plane at offset `0` with `align64(width)`
    /// stride, followed by interleaved `UV` plane at `align4096(y_stride * height)`).
    pub nv12: Vec<u8>,
    /// Presentation timestamp in microseconds.
    pub pts_us: u64,
    /// Whether this picture is a keyframe.
    pub is_keyframe: bool,
}

/// Host elementary-stream video decoder plugged into Switch 2 `GSV`
/// `VideoDecoderSession`.
pub trait GsvVideoDecoderBackend: Send {
    /// Decode one compressed elementary-stream packet with microsecond PTS.
    fn decode(&mut self, data: &[u8], pts_us: u64) -> Vec<GsvDecodedFrame>;

    /// Drain all buffered frames at end-of-stream and reset for reuse.
    fn flush(&mut self) -> Vec<GsvDecodedFrame>;

    /// Discard buffered frames and reset decoder state.
    fn reset(&mut self);
}

/// Shared factory creating per-session Switch 2 `GSV` video decoders.
pub type GsvVideoDecoderFactory =
    Arc<dyn Fn(GsvVideoCodec) -> Option<Box<dyn GsvVideoDecoderBackend>> + Send + Sync>;

/// Registered `UserSession::204` SHM bindings alongside deduplicated unique
/// `ro_va` value-table addresses so sessions sharing a page never perform
/// redundant writes or exhaust [`FAST_SYNCPT_SHM_CAP`].
#[derive(Default)]
struct SyncptShmState {
    bindings: Vec<SyncptShmBinding>,
    unique_ro_vas: Vec<u64>,
}

/// Maximum number of unique Switch 2 syncpoint shared-memory value tables
/// served via the lock-free seqlock fast path before falling back to
/// [`GsvBridge::syncpt_shms`].
const FAST_SYNCPT_SHM_CAP: usize = 64;
/// Byte offset of the 64-bit syncpoint counter table inside a Switch 2 SHM `ro_va`.
const SYNCPT_VALUE_TABLE_OFFSET: u64 = 0x40;
/// Byte length of the Switch 2 syncpoint counter table (`MAX_SYNCPOINTS * 8`).
const SYNCPT_VALUE_TABLE_BYTES: usize = MAX_SYNCPOINTS * 8;
/// Sentinel stored in [`SyncptShmFastTable::fast_ro_count`] when more than
/// [`FAST_SYNCPT_SHM_CAP`] unique SHM `ro_va`s are registered or a binding has
/// an invalid VA.
const FAST_SYNCPT_SHM_OVERFLOW: u8 = u8::MAX;

/// Leaf syncpoint SHM publish table shared by [`Arc`] between [`GsvBridge`]
/// and the syncpoint increment observer callback.
///
/// Holds no reference back to [`GsvBridge`] or `syncpoints` (zero reference
/// cycles), eliminates per-increment `Weak::upgrade()` / `Arc::drop` atomics,
/// and serves up to [`FAST_SYNCPT_SHM_CAP`] unique registered SHMs lock-free
/// under the `sync_gen` seqlock (publishing via cached direct host-backing
/// pointers whenever `guest_memory.remap_generation()` matches `fast_remap_gen`).
struct SyncptShmFastTable {
    guest_memory: Arc<dyn AudioMemoryManager>,
    /// Lock-free mirror of up to [`FAST_SYNCPT_SHM_CAP`] unique registered `ro_va` addresses.
    fast_ro_vas: [AtomicU64; FAST_SYNCPT_SHM_CAP],
    /// Cached direct host-backing base pointers for `ro_va + 0x40` (8-byte aligned),
    /// valid when `guest_memory.remap_generation() == fast_remap_gen` (`0` = fallback).
    fast_host_ptrs: [AtomicUsize; FAST_SYNCPT_SHM_CAP],
    /// `AudioMemoryManager::remap_generation()` under which `fast_host_ptrs`
    /// were resolved (`0` = no cached direct pointers active).
    fast_remap_gen: AtomicU64,
    /// Count of active entries in `fast_ro_vas` (`0..=FAST_SYNCPT_SHM_CAP`), or
    /// [`FAST_SYNCPT_SHM_OVERFLOW`] to fall back to `GsvBridge::syncpt_shms`.
    fast_ro_count: AtomicU8,
    /// Seqlock generation: odd while `sync_syncpt_shms` is writing snapshots.
    sync_gen: AtomicU64,
}

impl SyncptShmFastTable {
    const fn new(guest_memory: Arc<dyn AudioMemoryManager>) -> Self {
        Self {
            guest_memory,
            fast_ro_vas: [const { AtomicU64::new(0) }; FAST_SYNCPT_SHM_CAP],
            fast_host_ptrs: [const { AtomicUsize::new(0) }; FAST_SYNCPT_SHM_CAP],
            fast_remap_gen: AtomicU64::new(0),
            fast_ro_count: AtomicU8::new(0),
            sync_gen: AtomicU64::new(0),
        }
    }

    /// Re-resolves direct host-backing base pointers for up to
    /// [`FAST_SYNCPT_SHM_CAP`] unique `ro_va` entries. Caller must hold
    /// `GsvBridge::syncpt_shms` AND hold a [`SyncGenGuard`] (keeping `sync_gen`
    /// odd while `fast_host_ptrs` and `fast_remap_gen` are updated).
    fn refresh_host_ptrs_under_guard(&self, unique_ro_vas: &[u64]) {
        let resolved_gen = self.guest_memory.remap_generation();
        if resolved_gen == 0 {
            self.fast_remap_gen.store(0, Ordering::Release);
            return;
        }
        let n = unique_ro_vas.len().min(FAST_SYNCPT_SHM_CAP);
        let mut consistent = true;
        for (idx, &ro_va) in unique_ro_vas[..n].iter().enumerate() {
            let ptr = ro_va
                .checked_add(SYNCPT_VALUE_TABLE_OFFSET)
                .and_then(|va| {
                    self.guest_memory
                        .resolve_direct_write_ptr(va, SYNCPT_VALUE_TABLE_BYTES)
                })
                .and_then(|(host_ptr, g)| {
                    if g != resolved_gen {
                        consistent = false;
                        None
                    } else if host_ptr != 0 && host_ptr.trailing_zeros() >= 3 {
                        Some(host_ptr)
                    } else {
                        None
                    }
                })
                .unwrap_or(0);
            self.fast_host_ptrs[idx].store(ptr, Ordering::Relaxed);
        }
        if consistent && self.guest_memory.remap_generation() == resolved_gen {
            self.fast_remap_gen.store(resolved_gen, Ordering::Release);
        } else {
            for slot in &self.fast_host_ptrs[..n] {
                slot.store(0, Ordering::Relaxed);
            }
            self.fast_remap_gen.store(0, Ordering::Release);
        }
    }

    /// Lock-free seqlock fast path publishing `value` for syncpoint `id` to up
    /// to [`FAST_SYNCPT_SHM_CAP`] unique registered SHMs.
    ///
    /// Returns `true` when fully handled (including out-of-range `id` or zero
    /// registered SHMs) or `false` when the caller must fall back to the
    /// bridge's locked path (concurrent full SHM sync, concurrent registration,
    /// guest memory remap needing pointer refresh, or `> FAST_SYNCPT_SHM_CAP`
    /// unique SHMs).
    #[inline]
    fn try_publish_fast(&self, id: usize, value: u32) -> bool {
        if id >= MAX_SYNCPOINTS {
            return true;
        }
        let count = self.fast_ro_count.load(Ordering::Acquire);
        if count == 0 {
            return true;
        }
        if count == FAST_SYNCPT_SHM_OVERFLOW {
            return false;
        }
        let gen_before = self.sync_gen.load(Ordering::Acquire);
        if gen_before & 1 != 0 {
            return false;
        }
        let cur_remap_gen = self.guest_memory.remap_generation();
        let use_direct = cur_remap_gen != 0;
        if use_direct && cur_remap_gen != self.fast_remap_gen.load(Ordering::Acquire) {
            return false;
        }
        let n = usize::from(count).min(FAST_SYNCPT_SHM_CAP);
        let val_u64 = u64::from(value);
        let slot_byte_off = id * 8;
        let offset = SYNCPT_VALUE_TABLE_OFFSET + id as u64 * 8;
        if use_direct {
            if n == 1 {
                let host_ptr = self.fast_host_ptrs[0].load(Ordering::Relaxed);
                let direct_ok = host_ptr != 0
                    && host_ptr.trailing_zeros() >= 3
                    && host_ptr
                        .checked_add(slot_byte_off)
                        .is_some_and(|addr| self.guest_memory.write_direct_u64_le(addr, val_u64));
                if !direct_ok {
                    let ro_va = self.fast_ro_vas[0].load(Ordering::Relaxed);
                    if ro_va == 0 {
                        return false;
                    }
                    let bytes = val_u64.to_le_bytes();
                    self.guest_memory.write(ro_va + offset, &bytes);
                }
            } else {
                for (ptr_slot, va_slot) in
                    self.fast_host_ptrs[..n].iter().zip(&self.fast_ro_vas[..n])
                {
                    let host_ptr = ptr_slot.load(Ordering::Relaxed);
                    let direct_ok = host_ptr != 0
                        && host_ptr.trailing_zeros() >= 3
                        && host_ptr.checked_add(slot_byte_off).is_some_and(|addr| {
                            self.guest_memory.write_direct_u64_le(addr, val_u64)
                        });
                    if !direct_ok {
                        let ro_va = va_slot.load(Ordering::Relaxed);
                        if ro_va == 0 {
                            return false;
                        }
                        let bytes = val_u64.to_le_bytes();
                        self.guest_memory.write(ro_va + offset, &bytes);
                    }
                }
            }
            std::sync::atomic::fence(Ordering::Release);
            return self.sync_gen.load(Ordering::Acquire) == gen_before
                && self.guest_memory.remap_generation() == cur_remap_gen;
        }
        let bytes = val_u64.to_le_bytes();
        if n == 1 {
            // `fast_ro_count.load(Acquire)` already synchronizes with the
            // `fast_ro_vas[idx].store(..., Release)` in `register_syncpt_shm`.
            let ro_va = self.fast_ro_vas[0].load(Ordering::Relaxed);
            if ro_va == 0 {
                return false;
            }
            self.guest_memory.write(ro_va + offset, &bytes);
        } else {
            for slot in &self.fast_ro_vas[..n] {
                let ro_va = slot.load(Ordering::Relaxed);
                if ro_va == 0 {
                    return false;
                }
                self.guest_memory.write(ro_va + offset, &bytes);
            }
        }
        std::sync::atomic::fence(Ordering::Release);
        self.sync_gen.load(Ordering::Acquire) == gen_before
    }
}

/// Shared bridge connecting Switch 2 `GSV` sessions to the host GPU backend,
/// hardware syncpoints, live guest address space, and host video decoder.
pub struct GsvBridge {
    as_registry: GsvAsRegistry,
    gpu: Option<Arc<dyn GpuChannelBackend>>,
    syncpoints: Option<Arc<dyn GpuSyncpoints>>,
    video_decoder_factory: Option<GsvVideoDecoderFactory>,
    syncpt_shms: Mutex<SyncptShmState>,
    /// Leaf lock-free syncpoint SHM publish table (shared directly with the
    /// increment observer callback with zero `Weak::upgrade()` overhead).
    fast_table: Arc<SyncptShmFastTable>,
    /// Ensures the syncpoint increment observer is registered at most once so
    /// subsequent SHM registrations never downgrade the syncpoint manager from
    /// its lock-free single-observer fast path (`OBSERVER_FAST`).
    observer_registered: AtomicBool,
}

impl GsvBridge {
    /// Construct a Switch 2 `GSV` bridge backed by the optional live GPU
    /// backend, shared syncpoints, guest-RAM accessor, and video decoder factory.
    #[must_use]
    pub fn new(
        gpu: Option<Arc<dyn GpuChannelBackend>>,
        syncpoints: Option<Arc<dyn GpuSyncpoints>>,
        guest_memory: Arc<dyn AudioMemoryManager>,
        video_decoder_factory: Option<GsvVideoDecoderFactory>,
    ) -> Arc<Self> {
        Arc::new(Self {
            as_registry: Arc::new(Mutex::new(HashMap::new())),
            gpu,
            syncpoints,
            video_decoder_factory,
            syncpt_shms: Mutex::new(SyncptShmState::default()),
            fast_table: Arc::new(SyncptShmFastTable::new(guest_memory)),
            observer_registered: AtomicBool::new(false),
        })
    }

    /// Clone the shared `gsv_as_id -> backend_as_id` registry for `nvdrv`.
    #[must_use]
    pub fn as_registry(&self) -> GsvAsRegistry {
        Arc::clone(&self.as_registry)
    }

    /// Register a `UserSession::204` syncpoint shared-memory pair and attach a
    /// zero-latency guest-signal listener on `doorbell` so `svcSignalEvent`
    /// updates values and acknowledges immediately.
    // `syncpt_shms` lock is intentionally held across the `fast_ro_vas` /
    // `fast_ro_count` / `sync_gen` stores so concurrent registrations publish
    // in lock order.
    #[allow(clippy::significant_drop_tightening)]
    fn register_syncpt_shm(
        self: &Arc<Self>,
        rw_va: u64,
        read_only_va: u64,
        doorbell: ServiceEvent,
        ack: ServiceEvent,
    ) {
        let weak = Arc::downgrade(self);
        doorbell.set_on_guest_signal(Arc::new(move || {
            if let Some(bridge) = weak.upgrade() {
                bridge.sync_syncpt_shms();
            }
        }));
        {
            let mut shms = self.syncpt_shms.lock();
            shms.bindings.push(SyncptShmBinding {
                rw_va,
                ro_va: read_only_va,
                doorbell,
                ack,
            });
            if !shms.unique_ro_vas.contains(&read_only_va) {
                shms.unique_ro_vas.push(read_only_va);
                let unique_count = shms.unique_ro_vas.len();
                let already_overflow = self.fast_table.fast_ro_count.load(Ordering::Relaxed)
                    == FAST_SYNCPT_SHM_OVERFLOW;
                if !already_overflow
                    && unique_count <= FAST_SYNCPT_SHM_CAP
                    && read_only_va != 0
                    && read_only_va != u64::MAX
                {
                    let idx = unique_count - 1;
                    self.fast_table.fast_host_ptrs[idx].store(0, Ordering::Release);
                    self.fast_table.fast_ro_vas[idx].store(read_only_va, Ordering::Release);
                    let count_u8 = u8::try_from(unique_count).unwrap_or(FAST_SYNCPT_SHM_OVERFLOW);
                    self.fast_table
                        .fast_ro_count
                        .store(count_u8, Ordering::Release);
                } else {
                    self.fast_table
                        .fast_ro_count
                        .store(FAST_SYNCPT_SHM_OVERFLOW, Ordering::Release);
                }
            }
            self.fast_table.sync_gen.fetch_add(2, Ordering::Release);
        }
        self.sync_syncpt_shms();
        if let Some(syncpoints) = &self.syncpoints {
            if !self.observer_registered.swap(true, Ordering::AcqRel) {
                let fast_table = Arc::clone(&self.fast_table);
                let weak = Arc::downgrade(self);
                syncpoints.set_increment_observer(Arc::new(move |id, value| {
                    if fast_table.try_publish_fast(id, value) {
                        return;
                    }
                    if let Some(bridge) = weak.upgrade() {
                        bridge.publish_syncpoint_value_slow(id, value);
                    }
                }));
            }
        }
    }

    /// Publish `value` for syncpoint `id` into every registered shared-memory
    /// value table without re-reading the syncpoint counter.
    pub fn publish_syncpoint_value(&self, id: usize, value: u32) {
        if self.fast_table.try_publish_fast(id, value) {
            return;
        }
        self.publish_syncpoint_value_slow(id, value);
    }

    /// Locked fallback for [`Self::publish_syncpoint_value`] when a full SHM
    /// sync or registration raced with the seqlock, a guest memory remap
    /// invalidated cached direct host pointers, or more than
    /// [`FAST_SYNCPT_SHM_CAP`] unique SHMs are registered.
    fn publish_syncpoint_value_slow(&self, id: usize, value: u32) {
        if id >= MAX_SYNCPOINTS {
            return;
        }
        let shms = self.syncpt_shms.lock();
        if shms.unique_ro_vas.is_empty() {
            return;
        }
        let is_overflow =
            self.fast_table.fast_ro_count.load(Ordering::Acquire) == FAST_SYNCPT_SHM_OVERFLOW;
        if !is_overflow {
            let cur_gen = self.fast_table.guest_memory.remap_generation();
            if cur_gen != 0 && cur_gen != self.fast_table.fast_remap_gen.load(Ordering::Acquire) {
                let _sync_guard = SyncGenGuard::enter(&self.fast_table.sync_gen);
                self.fast_table
                    .refresh_host_ptrs_under_guard(&shms.unique_ro_vas);
            }
            // Re-read the latest counter under the lock so concurrent publishes
            // stay monotonic and every binding receives the update.
            let publish_val = self
                .syncpoints
                .as_ref()
                .and_then(|s| s.read(id))
                .unwrap_or(value);
            let bytes = u64::from(publish_val).to_le_bytes();
            let offset = SYNCPT_VALUE_TABLE_OFFSET + id as u64 * 8;
            for &ro_va in &shms.unique_ro_vas {
                self.fast_table.guest_memory.write(ro_va + offset, &bytes);
            }
            return;
        }
        let bytes = u64::from(value).to_le_bytes();
        let offset = SYNCPT_VALUE_TABLE_OFFSET + id as u64 * 8;
        for &ro_va in &shms.unique_ro_vas {
            self.fast_table.guest_memory.write(ro_va + offset, &bytes);
        }
    }

    /// Publish one syncpoint's live counter into every registered shared-memory
    /// value table (the single-counter form of
    /// [`sync_syncpt_shms`](Self::sync_syncpt_shms), without the doorbell work).
    pub fn publish_syncpoint(&self, id: usize) {
        if id >= MAX_SYNCPOINTS {
            return;
        }
        let shms = self.syncpt_shms.lock();
        if shms.unique_ro_vas.is_empty() {
            return;
        }
        // Read under the lock: publishers are then ordered like the values they
        // read, so a table entry never moves backwards.
        let Some(value) = self.syncpoints.as_ref().and_then(|s| s.read(id)) else {
            return;
        };
        let bytes = u64::from(value).to_le_bytes();
        let offset = 0x40 + id as u64 * 8;
        for &ro_va in &shms.unique_ro_vas {
            self.fast_table.guest_memory.write(ro_va + offset, &bytes);
        }
    }

    /// Refresh all Switch 2 syncpoint shared-memory value tables from the live
    /// GPU syncpoint counters and acknowledge any pending doorbell requests.
    ///
    /// # Panics
    ///
    /// Never panics: the fixed 8-byte slices inside `rw_req_bits` and
    /// `ro_ack_bits` always convert to `[u8; 8]`.
    pub fn sync_syncpt_shms(&self) {
        let shms = self.syncpt_shms.lock();
        if shms.bindings.is_empty() {
            return;
        }
        let _sync_guard = SyncGenGuard::enter(&self.fast_table.sync_gen);
        self.fast_table
            .refresh_host_ptrs_under_guard(&shms.unique_ro_vas);
        // Snapshot all hardware syncpoint counters once for all registered SHMs.
        let mut values_bytes = [0u8; MAX_SYNCPOINTS * 8];
        if let Some(ref syncpoints) = self.syncpoints {
            for id in 0..MAX_SYNCPOINTS {
                let val = u64::from(syncpoints.read(id).unwrap_or(0));
                values_bytes[id * 8..(id + 1) * 8].copy_from_slice(&val.to_le_bytes());
            }
        }
        // Publish fresh 64-bit syncpoint counters at `ro_va + 0x40` once per unique table.
        for &ro_va in &shms.unique_ro_vas {
            self.fast_table
                .guest_memory
                .write(ro_va + 0x40, &values_bytes);
        }
        for binding in &shms.bindings {
            let mut rw_req_group = [0u8; 8];
            let mut rw_req_bits = [0u8; 64];
            let mut ro_ack_bits = [0u8; 64];
            self.fast_table
                .guest_memory
                .read(binding.rw_va, &mut rw_req_group);
            self.fast_table
                .guest_memory
                .read(binding.rw_va + 0x40, &mut rw_req_bits);
            self.fast_table
                .guest_memory
                .read(binding.ro_va + 0x1080, &mut ro_ack_bits);

            let doorbell_rung = binding.doorbell.is_signaled();
            let bits_pending = rw_req_bits != ro_ack_bits;
            if doorbell_rung || bits_pending {
                if gsv_trace_enabled() {
                    let mut changed = Vec::new();
                    for g in 0..8usize {
                        let req =
                            u64::from_le_bytes(rw_req_bits[g * 8..(g + 1) * 8].try_into().unwrap());
                        let ack =
                            u64::from_le_bytes(ro_ack_bits[g * 8..(g + 1) * 8].try_into().unwrap());
                        let mut diff = req ^ ack;
                        while diff != 0 {
                            let bit = diff.trailing_zeros() as usize;
                            changed.push(g * 64 + bit);
                            diff &= diff - 1;
                        }
                    }
                    let sp1 = self
                        .syncpoints
                        .as_ref()
                        .and_then(|s| s.read(1))
                        .unwrap_or(0);
                    let sp2 = self
                        .syncpoints
                        .as_ref()
                        .and_then(|s| s.read(2))
                        .unwrap_or(0);
                    eprintln!(
                        "[gsv-syncpt-shm] doorbell={doorbell_rung} changed_slots={changed:?} sp1={sp1} sp2={sp2}"
                    );
                }
                self.fast_table
                    .guest_memory
                    .write(binding.ro_va + 0x1040, &rw_req_group);
                self.fast_table
                    .guest_memory
                    .write(binding.ro_va + 0x1080, &rw_req_bits);
                binding.doorbell.clear();
                binding.ack.signal();
            }
        }
    }
}

fn gsv_trace_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_GSV_TRACE").is_some())
}

fn vdec_trace_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("RYUJINX_VDEC_TRACE").is_some()
            || std::env::var_os("RYUJINX_GSV_TRACE").is_some()
    })
}

fn gsv_trace(session: &str, ctx: &ServiceContext) {
    if !gsv_trace_enabled() {
        return;
    }
    let words: Vec<String> = (0..ctx.input.len().min(128) / 4)
        .map(|i| format!("{:#x}", read_u32(ctx.input, i * 4).unwrap_or(0)))
        .collect();
    eprintln!(
        "[gsv] {session}::{} len={} in=[{}]",
        ctx.command_id,
        ctx.input.len(),
        words.join(", ")
    );
}

/// Decode a Switch 2 GSV syncpoint handle into a hardware syncpoint index.
/// Switch 2 encodes hardware syncpoints in GSV IPC as bitwise-NOT (`!id`),
/// while positive IDs `< MAX_SYNCPOINTS` pass through directly.
const fn decode_gsv_syncpt_id(raw_id: u32) -> Option<usize> {
    if (raw_id as usize) < MAX_SYNCPOINTS {
        Some(raw_id as usize)
    } else if ((!raw_id) as usize) < MAX_SYNCPOINTS {
        Some((!raw_id) as usize)
    } else {
        None
    }
}

/// Compute page-aligned mapping size from `(start, end)` whether `end` is
/// inclusive (`0x...FFF`) or exclusive (`0x...000`).
const fn range_size(start: u64, end: u64) -> u64 {
    if end < start {
        return 0;
    }
    if (end & 0xFFF) == 0xFFF {
        end.wrapping_sub(start).wrapping_add(1)
    } else {
        end.wrapping_sub(start)
    }
}

fn read_u32(input: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        input.get(off..off + 4)?.try_into().ok()?,
    ))
}

fn read_u64(input: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        input.get(off..off + 8)?.try_into().ok()?,
    ))
}

/// Default NVN Tegra 2D `block_height_log2` (`0..=4`, i.e. `1..=16` GOBs) for
/// an image of height `height` when the descriptor omits an explicit block height.
const fn default_nvn_block_height_log2(height: u64) -> u32 {
    if height > 64 {
        4
    } else if height > 32 {
        3
    } else if height > 16 {
        2
    } else if height > 8 {
        1
    } else {
        0
    }
}

/// Compute Switch 2 block-linear native/inter-module image byte size and alignment
/// from the 68-byte GSV `GpuOunceUserImagePreference` / `VideoDecoderImagePreference`
/// descriptor:
/// - `word[1]` (`+4`): usage (`5` = video decoder image pool)
/// - `word[2]` (`+8`): `(width - 1) | ((height - 1) << 16)`
/// - `word[5]` (`+20`): row stride in 64-byte Tegra GOBs (`width_in_gobs`, e.g. `0xf0` for 3840px RGBA8)
/// - `word[6]` (`+24`): `block_height_log2` (`0..=5`, i.e. `1..=32` GOBs = `8..=256` rows per block)
fn calc_native_image_size_align(input: &[u8]) -> (u64, u64) {
    let usage = read_u32(input, 4).unwrap_or(0);
    let dims = read_u32(input, 8).unwrap_or(0);
    let width = u64::from((dims & 0xFFFF) + 1).max(64);
    let height = u64::from(((dims >> 16) & 0xFFFF) + 1).max(64);
    let gob_width = u64::from(read_u32(input, 20).unwrap_or(0));
    let row_bytes = if gob_width > 0 {
        gob_width.saturating_mul(64)
    } else {
        (width.saturating_mul(4) + 63) & !63
    };
    let raw_bh_log2 = read_u32(input, 24).unwrap_or(4);
    let block_height_log2 = if matches!(usage, 1 | 2 | 5) && raw_bh_log2 <= 1 {
        // Switch 2 GSV native surfaces (`usage = 1/2/5`) leave `raw_bh_log2 == 0`
        // and use the standard Tegra block-linear height for their dimensions
        // (`default_nvn_block_height_log2`, e.g. `16` GOBs for 1080p NVDEC output).
        default_nvn_block_height_log2(height)
    } else {
        raw_bh_log2.min(5)
    };
    let block_h = 8u64 << block_height_log2;
    let h_aligned = (height + block_h - 1) & !(block_h - 1);
    let raw = row_bytes.saturating_mul(h_aligned);
    let align = 0x1000u64; // 4 KiB page/GOB alignment (`CalculateInterModuleImageSizeAndAlignment`)
    let size = ((raw + align - 1) & !(align - 1)).max(align);
    (size, align)
}

/// Registered Switch 2 GSV native image backing (`User::423` + `User::429` / `User::911`).
#[derive(Debug, Clone, Copy)]
struct GsvNativeImage {
    cpu_va: u64,
    size: u64,
    width: i32,
    height: i32,
    gob_blocks_in_y: i32,
    color_format: u64,
}

/// One `User::426` (`MapNativeImage`) mapping of a native image.
#[derive(Debug, Clone, Copy)]
struct NativeImageMapping {
    gpu_va: u64,
    size: u64,
    /// The backend address space holding the mapping, `None` if the image has no
    /// backing to map.
    backend_as: Option<u64>,
}

/// A `Display::228`/`229` submission that has not been presented yet.
struct PendingLayerFrame {
    id: u64,
    image_handle: u32,
}

/// The frames of one display layer that the host still reads.
#[derive(Default)]
struct LayerFrames {
    /// Swapchain slot -> its latest submission.
    pending: HashMap<u32, PendingLayerFrame>,
    /// The image presented last (`0` = none), which stays on screen.
    shown: u32,
}

/// [`LayerFrames`] by layer handle. Shared with the presentation callbacks.
type LayerFrameMap = Arc<Mutex<HashMap<u64, LayerFrames>>>;

/// Shared TIPC `GSV` state for one application session.
struct GsvSharedState {
    next_mem_handle: AtomicU32,
    events: Mutex<HashMap<u32, ServiceEvent>>,
    /// `KUser::CreateGpuMemory` handle -> `(cpu_start_va, size)`.
    gpu_mems: Mutex<HashMap<u32, (u64, u64)>>,
    /// `User::423` native memory handle -> `(cpu_va, size)`.
    native_mems: Mutex<HashMap<u32, (u64, u64)>>,
    /// Most recently bound `User::423` native memory handle (paired with the
    /// immediately following `User::429` `CreateNativeImage`).
    last_native_mem: AtomicU32,
    /// `User::429` native image handle -> backing surface descriptor.
    native_images: Mutex<HashMap<u32, GsvNativeImage>>,
    /// Held shared while writing to an image's guest memory, and exclusively to
    /// destroy images. This way `native_images` is not locked during the write,
    /// which would stall `Display::228`/`229`.
    native_image_writes: RwLock<()>,
    /// Image pool base handle -> image count (`User::911` / `1011` / `1211`).
    native_image_pools: Mutex<HashMap<u32, u32>>,
    /// Mapped `(native_image_handle, gsv_as_id)` -> GSV-partition mapping.
    native_image_gpu_vas: Mutex<HashMap<(u32, u32), NativeImageMapping>>,
    /// Unmapped GSV-partition ranges `(gpu_va, size)`, reused for images of the
    /// same size so that remapping does not exhaust the partition.
    free_gsv_gpu_vas: Mutex<Vec<(u64, u64)>>,
    layer_frames: LayerFrameMap,
    /// Bump allocator inside [`GsvGpuSession::GSV_PARTITION_GPU_VA`] for
    /// `User::426` (`MapNativeImage`) GPU VA allocations.
    next_gsv_gpu_va: AtomicU64,
    /// Round-robin allocator for dedicated hardware syncpoints used by
    /// `GsvVideoDecoderSession` output-frame fences (`160..192`).
    next_vdec_syncpt: AtomicU32,
    bridge: Option<Arc<GsvBridge>>,
}

/// Dedicated syncpoint range reserved for Switch 2 `GSV` hardware video
/// decoder completion fences (well above low GPU channel syncpoint IDs).
const VDEC_SYNCPT_BASE: usize = 160;
const VDEC_SYNCPT_COUNT: usize = MAX_SYNCPOINTS - VDEC_SYNCPT_BASE;

impl GsvSharedState {
    fn new(bridge: Option<Arc<GsvBridge>>) -> Arc<Self> {
        Arc::new(Self {
            next_mem_handle: AtomicU32::new(1),
            events: Mutex::new(HashMap::new()),
            gpu_mems: Mutex::new(HashMap::new()),
            native_mems: Mutex::new(HashMap::new()),
            last_native_mem: AtomicU32::new(0),
            native_images: Mutex::new(HashMap::new()),
            native_image_writes: RwLock::new(()),
            native_image_pools: Mutex::new(HashMap::new()),
            native_image_gpu_vas: Mutex::new(HashMap::new()),
            free_gsv_gpu_vas: Mutex::new(Vec::new()),
            layer_frames: LayerFrameMap::default(),
            next_gsv_gpu_va: AtomicU64::new(GsvGpuSession::GSV_PARTITION_GPU_VA),
            next_vdec_syncpt: AtomicU32::new(0),
            bridge,
        })
    }

    fn alloc_gsv_gpu_va(&self, size: u64) -> u64 {
        let span = Self::gsv_gpu_va_span(size);
        let mut free = self.free_gsv_gpu_vas.lock();
        if let Some(idx) = free.iter().position(|&(_, free_span)| free_span == span) {
            return free.swap_remove(idx).0;
        }
        drop(free);
        self.next_gsv_gpu_va.fetch_add(span, Ordering::Relaxed)
    }

    /// Bytes of the GSV partition reserved for a mapping of `size` bytes.
    fn gsv_gpu_va_span(size: u64) -> u64 {
        ((size.max(0x1000) + 0xFFFF) & !0xFFFF).max(0x10000)
    }

    /// Remove the image mappings selected by `unmap(image_handle, mapping)` and
    /// free their GPU VA ranges.
    fn unmap_native_images(&self, unmap: impl Fn(u32, &NativeImageMapping) -> bool) {
        let mut removed = Vec::new();
        self.native_image_gpu_vas
            .lock()
            .retain(|&(handle, _), mapping| {
                let unmapped = unmap(handle, mapping);
                if unmapped {
                    removed.push(*mapping);
                }
                !unmapped
            });
        for mapping in removed {
            if let (Some(gpu), Some(backend_as)) = (
                self.bridge.as_ref().and_then(|b| b.gpu.as_ref()),
                mapping.backend_as,
            ) {
                gpu.as_unmap(backend_as, mapping.gpu_va, mapping.size);
            }
            self.free_gsv_gpu_vas
                .lock()
                .push((mapping.gpu_va, Self::gsv_gpu_va_span(mapping.size)));
        }
    }

    /// Destroy the native images `handles` along with their GPU mappings.
    fn destroy_native_images(&self, handles: &std::ops::Range<u32>) {
        {
            let _writes = self.native_image_writes.write();
            self.native_images
                .lock()
                .retain(|handle, _| !handles.contains(handle));
        }
        self.unmap_native_images(|handle, _| handles.contains(&handle));
    }

    /// Whether a display layer shows image `handle` (or another image of the same
    /// memory), or is about to.
    fn is_on_screen(&self, handle: u32) -> bool {
        let visible: Vec<u32> = self
            .layer_frames
            .lock()
            .values()
            .flat_map(|layer| {
                let pending = layer.pending.values().map(|frame| frame.image_handle);
                pending.chain(std::iter::once(layer.shown))
            })
            .collect();
        let images = self.native_images.lock();
        let backing = |handle: &u32| {
            images
                .get(handle)
                .map(|img| img.cpu_va)
                .filter(|&cpu_va| cpu_va != 0)
        };
        let memory = backing(&handle);
        visible
            .iter()
            .any(|visible| *visible == handle || (memory.is_some() && backing(visible) == memory))
    }

    fn alloc_gpu_mem_handles(&self, count: u32) -> u32 {
        self.next_mem_handle
            .fetch_add(count.max(1), Ordering::Relaxed)
    }

    fn alloc_vdec_syncpt(&self) -> usize {
        let idx = self.next_vdec_syncpt.fetch_add(1, Ordering::Relaxed) as usize;
        VDEC_SYNCPT_BASE + (idx % VDEC_SYNCPT_COUNT)
    }

    fn alloc_gpu_mem_handle(&self) -> u32 {
        self.next_mem_handle.fetch_add(1, Ordering::Relaxed)
    }

    fn get_or_create_event(&self, event_id: u32) -> ServiceEvent {
        self.events.lock().entry(event_id).or_default().clone()
    }

    fn signal_event(&self, event_id: u32) {
        if let Some(ev) = self.events.lock().get(&event_id) {
            ev.signal();
        }
    }
}

/// TIPC `UserSession` vended by `ISelfController::GetGraphicsSupervisor` (cmd `2000`).
pub struct GsvUserSession {
    displays: SharedDisplay,
    nvdrv_factory: Option<NvDrvFactory>,
    bridge: Option<Arc<GsvBridge>>,
    state: Arc<GsvSharedState>,
    pending_objects: Vec<Box<dyn IpcService>>,
    pending_events: Vec<ServiceEvent>,
    pending_move_events: Vec<ServiceEvent>,
}

impl GsvUserSession {
    /// Construct a fresh Switch 2 `GSV` user session bound to the shared display manager.
    #[must_use]
    pub fn new(displays: SharedDisplay) -> Self {
        Self {
            displays,
            nvdrv_factory: None,
            bridge: None,
            state: GsvSharedState::new(None),
            pending_objects: Vec::new(),
            pending_events: Vec::new(),
            pending_move_events: Vec::new(),
        }
    }

    /// Attach the host's shared `nvdrv` session factory so
    /// `CreateNvDrv2UserSessionWith*` (cmds `1401`/`1402`) vends real GPU-backed
    /// `INvDrvServices` sessions.
    #[must_use]
    pub fn with_nvdrv_factory(mut self, factory: NvDrvFactory) -> Self {
        self.nvdrv_factory = Some(factory);
        self
    }

    /// Attach the Switch 2 [`GsvBridge`] connecting GSV GPU VA maps and
    /// syncpoint shared memory to the live GPU backend and guest address space.
    #[must_use]
    pub fn with_bridge(mut self, bridge: Arc<GsvBridge>) -> Self {
        self.state = GsvSharedState::new(Some(Arc::clone(&bridge)));
        self.bridge = Some(bridge);
        self
    }
}

impl IpcService for GsvUserSession {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        self.dispatch_with_memory(ctx, &[], None)
    }

    #[allow(
        clippy::too_many_lines,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation
    )]
    fn dispatch_with_memory(
        &mut self,
        ctx: &ServiceContext,
        _in_objects: &[&dyn IpcService],
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        gsv_trace("User", ctx);
        match ctx.command_id {
            // Core boot & context lifecycle:
            //   1   BootWithTransferMemory(handle<copy>, u64 aruid, u64 tmem_size)
            //   4   BootWithRemoteMemory(handle<copy>, u64 aruid, [u64; 5])
            //   11  SetCurrentProcessHandle(handle<copy>)
            //   12  (reserved)
            //   101 CreateContext()
            //   112 DestroyNativeMemory / 114 CreateNativeMemoryBlock / 120..125 NativeMemory misc
            //   201 CreateSyncptContext()
            //   211 CreateDebugSyncDevice / 212 DestroyDebugSyncDevice / 214..215 DebugSyncCounter
            //   301 CreateDisplayContext() / 303 DestroyDisplayContext() / 312..315 Display image misc
            //   401 CreateGpuContext() / 402 InitializeGpuContext() / 403 DestroyGpuContext()
            //   423..427 / 434 ExistsAddressSpace / 436 / 463 / 466
            //   601 CreateCameraContext() / 602 InitializeCameraContext() / 603 DestroyCameraContext()
            //   901 CreateVideoDecoderContext() / 903 DestroyVideoDecoderContext()
            //   1001 CreateVideoEncoderContext() / 1003 DestroyVideoEncoderContext()
            //   1101 CreateGraphicsFrameContext() / 1102 InitializeGraphicsFrameContext()
            //   1111 SetGraphicsFrameLengthMode / 1112 SetGraphicsFrameRestartMode / 1113 SetGraphicsFrameGpuTimesliceMode
            //   1201 CreateChatContext / 1202 InitializeChatContext / 1203 DestroyChatContext
            //   1301 CreateAdrawContext / 1302 InitializeAdrawContext
            //   1501 CreateInterModuleImageContext / 1502 InitializeInterModuleImageContext
            1
            | 4
            | 11
            | 12
            | 101
            | 112
            | 120
            | 122..=125
            | 201
            | 211
            | 212
            | 214
            | 215
            | 301
            | 303
            | 312
            | 314
            | 315
            | 401..=403
            | 434
            | 436
            | 463
            | 466
            | 601
            | 603
            | 901
            | 903
            | 921
            | 922
            | 1001
            | 1003
            | 1101
            | 1102
            | 1111..=1113
            | 1201
            | 1203
            | 1301
            | 1302
            | 1501
            | 1502 => ServiceReply::ok(vec![]),
            // 427 UnmapNativeImage(u32 image_handle, u32 as_id, u64 gpu_va, u64 size).
            427 => {
                if vdec_trace_enabled() {
                    let in_w: Vec<String> = (0..ctx.input.len().min(32) / 4)
                        .map(|i| format!("{:#x}", read_u32(ctx.input, i * 4).unwrap_or(0)))
                        .collect();
                    eprintln!("[gsv-vdec] UnmapNativeImage(427) in=[{}]", in_w.join(","));
                }
                // Look for the GPU VA instead of trusting one offset: 426 takes its
                // `as_id` at +8, not at +4, and a mapped VA is unique anyway.
                let image_handle = read_u32(ctx.input, 0).unwrap_or(0);
                self.state.unmap_native_images(|handle, mapping| {
                    handle == image_handle
                        && (4..ctx.input.len())
                            .step_by(4)
                            .any(|offset| read_u64(ctx.input, offset) == Some(mapping.gpu_va))
                });
                ServiceReply::ok(vec![])
            }
            // 430 DestroyNativeImage(u32 image_handle).
            430 => {
                if let Some(handle) = read_u32(ctx.input, 0) {
                    self.state
                        .destroy_native_images(&(handle..handle.saturating_add(1)));
                }
                ServiceReply::ok(vec![])
            }
            // 912 FinalizeDecoderImagePool / 1012 FinalizeEncoderImagePool /
            // 1212 Chat::DestroyImagePool(u32 base_handle).
            912 | 1012 | 1212 => {
                let base = read_u32(ctx.input, 0).unwrap_or(0);
                let count = self.state.native_image_pools.lock().remove(&base);
                if let Some(count) = count {
                    self.state
                        .destroy_native_images(&(base..base.saturating_add(count)));
                }
                ServiceReply::ok(vec![])
            }
            // 114 BindNativeMemoryCpuAddress(u32 native_mem, u64 cpu_va, u64 size, ...).
            114 => {
                if let (Some(native_mem), Some(cpu_va), Some(size)) = (
                    read_u32(ctx.input, 0),
                    read_u64(ctx.input, 4),
                    read_u64(ctx.input, 12),
                ) {
                    if cpu_va != 0 && size != 0 {
                        self.state
                            .native_mems
                            .lock()
                            .insert(native_mem, (cpu_va, size));
                        self.state
                            .last_native_mem
                            .store(native_mem, Ordering::Relaxed);
                    }
                }
                ServiceReply::ok(vec![])
            }
            // 602 InitializeCameraContext(u64) -> handle<move> GsvCameraSession.
            602 => {
                self.pending_objects.push(Box::new(GsvCameraSession::new()));
                ServiceReply::ok(vec![])
            }
            // 423 BindNativeMemoryToGpuMemory(u32 native_mem, u64 gpu_va, u64 size, u32 kuser_mem, u64 offset, ...).
            423 => {
                if let (Some(native_mem), Some(size), Some(kuser_mem), Some(offset)) = (
                    read_u32(ctx.input, 0),
                    read_u64(ctx.input, 12),
                    read_u32(ctx.input, 20),
                    read_u64(ctx.input, 24),
                ) {
                    let gpu_mem = self.state.gpu_mems.lock().get(&kuser_mem).copied();
                    if let Some((cpu_base, _)) = gpu_mem {
                        let cpu_va = cpu_base.wrapping_add(offset);
                        self.state
                            .native_mems
                            .lock()
                            .insert(native_mem, (cpu_va, size));
                        self.state
                            .last_native_mem
                            .store(native_mem, Ordering::Relaxed);
                    }
                }
                ServiceReply::ok(vec![])
            }
            // 1121 CreateGraphicsFrameSession() -> handle<move> GsvGraphicsFrameSession.
            1121 => {
                self.pending_objects.push(Box::new(GsvGraphicsFrameSession));
                ServiceReply::ok(vec![])
            }
            // 429 CreateNativeImage(ImageDesc[68], u32 native_mem_handle) -> u32 image_handle.
            429 => {
                let handle = self.state.alloc_gpu_mem_handle();
                let dims = read_u32(ctx.input, 8).unwrap_or(0);
                let width = ((dims & 0xFFFF) + 1) as i32;
                let height = (((dims >> 16) & 0xFFFF) + 1) as i32;
                let usage = read_u32(ctx.input, 4).unwrap_or(0);
                let raw_bh_log2 = read_u32(ctx.input, 24).unwrap_or(4);
                let block_height_log2 = if matches!(usage, 1 | 2 | 5) && raw_bh_log2 <= 1 {
                    default_nvn_block_height_log2(u64::from(height.max(1) as u32))
                } else {
                    raw_bh_log2.min(5)
                };
                let gob_blocks_in_y = 1i32 << block_height_log2;
                // GSV image format at word[4] (`off=16`): `7` = RGBA8_SRGB, matching
                // `map_display_color_format`'s `A8B8G8R8_SRGB` constant.
                let color_format = match read_u32(ctx.input, 16).unwrap_or(0) {
                    7 => (0x2u64 << 32) | (0x053 << 16) | (0x21 << 8) | 32,
                    _ => 1,
                };
                let explicit_mem = read_u32(ctx.input, 68).unwrap_or(0);
                let mem_handle = if explicit_mem != 0 {
                    explicit_mem
                } else {
                    self.state.last_native_mem.load(Ordering::Relaxed)
                };
                let (calc_size, _) = calc_native_image_size_align(ctx.input);
                let native_mem = self.state.native_mems.lock().get(&mem_handle).copied();
                if let Some((cpu_va, mem_size)) = native_mem {
                    self.state.native_images.lock().insert(
                        handle,
                        GsvNativeImage {
                            cpu_va,
                            size: mem_size.max(calc_size),
                            width,
                            height,
                            gob_blocks_in_y,
                            color_format,
                        },
                    );
                } else {
                    self.state.native_images.lock().insert(
                        handle,
                        GsvNativeImage {
                            cpu_va: 0,
                            size: calc_size,
                            width,
                            height,
                            gob_blocks_in_y,
                            color_format,
                        },
                    );
                }
                if vdec_trace_enabled() {
                    eprintln!(
                        "[gsv-vdec] CreateNativeImage(429) handle={handle:#x} {width}x{height} usage={usage} fmt={} raw_bh={raw_bh_log2} bh={gob_blocks_in_y} mem={mem_handle:#x} size={calc_size:#x}",
                        read_u32(ctx.input, 16).unwrap_or(0)
                    );
                }
                ServiceReply::ok(handle.to_le_bytes().to_vec())
            }
            // 1202 InitializeChatContext() -> GsvChatSession.
            1202 => {
                self.pending_objects.push(Box::new(GsvChatSession::new()));
                ServiceReply::ok(vec![])
            }
            // 615 CreateCameraImage / 911 InitializeDecoderImagePool /
            // 1011 InitializeEncoderImagePool / 1211 Chat::CreateImagePool -> u32 base handle.
            // `nn::gs::sdk::CalculateNativeImageHandle(pool, index)` returns `pool + index`,
            // so reserve `count` (`word[16]`) contiguous handles and register each slice.
            615 | 911 | 1011 | 1211 => {
                let count = read_u32(ctx.input, 64).unwrap_or(1).clamp(1, 64);
                let base_handle = self.state.alloc_gpu_mem_handles(count);
                self.state
                    .native_image_pools
                    .lock()
                    .insert(base_handle, count);
                if ctx.input.len() >= 68 {
                    let dims = read_u32(ctx.input, 8).unwrap_or(0);
                    let width = ((dims & 0xFFFF) + 1) as i32;
                    let height = (((dims >> 16) & 0xFFFF) + 1) as i32;
                    let (calc_size, _) = calc_native_image_size_align(ctx.input);
                    let explicit_mem = read_u32(ctx.input, 68).unwrap_or(0);
                    let mem_handle = if explicit_mem != 0 {
                        explicit_mem
                    } else {
                        self.state.last_native_mem.load(Ordering::Relaxed)
                    };
                    let (cpu_va, mem_size) = self
                        .state
                        .native_mems
                        .lock()
                        .get(&mem_handle)
                        .copied()
                        .unwrap_or_else(|| (0, calc_size.saturating_mul(u64::from(count))));
                    let per_img_size = if count == 1 {
                        mem_size.max(calc_size)
                    } else {
                        calc_size
                    };
                    let stride = if cpu_va != 0
                        && count > 1
                        && mem_size >= per_img_size.saturating_mul(u64::from(count))
                    {
                        per_img_size
                    } else {
                        0
                    };
                    let mut images = self.state.native_images.lock();
                    for i in 0..count {
                        let slice_cpu_va = if cpu_va != 0 {
                            cpu_va.wrapping_add(stride.saturating_mul(u64::from(i)))
                        } else {
                            0
                        };
                        let usage = read_u32(ctx.input, 4).unwrap_or(0);
                        let raw_bh_log2 = read_u32(ctx.input, 24).unwrap_or(4);
                        let bh_log2 = if matches!(usage, 1 | 2 | 5) && raw_bh_log2 <= 1 {
                            default_nvn_block_height_log2(u64::from(height.max(1) as u32))
                        } else {
                            raw_bh_log2.min(5)
                        };
                        images.insert(
                            base_handle + i,
                            GsvNativeImage {
                                cpu_va: slice_cpu_va,
                                size: per_img_size,
                                width,
                                height,
                                gob_blocks_in_y: 1i32 << bh_log2,
                                color_format: 1,
                            },
                        );
                    }
                    drop(images);
                    if vdec_trace_enabled() {
                        let w_words: Vec<String> = (0..18)
                            .map(|i| format!("{:#x}", read_u32(ctx.input, i * 4).unwrap_or(0)))
                            .collect();
                        eprintln!(
                            "[gsv-vdec] InitImagePool({}) base={base_handle:#x} count={count} {width}x{height} cpu_va={cpu_va:#x} per_img={per_img_size:#x} stride={stride:#x} words=[{}]",
                            ctx.command_id,
                            w_words.join(",")
                        );
                    }
                }
                ServiceReply::ok(base_handle.to_le_bytes().to_vec())
            }
            // 1291 Chat::CalculateRequiredBufferMemory -> (u64 size, u64 align).
            1291 => {
                let mut out = Vec::with_capacity(16);
                out.extend_from_slice(&(4u64 * 1024 * 1024).to_le_bytes());
                out.extend_from_slice(&(64u64 * 1024).to_le_bytes());
                ServiceReply::ok(out)
            }
            // 111 CreateNativeMemory -> u32 handle.
            // 311 / 321 Display image creation -> u32 handle.
            // 437 CreateNativeMemoryWithGpukMemHandle / 464 / 467 -> u32 handle.
            111 | 311 | 321 | 437 | 464 | 467 => {
                let handle = self.state.alloc_gpu_mem_handle();
                ServiceReply::ok(handle.to_le_bytes().to_vec())
            }
            // 115 BootNativeMemoryManagement(u64) -> u64 handle/cookie.
            115 => ServiceReply::ok(1u64.to_le_bytes().to_vec()),
            // 126 (SDK 22+ boot query): returns u32 flag (0 = standard path, 1 triggers cmd 120).
            126 => ServiceReply::ok(0u32.to_le_bytes().to_vec()),
            // 187 QueryNativeMemoryNvsNvRmMemIdForDebug -> 12 bytes.
            // 213 CreateDebugSyncCounter -> (u32 id, u64 value) = 12 bytes.
            187 | 213 => {
                let mut out = vec![0u8; 12];
                if ctx.command_id == 213 {
                    out[0..4].copy_from_slice(&self.state.alloc_gpu_mem_handle().to_le_bytes());
                }
                ServiceReply::ok(out)
            }
            // 361 / 961 / 1061 Display/VDec/VEnc query -> 32 u32s (128 bytes).
            // SDK `CopyPlaneData` (`0x478c80`) inspects `out[0x00]` as the pixel layout
            // (`0x0a` = pitch-linear NV12, `0x0d` = block-linear NV12, `0x14`/`0x15` = P010),
            // reading `y_offset@0x08 (u32)`, `y_stride@0x10 (u64)`, `uv_offset@0x18 (u32)`,
            // and `uv_stride@0x20 (u64)`.
            361 | 961 | 1061 => {
                let handle = read_u32(ctx.input, 0).unwrap_or(0);
                let (w, h) = self
                    .state
                    .native_images
                    .lock()
                    .get(&handle)
                    .copied()
                    .map_or((1920u64, 1080u64), |img| {
                        (
                            u64::from(img.width.max(1) as u32),
                            u64::from(img.height.max(1) as u32),
                        )
                    });
                let y_stride = (w + 63) & !63;
                let uv_offset = ((y_stride.saturating_mul(h) + 0xfff) & !0xfff) as u32;
                if vdec_trace_enabled() {
                    static Q961_COUNT: AtomicU32 = AtomicU32::new(0);
                    let va = self
                        .state
                        .native_images
                        .lock()
                        .get(&handle)
                        .map_or(0, |img| img.cpu_va);
                    let n = Q961_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 10 || n % 60 == 0 {
                        eprintln!(
                            "[gsv-vdec] QueryLayout({}) #{n} handle={handle:#x} va={va:#x} {w}x{h} stride={y_stride} uv_off={uv_offset:#x}",
                            ctx.command_id
                        );
                    }
                }
                let mut out = vec![0u8; 128];
                out[0x00] = 0x0a; // Pitch-linear NV12
                out[0x08..0x0c].copy_from_slice(&0u32.to_le_bytes());
                out[0x10..0x18].copy_from_slice(&y_stride.to_le_bytes());
                out[0x18..0x1c].copy_from_slice(&uv_offset.to_le_bytes());
                out[0x20..0x28].copy_from_slice(&y_stride.to_le_bytes());
                ServiceReply::ok(out)
            }
            // 391 CalculateRequiredBufferMemory -> (u64 size, u64 align).
            391 => {
                let mut out = Vec::with_capacity(16);
                out.extend_from_slice(&(16u64 * 1024 * 1024).to_le_bytes());
                out.extend_from_slice(&(64u64 * 1024).to_le_bytes());
                ServiceReply::ok(out)
            }
            // 426 MapNativeImage / 428 QueryNativeImage(u32 image_handle, ...) -> ImageInfo (0x94 = 148 bytes).
            // Reply layout verified from `nn::gpu::sdk::{QueryNativeImage,MapNativeImage}` and
            // `nvnTextureInitializeFromNativeImage`:
            //   +0x00 (u64): mapped GPU VA inside `GSV_PARTITION_GPU_VA` (required non-zero by `MapNativeImage`)
            //   +0x08 (u64): backing CPU VA / base offset (`QueryNativeImage` aligns `offset..offset+size`)
            //   +0x10 (u8):  descriptor version/valid (`1`)
            //   +0x18 (u32): `(width - 1) | ((height - 1) << 16)`
            //   +0x30 (u8):  plane count (`1`)
            //   +0x34 (u32): pixel format family (`1` = RGB/RGBA, `2` = YUV)
            //   +0x38 (u32): plane 0 byte offset (`0`)
            //   +0x3c (u32): plane 0 byte size (`!= 0`)
            426 | 428 => {
                let handle = read_u32(ctx.input, 0).unwrap_or(0);
                let img = self
                    .state
                    .native_images
                    .lock()
                    .get(&handle)
                    .copied()
                    .unwrap_or(GsvNativeImage {
                        cpu_va: 0,
                        size: 0x30_0000,
                        width: 1280,
                        height: 720,
                        gob_blocks_in_y: 16,
                        color_format: 1,
                    });
                let size = ((img.size.max(0x1000) + 0xFFF) & !0xFFF).min(u64::from(u32::MAX));
                let gpu_va = if ctx.command_id == 426 {
                    let as_id = read_u32(ctx.input, 8).unwrap_or(0);
                    let mut map_cache = self.state.native_image_gpu_vas.lock();
                    map_cache
                        .entry((handle, as_id))
                        .or_insert_with(|| {
                            let gpu_va = self.state.alloc_gsv_gpu_va(size);
                            let mut mapping = NativeImageMapping {
                                gpu_va,
                                size,
                                backend_as: None,
                            };
                            if img.cpu_va != 0 {
                                if let Some(ref bridge) = self.state.bridge {
                                    let backend_as = bridge.as_registry.lock().get(&as_id).copied();
                                    if let (Some(gpu), Some(backend_as)) = (&bridge.gpu, backend_as)
                                    {
                                        gpu.as_map(backend_as, img.cpu_va, gpu_va, size, 0);
                                        mapping.backend_as = Some(backend_as);
                                    }
                                }
                            }
                            mapping
                        })
                        .gpu_va
                } else {
                    0u64
                };
                let w_m1 = (img.width.max(1) as u32 - 1) & 0xFFFF;
                let h_m1 = (img.height.max(1) as u32 - 1) & 0xFFFF;
                let dims = w_m1 | (h_m1 << 16);
                let mut out = vec![0u8; 148];
                out[0x00..0x08].copy_from_slice(&gpu_va.to_le_bytes());
                out[0x08..0x10].copy_from_slice(&img.cpu_va.to_le_bytes());
                out[0x10] = 1;
                out[0x18..0x1c].copy_from_slice(&dims.to_le_bytes());
                out[0x30] = 1;
                out[0x34..0x38].copy_from_slice(&1u32.to_le_bytes());
                out[0x3c..0x40].copy_from_slice(&(size as u32).to_le_bytes());
                if vdec_trace_enabled() {
                    let in_w: Vec<String> = (0..ctx.input.len().min(32) / 4)
                        .map(|i| format!("{:#x}", read_u32(ctx.input, i * 4).unwrap_or(0)))
                        .collect();
                    eprintln!(
                        "[gsv-vdec] Map/QueryNativeImage({}) handle={handle:#x} gpu_va={gpu_va:#x} cpu_va={:#x} {}x{} sz={size:#x} bh={} in=[{}]",
                        ctx.command_id,
                        img.cpu_va,
                        img.width,
                        img.height,
                        img.gob_blocks_in_y,
                        in_w.join(",")
                    );
                }
                ServiceReply::ok(out)
            }
            // 435 CalculateNativeImageSize(ImageDesc) -> u64 size.
            435 => {
                let (size, _align) = calc_native_image_size_align(ctx.input);
                ServiceReply::ok(size.to_le_bytes().to_vec())
            }
            // 462 -> 20 bytes.
            462 => ServiceReply::ok(vec![0u8; 20]),
            // 691 Camera / 991 VideoDecoder / 1091 VideoEncoder / 1510 InterModuleImage
            // CalculateImageSizeAndAlignment(ImageDesc[68]) -> (u64 size, u64 align).
            691 | 991 | 1091 | 1510 => {
                let (size, align) = calc_native_image_size_align(ctx.input);
                let mut out = Vec::with_capacity(16);
                out.extend_from_slice(&size.to_le_bytes());
                out.extend_from_slice(&align.to_le_bytes());
                ServiceReply::ok(out)
            }
            // 27 QueryApplicationGpuTimeSpan(u64 begin_ns, u64 end_ns) -> u64 span_ns.
            27 => {
                let begin = read_u64(ctx.input, 0).unwrap_or(0);
                let end = read_u64(ctx.input, 8).unwrap_or(0);
                let span = end.saturating_sub(begin);
                ServiceReply::ok(span.to_le_bytes().to_vec())
            }
            // 202 InitializeSyncptContext() -> SyncptSession.
            202 => {
                self.pending_objects
                    .push(Box::new(GsvSyncptSession::new(self.bridge.clone())));
                ServiceReply::ok(vec![])
            }
            // 204 InitializeSyncptSharedMemory(2 tmem copy handles: [rw_tmem, ro_tmem], ...)
            //     -> (move_handle[0] = doorbell writable event, move_handle[1] = ack readable event).
            // Populates the 32-byte header in the RO TransferMemory and binds the live
            // doorbell listener so guest `svcSignalEvent(doorbell)` refreshes values and acks.
            204 => {
                let mut reply = ServiceReply::ok(vec![]);
                let doorbell = ServiceEvent::new();
                let ack = ServiceEvent::new();
                if let Some(mem) = memory {
                    let rw_region = ctx.request.copy_handles.first().and_then(|&h| {
                        mem.resolve_transfer_memory(i32::from_ne_bytes(h.to_ne_bytes()))
                    });
                    let read_only_region = ctx.request.copy_handles.get(1).and_then(|&h| {
                        mem.resolve_transfer_memory(i32::from_ne_bytes(h.to_ne_bytes()))
                    });
                    if let Some((ro_va, ro_size)) = read_only_region {
                        if ro_size >= 0x1100 {
                            let mut hdr = Vec::with_capacity(32);
                            // +0x00: version = 1 (required)
                            hdr.extend_from_slice(&1u32.to_le_bytes());
                            // +0x04: base syncpt id = 0
                            hdr.extend_from_slice(&0u32.to_le_bytes());
                            // +0x08: max syncpt index = 511 (((511 + 64) >> 6) - 1 = 7 < 64)
                            hdr.extend_from_slice(&511u32.to_le_bytes());
                            // +0x0C: RO values array offset (`[u64; 512]` at `ro_va + 0x40..0x1040`)
                            hdr.extend_from_slice(&0x40u32.to_le_bytes());
                            // +0x10: RW request group bitmask offset (`u64` at `rw_va + 0x00`)
                            hdr.extend_from_slice(&0x00u32.to_le_bytes());
                            // +0x14: RO ack group bitmask offset (`u64` at `ro_va + 0x1040`)
                            hdr.extend_from_slice(&0x1040u32.to_le_bytes());
                            // +0x18: RW request per-slot bitmask offset (`[u64; 8]` at `rw_va + 0x40`)
                            hdr.extend_from_slice(&0x40u32.to_le_bytes());
                            // +0x1C: RO ack per-slot bitmask offset (`[u64; 8]` at `ro_va + 0x1080`)
                            hdr.extend_from_slice(&0x1080u32.to_le_bytes());
                            reply.guest_writes.push((ro_va, hdr));
                        }
                        if let (Some((rw_va, rw_size)), Some(bridge)) = (rw_region, &self.bridge) {
                            if rw_size >= 0x80 && ro_size >= 0x1100 {
                                if gsv_trace_enabled() {
                                    eprintln!(
                                        "[gsv-syncpt-shm] registered rw={rw_va:#x}({rw_size:#x}) ro={ro_va:#x}({ro_size:#x})"
                                    );
                                }
                                bridge.register_syncpt_shm(
                                    rw_va,
                                    ro_va,
                                    doorbell.clone(),
                                    ack.clone(),
                                );
                            }
                        }
                    }
                }
                self.pending_move_events.push(doorbell);
                self.pending_move_events.push(ack);
                reply
            }
            // 305 InitializeDisplayContext(u64 version) -> DisplaySession.
            305 => {
                self.pending_objects.push(Box::new(GsvDisplaySession::new(
                    self.displays.clone(),
                    Arc::clone(&self.state),
                )));
                ServiceReply::ok(vec![])
            }
            // 496 CreateGpuSessionWithTransferMemory / 497 CreateGpuSessionWithRemoteMemory -> GpuSession.
            496 | 497 => {
                self.pending_objects
                    .push(Box::new(GsvGpuSession::new(Arc::clone(&self.state))));
                ServiceReply::ok(vec![])
            }
            // 498 TryQueryDonatedTransferMemoryUsage() -> (u64 total, u64 used, u64 max).
            498 | 1411 => {
                let mut out = Vec::with_capacity(24);
                out.extend_from_slice(&(8u64 * 1024 * 1024).to_le_bytes());
                out.extend_from_slice(&0u64.to_le_bytes());
                out.extend_from_slice(&0u64.to_le_bytes());
                ServiceReply::ok(out)
            }
            // 902 / 904 / 905 / 906 InitializeVideoDecoderContext* -> VideoDecoderCreatorSession.
            902 | 904 | 905 | 906 => {
                self.pending_objects
                    .push(Box::new(GsvVideoDecoderCreatorSession::new(Arc::clone(
                        &self.state,
                    ))));
                ServiceReply::ok(vec![])
            }
            // 1002 / 1004 InitializeVideoEncoderContext* -> VideoEncoderCreatorSession.
            1002 | 1004 => {
                self.pending_objects
                    .push(Box::new(GsvVideoEncoderCreatorSession::new(Arc::clone(
                        &self.state,
                    ))));
                ServiceReply::ok(vec![])
            }
            // 1401 CreateNvDrv2UserSessionWithTransferMemory / 1402 CreateNvDrv2UserSessionWithRemoteMemory -> INvDrv2User (CMIF INvDrvServices).
            1401 | 1402 => {
                let svc: Box<dyn IpcService> = self.nvdrv_factory.as_ref().map_or_else(
                    || Box::new(NvDrvService::new()) as Box<dyn IpcService>,
                    |f| f(),
                );
                self.pending_objects.push(svc);
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending_objects)
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }

    fn take_pending_move_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_move_events)
    }
}

/// TIPC `GraphicsFrameSession` vended by `GsvUserSession::1121`.
///
/// Exposes TIPC `Ping` (cmd `0`, echoes `u64` tick) and
/// `QueryApplicationGpuTimeSpan` (cmd `11`, returns `end - begin` ns).
pub struct GsvGraphicsFrameSession;

impl IpcService for GsvGraphicsFrameSession {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        gsv_trace("GraphicsFrame", ctx);
        match ctx.command_id {
            // 0 Ping(u64 tick) -> u64 tick.
            0 => {
                let tick = read_u64(ctx.input, 0).unwrap_or(0);
                ServiceReply::ok(tick.to_le_bytes().to_vec())
            }
            // 11 QueryApplicationGpuTimeSpan(u64 begin_ns, u64 end_ns) -> u64 span_ns.
            11 => {
                let begin = read_u64(ctx.input, 0).unwrap_or(0);
                let end = read_u64(ctx.input, 8).unwrap_or(0);
                ServiceReply::ok(end.saturating_sub(begin).to_le_bytes().to_vec())
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// Consecutive cancelled/timed-out waits on the same `(syncpt_id, threshold)`
/// before [`GsvSyncptSession`] parks the calling thread off-core until the GPU
/// actually crosses `threshold` (mirrors Switch 1 `nvdrv` `NvHostEvent` failing
/// fallback). Prevents `nvnSyncWait` from hitting `TIMEOUT_EXPIRED` during cold
/// shader-compile bursts and overwriting live in-flight GPU ring buffers.
const SYNCPT_FAILING_THRESHOLD: u32 = 2;

/// Safety cap (2 s) on an off-core failing-fence wait so a genuinely broken
/// or abandoned guest fence never stalls a cutscene/transition for 30 s while
/// still allowing brief cold shader compiles to finish cleanly.
const SYNCPT_FAILING_WAIT_CAP_NS: u64 = 2_000_000_000;

/// Active syncpoint callback registration for one `GsvSyncptSession` wait slot.
struct SyncptWaiterSlot {
    id: usize,
    thresh: u32,
    handle: WaiterHandle,
    fired: Arc<AtomicBool>,
}

/// TIPC `SyncptSession` vended by `GsvUserSession::InitializeSyncptContext` (cmd `202`).
pub struct GsvSyncptSession {
    bridge: Option<Arc<GsvBridge>>,
    events: HashMap<u32, ServiceEvent>,
    waiters: HashMap<u32, SyncptWaiterSlot>,
    /// Tracks consecutive unfired cancellations per `(syncpt_id, threshold)`
    /// across re-arms (even if the guest rotates wait slots).
    failing: HashMap<(usize, u32), u32>,
    pending_move_events: Vec<ServiceEvent>,
}

impl GsvSyncptSession {
    fn new(bridge: Option<Arc<GsvBridge>>) -> Self {
        Self {
            bridge,
            events: HashMap::new(),
            waiters: HashMap::new(),
            failing: HashMap::new(),
            pending_move_events: Vec::new(),
        }
    }

    fn prune_completed_failing(&mut self, id: usize, completed_thresh: u32) {
        self.failing.retain(|&(fid, ft), _| {
            fid != id || i32::from_ne_bytes(ft.wrapping_sub(completed_thresh).to_ne_bytes()) > 0
        });
    }

    fn cancel_slot_waiter(&mut self, slot: u32) {
        if let Some(entry) = self.waiters.remove(&slot) {
            if let Some(syncpoints) = self.bridge.as_ref().and_then(|b| b.syncpoints.as_ref()) {
                syncpoints.unregister_callback(entry.id, entry.handle);
            }
            if entry.fired.load(Ordering::Acquire) {
                self.prune_completed_failing(entry.id, entry.thresh);
            } else {
                let count = self.failing.entry((entry.id, entry.thresh)).or_insert(0);
                *count = count.saturating_add(1);
            }
        }
    }
}

impl IpcService for GsvSyncptSession {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        gsv_trace("Syncpt", ctx);
        match ctx.command_id {
            // 0 Ping(u64 tick) -> u64 tick.
            0 => {
                let tick = read_u64(ctx.input, 0).unwrap_or(0);
                ServiceReply::ok(tick.to_le_bytes().to_vec())
            }
            // 1 GetMaxWaitEventCount() -> u32 (< 0x400).
            1 => ServiceReply::ok(64u32.to_le_bytes().to_vec()),
            // 21 SetWaitEventCount(u32 count) -> ok.
            21 => ServiceReply::ok(vec![]),
            // 22 CreateWaitEvent(u32 slot) -> handle<move> Event.
            22 => {
                let slot = read_u32(ctx.input, 0).unwrap_or(0);
                let ev = self
                    .events
                    .entry(slot)
                    .or_insert_with(|| {
                        let ev = ServiceEvent::new();
                        // Unarmed wait slots begin signaled: the SDK's SyncptWaiter starts
                        // in an idle/expired state and skips Syncpt::201 for all-zero (already
                        // expired) fences, expecting Wait/TryWait/Destroy on the slot event to
                        // succeed immediately. Syncpt::201 clears the event before arming a
                        // real syncpoint threshold wait.
                        ev.signal();
                        ev
                    })
                    .clone();
                self.pending_move_events.push(ev);
                ServiceReply::ok(vec![])
            }
            // 103 QueryWaitStatus(u32 raw_id) -> (u64 value, u32 valid_flag) = 12 bytes.
            103 => {
                let raw_id = read_u32(ctx.input, 0).unwrap_or(0);
                let sp_id = decode_gsv_syncpt_id(raw_id);
                let val = sp_id
                    .and_then(|id| {
                        self.bridge
                            .as_ref()?
                            .syncpoints
                            .as_ref()?
                            .read(id)
                            .map(u64::from)
                    })
                    .unwrap_or(0);
                if vdec_trace_enabled() && sp_id == Some(3) {
                    static SP3_Q: AtomicU32 = AtomicU32::new(0);
                    if SP3_Q.fetch_add(1, Ordering::Relaxed) < 16 {
                        eprintln!("[gsv-sp3] QueryWaitStatus(103) raw={raw_id:#x} -> val={val}");
                    }
                }
                let mut out = Vec::with_capacity(12);
                out.extend_from_slice(&val.to_le_bytes());
                out.extend_from_slice(&1u32.to_le_bytes());
                ServiceReply::ok(out)
            }
            // 201 RegisterWaiter(u32 slot, u32 raw_id, u64 threshold, u8 wait_type)
            201 => {
                let slot = read_u32(ctx.input, 0).unwrap_or(0);
                let raw_id = read_u32(ctx.input, 4).unwrap_or(0);
                let threshold = read_u64(ctx.input, 8).unwrap_or(0);
                if vdec_trace_enabled() && decode_gsv_syncpt_id(raw_id) == Some(3) {
                    static SP3_W: AtomicU32 = AtomicU32::new(0);
                    if SP3_W.fetch_add(1, Ordering::Relaxed) < 16 {
                        let cur = self
                            .bridge
                            .as_ref()
                            .and_then(|b| b.syncpoints.as_ref())
                            .and_then(|s| s.read(3))
                            .unwrap_or(0);
                        eprintln!(
                            "[gsv-sp3] RegisterWaiter(201) slot={slot} raw={raw_id:#x} thresh={threshold} cur={cur}"
                        );
                    }
                }
                self.cancel_slot_waiter(slot);
                let mut reply = ServiceReply::ok(vec![]);
                if let Some(ev) = self.events.get(&slot).cloned() {
                    ev.clear();
                    if let (Some(id), Some(bridge)) =
                        (decode_gsv_syncpt_id(raw_id), self.bridge.clone())
                    {
                        if let Some(syncpoints) = bridge.syncpoints.clone() {
                            let cb_bridge = Arc::clone(&bridge);
                            let cb_ev = ev.clone();
                            #[allow(clippy::cast_possible_truncation)]
                            let thresh32 = threshold as u32;
                            let fail_count =
                                self.failing.get(&(id, thresh32)).copied().unwrap_or(0);
                            let fired = Arc::new(AtomicBool::new(false));
                            let cb_fired = Arc::clone(&fired);
                            if let Some(handle) = syncpoints.register_callback(
                                id,
                                thresh32,
                                Box::new(move || {
                                    if gsv_trace_enabled() {
                                        eprintln!(
                                            "[gsv-syncpt-cb] fired id={id} thresh={thresh32}"
                                        );
                                    }
                                    cb_bridge.publish_syncpoint(id);
                                    cb_fired.store(true, Ordering::Release);
                                    cb_ev.signal();
                                }),
                            ) {
                                self.waiters.insert(
                                    slot,
                                    SyncptWaiterSlot {
                                        id,
                                        thresh: thresh32,
                                        handle,
                                        fired,
                                    },
                                );
                                if fail_count >= SYNCPT_FAILING_THRESHOLD {
                                    if gsv_trace_enabled() {
                                        eprintln!(
                                            "[gsv-syncpt-defer] slot={slot} id={id} thresh={thresh32} fails={fail_count}"
                                        );
                                    }
                                    reply.defer_wait_event = Some(ev);
                                    reply.defer_sleep_ns = SYNCPT_FAILING_WAIT_CAP_NS;
                                }
                            } else {
                                self.prune_completed_failing(id, thresh32);
                            }
                        } else {
                            ev.signal();
                        }
                    } else {
                        ev.signal();
                    }
                }
                reply
            }
            // 202 CancelWaiter(u32 slot) -> ok.
            // The SDK's DestroyWaiter / Re-arm path immediately loops on
            // `TimedWaitSystemEvent(slot_event, 1s)` until the cancelled slot signals.
            202 => {
                let slot = read_u32(ctx.input, 0).unwrap_or(0);
                self.cancel_slot_waiter(slot);
                if let Some(ev) = self.events.get(&slot) {
                    ev.signal();
                }
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_move_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_move_events)
    }
}

/// Per-slot presentation timestamp record tracked across `Display::228`/`229`
/// submissions and queried by `Display::53` (`nn::vi2::GetRecordedTimestamp` /
/// `nn::vi::ListFrameHistory`).
#[derive(Debug, Default, Clone, Copy)]
struct DisplayTimestampRecord {
    generation: u64,
    submit_tick: u64,
    present_tick: u64,
    release_tick: u64,
    completed: bool,
}

/// TIPC `DisplaySession` vended by `GsvUserSession::InitializeDisplayContext` (cmd `305`).
pub struct GsvDisplaySession {
    displays: SharedDisplay,
    state: Arc<GsvSharedState>,
    events: HashMap<u32, ServiceEvent>,
    /// Keys of `events` bound to the display `VSync` by `Display::261`. Those are
    /// pulsed by the display manager only, never as release events.
    vsync_event_keys: HashSet<u32>,
    /// Cached snapshot of release events (every entry in `events` not bound to
    /// `VSync`), rebuilt only when events or `VSync` bindings change so
    /// `Display::228`/`229` clones a single `Arc` instead of allocating a `Vec`.
    cached_release_events: Arc<[ServiceEvent]>,
    /// Per-layer swapchain slot count (`Display::201` -> `layer_handle -> slot_count`).
    /// Drives the released-slot bitmask returned by `Display::212` and `Display::228`/`229`.
    layer_slots: HashMap<u64, u32>,
    /// The refresh tick each layer's latest `Display::228`/`229` frame counted for
    /// (see `DisplayManager::pace_direct_frame`). Kept per layer, so that a title
    /// presenting several layers per refresh is not slowed down.
    layer_last_tick: HashMap<u64, Option<u64>>,
    /// Per-slot presentation timestamps (`0..=7`) keyed by `Display::229`'s
    /// `recorder_id - 1` (`ctx.input[64..68]`) and queried via `Display::53`.
    timestamps: Arc<Mutex<HashMap<u32, DisplayTimestampRecord>>>,
    /// Monotonic generation counter preventing stale GPU present callbacks from
    /// overwriting a recycled timestamp recorder slot.
    timestamp_gen: u64,
    /// Id of the last frame tracked in `GsvSharedState::layer_frames`.
    last_frame_id: u64,
    pending_events: Vec<ServiceEvent>,
    pending_move_events: Vec<ServiceEvent>,
}

impl GsvDisplaySession {
    fn new(displays: SharedDisplay, state: Arc<GsvSharedState>) -> Self {
        Self {
            displays,
            state,
            events: HashMap::new(),
            vsync_event_keys: HashSet::new(),
            cached_release_events: Arc::from([] as [ServiceEvent; 0]),
            layer_slots: HashMap::new(),
            layer_last_tick: HashMap::new(),
            timestamps: Arc::new(Mutex::new(HashMap::new())),
            timestamp_gen: 0,
            last_frame_id: 0,
            pending_events: Vec::new(),
            pending_move_events: Vec::new(),
        }
    }

    fn slot_mask_for(&self, layer_handle: u64) -> u64 {
        let slots = self
            .layer_slots
            .get(&layer_handle)
            .copied()
            .unwrap_or(3)
            .clamp(1, 63);
        (1u64 << slots) - 1
    }

    /// The slots of `layer_handle` that the title may render to: all but those
    /// whose frame is still waiting to be presented.
    fn released_slots(&self, layer_handle: u64) -> u64 {
        let busy = self
            .state
            .layer_frames
            .lock()
            .get(&layer_handle)
            .map_or(0, |layer| {
                layer
                    .pending
                    .keys()
                    .filter_map(|&slot| 1u64.checked_shl(slot))
                    .fold(0, |mask, bit| mask | bit)
            });
        self.slot_mask_for(layer_handle) & !busy
    }

    /// Record that frame `id` on `slot` of `layer_handle` reached the screen.
    fn complete_layer_frame(
        layer_frames: &Mutex<HashMap<u64, LayerFrames>>,
        layer_handle: u64,
        slot: u32,
        id: u64,
        image_handle: u32,
    ) {
        let mut layers = layer_frames.lock();
        // An unregistered layer shows nothing anymore.
        if let Some(layer) = layers.get_mut(&layer_handle) {
            layer.shown = image_handle;
            if layer.pending.get(&slot).is_some_and(|frame| frame.id == id) {
                layer.pending.remove(&slot);
            }
        }
    }

    /// Rebuilds the cached snapshot of display/layer release events (all events
    /// not bound to the display `VSync`).
    fn rebuild_release_events(&mut self) {
        self.cached_release_events = self
            .events
            .iter()
            .filter(|(key, _)| !self.vsync_event_keys.contains(key))
            .map(|(_, ev)| ev.clone())
            .collect();
    }

    fn signal_release_events(&self) {
        for ev in &*self.cached_release_events {
            ev.signal();
        }
    }

    fn complete_timestamp_slot(
        timestamps: &Mutex<HashMap<u32, DisplayTimestampRecord>>,
        slot: u32,
        generation: u64,
    ) {
        let mut guard = timestamps.lock();
        if let Some(rec) = guard.get_mut(&slot) {
            if rec.generation == generation && !rec.completed {
                let done_tick =
                    PerformanceCounter::guest_system_tick().max(rec.submit_tick.saturating_add(1));
                rec.present_tick = done_tick;
                rec.release_tick = done_tick;
                rec.completed = true;
            }
        }
    }
}

impl IpcService for GsvDisplaySession {
    #[allow(clippy::too_many_lines, clippy::cast_possible_wrap)]
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        gsv_trace("Display", ctx);
        match ctx.command_id {
            // 1 GetMaxEventCount() -> u32 (< 0x400).
            1 => ServiceReply::ok(16u32.to_le_bytes().to_vec()),
            // 3 GetDisplayCount() -> u32 (< 8).
            3 => ServiceReply::ok(2u32.to_le_bytes().to_vec()),
            // 5 GetMaxLayerSlots() -> u32 (SDK clamps to 7 => 8 slots via ~(-2 << n)).
            5 => ServiceReply::ok(7u32.to_le_bytes().to_vec()),
            // 357 -> u32 flag/count.
            357 => ServiceReply::ok(1u32.to_le_bytes().to_vec()),
            // 11 / 31 Acquire display/layer event -> handle<move> Event.
            11 | 31 => {
                let slot = read_u32(ctx.input, 0).unwrap_or(0) | (ctx.command_id << 16);
                let mut inserted = false;
                let ev = self
                    .events
                    .entry(slot)
                    .or_insert_with(|| {
                        inserted = true;
                        ServiceEvent::default()
                    })
                    .clone();
                if inserted {
                    self.rebuild_release_events();
                }
                // Pre-signal release/display events so initial frame acquisition progresses.
                ev.signal();
                self.pending_move_events.push(ev);
                ServiceReply::ok(vec![])
            }
            // 32 Acquire display VSync event -> handle<move> Event driven at the native refresh
            // rate by VsyncCompositor (and per completed frame while VSync is unbounded).
            32 => {
                let ev = self.displays.lock().vsync_event();
                ev.signal();
                self.pending_move_events.push(ev);
                ServiceReply::ok(vec![])
            }
            // 201 RegisterLayer(u64 layer_handle, u32 unk, u32 num_slots) -> ok.
            201 => {
                if let Some(layer_handle) = read_u64(ctx.input, 0) {
                    let num_slots = read_u32(ctx.input, 12).unwrap_or(3).clamp(1, 63);
                    self.layer_slots.insert(layer_handle, num_slots);
                    // Frames of the previous swapchain do not occupy the new one.
                    if let Some(layer) = self.state.layer_frames.lock().get_mut(&layer_handle) {
                        layer.pending.clear();
                    }
                }
                self.signal_release_events();
                ServiceReply::ok(vec![])
            }
            // 202 UnregisterLayer(u64 layer_handle) -> ok.
            202 => {
                if let Some(layer_handle) = read_u64(ctx.input, 0) {
                    self.layer_slots.remove(&layer_handle);
                    self.layer_last_tick.remove(&layer_handle);
                    self.state.layer_frames.lock().remove(&layer_handle);
                }
                ServiceReply::ok(vec![])
            }
            // 261 BindDisplayVsyncEvent(display_name[8], u32 event_slot) -> link slot to display VSync.
            261 => {
                let slot = read_u32(ctx.input, 8).unwrap_or(0);
                let key = slot | (31 << 16);
                let mut inserted = false;
                let ev = self
                    .events
                    .entry(key)
                    .or_insert_with(|| {
                        inserted = true;
                        ServiceEvent::default()
                    })
                    .clone();
                let bound_vsync = self.vsync_event_keys.insert(key);
                if bound_vsync {
                    self.displays.lock().register_vsync_listener(ev);
                }
                if inserted || bound_vsync {
                    self.rebuild_release_events();
                }
                ServiceReply::ok(vec![])
            }
            // 51 InitializeTimestampRecorders(u32 max_slot_index) -> ok.
            51 => {
                self.timestamps.lock().clear();
                ServiceReply::ok(vec![])
            }
            // 13 / 21 / 101..=103 / 105 / 111..=113 / 251..=252 / 262..=272 /
            // 301..=302 / 351..=353 / 355..=356 -> empty ok.
            13
            | 21
            | 101..=103
            | 105
            | 111..=113
            | 251
            | 252
            | 262..=272
            | 301
            | 302
            | 351..=353
            | 355
            | 356 => ServiceReply::ok(vec![]),
            // 53 QueryRecordedTimestamps(u32 slot, u64 checkpoint_mask, u64 max_count)
            //    -> recv_buf[u64; count] (compacted in ascending checkpoint bit order)
            //       + (u64 out_bytes, u8 still_pending, [u8; 3] pad) (12 bytes, rep_w=4).
            53 => {
                let slot = read_u32(ctx.input, 0).unwrap_or(0);
                let checkpoint_mask = read_u64(ctx.input, 4).unwrap_or(0);
                let req_max = usize::try_from(read_u64(ctx.input, 12).unwrap_or(8)).unwrap_or(8);
                let max_count = req_max.min(8);

                let now_tick = PerformanceCounter::guest_system_tick().max(1);
                let (submit_tick, present_tick, release_tick) = {
                    let guard = self.timestamps.lock();
                    guard
                        .get(&slot)
                        .copied()
                        .map_or((now_tick, now_tick, now_tick), |rec| {
                            let sub = rec.submit_tick.max(1);
                            if rec.completed {
                                (
                                    sub,
                                    rec.present_tick.max(sub),
                                    rec.release_tick.max(rec.present_tick).max(sub),
                                )
                            } else {
                                let done = now_tick.max(sub.saturating_add(1));
                                (sub, done, done)
                            }
                        })
                };

                let mut recv_data = Vec::with_capacity(max_count * 8);
                let mut mask = checkpoint_mask;
                let mut count = 0usize;
                while mask != 0 && count < max_count {
                    let bit = 1u64 << mask.trailing_zeros();
                    mask &= mask - 1;
                    let ts = match bit {
                        0x1 => submit_tick,
                        0x2 | 0x4 | 0x8 => present_tick,
                        _ => release_tick,
                    };
                    recv_data.extend_from_slice(&ts.to_le_bytes());
                    count += 1;
                }
                let out_bytes = (count * 8) as u64;
                let mut out = vec![0u8; 12];
                out[0..8].copy_from_slice(&out_bytes.to_le_bytes());
                out[8] = 0; // still_pending = 0 (complete)
                ServiceReply {
                    result: 0,
                    output: out,
                    recv_data,
                    ..ServiceReply::default()
                }
            }
            // 104 QueryDisplayVrrMode(display_name) -> (u64 mode in {1, 2}, u16 param, u16 pad).
            // Returning 0 causes `nn::vi` (`0x56845c`) to abort with `0x1472`.
            104 => {
                let mut out = vec![0u8; 12];
                out[0..8].copy_from_slice(&1u64.to_le_bytes());
                ServiceReply::ok(out)
            }
            // 212 QueryReleasedLayerSlots(u64 layer_handle) -> u64 released_slot_bitmask.
            212 => {
                let layer_handle = read_u64(ctx.input, 0).unwrap_or(0);
                let mask = self.released_slots(layer_handle);
                ServiceReply::ok(mask.to_le_bytes().to_vec())
            }
            // 106 QueryDisplayResolutionTier(display_name) -> u64 enum in {1, 2, 4, 8}:
            //   1 = 720p (1280x720), 2 = 1080p (1920x1080),
            //   4 = 1440p (2560x1440), 8 = 2160p / 4K (3840x2160).
            // Returning 0 causes `nn::vi` (`0x568c38`, bitmask `0x8b` over `val - 1`) to abort with `0x1472`.
            106 => {
                let (_, h) = self.displays.lock().resolution();
                let tier: u64 = if h >= 2160 {
                    8
                } else if h >= 1440 {
                    4
                } else if h >= 1080 {
                    2
                } else {
                    1
                };
                ServiceReply::ok(tier.to_le_bytes().to_vec())
            }
            // 354 -> 8 bytes (rep_w=3).
            354 => ServiceReply::ok(vec![0u8; 8]),
            // 228 / 229 Present / SubmitLayerFrame(u64 layer_handle, u32 slot, u32 image_handle, u32 unk, u32 crop_dims, ...)
            //     -> (u64 updated_released_slot_mask, u64 release_fence_lo, u64 release_fence_hi).
            228 | 229 => {
                let layer_handle = read_u64(ctx.input, 0).unwrap_or(0);
                let layer_slot = read_u32(ctx.input, 8).unwrap_or(0);
                let image_handle = read_u32(ctx.input, 12).unwrap_or(0);
                let crop_dims = read_u32(ctx.input, 20).unwrap_or(0);
                let submit_tick = read_u64(ctx.input, 32).unwrap_or(0);
                let recorder_id = read_u32(ctx.input, 64).unwrap_or(0);
                let recorder_slot = if recorder_id > 0 {
                    let slot = recorder_id - 1;
                    self.timestamp_gen = self.timestamp_gen.wrapping_add(1).max(1);
                    let generation = self.timestamp_gen;
                    let base_tick = if submit_tick != 0 {
                        submit_tick
                    } else {
                        PerformanceCounter::guest_system_tick().max(1)
                    };
                    self.timestamps.lock().insert(
                        slot,
                        DisplayTimestampRecord {
                            generation,
                            submit_tick: base_tick,
                            present_tick: 0,
                            release_tick: 0,
                            completed: false,
                        },
                    );
                    Some((slot, generation))
                } else {
                    None
                };
                let crop_w = if crop_dims != 0 {
                    ((crop_dims & 0xFFFF) + 1) as i32
                } else {
                    0
                };
                let crop_h = if crop_dims != 0 {
                    (((crop_dims >> 16) & 0xFFFF) + 1) as i32
                } else {
                    0
                };
                self.last_frame_id += 1;
                let frame_id = self.last_frame_id;
                self.state
                    .layer_frames
                    .lock()
                    .entry(layer_handle)
                    .or_default()
                    .pending
                    .insert(
                        layer_slot,
                        PendingLayerFrame {
                            id: frame_id,
                            image_handle,
                        },
                    );
                let img = self.state.native_images.lock().get(&image_handle).copied();
                // Runs once the frame has been presented, or right away if it cannot be.
                let complete_frame: Arc<dyn Fn() + Send + Sync> = {
                    let timestamps = Arc::clone(&self.timestamps);
                    let release_events = Arc::clone(&self.cached_release_events);
                    let layer_frames = Arc::clone(&self.state.layer_frames);
                    // Weak: the display manager owns the GPU backend, which holds
                    // this callback until it presents the frame.
                    let displays = Arc::downgrade(&self.displays);
                    Arc::new(move || {
                        if let Some((slot, generation)) = recorder_slot {
                            Self::complete_timestamp_slot(&timestamps, slot, generation);
                        }
                        // Before the events, whose waiters query the released slots.
                        Self::complete_layer_frame(
                            &layer_frames,
                            layer_handle,
                            layer_slot,
                            frame_id,
                            image_handle,
                        );
                        for ev in &*release_events {
                            ev.signal();
                        }
                        if let Some(displays) = displays.upgrade() {
                            displays.lock().notify_direct_frame_complete();
                        }
                    })
                };
                if let Some(img) = img {
                    if let Some(gpu) = self.state.bridge.as_ref().and_then(|b| b.gpu.as_ref()) {
                        let crop_right = if crop_w > 0 && crop_w <= img.width {
                            crop_w
                        } else {
                            img.width
                        };
                        let crop_bottom = if crop_h > 0 && crop_h <= img.height {
                            crop_h
                        } else {
                            img.height
                        };
                        let frame_req = DisplayFrameRequest {
                            cpu_address: img.cpu_va,
                            width: img.width,
                            height: img.height,
                            stride: 0,
                            is_linear: false,
                            gob_blocks_in_y: img.gob_blocks_in_y,
                            color_format: img.color_format,
                            crop_left: 0,
                            crop_top: 0,
                            crop_right,
                            crop_bottom,
                            flip_x: false,
                            flip_y: false,
                        };

                        // Switch 2 `Display::229` carries an acquire GPU syncpoint fence at
                        // `word[20]` (`off=80`, encoded as `!id`) and `word[22..24]`
                        // (`off=88`, u64 threshold). Defer enqueueing the frame until the GPU
                        // reaches that syncpoint so `present()` never reads an in-flight
                        // swapchain buffer before rendering finishes.
                        let acquire_fence = if ctx.input.len() >= 96 {
                            let raw_id = read_u32(ctx.input, 80).unwrap_or(0);
                            let thresh = read_u64(ctx.input, 88).unwrap_or(0);
                            if raw_id != 0 && thresh > 0 {
                                decode_gsv_syncpt_id(raw_id).map(|id| {
                                    #[allow(clippy::cast_possible_truncation)]
                                    let thresh32 = thresh as u32;
                                    (id, thresh32)
                                })
                            } else {
                                None
                            }
                        } else {
                            None
                        };

                        if let (Some((sp_id, thresh32)), Some(syncpoints)) = (
                            acquire_fence,
                            self.state
                                .bridge
                                .as_ref()
                                .and_then(|b| b.syncpoints.as_ref()),
                        ) {
                            // When the acquire fence is not yet expired, `submit_gpfifo_batch`
                            // has already woken the GPU thread to reach `thresh32`, and the
                            // callback below calls `interrupt()` (which signals the GPU) once
                            // reached. Only pre-signal when the fence is already satisfied.
                            if syncpoints.read(sp_id).is_none_or(|v| v >= thresh32) {
                                gpu.signal_new_entries();
                            }
                            let gpu_cb = Arc::clone(gpu);
                            syncpoints.register_callback(
                                sp_id,
                                thresh32,
                                Box::new(move || {
                                    if gpu_cb.enqueue_display_frame(
                                        frame_req,
                                        Arc::clone(&complete_frame),
                                    ) {
                                        gpu_cb.signal_frame_ready();
                                        // Yield the GPU dispatch loop right after this
                                        // completed frame so `present()` reads the swapchain
                                        // buffer before subsequent queued frames overwrite it.
                                        gpu_cb.interrupt();
                                    } else {
                                        complete_frame();
                                    }
                                }),
                            );
                        } else {
                            // Wake GPU thread to drain all prior queued pushbuffers
                            // before presenting this unfenced frame (do NOT call `interrupt()`,
                            // which would abort `dispatch_calls` mid-frame and present
                            // the swapchain buffer before its blit executes).
                            gpu.signal_new_entries();
                            if gpu.enqueue_display_frame(frame_req, Arc::clone(&complete_frame)) {
                                gpu.signal_frame_ready();
                                gpu.signal_new_entries();
                            } else {
                                complete_frame();
                            }
                        }
                    } else {
                        complete_frame();
                    }
                } else {
                    complete_frame();
                }
                let mut out = [0u8; 24];
                out[0..8].copy_from_slice(&self.released_slots(layer_handle).to_le_bytes());
                let mut reply = ServiceReply::ok_inline(&out);
                // The compositor never sees this frame, so hold the guest thread back
                // here (off-core) if it is ahead of the refresh rate.
                let last_tick = self.layer_last_tick.entry(layer_handle).or_insert(None);
                let wait = self.displays.lock().pace_direct_frame(last_tick);
                if let Some((ev, timeout_ns)) = wait {
                    reply.defer_wait_event = Some(ev);
                    reply.defer_sleep_ns = timeout_ns;
                }
                reply
            }
            // 107 / 108 -> 24 bytes (rep_w=7).
            107 | 108 => ServiceReply::ok(vec![0u8; 24]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }

    fn take_pending_move_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_move_events)
    }
}

/// TIPC `GpuSession` vended by `GsvUserSession::CreateGpuSessionWith*` (cmds `496`/`497`).
pub struct GsvGpuSession {
    state: Arc<GsvSharedState>,
    pending_objects: Vec<Box<dyn IpcService>>,
    pending_events: Vec<ServiceEvent>,
    pending_move_events: Vec<ServiceEvent>,
}

impl GsvGpuSession {
    /// Base of the user GPU VA partition (`128 MiB`, matching NVN2's
    /// `0x800_0000..0xC0_0000_0000` address space and `0x7F_F800_0000` reserve).
    const USER_PARTITION_GPU_VA: u64 = 0x0000_0000_0800_0000;
    /// Size of the user GPU VA partition (`0x0800_0000..0xC0_0000_0000`, 767.875 GiB).
    const USER_PARTITION_GPU_SIZE: u64 = 0x0000_00BF_F800_0000;
    /// Base of the GSV internal GPU VA partition (`768 GiB`, disjoint from user VA).
    const GSV_PARTITION_GPU_VA: u64 = 0x0000_00C0_0000_0000;
    /// Size of the GSV internal GPU VA partition (`128 GiB`).
    const GSV_PARTITION_GPU_SIZE: u64 = 0x0000_0020_0000_0000;

    fn new(state: Arc<GsvSharedState>) -> Self {
        Self {
            state,
            pending_objects: Vec::new(),
            pending_events: Vec::new(),
            pending_move_events: Vec::new(),
        }
    }
}

impl IpcService for GsvGpuSession {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        gsv_trace("Gpu", ctx);
        match ctx.command_id {
            // 11 GetEventIdRange() -> (u32 min, u32 max).
            11 => {
                let mut out = Vec::with_capacity(8);
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&63u32.to_le_bytes());
                ServiceReply::ok(out)
            }
            // 12 CreateEvent(u32 event_id) -> handle<move> Event.
            12 => {
                let event_id = read_u32(ctx.input, 0).unwrap_or(0);
                let ev = self.state.get_or_create_event(event_id);
                self.pending_move_events.push(ev);
                ServiceReply::ok(vec![])
            }
            // 21 RequestKUserWorkerSession(u32 event_id).
            21 => {
                let event_id = read_u32(ctx.input, 0).unwrap_or(0);
                self.state.signal_event(event_id);
                ServiceReply::ok(vec![])
            }
            // 22 GetKUserWorkerSession() -> KUserWorkerSession.
            22 => {
                self.pending_objects
                    .push(Box::new(GsvKUserWorkerSession::new(Arc::clone(
                        &self.state,
                    ))));
                ServiceReply::ok(vec![])
            }
            // 33 CreateGpuAddressSpace(u32) -> u32 as_id.
            33 => {
                let id = self.state.alloc_gpu_mem_handle();
                if let Some(ref bridge) = self.state.bridge {
                    if let Some(ref gpu) = bridge.gpu {
                        let backend_as = gpu.create_address_space();
                        bridge.as_registry.lock().insert(id, backend_as);
                        if gsv_trace_enabled() {
                            eprintln!(
                                "[gsv-gpu] CreateGpuAddressSpace gsv_as={id} -> backend_as={backend_as}"
                            );
                        }
                    }
                }
                ServiceReply::ok(id.to_le_bytes().to_vec())
            }
            // 41 CreateGraphicsDevice(...) -> u32 device_id.
            41 => {
                let id = self.state.alloc_gpu_mem_handle();
                ServiceReply::ok(id.to_le_bytes().to_vec())
            }
            // 42 DestroyGraphicsDevice.
            42 => ServiceReply::ok(vec![]),
            // 200 SynchronizeGpuAddressSpace(u32 as_id, u32 event_id) -> signals event_id.
            200 => {
                if let Some(event_id) = read_u32(ctx.input, 4) {
                    self.state.signal_event(event_id);
                }
                ServiceReply::ok(vec![])
            }
            // 201 GetUserPartitionGpuAddress() -> u64.
            201 => ServiceReply::ok(Self::USER_PARTITION_GPU_VA.to_le_bytes().to_vec()),
            // 202 GetGsvPartitionGpuAddress(u32 as_id) -> (u64 base, u64 size) (rep_w=5).
            202 => {
                let mut out = Vec::with_capacity(16);
                out.extend_from_slice(&Self::GSV_PARTITION_GPU_VA.to_le_bytes());
                out.extend_from_slice(&Self::GSV_PARTITION_GPU_SIZE.to_le_bytes());
                ServiceReply::ok(out)
            }
            // 203 GetUserPartitions(u32 as_id) -> (u64 count < 5, [u64 base, u64 size; 4]) (rep_w=19, 72 bytes).
            203 => {
                let mut out = vec![0u8; 72];
                out[0..8].copy_from_slice(&1u64.to_le_bytes());
                out[8..16].copy_from_slice(&Self::USER_PARTITION_GPU_VA.to_le_bytes());
                out[16..24].copy_from_slice(&Self::USER_PARTITION_GPU_SIZE.to_le_bytes());
                ServiceReply::ok(out)
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending_objects)
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }

    fn take_pending_move_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_move_events)
    }
}

/// TIPC `KUserWorkerSession` (`nn::gpuk::impl::kuser::KUserWorkerSession`).
pub struct GsvKUserWorkerSession {
    state: Arc<GsvSharedState>,
    cached_as: Option<(u32, u64)>,
}

impl GsvKUserWorkerSession {
    const fn new(state: Arc<GsvSharedState>) -> Self {
        Self {
            state,
            cached_as: None,
        }
    }

    fn resolve_backend_as(&mut self, as_id: u32) -> Option<u64> {
        if let Some((_, backend_as)) = self.cached_as.filter(|&(id, _)| id == as_id) {
            return Some(backend_as);
        }
        let backend_as = self
            .state
            .bridge
            .as_ref()
            .and_then(|b| b.as_registry.lock().get(&as_id).copied())?;
        self.cached_as = Some((as_id, backend_as));
        Some(backend_as)
    }
}

impl IpcService for GsvKUserWorkerSession {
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
        gsv_trace("KUser", ctx);
        match ctx.command_id {
            // 101 CreateGpuMemory(u64 start, u64 end, u8, u8) -> u32 handle.
            101 => {
                let handle = self.state.alloc_gpu_mem_handle();
                if let (Some(cpu_start), Some(cpu_end)) =
                    (read_u64(ctx.input, 0), read_u64(ctx.input, 8))
                {
                    let size = range_size(cpu_start, cpu_end);
                    self.state.gpu_mems.lock().insert(handle, (cpu_start, size));
                    if gsv_trace_enabled() {
                        eprintln!(
                            "[gsv-kuser] CreateGpuMemory handle={handle} cpu={cpu_start:#x}..{cpu_end:#x} (size={size:#x})"
                        );
                    }
                }
                ServiceReply::ok(handle.to_le_bytes().to_vec())
            }
            // 102 DestroyGpuMemory(u32 handle, u32 event_id) -> signals event_id.
            102 => {
                if let Some(handle) = read_u32(ctx.input, 0) {
                    self.state.gpu_mems.lock().remove(&handle);
                }
                let event_id = read_u32(ctx.input, 4).unwrap_or(0);
                self.state.signal_event(event_id);
                ServiceReply::ok(vec![])
            }
            // 211 NormalMapGpuMemory4K (len=64):
            //   as_id@0: u32, gpu_va_start@4: u64, gpu_va_end@12: u64,
            //   mem_handle@20: u32, mem_offset@24: u64, ..., kind@52: u8, event_id@60: u32.
            211 => {
                if let (
                    Some(as_id),
                    Some(gpu_start),
                    Some(gpu_end),
                    Some(mem_handle),
                    Some(mem_offset),
                ) = (
                    read_u32(ctx.input, 0),
                    read_u64(ctx.input, 4),
                    read_u64(ctx.input, 12),
                    read_u32(ctx.input, 20),
                    read_u64(ctx.input, 24),
                ) {
                    let size = range_size(gpu_start, gpu_end);
                    let kind = ctx.input.get(52).copied().unwrap_or(0);
                    if size > 0 {
                        let backend_as = self.resolve_backend_as(as_id);
                        if let Some(ref bridge) = self.state.bridge {
                            let mem_entry = self.state.gpu_mems.lock().get(&mem_handle).copied();
                            if let (Some(gpu), Some(backend_as), Some((cpu_base, _))) =
                                (&bridge.gpu, backend_as, mem_entry)
                            {
                                let cpu_va = cpu_base.wrapping_add(mem_offset);
                                gpu.as_map(backend_as, cpu_va, gpu_start, size, kind);
                                if gsv_trace_enabled() {
                                    eprintln!(
                                        "[gsv-kuser] Map4K as={as_id}(be={backend_as}) gpu={gpu_start:#x}..+{size:#x} -> cpu={cpu_va:#x} (h={mem_handle} off={mem_offset:#x} kind={kind:#x})"
                                    );
                                }
                            }
                        }
                    }
                }
                if ctx.input.len() >= 4 {
                    if let Some(event_id) = read_u32(ctx.input, ctx.input.len() - 4) {
                        self.state.signal_event(event_id);
                    }
                }
                ServiceReply::ok(0u32.to_le_bytes().to_vec())
            }
            // 212 NormalModifyMemoryKind4K (len=36, event_id@0x20) -> u32 (rep_w=2), signals event_id.
            // It is not known where the input has the new kind, and a wrong one would
            // corrupt DMA copies, so the request is only reported.
            212 => {
                static REPORTED: AtomicBool = AtomicBool::new(false);
                if !REPORTED.swap(true, Ordering::Relaxed) {
                    let words: Vec<String> = (0..ctx.input.len() / 4)
                        .map(|i| format!("{:#x}", read_u32(ctx.input, i * 4).unwrap_or(0)))
                        .collect();
                    tracing::warn!(
                        input = %words.join(","),
                        "GSV NormalModifyMemoryKind4K is not applied (reported once)"
                    );
                }
                if ctx.input.len() >= 4 {
                    if let Some(event_id) = read_u32(ctx.input, ctx.input.len() - 4) {
                        self.state.signal_event(event_id);
                    }
                }
                ServiceReply::ok(0u32.to_le_bytes().to_vec())
            }
            // 213 NormalUnmapGpuMemory4K (len=28):
            //   as_id@0: u32, gpu_va_start@4: u64, gpu_va_end@12: u64, ..., event_id@24: u32.
            213 => {
                if let (Some(as_id), Some(gpu_start), Some(gpu_end)) = (
                    read_u32(ctx.input, 0),
                    read_u64(ctx.input, 4),
                    read_u64(ctx.input, 12),
                ) {
                    let size = range_size(gpu_start, gpu_end);
                    if size > 0 {
                        let backend_as = self.resolve_backend_as(as_id);
                        if let Some(ref bridge) = self.state.bridge {
                            if let (Some(gpu), Some(backend_as)) = (&bridge.gpu, backend_as) {
                                gpu.as_unmap(backend_as, gpu_start, size);
                            }
                        }
                    }
                }
                if ctx.input.len() >= 4 {
                    if let Some(event_id) = read_u32(ctx.input, ctx.input.len() - 4) {
                        self.state.signal_event(event_id);
                    }
                }
                ServiceReply::ok(0u64.to_le_bytes().to_vec())
            }
            // 216 ExecuteSparseMapRequests (len=28, send_buf[0] = reqs[count * stride],
            //     recv_buf[0] = out):
            //   count@0: u64, as_id@8: u32, stride@12: u64, flag@20: u8, event_id@24: u32
            //   Each 40-byte request struct:
            //     gpu_va@0: u64, size@8: u64, op@16: u8 (0=map), flags@17..19, kind@19: u8,
            //     kind_cat@20: u32, mem_handle@24: u32, pad@28: u32, mem_offset@32: u64.
            //   -> u64 completed_count (rep_w=3), signals event_id.
            216 => {
                let count = read_u64(ctx.input, 0).unwrap_or(0);
                let as_id = read_u32(ctx.input, 8).unwrap_or(0);
                let stride = usize::try_from(read_u64(ctx.input, 12).unwrap_or(40)).unwrap_or(40);
                if let (Some(mem), Some(buf)) = (memory, ctx.request.send_buffers.first()) {
                    let total = usize::try_from(buf.size).unwrap_or(0).min(1024 * 1024);
                    if total >= stride && stride >= 40 {
                        let bytes = mem.read(buf.address, total);
                        let n = usize::try_from(count)
                            .unwrap_or(usize::MAX)
                            .min(bytes.len() / stride);
                        let backend_as = self.resolve_backend_as(as_id);
                        let gpu = self.state.bridge.as_ref().and_then(|b| b.gpu.as_ref());
                        for i in 0..n {
                            let rec = &bytes[i * stride..(i + 1) * stride];
                            let gpu_va = read_u64(rec, 0).unwrap_or(0);
                            let size = read_u64(rec, 8).unwrap_or(0);
                            let op = rec[16];
                            let kind = rec[19];
                            let mem_handle = read_u32(rec, 24).unwrap_or(0);
                            let mem_offset = read_u64(rec, 32).unwrap_or(0);
                            if size > 0 {
                                if let (Some(gpu), Some(backend_as)) = (gpu, backend_as) {
                                    if mem_handle != 0 && op == 0 {
                                        let mem_entry =
                                            self.state.gpu_mems.lock().get(&mem_handle).copied();
                                        if let Some((cpu_base, _)) = mem_entry {
                                            let cpu_va = cpu_base.wrapping_add(mem_offset);
                                            gpu.as_map(backend_as, cpu_va, gpu_va, size, kind);
                                            if gsv_trace_enabled() {
                                                eprintln!(
                                                    "[gsv-kuser] SparseMap[{i}/{n}] as={as_id}(be={backend_as}) gpu={gpu_va:#x}..+{size:#x} -> cpu={cpu_va:#x} (h={mem_handle} off={mem_offset:#x} kind={kind:#x})"
                                                );
                                            }
                                        }
                                    } else {
                                        gpu.as_unmap(backend_as, gpu_va, size);
                                        if gsv_trace_enabled() {
                                            eprintln!(
                                                "[gsv-kuser] SparseUnmap[{i}/{n}] as={as_id}(be={backend_as}) gpu={gpu_va:#x}..+{size:#x} (op={op} h={mem_handle})"
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if ctx.input.len() >= 4 {
                    if let Some(event_id) = read_u32(ctx.input, ctx.input.len() - 4) {
                        self.state.signal_event(event_id);
                    }
                }
                ServiceReply::ok(count.to_le_bytes().to_vec())
            }
            // 214 CreateSparseRegion (len=40, event_id@0x24) -> empty, signals event_id.
            214 => {
                if ctx.input.len() >= 4 {
                    if let Some(event_id) = read_u32(ctx.input, ctx.input.len() - 4) {
                        self.state.signal_event(event_id);
                    }
                }
                ServiceReply::ok(vec![])
            }
            // 215 DestroySparseRegion (len=28):
            //   as_id@0: u32, gpu_va_start@4: u64, gpu_va_end@12: u64, ..., event_id@24: u32.
            215 => {
                if let (Some(as_id), Some(gpu_start), Some(gpu_end)) = (
                    read_u32(ctx.input, 0),
                    read_u64(ctx.input, 4),
                    read_u64(ctx.input, 12),
                ) {
                    let size = range_size(gpu_start, gpu_end);
                    if size > 0 {
                        let backend_as = self.resolve_backend_as(as_id);
                        if let Some(ref bridge) = self.state.bridge {
                            if let (Some(gpu), Some(backend_as)) = (&bridge.gpu, backend_as) {
                                gpu.as_unmap(backend_as, gpu_start, size);
                            }
                        }
                    }
                }
                if ctx.input.len() >= 4 {
                    if let Some(event_id) = read_u32(ctx.input, ctx.input.len() - 4) {
                        self.state.signal_event(event_id);
                    }
                }
                ServiceReply::ok(vec![])
            }
            // 171 EnsureGpuMemoryComptags / 172..173 DebugLabels / 201..210 (19.x legacy cmds).
            171..=173 | 201..=210 => {
                if matches!(ctx.command_id, 171 | 201..=207) && ctx.input.len() >= 4 {
                    if let Some(event_id) = read_u32(ctx.input, ctx.input.len() - 4) {
                        self.state.signal_event(event_id);
                    }
                }
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// TIPC `ChatSession` vended by `GsvUserSession::InitializeChatContext` (cmd `1202`).
pub struct GsvChatSession {
    pending_move_events: Vec<ServiceEvent>,
}

impl GsvChatSession {
    const fn new() -> Self {
        Self {
            pending_move_events: Vec::new(),
        }
    }
}

impl IpcService for GsvChatSession {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        gsv_trace("Chat", ctx);
        match ctx.command_id {
            // 1 GetMaxSlotCount() -> u32 (rep_w=2).
            1 => ServiceReply::ok(16u32.to_le_bytes().to_vec()),
            // 11 / 21 / 22 Acquire chat event -> handle<move> Event.
            11 | 21 | 22 => {
                self.pending_move_events.push(ServiceEvent::new());
                ServiceReply::ok(vec![])
            }
            // 101..=110 Open/CloseVirtualDisplay & image pool ops -> empty ok.
            // 121 CreateMetadataPool / 122 DestroyMetadataPool -> empty ok.
            101..=110 | 121 | 122 => ServiceReply::ok(vec![]),
            // 115 RequestReceiveImage -> 16-byte NativeSyncHandle (rep_w=5).
            115 => ServiceReply::ok(vec![0u8; 16]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_move_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_move_events)
    }
}

/// TIPC `VideoDecoderCreatorSession` vended by `InitializeVideoDecoderContext*`.
pub struct GsvVideoDecoderCreatorSession {
    state: Arc<GsvSharedState>,
    pending_objects: Vec<Box<dyn IpcService>>,
}

impl GsvVideoDecoderCreatorSession {
    fn new(state: Arc<GsvSharedState>) -> Self {
        Self {
            state,
            pending_objects: Vec::new(),
        }
    }
}

impl IpcService for GsvVideoDecoderCreatorSession {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        gsv_trace("VDecCreator", ctx);
        match ctx.command_id {
            // 1 CreateVideoDecoderSession() -> VideoDecoderSession.
            1 => {
                self.pending_objects
                    .push(Box::new(GsvVideoDecoderSession::new(Arc::clone(
                        &self.state,
                    ))));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending_objects)
    }
}

/// Queued elementary-stream packet received via `VDec::109` / `VDec::400` and
/// decoded on demand when `VDec::213` requests the next output frame.
struct PendingVideoPacket {
    data: Vec<u8>,
    pts_us: u64,
    flags: u8,
}

/// Write `data` to guest RAM at `cpu_va`, routing through the GPU's tracked
/// `PhysicalMemory` when attached so cached textures covering `cpu_va` are
/// invalidated and re-uploaded cleanly.
fn write_gsv_guest_memory(bridge: &GsvBridge, cpu_va: u64, data: &[u8]) {
    if bridge
        .gpu
        .as_ref()
        .is_some_and(|gpu| gpu.write_tracked_memory(cpu_va, data))
    {
        return;
    }
    bridge.fast_table.guest_memory.write(cpu_va, data);
}

/// Fill a guest video surface with studio black (`Y = 16, UV = 128` for NV12,
/// or opaque black `[0, 0, 0, 255]` for RGBA8) so newly bound buffers never
/// display green (`Y = 0, UV = 0`) or uninitialized memory.
fn write_black_video_surface(
    bridge: &GsvBridge,
    img: GsvNativeImage,
    fallback_w: u32,
    fallback_h: u32,
    is_rgba: bool,
) {
    if img.cpu_va == 0 || img.size == 0 {
        return;
    }
    if is_rgba {
        let total = usize::try_from(img.size).unwrap_or(0).min(64 * 1024 * 1024);
        if total == 0 {
            return;
        }
        let mut buf = vec![0u8; total];
        for px in buf.chunks_exact_mut(4) {
            px[3] = 0xFF;
        }
        write_gsv_guest_memory(bridge, img.cpu_va, &buf);
        return;
    }
    let w = if img.width > 1 {
        u64::from(u32::try_from(img.width).unwrap_or(1))
    } else {
        u64::from(fallback_w.max(1))
    };
    let h = if img.height > 1 {
        u64::from(u32::try_from(img.height).unwrap_or(1))
    } else {
        u64::from(fallback_h.max(1))
    };
    let y_stride = (w + 63) & !63;
    let uv_offset = (y_stride.saturating_mul(h) + 0xfff) & !0xfff;
    let uv_size = y_stride.saturating_mul(h.div_ceil(2));
    let total = usize::try_from(uv_offset.saturating_add(uv_size).min(img.size)).unwrap_or(0);
    if total == 0 {
        return;
    }
    let mut buf = vec![16u8; total];
    let uv_start = usize::try_from(uv_offset).unwrap_or(total).min(total);
    buf[uv_start..].fill(128);
    write_gsv_guest_memory(bridge, img.cpu_va, &buf);
}

/// Convert pitch-linear NV12 (`Y` stride = `align64(width)`, `UV` at
/// `align4096(y_stride * height)`) directly into Tegra Ampere (`GA10B`)
/// block-linear 32-bit RGB (`gob_blocks_in_y`, 512-byte GOBs with bits 5 and 6
/// swapped relative to Maxwell), writing GOB-by-GOB for sequential cache writes.
/// When `bgra` is true (`VideoDecoderOutputFormat` `2` / `ARGB`), writes
/// little-endian `[B, G, R, 255]`; otherwise (`1` / `ABGR`), writes `[R, G, B, 255]`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]
fn nv12_to_ampere_block_linear_rgba8(
    nv12: &[u8],
    width: u32,
    height: u32,
    gob_blocks_in_y: u32,
    bgra: bool,
    dst: &mut Vec<u8>,
) {
    // Intra-GOB byte offset for row `ry` (0..8) in Ampere sector order:
    //   ((ry >> 2) << 7) | (((ry >> 1) & 1) << 5) | ((ry & 1) << 4)
    const ROW_OFF: [usize; 8] = [0, 16, 32, 48, 128, 144, 160, 176];
    // Intra-GOB byte offset for 4-pixel quad `q` (0..4, px = q*4..q*4+4):
    //   ((q >> 1) << 8) | ((q & 1) << 6)
    const QUAD_OFF: [usize; 4] = [0, 64, 256, 320];

    let w = width.max(1) as usize;
    let h = height.max(1) as usize;
    let y_stride = (w + 63) & !63;
    let uv_offset = (y_stride.saturating_mul(h) + 0xfff) & !0xfff;
    let y_plane = nv12.get(..y_stride.saturating_mul(h)).unwrap_or(&[]);
    let uv_plane = nv12.get(uv_offset..).unwrap_or(&[]);

    let bh = (gob_blocks_in_y.max(1) as usize)
        .next_power_of_two()
        .min(32);
    let gobs_x = (w * 4).div_ceil(64);
    let gobs_y = h.div_ceil(8);
    let block_rows = gobs_y.div_ceil(bh);
    let total_bytes = block_rows * gobs_x * bh * 512;
    dst.resize(total_bytes, 0);

    let mut gob_idx = 0usize;
    for by in 0..block_rows {
        for gx in 0..gobs_x {
            let base_x = gx * 16;
            for in_by in 0..bh {
                let base_y = (by * bh + in_by) * 8;
                let gob = &mut dst[gob_idx * 512..(gob_idx + 1) * 512];
                gob_idx += 1;
                if base_y >= h {
                    gob.fill(0);
                    continue;
                }
                for (ry, &r_off) in ROW_OFF.iter().enumerate() {
                    let y = base_y + ry;
                    if y >= h {
                        for &q_off in &QUAD_OFF {
                            gob[r_off + q_off..r_off + q_off + 16].fill(0);
                        }
                        continue;
                    }
                    let y_row_off = y * y_stride;
                    let uv_row_off = (y >> 1) * y_stride;
                    for (q, &q_off) in QUAD_OFF.iter().enumerate() {
                        let out = &mut gob[r_off + q_off..r_off + q_off + 16];
                        let qx = base_x + q * 4;
                        for k in 0..4usize {
                            let x = qx + k;
                            if x >= w {
                                out[k * 4..k * 4 + 4].copy_from_slice(&[0, 0, 0, 255]);
                                continue;
                            }
                            let yv = i32::from(y_plane.get(y_row_off + x).copied().unwrap_or(16));
                            let uv_idx = uv_row_off + (x & !1);
                            let u = i32::from(uv_plane.get(uv_idx).copied().unwrap_or(128)) - 128;
                            let v =
                                i32::from(uv_plane.get(uv_idx + 1).copied().unwrap_or(128)) - 128;
                            // BT.709 limited-range YUV -> sRGB RGBA8 (fixed-point * 256):
                            //   c = 298 * (Y - 16)
                            //   R = (c + 459 * V + 128) >> 8
                            //   G = (c -  55 * U - 136 * V + 128) >> 8
                            //   B = (c + 541 * U + 128) >> 8
                            let c = 298 * (yv - 16);
                            let r = ((c + 459 * v + 128) >> 8).clamp(0, 255) as u8;
                            let g = ((c - 55 * u - 136 * v + 128) >> 8).clamp(0, 255) as u8;
                            let b = ((c + 541 * u + 128) >> 8).clamp(0, 255) as u8;
                            if bgra {
                                out[k * 4] = b;
                                out[k * 4 + 1] = g;
                                out[k * 4 + 2] = r;
                            } else {
                                out[k * 4] = r;
                                out[k * 4 + 1] = g;
                                out[k * 4 + 2] = b;
                            }
                            out[k * 4 + 3] = 255;
                        }
                    }
                }
            }
        }
    }
}

/// Decoded output buffer metadata already written to guest RAM and signalled
/// on the video decoder's syncpoint, waiting for `VDec::213` (`GetFrame`).
struct CompletedVDecFrame {
    handle: u32,
    width: u32,
    height: u32,
    pts_us: u64,
    is_eos: bool,
}

/// The output slot whose picture the decode worker is writing.
struct InFlightSlot {
    handle: u32,
    /// `VDec::212` unbound the slot in the meantime, so it must not be completed.
    unbound: bool,
}

/// Shared state between `GsvVideoDecoderSession` IPC methods and its
/// background decode worker thread.
#[allow(clippy::struct_excessive_bools)]
struct VDecWorkerState {
    started: bool,
    shutdown: bool,
    /// Monotonic generation bumped on `init_codec` / `Flush` / `Stop` / `Finalize`
    /// so in-flight decodes are discarded before writing guest RAM or signaling
    /// syncpoints.
    flush_gen: u64,
    flushed_gen: u64,
    reset_decoder: bool,
    /// Pending decoder replacement installed by `init_codec`.
    #[allow(clippy::option_option)]
    pending_decoder: Option<Option<Box<dyn GsvVideoDecoderBackend>>>,
    /// `VideoDecoderOutputFormat` (`0`/`3` = pitch-linear NV12, `2` = block-linear RGBA8).
    output_format: u32,
    width: u32,
    height: u32,
    queued_slots: std::collections::VecDeque<(u32, u32)>,
    pending_packets: std::collections::VecDeque<PendingVideoPacket>,
    decoded_frames: std::collections::VecDeque<GsvDecodedFrame>,
    completed_frames: std::collections::VecDeque<CompletedVDecFrame>,
    /// Packets and pictures taken off the queues whose outcome is still open.
    in_flight_decodes: usize,
    in_flight_slot: Option<InFlightSlot>,
    last_pts_us: u64,
    frames_output: u64,
    movie_frames: u64,
    eos_reached: bool,
    eos_signaled: bool,
    input_event: ServiceEvent,
}

impl VDecWorkerState {
    /// Take the oldest output slot to write a picture (or EOS) to.
    fn take_slot(&mut self) -> Option<(u32, u32)> {
        let slot = self.queued_slots.pop_front()?;
        self.in_flight_slot = Some(InFlightSlot {
            handle: slot.0,
            unbound: false,
        });
        Some(slot)
    }

    /// End the use of the slot taken last. Returns `false` if it was unbound since.
    fn finish_slot(&mut self) -> bool {
        self.in_flight_slot.take().is_none_or(|slot| !slot.unbound)
    }

    /// Finish the slot taken last without completing it, because Flush/Stop
    /// discarded its picture. It is queued again, so that no bound slot is lost.
    fn return_slot(&mut self, handle: u32, thresh: u32) {
        if self.finish_slot() && !self.shutdown {
            self.queued_slots.push_front((handle, thresh));
        }
    }

    /// Whether the worker is about to complete an output frame (or may be).
    fn output_expected(&self) -> bool {
        self.in_flight_decodes > 0
            || (self.started
                && !self.queued_slots.is_empty()
                && (!self.pending_packets.is_empty()
                    || !self.decoded_frames.is_empty()
                    || (self.eos_reached && !self.eos_signaled)))
    }

    fn update_input_event(&self) {
        if self.pending_packets.len() < MAX_PENDING_VIDEO_PACKETS {
            self.input_event.signal();
        } else {
            self.input_event.clear();
        }
    }
}

struct VDecWorkerShared {
    gsv_state: Arc<GsvSharedState>,
    syncpt_id: usize,
    inner: Mutex<VDecWorkerState>,
    cvar: Condvar,
}

fn advance_vdec_syncpt(state: &GsvSharedState, syncpt_id: usize, threshold: u32) {
    if let Some(bridge) = state.bridge.as_ref() {
        if let Some(syncpoints) = bridge.syncpoints.as_ref() {
            while syncpoints
                .read(syncpt_id)
                .is_some_and(|v| i32::from_ne_bytes(v.wrapping_sub(threshold).to_ne_bytes()) < 0)
            {
                syncpoints.increment(syncpt_id);
            }
            bridge.sync_syncpt_shms();
        }
    }
}

/// Convert `frame` and write it to the surface of `handle`. `native_images` is not
/// locked meanwhile, as that would stall `Display::228`/`229` for a whole frame.
fn write_decoded_frame_to_guest(
    gsv_state: &GsvSharedState,
    handle: u32,
    output_format: u32,
    frame: &GsvDecodedFrame,
    rgba_scratch: &mut Vec<u8>,
) {
    let Some(bridge) = gsv_state.bridge.as_ref() else {
        return;
    };
    let Some(surface) = gsv_state.native_images.lock().get(&handle).copied() else {
        return;
    };
    let fw = frame.width.max(1);
    let fh = frame.height.max(1);
    let pixels = if surface.cpu_va == 0 {
        &[]
    } else if matches!(output_format, 1 | 2) {
        let bh = u32::try_from(surface.gob_blocks_in_y.max(1))
            .unwrap_or(16)
            .max(1);
        nv12_to_ampere_block_linear_rgba8(
            &frame.nv12,
            fw,
            fh,
            bh,
            output_format == 2,
            rgba_scratch,
        );
        rgba_scratch.as_slice()
    } else {
        frame.nv12.as_slice()
    };
    let write_len = pixels
        .len()
        .min(usize::try_from(surface.size).unwrap_or(usize::MAX));

    // The title may have destroyed the image during the conversion.
    let _writes = gsv_state.native_image_writes.read();
    {
        let mut images = gsv_state.native_images.lock();
        let Some(img) = images
            .get_mut(&handle)
            .filter(|img| (img.cpu_va, img.size) == (surface.cpu_va, surface.size))
        else {
            return;
        };
        img.width = i32::try_from(fw).unwrap_or(img.width);
        img.height = i32::try_from(fh).unwrap_or(img.height);
        drop(images);
    }
    if write_len > 0 {
        write_gsv_guest_memory(bridge, surface.cpu_va, &pixels[..write_len]);
    }
}

/// A studio black (`Y = 16, UV = 128`) NV12 picture, shown in place of a movie that
/// cannot be decoded.
fn black_video_frame(width: u32, height: u32, pts_us: u64) -> GsvDecodedFrame {
    // The size comes from the title.
    let (width, height) = (width.clamp(1, 8192), height.clamp(1, 8192));
    let (w, h) = (width as usize, height as usize);
    let y_stride = (w + 63) & !63;
    let uv_offset = (y_stride * h + 0xfff) & !0xfff;
    let mut nv12 = vec![16u8; uv_offset];
    nv12.resize(uv_offset + y_stride * h.div_ceil(2), 128);
    GsvDecodedFrame {
        width,
        height,
        nv12,
        pts_us,
        is_keyframe: true,
    }
}

/// Decode `pkt`, and drain the decoder if it ends the stream. Without a decoder each
/// packet yields a black picture, so that the title still gets to the end of the movie
/// instead of waiting forever. Returns the pictures and whether the stream ended.
fn decode_video_packet(
    decoder: Option<&mut (dyn GsvVideoDecoderBackend + 'static)>,
    pkt: &PendingVideoPacket,
    width: u32,
    height: u32,
) -> (Vec<GsvDecodedFrame>, bool) {
    let is_last = (pkt.flags & 1) != 0 || pkt.data.is_empty();
    let mut frames = Vec::new();
    match decoder {
        Some(dec) => {
            if !pkt.data.is_empty() {
                frames = dec.decode(&pkt.data, pkt.pts_us);
            }
            if is_last {
                frames.extend(dec.flush());
            }
        }
        None if !pkt.data.is_empty() => frames.push(black_video_frame(width, height, pkt.pts_us)),
        None => {}
    }
    (frames, is_last)
}

/// Paces black pictures by their timestamps. A real decoder takes its time, but without
/// one the title would rush through the movie.
#[derive(Default)]
struct BlackFrameClock {
    /// When the picture with this timestamp was due.
    start: Option<(std::time::Instant, u64)>,
}

impl BlackFrameClock {
    /// Longest time between two pictures, in case the timestamps jump.
    const MAX_WAIT: std::time::Duration = std::time::Duration::from_millis(100);

    /// When to output the picture at `pts_us`, if it is ready at `now`.
    fn due(&mut self, pts_us: u64, now: std::time::Instant) -> std::time::Instant {
        let due = self.start.and_then(|(start, start_pts_us)| {
            let elapsed = pts_us.checked_sub(start_pts_us)?;
            start.checked_add(std::time::Duration::from_micros(elapsed))
        });
        let out = due.map_or(now, |due| due.clamp(now, now + Self::MAX_WAIT));
        // Start over at the first picture, when the timestamps jump, and after a pause.
        if due.is_none_or(|due| due > out || out.duration_since(due) > Self::MAX_WAIT) {
            self.start = Some((out, pts_us));
        }
        out
    }
}

fn log_vdec_decoded(
    gsv_state: &GsvSharedState,
    frames_output: u64,
    handle: u32,
    frame: &GsvDecodedFrame,
    decode_us: u128,
    pending_pkts: usize,
) {
    if !vdec_trace_enabled() || !(frames_output <= 5 || frames_output % 30 == 0) {
        return;
    }
    let y_len = (((frame.width + 63) & !63) as usize)
        .saturating_mul(frame.height as usize)
        .min(frame.nv12.len());
    let mut sum = 0u64;
    let mut cnt = 0u64;
    let mut y_max = 0u8;
    for &b in frame.nv12[..y_len].iter().step_by(64) {
        sum += u64::from(b);
        cnt += 1;
        if b > y_max {
            y_max = b;
        }
    }
    let y_avg = sum.checked_div(cnt).unwrap_or(0);
    let (va, sz) = gsv_state
        .native_images
        .lock()
        .get(&handle)
        .map_or((0, 0), |i| (i.cpu_va, i.size));
    eprintln!(
        "[gsv-vdec] Decoded #{frames_output} handle={handle:#x} va={va:#x}(sz={sz:#x}) {}x{} pts_us={} y_avg={y_avg} y_max={y_max} dec_us={decode_us} pending_pkts={pending_pkts}",
        frame.width, frame.height, frame.pts_us
    );
}

/// Commit an in-flight `WorkerAction::EmitEos` if `epoch` still matches
/// `st.flush_gen` and the worker is not shutting down; otherwise return the
/// unsignaled `(handle, thresh)` slot back to `queued_slots` without pushing
/// a stale EOS frame or advancing the hardware syncpoint. If the slot was unbound
/// in the meantime, the next one gets the EOS.
fn commit_vdec_eos(
    shared: &VDecWorkerShared,
    handle: u32,
    thresh: u32,
    width: u32,
    height: u32,
    last_pts_us: u64,
    epoch: u64,
) -> bool {
    let committed = {
        let mut st = shared.inner.lock();
        if st.flush_gen != epoch || st.shutdown {
            st.return_slot(handle, thresh);
            return false;
        }
        let bound = st.finish_slot();
        if bound {
            st.completed_frames.push_back(CompletedVDecFrame {
                handle,
                width,
                height,
                pts_us: last_pts_us,
                is_eos: true,
            });
        } else {
            st.eos_signaled = false;
        }
        bound
    };
    shared.cvar.notify_all();
    if committed && vdec_trace_enabled() {
        eprintln!(
            "[gsv-vdec] EOS signaled on handle={handle:#x} thresh={thresh} last_pts_us={last_pts_us}"
        );
    }
    // The oldest fence, so releasing that of an unbound slot completes no other.
    advance_vdec_syncpt(&shared.gsv_state, shared.syncpt_id, thresh);
    committed
}

/// Write `frame` to the slot `(handle, thresh)` and complete it, unless Flush/Stop
/// discards the picture (see [`commit_vdec_eos`]).
fn emit_vdec_frame(
    shared: &VDecWorkerShared,
    frame: GsvDecodedFrame,
    (handle, thresh): (u32, u32),
    output_format: u32,
    epoch: u64,
    decode_us: u128,
    rgba_scratch: &mut Vec<u8>,
) {
    write_decoded_frame_to_guest(
        &shared.gsv_state,
        handle,
        output_format,
        &frame,
        rgba_scratch,
    );
    let mut st = shared.inner.lock();
    if st.movie_frames == 0 {
        // Give the guest player thread time to finish filling the decoder input
        // queue and park in its event wait loop before the very first frame's
        // format-change and output-available events fire back-to-back. Using
        // `wait_for` wakes immediately on Flush/Stop/Shutdown so a flushed frame
        // can never signal a stale syncpoint.
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(25);
        while st.flush_gen == epoch
            && !st.shutdown
            && st.in_flight_slot.as_ref().is_none_or(|slot| !slot.unbound)
        {
            let now = std::time::Instant::now();
            if now >= deadline {
                break;
            }
            let _ = shared.cvar.wait_for(&mut st, deadline - now);
        }
    }
    if st.flush_gen != epoch || st.shutdown {
        st.return_slot(handle, thresh);
        return;
    }
    if !st.finish_slot() {
        // The next slot gets the picture.
        st.decoded_frames.push_front(frame);
        drop(st);
        shared.cvar.notify_all();
        advance_vdec_syncpt(&shared.gsv_state, shared.syncpt_id, thresh);
        return;
    }
    st.frames_output = st.frames_output.saturating_add(1);
    st.movie_frames = st.movie_frames.saturating_add(1);
    if let Some(max_f) = std::env::var("RYUJINX_VDEC_MAX_FRAMES")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
    {
        if max_f > 0 && st.movie_frames >= max_f {
            st.pending_packets.clear();
            st.decoded_frames.clear();
            st.eos_reached = true;
        }
    }
    st.last_pts_us = frame.pts_us;
    let frames_out = st.frames_output;
    let pending_pkts = st.pending_packets.len();
    st.completed_frames.push_back(CompletedVDecFrame {
        handle,
        width: frame.width,
        height: frame.height,
        pts_us: frame.pts_us,
        is_eos: false,
    });
    drop(st);
    shared.cvar.notify_all();
    log_vdec_decoded(
        &shared.gsv_state,
        frames_out,
        handle,
        &frame,
        decode_us,
        pending_pkts,
    );
    advance_vdec_syncpt(&shared.gsv_state, shared.syncpt_id, thresh);
}

/// Dedicated background decode worker emulating Switch 2 NVDEC hardware:
/// `VDec::109 Decode` returns immediately without blocking guest threads for
/// 30-45 ms per frame, and frame #1 syncpoint completion arrives asynchronously
/// after the caller returns to its event wait loop.
#[allow(clippy::too_many_lines, clippy::significant_drop_tightening)]
fn vdec_worker_loop(shared: &VDecWorkerShared) {
    let mut decoder: Option<Box<dyn GsvVideoDecoderBackend>> = None;
    let mut black_clock = BlackFrameClock::default();
    let mut rgba_scratch = Vec::new();
    let mut decode_us = 0;
    loop {
        enum WorkerAction {
            DecodePacket(PendingVideoPacket, u32, u32, u64),
            EmitFrame(GsvDecodedFrame, (u32, u32), u32, u64),
            EmitEos(u32, u32, u32, u32, u64, u64),
        }

        let action = {
            let mut st = shared.inner.lock();
            loop {
                if let Some(new_dec) = st.pending_decoder.take() {
                    decoder = new_dec;
                    black_clock = BlackFrameClock::default();
                    st.reset_decoder = false;
                }
                if st.reset_decoder {
                    st.reset_decoder = false;
                    black_clock = BlackFrameClock::default();
                    if let Some(ref mut dec) = decoder {
                        dec.reset();
                    }
                }
                if st.flushed_gen != st.flush_gen {
                    st.flushed_gen = st.flush_gen;
                    shared.cvar.notify_all();
                }
                if st.shutdown {
                    return;
                }
                if st.started && !st.queued_slots.is_empty() {
                    let epoch = st.flush_gen;
                    if let Some(frame) = st.decoded_frames.pop_front() {
                        if let Some(slot) = st.take_slot() {
                            st.in_flight_decodes += 1;
                            break WorkerAction::EmitFrame(frame, slot, st.output_format, epoch);
                        }
                    } else if st.eos_reached && !st.eos_signaled {
                        // Before the packets of the next loop of the movie.
                        if let Some((handle, thresh)) = st.take_slot() {
                            st.in_flight_decodes += 1;
                            st.eos_signaled = true;
                            break WorkerAction::EmitEos(
                                handle,
                                thresh,
                                st.width,
                                st.height,
                                st.last_pts_us,
                                epoch,
                            );
                        }
                    } else if let Some(pkt) = st.pending_packets.pop_front() {
                        st.in_flight_decodes += 1;
                        if !pkt.data.is_empty() {
                            // A title that loops a movie just keeps sending packets after EOS.
                            st.eos_reached = false;
                            st.eos_signaled = false;
                        }
                        st.update_input_event();
                        break WorkerAction::DecodePacket(pkt, st.width, st.height, epoch);
                    }
                }
                shared.cvar.wait(&mut st);
            }
        };

        match action {
            WorkerAction::DecodePacket(pkt, width, height, epoch) => {
                let t0 = std::time::Instant::now();
                let (frames, is_last) =
                    decode_video_packet(decoder.as_deref_mut(), &pkt, width, height);
                decode_us = t0.elapsed().as_micros();
                let mut st = shared.inner.lock();
                if decoder.is_none() && !frames.is_empty() {
                    let due = black_clock.due(pkt.pts_us, t0);
                    while st.flush_gen == epoch && !st.shutdown {
                        let now = std::time::Instant::now();
                        if now >= due {
                            break;
                        }
                        let _ = shared.cvar.wait_for(&mut st, due - now);
                    }
                }
                if st.flush_gen == epoch && !st.shutdown {
                    st.decoded_frames.extend(frames);
                    st.eos_reached |= is_last;
                }
            }
            WorkerAction::EmitFrame(frame, slot, out_fmt, epoch) => {
                emit_vdec_frame(
                    shared,
                    frame,
                    slot,
                    out_fmt,
                    epoch,
                    decode_us,
                    &mut rgba_scratch,
                );
            }
            WorkerAction::EmitEos(handle, thresh, width, height, last_pts_us, epoch) => {
                commit_vdec_eos(shared, handle, thresh, width, height, last_pts_us, epoch);
            }
        }
        shared.inner.lock().in_flight_decodes -= 1;
        shared.cvar.notify_all();
    }
}

/// TIPC `VideoDecoderSession` vended by `GsvVideoDecoderCreatorSession::CreateVideoDecoderSession`.
#[allow(clippy::struct_excessive_bools)]
pub struct GsvVideoDecoderSession {
    state: Arc<GsvSharedState>,
    codec: Option<GsvVideoCodec>,
    /// `VideoDecoderOutputFormat` (`0` = NV12, `2` = block-linear RGBA8).
    output_format: u32,
    /// Scratch buffer reused for Ampere block-linear RGBA8 conversion (sync fallback).
    rgba_scratch: Vec<u8>,
    /// Synchronous decoder used only when `syncpoints` are absent (unit tests).
    sync_decoder: Option<Box<dyn GsvVideoDecoderBackend>>,
    /// Async background worker active whenever hardware syncpoints are present.
    worker: Option<(Arc<VDecWorkerShared>, std::thread::JoinHandle<()>)>,
    width: u32,
    height: u32,
    syncpt_id: usize,
    fence_tail: u32,
    started: bool,
    bound_frames: Vec<u32>,
    queued_slots: std::collections::VecDeque<(u32, u32)>,
    pending_packets: std::collections::VecDeque<PendingVideoPacket>,
    decoded_frames: std::collections::VecDeque<GsvDecodedFrame>,
    completed_frames: std::collections::VecDeque<CompletedVDecFrame>,
    last_pts_us: u64,
    packets_received: u64,
    frames_output: u64,
    movie_frames: u64,
    eos_reached: bool,
    eos_signaled: bool,
    /// The missing decoder has been reported.
    warned_no_decoder: bool,
    input_event: ServiceEvent,
    pending_move_events: Vec<ServiceEvent>,
}

impl Drop for GsvVideoDecoderSession {
    fn drop(&mut self) {
        if let Some((shared, handle)) = self.worker.take() {
            {
                let mut st = shared.inner.lock();
                st.shutdown = true;
                st.flush_gen = st.flush_gen.wrapping_add(1);
            }
            shared.cvar.notify_all();
            let _ = handle.join();
        }
        // Release any waiters parked on previously vended output fences so
        // tearing down a video session never strands guest or GPU syncpoint waits.
        if self.fence_tail != 0 {
            self.advance_syncpt_to(self.fence_tail);
        }
    }
}

/// Maximum compressed video packets queued before clearing `input_event`
/// (hardware backpressure matching NVDEC's shallow input FIFO so demuxer
/// threads finish filling input slots and park in their event loop).
const MAX_PENDING_VIDEO_PACKETS: usize = 4;

/// Horizon result returned by `VDec::213 GetFrame` when no completed frame
/// exists (`vi` module 114, `IllegalOperation` / no frame available). Returning
/// `Result = 0` with `handle = 0` causes guest `yoshi_sdk` /
/// `multimedia_compat_nx` to look up handle `0` (`NULL`) and crash in
/// `memcpy(dst, NULL, 1)`, and any other handle would be a surface whose
/// content does not belong to the reported timestamp.
const VDEC_NO_FRAME_AVAILABLE: u32 = result(114, 1);

/// How long `VDec::213 GetFrame` waits for a frame that is being decoded.
const VDEC_GET_FRAME_WAIT: std::time::Duration = std::time::Duration::from_millis(40);

impl GsvVideoDecoderSession {
    fn new(state: Arc<GsvSharedState>) -> Self {
        let input_event = ServiceEvent::new();
        input_event.signal();
        let syncpt_id = state.alloc_vdec_syncpt();
        let has_sp = state
            .bridge
            .as_ref()
            .is_some_and(|b| b.syncpoints.is_some());
        let fence_tail = state
            .bridge
            .as_ref()
            .and_then(|b| b.syncpoints.as_ref())
            .and_then(|sp| sp.read(syncpt_id))
            .unwrap_or(0);
        let worker = if has_sp {
            let shared = Arc::new(VDecWorkerShared {
                gsv_state: Arc::clone(&state),
                syncpt_id,
                inner: Mutex::new(VDecWorkerState {
                    started: false,
                    shutdown: false,
                    flush_gen: 0,
                    flushed_gen: 0,
                    reset_decoder: false,
                    pending_decoder: None,
                    output_format: 0,
                    width: 1920,
                    height: 1080,
                    queued_slots: std::collections::VecDeque::new(),
                    pending_packets: std::collections::VecDeque::new(),
                    decoded_frames: std::collections::VecDeque::new(),
                    completed_frames: std::collections::VecDeque::new(),
                    in_flight_decodes: 0,
                    in_flight_slot: None,
                    last_pts_us: 0,
                    frames_output: 0,
                    movie_frames: 0,
                    eos_reached: false,
                    eos_signaled: false,
                    input_event: input_event.clone(),
                }),
                cvar: Condvar::new(),
            });
            let worker_shared = Arc::clone(&shared);
            let join = std::thread::Builder::new()
                .name(format!("gsv-vdec-{syncpt_id}"))
                .spawn(move || vdec_worker_loop(&worker_shared))
                .ok();
            join.map(|j| (shared, j))
        } else {
            None
        };
        Self {
            state,
            codec: None,
            output_format: 0,
            rgba_scratch: Vec::new(),
            sync_decoder: None,
            worker,
            width: 1920,
            height: 1080,
            syncpt_id,
            fence_tail,
            started: false,
            bound_frames: Vec::new(),
            queued_slots: std::collections::VecDeque::new(),
            pending_packets: std::collections::VecDeque::new(),
            decoded_frames: std::collections::VecDeque::new(),
            completed_frames: std::collections::VecDeque::new(),
            last_pts_us: 0,
            packets_received: 0,
            frames_output: 0,
            movie_frames: 0,
            eos_reached: false,
            eos_signaled: false,
            warned_no_decoder: false,
            input_event,
            pending_move_events: Vec::new(),
        }
    }

    fn update_input_event(&self) {
        if let Some((ref shared, _)) = self.worker {
            shared.inner.lock().update_input_event();
        } else if self.pending_packets.len() < MAX_PENDING_VIDEO_PACKETS {
            self.input_event.signal();
        } else {
            self.input_event.clear();
        }
    }

    fn has_syncpoints(&self) -> bool {
        self.state
            .bridge
            .as_ref()
            .is_some_and(|b| b.syncpoints.is_some())
    }

    /// Synchronously flush and drain any in-flight decode on the worker thread
    /// with a bounded timeout so a crashed worker can never deadlock teardown.
    #[allow(clippy::unused_self)]
    fn sync_worker_barrier(&self, shared: &VDecWorkerShared, target_gen: u64) {
        shared.cvar.notify_all();
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(250);
        let mut st = shared.inner.lock();
        while st.flushed_gen != target_gen && !st.shutdown {
            let now = std::time::Instant::now();
            if now >= deadline {
                tracing::warn!("gsv vdec sync_worker_barrier timed out waiting for decode worker");
                break;
            }
            let _ = shared.cvar.wait_for(&mut st, deadline - now);
        }
    }

    /// Allocate the next unsignaled 16-byte `nn::gs::NativeSyncHandle` fence
    /// for `handle` (`VDec::311` / `VDec::314`) and enqueue `(handle, thresh)`
    /// for completion when a decoded frame is written to it.
    fn alloc_output_fence(&mut self, handle: u32) -> Vec<u8> {
        let mut out = vec![0u8; 32];
        if self.has_syncpoints() {
            self.fence_tail = self.fence_tail.wrapping_add(1);
            let thresh = self.fence_tail;
            if let Some((ref shared, _)) = self.worker {
                shared.inner.lock().queued_slots.push_back((handle, thresh));
                shared.cvar.notify_all();
            } else {
                self.queued_slots.push_back((handle, thresh));
            }
            #[allow(clippy::cast_possible_truncation)]
            let raw_id = !(self.syncpt_id as u32);
            out[0..4].copy_from_slice(&raw_id.to_le_bytes());
            out[4..8].copy_from_slice(&0u32.to_le_bytes());
            out[8..16].copy_from_slice(&u64::from(thresh).to_le_bytes());
        } else {
            self.queued_slots.push_back((handle, 0));
        }
        out
    }

    fn advance_syncpt_to(&self, threshold: u32) {
        advance_vdec_syncpt(&self.state, self.syncpt_id, threshold);
    }

    fn init_codec(&mut self, raw_codec_id: u32, output_format: u32) {
        VDEC_FMT2_ACTIVE.store(output_format == 2, Ordering::Release);
        let codec = GsvVideoCodec::from_raw(raw_codec_id);
        self.codec = codec;
        self.output_format = output_format;
        self.started = false;
        let new_decoder = codec.and_then(|c| {
            self.state
                .bridge
                .as_ref()
                .and_then(|b| b.video_decoder_factory.as_ref())
                .and_then(|factory| factory(c))
        });
        let backend_ready = new_decoder.is_some();
        if !backend_ready && !self.warned_no_decoder {
            self.warned_no_decoder = true;
            tracing::warn!(
                codec_id = raw_codec_id,
                codec = ?codec,
                "no video decoder for this GSV stream, it plays as black frames"
            );
        }
        if let Some((ref shared, _)) = self.worker {
            let epoch = {
                let mut st = shared.inner.lock();
                st.started = false;
                st.output_format = output_format;
                st.flush_gen = st.flush_gen.wrapping_add(1);
                st.pending_decoder = Some(new_decoder);
                st.pending_packets.clear();
                st.decoded_frames.clear();
                st.completed_frames.clear();
                st.eos_reached = false;
                st.eos_signaled = false;
                st.update_input_event();
                st.flush_gen
            };
            self.sync_worker_barrier(shared, epoch);
        } else {
            self.pending_packets.clear();
            self.decoded_frames.clear();
            self.completed_frames.clear();
            self.eos_reached = false;
            self.eos_signaled = false;
            self.sync_decoder = new_decoder;
        }
        if vdec_trace_enabled() {
            eprintln!(
                "[gsv-vdec] init codec_id={raw_codec_id} -> {:?} out_fmt={output_format} backend_ready={backend_ready} syncpt={}",
                self.codec, self.syncpt_id
            );
        }
    }

    fn pump_until_frame(&mut self) {
        // EOS goes out before the packets of the next loop of the movie.
        while self.decoded_frames.is_empty() && (!self.eos_reached || self.eos_signaled) {
            let Some(pkt) = self.pending_packets.pop_front() else {
                break;
            };
            let (frames, is_last) = decode_video_packet(
                self.sync_decoder.as_deref_mut(),
                &pkt,
                self.width,
                self.height,
            );
            self.decoded_frames.extend(frames);
            if !pkt.data.is_empty() {
                self.eos_reached = false;
                self.eos_signaled = false;
            }
            self.eos_reached |= is_last;
        }
    }

    /// Paint `handle`'s surface black.
    fn blacken_surface(&self, handle: u32) {
        let Some(bridge) = self.state.bridge.as_ref() else {
            return;
        };
        let _writes = self.state.native_image_writes.read();
        let img = self.state.native_images.lock().get(&handle).copied();
        if let Some(img) = img {
            write_black_video_surface(
                bridge,
                img,
                self.width,
                self.height,
                matches!(self.output_format, 1 | 2),
            );
        }
    }

    /// Paint the surfaces the decoder is going to write to next black, when
    /// Flush/Stop discarded the pictures for them. Those with a completed frame, those
    /// the title has not released yet, and those on screen keep their picture.
    fn blacken_queued_surfaces(&self) {
        let handles: Vec<u32> = {
            let worker_state = self.worker.as_ref().map(|(shared, _)| shared.inner.lock());
            let (queued, completed) = worker_state
                .as_ref()
                .map_or((&self.queued_slots, &self.completed_frames), |st| {
                    (&st.queued_slots, &st.completed_frames)
                });
            queued
                .iter()
                .map(|&(handle, _)| handle)
                .filter(|&handle| completed.iter().all(|frame| frame.handle != handle))
                .collect()
        };
        for handle in handles {
            if !self.state.is_on_screen(handle) {
                self.blacken_surface(handle);
            }
        }
    }

    /// Write one decoded NV12 frame into `handle`'s guest surface and return
    /// its `CompletedVDecFrame` metadata (synchronous fallback path).
    fn write_decoded_frame(
        &mut self,
        handle: u32,
        frame: &GsvDecodedFrame,
        decode_us: u128,
    ) -> CompletedVDecFrame {
        self.frames_output = self.frames_output.saturating_add(1);
        self.movie_frames = self.movie_frames.saturating_add(1);
        if let Some(max_f) = std::env::var("RYUJINX_VDEC_MAX_FRAMES")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
        {
            if max_f > 0 && self.movie_frames >= max_f {
                self.pending_packets.clear();
                self.decoded_frames.clear();
                self.eos_reached = true;
            }
        }
        self.last_pts_us = frame.pts_us;
        write_decoded_frame_to_guest(
            &self.state,
            handle,
            self.output_format,
            frame,
            &mut self.rgba_scratch,
        );
        log_vdec_decoded(
            &self.state,
            self.frames_output,
            handle,
            frame,
            decode_us,
            self.pending_packets.len(),
        );
        CompletedVDecFrame {
            handle,
            width: frame.width,
            height: frame.height,
            pts_us: frame.pts_us,
            is_eos: false,
        }
    }

    /// Fill any queued output slots that have decoded pictures (or EOS) ready,
    /// writing NV12 to guest RAM and raising each slot's hardware syncpoint.
    fn pump_and_signal(&mut self) {
        if let Some((ref shared, _)) = self.worker {
            shared.cvar.notify_all();
            return;
        }
        if !self.started || !self.has_syncpoints() {
            return;
        }
        while self.fill_next_slot() {}
    }

    /// Complete the oldest queued output slot with the next picture, or with EOS after
    /// the last one. Returns `false` if there is neither (synchronous fallback path).
    fn fill_next_slot(&mut self) -> bool {
        if self.queued_slots.is_empty() {
            return false;
        }
        let t0 = std::time::Instant::now();
        self.pump_until_frame();
        let decode_us = t0.elapsed().as_micros();
        let frame = self.decoded_frames.pop_front();
        if frame.is_none() && (!self.eos_reached || self.eos_signaled) {
            return false;
        }
        let Some((handle, thresh)) = self.queued_slots.pop_front() else {
            return false;
        };
        let completed = if let Some(frame) = frame {
            self.write_decoded_frame(handle, &frame, decode_us)
        } else {
            self.eos_signaled = true;
            if vdec_trace_enabled() {
                eprintln!(
                    "[gsv-vdec] EOS signaled on handle={handle:#x} thresh={thresh} last_pts_us={}",
                    self.last_pts_us
                );
            }
            CompletedVDecFrame {
                handle,
                width: self.width,
                height: self.height,
                pts_us: self.last_pts_us,
                is_eos: true,
            }
        };
        self.completed_frames.push_back(completed);
        self.advance_syncpt_to(thresh);
        true
    }
}

impl IpcService for GsvVideoDecoderSession {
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
        gsv_trace("VDec", ctx);
        match ctx.command_id {
            // 3 GetInputEvent() -> handle<move> Event.
            3 => {
                self.update_input_event();
                self.pending_move_events.push(self.input_event.clone());
                ServiceReply::ok(vec![])
            }
            // 200 / 201 InitializeVideoDecoderWithTransferMemory(u64 tmem_size, u32 codec_id, u32 in_fmt, u32 out_fmt, u32 out_mode).
            200 | 201 => {
                let codec_id = read_u32(ctx.input, 8).unwrap_or(0);
                let out_fmt = read_u32(ctx.input, 16).unwrap_or(0);
                self.init_codec(codec_id, out_fmt);
                ServiceReply::ok(vec![])
            }
            // 210 InitializeVideoDecoderWithRemoteMemory(u32 codec_id, u32 in_fmt, u32 out_fmt, u32 out_mode).
            210 => {
                let codec_id = read_u32(ctx.input, 0).unwrap_or(0);
                let out_fmt = read_u32(ctx.input, 8).unwrap_or(0);
                self.init_codec(codec_id, out_fmt);
                ServiceReply::ok(vec![])
            }
            // 101 Configure(u32 width, u32 height, ...) -> u64 (rep_w=3).
            101 => {
                if let Some(w) = read_u32(ctx.input, 0).filter(|&v| v > 0) {
                    self.width = w;
                }
                if let Some(h) = read_u32(ctx.input, 4).filter(|&v| v > 0) {
                    self.height = h;
                }
                if let Some((ref shared, _)) = self.worker {
                    let mut st = shared.inner.lock();
                    st.width = self.width;
                    st.height = self.height;
                }
                ServiceReply::ok(vec![0u8; 8])
            }
            // 311 BindFrame(u32 image_handle, ...) -> 32 bytes (rep_w=9: Result + 16B syncpt fence).
            311 => {
                let out = if let Some(h) = read_u32(ctx.input, 0).filter(|&v| v != 0) {
                    if !self.bound_frames.contains(&h) {
                        self.bound_frames.push(h);
                    }
                    self.blacken_surface(h);
                    let fence = self.alloc_output_fence(h);
                    if vdec_trace_enabled() {
                        eprintln!(
                            "[gsv-vdec] BindFrame handle={h:#x} sp={} thresh={} bound={:?}",
                            self.syncpt_id, self.fence_tail, self.bound_frames
                        );
                    }
                    self.pump_and_signal();
                    fence
                } else {
                    vec![0u8; 32]
                };
                ServiceReply::ok(out)
            }
            // 212 UnbindFrame(u32 image_handle, ...) -> empty ok.
            212 => {
                if let Some(h) = read_u32(ctx.input, 0).filter(|&v| v != 0) {
                    self.bound_frames.retain(|&x| x != h);
                    if let Some((ref shared, _)) = self.worker {
                        let mut st = shared.inner.lock();
                        st.queued_slots.retain(|&(x, _)| x != h);
                        st.completed_frames.retain(|f| f.handle != h);
                        // The title may free the surface next, so let a write to it end.
                        let deadline =
                            std::time::Instant::now() + std::time::Duration::from_millis(250);
                        while let Some(slot) =
                            st.in_flight_slot.as_mut().filter(|slot| slot.handle == h)
                        {
                            slot.unbound = true;
                            shared.cvar.notify_all();
                            let now = std::time::Instant::now();
                            if now >= deadline {
                                break;
                            }
                            let _ = shared.cvar.wait_for(&mut st, deadline - now);
                        }
                    } else {
                        self.queued_slots.retain(|&(x, _)| x != h);
                        self.completed_frames.retain(|f| f.handle != h);
                    }
                }
                ServiceReply::ok(vec![])
            }
            // 314 ReleaseFrame / QueueOutputFrame(u32 image_handle, fence[16])
            //     -> 32 bytes (rep_w=9: Result + 16B syncpt fence).
            314 => {
                let out = if let Some(h) = read_u32(ctx.input, 0).filter(|&v| v != 0) {
                    // Honor incoming GPU `pre_fence` (`nn::gs::NativeSyncHandle` at
                    // `ctx.input[4..20]`: `!syncpt_id` at +4, reserved at +8, u64
                    // threshold at +12; falls back to legacy u32 threshold at +8 if +12 is 0)
                    // so the video decoder never overwrites a display/compositor surface
                    // while the GPU is still sampling it.
                    let raw_sp = read_u32(ctx.input, 4).unwrap_or(u32::MAX);
                    let pre_thresh64 = read_u64(ctx.input, 12)
                        .filter(|&v| v != 0)
                        .or_else(|| read_u32(ctx.input, 8).map(u64::from))
                        .unwrap_or(0);
                    #[allow(clippy::cast_possible_truncation)]
                    let pre_thresh = pre_thresh64 as u32;
                    if let Some(sp_idx) = decode_gsv_syncpt_id(raw_sp).filter(|_| pre_thresh != 0) {
                        if let Some(sp) = self
                            .state
                            .bridge
                            .as_ref()
                            .and_then(|b| b.syncpoints.as_ref())
                        {
                            if sp.wait(sp_idx, pre_thresh)
                                == crate::services::syncpoints::WaitResult::Pending
                            {
                                let pair = Arc::new((Mutex::new(false), Condvar::new()));
                                let pair_cb = Arc::clone(&pair);
                                if let Some(waiter) = sp.register_callback(
                                    sp_idx,
                                    pre_thresh,
                                    Box::new(move || {
                                        *pair_cb.0.lock() = true;
                                        pair_cb.1.notify_all();
                                    }),
                                ) {
                                    let mut done = pair.0.lock();
                                    if !*done {
                                        let _ = pair.1.wait_for(
                                            &mut done,
                                            std::time::Duration::from_millis(25),
                                        );
                                    }
                                    if !*done {
                                        sp.unregister_callback(sp_idx, waiter);
                                    }
                                }
                            }
                        }
                    }
                    if !self.bound_frames.contains(&h) {
                        self.bound_frames.push(h);
                    }
                    let fence = self.alloc_output_fence(h);
                    if vdec_trace_enabled() {
                        static REL_COUNT: AtomicU32 = AtomicU32::new(0);
                        static REL2_COUNT: AtomicU32 = AtomicU32::new(0);
                        let log_it = if self.output_format == 2 {
                            REL2_COUNT.fetch_add(1, Ordering::Relaxed) < 16
                        } else {
                            REL_COUNT.fetch_add(1, Ordering::Relaxed) < 8
                        };
                        if log_it {
                            let qlen = self
                                .worker
                                .as_ref()
                                .map_or(self.queued_slots.len(), |(s, _)| {
                                    s.inner.lock().queued_slots.len()
                                });
                            let pre_w0 = read_u32(ctx.input, 4).unwrap_or(0);
                            let pre_w1 = read_u32(ctx.input, 8).unwrap_or(0);
                            let pre_w2 = read_u32(ctx.input, 12).unwrap_or(0);
                            let pre_w3 = read_u32(ctx.input, 16).unwrap_or(0);
                            let sp3 = self
                                .state
                                .bridge
                                .as_ref()
                                .and_then(|b| b.syncpoints.as_ref())
                                .and_then(|s| s.read(3))
                                .unwrap_or(0);
                            let sp_me = self
                                .state
                                .bridge
                                .as_ref()
                                .and_then(|b| b.syncpoints.as_ref())
                                .and_then(|s| s.read(self.syncpt_id))
                                .unwrap_or(0);
                            eprintln!(
                                "[gsv-vdec] ReleaseFrame(fmt={}) handle={h:#x} sp={}({sp_me}) thresh={} sp3={sp3} queued={qlen} pre=[{pre_w0:#x},{pre_w1:#x},{pre_w2:#x},{pre_w3:#x}]",
                                self.output_format, self.syncpt_id, self.fence_tail
                            );
                        }
                    }
                    self.pump_and_signal();
                    self.update_input_event();
                    fence
                } else {
                    vec![0u8; 32]
                };
                ServiceReply::ok(out)
            }
            // 109 Decode / 400 Decode2(send_buf[0] = bitstream, u64 pts_us, u8 flags)
            //     -> u64 (rep_w=3).
            109 | 400 => {
                let pts_us = read_u64(ctx.input, 0).unwrap_or(0);
                let flags = ctx.input.get(8).copied().unwrap_or(0);
                let data = match (memory, ctx.request.send_buffers.first()) {
                    (Some(mem), Some(buf)) if buf.size > 0 => {
                        let len = usize::try_from(buf.size).unwrap_or(0).min(16 * 1024 * 1024);
                        mem.read(buf.address, len)
                    }
                    _ => ctx.request.send_data.first().cloned().unwrap_or_default(),
                };
                self.packets_received = self.packets_received.saturating_add(1);
                let queued_before = self
                    .worker
                    .as_ref()
                    .map_or(self.pending_packets.len(), |(s, _)| {
                        s.inner.lock().pending_packets.len()
                    });
                if vdec_trace_enabled()
                    && (self.packets_received <= 5
                        || self.packets_received % 300 == 0
                        || (flags & 1) != 0)
                {
                    let head: Vec<String> =
                        data.iter().take(8).map(|b| format!("{b:02x}")).collect();
                    eprintln!(
                        "[gsv-vdec] Decode #{} pts_us={pts_us} flags={flags:#x} len={} head=[{}] queued_pkts={queued_before}",
                        self.packets_received,
                        data.len(),
                        head.join(" ")
                    );
                }
                let pkt = PendingVideoPacket {
                    data,
                    pts_us,
                    flags,
                };
                if let Some((ref shared, _)) = self.worker {
                    {
                        let mut st = shared.inner.lock();
                        st.pending_packets.push_back(pkt);
                        st.update_input_event();
                    }
                    shared.cvar.notify_all();
                } else {
                    self.pending_packets.push_back(pkt);
                    self.pump_and_signal();
                    self.update_input_event();
                }
                ServiceReply::ok(vec![0u8; 8])
            }
            // 213 GetFrame() -> 64 bytes (rep_w=17):
            //   +0x00: u32 frame_handle, +0x04..+0x14: crop (l, t, r, b),
            //   +0x18: u64 timestamp_us (microseconds), +0x20: u8 flag.
            213 => {
                let completed = if let Some((ref shared, _)) = self.worker {
                    let deadline = std::time::Instant::now() + VDEC_GET_FRAME_WAIT;
                    let mut st = shared.inner.lock();
                    while st.completed_frames.is_empty() && st.output_expected() {
                        let now = std::time::Instant::now();
                        if now >= deadline {
                            break;
                        }
                        let _ = shared.cvar.wait_for(&mut st, deadline - now);
                    }
                    st.completed_frames.pop_front()
                } else {
                    // Without syncpoints nothing waits for a frame, so decode on demand.
                    if self.completed_frames.is_empty() {
                        self.fill_next_slot();
                    }
                    self.completed_frames.pop_front()
                };
                let Some(completed) = completed.filter(|c| c.handle != 0) else {
                    if vdec_trace_enabled() {
                        eprintln!(
                            "[gsv-vdec] GetFrame (empty) pkts_rx={} bound={:?}",
                            self.packets_received, self.bound_frames
                        );
                    }
                    self.update_input_event();
                    return ServiceReply::err(VDEC_NO_FRAME_AVAILABLE);
                };
                let mut out = vec![0u8; 64];
                out[0..4].copy_from_slice(&completed.handle.to_le_bytes());
                out[12..16].copy_from_slice(&completed.width.to_le_bytes());
                out[16..20].copy_from_slice(&completed.height.to_le_bytes());
                // `VDec::109 Decode` carries microseconds (`yoshi_sdk` divides `nn::TimeSpan` ns
                // by 1000 on input), whereas `VDec::213 GetFrame` returns `nn::TimeSpan`
                // nanoseconds directly at `+0x18` (`multimedia_compat_nx` divides by 1000).
                let pts_ns = completed.pts_us.saturating_mul(1_000);
                out[24..32].copy_from_slice(&pts_ns.to_le_bytes());
                out[32] = u8::from(completed.is_eos);
                if vdec_trace_enabled() && self.output_format == 2 {
                    static GF2_COUNT: AtomicU32 = AtomicU32::new(0);
                    let n = GF2_COUNT.fetch_add(1, Ordering::Relaxed);
                    if n < 16 || n % 60 == 0 {
                        eprintln!(
                            "[gsv-vdec] GetFrame(fmt=2) #{n} handle={:#x} {}x{} pts_us={} eos={}",
                            completed.handle,
                            completed.width,
                            completed.height,
                            completed.pts_us,
                            completed.is_eos
                        );
                    }
                }
                self.update_input_event();
                ServiceReply::ok(out)
            }
            // 8 Flush -> drain decoder queues while preserving unsignaled output slots.
            8 => {
                if let Some((ref shared, _)) = self.worker {
                    let (frames_out, epoch) = {
                        let mut st = shared.inner.lock();
                        let fo = st.frames_output;
                        st.flush_gen = st.flush_gen.wrapping_add(1);
                        st.reset_decoder = true;
                        st.pending_packets.clear();
                        st.decoded_frames.clear();
                        // Preserve any already-signaled `completed_frames` so a guest
                        // draining syncpoints completed prior to `Flush` via `GetFrame`
                        // always pops the real frame metadata instead of an empty fallback.
                        st.eos_reached = false;
                        st.eos_signaled = false;
                        st.movie_frames = 0;
                        st.input_event.signal();
                        (fo, st.flush_gen)
                    };
                    shared.cvar.notify_all();
                    self.sync_worker_barrier(shared, epoch);
                    if vdec_trace_enabled() {
                        let qlen = shared.inner.lock().queued_slots.len();
                        eprintln!(
                            "[gsv-vdec] cmd=8 Flush (pkts_rx={} frames_out={frames_out} queued_slots={qlen})",
                            self.packets_received
                        );
                    }
                } else {
                    if vdec_trace_enabled() {
                        eprintln!(
                            "[gsv-vdec] cmd=8 Flush (pkts_rx={} frames_out={} queued_slots={})",
                            self.packets_received,
                            self.frames_output,
                            self.queued_slots.len()
                        );
                    }
                    self.pending_packets.clear();
                    self.decoded_frames.clear();
                    // Preserve any already-signaled `completed_frames` (matching async path).
                    self.eos_reached = false;
                    self.eos_signaled = false;
                    self.movie_frames = 0;
                    if let Some(ref mut dec) = self.sync_decoder {
                        dec.reset();
                    }
                    self.input_event.signal();
                }
                self.blacken_queued_surfaces();
                ServiceReply::ok(vec![])
            }
            // 115 Finalize / 207 Stop -> halt playback and reset decoder state.
            115 | 207 => {
                self.started = false;
                if let Some((ref shared, _)) = self.worker {
                    let (frames_out, epoch) = {
                        let mut st = shared.inner.lock();
                        let fo = st.frames_output;
                        st.started = false;
                        st.flush_gen = st.flush_gen.wrapping_add(1);
                        st.reset_decoder = true;
                        st.pending_packets.clear();
                        st.decoded_frames.clear();
                        // Preserve any already-signaled `completed_frames` across `Stop`
                        // (matching `Flush`) so a guest draining syncpoints signaled prior
                        // to `Stop` via `GetFrame` pops the real frame metadata instead of
                        // falling through to an empty fallback.
                        if ctx.command_id == 115 {
                            st.completed_frames.clear();
                        }
                        st.eos_reached = false;
                        st.eos_signaled = false;
                        st.movie_frames = 0;
                        st.input_event.signal();
                        (fo, st.flush_gen)
                    };
                    if vdec_trace_enabled() {
                        eprintln!(
                            "[gsv-vdec] cmd={} reset (pkts_rx={} frames_out={frames_out})",
                            ctx.command_id, self.packets_received
                        );
                    }
                    self.sync_worker_barrier(shared, epoch);
                    self.blacken_queued_surfaces();
                    if ctx.command_id == 115 {
                        shared.inner.lock().queued_slots.clear();
                        if self.fence_tail != 0 {
                            self.advance_syncpt_to(self.fence_tail);
                        }
                    }
                } else {
                    if vdec_trace_enabled() {
                        eprintln!(
                            "[gsv-vdec] cmd={} reset (pkts_rx={} frames_out={})",
                            ctx.command_id, self.packets_received, self.frames_output
                        );
                    }
                    self.pending_packets.clear();
                    self.decoded_frames.clear();
                    if ctx.command_id == 115 {
                        self.completed_frames.clear();
                    }
                    self.blacken_queued_surfaces();
                    if ctx.command_id == 115 {
                        self.queued_slots.clear();
                        if self.fence_tail != 0 {
                            self.advance_syncpt_to(self.fence_tail);
                        }
                    }
                    self.eos_reached = false;
                    self.eos_signaled = false;
                    self.movie_frames = 0;
                    if let Some(ref mut dec) = self.sync_decoder {
                        dec.reset();
                    }
                    self.input_event.signal();
                }
                if ctx.command_id == 115 {
                    self.bound_frames.clear();
                }
                ServiceReply::ok(vec![])
            }
            // 6 Start / 108 -> begin decoding into queued output slots.
            6 | 108 => {
                self.started = true;
                if let Some((ref shared, _)) = self.worker {
                    let (qlen, plen) = {
                        let mut st = shared.inner.lock();
                        st.started = true;
                        st.eos_reached = false;
                        st.eos_signaled = false;
                        st.movie_frames = 0;
                        st.update_input_event();
                        (st.queued_slots.len(), st.pending_packets.len())
                    };
                    if vdec_trace_enabled() {
                        eprintln!(
                            "[gsv-vdec] cmd={} Start (queued_slots={qlen} pending_pkts={plen})",
                            ctx.command_id
                        );
                    }
                    shared.cvar.notify_all();
                } else {
                    self.eos_reached = false;
                    self.eos_signaled = false;
                    self.movie_frames = 0;
                    if vdec_trace_enabled() {
                        eprintln!(
                            "[gsv-vdec] cmd={} Start (queued_slots={} pending_pkts={})",
                            ctx.command_id,
                            self.queued_slots.len(),
                            self.pending_packets.len()
                        );
                    }
                    self.pump_and_signal();
                    self.update_input_event();
                }
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_move_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_move_events)
    }
}

/// TIPC `VideoEncoderCreatorSession` vended by `InitializeVideoEncoderContext*`.
pub struct GsvVideoEncoderCreatorSession {
    state: Arc<GsvSharedState>,
    pending_objects: Vec<Box<dyn IpcService>>,
}

impl GsvVideoEncoderCreatorSession {
    fn new(state: Arc<GsvSharedState>) -> Self {
        Self {
            state,
            pending_objects: Vec::new(),
        }
    }
}

impl IpcService for GsvVideoEncoderCreatorSession {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        gsv_trace("VEncCreator", ctx);
        match ctx.command_id {
            // 1 CreateVideoEncoderSession() -> VideoEncoderSession.
            1 => {
                self.pending_objects
                    .push(Box::new(GsvVideoDecoderSession::new(Arc::clone(
                        &self.state,
                    ))));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending_objects)
    }
}

/// TIPC `CameraSession` vended by `GsvUserSession::InitializeCameraContext` (cmd `602`).
pub struct GsvCameraSession {
    pending_move_events: Vec<ServiceEvent>,
}

impl GsvCameraSession {
    const fn new() -> Self {
        Self {
            pending_move_events: Vec::new(),
        }
    }
}

impl IpcService for GsvCameraSession {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        gsv_trace("Camera", ctx);
        match ctx.command_id {
            // Query / status / close stubs (no physical camera attached).
            0..=500 => ServiceReply::ok(vec![0u8; 16]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_move_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_move_events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::syncpoints::LocalSyncpoints;
    use crate::sf::hipc::HipcMessage;

    struct DummyMemory;

    impl AudioMemoryManager for DummyMemory {
        fn read(&self, _address: u64, dst: &mut [u8]) {
            dst.fill(0);
        }

        fn write(&self, _address: u64, _src: &[u8]) {}
    }

    fn syncpt_ctx<'a>(
        command_id: u32,
        input: &'a [u8],
        request: &'a HipcMessage,
    ) -> ServiceContext<'a> {
        ServiceContext {
            command_id,
            input,
            request,
        }
    }

    #[test]
    fn publish_syncpoint_updates_only_that_counter_in_the_value_table() {
        /// Flat guest RAM starting at address 0.
        struct FlatMemory(Mutex<Vec<u8>>);
        impl AudioMemoryManager for FlatMemory {
            fn read(&self, address: u64, dst: &mut [u8]) {
                let start = usize::try_from(address).unwrap();
                dst.copy_from_slice(&self.0.lock()[start..start + dst.len()]);
            }
            fn write(&self, address: u64, src: &[u8]) {
                let start = usize::try_from(address).unwrap();
                self.0.lock()[start..start + src.len()].copy_from_slice(src);
            }
        }
        const RO_VA: u64 = 0x2000;

        let syncpoints = Arc::new(LocalSyncpoints::new());
        let memory = Arc::new(FlatMemory(Mutex::new(vec![0; 0x4000])));
        let bridge = GsvBridge::new(
            None,
            Some(Arc::clone(&syncpoints) as Arc<dyn GpuSyncpoints>),
            Arc::clone(&memory) as Arc<dyn AudioMemoryManager>,
            None,
        );
        let (doorbell, ack) = (ServiceEvent::new(), ServiceEvent::new());
        bridge.register_syncpt_shm(0, RO_VA, doorbell, ack.clone());
        let counter = |id: u64| {
            let mut bytes = [0u8; 8];
            memory.read(RO_VA + 0x40 + id * 8, &mut bytes);
            u64::from_le_bytes(bytes)
        };

        syncpoints.increment(3);
        syncpoints.increment(4);
        bridge.publish_syncpoint(3);
        assert_eq!((counter(3), counter(4)), (1, 0));
        assert!(!ack.is_signaled(), "no doorbell was rung");

        bridge.publish_syncpoint(MAX_SYNCPOINTS);
        bridge.sync_syncpt_shms();
        assert_eq!((counter(3), counter(4)), (1, 1));
    }

    #[test]
    fn publish_syncpoint_value_uses_fast_single_binding_and_multi_fallback() {
        struct FlatMemory(Mutex<Vec<u8>>);
        impl AudioMemoryManager for FlatMemory {
            fn read(&self, address: u64, dst: &mut [u8]) {
                let start = usize::try_from(address).unwrap();
                dst.copy_from_slice(&self.0.lock()[start..start + dst.len()]);
            }
            fn write(&self, address: u64, src: &[u8]) {
                let start = usize::try_from(address).unwrap();
                self.0.lock()[start..start + src.len()].copy_from_slice(src);
            }
        }
        const RO_VA_1: u64 = 0x2000;
        const RO_VA_2: u64 = 0x6000;

        let syncpoints = Arc::new(LocalSyncpoints::new());
        let memory = Arc::new(FlatMemory(Mutex::new(vec![0; 0x8000])));
        let bridge = GsvBridge::new(
            None,
            Some(Arc::clone(&syncpoints) as Arc<dyn GpuSyncpoints>),
            Arc::clone(&memory) as Arc<dyn AudioMemoryManager>,
            None,
        );
        assert_eq!(bridge.fast_table.fast_ro_count.load(Ordering::Acquire), 0);
        // No bindings yet: harmless no-op.
        bridge.publish_syncpoint_value(3, 99);

        let read_counter = |base: u64, id: u64| {
            let mut bytes = [0u8; 8];
            memory.read(base + 0x40 + id * 8, &mut bytes);
            u64::from_le_bytes(bytes)
        };

        bridge.register_syncpt_shm(0, RO_VA_1, ServiceEvent::new(), ServiceEvent::new());
        assert_eq!(bridge.fast_table.fast_ro_count.load(Ordering::Acquire), 1);
        assert_eq!(
            bridge.fast_table.fast_ro_vas[0].load(Ordering::Acquire),
            RO_VA_1
        );
        bridge.publish_syncpoint_value(5, 42);
        assert_eq!(read_counter(RO_VA_1, 5), 42);
        assert_eq!(read_counter(RO_VA_1, 6), 0);

        // Registering a second SHM stays on the lock-free `SyncptShmFastTable`
        // (up to 4 SHMs) and updates both tables.
        bridge.register_syncpt_shm(0, RO_VA_2, ServiceEvent::new(), ServiceEvent::new());
        assert_eq!(bridge.fast_table.fast_ro_count.load(Ordering::Acquire), 2);
        assert_eq!(
            bridge.fast_table.fast_ro_vas[1].load(Ordering::Acquire),
            RO_VA_2
        );
        bridge.publish_syncpoint_value(5, 77);
        assert_eq!(read_counter(RO_VA_1, 5), 77);
        assert_eq!(read_counter(RO_VA_2, 5), 77);
        bridge.publish_syncpoint_value(MAX_SYNCPOINTS, 123);
    }

    #[test]
    fn syncpt_shm_fast_table_handles_up_to_four_lock_free_overflow_and_no_cycle() {
        struct FlatMemory(Mutex<Vec<u8>>);
        impl AudioMemoryManager for FlatMemory {
            fn read(&self, address: u64, dst: &mut [u8]) {
                let start = usize::try_from(address).unwrap();
                dst.copy_from_slice(&self.0.lock()[start..start + dst.len()]);
            }
            fn write(&self, address: u64, src: &[u8]) {
                let start = usize::try_from(address).unwrap();
                self.0.lock()[start..start + src.len()].copy_from_slice(src);
            }
        }
        let ro_vas: [u64; FAST_SYNCPT_SHM_CAP + 1] =
            std::array::from_fn(|i| 0x2000 + (i as u64) * 0x2000);

        let syncpoints = Arc::new(LocalSyncpoints::new());
        let memory = Arc::new(FlatMemory(Mutex::new(vec![
            0;
            (FAST_SYNCPT_SHM_CAP + 2)
                * 0x2000
        ])));
        let bridge = GsvBridge::new(
            None,
            Some(Arc::clone(&syncpoints) as Arc<dyn GpuSyncpoints>),
            Arc::clone(&memory) as Arc<dyn AudioMemoryManager>,
            None,
        );
        let read_counter = |base: u64, id: u64| {
            let mut bytes = [0u8; 8];
            memory.read(base + 0x40 + id * 8, &mut bytes);
            u64::from_le_bytes(bytes)
        };

        // Register `FAST_SYNCPT_SHM_CAP` (16) SHMs: all stay lock-free in `SyncptShmFastTable`.
        for (idx, &va) in ro_vas[..FAST_SYNCPT_SHM_CAP].iter().enumerate() {
            bridge.register_syncpt_shm(0, va, ServiceEvent::new(), ServiceEvent::new());
            assert_eq!(
                bridge.fast_table.fast_ro_count.load(Ordering::Acquire),
                u8::try_from(idx + 1).unwrap()
            );
            assert_eq!(
                bridge.fast_table.fast_ro_vas[idx].load(Ordering::Acquire),
                va
            );
        }
        assert!(bridge.fast_table.try_publish_fast(7, 111));
        for &va in &ro_vas[..FAST_SYNCPT_SHM_CAP] {
            assert_eq!(read_counter(va, 7), 111);
        }

        // Odd `sync_gen` forces `try_publish_fast` to return `false` so callers
        // fall back cleanly under `syncpt_shms.lock()`.
        {
            let _guard = SyncGenGuard::enter(&bridge.fast_table.sync_gen);
            assert!(!bridge.fast_table.try_publish_fast(7, 222));
        }

        // Registering one past `FAST_SYNCPT_SHM_CAP` overflows `fast_ro_count`
        // to `u8::MAX`, routing publishes through the locked fallback covering
        // all registered SHMs.
        bridge.register_syncpt_shm(
            0,
            ro_vas[FAST_SYNCPT_SHM_CAP],
            ServiceEvent::new(),
            ServiceEvent::new(),
        );
        assert_eq!(
            bridge.fast_table.fast_ro_count.load(Ordering::Acquire),
            FAST_SYNCPT_SHM_OVERFLOW
        );
        assert!(!bridge.fast_table.try_publish_fast(7, 333));
        bridge.publish_syncpoint_value(7, 333);
        for &va in &ro_vas {
            assert_eq!(read_counter(va, 7), 333);
        }

        // Zero reference cycles: dropping `bridge` while `syncpoints` still
        // holds the increment observer releases `GsvBridge` completely.
        let bridge_weak = Arc::downgrade(&bridge);
        drop(bridge);
        assert!(bridge_weak.upgrade().is_none());
    }

    #[test]
    fn register_syncpt_shm_deduplicates_ro_va_and_avoids_duplicate_writes() {
        struct CountingMemory {
            buf: Mutex<Vec<u8>>,
            write_calls: AtomicU64,
        }
        impl AudioMemoryManager for CountingMemory {
            fn read(&self, address: u64, dst: &mut [u8]) {
                let start = usize::try_from(address).unwrap();
                dst.copy_from_slice(&self.buf.lock()[start..start + dst.len()]);
            }
            fn write(&self, address: u64, src: &[u8]) {
                self.write_calls.fetch_add(1, Ordering::Relaxed);
                let start = usize::try_from(address).unwrap();
                self.buf.lock()[start..start + src.len()].copy_from_slice(src);
            }
        }

        const SHARED_RO_VA: u64 = 0x2000;
        const SECOND_RO_VA: u64 = 0x6000;
        let syncpoints = Arc::new(LocalSyncpoints::new());
        let memory = Arc::new(CountingMemory {
            buf: Mutex::new(vec![0; 0x1_0000]),
            write_calls: AtomicU64::new(0),
        });
        let bridge = GsvBridge::new(
            None,
            Some(Arc::clone(&syncpoints) as Arc<dyn GpuSyncpoints>),
            Arc::clone(&memory) as Arc<dyn AudioMemoryManager>,
            None,
        );

        // Register 40 sessions sharing 2 unique `ro_va` tables (> FAST_SYNCPT_SHM_CAP = 32
        // total bindings, but only 2 unique tables): must deduplicate `fast_ro_vas`
        // and stay on the lock-free fast path without overflowing.
        for i in 0..40usize {
            let ro_va = if (i & 1) == 0 {
                SHARED_RO_VA
            } else {
                SECOND_RO_VA
            };
            bridge.register_syncpt_shm(0, ro_va, ServiceEvent::new(), ServiceEvent::new());
        }
        assert_eq!(bridge.fast_table.fast_ro_count.load(Ordering::Acquire), 2);
        assert_eq!(
            bridge.fast_table.fast_ro_vas[0].load(Ordering::Acquire),
            SHARED_RO_VA
        );
        assert_eq!(
            bridge.fast_table.fast_ro_vas[1].load(Ordering::Acquire),
            SECOND_RO_VA
        );

        // Publishing one syncpoint value writes each unique `ro_va` exactly ONCE (2 writes, not 40).
        memory.write_calls.store(0, Ordering::Relaxed);
        assert!(bridge.fast_table.try_publish_fast(9, 555));
        assert_eq!(memory.write_calls.load(Ordering::Relaxed), 2);

        let mut bytes = [0u8; 8];
        memory.read(SHARED_RO_VA + 0x40 + 9 * 8, &mut bytes);
        assert_eq!(u64::from_le_bytes(bytes), 555);
        memory.read(SECOND_RO_VA + 0x40 + 9 * 8, &mut bytes);
        assert_eq!(u64::from_le_bytes(bytes), 555);
    }

    #[test]
    fn syncpt_failing_fence_triggers_off_core_defer_wait_and_clears_on_fire() {
        let syncpoints = Arc::new(LocalSyncpoints::new());
        let bridge = GsvBridge::new(
            None,
            Some(Arc::clone(&syncpoints) as Arc<dyn GpuSyncpoints>),
            Arc::new(DummyMemory),
            None,
        );
        let mut session = GsvSyncptSession::new(Some(bridge));
        let empty_req = HipcMessage::default();

        // Create wait slot 0 (returns moved ServiceEvent).
        let create_in = 0u32.to_le_bytes();
        let reply = session.dispatch(&syncpt_ctx(22, &create_in, &empty_req));
        assert_eq!(reply.result, 0);
        let events = session.take_pending_move_events();
        assert_eq!(events.len(), 1);
        let slot_ev = events[0].clone();
        assert!(slot_ev.is_signaled());

        let mut reg_in = Vec::with_capacity(17);
        reg_in.extend_from_slice(&0u32.to_le_bytes()); // slot 0
        reg_in.extend_from_slice(&(!1u32).to_le_bytes()); // raw_id = !1 -> syncpt 1
        reg_in.extend_from_slice(&3u64.to_le_bytes()); // threshold 3
        reg_in.push(0);

        // First two waits that time out / cancel do not defer-park yet.
        for _ in 0..2 {
            let r = session.dispatch(&syncpt_ctx(201, &reg_in, &empty_req));
            assert_eq!(r.result, 0);
            assert!(r.defer_wait_event.is_none());
            assert_eq!(r.defer_sleep_ns, 0);
            assert!(!slot_ev.is_signaled());

            let cancel = session.dispatch(&syncpt_ctx(202, &create_in, &empty_req));
            assert_eq!(cancel.result, 0);
            assert!(slot_ev.is_signaled());
        }

        // Third retry on the same (syncpt 1, thresh 3) activates off-core defer wait.
        let r3 = session.dispatch(&syncpt_ctx(201, &reg_in, &empty_req));
        assert_eq!(r3.result, 0);
        assert_eq!(r3.defer_wait_event.as_ref(), Some(&slot_ev));
        assert_eq!(r3.defer_sleep_ns, SYNCPT_FAILING_WAIT_CAP_NS);
        assert!(!slot_ev.is_signaled());

        // Advancing syncpoint 1 to 3 signals the wait event immediately.
        for _ in 0..3 {
            syncpoints.increment(1);
        }
        assert!(slot_ev.is_signaled());

        // Cancelling after firing clears failing history (no false failing state).
        let cancel_after = session.dispatch(&syncpt_ctx(202, &create_in, &empty_req));
        assert_eq!(cancel_after.result, 0);
        assert!(session.failing.is_empty());

        // Next threshold (4) starts fresh without deferring.
        let mut reg_next = Vec::with_capacity(17);
        reg_next.extend_from_slice(&0u32.to_le_bytes());
        reg_next.extend_from_slice(&(!1u32).to_le_bytes());
        reg_next.extend_from_slice(&4u64.to_le_bytes());
        reg_next.push(0);
        let r_next = session.dispatch(&syncpt_ctx(201, &reg_next, &empty_req));
        assert_eq!(r_next.result, 0);
        assert!(r_next.defer_wait_event.is_none());
    }

    #[test]
    fn display_106_returns_valid_bitmask_tier_for_4k_and_handheld() {
        let displays: SharedDisplay =
            Arc::new(Mutex::new(crate::services::display::DisplayManager::new()));
        displays.lock().set_switch2(true);
        displays.lock().set_docked(true);
        let mut session = GsvDisplaySession::new(Arc::clone(&displays), GsvSharedState::new(None));
        let empty_req = HipcMessage::default();

        // Switch 2 Docked (3840x2160) -> tier 8 (2160p, bit 7 set in 0x8b).
        let rep_4k = session.dispatch(&syncpt_ctx(106, &[], &empty_req));
        assert_eq!(rep_4k.result, 0);
        let tier_4k = u64::from_le_bytes(rep_4k.output[..8].try_into().unwrap());
        assert_eq!(tier_4k, 8);
        assert_ne!((0x8bu64 >> (tier_4k - 1)) & 1, 0);

        // Switch 2 Handheld (1920x1080) -> tier 2 (1080p, bit 1 set in 0x8b).
        displays.lock().set_docked(false);
        let rep_1080 = session.dispatch(&syncpt_ctx(106, &[], &empty_req));
        let tier_1080 = u64::from_le_bytes(rep_1080.output[..8].try_into().unwrap());
        assert_eq!(tier_1080, 2);
        assert_ne!((0x8bu64 >> (tier_1080 - 1)) & 1, 0);
    }

    /// Accepts display frames and holds on to their completion callbacks, like a
    /// GPU thread that has not presented them yet.
    #[derive(Default)]
    struct PresentingGpu {
        presents: Mutex<Vec<Arc<dyn Fn() + Send + Sync>>>,
    }

    impl std::fmt::Debug for PresentingGpu {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("PresentingGpu").finish_non_exhaustive()
        }
    }

    impl GpuChannelBackend for PresentingGpu {
        fn create_channel(&self) -> u64 {
            0
        }
        fn destroy_channel(&self, _channel: u64) {}
        fn create_address_space(&self) -> u64 {
            0
        }
        fn as_map(&self, _as_id: u64, _cpu_va: u64, _gpu_va: u64, _size: u64, _kind: u8) {}
        fn as_unmap(&self, _as_id: u64, _gpu_va: u64, _size: u64) {}
        fn bind_channel(&self, _channel: u64, _as_id: u64) {}
        fn push_entries(&self, _channel: u64, _entries: &[u64]) {}
        fn push_host_command_buffer(&self, _channel: u64, _words: &[u32]) {}
        fn signal_new_entries(&self) {}
        fn interrupt(&self) {}
        fn enqueue_display_frame(
            &self,
            _frame: DisplayFrameRequest,
            release: Arc<dyn Fn() + Send + Sync>,
        ) -> bool {
            self.presents.lock().push(release);
            true
        }
    }

    /// `Display::229` input presenting native image `image_handle`.
    fn present_input(image_handle: u32) -> Vec<u8> {
        let mut input = vec![0u8; 80];
        input[12..16].copy_from_slice(&image_handle.to_le_bytes());
        input
    }

    /// `Display::261` input binding the `Display::31` event of `slot` to `VSync`.
    fn bind_vsync_input(slot: u32) -> [u8; 12] {
        let mut input = [0u8; 12];
        input[8..].copy_from_slice(&slot.to_le_bytes());
        input
    }

    /// The event handed out by `Display::11`, `31` or `32`.
    fn acquire_event(session: &mut GsvDisplaySession, command_id: u32, slot: u32) -> ServiceEvent {
        let request = HipcMessage::default();
        let reply = session.dispatch(&syncpt_ctx(command_id, &slot.to_le_bytes(), &request));
        assert_eq!(reply.result, 0);
        session.take_pending_move_events().remove(0)
    }

    fn switch2_display(
        mode: ryujinx_common::configuration::VSyncMode,
    ) -> (
        SharedDisplay,
        Arc<crate::services::display::CompositorControl>,
    ) {
        use crate::services::display::{CompositorControl, DisplayManager, VsyncCompositor};
        let displays: SharedDisplay = Arc::new(Mutex::new(DisplayManager::new()));
        displays.lock().set_switch2(true);
        let control = Arc::new(CompositorControl::with_native_refresh_hz(
            mode,
            VsyncCompositor::SWITCH2_MAX_REFRESH_HZ,
            60,
            2.0,
        ));
        (displays, control)
    }

    #[test]
    fn display_229_pulses_vsync_on_completion_only_while_unbounded() {
        use ryujinx_common::configuration::VSyncMode;

        // No compositor thread here, so nothing else pulses VSync.
        let (displays, control) = switch2_display(VSyncMode::Unbounded);
        displays
            .lock()
            .set_compositor_control(Some(Arc::clone(&control)));
        let gpu = Arc::new(PresentingGpu::default());
        let bridge = GsvBridge::new(
            Some(Arc::clone(&gpu) as Arc<dyn GpuChannelBackend>),
            None,
            Arc::new(DummyMemory),
            None,
        );
        let state = GsvSharedState::new(Some(bridge));
        state.native_images.lock().insert(
            7,
            GsvNativeImage {
                cpu_va: 0x1000,
                size: 0x1000,
                width: 1920,
                height: 1080,
                gob_blocks_in_y: 16,
                color_format: 0,
            },
        );
        let mut session = GsvDisplaySession::new(Arc::clone(&displays), state);
        let empty_req = HipcMessage::default();

        // Two events linked to the display VSync, and two that report released frames.
        let vsync_261 = acquire_event(&mut session, 31, 0);
        session.dispatch(&syncpt_ctx(261, &bind_vsync_input(0), &empty_req));
        let vsync_32 = acquire_event(&mut session, 32, 0);
        let release_31 = acquire_event(&mut session, 31, 1);
        let release_11 = acquire_event(&mut session, 11, 0);
        let events = [vsync_261, vsync_32, release_31, release_11];
        let signaled = || events.each_ref().map(ServiceEvent::is_signaled);
        let frames_completed = || displays.lock().direct_frames_completed();

        for (round, (mode, paused)) in (0u64..).zip([
            (VSyncMode::Unbounded, false),
            (VSyncMode::Switch, false),
            (VSyncMode::Custom, false),
            (VSyncMode::Unbounded, true),
            (VSyncMode::Unbounded, false),
        ]) {
            control.set_vsync_mode(mode);
            control.set_paused(paused);
            let pulses_vsync = mode == VSyncMode::Unbounded && !paused;
            let expected = [pulses_vsync, pulses_vsync, true, true];

            events.iter().for_each(ServiceEvent::clear);
            let reply = session.dispatch(&syncpt_ctx(229, &present_input(7), &empty_req));
            assert_eq!(reply.result, 0);
            assert_eq!(signaled(), [false; 4], "the frame is not presented yet");
            assert_eq!(frames_completed(), round * 2);
            let done = gpu.presents.lock().remove(0);
            done();
            assert_eq!(signaled(), expected, "229, {mode:?}, paused: {paused}");
            assert_eq!(frames_completed(), round * 2 + 1);

            // A frame that cannot be presented completes right away.
            events.iter().for_each(ServiceEvent::clear);
            let reply = session.dispatch(&syncpt_ctx(228, &present_input(99), &empty_req));
            assert_eq!(reply.result, 0);
            assert_eq!(signaled(), expected, "228, {mode:?}, paused: {paused}");
            assert_eq!(frames_completed(), round * 2 + 2);
        }
    }

    #[test]
    fn display_261_is_idempotent_and_handles_bind_before_acquire() {
        use ryujinx_common::configuration::VSyncMode;

        let (displays, _) = switch2_display(VSyncMode::Switch);
        let mut session = GsvDisplaySession::new(Arc::clone(&displays), GsvSharedState::new(None));
        let empty_req = HipcMessage::default();
        let listeners = || displays.lock().vsync_listener_count();

        // Bound before `Display::31` hands the event out, and then twice more.
        let bind = bind_vsync_input(2);
        let reply = session.dispatch(&syncpt_ctx(261, &bind, &empty_req));
        assert_eq!(reply.result, 0);
        assert_eq!(listeners(), 1);
        let vsync = acquire_event(&mut session, 31, 2);
        for _ in 0..2 {
            let reply = session.dispatch(&syncpt_ctx(261, &bind, &empty_req));
            assert_eq!(reply.result, 0);
        }
        assert_eq!(listeners(), 1, "no duplicate listeners");
        vsync.clear();
        displays.lock().signal_all_vsync();
        assert!(vsync.is_signaled(), "the acquired event follows VSync");

        // `Display::201` signals the release events only.
        let release = acquire_event(&mut session, 31, 3);
        vsync.clear();
        release.clear();
        session.dispatch(&syncpt_ctx(201, &[0u8; 16], &empty_req));
        assert!(!vsync.is_signaled(), "registering a layer is no VSync");
        assert!(release.is_signaled());

        // Another slot gets its own listener.
        session.dispatch(&syncpt_ctx(261, &bind_vsync_input(3), &empty_req));
        assert_eq!(listeners(), 2);
        release.clear();
        session.dispatch(&syncpt_ctx(201, &[0u8; 16], &empty_req));
        assert!(!release.is_signaled(), "bound to VSync by now");
    }

    #[test]
    fn unbounded_switch2_title_outruns_the_native_refresh_rate() {
        use crate::services::display::VsyncCompositor;
        use ryujinx_common::configuration::VSyncMode;
        use std::time::{Duration, Instant};

        const FRAMES: u32 = 60;
        let (displays, control) = switch2_display(VSyncMode::Unbounded);
        let compositor =
            VsyncCompositor::start_for_displays_with_control(Arc::clone(&displays), control);
        let mut session = GsvDisplaySession::new(Arc::clone(&displays), GsvSharedState::new(None));
        let vsync = displays.lock().vsync_event();
        let empty_req = HipcMessage::default();
        let start = Instant::now();
        for _ in 0..FRAMES {
            vsync.clear();
            session.dispatch(&syncpt_ctx(229, &present_input(1), &empty_req));
            while !vsync.is_signaled() {
                assert!(
                    start.elapsed() < Duration::from_secs(5),
                    "VSync never pulsed"
                );
                std::thread::yield_now();
            }
        }
        let elapsed = start.elapsed();
        drop(compositor);
        // 60 frames take 1 s at 60 Hz and 500 ms at 120 Hz.
        assert!(
            elapsed < Duration::from_millis(250),
            "{FRAMES} frames took {elapsed:?}"
        );
    }

    /// `Display::228`/`229` input presenting native image 7 on `layer_handle`.
    fn layer_present_input(layer_handle: u64) -> Vec<u8> {
        let mut input = present_input(7);
        input[..8].copy_from_slice(&layer_handle.to_le_bytes());
        input
    }

    #[test]
    fn display_228_and_229_defer_the_reply_of_a_frame_ahead_of_vsync() {
        use ryujinx_common::configuration::VSyncMode;

        // No compositor thread here, so nothing else pulses VSync.
        let (displays, control) = switch2_display(VSyncMode::Switch);
        displays.lock().set_compositor_active(true);
        displays
            .lock()
            .set_compositor_control(Some(Arc::clone(&control)));
        let gpu = Arc::new(PresentingGpu::default());
        let bridge = GsvBridge::new(
            Some(Arc::clone(&gpu) as Arc<dyn GpuChannelBackend>),
            None,
            Arc::new(DummyMemory),
            None,
        );
        let state = GsvSharedState::new(Some(bridge));
        state.native_images.lock().insert(
            7,
            GsvNativeImage {
                cpu_va: 0x1000,
                size: 0x1000,
                width: 1920,
                height: 1080,
                gob_blocks_in_y: 16,
                color_format: 0,
            },
        );
        let mut session = GsvDisplaySession::new(Arc::clone(&displays), state);
        let empty_req = HipcMessage::default();
        // Presents a frame and returns the event its reply waits for, if any.
        let mut presented = 0;
        let mut present = |session: &mut GsvDisplaySession, command_id, layer_handle| {
            let input = layer_present_input(layer_handle);
            let reply = session.dispatch(&syncpt_ctx(command_id, &input, &empty_req));
            assert_eq!(reply.result, 0);
            assert_eq!(reply.output_bytes().len(), 24);
            assert_eq!(
                reply.output_bytes()[..8],
                6u64.to_le_bytes(),
                "all slots but the presented one are released"
            );
            presented += 1;
            assert_eq!(gpu.presents.lock().len(), presented, "enqueued first");
            assert_eq!(reply.defer_sleep_ns > 0, reply.defer_wait_event.is_some());
            assert!(reply.defer_timeout.is_none());
            reply.defer_wait_event
        };

        assert!(present(&mut session, 229, 1).is_none(), "first frame");
        assert!(present(&mut session, 228, 2).is_none(), "another layer");
        for command_id in [228, 229] {
            let waits = [1, 2]
                .map(|layer| present(&mut session, command_id, layer).expect("ahead of VSync"));
            assert!(waits.iter().all(|ev| !ev.is_signaled()));
            displays.lock().signal_all_vsync();
            assert!(waits.iter().all(ServiceEvent::is_signaled));
        }
        displays.lock().signal_all_vsync();
        assert!(present(&mut session, 229, 1).is_none(), "late frame");

        // Unregistering a layer forgets its last frame.
        session.dispatch(&syncpt_ctx(202, &1u64.to_le_bytes(), &empty_req));
        assert!(!session.layer_last_tick.contains_key(&1));
        assert!(session.layer_last_tick.contains_key(&2));
        assert!(present(&mut session, 229, 1).is_none());

        control.set_vsync_mode(VSyncMode::Unbounded);
        for _ in 0..3 {
            assert!(present(&mut session, 228, 1).is_none(), "unbounded");
            assert!(present(&mut session, 229, 1).is_none(), "unbounded");
        }
    }

    #[test]
    fn switch_vsync_caps_direct_frames_at_the_native_refresh_rate() {
        use crate::services::display::VsyncCompositor;
        use ryujinx_common::configuration::VSyncMode;
        use std::time::{Duration, Instant};

        const FRAMES: u32 = 32;
        let (displays, control) = switch2_display(VSyncMode::Switch);
        control.set_native_refresh_hz(VsyncCompositor::SWITCH2_DEFAULT_REFRESH_HZ);
        let _compositor =
            VsyncCompositor::start_for_displays_with_control(Arc::clone(&displays), control);
        let mut session = GsvDisplaySession::new(displays, GsvSharedState::new(None));
        let empty_req = HipcMessage::default();
        let start = Instant::now();
        for _ in 0..FRAMES {
            // A title that never waits for VSync itself, parked like the kernel does.
            let reply = session.dispatch(&syncpt_ctx(229, &layer_present_input(1), &empty_req));
            if let Some(ev) = reply.defer_wait_event {
                let parked = Instant::now();
                let timeout = Duration::from_nanos(reply.defer_sleep_ns);
                while !ev.is_signaled() && parked.elapsed() < timeout {
                    std::thread::sleep(Duration::from_micros(200));
                }
            }
        }
        // 32 frames span at least 30 intervals of 16.67 ms.
        let elapsed = start.elapsed();
        assert!(
            elapsed >= Duration::from_millis(490),
            "{FRAMES} frames took {elapsed:?}"
        );
    }

    struct StubVideoDecoder;

    impl GsvVideoDecoderBackend for StubVideoDecoder {
        fn decode(&mut self, _data: &[u8], pts_us: u64) -> Vec<GsvDecodedFrame> {
            vec![GsvDecodedFrame {
                width: 1280,
                height: 720,
                nv12: vec![16; 64],
                pts_us,
                is_keyframe: true,
            }]
        }

        fn flush(&mut self) -> Vec<GsvDecodedFrame> {
            Vec::new()
        }

        fn reset(&mut self) {}
    }

    fn bind_vdec_frame(session: &mut GsvVideoDecoderSession, handle: u32) -> u32 {
        let req = HipcMessage::default();
        let reply = session.dispatch(&syncpt_ctx(311, &handle.to_le_bytes(), &req));
        assert_eq!(reply.result, 0);
        let thresh = u64::from_le_bytes(reply.output_bytes()[8..16].try_into().unwrap());
        u32::try_from(thresh).unwrap()
    }

    #[test]
    fn vdec_emit_eos_dropped_when_flush_gen_advances_during_flush_or_stop() {
        let syncpoints = Arc::new(LocalSyncpoints::new());
        let bridge = GsvBridge::new(
            None,
            Some(Arc::clone(&syncpoints) as Arc<dyn GpuSyncpoints>),
            Arc::new(DummyMemory),
            None,
        );
        let mut session = GsvVideoDecoderSession::new(GsvSharedState::new(Some(bridge)));
        let empty_req = HipcMessage::default();

        let thresh1 = bind_vdec_frame(&mut session, 0x11);
        let _thresh2 = bind_vdec_frame(&mut session, 0x12);
        assert_eq!(session.dispatch(&syncpt_ctx(6, &[], &empty_req)).result, 0);

        let shared = Arc::clone(&session.worker.as_ref().expect("async worker").0);
        let sp_id = session.syncpt_id;
        assert_eq!(syncpoints.read(sp_id), Some(0));

        // Simulate `WorkerAction::EmitEos` dequeued before `cmd 8 Flush` advances `flush_gen`.
        let (slot_h, slot_t, stale_epoch) = {
            let mut st = shared.inner.lock();
            let (h, t) = st.queued_slots.pop_front().expect("bound slot");
            st.eos_reached = true;
            st.eos_signaled = true;
            (h, t, st.flush_gen)
        };
        assert_eq!((slot_h, slot_t), (0x11, thresh1));
        assert_eq!(session.dispatch(&syncpt_ctx(8, &[], &empty_req)).result, 0);
        assert!(
            !commit_vdec_eos(&shared, slot_h, slot_t, 1920, 1080, 123_456, stale_epoch),
            "stale EmitEos must be dropped after Flush"
        );
        assert_eq!(syncpoints.read(sp_id), Some(0));
        {
            let st = shared.inner.lock();
            assert!(st.completed_frames.is_empty());
            assert_eq!(st.queued_slots.front().copied(), Some((0x11, thresh1)));
        }

        // Simulate `WorkerAction::EmitEos` dequeued before `cmd 207 Stop` advances `flush_gen`.
        let (slot_h, slot_t, stale_epoch) = {
            let mut st = shared.inner.lock();
            let (h, t) = st.queued_slots.pop_front().expect("returned slot");
            st.eos_reached = true;
            st.eos_signaled = true;
            (h, t, st.flush_gen)
        };
        assert_eq!(
            session.dispatch(&syncpt_ctx(207, &[], &empty_req)).result,
            0
        );
        assert!(
            !commit_vdec_eos(&shared, slot_h, slot_t, 1920, 1080, 123_456, stale_epoch),
            "stale EmitEos must be dropped after Stop"
        );
        assert_eq!(syncpoints.read(sp_id), Some(0));
        {
            let st = shared.inner.lock();
            assert!(st.completed_frames.is_empty());
            assert_eq!(st.queued_slots.front().copied(), Some((0x11, thresh1)));
        }

        // Matching epoch commits EOS and advances the syncpoint normally.
        let (slot_h, slot_t, live_epoch) = {
            let mut st = shared.inner.lock();
            let (h, t) = st.queued_slots.pop_front().expect("returned slot");
            (h, t, st.flush_gen)
        };
        assert!(commit_vdec_eos(
            &shared, slot_h, slot_t, 1920, 1080, 123_456, live_epoch
        ));
        assert_eq!(syncpoints.read(sp_id), Some(thresh1));

        let frame_rep = session.dispatch(&syncpt_ctx(213, &[], &empty_req));
        assert_eq!(frame_rep.result, 0);
        let out = frame_rep.output_bytes();
        assert_eq!(u32::from_le_bytes(out[0..4].try_into().unwrap()), 0x11);
        assert_eq!(
            u64::from_le_bytes(out[24..32].try_into().unwrap()),
            123_456_000
        );
        assert_eq!(out[32], 1);
    }

    #[test]
    fn vdec_stop_preserves_already_signaled_completed_frames_for_get_frame() {
        use std::time::{Duration, Instant};

        let syncpoints = Arc::new(LocalSyncpoints::new());
        let factory: GsvVideoDecoderFactory =
            Arc::new(|_| Some(Box::new(StubVideoDecoder) as Box<dyn GsvVideoDecoderBackend>));
        let bridge = GsvBridge::new(
            None,
            Some(Arc::clone(&syncpoints) as Arc<dyn GpuSyncpoints>),
            Arc::new(DummyMemory),
            Some(factory),
        );
        let mut session = GsvVideoDecoderSession::new(GsvSharedState::new(Some(bridge)));
        let empty_req = HipcMessage::default();

        // Initialize H.264 decoder (cmd 210), bind two frames, start, and decode one packet.
        let init_in = [0u32, 0, 0, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        assert_eq!(
            session
                .dispatch(&syncpt_ctx(210, &init_in, &empty_req))
                .result,
            0
        );
        let thresh1 = bind_vdec_frame(&mut session, 0x21);
        let thresh2 = bind_vdec_frame(&mut session, 0x22);
        assert_eq!(session.dispatch(&syncpt_ctx(6, &[], &empty_req)).result, 0);

        let mut decode_in = Vec::with_capacity(9);
        decode_in.extend_from_slice(&33_333u64.to_le_bytes());
        decode_in.push(0);
        let pkt_req = HipcMessage {
            send_data: vec![vec![0x00, 0x00, 0x00, 0x01, 0x65]],
            ..HipcMessage::default()
        };
        assert_eq!(
            session
                .dispatch(&syncpt_ctx(109, &decode_in, &pkt_req))
                .result,
            0
        );

        let deadline = Instant::now() + Duration::from_secs(2);
        while syncpoints.read(session.syncpt_id).unwrap_or(0) < thresh1 {
            assert!(
                Instant::now() < deadline,
                "decoded frame syncpt never fired"
            );
            std::thread::sleep(Duration::from_millis(2));
        }

        // Cutscene skip calls `cmd 207 Stop` after frame #1's syncpoint has already signaled.
        assert_eq!(
            session.dispatch(&syncpt_ctx(207, &[], &empty_req)).result,
            0
        );
        assert!(!session.started);
        {
            let shared = &session.worker.as_ref().expect("async worker").0;
            let st = shared.inner.lock();
            assert_eq!(st.queued_slots.front().copied(), Some((0x22, thresh2)));
        }

        // Draining the already-signaled syncpoint via `GetFrame` must yield the real frame.
        let reply = session.dispatch(&syncpt_ctx(213, &[], &empty_req));
        assert_eq!(reply.result, 0);
        let out = reply.output_bytes();
        assert_eq!(u32::from_le_bytes(out[0..4].try_into().unwrap()), 0x21);
        assert_eq!(u32::from_le_bytes(out[12..16].try_into().unwrap()), 1280);
        assert_eq!(u32::from_le_bytes(out[16..20].try_into().unwrap()), 720);
        assert_eq!(
            u64::from_le_bytes(out[24..32].try_into().unwrap()),
            33_333_000
        );
        assert_eq!(out[32], 0);

        // `cmd 115 Finalize` still clears completed/queued/bound state on full teardown.
        {
            let shared = &session.worker.as_ref().expect("async worker").0;
            shared
                .inner
                .lock()
                .completed_frames
                .push_back(CompletedVDecFrame {
                    handle: 0x22,
                    width: 1280,
                    height: 720,
                    pts_us: 66_666,
                    is_eos: false,
                });
        }
        assert_eq!(
            session.dispatch(&syncpt_ctx(115, &[], &empty_req)).result,
            0
        );
        assert_eq!(session.bound_frames, [] as [u32; 0]);
        let (completed_len, queued_len) = {
            let shared = &session.worker.as_ref().expect("async worker").0;
            let st = shared.inner.lock();
            (st.completed_frames.len(), st.queued_slots.len())
        };
        assert_eq!(completed_len, 0);
        assert_eq!(queued_len, 0);
    }

    #[test]
    fn vdec_get_frame_rejects_empty_bound_and_completed_instead_of_returning_null_handle() {
        let empty_req = HipcMessage::default();

        // Exercise both async (hardware syncpoints + worker) and sync (no syncpoints) modes.
        let syncpoints = Arc::new(LocalSyncpoints::new());
        let bridge = GsvBridge::new(
            None,
            Some(Arc::clone(&syncpoints) as Arc<dyn GpuSyncpoints>),
            Arc::new(DummyMemory),
            None,
        );
        let mut sessions = [
            GsvVideoDecoderSession::new(GsvSharedState::new(Some(bridge))),
            GsvVideoDecoderSession::new(GsvSharedState::new(None)),
        ];

        for session in &mut sessions {
            // Uninitialized session with no bound frames must fail rather than return handle 0.
            let empty_reply = session.dispatch(&syncpt_ctx(213, &[], &empty_req));
            assert_eq!(empty_reply.result, VDEC_NO_FRAME_AVAILABLE);
            assert_ne!(empty_reply.result, 0);

            // Binding then unbinding all frames leaves no valid handle -> must return error.
            let _ = bind_vdec_frame(session, 0x31);
            assert_eq!(
                session
                    .dispatch(&syncpt_ctx(212, &0x31u32.to_le_bytes(), &empty_req))
                    .result,
                0
            );
            let after_unbind = session.dispatch(&syncpt_ctx(213, &[], &empty_req));
            assert_eq!(after_unbind.result, VDEC_NO_FRAME_AVAILABLE);

            // Binding then finalizing (`cmd 115`) clears bound frames -> must return error.
            let _ = bind_vdec_frame(session, 0x32);
            assert_eq!(
                session.dispatch(&syncpt_ctx(115, &[], &empty_req)).result,
                0
            );
            let after_finalize = session.dispatch(&syncpt_ctx(213, &[], &empty_req));
            assert_eq!(after_finalize.result, VDEC_NO_FRAME_AVAILABLE);

            // A bound frame that nothing was decoded to is not returned, and keeps its slot.
            let _ = bind_vdec_frame(session, 0x33);
            assert_eq!(session.dispatch(&syncpt_ctx(6, &[], &empty_req)).result, 0);
            for _ in 0..2 {
                let bound_reply = session.dispatch(&syncpt_ctx(213, &[], &empty_req));
                assert_eq!(bound_reply.result, VDEC_NO_FRAME_AVAILABLE);
            }
            let (pts_us, handle, is_eos) = {
                vdec_decode(session, 40_000, 0);
                vdec_wait_frame(session)
            };
            assert_eq!((pts_us, handle, is_eos), (40_000, 0x33, false));
        }
    }

    /// Guest memory in which the writes stay visible.
    struct RecordingMemory(Mutex<Vec<u8>>);

    impl RecordingMemory {
        fn new() -> Arc<Self> {
            Arc::new(Self(Mutex::new(vec![0xAA; 0x10_0000])))
        }

        fn byte(&self, address: u64) -> u8 {
            self.0.lock()[usize::try_from(address).unwrap()]
        }
    }

    impl AudioMemoryManager for RecordingMemory {
        fn read(&self, address: u64, dst: &mut [u8]) {
            let start = usize::try_from(address).unwrap();
            dst.copy_from_slice(&self.0.lock()[start..start + dst.len()]);
        }
        fn write(&self, address: u64, src: &[u8]) {
            let start = usize::try_from(address).unwrap();
            self.0.lock()[start..start + src.len()].copy_from_slice(src);
        }
    }

    /// Yields a picture per packet with luma 200, but only once the test lets it.
    struct GatedVideoDecoder(Arc<(Mutex<u32>, Condvar)>);

    impl GsvVideoDecoderBackend for GatedVideoDecoder {
        fn decode(&mut self, _data: &[u8], pts_us: u64) -> Vec<GsvDecodedFrame> {
            let mut permits = self.0.0.lock();
            while *permits == 0 {
                self.0.1.wait(&mut permits);
            }
            *permits -= 1;
            drop(permits);
            vec![GsvDecodedFrame {
                width: 64,
                height: 32,
                nv12: vec![200; 0x1000 + 64 * 16],
                pts_us,
                is_keyframe: true,
            }]
        }

        fn flush(&mut self) -> Vec<GsvDecodedFrame> {
            Vec::new()
        }

        fn reset(&mut self) {}
    }

    /// Lets a [`GatedVideoDecoder`] decode `count` more packets.
    fn permit_decodes(gate: &(Mutex<u32>, Condvar), count: u32) {
        *gate.0.lock() += count;
        gate.1.notify_all();
    }

    /// A started 64x32 NV12 decoder session with a worker thread.
    fn vdec_session(
        memory: Arc<dyn AudioMemoryManager>,
        factory: Option<GsvVideoDecoderFactory>,
        codec_id: u32,
    ) -> (GsvVideoDecoderSession, Arc<LocalSyncpoints>) {
        let syncpoints = Arc::new(LocalSyncpoints::new());
        let bridge = GsvBridge::new(
            None,
            Some(Arc::clone(&syncpoints) as Arc<dyn GpuSyncpoints>),
            memory,
            factory,
        );
        let mut session = GsvVideoDecoderSession::new(GsvSharedState::new(Some(bridge)));
        let req = HipcMessage::default();
        for (command_id, words) in [
            (210, &[codec_id, 0, 0, 0] as &[u32]),
            (101, &[64, 32]),
            (6, &[]),
        ] {
            let input: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            let reply = session.dispatch(&syncpt_ctx(command_id, &input, &req));
            assert_eq!(reply.result, 0);
        }
        (session, syncpoints)
    }

    fn stub_factory() -> GsvVideoDecoderFactory {
        Arc::new(|_| Some(Box::new(StubVideoDecoder) as Box<dyn GsvVideoDecoderBackend>))
    }

    fn gated_factory(gate: &Arc<(Mutex<u32>, Condvar)>) -> GsvVideoDecoderFactory {
        let gate = Arc::clone(gate);
        Arc::new(move |_| {
            Some(Box::new(GatedVideoDecoder(Arc::clone(&gate))) as Box<dyn GsvVideoDecoderBackend>)
        })
    }

    fn add_video_surface(session: &GsvVideoDecoderSession, handle: u32, cpu_va: u64) {
        session.state.native_images.lock().insert(
            handle,
            GsvNativeImage {
                cpu_va,
                size: 0x2000,
                width: 64,
                height: 32,
                gob_blocks_in_y: 1,
                color_format: 1,
            },
        );
    }

    /// `VDec::109` with `flags` (bit 0 = last packet).
    fn vdec_decode(session: &mut GsvVideoDecoderSession, pts_us: u64, flags: u8) {
        let mut input = pts_us.to_le_bytes().to_vec();
        input.push(flags);
        let request = HipcMessage {
            send_data: vec![vec![0, 0, 0, 1, 0x65]],
            ..HipcMessage::default()
        };
        let reply = session.dispatch(&syncpt_ctx(109, &input, &request));
        assert_eq!(reply.result, 0);
    }

    /// `VDec::213` -> `(pts_us, handle, is_eos)`, `None` if no frame is available.
    fn vdec_get_frame(session: &mut GsvVideoDecoderSession) -> Option<(u64, u32, bool)> {
        let reply = session.dispatch(&syncpt_ctx(213, &[], &HipcMessage::default()));
        if reply.result != 0 {
            assert_eq!(reply.result, VDEC_NO_FRAME_AVAILABLE);
            return None;
        }
        let out = reply.output_bytes();
        Some((
            read_u64(out, 24).unwrap() / 1_000,
            read_u32(out, 0).unwrap(),
            out[32] != 0,
        ))
    }

    /// Polls `VDec::213` until there is a frame.
    fn vdec_wait_frame(session: &mut GsvVideoDecoderSession) -> (u64, u32, bool) {
        for _ in 0..200 {
            if let Some(frame) = vdec_get_frame(session) {
                return frame;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        panic!("no frame was decoded");
    }

    /// `VDec::8`, `207`, `212` etc. with an optional image handle.
    fn vdec_command(session: &mut GsvVideoDecoderSession, command_id: u32, handle: u32) {
        let reply = session.dispatch(&syncpt_ctx(
            command_id,
            &handle.to_le_bytes(),
            &HipcMessage::default(),
        ));
        assert_eq!(reply.result, 0);
    }

    #[test]
    fn vdec_get_frame_waits_for_in_flight_decodes_and_never_reports_early_eos() {
        let gate = Arc::new((Mutex::new(0), Condvar::new()));
        let (mut session, _) = vdec_session(Arc::new(DummyMemory), Some(gated_factory(&gate)), 0);
        for handle in 0x41..=0x43 {
            bind_vdec_frame(&mut session, handle);
        }
        vdec_decode(&mut session, 1_000, 0);
        vdec_decode(&mut session, 2_000, 1);

        // Both packets are stuck in the decoder or behind it: no made-up frame, no EOS.
        let start = std::time::Instant::now();
        assert_eq!(vdec_get_frame(&mut session), None);
        assert!(start.elapsed() >= VDEC_GET_FRAME_WAIT);
        {
            let st = session.worker.as_ref().unwrap().0.inner.lock();
            assert_eq!((st.in_flight_decodes, st.pending_packets.len()), (1, 1));
            assert_eq!(st.queued_slots.len(), 3, "no slot is lost");
        }

        permit_decodes(&gate, 2);
        assert_eq!(vdec_wait_frame(&mut session), (1_000, 0x41, false));
        assert_eq!(vdec_wait_frame(&mut session), (2_000, 0x42, false));
        assert_eq!(vdec_wait_frame(&mut session), (2_000, 0x43, true));

        // Nothing is left to wait for.
        let start = std::time::Instant::now();
        assert_eq!(vdec_get_frame(&mut session), None);
        assert!(start.elapsed() < VDEC_GET_FRAME_WAIT);
    }

    #[test]
    fn vdec_without_a_decoder_plays_black_frames_up_to_eos() {
        let no_decoder: GsvVideoDecoderFactory = Arc::new(|_| None);
        // An unknown codec, a decoder that fails to open, and no decoder support at all.
        for (factory, codec_id) in [
            (Some(stub_factory()), 0xFF),
            (Some(no_decoder), 0),
            (None, 0),
        ] {
            let memory = RecordingMemory::new();
            let (mut session, syncpoints) = vdec_session(
                Arc::clone(&memory) as Arc<dyn AudioMemoryManager>,
                factory,
                codec_id,
            );
            assert!(session.warned_no_decoder);
            let mut thresh = 0;
            for handle in 1..=7 {
                add_video_surface(&session, handle, u64::from(handle) * 0x2000);
                thresh = bind_vdec_frame(&mut session, handle);
            }
            memory.0.lock().fill(0xAA);

            // More packets than the decoder queues.
            for index in 0..6 {
                vdec_decode(&mut session, index * 2_000, u8::from(index == 5));
            }
            for index in 0..6u32 {
                let frame = vdec_wait_frame(&mut session);
                assert_eq!(frame, (u64::from(index) * 2_000, index + 1, false));
                let surface = u64::from(index + 1) * 0x2000;
                assert_eq!(memory.byte(surface), 16, "luma");
                assert_eq!(memory.byte(surface + 0x1000), 128, "chroma");
            }
            assert_eq!(vdec_wait_frame(&mut session), (10_000, 7, true));
            assert_eq!(syncpoints.read(session.syncpt_id), Some(thresh));
            assert!(session.input_event.is_signaled());
        }
    }

    #[test]
    fn black_frame_clock_follows_the_timestamps() {
        use std::time::{Duration, Instant};

        let ms = Duration::from_millis;
        let start = Instant::now();
        let mut clock = BlackFrameClock::default();
        assert_eq!(clock.due(5_000_000, start), start, "first picture");
        assert_eq!(clock.due(5_033_000, start), start + ms(33));
        assert_eq!(clock.due(5_066_000, start + ms(40)), start + ms(66));
        assert_eq!(clock.due(5_050_000, start + ms(66)), start + ms(66), "late");

        // A jump ahead waits only so long, and the next pictures count from there.
        assert_eq!(clock.due(u64::MAX, start + ms(70)), start + ms(170));
        assert_eq!(clock.due(0, start + ms(171)), start + ms(171), "new loop");
        assert_eq!(clock.due(20_000, start + ms(171)), start + ms(191));

        // The pictures after a pause are not rushed.
        assert_eq!(clock.due(40_000, start + ms(900)), start + ms(900));
        assert_eq!(clock.due(60_000, start + ms(900)), start + ms(920));
    }

    #[test]
    fn vdec_black_frames_are_paced_and_flush_interrupts_the_wait() {
        use std::time::{Duration, Instant};

        let (mut session, _) = vdec_session(Arc::new(DummyMemory), None, 0);
        for handle in 1..=4 {
            bind_vdec_frame(&mut session, handle);
        }
        vdec_decode(&mut session, 0, 0);
        vdec_wait_frame(&mut session);
        let start = Instant::now();
        vdec_decode(&mut session, 90_000, 0);
        vdec_wait_frame(&mut session);
        assert!(start.elapsed() >= Duration::from_millis(30), "not paced");

        vdec_decode(&mut session, 180_000, 0);
        vdec_command(&mut session, 8, 0);
        let st = session.worker.as_ref().unwrap().0.inner.lock();
        assert_eq!(st.flushed_gen, st.flush_gen, "the worker is stuck");
        assert!(st.completed_frames.is_empty());
        assert_eq!(st.queued_slots.len(), 2);
    }

    #[test]
    fn vdec_signals_eos_on_every_loop_of_a_movie() {
        let (with_worker, _) = vdec_session(Arc::new(DummyMemory), Some(stub_factory()), 0);
        let without_worker = {
            let mut session = GsvVideoDecoderSession::new(GsvSharedState::new(None));
            vdec_command(&mut session, 6, 0);
            session
        };
        for mut session in [with_worker, without_worker] {
            for handle in 1..=3 {
                bind_vdec_frame(&mut session, handle);
            }
            // The second loop is queued before the EOS of the first one.
            for pts_us in [1_000, 2_000, 1_000, 2_000] {
                vdec_decode(&mut session, pts_us, u8::from(pts_us == 2_000));
            }
            for _ in 0..2 {
                for expected in [(1_000, false), (2_000, false), (2_000, true)] {
                    let (pts_us, handle, is_eos) = vdec_wait_frame(&mut session);
                    assert_eq!((pts_us, is_eos), expected);
                    vdec_command(&mut session, 314, handle);
                }
            }

            // Another EOS without any picture in between is not reported again.
            let empty = HipcMessage::default();
            session.dispatch(&syncpt_ctx(109, &[0; 9], &empty));
            assert_eq!(vdec_get_frame(&mut session), None);
        }
    }

    #[test]
    fn vdec_frame_unbound_during_decode_is_not_returned() {
        let gate = Arc::new((Mutex::new(0), Condvar::new()));
        let (mut session, syncpoints) =
            vdec_session(Arc::new(DummyMemory), Some(gated_factory(&gate)), 0);
        bind_vdec_frame(&mut session, 0x51);
        let thresh = bind_vdec_frame(&mut session, 0x52);
        vdec_decode(&mut session, 7_000, 0);
        let shared = Arc::clone(&session.worker.as_ref().unwrap().0);
        while shared.inner.lock().in_flight_decodes == 0 {
            std::thread::yield_now();
        }
        vdec_command(&mut session, 212, 0x51);
        permit_decodes(&gate, 1);
        assert_eq!(vdec_wait_frame(&mut session), (7_000, 0x52, false));
        assert_eq!(vdec_get_frame(&mut session), None);
        assert_eq!(syncpoints.read(session.syncpt_id), Some(thresh));
    }

    #[test]
    fn vdec_slot_unbound_while_it_is_written_passes_its_output_on() {
        let (mut session, syncpoints) = vdec_session(Arc::new(DummyMemory), None, 0);
        vdec_command(&mut session, 207, 0);
        let thresh1 = bind_vdec_frame(&mut session, 0x61);
        let thresh2 = bind_vdec_frame(&mut session, 0x62);
        let shared = Arc::clone(&session.worker.as_ref().unwrap().0);
        let take_unbound_slot = || {
            let mut st = shared.inner.lock();
            let slot = st.take_slot().unwrap();
            st.in_flight_slot.as_mut().unwrap().unbound = true;
            st.eos_reached = true;
            st.eos_signaled = true;
            (slot, st.flush_gen)
        };

        // Flush does not queue an unbound slot again.
        let ((handle, thresh), epoch) = take_unbound_slot();
        assert_eq!((handle, thresh), (0x61, thresh1));
        assert!(!commit_vdec_eos(
            &shared,
            handle,
            thresh,
            64,
            32,
            0,
            epoch + 1
        ));
        assert_eq!(shared.inner.lock().queued_slots, [(0x62, thresh2)]);

        // The EOS stays pending for the next slot, and no waiter is left behind.
        let ((handle, thresh), epoch) = take_unbound_slot();
        assert!(!commit_vdec_eos(&shared, handle, thresh, 64, 32, 0, epoch));
        {
            let st = shared.inner.lock();
            assert!(st.completed_frames.is_empty());
            assert!(st.eos_reached && !st.eos_signaled);
            drop(st);
        }
        assert_eq!(syncpoints.read(session.syncpt_id), Some(thresh2));

        // So does a picture.
        let thresh3 = bind_vdec_frame(&mut session, 0x63);
        let (slot, epoch) = take_unbound_slot();
        emit_vdec_frame(
            &shared,
            black_video_frame(64, 32, 5_000),
            slot,
            0,
            epoch,
            0,
            &mut Vec::new(),
        );
        {
            let st = shared.inner.lock();
            assert!(st.completed_frames.is_empty());
            assert_eq!(st.decoded_frames.front().unwrap().pts_us, 5_000);
        }
        assert_eq!(syncpoints.read(session.syncpt_id), Some(thresh3));
    }

    #[test]
    fn vdec_flush_and_stop_blacken_only_surfaces_the_decoder_owns() {
        const COMPLETED: u32 = 1;
        const HELD: u32 = 2;
        const PRESENTED: u32 = 3;
        const ALIAS_PRESENTED: u32 = 4;
        const QUEUED: u32 = 5;

        for command_id in [8, 207] {
            let memory = RecordingMemory::new();
            let (mut session, _) =
                vdec_session(Arc::clone(&memory) as Arc<dyn AudioMemoryManager>, None, 0);
            let surface = |handle: u32| u64::from(handle) * 0x2000;
            for handle in [COMPLETED, HELD, PRESENTED, ALIAS_PRESENTED, QUEUED] {
                add_video_surface(&session, handle, surface(handle));
            }
            bind_vdec_frame(&mut session, HELD);
            bind_vdec_frame(&mut session, COMPLETED);
            vdec_decode(&mut session, 1_000, 0);
            vdec_decode(&mut session, 2_000, 0);
            assert_eq!(vdec_wait_frame(&mut session).1, HELD);
            let shared = Arc::clone(&session.worker.as_ref().unwrap().0);
            while shared.inner.lock().completed_frames.is_empty() {
                std::thread::yield_now();
            }
            for handle in [PRESENTED, ALIAS_PRESENTED, QUEUED] {
                bind_vdec_frame(&mut session, handle);
            }

            // One surface is on screen, and another waits to be, as a second image.
            add_video_surface(&session, 9, surface(ALIAS_PRESENTED));
            session.state.layer_frames.lock().insert(
                1,
                LayerFrames {
                    pending: HashMap::from([(
                        0,
                        PendingLayerFrame {
                            id: 1,
                            image_handle: 9,
                        },
                    )]),
                    shown: PRESENTED,
                },
            );
            memory.0.lock().fill(0xAA);
            vdec_command(&mut session, command_id, 0);
            for handle in [COMPLETED, HELD, PRESENTED, ALIAS_PRESENTED] {
                assert_eq!(memory.byte(surface(handle)), 0xAA, "surface {handle}");
            }
            assert_eq!(memory.byte(surface(QUEUED)), 16);
            assert_eq!(vdec_wait_frame(&mut session), (2_000, COMPLETED, false));
        }
    }

    #[test]
    fn decoded_frame_is_written_without_locking_the_images() {
        /// Checks the locks when a picture is written.
        struct LockProbe {
            state: Mutex<std::sync::Weak<GsvSharedState>>,
            writes: AtomicU32,
        }

        impl AudioMemoryManager for LockProbe {
            fn read(&self, _address: u64, dst: &mut [u8]) {
                dst.fill(0);
            }
            fn write(&self, _address: u64, _src: &[u8]) {
                let state = self.state.lock().upgrade().unwrap();
                assert!(state.native_images.try_lock().is_some(), "images locked");
                assert!(
                    state.native_image_writes.try_write().is_none(),
                    "the image could be destroyed"
                );
                self.writes.fetch_add(1, Ordering::Relaxed);
            }
        }

        let probe = Arc::new(LockProbe {
            state: Mutex::new(std::sync::Weak::new()),
            writes: AtomicU32::new(0),
        });
        let (session, _) = vdec_session(
            Arc::clone(&probe) as Arc<dyn AudioMemoryManager>,
            Some(stub_factory()),
            0,
        );
        *probe.state.lock() = Arc::downgrade(&session.state);
        add_video_surface(&session, 1, 0x2000);
        let frame = black_video_frame(32, 16, 0);
        for output_format in [0, 2] {
            write_decoded_frame_to_guest(&session.state, 1, output_format, &frame, &mut Vec::new());
        }
        assert_eq!(probe.writes.load(Ordering::Relaxed), 2);
        let image = session.state.native_images.lock()[&1];
        assert_eq!((image.width, image.height), (32, 16));

        // Destroyed images are not written to.
        session.state.destroy_native_images(&(1..2));
        write_decoded_frame_to_guest(&session.state, 1, 0, &frame, &mut Vec::new());
        assert_eq!(probe.writes.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn display_reports_slots_as_released_once_they_are_presented() {
        use crate::services::display::DisplayManager;

        let gpu = Arc::new(PresentingGpu::default());
        let bridge = GsvBridge::new(
            Some(Arc::clone(&gpu) as Arc<dyn GpuChannelBackend>),
            None,
            Arc::new(DummyMemory),
            None,
        );
        let state = GsvSharedState::new(Some(bridge));
        for handle in [7, 8] {
            state.native_images.lock().insert(
                handle,
                GsvNativeImage {
                    cpu_va: u64::from(handle) * 0x1000,
                    size: 0x1000,
                    width: 64,
                    height: 32,
                    gob_blocks_in_y: 1,
                    color_format: 1,
                },
            );
        }
        let displays: SharedDisplay = Arc::new(Mutex::new(DisplayManager::new()));
        let mut session = GsvDisplaySession::new(displays, Arc::clone(&state));
        let empty_req = HipcMessage::default();
        let mut call = |command_id, slot: u32, image_handle| {
            let mut input = present_input(image_handle);
            input[..8].copy_from_slice(&1u64.to_le_bytes());
            input[8..12].copy_from_slice(&slot.to_le_bytes());
            let reply = session.dispatch(&syncpt_ctx(command_id, &input, &empty_req));
            assert_eq!(reply.result, 0);
            read_u64(reply.output_bytes(), 0)
        };
        let present_next = || {
            let done = gpu.presents.lock().remove(0);
            done();
        };

        assert_eq!(call(212, 0, 0), Some(0b111));
        assert_eq!(call(229, 0, 7), Some(0b110));
        assert_eq!(call(228, 1, 8), Some(0b100));
        assert_eq!(call(212, 0, 0), Some(0b100));
        assert!(state.is_on_screen(7) && state.is_on_screen(8));
        present_next();
        assert_eq!(call(212, 0, 0), Some(0b101));
        assert!(state.is_on_screen(7), "shown");
        present_next();
        assert_eq!(call(212, 0, 0), Some(0b111));
        assert!(!state.is_on_screen(7) && state.is_on_screen(8));

        // Presenting an image that does not exist completes at once.
        assert_eq!(call(229, 2, 99), Some(0b111));

        // A late completion does not release the slot of a newer frame.
        assert_eq!(call(229, 0, 7), Some(0b110));
        assert_eq!(call(229, 0, 8), Some(0b110));
        present_next();
        assert_eq!(call(212, 0, 0), Some(0b110));
        present_next();
        assert_eq!(call(212, 0, 0), Some(0b111));

        // Nor does one come back after the layer is gone.
        assert_eq!(call(229, 1, 7), Some(0b101));
        call(202, 0, 0);
        present_next();
        assert!(state.layer_frames.lock().is_empty());
        assert_eq!(call(212, 0, 0), Some(0b111));
    }

    #[test]
    fn native_images_are_unmapped_and_freed() {
        /// Records `(as_id, gpu_va, size)` of every unmapped range.
        #[derive(Debug, Default)]
        struct MappingGpu {
            mapped: Mutex<Vec<(u64, u64, u64)>>,
        }

        impl GpuChannelBackend for MappingGpu {
            fn create_channel(&self) -> u64 {
                0
            }
            fn destroy_channel(&self, _channel: u64) {}
            fn create_address_space(&self) -> u64 {
                0
            }
            fn as_map(&self, as_id: u64, _cpu_va: u64, gpu_va: u64, size: u64, _kind: u8) {
                self.mapped.lock().push((as_id, gpu_va, size));
            }
            fn as_unmap(&self, as_id: u64, gpu_va: u64, size: u64) {
                self.mapped
                    .lock()
                    .retain(|range| *range != (as_id, gpu_va, size));
            }
            fn bind_channel(&self, _channel: u64, _as_id: u64) {}
            fn push_entries(&self, _channel: u64, _entries: &[u64]) {}
            fn push_host_command_buffer(&self, _channel: u64, _words: &[u32]) {}
            fn signal_new_entries(&self) {}
            fn interrupt(&self) {}
        }

        const AS_ID: u32 = 3;
        let gpu = Arc::new(MappingGpu::default());
        let bridge = GsvBridge::new(
            Some(Arc::clone(&gpu) as Arc<dyn GpuChannelBackend>),
            None,
            Arc::new(DummyMemory),
            None,
        );
        bridge.as_registry.lock().insert(AS_ID, 30);
        let displays: SharedDisplay =
            Arc::new(Mutex::new(crate::services::display::DisplayManager::new()));
        let mut user = GsvUserSession::new(displays).with_bridge(bridge);
        let state = Arc::clone(&user.state);
        let empty_req = HipcMessage::default();
        let mut call = |command_id, input: &[u8]| {
            let reply = user.dispatch(&syncpt_ctx(command_id, input, &empty_req));
            assert_eq!(reply.result, 0);
            reply.output_bytes().to_vec()
        };
        let words = |words: &[u32]| -> Vec<u8> {
            words.iter().flat_map(|word| word.to_le_bytes()).collect()
        };

        // An image pool of two 64x32 images, next to an unrelated image.
        let mut memory = words(&[5]);
        memory.extend_from_slice(&0x10_0000u64.to_le_bytes());
        memory.extend_from_slice(&0x10_0000u64.to_le_bytes());
        call(114, &memory);
        let mut desc = vec![0u8; 72];
        desc[8..12].copy_from_slice(&(63u32 | (31 << 16)).to_le_bytes());
        desc[64..68].copy_from_slice(&2u32.to_le_bytes());
        let pool = read_u32(&call(911, &desc), 0).unwrap();
        desc[64..68].fill(0);
        let image = read_u32(&call(429, &desc), 0).unwrap();
        assert_eq!(state.native_images.lock().len(), 3);

        let mut map = |handle: u32| {
            let reply = call(426, &words(&[handle, 0, AS_ID]));
            read_u64(&reply, 0).unwrap()
        };
        let image_va = map(image);
        assert_eq!(map(image), image_va, "mapped once");
        let pool_vas = [map(pool), map(pool + 1)];
        assert_eq!(gpu.mapped.lock().len(), 3);

        // 427 unmaps the range it names, which the next image of that size gets.
        let unmap = |handle: u32, gpu_va: u64| {
            let mut input = words(&[handle, AS_ID]);
            input.extend_from_slice(&gpu_va.to_le_bytes());
            input
        };
        call(427, &unmap(pool, 0xDEAD_0000));
        assert_eq!(gpu.mapped.lock().len(), 3, "not its address");
        call(427, &unmap(pool, pool_vas[0]));
        assert_eq!(gpu.mapped.lock().len(), 2);
        assert!(gpu.mapped.lock().iter().all(|range| range.1 != pool_vas[0]));
        let remapped = read_u64(&call(426, &words(&[pool, 0, AS_ID])), 0);
        assert_eq!(remapped, Some(pool_vas[0]));

        // 912 destroys the whole pool along with its mappings, 430 a single image.
        call(912, &words(&[pool]));
        assert_eq!(
            state
                .native_images
                .lock()
                .keys()
                .copied()
                .collect::<Vec<_>>(),
            [image]
        );
        assert_eq!(gpu.mapped.lock().len(), 1);
        call(430, &words(&[image]));
        assert!(state.native_images.lock().is_empty());
        assert!(state.native_image_gpu_vas.lock().is_empty());
        assert!(gpu.mapped.lock().is_empty());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn syncpt_shm_fast_table_direct_host_ptr_publishes_and_invalidates_on_remap() {
        /// Safe mock backing two 4 KiB pages (page 0 at `BASE_A`, page 1 at `BASE_B`)
        /// with a switchable `remap_gen` so we can verify direct-pointer caching,
        /// invalidation on remap, re-resolution, and fallback without `unsafe`.
        const MOCK_BASE: usize = 0x1000_0000;
        const PAGE_BYTES: usize = 0x1000;
        const RO_VA: u64 = 0x2000;

        struct RemappableDirectMemory {
            pages: Mutex<Vec<u8>>,
            remap_gen: AtomicU64,
            /// Byte offset inside `pages` currently mapped to `RO_VA` (`None` = unmapped/fallback).
            active_page_off: AtomicUsize,
            direct_writes: AtomicU64,
            fallback_writes: AtomicU64,
        }

        impl AudioMemoryManager for RemappableDirectMemory {
            fn read(&self, address: u64, dst: &mut [u8]) {
                let Some(rel) = address
                    .checked_sub(RO_VA)
                    .and_then(|r| usize::try_from(r).ok())
                else {
                    dst.fill(0);
                    return;
                };
                if rel.saturating_add(dst.len()) > PAGE_BYTES {
                    dst.fill(0);
                    return;
                }
                let page_off = self.active_page_off.load(Ordering::Acquire);
                dst.copy_from_slice(&self.pages.lock()[page_off + rel..page_off + rel + dst.len()]);
            }

            fn write(&self, address: u64, src: &[u8]) {
                self.fallback_writes.fetch_add(1, Ordering::Relaxed);
                let Some(rel) = address
                    .checked_sub(RO_VA)
                    .and_then(|r| usize::try_from(r).ok())
                else {
                    return;
                };
                if rel.saturating_add(src.len()) > PAGE_BYTES {
                    return;
                }
                let page_off = self.active_page_off.load(Ordering::Acquire);
                self.pages.lock()[page_off + rel..page_off + rel + src.len()].copy_from_slice(src);
            }

            fn resolve_direct_write_ptr(&self, va: u64, len: usize) -> Option<(usize, u64)> {
                let rel = usize::try_from(va.checked_sub(RO_VA)?).ok()?;
                if rel.checked_add(len)? > PAGE_BYTES {
                    return None;
                }
                let page_off = self.active_page_off.load(Ordering::Acquire);
                let remap_gen = self.remap_gen.load(Ordering::Acquire);
                Some((MOCK_BASE + page_off + rel, remap_gen))
            }

            fn remap_generation(&self) -> u64 {
                self.remap_gen.load(Ordering::Acquire)
            }

            fn write_direct_u64_le(&self, host_ptr: usize, value: u64) -> bool {
                if (host_ptr & 7) != 0 {
                    return false;
                }
                let Some(off) = host_ptr.checked_sub(MOCK_BASE) else {
                    return false;
                };
                {
                    let mut pages = self.pages.lock();
                    if off + 8 > pages.len() {
                        return false;
                    }
                    pages[off..off + 8].copy_from_slice(&value.to_le_bytes());
                }
                self.direct_writes.fetch_add(1, Ordering::Relaxed);
                true
            }
        }

        let syncpoints = Arc::new(LocalSyncpoints::new());
        let mem = Arc::new(RemappableDirectMemory {
            pages: Mutex::new(vec![0u8; PAGE_BYTES * 2]),
            remap_gen: AtomicU64::new(1),
            active_page_off: AtomicUsize::new(0),
            direct_writes: AtomicU64::new(0),
            fallback_writes: AtomicU64::new(0),
        });
        let bridge = GsvBridge::new(
            None,
            Some(Arc::clone(&syncpoints) as Arc<dyn GpuSyncpoints>),
            Arc::clone(&mem) as Arc<dyn AudioMemoryManager>,
            None,
        );
        bridge.register_syncpt_shm(0, RO_VA, ServiceEvent::new(), ServiceEvent::new());
        assert_eq!(bridge.fast_table.fast_remap_gen.load(Ordering::Acquire), 1);
        assert_eq!(
            bridge.fast_table.fast_host_ptrs[0].load(Ordering::Acquire),
            MOCK_BASE + usize::try_from(SYNCPT_VALUE_TABLE_OFFSET).unwrap()
        );

        // Publish via direct host pointer: zero fallback `write()` calls.
        mem.fallback_writes.store(0, Ordering::Relaxed);
        mem.direct_writes.store(0, Ordering::Relaxed);
        assert_eq!(syncpoints.increment(4), Some(1));
        bridge.publish_syncpoint_value(4, 1);
        assert_eq!(mem.direct_writes.load(Ordering::Relaxed), 1);
        assert_eq!(mem.fallback_writes.load(Ordering::Relaxed), 0);
        let mut out = [0u8; 8];
        mem.read(RO_VA + SYNCPT_VALUE_TABLE_OFFSET + 4 * 8, &mut out);
        assert_eq!(u64::from_le_bytes(out), 1);

        // Remap `RO_VA` to page 1 and bump `remap_gen`: cached direct pointer is
        // immediately invalidated so `try_publish_fast` rejects stale writes.
        mem.active_page_off.store(PAGE_BYTES, Ordering::Release);
        mem.remap_gen.store(2, Ordering::Release);
        assert!(
            !bridge.fast_table.try_publish_fast(4, 2),
            "stale remap_gen must invalidate direct fast publish"
        );
        assert_eq!(
            mem.direct_writes.load(Ordering::Relaxed),
            1,
            "stale direct pointer must not be written after remap"
        );

        // Next increment goes through slow path once, refreshes `fast_host_ptrs`
        // to page 1 at gen 2, and subsequent increments resume direct writes to page 1.
        assert_eq!(syncpoints.increment(4), Some(2));
        bridge.publish_syncpoint_value(4, 2);
        assert_eq!(bridge.fast_table.fast_remap_gen.load(Ordering::Acquire), 2);
        assert_eq!(
            bridge.fast_table.fast_host_ptrs[0].load(Ordering::Acquire),
            MOCK_BASE + PAGE_BYTES + usize::try_from(SYNCPT_VALUE_TABLE_OFFSET).unwrap()
        );
        mem.fallback_writes.store(0, Ordering::Relaxed);
        mem.direct_writes.store(0, Ordering::Relaxed);
        assert_eq!(syncpoints.increment(4), Some(3));
        bridge.publish_syncpoint_value(4, 3);
        assert_eq!(mem.direct_writes.load(Ordering::Relaxed), 1);
        assert_eq!(mem.fallback_writes.load(Ordering::Relaxed), 0);
        mem.read(RO_VA + SYNCPT_VALUE_TABLE_OFFSET + 4 * 8, &mut out);
        assert_eq!(u64::from_le_bytes(out), 3);
    }
}
