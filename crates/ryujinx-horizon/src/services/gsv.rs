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
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};

use parking_lot::{Condvar, Mutex};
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
const FAST_SYNCPT_SHM_CAP: usize = 32;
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
/// under the `sync_gen` seqlock.
struct SyncptShmFastTable {
    guest_memory: Arc<dyn AudioMemoryManager>,
    /// Lock-free mirror of up to [`FAST_SYNCPT_SHM_CAP`] unique registered `ro_va` addresses.
    fast_ro_vas: [AtomicU64; FAST_SYNCPT_SHM_CAP],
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
            fast_ro_count: AtomicU8::new(0),
            sync_gen: AtomicU64::new(0),
        }
    }

    /// Lock-free seqlock fast path publishing `value` for syncpoint `id` to up
    /// to [`FAST_SYNCPT_SHM_CAP`] unique registered SHMs.
    ///
    /// Returns `true` when fully handled (including out-of-range `id` or zero
    /// registered SHMs) or `false` when the caller must fall back to the
    /// bridge's locked path (concurrent full SHM sync, concurrent registration,
    /// or `> FAST_SYNCPT_SHM_CAP` unique SHMs).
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
        let n = usize::from(count).min(FAST_SYNCPT_SHM_CAP);
        let bytes = u64::from(value).to_le_bytes();
        let offset = 0x40 + id as u64 * 8;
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
    /// sync or registration raced with the seqlock or more than
    /// [`FAST_SYNCPT_SHM_CAP`] unique SHMs are registered.
    fn publish_syncpoint_value_slow(&self, id: usize, value: u32) {
        if id >= MAX_SYNCPOINTS {
            return;
        }
        if self.fast_table.fast_ro_count.load(Ordering::Acquire) != FAST_SYNCPT_SHM_OVERFLOW {
            // A full SHM sync ran concurrently or a new binding was added;
            // re-read the latest counter under the lock so the table stays
            // monotonic and every binding receives the update.
            self.publish_syncpoint(id);
            return;
        }
        let bytes = u64::from(value).to_le_bytes();
        let offset = 0x40 + id as u64 * 8;
        let shms = self.syncpt_shms.lock();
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
    /// Mapped `(native_image_handle, gsv_as_id)` -> GSV-partition GPU VA.
    native_image_gpu_vas: Mutex<HashMap<(u32, u32), u64>>,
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
            native_image_gpu_vas: Mutex::new(HashMap::new()),
            next_gsv_gpu_va: AtomicU64::new(GsvGpuSession::GSV_PARTITION_GPU_VA),
            next_vdec_syncpt: AtomicU32::new(0),
            bridge,
        })
    }

    fn alloc_gsv_gpu_va(&self, size: u64) -> u64 {
        let aligned = ((size.max(0x1000) + 0xFFFF) & !0xFFFF).max(0x10000);
        self.next_gsv_gpu_va.fetch_add(aligned, Ordering::Relaxed)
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
            //   423..427 / 430 / 434 ExistsAddressSpace / 436 / 463 / 466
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
            | 430
            | 434
            | 436
            | 463
            | 466
            | 601
            | 603
            | 901
            | 903
            | 912
            | 921
            | 922
            | 1001
            | 1003
            | 1012
            | 1101
            | 1102
            | 1111..=1113
            | 1201
            | 1203
            | 1212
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
                    *map_cache.entry((handle, as_id)).or_insert_with(|| {
                        let va = self.state.alloc_gsv_gpu_va(size);
                        if img.cpu_va != 0 {
                            if let Some(ref bridge) = self.state.bridge {
                                let backend_as = bridge.as_registry.lock().get(&as_id).copied();
                                if let (Some(gpu), Some(backend_as)) = (&bridge.gpu, backend_as) {
                                    gpu.as_map(backend_as, img.cpu_va, va, size, 0);
                                }
                            }
                        }
                        va
                    })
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

/// Safety cap (30 s) on an off-core failing-fence wait so a genuinely broken
/// guest fence can never deadlock the thread indefinitely while large cold
/// shader-compile bursts finish cleanly.
const SYNCPT_FAILING_WAIT_CAP_NS: u64 = 30_000_000_000;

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
                }
                self.signal_release_events();
                ServiceReply::ok(vec![])
            }
            // 202 UnregisterLayer(u64 layer_handle) -> ok.
            202 => {
                if let Some(layer_handle) = read_u64(ctx.input, 0) {
                    self.layer_slots.remove(&layer_handle);
                    self.layer_last_tick.remove(&layer_handle);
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
                let mask = self.slot_mask_for(layer_handle);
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
                let mask = self.slot_mask_for(layer_handle);
                let img = self.state.native_images.lock().get(&image_handle).copied();
                // Runs once the frame has been presented, or right away if it cannot be.
                let complete_frame: Arc<dyn Fn() + Send + Sync> = {
                    let timestamps = Arc::clone(&self.timestamps);
                    let release_events = Arc::clone(&self.cached_release_events);
                    // Weak: the display manager owns the GPU backend, which holds
                    // this callback until it presents the frame.
                    let displays = Arc::downgrade(&self.displays);
                    Arc::new(move || {
                        if let Some((slot, generation)) = recorder_slot {
                            Self::complete_timestamp_slot(&timestamps, slot, generation);
                        }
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
                out[0..8].copy_from_slice(&mask.to_le_bytes());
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
            212 => {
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
    last_pts_us: u64,
    frames_output: u64,
    movie_frames: u64,
    eos_reached: bool,
    eos_signaled: bool,
    input_event: ServiceEvent,
}

impl VDecWorkerState {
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

fn write_decoded_frame_to_guest(
    gsv_state: &GsvSharedState,
    handle: u32,
    output_format: u32,
    frame: &GsvDecodedFrame,
    rgba_scratch: &mut Vec<u8>,
) {
    if let Some(bridge) = gsv_state.bridge.as_ref() {
        let mut imgs = gsv_state.native_images.lock();
        if let Some(img) = imgs.get_mut(&handle) {
            let fw = frame.width.max(1);
            let fh = frame.height.max(1);
            img.width = i32::try_from(fw).unwrap_or(img.width);
            img.height = i32::try_from(fh).unwrap_or(img.height);
            if img.cpu_va != 0 && img.size > 0 {
                if matches!(output_format, 1 | 2) {
                    let bh = u32::try_from(img.gob_blocks_in_y.max(1))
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
                    let write_len = rgba_scratch
                        .len()
                        .min(usize::try_from(img.size).unwrap_or(usize::MAX));
                    write_gsv_guest_memory(bridge, img.cpu_va, &rgba_scratch[..write_len]);
                } else {
                    let write_len = frame
                        .nv12
                        .len()
                        .min(usize::try_from(img.size).unwrap_or(usize::MAX));
                    write_gsv_guest_memory(bridge, img.cpu_va, &frame.nv12[..write_len]);
                }
            }
        }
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
/// a stale EOS frame or advancing the hardware syncpoint.
fn commit_vdec_eos(
    shared: &VDecWorkerShared,
    handle: u32,
    thresh: u32,
    width: u32,
    height: u32,
    last_pts_us: u64,
    epoch: u64,
) -> bool {
    let mut should_signal = false;
    {
        let mut st = shared.inner.lock();
        if st.flush_gen == epoch && !st.shutdown {
            st.completed_frames.push_back(CompletedVDecFrame {
                handle,
                width,
                height,
                pts_us: last_pts_us,
                is_eos: true,
            });
            shared.cvar.notify_all();
            should_signal = true;
        } else if !st.shutdown {
            // Flush/Stop occurred before EOS was signaled: return the
            // unsignaled output slot so Flush/Stop never loses a bound slot.
            st.queued_slots.push_front((handle, thresh));
        }
    }
    if should_signal {
        if vdec_trace_enabled() {
            eprintln!(
                "[gsv-vdec] EOS signaled on handle={handle:#x} thresh={thresh} last_pts_us={last_pts_us}"
            );
        }
        advance_vdec_syncpt(&shared.gsv_state, shared.syncpt_id, thresh);
    }
    should_signal
}

/// Dedicated background decode worker emulating Switch 2 NVDEC hardware:
/// `VDec::109 Decode` returns immediately without blocking guest threads for
/// 30-45 ms per frame, and frame #1 syncpoint completion arrives asynchronously
/// after the caller returns to its event wait loop.
#[allow(clippy::too_many_lines, clippy::significant_drop_tightening)]
fn vdec_worker_loop(shared: &VDecWorkerShared) {
    let mut decoder: Option<Box<dyn GsvVideoDecoderBackend>> = None;
    let mut rgba_scratch = Vec::new();
    loop {
        enum WorkerAction {
            DecodePacket(PendingVideoPacket, u64),
            EmitFrame(GsvDecodedFrame, u32, u32, u32, u64, u128),
            EmitEos(u32, u32, u32, u32, u64, u64),
        }

        let action = {
            let mut st = shared.inner.lock();
            loop {
                if let Some(new_dec) = st.pending_decoder.take() {
                    decoder = new_dec;
                    st.reset_decoder = false;
                }
                if st.reset_decoder {
                    st.reset_decoder = false;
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
                    if let Some(frame) = st.decoded_frames.pop_front() {
                        if let Some((handle, thresh)) = st.queued_slots.pop_front() {
                            break WorkerAction::EmitFrame(
                                frame,
                                handle,
                                thresh,
                                st.output_format,
                                st.flush_gen,
                                0,
                            );
                        }
                    } else if decoder.is_some() && !st.pending_packets.is_empty() {
                        if let Some(pkt) = st.pending_packets.pop_front() {
                            st.update_input_event();
                            break WorkerAction::DecodePacket(pkt, st.flush_gen);
                        }
                    } else if st.eos_reached && !st.eos_signaled {
                        if let Some((handle, thresh)) = st.queued_slots.pop_front() {
                            st.eos_signaled = true;
                            break WorkerAction::EmitEos(
                                handle,
                                thresh,
                                st.width,
                                st.height,
                                st.last_pts_us,
                                st.flush_gen,
                            );
                        }
                    }
                }
                shared.cvar.wait(&mut st);
            }
        };

        match action {
            WorkerAction::DecodePacket(pkt, epoch) => {
                let t0 = std::time::Instant::now();
                let mut produced = Vec::new();
                let mut hit_eos = false;
                if let Some(ref mut dec) = decoder {
                    if !pkt.data.is_empty() {
                        produced.extend(dec.decode(&pkt.data, pkt.pts_us));
                    }
                    if (pkt.flags & 1) != 0 || pkt.data.is_empty() {
                        produced.extend(dec.flush());
                        hit_eos = true;
                    }
                }
                let decode_us = t0.elapsed().as_micros();

                let emit_now = {
                    let mut st = shared.inner.lock();
                    if st.flush_gen != epoch || st.shutdown {
                        None
                    } else {
                        if hit_eos {
                            st.eos_reached = true;
                        }
                        let mut iter = produced.into_iter();
                        let first = iter.next();
                        st.decoded_frames.extend(iter);
                        first.and_then(|frame| {
                            if st.started && !st.queued_slots.is_empty() {
                                if let Some((handle, thresh)) = st.queued_slots.pop_front() {
                                    return Some((frame, handle, thresh, st.output_format));
                                }
                            }
                            st.decoded_frames.push_front(frame);
                            None
                        })
                    }
                };
                if let Some((frame, handle, thresh, out_fmt)) = emit_now {
                    write_decoded_frame_to_guest(
                        &shared.gsv_state,
                        handle,
                        out_fmt,
                        &frame,
                        &mut rgba_scratch,
                    );
                    let mut should_signal = false;
                    {
                        let mut st = shared.inner.lock();
                        if st.flush_gen == epoch && !st.shutdown && st.movie_frames == 0 {
                            // Give the guest player thread time to finish filling
                            // the decoder input queue and park in its event wait
                            // loop before the very first frame's format-change and
                            // output-available events fire back-to-back. Using
                            // `wait_timeout` wakes immediately on Flush/Stop/Shutdown
                            // so a flushed frame can never signal a stale syncpoint.
                            let deadline =
                                std::time::Instant::now() + std::time::Duration::from_millis(25);
                            while st.flush_gen == epoch && !st.shutdown {
                                let now = std::time::Instant::now();
                                if now >= deadline {
                                    break;
                                }
                                let _ = shared.cvar.wait_for(&mut st, deadline - now);
                            }
                        }
                        if st.flush_gen == epoch && !st.shutdown {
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
                            shared.cvar.notify_all();
                            should_signal = true;
                            drop(st);
                            log_vdec_decoded(
                                &shared.gsv_state,
                                frames_out,
                                handle,
                                &frame,
                                decode_us,
                                pending_pkts,
                            );
                        } else if !st.shutdown {
                            // Flush/Stop occurred before this frame was signaled: return
                            // the unsignaled output slot so Flush never loses a bound slot.
                            st.queued_slots.push_front((handle, thresh));
                        }
                    }
                    if should_signal {
                        advance_vdec_syncpt(&shared.gsv_state, shared.syncpt_id, thresh);
                    }
                }
            }
            WorkerAction::EmitFrame(frame, handle, thresh, out_fmt, epoch, decode_us) => {
                write_decoded_frame_to_guest(
                    &shared.gsv_state,
                    handle,
                    out_fmt,
                    &frame,
                    &mut rgba_scratch,
                );
                let mut should_signal = false;
                {
                    let mut st = shared.inner.lock();
                    if st.flush_gen == epoch && !st.shutdown {
                        st.frames_output = st.frames_output.saturating_add(1);
                        st.movie_frames = st.movie_frames.saturating_add(1);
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
                        shared.cvar.notify_all();
                        should_signal = true;
                        drop(st);
                        log_vdec_decoded(
                            &shared.gsv_state,
                            frames_out,
                            handle,
                            &frame,
                            decode_us,
                            pending_pkts,
                        );
                    } else if !st.shutdown {
                        st.queued_slots.push_front((handle, thresh));
                    }
                }
                if should_signal {
                    advance_vdec_syncpt(&shared.gsv_state, shared.syncpt_id, thresh);
                }
            }
            WorkerAction::EmitEos(handle, thresh, width, height, last_pts_us, epoch) => {
                commit_vdec_eos(shared, handle, thresh, width, height, last_pts_us, epoch);
            }
        }
    }
}

/// TIPC `VideoDecoderSession` vended by `GsvVideoDecoderCreatorSession::CreateVideoDecoderSession`.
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
    next_bound_cursor: usize,
    last_pts_us: u64,
    packets_received: u64,
    frames_output: u64,
    movie_frames: u64,
    eos_reached: bool,
    eos_signaled: bool,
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
    }
}

/// Maximum compressed video packets queued before clearing `input_event`
/// (hardware backpressure matching NVDEC's shallow input FIFO so demuxer
/// threads finish filling input slots and park in their event loop).
const MAX_PENDING_VIDEO_PACKETS: usize = 4;

/// Horizon result returned by `VDec::213 GetFrame` when neither a completed
/// frame nor any bound output frame exists (`vi` module 114, `IllegalOperation`
/// / no frame available). Returning `Result = 0` with `handle = 0` causes guest
/// `yoshi_sdk` / `multimedia_compat_nx` to look up handle `0` (`NULL`) and
/// crash in `memcpy(dst, NULL, 1)`.
const VDEC_NO_FRAME_AVAILABLE: u32 = result(114, 1);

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
            next_bound_cursor: 0,
            last_pts_us: 0,
            packets_received: 0,
            frames_output: 0,
            movie_frames: 0,
            eos_reached: false,
            eos_signaled: false,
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

    /// Synchronously flush and drain any in-flight decode on the worker thread.
    #[allow(clippy::unused_self)]
    fn sync_worker_barrier(&self, shared: &VDecWorkerShared, target_gen: u64) {
        shared.cvar.notify_all();
        let mut st = shared.inner.lock();
        while st.flushed_gen != target_gen && !st.shutdown {
            shared.cvar.wait(&mut st);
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
        let Some(ref mut dec) = self.sync_decoder else {
            return;
        };
        while self.decoded_frames.is_empty() {
            let Some(pkt) = self.pending_packets.pop_front() else {
                break;
            };
            if !pkt.data.is_empty() {
                let frames = dec.decode(&pkt.data, pkt.pts_us);
                self.decoded_frames.extend(frames);
            }
            if (pkt.flags & 1) != 0 || pkt.data.is_empty() {
                let flushed = dec.flush();
                self.decoded_frames.extend(flushed);
                self.eos_reached = true;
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
        while !self.queued_slots.is_empty() {
            let t0 = std::time::Instant::now();
            self.pump_until_frame();
            let decode_us = t0.elapsed().as_micros();
            if let Some(frame) = self.decoded_frames.pop_front() {
                if let Some((handle, thresh)) = self.queued_slots.pop_front() {
                    let completed = self.write_decoded_frame(handle, &frame, decode_us);
                    self.completed_frames.push_back(completed);
                    self.advance_syncpt_to(thresh);
                }
            } else if self.eos_reached && !self.eos_signaled {
                if let Some((handle, thresh)) = self.queued_slots.pop_front() {
                    self.eos_signaled = true;
                    if vdec_trace_enabled() {
                        eprintln!(
                            "[gsv-vdec] EOS signaled on handle={handle:#x} thresh={thresh} last_pts_us={}",
                            self.last_pts_us
                        );
                    }
                    self.completed_frames.push_back(CompletedVDecFrame {
                        handle,
                        width: self.width,
                        height: self.height,
                        pts_us: self.last_pts_us,
                        is_eos: true,
                    });
                    self.advance_syncpt_to(thresh);
                }
            } else {
                break;
            }
        }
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
                    let img = self.state.native_images.lock().get(&h).copied();
                    if let (Some(bridge), Some(img)) = (self.state.bridge.as_ref(), img) {
                        write_black_video_surface(
                            bridge,
                            img,
                            self.width,
                            self.height,
                            matches!(self.output_format, 1 | 2),
                        );
                    }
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
                    // Honor incoming GPU `pre_fence` (`ctx.input[4..12]` = `(syncpt_id, threshold)`)
                    // so the video decoder never overwrites a display/compositor surface
                    // while the GPU is still sampling it.
                    let pre_sp = read_u32(ctx.input, 4).unwrap_or(u32::MAX);
                    let pre_thresh = read_u32(ctx.input, 8).unwrap_or(0);
                    if pre_sp < 512 && pre_thresh != 0 {
                        if let Some(sp) = self
                            .state
                            .bridge
                            .as_ref()
                            .and_then(|b| b.syncpoints.as_ref())
                        {
                            let sp_idx = pre_sp as usize;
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
                    let (popped, width, height, last_pts_us, eos_reached) = {
                        let mut st = shared.inner.lock();
                        if st.completed_frames.is_empty()
                            && st.started
                            && !st.pending_packets.is_empty()
                            && !st.eos_reached
                        {
                            // Wait briefly for the background FFmpeg decode thread
                            // to produce the real decoded frame instead of returning
                            // a stale fabricated PTS/surface pair.
                            let _ = shared
                                .cvar
                                .wait_for(&mut st, std::time::Duration::from_millis(40));
                        }
                        (
                            st.completed_frames.pop_front(),
                            st.width,
                            st.height,
                            st.last_pts_us,
                            st.eos_reached,
                        )
                    };
                    if let Some(done) = popped {
                        Some(done)
                    } else if self.bound_frames.is_empty() {
                        if vdec_trace_enabled() {
                            eprintln!(
                                "[gsv-vdec] GetFrame (empty-async, no bound frames) last_pts_us={last_pts_us} pkts_rx={} eos={eos_reached}",
                                self.packets_received
                            );
                        }
                        None
                    } else {
                        let handle =
                            self.bound_frames[self.next_bound_cursor % self.bound_frames.len()];
                        self.next_bound_cursor = self.next_bound_cursor.wrapping_add(1);
                        if vdec_trace_enabled() {
                            eprintln!(
                                "[gsv-vdec] GetFrame (empty-async) handle={handle:#x} last_pts_us={last_pts_us} pkts_rx={} eos={eos_reached}",
                                self.packets_received
                            );
                        }
                        Some(CompletedVDecFrame {
                            handle,
                            width,
                            height,
                            pts_us: last_pts_us,
                            is_eos: eos_reached,
                        })
                    }
                } else if let Some(done) = self.completed_frames.pop_front() {
                    Some(done)
                } else {
                    // Fallback for non-syncpoint (unit test) environments.
                    let handle = self.queued_slots.pop_front().map(|(h, _)| h).or_else(|| {
                        if self.bound_frames.is_empty() {
                            None
                        } else {
                            let h =
                                self.bound_frames[self.next_bound_cursor % self.bound_frames.len()];
                            self.next_bound_cursor = self.next_bound_cursor.wrapping_add(1);
                            Some(h)
                        }
                    });
                    if let Some(handle) = handle {
                        let t0 = std::time::Instant::now();
                        self.pump_until_frame();
                        let decode_us = t0.elapsed().as_micros();
                        if let Some(frame) = self.decoded_frames.pop_front() {
                            Some(self.write_decoded_frame(handle, &frame, decode_us))
                        } else {
                            if vdec_trace_enabled() {
                                eprintln!(
                                    "[gsv-vdec] GetFrame (empty) handle={handle:#x} last_pts_us={} pkts_rx={} eos={}",
                                    self.last_pts_us, self.packets_received, self.eos_reached
                                );
                            }
                            Some(CompletedVDecFrame {
                                handle,
                                width: self.width,
                                height: self.height,
                                pts_us: self.last_pts_us,
                                is_eos: self.eos_reached,
                            })
                        }
                    } else {
                        if vdec_trace_enabled() {
                            eprintln!(
                                "[gsv-vdec] GetFrame (empty, no bound frames) last_pts_us={} pkts_rx={} eos={}",
                                self.last_pts_us, self.packets_received, self.eos_reached
                            );
                        }
                        None
                    }
                };
                let Some(completed) = completed.filter(|c| c.handle != 0) else {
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
                if let Some(bridge) = self.state.bridge.as_ref() {
                    let imgs = self.state.native_images.lock();
                    for &h in &self.bound_frames {
                        if let Some(img) = imgs.get(&h).copied() {
                            write_black_video_surface(
                                bridge,
                                img,
                                self.width,
                                self.height,
                                matches!(self.output_format, 1 | 2),
                            );
                        }
                    }
                }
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
                            st.queued_slots.clear();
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
                    if ctx.command_id == 115 {
                        shared.inner.lock().queued_slots.clear();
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
                        self.queued_slots.clear();
                    }
                    self.eos_reached = false;
                    self.eos_signaled = false;
                    self.movie_frames = 0;
                    if let Some(ref mut dec) = self.sync_decoder {
                        dec.reset();
                    }
                    self.input_event.signal();
                }
                if let Some(bridge) = self.state.bridge.as_ref() {
                    let imgs = self.state.native_images.lock();
                    for &h in &self.bound_frames {
                        if let Some(img) = imgs.get(&h).copied() {
                            write_black_video_surface(
                                bridge,
                                img,
                                self.width,
                                self.height,
                                matches!(self.output_format, 1 | 2),
                            );
                        }
                    }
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
                7u64.to_le_bytes(),
                "released slots"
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

            // When a valid bound frame exists, fallback still returns a non-zero bound handle.
            let _ = bind_vdec_frame(session, 0x33);
            let bound_reply = session.dispatch(&syncpt_ctx(213, &[], &empty_req));
            assert_eq!(bound_reply.result, 0);
            assert_eq!(
                u32::from_le_bytes(bound_reply.output_bytes()[0..4].try_into().unwrap()),
                0x33
            );
        }
    }
}
