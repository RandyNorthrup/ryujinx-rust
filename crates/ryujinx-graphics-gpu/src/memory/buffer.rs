// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU buffer -- stores vertex, index, uniform, storage data.
//!
//! Tracks guest-to-host memory synchronization, dirty ranges, GPU-modified
//! ranges, and backing type management.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Memory.Buffer`.

use std::collections::HashMap;
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering,
};
use std::sync::{Arc, OnceLock, Weak};

use parking_lot::{Mutex, RwLock};
use ryujinx_graphics_gal::enums::BufferAccess;
use ryujinx_graphics_gal::types::{BufferHandle, BufferRange};
use ryujinx_memory::tracking::{
    MultiRegionHandle, RegionFlags, RegionHandle, current_tracked_access,
};

use super::buffer_backing_state::BufferBackingState;
use super::buffer_migration::{BufferFlushAction, BufferMigration};
use super::buffer_modified_range_list::BufferModifiedRangeList;
use super::memory_manager::PAGE_MASK;
use super::physical_memory::{PhysicalMemory, is_overwriting};

/// Trait for virtual buffer dependencies on physical buffers.
///
/// Implemented by `MultiRangeBuffer` to allow `Buffer` to track its virtual
/// buffer dependants without a direct type dependency.
pub trait VirtualBufferDependency: Send + Sync {
    /// Unique ID for this virtual buffer.
    fn id(&self) -> u64;
    /// Modification sequence number for ordering.
    fn modification_sequence_number(&self) -> i32;
    /// Whether [`Self::consume_modified_region`] would report anything for the
    /// given physical range.
    fn has_modified_region(&self, _address: u64, _size: u64) -> bool {
        true
    }
    /// Consume modified regions overlapping the given physical range.
    fn consume_modified_region(&self, address: u64, size: u64, action: &dyn Fn(u64, u64));
    /// Host buffer handle.
    fn handle(&self) -> BufferHandle;
    /// All `(physical_offset, virtual_offset, size)` mappings referencing `buffer`.
    fn physical_dependencies_for(&self, buffer: &Buffer) -> Vec<(u64, u64, u64)>;
}
use super::resource_kind::ResourceKind;
use super::{BufferStage, PAGE_SIZE};

static EXT_FLUSH_DIAG_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static EXT_FLUSH_WAIT_CNT: AtomicU64 = AtomicU64::new(0);
static EXT_FLUSH_WAIT_NS: AtomicU64 = AtomicU64::new(0);
/// `external_flush` waits split by the access that caused them, indexed by
/// `guest << 2 | write << 1 | hit` (see [`ext_flush_kind`]).
static EXT_FLUSH_KIND_CNT: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static EXT_FLUSH_KIND_NS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Classify the access behind the running `external_flush`: guest fault or
/// host access, read or write, and whether it touched GPU-modified bytes itself
/// (`hit`) or only shares a page with them.
fn ext_flush_kind(ranges: &BufferModifiedRangeList) -> usize {
    // A flush without a recorded access was requested directly: a host read.
    current_tracked_access().map_or(1, |access| {
        (usize::from(access.guest) << 2)
            | (usize::from(access.write) << 1)
            | usize::from(ranges.has_range(access.address, access.size))
    })
}

/// Whether the running `external_flush` is for a guest access that starts outside
/// of the GPU-modified bytes and merely shares a page with them.
fn is_beside_gpu_data(ranges: &BufferModifiedRangeList) -> bool {
    current_tracked_access()
        .is_some_and(|access| access.guest && !ranges.has_range(access.address, access.size))
}

#[inline]
fn ext_flush_diag_enabled() -> bool {
    *EXT_FLUSH_DIAG_ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
}

/// Prints `Buffer::external_flush` `wait_sync` summary (`RYUJINX_DIAG_STATS=1`).
#[allow(clippy::cast_precision_loss)]
pub fn dump_ext_flush_diag() {
    let cnt = EXT_FLUSH_WAIT_CNT.load(Ordering::Relaxed);
    let ns = EXT_FLUSH_WAIT_NS.load(Ordering::Relaxed);
    eprintln!("[diag-ext-flush] wait_sync={cnt}({:.1}ms)", ns as f64 / 1e6);

    let kinds: Vec<String> = ["host_read", "host_write", "guest_read", "guest_write"]
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let count = |hit: usize| EXT_FLUSH_KIND_CNT[(i << 1) | hit].load(Ordering::Relaxed);
            let ms =
                |hit: usize| EXT_FLUSH_KIND_NS[(i << 1) | hit].load(Ordering::Relaxed) as f64 / 1e6;
            format!(
                "{name}[hit={}({:.1}ms) shared_page={}({:.1}ms)]",
                count(1),
                ms(1),
                count(0),
                ms(0),
            )
        })
        .collect();
    eprintln!("[diag-ext-flush-kind] {}", kinds.join(" "));
}

// ---------------------------------------------------------------------------
// Renderer operations trait
// ---------------------------------------------------------------------------

/// Operations that [`Buffer`] needs from a host renderer.
///
/// This is trait-object-safe so `Buffer` does not need to be generic over
/// the renderer type.
pub trait BufferRendererOps: Send + Sync {
    /// Create a host buffer.
    fn create_buffer(&self, size: i32, access: BufferAccess) -> BufferHandle;
    /// Create a sparse host buffer from existing storage ranges.
    fn create_buffer_sparse(&self, storages: &[BufferRange]) -> BufferHandle;
    /// Delete a host buffer.
    fn delete_buffer(&self, buffer: BufferHandle);
    /// Upload data to a host buffer.
    fn set_buffer_data(&self, buffer: BufferHandle, offset: i32, data: &[u8]);
    /// Download data from a host buffer.
    fn get_buffer_data(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8>;
    /// Download data from a host buffer whose target GPU writes have already
    /// been synchronized via [`Self::wait_sync`].
    fn get_buffer_data_synced(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
        self.get_buffer_data(buffer, offset, size)
    }
    /// Copy between host buffers.
    fn copy_buffer(
        &self,
        src: BufferHandle,
        dst: BufferHandle,
        src_offset: i32,
        dst_offset: i32,
        size: i32,
    );
    /// Clear a host buffer sub-range with a repeating 32-bit value.
    fn clear_buffer(&self, _buffer: BufferHandle, _offset: i32, _size: i32, _value: u32) {}
    /// Wait for a GPU sync number to be reached.
    fn wait_sync(&self, sync_number: u64);
    /// Create a host sync at the given sync number.
    fn create_sync(&self, id: u64, strict: bool);
    /// Run an action on the background context thread.
    fn background_context_action(&self, action: Box<dyn FnOnce() + Send>);
}

/// GPU context operations that [`Buffer`] needs.
///
/// Provides sync numbers, sequence numbers, and migration registration.
pub trait BufferContextOps: Send + Sync {
    /// Current sync number.
    fn sync_number(&self) -> u64;
    /// Current sequence number.
    fn sequence_number(&self) -> i32;
    /// Register a sync action handler (called at next sync point).
    fn register_sync_action(
        &self,
        action: Box<dyn crate::synchronization::SyncActionHandler + Send>,
    );
    /// Register a buffer migration for cleanup.
    fn register_buffer_migration(&self, migration: Arc<BufferMigration>);
    /// Host GPU memory type used for buffer backing heuristics.
    fn system_memory_type(&self) -> ryujinx_graphics_gal::SystemMemoryType {
        ryujinx_graphics_gal::SystemMemoryType::DedicatedMemory
    }
    /// Whether the host renderer supports native sparse buffers.
    fn supports_sparse_buffer(&self) -> bool {
        false
    }
    /// Notify the context that a buffer replaced its backing handle in-place
    /// (so channel `BufferManager`s rebind live handles).
    fn notify_buffer_recreated(&self) {}
    /// Shared generation counter bumped by [`Self::notify_buffer_recreated`].
    fn buffer_generation(&self) -> u64 {
        0
    }
    /// Monotonic epoch bumped whenever a global-BDA-writing compute/graphics
    /// shader executes (used to invalidate CPU volatile-page upload hashes).
    fn bda_write_epoch(&self) -> u64 {
        0
    }
    /// Monotonic presented frame number (used for idle buffer LRU eviction).
    fn frame_number(&self) -> u64 {
        0
    }
    /// True when the host GPU has <= 6 GiB of VRAM so buffer caches use tighter
    /// physical and multi-range budgets to avoid system-RAM spill.
    fn is_low_vram_host(&self) -> bool {
        false
    }
}

/// Paces the command buffer submissions that get the results the CPU reads back
/// going before it asks for them.
///
/// One submission per GPU write would overflow the 16-slot command buffer ring in
/// compute frames with hundreds of per-dispatch semaphores (e.g. MKW's 626 submits
/// per frame).
struct ReadbackSubmitPacer {
    last_ns: AtomicU64,
    /// Whether a write came too soon after the last submission. The first sync
    /// after the cooldown makes up for it, even if it is for another buffer.
    owed: AtomicBool,
}

impl ReadbackSubmitPacer {
    const COOLDOWN_NS: u64 = 2_000_000;

    const fn new() -> Self {
        Self {
            last_ns: AtomicU64::new(0),
            owed: AtomicBool::new(false),
        }
    }

    /// Whether to submit at a sync for a buffer the GPU wrote, which the CPU is
    /// known to read back if `read_back`.
    fn should_submit(&self, read_back: bool, now_ns: impl FnOnce() -> u64) -> bool {
        if !read_back && !self.owed.load(Ordering::Relaxed) {
            return false;
        }
        let now_ns = now_ns();
        let last_ns = self.last_ns.load(Ordering::Relaxed);
        let submit = now_ns.saturating_sub(last_ns) >= Self::COOLDOWN_NS;
        if submit {
            self.last_ns.store(now_ns, Ordering::Relaxed);
        }
        self.owed.store(!submit, Ordering::Relaxed);
        submit
    }
}

/// [`SyncActionHandler`] bridging a weak [`Buffer`] reference to [`GpuContext`].
struct BufferSyncAction(Weak<Buffer>);

impl crate::synchronization::SyncActionHandler for BufferSyncAction {
    fn sync_pre_action(&mut self, _syncpoint: bool) -> bool {
        let Some(buf) = self.0.upgrade() else {
            return true;
        };
        if buf.buffer_inherited.load(Ordering::Acquire) {
            return true;
        }
        if buf.reference_count.load(Ordering::Acquire) == 0 {
            return false;
        }
        if buf.backing_state.read().should_change_backing() || buf.should_move_to_host() {
            buf.change_backing();
        }
        // Return `false` so `GpuContext::create_host_sync_if_needed` retains
        // this handler for `sync_action` after `create_sync` (mirrors C#
        // `Buffer.SyncPreAction`).
        false
    }

    fn prefers_strict_sync(&self) -> bool {
        // Results read before their submission are still flushed on demand by
        // `VulkanDevice::wait_sync`.
        static PACER: ReadbackSubmitPacer = ReadbackSubmitPacer::new();
        let read_back = self.0.upgrade().is_some_and(|b| b.is_read_back());
        PACER.should_submit(
            read_back,
            ryujinx_common::performance_counter::PerformanceCounter::elapsed_nanoseconds,
        )
    }

    fn sync_action(&mut self, _syncpoint: bool) -> bool {
        let Some(buf) = self.0.upgrade() else {
            return true;
        };
        buf.sync_action_registered.store(false, Ordering::Release);
        if buf.buffer_inherited.load(Ordering::Acquire) {
            return true;
        }
        if buf.use_granular {
            // Snapshot modified spans before releasing `modified_ranges` so
            // `register_external_flush_range` / `synchronize_memory` never hold
            // `modified_ranges` across `MemoryTracking`'s tracking lock.
            let spans: Vec<(u64, u64)> = {
                let modified_ranges = buf.modified_ranges.read();
                let collected = std::cell::RefCell::new(Vec::new());
                if let Some(ref ranges) = *modified_ranges {
                    ranges.get_ranges(buf.address, buf.size(), &|addr, sz| {
                        collected.borrow_mut().push((addr, sz));
                    });
                }
                collected.into_inner()
            };
            for (addr, sz) in spans {
                buf.register_external_flush_range(addr, sz);
                buf.synchronize_memory(addr, sz);
            }
        } else {
            buf.register_external_flush_range(buf.address, buf.size());
            buf.synchronize_memory(buf.address, buf.size());
        }
        true
    }
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Size threshold above which granular (multi-region) tracking is used.
const GRANULAR_BUFFER_THRESHOLD: u64 = 4096;

/// Smallest buffer a backend may place out of the CPU's reach (the Vulkan
/// backend's `MIN_VRAM_BUFFER_SIZE`).
const MIN_DEVICE_BACKED_SIZE: u64 = 64 * 1024;

/// Dirty pages following a synchronized range that are uploaded along with it.
///
/// Uniform and vertex data is streamed through ring buffers page after page but
/// bound in small pieces; batching turns one reprotect and one upload per page
/// into one of each per run.
const SYNC_READ_AHEAD_PAGES: usize = 15;

/// Largest write-tracked upload that is checked for unchanged pages.
const MAX_HASHED_UPLOAD_SIZE: u64 = 16 * PAGE_SIZE;

/// Bit flags recording which graphics binding kinds have bound a [`Buffer`],
/// allowing `force_dirty` on UBO-only buffers to skip IB/VB/SSBO sync sweeps.
pub const BOUND_KIND_IB: u8 = 1 << 0;
/// Vertex buffer binding kind bit.
pub const BOUND_KIND_VB: u8 = 1 << 1;
/// Storage buffer binding kind bit.
pub const BOUND_KIND_SSBO: u8 = 1 << 2;
/// Uniform buffer binding kind bit.
pub const BOUND_KIND_UBO: u8 = 1 << 3;
/// Transform feedback binding kind bit.
pub const BOUND_KIND_TF: u8 = 1 << 4;

/// Process-wide generation bumped whenever any [`Buffer`] receives a
/// `force_dirty` or virtual-dependency update, allowing [`super::BufferManager`]
/// to skip unchanged per-draw sync loops in `O(1)` when `sequence_number` is
/// also unchanged.
static GLOBAL_FORCE_DIRTY_GEN: AtomicU64 = AtomicU64::new(1);

/// Current global `Buffer::force_dirty` generation counter.
#[inline]
#[must_use]
pub fn global_force_dirty_gen() -> u64 {
    GLOBAL_FORCE_DIRTY_GEN.load(Ordering::Acquire)
}
static GLOBAL_FDG_IB: AtomicU64 = AtomicU64::new(1);
static GLOBAL_FDG_VB: AtomicU64 = AtomicU64::new(1);
static GLOBAL_FDG_SSBO: AtomicU64 = AtomicU64::new(1);
static GLOBAL_FDG_UBO: AtomicU64 = AtomicU64::new(1);
static GLOBAL_FDG_TF: AtomicU64 = AtomicU64::new(1);
static LAST_UBO_DIRTY_PTR: AtomicUsize = AtomicUsize::new(0);

/// Snapshot of the global buffer force-dirty generation counter.
#[inline]
#[must_use]
pub fn global_buffer_force_dirty_gen() -> u64 {
    GLOBAL_FORCE_DIRTY_GEN.load(Ordering::Acquire)
}

/// Snapshot of the per-kind global force-dirty generations `(ib, vb, ssbo, ubo, tf)`.
#[inline]
#[must_use]
pub fn global_buffer_fdg_by_kind() -> (u64, u64, u64, u64, u64) {
    (
        GLOBAL_FDG_IB.load(Ordering::Acquire),
        GLOBAL_FDG_VB.load(Ordering::Acquire),
        GLOBAL_FDG_SSBO.load(Ordering::Acquire),
        GLOBAL_FDG_UBO.load(Ordering::Acquire),
        GLOBAL_FDG_TF.load(Ordering::Acquire),
    )
}

/// Raw pointer identity of the most recent UBO-bound [`Buffer`] dirtied by
/// [`Buffer::force_dirty`], used when `delta_ubo_fdg == 1` to sync only matching slots.
#[inline]
#[must_use]
pub fn last_ubo_force_dirty_ptr() -> usize {
    LAST_UBO_DIRTY_PTR.load(Ordering::Acquire)
}

// ---------------------------------------------------------------------------
// Buffer
// ---------------------------------------------------------------------------

/// Cached per-page 128-bit content hashes for volatile-tracked pages.
#[derive(Default)]
struct VolatilePageHashes {
    bda_epoch: u64,
    hashes: HashMap<u32, (u32, u64, u64)>,
}

/// Decides whether checking write-tracked uploads for unchanged pages pays off.
///
/// Guests often rewrite whole pages with the constants they already held, but a
/// buffer whose content really changes every time would only pay for hashing.
/// Uploads run on the GPU thread; a lost update merely skews the heuristic.
#[derive(Default)]
struct UploadDedup {
    /// Pages checked in the current sample.
    sampled: AtomicU32,
    /// Pages of the current sample that turned out unchanged.
    unchanged: AtomicU32,
    /// Uploads left to pass through unchecked after a poor sample.
    backoff: AtomicU32,
}

impl UploadDedup {
    /// Pages per sample.
    const SAMPLE_PAGES: u32 = 128;
    /// A sample must find at least one unchanged page in this many.
    const MIN_UNCHANGED_RATIO: u32 = 8;
    /// Uploads passed through before sampling again.
    const BACKOFF_UPLOADS: u32 = 1024;

    /// Whether the next upload should be checked.
    fn should_check(&self) -> bool {
        let backoff = self.backoff.load(Ordering::Relaxed);
        if backoff == 0 {
            return true;
        }
        self.backoff.store(backoff - 1, Ordering::Relaxed);
        false
    }

    /// Record the result of one checked upload.
    fn record(&self, unchanged: u32, pages: u32) {
        let sampled = self.sampled.load(Ordering::Relaxed) + pages;
        let unchanged = self.unchanged.load(Ordering::Relaxed) + unchanged;
        if sampled < Self::SAMPLE_PAGES {
            self.sampled.store(sampled, Ordering::Relaxed);
            self.unchanged.store(unchanged, Ordering::Relaxed);
            return;
        }
        self.sampled.store(0, Ordering::Relaxed);
        self.unchanged.store(0, Ordering::Relaxed);
        if unchanged < sampled / Self::MIN_UNCHANGED_RATIO {
            self.backoff.store(Self::BACKOFF_UPLOADS, Ordering::Relaxed);
        }
    }
}

/// Fast 128-bit content hash over guest write-back RAM pages (~80 ns / 4 KiB).
#[inline]
fn hash_bytes_128(bytes: &[u8]) -> (u64, u64) {
    const K1: u64 = 0x9E37_79B9_7F4A_7C15;
    const K2: u64 = 0xBF58_476D_1CE4_E5B9;
    let mut h1 = (bytes.len() as u64).wrapping_mul(K1) ^ 0x517C_C1B7_2722_0A95;
    let mut h2 = (bytes.len() as u64).wrapping_mul(K2) ^ 0x94D0_49BB_1331_11EB;

    let chunks = bytes.chunks_exact(16);
    let rem = chunks.remainder();
    for c in chunks {
        let lo = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        let hi = u64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]);
        h1 = (h1 ^ lo).wrapping_mul(K1).rotate_left(27);
        h2 = (h2 ^ hi).wrapping_mul(K2).rotate_left(31);
        h1 = h1.wrapping_add(h2);
    }

    if !rem.is_empty() {
        let mut tail = [0u8; 16];
        tail[..rem.len()].copy_from_slice(rem);
        let lo = u64::from_le_bytes([
            tail[0], tail[1], tail[2], tail[3], tail[4], tail[5], tail[6], tail[7],
        ]);
        let hi = u64::from_le_bytes([
            tail[8], tail[9], tail[10], tail[11], tail[12], tail[13], tail[14], tail[15],
        ]);
        h1 = (h1 ^ lo).wrapping_mul(K1).rotate_left(27);
        h2 = (h2 ^ hi).wrapping_mul(K2).rotate_left(31);
    }

    // Final cross-lane avalanche mix.
    h1 ^= h2.rotate_right(19);
    h1 = h1.wrapping_mul(K2);
    h2 ^= h1.rotate_right(23);
    h2 = h2.wrapping_mul(K1);
    (h1 ^ (h1 >> 31), h2 ^ (h2 >> 29))
}

/// Hand-off of freshly dirtied BDA-exposed [`Buffer`]s to the BDA page table.
///
/// Raw `PhysicalStorageBuffer64` reads bypass every binding slot, so no binding
/// check uploads such a buffer before a draw. Queueing it as it is dirtied lets
/// the page table upload only what changed instead of checking every buffer.
#[derive(Default)]
pub struct BdaDirtyQueue {
    /// Lock-free mirror of `!buffers.is_empty()`.
    has_pending: AtomicBool,
    /// Buffers dirtied since the last [`Self::drain`], each at most once.
    buffers: Mutex<Vec<Weak<Buffer>>>,
}

impl BdaDirtyQueue {
    /// Whether any BDA-exposed buffer was dirtied since the last drain.
    #[inline]
    #[must_use]
    pub fn has_pending(&self) -> bool {
        self.has_pending.load(Ordering::Acquire)
    }

    fn push(&self, buffer: Weak<Buffer>) {
        let mut buffers = self.buffers.lock();
        buffers.push(buffer);
        self.has_pending.store(true, Ordering::Release);
    }

    /// Upload the dirty spans of every queued buffer.
    ///
    /// The queue lock is not held while uploading: guest threads push into it
    /// from inside the memory tracking lock, which uploads take as well.
    pub fn drain(&self) {
        if !self.has_pending() {
            return;
        }
        let mut dirtied = {
            let mut buffers = self.buffers.lock();
            self.has_pending.store(false, Ordering::Release);
            std::mem::take(&mut *buffers)
        };
        #[allow(clippy::iter_with_drain)]
        for buffer in dirtied.drain(..) {
            if let Some(buffer) = buffer.upgrade() {
                buffer.sync_bda_dirty();
            }
        }
        // Hand the allocation back for the next batch.
        let mut buffers = self.buffers.lock();
        if buffers.is_empty() {
            *buffers = dirtied;
        }
    }
}

/// GPU buffer. Stores vertex/index/uniform/storage data.
///
/// Manages guest-to-host memory synchronization, dirty page tracking,
/// GPU-modified range tracking, and backing memory type management.
pub struct Buffer {
    // -- Core state --
    /// Host buffer handle (raw `u64` stored atomically to avoid lock overhead on every bind).
    handle: AtomicU64,
    /// Start address in guest memory.
    address: u64,
    /// Size in bytes.
    size: AtomicU64,
    /// Incremented on unmap or dispose.
    unmapped_sequence: AtomicI32,
    /// Whether this buffer can be used in sparse mappings.
    sparse_compatible: bool,

    // -- Backing state --
    /// Usage tracking for backing type decisions.
    backing_state: RwLock<BufferBackingState>,
    /// Cached immutable `BufferBackingState::can_swap` flag (false on Vulkan /
    /// unified memory) so hot uploads avoid `RwLock::write()` completely.
    can_swap_backing: bool,

    // -- Memory tracking --
    /// Granular tracking (for buffers > 4KB).
    memory_tracking_granular: Option<MultiRegionHandle>,
    /// Simple tracking (for buffers <= 4KB).
    memory_tracking: Option<RegionHandle>,
    /// Whether granular tracking is used.
    use_granular: bool,

    // -- Modified ranges --
    /// Fast atomic flag indicating whether `modified_ranges` has ever been created.
    has_modified_ranges: AtomicBool,
    /// GPU-modified ranges. Lazily created on first modification.
    modified_ranges: RwLock<Option<BufferModifiedRangeList>>,

    // -- Dirty tracking --
    /// Internal sequence number for sync dedup.
    sequence_number: AtomicI32,
    /// Whether a sync action is registered.
    sync_action_registered: AtomicBool,
    /// Whether this buffer has ever waited on a GPU sync in `external_flush`
    /// (marks genuine CPU-readback buffers for early async queue submission).
    has_external_flushed: AtomicBool,
    /// Whether the guest CPU ever read GPU-written data of this buffer, or of one
    /// merged into it. It most likely will again.
    had_guest_readback: AtomicBool,
    /// Whether the current backing was requested in host memory because of
    /// `had_guest_readback`.
    host_backed: AtomicBool,
    /// Whether this buffer was inherited (replaced by a merged buffer).
    buffer_inherited: AtomicBool,
    /// Reference count.
    reference_count: AtomicI32,
    /// Start of known-dirty region (`NO_DIRTY` when none; read lock-free on the hot path).
    dirty_start: AtomicU64,
    /// End of known-dirty region.
    dirty_end: AtomicU64,
    /// Serializes multi-field updates to `(dirty_start, dirty_end)`.
    dirty_lock: Mutex<()>,
    /// Monotonic counter incremented on every [`Self::force_dirty`] call so
    /// [`BufferManager`] per-slot caches detect inline UBO/precise dirties in O(1).
    force_dirty_gen: AtomicU64,
    /// Monotonic counter incremented only when [`Self::force_tracking_dirty`]
    /// marks page-table tracking dirty (not for single-span inline dirties).
    granular_fdg: AtomicU64,
    /// Bitmask of `BOUND_KIND_*` flags indicating which binding slots hold this buffer.
    bound_kinds: AtomicU8,
    /// Cached host Vulkan 64-bit buffer device address (`0` until resolved;
    /// cleared automatically in `change_backing` / `dispose_data`).
    cached_host_bda: AtomicU64,
    /// Whether shaders can reach this buffer through the BDA page table.
    bda_exposed: AtomicBool,
    /// Where to report inline dirties while `bda_exposed`.
    bda_queue: OnceLock<Arc<BdaDirtyQueue>>,
    /// Whether this buffer currently sits in `bda_queue`.
    bda_queued: AtomicBool,
    /// Span `(start, end)` whose page tracking has to be checked by the next
    /// [`Self::sync_bda_dirty`], on top of the inline dirty span.
    bda_tracked_dirty: Mutex<Option<(u64, u64)>>,
    /// Fast atomic flag indicating `volatile_page_hashes` is non-empty so
    /// invalidation on non-volatile buffers avoids taking a lock.
    has_volatile_hashes: AtomicBool,
    /// Per-page 128-bit content hashes `(len, h1, h2)` for pages that have
    /// transitioned to `volatile` tracking, skipping redundant GPU
    /// `set_buffer_data` uploads when guest RAM bytes are unchanged across
    /// `sequence_number` advances.
    volatile_page_hashes: Mutex<VolatilePageHashes>,
    /// Whether write-tracked uploads are currently checked against
    /// `volatile_page_hashes` as well.
    upload_dedup: UploadDedup,

    // -- External references --
    /// Renderer operations.
    renderer: Arc<dyn BufferRendererOps>,
    /// Physical memory for guest read/write.
    physical_memory: Arc<PhysicalMemory>,
    /// GPU context operations.
    context: Arc<dyn BufferContextOps>,

    // -- Virtual buffer dependencies --
    /// Fast atomic flag indicating whether any virtual dependencies are registered.
    has_virtual_deps: AtomicBool,
    /// Last presented frame number in which this buffer was bound or accessed.
    last_used_frame: AtomicU64,
    /// Virtual (multi-range) buffers that depend on this physical buffer.
    virtual_dependencies: RwLock<Vec<Weak<dyn VirtualBufferDependency>>>,
    /// Weak self-handle used to register sync and tracking callbacks without leaking cycles.
    self_weak: Weak<Self>,
}

// Dirty sentinel: u64::MAX means "no dirty region".
const NO_DIRTY: u64 = u64::MAX;

thread_local! {
    /// Reusable per-thread scratch buffer for guest->host buffer uploads
    /// (eliminates both per-sync heap allocations and repeated stack zeroing).
    static BUFFER_SYNC_SCRATCH: std::cell::RefCell<Vec<u8>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Read `len` bytes from `phys` at `addr` into a reusable thread-local scratch
/// buffer and pass the slice to `upload` (falling back to a direct `get_span`
/// only for huge `> 256 KiB` uploads so thread-local memory stays bounded).
#[inline]
fn with_sync_bytes(phys: &PhysicalMemory, addr: u64, len: usize, upload: impl FnOnce(&[u8])) {
    if len <= 256 * 1024 {
        BUFFER_SYNC_SCRATCH.with(|cell| {
            let mut buf = cell.borrow_mut();
            if buf.len() < len {
                buf.resize(len, 0);
            }
            let slice = &mut buf[..len];
            phys.read_bytes(addr, slice);
            upload(slice);
        });
    } else {
        let data = phys.get_span(addr, len, false);
        upload(&data);
    }
}

impl Buffer {
    /// Creates a new GPU buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        renderer: Arc<dyn BufferRendererOps>,
        physical_memory: Arc<PhysicalMemory>,
        context: Arc<dyn BufferContextOps>,
        address: u64,
        size: u64,
        stage: BufferStage,
        sparse_compatible: bool,
        base_buffers: &[&Self],
    ) -> Arc<Self> {
        let system_memory_type = context.system_memory_type();

        // Build backing state from base buffers.
        let mut backing_state =
            BufferBackingState::new(system_memory_type, size as usize, stage as u8);

        for base in base_buffers {
            backing_state.combine_state(&base.backing_state.read());
        }

        let had_guest_readback = base_buffers
            .iter()
            .any(|base| base.had_guest_readback.load(Ordering::Acquire));
        let access = backing_state.switch_access(sparse_compatible, had_guest_readback);
        let can_swap_backing = !matches!(
            system_memory_type,
            ryujinx_graphics_gal::SystemMemoryType::BackendManaged
                | ryujinx_graphics_gal::SystemMemoryType::UnifiedMemory
        );
        let handle = renderer.create_buffer(size as i32, access);

        let use_granular = size > GRANULAR_BUFFER_THRESHOLD;

        // Set up memory tracking.
        let base_handles: Option<Vec<RegionHandle>> = None;

        let (memory_tracking_granular, memory_tracking) = if use_granular {
            let granular = physical_memory.cpu_memory().begin_granular_tracking(
                address,
                size,
                base_handles,
                GRANULAR_BUFFER_THRESHOLD,
                ResourceKind::Buffer as i32,
                RegionFlags::UNALIGNED_ACCESS,
            );
            (Some(granular), None)
        } else {
            let tracking = physical_memory.cpu_memory().begin_tracking(
                address,
                size,
                ResourceKind::Buffer as i32,
                RegionFlags::UNALIGNED_ACCESS,
            );
            (None, Some(tracking))
        };

        let context_clone = context.clone();
        let renderer_clone = renderer.clone();
        let phys_clone = physical_memory;

        Arc::new_cyclic(|weak: &Weak<Self>| {
            // Wire precise CPU write interception so CPU writes punch dirty holes
            // in GPU-modified ranges instead of triggering unnecessary flushes.
            let precise_weak = weak.clone();
            // Host accesses carry their exact extent, so they only flush when
            // they touch GPU-modified bytes rather than the page around them.
            let filter_weak = weak.clone();
            let host_flush_filter: Arc<dyn Fn(u64, u64) -> bool + Send + Sync> =
                Arc::new(move |addr, sz| {
                    filter_weak
                        .upgrade()
                        .is_some_and(|b| b.host_access_needs_flush(addr, sz))
                });
            if let Some(ref granular) = memory_tracking_granular {
                granular.set_read_ahead(SYNC_READ_AHEAD_PAGES);
                granular.register_host_flush_filter(&host_flush_filter);
                granular.register_precise_action(
                    address,
                    size,
                    Arc::new(move |addr, sz, write| {
                        precise_weak
                            .upgrade()
                            .is_some_and(|b| b.precise_action(addr, sz, write))
                    }),
                );
            } else if let Some(ref tracking) = memory_tracking {
                tracking.register_host_flush_filter(host_flush_filter);
                tracking.register_precise_action(Box::new(move |addr, sz, write| {
                    precise_weak
                        .upgrade()
                        .is_some_and(|b| b.precise_action(addr, sz, write))
                }));
            }

            Self {
                handle: AtomicU64::new(handle.as_raw()),
                address,
                size: AtomicU64::new(size),
                unmapped_sequence: AtomicI32::new(0),
                sparse_compatible,
                backing_state: RwLock::new(backing_state),
                can_swap_backing,
                memory_tracking_granular,
                memory_tracking,
                use_granular,
                has_modified_ranges: AtomicBool::new(false),
                modified_ranges: RwLock::new(None),
                sequence_number: AtomicI32::new(context_clone.sequence_number().wrapping_sub(1)),
                sync_action_registered: AtomicBool::new(false),
                has_external_flushed: AtomicBool::new(false),
                had_guest_readback: AtomicBool::new(had_guest_readback),
                host_backed: AtomicBool::new(had_guest_readback),
                buffer_inherited: AtomicBool::new(false),
                reference_count: AtomicI32::new(1),
                dirty_start: AtomicU64::new(NO_DIRTY),
                dirty_end: AtomicU64::new(NO_DIRTY),
                dirty_lock: Mutex::new(()),
                force_dirty_gen: AtomicU64::new(0),
                granular_fdg: AtomicU64::new(0),
                bound_kinds: AtomicU8::new(0),
                cached_host_bda: AtomicU64::new(0),
                bda_exposed: AtomicBool::new(false),
                bda_queue: OnceLock::new(),
                bda_queued: AtomicBool::new(false),
                bda_tracked_dirty: Mutex::new(None),
                has_volatile_hashes: AtomicBool::new(false),
                volatile_page_hashes: Mutex::new(VolatilePageHashes::default()),
                upload_dedup: UploadDedup::default(),
                renderer: renderer_clone,
                physical_memory: phys_clone,
                last_used_frame: AtomicU64::new(context_clone.frame_number()),
                context: context_clone,
                has_virtual_deps: AtomicBool::new(false),
                virtual_dependencies: RwLock::new(Vec::new()),
                self_weak: weak.clone(),
            }
        })
    }

    // -----------------------------------------------------------------------
    // Accessors
    // -----------------------------------------------------------------------

    /// Host buffer handle.
    #[inline]
    pub fn handle(&self) -> BufferHandle {
        BufferHandle::from_raw(self.handle.load(Ordering::Acquire))
    }

    /// Monotonic generation incremented on every [`Self::force_dirty`] call.
    #[inline]
    #[must_use]
    pub fn force_dirty_gen(&self) -> u64 {
        self.force_dirty_gen.load(Ordering::Acquire)
    }

    /// Monotonic generation incremented only when granular/page tracking is forced dirty.
    #[inline]
    #[must_use]
    pub fn granular_fdg(&self) -> u64 {
        self.granular_fdg.load(Ordering::Acquire)
    }

    /// Record that this buffer is bound in `kind` (`BOUND_KIND_*`).
    #[inline]
    pub fn mark_bound_kind(&self, kind: u8) {
        if (self.bound_kinds.load(Ordering::Relaxed) & kind) != kind {
            self.bound_kinds.fetch_or(kind, Ordering::Release);
        }
    }

    /// Whether any virtual (multi-range) buffers currently depend on this buffer.
    #[inline]
    #[must_use]
    pub fn has_virtual_deps(&self) -> bool {
        self.has_virtual_deps.load(Ordering::Acquire)
    }

    /// Stamps `frame` as the most recent presented frame touching this buffer.
    #[inline]
    pub fn touch_used_frame(&self, frame: u64) {
        if self.last_used_frame.load(Ordering::Relaxed) != frame {
            self.last_used_frame.store(frame, Ordering::Relaxed);
        }
    }

    /// Last presented frame in which this buffer was bound or accessed.
    #[inline]
    #[must_use]
    pub fn last_used_frame(&self) -> u64 {
        self.last_used_frame.load(Ordering::Relaxed)
    }

    /// Returns `true` when this physical buffer is clean (never bound as a
    /// shader/TBO/BDA resource, no pending GPU writes, no external readbacks,
    /// no dependent virtual buffers, non-sparse) and can be safely evicted
    /// without leaving dangling `VkBufferView` / descriptor / BDA references.
    #[inline]
    #[must_use]
    pub fn is_safe_to_evict(&self) -> bool {
        !self.sparse_compatible
            && self.bound_kinds.load(Ordering::Acquire) == 0
            && self.cached_host_bda.load(Ordering::Acquire) == 0
            && !self.is_bda_exposed()
            && !self.has_virtual_deps.load(Ordering::Acquire)
            && !self.has_modified_ranges.load(Ordering::Acquire)
            && !self.has_external_flushed.load(Ordering::Acquire)
    }

    /// Start address in guest memory.
    pub const fn address(&self) -> u64 {
        self.address
    }

    /// Size in bytes.
    pub fn size(&self) -> u64 {
        self.size.load(Ordering::Acquire)
    }

    /// End address in guest memory.
    pub fn end_address(&self) -> u64 {
        self.address + self.size()
    }

    /// Unmapped sequence number.
    pub fn unmapped_sequence(&self) -> i32 {
        self.unmapped_sequence.load(Ordering::Acquire)
    }

    /// Whether this buffer supports sparse mappings.
    pub const fn sparse_compatible(&self) -> bool {
        self.sparse_compatible
    }

    /// Whether the CPU has read GPU-written data of this buffer before.
    fn is_read_back(&self) -> bool {
        self.has_external_flushed.load(Ordering::Acquire)
            || self.had_guest_readback.load(Ordering::Acquire)
    }

    /// Whether this buffer should be replaced by one in host memory, because the
    /// guest reads it back and the backend may have placed it out of the CPU's
    /// reach, where every read costs a GPU copy.
    ///
    /// Never the case while something refers to the backing by other means than
    /// its handle: shaders by device address, or sparse and virtual buffers.
    fn should_move_to_host(&self) -> bool {
        self.had_guest_readback.load(Ordering::Acquire)
            && !self.host_backed.load(Ordering::Acquire)
            && self.size() >= MIN_DEVICE_BACKED_SIZE
            && !self.is_bda_exposed()
            && self.cached_host_bda.load(Ordering::Acquire) == 0
            && !self.sparse_compatible
            && !self.has_virtual_deps.load(Ordering::Acquire)
            && self.backing_state.read().is_backend_managed()
    }

    /// Whether backing state is device-local.
    pub fn is_device_local(&self) -> bool {
        self.backing_state.read().is_device_local()
    }

    // -----------------------------------------------------------------------
    // Range operations
    // -----------------------------------------------------------------------

    /// Gets a sub-range aligned to page boundaries.
    pub fn get_range_aligned(&self, address: u64, size: u64, write: bool) -> BufferRange {
        let end = ((address + size + PAGE_MASK) & !PAGE_MASK) - self.address;
        let offset = address - self.address;
        BufferRange::with_write(self.handle(), offset as i32, (end - offset) as i32, write)
    }

    /// Gets a sub-range.
    pub fn get_range(&self, address: u64, size: u64, write: bool) -> BufferRange {
        self.touch_used_frame(self.context.frame_number());
        let offset = (address - self.address) as i32;
        BufferRange::with_write(self.handle(), offset, size as i32, write)
    }

    /// Check if a range overlaps this buffer.
    pub fn overlaps_with(&self, address: u64, end_address: u64) -> bool {
        self.address < end_address && address < self.end_address()
    }

    /// Check if a range is fully contained.
    pub fn fully_contains(&self, address: u64, size: u64) -> bool {
        address >= self.address && address + size <= self.end_address()
    }

    // -----------------------------------------------------------------------
    // Memory synchronization
    // -----------------------------------------------------------------------

    /// Returns the cached host Vulkan 64-bit buffer device address if previously
    /// queried (`0` if this buffer has never been exposed via BDA).
    #[inline]
    #[must_use]
    pub fn cached_host_bda_raw(&self) -> u64 {
        self.cached_host_bda.load(Ordering::Acquire)
    }

    /// Returns the cached host Vulkan 64-bit buffer device address, querying
    /// `renderer` once per backing handle and caching the immutable address.
    #[inline]
    pub fn cached_host_bda<R: ryujinx_graphics_gal::Renderer>(&self, renderer: &R) -> u64 {
        let cached = self.cached_host_bda.load(Ordering::Acquire);
        if cached != 0 {
            return cached;
        }
        let addr = renderer.get_buffer_device_address(self.handle());
        if addr != 0 {
            self.cached_host_bda.store(addr, Ordering::Release);
        }
        addr
    }

    /// Whether shaders can reach this buffer through the BDA page table.
    #[inline]
    #[must_use]
    pub fn is_bda_exposed(&self) -> bool {
        self.bda_exposed.load(Ordering::Acquire)
    }

    /// Mark this buffer reachable through the BDA page table: from now on it
    /// reports inline dirties to `queue`, starting with a check of all of it.
    ///
    /// Returns `false` if it was exposed already.
    pub fn expose_to_bda(&self, queue: &Arc<BdaDirtyQueue>) -> bool {
        if self.is_bda_exposed() {
            return false;
        }
        let queue = self.bda_queue.get_or_init(|| Arc::clone(queue));
        *self.bda_tracked_dirty.lock() = Some((self.address, self.end_address()));
        self.bda_exposed.store(true, Ordering::Release);
        self.enqueue_bda_dirty(queue);
        true
    }

    /// Stop reporting dirties after this buffer left the buffer cache.
    ///
    /// Returns whether it was exposed.
    pub fn withdraw_from_bda(&self) -> bool {
        self.bda_exposed.swap(false, Ordering::AcqRel)
    }

    fn enqueue_bda_dirty(&self, queue: &BdaDirtyQueue) {
        if !self.bda_queued.swap(true, Ordering::AcqRel) {
            queue.push(self.self_weak.clone());
        }
    }

    /// Upload everything that was reported dirty since the last call.
    fn sync_bda_dirty(&self) {
        // Cleared before looking at the dirty state, so that a write arriving
        // from here on queues this buffer again.
        self.bda_queued.swap(false, Ordering::AcqRel);
        if !self.is_bda_exposed() {
            return;
        }
        let tracked = self.bda_tracked_dirty.lock().take();
        if let Some((start, end)) = tracked {
            self.synchronize_memory(start, end - start);
        }
        self.sync_inline_dirty_only(self.address, self.size());
    }

    /// Cheap lock-free check for whether this buffer may have pending CPU-dirty
    /// pages or inline dirty bytes to upload on BDA draws.
    #[inline]
    #[must_use]
    pub fn has_pending_cpu_sync(&self) -> bool {
        self.has_pending_cpu_sync_for_seq(self.context.sequence_number())
    }

    /// [`Self::has_pending_cpu_sync`] for callers that already know the current
    /// sequence number.
    #[inline]
    #[must_use]
    pub fn has_pending_cpu_sync_for_seq(&self, ctx_seq: i32) -> bool {
        if self.dirty_start.load(Ordering::Acquire) != NO_DIRTY {
            return true;
        }
        if self.use_granular {
            return self
                .memory_tracking_granular
                .as_ref()
                .is_some_and(|g| g.has_pending_sync_for_seq(ctx_seq));
        }
        if ctx_seq == self.sequence_number.load(Ordering::Acquire) {
            return false;
        }
        self.memory_tracking
            .as_ref()
            .is_some_and(ryujinx_memory::tracking::RegionHandle::dirty_or_volatile)
    }

    /// Lock-free check that [`Self::synchronize_memory`] of the given range at
    /// `sequence_number` (and copying back virtual buffer writes first) would do
    /// nothing, so the host buffer can be bound as is.
    #[inline]
    #[must_use]
    pub fn is_synced_for_seq(&self, address: u64, size: u64, sequence_number: i32) -> bool {
        if self.has_pending_virtual_writes() {
            return false;
        }
        if size == 0 {
            return true;
        }
        if self.has_inline_dirty(address, size) {
            return false;
        }
        if let Some(ref granular) = self.memory_tracking_granular {
            return granular.is_clean_for_seq(address, size, sequence_number);
        }
        if self.sequence_number.load(Ordering::Acquire) == sequence_number {
            return true;
        }
        self.memory_tracking.as_ref().is_some_and(|tracking| {
            let clean = !tracking.dirty() && !tracking.is_volatile();
            if clean {
                tracking.note_clean_check();
            }
            clean
        })
    }

    /// Whether the pending inline dirty span overlaps the given range.
    #[inline]
    fn has_inline_dirty(&self, address: u64, size: u64) -> bool {
        let dirty_start = self.dirty_start.load(Ordering::Acquire);
        dirty_start != NO_DIRTY
            && address + size > dirty_start
            && address < self.dirty_end.load(Ordering::Acquire)
    }

    /// Synchronize guest-to-host memory for the given range.
    ///
    /// Overwrites buffer data if CPU writes were detected since last sync.
    pub fn synchronize_memory(&self, address: u64, size: u64) {
        let ctx_seq = self.context.sequence_number();

        if self.use_granular {
            if let Some(ref granular) = self.memory_tracking_granular {
                let load_direct = |addr: u64, sz: u64| {
                    self.load_region_tracked(addr, sz);
                };
                let load_volatile = |addr: u64, sz: u64| {
                    self.load_region_hashed(addr, sz);
                };
                let region_modified = |m_addr: u64, m_size: u64, was_volatile: bool| {
                    let load_fn: &dyn Fn(u64, u64) = if was_volatile {
                        &load_volatile
                    } else {
                        &load_direct
                    };
                    if self.has_modified_ranges.load(Ordering::Acquire) {
                        let modified_ranges = self.modified_ranges.read();
                        self.region_modified_inner(m_addr, m_size, &modified_ranges, load_fn);
                    } else {
                        self.region_modified_inner(m_addr, m_size, &None, load_fn);
                    }
                };
                granular.query_modified_seq_with_volatility(
                    address,
                    size,
                    &region_modified,
                    ctx_seq,
                );
            }
        } else {
            let current_seq = self.sequence_number.load(Ordering::Acquire);
            if ctx_seq != current_seq {
                if let Some(ref tracking) = self.memory_tracking {
                    if tracking.dirty_or_volatile() {
                        tracking.reprotect(false);

                        let buf_size = self.size();
                        let handled_by_ranges = if self.has_modified_ranges.load(Ordering::Acquire)
                        {
                            let modified_ranges = self.modified_ranges.read();
                            if let Some(ref ranges) = *modified_ranges {
                                let load_fn = |addr: u64, sz: u64| {
                                    self.load_region(addr, sz);
                                };
                                ranges.exclude_modified_regions(self.address, buf_size, &load_fn);
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if !handled_by_ranges {
                            if self.can_swap_backing {
                                self.backing_state.write().record_set();
                            }
                            let len = buf_size as usize;
                            let handle = self.handle();
                            with_sync_bytes(&self.physical_memory, self.address, len, |bytes| {
                                self.renderer.set_buffer_data(handle, 0, bytes);
                                if self.has_virtual_deps.load(Ordering::Acquire) {
                                    self.copy_bytes_to_dependant_virtual_buffers(
                                        self.address,
                                        bytes,
                                    );
                                }
                            });
                        }

                        self.sequence_number.store(ctx_seq, Ordering::Release);
                        if self.dirty_start.load(Ordering::Acquire) != NO_DIRTY {
                            let _guard = self.dirty_lock.lock();
                            self.dirty_start.store(NO_DIRTY, Ordering::Release);
                        }
                    }
                }
            }
        }

        self.sync_inline_dirty_only(address, size);
    }

    /// Flush only the coalesced inline `dirty_start..dirty_end` span overlapping
    /// `[address, address + size)` without scanning granular page tracking.
    #[inline]
    pub fn sync_inline_dirty_only(&self, address: u64, size: u64) {
        // Handle dirty region (single atomic load on the clean fast path).
        if self.dirty_start.load(Ordering::Acquire) != NO_DIRTY {
            let maybe_range = {
                let _guard = self.dirty_lock.lock();
                let dirty_start = self.dirty_start.load(Ordering::Relaxed);
                if dirty_start == NO_DIRTY {
                    None
                } else {
                    let dirty_end = self.dirty_end.load(Ordering::Relaxed);
                    let end = address + size;
                    if end > dirty_start && address < dirty_end {
                        self.dirty_start.store(NO_DIRTY, Ordering::Release);
                        Some((dirty_start, dirty_end))
                    } else {
                        None
                    }
                }
            };
            if let Some((dirty_start, dirty_end)) = maybe_range {
                if self.has_modified_ranges.load(Ordering::Acquire) {
                    let modified_ranges = self.modified_ranges.read();
                    if let Some(ref ranges) = *modified_ranges {
                        let load_fn = |addr: u64, sz: u64| {
                            self.load_region(addr, sz);
                        };
                        ranges.exclude_modified_regions(
                            dirty_start,
                            dirty_end - dirty_start,
                            &load_fn,
                        );
                    } else {
                        self.load_region(dirty_start, dirty_end - dirty_start);
                    }
                } else {
                    self.load_region(dirty_start, dirty_end - dirty_start);
                }
            }
        }
    }

    /// Load a region from guest memory into the host buffer.
    fn load_region(&self, m_address: u64, m_size: u64) {
        if self.has_volatile_hashes.load(Ordering::Acquire) {
            self.invalidate_volatile_hashes_range(m_address, m_size);
        }
        if self.can_swap_backing {
            self.backing_state.write().record_set();
        }
        let offset = (m_address - self.address) as i32;
        let len = m_size as usize;
        let handle = self.handle();
        with_sync_bytes(&self.physical_memory, m_address, len, |bytes| {
            self.renderer.set_buffer_data(handle, offset, bytes);
            if self.has_virtual_deps.load(Ordering::Acquire) {
                self.copy_bytes_to_dependant_virtual_buffers(m_address, bytes);
            }
        });
    }

    /// Upload a guest region that write tracking reported dirty, skipping
    /// unchanged pages while that pays off for this buffer.
    fn load_region_tracked(&self, m_address: u64, m_size: u64) {
        if m_size <= MAX_HASHED_UPLOAD_SIZE && self.upload_dedup.should_check() {
            let (unchanged, pages) = self.load_region_hashed(m_address, m_size);
            self.upload_dedup.record(unchanged, pages);
        } else {
            self.load_region(m_address, m_size);
        }
    }

    /// Upload a guest region, skipping individual 4 KiB pages whose 128-bit
    /// content hash matches the last uploaded snapshot (and whose BDA write
    /// epoch has not advanced). Returns `(unchanged pages, checked pages)`.
    fn load_region_hashed(&self, m_address: u64, m_size: u64) -> (u32, u32) {
        if m_size == 0 {
            return (0, 0);
        }
        let mut unchanged_pages = 0;
        let mut checked_pages = 0;
        let cur_bda_epoch = self.context.bda_write_epoch();
        let base_page = self.address >> 12;
        let handle = self.handle();
        let end_address = m_address + m_size;

        with_sync_bytes(&self.physical_memory, m_address, m_size as usize, |bytes| {
            let mut vh = self.volatile_page_hashes.lock();
            if vh.bda_epoch != cur_bda_epoch {
                vh.hashes.clear();
                vh.bda_epoch = cur_bda_epoch;
                self.has_volatile_hashes.store(false, Ordering::Release);
            }

            let mut cur_addr = m_address;
            let mut run_start_addr: Option<u64> = None;
            let mut run_start_off = 0usize;
            let mut run_len = 0usize;

            let flush_run = |start_addr: u64, start_off: usize, len: usize| {
                if self.can_swap_backing {
                    self.backing_state.write().record_set();
                }
                let buf_offset = (start_addr - self.address) as i32;
                let run_bytes = &bytes[start_off..start_off + len];
                self.renderer.set_buffer_data(handle, buf_offset, run_bytes);
                if self.has_virtual_deps.load(Ordering::Acquire) {
                    self.copy_bytes_to_dependant_virtual_buffers(start_addr, run_bytes);
                }
            };

            while cur_addr < end_address {
                let next_page_boundary = (cur_addr & !PAGE_MASK) + PAGE_SIZE;
                let chunk_end = end_address.min(next_page_boundary);
                let chunk_len = (chunk_end - cur_addr) as usize;
                let rel_off = (cur_addr - m_address) as usize;
                let chunk_slice = &bytes[rel_off..rel_off + chunk_len];

                let page_aligned = cur_addr == self.address || (cur_addr & PAGE_MASK) == 0;
                let page_idx = ((cur_addr >> 12) - base_page) as u32;
                let unchanged = if page_aligned {
                    let (h1, h2) = hash_bytes_128(chunk_slice);
                    let entry = (chunk_len as u32, h1, h2);
                    if vh.hashes.get(&page_idx) == Some(&entry) {
                        true
                    } else {
                        vh.hashes.insert(page_idx, entry);
                        self.has_volatile_hashes.store(true, Ordering::Release);
                        false
                    }
                } else {
                    vh.hashes.remove(&page_idx);
                    false
                };

                checked_pages += 1;
                if unchanged {
                    unchanged_pages += 1;
                    if let Some(start_addr) = run_start_addr.take() {
                        flush_run(start_addr, run_start_off, run_len);
                        run_len = 0;
                    }
                } else if run_start_addr.is_some() {
                    run_len += chunk_len;
                } else {
                    run_start_addr = Some(cur_addr);
                    run_start_off = rel_off;
                    run_len = chunk_len;
                }

                cur_addr = chunk_end;
            }

            if let Some(start_addr) = run_start_addr {
                flush_run(start_addr, run_start_off, run_len);
            }
        });
        (unchanged_pages, checked_pages)
    }

    /// Clear cached volatile page hashes overlapping `[address, address + size)`.
    fn invalidate_volatile_hashes_range(&self, address: u64, size: u64) {
        if size == 0 || !self.has_volatile_hashes.load(Ordering::Acquire) {
            return;
        }
        let start = address.max(self.address);
        let end = address.saturating_add(size).min(self.end_address());
        if start >= end {
            return;
        }
        let base_page = self.address >> 12;
        let first = ((start >> 12) - base_page) as u32;
        let last = (((end - 1) >> 12) - base_page) as u32;
        let mut vh = self.volatile_page_hashes.lock();
        if last.saturating_sub(first) as usize >= vh.hashes.len() {
            vh.hashes.retain(|&p, _| p < first || p > last);
        } else {
            for p in first..=last {
                vh.hashes.remove(&p);
            }
        }
        if vh.hashes.is_empty() {
            self.has_volatile_hashes.store(false, Ordering::Release);
        }
    }

    /// Clear all cached volatile page hashes for this buffer.
    fn clear_volatile_hashes(&self) {
        if !self.has_volatile_hashes.load(Ordering::Acquire) {
            return;
        }
        self.volatile_page_hashes.lock().hashes.clear();
        self.has_volatile_hashes.store(false, Ordering::Release);
    }

    /// Called when a tracked region is modified by the CPU.
    fn region_modified_inner(
        &self,
        m_address: u64,
        m_size: u64,
        modified_ranges: &Option<BufferModifiedRangeList>,
        load_fn: &dyn Fn(u64, u64),
    ) {
        let m_address = m_address.max(self.address);
        let max_size = self.address + self.size() - m_address;
        let m_size = m_size.min(max_size);

        self.clear_dirty(m_address, m_size);

        if let Some(ref ranges) = *modified_ranges {
            ranges.exclude_modified_regions(m_address, m_size, load_fn);
        } else {
            load_fn(m_address, m_size);
        }
    }

    // -----------------------------------------------------------------------
    // Modified range tracking
    // -----------------------------------------------------------------------

    /// Ensure the modified range list is created.
    fn ensure_range_list(&self) {
        if self.has_modified_ranges.load(Ordering::Acquire) {
            return;
        }
        let mut ranges = self.modified_ranges.write();
        if ranges.is_none() {
            let address = self.address;
            let phys = self.physical_memory.clone();
            let renderer = self.renderer.clone();
            let context = self.context.clone();
            let weak = self.self_weak.clone();
            let fallback_handle = self.handle();

            *ranges = Some(BufferModifiedRangeList::new(
                Box::new(move |addr, size, _sync_number| {
                    let handle = weak.upgrade().map_or(fallback_handle, |b| b.handle());
                    let offset = (addr - address) as i32;
                    let data = renderer.get_buffer_data_synced(handle, offset, size as i32);
                    phys.write_untracked(addr, &data);
                }),
                Box::new(move || context.sync_number()),
            ));
            self.has_modified_ranges.store(true, Ordering::Release);
        }
    }

    /// Signal that a region was modified by the GPU.
    pub fn signal_modified(&self, address: u64, size: u64, stage: BufferStage) {
        if ext_flush_diag_enabled() {
            static SIG_LOG: AtomicU64 = AtomicU64::new(0);
            let n = SIG_LOG.fetch_add(1, Ordering::Relaxed);
            if n < 20 {
                eprintln!(
                    "[diag-buf-mod] #{n} buf={:#x}+{} mod={address:#x}+{size} stage={stage:?} sync={}",
                    self.address,
                    self.size(),
                    self.context.sync_number(),
                );
            }
        }
        self.ensure_range_list();

        if self
            .backing_state
            .write()
            .should_change_backing_for_stage(stage as u8)
        {
            self.try_register_sync_action();
        }

        if let Some(ref ranges) = *self.modified_ranges.read() {
            ranges.signal_modified(address, size);
        }
        self.invalidate_volatile_hashes_range(address, size);

        self.try_register_sync_action();
    }

    /// Clear modified ranges in a region whose host and guest bytes are both
    /// being replaced.
    pub fn clear_modified(&self, address: u64, size: u64) {
        // The replacement does not go through an upload, so cached content
        // hashes no longer describe what the host buffer holds.
        self.invalidate_volatile_hashes_range(address, size);
        if !self.has_modified_ranges.load(Ordering::Acquire) {
            return;
        }
        if let Some(ref ranges) = *self.modified_ranges.read() {
            ranges.clear(address, size);
        }
    }

    /// Check if a region has been modified by the GPU.
    pub fn is_modified(&self, address: u64, size: u64) -> bool {
        if !self.has_modified_ranges.load(Ordering::Acquire) {
            return false;
        }
        if let Some(ref ranges) = *self.modified_ranges.read() {
            ranges.has_range(address, size)
        } else {
            false
        }
    }

    // -----------------------------------------------------------------------
    // Sync actions
    // -----------------------------------------------------------------------

    /// Try to register a sync action if not already registered.
    fn try_register_sync_action(&self) {
        if !self.sync_action_registered.swap(true, Ordering::AcqRel) {
            self.context
                .register_sync_action(Box::new(BufferSyncAction(self.self_weak.clone())));
        }
    }

    /// Whether a host access to exactly `[address, address + size)` has to flush
    /// GPU-modified bytes to guest memory first.
    ///
    /// Accesses that miss every modified byte of the page do not. Neither does
    /// the comparing half of [`PhysicalMemory::write_with_redundancy_check`]:
    /// its bytes replace the GPU's, so they are marked for upload right here
    /// (which holds whether or not guest memory already contains them) instead
    /// of stalling on data that is about to be discarded.
    fn host_access_needs_flush(&self, address: u64, size: u64) -> bool {
        let stale = self
            .modified_ranges
            .read()
            .as_ref()
            .is_some_and(|ranges| ranges.is_guest_stale(address, size));
        if stale && is_overwriting(address, size) {
            self.force_dirty(address, size);
            return false;
        }
        stale
    }

    /// Register the external-flush callback on this buffer's tracking handle for
    /// `[address, address + size)` so CPU reads flush GPU-modified bytes first.
    fn register_external_flush_range(&self, address: u64, size: u64) {
        let weak = self.self_weak.clone();
        if let Some(ref granular) = self.memory_tracking_granular {
            // Every sync re-registers all modified ranges of the buffer, most
            // of which are still armed from earlier ones.
            let action: Arc<dyn Fn(u64, u64) + Send + Sync> = Arc::new(move |addr, sz| {
                if let Some(buf) = weak.upgrade() {
                    buf.external_flush(addr, sz);
                }
            });
            granular.arm_action(address, size, &action);
        } else if let Some(ref tracking) = self.memory_tracking {
            tracking.register_action(Box::new(move |addr, sz| {
                if let Some(buf) = weak.upgrade() {
                    buf.external_flush(addr, sz);
                }
            }));
        }
    }

    // -----------------------------------------------------------------------
    // Dirty tracking
    // -----------------------------------------------------------------------

    /// Whether this buffer currently has a pending CPU-dirty region awaiting upload.
    #[inline]
    #[must_use]
    pub fn has_dirty(&self) -> bool {
        self.dirty_start.load(Ordering::Acquire) != NO_DIRTY
    }

    /// Clear the dirty range that overlaps with the given region.
    fn clear_dirty(&self, address: u64, size: u64) {
        if self.dirty_start.load(Ordering::Acquire) == NO_DIRTY {
            return;
        }
        let _guard = self.dirty_lock.lock();
        let dirty_start = self.dirty_start.load(Ordering::Relaxed);
        if dirty_start != NO_DIRTY {
            let dirty_end = self.dirty_end.load(Ordering::Relaxed);
            let end = address + size;

            if end > dirty_start && address < dirty_end {
                if address <= dirty_start {
                    let new_start = if end < dirty_end { end } else { NO_DIRTY };
                    self.dirty_start.store(new_start, Ordering::Release);
                } else if end >= dirty_end {
                    self.dirty_end.store(address, Ordering::Release);
                }
            }
        }
    }

    /// Force a region to be dirty. Avoids reprotection, nullifies sequence check.
    pub fn force_dirty(&self, m_address: u64, m_size: u64) {
        if self.has_modified_ranges.load(Ordering::Acquire) {
            if let Some(ref ranges) = *self.modified_ranges.read() {
                ranges.clear(m_address, m_size);
            }
        }
        self.invalidate_volatile_hashes_range(m_address, m_size);

        let end = m_address + m_size;
        let need_tracking_dirty = {
            let _guard = self.dirty_lock.lock();
            let dirty_start = self.dirty_start.load(Ordering::Relaxed);

            if dirty_start == NO_DIRTY {
                self.dirty_end.store(end, Ordering::Relaxed);
                self.dirty_start.store(m_address, Ordering::Release);
                false
            } else {
                let dirty_end = self.dirty_end.load(Ordering::Relaxed);

                // If more than a page away, force tracking dirty instead.
                if (m_address as i64 - dirty_end as i64) >= PAGE_SIZE as i64
                    || (dirty_start as i64 - end as i64) >= PAGE_SIZE as i64
                {
                    true
                } else {
                    self.dirty_end.store(dirty_end.max(end), Ordering::Relaxed);
                    self.dirty_start
                        .store(dirty_start.min(m_address), Ordering::Release);
                    false
                }
            }
        };
        if need_tracking_dirty {
            self.force_tracking_dirty(m_address, m_size);
            if self.is_bda_exposed() {
                let mut tracked = self.bda_tracked_dirty.lock();
                *tracked = Some(tracked.map_or((m_address, end), |(start, tracked_end)| {
                    (start.min(m_address), tracked_end.max(end))
                }));
            }
        }
        self.publish_force_dirty();
    }

    /// Bump the force-dirty generations of this buffer and its binding kinds.
    ///
    /// Must run after the dirty state is in place: `BufferManager` samples a
    /// generation before checking that state, so it either sees the state or a
    /// generation that differs on its next check.
    fn publish_force_dirty(&self) {
        self.force_dirty_gen.fetch_add(1, Ordering::Release);
        GLOBAL_FORCE_DIRTY_GEN.fetch_add(1, Ordering::Release);
        let kinds = self.bound_kinds.load(Ordering::Acquire);
        if (kinds & BOUND_KIND_IB) != 0 {
            GLOBAL_FDG_IB.fetch_add(1, Ordering::Release);
        }
        if (kinds & BOUND_KIND_VB) != 0 {
            GLOBAL_FDG_VB.fetch_add(1, Ordering::Release);
        }
        if (kinds & BOUND_KIND_SSBO) != 0 {
            GLOBAL_FDG_SSBO.fetch_add(1, Ordering::Release);
        }
        if (kinds & BOUND_KIND_TF) != 0 {
            GLOBAL_FDG_TF.fetch_add(1, Ordering::Release);
        }
        if (kinds & BOUND_KIND_UBO) != 0 || kinds == 0 {
            LAST_UBO_DIRTY_PTR.store(std::ptr::from_ref(self) as usize, Ordering::Release);
            GLOBAL_FDG_UBO.fetch_add(1, Ordering::Release);
        }
        if self.is_bda_exposed() {
            if let Some(queue) = self.bda_queue.get() {
                self.enqueue_bda_dirty(queue);
            }
        }
    }

    /// Force memory tracking to mark region as dirty.
    fn force_tracking_dirty(&self, m_address: u64, m_size: u64) {
        self.granular_fdg.fetch_add(1, Ordering::Release);
        if self.use_granular {
            if let Some(ref granular) = self.memory_tracking_granular {
                granular.force_dirty(m_address, m_size);
            }
        } else if let Some(ref tracking) = self.memory_tracking {
            tracking.force_dirty();
            self.sequence_number.fetch_sub(1, Ordering::AcqRel);
        }
    }

    // -----------------------------------------------------------------------
    // Flush
    // -----------------------------------------------------------------------

    /// Flush a range back to guest memory.
    pub fn flush(&self, address: u64, size: u64, _sync_number: u64) {
        self.backing_state.write().record_flush();
        self.flush_impl(self.handle(), address, size);
    }

    /// Internal flush implementation.
    fn flush_impl(&self, handle: BufferHandle, address: u64, size: u64) {
        let offset = (address - self.address) as i32;
        let data = self.renderer.get_buffer_data(handle, offset, size as i32);
        self.physical_memory.write_untracked(address, &data);
    }

    /// Get a dispose action capturing the current handle.
    pub fn get_snapshot_dispose_action(&self) -> Box<dyn Fn() + Send + Sync> {
        let handle = self.handle();
        let renderer = self.renderer.clone();
        Box::new(move || {
            renderer.delete_buffer(handle);
        })
    }

    /// Get a flush action capturing the current handle.
    pub fn get_snapshot_flush_action(&self) -> BufferFlushAction {
        let handle = self.handle();
        let address = self.address;
        let renderer = self.renderer.clone();
        let phys = self.physical_memory.clone();
        Box::new(move |addr, size, _sync| {
            let offset = (addr - address) as i32;
            let data = renderer.get_buffer_data_synced(handle, offset, size as i32);
            phys.write_untracked(addr, &data);
        })
    }

    // -----------------------------------------------------------------------
    // External flush
    // -----------------------------------------------------------------------

    /// Flush modified ranges from another thread.
    ///
    /// Flushes all modifications before the active sync number, coalescing
    /// sibling pages within the same completed syncpoint (up to 2 MiB) in one
    /// readback and clearing their granular `pre_action` callbacks so sequential
    /// CPU reads across multi-page buffers avoid per-page SEH fault storms.
    ///
    /// A guest access beside the GPU data only takes its own page along. That much
    /// cannot be avoided: the fault does not tell how far the access reaches, and
    /// once the page is accessible the guest can read and overwrite the GPU data in
    /// it without another fault. The pages around it stay protected, though, so
    /// nothing in them has to be read back for a CPU that may never look at it.
    pub fn external_flush(&self, address: u64, size: u64) {
        const COALESCE_MAX_BYTES: u64 = 2 * 1024 * 1024;
        let has_newer = {
            let modified_ranges = self.modified_ranges.read();
            if let Some(ref ranges) = *modified_ranges {
                let page_mask = PAGE_MASK;
                let aligned_addr = address & !page_mask;
                let aligned_size = ((address + size + page_mask) & !page_mask) - aligned_addr;

                let current_sync = self.context.sync_number();
                let renderer = &self.renderer;
                let diag = ext_flush_diag_enabled();
                // Classified up front: flushing removes the ranges it looks at.
                let kind = if diag { ext_flush_kind(ranges) } else { 0 };
                let coalesce_bytes = if is_beside_gpu_data(ranges) {
                    0
                } else {
                    COALESCE_MAX_BYTES
                };
                let guest_read =
                    current_tracked_access().is_some_and(|access| access.guest && !access.write);
                let buf_addr = self.address;
                let buf_size = self.size();
                let (removed_spans, has_newer) = ranges.wait_for_and_flush_ranges_coalesced(
                    aligned_addr,
                    aligned_size,
                    coalesce_bytes,
                    current_sync,
                    &|sync| {
                        self.has_external_flushed.store(true, Ordering::Release);
                        if guest_read {
                            self.had_guest_readback.store(true, Ordering::Release);
                        }
                        let t0 = diag.then(std::time::Instant::now);
                        renderer.wait_sync(sync);
                        if let Some(t0) = t0 {
                            let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                            let n = EXT_FLUSH_WAIT_CNT.fetch_add(1, Ordering::Relaxed);
                            EXT_FLUSH_WAIT_NS.fetch_add(ns, Ordering::Relaxed);
                            EXT_FLUSH_KIND_CNT[kind].fetch_add(1, Ordering::Relaxed);
                            EXT_FLUSH_KIND_NS[kind].fetch_add(ns, Ordering::Relaxed);
                            if n < 15 {
                                eprintln!(
                                    "[diag-ext-flush] wait_sync #{n} buf={buf_addr:#x}+{buf_size} req={address:#x}+{size} sync={sync} access={:?} dt={:.2}ms",
                                    current_tracked_access(),
                                    ns as f64 / 1e6,
                                );
                            }
                        }
                    },
                );
                if let Some(ref granular) = self.memory_tracking_granular {
                    for (span_addr, span_size) in removed_spans {
                        let clear_start = span_addr & !page_mask;
                        let clear_end =
                            (span_addr.saturating_add(span_size) + page_mask) & !page_mask;
                        if clear_end > clear_start {
                            granular.clear_pre_actions_in_range(
                                clear_start,
                                clear_end - clear_start,
                                &|p_addr, p_sz| !ranges.is_guest_stale(p_addr, p_sz),
                            );
                        }
                    }
                }
                // The GPU thread may have recorded another write since. Arming the
                // page for that one is undone when the fault being handled lifts
                // the protection, so it has to happen again.
                has_newer || ranges.has_range(aligned_addr, aligned_size)
            } else {
                false
            }
        };
        if has_newer {
            self.try_register_sync_action();
        }
    }

    // -----------------------------------------------------------------------
    // Precise memory action
    // -----------------------------------------------------------------------

    /// Called on precise CPU writes. Punches holes in modified ranges.
    ///
    /// Returns `true` if the write was handled (skip flush-on-write).
    pub fn precise_action(&self, address: u64, size: u64, write: bool) -> bool {
        if !write {
            return false;
        }

        let max_address = address.max(self.address);
        let min_end = (address + size).min(self.end_address());

        if max_address >= min_end {
            return false;
        }

        self.force_dirty(max_address, min_end - max_address);
        true
    }

    // -----------------------------------------------------------------------
    // Unmap
    // -----------------------------------------------------------------------

    /// Called when part of the buffer's memory is unmapped.
    pub fn unmapped(&self, address: u64, size: u64) {
        if let Some(ref ranges) = *self.modified_ranges.read() {
            ranges.clear(address, size);
        }
        self.invalidate_volatile_hashes_range(address, size);
        self.unmapped_sequence.fetch_add(1, Ordering::AcqRel);
    }

    // -----------------------------------------------------------------------
    // Copy
    // -----------------------------------------------------------------------

    /// Copy all data from this buffer into another.
    pub fn copy_to(&self, destination: &Self, dst_offset: i32) {
        self.renderer.copy_buffer(
            self.handle(),
            destination.handle(),
            0,
            dst_offset,
            self.size() as i32,
        );
    }

    // -----------------------------------------------------------------------
    // Inheritance
    // -----------------------------------------------------------------------

    /// Inherit modified and dirty ranges from another buffer (during merge).
    pub fn inherit_modified_ranges(&self, from: &Arc<Self>) {
        from.buffer_inherited.store(true, Ordering::Release);

        let from_ranges = from.modified_ranges.read();
        if let Some(ref from_list) = *from_ranges {
            if from_list.has_ranges() {
                if from.sync_action_registered.load(Ordering::Acquire) {
                    self.try_register_sync_action();
                }

                self.ensure_range_list();

                let self_ranges = self.modified_ranges.read();
                if let Some(ref self_list) = *self_ranges {
                    let old_flush = from.get_snapshot_flush_action();

                    // Hold a strong `Arc<Buffer>` + extra refcount until the
                    // migration completes, then release it safely on dispose.
                    from.increment_reference_count();
                    let from_arc = Arc::clone(from);
                    let dispose_action: Box<dyn Fn() + Send + Sync> = Box::new(move || {
                        from_arc.decrement_reference_count();
                    });

                    let context = self.context.clone();

                    let register_range = |addr: u64, sz: u64| {
                        self.register_external_flush_range(addr, sz);
                    };

                    let register_migration = |migration: Arc<BufferMigration>| {
                        context.register_buffer_migration(migration);
                    };

                    self_list.inherit_ranges(
                        from_list,
                        from.address,
                        from.size(),
                        old_flush,
                        dispose_action,
                        &register_range,
                        &register_migration,
                        self.context.sync_number(),
                    );
                }
            }
        }

        // Inherit dirty region.
        let from_dirty = {
            let _guard = from.dirty_lock.lock();
            let s = from.dirty_start.load(Ordering::Relaxed);
            (s != NO_DIRTY).then(|| (s, from.dirty_end.load(Ordering::Relaxed)))
        };
        if let Some((from_dirty_start, from_dirty_end)) = from_dirty {
            self.force_dirty(from_dirty_start, from_dirty_end - from_dirty_start);
        }
    }

    // -----------------------------------------------------------------------
    // Backing changes
    // -----------------------------------------------------------------------

    /// Change the backing buffer type based on usage heuristics.
    pub fn change_backing(&self) {
        let read_back = self.had_guest_readback.load(Ordering::Acquire);
        let access = self
            .backing_state
            .write()
            .switch_access(self.sparse_compatible, read_back);
        self.host_backed.store(read_back, Ordering::Release);
        let new_handle = self.renderer.create_buffer(self.size() as i32, access);
        let old_handle = self.handle();

        self.renderer
            .copy_buffer(old_handle, new_handle, 0, 0, self.size() as i32);

        let mut migrated = false;
        if let Some(ref ranges) = *self.modified_ranges.read() {
            if ranges.has_ranges() {
                let dispose = self.get_snapshot_dispose_action();
                let flush = self.get_snapshot_flush_action();
                let context = self.context.clone();

                ranges.self_migration(
                    dispose,
                    flush,
                    self.address,
                    self.size(),
                    &|migration| context.register_buffer_migration(migration),
                    self.context.sync_number(),
                );
                migrated = true;
            }
            // Write-backs that started before the migration was in place look the
            // handle up themselves. They need the old one: the copy into the new
            // one has not executed yet.
            ranges.wait_for_write_backs();
        }

        self.handle.store(new_handle.as_raw(), Ordering::Release);
        self.cached_host_bda.store(0, Ordering::Release);
        self.clear_volatile_hashes();
        if !migrated {
            self.renderer.delete_buffer(old_handle);
        }
        self.context.notify_buffer_recreated();
    }

    // -----------------------------------------------------------------------
    // Reference counting
    // -----------------------------------------------------------------------

    /// Increment reference count.
    pub fn increment_reference_count(&self) {
        self.reference_count.fetch_add(1, Ordering::AcqRel);
    }

    /// Decrement reference count. Disposes data when it reaches zero.
    pub fn decrement_reference_count(&self) {
        if self.reference_count.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.dispose_data();
        }
    }

    /// Dispose the host buffer data (not tracking handles).
    pub fn dispose_data(&self) {
        if let Some(ref ranges) = *self.modified_ranges.read() {
            ranges.clear_all();
        }
        self.withdraw_from_bda();
        self.cached_host_bda.store(0, Ordering::Release);
        self.clear_volatile_hashes();
        self.renderer.delete_buffer(self.handle());
        self.unmapped_sequence.fetch_add(1, Ordering::AcqRel);
    }

    // -----------------------------------------------------------------------
    // Virtual buffer dependency management
    // -----------------------------------------------------------------------

    /// Add a virtual buffer dependency.
    pub fn add_virtual_dependency(&self, dep: Arc<dyn VirtualBufferDependency>) {
        self.virtual_dependencies.write().push(Arc::downgrade(&dep));
        self.has_virtual_deps.store(true, Ordering::Release);
    }

    /// Remove a virtual buffer dependency by its ID.
    pub fn remove_virtual_dependency(&self, id: u64) {
        let mut deps = self.virtual_dependencies.write();
        deps.retain(|w| w.upgrade().is_some_and(|d| d.id() != id));
        self.has_virtual_deps
            .store(!deps.is_empty(), Ordering::Release);
    }

    /// Whether this buffer has any virtual dependencies.
    pub fn has_virtual_dependencies(&self) -> bool {
        if !self.has_virtual_deps.load(Ordering::Acquire) {
            return false;
        }
        let deps = self.virtual_dependencies.read();
        deps.iter().any(|w| w.upgrade().is_some())
    }

    /// Get strong references to all live virtual dependencies.
    pub fn get_virtual_dependencies(&self) -> Vec<Arc<dyn VirtualBufferDependency>> {
        if !self.has_virtual_deps.load(Ordering::Acquire) {
            return Vec::new();
        }
        let deps = self.virtual_dependencies.read();
        deps.iter().filter_map(std::sync::Weak::upgrade).collect()
    }

    /// Copy all mapped sub-ranges of this physical buffer into a single
    /// dependant virtual (`MultiRangeBuffer`) host buffer.
    ///
    /// Uses direct `set_buffer_data` from CPU guest RAM for clean, non-BDA
    /// sub-ranges so creating a stitched virtual buffer mid-render-pass does
    /// not hit `RPE_BCP_COPY_SRC_GPU` or shatter the open render pass.
    ///
    /// Corresponds to C# `Buffer.CopyToDependantVirtualBuffer`.
    pub fn copy_to_dependant_virtual_buffer(&self, vbuf: &dyn VirtualBufferDependency) {
        let src_handle = self.handle();
        let dst_handle = vbuf.handle();
        let host_bda = self.cached_host_bda.load(Ordering::Acquire);
        for (phys_off, virt_off, sz) in vbuf.physical_dependencies_for(self) {
            let addr = self.address.saturating_add(phys_off);
            if sz > 0 && host_bda == 0 && !self.is_modified(addr, sz) {
                with_sync_bytes(&self.physical_memory, addr, sz as usize, |bytes| {
                    self.renderer
                        .set_buffer_data(dst_handle, virt_off as i32, bytes);
                });
            } else {
                self.renderer.copy_buffer(
                    src_handle,
                    dst_handle,
                    phys_off as i32,
                    virt_off as i32,
                    sz as i32,
                );
            }
        }
    }

    /// Propagate already-read CPU `data` covering `[address, address + data.len())`
    /// directly into every dependant virtual (`MultiRangeBuffer`) host buffer via
    /// `set_buffer_data` (avoiding GPU-side `copy_buffer` from a just-mirrored
    /// physical buffer that would break the active Vulkan render pass).
    pub fn copy_bytes_to_dependant_virtual_buffers(&self, address: u64, data: &[u8]) {
        if !self.has_virtual_deps.load(Ordering::Acquire) || data.is_empty() {
            return;
        }
        let deps = self.get_virtual_dependencies();
        if deps.is_empty() {
            return;
        }
        let end = address.saturating_add(data.len() as u64);
        for dep in &deps {
            let dst_handle = dep.handle();
            for (phys_off, virt_off, sz) in dep.physical_dependencies_for(self) {
                let dep_start = self.address.saturating_add(phys_off);
                let dep_end = dep_start.saturating_add(sz);
                let o_start = address.max(dep_start);
                let o_end = end.min(dep_end);
                if o_start < o_end {
                    let data_off = (o_start - address) as usize;
                    let copy_len = (o_end - o_start) as usize;
                    let dst_off = (virt_off + (o_start - dep_start)) as i32;
                    self.renderer.set_buffer_data(
                        dst_handle,
                        dst_off,
                        &data[data_off..data_off + copy_len],
                    );
                }
            }
        }
    }

    /// Propagate changes to `[address, address + size)` in this physical buffer
    /// into every dependant virtual (`MultiRangeBuffer`) host buffer.
    ///
    /// Corresponds to C# `Buffer.CopyToDependantVirtualBuffers`.
    pub fn copy_to_dependant_virtual_buffers(&self, address: u64, size: u64) {
        if !self.has_virtual_deps.load(Ordering::Acquire) || size == 0 {
            return;
        }
        let deps = self.get_virtual_dependencies();
        if deps.is_empty() {
            return;
        }
        let end = address.saturating_add(size);
        let src_handle = self.handle();
        for dep in &deps {
            let dst_handle = dep.handle();
            for (phys_off, virt_off, sz) in dep.physical_dependencies_for(self) {
                let dep_start = self.address.saturating_add(phys_off);
                let dep_end = dep_start.saturating_add(sz);
                let o_start = address.max(dep_start);
                let o_end = end.min(dep_end);
                if o_start < o_end {
                    let src_off = (o_start - self.address) as i32;
                    let dst_off = (virt_off + (o_start - dep_start)) as i32;
                    let copy_sz = (o_end - o_start) as i32;
                    self.renderer
                        .copy_buffer(src_handle, dst_handle, src_off, dst_off, copy_sz);
                }
            }
        }
    }

    /// Whether a dependant virtual buffer holds GPU writes to this buffer's
    /// memory that have not been copied back yet.
    #[inline]
    fn has_pending_virtual_writes(&self) -> bool {
        self.has_virtual_deps.load(Ordering::Acquire)
            && self.virtual_dependencies.read().iter().any(|dep| {
                dep.upgrade()
                    .is_some_and(|dep| dep.has_modified_region(self.address, self.size()))
            })
    }

    /// Copy modified ranges back from any dependant virtual buffers into this
    /// physical buffer (ordered by virtual modification sequence so the latest
    /// GPU write wins).
    ///
    /// Corresponds to C# `Buffer.CopyFromDependantVirtualBuffers`.
    pub fn copy_from_dependant_virtual_buffers(&self) {
        if !self.has_pending_virtual_writes() {
            return;
        }
        let mut deps = self.get_virtual_dependencies();
        if deps.is_empty() {
            return;
        }
        deps.sort_by_key(|d| d.modification_sequence_number());
        let dst_handle = self.handle();
        for dep in &deps {
            let src_handle = dep.handle();
            let mappings = dep.physical_dependencies_for(self);
            if mappings.is_empty() {
                continue;
            }
            dep.consume_modified_region(self.address, self.size(), &|addr, sz| {
                let end = addr.saturating_add(sz);
                for &(phys_off, virt_off, map_sz) in &mappings {
                    let dep_start = self.address.saturating_add(phys_off);
                    let dep_end = dep_start.saturating_add(map_sz);
                    let o_start = addr.max(dep_start);
                    let o_end = end.min(dep_end);
                    if o_start < o_end {
                        let src_off = (virt_off + (o_start - dep_start)) as i32;
                        let dst_off = (o_start - self.address) as i32;
                        let copy_sz = (o_end - o_start) as i32;
                        self.renderer
                            .copy_buffer(src_handle, dst_handle, src_off, dst_off, copy_sz);
                    }
                }
            });
        }
    }

    /// Synchronously flush any GPU-modified portions of `[address, address + size)`
    /// back to guest physical memory (used before CPU/DMA reads).
    ///
    /// Only the requested bytes are read back: a modified range can span tens
    /// of megabytes, and waiting for all of it would stall on unrelated writes.
    pub fn flush_modified_range(&self, address: u64, size: u64) {
        self.copy_from_dependant_virtual_buffers();
        let modified = self.modified_ranges.read();
        if let Some(ref ranges) = *modified {
            let clamped_start = address.max(self.address);
            let clamped_end = address.saturating_add(size).min(self.end_address());
            if clamped_start < clamped_end {
                let len = clamped_end - clamped_start;
                ranges.get_ranges(clamped_start, len, &|addr, sz| {
                    let start = addr.max(clamped_start);
                    let end = addr.saturating_add(sz).min(clamped_end);
                    if start < end {
                        self.flush(start, end - start, self.context.sync_number());
                    }
                });
                ranges.clear(clamped_start, len);
            }
        }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // Tracking handles are dropped automatically.
        // Decrement reference count (which may dispose data).
        if self.reference_count.load(Ordering::Acquire) > 0 {
            self.decrement_reference_count();
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    use ryujinx_memory::tracking::test_helpers::make_test_tracking;

    // -- Mock renderer ops --

    struct MockRendererOps {
        buffers: Mutex<Vec<(BufferHandle, Vec<u8>)>>,
        next_handle: AtomicU64,
        copy_log: Mutex<Vec<(BufferHandle, BufferHandle, i32, i32, i32)>>,
        set_data_calls: AtomicU64,
        /// Access flags of every created buffer.
        accesses: Mutex<Vec<BufferAccess>>,
        /// Runs before each synced readback.
        on_synced_read: OnceLock<Box<dyn Fn() + Send + Sync>>,
    }

    impl MockRendererOps {
        fn new() -> Self {
            Self {
                buffers: Mutex::new(Vec::new()),
                next_handle: AtomicU64::new(1),
                copy_log: Mutex::new(Vec::new()),
                set_data_calls: AtomicU64::new(0),
                accesses: Mutex::new(Vec::new()),
                on_synced_read: OnceLock::new(),
            }
        }
    }

    impl BufferRendererOps for MockRendererOps {
        fn create_buffer(&self, size: i32, access: BufferAccess) -> BufferHandle {
            self.accesses.lock().unwrap().push(access);
            let id = self.next_handle.fetch_add(1, Ordering::Relaxed);
            let handle = BufferHandle::from_raw(id);
            self.buffers
                .lock()
                .unwrap()
                .push((handle, vec![0u8; size as usize]));
            handle
        }

        fn create_buffer_sparse(&self, storages: &[BufferRange]) -> BufferHandle {
            let total: i32 = storages.iter().map(|s| s.size).sum();
            self.create_buffer(total, BufferAccess::DEFAULT)
        }

        fn delete_buffer(&self, buffer: BufferHandle) {
            self.buffers.lock().unwrap().retain(|(h, _)| *h != buffer);
        }

        fn set_buffer_data(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
            self.set_data_calls.fetch_add(1, Ordering::Relaxed);
            let mut buffers = self.buffers.lock().unwrap();
            if let Some((_, buf_data)) = buffers.iter_mut().find(|(h, _)| *h == buffer) {
                let start = offset as usize;
                let end = start + data.len();
                if end <= buf_data.len() {
                    buf_data[start..end].copy_from_slice(data);
                }
            }
        }

        fn get_buffer_data(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
            let buffers = self.buffers.lock().unwrap();
            if let Some((_, data)) = buffers.iter().find(|(h, _)| *h == buffer) {
                let start = offset as usize;
                let end = (start + size as usize).min(data.len());
                data[start..end].to_vec()
            } else {
                vec![0u8; size as usize]
            }
        }

        fn get_buffer_data_synced(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
            if let Some(hook) = self.on_synced_read.get() {
                hook();
            }
            self.get_buffer_data(buffer, offset, size)
        }

        fn copy_buffer(
            &self,
            src: BufferHandle,
            dst: BufferHandle,
            src_offset: i32,
            dst_offset: i32,
            size: i32,
        ) {
            self.copy_log
                .lock()
                .unwrap()
                .push((src, dst, src_offset, dst_offset, size));

            let buffers = self.buffers.lock().unwrap();
            let src_data = buffers
                .iter()
                .find(|(h, _)| *h == src)
                .map(|(_, d)| d[src_offset as usize..(src_offset + size) as usize].to_vec());

            drop(buffers);

            if let Some(data) = src_data {
                let mut buffers = self.buffers.lock().unwrap();
                if let Some((_, dst_data)) = buffers.iter_mut().find(|(h, _)| *h == dst) {
                    let start = dst_offset as usize;
                    let end = start + data.len();
                    if end <= dst_data.len() {
                        dst_data[start..end].copy_from_slice(&data);
                    }
                }
            }
        }

        fn wait_sync(&self, _sync_number: u64) {}
        fn create_sync(&self, _id: u64, _strict: bool) {}
        fn background_context_action(&self, action: Box<dyn FnOnce() + Send>) {
            action();
        }
    }

    // -- Mock context ops --

    struct MockContextOps {
        sync_number: AtomicU64,
        sequence_number: AtomicI32,
        sync_actions: Mutex<Vec<Box<dyn crate::synchronization::SyncActionHandler + Send>>>,
        recreated_count: AtomicU64,
        bda_write_epoch: AtomicU64,
        backend_managed: AtomicBool,
    }

    impl MockContextOps {
        fn new() -> Self {
            Self {
                sync_number: AtomicU64::new(0),
                sequence_number: AtomicI32::new(0),
                sync_actions: Mutex::new(Vec::new()),
                recreated_count: AtomicU64::new(0),
                bda_write_epoch: AtomicU64::new(0),
                backend_managed: AtomicBool::new(false),
            }
        }

        /// Create the pending host sync, like `GpuContext` does.
        fn run_sync_actions(&self) {
            let mut actions = std::mem::take(&mut *self.sync_actions.lock().unwrap());
            for action in &mut actions {
                assert!(!action.sync_pre_action(true));
            }
            self.sync_number.fetch_add(1, Ordering::Relaxed);
            for action in &mut actions {
                assert!(action.sync_action(true));
            }
        }
    }

    impl BufferContextOps for MockContextOps {
        fn sync_number(&self) -> u64 {
            self.sync_number.load(Ordering::Relaxed)
        }

        fn sequence_number(&self) -> i32 {
            self.sequence_number.load(Ordering::Relaxed)
        }

        fn register_sync_action(
            &self,
            action: Box<dyn crate::synchronization::SyncActionHandler + Send>,
        ) {
            self.sync_actions.lock().unwrap().push(action);
        }

        fn register_buffer_migration(&self, _migration: Arc<BufferMigration>) {}

        fn notify_buffer_recreated(&self) {
            self.recreated_count.fetch_add(1, Ordering::AcqRel);
        }

        fn buffer_generation(&self) -> u64 {
            self.recreated_count.load(Ordering::Acquire)
        }

        fn bda_write_epoch(&self) -> u64 {
            self.bda_write_epoch.load(Ordering::Acquire)
        }

        fn system_memory_type(&self) -> ryujinx_graphics_gal::SystemMemoryType {
            if self.backend_managed.load(Ordering::Relaxed) {
                ryujinx_graphics_gal::SystemMemoryType::BackendManaged
            } else {
                ryujinx_graphics_gal::SystemMemoryType::DedicatedMemory
            }
        }
    }

    // -- Mock physical memory using real MemoryTracking --

    struct MockCpuMemory {
        data: Mutex<Vec<u8>>,
        tracking: ryujinx_memory::tracking::MemoryTracking,
        /// Whether signalled accesses are guest page faults.
        guest_faults: Arc<AtomicBool>,
    }

    impl MockCpuMemory {
        fn new(size: usize) -> Self {
            Self {
                data: Mutex::new(vec![0u8; size]),
                tracking: make_test_tracking(),
                guest_faults: Arc::new(AtomicBool::new(false)),
            }
        }

        fn write_data(&self, offset: u64, bytes: &[u8]) {
            let mut data = self.data.lock().unwrap();
            let start = offset as usize;
            data[start..start + bytes.len()].copy_from_slice(bytes);
        }
    }

    impl super::super::physical_memory::CpuMemoryBackend for MockCpuMemory {
        fn read(&self, va: u64, data: &mut [u8]) {
            let d = self.data.lock().unwrap();
            data.copy_from_slice(&d[va as usize..va as usize + data.len()]);
        }
        fn write(&self, va: u64, data: &[u8]) {
            let mut d = self.data.lock().unwrap();
            d[va as usize..va as usize + data.len()].copy_from_slice(data);
        }
        fn write_untracked(&self, va: u64, data: &[u8]) {
            self.write(va, data);
        }
        fn get_span(&self, va: u64, size: usize, _tracked: bool) -> Vec<u8> {
            let d = self.data.lock().unwrap();
            d[va as usize..va as usize + size].to_vec()
        }
        fn get_host_regions(
            &self,
            _va: u64,
            _size: u64,
        ) -> Vec<ryujinx_memory::range::HostMemoryRange> {
            Vec::new()
        }
        fn is_mapped(&self, _va: u64) -> bool {
            true
        }
        fn signal_memory_tracking(
            &self,
            va: u64,
            size: u64,
            write: bool,
            precise: bool,
            exempt_id: Option<i32>,
        ) {
            let guest = self.guest_faults.load(Ordering::Relaxed);
            let _ = self
                .tracking
                .virtual_memory_event(va, size, write, precise, exempt_id, guest);
        }
        fn get_writable_region(
            &self,
            va: u64,
            size: usize,
            _tracked: bool,
        ) -> ryujinx_memory::writable_region::WritableRegion {
            let data = self.get_span(va, size, false);
            ryujinx_memory::writable_region::WritableRegion::unmanaged(data)
        }
        fn write_with_redundancy_check(&self, va: u64, data: &[u8]) -> bool {
            self.signal_memory_tracking(va, data.len() as u64, false, false, None);
            if self.get_span(va, data.len(), false) == data {
                return false;
            }
            self.write(va, data);
            true
        }
        fn begin_tracking(
            &self,
            address: u64,
            size: u64,
            id: i32,
            flags: RegionFlags,
        ) -> RegionHandle {
            self.tracking.begin_tracking(address, size, id, flags)
        }
        fn begin_granular_tracking(
            &self,
            address: u64,
            size: u64,
            handles: Option<Vec<RegionHandle>>,
            granularity: u64,
            id: i32,
            flags: RegionFlags,
        ) -> MultiRegionHandle {
            self.tracking
                .begin_granular_tracking(address, size, handles, granularity, id, flags)
        }
        fn begin_smart_granular_tracking(
            &self,
            _address: u64,
            _size: u64,
            _granularity: u64,
            _id: i32,
        ) -> ryujinx_memory::tracking::SmartMultiRegionHandle {
            unimplemented!()
        }
    }

    /// Two-page buffer at `0x1000` whose bytes `[0x1100, 0x1200)` were written
    /// by the GPU (as `0xAA`) in a completed sync, with read tracking armed.
    struct GpuWrittenFixture {
        buf: Arc<Buffer>,
        renderer: Arc<MockRendererOps>,
        phys: Arc<PhysicalMemory>,
    }

    impl GpuWrittenFixture {
        fn new() -> Self {
            let renderer = Arc::new(MockRendererOps::new());
            let phys = Arc::new(PhysicalMemory::new(Box::new(MockCpuMemory::new(0x10000))));
            let ctx = Arc::new(MockContextOps::new());
            let buf = Buffer::new(
                renderer.clone(),
                phys.clone(),
                ctx.clone(),
                0x1000,
                0x2000,
                BufferStage::None,
                false,
                &[],
            );
            buf.synchronize_memory(0x1000, 0x2000);

            renderer.set_buffer_data(buf.handle(), 0x100, &[0xAA; 0x100]);
            buf.signal_modified(0x1100, 0x100, BufferStage::Compute);
            ctx.sync_number.fetch_add(1, Ordering::Relaxed);
            let mut actions = std::mem::take(&mut *ctx.sync_actions.lock().unwrap());
            for action in &mut actions {
                assert!(action.sync_action(true));
            }

            let fixture = Self {
                buf,
                renderer,
                phys,
            };
            assert!(fixture.is_armed());
            fixture
        }

        /// Whether the GPU-written page still flushes on access.
        fn is_armed(&self) -> bool {
            let tracking = self.buf.memory_tracking_granular.as_ref().unwrap();
            tracking.handles()[0].has_pre_action()
        }

        fn guest(&self, address: u64, size: usize) -> Vec<u8> {
            self.phys.get_span(address, size, false)
        }

        fn host(&self, offset: i32, size: i32) -> Vec<u8> {
            self.renderer
                .get_buffer_data(self.buf.handle(), offset, size)
        }
    }

    #[test]
    fn engine_write_beside_gpu_data_does_not_flush() {
        use crate::memory::memory_manager::PhysicalMemoryOps;

        let f = GpuWrittenFixture::new();
        // E.g. a semaphore release on the page a compute shader wrote to.
        PhysicalMemoryOps::write(&*f.phys, 0x1000, &[7, 0, 0, 0]);

        assert!(f.is_armed());
        assert!(f.buf.is_modified(0x1100, 0x100));
        assert_eq!(f.guest(0x1100, 4), [0; 4], "nothing was read back");

        // The write reaches the host buffer and leaves the GPU data alone.
        f.buf.synchronize_memory(0x1000, 0x2000);
        assert_eq!(f.host(0, 4), [7, 0, 0, 0]);
        assert_eq!(f.host(0x100, 4), [0xAA; 4]);
    }

    #[test]
    fn host_read_flushes_only_when_it_touches_gpu_data() {
        let f = GpuWrittenFixture::new();
        let read = |address| {
            f.phys
                .cpu_memory()
                .signal_memory_tracking(address, 4, false, false, None);
        };

        read(0x1000);
        assert!(f.is_armed());
        assert_eq!(f.guest(0x1100, 4), [0; 4]);

        read(0x1180);
        assert!(!f.is_armed());
        assert!(!f.buf.is_modified(0x1000, 0x1000));
        assert_eq!(f.guest(0x1100, 0x100), [0xAA; 0x100]);
    }

    #[test]
    fn guest_access_beside_gpu_data_reads_back_only_its_page() {
        check_guest_access_beside_gpu_data(true);
        check_guest_access_beside_gpu_data(false);
    }

    fn check_guest_access_beside_gpu_data(write: bool) {
        let renderer = Arc::new(MockRendererOps::new());
        let cpu_mem = MockCpuMemory::new(0x10000);
        let guest_faults = Arc::clone(&cpu_mem.guest_faults);
        let phys = Arc::new(PhysicalMemory::new(Box::new(cpu_mem)));
        let ctx = Arc::new(MockContextOps::new());
        let buf = Buffer::new(
            renderer.clone(),
            phys.clone(),
            ctx.clone(),
            0x1000,
            0x3000,
            BufferStage::None,
            false,
            &[],
        );
        buf.synchronize_memory(0x1000, 0x3000);

        // The GPU writes from the middle of the first page to the end.
        renderer.set_buffer_data(buf.handle(), 0x800, &[0xAA; 0x2800]);
        buf.signal_modified(0x1800, 0x2800, BufferStage::Compute);
        ctx.sync_number.fetch_add(1, Ordering::Relaxed);
        let mut actions = std::mem::take(&mut *ctx.sync_actions.lock().unwrap());
        for action in &mut actions {
            assert!(action.sync_action(true));
        }
        let armed = || -> Vec<bool> {
            let tracking = buf.memory_tracking_granular.as_ref().unwrap();
            tracking
                .handles()
                .iter()
                .map(|handle| handle.has_pre_action())
                .collect()
        };
        assert_eq!(armed(), [true; 3]);

        guest_faults.store(true, Ordering::Relaxed);
        let fault = |address, write| {
            phys.cpu_memory()
                .signal_memory_tracking(address, 1, write, false, None);
        };

        // The page becomes accessible, so it has to be up to date.
        fault(0x1010, write);
        assert_eq!(phys.get_span(0x1800, 0x800, false), [0xAA; 0x800]);
        assert!(!buf.is_modified(0x1000, 0x1000));
        // The others are neither read back nor exposed.
        assert_eq!(phys.get_span(0x2000, 4, false), [0; 4]);
        assert!(buf.is_modified(0x2000, 0x2000));
        assert_eq!(armed(), [false, true, true]);

        // A read still takes everything that is ready along.
        fault(0x2000, false);
        assert_eq!(phys.get_span(0x2000, 0x2000, false), [0xAA; 0x2000]);
        assert!(!buf.is_modified(0x1000, 0x3000));
        assert_eq!(armed(), [false; 3]);
    }

    /// A backend-managed buffer at `0x1000`, large enough for the backend to place
    /// it out of the CPU's reach.
    struct DeviceBackedFixture {
        buf: Arc<Buffer>,
        renderer: Arc<MockRendererOps>,
        phys: Arc<PhysicalMemory>,
        ctx: Arc<MockContextOps>,
    }

    impl DeviceBackedFixture {
        const SIZE: u64 = MIN_DEVICE_BACKED_SIZE;

        fn new(size: u64) -> Self {
            let renderer = Arc::new(MockRendererOps::new());
            let cpu_mem = MockCpuMemory::new(0x40000);
            cpu_mem.guest_faults.store(true, Ordering::Relaxed);
            let phys = Arc::new(PhysicalMemory::new(Box::new(cpu_mem)));
            let ctx = Arc::new(MockContextOps::new());
            ctx.backend_managed.store(true, Ordering::Relaxed);
            let buf = Buffer::new(
                renderer.clone(),
                phys.clone(),
                ctx.clone(),
                0x1000,
                size,
                BufferStage::None,
                false,
                &[],
            );
            buf.synchronize_memory(0x1000, size);
            Self {
                buf,
                renderer,
                phys,
                ctx,
            }
        }

        /// Fill the first page with `value` on the GPU and create a sync for it.
        fn gpu_write(&self, value: u8) {
            self.renderer
                .set_buffer_data(self.buf.handle(), 0, &[value; 0x1000]);
            self.buf
                .signal_modified(0x1000, 0x1000, BufferStage::Compute);
            self.ctx.run_sync_actions();
        }

        /// Read from the first page on the guest CPU.
        fn guest_read(&self) -> u8 {
            self.phys
                .cpu_memory()
                .signal_memory_tracking(0x1000, 1, false, false, None);
            self.phys.get_span(0x1000, 1, false)[0]
        }

        fn last_access(&self) -> BufferAccess {
            *self.renderer.accesses.lock().unwrap().last().unwrap()
        }
    }

    #[test]
    fn buffer_the_guest_reads_back_moves_to_host_memory() {
        let f = DeviceBackedFixture::new(DeviceBackedFixture::SIZE);
        let original = f.buf.handle();
        f.gpu_write(1);
        f.gpu_write(2);
        assert_eq!(f.buf.handle(), original, "never read back");
        assert_eq!(f.last_access(), BufferAccess::DEFAULT);

        assert_eq!(f.guest_read(), 2);
        assert_eq!(f.buf.handle(), original, "only moves at a sync point");
        f.gpu_write(3);
        let moved = f.buf.handle();
        assert_ne!(moved, original);
        assert_eq!(f.last_access(), BufferAccess::HOST_MEMORY);
        assert_eq!(f.ctx.buffer_generation(), 1, "bindings are resolved again");
        assert_eq!(f.guest_read(), 3);

        f.gpu_write(4);
        assert_eq!(f.buf.handle(), moved, "moves only once");
        assert_eq!(f.guest_read(), 4);

        // Whatever it is merged into inherits the hint.
        let _merged = Buffer::new(
            f.renderer.clone(),
            f.phys.clone(),
            f.ctx.clone(),
            0x1000,
            2 * DeviceBackedFixture::SIZE,
            BufferStage::None,
            false,
            &[&*f.buf],
        );
        assert_eq!(f.last_access(), BufferAccess::HOST_MEMORY);
    }

    #[test]
    fn buffer_with_a_shared_address_keeps_its_backing_when_read_back() {
        let check = |f: DeviceBackedFixture| {
            let original = f.buf.handle();
            f.gpu_write(1);
            assert_eq!(f.guest_read(), 1);
            f.gpu_write(2);
            assert_eq!(f.buf.handle(), original);
            assert_eq!(f.guest_read(), 2);
        };

        let f = DeviceBackedFixture::new(DeviceBackedFixture::SIZE);
        assert!(f.buf.expose_to_bda(&Arc::new(BdaDirtyQueue::default())));
        check(f);

        let f = DeviceBackedFixture::new(DeviceBackedFixture::SIZE);
        f.buf.cached_host_bda.store(0x1_0000, Ordering::Release);
        check(f);

        // Small buffers are in host memory from the start.
        check(DeviceBackedFixture::new(DeviceBackedFixture::SIZE - 0x1000));
    }

    #[test]
    fn changing_the_backing_waits_for_running_write_backs() {
        use std::sync::mpsc;

        let f = DeviceBackedFixture::new(DeviceBackedFixture::SIZE);
        f.gpu_write(7);
        let original = f.buf.handle();

        let (started_tx, started_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel::<()>();
        let resume_rx = Mutex::new(resume_rx);
        let hook = Box::new(move || {
            started_tx.send(()).unwrap();
            resume_rx.lock().unwrap().recv().unwrap();
        });
        assert!(f.renderer.on_synced_read.set(hook).is_ok());

        // Nothing may panic before the reader was resumed, or the scope never ends.
        let (during, read) = std::thread::scope(|scope| {
            let reader = scope.spawn(|| f.guest_read());
            started_rx.recv().unwrap();
            let mover = scope.spawn(|| f.buf.change_backing());
            std::thread::sleep(std::time::Duration::from_millis(20));
            let during = f.buf.handle();
            resume_tx.send(()).unwrap();
            mover.join().unwrap();
            (during, reader.join().unwrap())
        });
        assert_eq!(during, original, "still being read");
        assert_eq!(read, 7);
        assert_ne!(f.buf.handle(), original);
    }

    #[test]
    fn readback_submits_are_paced_but_never_dropped() {
        const COOLDOWN: u64 = ReadbackSubmitPacer::COOLDOWN_NS;
        let pacer = ReadbackSubmitPacer::new();
        assert!(!pacer.should_submit(false, || unreachable!("nothing to submit")));
        assert!(pacer.should_submit(true, || 10 * COOLDOWN));

        // Too soon: the next sync after the cooldown makes up for it.
        assert!(!pacer.should_submit(true, || 11 * COOLDOWN - 1));
        assert!(!pacer.should_submit(false, || 11 * COOLDOWN - 1));
        assert!(pacer.should_submit(false, || 11 * COOLDOWN));
        assert!(!pacer.should_submit(false, || unreachable!("nothing is owed")));
    }

    #[test]
    fn redundant_inline_write_replaces_gpu_data_without_flush() {
        let f = GpuWrittenFixture::new();
        // Clearing a GPU-written counter whose guest copy is still zero: guest
        // memory does not change, but the GPU copy has to.
        assert!(!f.phys.write_with_redundancy_check(0x1100, &[0; 4]));

        assert!(f.is_armed());
        assert!(!f.buf.is_modified(0x1100, 4));
        assert!(f.buf.is_modified(0x1104, 4));
        assert_eq!(f.guest(0x1104, 4), [0; 4], "nothing was read back");

        f.buf.synchronize_memory(0x1100, 4);
        assert_eq!(f.host(0x100, 8), [0, 0, 0, 0, 0xAA, 0xAA, 0xAA, 0xAA]);
    }

    #[test]
    fn flush_modified_range_reads_back_only_requested_bytes() {
        let f = GpuWrittenFixture::new();
        f.buf.flush_modified_range(0x1110, 4);

        assert_eq!(f.guest(0x1110, 4), [0xAA; 4]);
        assert!(!f.buf.is_modified(0x1110, 4));
        assert_eq!(f.guest(0x1120, 4), [0; 4]);
        assert!(f.buf.is_modified(0x1120, 4));
    }

    #[test]
    fn rewritten_page_with_same_content_is_not_uploaded_again() {
        let (buf, renderer, ctx) = make_test_buffer(0x1000, 0x2000);
        let rewrite_and_sync = |seq: i32| {
            buf.physical_memory
                .cpu_memory()
                .signal_memory_tracking(0x1000, 4, true, false, None);
            ctx.sequence_number.store(seq, Ordering::Relaxed);
            buf.synchronize_memory(0x1000, 0x2000);
            renderer.set_data_calls.load(Ordering::Relaxed)
        };
        let baseline = rewrite_and_sync(1);
        assert_eq!(rewrite_and_sync(2), baseline);

        // Once the host copy was replaced by other means, equal guest content
        // no longer implies equal host content.
        buf.clear_modified(0x1000, 0x100);
        assert_eq!(rewrite_and_sync(3), baseline + 1);
        buf.signal_modified(0x1000, 0x100, BufferStage::Compute);
        buf.clear_modified(0x1000, 0x100);
        assert_eq!(rewrite_and_sync(4), baseline + 2);
    }

    #[test]
    fn synced_check_tracks_every_dirty_source() {
        let (buf, _renderer, ctx) = make_test_buffer(0x1000, 0x2000);
        assert!(!buf.is_synced_for_seq(0x1000, 4, 1));
        ctx.sequence_number.store(1, Ordering::Relaxed);
        buf.synchronize_memory(0x1000, 0x2000);
        assert!(buf.is_synced_for_seq(0x1000, 0x2000, 1));
        assert!(buf.is_synced_for_seq(0x1000, 0x2000, 2));

        // Inline updates only affect ranges they overlap.
        buf.force_dirty(0x1000, 0x10);
        assert!(!buf.is_synced_for_seq(0x1008, 4, 2));
        assert!(buf.is_synced_for_seq(0x1010, 4, 2));

        // Tracked CPU writes affect their page.
        buf.physical_memory
            .cpu_memory()
            .signal_memory_tracking(0x2000, 4, true, false, None);
        assert!(!buf.is_synced_for_seq(0x2800, 4, 2));
        assert!(buf.is_synced_for_seq(0x1010, 4, 2));
    }

    #[test]
    fn bda_queue_uploads_only_dirtied_spans() {
        let (buf, renderer, ctx) = make_test_buffer(0x1000, 0x4000);
        ctx.sequence_number.store(1, Ordering::Relaxed);
        let queue = Arc::new(BdaDirtyQueue::default());

        // Unexposed buffers never reach the queue.
        buf.force_dirty(0x1000, 0x10);
        assert!(!queue.has_pending());

        // Exposing checks the whole buffer once.
        assert!(buf.expose_to_bda(&queue));
        assert!(!buf.expose_to_bda(&queue));
        queue.drain();
        assert!(!queue.has_pending());
        assert!(!buf.has_pending_cpu_sync());

        // One inline span is uploaded on its own.
        let uploads = renderer.set_data_calls.load(Ordering::Relaxed);
        buf.force_dirty(0x2000, 0x40);
        buf.force_dirty(0x2040, 0x40);
        assert!(queue.has_pending());
        queue.drain();
        assert_eq!(renderer.set_data_calls.load(Ordering::Relaxed), uploads + 1);

        // A second, distant span falls back to page tracking and is not lost.
        buf.physical_memory.write_untracked(0x4000, &[0x5A; 4]);
        buf.force_dirty(0x1000, 0x10);
        buf.force_dirty(0x4000, 0x10);
        queue.drain();
        assert_eq!(
            renderer.get_buffer_data(buf.handle(), 0x3000, 4),
            vec![0x5A; 4]
        );
        assert!(!buf.has_pending_cpu_sync());

        // Withdrawn buffers are left alone.
        buf.force_dirty(0x1000, 0x10);
        assert!(buf.withdraw_from_bda());
        let uploads = renderer.set_data_calls.load(Ordering::Relaxed);
        queue.drain();
        assert_eq!(renderer.set_data_calls.load(Ordering::Relaxed), uploads);
    }

    #[test]
    fn upload_dedup_backs_off_after_poor_sample() {
        let dedup = UploadDedup::default();
        assert!(dedup.should_check());
        dedup.record(0, UploadDedup::SAMPLE_PAGES);
        for _ in 0..UploadDedup::BACKOFF_UPLOADS {
            assert!(!dedup.should_check());
        }
        assert!(dedup.should_check());
        dedup.record(UploadDedup::SAMPLE_PAGES / 2, UploadDedup::SAMPLE_PAGES);
        assert!(dedup.should_check());
    }

    fn make_test_buffer(
        address: u64,
        size: u64,
    ) -> (Arc<Buffer>, Arc<MockRendererOps>, Arc<MockContextOps>) {
        let renderer = Arc::new(MockRendererOps::new());
        let cpu_mem = Box::new(MockCpuMemory::new(0x10000));
        let phys = Arc::new(PhysicalMemory::new(cpu_mem));
        let context = Arc::new(MockContextOps::new());

        let buf = Buffer::new(
            renderer.clone(),
            phys,
            context.clone(),
            address,
            size,
            BufferStage::None,
            false,
            &[],
        );

        (buf, renderer, context)
    }

    #[test]
    fn buffer_creation() {
        let (buf, renderer, _ctx) = make_test_buffer(0x1000, 0x1000);
        assert_eq!(buf.address(), 0x1000);
        assert_eq!(buf.size(), 0x1000);
        assert_eq!(buf.end_address(), 0x2000);
        assert!(!buf.sparse_compatible());
        assert_eq!(buf.unmapped_sequence(), 0);
        // Must allocate exactly one host buffer (never a leaked 0-byte dummy handle).
        assert_eq!(renderer.buffers.lock().unwrap().len(), 1);
    }

    #[test]
    fn buffer_range() {
        let (buf, _renderer, _ctx) = make_test_buffer(0x1000, 0x2000);
        let range = buf.get_range(0x1000, 0x100, false);
        assert_eq!(range.offset, 0);
        assert_eq!(range.size, 0x100);
    }

    #[test]
    fn buffer_overlap() {
        let (buf, _renderer, _ctx) = make_test_buffer(0x1000, 0x1000);
        assert!(buf.overlaps_with(0x0800, 0x1800));
        assert!(buf.overlaps_with(0x1500, 0x2000));
        assert!(!buf.overlaps_with(0x2000, 0x3000));
        assert!(!buf.overlaps_with(0x0000, 0x1000));
    }

    #[test]
    fn buffer_fully_contains() {
        let (buf, _renderer, _ctx) = make_test_buffer(0x1000, 0x1000);
        assert!(buf.fully_contains(0x1000, 0x1000));
        assert!(buf.fully_contains(0x1100, 0x100));
        assert!(!buf.fully_contains(0x0800, 0x1000));
        assert!(!buf.fully_contains(0x1500, 0x1000));
    }

    #[test]
    fn buffer_signal_modified() {
        let (buf, _renderer, _ctx) = make_test_buffer(0x1000, 0x1000);
        buf.signal_modified(0x1000, 0x100, BufferStage::None);
        assert!(buf.is_modified(0x1000, 0x100));
        assert!(!buf.is_modified(0x1200, 0x100));
    }

    #[test]
    fn buffer_clear_modified() {
        let (buf, _renderer, _ctx) = make_test_buffer(0x1000, 0x1000);
        buf.signal_modified(0x1000, 0x100, BufferStage::None);
        buf.clear_modified(0x1000, 0x100);
        assert!(!buf.is_modified(0x1000, 0x100));
    }

    #[test]
    fn buffer_force_dirty() {
        let (buf, _renderer, _ctx) = make_test_buffer(0x1000, 0x1000);
        buf.force_dirty(0x1000, 0x100);
        assert_eq!(buf.dirty_start.load(Ordering::Acquire), 0x1000);
        assert_eq!(buf.dirty_end.load(Ordering::Acquire), 0x1100);
    }

    #[test]
    fn buffer_force_dirty_expands() {
        let (buf, _renderer, _ctx) = make_test_buffer(0x1000, 0x1000);
        buf.force_dirty(0x1000, 0x100);
        buf.force_dirty(0x1100, 0x100);
        // Adjacent within page -- should merge.
        assert_eq!(buf.dirty_start.load(Ordering::Acquire), 0x1000);
        assert_eq!(buf.dirty_end.load(Ordering::Acquire), 0x1200);
    }

    #[test]
    fn buffer_unmapped() {
        let (buf, _renderer, _ctx) = make_test_buffer(0x1000, 0x1000);
        buf.signal_modified(0x1000, 0x100, BufferStage::None);
        buf.unmapped(0x1000, 0x100);
        assert_eq!(buf.unmapped_sequence(), 1);
    }

    #[test]
    fn buffer_precise_action_write() {
        let (buf, _renderer, _ctx) = make_test_buffer(0x1000, 0x1000);
        assert!(buf.precise_action(0x1000, 0x100, true));
        assert!(!buf.precise_action(0x1000, 0x100, false));
    }

    #[test]
    fn buffer_precise_action_no_overlap() {
        let (buf, _renderer, _ctx) = make_test_buffer(0x1000, 0x1000);
        assert!(!buf.precise_action(0x3000, 0x100, true));
    }

    #[test]
    fn buffer_copy_to() {
        let renderer = Arc::new(MockRendererOps::new());
        let cpu_mem = Box::new(MockCpuMemory::new(0x10000));
        let phys = Arc::new(PhysicalMemory::new(cpu_mem));
        let context = Arc::new(MockContextOps::new());

        let buf1 = Buffer::new(
            renderer.clone(),
            phys.clone(),
            context.clone(),
            0x1000,
            0x100,
            BufferStage::None,
            false,
            &[],
        );

        let buf2 = Buffer::new(
            renderer.clone(),
            phys,
            context,
            0x2000,
            0x200,
            BufferStage::None,
            false,
            &[],
        );

        buf1.copy_to(&buf2, 0);
        let copies = renderer.copy_log.lock().unwrap();
        assert_eq!(copies.len(), 1);
        assert_eq!(copies[0].2, 0); // src_offset
        assert_eq!(copies[0].3, 0); // dst_offset
        assert_eq!(copies[0].4, 0x100); // size
    }

    #[test]
    fn buffer_ref_counting() {
        let (buf, _renderer, _ctx) = make_test_buffer(0x1000, 0x100);
        buf.increment_reference_count();
        assert_eq!(buf.reference_count.load(Ordering::Acquire), 2);
        buf.decrement_reference_count();
        assert_eq!(buf.reference_count.load(Ordering::Acquire), 1);
    }

    #[test]
    fn buffer_snapshot_flush_action() {
        let renderer = Arc::new(MockRendererOps::new());
        let cpu_mem = MockCpuMemory::new(0x10000);
        cpu_mem.write_data(0x1000, &[0xAA; 16]);
        let phys = Arc::new(PhysicalMemory::new(Box::new(cpu_mem)));
        let context = Arc::new(MockContextOps::new());

        let buf = Buffer::new(
            renderer.clone(),
            phys.clone(),
            context,
            0x1000,
            0x100,
            BufferStage::None,
            false,
            &[],
        );

        // Set some data in the host buffer.
        renderer.set_buffer_data(buf.handle(), 0, &[0xBB; 16]);

        let flush = buf.get_snapshot_flush_action();
        // Flush should write host buffer data back to guest.
        flush(0x1000, 16, 0);

        // Verify guest memory was updated.
        let guest_data = phys.get_span(0x1000, 16, false);
        assert_eq!(guest_data, vec![0xBB; 16]);
    }

    #[test]
    fn buffer_sync_action_retains_for_sync_action_and_clears_registration() {
        let (buf, _renderer, ctx) = make_test_buffer(0x1000, 0x2000);
        buf.signal_modified(0x1000, 0x100, BufferStage::Compute);
        assert!(
            buf.sync_action_registered.load(Ordering::Acquire),
            "signal_modified must register a BufferSyncAction"
        );

        let mut actions = std::mem::take(&mut *ctx.sync_actions.lock().unwrap());
        assert_eq!(actions.len(), 1);
        // `sync_pre_action` must return `false` so `GpuContext` retains the
        // handler for `sync_action` after `create_sync`.
        assert!(
            !actions[0].sync_pre_action(false),
            "sync_pre_action must not discard live BufferSyncAction before sync_action runs"
        );
        assert!(
            actions[0].sync_action(false),
            "sync_action completes and removes the handler"
        );
        assert!(
            !buf.sync_action_registered.load(Ordering::Acquire),
            "sync_action must clear sync_action_registered so subsequent GPU writes re-register"
        );

        // A second GPU write must register a fresh sync action.
        buf.signal_modified(0x1200, 0x100, BufferStage::Compute);
        assert_eq!(ctx.sync_actions.lock().unwrap().len(), 1);
    }

    #[test]
    fn copy_bytes_to_dependant_virtual_buffers_uses_set_data_without_gpu_copy() {
        let renderer = Arc::new(MockRendererOps::new());
        let cpu_mem = MockCpuMemory::new(0x10000);
        let phys = Arc::new(PhysicalMemory::new(Box::new(cpu_mem)));
        let ctx = Arc::new(MockContextOps::new());

        let phys_buf = Buffer::new(
            renderer.clone(),
            phys,
            ctx,
            0x2000,
            0x2000,
            BufferStage::None,
            false,
            &[],
        );

        let vbuf = crate::memory::MultiRangeBuffer::new(
            renderer.clone(),
            ryujinx_memory::range::MultiRange::single(0x2400, 0x800),
        );
        vbuf.add_physical_dependency(Arc::clone(&phys_buf), 0x2400, 0x100, 0x800);

        let payload: Vec<u8> = (0..0x400u32).map(|i| (i & 0xFF) as u8).collect();
        phys_buf.copy_bytes_to_dependant_virtual_buffers(0x2200, &payload);

        // Only `[0x2400, 0x2600)` overlaps `vbuf` at `virt_off = 0x100`; zero `copy_buffer` calls.
        assert!(
            renderer.copy_log.lock().unwrap().is_empty(),
            "direct byte propagation must not emit GPU copy_buffer"
        );
        let vdata = renderer.get_buffer_data(vbuf.handle(), 0x100, 0x200);
        assert_eq!(vdata, &payload[0x200..0x400]);
    }

    #[test]
    fn buffer_change_backing_notifies_context_recreated() {
        let (buf, _renderer, ctx) = make_test_buffer(0x1000, 0x1000);
        let old_handle = buf.handle();
        assert_eq!(ctx.buffer_generation(), 0);
        buf.change_backing();
        assert_ne!(buf.handle(), old_handle);
        assert_eq!(ctx.buffer_generation(), 1);
    }

    #[test]
    fn volatile_page_unchanged_skips_redundant_upload_and_reuploads_on_change() {
        let renderer = Arc::new(MockRendererOps::new());
        let cpu_mem = MockCpuMemory::new(0x10000);
        cpu_mem.write_data(0x1000, &[0x42; 0x1000]);
        let phys = Arc::new(PhysicalMemory::new(Box::new(cpu_mem)));
        let ctx = Arc::new(MockContextOps::new());

        // 2-page granular buffer (`size = 0x2000 > 4096`).
        let buf = Buffer::new(
            renderer.clone(),
            phys.clone(),
            ctx.clone(),
            0x1000,
            0x2000,
            BufferStage::None,
            false,
            &[],
        );

        // Drive page 0 through consecutive real write-tracking faults until it
        // transitions to volatile mode (`VOLATILE_THRESHOLD = 5`).
        let mut seq = 1i32;
        for _ in 0..7 {
            phys.cpu_memory()
                .signal_memory_tracking(0x1000, 0x1000, true, false, None);
            ctx.sequence_number.store(seq, Ordering::Relaxed);
            buf.synchronize_memory(0x1000, 0x2000);
            seq += 1;
        }
        assert!(
            buf.memory_tracking_granular.as_ref().unwrap().handles()[0].is_volatile(),
            "page 0 must have transitioned to volatile mode"
        );
        // Trigger one final write fault after transitioning to volatile so the
        // dirty bit stays latched, then run one baseline volatile sync to record
        // the initial content hash.
        phys.cpu_memory()
            .signal_memory_tracking(0x1000, 0x1000, true, false, None);
        ctx.sequence_number.store(seq, Ordering::Relaxed);
        buf.synchronize_memory(0x1000, 0x2000);
        seq += 1;

        let calls_after_baseline = renderer.set_data_calls.load(Ordering::Relaxed);

        // Advance sequence_number 5 times with unchanged guest RAM: volatile
        // page hash dedup must skip every redundant upload.
        for _ in 0..5 {
            ctx.sequence_number.store(seq, Ordering::Relaxed);
            buf.synchronize_memory(0x1000, 0x2000);
            seq += 1;
        }
        assert_eq!(
            renderer.set_data_calls.load(Ordering::Relaxed),
            calls_after_baseline,
            "unchanged volatile pages must not emit redundant set_buffer_data calls"
        );

        // Mutating 1 byte in guest RAM must immediately trigger a fresh upload.
        phys.write_untracked(0x1005, &[0x99]);
        ctx.sequence_number.store(seq, Ordering::Relaxed);
        buf.synchronize_memory(0x1000, 0x2000);
        seq += 1;
        assert_eq!(
            renderer.set_data_calls.load(Ordering::Relaxed),
            calls_after_baseline + 1,
            "mutated volatile page must upload immediately"
        );
        assert_eq!(renderer.get_buffer_data(buf.handle(), 5, 1), vec![0x99]);

        // Bumping bda_write_epoch must invalidate cached volatile hashes even
        // when guest RAM bytes did not change.
        ctx.bda_write_epoch.fetch_add(1, Ordering::Relaxed);
        ctx.sequence_number.store(seq, Ordering::Relaxed);
        buf.synchronize_memory(0x1000, 0x2000);
        assert_eq!(
            renderer.set_data_calls.load(Ordering::Relaxed),
            calls_after_baseline + 2,
            "bda_write_epoch advance must invalidate volatile page hashes"
        );
    }
}

// ---------------------------------------------------------------------------
// Test support -- shared mock types for cross-module buffer tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[allow(dead_code)]
pub(crate) mod tests_support {
    use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    use ryujinx_memory::tracking::test_helpers::make_test_tracking;
    use ryujinx_memory::tracking::{MultiRegionHandle, RegionFlags, RegionHandle};

    use super::{Buffer, BufferContextOps, BufferRendererOps};
    use crate::memory::BufferStage;
    use crate::memory::physical_memory::PhysicalMemory;
    use ryujinx_graphics_gal::enums::BufferAccess;
    use ryujinx_graphics_gal::types::{BufferHandle, BufferRange};

    // -- Mock renderer ops --

    pub struct MockRendererOps {
        pub buffers: Mutex<Vec<(BufferHandle, Vec<u8>)>>,
        pub next_handle: AtomicU64,
        pub copy_log: Mutex<Vec<(BufferHandle, BufferHandle, i32, i32, i32)>>,
        pub set_data_calls: AtomicU64,
    }

    impl MockRendererOps {
        pub fn new() -> Self {
            Self {
                buffers: Mutex::new(Vec::new()),
                next_handle: AtomicU64::new(1),
                copy_log: Mutex::new(Vec::new()),
                set_data_calls: AtomicU64::new(0),
            }
        }
    }

    impl BufferRendererOps for MockRendererOps {
        fn create_buffer(&self, size: i32, _access: BufferAccess) -> BufferHandle {
            let id = self.next_handle.fetch_add(1, Ordering::Relaxed);
            let handle = BufferHandle::from_raw(id);
            self.buffers
                .lock()
                .unwrap()
                .push((handle, vec![0u8; size as usize]));
            handle
        }

        fn create_buffer_sparse(&self, storages: &[BufferRange]) -> BufferHandle {
            let total: i32 = storages.iter().map(|s| s.size).sum();
            self.create_buffer(total, BufferAccess::DEFAULT)
        }

        fn delete_buffer(&self, buffer: BufferHandle) {
            self.buffers.lock().unwrap().retain(|(h, _)| *h != buffer);
        }

        fn set_buffer_data(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
            self.set_data_calls.fetch_add(1, Ordering::Relaxed);
            let mut buffers = self.buffers.lock().unwrap();
            if let Some((_, buf_data)) = buffers.iter_mut().find(|(h, _)| *h == buffer) {
                let start = offset as usize;
                let end = start + data.len();
                if end <= buf_data.len() {
                    buf_data[start..end].copy_from_slice(data);
                }
            }
        }

        fn get_buffer_data(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
            let buffers = self.buffers.lock().unwrap();
            if let Some((_, data)) = buffers.iter().find(|(h, _)| *h == buffer) {
                let start = offset as usize;
                let end = (start + size as usize).min(data.len());
                data[start..end].to_vec()
            } else {
                vec![0u8; size as usize]
            }
        }

        fn copy_buffer(
            &self,
            src: BufferHandle,
            dst: BufferHandle,
            src_offset: i32,
            dst_offset: i32,
            size: i32,
        ) {
            self.copy_log
                .lock()
                .unwrap()
                .push((src, dst, src_offset, dst_offset, size));

            let buffers = self.buffers.lock().unwrap();
            let src_data = buffers
                .iter()
                .find(|(h, _)| *h == src)
                .map(|(_, d)| d[src_offset as usize..(src_offset + size) as usize].to_vec());

            drop(buffers);

            if let Some(data) = src_data {
                let mut buffers = self.buffers.lock().unwrap();
                if let Some((_, dst_data)) = buffers.iter_mut().find(|(h, _)| *h == dst) {
                    let start = dst_offset as usize;
                    let end = start + data.len();
                    if end <= dst_data.len() {
                        dst_data[start..end].copy_from_slice(&data);
                    }
                }
            }
        }

        fn wait_sync(&self, _sync_number: u64) {}
        fn create_sync(&self, _id: u64, _strict: bool) {}
        fn background_context_action(&self, action: Box<dyn FnOnce() + Send>) {
            action();
        }
    }

    // -- Mock context ops --

    pub struct MockContextOps {
        pub sync_number: AtomicU64,
        pub sequence_number: AtomicI32,
    }

    impl MockContextOps {
        pub fn new() -> Self {
            Self {
                sync_number: AtomicU64::new(0),
                sequence_number: AtomicI32::new(0),
            }
        }
    }

    impl BufferContextOps for MockContextOps {
        fn sync_number(&self) -> u64 {
            self.sync_number.load(Ordering::Relaxed)
        }

        fn sequence_number(&self) -> i32 {
            self.sequence_number.load(Ordering::Relaxed)
        }

        fn register_sync_action(
            &self,
            _action: Box<dyn crate::synchronization::SyncActionHandler + Send>,
        ) {
        }

        fn register_buffer_migration(
            &self,
            _migration: Arc<crate::memory::buffer_migration::BufferMigration>,
        ) {
        }
    }

    // -- Mock CPU memory using real MemoryTracking --

    pub struct MockCpuMemory {
        pub data: Mutex<Vec<u8>>,
        pub tracking: ryujinx_memory::tracking::MemoryTracking,
    }

    impl MockCpuMemory {
        pub fn new(size: usize) -> Self {
            Self {
                data: Mutex::new(vec![0u8; size]),
                tracking: make_test_tracking(),
            }
        }

        pub fn write_data(&self, offset: u64, bytes: &[u8]) {
            let mut data = self.data.lock().unwrap();
            let start = offset as usize;
            data[start..start + bytes.len()].copy_from_slice(bytes);
        }
    }

    impl crate::memory::physical_memory::CpuMemoryBackend for MockCpuMemory {
        fn read(&self, va: u64, data: &mut [u8]) {
            let d = self.data.lock().unwrap();
            data.copy_from_slice(&d[va as usize..va as usize + data.len()]);
        }
        fn write(&self, va: u64, data: &[u8]) {
            let mut d = self.data.lock().unwrap();
            d[va as usize..va as usize + data.len()].copy_from_slice(data);
        }
        fn write_untracked(&self, va: u64, data: &[u8]) {
            self.write(va, data);
        }
        fn get_span(&self, va: u64, size: usize, _tracked: bool) -> Vec<u8> {
            let d = self.data.lock().unwrap();
            d[va as usize..va as usize + size].to_vec()
        }
        fn get_host_regions(
            &self,
            _va: u64,
            _size: u64,
        ) -> Vec<ryujinx_memory::range::HostMemoryRange> {
            Vec::new()
        }
        fn is_mapped(&self, _va: u64) -> bool {
            true
        }
        fn signal_memory_tracking(
            &self,
            va: u64,
            size: u64,
            write: bool,
            precise: bool,
            exempt_id: Option<i32>,
        ) {
            let _ = self
                .tracking
                .virtual_memory_event(va, size, write, precise, exempt_id, false);
        }
        fn get_writable_region(
            &self,
            va: u64,
            size: usize,
            _tracked: bool,
        ) -> ryujinx_memory::writable_region::WritableRegion {
            let data = self.get_span(va, size, false);
            ryujinx_memory::writable_region::WritableRegion::unmanaged(data)
        }
        fn write_with_redundancy_check(&self, va: u64, data: &[u8]) -> bool {
            self.write(va, data);
            true
        }
        fn begin_tracking(
            &self,
            address: u64,
            size: u64,
            id: i32,
            flags: RegionFlags,
        ) -> RegionHandle {
            self.tracking.begin_tracking(address, size, id, flags)
        }
        fn begin_granular_tracking(
            &self,
            address: u64,
            size: u64,
            handles: Option<Vec<RegionHandle>>,
            granularity: u64,
            id: i32,
            flags: RegionFlags,
        ) -> MultiRegionHandle {
            self.tracking
                .begin_granular_tracking(address, size, handles, granularity, id, flags)
        }
        fn begin_smart_granular_tracking(
            &self,
            _address: u64,
            _size: u64,
            _granularity: u64,
            _id: i32,
        ) -> ryujinx_memory::tracking::SmartMultiRegionHandle {
            unimplemented!()
        }
    }

    // -- Shared test helper --

    /// Create mock dependencies for `buffer/buffer_cache` tests.
    pub fn make_test_deps(
        mem_size: usize,
    ) -> (
        Arc<dyn BufferRendererOps>,
        Arc<PhysicalMemory>,
        Arc<dyn BufferContextOps>,
    ) {
        let renderer = Arc::new(MockRendererOps::new());
        let cpu_mem = Box::new(MockCpuMemory::new(mem_size));
        let phys = Arc::new(PhysicalMemory::new(cpu_mem));
        let context = Arc::new(MockContextOps::new());
        (renderer, phys, context)
    }

    /// Create a single test buffer with mock dependencies.
    pub fn make_test_buffer(
        address: u64,
        size: u64,
    ) -> (Arc<Buffer>, Arc<MockRendererOps>, Arc<MockContextOps>) {
        let renderer = Arc::new(MockRendererOps::new());
        let cpu_mem = Box::new(MockCpuMemory::new(0x10000));
        let phys = Arc::new(PhysicalMemory::new(cpu_mem));
        let context = Arc::new(MockContextOps::new());

        let buf = Buffer::new(
            renderer.clone(),
            phys,
            context.clone(),
            address,
            size,
            BufferStage::None,
            false,
            &[],
        );

        (buf, renderer, context)
    }
}
