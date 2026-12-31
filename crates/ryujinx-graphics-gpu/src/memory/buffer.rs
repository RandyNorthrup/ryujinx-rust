// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU buffer -- stores vertex, index, uniform, storage data.
//!
//! Tracks guest-to-host memory synchronization, dirty ranges, GPU-modified
//! ranges, and backing type management.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Memory.Buffer`.

use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering,
};
use std::sync::{Arc, OnceLock, Weak};

use parking_lot::{Condvar, Mutex, RwLock};
use ryujinx_graphics_gal::enums::BufferAccess;
use ryujinx_graphics_gal::types::{BufferHandle, BufferRange};
use ryujinx_graphics_gal::{CpuSyncSpan, CpuSyncStaging};
use ryujinx_memory::tracking::{
    MultiRegionHandle, RegionFlags, RegionHandle, ReprotectBatch, ReprotectUpdate, SubPageDecision,
    SubPageHandler, current_tracked_access,
};

use super::buffer_backing_state::BufferBackingState;
use super::buffer_migration::{BufferFlushAction, BufferMigration};
use super::buffer_modified_range_list::{BufferModifiedRangeList, SubPageRangeState};
use super::memory_manager::{PAGE_MASK, PhysicalMemoryOps};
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
/// The same waits split by [`ExtFlushCause`].
static EXT_FLUSH_CAUSE_CNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static EXT_FLUSH_CAUSE_NS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Exact-range sub-page read drains on shared/double-buffered 4 KiB pages.
static EXT_FLUSH_HIT_COMPLETED_ON_DIRTY_PAGE: AtomicU64 = AtomicU64::new(0);
static EXT_FLUSH_HIT_SHORTER_SYNC: AtomicU64 = AtomicU64::new(0);
/// Snapshots queued by [`Buffer::snapshot_for_readback`], and what came of them.
static RB_QUEUED: AtomicU64 = AtomicU64::new(0);
static RB_RETIRED: AtomicU64 = AtomicU64::new(0);
static RB_WRITTEN: AtomicU64 = AtomicU64::new(0);
static RB_SKIP_BDA: AtomicU64 = AtomicU64::new(0);
static RB_SKIP_UNARMED: AtomicU64 = AtomicU64::new(0);
static RB_OUTDATED: AtomicU64 = AtomicU64::new(0);
static RB_DRAINED: AtomicU64 = AtomicU64::new(0);
/// Syncs without a snapshot because of [`SnapshotThrottle`].
static RB_HELD_BACK: AtomicU64 = AtomicU64::new(0);
/// Syncs without a snapshot of a buffer that the CPU did wait for: because virtual
/// buffers depend on it, because too much was written, or because the renderer refused.
static RB_VIRTUAL: AtomicU64 = AtomicU64::new(0);
static RB_TOO_LARGE: AtomicU64 = AtomicU64::new(0);
static RB_REFUSED: AtomicU64 = AtomicU64::new(0);
/// Calls of [`BdaDirtyQueue::sync_tracked`], the buffers looked at, and the time taken.
static BDA_SEARCHES: AtomicU64 = AtomicU64::new(0);
static BDA_SEARCH_VISITS: AtomicU64 = AtomicU64::new(0);
static BDA_SEARCH_NS: AtomicU64 = AtomicU64::new(0);
static BDA_FIND_NS: AtomicU64 = AtomicU64::new(0);
static BDA_PREHASH_NS: AtomicU64 = AtomicU64::new(0);
static BDA_FINISH_NS: AtomicU64 = AtomicU64::new(0);
static BDA_PREHASH_PAGES: AtomicU64 = AtomicU64::new(0);
static BDA_OWN_EMPTY: AtomicU64 = AtomicU64::new(0);
/// Pages compared with their hash, and how many of those were the same.
static PAGES_CHECKED: AtomicU64 = AtomicU64::new(0);
static PAGES_UNCHANGED: AtomicU64 = AtomicU64::new(0);
/// Changes made to the write tracking of pages because of [`PageFindings`].
static PAGES_DEMOTED: AtomicU64 = AtomicU64::new(0);
static PAGES_PINNED: AtomicU64 = AtomicU64::new(0);
static PAGES_UNPINNED: AtomicU64 = AtomicU64::new(0);

/// Why data was not in guest memory yet when an `external_flush` needed it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExtFlushCause {
    /// The access was not one of the guest, so nothing is known about it.
    Host,
    /// It was not even submitted, see [`ReadbackSubmitPacer`].
    HeldBack,
    /// The GPU was not done, but copies of the buffer were on their way.
    TooEarly,
    /// The GPU was not done, and nothing of the buffer was going to be copied.
    NotCopied,
}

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

/// Compresses a 64-bit `guest_cpu_write_gen` into a non-zero `u32` tag
/// (`0` reserved for untracked / invalid, period = `2^31` without consecutive
/// collisions).
#[inline]
#[must_use]
pub(crate) const fn compact_cpu_gen(raw: u64) -> u32 {
    if raw == 0 {
        0
    } else {
        (raw as u32) | 0x8000_0000
    }
}

/// 4-bucket `host_sync post` diagnostic timers/counters (`RYUJINX_DIAG_STATS=1`).
static POST_DIAG_WB_RET_NS: AtomicU64 = AtomicU64::new(0);
static POST_DIAG_ARM_REPROT_NS: AtomicU64 = AtomicU64::new(0);
static POST_DIAG_ARM_WALK_NS: AtomicU64 = AtomicU64::new(0);
static POST_DIAG_ARM_DEFER_NS: AtomicU64 = AtomicU64::new(0);
static POST_DIAG_ARM_FLUSH_NS: AtomicU64 = AtomicU64::new(0);
static POST_DIAG_ARM_FLUSH_CALLS: AtomicU64 = AtomicU64::new(0);
static POST_DIAG_DIRTY_LOAD_NS: AtomicU64 = AtomicU64::new(0);
static POST_DIAG_TEX_OTHER_NS: AtomicU64 = AtomicU64::new(0);
static POST_DIAG_BUF_BATCHES: AtomicU64 = AtomicU64::new(0);
static POST_DIAG_VOL_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// Records non-buffer post-sync action time (e.g. texture sync actions) for
/// `[diag-sem] host_sync_post` (`RYUJINX_DIAG_STATS=1`).
#[inline]
pub(crate) fn record_host_sync_post_tex_other(ns: u64) {
    POST_DIAG_TEX_OTHER_NS.fetch_add(ns, Ordering::Relaxed);
}

/// Prints the 4-bucket `host_sync post` sub-breakdown (`RYUJINX_DIAG_STATS=1`).
pub(crate) fn dump_host_sync_post_diag() {
    if !ext_flush_diag_enabled() {
        return;
    }
    let wb_ret = POST_DIAG_WB_RET_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
    let arm_reprot = POST_DIAG_ARM_REPROT_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
    let arm_walk = POST_DIAG_ARM_WALK_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
    let arm_defer = POST_DIAG_ARM_DEFER_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
    let arm_flush = POST_DIAG_ARM_FLUSH_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
    let arm_calls = POST_DIAG_ARM_FLUSH_CALLS.swap(0, Ordering::Relaxed);
    let dirty_load = POST_DIAG_DIRTY_LOAD_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
    let tex_other = POST_DIAG_TEX_OTHER_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
    let batches = POST_DIAG_BUF_BATCHES.swap(0, Ordering::Relaxed);
    let vol_skip = POST_DIAG_VOL_SKIPPED.swap(0, Ordering::Relaxed);
    if batches == 0 && tex_other == 0.0 {
        return;
    }
    eprintln!(
        "[diag-sem] host_sync_post: wb_ret={wb_ret:.1}ms \
         arm_reprot={arm_reprot:.1}ms (walk={arm_walk:.1}ms defer={arm_defer:.1}ms \
         flush={arm_flush:.1}ms calls={arm_calls}) \
         dirty_load={dirty_load:.1}ms tex_other={tex_other:.1}ms \
         (buf_batches={batches} vol_skip={vol_skip})"
    );
}

#[inline]
fn ext_flush_diag_enabled() -> bool {
    *EXT_FLUSH_DIAG_ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
}

/// Prints the `Buffer::external_flush` `wait_sync`, readback snapshot and BDA search
/// summaries (`RYUJINX_DIAG_STATS=1`).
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

    let causes: Vec<String> = ["host", "held_back", "too_early", "not_copied"]
        .iter()
        .zip(EXT_FLUSH_CAUSE_CNT.iter().zip(&EXT_FLUSH_CAUSE_NS))
        .map(|(name, (count, ns))| {
            let ms = ns.load(Ordering::Relaxed) as f64 / 1e6;
            format!("{name}={}({ms:.1}ms)", count.load(Ordering::Relaxed))
        })
        .collect();
    eprintln!("[diag-ext-flush-cause] {}", causes.join(" "));
    eprintln!(
        "[diag-ext-flush-hit] hit_completed_on_dirty_page={} hit_shorter_sync={}",
        EXT_FLUSH_HIT_COMPLETED_ON_DIRTY_PAGE.load(Ordering::Relaxed),
        EXT_FLUSH_HIT_SHORTER_SYNC.load(Ordering::Relaxed),
    );
    ryujinx_cpu::guest_fault::dump_subpage_diag();

    eprintln!(
        "[diag-readback] queued={} retired={} written={} skip_bda={} skip_unarmed={} \
         outdated={} held_back={} virtual={} too_large={} refused={} drained={}",
        RB_QUEUED.load(Ordering::Relaxed),
        RB_RETIRED.load(Ordering::Relaxed),
        RB_WRITTEN.load(Ordering::Relaxed),
        RB_SKIP_BDA.load(Ordering::Relaxed),
        RB_SKIP_UNARMED.load(Ordering::Relaxed),
        RB_OUTDATED.load(Ordering::Relaxed),
        RB_HELD_BACK.load(Ordering::Relaxed),
        RB_VIRTUAL.load(Ordering::Relaxed),
        RB_TOO_LARGE.load(Ordering::Relaxed),
        RB_REFUSED.load(Ordering::Relaxed),
        RB_DRAINED.load(Ordering::Relaxed),
    );

    let [inv_submit, inv_sem, inv_syncpt, inv_other] =
        crate::engine::guest_write_journal::invalidation_counts();
    eprintln!(
        "[diag-bda-search] searches={} visited={} ({:.1}ms) | pages checked={} unchanged={} \
         demoted={} pinned={} unpinned={} | inv_submit={inv_submit} inv_sem={inv_sem} \
         inv_syncpt={inv_syncpt} inv_other={inv_other}",
        BDA_SEARCHES.load(Ordering::Relaxed),
        BDA_SEARCH_VISITS.load(Ordering::Relaxed),
        BDA_SEARCH_NS.load(Ordering::Relaxed) as f64 / 1e6,
        PAGES_CHECKED.load(Ordering::Relaxed),
        PAGES_UNCHANGED.load(Ordering::Relaxed),
        PAGES_DEMOTED.load(Ordering::Relaxed),
        PAGES_PINNED.load(Ordering::Relaxed),
        PAGES_UNPINNED.load(Ordering::Relaxed),
    );
    let bda_find = BDA_FIND_NS.load(Ordering::Relaxed);
    let bda_prehash = BDA_PREHASH_NS.load(Ordering::Relaxed);
    let bda_finish = BDA_FINISH_NS.load(Ordering::Relaxed);
    if bda_find + bda_prehash + bda_finish > 0 {
        eprintln!(
            "[diag-bda-detail] find={:.1}ms prehash={:.1}ms(pages={}) finish={:.1}ms own_empty={}",
            bda_find as f64 / 1e6,
            bda_prehash as f64 / 1e6,
            BDA_PREHASH_PAGES.load(Ordering::Relaxed),
            bda_finish as f64 / 1e6,
            BDA_OWN_EMPTY.load(Ordering::Relaxed),
        );
    }
}

/// What came of writing GPU data to guest memory ahead of the CPU asking for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WriteBackOutcome {
    /// At least some of it was still current and is in guest memory now.
    Written,
    /// A shader may have written to the buffer through its address since.
    SkippedBda,
    /// The CPU could access all of the pages: they were not protected yet, or it
    /// asked for the data first.
    SkippedUnarmed,
    /// Nothing of it was current anymore, or the buffer is no longer in use.
    Outdated,
    /// The GPU thread already took care of it, see [`Buffer::write_back_retired`].
    Drained,
}

impl WriteBackOutcome {
    /// Count the outcome of a snapshot for [`dump_ext_flush_diag`].
    fn count(self) {
        let counter = match self {
            Self::Written => &RB_WRITTEN,
            Self::SkippedBda => &RB_SKIP_BDA,
            Self::SkippedUnarmed => &RB_SKIP_UNARMED,
            Self::Outdated => &RB_OUTDATED,
            Self::Drained => &RB_DRAINED,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }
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
    /// Upload data that the guest CPU wrote to its memory, rather than an engine in
    /// between two draws, so that the backend may do it ahead of draws it already
    /// recorded.
    fn set_buffer_data_cpu_sync(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
        self.set_buffer_data(buffer, offset, data);
    }
    /// Batched variant of [`Self::set_buffer_data_cpu_sync`].
    fn set_buffer_data_batch_cpu_sync(&self, buffer: BufferHandle, spans: &[(i32, &[u8])]) {
        for &(offset, data) in spans {
            self.set_buffer_data_cpu_sync(buffer, offset, data);
        }
    }
    /// Owned zero-copy variant of [`Self::set_buffer_data_batch_cpu_sync`].
    ///
    /// Each `(dst_offset, src_offset, len)` tuple uploads
    /// `&bytes[src_offset as usize..(src_offset + len) as usize]` to `buffer`
    /// at `dst_offset`.
    fn set_buffer_data_batch_cpu_sync_owned(
        &self,
        buffer: BufferHandle,
        bytes: Arc<Vec<u8>>,
        spans: &[(i32, u32, u32)],
    ) {
        let slice = bytes.as_slice();
        if spans.len() <= 16 {
            let mut batch = [(0, &slice[..0]); 16];
            for (entry, &(dst_off, src_off, len)) in batch.iter_mut().zip(spans) {
                let start = src_off as usize;
                *entry = (dst_off, &slice[start..start + len as usize]);
            }
            self.set_buffer_data_batch_cpu_sync(buffer, &batch[..spans.len()]);
            return;
        }
        for chunk in spans.chunks(MAX_BATCHED_SPANS) {
            let mut batch = [(0, &slice[..0]); MAX_BATCHED_SPANS];
            for (entry, &(dst_off, src_off, len)) in batch.iter_mut().zip(chunk) {
                let start = src_off as usize;
                *entry = (dst_off, &slice[start..start + len as usize]);
            }
            self.set_buffer_data_batch_cpu_sync(buffer, &batch[..chunk.len()]);
        }
    }
    /// Zero-copy staging variant of [`Self::set_buffer_data_batch_cpu_sync`],
    /// allowing callers to copy and hash candidate pages directly into the
    /// renderer's staging arena and roll back cleanly if zero spans are emitted.
    fn set_buffer_data_cpu_sync_with(
        &self,
        buffer: BufferHandle,
        max_spans: usize,
        fill: &mut dyn FnMut(&mut CpuSyncStaging<'_>, &mut [CpuSyncSpan]) -> usize,
    ) {
        if max_spans == 0 {
            return;
        }
        let mut tmp = Vec::new();
        let mut staging = CpuSyncStaging::new(&mut tmp);
        let mut spans = vec![(0_i32, 0_usize, 0_usize); max_spans];
        let count = fill(&mut staging, &mut spans).min(max_spans);
        let (_, committed) = staging.finish();
        if count == 0 || committed == 0 {
            return;
        }
        if count == 1 {
            let (offset, rel, len) = spans[0];
            self.set_buffer_data_cpu_sync(buffer, offset, &tmp[rel..rel + len]);
        } else {
            let mut batch: Vec<(i32, &[u8])> = Vec::with_capacity(count);
            for &(offset, rel, len) in &spans[..count] {
                batch.push((offset, &tmp[rel..rel + len]));
            }
            self.set_buffer_data_batch_cpu_sync(buffer, &batch);
        }
    }
    /// Inline UBO data update for pure-UBO buffers.
    fn set_buffer_data_ubo_inline(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
        self.set_buffer_data(buffer, offset, data);
    }
    /// Whether the CPU caches what it reads from buffers in host memory.
    fn host_buffers_are_cached(&self) -> bool {
        false
    }
    /// Whether all non-sparse buffers allocated by the backend live in CPU-visible
    /// cached host memory (true on UMA integrated GPUs).
    fn all_buffers_are_host_visible(&self) -> bool {
        false
    }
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
    /// Highest sync number known to have been reached, without waiting.
    ///
    /// 0 if there is none, which is also what a renderer that cannot tell returns.
    fn get_current_sync(&self) -> u64 {
        0
    }
    /// Copy `[offset, offset + size)` of `buffer` as of now, and pass the bytes to
    /// `on_retire` once the GPU is done with the submission holding the copy.
    ///
    /// To be called before the sync `sync_id` is created, so that the copy is
    /// never part of a later submission than the sync. Returns `false`, dropping
    /// `on_retire`, if that is not possible.
    ///
    /// `on_retire` may run on any thread, but not under a lock that is needed to
    /// read buffers or to wait for a sync: it takes locks of the buffer and of its
    /// memory tracking, whose owners may be waiting for a thread that does either.
    fn snapshot_buffer_for_readback(
        &self,
        _buffer: BufferHandle,
        _offset: usize,
        _size: usize,
        _sync_id: u64,
        _on_retire: Box<dyn FnOnce(&[u8]) + Send>,
    ) -> bool {
        false
    }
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
    /// [`Self::bda_write_epoch`] when the sync `sync_number` was sealed, or `None` if
    /// that is not known (anymore).
    fn bda_write_epoch_at_sync(&self, _sync_number: u64) -> Option<u64> {
        None
    }
    /// [`Self::sync_number`] as of when [`Self::bda_write_epoch`] was last bumped. Once
    /// that sync is completed, so is everything shaders wrote through device addresses.
    ///
    /// The default is the current one, as if one of those shaders was running all the time.
    fn last_bda_write_sync(&self) -> u64 {
        self.sync_number()
    }
    /// Create the sync `sync_number` if it is the next one and this is the GPU thread, so
    /// that it can be waited for. Returns whether it exists.
    fn ensure_sync_created(&self, sync_number: u64) -> bool {
        sync_number < self.sync_number()
    }
    /// Monotonic presented frame number (used for idle buffer LRU eviction, and to
    /// tell for how long volatile pages have been unchanged).
    fn frame_number(&self) -> u64 {
        0
    }
    /// Monotonic guest-CPU write visibility generation (bumped on submissions,
    /// CPU-signaled sync waits, explicit CPU syncs, and frame boundaries).
    /// Returns `0` when untracked (e.g. unit-test mocks), falling back to
    /// `sequence_number`.
    fn guest_cpu_write_gen(&self) -> u64 {
        0
    }
    /// True when the host GPU has <= 6 GiB of VRAM so buffer caches use tighter
    /// physical and multi-range budgets to avoid system-RAM spill.
    fn is_low_vram_host(&self) -> bool {
        false
    }
}

/// What an early submission is made for, see [`ReadbackSubmitPacer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReadbackTier {
    /// Results that the CPU is known to read.
    Results,
    /// Data that merely shares pages with what the CPU accesses, as far as is known.
    SharedPage,
}

/// Limits of a [`SubmitTier`].
#[derive(Clone, Copy)]
struct SubmitLimits {
    /// Submissions that may directly follow each other at first.
    burst: u64,
    /// Most that `SubmitBucket::burst` grows to.
    max_burst: u64,
    /// Time it takes to get one token back.
    refill_ns: u64,
}

/// Paces the command buffer submissions that get the results the CPU reads back
/// going before it asks for them.
///
/// One submission per GPU write would overflow the 16-slot command buffer ring in
/// compute frames with hundreds of per-dispatch semaphores (e.g. MKW's 626 submits
/// per frame), and splitting a frame into many keeps the GPU from batching it.
///
/// Results tend to come in groups, though, with a sync for each of a few buffers in
/// a row. Those all go right away, as long as there are tokens left for them. How many
/// that takes is learned from the CPU having to wait for one that did not.
///
/// Each [`ReadbackTier`] has tokens of its own, so that the many buffers that only share
/// pages with what the CPU accesses do not use up those of the results it waits for.
struct ReadbackSubmitPacer {
    results: SubmitTier,
    shared_page: SubmitTier,
}

/// The submissions for one [`ReadbackTier`].
struct SubmitTier {
    limits: SubmitLimits,
    bucket: Mutex<SubmitBucket>,
    /// Whether the GPU wrote to a buffer of this tier since the last submission made for
    /// any tier. Stays set while there is no token for another one, so that the first
    /// sync after a refill makes up for it, even if it is for another buffer.
    written_since_submit: AtomicBool,
    /// Lock-free mirror of `bucket.held_back_since.is_some()` so on-time strict
    /// submissions clear `written_since_submit` without locking `bucket`.
    has_held_back: AtomicBool,
}

/// Token bucket of a [`SubmitTier`].
struct SubmitBucket {
    /// Submissions that may be made without waiting for a refill.
    tokens: u64,
    /// Most `tokens` there can be.
    burst: u64,
    /// Time up to which `tokens` accounts for refills.
    last_refill_ns: u64,
    /// First sync since the last submission that was not submitted for want of a token.
    held_back_since: Option<u64>,
    /// Latest sync that was held back for want of a token (`0` when none).
    last_held_back_sync: u64,
    /// Inclusive `(first_sync, last_sync)` window of held-back syncs that were
    /// later flushed by a subsequent submission; cleared only when
    /// `completed_sync >= last_held_back_sync` or consumed by a stall so late
    /// stalls on token-starved syncs still classify as `HeldBack` and adapt `burst`.
    late_held_back: Option<(u64, u64)>,
}

impl SubmitTier {
    const fn new(limits: SubmitLimits) -> Self {
        Self {
            limits,
            bucket: Mutex::new(SubmitBucket {
                tokens: limits.burst,
                burst: limits.burst,
                last_refill_ns: 0,
                held_back_since: None,
                last_held_back_sync: 0,
                late_held_back: None,
            }),
            written_since_submit: AtomicBool::new(false),
            has_held_back: AtomicBool::new(false),
        }
    }

    /// Whether there is anything to submit for this tier at the sync `sync_number`, and a
    /// token left to do so, which this takes.
    fn try_submit(&self, sync_number: u64, now_ns: u64) -> bool {
        if !self.written_since_submit.load(Ordering::Acquire) {
            return false;
        }
        let refill_ns = self.limits.refill_ns;
        let mut bucket = self.bucket.lock();
        let refill = now_ns.saturating_sub(bucket.last_refill_ns) / refill_ns;
        bucket.tokens = bucket.burst.min(bucket.tokens + refill);
        if bucket.tokens == bucket.burst {
            // Time spent with a full bucket does not count toward the next token.
            bucket.last_refill_ns = now_ns;
        } else {
            bucket.last_refill_ns += refill * refill_ns;
        }
        if bucket.tokens == 0 {
            if bucket.held_back_since.is_none() {
                bucket.held_back_since = Some(sync_number);
                bucket.last_held_back_sync = sync_number;
            } else {
                bucket.last_held_back_sync = bucket.last_held_back_sync.max(sync_number);
            }
            self.has_held_back.store(true, Ordering::Release);
            return false;
        }
        bucket.tokens -= 1;
        true
    }

    /// Note a submission. It has everything written so far, whichever tier it is for.
    ///
    /// Moves any active `held_back_since..=last_held_back_sync` window into
    /// `late_held_back` instead of discarding it, so a CPU stall on those
    /// delayed syncs before `completed_sync >= last_held_back_sync` still
    /// classifies as `HeldBack` and grows `burst`.
    fn note_submitted(&self) {
        if self.written_since_submit.swap(false, Ordering::AcqRel)
            && self.has_held_back.swap(false, Ordering::AcqRel)
        {
            let mut bucket = self.bucket.lock();
            if let Some(since) = bucket.held_back_since.take() {
                let hi = bucket.last_held_back_sync.max(since);
                bucket.late_held_back = Some(match bucket.late_held_back {
                    Some((prev_lo, prev_hi)) => (prev_lo.min(since), prev_hi.max(hi)),
                    None => (since, hi),
                });
            }
        }
    }

    /// See [`ReadbackSubmitPacer::note_stall_at`].
    fn note_stall_at(&self, sync_number: u64, completed_sync: u64) -> bool {
        let mut bucket = self.bucket.lock();
        if completed_sync != 0
            && bucket
                .late_held_back
                .is_some_and(|(_, hi)| completed_sync.wrapping_sub(hi) as i64 >= 0)
        {
            bucket.late_held_back = None;
            if bucket.held_back_since.is_none() {
                bucket.last_held_back_sync = 0;
            }
        }
        let currently_held = bucket
            .held_back_since
            .is_some_and(|since| sync_number >= since);
        let submitted_late = bucket
            .late_held_back
            .is_some_and(|(lo, hi)| sync_number >= lo && sync_number <= hi);
        if currently_held || submitted_late {
            if currently_held {
                bucket.held_back_since = None;
                self.has_held_back.store(false, Ordering::Release);
            }
            bucket.late_held_back = bucket.late_held_back.and_then(|(lo, hi)| {
                if sync_number < hi {
                    Some((lo.max(sync_number.saturating_add(1)), hi))
                } else {
                    None
                }
            });
            if bucket.held_back_since.is_none() && bucket.late_held_back.is_none() {
                bucket.last_held_back_sync = 0;
            }
            bucket.burst = self.limits.max_burst.min(bucket.burst + 1);
            return true;
        }
        false
    }
}

impl ReadbackSubmitPacer {
    /// The CPU waits for every one of these that is not submitted, which takes far longer
    /// than submitting it does. A token every 0.25 ms with a 16-submit burst absorbs
    /// back-to-back readback groups cleanly once token-stealing is eliminated.
    const RESULTS: SubmitLimits = SubmitLimits {
        burst: 16,
        max_burst: 24,
        refill_ns: 250_000,
    };
    /// A token every 0.75 ms bounds speculative shared-page readback submissions while
    /// retiring boundary snapshots before guest CPU reads/writes stall on them.
    ///
    /// Data without a token is only submitted along with later work, so the CPU may have
    /// to wait for that as well. Submitting all of it right away still costs more in
    /// total: every submission takes CPU time, and keeps the GPU from batching work.
    const SHARED_PAGE: SubmitLimits = SubmitLimits {
        burst: 6,
        max_burst: 16,
        refill_ns: 750_000,
    };

    const fn new() -> Self {
        Self {
            results: SubmitTier::new(Self::RESULTS),
            shared_page: SubmitTier::new(Self::SHARED_PAGE),
        }
    }

    const fn tier(&self, tier: ReadbackTier) -> &SubmitTier {
        match tier {
            ReadbackTier::Results => &self.results,
            ReadbackTier::SharedPage => &self.shared_page,
        }
    }

    /// Note a GPU write to a buffer of `tier`.
    fn note_readback_written(&self, tier: ReadbackTier) {
        let written = &self.tier(tier).written_since_submit;
        // Checked first, as this runs for every binding of such a buffer.
        if !written.load(Ordering::Relaxed) {
            written.store(true, Ordering::Release);
        }
    }

    /// Note that a strict host submission flushed all queued readback writes
    /// across every tier.
    fn note_submitted(&self) {
        self.results.note_submitted();
        self.shared_page.note_submitted();
    }

    /// Whether to submit at the sync `sync_number`, which is about to be created.
    fn should_submit(&self, sync_number: u64, now_ns: impl FnOnce() -> u64) -> bool {
        let tiers = [&self.results, &self.shared_page];
        if !tiers
            .iter()
            .any(|tier| tier.written_since_submit.load(Ordering::Acquire))
        {
            return false;
        }
        let now_ns = now_ns();
        // A token of either is enough, so the second one is only asked if need be.
        let submits = tiers
            .iter()
            .any(|tier| tier.try_submit(sync_number, now_ns));
        if submits {
            self.note_submitted();
        }
        submits
    }

    /// Note that the CPU has to wait for the sync `sync_number`, which submits it if
    /// that did not happen yet. Returns whether it was held back until now or
    /// submitted late while still incomplete (`completed_sync < last_held_back_sync`).
    ///
    /// If so, groups of results are larger than a burst: allow for one more.
    fn note_stall_at(&self, sync_number: u64, completed_sync: u64) -> bool {
        // Both, as submitting the sync gets what either of them held back going.
        let results = self.results.note_stall_at(sync_number, completed_sync);
        let shared_page = self.shared_page.note_stall_at(sync_number, completed_sync);
        results || shared_page
    }

    #[cfg(test)]
    fn note_stall(&self, sync_number: u64) -> bool {
        self.note_stall_at(sync_number, 0)
    }
}

/// Shared by all buffers, as they also share the command buffer.
static READBACK_SUBMIT_PACER: ReadbackSubmitPacer = ReadbackSubmitPacer::new();

/// Notes that a strict host sync submission flushed all queued readback writes
/// across every `ReadbackSubmitPacer` tier.
pub(crate) fn note_readback_submitted() {
    READBACK_SUBMIT_PACER.note_submitted();
}

/// Decides whether [`Buffer::snapshot_for_readback`] may add to the copies that are
/// in flight for a buffer.
///
/// Copies retire in order, and it is the newest one that the CPU is going to read.
/// Leaving that out for older ones still being in flight makes the CPU wait for the
/// GPU, although all of the work for not having to was done. Hence there is no limit,
/// unless most of the copies prove useless: overwritten by the time they retired.
///
/// The guest only learns that results are ready from a syncpoint, so that is what the
/// newest ones are followed by. While there is a limit, other syncs go without copies.
struct SnapshotThrottle {
    /// Grows with each sync whose snapshots had nothing left of them when they retired,
    /// and shrinks with each one that was of use. A useful one now and then does not
    /// make up for many that were not.
    outdated_debt: AtomicU32,
    /// Debt from which on there is a limit.
    tolerated: AtomicU32,
    /// Whether [`Self::allows`] held back at least one sync since the last
    /// [`Self::record_stall`], so a subsequent stall still adapts even if an
    /// earlier sibling snapshot wrote back and paid off `outdated_debt` meanwhile.
    held_back_since_stall: AtomicBool,
}

impl SnapshotThrottle {
    /// Syncs that may have copies in flight while there is a limit.
    const MAX_IN_FLIGHT: u32 = 8;
    /// What a useless sync adds to the debt.
    const OUTDATED_COST: u32 = 2;
    /// What a useful one takes off.
    const WRITTEN_CREDIT: u32 = 3;
    /// Most debt there can be, for it to be paid off in reasonable time.
    const MAX_DEBT: u32 = 64;
    /// Initial value of `tolerated`.
    const TOLERATED_DEBT: u32 = 16;
    /// Largest value of `tolerated`. With more, there could never be a limit again.
    const MAX_TOLERATED_DEBT: u32 = Self::MAX_DEBT;

    const fn new() -> Self {
        Self {
            outdated_debt: AtomicU32::new(0),
            tolerated: AtomicU32::new(Self::TOLERATED_DEBT),
            held_back_since_stall: AtomicBool::new(false),
        }
    }

    /// Whether copies are only made ahead of syncpoints, and held back altogether once
    /// there are [`Self::MAX_IN_FLIGHT`].
    fn is_limiting(&self) -> bool {
        self.outdated_debt.load(Ordering::Relaxed) >= self.tolerated.load(Ordering::Relaxed)
    }

    /// Whether to copy what was written since the last sync, given the number of
    /// syncs that have copies in flight, and whether a guest syncpoint follows.
    fn allows(&self, in_flight: u32, syncpoint: bool) -> bool {
        let allowed = !self.is_limiting() || (syncpoint && in_flight < Self::MAX_IN_FLIGHT);
        if !allowed {
            self.held_back_since_stall.store(true, Ordering::Release);
        }
        allowed
    }

    /// Take the aggregated outcome of one sync's snapshots into account.
    fn record(&self, outcome: WriteBackOutcome) {
        match outcome {
            WriteBackOutcome::Written => {
                self.update_debt(|debt| debt.saturating_sub(Self::WRITTEN_CREDIT));
            }
            WriteBackOutcome::Outdated => {
                self.update_debt(|debt| (debt + Self::OUTDATED_COST).min(Self::MAX_DEBT));
            }
            // Those tell nothing about how fast the GPU overwrites the data.
            WriteBackOutcome::SkippedBda
            | WriteBackOutcome::SkippedUnarmed
            | WriteBackOutcome::Drained => {}
        }
    }

    /// Replace the debt with what `update` returns for it. Snapshots may retire on more
    /// than one thread.
    fn update_debt(&self, update: impl Fn(u32) -> u32) {
        let mut debt = self.outdated_debt.load(Ordering::Relaxed);
        loop {
            let updated = update(debt);
            if updated == debt {
                return;
            }
            match self.outdated_debt.compare_exchange_weak(
                debt,
                updated,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(current) => debt = current,
            }
        }
    }

    /// The CPU had to wait for the GPU after all, without any copy on its way.
    ///
    /// If a limit is currently in place, or held back a sync since the last stall,
    /// it may be what held the needed copy back. A buffer that is written many times
    /// before the CPU reads the last result needs more useless copies to be tolerated,
    /// so that this one is made.
    fn record_stall(&self) {
        let was_held_back = self.held_back_since_stall.swap(false, Ordering::AcqRel);
        if self.is_limiting() || was_held_back {
            let tolerated = self.tolerated.load(Ordering::Relaxed);
            self.tolerated.store(
                (tolerated * 2).min(Self::MAX_TOLERATED_DEBT),
                Ordering::Relaxed,
            );
            self.outdated_debt.store(0, Ordering::Relaxed);
        }
    }
}

/// Counts toward [`Buffer::in_flight_snapshots`] for as long as it exists, and
/// aggregates all span outcomes of a single sync into one [`SnapshotThrottle`]
/// update when the last span of that sync finishes.
///
/// Owned by the callbacks for one sync, so that it does not matter whether the
/// renderer runs them or drops them. The counter and throttle are shared rather
/// than reached through the buffer, as a callback must not become the last owner
/// of the buffer.
struct InFlightSnapshot {
    counter: Arc<AtomicU32>,
    throttle: Arc<SnapshotThrottle>,
    /// Best outcome seen across all spans of this sync, ordered along the lattice
    /// `None(0) < Outdated(1) < Skipped(2) < Written(3)`.
    best_outcome: AtomicU8,
}

impl InFlightSnapshot {
    const OUTCOME_NONE: u8 = 0;
    const OUTCOME_OUTDATED: u8 = 1;
    const OUTCOME_SKIPPED: u8 = 2;
    const OUTCOME_WRITTEN: u8 = 3;

    fn new(counter: &Arc<AtomicU32>, throttle: &Arc<SnapshotThrottle>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self {
            counter: Arc::clone(counter),
            throttle: Arc::clone(throttle),
            best_outcome: AtomicU8::new(Self::OUTCOME_NONE),
        }
    }

    /// Fold one span's write-back outcome into this sync's aggregated outcome.
    fn record_span_outcome(&self, outcome: WriteBackOutcome) {
        let rank = match outcome {
            WriteBackOutcome::Outdated => Self::OUTCOME_OUTDATED,
            WriteBackOutcome::SkippedBda
            | WriteBackOutcome::SkippedUnarmed
            | WriteBackOutcome::Drained => Self::OUTCOME_SKIPPED,
            WriteBackOutcome::Written => Self::OUTCOME_WRITTEN,
        };
        self.best_outcome.fetch_max(rank, Ordering::AcqRel);
    }
}

impl Drop for InFlightSnapshot {
    fn drop(&mut self) {
        match self.best_outcome.load(Ordering::Acquire) {
            Self::OUTCOME_WRITTEN => self.throttle.record(WriteBackOutcome::Written),
            Self::OUTCOME_OUTDATED => self.throttle.record(WriteBackOutcome::Outdated),
            _ => {}
        }
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Cap on incremental page-aligned spans queued by [`Buffer::signal_modified`]
/// for `BufferSyncAction::sync_action`; exceeding this falls back to a full
/// `modified_ranges.get_ranges()` pass.
const MAX_PENDING_ARM_SPANS: usize = 256;

/// Number of inline page-aligned spans stored in [`PendingArmSpans`] before
/// spilling to a heap `Vec`.
const INLINE_PENDING_ARM_SPANS: usize = 4;

/// Consecutive retired early write-back snapshots with zero guest reads before
/// clearing `had_guest_readback` so write-only buffers stop consuming readback
/// copies and `Results` submit pacer tokens.
const READBACK_UNREAD_COOLDOWN: u32 = 64;

/// Minimum presented frames since the last guest read before cooldown.
///
/// Paired with [`READBACK_UNREAD_COOLDOWN`] consecutive unread snapshots before
/// clearing `had_guest_readback`, preventing engines with dozens of syncs per
/// frame from cooling down a buffer read every few frames.
const READBACK_UNREAD_COOLDOWN_FRAMES: u64 = 60;

/// Consecutive shared-page guest waits required before latching
/// `had_guest_shared_page_wait` on a buffer with results.
const SHARED_PAGE_WAIT_LIFT_THRESHOLD: u32 = 4;
/// Minimum elapsed frames since [`Buffer::last_gpu_write_frame`] before
/// `external_flush` lifts non-faulted pages on active non-readback buffers,
/// stopping frame-over-frame `lift <-> arm_reprot` TLB-shootdown ping-pong.
const GPU_WRITE_IDLE_FRAMES: u64 = 2;
/// Minimum total GPU-written bytes in a single sync pass to qualify a pure
/// GPU-only granular buffer immediately for arm-ahead on arm #1.
const ARM_AHEAD_IMMEDIATE_MIN_BYTES: u64 = 16 * 1024;
/// Enclosing alignment boundary (`1 MiB`) capping bounded backward arm-ahead
/// on descending GPU scratch writers so preceding allocations are never bled into.
const ARM_AHEAD_CHUNK_BYTES: u64 = 1024 * 1024;
/// Minimum incremental arm passes on a granular buffer before enabling
/// conservative clean-page arm-ahead for sequential GPU scratch/ring arenas.
const ARM_AHEAD_MIN_INCREMENTAL_ARMS: u32 = 2;
/// Minimum full arm passes on a granular buffer before enabling
/// conservative clean-page arm-ahead for sequential GPU scratch/ring arenas.
const ARM_AHEAD_MIN_FULL_ARMS: u32 = 2;
/// Monotonically decaying forward-only clean-page arm-ahead window steps:
/// `level 0 -> 1 MiB`, `1 -> 256 KiB`, `2 -> 64 KiB`, `3 -> 0` (permanently
/// disabled for this buffer once spurious arm-ahead faults decay it to `0`).
const ARM_AHEAD_LEVEL_BYTES: [u64; 4] = [256 * PAGE_SIZE, 64 * PAGE_SIZE, 16 * PAGE_SIZE, 0];
/// Default forward-only clean, non-volatile, unarmed tail bytes armed ahead of
/// an arm span (`1 MiB` = 256 pages).
const ARM_AHEAD_BYTES: u64 = ARM_AHEAD_LEVEL_BYTES[0];
/// Maximum clean-page arm-ahead window (`1 MiB`).
const ARM_AHEAD_MAX_BYTES: u64 = ARM_AHEAD_BYTES;
/// Stack capacity for extended incremental arm spans before spilling to `Vec`.
const ARM_AHEAD_STACK_CAP: usize = 16;

#[allow(clippy::large_enum_variant)]
enum ArmedSpans<'s> {
    Borrowed(&'s [(u64, u64)]),
    Stack([(u64, u64); ARM_AHEAD_STACK_CAP], usize),
    Heap(Vec<(u64, u64)>),
}

impl ArmedSpans<'_> {
    #[inline]
    fn as_slice(&self) -> &[(u64, u64)] {
        match self {
            Self::Borrowed(s) => s,
            Self::Stack(buf, len) => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

enum PendingArmStorage {
    Inline {
        spans: [(u64, u64); INLINE_PENDING_ARM_SPANS],
        len: u8,
    },
    Heap(Vec<(u64, u64)>),
}

impl Default for PendingArmStorage {
    fn default() -> Self {
        Self::Inline {
            spans: [(0, 0); INLINE_PENDING_ARM_SPANS],
            len: 0,
        }
    }
}

/// Incremental GPU-modified spans awaiting arming and guarded sync on the next
/// `BufferSyncAction::sync_action`.
#[derive(Default)]
struct PendingArmSpans {
    storage: PendingArmStorage,
    overflowed: bool,
}

impl PendingArmSpans {
    #[cfg(test)]
    #[inline]
    fn as_slice(&self) -> &[(u64, u64)] {
        match &self.storage {
            PendingArmStorage::Inline { spans, len } => &spans[..usize::from(*len)],
            PendingArmStorage::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn push(&mut self, address: u64, size: u64, buf_start: u64, buf_end: u64) {
        if self.overflowed || size == 0 {
            return;
        }
        let p_lo = (address & !PAGE_MASK).max(buf_start);
        let p_hi =
            (address.saturating_add(size).saturating_add(PAGE_MASK) & !PAGE_MASK).min(buf_end);
        if p_lo >= p_hi {
            return;
        }
        let mut lo = p_lo;
        let mut hi = p_hi;
        match &mut self.storage {
            PendingArmStorage::Inline { spans, len } => {
                let mut n = usize::from(*len);
                let mut merge_idx: Option<usize> = None;
                let mut i = 0;
                while i < n {
                    let (s_addr, s_size) = spans[i];
                    let s_end = s_addr.saturating_add(s_size);
                    if lo <= s_end && hi >= s_addr {
                        lo = lo.min(s_addr);
                        hi = hi.max(s_end);
                        if let Some(keep) = merge_idx {
                            n -= 1;
                            spans[i] = spans[n];
                            spans[keep] = (lo, hi - lo);
                            continue;
                        }
                        spans[i] = (lo, hi - lo);
                        merge_idx = Some(i);
                    }
                    i += 1;
                }
                *len = n as u8;
                if merge_idx.is_some() {
                    return;
                }
                if n < INLINE_PENDING_ARM_SPANS {
                    spans[n] = (lo, hi - lo);
                    *len = (n + 1) as u8;
                    return;
                }
                let mut vec = Vec::with_capacity(INLINE_PENDING_ARM_SPANS * 2);
                vec.extend_from_slice(&spans[..n]);
                vec.push((lo, hi - lo));
                self.storage = PendingArmStorage::Heap(vec);
            }
            PendingArmStorage::Heap(spans) => {
                let mut merge_idx: Option<usize> = None;
                let mut i = 0;
                while i < spans.len() {
                    let (s_addr, s_size) = spans[i];
                    let s_end = s_addr.saturating_add(s_size);
                    if lo <= s_end && hi >= s_addr {
                        lo = lo.min(s_addr);
                        hi = hi.max(s_end);
                        if let Some(keep) = merge_idx {
                            spans.swap_remove(i);
                            spans[keep] = (lo, hi - lo);
                            continue;
                        }
                        spans[i] = (lo, hi - lo);
                        merge_idx = Some(i);
                    }
                    i += 1;
                }
                if merge_idx.is_some() {
                    return;
                }
                if spans.len() >= MAX_PENDING_ARM_SPANS {
                    spans.clear();
                    self.overflowed = true;
                    return;
                }
                spans.push((lo, hi - lo));
            }
        }
    }

    /// Take queued spans into [`SyncSpans`] with zero heap allocation when inline.
    #[inline]
    fn take(&mut self) -> (SyncSpans, bool) {
        let overflowed = self.overflowed;
        self.overflowed = false;
        let spans = match &mut self.storage {
            PendingArmStorage::Inline { spans, len } => {
                let n = usize::from(*len);
                *len = 0;
                if n == 0 {
                    SyncSpans::Empty
                } else {
                    let mut out = [(0u64, 0u64); 8];
                    out[..n].copy_from_slice(&spans[..n]);
                    SyncSpans::Inline { spans: out, len: n }
                }
            }
            PendingArmStorage::Heap(v) => {
                let taken = std::mem::take(v);
                self.storage = PendingArmStorage::default();
                if taken.is_empty() {
                    SyncSpans::Empty
                } else {
                    SyncSpans::Heap(taken)
                }
            }
        };
        (spans, overflowed)
    }

    #[inline]
    fn clear(&mut self) {
        self.storage = PendingArmStorage::default();
        self.overflowed = false;
    }
}

/// [`SubPageHandler`] bridging a weak [`Buffer`] reference to its tracking handles.
struct BufferSubPageHandler(Weak<Buffer>);

impl SubPageHandler for BufferSubPageHandler {
    fn probe(&self, address: u64, size: u64, is_write: bool) -> SubPageDecision {
        let Some(buf) = self.0.upgrade() else {
            return SubPageDecision::MustFlush;
        };
        if buf.buffer_inherited.load(Ordering::Acquire) {
            return SubPageDecision::MustFlush;
        }
        buf.subpage_probe(address, size, is_write)
    }

    fn probe_unarmed_write(&self, address: u64, size: u64) -> SubPageDecision {
        let Some(buf) = self.0.upgrade() else {
            return SubPageDecision::MustFlush;
        };
        if buf.buffer_inherited.load(Ordering::Acquire) {
            return SubPageDecision::MustFlush;
        }
        buf.subpage_probe_unarmed_write(address, size)
    }

    fn try_clear_before_write(&self, address: u64, size: u64) -> bool {
        let Some(buf) = self.0.upgrade() else {
            return false;
        };
        if buf.buffer_inherited.load(Ordering::Acquire) {
            return false;
        }
        buf.subpage_try_clear_before_write(address, size)
    }

    fn drain_hit_read_unlocked(&self, address: u64, size: u64) -> bool {
        let Some(buf) = self.0.upgrade() else {
            return false;
        };
        if buf.buffer_inherited.load(Ordering::Acquire) {
            return false;
        }
        buf.subpage_drain_hit_read_unlocked(address, size)
    }

    fn mark_after_write(&self, address: u64, size: u64) -> bool {
        let Some(buf) = self.0.upgrade() else {
            return false;
        };
        if buf.buffer_inherited.load(Ordering::Acquire) {
            return false;
        }
        buf.subpage_mark_after_write(address, size)
    }
}

/// [`SyncActionHandler`] bridging a weak [`Buffer`] reference to [`GpuContext`].
///
/// Recycled onto [`Buffer::recycled_sync_action`] after each host sync so
/// repeated registrations perform zero heap allocations and zero `Weak` refcount
/// churn, and caches the upgraded `Arc<Buffer>` from `sync_pre_action` through
/// `prefers_strict_sync` and `take_buffer_for_batch` (1 upgrade instead of 3).
struct BufferSyncAction {
    weak: Weak<Buffer>,
    cached: Option<Arc<Buffer>>,
}

impl BufferSyncAction {
    const fn new(weak: Weak<Buffer>) -> Self {
        Self { weak, cached: None }
    }
}

impl crate::synchronization::SyncActionHandler for BufferSyncAction {
    fn sync_pre_action(&mut self, syncpoint: bool) -> bool {
        let Some(buf) = self.cached.take().or_else(|| self.weak.upgrade()) else {
            return true;
        };
        if buf.buffer_inherited.load(Ordering::Acquire) {
            return true;
        }
        if buf.reference_count.load(Ordering::Acquire) == 0 {
            self.cached = Some(buf);
            return false;
        }
        if buf.backing_state.read().should_change_backing() || buf.should_move_to_host() {
            buf.change_backing();
        }
        // Has to be recorded ahead of the sync, which may submit right away: a copy
        // that only follows with the next submission arrives after the CPU asked.
        buf.snapshot_for_readback(syncpoint);
        // Retain the upgraded `Arc<Buffer>` for `prefers_strict_sync` and
        // `take_buffer_for_batch` so the rest of this host sync does zero
        // extra `Weak::upgrade` / `Arc::drop` atomics.
        self.cached = Some(buf);
        // Return `false` so `GpuContext::create_host_sync_if_needed` retains
        // this handler for `sync_action` after `create_sync` (mirrors C#
        // `Buffer.SyncPreAction`).
        false
    }

    fn prefers_strict_sync(&self) -> bool {
        let sync_num = if let Some(buf) = self.cached.as_deref() {
            buf.context.sync_number()
        } else if let Some(buf) = self.weak.upgrade() {
            buf.context.sync_number()
        } else {
            return false;
        };
        // Results read before their submission are still flushed on demand by
        // `VulkanDevice::wait_sync`.
        READBACK_SUBMIT_PACER.should_submit(
            sync_num,
            ryujinx_common::performance_counter::PerformanceCounter::elapsed_nanoseconds,
        )
    }

    fn sync_action(&mut self, _syncpoint: bool) -> bool {
        if let Some(buf) = self.cached.take().or_else(|| self.weak.upgrade()) {
            Buffer::run_sync_actions_batched(std::slice::from_ref(&buf));
        }
        true
    }

    fn take_buffer_for_batch(&mut self) -> Option<Arc<Buffer>> {
        self.cached.take().or_else(|| self.weak.upgrade())
    }
}

/// Span storage with an 8-element inline fast path for host-sync post-actions.
enum SyncSpans {
    Empty,
    Inline { spans: [(u64, u64); 8], len: usize },
    Heap(Vec<(u64, u64)>),
}

impl SyncSpans {
    #[inline]
    fn as_slice(&self) -> &[(u64, u64)] {
        match self {
            Self::Empty => &[],
            Self::Inline { spans, len } => &spans[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Inline { len, .. } => *len,
            Self::Heap(v) => v.len(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn push(&mut self, span: (u64, u64)) {
        match self {
            Self::Empty => {
                let mut spans = [(0u64, 0u64); 8];
                spans[0] = span;
                *self = Self::Inline { spans, len: 1 };
            }
            Self::Inline { spans, len } => {
                if *len < 8 {
                    spans[*len] = span;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(16);
                    v.extend_from_slice(&spans[..*len]);
                    v.push(span);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(span),
        }
    }

    /// Rounds `(addr, size)` to 4 KiB page boundaries clamped to
    /// `[buf_start, buf_end)` and merges with the trailing span when
    /// overlapping or adjacent.
    fn push_page_coalesced(&mut self, addr: u64, size: u64, buf_start: u64, buf_end: u64) {
        if size == 0 {
            return;
        }
        let p_lo = (addr & !PAGE_MASK).max(buf_start);
        let p_hi = (addr.saturating_add(size).saturating_add(PAGE_MASK) & !PAGE_MASK).min(buf_end);
        if p_lo >= p_hi {
            return;
        }
        let last_opt = match self {
            Self::Empty => None,
            Self::Inline { spans, len } => (*len > 0).then(|| &mut spans[*len - 1]),
            Self::Heap(v) => v.last_mut(),
        };
        if let Some(last) = last_opt {
            let last_end = last.0.saturating_add(last.1);
            if p_lo <= last_end && p_hi >= last.0 {
                let lo = last.0.min(p_lo);
                let hi = last_end.max(p_hi);
                *last = (lo, hi - lo);
                return;
            }
        }
        self.push((p_lo, p_hi - p_lo));
    }

    /// Sorts spans by start address and coalesces overlapping or adjacent spans.
    fn sort_and_dedup(&mut self) {
        let slice: &mut [(u64, u64)] = match self {
            Self::Empty => return,
            Self::Inline { spans, len } => {
                if *len <= 1 {
                    return;
                }
                &mut spans[..*len]
            }
            Self::Heap(v) => {
                if v.len() <= 1 {
                    return;
                }
                v.as_mut_slice()
            }
        };
        slice.sort_unstable_by_key(|&(a, _)| a);
        let mut write = 0usize;
        for read in 1..slice.len() {
            let (cur_a, cur_s) = slice[write];
            let (next_a, next_s) = slice[read];
            let cur_end = cur_a.saturating_add(cur_s);
            if next_a <= cur_end {
                let next_end = next_a.saturating_add(next_s).max(cur_end);
                slice[write] = (cur_a, next_end - cur_a);
            } else {
                write += 1;
                slice[write] = (next_a, next_s);
            }
        }
        let new_len = write + 1;
        match self {
            Self::Empty => {}
            Self::Inline { len, .. } => *len = new_len,
            Self::Heap(v) => v.truncate(new_len),
        }
    }
}

/// Arming strategy determined for one [`Buffer`] in [`Buffer::run_sync_actions_batched`].
enum SyncArmPlan {
    /// Already armed with no new spans to arm; only dirty pages on `spans` need syncing.
    None { spans: SyncSpans },
    /// Incrementally arm `spans` on top of an intact prior armed region.
    Incremental {
        spans: SyncSpans,
        prev_bbox_start: u64,
        prev_bbox_end: u64,
        /// When `Some(fg)`, `1..=4` isolated CPU-fault disarms were folded from
        /// `MultiRegionHandle`'s 4-entry fault ring; advances `armed_disarm_gen`
        /// to `fg` without a full modified-span walk.
        new_fault_disarm_gen: Option<u64>,
    },
    /// Full arm walk over all currently GPU-modified `spans`.
    Full { spans: SyncSpans },
}

/// Per-buffer state carried across the prepare, batched-reprotect, and upload
/// phases of [`Buffer::run_sync_actions_batched`].
///
/// Indexes `buffers` by `buf_idx` instead of borrowing `&Buffer` so the vector
/// can be recycled across host syncs via thread-local storage with zero `unsafe`.
struct PreparedSyncAction {
    buf_idx: usize,
    arm: SyncArmPlan,
    dirty_spans: SyncSpans,
    dirty_runs: Vec<ModifiedRun>,
    fdg: u64,
    gfdg: u64,
    bump_armed_sync: bool,
}

thread_local! {
    /// Recycled scratch vector for [`Buffer::run_sync_actions_batched`].
    static PREPARED_SYNC_SCRATCH: std::cell::Cell<Vec<PreparedSyncAction>> =
        const { std::cell::Cell::new(Vec::new()) };
    /// Recycled `ReprotectBatch` update buffer for [`Buffer::run_sync_actions_batched`].
    static REPROTECT_BATCH_SCRATCH: std::cell::Cell<Vec<ReprotectUpdate>> =
        const { std::cell::Cell::new(Vec::new()) };
    /// Recycled `runs` scratch buffer for [`Buffer::synchronize_ranges_batched`]
    /// and [`Buffer::synchronize_bda_written_ranges`].
    static SYNC_BATCH_RUNS_SCRATCH: std::cell::Cell<Vec<(usize, ModifiedRun)>> =
        const { std::cell::Cell::new(Vec::new()) };
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Size threshold above which granular (multi-region) tracking is used.
const GRANULAR_BUFFER_THRESHOLD: u64 = 4096;

/// Smallest buffer a backend may place out of the CPU's reach (the Vulkan
/// backend's `MIN_VRAM_BUFFER_SIZE`).
const MIN_DEVICE_BACKED_SIZE: u64 = 64 * 1024;

/// Most GPU-written bytes that are copied to guest memory ahead of the CPU asking
/// for them: per sync for a whole buffer, and per binding for the part it covers.
///
/// Matches the Vulkan backend's 4 MiB maximum readback snapshot size (`READBACK_MAX_SNAPSHOT_BYTES`)
/// so multi-MiB readback buffers promote to host-backed cached memory and snapshot early without stalling.
const MAX_EARLY_WRITE_BACK_SIZE: u64 = 4 * 1024 * 1024;

/// Longest time a retired snapshot waits for the GPU thread to protect the pages it
/// goes to. That closely follows creating the sync, only behind the other buffers
/// written before it, so it is about to happen. Those may take a protection change each,
/// though, and giving up too early leaves the guest to wait for data that was there
/// already. All snapshots retire on one thread, so the ones behind it wait just as long.
const MAX_ARM_WAIT: std::time::Duration = std::time::Duration::from_micros(1500);

/// Dirty pages following a synchronized range that are uploaded along with it.
///
/// Uniform and vertex data is streamed through ring buffers page after page but
/// bound in small pieces; batching turns one reprotect and one upload per page
/// into one of each per run.
const SYNC_READ_AHEAD_PAGES: usize = 15;

/// Largest write-tracked upload that is checked for unchanged pages.
const MAX_HASHED_UPLOAD_SIZE: u64 = 16 * PAGE_SIZE;

/// Summary of tracked dirty/volatile state for a byte range in a granular buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeDirtyClass {
    /// No dirty or volatile pages intersect the range.
    Clean,
    /// Only volatile pages are dirty in the range; `all_volatile` is true when every covered page is volatile.
    VolatileOnly {
        /// Whether every covered page in the range is marked volatile.
        all_volatile: bool,
    },
    /// At least one non-volatile page is dirty in the range.
    NonVolatileDirty,
}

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
/// Texel buffer binding kind bit. Unlike the others, it stands for host views of the
/// buffer that stay around in between draws.
pub const BOUND_KIND_TBO: u8 = 1 << 5;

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

/// Advance [`global_force_dirty_gen`] after the DMA engine wrote to guest memory.
///
/// Its copies between buffers write to both the host buffer and guest memory, which leaves
/// nothing dirty, and do not advance the sequence number either. What was derived from the
/// guest memory, like the handles in a constant buffer, is outdated nevertheless.
pub(crate) fn note_dma_write() {
    GLOBAL_FORCE_DIRTY_GEN.fetch_add(1, Ordering::Release);
    GLOBAL_FDG_TBO.fetch_add(1, Ordering::Release);
}

static GLOBAL_FDG_IB: AtomicU64 = AtomicU64::new(1);
static GLOBAL_FDG_VB: AtomicU64 = AtomicU64::new(1);
static GLOBAL_FDG_SSBO: AtomicU64 = AtomicU64::new(1);
static GLOBAL_FDG_UBO: AtomicU64 = AtomicU64::new(1);
static GLOBAL_FDG_TF: AtomicU64 = AtomicU64::new(1);
static GLOBAL_FDG_TBO: AtomicU64 = AtomicU64::new(1);

/// Current global force-dirty generation for texel buffer (`BOUND_KIND_TBO`)
/// and uncategorized (`kinds == 0`) buffers.
#[inline]
#[must_use]
pub fn global_fdg_tbo() -> u64 {
    GLOBAL_FDG_TBO.load(Ordering::Acquire)
}

/// Monotonic per-[`Buffer`] unique identifier (`>= 1`) for lock-free dirty
/// bloom filtering in `BufferManager`.
static NEXT_BUFFER_UID: AtomicU64 = AtomicU64::new(1);

/// Capacity of the lock-free UBO dirty range ring buffer.
const UBO_DIRTY_RING_LEN: usize = 64;

/// Monotonic sequence counter paired with `GLOBAL_FDG_UBO` (starts at `1` so
/// writer sequence `s` corresponds to `GLOBAL_FDG_UBO` advancing `s -> s + 1`).
static UBO_DIRTY_RING_WRITE_SEQ: AtomicU64 = AtomicU64::new(1);
/// Per-slot sequence tags (`seq + 1` once written) for seqlock verification.
static UBO_DIRTY_RING_TAG: [AtomicU64; UBO_DIRTY_RING_LEN] =
    [const { AtomicU64::new(0) }; UBO_DIRTY_RING_LEN];
/// Per-slot `Buffer::uid` values written before bumping `GLOBAL_FDG_UBO`.
static UBO_DIRTY_RING_UID: [AtomicU64; UBO_DIRTY_RING_LEN] =
    [const { AtomicU64::new(0) }; UBO_DIRTY_RING_LEN];
/// Per-slot inclusive physical start address written before bumping `GLOBAL_FDG_UBO`.
static UBO_DIRTY_RING_PA_START: [AtomicU64; UBO_DIRTY_RING_LEN] =
    [const { AtomicU64::new(0) }; UBO_DIRTY_RING_LEN];
/// Per-slot exclusive physical end address written before bumping `GLOBAL_FDG_UBO`.
static UBO_DIRTY_RING_PA_END: [AtomicU64; UBO_DIRTY_RING_LEN] =
    [const { AtomicU64::new(0) }; UBO_DIRTY_RING_LEN];

/// Records `(uid, pa_start, pa_end)` in the UBO dirty ring immediately before
/// incrementing `GLOBAL_FDG_UBO`.
#[inline]
fn record_ubo_dirty_range(uid: u64, pa_start: u64, pa_end: u64) {
    let seq = UBO_DIRTY_RING_WRITE_SEQ.fetch_add(1, Ordering::AcqRel);
    let slot = (seq as usize) & (UBO_DIRTY_RING_LEN - 1);
    // Invalidate tag before writing payload, then publish `seq + 1` with Release
    // so concurrent readers never observe a torn `(tag, uid, pa_start, pa_end)` tuple.
    UBO_DIRTY_RING_TAG[slot].store(0, Ordering::Release);
    UBO_DIRTY_RING_UID[slot].store(uid, Ordering::Relaxed);
    UBO_DIRTY_RING_PA_START[slot].store(pa_start, Ordering::Relaxed);
    UBO_DIRTY_RING_PA_END[slot].store(pa_end, Ordering::Relaxed);
    UBO_DIRTY_RING_TAG[slot].store(seq.wrapping_add(1), Ordering::Release);
}

/// Computes the 64-bit bloom mask (`1u64 << (uid & 63)`) of all `Buffer::uid`s
/// that bumped `GLOBAL_FDG_UBO` in `[since_fdg, cur_fdg)`.
///
/// Returns `Some(0)` when `cur_fdg == since_fdg`, `Some(mask)` when `<= 64`
/// clean entries exist in the ring with matching seqlock tags and no in-flight
/// concurrent writer, or `None` to fall back to per-slot checks.
#[inline]
#[must_use]
pub(crate) fn ubo_dirty_uid_bloom_since(since_fdg: u64, cur_fdg: u64) -> Option<u64> {
    if cur_fdg == since_fdg {
        return Some(0);
    }
    let delta = cur_fdg.checked_sub(since_fdg)?;
    if delta > UBO_DIRTY_RING_LEN as u64 {
        return None;
    }
    // If another writer already claimed a write sequence but has not yet
    // bumped `GLOBAL_FDG_UBO`, fall back conservatively.
    if UBO_DIRTY_RING_WRITE_SEQ.load(Ordering::Acquire) != cur_fdg {
        return None;
    }
    let mut bloom = 0u64;
    let mut seq = since_fdg;
    while seq < cur_fdg {
        let slot = (seq as usize) & (UBO_DIRTY_RING_LEN - 1);
        let expected_tag = seq.wrapping_add(1);
        if UBO_DIRTY_RING_TAG[slot].load(Ordering::Acquire) != expected_tag {
            return None;
        }
        let uid = UBO_DIRTY_RING_UID[slot].load(Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Acquire);
        if UBO_DIRTY_RING_TAG[slot].load(Ordering::Acquire) != expected_tag {
            return None;
        }
        bloom |= 1u64 << (uid & 63);
        seq += 1;
    }
    Some(bloom)
}

/// Checks whether any `GLOBAL_FDG_UBO` bump in `(since_gen, cur_gen]` recorded
/// in the lock-free 64-entry UBO dirty ring matched `uid` with a dirty range
/// overlapping `[pa_start, pa_end)`.
///
/// Returns:
/// - `Some(false)` when the ring covers `(since_gen, cur_gen]` with valid
///   seqlock tags and NO entry matches `uid` with an overlapping `[pa_start, pa_end)`.
/// - `Some(true)` when a verified entry matches `uid` and overlaps `[pa_start, pa_end)`.
/// - `None` when `cur_gen < since_gen`, `cur_gen - since_gen > UBO_DIRTY_RING_LEN`,
///   another writer is in flight, or any slot's seqlock tag could not be verified.
#[inline]
#[must_use]
pub fn ubo_dirty_ring_overlaps_range(
    since_gen: u64,
    cur_gen: u64,
    uid: u64,
    pa_start: u64,
    pa_end: u64,
) -> Option<bool> {
    if cur_gen == since_gen {
        return Some(false);
    }
    let delta = cur_gen.checked_sub(since_gen)?;
    if delta > UBO_DIRTY_RING_LEN as u64 {
        return None;
    }
    if UBO_DIRTY_RING_WRITE_SEQ.load(Ordering::Acquire) != cur_gen {
        return None;
    }
    if pa_start >= pa_end {
        return Some(false);
    }
    let mut seq = since_gen;
    while seq < cur_gen {
        let slot = (seq as usize) & (UBO_DIRTY_RING_LEN - 1);
        let expected_tag = seq.wrapping_add(1);
        if UBO_DIRTY_RING_TAG[slot].load(Ordering::Acquire) != expected_tag {
            return None;
        }
        let entry_uid = UBO_DIRTY_RING_UID[slot].load(Ordering::Relaxed);
        let entry_start = UBO_DIRTY_RING_PA_START[slot].load(Ordering::Relaxed);
        let entry_end = UBO_DIRTY_RING_PA_END[slot].load(Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Acquire);
        if UBO_DIRTY_RING_TAG[slot].load(Ordering::Acquire) != expected_tag {
            return None;
        }
        if entry_uid == uid
            && entry_start < entry_end
            && entry_start < pa_end
            && pa_start < entry_end
        {
            return Some(true);
        }
        seq += 1;
    }
    Some(false)
}

/// Snapshot of the global buffer force-dirty generation counter.
#[inline]
#[must_use]
pub fn global_buffer_force_dirty_gen() -> u64 {
    GLOBAL_FORCE_DIRTY_GEN.load(Ordering::Acquire)
}

/// Monotonic generation bumped whenever any buffer transitions to GPU-divergent
/// (notifying [`BdaOverlayQueue`] watchers), so read-only BDA sync skip checks
/// observe every overlay-queue push in O(1).
static GLOBAL_GPU_DIVERGENCE_GEN: AtomicU64 = AtomicU64::new(0);

/// Current global GPU-divergence generation counter.
#[inline]
#[must_use]
pub(crate) fn global_gpu_divergence_gen() -> u64 {
    GLOBAL_GPU_DIVERGENCE_GEN.load(Ordering::Acquire)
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

/// Snapshot of the global force-dirty generation for a single `BOUND_KIND_*`
/// binding kind (falling back to [`global_buffer_force_dirty_gen`] for unknown
/// or combined kinds).
#[inline]
#[must_use]
pub fn global_buffer_fdg_for_kind(bound_kind: u8) -> u64 {
    match bound_kind {
        BOUND_KIND_IB => GLOBAL_FDG_IB.load(Ordering::Acquire),
        BOUND_KIND_VB => GLOBAL_FDG_VB.load(Ordering::Acquire),
        BOUND_KIND_SSBO => GLOBAL_FDG_SSBO.load(Ordering::Acquire),
        BOUND_KIND_UBO => GLOBAL_FDG_UBO.load(Ordering::Acquire),
        BOUND_KIND_TF => GLOBAL_FDG_TF.load(Ordering::Acquire),
        BOUND_KIND_TBO => GLOBAL_FDG_TBO.load(Ordering::Acquire),
        _ => GLOBAL_FORCE_DIRTY_GEN.load(Ordering::Acquire),
    }
}

// ---------------------------------------------------------------------------
// Buffer
// ---------------------------------------------------------------------------

/// Length and 128-bit content hash of an uploaded page.
type PageHash = (u32, u64, u64);

/// Stands for a page without a hash. No page has a length of 0.
const NO_PAGE_HASH: PageHash = (0, 0, 0);

/// Checks in a row that have to find a volatile page unchanged before it is
/// write-tracked again.
const DEMOTE_AFTER_UNCHANGED_CHECKS: u8 = 6;

/// Different frames that those checks have to be made in at least (non-BDA
/// buffers only; BDA buffers use [`BDA_DEMOTE_AFTER_UNCHANGED_FRAMES`]).
///
/// Streaming non-BDA UBO/VB/IB/SSBO rings often sit quiet for 30–240 frames
/// between bursts; keeping them volatile for `300` frames avoids thrashing
/// `mprotect` syscalls without affecting BDA search scans.
const DEMOTE_AFTER_UNCHANGED_FRAMES: u16 = 300;

/// Frames that a page has to go unwritten for after it was write-tracked again to make
/// up for the faults and reprotects until it is volatile once more.
const DEMOTION_PAYS_OFF_AFTER_FRAMES: u32 = 240;

/// Times that [`DEMOTE_AFTER_UNCHANGED_FRAMES`] is doubled at most, for a page that is
/// written again too soon every time.
const MAX_HASTY_DEMOTIONS: u8 = 2;

/// [`DEMOTE_AFTER_UNCHANGED_FRAMES`] for BDA-exposed buffers.
///
/// Every search compares all of their volatile pages, whether or not anything is going to
/// read those. Still, this has to be more than the frames between two writes to a slot of
/// a triple or quad-buffered ring buffer, which would fault for each of them otherwise.
const BDA_DEMOTE_AFTER_UNCHANGED_FRAMES: u8 = 8;

/// [`DEMOTION_PAYS_OFF_AFTER_FRAMES`] for BDA-exposed buffers.
const BDA_DEMOTION_PAYS_OFF_AFTER_FRAMES: u32 = 6;

/// [`MAX_HASTY_DEMOTIONS`] for BDA-exposed buffers.
const BDA_MAX_HASTY_DEMOTIONS: u8 = 1;

/// Checks in a row that have to find a volatile page of a BDA-exposed buffer unchanged
/// before it is write-tracked again after just [`BDA_DEMOTE_AFTER_FEW_UNCHANGED_FRAMES`],
/// however often that turned out to be too soon.
const BDA_DEMOTE_AFTER_MANY_UNCHANGED_CHECKS: u8 = 16;

/// Different frames that those checks have to be made in at least. Enough for the slots of
/// a quad-buffered ring buffer as well.
const BDA_DEMOTE_AFTER_FEW_UNCHANGED_FRAMES: u8 = 6;

/// Pages from which on a BDA-exposed buffer counts as large, exclusive. Its pages take
/// [`LARGE_BDA_VOLATILE_THRESHOLD`] writes to become volatile.
const LARGE_BDA_BUFFER_PAGES: usize = 64;

/// Writes that closely follow each other until a page of a large BDA-exposed buffer
/// becomes volatile.
///
/// Such buffers tend to hold the geometry of whole scenes. Streaming in a part of one
/// touches its pages a few times, but never again after that. As volatile pages, all of
/// them would have to be compared in every search.
const LARGE_BDA_VOLATILE_THRESHOLD: u8 = 6;

/// Writes in a row that have to change a page that is kept write-tracked before it
/// may become volatile again.
const UNPIN_AFTER_CHANGED_WRITES: u8 = 8;

/// Pages of all BDA-exposed buffers that are kept write-tracked at most.
///
/// Each may cost a fault and a reprotect per frame, some 10 to 20 us in total.
const MAX_PINNED_PAGES: u32 = 64;

/// What the checks of a page have found so far.
#[derive(Clone, Copy, Default)]
struct PageHistory {
    /// Checks in a row that found the page unchanged while it was volatile.
    unchanged_checks: u8,
    /// Different frames that those were made in.
    unchanged_frames: u16,
    /// Frame of the last check, whatever it found, truncated.
    last_checked_frame: Option<u32>,
    /// Whether the page is kept write-tracked, see [`PageFindings::rewritten`].
    pinned: bool,
    /// Writes in a row that changed the page while it was `pinned`.
    changed_writes: u8,
    /// Frame that the page was write-tracked again in, truncated, until it is written.
    demoted_frame: Option<u32>,
    /// Times in a row that this did not pay off.
    hasty_demotions: u8,
}

impl PageHistory {
    /// Forget the unchanged checks, but not in which frame the last one was.
    fn start_over(&mut self) {
        self.unchanged_checks = 0;
        self.unchanged_frames = 0;
    }

    /// Note that the guest wrote to the page, as found in `frame`. Returns whether it
    /// should not have been write-tracked again before. `is_exposed` tells whether that is
    /// a page of a BDA-exposed buffer, here and below.
    ///
    /// What a page did for some frames says little about one that is written in bursts,
    /// such as while something is on screen. Without learning from that, it would take
    /// the way back to being volatile over and over again.
    fn note_write(&mut self, frame: u32, is_exposed: bool) -> bool {
        let Some(demoted) = self.demoted_frame.take() else {
            return false;
        };
        let (pays_off_after, max_hasty_demotions) = if is_exposed {
            (BDA_DEMOTION_PAYS_OFF_AFTER_FRAMES, BDA_MAX_HASTY_DEMOTIONS)
        } else {
            (DEMOTION_PAYS_OFF_AFTER_FRAMES, MAX_HASTY_DEMOTIONS)
        };
        let is_hasty = frame.wrapping_sub(demoted) < pays_off_after;
        self.hasty_demotions = if is_hasty {
            max_hasty_demotions.min(self.hasty_demotions + 1)
        } else {
            0
        };
        is_hasty
    }

    /// Unchanged frames that it takes to be write-tracked again.
    fn frames_to_settle(&self, is_exposed: bool) -> u16 {
        if is_exposed {
            // There may have been more of them before it was exposed.
            u16::from(BDA_DEMOTE_AFTER_UNCHANGED_FRAMES)
                << self.hasty_demotions.min(BDA_MAX_HASTY_DEMOTIONS)
        } else {
            DEMOTE_AFTER_UNCHANGED_FRAMES << self.hasty_demotions
        }
    }

    /// Whether the page was found unchanged for long enough to be write-tracked again.
    fn is_settled(&self, is_exposed: bool) -> bool {
        (self.unchanged_checks >= DEMOTE_AFTER_UNCHANGED_CHECKS
            && self.unchanged_frames >= self.frames_to_settle(is_exposed))
            || (is_exposed
                && self.unchanged_checks >= BDA_DEMOTE_AFTER_MANY_UNCHANGED_CHECKS
                && self.unchanged_frames >= u16::from(BDA_DEMOTE_AFTER_FEW_UNCHANGED_FRAMES))
    }
}

/// Cached per-page 128-bit content hashes, mainly of volatile pages.
///
/// The vectors are indexed by page within the buffer, and empty until the first
/// hash is stored.
#[derive(Default)]
struct VolatilePageHashes {
    /// What was last uploaded of each page.
    hashes: Vec<PageHash>,
    /// BDA write epoch as of that upload. Once it has advanced, a shader may have
    /// replaced what was uploaded.
    bda_epochs: Vec<u64>,
    /// Kept when the hashes are removed, other than the unchanged checks.
    history: Vec<PageHistory>,
    /// Number of `hashes` other than [`NO_PAGE_HASH`].
    stored: usize,
    /// Goes up for each volatile page that was found to have changed, and down for each
    /// that was not, from 0 to [`Self::MAX_CHANGE_SCORE`].
    change_score: u8,
}

impl VolatilePageHashes {
    /// Small enough for a few pages to tell that the guest does something else now.
    const MAX_CHANGE_SCORE: u8 = 15;

    /// Whether a large majority of recently checked volatile pages changed
    /// (`>= 75%`), justifying speculative parallel copy-and-hash instead of
    /// read-only pre-hashing.
    const fn are_changes_likely(&self) -> bool {
        self.change_score >= (3 * Self::MAX_CHANGE_SCORE) / 4
    }

    /// Take a volatile page into account that was compared with its last upload.
    fn note_volatile_check(&mut self, changed: bool) {
        self.change_score = if changed {
            Self::MAX_CHANGE_SCORE.min(self.change_score + 1)
        } else {
            self.change_score.saturating_sub(1)
        };
    }

    /// Store the hash of page `index` of a buffer of `page_count` pages, which was
    /// uploaded in `bda_epoch`.
    fn store(&mut self, index: usize, hash: PageHash, bda_epoch: u64, page_count: usize) {
        if self.hashes.len() < page_count {
            self.hashes.resize(page_count, NO_PAGE_HASH);
            self.bda_epochs.resize(page_count, 0);
            self.history.resize(page_count, PageHistory::default());
        }
        let entry = &mut self.hashes[index];
        if *entry == NO_PAGE_HASH {
            self.stored += 1;
        }
        *entry = hash;
        self.bda_epochs[index] = bda_epoch;
    }

    /// Whether any of the pages `first..=last` has a hash.
    fn has_any(&self, first: usize, last: usize) -> bool {
        let end = self.hashes.len().min(last + 1);
        self.hashes
            .get(first..end)
            .is_some_and(|hashes| hashes.iter().any(|&hash| hash != NO_PAGE_HASH))
    }

    /// Count a check of the volatile page `index`, which has a hash, in `frame`.
    /// Returns `true` if it has been unchanged for long enough to be write-tracked
    /// again.
    ///
    /// Only the first check in a frame can add to the number of frames, but any can
    /// make the page start over.
    fn count_check(&mut self, index: usize, unchanged: bool, frame: u32, is_exposed: bool) -> bool {
        let page = &mut self.history[index];
        let is_first_in_frame = page.last_checked_frame.replace(frame) != Some(frame);
        if !unchanged {
            page.start_over();
            page.note_write(frame, is_exposed);
            return false;
        }
        page.unchanged_checks = page.unchanged_checks.saturating_add(1);
        page.unchanged_frames = page
            .unchanged_frames
            .saturating_add(u16::from(is_first_in_frame));
        if !page.is_settled(is_exposed) {
            return false;
        }
        // If the page has to stay volatile for now, try again after as many.
        page.start_over();
        true
    }

    /// Count a write to the write-tracked page `index`, which has a hash, that was
    /// found in `frame`. Returns `true` if the page is pinned, but has kept changing
    /// for long enough not to be.
    fn count_write(&mut self, index: usize, changed: bool, frame: u32) -> bool {
        let page = &mut self.history[index];
        page.last_checked_frame = Some(frame);
        page.start_over();
        if !page.pinned || !changed {
            page.changed_writes = 0;
            return false;
        }
        page.changed_writes = page.changed_writes.saturating_add(1);
        page.changed_writes >= UNPIN_AFTER_CHANGED_WRITES
    }

    /// Forget the hashes of the pages `first..=last`.
    fn remove(&mut self, first: usize, last: usize) {
        let end = self.hashes.len().min(last + 1);
        if let Some(entries) = self.hashes.get_mut(first..end) {
            for entry in entries {
                if *entry != NO_PAGE_HASH {
                    *entry = NO_PAGE_HASH;
                    self.stored -= 1;
                }
            }
            for page in &mut self.history[first..end] {
                page.start_over();
            }
        }
    }

    /// Forget all hashes.
    fn clear(&mut self) {
        self.hashes.fill(NO_PAGE_HASH);
        for page in &mut self.history {
            page.start_over();
        }
        self.stored = 0;
    }
}

/// Indices of pages whose write tracking should change after a check.
#[derive(Default)]
struct PageFindings {
    /// Volatile pages that have not changed for long. Checking them over and over
    /// again costs more than the fault upon the next write.
    settled: Vec<usize>,
    /// Write-tracked pages that the guest overwrote with what it had written before,
    /// after shaders may have written to them, e.g. to reset a counter.
    ///
    /// If they were volatile, there would be no telling that from nothing having
    /// happened. They are pinned, so that each write is reported.
    rewritten: Vec<usize>,
    /// Pinned pages that the guest now writes something else to every time.
    unpinned: Vec<usize>,
    /// Pages that were `settled`, but that the guest wrote to again too soon after.
    unsettled: Vec<usize>,
}

impl PageFindings {
    fn is_empty(&self) -> bool {
        self.settled.is_empty()
            && self.rewritten.is_empty()
            && self.unpinned.is_empty()
            && self.unsettled.is_empty()
    }
}

/// How [`Buffer::load_region_hashed_inner`] checks pages.
struct PageCheck<'a> {
    /// BDA write epoch as of before any guest memory was read.
    bda_epoch: u64,
    /// Whether to upload pages again that were uploaded in an earlier epoch.
    honor_bda_epoch: bool,
    /// Whether the pages are volatile, rather than known to have been written.
    volatile: bool,
    /// Whether shaders may write to the buffer unnoticed.
    is_exposed: bool,
    /// Current frame, truncated.
    frame: u32,
    findings: &'a mut PageFindings,
}

impl PageCheck<'_> {
    /// Whether the hash of page `index`, if it has one, still describes the host
    /// buffer as far as this check is concerned.
    fn is_current(&self, vh: &VolatilePageHashes, index: usize) -> bool {
        !self.honor_bda_epoch || vh.bda_epochs.get(index) == Some(&self.bda_epoch)
    }

    /// Record a check of all of page `index`, which had a hash before: whether that
    /// matched its guest memory, and whether it is `uploaded` again.
    fn record(&mut self, vh: &mut VolatilePageHashes, index: usize, same: bool, uploaded: bool) {
        if self.volatile {
            // Whether a shader wrote to it does not matter for tracking the guest.
            if vh.count_check(index, same, self.frame, self.is_exposed) {
                self.findings.settled.push(index);
            }
        } else {
            if vh.history[index].note_write(self.frame, self.is_exposed) {
                self.findings.unsettled.push(index);
            }
            if vh.count_write(index, !same, self.frame) {
                self.findings.unpinned.push(index);
            }
            if same && uploaded && self.is_exposed && !vh.history[index].pinned {
                self.findings.rewritten.push(index);
            }
        }
    }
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

/// State of a 128-bit content hash over guest memory (~130 ns / 4 KiB in cache).
///
/// Each lane takes in 16 of every 64 bytes, independently of the others, so that
/// their multiplications overlap.
/// Two-accumulator, 4-lane content hasher for dirty-page and texture
/// comparison (100% bit-exact across AVX2 and scalar implementations).
struct ContentHasher {
    lanes0: [u64; 4],
    lanes1: [u64; 4],
    odd_block: bool,
}

impl ContentHasher {
    /// Random odd constants for even 64-byte blocks (lanes0), one per lane.
    ///
    /// A word equal to its key hides the one it is multiplied with, so these are
    /// not among the well-known constants that guest data might contain.
    const KEYS: [u64; 4] = [
        0xEFAC_6C0C_519A_D709,
        0xAA31_AC47_5DDF_8683,
        0x604F_61E5_DB06_0A5B,
        0x2778_2A56_338A_4BDB,
    ];

    /// Independent odd constants for odd 64-byte blocks (lanes1), breaking
    /// block-swap symmetry across the two parallel accumulators.
    const KEYS1: [u64; 4] = [
        0x9E37_79B9_7F4A_7C15,
        0xD6E8_FEB8_6659_FD93,
        0xBF58_476D_1CE4_E5B9,
        0x94D0_49BB_1331_11EB,
    ];

    /// Start hashing `len` bytes.
    #[inline]
    fn new(len: usize) -> Self {
        let len = (len as u64).wrapping_mul(Self::KEYS[0]);
        Self {
            lanes0: Self::KEYS.map(|key| key.rotate_left(32) ^ len),
            lanes1: Self::KEYS1.map(|key| key.rotate_left(32) ^ len),
            odd_block: false,
        }
    }

    /// Multiply to 128 bits and fold the halves, so that the high bits of the
    /// factors affect the low bits of the result as well.
    #[inline]
    fn fold(a: u64, b: u64) -> u64 {
        let product = u128::from(a) * u128::from(b);
        (product as u64) ^ ((product >> 64) as u64)
    }

    #[inline]
    fn mix_lanes(lanes: &mut [u64; 4], block: &[u64; 8], keys: &[u64; 4]) {
        for (i, lane) in lanes.iter_mut().enumerate() {
            let a = block[i] ^ keys[i];
            let b = block[i + 4] ^ *lane;
            let lo = (a & 0xFFFF_FFFF).wrapping_mul(b & 0xFFFF_FFFF);
            let hi = (a >> 32).wrapping_mul(b >> 32);
            let hi_rot = hi.rotate_left(32);
            let b_rot = b.rotate_right(32);
            *lane = (lo ^ hi_rot).wrapping_add(b_rot).wrapping_add(a);
        }
    }

    #[inline]
    fn absorb(&mut self, block: &[u64; 8]) {
        if self.odd_block {
            Self::mix_lanes(&mut self.lanes1, block, &Self::KEYS1);
        } else {
            Self::mix_lanes(&mut self.lanes0, block, &Self::KEYS);
        }
        self.odd_block = !self.odd_block;
    }

    #[inline]
    fn finish(self) -> (u64, u64) {
        let [a0, b0, c0, d0] = self.lanes0;
        let [a1, b1, c1, d1] = self.lanes1;
        let [k0, k1, k2, k3] = Self::KEYS;
        let [j0, j1, j2, j3] = Self::KEYS1;
        (
            Self::fold(a0 ^ k1, b0 ^ k2)
                .wrapping_add(Self::fold(c0 ^ k3, d0 ^ k0))
                .wrapping_add(Self::fold(a1 ^ j1, b1 ^ j2))
                .wrapping_add(Self::fold(c1 ^ j3, d1 ^ j0)),
            Self::fold(a0 ^ k2, c0 ^ k3)
                .wrapping_add(Self::fold(b0 ^ k0, d0 ^ k1))
                .wrapping_add(Self::fold(a1 ^ j2, c1 ^ j3))
                .wrapping_add(Self::fold(b1 ^ j0, d1 ^ j1)),
        )
    }
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[inline]
fn has_avx2() -> bool {
    static DETECTED: OnceLock<bool> = OnceLock::new();
    *DETECTED.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

/// Mix one 64-byte block `(v_lo, v_hi)` into a 4-lane `__m256i` accumulator.
///
/// Expanded inside an `unsafe` block of a `#[target_feature(enable = "avx2")]`
/// function that also performs pointer loads/stores so it compiles without
/// `unsafe_op_in_unsafe_fn` on Rust 1.85 and without `unused_unsafe` on Rust 1.87+.
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
macro_rules! mix_block_avx2 {
    ($v_lo:expr, $v_hi:expr, $v_keys:expr, $acc:expr) => {{
        let a = std::arch::x86_64::_mm256_xor_si256($v_lo, $v_keys);
        let b = std::arch::x86_64::_mm256_xor_si256($v_hi, $acc);
        let lo = std::arch::x86_64::_mm256_mul_epu32(a, b);
        let a_hi = std::arch::x86_64::_mm256_srli_epi64::<32>(a);
        let b_rot = std::arch::x86_64::_mm256_shuffle_epi32::<0xB1>(b);
        let hi = std::arch::x86_64::_mm256_mul_epu32(a_hi, b_rot);
        let hi_rot = std::arch::x86_64::_mm256_shuffle_epi32::<0xB1>(hi);
        std::arch::x86_64::_mm256_add_epi64(
            std::arch::x86_64::_mm256_add_epi64(
                std::arch::x86_64::_mm256_xor_si256(lo, hi_rot),
                b_rot,
            ),
            a,
        )
    }};
}

/// AVX2 implementation of [`hash_bytes_128`] using two independent `__m256i`
/// accumulators (128 bytes/iter), bit-exact with [`hash_bytes_128_scalar`].
///
/// # Safety
///
/// The CPU must support AVX2.
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::cast_ptr_alignment)]
unsafe fn hash_bytes_128_avx2(bytes: &[u8]) -> (u64, u64) {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_storeu_si256};

    let mut hasher = ContentHasher::new(bytes.len());
    let pairs = bytes.chunks_exact(128);
    let mut rem = pairs.remainder();
    // SAFETY: Caller verified AVX2; every `pair` has length 128 so all four
    // 32-byte unaligned loads stay in bounds, and `KEYS`/`lanes` are 32-byte arrays.
    unsafe {
        let v_keys0 = _mm256_loadu_si256(ContentHasher::KEYS.as_ptr().cast::<__m256i>());
        let v_keys1 = _mm256_loadu_si256(ContentHasher::KEYS1.as_ptr().cast::<__m256i>());
        let mut acc0 = _mm256_loadu_si256(hasher.lanes0.as_ptr().cast::<__m256i>());
        let mut acc1 = _mm256_loadu_si256(hasher.lanes1.as_ptr().cast::<__m256i>());
        for pair in pairs {
            let ptr = pair.as_ptr();
            let v_lo0 = _mm256_loadu_si256(ptr.cast::<__m256i>());
            let v_hi0 = _mm256_loadu_si256(ptr.add(32).cast::<__m256i>());
            let v_lo1 = _mm256_loadu_si256(ptr.add(64).cast::<__m256i>());
            let v_hi1 = _mm256_loadu_si256(ptr.add(96).cast::<__m256i>());
            acc0 = mix_block_avx2!(v_lo0, v_hi0, v_keys0, acc0);
            acc1 = mix_block_avx2!(v_lo1, v_hi1, v_keys1, acc1);
        }
        _mm256_storeu_si256(hasher.lanes0.as_mut_ptr().cast::<__m256i>(), acc0);
        _mm256_storeu_si256(hasher.lanes1.as_mut_ptr().cast::<__m256i>(), acc1);
    }
    if rem.len() >= 64 {
        let (first, tail) = rem.split_at(64);
        hasher.absorb(&std::array::from_fn(|i| {
            u64::from_le_bytes(std::array::from_fn(|byte| first[i * 8 + byte]))
        }));
        rem = tail;
    }
    if !rem.is_empty() {
        let mut padded = [0u8; 64];
        padded[..rem.len()].copy_from_slice(rem);
        hasher.absorb(&std::array::from_fn(|i| {
            u64::from_le_bytes(std::array::from_fn(|byte| padded[i * 8 + byte]))
        }));
    }
    hasher.finish()
}

/// AVX2 implementation of [`hash_words_128`] using single 256-bit vector loads
/// (`_mm256_load_si256` on 32-byte-aligned 4 KiB pages, `_mm256_loadu_si256` on
/// unaligned sub-page slices) and two independent `__m256i` accumulators
/// (128 bytes/iter), bit-exact with [`hash_words_128_scalar`].
///
/// # Safety
///
/// The CPU must support AVX2.
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::cast_ptr_alignment)]
unsafe fn hash_words_128_avx2(words: &[AtomicU64]) -> (u64, u64) {
    use std::arch::x86_64::{__m256i, _mm256_load_si256, _mm256_loadu_si256, _mm256_storeu_si256};

    let mut hasher = ContentHasher::new(std::mem::size_of_val(words));
    let pairs = words.chunks_exact(16);
    let mut rem = pairs.remainder();
    let aligned32 = (words.as_ptr() as usize & 31) == 0;
    // SAFETY: Caller verified AVX2; every `pair` has length 16 `AtomicU64`s
    // (128 bytes) so all four 32-byte loads stay in bounds, `aligned32` checks
    // 32-byte alignment for `_mm256_load_si256`, and `KEYS`/`lanes` are 32-byte arrays.
    unsafe {
        let v_keys0 = _mm256_loadu_si256(ContentHasher::KEYS.as_ptr().cast::<__m256i>());
        let v_keys1 = _mm256_loadu_si256(ContentHasher::KEYS1.as_ptr().cast::<__m256i>());
        let mut acc0 = _mm256_loadu_si256(hasher.lanes0.as_ptr().cast::<__m256i>());
        let mut acc1 = _mm256_loadu_si256(hasher.lanes1.as_ptr().cast::<__m256i>());
        if aligned32 {
            for pair in pairs {
                let ptr = pair.as_ptr();
                let v_lo0 = _mm256_load_si256(ptr.cast::<__m256i>());
                let v_hi0 = _mm256_load_si256(ptr.add(4).cast::<__m256i>());
                let v_lo1 = _mm256_load_si256(ptr.add(8).cast::<__m256i>());
                let v_hi1 = _mm256_load_si256(ptr.add(12).cast::<__m256i>());
                acc0 = mix_block_avx2!(v_lo0, v_hi0, v_keys0, acc0);
                acc1 = mix_block_avx2!(v_lo1, v_hi1, v_keys1, acc1);
            }
        } else {
            for pair in pairs {
                let ptr = pair.as_ptr();
                let v_lo0 = _mm256_loadu_si256(ptr.cast::<__m256i>());
                let v_hi0 = _mm256_loadu_si256(ptr.add(4).cast::<__m256i>());
                let v_lo1 = _mm256_loadu_si256(ptr.add(8).cast::<__m256i>());
                let v_hi1 = _mm256_loadu_si256(ptr.add(12).cast::<__m256i>());
                acc0 = mix_block_avx2!(v_lo0, v_hi0, v_keys0, acc0);
                acc1 = mix_block_avx2!(v_lo1, v_hi1, v_keys1, acc1);
            }
        }
        _mm256_storeu_si256(hasher.lanes0.as_mut_ptr().cast::<__m256i>(), acc0);
        _mm256_storeu_si256(hasher.lanes1.as_mut_ptr().cast::<__m256i>(), acc1);
    }
    if rem.len() >= 8 {
        let (first, tail) = rem.split_at(8);
        hasher.absorb(&std::array::from_fn(|i| first[i].load(Ordering::Relaxed)));
        rem = tail;
    }
    if !rem.is_empty() {
        hasher.absorb(&std::array::from_fn(|i| {
            rem.get(i).map_or(0, |w| w.load(Ordering::Relaxed))
        }));
    }
    hasher.finish()
}

/// AVX2 implementation of [`copy_and_hash_128`] using single 256-bit vector
/// loads (`_mm256_load_si256` on 32-byte-aligned 4 KiB pages), direct 256-bit
/// vector stores to `to`, and two independent `__m256i` accumulators
/// (128 bytes/iter), bit-exact with [`copy_and_hash_128_scalar`].
///
/// # Safety
///
/// The CPU must support AVX2.
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::cast_ptr_alignment)]
unsafe fn copy_and_hash_128_avx2(from: &[AtomicU64], to: &mut [u8]) -> (u64, u64) {
    use std::arch::x86_64::{__m256i, _mm256_load_si256, _mm256_loadu_si256, _mm256_storeu_si256};

    assert_eq!(std::mem::size_of_val(from), to.len());
    let mut hasher = ContentHasher::new(to.len());
    let pairs = from.chunks_exact(16);
    let mut rem_from = pairs.remainder();
    let mut to_pairs = to.chunks_exact_mut(128);
    let aligned32 = (from.as_ptr() as usize & 31) == 0;
    // SAFETY: Caller verified AVX2; every `src_pair` has 16 `AtomicU64`s and
    // every `dst_pair` has 128 bytes so all four 32-byte loads/stores stay in
    // bounds, and `aligned32` checks 32-byte alignment for `_mm256_load_si256`.
    unsafe {
        let v_keys0 = _mm256_loadu_si256(ContentHasher::KEYS.as_ptr().cast::<__m256i>());
        let v_keys1 = _mm256_loadu_si256(ContentHasher::KEYS1.as_ptr().cast::<__m256i>());
        let mut acc0 = _mm256_loadu_si256(hasher.lanes0.as_ptr().cast::<__m256i>());
        let mut acc1 = _mm256_loadu_si256(hasher.lanes1.as_ptr().cast::<__m256i>());
        if aligned32 {
            for (src_pair, dst_pair) in pairs.zip(&mut to_pairs) {
                let src_ptr = src_pair.as_ptr();
                let v_lo0 = _mm256_load_si256(src_ptr.cast::<__m256i>());
                let v_hi0 = _mm256_load_si256(src_ptr.add(4).cast::<__m256i>());
                let v_lo1 = _mm256_load_si256(src_ptr.add(8).cast::<__m256i>());
                let v_hi1 = _mm256_load_si256(src_ptr.add(12).cast::<__m256i>());
                let dst_ptr = dst_pair.as_mut_ptr();
                _mm256_storeu_si256(dst_ptr.cast::<__m256i>(), v_lo0);
                _mm256_storeu_si256(dst_ptr.add(32).cast::<__m256i>(), v_hi0);
                _mm256_storeu_si256(dst_ptr.add(64).cast::<__m256i>(), v_lo1);
                _mm256_storeu_si256(dst_ptr.add(96).cast::<__m256i>(), v_hi1);
                acc0 = mix_block_avx2!(v_lo0, v_hi0, v_keys0, acc0);
                acc1 = mix_block_avx2!(v_lo1, v_hi1, v_keys1, acc1);
            }
        } else {
            for (src_pair, dst_pair) in pairs.zip(&mut to_pairs) {
                let src_ptr = src_pair.as_ptr();
                let v_lo0 = _mm256_loadu_si256(src_ptr.cast::<__m256i>());
                let v_hi0 = _mm256_loadu_si256(src_ptr.add(4).cast::<__m256i>());
                let v_lo1 = _mm256_loadu_si256(src_ptr.add(8).cast::<__m256i>());
                let v_hi1 = _mm256_loadu_si256(src_ptr.add(12).cast::<__m256i>());
                let dst_ptr = dst_pair.as_mut_ptr();
                _mm256_storeu_si256(dst_ptr.cast::<__m256i>(), v_lo0);
                _mm256_storeu_si256(dst_ptr.add(32).cast::<__m256i>(), v_hi0);
                _mm256_storeu_si256(dst_ptr.add(64).cast::<__m256i>(), v_lo1);
                _mm256_storeu_si256(dst_ptr.add(96).cast::<__m256i>(), v_hi1);
                acc0 = mix_block_avx2!(v_lo0, v_hi0, v_keys0, acc0);
                acc1 = mix_block_avx2!(v_lo1, v_hi1, v_keys1, acc1);
            }
        }
        _mm256_storeu_si256(hasher.lanes0.as_mut_ptr().cast::<__m256i>(), acc0);
        _mm256_storeu_si256(hasher.lanes1.as_mut_ptr().cast::<__m256i>(), acc1);
    }
    let mut rem_to = to_pairs.into_remainder();
    if rem_from.len() >= 8 {
        let (first_from, tail_from) = rem_from.split_at(8);
        let (first_to, tail_to) = rem_to.split_at_mut(64);
        let mut block = [0u64; 8];
        for ((word, src), dst) in block
            .iter_mut()
            .zip(first_from)
            .zip(first_to.chunks_exact_mut(8))
        {
            let v = src.load(Ordering::Relaxed);
            dst.copy_from_slice(&v.to_ne_bytes());
            *word = v;
        }
        hasher.absorb(&block);
        rem_from = tail_from;
        rem_to = tail_to;
    }
    if !rem_from.is_empty() {
        let mut padded = [0u64; 8];
        for ((word, src), dst) in padded
            .iter_mut()
            .zip(rem_from)
            .zip(rem_to.chunks_exact_mut(8))
        {
            let v = src.load(Ordering::Relaxed);
            dst.copy_from_slice(&v.to_ne_bytes());
            *word = v;
        }
        hasher.absorb(&padded);
    }
    hasher.finish()
}

/// 128-bit content hash of a copy of guest memory.
pub(crate) fn hash_bytes_128(bytes: &[u8]) -> (u64, u64) {
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    if bytes.len() >= 128 && has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support on this CPU.
        return unsafe { hash_bytes_128_avx2(bytes) };
    }
    hash_bytes_128_scalar(bytes)
}

fn hash_bytes_128_scalar(bytes: &[u8]) -> (u64, u64) {
    // Blocks are arrays of a fixed size, here and in `copy_and_hash_128`, so that their
    // words can stay in registers.
    #[inline]
    fn absorb(hasher: &mut ContentHasher, block: &[u8; 64]) {
        hasher.absorb(&std::array::from_fn(|i| {
            u64::from_le_bytes(std::array::from_fn(|byte| block[i * 8 + byte]))
        }));
    }

    let mut hasher = ContentHasher::new(bytes.len());
    let blocks = bytes.chunks_exact(64);
    let rest = blocks.remainder();
    for block in blocks {
        if let Ok(block) = block.try_into() {
            absorb(&mut hasher, block);
        }
    }
    if !rest.is_empty() {
        let mut padded = [0; 64];
        padded[..rest.len()].copy_from_slice(rest);
        absorb(&mut hasher, &padded);
    }
    hasher.finish()
}

/// The [`hash_bytes_128`] of guest memory, without copying it.
///
/// For large spans that most likely turn out to be the same as before. The guest may
/// be writing to them, so whatever is copied afterwards has to be hashed on its own.
pub(crate) fn hash_words_128(words: &[AtomicU64]) -> (u64, u64) {
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    if words.len() >= 16 && has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support on this CPU.
        return unsafe { hash_words_128_avx2(words) };
    }
    hash_words_128_scalar(words)
}

fn hash_words_128_scalar(words: &[AtomicU64]) -> (u64, u64) {
    let load = |word: &AtomicU64| u64::from_le(word.load(Ordering::Relaxed));
    let mut hasher = ContentHasher::new(std::mem::size_of_val(words));
    let blocks = words.chunks_exact(8);
    let rest = blocks.remainder();
    for block in blocks {
        hasher.absorb(&std::array::from_fn(|i| load(&block[i])));
    }
    if !rest.is_empty() {
        hasher.absorb(&std::array::from_fn(|i| rest.get(i).map_or(0, load)));
    }
    hasher.finish()
}

/// Hash of at most [`SAMPLED_BLOCKS`] blocks of 64 bytes that are spread over `len`
/// bytes, where `block` returns the one at an index. The rest of a block that is not
/// complete is ignored.
///
/// Different samples prove that the contents differ. Equal ones do not prove anything,
/// but usually mean that a picture was not replaced by the next one.
pub(crate) fn sample_blocks_128(len: usize, block: impl Fn(usize) -> [u64; 8]) -> (u64, u64) {
    let blocks = len / 64;
    let count = blocks.min(SAMPLED_BLOCKS);
    let mut hasher = ContentHasher::new(len);
    for i in 0..count {
        // Blocks at a constant distance would all be from the same column of a picture,
        // so each is taken from somewhere else within its share.
        let start = i * blocks / count;
        let share = ((i + 1) * blocks / count - start).max(1);
        hasher.absorb(&block(start + (i * 37 + 11) % share));
    }
    hasher.finish()
}

/// Number of blocks that [`sample_blocks_128`] looks at.
pub(crate) const SAMPLED_BLOCKS: usize = 64;

/// [`sample_blocks_128`] of a copy of guest memory.
pub(crate) fn sample_bytes_128(bytes: &[u8]) -> (u64, u64) {
    sample_blocks_128(bytes.len(), |index| {
        let block = &bytes[index * 64..][..64];
        std::array::from_fn(|i| u64::from_le_bytes(std::array::from_fn(|byte| block[i * 8 + byte])))
    })
}

/// [`sample_blocks_128`] of guest memory, without copying it.
pub(crate) fn sample_words_128(words: &[AtomicU64]) -> (u64, u64) {
    sample_blocks_128(std::mem::size_of_val(words), |index| {
        let block = &words[index * 8..][..8];
        std::array::from_fn(|i| u64::from_le(block[i].load(Ordering::Relaxed)))
    })
}

/// Copy guest memory to `to`, which has to be of the same size, and return the
/// [`hash_bytes_128`] of the copy.
///
/// The guest may be writing to `from`, so what was hashed is only found in the copy.
/// Fetching guest memory takes a good part of the time, and is done once for both.
fn copy_and_hash_128(from: &[AtomicU64], to: &mut [u8]) -> (u64, u64) {
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    if from.len() >= 16 && has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support on this CPU.
        return unsafe { copy_and_hash_128_avx2(from, to) };
    }
    copy_and_hash_128_scalar(from, to)
}

fn copy_and_hash_128_scalar(from: &[AtomicU64], to: &mut [u8]) -> (u64, u64) {
    #[inline]
    fn copy<const WORDS: usize>(from: &[AtomicU64; WORDS], to: &mut [u8]) -> [u64; WORDS] {
        let words: [u64; WORDS] = std::array::from_fn(|i| from[i].load(Ordering::Relaxed));
        for (to, word) in to.chunks_exact_mut(8).zip(&words) {
            to.copy_from_slice(&word.to_ne_bytes());
        }
        words.map(u64::from_le)
    }

    assert_eq!(std::mem::size_of_val(from), to.len());
    let mut hasher = ContentHasher::new(to.len());
    let blocks = from.chunks_exact(8);
    let rest = blocks.remainder();
    let mut to_blocks = to.chunks_exact_mut(64);
    for (from, to) in blocks.zip(&mut to_blocks) {
        if let Ok(from) = from.try_into() {
            hasher.absorb(&copy::<8>(from, to));
        }
    }
    if !rest.is_empty() {
        let mut padded = [0; 8];
        let to = to_blocks.into_remainder().chunks_exact_mut(8);
        for ((word, from), to) in padded.iter_mut().zip(rest).zip(to) {
            [*word] = copy(std::array::from_ref(from), to);
        }
        hasher.absorb(&padded);
    }
    hasher.finish()
}

/// Copy atomic 64-bit guest memory words into `to` (`size_of_val(from) == to.len()`)
/// using relaxed loads matching [`copy_and_hash_128_scalar`].
#[inline]
fn copy_words_to_bytes(from: &[AtomicU64], to: &mut [u8]) {
    debug_assert_eq!(std::mem::size_of_val(from), to.len());
    for (word, dst) in from.iter().zip(to.chunks_exact_mut(8)) {
        dst.copy_from_slice(&word.load(Ordering::Relaxed).to_ne_bytes());
    }
}

/// Buffers whose dirty pages [`BdaDirtyQueue::sync_tracked`] write-protects at once.
///
/// Guest threads that run into a protected page have to wait for that.
const BDA_SEARCH_BATCH: usize = 512;

/// Minimum pages in a single [`BdaDirtyQueue::sync_tracked_batch`] before
/// waking [`BdaHashPool`] workers to pre-hash or copy-and-hash in parallel.
const BDA_PREHASH_MIN_PAGES: usize = 32;

/// Minimum demoted pages across a batch in [`BdaDirtyQueue::apply_batched_demotions`]
/// before pre-hashing post-demotion re-check spans in parallel on [`BdaHashPool`].
const BDA_DEMOTE_PREHASH_MIN_PAGES: usize = 16;

/// Number of 4 KiB pages hashed per worker work-stealing chunk.
const BDA_PREHASH_CHUNK_PAGES: usize = 32;

/// Maximum scratch bytes allocated in `PrehashScratch` per
/// [`BdaDirtyQueue::sync_tracked_batch`] (`24 MiB`) for parallel copy-and-hash.
const BDA_PREHASH_COPY_MAX_BYTES: usize = 24 * 1024 * 1024;

/// Maximum recycled `Arc<Vec<u8>>` pre-copy buffers kept in `PrehashScratch::copy_buf_pool`
/// so steady-state zero-copy uploads reuse heap capacity without unbounded growth.
const BDA_PREHASH_COPY_POOL_MAX: usize = 16;

/// Bounded adaptive spin iterations a [`BdaHashPool`] worker polls before
/// parking on its `Condvar`, avoiding kernel `futex_wake` overhead across
/// rapid consecutive BDA tracked searches.
const BDA_HASH_WORKER_SPIN_ITERS: u32 = 384;

/// Minimum 4 KiB pages in a non-volatile dirty run to include in parallel
/// copy-and-hash whenever the batch already reaches [`BDA_PREHASH_MIN_PAGES`].
const BDA_PREHASH_NON_VOLATILE_MIN_PAGES: usize = 1;

/// Persistent worker pool that pre-hashes read-only guest RAM pages during
/// large BDA tracked searches without spawning threads per search.
struct BdaHashJobState {
    generation: u64,
    item_count: usize,
    task_fn: Option<*const (dyn Fn(usize) + Sync)>,
    active_workers: usize,
    parked_workers: usize,
}

// SAFETY: `task_fn` points to a `Sync` closure on the caller's stack guarded by
// `BdaHashPool::submit_lock` and `WaitGuard` until all workers finish.
unsafe impl Send for BdaHashJobState {}

struct BdaHashPool {
    worker_count: usize,
    submit_lock: Mutex<()>,
    next_item: AtomicUsize,
    atomic_gen: AtomicU64,
    state: Mutex<BdaHashJobState>,
    wake_workers: Condvar,
    wake_caller: Condvar,
}

impl BdaHashPool {
    fn new() -> Self {
        let cpus = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        let worker_count = cpus.saturating_sub(1).min(6);
        Self {
            worker_count,
            submit_lock: Mutex::new(()),
            next_item: AtomicUsize::new(0),
            atomic_gen: AtomicU64::new(0),
            state: Mutex::new(BdaHashJobState {
                generation: 0,
                item_count: 0,
                task_fn: None,
                active_workers: 0,
                parked_workers: 0,
            }),
            wake_workers: Condvar::new(),
            wake_caller: Condvar::new(),
        }
    }

    fn spawn_workers(pool: &'static Self) {
        for idx in 0..pool.worker_count {
            let _ = std::thread::Builder::new()
                .name(format!("bda-hash-{idx}"))
                .spawn(move || pool.worker_loop());
        }
    }

    fn worker_loop(&'static self) {
        let mut seen_gen = 0u64;
        loop {
            if seen_gen != 0 {
                for _ in 0..BDA_HASH_WORKER_SPIN_ITERS {
                    if self.atomic_gen.load(Ordering::Acquire) != seen_gen {
                        break;
                    }
                    std::hint::spin_loop();
                }
            }
            let (cur_gen, item_count, fn_ptr) = {
                let mut st = self.state.lock();
                if st.generation == seen_gen {
                    st.parked_workers += 1;
                    while st.generation == seen_gen {
                        self.wake_workers.wait(&mut st);
                    }
                    st.parked_workers -= 1;
                }
                seen_gen = st.generation;
                (seen_gen, st.item_count, st.task_fn)
            };

            if let Some(ptr) = fn_ptr {
                // SAFETY: The submitting thread holds `submit_lock` and blocks on
                // `wake_caller` (including on panic via `WaitGuard`) until
                // `active_workers == 0`, so `ptr` stays valid for the duration.
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let f: &(dyn Fn(usize) + Sync) = unsafe { &*ptr };
                    self.drain_items(item_count, f);
                }));
            }

            let mut st = self.state.lock();
            debug_assert_eq!(st.generation, cur_gen);
            st.active_workers = st.active_workers.saturating_sub(1);
            if st.active_workers == 0 {
                self.wake_caller.notify_one();
            }
        }
    }

    #[inline]
    fn drain_items(&self, item_count: usize, f: &(dyn Fn(usize) + Sync)) {
        let batch_stride = if item_count > 64 { 4 } else { 1 };
        loop {
            let start = self.next_item.fetch_add(batch_stride, Ordering::Relaxed);
            if start >= item_count {
                break;
            }
            let end = start.saturating_add(batch_stride).min(item_count);
            for idx in start..end {
                f(idx);
            }
        }
    }

    fn parallel_for(&'static self, item_count: usize, f: &(dyn Fn(usize) + Sync)) {
        if item_count <= 1 || self.worker_count == 0 {
            for idx in 0..item_count {
                f(idx);
            }
            return;
        }

        let _submit_guard = self.submit_lock.lock();

        // SAFETY: Erases only the borrow lifetime of `f`; `WaitGuard` blocks
        // until every worker finishes and clears `st.task_fn` before return.
        // `ptr::cast` requires `Sized` and `as` cannot erase trait-object lifetimes.
        #[allow(clippy::transmute_ptr_to_ptr)]
        let fn_ptr: *const (dyn Fn(usize) + Sync) = unsafe {
            std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync)>(
                std::ptr::from_ref(f),
            )
        };

        self.next_item.store(0, Ordering::Release);
        let need_wake = {
            let mut st = self.state.lock();
            st.item_count = item_count;
            st.task_fn = Some(fn_ptr);
            st.active_workers = self.worker_count;
            let next_gen = st.generation.wrapping_add(1);
            st.generation = next_gen;
            self.atomic_gen.store(next_gen, Ordering::Release);
            st.parked_workers > 0
        };
        if need_wake {
            self.wake_workers.notify_all();
        }

        struct WaitGuard<'a>(&'a BdaHashPool);
        impl Drop for WaitGuard<'_> {
            fn drop(&mut self) {
                let mut st = self.0.state.lock();
                while st.active_workers > 0 {
                    self.0.wake_caller.wait(&mut st);
                }
                st.task_fn = None;
            }
        }
        let _wait_guard = WaitGuard(self);

        self.drain_items(item_count, f);
    }
}

fn bda_hash_pool() -> &'static BdaHashPool {
    static POOL: OnceLock<&'static BdaHashPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let pool: &'static BdaHashPool = Box::leak(Box::new(BdaHashPool::new()));
        BdaHashPool::spawn_workers(pool);
        pool
    })
}

/// Raw base pointer into `PrehashScratch::copy_buf` shared across `BdaHashPool`
/// workers writing strictly disjoint per-chunk byte ranges.
#[derive(Clone, Copy)]
struct DisjointCopyBuf(*mut u8);

// SAFETY: `sync_tracked_batch` allocates disjoint, in-bounds byte ranges
// `[chunk.copy_byte_offset .. chunk.copy_byte_offset + chunk.page_count * 4096)`
// for each chunk, executes each chunk index at most once, and waits for all
// workers to complete before creating shared slices into `copy_buf`.
unsafe impl Sync for DisjointCopyBuf {}

/// Minimum active buffers with dirty runs in [`BdaDirtyQueue::sync_tracked_batch`]
/// before running per-buffer `finish` hash verification in parallel across
/// [`BdaHashPool`].
const BDA_PARALLEL_FINISH_MIN_ACTIVE: usize = 2;

/// Minimum active buffers with dirty runs on small hosts (`<= 4` hardware
/// threads, i.e. `worker_count <= 3`) before waking [`BdaHashPool`] workers
/// for parallel `finish`, keeping small active sets lock-free inline.
const BDA_PARALLEL_FINISH_SMALL_HOST_MIN_ACTIVE: usize = 6;

/// Minimum total dirty-run pages in [`BdaDirtyQueue::sync_tracked_batch`] before
/// using [`Buffer::finish_bda_tracked_parallel_check`] even when fewer than
/// [`BDA_PARALLEL_FINISH_MIN_ACTIVE`] buffers have runs (e.g. a single large pool
/// buffer), enabling zero-copy owned-`Arc` submission.
const BDA_PARALLEL_FINISH_MIN_PAGES: usize = 64;

/// Minimum total dirty-run pages on small hosts (`<= 4` hardware threads)
/// before waking [`BdaHashPool`] workers for parallel `finish`.
const BDA_PARALLEL_FINISH_SMALL_HOST_MIN_PAGES: usize = 128;

/// Maximum bound UBO size (`16 KiB`) on a `bda_exposed` buffer that expands
/// partial mid-pass dirty/volatile uploads to one contiguous full-cover
/// `set_buffer_data_cpu_sync` call so Vulkan mirror lookups hit full cover.
const BDA_UBO_FULL_COVER_MAX_SIZE: u64 = 16_384;

/// Maximum disjoint page-aligned spans retained in [`BdaTrackedDirtySpans`]
/// before collapsing to a single bounding box.
const BDA_TRACKED_DIRTY_MAX_SPANS: usize = 8;

/// Inline sorted container of up to [`BDA_TRACKED_DIRTY_MAX_SPANS`] disjoint
/// page-aligned `(start, end)` spans whose page tracking must be checked on
/// the next BDA dirty drain without widening across unrelated clean pages.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct BdaTrackedDirtySpans {
    spans: [(u64, u64); BDA_TRACKED_DIRTY_MAX_SPANS],
    len: usize,
}

impl BdaTrackedDirtySpans {
    #[inline]
    const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn as_slice(&self) -> &[(u64, u64)] {
        &self.spans[..self.len]
    }

    #[inline]
    const fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    fn take(&mut self) -> Self {
        let out = self.clone();
        self.len = 0;
        out
    }

    /// Inserts `[start, end)` page-aligned and clamped to `[buf_start, buf_end)`,
    /// merging overlapping or adjacent spans and collapsing to a single bounding
    /// box only if inserting would exceed [`BDA_TRACKED_DIRTY_MAX_SPANS`].
    fn insert_clamped(&mut self, start: u64, end: u64, buf_start: u64, buf_end: u64) {
        if start >= end {
            return;
        }
        let s = (start & !PAGE_MASK).max(buf_start);
        let e = (end.saturating_add(PAGE_MASK) & !PAGE_MASK).min(buf_end);
        if s >= e {
            return;
        }
        self.insert_aligned(s, e);
    }

    fn insert_aligned(&mut self, mut s: u64, mut e: u64) {
        // Maintain `spans[..len]` sorted by `start` and strictly disjoint +
        // non-adjacent (`spans[i].1 < spans[i + 1].0`).
        let mut first = 0usize;
        while first < self.len && self.spans[first].1 < s {
            first += 1;
        }
        let mut last = first;
        while last < self.len && self.spans[last].0 <= e {
            s = s.min(self.spans[last].0);
            e = e.max(self.spans[last].1);
            last += 1;
        }
        if last > first {
            self.spans[first] = (s, e);
            let remove = last - first - 1;
            if remove > 0 {
                self.spans.copy_within(last..self.len, first + 1);
                self.len -= remove;
            }
            return;
        }
        if self.len < BDA_TRACKED_DIRTY_MAX_SPANS {
            self.spans.copy_within(first..self.len, first + 1);
            self.spans[first] = (s, e);
            self.len += 1;
        } else {
            let lo = self.spans[0].0.min(s);
            let hi = self.spans[self.len - 1].1.max(e);
            self.spans[0] = (lo, hi);
            self.len = 1;
        }
    }
}

/// Maximum changed-page payload bytes copied per buffer inside
/// [`Buffer::finish_bda_tracked_parallel_check`] into an owned `Arc<Vec<u8>>`
/// (`4 MiB`). Any remaining tail streams sequentially via bounded scratch.
const BDA_PARALLEL_FINISH_COPY_MAX_PER_BUFFER: usize = 4 * 1024 * 1024;

/// Maximum total changed-page payload bytes copied across all workers in one
/// [`BdaDirtyQueue::sync_tracked_batch`] parallel `finish` pass (`16 MiB`).
const BDA_PARALLEL_FINISH_COPY_MAX_TOTAL: usize = 16 * 1024 * 1024;

/// Maximum recycled owned `Arc<Vec<u8>>` buffers retained in
/// `SearchScratch::finish_copy_pool` across consecutive parallel `finish` passes.
const BDA_FINISH_COPY_POOL_MAX: usize = 16;

/// Remainder of a dirty run whose changed pages exceeded the parallel-finish
/// owned-copy memory cap and must be streamed sequentially on the GPU thread.
#[derive(Clone, Copy)]
struct ParallelFinishOverflow {
    address: u64,
    size: u64,
    was_volatile: bool,
    cpu_sync: bool,
    local_idx: usize,
    allow_prehash: bool,
}

/// Atomically reserves `bytes` from the shared parallel-finish copy budget
/// without exceeding `limit` (MSRV 1.85 compatible `compare_exchange_weak`).
#[inline]
fn try_reserve_copy_budget(used: &AtomicUsize, bytes: usize, limit: usize) -> bool {
    let mut cur = used.load(Ordering::Relaxed);
    loop {
        let Some(next) = cur.checked_add(bytes) else {
            return false;
        };
        if next > limit {
            return false;
        }
        match used.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(actual) => cur = actual,
        }
    }
}

/// Recycles an owned `Arc<Vec<u8>>` from parallel `finish` into `pool` while
/// keeping both slot count and aggregate retained capacity strictly bounded.
fn recycle_finish_copy_arc(pool: &mut Vec<Arc<Vec<u8>>>, arc: Arc<Vec<u8>>) {
    let cap = arc.capacity();
    if cap < PAGE_SIZE as usize || cap > BDA_PARALLEL_FINISH_COPY_MAX_PER_BUFFER {
        return;
    }
    let total_cap = pool
        .iter()
        .fold(0usize, |acc, entry| acc.saturating_add(entry.capacity()));
    if pool.len() < BDA_FINISH_COPY_POOL_MAX
        && total_cap.saturating_add(cap) <= BDA_PARALLEL_FINISH_COPY_MAX_TOTAL
    {
        pool.push(arc);
        return;
    }
    if let Some((min_idx, _)) = pool
        .iter()
        .enumerate()
        .filter(|(_, entry)| {
            let entry_cap = entry.capacity();
            Arc::strong_count(entry) == 1
                && entry_cap < cap
                && total_cap.saturating_sub(entry_cap).saturating_add(cap)
                    <= BDA_PARALLEL_FINISH_COPY_MAX_TOTAL
        })
        .map(|(idx, entry)| (idx, entry.capacity()))
        .min_by_key(|&(_, entry_cap)| entry_cap)
    {
        pool[min_idx] = arc;
    }
}

/// Borrows an idle (`Arc::strong_count == 1`) cleared `Arc<Vec<u8>>` from
/// `pool` for reuse by a parallel `finish` worker.
fn take_idle_finish_copy_arc(pool: &mut Vec<Arc<Vec<u8>>>) -> Option<Arc<Vec<u8>>> {
    let idx = pool
        .iter()
        .position(|entry| Arc::strong_count(entry) == 1)?;
    let mut arc = pool.swap_remove(idx);
    let cleared = if let Some(vec) = Arc::get_mut(&mut arc) {
        vec.clear();
        true
    } else {
        false
    };
    cleared.then_some(arc)
}

/// Per-buffer output produced by parallel `finish` hash checking on
/// [`BdaHashPool`] and consumed sequentially on the GPU thread for host
/// uploads, demotions, and queue retention.
#[derive(Default)]
struct ParallelFinishResult {
    /// `true` when the worker handled every run for this buffer; `false` to
    /// fall back sequentially to [`Buffer::finish_bda_tracked`].
    handled: bool,
    any_volatile: bool,
    findings: PageFindings,
    /// Changed spans backed directly by `PrehashScratch::active_copy_buf`
    /// with `cpu_sync == true`.
    precopied_cpu_sync_spans: Vec<SyncSpan>,
    /// Changed spans backed directly by `PrehashScratch::active_copy_buf`
    /// with `cpu_sync == false`.
    precopied_gpu_spans: Vec<SyncSpan>,
    /// Owned buffer of changed page bytes copied from guest memory when not
    /// pre-copied in `PrehashScratch::active_copy_buf`, submitted zero-copy
    /// via [`Buffer::upload_spans_owned`].
    copied_arc: Option<Arc<Vec<u8>>>,
    /// Changed spans inside `copied_arc` with `cpu_sync == true`.
    copied_cpu_sync_spans: Vec<SyncSpan>,
    /// Changed spans inside `copied_arc` with `cpu_sync == false`.
    copied_gpu_spans: Vec<SyncSpan>,
    /// Run tails that exceeded the owned-copy budget and must be streamed
    /// sequentially on the GPU thread through bounded scratch.
    overflow_runs: Vec<ParallelFinishOverflow>,
}

impl ParallelFinishResult {
    fn reset_into(&mut self, pool: &mut Vec<Arc<Vec<u8>>>) {
        self.handled = false;
        self.any_volatile = false;
        self.findings.settled.clear();
        self.findings.rewritten.clear();
        self.findings.unpinned.clear();
        self.findings.unsettled.clear();
        self.precopied_cpu_sync_spans.clear();
        self.precopied_gpu_spans.clear();
        if let Some(arc) = self.copied_arc.take() {
            recycle_finish_copy_arc(pool, arc);
        }
        self.copied_cpu_sync_spans.clear();
        self.copied_gpu_spans.clear();
        self.overflow_runs.clear();
    }

    /// Returns mutable access to a uniquely owned `Vec<u8>` inside
    /// `copied_arc`, lazily allocating a fresh `Arc<Vec<u8>>` when absent.
    #[inline]
    fn ensure_copied_vec_mut(copied_arc: &mut Option<Arc<Vec<u8>>>) -> &mut Vec<u8> {
        let need_alloc = copied_arc
            .as_mut()
            .is_none_or(|arc| Arc::get_mut(arc).is_none());
        if need_alloc {
            *copied_arc = Some(Arc::new(Vec::new()));
        }
        Arc::get_mut(copied_arc.as_mut().expect("copied_arc initialized"))
            .expect("fresh or verified-unique Arc")
    }
}

/// Raw base pointer into `SearchScratch::finish_results` shared across
/// `BdaHashPool` workers writing strictly disjoint per-buffer indices.
#[derive(Clone, Copy)]
struct DisjointFinishResults(*mut ParallelFinishResult);

// SAFETY: `sync_tracked_batch` assigns each distinct buffer index at most once
// across `finish_active` and waits for all `BdaHashPool` workers to join before
// reading `finish_results` on the GPU thread.
unsafe impl Sync for DisjointFinishResults {}

/// One work-stealing chunk of consecutive 4 KiB pages inside `buffers[owner]`.
#[derive(Clone, Copy)]
struct PrehashChunk {
    owner: usize,
    start_addr: u64,
    page_count: usize,
    out_offset: usize,
    /// Byte offset into `PrehashScratch::copy_buf`, or `usize::MAX` for
    /// read-only hash-only mode.
    copy_byte_offset: usize,
    /// Whether this chunk belongs to a volatile run (enabling lock-free
    /// `volatile_fast_hashes` copy-skip in `run_prehash_chunk`).
    was_volatile: bool,
}

/// Per-run metadata stored in `PrehashScratch::run_meta`.
#[derive(Clone, Copy)]
struct PrehashRunMeta {
    start_addr: u64,
    page_count: usize,
    out_offset: usize,
    copy_byte_offset: usize,
}

impl Default for PrehashRunMeta {
    fn default() -> Self {
        Self {
            start_addr: 0,
            page_count: 0,
            out_offset: 0,
            copy_byte_offset: usize::MAX,
        }
    }
}

/// Slice of parallel pre-hashed (and optionally pre-copied) 4 KiB pages
/// covering `[start_addr, start_addr + page_count * 4096)`.
#[derive(Clone, Copy)]
struct PrehashedRun<'a> {
    start_addr: u64,
    page_count: usize,
    lo: &'a [AtomicU64],
    hi: &'a [AtomicU64],
    /// `0` = failed/unavailable, `1` = read-only hash valid, `2` = hash AND
    /// pre-copied page bytes in `copied` are valid.
    ok: &'a [AtomicU8],
    /// Backing `Arc<Vec<u8>>` for zero-copy owned batch upload paired with this
    /// run's starting byte offset inside the `Vec`.
    copied: Option<(&'a Arc<Vec<u8>>, usize)>,
}

impl PrehashedRun<'_> {
    #[inline]
    fn page_index(&self, addr: u64, len: usize) -> Option<usize> {
        if len as u64 != PAGE_SIZE || addr < self.start_addr {
            return None;
        }
        let delta = addr - self.start_addr;
        if (delta & PAGE_MASK) != 0 {
            return None;
        }
        let idx = (delta >> 12) as usize;
        (idx < self.page_count).then_some(idx)
    }

    /// Returns the pre-computed 128-bit content hash for the 4 KiB page at
    /// `addr` if it falls inside this run and succeeded.
    #[inline]
    fn get(&self, addr: u64, len: usize) -> Option<(u64, u64)> {
        let idx = self.page_index(addr, len)?;
        if self.ok[idx].load(Ordering::Relaxed) == 0 {
            return None;
        }
        Some((
            self.lo[idx].load(Ordering::Relaxed),
            self.hi[idx].load(Ordering::Relaxed),
        ))
    }

    /// Returns `(ok_flag, (h0, h1), abs_copy_offset)` when this 4 KiB page has
    /// a pre-computed hash on a copy-enabled run (`ok_flag == 1`: read-only hash
    /// valid, copy skipped via `volatile_fast_hashes`; `ok_flag == 2`: hash AND
    /// pre-copied page bytes in `self.copied` at `abs_copy_offset` are valid).
    #[inline]
    fn get_status(&self, addr: u64, len: usize) -> Option<(u8, (u64, u64), usize)> {
        let (_, base_off) = self.copied?;
        let idx = self.page_index(addr, len)?;
        let flag = self.ok[idx].load(Ordering::Relaxed);
        if flag == 0 {
            return None;
        }
        Some((
            flag,
            (
                self.lo[idx].load(Ordering::Relaxed),
                self.hi[idx].load(Ordering::Relaxed),
            ),
            base_off + idx * (PAGE_SIZE as usize),
        ))
    }
}

/// Reusable parallel pre-hash and copy-and-hash storage kept inside [`SearchScratch`].
#[derive(Default)]
struct PrehashScratch {
    chunks: Vec<PrehashChunk>,
    /// Coalesced worker dispatch ranges `(chunk_start, chunk_end)` packing
    /// consecutive small chunks into ~32-page worker batches.
    worker_groups: Vec<(usize, usize)>,
    /// Per-run metadata parallel to `SearchScratch::runs`.
    run_meta: Vec<PrehashRunMeta>,
    lo: Vec<AtomicU64>,
    hi: Vec<AtomicU64>,
    ok: Vec<AtomicU8>,
    /// Active batch copy buffer shared read-only via `Arc::clone` with
    /// [`BufferRendererOps::set_buffer_data_batch_cpu_sync_owned`].
    active_copy_buf: Option<Arc<Vec<u8>>>,
    /// Recycled `Arc<Vec<u8>>` copy buffers reused once `Arc::strong_count == 1`.
    copy_buf_pool: Vec<Arc<Vec<u8>>>,
}

impl PrehashScratch {
    fn ensure_hash_capacity(&mut self, pages: usize) {
        if self.lo.len() < pages {
            let add = pages - self.lo.len();
            self.lo.reserve(add);
            self.hi.reserve(add);
            self.ok.reserve(add);
            for _ in 0..add {
                self.lo.push(AtomicU64::new(0));
                self.hi.push(AtomicU64::new(0));
                self.ok.push(AtomicU8::new(0));
            }
        }
    }

    fn recycle_active_copy_buf(&mut self) {
        if let Some(prev) = self.active_copy_buf.take() {
            if self.copy_buf_pool.len() < BDA_PREHASH_COPY_POOL_MAX {
                self.copy_buf_pool.push(prev);
            } else if let Some((min_idx, _)) = self
                .copy_buf_pool
                .iter()
                .enumerate()
                .filter(|(_, arc)| Arc::strong_count(arc) == 1 && arc.len() < prev.len())
                .min_by_key(|(_, arc)| arc.len())
            {
                self.copy_buf_pool[min_idx] = prev;
            }
        }
    }

    /// Acquires an exclusively-owned `Arc<Vec<u8>>` of at least `copy_bytes`
    /// length, reusing the largest recycled pool slot whose `strong_count == 1`.
    ///
    /// Pooled buffers retain their high-water `len()` (never cleared/truncated)
    /// so `vec.resize(copy_bytes, 0)` only zero-fills on cold high-water growth.
    fn take_or_alloc_copy_buf(&mut self, copy_bytes: usize) -> Arc<Vec<u8>> {
        self.recycle_active_copy_buf();
        let best_idx = self
            .copy_buf_pool
            .iter()
            .enumerate()
            .filter(|(_, arc)| Arc::strong_count(arc) == 1)
            .max_by_key(|(_, arc)| (arc.len(), arc.capacity()))
            .map(|(idx, _)| idx);
        let mut buf_arc = best_idx.map_or_else(
            || Arc::new(Vec::with_capacity(copy_bytes)),
            |idx| self.copy_buf_pool.swap_remove(idx),
        );
        if Arc::get_mut(&mut buf_arc).is_none() {
            buf_arc = Arc::new(Vec::with_capacity(copy_bytes));
        }
        let vec = Arc::get_mut(&mut buf_arc).expect("fresh Arc has unique ownership");
        if vec.len() < copy_bytes {
            vec.resize(copy_bytes, 0);
        }
        buf_arc
    }

    #[inline]
    fn run_slice(&self, meta: PrehashRunMeta) -> Option<PrehashedRun<'_>> {
        if meta.page_count == 0 {
            return None;
        }
        let copied = if meta.copy_byte_offset == usize::MAX {
            None
        } else {
            self.active_copy_buf
                .as_ref()
                .map(|arc| (arc, meta.copy_byte_offset))
        };
        Some(PrehashedRun {
            start_addr: meta.start_addr,
            page_count: meta.page_count,
            lo: &self.lo[meta.out_offset..meta.out_offset + meta.page_count],
            hi: &self.hi[meta.out_offset..meta.out_offset + meta.page_count],
            ok: &self.ok[meta.out_offset..meta.out_offset + meta.page_count],
            copied,
        })
    }
}

/// Deferred volatile-page demotion findings collected across a batch of buffers
/// so all granular demotions coalesce into a single `ReprotectBatch`.
struct PendingDemotion {
    owner: usize,
    findings: PageFindings,
    any_volatile: bool,
}

/// Demotion state prepared before taking `ReprotectBatch` (`tracking_lock`).
struct PreparedDemotion {
    owner: usize,
    settled: Vec<usize>,
    demoted_req: Vec<usize>,
    any_volatile: bool,
    any_demoted: bool,
}

/// Pages of a [`Buffer`] that the guest may have written.
#[derive(Clone, Copy)]
struct ModifiedRun {
    address: u64,
    size: u64,
    /// Whether the pages were volatile already, in which case they have to be compared
    /// to find out.
    was_volatile: bool,
}

/// Hand-off of freshly dirtied BDA-exposed [`Buffer`]s to the BDA page table.
///
/// Raw `PhysicalStorageBuffer64` reads bypass every binding slot, so no binding
/// check uploads such a buffer before a draw. Queueing it as it is dirtied lets
/// the page table upload only what changed instead of checking every buffer.
///
/// Inline dirties are to be uploaded before the very next draw, and tracked writes
/// once per sequence, so they are queued separately.
#[derive(Default)]
pub struct BdaDirtyQueue {
    /// Lock-free mirror of `!buffers.is_empty()`.
    has_pending: AtomicBool,
    /// Buffers dirtied since the last [`Self::drain`], each at most once.
    buffers: Mutex<Vec<Weak<Buffer>>>,
    /// Buffers with pages that are dirty as far as write tracking is concerned, each
    /// at most once. As volatile pages always are, buffers with any stay in here.
    tracked: Mutex<Vec<Weak<Buffer>>>,
    /// Number of times [`Self::sync_tracked`] was called.
    searches: AtomicU32,
    /// Pages that are kept write-tracked, see [`MAX_PINNED_PAGES`].
    pinned_pages: AtomicU32,
    /// Allocations that [`Self::sync_tracked`] uses over and over again.
    scratch: Mutex<SearchScratch>,
}

/// What [`BdaDirtyQueue::sync_tracked`] collects. Empty in between two searches.
#[derive(Default)]
struct SearchScratch {
    /// The buffers to look at, paired with their original [`Weak`] so buffers
    /// staying in the queue move back without `Arc::downgrade` / `Weak::drop`
    /// atomic churn.
    buffers: Vec<(Arc<Buffer>, Weak<Buffer>)>,
    /// What was found in a batch of those, along with the index of the buffer in it.
    runs: Vec<(usize, ModifiedRun)>,
    /// Reusable buffers for parallel volatile-page pre-hashing and copy-and-hash.
    prehash: PrehashScratch,
    /// Non-empty findings deferred across the batch for one coalesced demotion pass.
    pending_demotions: Vec<PendingDemotion>,
    /// Recycled `ReprotectBatch` pending-update buffer avoiding per-search allocations.
    reprotect_scratch: Vec<ReprotectUpdate>,
    /// Per-buffer `(run_start, run_end)` slices into `runs` for parallel `finish`.
    finish_slices: Vec<(usize, usize)>,
    /// Indices of buffers with non-empty `runs` dispatched to `BdaHashPool`.
    finish_active: Vec<usize>,
    /// Per-buffer outputs populated in parallel by `BdaHashPool` during `finish`.
    finish_results: Vec<ParallelFinishResult>,
    /// Recycled owned `Arc<Vec<u8>>` buffers shared across parallel `finish`
    /// passes to avoid repeated heap/mmap churn for zero-copy batch uploads.
    finish_copy_pool: Vec<Arc<Vec<u8>>>,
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
        if dirtied.len() <= 1 {
            #[allow(clippy::iter_with_drain)]
            for buffer in dirtied.drain(..) {
                if let Some(buffer) = buffer.upgrade() {
                    buffer.sync_bda_dirty();
                }
            }
        } else {
            // Collect live BDA-exposed buffers and their tracked dirty spans first
            // so when >= 2 buffers have tracked dirty spans we coalesce all tracking
            // reprotects through one shared `ReprotectBatch` before uploading.
            let mut live: Vec<(Arc<Buffer>, BdaTrackedDirtySpans)> =
                Vec::with_capacity(dirtied.len());
            let mut tracked_buf_count = 0usize;
            #[allow(clippy::iter_with_drain)]
            for weak in dirtied.drain(..) {
                if let Some((buffer, tracked)) = weak
                    .upgrade()
                    .and_then(|b| b.take_bda_dirty_tracked().map(|t| (b, t)))
                {
                    if !tracked.is_empty() {
                        tracked_buf_count += 1;
                    }
                    live.push((buffer, tracked));
                }
            }
            if tracked_buf_count >= 2 {
                let mut runs = SYNC_BATCH_RUNS_SCRATCH.take();
                runs.clear();
                let mut reprotects = ReprotectBatch::new();
                for (index, (buffer, tracked)) in live.iter().enumerate() {
                    for &(start, end) in tracked.as_slice() {
                        buffer.find_modified(
                            start,
                            end - start,
                            false,
                            &mut reprotects,
                            &mut |run| {
                                runs.push((index, run));
                            },
                        );
                    }
                }
                // Release tracking lock and apply all coalesced reprotects before uploading.
                drop(reprotects);

                let mut rest = runs.as_slice();
                for (index, (buffer, _)) in live.iter().enumerate() {
                    let count = rest.iter().take_while(|(owner, _)| *owner == index).count();
                    let (own, others) = rest.split_at(count);
                    rest = others;
                    if !own.is_empty() {
                        buffer
                            .whole_clean_probe_seq
                            .store(i32::MIN, Ordering::Release);
                        let _ = buffer.load_modified(false, |load| {
                            for (_, run) in own {
                                load(run.address, run.size, run.was_volatile);
                            }
                        });
                    }
                    buffer.sync_inline_dirty_only(buffer.address, buffer.size());
                }
                runs.clear();
                if runs.capacity() <= 4096 {
                    SYNC_BATCH_RUNS_SCRATCH.set(runs);
                }
            } else {
                for (buffer, tracked) in &live {
                    for &(start, end) in tracked.as_slice() {
                        let _ = buffer.synchronize_memory_inner(start, end - start, false, false);
                    }
                    buffer.sync_inline_dirty_only(buffer.address, buffer.size());
                }
            }
        }
        // Hand the allocation back for the next batch.
        let mut buffers = self.buffers.lock();
        if buffers.is_empty() {
            *buffers = dirtied;
        }
    }

    /// Upload what the guest wrote to the exposed buffers, as reported by write
    /// tracking or found by comparing volatile pages. To be called once per sequence.
    ///
    /// Buffers that nobody writes to are not looked at, however many there are: they
    /// are only added once one of their pages becomes dirty.
    pub fn sync_tracked(&self, sequence_number: i32) {
        let start = ext_flush_diag_enabled().then(std::time::Instant::now);
        let search = self
            .searches
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1);
        // As in `drain`, the lock is not held while uploading.
        let mut queued = std::mem::take(&mut *self.tracked.lock());
        let visited = queued.len();
        if visited == 0 {
            if let Some(start) = start {
                BDA_SEARCHES.fetch_add(1, Ordering::Relaxed);
                let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
                BDA_SEARCH_NS.fetch_add(ns, Ordering::Relaxed);
            }
            return;
        }
        let SearchScratch {
            mut buffers,
            mut runs,
            mut prehash,
            mut pending_demotions,
            mut reprotect_scratch,
            mut finish_slices,
            mut finish_active,
            mut finish_results,
            mut finish_copy_pool,
        } = std::mem::take(&mut *self.scratch.lock());
        // Preserve `queued`'s allocation capacity so `sync_tracked_batch`
        // refills and returns it to `self.tracked` without reallocating.
        #[allow(clippy::iter_with_drain)]
        buffers.extend(queued.drain(..).filter_map(|weak| {
            let arc = weak.upgrade()?;
            if !arc.is_bda_exposed() {
                arc.bda_tracked_queued.store(false, Ordering::SeqCst);
                return None;
            }
            Some((arc, weak))
        }));
        // Has pages next to each other end up in the same batch.
        if !buffers.is_sorted_by_key(|(buffer, _)| buffer.address) {
            buffers.sort_unstable_by_key(|(buffer, _)| buffer.address);
        }
        for buffers in buffers.chunks_mut(BDA_SEARCH_BATCH) {
            Self::sync_tracked_batch(
                buffers,
                sequence_number,
                search,
                &mut runs,
                &mut prehash,
                &mut pending_demotions,
                &mut reprotect_scratch,
                &mut finish_slices,
                &mut finish_active,
                &mut finish_results,
                &mut finish_copy_pool,
                &mut queued,
            );
        }
        // Not under the lock, as this may drop the last reference to a buffer.
        buffers.clear();
        runs.clear();
        prehash.chunks.clear();
        prehash.worker_groups.clear();
        prehash.run_meta.clear();
        prehash.recycle_active_copy_buf();
        pending_demotions.clear();
        reprotect_scratch.clear();
        finish_slices.clear();
        finish_active.clear();
        for res in &mut finish_results {
            res.reset_into(&mut finish_copy_pool);
        }
        *self.scratch.lock() = SearchScratch {
            buffers,
            runs,
            prehash,
            pending_demotions,
            reprotect_scratch,
            finish_slices,
            finish_active,
            finish_results,
            finish_copy_pool,
        };
        {
            let mut tracked = self.tracked.lock();
            queued.append(&mut tracked);
            *tracked = queued;
        }
        if let Some(start) = start {
            BDA_SEARCHES.fetch_add(1, Ordering::Relaxed);
            BDA_SEARCH_VISITS.fetch_add(visited as u64, Ordering::Relaxed);
            let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
            BDA_SEARCH_NS.fetch_add(ns, Ordering::Relaxed);
        }
    }

    /// [`Self::sync_tracked`] of some of the buffers. Those that stay in the queue are
    /// added to `kept`.
    ///
    /// The dirty pages of all of them are write-protected at once before any are
    /// uploaded. Most buffers only have a few, so that doing it for one after the
    /// other takes about as many OS calls as there are pages.
    /// Schedules and executes parallel read-only pre-hashing and parallel
    /// copy-and-hash across [`BdaHashPool`] workers for `runs`, returning `true`
    /// when `prehash` was populated for this batch.
    fn prehash_batch(
        buffers: &[(Arc<Buffer>, Weak<Buffer>)],
        runs: &[(usize, ModifiedRun)],
        prehash: &mut PrehashScratch,
        diag: bool,
    ) -> bool {
        prehash.chunks.clear();
        prehash.run_meta.clear();
        prehash.recycle_active_copy_buf();
        let mut total_pages = 0usize;
        let mut total_copy_bytes = 0usize;
        for &(owner, run) in runs {
            let mut meta = PrehashRunMeta::default();
            let buf = &buffers[owner].0;
            if buf.is_bda_exposed() {
                let clamped_start = run.address.max(buf.address);
                let max_sz = (buf.address + buf.size()).saturating_sub(clamped_start);
                let clamped_sz = run.size.min(max_sz);
                if clamped_sz >= PAGE_SIZE && (clamped_start & PAGE_MASK) == 0 {
                    // Skip pre-copying and pre-hashing any run overlapping active
                    // GPU-modified ranges or in-flight async readbacks so
                    // `finish_bda_tracked -> exclude_modified_regions` waits for
                    // write-backs to land in guest RAM instead of uploading stale
                    // pre-write-back bytes captured before `in_flight.wait()`.
                    let guest_stale = buf.has_modified_ranges.load(Ordering::Acquire)
                        && buf
                            .modified_ranges
                            .get()
                            .is_some_and(|ranges| ranges.is_guest_stale(clamped_start, clamped_sz));
                    if !guest_stale {
                        let page_count = (clamped_sz >> 12) as usize;
                        let has_hashes = buf.has_volatile_hashes.load(Ordering::Acquire);
                        let want_copy_and_hash = if run.was_volatile {
                            !has_hashes || buf.volatile_changes_likely.load(Ordering::Relaxed)
                        } else {
                            page_count >= BDA_PREHASH_NON_VOLATILE_MIN_PAGES
                                && clamped_sz <= MAX_HASHED_UPLOAD_SIZE
                        };
                        if want_copy_and_hash {
                            let copy_bytes = page_count * (PAGE_SIZE as usize);
                            if total_copy_bytes.saturating_add(copy_bytes)
                                <= BDA_PREHASH_COPY_MAX_BYTES
                            {
                                let out_offset = total_pages;
                                let copy_base_off = total_copy_bytes;
                                total_pages += page_count;
                                total_copy_bytes += copy_bytes;
                                meta = PrehashRunMeta {
                                    start_addr: clamped_start,
                                    page_count,
                                    out_offset,
                                    copy_byte_offset: copy_base_off,
                                };
                            } else if run.was_volatile && has_hashes {
                                // Copy budget exhausted: fall back to read-only hash-only
                                // pre-hashing instead of dropping the run from the pool.
                                let out_offset = total_pages;
                                total_pages += page_count;
                                meta = PrehashRunMeta {
                                    start_addr: clamped_start,
                                    page_count,
                                    out_offset,
                                    copy_byte_offset: usize::MAX,
                                };
                            }
                        } else if run.was_volatile && has_hashes {
                            let out_offset = total_pages;
                            total_pages += page_count;
                            meta = PrehashRunMeta {
                                start_addr: clamped_start,
                                page_count,
                                out_offset,
                                copy_byte_offset: usize::MAX,
                            };
                        }
                    }
                }
            }
            prehash.run_meta.push(meta);
        }

        if total_pages < BDA_PREHASH_MIN_PAGES {
            return false;
        }
        let pool = bda_hash_pool();
        let workers = pool.worker_count.saturating_add(1);
        let chunk_pages = (total_pages / workers).clamp(8, BDA_PREHASH_CHUNK_PAGES);
        for (&(owner, run), &meta) in runs.iter().zip(prehash.run_meta.iter()) {
            if meta.page_count == 0 {
                continue;
            }
            let copy_base_off =
                (meta.copy_byte_offset != usize::MAX).then_some(meta.copy_byte_offset);
            Self::push_prehash_chunks(
                &mut prehash.chunks,
                owner,
                meta.start_addr,
                meta.page_count,
                meta.out_offset,
                copy_base_off,
                run.was_volatile,
                chunk_pages,
            );
        }
        Self::build_prehash_worker_groups(&prehash.chunks, chunk_pages, &mut prehash.worker_groups);
        if prehash.worker_groups.len() <= 1 || pool.worker_count == 0 {
            return false;
        }
        prehash.ensure_hash_capacity(total_pages);
        let hoisted_backing = buffers.first().and_then(|(b, _)| {
            let (base, backing_size) =
                PhysicalMemoryOps::backing_host_info(b.physical_memory.as_ref())?;
            (base != 0).then_some((Arc::as_ptr(&b.physical_memory) as usize, base, backing_size))
        });
        let mut copy_arc =
            (total_copy_bytes > 0).then(|| prehash.take_or_alloc_copy_buf(total_copy_bytes));
        let copy_buf_ptr = DisjointCopyBuf(
            copy_arc
                .as_mut()
                .and_then(Arc::get_mut)
                .map_or(std::ptr::null_mut(), Vec::as_mut_ptr),
        );
        let chunks = prehash.chunks.as_slice();
        let worker_groups = prehash.worker_groups.as_slice();
        let lo = &prehash.lo[..total_pages];
        let hi = &prehash.hi[..total_pages];
        let ok = &prehash.ok[..total_pages];
        pool.parallel_for(worker_groups.len(), &|grp_idx| {
            let (g0, g1) = worker_groups[grp_idx];
            for &chunk in &chunks[g0..g1] {
                Self::run_prehash_chunk(buffers, chunk, lo, hi, ok, copy_buf_ptr, hoisted_backing);
            }
        });
        // Freeze the uniquely populated `Arc<Vec<u8>>` for zero-copy read-only
        // batch uploads only after every `BdaHashPool` worker has joined.
        prehash.active_copy_buf = copy_arc;
        if diag {
            BDA_PREHASH_PAGES.fetch_add(total_pages as u64, Ordering::Relaxed);
        }
        true
    }

    #[inline]
    fn build_prehash_worker_groups(
        chunks: &[PrehashChunk],
        max_pages: usize,
        out: &mut Vec<(usize, usize)>,
    ) {
        out.clear();
        let mut grp_start = 0usize;
        let mut grp_pages = 0usize;
        for (idx, chunk) in chunks.iter().enumerate() {
            if grp_pages != 0 && grp_pages + chunk.page_count > max_pages {
                out.push((grp_start, idx));
                grp_start = idx;
                grp_pages = 0;
            }
            grp_pages += chunk.page_count;
        }
        if grp_pages != 0 {
            out.push((grp_start, chunks.len()));
        }
    }

    #[inline]
    fn push_prehash_chunks(
        chunks: &mut Vec<PrehashChunk>,
        owner: usize,
        start_addr: u64,
        page_count: usize,
        out_offset: usize,
        copy_base_off: Option<usize>,
        was_volatile: bool,
        chunk_pages_max: usize,
    ) {
        let mut p = 0usize;
        while p < page_count {
            let chunk_pages = (page_count - p).min(chunk_pages_max);
            chunks.push(PrehashChunk {
                owner,
                start_addr: start_addr + (p as u64) * PAGE_SIZE,
                page_count: chunk_pages,
                out_offset: out_offset + p,
                copy_byte_offset: copy_base_off
                    .map_or(usize::MAX, |base| base + p * (PAGE_SIZE as usize)),
                was_volatile,
            });
            p += chunk_pages;
        }
    }

    /// Resolves a contiguous linear-DRAM backing word slice using the
    /// batch-hoisted `(phys_ptr, base, backing_size)` tuple without repeating
    /// virtual `backing_host_info()` calls per chunk.
    #[inline]
    fn resolve_hoisted_backing_words(
        phys: &PhysicalMemory,
        hoisted_backing: Option<(usize, usize, usize)>,
        start_addr: u64,
        page_count: usize,
    ) -> Option<&[AtomicU64]> {
        let (ref_phys_ptr, base, backing_size) = hoisted_backing?;
        if std::ptr::from_ref(phys) as usize != ref_phys_ptr || page_count == 0 {
            return None;
        }
        let total_bytes = page_count * (PAGE_SIZE as usize);
        let backing_start = PhysicalMemoryOps::translate_to_backing_pa(phys, start_addr)?;
        for p in 1..page_count {
            let page_addr = start_addr + (p as u64) * PAGE_SIZE;
            let expected = backing_start.checked_add((p as u64) * PAGE_SIZE)?;
            if PhysicalMemoryOps::translate_to_backing_pa(phys, page_addr)? != expected {
                return None;
            }
        }
        let offset = usize::try_from(backing_start).ok()?;
        if offset.checked_add(total_bytes)? > backing_size {
            return None;
        }
        let words = (base + offset) as *const AtomicU64;
        if !words.is_aligned() {
            return None;
        }
        // SAFETY: `words` is 8-byte aligned, every page in `[start_addr, start_addr + total_bytes)`
        // was verified mapped and contiguous in the live unprotected linear-DRAM
        // backing view owned by `phys`, and relaxed/SIMD loads tolerate concurrent guest writes.
        Some(unsafe { std::slice::from_raw_parts(words, total_bytes / 8) })
    }

    #[inline]
    fn run_prehash_chunk(
        buffers: &[(Arc<Buffer>, Weak<Buffer>)],
        chunk: PrehashChunk,
        lo: &[AtomicU64],
        hi: &[AtomicU64],
        ok: &[AtomicU8],
        copy_buf_ptr: DisjointCopyBuf,
        hoisted_backing: Option<(usize, usize, usize)>,
    ) {
        let buf = &buffers[chunk.owner].0;
        let phys = &buf.physical_memory;
        let total_bytes = chunk.page_count * (PAGE_SIZE as usize);
        if chunk.copy_byte_offset == usize::MAX {
            let mut hashed_all = false;
            if let Some(all_words) = Self::resolve_hoisted_backing_words(
                phys.as_ref(),
                hoisted_backing,
                chunk.start_addr,
                chunk.page_count,
            ) {
                for p in 0..chunk.page_count {
                    let w0 = p * 512;
                    let (h0, h1) = hash_words_128(&all_words[w0..w0 + 512]);
                    let dst = chunk.out_offset + p;
                    lo[dst].store(h0, Ordering::Relaxed);
                    hi[dst].store(h1, Ordering::Relaxed);
                    ok[dst].store(1, Ordering::Relaxed);
                }
                hashed_all = true;
            } else if phys
                .with_backing_slice(chunk.start_addr, total_bytes, |all_words| {
                    for p in 0..chunk.page_count {
                        let w0 = p * 512;
                        let (h0, h1) = hash_words_128(&all_words[w0..w0 + 512]);
                        let dst = chunk.out_offset + p;
                        lo[dst].store(h0, Ordering::Relaxed);
                        hi[dst].store(h1, Ordering::Relaxed);
                        ok[dst].store(1, Ordering::Relaxed);
                    }
                })
                .is_some()
            {
                hashed_all = true;
            }
            if !hashed_all {
                for p in 0..chunk.page_count {
                    let page_addr = chunk.start_addr + (p as u64) * PAGE_SIZE;
                    let dst = chunk.out_offset + p;
                    let hash_opt = Self::resolve_hoisted_backing_words(
                        phys.as_ref(),
                        hoisted_backing,
                        page_addr,
                        1,
                    )
                    .map(hash_words_128)
                    .or_else(|| {
                        phys.with_backing_slice(page_addr, PAGE_SIZE as usize, hash_words_128)
                    });
                    if let Some((h0, h1)) = hash_opt {
                        lo[dst].store(h0, Ordering::Relaxed);
                        hi[dst].store(h1, Ordering::Relaxed);
                        ok[dst].store(1, Ordering::Relaxed);
                    } else {
                        ok[dst].store(0, Ordering::Relaxed);
                    }
                }
            }
            return;
        }

        let cur_bda_epoch = buf.context.bda_write_epoch();
        let may_have_bda_writes = buf.may_hold_bda_writes();
        let fast_hashes = if chunk.was_volatile
            && buf.volatile_fast_bda_epoch_hi.load(Ordering::Acquire) == (cur_bda_epoch >> 16)
        {
            buf.volatile_fast_hashes.get()
        } else {
            None
        };
        let start_page_idx = ((chunk.start_addr >> 12) - (buf.address >> 12)) as usize;
        // SAFETY: Each chunk owns a strictly disjoint, in-bounds byte range
        // `[copy_byte_offset .. copy_byte_offset + total_bytes)` inside
        // `prehash.copy_buf` (`total_copy_bytes <= copy_buf.len()`), and
        // `parallel_for` executes each chunk at most once.
        let dst_bytes = unsafe {
            std::slice::from_raw_parts_mut(copy_buf_ptr.0.add(chunk.copy_byte_offset), total_bytes)
        };
        let process_page_words = |p: usize, page_words: &[AtomicU64], page_dst: &mut [u8]| {
            let dst = chunk.out_offset + p;
            let fast_tag = fast_hashes
                .and_then(|fh| fh.get(start_page_idx + p))
                .map_or(0, |slot| slot.load(Ordering::Acquire));
            if fast_tag != 0 {
                let (h0, h1) = hash_words_128(page_words);
                if Buffer::fast_hash_tag_matches(fast_tag, h0, cur_bda_epoch, may_have_bda_writes) {
                    lo[dst].store(h0, Ordering::Relaxed);
                    hi[dst].store(h1, Ordering::Relaxed);
                    ok[dst].store(1, Ordering::Relaxed);
                    return;
                }
            }
            let (h0, h1) = copy_and_hash_128(page_words, page_dst);
            lo[dst].store(h0, Ordering::Relaxed);
            hi[dst].store(h1, Ordering::Relaxed);
            ok[dst].store(2, Ordering::Relaxed);
        };

        let mut copied_all = false;
        if let Some(all_words) = Self::resolve_hoisted_backing_words(
            phys.as_ref(),
            hoisted_backing,
            chunk.start_addr,
            chunk.page_count,
        ) {
            for p in 0..chunk.page_count {
                let w0 = p * 512;
                let b0 = p * (PAGE_SIZE as usize);
                process_page_words(
                    p,
                    &all_words[w0..w0 + 512],
                    &mut dst_bytes[b0..b0 + PAGE_SIZE as usize],
                );
            }
            copied_all = true;
        } else if phys
            .with_backing_slice(chunk.start_addr, total_bytes, |all_words| {
                for p in 0..chunk.page_count {
                    let w0 = p * 512;
                    let b0 = p * (PAGE_SIZE as usize);
                    process_page_words(
                        p,
                        &all_words[w0..w0 + 512],
                        &mut dst_bytes[b0..b0 + PAGE_SIZE as usize],
                    );
                }
            })
            .is_some()
        {
            copied_all = true;
        }
        if !copied_all {
            for p in 0..chunk.page_count {
                let page_addr = chunk.start_addr + (p as u64) * PAGE_SIZE;
                let b0 = p * (PAGE_SIZE as usize);
                let page_dst = &mut dst_bytes[b0..b0 + PAGE_SIZE as usize];
                if let Some(page_words) = Self::resolve_hoisted_backing_words(
                    phys.as_ref(),
                    hoisted_backing,
                    page_addr,
                    1,
                ) {
                    process_page_words(p, page_words, page_dst);
                } else if phys
                    .with_backing_slice(page_addr, PAGE_SIZE as usize, |words| {
                        process_page_words(p, words, page_dst);
                    })
                    .is_none()
                {
                    phys.read_bytes(page_addr, page_dst);
                    let (h0, h1) = hash_bytes_128(page_dst);
                    let dst = chunk.out_offset + p;
                    lo[dst].store(h0, Ordering::Relaxed);
                    hi[dst].store(h1, Ordering::Relaxed);
                    ok[dst].store(2, Ordering::Relaxed);
                }
            }
        }
    }

    /// Coalesces volatile-page demotions across all buffers in
    /// `pending_demotions` into a single `ReprotectBatch`, pre-hashes large
    /// post-demotion re-check batches in parallel on [`BdaHashPool`], then runs
    /// post-demotion re-checks and finalizes queue membership.
    fn apply_batched_demotions(
        buffers: &mut [(Arc<Buffer>, Weak<Buffer>)],
        pending_demotions: &mut Vec<PendingDemotion>,
        prehash: &mut PrehashScratch,
        reprotect_scratch: &mut Vec<ReprotectUpdate>,
        kept: &mut Vec<Weak<Buffer>>,
        diag: bool,
    ) {
        let mut prepared: Vec<PreparedDemotion> = Vec::with_capacity(pending_demotions.len());
        for entry in pending_demotions.drain(..) {
            let buf = &buffers[entry.owner].0;
            if let Some(prep) =
                buf.prepare_findings_for_demotion(entry.owner, entry.findings, entry.any_volatile)
            {
                prepared.push(prep);
            } else if buf.finalize_bda_tracked(false, entry.any_volatile, false) {
                kept.push(std::mem::take(&mut buffers[entry.owner].1));
            }
        }
        if prepared.is_empty() {
            return;
        }
        let mut actual_demoted: Vec<Vec<usize>> = Vec::with_capacity(prepared.len());
        for prep in &prepared {
            let buf = &buffers[prep.owner].0;
            if buf.memory_tracking_granular.is_some() {
                actual_demoted.push(Vec::new());
            } else {
                let tracking = buf.memory_tracking.as_ref();
                let mut d = prep.demoted_req.clone();
                d.retain(|&page| page == 0 && tracking.is_some_and(RegionHandle::demote_volatile));
                actual_demoted.push(d);
            }
        }
        {
            let mut demote_batch = ReprotectBatch::with_pending(std::mem::take(reprotect_scratch));
            for (idx, prep) in prepared.iter().enumerate() {
                if let Some(ref granular) = buffers[prep.owner].0.memory_tracking_granular {
                    actual_demoted[idx] = granular
                        .demote_volatile_pages_deferred(&prep.demoted_req, &mut demote_batch);
                }
            }
            // Flushes OS reprotects, releases `tracking_lock`, and recycles `Vec` capacity.
            *reprotect_scratch = demote_batch.into_pending();
        }
        // Collect merged post-demotion re-check spans after OS write protection
        // is active, then pre-hash them in parallel on `BdaHashPool` when large.
        // Settled `demoted_frame` timestamps are deferred to the re-check pass so
        // each buffer acquires `volatile_page_hashes` once instead of per span.
        let mut demote_spans: Vec<(usize, u64, u64)> = Vec::new();
        let mut span_counts: Vec<usize> = Vec::with_capacity(prepared.len());
        let mut total_demoted_pages = 0usize;
        for (prep, demoted) in prepared.iter_mut().zip(actual_demoted) {
            let buf = &buffers[prep.owner].0;
            if ext_flush_diag_enabled() {
                PAGES_DEMOTED.fetch_add(demoted.len() as u64, Ordering::Relaxed);
            }
            if !prep.settled.is_empty() {
                prep.settled
                    .retain(|page| demoted.binary_search(page).is_ok());
            }
            let spans = demoted
                .into_iter()
                .map(|page| (buf.address + page as u64 * PAGE_SIZE, PAGE_SIZE))
                .collect();
            let merged = merge_spans(spans);
            span_counts.push(merged.len());
            for (addr, sz) in merged {
                buf.clear_volatile_verified_cpu_gen_range(addr, sz);
                total_demoted_pages += (sz >> 12) as usize;
                demote_spans.push((prep.owner, addr, sz));
            }
        }
        let has_demote_prehash = if total_demoted_pages >= BDA_DEMOTE_PREHASH_MIN_PAGES {
            prehash.chunks.clear();
            prehash.run_meta.clear();
            let pool = bda_hash_pool();
            let workers = pool.worker_count.saturating_add(1);
            let chunk_pages = (total_demoted_pages / workers).clamp(4, BDA_PREHASH_CHUNK_PAGES);
            let mut out_offset = 0usize;
            for &(owner, addr, sz) in &demote_spans {
                let buf = &buffers[owner].0;
                let clamped_start = addr.max(buf.address);
                let max_sz = (buf.address + buf.size()).saturating_sub(clamped_start);
                let clamped_sz = sz.min(max_sz);
                let mut meta = PrehashRunMeta::default();
                if clamped_sz >= PAGE_SIZE && (clamped_start & PAGE_MASK) == 0 {
                    let guest_stale = buf.has_modified_ranges.load(Ordering::Acquire)
                        && buf
                            .modified_ranges
                            .get()
                            .is_some_and(|ranges| ranges.is_guest_stale(clamped_start, clamped_sz));
                    if !guest_stale {
                        let page_count = (clamped_sz >> 12) as usize;
                        meta = PrehashRunMeta {
                            start_addr: clamped_start,
                            page_count,
                            out_offset,
                            copy_byte_offset: usize::MAX,
                        };
                        Self::push_prehash_chunks(
                            &mut prehash.chunks,
                            owner,
                            clamped_start,
                            page_count,
                            out_offset,
                            None,
                            true,
                            chunk_pages,
                        );
                        out_offset += page_count;
                    }
                }
                prehash.run_meta.push(meta);
            }
            Self::build_prehash_worker_groups(
                &prehash.chunks,
                chunk_pages,
                &mut prehash.worker_groups,
            );
            if out_offset >= BDA_DEMOTE_PREHASH_MIN_PAGES
                && pool.worker_count > 0
                && prehash.worker_groups.len() > 1
            {
                prehash.ensure_hash_capacity(out_offset);
                let hoisted_backing = buffers.first().and_then(|(b, _)| {
                    let (base, backing_size) =
                        PhysicalMemoryOps::backing_host_info(b.physical_memory.as_ref())?;
                    (base != 0).then_some((
                        Arc::as_ptr(&b.physical_memory) as usize,
                        base,
                        backing_size,
                    ))
                });
                let chunks = prehash.chunks.as_slice();
                let worker_groups = prehash.worker_groups.as_slice();
                let lo = &prehash.lo[..out_offset];
                let hi = &prehash.hi[..out_offset];
                let ok = &prehash.ok[..out_offset];
                let copy_buf_ptr = DisjointCopyBuf(std::ptr::null_mut());
                pool.parallel_for(worker_groups.len(), &|grp_idx| {
                    let (g0, g1) = worker_groups[grp_idx];
                    for &chunk in &chunks[g0..g1] {
                        Self::run_prehash_chunk(
                            buffers,
                            chunk,
                            lo,
                            hi,
                            ok,
                            copy_buf_ptr,
                            hoisted_backing,
                        );
                    }
                });
                if diag {
                    BDA_PREHASH_PAGES.fetch_add(out_offset as u64, Ordering::Relaxed);
                }
                true
            } else {
                false
            }
        } else {
            false
        };
        let mut span_cursor = 0usize;
        for (prep, span_len) in prepared.into_iter().zip(span_counts) {
            let buf = &buffers[prep.owner].0;
            let buf_spans = &demote_spans[span_cursor..span_cursor + span_len];
            buf.complete_batched_demotion_spans(&prep.settled, buf_spans, |local_idx| {
                if has_demote_prehash {
                    prehash.run_slice(prehash.run_meta[span_cursor + local_idx])
                } else {
                    None
                }
            });
            span_cursor += span_len;
            if buf.finalize_bda_tracked(false, prep.any_volatile, prep.any_demoted) {
                kept.push(std::mem::take(&mut buffers[prep.owner].1));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sync_tracked_batch(
        buffers: &mut [(Arc<Buffer>, Weak<Buffer>)],
        sequence_number: i32,
        search: u32,
        runs: &mut Vec<(usize, ModifiedRun)>,
        prehash: &mut PrehashScratch,
        pending_demotions: &mut Vec<PendingDemotion>,
        reprotect_scratch: &mut Vec<ReprotectUpdate>,
        finish_slices: &mut Vec<(usize, usize)>,
        finish_active: &mut Vec<usize>,
        finish_results: &mut Vec<ParallelFinishResult>,
        finish_copy_pool: &mut Vec<Arc<Vec<u8>>>,
        kept: &mut Vec<Weak<Buffer>>,
    ) {
        let diag = ext_flush_diag_enabled();
        let t_find = diag.then(std::time::Instant::now);
        runs.clear();
        pending_demotions.clear();
        let mut reprotects = ReprotectBatch::with_pending(std::mem::take(reprotect_scratch));
        for (index, (buffer, _)) in buffers.iter().enumerate() {
            buffer.find_bda_tracked(sequence_number, search, &mut reprotects, &mut |run| {
                runs.push((index, run));
            });
        }
        // Guest writes are reported again from here on, so the pages may be read. This
        // also releases the tracking lock and recycles the pending-updates buffer.
        *reprotect_scratch = reprotects.into_pending();
        if let Some(t) = t_find {
            BDA_FIND_NS.fetch_add(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
        }

        let t_prehash = diag.then(std::time::Instant::now);
        let has_prehash = Self::prehash_batch(buffers, runs, prehash, diag);
        if let Some(t) = t_prehash {
            BDA_PREHASH_NS.fetch_add(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
        }

        let t_finish = diag.then(std::time::Instant::now);
        let mut own_empty_cnt = 0u64;
        let worker_count = bda_hash_pool().worker_count;
        let has_workers = worker_count > 0;
        let (min_active, min_pages) = if worker_count <= 3 {
            (
                BDA_PARALLEL_FINISH_SMALL_HOST_MIN_ACTIVE,
                BDA_PARALLEL_FINISH_SMALL_HOST_MIN_PAGES,
            )
        } else {
            (
                BDA_PARALLEL_FINISH_MIN_ACTIVE,
                BDA_PARALLEL_FINISH_MIN_PAGES,
            )
        };
        let use_parallel_finish = if runs.is_empty() {
            false
        } else {
            finish_slices.clear();
            finish_active.clear();
            let mut cursor = 0usize;
            let mut total_run_pages = 0usize;
            for index in 0..buffers.len() {
                let start = cursor;
                while cursor < runs.len() && runs[cursor].0 == index {
                    total_run_pages +=
                        (runs[cursor].1.size.saturating_add(PAGE_MASK) >> 12) as usize;
                    cursor += 1;
                }
                finish_slices.push((start, cursor));
                if cursor == start {
                    own_empty_cnt += 1;
                } else {
                    finish_active.push(index);
                }
            }
            has_workers && (finish_active.len() >= min_active || total_run_pages >= min_pages)
        };

        if use_parallel_finish {
            if finish_results.len() < buffers.len() {
                finish_results.resize_with(buffers.len(), ParallelFinishResult::default);
            }
            for &owner in finish_active.as_slice() {
                let res = &mut finish_results[owner];
                res.reset_into(finish_copy_pool);
                let (r_start, r_end) = finish_slices[owner];
                let needs_copy_arc = !has_prehash
                    || (r_start..r_end)
                        .any(|idx| prehash.run_meta[idx].copy_byte_offset == usize::MAX);
                if needs_copy_arc {
                    res.copied_arc = take_idle_finish_copy_arc(finish_copy_pool);
                }
            }
            let copy_budget = AtomicUsize::new(0);
            let copy_budget_ref = &copy_budget;
            let results_ptr = DisjointFinishResults(finish_results.as_mut_ptr());
            let results_ref = &results_ptr;
            let buffers_ref: &[(Arc<Buffer>, Weak<Buffer>)] = &*buffers;
            let runs_ref: &[(usize, ModifiedRun)] = runs.as_slice();
            let slices_ref: &[(usize, usize)] = finish_slices.as_slice();
            let active_ref: &[usize] = finish_active.as_slice();
            let prehash_ref: Option<&PrehashScratch> = has_prehash.then_some(&*prehash);
            let pool = bda_hash_pool();
            pool.parallel_for(active_ref.len(), &|slot| {
                let owner = active_ref[slot];
                let (r_start, r_end) = slices_ref[owner];
                let own = &runs_ref[r_start..r_end];
                let own_prehash = prehash_ref.map(|p| (p, r_start));
                let results = *results_ref;
                // SAFETY: Every `owner` in `active_ref` is unique and `< buffers.len() <= finish_results.len()`,
                // and `parallel_for` executes each `slot` at most once.
                let out = unsafe { &mut *results.0.add(owner) };
                buffers_ref[owner].0.finish_bda_tracked_parallel_check(
                    own,
                    own_prehash,
                    copy_budget_ref,
                    out,
                );
            });

            // Apply renderer uploads, overflow streaming, demotion collection,
            // and queue retention strictly sequentially on the GPU thread in
            // exact original order.
            for (index, (buffer, weak)) in buffers.iter_mut().enumerate() {
                let (r_start, r_end) = finish_slices[index];
                if r_start == r_end {
                    if buffer.finish_bda_tracked(index, &[], None, pending_demotions) {
                        kept.push(std::mem::take(weak));
                    }
                    continue;
                }
                let res = &mut finish_results[index];
                if res.handled {
                    if let Some(ref copy_arc) = prehash.active_copy_buf {
                        if !res.precopied_cpu_sync_spans.is_empty() {
                            buffer.upload_spans_owned(&res.precopied_cpu_sync_spans, copy_arc);
                        }
                        if !res.precopied_gpu_spans.is_empty() {
                            buffer.upload_spans(
                                &res.precopied_gpu_spans,
                                copy_arc.as_slice(),
                                false,
                            );
                        }
                    }
                    if let Some(ref copy_arc) = res.copied_arc {
                        if !res.copied_cpu_sync_spans.is_empty() {
                            buffer.upload_spans_owned(&res.copied_cpu_sync_spans, copy_arc);
                        }
                        if !res.copied_gpu_spans.is_empty() {
                            buffer.upload_spans(&res.copied_gpu_spans, copy_arc.as_slice(), false);
                        }
                    }
                    if !res.overflow_runs.is_empty() {
                        for &ov in &res.overflow_runs {
                            let run_prehash = if has_prehash && ov.allow_prehash {
                                prehash.run_slice(prehash.run_meta[r_start + ov.local_idx])
                            } else {
                                None
                            };
                            buffer.load_region_hashed_inner(
                                ov.address,
                                ov.size,
                                !ov.was_volatile,
                                ov.was_volatile,
                                ov.cpu_sync,
                                run_prehash,
                                &mut res.findings,
                            );
                        }
                    }
                    if !res.findings.is_empty() {
                        pending_demotions.push(PendingDemotion {
                            owner: index,
                            findings: std::mem::take(&mut res.findings),
                            any_volatile: res.any_volatile,
                        });
                    } else if buffer.finalize_bda_tracked(false, res.any_volatile, false) {
                        kept.push(std::mem::take(weak));
                    }
                    res.reset_into(finish_copy_pool);
                } else {
                    res.reset_into(finish_copy_pool);
                    let own = &runs[r_start..r_end];
                    let own_prehash = has_prehash.then_some((&*prehash, r_start));
                    if buffer.finish_bda_tracked(index, own, own_prehash, pending_demotions) {
                        kept.push(std::mem::take(weak));
                    }
                }
            }
        } else {
            own_empty_cnt = 0;
            let mut rest = runs.as_slice();
            let mut meta_offset = 0usize;
            for (index, (buffer, weak)) in buffers.iter_mut().enumerate() {
                let count = rest.iter().take_while(|(owner, _)| *owner == index).count();
                let (own, others) = rest.split_at(count);
                rest = others;
                if count == 0 {
                    own_empty_cnt += 1;
                }
                let own_prehash = if has_prehash {
                    Some((&*prehash, meta_offset))
                } else {
                    None
                };
                meta_offset += count;
                if buffer.finish_bda_tracked(index, own, own_prehash, pending_demotions) {
                    kept.push(std::mem::take(weak));
                }
            }
        }
        prehash.recycle_active_copy_buf();
        if !pending_demotions.is_empty() {
            Self::apply_batched_demotions(
                buffers,
                pending_demotions,
                prehash,
                reprotect_scratch,
                kept,
                diag,
            );
        }
        if let Some(t) = t_finish {
            BDA_FINISH_NS.fetch_add(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
            if own_empty_cnt != 0 {
                BDA_OWN_EMPTY.fetch_add(own_empty_cnt, Ordering::Relaxed);
            }
        }
    }

    /// Forget the buffers in `tracked` that do not exist anymore.
    ///
    /// Must not upgrade any of them: dropping the last reference to a buffer under the
    /// lock is not allowed.
    pub(crate) fn compact_tracked(&self) {
        self.tracked
            .lock()
            .retain(|buffer| buffer.strong_count() != 0);
    }

    /// Number of buffers that the next [`Self::sync_tracked`] is going to look at.
    #[cfg(test)]
    pub(crate) fn tracked_len(&self) -> usize {
        self.tracked.lock().len()
    }

    /// Reserve one of [`MAX_PINNED_PAGES`].
    fn try_pin_page(&self) -> bool {
        let reserved = self.pinned_pages.fetch_add(1, Ordering::Relaxed) < MAX_PINNED_PAGES;
        if !reserved {
            self.release_pinned_pages(1);
        }
        reserved
    }

    fn release_pinned_pages(&self, pages: u32) {
        self.pinned_pages.fetch_sub(pages, Ordering::Relaxed);
    }
}

/// Hand-off of [`Buffer`]s that no longer hold the same as guest memory to the BDA page
/// table, which until then has shaders read them from there.
#[derive(Default)]
pub struct BdaOverlayQueue {
    /// Lock-free mirror of `!ranges.is_empty()`.
    has_pending: AtomicBool,
    /// Physical `(start, end)` of the buffers since the last [`Self::take`].
    ranges: Mutex<Vec<(u64, u64)>>,
}

impl BdaOverlayQueue {
    /// Whether [`Self::take`] has anything to return.
    #[inline]
    #[must_use]
    pub fn has_pending(&self) -> bool {
        self.has_pending.load(Ordering::Acquire)
    }

    fn push(&self, start: u64, end: u64) {
        let mut ranges = self.ranges.lock();
        ranges.push((start, end));
        self.has_pending.store(true, Ordering::Release);
    }

    /// Physical `(start, end)` of the buffers to overlay from now on, in no particular
    /// order.
    #[must_use]
    pub fn take(&self) -> Vec<(u64, u64)> {
        let mut ranges = self.ranges.lock();
        self.has_pending.store(false, Ordering::Release);
        std::mem::take(&mut *ranges)
    }
}

/// GPU buffer. Stores vertex/index/uniform/storage data.
///
/// Manages guest-to-host memory synchronization, dirty page tracking,
/// GPU-modified range tracking, and backing memory type management.
pub struct Buffer {
    // -- Core state --
    /// Unique per-buffer identifier (`>= 1`) for lock-free dirty-bloom checks.
    uid: u64,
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
    /// Lock-free mirror indicating backing state is currently settled (either
    /// `!can_swap_backing` or `!backing_state.should_change_backing()`), so
    /// discrete GPUs hit the zero-lock repeat-write fast path in
    /// [`Self::signal_modified`] and skip redundant `record_set` writes.
    backing_settled: AtomicBool,
    /// Cached immutable `SystemMemoryType::BackendManaged` flag so
    /// [`Self::is_host_readable`] stays lock-free on Vulkan.
    is_backend_managed: bool,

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
    /// GPU-modified ranges. Lazily created on first modification (lock-free read via `OnceLock`).
    modified_ranges: OnceLock<Arc<BufferModifiedRangeList>>,

    // -- Dirty tracking --
    /// Internal sequence number for sync dedup.
    sequence_number: AtomicI32,
    /// Low 32-bit presented frame number of the most recent ungranular dirty
    /// check (`u32::MAX` before the first sync), gating `consecutive_check`
    /// to true intra-frame streaming writes.
    last_ungranular_frame: AtomicU32,
    /// Whether a sync action is registered.
    sync_action_registered: AtomicBool,
    /// Recycled `Box<BufferSyncAction>` returned by `GpuContext` after each
    /// host sync so repeated registrations do zero `malloc`/`free` and zero
    /// `Weak::clone`/`Weak::drop` atomics.
    recycled_sync_action: Mutex<Option<Box<dyn crate::synchronization::SyncActionHandler + Send>>>,
    /// Pages the GPU wrote to before any sync with a lower number than this have been
    /// protected.
    armed_sync: AtomicU64,
    /// `MultiRegionHandle::fault_disarm_gen` sampled before the last
    /// `BufferSyncAction::sync_action` armed every modified range (`0` for
    /// non-granular buffers when armed, `u64::MAX` when any modified range may
    /// be unarmed).
    armed_disarm_gen: AtomicU64,
    /// `MultiRegionHandle::lift_disarm_gen` observed when `armed_contig_*` was
    /// last populated (`0` for non-granular buffers).
    armed_contig_lift_gen: AtomicU64,
    /// Page-aligned contiguous span `[start, end)` whose pages are all armed
    /// at `(armed_disarm_gen, armed_contig_lift_gen)` (`end == 0` when none/disjoint).
    armed_contig_start: AtomicU64,
    armed_contig_end: AtomicU64,
    /// Page-aligned bounding box `[start, end)` covering all armed spans
    /// (contiguous or disjoint) for O(1) clean checks (`end == 0` when empty).
    armed_bbox_start: AtomicU64,
    armed_bbox_end: AtomicU64,
    /// Lock-free mirror of whether `pending_arm_spans` is non-empty or overflowed.
    has_pending_arm_spans: AtomicBool,
    /// Incremental spans signaled outside `armed_contig` while
    /// `armed_disarm_gen` remains valid.
    pending_arm_spans: Mutex<PendingArmSpans>,
    /// Number of syncs that [`Self::snapshot_for_readback`] has copies in flight for.
    in_flight_snapshots: Arc<AtomicU32>,
    /// Whether those have been worth it.
    snapshot_throttle: Arc<SnapshotThrottle>,
    /// Highest completed sync that [`Self::write_back_retired`] had anything to write as of.
    drained_sync: AtomicU64,
    /// Completed sync at which whole-buffer [`Self::write_back_retired`]
    /// confirmed zero remaining completed spans, avoiding repeated read locks
    /// until the GPU retires a newer sync.
    no_completed_sync_at: AtomicU64,
    /// Highest sync that [`Self::snapshot_for_readback`] had any copies queued for.
    last_snapshotted_sync: AtomicU64,
    /// Highest sync that [`Self::external_flush`] got the data of for the CPU.
    last_external_flush_sync: AtomicU64,
    /// Whether this buffer has ever waited on a GPU sync in `external_flush`
    /// (such a buffer is not evicted).
    has_external_flushed: AtomicBool,
    /// Whether a guest read of GPU-written data in this buffer, or in one merged into
    /// it, ever had to wait for the GPU. The next ones most likely will as well.
    had_guest_readback: AtomicBool,
    /// Consecutive retired early write-back snapshots with no guest read.
    ///
    /// Reaching [`READBACK_UNREAD_COOLDOWN`] alongside
    /// [`READBACK_UNREAD_COOLDOWN_FRAMES`] elapsed frames clears
    /// `had_guest_readback` so write-only buffers stop burning speculative copies.
    unread_snapshots: AtomicU32,
    /// Presented frame number of the most recent guest read hit on this buffer.
    ///
    /// Tracks `context.frame_number()` to gate [`READBACK_UNREAD_COOLDOWN`] by
    /// wall-frame age so high-sync-rate frames never cool down actively read buffers.
    last_guest_read_frame: AtomicU64,
    /// Same for any guest access, which includes writes to GPU-written pages. Reason
    /// enough to write results back early, but only to move small buffers to host
    /// memory (see [`prefers_host_memory`]).
    had_guest_flush_wait: AtomicBool,
    /// Number of shared-page guest waits recorded beside GPU data on this buffer;
    /// reaching [`SHARED_PAGE_WAIT_LIFT_THRESHOLD`] latches `had_guest_shared_page_wait`.
    guest_shared_page_waits: AtomicU32,
    /// Same for guest accesses to a page with GPU-written data on it, but not to the data
    /// itself.
    had_guest_shared_page_wait: AtomicBool,
    /// Same for guest writes that directly hit GPU-written bytes (not merely beside
    /// them), which stall just as hard as guest reads unless submitted and lifted early.
    had_guest_write_hit: AtomicBool,
    /// Presented frame number of the most recent [`Self::signal_modified`]
    /// (`u64::MAX` when never GPU-written), used to gate `NONE -> READ` lifts
    /// on multi-frame GPU idleness.
    last_gpu_write_frame: AtomicU64,
    /// Number of incremental arm passes completed on this granular buffer.
    incremental_arm_count: AtomicU32,
    /// Number of full arm passes completed on this granular buffer.
    full_arm_count: AtomicU32,
    /// Set once clean-page arm-ahead extended an arm span so a spurious guest
    /// fault knows to back off arm-ahead and clean up the speculative tail.
    did_arm_ahead: AtomicBool,
    /// Monotonically decaying forward-only arm-ahead backoff level into
    /// [`ARM_AHEAD_LEVEL_BYTES`] (`0 = 1 MiB`, `1 = 256 KiB`, `2 = 64 KiB`,
    /// `3 = 0`), stepping down on spurious guest faults without re-escalating.
    arm_ahead_level: AtomicU8,
    /// Whether the current backing was requested in host memory because of
    /// [`prefers_host_memory`].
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
    /// Span `(start, end)` around what [`Self::force_dirty`] left to memory tracking, as
    /// it was too far from the known-dirty region.
    far_dirty: Mutex<Option<(u64, u64)>>,
    /// Monotonic counter incremented on every [`Self::force_dirty`] call so
    /// [`BufferManager`] per-slot caches detect inline UBO/precise dirties in O(1).
    force_dirty_gen: AtomicU64,
    /// Latest `force_dirty_gen` for which every pending inline dirty span has
    /// finished uploading to the host buffer (`dirty_start == NO_DIRTY` and
    /// `in_flight_inline_uploads == 0`), allowing sibling slots sharing the
    /// same UBO arena to skip re-syncing on Pass 1 in O(1).
    synced_fdg: AtomicU64,
    /// Number of inline dirty-span uploads currently in flight outside `dirty_lock`.
    in_flight_inline_uploads: AtomicU32,
    /// Monotonic counter incremented only when [`Self::force_tracking_dirty`]
    /// marks page-table tracking dirty (not for single-span inline dirties).
    granular_fdg: AtomicU64,
    /// Per-4 KiB-page packed
    /// `(page_clean: 1) << 51 | (change_streak: 2) << 49 | (hash_cleared: 1) << 48 | (cpu_gen: u32)`
    /// tracking whether a full 4 KiB page of a volatile granular buffer was
    /// verified synchronized at `guest_cpu_write_gen` (`0` = unverified).
    /// Bit 48 (`VOLATILE_HASH_CLEARED_BIT`) records that the page's full-4 KiB
    /// hash was evicted from `volatile_page_hashes` by hash-free streaming,
    /// letting repeated streaming uploads skip `volatile_page_hashes.lock()`
    /// completely. Bits `49..51` (`VOLATILE_STREAK_MASK`) store the 2-bit
    /// per-page consecutive-change streak (`0..=3`) driving per-page streaming
    /// (`streak >= 2`) and single-pass `copy_and_hash_128` (`streak >= 1`).
    /// Bit 51 (`VOLATILE_PAGE_CLEAN_BIT`) marks clean write-tracked pages that
    /// were stamped alongside volatile neighbors so `CachedSlot` avoids
    /// redundant bitmap re-scans. Lazily allocated ONLY when a volatile page
    /// is verified with a non-zero `guest_cpu_write_gen`.
    volatile_page_verified_cpu_gen: OnceLock<Box<[AtomicU64]>>,
    /// Packed `(change_streak: 2) << 49 | (hash_cleared: 1) << 48 | (cpu_gen: u32)`
    /// for non-granular (`<= 4 KiB`) volatile buffers (`0` = unverified), sharing
    /// the exact bit layout of [`Self::volatile_page_verified_cpu_gen`].
    non_granular_verified_cpu_gen: AtomicU64,
    /// Bitmask of `BOUND_KIND_*` flags indicating which binding slots hold this buffer.
    bound_kinds: AtomicU8,
    /// Cached host Vulkan 64-bit buffer device address (`0` until resolved;
    /// cleared automatically in `change_backing` / `dispose_data`).
    cached_host_bda: AtomicU64,
    /// Whether shaders can reach this buffer through the BDA page table.
    bda_exposed: AtomicBool,
    /// Number of BDA page tables that count on [`Self::retain_bda_overlay`] for having
    /// the address of this buffer.
    bda_overlays: AtomicU32,
    /// `BufferContextOps::bda_write_epoch` as of when this buffer last became
    /// `bda_exposed`. Shaders did not write to it through its address before that, other
    /// than up to `withdrawn_bda_epoch`.
    exposed_bda_epoch: AtomicU64,
    /// Same as of when it last stopped being `bda_exposed` after shaders may have written
    /// to it meanwhile. They did not do so through its address after that.
    withdrawn_bda_epoch: AtomicU64,
    /// First sync number that covers all of what shaders may have written to it up to
    /// `withdrawn_bda_epoch`, or to a buffer merged into this one.
    withdrawn_sync: AtomicU64,
    /// Whether shaders may have written to this buffer through its address before it was
    /// last withdrawn, or to a buffer merged into this one, see
    /// [`Self::may_hold_bda_writes`].
    had_bda_write_exposure: AtomicBool,
    /// [`Self::last_used_frame`] as of when [`Self::host_equals_guest_memory`] last found
    /// a difference, `u64::MAX` if it did not.
    unequal_since_frame: AtomicU64,
    /// Whether this buffer, or one merged into it, was ever written to by the GPU, or by
    /// an engine in between draws. Until then it holds nothing but what the guest CPU
    /// wrote to its memory.
    has_gpu_divergence: AtomicBool,
    /// Whether any of that was more than an inline update of a uniform buffer, see
    /// [`Self::force_dirty_ubo_inline`].
    has_non_ubo_gpu_write: AtomicBool,
    /// Where to report that once it happens. Also serializes the transition with
    /// [`Self::watch_gpu_divergence`].
    divergence_watchers: Mutex<Vec<Weak<BdaOverlayQueue>>>,
    /// `BufferContextOps::bda_write_epoch` as of the last [`Self::signal_modified`].
    last_signal_bda_epoch: AtomicU64,
    /// Where to report inline dirties while `bda_exposed`. Shared with the
    /// unified granular dirty watcher so [`Self::is_whole_buffer_clean_fast`]
    /// and BDA tracked wakeups share one bitmap watcher without races.
    bda_queue: Arc<OnceLock<Arc<BdaDirtyQueue>>>,
    /// Whether this buffer currently sits in `bda_queue`.
    bda_queued: AtomicBool,
    /// Lock-free mirror of `!bda_tracked_dirty.is_empty()` so clean visits in
    /// [`Self::find_bda_tracked`] avoid locking `bda_tracked_dirty`.
    has_bda_tracked_dirty: AtomicBool,
    /// Disjoint page-aligned `(start, end)` spans whose page tracking has to be
    /// checked by the next [`Self::sync_bda_dirty`], on top of the inline dirty
    /// span.
    bda_tracked_dirty: Mutex<BdaTrackedDirtySpans>,
    /// Whether this buffer currently sits in [`BdaDirtyQueue::tracked`]. Shared with
    /// the callback that puts it there.
    bda_tracked_queued: Arc<AtomicBool>,
    /// Monotonic generation bumped by the granular dirty watcher and by
    /// [`Self::publish_force_dirty`] / [`Self::force_tracking_dirty`].
    dirty_watch_gen: Arc<AtomicU64>,
    /// Value of `dirty_watch_gen` at which `watch_dirty()` verified all pages
    /// clean and armed the watcher, enabling O(1) whole-buffer clean checks
    /// regardless of buffer size.
    clean_at_watch_gen: AtomicU64,
    /// Last sequence number at which a large (`> max_scan_bytes`) granular
    /// buffer's bitmap was probed and found dirty, preventing repeated full
    /// bitmap scans within the same sequence.
    whole_clean_probe_seq: AtomicI32,
    /// [`BdaDirtyQueue::searches`] as of the last one that looked at this buffer.
    bda_last_search: AtomicU32,
    /// Pages of this buffer that count toward [`BdaDirtyQueue::pinned_pages`].
    pinned_pages: AtomicU32,
    /// Fast atomic flag indicating `volatile_page_hashes` is non-empty so
    /// invalidation on non-volatile buffers avoids taking a lock.
    has_volatile_hashes: AtomicBool,
    /// Inclusive lower bound of page indices that may hold stored hashes in
    /// `volatile_page_hashes` (`u32::MAX` when empty), letting disjoint range
    /// invalidations skip the `volatile_page_hashes` lock in O(1).
    vh_min_page: AtomicU32,
    /// Exclusive upper bound (`max_index + 1`) of page indices that may hold
    /// stored hashes in `volatile_page_hashes` (`0` when empty).
    vh_max_page: AtomicU32,
    /// Lock-free mirror of [`VolatilePageHashes::are_changes_likely`] so
    /// [`BdaDirtyQueue::sync_tracked_batch`] skips parallel pre-hashing for
    /// buffers whose volatile checks go directly to `copy_and_hash_guest`.
    volatile_changes_likely: AtomicBool,
    /// Monotonic counter incremented whenever [`VolatilePageHashes::store`]
    /// records a new page hash, allowing [`Self::signal_modified`]'s zero-lock
    /// fast path to fire even when other parts of a large arena hold hashes.
    volatile_hash_gen: AtomicU64,
    /// Snapshot of `volatile_hash_gen` observed before the last
    /// [`Self::signal_modified`] invalidated hashes for its exact range.
    last_signal_vh_gen: AtomicU64,
    /// Lock-free per-page packed `(bda_epoch16 << 48) | hash48_nonzero` mirror
    /// of `volatile_page_hashes` for volatile UBO pages (`0` = uncached,
    /// `hash48 == 0` maps to `1`). Supports both non-BDA and BDA-exposed
    /// buffers; high 48 bits of `bda_write_epoch` are tracked by
    /// [`Self::volatile_fast_bda_epoch_hi`] so 16-bit wraparound clears the
    /// table cleanly with zero ABA.
    volatile_fast_hashes: OnceLock<Box<[AtomicU64]>>,
    /// High 48 bits (`bda_write_epoch >> 16`) valid for the 16-bit BDA epochs
    /// packed into [`Self::volatile_fast_hashes`].
    volatile_fast_bda_epoch_hi: AtomicU64,
    /// Per-page 128-bit content hashes `(len, h1, h2)` for pages that have
    /// transitioned to `volatile` tracking, skipping redundant GPU
    /// `set_buffer_data` uploads when guest RAM bytes are unchanged across
    /// `sequence_number` advances.
    volatile_page_hashes: Mutex<VolatilePageHashes>,
    /// Whether write-tracked uploads are currently checked against
    /// `volatile_page_hashes` as well.
    upload_dedup: UploadDedup,
    /// Cached external-flush callback reused across all `arm_action_spans`
    /// calls for this buffer without per-sync `Arc::new` allocation.
    external_flush_action: OnceLock<Arc<dyn Fn(u64, u64) + Send + Sync>>,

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
    /// Fast atomic counter bumped whenever a dependant virtual buffer records a
    /// GPU modification overlapping this physical buffer, cleared once
    /// [`Self::copy_from_dependant_virtual_buffers`] drains pending virtual writes.
    pending_virtual_writes: AtomicU32,
    /// Last presented frame number in which this buffer was bound or accessed.
    last_used_frame: AtomicU64,
    /// Virtual (multi-range) buffers that depend on this physical buffer.
    virtual_dependencies: RwLock<Vec<Weak<dyn VirtualBufferDependency>>>,
    /// Weak self-handle used to register sync and tracking callbacks without leaking cycles.
    self_weak: Weak<Self>,
}

// Dirty sentinel: u64::MAX means "no dirty region".
const NO_DIRTY: u64 = u64::MAX;

/// Most guest memory that is read into the per-thread scratch buffer at once.
const MAX_SYNC_SCRATCH_SIZE: usize = 1024 * 1024;

/// Most of a host buffer out of the CPU's reach that [`Buffer::host_equals_guest_memory`]
/// reads at once. Each read has the GPU copy it and waits for that, which takes far longer
/// than copying as little as a scratch buffer holds.
const MAX_VRAM_COMPARE_CHUNK: usize = 4 * 1024 * 1024;

/// Most spans that are passed to the renderer at once: as many as there are pages in a
/// full scratch buffer.
const MAX_BATCHED_SPANS: usize = MAX_SYNC_SCRATCH_SIZE / PAGE_SIZE as usize;

/// Part of the scratch buffer to be uploaded: its offset in the [`Buffer`], where it
/// starts in the scratch buffer, and its length.
type SyncSpan = (i32, usize, usize);

thread_local! {
    /// Reusable per-thread scratch buffer for guest->host buffer uploads
    /// (eliminates both per-sync heap allocations and repeated stack zeroing).
    ///
    /// Taken out for as long as it is in use, rather than borrowed: should the renderer
    /// get to upload another buffer meanwhile, that one simply allocates its own.
    static BUFFER_SYNC_SCRATCH: std::cell::RefCell<Vec<u8>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// Same for the spans of the scratch buffer that are uploaded together.
    static BUFFER_SYNC_SPANS: std::cell::RefCell<Vec<SyncSpan>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Read `len` bytes from `phys` at `addr` into a reusable thread-local scratch
/// buffer and pass the slice to `upload` (falling back to a direct `get_span`
/// only for huge `> 1 MiB` uploads so thread-local memory stays bounded).
#[inline]
fn with_sync_bytes(phys: &PhysicalMemory, addr: u64, len: usize, upload: impl FnOnce(&[u8])) {
    if len <= MAX_SYNC_SCRATCH_SIZE {
        with_sync_scratch(len, |bytes| {
            phys.read_bytes(addr, bytes);
            upload(bytes);
        });
    } else {
        let data = phys.get_span(addr, len, false);
        upload(&data);
    }
}

/// Pass `f` the scratch buffer of [`with_sync_bytes`], whatever it holds: `len` bytes
/// of it, but no more than [`MAX_SYNC_SCRATCH_SIZE`].
#[inline]
fn with_sync_scratch<R>(len: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    let len = len.min(MAX_SYNC_SCRATCH_SIZE);
    let mut buf = BUFFER_SYNC_SCRATCH.take();
    if buf.len() < len {
        buf.resize(len, 0);
    }
    let result = f(&mut buf[..len]);
    BUFFER_SYNC_SCRATCH.set(buf);
    result
}

/// Whether the guest memory at `addr` holds the same as `data`. Copies it only if it cannot
/// be read in place.
fn equals_guest_memory(phys: &PhysicalMemory, addr: u64, data: &[u8]) -> bool {
    let equals_words = |words: &[AtomicU64]| {
        let mut pairs = data.chunks_exact(8).zip(words);
        pairs.all(|(bytes, word)| bytes == word.load(Ordering::Relaxed).to_ne_bytes())
    };
    if let Some(is_equal) = phys.with_backing_slice(addr, data.len(), equals_words) {
        return is_equal;
    }
    let chunks = data.chunks(MAX_SYNC_SCRATCH_SIZE);
    (addr..)
        .step_by(MAX_SYNC_SCRATCH_SIZE)
        .zip(chunks)
        .all(|(addr, chunk)| {
            let mut is_equal = false;
            with_sync_bytes(phys, addr, chunk.len(), |bytes| is_equal = bytes == chunk);
            is_equal
        })
}

/// Merge ascending `(address, size)` spans less than a page apart.
///
/// What is between them gets copied along, which is cheaper than another copy.
fn merge_spans(spans: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (address, size) in spans {
        if let Some(last) = merged.last_mut() {
            let last_end = last.0.saturating_add(last.1);
            if address.saturating_sub(last_end) < PAGE_SIZE {
                let end = last_end.max(address.saturating_add(size));
                last.1 = end.saturating_sub(last.0);
                continue;
            }
        }
        merged.push((address, size));
    }
    merged
}

/// Extend `span` to cover `[start, end)`, along with whatever is in between.
fn widen_span(span: &mut Option<(u64, u64)>, start: u64, end: u64) {
    *span = Some(span.map_or((start, end), |(span_start, span_end)| {
        (span_start.min(start), span_end.max(end))
    }));
}

/// Maximum buffer size (`32 MiB`) eligible for automatic `HOST_MEMORY`
/// promotion on `had_guest_readback`, so a stray small readback inside a
/// large VRAM arena (`64-256 MiB`) never permanently demotes the entire
/// arena to `HOST_MEMORY` over `PCIe`.
const MAX_READBACK_HOST_PROMOTION_SIZE: u64 = 32 * 1024 * 1024;

/// Whether a buffer of `size` bytes is better off in host memory, given whether the
/// guest ever had to wait for GPU-written data in order to read it, or for any access.
///
/// The guest may never look at the data if it only wrote next to it. What the GPU then
/// has to write to host memory for nothing is limited to [`MAX_EARLY_WRITE_BACK_SIZE`].
/// Automatic host promotion on `had_guest_readback` is capped at
/// [`MAX_READBACK_HOST_PROMOTION_SIZE`] so huge VRAM arenas stay device-local.
const fn prefers_host_memory(
    had_guest_readback: bool,
    had_guest_flush_wait: bool,
    size: u64,
) -> bool {
    (had_guest_readback && size <= MAX_READBACK_HOST_PROMOTION_SIZE)
        || (had_guest_flush_wait && size <= MAX_EARLY_WRITE_BACK_SIZE)
}

/// Merge ascending `(address, size)` spans like [`merge_spans`], and select those to
/// be copied ahead of the CPU asking for them, [`MAX_EARLY_WRITE_BACK_SIZE`] in total.
///
/// Spans that do not fit are left out rather than ending the selection, so that a large
/// one does not keep the small results behind it from being copied.
fn select_early_write_backs(spans: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    let mut left = MAX_EARLY_WRITE_BACK_SIZE;
    let mut selected = merge_spans(spans);
    selected.retain(|&(_, size)| {
        let fits = size <= left;
        if fits {
            left -= size;
        }
        fits
    });
    selected
}

/// For `SharedPage` buffers whose GPU-written span exceeds `MAX_EARLY_WRITE_BACK_SIZE`,
/// only the unaligned partial head/tail 4 KiB pages (`<= 8 KiB`) can share a page with
/// guest CPU writes; snapshot just those boundary slices so read protection can be lifted early.
fn select_shared_page_boundary_write_backs(spans: &[(u64, u64)]) -> Vec<(u64, u64)> {
    const PAGE_SIZE: u64 = 4096;
    const PAGE_MASK: u64 = PAGE_SIZE - 1;
    let mut out = Vec::new();
    let mut left = MAX_EARLY_WRITE_BACK_SIZE;
    for &(start, size) in spans {
        if size == 0 {
            continue;
        }
        let end = start.saturating_add(size);
        let head_off = start & PAGE_MASK;
        let head_len = if head_off != 0 {
            (PAGE_SIZE - head_off).min(size)
        } else {
            0
        };
        if head_len != 0 && head_len <= left {
            out.push((start, head_len));
            left -= head_len;
        }
        let tail_len = end & PAGE_MASK;
        let tail_start = end - tail_len;
        if tail_len != 0 && tail_start >= start.saturating_add(head_len) && tail_len <= left {
            out.push((tail_start, tail_len));
            left -= tail_len;
        }
    }
    merge_spans(out)
}

/// Like [`select_early_write_backs`], and when `has_shared` is `true`, also
/// includes the unaligned head/tail shared-page boundary slices (`<= 8 KiB` each)
/// of any oversized span dropped by the [`MAX_EARLY_WRITE_BACK_SIZE`] budget.
fn select_early_write_backs_with_shared_boundaries(
    raw_spans: Vec<(u64, u64)>,
    has_shared: bool,
) -> Vec<(u64, u64)> {
    let raw_for_shared = has_shared.then(|| raw_spans.clone());
    let mut spans = select_early_write_backs(raw_spans);
    if let Some(ref raw_written) = raw_for_shared {
        let selected_bytes: u64 = spans.iter().map(|&(_, len)| len).sum();
        let raw_bytes: u64 = raw_written.iter().map(|&(_, len)| len).sum();
        if selected_bytes < raw_bytes {
            let mut budget = MAX_EARLY_WRITE_BACK_SIZE.saturating_sub(selected_bytes);
            if budget != 0 {
                let mut dropped = Vec::new();
                for &span in raw_written {
                    let covered = spans.iter().any(|&(s, l)| {
                        span.0 >= s && span.0.saturating_add(span.1) <= s.saturating_add(l)
                    });
                    if !covered {
                        dropped.push(span);
                    }
                }
                let mut added = false;
                for (b_start, b_len) in select_shared_page_boundary_write_backs(&dropped) {
                    if b_len <= budget {
                        spans.push((b_start, b_len));
                        budget -= b_len;
                        added = true;
                    }
                }
                if added {
                    spans.sort_unstable_by_key(|&(a, _)| a);
                    spans = merge_spans(spans);
                }
            }
        }
    }
    spans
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
        let last_guest_read_frame = base_buffers
            .iter()
            .map(|base| base.last_guest_read_frame.load(Ordering::Acquire))
            .max()
            .unwrap_or(0);
        let had_guest_flush_wait = base_buffers
            .iter()
            .any(|base| base.had_guest_flush_wait.load(Ordering::Acquire));
        let guest_shared_page_waits = base_buffers
            .iter()
            .map(|base| base.guest_shared_page_waits.load(Ordering::Acquire))
            .max()
            .unwrap_or(0);
        let had_guest_shared_page_wait = guest_shared_page_waits >= SHARED_PAGE_WAIT_LIFT_THRESHOLD
            || base_buffers
                .iter()
                .any(|base| base.had_guest_shared_page_wait.load(Ordering::Acquire));
        let had_guest_write_hit = base_buffers
            .iter()
            .any(|base| base.had_guest_write_hit.load(Ordering::Acquire));
        let last_gpu_write_frame = base_buffers
            .iter()
            .filter_map(|base| {
                let frame = base.last_gpu_write_frame.load(Ordering::Relaxed);
                (frame != u64::MAX).then_some(frame)
            })
            .max()
            .unwrap_or(u64::MAX);
        let arm_ahead_level = base_buffers
            .iter()
            .map(|base| base.arm_ahead_level.load(Ordering::Acquire))
            .max()
            .unwrap_or(0);
        let has_gpu_divergence = base_buffers.iter().any(|base| base.has_gpu_divergence());
        // The bindings of the merged buffers do not carry over, but whatever used them that
        // way is still going to.
        let has_non_ubo_gpu_write = base_buffers.iter().any(|base| {
            base.has_non_ubo_gpu_write.load(Ordering::Acquire)
                || (base.bound_kinds.load(Ordering::Acquire) & !BOUND_KIND_UBO) != 0
        });
        let had_bda_write_exposure = base_buffers.iter().any(|base| base.may_hold_bda_writes());
        // What shaders wrote to any of them only gets here with a copy that is yet to be
        // recorded, which is later than all of their own.
        let withdrawn_sync = if had_bda_write_exposure {
            context.sync_number()
        } else {
            0
        };
        // The CPU does not read sparse buffers directly, wherever they are.
        let host_backed = prefers_host_memory(
            had_guest_readback,
            had_guest_flush_wait && !sparse_compatible,
            size,
        );
        let access = backing_state.switch_access(sparse_compatible, host_backed);
        let is_backend_managed = matches!(
            system_memory_type,
            ryujinx_graphics_gal::SystemMemoryType::BackendManaged
        );
        let can_swap_backing = !matches!(
            system_memory_type,
            ryujinx_graphics_gal::SystemMemoryType::BackendManaged
                | ryujinx_graphics_gal::SystemMemoryType::UnifiedMemory
        );
        let backing_settled = !can_swap_backing || !backing_state.should_change_backing();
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
            let bda_queue: Arc<OnceLock<Arc<BdaDirtyQueue>>> = Arc::new(OnceLock::new());
            let bda_tracked_queued = Arc::new(AtomicBool::new(false));
            let dirty_watch_gen = Arc::new(AtomicU64::new(1));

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
            let subpage_handler: Arc<dyn SubPageHandler> =
                Arc::new(BufferSubPageHandler(weak.clone()));
            if let Some(ref granular) = memory_tracking_granular {
                granular.set_read_ahead(SYNC_READ_AHEAD_PAGES);
                // Uploading a page that the guest did not write to is harmless: what the
                // GPU wrote is left out. Except for what shaders wrote through the address
                // of a buffer, which nobody knows about.
                granular.set_dirty_ahead(!had_bda_write_exposure);
                let watch_gen = Arc::clone(&dirty_watch_gen);
                let watch_bda_queue = Arc::clone(&bda_queue);
                let watch_bda_queued = Arc::clone(&bda_tracked_queued);
                let watch_weak = weak.clone();
                granular.set_dirty_watcher(Arc::new(move || {
                    watch_gen.fetch_add(1, Ordering::SeqCst);
                    if let Some(queue) = watch_bda_queue.get() {
                        if !watch_bda_queued.swap(true, Ordering::SeqCst) {
                            queue.tracked.lock().push(watch_weak.clone());
                        }
                    }
                }));
                granular.register_host_flush_filter(&host_flush_filter);
                granular.register_subpage_handler(&subpage_handler);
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
                tracking.register_subpage_handler(subpage_handler);
                tracking.register_precise_action(Box::new(move |addr, sz, write| {
                    precise_weak
                        .upgrade()
                        .is_some_and(|b| b.precise_action(addr, sz, write))
                }));
            }

            Self {
                uid: NEXT_BUFFER_UID.fetch_add(1, Ordering::Relaxed),
                handle: AtomicU64::new(handle.as_raw()),
                address,
                size: AtomicU64::new(size),
                unmapped_sequence: AtomicI32::new(0),
                sparse_compatible,
                backing_state: RwLock::new(backing_state),
                can_swap_backing,
                backing_settled: AtomicBool::new(backing_settled),
                is_backend_managed,
                memory_tracking_granular,
                memory_tracking,
                use_granular,
                has_modified_ranges: AtomicBool::new(false),
                modified_ranges: OnceLock::new(),
                sequence_number: AtomicI32::new(context_clone.sequence_number().wrapping_sub(1)),
                last_ungranular_frame: AtomicU32::new(u32::MAX),
                sync_action_registered: AtomicBool::new(false),
                recycled_sync_action: Mutex::new(None),
                armed_sync: AtomicU64::new(0),
                armed_disarm_gen: AtomicU64::new(u64::MAX),
                armed_contig_lift_gen: AtomicU64::new(0),
                armed_contig_start: AtomicU64::new(u64::MAX),
                armed_contig_end: AtomicU64::new(0),
                armed_bbox_start: AtomicU64::new(u64::MAX),
                armed_bbox_end: AtomicU64::new(0),
                has_pending_arm_spans: AtomicBool::new(false),
                pending_arm_spans: Mutex::new(PendingArmSpans::default()),
                in_flight_snapshots: Arc::new(AtomicU32::new(0)),
                snapshot_throttle: Arc::new(SnapshotThrottle::new()),
                drained_sync: AtomicU64::new(0),
                no_completed_sync_at: AtomicU64::new(0),
                last_snapshotted_sync: AtomicU64::new(0),
                last_external_flush_sync: AtomicU64::new(0),
                has_external_flushed: AtomicBool::new(false),
                had_guest_readback: AtomicBool::new(had_guest_readback),
                unread_snapshots: AtomicU32::new(0),
                last_guest_read_frame: AtomicU64::new(last_guest_read_frame),
                had_guest_flush_wait: AtomicBool::new(had_guest_flush_wait),
                guest_shared_page_waits: AtomicU32::new(guest_shared_page_waits),
                had_guest_shared_page_wait: AtomicBool::new(had_guest_shared_page_wait),
                had_guest_write_hit: AtomicBool::new(had_guest_write_hit),
                last_gpu_write_frame: AtomicU64::new(last_gpu_write_frame),
                incremental_arm_count: AtomicU32::new(0),
                full_arm_count: AtomicU32::new(0),
                did_arm_ahead: AtomicBool::new(false),
                arm_ahead_level: AtomicU8::new(arm_ahead_level),
                host_backed: AtomicBool::new(host_backed),
                buffer_inherited: AtomicBool::new(false),
                reference_count: AtomicI32::new(1),
                dirty_start: AtomicU64::new(NO_DIRTY),
                dirty_end: AtomicU64::new(NO_DIRTY),
                dirty_lock: Mutex::new(()),
                far_dirty: Mutex::new(None),
                force_dirty_gen: AtomicU64::new(0),
                synced_fdg: AtomicU64::new(0),
                in_flight_inline_uploads: AtomicU32::new(0),
                granular_fdg: AtomicU64::new(0),
                volatile_page_verified_cpu_gen: OnceLock::new(),
                non_granular_verified_cpu_gen: AtomicU64::new(0),
                bound_kinds: AtomicU8::new(0),
                cached_host_bda: AtomicU64::new(0),
                bda_exposed: AtomicBool::new(false),
                bda_overlays: AtomicU32::new(0),
                exposed_bda_epoch: AtomicU64::new(0),
                withdrawn_bda_epoch: AtomicU64::new(0),
                withdrawn_sync: AtomicU64::new(withdrawn_sync),
                had_bda_write_exposure: AtomicBool::new(had_bda_write_exposure),
                unequal_since_frame: AtomicU64::new(u64::MAX),
                has_gpu_divergence: AtomicBool::new(has_gpu_divergence),
                has_non_ubo_gpu_write: AtomicBool::new(has_non_ubo_gpu_write),
                divergence_watchers: Mutex::new(Vec::new()),
                last_signal_bda_epoch: AtomicU64::new(0),
                bda_queue,
                bda_queued: AtomicBool::new(false),
                has_bda_tracked_dirty: AtomicBool::new(false),
                bda_tracked_dirty: Mutex::new(BdaTrackedDirtySpans::default()),
                bda_tracked_queued,
                dirty_watch_gen,
                clean_at_watch_gen: AtomicU64::new(0),
                whole_clean_probe_seq: AtomicI32::new(i32::MIN),
                bda_last_search: AtomicU32::new(0),
                pinned_pages: AtomicU32::new(0),
                has_volatile_hashes: AtomicBool::new(false),
                vh_min_page: AtomicU32::new(u32::MAX),
                vh_max_page: AtomicU32::new(0),
                volatile_changes_likely: AtomicBool::new(false),
                volatile_hash_gen: AtomicU64::new(0),
                last_signal_vh_gen: AtomicU64::new(u64::MAX),
                volatile_fast_hashes: OnceLock::new(),
                volatile_fast_bda_epoch_hi: AtomicU64::new(0),
                volatile_page_hashes: Mutex::new(VolatilePageHashes::default()),
                upload_dedup: UploadDedup::default(),
                external_flush_action: OnceLock::new(),
                renderer: renderer_clone,
                physical_memory: phys_clone,
                last_used_frame: AtomicU64::new(context_clone.frame_number()),
                context: context_clone,
                has_virtual_deps: AtomicBool::new(false),
                pending_virtual_writes: AtomicU32::new(0),
                virtual_dependencies: RwLock::new(Vec::new()),
                self_weak: weak.clone(),
            }
        })
    }

    // -----------------------------------------------------------------------
    // Accessors
    // -----------------------------------------------------------------------

    /// Unique per-buffer identifier (`>= 1`) for lock-free dirty-bloom checks.
    #[inline]
    #[must_use]
    pub const fn uid(&self) -> u64 {
        self.uid
    }

    /// Host buffer handle.
    #[inline]
    pub fn handle(&self) -> BufferHandle {
        BufferHandle::from_raw(self.handle.load(Ordering::Acquire))
    }

    /// Fast lock-free check for whether this buffer has been merged into a
    /// replacement buffer, evicted from `BufferCache`, or disposed.
    ///
    /// When this returns `false`, this [`Buffer`] is still the live physical
    /// entry covering `[self.address(), self.end_address())` (though its host
    /// [`Self::handle`] may have been updated in-place by
    /// [`Self::change_backing`]).
    #[inline]
    #[must_use]
    pub fn is_disposed(&self) -> bool {
        self.buffer_inherited.load(Ordering::Acquire)
            || self.reference_count.load(Ordering::Acquire) <= 0
    }

    /// Monotonic generation incremented on every [`Self::force_dirty`] call.
    #[inline]
    #[must_use]
    pub fn force_dirty_gen(&self) -> u64 {
        self.force_dirty_gen.load(Ordering::Acquire)
    }

    /// Latest [`Self::force_dirty_gen`] whose inline dirty span has finished
    /// uploading with zero remaining pending inline dirties.
    #[inline]
    #[must_use]
    pub fn synced_fdg(&self) -> u64 {
        self.synced_fdg.load(Ordering::Acquire)
    }

    /// Monotonic generation incremented only when granular/page tracking is forced dirty.
    #[inline]
    #[must_use]
    pub fn granular_fdg(&self) -> u64 {
        self.granular_fdg.load(Ordering::Acquire)
    }

    /// Monotonic counter incremented whenever a granular child handle's armed
    /// `pre_action` is consumed by a CPU fault or host access (or `0` for
    /// non-granular buffers).
    #[inline]
    #[must_use]
    pub fn granular_fault_disarm_gen(&self) -> u64 {
        self.memory_tracking_granular
            .as_ref()
            .map_or(0, MultiRegionHandle::fault_disarm_gen)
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

    /// Fast lock-free check for whether any dependant virtual buffer has
    /// recorded GPU writes overlapping this physical buffer that have not yet
    /// been copied back.
    ///
    /// Unlike [`Self::has_virtual_deps`], this stays `false` for physical arenas
    /// referenced only by read-only virtual buffers (such as stitched vertex or
    /// index buffers), keeping `BufferManager`'s Pass-1 fast path enabled.
    #[inline]
    #[must_use]
    pub fn has_pending_virtual_writes_fast(&self) -> bool {
        self.pending_virtual_writes.load(Ordering::Acquire) != 0
    }

    /// Record that a dependant virtual buffer was modified by the GPU on a range
    /// overlapping this physical buffer, invalidating cached clean slots in
    /// `BufferManager`.
    #[inline]
    pub fn note_pending_virtual_write(&self) {
        self.pending_virtual_writes.fetch_add(1, Ordering::AcqRel);
        self.publish_force_dirty();
    }

    /// Stamps `frame` as the most recent presented frame touching this buffer.
    ///
    /// The first time in each frame, this also reports it to the memory tracking, which
    /// all buffers share: any one of them in use is enough for the pages of all others
    /// to be judged by how many frames lie between the writes to them.
    #[inline]
    pub fn touch_used_frame(&self, frame: u64) {
        if self.last_used_frame.load(Ordering::Relaxed) != frame {
            self.last_used_frame.store(frame, Ordering::Relaxed);
            self.report_tracking_frame(frame as u32);
        }
    }

    /// Reports the frame that the memory tracking of this and all other buffers is
    /// checked in.
    fn report_tracking_frame(&self, frame: u32) {
        if let Some(ref granular) = self.memory_tracking_granular {
            granular.set_tracking_frame(frame);
        } else if let Some(ref tracking) = self.memory_tracking {
            tracking.set_tracking_frame(frame);
        }
    }

    /// Last presented frame in which this buffer was bound or accessed.
    #[inline]
    #[must_use]
    pub fn last_used_frame(&self) -> u64 {
        self.last_used_frame.load(Ordering::Relaxed)
    }

    /// Returns `true` when this physical buffer is clean (no GPU writes, no external
    /// readbacks, no dependent virtual buffers, non-sparse), so that creating it again
    /// from guest memory yields the same, and has no texel buffer views.
    ///
    /// Other bindings do not matter: `BufferManager` creates what is still bound again,
    /// and the BDA page table is told about every buffer that is gone.
    #[inline]
    #[must_use]
    pub fn is_safe_to_evict(&self) -> bool {
        self.is_safe_to_evict_ignoring_bda() && !self.may_hold_bda_writes()
    }

    /// [`Self::is_safe_to_evict`], provided that shaders did not write anything through
    /// the address of this buffer that guest memory lacks. See
    /// [`Self::host_equals_guest_memory`] for finding that out.
    #[inline]
    #[must_use]
    pub fn is_safe_to_evict_ignoring_bda(&self) -> bool {
        !self.sparse_compatible
            && (self.bound_kinds.load(Ordering::Acquire) & BOUND_KIND_TBO) == 0
            && !self.has_virtual_deps.load(Ordering::Acquire)
            && !self.has_modified_ranges.load(Ordering::Acquire)
            && !self.has_external_flushed.load(Ordering::Acquire)
    }

    /// First sync number after which shaders are done writing to this buffer through its
    /// address, unless [`Self::is_bda_exposed`]. 0 if they never did.
    #[inline]
    #[must_use]
    pub fn withdrawn_sync(&self) -> u64 {
        self.withdrawn_sync.load(Ordering::Acquire)
    }

    /// Whether the last [`Self::host_equals_guest_memory`] found a difference, and nobody
    /// used this buffer since.
    #[inline]
    #[must_use]
    pub fn is_known_to_differ_from_guest(&self) -> bool {
        self.unequal_since_frame.load(Ordering::Relaxed) == self.last_used_frame()
    }

    /// Whether the host buffer holds the same as guest memory, so that nothing is lost
    /// without it. Reads both, up to the first difference.
    ///
    /// Neither the GPU nor the render thread may be about to write to the buffer. The
    /// guest may do so to its memory: creating the buffer again picks that up in any case.
    #[must_use]
    pub fn host_equals_guest_memory(&self) -> bool {
        let handle = self.handle();
        let size = self.size();
        let max_chunk = if self.is_host_readable() {
            MAX_SYNC_SCRATCH_SIZE
        } else {
            MAX_VRAM_COMPARE_CHUNK
        };
        let mut offset = 0u64;
        while offset < size {
            let len = (size - offset).min(max_chunk as u64) as usize;
            let data = self
                .renderer
                .get_buffer_data_synced(handle, offset as i32, len as i32);
            // The renderer returns less than that if it fails to read the buffer.
            let is_equal = data.len() == len
                && equals_guest_memory(&self.physical_memory, self.address + offset, &data);
            if !is_equal {
                self.unequal_since_frame
                    .store(self.last_used_frame(), Ordering::Relaxed);
                return false;
            }
            offset += len as u64;
        }
        true
    }

    /// Whether everything that shaders wrote through device addresses so far is in the host
    /// buffers, going by the sync that the GPU is known to have completed.
    #[must_use]
    pub fn are_bda_writes_completed(&self) -> bool {
        let last_write = self.context.last_bda_write_sync();
        self.renderer.get_current_sync().wrapping_sub(last_write) as i64 >= 0
    }

    /// [`Self::host_equals_guest_memory`] for a buffer that shaders can still reach by its
    /// device address. Waits for them to complete, unless
    /// [`Self::are_bda_writes_completed`].
    ///
    /// Reading the buffer does not do so on its own: the renderer cannot tell which buffers
    /// those shaders write to. Returns `false` if there is no way to wait for them here.
    #[must_use]
    pub fn host_equals_guest_memory_blocking(&self) -> bool {
        if !self.are_bda_writes_completed() {
            let last_write = self.context.last_bda_write_sync();
            if !self.context.ensure_sync_created(last_write) {
                return false;
            }
            self.renderer.wait_sync(last_write);
        }
        self.host_equals_guest_memory()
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

    /// Whether this buffer should be replaced by one in host memory, because the
    /// guest reads it back, or keeps writing to its pages if it is a small one, and the
    /// backend may have placed it out of the CPU's reach, where every flush costs a
    /// GPU copy.
    ///
    /// Never the case while something refers to the backing by other means than its
    /// handle: sparse and virtual buffers, or shaders by device address. All shaders that
    /// use the buffer would go through the bus from then on, not only those that write
    /// what the guest reads back, no matter how small it is or whether the CPU caches host
    /// memory. Integrated GPUs with unified memory never move anything, as all of their
    /// buffers are already host-visible.
    fn should_move_to_host(&self) -> bool {
        self.prefers_host_memory()
            && !self.host_backed.load(Ordering::Acquire)
            && self.size() >= MIN_DEVICE_BACKED_SIZE
            && !self.has_shared_address()
            && !self.sparse_compatible
            && !self.has_virtual_deps.load(Ordering::Acquire)
            && self.backing_state.read().is_backend_managed()
    }

    /// [`prefers_host_memory`] for this buffer.
    fn prefers_host_memory(&self) -> bool {
        prefers_host_memory(
            self.had_guest_readback.load(Ordering::Acquire),
            self.had_guest_flush_wait.load(Ordering::Acquire),
            self.size(),
        )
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

    /// Gets a sub-range without touching `last_used_frame` (for callers that
    /// batch per-frame touches via `CachedSlot::touch_used_frame`).
    #[inline]
    pub fn get_range_untouched(&self, address: u64, size: u64, write: bool) -> BufferRange {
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

    /// Whether this buffer is GPU-written, guest-readback, or BDA-exposed, so
    /// speculative growth of an adjacent buffer should stop before it rather
    /// than merging it into a larger allocation.
    #[inline]
    #[must_use]
    pub(crate) fn is_gpu_write_readback_or_bda(&self) -> bool {
        self.is_bda_exposed()
            || self.had_bda_write_exposure.load(Ordering::Acquire)
            || self.has_modified_ranges.load(Ordering::Acquire)
            || self.had_guest_readback.load(Ordering::Acquire)
            || self.has_external_flushed.load(Ordering::Acquire)
    }

    /// Whether anything may refer to the backing by its device address.
    fn has_shared_address(&self) -> bool {
        self.is_bda_exposed() || self.cached_host_bda.load(Ordering::Acquire) != 0
    }

    /// Whether this buffer was never bound as anything but a uniform buffer, and holds
    /// nothing but what the guest CPU wrote, or inline uniform buffer updates did (even if
    /// overlaid in the BDA page table, as those updates have it diverge).
    fn is_pure_ubo_only(&self) -> bool {
        (self.bound_kinds.load(Ordering::Acquire) & !BOUND_KIND_UBO) == 0
            && !self.has_non_ubo_gpu_write.load(Ordering::Acquire)
            && !self.has_modified_ranges.load(Ordering::Acquire)
    }

    /// Whether this buffer (or one merged into it) has ever been written by
    /// anything beyond inline uniform buffer updates (e.g. GPU shader, DMA,
    /// `force_dirty`, or host-to-guest flush).
    #[inline]
    #[must_use]
    pub fn has_non_ubo_gpu_write(&self) -> bool {
        self.has_non_ubo_gpu_write.load(Ordering::Acquire)
    }

    /// Whether this buffer may hold anything but what the guest CPU wrote to its memory.
    #[inline]
    #[must_use]
    pub fn has_gpu_divergence(&self) -> bool {
        self.has_gpu_divergence.load(Ordering::Acquire)
    }

    /// Note that the GPU, or an engine in between draws, writes to this buffer, and have
    /// it overlaid by every BDA page table that left it out so far.
    ///
    /// Not for what lazily follows from guest CPU writes. Returns `true` the first time.
    pub fn mark_gpu_divergent(&self) -> bool {
        if self.has_gpu_divergence() {
            return false;
        }
        let mut watchers = self.divergence_watchers.lock();
        if self.has_gpu_divergence.swap(true, Ordering::AcqRel) {
            return false;
        }
        for queue in watchers.iter().filter_map(Weak::upgrade) {
            queue.push(self.address, self.end_address());
        }
        watchers.clear();
        GLOBAL_GPU_DIVERGENCE_GEN.fetch_add(1, Ordering::Release);
        true
    }

    /// [`Self::mark_gpu_divergent`] for anything but inline uniform buffer updates, which
    /// this buffer is no longer eligible for from then on.
    #[inline]
    fn mark_non_ubo_gpu_write(&self) {
        if !self.has_non_ubo_gpu_write.load(Ordering::Relaxed) {
            self.has_non_ubo_gpu_write.store(true, Ordering::Release);
        }
        self.mark_gpu_divergent();
    }

    /// Have `queue` told once this buffer diverges from guest memory. Returns `false` if
    /// it already did.
    #[must_use]
    pub fn watch_gpu_divergence(&self, queue: &Arc<BdaOverlayQueue>) -> bool {
        let mut watchers = self.divergence_watchers.lock();
        if self.has_gpu_divergence() {
            return false;
        }
        if !watchers
            .iter()
            .any(|watcher| std::ptr::eq(watcher.as_ptr(), Arc::as_ptr(queue)))
        {
            watchers.retain(|watcher| watcher.strong_count() != 0);
            watchers.push(Arc::downgrade(queue));
        }
        true
    }

    /// Whether shaders have to be given the device address of this buffer even if they
    /// can reach the guest memory behind it as well.
    ///
    /// There is no telling which buffers a shader writes to through device addresses, and
    /// bindings would not see what it wrote to guest memory. So all of them do for one that
    /// `writes_raw`, and those that it may have written to from then on.
    #[must_use]
    pub fn needs_bda_overlay(&self, writes_raw: bool) -> bool {
        self.has_gpu_divergence()
            || self.is_bda_exposed()
            || self.had_bda_write_exposure.load(Ordering::Acquire)
            || writes_raw
    }

    /// Mark this buffer reachable through the BDA page table: from now on it
    /// reports inline dirties to `queue`, starting with a check of all of it unless it is
    /// clean.
    ///
    /// Returns `false` if it was exposed already.
    pub fn expose_to_bda(&self, queue: &Arc<BdaDirtyQueue>) -> bool {
        if self.is_bda_exposed() {
            return false;
        }
        let queue = self.bda_queue.get_or_init(|| {
            self.watch_for_bda(queue);
            Arc::clone(queue)
        });
        self.bda_last_search
            .store(queue.searches.load(Ordering::Relaxed), Ordering::Relaxed);
        self.set_count_by_checks(true);
        // For good, as what shaders write from now on stays in here.
        if let Some(ref granular) = self.memory_tracking_granular {
            granular.set_dirty_ahead(false);
        }
        // Ahead of the flag, which is what makes this matter.
        self.exposed_bda_epoch
            .store(self.context.bda_write_epoch(), Ordering::Release);
        self.bda_exposed.store(true, Ordering::Release);
        // Whoever forced it dirty either did so before this, and has it found below, or
        // sees that the buffer is exposed.
        drop(self.dirty_lock.lock());
        // Most buffers are clean, and stay so. Those are reported once they are not.
        if self.has_pending_cpu_sync() || !self.watch_tracked_dirty() {
            self.bda_tracked_dirty.lock().insert_clamped(
                self.address,
                self.end_address(),
                self.address,
                self.end_address(),
            );
            self.has_bda_tracked_dirty.store(true, Ordering::Release);
            self.enqueue_bda_dirty(queue);
            // The first search finds out whether there are any dirty pages.
            if !self.bda_tracked_queued.swap(true, Ordering::SeqCst) {
                queue.tracked.lock().push(self.self_weak.clone());
            }
        }
        true
    }

    /// Have this buffer added to [`BdaDirtyQueue::tracked`] as soon as one of its
    /// pages becomes dirty, whenever [`Self::watch_tracked_dirty`] asks for it.
    fn watch_for_bda(&self, queue: &Arc<BdaDirtyQueue>) {
        if let Some(ref granular) = self.memory_tracking_granular {
            if self.page_count() > LARGE_BDA_BUFFER_PAGES {
                granular.set_volatile_threshold(LARGE_BDA_VOLATILE_THRESHOLD);
            }
            // The unified dirty watcher installed in `Buffer::new` already
            // pushes to `self.bda_queue` once initialized.
        } else if let Some(ref tracking) = self.memory_tracking {
            // Restore default volatile threshold for BDA-exposed non-granular
            // buffers so non-BDA UBO fast-volatility (threshold 2) never leaks
            // into BDA search work.
            tracking.set_volatile_threshold(3);
            // Called with the tracking lock held, under which this must not become the
            // last owner of the buffer: dropping that changes what is tracked.
            let queue = Arc::clone(queue);
            let queued = Arc::clone(&self.bda_tracked_queued);
            let weak = self.self_weak.clone();
            let watcher = Arc::new(move || {
                if !queued.swap(true, Ordering::SeqCst) {
                    queue.tracked.lock().push(weak.clone());
                }
            });
            tracking.set_dirty_watcher(watcher);
        }
    }

    /// Has how often a page is written judged by the checks between two writes, as it is
    /// while `bda_exposed`, or by the frames. See [`RegionHandle::set_count_by_checks`].
    fn set_count_by_checks(&self, by_checks: bool) {
        if let Some(ref granular) = self.memory_tracking_granular {
            granular.set_count_by_checks(by_checks);
        } else if let Some(ref tracking) = self.memory_tracking {
            tracking.set_count_by_checks(by_checks);
        }
    }

    /// Returns `false` if there are dirty pages already, or volatile ones.
    fn watch_tracked_dirty(&self) -> bool {
        if let Some(ref granular) = self.memory_tracking_granular {
            granular.watch_dirty()
        } else {
            self.memory_tracking
                .as_ref()
                .is_none_or(RegionHandle::watch_dirty)
        }
    }

    /// Reports what write tracking has found since the last check to `report`, for
    /// [`BdaDirtyQueue::sync_tracked`].
    ///
    /// Nothing may be read until `reprotects` was flushed. All of it then has to be
    /// passed to [`Self::finish_bda_tracked`].
    fn find_bda_tracked<'a>(
        &'a self,
        sequence_number: i32,
        search: u32,
        reprotects: &mut ReprotectBatch<'a>,
        report: &mut dyn FnMut(ModifiedRun),
    ) {
        if !self.is_bda_exposed() {
            return;
        }
        let last_search = self.bda_last_search.swap(search, Ordering::Relaxed);
        // How often a page is written is judged by the searches in between, rather than by
        // the frames: once it is volatile, each of them has to compare it.
        let skipped = search.wrapping_sub(last_search).saturating_sub(1);
        if skipped != 0 {
            if let Some(ref granular) = self.memory_tracking_granular {
                granular.note_skipped_clean_checks(skipped);
            } else if let Some(ref tracking) = self.memory_tracking {
                tracking.note_skipped_clean_checks(skipped);
            }
        }
        if self.is_whole_buffer_clean_fast() {
            return;
        }
        if !self.use_granular
            && (sequence_number == self.sequence_number.load(Ordering::Acquire)
                || !self
                    .memory_tracking
                    .as_ref()
                    .is_some_and(RegionHandle::dirty_or_volatile))
        {
            return;
        }

        // This covers all of it, so there is nothing left for `sync_bda_dirty` to check.
        // Before looking at the pages, as those may be forced dirty again from then on.
        if self.has_bda_tracked_dirty.swap(false, Ordering::AcqRel) {
            self.bda_tracked_dirty.lock().clear();
        }
        self.find_modified(self.address, self.size(), false, reprotects, report);
    }

    /// Uploads the `runs` reported by [`Self::find_bda_tracked`]. Returns whether
    /// the buffer stays in the queue immediately (`false` also when findings were
    /// pushed to `pending_demotions` for batched demotion in Phase 2).
    ///
    /// Leaves volatile pages alone if guest memory did not change since they were
    /// uploaded, even if a shader wrote through device addresses meanwhile. There
    /// is no telling which buffers it wrote to: uploading them all again would
    /// touch every volatile page within reach after every such shader, and replace
    /// what it wrote with outdated guest memory.
    fn finish_bda_tracked(
        &self,
        owner: usize,
        own: &[(usize, ModifiedRun)],
        prehash: Option<(&PrehashScratch, usize)>,
        pending_demotions: &mut Vec<PendingDemotion>,
    ) -> bool {
        if !self.is_bda_exposed() {
            self.bda_tracked_queued.store(false, Ordering::SeqCst);
            return false;
        }
        if own.is_empty() {
            return self.finalize_bda_tracked(true, false, false);
        }
        self.whole_clean_probe_seq
            .store(i32::MIN, Ordering::Release);
        let mut any_volatile = false;
        let findings = self.load_modified_collect_findings(false, |load| {
            for (local_idx, &(_, run)) in own.iter().enumerate() {
                any_volatile |= run.was_volatile;
                let run_prehash = prehash.and_then(|(scratch, base)| {
                    scratch.run_slice(scratch.run_meta[base + local_idx])
                });
                load(run.address, run.size, run.was_volatile, run_prehash);
            }
        });
        if !findings.is_empty() {
            pending_demotions.push(PendingDemotion {
                owner,
                findings,
                any_volatile,
            });
            return false;
        }
        self.finalize_bda_tracked(false, any_volatile, false)
    }

    /// Worker-safe per-buffer hash verification + `PageFindings` + changed-span
    /// collection for [`BdaDirtyQueue::sync_tracked_batch`] (zero renderer
    /// calls; all host uploads run sequentially on the GPU thread afterward).
    fn finish_bda_tracked_parallel_check(
        &self,
        own: &[(usize, ModifiedRun)],
        prehash: Option<(&PrehashScratch, usize)>,
        copy_budget: &AtomicUsize,
        out: &mut ParallelFinishResult,
    ) {
        if !self.is_bda_exposed() || own.is_empty() {
            return;
        }
        let buf_end = self.address + self.size();
        let active_ranges = if self.has_modified_ranges.load(Ordering::Acquire) {
            self.modified_ranges
                .get()
                .map(Arc::as_ref)
                .filter(|ranges| !ranges.is_empty_fast())
        } else {
            None
        };
        for &(_, run) in own {
            let m_addr = run.address.max(self.address);
            let max_sz = buf_end.saturating_sub(m_addr);
            let m_size = run.size.min(max_sz);
            if !run.was_volatile && m_size > MAX_HASHED_UPLOAD_SIZE {
                return;
            }
            if m_size > 0
                && active_ranges.is_some_and(|ranges| ranges.is_guest_stale(m_addr, m_size))
            {
                return;
            }
        }

        self.whole_clean_probe_seq
            .store(i32::MIN, Ordering::Release);
        let may_have_bda_writes = self.may_hold_bda_writes();
        let bda_epoch = self.context.bda_write_epoch();
        let frame = self.context.frame_number() as u32;
        let base_page = self.address >> 12;

        let mut vh = self.volatile_page_hashes.lock();
        let mut checked_pages = 0u32;
        let mut unchanged_pages = 0u32;
        let mut any_hash_stored = false;
        let mut any_volatile = false;
        let ParallelFinishResult {
            findings,
            precopied_cpu_sync_spans,
            precopied_gpu_spans,
            copied_arc,
            copied_cpu_sync_spans,
            copied_gpu_spans,
            overflow_runs,
            ..
        } = out;

        for (local_idx, &(_, run)) in own.iter().enumerate() {
            any_volatile |= run.was_volatile;
            let m_addr = run.address.max(self.address);
            let max_sz = buf_end.saturating_sub(m_addr);
            let m_size = run.size.min(max_sz);
            if m_size == 0 {
                continue;
            }
            let cpu_sync = !self.clear_dirty(m_addr, m_size);
            let run_prehash = prehash
                .and_then(|(scratch, base)| scratch.run_slice(scratch.run_meta[base + local_idx]));
            let mut check = PageCheck {
                bda_epoch,
                honor_bda_epoch: !run.was_volatile && may_have_bda_writes,
                volatile: run.was_volatile,
                is_exposed: true,
                frame,
                findings,
            };
            let end_address = m_addr + m_size;
            let mut cur_addr = m_addr;
            let mut first_miss_addr = u64::MAX;
            let mut precopy_had_collision = false;

            if let Some(pre) = run_prehash {
                if pre.copied.is_some() {
                    let target_spans: &mut Vec<SyncSpan> = if cpu_sync {
                        precopied_cpu_sync_spans
                    } else {
                        precopied_gpu_spans
                    };
                    while cur_addr < end_address {
                        let page_end = end_address.min((cur_addr & !PAGE_MASK) + PAGE_SIZE);
                        let page_len = (page_end - cur_addr) as usize;
                        let Some((flag, hash, copy_off)) = pre.get_status(cur_addr, page_len)
                        else {
                            break;
                        };
                        if flag == 1 {
                            let index = ((cur_addr >> 12) - base_page) as usize;
                            let last = vh.hashes.get(index).copied().unwrap_or(NO_PAGE_HASH);
                            if check.volatile
                                && self.starts_page(cur_addr)
                                && last != NO_PAGE_HASH
                                && last.0 == page_len as u32
                                && (last.1, last.2) == hash
                                && check.is_current(&vh, index)
                            {
                                vh.note_volatile_check(false);
                                if page_len as u64 == PAGE_SIZE {
                                    check.record(&mut vh, index, true, false);
                                }
                                checked_pages += 1;
                                unchanged_pages += 1;
                                cur_addr = page_end;
                                continue;
                            }
                            precopy_had_collision = true;
                            break;
                        }
                        checked_pages += 1;
                        if self.check_page(
                            cur_addr,
                            page_len,
                            hash,
                            &mut vh,
                            &mut check,
                            &mut any_hash_stored,
                        ) {
                            unchanged_pages += 1;
                        } else {
                            let offset = (cur_addr - self.address) as i32;
                            match target_spans.last_mut() {
                                Some(last)
                                    if last.0 + last.2 as i32 == offset
                                        && last.1 + last.2 == copy_off =>
                                {
                                    last.2 += page_len;
                                }
                                _ => target_spans.push((offset, copy_off, page_len)),
                            }
                        }
                        cur_addr = page_end;
                    }
                    if cur_addr == end_address {
                        continue;
                    }
                }
            }

            if cur_addr < end_address && check.volatile && self.starts_page(cur_addr) {
                let mut prefix_checked = false;
                if let Some(pre) = run_prehash {
                    if !precopy_had_collision {
                        prefix_checked = true;
                        while cur_addr < end_address {
                            let page_end = end_address.min((cur_addr & !PAGE_MASK) + PAGE_SIZE);
                            let page_len = (page_end - cur_addr) as usize;
                            let index = ((cur_addr >> 12) - base_page) as usize;
                            let last = vh.hashes.get(index).copied().unwrap_or(NO_PAGE_HASH);
                            if last == NO_PAGE_HASH
                                || last.0 != page_len as u32
                                || !check.is_current(&vh, index)
                            {
                                break;
                            }
                            let Some(hash) = pre.get(cur_addr, page_len) else {
                                prefix_checked = false;
                                break;
                            };
                            if hash != (last.1, last.2) {
                                break;
                            }
                            vh.note_volatile_check(false);
                            if page_len as u64 == PAGE_SIZE {
                                check.record(&mut vh, index, true, false);
                            }
                            checked_pages += 1;
                            unchanged_pages += 1;
                            cur_addr = page_end;
                        }
                    }
                }
                if cur_addr < end_address
                    && !prefix_checked
                    && !precopy_had_collision
                    && !vh.are_changes_likely()
                {
                    let total_len = (end_address - cur_addr) as usize;
                    let _ =
                        self.physical_memory
                            .with_backing_slice(cur_addr, total_len, |all_words| {
                                prefix_checked = true;
                                let mut byte_off = 0usize;
                                while cur_addr < end_address {
                                    let page_end =
                                        end_address.min((cur_addr & !PAGE_MASK) + PAGE_SIZE);
                                    let page_len = (page_end - cur_addr) as usize;
                                    if (page_len & 7) != 0 || (byte_off & 7) != 0 {
                                        break;
                                    }
                                    let index = ((cur_addr >> 12) - base_page) as usize;
                                    let last =
                                        vh.hashes.get(index).copied().unwrap_or(NO_PAGE_HASH);
                                    if last == NO_PAGE_HASH
                                        || last.0 != page_len as u32
                                        || !check.is_current(&vh, index)
                                    {
                                        break;
                                    }
                                    let word_start = byte_off >> 3;
                                    let word_len = page_len >> 3;
                                    let hash = hash_words_128(
                                        &all_words[word_start..word_start + word_len],
                                    );
                                    if hash != (last.1, last.2) {
                                        break;
                                    }
                                    vh.note_volatile_check(false);
                                    if page_len as u64 == PAGE_SIZE {
                                        check.record(&mut vh, index, true, false);
                                    }
                                    checked_pages += 1;
                                    unchanged_pages += 1;
                                    cur_addr = page_end;
                                    byte_off += page_len;
                                }
                            });
                }
                if cur_addr == end_address {
                    continue;
                }
                if prefix_checked {
                    first_miss_addr = cur_addr;
                }
            }

            let target_spans: &mut Vec<SyncSpan> = if cpu_sync {
                copied_cpu_sync_spans
            } else {
                copied_gpu_spans
            };
            let allow_pre_hash = !precopy_had_collision;
            if cur_addr < end_address && (cur_addr & 7) == 0 && (end_address & 7) == 0 {
                let base_addr = cur_addr;
                let total_len = (end_address - cur_addr) as usize;
                let _ =
                    self.physical_memory
                        .with_backing_slice(base_addr, total_len, |all_words| {
                            while cur_addr < end_address {
                                let page_end = end_address.min((cur_addr & !PAGE_MASK) + PAGE_SIZE);
                                let page_len = (page_end - cur_addr) as usize;
                                if (page_len & 7) != 0 {
                                    break;
                                }
                                let word_off = ((cur_addr - base_addr) >> 3) as usize;
                                let word_len = page_len >> 3;
                                let words = &all_words[word_off..word_off + word_len];
                                let pre_hash = if allow_pre_hash {
                                    run_prehash.and_then(|pre| pre.get(cur_addr, page_len))
                                } else {
                                    None
                                };
                                let skip_in_place = cur_addr != first_miss_addr
                                    && check.volatile
                                    && (pre_hash.is_some() || !vh.are_changes_likely())
                                    && self.starts_page(cur_addr)
                                    && {
                                        let index = ((cur_addr >> 12) - base_page) as usize;
                                        let last =
                                            vh.hashes.get(index).copied().unwrap_or(NO_PAGE_HASH);
                                        if last != NO_PAGE_HASH
                                            && last.0 == page_len as u32
                                            && check.is_current(&vh, index)
                                        {
                                            let hash =
                                                pre_hash.unwrap_or_else(|| hash_words_128(words));
                                            if hash == (last.1, last.2) {
                                                vh.note_volatile_check(false);
                                                if page_len as u64 == PAGE_SIZE {
                                                    check.record(&mut vh, index, true, false);
                                                }
                                                true
                                            } else {
                                                false
                                            }
                                        } else {
                                            false
                                        }
                                    };
                                if skip_in_place {
                                    checked_pages += 1;
                                    unchanged_pages += 1;
                                    cur_addr = page_end;
                                    continue;
                                }
                                let cur_copied_len = copied_arc.as_deref().map_or(0, Vec::len);
                                if cur_copied_len.saturating_add(page_len)
                                    > BDA_PARALLEL_FINISH_COPY_MAX_PER_BUFFER
                                    || !try_reserve_copy_budget(
                                        copy_budget,
                                        page_len,
                                        BDA_PARALLEL_FINISH_COPY_MAX_TOTAL,
                                    )
                                {
                                    overflow_runs.push(ParallelFinishOverflow {
                                        address: cur_addr,
                                        size: end_address - cur_addr,
                                        was_volatile: run.was_volatile,
                                        cpu_sync,
                                        local_idx,
                                        allow_prehash: allow_pre_hash,
                                    });
                                    cur_addr = end_address;
                                    break;
                                }
                                checked_pages += 1;
                                let copied_bytes =
                                    ParallelFinishResult::ensure_copied_vec_mut(copied_arc);
                                let start_in_copied = copied_bytes.len();
                                copied_bytes.resize(start_in_copied + page_len, 0);
                                let page = &mut copied_bytes[start_in_copied..];
                                let hash = if let Some(hash) = pre_hash {
                                    copy_words_to_bytes(words, page);
                                    hash
                                } else {
                                    copy_and_hash_128(words, page)
                                };
                                if self.check_page(
                                    cur_addr,
                                    page_len,
                                    hash,
                                    &mut vh,
                                    &mut check,
                                    &mut any_hash_stored,
                                ) {
                                    copied_bytes.truncate(start_in_copied);
                                    copy_budget.fetch_sub(page_len, Ordering::Relaxed);
                                    unchanged_pages += 1;
                                } else {
                                    let offset = (cur_addr - self.address) as i32;
                                    match target_spans.last_mut() {
                                        Some(last)
                                            if last.0 + last.2 as i32 == offset
                                                && last.1 + last.2 == start_in_copied =>
                                        {
                                            last.2 += page_len;
                                        }
                                        _ => target_spans.push((offset, start_in_copied, page_len)),
                                    }
                                }
                                cur_addr = page_end;
                            }
                        });
            }
            while cur_addr < end_address {
                let page_end = end_address.min((cur_addr & !PAGE_MASK) + PAGE_SIZE);
                let page_len = (page_end - cur_addr) as usize;
                let pre_for_page = if allow_pre_hash { run_prehash } else { None };
                if cur_addr != first_miss_addr
                    && self.is_unchanged_in_place(
                        cur_addr,
                        page_len,
                        pre_for_page,
                        &mut vh,
                        &mut check,
                    )
                {
                    checked_pages += 1;
                    unchanged_pages += 1;
                    cur_addr = page_end;
                    continue;
                }
                let cur_copied_len = copied_arc.as_deref().map_or(0, Vec::len);
                if cur_copied_len.saturating_add(page_len) > BDA_PARALLEL_FINISH_COPY_MAX_PER_BUFFER
                    || !try_reserve_copy_budget(
                        copy_budget,
                        page_len,
                        BDA_PARALLEL_FINISH_COPY_MAX_TOTAL,
                    )
                {
                    overflow_runs.push(ParallelFinishOverflow {
                        address: cur_addr,
                        size: end_address - cur_addr,
                        was_volatile: run.was_volatile,
                        cpu_sync,
                        local_idx,
                        allow_prehash: allow_pre_hash,
                    });
                    break;
                }
                checked_pages += 1;
                let copied_bytes = ParallelFinishResult::ensure_copied_vec_mut(copied_arc);
                let start_in_copied = copied_bytes.len();
                copied_bytes.resize(start_in_copied + page_len, 0);
                let page = &mut copied_bytes[start_in_copied..];
                let hash =
                    if let Some(hash) = pre_for_page.and_then(|pre| pre.get(cur_addr, page_len)) {
                        self.physical_memory.read_bytes(cur_addr, page);
                        hash
                    } else {
                        self.copy_and_hash_guest(cur_addr, page)
                    };
                if self.check_page(
                    cur_addr,
                    page_len,
                    hash,
                    &mut vh,
                    &mut check,
                    &mut any_hash_stored,
                ) {
                    copied_bytes.truncate(start_in_copied);
                    copy_budget.fetch_sub(page_len, Ordering::Relaxed);
                    unchanged_pages += 1;
                } else {
                    let offset = (cur_addr - self.address) as i32;
                    match target_spans.last_mut() {
                        Some(last)
                            if last.0 + last.2 as i32 == offset
                                && last.1 + last.2 == start_in_copied =>
                        {
                            last.2 += page_len;
                        }
                        _ => target_spans.push((offset, start_in_copied, page_len)),
                    }
                }
                cur_addr = page_end;
            }
        }

        let likely = vh.are_changes_likely();
        if self.volatile_changes_likely.load(Ordering::Relaxed) != likely {
            self.volatile_changes_likely
                .store(likely, Ordering::Relaxed);
        }
        drop(vh);
        if any_hash_stored {
            self.volatile_hash_gen.fetch_add(1, Ordering::Release);
        }
        if ext_flush_diag_enabled() && checked_pages != 0 {
            PAGES_CHECKED.fetch_add(u64::from(checked_pages), Ordering::Relaxed);
            PAGES_UNCHANGED.fetch_add(u64::from(unchanged_pages), Ordering::Relaxed);
        }
        out.any_volatile = any_volatile;
        out.handled = true;
    }

    /// Flushes any inline dirties and decides whether this BDA-exposed buffer
    /// stays in `BdaDirtyQueue::tracked` after all modified runs (and any
    /// demotion re-checks) have been uploaded.
    fn finalize_bda_tracked(&self, own_empty: bool, any_volatile: bool, any_demoted: bool) -> bool {
        if self.dirty_start.load(Ordering::Acquire) != NO_DIRTY {
            self.sync_inline_dirty_only(self.address, self.size());
        }
        // When at least one volatile run was seen and no page was demoted,
        // `dirty_bitmap` still has a volatile bit set and `bda_tracked_queued`
        // is already `true` — skip 4 `SeqCst` fences + full bitmap rescan.
        if any_volatile && !any_demoted {
            return true;
        }
        // From here on, another thread may add the buffer again.
        self.bda_tracked_queued.store(false, Ordering::SeqCst);
        if own_empty
            && self.use_granular
            && self.dirty_start.load(Ordering::SeqCst) == NO_DIRTY
            && self.clean_at_watch_gen.load(Ordering::Acquire)
                == self.dirty_watch_gen.load(Ordering::SeqCst)
        {
            return false;
        }
        let gen_before = self.dirty_watch_gen.load(Ordering::SeqCst);
        if self.watch_tracked_dirty() {
            if self.use_granular
                && self.dirty_watch_gen.load(Ordering::SeqCst) == gen_before
                && self.dirty_start.load(Ordering::SeqCst) == NO_DIRTY
            {
                self.clean_at_watch_gen.store(gen_before, Ordering::Release);
            }
            return false;
        }
        // Dirty again, or still, if the page was checked in this sequence before.
        !self.bda_tracked_queued.swap(true, Ordering::SeqCst)
    }

    /// Stop reporting dirties after this buffer left the buffer cache, or the last BDA
    /// page table that had its address. In the latter case, it may be exposed again.
    ///
    /// Returns whether it was exposed.
    pub fn withdraw_from_bda(&self) -> bool {
        if let Some(queue) = self.bda_queue.get() {
            let pinned = self.pinned_pages.swap(0, Ordering::Relaxed);
            if pinned != 0 {
                queue.release_pinned_pages(pinned);
                self.unpin_all_pages();
            }
        }
        let bda_epoch = self.context.bda_write_epoch();
        if self.is_bda_exposed() && bda_epoch > self.exposed_bda_epoch.load(Ordering::Acquire) {
            // Ahead of the flag, which is what makes this matter.
            self.withdrawn_bda_epoch
                .fetch_max(bda_epoch, Ordering::AcqRel);
            self.withdrawn_sync
                .fetch_max(self.context.sync_number(), Ordering::AcqRel);
            self.had_bda_write_exposure.store(true, Ordering::Release);
        }
        let was_exposed = self.bda_exposed.swap(false, Ordering::AcqRel);
        if was_exposed {
            self.set_count_by_checks(false);
        }
        was_exposed
    }

    /// Count a BDA page table that has the address of this buffer from now on.
    pub(crate) fn retain_bda_overlay(&self) {
        self.bda_overlays.fetch_add(1, Ordering::AcqRel);
    }

    /// Undo [`Self::retain_bda_overlay`]. Without any such table left, shaders cannot reach
    /// the buffer, so nobody has to look for guest writes to it before it is bound.
    pub(crate) fn release_bda_overlay(&self) {
        if self.bda_overlays.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.withdraw_from_bda();
        }
    }

    fn enqueue_bda_dirty(&self, queue: &BdaDirtyQueue) {
        if !self.bda_queued.swap(true, Ordering::AcqRel) {
            queue.push(self.self_weak.clone());
        }
    }

    /// Clear `bda_queued` and take any queued BDA tracked dirty spans.
    /// Returns `None` if this buffer is no longer exposed to BDA.
    fn take_bda_dirty_tracked(&self) -> Option<BdaTrackedDirtySpans> {
        // Cleared before looking at the dirty state, so that a write arriving
        // from here on queues this buffer again.
        self.bda_queued.swap(false, Ordering::AcqRel);
        if !self.is_bda_exposed() {
            return None;
        }
        let tracked = if self.has_bda_tracked_dirty.swap(false, Ordering::AcqRel) {
            self.bda_tracked_dirty.lock().take()
        } else {
            BdaTrackedDirtySpans::default()
        };
        Some(tracked)
    }

    /// Upload everything that was reported dirty since the last call.
    fn sync_bda_dirty(&self) {
        let Some(tracked) = self.take_bda_dirty_tracked() else {
            return;
        };
        for &(start, end) in tracked.as_slice() {
            let _ = self.synchronize_memory_inner(start, end - start, false, false);
        }
        self.sync_inline_dirty_only(self.address, self.size());
    }

    /// Whether the granular page dirty bitmap is currently confirmed clean in
    /// O(1) via the armed dirty watcher (independent of `dirty_start`).
    #[inline]
    #[must_use]
    pub fn is_granular_bitmap_clean_fast(&self) -> bool {
        if !self.use_granular {
            return false;
        }
        let cur_gen = self.dirty_watch_gen.load(Ordering::Acquire);
        self.clean_at_watch_gen.load(Ordering::Acquire) == cur_gen
    }

    /// O(1) lock-free check for whether every granular page overlapping
    /// `[address, address + size)` has its bit clear in `dirty_bitmap`
    /// (guaranteeing neither dirty nor volatile on that sub-range, even when
    /// other pages of a large arena are dirty).
    #[inline]
    #[must_use]
    pub fn is_range_granular_clean_fast(&self, address: u64, size: u64) -> bool {
        self.memory_tracking_granular
            .as_ref()
            .is_some_and(|granular| granular.is_range_clean_fast(address, size))
    }

    /// Whether this buffer uses granular (page-level) memory tracking (`size > 4 KiB`).
    #[inline]
    #[must_use]
    pub const fn is_granular(&self) -> bool {
        self.use_granular
    }

    /// O(1) check for whether a non-granular (`<= 4 KiB`) buffer's single
    /// tracking handle is neither dirty nor volatile (independent of inline
    /// `dirty_start`).
    #[inline]
    #[must_use]
    pub fn is_non_granular_clean_fast(&self) -> bool {
        !self.use_granular
            && !self
                .memory_tracking
                .as_ref()
                .is_some_and(RegionHandle::dirty_or_volatile)
    }

    /// O(1) check for whether a non-granular (`<= 4 KiB`) buffer was already
    /// synchronized for `sequence_number`, avoiding a duplicate
    /// [`RegionHandle::dirty_or_volatile`] probe after
    /// [`Self::is_non_granular_clean_fast`] returned `false`.
    #[inline]
    #[must_use]
    pub fn is_non_granular_synced_for_seq(&self, sequence_number: i32) -> bool {
        !self.use_granular && self.sequence_number.load(Ordering::Acquire) == sequence_number
    }

    /// O(1) check for whether a non-granular (`<= 4 KiB`) buffer's single
    /// tracking handle is already volatile (so synchronizing it requires zero
    /// `mprotect` syscalls and does not benefit from `SyncBatch` reprotect
    /// coalescing).
    #[inline]
    #[must_use]
    pub fn is_non_granular_volatile_only(&self) -> bool {
        !self.use_granular
            && self
                .memory_tracking
                .as_ref()
                .is_some_and(RegionHandle::is_volatile)
    }

    /// O(1) lock-free check for whether every dirty page overlapping
    /// `[address, address + size)` in this granular buffer is already volatile
    /// (so synchronizing `[address, address + size)` requires zero `mprotect`
    /// syscalls and does not benefit from `SyncBatch` reprotect coalescing).
    #[inline]
    #[must_use]
    pub fn is_range_volatile_only_fast(&self, address: u64, size: u64) -> bool {
        self.memory_tracking_granular
            .as_ref()
            .is_some_and(|granular| granular.is_range_volatile_only_fast(address, size))
    }

    /// Single lock-free pass over `dirty_bitmap` and `volatile_words`
    /// classifying `[address, address + size)` in a granular buffer.
    ///
    /// Returns [`RangeDirtyClass::NonVolatileDirty`] safely for non-granular or
    /// uninitialized buffers.
    #[inline]
    #[must_use]
    pub fn classify_granular_range_fast(&self, address: u64, size: u64) -> RangeDirtyClass {
        let Some(ref granular) = self.memory_tracking_granular else {
            return RangeDirtyClass::NonVolatileDirty;
        };
        match granular.classify_range_fast(address, size) {
            MultiRegionHandle::RANGE_CLEAN => RangeDirtyClass::Clean,
            MultiRegionHandle::RANGE_VOLATILE_ALL => {
                RangeDirtyClass::VolatileOnly { all_volatile: true }
            }
            MultiRegionHandle::RANGE_VOLATILE_PARTIAL => RangeDirtyClass::VolatileOnly {
                all_volatile: false,
            },
            _ => RangeDirtyClass::NonVolatileDirty,
        }
    }

    /// O(1) lock-free combined clean check returning
    /// `(is_whole_buffer_clean, is_granular_bitmap_clean)` matching
    /// [`Self::is_whole_buffer_clean_fast`] and
    /// [`Self::is_granular_bitmap_clean_fast`] while reading
    /// `dirty_watch_gen` / `clean_at_watch_gen` at most once.
    #[inline]
    #[must_use]
    pub fn whole_and_bitmap_clean_fast(&self) -> (bool, bool) {
        let no_inline_dirty = self.dirty_start.load(Ordering::Acquire) == NO_DIRTY;
        if self.use_granular {
            let cur_gen = self.dirty_watch_gen.load(Ordering::Acquire);
            let bitmap_clean = self.clean_at_watch_gen.load(Ordering::Acquire) == cur_gen;
            (no_inline_dirty && bitmap_clean, bitmap_clean)
        } else {
            let whole_clean = no_inline_dirty
                && !self
                    .memory_tracking
                    .as_ref()
                    .is_some_and(RegionHandle::dirty_or_volatile);
            (whole_clean, false)
        }
    }

    /// O(1) lock-free check for whether this buffer currently tracks volatile
    /// pages (a volatile non-granular handle, active volatile page hashes, or
    /// volatile UBO verification stamps).
    #[inline]
    #[must_use]
    pub fn has_volatile_pages(&self) -> bool {
        if !self.use_granular {
            return self.is_non_granular_volatile_only();
        }
        self.has_volatile_hashes.load(Ordering::Acquire)
            || self.volatile_page_verified_cpu_gen.get().is_some()
    }

    /// O(1) lock-free check for whether this entire buffer has zero pending
    /// inline dirties and zero dirty or volatile pages (no bitmap scan,
    /// regardless of buffer size).
    #[inline]
    #[must_use]
    pub fn is_whole_buffer_clean_fast(&self) -> bool {
        if self.dirty_start.load(Ordering::Acquire) != NO_DIRTY {
            return false;
        }
        if self.use_granular {
            return self.is_granular_bitmap_clean_fast();
        }
        !self
            .memory_tracking
            .as_ref()
            .is_some_and(RegionHandle::dirty_or_volatile)
    }

    /// Checks whether this entire buffer has zero pending CPU syncs for
    /// `ctx_seq`, arming the O(1) clean watcher for granular arenas when clean.
    ///
    /// For buffers larger than `max_scan_bytes`, scans the dirty bitmap at most
    /// once per `ctx_seq` (unless a synchronization ran since), keeping clean
    /// 4–32 MiB arenas permanently O(1) while avoiding repeated bitmap scans on
    /// dirty streaming ring buffers.
    #[inline]
    #[must_use]
    pub fn try_mark_whole_clean_for_seq(&self, ctx_seq: i32, max_scan_bytes: u64) -> bool {
        if self.dirty_start.load(Ordering::Acquire) != NO_DIRTY {
            return false;
        }
        if !self.use_granular {
            return ctx_seq == self.sequence_number.load(Ordering::Acquire)
                || !self
                    .memory_tracking
                    .as_ref()
                    .is_some_and(RegionHandle::dirty_or_volatile);
        }
        let cur_gen = self.dirty_watch_gen.load(Ordering::Acquire);
        if self.clean_at_watch_gen.load(Ordering::Acquire) == cur_gen {
            return true;
        }
        let Some(ref granular) = self.memory_tracking_granular else {
            return true;
        };
        if self.size() > max_scan_bytes
            && ctx_seq != i32::MIN
            && self.whole_clean_probe_seq.load(Ordering::Acquire) == ctx_seq
        {
            return false;
        }
        let gen_before = self.dirty_watch_gen.load(Ordering::SeqCst);
        if granular.watch_dirty() {
            if self.dirty_watch_gen.load(Ordering::SeqCst) == gen_before
                && self.dirty_start.load(Ordering::SeqCst) == NO_DIRTY
            {
                self.clean_at_watch_gen.store(gen_before, Ordering::Release);
                return true;
            }
            return false;
        }
        // `watch_dirty()` found a dirty bit and disarmed the bitmap watcher;
        // if this buffer is BDA-exposed, ensure it stays queued in `tracked`.
        if let Some(queue) = self.bda_queue.get() {
            if !self.bda_tracked_queued.swap(true, Ordering::SeqCst) {
                queue.tracked.lock().push(self.self_weak.clone());
            }
        }
        if ctx_seq != i32::MIN {
            self.whole_clean_probe_seq.store(ctx_seq, Ordering::Release);
        }
        if self.size() <= max_scan_bytes {
            return !granular.has_pending_sync_for_seq(ctx_seq);
        }
        false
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
        if self.is_whole_buffer_clean_fast() {
            return false;
        }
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
        if self.use_granular && self.is_whole_buffer_clean_fast() {
            return true;
        }
        if self.has_inline_dirty(address, size) {
            return false;
        }
        if let Some(ref granular) = self.memory_tracking_granular {
            if self.is_granular_bitmap_clean_fast() {
                return true;
            }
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

    /// Like [`Self::is_synced_for_seq`] for callers that have already verified
    /// `!self.has_virtual_deps()` and `!self.is_whole_buffer_clean_fast()`,
    /// skipping redundant atomic loads on the hot graphics commit path.
    #[inline]
    #[must_use]
    pub(crate) fn is_synced_for_seq_after_clean_check(
        &self,
        address: u64,
        size: u64,
        sequence_number: i32,
    ) -> bool {
        if size == 0 {
            return true;
        }
        if self.has_inline_dirty(address, size) {
            return false;
        }
        if let Some(ref granular) = self.memory_tracking_granular {
            if self.is_granular_bitmap_clean_fast() {
                return true;
            }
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

    /// Whether [`Self::synchronize_memory`] of the given range at `sequence_number` would
    /// have to look at pages that the guest may have written. Uploading pending inline
    /// updates does not take that.
    ///
    /// Not counted as a check of the pages, [`Self::is_synced_for_seq`] may still follow.
    #[inline]
    #[must_use]
    pub(crate) fn has_tracked_writes_for_seq(
        &self,
        address: u64,
        size: u64,
        sequence_number: i32,
    ) -> bool {
        if size == 0 {
            return false;
        }
        // Those only count one check per sequence themselves.
        if let Some(ref granular) = self.memory_tracking_granular {
            if self.is_granular_bitmap_clean_fast() {
                return false;
            }
            return !granular.is_clean_for_seq(address, size, sequence_number);
        }
        self.sequence_number.load(Ordering::Acquire) != sequence_number
            && self
                .memory_tracking
                .as_ref()
                .is_some_and(RegionHandle::dirty_or_volatile)
    }

    /// Whether the pending inline dirty span overlaps the given range.
    #[inline]
    fn has_inline_dirty(&self, address: u64, size: u64) -> bool {
        self.has_inline_dirty_overlapping(address, size)
    }

    /// Lock-free check for whether this buffer's coalesced inline dirty span
    /// `[dirty_start, dirty_end)` overlaps `[address, address + size)`.
    #[inline]
    #[must_use]
    pub fn has_inline_dirty_overlapping(&self, address: u64, size: u64) -> bool {
        if size == 0 {
            return false;
        }
        let dirty_start = self.dirty_start.load(Ordering::Acquire);
        dirty_start != NO_DIRTY
            && address.saturating_add(size) > dirty_start
            && address < self.dirty_end.load(Ordering::Acquire)
    }

    /// Inclusive `(first_page, last_page)` indices into
    /// [`Self::volatile_page_verified_cpu_gen`] covering `[address, address + size)`.
    #[inline]
    fn volatile_verified_page_bounds(&self, address: u64, size: u64) -> Option<(usize, usize)> {
        if size == 0 {
            return None;
        }
        let clamped_start = address.max(self.address);
        let clamped_end = address.saturating_add(size).min(self.end_address());
        if clamped_start >= clamped_end {
            return None;
        }
        let base_page = self.address >> 12;
        let first = ((clamped_start >> 12) - base_page) as usize;
        let last = (((clamped_end - 1) >> 12) - base_page) as usize;
        Some((first, last))
    }

    /// Flag bit in `volatile_page_verified_cpu_gen` indicating this page's
    /// full-4 KiB hash is currently absent from `volatile_page_hashes` (cleared
    /// automatically on [`VolatilePageHashes::store`] in [`Self::check_page`]).
    const VOLATILE_HASH_CLEARED_BIT: u64 = 1u64 << 48;
    /// Bit shift for the 2-bit per-page consecutive-change streak (`0..=3`)
    /// packed in bits `49..51` of `volatile_page_verified_cpu_gen[p]`.
    const VOLATILE_STREAK_SHIFT: u32 = 49;
    /// Bit mask for the 2-bit per-page consecutive-change streak (`0..=3`).
    const VOLATILE_STREAK_MASK: u64 = 3u64 << Self::VOLATILE_STREAK_SHIFT;
    /// Flag bit in `volatile_page_verified_cpu_gen` indicating this page was
    /// clean (non-volatile) when stamped at `cur_cpu_gen`, so callers can tell
    /// whether every page in a verified span is volatile without re-scanning
    /// `dirty_bitmap`.
    const VOLATILE_PAGE_CLEAN_BIT: u64 = 1u64 << 51;
    /// Combined metadata mask (`VOLATILE_HASH_CLEARED_BIT | VOLATILE_STREAK_MASK | VOLATILE_PAGE_CLEAN_BIT`)
    /// stripped when comparing `cur_cpu_gen`.
    const VOLATILE_META_MASK: u64 = Self::VOLATILE_HASH_CLEARED_BIT
        | Self::VOLATILE_STREAK_MASK
        | Self::VOLATILE_PAGE_CLEAN_BIT;

    #[inline]
    const fn volatile_page_streak(packed: u64) -> u64 {
        (packed & Self::VOLATILE_STREAK_MASK) >> Self::VOLATILE_STREAK_SHIFT
    }

    /// Returns `true` when every 4 KiB page overlapping
    /// `[address, address + size)` is volatile-only (zero non-volatile dirty
    /// pages) AND was already synchronized at `cur_cpu_gen` (`!= 0`), with zero
    /// intervening GPU writes, inline dirties, or CPU->GPU visibility barriers.
    #[inline]
    #[must_use]
    pub fn is_range_volatile_verified_for_cpu_gen(
        &self,
        address: u64,
        size: u64,
        cur_cpu_gen: u32,
    ) -> bool {
        if cur_cpu_gen == 0 || size == 0 || self.has_inline_dirty_overlapping(address, size) {
            return false;
        }
        self.is_range_volatile_verified_ignoring_inline(address, size, cur_cpu_gen)
    }

    /// Like [`Self::is_range_volatile_verified_for_cpu_gen`], without rejecting
    /// overlapping inline dirty spans (`dirty_start..dirty_end`).
    ///
    /// When this returns `true`, guest CPU memory has not had a visibility
    /// barrier since the last volatile verification at `cur_cpu_gen`, so any
    /// overlapping inline dirty span is the sole delta and can be flushed
    /// directly via [`Self::sync_inline_dirty_with_fdg`] without full-page
    /// re-hashing or re-uploading.
    #[inline]
    #[must_use]
    pub fn is_range_volatile_verified_ignoring_inline(
        &self,
        address: u64,
        size: u64,
        cur_cpu_gen: u32,
    ) -> bool {
        self.volatile_verified_ignoring_inline_span(address, size, cur_cpu_gen)
            .0
    }

    /// Like [`Self::is_range_volatile_verified_ignoring_inline`], returning
    /// `(verified, all_volatile)` where `all_volatile` is `true` iff every
    /// covered 4 KiB page is confirmed non-clean (volatile) at `cur_cpu_gen`
    /// without needing a redundant per-page dirty-bitmap re-scan.
    #[inline]
    #[must_use]
    pub fn volatile_verified_ignoring_inline_span(
        &self,
        address: u64,
        size: u64,
        cur_cpu_gen: u32,
    ) -> (bool, bool) {
        if cur_cpu_gen == 0 || size == 0 {
            return (false, false);
        }
        let cur_gen_u64 = u64::from(cur_cpu_gen);
        if self.use_granular {
            let Some(pages) = self.volatile_page_verified_cpu_gen.get() else {
                return (false, false);
            };
            let Some((first, last)) = self.volatile_verified_page_bounds(address, size) else {
                return (false, false);
            };
            if last >= pages.len() {
                return (false, false);
            }
            let mut all_volatile = true;
            for page in &pages[first..=last] {
                let val = page.load(Ordering::Acquire);
                if (val & !Self::VOLATILE_META_MASK) != cur_gen_u64 {
                    return (false, false);
                }
                if (val & Self::VOLATILE_PAGE_CLEAN_BIT) != 0 {
                    all_volatile = false;
                }
            }
            // When every covered page was stamped as confirmed non-clean
            // volatile (`VOLATILE_PAGE_CLEAN_BIT == 0`), demotion, `force_dirty`,
            // and `signal_modified` all clear `pages[p]`, so skipping
            // `is_range_volatile_only_fast` is exact. Mixed clean+volatile
            // spans still re-verify so a newly faulted clean page is never
            // mistaken for volatile-only.
            if !all_volatile && !self.is_range_volatile_only_fast(address, size) {
                return (false, false);
            }
            (true, all_volatile)
        } else if (self.non_granular_verified_cpu_gen.load(Ordering::Acquire)
            & !Self::VOLATILE_META_MASK)
            == cur_gen_u64
            && self.is_non_granular_volatile_only()
        {
            (true, true)
        } else {
            (false, false)
        }
    }

    /// Stamps `cur_cpu_gen` (`!= 0`) onto every covered 4 KiB page of
    /// `[address, address + size)` when all overlapping dirty pages are
    /// volatile-only, preserving each page's packed 2-bit `change_streak`.
    ///
    /// Callers MUST sample `cur_cpu_gen` (and `force_dirty_gen` /
    /// `granular_fdg`) BEFORE reading guest DRAM so concurrent writes are
    /// never masked.
    #[inline]
    pub fn mark_range_volatile_verified_for_cpu_gen(
        &self,
        address: u64,
        size: u64,
        cur_cpu_gen: u32,
    ) {
        if cur_cpu_gen == 0 || size == 0 {
            return;
        }
        if self.use_granular {
            if self.is_range_granular_clean_fast(address, size)
                || !self.is_range_volatile_only_fast(address, size)
            {
                return;
            }
            let Some((first, last)) = self.volatile_verified_page_bounds(address, size) else {
                return;
            };
            let pages = self.volatile_page_verified_cpu_gen.get_or_init(|| {
                (0..self.page_count())
                    .map(|_| AtomicU64::new(0))
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            });
            let cur_gen_u64 = u64::from(cur_cpu_gen);
            if last < pages.len() {
                if first == last {
                    let streak_bits =
                        pages[first].load(Ordering::Relaxed) & Self::VOLATILE_STREAK_MASK;
                    pages[first].store(cur_gen_u64 | streak_bits, Ordering::Release);
                } else {
                    for (offset, page) in pages[first..=last].iter().enumerate() {
                        let p = first + offset;
                        let page_addr = self.address + (p as u64) * PAGE_SIZE;
                        let clean_bit = if self.is_range_granular_clean_fast(page_addr, PAGE_SIZE) {
                            Self::VOLATILE_PAGE_CLEAN_BIT
                        } else {
                            0
                        };
                        let streak_bits = page.load(Ordering::Relaxed) & Self::VOLATILE_STREAK_MASK;
                        page.store(cur_gen_u64 | clean_bit | streak_bits, Ordering::Release);
                    }
                }
            }
        } else if self.is_non_granular_volatile_only() {
            let streak_bits = self.non_granular_verified_cpu_gen.load(Ordering::Relaxed)
                & Self::VOLATILE_STREAK_MASK;
            self.non_granular_verified_cpu_gen
                .store(u64::from(cur_cpu_gen) | streak_bits, Ordering::Release);
        }
    }

    /// Mask for the 48-bit hash tag packed into the low 48 bits of each
    /// [`Self::volatile_fast_hashes`] entry (`0` maps to `1`, reserving `0`
    /// for "uncached"; high 16 bits carry `bda_write_epoch & 0xFFFF`).
    const FAST_HASH_48_MASK: u64 = (1u64 << 48) - 1;

    /// Pack a 48-bit non-zero hash tag and the low 16 bits of `bda_epoch` into
    /// a non-zero `u64` (`0` reserved for "uncached").
    #[inline]
    const fn pack_fast_hash_tag(h_lo: u64, bda_epoch: u64) -> u64 {
        let h48 = h_lo & Self::FAST_HASH_48_MASK;
        let h48_nz = if h48 == 0 { 1 } else { h48 };
        ((bda_epoch & 0xFFFF) << 48) | h48_nz
    }

    /// Encode the low 48 bits of a verified 128-bit page hash at epoch `0`
    /// (test helper matching [`Self::pack_fast_hash_tag`]).
    #[cfg(test)]
    #[inline]
    const fn fast_hash_tag(h_lo: u64) -> u64 {
        Self::pack_fast_hash_tag(h_lo, 0)
    }

    /// Whether a `stored` entry from [`Self::volatile_fast_hashes`] matches
    /// `h_lo` and (when `honor_bda_epoch` is `true`) the low 16 bits of
    /// `cur_bda_epoch`.
    #[inline]
    const fn fast_hash_tag_matches(
        stored: u64,
        h_lo: u64,
        cur_bda_epoch: u64,
        honor_bda_epoch: bool,
    ) -> bool {
        if stored == 0 {
            return false;
        }
        let h48 = h_lo & Self::FAST_HASH_48_MASK;
        let h48_nz = if h48 == 0 { 1 } else { h48 };
        if (stored & Self::FAST_HASH_48_MASK) != h48_nz {
            return false;
        }
        !honor_bda_epoch || (stored >> 48) == (cur_bda_epoch & 0xFFFF)
    }

    /// Ensures [`Self::volatile_fast_hashes`] belongs to the current 16-bit
    /// `bda_write_epoch` window (`bda_epoch >> 16`), clearing the array once
    /// on 16-bit wraparound to prevent ABA.
    #[inline]
    fn ensure_volatile_fast_hash_epoch_hi(&self, bda_epoch: u64) {
        let hi = bda_epoch >> 16;
        if self.volatile_fast_bda_epoch_hi.load(Ordering::Acquire) != hi {
            self.roll_volatile_fast_hash_epoch_hi(hi);
        }
    }

    #[cold]
    #[inline(never)]
    fn roll_volatile_fast_hash_epoch_hi(&self, hi: u64) {
        let _vh = self.volatile_page_hashes.lock();
        if self.volatile_fast_bda_epoch_hi.load(Ordering::Acquire) != hi {
            self.clear_all_volatile_fast_hashes();
            self.volatile_fast_bda_epoch_hi.store(hi, Ordering::Release);
        }
    }

    /// Like [`Self::ensure_volatile_fast_hash_epoch_hi`] when the caller
    /// already holds `self.volatile_page_hashes.lock()`.
    #[inline]
    fn ensure_volatile_fast_hash_epoch_hi_locked(&self, _vh: &VolatilePageHashes, bda_epoch: u64) {
        let hi = bda_epoch >> 16;
        if self.volatile_fast_bda_epoch_hi.load(Ordering::Acquire) != hi {
            self.clear_all_volatile_fast_hashes();
            self.volatile_fast_bda_epoch_hi.store(hi, Ordering::Release);
        }
    }

    /// Clear lock-free fast hashes for inclusive page indices `first..=last`.
    #[inline]
    fn clear_volatile_fast_hashes_range(&self, first: usize, last: usize) {
        let Some(fh) = self.volatile_fast_hashes.get() else {
            return;
        };
        let end = last.min(fh.len().saturating_sub(1));
        if first <= end {
            for slot in &fh[first..=end] {
                if slot.load(Ordering::Relaxed) != 0 {
                    slot.store(0, Ordering::Release);
                }
            }
        }
    }

    /// Clear all lock-free fast hashes for this buffer.
    #[inline]
    fn clear_all_volatile_fast_hashes(&self) {
        if let Some(fh) = self.volatile_fast_hashes.get() {
            for slot in fh {
                if slot.load(Ordering::Relaxed) != 0 {
                    slot.store(0, Ordering::Release);
                }
            }
        }
    }

    /// Clears per-page `verified_cpu_gen` stamps (and lock-free volatile UBO
    /// fast hashes) overlapping `[address, address + size)`. O(1) no-op when
    /// neither array has been lazily initialized on this buffer.
    ///
    /// Bumps [`Self::granular_fdg`] whenever a live verified `cpu_gen` stamp
    /// is actually cleared so `CachedSlot` fast-path volatile-span caches
    /// observe invalidation immediately.
    #[inline]
    pub fn clear_volatile_verified_cpu_gen_range(&self, address: u64, size: u64) {
        if size == 0 {
            return;
        }
        let mut cleared_stamp = false;
        if self.use_granular {
            let pages_opt = self.volatile_page_verified_cpu_gen.get();
            let fast_opt = self.volatile_fast_hashes.get();
            if pages_opt.is_none() && fast_opt.is_none() {
                return;
            }
            let Some((first, last)) = self.volatile_verified_page_bounds(address, size) else {
                return;
            };
            if let Some(pages) = pages_opt {
                let end = last.min(pages.len().saturating_sub(1));
                if first <= end {
                    for page in &pages[first..=end] {
                        let prev = page.load(Ordering::Relaxed);
                        if prev != 0 {
                            page.store(0, Ordering::Release);
                            if (prev & !Self::VOLATILE_META_MASK) != 0 {
                                cleared_stamp = true;
                            }
                        }
                    }
                }
            }
            if let Some(fh) = fast_opt {
                let end = last.min(fh.len().saturating_sub(1));
                if first <= end {
                    for slot in &fh[first..=end] {
                        if slot.load(Ordering::Relaxed) != 0 {
                            slot.store(0, Ordering::Release);
                        }
                    }
                }
            }
        } else {
            let prev = self.non_granular_verified_cpu_gen.load(Ordering::Relaxed);
            if prev != 0 {
                self.non_granular_verified_cpu_gen
                    .store(0, Ordering::Release);
                if (prev & !Self::VOLATILE_META_MASK) != 0 {
                    cleared_stamp = true;
                }
            }
            self.clear_all_volatile_fast_hashes();
        }
        if cleared_stamp {
            self.granular_fdg.fetch_add(1, Ordering::Release);
        }
    }

    /// Clears all `verified_cpu_gen` stamps (and lock-free volatile UBO fast
    /// hashes) on this buffer.
    #[inline]
    pub fn clear_all_volatile_verified_cpu_gen(&self) {
        let mut cleared_stamp = false;
        if self.use_granular {
            if let Some(pages) = self.volatile_page_verified_cpu_gen.get() {
                for page in pages {
                    let prev = page.load(Ordering::Relaxed);
                    if prev != 0 {
                        page.store(0, Ordering::Release);
                        if (prev & !Self::VOLATILE_META_MASK) != 0 {
                            cleared_stamp = true;
                        }
                    }
                }
            }
        } else {
            let prev = self.non_granular_verified_cpu_gen.load(Ordering::Relaxed);
            if prev != 0 {
                self.non_granular_verified_cpu_gen
                    .store(0, Ordering::Release);
                if (prev & !Self::VOLATILE_META_MASK) != 0 {
                    cleared_stamp = true;
                }
            }
        }
        self.clear_all_volatile_fast_hashes();
        if cleared_stamp {
            self.granular_fdg.fetch_add(1, Ordering::Release);
        }
    }

    /// Synchronize guest-to-host memory for the given range.
    ///
    /// Overwrites buffer data if CPU writes were detected since last sync.
    pub fn synchronize_memory(&self, address: u64, size: u64) {
        let _ = self.synchronize_memory_inner(address, size, true, true);
    }

    /// Synchronize guest-to-host memory for `[address, address + size)` without
    /// read-ahead into adjacent pages of a larger arena.
    pub fn synchronize_memory_exact(&self, address: u64, size: u64) {
        let _ = self.synchronize_memory_inner(address, size, true, false);
    }

    /// Checks and uploads the subset of unverified volatile pages in
    /// `check_slice` using the thread-local scratch buffer (zero per-call 4 KiB
    /// stack zeroing), coalescing contiguous changed pages into one upload
    /// executed AFTER releasing `volatile_page_hashes`.
    ///
    /// - When `check_slice` is contiguous and 8-byte-aligned in byte length,
    ///   hoists ONE `physical_memory.with_backing_slice` across the whole run.
    /// - Uses per-page history (`unchanged_checks == 0` or `streak >= 1`) so
    ///   pages that changed recently go straight to single-pass
    ///   `copy_and_hash_128` into `scratch` (eliminating double-hashing), while
    ///   previously unchanged pages (`unchanged_checks >= 1 && streak == 0`)
    ///   run zero-copy in-place `hash_words_128`.
    /// - Updates each checked page's 2-bit `change_streak` in `pages[p]`
    ///   (`(prev + 1).min(3)` when changed, `1` when re-seeding after
    ///   hash-free streaming, `0` when unchanged), clearing any stale `cpu_gen`
    ///   / `VOLATILE_HASH_CLEARED_BIT` until the caller stamps `cur_cpu_gen`.
    ///
    /// Returns `(uploaded_any, findings)`.
    fn check_and_upload_volatile_ubo_pages(
        &self,
        check_slice: &[usize],
        pages: &[AtomicU64],
        buf_end: u64,
        full_cover_pages: Option<(usize, usize)>,
    ) -> (bool, PageFindings) {
        let mut findings = PageFindings::default();
        if check_slice.is_empty() {
            return (false, findings);
        }
        let is_exposed = self.is_bda_exposed();
        let may_have_bda_writes = self.may_hold_bda_writes();
        let cur_bda_epoch = self.context.bda_write_epoch();
        self.ensure_volatile_fast_hash_epoch_hi(cur_bda_epoch);
        let fast_hashes = self.volatile_fast_hashes.get_or_init(|| {
            (0..self.page_count())
                .map(|_| AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice()
        });

        // Read-only, lock-free pre-filter (works for both non-BDA and
        // BDA-exposed buffers via packed `(bda_epoch16, hash48)`): hash
        // candidate unchanged (`streak <= 1`) pages against
        // `volatile_fast_hashes[p]` BEFORE locking `volatile_page_hashes` or
        // touching `BatchStream`/scratch. Matches reset streak to `0` and
        // return with 0 locks, 0 writes, and 0 `BatchStream` touches.
        let mut rem_inline = [0usize; 17];
        let mut rem_vec: Vec<usize> = Vec::new();
        let mut rem_len = 0usize;
        let mut fast_checked = 0u32;
        let mut fast_unchanged = 0u32;

        let active_slice: &[usize] = {
            {
                let mut push_rem = |p: usize| {
                    if rem_len < rem_inline.len() {
                        rem_inline[rem_len] = p;
                        rem_len += 1;
                    } else {
                        if rem_vec.is_empty() {
                            rem_vec.extend_from_slice(&rem_inline);
                        }
                        rem_vec.push(p);
                    }
                };
                let mut try_fast_page = |p: usize, words_opt: Option<&[AtomicU64]>| {
                    let page_addr = self.address + (p as u64) * PAGE_SIZE;
                    let page_len = (buf_end - page_addr).min(PAGE_SIZE) as usize;
                    let prev_val = pages[p].load(Ordering::Relaxed);
                    let prev_streak = Self::volatile_page_streak(prev_val);
                    let fast_tag = fast_hashes.get(p).map_or(0, |s| s.load(Ordering::Acquire));
                    if fast_tag != 0 && prev_streak <= 1 && (page_len & 7) == 0 {
                        let hash = match words_opt {
                            Some(words) => Some(hash_words_128(words)),
                            None => self.physical_memory.with_backing_slice(
                                page_addr,
                                page_len,
                                hash_words_128,
                            ),
                        };
                        if let Some((h_lo, _)) = hash {
                            if Self::fast_hash_tag_matches(
                                fast_tag,
                                h_lo,
                                cur_bda_epoch,
                                may_have_bda_writes,
                            ) {
                                let cleared_bit = prev_val & Self::VOLATILE_HASH_CLEARED_BIT;
                                if prev_val != cleared_bit {
                                    pages[p].store(cleared_bit, Ordering::Release);
                                }
                                fast_checked += 1;
                                fast_unchanged += 1;
                                return;
                            }
                        }
                    }
                    push_rem(p);
                };

                let first_p = check_slice[0];
                let last_p = check_slice[check_slice.len() - 1];
                let is_contiguous = last_p - first_p + 1 == check_slice.len();
                let hoisted_fast = if is_contiguous {
                    let first_addr = self.address + (first_p as u64) * PAGE_SIZE;
                    let last_end = (self.address + ((last_p + 1) as u64) * PAGE_SIZE).min(buf_end);
                    let total_len = (last_end - first_addr) as usize;
                    if (total_len & 7) == 0 {
                        self.physical_memory
                            .with_backing_slice(first_addr, total_len, |all_words| {
                                for &p in check_slice {
                                    let page_addr = self.address + (p as u64) * PAGE_SIZE;
                                    let page_len = (buf_end - page_addr).min(PAGE_SIZE) as usize;
                                    let word_start = (p - first_p) * (PAGE_SIZE as usize / 8);
                                    let word_len = page_len >> 3;
                                    try_fast_page(
                                        p,
                                        Some(&all_words[word_start..word_start + word_len]),
                                    );
                                }
                            })
                            .is_some()
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !hoisted_fast {
                    for &p in check_slice {
                        try_fast_page(p, None);
                    }
                }
            }
            if rem_vec.is_empty() {
                &rem_inline[..rem_len]
            } else {
                &rem_vec
            }
        };

        if active_slice.is_empty() {
            if ext_flush_diag_enabled() {
                PAGES_CHECKED.fetch_add(u64::from(fast_checked), Ordering::Relaxed);
                PAGES_UNCHANGED.fetch_add(u64::from(fast_unchanged), Ordering::Relaxed);
            }
            return (false, findings);
        }

        // Verify remaining pages under `volatile_page_hashes` OUTSIDE any
        // `BatchStream` lock, uploading ONLY changed full 4 KiB spans after
        // dropping `vh`.
        let scratch_need = active_slice.len().saturating_mul(PAGE_SIZE as usize);
        let mut spans = BUFFER_SYNC_SPANS.take();
        spans.clear();
        let uploaded_any = with_sync_scratch(scratch_need, |scratch| {
            let mut packed_len = 0usize;
            let mut uploaded = false;
            let mut vh = self.volatile_page_hashes.lock();
            let check_bda_epoch = self.context.bda_write_epoch();
            self.ensure_volatile_fast_hash_epoch_hi_locked(&vh, check_bda_epoch);
            let mut check = PageCheck {
                bda_epoch: check_bda_epoch,
                honor_bda_epoch: may_have_bda_writes,
                volatile: true,
                is_exposed,
                frame: self.context.frame_number() as u32,
                findings: &mut findings,
            };
            let mut any_hash_stored = false;
            let mut unchanged_pages = fast_unchanged;
            let mut checked_pages = fast_checked;

            let mut process_page =
                |p: usize,
                 words_opt: Option<&[AtomicU64]>,
                 vh: &mut parking_lot::MutexGuard<'_, VolatilePageHashes>| {
                    let page_addr = self.address + (p as u64) * PAGE_SIZE;
                    let page_len = (buf_end - page_addr).min(PAGE_SIZE) as usize;
                    let prev_val = pages[p].load(Ordering::Relaxed);
                    let prev_streak = Self::volatile_page_streak(prev_val);
                    let was_hash_cleared = (prev_val & Self::VOLATILE_HASH_CLEARED_BIT) != 0;
                    checked_pages += 1;

                    let last = vh.hashes.get(p).copied().unwrap_or(NO_PAGE_HASH);
                    let can_try_in_place = prev_streak == 0
                        && (page_len & 7) == 0
                        && last != NO_PAGE_HASH
                        && last.0 == page_len as u32
                        && check.is_current(vh, p)
                        && vh.history.get(p).is_some_and(|h| h.unchanged_checks >= 1);

                    if can_try_in_place {
                        let in_place_hash = match words_opt {
                            Some(words) => Some(hash_words_128(words)),
                            None => self.physical_memory.with_backing_slice(
                                page_addr,
                                page_len,
                                hash_words_128,
                            ),
                        };
                        if in_place_hash == Some((last.1, last.2)) {
                            vh.note_volatile_check(false);
                            if page_len as u64 == PAGE_SIZE {
                                check.record(vh, p, true, false);
                            }
                            if let Some(slot) = fast_hashes.get(p) {
                                slot.store(
                                    Self::pack_fast_hash_tag(last.1, check.bda_epoch),
                                    Ordering::Release,
                                );
                            }
                            if prev_val != 0 {
                                pages[p].store(0, Ordering::Release);
                            }
                            unchanged_pages += 1;
                            return;
                        }
                    }

                    if packed_len + page_len > scratch.len() {
                        // Flush packed batch outside `vh` only if scratch overflows
                        // (> 1 MiB, impossible for <= 64 KiB UBOs, kept for safety).
                        parking_lot::MutexGuard::unlocked(vh, || {
                            if !spans.is_empty() {
                                self.upload_spans(&spans, &scratch[..packed_len], true);
                                spans.clear();
                                uploaded = true;
                            }
                        });
                        packed_len = 0;
                    }

                    let page = &mut scratch[packed_len..packed_len + page_len];
                    let hash = match words_opt {
                        Some(words) => copy_and_hash_128(words, page),
                        None => self.copy_and_hash_guest(page_addr, page),
                    };
                    if self.check_page(
                        page_addr,
                        page_len,
                        hash,
                        vh,
                        &mut check,
                        &mut any_hash_stored,
                    ) {
                        if let Some(slot) = fast_hashes.get(p) {
                            slot.store(
                                Self::pack_fast_hash_tag(hash.0, check.bda_epoch),
                                Ordering::Release,
                            );
                        }
                        if prev_val != 0 {
                            pages[p].store(0, Ordering::Release);
                        }
                        unchanged_pages += 1;
                    } else {
                        let new_streak = if was_hash_cleared {
                            1
                        } else {
                            (prev_streak + 1).min(3)
                        };
                        pages[p]
                            .store(new_streak << Self::VOLATILE_STREAK_SHIFT, Ordering::Release);
                        let offset = (page_addr - self.address) as i32;
                        match spans.last_mut() {
                            Some(last_span) if last_span.0 + last_span.2 as i32 == offset => {
                                last_span.2 += page_len;
                            }
                            _ => spans.push((offset, packed_len, page_len)),
                        }
                        packed_len += page_len;
                    }
                };

            let first_p = active_slice[0];
            let last_p = active_slice[active_slice.len() - 1];
            let is_contiguous = last_p - first_p + 1 == active_slice.len();
            let hoisted = if is_contiguous {
                let first_addr = self.address + (first_p as u64) * PAGE_SIZE;
                let last_end = (self.address + ((last_p + 1) as u64) * PAGE_SIZE).min(buf_end);
                let total_len = (last_end - first_addr) as usize;
                if (total_len & 7) == 0 {
                    self.physical_memory
                        .with_backing_slice(first_addr, total_len, |all_words| {
                            for &p in active_slice {
                                let page_addr = self.address + (p as u64) * PAGE_SIZE;
                                let page_len = (buf_end - page_addr).min(PAGE_SIZE) as usize;
                                let word_start = (p - first_p) * (PAGE_SIZE as usize / 8);
                                let word_len = page_len >> 3;
                                process_page(
                                    p,
                                    Some(&all_words[word_start..word_start + word_len]),
                                    &mut vh,
                                );
                            }
                        })
                        .is_some()
                } else {
                    false
                }
            } else {
                false
            };

            if !hoisted {
                for &p in active_slice {
                    process_page(p, None, &mut vh);
                }
            }

            if any_hash_stored {
                self.volatile_hash_gen.fetch_add(1, Ordering::Release);
            }
            let likely = vh.are_changes_likely();
            if self.volatile_changes_likely.load(Ordering::Relaxed) != likely {
                self.volatile_changes_likely
                    .store(likely, Ordering::Relaxed);
            }
            drop(vh);
            if !spans.is_empty() {
                if let Some((fc_first, fc_last)) = full_cover_pages {
                    let fc_start = self.address + (fc_first as u64) * PAGE_SIZE;
                    let fc_end = (self.address + ((fc_last + 1) as u64) * PAGE_SIZE).min(buf_end);
                    let fc_len = fc_end.saturating_sub(fc_start);
                    let already_full = spans.len() == 1
                        && spans[0].0 == (fc_start - self.address) as i32
                        && spans[0].2 == fc_len as usize;
                    if already_full {
                        self.upload_spans(&spans, &scratch[..packed_len], true);
                    } else if fc_len > 0 {
                        with_sync_bytes(
                            &self.physical_memory,
                            fc_start,
                            fc_len as usize,
                            |bytes| {
                                self.upload_copied(fc_start, bytes, true);
                            },
                        );
                    }
                } else {
                    self.upload_spans(&spans, &scratch[..packed_len], true);
                }
                spans.clear();
                uploaded = true;
            }
            if ext_flush_diag_enabled() {
                PAGES_CHECKED.fetch_add(u64::from(checked_pages), Ordering::Relaxed);
                PAGES_UNCHANGED.fetch_add(u64::from(unchanged_pages), Ordering::Relaxed);
            }
            uploaded
        });
        spans.clear();
        BUFFER_SYNC_SPANS.set(spans);
        (uploaded_any, findings)
    }

    /// Re-verifies that no intervening force-dirty, GPU write, inline dirty,
    /// or non-volatile transition invalidated `[sync_start, sync_start + sync_len)`
    /// before stamping `volatile_page_verified_cpu_gen`.
    #[inline]
    fn can_stamp_volatile_verified(
        &self,
        granular: &MultiRegionHandle,
        sync_start: u64,
        sync_len: u64,
        fdg: u64,
        gfdg: u64,
    ) -> bool {
        self.force_dirty_gen.load(Ordering::Acquire) == fdg
            && self.granular_fdg() == gfdg
            && !(self.has_modified_ranges.load(Ordering::Acquire)
                && self.is_modified(sync_start, sync_len))
            && !self.has_inline_dirty_overlapping(sync_start, sync_len)
            && !granular.is_range_clean_fast(sync_start, sync_len)
            && granular.is_range_volatile_only_fast(sync_start, sync_len)
    }

    /// Atomically claims `dirty_start..dirty_end` ahead of a full-page volatile
    /// upload when `covers(dirty_start, dirty_end)` confirms the full-page pass
    /// will read and upload every byte of that inline dirty span (eliminating
    /// inline + full-page double uploads).
    #[inline]
    fn try_claim_inline_dirty_covered(
        &self,
        covers: impl FnOnce(u64, u64) -> bool,
    ) -> Option<(u64, u64)> {
        if self.dirty_start.load(Ordering::Acquire) == NO_DIRTY {
            return None;
        }
        let _guard = self.dirty_lock.lock();
        let dirty_start = self.dirty_start.load(Ordering::Relaxed);
        if dirty_start == NO_DIRTY {
            return None;
        }
        let dirty_end = self.dirty_end.load(Ordering::Relaxed);
        if !covers(dirty_start, dirty_end) {
            return None;
        }
        self.in_flight_inline_uploads.fetch_add(1, Ordering::AcqRel);
        self.dirty_start.store(NO_DIRTY, Ordering::Release);
        Some((dirty_start, dirty_end))
    }

    /// Completes an inline dirty span claimed by
    /// [`Self::try_claim_inline_dirty_covered`], publishing `synced_fdg = fdg`
    /// when no further inline dirties arrived concurrently.
    #[inline]
    fn release_claimed_inline_dirty(&self, fdg: u64) {
        let prev = self.in_flight_inline_uploads.fetch_sub(1, Ordering::AcqRel);
        if prev == 1
            && self.dirty_start.load(Ordering::Acquire) == NO_DIRTY
            && self.force_dirty_gen.load(Ordering::Acquire) == fdg
        {
            self.synced_fdg.store(fdg, Ordering::Release);
        }
    }

    /// Full-4 KiB-page streaming filter + upload for `streak >= 2` volatile UBO
    /// pages (`<= 17` pages = `<= 64 KiB`).
    ///
    /// Runs a lock-free `hash_words_128` pre-check against `prev_tags` outside
    /// `set_buffer_data_cpu_sync_with` when `streak == 2` (or `cand_len <= 4`
    /// or `full_cover_pages.is_some()` when `!force_upload`), only entering
    /// `BatchStream` for pages whose hash actually changed. When
    /// `full_cover_pages` is `Some((fc_first, fc_last))` (a multi-page UBO
    /// binding `<= 16 KiB` on a `bda_exposed` buffer) and any candidate page
    /// changed, uploads `[fc_first..=fc_last]` as one contiguous full-cover
    /// `set_buffer_data_cpu_sync` span so Vulkan mirror lookups hit full cover.
    /// Unchanged pages decay `streak` immediately `3 -> 0`.
    ///
    /// Returns `uploaded_mask` (bit `idx` set when `cand_slice[idx]` changed
    /// and was uploaded as a full 4 KiB page).
    #[allow(clippy::too_many_arguments)]
    fn sync_volatile_ubo_streaming_single_pass(
        &self,
        cand_slice: &[usize],
        pages: &[AtomicU64],
        buf_end: u64,
        fdg: u64,
        gfdg: u64,
        cur_bda_epoch: u64,
        may_have_bda_writes: bool,
        claimed_pages: Option<(usize, usize)>,
        has_unclaimed_inline: bool,
        full_cover_pages: Option<(usize, usize)>,
    ) -> u32 {
        let cand_len = cand_slice.len().min(17);
        if cand_len == 0 {
            return 0;
        }
        let active_cands = &cand_slice[..cand_len];
        self.ensure_volatile_fast_hash_epoch_hi(cur_bda_epoch);
        let fast_hashes_opt = self.volatile_fast_hashes.get();
        let mut prev_tags = [0u64; 17];
        let mut force_upload_mask = 0u32;
        let mut precheck_mask = 0u32;

        for (idx, &p) in active_cands.iter().enumerate() {
            let page_base = self.address + (p as u64) * PAGE_SIZE;
            let page_len = (buf_end - page_base).min(PAGE_SIZE);
            let force_upload = claimed_pages.is_some_and(|(df, dl)| p >= df && p <= dl)
                || (has_unclaimed_inline && self.has_inline_dirty_overlapping(page_base, page_len));
            if force_upload {
                force_upload_mask |= 1u32 << idx;
            }
            let prev_tag = fast_hashes_opt
                .and_then(|fh| fh.get(p))
                .map_or(0, |s| s.load(Ordering::Acquire));
            prev_tags[idx] = prev_tag;
            if !force_upload && prev_tag != 0 && (page_len & 7) == 0 {
                let cur_streak = Self::volatile_page_streak(pages[p].load(Ordering::Relaxed));
                if cur_streak == 2 || cand_len <= 4 || full_cover_pages.is_some() {
                    precheck_mask |= 1u32 << idx;
                }
            }
        }

        let mut unchanged_mask = 0u32;
        if precheck_mask != 0 {
            let first_p = active_cands[0];
            let last_p = active_cands[cand_len - 1];
            let is_contiguous = last_p >= first_p && last_p - first_p + 1 == cand_len;
            let mut check_one = |idx: usize, p: usize, words_opt: Option<&[AtomicU64]>| {
                let bit = 1u32 << idx;
                if (precheck_mask & bit) == 0 {
                    return;
                }
                let page_base = self.address + (p as u64) * PAGE_SIZE;
                let page_len = (buf_end - page_base).min(PAGE_SIZE) as usize;
                let hash = match words_opt {
                    Some(words) => Some(hash_words_128(words)),
                    None => {
                        self.physical_memory
                            .with_backing_slice(page_base, page_len, hash_words_128)
                    }
                };
                if hash.is_some_and(|(h_lo, _)| {
                    Self::fast_hash_tag_matches(
                        prev_tags[idx],
                        h_lo,
                        cur_bda_epoch,
                        may_have_bda_writes,
                    )
                }) {
                    unchanged_mask |= bit;
                }
            };
            let hoisted_pre = if is_contiguous {
                let first_addr = self.address + (first_p as u64) * PAGE_SIZE;
                let last_end = (self.address + ((last_p + 1) as u64) * PAGE_SIZE).min(buf_end);
                let total_len = (last_end - first_addr) as usize;
                if (total_len & 7) == 0 {
                    self.physical_memory
                        .with_backing_slice(first_addr, total_len, |all_words| {
                            for (idx, &p) in active_cands.iter().enumerate() {
                                if (precheck_mask & (1u32 << idx)) == 0 {
                                    continue;
                                }
                                let page_base = self.address + (p as u64) * PAGE_SIZE;
                                let page_len = (buf_end - page_base).min(PAGE_SIZE) as usize;
                                let word_start = (p - first_p) * (PAGE_SIZE as usize / 8);
                                let word_len = page_len >> 3;
                                check_one(
                                    idx,
                                    p,
                                    Some(&all_words[word_start..word_start + word_len]),
                                );
                            }
                        })
                        .is_some()
                } else {
                    false
                }
            } else {
                false
            };
            if !hoisted_pre {
                for (idx, &p) in active_cands.iter().enumerate() {
                    check_one(idx, p, None);
                }
            }
        }

        let mut upload_cands = [(0usize, 0usize); 17];
        let mut upload_cands_len = 0usize;
        for (idx, &p) in active_cands.iter().enumerate() {
            if (unchanged_mask & (1u32 << idx)) == 0 {
                upload_cands[upload_cands_len] = (idx, p);
                upload_cands_len += 1;
            }
        }

        let mut new_tags = [0u64; 17];
        let mut uploaded_spans = [(0_i32, 0_usize); 17];
        let mut uploaded_mask = 0u32;
        let mut needs_vh_invalidate = false;
        let mut inv_start = u64::MAX;
        let mut inv_end = 0u64;
        let mut span_count_out = 0usize;

        if upload_cands_len != 0 {
            if let Some((fc_first, fc_last)) = full_cover_pages {
                let fc_start = self.address + (fc_first as u64) * PAGE_SIZE;
                let fc_end = (self.address + ((fc_last + 1) as u64) * PAGE_SIZE).min(buf_end);
                let fc_len = (fc_end - fc_start) as usize;
                self.renderer.set_buffer_data_cpu_sync_with(
                    self.handle(),
                    1,
                    &mut |staging, out_spans| {
                        let dst = staging.tail_mut(fc_len);
                        let mut any_changed = false;
                        let mut copy_page = |p: usize, words_opt: Option<&[AtomicU64]>| {
                            let page_base = self.address + (p as u64) * PAGE_SIZE;
                            let page_len = (fc_end - page_base).min(PAGE_SIZE) as usize;
                            let rel_byte = (p - fc_first) * (PAGE_SIZE as usize);
                            let page_dst = &mut dst[rel_byte..rel_byte + page_len];
                            let (h_lo, _) = match words_opt {
                                Some(words) => copy_and_hash_128(words, page_dst),
                                None => self.copy_and_hash_guest(page_base, page_dst),
                            };
                            if let Some(orig_idx) = active_cands.iter().position(|&cp| cp == p) {
                                let bit = 1u32 << orig_idx;
                                if (unchanged_mask & bit) == 0 {
                                    let prev_tag = prev_tags[orig_idx];
                                    if (force_upload_mask & bit) == 0
                                        && Self::fast_hash_tag_matches(
                                            prev_tag,
                                            h_lo,
                                            cur_bda_epoch,
                                            may_have_bda_writes,
                                        )
                                    {
                                        unchanged_mask |= bit;
                                    } else {
                                        any_changed = true;
                                        new_tags[orig_idx] =
                                            Self::pack_fast_hash_tag(h_lo, cur_bda_epoch);
                                        uploaded_mask |= bit;
                                        if (pages[p].load(Ordering::Relaxed)
                                            & Self::VOLATILE_HASH_CLEARED_BIT)
                                            == 0
                                        {
                                            needs_vh_invalidate = true;
                                            inv_start = inv_start.min(page_base);
                                            inv_end = inv_end.max(page_base + page_len as u64);
                                        }
                                    }
                                }
                            }
                        };
                        let hoisted = if (fc_len & 7) == 0 {
                            self.physical_memory
                                .with_backing_slice(fc_start, fc_len, |all_words| {
                                    for p in fc_first..=fc_last {
                                        let page_base = self.address + (p as u64) * PAGE_SIZE;
                                        let page_len = (fc_end - page_base).min(PAGE_SIZE) as usize;
                                        let word_start = (p - fc_first) * (PAGE_SIZE as usize / 8);
                                        let word_len = page_len >> 3;
                                        copy_page(
                                            p,
                                            Some(&all_words[word_start..word_start + word_len]),
                                        );
                                    }
                                })
                                .is_some()
                        } else {
                            false
                        };
                        if !hoisted {
                            for p in fc_first..=fc_last {
                                copy_page(p, None);
                            }
                        }
                        if any_changed {
                            let rel = staging.commit(fc_len);
                            let offset = (fc_start - self.address) as i32;
                            out_spans[0] = (offset, rel, fc_len);
                            uploaded_spans[0] = (offset, fc_len);
                            span_count_out = 1;
                            1
                        } else {
                            span_count_out = 0;
                            0
                        }
                    },
                );
            } else {
                let u_slice = &upload_cands[..upload_cands_len];
                let u_first_p = u_slice[0].1;
                let u_last_p = u_slice[upload_cands_len - 1].1;
                let u_is_contiguous =
                    u_last_p >= u_first_p && u_last_p - u_first_p + 1 == upload_cands_len;

                self.renderer.set_buffer_data_cpu_sync_with(
                    self.handle(),
                    upload_cands_len,
                    &mut |staging, out_spans| {
                        let mut span_count = 0usize;
                        let mut handle_page =
                            |orig_idx: usize, p: usize, words_opt: Option<&[AtomicU64]>| {
                                let page_base = self.address + (p as u64) * PAGE_SIZE;
                                let page_len = (buf_end - page_base).min(PAGE_SIZE) as usize;
                                let dst = staging.tail_mut(page_len);
                                let (h_lo, _) = match words_opt {
                                    Some(words) => copy_and_hash_128(words, dst),
                                    None => self.copy_and_hash_guest(page_base, dst),
                                };
                                let tag = Self::pack_fast_hash_tag(h_lo, cur_bda_epoch);
                                let bit = 1u32 << orig_idx;
                                let prev_tag = prev_tags[orig_idx];
                                if (force_upload_mask & bit) == 0
                                    && Self::fast_hash_tag_matches(
                                        prev_tag,
                                        h_lo,
                                        cur_bda_epoch,
                                        may_have_bda_writes,
                                    )
                                {
                                    unchanged_mask |= bit;
                                    return;
                                }
                                let rel = staging.commit(page_len);
                                new_tags[orig_idx] = tag;
                                uploaded_mask |= bit;
                                if (pages[p].load(Ordering::Relaxed)
                                    & Self::VOLATILE_HASH_CLEARED_BIT)
                                    == 0
                                {
                                    needs_vh_invalidate = true;
                                    inv_start = inv_start.min(page_base);
                                    inv_end = inv_end.max(page_base + page_len as u64);
                                }
                                let offset = (page_base - self.address) as i32;
                                if span_count > 0 {
                                    let last = &mut out_spans[span_count - 1];
                                    if last.0 + last.2 as i32 == offset && last.1 + last.2 == rel {
                                        last.2 += page_len;
                                        return;
                                    }
                                }
                                out_spans[span_count] = (offset, rel, page_len);
                                span_count += 1;
                            };

                        let hoisted = if u_is_contiguous {
                            let first_addr = self.address + (u_first_p as u64) * PAGE_SIZE;
                            let last_end =
                                (self.address + ((u_last_p + 1) as u64) * PAGE_SIZE).min(buf_end);
                            let total_len = (last_end - first_addr) as usize;
                            if (total_len & 7) == 0 {
                                self.physical_memory
                                    .with_backing_slice(first_addr, total_len, |all_words| {
                                        for &(orig_idx, p) in u_slice {
                                            let page_base = self.address + (p as u64) * PAGE_SIZE;
                                            let page_len =
                                                (buf_end - page_base).min(PAGE_SIZE) as usize;
                                            let word_start =
                                                (p - u_first_p) * (PAGE_SIZE as usize / 8);
                                            let word_len = page_len >> 3;
                                            handle_page(
                                                orig_idx,
                                                p,
                                                Some(&all_words[word_start..word_start + word_len]),
                                            );
                                        }
                                    })
                                    .is_some()
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if !hoisted {
                            for &(orig_idx, p) in u_slice {
                                handle_page(orig_idx, p, None);
                            }
                        }
                        for (dst_span, &(offset, _, len)) in
                            uploaded_spans.iter_mut().zip(&out_spans[..span_count])
                        {
                            *dst_span = (offset, len);
                        }
                        span_count_out = span_count;
                        span_count
                    },
                );
            }
        }
        if span_count_out != 0 {
            if self.can_swap_backing
                && !self.host_backed.load(Ordering::Relaxed)
                && !self.backing_settled.load(Ordering::Acquire)
            {
                let mut backing_state = self.backing_state.write();
                for _ in 0..span_count_out {
                    backing_state.record_set();
                }
            }
            if self.has_virtual_deps.load(Ordering::Acquire) {
                self.copy_spans_to_dependant_virtual_buffers(&uploaded_spans[..span_count_out]);
            }
        }

        if unchanged_mask != 0 && ext_flush_diag_enabled() {
            let skipped = u64::from(unchanged_mask.count_ones());
            PAGES_CHECKED.fetch_add(skipped, Ordering::Relaxed);
            PAGES_UNCHANGED.fetch_add(skipped, Ordering::Relaxed);
        }

        // Update per-page streaming streak:
        // - `streak == 2` that changed promotes `2 -> 3`.
        // - Any unchanged check (`streak == 2` or `3`) decays immediately to `0`
        //   so steady pages return immediately to the lock-free `fast_hashes`
        //   pre-filter without touching `BatchStream`.
        if (uploaded_mask | unchanged_mask) != 0 {
            for (idx, &p) in cand_slice.iter().enumerate() {
                let bit = 1u32 << idx;
                let was_unchanged = (unchanged_mask & bit) != 0;
                let was_uploaded = (uploaded_mask & bit) != 0;
                if !was_unchanged && !was_uploaded {
                    continue;
                }
                let cur_val = pages[p].load(Ordering::Relaxed);
                let cur_streak = Self::volatile_page_streak(cur_val);
                let next_streak = if was_unchanged {
                    0
                } else {
                    let tag = new_tags.get(idx).copied().unwrap_or(0);
                    let prev_tag = prev_tags.get(idx).copied().unwrap_or(0);
                    let same_content = prev_tag != 0
                        && (prev_tag & Self::FAST_HASH_48_MASK) == (tag & Self::FAST_HASH_48_MASK);
                    if cur_streak >= 2 {
                        if same_content { 2 } else { 3 }
                    } else {
                        cur_streak
                    }
                };
                if next_streak != cur_streak {
                    pages[p].store(
                        (cur_val & !Self::VOLATILE_STREAK_MASK)
                            | (next_streak << Self::VOLATILE_STREAK_SHIFT),
                        Ordering::Release,
                    );
                }
            }
        }

        if uploaded_mask == 0 {
            return 0;
        }

        // Invalidate full-page cached hashes for streaming-uploaded pages once
        // so `synchronize_memory_exact` / `check_page` never mistakes a stale
        // full-4 KiB hash for current; `VOLATILE_HASH_CLEARED_BIT` prevents
        // redundant `volatile_page_hashes` locking on subsequent streaming binds.
        if needs_vh_invalidate
            && self.has_volatile_hashes.load(Ordering::Acquire)
            && inv_end > inv_start
        {
            self.invalidate_volatile_hashes_range(inv_start, inv_end - inv_start);
        }
        // Publish fresh lock-free fast hashes for the exact bytes just uploaded
        // (unless a concurrent inline/tracked dirty arrived mid-upload) so
        // unchanged `streak == 2` pages skip subsequent uploads completely.
        if self.force_dirty_gen.load(Ordering::Acquire) == fdg
            && self.granular_fdg() == gfdg
            && (!may_have_bda_writes || self.context.bda_write_epoch() == cur_bda_epoch)
        {
            let fast_hashes = self.volatile_fast_hashes.get_or_init(|| {
                (0..self.page_count())
                    .map(|_| AtomicU64::new(0))
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            });
            for (idx, &p) in cand_slice.iter().enumerate() {
                if (uploaded_mask & (1u32 << idx)) == 0 {
                    continue;
                }
                let tag = new_tags.get(idx).copied().unwrap_or(0);
                if tag != 0 {
                    if let Some(slot) = fast_hashes.get(p) {
                        slot.store(tag, Ordering::Release);
                    }
                }
            }
        }
        uploaded_mask
    }

    /// Fast UBO-only volatile synchronization for `[address, address + size)`
    /// at `cur_cpu_gen` (`!= 0`), bypassing `MultiRegionHandle::seq.lock()` and
    /// `sequence_bitmap` when the page-aligned span is volatile-only and free
    /// of overlapping GPU-modified ranges and virtual dependencies.
    ///
    /// For granular streaming UBOs (`size <= 64 KiB`, without BDA write
    /// exposure) during the 62/64 streaming window (`(frame & 63) >= 2`),
    /// `streak >= 2` pages are pre-filtered lock-free against
    /// `volatile_fast_hashes` so unchanged pages skip uploading completely;
    /// changed pages upload as coalesced full 4 KiB pages with zero `vh.lock()`.
    /// Sampling frames `(frame & 63) < 2` and non-granular (`<= 4 KiB`)
    /// volatile UBOs run the hashed `check_and_upload_volatile_ubo_pages` path.
    /// Overlapping inline dirty spans are flushed inline-only when `page_gen`
    /// already matches `cur_cpu_gen`, or claimed into the single full-page
    /// upload when `cur_cpu_gen` also bumped (zero double uploads).
    ///
    /// Returns `(did_upload, all_volatile)`: full 4 KiB pages are always
    /// uploaded and verified on every path (allowing per-slot caches to cover
    /// all remaining slices on the same 4 KiB page in O(1)), and `all_volatile`
    /// is `true` iff every covered 4 KiB page is confirmed non-clean volatile
    /// and stamped at `cur_cpu_gen`.
    pub fn synchronize_volatile_ubo_exact(
        &self,
        address: u64,
        size: u64,
        cur_cpu_gen: u32,
    ) -> (bool, bool) {
        self.synchronize_volatile_ubo_exact_inner(address, size, cur_cpu_gen, false)
    }

    /// Like [`Self::synchronize_volatile_ubo_exact`] when the caller has
    /// already confirmed every dirty page overlapping `[address, address + size)`
    /// is volatile-only, skipping a duplicate `is_range_volatile_only_fast`
    /// bitmap walk.
    #[inline]
    pub fn synchronize_volatile_ubo_exact_verified(
        &self,
        address: u64,
        size: u64,
        cur_cpu_gen: u32,
    ) -> (bool, bool) {
        self.synchronize_volatile_ubo_exact_inner(address, size, cur_cpu_gen, true)
    }

    fn synchronize_volatile_ubo_exact_inner(
        &self,
        address: u64,
        size: u64,
        cur_cpu_gen: u32,
        already_verified_volatile: bool,
    ) -> (bool, bool) {
        if size == 0 {
            return (false, false);
        }
        let fdg = self.force_dirty_gen.load(Ordering::Acquire);
        let gfdg = self.granular_fdg();
        let bda_full_cover = self.is_bda_exposed() && size <= BDA_UBO_FULL_COVER_MAX_SIZE;
        let fallback = || {
            let did_upload = self.synchronize_memory_inner(address, size, true, false);
            if did_upload && bda_full_cover {
                let req_mod = self.has_modified_ranges.load(Ordering::Acquire)
                    && self.is_modified(address, size);
                if !req_mod {
                    let buf_end = self.end_address();
                    let clamped_start = address.max(self.address);
                    let clamped_end = address.saturating_add(size).min(buf_end);
                    if clamped_end > clamped_start {
                        let page_start = (clamped_start & !PAGE_MASK).max(self.address);
                        let page_end =
                            (clamped_end.saturating_add(PAGE_MASK) & !PAGE_MASK).min(buf_end);
                        let multi_page = page_end.saturating_sub(page_start) > PAGE_SIZE;
                        let sibling_mod = self.has_modified_ranges.load(Ordering::Acquire)
                            && self.is_modified(page_start, page_end - page_start);
                        if sibling_mod {
                            let cov_len = (clamped_end - clamped_start) as usize;
                            with_sync_bytes(
                                &self.physical_memory,
                                clamped_start,
                                cov_len,
                                |bytes| {
                                    self.upload_copied(clamped_start, bytes, true);
                                },
                            );
                        } else if multi_page {
                            let cov_len = (page_end - page_start) as usize;
                            with_sync_bytes(&self.physical_memory, page_start, cov_len, |bytes| {
                                self.upload_copied(page_start, bytes, true);
                            });
                        }
                    }
                }
            }
            if cur_cpu_gen != 0
                && self.force_dirty_gen.load(Ordering::Acquire) == fdg
                && self.granular_fdg() == gfdg
                && !self.has_inline_dirty_overlapping(address, size)
            {
                self.mark_range_volatile_verified_for_cpu_gen(address, size, cur_cpu_gen);
            }
            (did_upload, false)
        };
        if cur_cpu_gen == 0 || self.has_pending_virtual_writes_fast() {
            return fallback();
        }
        // Handle non-granular (`<= 4 KiB`) volatile UBOs cleanly without
        // unconditionally returning `(true, true)`, flushing inline-only at the
        // same `cur_cpu_gen` and running lock-free fast-hashed checks on bumps.
        if !self.use_granular {
            if !already_verified_volatile && !self.is_non_granular_volatile_only() {
                return fallback();
            }
            let buf_size = self.size();
            if self.has_modified_ranges.load(Ordering::Acquire)
                && self.is_modified(self.address, buf_size)
            {
                return fallback();
            }
            let cur_gen_u64 = u64::from(cur_cpu_gen);
            let val = self.non_granular_verified_cpu_gen.load(Ordering::Acquire);
            let page_gen = val & !Self::VOLATILE_META_MASK;
            if page_gen == cur_gen_u64 {
                let inline_up = if self.has_inline_dirty_overlapping(self.address, buf_size) {
                    let (up, _) = self.sync_inline_dirty_with_fdg(self.address, buf_size, fdg);
                    if up {
                        self.whole_clean_probe_seq
                            .store(i32::MIN, Ordering::Release);
                    }
                    up
                } else {
                    false
                };
                return (inline_up, true);
            }
            let may_have_bda_writes = self.may_hold_bda_writes();
            let buf_end = self.end_address();
            // Claim any pending inline dirty span BEFORE reading guest RAM so
            // the single full-buffer hashed upload covers both CPU writes and
            // the inline span without double-uploading.
            let claimed_inline = self.try_claim_inline_dirty_covered(|d_start, d_end| {
                d_start >= self.address && d_end <= buf_end
            });
            if let Some((d_start, d_end)) = claimed_inline {
                self.invalidate_volatile_hashes_range(d_start, d_end - d_start);
            }
            let can_stamp_ng = || {
                self.force_dirty_gen.load(Ordering::Acquire) == fdg
                    && self.granular_fdg() == gfdg
                    && !(self.has_modified_ranges.load(Ordering::Acquire)
                        && self.is_modified(self.address, buf_size))
                    && !self.has_inline_dirty_overlapping(self.address, buf_size)
                    && self.is_non_granular_volatile_only()
            };
            let (mut uploaded_any, findings) = if (self.address & PAGE_MASK) == 0 {
                let ng_pages = std::slice::from_ref(&self.non_granular_verified_cpu_gen);
                self.check_and_upload_volatile_ubo_pages(&[0], ng_pages, buf_end, None)
            } else {
                let mut findings = PageFindings::default();
                let (unchanged_pages, checked_pages) = self.load_region_hashed_inner(
                    self.address,
                    buf_size,
                    true,
                    true,
                    true,
                    None,
                    &mut findings,
                );
                (unchanged_pages < checked_pages, findings)
            };
            if claimed_inline.is_some() {
                self.release_claimed_inline_dirty(fdg);
            }
            if self.has_inline_dirty_overlapping(self.address, buf_size) {
                let (up, _) = self.sync_inline_dirty_with_fdg(self.address, buf_size, fdg);
                uploaded_any |= up;
            }
            if uploaded_any {
                self.whole_clean_probe_seq
                    .store(i32::MIN, Ordering::Release);
            }
            if !findings.is_empty() {
                let honor_bda = may_have_bda_writes;
                self.apply_findings(findings, &|m_addr, m_size| {
                    let ranges = if self.has_modified_ranges.load(Ordering::Acquire) {
                        self.modified_ranges.get().map(Arc::as_ref)
                    } else {
                        None
                    };
                    let load_volatile = |addr: u64, sz: u64, cpu_sync: bool| {
                        let mut ignored = PageFindings::default();
                        self.load_region_hashed_inner(
                            addr,
                            sz,
                            honor_bda,
                            true,
                            cpu_sync,
                            None,
                            &mut ignored,
                        );
                    };
                    self.region_modified_inner(m_addr, m_size, ranges, &load_volatile);
                });
            }
            let stamped = can_stamp_ng();
            if stamped {
                let meta_bits = self.non_granular_verified_cpu_gen.load(Ordering::Relaxed)
                    & (Self::VOLATILE_HASH_CLEARED_BIT | Self::VOLATILE_STREAK_MASK);
                self.non_granular_verified_cpu_gen
                    .store(cur_gen_u64 | meta_bits, Ordering::Release);
            }
            return (uploaded_any, stamped);
        }

        if (self.address & PAGE_MASK) != 0 {
            return fallback();
        }
        let Some(ref granular) = self.memory_tracking_granular else {
            return fallback();
        };
        let Some((first_page, last_page)) = self.volatile_verified_page_bounds(address, size)
        else {
            return fallback();
        };
        let buf_end = self.end_address();
        let sync_start = self.address + (first_page as u64) * PAGE_SIZE;
        let sync_end = (self.address + ((last_page + 1) as u64) * PAGE_SIZE).min(buf_end);
        let sync_len = sync_end.saturating_sub(sync_start);
        if sync_len == 0
            || (self.has_modified_ranges.load(Ordering::Acquire) && self.is_modified(address, size))
        {
            return fallback();
        }
        let (mut span_all_dirty, span_all_clean) = if already_verified_volatile {
            (None, false)
        } else {
            match granular.classify_range_fast(sync_start, sync_len) {
                MultiRegionHandle::RANGE_VOLATILE_ALL => (Some(true), false),
                MultiRegionHandle::RANGE_VOLATILE_PARTIAL => (Some(false), false),
                MultiRegionHandle::RANGE_CLEAN => (Some(false), true),
                _ => return fallback(),
            }
        };
        let pages = self.volatile_page_verified_cpu_gen.get_or_init(|| {
            (0..self.page_count())
                .map(|_| AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice()
        });
        if last_page >= pages.len() {
            return fallback();
        }

        // Per-page streaming eligibility window: UBOs `<= 64 KiB` outside the
        // 2/64 sampling frames `(frame & 63) < 2`. Enabled even when
        // `may_hold_bda_writes()` is true because `volatile_fast_hashes` packs
        // `(bda_epoch16, hash48)` with exact BDA ABA parity.
        let may_have_bda_writes = self.may_hold_bda_writes();
        let cur_bda_epoch = self.context.bda_write_epoch();
        let can_stream_window = size <= 65_536 && (self.context.frame_number() & 63) >= 2;
        let cur_gen_u64 = u64::from(cur_cpu_gen);

        // Partition unverified dirty pages into `stream_cand` (`streak >= 2`
        // in the streaming window) and `to_check` (`streak < 2` or sampling
        // frame). `size <= 65_536` spans at most 17 pages, so `stream_cand`
        // always fits in `[usize; 17]` on the stack.
        let mut stream_cand = [0usize; 17];
        let mut stream_cand_len = 0usize;
        let mut to_check = [0usize; 17];
        let mut to_check_vec: Vec<usize> = Vec::new();
        let mut to_check_len = 0usize;
        let mut any_clean_unstamped = false;
        let mut all_volatile = true;

        for (offset, page_slot) in pages[first_page..=last_page].iter().enumerate() {
            let val = page_slot.load(Ordering::Acquire);
            let page_gen = val & !Self::VOLATILE_META_MASK;
            if page_gen == cur_gen_u64 {
                if (val & Self::VOLATILE_PAGE_CLEAN_BIT) != 0 {
                    all_volatile = false;
                }
                continue;
            }
            let p = first_page + offset;
            if span_all_clean {
                any_clean_unstamped = true;
                all_volatile = false;
                continue;
            }
            let known_dirty = match span_all_dirty {
                Some(all_dirty) => all_dirty,
                None if first_page < last_page => {
                    let all_dirty = granular.is_range_all_dirty_fast(sync_start, sync_len);
                    span_all_dirty = Some(all_dirty);
                    all_dirty
                }
                None => false,
            };
            if !known_dirty {
                let page_addr = self.address + (p as u64) * PAGE_SIZE;
                let page_len = (buf_end - page_addr).min(PAGE_SIZE);
                if granular.is_range_clean_fast(page_addr, page_len) {
                    any_clean_unstamped = true;
                    all_volatile = false;
                    continue;
                }
            }
            if can_stream_window
                && Self::volatile_page_streak(val) >= 2
                && stream_cand_len < stream_cand.len()
            {
                stream_cand[stream_cand_len] = p;
                stream_cand_len += 1;
            } else if to_check_len < to_check.len() {
                to_check[to_check_len] = p;
                to_check_len += 1;
            } else {
                if to_check_vec.is_empty() {
                    to_check_vec.extend_from_slice(&to_check);
                }
                to_check_vec.push(p);
            }
        }

        let cand_slice = &stream_cand[..stream_cand_len];
        let check_slice: &[usize] = if to_check_vec.is_empty() {
            &to_check[..to_check_len]
        } else {
            &to_check_vec
        };

        // Check overlapping inline dirties ONCE upfront so clean streaming UBOs
        // avoid repeated `dirty_start` / range-overlap checks across passes.
        let has_inline_dirty = self.has_inline_dirty_overlapping(sync_start, sync_len);

        // No full pages need uploading or checking: flush only any overlapping
        // inline dirty span (zero full-page reads/hashing/uploads) and stamp
        // clean pages.
        if cand_slice.is_empty() && check_slice.is_empty() {
            let inline_up = if has_inline_dirty {
                let (up, _) = self.sync_inline_dirty_with_fdg(sync_start, sync_len, fdg);
                if up {
                    self.whole_clean_probe_seq
                        .store(i32::MIN, Ordering::Release);
                }
                up
            } else {
                false
            };
            if any_clean_unstamped
                && self.can_stamp_volatile_verified(granular, sync_start, sync_len, fdg, gfdg)
            {
                for page in &pages[first_page..=last_page] {
                    let val = page.load(Ordering::Relaxed);
                    if (val & !Self::VOLATILE_META_MASK) != cur_gen_u64 {
                        page.store(
                            cur_gen_u64
                                | Self::VOLATILE_PAGE_CLEAN_BIT
                                | (val & Self::VOLATILE_META_MASK),
                            Ordering::Release,
                        );
                    }
                }
            }
            return (inline_up, all_volatile);
        }

        // Guard against clobbering a sibling GPU-modified sub-range on the same
        // 4 KiB page before doing any full-4 KiB page check/upload.
        if self.has_modified_ranges.load(Ordering::Acquire)
            && self.is_modified(sync_start, sync_len)
        {
            return fallback();
        }

        let full_cover_pages =
            (bda_full_cover && first_page < last_page).then_some((first_page, last_page));

        // Claim any overlapping inline dirty span whose pages are ALL covered
        // by `cand_slice ∪ check_slice` BEFORE reading guest RAM, so the
        // single-pass full-page upload carries the inline write in one upload
        // (zero double upload). Any straddling or concurrent inline dirty is
        // flushed below.
        let claimed_inline = if has_inline_dirty {
            self.try_claim_inline_dirty_covered(|d_start, d_end| {
                if d_start < self.address || d_end > buf_end {
                    return false;
                }
                let Some((d_first, d_last)) =
                    self.volatile_verified_page_bounds(d_start, d_end - d_start)
                else {
                    return false;
                };
                (d_first..=d_last).all(|dp| cand_slice.contains(&dp) || check_slice.contains(&dp))
            })
        } else {
            None
        };
        let claimed_pages = if let Some((d_start, d_end)) = claimed_inline {
            self.invalidate_volatile_hashes_range(d_start, d_end - d_start);
            self.volatile_verified_page_bounds(d_start, d_end - d_start)
        } else {
            None
        };
        let has_unclaimed_inline = has_inline_dirty && claimed_inline.is_none();

        // Fast pure-streaming path: all unverified dirty pages have
        // `streak >= 2` -> ONE hoisted `with_backing_slice` pass calling
        // `copy_and_hash_128` once per 4 KiB page directly into `BatchStream`
        // (zero `vh.lock()`, zero double-read, zero scratch copy).
        if !cand_slice.is_empty() && check_slice.is_empty() {
            let uploaded_mask = self.sync_volatile_ubo_streaming_single_pass(
                cand_slice,
                pages,
                buf_end,
                fdg,
                gfdg,
                cur_bda_epoch,
                may_have_bda_writes,
                claimed_pages,
                has_unclaimed_inline,
                full_cover_pages,
            );
            let mut uploaded = uploaded_mask != 0;
            if claimed_inline.is_some() {
                self.release_claimed_inline_dirty(fdg);
            }
            let fdg_same = self.force_dirty_gen.load(Ordering::Acquire) == fdg;
            if (has_unclaimed_inline || !fdg_same)
                && self.has_inline_dirty_overlapping(sync_start, sync_len)
            {
                let (up, _) = self.sync_inline_dirty_with_fdg(sync_start, sync_len, fdg);
                uploaded |= up;
            }
            if uploaded {
                self.whole_clean_probe_seq
                    .store(i32::MIN, Ordering::Release);
            }
            // Folded stamp guard: every page in `cand_slice` already had
            // `streak >= 2` (confirmed volatile, which only this GPU thread can
            // demote). When clean pages share the span and entry skipped the
            // volatile-only walk, re-verify `is_range_volatile_only_fast`
            // before stamping clean pages.
            let range_mod = self.has_modified_ranges.load(Ordering::Acquire)
                && self.is_modified(sync_start, sync_len);
            let clean_ok = !any_clean_unstamped
                || !already_verified_volatile
                || granular.is_range_volatile_only_fast(sync_start, sync_len);
            let can_stamp = fdg_same
                && self.force_dirty_gen.load(Ordering::Acquire) == fdg
                && self.granular_fdg() == gfdg
                && !range_mod
                && clean_ok
                && !self.has_inline_dirty_overlapping(sync_start, sync_len);
            if can_stamp {
                for (idx, &p) in cand_slice.iter().enumerate() {
                    if (uploaded_mask & (1u32 << idx)) != 0 {
                        let streak_bits =
                            pages[p].load(Ordering::Relaxed) & Self::VOLATILE_STREAK_MASK;
                        pages[p].store(
                            cur_gen_u64 | Self::VOLATILE_HASH_CLEARED_BIT | streak_bits,
                            Ordering::Release,
                        );
                    } else {
                        let val = pages[p].load(Ordering::Relaxed);
                        pages[p].store(
                            cur_gen_u64
                                | (val
                                    & (Self::VOLATILE_HASH_CLEARED_BIT
                                        | Self::VOLATILE_STREAK_MASK)),
                            Ordering::Release,
                        );
                    }
                }
                if any_clean_unstamped {
                    for page in &pages[first_page..=last_page] {
                        let val = page.load(Ordering::Relaxed);
                        if (val & !Self::VOLATILE_META_MASK) != cur_gen_u64 {
                            page.store(
                                cur_gen_u64
                                    | Self::VOLATILE_PAGE_CLEAN_BIT
                                    | (val & Self::VOLATILE_META_MASK),
                                Ordering::Release,
                            );
                        }
                    }
                }
            }
            return (uploaded, all_volatile && can_stamp);
        }

        // Mixed or pure-hashed path: single-pass stream any `streak >= 2` full
        // pages and single-pass hash `check_slice` (`streak < 2` or sampling frame).
        let uploaded_mask = if cand_slice.is_empty() {
            0
        } else {
            self.sync_volatile_ubo_streaming_single_pass(
                cand_slice,
                pages,
                buf_end,
                fdg,
                gfdg,
                cur_bda_epoch,
                may_have_bda_writes,
                claimed_pages,
                has_unclaimed_inline,
                full_cover_pages,
            )
        };
        let streamed_any = uploaded_mask != 0;
        let (hashed_any, findings) =
            self.check_and_upload_volatile_ubo_pages(check_slice, pages, buf_end, full_cover_pages);
        if claimed_inline.is_some() {
            self.release_claimed_inline_dirty(fdg);
        }
        let fdg_same = self.force_dirty_gen.load(Ordering::Acquire) == fdg;
        let inline_up = if (has_unclaimed_inline || !fdg_same)
            && self.has_inline_dirty_overlapping(sync_start, sync_len)
        {
            let (up, _) = self.sync_inline_dirty_with_fdg(sync_start, sync_len, fdg);
            up
        } else {
            false
        };
        let uploaded_any = streamed_any || hashed_any || inline_up;

        if uploaded_any {
            self.whole_clean_probe_seq
                .store(i32::MIN, Ordering::Release);
        }
        let had_findings = !findings.is_empty();
        if had_findings {
            let honor_bda = self.may_hold_bda_writes();
            self.apply_findings(findings, &|m_addr, m_size| {
                let ranges = if self.has_modified_ranges.load(Ordering::Acquire) {
                    self.modified_ranges.get().map(Arc::as_ref)
                } else {
                    None
                };
                let load_volatile = |addr: u64, sz: u64, cpu_sync: bool| {
                    let mut ignored = PageFindings::default();
                    self.load_region_hashed_inner(
                        addr,
                        sz,
                        honor_bda,
                        true,
                        cpu_sync,
                        None,
                        &mut ignored,
                    );
                };
                self.region_modified_inner(m_addr, m_size, ranges, &load_volatile);
            });
        }
        let can_stamp = if had_findings {
            self.can_stamp_volatile_verified(granular, sync_start, sync_len, fdg, gfdg)
        } else {
            let range_mod = self.has_modified_ranges.load(Ordering::Acquire)
                && self.is_modified(sync_start, sync_len);
            fdg_same
                && self.force_dirty_gen.load(Ordering::Acquire) == fdg
                && self.granular_fdg() == gfdg
                && !range_mod
                && !self.has_inline_dirty_overlapping(sync_start, sync_len)
        };
        if can_stamp {
            for (idx, &p) in cand_slice.iter().enumerate() {
                if (uploaded_mask & (1u32 << idx)) != 0 {
                    let streak_bits = pages[p].load(Ordering::Relaxed) & Self::VOLATILE_STREAK_MASK;
                    pages[p].store(
                        cur_gen_u64 | Self::VOLATILE_HASH_CLEARED_BIT | streak_bits,
                        Ordering::Release,
                    );
                } else {
                    let val = pages[p].load(Ordering::Relaxed);
                    pages[p].store(
                        cur_gen_u64
                            | (val
                                & (Self::VOLATILE_HASH_CLEARED_BIT | Self::VOLATILE_STREAK_MASK)),
                        Ordering::Release,
                    );
                }
            }
            for &p in check_slice {
                let meta_bits = pages[p].load(Ordering::Relaxed)
                    & (Self::VOLATILE_HASH_CLEARED_BIT | Self::VOLATILE_STREAK_MASK);
                let clean_bit = if had_findings {
                    let page_addr = self.address + (p as u64) * PAGE_SIZE;
                    let page_len = (buf_end - page_addr).min(PAGE_SIZE);
                    if granular.is_range_clean_fast(page_addr, page_len) {
                        all_volatile = false;
                        Self::VOLATILE_PAGE_CLEAN_BIT
                    } else {
                        0
                    }
                } else {
                    0
                };
                pages[p].store(cur_gen_u64 | clean_bit | meta_bits, Ordering::Release);
            }
            if any_clean_unstamped {
                for page in &pages[first_page..=last_page] {
                    let val = page.load(Ordering::Relaxed);
                    if (val & !Self::VOLATILE_META_MASK) != cur_gen_u64 {
                        page.store(
                            cur_gen_u64
                                | Self::VOLATILE_PAGE_CLEAN_BIT
                                | (val & Self::VOLATILE_META_MASK),
                            Ordering::Release,
                        );
                    }
                }
            }
        }
        (uploaded_any, all_volatile && can_stamp)
    }

    /// Lock-free check for whether the entire buffer has zero pending CPU writes
    /// (inline or tracked).
    #[inline]
    fn is_whole_sync_clean_fast(&self) -> bool {
        !self.has_dirty()
            && (self.is_granular_bitmap_clean_fast()
                || (!self.use_granular && self.is_whole_buffer_clean_fast()))
    }

    /// Collect all currently GPU-modified ranges of this buffer, coalescing
    /// same-page and adjacent-page spans so arming and dirty filtering operate
    /// on minimal sorted spans.
    fn collect_modified_spans(&self) -> SyncSpans {
        if self.use_granular {
            let buf_end = self.end_address();
            let state = std::cell::RefCell::new(SyncSpans::Empty);
            if let Some(ranges) = self.modified_ranges.get() {
                ranges.get_ranges(self.address, self.size(), &|addr, sz| {
                    state
                        .borrow_mut()
                        .push_page_coalesced(addr, sz, self.address, buf_end);
                });
            }
            state.into_inner()
        } else if self
            .modified_ranges
            .get()
            .is_some_and(|ranges| ranges.has_ranges())
        {
            let mut spans = SyncSpans::Empty;
            spans.push((self.address, self.size()));
            spans
        } else {
            SyncSpans::Empty
        }
    }

    /// Filter `spans` down to those with pending inline or tracked CPU writes
    /// for `(ctx_seq, cur_cpu_gen)`.
    fn filter_dirty_guarded_spans(
        &self,
        spans: &[(u64, u64)],
        ctx_seq: i32,
        cur_cpu_gen: u32,
    ) -> SyncSpans {
        let mut dirty = SyncSpans::Empty;
        for &(addr, sz) in spans {
            if !self.has_inline_dirty(addr, sz) {
                if self.is_range_granular_clean_fast(addr, sz)
                    || !self.has_tracked_writes_for_seq(addr, sz, ctx_seq)
                {
                    continue;
                }
                if self.is_range_volatile_verified_for_cpu_gen(addr, sz, cur_cpu_gen) {
                    if ext_flush_diag_enabled() {
                        POST_DIAG_VOL_SKIPPED.fetch_add(1, Ordering::Relaxed);
                    }
                    continue;
                }
            }
            dirty.push((addr, sz));
        }
        dirty
    }

    /// Lock-free check for whether `[bbox_start, bbox_start + bbox_len)` has
    /// zero pending CPU writes for `(sequence_number, cur_cpu_gen)`.
    #[inline]
    fn is_bbox_range_clean(&self, bbox_start: u64, bbox_len: u64, cur_cpu_gen: u32) -> bool {
        if self.has_inline_dirty(bbox_start, bbox_len) {
            return false;
        }
        if self.is_range_granular_clean_fast(bbox_start, bbox_len)
            || !self.has_tracked_writes_for_seq(
                bbox_start,
                bbox_len,
                self.context.sequence_number(),
            )
        {
            return true;
        }
        if self.is_range_volatile_verified_for_cpu_gen(bbox_start, bbox_len, cur_cpu_gen) {
            if ext_flush_diag_enabled() {
                POST_DIAG_VOL_SKIPPED.fetch_add(1, Ordering::Relaxed);
            }
            return true;
        }
        false
    }

    /// Lock-free check for whether the entire buffer or its armed bounding box
    /// has zero pending CPU writes for `(sequence_number, cur_cpu_gen)`.
    fn is_armed_bbox_clean(&self, cur_cpu_gen: u32) -> bool {
        if self.is_whole_sync_clean_fast() {
            return true;
        }
        let bbox_start = self.armed_bbox_start.load(Ordering::Acquire);
        let bbox_end = self.armed_bbox_end.load(Ordering::Acquire);
        if bbox_end > bbox_start {
            self.is_bbox_range_clean(bbox_start, bbox_end - bbox_start, cur_cpu_gen)
        } else {
            false
        }
    }

    /// Phase 1 of [`Self::run_sync_actions_batched`]: drain retired write-backs
    /// and determine the arming plan.
    ///
    /// Passes `may_lift = false` because `BufferSyncAction` only runs for
    /// actively GPU-rewritten buffers, avoiding `mprotect(READ)` in Phase 1
    /// followed immediately by `mprotect(NONE)` in Phase 2 (and keeping
    /// `drained_sync` current so superseded async snapshots never accrue false
    /// outdated debt). Skips synchronous main-thread `write_back_retired_at`
    /// when an in-flight async snapshot already covers `<= completed`, letting
    /// the readback watcher retire it off-thread. Idle pages still lift cleanly
    /// via snapshot retirement and `external_flush`.
    fn prepare_sync_action(
        &self,
        buf_idx: usize,
        cached_completed_sync: &mut Option<u64>,
        cur_cpu_gen: u32,
    ) -> Option<PreparedSyncAction> {
        self.sync_action_registered.store(false, Ordering::Release);
        if self.buffer_inherited.load(Ordering::Acquire) {
            return None;
        }
        if self.allows_early_write_back()
            && self.is_host_readable()
            && self
                .modified_ranges
                .get()
                .is_some_and(|r| r.min_sync_number_fast() < self.context.sync_number())
        {
            let completed =
                *cached_completed_sync.get_or_insert_with(|| self.renderer.get_current_sync());
            let covered_by_snapshot = completed != 0
                && self.in_flight_snapshots.load(Ordering::Acquire) != 0
                && self.last_snapshotted_sync.load(Ordering::Acquire) >= completed;
            if completed != 0 && !covered_by_snapshot {
                self.write_back_retired_at(self.address, self.size(), false, completed);
            }
        }
        let mut folded_fault_gen: Option<u64> = None;
        let mut fault_pages = [0usize; 4];
        let mut fault_pages_len = 0usize;
        let already_armed = if let Some(ref granular) = self.memory_tracking_granular {
            let saved = self.armed_disarm_gen.load(Ordering::Acquire);
            saved != u64::MAX
                && granular
                    .take_faulted_pages_since(saved)
                    .is_some_and(|(pages, count, cur_fg)| {
                        if count != 0 {
                            fault_pages = pages;
                            fault_pages_len = count;
                            folded_fault_gen = Some(cur_fg);
                        }
                        true
                    })
        } else if let Some(ref tracking) = self.memory_tracking {
            self.armed_disarm_gen.load(Ordering::Acquire) == 0 && tracking.has_pre_action()
        } else {
            false
        };
        let (mut pending_spans, pending_overflowed) =
            if self.has_pending_arm_spans.load(Ordering::Acquire) {
                let mut pending = self.pending_arm_spans.lock();
                let res = pending.take();
                self.has_pending_arm_spans.store(false, Ordering::Release);
                drop(pending);
                res
            } else {
                (SyncSpans::Empty, false)
            };
        let need_full_arm = !already_armed || pending_overflowed;
        if !need_full_arm && fault_pages_len != 0 {
            let buf_end = self.end_address();
            let has_mod = self.has_modified_ranges.load(Ordering::Acquire);
            if has_mod {
                for &p in &fault_pages[..fault_pages_len] {
                    let page_addr = self.address.saturating_add((p as u64) * PAGE_SIZE);
                    if page_addr < buf_end {
                        let page_len = (buf_end - page_addr).min(PAGE_SIZE);
                        if self.is_modified(page_addr, page_len) {
                            pending_spans.push((page_addr, page_len));
                        }
                    }
                }
            }
        }
        if !need_full_arm && pending_spans.len() > 1 {
            pending_spans.sort_and_dedup();
        }
        if !need_full_arm && pending_spans.is_empty() {
            if let Some(cur_fg) = folded_fault_gen {
                self.armed_contig_end.store(0, Ordering::Release);
                self.armed_disarm_gen.store(cur_fg, Ordering::Release);
            }
            self.armed_sync
                .fetch_max(self.context.sync_number(), Ordering::Release);
            if self.is_armed_bbox_clean(cur_cpu_gen) {
                return None;
            }
            let spans = self.collect_modified_spans();
            if spans.is_empty() {
                self.invalidate_armed_state();
                return None;
            }
            return Some(PreparedSyncAction {
                buf_idx,
                arm: SyncArmPlan::None { spans },
                dirty_spans: SyncSpans::Empty,
                dirty_runs: Vec::new(),
                fdg: 0,
                gfdg: 0,
                bump_armed_sync: false,
            });
        }
        if !need_full_arm {
            let prev_bbox_start = self.armed_bbox_start.load(Ordering::Acquire);
            let prev_bbox_end = self.armed_bbox_end.load(Ordering::Acquire);
            // Skip `PreparedSyncAction`, `ReprotectBatch`, and `tracking_lock`
            // completely when every incremental span is already armed in
            // `granular.armed_words` and the extended armed bounding box has
            // zero pending CPU writes.
            let already_armed_granular = if fault_pages_len == 0 {
                self.memory_tracking_granular.as_ref().filter(|granular| {
                    pending_spans
                        .as_slice()
                        .iter()
                        .all(|&(a, s)| granular.is_range_armed_fast(a, s))
                })
            } else {
                None
            };
            if let Some(granular) = already_armed_granular {
                let buf_end = self.end_address();
                let mut new_lo = if prev_bbox_end > prev_bbox_start {
                    prev_bbox_start
                } else {
                    u64::MAX
                };
                let mut new_hi = prev_bbox_end;
                for &(a, s) in pending_spans.as_slice() {
                    let p_lo = (a & !PAGE_MASK).max(self.address);
                    let p_hi =
                        (a.saturating_add(s).saturating_add(PAGE_MASK) & !PAGE_MASK).min(buf_end);
                    new_lo = new_lo.min(p_lo);
                    new_hi = new_hi.max(p_hi);
                }
                let clean = self.is_whole_sync_clean_fast()
                    || (new_hi > new_lo
                        && self.is_bbox_range_clean(new_lo, new_hi - new_lo, cur_cpu_gen));
                if clean {
                    if new_hi > new_lo {
                        self.armed_bbox_start.store(new_lo, Ordering::Release);
                        self.armed_bbox_end.store(new_hi, Ordering::Release);
                    }
                    let mut c_lo = self.armed_contig_start.load(Ordering::Acquire);
                    let mut c_hi = self.armed_contig_end.load(Ordering::Acquire);
                    if c_hi > c_lo
                        && self.armed_contig_lift_gen.load(Ordering::Acquire)
                            == granular.lift_disarm_gen()
                    {
                        let mut contig_extended = false;
                        for &(a, s) in pending_spans.as_slice() {
                            let p_lo = (a & !PAGE_MASK).max(self.address);
                            let p_hi = (a.saturating_add(s).saturating_add(PAGE_MASK) & !PAGE_MASK)
                                .min(buf_end);
                            if p_lo <= c_hi && p_hi >= c_lo {
                                c_lo = c_lo.min(p_lo);
                                c_hi = c_hi.max(p_hi);
                                contig_extended = true;
                            }
                        }
                        if contig_extended {
                            self.armed_contig_start.store(c_lo, Ordering::Release);
                            self.armed_contig_end.store(c_hi, Ordering::Release);
                        }
                    }
                    self.armed_sync
                        .fetch_max(self.context.sync_number(), Ordering::Release);
                    return None;
                }
            }
            return Some(PreparedSyncAction {
                buf_idx,
                arm: SyncArmPlan::Incremental {
                    spans: pending_spans,
                    prev_bbox_start,
                    prev_bbox_end,
                    new_fault_disarm_gen: folded_fault_gen,
                },
                dirty_spans: SyncSpans::Empty,
                dirty_runs: Vec::new(),
                fdg: 0,
                gfdg: 0,
                bump_armed_sync: true,
            });
        }
        let spans = self.collect_modified_spans();
        if spans.is_empty() {
            self.invalidate_armed_state();
            self.armed_sync
                .fetch_max(self.context.sync_number(), Ordering::Release);
            return None;
        }
        Some(PreparedSyncAction {
            buf_idx,
            arm: SyncArmPlan::Full { spans },
            dirty_spans: SyncSpans::Empty,
            dirty_runs: Vec::new(),
            fdg: 0,
            gfdg: 0,
            bump_armed_sync: true,
        })
    }

    /// Returns `true` when this buffer has not been written by the GPU in the
    /// current or previous frame (or has never been GPU-written).
    #[inline]
    fn is_gpu_write_idle(&self) -> bool {
        let last_wr_frame = self.last_gpu_write_frame.load(Ordering::Relaxed);
        let cur_frame = self.context.frame_number();
        last_wr_frame == u64::MAX
            || cur_frame.saturating_sub(last_wr_frame) >= GPU_WRITE_IDLE_FRAMES
    }

    /// Returns `true` when the guest CPU has previously read back or directly
    /// overwritten GPU-written bytes in this buffer (an active readback buffer).
    #[inline]
    fn is_active_guest_readback(&self) -> bool {
        self.had_guest_readback.load(Ordering::Acquire)
            || self.had_guest_write_hit.load(Ordering::Acquire)
    }

    /// Current forward-only clean-page arm-ahead window
    /// (`1 MiB -> 256 KiB -> 64 KiB -> 0`).
    #[inline]
    fn arm_ahead_bytes(&self) -> u64 {
        let lvl = usize::from(self.arm_ahead_level.load(Ordering::Acquire))
            .min(ARM_AHEAD_LEVEL_BYTES.len() - 1);
        ARM_AHEAD_LEVEL_BYTES[lvl]
    }

    /// Extends an arm span `[address, address + size)` across contiguous clean,
    /// non-volatile, mapped full pages strictly inside `[self.address,
    /// self.end_address())`, bridging across already-armed islands:
    /// - Forward up to `arm_ahead_bytes` (or bridging clean gaps up to
    ///   `next_span_start` when `next_span_start` is within `arm_ahead_bytes`;
    ///   when `bridge_only` is `true`, strictly stays within `[spans.first..spans.last]`).
    /// - Backward up to `arm_ahead_bytes / 4` (clamped to the enclosing `1 MiB`
    ///   chunk boundary and `prev_span_end`) when `!bridge_only` and
    ///   `prev_bbox_start` indicates a descending GPU scratch writer
    ///   (`span_start < prev_bbox_start`).
    #[allow(clippy::too_many_arguments)]
    fn extend_arm_ahead_span(
        &self,
        granular: &MultiRegionHandle,
        address: u64,
        size: u64,
        prev_span_end: Option<u64>,
        next_span_start: Option<u64>,
        bridge_only: bool,
        prev_bbox_start: Option<u64>,
    ) -> (u64, u64, bool) {
        let buf_end = self.end_address();
        if size == 0 || (self.address & PAGE_MASK) != 0 {
            return (address, size, false);
        }
        let arm_ahead_bytes = self.arm_ahead_bytes();
        if arm_ahead_bytes == 0 {
            return (address, size, false);
        }
        let span_start = (address & !PAGE_MASK).max(self.address);
        let span_end =
            (address.saturating_add(size).saturating_add(PAGE_MASK) & !PAGE_MASK).min(buf_end);
        if span_end <= span_start {
            return (address, size, false);
        }
        // Skip neighbor scanning completely for terminal spans whose own pages
        // are already armed in `armed_words` (non-terminal spans may still
        // bridge clean gaps into `next_span_start`).
        if next_span_start.is_none()
            && granular.is_range_armed_fast(span_start, span_end - span_start)
        {
            return (address, size, false);
        }

        // Bounded backward extension ONLY for descending GPU scratch writers
        // (`span_start < prev_bbox_start`), capped to `arm_ahead_bytes / 4`
        // inside the enclosing `1 MiB` chunk boundary and after `prev_span_end`.
        let min_ext_start =
            if !bridge_only && prev_bbox_start.is_some_and(|prev_lo| span_start < prev_lo) {
                let back_bytes = arm_ahead_bytes / 4;
                if back_bytes >= PAGE_SIZE {
                    let chunk_lo = (span_start & !(ARM_AHEAD_CHUNK_BYTES - 1)).max(self.address);
                    let floor = prev_span_end.map_or(chunk_lo, |prev_end| chunk_lo.max(prev_end));
                    span_start
                        .saturating_sub(back_bytes)
                        .max(floor)
                        .min(span_start)
                } else {
                    span_start
                }
            } else {
                span_start
            };

        // Forward extension: bridge clean gaps to `next_span_start` (up to
        // `arm_ahead_bytes`), or extend forward up to `arm_ahead_bytes` when
        // `!bridge_only`.
        let base_max = span_end.saturating_add(arm_ahead_bytes).min(buf_end);
        let max_ext_end = if bridge_only {
            next_span_start.map_or(span_end, |next_start| {
                let next_lo = (next_start & !PAGE_MASK).max(self.address);
                if next_lo > span_end && (next_lo - span_end) <= arm_ahead_bytes {
                    next_lo.min(buf_end)
                } else {
                    span_end
                }
            })
        } else {
            next_span_start.map_or(base_max, |next_start| {
                let next_lo = (next_start & !PAGE_MASK).max(self.address);
                if next_lo > span_end {
                    base_max.min(next_lo)
                } else {
                    span_end
                }
            })
        };
        if min_ext_start >= span_start && max_ext_end <= span_end {
            return (address, size, false);
        }

        let start_page = ((span_start - self.address) / GRANULAR_BUFFER_THRESHOLD) as usize;
        let end_page = ((span_end - self.address).div_ceil(GRANULAR_BUFFER_THRESHOLD)) as usize;
        let min_page = ((min_ext_start - self.address) / GRANULAR_BUFFER_THRESHOLD) as usize;
        let max_page = ((max_ext_end - self.address) / GRANULAR_BUFFER_THRESHOLD) as usize;
        if let Some((ext_start_page, ext_end_page)) =
            granular.extend_clean_arm_ahead_bounds(start_page, end_page, min_page, max_page)
        {
            if ext_start_page < start_page || ext_end_page > end_page {
                let ext_start = self.address + (ext_start_page as u64) * PAGE_SIZE;
                let ext_end = self.address + (ext_end_page as u64) * PAGE_SIZE;
                return (ext_start, ext_end - ext_start, true);
            }
            return (address, size, false);
        }

        // Fallback per-handle scan when handles have non-uniform bounds or an
        // unmapped child page exists.
        let handles = granular.handles();
        let mut ext_start = span_start;
        let mut cur_start = span_start;
        let mut bwd_idx = start_page;
        while cur_start > min_ext_start && bwd_idx > 0 {
            bwd_idx -= 1;
            let Some(h) = handles.get(bwd_idx) else {
                break;
            };
            if h.end_address() != cur_start
                || h.size() != PAGE_SIZE
                || h.address() < self.address
                || h.dirty()
                || h.is_volatile()
                || h.unmapped()
            {
                break;
            }
            cur_start = h.address();
            if !h.has_pre_action() {
                ext_start = cur_start;
            }
        }
        let mut ext_end = span_end;
        let mut cur_end = span_end;
        let mut fwd_idx = ((span_end - self.address) / GRANULAR_BUFFER_THRESHOLD) as usize;
        while cur_end < max_ext_end {
            let Some(h) = handles.get(fwd_idx) else {
                break;
            };
            if h.address() != cur_end
                || h.size() != PAGE_SIZE
                || h.end_address() > buf_end
                || h.dirty()
                || h.is_volatile()
                || h.unmapped()
            {
                break;
            }
            cur_end = h.end_address();
            if !h.has_pre_action() {
                ext_end = cur_end;
            }
            fwd_idx += 1;
        }
        if ext_start < span_start || ext_end > span_end {
            (ext_start, ext_end - ext_start, true)
        } else {
            (address, size, false)
        }
    }

    /// Resolves the slice of spans to arm for an incremental or full pass on a
    /// non-readback granular buffer (`!is_active_guest_readback &&
    /// !had_guest_shared_page_wait && !is_written_beside_gpu_data`);
    /// [`Self::extend_arm_ahead_span`] and `extend_clean_arm_ahead_bounds`
    /// stop strictly before any dirty, volatile, or unmapped page:
    /// - On arm #1 with `spans.len() >= 2` (and total `< 16 KiB`), bridges
    ///   clean sibling gaps strictly within `[spans.first..spans.last]`.
    /// - On arm #1 with total `>= 16 KiB` or once
    ///   [`ARM_AHEAD_MIN_INCREMENTAL_ARMS`] / [`ARM_AHEAD_MIN_FULL_ARMS`] arms
    ///   have run, enables sibling-gap bridging, forward arm-ahead, and bounded
    ///   backward arm-ahead for descending GPU scratch writers.
    fn resolve_arm_ahead_spans<'s>(
        &self,
        granular: &MultiRegionHandle,
        spans: &'s [(u64, u64)],
        is_full: bool,
        prev_bbox_start: Option<u64>,
    ) -> ArmedSpans<'s> {
        let arm_qualified = if is_full {
            let full_arms = self
                .full_arm_count
                .fetch_add(1, Ordering::Relaxed)
                .saturating_add(1);
            full_arms >= ARM_AHEAD_MIN_FULL_ARMS
                || self.incremental_arm_count.load(Ordering::Relaxed)
                    >= ARM_AHEAD_MIN_INCREMENTAL_ARMS
        } else {
            let inc_arms = self
                .incremental_arm_count
                .fetch_add(1, Ordering::Relaxed)
                .saturating_add(1);
            inc_arms >= ARM_AHEAD_MIN_INCREMENTAL_ARMS
                || self.full_arm_count.load(Ordering::Relaxed) >= ARM_AHEAD_MIN_FULL_ARMS
        };
        let pure_gpu_only = !spans.is_empty()
            && self.arm_ahead_bytes() != 0
            && !self.is_active_guest_readback()
            && !self.had_guest_shared_page_wait.load(Ordering::Acquire)
            && !self.is_written_beside_gpu_data();
        if !pure_gpu_only {
            return ArmedSpans::Borrowed(spans);
        }
        let total_bytes: u64 = spans
            .iter()
            .fold(0u64, |acc, &(_, s)| acc.saturating_add(s));
        let immediate_large = total_bytes >= ARM_AHEAD_IMMEDIATE_MIN_BYTES;
        let bridge_only = !arm_qualified && !immediate_large;
        if bridge_only && spans.len() < 2 {
            return ArmedSpans::Borrowed(spans);
        }

        let mut extended_any = false;
        if spans.len() <= ARM_AHEAD_STACK_CAP {
            let mut sorted_storage = [(0u64, 0u64); ARM_AHEAD_STACK_CAP];
            let work_spans: &[(u64, u64)] =
                if spans.len() >= 2 && !spans.is_sorted_by_key(|&(a, _)| a) {
                    sorted_storage[..spans.len()].copy_from_slice(spans);
                    sorted_storage[..spans.len()].sort_unstable_by_key(|&(a, _)| a);
                    &sorted_storage[..spans.len()]
                } else {
                    spans
                };
            let mut buf = [(0u64, 0u64); ARM_AHEAD_STACK_CAP];
            let mut out_len = 0usize;
            for (i, &(a, s)) in work_spans.iter().enumerate() {
                let prev_end = if out_len > 0 {
                    let (pa, ps) = buf[out_len - 1];
                    Some(pa.saturating_add(ps))
                } else {
                    None
                };
                let next_start = work_spans.get(i + 1).map(|&(na, _)| na);
                let (ea, es, ext) = self.extend_arm_ahead_span(
                    granular,
                    a,
                    s,
                    prev_end,
                    next_start,
                    bridge_only,
                    prev_bbox_start,
                );
                extended_any |= ext;
                if out_len > 0 {
                    let (prev_a, prev_s) = buf[out_len - 1];
                    let prev_hi = prev_a.saturating_add(prev_s);
                    let ea_end = ea.saturating_add(es);
                    if ea <= prev_hi && ea_end >= prev_a {
                        let lo = prev_a.min(ea);
                        let hi = prev_hi.max(ea_end);
                        buf[out_len - 1] = (lo, hi - lo);
                        continue;
                    }
                }
                buf[out_len] = (ea, es);
                out_len += 1;
            }
            if extended_any {
                self.did_arm_ahead.store(true, Ordering::Release);
            }
            if extended_any || out_len < work_spans.len() {
                return ArmedSpans::Stack(buf, out_len);
            }
        } else {
            let mut sorted_vec: Vec<(u64, u64)> = Vec::new();
            let work_spans: &[(u64, u64)] = if spans.is_sorted_by_key(|&(a, _)| a) {
                spans
            } else {
                sorted_vec.extend_from_slice(spans);
                sorted_vec.sort_unstable_by_key(|&(a, _)| a);
                &sorted_vec
            };
            let mut vec: Vec<(u64, u64)> = Vec::with_capacity(work_spans.len());
            for (i, &(a, s)) in work_spans.iter().enumerate() {
                let prev_end = vec.last().map(|&(pa, ps)| pa.saturating_add(ps));
                let next_start = work_spans.get(i + 1).map(|&(na, _)| na);
                let (ea, es, ext) = self.extend_arm_ahead_span(
                    granular,
                    a,
                    s,
                    prev_end,
                    next_start,
                    bridge_only,
                    prev_bbox_start,
                );
                extended_any |= ext;
                if let Some(last) = vec.last_mut() {
                    let prev_hi = last.0.saturating_add(last.1);
                    let ea_end = ea.saturating_add(es);
                    if ea <= prev_hi && ea_end >= last.0 {
                        let lo = last.0.min(ea);
                        let hi = prev_hi.max(ea_end);
                        *last = (lo, hi - lo);
                        continue;
                    }
                }
                vec.push((ea, es));
            }
            if extended_any {
                self.did_arm_ahead.store(true, Ordering::Release);
            }
            if extended_any || vec.len() < work_spans.len() {
                return ArmedSpans::Heap(vec);
            }
        }
        ArmedSpans::Borrowed(spans)
    }

    /// Phase 2a helper: incrementally arm `spans` into `batch` and extend the
    /// armed bounding box / contiguous window.
    fn arm_prepared_incremental<'a>(
        &'a self,
        spans: &[(u64, u64)],
        prev_bbox_start: u64,
        prev_bbox_end: u64,
        new_fault_disarm_gen: Option<u64>,
        batch: &mut ReprotectBatch<'a>,
    ) {
        let prev_bbox_opt = (prev_bbox_end > prev_bbox_start).then_some(prev_bbox_start);
        let armed_spans = if let Some(ref granular) = self.memory_tracking_granular {
            let resolved = self.resolve_arm_ahead_spans(granular, spans, false, prev_bbox_opt);
            granular.arm_action_spans_batched(
                resolved.as_slice(),
                self.external_flush_action(),
                batch,
            );
            resolved
        } else {
            if let Some(ref tracking) = self.memory_tracking {
                tracking.arm_action_batched(self.external_flush_action(), batch);
            }
            ArmedSpans::Borrowed(spans)
        };
        let buf_end = self.end_address();
        let mut new_lo = if prev_bbox_end > prev_bbox_start {
            prev_bbox_start
        } else {
            u64::MAX
        };
        let mut new_hi = prev_bbox_end;
        for &(a, s) in spans {
            let p_lo = (a & !PAGE_MASK).max(self.address);
            let p_hi = (a.saturating_add(s).saturating_add(PAGE_MASK) & !PAGE_MASK).min(buf_end);
            new_lo = new_lo.min(p_lo);
            new_hi = new_hi.max(p_hi);
        }
        if new_hi > new_lo {
            self.armed_bbox_start.store(new_lo, Ordering::Release);
            self.armed_bbox_end.store(new_hi, Ordering::Release);
        }
        if let Some(cur_fg) = new_fault_disarm_gen {
            self.armed_contig_end.store(0, Ordering::Release);
            self.armed_disarm_gen.store(cur_fg, Ordering::Release);
            return;
        }
        let mut c_lo = self.armed_contig_start.load(Ordering::Acquire);
        let mut c_hi = self.armed_contig_end.load(Ordering::Acquire);
        let lift_matches = self.memory_tracking_granular.as_ref().is_some_and(|g| {
            c_hi > c_lo && self.armed_contig_lift_gen.load(Ordering::Acquire) == g.lift_disarm_gen()
        });
        if lift_matches {
            let mut contig_extended = false;
            for &(a, s) in armed_spans.as_slice() {
                let p_lo = (a & !PAGE_MASK).max(self.address);
                let p_hi =
                    (a.saturating_add(s).saturating_add(PAGE_MASK) & !PAGE_MASK).min(buf_end);
                if p_lo <= c_hi && p_hi >= c_lo {
                    c_lo = c_lo.min(p_lo);
                    c_hi = c_hi.max(p_hi);
                    contig_extended = true;
                }
            }
            if contig_extended {
                self.armed_contig_start.store(c_lo, Ordering::Release);
                self.armed_contig_end.store(c_hi, Ordering::Release);
            }
        }
    }

    /// Phase 2a helper: full arm walk over `slice` into `batch` and refresh
    /// armed bounding-box / generation metadata.
    fn arm_prepared_full<'a>(&'a self, slice: &[(u64, u64)], batch: &mut ReprotectBatch<'a>) {
        let Some(&(first_a, first_s)) = slice.first() else {
            return;
        };
        let fault_gen_before = self
            .memory_tracking_granular
            .as_ref()
            .map_or(0, MultiRegionHandle::fault_disarm_gen);
        let lift_gen_before = self
            .memory_tracking_granular
            .as_ref()
            .map_or(0, MultiRegionHandle::lift_disarm_gen);
        let prev_lo = self.armed_bbox_start.load(Ordering::Acquire);
        let prev_hi = self.armed_bbox_end.load(Ordering::Acquire);
        let prev_bbox_opt = (prev_hi > prev_lo).then_some(prev_lo);
        let armed_spans = if let Some(ref granular) = self.memory_tracking_granular {
            let resolved = self.resolve_arm_ahead_spans(granular, slice, true, prev_bbox_opt);
            granular.arm_action_spans_batched(
                resolved.as_slice(),
                self.external_flush_action(),
                batch,
            );
            resolved
        } else {
            if let Some(ref tracking) = self.memory_tracking {
                tracking.arm_action_batched(self.external_flush_action(), batch);
            }
            ArmedSpans::Borrowed(slice)
        };
        let buf_end = self.end_address();
        let mut bbox_lo = (first_a & !PAGE_MASK).max(self.address);
        let mut bbox_hi =
            (first_a.saturating_add(first_s).saturating_add(PAGE_MASK) & !PAGE_MASK).min(buf_end);
        for &(a, s) in &slice[1..] {
            let p_lo = (a & !PAGE_MASK).max(self.address);
            let p_hi = (a.saturating_add(s).saturating_add(PAGE_MASK) & !PAGE_MASK).min(buf_end);
            if p_lo < bbox_lo {
                bbox_lo = p_lo;
            }
            if p_hi > bbox_hi {
                bbox_hi = p_hi;
            }
        }
        self.armed_bbox_start.store(bbox_lo, Ordering::Release);
        self.armed_bbox_end.store(bbox_hi, Ordering::Release);
        let armed_slice = armed_spans.as_slice();
        let (c_first_a, c_first_s) = armed_slice[0];
        let mut contig_lo = (c_first_a & !PAGE_MASK).max(self.address);
        let mut contig_hi = (c_first_a
            .saturating_add(c_first_s)
            .saturating_add(PAGE_MASK)
            & !PAGE_MASK)
            .min(buf_end);
        let mut single_contig = true;
        for &(a, s) in &armed_slice[1..] {
            let p_lo = (a & !PAGE_MASK).max(self.address);
            let p_hi = (a.saturating_add(s).saturating_add(PAGE_MASK) & !PAGE_MASK).min(buf_end);
            if p_lo < contig_lo || p_lo > contig_hi {
                single_contig = false;
            }
            if p_lo < contig_lo {
                contig_lo = p_lo;
            }
            if p_hi > contig_hi {
                contig_hi = p_hi;
            }
        }
        if single_contig {
            self.armed_contig_lift_gen
                .store(lift_gen_before, Ordering::Release);
            self.armed_contig_start.store(contig_lo, Ordering::Release);
            self.armed_contig_end.store(contig_hi, Ordering::Release);
        } else {
            self.armed_contig_end.store(0, Ordering::Release);
        }
        self.armed_disarm_gen
            .store(fault_gen_before, Ordering::Release);
    }

    /// Phase 2a of [`Self::run_sync_actions_batched`]: record arm updates into
    /// the shared `batch` and update armed-span metadata.
    ///
    /// Handles both granular and non-granular buffers; `armed_sync` is
    /// published only after `batch` flushes.
    fn arm_prepared_sync_action<'a>(
        buf: &'a Self,
        item: &PreparedSyncAction,
        batch: &mut ReprotectBatch<'a>,
    ) {
        match item.arm {
            SyncArmPlan::None { .. } => {}
            SyncArmPlan::Incremental {
                ref spans,
                prev_bbox_start,
                prev_bbox_end,
                new_fault_disarm_gen,
            } => buf.arm_prepared_incremental(
                spans.as_slice(),
                prev_bbox_start,
                prev_bbox_end,
                new_fault_disarm_gen,
                batch,
            ),
            SyncArmPlan::Full { ref spans } => {
                buf.arm_prepared_full(spans.as_slice(), batch);
            }
        }
    }

    /// Phase 2b of [`Self::run_sync_actions_batched`]: collect dirty guarded
    /// runs into `item.dirty_runs` and fold their write-protection updates into
    /// the same shared `batch` (zero read-ahead).
    fn defer_dirty_prepared_sync_action<'a>(
        buf: &'a Self,
        item: &mut PreparedSyncAction,
        batch: &mut ReprotectBatch<'a>,
        cur_cpu_gen: u32,
    ) {
        if buf.is_whole_sync_clean_fast() {
            return;
        }
        let ctx_seq = buf.context.sequence_number();
        let dirty_spans = match item.arm {
            SyncArmPlan::None { ref spans } | SyncArmPlan::Full { ref spans } => {
                buf.filter_dirty_guarded_spans(spans.as_slice(), ctx_seq, cur_cpu_gen)
            }
            SyncArmPlan::Incremental {
                ref spans,
                prev_bbox_start,
                prev_bbox_end,
                ..
            } => {
                let prev_clean = if prev_bbox_end > prev_bbox_start {
                    let prev_len = prev_bbox_end - prev_bbox_start;
                    !buf.has_inline_dirty(prev_bbox_start, prev_len)
                        && (buf.is_range_granular_clean_fast(prev_bbox_start, prev_len)
                            || !buf.has_tracked_writes_for_seq(prev_bbox_start, prev_len, ctx_seq)
                            || buf.is_range_volatile_verified_for_cpu_gen(
                                prev_bbox_start,
                                prev_len,
                                cur_cpu_gen,
                            ))
                } else {
                    true
                };
                if prev_clean {
                    buf.filter_dirty_guarded_spans(spans.as_slice(), ctx_seq, cur_cpu_gen)
                } else {
                    let full_spans = buf.collect_modified_spans();
                    buf.filter_dirty_guarded_spans(full_spans.as_slice(), ctx_seq, cur_cpu_gen)
                }
            }
        };
        if dirty_spans.is_empty() {
            return;
        }
        let diag = ext_flush_diag_enabled();
        let pending_before = batch.pending_len();
        item.fdg = buf.force_dirty_gen.load(Ordering::Acquire);
        item.gfdg = buf.granular_fdg();
        if let Some(ref granular) = buf.memory_tracking_granular {
            let runs_cell = std::cell::RefCell::new(&mut item.dirty_runs);
            for &(addr, sz) in dirty_spans.as_slice() {
                if granular.is_range_clean_fast(addr, sz) {
                    continue;
                }
                if buf.is_range_volatile_verified_for_cpu_gen(addr, sz, cur_cpu_gen) {
                    if diag {
                        POST_DIAG_VOL_SKIPPED.fetch_add(1, Ordering::Relaxed);
                    }
                    continue;
                }
                granular.defer_modified_seq_with_volatility_exact(
                    addr,
                    sz,
                    &|address, size, was_volatile| {
                        if was_volatile
                            && buf.is_range_volatile_verified_for_cpu_gen(
                                address,
                                size,
                                cur_cpu_gen,
                            )
                        {
                            if diag {
                                POST_DIAG_VOL_SKIPPED.fetch_add(1, Ordering::Relaxed);
                            }
                            return;
                        }
                        runs_cell.borrow_mut().push(ModifiedRun {
                            address,
                            size,
                            was_volatile,
                        });
                    },
                    ctx_seq,
                    batch,
                );
            }
        } else if let Some(ref tracking) = buf.memory_tracking {
            if buf.is_range_volatile_verified_for_cpu_gen(buf.address, buf.size(), cur_cpu_gen) {
                if diag {
                    POST_DIAG_VOL_SKIPPED.fetch_add(1, Ordering::Relaxed);
                }
            } else if let Some(was_volatile) =
                buf.take_ungranular_dirty(tracking, ctx_seq, |consecutive_check| {
                    tracking.reprotect_batched_with_check(false, consecutive_check, batch);
                })
            {
                item.dirty_runs.push(ModifiedRun {
                    address: buf.address,
                    size: buf.size(),
                    was_volatile,
                });
            }
        }
        if batch.pending_len() > pending_before {
            batch.strip_redundant_reads_from(pending_before);
        }
        item.dirty_spans = dirty_spans;
    }

    /// Phase 2 of [`Self::run_sync_actions_batched`]: collect all arm and
    /// dirty-reprotect updates into one shared [`ReprotectBatch`] and flush
    /// them before releasing `tracking_lock`.
    fn flush_prepared_reprotect_batch(
        buffers: &[Arc<Self>],
        prepared: &mut [PreparedSyncAction],
        cur_cpu_gen: u32,
        diag: bool,
    ) {
        let reprotect_scratch = REPROTECT_BATCH_SCRATCH.take();
        let mut batch = ReprotectBatch::with_pending(reprotect_scratch);
        let t_walk = diag.then(std::time::Instant::now);
        for item in prepared.iter() {
            Self::arm_prepared_sync_action(&buffers[item.buf_idx], item, &mut batch);
        }
        let t_defer = diag.then(std::time::Instant::now);
        for item in prepared.iter_mut() {
            Self::defer_dirty_prepared_sync_action(
                &buffers[item.buf_idx],
                item,
                &mut batch,
                cur_cpu_gen,
            );
        }
        let t_flush = diag.then(std::time::Instant::now);
        let calls_before = diag.then(ryujinx_cpu::GuestMemoryView::reprotect_syscall_count);
        let reprotect_scratch = batch.into_pending();
        if diag {
            let t_end = std::time::Instant::now();
            if let (Some(tw), Some(td), Some(tf)) = (t_walk, t_defer, t_flush) {
                POST_DIAG_ARM_WALK_NS.fetch_add(
                    u64::try_from(td.saturating_duration_since(tw).as_nanos()).unwrap_or(u64::MAX),
                    Ordering::Relaxed,
                );
                POST_DIAG_ARM_DEFER_NS.fetch_add(
                    u64::try_from(tf.saturating_duration_since(td).as_nanos()).unwrap_or(u64::MAX),
                    Ordering::Relaxed,
                );
                POST_DIAG_ARM_FLUSH_NS.fetch_add(
                    u64::try_from(t_end.saturating_duration_since(tf).as_nanos())
                        .unwrap_or(u64::MAX),
                    Ordering::Relaxed,
                );
            }
            if let Some(before) = calls_before {
                let after = ryujinx_cpu::GuestMemoryView::reprotect_syscall_count();
                POST_DIAG_ARM_FLUSH_CALLS
                    .fetch_add(after.saturating_sub(before), Ordering::Relaxed);
            }
        }
        if reprotect_scratch.capacity() <= 4096 {
            REPROTECT_BATCH_SCRATCH.set(reprotect_scratch);
        }
    }

    /// Execute post-sync actions across all `buffers` in a host sync.
    ///
    /// Coalesces arm (`NONE`) and guarded dirty-sync (`READ`) OS `mprotect`
    /// transitions across every granular AND non-granular (`<= 4 KiB`) buffer
    /// into a single [`ReprotectBatch`] flush while keeping `tracking_lock`
    /// unlocked during all renderer readbacks and uploads.
    pub(crate) fn run_sync_actions_batched(buffers: &[Arc<Self>]) {
        let diag = ext_flush_diag_enabled();
        if diag {
            POST_DIAG_BUF_BATCHES.fetch_add(1, Ordering::Relaxed);
        }
        let cur_cpu_gen = buffers
            .first()
            .map_or(0, |b| compact_cpu_gen(b.context.guest_cpu_write_gen()));
        let t_p1 = diag.then(std::time::Instant::now);
        let mut prepared = PREPARED_SYNC_SCRATCH.take();
        prepared.clear();
        let mut completed_sync: Option<u64> = None;
        for (idx, buf) in buffers.iter().enumerate() {
            if let Some(item) = buf.prepare_sync_action(idx, &mut completed_sync, cur_cpu_gen) {
                prepared.push(item);
            }
        }
        if let Some(t) = t_p1 {
            POST_DIAG_WB_RET_NS.fetch_add(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
        }
        if prepared.is_empty() {
            if prepared.capacity() <= 4096 {
                PREPARED_SYNC_SCRATCH.set(prepared);
            }
            return;
        }
        // Phase 2: ONE shared `ReprotectBatch` across all granular AND
        // non-granular buffers (arms + dirty reprotects), flushed and unlocked
        // before publishing `armed_sync` or uploading dirty memory.
        let t_p2 = diag.then(std::time::Instant::now);
        Self::flush_prepared_reprotect_batch(buffers, &mut prepared, cur_cpu_gen, diag);
        // Phase 3: Publish `armed_sync` only after `mprotect(NONE)` has landed
        // and `tracking_lock` has been released.
        for item in &prepared {
            if item.bump_armed_sync {
                let buf = &buffers[item.buf_idx];
                buf.armed_sync
                    .fetch_max(buf.context.sync_number(), Ordering::Release);
            }
        }
        if let Some(t) = t_p2 {
            POST_DIAG_ARM_REPROT_NS.fetch_add(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
        }
        // Phase 4: Upload dirty guarded pages and inline dirties completely
        // outside `tracking_lock`.
        let t_p4 = diag.then(std::time::Instant::now);
        for item in &prepared {
            let buf = &buffers[item.buf_idx];
            if !item.dirty_runs.is_empty() {
                buf.whole_clean_probe_seq.store(i32::MIN, Ordering::Release);
                let _ = buf.load_modified(true, |load| {
                    for run in &item.dirty_runs {
                        load(run.address, run.size, run.was_volatile);
                    }
                });
            }
            for &(addr, sz) in item.dirty_spans.as_slice() {
                let _ = buf.sync_inline_dirty_with_fdg(addr, sz, item.fdg);
            }
            if cur_cpu_gen != 0
                && !item.dirty_runs.is_empty()
                && buf.force_dirty_gen() == item.fdg
                && buf.granular_fdg() == item.gfdg
            {
                for run in &item.dirty_runs {
                    if run.was_volatile && !buf.has_inline_dirty_overlapping(run.address, run.size)
                    {
                        buf.mark_range_volatile_verified_for_cpu_gen(
                            run.address,
                            run.size,
                            cur_cpu_gen,
                        );
                    }
                }
            }
        }
        if let Some(t) = t_p4 {
            POST_DIAG_DIRTY_LOAD_NS.fetch_add(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
        }
        prepared.clear();
        if prepared.capacity() <= 4096 {
            PREPARED_SYNC_SCRATCH.set(prepared);
        }
    }

    /// [`Self::finish_bda_tracked`] of whatever is modified in this buffer.
    #[cfg(test)]
    fn synchronize_bda_memory(&self) {
        self.synchronize_memory_inner(self.address, self.size(), false, true);
    }

    /// Uploads ranges (buffer, address, size) that are known to have been written ahead
    /// of a shader that may read them through their device address, even if they hold the
    /// same as before.
    ///
    /// Engines write a few bytes here and there, e.g. to release semaphores or to upload
    /// constants. As in [`BdaDirtyQueue::sync_tracked`], all pages are write-protected at
    /// once, rather than one after the other.
    pub fn synchronize_bda_written_ranges(ranges: &[(Arc<Self>, u64, u64)]) {
        let mut runs = SYNC_BATCH_RUNS_SCRATCH.take();
        for ranges in ranges.chunks(BDA_SEARCH_BATCH) {
            for (buffer, address, size) in ranges {
                buffer.invalidate_volatile_hashes_range(*address, *size);
            }
            Self::synchronize_batch(ranges, false, &mut runs);
        }
        runs.clear();
        if runs.capacity() <= 4096 {
            SYNC_BATCH_RUNS_SCRATCH.set(runs);
        }
    }

    /// [`Self::synchronize_memory`] for each `(buffer, address, size)` of `items`,
    /// write-protecting the pages of all of them at once.
    ///
    /// What is bound for a draw tends to be written together, so its pages are often
    /// adjacent even if they belong to different buffers.
    pub(crate) fn synchronize_ranges_batched(items: &[(&Self, u64, u64)]) {
        let mut runs = SYNC_BATCH_RUNS_SCRATCH.take();
        for items in items.chunks(BDA_SEARCH_BATCH) {
            Self::synchronize_batch(items, true, &mut runs);
        }
        runs.clear();
        if runs.capacity() <= 4096 {
            SYNC_BATCH_RUNS_SCRATCH.set(runs);
        }
    }

    /// Uploads what is modified in `ranges`, with a single [`ReprotectBatch`]. `runs` is
    /// only passed in for its allocation. See [`Self::load_modified`] for
    /// `honor_bda_epoch`.
    fn synchronize_batch<B: std::ops::Deref<Target = Self>>(
        ranges: &[(B, u64, u64)],
        honor_bda_epoch: bool,
        runs: &mut Vec<(usize, ModifiedRun)>,
    ) {
        runs.clear();
        let mut reprotects = ReprotectBatch::new();
        for (index, (buffer, address, size)) in ranges.iter().enumerate() {
            let whole = *address == buffer.address && *size == buffer.size();
            buffer.find_modified(*address, *size, !whole, &mut reprotects, &mut |run| {
                runs.push((index, run));
            });
        }
        // Nothing may be read before that, nor uploaded with the tracking lock held.
        drop(reprotects);

        let mut rest = runs.as_slice();
        for (index, (buffer, address, size)) in ranges.iter().enumerate() {
            let count = rest.iter().take_while(|(owner, _)| *owner == index).count();
            let (own, others) = rest.split_at(count);
            rest = others;
            if !own.is_empty() {
                buffer
                    .whole_clean_probe_seq
                    .store(i32::MIN, Ordering::Release);
                let _ = buffer.load_modified(honor_bda_epoch, |load| {
                    for (_, run) in own {
                        load(run.address, run.size, run.was_volatile);
                    }
                });
            }
            buffer.sync_inline_dirty_only(*address, *size);
        }
    }

    /// Reports the dirty pages of a range to `report` (and trailing read-ahead
    /// pages when `read_ahead` is `true`). Leaves protecting them to
    /// `reprotects`, before which nothing may be read.
    fn find_modified<'a>(
        &'a self,
        address: u64,
        size: u64,
        read_ahead: bool,
        reprotects: &mut ReprotectBatch<'a>,
        report: &mut dyn FnMut(ModifiedRun),
    ) {
        let ctx_seq = self.context.sequence_number();
        if let Some(ref granular) = self.memory_tracking_granular {
            let report = std::cell::RefCell::new(report);
            let on_modified = |address, size, was_volatile| {
                (report.borrow_mut())(ModifiedRun {
                    address,
                    size,
                    was_volatile,
                });
            };
            if read_ahead {
                granular.defer_modified_seq_with_volatility(
                    address,
                    size,
                    &on_modified,
                    ctx_seq,
                    reprotects,
                );
            } else {
                granular.defer_modified_seq_with_volatility_exact(
                    address,
                    size,
                    &on_modified,
                    ctx_seq,
                    reprotects,
                );
            }
        } else if let Some(ref tracking) = self.memory_tracking {
            if let Some(was_volatile) =
                self.take_ungranular_dirty(tracking, ctx_seq, |consecutive_check| {
                    tracking.reprotect_batched_with_check(false, consecutive_check, reprotects);
                })
            {
                report(ModifiedRun {
                    address: self.address,
                    size: self.size(),
                    was_volatile,
                });
            }
        }
    }

    /// With `read_ahead`, up to [`SYNC_READ_AHEAD_PAGES`] dirty pages following the
    /// range are uploaded along with it.
    ///
    /// Returns `true` if any bytes were actually uploaded to the host buffer.
    fn synchronize_memory_inner(
        &self,
        address: u64,
        size: u64,
        honor_bda_epoch: bool,
        read_ahead: bool,
    ) -> bool {
        let fdg = self.force_dirty_gen.load(Ordering::Acquire);
        let ctx_seq = self.context.sequence_number();
        let any_loaded = std::cell::Cell::new(false);
        let uploaded_any = std::cell::Cell::new(false);
        let _ =
            self.load_modified_with_prehash_tracked(honor_bda_epoch, Some(&uploaded_any), |load| {
                let tracked = |addr: u64, sz: u64, was_volatile: bool| {
                    any_loaded.set(true);
                    load(addr, sz, was_volatile, None);
                };
                if let Some(ref granular) = self.memory_tracking_granular {
                    let query = if read_ahead {
                        MultiRegionHandle::query_modified_seq_with_volatility
                    } else {
                        MultiRegionHandle::query_modified_seq_with_volatility_exact
                    };
                    query(granular, address, size, &tracked, ctx_seq);
                } else if let Some(ref tracking) = self.memory_tracking {
                    if let Some(was_volatile) =
                        self.take_ungranular_dirty(tracking, ctx_seq, |consecutive_check| {
                            tracking.reprotect_with_check(false, consecutive_check);
                        })
                    {
                        tracked(self.address, self.size(), was_volatile);
                    }
                }
            });
        if any_loaded.get() {
            self.whole_clean_probe_seq
                .store(i32::MIN, Ordering::Release);
        }
        let (inline_up, _) = self.sync_inline_dirty_with_fdg(address, size, fdg);
        uploaded_any.get() || inline_up
    }

    /// Consumes the dirty flag of a buffer that is tracked as a whole by calling
    /// `reprotect(consecutive_check)`, unless it was checked for `sequence_number`
    /// already.
    ///
    /// Returns whether it was volatile before if it has to be uploaded.
    fn take_ungranular_dirty(
        &self,
        tracking: &RegionHandle,
        sequence_number: i32,
        reprotect: impl FnOnce(bool),
    ) -> Option<bool> {
        let prev_seq = self.sequence_number.load(Ordering::Acquire);
        if sequence_number == prev_seq || !tracking.dirty_or_volatile() {
            return None;
        }
        // Before consuming the dirty flag, so that being forced dirty from here
        // on has this checked again.
        self.sequence_number
            .store(sequence_number, Ordering::Release);
        let cur_frame = self.context.frame_number() as u32;
        let prev_frame = self
            .last_ungranular_frame
            .swap(cur_frame, Ordering::Relaxed);
        let was_volatile = tracking.is_volatile();
        // Preserve BDA exposed-page cadence rules (`exposed_pages_are_judged_by_the_searches_between_writes`):
        // only non-BDA non-granular handles use `consecutive_check` to promote intra-frame
        // streaming UBOs across back-to-back sequence numbers in the same frame.
        let consecutive_check = !self.is_bda_exposed()
            && prev_seq.wrapping_add(1) == sequence_number
            && prev_frame == cur_frame;
        reprotect(consecutive_check);
        Some(was_volatile)
    }

    /// Has `find` call the function it is given for each modified run of pages (address,
    /// size, whether they were volatile), and uploads those. Returns whether any
    /// volatile pages may have been demoted by [`Self::apply_findings`].
    fn load_modified(
        &self,
        honor_bda_epoch: bool,
        find: impl FnOnce(&dyn Fn(u64, u64, bool)),
    ) -> bool {
        self.load_modified_with_prehash(honor_bda_epoch, |load| {
            find(&|addr, sz, was_volatile| load(addr, sz, was_volatile, None));
        })
    }

    fn load_modified_collect_findings<'a>(
        &self,
        honor_bda_epoch: bool,
        find: impl FnOnce(&dyn Fn(u64, u64, bool, Option<PrehashedRun<'a>>)),
    ) -> PageFindings {
        self.load_modified_collect_findings_tracked(honor_bda_epoch, None, find)
    }

    fn load_modified_collect_findings_tracked<'a>(
        &self,
        honor_bda_epoch: bool,
        uploaded_any: Option<&std::cell::Cell<bool>>,
        find: impl FnOnce(&dyn Fn(u64, u64, bool, Option<PrehashedRun<'a>>)),
    ) -> PageFindings {
        let findings = std::cell::RefCell::new(PageFindings::default());
        let region_modified =
            |m_addr: u64, m_size: u64, was_volatile: bool, prehashed: Option<PrehashedRun<'a>>| {
                let ranges = if self.has_modified_ranges.load(Ordering::Acquire) {
                    self.modified_ranges.get().map(Arc::as_ref)
                } else {
                    None
                };
                if was_volatile {
                    let load_volatile = |addr: u64, sz: u64, cpu_sync: bool| {
                        let (unchanged, checked) = self.load_region_hashed_inner(
                            addr,
                            sz,
                            honor_bda_epoch,
                            true,
                            cpu_sync,
                            prehashed,
                            &mut findings.borrow_mut(),
                        );
                        if let Some(flag) = uploaded_any.filter(|_| unchanged < checked) {
                            flag.set(true);
                        }
                    };
                    self.region_modified_inner(m_addr, m_size, ranges, &load_volatile);
                } else {
                    let load_direct = |addr: u64, sz: u64, cpu_sync: bool| {
                        let did_up = self.load_region_tracked(
                            addr,
                            sz,
                            cpu_sync,
                            prehashed,
                            &mut findings.borrow_mut(),
                        );
                        if let Some(flag) = uploaded_any.filter(|_| did_up) {
                            flag.set(true);
                        }
                    };
                    self.region_modified_inner(m_addr, m_size, ranges, &load_direct);
                }
            };

        find(&region_modified);
        findings.take()
    }

    fn load_modified_with_prehash<'a>(
        &self,
        honor_bda_epoch: bool,
        find: impl FnOnce(&dyn Fn(u64, u64, bool, Option<PrehashedRun<'a>>)),
    ) -> bool {
        self.load_modified_with_prehash_tracked(honor_bda_epoch, None, find)
    }

    fn load_modified_with_prehash_tracked<'a>(
        &self,
        honor_bda_epoch: bool,
        uploaded_any: Option<&std::cell::Cell<bool>>,
        find: impl FnOnce(&dyn Fn(u64, u64, bool, Option<PrehashedRun<'a>>)),
    ) -> bool {
        let findings =
            self.load_modified_collect_findings_tracked(honor_bda_epoch, uploaded_any, find);
        let any_demoted = !findings.settled.is_empty() || !findings.rewritten.is_empty();
        if !findings.is_empty() {
            self.apply_findings(findings, &|m_addr, m_size| {
                let ranges = if self.has_modified_ranges.load(Ordering::Acquire) {
                    self.modified_ranges.get().map(Arc::as_ref)
                } else {
                    None
                };
                let load_volatile = |addr: u64, sz: u64, cpu_sync: bool| {
                    let mut ignored = PageFindings::default();
                    let (unchanged, checked) = self.load_region_hashed_inner(
                        addr,
                        sz,
                        honor_bda_epoch,
                        true,
                        cpu_sync,
                        None,
                        &mut ignored,
                    );
                    if let Some(flag) = uploaded_any.filter(|_| unchanged < checked) {
                        flag.set(true);
                    }
                };
                self.region_modified_inner(m_addr, m_size, ranges, &load_volatile);
            });
        }
        any_demoted
    }

    /// Re-checks a span of newly demoted volatile pages after OS write
    /// protection has been restored, uploading any writes that raced before the
    /// protection took effect.
    #[cold]
    fn load_region_after_demotion(
        &self,
        m_addr: u64,
        m_size: u64,
        prehashed: Option<PrehashedRun<'_>>,
    ) {
        let ranges = if self.has_modified_ranges.load(Ordering::Acquire) {
            self.modified_ranges.get().map(Arc::as_ref)
        } else {
            None
        };
        let load_volatile = |addr: u64, sz: u64, cpu_sync: bool| {
            let mut ignored = PageFindings::default();
            self.load_region_hashed_inner(addr, sz, false, true, cpu_sync, prehashed, &mut ignored);
        };
        self.region_modified_inner(m_addr, m_size, ranges, &load_volatile);
    }

    /// Stamps settled demotion metadata and re-checks all merged demoted spans
    /// for a buffer inside [`BdaDirtyQueue::apply_batched_demotions`], coalescing
    /// `volatile_page_hashes` locking across metadata + spans when no GPU-modified
    /// ranges require `exclude_modified_regions`.
    #[cold]
    fn complete_batched_demotion_spans<'a>(
        &self,
        settled: &[usize],
        spans: &[(usize, u64, u64)],
        prehash_for: impl Fn(usize) -> Option<PrehashedRun<'a>>,
    ) {
        if settled.is_empty() && spans.is_empty() {
            return;
        }
        let buf_end = self.address + self.size();
        let any_span_guest_stale = if self.has_modified_ranges.load(Ordering::Acquire) {
            self.modified_ranges
                .get()
                .filter(|ranges| !ranges.is_empty_fast())
                .is_some_and(|ranges| {
                    spans.iter().any(|&(_, raw_addr, raw_size)| {
                        let m_addr = raw_addr.max(self.address);
                        let max_size = buf_end.saturating_sub(m_addr);
                        let m_size = raw_size.min(max_size);
                        m_size > 0 && ranges.is_guest_stale(m_addr, m_size)
                    })
                })
        } else {
            false
        };
        if !any_span_guest_stale {
            let mut stack_sync = [true; 16];
            let mut heap_sync = Vec::new();
            let cpu_syncs: &mut [bool] = if spans.len() <= stack_sync.len() {
                &mut stack_sync[..spans.len()]
            } else {
                heap_sync.resize(spans.len(), true);
                &mut heap_sync
            };
            for (slot, &(_, raw_addr, raw_size)) in cpu_syncs.iter_mut().zip(spans) {
                let m_addr = raw_addr.max(self.address);
                let max_size = buf_end.saturating_sub(m_addr);
                let m_size = raw_size.min(max_size);
                if m_size > 0 {
                    *slot = !self.clear_dirty(m_addr, m_size);
                }
            }
            let mut vh = self.volatile_page_hashes.lock();
            if !settled.is_empty() {
                let frame = self.context.frame_number() as u32;
                for &page in settled {
                    vh.history[page].demoted_frame = Some(frame);
                }
            }
            let mut total_checked = 0u32;
            let mut total_unchanged = 0u32;
            let mut ignored = PageFindings::default();
            for (idx, (&(_, raw_addr, raw_size), &cpu_sync)) in
                spans.iter().zip(cpu_syncs.iter()).enumerate()
            {
                let m_addr = raw_addr.max(self.address);
                let max_size = buf_end.saturating_sub(m_addr);
                let m_size = raw_size.min(max_size);
                if m_size == 0 {
                    continue;
                }
                let (unchanged, checked) = self.load_region_hashed_locked(
                    m_addr,
                    m_size,
                    false,
                    true,
                    cpu_sync,
                    prehash_for(idx),
                    &mut ignored,
                    &mut vh,
                );
                total_unchanged += unchanged;
                total_checked += checked;
            }
            let likely = vh.are_changes_likely();
            if self.volatile_changes_likely.load(Ordering::Relaxed) != likely {
                self.volatile_changes_likely
                    .store(likely, Ordering::Relaxed);
            }
            drop(vh);
            if ext_flush_diag_enabled() && total_checked != 0 {
                PAGES_CHECKED.fetch_add(u64::from(total_checked), Ordering::Relaxed);
                PAGES_UNCHANGED.fetch_add(u64::from(total_unchanged), Ordering::Relaxed);
            }
            return;
        }
        if !settled.is_empty() {
            let frame = self.context.frame_number() as u32;
            let mut hashes = self.volatile_page_hashes.lock();
            for &page in settled {
                hashes.history[page].demoted_frame = Some(frame);
            }
        }
        for (idx, &(_, m_addr, m_size)) in spans.iter().enumerate() {
            self.load_region_after_demotion(m_addr, m_size, prehash_for(idx));
        }
    }

    /// Applies non-reprotect finding actions (`unpin`, `expect_frequent_writes`,
    /// `pin`) before taking `tracking_lock`, returning the sorted deduplicated
    /// page indices to demote (or `None` when nothing requires demotion).
    #[cold]
    fn prepare_findings_for_demotion(
        &self,
        owner: usize,
        findings: PageFindings,
        any_volatile: bool,
    ) -> Option<PreparedDemotion> {
        // The handles only cover the same pages as the hashes if both start at one.
        if self.address & PAGE_MASK != 0 {
            return None;
        }
        let PageFindings {
            settled: mut demoted,
            rewritten,
            unpinned,
            unsettled,
        } = findings;
        for page in unpinned {
            self.unpin_page(page);
        }
        for handle in unsettled
            .into_iter()
            .filter_map(|page| self.page_handle(page))
        {
            handle.expect_frequent_writes();
        }
        // The pages added below are write-tracked for another reason.
        let settled = demoted.clone();
        for page in rewritten {
            // If this was one write too many, it has just become volatile.
            if self.pin_page(page) {
                demoted.push(page);
            }
        }
        if demoted.is_empty() {
            return None;
        }
        demoted.sort_unstable();
        demoted.dedup();
        Some(PreparedDemotion {
            owner,
            settled,
            demoted_req: demoted,
            any_volatile,
            any_demoted: true,
        })
    }

    /// Records demotion metadata and returns the merged `(address, size)` spans
    /// that must be re-checked after OS write protection has been restored.
    #[cold]
    fn record_demotion_metadata(&self, settled: &[usize], demoted: Vec<usize>) -> Vec<(u64, u64)> {
        if ext_flush_diag_enabled() {
            PAGES_DEMOTED.fetch_add(demoted.len() as u64, Ordering::Relaxed);
        }
        if !settled.is_empty() {
            let frame = self.context.frame_number() as u32;
            let mut hashes = self.volatile_page_hashes.lock();
            // In order, as that is how they were passed on.
            for &page in settled {
                if demoted.binary_search(&page).is_ok() {
                    hashes.history[page].demoted_frame = Some(frame);
                }
            }
        }
        let spans = demoted
            .into_iter()
            .map(|page| (self.address + page as u64 * PAGE_SIZE, PAGE_SIZE))
            .collect();
        let merged = merge_spans(spans);
        for &(addr, sz) in &merged {
            self.clear_volatile_verified_cpu_gen_range(addr, sz);
        }
        merged
    }

    /// Records demotion metadata and runs `load_changed` for merged spans after
    /// OS write protection has been flushed.
    #[cold]
    fn complete_demotion_findings(
        &self,
        settled: &[usize],
        demoted: Vec<usize>,
        load_changed: &dyn Fn(u64, u64),
    ) {
        // A write between the check and the protection was not reported.
        for (address, size) in self.record_demotion_metadata(settled, demoted) {
            load_changed(address, size);
        }
    }

    /// Change how pages are tracked according to what checking them has shown.
    ///
    /// `load_changed` has to upload what differs from the hashes in a span.
    #[cold]
    fn apply_findings(&self, findings: PageFindings, load_changed: &dyn Fn(u64, u64)) {
        let Some(prep) = self.prepare_findings_for_demotion(0, findings, false) else {
            return;
        };
        let demoted = if let Some(ref granular) = self.memory_tracking_granular {
            granular.demote_volatile_pages(&prep.demoted_req)
        } else {
            let tracking = self.memory_tracking.as_ref();
            let mut d = prep.demoted_req;
            d.retain(|&page| page == 0 && tracking.is_some_and(RegionHandle::demote_volatile));
            d
        };
        self.complete_demotion_findings(&prep.settled, demoted, load_changed);
    }

    /// Tracking handle of page `index`.
    fn page_handle(&self, index: usize) -> Option<&RegionHandle> {
        self.memory_tracking_granular.as_ref().map_or_else(
            || self.memory_tracking.as_ref().filter(|_| index == 0),
            |granular| granular.handles().get(index).map(AsRef::as_ref),
        )
    }

    /// Keep page `index` write-tracked, if that is of use and not done for too many
    /// already. Returns whether the page is pinned now.
    fn pin_page(&self, index: usize) -> bool {
        let (Some(queue), Some(handle)) = (self.bda_queue.get(), self.page_handle(index)) else {
            return false;
        };
        if !queue.try_pin_page() {
            return false;
        }
        self.pinned_pages.fetch_add(1, Ordering::Relaxed);
        handle.set_write_tracked_only(true);
        self.volatile_page_hashes.lock().history[index].pinned = true;
        if ext_flush_diag_enabled() {
            PAGES_PINNED.fetch_add(1, Ordering::Relaxed);
        }
        true
    }

    /// Undo [`Self::pin_page`] for all pages, once they no longer count toward
    /// [`BdaDirtyQueue::pinned_pages`].
    fn unpin_all_pages(&self) {
        let mut hashes = self.volatile_page_hashes.lock();
        for (index, page) in hashes.history.iter_mut().enumerate() {
            if std::mem::take(&mut page.pinned) {
                if let Some(handle) = self.page_handle(index) {
                    handle.set_write_tracked_only(false);
                }
            }
        }
    }

    /// Undo [`Self::pin_page`].
    fn unpin_page(&self, index: usize) {
        let Some(handle) = self.page_handle(index) else {
            return;
        };
        handle.set_write_tracked_only(false);
        self.volatile_page_hashes.lock().history[index].pinned = false;
        // None are left to release if the buffer was withdrawn meanwhile.
        let mut pages = self.pinned_pages.load(Ordering::Relaxed);
        while pages != 0 {
            let released = self.pinned_pages.compare_exchange_weak(
                pages,
                pages - 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
            match released {
                Ok(_) => {
                    if let Some(queue) = self.bda_queue.get() {
                        queue.release_pinned_pages(1);
                    }
                    break;
                }
                Err(actual) => pages = actual,
            }
        }
        if ext_flush_diag_enabled() {
            PAGES_UNPINNED.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Flush only the coalesced inline `dirty_start..dirty_end` span overlapping
    /// `[address, address + size)` without scanning granular page tracking.
    #[inline]
    pub fn sync_inline_dirty_only(&self, address: u64, size: u64) {
        let fdg = self.force_dirty_gen.load(Ordering::Acquire);
        let _ = self.sync_inline_dirty_with_fdg(address, size, fdg);
    }

    /// Flush any coalesced inline `dirty_start..dirty_end` span overlapping
    /// `[address, address + size)` and publish `synced_fdg = fdg` once the
    /// upload finishes with zero remaining pending inline dirties.
    ///
    /// Returns `(did_upload, inline_clean)`.
    #[inline]
    pub fn sync_inline_dirty_with_fdg(&self, address: u64, size: u64, fdg: u64) -> (bool, bool) {
        if self.dirty_start.load(Ordering::Acquire) == NO_DIRTY {
            if self.in_flight_inline_uploads.load(Ordering::Acquire) == 0
                && self.dirty_start.load(Ordering::Acquire) == NO_DIRTY
                && self.force_dirty_gen.load(Ordering::Acquire) == fdg
                && self.synced_fdg.load(Ordering::Relaxed) != fdg
            {
                self.synced_fdg.store(fdg, Ordering::Release);
            }
            return (false, true);
        }
        let maybe_range = {
            let _guard = self.dirty_lock.lock();
            let dirty_start = self.dirty_start.load(Ordering::Relaxed);
            if dirty_start == NO_DIRTY {
                drop(_guard);
                if self.in_flight_inline_uploads.load(Ordering::Acquire) == 0
                    && self.dirty_start.load(Ordering::Acquire) == NO_DIRTY
                    && self.force_dirty_gen.load(Ordering::Acquire) == fdg
                    && self.synced_fdg.load(Ordering::Relaxed) != fdg
                {
                    self.synced_fdg.store(fdg, Ordering::Release);
                }
                return (false, true);
            }
            let dirty_end = self.dirty_end.load(Ordering::Relaxed);
            let end = address + size;
            if end > dirty_start && address < dirty_end {
                self.in_flight_inline_uploads.fetch_add(1, Ordering::AcqRel);
                self.dirty_start.store(NO_DIRTY, Ordering::Release);
                Some((dirty_start, dirty_end))
            } else {
                None
            }
        };
        let Some((dirty_start, dirty_end)) = maybe_range else {
            return (false, false);
        };
        if self.has_modified_ranges.load(Ordering::Acquire) {
            if let Some(ranges) = self.modified_ranges.get() {
                let load_fn = |addr: u64, sz: u64| {
                    self.load_region(addr, sz, false);
                };
                ranges.exclude_modified_regions(dirty_start, dirty_end - dirty_start, &load_fn);
            } else {
                self.load_region(dirty_start, dirty_end - dirty_start, false);
            }
        } else {
            self.load_region(dirty_start, dirty_end - dirty_start, false);
        }
        let prev_in_flight = self.in_flight_inline_uploads.fetch_sub(1, Ordering::AcqRel);
        let inline_clean = self.dirty_start.load(Ordering::Acquire) == NO_DIRTY;
        if prev_in_flight == 1
            && inline_clean
            && self.force_dirty_gen.load(Ordering::Acquire) == fdg
        {
            self.synced_fdg.store(fdg, Ordering::Release);
        }
        (true, inline_clean)
    }

    /// Load a region from guest memory into the host buffer. See [`Self::upload_copied`]
    /// for `cpu_sync`.
    fn load_region(&self, m_address: u64, m_size: u64, cpu_sync: bool) {
        if self.has_volatile_hashes.load(Ordering::Acquire) {
            self.invalidate_volatile_hashes_range(m_address, m_size);
        }
        with_sync_bytes(&self.physical_memory, m_address, m_size as usize, |bytes| {
            self.upload_copied(m_address, bytes, cpu_sync);
        });
    }

    /// Upload a guest region that write tracking reported dirty, skipping
    /// unchanged pages while that pays off for this buffer.
    ///
    /// Returns `true` if any bytes were uploaded.
    fn load_region_tracked(
        &self,
        m_address: u64,
        m_size: u64,
        cpu_sync: bool,
        prehashed: Option<PrehashedRun<'_>>,
        findings: &mut PageFindings,
    ) -> bool {
        // Shaders may write to an exposed buffer unnoticed, so it matters whether the
        // guest keeps writing the same to a page, see `PageFindings::rewritten`.
        // Compared to the fault that led here, finding out costs next to nothing.
        let is_exposed = self.is_bda_exposed();
        let is_small = m_size <= MAX_HASHED_UPLOAD_SIZE;
        let check = if is_exposed {
            is_small || self.has_page_hashes(m_address, m_size)
        } else {
            is_small && self.upload_dedup.should_check()
        };
        if !check {
            if !self.try_upload_precopied_raw(m_address, m_size, cpu_sync, prehashed) {
                self.load_region(m_address, m_size, cpu_sync);
            }
            return m_size > 0;
        }
        // Unlike volatile pages, these were written for certain. If the guest wrote
        // the same as before, e.g. to reset a counter, that has to replace what a
        // shader may have written since the hashes were taken.
        let (unchanged, pages) = self.load_region_hashed_inner(
            m_address, m_size, true, false, cpu_sync, prehashed, findings,
        );
        if !is_exposed {
            self.upload_dedup.record(unchanged, pages);
        }
        unchanged < pages
    }

    /// Uploads a large unhashed non-volatile run directly from a pre-copied
    /// `Arc<Vec<u8>>` populated by [`BdaHashPool`], uploading any trailing
    /// `< 4 KiB` partial page via [`Self::load_region`].
    fn try_upload_precopied_raw(
        &self,
        m_address: u64,
        m_size: u64,
        cpu_sync: bool,
        prehashed: Option<PrehashedRun<'_>>,
    ) -> bool {
        if !cpu_sync {
            return false;
        }
        let Some(pre) = prehashed else {
            return false;
        };
        let Some((copied_arc, base_off)) = pre.copied else {
            return false;
        };
        let Some(start_idx) = pre.page_index(m_address, PAGE_SIZE as usize) else {
            return false;
        };
        let avail_pages = (pre.page_count - start_idx).min((m_size >> 12) as usize);
        if avail_pages == 0
            || !pre.ok[start_idx..start_idx + avail_pages]
                .iter()
                .all(|flag| flag.load(Ordering::Relaxed) == 2)
        {
            return false;
        }
        let copied_bytes = avail_pages * (PAGE_SIZE as usize);
        if self.has_volatile_hashes.load(Ordering::Acquire) {
            self.invalidate_volatile_hashes_range(m_address, copied_bytes as u64);
        }
        let dst_offset = (m_address - self.address) as i32;
        let src_offset = base_off + start_idx * (PAGE_SIZE as usize);
        self.upload_spans_owned(&[(dst_offset, src_offset, copied_bytes)], copied_arc);
        let rem = m_size - copied_bytes as u64;
        if rem > 0 {
            self.load_region(m_address + copied_bytes as u64, rem, cpu_sync);
        }
        true
    }

    /// Whether any page of `[address, address + size)` has a hash.
    fn has_page_hashes(&self, address: u64, size: u64) -> bool {
        if !self.has_volatile_hashes.load(Ordering::Acquire) {
            return false;
        }
        let base_page = self.address >> 12;
        let first = ((address >> 12) - base_page) as usize;
        let last = (((address + size - 1) >> 12) - base_page) as usize;
        let min_p = self.vh_min_page.load(Ordering::Acquire) as usize;
        let max_p = self.vh_max_page.load(Ordering::Acquire) as usize;
        if last < min_p || first >= max_p {
            return false;
        }
        self.volatile_page_hashes.lock().has_any(first, last)
    }

    /// Consumes a prefix of `cur_addr..end_address` whose pages were copied and
    /// hashed in parallel by `BdaHashPool`, uploading changed coalesced spans
    /// directly from `copied_arc` via zero-copy owned batching when `cpu_sync`.
    ///
    /// Returns `true` when the entire `cur_addr..end_address` range was handled.
    #[inline]
    fn load_precopied_pages(
        &self,
        pre: PrehashedRun<'_>,
        copied_arc: &Arc<Vec<u8>>,
        cur_addr: &mut u64,
        end_address: u64,
        cpu_sync: bool,
        vh: &mut VolatilePageHashes,
        check: &mut PageCheck<'_>,
        checked_pages: &mut u32,
        unchanged_pages: &mut u32,
    ) -> bool {
        let mut copy_spans = BUFFER_SYNC_SPANS.take();
        let mut any_hash_stored = false;
        let mut handled_all = true;
        let base_page = self.address >> 12;
        while *cur_addr < end_address {
            let page_end = end_address.min((*cur_addr & !PAGE_MASK) + PAGE_SIZE);
            let page_len = (page_end - *cur_addr) as usize;
            let Some((flag, hash, copy_off)) = pre.get_status(*cur_addr, page_len) else {
                handled_all = false;
                break;
            };
            if flag == 1 {
                let index = ((*cur_addr >> 12) - base_page) as usize;
                let last = vh.hashes.get(index).copied().unwrap_or(NO_PAGE_HASH);
                if check.volatile
                    && self.starts_page(*cur_addr)
                    && last != NO_PAGE_HASH
                    && last.0 == page_len as u32
                    && (last.1, last.2) == hash
                    && check.is_current(vh, index)
                {
                    vh.note_volatile_check(false);
                    if page_len as u64 == PAGE_SIZE {
                        check.record(vh, index, true, false);
                    }
                    *checked_pages += 1;
                    *unchanged_pages += 1;
                    *cur_addr = page_end;
                    continue;
                }
                handled_all = false;
                break;
            }
            *checked_pages += 1;
            if self.check_page(*cur_addr, page_len, hash, vh, check, &mut any_hash_stored) {
                *unchanged_pages += 1;
            } else {
                let offset = (*cur_addr - self.address) as i32;
                match copy_spans.last_mut() {
                    Some(last)
                        if last.0 + last.2 as i32 == offset && last.1 + last.2 == copy_off =>
                    {
                        last.2 += page_len;
                    }
                    _ => copy_spans.push((offset, copy_off, page_len)),
                }
            }
            *cur_addr = page_end;
        }
        if !copy_spans.is_empty() {
            if cpu_sync {
                self.upload_spans_owned(&copy_spans, copied_arc);
            } else {
                self.upload_spans(&copy_spans, copied_arc.as_slice(), false);
            }
            copy_spans.clear();
        }
        BUFFER_SYNC_SPANS.set(copy_spans);
        if any_hash_stored {
            self.volatile_hash_gen.fetch_add(1, Ordering::Release);
        }
        handled_all
    }

    /// Upload a guest region, skipping individual 4 KiB pages whose 128-bit
    /// content hash matches the last uploaded snapshot. Returns
    /// `(unchanged pages, checked pages)`.
    ///
    /// With `honor_bda_epoch`, pages of the region are uploaded regardless if a
    /// shader wrote through device addresses since their last upload, as the host
    /// buffer may no longer hold what was uploaded.
    ///
    /// `volatile` tells whether the pages are, and `findings` receives those that
    /// should be tracked in another way from now on. See [`Self::upload_copied`] for
    /// `cpu_sync`.
    #[allow(clippy::too_many_arguments)]
    fn load_region_hashed_inner(
        &self,
        m_address: u64,
        m_size: u64,
        honor_bda_epoch: bool,
        volatile: bool,
        cpu_sync: bool,
        prehashed: Option<PrehashedRun<'_>>,
        findings: &mut PageFindings,
    ) -> (u32, u32) {
        let mut vh = self.volatile_page_hashes.lock();
        let (unchanged_pages, checked_pages) = self.load_region_hashed_locked(
            m_address,
            m_size,
            honor_bda_epoch,
            volatile,
            cpu_sync,
            prehashed,
            findings,
            &mut vh,
        );
        let likely = vh.are_changes_likely();
        if self.volatile_changes_likely.load(Ordering::Relaxed) != likely {
            self.volatile_changes_likely
                .store(likely, Ordering::Relaxed);
        }
        drop(vh);
        if ext_flush_diag_enabled() {
            PAGES_CHECKED.fetch_add(u64::from(checked_pages), Ordering::Relaxed);
            PAGES_UNCHANGED.fetch_add(u64::from(unchanged_pages), Ordering::Relaxed);
        }
        (unchanged_pages, checked_pages)
    }

    fn load_region_hashed_locked(
        &self,
        m_address: u64,
        m_size: u64,
        honor_bda_epoch: bool,
        volatile: bool,
        cpu_sync: bool,
        prehashed: Option<PrehashedRun<'_>>,
        findings: &mut PageFindings,
        vh: &mut VolatilePageHashes,
    ) -> (u32, u32) {
        let is_exposed = self.is_bda_exposed();
        let may_have_bda_writes = self.may_hold_bda_writes();
        let mut check = PageCheck {
            bda_epoch: self.context.bda_write_epoch(),
            // Non-BDA-exposed buffers cannot receive untracked BDA shader
            // writes, so unrelated compute `bda_write_epoch` bumps must never
            // invalidate their cached volatile page hashes.
            honor_bda_epoch: honor_bda_epoch && may_have_bda_writes,
            volatile,
            is_exposed,
            // Only used to tell it from the frame of the last check.
            frame: self.context.frame_number() as u32,
            findings,
        };
        let mut unchanged_pages = 0;
        let mut checked_pages = 0;
        let end_address = m_address + m_size;
        let mut cur_addr = m_address;
        let mut first_miss_addr = u64::MAX;
        if let Some(pre) = prehashed {
            if let Some((copied_arc, _)) = pre.copied {
                if self.load_precopied_pages(
                    pre,
                    copied_arc,
                    &mut cur_addr,
                    end_address,
                    cpu_sync,
                    vh,
                    &mut check,
                    &mut checked_pages,
                    &mut unchanged_pages,
                ) {
                    return (unchanged_pages, checked_pages);
                }
            }
        }
        if check.volatile && self.starts_page(cur_addr) {
            let base_page = self.address >> 12;
            let mut prefix_checked = false;
            if let Some(pre) = prehashed {
                prefix_checked = true;
                while cur_addr < end_address {
                    let page_end = end_address.min((cur_addr & !PAGE_MASK) + PAGE_SIZE);
                    let page_len = (page_end - cur_addr) as usize;
                    let index = ((cur_addr >> 12) - base_page) as usize;
                    let last = vh.hashes.get(index).copied().unwrap_or(NO_PAGE_HASH);
                    if last == NO_PAGE_HASH
                        || last.0 != page_len as u32
                        || !check.is_current(vh, index)
                    {
                        break;
                    }
                    let Some(hash) = pre.get(cur_addr, page_len) else {
                        prefix_checked = false;
                        break;
                    };
                    if hash != (last.1, last.2) {
                        break;
                    }
                    vh.note_volatile_check(false);
                    if page_len as u64 == PAGE_SIZE {
                        check.record(vh, index, true, false);
                    }
                    checked_pages += 1;
                    unchanged_pages += 1;
                    cur_addr = page_end;
                }
            }
            if cur_addr < end_address && !prefix_checked && !vh.are_changes_likely() {
                let total_len = (end_address - cur_addr) as usize;
                let _ = self
                    .physical_memory
                    .with_backing_slice(cur_addr, total_len, |all_words| {
                        prefix_checked = true;
                        let mut byte_off = 0usize;
                        while cur_addr < end_address {
                            let page_end = end_address.min((cur_addr & !PAGE_MASK) + PAGE_SIZE);
                            let page_len = (page_end - cur_addr) as usize;
                            if (page_len & 7) != 0 || (byte_off & 7) != 0 {
                                break;
                            }
                            let index = ((cur_addr >> 12) - base_page) as usize;
                            let last = vh.hashes.get(index).copied().unwrap_or(NO_PAGE_HASH);
                            if last == NO_PAGE_HASH
                                || last.0 != page_len as u32
                                || !check.is_current(vh, index)
                            {
                                break;
                            }
                            let word_start = byte_off >> 3;
                            let word_len = page_len >> 3;
                            let hash =
                                hash_words_128(&all_words[word_start..word_start + word_len]);
                            if hash != (last.1, last.2) {
                                break;
                            }
                            vh.note_volatile_check(false);
                            if page_len as u64 == PAGE_SIZE {
                                check.record(vh, index, true, false);
                            }
                            checked_pages += 1;
                            unchanged_pages += 1;
                            cur_addr = page_end;
                            byte_off += page_len;
                        }
                    });
            }
            if cur_addr == end_address {
                return (unchanged_pages, checked_pages);
            }
            if prefix_checked {
                first_miss_addr = cur_addr;
            }
        }
        let mut spans = BUFFER_SYNC_SPANS.take();
        let mut any_hash_stored = false;
        with_sync_scratch((end_address - cur_addr) as usize, |scratch| {
            // The pages that are to be uploaded are at the start of `scratch`, and `spans`
            // tells where they go. The next one is copied behind them, and simply
            // overwritten if it turns out to be unchanged.
            let mut packed_len = 0;
            if cur_addr < end_address && (cur_addr & 7) == 0 && (end_address & 7) == 0 {
                let base_addr = cur_addr;
                let base_page = self.address >> 12;
                let total_len = (end_address - cur_addr) as usize;
                let _ =
                    self.physical_memory
                        .with_backing_slice(base_addr, total_len, |all_words| {
                            while cur_addr < end_address {
                                let page_end = end_address.min((cur_addr & !PAGE_MASK) + PAGE_SIZE);
                                let page_len = (page_end - cur_addr) as usize;
                                if (page_len & 7) != 0 {
                                    break;
                                }
                                checked_pages += 1;
                                let word_off = ((cur_addr - base_addr) >> 3) as usize;
                                let word_len = page_len >> 3;
                                let words = &all_words[word_off..word_off + word_len];
                                let pre_hash =
                                    prehashed.and_then(|pre| pre.get(cur_addr, page_len));
                                let skip_in_place = cur_addr != first_miss_addr
                                    && check.volatile
                                    && (pre_hash.is_some() || !vh.are_changes_likely())
                                    && self.starts_page(cur_addr)
                                    && {
                                        let index = ((cur_addr >> 12) - base_page) as usize;
                                        let last =
                                            vh.hashes.get(index).copied().unwrap_or(NO_PAGE_HASH);
                                        if last != NO_PAGE_HASH
                                            && last.0 == page_len as u32
                                            && check.is_current(vh, index)
                                        {
                                            // Consume pre-computed `BdaHashPool` hashes first,
                                            // or hash directly in guest backing memory when
                                            // changes are unlikely so unchanged volatile pages
                                            // skip copying to `scratch`. When changes are
                                            // likely and no pre-hash exists, go straight to
                                            // single-pass `copy_and_hash_128` to avoid hashing
                                            // every changed 4 KiB page twice.
                                            let hash =
                                                pre_hash.unwrap_or_else(|| hash_words_128(words));
                                            if hash == (last.1, last.2) {
                                                vh.note_volatile_check(false);
                                                if page_len as u64 == PAGE_SIZE {
                                                    check.record(vh, index, true, false);
                                                }
                                                true
                                            } else {
                                                false
                                            }
                                        } else {
                                            false
                                        }
                                    };
                                if skip_in_place {
                                    unchanged_pages += 1;
                                    cur_addr = page_end;
                                    continue;
                                }
                                if packed_len + page_len > scratch.len() {
                                    if !spans.is_empty() {
                                        self.upload_spans(&spans, &scratch[..packed_len], cpu_sync);
                                        spans.clear();
                                    }
                                    packed_len = 0;
                                }
                                let page = &mut scratch[packed_len..packed_len + page_len];
                                // Reuse the parallel hash-only `pre_hash` when available
                                // instead of re-hashing the 4 KiB page single-threaded.
                                let hash = if let Some(hash) = pre_hash {
                                    copy_words_to_bytes(words, page);
                                    hash
                                } else {
                                    copy_and_hash_128(words, page)
                                };
                                if self.check_page(
                                    cur_addr,
                                    page_len,
                                    hash,
                                    vh,
                                    &mut check,
                                    &mut any_hash_stored,
                                ) {
                                    unchanged_pages += 1;
                                } else {
                                    let offset = (cur_addr - self.address) as i32;
                                    match spans.last_mut() {
                                        Some(last) if last.0 + last.2 as i32 == offset => {
                                            last.2 += page_len;
                                        }
                                        _ => spans.push((offset, packed_len, page_len)),
                                    }
                                    packed_len += page_len;
                                }
                                cur_addr = page_end;
                            }
                        });
            }
            while cur_addr < end_address {
                // Split at page boundaries: only a page that is seen whole can be
                // recognized as unchanged.
                let page_end = end_address.min((cur_addr & !PAGE_MASK) + PAGE_SIZE);
                let page_len = (page_end - cur_addr) as usize;
                checked_pages += 1;
                if cur_addr != first_miss_addr
                    && self.is_unchanged_in_place(cur_addr, page_len, prehashed, vh, &mut check)
                {
                    unchanged_pages += 1;
                    cur_addr = page_end;
                    continue;
                }
                if packed_len + page_len > scratch.len() {
                    if !spans.is_empty() {
                        self.upload_spans(&spans, &scratch[..packed_len], cpu_sync);
                        spans.clear();
                    }
                    packed_len = 0;
                }
                let page = &mut scratch[packed_len..packed_len + page_len];
                let hash = if let Some(hash) = prehashed.and_then(|pre| pre.get(cur_addr, page_len))
                {
                    self.physical_memory.read_bytes(cur_addr, page);
                    hash
                } else {
                    self.copy_and_hash_guest(cur_addr, page)
                };
                if self.check_page(
                    cur_addr,
                    page_len,
                    hash,
                    vh,
                    &mut check,
                    &mut any_hash_stored,
                ) {
                    unchanged_pages += 1;
                } else {
                    let offset = (cur_addr - self.address) as i32;
                    match spans.last_mut() {
                        Some(last) if last.0 + last.2 as i32 == offset => last.2 += page_len,
                        _ => spans.push((offset, packed_len, page_len)),
                    }
                    packed_len += page_len;
                }
                cur_addr = page_end;
            }
            if !spans.is_empty() {
                self.upload_spans(&spans, &scratch[..packed_len], cpu_sync);
            }
        });
        if any_hash_stored {
            self.volatile_hash_gen.fetch_add(1, Ordering::Release);
        }
        spans.clear();
        BUFFER_SYNC_SPANS.set(spans);
        (unchanged_pages, checked_pages)
    }

    /// Whether the volatile page, or the part of it, of `len` bytes at `address` is what
    /// was last uploaded, as [`Self::check_page`] would tell.
    ///
    /// Hashes directly in host backing memory without copying to scratch so unchanged
    /// volatile pages skip memory copies even on mixed buffers where other pages change.
    /// If not unchanged, the page is copied and hashed again because the guest may be
    /// writing concurrently, ensuring the stored hash matches the uploaded bytes.
    fn is_unchanged_in_place(
        &self,
        address: u64,
        len: usize,
        prehashed: Option<PrehashedRun<'_>>,
        vh: &mut VolatilePageHashes,
        check: &mut PageCheck<'_>,
    ) -> bool {
        if !check.volatile
            || !self.starts_page(address)
            || (prehashed.is_none() && vh.are_changes_likely())
        {
            return false;
        }
        let index = ((address >> 12) - (self.address >> 12)) as usize;
        let last = vh.hashes.get(index).copied().unwrap_or(NO_PAGE_HASH);
        if last == NO_PAGE_HASH || last.0 != len as u32 || !check.is_current(vh, index) {
            return false;
        }
        let hash = prehashed.and_then(|pre| pre.get(address, len)).or_else(|| {
            self.physical_memory
                .with_backing_slice(address, len, hash_words_128)
        });
        if hash != Some((last.1, last.2)) {
            return false;
        }
        vh.note_volatile_check(false);
        if len as u64 == PAGE_SIZE {
            check.record(vh, index, true, false);
        }
        true
    }

    /// Copy the guest memory at `address` to `to`, and hash the copy.
    #[inline]
    fn copy_and_hash_guest(&self, address: u64, to: &mut [u8]) -> (u64, u64) {
        let hash = self
            .physical_memory
            .with_backing_slice(address, to.len(), |from| copy_and_hash_128(from, to));
        hash.unwrap_or_else(|| {
            self.physical_memory.read_bytes(address, to);
            hash_bytes_128(to)
        })
    }

    /// Whether a span from `address` on has its first page from the start, as far as
    /// the buffer covers that page.
    const fn starts_page(&self, address: u64) -> bool {
        address == self.address || (address & PAGE_MASK) == 0
    }

    /// Compare the page, or the part of it, of `len` bytes at `address` with what was
    /// last uploaded, going by the `hash` of its guest memory.
    ///
    /// Returns `true` if that still is what the host buffer holds, as far as `check`
    /// trusts it. If not, the page has to be uploaded, and `hash` is kept for it.
    fn check_page(
        &self,
        address: u64,
        len: usize,
        hash: (u64, u64),
        vh: &mut VolatilePageHashes,
        check: &mut PageCheck<'_>,
        any_hash_stored: &mut bool,
    ) -> bool {
        let index = ((address >> 12) - (self.address >> 12)) as usize;
        if !self.starts_page(address) {
            vh.remove(index, index);
            self.clear_volatile_fast_hashes_range(index, index);
            return false;
        }
        let entry = (len as u32, hash.0, hash.1);
        let last = vh.hashes.get(index).copied().unwrap_or(NO_PAGE_HASH);
        let same = last == entry;
        let unchanged = same && check.is_current(vh, index);
        if !unchanged {
            vh.store(index, entry, check.bda_epoch, self.page_count());
            let fh_opt = if check.is_exposed && check.volatile {
                Some(self.volatile_fast_hashes.get_or_init(|| {
                    (0..self.page_count())
                        .map(|_| AtomicU64::new(0))
                        .collect::<Vec<_>>()
                        .into_boxed_slice()
                }))
            } else {
                self.volatile_fast_hashes.get()
            };
            if let Some(slot) = fh_opt.and_then(|fh| fh.get(index)) {
                self.ensure_volatile_fast_hash_epoch_hi_locked(vh, check.bda_epoch);
                let page_addr = self.address + (index as u64) * PAGE_SIZE;
                let expected_len =
                    self.end_address().saturating_sub(page_addr).min(PAGE_SIZE) as usize;
                let tag = if len == expected_len {
                    Self::pack_fast_hash_tag(hash.0, check.bda_epoch)
                } else {
                    0
                };
                slot.store(tag, Ordering::Release);
            }
            if self.use_granular {
                if let Some(slot) = self
                    .volatile_page_verified_cpu_gen
                    .get()
                    .and_then(|pages| pages.get(index))
                {
                    if (slot.load(Ordering::Relaxed) & Self::VOLATILE_HASH_CLEARED_BIT) != 0 {
                        slot.fetch_and(!Self::VOLATILE_HASH_CLEARED_BIT, Ordering::Release);
                    }
                }
            } else if (self.non_granular_verified_cpu_gen.load(Ordering::Relaxed)
                & Self::VOLATILE_HASH_CLEARED_BIT)
                != 0
            {
                self.non_granular_verified_cpu_gen
                    .fetch_and(!Self::VOLATILE_HASH_CLEARED_BIT, Ordering::Release);
            }
            let page_u32 = u32::try_from(index).unwrap_or(u32::MAX - 1);
            if page_u32 < self.vh_min_page.load(Ordering::Relaxed) {
                self.vh_min_page.store(page_u32, Ordering::Release);
            }
            let next_page = page_u32.saturating_add(1);
            if next_page > self.vh_max_page.load(Ordering::Relaxed) {
                self.vh_max_page.store(next_page, Ordering::Release);
            }
            if !*any_hash_stored {
                *any_hash_stored = true;
                self.has_volatile_hashes.store(true, Ordering::Release);
            }
        }
        if unchanged && check.is_exposed && check.volatile {
            let fh = self.volatile_fast_hashes.get_or_init(|| {
                (0..self.page_count())
                    .map(|_| AtomicU64::new(0))
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            });
            if let Some(slot) = fh.get(index) {
                self.ensure_volatile_fast_hash_epoch_hi_locked(vh, check.bda_epoch);
                if slot.load(Ordering::Relaxed) == 0 {
                    let page_addr = self.address + (index as u64) * PAGE_SIZE;
                    let expected_len =
                        self.end_address().saturating_sub(page_addr).min(PAGE_SIZE) as usize;
                    if len == expected_len {
                        slot.store(
                            Self::pack_fast_hash_tag(hash.0, check.bda_epoch),
                            Ordering::Release,
                        );
                    }
                }
            }
        }
        // Without an earlier upload to compare with, there is nothing to learn.
        if last.0 == entry.0 {
            if check.volatile {
                vh.note_volatile_check(!same);
            }
            if len as u64 == PAGE_SIZE {
                check.record(vh, index, same, !unchanged);
            }
        }
        unchanged
    }

    /// Upload `spans` of `bytes`, all of which are copies of guest memory. See
    /// [`Self::upload_copied`] for `cpu_sync`.
    fn upload_spans(&self, spans: &[SyncSpan], bytes: &[u8], cpu_sync: bool) {
        if !cpu_sync {
            for &(offset, start, len) in spans {
                let address = self.address + offset as u64;
                self.upload_copied(address, &bytes[start..start + len], false);
            }
            return;
        }
        if spans.len() == 1 {
            let (offset, start, len) = spans[0];
            let address = self.address + offset as u64;
            self.upload_copied(address, &bytes[start..start + len], true);
            return;
        }
        if spans.len() <= 16 {
            let mut batch = [(0, &bytes[..0]); 16];
            for (entry, &(offset, start, len)) in batch.iter_mut().zip(spans) {
                *entry = (offset, &bytes[start..start + len]);
            }
            self.upload_batch_cpu_sync(&batch[..spans.len()]);
            return;
        }
        for spans in spans.chunks(MAX_BATCHED_SPANS) {
            let mut batch = [(0, &bytes[..0]); MAX_BATCHED_SPANS];
            for (entry, &(offset, start, len)) in batch.iter_mut().zip(spans) {
                *entry = (offset, &bytes[start..start + len]);
            }
            self.upload_batch_cpu_sync(&batch[..spans.len()]);
        }
    }

    /// Zero-copy owned variant of [`Self::upload_spans`] for `cpu_sync` uploads
    /// backed by a shared `Arc<Vec<u8>>` pre-copied by [`BdaHashPool`].
    #[inline]
    fn upload_spans_owned(&self, spans: &[SyncSpan], bytes: &Arc<Vec<u8>>) {
        if self.can_swap_backing {
            let mut backing_state = self.backing_state.write();
            for _ in spans {
                backing_state.record_set();
            }
        }
        if spans.len() <= 16 {
            let mut batch = [(0_i32, 0_u32, 0_u32); 16];
            for (entry, &(offset, start, len)) in batch.iter_mut().zip(spans) {
                *entry = (offset, start as u32, len as u32);
            }
            self.renderer.set_buffer_data_batch_cpu_sync_owned(
                self.handle(),
                Arc::clone(bytes),
                &batch[..spans.len()],
            );
        } else {
            for chunk in spans.chunks(MAX_BATCHED_SPANS) {
                let mut batch = [(0_i32, 0_u32, 0_u32); MAX_BATCHED_SPANS];
                for (entry, &(offset, start, len)) in batch.iter_mut().zip(chunk) {
                    *entry = (offset, start as u32, len as u32);
                }
                self.renderer.set_buffer_data_batch_cpu_sync_owned(
                    self.handle(),
                    Arc::clone(bytes),
                    &batch[..chunk.len()],
                );
            }
        }
        if self.has_virtual_deps.load(Ordering::Acquire) {
            let slice = bytes.as_slice();
            for &(offset, start, len) in spans {
                let address = self.address + offset as u64;
                self.copy_bytes_to_dependant_virtual_buffers(address, &slice[start..start + len]);
            }
        }
    }

    #[inline]
    fn upload_batch_cpu_sync(&self, batch: &[(i32, &[u8])]) {
        if self.can_swap_backing {
            let mut backing_state = self.backing_state.write();
            for _ in batch {
                backing_state.record_set();
            }
        }
        self.renderer
            .set_buffer_data_batch_cpu_sync(self.handle(), batch);
        if self.has_virtual_deps.load(Ordering::Acquire) {
            for &(offset, bytes) in batch {
                let address = self.address + offset as u64;
                self.copy_bytes_to_dependant_virtual_buffers(address, bytes);
            }
        }
    }

    /// Upload `bytes`, a copy of the guest memory at `m_address`.
    ///
    /// With `cpu_sync`, only the guest CPU wrote them, so draws that were already recorded
    /// may see them as well. Those ahead of what an engine wrote must not.
    fn upload_copied(&self, m_address: u64, bytes: &[u8], cpu_sync: bool) {
        if self.can_swap_backing {
            self.backing_state.write().record_set();
        }
        let offset = (m_address - self.address) as i32;
        if cpu_sync {
            self.renderer
                .set_buffer_data_cpu_sync(self.handle(), offset, bytes);
        } else if self.is_pure_ubo_only() {
            self.renderer
                .set_buffer_data_ubo_inline(self.handle(), offset, bytes);
        } else {
            self.renderer.set_buffer_data(self.handle(), offset, bytes);
        }
        if self.has_virtual_deps.load(Ordering::Acquire) {
            self.copy_bytes_to_dependant_virtual_buffers(m_address, bytes);
        }
    }

    /// Number of guest pages this buffer overlaps.
    fn page_count(&self) -> usize {
        (((self.end_address() + PAGE_MASK) >> 12) - (self.address >> 12)) as usize
    }

    /// Returns `true` when every page in `first..=last` already has
    /// [`Self::VOLATILE_HASH_CLEARED_BIT`] set, guaranteeing its entry is
    /// absent from `volatile_page_hashes` without acquiring `vh.lock()`.
    #[inline]
    fn all_volatile_hash_cleared(&self, first: usize, last: usize) -> bool {
        if self.use_granular {
            self.volatile_page_verified_cpu_gen
                .get()
                .is_some_and(|pages| {
                    last < pages.len()
                        && pages[first..=last].iter().all(|p| {
                            (p.load(Ordering::Acquire) & Self::VOLATILE_HASH_CLEARED_BIT) != 0
                        })
                })
        } else {
            first == 0
                && last == 0
                && self.page_count() == 1
                && (self.non_granular_verified_cpu_gen.load(Ordering::Acquire)
                    & Self::VOLATILE_HASH_CLEARED_BIT)
                    != 0
        }
    }

    /// Clear cached volatile page hashes overlapping `[address, address + size)`.
    fn invalidate_volatile_hashes_range(&self, address: u64, size: u64) {
        self.invalidate_volatile_hashes_range_inner(address, size, false);
    }

    /// Implementation of [`Self::invalidate_volatile_hashes_range`]. When
    /// `mark_cleared` is `true`, sets [`Self::VOLATILE_HASH_CLEARED_BIT`] on
    /// covered verified-gen slots while holding `volatile_page_hashes.lock()`
    /// so repeated inline dirty writes skip the mutex cleanly while remaining
    /// race-free against [`Self::check_page`].
    fn invalidate_volatile_hashes_range_inner(&self, address: u64, size: u64, mark_cleared: bool) {
        if size == 0 {
            return;
        }
        let start = address.max(self.address);
        let end = address.saturating_add(size).min(self.end_address());
        if start >= end {
            return;
        }
        let base_page = self.address >> 12;
        let first = ((start >> 12) - base_page) as usize;
        let last = (((end - 1) >> 12) - base_page) as usize;
        self.clear_volatile_fast_hashes_range(first, last);
        if !self.has_volatile_hashes.load(Ordering::Acquire) {
            return;
        }
        if self.all_volatile_hash_cleared(first, last) {
            return;
        }
        let min_p = self.vh_min_page.load(Ordering::Acquire) as usize;
        let max_p = self.vh_max_page.load(Ordering::Acquire) as usize;
        if last < min_p || first >= max_p {
            return;
        }
        let mut vh = self.volatile_page_hashes.lock();
        vh.remove(first, last);
        self.clear_volatile_fast_hashes_range(first, last);
        if mark_cleared {
            if self.use_granular {
                if let Some(pages) = self.volatile_page_verified_cpu_gen.get() {
                    let end_p = last.min(pages.len().saturating_sub(1));
                    if first <= end_p {
                        for page in &pages[first..=end_p] {
                            page.fetch_or(Self::VOLATILE_HASH_CLEARED_BIT, Ordering::Release);
                        }
                    }
                }
            } else if first == 0 && last == 0 && self.page_count() == 1 {
                self.non_granular_verified_cpu_gen
                    .fetch_or(Self::VOLATILE_HASH_CLEARED_BIT, Ordering::Release);
            }
        }
        if vh.stored == 0 {
            self.has_volatile_hashes.store(false, Ordering::Release);
            self.vh_min_page.store(u32::MAX, Ordering::Release);
            self.vh_max_page.store(0, Ordering::Release);
        }
    }

    /// Clear all cached volatile page hashes for this buffer.
    fn clear_volatile_hashes(&self) {
        self.clear_all_volatile_fast_hashes();
        if !self.has_volatile_hashes.load(Ordering::Acquire) {
            return;
        }
        let mut vh = self.volatile_page_hashes.lock();
        vh.clear();
        self.has_volatile_hashes.store(false, Ordering::Release);
        self.vh_min_page.store(u32::MAX, Ordering::Release);
        self.vh_max_page.store(0, Ordering::Release);
    }

    /// Called when a tracked region is modified by the CPU. `load_fn` is also told whether
    /// it was only the guest CPU, see [`Self::upload_copied`].
    fn region_modified_inner(
        &self,
        m_address: u64,
        m_size: u64,
        modified_ranges: Option<&BufferModifiedRangeList>,
        load_fn: &dyn Fn(u64, u64, bool),
    ) {
        let m_address = m_address.max(self.address);
        let max_size = self.address + self.size() - m_address;
        let m_size = m_size.min(max_size);

        let cpu_sync = !self.clear_dirty(m_address, m_size);

        if let Some(ranges) = modified_ranges {
            ranges.exclude_modified_regions(m_address, m_size, &|addr, sz| {
                load_fn(addr, sz, cpu_sync);
            });
        } else {
            load_fn(m_address, m_size, cpu_sync);
        }
    }

    // -----------------------------------------------------------------------
    // Modified range tracking
    // -----------------------------------------------------------------------

    /// Ensure the modified range list is created and return a lock-free reference to it.
    fn ensure_range_list(&self) -> &Arc<BufferModifiedRangeList> {
        self.modified_ranges.get_or_init(|| {
            let address = self.address;
            let phys = self.physical_memory.clone();
            let renderer = self.renderer.clone();
            let context = self.context.clone();
            let weak = self.self_weak.clone();
            let fallback_handle = self.handle();

            let list = Arc::new(BufferModifiedRangeList::new(
                Box::new(move |addr, size, _sync_number| {
                    let handle = weak.upgrade().map_or(fallback_handle, |b| b.handle());
                    let offset = (addr - address) as i32;
                    let data = renderer.get_buffer_data_synced(handle, offset, size as i32);
                    phys.write_untracked(addr, &data);
                }),
                Box::new(move || context.sync_number()),
            ));
            self.has_modified_ranges.store(true, Ordering::Release);
            list
        })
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

        let cur_frame = self.context.frame_number();
        if self.last_gpu_write_frame.load(Ordering::Relaxed) != cur_frame {
            self.last_gpu_write_frame
                .store(cur_frame, Ordering::Relaxed);
        }

        // Zero-lock fast path for repeat GPU writes to an already-covered
        // SSBO/range within the same sync number once initial flags, backing
        // state, and sync action are settled/armed. Safe even when
        // `had_guest_wait()` is true because `is_covered_at_sync` proves
        // `[address, address + size)` is already recorded at `cur_sync`
        // (`> completed_sync`), so `write_back_retired` would find zero
        // completed spans.
        if self.backing_settled.load(Ordering::Acquire)
            && (!self.has_volatile_hashes.load(Ordering::Acquire)
                || self.last_signal_vh_gen.load(Ordering::Acquire)
                    == self.volatile_hash_gen.load(Ordering::Acquire))
            && self.has_non_ubo_gpu_write.load(Ordering::Relaxed)
            && self.has_gpu_divergence()
            && self.sync_action_registered.load(Ordering::Acquire)
        {
            if let Some(ranges) = self.modified_ranges.get() {
                let cur_sync = self.context.sync_number();
                if ranges.is_covered_at_sync(address, size, cur_sync) {
                    self.clear_volatile_verified_cpu_gen_range(address, size);
                    let cur_epoch = self.context.bda_write_epoch();
                    if self.last_signal_bda_epoch.load(Ordering::Relaxed) != cur_epoch {
                        self.last_signal_bda_epoch
                            .store(cur_epoch, Ordering::Release);
                    }
                    return;
                }
            }
        }

        self.clear_volatile_verified_cpu_gen_range(address, size);
        self.mark_non_ubo_gpu_write();
        let ranges = self.ensure_range_list();

        if self.can_swap_backing && !self.backing_settled.load(Ordering::Acquire) {
            let needs_change = self
                .backing_state
                .write()
                .should_change_backing_for_stage(stage as u8);
            if needs_change {
                self.try_register_sync_action();
            } else {
                self.backing_settled.store(true, Ordering::Release);
            }
        }

        if self.had_guest_wait() {
            // The range is about to be marked as written by work that was not even
            // submitted yet. The CPU may only now get to access what the GPU wrote to
            // it before, e.g. a frame ago, and must not wait for the new work then.
            // The pages may as well stay protected for that.
            self.write_back_retired(address, size, false);
        }
        // Only now, as the above is about what was signaled before.
        let cur_epoch = self.context.bda_write_epoch();
        if self.last_signal_bda_epoch.load(Ordering::Relaxed) != cur_epoch {
            self.last_signal_bda_epoch
                .store(cur_epoch, Ordering::Release);
        }
        let cur_sync = self.context.sync_number();
        if self.no_completed_sync_at.load(Ordering::Relaxed) >= cur_sync {
            self.no_completed_sync_at.store(0, Ordering::Release);
        }
        let cur_vh_gen = self.volatile_hash_gen.load(Ordering::Acquire);
        ranges.signal_modified_at_sync(address, size, cur_sync);
        // Check armed state AFTER `signal_modified_at_sync` so any concurrent
        // `lift_read_protection` on a retire thread either finished before
        // `signal_modified_at_sync` (advancing `lift_disarm_gen` so we queue
        // `(address, size)` into `pending_arm_spans`) or runs after and sees
        // `is_guest_stale == true` (leaving the page armed).
        let armed_gen = self.armed_disarm_gen.load(Ordering::Acquire);
        if let Some(ref granular) = self.memory_tracking_granular {
            if armed_gen != u64::MAX {
                let cur_fg = granular.fault_disarm_gen();
                let same_fg = armed_gen == cur_fg;
                if same_fg || granular.can_fold_faults_since(armed_gen) {
                    if !same_fg {
                        self.armed_contig_end.store(0, Ordering::Release);
                    }
                    let armed_end = if same_fg {
                        self.armed_contig_end.load(Ordering::Acquire)
                    } else {
                        0
                    };
                    let covered_by_armed = (armed_end != 0
                        && self.armed_contig_lift_gen.load(Ordering::Acquire)
                            == granular.lift_disarm_gen()
                        && address >= self.armed_contig_start.load(Ordering::Acquire)
                        && address.saturating_add(size) <= armed_end)
                        || granular.is_range_armed_fast(address, size);
                    if covered_by_armed {
                        if size != 0 {
                            let p_lo = (address & !PAGE_MASK).max(self.address);
                            let p_hi = (address.saturating_add(size).saturating_add(PAGE_MASK)
                                & !PAGE_MASK)
                                .min(self.end_address());
                            if p_lo < self.armed_bbox_start.load(Ordering::Acquire) {
                                self.armed_bbox_start.fetch_min(p_lo, Ordering::Release);
                            }
                            if p_hi > self.armed_bbox_end.load(Ordering::Acquire) {
                                self.armed_bbox_end.fetch_max(p_hi, Ordering::Release);
                            }
                        }
                    } else if size != 0 {
                        self.pending_arm_spans.lock().push(
                            address,
                            size,
                            self.address,
                            self.end_address(),
                        );
                        self.has_pending_arm_spans.store(true, Ordering::Release);
                    }
                } else {
                    self.invalidate_armed_state();
                }
            }
        } else if let Some(ref tracking) = self.memory_tracking {
            if armed_gen == 0 && !tracking.has_pre_action() {
                self.invalidate_armed_state();
            }
        }
        self.invalidate_volatile_hashes_range(address, size);
        self.last_signal_vh_gen.store(cur_vh_gen, Ordering::Release);

        self.try_register_sync_action();
    }

    /// Invalidate cached armed-span tracking so the next
    /// `BufferSyncAction::sync_action` performs a full re-arm walk.
    #[inline]
    fn invalidate_armed_state(&self) {
        self.armed_disarm_gen.store(u64::MAX, Ordering::Release);
        self.armed_contig_end.store(0, Ordering::Release);
        self.armed_bbox_end.store(0, Ordering::Release);
        if self.has_pending_arm_spans.load(Ordering::Acquire) {
            self.pending_arm_spans.lock().clear();
            self.has_pending_arm_spans.store(false, Ordering::Release);
        }
    }

    /// Clear modified ranges in a region whose host and guest bytes are both
    /// being replaced.
    pub fn clear_modified(&self, address: u64, size: u64) {
        // Guest memory has the new bytes right away, but the host buffer only gets them
        // in between draws.
        self.mark_non_ubo_gpu_write();
        // The replacement does not go through an upload, so cached content
        // hashes and volatile verified tags no longer describe host bytes.
        self.invalidate_volatile_hashes_range(address, size);
        self.clear_volatile_verified_cpu_gen_range(address, size);
        if !self.has_modified_ranges.load(Ordering::Acquire) {
            return;
        }
        if let Some(ranges) = self.modified_ranges.get() {
            ranges.clear(address, size);
        }
    }

    /// Check if a region has been modified by the GPU.
    pub fn is_modified(&self, address: u64, size: u64) -> bool {
        if !self.has_modified_ranges.load(Ordering::Acquire) {
            return false;
        }
        // Includes data on its way to guest memory, which must not be read there yet.
        self.modified_ranges
            .get()
            .is_some_and(|ranges| ranges.is_guest_stale(address, size))
    }

    // -----------------------------------------------------------------------
    // Sync actions
    // -----------------------------------------------------------------------

    /// Try to register a sync action if not already registered, reusing this
    /// buffer's recycled `Box<BufferSyncAction>` when available.
    #[inline]
    fn try_register_sync_action(&self) {
        if !self.sync_action_registered.load(Ordering::Acquire)
            && !self.sync_action_registered.swap(true, Ordering::AcqRel)
        {
            let action = self
                .recycled_sync_action
                .lock()
                .take()
                .unwrap_or_else(|| Box::new(BufferSyncAction::new(self.self_weak.clone())));
            self.context.register_sync_action(action);
        }
    }

    /// Return a drained `Box<BufferSyncAction>` (holding only `Weak<Buffer>`,
    /// with its cached `Arc` already taken) for reuse on the next registration.
    #[inline]
    pub(crate) fn recycle_sync_action(
        &self,
        action: Box<dyn crate::synchronization::SyncActionHandler + Send>,
    ) {
        let mut slot = self.recycled_sync_action.lock();
        if slot.is_none() {
            *slot = Some(action);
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
            .get()
            .is_some_and(|ranges| ranges.is_guest_stale(address, size));
        if stale && is_overwriting(address, size) {
            self.force_dirty_inner(address, size);
            return false;
        }
        stale
    }

    /// Register the external-flush callback on this buffer's tracking handle for
    /// `[address, address + size)` so CPU reads flush GPU-modified bytes first.
    fn register_external_flush_range(&self, address: u64, size: u64) {
        self.register_external_flush_spans(&[(address, size)]);
    }

    /// Returns this buffer's cached external-flush pre-action callback,
    /// constructing the `Arc` closure at most once per `Buffer`.
    #[inline]
    fn external_flush_action(&self) -> &Arc<dyn Fn(u64, u64) + Send + Sync> {
        self.external_flush_action.get_or_init(|| {
            let weak = self.self_weak.clone();
            Arc::new(move |addr, sz| {
                if let Some(buf) = weak.upgrade() {
                    buf.external_flush(addr, sz);
                }
            })
        })
    }

    /// [`Self::register_external_flush_range`] for each `(address, size)` of `spans`,
    /// protecting all of their pages at once.
    fn register_external_flush_spans(&self, spans: &[(u64, u64)]) {
        if let Some(ref granular) = self.memory_tracking_granular {
            // Every sync re-registers all modified ranges of the buffer, most
            // of which are still armed from earlier ones.
            granular.arm_action_spans(spans, self.external_flush_action());
        } else if let Some(ref tracking) = self.memory_tracking {
            if !tracking.has_pre_action() {
                tracking.arm_action(self.external_flush_action());
            }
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
    ///
    /// Returns whether any of the region may have been marked by [`Self::force_dirty`].
    fn clear_dirty(&self, address: u64, size: u64) -> bool {
        let end = address + size;
        let mut was_forced = self.clear_far_dirty(address, end);
        if self.dirty_start.load(Ordering::Acquire) == NO_DIRTY {
            return was_forced;
        }
        let _guard = self.dirty_lock.lock();
        let dirty_start = self.dirty_start.load(Ordering::Relaxed);
        if dirty_start != NO_DIRTY {
            let dirty_end = self.dirty_end.load(Ordering::Relaxed);

            if end > dirty_start && address < dirty_end {
                was_forced = true;
                if address <= dirty_start {
                    let new_start = if end < dirty_end { end } else { NO_DIRTY };
                    self.dirty_start.store(new_start, Ordering::Release);
                } else if end >= dirty_end {
                    self.dirty_end.store(address, Ordering::Release);
                }
            }
        }
        was_forced
    }

    /// [`Self::clear_dirty`] for `far_dirty`. That stays as it is if `[start, end)` is in
    /// the middle of it.
    fn clear_far_dirty(&self, start: u64, end: u64) -> bool {
        let mut far = self.far_dirty.lock();
        let Some((far_start, far_end)) = *far else {
            return false;
        };
        if end <= far_start || far_end <= start {
            return false;
        }
        if start <= far_start {
            *far = (end < far_end).then_some((end, far_end));
        } else if end >= far_end {
            *far = Some((far_start, start));
        }
        true
    }

    /// Force a region that an engine wrote to in between draws to be dirty. Avoids
    /// reprotection, nullifies sequence check.
    pub fn force_dirty(&self, m_address: u64, m_size: u64) {
        self.mark_non_ubo_gpu_write();
        self.force_dirty_inner(m_address, m_size);
    }

    /// [`Self::force_dirty`] for inline uniform buffer updates.
    ///
    /// Shaders have to find those through device addresses as well, so the buffer still
    /// diverges, but it stays one that is updated inline.
    pub fn force_dirty_ubo_inline(&self, m_address: u64, m_size: u64) {
        self.mark_gpu_divergent();
        self.force_dirty_inner(m_address, m_size);
    }

    /// [`Self::force_dirty`] for writes by the guest CPU.
    fn force_dirty_inner(&self, m_address: u64, m_size: u64) {
        if self.has_modified_ranges.load(Ordering::Acquire) {
            if let Some(ranges) = self.modified_ranges.get() {
                ranges.clear(m_address, m_size);
            }
        }
        self.mark_dirty_without_clear(m_address, m_size);
    }

    /// Dirty bookkeeping half of [`Self::force_dirty_inner`] without blocking
    /// on `BufferModifiedRangeList::clear` (used both after `clear` and by
    /// lock-held sub-page fault emulation where overwritten ranges were already
    /// removed non-blockingly).
    ///
    /// Acquires only leaf locks (`volatile_page_hashes`, `dirty_lock`,
    /// `far_dirty`, `MultiRegionHandle::seq`, `bda_tracked_dirty`,
    /// `BdaDirtyQueue`) — never acquires `tracking_lock` or blocks on GPU waits.
    fn mark_dirty_without_clear(&self, m_address: u64, m_size: u64) {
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
            self.invalidate_volatile_hashes_range(m_address, m_size);
            // Before the pages are dirty, as they may be uploaded as soon as they are.
            widen_span(&mut self.far_dirty.lock(), m_address, end);
            self.force_tracking_dirty(m_address, m_size);
            if self.is_bda_exposed() {
                self.bda_tracked_dirty.lock().insert_clamped(
                    m_address,
                    end,
                    self.address,
                    self.end_address(),
                );
                self.has_bda_tracked_dirty.store(true, Ordering::Release);
            }
        } else {
            // Write landed cleanly inside `dirty_start..dirty_end`: preserve
            // `cur_cpu_gen` and `VOLATILE_STREAK_MASK` while clearing fast
            // hashes and marking `VOLATILE_HASH_CLEARED_BIT` once so repeated
            // inline UBO updates skip `volatile_page_hashes.lock()` and
            // 4-64 KiB full-page re-hashing.
            self.invalidate_volatile_hashes_range_inner(m_address, m_size, true);
        }
        self.publish_force_dirty_range(m_address, end);
    }

    /// Probe whether a faulting guest access of `size` bytes at `va` can be
    /// emulated via the unprotected backing alias while this buffer's
    /// `pre_action` is armed.
    fn subpage_probe(&self, va: u64, size: u64, is_write: bool) -> SubPageDecision {
        let buf_end = self.end_address();
        let hit_start = va.max(self.address);
        let hit_end = va.saturating_add(size).min(buf_end);

        let (check_addr, check_size) = if self.use_granular {
            let page_addr = va & !PAGE_MASK;
            let c_start = page_addr.max(self.address);
            let c_end = page_addr.saturating_add(PAGE_SIZE).min(buf_end);
            (c_start, c_end.saturating_sub(c_start))
        } else {
            (self.address, self.size())
        };

        let Some(ranges) = self.modified_ranges.get() else {
            return SubPageDecision::AlreadyCompletedDisjoint;
        };

        let completed_sync = self.renderer.get_current_sync();
        match ranges.probe_subpage_state(check_addr, check_size, hit_start, hit_end, completed_sync)
        {
            SubPageRangeState::AllCompletedDisjoint => SubPageDecision::AlreadyCompletedDisjoint,
            SubPageRangeState::AllCompletedHit => SubPageDecision::AlreadyCompletedHit,
            SubPageRangeState::Disjoint => {
                if is_write {
                    SubPageDecision::AllowDisjointWrite
                } else {
                    SubPageDecision::AllowDisjointRead
                }
            }
            SubPageRangeState::HitCompletedOnDirtyPage
            | SubPageRangeState::HitEarlierSyncOnDirtyPage => {
                if is_write {
                    SubPageDecision::AllowOverwriteHit
                } else {
                    SubPageDecision::AllowCompletedReadDrain
                }
            }
            SubPageRangeState::HitNoInFlight => {
                if is_write {
                    SubPageDecision::AllowOverwriteHit
                } else {
                    SubPageDecision::MustFlush
                }
            }
            SubPageRangeState::HitInFlight => SubPageDecision::MustFlush,
        }
    }

    /// Probe whether a guest write of `size` bytes at `va` overlaps any
    /// un-armed GPU-modified ranges on this buffer.
    fn subpage_probe_unarmed_write(&self, va: u64, size: u64) -> SubPageDecision {
        if !self.has_modified_ranges.load(Ordering::Acquire) {
            return SubPageDecision::AllowDisjointWrite;
        }
        let hit_start = va.max(self.address);
        let hit_end = va.saturating_add(size).min(self.end_address());
        if hit_start >= hit_end {
            return SubPageDecision::AllowDisjointWrite;
        }
        let Some(ranges) = self.modified_ranges.get() else {
            return SubPageDecision::AllowDisjointWrite;
        };
        match ranges.probe_subpage_state(hit_start, hit_end - hit_start, hit_start, hit_end, 0) {
            SubPageRangeState::Disjoint | SubPageRangeState::AllCompletedDisjoint => {
                SubPageDecision::AllowDisjointWrite
            }
            SubPageRangeState::HitNoInFlight
            | SubPageRangeState::AllCompletedHit
            | SubPageRangeState::HitCompletedOnDirtyPage
            | SubPageRangeState::HitEarlierSyncOnDirtyPage => SubPageDecision::AllowOverwriteHit,
            SubPageRangeState::HitInFlight => SubPageDecision::MustFlush,
        }
    }

    /// Unlocked exact-range readback of GPU-modified bytes overlapping
    /// `[va, va + size)` while leaving `PROT_NONE` armed.
    ///
    /// Includes adjacent same-or-earlier-sync spans up to one page on a
    /// shared/double-buffered 4 KiB page while leaving newer sibling GPU writes
    /// untouched.
    fn subpage_drain_hit_read_unlocked(&self, va: u64, size: u64) -> bool {
        let hit_start = va.max(self.address);
        let hit_end = va.saturating_add(size).min(self.end_address());
        if hit_start >= hit_end {
            return true;
        }
        let Some(ranges) = self.modified_ranges.get() else {
            return true;
        };
        let hit_len = hit_end - hit_start;
        let current_sync = self.context.sync_number();
        let renderer = &self.renderer;
        let diag = ext_flush_diag_enabled();

        self.unread_snapshots.store(0, Ordering::Relaxed);
        self.last_guest_read_frame
            .store(self.context.frame_number(), Ordering::Relaxed);
        self.had_guest_readback.store(true, Ordering::Release);

        let (_removed, has_newer) = ranges.wait_for_and_flush_ranges_coalesced(
            hit_start,
            hit_len,
            PAGE_SIZE,
            current_sync,
            &|sync| {
                self.has_external_flushed.store(true, Ordering::Release);
                self.last_external_flush_sync
                    .fetch_max(sync, Ordering::AcqRel);
                let completed_sync = renderer.get_current_sync();
                if completed_sync != 0 && completed_sync.wrapping_sub(sync) as i64 >= 0 {
                    if diag {
                        EXT_FLUSH_HIT_COMPLETED_ON_DIRTY_PAGE.fetch_add(1, Ordering::Relaxed);
                    }
                    return;
                }
                self.had_guest_flush_wait.store(true, Ordering::Release);
                let cause = self.note_guest_stall(sync, &READBACK_SUBMIT_PACER);
                let t0 = diag.then(std::time::Instant::now);
                renderer.wait_sync(sync);
                if let Some(t0) = t0 {
                    let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    EXT_FLUSH_HIT_SHORTER_SYNC.fetch_add(1, Ordering::Relaxed);
                    EXT_FLUSH_WAIT_CNT.fetch_add(1, Ordering::Relaxed);
                    EXT_FLUSH_WAIT_NS.fetch_add(ns, Ordering::Relaxed);
                    // Kind index: guest=1, write=0, hit=1 => (1 << 2) | (0 << 1) | 1 = 5.
                    EXT_FLUSH_KIND_CNT[5].fetch_add(1, Ordering::Relaxed);
                    EXT_FLUSH_KIND_NS[5].fetch_add(ns, Ordering::Relaxed);
                    EXT_FLUSH_CAUSE_CNT[cause as usize].fetch_add(1, Ordering::Relaxed);
                    EXT_FLUSH_CAUSE_NS[cause as usize].fetch_add(ns, Ordering::Relaxed);
                }
            },
        );
        if has_newer {
            return false;
        }
        !ranges.is_guest_stale(hit_start, hit_len)
    }

    /// Non-blockingly clear `[va, va + size)` from this buffer's GPU-modified
    /// ranges before an emulated guest store lands in backing memory.
    fn subpage_try_clear_before_write(&self, va: u64, size: u64) -> bool {
        if !self.has_modified_ranges.load(Ordering::Acquire) {
            return true;
        }
        let hit_start = va.max(self.address);
        let hit_end = va.saturating_add(size).min(self.end_address());
        if hit_start >= hit_end {
            return true;
        }
        let Some(ranges) = self.modified_ranges.get() else {
            return true;
        };
        ranges.try_clear_nonblocking(hit_start, hit_end - hit_start)
    }

    /// Mark `[va, va + size)` dirty inline after an emulated guest store landed
    /// in backing memory, returning `true` to skip whole-page dirtying.
    fn subpage_mark_after_write(&self, va: u64, size: u64) -> bool {
        let hit_start = va.max(self.address);
        let hit_end = va.saturating_add(size).min(self.end_address());
        if hit_start >= hit_end {
            return true;
        }
        self.mark_dirty_without_clear(hit_start, hit_end - hit_start);
        true
    }

    /// Bump the force-dirty generations of this buffer and its binding kinds
    /// for a whole-buffer invalidation.
    fn publish_force_dirty(&self) {
        self.publish_force_dirty_range(0, u64::MAX);
    }

    /// Bump the force-dirty generations of this buffer and its binding kinds,
    /// recording `(uid, pa_start, pa_end)` in the UBO dirty ring when this
    /// buffer is bound as a UBO.
    ///
    /// Must run after the dirty state is in place: `BufferManager` samples a
    /// generation before checking that state, so it either sees the state or a
    /// generation that differs on its next check.
    fn publish_force_dirty_range(&self, pa_start: u64, pa_end: u64) {
        self.force_dirty_gen.fetch_add(1, Ordering::Release);
        GLOBAL_FORCE_DIRTY_GEN.fetch_add(1, Ordering::Release);
        let kinds = self.bound_kinds.load(Ordering::Acquire);
        if kinds == BOUND_KIND_UBO {
            record_ubo_dirty_range(self.uid, pa_start, pa_end);
            GLOBAL_FDG_UBO.fetch_add(1, Ordering::Release);
        } else if kinds == BOUND_KIND_TBO {
            GLOBAL_FDG_TBO.fetch_add(1, Ordering::Release);
        } else {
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
            if (kinds & BOUND_KIND_TBO) != 0 || kinds == 0 {
                GLOBAL_FDG_TBO.fetch_add(1, Ordering::Release);
            }
            if (kinds & BOUND_KIND_UBO) != 0 {
                record_ubo_dirty_range(self.uid, pa_start, pa_end);
                GLOBAL_FDG_UBO.fetch_add(1, Ordering::Release);
            }
        }
        if self.is_bda_exposed() {
            if let Some(queue) = self.bda_queue.get() {
                self.enqueue_bda_dirty(queue);
            }
        }
    }

    /// Force memory tracking to mark region as dirty.
    fn force_tracking_dirty(&self, m_address: u64, m_size: u64) {
        self.clear_volatile_verified_cpu_gen_range(m_address, m_size);
        self.dirty_watch_gen.fetch_add(1, Ordering::SeqCst);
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
    ///
    /// Reads through the render thread, unlike the flushes that wait for a sync
    /// first: the callers want writes that may still be queued there, and no sync
    /// covers all of those. Copies from virtual or replaced buffers are queued
    /// without a new modified range, and so are writes through device addresses.
    pub fn flush(&self, address: u64, size: u64, _sync_number: u64) {
        self.mark_non_ubo_gpu_write();
        if self.can_swap_backing {
            let mut backing_state = self.backing_state.write();
            backing_state.record_flush();
            if backing_state.should_change_backing() {
                self.backing_settled.store(false, Ordering::Release);
            }
        }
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
    ///
    /// A guest write to the GPU data itself takes less along than a read if the host
    /// buffer is out of the CPU's reach: every byte is copied by the GPU then, and the
    /// guest is about to replace them.
    pub fn external_flush(&self, address: u64, size: u64) {
        const COALESCE_MAX_BYTES: u64 = 2 * 1024 * 1024;
        const COALESCE_MAX_COPIED_WRITE_BYTES: u64 = 64 * 1024;
        let has_newer = {
            if let Some(ranges) = self.modified_ranges.get() {
                let page_mask = PAGE_MASK;
                let aligned_addr = address & !page_mask;
                let aligned_size = ((address + size + page_mask) & !page_mask) - aligned_addr;

                let current_sync = self.context.sync_number();
                let renderer = &self.renderer;
                let diag = ext_flush_diag_enabled();
                // Classified up front: flushing removes the ranges it looks at.
                let kind = if diag { ext_flush_kind(ranges) } else { 0 };
                // A write has to wait just like a read, as it faults for the page while
                // the GPU data is not in there yet.
                let guest_access = current_tracked_access().filter(|access| access.guest);
                // As above, flushing removes the ranges this depends on.
                let beside_gpu_data = is_beside_gpu_data(ranges);
                // Any genuine guest read of GPU-written bytes (either still in
                // `ranges`, or already drained by a retired early snapshot so
                // this page has no remaining ranges) resets the unread cooldown.
                if guest_access.is_some_and(|access| !access.write)
                    && (!beside_gpu_data || !ranges.has_range(aligned_addr, aligned_size))
                {
                    self.unread_snapshots.store(0, Ordering::Relaxed);
                    self.last_guest_read_frame
                        .store(self.context.frame_number(), Ordering::Relaxed);
                }
                let coalesce_bytes = if beside_gpu_data {
                    if guest_access.is_some_and(|access| !access.write) && self.is_host_readable() {
                        COALESCE_MAX_COPIED_WRITE_BYTES
                    } else {
                        0
                    }
                } else if guest_access.is_some_and(|access| access.write)
                    && !self.is_host_readable()
                {
                    COALESCE_MAX_COPIED_WRITE_BYTES
                } else {
                    COALESCE_MAX_BYTES
                };
                let buf_addr = self.address;
                let buf_size = self.size();
                let (removed_spans, has_newer) = ranges.wait_for_and_flush_ranges_coalesced(
                    aligned_addr,
                    aligned_size,
                    coalesce_bytes,
                    current_sync,
                    &|sync| {
                        self.has_external_flushed.store(true, Ordering::Release);
                        // Ahead of the wait: snapshots may retire during it.
                        self.last_external_flush_sync
                            .fetch_max(sync, Ordering::AcqRel);
                        if !beside_gpu_data && guest_access.is_some_and(|access| !access.write) {
                            // A guest read of GPU-written data always opts the
                            // buffer into early readback snapshots (even when the
                            // first read arrived after `completed_sync`) so later
                            // frames do not miss early snapshots. Shared-page
                            // reads beside the GPU data stay on the SharedPage
                            // tier so they never consume Results pacer tokens.
                            self.last_guest_read_frame
                                .store(self.context.frame_number(), Ordering::Relaxed);
                            self.had_guest_readback.store(true, Ordering::Release);
                        }
                        // If the GPU is already done with the data, there is nothing to
                        // wait for. Getting it to the guest early gains nothing for
                        // guest writes or stall adaptation then. 0 may also mean that
                        // the renderer cannot tell.
                        let completed_sync = renderer.get_current_sync();
                        if completed_sync != 0 && completed_sync.wrapping_sub(sync) as i64 >= 0 {
                            return;
                        }
                        let cause = if let Some(access) = guest_access {
                            self.had_guest_flush_wait.store(true, Ordering::Release);
                            if beside_gpu_data {
                                let waits = self
                                    .guest_shared_page_waits
                                    .fetch_add(1, Ordering::AcqRel)
                                    .saturating_add(1);
                                if waits >= SHARED_PAGE_WAIT_LIFT_THRESHOLD {
                                    self.had_guest_shared_page_wait
                                        .store(true, Ordering::Release);
                                    self.no_completed_sync_at.store(0, Ordering::Release);
                                }
                            } else if access.write {
                                self.had_guest_write_hit.store(true, Ordering::Release);
                            }
                            self.note_guest_stall(sync, &READBACK_SUBMIT_PACER)
                        } else {
                            ExtFlushCause::Host
                        };
                        let t0 = diag.then(std::time::Instant::now);
                        renderer.wait_sync(sync);
                        if let Some(t0) = t0 {
                            let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                            let n = EXT_FLUSH_WAIT_CNT.fetch_add(1, Ordering::Relaxed);
                            EXT_FLUSH_WAIT_NS.fetch_add(ns, Ordering::Relaxed);
                            EXT_FLUSH_KIND_CNT[kind].fetch_add(1, Ordering::Relaxed);
                            EXT_FLUSH_KIND_NS[kind].fetch_add(ns, Ordering::Relaxed);
                            EXT_FLUSH_CAUSE_CNT[cause as usize].fetch_add(1, Ordering::Relaxed);
                            EXT_FLUSH_CAUSE_NS[cause as usize].fetch_add(ns, Ordering::Relaxed);
                            if n < 15 {
                                eprintln!(
                                    "[diag-ext-flush] wait_sync #{n} buf={buf_addr:#x}+{buf_size} req={address:#x}+{size} sync={sync} access={:?} dt={:.2}ms",
                                    current_tracked_access(),
                                    ns as f64 / 1e6,
                                );
                            }
                            if beside_gpu_data && ns >= 10_000_000 {
                                static SP_LONG: std::sync::atomic::AtomicU32 =
                                    std::sync::atomic::AtomicU32::new(0);
                                let sp_n = SP_LONG.fetch_add(1, Ordering::Relaxed);
                                if sp_n < 10 {
                                    eprintln!(
                                        "[diag-ext-flush-sp] #{sp_n} buf={buf_addr:#x}+{buf_size} req={address:#x}+{size} sync={sync} cause={cause:?} in_flight={} dt={:.2}ms",
                                        self.in_flight_snapshots.load(Ordering::Relaxed),
                                        ns as f64 / 1e6,
                                    );
                                }
                            }
                        }
                    },
                );
                self.clear_volatile_verified_cpu_gen_range(aligned_addr, aligned_size);
                // The only page of a simple handle is the one being accessed.
                if self.use_granular {
                    let (b_lo, b_hi) = (
                        self.armed_bbox_start.load(Ordering::Acquire),
                        self.armed_bbox_end.load(Ordering::Acquire),
                    );
                    let outside_armed_bbox =
                        b_hi <= b_lo || aligned_addr < b_lo || aligned_addr >= b_hi;
                    let spurious_arm_ahead = guest_access.is_some()
                        && removed_spans.is_empty()
                        && !has_newer
                        && !ranges.has_range(aligned_addr, aligned_size)
                        && self.did_arm_ahead.load(Ordering::Acquire)
                        && (outside_armed_bbox || !self.allows_early_write_back());
                    let first_spurious_arm_ahead =
                        spurious_arm_ahead && self.did_arm_ahead.swap(false, Ordering::AcqRel);
                    if spurious_arm_ahead {
                        let cur_lvl = self.arm_ahead_level.load(Ordering::Acquire);
                        let max_lvl = (ARM_AHEAD_LEVEL_BYTES.len() - 1) as u8;
                        if cur_lvl < max_lvl {
                            let _ = self.arm_ahead_level.compare_exchange(
                                cur_lvl,
                                cur_lvl + 1,
                                Ordering::AcqRel,
                                Ordering::Relaxed,
                            );
                        }
                    }
                    let bound_lift_to_faulted_page = !self.is_gpu_write_idle()
                        && !self.is_active_guest_readback()
                        && !self.is_written_beside_gpu_data();
                    let guest_write = guest_access.is_some_and(|a| a.write);
                    let buf_end = buf_addr.saturating_add(buf_size);
                    if removed_spans.is_empty() && !has_newer {
                        // An early write-back was faster, but left the protection to
                        // the first access. Lift all clean pages immediately on
                        // guest-readback / shared-page / idle buffers (or a bounded
                        // coalesced window around the fault when other GPU ranges
                        // remain live), while bounding lifts to the faulted page
                        // (or one-time arm-ahead cleanup) on active non-readback
                        // GPU scratch arenas.
                        let (lift_addr, lift_size) = if first_spurious_arm_ahead {
                            let lo = if b_hi > b_lo && aligned_addr < b_lo {
                                aligned_addr
                                    .saturating_sub(ARM_AHEAD_MAX_BYTES / 4)
                                    .max(buf_addr)
                            } else {
                                aligned_addr
                            };
                            let hi = aligned_addr
                                .saturating_add(aligned_size)
                                .saturating_add(ARM_AHEAD_MAX_BYTES)
                                .min(buf_end);
                            (lo, hi.saturating_sub(lo))
                        } else if bound_lift_to_faulted_page {
                            (aligned_addr, aligned_size)
                        } else if ranges.has_ranges() {
                            let lo = aligned_addr.saturating_sub(64 * 1024).max(buf_addr);
                            let hi = aligned_addr
                                .saturating_add(aligned_size.max(256 * 1024))
                                .min(buf_end);
                            (lo, hi.saturating_sub(lo))
                        } else {
                            (buf_addr, buf_size)
                        };
                        if !(guest_write && lift_addr == aligned_addr && lift_size == aligned_size)
                        {
                            self.lift_read_protection(ranges, lift_addr, lift_size);
                        }
                    } else if !removed_spans.is_empty() {
                        if bound_lift_to_faulted_page {
                            // Keep non-faulted sibling pages armed on active
                            // non-readback GPU scratch arenas so the next host
                            // sync avoids NONE -> READ -> NONE mprotect ping-pong.
                            // On guest writes, `virtual_memory_event` immediately
                            // dirties and upgrades the faulted page `NONE -> RW`.
                            if !guest_write {
                                self.lift_read_protection(ranges, aligned_addr, aligned_size);
                            }
                        } else {
                            self.lift_read_protection_spans(ranges, &removed_spans);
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

    /// Note that the guest has to wait for the sync `sync_number`, and find out why.
    ///
    /// Only a missing copy tells that the [`SnapshotThrottle`] may be too strict: one that
    /// was not submitted, or is still in flight, was made after all. Those in flight for
    /// older syncs do not have what the guest is after, though.
    fn note_guest_stall(&self, sync_number: u64, pacer: &ReadbackSubmitPacer) -> ExtFlushCause {
        let copying = self.in_flight_snapshots.load(Ordering::Acquire) != 0
            && self.last_snapshotted_sync.load(Ordering::Acquire) >= sync_number;
        let completed_sync = self.renderer.get_current_sync();
        if pacer.note_stall_at(sync_number, completed_sync) {
            ExtFlushCause::HeldBack
        } else if copying {
            ExtFlushCause::TooEarly
        } else {
            self.snapshot_throttle.record_stall();
            ExtFlushCause::NotCopied
        }
    }

    /// Make pages overlapping `[address, address + size)` accessible to the CPU
    /// again, except for those with bytes that guest memory does not have yet.
    ///
    /// Only for granular tracking: the page of a simple handle is made accessible by
    /// the access that flushes it.
    fn lift_read_protection(&self, ranges: &BufferModifiedRangeList, address: u64, size: u64) {
        self.lift_read_protection_spans(ranges, &[(address, size)]);
    }

    /// Make pages overlapping all `(address, size)` entries in `spans`
    /// accessible to the CPU again under a single `tracking_lock` acquisition
    /// and batched reprotect flush, skipping any page where
    /// `ranges.is_guest_stale` holds.
    fn lift_read_protection_spans(&self, ranges: &BufferModifiedRangeList, spans: &[(u64, u64)]) {
        if spans.is_empty() {
            return;
        }
        if let Some(ref granular) = self.memory_tracking_granular {
            let mut inline = [(0u64, 0u64); 16];
            let mut heap: Vec<(u64, u64)> = Vec::new();
            let mut count = 0usize;
            for &(address, size) in spans {
                if size == 0 {
                    continue;
                }
                let start = address & !PAGE_MASK;
                let end = (address.saturating_add(size) + PAGE_MASK) & !PAGE_MASK;
                if end <= start {
                    continue;
                }
                let span = (start, end - start);
                if count < inline.len() {
                    inline[count] = span;
                    count += 1;
                } else {
                    if heap.is_empty() {
                        heap.reserve(spans.len());
                        heap.extend_from_slice(&inline);
                    }
                    heap.push(span);
                }
            }
            let aligned = if heap.is_empty() {
                &inline[..count]
            } else {
                heap.as_slice()
            };
            if !aligned.is_empty() {
                granular.clear_pre_actions_in_spans(aligned, &|addr, sz| {
                    !ranges.is_guest_stale(addr, sz)
                });
            }
        } else if let Some(ref tracking) = self.memory_tracking {
            tracking
                .clear_pre_action_if_idle(&|| !ranges.is_guest_stale(self.address, self.size()));
        }
    }

    // -----------------------------------------------------------------------
    // Early write-back
    // -----------------------------------------------------------------------

    /// Whether a guest access to this buffer ever had to wait for the GPU, no matter
    /// if it was after the data or only wrote to the page.
    fn had_guest_wait(&self) -> bool {
        self.had_guest_readback.load(Ordering::Acquire)
            || self.had_guest_flush_wait.load(Ordering::Acquire)
            || self.had_guest_write_hit.load(Ordering::Acquire)
    }

    /// What a submission that gets the GPU writes to this buffer going is made for.
    fn readback_tier(&self) -> ReadbackTier {
        if self.had_guest_readback.load(Ordering::Acquire)
            || self.had_guest_write_hit.load(Ordering::Acquire)
        {
            ReadbackTier::Results
        } else {
            ReadbackTier::SharedPage
        }
    }

    /// Whether the guest had to wait for the GPU in order to write to pages of this buffer,
    /// but never in order to read what the GPU wrote.
    ///
    /// It then keeps writing next to the GPU data, and faults for every page that is still
    /// protected. A buffer with results rather has most of them replaced unseen.
    fn is_written_beside_gpu_data(&self) -> bool {
        self.had_guest_flush_wait.load(Ordering::Acquire)
            && !self.had_guest_readback.load(Ordering::Acquire)
    }

    /// Whether GPU-written data may go to guest memory before the CPU asks for it.
    ///
    /// Only worth it if the CPU did before. The data must not lack any later writes
    /// either, see [`Self::may_have_bda_writes_since_at`], nor pending writes sitting
    /// in a dependant virtual buffer that have not been copied back yet.
    fn allows_early_write_back(&self) -> bool {
        self.had_guest_wait()
            && !self.buffer_inherited.load(Ordering::Acquire)
            && self.reference_count.load(Ordering::Acquire) != 0
            && !self.has_pending_virtual_writes()
    }

    /// [`Self::may_have_bda_writes_since_at`] the current epoch.
    #[cfg(test)]
    fn may_have_bda_writes_since(&self, bda_epoch: u64) -> bool {
        self.may_have_bda_writes_since_at(bda_epoch, self.context.bda_write_epoch())
    }

    /// The last BDA write epoch that the sync `sync_number` stands for, or the current one
    /// if that is not known.
    fn bda_epoch_of_sync(&self, sync_number: u64) -> u64 {
        self.context
            .bda_write_epoch_at_sync(sync_number)
            .unwrap_or_else(|| self.context.bda_write_epoch())
    }

    /// Whether the GPU may have written to the buffer after `since_epoch`, but no later
    /// than in `at_epoch`, without that showing up in the modified ranges.
    ///
    /// Reading the buffer back on demand gets such writes as well, but there would be
    /// no demand anymore after an early write-back that lacks them.
    fn may_have_bda_writes_since_at(&self, since_epoch: u64, at_epoch: u64) -> bool {
        // In this order: each of these is only ever replaced after those it is based on.
        let is_exposed = self.is_bda_exposed();
        let exposed_epoch = self.exposed_bda_epoch.load(Ordering::Acquire);
        // From before it was exposed again, if it is.
        let withdrawn_epoch = self.withdrawn_bda_epoch.load(Ordering::Acquire);
        at_epoch.min(withdrawn_epoch) > since_epoch
            || (is_exposed && at_epoch > since_epoch && at_epoch > exposed_epoch)
    }

    /// Whether shaders may ever have written to this buffer, or one merged into it,
    /// through its address. That does not show up in the modified ranges, so guest memory
    /// may lack it.
    fn may_hold_bda_writes(&self) -> bool {
        self.had_bda_write_exposure.load(Ordering::Acquire)
            || (self.is_bda_exposed()
                && self.context.bda_write_epoch() > self.exposed_bda_epoch.load(Ordering::Acquire))
    }

    /// Whether the CPU can read the host buffer without the help of the GPU.
    fn is_host_readable(&self) -> bool {
        if self.sparse_compatible {
            return false;
        }
        if self.renderer.all_buffers_are_host_visible() {
            return true;
        }
        if self.is_backend_managed {
            return self.size() < MIN_DEVICE_BACKED_SIZE
                || self.host_backed.load(Ordering::Acquire);
        }
        let backing = self.backing_state.read();
        if backing.is_backend_managed() {
            self.size() < MIN_DEVICE_BACKED_SIZE || self.host_backed.load(Ordering::Acquire)
        } else {
            !backing.is_device_local()
        }
    }

    /// Copy what the GPU already finished writing to `[address, address + size)`
    /// to guest memory, without waiting for anything. Limited to
    /// [`MAX_EARLY_WRITE_BACK_SIZE`], however large the range is. See
    /// [`Self::write_back_current`] for `may_lift`.
    ///
    /// For the GPU thread, as nothing may write to the range on the GPU meanwhile.
    fn write_back_retired(&self, address: u64, size: u64, may_lift: bool) {
        if !self.allows_early_write_back() || !self.is_host_readable() {
            return;
        }
        let Some(ranges) = self.modified_ranges.get() else {
            return;
        };
        if ranges.min_sync_number_fast() >= self.context.sync_number() {
            return;
        }
        let completed_sync = self.renderer.get_current_sync();
        self.write_back_retired_at(address, size, may_lift, completed_sync);
    }

    /// [`Self::write_back_retired`] using a caller-hoisted `completed_sync`.
    fn write_back_retired_at(&self, address: u64, size: u64, may_lift: bool, completed_sync: u64) {
        if !self.allows_early_write_back() || !self.is_host_readable() {
            return;
        }
        // Sync numbers start at 0, but so does the number of the last completed one.
        if completed_sync == 0
            || self.no_completed_sync_at.load(Ordering::Acquire) == completed_sync
        {
            return;
        }
        let whole_buffer = address == self.address && size == self.size();
        let Some(ranges) = self.modified_ranges.get() else {
            if whole_buffer {
                self.no_completed_sync_at
                    .store(completed_sync, Ordering::Release);
            }
            return;
        };
        if completed_sync < ranges.min_sync_number_fast() {
            if whole_buffer {
                self.no_completed_sync_at
                    .store(completed_sync, Ordering::Release);
            }
            return;
        }
        if !self.is_modified(address, size) {
            if whole_buffer {
                self.no_completed_sync_at
                    .store(completed_sync, Ordering::Release);
            }
            return;
        }
        let bda_epoch = self.last_signal_bda_epoch.load(Ordering::Acquire);
        // `write_back_current` is not going to accept the data, so there is no point in
        // reading it. As in there, writes after the completed sync do not matter.
        if self.may_have_bda_writes_since_at(bda_epoch, self.bda_epoch_of_sync(completed_sync)) {
            return;
        }
        let raw_spans = ranges.completed_spans(address, size, completed_sync);
        if raw_spans.is_empty() {
            if whole_buffer {
                self.no_completed_sync_at
                    .store(completed_sync, Ordering::Release);
            }
            return;
        }
        let has_shared = self.had_guest_shared_page_wait.load(Ordering::Acquire);
        let spans = select_early_write_backs_with_shared_boundaries(raw_spans, has_shared);
        let mut all_selectable_drained = true;
        if !spans.is_empty() {
            // Ahead of the write-back: a snapshot that retires meanwhile finds nothing left.
            self.drained_sync
                .fetch_max(completed_sync, Ordering::AcqRel);
        }
        for (start, len) in spans {
            let offset = (start - self.address) as i32;
            // Read without holding any lock: there is no telling what the renderer
            // has to do for that. The range is looked up again to write it back.
            let data = self
                .renderer
                .get_buffer_data_synced(self.handle(), offset, len as i32);
            let outcome =
                self.write_back_current(start, &data, completed_sync, bda_epoch, may_lift);
            if !matches!(
                outcome,
                WriteBackOutcome::Written | WriteBackOutcome::Outdated
            ) {
                all_selectable_drained = false;
            }
        }
        if whole_buffer && all_selectable_drained {
            self.no_completed_sync_at
                .store(completed_sync, Ordering::Release);
        }
    }

    /// Have the renderer copy everything written since the last sync, and pass it on
    /// to guest memory as soon as the GPU is done with it.
    ///
    /// What counts toward [`MAX_EARLY_WRITE_BACK_SIZE`] is what was written, not the
    /// size of the buffer: results are often placed in one spanning many MiB.
    ///
    /// The CPU then finds it there, rather than waiting for the GPU upon accessing
    /// it, which still happens if it is faster than that, or if the copies turned out
    /// to be useless (see [`SnapshotThrottle`]) and no guest `syncpoint` follows. What the
    /// CPU is known to read is submitted without a copy if it is too large for one, or if
    /// that was held back.
    fn snapshot_for_readback(&self, syncpoint: bool) {
        self.snapshot_for_readback_with_pacer(syncpoint, &READBACK_SUBMIT_PACER);
    }

    /// Implementation of [`Self::snapshot_for_readback`] parameterized by `pacer`
    /// so tests can verify pacing decisions without touching the global static.
    fn snapshot_for_readback_with_pacer(&self, syncpoint: bool, pacer: &ReadbackSubmitPacer) {
        let diag = ext_flush_diag_enabled();
        if !self.allows_early_write_back() {
            if diag && self.had_guest_wait() && self.has_pending_virtual_writes() {
                RB_VIRTUAL.fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        // Cannot grow meanwhile, as only the GPU thread gets here.
        let has_readback = self.had_guest_readback.load(Ordering::Acquire);
        let has_shared = self.had_guest_shared_page_wait.load(Ordering::Acquire);
        let has_write_hit = self.had_guest_write_hit.load(Ordering::Acquire);
        let direct_tier = if has_readback || has_write_hit {
            ReadbackTier::Results
        } else {
            ReadbackTier::SharedPage
        };
        let in_flight = self.in_flight_snapshots.load(Ordering::Acquire);
        let held_back = !self.snapshot_throttle.allows(in_flight, syncpoint);
        if held_back {
            if diag {
                RB_HELD_BACK.fetch_add(1, Ordering::Relaxed);
            }
            if !has_readback && !has_shared && !has_write_hit {
                return;
            }
        }
        let sync_number = self.context.sync_number();
        // The copies have everything shaders wrote through the address up to here.
        let snap_bda_epoch = self.context.bda_write_epoch();
        let written = {
            let collected = std::cell::RefCell::new(Vec::new());
            if let Some(ranges) = self.modified_ranges.get() {
                ranges.get_ranges_at_sync(self.address, self.size(), sync_number, &|addr, sz| {
                    collected.borrow_mut().push((addr, sz));
                });
            }
            collected.into_inner()
        };
        if written.is_empty() {
            return;
        }
        let spans = if held_back {
            let boundary = if has_shared {
                select_shared_page_boundary_write_backs(&written)
            } else {
                Vec::new()
            };
            if boundary.is_empty() {
                // The guest is going to wait for this, copied or not. Without a syncpoint, it
                // would not even be submitted before that.
                self.request_direct_readback_tier(sync_number, pacer, direct_tier);
                return;
            }
            boundary
        } else {
            select_early_write_backs_with_shared_boundaries(written, has_shared)
        };
        if spans.is_empty() {
            if diag {
                RB_TOO_LARGE.fetch_add(1, Ordering::Relaxed);
            }
            if has_readback || has_shared || has_write_hit {
                self.request_direct_readback_tier(sync_number, pacer, direct_tier);
            }
            return;
        }
        let in_flight = Arc::new(InFlightSnapshot::new(
            &self.in_flight_snapshots,
            &self.snapshot_throttle,
        ));
        let mut any_queued = false;
        for (start, len) in spans {
            let weak = self.self_weak.clone();
            let in_flight = Arc::clone(&in_flight);
            let queued = self.renderer.snapshot_buffer_for_readback(
                self.handle(),
                (start - self.address) as usize,
                len as usize,
                sync_number,
                Box::new(move |data| {
                    if diag {
                        RB_RETIRED.fetch_add(1, Ordering::Relaxed);
                    }
                    if let Some(buf) = weak.upgrade() {
                        let mut outcome = if buf.has_writes_up_to(start, len, sync_number) {
                            // If that takes too long, pages without protection are skipped.
                            buf.wait_until_armed(sync_number, MAX_ARM_WAIT);
                            buf.write_back_snapshot(start, data, sync_number, snap_bda_epoch)
                        } else {
                            WriteBackOutcome::Outdated
                        };
                        // The GPU thread being faster does not make the copy a useless one.
                        // Nor does the guest: it wanted the data, just even earlier.
                        if outcome == WriteBackOutcome::Outdated
                            && (buf.drained_sync.load(Ordering::Acquire) >= sync_number
                                || buf.last_external_flush_sync.load(Ordering::Acquire)
                                    >= sync_number)
                        {
                            outcome = WriteBackOutcome::Drained;
                        }
                        in_flight.record_span_outcome(outcome);
                        if diag {
                            outcome.count();
                        }
                        Self::release_from_renderer(buf);
                    }
                    drop(in_flight);
                }),
            );
            if diag {
                let counter = if queued { &RB_QUEUED } else { &RB_REFUSED };
                counter.fetch_add(1, Ordering::Relaxed);
            }
            if queued {
                any_queued = true;
            } else {
                break;
            }
        }
        if any_queued {
            self.last_snapshotted_sync
                .fetch_max(sync_number, Ordering::AcqRel);
            pacer.note_readback_written(self.readback_tier());
        } else if held_back {
            self.request_direct_readback_tier(sync_number, pacer, direct_tier);
        }
    }

    /// Have what was recorded up to the sync `sync_number` submitted as early as a copy
    /// for the guest would be, although there is none: it is going to read the buffer
    /// itself, and waits for that long.
    fn request_direct_readback_tier(
        &self,
        sync_number: u64,
        pacer: &ReadbackSubmitPacer,
        tier: ReadbackTier,
    ) {
        // Never queued, so there is nothing to retire.
        self.renderer.snapshot_buffer_for_readback(
            self.handle(),
            0,
            0,
            sync_number,
            Box::new(|_| {}),
        );
        pacer.note_readback_written(tier);
    }

    /// Whether guest memory still lacks anything that the GPU wrote to
    /// `[address, address + size)` up to the sync `sync_number`. If not, the CPU already
    /// got it, or newer GPU work replaced it.
    fn has_writes_up_to(&self, address: u64, size: u64, sync_number: u64) -> bool {
        let Some(ranges) = self.modified_ranges.get() else {
            return false;
        };
        // Most often there is something of that very sync. Older writes in between do not
        // show up while the backing is being replaced, and are left to `external_flush`.
        let found = std::cell::Cell::new(false);
        ranges.get_ranges_at_sync(address, size, sync_number, &|_, _| found.set(true));
        found.get()
            || !ranges
                .completed_spans(address, size, sync_number)
                .is_empty()
    }

    /// Wait up to `timeout` for the pages the GPU wrote to before the sync
    /// `sync_number` to be protected. Returns whether they are.
    ///
    /// The GPU may be done with a sync before that, as it only happens once the sync
    /// was created. Not for the GPU thread, which would be waiting for itself.
    fn wait_until_armed(&self, sync_number: u64, timeout: std::time::Duration) -> bool {
        let is_armed = || self.armed_sync.load(Ordering::Acquire) > sync_number;
        if is_armed() {
            return true;
        }
        let start = std::time::Instant::now();
        while start.elapsed() < timeout {
            std::thread::yield_now();
            if is_armed() {
                return true;
            }
        }
        false
    }

    /// [`Self::write_back_current`] for a copy that just retired.
    ///
    /// Skips lifting `NONE -> READ` while a newer GPU write is already
    /// registered or armed on this buffer (`sync_action_registered` or
    /// `armed_sync > sync_number + 1`), eliminating `NONE -> READ -> NONE`
    /// TLB-shootdown ping-pong while still lifting active readback/shared-page
    /// buffers immediately once the retired sync has no newer in-flight write.
    fn write_back_snapshot(
        &self,
        address: u64,
        data: &[u8],
        sync_number: u64,
        snap_bda_epoch: u64,
    ) -> WriteBackOutcome {
        let may_lift = !self.sync_action_registered.load(Ordering::Acquire)
            && self.armed_sync.load(Ordering::Acquire) <= sync_number + 1;
        self.write_back_current(address, data, sync_number, snap_bda_epoch, may_lift)
    }

    /// Write `data`, the content of the host buffer at `address` as of `sync_number`,
    /// to guest memory wherever it is still current.
    ///
    /// The pages stay protected, so that nothing has to be reprotected for results the
    /// CPU never looks at. [`Self::external_flush`] lifts that upon the first access,
    /// without waiting. With `may_lift`, that already happens here if the next access is
    /// bound to come, see [`Self::is_written_beside_gpu_data`]. The same goes for a buffer
    /// with results that shares pages with what the guest accesses, as large merged ones
    /// do: each of those pages would fault again, for nothing.
    ///
    /// Only touches pages that the CPU could not access since the GPU data in them
    /// was protected. Any other may hold newer bytes that went unnoticed, and is
    /// left to [`Self::external_flush`]. So is everything if shaders may have written
    /// to the buffer after `snap_bda_epoch`, the last one that `data` accounts for, but
    /// before `sync_number` was sealed. The guest does not expect anything later yet.
    fn write_back_current(
        &self,
        address: u64,
        data: &[u8],
        sync_number: u64,
        snap_bda_epoch: u64,
        may_lift: bool,
    ) -> WriteBackOutcome {
        if !self.allows_early_write_back() {
            return WriteBackOutcome::Outdated;
        }
        let sealed_bda_epoch = self.bda_epoch_of_sync(sync_number);
        // The data may also be newer than the sync.
        if self.may_have_bda_writes_since_at(snap_bda_epoch, sealed_bda_epoch) {
            return WriteBackOutcome::SkippedBda;
        }
        let Some(ranges) = self.modified_ranges.get() else {
            return WriteBackOutcome::Outdated;
        };
        let end = address.saturating_add(data.len() as u64);
        let outcome = std::cell::Cell::new(WriteBackOutcome::SkippedUnarmed);
        let lifts = may_lift
            && (self.is_written_beside_gpu_data()
                || self.had_guest_shared_page_wait.load(Ordering::Acquire));
        let written_pages = std::cell::RefCell::new(Vec::new());
        self.for_each_protected_page(address, end, &|page_start, page_end| {
            let start = address.max(page_start);
            let len = end.min(page_end).saturating_sub(start);
            if ranges.write_back_completed(start, len, sync_number, &|addr, sz| {
                let offset = (addr - address) as usize;
                self.physical_memory
                    .write_untracked(addr, &data[offset..offset + sz as usize]);
            }) {
                outcome.set(WriteBackOutcome::Written);
                if lifts {
                    let page = (page_start, page_end - page_start);
                    written_pages.borrow_mut().push(page);
                }
            } else if outcome.get() == WriteBackOutcome::SkippedUnarmed {
                outcome.set(WriteBackOutcome::Outdated);
            }
        });
        // Only now, as this takes the tracking lock, and reprotects adjacent pages at once.
        // Guest writes to them are still tracked, and pages that the GPU wrote to since
        // stay protected (`lift_read_protection` checks per-page GPU ranges).
        let pages_to_lift = written_pages.into_inner();
        if !pages_to_lift.is_empty() {
            let merged = merge_spans(pages_to_lift);
            self.lift_read_protection_spans(ranges, &merged);
        }
        let result = outcome.get();
        if result == WriteBackOutcome::Written {
            self.clear_volatile_verified_cpu_gen_range(address, data.len() as u64);
        }
        if result == WriteBackOutcome::Written && self.had_guest_readback.load(Ordering::Acquire) {
            let unread = self
                .unread_snapshots
                .fetch_add(1, Ordering::Relaxed)
                .saturating_add(1);
            if unread >= READBACK_UNREAD_COOLDOWN {
                let cur_frame = self.context.frame_number();
                let last_read_frame = self.last_guest_read_frame.load(Ordering::Relaxed);
                if cur_frame.saturating_sub(last_read_frame) >= READBACK_UNREAD_COOLDOWN_FRAMES {
                    self.had_guest_readback.store(false, Ordering::Release);
                    if !self.had_guest_write_hit.load(Ordering::Acquire)
                        && self.guest_shared_page_waits.load(Ordering::Acquire) == 0
                        && !self.had_guest_shared_page_wait.load(Ordering::Acquire)
                    {
                        self.had_guest_flush_wait.store(false, Ordering::Release);
                    }
                    self.unread_snapshots.store(0, Ordering::Relaxed);
                }
            }
        }
        result
    }

    /// Call `action` with the `(start, end)` of each page overlapping
    /// `[address, end_address)` that the CPU cannot access without
    /// [`Self::external_flush`] running first, and keep it that way meanwhile.
    ///
    /// CPU accesses to the page stall until `action` returns, even with the tracking
    /// lock held, so it must neither block nor access tracked memory.
    fn for_each_protected_page(&self, address: u64, end_address: u64, action: &dyn Fn(u64, u64)) {
        let visit = |handle: &RegionHandle| {
            if handle.unmapped() {
                return;
            }
            // Asks to clear the flush action if a condition holds, which is only
            // checked if there is one, no flush is running, and under the lock that
            // is needed to take the action. This never lets it be cleared.
            handle.clear_pre_action_if_idle(&|| {
                action(handle.real_address(), handle.real_end_address());
                false
            });
        };
        if let Some(ref granular) = self.memory_tracking_granular {
            let handles = granular.handles();
            let first = handles.partition_point(|handle| handle.real_end_address() <= address);
            handles[first..]
                .iter()
                .take_while(|handle| handle.real_address() < end_address)
                .for_each(|handle| visit(handle));
        } else if let Some(ref tracking) = self.memory_tracking {
            visit(tracking);
        }
    }

    /// Drop a reference held by a callback of the renderer.
    ///
    /// If it happens to be the last one, the host buffer has to be deleted, which
    /// the renderer may not expect while it is running callbacks.
    fn release_from_renderer(buffer: Arc<Self>) {
        if let Some(buffer) = Arc::into_inner(buffer) {
            // Without a thread, the buffer is dropped here after all.
            let _ = std::thread::Builder::new()
                .name("GPU.BufferDrop".into())
                .spawn(move || drop(buffer));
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

        self.force_dirty_inner(max_address, min_end - max_address);
        true
    }

    // -----------------------------------------------------------------------
    // Unmap
    // -----------------------------------------------------------------------

    /// Called when part of the buffer's memory is unmapped.
    pub fn unmapped(&self, address: u64, size: u64) {
        self.invalidate_armed_state();
        if let Some(ranges) = self.modified_ranges.get() {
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
        if let Ok(off) = u64::try_from(dst_offset) {
            destination.clear_volatile_verified_cpu_gen_range(
                destination.address.saturating_add(off),
                self.size(),
            );
        } else {
            destination.clear_all_volatile_verified_cpu_gen();
        }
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
        self.invalidate_armed_state();
        self.clear_all_volatile_verified_cpu_gen();
        self.no_completed_sync_at.store(0, Ordering::Release);

        if let Some(from_list) = from.modified_ranges.get() {
            if from_list.has_ranges() {
                if from.sync_action_registered.load(Ordering::Acquire) {
                    self.try_register_sync_action();
                }

                let self_list = self.ensure_range_list();
                {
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
            // Whether that was an engine is inherited upon creation.
            self.force_dirty_inner(from_dirty_start, from_dirty_end - from_dirty_start);
        }
        let from_far_dirty = *from.far_dirty.lock();
        if let Some((start, end)) = from_far_dirty {
            widen_span(&mut self.far_dirty.lock(), start, end);
        }
    }

    // -----------------------------------------------------------------------
    // Backing changes
    // -----------------------------------------------------------------------

    /// Change the backing buffer type based on usage heuristics.
    pub fn change_backing(&self) {
        let host_backed = self.prefers_host_memory();
        let (access, settled) = {
            let mut backing_state = self.backing_state.write();
            let access = backing_state.switch_access(self.sparse_compatible, host_backed);
            let settled = !self.can_swap_backing || !backing_state.should_change_backing();
            (access, settled)
        };
        self.host_backed.store(host_backed, Ordering::Release);
        self.backing_settled.store(settled, Ordering::Release);
        let new_handle = self.renderer.create_buffer(self.size() as i32, access);
        let old_handle = self.handle();

        self.renderer
            .copy_buffer(old_handle, new_handle, 0, 0, self.size() as i32);

        let mut migrated = false;
        if let Some(ranges) = self.modified_ranges.get() {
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
        self.clear_all_volatile_verified_cpu_gen();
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
        if let Some(ranges) = self.modified_ranges.get() {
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
        let already_modified = dep.has_modified_region(self.address, self.size());
        self.virtual_dependencies.write().push(Arc::downgrade(&dep));
        self.has_virtual_deps.store(true, Ordering::Release);
        if already_modified {
            self.note_pending_virtual_write();
        }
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

    /// Copy a single mapped sub-range `[address, address + size)` of this
    /// physical buffer into a dependant virtual (`MultiRangeBuffer`) host
    /// buffer at `virt_off`, matching the render-pass-safe direct upload policy
    /// of [`Self::copy_to_dependant_virtual_buffer`].
    pub(crate) fn copy_subrange_to_dependant_virtual_buffer(
        &self,
        vbuf: &dyn VirtualBufferDependency,
        address: u64,
        virt_off: u64,
        size: u64,
    ) {
        if size == 0 {
            return;
        }
        let dst_handle = vbuf.handle();
        let phys_off = address - self.address;
        let host_bda = self.cached_host_bda.load(Ordering::Acquire);
        if host_bda == 0 && !self.is_modified(address, size) {
            with_sync_bytes(&self.physical_memory, address, size as usize, |bytes| {
                self.renderer
                    .set_buffer_data(dst_handle, virt_off as i32, bytes);
            });
        } else {
            self.renderer.copy_buffer(
                self.handle(),
                dst_handle,
                phys_off as i32,
                virt_off as i32,
                size as i32,
            );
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

    /// Propagates a compact batch of `(offset, len)` spans streamed into this
    /// physical buffer into any overlapping dependant virtual
    /// (`MultiRangeBuffer`) host buffers under a single dependency snapshot.
    fn copy_spans_to_dependant_virtual_buffers(&self, spans: &[(i32, usize)]) {
        if spans.is_empty() {
            return;
        }
        let deps = self.get_virtual_dependencies();
        if deps.is_empty() {
            return;
        }
        let src_handle = self.handle();
        for &(offset, len) in spans {
            if len == 0 {
                continue;
            }
            let address = self.address.saturating_add(offset as u64);
            let end = address.saturating_add(len as u64);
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
        let pending_before = self.pending_virtual_writes.load(Ordering::Acquire);
        if pending_before == 0 && !self.has_pending_virtual_writes() {
            return;
        }
        let mut deps = self.get_virtual_dependencies();
        if deps.is_empty() {
            if pending_before != 0 {
                let _ = self.pending_virtual_writes.compare_exchange(
                    pending_before,
                    0,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
            }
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
                        self.clear_volatile_verified_cpu_gen_range(o_start, o_end - o_start);
                        self.mark_non_ubo_gpu_write();
                        self.renderer
                            .copy_buffer(src_handle, dst_handle, src_off, dst_off, copy_sz);
                    }
                }
            });
        }
        if pending_before != 0 {
            let _ = self.pending_virtual_writes.compare_exchange(
                pending_before,
                0,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
    }

    /// Synchronously flush any GPU-modified portions of `[address, address + size)`
    /// back to guest physical memory (used before CPU/DMA reads).
    ///
    /// Only the requested bytes are read back: a modified range can span tens
    /// of megabytes, and waiting for all of it would stall on unrelated writes.
    pub fn flush_modified_range(&self, address: u64, size: u64) {
        self.copy_from_dependant_virtual_buffers();
        if let Some(ranges) = self.modified_ranges.get() {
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
pub(crate) mod tests {
    use super::*;
    use std::sync::Mutex;

    use ryujinx_memory::enums::MemoryPermission;
    use ryujinx_memory::tracking::{MemoryTracking, TrackableMemory};

    // -- Mock renderer ops --

    /// A copy requested by `snapshot_buffer_for_readback` that is yet to retire.
    struct PendingSnapshot {
        sync_id: u64,
        data: Vec<u8>,
        on_retire: Box<dyn FnOnce(&[u8]) + Send>,
    }

    struct MockRendererOps {
        buffers: Mutex<Vec<(BufferHandle, Vec<u8>)>>,
        next_handle: AtomicU64,
        copy_log: Mutex<Vec<(BufferHandle, BufferHandle, i32, i32, i32)>>,
        set_data_calls: AtomicU64,
        /// How many of those were only for guest CPU writes.
        cpu_sync_calls: AtomicU64,
        /// How many of those were inline updates of uniform buffers.
        ubo_inline_calls: AtomicU64,
        /// Offset and size of each span, for every batch of them.
        batches: Mutex<Vec<Vec<(i32, usize)>>>,
        /// Number of `set_buffer_data_batch_cpu_sync_owned` calls received.
        owned_batch_calls: AtomicU64,
        /// Raw `Arc::as_ptr` addresses passed to `set_buffer_data_batch_cpu_sync_owned`.
        owned_batch_ptrs: Mutex<Vec<usize>>,
        cached_host_buffers: AtomicBool,
        /// Whether all buffers are within reach of the CPU.
        all_host_visible: AtomicBool,
        /// Runs before the next upload.
        on_upload: Mutex<Option<Box<dyn FnOnce() + Send>>>,
        /// Access flags of every created buffer.
        accesses: Mutex<Vec<BufferAccess>>,
        /// Runs before each synced readback.
        on_synced_read: OnceLock<Box<dyn Fn() + Send + Sync>>,
        /// Last sync the GPU is done with.
        current_sync: AtomicU64,
        /// Number of times somebody had to wait for the GPU.
        waits: AtomicU64,
        /// The sync that was waited for last.
        last_wait: AtomicU64,
        /// Copies that are yet to retire, if they are supported.
        snapshots: Mutex<Option<Vec<PendingSnapshot>>>,
        /// Syncs that were asked for without copying anything, as the buffer is going to
        /// be read directly.
        direct_readbacks: Mutex<Vec<u64>>,
        /// Threads that buffers were deleted on.
        deleted_on: Mutex<Vec<std::thread::ThreadId>>,
    }

    impl MockRendererOps {
        fn new() -> Self {
            Self {
                buffers: Mutex::new(Vec::new()),
                next_handle: AtomicU64::new(1),
                copy_log: Mutex::new(Vec::new()),
                set_data_calls: AtomicU64::new(0),
                cpu_sync_calls: AtomicU64::new(0),
                ubo_inline_calls: AtomicU64::new(0),
                batches: Mutex::new(Vec::new()),
                owned_batch_calls: AtomicU64::new(0),
                owned_batch_ptrs: Mutex::new(Vec::new()),
                cached_host_buffers: AtomicBool::new(false),
                all_host_visible: AtomicBool::new(false),
                on_upload: Mutex::new(None),
                accesses: Mutex::new(Vec::new()),
                on_synced_read: OnceLock::new(),
                current_sync: AtomicU64::new(0),
                waits: AtomicU64::new(0),
                last_wait: AtomicU64::new(0),
                snapshots: Mutex::new(None),
                direct_readbacks: Mutex::new(Vec::new()),
                deleted_on: Mutex::new(Vec::new()),
            }
        }

        fn support_snapshots(&self) {
            *self.snapshots.lock().unwrap() = Some(Vec::new());
        }

        fn pending_snapshots(&self) -> usize {
            self.snapshots.lock().unwrap().as_ref().map_or(0, Vec::len)
        }

        /// Have the GPU finish all work up to `sync`, like a backend that runs the
        /// callbacks on whatever thread notices first.
        fn retire(&self, sync: u64) {
            self.current_sync.fetch_max(sync, Ordering::Relaxed);
            let retired: Vec<_> = match *self.snapshots.lock().unwrap() {
                Some(ref mut pending) => {
                    let (retired, rest) = pending
                        .drain(..)
                        .partition(|snapshot| snapshot.sync_id <= sync);
                    *pending = rest;
                    retired
                }
                None => Vec::new(),
            };
            for snapshot in retired {
                (snapshot.on_retire)(&snapshot.data);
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
            self.deleted_on
                .lock()
                .unwrap()
                .push(std::thread::current().id());
            self.buffers.lock().unwrap().retain(|(h, _)| *h != buffer);
        }

        fn set_buffer_data(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
            let hook = self.on_upload.lock().unwrap().take();
            if let Some(hook) = hook {
                hook();
            }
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

        fn set_buffer_data_cpu_sync(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
            self.cpu_sync_calls.fetch_add(1, Ordering::Relaxed);
            self.set_buffer_data(buffer, offset, data);
        }

        fn set_buffer_data_batch_cpu_sync(&self, buffer: BufferHandle, spans: &[(i32, &[u8])]) {
            let batch = spans
                .iter()
                .map(|&(offset, data)| (offset, data.len()))
                .collect();
            self.batches.lock().unwrap().push(batch);
            for &(offset, data) in spans {
                self.set_buffer_data_cpu_sync(buffer, offset, data);
            }
        }

        fn set_buffer_data_batch_cpu_sync_owned(
            &self,
            buffer: BufferHandle,
            bytes: Arc<Vec<u8>>,
            spans: &[(i32, u32, u32)],
        ) {
            self.owned_batch_calls.fetch_add(1, Ordering::Relaxed);
            self.owned_batch_ptrs
                .lock()
                .unwrap()
                .push(Arc::as_ptr(&bytes) as usize);
            let slice = bytes.as_slice();
            let refs: Vec<(i32, &[u8])> = spans
                .iter()
                .map(|&(dst_off, src_off, len)| {
                    let start = src_off as usize;
                    (dst_off, &slice[start..start + len as usize])
                })
                .collect();
            self.set_buffer_data_batch_cpu_sync(buffer, &refs);
        }

        fn set_buffer_data_ubo_inline(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
            self.ubo_inline_calls.fetch_add(1, Ordering::Relaxed);
            self.set_buffer_data(buffer, offset, data);
        }

        fn host_buffers_are_cached(&self) -> bool {
            self.cached_host_buffers.load(Ordering::Relaxed)
        }

        fn all_buffers_are_host_visible(&self) -> bool {
            self.all_host_visible.load(Ordering::Relaxed)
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

        fn wait_sync(&self, sync_number: u64) {
            self.waits.fetch_add(1, Ordering::Relaxed);
            self.last_wait.store(sync_number, Ordering::Relaxed);
        }

        fn get_current_sync(&self) -> u64 {
            self.current_sync.load(Ordering::Relaxed)
        }

        fn snapshot_buffer_for_readback(
            &self,
            buffer: BufferHandle,
            offset: usize,
            size: usize,
            sync_id: u64,
            on_retire: Box<dyn FnOnce(&[u8]) + Send>,
        ) -> bool {
            if size == 0 {
                self.direct_readbacks.lock().unwrap().push(sync_id);
                return false;
            }
            let data = self.get_buffer_data(buffer, offset as i32, size as i32);
            let mut snapshots = self.snapshots.lock().unwrap();
            let Some(ref mut pending) = *snapshots else {
                return false;
            };
            pending.push(PendingSnapshot {
                sync_id,
                data,
                on_retire,
            });
            true
        }

        fn create_sync(&self, _id: u64, _strict: bool) {}
        fn background_context_action(&self, action: Box<dyn FnOnce() + Send>) {
            action();
        }
    }

    // -- Mock context ops --

    struct MockContextOps {
        sync_number: AtomicU64,
        sequence_number: AtomicI32,
        guest_cpu_write_gen: AtomicU64,
        sync_actions: Mutex<Vec<Box<dyn crate::synchronization::SyncActionHandler + Send>>>,
        recreated_count: AtomicU64,
        bda_write_epoch: AtomicU64,
        /// `(sync number, BDA write epoch)` of every sync, if they are recorded.
        sealed_bda_epochs: Mutex<Option<Vec<(u64, u64)>>>,
        frame_number: AtomicU64,
        backend_managed: AtomicBool,
    }

    impl MockContextOps {
        fn new() -> Self {
            Self {
                sync_number: AtomicU64::new(0),
                sequence_number: AtomicI32::new(0),
                guest_cpu_write_gen: AtomicU64::new(0),
                sync_actions: Mutex::new(Vec::new()),
                recreated_count: AtomicU64::new(0),
                bda_write_epoch: AtomicU64::new(0),
                sealed_bda_epochs: Mutex::new(None),
                frame_number: AtomicU64::new(0),
                backend_managed: AtomicBool::new(false),
            }
        }

        /// Create the pending host sync, like `GpuContext` does.
        fn run_sync_actions(&self) {
            self.run_sync_actions_with(|_| {});
        }

        /// Same, with `create_sync` standing in for the renderer creating it.
        fn run_sync_actions_with(&self, create_sync: impl FnOnce(u64)) {
            self.run_sync_actions_as(true, create_sync);
        }

        /// Same, for a sync that may not be for a guest `syncpoint`.
        fn run_sync_actions_as(&self, syncpoint: bool, create_sync: impl FnOnce(u64)) {
            let mut actions = std::mem::take(&mut *self.sync_actions.lock().unwrap());
            for action in &mut actions {
                assert!(!action.sync_pre_action(syncpoint));
            }
            create_sync(self.sync_number.load(Ordering::Relaxed));
            let sync_number = self.sync_number.fetch_add(1, Ordering::Relaxed);
            if let Some(ref mut sealed) = *self.sealed_bda_epochs.lock().unwrap() {
                sealed.push((sync_number, self.bda_write_epoch()));
            }
            let mut buffers = Vec::new();
            for mut action in actions {
                match action.take_buffer_for_batch() {
                    Some(buf) => {
                        buf.recycle_sync_action(action);
                        buffers.push(buf);
                    }
                    None => assert!(action.sync_action(syncpoint)),
                }
            }
            if !buffers.is_empty() {
                Buffer::run_sync_actions_batched(&buffers);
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

        fn guest_cpu_write_gen(&self) -> u64 {
            self.guest_cpu_write_gen.load(Ordering::Acquire)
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

        fn bda_write_epoch_at_sync(&self, sync_number: u64) -> Option<u64> {
            let sealed = self.sealed_bda_epochs.lock().unwrap();
            let mut epochs = sealed.iter().flatten();
            epochs
                .find(|(number, _)| *number == sync_number)
                .map(|(_, epoch)| *epoch)
        }

        fn frame_number(&self) -> u64 {
            self.frame_number.load(Ordering::Relaxed)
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

    type ReprotectHook = Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>>;

    /// Counts how often the pages of the guest are reprotected, and runs the hook before
    /// the next time any are.
    struct CountingTrackable(Arc<AtomicU64>, ReprotectHook);

    impl TrackableMemory for CountingTrackable {
        fn is_range_mapped(&self, _va: u64, _size: u64) -> bool {
            true
        }
        fn tracking_reprotect(&self, _va: u64, _size: u64, _perm: MemoryPermission, guest: bool) {
            self.0.fetch_add(u64::from(guest), Ordering::Relaxed);
            let hook = self.1.lock().unwrap().take();
            if let Some(hook) = hook {
                hook();
            }
        }
    }

    struct MockCpuMemory {
        /// Words, so that they can be read in place.
        data: Vec<AtomicU64>,
        tracking: MemoryTracking,
        /// Number of times pages of the guest were reprotected.
        reprotects: Arc<AtomicU64>,
        /// Whether signalled accesses are guest page faults.
        guest_faults: Arc<AtomicBool>,
        /// Number of `get_span` calls.
        spans_read: Arc<AtomicU64>,
        /// Number of bytes copied by `read`.
        bytes_read: Arc<AtomicU64>,
        /// Whether `data` is offered as a linear backing.
        has_backing: Arc<AtomicBool>,
        /// Runs before the next protection update.
        on_reprotect: ReprotectHook,
    }

    impl MockCpuMemory {
        fn new(size: usize) -> Self {
            let reprotects = Arc::new(AtomicU64::new(0));
            let on_reprotect = ReprotectHook::default();
            let trackable = CountingTrackable(Arc::clone(&reprotects), Arc::clone(&on_reprotect));
            Self {
                data: (0..size.div_ceil(8)).map(|_| AtomicU64::new(0)).collect(),
                tracking: MemoryTracking::new(Box::new(trackable), 4096, false),
                reprotects,
                guest_faults: Arc::new(AtomicBool::new(false)),
                spans_read: Arc::new(AtomicU64::new(0)),
                bytes_read: Arc::new(AtomicU64::new(0)),
                has_backing: Arc::new(AtomicBool::new(false)),
                on_reprotect,
            }
        }

        fn write_data(&self, offset: u64, bytes: &[u8]) {
            for (at, &byte) in (offset as usize..).zip(bytes) {
                let mut word = self.data[at / 8].load(Ordering::Relaxed).to_ne_bytes();
                word[at % 8] = byte;
                self.data[at / 8].store(u64::from_ne_bytes(word), Ordering::Relaxed);
            }
        }

        fn read_data(&self, offset: u64, mut bytes: &mut [u8]) {
            let mut offset = offset as usize;
            // Whole words first, so that benchmarks can read pages at a realistic speed.
            if offset % 8 == 0 {
                let mut words = bytes.chunks_exact_mut(8);
                for (word, from) in (&mut words).zip(&self.data[offset / 8..]) {
                    word.copy_from_slice(&from.load(Ordering::Relaxed).to_ne_bytes());
                    offset += 8;
                }
                bytes = words.into_remainder();
            }
            for (at, byte) in (offset..).zip(bytes) {
                *byte = self.data[at / 8].load(Ordering::Relaxed).to_ne_bytes()[at % 8];
            }
        }
    }

    /// Guest memory that can be read in place, and what happens to it.
    pub struct CountedMemory {
        pub(crate) phys: Arc<PhysicalMemory>,
        /// Number of bytes copied out of it, other than in place.
        pub(crate) bytes_read: Arc<AtomicU64>,
        /// Whether it can be read in place.
        pub(crate) has_backing: Arc<AtomicBool>,
    }

    impl CountedMemory {
        pub(crate) fn new(size: usize) -> Self {
            let memory = MockCpuMemory::new(size);
            let bytes_read = Arc::clone(&memory.bytes_read);
            let has_backing = Arc::clone(&memory.has_backing);
            has_backing.store(true, Ordering::Relaxed);
            Self {
                phys: Arc::new(PhysicalMemory::new(Box::new(memory))),
                bytes_read,
                has_backing,
            }
        }
    }

    impl super::super::physical_memory::CpuMemoryBackend for MockCpuMemory {
        fn read(&self, va: u64, data: &mut [u8]) {
            self.bytes_read
                .fetch_add(data.len() as u64, Ordering::Relaxed);
            self.read_data(va, data);
        }
        fn write(&self, va: u64, data: &[u8]) {
            self.write_data(va, data);
        }
        fn write_untracked(&self, va: u64, data: &[u8]) {
            self.write(va, data);
        }
        fn get_span(&self, va: u64, size: usize, _tracked: bool) -> Vec<u8> {
            self.spans_read.fetch_add(1, Ordering::Relaxed);
            let mut data = vec![0; size];
            self.read_data(va, &mut data);
            data
        }
        fn backing_host_info(&self) -> Option<(usize, usize)> {
            self.has_backing
                .load(Ordering::Relaxed)
                .then(|| (self.data.as_ptr() as usize, self.data.len() * 8))
        }
        fn translate_to_backing_pa(&self, va: u64) -> Option<u64> {
            Some(va)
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
        if write {
            // A write beside GPU data reads back only its own page; the others
            // are neither read back nor exposed.
            assert_eq!(phys.get_span(0x2000, 4, false), [0; 4]);
            assert!(buf.is_modified(0x2000, 0x2000));
            assert_eq!(armed(), [false, true, true]);

            // A read takes everything that is ready along.
            fault(0x2000, false);
            assert_eq!(phys.get_span(0x2000, 0x2000, false), [0xAA; 0x2000]);
            assert!(!buf.is_modified(0x1000, 0x3000));
            assert_eq!(armed(), [false; 3]);
        } else {
            // A guest read on a host-readable buffer coalesces adjacent ready
            // pages up to 64 KiB in one pass.
            assert_eq!(phys.get_span(0x2000, 0x2000, false), [0xAA; 0x2000]);
            assert!(!buf.is_modified(0x1000, 0x3000));
            assert_eq!(armed(), [false; 3]);
        }
    }

    #[test]
    fn guest_access_beside_gpu_data_only_waits_for_what_is_on_its_page() {
        for write in [true, false] {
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

            // One page after the other is written, each before the next sync.
            let first_sync = ctx.sync_number.load(Ordering::Relaxed);
            for page in 0..3u64 {
                let offset = page * 0x1000 + 0x800;
                renderer.set_buffer_data(buf.handle(), offset as i32, &[0xA0 + page as u8; 0x100]);
                buf.signal_modified(0x1000 + offset, 0x100, BufferStage::Compute);
                ctx.sync_number.fetch_add(1, Ordering::Relaxed);
                let mut actions = std::mem::take(&mut *ctx.sync_actions.lock().unwrap());
                for action in &mut actions {
                    action.sync_action(true);
                }
            }

            guest_faults.store(true, Ordering::Relaxed);
            let fault = |address| {
                phys.cpu_memory()
                    .signal_memory_tracking(address, 1, write, false, None);
            };
            // The older page does not have to wait for the ones written since.
            // On a host-readable read, waiting on page 1 also coalesces the
            // already-older page 0 (0 extra waits on page 0) without waiting
            // for newer page 2.
            let expected = if write {
                [(1u64, 1u64, 1u64), (0, 2, 0), (2, 3, 2)]
            } else {
                [(1u64, 1u64, 1u64), (0, 1, 1), (2, 2, 2)]
            };
            for (page, waits, wait_sync_off) in expected {
                let base = 0x1000 + page * 0x1000;
                fault(base + 0x10);
                assert_eq!(renderer.waits.load(Ordering::Relaxed), waits);
                assert_eq!(
                    renderer.last_wait.load(Ordering::Relaxed),
                    first_sync + wait_sync_off
                );
                assert_eq!(
                    phys.get_span(base + 0x800, 0x100, false),
                    [0xA0 + page as u8; 0x100]
                );
                assert!(!buf.is_modified(base, 0x1000));
                // Once accessible, the page causes no more waits.
                fault(base + 0x20);
                assert_eq!(renderer.waits.load(Ordering::Relaxed), waits);

                if write {
                    // What the guest writes there and what the GPU did both survive.
                    phys.write_untracked(base + 0x10, &[page as u8 + 1; 4]);
                    // Guest writes are only looked for once per sequence number.
                    ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
                    buf.synchronize_memory(base, 0x1000);
                    let offset = (page * 0x1000) as i32;
                    let host = |at, len| renderer.get_buffer_data(buf.handle(), offset + at, len);
                    assert_eq!(host(0x10, 4), [page as u8 + 1; 4]);
                    assert_eq!(host(0x800, 0x100), [0xA0 + page as u8; 0x100]);
                }
            }
        }
    }

    /// A backend-managed buffer at `0x1000`, large enough for the backend to place
    /// it out of the CPU's reach.
    struct DeviceBackedFixture {
        buf: Arc<Buffer>,
        renderer: Arc<MockRendererOps>,
        phys: Arc<PhysicalMemory>,
        ctx: Arc<MockContextOps>,
        /// Whether accesses are made by the guest, rather than by an engine.
        guest_faults: Arc<AtomicBool>,
        /// Number of times pages of the guest were reprotected.
        reprotects: Arc<AtomicU64>,
    }

    impl DeviceBackedFixture {
        const SIZE: u64 = MIN_DEVICE_BACKED_SIZE;

        fn new(size: u64) -> Self {
            let renderer = Arc::new(MockRendererOps::new());
            let cpu_mem = MockCpuMemory::new((0x1000 + size as usize).max(0x80000));
            let guest_faults = Arc::clone(&cpu_mem.guest_faults);
            guest_faults.store(true, Ordering::Relaxed);
            let reprotects = Arc::clone(&cpu_mem.reprotects);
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
                guest_faults,
                reprotects,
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
        let check = |f: &DeviceBackedFixture| {
            let original = f.buf.handle();
            f.gpu_write(1);
            assert_eq!(f.guest_read(), 1);
            f.gpu_write(2);
            assert_eq!(f.buf.handle(), original);
            assert_eq!(f.last_access(), BufferAccess::DEFAULT);
            assert_eq!(f.ctx.buffer_generation(), 0);
            assert_eq!(f.guest_read(), 2);
        };

        for size in [
            DeviceBackedFixture::SIZE,
            512 * 1024,
            MAX_EARLY_WRITE_BACK_SIZE,
        ] {
            // The CPU caches host memory with some discrete GPUs too, but that does not
            // bring it any closer to the shaders.
            for cached in [false, true] {
                let new = || {
                    let f = DeviceBackedFixture::new(size);
                    f.renderer
                        .cached_host_buffers
                        .store(cached, Ordering::Relaxed);
                    f
                };
                let f = new();
                assert!(f.buf.expose_to_bda(&Arc::new(BdaDirtyQueue::default())));
                check(&f);

                let f = new();
                f.buf.cached_host_bda.store(0x1_0000, Ordering::Release);
                check(&f);
                assert_eq!(f.buf.cached_host_bda_raw(), 0x1_0000, "still valid");

                // Same if the guest only writes to its pages.
                let f = new();
                f.gpu_write(1);
                f.guest_write(0x1010, &[9; 4]);
                let would_move = f.buf.should_move_to_host();
                assert_eq!(would_move, f.buf.prefers_host_memory());
                assert!(would_move || size > DeviceBackedFixture::SIZE);
                assert!(f.buf.expose_to_bda(&Arc::new(BdaDirtyQueue::default())));
                assert!(!f.buf.should_move_to_host());
            }
        }

        // Small buffers are in host memory from the start.
        check(&DeviceBackedFixture::new(
            DeviceBackedFixture::SIZE - 0x1000,
        ));
    }

    #[test]
    fn unified_memory_never_moves_a_buffer() {
        let f = DeviceBackedFixture::new(DeviceBackedFixture::SIZE);
        f.ctx.backend_managed.store(false, Ordering::Relaxed);
        let unified = Buffer::new(
            f.renderer.clone(),
            f.phys.clone(),
            f.ctx,
            0x1000,
            DeviceBackedFixture::SIZE,
            BufferStage::None,
            false,
            &[],
        );
        unified.had_guest_readback.store(true, Ordering::Release);
        assert!(unified.prefers_host_memory());
        assert!(!unified.should_move_to_host());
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

    /// Every [`ReadbackTier`], with its limits.
    const TIERS: [(ReadbackTier, SubmitLimits); 2] = [
        (ReadbackTier::Results, ReadbackSubmitPacer::RESULTS),
        (ReadbackTier::SharedPage, ReadbackSubmitPacer::SHARED_PAGE),
    ];

    #[test]
    fn readback_submits_are_paced_but_never_dropped() {
        assert_eq!(ReadbackSubmitPacer::RESULTS.refill_ns, 250_000);
        assert_eq!(ReadbackSubmitPacer::RESULTS.burst, 16);
        assert_eq!(ReadbackSubmitPacer::SHARED_PAGE.refill_ns, 750_000);
        for (tier, limits) in TIERS {
            let refill = limits.refill_ns;
            let start = 10 * refill;

            let pacer = ReadbackSubmitPacer::new();
            assert!(!pacer.should_submit(0, || unreachable!("nothing was written")));
            for _ in 0..limits.burst {
                pacer.note_readback_written(tier);
                assert!(pacer.should_submit(0, || start));
                // However many are left, there is nothing new to submit.
                assert!(!pacer.should_submit(0, || unreachable!("nothing was written since")));
            }

            // Too soon: the next sync after a refill makes up for it.
            pacer.note_readback_written(tier);
            pacer.note_readback_written(tier);
            assert!(!pacer.should_submit(0, || start + refill - 1));
            assert!(!pacer.should_submit(0, || start + refill - 1));
            assert!(pacer.should_submit(0, || start + refill));
            assert!(!pacer.should_submit(0, || unreachable!("both were submitted")));
        }
    }

    #[test]
    fn shared_page_traffic_does_not_use_up_the_tokens_of_results() {
        const NOW: u64 = 100_000_000;
        let submits = |pacer: &ReadbackSubmitPacer, tier, writes: u64| {
            (0..writes)
                .filter(|&sync| {
                    pacer.note_readback_written(tier);
                    pacer.should_submit(sync, || NOW)
                })
                .count() as u64
        };
        for [(first, first_limits), (second, second_limits)] in [TIERS, [TIERS[1], TIERS[0]]] {
            let pacer = ReadbackSubmitPacer::new();
            assert_eq!(submits(&pacer, first, 100), first_limits.burst);
            assert_eq!(submits(&pacer, second, 100), second_limits.burst);
            assert_eq!(submits(&pacer, first, 100), 0, "all used up");
        }

        // Which one it is depends on what the guest does with the buffer:
        // direct reads/writes of GPU data use `Results`, while writes beside
        // GPU-written bytes on the same page stay on `SharedPage`.
        let results = DeviceBackedFixture::small_read_back();
        let shared_page = DeviceBackedFixture::new(0x2000);
        shared_page.record_gpu_write(0x1000, 0x800, 1);
        shared_page.ctx.run_sync_actions();
        shared_page.guest_write(0x1810, &[9; 4]);
        assert_eq!(shared_page.waits(), 1);
        for (f, tier, tokens_used) in [
            (results, ReadbackTier::Results, (1, 0)),
            (shared_page, ReadbackTier::SharedPage, (0, 1)),
        ] {
            assert_eq!(f.buf.readback_tier(), tier);
            f.renderer.support_snapshots();
            f.record_gpu_write(0x1000, 0x800, 2);
            let pacer = ReadbackSubmitPacer::new();
            f.buf.snapshot_for_readback_with_pacer(true, &pacer);
            assert_eq!(f.renderer.pending_snapshots(), 1);
            assert!(pacer.should_submit(1, || NOW));
            let used = |tier: &SubmitTier| tier.limits.burst - tier.bucket.lock().tokens;
            assert_eq!(
                (used(&pacer.results), used(&pacer.shared_page)),
                tokens_used
            );
        }
    }

    #[test]
    fn consecutive_readbacks_are_submitted_right_away() {
        const REFILL: u64 = ReadbackSubmitPacer::SHARED_PAGE.refill_ns;
        const BURST: usize = ReadbackSubmitPacer::SHARED_PAGE.burst as usize;
        assert_eq!(BURST, 6);
        let pacer = ReadbackSubmitPacer::new();
        let submit_at = |now: u64| {
            pacer.note_readback_written(ReadbackTier::SharedPage);
            pacer.should_submit(0, || now)
        };

        // As many buffers per frame, each with its own sync.
        for frame in 1..=10 {
            let start = frame * 16_000_000;
            let submitted =
                std::array::from_fn::<_, BURST, _>(|i| submit_at(start + (i as u64) * 1000));
            assert_eq!(submitted, [true; BURST], "frame {frame}");
        }

        // More than that have to wait once the tokens are used up.
        let start = 1_000_000_000;
        let submitted: Vec<_> = (0..10).map(|i| submit_at(start + i)).collect();
        assert_eq!(submitted[..BURST], [true; BURST]);
        assert_eq!(submitted[BURST..], [false; 10 - BURST]);

        // One comes back at a time, without losing the time in between.
        assert!(!submit_at(start + REFILL - 1));
        assert!(submit_at(start + REFILL + REFILL / 2));
        assert!(!submit_at(start + 2 * REFILL - 1));
        assert!(submit_at(start + 2 * REFILL));
        assert!(!submit_at(start + 2 * REFILL));

        // There are never more than for one burst.
        let start = 2 * start;
        let submitted = (0..10).filter(|_| submit_at(start)).count();
        assert_eq!(submitted, BURST);
    }

    #[test]
    fn hundreds_of_syncs_per_frame_do_not_overflow_the_command_buffer_ring() {
        const FRAME_NS: u64 = 16_000_000;
        const SYNCS: u64 = 626;
        for (tier, limits) in TIERS {
            let pacer = ReadbackSubmitPacer::new();
            let mut submits = [0; 4];
            for (frame, submits) in (1..).zip(&mut submits) {
                for i in 0..SYNCS {
                    pacer.note_readback_written(tier);
                    let now = frame * FRAME_NS + i * FRAME_NS / SYNCS;
                    *submits += u64::from(pacer.should_submit(0, || now));
                }
            }
            // The burst only adds to the first one. Steady state is what is refilled: 32
            // per 16 ms frame for results, and ~21.3 (at most 22 in any single frame) for
            // shared pages.
            let refilled = FRAME_NS.div_ceil(limits.refill_ns);
            assert!(submits[0] <= refilled + limits.burst, "{submits:?}");
            assert!(submits[1..].iter().all(|&n| n <= refilled), "{submits:?}");
        }
    }

    #[test]
    fn stalls_make_room_for_larger_groups_of_readbacks() {
        const FRAME_NS: u64 = 16_000_000;
        const GROUP: u64 = ReadbackSubmitPacer::SHARED_PAGE.burst + 1;
        let pacer = ReadbackSubmitPacer::new();
        // As many buffers with a sync each per frame, then syncs without readbacks.
        let submitted = |frame: u64| -> Vec<u64> {
            let first_sync = frame * 20;
            (first_sync..first_sync + GROUP)
                .filter(|&sync| {
                    pacer.note_readback_written(ReadbackTier::SharedPage);
                    pacer.should_submit(sync, || frame * FRAME_NS)
                })
                .map(|sync| sync - first_sync)
                .collect()
        };

        let all_but_last: Vec<u64> = (0..GROUP - 1).collect();
        let all: Vec<u64> = (0..GROUP).collect();
        assert_eq!(submitted(1), all_but_last);
        // What was submitted has nothing to do with the size of a burst.
        for sync in 20..20 + GROUP - 1 {
            assert!(!pacer.note_stall(sync));
        }
        assert_eq!(submitted(2), all_but_last);
        let held_back = 40 + GROUP - 1;
        assert!(pacer.note_stall(held_back));
        // By now, waiting for it had it submitted.
        assert!(!pacer.note_stall(held_back));
        for frame in 3..10 {
            assert_eq!(submitted(frame), all, "frame {frame}");
        }
    }

    #[test]
    fn constant_stalls_do_not_overflow_the_command_buffer_ring() {
        const FRAME_NS: u64 = 16_000_000;
        const SYNCS: u64 = 626;
        for (tier, limits) in TIERS {
            let pacer = ReadbackSubmitPacer::new();
            let mut submits = [0; 6];
            for (frame, submits) in (1..).zip(&mut submits) {
                for i in 0..SYNCS {
                    let sync = frame * SYNCS + i;
                    pacer.note_readback_written(tier);
                    let now = frame * FRAME_NS + i * FRAME_NS / SYNCS;
                    *submits += u64::from(pacer.should_submit(sync, || now));
                    pacer.note_stall(sync);
                }
            }
            assert_eq!(pacer.tier(tier).bucket.lock().burst, limits.max_burst);
            // More tokens in stock do not make for more of them in the long run.
            let refilled = FRAME_NS.div_ceil(limits.refill_ns);
            assert!(submits[0] <= refilled + limits.burst, "{submits:?}");
            assert!(submits[1..].iter().all(|&n| n <= refilled), "{submits:?}");
        }
    }

    impl DeviceBackedFixture {
        /// A buffer that the guest has read back before. The GPU filled the first
        /// page with 1 in sync 0, which is in guest memory.
        fn read_back(size: u64) -> Self {
            let f = Self::new(size);
            f.gpu_write(1);
            assert_eq!(f.guest_read(), 1);
            assert!(f.buf.had_guest_readback.load(Ordering::Relaxed));
            assert_eq!(f.waits(), 1);
            f
        }

        /// Same, for one that is always in host memory.
        fn small_read_back() -> Self {
            Self::read_back(Self::SIZE - 0x1000)
        }

        /// Record filling `[address, address + size)` with `value` on the GPU, in
        /// the same order as the engines do: bindings are resolved first.
        fn record_gpu_write(&self, address: u64, size: u64, value: u8) {
            self.buf
                .signal_modified(address, size, BufferStage::Compute);
            self.renderer.set_buffer_data(
                self.buf.handle(),
                (address - 0x1000) as i32,
                &vec![value; size as usize],
            );
        }

        /// What guest memory holds, without accessing it as the guest.
        fn guest(&self, address: u64, size: usize) -> Vec<u8> {
            self.phys.get_span(address, size, false)
        }

        /// Write to memory on the guest CPU.
        fn guest_write(&self, address: u64, data: &[u8]) {
            self.phys.cpu_memory().signal_memory_tracking(
                address,
                data.len() as u64,
                true,
                false,
                None,
            );
            self.phys.cpu_memory().write(address, data);
        }

        /// Whether the CPU has to flush before accessing a page of the buffer.
        fn is_armed(&self, page: usize) -> bool {
            let tracking = self.buf.memory_tracking_granular.as_ref().unwrap();
            tracking.handles()[page].has_pre_action()
        }

        fn waits(&self) -> u64 {
            self.renderer.waits.load(Ordering::Relaxed)
        }

        fn reprotects(&self) -> u64 {
            self.reprotects.load(Ordering::Relaxed)
        }

        /// Syncs that were submitted early for the guest to read the buffer directly.
        fn direct_readbacks(&self) -> Vec<u64> {
            self.renderer.direct_readbacks.lock().unwrap().clone()
        }

        /// Check that the guest reads `value` from the first page without waiting for
        /// the GPU, and that this is what makes the page accessible.
        fn check_read_after_write_back(&self, value: u8) {
            assert!(self.is_armed(0), "left to the first access");
            let waits = self.waits();
            assert_eq!(self.guest_read(), value);
            assert_eq!(self.waits(), waits);
            assert!(!self.is_armed(0));
        }
    }

    #[test]
    fn retired_write_reaches_the_guest_before_it_is_overwritten() {
        let f = DeviceBackedFixture::small_read_back();
        // Frame N, in sync 1.
        f.record_gpu_write(0x1000, 0x1000, 2);
        f.ctx.run_sync_actions();
        assert!(f.is_armed(0));
        assert_eq!(f.guest(0x1000, 0x1000), [1; 0x1000]);

        // The GPU finishes it before frame N + 1 writes to the same place.
        f.renderer.retire(1);
        f.record_gpu_write(0x1000, 0x800, 3);
        assert_eq!(f.guest(0x1000, 0x800), [2; 0x800], "frame N, not N + 1");
        assert_eq!(f.guest(0x1800, 0x800), [1; 0x800], "still protected");
        assert!(f.buf.is_modified(0x1000, 0x800), "by frame N + 1");
        assert!(f.buf.is_modified(0x1800, 0x800), "by frame N");

        // Everything still gets there when the guest asks for it.
        f.ctx.run_sync_actions();
        assert_eq!(f.guest_read(), 3);
        assert_eq!(f.guest(0x1000, 0x800), [3; 0x800]);
        assert_eq!(f.guest(0x1800, 0x800), [2; 0x800]);
    }

    #[test]
    fn fully_drained_page_is_read_without_waiting() {
        let f = DeviceBackedFixture::small_read_back();
        f.record_gpu_write(0x1000, 0x1000, 2);
        f.ctx.run_sync_actions();
        f.renderer.retire(1);

        // A binding is enough. Until the write is part of a sync, the guest cannot
        // expect to see it, and gets the results of the last frame right away.
        f.record_gpu_write(0x1000, 0x1000, 3);
        let waits = f.waits();
        assert_eq!(f.guest(0x1000, 0x1000), [2; 0x1000]);
        f.ctx.run_sync_actions();
        assert_eq!(f.waits(), waits);

        // The new write is protected again.
        assert!(f.is_armed(0));
        assert_eq!(f.guest_read(), 3);
        assert_eq!(f.waits(), waits + 1);
    }

    #[test]
    fn write_still_in_flight_is_not_drained() {
        let f = DeviceBackedFixture::small_read_back();
        f.record_gpu_write(0x1000, 0x1000, 2);
        f.ctx.run_sync_actions();

        f.record_gpu_write(0x1000, 0x1000, 3);
        f.ctx.run_sync_actions();
        assert_eq!(f.guest(0x1000, 0x1000), [1; 0x1000]);
        assert!(f.is_armed(0));

        // The older sync says nothing about the range anymore.
        f.renderer.retire(1);
        f.record_gpu_write(0x1000, 0x1000, 4);
        assert_eq!(f.guest(0x1000, 0x1000), [1; 0x1000]);
        f.ctx.run_sync_actions();
        assert_eq!(f.guest_read(), 4);
    }

    #[test]
    fn buffer_the_guest_never_read_is_left_alone() {
        let f = DeviceBackedFixture::new(DeviceBackedFixture::SIZE - 0x1000);
        f.renderer.support_snapshots();
        // Skip sync 0, which never counts as completed.
        f.ctx.run_sync_actions();
        f.gpu_write(2);
        assert_eq!(f.renderer.pending_snapshots(), 0);
        f.renderer.retire(1);
        f.gpu_write(3);
        assert_eq!(f.guest(0x1000, 0x1000), [0; 0x1000]);
        assert!(f.is_armed(0));
    }

    #[test]
    fn sync_drains_what_retired_before_protecting_the_rest() {
        let f = DeviceBackedFixture::small_read_back();
        f.record_gpu_write(0x1000, 0x1000, 2);
        f.ctx.run_sync_actions();
        f.renderer.retire(1);

        f.record_gpu_write(0x2000, 0x1000, 3);
        assert_eq!(f.guest(0x1000, 1), [1], "not part of the binding");
        f.ctx.run_sync_actions();
        assert_eq!(f.guest(0x1000, 0x1000), [2; 0x1000]);
        assert!(!f.buf.is_modified(0x1000, 0x1000));

        assert_eq!(f.guest(0x2000, 0x1000), [0; 0x1000]);
        assert!(f.buf.is_modified(0x2000, 0x1000));

        f.check_read_after_write_back(2);
        assert!(f.is_armed(1), "still pending");
    }

    #[test]
    fn sync_action_batched_coalesces_reprotects_and_avoids_lift_rearm_ping_pong() {
        // Part A: two adjacent granular buffers armed in one host sync coalesce
        // into a single guest OS mprotect call via the shared ReprotectBatch.
        let f = DeviceBackedFixture::new(0x4000);
        let buf_b = Buffer::new(
            f.renderer.clone(),
            f.phys.clone(),
            f.ctx.clone(),
            0x5000,
            0x4000,
            BufferStage::None,
            false,
            &[],
        );
        buf_b.synchronize_memory(0x5000, 0x4000);

        f.record_gpu_write(0x3000, 0x2000, 2);
        buf_b.signal_modified(0x5000, 0x2000, BufferStage::Compute);
        let before = f.reprotects();
        f.ctx.run_sync_actions();
        assert_eq!(f.reprotects(), before + 1);
        assert!(f.is_armed(2) && f.is_armed(3));
        let tracking_b = buf_b.memory_tracking_granular.as_ref().unwrap();
        assert!(tracking_b.handles()[0].has_pre_action());
        assert!(tracking_b.handles()[1].has_pre_action());

        // Part B: actively GPU-rewritten shared-page buffer drains retired
        // bytes without lifting/re-arming pages or bumping `lift_disarm_gen`.
        let f2 = DeviceBackedFixture::new(0x4000);
        f2.gpu_write(1);
        f2.guest_write(0x1810, &[7; 4]);
        f2.buf.synchronize_memory(0x1000, 0x4000);

        f2.record_gpu_write(0x1000, 0x800, 2);
        f2.ctx.run_sync_actions();
        assert!(f2.is_armed(0));

        // Retire sync 1 while sync 2 writes page 1 on the same active buffer.
        f2.renderer.current_sync.store(1, Ordering::Relaxed);
        f2.record_gpu_write(0x2000, 0x800, 3);
        let granular = f2.buf.memory_tracking_granular.as_ref().unwrap();
        let lift_gen_before = granular.lift_disarm_gen();
        let reprotects_before = f2.reprotects();
        f2.ctx.run_sync_actions();

        assert_eq!(f2.guest(0x1000, 0x800), [2; 0x800]);
        assert!(!f2.buf.is_modified(0x1000, 0x800));
        assert_eq!(granular.lift_disarm_gen(), lift_gen_before);
        assert!(f2.is_armed(0) && f2.is_armed(1));
        assert_eq!(f2.reprotects(), reprotects_before + 1);

        // Rewriting page 0 in the next sync hits `covered_by_armed` with zero
        // additional guest reprotects.
        f2.record_gpu_write(0x1000, 0x800, 4);
        f2.ctx.run_sync_actions();
        assert_eq!(f2.reprotects(), reprotects_before + 1);
    }

    #[test]
    fn snapshot_reaches_the_guest_when_it_retires() {
        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        f.record_gpu_write(0x1000, 0x1000, 2);
        f.ctx.run_sync_actions_with(|sync| {
            assert_eq!(sync, 1);
            // The copy has to be part of what the sync stands for.
            assert_eq!(f.renderer.pending_snapshots(), 1);
        });
        assert!(f.is_armed(0));
        assert_eq!(f.guest(0x1000, 1), [1]);

        f.renderer.retire(1);
        assert_eq!(f.guest(0x1000, 0x1000), [2; 0x1000]);
        assert!(!f.buf.is_modified(0x1000, 0x1000));
        f.check_read_after_write_back(2);

        // Only what changed since is copied again.
        f.record_gpu_write(0x4000, 0x10, 3);
        f.ctx.run_sync_actions();
        let snapshots = f.renderer.snapshots.lock().unwrap();
        let sizes: Vec<_> = snapshots.iter().flatten().map(|s| s.data.len()).collect();
        assert_eq!(sizes, [0x10]);
    }

    #[test]
    fn snapshot_does_not_replace_newer_gpu_writes() {
        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        f.record_gpu_write(0x1000, 0x1000, 2);
        f.ctx.run_sync_actions();
        f.record_gpu_write(0x1400, 0x400, 3);
        f.ctx.run_sync_actions();

        f.renderer.retire(1);
        assert_eq!(f.guest(0x1000, 0x400), [2; 0x400]);
        assert_eq!(f.guest(0x1400, 0x400), [1; 0x400], "belongs to sync 2");
        assert_eq!(f.guest(0x1800, 0x800), [2; 0x800]);
        assert!(f.buf.is_modified(0x1400, 0x400));
        assert!(f.is_armed(0), "part of the page is not up to date");

        f.renderer.retire(2);
        assert_eq!(f.guest(0x1400, 0x400), [3; 0x400]);
        assert!(!f.buf.is_modified(0x1000, 0x1000));
        f.check_read_after_write_back(2);
    }

    #[test]
    fn snapshot_does_not_replace_newer_cpu_writes() {
        // The guest flushes the page, and then has it for itself.
        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        f.record_gpu_write(0x1000, 0x2000, 2);
        f.ctx.run_sync_actions();
        f.guest_write(0x1010, &[9; 4]);
        f.renderer.retire(1);
        assert_eq!(f.guest(0x100F, 6), [2, 9, 9, 9, 9, 2]);
        assert_eq!(f.guest(0x2000, 0x1000), [2; 0x1000]);
        // Guest writes are only looked for once per sequence number.
        f.ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        f.buf.synchronize_memory(0x1000, 0x1000);
        assert_eq!(
            f.renderer.get_buffer_data(f.buf.handle(), 0xF, 6),
            [2, 9, 9, 9, 9, 2]
        );

        // An engine replaces GPU data without lifting the protection.
        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        f.record_gpu_write(0x1000, 0x1000, 2);
        f.ctx.run_sync_actions();
        f.guest_faults.store(false, Ordering::Relaxed);
        assert!(f.phys.write_with_redundancy_check(0x1010, &[9; 4]));
        assert!(f.is_armed(0));
        f.renderer.retire(1);
        assert_eq!(f.guest(0x100F, 6), [2, 9, 9, 9, 9, 2]);
        f.guest_faults.store(true, Ordering::Relaxed);
        f.check_read_after_write_back(2);
        assert_eq!(f.guest(0x100F, 6), [2, 9, 9, 9, 9, 2]);
    }

    #[test]
    fn snapshot_leaves_pages_alone_that_the_cpu_can_access() {
        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        f.record_gpu_write(0x1000, 0x1000, 2);
        assert!(!f.is_armed(0));
        // The CPU may write to the page unnoticed until it is protected, which only
        // happens after the sync was created. The GPU may be done by then.
        f.phys.cpu_memory().write(0x1010, &[9; 4]);
        f.ctx.run_sync_actions_with(|sync| f.renderer.retire(sync));
        assert_eq!(f.guest(0x1010, 4), [9; 4]);
        assert_eq!(f.guest(0x1000, 4), [1; 4]);
        assert!(f.buf.is_modified(0x1000, 0x1000));
        assert!(f.is_armed(0));
        assert_eq!(f.guest_read(), 2);
    }

    #[test]
    fn snapshot_of_a_disposed_buffer_is_dropped() {
        // Disposed, but still referenced.
        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        f.record_gpu_write(0x1000, 0x1000, 2);
        f.ctx.run_sync_actions();
        f.buf.decrement_reference_count();
        f.renderer.retire(1);
        assert_eq!(f.guest(0x1000, 0x1000), [1; 0x1000]);

        // Gone altogether: pending snapshots do not keep it alive.
        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        f.record_gpu_write(0x1000, 0x1000, 2);
        f.ctx.run_sync_actions();
        let DeviceBackedFixture {
            buf,
            renderer,
            phys,
            ..
        } = f;
        let weak = Arc::downgrade(&buf);
        drop(buf);
        assert!(weak.upgrade().is_none());
        assert_eq!(renderer.pending_snapshots(), 1);
        renderer.retire(1);
        assert_eq!(renderer.pending_snapshots(), 0);
        assert_eq!(phys.get_span(0x1000, 0x1000, false), [1; 0x1000]);
    }

    #[test]
    fn renderer_callback_does_not_delete_the_buffer_itself() {
        let f = DeviceBackedFixture::small_read_back();
        let DeviceBackedFixture { buf, renderer, .. } = f;
        Buffer::release_from_renderer(Arc::clone(&buf));
        assert!(renderer.deleted_on.lock().unwrap().is_empty());

        Buffer::release_from_renderer(buf);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while renderer.deleted_on.lock().unwrap().is_empty() {
            assert!(std::time::Instant::now() < deadline, "never deleted");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let deleted_on = renderer.deleted_on.lock().unwrap();
        assert_eq!(deleted_on.len(), 1);
        assert_ne!(deleted_on[0], std::thread::current().id());
    }

    #[test]
    fn snapshot_of_a_merged_buffer_is_left_to_the_new_one() {
        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        f.record_gpu_write(0x1000, 0x1000, 2);
        f.ctx.run_sync_actions();

        let merged = Buffer::new(
            f.renderer.clone(),
            f.phys.clone(),
            f.ctx.clone(),
            0x1000,
            2 * DeviceBackedFixture::SIZE,
            BufferStage::None,
            false,
            &[&*f.buf],
        );
        merged.inherit_modified_ranges(&f.buf);
        f.renderer.retire(1);
        assert_eq!(f.guest(0x1000, 0x1000), [1; 0x1000]);
        assert!(merged.is_modified(0x1000, 0x1000));
    }

    #[test]
    fn writes_the_modified_ranges_may_miss_are_not_written_back_early() {
        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        assert!(f.buf.expose_to_bda(&Arc::new(BdaDirtyQueue::default())));
        // Being exposed is fine for as long as no shader writes that way.
        f.record_gpu_write(0x1000, 0x1000, 2);
        f.ctx.run_sync_actions();
        assert_eq!(f.renderer.pending_snapshots(), 1);

        // The copy may lack what the shader wrote.
        f.ctx.bda_write_epoch.store(1, Ordering::Release);
        f.renderer.retire(1);
        assert_eq!(f.guest(0x1000, 0x1000), [1; 0x1000]);
        assert!(f.is_armed(0));

        // Copies made after that are not affected.
        f.record_gpu_write(0x1000, 0x1000, 3);
        f.ctx.run_sync_actions();
        assert_eq!(f.renderer.pending_snapshots(), 1);
        f.renderer.retire(2);
        assert_eq!(f.guest(0x1000, 0x1000), [3; 0x1000]);
        f.check_read_after_write_back(3);
    }

    #[test]
    fn untracked_writes_after_a_sync_do_not_discard_its_snapshot() {
        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        *f.ctx.sealed_bda_epochs.lock().unwrap() = Some(Vec::new());
        assert!(f.buf.expose_to_bda(&Arc::new(BdaDirtyQueue::default())));
        f.ctx.bda_write_epoch.store(5, Ordering::Release);
        f.record_gpu_write(0x1000, 0x1000, 2);
        f.ctx.run_sync_actions();

        // Shaders of later frames.
        f.ctx.bda_write_epoch.store(8, Ordering::Release);
        f.renderer.retire(1);
        assert_eq!(f.guest(0x1000, 0x1000), [2; 0x1000]);
        f.check_read_after_write_back(2);

        // Those that the sync does stand for still matter.
        f.record_gpu_write(0x1000, 0x1000, 3);
        f.ctx.run_sync_actions_with(|_| {
            assert_eq!(f.renderer.pending_snapshots(), 1);
            f.ctx.bda_write_epoch.store(9, Ordering::Release);
        });
        f.renderer.retire(2);
        assert_eq!(f.guest(0x1000, 0x1000), [2; 0x1000]);
        assert!(f.is_armed(0));
    }

    #[test]
    fn retired_write_is_not_drained_after_an_untracked_one() {
        // Without snapshots, so that only the GPU thread can write it back.
        let f = DeviceBackedFixture::small_read_back();
        assert!(f.buf.expose_to_bda(&Arc::new(BdaDirtyQueue::default())));
        f.ctx.bda_write_epoch.store(5, Ordering::Release);
        f.record_gpu_write(0x1000, 0x1000, 2);
        f.ctx.run_sync_actions();
        f.renderer.retire(1);
        f.record_gpu_write(0x1000, 0x1000, 3);
        assert_eq!(f.guest(0x1000, 0x1000), [2; 0x1000], "none since");
        f.ctx.run_sync_actions();

        f.ctx.bda_write_epoch.store(6, Ordering::Release);
        f.renderer.retire(2);
        f.record_gpu_write(0x1000, 0x1000, 4);
        assert_eq!(f.guest(0x1000, 0x1000), [2; 0x1000]);
        f.ctx.run_sync_actions();
        assert_eq!(f.guest_read(), 4);
    }

    #[test]
    fn guest_writes_ask_for_early_write_backs_and_move_small_buffers_to_host_memory() {
        const SIZES: [u64; 3] = [
            0x2000,
            DeviceBackedFixture::SIZE,
            MAX_EARLY_WRITE_BACK_SIZE + 0x1000,
        ];
        // Whether they hit the GPU data, or only its page.
        for (size, address) in SIZES.into_iter().flat_map(|s| [(s, 0x1010), (s, 0x1810)]) {
            let f = DeviceBackedFixture::new(size);
            f.renderer.support_snapshots();
            let original = f.buf.handle();
            f.record_gpu_write(0x1000, 0x800, 1);
            f.ctx.run_sync_actions();
            assert_eq!(f.renderer.pending_snapshots(), 0, "no need known yet");
            assert!(!f.buf.allows_early_write_back());
            f.guest_write(address, &[9; 4]);
            assert_eq!(f.waits(), 1);
            assert!(f.buf.has_external_flushed.load(Ordering::Acquire));
            assert!(f.buf.had_guest_flush_wait.load(Ordering::Acquire));
            assert!(!f.buf.had_guest_readback.load(Ordering::Acquire));
            assert!(f.buf.allows_early_write_back());

            // Only if the backend may have placed it elsewhere, and if there is little
            // that the GPU could have to write there for nothing.
            let moves = size == DeviceBackedFixture::SIZE;
            assert_eq!(f.buf.should_move_to_host(), moves, "{size:#x}");

            // The next one finds the page up to date.
            f.record_gpu_write(0x1000, 0x800, 2);
            f.ctx.run_sync_actions();
            assert_eq!(f.renderer.pending_snapshots(), 1);
            f.renderer.retire(1);
            assert_eq!(f.guest(0x1000, 0x800), [2; 0x800]);
            f.guest_write(address, &[7; 4]);
            assert_eq!(f.waits(), 1);
            assert_eq!(f.guest(address, 4), [7; 4]);

            // It moves at most once.
            assert!(!f.buf.should_move_to_host());
            let moved = f.buf.handle();
            assert_eq!(moved != original, moves);
            f.record_gpu_write(0x1000, 0x800, 3);
            f.ctx.run_sync_actions();
            assert_eq!(f.buf.handle(), moved);
            assert_eq!(f.ctx.buffer_generation(), u64::from(moves));

            // The same goes for whatever replaces it, going by the size of that.
            let merged = Buffer::new(
                f.renderer.clone(),
                f.phys.clone(),
                f.ctx.clone(),
                0x1000,
                size + 0x1000,
                BufferStage::None,
                false,
                &[&*f.buf],
            );
            assert!(merged.allows_early_write_back());
            let small = size <= MAX_EARLY_WRITE_BACK_SIZE;
            assert_eq!(merged.host_backed.load(Ordering::Acquire), small);
            assert_eq!(f.last_access() == BufferAccess::HOST_MEMORY, small);
            assert!(!merged.should_move_to_host());

            // Nothing is gained for a sparse one, which the CPU does not read directly.
            let sparse = Buffer::new(
                f.renderer.clone(),
                f.phys.clone(),
                f.ctx.clone(),
                0x1000,
                size + 0x1000,
                BufferStage::None,
                true,
                &[&*f.buf],
            );
            assert!(!sparse.host_backed.load(Ordering::Acquire));
            assert_eq!(f.last_access(), BufferAccess::SPARSE_COMPATIBLE);
            assert!(!sparse.should_move_to_host());
        }

        // They benefit just as much if the guest reads as well.
        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        for (sync, address) in [(1, 0x1010), (2, 0x1810)] {
            f.record_gpu_write(0x1000, 0x800, 2);
            f.ctx.run_sync_actions();
            f.renderer.retire(sync);
            let waits = f.waits();
            f.guest_write(address, &[7; 4]);
            assert_eq!(f.waits(), waits);
            assert_eq!(f.guest(0x1000, 0x10), [2; 0x10]);
            assert_eq!(f.guest(address, 4), [7; 4]);
        }
    }

    #[test]
    fn guest_writes_only_ask_for_early_write_backs_if_they_wait() {
        let large = MAX_EARLY_WRITE_BACK_SIZE + 0x1000;
        for (size, retired) in [0x2000, MAX_EARLY_WRITE_BACK_SIZE, large]
            .into_iter()
            .flat_map(|size| [(size, false), (size, true)])
        {
            let f = DeviceBackedFixture::new(size);
            // Skip sync 0, which never counts as completed.
            f.ctx.run_sync_actions();
            f.gpu_write(1);
            f.renderer.retire(u64::from(retired));
            f.guest_write(0x1010, &[9; 4]);
            assert_eq!(f.waits(), u64::from(!retired));
            assert_eq!(f.guest(0x1000, 1), [1]);
            assert!(f.buf.has_external_flushed.load(Ordering::Acquire));
            let had_guest_flush_wait = f.buf.had_guest_flush_wait.load(Ordering::Acquire);
            assert_eq!(had_guest_flush_wait, !retired, "{size:#x} {retired}");
            // Only reads make a buffer of any size move to host memory.
            assert!(!f.buf.had_guest_readback.load(Ordering::Acquire));
            let moves = !retired && size == MAX_EARLY_WRITE_BACK_SIZE;
            assert_eq!(f.buf.should_move_to_host(), moves);
        }

        // The next one does not have to wait then, whether it hits the GPU data or not.
        let f = DeviceBackedFixture::new(0x2000);
        f.gpu_write(1);
        f.guest_write(0x1010, &[9; 4]);
        f.renderer.support_snapshots();
        for (sync, address) in [(1, 0x1010), (2, 0x1810)] {
            f.record_gpu_write(0x1000, 0x800, 2);
            f.ctx.run_sync_actions();
            f.renderer.retire(sync);
            let waits = f.waits();
            f.guest_write(address, &[7; 4]);
            assert_eq!(f.waits(), waits);
            assert_eq!(f.guest(0x1000, 0x10), [2; 0x10]);
            assert_eq!(f.guest(address, 4), [7; 4]);
        }
    }

    #[test]
    fn guest_read_of_retired_sync_opts_into_early_readback() {
        let f = DeviceBackedFixture::new(DeviceBackedFixture::SIZE - 0x1000);
        f.renderer.support_snapshots();
        let had_guest_readback = || f.buf.had_guest_readback.load(Ordering::Acquire);
        let had_guest_flush_wait = || f.buf.had_guest_flush_wait.load(Ordering::Acquire);
        // Skip sync 0, which never counts as completed.
        f.ctx.run_sync_actions();

        f.gpu_write(2);
        f.renderer.retire(1);
        assert_eq!(f.guest_read(), 2);
        assert!(
            had_guest_readback(),
            "guest read of retired sync must eagerly opt into early readbacks"
        );
        assert!(
            !had_guest_flush_wait(),
            "completed sync must not count as a flush wait"
        );
        assert!(f.buf.allows_early_write_back());

        // Subsequent GPU write is snapshotted immediately without another stall.
        f.gpu_write(3);
        assert_eq!(f.renderer.pending_snapshots(), 1);
        f.renderer.retire(2);
        f.check_read_after_write_back(3);
    }

    #[test]
    fn newest_of_many_snapshots_in_flight_reaches_the_guest() {
        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        let in_flight = || f.buf.in_flight_snapshots.load(Ordering::Acquire);
        // The GPU is some frames behind, and writes to another page in each sync.
        for sync in 1..=10u8 {
            let address = 0x1000 + u64::from(sync) * 0x1000;
            f.record_gpu_write(address, 0x10, sync);
            f.ctx.run_sync_actions();
            assert_eq!(in_flight(), u32::from(sync));
        }
        f.renderer.retire(10);
        assert_eq!(in_flight(), 0);
        for sync in 1..=10u8 {
            let address = 0x1000 + u64::from(sync) * 0x1000;
            assert_eq!(f.guest(address, 0x10), [sync; 0x10], "sync {sync}");
        }

        // Same for a counter that is written over and over again.
        let waits = f.waits();
        for value in 11..=13 {
            f.gpu_write(value);
        }
        assert_eq!(in_flight(), 3);
        f.renderer.retire(13);
        f.check_read_after_write_back(13);
        assert_eq!(f.waits(), waits);
    }

    #[test]
    fn snapshots_that_are_always_outdated_are_limited_until_none_was_made_for_the_guest() {
        const LIMIT: u32 = SnapshotThrottle::MAX_IN_FLIGHT;
        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        let in_flight = || f.buf.in_flight_snapshots.load(Ordering::Acquire);
        let is_limiting = || f.buf.snapshot_throttle.is_limiting();
        // The global one is shared with other tests.
        let pacer = ReadbackSubmitPacer::new();

        // Each is overwritten before it retires.
        let sync = std::cell::Cell::new(0);
        let gpu_write = |syncpoint| {
            f.record_gpu_write(0x1000, 0x1000, 2);
            f.ctx.run_sync_actions_as(syncpoint, |_| {});
            sync.set(sync.get() + 1);
            sync.get()
        };
        gpu_write(true);
        for _ in 0..SnapshotThrottle::TOLERATED_DEBT / SnapshotThrottle::OUTDATED_COST {
            assert!(!is_limiting());
            let sync = gpu_write(true);
            f.renderer.retire(sync - 1);
        }
        assert!(is_limiting());
        assert_eq!(in_flight(), 1);

        // Only the guest being told about it is a reason to make another one.
        gpu_write(false);
        assert_eq!(in_flight(), 1);
        for _ in 0..(LIMIT + 3) {
            gpu_write(true);
        }
        assert_eq!(in_flight(), LIMIT);

        // Having to wait says nothing about the limit while the copy is on its way.
        let last_copied = sync.get() - 4;
        assert_eq!(
            f.buf.last_snapshotted_sync.load(Ordering::Acquire),
            last_copied
        );
        assert_eq!(
            f.buf.note_guest_stall(last_copied, &pacer),
            ExtFlushCause::TooEarly
        );
        assert!(is_limiting());
        f.renderer.retire(sync.get());
        assert_eq!(in_flight(), 0);
        assert!(is_limiting());

        // The one the guest is after was held back. That does not happen again.
        gpu_write(false);
        assert_eq!(in_flight(), 0);
        assert_eq!(
            f.buf.note_guest_stall(sync.get(), &pacer),
            ExtFlushCause::NotCopied
        );
        assert!(!is_limiting());
        for _ in 0..LIMIT + 5 {
            gpu_write(false);
        }
        assert_eq!(in_flight(), LIMIT + 5);
        f.renderer.retire(sync.get());
        assert_eq!(in_flight(), 0);
        f.check_read_after_write_back(2);
    }

    #[test]
    fn stalls_are_attributed_to_the_pacer_before_the_throttle() {
        let f = DeviceBackedFixture::small_read_back();
        let throttle = &f.buf.snapshot_throttle;
        let tolerated = || throttle.tolerated.load(Ordering::Acquire);
        let pacer = ReadbackSubmitPacer::new();
        let limit = || {
            while !throttle.is_limiting() {
                throttle.record(WriteBackOutcome::Outdated);
            }
        };

        // The copy was made, but not submitted for want of a token.
        limit();
        for sync in 1..=ReadbackSubmitPacer::RESULTS.burst {
            pacer.note_readback_written(ReadbackTier::Results);
            assert!(pacer.should_submit(sync, || 1));
        }
        pacer.note_readback_written(ReadbackTier::Results);
        assert!(!pacer.should_submit(10, || 1));
        assert_eq!(f.buf.note_guest_stall(10, &pacer), ExtFlushCause::HeldBack);
        assert_eq!(tolerated(), SnapshotThrottle::TOLERATED_DEBT);
        assert!(throttle.is_limiting());

        f.buf.in_flight_snapshots.store(1, Ordering::Release);
        f.buf.last_snapshotted_sync.store(10, Ordering::Release);
        assert_eq!(f.buf.note_guest_stall(10, &pacer), ExtFlushCause::TooEarly);
        assert_eq!(tolerated(), SnapshotThrottle::TOLERATED_DEBT);
        assert!(throttle.is_limiting());

        f.buf.in_flight_snapshots.store(0, Ordering::Release);
        assert_eq!(f.buf.note_guest_stall(10, &pacer), ExtFlushCause::NotCopied);
        assert_eq!(tolerated(), 2 * SnapshotThrottle::TOLERATED_DEBT);
        assert!(!throttle.is_limiting());
    }

    #[test]
    fn older_copies_in_flight_do_not_hide_that_a_newer_one_was_held_back() {
        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        let throttle = &f.buf.snapshot_throttle;
        let tolerated = || throttle.tolerated.load(Ordering::Acquire);
        let pacer = ReadbackSubmitPacer::new();

        f.record_gpu_write(0x1000, 0x1000, 2);
        f.ctx.run_sync_actions();
        while !throttle.is_limiting() {
            throttle.record(WriteBackOutcome::Outdated);
        }
        f.record_gpu_write(0x1000, 0x1000, 3);
        f.ctx.run_sync_actions_as(false, |_| {});
        assert_eq!(f.buf.in_flight_snapshots.load(Ordering::Acquire), 1);
        assert_eq!(f.buf.last_snapshotted_sync.load(Ordering::Acquire), 1);

        assert_eq!(f.buf.note_guest_stall(1, &pacer), ExtFlushCause::TooEarly);
        assert_eq!(tolerated(), SnapshotThrottle::TOLERATED_DEBT);
        assert!(throttle.is_limiting());

        assert_eq!(f.buf.note_guest_stall(2, &pacer), ExtFlushCause::NotCopied);
        assert_eq!(tolerated(), 2 * SnapshotThrottle::TOLERATED_DEBT);
        assert!(!throttle.is_limiting());
    }

    #[test]
    fn copies_the_guest_did_not_wait_for_do_not_count_as_useless() {
        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        let debt = || {
            f.buf
                .snapshot_throttle
                .outdated_debt
                .load(Ordering::Acquire)
        };
        // Every frame, the guest is just a bit faster than the copy.
        let frames = 2 * u64::from(SnapshotThrottle::TOLERATED_DEBT);
        for sync in 1..=frames {
            let value = sync as u8;
            f.record_gpu_write(0x1000, 0x1000, value);
            f.ctx.run_sync_actions();
            assert_eq!(f.renderer.pending_snapshots(), 1);

            let waits = f.waits();
            assert_eq!(f.guest_read(), value);
            assert_eq!(f.waits(), waits + 1);
            assert_eq!(f.buf.last_external_flush_sync.load(Ordering::Acquire), sync);
            f.renderer.retire(sync);
            assert_eq!(debt(), 0);
        }
        assert!(!f.buf.snapshot_throttle.is_limiting());

        // Unlike one the GPU replaced after what the guest was waiting for.
        f.record_gpu_write(0x1000, 0x1000, 0xA0);
        f.ctx.run_sync_actions();
        f.record_gpu_write(0x1000, 0x1000, 0xA1);
        f.ctx.run_sync_actions();
        f.renderer.retire(frames + 1);
        assert_eq!(debt(), SnapshotThrottle::OUTDATED_COST);
    }

    #[test]
    fn snapshot_throttle_adapts_to_the_outcomes() {
        const LIMIT: u32 = SnapshotThrottle::MAX_IN_FLIGHT;
        let throttle = SnapshotThrottle::new();
        let record = |outcome, count| (0..count).for_each(|_| throttle.record(outcome));
        let tolerated = SnapshotThrottle::TOLERATED_DEBT / SnapshotThrottle::OUTDATED_COST;

        record(WriteBackOutcome::Outdated, tolerated - 1);
        assert!(throttle.allows(100, false));
        // Waiting with neither an active limit nor a prior hold-back does not change what is tolerated.
        throttle.record_stall();
        record(WriteBackOutcome::SkippedBda, 10);
        record(WriteBackOutcome::SkippedUnarmed, 10);
        assert!(throttle.allows(100, false));
        record(WriteBackOutcome::Outdated, 1);
        assert!(!throttle.allows(100, true));
        assert!(!throttle.allows(LIMIT, true));
        assert!(throttle.allows(LIMIT - 1, true));
        assert!(!throttle.allows(0, false), "nobody is told about it");

        // A useful one lifts the limit if there is little debt, while a stall after a
        // prior hold-back still doubles what is tolerated.
        record(WriteBackOutcome::Written, 1);
        assert!(throttle.allows(100, false));
        throttle.record_stall();
        assert_eq!(throttle.outdated_debt.load(Ordering::Relaxed), 0);
        record(WriteBackOutcome::Outdated, 2 * tolerated - 1);
        assert!(throttle.allows(100, false));
        record(WriteBackOutcome::Outdated, 1);
        assert!(!throttle.allows(100, false));

        // However often that happens, there can still be a limit, and it can be lifted.
        for _ in 0..40 {
            record(WriteBackOutcome::Outdated, 1000);
            assert_eq!(
                throttle.outdated_debt.load(Ordering::Relaxed),
                SnapshotThrottle::MAX_DEBT
            );
            assert!(!throttle.allows(100, false));
            assert!(throttle.allows(0, true));
            throttle.record_stall();
            assert!(throttle.allows(100, false));
        }
        record(WriteBackOutcome::Outdated, 1000);
        record(WriteBackOutcome::Written, 1);
        assert!(throttle.allows(100, false));
        record(WriteBackOutcome::Written, 1000);
        assert_eq!(throttle.outdated_debt.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn snapshot_throttle_sees_through_a_few_useful_copies() {
        let debt = |throttle: &SnapshotThrottle| throttle.outdated_debt.load(Ordering::Relaxed);
        let record = |throttle: &SnapshotThrottle, outdated, written| {
            (0..outdated).for_each(|_| throttle.record(WriteBackOutcome::Outdated));
            (0..written).for_each(|_| throttle.record(WriteBackOutcome::Written));
        };

        // TotK: one of nine is of use.
        let throttle = SnapshotThrottle::new();
        record(&throttle, 8, 1);
        assert_eq!(debt(&throttle), 13);
        assert!(!throttle.is_limiting());
        record(&throttle, 8, 1);
        assert_eq!(debt(&throttle), 26);
        assert!(throttle.is_limiting(), "by the second frame");
        for _ in 0..100 {
            record(&throttle, 8, 1);
            assert!(throttle.is_limiting());
        }

        // MKW: 95% are.
        let throttle = SnapshotThrottle::new();
        for _ in 0..100 {
            record(&throttle, 1, 19);
            assert_eq!(debt(&throttle), 0);
        }
        // Even one in two would be fine.
        for _ in 0..100 {
            record(&throttle, 1, 1);
            assert!(!throttle.is_limiting());
        }
    }

    #[test]
    fn snapshot_throttle_counts_multi_span_sync_as_one_outcome() {
        let f = DeviceBackedFixture::read_back(0x1_0000);
        f.renderer.support_snapshots();

        // Helper: record 4 disjoint spans (each > 1 page apart so they are not merged)
        // in a single sync.
        let write_four_spans = |val: u8| {
            for page in [0u64, 3, 6, 9] {
                f.record_gpu_write(0x1000 + page * PAGE_SIZE, 0x40, val);
            }
            f.ctx.run_sync_actions();
        };

        // Sync 1 has 4 spans; sync 2 overwrites all 4 before sync 1 retires ->
        // all 4 spans of sync 1 report Outdated, but throttle must count ONE sync.
        write_four_spans(2);
        assert_eq!(f.renderer.pending_snapshots(), 4);
        write_four_spans(3);
        f.renderer.retire(1);
        assert_eq!(
            f.buf
                .snapshot_throttle
                .outdated_debt
                .load(Ordering::Acquire),
            SnapshotThrottle::OUTDATED_COST,
            "4 outdated spans in one sync must count as 1 outdated sync"
        );

        // Sync 3 overwrites only 3 of the 4 spans of sync 2; span 4 is still
        // current and writes back -> lattice Written(3) beats Outdated(1) and
        // pays off `outdated_debt`.
        for page in [0u64, 3, 6] {
            f.record_gpu_write(0x1000 + page * PAGE_SIZE, 0x40, 4);
        }
        f.ctx.run_sync_actions();
        f.renderer.retire(2);
        assert_eq!(
            f.buf
                .snapshot_throttle
                .outdated_debt
                .load(Ordering::Acquire),
            0,
            "any Written span in a multi-span sync must make it count as useful"
        );

        // Pure lattice check: Outdated(1) + Skipped(2) => Skipped (no increment).
        let counter = Arc::new(AtomicU32::new(0));
        let throttle = Arc::new(SnapshotThrottle::new());
        {
            let snap = Arc::new(InFlightSnapshot::new(&counter, &throttle));
            snap.record_span_outcome(WriteBackOutcome::Outdated);
            snap.record_span_outcome(WriteBackOutcome::SkippedUnarmed);
            snap.record_span_outcome(WriteBackOutcome::Outdated);
        }
        assert_eq!(counter.load(Ordering::Acquire), 0);
        assert_eq!(throttle.outdated_debt.load(Ordering::Acquire), 0);
    }

    #[test]
    fn snapshot_throttle_record_stall_adapts_even_after_sibling_written() {
        let throttle = SnapshotThrottle::new();
        let initial = SnapshotThrottle::TOLERATED_DEBT;
        for _ in 0..initial / SnapshotThrottle::OUTDATED_COST {
            throttle.record(WriteBackOutcome::Outdated);
        }
        assert!(throttle.is_limiting());
        assert!(!throttle.allows(SnapshotThrottle::MAX_IN_FLIGHT, true));

        // A sibling snapshot writes back and lifts `is_limiting()` before the
        // guest thread hits `external_flush` on the held-back sync.
        throttle.record(WriteBackOutcome::Written);
        assert!(!throttle.is_limiting());

        // `record_stall()` must still double `tolerated` because `allows()`
        // held back a sync since the last stall.
        throttle.record_stall();
        assert_eq!(throttle.tolerated.load(Ordering::Acquire), initial * 2);

        // Without another hold-back, a subsequent stall does not keep doubling.
        throttle.record_stall();
        assert_eq!(throttle.tolerated.load(Ordering::Acquire), initial * 2);
    }

    #[test]
    fn read_only_virtual_dep_does_not_block_early_readback_snapshots() {
        struct MockVirtualDep {
            id: u64,
            has_writes: AtomicBool,
        }

        impl VirtualBufferDependency for MockVirtualDep {
            fn id(&self) -> u64 {
                self.id
            }
            fn modification_sequence_number(&self) -> i32 {
                0
            }
            fn has_modified_region(&self, _address: u64, _size: u64) -> bool {
                self.has_writes.load(Ordering::Acquire)
            }
            fn consume_modified_region(
                &self,
                _address: u64,
                _size: u64,
                _action: &dyn Fn(u64, u64),
            ) {
            }
            fn handle(&self) -> BufferHandle {
                BufferHandle::from_raw(999)
            }
            fn physical_dependencies_for(&self, _buffer: &Buffer) -> Vec<(u64, u64, u64)> {
                Vec::new()
            }
        }

        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        let dep = Arc::new(MockVirtualDep {
            id: 42,
            has_writes: AtomicBool::new(false),
        });
        f.buf.add_virtual_dependency(dep.clone());
        assert!(f.buf.has_virtual_deps());
        assert!(!f.buf.has_pending_virtual_writes());
        assert!(f.buf.allows_early_write_back());

        // Clean/read-only virtual dep must allow early readback snapshots.
        f.record_gpu_write(0x1000, 0x1000, 5);
        f.ctx.run_sync_actions();
        assert_eq!(f.renderer.pending_snapshots(), 1);
        f.renderer.retire(1);
        f.check_read_after_write_back(5);

        // Once the virtual dep actually has pending GPU writes, early snapshots stop.
        dep.has_writes.store(true, Ordering::Release);
        assert!(f.buf.has_pending_virtual_writes());
        assert!(!f.buf.allows_early_write_back());
        f.record_gpu_write(0x1000, 0x1000, 6);
        f.ctx.run_sync_actions();
        assert_eq!(f.renderer.pending_snapshots(), 0);
    }

    #[test]
    fn pacer_does_not_consume_tokens_for_un_snapshotted_writes() {
        let now = || 100_000_000u64;

        // 1. Host-readable buffer without renderer snapshot support: neither
        //    `signal_modified` nor `snapshot_for_readback_with_pacer` consumes tokens.
        let pacer = ReadbackSubmitPacer::new();
        let f = DeviceBackedFixture::small_read_back();
        f.record_gpu_write(0x1000, 0x1000, 2);
        assert!(!pacer.should_submit(1, now));
        f.buf.snapshot_for_readback_with_pacer(true, &pacer);
        assert!(
            !pacer.should_submit(1, now),
            "un-snapshotted write must not consume a pacer token"
        );
        assert_eq!(
            pacer.results.bucket.lock().tokens,
            ReadbackSubmitPacer::RESULTS.burst
        );

        // 2. Throttled buffer (held back by SnapshotThrottle): submitted without a copy,
        //    whether the guest is told about it or not.
        f.renderer.support_snapshots();
        for _ in 0..SnapshotThrottle::TOLERATED_DEBT {
            f.buf.snapshot_throttle.record(WriteBackOutcome::Outdated);
        }
        f.buf
            .in_flight_snapshots
            .store(SnapshotThrottle::MAX_IN_FLIGHT, Ordering::Release);
        for (syncpoint, submitted) in [(false, 1), (true, 2)] {
            f.buf.snapshot_for_readback_with_pacer(syncpoint, &pacer);
            assert!(pacer.should_submit(1, now));
            assert_eq!(
                pacer.results.bucket.lock().tokens,
                ReadbackSubmitPacer::RESULTS.burst - submitted
            );
            assert_eq!(f.direct_readbacks().len() as u64, submitted);
            assert_eq!(f.renderer.pending_snapshots(), 0);
        }
        assert_eq!(f.direct_readbacks(), [1, 1]);

        // 3. Once a snapshot is actually queued, pacer notes it and consumes 1 token.
        f.buf.in_flight_snapshots.store(0, Ordering::Release);
        f.buf.snapshot_for_readback_with_pacer(true, &pacer);
        assert_eq!(f.renderer.pending_snapshots(), 1);
        assert!(pacer.should_submit(1, now));
        assert_eq!(
            pacer.results.bucket.lock().tokens,
            ReadbackSubmitPacer::RESULTS.burst - 3
        );
        assert_eq!(f.direct_readbacks(), [1, 1]);
    }

    #[test]
    fn direct_readbacks_are_submitted_as_early_as_copies() {
        const OVERSIZED: u64 = MAX_EARLY_WRITE_BACK_SIZE + PAGE_SIZE;
        let now = || 100_000_000u64;

        // Too large to be copied, whether the guest can reach the buffer or not.
        let dev_only = DeviceBackedFixture::new(OVERSIZED);
        dev_only
            .buf
            .had_guest_readback
            .store(true, Ordering::Release);
        assert!(!dev_only.buf.is_host_readable());
        dev_only.record_gpu_write(0x1000, OVERSIZED, 7);
        let pacer_dev = ReadbackSubmitPacer::new();
        dev_only
            .buf
            .snapshot_for_readback_with_pacer(true, &pacer_dev);
        assert!(
            pacer_dev.should_submit(1, now),
            "non-host-readable readback buffer exceeding 2 MiB must still pace submit"
        );
        assert_eq!(dev_only.direct_readbacks(), [dev_only.ctx.sync_number()]);

        let host_ok = DeviceBackedFixture::read_back(OVERSIZED);
        // Move to host memory via sync so `is_host_readable()` is true.
        host_ok.record_gpu_write(0x1000, 0x1000, 2);
        host_ok.ctx.run_sync_actions();
        assert!(host_ok.buf.is_host_readable());
        host_ok.record_gpu_write(0x1000, OVERSIZED, 3);
        let pacer_host = ReadbackSubmitPacer::new();
        host_ok
            .buf
            .snapshot_for_readback_with_pacer(true, &pacer_host);
        assert!(
            pacer_host.should_submit(2, now),
            "the guest has to wait for a host-readable buffer all the same"
        );
        assert_eq!(host_ok.direct_readbacks(), [host_ok.ctx.sync_number()]);

        // Nothing is submitted for a buffer that the guest only writes beside of, nor
        // for one that nothing was written to.
        let beside = DeviceBackedFixture::new(OVERSIZED);
        beside
            .buf
            .had_guest_flush_wait
            .store(true, Ordering::Release);
        let pacer_beside = ReadbackSubmitPacer::new();
        beside.record_gpu_write(0x1000, OVERSIZED, 4);
        beside
            .buf
            .snapshot_for_readback_with_pacer(true, &pacer_beside);
        beside.ctx.run_sync_actions();
        beside.buf.had_guest_readback.store(true, Ordering::Release);
        for _ in 0..SnapshotThrottle::TOLERATED_DEBT {
            beside
                .buf
                .snapshot_throttle
                .record(WriteBackOutcome::Outdated);
        }
        beside
            .buf
            .in_flight_snapshots
            .store(SnapshotThrottle::MAX_IN_FLIGHT, Ordering::Release);
        beside
            .buf
            .snapshot_for_readback_with_pacer(true, &pacer_beside);
        assert!(!pacer_beside.should_submit(2, now));
        assert_eq!(beside.direct_readbacks(), []);
    }

    #[test]
    fn snapshots_count_as_in_flight_until_the_renderer_is_done_with_them() {
        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        // Too far apart for a single copy.
        let gpu_write = |value| {
            f.record_gpu_write(0x1000, 0x10, value);
            f.record_gpu_write(0x4000, 0x10, value);
            f.ctx.run_sync_actions();
        };
        let in_flight = || f.buf.in_flight_snapshots.load(Ordering::Acquire);

        gpu_write(2);
        assert_eq!((in_flight(), f.renderer.pending_snapshots()), (1, 2));
        gpu_write(3);
        assert_eq!((in_flight(), f.renderer.pending_snapshots()), (2, 4));
        f.renderer.retire(2);
        assert_eq!((in_flight(), f.renderer.pending_snapshots()), (0, 0));
        f.check_read_after_write_back(3);

        // Same if the renderer drops the callbacks, or does not take them at all.
        gpu_write(4);
        assert_eq!(in_flight(), 1);
        f.renderer.support_snapshots();
        assert_eq!(in_flight(), 0);
        *f.renderer.snapshots.lock().unwrap() = None;
        gpu_write(5);
        assert_eq!(in_flight(), 0);
        assert_eq!(f.guest_read(), 5);
    }

    #[test]
    fn early_write_backs_are_selected_by_what_fits() {
        const MAX: u64 = MAX_EARLY_WRITE_BACK_SIZE;
        assert_eq!(select_early_write_backs(Vec::new()), []);
        assert_eq!(select_early_write_backs(vec![(0x10, MAX)]), [(0x10, MAX)]);
        assert_eq!(select_early_write_backs(vec![(0x10, MAX + 1)]), []);
        // What is between merged spans is copied as well, so it counts.
        assert_eq!(
            select_early_write_backs(vec![(0, 0x10), (0x20, 0x10), (0x100, MAX - 0xFF)]),
            []
        );
        // Whatever does not fit makes no difference for the rest.
        let far = 0x100_0000;
        assert_eq!(
            select_early_write_backs(vec![
                (0, MAX / 2),
                (far, MAX / 2 + 1),
                (2 * far, MAX / 2),
                (3 * far, 1),
            ]),
            [(0, MAX / 2), (2 * far, MAX / 2)]
        );
    }

    #[test]
    fn small_result_in_a_multi_mib_buffer_is_snapshotted() {
        const RESULT: u64 = 0x18_1000;
        const RESULT_SIZE: usize = 64 * 1024;
        let f = DeviceBackedFixture::read_back(4 * 1024 * 1024);
        f.renderer.support_snapshots();
        f.record_gpu_write(RESULT, RESULT_SIZE as u64, 2);
        f.ctx.run_sync_actions();
        {
            let snapshots = f.renderer.snapshots.lock().unwrap();
            let sizes: Vec<_> = snapshots.iter().flatten().map(|s| s.data.len()).collect();
            assert_eq!(sizes, [RESULT_SIZE]);
        }
        let pages = 0x180..0x190;
        assert!(pages.clone().all(|page| f.is_armed(page)));
        assert_eq!(f.guest(RESULT, RESULT_SIZE), vec![0; RESULT_SIZE]);

        f.renderer.retire(1);
        assert_eq!(f.guest(RESULT, RESULT_SIZE), vec![2; RESULT_SIZE]);
        assert_eq!(f.guest(RESULT - 1, 1), [0]);
        assert_eq!(f.guest(RESULT + RESULT_SIZE as u64, 1), [0]);
        assert!(!f.buf.is_modified(RESULT, RESULT_SIZE as u64));

        // The guest gets it without waiting, all pages at once.
        let waits = f.waits();
        f.phys
            .cpu_memory()
            .signal_memory_tracking(RESULT + 0x2000, 1, false, false, None);
        assert_eq!(f.waits(), waits);
        assert!(!pages.into_iter().any(|page| f.is_armed(page)));
    }

    #[test]
    fn large_writes_are_left_to_the_guest_without_holding_up_small_ones() {
        const LARGE: u64 = MAX_EARLY_WRITE_BACK_SIZE + 0x1000;
        const SMALL: u64 = 0x1000 + LARGE + 0x2000;
        let f = DeviceBackedFixture::read_back(LARGE + 0x10_0000);
        f.renderer.support_snapshots();
        let in_flight = || f.buf.in_flight_snapshots.load(Ordering::Acquire);
        f.record_gpu_write(0x1000, LARGE, 2);
        f.ctx.run_sync_actions();
        assert_eq!((in_flight(), f.renderer.pending_snapshots()), (0, 0));

        f.record_gpu_write(0x1000, LARGE, 3);
        f.record_gpu_write(SMALL, 0x10, 3);
        f.ctx.run_sync_actions();
        assert_eq!((in_flight(), f.renderer.pending_snapshots()), (1, 1));
        f.renderer.retire(2);
        assert_eq!(f.guest(SMALL, 0x10), [3; 0x10]);

        // Neither a sync nor a binding copies it on the GPU thread.
        assert!(f.buf.is_host_readable());
        f.record_gpu_write(SMALL, 0x10, 4);
        f.ctx.run_sync_actions();
        f.buf.write_back_retired(0x1000, LARGE, true);
        assert_eq!(f.guest(0x1000, 0x1000), [1; 0x1000]);
        assert!(f.buf.is_modified(0x1000, LARGE));
        assert_eq!(f.guest_read(), 3);
    }

    #[test]
    fn write_backs_do_not_reprotect_pages() {
        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        let gpu_write = |value| {
            f.record_gpu_write(0x1000, 0x4000, value);
            f.ctx.run_sync_actions();
        };
        gpu_write(1);
        f.renderer.retire(1);

        // Results that the guest does not look at.
        let (reprotects, waits) = (f.reprotects(), f.waits());
        for value in 2..10 {
            gpu_write(value);
            f.renderer.retire(u64::from(value));
            assert_eq!(f.guest(0x1000, 0x4000), [value; 0x4000]);
        }
        assert_eq!(f.reprotects(), reprotects);
        assert!((0..4).all(|page| f.is_armed(page)));

        // One access is enough for all of the pages.
        assert_eq!(f.guest_read(), 9);
        assert!(!(0..4).any(|page| f.is_armed(page)));
        assert!(f.reprotects() > reprotects);
        assert_eq!(f.waits(), waits);
    }

    #[test]
    fn single_page_buffer_is_written_back_without_lifting_the_protection() {
        let f = DeviceBackedFixture::read_back(0x1000);
        f.renderer.support_snapshots();
        let is_armed = || f.buf.memory_tracking.as_ref().unwrap().has_pre_action();
        f.gpu_write(2);
        f.renderer.retire(1);
        assert_eq!(f.guest(0x1000, 0x1000), [2; 0x1000]);
        assert!(is_armed());

        let waits = f.waits();
        assert_eq!(f.guest_read(), 2);
        assert_eq!(f.waits(), waits);
        assert!(!is_armed());
    }

    #[test]
    fn snapshot_that_retires_at_once_waits_for_the_protection() {
        const NO_WAIT: std::time::Duration = std::time::Duration::ZERO;
        const LONG_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        f.record_gpu_write(0x1000, 0x1000, 2);
        std::thread::scope(|scope| {
            f.ctx.run_sync_actions_with(|sync| {
                assert_eq!(sync, 1);
                assert!(f.buf.wait_until_armed(sync - 1, NO_WAIT), "last sync");
                assert!(!f.buf.wait_until_armed(sync, NO_WAIT));
                assert!(!f.buf.wait_until_armed(sync, MAX_ARM_WAIT), "gives up");
                // The backend's thread notices before the pages are protected. It is
                // given more time than in practice, for the outcome not to depend on it.
                let f = &f;
                scope.spawn(move || {
                    if f.buf.wait_until_armed(sync, LONG_WAIT) {
                        f.renderer.retire(sync);
                    }
                });
            });
        });
        assert_eq!(f.buf.armed_sync.load(Ordering::Acquire), 2);
        assert_eq!(f.guest(0x1000, 0x1000), [2; 0x1000]);
        f.check_read_after_write_back(2);
    }

    #[test]
    fn snapshot_with_nothing_left_of_it_does_not_wait_for_the_protection() {
        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        let debt = || {
            f.buf
                .snapshot_throttle
                .outdated_debt
                .load(Ordering::Acquire)
        };
        assert!(!f.buf.has_writes_up_to(0x1000, 0x1000, 100), "read back");

        // As if the protection was never going to come. All of those would wait.
        f.record_gpu_write(0x1000, 0x1000, 2);
        assert!(!f.buf.has_writes_up_to(0x1000, 0x1000, 0));
        assert!(f.buf.has_writes_up_to(0x1000, 0x1000, 1));
        assert!(f.buf.has_writes_up_to(0x1800, 0x10, 1), "part of it");
        assert!(f.buf.has_writes_up_to(0x1000, 0x1000, 2), "older");
        f.ctx.run_sync_actions();
        assert_eq!(f.renderer.pending_snapshots(), 1);
        assert_eq!(debt(), 0);
        f.buf.armed_sync.store(0, Ordering::Release);

        // The guest was faster.
        assert_eq!(f.guest_read(), 2);
        assert!(!f.buf.has_writes_up_to(0x1000, 0x1000, 1));
        f.guest_write(0x1000, &[9; 4]);
        f.renderer.retire(1);
        assert_eq!(debt(), 0, "it wanted the data");
        assert_eq!(f.guest(0x1000, 5), [9, 9, 9, 9, 2]);

        // The GPU was.
        f.record_gpu_write(0x1000, 0x1000, 3);
        f.ctx.run_sync_actions();
        f.record_gpu_write(0x1000, 0x1000, 4);
        f.buf.armed_sync.store(0, Ordering::Release);
        assert!(!f.buf.has_writes_up_to(0x1000, 0x1000, 2));
        f.renderer.retire(2);
        assert_eq!(debt(), SnapshotThrottle::OUTDATED_COST);
        assert_eq!(f.guest(0x1004, 1), [2]);
        assert!(f.buf.is_modified(0x1000, 0x1000));
    }

    #[test]
    fn sync_drains_retired_writes_even_with_snapshots_in_flight() {
        for in_flight in [0, 1] {
            let f = DeviceBackedFixture::small_read_back();
            f.record_gpu_write(0x1000, 0x1000, 2);
            f.ctx.run_sync_actions();
            f.renderer.retire(1);

            f.record_gpu_write(0x2000, 0x1000, 3);
            f.buf
                .in_flight_snapshots
                .store(in_flight, Ordering::Release);
            f.ctx.run_sync_actions();
            // Whoever retires the snapshots may take its time, or have to wait for this
            // very thread.
            assert!(!f.buf.is_modified(0x1000, 0x1000));
            assert_eq!(f.guest(0x1000, 1), [2]);
            // Either way, everything is protected, and the snapshots are told.
            assert!(f.is_armed(0) && f.is_armed(1));
            assert_eq!(f.buf.armed_sync.load(Ordering::Acquire), 3);
            assert_eq!(f.guest_read(), 2);
        }
    }

    #[test]
    fn snapshots_that_were_drained_do_not_count_as_useless() {
        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        f.record_gpu_write(0x1000, 0x1000, 2);
        f.ctx.run_sync_actions();
        assert_eq!(f.renderer.pending_snapshots(), 1);

        // The GPU is done with sync 1, while an async snapshot is in flight
        // covering sync 1: `run_sync_actions` skips redundant main-thread
        // `write_back_retired_at` (letting the snapshot watcher retire it
        // off-thread).
        f.renderer.current_sync.store(1, Ordering::Relaxed);
        f.record_gpu_write(0x2000, 0x1000, 3);
        f.ctx.run_sync_actions();
        assert_eq!(f.guest(0x1000, 1), [1]);
        assert_eq!(f.guest(0x2000, 1), [0]);

        // An explicit retired drain (e.g. before overwriting the same range)
        // writes page 0 ahead of snapshot retirement without adding outdated
        // debt.
        f.buf.write_back_retired(0x1000, 0x1000, false);
        assert_eq!(f.guest(0x1000, 1), [2]);

        f.renderer.retire(2);
        assert_eq!(f.guest(0x2000, 1), [3]);
        let debt = &f.buf.snapshot_throttle.outdated_debt;
        assert_eq!(debt.load(Ordering::Relaxed), 0);
        f.check_read_after_write_back(2);
    }

    #[test]
    fn pages_the_guest_writes_beside_gpu_data_are_released_by_write_backs() {
        let f = DeviceBackedFixture::new(0x2000);
        f.renderer.support_snapshots();
        let is_synced = || {
            let sequence_number = f.ctx.sequence_number.fetch_add(1, Ordering::Relaxed) + 1;
            f.buf.is_synced_for_seq(0x1000, 0x1000, sequence_number)
        };
        f.gpu_write(1);
        f.guest_write(0x1810, &[7; 4]);
        assert_eq!(f.waits(), 1);
        assert!(!is_synced());
        f.buf.synchronize_memory(0x1000, 0x2000);

        f.record_gpu_write(0x1000, 0x800, 2);
        f.ctx.run_sync_actions();
        assert!(f.is_armed(0));
        f.renderer.retire(1);
        assert_eq!(f.guest(0x1000, 0x800), [2; 0x800]);
        assert_eq!(f.guest(0x1810, 4), [7; 4]);
        assert!(!f.is_armed(0), "the guest is not going to read it");

        // What the guest writes is still noticed, just without a flush.
        assert!(is_synced());
        f.guest_write(0x1810, &[8; 4]);
        assert!(!is_synced());
        f.buf.synchronize_memory(0x1000, 0x2000);
        assert_eq!(f.waits(), 1);

        // The page is not released with something newer on it.
        f.record_gpu_write(0x1000, 0x800, 3);
        f.ctx.run_sync_actions();
        f.record_gpu_write(0x1800, 0x10, 4);
        f.ctx.run_sync_actions();
        f.renderer.retire(2);
        assert_eq!(f.guest(0x1000, 0x800), [3; 0x800]);
        assert!(f.is_armed(0));
        f.renderer.retire(3);
        assert_eq!(f.guest(0x1800, 0x14)[0xC..], [4, 4, 4, 4, 8, 8, 8, 8]);
        assert!(!f.is_armed(0));
        assert_eq!(f.waits(), 1);
    }

    #[test]
    fn merged_buffers_release_shared_pages_in_spite_of_results() {
        let f = DeviceBackedFixture::new(0x4000);
        f.renderer.support_snapshots();
        let write_back = |sync: u64| {
            f.record_gpu_write(0x1000, 0x800, sync as u8);
            f.ctx.run_sync_actions();
            assert!(f.is_armed(0));
            f.renderer.retire(sync);
            assert_eq!(f.guest(0x1000, 0x800), [sync as u8; 0x800]);
        };

        // Results alone stay protected until the guest looks at them.
        f.gpu_write(1);
        assert_eq!(f.guest_read(), 1);
        assert!(f.buf.had_guest_readback.load(Ordering::Acquire));
        assert!(!f.buf.had_guest_shared_page_wait.load(Ordering::Acquire));
        write_back(1);
        assert!(f.is_armed(0));

        // Transient shared-page waits below `SHARED_PAGE_WAIT_LIFT_THRESHOLD`
        // do not latch `had_guest_shared_page_wait` (avoiding mprotect ping-pong);
        // repeated waits reaching the threshold latch it and lift once idle.
        for wait_idx in 1..=SHARED_PAGE_WAIT_LIFT_THRESHOLD {
            let sync = f.ctx.sync_number();
            f.record_gpu_write(0x3000, 0x800, 9 + wait_idx as u8);
            f.ctx.run_sync_actions();
            f.guest_write(0x3810, &[7; 4]);
            f.renderer.retire(sync);
            assert_eq!(
                f.buf.had_guest_shared_page_wait.load(Ordering::Acquire),
                wait_idx >= SHARED_PAGE_WAIT_LIFT_THRESHOLD
            );
        }
        assert!(!f.buf.is_written_beside_gpu_data(), "it has results too");
        let next_sync = f.ctx.sync_number();
        write_back(next_sync);
        assert!(!f.is_armed(0));

        // While sync `s_retired + 1` is still active on the buffer, retiring
        // `s_retired` drains page 0 into guest memory WITHOUT lifting
        // `NONE -> READ` (avoiding TLB-shootdown ping-pong on actively
        // GPU-rewritten buffers). Once the final sync retires and the buffer
        // becomes idle (`armed_sync <= sync + 1`), snapshot retirement lifts
        // cleanly.
        let s_retired = f.ctx.sync_number();
        f.record_gpu_write(0x1000, 0x800, 0x41);
        f.ctx.run_sync_actions();
        f.record_gpu_write(0x2000, 0x800, 0x42);
        f.ctx.run_sync_actions();
        assert!(f.is_armed(0));
        assert!(f.is_armed(1));
        f.renderer.retire(s_retired);
        assert_eq!(f.guest(0x1000, 0x800), [0x41; 0x800]);
        assert!(
            f.is_armed(0),
            "actively GPU-rewritten buffer avoids NONE->READ lift ping-pong while newer sync is in flight"
        );
        assert!(f.is_armed(1), "in-flight page stays armed");
        f.renderer.retire(s_retired + 1);
        assert_eq!(f.guest(0x2000, 0x800), [0x42; 0x800]);
        assert!(
            !f.is_armed(1),
            "idle buffer lifts cleanly once all newer syncs retire"
        );

        // Whatever it is merged into inherits that.
        let merged = Buffer::new(
            f.renderer.clone(),
            f.phys.clone(),
            f.ctx.clone(),
            0x1000,
            0x8000,
            BufferStage::None,
            false,
            &[&*f.buf],
        );
        assert!(merged.had_guest_readback.load(Ordering::Acquire));
        assert!(merged.had_guest_shared_page_wait.load(Ordering::Acquire));
    }

    #[test]
    fn large_exposed_buffers_are_host_readable_with_unified_memory() {
        const SIZE: u64 = MAX_EARLY_WRITE_BACK_SIZE + 0x1000;
        let f = DeviceBackedFixture::new(SIZE);
        assert!(f.buf.expose_to_bda(&Arc::new(BdaDirtyQueue::default())));
        assert!(!f.buf.is_host_readable());
        assert!(!f.buf.should_move_to_host());

        f.renderer.all_host_visible.store(true, Ordering::Relaxed);
        assert!(f.buf.is_host_readable());
        assert!(!f.buf.should_move_to_host());

        // Unlike the storage of sparse buffers.
        let sparse = Buffer::new(
            f.renderer.clone(),
            f.phys.clone(),
            f.ctx,
            0x1000,
            SIZE,
            BufferStage::None,
            true,
            &[],
        );
        assert!(!sparse.is_host_readable());
    }

    #[test]
    fn withdrawn_buffers_account_for_earlier_writes_through_their_address() {
        let f = DeviceBackedFixture::small_read_back();
        assert!(f.buf.expose_to_bda(&Arc::new(BdaDirtyQueue::default())));
        f.record_gpu_write(0x1000, 0x10, 2);
        f.ctx.bda_write_epoch.store(1, Ordering::Release);
        f.ctx.run_sync_actions();
        assert!(f.buf.withdraw_from_bda());

        // A shader may have replaced some of it after the copy was made.
        let write_back = |bda_epoch| f.buf.write_back_snapshot(0x1000, &[2; 0x10], 1, bda_epoch);
        assert_eq!(write_back(0), WriteBackOutcome::SkippedBda);
        // Whatever shaders write to from now on, it is not this buffer.
        f.ctx.bda_write_epoch.store(5, Ordering::Release);
        assert_eq!(write_back(1), WriteBackOutcome::Written);
        assert_eq!(f.guest(0x1000, 0x11)[0xF..], [2, 1]);
    }

    #[test]
    fn guest_write_takes_little_along_from_a_buffer_out_of_reach() {
        const SIZE: u64 = 0x4_0000;
        const CAP: u64 = 64 * 1024;
        for (write, host_backed) in [(true, false), (false, false), (true, true)] {
            let f = DeviceBackedFixture::new(SIZE);
            f.buf.host_backed.store(host_backed, Ordering::Release);
            assert_eq!(f.buf.is_host_readable(), host_backed);
            f.record_gpu_write(0x1000, SIZE, 1);
            f.ctx.run_sync_actions();
            if write {
                f.guest_write(0x1010, &[9; 4]);
            } else {
                assert_eq!(f.guest_read(), 1);
            }
            assert_eq!(f.waits(), 1);
            assert_eq!(f.guest(0x1000, 1), [1]);
            let capped = write && !host_backed;
            let taken = if capped { CAP } else { SIZE };
            assert!(!f.buf.is_modified(0x1000, taken));
            assert_eq!(f.guest(0x1000 + taken - 1, 1), [1]);
            if capped {
                // The rest is neither read back nor exposed.
                assert!(f.buf.is_modified(0x1000 + CAP, 1));
                assert_eq!(f.guest(0x1000 + CAP, 1), [0]);
                assert!(f.is_armed((CAP / PAGE_SIZE) as usize));
            }
        }
    }

    #[test]
    fn write_back_reports_what_came_of_it() {
        let f = DeviceBackedFixture::small_read_back();
        assert!(f.buf.expose_to_bda(&Arc::new(BdaDirtyQueue::default())));
        let write_back = |sync, epoch| f.buf.write_back_snapshot(0x1000, &[2; 0x10], sync, epoch);
        assert_eq!(write_back(1, 0), WriteBackOutcome::SkippedUnarmed);

        f.record_gpu_write(0x1000, 0x10, 2);
        f.ctx.bda_write_epoch.store(1, Ordering::Relaxed);
        f.ctx.run_sync_actions();
        assert_eq!(write_back(0, 1), WriteBackOutcome::Outdated);
        assert_eq!(write_back(1, 0), WriteBackOutcome::SkippedBda);
        assert_eq!(f.guest(0x1000, 0x10), [1; 0x10]);
        assert_eq!(write_back(1, 1), WriteBackOutcome::Written);
        assert_eq!(f.guest(0x1000, 0x10), [2; 0x10]);
        assert_eq!(write_back(1, 1), WriteBackOutcome::Outdated);
        f.check_read_after_write_back(2);
        assert_eq!(write_back(1, 1), WriteBackOutcome::SkippedUnarmed);
    }

    #[test]
    fn large_buffer_is_drained_like_a_small_one() {
        // Without snapshots, so that only the GPU thread can write it back.
        let f = DeviceBackedFixture::read_back(MAX_EARLY_WRITE_BACK_SIZE + 0x1000);
        // Moves to host memory, from where it can be read.
        f.record_gpu_write(0x1000, 0x3000, 2);
        f.ctx.run_sync_actions();
        assert!(f.buf.is_host_readable());

        f.renderer.retire(1);
        f.record_gpu_write(0x1000, 0x1000, 3);
        assert_eq!(f.guest(0x1000, 0x1000), [2; 0x1000]);
        assert_eq!(
            f.guest(0x2000, 0x2000),
            [0; 0x2000],
            "not part of the binding"
        );
        f.ctx.run_sync_actions();
        assert_eq!(f.guest(0x2000, 0x2000), [2; 0x2000]);
        assert_eq!(f.guest_read(), 3);
    }

    #[test]
    fn everything_is_protected_before_anything_is_uploaded() {
        let f = DeviceBackedFixture::small_read_back();
        // Shares its page with GPU data, and is uploaded once that is protected.
        f.guest_write(0x1810, &[9; 4]);
        f.ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        f.record_gpu_write(0x1000, 0x10, 2);
        f.record_gpu_write(0x5000, 0x10, 2);

        let seen = Arc::new(Mutex::new(None));
        let (buf, seen_by_hook) = (Arc::clone(&f.buf), Arc::clone(&seen));
        *f.renderer.on_upload.lock().unwrap() = Some(Box::new(move || {
            let tracking = buf.memory_tracking_granular.as_ref().unwrap();
            let armed = [0, 4].map(|page| tracking.handles()[page].has_pre_action());
            let armed_sync = buf.armed_sync.load(Ordering::Acquire);
            *seen_by_hook.lock().unwrap() = Some((armed, armed_sync));
        }));
        assert_eq!(f.buf.armed_sync.load(Ordering::Acquire), 1);
        f.ctx.run_sync_actions();
        assert_eq!(*seen.lock().unwrap(), Some(([true; 2], 2)));
        assert_eq!(
            f.renderer.get_buffer_data(f.buf.handle(), 0x80F, 6),
            [1, 9, 9, 9, 9, 1]
        );
    }

    #[test]
    fn syncs_leave_dirty_pages_behind_gpu_data_alone() {
        let f = DeviceBackedFixture::small_read_back();
        for page in 1..=5 {
            f.guest_write(page * 0x1000 + 0x800, &[9; 4]);
        }
        f.ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        let dirty = || -> Vec<bool> {
            let tracking = f.buf.memory_tracking_granular.as_ref().unwrap();
            let pages = &tracking.handles()[..5];
            pages.iter().map(|handle| handle.dirty()).collect()
        };
        assert_eq!(dirty(), [true; 5]);

        f.record_gpu_write(0x1000, 0x40, 2);
        f.ctx.run_sync_actions();
        assert_eq!(dirty(), [false, true, true, true, true]);
        assert_eq!(f.renderer.get_buffer_data(f.buf.handle(), 0x800, 4), [9; 4]);

        // Unlike the pages behind something that is about to be used.
        f.buf.synchronize_memory(0x2000, 0x40);
        assert_eq!(dirty(), [false; 5]);
    }

    #[test]
    fn device_local_buffer_is_not_read_back_early() {
        let f = DeviceBackedFixture::new(DeviceBackedFixture::SIZE);
        assert!(!f.buf.is_host_readable());
        f.ctx.run_sync_actions();
        f.gpu_write(2);
        // Known to be read back, but it only moves to host memory at the next sync.
        f.buf.had_guest_readback.store(true, Ordering::Release);
        f.renderer.retire(1);
        f.record_gpu_write(0x1000, 0x1000, 3);
        assert_eq!(f.guest(0x1000, 0x1000), [0; 0x1000]);
        f.ctx.run_sync_actions();
        assert!(f.buf.is_host_readable());
        assert_eq!(f.guest_read(), 3);
    }

    /// Runs the GPU thread, a backend retiring work late and in bursts, and a guest
    /// that reads results and writes next to them, all at once.
    #[test]
    fn early_write_backs_never_show_the_guest_older_data() {
        const FRAMES: u32 = 3000;
        const RESULT: u64 = 0x1000;
        const COUNTER: u64 = 0x1800;

        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        f.gpu_write(0);
        assert_eq!(f.guest_read(), 0);
        let finished = AtomicU64::new(0);
        let read_u32 = |address| u32::from_le_bytes(f.guest(address, 4).try_into().unwrap());
        let gpu_frame = |frame: u32| {
            f.ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
            f.buf.synchronize_memory(RESULT, 0x1000);
            f.buf.signal_modified(RESULT, 4, BufferStage::Compute);
            f.renderer
                .set_buffer_data(f.buf.handle(), 0, &frame.to_le_bytes());
            f.ctx.run_sync_actions();
        };
        // Checked at the end, as a thread that panics would leave others waiting.
        let errors = Mutex::new(Vec::new());

        std::thread::scope(|scope| {
            scope.spawn(|| {
                for frame in 1..=FRAMES {
                    gpu_frame(frame);
                    finished.store(u64::from(frame), Ordering::Release);
                }
            });
            scope.spawn(|| {
                while finished.load(Ordering::Acquire) < u64::from(FRAMES) {
                    let sync = f.ctx.sync_number().saturating_sub(2);
                    f.renderer.retire(sync);
                    std::thread::yield_now();
                }
            });
            scope.spawn(|| {
                let (mut last_result, mut counter) = (0, 0u32);
                while finished.load(Ordering::Acquire) < u64::from(FRAMES) {
                    f.phys
                        .cpu_memory()
                        .signal_memory_tracking(RESULT, 4, false, false, None);
                    let result = read_u32(RESULT);
                    if result < last_result {
                        let error = format!("frame {result} after {last_result}");
                        errors.lock().unwrap().push(error);
                    }
                    last_result = result;

                    let found = read_u32(COUNTER);
                    if found != counter {
                        let error = format!("counter is {found}, not {counter}");
                        errors.lock().unwrap().push(error);
                    }
                    counter += 1;
                    f.guest_write(COUNTER, &counter.to_le_bytes());
                }
            });
        });
        assert_eq!(*errors.lock().unwrap(), Vec::<String>::new());

        // Once a guest fault is handled, `MemoryTracking::virtual_memory_event` makes
        // the page accessible even if the GPU thread has just protected it again. The
        // last frame may have been hit by that, which the next one makes up for.
        gpu_frame(FRAMES + 1);
        f.guest_read();
        assert_eq!(read_u32(RESULT), FRAMES + 1);
        assert!(!f.buf.is_modified(RESULT, 0x1000));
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
    fn only_guest_cpu_writes_are_uploaded_ahead_of_draws() {
        let (buf, renderer, ctx) = make_test_buffer(0x1000, 0x8000);
        let engine_write = |address: u64, value: u8| {
            buf.physical_memory.write_untracked(address, &[value; 4]);
            buf.force_dirty(address, 4);
        };
        let guest_write = |address: u64, value: u8| {
            buf.physical_memory.write_untracked(address, &[value; 4]);
            buf.physical_memory
                .cpu_memory()
                .signal_memory_tracking(address, 4, true, false, None);
        };
        // Number of uploads: for the guest CPU only, and all others.
        let sync = || {
            ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
            buf.synchronize_memory(0x1000, 0x8000);
            let cpu_sync = renderer.cpu_sync_calls.swap(0, Ordering::Relaxed);
            let all = renderer.set_data_calls.swap(0, Ordering::Relaxed);
            (cpu_sync, all - cpu_sync)
        };

        let (cpu_sync, others) = sync();
        assert_ne!(cpu_sync, 0);
        assert_eq!(others, 0);
        guest_write(0x2000, 1);
        assert_eq!(sync(), (1, 0));
        engine_write(0x3000, 2);
        assert_eq!(sync(), (0, 1));

        // The second one is too far away, and left to page tracking.
        engine_write(0x1000, 3);
        engine_write(0x8000, 3);
        assert_eq!(sync(), (0, 2));
        guest_write(0x8000, 4);
        assert_eq!(sync(), (1, 0), "no longer an engine");

        // Both wrote to the same page.
        engine_write(0x4000, 5);
        guest_write(0x4800, 5);
        assert_eq!(sync(), (0, 1));
        assert_eq!(sync(), (0, 0));
    }

    #[test]
    fn only_the_gpu_and_engines_have_a_buffer_diverge() {
        type Write = fn(&Buffer);
        let writes: [(Write, bool); 5] = [
            (|buf| buf.synchronize_memory(0x1000, 0x2000), false),
            (|buf| assert!(buf.precise_action(0x1000, 4, true)), false),
            (|buf| buf.force_dirty(0x1000, 4), true),
            (|buf| buf.clear_modified(0x1000, 4), true),
            (
                |buf| buf.signal_modified(0x1000, 4, BufferStage::Compute),
                true,
            ),
        ];
        for (index, (write, diverges)) in writes.into_iter().enumerate() {
            let (buf, renderer, ctx) = make_test_buffer(0x1000, 0x2000);
            let queue = Arc::new(BdaOverlayQueue::default());
            assert!(!buf.has_gpu_divergence());
            assert!(buf.watch_gpu_divergence(&queue));
            assert!(buf.watch_gpu_divergence(&queue), "only reported once");
            write(&buf);
            assert_eq!(buf.has_gpu_divergence(), diverges, "{index}");
            assert_eq!(buf.needs_bda_overlay(false), diverges, "{index}");
            assert_eq!(queue.has_pending(), diverges, "{index}");
            let expected: &[(u64, u64)] = if diverges { &[(0x1000, 0x3000)] } else { &[] };
            assert_eq!(queue.take(), expected, "{index}");
            assert!(!queue.has_pending());

            // Whatever it is merged into has the same content.
            let merged = Buffer::new(
                renderer,
                buf.physical_memory.clone(),
                ctx,
                0x1000,
                0x3000,
                BufferStage::None,
                false,
                &[&*buf],
            );
            assert_eq!(merged.has_gpu_divergence(), diverges, "{index}");

            assert_eq!(buf.mark_gpu_divergent(), !diverges, "{index}");
            assert!(!buf.mark_gpu_divergent());
            assert!(!buf.watch_gpu_divergence(&queue), "too late");
        }
    }

    #[test]
    fn exposed_buffers_and_all_ahead_of_a_raw_write_need_an_overlay() {
        let (buf, _renderer, ctx) = make_test_buffer(0x1000, 0x1000);
        assert!(!buf.needs_bda_overlay(false));
        assert!(buf.needs_bda_overlay(true));
        // Out of reach of this one.
        ctx.bda_write_epoch.store(1, Ordering::Release);
        assert!(!buf.needs_bda_overlay(false));

        let queue = Arc::new(BdaDirtyQueue::default());
        assert!(buf.expose_to_bda(&queue));
        assert!(buf.needs_bda_overlay(false));
        assert!(buf.withdraw_from_bda());
        assert!(!buf.needs_bda_overlay(false));

        // Guest memory may lack what this one wrote.
        assert!(buf.expose_to_bda(&queue));
        ctx.bda_write_epoch.store(2, Ordering::Release);
        assert!(buf.withdraw_from_bda());
        assert!(buf.needs_bda_overlay(false));
        assert!(!buf.has_gpu_divergence());
    }

    #[test]
    fn idle_vb_ib_ubo_ssbo_and_bda_buffers_are_evictable_but_tbo_is_not() {
        let (buf, _renderer, _ctx) = make_test_buffer(0x1000, 0x1000);
        assert!(buf.is_safe_to_evict());
        for kind in [
            BOUND_KIND_IB,
            BOUND_KIND_VB,
            BOUND_KIND_UBO,
            BOUND_KIND_SSBO,
            BOUND_KIND_TF,
        ] {
            buf.mark_bound_kind(kind);
            assert!(buf.is_safe_to_evict(), "{kind:#x}");
        }
        assert!(buf.expose_to_bda(&Arc::new(BdaDirtyQueue::default())));
        assert!(buf.is_safe_to_evict());

        buf.mark_bound_kind(BOUND_KIND_TBO);
        assert!(!buf.is_safe_to_evict());

        // What the GPU wrote may not be in guest memory.
        let (buf, _renderer, _ctx) = make_test_buffer(0x1000, 0x1000);
        buf.mark_bound_kind(BOUND_KIND_SSBO);
        buf.signal_modified(0x1000, 4, BufferStage::Compute);
        assert!(!buf.is_safe_to_evict());
    }

    #[test]
    fn buffers_that_shaders_may_have_written_to_by_address_are_not_evictable() {
        let queue = Arc::new(BdaDirtyQueue::default());
        let merge =
            |buf: &Buffer, renderer: Arc<dyn BufferRendererOps>, ctx: Arc<dyn BufferContextOps>| {
                Buffer::new(
                    renderer,
                    buf.physical_memory.clone(),
                    ctx,
                    0x1000,
                    0x2000,
                    BufferStage::None,
                    false,
                    &[buf],
                )
            };

        // Withdrawn before there was any such shader.
        let (buf, renderer, ctx) = make_test_buffer(0x1000, 0x1000);
        buf.expose_to_bda(&queue);
        assert!(buf.withdraw_from_bda());
        ctx.bda_write_epoch.store(1, Ordering::Release);
        assert!(buf.is_safe_to_evict());
        assert!(merge(&buf, renderer, ctx).is_safe_to_evict());

        // Within reach of one, no matter what happens to the buffer later on.
        let (buf, renderer, ctx) = make_test_buffer(0x1000, 0x1000);
        buf.expose_to_bda(&queue);
        ctx.bda_write_epoch.store(1, Ordering::Release);
        assert!(!buf.is_safe_to_evict());
        assert!(!merge(&buf, renderer.clone(), ctx.clone()).is_safe_to_evict());
        assert!(buf.withdraw_from_bda());
        assert!(!buf.is_safe_to_evict());
        let merged = merge(&buf, renderer.clone(), ctx.clone());
        assert!(!merged.is_safe_to_evict());
        assert!(!merge(&merged, renderer, ctx).is_safe_to_evict());
    }

    #[test]
    fn exposed_without_bda_write_during_window_remains_evictable() {
        let queue = Arc::new(BdaDirtyQueue::default());
        let (buf, renderer, ctx) = make_test_buffer(0x1000, 0x1000);
        // Shaders wrote to other buffers before.
        ctx.bda_write_epoch.store(5, Ordering::Release);
        ctx.sync_number.store(7, Ordering::Relaxed);
        for _ in 0..2 {
            assert!(buf.expose_to_bda(&queue));
            assert!(buf.is_safe_to_evict());
            assert!(buf.withdraw_from_bda());
            assert!(buf.is_safe_to_evict());
            assert_eq!(buf.withdrawn_sync(), 0);
            // And do so while this one is out of reach.
            ctx.bda_write_epoch.fetch_add(1, Ordering::Release);
            assert!(buf.is_safe_to_evict());
        }

        // Unlike one that writes while it is exposed.
        assert!(buf.expose_to_bda(&queue));
        ctx.bda_write_epoch.fetch_add(1, Ordering::Release);
        assert!(!buf.is_safe_to_evict());
        assert!(buf.withdraw_from_bda());
        assert_eq!(buf.withdrawn_sync(), 7);
        ctx.sync_number.store(8, Ordering::Relaxed);
        assert!(buf.expose_to_bda(&queue));
        assert!(!buf.is_safe_to_evict(), "from before");
        assert!(buf.withdraw_from_bda());
        assert!(!buf.is_safe_to_evict());
        assert_eq!(buf.withdrawn_sync(), 7, "nobody wrote since");
        assert!(buf.is_safe_to_evict_ignoring_bda());

        // The copy to the buffer it is merged into comes later than that.
        let merged = Buffer::new(
            renderer,
            buf.physical_memory.clone(),
            ctx,
            0x1000,
            0x2000,
            BufferStage::None,
            false,
            &[&*buf],
        );
        assert!(!merged.is_safe_to_evict());
        assert_eq!(merged.withdrawn_sync(), 8);
    }

    #[test]
    fn bda_writes_from_before_another_exposure_are_remembered() {
        let queue = Arc::new(BdaDirtyQueue::default());
        let (buf, _renderer, ctx) = make_test_buffer(0x1000, 0x1000);
        let write = || ctx.bda_write_epoch.fetch_add(1, Ordering::Release);

        buf.expose_to_bda(&queue);
        assert!(!buf.may_have_bda_writes_since(0));
        write();
        assert!(buf.may_have_bda_writes_since(0));
        buf.withdraw_from_bda();
        write();
        assert!(buf.may_have_bda_writes_since(0));
        assert!(!buf.may_have_bda_writes_since(1), "out of reach");

        buf.expose_to_bda(&queue);
        assert!(buf.may_have_bda_writes_since(0));
        assert!(!buf.may_have_bda_writes_since(1));
        write();
        assert!(buf.may_have_bda_writes_since(1));
        assert!(buf.may_have_bda_writes_since(2));
        assert!(!buf.may_have_bda_writes_since(3));
        // As of earlier epochs.
        assert!(buf.may_have_bda_writes_since_at(0, 1));
        assert!(!buf.may_have_bda_writes_since_at(1, 2));
        assert!(!buf.may_have_bda_writes_since_at(0, 0));
    }

    #[test]
    fn compacting_the_bda_queue_forgets_only_buffers_that_are_gone() {
        let queue = Arc::new(BdaDirtyQueue::default());
        let (kept, _renderer, _ctx) = make_test_buffer(0x1000, 0x1000);
        let (gone, _renderer, _ctx) = make_test_buffer(0x1000, 0x1000);
        kept.expose_to_bda(&queue);
        gone.expose_to_bda(&queue);
        queue.compact_tracked();
        assert_eq!(queue.tracked_len(), 2);
        drop(gone);
        assert_eq!(queue.tracked_len(), 2);
        queue.compact_tracked();
        assert_eq!(queue.tracked_len(), 1);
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
    fn only_pure_uniform_buffers_are_updated_inline() {
        let uploads = |prepare: &dyn Fn(&Buffer)| {
            let (buf, renderer, _ctx) = make_test_buffer(0x1000, 0x1000);
            buf.synchronize_memory(0x1000, 0x1000);
            buf.mark_bound_kind(BOUND_KIND_UBO);
            prepare(&buf);
            let before = renderer.set_data_calls.load(Ordering::Relaxed);
            buf.force_dirty_ubo_inline(0x1010, 4);
            // Shaders must not take it from guest memory instead.
            assert!(buf.has_gpu_divergence());
            buf.sync_inline_dirty_only(0x1000, 0x1000);
            (
                renderer.set_data_calls.load(Ordering::Relaxed) - before,
                renderer.ubo_inline_calls.load(Ordering::Relaxed),
            )
        };
        assert_eq!(uploads(&|_| {}), (1, 1));
        assert_eq!(uploads(&|buf| assert!(buf.mark_gpu_divergent())), (1, 1));
        let queue = Arc::new(BdaDirtyQueue::default());
        assert_eq!(uploads(&|buf| assert!(buf.expose_to_bda(&queue))), (1, 1));

        // Anything else that is bound, or written.
        assert_eq!(uploads(&|buf| buf.mark_bound_kind(BOUND_KIND_SSBO)), (1, 0));
        assert_eq!(uploads(&|buf| buf.force_dirty(0x1010, 4)), (1, 0));
        assert_eq!(
            uploads(&|buf| buf.signal_modified(0x1800, 0x10, BufferStage::Compute)),
            (1, 0)
        );
        // For good, even once there is nothing left of it.
        assert_eq!(
            uploads(&|buf| {
                buf.signal_modified(0x1800, 0x10, BufferStage::Compute);
                buf.clear_modified(0x1000, 0x1000);
            }),
            (1, 0)
        );
    }

    #[test]
    fn merged_buffers_are_only_updated_inline_if_all_parts_were() {
        let ubo_inline_calls = |prepare: &dyn Fn(&Buffer)| {
            let f = DeviceBackedFixture::new(0x2000);
            f.buf.mark_bound_kind(BOUND_KIND_UBO);
            f.buf.force_dirty_ubo_inline(0x1010, 4);
            prepare(&f.buf);
            let merged = Buffer::new(
                f.renderer.clone(),
                f.phys.clone(),
                f.ctx.clone(),
                0x1000,
                0x4000,
                BufferStage::None,
                false,
                &[&*f.buf],
            );
            merged.synchronize_memory(0x1000, 0x4000);
            merged.mark_bound_kind(BOUND_KIND_UBO);
            let before = f.renderer.ubo_inline_calls.load(Ordering::Relaxed);
            merged.force_dirty_ubo_inline(0x3010, 4);
            merged.sync_inline_dirty_only(0x3000, 0x1000);
            assert!(merged.has_gpu_divergence());
            f.renderer.ubo_inline_calls.load(Ordering::Relaxed) - before
        };
        assert_eq!(ubo_inline_calls(&|_| {}), 1);
        assert_eq!(ubo_inline_calls(&|buf| buf.force_dirty(0x1010, 4)), 0);
        assert_eq!(
            ubo_inline_calls(&|buf| buf.mark_bound_kind(BOUND_KIND_SSBO)),
            0
        );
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

    /// A triple-buffered ring buffer is checked hundreds of times between two writes to
    /// the same page, which only counts as often if the tracking knows about frames.
    #[test]
    fn touching_any_buffer_reports_the_frame_to_the_tracking_of_all() {
        const SLOTS: u64 = 3;
        const CHECKS_PER_FRAME: i32 = 100;

        // Sizes of the buffer that is touched: with one handle, and with one per page.
        for touched_size in [None, Some(0x1000), Some(0x2000)] {
            let phys = Arc::new(PhysicalMemory::new(Box::new(MockCpuMemory::new(0x10000))));
            let ctx = Arc::new(MockContextOps::new());
            let renderer = Arc::new(MockRendererOps::new());
            let make_buffer = |address, size| {
                Buffer::new(
                    renderer.clone(),
                    phys.clone(),
                    ctx.clone(),
                    address,
                    size,
                    BufferStage::None,
                    false,
                    &[],
                )
            };
            let ring = make_buffer(0x1000, SLOTS * 0x1000);
            let touched = touched_size.map(|size| make_buffer(0x8000, size));
            let check = || {
                ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
                ring.synchronize_memory(0x1000, SLOTS * 0x1000);
            };
            check();

            for frame in 1..=SLOTS * 6 {
                ctx.frame_number.store(frame, Ordering::Relaxed);
                if let Some(ref touched) = touched {
                    touched.touch_used_frame(frame);
                    assert_eq!(touched.last_used_frame(), frame);
                }
                let address = 0x1000 + frame % SLOTS * 0x1000;
                phys.cpu_memory()
                    .signal_memory_tracking(address, 4, true, false, None);
                for _ in 0..CHECKS_PER_FRAME {
                    check();
                }
            }
            let tracking = ring.memory_tracking_granular.as_ref().unwrap();
            let volatile = tracking.handles().iter().filter(|h| h.is_volatile());
            let expected = if touched.is_some() { SLOTS } else { 0 };
            assert_eq!(volatile.count() as u64, expected, "{touched_size:x?}");
        }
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

        // Non-BDA-exposed buffers cannot be written through BDA, so bumping
        // `bda_write_epoch` must keep cached volatile hashes intact.
        ctx.bda_write_epoch.fetch_add(1, Ordering::Relaxed);
        ctx.sequence_number.store(seq, Ordering::Relaxed);
        buf.synchronize_memory(0x1000, 0x2000);
        seq += 1;
        assert_eq!(
            renderer.set_data_calls.load(Ordering::Relaxed),
            calls_after_baseline + 1,
            "non-BDA-exposed buffer must keep volatile page hashes across bda_write_epoch bumps"
        );

        // Once exposed to BDA, bumping `bda_write_epoch` must invalidate cached
        // volatile hashes even when guest RAM bytes did not change.
        let bda_queue = Arc::new(BdaDirtyQueue::default());
        assert!(buf.expose_to_bda(&bda_queue));
        ctx.bda_write_epoch.fetch_add(1, Ordering::Relaxed);
        ctx.sequence_number.store(seq, Ordering::Relaxed);
        buf.synchronize_memory(0x1000, 0x2000);
        assert_eq!(
            renderer.set_data_calls.load(Ordering::Relaxed),
            calls_after_baseline + 2,
            "bda_write_epoch advance must invalidate volatile page hashes on BDA-exposed buffers"
        );
    }

    /// Buffer at `0x1000` that is synchronized, with the hashes of its pages taken.
    struct HashedFixture {
        buf: Arc<Buffer>,
        renderer: Arc<MockRendererOps>,
        phys: Arc<PhysicalMemory>,
        ctx: Arc<MockContextOps>,
        spans_read: Arc<AtomicU64>,
        bytes_read: Arc<AtomicU64>,
        has_backing: Arc<AtomicBool>,
        reprotects: Arc<AtomicU64>,
        on_reprotect: ReprotectHook,
        size: u64,
    }

    impl HashedFixture {
        /// All pages were written often enough to become volatile.
        fn volatile(size: u64) -> Self {
            let fixture = Self::new(size, 8);
            assert!((0..size / PAGE_SIZE).all(|page| fixture.is_volatile(page as usize)));
            fixture.restart_unchanged_checks();
            fixture.spans_read.store(0, Ordering::Relaxed);
            fixture
        }

        fn new(size: u64, writes: usize) -> Self {
            let renderer = Arc::new(MockRendererOps::new());
            let cpu_mem = MockCpuMemory::new(0x2000 + size as usize);
            // Different for each page, so that none is uploaded in place of another.
            for page in 0..size / PAGE_SIZE {
                cpu_mem.write_data(
                    0x1000 + page * PAGE_SIZE,
                    &[(page as u8).wrapping_add(1); 0x1000],
                );
            }
            let spans_read = Arc::clone(&cpu_mem.spans_read);
            let bytes_read = Arc::clone(&cpu_mem.bytes_read);
            let has_backing = Arc::clone(&cpu_mem.has_backing);
            let reprotects = Arc::clone(&cpu_mem.reprotects);
            let on_reprotect = Arc::clone(&cpu_mem.on_reprotect);
            cpu_mem.guest_faults.store(true, Ordering::Relaxed);
            let phys = Arc::new(PhysicalMemory::new(Box::new(cpu_mem)));
            let ctx = Arc::new(MockContextOps::new());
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
            let fixture = Self {
                buf,
                renderer,
                phys,
                ctx,
                spans_read,
                bytes_read,
                has_backing,
                reprotects,
                on_reprotect,
                size,
            };
            for _ in 0..writes {
                fixture.fault(0x1000, size);
                fixture.next_sequence();
                fixture.buf.synchronize_memory(0x1000, size);
            }
            fixture
        }

        /// Keep volatile pages from being write-tracked again for now.
        fn restart_unchanged_checks(&self) {
            for page in &mut self.buf.volatile_page_hashes.lock().history {
                page.start_over();
            }
        }

        /// The guest runs into the write protection of a range.
        fn fault(&self, address: u64, size: u64) {
            self.phys
                .cpu_memory()
                .signal_memory_tracking(address, size, true, false, None);
        }

        /// Start another sequence, which is also in the next frame.
        fn next_sequence(&self) {
            self.ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
            self.ctx.frame_number.fetch_add(1, Ordering::Relaxed);
        }

        /// A shader writes through device addresses, and another one is up next.
        fn dispatch_bda_write(&self) {
            self.ctx.bda_write_epoch.fetch_add(1, Ordering::Relaxed);
            self.next_sequence();
        }

        /// Same, but without a new frame.
        fn dispatch_bda_write_in_same_frame(&self) {
            self.ctx.bda_write_epoch.fetch_add(1, Ordering::Relaxed);
            self.ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        }

        /// Number of uploads made by `action`.
        fn uploads(&self, action: impl FnOnce(&Buffer)) -> u64 {
            let before = self.renderer.set_data_calls.load(Ordering::Relaxed);
            action(&self.buf);
            self.renderer.set_data_calls.load(Ordering::Relaxed) - before
        }

        fn host_data(&self, offset: i32, size: i32) -> Vec<u8> {
            self.renderer
                .get_buffer_data(self.buf.handle(), offset, size)
        }

        /// Change the last byte of every page, and check them until they are one
        /// check short of being write-tracked again.
        fn almost_settle(&self) {
            for page in 1..=self.size / PAGE_SIZE {
                self.phys
                    .write_untracked(0x0FFF + page * PAGE_SIZE, &[0x77]);
            }
            self.dispatch_bda_write();
            assert_eq!(self.uploads(Buffer::synchronize_bda_memory), 1);
            let settle_frames =
                DEMOTE_AFTER_UNCHANGED_FRAMES.max(u16::from(DEMOTE_AFTER_UNCHANGED_CHECKS));
            for _ in 1..settle_frames {
                self.dispatch_bda_write();
                assert_eq!(self.uploads(Buffer::synchronize_bda_memory), 0);
            }
            assert!((0..self.size / PAGE_SIZE).all(|page| self.is_volatile(page as usize)));
        }

        fn is_volatile(&self, page: usize) -> bool {
            self.buf.page_handle(page).unwrap().is_volatile()
        }

        /// Write to a page on the guest CPU, which only faults if it is protected.
        fn guest_write(&self, address: u64, data: &[u8]) {
            let page = ((address - 0x1000) / PAGE_SIZE) as usize;
            let permission = self.buf.page_handle(page).unwrap().required_permission();
            if permission != MemoryPermission::READ_WRITE {
                self.fault(address, data.len() as u64);
            }
            self.phys.write_untracked(address, data);
        }

        /// Let shaders reach the buffer by its address. It has been searched since.
        fn expose(&self) -> Arc<BdaDirtyQueue> {
            let queue = Arc::new(BdaDirtyQueue::default());
            assert!(self.buf.expose_to_bda(&queue));
            self.next_sequence();
            self.search(&queue);
            queue
        }

        /// Search for guest writes like `BufferCache::synchronize_bda_buffers` does.
        fn search(&self, queue: &BdaDirtyQueue) {
            queue.sync_tracked(self.ctx.sequence_number());
            queue.drain();
        }

        fn is_pinned(&self, page: usize) -> bool {
            let hashes = self.buf.volatile_page_hashes.lock();
            hashes.history.get(page).is_some_and(|page| page.pinned)
        }

        fn has_pending_sync(&self) -> bool {
            let ctx_seq = self.ctx.sequence_number();
            self.buf.has_pending_cpu_sync_for_seq(ctx_seq)
        }
    }

    #[test]
    fn bda_sync_skips_unchanged_volatile_pages_after_bda_writes() {
        let f = HashedFixture::volatile(0x2000);
        let _queue = f.expose();

        // Written by the shader, unknown to anyone else.
        f.renderer
            .set_buffer_data(f.buf.handle(), 0x10, &[0xEE; 0x10]);
        for _ in 0..2 {
            f.dispatch_bda_write();
            assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 0);
        }
        assert_eq!(f.host_data(0x10, 0x10), [0xEE; 0x10]);

        // What the guest writes is still noticed, once, and only in its own page.
        f.phys.write_untracked(0x2005, &[0x99]);
        f.dispatch_bda_write();
        assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 1);
        assert_eq!(f.host_data(0x1004, 3), [2, 0x99, 2]);
        assert_eq!(f.host_data(0x10, 0x10), [0xEE; 0x10]);
        f.dispatch_bda_write();
        assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 0);

        // An explicit synchronization keeps making sure of all pages.
        f.next_sequence();
        assert_eq!(f.uploads(|buf| buf.synchronize_memory(0x1000, f.size)), 1);
        assert_eq!(f.host_data(0x10, 0x10), [1; 0x10]);
    }

    #[test]
    fn unchanged_volatile_pages_are_neither_copied_nor_uploaded() {
        for has_backing in [true, false] {
            let f = HashedFixture::volatile(0x4000);
            f.has_backing.store(has_backing, Ordering::Relaxed);
            f.renderer.batches.lock().unwrap().clear();

            BUFFER_SYNC_SCRATCH.set(vec![0xCC; MAX_SYNC_SCRATCH_SIZE]);
            f.dispatch_bda_write();
            assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 0);
            let is_untouched =
                BUFFER_SYNC_SCRATCH.with_borrow(|scratch| scratch.iter().all(|&byte| byte == 0xCC));
            assert_eq!(is_untouched, has_backing, "can be compared in place");
            assert_eq!(
                *f.renderer.batches.lock().unwrap(),
                Vec::<Vec<(i32, usize)>>::new()
            );

            // Those that did change are uploaded together. The guest is not even done with
            // one of them.
            f.phys.write_untracked(0x1005, &[0x91]);
            f.phys.write_untracked(0x3005, &[0x93]);
            let phys = Arc::clone(&f.phys);
            *f.renderer.on_upload.lock().unwrap() =
                Some(Box::new(move || phys.write_untracked(0x1005, &[0x92])));
            f.dispatch_bda_write();
            assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 2);
            assert_eq!(
                *f.renderer.batches.lock().unwrap(),
                [[(0, 0x1000), (0x2000, 0x1000)]]
            );
            assert_eq!(f.host_data(4, 3), [1, 0x91, 1]);
            assert_eq!(f.host_data(0x2004, 3), [3, 0x93, 3]);

            // The hash is that of what was uploaded, so the rest is not missed.
            f.dispatch_bda_write();
            assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 1);
            assert_eq!(f.host_data(4, 3), [1, 0x92, 1]);
            f.dispatch_bda_write();
            assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 0);
        }
    }

    #[test]
    fn bda_sync_checks_large_volatile_spans_in_chunks() {
        let f = HashedFixture::volatile(0xA_0000);
        assert!(f.size > 512 * 1024);
        assert_eq!(f.host_data(0x9_F000, 1), [0xA0]);

        f.dispatch_bda_write();
        assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 0);

        // In the first, the second and the last chunk.
        for (offset, value) in [(0x3_F123, 0xF1), (0x4_0000, 0xF2), (0x9_FFFF, 0xF3)] {
            f.restart_unchanged_checks();
            f.phys.write_untracked(0x1000 + offset, &[value]);
            f.dispatch_bda_write();
            assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 1);
            assert_eq!(f.host_data(offset as i32, 1), [value]);
            f.dispatch_bda_write();
            assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 0);
        }
        // Those would allocate memory for the whole span.
        assert_eq!(f.spans_read.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn chunks_of_unaligned_spans_end_at_page_boundaries() {
        let f = HashedFixture::volatile(0xA_0000);
        let (start, size) = (0x1010, f.size - 0x10);
        let pages = (f.size / PAGE_SIZE) as u32;
        let mut findings = PageFindings::default();
        // The first page is only seen in part, so it is always uploaded.
        for has_backing in [false, false, true] {
            f.has_backing.store(has_backing, Ordering::Relaxed);
            assert_eq!(
                f.buf
                    .load_region_hashed_inner(start, size, false, true, true, None, &mut findings),
                (pages - 1, pages)
            );
        }
    }

    #[test]
    fn bda_sync_uploads_faulted_pages_even_if_rewritten_with_the_same() {
        let f = HashedFixture::new(0x2000, 1);
        let _queue = f.expose();
        let granular = f.buf.memory_tracking_granular.as_ref().unwrap();
        assert!(!granular.handles()[0].is_volatile());

        // A shader increments a counter that the guest then resets to its old value.
        f.renderer.set_buffer_data(f.buf.handle(), 0, &[0xEE; 4]);
        f.fault(0x1000, 4);
        f.dispatch_bda_write();
        assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 1);
        assert_eq!(f.host_data(0, 4), [1; 4]);
    }

    #[test]
    fn syncing_part_of_a_buffer_for_bda_keeps_the_hashes_of_the_rest() {
        let f = HashedFixture::volatile(0x4000);
        f.buf.had_bda_write_exposure.store(true, Ordering::Release);
        f.renderer
            .set_buffer_data(f.buf.handle(), 0, &[0xEE; 0x4000]);

        // Written with what it held before, which has to replace the shader's data.
        f.dispatch_bda_write();
        assert_eq!(
            f.uploads(|_| Buffer::synchronize_bda_written_ranges(&[(f.buf.clone(), 0x2010, 4)])),
            1
        );
        assert_eq!(f.host_data(0x1010, 4), [2; 4]);

        // Drained from the queue after it was exposed.
        let queue = Arc::new(BdaDirtyQueue::default());
        assert!(f.buf.expose_to_bda(&queue));
        f.dispatch_bda_write();
        assert_eq!(f.uploads(|_| queue.drain()), 0);

        f.dispatch_bda_write();
        assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 0);
        for page in [0, 2, 3] {
            assert_eq!(f.host_data(page * 0x1000, 4), [0xEE; 4]);
        }
    }

    #[test]
    fn bda_writes_invalidate_only_the_hashes_of_synchronized_pages() {
        let f = HashedFixture::volatile(0x4000);
        let _queue = f.expose();
        f.renderer
            .set_buffer_data(f.buf.handle(), 0, &[0xEE; 0x4000]);

        // A draw binds a small part of the buffer after a shader wrote to it.
        f.dispatch_bda_write();
        assert_eq!(f.uploads(|buf| buf.synchronize_memory(0x2010, 0x100)), 1);
        assert_eq!(f.host_data(0x1000, 0x1000), [2; 0x1000]);

        // The hashes of the other pages still tell that the guest changed nothing.
        f.next_sequence();
        assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 0);
        for page in [0, 2, 3] {
            assert_eq!(f.host_data(page * 0x1000, 0x1000), [0xEE; 0x1000]);
        }

        // That did not make them current for draws, unlike the page uploaded above.
        f.next_sequence();
        assert_eq!(f.uploads(|buf| buf.synchronize_memory(0x2010, 0x100)), 0);
        assert_eq!(f.uploads(|buf| buf.synchronize_memory(0x3010, 0x100)), 1);
        assert_eq!(f.host_data(0x2000, 0x1000), [3; 0x1000]);
    }

    #[test]
    fn pages_are_checked_and_uploaded_from_the_same_copy() {
        let f = HashedFixture::volatile(0xA_0000);
        f.has_backing.store(true, Ordering::Relaxed);
        f.bytes_read.store(0, Ordering::Relaxed);

        f.dispatch_bda_write();
        assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 0);
        assert_eq!(f.bytes_read.load(Ordering::Relaxed), 0);

        // The last page of the first chunk, two in the middle, and the very last one.
        for offset in [0x3_FFFF, 0x4_5000, 0x4_6000, 0x9_FFFF] {
            f.phys.write_untracked(0x1000 + offset, &[0xF1]);
        }
        f.dispatch_bda_write();
        assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 3);
        for offset in [0x3_FFFF, 0x4_5000, 0x4_6000, 0x9_FFFF] {
            assert_eq!(f.host_data(offset, 1), [0xF1]);
        }

        f.dispatch_bda_write();
        assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 0);
        assert_eq!(
            f.bytes_read.load(Ordering::Relaxed),
            0,
            "only read in place"
        );
    }

    #[test]
    fn runs_of_changed_pages_longer_than_the_scratch_buffer_are_uploaded_whole() {
        for has_backing in [false, true] {
            let f = HashedFixture::volatile(2 * MAX_SYNC_SCRATCH_SIZE as u64 + 0x3000);
            f.has_backing.store(has_backing, Ordering::Relaxed);
            // All pages but the second one.
            let pages = f.size / PAGE_SIZE;
            for page in (0..pages).filter(|&page| page != 1) {
                f.phys
                    .write_untracked(0x1004 + page * PAGE_SIZE, &[0xA0 ^ page as u8]);
            }
            f.dispatch_bda_write();
            assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 4);
            let guest = f.phys.get_span(0x1000, f.size as usize, false);
            assert!(f.host_data(0, f.size as i32) == guest);

            f.dispatch_bda_write();
            assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 0);
        }
    }

    #[test]
    fn settled_volatile_pages_are_write_tracked_again() {
        for has_backing in [false, true] {
            let f = HashedFixture::volatile(0x4000);
            f.has_backing.store(has_backing, Ordering::Relaxed);
            f.almost_settle();
            f.dispatch_bda_write();
            assert!(f.has_pending_sync());

            assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 0);
            assert!((0..4).all(|page| !f.is_volatile(page)));

            // From now on, there is nothing to check.
            f.bytes_read.store(0, Ordering::Relaxed);
            f.dispatch_bda_write();
            assert!(!f.has_pending_sync());
            assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 0);
            assert_eq!(f.bytes_read.load(Ordering::Relaxed), 0);

            // Until the guest runs into the protection.
            f.phys.write_untracked(0x3004, &[0x99]);
            f.fault(0x3004, 1);
            f.next_sequence();
            assert!(f.has_pending_sync());
            assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 1);
            assert_eq!(f.host_data(0x2003, 3), [3, 0x99, 3]);
            f.next_sequence();
            assert!(!f.has_pending_sync());
        }
    }

    #[test]
    fn pages_that_change_now_and_then_stay_volatile() {
        let f = HashedFixture::volatile(0x3000);
        f.almost_settle();
        f.phys.write_untracked(0x2000, &[0x99]);
        let settle_frames =
            DEMOTE_AFTER_UNCHANGED_FRAMES.max(u16::from(DEMOTE_AFTER_UNCHANGED_CHECKS));
        for _ in 0..settle_frames {
            f.dispatch_bda_write();
            f.buf.synchronize_bda_memory();
            assert!(f.is_volatile(1));
        }
        assert!(!f.is_volatile(0) && !f.is_volatile(2));

        // It has been unchanged for as long as the others now.
        f.dispatch_bda_write();
        f.buf.synchronize_bda_memory();
        assert!(!f.is_volatile(1));
    }

    #[test]
    fn volatile_pages_are_demoted_after_unchanged_frames_rather_than_checks() {
        let f = HashedFixture::volatile(0x4000);
        // They have been unchanged for some frames already, so start over.
        for page in 1..=4 {
            f.phys.write_untracked(page * PAGE_SIZE, &[0x77]);
        }
        f.dispatch_bda_write();
        assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 1);

        for frame in 1..DEMOTE_AFTER_UNCHANGED_FRAMES {
            f.dispatch_bda_write();
            for _ in 0..2 * DEMOTE_AFTER_UNCHANGED_CHECKS {
                assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 0);
                f.dispatch_bda_write_in_same_frame();
            }
            assert!((0..4).all(|page| f.is_volatile(page)), "frame {frame}");
        }

        // The first check in the last frame settles it.
        f.dispatch_bda_write();
        assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 0);
        assert!((0..4).all(|page| !f.is_volatile(page)));
    }

    #[test]
    fn writes_racing_with_a_demotion_are_uploaded() {
        for has_backing in [false, true] {
            let f = HashedFixture::volatile(0x4000);
            f.has_backing.store(has_backing, Ordering::Relaxed);
            f.almost_settle();

            // After the check, but before a write would fault.
            let phys = Arc::clone(&f.phys);
            *f.on_reprotect.lock().unwrap() =
                Some(Box::new(move || phys.write_untracked(0x3004, &[0x99])));
            f.dispatch_bda_write();
            assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 1);
            assert!((0..4).all(|page| !f.is_volatile(page)));
            assert_eq!(f.host_data(0x2003, 3), [3, 0x99, 3]);

            f.next_sequence();
            assert!(!f.has_pending_sync());
        }
    }

    #[test]
    fn settled_pages_are_demoted_whether_or_not_they_are_uploaded() {
        let f = HashedFixture::volatile(0x4000);
        f.has_backing.store(true, Ordering::Relaxed);
        f.almost_settle();

        // A shader may have written to the first two since their last upload.
        f.buf.had_bda_write_exposure.store(true, Ordering::Release);
        f.dispatch_bda_write();
        f.buf.volatile_page_hashes.lock().bda_epochs[2..].fill(f.ctx.bda_write_epoch());
        assert_eq!(f.uploads(|buf| buf.synchronize_memory(0x1000, f.size)), 1);
        assert!((0..4).all(|page| !f.is_volatile(page)));
        assert!(!f.has_pending_sync());
    }

    #[test]
    fn content_hashes_of_bytes_and_words_agree() {
        // No two words, and thus no two parts of a block, are the same.
        // Cover short tails, 128-byte dual-accumulator boundaries, 4 KiB (512 words),
        // and multi-page (8 KiB / 16 KiB) inputs.
        let words: Vec<u64> = (1..=0x808u64)
            .map(|i| i.wrapping_mul(0xD6E8_FEB8_6659_FD93))
            .collect();
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let words: Vec<AtomicU64> = words
            .iter()
            .map(|word| AtomicU64::new(word.to_le()))
            .collect();

        let copy_and_hash = |words: &[AtomicU64]| {
            let mut copy = vec![0xCC; words.len() * 8];
            let hash = copy_and_hash_128(words, &mut copy);
            (copy, hash)
        };
        let copy_and_hash_scalar = |words: &[AtomicU64]| {
            let mut copy = vec![0xCC; words.len() * 8];
            let hash = copy_and_hash_128_scalar(words, &mut copy);
            (copy, hash)
        };
        for count in (0..=40).chain([0x1FF, 0x200, 0x201, 0x400, 0x401, 0x800, 0x808]) {
            let hash = hash_bytes_128(&bytes[..count * 8]);
            assert_eq!(
                hash,
                hash_bytes_128_scalar(&bytes[..count * 8]),
                "bytes SIMD vs scalar {count} words"
            );
            assert_eq!(
                hash_words_128_scalar(&words[..count]),
                hash,
                "words scalar {count} words"
            );
            let expected = (bytes[..count * 8].to_vec(), hash);
            assert_eq!(copy_and_hash(&words[..count]), expected, "{count} words");
            assert_eq!(
                copy_and_hash_scalar(&words[..count]),
                expected,
                "copy scalar {count} words"
            );
            assert_eq!(hash_words_128(&words[..count]), hash, "{count} words");
            #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
            if has_avx2() {
                // SAFETY: `has_avx2()` checked immediately above.
                unsafe {
                    assert_eq!(
                        hash_bytes_128_avx2(&bytes[..count * 8]),
                        hash,
                        "explicit avx2 bytes {count} words"
                    );
                    assert_eq!(
                        hash_words_128_avx2(&words[..count]),
                        hash,
                        "explicit avx2 words {count} words"
                    );
                    let mut avx_copy = vec![0xCC; count * 8];
                    assert_eq!(
                        copy_and_hash_128_avx2(&words[..count], &mut avx_copy),
                        hash,
                        "explicit avx2 copy {count} words"
                    );
                    assert_eq!(avx_copy, bytes[..count * 8]);
                }
            }
            // Wherever the copy is.
            for shift in 1..8 {
                let mut shifted = vec![0xCC; shift];
                shifted.extend_from_slice(&bytes[..count * 8]);
                assert_eq!(hash_bytes_128(&shifted[shift..]), hash, "{count} words");
            }
            // And wherever the words are.
            let end = words.len() - count;
            let last = &bytes[end * 8..];
            let expected = (last.to_vec(), hash_bytes_128(last));
            assert_eq!(copy_and_hash(&words[end..]), expected, "last {count} words");
        }
    }

    #[test]
    fn samples_of_bytes_and_words_agree_and_are_spread_out() {
        for blocks in [0, 1, 63, 64, 65, 100, 1000, 32_400] {
            let seen = std::cell::RefCell::new(Vec::new());
            sample_blocks_128(blocks * 64 + 5, |index| {
                seen.borrow_mut().push(index);
                [0; 8]
            });
            let seen = seen.into_inner();
            assert_eq!(seen.len(), blocks.min(SAMPLED_BLOCKS));
            assert!(seen.windows(2).all(|pair| pair[0] < pair[1]), "{blocks}");
            assert!(seen.iter().all(|&index| index < blocks), "{blocks}");
        }

        // Not all from the same column of a 2048x1024 picture.
        let columns = std::cell::RefCell::new(std::collections::HashSet::new());
        sample_blocks_128(2048 * 1024, |index| {
            columns.borrow_mut().insert(index % 32);
            [0; 8]
        });
        assert!(columns.into_inner().len() > 16);

        let words: Vec<u64> = (0..4096u64).map(|i| i.wrapping_mul(0x9E37_79B9)).collect();
        let mut bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let words: Vec<_> = words.iter().map(|w| AtomicU64::new(w.to_le())).collect();
        let sample = sample_words_128(&words);
        assert_eq!(sample, sample_bytes_128(&bytes));
        for byte in &mut bytes {
            *byte ^= 1;
        }
        assert_ne!(sample, sample_bytes_128(&bytes));
    }

    #[test]
    fn content_hashes_tell_lengths_bits_and_order_apart() {
        let mut seen = std::collections::HashSet::new();
        // Zeros past the end are not mistaken for the padding.
        let zeros = [0; 200];
        for len in 0..=zeros.len() {
            assert!(seen.insert(hash_bytes_128(&zeros[..len])), "{len} zeros");
        }

        // Three blocks and a tail that is not made of whole words.
        let mut bytes: Vec<u8> = (0..205u32).map(|i| (i * 73 + 5) as u8).collect();
        assert!(seen.insert(hash_bytes_128(&bytes)));
        for bit in 0..bytes.len() * 8 {
            bytes[bit / 8] ^= 1 << (bit % 8);
            assert!(seen.insert(hash_bytes_128(&bytes)), "bit {bit}");
            bytes[bit / 8] ^= 1 << (bit % 8);
        }
        for a in 0..25 {
            for b in 0..a {
                let mut swapped = bytes.clone();
                for i in 0..8 {
                    swapped.swap(a * 8 + i, b * 8 + i);
                }
                assert!(seen.insert(hash_bytes_128(&swapped)), "words {a} and {b}");
            }
        }
    }

    #[test]
    fn volatile_page_hashes_are_stored_and_removed_by_page() {
        let mut hashes = VolatilePageHashes::default();
        // Nothing to remove before the first one is stored.
        hashes.remove(0, 7);
        assert_eq!((hashes.hashes.len(), hashes.stored), (0, 0));

        for index in [1, 2, 7, 7] {
            hashes.store(index, (0x1000, index as u64, 0), 0, 8);
        }
        assert_eq!((hashes.hashes.len(), hashes.stored), (8, 3));
        hashes.remove(2, 6);
        assert_eq!(hashes.stored, 2);
        assert_eq!(hashes.hashes[2], NO_PAGE_HASH);
        assert_eq!(hashes.hashes[7], (0x1000, 7, 0));
        hashes.remove(7, 20);
        assert_eq!(hashes.stored, 1);
        assert!(hashes.has_any(0, 7) && hashes.has_any(1, 1));
        assert!(!hashes.has_any(2, 100) && !hashes.has_any(8, 9));
        hashes.clear();
        assert_eq!((hashes.hashes, hashes.stored), (vec![NO_PAGE_HASH; 8], 0));
    }

    #[test]
    fn forgotten_page_hashes_start_over_with_unchanged_checks() {
        let mut hashes = VolatilePageHashes::default();
        hashes.store(1, (0x1000, 1, 0), 0, 4);
        let settle_frames =
            DEMOTE_AFTER_UNCHANGED_FRAMES.max(u16::from(DEMOTE_AFTER_UNCHANGED_CHECKS));
        let mut frames = (u32::MAX - 8..=u32::MAX).chain(0..u32::from(settle_frames) * 4);
        let mut check_in_next_frame = |hashes: &mut VolatilePageHashes| {
            hashes.count_check(1, true, frames.next().unwrap(), false)
        };
        for _ in 1..settle_frames {
            assert!(!check_in_next_frame(&mut hashes));
        }
        hashes.remove(0, 3);
        hashes.store(1, (0x1000, 1, 0), 0, 4);

        // Due after the last one, and again after as many if nothing came of it.
        for _ in 0..2 {
            for _ in 1..settle_frames {
                assert!(!check_in_next_frame(&mut hashes));
            }
            assert!(check_in_next_frame(&mut hashes));
        }
    }

    #[test]
    fn unchanged_checks_count_once_per_frame_but_changes_always() {
        const LAST: u32 = DEMOTE_AFTER_UNCHANGED_FRAMES as u32 - 1;
        let mut hashes = VolatilePageHashes::default();
        hashes.store(1, (0x1000, 1, 0), 0, 4);
        for frame in 0..LAST {
            for _ in 0..100 {
                assert!(!hashes.count_check(1, true, frame, false));
            }
        }
        // Even one that comes after an unchanged check of the same frame.
        assert!(!hashes.count_check(1, false, LAST - 1, false));
        assert!(!hashes.count_check(1, true, LAST - 1, false));

        // More than enough checks, but not until the last frame.
        for frame in LAST..2 * LAST {
            for _ in 0..DEMOTE_AFTER_UNCHANGED_CHECKS {
                assert!(!hashes.count_check(1, true, frame, false));
            }
        }
        assert!(hashes.count_check(1, true, 2 * LAST, false));

        // Frames without a check do not count, no matter how many there are.
        for frame in [2 * LAST, 100 * LAST] {
            for _ in 0..DEMOTE_AFTER_UNCHANGED_CHECKS {
                assert!(!hashes.count_check(1, true, frame, false));
            }
        }

        // A write to the page while it is write-tracked is a change as well.
        for frame in 0..2 * LAST {
            assert!(!hashes.count_write(1, false, frame));
            for _ in 0..DEMOTE_AFTER_UNCHANGED_CHECKS {
                assert!(!hashes.count_check(1, true, frame, false));
            }
        }
    }

    #[test]
    fn pages_only_settle_after_a_number_of_frames() {
        let f = HashedFixture::volatile(0x2000);
        let check = || {
            f.dispatch_bda_write_in_same_frame();
            f.buf.synchronize_bda_memory();
        };
        // Bound over and over again, and written once in every other frame.
        // `frame = 0` starts on the same frame as `volatile()`'s last check, so
        // `+ 2` advances `> DEMOTE_AFTER_UNCHANGED_FRAMES` distinct frames for
        // page 1 while still leaving page 0's last write two frames ago.
        for frame in 0..DEMOTE_AFTER_UNCHANGED_FRAMES + 2 {
            if frame % 2 == 0 {
                f.guest_write(0x1000, &[frame as u8]);
            }
            (0..20).for_each(|_| check());
            assert!(f.is_volatile(0), "frame {frame}");
            assert_eq!(f.host_data(0, 1), [(frame / 2 * 2) as u8]);
            f.ctx.frame_number.fetch_add(1, Ordering::Relaxed);
        }
        assert!(!f.is_volatile(1), "never written");

        // The last write was two frames ago.
        for _ in 2..DEMOTE_AFTER_UNCHANGED_FRAMES {
            (0..20).for_each(|_| check());
            assert!(f.is_volatile(0));
            f.ctx.frame_number.fetch_add(1, Ordering::Relaxed);
        }
        check();
        assert!(!f.is_volatile(0));
    }

    #[test]
    fn exposed_pages_settle_after_fewer_frames_the_more_they_are_checked() {
        for (checks_per_frame, hasty_demotions, frames) in [
            (1, 0, 8),
            (1, 1, 16),
            (1, 2, 16),
            (2, 0, 8),
            (2, 1, 8),
            (2, 2, 8),
            (3, 0, 6),
            (3, 1, 6),
            (8, 0, 6),
            (8, 2, 6),
            (100, 0, 6),
            (100, 2, 6),
        ] {
            let mut hashes = VolatilePageHashes::default();
            hashes.store(1, (0x1000, 1, 0), 0, 4);
            hashes.history[1].hasty_demotions = hasty_demotions;
            let mut settles_in = |frame: u32| {
                (0..checks_per_frame).any(|_| hashes.count_check(1, true, frame, true))
            };
            assert_eq!(
                (1..100).find(|&frame| settles_in(frame)),
                Some(frames),
                "{checks_per_frame} {hasty_demotions}"
            );
        }
    }

    #[test]
    fn pages_that_are_written_again_too_soon_stay_volatile_for_longer() {
        // Unless there are so many checks that a few frames of them cost more than faults.
        for (is_exposed, checks_per_frame, frames_to_settle, pays_off_after) in [
            (
                false,
                6,
                [
                    DEMOTE_AFTER_UNCHANGED_FRAMES,
                    DEMOTE_AFTER_UNCHANGED_FRAMES << 1,
                    DEMOTE_AFTER_UNCHANGED_FRAMES << 2,
                    DEMOTE_AFTER_UNCHANGED_FRAMES << 2,
                ],
                DEMOTION_PAYS_OFF_AFTER_FRAMES,
            ),
            (true, 1, [8, 16, 16, 16], BDA_DEMOTION_PAYS_OFF_AFTER_FRAMES),
            (true, 8, [6, 6, 6, 6], BDA_DEMOTION_PAYS_OFF_AFTER_FRAMES),
        ] {
            let f = HashedFixture::volatile(0x2000);
            let queue = is_exposed.then(|| f.expose());
            let check = || match queue {
                Some(ref queue) => f.search(queue),
                None => f.buf.synchronize_bda_memory(),
            };
            let next_frame = || {
                f.dispatch_bda_write();
                check();
                for _ in 1..checks_per_frame {
                    f.dispatch_bda_write_in_same_frame();
                    check();
                }
            };
            let frames_until_demoted = || {
                (1..=(DEMOTE_AFTER_UNCHANGED_FRAMES << MAX_HASTY_DEMOTIONS)).find(|_| {
                    next_frame();
                    !f.is_volatile(0)
                })
            };
            let write = |value: u8| {
                f.guest_write(0x1004, &[value]);
                next_frame();
                assert_eq!(f.host_data(4, 1), [value]);
            };

            write(0x80);
            for (value, frames) in (0x90..).zip(frames_to_settle) {
                assert!(f.is_volatile(0));
                assert_eq!(frames_until_demoted(), Some(frames));
                // The guest was not done with it.
                let before = f.reprotects.load(Ordering::Relaxed);
                write(value);
                assert!(!f.is_volatile(0), "write-tracked so far");
                write(value | 0x40);
                assert!(f.is_volatile(0));
                // Made writable, protected, and made writable for good.
                assert_eq!(f.reprotects.load(Ordering::Relaxed) - before, 3);
            }

            // Once it is left alone for long enough, everything starts over.
            assert_eq!(frames_until_demoted(), Some(frames_to_settle[3]));
            for _ in 0..pays_off_after {
                next_frame();
            }
            for value in 1..=8 {
                write(value);
            }
            assert!(f.is_volatile(0));
            assert_eq!(frames_until_demoted(), Some(frames_to_settle[0]));
        }
    }

    /// Every search has to compare what is volatile, so that a page which is written once
    /// in a while is only better off that way if there are not many of them, no matter
    /// which buffer they are for. Without searches, it is the frames that count, and so it
    /// is for a page that is written in every other frame or more often.
    #[test]
    fn exposed_pages_are_judged_by_the_searches_between_writes() {
        #[derive(Clone, Copy, Debug)]
        enum Exposure {
            Never,
            Always,
            Before,
        }

        for size in [0x1000, 0x2000] {
            let is_volatile_after = |exposure: Exposure, frames: u64, checks: u32| {
                let f = HashedFixture::new(size, 0);
                let queue = match exposure {
                    Exposure::Never => None,
                    Exposure::Always | Exposure::Before => Some(f.expose()),
                };
                if matches!(exposure, Exposure::Before) {
                    assert!(f.buf.withdraw_from_bda());
                }
                for value in 0..8 {
                    f.ctx.frame_number.fetch_add(frames, Ordering::Relaxed);
                    f.buf.touch_used_frame(f.ctx.frame_number());
                    f.guest_write(0x1004, &[value]);
                    for _ in 0..checks {
                        f.dispatch_bda_write_in_same_frame();
                        match queue {
                            Some(ref queue) if f.buf.is_bda_exposed() => f.search(queue),
                            _ => f.buf.synchronize_memory(0x1000, size),
                        }
                    }
                    assert_eq!(f.host_data(4, 1), [value]);
                }
                assert!(size == 0x1000 || !f.is_volatile(1), "never written");
                f.is_volatile(0)
            };
            // The first search finds the write, and the others are skipped.
            // Granular handles (`size > 0x1000`) track per-page consecutive
            // checks, so with only 1 search per write (0 skipped clean searches)
            // they still promote regardless of frame gap; single-page handles
            // and any cadence with `>= 2` searches stay write-tracked once
            // `frames >= BDA_INFREQUENT_FRAMES` (`6`), and within `< 6` frames
            // promote up to `64` searches (`63` skipped clean checks).
            let is_granular = size > 0x1000;
            for (frames, searches, volatile) in [
                (1, 1, true),
                (1, 100, true),
                (2, 100, true),
                (3, 100, false),
                (5, 1, true),
                (5, 64, true),
                (5, 65, false),
                (6, 1, is_granular),
                (6, 2, false),
                (20, 1, is_granular),
                (20, 2, false),
                (20, 64, false),
                (20, 65, false),
                (20, 100, false),
            ] {
                assert_eq!(
                    is_volatile_after(Exposure::Always, frames, searches),
                    volatile,
                    "size={size:#x}: {searches} searches in {frames} frames"
                );
            }
            for exposure in [Exposure::Never, Exposure::Before] {
                for checks in [1, 9, 100] {
                    assert!(
                        is_volatile_after(exposure, 1, checks),
                        "{exposure:?}, {checks} checks"
                    );
                }
            }
        }
    }

    #[test]
    fn comparing_with_guest_memory_reads_vram_in_large_chunks() {
        const SIZE: u64 = MAX_VRAM_COMPARE_CHUNK as u64 + 0x3000;
        const HOST_TWO_CHUNKS: u64 = MAX_SYNC_SCRATCH_SIZE as u64 + 0x2_0000;
        const HOST_MID_OFFSET: u64 = MAX_SYNC_SCRATCH_SIZE as u64 + 0x1_FFFF;
        const HOST_FULL_READS: u64 = SIZE.div_ceil(MAX_SYNC_SCRATCH_SIZE as u64);

        for (all_host_visible, size, reads) in [
            (false, 0x6_0000, 1),
            (false, SIZE, 2),
            (true, HOST_TWO_CHUNKS, 2),
            (true, SIZE, HOST_FULL_READS),
        ] {
            let renderer = Arc::new(MockRendererOps::new());
            renderer
                .all_host_visible
                .store(all_host_visible, Ordering::Relaxed);
            let synced_reads = Arc::new(AtomicU64::new(0));
            let counter = Arc::clone(&synced_reads);
            let hook: Box<dyn Fn() + Send + Sync> = Box::new(move || {
                counter.fetch_add(1, Ordering::Relaxed);
            });
            assert!(renderer.on_synced_read.set(hook).is_ok());
            let ctx = Arc::new(MockContextOps::new());
            ctx.backend_managed.store(true, Ordering::Relaxed);
            let memory = CountedMemory::new(0x1000 + SIZE as usize);
            let phys = &memory.phys;
            let pattern: Vec<u8> = (0..size).map(|i| (i ^ (i >> 12)) as u8).collect();
            phys.write_untracked(0x1000, &pattern);
            let buf = Buffer::new(
                renderer,
                Arc::clone(phys),
                ctx,
                0x1000,
                size,
                BufferStage::None,
                false,
                &[],
            );
            buf.synchronize_memory(0x1000, size);

            let compare = || {
                synced_reads.store(0, Ordering::Relaxed);
                memory.bytes_read.store(0, Ordering::Relaxed);
                let is_equal = buf.host_equals_guest_memory();
                (is_equal, synced_reads.load(Ordering::Relaxed))
            };
            for has_backing in [true, false] {
                memory.has_backing.store(has_backing, Ordering::Relaxed);
                assert_eq!(compare(), (true, reads));
                let copied = if has_backing { 0 } else { size };
                assert_eq!(memory.bytes_read.load(Ordering::Relaxed), copied);

                // Any byte counts, and nothing behind it has to be read.
                for (offset, reads) in [(0, 1), (HOST_MID_OFFSET, reads.min(2)), (size - 1, reads)]
                {
                    if !all_host_visible && offset == HOST_MID_OFFSET {
                        continue;
                    }
                    let original = pattern[offset as usize];
                    phys.write_untracked(0x1000 + offset, &[!original]);
                    assert_eq!(compare(), (false, reads), "{offset:#x}");
                    assert!(buf.is_known_to_differ_from_guest());
                    phys.write_untracked(0x1000 + offset, &[original]);
                }
            }
            // Same if the renderer fails to read it.
            buf.renderer.delete_buffer(buf.handle());
            assert!(!compare().0);
        }
    }

    #[test]
    fn recorded_writes_are_protected_at_once_before_they_are_uploaded() {
        let f = HashedFixture::new(0x1_0000, 1);
        let queue = f.expose();
        let addresses = [0x1010, 0x3020, 0x3F00, 0xF030];
        for address in addresses {
            f.guest_write(address, &[0x99; 4]);
        }

        // Before the pages are protected, a write to them is not reported anymore.
        let phys = Arc::clone(&f.phys);
        *f.on_reprotect.lock().unwrap() =
            Some(Box::new(move || phys.write_untracked(0xF034, &[0xAA; 4])));
        f.next_sequence();
        let written = addresses.map(|address| (Arc::clone(&f.buf), address, 4));
        let before = f.reprotects.load(Ordering::Relaxed);
        assert_eq!(
            f.uploads(|_| Buffer::synchronize_bda_written_ranges(&written)),
            3
        );
        assert_eq!(f.reprotects.load(Ordering::Relaxed) - before, 1);
        for address in addresses {
            assert_eq!(f.host_data((address - 0x1000) as i32, 4), [0x99; 4]);
        }
        assert_eq!(f.host_data(0xE034, 4), [0xAA; 4]);
        assert_eq!(f.uploads(|_| f.search(&queue)), 0);

        // Even if they hold what they held before, as a shader may have replaced it.
        f.renderer.set_buffer_data(f.buf.handle(), 0x10, &[0xEE; 4]);
        f.guest_write(0x1010, &[0x99; 4]);
        f.next_sequence();
        assert_eq!(
            f.uploads(|_| Buffer::synchronize_bda_written_ranges(&written)),
            1
        );
        assert_eq!(f.host_data(0x10, 4), [0x99; 4]);
    }

    #[test]
    fn small_volatile_buffers_are_compared_like_others() {
        for has_backing in [false, true] {
            let f = HashedFixture::volatile(0x1000);
            f.has_backing.store(has_backing, Ordering::Relaxed);
            assert!(f.buf.memory_tracking.is_some());

            // Written by a shader, which has to survive for as long as the guest does
            // not write to the page.
            f.buf.had_bda_write_exposure.store(true, Ordering::Release);
            f.renderer
                .set_buffer_data(f.buf.handle(), 0x10, &[0xEE; 0x10]);
            for _ in 0..2 {
                f.dispatch_bda_write();
                assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 0);
            }
            assert_eq!(f.host_data(0x10, 0x10), [0xEE; 0x10]);
            // Unless the caller cannot do without the guest's data.
            f.next_sequence();
            assert_eq!(f.uploads(|buf| buf.synchronize_memory(0x1000, 0x1000)), 1);
            assert_eq!(f.host_data(0x10, 0x10), [1; 0x10]);

            // Goes back to write tracking, without missing a write meanwhile.
            f.almost_settle();
            let phys = Arc::clone(&f.phys);
            *f.on_reprotect.lock().unwrap() =
                Some(Box::new(move || phys.write_untracked(0x1004, &[0x99])));
            f.dispatch_bda_write();
            assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 1);
            assert_eq!(f.host_data(3, 3), [1, 0x99, 1]);
            assert!(!f.is_volatile(0));
            f.dispatch_bda_write();
            assert!(!f.has_pending_sync());

            f.guest_write(0x1004, &[0x55]);
            f.next_sequence();
            assert!(f.has_pending_sync());
            assert_eq!(f.uploads(Buffer::synchronize_bda_memory), 1);
            assert_eq!(f.host_data(3, 3), [1, 0x55, 1]);
        }
    }

    #[test]
    fn bda_search_only_looks_at_buffers_with_dirty_pages() {
        for size in [0x1000, 0x3000] {
            let f = HashedFixture::new(size, 1);
            let queue = f.expose();
            let search = || {
                f.dispatch_bda_write();
                f.uploads(|_| f.search(&queue))
            };
            assert_eq!(queue.tracked_len(), 0);
            assert_eq!(search(), 0);

            // Written once.
            f.guest_write(0x1004, &[0x55]);
            assert_eq!(queue.tracked_len(), 1);
            f.guest_write(0x1008, &[0x55]);
            assert_eq!(queue.tracked_len(), 1, "listed already");
            assert_eq!(search(), 1);
            assert_eq!(f.host_data(4, 5), [0x55, 1, 1, 1, 0x55]);
            assert_eq!(queue.tracked_len(), 0);

            // Written all the time, so that it becomes volatile. There are no faults
            // anymore then, so it has to be looked at every time.
            for value in 2..10 {
                f.guest_write(0x1004, &[value]);
                assert_eq!(search(), 1);
                assert_eq!(f.host_data(4, 1), [value]);
            }
            assert!(f.is_volatile(0));
            let mut searches = 0;
            while queue.tracked_len() == 1 {
                assert_eq!(search(), 0);
                searches += 1;
            }
            assert_eq!(searches, BDA_DEMOTE_AFTER_UNCHANGED_FRAMES);
            assert!(!f.is_volatile(0));

            f.guest_write(0x1004, &[0x77]);
            assert_eq!(search(), 1);
            assert_eq!(f.host_data(4, 1), [0x77]);
            assert_eq!(queue.tracked_len(), 0);

            // Dropped once it is no longer reachable, and picked up again if it is.
            f.guest_write(0x1004, &[0x78]);
            assert!(f.buf.withdraw_from_bda());
            assert_eq!(search(), 0);
            assert_eq!(queue.tracked_len(), 0);
            assert!(f.buf.expose_to_bda(&queue));
            assert_eq!(search(), 1);
            assert_eq!(f.host_data(4, 1), [0x78]);
        }
    }

    /// All buffers are exposed ahead of a raw write, and most of them are clean.
    #[test]
    fn clean_exposed_buffer_never_enters_bda_dirty_queue_tracked() {
        for size in [0x1000, 0x3000] {
            let f = HashedFixture::new(size, 1);
            let queue = Arc::new(BdaDirtyQueue::default());
            let search = || {
                f.dispatch_bda_write();
                f.uploads(|_| f.search(&queue))
            };
            assert!(f.buf.expose_to_bda(&queue));
            for _ in 0..3 {
                assert_eq!(queue.tracked_len(), 0);
                assert!(!queue.has_pending());
                assert!(f.buf.bda_tracked_dirty.lock().is_empty());
                assert_eq!(search(), 0);
            }

            // Reported once it is not clean anymore.
            f.guest_write(0x1004, &[0x55]);
            assert_eq!(queue.tracked_len(), 1);
            assert_eq!(search(), 1);
            assert_eq!(f.host_data(3, 3), [1, 0x55, 1]);
            assert_eq!(queue.tracked_len(), 0);
            f.phys.write_untracked(0x1005, &[0x66]);
            f.buf.force_dirty(0x1005, 1);
            assert!(queue.has_pending());
            assert_eq!(search(), 1);
            assert_eq!(f.host_data(3, 3), [1, 0x55, 0x66]);

            // Or if it was not to begin with.
            let f = HashedFixture::new(size, 1);
            let queue = Arc::new(BdaDirtyQueue::default());
            f.guest_write(0x1004, &[0x77]);
            assert!(f.buf.expose_to_bda(&queue));
            assert_eq!(queue.tracked_len(), 1);
            assert!(queue.has_pending());
            f.dispatch_bda_write();
            assert_eq!(f.uploads(|_| f.search(&queue)), 1);
            assert_eq!(f.host_data(3, 3), [1, 0x77, 1]);
            assert_eq!(queue.tracked_len(), 0);
        }
    }

    #[test]
    fn find_bda_tracked_clears_bda_tracked_dirty_avoiding_double_scan() {
        for size in [0x1000, 0x3000] {
            let f = HashedFixture::new(size, 1);
            let queue = Arc::new(BdaDirtyQueue::default());
            f.guest_write(0x1004, &[0x55]);
            assert!(f.buf.expose_to_bda(&queue));
            assert_eq!(
                f.buf.bda_tracked_dirty.lock().as_slice(),
                &[(0x1000, 0x1000 + size)]
            );

            f.next_sequence();
            let sync_tracked = |_: &Buffer| queue.sync_tracked(f.ctx.sequence_number());
            assert_eq!(f.uploads(sync_tracked), 1);
            assert_eq!(f.host_data(4, 1), [0x55]);
            assert!(f.buf.bda_tracked_dirty.lock().is_empty());

            // Another look at the pages would find this one.
            f.guest_write(0x1004, &[0x66]);
            f.next_sequence();
            assert!(queue.has_pending());
            assert_eq!(f.uploads(|_| queue.drain()), 0);
            assert!(!queue.has_pending());
            assert_eq!(f.uploads(sync_tracked), 1);
            assert_eq!(f.host_data(4, 1), [0x66]);
        }
    }

    #[test]
    fn bda_parallel_copy_and_hash_uploads_active_volatile_and_partial_tail() {
        // 100 full 4 KiB pages (>= BDA_PREHASH_MIN_PAGES = 96) + 2 KiB trailing partial page.
        let size = 100 * PAGE_SIZE + 0x800;
        let f = HashedFixture::new(size, 8);
        let queue = f.expose();
        // Mark `volatile_changes_likely = true` AFTER `expose()` so `sync_tracked_batch`
        // takes the parallel CopyAndHash mode across `BdaHashPool` workers.
        f.buf.volatile_changes_likely.store(true, Ordering::Relaxed);

        // Modify scattered full pages and the trailing partial page.
        f.phys.write_untracked(0x1000 + 3 * PAGE_SIZE, &[0xA1; 64]);
        f.phys.write_untracked(0x1000 + 4 * PAGE_SIZE, &[0xA2; 64]);
        f.phys.write_untracked(0x1000 + 97 * PAGE_SIZE, &[0xB7; 64]);
        f.phys
            .write_untracked(0x1000 + 100 * PAGE_SIZE + 16, &[0xCC; 32]);

        f.next_sequence();
        f.search(&queue);
        assert_eq!(f.host_data((3 * PAGE_SIZE) as i32, 64), [0xA1; 64]);
        assert_eq!(f.host_data((4 * PAGE_SIZE) as i32, 64), [0xA2; 64]);
        assert_eq!(f.host_data((97 * PAGE_SIZE) as i32, 64), [0xB7; 64]);
        assert_eq!(f.host_data((100 * PAGE_SIZE + 16) as i32, 32), [0xCC; 32]);

        // Subsequent search with no writes uploads 0 bytes (stored hashes match!).
        f.next_sequence();
        assert_eq!(f.uploads(|_| f.search(&queue)), 0);
    }

    #[test]
    fn bda_zero_copy_owned_upload_recycles_arc_and_preserves_midrun_prehash() {
        // Part 1: Parallel copy-and-hash dispatches through
        // `set_buffer_data_batch_cpu_sync_owned` and recycles the same
        // `Arc<Vec<u8>>` allocation across consecutive searches once
        // `Arc::strong_count == 1`.
        let size = 100 * PAGE_SIZE;
        let f = HashedFixture::new(size, 8);
        let queue = f.expose();
        f.buf.volatile_changes_likely.store(true, Ordering::Relaxed);

        f.phys.write_untracked(0x1000 + 2 * PAGE_SIZE, &[0xD1; 64]);
        f.phys.write_untracked(0x1000 + 50 * PAGE_SIZE, &[0xD2; 64]);
        f.next_sequence();
        f.search(&queue);
        assert_eq!(f.host_data((2 * PAGE_SIZE) as i32, 64), [0xD1; 64]);
        assert_eq!(f.host_data((50 * PAGE_SIZE) as i32, 64), [0xD2; 64]);
        assert_eq!(f.renderer.owned_batch_calls.load(Ordering::Relaxed), 1);

        // Second search reuses the exact same `Arc<Vec<u8>>` pointer from `copy_buf_pool`.
        f.buf.volatile_changes_likely.store(true, Ordering::Relaxed);
        f.phys.write_untracked(0x1000 + 5 * PAGE_SIZE, &[0xE3; 64]);
        f.next_sequence();
        f.search(&queue);
        assert_eq!(f.host_data((5 * PAGE_SIZE) as i32, 64), [0xE3; 64]);
        assert_eq!(f.renderer.owned_batch_calls.load(Ordering::Relaxed), 2);
        let ptrs = f.renderer.owned_batch_ptrs.lock().unwrap().clone();
        assert_eq!(ptrs.len(), 2);
        assert_eq!(
            ptrs[0], ptrs[1],
            "copy_buf_pool must recycle the same Arc<Vec<u8>> when strong_count == 1"
        );

        // Part 2: `load_region_hashed_inner` must keep consuming pre-computed
        // `PrehashedRun` hashes even after `vh.are_changes_likely()` flips true
        // mid-run (tested on both `has_backing = false` and `has_backing = true`).
        for has_backing in [false, true] {
            let pages = 20usize;
            let f2 = HashedFixture::volatile(pages as u64 * PAGE_SIZE);
            f2.has_backing.store(has_backing, Ordering::Relaxed);

            // Capture original hashes before mutating pages 0..10.
            let orig_hashes: Vec<(u64, u64)> = {
                let vh = f2.buf.volatile_page_hashes.lock();
                (0..pages)
                    .map(|p| (vh.hashes[p].1, vh.hashes[p].2))
                    .collect()
            };

            // Mutate pages 0..12 (>= 3 * MAX_CHANGE_SCORE / 4 = 11) so `are_changes_likely()`
            // flips to `true` mid-run; leave pages 12..20 unchanged in guest RAM.
            for p in 0..12 {
                f2.phys
                    .write_untracked(0x1000 + p as u64 * PAGE_SIZE, &[0xF0 + p as u8; 16]);
            }
            // Also mutate page 12 in guest RAM AFTER constructing its matching
            // pre-hash (at page 12, `vh.change_score == 12 >= 11`, so
            // `vh.are_changes_likely()` is strictly `true`) to prove the
            // `has_backing = true` branch consulted `pre.get` instead of
            // falling back to `copy_and_hash_128`.
            if has_backing {
                f2.phys
                    .write_untracked(0x1000 + 12 * PAGE_SIZE, &[0x99; 16]);
            }

            let mut lo = Vec::with_capacity(pages);
            let mut hi = Vec::with_capacity(pages);
            let mut ok = Vec::with_capacity(pages);
            for p in 0..pages {
                let (h0, h1) = if p < 12 {
                    let bytes = f2
                        .phys
                        .get_span(0x1000 + p as u64 * PAGE_SIZE, 0x1000, false);
                    hash_bytes_128(&bytes)
                } else {
                    orig_hashes[p]
                };
                lo.push(AtomicU64::new(h0));
                hi.push(AtomicU64::new(h1));
                ok.push(AtomicU8::new(1));
            }
            let pre = PrehashedRun {
                start_addr: 0x1000,
                page_count: pages,
                lo: &lo,
                hi: &hi,
                ok: &ok,
                copied: None,
            };

            f2.bytes_read.store(0, Ordering::Relaxed);
            let mut findings = PageFindings::default();
            let (unchanged, checked) = f2.buf.load_region_hashed_inner(
                0x1000,
                pages as u64 * PAGE_SIZE,
                false,
                true,
                true,
                Some(pre),
                &mut findings,
            );
            assert_eq!((unchanged, checked), (8, 20));
            if has_backing {
                // Page 12 stayed at its original byte (13) because `pre.get`
                // skipped it while `are_changes_likely() == true`.
                assert_eq!(f2.host_data((12 * PAGE_SIZE) as i32, 4), [13; 4]);
            } else {
                // Only the 12 changed pages were read from guest RAM; pages 12..20
                // skipped via `pre.get` despite `are_changes_likely() == true`.
                assert_eq!(f2.bytes_read.load(Ordering::Relaxed), 12 * PAGE_SIZE);
            }
        }
    }

    #[test]
    fn bda_batched_demotion_prehashes_large_demotion_and_prunes_withdrawn_buffers() {
        // 70 volatile pages (>= BDA_DEMOTE_PREHASH_MIN_PAGES = 64) demoting together,
        // verifying parallel post-demotion pre-hashing catches a racing guest write.
        let pages = 70usize;
        let f = HashedFixture::volatile(pages as u64 * PAGE_SIZE);
        f.has_backing.store(true, Ordering::Relaxed);
        let queue = Arc::new(BdaDirtyQueue::default());
        assert!(f.buf.expose_to_bda(&queue));

        // Advance `BDA_DEMOTE_AFTER_UNCHANGED_FRAMES - 1` frames with no guest writes
        // so all 70 volatile pages are one frame short of demoting.
        for _ in 1..BDA_DEMOTE_AFTER_UNCHANGED_FRAMES {
            f.dispatch_bda_write();
            assert_eq!(f.uploads(|_| f.search(&queue)), 0);
        }
        assert!((0..pages).all(|p| f.is_volatile(p)));
        assert_eq!(queue.tracked_len(), 1);

        // Final frame triggers batched demotion + parallel post-demotion pre-hashing;
        // a racing guest write during OS reprotect must be detected and uploaded.
        let phys = Arc::clone(&f.phys);
        *f.on_reprotect.lock().unwrap() = Some(Box::new(move || {
            phys.write_untracked(0x1000 + 68 * PAGE_SIZE + 4, &[0x99]);
        }));
        f.dispatch_bda_write();
        assert_eq!(f.uploads(|_| f.search(&queue)), 1);
        assert!((0..pages).all(|p| !f.is_volatile(p)));
        assert_eq!(queue.tracked_len(), 0);
        assert_eq!(f.host_data((68 * PAGE_SIZE + 4) as i32, 1), [0x99]);

        // Withdrawn buffers sitting in `BdaDirtyQueue::tracked` are pruned early
        // during `sync_tracked` and have `bda_tracked_queued` cleared.
        f.guest_write(0x1000, &[0x5A]);
        assert!(f.buf.bda_tracked_queued.load(Ordering::Acquire));
        assert_eq!(queue.tracked_len(), 1);
        assert!(f.buf.withdraw_from_bda());
        f.next_sequence();
        assert_eq!(f.uploads(|_| f.search(&queue)), 0);
        assert!(!f.buf.bda_tracked_queued.load(Ordering::Acquire));
        assert_eq!(queue.tracked_len(), 0);
    }

    #[test]
    fn bda_batched_demotion_coalesces_reprotects_across_multiple_buffers() {
        let renderer = Arc::new(MockRendererOps::new());
        let cpu_mem = MockCpuMemory::new(0x10000);
        for page in 0..8_u64 {
            cpu_mem.write_data(0x1000 + page * PAGE_SIZE, &[page as u8 + 1; 0x1000]);
        }
        let reprotects = Arc::clone(&cpu_mem.reprotects);
        cpu_mem.guest_faults.store(true, Ordering::Relaxed);
        let phys = Arc::new(PhysicalMemory::new(Box::new(cpu_mem)));
        let ctx = Arc::new(MockContextOps::new());

        // Two adjacent 16 KiB buffers in the same `MemoryTracking`.
        let buf_a = Buffer::new(
            renderer.clone(),
            phys.clone(),
            ctx.clone(),
            0x1000,
            0x4000,
            BufferStage::None,
            false,
            &[],
        );
        let buf_b = Buffer::new(
            renderer.clone(),
            phys.clone(),
            ctx.clone(),
            0x5000,
            0x4000,
            BufferStage::None,
            false,
            &[],
        );

        // Make all pages volatile on both buffers.
        for step in 1_u8..=8 {
            phys.cpu_memory()
                .signal_memory_tracking(0x1000, 0x8000, true, false, None);
            for page in 0..8_u64 {
                phys.write_untracked(0x1000 + page * PAGE_SIZE, &[step]);
            }
            ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
            ctx.frame_number.fetch_add(1, Ordering::Relaxed);
            buf_a.synchronize_memory(0x1000, 0x4000);
            buf_b.synchronize_memory(0x5000, 0x4000);
        }
        let queue = Arc::new(BdaDirtyQueue::default());
        assert!(buf_a.expose_to_bda(&queue));
        assert!(buf_b.expose_to_bda(&queue));
        buf_a.retain_bda_overlay();
        buf_b.retain_bda_overlay();

        // Advance frames with no guest writes until both adjacent buffers
        // settle and demote in the exact same `sync_tracked` call.
        let mut demoted_reprotects = 0;
        for _ in 0..20 {
            ctx.frame_number.fetch_add(1, Ordering::Relaxed);
            ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
            reprotects.store(0, Ordering::Relaxed);
            queue.sync_tracked(ctx.sequence_number());
            let r = reprotects.load(Ordering::Relaxed);
            if r != 0 {
                demoted_reprotects = r;
                break;
            }
        }
        // Both adjacent 16 KiB buffers coalesced into ONE 32 KiB guest reprotect!
        assert_eq!(demoted_reprotects, 1);
        assert_eq!(queue.tracked_len(), 0);

        // Subsequent guest write to `buf_b` still faults, re-queues, and uploads.
        phys.cpu_memory()
            .signal_memory_tracking(0x6004, 1, true, false, None);
        phys.write_untracked(0x6004, &[0xEE]);
        ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        queue.sync_tracked(ctx.sequence_number());
        assert_eq!(renderer.get_buffer_data(buf_b.handle(), 0x1004, 1), [0xEE]);
    }

    #[test]
    fn pending_arm_spans_page_aligns_and_bridges_multiple_spans() {
        let mut pending = PendingArmSpans::default();
        // Sub-page writes inside pages 1 and 3 stay distinct page-aligned spans
        // in inline storage (zero heap allocations).
        pending.push(0x1040, 0x20, 0x1000, 0x20000);
        pending.push(0x3080, 0x40, 0x1000, 0x20000);
        assert_eq!(pending.as_slice(), &[(0x1000, 0x1000), (0x3000, 0x1000)]);
        // Another sub-page write inside page 1 merges cleanly without growing `spans`.
        pending.push(0x1800, 0x100, 0x1000, 0x20000);
        assert_eq!(pending.as_slice(), &[(0x1000, 0x1000), (0x3000, 0x1000)]);
        // A write inside page 2 bridges pages 1 and 3 into one contiguous 12 KiB span.
        pending.push(0x2100, 0x80, 0x1000, 0x20000);
        assert_eq!(pending.as_slice(), &[(0x1000, 0x3000)]);
        assert!(!pending.overflowed);

        // Taking inline spans returns them in `SyncSpans::Inline` and clears storage.
        let (taken, overflowed) = pending.take();
        assert!(!overflowed);
        assert_eq!(taken.as_slice(), &[(0x1000, 0x3000)]);
        assert_eq!(pending.as_slice(), &[] as &[(u64, u64)]);

        // More than `INLINE_PENDING_ARM_SPANS` disjoint spans spill cleanly to heap.
        for i in 0..6u64 {
            pending.push(0x1000 + i * 0x2000, 0x100, 0x1000, 0x20000);
        }
        assert_eq!(pending.as_slice().len(), 6);
        let (taken_heap, overflowed_heap) = pending.take();
        assert!(!overflowed_heap);
        assert_eq!(taken_heap.as_slice().len(), 6);
        assert_eq!(pending.as_slice(), &[] as &[(u64, u64)]);
    }

    #[test]
    fn unread_snapshots_cooldown_clears_speculative_readback() {
        let f = DeviceBackedFixture::small_read_back();
        f.renderer.support_snapshots();
        assert!(f.buf.had_guest_readback.load(Ordering::Acquire));

        // Retiring >= `READBACK_UNREAD_COOLDOWN` snapshots within fewer than
        // `READBACK_UNREAD_COOLDOWN_FRAMES` frames (e.g. high-sync-rate engines
        // with dozens of syncs/frame) must NOT prematurely clear `had_guest_readback`.
        let mut sync = 1u64;
        for _ in 0..READBACK_UNREAD_COOLDOWN {
            f.record_gpu_write(0x1000, 0x1000, (sync & 0xFF) as u8);
            f.ctx.run_sync_actions();
            f.renderer.retire(sync);
            sync += 1;
        }
        f.ctx
            .frame_number
            .fetch_add(READBACK_UNREAD_COOLDOWN_FRAMES - 1, Ordering::Relaxed);
        f.record_gpu_write(0x1000, 0x1000, (sync & 0xFF) as u8);
        f.ctx.run_sync_actions();
        f.renderer.retire(sync);
        sync += 1;
        assert!(f.buf.had_guest_readback.load(Ordering::Acquire));

        // Zero-wait guest read of the already-drained page resets cooldown to 0
        // and updates `last_guest_read_frame` to the current frame.
        assert_eq!(f.guest_read(), ((sync - 1) & 0xFF) as u8);
        assert_eq!(f.buf.unread_snapshots.load(Ordering::Relaxed), 0);
        assert_eq!(
            f.buf.last_guest_read_frame.load(Ordering::Relaxed),
            f.ctx.frame_number()
        );
        assert!(f.buf.had_guest_readback.load(Ordering::Acquire));

        // Advancing `>= READBACK_UNREAD_COOLDOWN_FRAMES` frames with only
        // `READBACK_UNREAD_COOLDOWN - 1` unread snapshots still keeps readback on.
        f.ctx
            .frame_number
            .fetch_add(READBACK_UNREAD_COOLDOWN_FRAMES, Ordering::Relaxed);
        for _ in 0..(READBACK_UNREAD_COOLDOWN - 1) {
            f.record_gpu_write(0x1000, 0x1000, (sync & 0xFF) as u8);
            f.ctx.run_sync_actions();
            f.renderer.retire(sync);
            sync += 1;
        }
        assert!(f.buf.had_guest_readback.load(Ordering::Acquire));
        assert_eq!(
            f.buf.unread_snapshots.load(Ordering::Relaxed),
            READBACK_UNREAD_COOLDOWN - 1
        );

        // One more unread snapshot crosses both gates (`>= 64` snapshots AND
        // `>= 60` frames): `had_guest_readback` cools down and stops copies.
        f.record_gpu_write(0x1000, 0x1000, (sync & 0xFF) as u8);
        f.ctx.run_sync_actions();
        f.renderer.retire(sync);
        assert!(!f.buf.had_guest_readback.load(Ordering::Acquire));
        assert!(!f.buf.allows_early_write_back());

        // Subsequent GPU write queues ZERO speculative snapshots, yet stays
        // `PROT_NONE`-armed so a later guest read still receives exact data and
        // re-enables early readbacks seamlessly.
        f.record_gpu_write(0x1000, 0x1000, 0xAB);
        f.ctx.run_sync_actions();
        assert_eq!(f.renderer.pending_snapshots(), 0);
        assert!(f.is_armed(0));
        assert_eq!(f.guest_read(), 0xAB);
        assert!(f.buf.had_guest_readback.load(Ordering::Acquire));
        assert_eq!(f.buf.unread_snapshots.load(Ordering::Relaxed), 0);
        assert_eq!(
            f.buf.last_guest_read_frame.load(Ordering::Relaxed),
            f.ctx.frame_number()
        );
    }

    #[test]
    fn double_buffered_subpage_read_drains_completed_slot_with_zero_wait_keeping_newer_slot_armed()
    {
        let f = DeviceBackedFixture::new(0x4000);
        // Skip sync 0 so sync numbers start at 1.
        f.ctx.run_sync_actions();

        // Slot A [0x1000, 0x1040) written at sync 1, Slot B [0x1100, 0x1140) at sync 2.
        f.record_gpu_write(0x1000, 0x40, 0x42);
        f.ctx.run_sync_actions();
        f.record_gpu_write(0x1100, 0x40, 0x99);
        f.ctx.run_sync_actions();
        assert!(f.is_armed(0));

        // Sync 1 completed, sync 2 still in flight.
        f.renderer.current_sync.store(1, Ordering::Relaxed);
        assert_eq!(
            f.buf.subpage_probe(0x1000, 8, false),
            SubPageDecision::AllowCompletedReadDrain
        );
        assert_eq!(
            f.buf.subpage_probe(0x1100, 8, false),
            SubPageDecision::MustFlush
        );

        // Draining slot A transfers slot A's bytes with ZERO GPU waits while
        // keeping slot B modified and page 0 armed (`PROT_NONE`).
        let waits_before = f.waits();
        assert!(f.buf.subpage_drain_hit_read_unlocked(0x1000, 8));
        assert_eq!(f.waits(), waits_before);
        assert_eq!(f.guest(0x1000, 0x40), [0x42; 0x40]);
        assert!(!f.buf.is_modified(0x1000, 0x40));
        assert!(f.buf.is_modified(0x1100, 0x40));
        assert!(f.is_armed(0));
        assert_eq!(
            f.buf.subpage_probe(0x1000, 8, false),
            SubPageDecision::AllowDisjointRead
        );
    }

    #[test]
    fn non_granular_buffers_coalesce_into_shared_reprotect_batch() {
        let f = DeviceBackedFixture::new(0x1000);
        let buf_b = Buffer::new(
            f.renderer.clone(),
            f.phys.clone(),
            f.ctx.clone(),
            0x2000,
            0x1000,
            BufferStage::None,
            false,
            &[],
        );
        let buf_c = Buffer::new(
            f.renderer.clone(),
            f.phys.clone(),
            f.ctx.clone(),
            0x3000,
            0x1000,
            BufferStage::None,
            false,
            &[],
        );
        buf_b.synchronize_memory(0x2000, 0x1000);
        buf_c.synchronize_memory(0x3000, 0x1000);
        assert!(!f.buf.use_granular && !buf_b.use_granular && !buf_c.use_granular);

        f.record_gpu_write(0x1000, 0x40, 1);
        buf_b.signal_modified(0x2000, 0x40, BufferStage::Compute);
        buf_c.signal_modified(0x3000, 0x40, BufferStage::Compute);

        let before = f.reprotects();
        f.ctx.run_sync_actions();
        // All 3 adjacent <= 4 KiB buffers coalesce into a single guest mprotect call.
        assert_eq!(f.reprotects(), before + 1);
        assert!(f.buf.memory_tracking.as_ref().unwrap().has_pre_action());
        assert!(buf_b.memory_tracking.as_ref().unwrap().has_pre_action());
        assert!(buf_c.memory_tracking.as_ref().unwrap().has_pre_action());
    }

    #[test]
    fn volatile_hash_bounds_skip_disjoint_invalidation_and_reset_on_clear() {
        let f = HashedFixture::new(0x10000, 1);
        assert!(f.buf.has_volatile_hashes.load(Ordering::Acquire));
        assert_eq!(f.buf.vh_min_page.load(Ordering::Acquire), 0);
        assert_eq!(f.buf.vh_max_page.load(Ordering::Acquire), 16);

        // Clear all -> bounds reset to empty `(u32::MAX, 0)`.
        f.buf.clear_volatile_hashes();
        assert!(!f.buf.has_volatile_hashes.load(Ordering::Acquire));
        assert_eq!(f.buf.vh_min_page.load(Ordering::Acquire), u32::MAX);
        assert_eq!(f.buf.vh_max_page.load(Ordering::Acquire), 0);

        // Store hashes ONLY for page 5 (`0x6000..0x7000`).
        f.fault(0x6000, PAGE_SIZE);
        f.next_sequence();
        f.buf.synchronize_memory_exact(0x6000, PAGE_SIZE);
        assert_eq!(f.buf.vh_min_page.load(Ordering::Acquire), 5);
        assert_eq!(f.buf.vh_max_page.load(Ordering::Acquire), 6);

        // Invalidating disjoint page 2 leaves page 5's hash intact.
        f.buf.invalidate_volatile_hashes_range(0x3000, PAGE_SIZE);
        assert!(f.buf.has_page_hashes(0x6000, PAGE_SIZE));
        assert!(!f.buf.has_page_hashes(0x3000, PAGE_SIZE));

        // Invalidating page 5 removes the last hash and resets bounds to empty.
        f.buf.invalidate_volatile_hashes_range(0x6000, PAGE_SIZE);
        assert!(!f.buf.has_volatile_hashes.load(Ordering::Acquire));
        assert_eq!(f.buf.vh_min_page.load(Ordering::Acquire), u32::MAX);
        assert_eq!(f.buf.vh_max_page.load(Ordering::Acquire), 0);
    }

    #[test]
    fn buffers_without_any_overlay_are_not_searched() {
        let f = HashedFixture::new(0x3000, 1);
        let queue = f.expose();
        let search = || {
            f.dispatch_bda_write();
            f.uploads(|_| f.search(&queue))
        };
        // Two page tables have its address, and one of them drops it.
        f.buf.retain_bda_overlay();
        f.buf.retain_bda_overlay();
        f.buf.release_bda_overlay();
        assert!(f.buf.is_bda_exposed());
        f.guest_write(0x1004, &[0x55]);
        assert_eq!(search(), 1);

        f.guest_write(0x1004, &[0x56]);
        assert_eq!(queue.tracked_len(), 1);
        f.buf.release_bda_overlay();
        assert!(!f.buf.is_bda_exposed());
        assert_eq!(search(), 0);
        assert_eq!(queue.tracked_len(), 0);

        // The write is not lost on whoever maps it again.
        assert!(f.buf.expose_to_bda(&queue));
        f.buf.retain_bda_overlay();
        assert_eq!(search(), 1);
        assert_eq!(f.host_data(4, 1), [0x56]);
    }

    #[test]
    fn pages_of_large_exposed_buffers_take_longer_to_become_volatile() {
        let writes_until_volatile = |pages: usize| {
            let f = HashedFixture::new(pages as u64 * PAGE_SIZE, 1);
            let queue = f.expose();
            (100..200).position(|value| {
                f.guest_write(0x1004, &[value]);
                f.dispatch_bda_write();
                f.search(&queue);
                f.is_volatile(0)
            })
        };
        let writes = writes_until_volatile(LARGE_BDA_BUFFER_PAGES).unwrap();
        assert_eq!(
            writes_until_volatile(LARGE_BDA_BUFFER_PAGES + 1),
            Some(writes + 3)
        );
    }

    #[test]
    fn pages_written_once_in_a_while_stay_write_tracked() {
        for size in [0x1000, 0x3000] {
            let f = HashedFixture::new(size, 1);
            let queue = f.expose();
            for value in 0x50..0x60 {
                f.guest_write(0x1004, &[value]);
                for uploads in std::iter::once(1).chain([0; 70]) {
                    f.dispatch_bda_write();
                    assert_eq!(f.uploads(|_| f.search(&queue)), uploads);
                    assert_eq!(queue.tracked_len(), 0, "nothing to compare");
                }
                assert_eq!(f.host_data(4, 1), [value]);
                assert!(!f.is_volatile(0));
            }
        }
    }

    #[test]
    fn writes_after_the_check_are_found_in_the_next_sequence() {
        for size in [0x1000, 0x3000] {
            let f = HashedFixture::new(size, 1);
            let queue = f.expose();
            f.guest_write(0x1004, &[0x55]);
            f.next_sequence();
            f.search(&queue);

            // The page was checked in this sequence, which happens only once.
            f.guest_write(0x1004, &[0x66]);
            f.search(&queue);
            assert_eq!(f.host_data(4, 1), [0x55]);
            assert_eq!(queue.tracked_len(), 1, "not forgotten");
            f.next_sequence();
            f.search(&queue);
            assert_eq!(f.host_data(4, 1), [0x66]);

            // Same if it is a draw that finds the write first.
            f.guest_write(0x1004, &[0x77]);
            f.next_sequence();
            f.buf.synchronize_memory(0x1000, size);
            f.guest_write(0x1004, &[0x88]);
            f.search(&queue);
            f.next_sequence();
            f.search(&queue);
            assert_eq!(f.host_data(4, 1), [0x88]);
        }
    }

    #[test]
    fn rarely_written_small_buffers_stay_write_tracked() {
        let f = HashedFixture::new(0x1000, 1);
        let queue = f.expose();
        for value in 0..10 {
            f.guest_write(0x1004, &[value]);
            for _ in 0..70 {
                f.next_sequence();
                f.search(&queue);
            }
            assert!(!f.is_volatile(0), "write {value}");
            assert_eq!(f.host_data(4, 1), [value]);
        }
    }

    /// A shader counts up, and the guest resets the counter for each frame. That does
    /// not change guest memory, which never gets to see the result.
    #[test]
    fn counters_reset_to_the_same_value_are_never_stale() {
        for size in [0x1000, 0x3000] {
            let f = HashedFixture::new(size, 1);
            let queue = f.expose();
            let run_shader = || {
                let count = f.host_data(0x20, 1)[0];
                f.renderer
                    .set_buffer_data(f.buf.handle(), 0x20, &[count + 1]);
                f.ctx.bda_write_epoch.fetch_add(1, Ordering::Relaxed);
            };
            for frame in 0..100 {
                f.guest_write(0x1020, &[1]);
                f.next_sequence();
                f.search(&queue);
                assert_eq!(f.host_data(0x20, 1), [1], "frame {frame}");
                run_shader();
                // Another one adds to that, as the guest did not write again.
                f.ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
                f.search(&queue);
                run_shader();
                assert_eq!(f.host_data(0x20, 1), [3], "frame {frame}");
            }
            assert!(f.is_pinned(0) && !f.is_volatile(0));

            // Without a reset, the counter keeps counting.
            for count in 4..100 {
                f.next_sequence();
                f.search(&queue);
                run_shader();
                assert_eq!(f.host_data(0x20, 1), [count]);
            }
        }
    }

    #[test]
    fn streaming_pages_that_turn_into_counters_are_found_out() {
        let f = HashedFixture::volatile(0x3000);
        let queue = f.expose();
        for value in 0..50 {
            f.guest_write(0x1020, &[value]);
            f.dispatch_bda_write();
            f.search(&queue);
            assert_eq!(f.host_data(0x20, 1), [value]);
        }
        assert!(f.is_volatile(0) && !f.is_pinned(0));

        // While it is volatile, there is no telling the reset from no write at all. It
        // is not for long, though.
        let stale: Vec<u8> = (0..100)
            .filter(|_| {
                f.renderer.set_buffer_data(f.buf.handle(), 0x20, &[0xEE]);
                f.guest_write(0x1020, &[49]);
                f.dispatch_bda_write();
                f.search(&queue);
                f.host_data(0x20, 1) != [49]
            })
            .collect();
        let expected: Vec<u8> = (0..BDA_DEMOTE_AFTER_UNCHANGED_FRAMES).collect();
        assert_eq!(stale, expected);
        assert!(f.is_pinned(0) && !f.is_volatile(0));
    }

    #[test]
    fn pinned_pages_are_released_once_they_keep_changing() {
        let f = HashedFixture::new(0x3000, 1);
        let queue = f.expose();
        let write = |value: u8| {
            f.guest_write(0x1020, &[value]);
            f.dispatch_bda_write();
            f.search(&queue);
            assert_eq!(f.host_data(0x20, 1), [value]);
        };
        let pinned_pages = || queue.pinned_pages.load(Ordering::Relaxed);
        write(1);
        assert!(f.is_pinned(0) && !f.is_pinned(1));
        assert_eq!(pinned_pages(), 1);

        // Not if it still is reset from time to time.
        for value in 0..100 {
            write(value - value % 5);
            assert!(f.is_pinned(0) && !f.is_volatile(0));
        }
        write(0);
        write(0);
        for value in 1..=UNPIN_AFTER_CHANGED_WRITES {
            assert!(f.is_pinned(0));
            write(value);
        }
        assert!(!f.is_pinned(0));
        assert_eq!(pinned_pages(), 0);
        write(100);
        write(101);
        assert!(f.is_volatile(0));
    }

    #[test]
    fn number_of_pinned_pages_is_limited() {
        let pages = u64::from(MAX_PINNED_PAGES) + 10;
        let f = HashedFixture::new(pages * PAGE_SIZE, 1);
        let queue = f.expose();
        let rewrite_all = || {
            for page in 1..=pages {
                f.guest_write(page * PAGE_SIZE, &[page as u8]);
                f.dispatch_bda_write();
                f.search(&queue);
            }
        };
        // They were uploaded all at once before, which does not leave hashes behind.
        rewrite_all();
        rewrite_all();
        let pinned = || {
            (0..pages as usize)
                .filter(|&page| f.is_pinned(page))
                .count()
        };
        let pinned_pages = || queue.pinned_pages.load(Ordering::Relaxed);
        assert_eq!(pinned(), MAX_PINNED_PAGES as usize);
        assert_eq!(pinned_pages(), MAX_PINNED_PAGES);

        // Once some are released, others get their turn.
        for value in 100..100 + UNPIN_AFTER_CHANGED_WRITES {
            f.guest_write(0x1000, &[value]);
            f.dispatch_bda_write();
            f.search(&queue);
        }
        assert!(!f.is_pinned(0));
        assert_eq!(pinned_pages(), MAX_PINNED_PAGES - 1);
        let last = pages as usize - 1;
        while f.is_volatile(last) {
            f.dispatch_bda_write();
            f.search(&queue);
        }
        assert!(!f.is_pinned(last));
        f.guest_write(pages * PAGE_SIZE, &[pages as u8]);
        f.dispatch_bda_write();
        f.search(&queue);
        assert!(f.is_pinned(last));

        // All of them are if the buffer goes away.
        assert!(f.buf.withdraw_from_bda());
        assert_eq!((pinned(), pinned_pages()), (0, 0));
        f.buf.dispose_data();
        assert_eq!(pinned_pages(), 0);
    }

    /// Guest threads write to a number of buffers while they are searched. Whatever
    /// the last write to a page was, the next search has to find it.
    #[test]
    fn searches_do_not_lose_concurrent_writes() {
        const THREADS: u64 = 3;
        const ROUNDS: u32 = 4000;
        let renderer = Arc::new(MockRendererOps::new());
        let phys = Arc::new(PhysicalMemory::new(Box::new(MockCpuMemory::new(0x40000))));
        let ctx = Arc::new(MockContextOps::new());
        let queue = Arc::new(BdaDirtyQueue::default());
        // Every other one consists of two pages.
        let buffers: Vec<_> = (1..0x20u64)
            .step_by(3)
            .flat_map(|page| [(page, 1), (page + 1, 2)])
            .map(|(page, pages)| {
                let buf = Buffer::new(
                    renderer.clone(),
                    phys.clone(),
                    ctx.clone(),
                    page * PAGE_SIZE,
                    pages * PAGE_SIZE,
                    BufferStage::None,
                    false,
                    &[],
                );
                assert!(buf.expose_to_bda(&queue));
                buf
            })
            .collect();
        let search = || {
            ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
            ctx.frame_number.fetch_add(1, Ordering::Relaxed);
            ctx.bda_write_epoch.fetch_add(1, Ordering::Relaxed);
            queue.sync_tracked(ctx.sequence_number());
            queue.drain();
        };

        let running = AtomicU64::new(THREADS);
        std::thread::scope(|scope| {
            for thread in 0..THREADS {
                let (phys, running) = (&phys, &running);
                scope.spawn(move || {
                    let mut random = 0x9E37_79B9 + thread;
                    for round in 0..ROUNDS {
                        random = random.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
                        // Some pages are written far more often than others.
                        let page = 1 + ((random >> 40) & (random >> 50) & 0x1F).min(0x1E);
                        let address = page * PAGE_SIZE + thread * 8;
                        let signal = || {
                            phys.cpu_memory()
                                .signal_memory_tracking(address, 4, true, false, None);
                        };
                        // If the page is protected in between, the write faults again.
                        signal();
                        phys.write_untracked(address, &round.to_le_bytes());
                        signal();
                        if round % 64 == 0 {
                            std::thread::yield_now();
                        }
                    }
                    running.fetch_sub(1, Ordering::Release);
                });
            }
            while running.load(Ordering::Acquire) != 0 {
                search();
            }
        });
        search();
        for buf in &buffers {
            let size = buf.size() as usize;
            let host = renderer.get_buffer_data(buf.handle(), 0, size as i32);
            let guest = phys.get_span(buf.address(), size, false);
            assert!(host == guest, "buffer at {:#x}", buf.address());
        }

        // Once nobody writes anymore, there is nothing left to look at (even for
        // pages that hit `BDA_MAX_HASTY_DEMOTIONS` during the concurrent burst).
        let max_settle = (BDA_DEMOTE_AFTER_UNCHANGED_FRAMES << BDA_MAX_HASTY_DEMOTIONS)
            .max(DEMOTE_AFTER_UNCHANGED_CHECKS);
        for _ in 0..=max_settle {
            search();
        }
        assert_eq!(queue.tracked_len(), 0);
    }

    /// Pages next to each other are protected at once even if every one of them belongs
    /// to another buffer, and before any of them is read.
    #[test]
    fn searches_protect_pages_of_different_buffers_at_once() {
        const BUFFERS: u64 = BDA_SEARCH_BATCH as u64 * 2 + 3;
        let renderer = Arc::new(MockRendererOps::new());
        let cpu_mem = MockCpuMemory::new(((BUFFERS + 1) * PAGE_SIZE) as usize);
        let reprotects = Arc::clone(&cpu_mem.reprotects);
        let phys = Arc::new(PhysicalMemory::new(Box::new(cpu_mem)));
        let ctx = Arc::new(MockContextOps::new());
        let queue = Arc::new(BdaDirtyQueue::default());
        // Exposed in no particular order.
        let buffers: Vec<_> = (0..BUFFERS)
            .map(|index| 1 + index * 7 % BUFFERS)
            .map(|page| {
                let buf = Buffer::new(
                    renderer.clone(),
                    phys.clone(),
                    ctx.clone(),
                    page * PAGE_SIZE,
                    PAGE_SIZE,
                    BufferStage::None,
                    false,
                    &[],
                );
                assert!(buf.expose_to_bda(&queue));
                buf
            })
            .collect();
        let search = || {
            ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
            ctx.frame_number.fetch_add(1, Ordering::Relaxed);
            let before = reprotects.load(Ordering::Relaxed);
            queue.sync_tracked(ctx.sequence_number());
            reprotects.load(Ordering::Relaxed) - before
        };
        search();
        assert_eq!(queue.tracked_len(), 0);

        let write = |page: u64, value: u8| {
            let address = page * PAGE_SIZE;
            phys.cpu_memory()
                .signal_memory_tracking(address, 4, true, false, None);
            phys.write_untracked(address, &[value; 4]);
        };
        for page in 1..=BUFFERS {
            write(page, page as u8);
        }
        assert_eq!(queue.tracked_len() as u64, BUFFERS);
        let batches = BUFFERS.div_ceil(BDA_SEARCH_BATCH as u64);
        assert!(search() <= batches, "one per batch");
        for buf in &buffers {
            let page = (buf.address() / PAGE_SIZE) as u8;
            assert_eq!(renderer.get_buffer_data(buf.handle(), 0, 4), [page; 4]);
        }

        // Every page is tracked again, by itself.
        assert_eq!(queue.tracked_len(), 0);
        write(BUFFERS / 2, 0xEE);
        assert_eq!(queue.tracked_len(), 1);
        search();
        let written = buffers
            .iter()
            .find(|buf| buf.address() == BUFFERS / 2 * PAGE_SIZE)
            .expect("buffer");
        assert_eq!(renderer.get_buffer_data(written.handle(), 0, 4), [0xEE; 4]);
    }

    /// Same for the buffers that are bound for a draw.
    #[test]
    fn batched_synchronization_protects_adjacent_buffers_at_once() {
        // Pages of each buffer. Those with a single one are tracked as a whole.
        const PAGES: [u64; 5] = [1, 2, 1, 1, 3];
        let renderer = Arc::new(MockRendererOps::new());
        let cpu_mem = MockCpuMemory::new(0x10000);
        cpu_mem.guest_faults.store(true, Ordering::Relaxed);
        let reprotects = Arc::clone(&cpu_mem.reprotects);
        let phys = Arc::new(PhysicalMemory::new(Box::new(cpu_mem)));
        let ctx = Arc::new(MockContextOps::new());
        let mut end = PAGE_SIZE;
        let buffers = PAGES.map(|pages| {
            let address = end;
            end += pages * PAGE_SIZE;
            Buffer::new(
                renderer.clone(),
                phys.clone(),
                ctx.clone(),
                address,
                pages * PAGE_SIZE,
                BufferStage::None,
                false,
                &[],
            )
        });
        let items: Vec<_> = buffers
            .iter()
            .map(|buf| (&**buf, buf.address(), buf.size()))
            .collect();
        let write_all = |value: u8| {
            for page in 1..end / PAGE_SIZE {
                let address = page * PAGE_SIZE;
                phys.cpu_memory()
                    .signal_memory_tracking(address, 4, true, false, None);
                phys.write_untracked(address, &[value; 4]);
            }
            ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        };
        let reprotects_of = |sync: &dyn Fn()| {
            let before = reprotects.load(Ordering::Relaxed);
            sync();
            reprotects.load(Ordering::Relaxed) - before
        };
        let check = |value: u8| {
            for buf in &buffers {
                for offset in (0..buf.size() as i32).step_by(PAGE_SIZE as usize) {
                    let host = renderer.get_buffer_data(buf.handle(), offset, 5);
                    assert_eq!(host, [value, value, value, value, 0]);
                }
                assert!(buf.is_synced_for_seq(buf.address(), buf.size(), ctx.sequence_number()));
            }
        };

        write_all(1);
        let one_by_one = reprotects_of(&|| {
            for &(buf, address, size) in &items {
                buf.synchronize_memory(address, size);
            }
        });
        assert_eq!(one_by_one, PAGES.len() as u64);
        check(1);

        write_all(2);
        assert_eq!(
            reprotects_of(&|| Buffer::synchronize_ranges_batched(&items)),
            1
        );
        check(2);

        // There is nothing left to do, other than for what is updated inline.
        let uploads = renderer.set_data_calls.load(Ordering::Relaxed);
        phys.write_untracked(PAGE_SIZE, &[3; 4]);
        buffers[0].force_dirty_ubo_inline(PAGE_SIZE, 4);
        assert_eq!(
            reprotects_of(&|| Buffer::synchronize_ranges_batched(&items)),
            0
        );
        assert_eq!(renderer.set_data_calls.load(Ordering::Relaxed), uploads + 1);
        assert_eq!(renderer.get_buffer_data(buffers[0].handle(), 0, 4), [3; 4]);
    }

    /// Buffers that were withdrawn or disposed of while queued are neither uploaded nor
    /// kept, and do not affect the others of their batch.
    #[test]
    fn searches_skip_buffers_that_are_gone() {
        let f = HashedFixture::new(0x2000, 0);
        let queue = f.expose();
        let other = Buffer::new(
            f.renderer.clone(),
            f.phys.clone(),
            f.ctx.clone(),
            0x3000,
            PAGE_SIZE,
            BufferStage::None,
            false,
            &[],
        );
        assert!(other.expose_to_bda(&queue));
        assert_eq!(queue.tracked_len(), 1);
        f.fault(0x1000, 4);
        assert_eq!(queue.tracked_len(), 2);
        drop(other);

        f.phys.write_untracked(0x1000, &[0xAB; 4]);
        f.next_sequence();
        f.search(&queue);
        assert_eq!(f.host_data(0, 4), [0xAB; 4]);

        f.fault(0x1000, 4);
        f.buf.withdraw_from_bda();
        f.next_sequence();
        assert_eq!(f.uploads(|_| f.search(&queue)), 0);
        assert_eq!(queue.tracked_len(), 0);
    }

    /// Measurements rather than tests. To run them:
    ///
    /// `cargo test --release -p ryujinx-graphics-gpu --lib bench_ -- --ignored --nocapture
    /// --test-threads=1`
    mod benches {
        use super::*;
        use std::time::{Duration, Instant};

        /// Renderer whose uploads cost no more than copying the data.
        #[derive(Default)]
        struct BenchRenderer {
            buffers: RwLock<Vec<Mutex<Vec<u8>>>>,
            uploads: AtomicU64,
        }

        impl BufferRendererOps for BenchRenderer {
            fn create_buffer(&self, size: i32, _access: BufferAccess) -> BufferHandle {
                let mut buffers = self.buffers.write();
                buffers.push(Mutex::new(vec![0; size as usize]));
                BufferHandle::from_raw(buffers.len() as u64)
            }
            fn create_buffer_sparse(&self, _storages: &[BufferRange]) -> BufferHandle {
                unimplemented!()
            }
            fn delete_buffer(&self, _buffer: BufferHandle) {}
            fn set_buffer_data(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
                self.uploads.fetch_add(1, Ordering::Relaxed);
                let buffers = self.buffers.read();
                let mut host = buffers[buffer.as_raw() as usize - 1].lock().unwrap();
                host[offset as usize..][..data.len()].copy_from_slice(data);
            }
            fn get_buffer_data(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
                let buffers = self.buffers.read();
                let host = buffers[buffer.as_raw() as usize - 1].lock().unwrap();
                host[offset as usize..][..size as usize].to_vec()
            }
            fn copy_buffer(&self, _: BufferHandle, _: BufferHandle, _: i32, _: i32, _: i32) {
                unimplemented!()
            }
            fn wait_sync(&self, _sync_number: u64) {}
            fn create_sync(&self, _id: u64, _strict: bool) {}
            fn background_context_action(&self, action: Box<dyn FnOnce() + Send>) {
                action();
            }
        }

        /// Exposed buffers next to each other, the first of which is at `0x1000`.
        struct BdaBench {
            buffers: Vec<Arc<Buffer>>,
            renderer: Arc<BenchRenderer>,
            phys: Arc<PhysicalMemory>,
            ctx: Arc<MockContextOps>,
            queue: Arc<BdaDirtyQueue>,
            reprotects: Arc<AtomicU64>,
            faults: AtomicU64,
        }

        impl BdaBench {
            /// `count` buffers of `pages` pages each.
            fn new(count: u64, pages: u64) -> Self {
                let renderer = Arc::new(BenchRenderer::default());
                let size = pages * PAGE_SIZE;
                let cpu_mem = MockCpuMemory::new((0x1000 + count * size) as usize);
                cpu_mem.has_backing.store(true, Ordering::Relaxed);
                cpu_mem.guest_faults.store(true, Ordering::Relaxed);
                let reprotects = Arc::clone(&cpu_mem.reprotects);
                let phys = Arc::new(PhysicalMemory::new(Box::new(cpu_mem)));
                let ctx = Arc::new(MockContextOps::new());
                let queue = Arc::new(BdaDirtyQueue::default());
                let buffers = (0..count)
                    .map(|index| {
                        let buf = Buffer::new(
                            renderer.clone(),
                            phys.clone(),
                            ctx.clone(),
                            0x1000 + index * size,
                            size,
                            BufferStage::None,
                            false,
                            &[],
                        );
                        assert!(buf.expose_to_bda(&queue));
                        buf
                    })
                    .collect();
                let bench = Self {
                    buffers,
                    renderer,
                    phys,
                    ctx,
                    queue,
                    reprotects,
                    faults: AtomicU64::new(0),
                };
                bench.search();
                bench
            }

            /// Fill a page with something new, which only faults if it is protected.
            fn write_page(&self, buffer: u64, page: u64, value: u64) {
                let buf = &self.buffers[buffer as usize];
                let address = buf.address() + page * PAGE_SIZE;
                let handle = buf.page_handle(page as usize).unwrap();
                if handle.required_permission() != MemoryPermission::READ_WRITE {
                    self.faults.fetch_add(1, Ordering::Relaxed);
                    self.phys
                        .cpu_memory()
                        .signal_memory_tracking(address, 8, true, false, None);
                }
                let fill = |words: &[AtomicU64]| {
                    for (at, word) in (0..).zip(words) {
                        word.store(value.wrapping_mul(0x9E37_79B9) ^ at, Ordering::Relaxed);
                    }
                };
                let filled = self
                    .phys
                    .with_backing_slice(address, PAGE_SIZE as usize, fill);
                assert!(filled.is_some());
            }

            /// Have the next sequence, in the next frame, search for guest writes.
            fn search(&self) -> Duration {
                self.ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
                self.ctx.frame_number.fetch_add(1, Ordering::Relaxed);
                self.ctx.bda_write_epoch.fetch_add(1, Ordering::Relaxed);
                let start = Instant::now();
                self.queue.sync_tracked(self.ctx.sequence_number());
                self.queue.drain();
                start.elapsed()
            }

            /// Number of pages that the next search has to compare.
            fn volatile_pages(&self) -> u64 {
                let pages = self.buffers.iter().flat_map(|buf| {
                    let pages = 0..(buf.size() / PAGE_SIZE) as usize;
                    pages.filter_map(|page| buf.page_handle(page))
                });
                pages.filter(|page| page.is_volatile()).count() as u64
            }

            /// No shader wrote to them, so the buffers have to match guest memory.
            fn assert_synced(&self) {
                for buf in &self.buffers {
                    let size = buf.size() as usize;
                    let host = self.renderer.get_buffer_data(buf.handle(), 0, size as i32);
                    let guest = self.phys.get_span(buf.address(), size, false);
                    assert!(host == guest, "buffer at {:#x}", buf.address());
                }
            }
        }

        /// About as many buffers and volatile pages as `s2_mkw` has. A quarter of the
        /// pages are written all the time, and the others from time to time.
        #[test]
        #[ignore = "benchmark"]
        fn bench_bda_search() {
            const BUFFERS: u64 = 536;
            const VOLATILE_PAGES: u64 = 4;
            const SEARCHES: u64 = 400;
            for (name, junk_size) in [("warm", 0), ("cold", 64 << 20)] {
                let bench = BdaBench::new(BUFFERS, 16);
                let write = |round: u64, all: bool| {
                    for index in 0..BUFFERS * VOLATILE_PAGES {
                        if all || index % 4 == 0 || (round + index * 7) % 11 == 0 {
                            let page = 4 + index % VOLATILE_PAGES;
                            bench.write_page(index / VOLATILE_PAGES, page, round);
                        }
                    }
                };
                for round in 0..8 {
                    write(round, true);
                    bench.search();
                }
                assert_eq!(bench.queue.tracked_len() as u64, BUFFERS);

                let mut junk = vec![1_u64; junk_size / 8];
                let uploads = bench.renderer.uploads.load(Ordering::Relaxed);
                let mut times: Vec<_> = (8..8 + SEARCHES)
                    .map(|round| {
                        write(round, false);
                        // The guest writes on other cores.
                        for word in junk.iter_mut().step_by(8) {
                            *word = word.wrapping_mul(3);
                        }
                        bench.search()
                    })
                    .collect();
                std::hint::black_box(&junk);
                bench.assert_synced();
                let uploads = bench.renderer.uploads.load(Ordering::Relaxed) - uploads;
                times.sort_unstable();
                let median = times[times.len() / 2].as_nanos() as f64;
                println!(
                    "{name}: {:.1} us/search (best {:.1}), {:.0} ns/buffer, {:.0} ns/page, \
                     {:.1} uploads/search",
                    median / 1e3,
                    times[0].as_nanos() as f64 / 1e3,
                    median / BUFFERS as f64,
                    median / (BUFFERS * VOLATILE_PAGES) as f64,
                    uploads as f64 / SEARCHES as f64,
                );
            }
        }

        /// Protection changes of pages that are written in `burst` frames in a row, and
        /// then left alone for `idle` frames.
        #[test]
        #[ignore = "benchmark"]
        fn bench_reprotects_of_bursts() {
            const BUFFERS: u64 = 8;
            const PAGES: u64 = 16;
            const CYCLES: u64 = 40;
            for (name, step) in [("isolated", 2), ("adjacent", 1)] {
                for (burst, idle) in [(1, 30), (2, 30), (3, 30), (8, 10), (8, 30), (30, 60)] {
                    let bench = BdaBench::new(BUFFERS, PAGES);
                    let checks = std::cell::Cell::new(0);
                    let run = |cycles: std::ops::Range<u64>| {
                        for frame in cycles.start * (burst + idle)..cycles.end * (burst + idle) {
                            if frame % (burst + idle) < burst {
                                for page in (0..BUFFERS * PAGES).step_by(step) {
                                    bench.write_page(page / PAGES, page % PAGES, frame);
                                }
                            }
                            checks.set(checks.get() + bench.volatile_pages());
                            bench.search();
                        }
                    };
                    run(0..4);
                    let reprotects = bench.reprotects.load(Ordering::Relaxed);
                    let faults = bench.faults.load(Ordering::Relaxed);
                    let checks_before = checks.get();
                    run(4..4 + CYCLES);
                    bench.assert_synced();
                    let per_burst =
                        |count: u64| count as f64 / (CYCLES * BUFFERS * PAGES / step as u64) as f64;
                    println!(
                        "{name} pages, {burst} frames written, {idle} idle: {:.2} reprotects, \
                         {:.2} faults, {:.2} checks per page and burst",
                        per_burst(bench.reprotects.load(Ordering::Relaxed) - reprotects),
                        per_burst(bench.faults.load(Ordering::Relaxed) - faults),
                        per_burst(checks.get() - checks_before),
                    );
                }
            }
        }
    }

    #[test]
    fn volatile_backing_slice_skips_unchanged_pages_when_changes_are_likely() {
        const PAGES: u32 = 20;
        let total = u64::from(PAGES) * PAGE_SIZE;
        let f = HashedFixture::volatile(total);
        f.has_backing.store(true, Ordering::Relaxed);

        // Mutate 16 pages (`change_score = min(15, 16) - 4 = 11 >= (3 * 15) / 4`)
        // and sync without prehash so `vh.are_changes_likely()` becomes `true`.
        for p in 0..16u32 {
            f.phys
                .write_untracked(0x1000 + u64::from(p) * PAGE_SIZE, &[0x40 + p as u8; 16]);
        }
        let mut findings = PageFindings::default();
        let (unchanged_seed, checked_seed) =
            f.buf
                .load_region_hashed_inner(0x1000, total, false, true, true, None, &mut findings);
        assert_eq!((unchanged_seed, checked_seed), (PAGES - 16, PAGES));
        assert!(
            f.buf.volatile_page_hashes.lock().are_changes_likely(),
            "seed pass must drive are_changes_likely() to true"
        );

        // Pass 1: all pages unchanged while `are_changes_likely() == true` must
        // hash zero-copy in place with zero uploads and zero fallback reads.
        f.bytes_read.store(0, Ordering::Relaxed);
        let mut res = (0, 0);
        let uploads_all_clean = f.uploads(|buf| {
            let mut pass_findings = PageFindings::default();
            res = buf.load_region_hashed_inner(
                0x1000,
                total,
                false,
                true,
                true,
                None,
                &mut pass_findings,
            );
        });
        assert_eq!(res, (PAGES, PAGES));
        assert_eq!(uploads_all_clean, 0);
        assert_eq!(f.bytes_read.load(Ordering::Relaxed), 0);

        // Pass 2: re-drive `are_changes_likely() == true`, then mutate only pages
        // 0, 2, and 19. Unchanged pages (including trailing pages after misses)
        // must skip copying while the 3 changed pages upload accurately.
        f.buf.volatile_page_hashes.lock().change_score = VolatilePageHashes::MAX_CHANGE_SCORE;
        for &(page, byte) in &[(0u32, 0xA1u8), (2, 0xB2), (19, 0xC3)] {
            f.phys
                .write_untracked(0x1000 + u64::from(page) * PAGE_SIZE, &[byte; 16]);
        }
        f.bytes_read.store(0, Ordering::Relaxed);
        let mut mixed_res = (0, 0);
        let uploads_mixed = f.uploads(|buf| {
            let mut pass_findings = PageFindings::default();
            mixed_res = buf.load_region_hashed_inner(
                0x1000,
                total,
                false,
                true,
                true,
                None,
                &mut pass_findings,
            );
        });
        assert_eq!(mixed_res, (PAGES - 3, PAGES));
        assert!(uploads_mixed > 0);
        assert_eq!(f.bytes_read.load(Ordering::Relaxed), 0);
        assert_eq!(f.host_data(0, 4), [0xA1; 4]);
        assert_eq!(f.host_data(PAGE_SIZE as i32, 4), [0x41; 4]);
        assert_eq!(f.host_data((2 * PAGE_SIZE) as i32, 4), [0xB2; 4]);
        assert_eq!(f.host_data((19 * PAGE_SIZE) as i32, 4), [0xC3; 4]);
    }

    #[test]
    fn prehash_batch_skips_guest_stale_and_oversized_non_volatile_runs() {
        let size = 100 * PAGE_SIZE;
        let f = HashedFixture::new(size, 8);
        let _queue = f.expose();
        f.buf.volatile_changes_likely.store(true, Ordering::Relaxed);

        // GPU-modified range overlaps the 100-page run: `prehash_batch` must
        // skip pre-copying/pre-hashing so `exclude_modified_regions` waits on
        // `in_flight` and excludes GPU-owned bytes instead of uploading stale RAM.
        f.buf
            .signal_modified(0x1000, PAGE_SIZE, BufferStage::Compute);
        let buffers = vec![(Arc::clone(&f.buf), Arc::downgrade(&f.buf))];
        let volatile_runs = vec![(
            0usize,
            ModifiedRun {
                address: 0x1000,
                size,
                was_volatile: true,
            },
        )];
        let mut scratch = PrehashScratch::default();
        assert!(
            !BdaDirtyQueue::prehash_batch(&buffers, &volatile_runs, &mut scratch, false),
            "prehash_batch must skip runs overlapping GPU-modified or in-flight ranges"
        );
        assert_eq!(scratch.chunks.len(), 0);

        // Clear the GPU-modified range; an oversized non-volatile run
        // (`> MAX_HASHED_UPLOAD_SIZE`) must still skip `prehash_batch` instead
        // of computing discarded hashes and expanding the race window.
        f.buf
            .modified_ranges
            .get()
            .expect("modified ranges created")
            .clear(0x1000, PAGE_SIZE);
        let big_non_volatile_runs = vec![(
            0usize,
            ModifiedRun {
                address: 0x1000,
                size,
                was_volatile: false,
            },
        )];
        assert!(
            !BdaDirtyQueue::prehash_batch(&buffers, &big_non_volatile_runs, &mut scratch, false),
            "non-volatile runs > MAX_HASHED_UPLOAD_SIZE must bypass prehash_batch"
        );
        assert_eq!(scratch.chunks.len(), 0);

        // Once guest memory is no longer stale, the 100-page volatile run
        // schedules normally onto `BdaHashPool` (when workers exist) and fills
        // `scratch.chunks`.
        let _ = BdaDirtyQueue::prehash_batch(&buffers, &volatile_runs, &mut scratch, false);
        assert!(
            !scratch.chunks.is_empty(),
            "clean volatile run must populate prehash chunks once GPU range clears"
        );
    }

    #[test]
    fn write_back_retired_latches_no_completed_sync_when_only_oversized_spans_remain() {
        const OVERSIZED: u64 = MAX_EARLY_WRITE_BACK_SIZE + PAGE_SIZE;
        let f = DeviceBackedFixture::read_back(OVERSIZED + PAGE_SIZE);
        // Prime host-readable storage with a small write, then retire sync 1.
        f.record_gpu_write(0x1000, PAGE_SIZE, 2);
        f.ctx.run_sync_actions();
        assert!(f.buf.is_host_readable());
        f.renderer.retire(1);
        f.buf
            .write_back_retired_at(f.buf.address(), f.buf.size(), false, 1);
        assert_eq!(f.buf.no_completed_sync_at.load(Ordering::Acquire), 1);

        // Record an oversized (> MAX_EARLY_WRITE_BACK_SIZE) GPU write at sync 2
        // and retire sync 2. `select_early_write_backs_with_shared_boundaries`
        // drops the oversized span, so `write_back_retired_at` must latch
        // `no_completed_sync_at = 2` instead of re-scanning `modified_ranges`
        // on every subsequent host sync while `completed_sync` stays at 2.
        f.record_gpu_write(0x1000, OVERSIZED, 3);
        f.ctx.run_sync_actions();
        f.renderer.retire(2);
        f.buf
            .write_back_retired_at(f.buf.address(), f.buf.size(), false, 2);
        assert_eq!(
            f.buf.no_completed_sync_at.load(Ordering::Acquire),
            2,
            "oversized-only retired spans must latch no_completed_sync_at"
        );
        // The oversized span itself must still remain GPU-modified so a direct
        // guest fault flushes it on demand.
        assert!(f.buf.is_modified(0x1000, OVERSIZED));
    }

    #[test]
    fn buffer_per_page_verified_cpu_gen_and_run_sync_actions_batched_skip() {
        // Part A: granular buffer per-page verified_cpu_gen invariants.
        let f = DeviceBackedFixture::new(0x4000);
        f.ctx.sequence_number.store(1, Ordering::Relaxed);
        f.ctx.guest_cpu_write_gen.store(1, Ordering::Release);
        f.buf.synchronize_memory(0x1000, 0x4000);

        // Clean non-volatile buffer must not allocate the per-page table.
        f.buf
            .mark_range_volatile_verified_for_cpu_gen(0x1000, 0x1000, compact_cpu_gen(1));
        assert!(f.buf.volatile_page_verified_cpu_gen.get().is_none());

        // Promote pages 0, 1, and 2 to volatile.
        for iter in 0u32..8 {
            f.ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
            for page in 0u64..3 {
                f.phys
                    .write_untracked(0x1000 + page * PAGE_SIZE, &iter.to_le_bytes());
                f.phys.cpu_memory().signal_memory_tracking(
                    0x1000 + page * PAGE_SIZE,
                    PAGE_SIZE,
                    true,
                    false,
                    None,
                );
            }
            f.buf.synchronize_memory_exact(0x1000, 3 * PAGE_SIZE);
        }
        assert!(f.buf.is_range_volatile_only_fast(0x1000, 3 * PAGE_SIZE));

        let g1 = compact_cpu_gen(1);
        let g2 = compact_cpu_gen(2);
        f.buf
            .mark_range_volatile_verified_for_cpu_gen(0x1000, 3 * PAGE_SIZE, g1);
        assert!(
            f.buf
                .is_range_volatile_verified_for_cpu_gen(0x1000, 0x100, g1)
        );
        assert!(
            f.buf
                .is_range_volatile_verified_for_cpu_gen(0x2000, 0x100, g1)
        );
        assert!(
            !f.buf
                .is_range_volatile_verified_for_cpu_gen(0x1000, 0x100, g2)
        );

        // GPU write on page 0 clears page 0's stamp without disturbing page 1.
        f.buf.signal_modified(0x1000, 0x100, BufferStage::Compute);
        assert!(
            !f.buf
                .is_range_volatile_verified_for_cpu_gen(0x1000, 0x100, g1)
        );
        assert!(
            f.buf
                .is_range_volatile_verified_for_cpu_gen(0x2000, 0x100, g1)
        );

        // Inline `force_dirty` on page 2 clears page 2's stamp and sets inline
        // overlap ONLY on page 2, leaving page 1 verified and non-overlapping.
        f.buf.force_dirty(0x3000, 0x100);
        assert!(f.buf.has_inline_dirty_overlapping(0x3000, 0x100));
        assert!(!f.buf.has_inline_dirty_overlapping(0x2000, 0x100));
        assert!(
            !f.buf
                .is_range_volatile_verified_for_cpu_gen(0x3000, 0x100, g1)
        );
        assert!(
            f.buf
                .is_range_volatile_verified_for_cpu_gen(0x2000, 0x100, g1)
        );

        // Part B: non-granular (<= 4 KiB) volatile buffer.
        let small = DeviceBackedFixture::new(PAGE_SIZE);
        small.ctx.sequence_number.store(1, Ordering::Relaxed);
        small.ctx.guest_cpu_write_gen.store(1, Ordering::Release);
        small.buf.synchronize_memory(0x1000, PAGE_SIZE);
        for iter in 0u32..8 {
            small.ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
            small.phys.write_untracked(0x1000, &iter.to_le_bytes());
            small
                .phys
                .cpu_memory()
                .signal_memory_tracking(0x1000, PAGE_SIZE, true, false, None);
            small.buf.synchronize_memory_exact(0x1000, PAGE_SIZE);
        }
        assert!(small.buf.is_non_granular_volatile_only());
        small
            .buf
            .mark_range_volatile_verified_for_cpu_gen(0x1000, 0x100, g1);
        assert!(
            small
                .buf
                .is_range_volatile_verified_for_cpu_gen(0x1000, 0x100, g1)
        );
        assert!(
            !small
                .buf
                .is_range_volatile_verified_for_cpu_gen(0x1000, 0x100, g2)
        );
        small.buf.force_dirty(0x1000, 0x40);
        assert!(
            !small
                .buf
                .is_range_volatile_verified_for_cpu_gen(0x1000, 0x100, g1)
        );

        // Part C: `run_sync_actions_batched` skips verified volatile guarded
        // runs at the same `guest_cpu_write_gen` and resumes when it bumps.
        let bat = DeviceBackedFixture::new(0x4000);
        bat.ctx.sequence_number.store(1, Ordering::Relaxed);
        bat.ctx.guest_cpu_write_gen.store(1, Ordering::Release);
        bat.buf.synchronize_memory(0x1000, 0x4000);
        for iter in 0u32..8 {
            bat.ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
            bat.phys.write_untracked(0x1800, &iter.to_le_bytes());
            bat.phys
                .cpu_memory()
                .signal_memory_tracking(0x1000, PAGE_SIZE, true, false, None);
            bat.buf.synchronize_memory_exact(0x1000, PAGE_SIZE);
        }
        assert!(bat.buf.is_range_volatile_only_fast(0x1000, PAGE_SIZE));

        // First host sync uploads the volatile guarded page and stamps g1.
        bat.record_gpu_write(0x1000, 0x100, 2);
        bat.ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        bat.phys.write_untracked(0x1800, &[0x31, 0x32, 0x33, 0x34]);
        bat.ctx.run_sync_actions();
        let uploads_after_first = bat.renderer.cpu_sync_calls.load(Ordering::Relaxed);
        assert_eq!(
            bat.renderer.get_buffer_data(bat.buf.handle(), 0x800, 4),
            [0x31, 0x32, 0x33, 0x34]
        );

        // Second host sync on page 1 (leaving page 0 still GPU-modified and
        // stamped with g1) at the SAME `guest_cpu_write_gen` must skip re-hashing
        // page 0.
        bat.phys.write_untracked(0x1800, &[0x71, 0x72, 0x73, 0x74]);
        bat.record_gpu_write(0x2000, 0x100, 3);
        bat.ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        bat.ctx.run_sync_actions();
        assert_eq!(
            bat.renderer.cpu_sync_calls.load(Ordering::Relaxed),
            uploads_after_first,
            "verified volatile guarded span must skip redundant host_sync post upload at same cpu_gen"
        );

        // Bumping `guest_cpu_write_gen` must immediately sync fresh CPU bytes
        // on page 0 during the next host sync.
        bat.ctx.guest_cpu_write_gen.fetch_add(1, Ordering::AcqRel);
        bat.record_gpu_write(0x2000, 0x100, 4);
        bat.ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        bat.ctx.run_sync_actions();
        assert!(bat.renderer.cpu_sync_calls.load(Ordering::Relaxed) > uploads_after_first);
        assert_eq!(
            bat.renderer.get_buffer_data(bat.buf.handle(), 0x800, 4),
            [0x71, 0x72, 0x73, 0x74]
        );
    }

    #[test]
    fn active_external_flush_bounds_lift_to_faulted_page_until_gpu_write_idle() {
        // Part A: Active non-readback GPU arena (`!had_guest_readback &&
        // !had_guest_write_hit && !is_written_beside_gpu_data`) bounds lifts
        // to the faulted page (for both coalesced `removed_spans` and drained
        // empty spans) while `!is_gpu_write_idle()`, lifting all clean pages
        // once idle (`>= GPU_WRITE_IDLE_FRAMES`).
        let f = DeviceBackedFixture::new(0x4000);
        f.ctx.frame_number.store(10, Ordering::Relaxed);
        f.record_gpu_write(0x1000, 0x4000, 0x55);
        f.ctx.run_sync_actions();
        assert!((0..4).all(|p| f.is_armed(p)));

        // Non-guest/host flush on frame 10 (`delta == 0 < 2`): coalesces and
        // flushes all 4 pages (`removed_spans` non-empty) yet lifts ONLY page 0.
        f.guest_faults.store(false, Ordering::Relaxed);
        f.phys
            .cpu_memory()
            .signal_memory_tracking(0x1000, 1, false, false, None);
        assert_eq!(f.guest(0x1000, 0x4000), [0x55; 0x4000]);
        assert!(!f.buf.is_modified(0x1000, 0x4000));
        assert!(!f.is_armed(0));
        assert!((1..4).all(|p| f.is_armed(p)));

        // One frame later (`frame 11`, `delta == 1 < 2`): a guest read touching
        // already-flushed sibling page 1 (`removed_spans` empty) incurs ZERO
        // waits (does not set `had_guest_readback`) and lifts ONLY page 1.
        let waits_before = f.waits();
        f.guest_faults.store(true, Ordering::Relaxed);
        f.ctx.frame_number.store(11, Ordering::Relaxed);
        f.phys
            .cpu_memory()
            .signal_memory_tracking(0x2000, 1, false, false, None);
        assert_eq!(f.waits(), waits_before);
        assert!(!f.is_armed(1));
        assert!(f.is_armed(2) && f.is_armed(3));

        // Once GPU-write-idle (`frame 12`, `delta == 2`): touching page 2 lifts
        // all remaining clean pages at once.
        f.ctx.frame_number.store(12, Ordering::Relaxed);
        f.phys
            .cpu_memory()
            .signal_memory_tracking(0x3000, 1, false, false, None);
        assert!(!f.is_armed(2) && !f.is_armed(3));

        // Part B: Active guest-readback buffer (`had_guest_readback == true`)
        // lifts all clean/flushed pages immediately even on the same active
        // frame so sequential guest reads do not suffer page-by-page fault storms.
        let rb = DeviceBackedFixture::read_back(0x4000);
        rb.renderer.support_snapshots();
        rb.ctx.frame_number.store(10, Ordering::Relaxed);
        rb.record_gpu_write(0x1000, 0x4000, 0x66);
        rb.ctx.run_sync_actions();
        rb.renderer.retire(1);
        assert!((0..4).all(|p| rb.is_armed(p)));
        assert_eq!(rb.guest_read(), 0x66);
        assert!((0..4).all(|p| !rb.is_armed(p)));

        rb.record_gpu_write(0x1000, 0x4000, 0x77);
        rb.ctx.run_sync_actions();
        assert!((0..4).all(|p| rb.is_armed(p)));
        assert_eq!(rb.guest_read(), 0x77);
        assert!((0..4).all(|p| !rb.is_armed(p)));
    }

    #[test]
    fn incremental_arm_ahead_arms_clean_tail_preserves_guest_writes_and_self_disables() {
        // 48-page (192 KiB) clean granular arena.
        let f = DeviceBackedFixture::new(48 * PAGE_SIZE);
        f.buf.synchronize_memory(0x1000, 48 * PAGE_SIZE);

        // Pass 0 (`Full` arm): page 0 only, no arm-ahead.
        f.record_gpu_write(0x1000, 0x100, 1);
        f.ctx.run_sync_actions();
        assert!(f.is_armed(0));
        assert!(!f.is_armed(1));

        // Pass 1 (1st `Incremental` arm, `incremental_arm_count == 1 < 2`):
        // arms page 1 only, no arm-ahead yet.
        f.record_gpu_write(0x2000, 0x100, 2);
        f.ctx.run_sync_actions();
        assert!(f.is_armed(1));
        assert!(!f.is_armed(2));

        // Mark page 10 dirty so arm-ahead MUST stop strictly before page 10.
        f.guest_write(0x1000 + 10 * PAGE_SIZE, &[0xAA; 4]);

        // Pass 2 (2nd `Incremental` arm, `incremental_arm_count == 2 >= 2`):
        // arms page 2 AND clean unarmed pages 3..10, stopping before dirty page 10.
        f.record_gpu_write(0x3000, 0x100, 3);
        f.ctx.run_sync_actions();
        assert!((0..10).all(|p| f.is_armed(p)));
        assert!(
            !f.is_armed(10),
            "arm-ahead must stop immediately before a dirty page"
        );
        assert!(f.buf.did_arm_ahead.load(Ordering::Acquire));

        // Subsequent sequential GPU writes to pages 3..6 hit `covered_by_armed`
        // with ZERO additional guest reprotects.
        let reprotects_before = f.reprotects();
        for p in 3u64..6 {
            f.record_gpu_write(0x1000 + p * PAGE_SIZE, 0x100, (p + 1) as u8);
            f.ctx.run_sync_actions();
        }
        assert_eq!(f.reprotects(), reprotects_before);

        // Guest CPU write to armed-ahead clean page 8 (which has NO GPU-modified
        // range): incurs ZERO GPU waits, marks page 8 dirty so `synchronize_memory`
        // uploads the guest bytes cleanly, lifts the empty forward arm-ahead tail,
        // and monotonically steps `arm_ahead_level` down `0 -> 1` (`1 MiB -> 256 KiB`).
        let waits_before = f.waits();
        f.guest_write(0x1000 + 8 * PAGE_SIZE + 0x20, &[0xDE, 0xAD, 0xBE, 0xEF]);
        assert_eq!(f.waits(), waits_before);
        assert_eq!(f.buf.arm_ahead_level.load(Ordering::Acquire), 1);
        assert_eq!(f.buf.arm_ahead_bytes(), ARM_AHEAD_LEVEL_BYTES[1]);
        assert!(!f.is_armed(8));
        assert!(
            !f.is_armed(9),
            "one-time cleanup lifts clean arm-ahead tail"
        );
        assert!(
            (0..6).all(|p| f.is_armed(p)),
            "GPU-modified pages must remain protected"
        );

        // Verify the guest CPU write on armed-ahead page 8 was NOT lost!
        f.ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        f.buf.synchronize_memory(0x1000 + 8 * PAGE_SIZE, PAGE_SIZE);
        assert_eq!(
            f.renderer
                .get_buffer_data(f.buf.handle(), (8 * PAGE_SIZE + 0x20) as i32, 4),
            [0xDE, 0xAD, 0xBE, 0xEF]
        );

        // Once backed off all the way to level 3 (`0` bytes), a full re-arm on
        // page 20 followed by an incremental arm on page 21 MUST NOT arm ahead
        // clean page 22 (and forward-only never bleeds backward into page 19).
        f.buf.arm_ahead_level.store(3, Ordering::Release);
        assert_eq!(f.buf.arm_ahead_bytes(), 0);
        f.buf.synchronize_memory(0x1000, 48 * PAGE_SIZE);
        f.buf.invalidate_armed_state();
        f.record_gpu_write(0x1000 + 20 * PAGE_SIZE, 0x100, 0x20);
        f.ctx.run_sync_actions();
        assert!(f.is_armed(20));
        assert!(
            !f.is_armed(19),
            "forward-only arm-ahead must never bleed backward"
        );
        assert!(!f.is_armed(21));
        f.record_gpu_write(0x1000 + 21 * PAGE_SIZE, 0x100, 0x21);
        f.ctx.run_sync_actions();
        assert!(f.is_armed(21));
        assert!(
            !f.is_armed(22),
            "arm-ahead must remain permanently disabled at level 3"
        );

        // Even after 64+ subsequent clean arms, level 3 MUST NEVER re-escalate
        // back up into periodic SEH fault waves.
        for _ in 0..70 {
            f.buf.invalidate_armed_state();
            f.record_gpu_write(0x1000 + 23 * PAGE_SIZE, 0x100, 0x23);
            f.ctx.run_sync_actions();
        }
        assert_eq!(f.buf.arm_ahead_level.load(Ordering::Acquire), 3);
        assert_eq!(f.buf.arm_ahead_bytes(), 0);
        assert!(f.is_armed(23));
        assert!(
            !f.is_armed(24),
            "permanently disabled arm-ahead must never re-escalate on clean arms"
        );
        assert!(
            !f.is_armed(22),
            "forward-only arm-ahead must never bleed backward"
        );
    }

    #[test]
    fn full_arm_ahead_arms_one_mib_tail_and_self_disables_on_spurious_fault() {
        // 300-page (> 1 MiB) clean granular scratch arena.
        let total_pages = 300usize;
        let f = DeviceBackedFixture::new(total_pages as u64 * PAGE_SIZE);
        f.buf
            .synchronize_memory(0x1000, total_pages as u64 * PAGE_SIZE);

        // Full arm #1 on page 10 (`full_arm_count == 1 < 2`): no arm-ahead yet.
        f.record_gpu_write(0x1000 + 10 * PAGE_SIZE, 0x100, 1);
        f.ctx.run_sync_actions();
        assert!(f.is_armed(10));
        assert!(!f.is_armed(11));

        // Disarming 1 isolated page folds via the 4-entry `FaultPageRing` into
        // an incremental arm (avoiding `SyncArmPlan::Full`).
        let full_before = f.buf.full_arm_count.load(Ordering::Relaxed);
        f.guest_faults.store(false, Ordering::Relaxed);
        f.phys.cpu_memory().signal_memory_tracking(
            0x1000 + 10 * PAGE_SIZE,
            0x100,
            false,
            false,
            None,
        );
        f.guest_faults.store(true, Ordering::Relaxed);
        assert!(!f.is_armed(10));
        f.record_gpu_write(0x1000 + 11 * PAGE_SIZE, 0x100, 2);
        f.ctx.run_sync_actions();
        assert_eq!(
            f.buf.full_arm_count.load(Ordering::Relaxed),
            full_before,
            "single isolated fault disarm must fold incrementally via FaultPageRing"
        );
        assert!(f.is_armed(11));

        // Force Full arm #2 on page 12 (`full_arm_count == 2 >= 2`): arms page
        // 12 AND extends forward ONLY by `ARM_AHEAD_BYTES` (256 pages = 1 MiB:
        // pages 13..269) with zero backward bleed into page 9.
        f.buf.invalidate_armed_state();
        f.record_gpu_write(0x1000 + 12 * PAGE_SIZE, 0x100, 3);
        f.ctx.run_sync_actions();
        let tail_end = 13 + (ARM_AHEAD_BYTES / PAGE_SIZE) as usize;
        assert_eq!(tail_end, 269);
        assert!(f.buf.did_arm_ahead.load(Ordering::Acquire));
        assert!(
            !f.is_armed(9),
            "forward-only full arm-ahead must never bleed backward"
        );
        assert!((12..tail_end).all(|p| f.is_armed(p)));
        assert!(
            !f.is_armed(tail_end),
            "full arm-ahead must cap strictly at ARM_AHEAD_BYTES (1 MiB)"
        );

        // Sequential GPU writes inside the 1 MiB armed tail hit `covered_by_armed`
        // with ZERO additional OS reprotects.
        let reprotects_before = f.reprotects();
        for p in [13u64, 64, 128, 256, 268] {
            f.record_gpu_write(0x1000 + p * PAGE_SIZE, 0x100, (p & 0xFF) as u8);
            f.ctx.run_sync_actions();
        }
        assert_eq!(f.reprotects(), reprotects_before);

        // Spurious guest write to clean page 50 inside the 1 MiB tail incurs
        // ZERO GPU waits, preserves guest bytes, lifts the speculative tail,
        // and backs off `arm_ahead_level` (`0 -> 1`: 256 KiB).
        let f2 = DeviceBackedFixture::new(total_pages as u64 * PAGE_SIZE);
        f2.buf
            .synchronize_memory(0x1000, total_pages as u64 * PAGE_SIZE);
        f2.record_gpu_write(0x1000, 0x100, 1);
        f2.ctx.run_sync_actions();
        f2.buf.invalidate_armed_state();
        f2.record_gpu_write(0x2000, 0x100, 2);
        f2.ctx.run_sync_actions();
        assert!(f2.is_armed(50));

        let waits_before = f2.waits();
        f2.guest_write(0x1000 + 50 * PAGE_SIZE + 0x40, &[0x12, 0x34, 0x56, 0x78]);
        assert_eq!(f2.waits(), waits_before);
        assert_eq!(f2.buf.arm_ahead_level.load(Ordering::Acquire), 1);
        assert!(!f2.is_armed(50));
        assert!(!f2.is_armed(60));
        assert!(f2.is_armed(1), "GPU-modified page must remain armed");

        // Guest write on page 50 survives synchronization.
        f2.ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
        f2.buf
            .synchronize_memory(0x1000 + 50 * PAGE_SIZE, PAGE_SIZE);
        assert_eq!(
            f2.renderer
                .get_buffer_data(f2.buf.handle(), (50 * PAGE_SIZE + 0x40) as i32, 4),
            [0x12, 0x34, 0x56, 0x78]
        );

        // Once backed off to level 3 (`0` bytes), subsequent Full arm on page
        // 80 MUST NOT arm ahead clean page 81.
        f2.buf.arm_ahead_level.store(3, Ordering::Release);
        f2.buf
            .synchronize_memory(0x1000, total_pages as u64 * PAGE_SIZE);
        f2.buf.invalidate_armed_state();
        f2.record_gpu_write(0x1000 + 80 * PAGE_SIZE, 0x100, 0x44);
        f2.ctx.run_sync_actions();
        assert!(f2.is_armed(80));
        assert!(!f2.is_armed(81));

        // Active guest-readback buffers (`had_guest_readback == true`) must NEVER
        // speculatively arm ahead clean tail pages even on Full arm #2+.
        let rb = DeviceBackedFixture::read_back(32 * PAGE_SIZE);
        rb.record_gpu_write(0x2000, 0x100, 2);
        rb.ctx.run_sync_actions();
        assert!(rb.is_armed(1));
        assert!(
            !rb.is_armed(2),
            "guest-readback buffers must not speculatively arm ahead clean tail pages"
        );
    }

    #[test]
    fn prehash_scratch_high_water_copy_buf_reuses_without_clearing() {
        let mut scratch = PrehashScratch::default();

        // Allocate a 16 KiB high-water buffer and stamp non-zero sentinel bytes.
        let mut first = scratch.take_or_alloc_copy_buf(4 * PAGE_SIZE as usize);
        let first_ptr = first.as_ptr();
        assert_eq!(first.len(), 4 * PAGE_SIZE as usize);
        Arc::get_mut(&mut first).unwrap().fill(0x5A);
        scratch.active_copy_buf = Some(first);

        // Acquiring a smaller 4 KiB buffer recycles the exact same `Arc<Vec<u8>>`
        // WITHOUT clearing or zero-filling its high-water length.
        let second = scratch.take_or_alloc_copy_buf(PAGE_SIZE as usize);
        assert_eq!(second.as_ptr(), first_ptr);
        assert_eq!(second.len(), 4 * PAGE_SIZE as usize);
        assert_eq!(second[0], 0x5A);
        assert_eq!(second[4 * PAGE_SIZE as usize - 1], 0x5A);
        scratch.active_copy_buf = Some(second);
        scratch.recycle_active_copy_buf();

        // Pool retains up to `BDA_PREHASH_COPY_POOL_MAX` (16) buffers when
        // callers hold in-flight `Arc` clones, and prefers keeping larger
        // high-water allocations when full.
        let mut pinned = Vec::new();
        for i in 0..BDA_PREHASH_COPY_POOL_MAX {
            let arc = scratch.take_or_alloc_copy_buf((i + 1) * PAGE_SIZE as usize);
            pinned.push(Arc::clone(&arc));
            scratch.active_copy_buf = Some(arc);
        }
        scratch.recycle_active_copy_buf();
        assert_eq!(pinned.len(), BDA_PREHASH_COPY_POOL_MAX);
        assert_eq!(scratch.copy_buf_pool.len(), 16);
        pinned.clear();

        // Recycling an even larger buffer into a full pool replaces the smallest
        // idle buffer rather than dropping the new high-water allocation.
        let huge = Arc::new(vec![0x77u8; 32 * PAGE_SIZE as usize]);
        let huge_ptr = huge.as_ptr();
        scratch.active_copy_buf = Some(huge);
        let picked = scratch.take_or_alloc_copy_buf(8 * PAGE_SIZE as usize);
        assert_eq!(picked.as_ptr(), huge_ptr);
        assert_eq!(picked.len(), 32 * PAGE_SIZE as usize);
    }

    #[test]
    fn hash_only_prehash_changed_page_skips_rehash_and_matches_data_and_hashes() {
        for has_backing in [true, false] {
            let pages = 6usize;
            let total = pages as u64 * PAGE_SIZE;

            // Part A: Real hash-only `PrehashedRun` produces bit-identical host
            // data and stored hashes to a non-prehashed sync.
            let f_ref = HashedFixture::volatile(total);
            let f_pre = HashedFixture::volatile(total);
            f_ref.has_backing.store(has_backing, Ordering::Relaxed);
            f_pre.has_backing.store(has_backing, Ordering::Relaxed);

            for (p, val) in [(0u64, 0x31u8), (2, 0x52), (5, 0x73)] {
                let addr = 0x1000 + p * PAGE_SIZE;
                f_ref.phys.write_untracked(addr, &[val; 128]);
                f_pre.phys.write_untracked(addr, &[val; 128]);
            }

            let mut lo = Vec::with_capacity(pages);
            let mut hi = Vec::with_capacity(pages);
            let mut ok = Vec::with_capacity(pages);
            for p in 0..pages {
                let bytes =
                    f_pre
                        .phys
                        .get_span(0x1000 + p as u64 * PAGE_SIZE, PAGE_SIZE as usize, false);
                let (h0, h1) = hash_bytes_128(&bytes);
                lo.push(AtomicU64::new(h0));
                hi.push(AtomicU64::new(h1));
                ok.push(AtomicU8::new(1));
            }
            let pre = PrehashedRun {
                start_addr: 0x1000,
                page_count: pages,
                lo: &lo,
                hi: &hi,
                ok: &ok,
                copied: None,
            };

            let mut ref_findings = PageFindings::default();
            let mut pre_findings = PageFindings::default();
            let ref_counts = f_ref.buf.load_region_hashed_inner(
                0x1000,
                total,
                false,
                true,
                true,
                None,
                &mut ref_findings,
            );
            let pre_counts = f_pre.buf.load_region_hashed_inner(
                0x1000,
                total,
                false,
                true,
                true,
                Some(pre),
                &mut pre_findings,
            );
            assert_eq!(pre_counts, (3, 6));
            assert_eq!(pre_counts, ref_counts);
            assert_eq!(
                f_pre.host_data(0, total as i32),
                f_ref.host_data(0, total as i32)
            );
            assert_eq!(
                f_pre.buf.volatile_page_hashes.lock().hashes,
                f_ref.buf.volatile_page_hashes.lock().hashes
            );

            // Part B: Sentinel `pre_hash` on changed pages (both `first_miss_addr`
            // page 0 and mid-run page 3) proves `load_region_hashed_inner` copies
            // the guest bytes and stores `pre_hash` directly without re-hashing.
            let f_sent = HashedFixture::volatile(total);
            f_sent.has_backing.store(has_backing, Ordering::Relaxed);
            let orig_hashes: Vec<(u64, u64)> = {
                let vh = f_sent.buf.volatile_page_hashes.lock();
                (0..pages)
                    .map(|p| (vh.hashes[p].1, vh.hashes[p].2))
                    .collect()
            };
            f_sent.phys.write_untracked(0x1000, &[0xA5; 64]);
            f_sent
                .phys
                .write_untracked(0x1000 + 3 * PAGE_SIZE, &[0x5A; 64]);
            let sent0 = (0xDEAD_BEEF_1111_2222u64, 0xCAFE_BABE_3333_4444u64);
            let sent3 = (0x1234_5678_9ABC_DEF0u64, 0x0FED_CBA9_8765_4321u64);

            let mut s_lo = Vec::with_capacity(pages);
            let mut s_hi = Vec::with_capacity(pages);
            let mut s_ok = Vec::with_capacity(pages);
            for p in 0..pages {
                let (h0, h1) = match p {
                    0 => sent0,
                    3 => sent3,
                    _ => orig_hashes[p],
                };
                s_lo.push(AtomicU64::new(h0));
                s_hi.push(AtomicU64::new(h1));
                s_ok.push(AtomicU8::new(1));
            }
            let sent_pre = PrehashedRun {
                start_addr: 0x1000,
                page_count: pages,
                lo: &s_lo,
                hi: &s_hi,
                ok: &s_ok,
                copied: None,
            };
            let mut sent_findings = PageFindings::default();
            let sent_counts = f_sent.buf.load_region_hashed_inner(
                0x1000,
                total,
                false,
                true,
                true,
                Some(sent_pre),
                &mut sent_findings,
            );
            assert_eq!(sent_counts, (4, 6));
            assert_eq!(f_sent.host_data(0, 64), [0xA5; 64]);
            assert_eq!(f_sent.host_data((3 * PAGE_SIZE) as i32, 64), [0x5A; 64]);
            let vh = f_sent.buf.volatile_page_hashes.lock();
            assert_eq!(vh.hashes[0], (PAGE_SIZE as u32, sent0.0, sent0.1));
            assert_eq!(vh.hashes[3], (PAGE_SIZE as u32, sent3.0, sent3.1));
        }
    }

    #[test]
    fn synchronize_volatile_ubo_exact_uploads_changed_skips_unchanged_and_stamps_cpu_gen() {
        let f = HashedFixture::volatile(0x3000);
        f.has_backing.store(true, Ordering::Relaxed);

        // Non-BDA-exposed volatile UBO must ignore unrelated `bda_write_epoch`
        // bumps, skip unchanged pages with zero uploads, and stamp `cur_cpu_gen`.
        f.dispatch_bda_write();
        let mut uploaded = true;
        let mut full_pages = false;
        assert_eq!(
            f.uploads(|buf| {
                (uploaded, full_pages) = buf.synchronize_volatile_ubo_exact(0x1000, 0x2000, 7);
            }),
            0
        );
        assert!(!uploaded);
        assert!(full_pages);
        assert!(
            f.buf
                .is_range_volatile_verified_for_cpu_gen(0x1000, 0x2000, 7)
        );
        assert!(
            !f.buf
                .is_range_volatile_verified_for_cpu_gen(0x3000, 0x1000, 7)
        );

        // Calling again at the same `cur_cpu_gen` skips even already-stamped pages.
        f.phys.write_untracked(0x1005, &[0xAB]);
        assert_eq!(
            f.uploads(|buf| {
                (uploaded, full_pages) = buf.synchronize_volatile_ubo_exact(0x1000, 0x2000, 7);
            }),
            0
        );
        assert!(!uploaded);
        assert!(full_pages);

        // Next CPU write generation (`8`) detects the 1 mutated page (`0x1000`),
        // uploads only that page (skipping unchanged page `0x2000`), and stamps `8`.
        f.dispatch_bda_write();
        assert_eq!(
            f.uploads(|buf| {
                (uploaded, full_pages) = buf.synchronize_volatile_ubo_exact(0x1000, 0x2000, 8);
            }),
            1
        );
        assert!(uploaded);
        assert!(full_pages);
        assert_eq!(f.host_data(4, 3), [1, 0xAB, 1]);
        assert!(
            f.buf
                .is_range_volatile_verified_for_cpu_gen(0x1000, 0x2000, 8)
        );
    }

    #[test]
    fn synchronize_volatile_ubo_streaming_uploads_full_page_once_and_invalidates_hash() {
        let f = HashedFixture::volatile(0x3000);
        f.has_backing.store(true, Ordering::Relaxed);
        // Place `frame_number` inside the 14/16 hash-free streaming window
        // (`(frame & 15) >= 2`) and prime page 0's per-page `change_streak` to
        // `2` via two consecutive mutations (independent of buffer-wide
        // `volatile_changes_likely`).
        f.ctx.frame_number.store(2, Ordering::Relaxed);
        f.phys.write_untracked(0x1000, &[0x11; 16]);
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x100, 8),
                    (true, true)
                );
            }),
            1
        );
        f.phys.write_untracked(0x1000, &[0x22; 16]);
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x100, 9),
                    (true, true)
                );
            }),
            1
        );
        // Mark a DISJOINT page (page 2) GPU-modified to verify that non-overlapping
        // `has_modified_ranges` no longer forces page 0 onto the slow fallback.
        f.buf.signal_modified(0x3000, 0x100, BufferStage::Compute);

        // Mutate chunk 0 (`+0x000`), chunk 1 (`+0x100`), and chunk 2 (`+0x200`) on page 0.
        f.phys.write_untracked(0x1000, &[0xA0; 16]);
        f.phys.write_untracked(0x1100, &[0xB1; 16]);
        f.phys.write_untracked(0x1200, &[0xC2; 16]);

        // 1) Syncing `[0x1000, 0x1100)` at cpu_gen=10 streams the FULL 4 KiB
        //    page ONCE hash-free (covering +0x000, +0x100, and +0x200), sets
        //    `VOLATILE_HASH_CLEARED_BIT`, and reports `full_pages == true`.
        f.renderer.batches.lock().unwrap().clear();
        let mut uploaded = false;
        let mut full_pages = false;
        assert_eq!(
            f.uploads(|buf| {
                (uploaded, full_pages) = buf.synchronize_volatile_ubo_exact(0x1000, 0x100, 10);
            }),
            1
        );
        assert!(uploaded);
        assert!(full_pages);
        let packed0 =
            f.buf.volatile_page_verified_cpu_gen.get().unwrap()[0].load(Ordering::Acquire);
        assert_ne!(packed0 & Buffer::VOLATILE_HASH_CLEARED_BIT, 0);
        assert_eq!(Buffer::volatile_page_streak(packed0), 3);
        assert_eq!(f.host_data(0x000, 4), [0xA0; 4]);
        assert_eq!(f.host_data(0x100, 4), [0xB1; 4]);
        assert_eq!(f.host_data(0x200, 4), [0xC2; 4]);
        assert!(
            f.buf
                .is_range_volatile_verified_for_cpu_gen(0x1000, 0x100, 10)
        );
        assert!(
            f.buf
                .is_range_volatile_verified_for_cpu_gen(0x1100, 0x100, 10)
        );
        assert!(
            f.buf
                .is_range_volatile_verified_for_cpu_gen(0x1200, 0x100, 10)
        );

        // 2) Repeat binds on any slice of page 0 at the SAME cpu_gen=10 emit ZERO uploads.
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x100, 10),
                    (false, true)
                );
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1200, 0x100, 10),
                    (false, true)
                );
            }),
            0
        );

        // 3) Mutate guest memory back to the pre-streaming pattern (`[0x22; 16]`):
        //    because the streaming path invalidated the stale pre-streaming
        //    4 KiB hash, `synchronize_memory_exact(0x1000, 0x1000)` must NOT
        //    mistake the old hash for current and MUST upload the mutation.
        f.phys.write_untracked(0x1000, &[0x22; 16]);
        f.phys.write_untracked(0x1100, &[0x22; 16]);
        f.phys.write_untracked(0x1200, &[0x22; 16]);
        f.next_sequence();
        assert_eq!(
            f.uploads(|buf| buf.synchronize_memory_exact(0x1000, 0x1000)),
            1
        );
        assert_eq!(f.host_data(0x000, 4), [0x22; 4]);
        assert_eq!(f.host_data(0x100, 4), [0x22; 4]);
        assert_eq!(f.host_data(0x200, 4), [0x22; 4]);
    }

    #[test]
    fn synchronize_volatile_ubo_per_page_streak_mixed_streaming_and_non_granular() {
        let f = HashedFixture::volatile(0x3000);
        f.has_backing.store(true, Ordering::Relaxed);
        f.ctx.frame_number.store(2, Ordering::Relaxed);

        // Prime page 0 to `streak == 2` while keeping page 1 unchanged (`streak == 0`).
        f.phys.write_untracked(0x1000, &[0x31; 16]);
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x2000, 1),
                    (true, true)
                );
            }),
            1
        );
        f.phys.write_untracked(0x1000, &[0x32; 16]);
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x2000, 2),
                    (true, true)
                );
            }),
            1
        );
        let pages = f.buf.volatile_page_verified_cpu_gen.get().unwrap();
        assert_eq!(
            Buffer::volatile_page_streak(pages[0].load(Ordering::Acquire)),
            2
        );
        assert_eq!(
            Buffer::volatile_page_streak(pages[1].load(Ordering::Acquire)),
            0
        );

        // Mixed bind covering page 0 (`streak == 2`) + page 1 (`streak == 0`):
        // page 0 streams hash-free (setting `VOLATILE_HASH_CLEARED_BIT`) while
        // unchanged page 1 hashes in-place and emits ZERO upload!
        f.phys.write_untracked(0x1000, &[0x33; 16]);
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x2000, 3),
                    (true, true)
                );
            }),
            1
        );
        assert_ne!(
            pages[0].load(Ordering::Acquire) & Buffer::VOLATILE_HASH_CLEARED_BIT,
            0
        );
        assert_eq!(
            pages[1].load(Ordering::Acquire) & Buffer::VOLATILE_HASH_CLEARED_BIT,
            0
        );
        assert_eq!(f.host_data(0, 4), [0x33; 4]);

        // Frame 16 stays inside the 62/64 streaming window (`(16 & 63) >= 2`).
        f.ctx.frame_number.store(16, Ordering::Relaxed);
        f.phys.write_untracked(0x1000, &[0x34; 16]);
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x1000, 4),
                    (true, true)
                );
            }),
            1
        );
        assert_ne!(
            pages[0].load(Ordering::Acquire) & Buffer::VOLATILE_HASH_CLEARED_BIT,
            0
        );

        // Sampling frame 64 (`(64 & 63) == 0`) re-seeds page 0 (`streak = 1`,
        // `VOLATILE_HASH_CLEARED_BIT = 0`), then frame 65 without mutations
        // matches and resets `streak = 0`.
        f.ctx.frame_number.store(64, Ordering::Relaxed);
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x1000, 5),
                    (true, true)
                );
            }),
            1
        );
        assert_eq!(
            pages[0].load(Ordering::Acquire) & Buffer::VOLATILE_HASH_CLEARED_BIT,
            0
        );
        assert_eq!(
            Buffer::volatile_page_streak(pages[0].load(Ordering::Acquire)),
            1
        );

        f.ctx.frame_number.store(65, Ordering::Relaxed);
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x1000, 6),
                    (false, true)
                );
            }),
            0
        );
        assert_eq!(
            Buffer::volatile_page_streak(pages[0].load(Ordering::Acquire)),
            0
        );

        // Non-granular (`<= 4 KiB`) volatile UBO returns `(false, true)` when
        // unchanged or already verified at `cur_cpu_gen`, and `(true, true)` on change.
        let ng = HashedFixture::volatile(0x1000);
        ng.has_backing.store(true, Ordering::Relaxed);
        assert!(!ng.buf.use_granular);
        assert_eq!(
            ng.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x100, 10),
                    (false, true)
                );
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x100, 10),
                    (false, true)
                );
            }),
            0
        );
        ng.phys.write_untracked(0x1000, &[0x7E; 16]);
        assert_eq!(
            ng.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x100, 11),
                    (true, true)
                );
            }),
            1
        );
        assert_eq!(ng.host_data(0, 4), [0x7E; 4]);

        // `publish_force_dirty` on an unbound (`kinds == 0`) buffer must NOT
        // bump `GLOBAL_FDG_UBO`, while a `BOUND_KIND_UBO` buffer must.
        let (unbound_buf, _r, _c) = make_test_buffer(0x1000, 0x1000);
        let fdg_before = global_buffer_fdg_for_kind(BOUND_KIND_UBO);
        unbound_buf.publish_force_dirty();
        assert_eq!(global_buffer_fdg_for_kind(BOUND_KIND_UBO), fdg_before);
        unbound_buf.mark_bound_kind(BOUND_KIND_UBO);
        unbound_buf.publish_force_dirty();
        assert!(global_buffer_fdg_for_kind(BOUND_KIND_UBO) > fdg_before);

        // `ARM_AHEAD_MAX_BYTES` stays capped at `ARM_AHEAD_BYTES` (`1 MiB`)
        // regardless of buffer size or incremental arm count.
        assert_eq!(ARM_AHEAD_MAX_BYTES, ARM_AHEAD_BYTES);
        unbound_buf
            .incremental_arm_count
            .store(16, Ordering::Relaxed);
        assert_eq!(unbound_buf.arm_ahead_bytes(), ARM_AHEAD_BYTES);
        unbound_buf.size.store(16 * 1024 * 1024, Ordering::Relaxed);
        assert_eq!(unbound_buf.arm_ahead_bytes(), ARM_AHEAD_BYTES);
    }

    #[test]
    fn readback_submit_pacer_retains_held_back_window_across_later_submit_until_completed() {
        let pacer = ReadbackSubmitPacer::new();
        let initial_burst = ReadbackSubmitPacer::RESULTS.burst;
        // Exhaust initial Results burst on syncs 1..=initial_burst.
        for sync in 1..=initial_burst {
            pacer.note_readback_written(ReadbackTier::Results);
            assert!(pacer.should_submit(sync, || 1));
        }
        // Sync 20 is held back for want of a token.
        pacer.note_readback_written(ReadbackTier::Results);
        assert!(!pacer.should_submit(20, || 1));

        // Later strict sync (e.g. sync 21) flushes the command buffer via
        // `note_submitted()`, which clears `written_since_submit` WITHOUT
        // wiping the held-back record for sync 20.
        pacer.note_submitted();
        assert!(!pacer.results.written_since_submit.load(Ordering::Acquire));

        // Stalling on sync 20 while GPU is only at `completed_sync = 19`
        // properly classifies as HeldBack and adapts `burst += 1`.
        assert!(pacer.note_stall_at(20, 19));
        assert_eq!(pacer.results.bucket.lock().burst, initial_burst + 1);

        // Second held-back window at sync 30 flushed by a later submit expires
        // once `completed_sync >= 30`.
        pacer.note_readback_written(ReadbackTier::Results);
        assert!(!pacer.should_submit(30, || 1));
        pacer.note_submitted();
        assert!(!pacer.note_stall_at(30, 30));
        assert_eq!(pacer.results.bucket.lock().burst, initial_burst + 1);
    }

    #[test]
    fn volatile_ubo_fast_hash_parity_skips_mutex_and_invalidates_on_clear_verified_cpu_gen() {
        let f = HashedFixture::volatile(0x3000);
        f.has_backing.store(true, Ordering::Relaxed);
        f.ctx.frame_number.store(2, Ordering::Relaxed);

        // First call seeds `volatile_fast_hashes` from `volatile_page_hashes`.
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x2000, 1),
                    (false, true)
                );
            }),
            0
        );
        let fh = f
            .buf
            .volatile_fast_hashes
            .get()
            .expect("fast hash array initialized");
        let vh_tag0 = Buffer::fast_hash_tag(f.buf.volatile_page_hashes.lock().hashes[0].1);
        let vh_tag1 = Buffer::fast_hash_tag(f.buf.volatile_page_hashes.lock().hashes[1].1);
        assert_eq!(fh[0].load(Ordering::Acquire), vh_tag0);
        assert_eq!(fh[1].load(Ordering::Acquire), vh_tag1);

        // Subsequent unchanged call at a new `cur_cpu_gen` hits the lock-free
        // fast path: ZERO uploads AND `vh.history[0..2].unchanged_checks` stays
        // untouched (proving `volatile_page_hashes.lock()` was bypassed).
        let checks_before = {
            let vh = f.buf.volatile_page_hashes.lock();
            (
                vh.history[0].unchanged_checks,
                vh.history[1].unchanged_checks,
            )
        };
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x2000, 2),
                    (false, true)
                );
            }),
            0
        );
        let checks_after = {
            let vh = f.buf.volatile_page_hashes.lock();
            (
                vh.history[0].unchanged_checks,
                vh.history[1].unchanged_checks,
            )
        };
        assert_eq!(checks_after, checks_before);

        // Mutating page 0 mismatches `fast_hashes[0]`, uploads page 0, and
        // updates `fast_hashes[0]` to match the new `vh.hashes[0].1`.
        f.phys.write_untracked(0x1000, &[0x99; 16]);
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x2000, 3),
                    (true, true)
                );
            }),
            1
        );
        let updated_tag0 = Buffer::fast_hash_tag(f.buf.volatile_page_hashes.lock().hashes[0].1);
        assert_ne!(updated_tag0, vh_tag0);
        assert_eq!(fh[0].load(Ordering::Acquire), updated_tag0);
        assert_eq!(fh[1].load(Ordering::Acquire), vh_tag1);

        // `clear_volatile_verified_cpu_gen_range` must invalidate `fast_hashes`
        // for the cleared page range while preserving disjoint pages.
        f.buf
            .clear_volatile_verified_cpu_gen_range(0x1000, PAGE_SIZE);
        assert_eq!(fh[0].load(Ordering::Acquire), 0);
        assert_eq!(fh[1].load(Ordering::Acquire), vh_tag1);
    }

    #[test]
    fn bda_exposed_volatile_ubo_uses_packed_fast_hashes_streaming_and_wraparound() {
        let f = HashedFixture::volatile(0x2000);
        f.has_backing.store(true, Ordering::Relaxed);
        f.ctx.frame_number.store(2, Ordering::Relaxed);
        assert!(f.buf.expose_to_bda(&Arc::new(BdaDirtyQueue::default())));
        // Advance BDA epoch so `may_hold_bda_writes()` becomes true!
        f.ctx.bda_write_epoch.store(5, Ordering::Release);
        assert!(f.buf.may_hold_bda_writes());

        // Seed fast hashes at epoch 5 (streak 0 -> 1 -> 2 to enter streaming).
        f.phys.write_untracked(0x1000, &[0x11; 16]);
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, PAGE_SIZE, 1),
                    (true, true)
                );
            }),
            1
        );
        f.phys.write_untracked(0x1000, &[0x22; 16]);
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, PAGE_SIZE, 2),
                    (true, true)
                );
            }),
            1
        );
        // Same epoch 5, unchanged bytes at new `cpu_gen = 3`: lock-free fast
        // hash matches `(hash48, epoch=5)` -> ZERO uploads!
        let checks_before = f.buf.volatile_page_hashes.lock().history[0].unchanged_checks;
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, PAGE_SIZE, 3),
                    (false, true)
                );
            }),
            0
        );
        assert_eq!(
            f.buf.volatile_page_hashes.lock().history[0].unchanged_checks,
            checks_before,
            "BDA-exposed unchanged page at same bda_epoch must bypass vh.lock()"
        );

        // BDA epoch advances 5 -> 6 with UNCHANGED guest bytes: exact BDA ABA
        // parity requires re-uploading via single-pass streaming (zero vh.lock)!
        f.ctx.bda_write_epoch.store(6, Ordering::Release);
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, PAGE_SIZE, 4),
                    (true, true)
                );
            }),
            1
        );
        let fh = f.buf.volatile_fast_hashes.get().expect("fast hashes");
        assert_eq!(fh[0].load(Ordering::Acquire) >> 48, 6);

        // 16-bit wraparound (`6 -> 0x1_0006`, same low 16 bits!): must clear
        // fast hashes and re-upload cleanly (zero 16-bit ABA!).
        f.ctx.bda_write_epoch.store(0x1_0006, Ordering::Release);
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, PAGE_SIZE, 5),
                    (true, true)
                );
            }),
            1
        );
        assert_eq!(f.buf.volatile_fast_bda_epoch_hi.load(Ordering::Acquire), 1);
        assert_eq!(fh[0].load(Ordering::Acquire) >> 48, 6);
    }

    #[test]
    fn external_flush_already_done_coalesces_bounded_window_and_skips_stale_pages() {
        // 96-page (`384 KiB`) granular readback buffer.
        let total_pages = 96usize;
        let f = DeviceBackedFixture::read_back(total_pages as u64 * PAGE_SIZE);
        f.buf
            .synchronize_memory(0x1000, total_pages as u64 * PAGE_SIZE);

        // Arm all 96 pages on `sync_all`, then retire `sync_all` everywhere via
        // early write-back (`may_lift = false`, leaving all 96 pages armed).
        let sync_all = f.ctx.sync_number();
        f.record_gpu_write(0x1000, total_pages as u64 * PAGE_SIZE, 5);
        f.ctx.run_sync_actions();
        f.renderer.current_sync.store(sync_all, Ordering::Release);
        f.buf
            .write_back_retired(0x1000, total_pages as u64 * PAGE_SIZE, false);
        // Record a fresh still-in-flight (`sync > sync_all`) GPU-modified range
        // on page 24 (inside `[20 - 16, 20 + 64)`) while page 90 stays outside.
        f.record_gpu_write(0x1000 + 24 * PAGE_SIZE, 0x100, 9);
        f.ctx.run_sync_actions();
        assert!(f.is_armed(4));
        assert!(f.is_armed(20));
        assert!(f.is_armed(24));
        assert!(f.is_armed(83));
        assert!(f.is_armed(90));

        // Guest read fault on already-written-back page 20 (`already_done`):
        // lifts clean pages across `[20 - 16, 20 + 64)` = `[4..84)`, skips
        // stale page 24, and leaves pages outside the bounded window (`< 4` and
        // `>= 84`) armed.
        let fault_addr = 0x1000 + 20 * PAGE_SIZE;
        f.phys
            .cpu_memory()
            .signal_memory_tracking(fault_addr, 1, false, false, None);
        assert_eq!(f.phys.get_span(fault_addr, 1, false)[0], 5);
        assert!(f.is_armed(3), "before -64 KiB window stays armed");
        assert!(!f.is_armed(4), "at -64 KiB window start lifts");
        assert!(!f.is_armed(20), "faulted page lifts");
        assert!(f.is_armed(24), "stale GPU-modified page must stay armed");
        assert!(!f.is_armed(25), "clean neighbor after stale page lifts");
        assert!(!f.is_armed(83), "inside +256 KiB window lifts");
        assert!(f.is_armed(84), "at +256 KiB window end stays armed");
        assert!(f.is_armed(90), "far outside window stays armed");
    }

    #[test]
    fn synchronize_volatile_ubo_inline_dirty_flushes_inline_only_and_non_granular_fast_hash() {
        // Part A: Granular volatile UBO with verified `cur_cpu_gen` receives
        // an inline dirty write (`force_dirty_ubo_inline`). `mark_dirty_without_clear`
        // preserves `cur_cpu_gen` and `streak`, `is_range_volatile_verified_for_cpu_gen`
        // rejects while inline dirty overlaps, `is_range_volatile_verified_ignoring_inline`
        // stays true, unchanged `streak >= 2` skips blind streaming via fast hash,
        // and `synchronize_volatile_ubo_exact` flushes ONLY the 64-byte inline span
        // at the same `cur_cpu_gen` (even on sampling frames) and does a single upload
        // when both inline dirty and `cur_cpu_gen` bump together.
        let f = HashedFixture::volatile(0x3000);
        f.has_backing.store(true, Ordering::Relaxed);
        f.ctx.frame_number.store(2, Ordering::Relaxed);

        // Prime page 0 to `streak == 3`.
        f.phys.write_untracked(0x1000, &[0x11; 16]);
        assert_eq!(
            f.buf.synchronize_volatile_ubo_exact(0x1000, 0x2000, 7),
            (true, true)
        );
        f.phys.write_untracked(0x1000, &[0x22; 16]);
        assert_eq!(
            f.buf.synchronize_volatile_ubo_exact(0x1000, 0x2000, 8),
            (true, true)
        );
        f.phys.write_untracked(0x1000, &[0x2A; 16]);
        assert_eq!(
            f.buf.synchronize_volatile_ubo_exact(0x1000, 0x2000, 9),
            (true, true)
        );
        // Unchanged `streak == 3` page at `cpu_gen = 10` matches `volatile_fast_hashes`,
        // skips blind uploading completely (zero uploads), and decays `3 -> 0`.
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x2000, 10),
                    (false, true)
                );
            }),
            0
        );
        // Mutating page 0 at `cpu_gen = 11` mismatches fast hash, streams full page 0,
        // and advances `0 -> 1`.
        f.phys.write_untracked(0x1000, &[0x33; 16]);
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x2000, 11),
                    (true, true)
                );
            }),
            1
        );
        let pages = f.buf.volatile_page_verified_cpu_gen.get().unwrap();
        assert_eq!(
            Buffer::volatile_page_streak(pages[0].load(Ordering::Acquire)),
            1
        );
        assert!(
            f.buf
                .is_range_volatile_verified_for_cpu_gen(0x1000, 0x2000, 11)
        );

        // Inline 64-byte update on page 0 at the SAME `cpu_gen = 11`.
        f.phys.write_untracked(0x1040, &[0x5A; 64]);
        f.buf.force_dirty_ubo_inline(0x1040, 64);
        assert!(
            !f.buf
                .is_range_volatile_verified_for_cpu_gen(0x1000, 0x2000, 11),
            "overlapping inline dirty must prevent volatile verified fast-hit"
        );
        assert!(
            f.buf
                .is_range_volatile_verified_ignoring_inline(0x1000, 0x2000, 11),
            "inline-only fast path must still recognize verified cur_cpu_gen"
        );
        assert!(
            f.buf
                .is_range_volatile_verified_for_cpu_gen(0x2000, 0x1000, 11),
            "disjoint page stays verified"
        );
        // `cur_cpu_gen` and `streak` stay preserved on page 0.
        let packed0 = pages[0].load(Ordering::Acquire);
        assert_eq!(packed0 & !Buffer::VOLATILE_META_MASK, 11);
        assert_eq!(Buffer::volatile_page_streak(packed0), 1);

        let fdg_after = f.buf.force_dirty_gen();
        f.bytes_read.store(0, Ordering::Relaxed);
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x2000, 11),
                    (true, true)
                );
            }),
            1
        );
        assert_eq!(
            f.bytes_read.load(Ordering::Relaxed),
            64,
            "only the 64-byte inline dirty span may be uploaded"
        );
        assert_eq!(f.buf.synced_fdg(), fdg_after);
        assert_eq!(f.host_data(0x40, 4), [0x5A; 4]);
        assert!(
            f.buf
                .is_range_volatile_verified_for_cpu_gen(0x1000, 0x2000, 11)
        );

        // Both inline dirty AND `cur_cpu_gen` bump (`11 -> 12`) must emit ONLY
        // 1 full-page upload (never inline + full-page double upload).
        f.phys.write_untracked(0x1080, &[0x7B; 64]);
        f.buf.force_dirty_ubo_inline(0x1080, 64);
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x2000, 12),
                    (true, true)
                );
            }),
            1
        );
        assert_eq!(f.host_data(0x80, 4), [0x7B; 4]);
        assert!(
            f.buf
                .is_range_volatile_verified_for_cpu_gen(0x1000, 0x2000, 12)
        );

        // Part B: Non-granular (`<= 4 KiB`) volatile UBO uses `volatile_fast_hashes`
        // (bypassing `vh.lock()` on unchanged `cur_cpu_gen` bumps) and flushes
        // inline dirties directly without double uploads.
        let ng = HashedFixture::volatile(0x1000);
        ng.has_backing.store(true, Ordering::Relaxed);
        ng.ctx.frame_number.store(2, Ordering::Relaxed);
        assert!(!ng.buf.use_granular);
        assert_eq!(
            ng.buf.synchronize_volatile_ubo_exact(0x1000, 0x100, 1),
            (false, true)
        );
        let ng_fh = ng
            .buf
            .volatile_fast_hashes
            .get()
            .expect("non-granular fast hash initialized");
        assert_ne!(ng_fh[0].load(Ordering::Acquire), 0);

        let checks_before = ng.buf.volatile_page_hashes.lock().history[0].unchanged_checks;
        assert_eq!(
            ng.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x100, 2),
                    (false, true)
                );
            }),
            0
        );
        assert_eq!(
            ng.buf.volatile_page_hashes.lock().history[0].unchanged_checks,
            checks_before,
            "non-granular fast hash must skip volatile_page_hashes.lock() on unchanged cpu_gen bump"
        );

        // Inline 32-byte write at same `cpu_gen = 2` flushes ONLY those 32 bytes.
        ng.phys.write_untracked(0x1080, &[0xC3; 32]);
        ng.buf.force_dirty_ubo_inline(0x1080, 32);
        assert!(
            !ng.buf
                .is_range_volatile_verified_for_cpu_gen(0x1000, 0x100, 2)
        );
        assert!(
            ng.buf
                .is_range_volatile_verified_ignoring_inline(0x1000, 0x100, 2)
        );
        ng.bytes_read.store(0, Ordering::Relaxed);
        assert_eq!(
            ng.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x100, 2),
                    (true, true)
                );
            }),
            1
        );
        assert_eq!(ng.bytes_read.load(Ordering::Relaxed), 32);
        assert_eq!(ng.host_data(0x80, 4), [0xC3; 4]);

        // Inline 32-byte write + `cur_cpu_gen` bump (`2 -> 3`) emits ONLY 1 upload.
        ng.phys.write_untracked(0x10A0, &[0xD4; 32]);
        ng.buf.force_dirty_ubo_inline(0x10A0, 32);
        assert_eq!(
            ng.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x100, 3),
                    (true, true)
                );
            }),
            1
        );
        assert_eq!(ng.host_data(0xA0, 4), [0xD4; 4]);
    }

    #[test]
    fn readback_submit_pacer_shrinks_multi_sync_late_held_back_window() {
        let pacer = ReadbackSubmitPacer::new();
        let initial_burst = ReadbackSubmitPacer::RESULTS.burst;
        for sync in 1..=initial_burst {
            pacer.note_readback_written(ReadbackTier::Results);
            assert!(pacer.should_submit(sync, || 1));
        }
        // Hold back a 3-sync burst: 30, 31, 32.
        for sync in 30..=32 {
            pacer.note_readback_written(ReadbackTier::Results);
            assert!(!pacer.should_submit(sync, || 1));
        }
        pacer.note_submitted();

        // Stalling on 30 shrinks window to (31, 32), 31 shrinks to (32, 32),
        // 32 clears the window — each stall classifies as HeldBack and adapts burst.
        assert!(pacer.note_stall_at(30, 29));
        assert_eq!(pacer.results.bucket.lock().burst, initial_burst + 1);
        assert!(
            !pacer.note_stall_at(30, 29),
            "already-accounted sync does not double-count"
        );
        assert!(pacer.note_stall_at(31, 30));
        assert_eq!(pacer.results.bucket.lock().burst, initial_burst + 2);
        assert!(pacer.note_stall_at(32, 31));
        assert_eq!(pacer.results.bucket.lock().burst, initial_burst + 3);
        assert!(!pacer.note_stall_at(32, 31));
    }

    #[test]
    fn signal_modified_discrete_gpu_settled_fast_path_clears_volatile_verified() {
        // Default `MockContextOps` reports `DedicatedMemory` (`can_swap_backing == true`).
        let f = HashedFixture::volatile(0x3000);
        assert!(f.buf.can_swap_backing);
        assert!(f.buf.backing_settled.load(Ordering::Acquire));

        let g1 = compact_cpu_gen(1);
        f.buf
            .mark_range_volatile_verified_for_cpu_gen(0x1000, 0x1000, g1);
        assert!(
            f.buf
                .is_range_volatile_verified_for_cpu_gen(0x1000, 0x1000, g1)
        );

        // First GPU write initializes `modified_ranges`, sets `sync_action_registered`,
        // and clears `volatile_verified_cpu_gen`.
        f.buf.signal_modified(0x1000, 0x100, BufferStage::Compute);
        assert!(f.buf.sync_action_registered.load(Ordering::Acquire));
        assert!(
            !f.buf
                .is_range_volatile_verified_for_cpu_gen(0x1000, 0x1000, g1)
        );

        // Re-stamp page 0 and issue a repeat GPU write to the SAME covered range
        // within the SAME sync number: hits the zero-lock `backing_settled` fast
        // path even on a discrete GPU (`can_swap_backing == true`), updating
        // `last_signal_bda_epoch` AND still clearing `volatile_verified_cpu_gen`!
        f.buf
            .mark_range_volatile_verified_for_cpu_gen(0x1000, 0x1000, g1);
        assert!(
            f.buf
                .is_range_volatile_verified_for_cpu_gen(0x1000, 0x1000, g1)
        );
        f.ctx.bda_write_epoch.store(42, Ordering::Release);
        let sync_regs_before = f.ctx.sync_actions.lock().unwrap().len();
        let gfdg_before = f.buf.granular_fdg();
        f.buf.signal_modified(0x1000, 0x100, BufferStage::Compute);
        assert_eq!(f.ctx.sync_actions.lock().unwrap().len(), sync_regs_before);
        assert_eq!(f.buf.last_signal_bda_epoch.load(Ordering::Acquire), 42);
        assert!(
            f.buf.granular_fdg() > gfdg_before,
            "clearing a live verified cpu_gen stamp must bump granular_fdg for CachedSlot soundness"
        );
        assert!(
            !f.buf
                .is_range_volatile_verified_for_cpu_gen(0x1000, 0x1000, g1),
            "discrete-GPU fast path in signal_modified must preserve clear_volatile_verified_cpu_gen_range"
        );
    }

    #[test]
    fn streaming_volatile_ubo_streak3_skips_prefilter_and_decays_when_unchanged() {
        let f = HashedFixture::volatile(0x2000);
        f.has_backing.store(true, Ordering::Relaxed);
        f.ctx.frame_number.store(2, Ordering::Relaxed);

        // 3 consecutive mutations: streak 0 -> 1 -> 2 -> 3 (saturated).
        f.phys.write_untracked(0x1000, &[0x11; 16]);
        assert_eq!(
            f.buf.synchronize_volatile_ubo_exact(0x1000, 0x1000, 1),
            (true, true)
        );
        f.phys.write_untracked(0x1000, &[0x22; 16]);
        assert_eq!(
            f.buf.synchronize_volatile_ubo_exact(0x1000, 0x1000, 2),
            (true, true)
        );
        f.phys.write_untracked(0x1000, &[0x33; 16]);
        assert_eq!(
            f.buf.synchronize_volatile_ubo_exact(0x1000, 0x1000, 3),
            (true, true)
        );
        let pages = f.buf.volatile_page_verified_cpu_gen.get().unwrap();
        assert_eq!(
            Buffer::volatile_page_streak(pages[0].load(Ordering::Acquire)),
            3
        );

        // Real mutation at `streak == 3` uploads immediately and keeps `streak == 3`.
        f.phys.write_untracked(0x1000, &[0x44; 16]);
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x1000, 4),
                    (true, true)
                );
            }),
            1
        );
        assert_eq!(f.host_data(0, 4), [0x44; 4]);
        assert_eq!(
            Buffer::volatile_page_streak(pages[0].load(Ordering::Acquire)),
            3
        );

        // Steady (unchanged) page at `streak == 3` skips committing the staging
        // upload (`uploads == 0`, returns `(false, true)`) and immediately decays
        // `streak` 3 -> 0 so subsequent unchanged checks stay on the zero-lock
        // `fast_hashes` pre-filter without touching `BatchStream`.
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x1000, 5),
                    (false, true)
                );
            }),
            0
        );
        assert_eq!(
            Buffer::volatile_page_streak(pages[0].load(Ordering::Acquire)),
            0
        );

        // Subsequent unchanged bump at `streak == 0` stays on the zero-lock
        // `fast_hashes` pre-filter (zero uploads, `vh.history[0]` untouched).
        let vh_checks_before = f.buf.volatile_page_hashes.lock().history[0].unchanged_checks;
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x1000, 6),
                    (false, true)
                );
            }),
            0
        );
        assert_eq!(
            f.buf.volatile_page_hashes.lock().history[0].unchanged_checks,
            vh_checks_before
        );

        // Re-mutating promotes `0 -> 1 -> 2 -> 3` again cleanly.
        for (cpu_gen, byte, expected_streak) in [(7, 0x55u8, 1), (8, 0x66u8, 2), (9, 0x77u8, 3)] {
            f.phys.write_untracked(0x1000, &[byte; 16]);
            assert_eq!(
                f.uploads(|buf| {
                    assert_eq!(
                        buf.synchronize_volatile_ubo_exact(0x1000, 0x1000, cpu_gen),
                        (true, true)
                    );
                }),
                1
            );
            assert_eq!(f.host_data(0, 4), [byte; 4]);
            assert_eq!(
                Buffer::volatile_page_streak(pages[0].load(Ordering::Acquire)),
                expected_streak
            );
        }

        // Unchanged check at `streak == 3` decays immediately `3 -> 0` in 1 step.
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x1000, 10),
                    (false, true)
                );
            }),
            0
        );
        assert_eq!(
            Buffer::volatile_page_streak(pages[0].load(Ordering::Acquire)),
            0
        );

        // Follow-up unchanged check at `streak == 0` stays on zero-lock pre-filter.
        let vh_checks_before = f.buf.volatile_page_hashes.lock().history[0].unchanged_checks;
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x1000, 11),
                    (false, true)
                );
            }),
            0
        );
        assert_eq!(
            Buffer::volatile_page_streak(pages[0].load(Ordering::Acquire)),
            0
        );
        assert_eq!(
            f.buf.volatile_page_hashes.lock().history[0].unchanged_checks,
            vh_checks_before
        );

        // Single mutation promotes `0 -> 1`; next unchanged check at `streak == 1`
        // ALSO hits the lock-free `fast_hashes` pre-filter and resets `1 -> 0`
        // without locking `volatile_page_hashes`.
        f.phys.write_untracked(0x1000, &[0x88; 16]);
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x1000, 12),
                    (true, true)
                );
            }),
            1
        );
        assert_eq!(f.host_data(0, 4), [0x88; 4]);
        assert_eq!(
            Buffer::volatile_page_streak(pages[0].load(Ordering::Acquire)),
            1
        );
        let vh_checks_after_mut = f.buf.volatile_page_hashes.lock().history[0].unchanged_checks;
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x1000, 13),
                    (false, true)
                );
            }),
            0
        );
        assert_eq!(
            Buffer::volatile_page_streak(pages[0].load(Ordering::Acquire)),
            0
        );
        assert_eq!(
            f.buf.volatile_page_hashes.lock().history[0].unchanged_checks,
            vh_checks_after_mut
        );
    }

    #[test]
    fn volatile_ubo_all_volatile_flag_distinguishes_mixed_clean_and_volatile_spans() {
        // 2-page granular buffer: make ONLY page 0 volatile while page 1 stays clean.
        let f = HashedFixture::new(0x2000, 0);
        f.has_backing.store(true, Ordering::Relaxed);
        f.buf.synchronize_memory(0x1000, 0x2000);
        for v in 1..=8u8 {
            f.phys.write_untracked(0x1000, &[v; 16]);
            f.fault(0x1000, 0x1000);
            f.next_sequence();
            f.buf.synchronize_memory(0x1000, 0x1000);
        }
        assert!(f.is_volatile(0));
        assert!(!f.is_volatile(1));

        // Mixed span `[page 0 (volatile), page 1 (clean)]`: `all_volatile` MUST be `false`.
        let (_, all_vol_mixed) = f.buf.synchronize_volatile_ubo_exact(0x1000, 0x2000, 10);
        assert!(!all_vol_mixed);
        assert_eq!(
            f.buf
                .volatile_verified_ignoring_inline_span(0x1000, 0x2000, 10),
            (true, false)
        );
        // Volatile-only sub-span `[page 0]`: `all_volatile` MUST be `true`.
        assert_eq!(
            f.buf
                .volatile_verified_ignoring_inline_span(0x1000, 0x1000, 10),
            (true, true)
        );
        assert_eq!(
            f.buf.synchronize_volatile_ubo_exact(0x1000, 0x1000, 10),
            (false, true)
        );
    }

    #[test]
    fn non_granular_ubo_promotes_to_volatile_on_consecutive_writes() {
        let ubo = HashedFixture::new(0x1000, 0);
        assert!(!ubo.buf.use_granular);
        ubo.buf.mark_bound_kind(BOUND_KIND_UBO);

        // Initial sync consumes creation dirty bit (`volatile_count = 1 < 3`).
        ubo.buf.synchronize_memory(0x1000, 0x1000);
        assert!(!ubo.buf.is_non_granular_volatile_only());

        // Single subsequent write keeps static UBOs clean (`volatile_count = 2 < 3`).
        ubo.next_sequence();
        ubo.fault(0x1000, 0x1000);
        ubo.buf.synchronize_memory(0x1000, 0x1000);
        assert!(
            !ubo.buf.is_non_granular_volatile_only(),
            "single write after creation must keep static UBO non-volatile"
        );

        // Second consecutive write promotes non-BDA non-granular UBO at threshold 3.
        ubo.next_sequence();
        ubo.fault(0x1000, 0x1000);
        ubo.buf.synchronize_memory(0x1000, 0x1000);
        assert!(
            ubo.buf.is_non_granular_volatile_only(),
            "non-BDA non-granular UBO must promote to volatile after consecutive writes"
        );
    }

    #[test]
    fn bda_parallel_finish_gpu_written_non_overlapping_cleared_and_excludes_overlap() {
        // 136 volatile pages (>= BDA_PARALLEL_FINISH_SMALL_HOST_MIN_PAGES = 128)
        // in a single GPU-written pool buffer (sticky `has_modified_ranges == true`)
        // so both standard and `<= 4`-core hosts exercise the parallel finish path.
        let pages = 136u64;
        let f = HashedFixture::volatile(pages * PAGE_SIZE);
        f.has_backing.store(true, Ordering::Relaxed);
        let queue = f.expose();

        // Mark page 70 GPU-modified -> sets sticky `has_modified_ranges == true`.
        let gpu_page_addr = 0x1000 + 70 * PAGE_SIZE;
        f.buf
            .signal_modified(gpu_page_addr, 0x100, BufferStage::Compute);
        assert!(f.buf.has_modified_ranges.load(Ordering::Acquire));
        f.renderer
            .set_buffer_data(f.buf.handle(), (70 * PAGE_SIZE) as i32, &[0xEE; 0x100]);
        // Write stale guest bytes at the GPU-modified sub-range and fresh guest
        // bytes on an adjacent non-overlapping sub-range + disjoint pages.
        f.phys.write_untracked(gpu_page_addr, &[0x11; 0x100]);
        f.phys
            .write_untracked(gpu_page_addr + 0x100, &[0x22; 0x100]);
        f.phys.write_untracked(0x1000 + 2 * PAGE_SIZE, &[0xA2; 64]);

        // 1) Non-overlapping run (pages 0..64) MUST be handled in parallel even
        //    while page 70 has an active GPU-modified range!
        let mut out = ParallelFinishResult::default();
        let budget = AtomicUsize::new(0);
        let non_overlapping = [(
            0usize,
            ModifiedRun {
                address: 0x1000,
                size: 64 * PAGE_SIZE,
                was_volatile: true,
            },
        )];
        f.buf
            .finish_bda_tracked_parallel_check(&non_overlapping, None, &budget, &mut out);
        assert!(
            out.handled,
            "non-overlapping run must not bail on sticky has_modified_ranges"
        );
        let copy_arc = out.copied_arc.as_ref().expect("changed page copied");
        assert_eq!(
            out.copied_cpu_sync_spans,
            [((2 * PAGE_SIZE) as i32, 0, PAGE_SIZE as usize)]
        );
        f.buf
            .upload_spans_owned(&out.copied_cpu_sync_spans, copy_arc);
        assert_eq!(f.host_data((2 * PAGE_SIZE) as i32, 64), [0xA2; 64]);
        assert_eq!(f.host_data((70 * PAGE_SIZE) as i32, 0x100), [0xEE; 0x100]);

        // 2) Run overlapping GPU-modified page 70 MUST bail (`out.handled == false`)
        //    so `finish_bda_tracked -> exclude_modified_regions` preserves GPU data.
        let mut pool = Vec::new();
        out.reset_into(&mut pool);
        let overlapping = [(
            0usize,
            ModifiedRun {
                address: 0x1000 + 68 * PAGE_SIZE,
                size: 4 * PAGE_SIZE,
                was_volatile: true,
            },
        )];
        f.buf
            .finish_bda_tracked_parallel_check(&overlapping, None, &budget, &mut out);
        assert!(
            !out.handled,
            "run overlapping active GPU-modified range must fall back to exclude_modified_regions"
        );

        // 3) End-to-end `sync_tracked`: page 69 and page 71 + uncovered tail of
        //    page 70 upload cleanly while GPU-modified `[page 70, +0x100)` stays intact.
        f.phys.write_untracked(0x1000 + 69 * PAGE_SIZE, &[0xB9; 64]);
        f.phys.write_untracked(0x1000 + 71 * PAGE_SIZE, &[0xC1; 64]);
        f.next_sequence();
        f.search(&queue);
        assert_eq!(f.host_data((69 * PAGE_SIZE) as i32, 64), [0xB9; 64]);
        assert_eq!(f.host_data((71 * PAGE_SIZE) as i32, 64), [0xC1; 64]);
        assert_eq!(
            f.host_data((70 * PAGE_SIZE) as i32, 0x100),
            [0xEE; 0x100],
            "active GPU-modified sub-range must never be overwritten by guest RAM"
        );
        assert_eq!(
            f.host_data((70 * PAGE_SIZE + 0x100) as i32, 0x100),
            [0x22; 0x100]
        );

        // 4) Once modified ranges are cleared (`is_empty_fast() == true`, sticky
        //    `has_modified_ranges` still `true`), a single 136-page buffer in
        //    read-only hash mode (`volatile_changes_likely == false`) takes the
        //    parallel finish path and submits zero-copy via `set_buffer_data_batch_cpu_sync_owned`.
        let ranges = f.buf.modified_ranges.get().expect("range list exists");
        ranges.clear_all();
        assert!(f.buf.has_modified_ranges.load(Ordering::Acquire));
        assert!(ranges.is_empty_fast());
        f.buf
            .volatile_changes_likely
            .store(false, Ordering::Relaxed);
        f.phys.write_untracked(0x1000 + 5 * PAGE_SIZE, &[0xD5; 64]);
        f.phys.write_untracked(gpu_page_addr, &[0xD7; 0x100]);
        f.renderer.owned_batch_calls.store(0, Ordering::Relaxed);

        f.next_sequence();
        f.search(&queue);
        assert!(
            f.renderer.owned_batch_calls.load(Ordering::Relaxed) >= 1,
            "single >=64-page buffer with cleared modified_ranges must upload via owned Arc"
        );
        assert_eq!(f.host_data((5 * PAGE_SIZE) as i32, 64), [0xD5; 64]);
        assert_eq!(f.host_data((70 * PAGE_SIZE) as i32, 0x100), [0xD7; 0x100]);
    }

    #[test]
    fn bda_complete_batched_demotion_spans_fast_path_and_overlap_exclusion() {
        let f = HashedFixture::volatile(8 * PAGE_SIZE);
        f.has_backing.store(true, Ordering::Relaxed);
        f.ctx.frame_number.store(42, Ordering::Relaxed);

        // GPU writes `[page 7, +0x100)` -> sticky `has_modified_ranges == true`.
        let page7_addr = 0x1000 + 7 * PAGE_SIZE;
        f.buf
            .signal_modified(page7_addr, 0x100, BufferStage::Compute);
        assert!(f.buf.has_modified_ranges.load(Ordering::Acquire));
        f.renderer
            .set_buffer_data(f.buf.handle(), (7 * PAGE_SIZE) as i32, &[0xEE; 0x100]);
        f.phys.write_untracked(page7_addr, &[0x22; 0x100]);
        f.phys.write_untracked(page7_addr + 0x100, &[0x33; 0x100]);

        // 1) Non-overlapping demoted spans take the single-lock coalesced fast path.
        f.phys.write_untracked(0x1000 + PAGE_SIZE, &[0xA1; 32]);
        f.phys.write_untracked(0x1000 + 4 * PAGE_SIZE, &[0xA4; 32]);
        f.buf.complete_batched_demotion_spans(
            &[0, 1, 3, 4],
            &[(0, 0x1000, 2 * PAGE_SIZE), (0, 0x4000, 2 * PAGE_SIZE)],
            |_| None,
        );
        {
            let vh = f.buf.volatile_page_hashes.lock();
            // Unchanged settled pages keep their demotion frame timestamp, while
            // pages modified during the demotion re-check window (`1` and `4`)
            // have `demoted_frame` consumed by `note_write` after uploading.
            for page in [0usize, 3] {
                assert_eq!(vh.history[page].demoted_frame, Some(42));
            }
            for page in [1usize, 4] {
                assert_eq!(vh.history[page].demoted_frame, None);
            }
        }
        assert_eq!(f.host_data(PAGE_SIZE as i32, 32), [0xA1; 32]);
        assert_eq!(f.host_data((4 * PAGE_SIZE) as i32, 32), [0xA4; 32]);
        assert_eq!(f.host_data((7 * PAGE_SIZE) as i32, 0x100), [0xEE; 0x100]);

        // 2) Demoted span overlapping GPU-modified page 7 falls back cleanly to
        //    `exclude_modified_regions`, preserving `[page 7, +0x100)` while
        //    uploading `[page 7 + 0x100, +0x100)`.
        f.buf
            .complete_batched_demotion_spans(&[7], &[(0, page7_addr, PAGE_SIZE)], |_| None);
        assert_eq!(
            f.buf.volatile_page_hashes.lock().history[7].demoted_frame,
            Some(42)
        );
        assert_eq!(f.host_data((7 * PAGE_SIZE) as i32, 0x100), [0xEE; 0x100]);
        assert_eq!(
            f.host_data((7 * PAGE_SIZE + 0x100) as i32, 0x100),
            [0x33; 0x100]
        );

        // 3) Once modified ranges clear (`is_empty_fast() == true`), page 7 takes
        //    the coalesced fast path and uploads guest bytes across the whole page.
        f.buf
            .modified_ranges
            .get()
            .expect("range list exists")
            .clear_all();
        f.phys.write_untracked(page7_addr, &[0x77; 0x100]);
        f.buf
            .complete_batched_demotion_spans(&[7], &[(0, page7_addr, PAGE_SIZE)], |_| None);
        assert_eq!(f.host_data((7 * PAGE_SIZE) as i32, 0x100), [0x77; 0x100]);
    }

    #[test]
    fn bda_prehash_min_pages_32_and_parallel_finish_copy_budget_overflow() {
        // Part A: `BDA_PREHASH_MIN_PAGES == 32` populates chunks at 32 pages
        // and skips at 31 pages.
        let f32 = HashedFixture::volatile(32 * PAGE_SIZE);
        f32.has_backing.store(true, Ordering::Relaxed);
        let _q32 = f32.expose();
        let buffers = vec![(Arc::clone(&f32.buf), Arc::downgrade(&f32.buf))];
        let mut scratch = PrehashScratch::default();

        let small_runs = vec![(
            0usize,
            ModifiedRun {
                address: 0x1000,
                size: 31 * PAGE_SIZE,
                was_volatile: true,
            },
        )];
        assert!(!BdaDirtyQueue::prehash_batch(
            &buffers,
            &small_runs,
            &mut scratch,
            false
        ));
        assert!(scratch.chunks.is_empty());

        let min_runs = vec![(
            0usize,
            ModifiedRun {
                address: 0x1000,
                size: 32 * PAGE_SIZE,
                was_volatile: true,
            },
        )];
        let _ = BdaDirtyQueue::prehash_batch(&buffers, &min_runs, &mut scratch, false);
        assert!(
            !scratch.chunks.is_empty(),
            "32-page volatile run must reach BDA_PREHASH_MIN_PAGES"
        );

        // Part B: When the shared parallel-finish copy budget leaves room for
        // only 1 page, the first changed page copies into `copied_arc` while
        // the remaining run overflows cleanly to `overflow_runs` without
        // mutating hashes or dropping subsequent changed pages.
        f32.phys.write_untracked(0x1000 + PAGE_SIZE, &[0xE1; 64]);
        f32.phys
            .write_untracked(0x1000 + 5 * PAGE_SIZE, &[0xE5; 64]);
        f32.phys
            .write_untracked(0x1000 + 10 * PAGE_SIZE, &[0xEA; 64]);

        let tight_budget =
            AtomicUsize::new(BDA_PARALLEL_FINISH_COPY_MAX_TOTAL - PAGE_SIZE as usize);
        let mut out = ParallelFinishResult::default();
        f32.buf
            .finish_bda_tracked_parallel_check(&min_runs, None, &tight_budget, &mut out);
        assert!(out.handled);
        assert_eq!(
            out.copied_cpu_sync_spans,
            [(PAGE_SIZE as i32, 0, PAGE_SIZE as usize)]
        );
        assert_eq!(out.overflow_runs.len(), 1);
        assert_eq!(out.overflow_runs[0].address, 0x1000 + 5 * PAGE_SIZE);

        let copy_arc = out.copied_arc.as_ref().expect("first changed page copied");
        f32.buf
            .upload_spans_owned(&out.copied_cpu_sync_spans, copy_arc);
        for &ov in &out.overflow_runs {
            f32.buf.load_region_hashed_inner(
                ov.address,
                ov.size,
                !ov.was_volatile,
                ov.was_volatile,
                ov.cpu_sync,
                None,
                &mut out.findings,
            );
        }
        assert_eq!(f32.host_data(PAGE_SIZE as i32, 64), [0xE1; 64]);
        assert_eq!(f32.host_data((5 * PAGE_SIZE) as i32, 64), [0xE5; 64]);
        assert_eq!(f32.host_data((10 * PAGE_SIZE) as i32, 64), [0xEA; 64]);

        // Follow-up check finds all 32 pages unchanged (stored hashes match!).
        let fresh_budget = AtomicUsize::new(0);
        let mut pool = Vec::new();
        out.reset_into(&mut pool);
        f32.buf
            .finish_bda_tracked_parallel_check(&min_runs, None, &fresh_budget, &mut out);
        assert!(out.handled);
        assert_eq!(out.copied_cpu_sync_spans, [] as [(i32, usize, usize); 0]);
        assert!(out.overflow_runs.is_empty());
    }

    #[test]
    fn prepare_sync_action_skips_already_armed_clean_incremental_spans() {
        let f = DeviceBackedFixture::new(16 * PAGE_SIZE);
        f.buf.synchronize_memory(0x1000, 16 * PAGE_SIZE);

        // Initial full arm on page 0 (`0x1000..0x2000`).
        f.record_gpu_write(0x1000, 0x100, 1);
        f.ctx.run_sync_actions();
        assert!(f.is_armed(0));

        // Pre-arm pages 4..6 (`0x5000..0x7000`) outside `armed_contig`.
        let granular = f.buf.memory_tracking_granular.as_ref().expect("granular");
        granular.arm_action_spans(&[(0x5000, 0x2000)], f.buf.external_flush_action());
        assert!(granular.is_range_armed_fast(0x5000, 0x2000));

        // GPU writes to already-armed clean page 4: lands in `pending_arm_spans`,
        // but `prepare_sync_action` must skip `PreparedSyncAction`, extend
        // `armed_bbox`, and bump `armed_sync` directly.
        f.ctx.sync_number.fetch_add(1, Ordering::Relaxed);
        let sync_before = f.ctx.sync_number();
        f.record_gpu_write(0x5000, 0x100, 2);
        let mut completed = None;
        assert!(
            f.buf.prepare_sync_action(0, &mut completed, 0).is_none(),
            "already-armed clean incremental span must bypass PreparedSyncAction"
        );
        assert_eq!(f.buf.armed_bbox_start.load(Ordering::Acquire), 0x1000);
        assert_eq!(f.buf.armed_bbox_end.load(Ordering::Acquire), 0x6000);
        assert_eq!(f.buf.armed_sync.load(Ordering::Acquire), sync_before);

        // If an already-armed incremental page has a pending dirty CPU write,
        // `prepare_sync_action` MUST NOT skip (returns `Some` so Phase 4 uploads it).
        f.record_gpu_write(0x6000, 0x100, 3);
        f.buf.mark_dirty_without_clear(0x6200, 4);
        assert!(
            f.buf.prepare_sync_action(0, &mut completed, 0).is_some(),
            "dirty incremental span must still produce a PreparedSyncAction"
        );
    }

    #[test]
    fn streaming_volatile_ubo_streak2_unchanged_skips_commit_and_has_virtual_deps_notifies() {
        let f = HashedFixture::volatile(0x3000);
        f.has_backing.store(true, Ordering::Relaxed);
        f.ctx.frame_number.store(2, Ordering::Relaxed);

        // Attach a dependant virtual buffer covering `[0x1000, 0x1400)` -> `virt_off = 0x100`.
        let vbuf = crate::memory::MultiRangeBuffer::new(
            f.renderer.clone(),
            ryujinx_memory::range::MultiRange::single(0x1000, 0x800),
        );
        vbuf.add_physical_dependency(Arc::clone(&f.buf), 0x1000, 0x100, 0x400);
        assert!(f.buf.has_virtual_deps());

        // Prime page 0 (`0x1000`) and page 2 (`0x3000`) to `streak == 2`.
        f.phys.write_untracked(0x1000, &[0x11; 16]);
        f.phys.write_untracked(0x3000, &[0xA1; 16]);
        assert_eq!(
            f.buf.synchronize_volatile_ubo_exact(0x1000, 0x1000, 1),
            (true, true)
        );
        assert_eq!(
            f.buf.synchronize_volatile_ubo_exact(0x3000, 0x1000, 1),
            (true, true)
        );
        f.phys.write_untracked(0x1000, &[0x22; 16]);
        f.phys.write_untracked(0x3000, &[0xA2; 16]);
        assert_eq!(
            f.buf.synchronize_volatile_ubo_exact(0x1000, 0x1000, 2),
            (true, true)
        );
        assert_eq!(
            f.buf.synchronize_volatile_ubo_exact(0x3000, 0x1000, 2),
            (true, true)
        );
        let pages = f.buf.volatile_page_verified_cpu_gen.get().unwrap();
        assert_eq!(
            Buffer::volatile_page_streak(pages[0].load(Ordering::Acquire)),
            2
        );
        assert_eq!(
            Buffer::volatile_page_streak(pages[2].load(Ordering::Acquire)),
            2
        );

        // Mutating page 0 at `streak == 2` streams directly via
        // `set_buffer_data_cpu_sync_with` (`uploads == 1`), advances `2 -> 3`,
        // AND notifies `vbuf` at `virt_off = 0x100` via `copy_buffer`.
        f.renderer.copy_log.lock().unwrap().clear();
        f.phys.write_untracked(0x1000, &[0x33; 16]);
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x1000, 3),
                    (true, true)
                );
            }),
            1
        );
        assert_eq!(
            Buffer::volatile_page_streak(pages[0].load(Ordering::Acquire)),
            3
        );
        assert_eq!(f.host_data(0, 16), [0x33; 16]);
        assert_eq!(
            f.renderer.get_buffer_data(vbuf.handle(), 0x100, 16),
            [0x33; 16]
        );
        assert_eq!(f.renderer.copy_log.lock().unwrap().len(), 1);

        // Unchanged page 0 at `streak == 3` skips committing via lock-free
        // pre-check (`uploads == 0`, zero virtual copy) and decays `3 -> 0`.
        f.renderer.copy_log.lock().unwrap().clear();
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x1000, 4),
                    (false, true)
                );
            }),
            0
        );
        assert_eq!(f.renderer.copy_log.lock().unwrap().len(), 0);
        assert_eq!(
            Buffer::volatile_page_streak(pages[0].load(Ordering::Acquire)),
            0
        );

        // Mutating disjoint page 2 (`0x3000`, outside `vbuf`) uploads with ZERO
        // virtual-dependency copies.
        f.renderer.copy_log.lock().unwrap().clear();
        f.phys.write_untracked(0x3000, &[0xA3; 16]);
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x3000, 0x1000, 6),
                    (true, true)
                );
            }),
            1
        );
        assert_eq!(f.host_data(0x2000, 16), [0xA3; 16]);
        assert_eq!(f.renderer.copy_log.lock().unwrap().len(), 0);
    }

    #[test]
    fn classify_granular_range_whole_clean_and_inline_dirty_helpers() {
        // 3-page granular buffer: page 0 = volatile, page 1 = clean, page 2 = non-volatile dirty.
        let f = HashedFixture::new(0x3000, 0);
        f.has_backing.store(true, Ordering::Relaxed);
        f.buf.synchronize_memory(0x1000, 0x3000);
        assert_eq!(
            f.buf.classify_granular_range_fast(0x1000, 0x3000),
            RangeDirtyClass::Clean
        );
        assert_eq!(
            f.buf.classify_granular_range_fast(0x1000, 0),
            RangeDirtyClass::Clean
        );

        // Arm the O(1) whole-buffer clean watcher and verify `whole_and_bitmap_clean_fast`.
        assert!(
            f.buf
                .try_mark_whole_clean_for_seq(f.ctx.sequence_number(), 0x1_0000)
        );
        assert_eq!(f.buf.whole_and_bitmap_clean_fast(), (true, true));
        assert_eq!(
            f.buf.whole_and_bitmap_clean_fast(),
            (
                f.buf.is_whole_buffer_clean_fast(),
                f.buf.is_granular_bitmap_clean_fast(),
            )
        );

        // Pending inline dirty makes `whole_clean == false` while granular bitmap stays clean.
        f.buf.mark_dirty_without_clear(0x2080, 0x40);
        assert_eq!(f.buf.whole_and_bitmap_clean_fast(), (false, true));
        assert!(!f.buf.has_inline_dirty_overlapping(0x2080, 0));
        assert!(!f.buf.has_inline_dirty_overlapping(0x2000, 0x80));
        assert!(f.buf.has_inline_dirty_overlapping(0x2040, 0x50));
        assert!(f.buf.has_inline_dirty_overlapping(0x2080, 0x40));
        assert!(f.buf.has_inline_dirty_overlapping(0x20B0, 0x20));
        assert!(!f.buf.has_inline_dirty_overlapping(0x20C0, 0x40));
        f.buf.sync_inline_dirty_only(0x1000, 0x3000);
        assert_eq!(f.buf.whole_and_bitmap_clean_fast(), (true, true));

        // Promote page 0 to volatile and dirty page 2 (non-volatile).
        for v in 1..=8u8 {
            f.phys.write_untracked(0x1000, &[v; 16]);
            f.fault(0x1000, 0x1000);
            f.next_sequence();
            f.buf.synchronize_memory(0x1000, 0x1000);
        }
        assert!(f.is_volatile(0));
        f.fault(0x3000, 0x1000);
        assert_eq!(f.buf.whole_and_bitmap_clean_fast(), (false, false));

        assert_eq!(
            f.buf.classify_granular_range_fast(0x1000, 0x1000),
            RangeDirtyClass::VolatileOnly { all_volatile: true }
        );
        assert_eq!(
            f.buf.classify_granular_range_fast(0x2000, 0x1000),
            RangeDirtyClass::Clean
        );
        assert_eq!(
            f.buf.classify_granular_range_fast(0x1000, 0x2000),
            RangeDirtyClass::VolatileOnly {
                all_volatile: false
            }
        );
        assert_eq!(
            f.buf.classify_granular_range_fast(0x3000, 0x1000),
            RangeDirtyClass::NonVolatileDirty
        );
        assert_eq!(
            f.buf.classify_granular_range_fast(0x1000, 0x3000),
            RangeDirtyClass::NonVolatileDirty
        );

        // Non-granular (`<= 4 KiB`) buffer safely returns `NonVolatileDirty` and
        // `whole_and_bitmap_clean_fast().1 == false`.
        let ng = HashedFixture::new(0x1000, 0);
        assert!(!ng.buf.use_granular);
        assert_eq!(
            ng.buf.classify_granular_range_fast(0x1000, 0x1000),
            RangeDirtyClass::NonVolatileDirty
        );
        assert_eq!(ng.buf.whole_and_bitmap_clean_fast(), (false, false));
        ng.buf.synchronize_memory(0x1000, 0x1000);
        assert_eq!(ng.buf.whole_and_bitmap_clean_fast(), (true, false));
        ng.buf.mark_dirty_without_clear(0x1020, 0x20);
        assert_eq!(ng.buf.whole_and_bitmap_clean_fast(), (false, false));
    }

    #[test]
    fn pure_gpu_arm_ahead_bridges_sibling_gaps_on_arm1_and_extends_backward_descending() {
        // Part A: Arm #1 multi-span sibling-gap bridging strictly inside `[spans.first..spans.last]`.
        let f = DeviceBackedFixture::new(32 * PAGE_SIZE);
        f.buf.synchronize_memory(0x1000, 32 * PAGE_SIZE);
        // Dirty page 12 must act as a blocker inside the second gap; clean gap
        // between page 2 and page 6 bridges completely on arm #1.
        f.guest_write(0x1000 + 12 * PAGE_SIZE, &[0xBB; 4]);
        f.record_gpu_write(0x1000 + 15 * PAGE_SIZE, 0x100, 1);
        f.record_gpu_write(0x1000 + 6 * PAGE_SIZE, 0x100, 2);
        f.record_gpu_write(0x1000 + 2 * PAGE_SIZE, 0x100, 3);
        f.ctx.run_sync_actions();
        assert!(
            !f.is_armed(1),
            "arm #1 bridge-only must not extend before spans.first"
        );
        assert!(
            (2..=6).all(|p| f.is_armed(p)),
            "arm #1 multi-span must bridge clean sibling gap 3..6"
        );
        assert!(!f.is_armed(12), "dirty page must never be armed");
        assert!(f.is_armed(15), "last span must be armed");
        assert!(
            !f.is_armed(16),
            "arm #1 bridge-only must not extend past spans.last"
        );

        // Part B: Descending GPU scratch writer (`span_start < prev_bbox_start`) extends
        // backward up to `arm_ahead_bytes / 4` within the enclosing 1 MiB chunk boundary.
        let desc = DeviceBackedFixture::new(128 * PAGE_SIZE);
        desc.buf.synchronize_memory(0x1000, 128 * PAGE_SIZE);
        desc.record_gpu_write(0x1000 + 100 * PAGE_SIZE, 0x100, 1);
        desc.ctx.run_sync_actions();
        desc.record_gpu_write(0x1000 + 95 * PAGE_SIZE, 0x100, 2);
        desc.ctx.run_sync_actions();
        // Dirty blocker at page 80 stops backward arm-ahead strictly above page 80.
        desc.guest_write(0x1000 + 80 * PAGE_SIZE, &[0xCC; 4]);
        // Incremental arm #2 at page 90 (`< prev_bbox_start = page 95`) extends backward to page 81.
        desc.record_gpu_write(0x1000 + 90 * PAGE_SIZE, 0x100, 3);
        desc.ctx.run_sync_actions();
        assert!(
            !desc.is_armed(80),
            "backward arm-ahead must stop before dirty page"
        );
        assert!(
            (81..=90).all(|p| desc.is_armed(p)),
            "descending scratch writer must arm clean pages backward up to blocker"
        );
    }

    #[test]
    fn bda_tracked_dirty_multi_span_preserves_disjoint_spans_and_coalesces_drain() {
        // 1) Unit check of `BdaTrackedDirtySpans`: disjoint spans stay separate
        //    up to 8, adjacent/overlapping spans merge, and >8 collapses to bbox.
        let buf_start = 0x1000u64;
        let buf_end = buf_start + 32 * PAGE_SIZE;
        let mut spans = BdaTrackedDirtySpans::default();
        for i in 0..8u64 {
            let p = buf_start + (i * 3) * PAGE_SIZE;
            spans.insert_clamped(p + 0x10, p + 0x20, buf_start, buf_end);
        }
        assert_eq!(spans.as_slice().len(), 8);
        assert_eq!(spans.as_slice()[0], (buf_start, buf_start + PAGE_SIZE));
        assert_eq!(
            spans.as_slice()[7],
            (buf_start + 21 * PAGE_SIZE, buf_start + 22 * PAGE_SIZE)
        );
        // Adjacent span merges with span[0] without increasing count or collapsing.
        spans.insert_clamped(
            buf_start + PAGE_SIZE + 4,
            buf_start + PAGE_SIZE + 8,
            buf_start,
            buf_end,
        );
        assert_eq!(spans.as_slice().len(), 8);
        assert_eq!(spans.as_slice()[0], (buf_start, buf_start + 2 * PAGE_SIZE));
        // 9th disjoint span overflows -> collapses cleanly to bounding box.
        let ninth = buf_start + 28 * PAGE_SIZE;
        spans.insert_clamped(ninth + 4, ninth + 8, buf_start, buf_end);
        assert_eq!(spans.as_slice(), &[(buf_start, buf_start + 29 * PAGE_SIZE)]);

        // 2) End-to-end on a 16-page BDA-exposed buffer: inline write on page 0
        //    + two far-dirty writes on page 4 and page 12 must record disjoint
        //    tracked spans without widening across clean pages 5..12.
        let f = HashedFixture::new(16 * PAGE_SIZE, 1);
        let queue = Arc::new(BdaDirtyQueue::default());
        assert!(f.buf.expose_to_bda(&queue));
        f.phys.write_untracked(0x1004, &[0xA0; 4]);
        f.buf.force_dirty(0x1004, 4);
        f.phys
            .write_untracked(0x1000 + 4 * PAGE_SIZE + 8, &[0xA4; 4]);
        f.buf.force_dirty(0x1000 + 4 * PAGE_SIZE + 8, 4);
        f.phys
            .write_untracked(0x1000 + 12 * PAGE_SIZE + 8, &[0xAC; 4]);
        f.buf.force_dirty(0x1000 + 12 * PAGE_SIZE + 8, 4);
        assert_eq!(
            f.buf.bda_tracked_dirty.lock().as_slice(),
            &[
                (0x1000 + 4 * PAGE_SIZE, 0x1000 + 5 * PAGE_SIZE),
                (0x1000 + 12 * PAGE_SIZE, 0x1000 + 13 * PAGE_SIZE),
            ],
            "disjoint far-dirty BDA spans must not widen across unrelated clean pages"
        );
        // Dirty page 8 via raw guest RAM only (not force_dirty'd and not tracked);
        // draining must sync ONLY the disjoint spans + inline page 0 without
        // scanning unrelated page 8.
        f.next_sequence();
        queue.drain();
        assert!(f.buf.bda_tracked_dirty.lock().is_empty());
        assert_eq!(f.host_data(4, 4), [0xA0; 4]);
        assert_eq!(f.host_data((4 * PAGE_SIZE + 8) as i32, 4), [0xA4; 4]);
        assert_eq!(f.host_data((12 * PAGE_SIZE + 8) as i32, 4), [0xAC; 4]);

        // 3) Coalesced `BdaDirtyQueue::drain()` with >= 2 buffers having tracked
        //    dirty spans uploads both cleanly via a shared `ReprotectBatch`.
        let f2 = HashedFixture::new(8 * PAGE_SIZE, 2);
        assert!(f2.buf.expose_to_bda(&queue));
        f.phys.write_untracked(0x1008, &[0xB0; 4]);
        f.buf.force_dirty(0x1008, 4);
        f.phys.write_untracked(0x1000 + 6 * PAGE_SIZE, &[0xB6; 4]);
        f.buf.force_dirty(0x1000 + 6 * PAGE_SIZE, 4);
        f2.phys.write_untracked(0x1008, &[0xC0; 4]);
        f2.buf.force_dirty(0x1008, 4);
        f2.phys.write_untracked(0x1000 + 5 * PAGE_SIZE, &[0xC5; 4]);
        f2.buf.force_dirty(0x1000 + 5 * PAGE_SIZE, 4);
        f.next_sequence();
        f2.next_sequence();
        queue.drain();
        assert_eq!(f.host_data((6 * PAGE_SIZE) as i32, 4), [0xB6; 4]);
        assert_eq!(f2.host_data((5 * PAGE_SIZE) as i32, 4), [0xC5; 4]);
    }

    #[test]
    fn resolve_arm_ahead_spans_arms_clean_pages_in_mixed_arena_and_stops_before_volatile() {
        let f = DeviceBackedFixture::new(32 * PAGE_SIZE);
        f.buf.synchronize_memory(0x1000, 32 * PAGE_SIZE);

        // Promote page 10 to volatile while leaving all other pages clean.
        let vol_addr = 0x1000 + 10 * PAGE_SIZE;
        for step in 1..=8u8 {
            f.guest_write(vol_addr, &[step; 8]);
            f.ctx.sequence_number.fetch_add(1, Ordering::Relaxed);
            f.buf.synchronize_memory(vol_addr, PAGE_SIZE);
        }
        assert!(
            f.buf.has_volatile_pages(),
            "arena must contain a volatile page to exercise mixed-arena arm-ahead"
        );
        let granular = f.buf.memory_tracking_granular.as_ref().unwrap();
        assert!(granular.handles()[10].is_volatile());

        // Arm #1 with multi-span GPU writes on pages 2, 6, and 15 MUST bridge
        // clean sibling gap 3..6 even though page 10 is volatile, while NEVER
        // arming volatile page 10.
        f.record_gpu_write(0x1000 + 2 * PAGE_SIZE, 0x100, 1);
        f.record_gpu_write(0x1000 + 6 * PAGE_SIZE, 0x100, 2);
        f.record_gpu_write(0x1000 + 15 * PAGE_SIZE, 0x100, 3);
        f.ctx.run_sync_actions();
        assert!(
            (2..=6).all(|p| f.is_armed(p)),
            "clean sibling gap 3..6 must be bridged in a mixed volatile arena"
        );
        assert!(
            !f.is_armed(10),
            "volatile page 10 must NEVER be armed ahead"
        );
        assert!(f.is_armed(15));

        // Arm #2 at page 7 qualifies for forward arm-ahead: clean pages 8..=9
        // are armed ahead, stopping strictly before volatile page 10.
        f.record_gpu_write(0x1000 + 7 * PAGE_SIZE, 0x100, 4);
        f.ctx.run_sync_actions();
        assert!(
            (7..=9).all(|p| f.is_armed(p)),
            "forward arm-ahead must arm clean pages 8..=9 in mixed arena"
        );
        assert!(
            !f.is_armed(10),
            "forward arm-ahead must stop strictly before volatile page 10"
        );
    }

    #[test]
    fn synchronize_volatile_ubo_exact_range_is_modified_and_bda_full_cover() {
        // 1) F2.3: exact-range `is_modified` + `fallback` returning `did_upload = false`
        //    when bytes are unchanged, while preserving sibling GPU-modified bytes.
        let f = HashedFixture::volatile(0x2000);
        f.has_backing.store(true, Ordering::Relaxed);
        f.ctx.frame_number.store(2, Ordering::Relaxed);
        // Seed initial hash on page 0.
        f.phys.write_untracked(0x1000, &[0x11; 16]);
        assert_eq!(
            f.buf.synchronize_volatile_ubo_exact(0x1000, PAGE_SIZE, 1),
            (true, true)
        );
        // Record a GPU write on the tail of page 0 `[0x1E00, 0x2000)` (clears
        // `verified_cpu_gen` on page 0).
        f.renderer
            .set_buffer_data(f.buf.handle(), 0xE00, &[0xEE; 0x200]);
        f.buf.signal_modified(0x1E00, 0x200, BufferStage::Compute);
        // First bind of disjoint sub-range `[0x1000, 0x1100)` after GPU write:
        // fallback runs `exclude_modified_regions` on `[0x1000, 0x1E00)` (seeding
        // the `0xE00`-byte hash while preserving GPU bytes at `0x1E00..0x2000`),
        // and stamps `cpu_gen = 2`.
        f.next_sequence();
        assert_eq!(
            f.buf.synchronize_volatile_ubo_exact(0x1000, 0x100, 2),
            (true, false)
        );
        assert_eq!(f.host_data(0xE00, 0x200), [0xEE; 0x200]);
        // Repeat bind at the same `cpu_gen = 2` hits the fast path (exact
        // `is_modified(0x1000, 0x100)` is false, `pages[0]` already stamped at 2).
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x100, 2),
                    (false, true)
                );
            }),
            0
        );
        // Next sequence + `cpu_gen = 3` with UNCHANGED guest bytes: fallback checks
        // `[0x1000, 0x1E00)` against the stored `0xE00`-byte hash, uploads 0 bytes,
        // and returns `did_upload == false`!
        f.next_sequence();
        assert_eq!(
            f.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x100, 3),
                    (false, false)
                );
            }),
            0
        );
        assert_eq!(f.host_data(0xE00, 0x200), [0xEE; 0x200]);

        // 2) F6.1: multi-page UBO (`sync_sz = 0x2000 <= 16_384`) on a `bda_exposed`
        //    buffer uploads ONE contiguous full-cover span covering `[0x1000, 0x3000)`
        //    even when only page 1 changed!
        let bda = HashedFixture::volatile(0x2000);
        bda.has_backing.store(true, Ordering::Relaxed);
        bda.ctx.frame_number.store(2, Ordering::Relaxed);
        let queue = Arc::new(BdaDirtyQueue::default());
        assert!(bda.buf.expose_to_bda(&queue));
        // Seed both pages (streak 0 -> 1 -> 2).
        bda.phys.write_untracked(0x1000, &[0x11; 16]);
        bda.phys.write_untracked(0x2000, &[0x21; 16]);
        assert_eq!(
            bda.buf.synchronize_volatile_ubo_exact(0x1000, 0x2000, 1),
            (true, true)
        );
        bda.phys.write_untracked(0x1000, &[0x12; 16]);
        bda.phys.write_untracked(0x2000, &[0x22; 16]);
        assert_eq!(
            bda.buf.synchronize_volatile_ubo_exact(0x1000, 0x2000, 2),
            (true, true)
        );
        // Mutate ONLY page 1 (`0x2000`) while page 0 (`0x1000`) is unchanged;
        // overwrite host page 0 with a sentinel to prove full-cover upload
        // refreshes BOTH pages in ONE contiguous `set_buffer_data_cpu_sync` call.
        bda.renderer
            .set_buffer_data(bda.buf.handle(), 0, &[0xAA; 16]);
        bda.phys.write_untracked(0x2000, &[0x23; 16]);
        assert_eq!(
            bda.uploads(|buf| {
                assert_eq!(
                    buf.synchronize_volatile_ubo_exact(0x1000, 0x2000, 3),
                    (true, true)
                );
            }),
            1
        );
        assert_eq!(bda.host_data(0, 16), [0x12; 16]);
        assert_eq!(bda.host_data(PAGE_SIZE as i32, 16), [0x23; 16]);
    }
}

// ---------------------------------------------------------------------------
// Test support -- shared mock types for cross-module buffer tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[allow(dead_code)]
pub(crate) mod tests_support {
    use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    use ryujinx_memory::enums::MemoryPermission;
    use ryujinx_memory::tracking::{
        MemoryTracking, MultiRegionHandle, RegionFlags, RegionHandle, TrackableMemory,
    };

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
        /// Includes the `ubo_inline_calls`.
        pub set_data_calls: AtomicU64,
        pub ubo_inline_calls: AtomicU64,
        pub get_data_calls: AtomicU64,
        pub current_sync: AtomicU64,
        /// The syncs that were waited for.
        pub waits: Mutex<Vec<u64>>,
        /// Whether the CPU can read all buffers directly.
        pub all_host_visible: AtomicBool,
    }

    impl MockRendererOps {
        pub fn new() -> Self {
            Self {
                buffers: Mutex::new(Vec::new()),
                next_handle: AtomicU64::new(1),
                copy_log: Mutex::new(Vec::new()),
                set_data_calls: AtomicU64::new(0),
                ubo_inline_calls: AtomicU64::new(0),
                get_data_calls: AtomicU64::new(0),
                current_sync: AtomicU64::new(0),
                waits: Mutex::new(Vec::new()),
                all_host_visible: AtomicBool::new(false),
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

        fn set_buffer_data_ubo_inline(&self, buffer: BufferHandle, offset: i32, data: &[u8]) {
            self.ubo_inline_calls.fetch_add(1, Ordering::Relaxed);
            self.set_buffer_data(buffer, offset, data);
        }

        fn get_buffer_data(&self, buffer: BufferHandle, offset: i32, size: i32) -> Vec<u8> {
            self.get_data_calls.fetch_add(1, Ordering::Relaxed);
            let buffers = self.buffers.lock().unwrap();
            if let Some((_, data)) = buffers.iter().find(|(h, _)| *h == buffer) {
                let start = offset as usize;
                let end = (start + size as usize).min(data.len());
                data[start..end].to_vec()
            } else {
                vec![0u8; size as usize]
            }
        }

        fn get_current_sync(&self) -> u64 {
            self.current_sync.load(Ordering::Relaxed)
        }

        fn all_buffers_are_host_visible(&self) -> bool {
            self.all_host_visible.load(Ordering::Relaxed)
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

        fn wait_sync(&self, sync_number: u64) {
            self.waits.lock().unwrap().push(sync_number);
            self.current_sync.fetch_max(sync_number, Ordering::Relaxed);
        }
        fn create_sync(&self, _id: u64, _strict: bool) {}
        fn background_context_action(&self, action: Box<dyn FnOnce() + Send>) {
            action();
        }
    }

    // -- Mock context ops --

    pub struct MockContextOps {
        pub sync_number: AtomicU64,
        pub sequence_number: AtomicI32,
        pub bda_write_epoch: AtomicU64,
        pub last_bda_write_sync: AtomicU64,
        /// Whether a sync can be created when it is needed.
        pub is_gpu_thread: AtomicBool,
        pub frame_number: AtomicU64,
        pub guest_cpu_write_gen: AtomicU64,
        /// Whether it is up to the renderer where buffers are, as it is with Vulkan.
        pub backend_managed: AtomicBool,
    }

    impl MockContextOps {
        pub fn new() -> Self {
            Self {
                sync_number: AtomicU64::new(0),
                sequence_number: AtomicI32::new(0),
                bda_write_epoch: AtomicU64::new(0),
                last_bda_write_sync: AtomicU64::new(0),
                is_gpu_thread: AtomicBool::new(true),
                frame_number: AtomicU64::new(0),
                guest_cpu_write_gen: AtomicU64::new(0),
                backend_managed: AtomicBool::new(false),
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

        fn bda_write_epoch(&self) -> u64 {
            self.bda_write_epoch.load(Ordering::Relaxed)
        }

        fn last_bda_write_sync(&self) -> u64 {
            self.last_bda_write_sync.load(Ordering::Relaxed)
        }

        fn ensure_sync_created(&self, sync_number: u64) -> bool {
            if self.is_gpu_thread.load(Ordering::Relaxed) {
                self.sync_number
                    .fetch_max(sync_number + 1, Ordering::Relaxed);
            }
            sync_number < self.sync_number()
        }

        fn frame_number(&self) -> u64 {
            self.frame_number.load(Ordering::Relaxed)
        }

        fn guest_cpu_write_gen(&self) -> u64 {
            self.guest_cpu_write_gen.load(Ordering::Acquire)
        }

        fn system_memory_type(&self) -> ryujinx_graphics_gal::SystemMemoryType {
            if self.backend_managed.load(Ordering::Relaxed) {
                ryujinx_graphics_gal::SystemMemoryType::BackendManaged
            } else {
                ryujinx_graphics_gal::SystemMemoryType::DedicatedMemory
            }
        }
    }

    // -- Mock CPU memory using real MemoryTracking --

    /// Counts how often the pages of the guest are reprotected.
    struct CountingTrackable(Arc<AtomicU64>);

    impl TrackableMemory for CountingTrackable {
        fn is_range_mapped(&self, _va: u64, _size: u64) -> bool {
            true
        }
        fn tracking_reprotect(&self, _va: u64, _size: u64, _perm: MemoryPermission, guest: bool) {
            self.0.fetch_add(u64::from(guest), Ordering::Relaxed);
        }
    }

    pub struct MockCpuMemory {
        pub data: Mutex<Vec<u8>>,
        pub tracking: MemoryTracking,
        /// Number of times pages of the guest were reprotected.
        pub reprotects: Arc<AtomicU64>,
        /// Whether signalled accesses are guest page faults.
        pub guest_faults: AtomicBool,
    }

    impl MockCpuMemory {
        pub fn new(size: usize) -> Self {
            let reprotects = Arc::new(AtomicU64::new(0));
            let trackable = CountingTrackable(Arc::clone(&reprotects));
            Self {
                data: Mutex::new(vec![0u8; size]),
                tracking: MemoryTracking::new(Box::new(trackable), 4096, false),
                reprotects,
                guest_faults: AtomicBool::new(false),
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
