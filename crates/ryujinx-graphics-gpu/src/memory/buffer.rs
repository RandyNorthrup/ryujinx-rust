// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU buffer -- stores vertex, index, uniform, storage data.
//!
//! Tracks guest-to-host memory synchronization, dirty ranges, GPU-modified
//! ranges, and backing type management.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Memory.Buffer`.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

use parking_lot::{Mutex, RwLock};
use ryujinx_graphics_gal::enums::BufferAccess;
use ryujinx_graphics_gal::types::{BufferHandle, BufferRange};
use ryujinx_memory::tracking::{MultiRegionHandle, RegionFlags, RegionHandle};

use super::buffer_backing_state::BufferBackingState;
use super::buffer_migration::{BufferFlushAction, BufferMigration};
use super::buffer_modified_range_list::BufferModifiedRangeList;
use super::memory_manager::PAGE_MASK;
use super::physical_memory::PhysicalMemory;

/// Trait for virtual buffer dependencies on physical buffers.
///
/// Implemented by `MultiRangeBuffer` to allow `Buffer` to track its virtual
/// buffer dependants without a direct type dependency.
pub trait VirtualBufferDependency: Send + Sync {
    /// Unique ID for this virtual buffer.
    fn id(&self) -> u64;
    /// Modification sequence number for ordering.
    fn modification_sequence_number(&self) -> i32;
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
        if buf.backing_state.read().should_change_backing() {
            buf.change_backing();
        }
        // Return `false` so `GpuContext::create_host_sync_if_needed` retains
        // this handler for `sync_action` after `create_sync` (mirrors C#
        // `Buffer.SyncPreAction`).
        false
    }

    fn prefers_strict_sync(&self) -> bool {
        self.0
            .upgrade()
            .is_some_and(|b| b.has_external_flushed.load(Ordering::Acquire))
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

        let access = backing_state.switch_access(sparse_compatible);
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
            if let Some(ref granular) = memory_tracking_granular {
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
                buffer_inherited: AtomicBool::new(false),
                reference_count: AtomicI32::new(1),
                dirty_start: AtomicU64::new(NO_DIRTY),
                dirty_end: AtomicU64::new(NO_DIRTY),
                dirty_lock: Mutex::new(()),
                force_dirty_gen: AtomicU64::new(0),
                granular_fdg: AtomicU64::new(0),
                bound_kinds: AtomicU8::new(0),
                cached_host_bda: AtomicU64::new(0),
                renderer: renderer_clone,
                physical_memory: phys_clone,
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
        if (self.bound_kinds.load(Ordering::Relaxed) & kind) == 0 {
            self.bound_kinds.fetch_or(kind, Ordering::Release);
        }
    }

    /// Whether any virtual (multi-range) buffers currently depend on this buffer.
    #[inline]
    #[must_use]
    pub fn has_virtual_deps(&self) -> bool {
        self.has_virtual_deps.load(Ordering::Acquire)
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

    /// Cheap lock-free check for whether this buffer may have pending CPU-dirty
    /// pages or inline dirty bytes to upload on BDA draws.
    #[inline]
    #[must_use]
    pub fn has_pending_cpu_sync(&self) -> bool {
        if self.dirty_start.load(Ordering::Acquire) != NO_DIRTY {
            return true;
        }
        if self.use_granular {
            return true;
        }
        let ctx_seq = self.context.sequence_number();
        if ctx_seq == self.sequence_number.load(Ordering::Acquire) {
            return false;
        }
        self.memory_tracking
            .as_ref()
            .is_some_and(ryujinx_memory::tracking::RegionHandle::dirty_or_volatile)
    }

    /// Synchronize guest-to-host memory for the given range.
    ///
    /// Overwrites buffer data if CPU writes were detected since last sync.
    pub fn synchronize_memory(&self, address: u64, size: u64) {
        let ctx_seq = self.context.sequence_number();

        if self.use_granular {
            if let Some(ref granular) = self.memory_tracking_granular {
                let load_fn = |addr: u64, sz: u64| {
                    self.load_region(addr, sz);
                };
                let region_modified = |m_addr: u64, m_size: u64| {
                    if self.has_modified_ranges.load(Ordering::Acquire) {
                        let modified_ranges = self.modified_ranges.read();
                        self.region_modified_inner(m_addr, m_size, &modified_ranges, &load_fn);
                    } else {
                        self.region_modified_inner(m_addr, m_size, &None, &load_fn);
                    }
                };
                granular.query_modified_seq(address, size, &region_modified, ctx_seq);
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
                            });
                            if self.has_virtual_deps.load(Ordering::Acquire) {
                                self.copy_to_dependant_virtual_buffers(self.address, buf_size);
                            }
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
        if self.can_swap_backing {
            self.backing_state.write().record_set();
        }
        let offset = (m_address - self.address) as i32;
        let len = m_size as usize;
        let handle = self.handle();
        with_sync_bytes(&self.physical_memory, m_address, len, |bytes| {
            self.renderer.set_buffer_data(handle, offset, bytes);
        });
        if self.has_virtual_deps.load(Ordering::Acquire) {
            self.copy_to_dependant_virtual_buffers(m_address, m_size);
        }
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

        self.try_register_sync_action();
    }

    /// Clear modified ranges in a region.
    pub fn clear_modified(&self, address: u64, size: u64) {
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

    /// Register the external-flush callback on this buffer's tracking handle for
    /// `[address, address + size)` so CPU reads flush GPU-modified bytes first.
    fn register_external_flush_range(&self, address: u64, size: u64) {
        let weak = self.self_weak.clone();
        if let Some(ref granular) = self.memory_tracking_granular {
            granular.register_action(
                address,
                size,
                Arc::new(move |addr, sz| {
                    if let Some(buf) = weak.upgrade() {
                        buf.external_flush(addr, sz);
                    }
                }),
            );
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
        if self.has_modified_ranges.load(Ordering::Acquire) {
            if let Some(ref ranges) = *self.modified_ranges.read() {
                ranges.clear(m_address, m_size);
            }
        }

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
    /// sibling pages within the same completed syncpoint (up to 256 KiB) in one
    /// readback and clearing their granular `pre_action` callbacks so sequential
    /// CPU reads across multi-page buffers avoid per-page SEH fault storms.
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
                let buf_addr = self.address;
                let buf_size = self.size();
                let (removed_spans, has_newer) = ranges.wait_for_and_flush_ranges_coalesced(
                    aligned_addr,
                    aligned_size,
                    COALESCE_MAX_BYTES,
                    current_sync,
                    &|sync| {
                        self.has_external_flushed.store(true, Ordering::Release);
                        let t0 = diag.then(std::time::Instant::now);
                        renderer.wait_sync(sync);
                        if let Some(t0) = t0 {
                            let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                            let n = EXT_FLUSH_WAIT_CNT.fetch_add(1, Ordering::Relaxed);
                            EXT_FLUSH_WAIT_NS.fetch_add(ns, Ordering::Relaxed);
                            if n < 15 {
                                eprintln!(
                                    "[diag-ext-flush] wait_sync #{n} buf={buf_addr:#x}+{buf_size} req={address:#x}+{size} sync={sync} dt={:.2}ms",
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
                                &|p_addr, p_sz| !ranges.has_range(p_addr, p_sz),
                            );
                        }
                    }
                }
                has_newer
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
        let access = self
            .backing_state
            .write()
            .switch_access(self.sparse_compatible);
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
        }

        self.handle.store(new_handle.as_raw(), Ordering::Release);
        self.cached_host_bda.store(0, Ordering::Release);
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
        self.cached_host_bda.store(0, Ordering::Release);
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
    /// Corresponds to C# `Buffer.CopyToDependantVirtualBuffer`.
    pub fn copy_to_dependant_virtual_buffer(&self, vbuf: &dyn VirtualBufferDependency) {
        let src_handle = self.handle();
        let dst_handle = vbuf.handle();
        for (phys_off, virt_off, sz) in vbuf.physical_dependencies_for(self) {
            self.renderer.copy_buffer(
                src_handle,
                dst_handle,
                phys_off as i32,
                virt_off as i32,
                sz as i32,
            );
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

    /// Copy modified ranges back from any dependant virtual buffers into this
    /// physical buffer (ordered by virtual modification sequence so the latest
    /// GPU write wins).
    ///
    /// Corresponds to C# `Buffer.CopyFromDependantVirtualBuffers`.
    pub fn copy_from_dependant_virtual_buffers(&self) {
        if !self.has_virtual_deps.load(Ordering::Acquire) {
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
    pub fn flush_modified_range(&self, address: u64, size: u64) {
        self.copy_from_dependant_virtual_buffers();
        let modified = self.modified_ranges.read();
        if let Some(ref ranges) = *modified {
            let clamped_start = address.max(self.address);
            let clamped_end = address.saturating_add(size).min(self.end_address());
            if clamped_start < clamped_end {
                let len = clamped_end - clamped_start;
                ranges.get_ranges(clamped_start, len, &|addr, sz| {
                    self.flush(addr, sz, self.context.sync_number());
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
    }

    impl MockRendererOps {
        fn new() -> Self {
            Self {
                buffers: Mutex::new(Vec::new()),
                next_handle: AtomicU64::new(1),
                copy_log: Mutex::new(Vec::new()),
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

    struct MockContextOps {
        sync_number: AtomicU64,
        sequence_number: AtomicI32,
        sync_actions: Mutex<Vec<Box<dyn crate::synchronization::SyncActionHandler + Send>>>,
        recreated_count: AtomicU64,
    }

    impl MockContextOps {
        fn new() -> Self {
            Self {
                sync_number: AtomicU64::new(0),
                sequence_number: AtomicI32::new(0),
                sync_actions: Mutex::new(Vec::new()),
                recreated_count: AtomicU64::new(0),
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
    }

    // -- Mock physical memory using real MemoryTracking --

    struct MockCpuMemory {
        data: Mutex<Vec<u8>>,
        tracking: ryujinx_memory::tracking::MemoryTracking,
    }

    impl MockCpuMemory {
        fn new(size: usize) -> Self {
            Self {
                data: Mutex::new(vec![0u8; size]),
                tracking: make_test_tracking(),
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
            _va: u64,
            _size: u64,
            _write: bool,
            _precise: bool,
            _exempt_id: Option<i32>,
        ) {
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
    fn buffer_change_backing_notifies_context_recreated() {
        let (buf, _renderer, ctx) = make_test_buffer(0x1000, 0x1000);
        let old_handle = buf.handle();
        assert_eq!(ctx.buffer_generation(), 0);
        buf.change_backing();
        assert_ne!(buf.handle(), old_handle);
        assert_eq!(ctx.buffer_generation(), 1);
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
    }

    impl MockRendererOps {
        pub fn new() -> Self {
            Self {
                buffers: Mutex::new(Vec::new()),
                next_handle: AtomicU64::new(1),
                copy_log: Mutex::new(Vec::new()),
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
            _va: u64,
            _size: u64,
            _write: bool,
            _precise: bool,
            _exempt_id: Option<i32>,
        ) {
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
