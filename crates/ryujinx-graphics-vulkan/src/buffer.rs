// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A Vulkan GPU buffer + the renderer-side registry mapping opaque
//! [`BufferHandle`]s to live buffers.
//!
//! Buffers are host-visible and persistently mapped, except that discrete GPUs
//! keep the ones the GPU reads most in unmapped VRAM. When a buffer is idle on
//! the GPU (`last_used_submission <= retired_submission_id`), CPU `set_data`
//! writes directly to mapped memory, or for VRAM queues a copy that runs ahead of
//! the active command buffer. When a buffer has already been referenced
//! by commands in the active or in-flight command buffer, `set_data` records an
//! ordered GPU-side update (`vkCmdUpdateBuffer` or staging `vkCmdCopyBuffer`)
//! onto the active command buffer so earlier draws in the same batch observe the
//! prior contents without stalling the CPU. `get_data` flushes pending GPU work
//! before reading back, and `delete` defers destruction until fence retirement.

use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock, Weak};

use parking_lot::{Mutex, MutexGuard, RwLockReadGuard};

/// Diagnostic breakdown of `end_render_pass_reason(8)` (`bcp`) callers,
/// enabled only when `RYUJINX_DIAG_STATS=1`.
fn diag_rpe_bcp_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
}

/// What needed queued mirrors in their canonical buffers while a render pass was open, and
/// so ended it with `end_render_pass_reason(5)` (`mir`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum MirrorDrainCause {
    /// The first draw of a command buffer that reads memory through raw addresses. The
    /// copies could have gone ahead of the command buffer if nothing else used the buffers.
    #[default]
    BdaFirst,
    /// A later draw that reads memory through raw addresses.
    BdaLater,
    Uniform,
    /// A storage buffer with a mirror within its declared range.
    Storage,
    /// A storage buffer with mirrors only behind its declared range.
    StorageTail,
    Texel,
    Vertex,
    Index,
    /// Indirect, count, and transform feedback buffers.
    Indirect,
}

impl MirrorDrainCause {
    const NAMES: [&str; 9] = [
        "bda_first",
        "bda_later",
        "ubo",
        "ssbo",
        "ssbo_tail",
        "texel",
        "vb",
        "ib",
        "indirect",
    ];
}

/// Draws with raw device address reads that left queued mirrors of exposed buffers alone.
static RAW_READS_KEPT: AtomicU64 = AtomicU64::new(0);
/// Times such mirrors became visible to raw device address reads, by the guest's barriers,
/// because of an [`UploadSource::Host`] upload, and because their buffer just got exposed.
static MIRRORS_PUBLISHED: AtomicU64 = AtomicU64::new(0);
static MIRRORS_PUBLISHED_HOST: AtomicU64 = AtomicU64::new(0);
static MIRRORS_PUBLISHED_EXPOSED: AtomicU64 = AtomicU64::new(0);

/// Count a draw that reads through raw device addresses, and keeps the render pass open
/// although mirrors of exposed buffers are queued.
pub(crate) fn note_raw_read_kept_mirrors() {
    if diag_rpe_bcp_enabled() {
        RAW_READS_KEPT.fetch_add(1, AtomicOrdering::Relaxed);
    }
}

/// Publish the queued mirrors of exposed buffers, see [`VulkanDevice::publish_bda_mirrors`].
fn publish_mirrors(device: &VulkanDevice, counter: &AtomicU64) {
    if device.publish_bda_mirrors() && diag_rpe_bcp_enabled() {
        counter.fetch_add(1, AtomicOrdering::Relaxed);
    }
}

/// Publish the queued mirrors of exposed buffers for a barrier of the guest.
pub(crate) fn publish_guest_writes(device: &VulkanDevice) {
    publish_mirrors(device, &MIRRORS_PUBLISHED);
}

static MIRROR_DRAINS: [AtomicU64; MirrorDrainCause::NAMES.len()] =
    [const { AtomicU64::new(0) }; MirrorDrainCause::NAMES.len()];

/// Count a render pass of `device` that is about to be ended for `cause`, if diagnostics
/// are enabled and one is open.
pub(crate) fn note_mirror_drain(device: &VulkanDevice, cause: MirrorDrainCause) {
    if diag_rpe_bcp_enabled() && device.recorder().has_active_render_pass() {
        MIRROR_DRAINS[cause as usize].fetch_add(1, AtomicOrdering::Relaxed);
    }
}

/// Draws and dispatches that read memory through raw addresses and left the mirrors of
/// inline uniform buffer updates alone.
static BDA_ELIDED_UBO: AtomicU64 = AtomicU64::new(0);

/// Whether shaders that access memory through raw addresses, and also write it if
/// `writes_raw`, need queued mirrors in their canonical buffers first.
///
/// Those of inline uniform buffer updates only have to be there once the guest invalidates
/// its shader data cache, or something may overwrite them.
pub(crate) fn needs_bda_mirror_drain(device: &VulkanDevice, writes_raw: bool) -> bool {
    if device.has_bda_deferred_mirrors_fast() {
        return true;
    }
    let mirror_gen = device.ubo_inline_mirror_gen();
    if mirror_gen == 0 {
        if device.shader_data_inval_pending() {
            device.clear_shader_data_inval_pending();
        }
        return false;
    }
    let is_needed = writes_raw
        || mirror_gen != device.shader_data_inval_gen()
        || device.shader_data_inval_pending();
    if !is_needed && diag_rpe_bcp_enabled() {
        BDA_ELIDED_UBO.fetch_add(1, AtomicOrdering::Relaxed);
    }
    is_needed
}

/// Whether shaders have to see inline uniform buffer updates through raw addresses right
/// away, enabled with `RYUJINX_VK_BDA_STRICT_UBO=1`.
fn is_bda_ubo_strict() -> bool {
    static STRICT: OnceLock<bool> = OnceLock::new();
    *STRICT.get_or_init(|| std::env::var("RYUJINX_VK_BDA_STRICT_UBO").is_ok_and(|v| v == "1"))
}

/// The non-zero ones of `counts`, by the name of their [`MirrorDrainCause`].
fn format_mirror_drains(counts: [u64; MirrorDrainCause::NAMES.len()]) -> String {
    let named = MirrorDrainCause::NAMES.iter().zip(counts);
    let parts: Vec<_> = named
        .filter(|&(_, count)| count > 0)
        .map(|(name, count)| format!("{name}={count}"))
        .collect();
    parts.join(" ")
}

static RPE_BCP_SPARSE: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_GET: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_FILL_GPU: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_FILL_FAST: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_FILL_MIRRORED: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_COPY_GPU: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_COPY_IN_PASS: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_COPY_OUT_PASS: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_COPY_FAST: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_COPY_HOISTED: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_COPY_MIRRORED: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_COPY_SRC_GPU: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_COPY_DST_BUSY: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_COPY_TOO_BIG: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_COPY_VRAM_SRC: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_COPY_BDA_SRC: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_COPY_SPARSE: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_COPY_UNMAPPED_DST: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_COPY_OTHER: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_FILL_BYTES: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_COPY_BYTES: AtomicU64 = AtomicU64::new(0);

static RPE_BUF_MIRROR_OK: AtomicU64 = AtomicU64::new(0);
static RPE_BUF_BREAK_BIG: AtomicU64 = AtomicU64::new(0);
static RPE_BUF_BREAK_QUAD: AtomicU64 = AtomicU64::new(0);
static RPE_BUF_BREAK_SPARSE: AtomicU64 = AtomicU64::new(0);
static RPE_BUF_BREAK_GPU_WR: AtomicU64 = AtomicU64::new(0);
static RPE_BUF_BREAK_STG: AtomicU64 = AtomicU64::new(0);
static RPE_BUF_BREAK_BYTES: AtomicU64 = AtomicU64::new(0);
static SET_DATA_CPU_DIRECT: AtomicU64 = AtomicU64::new(0);
static SET_DATA_GPU_RANGE: AtomicU64 = AtomicU64::new(0);
static SET_DATA_GPU_BDA_ONLY: AtomicU64 = AtomicU64::new(0);
static SET_DATA_GPU_SPARSE: AtomicU64 = AtomicU64::new(0);
static SET_DATA_VRAM_IDLE: AtomicU64 = AtomicU64::new(0);
static SET_DATA_HOISTED: AtomicU64 = AtomicU64::new(0);
static COMPOSITE_CPU: AtomicU64 = AtomicU64::new(0);
static COMPOSITE_GPU: AtomicU64 = AtomicU64::new(0);

use crate::memory::Allocation;
use ash::vk;
use gpu_allocator::MemoryLocation;
use ryujinx_graphics_gal::{BufferAccess, BufferHandle, BufferRange};

use crate::VulkanError;
use crate::cb_pool::{
    DeferredResource, FastDescKeyHasher, MirrorExposure, READBACK_MAX_RETIRED_SLICES,
    has_untagged_readback_snapshot,
};
use crate::checkpoints::CheckpointKind;
use crate::device::VulkanDevice;

/// Maximum per-buffer tracked `(sub_id, start, end)` ranges before collapsing
/// to whole-buffer hazard tracking for that submission.
const MAX_TRACKED_RANGES: usize = 1024;
/// Range count threshold at which retired submissions (`sub_id <= retired`) are
/// eagerly pruned inside `mark_range_used` so long-lived vertex/uniform buffers
/// never spuriously overflow into whole-buffer hazard tracking.
const PRUNE_RANGES_THRESHOLD: usize = 128;

/// Pipeline stages that read or write GPU buffers (narrower than `ALL_COMMANDS`
/// so buffer hazards do not stall color/depth attachment output).
pub(crate) fn buffer_pipeline_stages(device: &VulkanDevice) -> vk::PipelineStageFlags {
    let mut stages = vk::PipelineStageFlags::DRAW_INDIRECT
        | vk::PipelineStageFlags::VERTEX_INPUT
        | vk::PipelineStageFlags::VERTEX_SHADER
        | vk::PipelineStageFlags::TESSELLATION_CONTROL_SHADER
        | vk::PipelineStageFlags::TESSELLATION_EVALUATION_SHADER
        | vk::PipelineStageFlags::GEOMETRY_SHADER
        | vk::PipelineStageFlags::FRAGMENT_SHADER
        | vk::PipelineStageFlags::COMPUTE_SHADER
        | vk::PipelineStageFlags::TRANSFER;
    if device.transform_feedback_supported() {
        stages |= vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT;
    }
    stages
}

/// One staging mirror slice `[offset, offset + len)` pointing into a
/// persistently-mapped [`CommandRecorder`](crate::cb_pool::CommandRecorder)
/// staging chunk valid for the current submission.
#[derive(Clone, Copy)]
pub(crate) struct MirrorSlice {
    /// Byte offset in the mirrored (canonical) buffer.
    pub(crate) offset: usize,
    /// Byte length.
    pub(crate) len: usize,
    /// Staging buffer holding the bytes.
    pub(crate) stg_buf: vk::Buffer,
    /// Byte offset of the slice in `stg_buf`.
    pub(crate) stg_off: u64,
}

/// Insert `new` into `segments` (sorted by offset, non-overlapping), cutting the
/// bytes it supersedes out of older segments.
///
/// Keeping only the newest bytes per range makes overlap and coverage queries a
/// binary search, and a range is served by one mirror exactly when it lies
/// inside a single segment.
pub(crate) fn insert_mirror_segment(segments: &mut Vec<MirrorSlice>, new: MirrorSlice) {
    replace_mirror_segments(segments, new.offset, new.offset + new.len, Some(new));
}

/// Cut `[start, end)` out of `segments` (sorted by offset, non-overlapping), and put
/// `new` there if given.
fn replace_mirror_segments(
    segments: &mut Vec<MirrorSlice>,
    start: usize,
    end: usize,
    new: Option<MirrorSlice>,
) {
    let first = segments.partition_point(|m| m.offset + m.len <= start);
    let mut last = first;
    let mut head = None;
    let mut tail = None;
    while let Some(old) = segments.get(last).copied() {
        if old.offset >= end {
            break;
        }
        let old_end = old.offset + old.len;
        if old.offset < start {
            head = Some(MirrorSlice {
                len: start - old.offset,
                ..old
            });
        }
        if old_end > end {
            tail = Some(MirrorSlice {
                offset: end,
                len: old_end - end,
                stg_buf: old.stg_buf,
                stg_off: old.stg_off + (end - old.offset) as u64,
            });
        }
        last += 1;
    }
    if first == last {
        if let Some(new) = new {
            segments.insert(first, new);
        }
    } else {
        drop(segments.splice(first..last, head.into_iter().chain(new).chain(tail)));
    }
}

/// First of `segments` (sorted by offset, non-overlapping) to overlap
/// `[offset, offset + len)`.
fn first_overlapping_segment(
    segments: &[MirrorSlice],
    offset: usize,
    len: usize,
) -> Option<MirrorSlice> {
    let end = offset.saturating_add(len);
    let idx = segments.partition_point(|m| m.offset + m.len <= offset);
    segments.get(idx).copied().filter(|m| m.offset < end)
}

/// Bytes from `from` to the end of a buffer that shaders up to submission `sub_id` may
/// reach through a storage binding, however few of them the guest declared.
#[derive(Clone, Copy, Default)]
struct StorageReach {
    sub_id: u64,
    from: usize,
}

impl StorageReach {
    /// Add a binding at `from` used by `sub_id`, forgetting submissions up to `retired`.
    fn note(&mut self, sub_id: u64, retired: u64, from: usize) {
        if self.sub_id > retired {
            self.from = self.from.min(from);
            self.sub_id = self.sub_id.max(sub_id);
        } else {
            *self = Self { sub_id, from };
        }
    }

    /// Whether submission `first` or a later one may reach a byte before `end`.
    const fn covers(self, first: u64, end: usize) -> bool {
        self.sub_id >= first && self.from < end
    }

    /// Highest unretired submission (`> retired`) that may reach a byte before
    /// `end`, or `0` if none.
    const fn sub_covering(self, retired: u64, end: usize) -> u64 {
        if self.sub_id > retired && self.from < end {
            self.sub_id
        } else {
            0
        }
    }
}

/// A CPU upload that [`BufferRegistry::record_gpu_buffer_update`] recorded.
#[derive(Clone, Copy)]
struct RecordedUpload {
    sub_id: u64,
    /// Buffer and offset of a copy of the bytes that is kept until `sub_id` retires.
    staging: Option<(vk::Buffer, u64)>,
}

/// What is known about writes through raw device addresses, which name no buffer.
#[derive(Clone, Copy, Default)]
pub(crate) struct RawWrites {
    /// [`VulkanDevice::bda_write_gen_fast`] value that covers them.
    write_gen: u64,
    /// No submission after this one contains any.
    last_sub: u64,
}

/// Where the newest value of some bytes of a composite is found.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CompositeSource {
    /// The staging slice of an active mirror, or of an earlier upload by the active
    /// submission.
    Mirror(vk::Buffer, u64),
    /// A CPU copy: `shadow_pages`, or the host shadow of a buffer in VRAM.
    Shadow,
    /// The mapped buffer, which no unretired submission writes.
    Mapped,
    /// The buffer as it is before the active command buffer executes.
    Prologue,
}

/// Inline stack capacity for [`CompositePlan`] before spilling to heap.
const INLINE_COMPOSITE_PARTS: usize = 16;

/// Stack-backed composite plan holding up to [`INLINE_COMPOSITE_PARTS`] segments
/// inline and spilling to a `Vec` only when a composite has more than 16 parts.
struct CompositePlan {
    inline: [(usize, usize, CompositeSource); INLINE_COMPOSITE_PARTS],
    len: usize,
    overflow: Option<Vec<(usize, usize, CompositeSource)>>,
}

impl CompositePlan {
    #[inline]
    const fn new() -> Self {
        Self {
            inline: [(0, 0, CompositeSource::Shadow); INLINE_COMPOSITE_PARTS],
            len: 0,
            overflow: None,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    #[inline]
    fn as_slice(&self) -> &[(usize, usize, CompositeSource)] {
        self.overflow.as_deref().unwrap_or(&self.inline[..self.len])
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [(usize, usize, CompositeSource)] {
        self.overflow
            .as_deref_mut()
            .unwrap_or(&mut self.inline[..self.len])
    }

    #[inline]
    fn last_mut(&mut self) -> Option<&mut (usize, usize, CompositeSource)> {
        self.as_mut_slice().last_mut()
    }

    #[inline]
    fn push(&mut self, part: (usize, usize, CompositeSource)) {
        if let Some(v) = self.overflow.as_mut() {
            v.push(part);
        } else if self.len < INLINE_COMPOSITE_PARTS {
            self.inline[self.len] = part;
            self.len += 1;
        } else {
            let mut v = Vec::with_capacity(INLINE_COMPOSITE_PARTS * 2);
            v.extend_from_slice(&self.inline);
            v.push(part);
            self.overflow = Some(v);
        }
    }
}

/// Append `[start, stop)` to `plan`, as part of the last entry if both are one piece of
/// the same source.
fn push_composite_part(
    plan: &mut CompositePlan,
    start: usize,
    stop: usize,
    source: CompositeSource,
) {
    if let Some(last) = plan.last_mut() {
        let continues = match (last.2, source) {
            (CompositeSource::Mirror(last_buf, last_off), CompositeSource::Mirror(buf, off)) => {
                last_buf == buf && last_off + (start - last.0) as u64 == off
            }
            (last_source, source) => last_source == source,
        };
        if continues && last.1 == start {
            last.1 = stop;
            return;
        }
    }
    plan.push((start, stop, source));
}

/// Whether `plan` is worth compositing given whether the CPU caches what it reads from
/// the mapped buffer. Uncached reads from [`CompositeSource::Mapped`] are capped at
/// [`MAX_UNCACHED_COMPOSITE_BYTES`], while [`CompositeSource::Mirror`],
/// [`CompositeSource::Shadow`], and [`CompositeSource::Prologue`] slices are allowed
/// up to [`MAX_COMPOSITE_BYTES`].
fn is_composite_affordable(is_host_cached: bool, plan: &[(usize, usize, CompositeSource)]) -> bool {
    if is_host_cached {
        return true;
    }
    let mapped_bytes: usize = plan
        .iter()
        .filter(|&&(_, _, source)| source == CompositeSource::Mapped)
        .fold(0usize, |acc, &(start, stop, _)| {
            acc.saturating_add(stop.saturating_sub(start))
        });
    mapped_bytes <= MAX_UNCACHED_COMPOSITE_BYTES
}

/// Page granularity for lazy sparse CPU shadows enabling zero-split mid-pass
/// staging composites even on large (> 1 MiB) merged UBO/VB ring buffers.
const SHADOW_PAGE_SIZE: usize = 4096;
/// Maximum sparse shadow pages cached per buffer (16 MiB cap, auto-pruned on retirement).
const MAX_SHADOW_PAGES: usize = 4096;
/// Tighter sparse 4 KiB shadow page cap per buffer on `<= 18 GiB` hosts (4 MiB cap).
const SMALL_HOST_MAX_SHADOW_PAGES: usize = 1024;

/// Largest binding served from a staging composite instead of ending the render pass.
/// `CommandRecorder::try_alloc_staging_readonly` hands out no more than this.
const MAX_COMPOSITE_BYTES: usize = 262_144;

/// Most composites per buffer that are remembered for identical bindings.
const MAX_CACHED_COMPOSITES: usize = 64;

/// Same as [`MAX_COMPOSITE_BYTES`] if the CPU would have to read some of it from uncached
/// memory, which is so slow that ending the render pass costs less beyond this.
const MAX_UNCACHED_COMPOSITE_BYTES: usize = 8_192;

/// Submissions without a CPU write after which a buffer is taken for static data.
const STATIC_AFTER_SUBMISSIONS: u64 = 4;

/// Granularity at which [`HostShadow`] tracks which bytes the CPU knows. A write only
/// makes the blocks it covers entirely known again, and inline updates of uniform buffers
/// are often shorter than 256 bytes.
const SHADOW_BLOCK_SIZE: usize = 64;

/// Largest unmapped VRAM buffer that keeps a CPU [`HostShadow`] copy.
/// Larger arenas (e.g. 64–512 MiB Switch 2 VRAM pools) would otherwise duplicate
/// gigabytes of VRAM in host RAM on the first CPU write.
const MAX_HOST_SHADOW_BYTES: usize = 16 * 1024 * 1024;
/// Tighter per-buffer `HostShadow` cap on `<= 18 GiB` hosts (4 MiB).
const SMALL_HOST_MAX_HOST_SHADOW_BYTES: usize = 4 * 1024 * 1024;
/// Global live `HostShadow` byte cap across all buffers on hosts with `> 18 GiB` RAM (512 MiB).
const GLOBAL_HOST_SHADOW_CAP_BYTES: usize = 512 * 1024 * 1024;
/// Tighter global live `HostShadow` byte cap across all buffers on `<= 18 GiB` hosts (128 MiB).
const SMALL_HOST_GLOBAL_HOST_SHADOW_CAP_BYTES: usize = 128 * 1024 * 1024;
/// Submissions an unmapped buffer must sit completely idle before its `HostShadow`
/// bytes are proactively released during periodic shadow pruning.
const HOST_SHADOW_IDLE_PRUNE_SUBS: u64 = 120;

const fn max_host_shadow_bytes_for_ram(total_ram_kib: Option<u64>) -> usize {
    if crate::compile_gate::is_small_host_ram(total_ram_kib) {
        SMALL_HOST_MAX_HOST_SHADOW_BYTES
    } else {
        MAX_HOST_SHADOW_BYTES
    }
}

const fn max_shadow_pages_for_ram(total_ram_kib: Option<u64>) -> usize {
    if crate::compile_gate::is_small_host_ram(total_ram_kib) {
        SMALL_HOST_MAX_SHADOW_PAGES
    } else {
        MAX_SHADOW_PAGES
    }
}

const fn global_host_shadow_cap_for_ram(total_ram_kib: Option<u64>) -> usize {
    if crate::compile_gate::is_small_host_ram(total_ram_kib) {
        SMALL_HOST_GLOBAL_HOST_SHADOW_CAP_BYTES
    } else {
        GLOBAL_HOST_SHADOW_CAP_BYTES
    }
}

#[inline]
fn max_host_shadow_bytes() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| max_host_shadow_bytes_for_ram(crate::compile_gate::total_host_ram_kib()))
}

#[inline]
fn max_shadow_pages() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| max_shadow_pages_for_ram(crate::compile_gate::total_host_ram_kib()))
}

#[inline]
fn global_host_shadow_cap_bytes() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| global_host_shadow_cap_for_ram(crate::compile_gate::total_host_ram_kib()))
}

/// Most uploads of the active submission that a buffer remembers for composites.
const MAX_SUB_UPLOADS: usize = 256;

/// Largest copy or fill touching VRAM that is uploaded from the CPU when it knows
/// the bytes, instead of ending the open render pass for a GPU command.
const MAX_CPU_RELAYED_BYTES: usize = 256 * 1024;

/// Largest copy that the CPU does if it reads the source from cached host memory.
const MAX_HOST_CACHED_FAST_COPY_BYTES: usize = 2 * 1024 * 1024;

/// CPU copy of a buffer in VRAM the CPU cannot map, holding everything it wrote.
///
/// Reads that would otherwise need a GPU round-trip (partial-update composites,
/// quad index expansion, guest reads of CPU data) are served from here. Blocks the
/// GPU may have written are stale until the CPU overwrites them completely.
struct HostShadow {
    size: usize,
    /// Allocated by the first CPU write, so GPU-only buffers cost no host memory.
    bytes: Vec<u8>,
    /// One bit per [`SHADOW_BLOCK_SIZE`] block (allocated lazily when `has_stale`
    /// first becomes `true` so purely CPU-written buffers never allocate or scan it).
    stale: Vec<u64>,
    /// Fast summary flag: `false` when every block in `stale` is clean (`0`).
    has_stale: bool,
    /// [`VulkanDevice::bda_write_gen_fast`] value whose writes `stale` covers.
    bda_write_gen: u64,
}

impl HostShadow {
    const fn new(size: usize, bda_write_gen: u64) -> Self {
        Self {
            size,
            bytes: Vec::new(),
            stale: Vec::new(),
            has_stale: false,
            bda_write_gen,
        }
    }

    fn ensure_stale(&mut self) {
        if self.stale.is_empty() {
            let blocks = self.size.div_ceil(SHADOW_BLOCK_SIZE);
            self.stale.resize(blocks.div_ceil(64), 0);
        }
    }

    /// Call `f` with every `stale` word index covering `blocks` and the mask of the
    /// covered bits in it.
    fn for_each_word(blocks: std::ops::Range<usize>, mut f: impl FnMut(usize, u64)) {
        let mut block = blocks.start;
        while block < blocks.end {
            let bit = block % 64;
            let count = (64 - bit).min(blocks.end - block);
            f(block / 64, (u64::MAX >> (64 - count)) << bit);
            block += count;
        }
    }

    /// Store a CPU write, returning whether it made any stale block valid.
    fn write(&mut self, offset: usize, data: &[u8]) -> bool {
        let end = offset.saturating_add(data.len()).min(self.size);
        if offset >= end {
            return false;
        }
        if self.bytes.is_empty() {
            self.bytes = vec![0; self.size];
        }
        self.bytes[offset..end].copy_from_slice(&data[..end - offset]);
        if !self.has_stale {
            return false;
        }
        let last = if end == self.size {
            end.div_ceil(SHADOW_BLOCK_SIZE)
        } else {
            end / SHADOW_BLOCK_SIZE
        };
        let stale = &mut self.stale;
        let mut refreshed = false;
        Self::for_each_word(offset.div_ceil(SHADOW_BLOCK_SIZE)..last, |word, mask| {
            refreshed |= stale[word] & mask != 0;
            stale[word] &= !mask;
        });
        if refreshed && stale.iter().all(|&w| w == 0) {
            self.has_stale = false;
        }
        refreshed
    }

    /// Note that the GPU may have written `[offset, offset + len)`.
    fn mark_stale(&mut self, offset: usize, len: usize) {
        let end = offset.saturating_add(len).min(self.size);
        if offset >= end {
            return;
        }
        self.ensure_stale();
        self.has_stale = true;
        let stale = &mut self.stale;
        Self::for_each_word(
            offset / SHADOW_BLOCK_SIZE..end.div_ceil(SHADOW_BLOCK_SIZE),
            |word, mask| stale[word] |= mask,
        );
    }

    fn mark_all_stale(&mut self) {
        self.bytes = Vec::new();
        self.ensure_stale();
        self.stale.fill(u64::MAX);
        self.has_stale = true;
    }

    /// The bytes `[offset, offset + len)`, if the CPU knows all of them.
    fn get(&self, offset: usize, len: usize) -> Option<&[u8]> {
        let end = offset.checked_add(len)?;
        let bytes = self.bytes.get(offset..end)?;
        if len == 0 {
            return None;
        }
        if !self.has_stale {
            return Some(bytes);
        }
        let mut valid = true;
        Self::for_each_word(
            offset / SHADOW_BLOCK_SIZE..end.div_ceil(SHADOW_BLOCK_SIZE),
            |word, mask| valid &= self.stale[word] & mask == 0,
        );
        valid.then_some(bytes)
    }

    /// Replace the bytes in `out`, read from the GPU at `offset`, with newer ones
    /// the CPU wrote.
    fn overlay(&self, offset: usize, out: &mut [u8]) {
        let end = offset.saturating_add(out.len()).min(self.bytes.len());
        if offset >= end {
            return;
        }
        if !self.has_stale {
            out[..end - offset].copy_from_slice(&self.bytes[offset..end]);
            return;
        }
        let mut start = offset;
        while start < end {
            let block = start / SHADOW_BLOCK_SIZE;
            let stop = ((block + 1) * SHADOW_BLOCK_SIZE).min(end);
            if self.stale[block / 64] & (1 << (block % 64)) == 0 {
                out[start - offset..stop - offset].copy_from_slice(&self.bytes[start..stop]);
            }
            start = stop;
        }
    }
}

/// Smallest buffer worth placing in VRAM.
///
/// Smaller ones fit the GPU's caches, and they are the ones the guest reads back:
/// compute results, counters, indirect arguments. Out of the CPU's reach, every
/// such read queues a GPU copy behind all frames submitted before it.
const MIN_VRAM_BUFFER_SIZE: usize = 64 * 1024;

/// Largest CPU-written static indirect buffer that
/// `BufferRegistryGuard::vk_buffer_marked_range_canonical` may promote to
/// whole-buffer tracking (`mark_used_whole`). Larger CPU-written shared arenas
/// are tracked strictly per range so an indirect draw never forces disjoint CPU
/// writes into GPU copies or mirrors.
const MAX_INDIRECT_STATIC_WHOLE_BYTES: usize = 256 * 1024;

/// Free VRAM below which it is left to textures and render targets.
const MIN_FREE_VRAM_MIB: u64 = 384;

/// Live spilled VRAM threshold above which unhinted guest buffers stay in host memory
/// if the VRAM budget is unknown.
const MAX_LIVE_SPILL_BEFORE_SCARCE_BYTES: u64 = 64 * 1024 * 1024;

/// Whether textures need the remaining VRAM more than buffers do: less than 384 MiB of
/// it is free or, without a known budget, live spilled allocations exceed 64 MiB. A
/// spilled texture stays in system memory for as long as it lives, so with a budget it
/// says nothing about how much VRAM is free by now.
const fn is_vram_scarce(live_spilled_bytes: u64, used_mib: u64, budget_mib: u64) -> bool {
    if budget_mib > 0 {
        budget_mib.saturating_sub(used_mib) < MIN_FREE_VRAM_MIB
    } else {
        live_spilled_bytes > MAX_LIVE_SPILL_BEFORE_SCARCE_BYTES
    }
}

/// Whether a buffer of `size` bytes created with `access` is worth placing in VRAM:
/// explicitly device-local ones and, unless `vram_scarce`, those without a hint, but
/// not small or streaming buffers or ones meant to be read back.
fn prefers_vram(access: BufferAccess, size: usize, vram_scarce: impl FnOnce() -> bool) -> bool {
    let memory = access & BufferAccess::MEMORY_TYPE_MASK;
    size >= MIN_VRAM_BUFFER_SIZE
        && !access.contains(BufferAccess::STREAM)
        && (memory == BufferAccess::DEVICE_MEMORY
            || (memory == BufferAccess::DEFAULT && !vram_scarce()))
}

/// Aliased `(virtual_off, backing_handle, backing_off, size)` span in a sparse virtual buffer.
type SparseBackingSpan = (usize, BufferHandle, usize, usize);

/// Cached raw persistently-mapped host pointer owned by a [`VulkanBuffer`]'s
/// immutable [`Allocation`], avoiding `Option<Allocation>` indirection on
/// millions of direct CPU writes.
#[derive(Clone, Copy)]
struct MappedPtr(Option<std::ptr::NonNull<u8>>);

// SAFETY: The underlying persistently-mapped Vulkan allocation outlives `MappedPtr`
// (destroyed only when `VulkanBuffer` is retired/dropped) and all CPU writes to it
// are synchronized by `BufferRegistry::buffers` mutex or explicit range hazards.
unsafe impl Send for MappedPtr {}
// SAFETY: Shared references to `VulkanBuffer` never mutate overlapping ranges without
// synchronization.
unsafe impl Sync for MappedPtr {}

/// Mapped bytes of a buffer, to access without the registry lock.
///
/// The `BufferRegistry::mapping_gate` it borrows keeps them mapped: a buffer leaves the
/// registry first, and its memory is only freed after everyone has left the gate.
struct MappedSpan<'gate> {
    ptr: std::ptr::NonNull<u8>,
    len: usize,
    gate: std::marker::PhantomData<&'gate ()>,
}

impl MappedSpan<'_> {
    /// Append the bytes to `out`.
    fn append_to(&self, out: &mut Vec<u8>) {
        #[cfg(test)]
        run_before_mapped_access();
        out.reserve(self.len);
        // SAFETY: the gate keeps `len` bytes mapped at `ptr`, and `out` has just reserved
        // as many, which are initialized before they become part of it. A write to the
        // same bytes at the same time is as unordered as it is for the guest, which then
        // may get some old and some new ones.
        unsafe {
            let dst = out.as_mut_ptr().add(out.len());
            std::ptr::copy_nonoverlapping(self.ptr.as_ptr(), dst, self.len);
            out.set_len(out.len() + self.len);
        }
    }

    fn to_vec(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.append_to(&mut out);
        out
    }

    /// Repeat the little-endian bytes of `value`, starting with the first one.
    fn fill(&self, value: u32) {
        #[cfg(test)]
        run_before_mapped_access();
        let words = self.len / 4;
        let tail = words * 4;
        let bytes = value.to_le_bytes();
        // SAFETY: the gate keeps `len` bytes mapped at `ptr`, and the GPU does not use them.
        unsafe {
            #[allow(clippy::cast_ptr_alignment)]
            let dst = self.ptr.as_ptr().cast::<u32>();
            for i in 0..words {
                dst.add(i).write_unaligned(value.to_le());
            }
            for (i, &byte) in bytes.iter().take(self.len - tail).enumerate() {
                self.ptr.as_ptr().add(tail + i).write(byte);
            }
        }
    }
}

#[cfg(test)]
thread_local! {
    /// What the next access to a [`MappedSpan`] on this thread runs first.
    static BEFORE_MAPPED_ACCESS: std::cell::Cell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn run_before_mapped_access() {
    if let Some(run) = BEFORE_MAPPED_ACCESS.take() {
        run();
    }
}

/// Unsorted list of `(sub_id, start, end)` byte intervals with O(1) bounding-box
/// and submission-range fast-skips so hot `set_data` range checks skip linear
/// scans and `Vec::retain` passes when ranges are disjoint or already retired.
struct TrackedRanges {
    entries: Vec<(u64, usize, usize)>,
    min_off: usize,
    max_end: usize,
    min_sub: u64,
    max_sub: u64,
}

impl TrackedRanges {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
            min_off: usize::MAX,
            max_end: 0,
            min_sub: u64::MAX,
            max_sub: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    const fn max_sub(&self) -> u64 {
        self.max_sub
    }

    #[inline]
    const fn all_before(&self, sub_id: u64) -> bool {
        self.max_sub < sub_id
    }

    #[inline]
    fn clear(&mut self) {
        self.entries.clear();
        self.min_off = usize::MAX;
        self.max_end = 0;
        self.min_sub = u64::MAX;
        self.max_sub = 0;
    }

    #[inline]
    fn push(&mut self, sub_id: u64, start: usize, end: usize) {
        self.entries.push((sub_id, start, end));
        if start < self.min_off {
            self.min_off = start;
        }
        if end > self.max_end {
            self.max_end = end;
        }
        if sub_id < self.min_sub {
            self.min_sub = sub_id;
        }
        if sub_id > self.max_sub {
            self.max_sub = sub_id;
        }
    }

    fn prune_after(&mut self, retired: u64) {
        if self.entries.is_empty() {
            return;
        }
        if self.max_sub <= retired {
            self.clear();
            return;
        }
        if self.min_sub > retired {
            return;
        }
        let mut min_off = usize::MAX;
        let mut max_end = 0usize;
        let mut min_sub = u64::MAX;
        let mut max_sub = 0u64;
        self.entries.retain(|&(s, rs, re)| {
            if s <= retired {
                return false;
            }
            if rs < min_off {
                min_off = rs;
            }
            if re > max_end {
                max_end = re;
            }
            if s < min_sub {
                min_sub = s;
            }
            if s > max_sub {
                max_sub = s;
            }
            true
        });
        self.min_off = min_off;
        self.max_end = max_end;
        self.min_sub = min_sub;
        self.max_sub = max_sub;
    }

    fn has_recent_containing(&self, sub_id: u64, start: usize, end: usize) -> bool {
        if self.entries.is_empty() || sub_id > self.max_sub || end > self.max_end {
            return false;
        }
        self.entries
            .iter()
            .rev()
            .take(8)
            .any(|&(s, rs, re)| s == sub_id && start >= rs && end <= re)
    }

    fn try_extend_last(&mut self, sub_id: u64, start: usize, end: usize) -> bool {
        let Some(last) = self.entries.last_mut() else {
            return false;
        };
        if last.0 == sub_id && start <= last.2 && end >= last.1 {
            last.1 = last.1.min(start);
            last.2 = last.2.max(end);
            if last.1 < self.min_off {
                self.min_off = last.1;
            }
            if last.2 > self.max_end {
                self.max_end = last.2;
            }
            return true;
        }
        false
    }

    #[inline]
    fn max_sub_overlapping(&mut self, retired: u64, offset: usize, end: usize) -> u64 {
        if self.entries.is_empty() || offset >= end {
            return 0;
        }
        if self.max_sub <= retired {
            self.clear();
            return 0;
        }
        if end <= self.min_off || offset >= self.max_end {
            if self.min_sub <= retired && self.entries.len() >= PRUNE_RANGES_THRESHOLD {
                self.prune_after(retired);
            }
            return 0;
        }
        let mut best = 0u64;
        if self.min_sub > retired {
            for &(s, rs, re) in &self.entries {
                if offset < re && end > rs && s > best {
                    best = s;
                    if best == self.max_sub {
                        break;
                    }
                }
            }
            return best;
        }
        let mut min_off = usize::MAX;
        let mut max_end = 0usize;
        let mut min_sub = u64::MAX;
        let mut max_sub = 0u64;
        self.entries.retain(|&(s, rs, re)| {
            if s <= retired {
                return false;
            }
            if rs < min_off {
                min_off = rs;
            }
            if re > max_end {
                max_end = re;
            }
            if s < min_sub {
                min_sub = s;
            }
            if s > max_sub {
                max_sub = s;
            }
            if offset < re && end > rs && s > best {
                best = s;
            }
            true
        });
        self.min_off = min_off;
        self.max_end = max_end;
        self.min_sub = min_sub;
        self.max_sub = max_sub;
        best
    }

    #[inline]
    fn query_in_use(
        &mut self,
        retired: u64,
        current_sub: u64,
        offset: usize,
        end: usize,
        max_sub_out: &mut u64,
        covered_in_current: &mut bool,
    ) {
        if self.entries.is_empty() {
            return;
        }
        if self.max_sub <= retired {
            self.clear();
            return;
        }
        if end <= self.min_off || offset >= self.max_end {
            if self.min_sub <= retired && self.entries.len() >= PRUNE_RANGES_THRESHOLD {
                self.prune_after(retired);
            }
            return;
        }
        if self.min_sub > retired {
            for &(s, rs, re) in &self.entries {
                if offset < re && end > rs {
                    if s > *max_sub_out {
                        *max_sub_out = s;
                    }
                    if s == current_sub && offset >= rs && end <= re {
                        *covered_in_current = true;
                        if *max_sub_out >= self.max_sub {
                            break;
                        }
                    }
                }
            }
            return;
        }
        let mut min_off = usize::MAX;
        let mut max_end = 0usize;
        let mut min_sub = u64::MAX;
        let mut max_sub = 0u64;
        self.entries.retain(|&(s, rs, re)| {
            if s <= retired {
                return false;
            }
            if rs < min_off {
                min_off = rs;
            }
            if re > max_end {
                max_end = re;
            }
            if s < min_sub {
                min_sub = s;
            }
            if s > max_sub {
                max_sub = s;
            }
            if offset < re && end > rs {
                if s > *max_sub_out {
                    *max_sub_out = s;
                }
                if s == current_sub && offset >= rs && end <= re {
                    *covered_in_current = true;
                }
            }
            true
        });
        self.min_off = min_off;
        self.max_end = max_end;
        self.min_sub = min_sub;
        self.max_sub = max_sub;
    }

    #[inline]
    fn any_since(&self, sub_id: u64, offset: usize, end: usize) -> bool {
        if self.entries.is_empty()
            || self.max_sub < sub_id
            || end <= self.min_off
            || offset >= self.max_end
        {
            return false;
        }
        self.entries
            .iter()
            .any(|&(s, rs, re)| s >= sub_id && rs < end && offset < re)
    }
}

/// A Vulkan buffer with per-range submission tracking, persistently mapped unless
/// it lives in VRAM (see `HostShadow`).
#[allow(clippy::struct_excessive_bools)]
pub struct VulkanBuffer {
    buffer: vk::Buffer,
    allocation: Option<Allocation>,
    /// Cached mapped pointer of `allocation`, when persistently host-mapped.
    mapped_ptr: MappedPtr,
    /// Raw imported `VkDeviceMemory` for zero-copy `VK_EXT_external_memory_host` buffers.
    imported_memory: Option<vk::DeviceMemory>,
    size: usize,
    /// 64-bit GPU device address (`VkDeviceAddress`), or `0` when unsupported.
    device_address: u64,
    /// Highest command-buffer submission id that referenced the entire buffer.
    whole_used_submission: u64,
    /// Highest command-buffer submission id that genuinely *wrote* to the entire
    /// buffer on the GPU (storage-texel/copy-from-image/overflowed ranges).
    real_gpu_written_submission: u64,
    /// Per-range `(sub_id, start, end)` GPU writes (SSBO/TF/fill/copy-dst) so a
    /// GPU write to one sub-region of a large merged buffer never forces a fence
    /// stall when reading a disjoint byte range (such as an indexed-quad IB).
    real_gpu_written_ranges: TrackedRanges,
    /// Highest command-buffer submission id that queued a CPU-sourced GPU upload
    /// (`record_gpu_buffer_update`) into this buffer.
    gpu_update_submission: u64,
    /// Whole-buffer fallback submission id when `gpu_update_ranges` overflows.
    gpu_update_whole_submission: u64,
    /// Range-tracked CPU-sourced GPU uploads `(sub_id, start, end)` for older
    /// unretired submissions (`sub_id < cur_gpu_update_sub`).
    gpu_update_ranges: TrackedRanges,
    /// Submission id corresponding to the sorted, non-overlapping current-CB
    /// upload interval list `gpu_update_ranges_cur`.
    cur_gpu_update_sub: u64,
    /// Sorted, non-overlapping `(start, end)` intervals updated in `cur_gpu_update_sub`
    /// so `gpu_update_sub_for_range` runs in `O(log N)`.
    gpu_update_ranges_cur: Vec<(usize, usize)>,
    /// Monotonic generation bumped on every CPU or GPU write to this buffer
    /// (used to validate cached derived buffers like expanded quad index buffers).
    write_gen: u64,
    /// Set lazily once this buffer is read as a `PrimitiveTopology::Quads` index
    /// buffer so subsequent `record_gpu_buffer_update` writes retain a small
    /// unretired CPU overlay and never stall the GPU to read back CPU bytes.
    is_quad_index_source: bool,
    /// Whether `pending_gpu_updates` exceeded its memory cap and must fall back
    /// to a GPU wait until `gpu_update_submission` retires.
    pending_overflow: bool,
    /// Total bytes retained in `pending_gpu_updates`.
    pending_bytes: usize,
    /// Unretired CPU-sourced `(sub_id, offset, bytes)` updates queued via
    /// `record_gpu_buffer_update`, populated only when `is_quad_index_source`.
    pending_gpu_updates: Vec<(u64, usize, Vec<u8>)>,
    /// Coalesced `(sub_id, start, end)` byte intervals referenced by older
    /// unretired GPU submissions (`sub_id < cur_used_sub`).
    used_ranges: TrackedRanges,
    /// Submission id corresponding to the sorted, non-overlapping current-CB
    /// interval list `used_ranges_cur` (enables `O(log N)` binary search on
    /// per-draw buffer range marking instead of `O(N)` scans).
    cur_used_sub: u64,
    /// Sorted, non-overlapping `(start, end)` byte intervals referenced by
    /// `cur_used_sub`.
    used_ranges_cur: Vec<(usize, usize)>,
    /// Highest submission id with a copy into this buffer in its prologue, i.e. ahead of
    /// everything that `used_ranges_cur` tracks.
    prologue_update_sub: u64,
    /// Sorted, non-overlapping `(start, end)` intervals that the prologue of
    /// `prologue_update_sub` writes. More such copies may follow them, but no direct
    /// write by the CPU until they are done.
    prologue_update_ranges_cur: Vec<(usize, usize)>,
    /// Mirror epoch corresponding to `active_mirrors` (cleared lazily once
    /// `CommandRecorder::end_render_pass` flushes deferred copies and bumps the epoch).
    mirror_epoch: u64,
    /// Active staging mirrors for genuine `set_data` writes, sorted by offset and
    /// non-overlapping (see [`insert_mirror_segment`]), allowing read-only
    /// UBO/VB/IB bindings to use updated bytes directly from staging memory.
    active_mirrors: Vec<MirrorSlice>,
    /// Small read-only composite cache `(offset, len, write_gen, stg_buf, stg_off)`
    /// for `try_composite_mirror` results during `mirror_epoch` — kept separate
    /// from `active_mirrors` so large read-only composites never poison
    /// neighboring offsets in a ring buffer into cascading copies.
    composite_cache: Vec<(usize, usize, u64, vk::Buffer, u64)>,
    /// Sorted `(start, end)` ranges bound as composites during `mirror_epoch`. A GPU
    /// write to one of them makes those composites stale.
    composited_ranges: Vec<(usize, usize)>,
    /// Submission that recorded `sub_uploaded_slices`.
    sub_uploaded_sub: u64,
    /// `RawWrites::write_gen` value that `sub_uploaded_slices` accounts for.
    sub_uploaded_raw_gen: u64,
    /// Bytes uploaded by the CPU in `sub_uploaded_sub` that nothing overwrote since,
    /// sorted by offset and non-overlapping. Unlike `active_mirrors` they outlive the
    /// render pass, as the staging memory is kept until the submission retires.
    sub_uploaded_slices: Vec<MirrorSlice>,
    /// Snapshots in the readback ring that nothing overwrote since, oldest first.
    readback_snapshots: Vec<ReadbackSnapshot>,
    /// Whether nothing was written since [`BufferRegistry::vk_buffer_and_size`], which
    /// whoever takes a snapshot calls right before that.
    unwritten_since_lookup: bool,
    /// Bytes the storage bindings of the last submission using any may access.
    storage_reach: StorageReach,
    /// Bytes unretired submissions may write through storage bindings.
    storage_write_reach: StorageReach,
    /// Highest submission id whose main command buffer, as opposed to its prologue,
    /// contains a CPU-sourced copy into this buffer.
    main_update_sub: u64,
    /// Submission that was active when `set_data` last wrote to this buffer, or when it
    /// was created.
    last_cpu_write_sub: u64,
    /// True once any `set_data*` path has written CPU bytes to this buffer.
    /// Pure GPU-only indirect buffers (`!has_cpu_write`) can safely promote to
    /// whole-buffer tracking without hurting shared CPU-written arenas.
    has_cpu_write: bool,
    /// `RawWrites::write_gen` value that `shadow_pages` accounts for.
    shadow_pages_raw_gen: u64,
    /// Highest submission id that modified the canonical `VkBuffer` via a
    /// non-mirror GPU copy (`record_gpu_buffer_update` or a drained earlier pass).
    canonical_gpu_update_sub: u64,
    /// Sparse 4 KiB CPU-side shadow pages for CPU-written ranges that are
    /// currently in-flight on the GPU, allowing partial mid-render-pass UBO/VB
    /// mirrors to composite into staging without ever ending the render pass
    /// even on large merged constant-buffer pools.
    shadow_pages:
        HashMap<usize, Box<[u8; SHADOW_PAGE_SIZE]>, BuildHasherDefault<FastDescKeyHasher>>,
    /// True when backed by `HOST_CACHED` unified LLC memory (fast CPU reads).
    is_host_cached: bool,
    /// True when backed by `HOST_COHERENT` mapped memory (no explicit
    /// `vkFlushMappedMemoryRanges` needed after direct CPU writes).
    is_host_coherent: bool,
    /// For sparse virtual buffers: aliased `(virtual_off, backing_handle, backing_off, size)` spans.
    sparse_backings: Option<Arc<[SparseBackingSpan]>>,
    /// Active sparse virtual buffer aliases referencing byte ranges of this
    /// buffer: `(sparse_handle, backing_offset, len)`. Recorded in
    /// [`BufferRegistry::create_sparse`] and removed in [`BufferRegistry::delete`],
    /// so non-aliased ranges keep full mirror, direct-write, and fast-copy paths.
    sparse_alias_ranges: Vec<(BufferHandle, usize, usize)>,
    /// True once this buffer's 64-bit `VkDeviceAddress` has been handed out via
    /// [`BufferRegistry::get_device_address`], so `set_data` respects unretired
    /// BDA shader submissions even without explicit descriptor-set bindings.
    bda_exposed: bool,
    /// True once shaders, copies or fills may have written to this buffer, so that it is
    /// more than a uniform buffer the guest updates inline.
    is_gpu_target: bool,
    /// Lock-free flag set once this buffer has been bound as a
    /// `UNIFORM_TEXEL_BUFFER` / `STORAGE_TEXEL_BUFFER`; outside a render pass,
    /// updates go straight to the canonical buffer and render-pass boundaries
    /// drain queued mirrors instead of carrying them into the next pass.
    used_as_texel_buffer: AtomicBool,
    /// Lock-free flag set once this buffer has been bound as a read-only storage
    /// buffer (`SSBO`); outside a render pass, updates go straight to the
    /// canonical buffer and render-pass boundaries drain queued mirrors to avoid
    /// `per_cb_mirror` + `mirrored_storage` composite churn.
    used_as_readonly_ssbo: AtomicBool,
    /// Present when the memory is not mapped, so the CPU only reaches it through
    /// GPU copies.
    host_shadow: Option<HostShadow>,
    /// VRAM reservation to return on deletion (`0` for host memory).
    vram_bytes: u64,
}

/// Result of checking whether a read-only buffer binding can be served directly
/// from an active mid-render-pass staging mirror.
#[derive(Clone, Copy)]
pub(crate) enum ResolvedBufferRange {
    /// No overlapping mid-pass mirror exists: bind the canonical `VkBuffer`.
    Canonical {
        buf: vk::Buffer,
        buf_size: usize,
        is_sparse: bool,
        /// Whether unrelated active mirrors still exist elsewhere in this buffer.
        has_other_mirrors: bool,
        /// Whether the entire buffer is already marked used for the active submission.
        whole_marked: bool,
    },
    /// An active mid-pass mirror completely covers `[offset, offset + len)`.
    Mirrored {
        buf: vk::Buffer,
        offset: u64,
        len: usize,
    },
    /// A partial-overlap mirror exists: caller must end the render pass to flush
    /// deferred mirror copies into the canonical buffer and re-resolve.
    NeedsMirrorFlush,
}

/// Internal lookup outcome for [`VulkanBuffer::lookup_mirror`].
enum MirrorLookup {
    Canonical,
    Mirrored(vk::Buffer, u64),
    NeedsFlush,
}

/// One slot in the generational [`BufferTable`].
struct BufferSlot {
    generation: u32,
    buffer: Option<VulkanBuffer>,
}

/// Generational flat table mapping [`BufferHandle`] (`(gen << 32) | slot`) to
/// live [`VulkanBuffer`]s with `O(1)` direct array indexing and zero hashing.
#[derive(Default)]
struct BufferTable {
    slots: Vec<BufferSlot>,
    free_slots: Vec<u32>,
    raw_writes: RawWrites,
    /// True when `raw_writes.last_sub` fell back to `current_submission_id_fast()`
    /// before `BufferRegistry::note_bda_write` published the exact submission id.
    raw_writes_tentative: bool,
}

impl BufferTable {
    /// Writes through raw device addresses so far, using the exact submission id
    /// recorded by [`BufferRegistry::note_bda_write`] when available so a BDA
    /// write in an earlier submission never falsely poisons `current_sub` as a
    /// BDA-writing submission.
    #[inline]
    fn raw_writes_with_tracked(
        &mut self,
        device: &VulkanDevice,
        last_bda_write_gen: &AtomicU64,
        last_bda_write_sub: &AtomicU64,
    ) -> RawWrites {
        let write_gen = device.bda_write_gen_fast();
        if self.raw_writes.write_gen == write_gen && !self.raw_writes_tentative {
            return self.raw_writes;
        }
        let tracked_gen = last_bda_write_gen.load(AtomicOrdering::Acquire);
        let tracked_sub = last_bda_write_sub.load(AtomicOrdering::Acquire);
        if self.raw_writes.write_gen != write_gen {
            let (last_sub, tentative) = if tracked_gen >= write_gen && tracked_sub > 0 {
                (tracked_sub, tracked_gen != write_gen)
            } else {
                (device.current_submission_id_fast(), true)
            };
            self.raw_writes = RawWrites {
                write_gen,
                last_sub,
            };
            self.raw_writes_tentative = tentative;
        } else if tracked_gen >= write_gen && tracked_sub > 0 {
            if tracked_sub < self.raw_writes.last_sub {
                self.raw_writes.last_sub = tracked_sub;
            }
            if tracked_gen == write_gen {
                self.raw_writes_tentative = false;
            }
        }
        self.raw_writes
    }

    /// Test helper: writes through raw device addresses when a test calls
    /// `device.note_bda_write()` directly without [`BufferRegistry::note_bda_write`].
    #[cfg(test)]
    fn raw_writes(&mut self, device: &VulkanDevice) -> RawWrites {
        let write_gen = device.bda_write_gen_fast();
        if self.raw_writes.write_gen != write_gen {
            self.raw_writes = RawWrites {
                write_gen,
                last_sub: device.current_submission_id_fast(),
            };
            self.raw_writes_tentative = true;
        }
        self.raw_writes
    }

    /// Note that storage bindings of submission `sub_id` start at `offset` in `handle`,
    /// and whether shaders may write through them.
    fn note_storage_reach(
        &mut self,
        handle: BufferHandle,
        sub_id: u64,
        retired: u64,
        offset: usize,
        written: bool,
    ) {
        let Some(buf) = self.get_mut(handle) else {
            return;
        };
        buf.note_storage_reach(sub_id, retired, offset, written);
        let Some(backings) = buf.sparse_backings.clone() else {
            return;
        };
        for &(span_off, backing, backing_off, span_size) in backings.iter() {
            let skipped = offset.saturating_sub(span_off).min(span_size);
            if skipped < span_size {
                if let Some(b) = self.get_mut(backing) {
                    b.note_storage_reach(sub_id, retired, backing_off + skipped, written);
                }
            }
        }
    }

    /// Note that `dst` receives bytes of `src`, which the GPU may have produced.
    fn inherit_gpu_target(&mut self, src: BufferHandle, dst: BufferHandle) {
        if self.get(src).is_some_and(|s| s.is_gpu_target) {
            if let Some(d) = self.get_mut(dst) {
                d.is_gpu_target = true;
            }
        }
    }

    /// Keep the last readback snapshot for later reads if submission `sub_id` copies it
    /// from `[offset, offset + len)` of the VRAM buffer `handle`.
    fn keep_readback_snapshot(
        &mut self,
        device: &VulkanDevice,
        handle: BufferHandle,
        offset: usize,
        len: usize,
        sub_id: u64,
    ) {
        let Some(buffer) = self.get_mut(handle) else {
            return;
        };
        // Mapped buffers are faster to read directly.
        let keep = buffer.is_unmapped_vram()
            && buffer.unwritten_since_lookup
            && !buffer.is_sparse()
            && !buffer.has_sparse_alias_overlap(offset, len);
        let raw_gen = device.readback_ring().lock().tag_snapshot(
            buffer.handle(),
            offset,
            len,
            sub_id,
            keep.then_some(handle),
        );
        if let Some(raw_gen) = raw_gen {
            buffer.note_readback_snapshot(sub_id, raw_gen, offset, len);
            // Storage bindings that were resolved before may write the buffer again in
            // this submission. Have them resolved anew, so that it is noted.
            device.bump_mirror_bucket_gen(handle);
        }
    }

    /// Copy `len` bytes, which both buffers have, from `src` to `dst` ahead of the active
    /// command buffer, so that its open render pass can stay open.
    ///
    /// Returns `false` without doing anything outside a render pass, or if the command
    /// buffer may have written the source or used the destination already.
    #[allow(clippy::too_many_arguments)]
    fn try_hoist_copy(
        &mut self,
        device: &VulkanDevice,
        raw: RawWrites,
        src: BufferHandle,
        dst: BufferHandle,
        src_offset: usize,
        dst_offset: usize,
        len: usize,
    ) -> bool {
        if !device.in_render_pass_fast() {
            return false;
        }
        let current_sub = device.current_submission_id_fast();
        let retired = device.retired_submission_id_fast();
        let epoch = device.mirror_epoch_fast();
        let has_raw_access = device.last_bda_submission_fast() >= current_sub;
        if src == dst {
            let src_end = src_offset.saturating_add(len);
            let dst_end = dst_offset.saturating_add(len);
            if src_offset < dst_end && dst_offset < src_end {
                return false;
            }
            let Some(b) = self.get_mut(src) else {
                return false;
            };
            let may_write_raw = b.bda_exposed && raw.last_sub >= current_sub;
            let is_source_ready = !may_write_raw
                && !b.has_overlapping_mirror(epoch, src_offset, len)
                && b.is_untouched_since_prologue(current_sub, retired, raw, src_offset, len);
            if !is_source_ready
                || b.has_sparse_alias_overlap(dst_offset, len)
                || b.has_overlapping_mirror(epoch, dst_offset, len)
                || !b.can_hoist_upload(
                    current_sub,
                    retired,
                    raw,
                    dst_offset,
                    len,
                    b.bda_exposed && has_raw_access,
                    false,
                )
            {
                return false;
            }
            let handle = b.handle();
            let Some(sub_id) = device.recorder().try_hoist_copy(
                device,
                handle,
                handle,
                src_offset as u64,
                dst_offset as u64,
                len as u64,
            ) else {
                return false;
            };
            b.mark_range_used(sub_id, retired, src_offset, len);
            b.mark_range_used(sub_id, retired, dst_offset, len);
            b.mark_real_gpu_written_range(sub_id, retired, dst_offset, len);
            if len <= MAX_HOST_CACHED_FAST_COPY_BYTES {
                let bda_write_gen = device.bda_write_gen_fast();
                let copied = b
                    .shadowed(bda_write_gen, src_offset, len)
                    .map(<[u8]>::to_vec);
                if let Some(bytes) = copied {
                    if b.write_shadow(bda_write_gen, dst_offset, &bytes) {
                        device.bump_mirror_bucket_gen(dst);
                    }
                }
            }
            return true;
        }
        let Some((s, d)) = self.get_two_mut(src, dst) else {
            return false;
        };
        let may_write_raw = s.bda_exposed && raw.last_sub >= current_sub;
        // Mirrors hold newer bytes, which are only written back when the pass ends.
        let is_source_ready = !may_write_raw
            && !s.has_overlapping_mirror(epoch, src_offset, len)
            && s.is_untouched_since_prologue(current_sub, retired, raw, src_offset, len);
        if !is_source_ready
            || d.has_sparse_alias_overlap(dst_offset, len)
            || d.has_overlapping_mirror(epoch, dst_offset, len)
            || !d.can_hoist_upload(
                current_sub,
                retired,
                raw,
                dst_offset,
                len,
                d.bda_exposed && has_raw_access,
                false,
            )
        {
            return false;
        }
        let Some(sub_id) = device.recorder().try_hoist_copy(
            device,
            s.handle(),
            d.handle(),
            src_offset as u64,
            dst_offset as u64,
            len as u64,
        ) else {
            return false;
        };
        // From now on, the command buffer counts as a user of both ranges, which keeps
        // later uploads and copies behind this one.
        s.mark_range_used(sub_id, retired, src_offset, len);
        d.mark_range_used(sub_id, retired, dst_offset, len);
        d.mark_real_gpu_written_range(sub_id, retired, dst_offset, len);
        if len <= MAX_HOST_CACHED_FAST_COPY_BYTES {
            let bda_write_gen = device.bda_write_gen_fast();
            let refreshed = s
                .shadowed(bda_write_gen, src_offset, len)
                .is_some_and(|bytes| d.write_shadow(bda_write_gen, dst_offset, bytes));
            if refreshed {
                device.bump_mirror_bucket_gen(dst);
            }
        }
        true
    }

    fn insert(&mut self, buffer: VulkanBuffer) -> BufferHandle {
        if let Some(slot_idx) = self.free_slots.pop() {
            let slot = &mut self.slots[slot_idx as usize];
            slot.generation = if slot.generation == u32::MAX {
                1
            } else {
                slot.generation + 1
            };
            slot.buffer = Some(buffer);
            let raw = (u64::from(slot.generation) << 32) | u64::from(slot_idx);
            BufferHandle::from_raw(raw)
        } else {
            let slot_idx = u32::try_from(self.slots.len()).expect("buffer table overflow");
            self.slots.push(BufferSlot {
                generation: 1,
                buffer: Some(buffer),
            });
            let raw = (1u64 << 32) | u64::from(slot_idx);
            BufferHandle::from_raw(raw)
        }
    }

    #[inline]
    fn get(&self, handle: BufferHandle) -> Option<&VulkanBuffer> {
        let raw = handle.as_raw();
        if raw == 0 {
            return None;
        }
        let slot_idx = (raw & 0xFFFF_FFFF) as usize;
        let generation = (raw >> 32) as u32;
        let slot = self.slots.get(slot_idx)?;
        if slot.generation != generation {
            return None;
        }
        slot.buffer.as_ref()
    }

    #[inline]
    fn get_mut(&mut self, handle: BufferHandle) -> Option<&mut VulkanBuffer> {
        let raw = handle.as_raw();
        if raw == 0 {
            return None;
        }
        let slot_idx = (raw & 0xFFFF_FFFF) as usize;
        let generation = (raw >> 32) as u32;
        let slot = self.slots.get_mut(slot_idx)?;
        if slot.generation != generation {
            return None;
        }
        slot.buffer.as_mut()
    }

    #[inline]
    fn get_two_mut(
        &mut self,
        a: BufferHandle,
        b: BufferHandle,
    ) -> Option<(&mut VulkanBuffer, &mut VulkanBuffer)> {
        let raw_a = a.as_raw();
        let raw_b = b.as_raw();
        if raw_a == 0 || raw_b == 0 {
            return None;
        }
        let idx_a = (raw_a & 0xFFFF_FFFF) as usize;
        let idx_b = (raw_b & 0xFFFF_FFFF) as usize;
        let gen_a = (raw_a >> 32) as u32;
        let gen_b = (raw_b >> 32) as u32;
        if idx_a == idx_b || idx_a >= self.slots.len() || idx_b >= self.slots.len() {
            return None;
        }
        let (slot_a, slot_b) = if idx_a < idx_b {
            let (left, right) = self.slots.split_at_mut(idx_b);
            (&mut left[idx_a], &mut right[0])
        } else {
            let (left, right) = self.slots.split_at_mut(idx_a);
            (&mut right[0], &mut left[idx_b])
        };
        if slot_a.generation != gen_a || slot_b.generation != gen_b {
            return None;
        }
        Some((slot_a.buffer.as_mut()?, slot_b.buffer.as_mut()?))
    }

    fn remove(&mut self, handle: BufferHandle) -> Option<VulkanBuffer> {
        let raw = handle.as_raw();
        if raw == 0 {
            return None;
        }
        let slot_idx = (raw & 0xFFFF_FFFF) as usize;
        let generation = (raw >> 32) as u32;
        let slot = self.slots.get_mut(slot_idx)?;
        if slot.generation != generation {
            return None;
        }
        let removed = slot.buffer.take()?;
        if let Ok(idx_u32) = u32::try_from(slot_idx) {
            self.free_slots.push(idx_u32);
        }
        Some(removed)
    }

    fn drain_all(&mut self) -> impl Iterator<Item = VulkanBuffer> + '_ {
        self.free_slots.clear();
        self.slots.drain(..).filter_map(|slot| slot.buffer)
    }

    /// Propagates GPU usage/write hazards from a sparse virtual buffer span
    /// `[v_off, v_off + v_len)` onto its aliased physical backing buffers.
    #[allow(clippy::too_many_arguments)]
    fn propagate_sparse(
        &mut self,
        backings: &[SparseBackingSpan],
        sub_id: u64,
        retired: u64,
        v_off: usize,
        v_len: usize,
        mark_used: bool,
        mark_written: bool,
    ) {
        let v_end = if v_len == usize::MAX {
            usize::MAX
        } else {
            v_off.saturating_add(v_len)
        };
        for &(span_v_off, backing_handle, backing_off, span_size) in backings {
            let span_v_end = span_v_off.saturating_add(span_size);
            let ov_s = v_off.max(span_v_off);
            let ov_e = v_end.min(span_v_end);
            if ov_s >= ov_e {
                continue;
            }
            let b_off = backing_off.saturating_add(ov_s - span_v_off);
            let b_len = ov_e - ov_s;
            if let Some(b) = self.get_mut(backing_handle) {
                if mark_used {
                    b.mark_range_used(sub_id, retired, b_off, b_len);
                }
                if mark_written {
                    b.mark_real_gpu_written_range(sub_id, retired, b_off, b_len);
                }
            }
        }
    }
}

impl VulkanBuffer {
    /// Create a `size`-byte buffer usable for vertex/index/uniform/storage data
    /// and transfers, placed according to `access`. With
    /// [`BufferAccess::SPARSE_COMPATIBLE`], its backing allocation offset and size
    /// are aligned to 64 KiB so it can back `vkQueueBindSparse`.
    fn new(device: &VulkanDevice, size: usize, access: BufferAccess) -> Result<Self, VulkanError> {
        let mut usage = vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
            | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        // The feedback-buffer usage bit is only valid when the extension is on.
        if device.transform_feedback_supported() {
            usage |= vk::BufferUsageFlags::TRANSFORM_FEEDBACK_BUFFER_EXT;
        }
        if device.buffer_device_address_supported() {
            usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        }
        let min_align = if access.contains(BufferAccess::SPARSE_COMPATIBLE) {
            65_536
        } else {
            1
        };
        let vram_scarce = || {
            let (used_mib, budget_mib) = device.vram_usage_mib();
            is_vram_scarce(device.vram_spill_bytes(), used_mib, budget_mib)
        };
        let explicit_device_memory =
            (access & BufferAccess::MEMORY_TYPE_MASK) == BufferAccess::DEVICE_MEMORY;
        let vram = if prefers_vram(access, size, vram_scarce) {
            device.try_create_vram_buffer(size.max(1), usage, min_align, explicit_device_memory)
        } else {
            None
        };
        let vram_bytes = if vram.is_some() {
            size.max(1) as u64
        } else {
            0
        };
        let (buffer, allocation) = if let Some(created) = vram {
            created
        } else {
            device.create_host_buffer_aligned(
                size.max(1),
                usage,
                device.host_buffer_location(),
                min_align,
            )?
        };
        // Keep `is_host_cached == false` for ALL VRAM buffers (including full-ReBAR
        // direct-mapped `BufferAccess::DEFAULT` buffers, whose PCIe BAR mapping is
        // write-combined rather than CPU-cached).
        let is_host_cached = vram_bytes == 0 && device.host_buffers_are_cached();
        let is_host_coherent = allocation
            .memory_properties()
            .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
        let mapped_ptr = MappedPtr(allocation.mapped_ptr().map(std::ptr::NonNull::cast::<u8>));
        let host_shadow = (mapped_ptr.0.is_none() && size <= max_host_shadow_bytes())
            .then(|| HostShadow::new(size, device.bda_write_gen_fast()));
        let device_address = if device.buffer_device_address_supported() {
            let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
            // SAFETY: `buffer` was created with `SHADER_DEVICE_ADDRESS` and bound to
            // memory allocated with `DEVICE_ADDRESS` on `device`.
            unsafe { device.device().get_buffer_device_address(&info) }
        } else {
            0
        };
        Ok(Self {
            buffer,
            allocation: Some(allocation),
            mapped_ptr,
            imported_memory: None,
            size,
            device_address,
            whole_used_submission: 0,
            real_gpu_written_submission: 0,
            real_gpu_written_ranges: TrackedRanges::new(),
            gpu_update_submission: 0,
            gpu_update_whole_submission: 0,
            gpu_update_ranges: TrackedRanges::new(),
            cur_gpu_update_sub: 0,
            gpu_update_ranges_cur: Vec::new(),
            write_gen: 1,
            is_quad_index_source: false,
            pending_overflow: false,
            pending_bytes: 0,
            pending_gpu_updates: Vec::new(),
            used_ranges: TrackedRanges::new(),
            cur_used_sub: 0,
            used_ranges_cur: Vec::new(),
            prologue_update_sub: 0,
            prologue_update_ranges_cur: Vec::new(),
            mirror_epoch: 0,
            active_mirrors: Vec::new(),
            composite_cache: Vec::new(),
            composited_ranges: Vec::new(),
            sub_uploaded_sub: 0,
            sub_uploaded_raw_gen: 0,
            sub_uploaded_slices: Vec::new(),
            readback_snapshots: Vec::new(),
            unwritten_since_lookup: false,
            storage_reach: StorageReach::default(),
            storage_write_reach: StorageReach::default(),
            main_update_sub: 0,
            last_cpu_write_sub: device.current_submission_id_fast(),
            has_cpu_write: false,
            shadow_pages_raw_gen: 0,
            canonical_gpu_update_sub: 0,
            shadow_pages: HashMap::default(),
            is_host_cached,
            is_host_coherent,
            sparse_backings: None,
            sparse_alias_ranges: Vec::new(),
            bda_exposed: false,
            is_gpu_target: false,
            used_as_texel_buffer: AtomicBool::new(false),
            used_as_readonly_ssbo: AtomicBool::new(false),
            host_shadow,
            vram_bytes,
        })
    }

    /// Creates a zero-copy buffer wrapping an aligned, OS-committed host memory
    /// slice via `VK_EXT_external_memory_host` (primarily for GPU BDA access).
    fn from_host_memory(
        device: &VulkanDevice,
        host_ptr: usize,
        size: usize,
    ) -> Result<Self, VulkanError> {
        let mut usage = vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        if device.buffer_device_address_supported() {
            usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        }
        let (buffer, memory) = device.create_external_host_buffer(host_ptr, size, usage)?;
        let device_address = if device.buffer_device_address_supported() {
            let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
            // SAFETY: `buffer` was created with `SHADER_DEVICE_ADDRESS` and bound to
            // memory allocated with `DEVICE_ADDRESS` on `device`.
            unsafe { device.device().get_buffer_device_address(&info) }
        } else {
            0
        };
        Ok(Self {
            buffer,
            allocation: None,
            mapped_ptr: MappedPtr(None),
            imported_memory: Some(memory),
            size,
            device_address,
            whole_used_submission: 0,
            real_gpu_written_submission: 0,
            real_gpu_written_ranges: TrackedRanges::new(),
            gpu_update_submission: 0,
            gpu_update_whole_submission: 0,
            gpu_update_ranges: TrackedRanges::new(),
            cur_gpu_update_sub: 0,
            gpu_update_ranges_cur: Vec::new(),
            write_gen: 1,
            is_quad_index_source: false,
            pending_overflow: false,
            pending_bytes: 0,
            pending_gpu_updates: Vec::new(),
            used_ranges: TrackedRanges::new(),
            cur_used_sub: 0,
            used_ranges_cur: Vec::new(),
            prologue_update_sub: 0,
            prologue_update_ranges_cur: Vec::new(),
            mirror_epoch: 0,
            active_mirrors: Vec::new(),
            composite_cache: Vec::new(),
            composited_ranges: Vec::new(),
            sub_uploaded_sub: 0,
            sub_uploaded_raw_gen: 0,
            sub_uploaded_slices: Vec::new(),
            readback_snapshots: Vec::new(),
            unwritten_since_lookup: false,
            storage_reach: StorageReach::default(),
            storage_write_reach: StorageReach::default(),
            main_update_sub: 0,
            last_cpu_write_sub: device.current_submission_id_fast(),
            has_cpu_write: false,
            shadow_pages_raw_gen: 0,
            canonical_gpu_update_sub: 0,
            shadow_pages: HashMap::default(),
            is_host_cached: true,
            is_host_coherent: true,
            sparse_backings: None,
            sparse_alias_ranges: Vec::new(),
            bda_exposed: false,
            is_gpu_target: false,
            used_as_texel_buffer: AtomicBool::new(false),
            used_as_readonly_ssbo: AtomicBool::new(false),
            host_shadow: None,
            vram_bytes: 0,
        })
    }

    /// Creates a zero-copy virtual sparse buffer aliasing existing physical
    /// `VulkanBuffer` memory ranges via `vkQueueBindSparse`.
    fn new_sparse(
        device: &VulkanDevice,
        total_size: usize,
        binds: &[vk::SparseMemoryBind],
        backings: Arc<[(usize, BufferHandle, usize, usize)]>,
    ) -> Result<Self, VulkanError> {
        let mut usage = vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
            | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        if device.transform_feedback_supported() {
            usage |= vk::BufferUsageFlags::TRANSFORM_FEEDBACK_BUFFER_EXT;
        }
        if device.buffer_device_address_supported() {
            usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        }
        let buffer = device.create_sparse_buffer(total_size, usage, binds)?;
        let device_address = if device.buffer_device_address_supported() {
            let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
            // SAFETY: `buffer` was created with `SHADER_DEVICE_ADDRESS` on `device`.
            unsafe { device.device().get_buffer_device_address(&info) }
        } else {
            0
        };
        Ok(Self {
            buffer,
            allocation: None,
            mapped_ptr: MappedPtr(None),
            imported_memory: None,
            size: total_size,
            device_address,
            whole_used_submission: 0,
            real_gpu_written_submission: 0,
            real_gpu_written_ranges: TrackedRanges::new(),
            gpu_update_submission: 0,
            gpu_update_whole_submission: 0,
            gpu_update_ranges: TrackedRanges::new(),
            cur_gpu_update_sub: 0,
            gpu_update_ranges_cur: Vec::new(),
            write_gen: 1,
            is_quad_index_source: false,
            pending_overflow: false,
            pending_bytes: 0,
            pending_gpu_updates: Vec::new(),
            used_ranges: TrackedRanges::new(),
            cur_used_sub: 0,
            used_ranges_cur: Vec::new(),
            prologue_update_sub: 0,
            prologue_update_ranges_cur: Vec::new(),
            mirror_epoch: 0,
            active_mirrors: Vec::new(),
            composite_cache: Vec::new(),
            composited_ranges: Vec::new(),
            sub_uploaded_sub: 0,
            sub_uploaded_raw_gen: 0,
            sub_uploaded_slices: Vec::new(),
            readback_snapshots: Vec::new(),
            unwritten_since_lookup: false,
            storage_reach: StorageReach::default(),
            storage_write_reach: StorageReach::default(),
            main_update_sub: 0,
            last_cpu_write_sub: device.current_submission_id_fast(),
            has_cpu_write: false,
            shadow_pages_raw_gen: 0,
            canonical_gpu_update_sub: 0,
            shadow_pages: HashMap::default(),
            is_host_cached: device.host_buffers_are_cached(),
            is_host_coherent: false,
            sparse_backings: Some(backings),
            sparse_alias_ranges: Vec::new(),
            bda_exposed: false,
            is_gpu_target: false,
            used_as_texel_buffer: AtomicBool::new(false),
            used_as_readonly_ssbo: AtomicBool::new(false),
            host_shadow: None,
            vram_bytes: 0,
        })
    }

    /// Lock-free marker noting that this buffer has been bound as a texel buffer.
    #[inline]
    pub(crate) fn mark_used_as_texel_buffer(&self) {
        if !self.used_as_texel_buffer.load(AtomicOrdering::Relaxed) {
            self.used_as_texel_buffer
                .store(true, AtomicOrdering::Release);
        }
    }

    /// Whether this buffer has been bound as a texel buffer.
    #[inline]
    #[must_use]
    pub(crate) fn is_used_as_texel_buffer(&self) -> bool {
        self.used_as_texel_buffer.load(AtomicOrdering::Acquire)
    }

    /// Lock-free marker noting that this buffer has been bound as a read-only `SSBO`.
    #[inline]
    pub(crate) fn mark_used_as_readonly_ssbo(&self) {
        if !self.used_as_readonly_ssbo.load(AtomicOrdering::Relaxed) {
            self.used_as_readonly_ssbo
                .store(true, AtomicOrdering::Release);
        }
    }

    /// Whether this buffer has been bound as a read-only `SSBO`.
    #[inline]
    #[must_use]
    pub(crate) fn is_used_as_readonly_ssbo(&self) -> bool {
        self.used_as_readonly_ssbo.load(AtomicOrdering::Acquire)
    }

    /// True when this buffer is a sparse virtual buffer (`vkQueueBindSparse`)
    /// without a single contiguous mapped host allocation.
    #[inline]
    const fn is_sparse(&self) -> bool {
        self.allocation.is_none() && self.imported_memory.is_none()
    }

    /// True when this buffer lives in VRAM the CPU cannot map.
    #[inline]
    const fn is_unmapped_vram(&self) -> bool {
        self.allocation.is_some() && self.mapped_ptr.0.is_none()
    }

    /// Whether any live sparse virtual buffer aliases any range of this buffer.
    #[inline]
    fn has_any_sparse_alias(&self) -> bool {
        !self.sparse_alias_ranges.is_empty()
    }

    /// Whether any live sparse virtual buffer aliases bytes overlapping
    /// `[offset, offset + len)` (`len == 0` checks the rest of the buffer).
    #[inline]
    fn has_sparse_alias_overlap(&self, offset: usize, len: usize) -> bool {
        if self.sparse_alias_ranges.is_empty() {
            return false;
        }
        let end = if len == 0 {
            self.size
        } else {
            offset.saturating_add(len).min(self.size)
        };
        if offset >= end {
            return false;
        }
        self.sparse_alias_ranges.iter().any(|&(_, a_off, a_len)| {
            let a_end = a_off.saturating_add(a_len);
            offset < a_end && a_off < end
        })
    }

    /// Remove all sparse-alias range entries owned by `sparse_handle`.
    #[inline]
    fn remove_sparse_aliases(&mut self, sparse_handle: BufferHandle) {
        if !self.sparse_alias_ranges.is_empty() {
            self.sparse_alias_ranges
                .retain(|&(h, _, _)| h != sparse_handle);
        }
    }

    /// The host shadow, with writes that leave no trace in the range tracking
    /// (through raw device addresses or a sparse alias) accounted for.
    fn current_shadow(&mut self, bda_write_gen: u64) -> Option<&mut HostShadow> {
        let exposed = self.bda_exposed;
        let aliases = &self.sparse_alias_ranges;
        let shadow = self.host_shadow.as_mut()?;
        if exposed && shadow.bda_write_gen != bda_write_gen {
            shadow.mark_all_stale();
            shadow.bda_write_gen = bda_write_gen;
        }
        for &(_, a_off, a_len) in aliases {
            shadow.mark_stale(a_off, a_len);
        }
        Some(shadow)
    }

    /// Bytes `[offset, offset + len)` of a VRAM buffer, if the CPU knows them.
    fn shadowed(&mut self, bda_write_gen: u64, offset: usize, len: usize) -> Option<&[u8]> {
        if self.has_sparse_alias_overlap(offset, len) {
            return None;
        }
        self.current_shadow(bda_write_gen)?.get(offset, len)
    }

    /// Like [`Self::shadowed`], clamping to the end of the buffer.
    fn read_shadow(&mut self, bda_write_gen: u64, offset: usize, size: usize) -> Option<Vec<u8>> {
        let len = offset
            .saturating_add(size)
            .min(self.size)
            .checked_sub(offset)?;
        self.shadowed(bda_write_gen, offset, len)
            .map(<[u8]>::to_vec)
    }

    /// Record a CPU write in the host shadow, returning whether bytes last written
    /// by the GPU became known again. Bindings resolved earlier must then be
    /// resolved anew, so that shaders writing them mark them stale again.
    fn write_shadow(&mut self, bda_write_gen: u64, offset: usize, data: &[u8]) -> bool {
        if self.size > max_host_shadow_bytes() || self.has_any_sparse_alias() {
            return false;
        }
        self.current_shadow(bda_write_gen)
            .is_some_and(|shadow| shadow.write(offset, data))
    }

    /// Note that the GPU may have written `[offset, offset + len)`.
    fn mark_shadow_stale(&mut self, offset: usize, len: usize) {
        if let Some(shadow) = self.host_shadow.as_mut() {
            shadow.mark_stale(offset, len);
        }
    }

    /// The underlying Vulkan buffer handle.
    #[must_use]
    pub const fn handle(&self) -> vk::Buffer {
        self.buffer
    }

    /// Buffer size in bytes.
    #[must_use]
    pub const fn size(&self) -> usize {
        self.size
    }

    /// Whether this buffer currently has live mid-pass staging mirrors for `cur_epoch`.
    fn has_active_mirrors(&mut self, cur_epoch: u64) -> bool {
        if self.active_mirrors.is_empty() {
            return false;
        }
        if self.mirror_epoch != cur_epoch {
            self.active_mirrors.clear();
            self.composite_cache.clear();
            self.composited_ranges.clear();
            // Prior epoch's deferred mirror copies were drained into the canonical `VkBuffer`.
            self.canonical_gpu_update_sub = self
                .canonical_gpu_update_sub
                .max(self.gpu_update_submission);
            self.main_update_sub = self.main_update_sub.max(self.gpu_update_submission);
            return false;
        }
        true
    }

    /// First active mirror segment overlapping `[offset, offset + len)`.
    fn first_overlapping_mirror(&self, offset: usize, len: usize) -> Option<MirrorSlice> {
        first_overlapping_segment(&self.active_mirrors, offset, len)
    }

    /// Whether any active mid-pass staging mirror overlaps `[offset, offset + len)`.
    fn has_overlapping_mirror(&mut self, cur_epoch: u64, offset: usize, len: usize) -> bool {
        self.has_active_mirrors(cur_epoch) && self.first_overlapping_mirror(offset, len).is_some()
    }

    /// Record a mid-pass staging mirror `(offset, len) -> (stg_buf, stg_off)`
    /// for `cur_epoch`, superseding the overlapped bytes of any earlier mirror.
    fn record_mirror(
        &mut self,
        cur_epoch: u64,
        offset: usize,
        len: usize,
        stg_buf: vk::Buffer,
        stg_off: u64,
    ) {
        if self.mirror_epoch != cur_epoch {
            if !self.active_mirrors.is_empty() {
                self.canonical_gpu_update_sub = self
                    .canonical_gpu_update_sub
                    .max(self.gpu_update_submission);
                self.main_update_sub = self.main_update_sub.max(self.gpu_update_submission);
                self.active_mirrors.clear();
            }
            self.composite_cache.clear();
            self.composited_ranges.clear();
            self.mirror_epoch = cur_epoch;
        }
        let new_end = offset.saturating_add(len);
        self.composite_cache.retain(|&(c_off, c_len, _, _, _)| {
            !(offset < c_off.saturating_add(c_len) && new_end > c_off)
        });
        insert_mirror_segment(
            &mut self.active_mirrors,
            MirrorSlice {
                offset,
                len,
                stg_buf,
                stg_off,
            },
        );
    }

    /// Forget `sub_uploaded_slices` of a submission other than `sub_id`, and those that a
    /// write through a raw device address or another buffer may have changed.
    fn sync_sub_uploads(&mut self, sub_id: u64, raw_gen: u64) {
        if self.sub_uploaded_sub != sub_id
            || (self.bda_exposed && self.sub_uploaded_raw_gen != raw_gen)
            || self.is_sparse()
        {
            self.sub_uploaded_slices.clear();
        } else if !self.sparse_alias_ranges.is_empty() && !self.sub_uploaded_slices.is_empty() {
            let aliases = &self.sparse_alias_ranges;
            self.sub_uploaded_slices.retain(|s| {
                let s_end = s.offset.saturating_add(s.len);
                !aliases.iter().any(|&(_, a_off, a_len)| {
                    let a_end = a_off.saturating_add(a_len);
                    s.offset < a_end && a_off < s_end
                })
            });
        }
        self.sub_uploaded_sub = sub_id;
        self.sub_uploaded_raw_gen = raw_gen;
    }

    /// Remember that submission `sub_id` copies `upload` into this buffer, from staging
    /// memory that is kept until it retires. `raw_gen` is the `RawWrites::write_gen` from
    /// before the copy was recorded.
    fn retain_sub_upload(&mut self, sub_id: u64, raw_gen: u64, mut upload: MirrorSlice) {
        self.sync_sub_uploads(sub_id, raw_gen);
        if upload.len == 0
            || self.is_sparse()
            || self.has_sparse_alias_overlap(upload.offset, upload.len)
        {
            return;
        }
        let slices = &mut self.sub_uploaded_slices;
        let before = slices.partition_point(|m| m.offset < upload.offset);
        if let Some(prev) = before.checked_sub(1).and_then(|i| slices.get(i).copied()) {
            if prev.offset + prev.len == upload.offset
                && prev.stg_buf == upload.stg_buf
                && prev.stg_off + prev.len as u64 == upload.stg_off
            {
                upload = MirrorSlice {
                    len: prev.len + upload.len,
                    ..prev
                };
            }
        }
        insert_mirror_segment(slices, upload);
        while slices.len() > MAX_SUB_UPLOADS {
            // Buffers with this many uploads are mostly rings written in ascending order,
            // so the next slice up is the oldest one.
            let next = slices.partition_point(|m| m.offset <= upload.offset);
            slices.remove(if next < slices.len() { next } else { 0 });
        }
    }

    /// Remember that submission `sub_id` copies `[offset, offset + len)` to the readback
    /// ring. `raw_gen` is the `VulkanDevice::bda_write_gen_fast` of when it was recorded.
    fn note_readback_snapshot(&mut self, sub_id: u64, raw_gen: u64, offset: usize, len: usize) {
        if self
            .readback_snapshot_sub(raw_gen, offset, len)
            .is_some_and(|sub| sub <= sub_id)
        {
            // Still the same bytes, which the older snapshot may provide sooner.
            return;
        }
        self.readback_snapshots
            .retain(|old| old.offset < offset || old.offset + old.len > offset + len);
        self.readback_snapshots.push(ReadbackSnapshot {
            offset,
            len,
            sub_id,
            raw_gen,
        });
        self.trim_readback_snapshots();
    }

    /// Note that `[offset, offset + len)` may differ from earlier readback snapshots.
    #[inline]
    fn drop_readback_snapshots(&mut self, offset: usize, len: usize) {
        self.unwritten_since_lookup = false;
        if self.readback_snapshots.is_empty() {
            return;
        }
        let end = offset.saturating_add(len);
        if !self
            .readback_snapshots
            .iter()
            .any(|old| old.offset < end && offset < old.offset + old.len)
        {
            return;
        }
        // What is left of a snapshot before and after the range is still up to date.
        let old_snapshots = std::mem::take(&mut self.readback_snapshots);
        self.readback_snapshots
            .extend(old_snapshots.iter().flat_map(|&old| {
                let old_end = old.offset + old.len;
                [
                    (old.offset, old_end.min(offset)),
                    (old.offset.max(end), old_end),
                ]
                .into_iter()
                .filter(|(start, stop)| start < stop)
                .map(move |(start, stop)| ReadbackSnapshot {
                    offset: start,
                    len: stop - start,
                    ..old
                })
            }));
        self.trim_readback_snapshots();
    }

    /// Forget the oldest readback snapshots beyond [`READBACK_MAX_RETIRED_SLICES`].
    fn trim_readback_snapshots(&mut self) {
        let excess = self
            .readback_snapshots
            .len()
            .saturating_sub(READBACK_MAX_RETIRED_SLICES);
        self.readback_snapshots.drain(..excess);
    }

    /// Submission from which on snapshots of `[offset, offset + len)` are up to date, or
    /// `None` if there is none. `raw_gen` is the current
    /// `VulkanDevice::bda_write_gen_fast`.
    ///
    /// Comparing the last write with a snapshot by submission would not do: both may be
    /// part of the same one, and writes are forgotten once they retired.
    fn readback_snapshot_sub(&self, raw_gen: u64, offset: usize, len: usize) -> Option<u64> {
        if self.is_sparse() || self.has_sparse_alias_overlap(offset, len) {
            return None;
        }
        let end = offset.checked_add(len)?;
        self.readback_snapshots
            .iter()
            .find(|snapshot| {
                snapshot.offset <= offset
                    && end <= snapshot.offset + snapshot.len
                    && (!self.bda_exposed || snapshot.raw_gen == raw_gen)
            })
            .map(|snapshot| snapshot.sub_id)
    }

    /// Note that `[offset, offset + len)` changes by other means than an upload that
    /// [`Self::retain_sub_upload`] remembers.
    fn drop_sub_uploads(&mut self, offset: usize, len: usize) {
        if !self.sub_uploaded_slices.is_empty() && len > 0 {
            let end = offset.saturating_add(len);
            replace_mirror_segments(&mut self.sub_uploaded_slices, offset, end, None);
        }
    }

    /// Look up whether `[offset, offset + len)` is cleanly canonical, fully
    /// covered by the newest overlapping mid-pass mirror, or partially overlapped.
    fn lookup_mirror(&mut self, cur_epoch: u64, offset: usize, len: usize) -> MirrorLookup {
        if !self.has_active_mirrors(cur_epoch) {
            return MirrorLookup::Canonical;
        }
        let end = offset.saturating_add(len);
        match self.first_overlapping_mirror(offset, len) {
            None => MirrorLookup::Canonical,
            Some(m) if m.offset <= offset && m.offset + m.len >= end => {
                MirrorLookup::Mirrored(m.stg_buf, m.stg_off + (offset - m.offset) as u64)
            }
            Some(_) => MirrorLookup::NeedsFlush,
        }
    }

    /// Returns `true` when every byte in `[offset, offset + len)` can be read
    /// accurately on the CPU from either `shadow_pages` or clean canonical
    /// mapped memory (no unretired real GPU writes, and every page lacking a
    /// shadow entry has no unretired GPU upload or active mid-pass mirror).
    fn can_read_host_shadow(
        &mut self,
        retired: u64,
        cur_epoch: u64,
        offset: usize,
        len: usize,
    ) -> bool {
        if len == 0 || offset.saturating_add(len) > self.size {
            return false;
        }
        if self.real_gpu_written_sub_for_range(retired, offset, len) != 0
            || self.storage_write_sub_for_range(retired, offset, len) != 0
        {
            return false;
        }
        let end = offset + len;
        let first_page = offset / SHADOW_PAGE_SIZE;
        let last_page = (end - 1) / SHADOW_PAGE_SIZE;
        for page in first_page..=last_page {
            if !self.shadow_pages.contains_key(&page) {
                let p_start = (page * SHADOW_PAGE_SIZE).max(offset);
                let p_end = ((page + 1) * SHADOW_PAGE_SIZE).min(end);
                let p_len = p_end - p_start;
                if self.gpu_update_sub_for_range(retired, p_start, p_len) != 0
                    || self.has_overlapping_mirror(cur_epoch, p_start, p_len)
                {
                    return false;
                }
            }
        }
        true
    }

    /// Copy `[offset, offset + len)` into `dst_ptr` by reading each 4 KiB page
    /// from `shadow_pages` (when present) or canonical mapped `base_ptr`.
    /// Caller must have verified [`Self::can_read_host_shadow`] and ensured
    /// `dst_ptr` does not alias `self`'s mapped memory or `shadow_pages`.
    unsafe fn copy_host_shadow_into(
        &self,
        base_ptr: *const u8,
        offset: usize,
        dst_ptr: *mut u8,
        len: usize,
    ) {
        let end = offset + len;
        let first_page = offset / SHADOW_PAGE_SIZE;
        let last_page = (end - 1) / SHADOW_PAGE_SIZE;
        for page in first_page..=last_page {
            let page_base = page * SHADOW_PAGE_SIZE;
            let ov_start = offset.max(page_base);
            let ov_end = end.min(page_base + SHADOW_PAGE_SIZE);
            let ov_len = ov_end - ov_start;
            let dst_off = ov_start - offset;
            if let Some(shadow) = self.shadow_pages.get(&page) {
                let src_off = ov_start - page_base;
                // SAFETY: caller guarantees `dst_ptr` covers `len` non-overlapping bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        shadow.as_ptr().add(src_off),
                        dst_ptr.add(dst_off),
                        ov_len,
                    );
                }
            } else {
                // SAFETY: caller guarantees canonical mapped allocation covers `[ov_start..ov_end]`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        base_ptr.add(ov_start),
                        dst_ptr.add(dst_off),
                        ov_len,
                    );
                }
            }
        }
    }

    /// Forget `shadow_pages` that a write through a raw device address may have changed.
    fn sync_shadow_pages(&mut self, raw: RawWrites) {
        if self.shadow_pages_raw_gen != raw.write_gen {
            self.shadow_pages_raw_gen = raw.write_gen;
            if self.bda_exposed {
                self.shadow_pages.clear();
            }
        }
    }

    /// Note that storage bindings of submission `sub_id` start at `offset`, and whether
    /// shaders may write through them.
    fn note_storage_reach(&mut self, sub_id: u64, retired: u64, offset: usize, written: bool) {
        // Only the submission being recorded matters here, so forget all before it.
        self.storage_reach
            .note(sub_id, sub_id.saturating_sub(1), offset);
        if !written {
            return;
        }
        self.is_gpu_target = true;
        self.storage_write_reach.note(sub_id, retired, offset);
        self.mark_shadow_stale(offset, usize::MAX);
        self.drop_sub_uploads(offset, usize::MAX);
        self.drop_readback_snapshots(offset, usize::MAX);
        if !self.shadow_pages.is_empty() {
            self.shadow_pages
                .retain(|&page, _| (page + 1) * SHADOW_PAGE_SIZE <= offset);
        }
    }

    /// Highest unretired submission (`> retired`) that may write any byte of
    /// `[offset, offset + len)` through a storage binding, or `0`.
    #[inline]
    fn storage_write_sub_for_range(&self, retired: u64, offset: usize, len: usize) -> u64 {
        let end = offset.saturating_add(len).min(self.size);
        if offset >= end {
            return 0;
        }
        self.storage_write_reach.sub_covering(retired, end)
    }

    /// Whether any unretired submission (`> retired`) may access any byte of
    /// `[offset, offset + len)` through a storage binding (read or write).
    #[inline]
    fn has_storage_reach_overlap(&self, retired: u64, offset: usize, len: usize) -> bool {
        let end = offset.saturating_add(len).min(self.size);
        offset < end
            && (self.storage_reach.sub_covering(retired, end) != 0
                || self.storage_write_reach.sub_covering(retired, end) != 0)
    }

    /// Whether no submission after `retired` writes any of `[offset, offset + len)`, so
    /// that a mapped buffer holds their newest value.
    fn is_settled(&mut self, retired: u64, raw: RawWrites, offset: usize, len: usize) -> bool {
        self.real_gpu_written_sub_for_range(retired, offset, len) == 0
            && self.gpu_update_sub_for_range(retired, offset, len) == 0
            && (!self.bda_exposed || raw.last_sub <= retired)
            && !self
                .storage_write_reach
                .covers(retired.saturating_add(1), offset.saturating_add(len))
    }

    /// Whether the main command buffer of submission `sub_id` leaves
    /// `[offset, offset + len)` alone so far, so that a copy in its prologue reads their
    /// newest value.
    fn is_untouched_since_prologue(
        &mut self,
        sub_id: u64,
        retired: u64,
        raw: RawWrites,
        offset: usize,
        len: usize,
    ) -> bool {
        self.is_unwritten_by_gpu_since_prologue(sub_id, retired, raw, offset, len)
            && (self.main_update_sub < sub_id
                || self.gpu_update_sub_for_range(retired, offset, len) < sub_id)
    }

    /// [`Self::is_untouched_since_prologue`], except that there may be CPU-sourced copies.
    fn is_unwritten_by_gpu_since_prologue(
        &mut self,
        sub_id: u64,
        retired: u64,
        raw: RawWrites,
        offset: usize,
        len: usize,
    ) -> bool {
        if self.is_sparse() || self.has_sparse_alias_overlap(offset, len) {
            return false;
        }
        if self.bda_exposed && raw.last_sub >= sub_id {
            return false;
        }
        !self.is_gpu_written_in(sub_id, retired, offset, len)
    }

    /// Whether submission `sub_id` or a later one may write any of
    /// `[offset, offset + len)` through a binding or a copy.
    fn is_gpu_written_in(&mut self, sub_id: u64, retired: u64, offset: usize, len: usize) -> bool {
        self.real_gpu_written_sub_for_range(retired, offset, len) >= sub_id
            || self
                .storage_write_reach
                .covers(sub_id, offset.saturating_add(len))
    }

    /// Append the sources of `[start, end)`, which no active mirror overlaps, to `plan`,
    /// with `sub_uploaded_slices` in sync with `sub_id` and `raw`.
    /// Returns `None` if only the main command buffer produces some of the bytes.
    #[allow(clippy::too_many_arguments)]
    fn plan_composite_gap(
        &mut self,
        sub_id: u64,
        retired: u64,
        raw: RawWrites,
        start: usize,
        end: usize,
        mapped_bytes: &mut usize,
        plan: &mut CompositePlan,
    ) -> Option<()> {
        let unmapped = self.is_unmapped_vram();
        let mut pos = start;
        while pos < end {
            let page = pos / SHADOW_PAGE_SIZE;
            let mut stop = ((page + 1) * SHADOW_PAGE_SIZE).min(end);
            if let Some(m) = first_overlapping_segment(&self.sub_uploaded_slices, pos, end - pos) {
                if m.offset <= pos {
                    stop = (m.offset + m.len).min(end);
                    let src = m.stg_off + (pos - m.offset) as u64;
                    push_composite_part(plan, pos, stop, CompositeSource::Mirror(m.stg_buf, src));
                    pos = stop;
                    continue;
                }
                stop = stop.min(m.offset);
            }
            let len = stop - pos;
            let source = if unmapped && self.shadowed(raw.write_gen, pos, len).is_some()
                || !unmapped && self.shadow_pages.contains_key(&page)
            {
                CompositeSource::Shadow
            } else if !unmapped
                && (self.is_host_cached
                    || mapped_bytes.saturating_add(len) <= MAX_UNCACHED_COMPOSITE_BYTES)
                && self.is_settled(retired, raw, pos, len)
            {
                *mapped_bytes = mapped_bytes.saturating_add(len);
                CompositeSource::Mapped
            } else if self.is_untouched_since_prologue(sub_id, retired, raw, pos, len) {
                CompositeSource::Prologue
            } else {
                return None;
            };
            push_composite_part(plan, pos, stop, source);
            pos = stop;
        }
        Some(())
    }

    /// Composite `[offset, offset + len)` into a read-only staging slice without ending
    /// the active render pass, or return `None` if some of the newest bytes only exist
    /// in the middle of the command buffer of submission `sub_id`.
    ///
    /// Mirrored bytes come from their mirrors. The bytes between them come from what
    /// earlier uploads of this submission left in staging memory, from a CPU copy, from
    /// the mapped buffer once no unretired submission writes them, or else from a GPU
    /// copy ahead of the command buffer, provided nothing in it wrote them.
    #[allow(clippy::too_many_arguments)]
    fn try_composite_mirror(
        &mut self,
        device: &VulkanDevice,
        cur_epoch: u64,
        sub_id: u64,
        retired: u64,
        raw: RawWrites,
        offset: usize,
        len: usize,
    ) -> Option<(vk::Buffer, u64)> {
        let end = offset.checked_add(len)?;
        if len == 0 || len > MAX_COMPOSITE_BYTES || end > self.size {
            return None;
        }
        // Fast-hit cached read-only composite for identical `(offset, len, write_gen)`
        // within the same render pass (zero staging alloc / zero memcpy).
        if self.mirror_epoch == cur_epoch {
            for &(c_off, c_len, c_gen, stg_buf, stg_off) in self.composite_cache.iter().rev() {
                if c_off == offset && c_len == len && c_gen == self.write_gen {
                    return Some((stg_buf, stg_off));
                }
            }
        }
        self.sync_shadow_pages(raw);
        self.sync_sub_uploads(sub_id, raw.write_gen);
        let mut plan = CompositePlan::new();
        if self.is_unmapped_vram() && self.shadowed(raw.write_gen, offset, len).is_some() {
            // The shadow already includes every queued CPU write, and bytes the GPU
            // may have written are stale in it.
            plan.push((offset, end, CompositeSource::Shadow));
        }
        let mut pos = if plan.is_empty() { offset } else { end };
        let mut mapped_bytes = 0usize;
        while pos < end {
            let mirror = self.first_overlapping_mirror(pos, end - pos);
            let stop = match mirror {
                Some(m) if m.offset <= pos => {
                    let stop = (m.offset + m.len).min(end);
                    let src = m.stg_off + (pos - m.offset) as u64;
                    let source = CompositeSource::Mirror(m.stg_buf, src);
                    push_composite_part(&mut plan, pos, stop, source);
                    stop
                }
                next => {
                    let stop = next.map_or(end, |m| m.offset);
                    self.plan_composite_gap(
                        sub_id,
                        retired,
                        raw,
                        pos,
                        stop,
                        &mut mapped_bytes,
                        &mut plan,
                    )?;
                    stop
                }
            };
            pos = stop;
        }
        if !is_composite_affordable(self.is_host_cached, plan.as_slice()) {
            return None;
        }

        let mut rec = device.recorder();
        if rec.current_submission_id() != sub_id {
            // Another thread submitted it, so its staging memory may be in use again.
            return None;
        }
        let (stg_buf, stg_off, dst_ptr) = rec.try_alloc_staging_readonly(device, len)?;
        let staging_is_cached = device.host_buffers_are_cached();
        let mut uses_prologue = false;
        for &(start, stop, source) in plan.as_slice() {
            let dst_off = start - offset;
            let part_len = stop - start;
            // SAFETY: `dst_off + part_len <= len`, which the new staging slice covers.
            let dst = unsafe { dst_ptr.add(dst_off) };
            let gpu_src = match source {
                CompositeSource::Mirror(buf, off) => {
                    // Reading uncached memory back is slower than copying on the GPU.
                    if let Some(src) = rec
                        .staging_ptr(buf, off, part_len)
                        .filter(|_| staging_is_cached)
                    {
                        // SAFETY: `src` covers `part_len` staging bytes written earlier,
                        // which the new slice does not overlap.
                        unsafe { std::ptr::copy_nonoverlapping(src, dst, part_len) };
                        continue;
                    }
                    (buf, off)
                }
                CompositeSource::Prologue => {
                    uses_prologue = true;
                    (self.buffer, start as u64)
                }
                CompositeSource::Shadow | CompositeSource::Mapped => {
                    if source == CompositeSource::Mapped {
                        if let Some(alloc) = self.allocation.as_ref() {
                            device.invalidate_allocation(alloc, start as u64, part_len as u64);
                        }
                    }
                    // SAFETY: the plan found all of `[start, stop)` readable on the CPU,
                    // and staging memory aliases neither the buffer nor its shadows.
                    unsafe { self.copy_known_bytes(start, dst, part_len) };
                    continue;
                }
            };
            rec.queue_prologue_copy(gpu_src, (stg_buf, stg_off + dst_off as u64), part_len);
        }
        drop(rec);
        if diag_rpe_bcp_enabled() {
            let count = if uses_prologue {
                &COMPOSITE_GPU
            } else {
                &COMPOSITE_CPU
            };
            count.fetch_add(1, AtomicOrdering::Relaxed);
        }
        self.remember_composite(cur_epoch, offset, len, stg_buf, stg_off);
        Some((stg_buf, stg_off))
    }

    /// Copy `[offset, offset + len)` to `dst` from a CPU copy or the mapped buffer.
    ///
    /// # Safety
    ///
    /// Every byte must have a CPU copy or be settled in mapped memory, and `dst` must
    /// cover `len` bytes that alias neither.
    unsafe fn copy_known_bytes(&self, offset: usize, dst: *mut u8, len: usize) {
        if self.is_unmapped_vram() {
            if let Some(bytes) = self.host_shadow.as_ref().and_then(|s| s.get(offset, len)) {
                // SAFETY: caller guarantees `dst` covers `len` non-overlapping bytes.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, len) };
            }
            return;
        }
        let base = self
            .allocation
            .as_ref()
            .and_then(Allocation::mapped_ptr)
            .map_or(std::ptr::null(), |p| p.as_ptr().cast::<u8>().cast_const());
        // SAFETY: forwarded from the caller. Buffers without a host shadow are mapped.
        unsafe { self.copy_host_shadow_into(base, offset, dst, len) };
    }

    /// Note that the GPU writes `[offset, offset + len)` from now on, returning whether
    /// bindings may still refer to a composite holding the bytes from before.
    fn drop_overwritten_composites(&mut self, cur_epoch: u64, offset: usize, len: usize) -> bool {
        if self.mirror_epoch != cur_epoch {
            return false;
        }
        let end = offset.saturating_add(len);
        let stale = self
            .composited_ranges
            .iter()
            .any(|&(rs, re)| rs < end && offset < re);
        if stale {
            self.composited_ranges.clear();
            self.composite_cache.clear();
        }
        stale
    }

    /// Cache a read-only composite for identical bindings later in `cur_epoch`.
    ///
    /// Stored in the separate read-only `composite_cache` (NEVER in `active_mirrors`,
    /// which tracks only genuine mid-pass writes so neighboring ring-buffer offsets
    /// never falsely collide with a large read-only composite).
    fn remember_composite(
        &mut self,
        cur_epoch: u64,
        offset: usize,
        len: usize,
        stg_buf: vk::Buffer,
        stg_off: u64,
    ) {
        if self.mirror_epoch == cur_epoch {
            if self.composite_cache.len() >= MAX_CACHED_COMPOSITES {
                self.composite_cache.remove(0);
            }
            self.composite_cache
                .push((offset, len, self.write_gen, stg_buf, stg_off));
            Self::insert_sorted_range(&mut self.composited_ranges, offset, offset + len);
        }
    }

    /// Update any already-tracked `shadow_pages` overlapping `[offset, offset + data.len())`
    /// after a direct mapped write, pruning the map once all prior GPU updates have retired.
    #[inline]
    fn update_existing_shadow_pages(&mut self, retired: u64, offset: usize, data: &[u8]) {
        if self.shadow_pages.is_empty() {
            return;
        }
        if self.canonical_gpu_update_sub <= retired
            && self.gpu_update_submission <= retired
            && self.active_mirrors.is_empty()
        {
            self.shadow_pages.clear();
            return;
        }
        let end = offset.saturating_add(data.len()).min(self.size);
        if offset >= end {
            return;
        }
        let first_page = offset / SHADOW_PAGE_SIZE;
        let last_page = (end - 1) / SHADOW_PAGE_SIZE;
        for page in first_page..=last_page {
            if let Some(shadow) = self.shadow_pages.get_mut(&page) {
                let page_base = page * SHADOW_PAGE_SIZE;
                let ov_start = offset.max(page_base);
                let ov_end = end.min(page_base + SHADOW_PAGE_SIZE);
                shadow[ov_start - page_base..ov_end - page_base]
                    .copy_from_slice(&data[ov_start - offset..ov_end - offset]);
            }
        }
    }

    /// Remove any tracked `shadow_pages` overlapping `[offset, offset + len)`
    /// (used for GPU uploads > `MAX_COMPOSITE_BYTES` that `try_composite_mirror` never
    /// composites, avoiding wasteful 4 KiB heap snapshots).
    #[inline]
    fn invalidate_shadow_pages_range(&mut self, offset: usize, len: usize) {
        if self.shadow_pages.is_empty() || len == 0 {
            return;
        }
        let end = offset.saturating_add(len).min(self.size);
        if offset >= end {
            return;
        }
        let first_page = offset / SHADOW_PAGE_SIZE;
        let last_page = (end - 1) / SHADOW_PAGE_SIZE;
        for page in first_page..=last_page {
            self.shadow_pages.remove(&page);
        }
    }

    /// Lazily snapshot and update sparse 4 KiB `shadow_pages` for an in-flight
    /// CPU-sourced GPU upload (mirror or staging copy) **before** `mark_gpu_update`.
    fn update_shadow_pages_for_gpu_write(
        &mut self,
        retired: u64,
        raw: RawWrites,
        offset: usize,
        data: &[u8],
    ) {
        self.sync_shadow_pages(raw);
        if !self.is_host_cached {
            // Never read back from uncached write-combined (WC) PCIe BAR memory
            // on discrete GPUs (~15 MB/s per 4 KiB page); drop any stale shadow
            // pages in the overwritten range so `try_composite_mirror` falls back
            // cleanly to mirror draining.
            self.invalidate_shadow_pages_range(offset, data.len());
            return;
        }
        let end = offset.saturating_add(data.len()).min(self.size);
        if offset >= end {
            return;
        }
        let Some(base_ptr) = self
            .allocation
            .as_ref()
            .and_then(crate::memory::Allocation::mapped_ptr)
            .map(|p| p.as_ptr().cast::<u8>())
        else {
            return;
        };
        let first_page = offset / SHADOW_PAGE_SIZE;
        let last_page = (end - 1) / SHADOW_PAGE_SIZE;
        for page in first_page..=last_page {
            let page_base = page * SHADOW_PAGE_SIZE;
            let ov_start = offset.max(page_base);
            let ov_end = end.min(page_base + SHADOW_PAGE_SIZE);
            if let Some(shadow) = self.shadow_pages.get_mut(&page) {
                shadow[ov_start - page_base..ov_end - page_base]
                    .copy_from_slice(&data[ov_start - offset..ov_end - offset]);
                continue;
            }
            if self.shadow_pages.len() >= max_shadow_pages() {
                continue;
            }
            let page_len = SHADOW_PAGE_SIZE.min(self.size - page_base);
            // Data for the whole page makes everything the GPU still writes to it obsolete.
            let covers_page = ov_end - ov_start == page_len;
            if covers_page || self.is_settled(retired, raw, page_base, page_len) {
                let mut boxed = Box::new([0u8; SHADOW_PAGE_SIZE]);
                if !covers_page {
                    // SAFETY: canonical mapped memory covers `[page_base..page_base + page_len]`
                    // and has no unretired GPU writes or updates.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            base_ptr.add(page_base),
                            boxed.as_mut_ptr(),
                            page_len,
                        );
                    }
                }
                boxed[ov_start - page_base..ov_end - page_base]
                    .copy_from_slice(&data[ov_start - offset..ov_end - offset]);
                self.shadow_pages.insert(page, boxed);
            }
        }
    }

    /// Keep `shadow_pages` current for a copy of `data` into the buffer itself, dropping
    /// them if it is too large to be part of a composite.
    fn update_shadow_pages_for_canonical_copy(
        &mut self,
        retired: u64,
        raw: RawWrites,
        offset: usize,
        data: &[u8],
    ) {
        if data.len() <= MAX_COMPOSITE_BYTES {
            self.update_shadow_pages_for_gpu_write(retired, raw, offset, data);
        } else {
            self.invalidate_shadow_pages_range(offset, data.len());
        }
    }

    /// Record that submission `sub_id` referenced the entire buffer on the GPU.
    fn mark_used_whole(&mut self, sub_id: u64) {
        if sub_id > self.whole_used_submission {
            self.whole_used_submission = sub_id;
        }
        if self.cur_used_sub <= self.whole_used_submission {
            self.used_ranges_cur.clear();
            self.cur_used_sub = 0;
        }
        self.used_ranges.prune_after(self.whole_used_submission);
    }

    /// Record that submission `sub_id` genuinely wrote to the entire buffer on
    /// the GPU (storage texel buffer, image->buffer, or range overflow).
    fn mark_real_gpu_written(&mut self, sub_id: u64) {
        self.is_gpu_target = true;
        self.shadow_pages.clear();
        self.mark_shadow_stale(0, usize::MAX);
        self.sub_uploaded_slices.clear();
        self.drop_readback_snapshots(0, usize::MAX);
        if sub_id > self.real_gpu_written_submission {
            self.real_gpu_written_submission = sub_id;
        }
        self.real_gpu_written_ranges
            .prune_after(self.real_gpu_written_submission);
        self.write_gen = self.write_gen.wrapping_add(1);
    }

    /// Record that submission `sub_id` genuinely wrote to `[offset, offset + len)`
    /// on the GPU (writable SSBO, transform feedback, fill, copy-dst).
    fn mark_real_gpu_written_range(
        &mut self,
        sub_id: u64,
        retired: u64,
        offset: usize,
        len: usize,
    ) {
        self.is_gpu_target = true;
        self.mark_shadow_stale(offset, len);
        self.drop_sub_uploads(offset, len);
        self.drop_readback_snapshots(offset, len);
        if !self.shadow_pages.is_empty() && len > 0 {
            let start = offset.min(self.size);
            let end = offset.saturating_add(len).min(self.size);
            if start < end {
                let first_page = start / SHADOW_PAGE_SIZE;
                let last_page = (end - 1) / SHADOW_PAGE_SIZE;
                for page in first_page..=last_page {
                    self.shadow_pages.remove(&page);
                }
            }
        }
        self.write_gen = self.write_gen.wrapping_add(1);
        if len == 0 || sub_id <= self.real_gpu_written_submission {
            return;
        }
        let start = offset.min(self.size);
        let end = offset.saturating_add(len).min(self.size);
        if start >= end {
            return;
        }
        if start == 0 && end >= self.size {
            self.mark_real_gpu_written(sub_id);
            return;
        }
        if self.real_gpu_written_ranges.len() >= PRUNE_RANGES_THRESHOLD {
            self.real_gpu_written_ranges.prune_after(retired);
        }
        if self
            .real_gpu_written_ranges
            .has_recent_containing(sub_id, start, end)
        {
            return;
        }
        if self
            .real_gpu_written_ranges
            .try_extend_last(sub_id, start, end)
        {
            return;
        }
        if self.real_gpu_written_ranges.len() >= MAX_TRACKED_RANGES {
            let max_s = self.real_gpu_written_ranges.max_sub().max(sub_id);
            self.mark_real_gpu_written(max_s);
            return;
        }
        self.real_gpu_written_ranges.push(sub_id, start, end);
    }

    /// Highest unretired submission id (`> retired`) that genuinely wrote on
    /// the GPU to any byte overlapping `[offset, offset + size)`, or `0`.
    #[inline]
    fn real_gpu_written_sub_for_range(&mut self, retired: u64, offset: usize, size: usize) -> u64 {
        let mut max_sub = if self.real_gpu_written_submission > retired {
            self.real_gpu_written_submission
        } else {
            0
        };
        let end = offset.saturating_add(size).min(self.size);
        let range_sub = self
            .real_gpu_written_ranges
            .max_sub_overlapping(retired, offset, end);
        if range_sub > max_sub {
            max_sub = range_sub;
        }
        max_sub
    }

    /// Prune retired CPU-sourced GPU updates (`s <= retired`) and clear the
    /// overflow latch once all prior updates have retired.
    fn prune_pending_updates(&mut self, retired: u64) {
        if !self.pending_gpu_updates.is_empty() {
            let mut new_bytes = 0usize;
            self.pending_gpu_updates.retain(|(s, _, data)| {
                if *s > retired {
                    new_bytes += data.len();
                    true
                } else {
                    false
                }
            });
            self.pending_bytes = new_bytes;
        }
        if self.pending_overflow && self.gpu_update_submission <= retired {
            self.pending_overflow = false;
        }
    }

    /// Highest unretired submission id (`> retired`) that queued a CPU-sourced
    /// GPU upload overlapping `[offset, offset + size)`, or `0`.
    fn gpu_update_sub_for_range(&mut self, retired: u64, offset: usize, size: usize) -> u64 {
        let mut max_sub = if self.gpu_update_whole_submission > retired {
            self.gpu_update_whole_submission
        } else {
            0
        };
        let end = offset.saturating_add(size).min(self.size);
        if offset >= end {
            return max_sub;
        }
        if self.cur_gpu_update_sub > retired {
            let ranges = &self.gpu_update_ranges_cur;
            let idx = ranges.partition_point(|&(rs, _)| rs < end);
            if idx > 0 && ranges[idx - 1].1 > offset && self.cur_gpu_update_sub > max_sub {
                max_sub = self.cur_gpu_update_sub;
            }
        } else if !self.gpu_update_ranges_cur.is_empty() {
            self.gpu_update_ranges_cur.clear();
        }
        let range_sub = self
            .gpu_update_ranges
            .max_sub_overlapping(retired, offset, end);
        if range_sub > max_sub {
            max_sub = range_sub;
        }
        max_sub
    }

    /// Record that submission `sub_id` queued a CPU-sourced GPU upload
    /// (`vkCmdUpdateBuffer` / staging copy) of `data` at `offset`.
    ///
    /// If a staging copy of `data` remains, pass it to [`Self::retain_sub_upload`] next.
    fn mark_gpu_update(&mut self, sub_id: u64, retired: u64, offset: usize, data: &[u8]) {
        const MAX_PENDING_BYTES: usize = 16 * 1024 * 1024;
        self.drop_sub_uploads(offset, data.len());
        self.drop_readback_snapshots(offset, data.len());
        if sub_id > self.gpu_update_submission {
            self.gpu_update_submission = sub_id;
        }
        let end = offset.saturating_add(data.len()).min(self.size);
        if offset < end && sub_id > self.gpu_update_whole_submission {
            match sub_id.cmp(&self.cur_gpu_update_sub) {
                std::cmp::Ordering::Equal => {
                    Self::insert_sorted_range(&mut self.gpu_update_ranges_cur, offset, end);
                    if self.gpu_update_ranges_cur.len() >= MAX_TRACKED_RANGES {
                        self.gpu_update_whole_submission =
                            self.gpu_update_whole_submission.max(sub_id);
                        self.gpu_update_ranges_cur.clear();
                        self.gpu_update_ranges
                            .prune_after(self.gpu_update_whole_submission);
                    }
                }
                std::cmp::Ordering::Greater => {
                    let old_sub = self.cur_gpu_update_sub;
                    if old_sub > retired && !self.gpu_update_ranges_cur.is_empty() {
                        if self.gpu_update_ranges.len() >= PRUNE_RANGES_THRESHOLD {
                            self.gpu_update_ranges.prune_after(retired);
                        }
                        if self
                            .gpu_update_ranges
                            .len()
                            .saturating_add(self.gpu_update_ranges_cur.len())
                            >= MAX_TRACKED_RANGES
                        {
                            let max_s = self.gpu_update_ranges.max_sub().max(old_sub);
                            self.gpu_update_whole_submission =
                                self.gpu_update_whole_submission.max(max_s);
                            self.gpu_update_ranges.clear();
                            self.gpu_update_ranges_cur.clear();
                        } else {
                            for (rs, re) in self.gpu_update_ranges_cur.drain(..) {
                                self.gpu_update_ranges.push(old_sub, rs, re);
                            }
                        }
                    } else {
                        self.gpu_update_ranges_cur.clear();
                    }
                    self.cur_gpu_update_sub = sub_id;
                    self.gpu_update_ranges_cur.push((offset, end));
                }
                std::cmp::Ordering::Less => {
                    if self.gpu_update_ranges.len() >= PRUNE_RANGES_THRESHOLD {
                        self.gpu_update_ranges.prune_after(retired);
                    }
                    if self.gpu_update_ranges.len() >= MAX_TRACKED_RANGES {
                        let max_s = self.gpu_update_ranges.max_sub().max(sub_id);
                        self.gpu_update_whole_submission =
                            self.gpu_update_whole_submission.max(max_s);
                        self.gpu_update_ranges.clear();
                    } else {
                        self.gpu_update_ranges.push(sub_id, offset, end);
                    }
                }
            }
        }
        self.write_gen = self.write_gen.wrapping_add(1);
        if self.is_quad_index_source && (!self.is_unmapped_vram() || self.host_shadow.is_none()) {
            self.prune_pending_updates(retired);
            if !self.pending_overflow {
                if self.pending_bytes.saturating_add(data.len()) <= MAX_PENDING_BYTES {
                    self.pending_bytes += data.len();
                    self.pending_gpu_updates
                        .push((sub_id, offset, data.to_vec()));
                } else {
                    self.pending_gpu_updates.clear();
                    self.pending_bytes = 0;
                    self.pending_overflow = true;
                }
            }
        }
    }

    /// Insert/coalesce `[start, end)` into a sorted non-overlapping interval list
    /// in `O(1)` for monotonic ring-buffer appends and `O(log N)` otherwise.
    fn insert_sorted_range(ranges: &mut Vec<(usize, usize)>, start: usize, end: usize) {
        if let Some(last) = ranges.last_mut() {
            if start >= last.0 {
                if end <= last.1 {
                    return;
                }
                if start <= last.1 {
                    last.1 = end;
                    return;
                }
                ranges.push((start, end));
                return;
            }
        } else {
            ranges.push((start, end));
            return;
        }
        // Find first interval with `rs > start` so `idx - 1` (if any) has the largest `rs <= start`.
        let idx = ranges.partition_point(|&(rs, _)| rs <= start);
        if idx > 0 {
            let (prev_s, prev_e) = ranges[idx - 1];
            if end <= prev_e {
                // Fully contained in existing interval (O(log N) hot-path hit!).
                return;
            }
            if start <= prev_e {
                // Overlaps or touches `idx - 1`: extend right and absorb any covered successors.
                let mut new_end = end;
                let mut absorb_end = idx;
                while absorb_end < ranges.len() && ranges[absorb_end].0 <= new_end {
                    new_end = new_end.max(ranges[absorb_end].1);
                    absorb_end += 1;
                }
                ranges[idx - 1] = (prev_s, new_end);
                if absorb_end > idx {
                    ranges.drain(idx..absorb_end);
                }
                return;
            }
        }
        // Does not touch `idx - 1`: check overlap with `idx..`.
        let mut new_end = end;
        let mut absorb_end = idx;
        while absorb_end < ranges.len() && ranges[absorb_end].0 <= new_end {
            new_end = new_end.max(ranges[absorb_end].1);
            absorb_end += 1;
        }
        if absorb_end > idx {
            ranges[idx] = (start, new_end);
            if absorb_end > idx + 1 {
                ranges.drain(idx + 1..absorb_end);
            }
        } else {
            ranges.insert(idx, (start, new_end));
        }
    }

    /// Insert/coalesce `[start, end)` into the sorted non-overlapping list
    /// `self.used_ranges_cur` in `O(log N)` lookup time.
    fn insert_cur_range(&mut self, start: usize, end: usize) {
        Self::insert_sorted_range(&mut self.used_ranges_cur, start, end);
    }

    /// Record that submission `sub_id` referenced `[offset, offset + len)`,
    /// pruning retired entries (`s <= retired`) when the list grows.
    fn mark_range_used(&mut self, sub_id: u64, retired: u64, offset: usize, len: usize) {
        if len == 0 || sub_id <= self.whole_used_submission {
            return;
        }
        let start = offset.min(self.size);
        let end = offset.saturating_add(len).min(self.size);
        if start >= end {
            return;
        }
        if start == 0 && end >= self.size {
            self.mark_used_whole(sub_id);
            return;
        }
        // Fast O(log N) path for the active submission (99.9% of calls).
        if sub_id == self.cur_used_sub {
            self.insert_cur_range(start, end);
            if self.used_ranges_cur.len() >= MAX_TRACKED_RANGES {
                self.mark_used_whole(sub_id);
            }
            return;
        }
        if sub_id > self.cur_used_sub {
            // Flush prior `cur_used_sub` intervals into `used_ranges` if still unretired.
            let old_sub = self.cur_used_sub;
            if old_sub > retired && !self.used_ranges_cur.is_empty() {
                if self.used_ranges.len() >= PRUNE_RANGES_THRESHOLD {
                    self.used_ranges.prune_after(retired);
                }
                if self
                    .used_ranges
                    .len()
                    .saturating_add(self.used_ranges_cur.len())
                    >= MAX_TRACKED_RANGES
                {
                    let max_s = self.used_ranges.max_sub().max(old_sub);
                    self.mark_used_whole(max_s);
                } else {
                    for (rs, re) in self.used_ranges_cur.drain(..) {
                        self.used_ranges.push(old_sub, rs, re);
                    }
                }
            } else {
                self.used_ranges_cur.clear();
            }
            self.cur_used_sub = sub_id;
            self.used_ranges_cur.push((start, end));
            return;
        }
        // Rare older submission (`sub_id < cur_used_sub`): record in `used_ranges`.
        if self.used_ranges.len() >= PRUNE_RANGES_THRESHOLD {
            self.used_ranges.prune_after(retired);
        }
        if self.used_ranges.len() >= MAX_TRACKED_RANGES {
            let max_s = self.used_ranges.max_sub().max(sub_id);
            self.mark_used_whole(max_s);
            return;
        }
        self.used_ranges.push(sub_id, start, end);
    }

    /// Record that the prologue of submission `sub_id` writes `[offset, offset + len)`.
    ///
    /// Unlike [`Self::mark_range_used`], this lets more uploads go ahead of the same
    /// command buffer, where they are executed in order.
    fn mark_prologue_update(&mut self, sub_id: u64, retired: u64, offset: usize, len: usize) {
        let start = offset.min(self.size);
        let end = offset.saturating_add(len).min(self.size);
        if start >= end {
            return;
        }
        if sub_id != self.prologue_update_sub {
            // For later submissions, those of an earlier one are like any other use.
            let old_sub = std::mem::replace(&mut self.prologue_update_sub, sub_id);
            let mut old_ranges = std::mem::take(&mut self.prologue_update_ranges_cur);
            if old_sub > retired {
                for &(rs, re) in &old_ranges {
                    self.mark_range_used(old_sub, retired, rs, re - rs);
                }
            }
            old_ranges.clear();
            self.prologue_update_ranges_cur = old_ranges;
        }
        Self::insert_sorted_range(&mut self.prologue_update_ranges_cur, start, end);
        if self.prologue_update_ranges_cur.len() >= MAX_TRACKED_RANGES {
            self.mark_used_whole(sub_id);
            self.prologue_update_ranges_cur.clear();
        }
    }

    /// True when this buffer is persistently mapped, non-sparse, non-BDA, has no
    /// sparse aliases or readback snapshots, and has zero unretired GPU references
    /// (`<= retired`), so `set_data_inner` can execute `write_idle` directly.
    #[inline]
    fn is_clean_idle_mapped(&self, retired: u64) -> bool {
        self.mapped_ptr.0.is_some()
            && !self.bda_exposed
            && self.sparse_alias_ranges.is_empty()
            && self.readback_snapshots.is_empty()
            && self.whole_used_submission <= retired
            && self.cur_used_sub <= retired
            && self.prologue_update_sub <= retired
            && self.used_ranges.max_sub() <= retired
    }

    /// `prologue_update_sub` if its prologue writes any of `[start, end)` and it is
    /// unretired (`> retired`), or else `0`.
    fn prologue_update_sub_for_range(&mut self, retired: u64, start: usize, end: usize) -> u64 {
        if self.prologue_update_sub <= retired {
            self.prologue_update_ranges_cur.clear();
            return 0;
        }
        let ranges = &self.prologue_update_ranges_cur;
        let before_end = ranges.partition_point(|&(rs, _)| rs < end);
        if before_end > 0 && ranges[before_end - 1].1 > start {
            self.prologue_update_sub
        } else {
            0
        }
    }

    /// Note that `data` is copied to `offset` in the prologue of submission `sub_id`, even
    /// though earlier submissions may still use the range.
    fn note_hoisted_upload(
        &mut self,
        sub_id: u64,
        retired: u64,
        raw: RawWrites,
        offset: usize,
        data: &[u8],
    ) {
        self.update_shadow_pages_for_canonical_copy(retired, raw, offset, data);
        self.canonical_gpu_update_sub = self.canonical_gpu_update_sub.max(sub_id);
        self.mark_gpu_update(sub_id, retired, offset, data);
        self.mark_prologue_update(sub_id, retired, offset, data.len());
    }

    /// Returns `Some((max_sub_id, covered_in_current))` if `[offset, offset + len)`
    /// overlaps any unretired GPU reference (`sub_id > retired`), lazily pruning
    /// retired entries. `covered_in_current` is `true` when the entire target
    /// interval is already marked used in `current_sub`, other than by its prologue.
    fn range_in_use_state(
        &mut self,
        retired: u64,
        current_sub: u64,
        offset: usize,
        len: usize,
    ) -> Option<(u64, bool)> {
        let end = offset.saturating_add(len).min(self.size);
        let prologue_sub = self.prologue_update_sub_for_range(retired, offset, end);
        if self.whole_used_submission > retired {
            return Some((
                self.whole_used_submission.max(prologue_sub),
                self.whole_used_submission >= current_sub,
            ));
        }
        if offset >= end {
            return None;
        }
        let mut max_sub = prologue_sub;
        let mut covered_in_current = false;
        if self.cur_used_sub > retired {
            let ranges = &self.used_ranges_cur;
            let idx = ranges.partition_point(|&(rs, _)| rs < end);
            // Any overlapping interval must end at or before `idx - 1` (since `rs < end` for `< idx`).
            // Walk backwards while `re > offset`.
            let mut k = idx;
            while k > 0 {
                let (rs, re) = ranges[k - 1];
                if re <= offset {
                    break;
                }
                // `rs < end && re > offset` -> overlap!
                if self.cur_used_sub > max_sub {
                    max_sub = self.cur_used_sub;
                }
                if self.cur_used_sub == current_sub && offset >= rs && end <= re {
                    covered_in_current = true;
                    break;
                }
                k -= 1;
            }
        } else if !self.used_ranges_cur.is_empty() {
            self.used_ranges_cur.clear();
        }
        self.used_ranges.query_in_use(
            retired,
            current_sub,
            offset,
            end,
            &mut max_sub,
            &mut covered_in_current,
        );
        (max_sub > 0).then_some((max_sub, covered_in_current))
    }

    /// Whether submission `sub_id` or a later one may access `[offset, offset + len)`,
    /// other than through a raw device address or in its prologue.
    ///
    /// Unlike [`Self::range_in_use_state`], this covers what storage bindings reach
    /// behind the range the guest declared.
    fn is_used_since(&self, sub_id: u64, offset: usize, len: usize) -> bool {
        let end = offset.saturating_add(len).min(self.size);
        if self.whole_used_submission >= sub_id || self.storage_reach.covers(sub_id, end) {
            return true;
        }
        let cur = &self.used_ranges_cur;
        let before_end = cur.partition_point(|&(rs, _)| rs < end);
        (self.cur_used_sub >= sub_id && before_end > 0 && cur[before_end - 1].1 > offset)
            || self.used_ranges.any_since(sub_id, offset, end)
    }

    /// Identical to [`Self::is_used_since`], except read-only storage tails
    /// (`storage_reach`) do not count while writable storage tails
    /// (`storage_write_reach`) and explicit bound ranges in
    /// `used_ranges_cur` / `used_ranges` still count.
    fn is_explicitly_used_since(&self, sub_id: u64, offset: usize, len: usize) -> bool {
        let end = offset.saturating_add(len).min(self.size);
        if self.whole_used_submission >= sub_id || self.storage_write_reach.covers(sub_id, end) {
            return true;
        }
        let cur = &self.used_ranges_cur;
        let before_end = cur.partition_point(|&(rs, _)| rs < end);
        (self.cur_used_sub >= sub_id && before_end > 0 && cur[before_end - 1].1 > offset)
            || self.used_ranges.any_since(sub_id, offset, end)
    }

    /// Highest submission id known to have referenced, uploaded to, or written
    /// this buffer across all per-range and whole-buffer trackers.
    fn max_touch_submission(&self) -> u64 {
        let cur_used = if self.used_ranges_cur.is_empty() {
            0
        } else {
            self.cur_used_sub
        };
        let cur_gpu_upd = if self.gpu_update_ranges_cur.is_empty() {
            0
        } else {
            self.cur_gpu_update_sub
        };
        let cur_prologue = if self.prologue_update_ranges_cur.is_empty() {
            0
        } else {
            self.prologue_update_sub
        };
        let cur_sub_upl = if self.sub_uploaded_slices.is_empty() {
            0
        } else {
            self.sub_uploaded_sub
        };
        let mut m = self.whole_used_submission;
        if self.real_gpu_written_submission > m {
            m = self.real_gpu_written_submission;
        }
        if self.real_gpu_written_ranges.max_sub > m {
            m = self.real_gpu_written_ranges.max_sub;
        }
        if self.gpu_update_submission > m {
            m = self.gpu_update_submission;
        }
        if self.gpu_update_whole_submission > m {
            m = self.gpu_update_whole_submission;
        }
        if self.gpu_update_ranges.max_sub > m {
            m = self.gpu_update_ranges.max_sub;
        }
        if cur_gpu_upd > m {
            m = cur_gpu_upd;
        }
        if self.used_ranges.max_sub > m {
            m = self.used_ranges.max_sub;
        }
        if cur_used > m {
            m = cur_used;
        }
        if cur_prologue > m {
            m = cur_prologue;
        }
        if cur_sub_upl > m {
            m = cur_sub_upl;
        }
        if self.storage_reach.sub_id > m {
            m = self.storage_reach.sub_id;
        }
        if self.storage_write_reach.sub_id > m {
            m = self.storage_write_reach.sub_id;
        }
        if self.main_update_sub > m {
            m = self.main_update_sub;
        }
        if self.canonical_gpu_update_sub > m {
            m = self.canonical_gpu_update_sub;
        }
        if self.last_cpu_write_sub > m {
            m = self.last_cpu_write_sub;
        }
        m
    }

    /// Whether `[offset, offset + len)` on this host-visible, non-sparse buffer
    /// is safe to write directly via [`Self::write_idle`] while only the
    /// not-yet-submitted active command buffer (`sub_id`) has recorded BDA
    /// shaders (Vulkan §6.9 Host Write Ordering), provided the caller also
    /// verifies `!self.is_range_in_use(retired, offset, len)` and acquires
    /// [`VulkanDevice::try_begin_bda_direct_write`].
    fn can_direct_write_before_bda_submit(
        &mut self,
        sub_id: u64,
        retired: u64,
        raw: RawWrites,
        offset: usize,
        len: usize,
    ) -> bool {
        let end = offset.saturating_add(len).min(self.size);
        !self.is_unmapped_vram()
            && !self.is_sparse()
            && !self.has_sparse_alias_overlap(offset, len)
            && (!self.bda_exposed || raw.last_sub <= retired)
            && self.real_gpu_written_sub_for_range(retired, offset, len) == 0
            && !self.storage_reach.covers(sub_id, end)
            && !self
                .storage_write_reach
                .covers(retired.saturating_add(1), end)
    }

    /// Whether `[offset, offset + len)` may be written ahead of the command buffer of
    /// submission `sub_id`, rather than in the middle of it.
    ///
    /// `read_raw` tells whether that already has shaders which may have read the range
    /// through raw device addresses. Those must not see what an engine writes after them,
    /// but `cpu_sync` data was in guest memory all along. It only has to stay behind
    /// what the command buffer itself writes there. Earlier uploads count as a use of the
    /// range unless they were hoisted too, which this one is then ordered after.
    #[allow(clippy::too_many_arguments)]
    fn can_hoist_upload(
        &mut self,
        sub_id: u64,
        retired: u64,
        raw: RawWrites,
        offset: usize,
        len: usize,
        read_raw: bool,
        cpu_sync: bool,
    ) -> bool {
        if self.is_sparse() {
            return false;
        }
        if cpu_sync {
            return !self.is_explicitly_used_since(sub_id, offset, len)
                && self.is_unwritten_by_gpu_since_prologue(sub_id, retired, raw, offset, len);
        }
        !self.is_used_since(sub_id, offset, len) && !read_raw
    }

    /// Whether this buffer looks like static data to submission `sub_id`: the CPU has not
    /// written to it for a while, and the GPU does not in that submission so far.
    const fn is_static(&self, sub_id: u64) -> bool {
        !self.is_sparse()
            && self
                .last_cpu_write_sub
                .saturating_add(STATIC_AFTER_SUBMISSIONS)
                < sub_id
            && self.real_gpu_written_submission < sub_id
            && self.real_gpu_written_ranges.all_before(sub_id)
    }

    /// Returns `true` if `[offset, offset + len)` overlaps any unretired GPU
    /// reference (`sub_id > retired`), lazily pruning retired entries.
    #[inline]
    fn is_range_in_use(&mut self, retired: u64, offset: usize, len: usize) -> bool {
        self.range_in_use_state(retired, u64::MAX, offset, len)
            .is_some()
    }

    /// Write `data` at `offset` (clamped to the buffer's bounds).
    #[inline]
    fn write(&self, offset: usize, data: &[u8]) {
        let Some(ptr) = self.mapped_ptr.0 else {
            return;
        };
        let end = offset.saturating_add(data.len()).min(self.size);
        if offset >= end {
            return;
        }
        let len = end - offset;
        // SAFETY: the destination is within the mapped, host-visible allocation
        // of `self.size` bytes; the source slice is valid for `len` bytes.
        unsafe {
            let dst = ptr.as_ptr().add(offset);
            std::ptr::copy_nonoverlapping(data.as_ptr(), dst, len);
        }
    }

    /// Write `data` at `offset`, within the buffer's bounds, directly to its mapped memory,
    /// where no submission after `retired` references the range.
    #[inline]
    fn write_idle(
        &mut self,
        device: Option<&VulkanDevice>,
        retired: u64,
        offset: usize,
        data: &[u8],
    ) {
        if self.is_quad_index_source {
            self.prune_pending_updates(retired);
        }
        self.write(offset, data);
        self.update_existing_shadow_pages(retired, offset, data);
        self.write_gen = self.write_gen.wrapping_add(1);
        if !self.is_host_coherent {
            if let (Some(device), Some(alloc)) = (device, self.allocation.as_ref()) {
                device.flush_allocation(alloc, offset as u64, data.len() as u64);
            }
        }
    }

    /// The mapped bytes at `[offset, offset + size)` (clamped to the buffer's bounds), if
    /// there are any. They can be accessed until `_gate` is released, which has to be the
    /// `BufferRegistry::mapping_gate`, locked before the registry.
    fn mapped_span<'gate>(
        &self,
        _gate: &'gate RwLockReadGuard<'_, ()>,
        offset: usize,
        size: usize,
    ) -> Option<MappedSpan<'gate>> {
        let base = self.mapped_ptr.0?;
        let end = offset.saturating_add(size).min(self.size);
        (offset < end).then(|| MappedSpan {
            // SAFETY: `offset` is within the mapped allocation of `self.size` bytes.
            ptr: unsafe { base.add(offset) },
            len: end - offset,
            gate: std::marker::PhantomData,
        })
    }

    /// Like [`Self::mapped_span`], for reading what the GPU wrote there.
    fn readable_span<'gate>(
        &self,
        device: Option<&VulkanDevice>,
        gate: &'gate RwLockReadGuard<'_, ()>,
        offset: usize,
        size: usize,
    ) -> Option<MappedSpan<'gate>> {
        let span = self.mapped_span(gate, offset, size)?;
        if let (Some(device), Some(alloc)) = (device, self.allocation.as_ref()) {
            device.invalidate_allocation(alloc, offset as u64, span.len as u64);
        }
        Some(span)
    }

    /// Account for a fill of `[offset, offset + len)`, which was within the buffer's bounds
    /// and idle on the GPU, directly in its mapped memory.
    fn note_host_fill(
        &mut self,
        device: &VulkanDevice,
        retired: u64,
        current_sub: u64,
        offset: usize,
        len: usize,
    ) {
        if self.is_quad_index_source {
            self.prune_pending_updates(retired);
        }
        if let Some(alloc) = self.allocation.as_ref() {
            device.flush_allocation(alloc, offset as u64, len as u64);
        }
        if let Some(base) = self.mapped_ptr.0.filter(|_| !self.shadow_pages.is_empty()) {
            // SAFETY: the filled bytes are within the mapped memory and do not alias
            // `shadow_pages`.
            let filled = unsafe { std::slice::from_raw_parts(base.as_ptr().add(offset), len) };
            self.update_existing_shadow_pages(retired, offset, filled);
        }
        self.drop_readback_snapshots(offset, len);
        self.drop_sub_uploads(offset, len);
        self.last_cpu_write_sub = self.last_cpu_write_sub.max(current_sub);
        self.write_gen = self.write_gen.wrapping_add(1);
    }

    /// Read `size` bytes at `offset` into `out` (clamped to the buffer's bounds).
    fn read_into(&self, offset: usize, size: usize, out: &mut Vec<u8>) {
        out.clear();
        let Some(allocation) = self.allocation.as_ref() else {
            return;
        };
        let Some(ptr) = allocation.mapped_ptr() else {
            return;
        };
        let end = offset.saturating_add(size).min(self.size);
        if offset >= end {
            return;
        }
        let len = end - offset;
        out.resize(len, 0);
        // SAFETY: the source is within the mapped, host-visible allocation.
        unsafe {
            let src = ptr.as_ptr().cast::<u8>().add(offset);
            std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), len);
        }
    }

    /// Check whether the newest overlapping unretired CPU upload in
    /// `pending_gpu_updates` completely covers `[offset..end]`, copying those
    /// bytes directly into `out` without touching mapped (possibly uncached WC)
    /// memory. Returns `true` if covered.
    fn read_covering_pending_update(&self, offset: usize, end: usize, out: &mut Vec<u8>) -> bool {
        let len = end - offset;
        for &(_, p_off, ref p_data) in self.pending_gpu_updates.iter().rev() {
            let p_end = p_off.saturating_add(p_data.len());
            if p_off < end && p_end > offset {
                if p_off <= offset && p_end >= end {
                    let rel = offset - p_off;
                    out.extend_from_slice(&p_data[rel..rel + len]);
                    return true;
                }
                break;
            }
        }
        false
    }

    /// Read `[offset..offset + len)` from mapped memory (invalidating non-coherent
    /// caches when needed) and overlay any unretired `pending_gpu_updates` in order.
    fn read_mapped_with_pending_overlay(
        &self,
        device: Option<&VulkanDevice>,
        offset: usize,
        len: usize,
        out: &mut Vec<u8>,
    ) {
        let end = offset + len;
        if let (Some(dev), Some(alloc)) = (device, self.allocation.as_ref()) {
            dev.invalidate_allocation(alloc, offset as u64, len as u64);
        }
        self.read_into(offset, len, out);
        for &(_, p_off, ref p_data) in &self.pending_gpu_updates {
            let p_end = p_off.saturating_add(p_data.len());
            let ov_start = offset.max(p_off);
            let ov_end = end.min(p_end);
            if ov_start < ov_end {
                let ov_len = ov_end - ov_start;
                out[ov_start - offset..ov_start - offset + ov_len]
                    .copy_from_slice(&p_data[ov_start - p_off..ov_start - p_off + ov_len]);
            }
        }
    }

    /// Read `size` bytes at `offset` (clamped to the buffer's bounds).
    fn read(&self, offset: usize, size: usize) -> Vec<u8> {
        let mut out = Vec::new();
        self.read_into(offset, size, &mut out);
        out
    }
}

/// Where the data of an upload comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UploadSource {
    /// Data of the emulator itself, like a page table: visible to everything that follows.
    Host,
    /// An engine that writes it in between two draws. Reads through raw device addresses
    /// may miss it until the guest invalidates its shader caches.
    GuestEngine,
    /// Same, as an inline update of a constant buffer.
    InlineUniform,
    /// The guest CPU, which wrote it to guest memory at some point.
    GuestCpu,
}

/// Readback snapshot of `[offset, offset + len)` of a buffer that is still up to date.
#[derive(Clone, Copy)]
struct ReadbackSnapshot {
    offset: usize,
    len: usize,
    /// Submission that copies it.
    sub_id: u64,
    /// `VulkanDevice::bda_write_gen_fast` when the copy was recorded.
    raw_gen: u64,
}

/// Inline stack capacity for batched CPU-sync upload span partitions before
/// spilling to a heap `Vec`.
const STACK_SPANS: usize = 32;

/// Stack-backed `(offset, bytes)` span list avoiding heap allocation in
/// `BufferRegistry::set_unused_spans` for batches of `<= STACK_SPANS` spans.
struct SpanBuf<'a> {
    stack: [(usize, &'a [u8]); STACK_SPANS],
    stack_len: usize,
    heap: Vec<(usize, &'a [u8])>,
}

impl<'a> SpanBuf<'a> {
    #[inline]
    const fn new() -> Self {
        Self {
            stack: [(0, &[]); STACK_SPANS],
            stack_len: 0,
            heap: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, item: (usize, &'a [u8])) {
        if self.heap.is_empty() && self.stack_len < STACK_SPANS {
            self.stack[self.stack_len] = item;
            self.stack_len += 1;
        } else {
            if self.heap.is_empty() {
                self.heap.reserve(self.stack_len + 1);
                self.heap.extend_from_slice(&self.stack[..self.stack_len]);
                self.stack_len = 0;
            }
            self.heap.push(item);
        }
    }

    #[inline]
    fn extend_from_slice(&mut self, items: &[(usize, &'a [u8])]) {
        if self.heap.is_empty() && self.stack_len + items.len() <= STACK_SPANS {
            self.stack[self.stack_len..self.stack_len + items.len()].copy_from_slice(items);
            self.stack_len += items.len();
        } else {
            if self.heap.is_empty() && self.stack_len > 0 {
                self.heap.reserve(self.stack_len + items.len());
                self.heap.extend_from_slice(&self.stack[..self.stack_len]);
                self.stack_len = 0;
            }
            self.heap.extend_from_slice(items);
        }
    }

    #[inline]
    fn as_slice(&self) -> &[(usize, &'a [u8])] {
        if self.heap.is_empty() {
            &self.stack[..self.stack_len]
        } else {
            &self.heap
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.stack_len == 0 && self.heap.is_empty()
    }
}

/// Number of buffer table slots covered by lock-free generation-tagged usage
/// flags (`(generation << 2) | flags`) so canonical-hit `SSBO`/texel bindings
/// never take `BufferRegistry::buffers`.
const LOCKFREE_USAGE_SLOTS: usize = 16_384;

/// Lock-free usage flag bit for texel buffer bindings.
const USAGE_FLAG_TEXEL_BUFFER: u64 = 1 << 0;

/// Lock-free usage flag bit for read-only `SSBO` bindings.
const USAGE_FLAG_READONLY_SSBO: u64 = 1 << 1;

/// Generation-tagged lock-free per-slot usage flags `(u64::from(gen) << 2) | flags`.
struct LockfreeUsageTable {
    entries: Box<[AtomicU64]>,
}

impl Default for LockfreeUsageTable {
    fn default() -> Self {
        Self {
            entries: (0..LOCKFREE_USAGE_SLOTS)
                .map(|_| AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        }
    }
}

impl LockfreeUsageTable {
    #[inline]
    fn init_handle(&self, handle: BufferHandle) {
        let raw = handle.as_raw();
        if let Some(entry) = usize::try_from(raw & 0xFFFF_FFFF)
            .ok()
            .and_then(|slot_idx| self.entries.get(slot_idx))
        {
            entry.store((raw >> 32) << 2, AtomicOrdering::Release);
        }
    }

    #[inline]
    fn clear_handle(&self, handle: BufferHandle) {
        let raw = handle.as_raw();
        if let Some(entry) = usize::try_from(raw & 0xFFFF_FFFF)
            .ok()
            .and_then(|slot_idx| self.entries.get(slot_idx))
        {
            entry.store(0, AtomicOrdering::Release);
        }
    }

    fn clear_all(&self) {
        for entry in &self.entries {
            entry.store(0, AtomicOrdering::Release);
        }
    }

    /// Sets `flag` lock-free if `handle` fits in the fast table; returns `true`
    /// if handled without locking `BufferRegistry::buffers`.
    #[inline]
    fn try_set_flag(&self, handle: BufferHandle, flag: u64) -> bool {
        let raw = handle.as_raw();
        if raw == 0 {
            return true;
        }
        let Ok(slot_idx) = usize::try_from(raw & 0xFFFF_FFFF) else {
            return false;
        };
        let Some(entry) = self.entries.get(slot_idx) else {
            return false;
        };
        let expected_gen = raw >> 32;
        let mut cur = entry.load(AtomicOrdering::Acquire);
        loop {
            if (cur >> 2) != expected_gen || (cur & flag) != 0 {
                return true;
            }
            match entry.compare_exchange_weak(
                cur,
                cur | flag,
                AtomicOrdering::AcqRel,
                AtomicOrdering::Acquire,
            ) {
                Ok(_) => return true,
                Err(next) => cur = next,
            }
        }
    }

    #[inline]
    fn has_any_flag(&self, handle: BufferHandle, mask: u64) -> bool {
        let raw = handle.as_raw();
        if raw == 0 {
            return false;
        }
        let Ok(slot_idx) = usize::try_from(raw & 0xFFFF_FFFF) else {
            return false;
        };
        let expected_gen = raw >> 32;
        self.entries.get(slot_idx).is_some_and(|entry| {
            let v = entry.load(AtomicOrdering::Acquire);
            (v >> 2) == expected_gen && (v & mask) != 0
        })
    }
}

/// Maps opaque GAL [`BufferHandle`]s to live [`VulkanBuffer`]s. Owned by the
/// renderer; handles encode `(generation << 32) | slot_idx` (`0` is [`BufferHandle::NULL`]).
#[derive(Default)]
pub struct BufferRegistry {
    buffers: Mutex<BufferTable>,
    /// Lock-free generation-tagged `used_as_texel_buffer` / `used_as_readonly_ssbo`
    /// flags updated on every binding even when `canonical_bufs` skips the lock.
    lockfree_usage: LockfreeUsageTable,
    /// Weak reference to the owning device so `get_data` / `set_data` / `fill` /
    /// `copy` coordinate with batched command-buffer execution without forming
    /// an `Arc` cycle or taking a lock on every buffer write.
    device: OnceLock<Weak<VulkanDevice>>,
    /// Held shared while a buffer is copied back outside the command recorder, so
    /// that its deletion on another thread waits for the copy.
    readback_gate: parking_lot::RwLock<()>,
    /// Held shared while mapped memory is accessed without the lock of `buffers`, so that
    /// its deletion on another thread waits for that. Unlike `readback_gate`, never while
    /// waiting for the GPU. Locked after `readback_gate` and before `buffers`.
    mapping_gate: parking_lot::RwLock<()>,
    /// Highest submission id that executed a shader writing through raw device
    /// addresses (`program_writes_bda == true`), paired with
    /// `last_bda_write_gen_atomic` so CPU reads never stall on read-only BDA
    /// draws or compute dispatches.
    last_bda_write_sub_atomic: AtomicU64,
    /// `VulkanDevice::bda_write_gen_fast()` value recorded alongside
    /// `last_bda_write_sub_atomic`.
    last_bda_write_gen_atomic: AtomicU64,
}

// Lock poisoning is the only panic path in these methods (a poisoned lock means
// another thread panicked mid-update -- not a normal condition).
#[allow(clippy::missing_panics_doc)]
impl BufferRegistry {
    /// Attach `device` so buffer reads/writes coordinate with its batched
    /// [`CommandRecorder`](crate::cb_pool::CommandRecorder).
    pub(crate) fn attach_device(&self, device: &Arc<VulkanDevice>) {
        let _ = self.device.set(Arc::downgrade(device));
    }

    fn attached_device(&self) -> Option<Arc<VulkanDevice>> {
        self.device.get().and_then(Weak::upgrade)
    }

    /// Record that submission `sub_id` executed a shader that may write through
    /// raw device addresses (`program_writes_bda`), right after
    /// `device.note_bda_write()`.
    #[inline]
    pub(crate) fn note_bda_write(&self, device: &VulkanDevice, sub_id: u64) {
        let write_gen = device.bda_write_gen_fast();
        self.last_bda_write_sub_atomic
            .fetch_max(sub_id, AtomicOrdering::Release);
        self.last_bda_write_gen_atomic
            .fetch_max(write_gen, AtomicOrdering::Release);
    }

    /// Snapshot of raw BDA writes synchronized with `last_bda_write_sub_atomic`,
    /// falling back to `device.current_submission_id_fast()` if a caller bumped
    /// `device.note_bda_write()` directly without [`Self::note_bda_write`].
    #[inline]
    fn raw_writes_locked(&self, buffers: &mut BufferTable, device: &VulkanDevice) -> RawWrites {
        buffers.raw_writes_with_tracked(
            device,
            &self.last_bda_write_gen_atomic,
            &self.last_bda_write_sub_atomic,
        )
    }

    /// Create a host-visible buffer of `size` bytes and return its handle.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if buffer creation fails.
    pub fn create(&self, device: &VulkanDevice, size: usize) -> Result<BufferHandle, VulkanError> {
        self.create_with_access(device, size, BufferAccess::HOST_MEMORY)
    }

    /// Create a buffer of `size` bytes in the memory that suits `access`: VRAM for
    /// large default and device-local buffers on discrete GPUs while enough of it is
    /// free, host-visible memory otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if buffer creation fails.
    pub fn create_with_access(
        &self,
        device: &VulkanDevice,
        size: usize,
        access: BufferAccess,
    ) -> Result<BufferHandle, VulkanError> {
        // Without an attached device there is no recorder to upload through.
        let access = if self.device.get().is_some() {
            access
        } else {
            access | BufferAccess::STREAM
        };
        let buffer = VulkanBuffer::new(device, size, access)?;
        let handle = self.buffers.lock().insert(buffer);
        self.lockfree_usage.init_handle(handle);
        Ok(handle)
    }

    /// Attempts to mark `handle` as a texel buffer lock-free; returns `false`
    /// only if its slot index exceeds [`LOCKFREE_USAGE_SLOTS`].
    #[inline]
    pub(crate) fn try_mark_used_as_texel_buffer_lockfree(&self, handle: BufferHandle) -> bool {
        self.lockfree_usage
            .try_set_flag(handle, USAGE_FLAG_TEXEL_BUFFER)
    }

    /// Lock-free mark noting `handle` has been bound as a texel buffer (must not
    /// be called while the caller already holds [`BufferRegistryGuard`]).
    #[inline]
    pub(crate) fn mark_used_as_texel_buffer(&self, handle: BufferHandle) {
        if !self.try_mark_used_as_texel_buffer_lockfree(handle) {
            let buffers = self.buffers.lock();
            if let Some(buf) = buffers.get(handle) {
                buf.mark_used_as_texel_buffer();
            }
        }
    }

    /// Attempts to mark `handle` as a read-only `SSBO` lock-free; returns `false`
    /// only if its slot index exceeds [`LOCKFREE_USAGE_SLOTS`].
    #[inline]
    pub(crate) fn try_mark_used_as_readonly_ssbo_lockfree(&self, handle: BufferHandle) -> bool {
        self.lockfree_usage
            .try_set_flag(handle, USAGE_FLAG_READONLY_SSBO)
    }

    /// Lock-free mark noting `handle` has been bound as a read-only `SSBO` (must
    /// not be called while the caller already holds [`BufferRegistryGuard`]).
    #[inline]
    pub(crate) fn mark_used_as_readonly_ssbo(&self, handle: BufferHandle) {
        if !self.try_mark_used_as_readonly_ssbo_lockfree(handle) {
            let buffers = self.buffers.lock();
            if let Some(buf) = buffers.get(handle) {
                buf.mark_used_as_readonly_ssbo();
            }
        }
    }

    /// Whether `handle` / `buf` has been bound as a texel buffer or read-only `SSBO`,
    /// disallowing carried mirrors across render-pass boundaries.
    #[inline]
    fn disallows_carried_mirror(&self, handle: BufferHandle, buf: &VulkanBuffer) -> bool {
        buf.is_used_as_texel_buffer()
            || buf.is_used_as_readonly_ssbo()
            || self
                .lockfree_usage
                .has_any_flag(handle, USAGE_FLAG_TEXEL_BUFFER | USAGE_FLAG_READONLY_SSBO)
    }

    /// Creates a zero-copy virtual sparse buffer aliasing `storages` via `vkQueueBindSparse`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if sparse buffer creation or binding fails.
    #[allow(clippy::significant_drop_tightening)]
    pub fn create_sparse(
        &self,
        device: &VulkanDevice,
        storages: &[BufferRange],
    ) -> Result<BufferHandle, VulkanError> {
        let mut total_size: usize = 0;
        let mut binds: Vec<vk::SparseMemoryBind> = Vec::with_capacity(storages.len());
        let mut backings: Vec<SparseBackingSpan> = Vec::with_capacity(storages.len());
        let mut any_mirror = false;
        let cur_epoch = device.mirror_epoch_fast();
        {
            let mut buffers = self.buffers.lock();
            for range in storages {
                let len = usize::try_from(range.size).unwrap_or(0);
                if len == 0 {
                    continue;
                }
                let resource_offset = total_size as u64;
                if range.handle == BufferHandle::NULL {
                    binds.push(vk::SparseMemoryBind {
                        resource_offset,
                        size: len as u64,
                        memory: vk::DeviceMemory::null(),
                        memory_offset: 0,
                        flags: vk::SparseMemoryBindFlags::empty(),
                    });
                } else if let Some(backing) = buffers.get_mut(range.handle) {
                    let range_off = usize::try_from(range.offset).unwrap_or(0);
                    if backing.has_overlapping_mirror(cur_epoch, range_off, len) {
                        any_mirror = true;
                    }
                    if let Some(alloc) = backing.allocation.as_ref() {
                        // `alloc` belongs to the live physical backing buffer, which
                        // outlives this sparse alias (recreated before disposal).
                        binds.push(vk::SparseMemoryBind {
                            resource_offset,
                            size: len as u64,
                            memory: alloc.memory(),
                            memory_offset: alloc.offset().saturating_add(range_off as u64),
                            flags: vk::SparseMemoryBindFlags::empty(),
                        });
                        backings.push((total_size, range.handle, range_off, len));
                    } else {
                        binds.push(vk::SparseMemoryBind {
                            resource_offset,
                            size: len as u64,
                            memory: vk::DeviceMemory::null(),
                            memory_offset: 0,
                            flags: vk::SparseMemoryBindFlags::empty(),
                        });
                    }
                }
                total_size = total_size.saturating_add(len);
            }
        }
        if any_mirror {
            if diag_rpe_bcp_enabled() {
                RPE_BCP_SPARSE.fetch_add(1, AtomicOrdering::Relaxed);
            }
            device.end_render_pass_reason(8);
        }
        let backings_arc: Arc<[SparseBackingSpan]> = backings.into();
        let buffer =
            VulkanBuffer::new_sparse(device, total_size, &binds, Arc::clone(&backings_arc))?;
        let mut any_late_mirror = false;
        let sparse_handle = {
            let mut buffers = self.buffers.lock();
            let sparse_handle = buffers.insert(buffer);
            self.lockfree_usage.init_handle(sparse_handle);
            let cur_epoch = device.mirror_epoch_fast();
            for &(_, backing_handle, backing_off, len) in backings_arc.iter() {
                if let Some(backing) = buffers.get_mut(backing_handle) {
                    backing
                        .sparse_alias_ranges
                        .push((sparse_handle, backing_off, len));
                    if let Some(shadow) = backing.host_shadow.as_mut() {
                        // Drop the host shadow copy once any range of the backing
                        // buffer is sparse-aliased so large sparse arenas never
                        // duplicate gigabytes of VRAM in host RAM, while keeping
                        // per-range `sparse_alias_ranges` for mirror/hoist paths.
                        shadow.bytes = Vec::new();
                        shadow.mark_all_stale();
                    }
                    backing.drop_sub_uploads(backing_off, len);
                    backing.drop_readback_snapshots(backing_off, len);
                    if backing.has_overlapping_mirror(cur_epoch, backing_off, len) {
                        any_late_mirror = true;
                    }
                }
            }
            sparse_handle
        };
        if any_late_mirror {
            if diag_rpe_bcp_enabled() {
                RPE_BCP_SPARSE.fetch_add(1, AtomicOrdering::Relaxed);
            }
            device.end_render_pass_reason(8);
        }
        Ok(sparse_handle)
    }

    /// Imports an aligned, committed host memory slice zero-copy via
    /// `VK_EXT_external_memory_host`, returning `BufferHandle::NULL` if unsupported.
    #[must_use]
    pub fn create_from_host_memory(
        &self,
        device: &VulkanDevice,
        host_ptr: usize,
        size: usize,
    ) -> BufferHandle {
        VulkanBuffer::from_host_memory(device, host_ptr, size).map_or(
            BufferHandle::NULL,
            |buffer| {
                let handle = self.buffers.lock().insert(buffer);
                self.lockfree_usage.init_handle(handle);
                handle
            },
        )
    }

    /// Returns `(mapped_ptr_addr, size, is_host_coherent)` for a persistently
    /// mapped, host-visible, non-sparse, non-BDA-exposed, non-GPU-target buffer
    /// (such as a `BufferAccess::STREAM` ring owned exclusively by a CPU ring
    /// updater), or `None` if direct mapped writes are not eligible.
    #[must_use]
    pub fn get_stream_mapped_ptr(&self, handle: BufferHandle) -> Option<(usize, usize, bool)> {
        let buffers = self.buffers.lock();
        let buf = buffers.get(handle)?;
        if buf.is_sparse()
            || buf.has_any_sparse_alias()
            || buf.bda_exposed
            || buf.is_gpu_target
            || buf.is_unmapped_vram()
            || !buf.is_host_coherent
        {
            return None;
        }
        let ptr = buf.allocation.as_ref()?.mapped_ptr()?;
        let size = buf.size;
        let coherent = buf.is_host_coherent;
        drop(buffers);
        Some((ptr.as_ptr() as usize, size, coherent))
    }

    /// Like [`Self::get_device_address`], returning `Some(addr)` whenever
    /// `handle` is present in the registry (even if `addr == 0`, e.g. when BDA
    /// is unsupported or the buffer has no device address), and `None` only if
    /// `handle` is absent.
    #[must_use]
    pub fn try_get_device_address(&self, handle: BufferHandle) -> Option<u64> {
        if handle == BufferHandle::NULL {
            return Some(0);
        }
        let dev = self.attached_device();
        let mirror_epoch = dev.as_ref().map_or(0, |d| d.mirror_epoch_fast());
        let bda_write_gen = dev.as_ref().map_or(0, |d| d.bda_write_gen_fast());
        let (addr, has_unseen_mirrors) = self.buffers.lock().get_mut(handle).map(|b| {
            if b.device_address != 0 {
                let is_new = !b.bda_exposed;
                if is_new {
                    b.bda_exposed = true;
                    // Shaders could not reach this buffer until now.
                    if let Some(shadow) = b.host_shadow.as_mut() {
                        shadow.bda_write_gen = bda_write_gen;
                    }
                }
                // Those of buffers that were exposed already are accounted for.
                let active = is_new && mirror_epoch != 0 && b.has_active_mirrors(mirror_epoch);
                (b.device_address, active)
            } else {
                (0, false)
            }
        })?;
        if let Some(device) = dev.filter(|_| has_unseen_mirrors) {
            // No shader has the old contents in its caches.
            device.set_has_bda_deferred_mirrors(true);
            publish_mirrors(&device, &MIRRORS_PUBLISHED_EXPOSED);
        }
        Some(addr)
    }

    /// Returns the 64-bit GPU device address (`VkDeviceAddress`) of `handle`,
    /// or `0` if unknown or unsupported.
    #[must_use]
    pub fn get_device_address(&self, handle: BufferHandle) -> u64 {
        self.try_get_device_address(handle).unwrap_or(0)
    }

    /// Write `data` at `offset` into the buffer `handle` refers to.
    ///
    /// If the target byte range `[offset, offset + data.len())` does not overlap
    /// any unretired GPU submission reference, writes directly to mapped memory (or
    /// queues a copy ahead of the active command buffer for VRAM)
    /// without breaking an open render pass. If only submitted command buffers use the
    /// range, a copy between them and the active one does the same. Only when the active
    /// command buffer uses it does this record an ordered GPU-side update onto it.
    #[allow(clippy::too_many_lines)]
    pub fn set_data(&self, handle: BufferHandle, offset: usize, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let dev = self.attached_device();
        self.set_data_with_device(dev.as_deref(), handle, offset, data);
    }

    /// Borrowed-device entry point for [`Self::set_data`] that avoids upgrading
    /// `Weak<VulkanDevice>` when the caller already holds `&VulkanDevice`.
    pub(crate) fn set_data_with_device(
        &self,
        dev: Option<&VulkanDevice>,
        handle: BufferHandle,
        offset: usize,
        data: &[u8],
    ) {
        self.set_data_inner(dev, handle, offset, data, UploadSource::Host);
    }

    /// [`Self::set_data_with_device`] for bytes that a guest engine wrote in between two
    /// draws.
    ///
    /// Bindings see them right away, but shaders that read the buffer through raw device
    /// addresses may miss them until [`publish_guest_writes`].
    pub(crate) fn set_data_engine(
        &self,
        dev: Option<&VulkanDevice>,
        handle: BufferHandle,
        offset: usize,
        data: &[u8],
    ) {
        self.set_data_inner(dev, handle, offset, data, UploadSource::GuestEngine);
    }

    /// [`Self::set_data_with_device`] for inline updates of a constant buffer.
    ///
    /// Shaders that read the buffer through raw device addresses may see the bytes from
    /// before until the guest invalidates its shader data cache.
    pub(crate) fn set_data_ubo_inline(
        &self,
        dev: Option<&VulkanDevice>,
        handle: BufferHandle,
        offset: usize,
        data: &[u8],
    ) {
        self.set_data_inner(dev, handle, offset, data, UploadSource::InlineUniform);
    }

    /// [`Self::set_data_with_device`] for bytes that the guest CPU wrote to its memory,
    /// rather than an engine in between two draws.
    ///
    /// Shaders the active command buffer already has may see them, so having read the
    /// buffer through raw device addresses does not keep the upload from going ahead of
    /// it.
    pub(crate) fn set_data_cpu_sync(
        &self,
        dev: Option<&VulkanDevice>,
        handle: BufferHandle,
        offset: usize,
        data: &[u8],
    ) {
        self.set_data_inner(dev, handle, offset, data, UploadSource::GuestCpu);
    }

    /// [`Self::set_data_cpu_sync`] for several `(offset, bytes)` spans in order, which
    /// takes the locks and staging memory once for all of them where it can.
    pub(crate) fn set_data_batch_cpu_sync(
        &self,
        dev: Option<&VulkanDevice>,
        handle: BufferHandle,
        spans: &[(i32, &[u8])],
    ) {
        if spans.is_empty() {
            return;
        }
        if spans.len() == 1 {
            let (offset, data) = spans[0];
            self.set_data_cpu_sync(dev, handle, usize::try_from(offset).unwrap_or(0), data);
            return;
        }
        // The order of ascending disjoint spans does not matter.
        let is_disjoint = spans.windows(2).all(|pair| {
            let off0 = usize::try_from(pair[0].0).unwrap_or(0);
            let off1 = usize::try_from(pair[1].0).unwrap_or(0);
            off0.saturating_add(pair[0].1.len()) <= off1
        });
        if let Some(device) = dev.filter(|_| is_disjoint) {
            let (used, mut fallback) = if spans.len() <= STACK_SPANS {
                let mut stack: [(usize, &[u8]); STACK_SPANS] = [(0, &[]); STACK_SPANS];
                for (dst, &(offset, data)) in stack.iter_mut().zip(spans.iter()) {
                    *dst = (usize::try_from(offset).unwrap_or(0), data);
                }
                self.set_unused_spans(device, handle, &stack[..spans.len()])
            } else {
                let heap: Vec<(usize, &[u8])> = spans
                    .iter()
                    .map(|&(offset, data)| (usize::try_from(offset).unwrap_or(0), data))
                    .collect();
                self.set_unused_spans(device, handle, &heap)
            };
            if !self.set_used_spans(device, handle, used.as_slice()) {
                fallback.extend_from_slice(used.as_slice());
            }
            for &(offset, data) in fallback.as_slice() {
                self.set_data_cpu_sync(dev, handle, offset, data);
            }
            return;
        }
        for &(offset, data) in spans {
            self.set_data_cpu_sync(dev, handle, usize::try_from(offset).unwrap_or(0), data);
        }
    }

    /// Write those of the disjoint `spans` that the active command buffer does not use
    /// yet, directly or ahead of it. Returns the ones that it does use, and those that there
    /// was no room for ahead of it.
    #[allow(clippy::too_many_lines)]
    fn set_unused_spans<'a>(
        &self,
        device: &VulkanDevice,
        handle: BufferHandle,
        spans: &[(usize, &'a [u8])],
    ) -> (SpanBuf<'a>, SpanBuf<'a>) {
        let t_prof =
            ryujinx_common::performance_counter::perf_prof::enabled().then(std::time::Instant::now);
        let current_sub = device.current_submission_id_fast();
        let mut retired = device.retired_submission_id_fast();
        if retired.saturating_add(1) < current_sub {
            // Direct writes are the cheapest ones.
            retired = device.reclaim_nonblocking_throttled();
        }
        let mut idle_vram = SpanBuf::new();
        let mut hoisted = SpanBuf::new();
        let mut used = SpanBuf::new();
        let mut refused = SpanBuf::new();
        let mut direct = 0u64;
        let mut vram_idle_count = 0u64;
        let mut refreshed = false;

        let mut buffers = self.buffers.lock();
        let raw = self.raw_writes_locked(&mut buffers, device);
        let Some(buffer) = buffers.get_mut(handle) else {
            return (used, refused);
        };
        buffer.has_cpu_write = true;
        buffer.last_cpu_write_sub = buffer.last_cpu_write_sub.max(current_sub);
        let is_unmapped_vram = buffer.is_unmapped_vram();
        let is_sparse = buffer.is_sparse();
        let last_bda_sub = device.last_bda_submission_fast();
        let is_bda_busy = buffer.bda_exposed && last_bda_sub > retired;
        let is_submitted_bda_busy =
            buffer.bda_exposed && device.last_submitted_bda_sub_fast() > retired;
        let bda_active_in_cur = last_bda_sub >= current_sub;
        let mut bda_direct_guard = None;
        let mut bda_direct_failed = false;
        for &(offset, data) in spans {
            let len = data.len().min(buffer.size.saturating_sub(offset));
            if len == 0 {
                continue;
            }
            let data = &data[..len];
            let range_in_use = buffer.is_range_in_use(retired, offset, len);
            let is_idle = !is_sparse && !is_bda_busy && !range_in_use;
            if is_idle {
                if is_unmapped_vram {
                    idle_vram.push((offset, data));
                } else {
                    buffer.drop_readback_snapshots(offset, len);
                    buffer.write_idle(Some(device), retired, offset, data);
                    direct += 1;
                }
                continue;
            }
            // Vulkan §6.9 Host Write Ordering: when only the not-yet-submitted
            // `current_sub` has BDA shaders (`last_submitted_bda_sub <= retired`),
            // host-mapped writes before `vkQueueSubmit` are visible to `current_sub`
            // without a staging hoist.
            if !is_unmapped_vram
                && !is_submitted_bda_busy
                && !bda_direct_failed
                && !range_in_use
                && buffer.can_direct_write_before_bda_submit(current_sub, retired, raw, offset, len)
            {
                if bda_direct_guard.is_none() {
                    bda_direct_guard = device.try_begin_bda_direct_write(retired);
                    if bda_direct_guard.is_none() {
                        bda_direct_failed = true;
                    }
                }
                if bda_direct_guard.is_some() {
                    buffer.drop_readback_snapshots(offset, len);
                    buffer.write_idle(Some(device), retired, offset, data);
                    direct += 1;
                    continue;
                }
            }
            let maybe_read_raw = bda_active_in_cur
                && (buffer.bda_exposed || buffer.has_sparse_alias_overlap(offset, len));
            if buffer.can_hoist_upload(current_sub, retired, raw, offset, len, maybe_read_raw, true)
            {
                hoisted.push((offset, data));
            } else {
                used.push((offset, data));
            }
        }
        // Release the direct-write guard BEFORE locking `device.recorder()`.
        drop(bda_direct_guard);
        let mut need_heavy_flush = false;
        if !idle_vram.is_empty() {
            let idle_slice = idle_vram.as_slice();
            let (queued, heavy) = {
                let mut rec = device.recorder();
                let q = rec.queue_idle_prologue_spans(device, buffer.handle(), idle_slice);
                (q, rec.needs_heavy_prologue_flush())
            };
            need_heavy_flush = heavy;
            if let Some(sub_id) = queued {
                let bda_write_gen = device.bda_write_gen_fast();
                buffer.canonical_gpu_update_sub = buffer.canonical_gpu_update_sub.max(sub_id);
                for &(offset, data) in idle_slice {
                    refreshed |= buffer.write_shadow(bda_write_gen, offset, data);
                    buffer.mark_gpu_update(sub_id, retired, offset, data);
                    buffer.mark_prologue_update(sub_id, retired, offset, data.len());
                }
                vram_idle_count = idle_slice.len() as u64;
            } else {
                refused.extend_from_slice(idle_slice);
            }
        }
        let mut hoisted_count = 0u64;
        if !hoisted.is_empty() {
            let hoisted_slice = hoisted.as_slice();
            let queued = device
                .recorder()
                .try_hoist_spans(device, buffer.handle(), hoisted_slice);
            if let Some(sub_id) = queued {
                let bda_write_gen = device.bda_write_gen_fast();
                for &(offset, data) in hoisted_slice {
                    refreshed |= buffer.write_shadow(bda_write_gen, offset, data);
                    buffer.note_hoisted_upload(sub_id, retired, raw, offset, data);
                }
                hoisted_count = hoisted_slice.len() as u64;
            } else {
                refused.extend_from_slice(hoisted_slice);
            }
        }
        drop(buffers);

        if need_heavy_flush {
            device.recorder().flush_heavy_prologue(device);
        }
        if refreshed {
            device.bump_mirror_bucket_gen(handle);
        }
        let handled = direct + vram_idle_count + hoisted_count;
        if diag_rpe_bcp_enabled() {
            if direct > 0 {
                SET_DATA_CPU_DIRECT.fetch_add(direct, AtomicOrdering::Relaxed);
            }
            if vram_idle_count > 0 {
                SET_DATA_VRAM_IDLE.fetch_add(vram_idle_count, AtomicOrdering::Relaxed);
            }
            if hoisted_count > 0 {
                SET_DATA_HOISTED.fetch_add(hoisted_count, AtomicOrdering::Relaxed);
            }
        }
        if let Some(t0) = t_prof.filter(|_| handled > 0) {
            ryujinx_common::performance_counter::perf_prof::record_vk_buf_set(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                false,
            );
        }
        (used, refused)
    }

    /// Write the disjoint, ascending `spans`, which the active command buffer uses, in order
    /// with its commands: all of them through mirrors, or else with one copy. That is what
    /// [`Self::set_data_cpu_sync`] does for each on its own.
    ///
    /// Returns `false` without having written any if they have to be written one by one.
    #[allow(clippy::too_many_lines)]
    fn set_used_spans(
        &self,
        device: &VulkanDevice,
        handle: BufferHandle,
        spans: &[(usize, &[u8])],
    ) -> bool {
        if spans.len() < 2 {
            return false;
        }
        let t_prof =
            ryujinx_common::performance_counter::perf_prof::enabled().then(std::time::Instant::now);
        let diag = diag_rpe_bcp_enabled();
        let retired = device.retired_submission_id_fast();
        let (vk_buf, exposure, no_carry, skip_carried_mirror, diag_range, diag_bda_only) = {
            let mut buffers = self.buffers.lock();
            let Some(buffer) = buffers.get_mut(handle) else {
                return true;
            };
            if buffer.is_sparse()
                || spans
                    .iter()
                    .any(|&(off, data)| buffer.has_sparse_alias_overlap(off, data.len()))
            {
                return false;
            }
            let mut diag_range = 0u64;
            let mut diag_bda_only = 0u64;
            if diag {
                for &(offset, data) in spans {
                    if buffer.is_range_in_use(retired, offset, data.len()) {
                        diag_range += 1;
                    } else {
                        diag_bda_only += 1;
                    }
                }
            }
            let vk_buf = buffer.handle();
            let bda_exposed = buffer.bda_exposed;
            let no_carry = self.disallows_carried_mirror(handle, buffer);
            let skip_carried_mirror = no_carry && !device.in_render_pass_fast();
            drop(buffers);
            let exposure = if bda_exposed {
                MirrorExposure::Raw
            } else {
                MirrorExposure::Bindings
            };
            (
                vk_buf,
                exposure,
                no_carry,
                skip_carried_mirror,
                diag_range,
                diag_bda_only,
            )
        };

        // Read ahead of the uploads, so that raw writes racing with them count as newer.
        let raw_gen = device.bda_write_gen_fast();
        let mirrored = if skip_carried_mirror {
            None
        } else {
            device
                .recorder()
                .try_alloc_mirror_uploads(device, vk_buf, spans, exposure, no_carry)
        };
        let is_mirrored = mirrored.is_some();
        if let Some((sub_id, mirrors, cur_epoch)) = mirrored {
            if diag {
                if diag_range > 0 {
                    SET_DATA_GPU_RANGE.fetch_add(diag_range, AtomicOrdering::Relaxed);
                }
                if diag_bda_only > 0 {
                    SET_DATA_GPU_BDA_ONLY.fetch_add(diag_bda_only, AtomicOrdering::Relaxed);
                }
                RPE_BUF_MIRROR_OK.fetch_add(mirrors.len() as u64, AtomicOrdering::Relaxed);
            }
            let mut newly_exposed = false;
            let mut buffers = self.buffers.lock();
            let raw = self.raw_writes_locked(&mut buffers, device);
            if let Some(buffer) = buffers.get_mut(handle) {
                let is_unmapped_vram = buffer.is_unmapped_vram();
                let bda_write_gen = device.bda_write_gen_fast();
                newly_exposed = buffer.bda_exposed && matches!(exposure, MirrorExposure::Bindings);
                for (&(offset, data), &mirror) in spans.iter().zip(&mirrors) {
                    if is_unmapped_vram {
                        let _ = buffer.write_shadow(bda_write_gen, offset, data);
                    }
                    buffer.update_shadow_pages_for_gpu_write(retired, raw, offset, data);
                    buffer.record_mirror(
                        cur_epoch,
                        offset,
                        data.len(),
                        mirror.stg_buf,
                        mirror.stg_off,
                    );
                    buffer.mark_gpu_update(sub_id, retired, offset, data);
                    buffer.retain_sub_upload(sub_id, raw_gen, mirror);
                    buffer.mark_range_used(sub_id, retired, offset, data.len());
                }
            }
            drop(buffers);
            if newly_exposed {
                // `get_device_address` was called meanwhile, and saw no mirror.
                device.set_has_bda_deferred_mirrors(true);
                publish_mirrors(device, &MIRRORS_PUBLISHED_EXPOSED);
            }
            device.bump_mirror_bucket_gen(handle);
        } else {
            let had_open_rp = diag && device.recorder().has_active_render_pass();
            let Some((sub_id, uploads)) = Self::record_gpu_buffer_updates(device, vk_buf, spans)
            else {
                return false;
            };
            if diag {
                if diag_range > 0 {
                    SET_DATA_GPU_RANGE.fetch_add(diag_range, AtomicOrdering::Relaxed);
                }
                if diag_bda_only > 0 {
                    SET_DATA_GPU_BDA_ONLY.fetch_add(diag_bda_only, AtomicOrdering::Relaxed);
                }
                if had_open_rp {
                    let bytes: usize = spans.iter().map(|(_, data)| data.len()).sum();
                    RPE_BUF_BREAK_BYTES.fetch_add(bytes as u64, AtomicOrdering::Relaxed);
                    RPE_BUF_BREAK_STG.fetch_add(1, AtomicOrdering::Relaxed);
                }
            }
            let mut refreshed = false;
            let mut buffers = self.buffers.lock();
            let raw = self.raw_writes_locked(&mut buffers, device);
            if let Some(buffer) = buffers.get_mut(handle) {
                let is_unmapped_vram = buffer.is_unmapped_vram();
                let bda_write_gen = device.bda_write_gen_fast();
                buffer.canonical_gpu_update_sub = buffer.canonical_gpu_update_sub.max(sub_id);
                buffer.main_update_sub = buffer.main_update_sub.max(sub_id);
                for (&(offset, data), &upload) in spans.iter().zip(&uploads) {
                    if is_unmapped_vram {
                        refreshed |= buffer.write_shadow(bda_write_gen, offset, data);
                    }
                    buffer.update_shadow_pages_for_canonical_copy(retired, raw, offset, data);
                    buffer.mark_gpu_update(sub_id, retired, offset, data);
                    // Storage bindings already resolved for this submission may write the
                    // range again without that being noted.
                    if !buffer.is_gpu_written_in(sub_id, retired, offset, data.len()) {
                        buffer.retain_sub_upload(sub_id, raw_gen, upload);
                    }
                    buffer.mark_range_used(sub_id, retired, offset, data.len());
                }
            }
            drop(buffers);
            if refreshed {
                device.bump_mirror_bucket_gen(handle);
            }
        }
        if let Some(t0) = t_prof {
            ryujinx_common::performance_counter::perf_prof::record_vk_buf_set(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                !is_mirrored,
            );
        }
        true
    }

    #[allow(clippy::too_many_lines)]
    fn set_data_inner(
        &self,
        dev: Option<&VulkanDevice>,
        handle: BufferHandle,
        offset: usize,
        data: &[u8],
        source: UploadSource,
    ) {
        struct InUseUpload {
            vk_buf: vk::Buffer,
            len: usize,
            eff_sub: u64,
            covered_in_current: bool,
            mirror_code: u8,
            exposure: MirrorExposure,
            hoistable: bool,
            is_bda_only: bool,
        }
        if data.is_empty() {
            return;
        }
        let t_prof =
            ryujinx_common::performance_counter::perf_prof::enabled().then(std::time::Instant::now);
        let (current_sub, retired) = dev.map_or((0, u64::MAX), |d| {
            (
                d.current_submission_id_fast(),
                d.retired_submission_id_fast(),
            )
        });
        let mut need_heavy_flush = false;
        let (in_use_info, refreshed, completed_inline, inline_mirror_exposure) = {
            let mut buffers = self.buffers.lock();
            let clean_idle_done = {
                let Some(buffer) = buffers.get_mut(handle) else {
                    return;
                };
                let end = offset.saturating_add(data.len()).min(buffer.size);
                if offset >= end {
                    return;
                }
                if buffer.is_clean_idle_mapped(retired) {
                    let len = end - offset;
                    buffer.has_cpu_write = true;
                    buffer.last_cpu_write_sub = buffer.last_cpu_write_sub.max(current_sub);
                    if diag_rpe_bcp_enabled() {
                        SET_DATA_CPU_DIRECT.fetch_add(1, AtomicOrdering::Relaxed);
                    }
                    buffer.write_idle(dev, retired, offset, &data[..len]);
                    true
                } else {
                    false
                }
            };
            if clean_idle_done {
                drop(buffers);
                if let Some(t0) = t_prof {
                    ryujinx_common::performance_counter::perf_prof::record_vk_buf_set(
                        u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                        false,
                    );
                }
                return;
            }
            let raw = dev.map_or_else(RawWrites::default, |d| {
                self.raw_writes_locked(&mut buffers, d)
            });
            let Some(buffer) = buffers.get_mut(handle) else {
                return;
            };
            let end = offset.saturating_add(data.len()).min(buffer.size);
            if offset >= end {
                return;
            }
            let len = end - offset;
            let sparse_aliased = buffer.has_sparse_alias_overlap(offset, len);
            buffer.has_cpu_write = true;
            buffer.last_cpu_write_sub = buffer.last_cpu_write_sub.max(current_sub);
            buffer.drop_readback_snapshots(offset, len);
            let is_unmapped_vram = buffer.is_unmapped_vram();
            let refreshed = if is_unmapped_vram {
                let bda_write_gen = dev.map_or(0, VulkanDevice::bda_write_gen_fast);
                buffer.write_shadow(bda_write_gen, offset, &data[..len])
            } else {
                false
            };
            let bda_exposed = buffer.bda_exposed;
            let last_bda_sub = if bda_exposed {
                dev.map_or(0, VulkanDevice::last_bda_submission_fast)
            } else {
                0
            };
            let bda_active_sub = if last_bda_sub > retired {
                last_bda_sub
            } else {
                0
            };
            let diag_sd = diag_rpe_bcp_enabled();
            let compute_exposure = |is_gpu_target: bool| {
                if !bda_exposed {
                    MirrorExposure::Bindings
                } else if source == UploadSource::InlineUniform
                    && !is_gpu_target
                    && !is_bda_ubo_strict()
                {
                    MirrorExposure::RawAfterInvalidate
                } else {
                    MirrorExposure::Raw
                }
            };
            let mut completed_inline = false;
            let mut inline_mirror_exposure = None;
            let res = if buffer.is_sparse() {
                if diag_sd {
                    SET_DATA_GPU_SPARSE.fetch_add(1, AtomicOrdering::Relaxed);
                }
                let exposure = compute_exposure(buffer.is_gpu_target);
                Some(InUseUpload {
                    vk_buf: buffer.handle(),
                    len,
                    eff_sub: current_sub,
                    covered_in_current: false,
                    mirror_code: 3,
                    exposure,
                    hoistable: false,
                    is_bda_only: false,
                })
            } else if let Some((max_sub, covered_in_current)) =
                buffer.range_in_use_state(retired, current_sub, offset, len)
            {
                if diag_sd {
                    SET_DATA_GPU_RANGE.fetch_add(1, AtomicOrdering::Relaxed);
                }
                let maybe_read_raw = (bda_exposed || sparse_aliased)
                    && dev.is_some_and(|d| d.last_bda_submission_fast() >= current_sub);
                let is_cpu_sync = source == UploadSource::GuestCpu;
                let may_direct_after_reclaim = is_cpu_sync
                    && dev.is_some()
                    && !is_unmapped_vram
                    && buffer.is_unwritten_by_gpu_since_prologue(
                        current_sub,
                        retired,
                        raw,
                        offset,
                        len,
                    );
                let hoistable = buffer.can_hoist_upload(
                    current_sub,
                    retired,
                    raw,
                    offset,
                    len,
                    maybe_read_raw,
                    is_cpu_sync,
                );
                let last_submitted_bda_sub = if bda_exposed {
                    dev.map_or(0, VulkanDevice::last_submitted_bda_sub_fast)
                } else {
                    0
                };
                let eff_bda_sub = if may_direct_after_reclaim {
                    last_submitted_bda_sub.max(if bda_exposed { raw.last_sub } else { 0 })
                } else {
                    bda_active_sub
                };
                let eff_sub = max_sub.max(eff_bda_sub);
                let no_carry = self.disallows_carried_mirror(handle, buffer);
                let disallow_carried_mirror =
                    no_carry && dev.is_some_and(|d| !d.in_render_pass_fast());
                let mirror_code = if len > 1_048_576 {
                    1u8
                } else if sparse_aliased {
                    3u8
                } else if disallow_carried_mirror {
                    5u8
                } else {
                    0u8
                };
                let exposure = compute_exposure(buffer.is_gpu_target);
                let slice = &data[..len];
                // When the active CB already references this range (`eff_sub >= current_sub`),
                // fence polling cannot retire it. Collapse the hoist or mirror upload
                // directly under the existing `buffers` lock (`buffers -> recorder` order),
                // avoiding both fence polling and a second `buffers` lock on the hot path.
                let mut done = false;
                if let Some(device) = dev.filter(|_| eff_sub >= current_sub) {
                    if hoistable
                        && Self::try_hoist_upload_locked(
                            device, buffer, raw, offset, slice, retired,
                        )
                    {
                        done = true;
                    } else if mirror_code == 0
                        && Self::try_mirror_upload_locked(
                            device,
                            buffer,
                            raw,
                            offset,
                            slice,
                            retired,
                            current_sub,
                            covered_in_current,
                            exposure,
                            no_carry,
                        )
                    {
                        inline_mirror_exposure = Some(exposure);
                        done = true;
                    }
                }
                if done {
                    completed_inline = true;
                    None
                } else {
                    Some(InUseUpload {
                        vk_buf: buffer.handle(),
                        len,
                        eff_sub,
                        covered_in_current,
                        mirror_code,
                        exposure,
                        hoistable,
                        is_bda_only: false,
                    })
                }
            } else if bda_active_sub > 0 {
                let is_cpu_sync = source == UploadSource::GuestCpu;
                let last_submitted_bda_sub =
                    dev.map_or(0, VulkanDevice::last_submitted_bda_sub_fast);
                let can_direct_before_bda = is_cpu_sync
                    && dev.is_some()
                    && last_submitted_bda_sub <= retired
                    && buffer.can_direct_write_before_bda_submit(
                        current_sub,
                        retired,
                        raw,
                        offset,
                        len,
                    );
                // Vulkan §6.9 Host Write Ordering: when only the not-yet-submitted
                // `current_sub` has BDA draws (`last_submitted_bda_sub <= retired`),
                // guest CPU syncs can write host-mapped memory directly before
                // `vkQueueSubmit`, skipping staging, hoist copies, and extra locks.
                let mut direct_done = false;
                if can_direct_before_bda {
                    if let Some(device) = dev {
                        if let Some(bda_guard) = device.try_begin_bda_direct_write(retired) {
                            if diag_sd {
                                SET_DATA_CPU_DIRECT.fetch_add(1, AtomicOrdering::Relaxed);
                            }
                            buffer.write_idle(dev, retired, offset, &data[..len]);
                            drop(bda_guard);
                            direct_done = true;
                        }
                    }
                }
                if direct_done {
                    None
                } else {
                    let maybe_read_raw =
                        dev.is_some_and(|d| d.last_bda_submission_fast() >= current_sub);
                    let may_direct_after_reclaim = is_cpu_sync
                        && dev.is_some()
                        && !is_unmapped_vram
                        && buffer.is_unwritten_by_gpu_since_prologue(
                            current_sub,
                            retired,
                            raw,
                            offset,
                            len,
                        );
                    let hoistable = buffer.can_hoist_upload(
                        current_sub,
                        retired,
                        raw,
                        offset,
                        len,
                        maybe_read_raw,
                        is_cpu_sync,
                    );
                    let poll_sub = if may_direct_after_reclaim {
                        last_submitted_bda_sub
                            .max(if bda_exposed { raw.last_sub } else { 0 })
                            .max(1)
                    } else {
                        bda_active_sub
                    };
                    let no_carry = self.disallows_carried_mirror(handle, buffer);
                    let disallow_carried_mirror =
                        no_carry && dev.is_some_and(|d| !d.in_render_pass_fast());
                    let mirror_code = if len > 1_048_576 {
                        1u8
                    } else if sparse_aliased {
                        3u8
                    } else if disallow_carried_mirror {
                        5u8
                    } else {
                        0u8
                    };
                    let exposure = compute_exposure(buffer.is_gpu_target);
                    let slice = &data[..len];
                    let mut done = false;
                    if let Some(device) = dev.filter(|_| poll_sub >= current_sub) {
                        if hoistable
                            && Self::try_hoist_upload_locked(
                                device, buffer, raw, offset, slice, retired,
                            )
                        {
                            done = true;
                        } else if mirror_code == 0
                            && Self::try_mirror_upload_locked(
                                device,
                                buffer,
                                raw,
                                offset,
                                slice,
                                retired,
                                current_sub,
                                false,
                                exposure,
                                no_carry,
                            )
                        {
                            if diag_sd {
                                SET_DATA_GPU_BDA_ONLY.fetch_add(1, AtomicOrdering::Relaxed);
                            }
                            inline_mirror_exposure = Some(exposure);
                            done = true;
                        }
                    }
                    if done {
                        completed_inline = true;
                        None
                    } else {
                        Some(InUseUpload {
                            vk_buf: buffer.handle(),
                            len,
                            eff_sub: poll_sub,
                            covered_in_current: false,
                            mirror_code,
                            exposure,
                            hoistable,
                            is_bda_only: true,
                        })
                    }
                }
            } else if is_unmapped_vram {
                if diag_sd {
                    SET_DATA_VRAM_IDLE.fetch_add(1, AtomicOrdering::Relaxed);
                }
                if let Some(device) = dev {
                    need_heavy_flush = Self::upload_idle_vram_locked(
                        device,
                        buffer,
                        offset,
                        &data[..len],
                        retired,
                    );
                }
                completed_inline = true;
                None
            } else {
                if diag_sd {
                    SET_DATA_CPU_DIRECT.fetch_add(1, AtomicOrdering::Relaxed);
                }
                buffer.write_idle(dev, retired, offset, &data[..len]);
                drop(buffers);
                if let Some(t0) = t_prof {
                    ryujinx_common::performance_counter::perf_prof::record_vk_buf_set(
                        u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                        false,
                    );
                }
                return;
            };
            drop(buffers);
            (res, refreshed, completed_inline, inline_mirror_exposure)
        };
        if let Some(device) = dev {
            if let Some(exp) = inline_mirror_exposure {
                if matches!(exp, MirrorExposure::Raw) && source == UploadSource::Host {
                    publish_mirrors(device, &MIRRORS_PUBLISHED_HOST);
                }
                device.bump_mirror_bucket_gen(handle);
            } else if refreshed {
                device.bump_mirror_bucket_gen(handle);
            }
            if completed_inline {
                if need_heavy_flush {
                    device.recorder().flush_heavy_prologue(device);
                }
                if let Some(t0) = t_prof {
                    ryujinx_common::performance_counter::perf_prof::record_vk_buf_set(
                        u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                        false,
                    );
                }
                return;
            }
        }

        if let (
            Some(InUseUpload {
                vk_buf,
                len,
                eff_sub,
                covered_in_current,
                mirror_code,
                exposure,
                hoistable,
                is_bda_only,
            }),
            Some(device),
        ) = (in_use_info, dev)
        {
            let slice = &data[..len];
            // Poll fences ONLY on the slow path where every referencing
            // submission is already submitted (`eff_sub < current_sub`);
            // ranges referenced by the still-recording CB (`eff_sub >= current_sub`)
            // cannot have retired yet and already tried inline hoist/mirror
            // under Lock #1.
            let new_retired = if eff_sub < current_sub {
                let polled = device.reclaim_nonblocking_throttled();
                let can_mirror = mirror_code == 0;
                if polled > retired || hoistable || can_mirror {
                    let mut post_heavy_flush = false;
                    let mut finished = false;
                    let mut hoisted_ok = false;
                    let mut mirrored_ok = false;
                    let mut newly_exposed = false;
                    {
                        let mut buffers = self.buffers.lock();
                        let raw = self.raw_writes_locked(&mut buffers, device);
                        if let Some(buffer) = buffers.get_mut(handle) {
                            if polled > retired {
                                let bda_still_busy = buffer.bda_exposed
                                    && device.last_bda_submission_fast() > polled;
                                let range_in_use = buffer.is_range_in_use(polled, offset, len);
                                if !bda_still_busy && !range_in_use {
                                    if buffer.is_unmapped_vram() {
                                        post_heavy_flush = Self::upload_idle_vram_locked(
                                            device, buffer, offset, slice, polled,
                                        );
                                    } else {
                                        if is_bda_only && diag_rpe_bcp_enabled() {
                                            SET_DATA_CPU_DIRECT
                                                .fetch_add(1, AtomicOrdering::Relaxed);
                                        }
                                        buffer.write_idle(Some(device), polled, offset, slice);
                                    }
                                    finished = true;
                                } else if source == UploadSource::GuestCpu
                                    && !range_in_use
                                    && device.last_submitted_bda_sub_fast() <= polled
                                {
                                    let cur_sub_now = device.current_submission_id_fast();
                                    if buffer.can_direct_write_before_bda_submit(
                                        cur_sub_now,
                                        polled,
                                        raw,
                                        offset,
                                        len,
                                    ) {
                                        if let Some(bda_guard) =
                                            device.try_begin_bda_direct_write(polled)
                                        {
                                            if diag_rpe_bcp_enabled() {
                                                SET_DATA_CPU_DIRECT
                                                    .fetch_add(1, AtomicOrdering::Relaxed);
                                            }
                                            buffer.write_idle(Some(device), polled, offset, slice);
                                            drop(bda_guard);
                                            finished = true;
                                        }
                                    }
                                }
                            }
                            if !finished {
                                if hoistable
                                    && Self::try_hoist_upload_locked(
                                        device, buffer, raw, offset, slice, polled,
                                    )
                                {
                                    hoisted_ok = true;
                                } else if can_mirror {
                                    let no_carry = self.disallows_carried_mirror(handle, buffer);
                                    if !no_carry || device.in_render_pass_fast() {
                                        newly_exposed = buffer.bda_exposed
                                            && matches!(exposure, MirrorExposure::Bindings);
                                        mirrored_ok = Self::try_mirror_upload_locked(
                                            device,
                                            buffer,
                                            raw,
                                            offset,
                                            slice,
                                            polled,
                                            current_sub,
                                            covered_in_current,
                                            exposure,
                                            no_carry,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    if post_heavy_flush {
                        device.recorder().flush_heavy_prologue(device);
                    }
                    if mirrored_ok {
                        if is_bda_only && diag_rpe_bcp_enabled() {
                            SET_DATA_GPU_BDA_ONLY.fetch_add(1, AtomicOrdering::Relaxed);
                        }
                        if newly_exposed {
                            device.set_has_bda_deferred_mirrors(true);
                            publish_mirrors(device, &MIRRORS_PUBLISHED_EXPOSED);
                        } else if matches!(exposure, MirrorExposure::Raw)
                            && source == UploadSource::Host
                        {
                            publish_mirrors(device, &MIRRORS_PUBLISHED_HOST);
                        }
                        device.bump_mirror_bucket_gen(handle);
                    }
                    if finished || hoisted_ok || mirrored_ok {
                        if let Some(t0) = t_prof {
                            ryujinx_common::performance_counter::perf_prof::record_vk_buf_set(
                                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                false,
                            );
                        }
                        return;
                    }
                }
                polled
            } else {
                retired
            };

            if is_bda_only && diag_rpe_bcp_enabled() {
                SET_DATA_GPU_BDA_ONLY.fetch_add(1, AtomicOrdering::Relaxed);
            }
            // Read ahead of the upload, so that raw writes racing with it count as newer.
            let raw_gen = device.bda_write_gen_fast();
            if diag_rpe_bcp_enabled() && device.recorder().has_active_render_pass() {
                RPE_BUF_BREAK_BYTES.fetch_add(len as u64, AtomicOrdering::Relaxed);
                match mirror_code {
                    1 => RPE_BUF_BREAK_BIG.fetch_add(1, AtomicOrdering::Relaxed),
                    2 => RPE_BUF_BREAK_QUAD.fetch_add(1, AtomicOrdering::Relaxed),
                    3 => RPE_BUF_BREAK_SPARSE.fetch_add(1, AtomicOrdering::Relaxed),
                    4 => RPE_BUF_BREAK_GPU_WR.fetch_add(1, AtomicOrdering::Relaxed),
                    _ => RPE_BUF_BREAK_STG.fetch_add(1, AtomicOrdering::Relaxed),
                };
            }

            let upload = Self::record_gpu_buffer_update(device, vk_buf, offset as u64, slice);
            if let Some(RecordedUpload { sub_id, staging }) = upload {
                let mut buffers = self.buffers.lock();
                let raw = self.raw_writes_locked(&mut buffers, device);
                let backings = if let Some(buffer) = buffers.get_mut(handle) {
                    buffer.update_shadow_pages_for_canonical_copy(new_retired, raw, offset, slice);
                    buffer.canonical_gpu_update_sub = buffer.canonical_gpu_update_sub.max(sub_id);
                    buffer.main_update_sub = buffer.main_update_sub.max(sub_id);
                    buffer.mark_gpu_update(sub_id, new_retired, offset, slice);
                    if let Some((stg_buf, stg_off)) = staging {
                        // Storage bindings already resolved for this submission may write
                        // the range again without that being noted.
                        if !buffer.is_gpu_written_in(sub_id, new_retired, offset, len) {
                            let upload = MirrorSlice {
                                offset,
                                len,
                                stg_buf,
                                stg_off,
                            };
                            buffer.retain_sub_upload(sub_id, raw_gen, upload);
                        }
                    }
                    if !(covered_in_current && sub_id == current_sub) {
                        buffer.mark_range_used(sub_id, new_retired, offset, len);
                    }
                    buffer.sparse_backings.clone()
                } else {
                    None
                };
                if let Some(backings) = backings {
                    buffers.propagate_sparse(
                        &backings,
                        sub_id,
                        new_retired,
                        offset,
                        len,
                        true,
                        true,
                    );
                }
            }
            if let Some(t0) = t_prof {
                ryujinx_common::performance_counter::perf_prof::record_vk_buf_set(
                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    true,
                );
            }
        } else if let Some(t0) = t_prof {
            ryujinx_common::performance_counter::perf_prof::record_vk_buf_set(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                false,
            );
        }
    }

    /// Queue a prologue upload for an idle unmapped VRAM buffer while already
    /// holding `self.buffers` (`buffers -> recorder` lock order). Returns `true`
    /// when the caller must invoke `device.recorder().flush_heavy_prologue(device)`
    /// AFTER dropping `self.buffers`.
    fn upload_idle_vram_locked(
        device: &VulkanDevice,
        buffer: &mut VulkanBuffer,
        offset: usize,
        data: &[u8],
        retired: u64,
    ) -> bool {
        let (queued, need_heavy_flush) = {
            let mut rec = device.recorder();
            let q = rec.queue_prologue_upload(device, buffer.handle(), offset as u64, data);
            (q, rec.needs_heavy_prologue_flush())
        };
        match queued {
            Ok(sub_id) => {
                buffer.canonical_gpu_update_sub = buffer.canonical_gpu_update_sub.max(sub_id);
                buffer.mark_gpu_update(sub_id, retired, offset, data);
                buffer.mark_prologue_update(sub_id, retired, offset, data.len());
                need_heavy_flush
            }
            Err(err) => {
                tracing::error!(%err, len = data.len(), "VRAM buffer upload failed");
                false
            }
        }
    }

    /// Upload `data` between all earlier submissions and the active command buffer
    /// while holding `self.buffers` (`buffers -> recorder` lock order). Returns
    /// `false` if there is no prologue room left.
    fn try_hoist_upload_locked(
        device: &VulkanDevice,
        buffer: &mut VulkanBuffer,
        raw: RawWrites,
        offset: usize,
        data: &[u8],
        retired: u64,
    ) -> bool {
        let queued =
            device
                .recorder()
                .try_hoist_upload(device, buffer.handle(), offset as u64, data);
        let Some(sub_id) = queued else {
            return false;
        };
        buffer.note_hoisted_upload(sub_id, retired, raw, offset, data);
        if diag_rpe_bcp_enabled() {
            SET_DATA_HOISTED.fetch_add(1, AtomicOrdering::Relaxed);
        }
        true
    }

    /// Allocate a mid-pass staging mirror and record it on `buffer` while holding
    /// `self.buffers` (`buffers -> recorder` lock order). Returns `true` when
    /// mirrored; caller is responsible for publishing mirrors and bumping the
    /// mirror bucket generation after dropping `self.buffers`.
    #[allow(clippy::too_many_arguments)]
    fn try_mirror_upload_locked(
        device: &VulkanDevice,
        buffer: &mut VulkanBuffer,
        raw: RawWrites,
        offset: usize,
        data: &[u8],
        retired: u64,
        current_sub: u64,
        covered_in_current: bool,
        exposure: MirrorExposure,
        no_carry: bool,
    ) -> bool {
        let raw_gen = device.bda_write_gen_fast();
        let mirror = device.recorder().try_alloc_mirror_upload(
            device,
            buffer.handle(),
            offset as u64,
            data,
            exposure,
            no_carry,
        );
        let Some((sub_id, stg_buf, stg_off, _stg_ptr, cur_epoch)) = mirror else {
            return false;
        };
        if diag_rpe_bcp_enabled() {
            RPE_BUF_MIRROR_OK.fetch_add(1, AtomicOrdering::Relaxed);
        }
        buffer.update_shadow_pages_for_gpu_write(retired, raw, offset, data);
        buffer.record_mirror(cur_epoch, offset, data.len(), stg_buf, stg_off);
        buffer.mark_gpu_update(sub_id, retired, offset, data);
        let upload = MirrorSlice {
            offset,
            len: data.len(),
            stg_buf,
            stg_off,
        };
        buffer.retain_sub_upload(sub_id, raw_gen, upload);
        if !(covered_in_current && sub_id == current_sub) {
            buffer.mark_range_used(sub_id, retired, offset, data.len());
        }
        true
    }

    /// Zero-copy direct read for `is_host_cached` UMA buffers (both direct
    /// buffers and sparse virtual buffers whose overlapping backings are all
    /// persistently mapped `is_host_cached` memory): waits only for
    /// `last_write_sub` and reads mapped memory directly without allocating a
    /// staging buffer or issuing a GPU copy.
    #[allow(clippy::significant_drop_tightening)]
    fn try_read_host_cached_direct(
        &self,
        device: &VulkanDevice,
        handle: BufferHandle,
        offset: usize,
        len: usize,
    ) -> Option<Vec<u8>> {
        if len == 0 {
            return Some(Vec::new());
        }
        let end = offset.checked_add(len)?;
        let retired_fast = device.retired_submission_id_fast();
        let cur_epoch = device.mirror_epoch_fast();
        let (last_write_sub, has_mirrors, is_sparse_direct) = {
            let mut buffers = self.buffers.lock();
            // CPU reads only depend on GPU *writes* through raw BDA pointers,
            // never on read-only BDA draws/dispatches (`last_bda_submission`).
            let last_bda_write_sub = self.raw_writes_locked(&mut buffers, device).last_sub;
            let buf = buffers.get_mut(handle)?;
            if buf.is_sparse() {
                let backings = buf.sparse_backings.clone()?;
                let mut max_sub = buf
                    .real_gpu_written_sub_for_range(retired_fast, offset, len)
                    .max(buf.storage_write_sub_for_range(retired_fast, offset, len))
                    .max(buf.gpu_update_sub_for_range(retired_fast, offset, len));
                if buf.bda_exposed && last_bda_write_sub > retired_fast {
                    max_sub = max_sub.max(last_bda_write_sub);
                }
                let mut any_m = false;
                let mut covered = offset;
                for &(span_v_off, backing_handle, backing_off, span_size) in backings.iter() {
                    let span_v_end = span_v_off.saturating_add(span_size);
                    if span_v_end <= covered {
                        continue;
                    }
                    if span_v_off > covered {
                        return None;
                    }
                    let ov_e = end.min(span_v_end);
                    let ov_len = ov_e - covered;
                    let b_off = backing_off.saturating_add(covered - span_v_off);
                    let b = buffers.get_mut(backing_handle)?;
                    if !b.is_host_cached
                        || b.allocation
                            .as_ref()
                            .and_then(Allocation::mapped_ptr)
                            .is_none()
                        || b_off.saturating_add(ov_len) > b.size
                    {
                        return None;
                    }
                    any_m |= b.has_overlapping_mirror(cur_epoch, b_off, ov_len);
                    max_sub = max_sub
                        .max(b.real_gpu_written_sub_for_range(retired_fast, b_off, ov_len))
                        .max(b.storage_write_sub_for_range(retired_fast, b_off, ov_len))
                        .max(b.gpu_update_sub_for_range(retired_fast, b_off, ov_len));
                    if b.bda_exposed && last_bda_write_sub > retired_fast {
                        max_sub = max_sub.max(last_bda_write_sub);
                    }
                    covered = ov_e;
                    if covered >= end {
                        break;
                    }
                }
                if covered < end {
                    return None;
                }
                (max_sub, any_m, true)
            } else {
                if !buf.is_host_cached
                    || buf
                        .allocation
                        .as_ref()
                        .and_then(Allocation::mapped_ptr)
                        .is_none()
                    || end > buf.size
                {
                    return None;
                }
                let has_m = buf.has_overlapping_mirror(cur_epoch, offset, len);
                let mut sub = buf
                    .real_gpu_written_sub_for_range(retired_fast, offset, len)
                    .max(buf.storage_write_sub_for_range(retired_fast, offset, len))
                    .max(buf.gpu_update_sub_for_range(retired_fast, offset, len));
                if buf.bda_exposed && last_bda_write_sub > retired_fast {
                    sub = sub.max(last_bda_write_sub);
                }
                (sub, has_m, false)
            }
        };
        if has_mirrors {
            device.end_render_pass_reason(8);
        }
        if last_write_sub > 0 {
            let mut retired = retired_fast;
            if last_write_sub > retired {
                retired = device.reclaim_nonblocking();
            }
            if last_write_sub > retired {
                if last_write_sub < device.current_submission_id_fast() {
                    let _ = device.wait_submission(last_write_sub);
                } else {
                    let _ = device.wait_or_flush_submission(last_write_sub);
                }
            }
        }
        let gate = self.mapping_gate.read();
        let buffers = self.buffers.lock();
        let buf = buffers.get(handle)?;
        if !is_sparse_direct {
            let span = buf.readable_span(Some(device), &gate, offset, len)?;
            drop(buffers);
            return Some(span.to_vec());
        }
        let backings = buf.sparse_backings.as_ref()?;
        let mut spans = Vec::new();
        let mut covered = offset;
        for &(span_v_off, backing_handle, backing_off, span_size) in backings.iter() {
            let span_v_end = span_v_off.saturating_add(span_size);
            if span_v_end <= covered {
                continue;
            }
            if span_v_off > covered {
                return None;
            }
            let ov_e = end.min(span_v_end);
            let ov_len = ov_e - covered;
            let b_off = backing_off.saturating_add(covered - span_v_off);
            let span =
                buffers
                    .get(backing_handle)?
                    .readable_span(Some(device), &gate, b_off, ov_len)?;
            if span.len < ov_len {
                return None;
            }
            spans.push(span);
            covered = ov_e;
            if covered >= end {
                break;
            }
        }
        drop(buffers);
        if covered != end {
            return None;
        }
        let mut out = Vec::with_capacity(len);
        for span in &spans {
            span.append_to(&mut out);
        }
        Some(out)
    }

    /// Read `size` bytes at `offset` of a buffer without a CPU mapping. GPU writes
    /// the caller depends on must have retired.
    fn read_unmapped(
        &self,
        device: &VulkanDevice,
        handle: BufferHandle,
        offset: usize,
        size: usize,
    ) -> Vec<u8> {
        let _gate = self.readback_gate.read();
        let (vk_buf, len, is_sparse) = {
            let Some(res) = self.buffers.lock().get(handle).map(|buffer| {
                let end = offset.saturating_add(size).min(buffer.size);
                (
                    buffer.handle(),
                    end.saturating_sub(offset),
                    buffer.is_sparse(),
                )
            }) else {
                return Vec::new();
            };
            res
        };
        if let Some(direct) = self.try_read_host_cached_direct(device, handle, offset, len) {
            return direct;
        }
        if is_sparse {
            return Self::read_via_staging(device, vk_buf, offset, len);
        }
        let mut bytes = self
            .read_retired_snapshot(device, handle, offset, len)
            .or_else(|| device.read_retired_buffer(vk_buf, offset, len).ok())
            .unwrap_or_else(|| Self::read_via_staging(device, vk_buf, offset, len));
        // CPU writes still queued for the GPU are newer than what it returned.
        let bda_write_gen = device.bda_write_gen_fast();
        if let Some(shadow) = self
            .buffers
            .lock()
            .get_mut(handle)
            .and_then(|b| b.current_shadow(bda_write_gen))
        {
            shadow.overlay(offset, &mut bytes);
        }
        bytes
    }

    /// Copy `[offset, offset + len)` out of a retired readback snapshot, if one is still
    /// up to date except for CPU writes.
    pub(crate) fn read_retired_snapshot(
        &self,
        device: &VulkanDevice,
        handle: BufferHandle,
        offset: usize,
        len: usize,
    ) -> Option<Vec<u8>> {
        if len == 0 {
            return None;
        }
        let min_valid_sub = self.buffers.lock().get(handle)?.readback_snapshot_sub(
            device.bda_write_gen_fast(),
            offset,
            len,
        )?;
        let (bytes, start) =
            device
                .readback_ring()
                .lock()
                .find_retired_slice(handle, offset, len, min_valid_sub)?;
        Some(bytes[start..start + len].to_vec())
    }

    /// Record an ordered GPU-side buffer update onto `device`'s active command
    /// buffer (uses `vkCmdUpdateBuffer` for small 4-byte-aligned writes, or a
    /// deferred staging buffer + `vkCmdCopyBuffer` otherwise), coalescing
    /// consecutive pre/post pipeline barriers via [`CommandRecorder`].
    fn record_gpu_buffer_update(
        device: &VulkanDevice,
        dst: vk::Buffer,
        offset: u64,
        data: &[u8],
    ) -> Option<RecordedUpload> {
        let dev = device.device();
        let stages = buffer_pipeline_stages(device);
        let len = data.len();

        if len <= 4_096 && offset % 4 == 0 && len % 4 == 0 {
            let mut rec = device.recorder();
            let (_, cmd) = rec
                .begin_buffer_upload_in_batch(device, dst, offset, len as u64, stages)
                .ok()?;
            let sub_id = rec.current_submission_id();
            // SAFETY: `cmd` is recording outside a render pass with the batch
            // pre-barrier already emitted; `offset` and `data.len()` are
            // multiples of 4 and `<= 4096`.
            unsafe {
                device.checkpoint(cmd, CheckpointKind::Copy, 0);
                dev.cmd_update_buffer(cmd, dst, offset, data);
            }
            let _ = rec.note_command(device);
            drop(rec);
            return Some(RecordedUpload {
                sub_id,
                staging: None,
            });
        }

        let mut rec = device.recorder();
        let (_, cmd) = rec
            .begin_buffer_upload_in_batch(device, dst, offset, len as u64, stages)
            .ok()?;
        let sub_id = rec.current_submission_id();

        let mut dedicated: Option<(vk::Buffer, Allocation)> = None;
        let (staging, staging_offset, dst_ptr) =
            if let Some((buf, off, ptr)) = rec.alloc_staging(device, len, 16).ok()? {
                (buf, off, ptr)
            } else {
                let (buf, alloc) = device
                    .create_host_buffer(
                        len,
                        vk::BufferUsageFlags::TRANSFER_SRC,
                        device.host_buffer_location(),
                    )
                    .ok()?;
                let ptr = alloc.mapped_ptr()?.as_ptr().cast::<u8>();
                dedicated = Some((buf, alloc));
                (buf, 0u64, ptr)
            };

        // SAFETY: staging allocation covers `len` bytes; not aliased.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), dst_ptr, len);
        }
        if let Some((_, ref alloc)) = dedicated {
            device.flush_allocation(alloc, 0, len as u64);
        }
        let region = vk::BufferCopy::default()
            .src_offset(staging_offset)
            .dst_offset(offset)
            .size(len as u64);
        // SAFETY: `cmd` is recording outside a render pass with the batch
        // pre-barrier already emitted; `staging` stays alive until this
        // submission retires.
        unsafe {
            device.checkpoint(cmd, CheckpointKind::Copy, 0);
            dev.cmd_copy_buffer(cmd, staging, dst, &[region]);
        }
        if let Some((buf, alloc)) = dedicated {
            rec.defer_drop(
                device,
                DeferredResource::Buffer(buf, Some(alloc)),
                len as u64,
            );
        }
        let _ = rec.note_command(device);
        drop(rec);
        Some(RecordedUpload {
            sub_id,
            staging: Some((staging, staging_offset)),
        })
    }

    /// [`Self::record_gpu_buffer_update`] for several disjoint `(offset, bytes)` spans in
    /// ascending order, with one copy command and one barrier around all of them.
    ///
    /// Returns the submission and the staging slice of each span, or `None` without
    /// recording a copy if there is no staging slice for them.
    fn record_gpu_buffer_updates(
        device: &VulkanDevice,
        dst: vk::Buffer,
        spans: &[(usize, &[u8])],
    ) -> Option<(u64, Vec<MirrorSlice>)> {
        let (first, last) = (spans.first()?, spans.last()?);
        let start = first.0 as u64;
        let len = (last.0 + last.1.len()) as u64 - start;
        let stages = buffer_pipeline_stages(device);
        let mut rec = device.recorder();
        let (_, cmd) = rec
            .begin_buffer_upload_in_batch(device, dst, start, len, stages)
            .ok()?;
        let sub_id = rec.current_submission_id();
        let uploads = rec.alloc_staging_spans(device, spans)?;
        let regions: Vec<vk::BufferCopy> = uploads
            .iter()
            .map(|upload| {
                vk::BufferCopy::default()
                    .src_offset(upload.stg_off)
                    .dst_offset(upload.offset as u64)
                    .size(upload.len as u64)
            })
            .collect();
        // SAFETY: `cmd` is recording outside a render pass with the batch pre-barrier already
        // emitted; the regions are disjoint and in bounds, and the staging chunk they share
        // stays alive until this submission retires.
        unsafe {
            device.checkpoint(cmd, CheckpointKind::Copy, 0);
            device
                .device()
                .cmd_copy_buffer(cmd, uploads.first()?.stg_buf, dst, &regions);
        }
        let _ = rec.note_command(device);
        drop(rec);
        Some((sub_id, uploads))
    }

    /// Reads `len` bytes at `offset` from a `VkBuffer` without a host mapping
    /// by copying into a temporary `GpuToCpu` staging buffer and waiting only on
    /// the copy's timeline semaphore value (falling back to `one_time_submit`
    /// only when timeline semaphores are unavailable).
    fn read_via_staging(
        device: &VulkanDevice,
        src: vk::Buffer,
        offset: usize,
        len: usize,
    ) -> Vec<u8> {
        if len == 0 {
            return Vec::new();
        }
        let Ok((stg, stg_alloc)) = device.create_host_buffer(
            len,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuToCpu,
        ) else {
            return Vec::new();
        };
        let dev = device.device();
        let stages = buffer_pipeline_stages(device);
        let region = vk::BufferCopy::default()
            .src_offset(offset as u64)
            .dst_offset(0)
            .size(len as u64);
        let pre = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(src)
            .offset(offset as u64)
            .size(len as u64);
        let post = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(stg)
            .offset(0)
            .size(len as u64);
        let record_copy = |cmd: vk::CommandBuffer| {
            // SAFETY: `cmd` is recording outside a render pass; caller waits
            // for this submission to retire before reading or destroying `stg`.
            unsafe {
                device.checkpoint(cmd, CheckpointKind::Copy, 0);
                dev.cmd_pipeline_barrier(
                    cmd,
                    stages,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[pre],
                    &[],
                );
                dev.cmd_copy_buffer(cmd, src, stg, &[region]);
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[post],
                    &[],
                );
            }
        };
        let ok = if device.timeline_semaphore() == vk::Semaphore::null() {
            device.one_time_submit(record_copy).is_ok()
        } else {
            let flushed = {
                let mut rec = device.recorder();
                rec.end_render_pass_flush(device, crate::cb_pool::FlushRpCause::ReadUnmapped);
                match rec.ensure_recording(device) {
                    Ok((_, cmd)) => {
                        record_copy(cmd);
                        rec.flush(device)
                    }
                    Err(e) => Err(e),
                }
            };
            match flushed {
                Ok(Some(sub_id)) => device.wait_submission(sub_id).is_ok(),
                Ok(None) => true,
                Err(_) => false,
            }
        };
        let data = if ok {
            device.invalidate_allocation(&stg_alloc, 0, len as u64);
            stg_alloc.mapped_ptr().map_or_else(Vec::new, |ptr| {
                // SAFETY: GPU completed copy; `stg_alloc` covers `len` bytes.
                unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u8>(), len).to_vec() }
            })
        } else {
            Vec::new()
        };
        device.destroy_buffer_alloc(stg, stg_alloc);
        data
    }

    /// Returns the buffer's current monotonic write generation (used to validate
    /// CPU-cached derived views such as expanded quad/fan/uint8 index buffers
    /// and stride-repacked vertex buffers). Folds `bda_write_gen` when the
    /// buffer is BDA-exposed so raw device address writes invalidate caches.
    #[must_use]
    pub(crate) fn write_generation(&self, handle: BufferHandle) -> Option<u64> {
        let bda_write_gen = self.attached_device().map_or(0, |d| d.bda_write_gen_fast());
        self.buffers.lock().get(handle).map(|b| {
            if b.bda_exposed {
                b.write_gen ^ bda_write_gen.rotate_left(17)
            } else {
                b.write_gen
            }
        })
    }

    /// Read `size` bytes at `offset` into `out` for CPU-side derived buffers
    /// (`Quads` / `TriangleFan` index expansion, `UByte` index expansion, and
    /// unaligned vertex buffer repacking) without stalling on CPU-sourced GPU
    /// updates.
    ///
    /// - Unmapped VRAM buffers serve directly from [`HostShadow`] whenever the
    ///   requested bytes are CPU-populated and not invalidated by a subsequent
    ///   GPU shader/TF/BDA/copy write, and check recent pending CPU upload
    ///   overlays for buffers larger than `MAX_HOST_SHADOW_BYTES`, falling back
    ///   to [`Self::get_data`] only when real GPU writes overlap or bytes are
    ///   absent from CPU shadow state.
    /// - Host-mapped buffers lazily enable unretired CPU update shadowing so
    ///   dynamic `set_data` -> draw sequences read the latest CPU-uploaded bytes
    ///   with zero GPU flushes or fence waits, syncing only when real GPU writes
    ///   (`real_gpu_written`, `storage_write_reach`, or `bda_exposed`) overlap
    ///   `[offset, offset + size)`.
    #[allow(clippy::significant_drop_tightening, clippy::too_many_lines)]
    pub(crate) fn read_cpu_shadowed_data(
        &self,
        handle: BufferHandle,
        offset: usize,
        size: usize,
        out: &mut Vec<u8>,
    ) {
        enum ReadOutcome {
            Done,
            ReadVramFallback,
            ReadSparse,
            SyncMapped(u64),
        }
        out.clear();
        if size == 0 {
            return;
        }
        let attached = self.attached_device();
        let bda_write_gen = attached.as_ref().map_or(0, |d| d.bda_write_gen_fast());
        let retired = attached
            .as_ref()
            .map_or(u64::MAX, |d| d.retired_submission_id_fast());
        let cur_epoch = attached.as_ref().map_or(0, |d| d.mirror_epoch_fast());
        let outcome = {
            let mut buffers = self.buffers.lock();
            let raw = attached.as_ref().map_or_else(RawWrites::default, |d| {
                self.raw_writes_locked(&mut buffers, d)
            });
            let last_bda_write_sub = raw.last_sub;
            let Some(buffer) = buffers.get_mut(handle) else {
                return;
            };
            if buffer.is_sparse() {
                ReadOutcome::ReadSparse
            } else if buffer.is_unmapped_vram() {
                let end = offset.saturating_add(size).min(buffer.size);
                if offset >= end {
                    return;
                }
                let len = end - offset;
                if let Some(bytes) = buffer.shadowed(bda_write_gen, offset, len) {
                    out.extend_from_slice(bytes);
                    ReadOutcome::Done
                } else if buffer.host_shadow.is_none() {
                    buffer.is_quad_index_source = true;
                    let mut real_sub = buffer
                        .real_gpu_written_sub_for_range(retired, offset, len)
                        .max(buffer.storage_write_sub_for_range(retired, offset, len));
                    if buffer.bda_exposed && last_bda_write_sub > retired {
                        real_sub = real_sub.max(last_bda_write_sub);
                    }
                    if real_sub <= retired
                        && !buffer.pending_overflow
                        && !buffer.has_sparse_alias_overlap(offset, len)
                    {
                        buffer.prune_pending_updates(retired);
                        if buffer.read_covering_pending_update(offset, end, out) {
                            ReadOutcome::Done
                        } else {
                            ReadOutcome::ReadVramFallback
                        }
                    } else {
                        ReadOutcome::ReadVramFallback
                    }
                } else {
                    ReadOutcome::ReadVramFallback
                }
            } else {
                let end = offset.saturating_add(size).min(buffer.size);
                if offset >= end {
                    return;
                }
                let len = end - offset;
                let was_tracked = buffer.is_quad_index_source;
                buffer.is_quad_index_source = true;
                let mut real_sub = buffer
                    .real_gpu_written_sub_for_range(retired, offset, len)
                    .max(buffer.storage_write_sub_for_range(retired, offset, len));
                if buffer.bda_exposed && last_bda_write_sub > retired {
                    real_sub = real_sub.max(last_bda_write_sub);
                }
                let sparse_aliased = buffer.has_sparse_alias_overlap(offset, len);
                let upd_sub = buffer.gpu_update_sub_for_range(retired, offset, len);
                let need_sync = if real_sub > retired {
                    Some(real_sub.max(upd_sub))
                } else if sparse_aliased && upd_sub > retired {
                    Some(upd_sub)
                } else if (!was_tracked || buffer.pending_overflow) && upd_sub > retired {
                    // Before stalling on a first-time read of a cached host buffer,
                    // serve from sparse `shadow_pages` when they already cover the
                    // unretired CPU upload cleanly.
                    buffer.sync_shadow_pages(raw);
                    if buffer.is_host_cached
                        && !buffer.shadow_pages.is_empty()
                        && buffer.can_read_host_shadow(retired, cur_epoch, offset, len)
                    {
                        if let Some(alloc) = buffer.allocation.as_ref() {
                            if let Some(base_ptr) = alloc.mapped_ptr() {
                                if let Some(device) = attached.as_ref() {
                                    device.invalidate_allocation(alloc, offset as u64, len as u64);
                                }
                                out.resize(len, 0);
                                // SAFETY: `can_read_host_shadow` verified every page is
                                // backed by `shadow_pages` or clean mapped memory; `out`
                                // has `len` freshly resized bytes disjoint from the buffer.
                                unsafe {
                                    buffer.copy_host_shadow_into(
                                        base_ptr.as_ptr().cast::<u8>().cast_const(),
                                        offset,
                                        out.as_mut_ptr(),
                                        len,
                                    );
                                }
                                return;
                            }
                        }
                    }
                    Some(upd_sub)
                } else {
                    None
                };
                need_sync.map_or_else(
                    || {
                        buffer.prune_pending_updates(retired);
                        if !buffer.read_covering_pending_update(offset, end, out) {
                            buffer.read_mapped_with_pending_overlay(
                                attached.as_deref(),
                                offset,
                                len,
                                out,
                            );
                        }
                        ReadOutcome::Done
                    },
                    ReadOutcome::SyncMapped,
                )
            }
        };

        match outcome {
            ReadOutcome::Done => {}
            ReadOutcome::ReadVramFallback => {
                *out = self.get_data(handle, offset, size);
            }
            ReadOutcome::ReadSparse => {
                if let Some(device) = attached.as_ref() {
                    *out = self.read_unmapped(device, handle, offset, size);
                }
            }
            ReadOutcome::SyncMapped(sync_sub) => {
                if let Some(device) = attached.as_ref() {
                    let mut cur_retired = device.retired_submission_id_fast();
                    if sync_sub > cur_retired {
                        cur_retired = device.reclaim_nonblocking();
                    }
                    if sync_sub > cur_retired {
                        let _ = device.wait_or_flush_submission(sync_sub);
                    }
                }
                let post_retired = attached
                    .as_ref()
                    .map_or(u64::MAX, |d| d.retired_submission_id_fast());
                let mut buffers = self.buffers.lock();
                let Some(buffer) = buffers.get_mut(handle) else {
                    return;
                };
                buffer.prune_pending_updates(post_retired);
                let end = offset.saturating_add(size).min(buffer.size);
                if offset >= end {
                    return;
                }
                let len = end - offset;
                buffer.read_mapped_with_pending_overlay(attached.as_deref(), offset, len, out);
            }
        }
    }

    /// Read `size` bytes at `offset` from the buffer `handle` refers to.
    ///
    /// Only flushes/waits on the GPU when this specific buffer has an unretired
    /// GPU write (`max(real_gpu_written, gpu_update) > retired_submission_id`).
    /// Read-only CPU-populated buffers read directly from persistently mapped
    /// host memory with zero GPU stalls.
    #[must_use]
    #[allow(clippy::significant_drop_tightening)]
    pub fn get_data(&self, handle: BufferHandle, offset: usize, size: usize) -> Vec<u8> {
        let attached = self.attached_device();
        if let Some(device) = attached.as_ref() {
            let retired_fast = device.retired_submission_id_fast();
            let cur_epoch = device.mirror_epoch_fast();
            let bda_write_gen = device.bda_write_gen_fast();
            let (gpu_written_sub, has_mirrors) = {
                let mut buffers = self.buffers.lock();
                if let Some(bytes) = buffers
                    .get_mut(handle)
                    .and_then(|b| b.read_shadow(bda_write_gen, offset, size))
                {
                    return bytes;
                }
                let last_bda_write_sub = self.raw_writes_locked(&mut buffers, device).last_sub;
                buffers.get_mut(handle).map_or((0, false), |b| {
                    let has_m = b.has_overlapping_mirror(cur_epoch, offset, size);
                    let real_sub = b
                        .real_gpu_written_sub_for_range(retired_fast, offset, size)
                        .max(b.storage_write_sub_for_range(retired_fast, offset, size));
                    let upd_sub = b.gpu_update_sub_for_range(retired_fast, offset, size);
                    let mut sub = real_sub.max(upd_sub);
                    if b.bda_exposed && last_bda_write_sub > retired_fast {
                        sub = sub.max(last_bda_write_sub);
                    }
                    (sub, has_m)
                })
            };
            if has_mirrors {
                if diag_rpe_bcp_enabled() {
                    RPE_BCP_GET.fetch_add(1, AtomicOrdering::Relaxed);
                }
                device.end_render_pass_reason(8);
            }
            if gpu_written_sub > 0 {
                let mut retired = retired_fast;
                if gpu_written_sub > retired {
                    retired = if device.timeline_semaphore() == vk::Semaphore::null() {
                        device.reclaim_nonblocking()
                    } else {
                        device.poll_retired_submission()
                    };
                }
                if gpu_written_sub > retired {
                    let _ = device.wait_or_flush_submission(gpu_written_sub);
                }
            }
        }
        {
            let gate = self.mapping_gate.read();
            let buffers = self.buffers.lock();
            let Some(buffer) = buffers.get(handle) else {
                return Vec::new();
            };
            if !buffer.is_sparse() && !buffer.is_unmapped_vram() {
                let span = buffer.readable_span(attached.as_deref(), &gate, offset, size);
                drop(buffers);
                return span.map_or_else(Vec::new, |span| span.to_vec());
            }
        }
        attached.as_ref().map_or_else(Vec::new, |device| {
            self.read_unmapped(device, handle, offset, size)
        })
    }

    /// Read `size` bytes at `offset` directly from the buffer's persistently
    /// mapped memory after the caller has already waited on the corresponding
    /// GPU sync (`wait_sync`), without touching the render thread, breaking an
    /// active render pass, or forcing a mid-frame queue submission. VRAM buffers are
    /// copied back by a small submission of their own.
    #[must_use]
    #[allow(clippy::significant_drop_tightening)]
    pub fn get_data_synced(&self, handle: BufferHandle, offset: usize, size: usize) -> Vec<u8> {
        let attached = self.attached_device();
        let bda_write_gen = attached.as_ref().map_or(0, |d| d.bda_write_gen_fast());
        {
            let gate = self.mapping_gate.read();
            let mut buffers = self.buffers.lock();
            let Some(buffer) = buffers.get_mut(handle) else {
                return Vec::new();
            };
            if let Some(bytes) = buffer.read_shadow(bda_write_gen, offset, size) {
                return bytes;
            }
            if !buffer.is_sparse() && !buffer.is_unmapped_vram() {
                let span = buffer.readable_span(attached.as_deref(), &gate, offset, size);
                drop(buffers);
                return span.map_or_else(Vec::new, |span| span.to_vec());
            }
        }
        attached.as_ref().map_or_else(Vec::new, |device| {
            self.read_unmapped(device, handle, offset, size)
        })
    }

    /// Fill `size` bytes at `offset` of `handle` with the 32-bit `value`
    /// (little-endian, repeated). Uses a zero-barrier host-mapped write when the
    /// target range is completely idle on the GPU, or `vkCmdFillBuffer` on the
    /// active command buffer otherwise.
    #[allow(clippy::too_many_lines)]
    pub fn fill(&self, handle: BufferHandle, offset: usize, size: usize, value: u32) {
        const MAX_IN_PASS_MIRROR_FILL_BYTES: usize = 64 * 1024;
        if size == 0 {
            return;
        }
        if let Some(device) = self.attached_device() {
            let current_sub = device.current_submission_id_fast();
            let retired = device.retired_submission_id_fast();
            let cur_epoch = device.mirror_epoch_fast();
            let last_bda_sub = device.last_bda_submission_fast();
            let target = {
                let gate = self.mapping_gate.read();
                let mut buffers = self.buffers.lock();
                let raw = self.raw_writes_locked(&mut buffers, &device);
                if let Some(b) = buffers.get_mut(handle) {
                    let end = offset.saturating_add(size).min(b.size);
                    let total_len = end.saturating_sub(offset);
                    if total_len == 0 {
                        return;
                    }
                    b.is_gpu_target = true;
                    if b.is_unmapped_vram() && total_len <= MAX_CPU_RELAYED_BYTES {
                        drop(buffers);
                        drop(gate);
                        let mut data = value.to_le_bytes().repeat(total_len.div_ceil(4));
                        data.truncate(total_len);
                        self.set_data_with_device(Some(&device), handle, offset, &data);
                        return;
                    }
                    let bda_busy =
                        b.bda_exposed && (last_bda_sub > retired || raw.last_sub > retired);
                    let can_host_fill = total_len <= 1024 * 1024
                        && !b.is_sparse()
                        && !b.has_sparse_alias_overlap(offset, total_len)
                        && !bda_busy
                        && b.allocation
                            .as_ref()
                            .and_then(Allocation::mapped_ptr)
                            .is_some()
                        && !b.is_range_in_use(retired, offset, total_len)
                        && !b.has_storage_reach_overlap(retired, offset, total_len)
                        && b.real_gpu_written_sub_for_range(retired, offset, total_len) == 0
                        && b.gpu_update_sub_for_range(retired, offset, total_len) == 0
                        && !b.has_overlapping_mirror(cur_epoch, offset, total_len);
                    if can_host_fill {
                        if let Some(span) = b.mapped_span(&gate, offset, total_len) {
                            if b.is_host_coherent {
                                MutexGuard::unlocked(&mut buffers, || span.fill(value));
                            } else {
                                // A read of bytes nearby would discard the ones that are not
                                // flushed yet, when it invalidates the range.
                                span.fill(value);
                            }
                            // Only now, so that nobody takes the old bytes for the new ones.
                            if let Some(b) = buffers.get_mut(handle) {
                                b.note_host_fill(&device, retired, current_sub, offset, total_len);
                            }
                            if diag_rpe_bcp_enabled() {
                                RPE_BCP_FILL_FAST.fetch_add(1, AtomicOrdering::Relaxed);
                            }
                            return;
                        }
                    }
                    // In-pass staging mirror fallback for small busy fills (`<= 64 KiB`):
                    // avoids closing the active render pass (`end_render_pass_reason(8)`)
                    // and emitting `bar[buf]` barriers.
                    if device.in_render_pass_fast()
                        && total_len <= MAX_IN_PASS_MIRROR_FILL_BYTES
                        && !b.is_sparse()
                        && !b.has_sparse_alias_overlap(offset, total_len)
                    {
                        let exposure = if b.bda_exposed {
                            MirrorExposure::Raw
                        } else {
                            MirrorExposure::Bindings
                        };
                        let no_carry = self.disallows_carried_mirror(handle, b);
                        let raw_gen = device.bda_write_gen_fast();
                        let mirror_fill = device.recorder().try_alloc_mirror_fill(
                            &device,
                            b.handle(),
                            offset as u64,
                            total_len,
                            value,
                            exposure,
                            no_carry,
                        );
                        if let Some((sub_id, stg_buf, stg_off, stg_ptr, mirror_epoch)) = mirror_fill
                        {
                            if diag_rpe_bcp_enabled() {
                                RPE_BUF_MIRROR_OK.fetch_add(1, AtomicOrdering::Relaxed);
                                RPE_BCP_FILL_MIRRORED.fetch_add(1, AtomicOrdering::Relaxed);
                            }
                            // SAFETY: `stg_ptr` points to the just-filled `total_len` staging
                            // bytes allocated for this mirror, disjoint from `b`.
                            let filled = unsafe { std::slice::from_raw_parts(stg_ptr, total_len) };
                            if b.is_unmapped_vram() {
                                let _ = b.write_shadow(device.bda_write_gen_fast(), offset, filled);
                            }
                            b.update_shadow_pages_for_gpu_write(retired, raw, offset, filled);
                            b.record_mirror(mirror_epoch, offset, total_len, stg_buf, stg_off);
                            b.mark_gpu_update(sub_id, retired, offset, filled);
                            b.retain_sub_upload(
                                sub_id,
                                raw_gen,
                                MirrorSlice {
                                    offset,
                                    len: total_len,
                                    stg_buf,
                                    stg_off,
                                },
                            );
                            b.mark_range_used(sub_id, retired, offset, total_len);
                            drop(buffers);
                            if matches!(exposure, MirrorExposure::Raw) {
                                publish_mirrors(&device, &MIRRORS_PUBLISHED_HOST);
                            }
                            device.bump_mirror_bucket_gen(handle);
                            return;
                        }
                    }
                    Some((b.handle(), b.size))
                } else {
                    None
                }
            };
            if let Some((vk_buf, buf_size)) = target {
                let end = offset.saturating_add(size).min(buf_size);
                let total_len = end.saturating_sub(offset);
                if total_len == 0 {
                    return;
                }
                let fill_size = total_len & !3usize;
                let tail_len = total_len - fill_size;
                if fill_size > 0 && offset % 4 == 0 {
                    let dev = device.device();
                    let stages = buffer_pipeline_stages(&device);
                    let mut rec = device.recorder();
                    if diag_rpe_bcp_enabled() {
                        RPE_BCP_FILL_GPU.fetch_add(1, AtomicOrdering::Relaxed);
                        RPE_BCP_FILL_BYTES.fetch_add(fill_size as u64, AtomicOrdering::Relaxed);
                    }
                    rec.end_render_pass_reason(&device, 8);
                    if let Ok((_, cmd)) = rec.begin_buffer_upload_in_batch(
                        &device,
                        vk_buf,
                        offset as u64,
                        fill_size as u64,
                        stages,
                    ) {
                        let sub_id = rec.current_submission_id();
                        let retired = rec.retired_submission_id();
                        // SAFETY: `cmd` is recording outside a render pass with the
                        // upload-batch pre-barrier already emitted; offset & size are 4-aligned.
                        unsafe {
                            device.checkpoint(cmd, CheckpointKind::Copy, 0);
                            dev.cmd_fill_buffer(
                                cmd,
                                vk_buf,
                                offset as u64,
                                fill_size as u64,
                                value,
                            );
                        }
                        let _ = rec.note_command(&device);
                        drop(rec);
                        {
                            let mut buffers = self.buffers.lock();
                            let backings = if let Some(b) = buffers.get_mut(handle) {
                                b.mark_range_used(sub_id, retired, offset, fill_size);
                                b.mark_real_gpu_written_range(sub_id, retired, offset, fill_size);
                                b.sparse_backings.clone()
                            } else {
                                None
                            };
                            if let Some(backings) = backings {
                                buffers.propagate_sparse(
                                    &backings, sub_id, retired, offset, fill_size, true, true,
                                );
                            }
                        }
                        // Handle 1..=3 trailing bytes when `total_len` is not 4-byte aligned.
                        if tail_len > 0 {
                            let bytes = value.to_le_bytes();
                            let tail_off = offset + fill_size;
                            if let Some(tail) = Self::record_gpu_buffer_update(
                                &device,
                                vk_buf,
                                tail_off as u64,
                                &bytes[..tail_len],
                            ) {
                                let tail_sub = tail.sub_id;
                                if let Some(b) = self.buffers.lock().get_mut(handle) {
                                    b.mark_range_used(tail_sub, retired, tail_off, tail_len);
                                    b.mark_real_gpu_written_range(
                                        tail_sub, retired, tail_off, tail_len,
                                    );
                                }
                            }
                        }
                        return;
                    }
                } else {
                    // Unaligned offset or < 4 bytes: issue ordered GPU staging copy.
                    let bytes = value.to_le_bytes();
                    let data: Vec<u8> = (0..total_len).map(|i| bytes[i % 4]).collect();
                    if let Some(RecordedUpload { sub_id, .. }) =
                        Self::record_gpu_buffer_update(&device, vk_buf, offset as u64, &data)
                    {
                        let retired = device.retired_submission_id_fast();
                        if let Some(b) = self.buffers.lock().get_mut(handle) {
                            b.mark_range_used(sub_id, retired, offset, total_len);
                            b.mark_real_gpu_written_range(sub_id, retired, offset, total_len);
                        }
                        return;
                    }
                }
            }
        }
        let gate = self.mapping_gate.read();
        let buffers = self.buffers.lock();
        let span = buffers
            .get(handle)
            .and_then(|buffer| buffer.mapped_span(&gate, offset, size));
        drop(buffers);
        if let Some(span) = span {
            span.fill(value);
        }
    }

    /// The bytes a copy involving a VRAM buffer would transfer, if the CPU knows
    /// them already and can upload them without a GPU copy command.
    #[allow(clippy::significant_drop_tightening)]
    fn vram_copy_known_bytes(
        &self,
        device: &VulkanDevice,
        src: BufferHandle,
        dst: BufferHandle,
        src_offset: usize,
        dst_offset: usize,
        size: usize,
    ) -> Option<Vec<u8>> {
        let retired = device.retired_submission_id_fast();
        let mut buffers = self.buffers.lock();
        let raw = self.raw_writes_locked(&mut buffers, device);
        let (dst_vram, dst_avail) = buffers
            .get(dst)
            .map(|d| (d.is_unmapped_vram(), d.size.saturating_sub(dst_offset)))?;
        let s = buffers.get_mut(src)?;
        let len = size.min(s.size.saturating_sub(src_offset)).min(dst_avail);
        if len == 0 || len > MAX_HOST_CACHED_FAST_COPY_BYTES {
            return None;
        }
        if s.is_unmapped_vram() {
            if len > MAX_CPU_RELAYED_BYTES {
                return None;
            }
            return s.read_shadow(device.bda_write_gen_fast(), src_offset, len);
        }
        if !dst_vram
            || !s.is_host_cached
            || s.is_sparse()
            || s.has_sparse_alias_overlap(src_offset, len)
            || (s.bda_exposed && raw.last_sub > retired)
        {
            return None;
        }
        let cur_epoch = device.mirror_epoch_fast();
        let s_clean_canonical = s.real_gpu_written_sub_for_range(retired, src_offset, len) == 0
            && s.storage_write_sub_for_range(retired, src_offset, len) == 0
            && s.gpu_update_sub_for_range(retired, src_offset, len) == 0
            && !s.has_overlapping_mirror(cur_epoch, src_offset, len);
        if s_clean_canonical {
            let alloc = s.allocation.as_ref()?;
            device.invalidate_allocation(alloc, src_offset as u64, len as u64);
            return Some(s.read(src_offset, len));
        }
        s.sync_shadow_pages(raw);
        let s_shadow_ok = !s.shadow_pages.is_empty()
            && s.can_read_host_shadow(retired, cur_epoch, src_offset, len);
        if !s_shadow_ok {
            return None;
        }
        let alloc = s.allocation.as_ref()?;
        let s_ptr = alloc.mapped_ptr()?;
        device.invalidate_allocation(alloc, src_offset as u64, len as u64);
        let mut out = vec![0u8; len];
        // SAFETY: `s.can_read_host_shadow` verified every byte in `[src_offset..src_offset + len)`
        // is backed by `shadow_pages` or clean mapped memory within `s.size`, and `out` is disjoint.
        unsafe {
            s.copy_host_shadow_into(
                s_ptr.as_ptr().cast::<u8>().cast_const(),
                src_offset,
                out.as_mut_ptr(),
                len,
            );
        }
        Some(out)
    }

    /// In-pass staging mirror fallback for [`Self::copy`] when `dst` is busy in
    /// the active render pass (`miss_reason == 3`), `copy_size <= 256 KiB`, `src`
    /// is CPU-readable (`is_host_cached` + clean canonical or host shadow), and
    /// `dst` is mirror-eligible. Preserves `shadow_pages`, `readback_snapshots` /
    /// `sub_uploads` invalidation, and `MirrorExposure` without closing the pass.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn try_mirror_copy_locked(
        &self,
        device: &VulkanDevice,
        buffers: &mut BufferTable,
        raw: RawWrites,
        src: BufferHandle,
        dst: BufferHandle,
        src_offset: usize,
        dst_offset: usize,
        copy_size: usize,
        retired: u64,
        current_sub: u64,
        cur_epoch: u64,
    ) -> Option<MirrorExposure> {
        if src == dst {
            let b = buffers.get_mut(src)?;
            if b.is_sparse()
                || b.has_sparse_alias_overlap(src_offset, copy_size)
                || b.has_sparse_alias_overlap(dst_offset, copy_size)
                || !b.is_host_cached
                || (b.bda_exposed && raw.last_sub > retired)
            {
                return None;
            }
            let s_clean_canonical =
                b.real_gpu_written_sub_for_range(retired, src_offset, copy_size) == 0
                    && b.storage_write_sub_for_range(retired, src_offset, copy_size) == 0
                    && b.gpu_update_sub_for_range(retired, src_offset, copy_size) == 0
                    && !b.has_overlapping_mirror(cur_epoch, src_offset, copy_size);
            b.sync_shadow_pages(raw);
            let s_shadow_ok = !s_clean_canonical
                && !b.shadow_pages.is_empty()
                && b.can_read_host_shadow(retired, cur_epoch, src_offset, copy_size);
            if !s_clean_canonical && !s_shadow_ok {
                return None;
            }
            let s_alloc = b.allocation.as_ref()?;
            let s_ptr = s_alloc.mapped_ptr()?;
            let exposure = if b.bda_exposed {
                MirrorExposure::Raw
            } else {
                MirrorExposure::Bindings
            };
            let no_carry = self.disallows_carried_mirror(dst, b);
            let raw_gen = device.bda_write_gen_fast();
            device.invalidate_allocation(s_alloc, src_offset as u64, copy_size as u64);
            let src_base = s_ptr.as_ptr().cast::<u8>().cast_const();
            let mirror = if s_clean_canonical {
                // SAFETY: `[src_offset..src_offset + copy_size)` is in-bounds of mapped `b`
                // and clean; staging memory is disjoint from `b`.
                let src_slice =
                    unsafe { std::slice::from_raw_parts(src_base.add(src_offset), copy_size) };
                device.recorder().try_alloc_mirror_upload(
                    device,
                    b.handle(),
                    dst_offset as u64,
                    src_slice,
                    exposure,
                    no_carry,
                )?
            } else {
                let mut scratch = vec![0u8; copy_size];
                // SAFETY: `can_read_host_shadow` verified every byte is backed by
                // `shadow_pages` or clean mapped memory.
                unsafe {
                    b.copy_host_shadow_into(src_base, src_offset, scratch.as_mut_ptr(), copy_size);
                }
                device.recorder().try_alloc_mirror_upload(
                    device,
                    b.handle(),
                    dst_offset as u64,
                    &scratch,
                    exposure,
                    no_carry,
                )?
            };
            let (sub_id, stg_buf, stg_off, stg_ptr, mirror_epoch) = mirror;
            if diag_rpe_bcp_enabled() {
                RPE_BUF_MIRROR_OK.fetch_add(1, AtomicOrdering::Relaxed);
            }
            // SAFETY: `stg_ptr` points to the just-copied `copy_size` staging bytes,
            // disjoint from `b`.
            let copied = unsafe { std::slice::from_raw_parts(stg_ptr, copy_size) };
            b.update_shadow_pages_for_gpu_write(retired, raw, dst_offset, copied);
            b.record_mirror(mirror_epoch, dst_offset, copy_size, stg_buf, stg_off);
            b.mark_gpu_update(sub_id, retired, dst_offset, copied);
            b.retain_sub_upload(
                sub_id,
                raw_gen,
                MirrorSlice {
                    offset: dst_offset,
                    len: copy_size,
                    stg_buf,
                    stg_off,
                },
            );
            b.mark_range_used(sub_id, retired, dst_offset, copy_size);
            return Some(exposure);
        }

        let (s, d) = buffers.get_two_mut(src, dst)?;
        if s.is_sparse()
            || s.has_sparse_alias_overlap(src_offset, copy_size)
            || !s.is_host_cached
            || (s.bda_exposed && raw.last_sub > retired)
            || d.is_sparse()
            || d.has_sparse_alias_overlap(dst_offset, copy_size)
        {
            return None;
        }
        let s_clean_canonical = s.real_gpu_written_sub_for_range(retired, src_offset, copy_size)
            == 0
            && s.storage_write_sub_for_range(retired, src_offset, copy_size) == 0
            && s.gpu_update_sub_for_range(retired, src_offset, copy_size) == 0
            && !s.has_overlapping_mirror(cur_epoch, src_offset, copy_size);
        s.sync_shadow_pages(raw);
        let s_shadow_ok = !s_clean_canonical
            && !s.shadow_pages.is_empty()
            && s.can_read_host_shadow(retired, cur_epoch, src_offset, copy_size);
        if !s_clean_canonical && !s_shadow_ok {
            return None;
        }
        let s_alloc = s.allocation.as_ref()?;
        let s_ptr = s_alloc.mapped_ptr()?;
        let exposure = if d.bda_exposed {
            MirrorExposure::Raw
        } else {
            MirrorExposure::Bindings
        };
        let no_carry = self.disallows_carried_mirror(dst, d);
        device.invalidate_allocation(s_alloc, src_offset as u64, copy_size as u64);
        let src_base = s_ptr.as_ptr().cast::<u8>().cast_const();
        let mirrored = if s_clean_canonical {
            // SAFETY: `[src_offset..src_offset + copy_size)` is in-bounds of mapped `s`
            // and clean; `s` and `d` are distinct buffers held under `buffers`.
            let src_slice =
                unsafe { std::slice::from_raw_parts(src_base.add(src_offset), copy_size) };
            let ok = Self::try_mirror_upload_locked(
                device,
                d,
                raw,
                dst_offset,
                src_slice,
                retired,
                current_sub,
                false,
                exposure,
                no_carry,
            );
            if ok && d.is_unmapped_vram() {
                let _ = d.write_shadow(device.bda_write_gen_fast(), dst_offset, src_slice);
            }
            ok
        } else {
            let mut scratch = vec![0u8; copy_size];
            // SAFETY: `can_read_host_shadow` verified every byte is backed by
            // `shadow_pages` or clean mapped memory.
            unsafe {
                s.copy_host_shadow_into(src_base, src_offset, scratch.as_mut_ptr(), copy_size);
            }
            let ok = Self::try_mirror_upload_locked(
                device,
                d,
                raw,
                dst_offset,
                &scratch,
                retired,
                current_sub,
                false,
                exposure,
                no_carry,
            );
            if ok && d.is_unmapped_vram() {
                let _ = d.write_shadow(device.bda_write_gen_fast(), dst_offset, &scratch);
            }
            ok
        };
        mirrored.then_some(exposure)
    }

    /// Copy `size` bytes from `src` at `src_offset` to `dst` at `dst_offset`.
    /// Records `vkCmdCopyBuffer` on the active command buffer when attached to a
    /// device, or copies mapped memory directly in standalone tests.
    #[allow(clippy::too_many_lines)]
    pub fn copy(
        &self,
        src: BufferHandle,
        dst: BufferHandle,
        src_offset: usize,
        dst_offset: usize,
        size: usize,
    ) {
        const MAX_HOST_UNCACHED_FAST_COPY_BYTES: usize = 256 * 1024;
        const MAX_IN_PASS_MIRROR_COPY_BYTES: usize = 256 * 1024;
        if size == 0 {
            return;
        }
        if let Some(device) = self.attached_device() {
            // Copies on the GPU make `dst` a GPU target below, others only pass it on.
            self.buffers.lock().inherit_gpu_target(src, dst);
            if let Some(bytes) =
                self.vram_copy_known_bytes(&device, src, dst, src_offset, dst_offset, size)
            {
                self.set_data_with_device(Some(&device), dst, dst_offset, &bytes);
                return;
            }
            let current_sub = device.current_submission_id_fast();
            let retired = device.retired_submission_id_fast();
            let cur_epoch = device.mirror_epoch_fast();
            let last_bda_sub = device.last_bda_submission_fast();
            let last_submitted_bda_sub = device.last_submitted_bda_sub_fast();
            let pair = {
                let mut buffers = self.buffers.lock();
                let raw = self.raw_writes_locked(&mut buffers, &device);
                let info = buffers.get(src).zip(buffers.get(dst)).map(|(s, d)| {
                    let s_avail = s.size.saturating_sub(src_offset);
                    let d_avail = d.size.saturating_sub(dst_offset);
                    (s.handle(), d.handle(), size.min(s_avail).min(d_avail))
                });
                if let Some((src_buf, dst_buf, copy_size)) = info {
                    if copy_size == 0 {
                        return;
                    }
                    // Host-mapped zero-barrier copy fast path when `src` has no pending
                    // GPU writes/mirrors and `dst` is completely idle on the GPU.
                    // `is_host_cached` UMA / cached host pairs support up to 2 MiB
                    // copies directly on CPU to preserve open render passes.
                    let mut host_done = false;
                    // 1=too_big, 2=src_gpu, 3=dst_busy, 4=vram_src,
                    // 5=bda_src, 6=sparse, 7=unmapped_dst, 8=other
                    let mut miss_reason: u8 = 0;
                    if copy_size > MAX_HOST_CACHED_FAST_COPY_BYTES {
                        miss_reason = 1;
                    } else if src == dst {
                        if let Some(b) = buffers.get_mut(src) {
                            let b_bda_write_busy = b.bda_exposed && raw.last_sub > retired;
                            let b_bda_dst_busy = b.bda_exposed && last_bda_sub > retired;
                            let mapped = b.allocation.as_ref().and_then(Allocation::mapped_ptr);
                            if b.is_sparse()
                                || b.has_sparse_alias_overlap(src_offset, copy_size)
                                || b.has_sparse_alias_overlap(dst_offset, copy_size)
                            {
                                miss_reason = 6;
                            } else if !b.is_host_cached {
                                miss_reason = 4;
                            } else if b_bda_write_busy {
                                miss_reason = 5;
                            } else if mapped.is_none() {
                                miss_reason = 7;
                            } else if b
                                .real_gpu_written_sub_for_range(retired, src_offset, copy_size)
                                != 0
                                || b.storage_write_sub_for_range(retired, src_offset, copy_size)
                                    != 0
                                || b.gpu_update_sub_for_range(retired, src_offset, copy_size) != 0
                                || b.has_overlapping_mirror(cur_epoch, src_offset, copy_size)
                            {
                                miss_reason = 2;
                            } else if b_bda_dst_busy
                                || b.is_range_in_use(retired, dst_offset, copy_size)
                                || b.has_storage_reach_overlap(retired, dst_offset, copy_size)
                                || b.real_gpu_written_sub_for_range(retired, dst_offset, copy_size)
                                    != 0
                                || b.gpu_update_sub_for_range(retired, dst_offset, copy_size) != 0
                                || b.has_overlapping_mirror(cur_epoch, dst_offset, copy_size)
                            {
                                miss_reason = 3;
                            } else if let Some(alloc) = b.allocation.as_ref() {
                                if let Some(ptr) = alloc.mapped_ptr() {
                                    device.invalidate_allocation(
                                        alloc,
                                        src_offset as u64,
                                        copy_size as u64,
                                    );
                                    let base = ptr.as_ptr().cast::<u8>();
                                    // SAFETY: both slices are in-bounds of mapped memory; `std::ptr::copy` handles overlap.
                                    unsafe {
                                        std::ptr::copy(
                                            base.add(src_offset),
                                            base.add(dst_offset),
                                            copy_size,
                                        );
                                    }
                                    device.flush_allocation(
                                        alloc,
                                        dst_offset as u64,
                                        copy_size as u64,
                                    );
                                    if !b.shadow_pages.is_empty() {
                                        let copied = unsafe {
                                            std::slice::from_raw_parts(
                                                base.add(dst_offset),
                                                copy_size,
                                            )
                                        };
                                        b.update_existing_shadow_pages(retired, dst_offset, copied);
                                    }
                                    b.drop_readback_snapshots(dst_offset, copy_size);
                                    b.drop_sub_uploads(dst_offset, copy_size);
                                    b.last_cpu_write_sub = b.last_cpu_write_sub.max(current_sub);
                                    if b.is_quad_index_source {
                                        b.prune_pending_updates(retired);
                                    }
                                    b.write_gen = b.write_gen.wrapping_add(1);
                                    host_done = true;
                                }
                            }
                        }
                    } else if let Some((s, d)) = buffers.get_two_mut(src, dst) {
                        let s_bda_busy = s.bda_exposed && raw.last_sub > retired;
                        // Vulkan §6.9 Host Write Ordering: allow pre-submit direct host copy
                        // when only the not-yet-submitted CB has BDA shaders (`last_submitted_bda_sub <= retired`)
                        // and no BDA writes are unretired (`raw.last_sub <= retired`).
                        let d_bda_needs_guard = d.bda_exposed && last_bda_sub > retired;
                        let d_bda_busy = d.bda_exposed
                            && (last_submitted_bda_sub > retired || raw.last_sub > retired);
                        if s.is_sparse()
                            || s.has_sparse_alias_overlap(src_offset, copy_size)
                            || d.is_sparse()
                            || d.has_sparse_alias_overlap(dst_offset, copy_size)
                        {
                            miss_reason = 6;
                        } else if !s.is_host_cached {
                            miss_reason = 4;
                        } else if s_bda_busy {
                            miss_reason = 5;
                        } else if !d.is_host_cached && copy_size > MAX_HOST_UNCACHED_FAST_COPY_BYTES
                        {
                            miss_reason = 1;
                        } else {
                            let s_clean_canonical = s
                                .real_gpu_written_sub_for_range(retired, src_offset, copy_size)
                                == 0
                                && s.storage_write_sub_for_range(retired, src_offset, copy_size)
                                    == 0
                                && s.gpu_update_sub_for_range(retired, src_offset, copy_size) == 0
                                && !s.has_overlapping_mirror(cur_epoch, src_offset, copy_size);
                            s.sync_shadow_pages(raw);
                            let s_shadow_ok = !s_clean_canonical
                                && !s.shadow_pages.is_empty()
                                && s.can_read_host_shadow(
                                    retired, cur_epoch, src_offset, copy_size,
                                );
                            if !s_clean_canonical && !s_shadow_ok {
                                miss_reason = 2;
                            } else if d_bda_busy
                                || d.is_range_in_use(retired, dst_offset, copy_size)
                                || d.has_storage_reach_overlap(retired, dst_offset, copy_size)
                                || d.real_gpu_written_sub_for_range(retired, dst_offset, copy_size)
                                    != 0
                                || d.gpu_update_sub_for_range(retired, dst_offset, copy_size) != 0
                                || d.has_overlapping_mirror(cur_epoch, dst_offset, copy_size)
                            {
                                miss_reason = 3;
                            } else if let (Some(s_alloc), Some(d_alloc)) =
                                (s.allocation.as_ref(), d.allocation.as_ref())
                            {
                                if let (Some(s_ptr), Some(d_ptr)) =
                                    (s_alloc.mapped_ptr(), d_alloc.mapped_ptr())
                                {
                                    let bda_guard = if d_bda_needs_guard {
                                        device.try_begin_bda_direct_write(retired)
                                    } else {
                                        None
                                    };
                                    if d_bda_needs_guard && bda_guard.is_none() {
                                        miss_reason = 8;
                                    } else {
                                        device.invalidate_allocation(
                                            s_alloc,
                                            src_offset as u64,
                                            copy_size as u64,
                                        );
                                        let src_base = s_ptr.as_ptr().cast::<u8>().cast_const();
                                        let dst_base = d_ptr.as_ptr().cast::<u8>();
                                        if s_clean_canonical {
                                            // SAFETY: distinct buffers held under `buffers` lock,
                                            // both slices in-bounds, `src` clean, `dst` idle on GPU
                                            // (or guarded pre-submit by `bda_guard`).
                                            unsafe {
                                                std::ptr::copy_nonoverlapping(
                                                    src_base.add(src_offset),
                                                    dst_base.add(dst_offset),
                                                    copy_size,
                                                );
                                            }
                                        } else {
                                            // SAFETY: `s.can_read_host_shadow` verified every page is
                                            // backed by `shadow_pages` or clean mapped memory; distinct
                                            // `d` is idle on GPU (or guarded pre-submit) and in-bounds.
                                            unsafe {
                                                s.copy_host_shadow_into(
                                                    src_base,
                                                    src_offset,
                                                    dst_base.add(dst_offset),
                                                    copy_size,
                                                );
                                            }
                                        }
                                        device.flush_allocation(
                                            d_alloc,
                                            dst_offset as u64,
                                            copy_size as u64,
                                        );
                                        drop(bda_guard);
                                        if !d.shadow_pages.is_empty() {
                                            let copied = unsafe {
                                                std::slice::from_raw_parts(
                                                    dst_base.add(dst_offset),
                                                    copy_size,
                                                )
                                            };
                                            d.update_existing_shadow_pages(
                                                retired, dst_offset, copied,
                                            );
                                        }
                                        d.drop_readback_snapshots(dst_offset, copy_size);
                                        d.drop_sub_uploads(dst_offset, copy_size);
                                        d.last_cpu_write_sub =
                                            d.last_cpu_write_sub.max(current_sub);
                                        if d.is_quad_index_source {
                                            d.prune_pending_updates(retired);
                                        }
                                        d.write_gen = d.write_gen.wrapping_add(1);
                                        host_done = true;
                                    }
                                } else {
                                    miss_reason =
                                        if d_alloc.mapped_ptr().is_some() { 8 } else { 7 };
                                }
                            } else {
                                miss_reason = if d.is_unmapped_vram() { 7 } else { 8 };
                            }
                        }
                    } else {
                        miss_reason = 8;
                    }
                    let in_pass = device.in_render_pass_fast();
                    let hoisted = if !host_done && in_pass {
                        let raw = self.raw_writes_locked(&mut buffers, &device);
                        buffers.try_hoist_copy(
                            &device, raw, src, dst, src_offset, dst_offset, copy_size,
                        )
                    } else {
                        false
                    };
                    let mirror_exposure = if !host_done
                        && !hoisted
                        && in_pass
                        && miss_reason == 3
                        && copy_size <= MAX_IN_PASS_MIRROR_COPY_BYTES
                    {
                        let raw = self.raw_writes_locked(&mut buffers, &device);
                        self.try_mirror_copy_locked(
                            &device,
                            &mut buffers,
                            raw,
                            src,
                            dst,
                            src_offset,
                            dst_offset,
                            copy_size,
                            retired,
                            current_sub,
                            cur_epoch,
                        )
                    } else {
                        None
                    };
                    drop(buffers);
                    if let Some(exposure) = mirror_exposure {
                        if matches!(exposure, MirrorExposure::Raw) {
                            publish_mirrors(&device, &MIRRORS_PUBLISHED_HOST);
                        }
                        device.bump_mirror_bucket_gen(dst);
                        if diag_rpe_bcp_enabled() {
                            RPE_BCP_COPY_MIRRORED.fetch_add(1, AtomicOrdering::Relaxed);
                        }
                        return;
                    }
                    if hoisted {
                        if diag_rpe_bcp_enabled() {
                            RPE_BCP_COPY_HOISTED.fetch_add(1, AtomicOrdering::Relaxed);
                        }
                        return;
                    }
                    if host_done {
                        if diag_rpe_bcp_enabled() {
                            RPE_BCP_COPY_FAST.fetch_add(1, AtomicOrdering::Relaxed);
                        }
                        return;
                    }
                    if diag_rpe_bcp_enabled() {
                        if in_pass {
                            RPE_BCP_COPY_IN_PASS.fetch_add(1, AtomicOrdering::Relaxed);
                        } else {
                            RPE_BCP_COPY_OUT_PASS.fetch_add(1, AtomicOrdering::Relaxed);
                        }
                        match miss_reason {
                            1 => {
                                RPE_BCP_COPY_TOO_BIG.fetch_add(1, AtomicOrdering::Relaxed);
                            }
                            2 => {
                                RPE_BCP_COPY_SRC_GPU.fetch_add(1, AtomicOrdering::Relaxed);
                            }
                            3 => {
                                RPE_BCP_COPY_DST_BUSY.fetch_add(1, AtomicOrdering::Relaxed);
                            }
                            4 => {
                                RPE_BCP_COPY_VRAM_SRC.fetch_add(1, AtomicOrdering::Relaxed);
                            }
                            5 => {
                                RPE_BCP_COPY_BDA_SRC.fetch_add(1, AtomicOrdering::Relaxed);
                            }
                            6 => {
                                RPE_BCP_COPY_SPARSE.fetch_add(1, AtomicOrdering::Relaxed);
                            }
                            7 => {
                                RPE_BCP_COPY_UNMAPPED_DST.fetch_add(1, AtomicOrdering::Relaxed);
                            }
                            _ => {
                                RPE_BCP_COPY_OTHER.fetch_add(1, AtomicOrdering::Relaxed);
                            }
                        }
                    }
                    Some((src_buf, dst_buf, copy_size))
                } else {
                    None
                }
            };
            if let Some((src_buf, dst_buf, copy_size)) = pair {
                if copy_size > 0 {
                    let dev = device.device();
                    let stages = buffer_pipeline_stages(&device);
                    let overlaps = src_buf == dst_buf
                        && src_offset < dst_offset.saturating_add(copy_size)
                        && dst_offset < src_offset.saturating_add(copy_size);
                    // Vulkan forbids overlapping `vkCmdCopyBuffer` regions within
                    // the same buffer; bounce through a deferred staging buffer.
                    let bounce = if overlaps {
                        device
                            .create_host_buffer(
                                copy_size,
                                vk::BufferUsageFlags::TRANSFER_SRC
                                    | vk::BufferUsageFlags::TRANSFER_DST,
                                MemoryLocation::GpuOnly,
                            )
                            .ok()
                    } else {
                        None
                    };
                    let region = vk::BufferCopy::default()
                        .src_offset(src_offset as u64)
                        .dst_offset(dst_offset as u64)
                        .size(copy_size as u64);
                    let mut rec = device.recorder();
                    if diag_rpe_bcp_enabled() {
                        RPE_BCP_COPY_GPU.fetch_add(1, AtomicOrdering::Relaxed);
                        RPE_BCP_COPY_BYTES.fetch_add(copy_size as u64, AtomicOrdering::Relaxed);
                    }
                    if let Ok((_, cmd)) = rec.begin_buffer_copy_in_batch(
                        &device,
                        src_buf,
                        src_offset as u64,
                        dst_buf,
                        dst_offset as u64,
                        copy_size as u64,
                        stages,
                        8,
                    ) {
                        let sub_id = rec.current_submission_id();
                        let retired = rec.retired_submission_id();
                        // SAFETY: `cmd` is recording outside a render pass; `begin_buffer_copy_in_batch`
                        // issued the coalesced `stages -> TRANSFER` pre-barrier (and any intra-batch
                        // RAW/WAW/WAR transfer barrier) and will emit one deferred `TRANSFER -> stages`
                        // post-barrier before the next draw, compute, or readback.
                        unsafe {
                            device.checkpoint(cmd, CheckpointKind::Copy, 0);
                            if let Some((stg, _)) = bounce.as_ref() {
                                let to_stg = vk::BufferCopy::default()
                                    .src_offset(src_offset as u64)
                                    .dst_offset(0)
                                    .size(copy_size as u64);
                                let from_stg = vk::BufferCopy::default()
                                    .src_offset(0)
                                    .dst_offset(dst_offset as u64)
                                    .size(copy_size as u64);
                                let mid = vk::BufferMemoryBarrier::default()
                                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                    .buffer(*stg)
                                    .offset(0)
                                    .size(copy_size as u64);
                                dev.cmd_copy_buffer(cmd, src_buf, *stg, &[to_stg]);
                                dev.cmd_pipeline_barrier(
                                    cmd,
                                    vk::PipelineStageFlags::TRANSFER,
                                    vk::PipelineStageFlags::TRANSFER,
                                    vk::DependencyFlags::empty(),
                                    &[],
                                    &[mid],
                                    &[],
                                );
                                dev.cmd_copy_buffer(cmd, *stg, dst_buf, &[from_stg]);
                            } else {
                                dev.cmd_copy_buffer(cmd, src_buf, dst_buf, &[region]);
                            }
                        }
                        if let Some((stg, alloc)) = bounce {
                            rec.defer_drop(
                                &device,
                                DeferredResource::Buffer(stg, Some(alloc)),
                                copy_size as u64,
                            );
                        }
                        let _ = rec.note_command(&device);
                        drop(rec);
                        {
                            let mut buffers = self.buffers.lock();
                            let s_backings = if let Some(s) = buffers.get_mut(src) {
                                s.mark_range_used(sub_id, retired, src_offset, copy_size);
                                s.sparse_backings.clone()
                            } else {
                                None
                            };
                            if let Some(backings) = s_backings {
                                buffers.propagate_sparse(
                                    &backings, sub_id, retired, src_offset, copy_size, true, false,
                                );
                            }
                            let d_backings = if let Some(d) = buffers.get_mut(dst) {
                                d.mark_range_used(sub_id, retired, dst_offset, copy_size);
                                d.mark_real_gpu_written_range(
                                    sub_id, retired, dst_offset, copy_size,
                                );
                                d.sparse_backings.clone()
                            } else {
                                None
                            };
                            if let Some(backings) = d_backings {
                                buffers.propagate_sparse(
                                    &backings, sub_id, retired, dst_offset, copy_size, true, true,
                                );
                            }
                        }
                        return;
                    }
                }
            }
        }
        let buffers = self.buffers.lock();
        let Some(data) = buffers.get(src).map(|b| b.read(src_offset, size)) else {
            return;
        };
        if let Some(dest) = buffers.get(dst) {
            dest.write(dst_offset, &data);
        }
    }

    /// The underlying `vk::Buffer` for `handle`, if it exists.
    #[must_use]
    pub fn vk_buffer(&self, handle: BufferHandle) -> Option<vk::Buffer> {
        self.buffers.lock().get(handle).map(VulkanBuffer::handle)
    }

    /// Last submission that may contain a write through a raw device address.
    pub(crate) fn last_bda_write_sub(&self) -> u64 {
        self.attached_device().map_or(0, |device| {
            let mut buffers = self.buffers.lock();
            self.raw_writes_locked(&mut buffers, &device).last_sub
        })
    }

    /// Look up `(vk::Buffer, size_bytes)` for `handle` without marking any GPU
    /// use (for creating views; draws mark the ranges they actually read).
    #[must_use]
    pub(crate) fn vk_buffer_and_size(&self, handle: BufferHandle) -> Option<(vk::Buffer, usize)> {
        self.buffers.lock().get_mut(handle).map(|b| {
            b.unwritten_since_lookup = true;
            (b.handle(), b.size())
        })
    }

    /// Acquire a single mutable lock over all registered buffers so draw setup
    /// can resolve and range-mark every bound buffer without repeated locking.
    #[must_use]
    pub(crate) fn lock_guard(&self, retired: u64, mirror_epoch: u64) -> BufferRegistryGuard<'_> {
        BufferRegistryGuard {
            guard: self.buffers.lock(),
            last_bda_write_gen: &self.last_bda_write_gen_atomic,
            last_bda_write_sub: &self.last_bda_write_sub_atomic,
            retired,
            mirror_epoch,
            stale_composites: Vec::new(),
        }
    }

    /// Look up `(vk::Buffer, size_bytes)` for `handle` and mark the whole buffer
    /// as used by submission `sub_id`.
    #[must_use]
    pub(crate) fn vk_buffer_marked(
        &self,
        handle: BufferHandle,
        sub_id: u64,
    ) -> Option<(vk::Buffer, usize)> {
        let mut buffers = self.buffers.lock();
        let (res, backings) = match buffers.get_mut(handle) {
            Some(buf) => {
                buf.mark_used_whole(sub_id);
                (
                    Some((buf.handle(), buf.size())),
                    buf.sparse_backings.clone(),
                )
            }
            None => (None, None),
        };
        if let Some(backings) = backings {
            buffers.propagate_sparse(&backings, sub_id, 0, 0, usize::MAX, true, false);
        }
        drop(buffers);
        res
    }

    /// Mark a batch of `(handle, offset, len)` buffer ranges as written on the
    /// GPU by `sub_id` (`len == usize::MAX` marks the whole buffer).
    pub(crate) fn mark_gpu_written_ranges(
        &self,
        ranges: &[(BufferHandle, usize, usize)],
        sub_id: u64,
        retired: u64,
    ) {
        if ranges.is_empty() {
            return;
        }
        let mut buffers = self.buffers.lock();
        for &(handle, offset, len) in ranges {
            if handle != BufferHandle::NULL {
                let backings = if let Some(buf) = buffers.get_mut(handle) {
                    if len == usize::MAX {
                        buf.mark_real_gpu_written(sub_id);
                    } else {
                        buf.mark_real_gpu_written_range(sub_id, retired, offset, len);
                    }
                    buf.sparse_backings.clone()
                } else {
                    None
                };
                if let Some(backings) = backings {
                    buffers.propagate_sparse(&backings, sub_id, retired, offset, len, false, true);
                }
            }
        }
    }

    /// Note the bytes that shaders of `sub_id` may read (or also write, if `written`)
    /// through storage bindings at the offsets of `ranges`.
    pub(crate) fn note_storage_reach(
        &self,
        ranges: &[(BufferHandle, usize, usize)],
        sub_id: u64,
        retired: u64,
        written: bool,
    ) {
        let mut buffers = self.buffers.lock();
        for &(handle, offset, _) in ranges {
            buffers.note_storage_reach(handle, sub_id, retired, offset, written);
        }
    }

    /// Mark a batch of `(handle, offset, len)` buffer ranges as referenced by
    /// `sub_id` (`len == usize::MAX` marks the whole buffer). If that is what the last
    /// readback snapshot copies, the snapshot is kept for later reads.
    pub(crate) fn mark_ranges_used(
        &self,
        ranges: &[(BufferHandle, usize, usize)],
        sub_id: u64,
        retired: u64,
    ) {
        if ranges.is_empty() {
            return;
        }
        // Outlives the lock, in case it turns out to be the last reference.
        let snapshot_device = if ranges.len() == 1 && has_untagged_readback_snapshot() {
            self.attached_device()
        } else {
            None
        };
        let mut buffers = self.buffers.lock();
        if let Some(device) = &snapshot_device {
            let (handle, offset, len) = ranges[0];
            buffers.keep_readback_snapshot(device, handle, offset, len, sub_id);
        }
        for &(handle, offset, len) in ranges {
            if handle == BufferHandle::NULL {
                continue;
            }
            let backings = if let Some(buf) = buffers.get_mut(handle) {
                if len == usize::MAX {
                    buf.mark_used_whole(sub_id);
                } else {
                    buf.mark_range_used(sub_id, retired, offset, len);
                }
                buf.sparse_backings.clone()
            } else {
                None
            };
            if let Some(backings) = backings {
                buffers.propagate_sparse(&backings, sub_id, retired, offset, len, true, false);
            }
        }
    }

    /// Delete the buffer `handle` refers to, deferring destruction via `device`
    /// until any in-flight command buffer referencing it retires.
    pub fn delete(&self, device: &VulkanDevice, handle: BufferHandle) {
        let removed = {
            let mut buffers = self.buffers.lock();
            let removed = buffers.remove(handle);
            self.lockfree_usage.clear_handle(handle);
            if let Some(backings) = removed.as_ref().and_then(|b| b.sparse_backings.as_ref()) {
                for &(_, backing_handle, _, _) in backings.iter() {
                    if let Some(backing) = buffers.get_mut(backing_handle) {
                        backing.remove_sparse_aliases(handle);
                    }
                }
            }
            removed
        };
        if let Some(mut buffer) = removed {
            if buffer.is_unmapped_vram() || buffer.is_sparse() {
                // Outlast readbacks that looked the handle up before its removal.
                drop(self.readback_gate.write());
                device.readback_ring().lock().forget_buffer(handle);
            }
            if buffer.mapped_ptr.0.is_some() {
                // Same for accesses to its mapped memory.
                drop(self.mapping_gate.write());
            }
            if buffer.vram_bytes > 0 {
                device.release_vram_buffer(buffer.vram_bytes);
            }
            device.bump_buf_resolve_gen();
            // Do NOT bump `buf_delete_gen` here: `defer_drop` evicts just the
            // cached Set 1 descriptor sets that reference the deleted `VkBuffer`
            // (transient UBO/VB deletes never wipe cached Set 1/2/3 descriptor
            // sets).
            if let Some(mem) = buffer.imported_memory.take() {
                device.defer_drop(DeferredResource::ImportedBuffer(buffer.buffer, mem), 0);
            } else {
                let weight = if buffer.allocation.is_some() {
                    buffer.size as u64
                } else {
                    0
                };
                device.defer_drop(
                    DeferredResource::Buffer(buffer.buffer, buffer.allocation.take()),
                    weight,
                );
            }
        }
    }

    /// Emit diagnostic `bcp` (render-pass break reason 8) statistics when
    /// `RYUJINX_DIAG_STATS=1`.
    #[allow(clippy::cast_precision_loss)]
    pub fn dump_diag_stats() {
        if !diag_rpe_bcp_enabled() {
            return;
        }
        let sp = RPE_BCP_SPARSE.swap(0, AtomicOrdering::Relaxed);
        let gt = RPE_BCP_GET.swap(0, AtomicOrdering::Relaxed);
        let fg = RPE_BCP_FILL_GPU.swap(0, AtomicOrdering::Relaxed);
        let ff = RPE_BCP_FILL_FAST.swap(0, AtomicOrdering::Relaxed);
        let fm = RPE_BCP_FILL_MIRRORED.swap(0, AtomicOrdering::Relaxed);
        let fb = RPE_BCP_FILL_BYTES.swap(0, AtomicOrdering::Relaxed);
        let cg = RPE_BCP_COPY_GPU.swap(0, AtomicOrdering::Relaxed);
        let c_in = RPE_BCP_COPY_IN_PASS.swap(0, AtomicOrdering::Relaxed);
        let c_out = RPE_BCP_COPY_OUT_PASS.swap(0, AtomicOrdering::Relaxed);
        let cf = RPE_BCP_COPY_FAST.swap(0, AtomicOrdering::Relaxed);
        let ch = RPE_BCP_COPY_HOISTED.swap(0, AtomicOrdering::Relaxed);
        let cm = RPE_BCP_COPY_MIRRORED.swap(0, AtomicOrdering::Relaxed);
        let cb = RPE_BCP_COPY_BYTES.swap(0, AtomicOrdering::Relaxed);
        let cs = RPE_BCP_COPY_SRC_GPU.swap(0, AtomicOrdering::Relaxed);
        let cd = RPE_BCP_COPY_DST_BUSY.swap(0, AtomicOrdering::Relaxed);
        let ct = RPE_BCP_COPY_TOO_BIG.swap(0, AtomicOrdering::Relaxed);
        let cv = RPE_BCP_COPY_VRAM_SRC.swap(0, AtomicOrdering::Relaxed);
        let cbda = RPE_BCP_COPY_BDA_SRC.swap(0, AtomicOrdering::Relaxed);
        let csp = RPE_BCP_COPY_SPARSE.swap(0, AtomicOrdering::Relaxed);
        let cum = RPE_BCP_COPY_UNMAPPED_DST.swap(0, AtomicOrdering::Relaxed);
        let co = RPE_BCP_COPY_OTHER.swap(0, AtomicOrdering::Relaxed);
        if sp + gt + fg + ff + fm + cg + cf + ch + cm > 0 {
            eprintln!(
                "[diag-rpe-bcp] sparse={sp} get={gt} fill_gpu={fg} ({:.1}MiB) fill_fast={ff} fill_mirrored={fm} copy_gpu={cg} (in_pass={c_in} out_pass={c_out} {:.1}MiB src_gpu={cs} dst_busy={cd} big={ct} vram_src={cv} bda_src={cbda} sparse={csp} unmapped_dst={cum} other={co}) copy_fast={cf} copy_hoisted={ch} copy_mirrored={cm}",
                fb as f64 / (1024.0 * 1024.0),
                cb as f64 / (1024.0 * 1024.0),
            );
        }
        crate::cb_pool::dump_fls_diag_stats();
        let mok = RPE_BUF_MIRROR_OK.swap(0, AtomicOrdering::Relaxed);
        let bbig = RPE_BUF_BREAK_BIG.swap(0, AtomicOrdering::Relaxed);
        let bquad = RPE_BUF_BREAK_QUAD.swap(0, AtomicOrdering::Relaxed);
        let bsp = RPE_BUF_BREAK_SPARSE.swap(0, AtomicOrdering::Relaxed);
        let bgw = RPE_BUF_BREAK_GPU_WR.swap(0, AtomicOrdering::Relaxed);
        let bstg = RPE_BUF_BREAK_STG.swap(0, AtomicOrdering::Relaxed);
        let bbytes = RPE_BUF_BREAK_BYTES.swap(0, AtomicOrdering::Relaxed);
        if mok + bbig + bquad + bsp + bgw + bstg > 0 {
            eprintln!(
                "[diag-rpe-buf] mirror_ok={mok} breaks={} ({:.1}MiB big={bbig} quad={bquad} sparse={bsp} gpu_wr={bgw} stg={bstg})",
                bbig + bquad + bsp + bgw + bstg,
                bbytes as f64 / (1024.0 * 1024.0),
            );
        }
        let drains = MIRROR_DRAINS
            .each_ref()
            .map(|count| count.swap(0, AtomicOrdering::Relaxed));
        let elided_ubo = BDA_ELIDED_UBO.swap(0, AtomicOrdering::Relaxed);
        if elided_ubo > 0 || drains.iter().any(|&count| count > 0) {
            eprintln!(
                "[diag-rpe-mir] {} bda_elided_ubo={elided_ubo}",
                format_mirror_drains(drains)
            );
        }
        let kept = RAW_READS_KEPT.swap(0, AtomicOrdering::Relaxed);
        let by_guest = MIRRORS_PUBLISHED.swap(0, AtomicOrdering::Relaxed);
        let by_host = MIRRORS_PUBLISHED_HOST.swap(0, AtomicOrdering::Relaxed);
        let by_exposure = MIRRORS_PUBLISHED_EXPOSED.swap(0, AtomicOrdering::Relaxed);
        if kept + by_guest + by_host + by_exposure > 0 {
            eprintln!(
                "[diag-bda-mir] kept_pass={kept} published: guest_barrier={by_guest} host_upload={by_host} newly_exposed={by_exposure}"
            );
        }
        let sd_cpu = SET_DATA_CPU_DIRECT.swap(0, AtomicOrdering::Relaxed);
        let sd_rng = SET_DATA_GPU_RANGE.swap(0, AtomicOrdering::Relaxed);
        let sd_bda = SET_DATA_GPU_BDA_ONLY.swap(0, AtomicOrdering::Relaxed);
        let sd_sp = SET_DATA_GPU_SPARSE.swap(0, AtomicOrdering::Relaxed);
        let sd_vram = SET_DATA_VRAM_IDLE.swap(0, AtomicOrdering::Relaxed);
        let sd_hoisted = SET_DATA_HOISTED.swap(0, AtomicOrdering::Relaxed);
        if sd_cpu + sd_rng + sd_bda + sd_sp + sd_vram > 0 {
            eprintln!(
                "[diag-set-data] cpu={sd_cpu} vram_idle={sd_vram} gpu_range={sd_rng} gpu_bda_only={sd_bda} gpu_sparse={sd_sp} hoisted={sd_hoisted}"
            );
        }
        let known = COMPOSITE_CPU.swap(0, AtomicOrdering::Relaxed);
        let copied = COMPOSITE_GPU.swap(0, AtomicOrdering::Relaxed);
        if known + copied > 0 {
            eprintln!("[diag-composite] cpu={known} gpu={copied}");
        }
    }

    /// Free all remaining buffers (called when the renderer is dropped).
    pub fn clear(&self, device: &VulkanDevice) {
        Self::dump_diag_stats();
        device.bump_buf_resolve_gen();
        device.bump_buf_delete_gen();
        let _ = device.flush_and_wait();
        let _readback_gate = self.readback_gate.write();
        let _mapping_gate = self.mapping_gate.write();
        device.readback_ring().lock().forget_all_buffers();
        let mut buffers = self.buffers.lock();
        self.lockfree_usage.clear_all();
        for mut buffer in buffers.drain_all() {
            device.destroy_cached_buffer_views_for_buffer(buffer.buffer);
            if buffer.vram_bytes > 0 {
                device.release_vram_buffer(buffer.vram_bytes);
            }
            if let Some(mem) = buffer.imported_memory.take() {
                // SAFETY: GPU idle after `flush_and_wait`.
                unsafe {
                    device.device().destroy_buffer(buffer.buffer, None);
                    device.device().free_memory(mem, None);
                }
            } else if let Some(allocation) = buffer.allocation.take() {
                device.destroy_buffer_alloc(buffer.buffer, allocation);
            } else {
                // SAFETY: GPU idle after `flush_and_wait`; sparse buffer has no owned allocation.
                unsafe {
                    device.device().destroy_buffer(buffer.buffer, None);
                }
            }
        }
    }

    /// Reclaim `shadow_pages` and idle `HostShadow::bytes` across all live
    /// buffers whose touching submissions have completely retired (`<= retired`)
    /// and that carry no active mid-pass mirrors, enforcing the global
    /// `HostShadow` cap (`128 MiB` on `<= 18 GiB` hosts, `512 MiB` on larger hosts).
    ///
    /// Returns the total host RAM bytes freed.
    pub(crate) fn prune_idle_shadows(&self, device: &VulkanDevice) -> usize {
        self.prune_idle_shadows_with_cap(device, global_host_shadow_cap_bytes())
    }

    fn prune_idle_shadows_with_cap(&self, device: &VulkanDevice, global_cap: usize) -> usize {
        let retired = device.retired_submission_id_fast();
        let cur_epoch = device.mirror_epoch_fast();
        let last_bda_sub = device.last_bda_submission_fast();
        let mut buffers = self.buffers.lock();
        let raw = self.raw_writes_locked(&mut buffers, device);
        let mut freed_bytes = 0usize;
        let mut total_host_shadow_bytes = 0usize;
        let mut idle_host_shadows: Vec<(u64, usize)> = Vec::new();

        for (slot_idx, slot) in buffers.slots.iter_mut().enumerate() {
            let Some(b) = slot.buffer.as_mut() else {
                continue;
            };
            let bda_busy = b.bda_exposed && (last_bda_sub > retired || raw.last_sub > retired);
            let max_touch = b.max_touch_submission();
            let strictly_idle =
                !bda_busy && max_touch <= retired && !b.has_active_mirrors(cur_epoch);

            if strictly_idle && !b.shadow_pages.is_empty() {
                freed_bytes = freed_bytes
                    .saturating_add(b.shadow_pages.len().saturating_mul(SHADOW_PAGE_SIZE));
                b.shadow_pages.clear();
                b.shadow_pages.shrink_to_fit();
            }

            if let Some(shadow) = b.host_shadow.as_mut() {
                let bytes_len = shadow.bytes.len();
                if bytes_len > 0 {
                    if strictly_idle
                        && retired.saturating_sub(max_touch) >= HOST_SHADOW_IDLE_PRUNE_SUBS
                    {
                        shadow.mark_all_stale();
                        freed_bytes = freed_bytes.saturating_add(bytes_len);
                    } else {
                        total_host_shadow_bytes = total_host_shadow_bytes.saturating_add(bytes_len);
                        if strictly_idle {
                            idle_host_shadows.push((max_touch, slot_idx));
                        }
                    }
                }
            }
        }

        if total_host_shadow_bytes > global_cap && !idle_host_shadows.is_empty() {
            idle_host_shadows.sort_unstable_by_key(|&(max_touch, idx)| (max_touch, idx));
            for (_, slot_idx) in idle_host_shadows {
                if total_host_shadow_bytes <= global_cap {
                    break;
                }
                if let Some(b) = buffers.slots[slot_idx].buffer.as_mut() {
                    if let Some(shadow) = b.host_shadow.as_mut() {
                        let bytes_len = shadow.bytes.len();
                        if bytes_len > 0 {
                            shadow.mark_all_stale();
                            total_host_shadow_bytes =
                                total_host_shadow_bytes.saturating_sub(bytes_len);
                            freed_bytes = freed_bytes.saturating_add(bytes_len);
                        }
                    }
                }
            }
        }
        drop(buffers);
        freed_bytes
    }
}

/// Locked handle onto [`BufferRegistry`] allowing single-lock resolution and
/// range-marking of every buffer bound by a draw or compute dispatch.
pub(crate) struct BufferRegistryGuard<'a> {
    guard: MutexGuard<'a, BufferTable>,
    last_bda_write_gen: &'a AtomicU64,
    last_bda_write_sub: &'a AtomicU64,
    retired: u64,
    mirror_epoch: u64,
    /// Buffers the GPU now writes where composites bound earlier hold a copy.
    stale_composites: Vec<BufferHandle>,
}

impl BufferRegistryGuard<'_> {
    #[inline]
    fn raw_writes(&mut self, device: &VulkanDevice) -> RawWrites {
        self.guard
            .raw_writes_with_tracked(device, self.last_bda_write_gen, self.last_bda_write_sub)
    }

    /// Resolve a read-only binding `[offset, offset + len)` (UBO/VB/IB), returning
    /// an active mid-render-pass staging mirror when one completely covers the
    /// requested range, `NeedsMirrorFlush` on partial overlap, or the canonical
    /// `VkBuffer` when no overlapping mirror exists.
    #[must_use]
    pub(crate) fn vk_buffer_marked_range_mirrorable(
        &mut self,
        device: &VulkanDevice,
        handle: BufferHandle,
        sub_id: u64,
        offset: usize,
        len: usize,
    ) -> Option<ResolvedBufferRange> {
        let raw = self.raw_writes(device);
        let buf = self.guard.get_mut(handle)?;
        let mark_len = if len == 0 {
            buf.size.saturating_sub(offset)
        } else {
            len.min(buf.size.saturating_sub(offset))
        };
        if mark_len > 0 {
            match buf.lookup_mirror(self.mirror_epoch, offset, mark_len) {
                MirrorLookup::NeedsFlush => {
                    if let Some((stg_buf, stg_off)) = buf.try_composite_mirror(
                        device,
                        self.mirror_epoch,
                        sub_id,
                        self.retired,
                        raw,
                        offset,
                        mark_len,
                    ) {
                        buf.mark_range_used(sub_id, self.retired, offset, mark_len);
                        return Some(ResolvedBufferRange::Mirrored {
                            buf: stg_buf,
                            offset: stg_off,
                            len: mark_len,
                        });
                    }
                    return Some(ResolvedBufferRange::NeedsMirrorFlush);
                }
                MirrorLookup::Mirrored(stg_buf, stg_off) => {
                    buf.mark_range_used(sub_id, self.retired, offset, mark_len);
                    return Some(ResolvedBufferRange::Mirrored {
                        buf: stg_buf,
                        offset: stg_off,
                        len: mark_len,
                    });
                }
                MirrorLookup::Canonical => {}
            }
        }
        let has_other_mirrors = buf.has_active_mirrors(self.mirror_epoch);
        // Callers need not come back for other parts of a buffer that is marked as a
        // whole. That only gets in the way of CPU writes, which static ones do not see.
        if !has_other_mirrors && buf.whole_used_submission < sub_id && buf.is_static(sub_id) {
            buf.mark_used_whole(sub_id);
        } else {
            buf.mark_range_used(sub_id, self.retired, offset, mark_len);
        }
        let vk_buf = buf.handle();
        let buf_size = buf.size();
        let is_sparse = buf.is_sparse();
        let whole_marked = buf.whole_used_submission >= sub_id;
        let backings = buf.sparse_backings.clone();
        if let Some(backings) = backings {
            self.guard.propagate_sparse(
                &backings,
                sub_id,
                self.retired,
                offset,
                mark_len,
                true,
                false,
            );
        }
        Some(ResolvedBufferRange::Canonical {
            buf: vk_buf,
            buf_size,
            is_sparse,
            has_other_mirrors,
            whole_marked,
        })
    }

    /// Resolve a canonical-only range `[offset, offset + len)` (e.g. indirect
    /// draw buffer): returns `NeedsMirrorFlush` if any active mid-pass mirror
    /// overlaps, otherwise marks the range (or whole buffer for GPU-only /
    /// static buffers) used by `sub_id` and returns `Canonical` with mirror and
    /// whole-mark metadata for lock-free caching in `CanonicalBufferCache`.
    #[must_use]
    pub(crate) fn vk_buffer_marked_range_canonical(
        &mut self,
        handle: BufferHandle,
        sub_id: u64,
        offset: usize,
        len: usize,
    ) -> Option<ResolvedBufferRange> {
        let buf = self.guard.get_mut(handle)?;
        let mark_len = if len == 0 {
            buf.size.saturating_sub(offset)
        } else {
            len.min(buf.size.saturating_sub(offset))
        };
        if mark_len > 0 && buf.has_overlapping_mirror(self.mirror_epoch, offset, mark_len) {
            return Some(ResolvedBufferRange::NeedsMirrorFlush);
        }
        let has_other_mirrors = buf.has_active_mirrors(self.mirror_epoch);
        // Pure GPU-only indirect buffers (`!buf.has_cpu_write`, e.g. compute-culled
        // draw-arg buffers) never see CPU writes, and small static indirect buffers
        // (`<= 256 KiB && is_static`) rarely do — marking them whole-used once per
        // submission lets every subsequent indirect draw in the submission resolve
        // lock-free via `CanonicalBufferCache` WITHOUT poisoning large shared arenas.
        if !has_other_mirrors
            && buf.whole_used_submission < sub_id
            && !buf.is_sparse()
            && ((!buf.has_cpu_write
                && buf
                    .last_cpu_write_sub
                    .saturating_add(STATIC_AFTER_SUBMISSIONS)
                    < sub_id)
                || (buf.size <= MAX_INDIRECT_STATIC_WHOLE_BYTES && buf.is_static(sub_id)))
        {
            buf.mark_used_whole(sub_id);
        } else {
            buf.mark_range_used(sub_id, self.retired, offset, mark_len);
        }
        let vk_buf = buf.handle();
        let buf_size = buf.size();
        let is_sparse = buf.is_sparse();
        let whole_marked = buf.whole_used_submission >= sub_id;
        let backings = buf.sparse_backings.clone();
        if let Some(backings) = backings {
            self.guard.propagate_sparse(
                &backings,
                sub_id,
                self.retired,
                offset,
                mark_len,
                true,
                false,
            );
        }
        Some(ResolvedBufferRange::Canonical {
            buf: vk_buf,
            buf_size,
            is_sparse,
            has_other_mirrors,
            whole_marked,
        })
    }

    /// Resolve a storage binding at `offset` that shaders only read while active mirrors
    /// overlap the bytes it reaches, which are all up to the end of the buffer.
    ///
    /// Returns a staging slice with the newest value of every one of them, or `None` if
    /// the mirrors have to be written back first.
    #[must_use]
    pub(crate) fn mirrored_storage(
        &mut self,
        device: &VulkanDevice,
        handle: BufferHandle,
        sub_id: u64,
        offset: usize,
        req_len: usize,
    ) -> Option<(vk::Buffer, u64, usize)> {
        let raw = self.raw_writes(device);
        let buf = self.guard.get_mut(handle)?;
        let tail_len = buf.size.checked_sub(offset).filter(|&len| len > 0)?;
        let req_end = offset.saturating_add(req_len).min(buf.size);
        let beyond_len = buf.size.saturating_sub(req_end);
        let len = if tail_len > MAX_COMPOSITE_BYTES
            && req_len > 0
            && req_len <= MAX_COMPOSITE_BYTES
            && req_end > offset
            && (beyond_len == 0
                || !buf.has_overlapping_mirror(self.mirror_epoch, req_end, beyond_len))
        {
            req_end - offset
        } else {
            tail_len
        };
        let (stg_buf, stg_off) = match buf.lookup_mirror(self.mirror_epoch, offset, len) {
            MirrorLookup::Canonical => return None,
            MirrorLookup::Mirrored(stg_buf, stg_off) => (stg_buf, stg_off),
            MirrorLookup::NeedsFlush => buf.try_composite_mirror(
                device,
                self.mirror_epoch,
                sub_id,
                self.retired,
                raw,
                offset,
                len,
            )?,
        };
        buf.mark_range_used(sub_id, self.retired, offset, len);
        Some((stg_buf, stg_off, len))
    }

    /// Whether `handle` currently has any live mid-pass staging mirrors for `self.mirror_epoch`.
    #[inline]
    #[must_use]
    pub(crate) fn has_active_mirrors(&mut self, handle: BufferHandle) -> bool {
        self.guard
            .get_mut(handle)
            .is_some_and(|buf| buf.has_active_mirrors(self.mirror_epoch))
    }

    /// Whether `handle` is already marked whole-used for submission `sub_id`.
    #[inline]
    #[must_use]
    pub(crate) fn is_whole_marked(&self, handle: BufferHandle, sub_id: u64) -> bool {
        self.guard
            .get(handle)
            .is_some_and(|buf| buf.whole_used_submission >= sub_id)
    }

    /// Note that a storage binding of submission `sub_id` lets shaders read anything from
    /// `offset` to the end of `handle`.
    pub(crate) fn note_storage_read(&mut self, handle: BufferHandle, sub_id: u64, offset: usize) {
        self.guard
            .note_storage_reach(handle, sub_id, self.retired, offset, false);
    }

    /// Note that a storage binding of submission `sub_id` lets shaders write anywhere from
    /// `offset` to the end of `handle`, even beyond the range the guest declared, so CPU
    /// copies of those bytes are not trusted anymore.
    pub(crate) fn note_storage_write(&mut self, handle: BufferHandle, sub_id: u64, offset: usize) {
        self.guard
            .note_storage_reach(handle, sub_id, self.retired, offset, true);
        self.note_overwritten(handle, offset, usize::MAX);
    }

    /// Whether the GPU now writes bytes of which composites bound earlier hold a copy.
    #[must_use]
    pub(crate) fn has_stale_composites(&self) -> bool {
        !self.stale_composites.is_empty()
    }

    /// Buffers whose bindings have to be resolved again because of
    /// [`Self::has_stale_composites`].
    pub(crate) fn take_stale_composites(&mut self) -> Vec<BufferHandle> {
        std::mem::take(&mut self.stale_composites)
    }

    fn note_overwritten(&mut self, handle: BufferHandle, offset: usize, len: usize) {
        let epoch = self.mirror_epoch;
        let stale = self
            .guard
            .get_mut(handle)
            .is_some_and(|buf| buf.drop_overwritten_composites(epoch, offset, len));
        if stale {
            self.stale_composites.push(handle);
        }
    }

    /// Whether `handle` has any active mid-pass mirror overlapping `[offset, offset + len)`
    /// (or the remainder of the buffer when `len == 0`).
    #[must_use]
    pub(crate) fn needs_mirror_flush_range(
        &mut self,
        handle: BufferHandle,
        offset: usize,
        len: usize,
    ) -> bool {
        let Some(buf) = self.guard.get_mut(handle) else {
            return false;
        };
        let eff_len = if len == 0 {
            buf.size.saturating_sub(offset)
        } else {
            len
        };
        buf.has_overlapping_mirror(self.mirror_epoch, offset, eff_len)
    }

    /// Whether `handle` has any active mid-pass mirror anywhere in the buffer.
    #[must_use]
    pub(crate) fn needs_mirror_flush_whole(&mut self, handle: BufferHandle) -> bool {
        self.guard
            .get_mut(handle)
            .is_some_and(|buf| buf.has_active_mirrors(self.mirror_epoch))
    }

    /// Look up the byte size and current write generation of `handle` without
    /// marking it used on the GPU (for CPU-shadowed derived bindings such as
    /// stride-repacked vertex buffers or expanded 8-bit index buffers whose
    /// canonical `VkBuffer` is never bound to the GPU).
    #[inline]
    #[must_use]
    pub(crate) fn buffer_size_and_write_gen(
        &self,
        handle: BufferHandle,
        bda_write_gen: u64,
    ) -> Option<(usize, u64)> {
        self.guard.get(handle).map(|b| {
            let wg = if b.bda_exposed {
                b.write_gen ^ bda_write_gen.rotate_left(17)
            } else {
                b.write_gen
            };
            (b.size, wg)
        })
    }

    /// Look up `(vk::Buffer, size_bytes, is_sparse)` for `handle` and mark
    /// `[offset, offset + len)` (or `[offset, size_bytes)` when `len == 0`) as
    /// used by `sub_id`.
    #[must_use]
    pub(crate) fn vk_buffer_marked_range(
        &mut self,
        handle: BufferHandle,
        sub_id: u64,
        offset: usize,
        len: usize,
    ) -> Option<(vk::Buffer, usize, bool)> {
        let buf = self.guard.get_mut(handle)?;
        let mark_len = if len == 0 {
            buf.size.saturating_sub(offset)
        } else {
            len
        };
        buf.mark_range_used(sub_id, self.retired, offset, mark_len);
        let vk_buf = buf.handle();
        let buf_size = buf.size();
        let is_sparse = buf.is_sparse();
        let backings = buf.sparse_backings.clone();
        if let Some(backings) = backings {
            self.guard.propagate_sparse(
                &backings,
                sub_id,
                self.retired,
                offset,
                mark_len,
                true,
                false,
            );
        }
        Some((vk_buf, buf_size, is_sparse))
    }

    /// Mark a buffer as used as a texel buffer using the already-held table lock.
    #[inline]
    pub(crate) fn mark_used_as_texel_buffer(&self, handle: BufferHandle) {
        if let Some(buf) = self.guard.get(handle) {
            buf.mark_used_as_texel_buffer();
        }
    }

    /// Mark a buffer as used as a read-only `SSBO` using the already-held table lock.
    #[inline]
    pub(crate) fn mark_used_as_readonly_ssbo(&self, handle: BufferHandle) {
        if let Some(buf) = self.guard.get(handle) {
            buf.mark_used_as_readonly_ssbo();
        }
    }

    /// Mark the entire buffer referenced by `handle` as used by `sub_id`.
    pub(crate) fn mark_whole_used(&mut self, handle: BufferHandle, sub_id: u64) {
        if handle != BufferHandle::NULL {
            let backings = if let Some(buf) = self.guard.get_mut(handle) {
                buf.mark_used_whole(sub_id);
                buf.sparse_backings.clone()
            } else {
                None
            };
            if let Some(backings) = backings {
                self.guard.propagate_sparse(
                    &backings,
                    sub_id,
                    self.retired,
                    0,
                    usize::MAX,
                    true,
                    false,
                );
            }
        }
    }

    /// Record that submission `sub_id` may write to the entire `handle` on the GPU.
    pub(crate) fn mark_gpu_written(&mut self, handle: BufferHandle, sub_id: u64) {
        if handle != BufferHandle::NULL {
            self.note_overwritten(handle, 0, usize::MAX);
            let backings = if let Some(buf) = self.guard.get_mut(handle) {
                buf.mark_real_gpu_written(sub_id);
                buf.sparse_backings.clone()
            } else {
                None
            };
            if let Some(backings) = backings {
                self.guard.propagate_sparse(
                    &backings,
                    sub_id,
                    self.retired,
                    0,
                    usize::MAX,
                    false,
                    true,
                );
            }
        }
    }

    /// Record that submission `sub_id` may write to `[offset, offset + len)` of
    /// `handle` on the GPU.
    pub(crate) fn mark_gpu_written_range(
        &mut self,
        handle: BufferHandle,
        sub_id: u64,
        offset: usize,
        len: usize,
    ) {
        if handle != BufferHandle::NULL {
            let mut eff_len = len;
            let backings = if let Some(buf) = self.guard.get_mut(handle) {
                let mark_len = if len == 0 {
                    buf.size.saturating_sub(offset)
                } else {
                    len
                };
                eff_len = mark_len;
                buf.mark_real_gpu_written_range(sub_id, self.retired, offset, mark_len);
                buf.sparse_backings.clone()
            } else {
                None
            };
            self.note_overwritten(handle, offset, eff_len);
            if let Some(backings) = backings {
                self.guard.propagate_sparse(
                    &backings,
                    sub_id,
                    self.retired,
                    offset,
                    eff_len,
                    false,
                    true,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BEFORE_MAPPED_ACCESS, BufferRegistry, HostShadow, MAX_LIVE_SPILL_BEFORE_SCARCE_BYTES,
        MIN_FREE_VRAM_MIB, MIN_VRAM_BUFFER_SIZE, MirrorSlice, insert_mirror_segment,
        is_vram_scarce, prefers_vram,
    };
    use crate::device::VulkanDevice;
    use ryujinx_graphics_gal::{BufferAccess, BufferHandle};
    use std::sync::Arc;

    #[test]
    fn storage_reach_covers_all_unretired_submissions_and_everything_behind_the_offset() {
        use super::StorageReach;

        let mut reach = StorageReach::default();
        assert!(!reach.covers(1, usize::MAX));
        reach.note(5, 3, 1024);
        assert!(reach.covers(5, 1025) && reach.covers(4, usize::MAX));
        assert!(!reach.covers(5, 1024), "ends where the binding starts");
        assert!(
            !reach.covers(6, usize::MAX),
            "only used by an earlier submission"
        );
        // Submission 5 is still running when 6 binds bytes further back.
        reach.note(6, 4, 2048);
        assert!(reach.covers(6, 1025));
        // Once both have retired only the new one counts.
        reach.note(7, 6, 3072);
        assert!(!reach.covers(7, 3072));
        assert!(reach.covers(7, 3073));
        assert_eq!(reach.sub_covering(6, 3072), 0);
        assert_eq!(reach.sub_covering(6, 3073), 7);
        assert_eq!(reach.sub_covering(7, usize::MAX), 0);
    }

    #[test]
    fn storage_reach_helpers_track_unretired_reads_writes_and_host_shadow() {
        with_buffer(|_, registry, handle| {
            let mut buffers = registry.buffers.lock();
            let buf = buffers.get_mut(handle).expect("buffer");

            // Read-only SSBO at offset 1024 blocks writes overlapping `[1024..size)`,
            // without marking `storage_write_sub_for_range` or blocking host-shadow reads.
            buf.note_storage_reach(5, 4, 1024, false);
            assert!(!buf.has_storage_reach_overlap(4, 0, 1024));
            assert!(buf.has_storage_reach_overlap(4, 1024, 16));
            assert!(buf.has_storage_reach_overlap(4, 2048, 16));
            assert!(!buf.has_storage_reach_overlap(5, 1024, 16));
            assert_eq!(buf.storage_write_sub_for_range(4, 1024, 16), 0);
            assert!(buf.can_read_host_shadow(4, 0, 1024, 16));

            // Writable SSBO at offset 512 in submission 6 blocks both writes and CPU reads
            // (including `can_read_host_shadow`) until submission 6 retires.
            buf.note_storage_reach(6, 4, 512, true);
            assert_eq!(buf.storage_write_sub_for_range(4, 0, 512), 0);
            assert_eq!(buf.storage_write_sub_for_range(4, 512, 16), 6);
            assert_eq!(buf.storage_write_sub_for_range(4, 2048, 16), 6);
            assert_eq!(buf.storage_write_sub_for_range(6, 512, 16), 0);
            assert_eq!(buf.storage_write_sub_for_range(4, 512, 0), 0);
            assert!(buf.has_storage_reach_overlap(4, 512, 16));
            assert!(!buf.can_read_host_shadow(4, 0, 512, 16));
            assert!(buf.can_read_host_shadow(4, 0, 0, 512));
            assert!(buf.can_read_host_shadow(6, 0, 512, 16));
            drop(buffers);
        });
    }

    #[test]
    fn host_shadow_serves_only_bytes_the_cpu_wrote_last() {
        let mut shadow = HostShadow::new(1000, 0);
        assert!(shadow.get(0, 16).is_none(), "nothing written yet");
        assert!(!shadow.write(0, &[1; 1000]));
        assert_eq!(shadow.get(250, 12), Some(&[1u8; 12][..]));
        assert!(shadow.get(990, 11).is_none(), "out of bounds");

        // GPU writes to block 4 (`256..320`) hide any range touching it.
        shadow.mark_stale(300, 4);
        assert!(shadow.get(255, 2).is_none());
        assert!(shadow.get(0, 256).is_some() && shadow.get(320, 680).is_some());
        // Rewriting part of the block is not enough to know the rest of it.
        assert!(!shadow.write(300, &[2; 64]));
        assert!(shadow.get(300, 64).is_none());
        assert!(shadow.write(256, &[3; 64]));
        assert_eq!(shadow.get(256, 64), Some(&[3u8; 64][..]));

        // The short last block counts as rewritten once its end is reached.
        shadow.mark_all_stale();
        assert!(shadow.write(768, &[4; 232]));
        assert_eq!(shadow.get(768, 232), Some(&[4u8; 232][..]));

        // Bytes read back from the GPU keep only what the CPU has not replaced.
        let mut read_back = vec![9u8; 300];
        shadow.overlay(700, &mut read_back);
        assert_eq!(&read_back[..68], &[9u8; 68]);
        assert_eq!(&read_back[68..], &[4u8; 232]);
    }

    #[test]
    fn host_shadow_tracks_ranges_across_mask_words() {
        const BLOCK: usize = super::SHADOW_BLOCK_SIZE;

        let blocks = 200;
        let mut shadow = HostShadow::new(blocks * BLOCK, 0);
        shadow.write(0, &vec![0; blocks * BLOCK]);
        shadow.mark_stale(60 * BLOCK, 100 * BLOCK);
        for block in 0..blocks {
            let stale = (60..160).contains(&block);
            assert_eq!(
                shadow.get(block * BLOCK, BLOCK).is_none(),
                stale,
                "block {block}"
            );
        }
        shadow.mark_stale(0, usize::MAX);
        assert!(shadow.get((blocks - 1) * BLOCK, 1).is_none());
    }

    #[test]
    fn host_shadow_knows_inline_uniform_updates_after_everything_went_stale() {
        for len in [64, 128, 192, 240] {
            let mut shadow = HostShadow::new(4096, 0);
            shadow.mark_all_stale();
            assert!(shadow.write(512, &vec![7; len]), "{len} bytes");
            let known = len / 64 * 64;
            assert_eq!(shadow.get(512, known), Some(&vec![7; known][..]));
            assert!(shadow.get(512, 256).is_none(), "{len} bytes");
            assert!(shadow.get(448, 64).is_none());
        }
    }

    fn slice(offset: usize, len: usize, stg_off: u64) -> MirrorSlice {
        MirrorSlice {
            offset,
            len,
            stg_buf: ash::vk::Buffer::null(),
            stg_off,
        }
    }

    fn spans(slices: &[MirrorSlice]) -> Vec<(usize, usize, u64)> {
        slices
            .iter()
            .map(|m| (m.offset, m.len, m.stg_off))
            .collect()
    }

    #[test]
    fn cutting_mirror_segments_keeps_the_bytes_around_the_hole() {
        use super::{first_overlapping_segment, replace_mirror_segments};

        let mut segments = Vec::new();
        for new in [
            slice(0, 64, 1000),
            slice(128, 64, 2000),
            slice(256, 64, 3000),
        ] {
            insert_mirror_segment(&mut segments, new);
        }
        // Neither gaps nor adjacent bytes count.
        replace_mirror_segments(&mut segments, 64, 128, None);
        assert_eq!(segments.len(), 3);
        replace_mirror_segments(&mut segments, 144, 160, None);
        let expected = [
            (0, 64, 1000),
            (128, 16, 2000),
            (160, 32, 2032),
            (256, 64, 3000),
        ];
        assert_eq!(spans(&segments), expected);
        replace_mirror_segments(&mut segments, 32, 164, None);
        let expected = [(0, 32, 1000), (164, 28, 2036), (256, 64, 3000)];
        assert_eq!(spans(&segments), expected);
        let found = first_overlapping_segment(&segments, 32, 133).map(|m| m.offset);
        assert_eq!(found, Some(164));
        assert!(first_overlapping_segment(&segments, 32, 132).is_none());
        replace_mirror_segments(&mut segments, 170, usize::MAX, None);
        assert_eq!(spans(&segments), [(0, 32, 1000), (164, 6, 2036)]);
    }

    #[test]
    fn composite_parts_only_join_if_their_source_continues() {
        use super::{CompositePlan, CompositeSource, INLINE_COMPOSITE_PARTS, push_composite_part};
        use ash::vk::Handle;

        let mirror =
            |buf: u64, off: u64| CompositeSource::Mirror(ash::vk::Buffer::from_raw(buf), off);
        let mut plan = CompositePlan::new();
        push_composite_part(&mut plan, 0, 64, mirror(1, 512));
        push_composite_part(&mut plan, 64, 128, mirror(1, 576));
        // Other staging bytes, and another staging buffer.
        push_composite_part(&mut plan, 128, 192, mirror(1, 1024));
        push_composite_part(&mut plan, 192, 256, mirror(2, 1088));
        push_composite_part(&mut plan, 256, 300, CompositeSource::Prologue);
        push_composite_part(&mut plan, 300, 400, CompositeSource::Prologue);
        push_composite_part(&mut plan, 400, 500, CompositeSource::Shadow);
        assert!(plan.overflow.is_none());
        let joined: Vec<_> = plan
            .as_slice()
            .iter()
            .map(|&(start, stop, _)| (start, stop))
            .collect();
        assert_eq!(
            joined,
            [(0, 128), (128, 192), (192, 256), (256, 400), (400, 500)]
        );

        // Exceeding `INLINE_COMPOSITE_PARTS` spills seamlessly to `Vec`.
        let mut big = CompositePlan::new();
        for i in 0..(INLINE_COMPOSITE_PARTS + 4) {
            let src = if i % 2 == 0 {
                CompositeSource::Shadow
            } else {
                CompositeSource::Prologue
            };
            push_composite_part(&mut big, i * 16, (i + 1) * 16, src);
        }
        assert!(big.overflow.is_some());
        assert_eq!(big.as_slice().len(), INLINE_COMPOSITE_PARTS + 4);
        assert_eq!(big.as_slice()[0].0, 0);
        assert_eq!(
            big.as_slice()[INLINE_COMPOSITE_PARTS + 3].1,
            (INLINE_COMPOSITE_PARTS + 4) * 16
        );
    }

    /// Run `test` on a registry with a buffer of 64 KiB.
    fn with_buffer(test: impl FnOnce(&VulkanDevice, &BufferRegistry, BufferHandle)) {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = std::sync::Arc::new(device);
        let registry = BufferRegistry::default();
        registry.attach_device(&device);
        let handle = registry.create(&device, 65_536).expect("create buffer");
        test(&device, &registry, handle);
        registry.clear(&device);
    }

    /// Offset, length and staging offset of the uploads that `handle` remembers.
    fn retained(registry: &BufferRegistry, handle: BufferHandle) -> Vec<(usize, usize, u64)> {
        let buffers = registry.buffers.lock();
        spans(&buffers.get(handle).expect("buffer").sub_uploaded_slices)
    }

    #[test]
    fn uploads_are_retained_until_the_gpu_may_overwrite_them() {
        with_buffer(|_, registry, handle| {
            let refill = || {
                let mut buffers = registry.buffers.lock();
                let buffer = buffers.get_mut(handle).expect("buffer");
                buffer.sub_uploaded_slices.clear();
                buffer.retain_sub_upload(5, 1, slice(0, 64, 1000));
                // Continues the one before in both buffers, unlike the next two.
                buffer.retain_sub_upload(5, 1, slice(64, 64, 1064));
                buffer.retain_sub_upload(5, 1, slice(128, 64, 2000));
                buffer.retain_sub_upload(5, 1, slice(1024, 64, 2064));
                drop(buffers);
            };
            refill();
            let all = [(0, 128, 1000), (128, 64, 2000), (1024, 64, 2064)];
            assert_eq!(retained(registry, handle), all);

            // The newest upload of a byte wins.
            let mark = |mark: &dyn Fn(&mut super::VulkanBuffer)| {
                mark(registry.buffers.lock().get_mut(handle).expect("buffer"));
                retained(registry, handle)
            };
            let newer = mark(&|b| b.retain_sub_upload(5, 1, slice(32, 32, 3000)));
            assert_eq!(newer[..3], [(0, 32, 1000), (32, 32, 3000), (64, 64, 1064)]);

            refill();
            let left = mark(&|b| b.mark_real_gpu_written_range(5, 4, 120, 16));
            assert_eq!(left, [(0, 120, 1000), (136, 56, 2008), (1024, 64, 2064)]);
            // Uploads without a staging copy replace the bytes as well.
            let left = mark(&|b| b.mark_gpu_update(5, 4, 0, &[0; 64]));
            assert_eq!(left, [(64, 56, 1064), (136, 56, 2008), (1024, 64, 2064)]);
            // Reads do not matter, but writes reach everything behind the offset.
            let left = mark(&|b| b.note_storage_reach(5, 4, 0, false));
            assert_eq!(left.len(), 3);
            let left = mark(&|b| b.note_storage_reach(5, 4, 1040, true));
            assert_eq!(left[2], (1024, 16, 2064));
            let left = mark(&|b| b.note_storage_reach(5, 4, 128, true));
            assert_eq!(left, [(64, 56, 1064)]);

            refill();
            assert_eq!(mark(&|b| b.mark_real_gpu_written(5)), []);
            // Even if the whole buffer already counts as written.
            refill();
            let left = mark(&|b| b.mark_real_gpu_written_range(5, 4, 128, 1024));
            assert_eq!(left, [(0, 128, 1000)]);
        });
    }

    #[test]
    fn retained_uploads_end_with_the_submission_and_with_raw_writes() {
        with_buffer(|_, registry, handle| {
            let mut buffers = registry.buffers.lock();
            let buffer = buffers.get_mut(handle).expect("buffer");
            let upload = slice(0, 64, 1000);

            buffer.retain_sub_upload(5, 1, upload);
            buffer.sync_sub_uploads(5, 1);
            assert_eq!(buffer.sub_uploaded_slices.len(), 1);
            buffer.sync_sub_uploads(6, 1);
            assert!(buffer.sub_uploaded_slices.is_empty());

            // Raw writes only hit buffers whose address the guest knows.
            buffer.retain_sub_upload(6, 1, upload);
            buffer.sync_sub_uploads(6, 2);
            assert_eq!(buffer.sub_uploaded_slices.len(), 1);
            buffer.bda_exposed = true;
            buffer.sync_sub_uploads(6, 2);
            assert_eq!(buffer.sub_uploaded_slices.len(), 1);
            buffer.sync_sub_uploads(6, 3);
            assert!(buffer.sub_uploaded_slices.is_empty());
            // An upload after the write is as good as any.
            buffer.retain_sub_upload(6, 3, upload);
            buffer.sync_sub_uploads(6, 3);
            assert_eq!(buffer.sub_uploaded_slices.len(), 1);

            // Writes to a sparse buffer are not noted in the ones it is made of.
            let sparse_alias = BufferHandle::from_raw(999);
            buffer.sparse_alias_ranges.push((sparse_alias, 0, 64));
            buffer.sync_sub_uploads(6, 3);
            assert!(buffer.sub_uploaded_slices.is_empty());
            buffer.retain_sub_upload(6, 3, upload);
            assert!(buffer.sub_uploaded_slices.is_empty());
            buffer.remove_sparse_aliases(sparse_alias);
            buffer.bda_exposed = false;
            drop(buffers);
        });
    }

    #[test]
    fn a_buffer_forgets_its_oldest_uploads_first() {
        use super::MAX_SUB_UPLOADS;

        with_buffer(|_, registry, handle| {
            let mut buffers = registry.buffers.lock();
            let buffer = buffers.get_mut(handle).expect("buffer");
            // Every other 64 bytes, so that no two of them continue each other.
            let upload = |i: usize| slice(i * 128, 64, (i * 64) as u64);
            for i in 0..=MAX_SUB_UPLOADS {
                buffer.retain_sub_upload(5, 1, upload(i));
            }
            assert_eq!(buffer.sub_uploaded_slices.len(), MAX_SUB_UPLOADS);
            assert_eq!(buffer.sub_uploaded_slices[0].offset, 128);
            // Back at the start of the ring.
            buffer.retain_sub_upload(5, 1, upload(0));
            assert_eq!(buffer.sub_uploaded_slices.len(), MAX_SUB_UPLOADS);
            let offsets = [0, 1].map(|i| buffer.sub_uploaded_slices[i].offset);
            assert_eq!(offsets, [0, 256]);
            // Splitting one adds two at once.
            let split = slice(256 + 16, 16, 1 << 20);
            buffer.retain_sub_upload(5, 1, split);
            assert_eq!(buffer.sub_uploaded_slices.len(), MAX_SUB_UPLOADS);
            assert!(
                spans(&buffer.sub_uploaded_slices).contains(&(272, 16, 1 << 20)),
                "never the new one"
            );
            drop(buffers);
        });
    }

    #[test]
    fn uploads_outside_a_pass_are_retained_if_a_staging_copy_remains() {
        with_buffer(|device, registry, handle| {
            device
                .recorder()
                .ensure_recording(device)
                .expect("command buffer");
            let sub_id = device.current_submission_id_fast();
            let retired = device.retired_submission_id_fast();
            let set = |offset: usize, data: &[u8]| {
                registry.set_data(handle, offset, data);
                retained(registry, handle)
                    .iter()
                    .map(|&(offset, len, _)| (offset, len))
                    .collect::<Vec<_>>()
            };
            // Used by the open command buffer, so uploads have to go into it.
            registry.mark_ranges_used(&[(handle, 0, usize::MAX)], sub_id, retired);
            assert_eq!(set(0, &[0; 64]), [(0, 64)]);
            // Having to write that mirror back outside a pass keeps later uploads from
            // being mirrored, but not from being retained.
            device.end_render_pass_reason(5);
            assert!(!device.recorder().is_mirror_carry_enabled());
            assert_eq!(set(0, &[1; 8192]), [(0, 8192)]);
            // `vkCmdUpdateBuffer` leaves none.
            assert_eq!(set(64, &[2; 64]), [(0, 64), (128, 8064)]);

            // Storage bindings that stay resolved may write again at any time.
            registry.note_storage_reach(&[(handle, 32_768, 16)], sub_id, retired, true);
            assert_eq!(set(32_768, &[3; 8192]), [(0, 64), (128, 8064)]);
            registry.mark_gpu_written_ranges(&[(handle, 16_384, 16)], sub_id, retired);
            assert_eq!(set(16_384, &[4; 8192]), [(0, 64), (128, 8064)]);

            device.flush_and_wait().expect("drain uploads");
            assert_eq!(registry.get_data_synced(handle, 64, 64), [2; 64]);
            assert_eq!(registry.get_data_synced(handle, 128, 64), [1; 64]);
        });
    }

    #[test]
    fn the_last_raw_write_belongs_to_the_submission_that_was_active() {
        with_buffer(|device, registry, _| {
            let before = registry.last_bda_write_sub();
            device.note_bda_write();
            let sub_id = device.current_submission_id_fast();
            assert!(before <= sub_id);
            assert_eq!(registry.last_bda_write_sub(), sub_id);
            device
                .recorder()
                .ensure_recording(device)
                .expect("command buffer");
            device.flush_and_wait().expect("submit");
            assert!(device.current_submission_id_fast() > sub_id);
            assert_eq!(registry.last_bda_write_sub(), sub_id);
        });
        assert_eq!(BufferRegistry::default().last_bda_write_sub(), 0);
    }

    #[test]
    fn only_gpu_heavy_buffers_prefer_vram() {
        let prefers = |access| prefers_vram(access, MIN_VRAM_BUFFER_SIZE, || false);
        assert!(prefers(BufferAccess::DEFAULT));
        assert!(prefers(
            BufferAccess::DEVICE_MEMORY | BufferAccess::SPARSE_COMPATIBLE
        ));
        for access in [
            BufferAccess::HOST_MEMORY,
            BufferAccess::DEVICE_MEMORY_MAPPED,
            BufferAccess::STREAM,
            BufferAccess::DEVICE_MEMORY | BufferAccess::STREAM,
        ] {
            assert!(!prefers(access), "{access:?}");
        }
    }

    #[test]
    fn small_buffers_stay_in_host_memory() {
        for access in [BufferAccess::DEFAULT, BufferAccess::DEVICE_MEMORY] {
            for size in [0, 4096, 57_344, MIN_VRAM_BUFFER_SIZE - 1] {
                assert!(
                    !prefers_vram(access, size, || false),
                    "{access:?} of {size} bytes"
                );
            }
        }
    }

    #[test]
    fn unhinted_buffers_leave_scarce_vram_to_textures() {
        let size = 16 * MIN_VRAM_BUFFER_SIZE;
        assert!(!prefers_vram(BufferAccess::DEFAULT, size, || true));
        assert!(prefers_vram(BufferAccess::DEVICE_MEMORY, size, || true));

        assert_eq!(MIN_FREE_VRAM_MIB, 384);
        assert!(!is_vram_scarce(0, 1000, 1000 + MIN_FREE_VRAM_MIB));
        assert!(is_vram_scarce(0, 1001, 1000 + MIN_FREE_VRAM_MIB));
        assert!(is_vram_scarce(0, 3300, 3214), "over budget");
        assert!(
            !is_vram_scarce(1024 * 1024 * 1024, 2900, 2900 + MIN_FREE_VRAM_MIB),
            "textures spilled earlier do not keep buffers out of free VRAM"
        );
        assert!(
            !is_vram_scarce(MAX_LIVE_SPILL_BEFORE_SCARCE_BYTES, 0, 0),
            "live spill at or below 64 MiB does not starve buffers"
        );
        assert!(
            is_vram_scarce(MAX_LIVE_SPILL_BEFORE_SCARCE_BYTES + 1, 0, 0),
            "without a budget, live spill above 64 MiB reserves VRAM for textures"
        );
    }

    #[test]
    fn vram_buffers_round_trip_without_a_mapping() {
        const SIZE: usize = MIN_VRAM_BUFFER_SIZE;
        let Ok(mut device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        device.force_vram_buffers();
        let device = std::sync::Arc::new(device);
        let registry = BufferRegistry::default();
        registry.attach_device(&device);
        let create = || {
            registry
                .create_with_access(&device, SIZE, BufferAccess::DEVICE_MEMORY)
                .expect("create buffer")
        };
        let (a, b) = (create(), create());

        let mut expected: Vec<u8> = (0..SIZE).map(|i| u8::try_from(i % 251).unwrap()).collect();
        registry.set_data(a, 0, &expected);
        // Overlaps an upload that has not executed yet, so it must land after it.
        registry.set_data(a, 100, &[0xEE; 50]);
        expected[100..150].fill(0xEE);
        assert_eq!(registry.get_data(a, 0, SIZE), expected, "CPU-known bytes");

        // As if a shader had written the buffer: reads must come from the GPU.
        let distrust = |handle| {
            registry.mark_gpu_written_ranges(
                &[(handle, 0, usize::MAX)],
                device.current_submission_id_fast(),
                device.retired_submission_id_fast(),
            );
        };
        distrust(a);
        assert_eq!(registry.get_data(a, 0, SIZE), expected, "bytes on the GPU");

        registry.copy(a, b, 96, 32, 64);
        registry.fill(b, 200, 16, 0xAABB_CCDD);
        distrust(b);
        assert_eq!(registry.get_data(b, 32, 64), &expected[96..160]);
        assert_eq!(
            registry.get_data(b, 200, 16),
            [0xDD, 0xCC, 0xBB, 0xAA].repeat(4)
        );

        device.flush_and_wait().expect("flush");
        assert_eq!(registry.get_data_synced(a, 90, 20), &expected[90..110]);

        // The guest reads it back, so its owner moves it to host memory: a new
        // buffer takes over the bytes, and the old one goes away.
        let demoted = registry
            .create_with_access(&device, SIZE, BufferAccess::HOST_MEMORY)
            .expect("create host buffer");
        registry.copy(a, demoted, 0, 0, SIZE);
        registry.delete(&device, a);
        device.flush_and_wait().expect("flush copy");
        {
            let mut buffers = registry.buffers.lock();
            let buffer = buffers.get_mut(demoted).expect("demoted");
            assert!(!buffer.is_unmapped_vram());
            drop(buffers);
        }
        assert_eq!(registry.get_data_synced(demoted, 0, SIZE), expected);

        registry.delete(&device, demoted);
        registry.delete(&device, b);
        assert_eq!(device.vram_buffer_bytes(), 0, "reservations returned");
        registry.clear(&device);
    }

    /// Take a readback snapshot like the renderer does, returning its submission.
    fn snapshot(
        device: &VulkanDevice,
        registry: &BufferRegistry,
        handle: BufferHandle,
        offset: usize,
        len: usize,
        meanwhile: impl FnOnce(),
    ) -> u64 {
        let (buf, _) = registry.vk_buffer_and_size(handle).expect("buffer");
        let (sub_id, retired) = device
            .recorder()
            .snapshot_buffer_for_readback_tracked(device, buf, offset, len, 1, Box::new(|_| {}))
            .expect("snapshot");
        meanwhile();
        registry.mark_ranges_used(&[(handle, offset, len)], sub_id, retired);
        sub_id
    }

    /// Run `test` on a registry with two VRAM buffers of 64 KiB. The first one is filled
    /// with the second array, and the CPU does not know that anymore.
    fn with_vram_buffers(
        test: impl FnOnce(&VulkanDevice, &BufferRegistry, [BufferHandle; 2], &[u8]),
    ) {
        const SIZE: usize = MIN_VRAM_BUFFER_SIZE;
        let Ok(mut device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        device.force_vram_buffers();
        let device = std::sync::Arc::new(device);
        let registry = BufferRegistry::default();
        registry.attach_device(&device);
        let buffers = [(); 2].map(|()| {
            registry
                .create_with_access(&device, SIZE, BufferAccess::DEVICE_MEMORY)
                .expect("create buffer")
        });
        let bytes: Vec<u8> = (0..SIZE).map(|i| u8::try_from(i % 251).unwrap()).collect();
        registry.set_data(buffers[0], 0, &bytes);
        write_on_gpu(&device, &registry, buffers[0], 0, SIZE);
        test(&device, &registry, buffers, &bytes);
        registry.clear(&device);
        assert!(!has_kept_snapshot(&device, buffers[0]));
    }

    /// Pretend that the GPU writes `[offset, offset + len)` of `handle`.
    fn write_on_gpu(
        device: &VulkanDevice,
        registry: &BufferRegistry,
        handle: BufferHandle,
        offset: usize,
        len: usize,
    ) {
        registry.mark_gpu_written_ranges(
            &[(handle, offset, len)],
            device.current_submission_id_fast(),
            device.retired_submission_id_fast(),
        );
    }

    /// Whether the readback ring keeps a snapshot of the 64 bytes at 1024, however old.
    fn has_kept_snapshot(device: &VulkanDevice, handle: BufferHandle) -> bool {
        let ring = device.readback_ring().lock();
        ring.find_retired_slice(handle, 1024, 64, 0).is_some()
    }

    #[test]
    fn retired_readback_snapshots_serve_later_reads() {
        with_vram_buffers(|device, registry, [data, other], bytes| {
            let read = |offset, len| registry.read_retired_snapshot(device, data, offset, len);
            snapshot(device, registry, data, 1024, 4096, || {});
            assert_eq!(read(1024, 4096), None, "not retired yet");
            device.flush_and_wait().expect("flush");
            if !has_kept_snapshot(device, data) {
                eprintln!("skipping: buffers do not live in VRAM");
                return;
            }
            assert_eq!(read(1024, 4096).as_deref(), Some(&bytes[1024..5120]));
            assert_eq!(read(3000, 100).as_deref(), Some(&bytes[3000..3100]));
            for (offset, len) in [(1023, 2), (5119, 2), (0, 65_536), (8192, 64)] {
                assert_eq!(read(offset, len), None);
            }
            let ring = device.readback_ring();
            assert!(ring.lock().find_retired_slice(other, 1024, 64, 0).is_none());

            // Without any writes, a newer one that is still on its way changes nothing.
            snapshot(device, registry, data, 1024, 4096, || {});
            assert_eq!(read(1024, 4096).as_deref(), Some(&bytes[1024..5120]));

            // Around bytes written by the CPU, which knows the others from the snapshot.
            registry.set_data(data, 2048, &[0xEE; 512]);
            assert_eq!(read(1024, 4096), None);
            assert_eq!(read(2047, 2), None);
            assert_eq!(read(1024, 1024).as_deref(), Some(&bytes[1024..2048]));
            assert_eq!(read(2560, 2560).as_deref(), Some(&bytes[2560..5120]));
            device.flush_and_wait().expect("flush");
            let mut expected = bytes[1024..5120].to_vec();
            expected[1024..1536].fill(0xEE);
            assert_eq!(registry.get_data_synced(data, 1024, 4096), expected);

            // A buffer that is gone leaves nothing behind, not even on its way.
            snapshot(device, registry, data, 1024, 64, || {});
            assert!(has_kept_snapshot(device, data));
            registry.delete(device, data);
            assert!(!has_kept_snapshot(device, data));
            device.flush_and_wait().expect("flush");
            assert!(!has_kept_snapshot(device, data));
        });
    }

    #[test]
    fn readback_snapshots_older_than_a_gpu_write_are_not_served() {
        with_vram_buffers(|device, registry, [data, other], bytes| {
            let read = || registry.read_retired_snapshot(device, data, 1024, 64);
            let fresh = |meanwhile: &dyn Fn()| {
                snapshot(device, registry, data, 1024, 64, meanwhile);
                device.flush_and_wait().expect("flush");
            };
            fresh(&|| {});
            if !has_kept_snapshot(device, data) {
                eprintln!("skipping: buffers do not live in VRAM");
                return;
            }
            assert_eq!(read().as_deref(), Some(&bytes[1024..1088]));

            // Even once the write has retired, and no longer shows up in the tracking.
            registry.set_data(other, 0, &vec![0x5A; 65_536]);
            write_on_gpu(device, registry, other, 0, 65_536);
            registry.copy(other, data, 0, 0, 2048);
            assert_eq!(read(), None);
            device.flush_and_wait().expect("flush");
            assert!(has_kept_snapshot(device, data), "but it is stale");
            assert_eq!(read(), None);
            assert_eq!(registry.get_data_synced(data, 1024, 64), [0x5A; 64]);

            // The copy and a later write are part of the same submission.
            fresh(&|| {});
            assert_eq!(read().as_deref(), Some(&[0x5A; 64][..]));
            snapshot(device, registry, data, 1024, 64, || {});
            write_on_gpu(device, registry, data, 1000, 25);
            device.flush_and_wait().expect("flush");
            assert_eq!(read(), None);
            write_on_gpu(device, registry, data, 0, usize::MAX);
            assert_eq!(read(), None);

            // Written before the snapshot was attributed to the buffer.
            fresh(&|| write_on_gpu(device, registry, data, 1024, 64));
            assert_eq!(read(), None);

            // Storage bindings may reach anything behind their start.
            fresh(&|| {});
            assert!(read().is_some());
            let (sub_id, retired) = (
                device.current_submission_id_fast(),
                device.retired_submission_id_fast(),
            );
            registry.note_storage_reach(&[(data, 0, 16)], sub_id, retired, false);
            registry.note_storage_reach(&[(data, 1088, 16)], sub_id, retired, true);
            assert!(read().is_some());
            registry.note_storage_reach(&[(data, 0, 16)], sub_id, retired, true);
            assert_eq!(read(), None);
        });
    }

    #[test]
    fn raw_writes_outdate_readback_snapshots_of_exposed_buffers() {
        with_vram_buffers(|device, registry, [data, _], _| {
            let read = || registry.read_retired_snapshot(device, data, 1024, 64);
            snapshot(device, registry, data, 1024, 64, || {});
            // Recorded after the copy, in the same submission.
            device.note_bda_write();
            device.flush_and_wait().expect("flush");
            if !has_kept_snapshot(device, data) {
                eprintln!("skipping: buffers do not live in VRAM");
                return;
            }
            assert!(read().is_some(), "no shader knows its address");
            let expose = |exposed| {
                let mut buffers = registry.buffers.lock();
                buffers.get_mut(data).expect("buffer").bda_exposed = exposed;
                drop(buffers);
            };
            expose(true);
            assert_eq!(read(), None);
            snapshot(device, registry, data, 1024, 64, || {});
            device.flush_and_wait().expect("flush");
            assert!(read().is_some());
            device.note_bda_write();
            assert_eq!(read(), None);
            expose(false);
        });
    }

    #[test]
    fn a_kept_readback_snapshot_makes_bindings_of_the_buffer_resolve_again() {
        with_vram_buffers(|device, registry, [data, _], _| {
            let before = device.mirror_bucket_gen_fast(data);
            snapshot(device, registry, data, 1024, 64, || {});
            let kept = !registry
                .buffers
                .lock()
                .get(data)
                .expect("buffer")
                .readback_snapshots
                .is_empty();
            assert_eq!(device.mirror_bucket_gen_fast(data) != before, kept);
        });
    }

    #[test]
    fn mirror_segments_keep_newest_bytes_per_range() {
        let slice = |offset: usize, len: usize, stg_off: u64| MirrorSlice {
            offset,
            len,
            stg_buf: ash::vk::Buffer::null(),
            stg_off,
        };
        // Replay overlapping writes against a byte-accurate model. Each write gets
        // its own staging region, so a staging offset identifies the writer.
        let writes = [
            (256usize, 256usize),
            (0, 64),
            (300, 20),
            (512, 128),
            (250, 12),
            (60, 200),
            (256, 256),
            (0, 640),
            (639, 1),
            (100, 0x100),
        ];
        let mut segments: Vec<MirrorSlice> = Vec::new();
        let mut model = vec![None::<u64>; 1024];
        for (i, &(offset, len)) in writes.iter().enumerate() {
            let base = (i as u64 + 1) * 4096;
            insert_mirror_segment(&mut segments, slice(offset, len, base));
            for (k, cell) in model[offset..offset + len].iter_mut().enumerate() {
                *cell = Some(base + k as u64);
            }

            let mut seen = vec![None::<u64>; model.len()];
            let mut prev_end = 0;
            for seg in &segments {
                assert!(seg.len > 0 && seg.offset >= prev_end, "sorted and disjoint");
                prev_end = seg.offset + seg.len;
                for k in 0..seg.len {
                    seen[seg.offset + k] = Some(seg.stg_off + k as u64);
                }
            }
            assert_eq!(seen, model, "after write #{i}");
        }
    }

    /// A registry that other threads can use too, and a mapped buffer of `size` bytes.
    fn shared_registry(
        size: usize,
        attached: bool,
    ) -> Option<(Arc<VulkanDevice>, Arc<BufferRegistry>, BufferHandle)> {
        let Ok(device) = VulkanDevice::new().map(Arc::new) else {
            eprintln!("skipping: Vulkan unavailable");
            return None;
        };
        let registry = Arc::new(BufferRegistry::default());
        if attached {
            registry.attach_device(&device);
        }
        let handle = registry.create(&device, size).expect("create buffer");
        Some((device, registry, handle))
    }

    /// Run `access`, and `during` right before it accesses mapped memory.
    fn with_mapped_access<T>(during: impl FnOnce() + 'static, access: impl FnOnce() -> T) -> T {
        let ran = std::rc::Rc::new(std::cell::Cell::new(false));
        let running = std::rc::Rc::clone(&ran);
        BEFORE_MAPPED_ACCESS.set(Some(Box::new(move || {
            during();
            running.set(true);
        })));
        let result = access();
        assert!(ran.get(), "mapped memory was not accessed");
        result
    }

    /// Run `access`, and check that it does not lock the registry for its access to mapped
    /// memory, unless `locked`.
    fn check_mapped_access<T>(
        registry: &Arc<BufferRegistry>,
        locked: bool,
        access: impl FnOnce() -> T,
    ) -> T {
        let shared = Arc::clone(registry);
        let during = move || {
            assert_eq!(shared.buffers.is_locked(), locked, "registry lock");
            assert!(shared.mapping_gate.try_write().is_none(), "mapping gate");
        };
        with_mapped_access(during, access)
    }

    fn is_host_coherent(registry: &BufferRegistry, handle: BufferHandle) -> bool {
        let buffers = registry.buffers.lock();
        buffers.get(handle).expect("buffer").is_host_coherent
    }

    #[test]
    fn mapped_memory_is_read_and_filled_without_the_registry_lock() {
        const SIZE: usize = 8192;
        for attached in [false, true] {
            let Some((device, registry, handle)) = shared_registry(SIZE, attached) else {
                return;
            };
            // Only memory that needs flushes stays locked, and only if they are done.
            let locked = attached && !is_host_coherent(&registry, handle);
            let mut model = vec![0; SIZE];
            for (i, (offset, size)) in [
                (0, SIZE),
                (0, 16),
                (3, 5),
                (1, 1),
                (4, 7),
                (18, 1001),
                (4096, 2048),
                (SIZE - 3, 100),
                (SIZE - 8, usize::MAX),
            ]
            .into_iter()
            .enumerate()
            {
                let value = 0xA0B0_C0D0 + u32::try_from(i).expect("index");
                check_mapped_access(&registry, locked, || {
                    registry.fill(handle, offset, size, value);
                });
                let end = offset.saturating_add(size).min(SIZE);
                for (i, byte) in model[offset..end].iter_mut().enumerate() {
                    *byte = value.to_le_bytes()[i % 4];
                }
                let read = |offset, size| {
                    let bytes = check_mapped_access(&registry, false, || {
                        registry.get_data(handle, offset, size)
                    });
                    let synced = check_mapped_access(&registry, false, || {
                        registry.get_data_synced(handle, offset, size)
                    });
                    assert_eq!(bytes, synced);
                    bytes
                };
                assert!(read(offset, size) == model[offset..end], "{offset}+{size}");
                assert!(read(0, SIZE) == model, "around {offset}+{size}");
            }

            // Nothing there to access.
            for (offset, size) in [(0, 0), (SIZE, 4), (usize::MAX, 4)] {
                registry.fill(handle, offset, size, 0);
                assert_eq!(registry.get_data(handle, offset, size), []);
                assert_eq!(registry.get_data_synced(handle, offset, size), []);
            }
            assert!(registry.get_data(handle, 0, SIZE) == model);
            registry.clear(&device);
        }
    }

    #[test]
    fn a_fill_counts_as_a_write_once_the_bytes_are_there() {
        let Some((device, registry, handle)) = shared_registry(256, true) else {
            return;
        };
        if !is_host_coherent(&registry, handle) {
            eprintln!("skipping: filled with the registry locked");
            return;
        }
        let before = registry.write_generation(handle);
        let shared = Arc::clone(&registry);
        with_mapped_access(
            move || assert_eq!(shared.write_generation(handle), before),
            || registry.fill(handle, 0, 256, 7),
        );
        assert_ne!(registry.write_generation(handle), before);
        registry.clear(&device);
    }

    #[test]
    fn deleting_a_buffer_waits_for_accesses_to_its_memory() {
        for fill in [false, true] {
            let Some((device, registry, handle)) = shared_registry(4096, true) else {
                return;
            };
            if fill && !is_host_coherent(&registry, handle) {
                eprintln!("skipping: filled with the registry locked");
                return;
            }
            registry.set_data(handle, 0, &[0x5A; 4096]);

            let (done_tx, done_rx) = std::sync::mpsc::channel();
            let done = std::rc::Rc::new(done_rx);
            let pending = std::rc::Rc::clone(&done);
            let (shared, shared_device) = (Arc::clone(&registry), Arc::clone(&device));
            let delete_meanwhile = move || {
                let deleting = Arc::clone(&shared);
                std::thread::spawn(move || {
                    deleting.delete(&shared_device, handle);
                    let _ = done_tx.send(());
                });
                let timeout = std::time::Duration::from_millis(50);
                assert!(pending.recv_timeout(timeout).is_err(), "deleted too early");
                // It got as far as it can: nobody finds the buffer any more.
                assert!(shared.vk_buffer(handle).is_none());
            };
            with_mapped_access(delete_meanwhile, || {
                if fill {
                    registry.fill(handle, 0, 4096, 1);
                } else {
                    let bytes = registry.get_data_synced(handle, 0, 4096);
                    assert!(bytes == [0x5A; 4096]);
                }
            });
            done.recv_timeout(std::time::Duration::from_secs(10))
                .expect("deleted");
            registry.clear(&device);
        }
    }

    #[test]
    fn sparse_buffers_are_read_from_their_backings_without_the_registry_lock() {
        use ryujinx_graphics_gal::BufferRange;

        const PAGE: i32 = 65_536;
        const PAGE_LEN: usize = 65_536;
        let Some((device, registry, _)) = shared_registry(256, true) else {
            return;
        };
        let backing = registry
            .create_with_access(&device, 2 * PAGE_LEN, BufferAccess::SPARSE_COMPATIBLE)
            .expect("create backing");
        let readable = registry
            .buffers
            .lock()
            .get(backing)
            .is_some_and(|b| b.is_host_cached && b.mapped_ptr.0.is_some());
        if !device.sparse_buffer_supported() || !readable {
            eprintln!("skipping: no sparse buffers in cached host memory");
            return;
        }
        registry.set_data(backing, 0, &vec![1; PAGE_LEN]);
        registry.set_data(backing, PAGE_LEN, &vec![2; PAGE_LEN]);
        let page = |index: i32| BufferRange {
            handle: backing,
            offset: index * PAGE,
            size: PAGE,
            write: false,
        };
        let sparse = registry
            .create_sparse(&device, &[page(1), page(0)])
            .expect("create sparse buffer");

        let bytes = check_mapped_access(&registry, false, || {
            registry.get_data_synced(sparse, PAGE_LEN - 100, 300)
        });
        assert_eq!(bytes, [[2; 100].as_slice(), &[1; 200]].concat());
        registry.clear(&device);
    }

    #[test]
    fn mapped_memory_can_be_read_while_other_threads_fill_and_delete() {
        const SIZE: usize = 256 * 1024;
        const ROUNDS: u8 = 200;
        let Some((device, registry, handle)) = shared_registry(SIZE, true) else {
            return;
        };
        registry.fill(handle, 0, SIZE, 0);
        let filled = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    while !filled.load(std::sync::atomic::Ordering::Acquire) {
                        let bytes = registry.get_data_synced(handle, 0, SIZE);
                        assert_eq!(bytes.len(), SIZE);
                        // Of one fill or another, but never anything else.
                        assert!(bytes.chunks_exact(4).all(|word| word == [word[0]; 4]));
                        assert!(bytes.iter().all(|&byte| byte <= ROUNDS));
                    }
                });
            }
            for round in 1..=ROUNDS {
                registry.fill(handle, 0, SIZE, u32::from_le_bytes([round; 4]));
                let other = registry.create(&device, 4096).expect("create buffer");
                registry.fill(other, 0, 4096, u32::MAX);
                registry.delete(&device, other);
            }
            filled.store(true, std::sync::atomic::Ordering::Release);
        });
        assert!(registry.get_data(handle, 0, SIZE) == vec![ROUNDS; SIZE]);
        registry.clear(&device);
    }

    #[test]
    fn buffer_set_get_round_trips() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let registry = BufferRegistry::default();

        let handle = registry.create(&device, 256).expect("create buffer");
        let data: Vec<u8> = (0..64u32).map(|i| u8::try_from(i).unwrap()).collect();
        registry.set_data(handle, 16, &data);

        let read = registry.get_data(handle, 16, 64);
        assert_eq!(read, data, "buffer write/read round-trips");

        registry.delete(&device, handle);
        assert!(
            registry.get_data(handle, 0, 1).is_empty(),
            "deleted buffer reads empty"
        );
        registry.clear(&device);
    }

    #[test]
    fn fill_and_copy() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let registry = BufferRegistry::default();
        let a = registry.create(&device, 256).expect("create a");

        // clear_buffer: fill 16 bytes with a 32-bit pattern.
        registry.fill(a, 0, 16, 0xAABB_CCDD);
        let expected: Vec<u8> = (0..16).map(|i| [0xDD, 0xCC, 0xBB, 0xAA][i % 4]).collect();
        assert_eq!(
            registry.get_data(a, 0, 16),
            expected,
            "fill writes the LE pattern"
        );

        // copy_buffer: copy those 16 bytes into a second buffer at an offset.
        let b = registry.create(&device, 256).expect("create b");
        registry.fill(b, 0, 256, 0);
        registry.copy(a, b, 0, 32, 16);
        assert_eq!(
            registry.get_data(b, 32, 16),
            expected,
            "copy moves the bytes"
        );
        assert_eq!(
            registry.get_data(b, 0, 16),
            vec![0u8; 16],
            "untouched region stays zero"
        );

        registry.clear(&device);
    }

    #[test]
    fn range_tracking_allows_disjoint_writes_and_flags_overlap() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let registry = BufferRegistry::default();
        let handle = registry.create(&device, 4096).expect("create ring buffer");

        {
            let mut guard = registry.lock_guard(0, 1);
            let first = guard.vk_buffer_marked_range(handle, 5, 0, 256).is_some();
            let second = guard.vk_buffer_marked_range(handle, 5, 256, 256).is_some();
            drop(guard);
            assert!(first);
            assert!(second);
        }

        {
            let (len_after_merge, overlap_in_use, disjoint_in_use, retired_in_use, final_ranges) = {
                let mut buffers = registry.buffers.lock();
                let buf = buffers.get_mut(handle).expect("buffer");
                // Adjacent [0,256) and [256,512) in sub 5 coalesce into one [0,512) range.
                let len_after_merge = buf.used_ranges_cur.len();
                let overlap_in_use = buf.is_range_in_use(4, 128, 64);
                let disjoint_in_use = buf.is_range_in_use(4, 512, 256);
                let retired_in_use = buf.is_range_in_use(5, 0, 256);
                let final_ranges = (buf.used_ranges_cur.clone(), buf.used_ranges.entries.clone());
                drop(buffers);
                (
                    len_after_merge,
                    overlap_in_use,
                    disjoint_in_use,
                    retired_in_use,
                    final_ranges,
                )
            };
            assert_eq!(len_after_merge, 1);
            assert!(overlap_in_use, "overlapping range in use");
            assert!(
                !disjoint_in_use,
                "disjoint ring range must stay direct-writeable"
            );
            assert!(!retired_in_use, "retired submission prunes range");
            assert_eq!(
                final_ranges,
                (
                    Vec::<(usize, usize)>::new(),
                    Vec::<(u64, usize, usize)>::new()
                )
            );
        }

        registry.clear(&device);
    }

    #[test]
    fn mirror_drain_causes_are_named() {
        use super::{MirrorDrainCause, format_mirror_drains};
        let mut counts = [0; MirrorDrainCause::NAMES.len()];
        assert_eq!(format_mirror_drains(counts), "");
        counts[MirrorDrainCause::BdaLater as usize] = 3;
        counts[MirrorDrainCause::StorageTail as usize] = 2;
        counts[MirrorDrainCause::Indirect as usize] = 1;
        assert_eq!(
            format_mirror_drains(counts),
            "bda_later=3 ssbo_tail=2 indirect=1"
        );
    }

    #[test]
    fn non_bda_mirror_does_not_flag_bda_deferred_mirrors() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        if !device.buffer_device_address_supported() {
            eprintln!("skipping: BDA unavailable");
            return;
        }
        let device = std::sync::Arc::new(device);
        let registry = BufferRegistry::default();
        registry.attach_device(&device);
        let ubo = registry.create(&device, 4096).expect("create ubo");
        let bda_buf = registry.create(&device, 4096).expect("create bda_buf");

        // Mirror an active mid-pass write on a non-BDA buffer by calling
        // `try_alloc_mirror_upload` through `set_data`? Even simpler: verify
        // `get_device_address` promotes an already-mirrored buffer and that
        // non-BDA mirrors leave `has_bda_deferred_mirrors_fast()` false.
        device.set_has_deferred_mirrors(false);
        device.set_has_bda_deferred_mirrors(false);
        {
            let cur_epoch = device.mirror_epoch_fast();
            let mut buffers = registry.buffers.lock();
            buffers.get_mut(ubo).expect("ubo").record_mirror(
                cur_epoch,
                0,
                64,
                ash::vk::Buffer::null(),
                0,
            );
            drop(buffers);
        }
        device.set_has_deferred_mirrors(true);
        assert!(device.has_deferred_mirrors_fast());
        assert!(
            !device.has_bda_deferred_mirrors_fast(),
            "non-BDA mirror must not trip BDA deferred mirror flag"
        );

        // Exposing `ubo` via `get_device_address` while it already has an active
        // mid-pass mirror must conservatively arm `has_bda_deferred_mirrors`.
        let ubo_addr = registry.get_device_address(ubo);
        assert_ne!(ubo_addr, 0);
        assert!(
            device.has_bda_deferred_mirrors_fast(),
            "promoting an actively mirrored buffer to BDA must arm BDA mirror flush"
        );
        assert!(
            device.are_bda_mirrors_published_fast(),
            "shaders have no older contents of a new buffer in their caches"
        );
        // Asking again does not make later writes visible.
        device.set_has_bda_deferred_mirrors(false);
        assert!(!device.are_bda_mirrors_published_fast());
        assert_eq!(registry.get_device_address(ubo), ubo_addr);
        assert!(!device.are_bda_mirrors_published_fast());
        device.set_has_bda_deferred_mirrors(true);

        // Clean state for `bda_buf`: clearing flags leaves both false.
        device.set_has_deferred_mirrors(false);
        device.set_has_bda_deferred_mirrors(false);
        let bda_addr = registry.get_device_address(bda_buf);
        assert_ne!(bda_addr, 0);
        assert!(!device.has_bda_deferred_mirrors_fast());

        registry.clear(&device);
    }

    #[test]
    fn copy_reads_shadow_pages_without_gpu_copy_on_host_cached() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        if !device.host_buffers_are_cached() {
            eprintln!("skipping: non-HOST_CACHED discrete GPU");
            return;
        }
        let device = std::sync::Arc::new(device);
        let registry = BufferRegistry::default();
        registry.attach_device(&device);

        let src = registry.create(&device, 8192).expect("create src");
        let dst = registry.create(&device, 8192).expect("create dst");
        let base_bytes = vec![0x11u8; 8192];
        registry.set_data(src, 0, &base_bytes);
        registry.fill(dst, 0, 8192, 0);

        // Simulate an in-flight mid-pass mirrored upload to `[256..512)` on `src`:
        // shadow page 0 has `0x5A` while canonical mapped memory still has `0x11`,
        // and `src` has an active mirror + unretired `gpu_update` (but NO `real_gpu_written`).
        let updated = [0x5Au8; 256];
        let cur_epoch = device.mirror_epoch_fast().max(1);
        let retired = device.retired_submission_id_fast();
        let future_sub = retired.saturating_add(10);
        {
            if let Some(s) = registry.buffers.lock().get_mut(src) {
                s.update_shadow_pages_for_gpu_write(
                    retired,
                    super::RawWrites::default(),
                    256,
                    &updated,
                );
                s.record_mirror(cur_epoch, 256, 256, ash::vk::Buffer::null(), 0);
                s.mark_gpu_update(future_sub, retired, 256, &updated);
                s.mark_range_used(future_sub, retired, 256, 256);
            } else {
                panic!("src");
            }
        }

        // Copy `[0..4096)` (spanning shadowed page 0) into idle `dst`: must succeed
        // via host shadow copy without marking `dst` as `real_gpu_written`.
        registry.copy(src, dst, 0, 0, 4096);
        let dst_real_written = {
            let mut buffers = registry.buffers.lock();
            buffers
                .get_mut(dst)
                .expect("dst")
                .real_gpu_written_sub_for_range(retired, 0, 4096)
        };
        assert_eq!(
            dst_real_written, 0,
            "host shadow copy must bypass GPU vkCmdCopyBuffer and leave dst clean"
        );
        let out = registry.get_data(dst, 0, 1024);
        assert_eq!(&out[0..256], &[0x11u8; 256]);
        assert_eq!(&out[256..512], &updated);
        assert_eq!(&out[512..1024], &[0x11u8; 512]);

        registry.clear(&device);
    }

    #[test]
    fn insert_sorted_range_monotonic_tail_matches_general_merge() {
        let mut ranges = Vec::new();
        super::VulkanBuffer::insert_sorted_range(&mut ranges, 0, 256);
        super::VulkanBuffer::insert_sorted_range(&mut ranges, 256, 512);
        assert_eq!(ranges, [(0, 512)], "adjacent tail extends O(1)");
        super::VulkanBuffer::insert_sorted_range(&mut ranges, 1024, 1280);
        assert_eq!(
            ranges,
            [(0, 512), (1024, 1280)],
            "disjoint tail appends O(1)"
        );
        super::VulkanBuffer::insert_sorted_range(&mut ranges, 1100, 1536);
        assert_eq!(
            ranges,
            [(0, 512), (1024, 1536)],
            "overlapping tail extends O(1)"
        );
        super::VulkanBuffer::insert_sorted_range(&mut ranges, 512, 1024);
        assert_eq!(ranges, [(0, 1536)], "middle bridge coalesces all ranges");
    }

    #[test]
    fn gpu_buffer_fill_coalesces_disjoint_fills_and_orders_overlapping_waw() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = std::sync::Arc::new(device);
        let registry = BufferRegistry::default();
        registry.attach_device(&device);

        let handle = registry.create(&device, 4096).expect("create buffer");
        // Mark the buffer GPU-used on the active submission so `fill` uses the
        // GPU `vkCmdFillBuffer` path instead of host `memset`.
        let sub_id = device.current_submission_id_fast();
        registry
            .buffers
            .lock()
            .get_mut(handle)
            .expect("buffer")
            .mark_used_whole(sub_id);

        let _ = crate::cb_pool::take_recorded_barrier_count();
        // 4 consecutive disjoint fills must coalesce into 1 single pre-barrier
        // (instead of 4 pre + 4 post = 8 barriers).
        registry.fill(handle, 0, 256, 0x1122_3344);
        registry.fill(handle, 256, 256, 0x5566_7788);
        registry.fill(handle, 512, 256, 0x99AA_BBCC);
        registry.fill(handle, 768, 256, 0xDDEE_FF00);
        assert_eq!(
            crate::cb_pool::take_recorded_barrier_count(),
            1,
            "4 disjoint GPU fills share 1 coalesced upload-batch pre-barrier"
        );

        // An overlapping fill on [256..512) emits a WAW barrier and overwrites
        // the earlier fill deterministically, including unaligned tail bytes.
        registry.fill(handle, 256, 258, 0xCAFE_BABE);
        assert_eq!(
            crate::cb_pool::take_recorded_barrier_count(),
            1,
            "overlapping GPU fill emits 1 WAW transfer barrier"
        );

        device.flush_and_wait().expect("drain GPU fills");
        let data = registry.get_data(handle, 0, 1024);
        assert_eq!(&data[0..4], &0x1122_3344u32.to_le_bytes());
        assert_eq!(&data[256..260], &0xCAFE_BABEu32.to_le_bytes());
        assert_eq!(&data[508..512], &0xCAFE_BABEu32.to_le_bytes());
        // Unaligned 2-byte tail at 512..514 overwritten by low bytes of 0xCAFE_BABE.
        assert_eq!(&data[512..514], &0xCAFE_BABEu32.to_le_bytes()[..2]);
        assert_eq!(&data[516..520], &0x99AA_BBCCu32.to_le_bytes());
        assert_eq!(&data[768..772], &0xDDEE_FF00u32.to_le_bytes());

        registry.clear(&device);
    }

    #[test]
    fn set_data_with_device_host_coherent_fast_path_writes_directly() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = std::sync::Arc::new(device);
        let registry = BufferRegistry::default();
        registry.attach_device(&device);

        let handle = registry
            .create_with_access(&device, 1024, BufferAccess::STREAM)
            .expect("create stream buffer");
        let (is_sparse, is_unmapped, is_quad, shadow_empty, is_coherent, gen_before) = registry
            .buffers
            .lock()
            .get(handle)
            .map(|b| {
                (
                    b.is_sparse(),
                    b.is_unmapped_vram(),
                    b.is_quad_index_source,
                    b.shadow_pages.is_empty(),
                    b.is_host_coherent,
                    b.write_gen,
                )
            })
            .expect("buffer");
        assert!(!is_sparse);
        assert!(!is_unmapped);
        assert!(!is_quad);
        assert!(shadow_empty);

        let payload = [0x5Au8; 128];
        registry.set_data_with_device(Some(&device), handle, 256, &payload);
        let (gen_after, coherent_after) = registry
            .buffers
            .lock()
            .get(handle)
            .map(|b| (b.write_gen, b.is_host_coherent))
            .expect("buffer");
        assert_eq!(gen_after, gen_before.wrapping_add(1));
        assert_eq!(coherent_after, is_coherent);
        assert_eq!(registry.get_data(handle, 256, 128), payload);

        registry.clear(&device);
    }

    #[test]
    fn only_guest_cpu_writes_are_hoisted_past_shaders_reading_raw_addresses() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        if !device.buffer_device_address_supported() {
            eprintln!("skipping: no buffer device addresses");
            return;
        }
        let device = std::sync::Arc::new(device);
        let registry = BufferRegistry::default();
        registry.attach_device(&device);

        let handle = registry.create(&device, 4096).expect("create buffer");
        assert_ne!(registry.get_device_address(handle), 0);
        // As if both an in-flight submitted command buffer and the active one
        // had draws that read raw device addresses, so CPU writes cannot go
        // directly to mapped memory and must hoist ahead of the active CB.
        let sub_id = device.current_submission_id_fast();
        device.record_bda_submission(sub_id);
        device.note_submitted_bda_sub(sub_id);
        let can_hoist = |offset: usize, read_raw: bool, cpu_sync: bool| {
            let retired = device.retired_submission_id_fast();
            let mut buffers = registry.buffers.lock();
            let raw = buffers.raw_writes(&device);
            let hoistable = buffers
                .get_mut(handle)
                .expect("buffer")
                .can_hoist_upload(sub_id, retired, raw, offset, 64, read_raw, cpu_sync);
            drop(buffers);
            hoistable
        };
        assert!(can_hoist(0, false, false));
        assert!(!can_hoist(0, true, false));
        assert!(can_hoist(0, true, true));

        // `(main_update_sub, canonical_gpu_update_sub, whether there are mirrors)`
        let uploads = || {
            registry
                .buffers
                .lock()
                .get(handle)
                .map(|b| {
                    (
                        b.main_update_sub,
                        b.canonical_gpu_update_sub,
                        !b.active_mirrors.is_empty(),
                    )
                })
                .expect("buffer")
        };
        registry.set_data_cpu_sync(Some(&device), handle, 0, &[1; 64]);
        assert_eq!(uploads(), (0, sub_id, false), "ahead of the command buffer");
        registry.set_data_with_device(Some(&device), handle, 256, &[2; 64]);
        let (main_update_sub, _, is_mirrored) = uploads();
        assert!(main_update_sub == sub_id || is_mirrored, "in order");

        // Nothing goes ahead of an earlier upload to the same bytes, but it may join those
        // ahead of the command buffer.
        assert!(!can_hoist(256, true, true));
        assert!(!can_hoist(0, true, false));
        assert!(can_hoist(0, true, true));
        registry.set_data_cpu_sync(Some(&device), handle, 0, &[3; 64]);

        // Nor of what shaders may have written through raw device addresses.
        assert!(can_hoist(512, true, true));
        device.note_bda_write();
        assert!(!can_hoist(512, true, true));

        device.flush_and_wait().expect("drain uploads");
        assert_eq!(registry.get_data_synced(handle, 0, 64), [3u8; 64]);
        assert_eq!(registry.get_data_synced(handle, 256, 64), [2u8; 64]);

        registry.clear(&device);
    }

    #[test]
    fn guest_cpu_writes_write_directly_when_only_active_cb_has_bda() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        if !device.buffer_device_address_supported() {
            eprintln!("skipping: no buffer device addresses");
            return;
        }
        let device = std::sync::Arc::new(device);
        let registry = BufferRegistry::default();
        registry.attach_device(&device);

        let handle = registry.create(&device, 4096).expect("create buffer");
        assert_ne!(registry.get_device_address(handle), 0);
        // Only the still-recording command buffer has BDA; no submitted BDA CB
        // is in flight (`last_submitted_bda_sub <= retired`).
        let sub_id = device.current_submission_id_fast();
        device.record_bda_submission(sub_id);

        let uploads = || {
            registry
                .buffers
                .lock()
                .get(handle)
                .map(|b| {
                    (
                        b.main_update_sub,
                        b.canonical_gpu_update_sub,
                        !b.active_mirrors.is_empty(),
                    )
                })
                .expect("buffer")
        };

        // Guest CPU syncs write mapped memory directly (Vulkan §6.9).
        registry.set_data_cpu_sync(Some(&device), handle, 0, &[1; 64]);
        assert_eq!(uploads(), (0, 0, false), "direct host write");
        registry.set_data_batch_cpu_sync(
            Some(&device),
            handle,
            &[(64, [2u8; 32].as_slice()), (128, &[3; 32])],
        );
        assert_eq!(uploads(), (0, 0, false), "batched direct host write");

        // Non-GuestCpu writes still order after earlier BDA draws in `current_sub`.
        registry.set_data_with_device(Some(&device), handle, 256, &[4; 64]);
        let (main_update_sub, _, is_mirrored) = uploads();
        assert!(main_update_sub == sub_id || is_mirrored, "in order");

        // Once a BDA shader may have written in `current_sub`, guest CPU writes
        // must no longer write directly before the command buffer.
        device.note_bda_write();
        registry.set_data_cpu_sync(Some(&device), handle, 512, &[5; 64]);
        let (main_update_sub, _, is_mirrored) = uploads();
        assert!(main_update_sub == sub_id || is_mirrored, "after raw write");

        device.flush_and_wait().expect("drain uploads");
        assert!(device.last_submitted_bda_sub_fast() >= sub_id);
        assert_eq!(registry.get_data_synced(handle, 0, 64), [1u8; 64]);
        assert_eq!(registry.get_data_synced(handle, 64, 32), [2u8; 32]);
        assert_eq!(registry.get_data_synced(handle, 128, 32), [3u8; 32]);
        assert_eq!(registry.get_data_synced(handle, 256, 64), [4u8; 64]);
        assert_eq!(registry.get_data_synced(handle, 512, 64), [5u8; 64]);

        registry.clear(&device);
    }

    #[test]
    fn cpu_clean_copy_does_not_mark_dst_is_gpu_target() {
        const SIZE: usize = 512 * 1024;

        for uses_vram in [false, true] {
            let Ok(mut device) = VulkanDevice::new() else {
                eprintln!("skipping: Vulkan unavailable");
                return;
            };
            if uses_vram {
                device.force_vram_buffers();
            } else if !device.host_buffers_are_cached() {
                continue;
            }
            let device = std::sync::Arc::new(device);
            let registry = BufferRegistry::default();
            registry.attach_device(&device);
            let create = |access| {
                registry
                    .create_with_access(&device, SIZE, access)
                    .expect("create buffer")
            };
            let state = |handle| {
                registry
                    .buffers
                    .lock()
                    .get(handle)
                    .map(|b| (b.is_gpu_target, b.real_gpu_written_submission))
                    .expect("buffer")
            };
            let dst_access = if uses_vram {
                BufferAccess::DEVICE_MEMORY
            } else {
                BufferAccess::HOST_MEMORY
            };
            let src = create(BufferAccess::HOST_MEMORY);
            let dst = create(dst_access);
            assert_eq!(
                registry
                    .buffers
                    .lock()
                    .get(dst)
                    .map(super::VulkanBuffer::is_unmapped_vram),
                Some(uses_vram)
            );
            let bytes: Vec<u8> = (0..SIZE).map(|i| u8::try_from(i % 251).unwrap()).collect();
            registry.set_data(src, 0, &bytes);

            // More than what is relayed from a CPU copy of a buffer in VRAM.
            registry.copy(src, dst, 0, 0, SIZE);
            assert_eq!(state(dst), (false, 0), "the CPU knew all of it");
            assert_eq!(registry.get_data(dst, 0, SIZE), bytes);

            // The CPU can still do it once the GPU has written the source, but then `dst`
            // holds what the GPU made.
            let sub_id = device.current_submission_id_fast();
            let retired = device.retired_submission_id_fast();
            registry.mark_gpu_written_ranges(&[(src, 0, SIZE)], sub_id, retired);
            device
                .recorder()
                .ensure_recording(&device)
                .expect("command buffer");
            device.flush_and_wait().expect("drain");
            registry.copy(src, dst, 0, 0, 64);
            assert_eq!(state(dst), (true, 0), "passed on by the source");

            // What the GPU copies always counts.
            let other = create(dst_access);
            assert_eq!(state(other), (false, 0));
            let sub_id = device.current_submission_id_fast();
            let retired = device.retired_submission_id_fast();
            registry.mark_gpu_written_ranges(&[(src, 0, SIZE)], sub_id, retired);
            registry.copy(src, other, 0, 0, SIZE);
            assert_eq!(state(other), (true, sub_id));
            device.flush_and_wait().expect("drain copy");
            assert_eq!(registry.get_data_synced(other, 0, SIZE), bytes);

            registry.clear(&device);
        }
    }

    /// A device, and a registry with a buffer of 4 KiB that an already-submitted
    /// in-flight command buffer (and the active one) may read through raw device
    /// addresses, so that the CPU cannot write to it directly.
    fn buffer_read_raw() -> Option<(
        std::sync::Arc<VulkanDevice>,
        BufferRegistry,
        ryujinx_graphics_gal::BufferHandle,
    )> {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return None;
        };
        if !device.buffer_device_address_supported() {
            eprintln!("skipping: no buffer device addresses");
            return None;
        }
        let device = std::sync::Arc::new(device);
        let registry = BufferRegistry::default();
        registry.attach_device(&device);
        let handle = registry.create(&device, 4096).expect("create buffer");
        assert_ne!(registry.get_device_address(handle), 0);
        let sub_id = device.current_submission_id_fast();
        device.record_bda_submission(sub_id);
        device.note_submitted_bda_sub(sub_id);
        Some((device, registry, handle))
    }

    /// Whether every upload to `handle` so far goes ahead of the active command buffer.
    fn is_all_hoisted(
        device: &VulkanDevice,
        registry: &BufferRegistry,
        handle: ryujinx_graphics_gal::BufferHandle,
    ) -> bool {
        let sub_id = device.current_submission_id_fast();
        registry.buffers.lock().get(handle).is_some_and(|b| {
            b.main_update_sub == 0
                && b.active_mirrors.is_empty()
                && b.canonical_gpu_update_sub == sub_id
        })
    }

    #[test]
    fn uploads_to_the_same_range_are_hoisted_until_the_command_buffer_uses_it() {
        let Some((device, registry, handle)) = buffer_read_raw() else {
            return;
        };
        let sub_id = device.current_submission_id_fast();
        let retired = device.retired_submission_id_fast();
        let set = |offset: usize, data: &[u8]| {
            registry.set_data_cpu_sync(Some(&device), handle, offset, data);
        };
        set(0, &[1; 64]);
        set(0, &[2; 64]);
        set(16, &[3; 16]);
        // Only some of the bytes are new.
        set(32, &[4; 64]);
        // The second one leaves nothing of the first one.
        set(128, &[5; 64]);
        set(120, &[6; 80]);
        assert!(is_all_hoisted(&device, &registry, handle));

        let is_in_use = |offset: usize| {
            let mut buffers = registry.buffers.lock();
            let buffer = buffers.get_mut(handle).expect("buffer");
            let in_use = (
                buffer.is_range_in_use(retired, offset, 64),
                buffer.is_used_since(sub_id, offset, 64),
            );
            drop(buffers);
            in_use
        };
        assert_eq!(is_in_use(0), (true, false), "only written ahead of it");
        assert_eq!(is_in_use(1024), (false, false));

        // Draws see what was uploaded before them.
        registry.mark_ranges_used(&[(handle, 0, 32)], sub_id, retired);
        assert_eq!(is_in_use(0), (true, true));
        set(120, &[7; 8]);
        assert!(is_all_hoisted(&device, &registry, handle));
        set(0, &[8; 8]);
        assert!(!is_all_hoisted(&device, &registry, handle));

        device.flush_and_wait().expect("drain uploads");
        let expected = [[8_u8; 8].as_slice(), &[2; 8], &[3; 16], &[4; 64]].concat();
        assert_eq!(registry.get_data_synced(handle, 0, 96), expected);
        let expected = [[7_u8; 8].as_slice(), &[6; 72]].concat();
        assert_eq!(registry.get_data_synced(handle, 120, 80), expected);

        registry.clear(&device);
    }

    #[test]
    fn hoisted_uploads_of_earlier_submissions_count_as_uses() {
        let Some((device, registry, handle)) = buffer_read_raw() else {
            return;
        };
        let mut buffers = registry.buffers.lock();
        let buffer = buffers.get_mut(handle).expect("buffer");
        buffer.mark_prologue_update(5, 4, 0, 64);
        buffer.mark_prologue_update(6, 4, 256, 64);
        let states = [
            buffer.range_in_use_state(4, 6, 0, 64),
            buffer.range_in_use_state(4, 6, 256, 64),
            buffer.range_in_use_state(4, 6, 0, 512),
            buffer.range_in_use_state(5, 6, 0, 64),
            buffer.range_in_use_state(6, 7, 256, 64),
        ];
        drop(buffers);
        assert_eq!(
            states,
            [
                Some((5, false)),
                Some((6, false)),
                Some((6, false)),
                None,
                None
            ]
        );
        registry.clear(&device);
    }

    #[test]
    fn batched_cpu_writes_are_hoisted_together() {
        let Some((device, registry, handle)) = buffer_read_raw() else {
            return;
        };
        let set = |spans: &[(i32, &[u8])]| {
            registry.set_data_batch_cpu_sync(Some(&device), handle, spans);
        };
        set(&[(0, &[1; 64]), (256, &[2; 100]), (4080, &[3; 64])]);
        set(&[(16, &[4; 16]), (300, &[5; 100])]);
        // Later spans win if they overlap.
        set(&[(1024, &[6; 64]), (1040, &[7; 16])]);
        assert!(is_all_hoisted(&device, &registry, handle));

        // One that is in use does not keep the others from going ahead.
        let sub_id = device.current_submission_id_fast();
        let retired = device.retired_submission_id_fast();
        registry.mark_ranges_used(&[(handle, 0, 64)], sub_id, retired);
        set(&[(0, &[8; 8]), (512, &[9; 64])]);
        assert!(!is_all_hoisted(&device, &registry, handle));

        // Without shaders that may have read it, the CPU writes to the buffer itself.
        let idle = registry.create(&device, 256).expect("create buffer");
        registry.set_data_batch_cpu_sync(
            Some(&device),
            idle,
            &[(0, [10; 32].as_slice()), (64, &[11; 32])],
        );

        device.flush_and_wait().expect("drain uploads");
        let expected = [
            (
                0,
                [[8_u8; 8].as_slice(), &[1; 8], &[4; 16], &[1; 32]].concat(),
            ),
            (256, [[2_u8; 44].as_slice(), &[5; 100]].concat()),
            (512, vec![9; 64]),
            (1024, [[6_u8; 16].as_slice(), &[7; 16], &[6; 32]].concat()),
            (4080, vec![3; 16]),
        ];
        for (offset, bytes) in expected {
            assert_eq!(
                registry.get_data_synced(handle, offset, bytes.len()),
                bytes,
                "offset {offset}"
            );
        }
        assert_eq!(registry.get_data_synced(idle, 0, 32), [10_u8; 32]);
        assert_eq!(registry.get_data_synced(idle, 64, 32), [11_u8; 32]);

        registry.clear(&device);
    }

    #[test]
    fn inline_uniform_updates_reach_raw_addresses_once_the_guest_invalidates() {
        use super::{is_bda_ubo_strict, needs_bda_mirror_drain};

        let Some((device, registry, handle)) = buffer_read_raw() else {
            return;
        };
        if is_bda_ubo_strict() {
            eprintln!("skipping: RYUJINX_VK_BDA_STRICT_UBO is set");
            return;
        }
        let sub_id = device.current_submission_id_fast();
        let retired = device.retired_submission_id_fast();
        device
            .recorder()
            .ensure_recording(&device)
            .expect("command buffer");
        assert!(!needs_bda_mirror_drain(&device, true));

        registry.set_data_ubo_inline(Some(&device), handle, 0, &[1; 64]);
        assert!(device.has_deferred_mirrors_fast());
        assert!(!needs_bda_mirror_drain(&device, false));
        assert!(needs_bda_mirror_drain(&device, true), "may overwrite it");
        device.bump_shader_data_inval_gen();
        assert!(needs_bda_mirror_drain(&device, false));
        // Updates after that do not make the first one any newer.
        registry.set_data_ubo_inline(Some(&device), handle, 64, &[2; 64]);
        assert!(needs_bda_mirror_drain(&device, false));

        device.flush_and_wait().expect("drain mirrors");
        assert!(!needs_bda_mirror_drain(&device, true));
        assert_eq!(registry.get_data_synced(handle, 0, 64), [1_u8; 64]);
        assert_eq!(registry.get_data_synced(handle, 64, 64), [2_u8; 64]);

        // Not in buffers that shaders write.
        registry.mark_gpu_written_ranges(&[(handle, 512, 64)], sub_id, retired);
        device.record_bda_submission(device.current_submission_id_fast());
        device
            .recorder()
            .ensure_recording(&device)
            .expect("command buffer");
        registry.set_data_ubo_inline(Some(&device), handle, 0, &[3; 64]);
        assert!(needs_bda_mirror_drain(&device, false));

        registry.clear(&device);
    }

    #[test]
    fn only_composites_read_from_uncached_memory_are_kept_small() {
        use super::{
            CompositeSource, MAX_COMPOSITE_BYTES, MAX_UNCACHED_COMPOSITE_BYTES,
            is_composite_affordable,
        };

        let mirror = CompositeSource::Mirror(ash::vk::Buffer::null(), 0);
        let mapped = CompositeSource::Mapped;
        let is_affordable = |len: usize, is_host_cached: bool, rest: CompositeSource| {
            let plan = [(0, 64, mirror), (64, len, rest)];
            is_composite_affordable(is_host_cached, &plan)
        };
        for rest in [mirror, CompositeSource::Shadow, CompositeSource::Prologue] {
            assert!(is_affordable(MAX_COMPOSITE_BYTES, false, rest));
        }

        // Uncached composites cap ONLY actual `CompositeSource::Mapped` gap bytes
        // against `MAX_UNCACHED_COMPOSITE_BYTES` (8_192), allowing 32 KiB composites
        // whose non-mapped regions come from `Mirror`/`Shadow`/`Prologue`.
        let total_32k = 32_768usize;
        let exact_mapped_32k = [
            (0, total_32k - MAX_UNCACHED_COMPOSITE_BYTES, mirror),
            (total_32k - MAX_UNCACHED_COMPOSITE_BYTES, total_32k, mapped),
        ];
        assert!(is_composite_affordable(false, &exact_mapped_32k));

        let split_mapped_32k = [
            (0, 4_096, mapped),
            (4_096, 16_384, mirror),
            (16_384, 24_576, CompositeSource::Shadow),
            (24_576, 28_672, CompositeSource::Prologue),
            (28_672, 32_768, mapped),
        ];
        assert!(is_composite_affordable(false, &split_mapped_32k));

        let over_mapped_32k = [
            (0, total_32k - MAX_UNCACHED_COMPOSITE_BYTES - 1, mirror),
            (
                total_32k - MAX_UNCACHED_COMPOSITE_BYTES - 1,
                total_32k,
                mapped,
            ),
        ];
        assert!(!is_composite_affordable(false, &over_mapped_32k));
        assert!(is_composite_affordable(true, &over_mapped_32k));

        let split_over_32k = [
            (0, 4_096, mapped),
            (4_096, 28_671, mirror),
            (28_671, 32_768, mapped),
        ];
        assert!(!is_composite_affordable(false, &split_over_32k));
        assert!(is_composite_affordable(true, &split_over_32k));

        assert!(is_affordable(
            64 + MAX_UNCACHED_COMPOSITE_BYTES,
            false,
            mapped
        ));
        assert!(!is_affordable(
            64 + MAX_UNCACHED_COMPOSITE_BYTES + 1,
            false,
            mapped
        ));
        assert!(!is_affordable(MAX_COMPOSITE_BYTES, false, mapped));
        assert!(is_affordable(MAX_COMPOSITE_BYTES, true, mapped));
    }

    #[test]
    fn buffers_the_cpu_leaves_alone_are_marked_used_as_a_whole() {
        use super::{ResolvedBufferRange, STATIC_AFTER_SUBMISSIONS};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = std::sync::Arc::new(device);
        let registry = BufferRegistry::default();
        registry.attach_device(&device);

        let handle = registry.create(&device, 4096).expect("create buffer");
        // Creation counts as a write too, but this is about the one below.
        registry
            .buffers
            .lock()
            .get_mut(handle)
            .expect("buffer")
            .last_cpu_write_sub = 0;
        registry.set_data(handle, 0, &[1; 4096]);

        let retired = device.retired_submission_id_fast();
        let is_whole_marked = |sub_id: u64| {
            let range = registry
                .lock_guard(retired, device.mirror_epoch_fast())
                .vk_buffer_marked_range_mirrorable(&device, handle, sub_id, 256, 64);
            matches!(
                range,
                Some(ResolvedBufferRange::Canonical {
                    whole_marked: true,
                    ..
                })
            )
        };
        let last_busy = device.current_submission_id_fast() + STATIC_AFTER_SUBMISSIONS;
        assert!(!is_whole_marked(last_busy));
        assert!(is_whole_marked(last_busy + 1));

        // Not while the GPU writes to it.
        registry.mark_gpu_written_ranges(&[(handle, 0, 64)], last_busy + 2, retired);
        assert!(!is_whole_marked(last_busy + 2));
        assert!(is_whole_marked(last_busy + 3));

        registry.clear(&device);
    }

    #[test]
    fn sparse_alias_ranges_track_per_range_overlap_and_clean_up_on_delete() {
        use ryujinx_graphics_gal::BufferRange;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = std::sync::Arc::new(device);
        let registry = BufferRegistry::default();
        registry.attach_device(&device);

        // Allocate a 256 KiB sparse-compatible backing buffer (64 KiB page aligned).
        let backing = registry
            .create_with_access(
                &device,
                256 * 1024,
                ryujinx_graphics_gal::BufferAccess::SPARSE_COMPATIBLE,
            )
            .expect("create sparse-compatible backing");

        {
            let buffers = registry.buffers.lock();
            let (any_alias, overlap) = {
                let buf = buffers.get(backing).expect("backing");
                (
                    buf.has_any_sparse_alias(),
                    buf.has_sparse_alias_overlap(0, 65_536),
                )
            };
            drop(buffers);
            assert!(!any_alias);
            assert!(!overlap);
        }

        if device.sparse_buffer_supported() {
            let sparse = registry
                .create_sparse(
                    &device,
                    &[BufferRange {
                        handle: backing,
                        offset: 65_536,
                        size: 65_536,
                        write: false,
                    }],
                )
                .expect("create sparse buffer");

            {
                let buffers = registry.buffers.lock();
                let (any_alias, ov0, ov1, ov2, ov3) = {
                    let buf = buffers.get(backing).expect("backing");
                    (
                        buf.has_any_sparse_alias(),
                        buf.has_sparse_alias_overlap(0, 65_536),
                        buf.has_sparse_alias_overlap(65_536, 4096),
                        buf.has_sparse_alias_overlap(60_000, 10_000),
                        buf.has_sparse_alias_overlap(131_072, 65_536),
                    )
                };
                drop(buffers);
                assert!(any_alias);
                // Only `[65_536..131_072)` is aliased; disjoint regions remain unaliased!
                assert!(!ov0);
                assert!(ov1);
                assert!(ov2);
                assert!(!ov3);
            }

            // Deleting the sparse buffer clears its alias range from the backing buffer!
            registry.delete(&device, sparse);
            {
                let buffers = registry.buffers.lock();
                let (any_alias, ov) = {
                    let buf = buffers.get(backing).expect("backing");
                    (
                        buf.has_any_sparse_alias(),
                        buf.has_sparse_alias_overlap(65_536, 65_536),
                    )
                };
                drop(buffers);
                assert!(!any_alias);
                assert!(!ov);
            }
        } else {
            // Device lacks sparse buffer support: test pure range logic directly.
            let fake_sparse = BufferHandle::from_raw(0xCAFE);
            let mut buffers = registry.buffers.lock();
            let (ov0, ov1, ov2, ov3, any_after) = {
                let buf = buffers.get_mut(backing).expect("backing");
                buf.sparse_alias_ranges.push((fake_sparse, 65_536, 65_536));
                let res = (
                    buf.has_sparse_alias_overlap(0, 65_536),
                    buf.has_sparse_alias_overlap(65_536, 4096),
                    buf.has_sparse_alias_overlap(60_000, 10_000),
                    buf.has_sparse_alias_overlap(131_072, 65_536),
                );
                buf.remove_sparse_aliases(fake_sparse);
                (res.0, res.1, res.2, res.3, buf.has_any_sparse_alias())
            };
            drop(buffers);
            assert!(!ov0);
            assert!(ov1);
            assert!(ov2);
            assert!(!ov3);
            assert!(!any_after);
        }

        registry.clear(&device);
    }

    #[test]
    fn texel_and_readonly_ssbo_buffers_disallow_carried_mirrors_outside_render_pass() {
        use crate::cb_pool::MirrorExposure;
        use std::sync::Arc;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let registry = BufferRegistry::default();
        registry.attach_device(&device);

        let texel_h = registry.create(&device, 4096).expect("texel buffer");
        let ssbo_h = registry.create(&device, 4096).expect("readonly ssbo");
        let ubo_h = registry.create(&device, 4096).expect("ubo");

        registry.mark_used_as_texel_buffer(texel_h);
        registry.mark_used_as_readonly_ssbo(ssbo_h);

        let _ = device.recorder().ensure_recording(&device).expect("record");
        let sub = device.current_submission_id_fast();
        // Mark all three ranges in use by the active submission (outside a render pass).
        for h in [texel_h, ssbo_h, ubo_h] {
            let _ = registry.vk_buffer_marked(h, sub);
        }
        assert!(!device.in_render_pass_fast());

        // Outside a render pass: texel and read-only SSBO updates MUST NOT queue
        // carried mirrors (they write straight to canonical), while plain UBOs may.
        registry.set_data(texel_h, 0, &[0x11; 256]);
        assert!(
            !device.has_deferred_mirrors_fast(),
            "texel buffer update outside render pass must not carry a staging mirror"
        );
        registry.set_data(ssbo_h, 0, &[0x22; 256]);
        assert!(
            !device.has_deferred_mirrors_fast(),
            "read-only SSBO update outside render pass must not carry a staging mirror"
        );
        registry.set_data(ubo_h, 0, &[0x33; 256]);
        assert!(
            device.has_deferred_mirrors_fast(),
            "plain UBO update outside render pass may still carry a staging mirror"
        );

        // Drain the plain UBO mirror, then verify a mid-pass `no_carry` mirror
        // drains immediately at `end_render_pass_keep_mirrors`.
        device.end_render_pass_reason(0);
        assert!(!device.has_deferred_mirrors_fast());
        let ssbo_vk = registry.vk_buffer(ssbo_h).expect("ssbo vk");
        {
            let mut rec = device.recorder();
            let _ = rec.ensure_recording(&device).expect("record");
            assert!(
                rec.try_alloc_mirror_upload(
                    &device,
                    ssbo_vk,
                    0,
                    &[0x44; 64],
                    MirrorExposure::Bindings,
                    true,
                )
                .is_some()
            );
            assert!(device.has_deferred_mirrors_fast());
            rec.end_render_pass_keep_mirrors(&device, 0);
        }
        assert!(
            !device.has_deferred_mirrors_fast(),
            "end_render_pass_keep_mirrors must drain queued no-carry mirrors immediately"
        );

        registry.clear(&device);
    }

    #[test]
    #[allow(clippy::significant_drop_tightening)]
    fn can_hoist_upload_allows_cpu_sync_past_readonly_storage_reach_only() {
        use super::RawWrites;
        use std::sync::Arc;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let registry = BufferRegistry::default();
        registry.attach_device(&device);
        let h = registry
            .create_with_access(&device, 16 * 1024, BufferAccess::HOST_MEMORY)
            .expect("create host buffer");
        let sub_id = 10;
        let retired = 5;
        let raw = RawWrites::default();

        {
            let mut buffers = registry.buffers.lock();
            let buf = buffers.get_mut(h).expect("buffer");
            // Explicit SSBO binding covers [0..1024) while read-only `storage_reach`
            // extends from 0 to buffer end (16 KiB).
            buf.mark_range_used(sub_id, retired, 0, 1024);
            buf.storage_reach.note(sub_id, retired, 0);

            // Disjoint tail [4096..4352):
            // - `cpu_sync = true` (`GuestCpu`) MAY hoist past read-only `storage_reach`.
            assert!(buf.can_hoist_upload(sub_id, retired, raw, 4096, 256, false, true));
            assert!(buf.can_hoist_upload(sub_id, retired, raw, 4096, 256, true, true));
            // - `cpu_sync = false` (`InlineUniform` / `Engine`) MUST NOT hoist past `storage_reach`.
            assert!(!buf.can_hoist_upload(sub_id, retired, raw, 4096, 256, false, false));

            // Overlapping explicit `used_ranges_cur` [512..768): MUST reject both.
            assert!(!buf.can_hoist_upload(sub_id, retired, raw, 512, 256, false, true));
            assert!(!buf.can_hoist_upload(sub_id, retired, raw, 512, 256, false, false));

            // Writable `storage_write_reach` covering [4096..4352): MUST reject both.
            buf.storage_write_reach.note(sub_id, retired, 0);
            assert!(!buf.can_hoist_upload(sub_id, retired, raw, 4096, 256, false, true));
            assert!(!buf.can_hoist_upload(sub_id, retired, raw, 4096, 256, false, false));
        }

        registry.clear(&device);
    }

    #[test]
    fn host_shadow_mark_all_stale_frees_bytes_and_re_allocates_lazily() {
        let mut shadow = HostShadow::new(8192, 0);
        assert_eq!(shadow.bytes.len(), 0);
        assert!(!shadow.write(0, &[0xAA; 1024]));
        assert_eq!(shadow.bytes.len(), 8192);
        assert_eq!(shadow.get(0, 64), Some(&[0xAA; 64][..]));

        shadow.mark_all_stale();
        assert!(
            shadow.bytes.is_empty(),
            "mark_all_stale must release shadow backing bytes"
        );
        assert!(shadow.has_stale);
        assert!(shadow.get(0, 64).is_none());

        // Subsequent partial write lazily re-allocates `bytes` and only marks the
        // overwritten blocks valid; untouched blocks remain stale (`None`).
        assert!(shadow.write(0, &[0x55; 256]));
        assert_eq!(shadow.bytes.len(), 8192);
        assert_eq!(shadow.get(0, 256), Some(&[0x55; 256][..]));
        assert!(shadow.get(256, 256).is_none());
    }

    #[test]
    #[allow(clippy::significant_drop_tightening)]
    fn shadow_caps_tighten_on_small_host_ram_and_prune_respects_active_use() {
        use super::{
            SHADOW_PAGE_SIZE, global_host_shadow_cap_for_ram, max_host_shadow_bytes_for_ram,
            max_shadow_pages_for_ram,
        };
        use std::sync::Arc;
        const SIXTEEN_GIB_KIB: u64 = 16 * 1024 * 1024;
        const THIRTY_TWO_GIB_KIB: u64 = 32 * 1024 * 1024;
        assert_eq!(
            max_host_shadow_bytes_for_ram(Some(SIXTEEN_GIB_KIB)),
            4 * 1024 * 1024
        );
        assert_eq!(
            max_host_shadow_bytes_for_ram(Some(THIRTY_TWO_GIB_KIB)),
            16 * 1024 * 1024
        );
        assert_eq!(max_shadow_pages_for_ram(Some(SIXTEEN_GIB_KIB)), 1024);
        assert_eq!(max_shadow_pages_for_ram(Some(THIRTY_TWO_GIB_KIB)), 4096);
        assert_eq!(
            global_host_shadow_cap_for_ram(Some(SIXTEEN_GIB_KIB)),
            128 * 1024 * 1024
        );
        assert_eq!(
            global_host_shadow_cap_for_ram(Some(THIRTY_TWO_GIB_KIB)),
            512 * 1024 * 1024
        );

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let registry = BufferRegistry::default();
        registry.attach_device(&device);
        let h_idle = registry
            .create_with_access(&device, 16 * 1024, BufferAccess::HOST_MEMORY)
            .expect("idle host buffer");
        let h_busy = registry
            .create_with_access(&device, 16 * 1024, BufferAccess::HOST_MEMORY)
            .expect("busy host buffer");

        let retired = device.retired_submission_id_fast();
        let active_sub = retired.saturating_add(10);
        {
            let mut buffers = registry.buffers.lock();
            let idle = buffers.get_mut(h_idle).expect("idle");
            idle.shadow_pages
                .insert(0, Box::new([0x11; SHADOW_PAGE_SIZE]));
            idle.host_shadow = Some(HostShadow::new(8192, 0));
            idle.host_shadow
                .as_mut()
                .expect("hs")
                .write(0, &[0x22; 128]);
            idle.last_cpu_write_sub = retired;

            let busy = buffers.get_mut(h_busy).expect("busy");
            busy.shadow_pages
                .insert(0, Box::new([0x33; SHADOW_PAGE_SIZE]));
            busy.host_shadow = Some(HostShadow::new(8192, 0));
            busy.host_shadow
                .as_mut()
                .expect("hs")
                .write(0, &[0x44; 128]);
            busy.mark_range_used(active_sub, retired, 0, 256);
        }

        // Global cap = 0 forces eviction of strictly-idle `HostShadow::bytes` while
        // preserving active-submission buffers untouched.
        let freed = registry.prune_idle_shadows_with_cap(&device, 0);
        assert!(
            freed >= SHADOW_PAGE_SIZE + 8192,
            "expected idle shadow_pages + HostShadow freed, got {freed}"
        );
        {
            let buffers = registry.buffers.lock();
            let idle = buffers.get(h_idle).expect("idle");
            assert!(idle.shadow_pages.is_empty());
            assert_eq!(idle.host_shadow.as_ref().expect("hs").bytes.len(), 0);
            let busy = buffers.get(h_busy).expect("busy");
            assert_eq!(busy.shadow_pages.len(), 1);
            assert_eq!(busy.host_shadow.as_ref().expect("hs").bytes.len(), 8192);
        }

        registry.clear(&device);
    }

    #[test]
    fn vram_copy_known_bytes_reads_host_cached_shadow_pages_into_unmapped_vram() {
        use super::{Allocation, MappedPtr, SHADOW_PAGE_SIZE};
        use std::sync::Arc;

        let Ok(mut device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        device.force_vram_buffers();
        let device = Arc::new(device);
        let registry = BufferRegistry::default();
        registry.attach_device(&device);

        let src = registry
            .create_with_access(&device, SHADOW_PAGE_SIZE * 2, BufferAccess::HOST_MEMORY)
            .expect("create host src");
        let dst = registry
            .create_with_access(&device, MIN_VRAM_BUFFER_SIZE, BufferAccess::DEVICE_MEMORY)
            .expect("create vram dst");

        registry.set_data(src, 0, &[0x11; SHADOW_PAGE_SIZE * 2]);
        device.flush_and_wait().expect("drain init");

        let retired = device.retired_submission_id_fast();
        let active_sub = retired.saturating_add(10);
        let saved_dst_ptr = {
            let mut buffers = registry.buffers.lock();
            let (s, d) = buffers.get_two_mut(src, dst).expect("src and dst");
            assert!(
                s.allocation
                    .as_ref()
                    .and_then(Allocation::mapped_ptr)
                    .is_some(),
                "HOST_MEMORY src must be host-mapped"
            );
            s.is_host_cached = true;
            // Mark page 0 as having an unretired GPU upload (`s_clean_canonical == false`)
            // while shadowing page 0 with `0xAB`; page 1 remains clean mapped `0x11`.
            s.mark_gpu_update(active_sub, retired, 0, &[0xAB; SHADOW_PAGE_SIZE]);
            s.shadow_pages.insert(0, Box::new([0xAB; SHADOW_PAGE_SIZE]));
            s.shadow_pages_raw_gen = device.bda_write_gen_fast();
            // Ensure `dst.is_unmapped_vram()` holds even on UMA/software CI adapters.
            let prev = std::mem::replace(&mut d.mapped_ptr, MappedPtr(None));
            drop(buffers);
            prev
        };

        // Copy spans half of shadowed page 0 ([2048..4096) -> 0xAB) and half of
        // clean canonical page 1 ([4096..6144) -> 0x11).
        let copied = registry
            .vram_copy_known_bytes(&device, src, dst, 2048, 0, 4096)
            .expect("s_shadow_ok must serve host-cached -> unmapped VRAM bytes");
        assert_eq!(copied.len(), 4096);
        assert!(copied[..2048].iter().all(|&b| b == 0xAB));
        assert!(copied[2048..].iter().all(|&b| b == 0x11));

        // Marking unshadowed page 1 as GPU-written must reject `s_shadow_ok`.
        registry.mark_gpu_written_ranges(&[(src, SHADOW_PAGE_SIZE, 2048)], active_sub, retired);
        assert_eq!(
            registry.vram_copy_known_bytes(&device, src, dst, 2048, 0, 4096),
            None,
            "unshadowed GPU-written page must not be served by vram_copy_known_bytes"
        );

        // Restore `dst.mapped_ptr` before teardown.
        {
            let mut buffers = registry.buffers.lock();
            if let Some(d) = buffers.get_mut(dst) {
                d.mapped_ptr = saved_dst_ptr;
            }
        }
        registry.clear(&device);
    }
}
