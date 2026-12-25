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
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};

/// Diagnostic breakdown of `end_render_pass_reason(8)` (`bcp`) callers,
/// enabled only when `RYUJINX_DIAG_STATS=1`.
fn diag_rpe_bcp_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
}

static RPE_BCP_SPARSE: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_GET: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_FILL_GPU: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_FILL_FAST: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_COPY_GPU: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_COPY_FAST: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_COPY_SRC_GPU: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_COPY_DST_BUSY: AtomicU64 = AtomicU64::new(0);
static RPE_BCP_COPY_TOO_BIG: AtomicU64 = AtomicU64::new(0);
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

use crate::memory::Allocation;
use ash::vk;
use gpu_allocator::MemoryLocation;
use ryujinx_graphics_gal::{BufferAccess, BufferHandle, BufferRange};

use crate::VulkanError;
use crate::cb_pool::DeferredResource;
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
    let new_end = new.offset + new.len;
    let first = segments.partition_point(|m| m.offset + m.len <= new.offset);
    let mut last = first;
    let mut head = None;
    let mut tail = None;
    while let Some(old) = segments.get(last).copied() {
        if old.offset >= new_end {
            break;
        }
        let old_end = old.offset + old.len;
        if old.offset < new.offset {
            head = Some(MirrorSlice {
                len: new.offset - old.offset,
                ..old
            });
        }
        if old_end > new_end {
            tail = Some(MirrorSlice {
                offset: new_end,
                len: old_end - new_end,
                stg_buf: old.stg_buf,
                stg_off: old.stg_off + (new_end - old.offset) as u64,
            });
        }
        last += 1;
    }
    if first == last {
        segments.insert(first, new);
    } else {
        drop(segments.splice(
            first..last,
            head.into_iter().chain(std::iter::once(new)).chain(tail),
        ));
    }
}

/// Page granularity for lazy sparse CPU shadows enabling zero-split mid-pass
/// staging composites even on large (> 1 MiB) merged UBO/VB ring buffers.
const SHADOW_PAGE_SIZE: usize = 4096;
/// Maximum sparse shadow pages cached per buffer (16 MiB cap, auto-pruned on retirement).
const MAX_SHADOW_PAGES: usize = 4096;

/// Granularity at which [`HostShadow`] tracks which bytes the CPU knows.
const SHADOW_BLOCK_SIZE: usize = 256;

/// Largest copy or fill touching VRAM that is uploaded from the CPU when it knows
/// the bytes, instead of ending the open render pass for a GPU command.
const MAX_CPU_RELAYED_BYTES: usize = 256 * 1024;

/// CPU copy of a buffer in VRAM the CPU cannot map, holding everything it wrote.
///
/// Reads that would otherwise need a GPU round-trip (partial-update composites,
/// quad index expansion, guest reads of CPU data) are served from here. Blocks the
/// GPU may have written are stale until the CPU overwrites them completely.
struct HostShadow {
    size: usize,
    /// Allocated by the first CPU write, so GPU-only buffers cost no host memory.
    bytes: Vec<u8>,
    /// One bit per [`SHADOW_BLOCK_SIZE`] block.
    stale: Vec<u64>,
    /// [`VulkanDevice::bda_write_gen_fast`] value whose writes `stale` covers.
    bda_write_gen: u64,
}

impl HostShadow {
    fn new(size: usize, bda_write_gen: u64) -> Self {
        let blocks = size.div_ceil(SHADOW_BLOCK_SIZE);
        Self {
            size,
            bytes: Vec::new(),
            stale: vec![0; blocks.div_ceil(64)],
            bda_write_gen,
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
        refreshed
    }

    /// Note that the GPU may have written `[offset, offset + len)`.
    fn mark_stale(&mut self, offset: usize, len: usize) {
        let end = offset.saturating_add(len).min(self.size);
        if offset >= end {
            return;
        }
        let stale = &mut self.stale;
        Self::for_each_word(
            offset / SHADOW_BLOCK_SIZE..end.div_ceil(SHADOW_BLOCK_SIZE),
            |word, mask| stale[word] |= mask,
        );
    }

    fn mark_all_stale(&mut self) {
        self.stale.fill(u64::MAX);
    }

    /// The bytes `[offset, offset + len)`, if the CPU knows all of them.
    fn get(&self, offset: usize, len: usize) -> Option<&[u8]> {
        let end = offset.checked_add(len)?;
        let bytes = self.bytes.get(offset..end)?;
        let mut valid = len > 0;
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

/// Free VRAM below which it is left to textures and render targets.
const MIN_FREE_VRAM_MIB: u64 = 768;

/// Whether textures need the remaining VRAM more than buffers do: some already had
/// to move to system memory, or little is left.
const fn is_vram_scarce(spilled_bytes: u64, used_mib: u64, budget_mib: u64) -> bool {
    spilled_bytes > 0 || budget_mib.saturating_sub(used_mib) < MIN_FREE_VRAM_MIB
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

/// A Vulkan buffer with per-range submission tracking, persistently mapped unless
/// it lives in VRAM (see `HostShadow`).
#[allow(clippy::struct_excessive_bools)]
pub struct VulkanBuffer {
    buffer: vk::Buffer,
    allocation: Option<Allocation>,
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
    real_gpu_written_ranges: Vec<(u64, usize, usize)>,
    /// Highest command-buffer submission id that queued a CPU-sourced GPU upload
    /// (`record_gpu_buffer_update`) into this buffer.
    gpu_update_submission: u64,
    /// Whole-buffer fallback submission id when `gpu_update_ranges` overflows.
    gpu_update_whole_submission: u64,
    /// Range-tracked CPU-sourced GPU uploads `(sub_id, start, end)` for older
    /// unretired submissions (`sub_id < cur_gpu_update_sub`).
    gpu_update_ranges: Vec<(u64, usize, usize)>,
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
    used_ranges: Vec<(u64, usize, usize)>,
    /// Submission id corresponding to the sorted, non-overlapping current-CB
    /// interval list `used_ranges_cur` (enables `O(log N)` binary search on
    /// per-draw buffer range marking instead of `O(N)` scans).
    cur_used_sub: u64,
    /// Sorted, non-overlapping `(start, end)` byte intervals referenced by
    /// `cur_used_sub`.
    used_ranges_cur: Vec<(usize, usize)>,
    /// Mirror epoch corresponding to `active_mirrors` (cleared lazily once
    /// `CommandRecorder::end_render_pass` flushes deferred copies and bumps the epoch).
    mirror_epoch: u64,
    /// Active staging mirrors for genuine `set_data` writes, sorted by offset and
    /// non-overlapping (see [`insert_mirror_segment`]), allowing read-only
    /// UBO/VB/IB bindings to use updated bytes directly from staging memory.
    active_mirrors: Vec<MirrorSlice>,
    /// Small read-only composite cache `(offset, len, write_gen, stg_buf, stg_off)`
    /// for `try_composite_mirror` results during `mirror_epoch` — kept separate
    /// from `active_mirrors` so 64 KiB read-only composites never poison
    /// neighboring offsets in a ring buffer into cascading copies.
    composite_cache: Vec<(usize, usize, u64, vk::Buffer, u64)>,
    /// Highest submission id that modified the canonical `VkBuffer` via a
    /// non-mirror GPU copy (`record_gpu_buffer_update` or a drained earlier pass).
    canonical_gpu_update_sub: u64,
    /// Sparse 4 KiB CPU-side shadow pages for CPU-written ranges that are
    /// currently in-flight on the GPU, allowing partial mid-render-pass UBO/VB
    /// mirrors to composite into staging without ever ending the render pass
    /// even on large merged constant-buffer pools.
    shadow_pages: HashMap<usize, Box<[u8; SHADOW_PAGE_SIZE]>>,
    /// True when backed by `HOST_CACHED` unified LLC memory (fast CPU reads).
    is_host_cached: bool,
    /// For sparse virtual buffers: aliased `(virtual_off, backing_handle, backing_off, size)` spans.
    sparse_backings: Option<Arc<[SparseBackingSpan]>>,
    /// True when at least one sparse virtual buffer aliases this buffer's memory
    /// (disables mid-render-pass mirrors so canonical memory always stays current).
    is_sparse_aliased: bool,
    /// True once this buffer's 64-bit `VkDeviceAddress` has been handed out via
    /// [`BufferRegistry::get_device_address`], so `set_data` respects unretired
    /// BDA shader submissions even without explicit descriptor-set bindings.
    bda_exposed: bool,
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
    Canonical { buf: vk::Buffer, buf_size: usize },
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
}

impl BufferTable {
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
        let vram = if prefers_vram(access, size, vram_scarce) {
            device.try_create_vram_buffer(size.max(1), usage, min_align)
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
        let is_host_cached = vram_bytes == 0 && device.host_buffers_are_cached();
        let host_shadow = allocation
            .mapped_ptr()
            .is_none()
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
            imported_memory: None,
            size,
            device_address,
            whole_used_submission: 0,
            real_gpu_written_submission: 0,
            real_gpu_written_ranges: Vec::new(),
            gpu_update_submission: 0,
            gpu_update_whole_submission: 0,
            gpu_update_ranges: Vec::new(),
            cur_gpu_update_sub: 0,
            gpu_update_ranges_cur: Vec::new(),
            write_gen: 1,
            is_quad_index_source: false,
            pending_overflow: false,
            pending_bytes: 0,
            pending_gpu_updates: Vec::new(),
            used_ranges: Vec::new(),
            cur_used_sub: 0,
            used_ranges_cur: Vec::new(),
            mirror_epoch: 0,
            active_mirrors: Vec::new(),
            composite_cache: Vec::new(),
            canonical_gpu_update_sub: 0,
            shadow_pages: HashMap::new(),
            is_host_cached,
            sparse_backings: None,
            is_sparse_aliased: false,
            bda_exposed: false,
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
            imported_memory: Some(memory),
            size,
            device_address,
            whole_used_submission: 0,
            real_gpu_written_submission: 0,
            real_gpu_written_ranges: Vec::new(),
            gpu_update_submission: 0,
            gpu_update_whole_submission: 0,
            gpu_update_ranges: Vec::new(),
            cur_gpu_update_sub: 0,
            gpu_update_ranges_cur: Vec::new(),
            write_gen: 1,
            is_quad_index_source: false,
            pending_overflow: false,
            pending_bytes: 0,
            pending_gpu_updates: Vec::new(),
            used_ranges: Vec::new(),
            cur_used_sub: 0,
            used_ranges_cur: Vec::new(),
            mirror_epoch: 0,
            active_mirrors: Vec::new(),
            composite_cache: Vec::new(),
            canonical_gpu_update_sub: 0,
            shadow_pages: HashMap::new(),
            is_host_cached: true,
            sparse_backings: None,
            is_sparse_aliased: false,
            bda_exposed: false,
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
            imported_memory: None,
            size: total_size,
            device_address,
            whole_used_submission: 0,
            real_gpu_written_submission: 0,
            real_gpu_written_ranges: Vec::new(),
            gpu_update_submission: 0,
            gpu_update_whole_submission: 0,
            gpu_update_ranges: Vec::new(),
            cur_gpu_update_sub: 0,
            gpu_update_ranges_cur: Vec::new(),
            write_gen: 1,
            is_quad_index_source: false,
            pending_overflow: false,
            pending_bytes: 0,
            pending_gpu_updates: Vec::new(),
            used_ranges: Vec::new(),
            cur_used_sub: 0,
            used_ranges_cur: Vec::new(),
            mirror_epoch: 0,
            active_mirrors: Vec::new(),
            composite_cache: Vec::new(),
            canonical_gpu_update_sub: 0,
            shadow_pages: HashMap::new(),
            is_host_cached: device.host_buffers_are_cached(),
            sparse_backings: Some(backings),
            is_sparse_aliased: false,
            bda_exposed: false,
            host_shadow: None,
            vram_bytes: 0,
        })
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
        self.host_shadow.is_some()
    }

    /// The host shadow, with writes that leave no trace in the range tracking
    /// (through raw device addresses or a sparse alias) accounted for.
    fn current_shadow(&mut self, bda_write_gen: u64) -> Option<&mut HostShadow> {
        let aliased = self.is_sparse_aliased;
        let exposed = self.bda_exposed;
        let shadow = self.host_shadow.as_mut()?;
        if aliased || (exposed && shadow.bda_write_gen != bda_write_gen) {
            shadow.mark_all_stale();
            shadow.bda_write_gen = bda_write_gen;
        }
        Some(shadow)
    }

    /// Bytes `[offset, offset + len)` of a VRAM buffer, if the CPU knows them.
    fn shadowed(&mut self, bda_write_gen: u64, offset: usize, len: usize) -> Option<&[u8]> {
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
        if self.is_sparse_aliased {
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
            // Prior epoch's deferred mirror copies were drained into the canonical `VkBuffer`.
            self.canonical_gpu_update_sub = self
                .canonical_gpu_update_sub
                .max(self.gpu_update_submission);
            return false;
        }
        true
    }

    /// First active mirror segment overlapping `[offset, offset + len)`.
    fn first_overlapping_mirror(&self, offset: usize, len: usize) -> Option<MirrorSlice> {
        let end = offset.saturating_add(len);
        let idx = self
            .active_mirrors
            .partition_point(|m| m.offset + m.len <= offset);
        self.active_mirrors
            .get(idx)
            .copied()
            .filter(|m| m.offset < end)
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
                self.active_mirrors.clear();
            }
            self.composite_cache.clear();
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
        if self.real_gpu_written_sub_for_range(retired, offset, len) != 0 {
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

    /// Composite `[offset, offset + len)` into a read-only staging slice without
    /// ending the active render pass when exact latest bytes are available for
    /// every 4 KiB page (either via `shadow_pages` or unmodified mapped memory).
    fn try_composite_mirror(
        &mut self,
        device: &VulkanDevice,
        cur_epoch: u64,
        retired: u64,
        offset: usize,
        len: usize,
    ) -> Option<(vk::Buffer, u64)> {
        // Keep mid-pass staging composites bounded to full 64 KiB UBOs/VBs on
        // `HOST_CACHED` unified LLC devices (fast WB CPU reads), and to 8 KiB
        // on discrete WC buffers so uncached PCIe/WC reads never stall draws.
        let max_composite_len = if self.is_host_cached || self.is_unmapped_vram() {
            65_536
        } else {
            8_192
        };
        if len == 0 || len > max_composite_len || offset.saturating_add(len) > self.size {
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
        if self.is_unmapped_vram() {
            // The shadow already includes every queued CPU write, and bytes the GPU
            // may have written are stale in it.
            let bytes = self.shadowed(device.bda_write_gen_fast(), offset, len)?;
            let (stg_buf, stg_off, dst_ptr) =
                device.recorder().try_alloc_staging_readonly(device, len)?;
            // SAFETY: `dst_ptr` covers `len` freshly allocated staging bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst_ptr, len) };
            self.remember_composite(cur_epoch, offset, len, stg_buf, stg_off);
            return Some((stg_buf, stg_off));
        }
        if self.real_gpu_written_sub_for_range(retired, offset, len) != 0 {
            return None;
        }
        let end = offset + len;
        let first_page = offset / SHADOW_PAGE_SIZE;
        let last_page = (end - 1) / SHADOW_PAGE_SIZE;
        for page in first_page..=last_page {
            if !self.shadow_pages.contains_key(&page) {
                let p_start = (page * SHADOW_PAGE_SIZE).max(offset);
                let p_end = ((page + 1) * SHADOW_PAGE_SIZE).min(end);
                if self.gpu_update_sub_for_range(retired, p_start, p_end - p_start) != 0 {
                    return None;
                }
            }
        }
        let base_ptr = self
            .allocation
            .as_ref()?
            .mapped_ptr()?
            .as_ptr()
            .cast::<u8>();
        let (stg_buf, stg_off, dst_ptr) =
            device.recorder().try_alloc_staging_readonly(device, len)?;
        for page in first_page..=last_page {
            let page_base = page * SHADOW_PAGE_SIZE;
            let ov_start = offset.max(page_base);
            let ov_end = end.min(page_base + SHADOW_PAGE_SIZE);
            let ov_len = ov_end - ov_start;
            let dst_off = ov_start - offset;
            if let Some(shadow) = self.shadow_pages.get(&page) {
                let src_off = ov_start - page_base;
                // SAFETY: `dst_ptr + dst_off` covers `ov_len` bytes in staging; `shadow` covers 4 KiB.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        shadow.as_ptr().add(src_off),
                        dst_ptr.add(dst_off),
                        ov_len,
                    );
                }
            } else {
                // SAFETY: canonical mapped allocation covers `[ov_start..ov_end]` and has no unretired writes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        base_ptr.add(ov_start),
                        dst_ptr.add(dst_off),
                        ov_len,
                    );
                }
            }
        }
        self.remember_composite(cur_epoch, offset, len, stg_buf, stg_off);
        Some((stg_buf, stg_off))
    }

    /// Cache a read-only composite for identical bindings later in `cur_epoch`.
    ///
    /// Stored in the separate read-only `composite_cache` (NEVER in `active_mirrors`,
    /// which tracks only genuine mid-pass writes so neighboring ring-buffer offsets
    /// never falsely collide with a 64 KiB read-only composite).
    fn remember_composite(
        &mut self,
        cur_epoch: u64,
        offset: usize,
        len: usize,
        stg_buf: vk::Buffer,
        stg_off: u64,
    ) {
        if self.mirror_epoch == cur_epoch {
            if self.composite_cache.len() >= 16 {
                self.composite_cache.remove(0);
            }
            self.composite_cache
                .push((offset, len, self.write_gen, stg_buf, stg_off));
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
    /// (used for large GPU uploads > 64 KiB that `try_composite_mirror` never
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
    fn update_shadow_pages_for_gpu_write(&mut self, retired: u64, offset: usize, data: &[u8]) {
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
            if self.shadow_pages.len() >= MAX_SHADOW_PAGES {
                continue;
            }
            let page_len = SHADOW_PAGE_SIZE.min(self.size - page_base);
            if self.gpu_update_sub_for_range(retired, page_base, page_len) == 0
                && self.real_gpu_written_sub_for_range(retired, page_base, page_len) == 0
            {
                let mut boxed = Box::new([0u8; SHADOW_PAGE_SIZE]);
                // SAFETY: canonical mapped memory covers `[page_base..page_base + page_len]`
                // and has no unretired GPU writes or updates.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        base_ptr.add(page_base),
                        boxed.as_mut_ptr(),
                        page_len,
                    );
                }
                boxed[ov_start - page_base..ov_end - page_base]
                    .copy_from_slice(&data[ov_start - offset..ov_end - offset]);
                self.shadow_pages.insert(page, boxed);
            }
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
        self.used_ranges
            .retain(|&(s, _, _)| s > self.whole_used_submission);
    }

    /// Record that submission `sub_id` genuinely wrote to the entire buffer on
    /// the GPU (storage texel buffer, image->buffer, or range overflow).
    fn mark_real_gpu_written(&mut self, sub_id: u64) {
        self.shadow_pages.clear();
        self.mark_shadow_stale(0, usize::MAX);
        if sub_id > self.real_gpu_written_submission {
            self.real_gpu_written_submission = sub_id;
        }
        self.real_gpu_written_ranges
            .retain(|&(s, _, _)| s > self.real_gpu_written_submission);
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
        self.mark_shadow_stale(offset, len);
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
            self.real_gpu_written_ranges
                .retain(|&(s, _, _)| s > retired);
        }
        for &(s, rs, re) in self.real_gpu_written_ranges.iter().rev().take(8) {
            if s == sub_id && start >= rs && end <= re {
                return;
            }
        }
        if let Some(last) = self.real_gpu_written_ranges.last_mut() {
            if last.0 == sub_id && start <= last.2 && end >= last.1 {
                last.1 = last.1.min(start);
                last.2 = last.2.max(end);
                return;
            }
        }
        if self.real_gpu_written_ranges.len() >= MAX_TRACKED_RANGES {
            let max_s = self
                .real_gpu_written_ranges
                .iter()
                .map(|&(s, _, _)| s)
                .fold(sub_id, u64::max);
            self.mark_real_gpu_written(max_s);
            return;
        }
        self.real_gpu_written_ranges.push((sub_id, start, end));
    }

    /// Highest unretired submission id (`> retired`) that genuinely wrote on
    /// the GPU to any byte overlapping `[offset, offset + size)`, or `0`.
    fn real_gpu_written_sub_for_range(&mut self, retired: u64, offset: usize, size: usize) -> u64 {
        let mut max_sub = if self.real_gpu_written_submission > retired {
            self.real_gpu_written_submission
        } else {
            0
        };
        if self.real_gpu_written_ranges.is_empty() {
            return max_sub;
        }
        let end = offset.saturating_add(size).min(self.size);
        self.real_gpu_written_ranges.retain(|&(s, rs, re)| {
            if s <= retired {
                return false;
            }
            if offset < re && end > rs && s > max_sub {
                max_sub = s;
            }
            true
        });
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
        if self.gpu_update_ranges.is_empty() {
            return max_sub;
        }
        self.gpu_update_ranges.retain(|&(s, rs, re)| {
            if s <= retired {
                return false;
            }
            if offset < re && end > rs && s > max_sub {
                max_sub = s;
            }
            true
        });
        max_sub
    }

    /// Record that submission `sub_id` queued a CPU-sourced GPU upload
    /// (`vkCmdUpdateBuffer` / staging copy) of `data` at `offset`.
    fn mark_gpu_update(&mut self, sub_id: u64, retired: u64, offset: usize, data: &[u8]) {
        const MAX_PENDING_BYTES: usize = 16 * 1024 * 1024;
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
                            .retain(|&(s, _, _)| s > self.gpu_update_whole_submission);
                    }
                }
                std::cmp::Ordering::Greater => {
                    let old_sub = self.cur_gpu_update_sub;
                    if old_sub > retired && !self.gpu_update_ranges_cur.is_empty() {
                        if self.gpu_update_ranges.len() >= PRUNE_RANGES_THRESHOLD {
                            self.gpu_update_ranges.retain(|&(s, _, _)| s > retired);
                        }
                        if self
                            .gpu_update_ranges
                            .len()
                            .saturating_add(self.gpu_update_ranges_cur.len())
                            >= MAX_TRACKED_RANGES
                        {
                            let max_s = self
                                .gpu_update_ranges
                                .iter()
                                .map(|&(s, _, _)| s)
                                .fold(old_sub, u64::max);
                            self.gpu_update_whole_submission =
                                self.gpu_update_whole_submission.max(max_s);
                            self.gpu_update_ranges.clear();
                            self.gpu_update_ranges_cur.clear();
                        } else {
                            for (rs, re) in self.gpu_update_ranges_cur.drain(..) {
                                self.gpu_update_ranges.push((old_sub, rs, re));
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
                        self.gpu_update_ranges.retain(|&(s, _, _)| s > retired);
                    }
                    if self.gpu_update_ranges.len() >= MAX_TRACKED_RANGES {
                        let max_s = self
                            .gpu_update_ranges
                            .iter()
                            .map(|&(s, _, _)| s)
                            .fold(sub_id, u64::max);
                        self.gpu_update_whole_submission =
                            self.gpu_update_whole_submission.max(max_s);
                        self.gpu_update_ranges.clear();
                    } else {
                        self.gpu_update_ranges.push((sub_id, offset, end));
                    }
                }
            }
        }
        self.write_gen = self.write_gen.wrapping_add(1);
        if self.is_quad_index_source && !self.is_unmapped_vram() {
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
    /// in `O(log N)` lookup time.
    fn insert_sorted_range(ranges: &mut Vec<(usize, usize)>, start: usize, end: usize) {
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
                    self.used_ranges.retain(|&(s, _, _)| s > retired);
                }
                if self
                    .used_ranges
                    .len()
                    .saturating_add(self.used_ranges_cur.len())
                    >= MAX_TRACKED_RANGES
                {
                    let max_s = self
                        .used_ranges
                        .iter()
                        .map(|&(s, _, _)| s)
                        .fold(old_sub, u64::max);
                    self.mark_used_whole(max_s);
                } else {
                    for (rs, re) in self.used_ranges_cur.drain(..) {
                        self.used_ranges.push((old_sub, rs, re));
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
            self.used_ranges.retain(|&(s, _, _)| s > retired);
        }
        if self.used_ranges.len() >= MAX_TRACKED_RANGES {
            let max_s = self
                .used_ranges
                .iter()
                .map(|&(s, _, _)| s)
                .fold(sub_id, u64::max);
            self.mark_used_whole(max_s);
            return;
        }
        self.used_ranges.push((sub_id, start, end));
    }

    /// Returns `Some((max_sub_id, covered_in_current))` if `[offset, offset + len)`
    /// overlaps any unretired GPU reference (`sub_id > retired`), lazily pruning
    /// retired entries. `covered_in_current` is `true` when the entire target
    /// interval is already marked used in `current_sub`.
    fn range_in_use_state(
        &mut self,
        retired: u64,
        current_sub: u64,
        offset: usize,
        len: usize,
    ) -> Option<(u64, bool)> {
        if self.whole_used_submission > retired {
            return Some((
                self.whole_used_submission,
                self.whole_used_submission >= current_sub,
            ));
        }
        let end = offset.saturating_add(len).min(self.size);
        if offset >= end {
            return None;
        }
        let mut max_sub = 0u64;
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
        if !self.used_ranges.is_empty() {
            self.used_ranges.retain(|&(s, rs, re)| {
                if s <= retired {
                    return false;
                }
                if offset < re && end > rs {
                    if s > max_sub {
                        max_sub = s;
                    }
                    if s == current_sub && offset >= rs && end <= re {
                        covered_in_current = true;
                    }
                }
                true
            });
        }
        (max_sub > 0).then_some((max_sub, covered_in_current))
    }

    /// Returns `true` if `[offset, offset + len)` overlaps any unretired GPU
    /// reference (`sub_id > retired`), lazily pruning retired entries.
    fn is_range_in_use(&mut self, retired: u64, offset: usize, len: usize) -> bool {
        self.range_in_use_state(retired, u64::MAX, offset, len)
            .is_some()
    }

    /// Write `data` at `offset` (clamped to the buffer's bounds).
    fn write(&self, offset: usize, data: &[u8]) {
        let Some(allocation) = self.allocation.as_ref() else {
            return;
        };
        let Some(ptr) = allocation.mapped_ptr() else {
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
            let dst = ptr.as_ptr().cast::<u8>().add(offset);
            std::ptr::copy_nonoverlapping(data.as_ptr(), dst, len);
        }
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

    /// Read `size` bytes at `offset` (clamped to the buffer's bounds).
    fn read(&self, offset: usize, size: usize) -> Vec<u8> {
        let mut out = Vec::new();
        self.read_into(offset, size, &mut out);
        out
    }
}

/// Maps opaque GAL [`BufferHandle`]s to live [`VulkanBuffer`]s. Owned by the
/// renderer; handles encode `(generation << 32) | slot_idx` (`0` is [`BufferHandle::NULL`]).
#[derive(Default)]
pub struct BufferRegistry {
    buffers: Mutex<BufferTable>,
    /// Weak reference to the owning device so `get_data` / `set_data` / `fill` /
    /// `copy` coordinate with batched command-buffer execution without forming
    /// an `Arc` cycle or taking a lock on every buffer write.
    device: OnceLock<Weak<VulkanDevice>>,
    /// Held shared while a buffer is copied back outside the command recorder, so
    /// that its deletion on another thread waits for the copy.
    readback_gate: parking_lot::RwLock<()>,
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
        Ok(self.buffers.lock().expect("buffers").insert(buffer))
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
            let mut buffers = self.buffers.lock().expect("buffers");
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
                    backing.is_sparse_aliased = true;
                    if let Some(shadow) = backing.host_shadow.as_mut() {
                        // Never consulted again: see `VulkanBuffer::current_shadow`.
                        shadow.bytes = Vec::new();
                    }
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
        let buffer = VulkanBuffer::new_sparse(device, total_size, &binds, backings.into())?;
        Ok(self.buffers.lock().expect("buffers").insert(buffer))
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
        VulkanBuffer::from_host_memory(device, host_ptr, size)
            .map_or(BufferHandle::NULL, |buffer| {
                self.buffers.lock().expect("buffers").insert(buffer)
            })
    }

    /// Returns the 64-bit GPU device address (`VkDeviceAddress`) of `handle`,
    /// or `0` if unknown or unsupported.
    #[must_use]
    pub fn get_device_address(&self, handle: BufferHandle) -> u64 {
        let dev = self.attached_device();
        let mirror_epoch = dev.as_ref().map_or(0, |d| d.mirror_epoch_fast());
        let bda_write_gen = dev.as_ref().map_or(0, |d| d.bda_write_gen_fast());
        let (addr, has_active_mirrors) = self
            .buffers
            .lock()
            .expect("buffers")
            .get_mut(handle)
            .map_or((0, false), |b| {
                if b.device_address != 0 {
                    if !b.bda_exposed {
                        b.bda_exposed = true;
                        // Shaders could not reach this buffer until now.
                        if let Some(shadow) = b.host_shadow.as_mut() {
                            shadow.bda_write_gen = bda_write_gen;
                        }
                    }
                    let active = mirror_epoch != 0 && b.has_active_mirrors(mirror_epoch);
                    (b.device_address, active)
                } else {
                    (0, false)
                }
            });
        if let Some(device) = dev.filter(|_| has_active_mirrors) {
            device.set_has_bda_deferred_mirrors(true);
        }
        addr
    }

    /// Write `data` at `offset` into the buffer `handle` refers to.
    ///
    /// If the target byte range `[offset, offset + data.len())` does not overlap
    /// any unretired GPU submission reference, writes directly to mapped memory (or
    /// queues a copy ahead of the active command buffer for VRAM)
    /// without breaking an open render pass. Only when a genuine byte-range
    /// hazard exists does this record an ordered GPU-side update onto the active
    /// command buffer.
    #[allow(clippy::too_many_lines)]
    pub fn set_data(&self, handle: BufferHandle, offset: usize, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let t_prof =
            ryujinx_common::performance_counter::perf_prof::enabled().then(std::time::Instant::now);
        let dev = self.attached_device();
        let (current_sub, retired, last_bda_sub) = dev.as_ref().map_or((0, u64::MAX, 0), |d| {
            (
                d.current_submission_id_fast(),
                d.retired_submission_id_fast(),
                d.last_bda_submission_fast(),
            )
        });
        let bda_write_gen = dev.as_ref().map_or(0, |d| d.bda_write_gen_fast());
        let mut idle_vram = None;
        let (in_use_info, refreshed) = {
            let mut buffers = self.buffers.lock().expect("buffers");
            let Some(buffer) = buffers.get_mut(handle) else {
                return;
            };
            let end = offset.saturating_add(data.len()).min(buffer.size);
            if offset >= end {
                return;
            }
            let len = end - offset;
            let refreshed = buffer.write_shadow(bda_write_gen, offset, &data[..len]);
            let bda_exposed = buffer.bda_exposed;
            let bda_active_sub = if bda_exposed && last_bda_sub > retired {
                last_bda_sub
            } else {
                0
            };
            let diag_sd = diag_rpe_bcp_enabled();
            let res = if buffer.is_sparse() {
                if diag_sd {
                    SET_DATA_GPU_SPARSE.fetch_add(1, AtomicOrdering::Relaxed);
                }
                Some((buffer.handle(), len, current_sub, false, 3u8, bda_exposed))
            } else if let Some((max_sub, covered_in_current)) =
                buffer.range_in_use_state(retired, current_sub, offset, len)
            {
                if diag_sd {
                    SET_DATA_GPU_RANGE.fetch_add(1, AtomicOrdering::Relaxed);
                }
                let eff_sub = max_sub.max(bda_active_sub);
                // Mid-pass staging mirrors NEVER mutate canonical `vk_buf` on CPU
                // until `end_render_pass_reason` drains them with a full shader->transfer
                // barrier, `try_composite_mirror` guards partial composites against
                // `real_gpu_written` ranges, and `VulkanPipeline::execute_draw` drains
                // mirrors before any BDA/writable-SSBO draw. Allowing mirroring up to
                // 1 MiB (even on prior `real_gpu_written` buffers) eliminates tens of
                // thousands of mid-pass render-pass shatters in MKW/DKB/TotK/Wonder.
                let mirror_code = if len > 1_048_576 {
                    1u8
                } else if buffer.is_sparse_aliased {
                    3u8
                } else {
                    0u8
                };
                Some((
                    buffer.handle(),
                    len,
                    eff_sub,
                    covered_in_current,
                    mirror_code,
                    bda_exposed,
                ))
            } else if bda_active_sub > 0 {
                if diag_sd {
                    SET_DATA_GPU_BDA_ONLY.fetch_add(1, AtomicOrdering::Relaxed);
                }
                let mirror_code = if len > 1_048_576 {
                    1u8
                } else if buffer.is_sparse_aliased {
                    3u8
                } else {
                    0u8
                };
                Some((
                    buffer.handle(),
                    len,
                    bda_active_sub,
                    false,
                    mirror_code,
                    bda_exposed,
                ))
            } else if buffer.is_unmapped_vram() {
                if diag_sd {
                    SET_DATA_VRAM_IDLE.fetch_add(1, AtomicOrdering::Relaxed);
                }
                idle_vram = Some((buffer.handle(), len));
                None
            } else {
                if diag_sd {
                    SET_DATA_CPU_DIRECT.fetch_add(1, AtomicOrdering::Relaxed);
                }
                if buffer.is_quad_index_source {
                    buffer.prune_pending_updates(retired);
                }
                buffer.write(offset, &data[..len]);
                buffer.update_existing_shadow_pages(retired, offset, &data[..len]);
                buffer.write_gen = buffer.write_gen.wrapping_add(1);
                if let (Some(device), Some(alloc)) = (dev.as_ref(), buffer.allocation.as_ref()) {
                    device.flush_allocation(alloc, offset as u64, len as u64);
                }
                None
            };
            drop(buffers);
            (res, refreshed)
        };
        if let Some(device) = dev.as_ref() {
            if refreshed {
                device.bump_mirror_bucket_gen(handle);
            }
            if let Some((vk_buf, len)) = idle_vram {
                self.upload_idle_vram(device, handle, vk_buf, offset, &data[..len], retired);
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
            Some((vk_buf, len, max_sub, covered_in_current, mirror_code, bda_exposed)),
            Some(device),
        ) = (in_use_info, dev)
        {
            // Only poll fences when every referencing submission is already
            // submitted (`max_sub < current_sub`); a range referenced by the
            // still-recording command buffer (`max_sub >= current_sub`) cannot
            // possibly have retired yet. Throttle repeated `NOT_READY` polls to
            // avoid 200k+ WDDM `vkGetFenceStatus` locks in tight upload bursts.
            let new_retired = if max_sub < current_sub {
                let polled = device.reclaim_nonblocking_throttled();
                if polled > retired {
                    let mut buffers = self.buffers.lock().expect("buffers");
                    if let Some(buffer) = buffers.get_mut(handle) {
                        let bda_still_busy = buffer.bda_exposed && last_bda_sub > polled;
                        if !bda_still_busy && !buffer.is_range_in_use(polled, offset, len) {
                            if buffer.is_unmapped_vram() {
                                drop(buffers);
                                let slice = &data[..len];
                                self.upload_idle_vram(
                                    &device, handle, vk_buf, offset, slice, polled,
                                );
                            } else {
                                if buffer.is_quad_index_source {
                                    buffer.prune_pending_updates(polled);
                                }
                                buffer.write(offset, &data[..len]);
                                buffer.update_existing_shadow_pages(polled, offset, &data[..len]);
                                buffer.write_gen = buffer.write_gen.wrapping_add(1);
                                if let Some(alloc) = buffer.allocation.as_ref() {
                                    device.flush_allocation(alloc, offset as u64, len as u64);
                                }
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
                }
                polled
            } else {
                retired
            };

            let slice = &data[..len];
            // Mirror fast path: copy small updates into a staging slice WITHOUT
            // ending the open render pass or recording a barrier. Read-only
            // bindings use the mirror directly, and the copy back to `vk_buf` is
            // batched until something needs the canonical buffer.
            let can_mirror = mirror_code == 0;
            if can_mirror {
                let mirror = device.recorder().try_alloc_mirror_upload(
                    &device,
                    vk_buf,
                    offset as u64,
                    slice,
                    bda_exposed,
                );
                if let Some((sub_id, stg_buf, stg_off, _stg_ptr, cur_epoch)) = mirror {
                    if diag_rpe_bcp_enabled() {
                        RPE_BUF_MIRROR_OK.fetch_add(1, AtomicOrdering::Relaxed);
                    }
                    let mut buffers = self.buffers.lock().expect("buffers");
                    if let Some(buffer) = buffers.get_mut(handle) {
                        buffer.update_shadow_pages_for_gpu_write(new_retired, offset, slice);
                        buffer.record_mirror(cur_epoch, offset, len, stg_buf, stg_off);
                        buffer.mark_gpu_update(sub_id, new_retired, offset, slice);
                        if !(covered_in_current && sub_id == current_sub) {
                            buffer.mark_range_used(sub_id, new_retired, offset, len);
                        }
                    }
                    drop(buffers);
                    device.bump_mirror_bucket_gen(handle);
                    if let Some(t0) = t_prof {
                        ryujinx_common::performance_counter::perf_prof::record_vk_buf_set(
                            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            false,
                        );
                    }
                    return;
                }
            }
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

            let sub_id = Self::record_gpu_buffer_update(&device, vk_buf, offset as u64, slice);
            if let Some(sub_id) = sub_id {
                let mut buffers = self.buffers.lock().expect("buffers");
                let backings = if let Some(buffer) = buffers.get_mut(handle) {
                    if len <= 65_536 {
                        buffer.update_shadow_pages_for_gpu_write(new_retired, offset, slice);
                    } else {
                        buffer.invalidate_shadow_pages_range(offset, len);
                    }
                    buffer.canonical_gpu_update_sub = buffer.canonical_gpu_update_sub.max(sub_id);
                    buffer.mark_gpu_update(sub_id, new_retired, offset, slice);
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

    /// Upload `data` into a range of a VRAM buffer that no submission after
    /// `retired` references, ahead of the active command buffer. This is what a
    /// direct memory write is for mapped buffers: it never ends a render pass, and
    /// everything recorded from here on sees the new bytes.
    fn upload_idle_vram(
        &self,
        device: &VulkanDevice,
        handle: BufferHandle,
        dst: vk::Buffer,
        offset: usize,
        data: &[u8],
        retired: u64,
    ) {
        let queued = device
            .recorder()
            .queue_prologue_upload(device, dst, offset as u64, data);
        let sub_id = match queued {
            Ok(sub_id) => sub_id,
            Err(err) => {
                tracing::error!(%err, len = data.len(), "VRAM buffer upload failed");
                return;
            }
        };
        if let Some(buffer) = self.buffers.lock().expect("buffers").get_mut(handle) {
            buffer.canonical_gpu_update_sub = buffer.canonical_gpu_update_sub.max(sub_id);
            buffer.mark_gpu_update(sub_id, retired, offset, data);
            // A second write before the copy executes has to be ordered after it.
            buffer.mark_range_used(sub_id, retired, offset, data.len());
        }
        device.recorder().flush_heavy_prologue(device);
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
            let Some(res) = self
                .buffers
                .lock()
                .expect("buffers")
                .get(handle)
                .map(|buffer| {
                    let end = offset.saturating_add(size).min(buffer.size);
                    (
                        buffer.handle(),
                        end.saturating_sub(offset),
                        buffer.is_sparse(),
                    )
                })
            else {
                return Vec::new();
            };
            res
        };
        if is_sparse {
            return Self::read_via_staging(device, vk_buf, offset, len);
        }
        let mut bytes = device
            .read_retired_buffer(vk_buf, offset, len)
            .unwrap_or_else(|_| Self::read_via_staging(device, vk_buf, offset, len));
        // CPU writes still queued for the GPU are newer than what it returned.
        let bda_write_gen = device.bda_write_gen_fast();
        if let Some(shadow) = self
            .buffers
            .lock()
            .expect("buffers")
            .get_mut(handle)
            .and_then(|b| b.current_shadow(bda_write_gen))
        {
            shadow.overlay(offset, &mut bytes);
        }
        bytes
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
    ) -> Option<u64> {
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
                dev.cmd_update_buffer(cmd, dst, offset, data);
            }
            let _ = rec.note_command(device);
            drop(rec);
            return Some(sub_id);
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
        Some(sub_id)
    }

    /// Reads `len` bytes at `offset` from a `VkBuffer` without a host mapping
    /// by copying into a temporary `GpuToCpu` staging buffer and waiting for completion.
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
        let ok = device
            .one_time_submit(|cmd| {
                // SAFETY: `cmd` is recording outside a render pass; `one_time_submit`
                // waits for completion before `stg` is read or destroyed.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::ALL_COMMANDS,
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
            })
            .is_ok();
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
    /// CPU-cached derived views such as expanded quad index buffers).
    #[must_use]
    pub(crate) fn write_generation(&self, handle: BufferHandle) -> Option<u64> {
        self.buffers
            .lock()
            .expect("buffers")
            .get(handle)
            .map(|b| b.write_gen)
    }

    /// Read `size` bytes at `offset` into `out` for CPU-side `Quads` index
    /// buffer expansion without stalling on CPU-sourced GPU updates.
    ///
    /// Lazily enables per-buffer unretired CPU update shadowing on the first
    /// call for `handle`, so subsequent dynamic `set_data` -> `draw_indexed`
    /// sequences read the latest CPU-uploaded indices with zero GPU flushes or
    /// fence waits.
    #[allow(clippy::significant_drop_tightening)]
    pub(crate) fn read_quad_index_data(
        &self,
        handle: BufferHandle,
        offset: usize,
        size: usize,
        out: &mut Vec<u8>,
    ) {
        out.clear();
        let attached = self.attached_device();
        let (is_sparse, is_vram) = self
            .buffers
            .lock()
            .expect("buffers")
            .get(handle)
            .map_or((false, false), |b| (b.is_sparse(), b.is_unmapped_vram()));
        if is_vram {
            *out = self.get_data(handle, offset, size);
            return;
        }
        if is_sparse {
            if let Some(device) = attached.as_ref() {
                *out = self.read_unmapped(device, handle, offset, size);
            }
            return;
        }
        let sync_target = {
            let retired = attached
                .as_ref()
                .map_or(u64::MAX, |d| d.retired_submission_id_fast());
            let mut buffers = self.buffers.lock().expect("buffers");
            let Some(buffer) = buffers.get_mut(handle) else {
                return;
            };
            let was_tracked = buffer.is_quad_index_source;
            buffer.is_quad_index_source = true;
            let real_sub = buffer.real_gpu_written_sub_for_range(retired, offset, size);
            let upd_sub = buffer.gpu_update_submission;
            let need_sync = if real_sub > retired {
                Some(real_sub.max(upd_sub))
            } else if (!was_tracked || buffer.pending_overflow) && upd_sub > retired {
                Some(upd_sub)
            } else {
                None
            };
            if need_sync.is_none() {
                buffer.prune_pending_updates(retired);
                let end = offset.saturating_add(size).min(buffer.size);
                if offset >= end {
                    return;
                }
                let len = end - offset;
                // Ultra-fast path: latest unretired CPU update completely covers
                // `[offset..end]` — copy directly from CPU RAM without touching
                // mapped GPU memory.
                if let Some((_, p_off, p_data)) = buffer.pending_gpu_updates.last() {
                    if *p_off <= offset && p_off.saturating_add(p_data.len()) >= end {
                        let rel = offset - *p_off;
                        out.extend_from_slice(&p_data[rel..rel + len]);
                        return;
                    }
                }
                if let (Some(device), Some(alloc)) = (attached.as_ref(), buffer.allocation.as_ref())
                {
                    device.invalidate_allocation(alloc, offset as u64, len as u64);
                }
                buffer.read_into(offset, len, out);
                for &(_, p_off, ref p_data) in &buffer.pending_gpu_updates {
                    let p_end = p_off.saturating_add(p_data.len());
                    let ov_start = offset.max(p_off);
                    let ov_end = end.min(p_end);
                    if ov_start < ov_end {
                        let ov_len = ov_end - ov_start;
                        out[ov_start - offset..ov_start - offset + ov_len]
                            .copy_from_slice(&p_data[ov_start - p_off..ov_start - p_off + ov_len]);
                    }
                }
                return;
            }
            need_sync
        };

        if let (Some(sync_sub), Some(device)) = (sync_target, attached.as_ref()) {
            let mut retired = device.retired_submission_id_fast();
            if sync_sub > retired {
                retired = device.reclaim_nonblocking();
            }
            if sync_sub > retired {
                let _ = device.wait_or_flush_submission(sync_sub);
            }
        }
        let retired = attached
            .as_ref()
            .map_or(u64::MAX, |d| d.retired_submission_id_fast());
        let mut buffers = self.buffers.lock().expect("buffers");
        let Some(buffer) = buffers.get_mut(handle) else {
            return;
        };
        buffer.prune_pending_updates(retired);
        let end = offset.saturating_add(size).min(buffer.size);
        if offset >= end {
            return;
        }
        let len = end - offset;
        if let (Some(device), Some(alloc)) = (attached.as_ref(), buffer.allocation.as_ref()) {
            device.invalidate_allocation(alloc, offset as u64, len as u64);
        }
        buffer.read_into(offset, len, out);
        for &(_, p_off, ref p_data) in &buffer.pending_gpu_updates {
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
                let mut buffers = self.buffers.lock().expect("buffers");
                if let Some(bytes) = buffers
                    .get_mut(handle)
                    .and_then(|b| b.read_shadow(bda_write_gen, offset, size))
                {
                    return bytes;
                }
                buffers.get_mut(handle).map_or((0, false), |b| {
                    let has_m = b.has_overlapping_mirror(cur_epoch, offset, size);
                    let real_sub = b.real_gpu_written_sub_for_range(retired_fast, offset, size);
                    let upd_sub = b.gpu_update_sub_for_range(retired_fast, offset, size);
                    (real_sub.max(upd_sub), has_m)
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
                    retired = device.reclaim_nonblocking();
                }
                if gpu_written_sub > retired {
                    let _ = device.wait_or_flush_submission(gpu_written_sub);
                }
            }
        }
        {
            let buffers = self.buffers.lock().expect("buffers");
            let Some(buffer) = buffers.get(handle) else {
                return Vec::new();
            };
            if !buffer.is_sparse() && !buffer.is_unmapped_vram() {
                if let (Some(device), Some(alloc)) = (attached.as_ref(), buffer.allocation.as_ref())
                {
                    let end = offset.saturating_add(size).min(buffer.size);
                    if offset < end {
                        device.invalidate_allocation(alloc, offset as u64, (end - offset) as u64);
                    }
                }
                return buffer.read(offset, size);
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
            let mut buffers = self.buffers.lock().expect("buffers");
            let Some(buffer) = buffers.get_mut(handle) else {
                return Vec::new();
            };
            if let Some(bytes) = buffer.read_shadow(bda_write_gen, offset, size) {
                return bytes;
            }
            if !buffer.is_sparse() && !buffer.is_unmapped_vram() {
                if let (Some(device), Some(alloc)) = (attached.as_ref(), buffer.allocation.as_ref())
                {
                    let end = offset.saturating_add(size).min(buffer.size);
                    if offset < end {
                        device.invalidate_allocation(alloc, offset as u64, (end - offset) as u64);
                    }
                }
                return buffer.read(offset, size);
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
        if size == 0 {
            return;
        }
        if let Some(device) = self.attached_device() {
            let retired = device.retired_submission_id_fast();
            let cur_epoch = device.mirror_epoch_fast();
            let last_bda_sub = device.last_bda_submission_fast();
            let target = {
                let mut buffers = self.buffers.lock().expect("buffers");
                if let Some(b) = buffers.get_mut(handle) {
                    let end = offset.saturating_add(size).min(b.size);
                    let total_len = end.saturating_sub(offset);
                    if total_len == 0 {
                        return;
                    }
                    if b.is_unmapped_vram() && total_len <= MAX_CPU_RELAYED_BYTES {
                        drop(buffers);
                        let mut data = value.to_le_bytes().repeat(total_len.div_ceil(4));
                        data.truncate(total_len);
                        self.set_data(handle, offset, &data);
                        return;
                    }
                    let bda_busy = b.bda_exposed && last_bda_sub > retired;
                    let can_host_fill = total_len <= 1024 * 1024
                        && !b.is_sparse()
                        && !b.is_sparse_aliased
                        && !bda_busy
                        && b.allocation
                            .as_ref()
                            .and_then(Allocation::mapped_ptr)
                            .is_some()
                        && !b.is_range_in_use(retired, offset, total_len)
                        && b.real_gpu_written_sub_for_range(retired, offset, total_len) == 0
                        && b.gpu_update_sub_for_range(retired, offset, total_len) == 0
                        && !b.has_overlapping_mirror(cur_epoch, offset, total_len);
                    if can_host_fill {
                        if b.is_quad_index_source {
                            b.prune_pending_updates(retired);
                        }
                        if let Some(alloc) = b.allocation.as_ref() {
                            if let Some(ptr) = alloc.mapped_ptr() {
                                let dst = ptr.as_ptr().cast::<u8>();
                                let bytes = value.to_le_bytes();
                                // SAFETY: `[offset..offset + total_len)` is within the mapped
                                // host-visible allocation and completely idle on the GPU.
                                unsafe {
                                    let base = dst.add(offset);
                                    if offset % 4 == 0 {
                                        let words = total_len / 4;
                                        #[allow(clippy::cast_ptr_alignment)]
                                        let wptr = base.cast::<u32>();
                                        for i in 0..words {
                                            wptr.add(i).write_unaligned(value);
                                        }
                                        let rem_off = words * 4;
                                        for (i, &byte) in
                                            bytes.iter().take(total_len - rem_off).enumerate()
                                        {
                                            base.add(rem_off + i).write(byte);
                                        }
                                    } else {
                                        for i in 0..total_len {
                                            base.add(i).write(bytes[i % 4]);
                                        }
                                    }
                                }
                                device.flush_allocation(alloc, offset as u64, total_len as u64);
                                if !b.shadow_pages.is_empty() {
                                    // SAFETY: written slice is within mapped memory and does not alias `shadow_pages`.
                                    let filled = unsafe {
                                        std::slice::from_raw_parts(dst.add(offset), total_len)
                                    };
                                    b.update_existing_shadow_pages(retired, offset, filled);
                                }
                                b.write_gen = b.write_gen.wrapping_add(1);
                                if diag_rpe_bcp_enabled() {
                                    RPE_BCP_FILL_FAST.fetch_add(1, AtomicOrdering::Relaxed);
                                }
                                return;
                            }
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
                    let pre = vk::BufferMemoryBarrier::default()
                        .src_access_mask(
                            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                        )
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(vk_buf)
                        .offset(offset as u64)
                        .size(fill_size as u64);
                    let post = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(
                            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                        )
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(vk_buf)
                        .offset(offset as u64)
                        .size(fill_size as u64);
                    let mut rec = device.recorder();
                    if diag_rpe_bcp_enabled() {
                        RPE_BCP_FILL_GPU.fetch_add(1, AtomicOrdering::Relaxed);
                        RPE_BCP_FILL_BYTES.fetch_add(fill_size as u64, AtomicOrdering::Relaxed);
                    }
                    rec.end_render_pass_reason(&device, 8);
                    if let Ok((_, cmd)) = rec.ensure_recording(&device) {
                        let sub_id = rec.current_submission_id();
                        let retired = rec.retired_submission_id();
                        // SAFETY: `cmd` is recording outside a render pass; offset & size are 4-aligned.
                        unsafe {
                            dev.cmd_pipeline_barrier(
                                cmd,
                                stages,
                                vk::PipelineStageFlags::TRANSFER,
                                vk::DependencyFlags::empty(),
                                &[],
                                &[pre],
                                &[],
                            );
                            dev.cmd_fill_buffer(
                                cmd,
                                vk_buf,
                                offset as u64,
                                fill_size as u64,
                                value,
                            );
                            dev.cmd_pipeline_barrier(
                                cmd,
                                vk::PipelineStageFlags::TRANSFER,
                                stages,
                                vk::DependencyFlags::empty(),
                                &[],
                                &[post],
                                &[],
                            );
                        }
                        let _ = rec.note_command(&device);
                        drop(rec);
                        {
                            let mut buffers = self.buffers.lock().expect("buffers");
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
                            if let Some(tail_sub) = Self::record_gpu_buffer_update(
                                &device,
                                vk_buf,
                                tail_off as u64,
                                &bytes[..tail_len],
                            ) {
                                if let Some(b) =
                                    self.buffers.lock().expect("buffers").get_mut(handle)
                                {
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
                    if let Some(sub_id) =
                        Self::record_gpu_buffer_update(&device, vk_buf, offset as u64, &data)
                    {
                        let retired = device.retired_submission_id_fast();
                        if let Some(b) = self.buffers.lock().expect("buffers").get_mut(handle) {
                            b.mark_range_used(sub_id, retired, offset, total_len);
                            b.mark_real_gpu_written_range(sub_id, retired, offset, total_len);
                        }
                        return;
                    }
                }
            }
        }
        let buffers = self.buffers.lock().expect("buffers");
        if let Some(buffer) = buffers.get(handle) {
            let bytes = value.to_le_bytes();
            let data: Vec<u8> = (0..size).map(|i| bytes[i % 4]).collect();
            buffer.write(offset, &data);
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
        let mut buffers = self.buffers.lock().expect("buffers");
        let (dst_vram, dst_avail) = buffers
            .get(dst)
            .map(|d| (d.is_unmapped_vram(), d.size.saturating_sub(dst_offset)))?;
        let s = buffers.get_mut(src)?;
        let len = size.min(s.size.saturating_sub(src_offset)).min(dst_avail);
        if len == 0 || len > MAX_CPU_RELAYED_BYTES {
            return None;
        }
        if s.is_unmapped_vram() {
            return s.read_shadow(device.bda_write_gen_fast(), src_offset, len);
        }
        let readable = dst_vram
            && s.is_host_cached
            && !s.is_sparse()
            && !s.is_sparse_aliased
            && !(s.bda_exposed && device.last_bda_submission_fast() > retired)
            && s.real_gpu_written_sub_for_range(retired, src_offset, len) == 0
            && s.gpu_update_sub_for_range(retired, src_offset, len) == 0
            && !s.has_overlapping_mirror(device.mirror_epoch_fast(), src_offset, len);
        let alloc = s.allocation.as_ref().filter(|_| readable)?;
        device.invalidate_allocation(alloc, src_offset as u64, len as u64);
        Some(s.read(src_offset, len))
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
        if size == 0 {
            return;
        }
        if let Some(device) = self.attached_device() {
            if let Some(bytes) =
                self.vram_copy_known_bytes(&device, src, dst, src_offset, dst_offset, size)
            {
                self.set_data(dst, dst_offset, &bytes);
                return;
            }
            let retired = device.retired_submission_id_fast();
            let cur_epoch = device.mirror_epoch_fast();
            let last_bda_sub = device.last_bda_submission_fast();
            let pair = {
                let mut buffers = self.buffers.lock().expect("buffers");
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
                    let mut host_done = false;
                    let mut miss_reason: u8 = 0; // 1=too_big, 2=src_gpu, 3=dst_busy, 4=other
                    if copy_size > 256 * 1024 {
                        miss_reason = 1;
                    } else if src == dst {
                        if let Some(b) = buffers.get_mut(src) {
                            let bda_busy = b.bda_exposed && last_bda_sub > retired;
                            let mapped = b.allocation.as_ref().and_then(Allocation::mapped_ptr);
                            let eligible = !b.is_sparse()
                                && !b.is_sparse_aliased
                                && b.is_host_cached
                                && !bda_busy
                                && mapped.is_some();
                            if !eligible {
                                miss_reason = 4;
                            } else if b
                                .real_gpu_written_sub_for_range(retired, src_offset, copy_size)
                                != 0
                                || b.gpu_update_sub_for_range(retired, src_offset, copy_size) != 0
                                || b.has_overlapping_mirror(cur_epoch, src_offset, copy_size)
                            {
                                miss_reason = 2;
                            } else if b.is_range_in_use(retired, dst_offset, copy_size)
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
                                    if b.is_quad_index_source {
                                        b.prune_pending_updates(retired);
                                    }
                                    b.write_gen = b.write_gen.wrapping_add(1);
                                    host_done = true;
                                }
                            }
                        }
                    } else if let Some((s, d)) = buffers.get_two_mut(src, dst) {
                        let s_bda_busy = s.bda_exposed && last_bda_sub > retired;
                        let d_bda_busy = d.bda_exposed && last_bda_sub > retired;
                        if s.is_sparse()
                            || s.is_sparse_aliased
                            || !s.is_host_cached
                            || s_bda_busy
                            || d.is_sparse()
                            || d.is_sparse_aliased
                            || d_bda_busy
                        {
                            miss_reason = 4;
                        } else if d.is_range_in_use(retired, dst_offset, copy_size)
                            || d.real_gpu_written_sub_for_range(retired, dst_offset, copy_size) != 0
                            || d.gpu_update_sub_for_range(retired, dst_offset, copy_size) != 0
                            || d.has_overlapping_mirror(cur_epoch, dst_offset, copy_size)
                        {
                            miss_reason = 3;
                        } else {
                            let s_clean_canonical = s
                                .real_gpu_written_sub_for_range(retired, src_offset, copy_size)
                                == 0
                                && s.gpu_update_sub_for_range(retired, src_offset, copy_size) == 0
                                && !s.has_overlapping_mirror(cur_epoch, src_offset, copy_size);
                            let s_shadow_ok = !s_clean_canonical
                                && !s.shadow_pages.is_empty()
                                && s.can_read_host_shadow(
                                    retired, cur_epoch, src_offset, copy_size,
                                );
                            if !s_clean_canonical && !s_shadow_ok {
                                miss_reason = 2;
                            } else if let (Some(s_alloc), Some(d_alloc)) =
                                (s.allocation.as_ref(), d.allocation.as_ref())
                            {
                                if let (Some(s_ptr), Some(d_ptr)) =
                                    (s_alloc.mapped_ptr(), d_alloc.mapped_ptr())
                                {
                                    device.invalidate_allocation(
                                        s_alloc,
                                        src_offset as u64,
                                        copy_size as u64,
                                    );
                                    let src_base = s_ptr.as_ptr().cast::<u8>().cast_const();
                                    let dst_base = d_ptr.as_ptr().cast::<u8>();
                                    if s_clean_canonical {
                                        // SAFETY: distinct buffers held under `buffers` lock,
                                        // both slices in-bounds, `src` clean, `dst` idle on GPU.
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
                                        // `d` is idle on GPU and in-bounds for `copy_size`.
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
                                    if !d.shadow_pages.is_empty() {
                                        let copied = unsafe {
                                            std::slice::from_raw_parts(
                                                dst_base.add(dst_offset),
                                                copy_size,
                                            )
                                        };
                                        d.update_existing_shadow_pages(retired, dst_offset, copied);
                                    }
                                    if d.is_quad_index_source {
                                        d.prune_pending_updates(retired);
                                    }
                                    d.write_gen = d.write_gen.wrapping_add(1);
                                    host_done = true;
                                } else {
                                    miss_reason = 4;
                                }
                            } else {
                                miss_reason = 4;
                            }
                        }
                    } else {
                        miss_reason = 4;
                    }
                    drop(buffers);
                    if host_done {
                        if diag_rpe_bcp_enabled() {
                            RPE_BCP_COPY_FAST.fetch_add(1, AtomicOrdering::Relaxed);
                        }
                        return;
                    }
                    if diag_rpe_bcp_enabled() {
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
                    let pre = [
                        vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(src_buf)
                            .offset(src_offset as u64)
                            .size(copy_size as u64),
                        vk::BufferMemoryBarrier::default()
                            .src_access_mask(
                                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                            )
                            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(dst_buf)
                            .offset(dst_offset as u64)
                            .size(copy_size as u64),
                    ];
                    let post = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(
                            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                        )
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(dst_buf)
                        .offset(dst_offset as u64)
                        .size(copy_size as u64);
                    let mut rec = device.recorder();
                    if diag_rpe_bcp_enabled() {
                        RPE_BCP_COPY_GPU.fetch_add(1, AtomicOrdering::Relaxed);
                        RPE_BCP_COPY_BYTES.fetch_add(copy_size as u64, AtomicOrdering::Relaxed);
                    }
                    rec.end_render_pass_reason(&device, 8);
                    if let Ok((_, cmd)) = rec.ensure_recording(&device) {
                        let sub_id = rec.current_submission_id();
                        let retired = rec.retired_submission_id();
                        // SAFETY: `cmd` is recording outside a render pass.
                        unsafe {
                            dev.cmd_pipeline_barrier(
                                cmd,
                                stages,
                                vk::PipelineStageFlags::TRANSFER,
                                vk::DependencyFlags::empty(),
                                &[],
                                &pre,
                                &[],
                            );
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
                            dev.cmd_pipeline_barrier(
                                cmd,
                                vk::PipelineStageFlags::TRANSFER,
                                stages,
                                vk::DependencyFlags::empty(),
                                &[],
                                &[post],
                                &[],
                            );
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
                            let mut buffers = self.buffers.lock().expect("buffers");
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
        let buffers = self.buffers.lock().expect("buffers");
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
        self.buffers
            .lock()
            .expect("buffers")
            .get(handle)
            .map(VulkanBuffer::handle)
    }

    /// Look up `(vk::Buffer, size_bytes)` for `handle` without marking any GPU
    /// use (for creating views; draws mark the ranges they actually read).
    #[must_use]
    pub(crate) fn vk_buffer_and_size(&self, handle: BufferHandle) -> Option<(vk::Buffer, usize)> {
        self.buffers
            .lock()
            .expect("buffers")
            .get(handle)
            .map(|b| (b.handle(), b.size()))
    }

    /// Acquire a single mutable lock over all registered buffers so draw setup
    /// can resolve and range-mark every bound buffer without repeated locking.
    #[must_use]
    pub(crate) fn lock_guard(&self, retired: u64, mirror_epoch: u64) -> BufferRegistryGuard<'_> {
        BufferRegistryGuard {
            guard: self.buffers.lock().expect("buffers"),
            retired,
            mirror_epoch,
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
        let mut buffers = self.buffers.lock().expect("buffers");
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

    /// Look up `(vk::Buffer, size_bytes)` for `handle`, mark the whole buffer
    /// used by `sub_id`, AND record that `sub_id` writes to it on the GPU.
    #[must_use]
    pub(crate) fn vk_buffer_marked_written(
        &self,
        handle: BufferHandle,
        sub_id: u64,
    ) -> Option<(vk::Buffer, usize)> {
        let mut buffers = self.buffers.lock().expect("buffers");
        let (res, backings) = match buffers.get_mut(handle) {
            Some(buf) => {
                buf.mark_used_whole(sub_id);
                buf.mark_real_gpu_written(sub_id);
                (
                    Some((buf.handle(), buf.size())),
                    buf.sparse_backings.clone(),
                )
            }
            None => (None, None),
        };
        if let Some(backings) = backings {
            buffers.propagate_sparse(&backings, sub_id, 0, 0, usize::MAX, true, true);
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
        let mut buffers = self.buffers.lock().expect("buffers");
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

    /// Mark a batch of `(handle, offset, len)` buffer ranges as referenced by
    /// `sub_id` (`len == usize::MAX` marks the whole buffer).
    pub(crate) fn mark_ranges_used(
        &self,
        ranges: &[(BufferHandle, usize, usize)],
        sub_id: u64,
        retired: u64,
    ) {
        if ranges.is_empty() {
            return;
        }
        let mut buffers = self.buffers.lock().expect("buffers");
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
        let removed = self.buffers.lock().expect("buffers").remove(handle);
        if let Some(mut buffer) = removed {
            if buffer.is_unmapped_vram() || buffer.is_sparse() {
                // Outlast readbacks that looked the handle up before its removal.
                drop(self.readback_gate.write());
            }
            if buffer.vram_bytes > 0 {
                device.release_vram_buffer(buffer.vram_bytes);
            }
            device.bump_buf_resolve_gen();
            // Do NOT bump `buf_delete_gen` here: `defer_drop` checks
            // `persistent_ref_buffers.contains(vk_buf)` and only retires
            // persistent descriptor pools when a deleted `VkBuffer` is actually
            // referenced by a cached Set 1 descriptor set (transient UBO/VB
            // deletes never wipe cached Set 1/2/3 descriptor sets).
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
        let fb = RPE_BCP_FILL_BYTES.swap(0, AtomicOrdering::Relaxed);
        let cg = RPE_BCP_COPY_GPU.swap(0, AtomicOrdering::Relaxed);
        let cf = RPE_BCP_COPY_FAST.swap(0, AtomicOrdering::Relaxed);
        let cb = RPE_BCP_COPY_BYTES.swap(0, AtomicOrdering::Relaxed);
        let cs = RPE_BCP_COPY_SRC_GPU.swap(0, AtomicOrdering::Relaxed);
        let cd = RPE_BCP_COPY_DST_BUSY.swap(0, AtomicOrdering::Relaxed);
        let ct = RPE_BCP_COPY_TOO_BIG.swap(0, AtomicOrdering::Relaxed);
        let co = RPE_BCP_COPY_OTHER.swap(0, AtomicOrdering::Relaxed);
        if sp + gt + fg + ff + cg + cf > 0 {
            eprintln!(
                "[diag-rpe-bcp] sparse={sp} get={gt} fill_gpu={fg} ({:.1}MiB) fill_fast={ff} copy_gpu={cg} ({:.1}MiB src_gpu={cs} dst_busy={cd} big={ct} other={co}) copy_fast={cf}",
                fb as f64 / (1024.0 * 1024.0),
                cb as f64 / (1024.0 * 1024.0),
            );
        }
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
        let sd_cpu = SET_DATA_CPU_DIRECT.swap(0, AtomicOrdering::Relaxed);
        let sd_rng = SET_DATA_GPU_RANGE.swap(0, AtomicOrdering::Relaxed);
        let sd_bda = SET_DATA_GPU_BDA_ONLY.swap(0, AtomicOrdering::Relaxed);
        let sd_sp = SET_DATA_GPU_SPARSE.swap(0, AtomicOrdering::Relaxed);
        let sd_vram = SET_DATA_VRAM_IDLE.swap(0, AtomicOrdering::Relaxed);
        if sd_cpu + sd_rng + sd_bda + sd_sp + sd_vram > 0 {
            eprintln!(
                "[diag-set-data] cpu={sd_cpu} vram_idle={sd_vram} gpu_range={sd_rng} gpu_bda_only={sd_bda} gpu_sparse={sd_sp}"
            );
        }
    }

    /// Free all remaining buffers (called when the renderer is dropped).
    pub fn clear(&self, device: &VulkanDevice) {
        Self::dump_diag_stats();
        device.bump_buf_resolve_gen();
        device.bump_buf_delete_gen();
        let _ = device.flush_and_wait();
        let _gate = self.readback_gate.write();
        let mut buffers = self.buffers.lock().expect("buffers");
        for mut buffer in buffers.drain_all() {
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
}

/// Locked handle onto [`BufferRegistry`] allowing single-lock resolution and
/// range-marking of every buffer bound by a draw or compute dispatch.
pub(crate) struct BufferRegistryGuard<'a> {
    guard: MutexGuard<'a, BufferTable>,
    retired: u64,
    mirror_epoch: u64,
}

impl BufferRegistryGuard<'_> {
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
                        self.retired,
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
        buf.mark_range_used(sub_id, self.retired, offset, mark_len);
        let vk_buf = buf.handle();
        let buf_size = buf.size();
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
        })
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

    /// Look up `(vk::Buffer, size_bytes)` for `handle` and mark `[offset, offset + len)`
    /// (or `[offset, size_bytes)` when `len == 0`) as used by `sub_id`.
    #[must_use]
    pub(crate) fn vk_buffer_marked_range(
        &mut self,
        handle: BufferHandle,
        sub_id: u64,
        offset: usize,
        len: usize,
    ) -> Option<(vk::Buffer, usize)> {
        let buf = self.guard.get_mut(handle)?;
        let mark_len = if len == 0 {
            buf.size.saturating_sub(offset)
        } else {
            len
        };
        buf.mark_range_used(sub_id, self.retired, offset, mark_len);
        let vk_buf = buf.handle();
        let buf_size = buf.size();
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
        Some((vk_buf, buf_size))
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

    /// Note that a shader can write anywhere from `offset` to the end of `handle`,
    /// even beyond the range the guest declared, so CPU copies of those bytes are
    /// not trusted anymore.
    pub(crate) fn mark_shader_writable_from(&mut self, handle: BufferHandle, offset: usize) {
        let Some(buf) = self.guard.get_mut(handle) else {
            return;
        };
        buf.mark_shadow_stale(offset, usize::MAX);
        let Some(backings) = buf.sparse_backings.clone() else {
            return;
        };
        for &(span_off, backing, backing_off, span_size) in backings.iter() {
            let skipped = offset.saturating_sub(span_off).min(span_size);
            if let Some(b) = self.guard.get_mut(backing) {
                b.mark_shadow_stale(backing_off + skipped, span_size - skipped);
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
        BufferRegistry, HostShadow, MIN_FREE_VRAM_MIB, MIN_VRAM_BUFFER_SIZE, MirrorSlice,
        insert_mirror_segment, is_vram_scarce, prefers_vram,
    };
    use crate::device::VulkanDevice;
    use ryujinx_graphics_gal::BufferAccess;

    #[test]
    fn host_shadow_serves_only_bytes_the_cpu_wrote_last() {
        let mut shadow = HostShadow::new(1000, 0);
        assert!(shadow.get(0, 16).is_none(), "nothing written yet");
        assert!(!shadow.write(0, &[1; 1000]));
        assert_eq!(shadow.get(250, 12), Some(&[1u8; 12][..]));
        assert!(shadow.get(990, 11).is_none(), "out of bounds");

        // GPU writes to block 1 (`256..512`) hide any range touching it.
        shadow.mark_stale(300, 4);
        assert!(shadow.get(255, 2).is_none());
        assert!(shadow.get(0, 256).is_some() && shadow.get(512, 488).is_some());
        // Rewriting part of the block is not enough to know the rest of it.
        assert!(!shadow.write(300, &[2; 64]));
        assert!(shadow.get(300, 64).is_none());
        assert!(shadow.write(256, &[3; 256]));
        assert_eq!(shadow.get(256, 256), Some(&[3u8; 256][..]));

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
        let blocks = 200;
        let mut shadow = HostShadow::new(blocks * 256, 0);
        shadow.write(0, &vec![0; blocks * 256]);
        shadow.mark_stale(60 * 256, 100 * 256);
        for block in 0..blocks {
            let stale = (60..160).contains(&block);
            assert_eq!(
                shadow.get(block * 256, 256).is_none(),
                stale,
                "block {block}"
            );
        }
        shadow.mark_stale(0, usize::MAX);
        assert!(shadow.get((blocks - 1) * 256, 1).is_none());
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

        assert!(!is_vram_scarce(0, 1000, 1000 + MIN_FREE_VRAM_MIB));
        assert!(is_vram_scarce(0, 1001, 1000 + MIN_FREE_VRAM_MIB));
        assert!(is_vram_scarce(1, 0, 24_576), "textures spilled before");
        assert!(is_vram_scarce(0, 3300, 3214), "over budget");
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
            let mut buffers = registry.buffers.lock().expect("buffers");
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
                let mut buffers = registry.buffers.lock().expect("buffers");
                let buf = buffers.get_mut(handle).expect("buffer");
                // Adjacent [0,256) and [256,512) in sub 5 coalesce into one [0,512) range.
                let len_after_merge = buf.used_ranges_cur.len();
                let overlap_in_use = buf.is_range_in_use(4, 128, 64);
                let disjoint_in_use = buf.is_range_in_use(4, 512, 256);
                let retired_in_use = buf.is_range_in_use(5, 0, 256);
                let final_ranges = (buf.used_ranges_cur.clone(), buf.used_ranges.clone());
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
            let mut buffers = registry.buffers.lock().expect("buffers");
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
            if let Some(s) = registry.buffers.lock().expect("buffers").get_mut(src) {
                s.update_shadow_pages_for_gpu_write(retired, 256, &updated);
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
            let mut buffers = registry.buffers.lock().expect("buffers");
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
}
