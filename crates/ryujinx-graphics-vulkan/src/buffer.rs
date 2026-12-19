// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A Vulkan GPU buffer + the renderer-side registry mapping opaque
//! [`BufferHandle`]s to live buffers.
//!
//! Buffers are host-visible and persistently mapped. When a buffer is idle on
//! the GPU (`last_used_submission <= retired_submission_id`), CPU `set_data`
//! writes directly to mapped memory. When a buffer has already been referenced
//! by commands in the active or in-flight command buffer, `set_data` records an
//! ordered GPU-side update (`vkCmdUpdateBuffer` or staging `vkCmdCopyBuffer`)
//! onto the active command buffer so earlier draws in the same batch observe the
//! prior contents without stalling the CPU. `get_data` flushes pending GPU work
//! before reading back, and `delete` defers destruction until fence retirement.

use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};

use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::Allocation;
use ryujinx_graphics_gal::BufferHandle;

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
fn buffer_pipeline_stages(device: &VulkanDevice) -> vk::PipelineStageFlags {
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

/// A host-visible, persistently-mapped Vulkan buffer with per-range submission
/// tracking.
pub struct VulkanBuffer {
    buffer: vk::Buffer,
    allocation: Option<Allocation>,
    size: usize,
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
    /// Range-tracked CPU-sourced GPU uploads `(sub_id, start, end)` so
    /// `get_data` at an unrelated offset never stalls on an active `set_data`
    /// upload elsewhere in a large buffer.
    gpu_update_ranges: Vec<(u64, usize, usize)>,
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
    /// Active mid-render-pass staging mirrors `(dst_off, len, staging_buf, staging_off)`
    /// allowing read-only UBO/VB/IB draws in the same render pass to bind the updated
    /// bytes directly from staging memory without breaking the render pass.
    active_mirrors: Vec<(usize, usize, vk::Buffer, u64)>,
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
}

impl VulkanBuffer {
    /// Create a `size`-byte buffer usable for vertex/index/uniform/storage data
    /// and transfers.
    fn new(device: &VulkanDevice, size: usize) -> Result<Self, VulkanError> {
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
        let (buffer, allocation) =
            device.create_host_buffer(size.max(1), usage, MemoryLocation::CpuToGpu)?;
        Ok(Self {
            buffer,
            allocation: Some(allocation),
            size,
            whole_used_submission: 0,
            real_gpu_written_submission: 0,
            real_gpu_written_ranges: Vec::new(),
            gpu_update_submission: 0,
            gpu_update_whole_submission: 0,
            gpu_update_ranges: Vec::new(),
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
        })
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
            return false;
        }
        true
    }

    /// Whether any active mid-pass staging mirror overlaps `[offset, offset + len)`.
    fn has_overlapping_mirror(&mut self, cur_epoch: u64, offset: usize, len: usize) -> bool {
        if !self.has_active_mirrors(cur_epoch) {
            return false;
        }
        let end = offset.saturating_add(len);
        self.active_mirrors
            .iter()
            .any(|&(mo, ml, _, _)| offset < mo.saturating_add(ml) && end > mo)
    }

    /// Record a mid-pass staging mirror `(offset, len) -> (stg_buf, stg_off)`
    /// for `cur_epoch`, dropping any earlier mirror completely superseded by it.
    fn record_mirror(
        &mut self,
        cur_epoch: u64,
        offset: usize,
        len: usize,
        stg_buf: vk::Buffer,
        stg_off: u64,
    ) {
        if self.mirror_epoch != cur_epoch {
            self.active_mirrors.clear();
            self.mirror_epoch = cur_epoch;
        }
        let new_end = offset.saturating_add(len);
        self.active_mirrors
            .retain(|&(mo, ml, _, _)| !(offset <= mo && new_end >= mo.saturating_add(ml)));
        self.active_mirrors.push((offset, len, stg_buf, stg_off));
    }

    /// Look up whether `[offset, offset + len)` is cleanly canonical, fully
    /// covered by the newest overlapping mid-pass mirror, or partially overlapped.
    fn lookup_mirror(&mut self, cur_epoch: u64, offset: usize, len: usize) -> MirrorLookup {
        if !self.has_active_mirrors(cur_epoch) {
            return MirrorLookup::Canonical;
        }
        let end = offset.saturating_add(len);
        for &(mo, ml, stg_buf, stg_off) in self.active_mirrors.iter().rev() {
            let m_end = mo.saturating_add(ml);
            if offset < m_end && end > mo {
                if mo <= offset && m_end >= end {
                    return MirrorLookup::Mirrored(stg_buf, stg_off + (offset - mo) as u64);
                }
                return MirrorLookup::NeedsFlush;
            }
        }
        MirrorLookup::Canonical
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
        if self.gpu_update_ranges.is_empty() {
            return max_sub;
        }
        let end = offset.saturating_add(size).min(self.size);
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
        if offset < end {
            if self.gpu_update_ranges.len() >= 64 {
                self.gpu_update_ranges.retain(|&(s, _, _)| s > retired);
                if self.gpu_update_ranges.len() >= 64 {
                    if sub_id > self.gpu_update_whole_submission {
                        self.gpu_update_whole_submission = sub_id;
                    }
                    for &(s, _, _) in &self.gpu_update_ranges {
                        if s > self.gpu_update_whole_submission {
                            self.gpu_update_whole_submission = s;
                        }
                    }
                    self.gpu_update_ranges.clear();
                } else {
                    self.gpu_update_ranges.push((sub_id, offset, end));
                }
            } else {
                self.gpu_update_ranges.push((sub_id, offset, end));
            }
        }
        self.write_gen = self.write_gen.wrapping_add(1);
        if self.is_quad_index_source {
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

    /// Insert/coalesce `[start, end)` into the sorted non-overlapping list
    /// `self.used_ranges_cur` in `O(log N)` lookup time.
    fn insert_cur_range(&mut self, start: usize, end: usize) {
        let ranges = &mut self.used_ranges_cur;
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

    /// Create a buffer of `size` bytes and return its handle.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if buffer creation fails.
    pub fn create(&self, device: &VulkanDevice, size: usize) -> Result<BufferHandle, VulkanError> {
        let buffer = VulkanBuffer::new(device, size)?;
        Ok(self.buffers.lock().expect("buffers").insert(buffer))
    }

    /// Write `data` at `offset` into the buffer `handle` refers to.
    ///
    /// If the target byte range `[offset, offset + data.len())` does not overlap
    /// any unretired GPU submission reference, writes directly to mapped memory
    /// without breaking an open render pass. Only when a genuine byte-range
    /// hazard exists does this record an ordered GPU-side update onto the active
    /// command buffer.
    pub fn set_data(&self, handle: BufferHandle, offset: usize, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let t_prof =
            ryujinx_common::performance_counter::perf_prof::enabled().then(std::time::Instant::now);
        let dev = self.attached_device();
        let (current_sub, retired) = dev.as_ref().map_or((0, u64::MAX), |d| {
            (
                d.current_submission_id_fast(),
                d.retired_submission_id_fast(),
            )
        });
        let in_use_info = {
            let mut buffers = self.buffers.lock().expect("buffers");
            let Some(buffer) = buffers.get_mut(handle) else {
                return;
            };
            let end = offset.saturating_add(data.len()).min(buffer.size);
            if offset >= end {
                return;
            }
            let len = end - offset;
            let res = if let Some((max_sub, covered_in_current)) =
                buffer.range_in_use_state(retired, current_sub, offset, len)
            {
                let can_mirror = len <= 65_536
                    && !buffer.is_quad_index_source
                    && buffer.real_gpu_written_sub_for_range(retired, offset, len) == 0;
                Some((
                    buffer.handle(),
                    len,
                    max_sub,
                    covered_in_current,
                    can_mirror,
                ))
            } else {
                if buffer.is_quad_index_source {
                    buffer.prune_pending_updates(retired);
                }
                buffer.write(offset, &data[..len]);
                buffer.write_gen = buffer.write_gen.wrapping_add(1);
                if let (Some(device), Some(alloc)) = (dev.as_ref(), buffer.allocation.as_ref()) {
                    device.flush_allocation(alloc, offset as u64, len as u64);
                }
                None
            };
            drop(buffers);
            res
        };

        if let (Some((vk_buf, len, max_sub, covered_in_current, can_mirror)), Some(device)) =
            (in_use_info, dev)
        {
            // Only poll fences when every referencing submission is already
            // submitted (`max_sub < current_sub`); a range referenced by the
            // still-recording command buffer (`max_sub >= current_sub`) cannot
            // possibly have retired yet.
            let new_retired = if max_sub < current_sub {
                let polled = device.recorder().reclaim_nonblocking(&device);
                if polled > retired {
                    let mut buffers = self.buffers.lock().expect("buffers");
                    if let Some(buffer) = buffers.get_mut(handle) {
                        if !buffer.is_range_in_use(polled, offset, len) {
                            if buffer.is_quad_index_source {
                                buffer.prune_pending_updates(polled);
                            }
                            buffer.write(offset, &data[..len]);
                            buffer.write_gen = buffer.write_gen.wrapping_add(1);
                            if let Some(alloc) = buffer.allocation.as_ref() {
                                device.flush_allocation(alloc, offset as u64, len as u64);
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
            // Mid-render-pass mirror fast path: copy small updates into a
            // 256-byte-aligned staging slice WITHOUT ending the open render pass;
            // subsequent read-only draws bind the mirror directly and the copy
            // back to `vk_buf` is batched automatically when the pass ends.
            if can_mirror {
                let mirror = device.recorder().try_alloc_mirror_upload(
                    &device,
                    vk_buf,
                    offset as u64,
                    slice,
                );
                if let Some((sub_id, stg_buf, stg_off, cur_epoch)) = mirror {
                    let mut buffers = self.buffers.lock().expect("buffers");
                    if let Some(buffer) = buffers.get_mut(handle) {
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

            let sub_id = Self::record_gpu_buffer_update(&device, vk_buf, offset as u64, slice);
            if let Some(sub_id) = sub_id {
                let mut buffers = self.buffers.lock().expect("buffers");
                if let Some(buffer) = buffers.get_mut(handle) {
                    buffer.mark_gpu_update(sub_id, new_retired, offset, slice);
                    if !(covered_in_current && sub_id == current_sub) {
                        buffer.mark_range_used(sub_id, new_retired, offset, len);
                    }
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

        if len <= 65_536 && offset % 4 == 0 && len % 4 == 0 {
            let mut rec = device.recorder();
            let (_, cmd) = rec.begin_buffer_upload_in_batch(device, dst, stages).ok()?;
            let sub_id = rec.current_submission_id();
            // SAFETY: `cmd` is recording outside a render pass with the batch
            // pre-barrier already emitted; `offset` and `data.len()` are
            // multiples of 4 and `<= 65536`.
            unsafe {
                dev.cmd_update_buffer(cmd, dst, offset, data);
            }
            let _ = rec.note_command(device);
            drop(rec);
            return Some(sub_id);
        }

        let mut rec = device.recorder();
        let (_, cmd) = rec.begin_buffer_upload_in_batch(device, dst, stages).ok()?;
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
                        MemoryLocation::CpuToGpu,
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
        let sync_target = {
            let retired = attached
                .as_ref()
                .map_or(u64::MAX, |d| d.retired_submission_id_fast());
            let cur_epoch = attached.as_ref().map_or(0, |d| d.mirror_epoch_fast());
            let mut buffers = self.buffers.lock().expect("buffers");
            let Some(buffer) = buffers.get_mut(handle) else {
                return;
            };
            let was_tracked = buffer.is_quad_index_source;
            let has_mirrors = buffer.has_active_mirrors(cur_epoch);
            buffer.is_quad_index_source = true;
            let real_sub = buffer.real_gpu_written_sub_for_range(retired, offset, size);
            let upd_sub = buffer.gpu_update_submission;
            let need_sync = if real_sub > retired {
                Some(real_sub.max(upd_sub))
            } else if (has_mirrors || !was_tracked || buffer.pending_overflow) && upd_sub > retired
            {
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
    pub fn get_data(&self, handle: BufferHandle, offset: usize, size: usize) -> Vec<u8> {
        let attached = self.attached_device();
        if let Some(device) = attached.as_ref() {
            let retired_fast = device.retired_submission_id_fast();
            let cur_epoch = device.mirror_epoch_fast();
            let (gpu_written_sub, has_mirrors) = {
                let mut buffers = self.buffers.lock().expect("buffers");
                buffers.get_mut(handle).map_or((0, false), |b| {
                    let has_m = b.has_overlapping_mirror(cur_epoch, offset, size);
                    let real_sub = b.real_gpu_written_sub_for_range(retired_fast, offset, size);
                    let upd_sub = b.gpu_update_sub_for_range(retired_fast, offset, size);
                    (real_sub.max(upd_sub), has_m)
                })
            };
            if has_mirrors {
                device.end_render_pass();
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
        self.buffers
            .lock()
            .expect("buffers")
            .get(handle)
            .map_or_else(Vec::new, |buffer| {
                if let (Some(device), Some(alloc)) = (attached.as_ref(), buffer.allocation.as_ref())
                {
                    let end = offset.saturating_add(size).min(buffer.size);
                    if offset < end {
                        device.invalidate_allocation(alloc, offset as u64, (end - offset) as u64);
                    }
                }
                buffer.read(offset, size)
            })
    }

    /// Fill `size` bytes at `offset` of `handle` with the 32-bit `value`
    /// (little-endian, repeated). Uses `vkCmdFillBuffer` on the active command
    /// buffer when attached to a device, or writes mapped memory directly in
    /// standalone tests.
    pub fn fill(&self, handle: BufferHandle, offset: usize, size: usize, value: u32) {
        if size == 0 {
            return;
        }
        if let Some(device) = self.attached_device() {
            let target = {
                let buffers = self.buffers.lock().expect("buffers");
                buffers.get(handle).map(|b| (b.handle(), b.size))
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
                    rec.end_render_pass(&device);
                    if let Ok((_, cmd)) = rec.ensure_recording(&device) {
                        let sub_id = rec.current_submission_id();
                        let retired = rec.retired_submission_id();
                        // SAFETY: `cmd` is recording outside a render pass; offset & size are 4-aligned.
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
                                vk::PipelineStageFlags::ALL_COMMANDS,
                                vk::DependencyFlags::empty(),
                                &[],
                                &[post],
                                &[],
                            );
                        }
                        let _ = rec.note_command(&device);
                        drop(rec);
                        if let Some(b) = self.buffers.lock().expect("buffers").get_mut(handle) {
                            b.mark_range_used(sub_id, retired, offset, fill_size);
                            b.mark_real_gpu_written_range(sub_id, retired, offset, fill_size);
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

    /// Copy `size` bytes from `src` at `src_offset` to `dst` at `dst_offset`.
    /// Records `vkCmdCopyBuffer` on the active command buffer when attached to a
    /// device, or copies mapped memory directly in standalone tests.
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
            let pair = {
                let buffers = self.buffers.lock().expect("buffers");
                buffers.get(src).zip(buffers.get(dst)).map(|(s, d)| {
                    let s_avail = s.size.saturating_sub(src_offset);
                    let d_avail = d.size.saturating_sub(dst_offset);
                    (s.handle(), d.handle(), size.min(s_avail).min(d_avail))
                })
            };
            if let Some((src_buf, dst_buf, copy_size)) = pair {
                if copy_size > 0 {
                    let dev = device.device();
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
                    rec.end_render_pass(&device);
                    if let Ok((_, cmd)) = rec.ensure_recording(&device) {
                        let sub_id = rec.current_submission_id();
                        let retired = rec.retired_submission_id();
                        // SAFETY: `cmd` is recording outside a render pass.
                        unsafe {
                            dev.cmd_pipeline_barrier(
                                cmd,
                                vk::PipelineStageFlags::ALL_COMMANDS,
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
                                vk::PipelineStageFlags::ALL_COMMANDS,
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
                            if let Some(s) = buffers.get_mut(src) {
                                s.mark_range_used(sub_id, retired, src_offset, copy_size);
                            }
                            if let Some(d) = buffers.get_mut(dst) {
                                d.mark_range_used(sub_id, retired, dst_offset, copy_size);
                                d.mark_real_gpu_written_range(
                                    sub_id, retired, dst_offset, copy_size,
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
        let res = buffers.get_mut(handle).map(|buf| {
            buf.mark_used_whole(sub_id);
            (buf.handle(), buf.size())
        });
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
        let res = buffers.get_mut(handle).map(|buf| {
            buf.mark_used_whole(sub_id);
            buf.mark_real_gpu_written(sub_id);
            (buf.handle(), buf.size())
        });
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
                if let Some(buf) = buffers.get_mut(handle) {
                    if len == usize::MAX {
                        buf.mark_real_gpu_written(sub_id);
                    } else {
                        buf.mark_real_gpu_written_range(sub_id, retired, offset, len);
                    }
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
            if let Some(buf) = buffers.get_mut(handle) {
                if len == usize::MAX {
                    buf.mark_used_whole(sub_id);
                } else {
                    buf.mark_range_used(sub_id, retired, offset, len);
                }
            }
        }
    }

    /// Delete the buffer `handle` refers to, deferring destruction via `device`
    /// until any in-flight command buffer referencing it retires.
    pub fn delete(&self, device: &VulkanDevice, handle: BufferHandle) {
        let removed = self.buffers.lock().expect("buffers").remove(handle);
        if let Some(mut buffer) = removed {
            device.bump_buf_resolve_gen();
            device.bump_buf_delete_gen();
            let weight = buffer.size as u64;
            device.defer_drop(
                DeferredResource::Buffer(buffer.buffer, buffer.allocation.take()),
                weight,
            );
        }
    }

    /// Free all remaining buffers (called when the renderer is dropped).
    pub fn clear(&self, device: &VulkanDevice) {
        device.bump_buf_resolve_gen();
        device.bump_buf_delete_gen();
        let _ = device.flush_and_wait();
        let mut buffers = self.buffers.lock().expect("buffers");
        for mut buffer in buffers.drain_all() {
            if let Some(allocation) = buffer.allocation.take() {
                device.destroy_buffer_alloc(buffer.buffer, allocation);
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
                MirrorLookup::NeedsFlush => return Some(ResolvedBufferRange::NeedsMirrorFlush),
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
        Some(ResolvedBufferRange::Canonical {
            buf: buf.handle(),
            buf_size: buf.size(),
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
        Some((buf.handle(), buf.size()))
    }

    /// Mark the entire buffer referenced by `handle` as used by `sub_id`.
    pub(crate) fn mark_whole_used(&mut self, handle: BufferHandle, sub_id: u64) {
        if handle != BufferHandle::NULL {
            if let Some(buf) = self.guard.get_mut(handle) {
                buf.mark_used_whole(sub_id);
            }
        }
    }

    /// Record that submission `sub_id` may write to the entire `handle` on the GPU.
    pub(crate) fn mark_gpu_written(&mut self, handle: BufferHandle, sub_id: u64) {
        if handle != BufferHandle::NULL {
            if let Some(buf) = self.guard.get_mut(handle) {
                buf.mark_real_gpu_written(sub_id);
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
            if let Some(buf) = self.guard.get_mut(handle) {
                let mark_len = if len == 0 {
                    buf.size.saturating_sub(offset)
                } else {
                    len
                };
                buf.mark_real_gpu_written_range(sub_id, self.retired, offset, mark_len);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::BufferRegistry;
    use crate::device::VulkanDevice;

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
}
