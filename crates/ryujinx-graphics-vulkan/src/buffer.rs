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

use std::collections::HashMap;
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
    /// Coalesced `(sub_id, start, end)` byte intervals referenced by unretired
    /// GPU submissions. Adjacent writes in a streaming ring buffer coalesce into
    /// a single entry per submission, keeping non-overlapping `set_data` calls on
    /// the zero-stall direct `memcpy` path without breaking open render passes.
    used_ranges: Vec<(u64, usize, usize)>,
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
            used_ranges: Vec::new(),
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

    /// Record that submission `sub_id` referenced the entire buffer on the GPU.
    fn mark_used_whole(&mut self, sub_id: u64) {
        if sub_id > self.whole_used_submission {
            self.whole_used_submission = sub_id;
        }
        self.used_ranges
            .retain(|&(s, _, _)| s > self.whole_used_submission);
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
        if self.used_ranges.len() >= PRUNE_RANGES_THRESHOLD {
            self.used_ranges.retain(|&(s, _, _)| s > retired);
        }
        // Fast path: check recent entries for full containment or adjacent/overlapping merge.
        for &(s, rs, re) in self.used_ranges.iter().rev().take(8) {
            if s == sub_id && start >= rs && end <= re {
                return;
            }
        }
        if let Some(last) = self.used_ranges.last_mut() {
            if last.0 == sub_id && start <= last.2 && end >= last.1 {
                last.1 = last.1.min(start);
                last.2 = last.2.max(end);
                return;
            }
        }
        let mut merged_start = start;
        let mut merged_end = end;
        let mut merged_idx: Option<usize> = None;
        let mut i = 0;
        while i < self.used_ranges.len() {
            let (s, rs, re) = self.used_ranges[i];
            if s == sub_id && merged_start <= re && merged_end >= rs {
                merged_start = merged_start.min(rs);
                merged_end = merged_end.max(re);
                if let Some(mi) = merged_idx {
                    self.used_ranges[mi].1 = merged_start;
                    self.used_ranges[mi].2 = merged_end;
                    self.used_ranges.swap_remove(i);
                    continue;
                }
                self.used_ranges[i] = (sub_id, merged_start, merged_end);
                merged_idx = Some(i);
            }
            i += 1;
        }
        if merged_idx.is_some() {
            return;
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

    /// Read `size` bytes at `offset` (clamped to the buffer's bounds).
    fn read(&self, offset: usize, size: usize) -> Vec<u8> {
        let Some(allocation) = self.allocation.as_ref() else {
            return Vec::new();
        };
        let Some(ptr) = allocation.mapped_ptr() else {
            return Vec::new();
        };
        let end = offset.saturating_add(size).min(self.size);
        if offset >= end {
            return Vec::new();
        }
        let len = end - offset;
        let mut out = vec![0u8; len];
        // SAFETY: the source is within the mapped, host-visible allocation.
        unsafe {
            let src = ptr.as_ptr().cast::<u8>().add(offset);
            std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), len);
        }
        out
    }
}

/// Maps opaque GAL [`BufferHandle`]s to live [`VulkanBuffer`]s. Owned by the
/// renderer; handle ids start at 1 (0 is [`BufferHandle::NULL`]).
pub struct BufferRegistry {
    buffers: Mutex<HashMap<u64, VulkanBuffer>>,
    next_id: Mutex<u64>,
    /// Weak reference to the owning device so `get_data` / `set_data` / `fill` /
    /// `copy` coordinate with batched command-buffer execution without forming
    /// an `Arc` cycle or taking a lock on every buffer write.
    device: OnceLock<Weak<VulkanDevice>>,
}

impl Default for BufferRegistry {
    fn default() -> Self {
        Self {
            buffers: Mutex::new(HashMap::new()),
            next_id: Mutex::new(1),
            device: OnceLock::new(),
        }
    }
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
        let id = {
            let mut next = self.next_id.lock().expect("buffer id");
            let id = *next;
            *next += 1;
            id
        };
        self.buffers.lock().expect("buffers").insert(id, buffer);
        Ok(BufferHandle::from_raw(id))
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
            let Some(buffer) = buffers.get_mut(&handle.as_raw()) else {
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
                Some((buffer.handle(), len, max_sub, covered_in_current))
            } else {
                buffer.write(offset, &data[..len]);
                if let (Some(device), Some(alloc)) = (dev.as_ref(), buffer.allocation.as_ref()) {
                    device.flush_allocation(alloc, offset as u64, len as u64);
                }
                None
            };
            drop(buffers);
            res
        };

        if let (Some((vk_buf, len, max_sub, covered_in_current)), Some(device)) = (in_use_info, dev)
        {
            // Only poll fences when every referencing submission is already
            // submitted (`max_sub < current_sub`); a range referenced by the
            // still-recording command buffer (`max_sub >= current_sub`) cannot
            // possibly have retired yet.
            let new_retired = if max_sub < current_sub {
                let polled = device.recorder().reclaim_nonblocking(&device);
                if polled > retired {
                    let mut buffers = self.buffers.lock().expect("buffers");
                    if let Some(buffer) = buffers.get_mut(&handle.as_raw()) {
                        if !buffer.is_range_in_use(polled, offset, len) {
                            buffer.write(offset, &data[..len]);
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
            let sub_id = Self::record_gpu_buffer_update(&device, vk_buf, offset as u64, slice);
            if let Some(sub_id) = sub_id {
                if !(covered_in_current && sub_id == current_sub) {
                    let mut buffers = self.buffers.lock().expect("buffers");
                    if let Some(buffer) = buffers.get_mut(&handle.as_raw()) {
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
    /// deferred staging buffer + `vkCmdCopyBuffer` otherwise).
    fn record_gpu_buffer_update(
        device: &VulkanDevice,
        dst: vk::Buffer,
        offset: u64,
        data: &[u8],
    ) -> Option<u64> {
        let dev = device.device();
        let stages = buffer_pipeline_stages(device);
        let len = data.len();
        let pre_barrier = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(dst)
            .offset(offset)
            .size(len as u64);
        let post_barrier = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(dst)
            .offset(offset)
            .size(len as u64);

        if len <= 65_536 && offset % 4 == 0 && len % 4 == 0 {
            let mut rec = device.recorder();
            rec.end_render_pass(device);
            let (_, cmd) = rec.ensure_recording(device).ok()?;
            let sub_id = rec.current_submission_id();
            // SAFETY: `cmd` is recording outside a render pass; `offset` and
            // `data.len()` are multiples of 4 and `<= 65536`.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cmd,
                    stages,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[pre_barrier],
                    &[],
                );
                dev.cmd_update_buffer(cmd, dst, offset, data);
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    stages,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[post_barrier],
                    &[],
                );
            }
            let _ = rec.note_command(device);
            drop(rec);
            return Some(sub_id);
        }

        let mut rec = device.recorder();
        rec.end_render_pass(device);
        let (_, cmd) = rec.ensure_recording(device).ok()?;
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
        // SAFETY: `cmd` is recording outside a render pass; `staging` stays alive
        // until this submission retires.
        unsafe {
            dev.cmd_pipeline_barrier(
                cmd,
                stages,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[pre_barrier],
                &[],
            );
            dev.cmd_copy_buffer(cmd, staging, dst, &[region]);
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                stages,
                vk::DependencyFlags::empty(),
                &[],
                &[post_barrier],
                &[],
            );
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

    /// Read `size` bytes at `offset` from the buffer `handle` refers to.
    /// Flushes pending GPU work first if a device is attached and commands are
    /// in flight, so GPU writes (compute / TF / copies) are visible to CPU reads.
    #[must_use]
    pub fn get_data(&self, handle: BufferHandle, offset: usize, size: usize) -> Vec<u8> {
        let attached = self.attached_device();
        if let Some(device) = attached.as_ref() {
            let needs_flush = device.recorder().has_pending_work();
            if needs_flush {
                let _ = device.flush_and_wait();
            }
        }
        self.buffers
            .lock()
            .expect("buffers")
            .get(&handle.as_raw())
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
                buffers.get(&handle.as_raw()).map(|b| (b.handle(), b.size))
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
                        if let Some(b) = self
                            .buffers
                            .lock()
                            .expect("buffers")
                            .get_mut(&handle.as_raw())
                        {
                            b.mark_range_used(sub_id, retired, offset, fill_size);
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
                                if let Some(b) = self
                                    .buffers
                                    .lock()
                                    .expect("buffers")
                                    .get_mut(&handle.as_raw())
                                {
                                    b.mark_range_used(tail_sub, retired, tail_off, tail_len);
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
                        if let Some(b) = self
                            .buffers
                            .lock()
                            .expect("buffers")
                            .get_mut(&handle.as_raw())
                        {
                            b.mark_range_used(sub_id, retired, offset, total_len);
                        }
                        return;
                    }
                }
            }
        }
        let buffers = self.buffers.lock().expect("buffers");
        if let Some(buffer) = buffers.get(&handle.as_raw()) {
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
                buffers
                    .get(&src.as_raw())
                    .zip(buffers.get(&dst.as_raw()))
                    .map(|(s, d)| {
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
                            if let Some(s) = buffers.get_mut(&src.as_raw()) {
                                s.mark_range_used(sub_id, retired, src_offset, copy_size);
                            }
                            if let Some(d) = buffers.get_mut(&dst.as_raw()) {
                                d.mark_range_used(sub_id, retired, dst_offset, copy_size);
                            }
                        }
                        return;
                    }
                }
            }
        }
        let buffers = self.buffers.lock().expect("buffers");
        let Some(data) = buffers.get(&src.as_raw()).map(|b| b.read(src_offset, size)) else {
            return;
        };
        if let Some(dest) = buffers.get(&dst.as_raw()) {
            dest.write(dst_offset, &data);
        }
    }

    /// The underlying `vk::Buffer` for `handle`, if it exists.
    #[must_use]
    pub fn vk_buffer(&self, handle: BufferHandle) -> Option<vk::Buffer> {
        self.buffers
            .lock()
            .expect("buffers")
            .get(&handle.as_raw())
            .map(VulkanBuffer::handle)
    }

    /// Acquire a single mutable lock over all registered buffers so draw setup
    /// can resolve and range-mark every bound buffer without repeated locking.
    #[must_use]
    pub(crate) fn lock_guard(&self, retired: u64) -> BufferRegistryGuard<'_> {
        BufferRegistryGuard {
            guard: self.buffers.lock().expect("buffers"),
            retired,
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
        let res = buffers.get_mut(&handle.as_raw()).map(|buf| {
            buf.mark_used_whole(sub_id);
            (buf.handle(), buf.size())
        });
        drop(buffers);
        res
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
            if let Some(buf) = buffers.get_mut(&handle.as_raw()) {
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
        let removed = self
            .buffers
            .lock()
            .expect("buffers")
            .remove(&handle.as_raw());
        if let Some(mut buffer) = removed {
            let weight = buffer.size as u64;
            device.defer_drop(
                DeferredResource::Buffer(buffer.buffer, buffer.allocation.take()),
                weight,
            );
        }
    }

    /// Free all remaining buffers (called when the renderer is dropped).
    pub fn clear(&self, device: &VulkanDevice) {
        let _ = device.flush_and_wait();
        let mut buffers = self.buffers.lock().expect("buffers");
        for (_, mut buffer) in buffers.drain() {
            if let Some(allocation) = buffer.allocation.take() {
                device.destroy_buffer_alloc(buffer.buffer, allocation);
            }
        }
    }
}

/// Locked handle onto [`BufferRegistry`] allowing single-lock resolution and
/// range-marking of every buffer bound by a draw or compute dispatch.
pub(crate) struct BufferRegistryGuard<'a> {
    guard: MutexGuard<'a, HashMap<u64, VulkanBuffer>>,
    retired: u64,
}

impl BufferRegistryGuard<'_> {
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
        let buf = self.guard.get_mut(&handle.as_raw())?;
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
            if let Some(buf) = self.guard.get_mut(&handle.as_raw()) {
                buf.mark_used_whole(sub_id);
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
            let mut guard = registry.lock_guard(0);
            let first = guard.vk_buffer_marked_range(handle, 5, 0, 256).is_some();
            let second = guard.vk_buffer_marked_range(handle, 5, 256, 256).is_some();
            drop(guard);
            assert!(first);
            assert!(second);
        }

        {
            let (len_after_merge, overlap_in_use, disjoint_in_use, retired_in_use, final_ranges) = {
                let mut buffers = registry.buffers.lock().expect("buffers");
                let buf = buffers.get_mut(&handle.as_raw()).expect("buffer");
                // Adjacent [0,256) and [256,512) in sub 5 coalesce into one [0,512) range.
                let len_after_merge = buf.used_ranges.len();
                let overlap_in_use = buf.is_range_in_use(4, 128, 64);
                let disjoint_in_use = buf.is_range_in_use(4, 512, 256);
                let retired_in_use = buf.is_range_in_use(5, 0, 256);
                let final_ranges = buf.used_ranges.clone();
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
            assert_eq!(final_ranges, Vec::<(u64, usize, usize)>::new());
        }

        registry.clear(&device);
    }
}
