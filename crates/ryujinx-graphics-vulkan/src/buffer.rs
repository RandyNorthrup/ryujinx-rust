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
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::Allocation;
use ryujinx_graphics_gal::BufferHandle;

use crate::VulkanError;
use crate::cb_pool::DeferredResource;
use crate::device::VulkanDevice;

/// A host-visible, persistently-mapped Vulkan buffer with submission tracking.
pub struct VulkanBuffer {
    buffer: vk::Buffer,
    allocation: Option<Allocation>,
    size: usize,
    /// Highest command-buffer submission id that referenced this buffer.
    last_used_submission: AtomicU64,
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
            last_used_submission: AtomicU64::new(0),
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

    /// Record that submission `sub_id` referenced this buffer on the GPU.
    fn mark_used(&self, sub_id: u64) {
        self.last_used_submission
            .fetch_max(sub_id, Ordering::AcqRel);
    }

    /// Highest submission id that referenced this buffer.
    fn last_used(&self) -> u64 {
        self.last_used_submission.load(Ordering::Acquire)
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
    /// an `Arc` cycle.
    device: Mutex<Option<Weak<VulkanDevice>>>,
}

impl Default for BufferRegistry {
    fn default() -> Self {
        Self {
            buffers: Mutex::new(HashMap::new()),
            next_id: Mutex::new(1),
            device: Mutex::new(None),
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
        *self.device.lock().expect("buffer device lock") = Some(Arc::downgrade(device));
    }

    fn attached_device(&self) -> Option<Arc<VulkanDevice>> {
        self.device
            .lock()
            .expect("buffer device lock")
            .as_ref()
            .and_then(Weak::upgrade)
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
    /// If the buffer is currently referenced by an unretired GPU submission,
    /// records an ordered GPU update onto the active command buffer (no stall)
    /// so earlier commands in the batch still see the old contents.
    pub fn set_data(&self, handle: BufferHandle, offset: usize, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let dev = self.attached_device();
        let retired = dev
            .as_ref()
            .map_or(u64::MAX, |d| d.recorder().retired_submission_id());
        let in_use_info = {
            let buffers = self.buffers.lock().expect("buffers");
            let Some(buffer) = buffers.get(&handle.as_raw()) else {
                return;
            };
            let end = offset.saturating_add(data.len()).min(buffer.size);
            if offset >= end {
                return;
            }
            let len = end - offset;
            let last_used = buffer.last_used();
            let res = if last_used > retired {
                Some((buffer.handle(), len))
            } else {
                buffer.write(offset, &data[..len]);
                None
            };
            drop(buffers);
            res
        };

        if let (Some((vk_buf, len)), Some(device)) = (in_use_info, dev) {
            let slice = &data[..len];
            let sub_id = Self::record_gpu_buffer_update(&device, vk_buf, offset as u64, slice);
            if let Some(sub_id) = sub_id {
                let buffers = self.buffers.lock().expect("buffers");
                if let Some(buffer) = buffers.get(&handle.as_raw()) {
                    buffer.mark_used(sub_id);
                }
            }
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
                    vk::PipelineStageFlags::ALL_COMMANDS,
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
                    vk::PipelineStageFlags::ALL_COMMANDS,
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

        let (staging, staging_alloc) = device
            .create_host_buffer(
                len,
                vk::BufferUsageFlags::TRANSFER_SRC,
                MemoryLocation::CpuToGpu,
            )
            .ok()?;
        let ptr = staging_alloc.mapped_ptr()?;
        // SAFETY: staging allocation covers `len` bytes; not aliased.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.as_ptr().cast::<u8>(), len);
        }
        let region = vk::BufferCopy::default()
            .src_offset(0)
            .dst_offset(offset)
            .size(len as u64);
        let mut rec = device.recorder();
        rec.end_render_pass(device);
        let (_, cmd) = rec.ensure_recording(device).ok()?;
        let sub_id = rec.current_submission_id();
        // SAFETY: `cmd` is recording outside a render pass; `staging` is deferred below.
        unsafe {
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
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
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[post_barrier],
                &[],
            );
        }
        rec.defer_drop(
            device,
            DeferredResource::Buffer(staging, Some(staging_alloc)),
            len as u64,
        );
        let _ = rec.note_command(device);
        drop(rec);
        Some(sub_id)
    }

    /// Read `size` bytes at `offset` from the buffer `handle` refers to.
    /// Flushes pending GPU work first if a device is attached and commands are
    /// in flight, so GPU writes (compute / TF / copies) are visible to CPU reads.
    #[must_use]
    pub fn get_data(&self, handle: BufferHandle, offset: usize, size: usize) -> Vec<u8> {
        if let Some(device) = self.attached_device() {
            let needs_flush = device.recorder().has_pending_work();
            if needs_flush {
                let _ = device.flush_and_wait();
            }
        }
        self.buffers
            .lock()
            .expect("buffers")
            .get(&handle.as_raw())
            .map_or_else(Vec::new, |buffer| buffer.read(offset, size))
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
                let fill_size = end.saturating_sub(offset) & !3usize;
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
                        if let Some(b) = self.buffers.lock().expect("buffers").get(&handle.as_raw())
                        {
                            b.mark_used(sub_id);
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
                            let buffers = self.buffers.lock().expect("buffers");
                            if let Some(s) = buffers.get(&src.as_raw()) {
                                s.mark_used(sub_id);
                            }
                            if let Some(d) = buffers.get(&dst.as_raw()) {
                                d.mark_used(sub_id);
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

    /// Look up `(vk::Buffer, size_bytes)` for `handle` and mark it as used by
    /// submission `sub_id` so subsequent `set_data` calls preserve GPU ordering.
    #[must_use]
    pub(crate) fn vk_buffer_marked(
        &self,
        handle: BufferHandle,
        sub_id: u64,
    ) -> Option<(vk::Buffer, usize)> {
        let buffers = self.buffers.lock().expect("buffers");
        let res = buffers.get(&handle.as_raw()).map(|buf| {
            buf.mark_used(sub_id);
            (buf.handle(), buf.size())
        });
        drop(buffers);
        res
    }

    /// Mark a batch of buffer handles as referenced by `sub_id` (e.g. texel
    /// buffer backing stores or draws that flushed onto a new submission id).
    pub(crate) fn mark_handles_used(&self, handles: &[BufferHandle], sub_id: u64) {
        if handles.is_empty() {
            return;
        }
        let buffers = self.buffers.lock().expect("buffers");
        for handle in handles {
            if *handle != BufferHandle::NULL {
                if let Some(buf) = buffers.get(&handle.as_raw()) {
                    buf.mark_used(sub_id);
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
}
