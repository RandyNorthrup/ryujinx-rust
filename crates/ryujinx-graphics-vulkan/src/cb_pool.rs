//! Batched command buffer pool, active render-pass tracking, per-slot recycled
//! descriptor pools, sync-point tracking, and fence-tracked deferred resource
//! retirement.
//!
//! Port of C# `Ryujinx.Graphics.Vulkan.CommandBufferPool` +
//! `CommandBufferScoped` + `DescriptorSetManager` + `SyncManager`: instead of
//! allocating a `VkCommandPool` + `VkDescriptorPool` and calling
//! `vkWaitForFences` on every draw, commands accumulate in a rented primary
//! command buffer and submit asynchronously with a per-slot `VkFence`. When a
//! slot's fence signals, its command buffer and descriptor pools reset in place
//! and any deferred resources attached to that slot are destroyed safely.

use std::collections::{HashMap, VecDeque};

use ash::vk;
use gpu_allocator::vulkan::Allocation;

use crate::device::{VulkanDevice, VulkanError};
use crate::render_pass::RenderPassKey;

/// Maximum number of concurrent command buffer slots in the pool (matches C#
/// `CommandBufferPool.MaxCommandBuffers`).
pub const MAX_COMMAND_BUFFERS: usize = 16;

/// Auto-flush threshold for commands recorded into one command buffer so GPU
/// work streams smoothly without stalling or accumulating unbounded work.
pub const MAX_COMMANDS_PER_CB: u32 = 256;

/// Auto-flush threshold for memory weight of deferred-drop resources referenced
/// by the active command buffer (256 MiB, matches C# `PipelineFull.MinByteWeightForFlush`).
pub const MIN_BYTE_WEIGHT_FOR_FLUSH: u64 = 256 * 1024 * 1024;

/// Descriptor sets per chunked per-slot `VkDescriptorPool`.
const POOL_MAX_SETS: u32 = 1024;

/// Resources that must stay alive until the command buffer referencing them has
/// finished executing on the GPU (when its slot's fence signals).
pub enum DeferredResource {
    /// A host/device buffer + its `gpu_allocator` allocation.
    Buffer(vk::Buffer, Option<Allocation>),
    /// An image + its `gpu_allocator` allocation.
    Image(vk::Image, Option<Allocation>),
    /// A `VkImageView` no longer owned by a live texture.
    ImageView(vk::ImageView),
    /// A `VkFramebuffer` invalidated when an attachment texture is destroyed.
    Framebuffer(vk::Framebuffer),
    /// A `VkBufferView` replaced or retired.
    BufferView(vk::BufferView),
    /// A `VkSampler` retired.
    Sampler(vk::Sampler),
    /// A `VkShaderModule` retired when a program drops.
    ShaderModule(vk::ShaderModule),
    /// A `VkPipeline` retired from cache.
    Pipeline(vk::Pipeline),
    /// A `VkPipelineLayout` retired from cache.
    PipelineLayout(vk::PipelineLayout),
    /// A `VkDescriptorSetLayout` retired from cache.
    DescriptorSetLayout(vk::DescriptorSetLayout),
    /// A `VkRenderPass` retired from cache.
    RenderPass(vk::RenderPass),
}

impl DeferredResource {
    /// Destroy the wrapped Vulkan object now that no GPU work references it.
    pub(crate) fn destroy(self, device: &VulkanDevice) {
        let dev = device.device();
        match self {
            Self::Buffer(buf, Some(alloc)) => device.destroy_buffer_alloc(buf, alloc),
            Self::Buffer(buf, None) => {
                // SAFETY: command buffer fence signaled; buffer not in use.
                unsafe { dev.destroy_buffer(buf, None) };
            }
            Self::Image(img, Some(alloc)) => device.destroy_image_alloc(img, alloc),
            Self::Image(img, None) => {
                // SAFETY: command buffer fence signaled; image not in use.
                unsafe { dev.destroy_image(img, None) };
            }
            Self::ImageView(view) => {
                // SAFETY: command buffer fence signaled; view not in use.
                unsafe { dev.destroy_image_view(view, None) };
            }
            Self::Framebuffer(fb) => {
                // SAFETY: command buffer fence signaled; framebuffer not in use.
                unsafe { dev.destroy_framebuffer(fb, None) };
            }
            Self::BufferView(view) => {
                // SAFETY: command buffer fence signaled; buffer view not in use.
                unsafe { dev.destroy_buffer_view(view, None) };
            }
            Self::Sampler(sampler) => {
                // SAFETY: command buffer fence signaled; sampler not in use.
                unsafe { dev.destroy_sampler(sampler, None) };
            }
            Self::ShaderModule(module) => {
                // SAFETY: command buffer fence signaled; shader module not in use.
                unsafe { dev.destroy_shader_module(module, None) };
            }
            Self::Pipeline(pipe) => {
                // SAFETY: command buffer fence signaled; pipeline not in use.
                unsafe { dev.destroy_pipeline(pipe, None) };
            }
            Self::PipelineLayout(layout) => {
                // SAFETY: command buffer fence signaled; pipeline layout not in use.
                unsafe { dev.destroy_pipeline_layout(layout, None) };
            }
            Self::DescriptorSetLayout(layout) => {
                // SAFETY: command buffer fence signaled; descriptor set layout not in use.
                unsafe { dev.destroy_descriptor_set_layout(layout, None) };
            }
            Self::RenderPass(rp) => {
                // SAFETY: command buffer fence signaled; render pass not in use.
                unsafe { dev.destroy_render_pass(rp, None) };
            }
        }
    }
}

/// Metadata for a currently open `vkCmdBeginRenderPass` inside the active
/// command buffer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ActiveRenderPass {
    /// The bound render pass handle.
    pub render_pass: vk::RenderPass,
    /// The render pass key (for pipeline compatibility checks).
    pub rp_key: RenderPassKey,
    /// The bound framebuffer handle.
    pub framebuffer: vk::Framebuffer,
    /// Render area extent.
    pub extent: vk::Extent2D,
}

/// One reusable slot in [`CommandRecorder`].
struct ReservedSlot {
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    in_use: bool,
    in_flight: bool,
    submission_id: u64,
    cmd_count: u32,
    descriptor_pools: Vec<vk::DescriptorPool>,
    active_pool: usize,
    uab_descriptor_pools: Vec<vk::DescriptorPool>,
    active_uab_pool: usize,
    /// Per-command-buffer cache of already-populated Set 4+ bindless array
    /// descriptor sets keyed by `(layout, array_id, array_version)`.
    cached_extra_sets: HashMap<(vk::DescriptorSetLayout, u64, u64), vk::DescriptorSet>,
    deferred: Vec<DeferredResource>,
    deferred_byte_weight: u64,
}

/// Stateful batched command recorder owned by [`VulkanDevice`].
///
/// Manages the 16-slot command buffer ring, the currently recording command
/// buffer and open render pass, per-slot recycled descriptor pools, deferred
/// resource drops, and guest sync-point fence tracking.
pub struct CommandRecorder {
    pool: vk::CommandPool,
    slots: Vec<ReservedSlot>,
    /// FIFO queue of slot indices currently in flight on the GPU queue.
    queued: VecDeque<usize>,
    /// Currently recording slot index (`None` when idle between submissions).
    active_slot: Option<usize>,
    /// Currently open render pass inside `active_slot`, if any.
    active_render_pass: Option<ActiveRenderPass>,
    /// Currently bound graphics/compute pipeline inside `active_slot` (reset on flush).
    bound_graphics_pipeline: Option<vk::Pipeline>,
    /// Currently bound compute pipeline inside `active_slot` (reset on flush).
    bound_compute_pipeline: Option<vk::Pipeline>,
    /// Monotonic counter assigned to each command buffer submission (starts at 1).
    current_submission_id: u64,
    /// Highest submission id whose fence has been confirmed signaled and retired.
    retired_submission_id: u64,
    /// Monotonic counter incremented every time the active command buffer flushes,
    /// so pipelines know to rebind dynamic state / vertex buffers / descriptor sets.
    cb_generation: u64,
    /// Guest sync id -> submission id mapping (`create_sync` / `wait_sync`).
    syncs: HashMap<u64, u64>,
    /// Whether `destroy` has already run.
    destroyed: bool,
}

impl CommandRecorder {
    /// Allocate the command pool, [`MAX_COMMAND_BUFFERS`] primary command
    /// buffers, and their signaling fences.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if pool, buffer, or fence creation fails.
    pub fn new(device: &ash::Device, queue_family_index: u32) -> Result<Self, VulkanError> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family_index)
            .flags(
                vk::CommandPoolCreateFlags::TRANSIENT
                    | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
            );
        // SAFETY: valid create info; pool destroyed in `destroy`.
        let pool = unsafe { device.create_command_pool(&pool_info, None) }?;

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(u32::try_from(MAX_COMMAND_BUFFERS).unwrap_or(16));
        // SAFETY: pool was created above on this device.
        let cmds = match unsafe { device.allocate_command_buffers(&alloc_info) } {
            Ok(cmds) => cmds,
            Err(e) => {
                // SAFETY: pool has no active command buffers.
                unsafe { device.destroy_command_pool(pool, None) };
                return Err(e.into());
            }
        };

        let mut slots: Vec<ReservedSlot> = Vec::with_capacity(MAX_COMMAND_BUFFERS);
        for cmd in cmds {
            let fence_info = vk::FenceCreateInfo::default();
            // SAFETY: valid create info; fence destroyed in `destroy`.
            let fence = match unsafe { device.create_fence(&fence_info, None) } {
                Ok(f) => f,
                Err(e) => {
                    for s in &slots {
                        // SAFETY: newly created unused fence.
                        unsafe { device.destroy_fence(s.fence, None) };
                    }
                    // SAFETY: no command buffers are in flight.
                    unsafe { device.destroy_command_pool(pool, None) };
                    return Err(e.into());
                }
            };
            slots.push(ReservedSlot {
                cmd,
                fence,
                in_use: false,
                in_flight: false,
                submission_id: 0,
                cmd_count: 0,
                descriptor_pools: Vec::new(),
                active_pool: 0,
                uab_descriptor_pools: Vec::new(),
                active_uab_pool: 0,
                cached_extra_sets: HashMap::new(),
                deferred: Vec::new(),
                deferred_byte_weight: 0,
            });
        }

        Ok(Self {
            pool,
            slots,
            queued: VecDeque::with_capacity(MAX_COMMAND_BUFFERS),
            active_slot: None,
            active_render_pass: None,
            bound_graphics_pipeline: None,
            bound_compute_pipeline: None,
            current_submission_id: 1,
            retired_submission_id: 0,
            cb_generation: 1,
            syncs: HashMap::new(),
            destroyed: false,
        })
    }

    /// Monotonic command-buffer generation counter (bumped on every flush).
    #[must_use]
    pub const fn cb_generation(&self) -> u64 {
        self.cb_generation
    }

    /// The submission id that the current (or next) recording command buffer
    /// belongs to.
    #[must_use]
    pub const fn current_submission_id(&self) -> u64 {
        self.current_submission_id
    }

    /// Highest submission id whose GPU execution is guaranteed complete.
    #[must_use]
    pub const fn retired_submission_id(&self) -> u64 {
        self.retired_submission_id
    }

    /// Whether any commands are currently recorded or in flight on the GPU.
    #[must_use]
    pub fn has_pending_work(&self) -> bool {
        self.active_slot.is_some() || !self.queued.is_empty()
    }

    /// Currently active render pass metadata, if inside a render pass.
    #[must_use]
    pub const fn active_render_pass(&self) -> Option<ActiveRenderPass> {
        self.active_render_pass
    }

    /// Currently bound graphics pipeline handle inside the active command buffer.
    #[must_use]
    pub const fn bound_graphics_pipeline(&self) -> Option<vk::Pipeline> {
        self.bound_graphics_pipeline
    }

    /// Update the tracked bound graphics pipeline handle.
    pub const fn set_bound_graphics_pipeline(&mut self, pipeline: vk::Pipeline) {
        self.bound_graphics_pipeline = Some(pipeline);
    }

    /// Currently bound compute pipeline handle inside the active command buffer.
    #[must_use]
    pub const fn bound_compute_pipeline(&self) -> Option<vk::Pipeline> {
        self.bound_compute_pipeline
    }

    /// Update the tracked bound compute pipeline handle.
    pub const fn set_bound_compute_pipeline(&mut self, pipeline: vk::Pipeline) {
        self.bound_compute_pipeline = Some(pipeline);
    }

    /// Reclaim any submitted command buffers whose fences have already signaled;
    /// if `wait_one` is true, blocks on the oldest in-flight fence.
    fn reclaim(&mut self, device: &VulkanDevice, mut wait_one: bool) -> Result<(), VulkanError> {
        let dev = device.device();
        while let Some(&idx) = self.queued.front() {
            let slot = &self.slots[idx];
            if !slot.in_flight {
                self.queued.pop_front();
                continue;
            }
            let signaled = if wait_one {
                // SAFETY: fence belongs to this device and was submitted.
                unsafe { dev.wait_for_fences(&[slot.fence], true, u64::MAX) }?;
                wait_one = false;
                true
            } else {
                // SAFETY: fence belongs to this device.
                unsafe { dev.get_fence_status(slot.fence) }?
            };
            if !signaled {
                break;
            }
            self.queued.pop_front();
            self.reset_slot(device, idx)?;
        }
        Ok(())
    }

    /// Reset a retired slot's fence, descriptor pools, and deferred drops.
    fn reset_slot(&mut self, device: &VulkanDevice, idx: usize) -> Result<(), VulkanError> {
        let dev = device.device();
        let slot = &mut self.slots[idx];
        slot.in_flight = false;
        let finished_sub = slot.submission_id;
        if finished_sub > self.retired_submission_id {
            self.retired_submission_id = finished_sub;
        }
        // SAFETY: fence is signaled and not referenced by any submit.
        unsafe { dev.reset_fences(&[slot.fence]) }?;
        for &dp in &slot.descriptor_pools {
            // SAFETY: all command buffers referencing sets from `dp` have completed.
            unsafe { dev.reset_descriptor_pool(dp, vk::DescriptorPoolResetFlags::empty()) }?;
        }
        slot.active_pool = 0;
        for &dp in &slot.uab_descriptor_pools {
            // SAFETY: all command buffers referencing sets from `dp` have completed.
            unsafe { dev.reset_descriptor_pool(dp, vk::DescriptorPoolResetFlags::empty()) }?;
        }
        slot.active_uab_pool = 0;
        slot.cached_extra_sets.clear();
        slot.cmd_count = 0;
        slot.deferred_byte_weight = 0;
        let deferred = std::mem::take(&mut slot.deferred);
        for res in deferred {
            res.destroy(device);
        }
        Ok(())
    }

    /// Ensure there is an active recording command buffer and return
    /// `(slot_index, command_buffer)`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if renting/resetting/beginning fails.
    pub fn ensure_recording(
        &mut self,
        device: &VulkanDevice,
    ) -> Result<(usize, vk::CommandBuffer), VulkanError> {
        if let Some(idx) = self.active_slot {
            return Ok((idx, self.slots[idx].cmd));
        }

        let need_wait = self.queued.len() >= self.slots.len();
        self.reclaim(device, need_wait)?;

        let idx = self
            .slots
            .iter()
            .position(|s| !s.in_use && !s.in_flight)
            .ok_or(VulkanError::Vk(vk::Result::ERROR_OUT_OF_POOL_MEMORY))?;

        let dev = device.device();
        let cmd = self.slots[idx].cmd;
        // SAFETY: slot is idle; pool was created with RESET_COMMAND_BUFFER.
        unsafe { dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()) }?;
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: freshly reset primary command buffer.
        unsafe { dev.begin_command_buffer(cmd, &begin_info) }?;

        self.slots[idx].in_use = true;
        self.slots[idx].submission_id = self.current_submission_id;
        self.slots[idx].cmd_count = 0;
        self.active_slot = Some(idx);
        self.active_render_pass = None;
        self.bound_graphics_pipeline = None;
        self.bound_compute_pipeline = None;
        Ok((idx, cmd))
    }

    /// End the currently open render pass (if any) without flushing the command
    /// buffer.
    pub fn end_render_pass(&mut self, device: &VulkanDevice) {
        if self.active_render_pass.take().is_some() {
            if let Some(idx) = self.active_slot {
                let cmd = self.slots[idx].cmd;
                // SAFETY: `cmd` has an active render pass started by `begin_render_pass`.
                unsafe { device.device().cmd_end_render_pass(cmd) };
            }
        }
    }

    /// Begin a render pass matching `target` if not already active; if a
    /// different render pass or framebuffer is currently open, ends it first.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if renting a command buffer fails.
    pub fn begin_render_pass(
        &mut self,
        device: &VulkanDevice,
        target: ActiveRenderPass,
    ) -> Result<(usize, vk::CommandBuffer), VulkanError> {
        if self.active_render_pass == Some(target) {
            if let Some(idx) = self.active_slot {
                return Ok((idx, self.slots[idx].cmd));
            }
        }
        self.end_render_pass(device);
        let (idx, cmd) = self.ensure_recording(device)?;
        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(target.render_pass)
            .framebuffer(target.framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: target.extent,
            });
        // SAFETY: `cmd` is recording outside a render pass; render pass and
        // framebuffer are cached and live for this submission.
        unsafe {
            device
                .device()
                .cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
        }
        self.active_render_pass = Some(target);
        Ok((idx, cmd))
    }

    /// Record one logical command/draw against the active slot and flush
    /// asynchronously if the command count threshold is reached.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if an auto-flush fails.
    pub fn note_command(&mut self, device: &VulkanDevice) -> Result<(), VulkanError> {
        let should_flush = if let Some(idx) = self.active_slot {
            self.slots[idx].cmd_count += 1;
            self.slots[idx].cmd_count >= MAX_COMMANDS_PER_CB
        } else {
            false
        };
        if should_flush {
            self.flush(device)?;
        }
        Ok(())
    }

    /// Look up a cached Set 4+ descriptor set already allocated and updated in
    /// the currently recording command buffer slot.
    #[must_use]
    pub fn get_cached_extra_set(
        &self,
        key: (vk::DescriptorSetLayout, u64, u64),
    ) -> Option<vk::DescriptorSet> {
        let idx = self.active_slot?;
        self.slots[idx].cached_extra_sets.get(&key).copied()
    }

    /// Record a populated Set 4+ descriptor set in the active slot's cache.
    pub fn insert_cached_extra_set(
        &mut self,
        key: (vk::DescriptorSetLayout, u64, u64),
        set: vk::DescriptorSet,
    ) {
        if let Some(idx) = self.active_slot {
            self.slots[idx].cached_extra_sets.insert(key, set);
        }
    }

    /// Allocate a descriptor set matching `layout` from the active slot's
    /// recycled per-slot descriptor pool chain. `min_descriptors` and
    /// `required_counts` guarantee any newly allocated pool can fit a large
    /// descriptor array (e.g. Set 4+) without over-allocating unrelated
    /// descriptor types.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if pool creation or allocation fails.
    pub fn allocate_descriptor_set(
        &mut self,
        device: &VulkanDevice,
        layout: vk::DescriptorSetLayout,
        min_descriptors: u32,
        update_after_bind: bool,
        required_counts: &[(vk::DescriptorType, u32)],
    ) -> Result<vk::DescriptorSet, VulkanError> {
        let (slot_idx, _) = self.ensure_recording(device)?;
        let dev = device.device();
        let slot = &mut self.slots[slot_idx];
        let (pools, active_pool) = if update_after_bind {
            (&mut slot.uab_descriptor_pools, &mut slot.active_uab_pool)
        } else {
            (&mut slot.descriptor_pools, &mut slot.active_pool)
        };
        let layouts = [layout];
        let mut created_fresh = false;

        loop {
            if *active_pool >= pools.len() {
                let dp = create_descriptor_pool(
                    dev,
                    min_descriptors,
                    update_after_bind,
                    required_counts,
                )?;
                pools.push(dp);
                created_fresh = true;
            }
            let dp = pools[*active_pool];
            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(dp)
                .set_layouts(&layouts);
            // SAFETY: `dp` belongs to this device and `layout` is live.
            match unsafe { dev.allocate_descriptor_sets(&alloc_info) } {
                Ok(sets) => return Ok(sets[0]),
                Err(
                    vk::Result::ERROR_OUT_OF_POOL_MEMORY
                    | vk::Result::ERROR_FRAGMENTED_POOL
                    | vk::Result::ERROR_FRAGMENTATION,
                ) if !created_fresh => {
                    *active_pool += 1;
                }
                Err(e) => return Err(e.into()),
            }
        }
    }

    /// Defer destruction of `resource` until the current (or latest in-flight)
    /// command buffer completes on the GPU. Destroys immediately if the GPU is
    /// completely idle.
    pub fn defer_drop(
        &mut self,
        device: &VulkanDevice,
        resource: DeferredResource,
        byte_weight: u64,
    ) {
        device.unregister_deferred_handle(&resource);
        if self.destroyed {
            resource.destroy(device);
            return;
        }
        if let Some(idx) = self.active_slot {
            self.slots[idx].deferred.push(resource);
            self.slots[idx].deferred_byte_weight = self.slots[idx]
                .deferred_byte_weight
                .saturating_add(byte_weight);
            if self.slots[idx].deferred_byte_weight >= MIN_BYTE_WEIGHT_FOR_FLUSH {
                let _ = self.flush(device);
            }
        } else if let Some(&idx) = self.queued.back() {
            self.slots[idx].deferred.push(resource);
        } else {
            resource.destroy(device);
        }
    }

    /// Submit the currently recording command buffer asynchronously (no CPU
    /// stall) and return its submission id, or `None` if nothing was recorded.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if ending or submitting fails.
    pub fn flush(&mut self, device: &VulkanDevice) -> Result<Option<u64>, VulkanError> {
        let Some(idx) = self.active_slot else {
            self.reclaim(device, false)?;
            return Ok(None);
        };
        self.end_render_pass(device);

        let dev = device.device();
        let cmd = self.slots[idx].cmd;
        let fence = self.slots[idx].fence;
        let sub_id = self.slots[idx].submission_id;

        // SAFETY: `cmd` is recording and outside any render pass.
        unsafe { dev.end_command_buffer(cmd) }?;

        let cmds = [cmd];
        let submit_info = vk::SubmitInfo::default().command_buffers(&cmds);
        // SAFETY: `cmd` is executable and `fence` is unsignaled.
        unsafe { dev.queue_submit(device.queue(), &[submit_info], fence) }?;

        self.slots[idx].in_use = false;
        self.slots[idx].in_flight = true;
        self.active_slot = None;
        self.bound_graphics_pipeline = None;
        self.bound_compute_pipeline = None;
        self.queued.push_back(idx);
        self.current_submission_id += 1;
        self.cb_generation += 1;

        self.reclaim(device, false)?;
        Ok(Some(sub_id))
    }

    /// Flush any active command buffer and wait until every submitted command
    /// buffer has finished on the GPU, reclaiming all deferred drops.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if submitting or waiting fails.
    pub fn flush_and_wait(&mut self, device: &VulkanDevice) -> Result<(), VulkanError> {
        let _ = self.flush(device)?;
        while !self.queued.is_empty() {
            self.reclaim(device, true)?;
        }
        Ok(())
    }

    /// Record a guest sync point (`Renderer::create_sync`). When `strict` is
    /// true, flushes the active command buffer asynchronously immediately.
    pub fn create_sync(&mut self, device: &VulkanDevice, id: u64, strict: bool) {
        let sub_id = if strict {
            let _ = self.flush(device);
            self.current_submission_id.saturating_sub(1)
        } else if self.active_slot.is_some() {
            self.current_submission_id
        } else {
            self.current_submission_id.saturating_sub(1)
        };
        self.syncs.insert(id, sub_id);
    }

    /// Wait until all commands prior to guest sync `id` have completed on the GPU
    /// (`Renderer::wait_sync`).
    pub fn wait_sync(&mut self, device: &VulkanDevice, id: u64) {
        let Some(target_sub) = self.syncs.remove(&id) else {
            return;
        };
        if target_sub <= self.retired_submission_id {
            return;
        }
        if self.active_slot.is_some() && target_sub >= self.current_submission_id {
            let _ = self.flush(device);
        }
        while target_sub > self.retired_submission_id && !self.queued.is_empty() {
            if self.reclaim(device, true).is_err() {
                break;
            }
        }
    }

    /// Latest guest sync id that is guaranteed completed (or 0).
    #[must_use]
    pub const fn current_sync(&self) -> u64 {
        self.retired_submission_id
    }

    /// Drain all GPU work and destroy all command pool, fence, descriptor pool,
    /// and deferred resources. Must run before `vkDestroyDevice`.
    pub fn destroy(&mut self, device: &VulkanDevice) {
        if self.destroyed {
            return;
        }
        let _ = self.flush_and_wait(device);
        self.destroyed = true;
        let dev = device.device();
        for slot in &mut self.slots {
            let deferred = std::mem::take(&mut slot.deferred);
            for res in deferred {
                res.destroy(device);
            }
            for dp in slot.descriptor_pools.drain(..) {
                // SAFETY: all GPU work completed via `flush_and_wait`.
                unsafe { dev.destroy_descriptor_pool(dp, None) };
            }
            for dp in slot.uab_descriptor_pools.drain(..) {
                // SAFETY: all GPU work completed via `flush_and_wait`.
                unsafe { dev.destroy_descriptor_pool(dp, None) };
            }
            // SAFETY: fence not in use.
            unsafe { dev.destroy_fence(slot.fence, None) };
        }
        self.slots.clear();
        // SAFETY: all command buffers idle; pool destroyed once.
        unsafe { dev.destroy_command_pool(self.pool, None) };
    }
}

/// Create a generous chunk `VkDescriptorPool` capable of serving many draws per
/// command buffer without per-draw pool churn, scaled up if `min_descriptors`
/// exceeds the default per-type capacity (for large Set 4+ texture/image arrays).
fn create_descriptor_pool(
    device: &ash::Device,
    min_descriptors: u32,
    update_after_bind: bool,
    required_counts: &[(vk::DescriptorType, u32)],
) -> Result<vk::DescriptorPool, VulkanError> {
    if update_after_bind {
        if !required_counts.is_empty() && min_descriptors > 1024 {
            let max_sets = if min_descriptors >= 16384 { 2 } else { 4 };
            let mult = if min_descriptors >= 16384 { 1 } else { 2 };
            let pool_sizes: Vec<vk::DescriptorPoolSize> = required_counts
                .iter()
                .map(|&(ty, count)| vk::DescriptorPoolSize {
                    ty,
                    descriptor_count: count.saturating_mul(mult).max(count),
                })
                .collect();
            let info = vk::DescriptorPoolCreateInfo::default()
                .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                .max_sets(max_sets)
                .pool_sizes(&pool_sizes);
            // SAFETY: valid create info; pool destroyed in `CommandRecorder::destroy`.
            return Ok(unsafe { device.create_descriptor_pool(&info, None) }?);
        }
        let floor = min_descriptors.saturating_mul(2).max(1024);
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: floor,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: floor,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                descriptor_count: floor,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                descriptor_count: floor,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: floor,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: floor,
            },
        ];
        let info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            .max_sets(32)
            .pool_sizes(&pool_sizes);
        // SAFETY: valid create info; pool destroyed in `CommandRecorder::destroy`.
        return Ok(unsafe { device.create_descriptor_pool(&info, None) }?);
    }
    let floor = min_descriptors.saturating_mul(2).max(1);
    let pool_sizes = [
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::UNIFORM_BUFFER,
            descriptor_count: (POOL_MAX_SETS * 8).max(floor),
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: (POOL_MAX_SETS * 4).max(floor),
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: (POOL_MAX_SETS * 8).max(floor),
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_IMAGE,
            descriptor_count: (POOL_MAX_SETS * 2).max(floor),
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
            descriptor_count: (POOL_MAX_SETS * 2).max(floor),
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_TEXEL_BUFFER,
            descriptor_count: (POOL_MAX_SETS * 2).max(floor),
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::SAMPLER,
            descriptor_count: (POOL_MAX_SETS * 2).max(floor),
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::SAMPLED_IMAGE,
            descriptor_count: (POOL_MAX_SETS * 4).max(floor),
        },
    ];
    let info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(POOL_MAX_SETS)
        .pool_sizes(&pool_sizes);
    // SAFETY: valid create info; pool destroyed in `CommandRecorder::destroy`.
    Ok(unsafe { device.create_descriptor_pool(&info, None) }?)
}
