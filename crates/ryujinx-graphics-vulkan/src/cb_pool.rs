// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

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
use std::hash::{BuildHasherDefault, Hasher};

/// Fast non-cryptographic hasher for pre-hashed descriptor-set cache keys
/// `(vk::DescriptorSetLayout, u64, u64)` and raw Vulkan `u64` handles.
#[derive(Default)]
struct FastDescKeyHasher(u64);

impl Hasher for FastDescKeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0 ^ i).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 ^= self.0 >> 32;
    }
}

type DescSetKey = (vk::DescriptorSetLayout, u64, u64);
type DescSetMap = HashMap<DescSetKey, vk::DescriptorSet, BuildHasherDefault<FastDescKeyHasher>>;
type FastU64KeyMap = HashMap<u64, Vec<DescSetKey>, BuildHasherDefault<FastDescKeyHasher>>;

/// Maximum descriptor sets allocated from the cross-frame persistent Set 1/2/3
/// pool chain before retiring pools cleanly behind the active submission.
const PERSISTENT_MAX_SETS: usize = 32_768;

use ash::vk::{self, Handle as _};
use gpu_allocator::vulkan::Allocation;

use crate::device::{VulkanDevice, VulkanError};
use crate::render_pass::{MAX_COLOR_ATTACHMENTS, RenderPassKey};

/// Maximum number of concurrent command buffer slots in the pool (matches C#
/// `CommandBufferPool.MaxCommandBuffers`).
pub const MAX_COMMAND_BUFFERS: usize = 16;

/// Auto-flush threshold for commands recorded into one command buffer when no
/// render pass is open (avoids excessive WDDM submissions and mid-render-pass
/// state invalidations on heavy 3D frames).
pub const MAX_COMMANDS_PER_CB: u32 = 2048;

/// Hard upper bound on commands per command buffer even inside a single huge
/// render pass.
const MAX_COMMANDS_IN_RENDER_PASS: u32 = 4096;

/// Work-weighted auto-flush budget for compute dispatches per command buffer:
/// heavy 4096+ workgroup / indirect dispatches cost 16 while small
/// mesh/skinning/culling passes cost 1–4 so complex Switch 2 compute chains
/// batch into fewer WDDM submissions while staying well under WDDM TDR limits.
const MAX_COMPUTE_WORK_WEIGHT_PER_CB: u32 = 1024;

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
    /// An externally imported host-memory buffer + raw `VkDeviceMemory`.
    ImportedBuffer(vk::Buffer, vk::DeviceMemory),
    /// An image + its `gpu_allocator` allocation.
    Image(vk::Image, Option<Allocation>),
    /// A sparse virtual image + all raw `VkDeviceMemory` slabs bound to it.
    SparseImage(vk::Image, Vec<vk::DeviceMemory>),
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
            Self::ImportedBuffer(buf, mem) => {
                // SAFETY: command buffer fence signaled; imported buffer/memory not in use.
                unsafe {
                    dev.destroy_buffer(buf, None);
                    dev.free_memory(mem, None);
                }
            }
            Self::Image(img, Some(alloc)) => device.destroy_image_alloc(img, alloc),
            Self::Image(img, None) => {
                // SAFETY: command buffer fence signaled; image not in use.
                unsafe { dev.destroy_image(img, None) };
            }
            Self::SparseImage(img, slabs) => {
                // SAFETY: command buffer fence signaled; sparse image and slabs not in use.
                unsafe {
                    dev.destroy_image(img, None);
                    for mem in slabs {
                        dev.free_memory(mem, None);
                    }
                }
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

/// Deferred full-target render-pass clear accumulated before the first draw on
/// `framebuffer` so consecutive color/depth/stencil clears coalesce into a
/// single `vkCmdBeginRenderPass` with `LOAD_OP_CLEAR` (enabling Intel Gen12+
/// `HiZ` and `CCS_E` fast-clears and eliminating `LOAD_OP_LOAD` DRAM bandwidth).
#[derive(Clone, Copy)]
struct PendingRenderPassClear {
    rp_key: RenderPassKey,
    framebuffer: vk::Framebuffer,
    extent: vk::Extent2D,
    clear_values: [vk::ClearValue; MAX_COLOR_ATTACHMENTS + 1],
}

impl PendingRenderPassClear {
    /// Pack active attachment clear values in `VkRenderPass` attachment order
    /// (non-`UNDEFINED` color slots `0..color_count`, followed by optional DS).
    fn pack_clear_values(&self) -> ([vk::ClearValue; MAX_COLOR_ATTACHMENTS + 1], usize) {
        let mut out = [vk::ClearValue::default(); MAX_COLOR_ATTACHMENTS + 1];
        let mut n = 0usize;
        for i in 0..usize::from(self.rp_key.color_count).min(MAX_COLOR_ATTACHMENTS) {
            if self.rp_key.color_formats[i] != vk::Format::UNDEFINED {
                out[n] = self.clear_values[i];
                n += 1;
            }
        }
        if self.rp_key.has_depth_stencil() {
            out[n] = self.clear_values[MAX_COLOR_ATTACHMENTS];
            n += 1;
        }
        (out, n)
    }
}

/// Bitwise-comparable snapshot of all Vulkan dynamic graphics state emitted per
/// draw, used to elide redundant `vkCmdSet*` calls on consecutive draws in the
/// same command buffer.
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct BoundDynamicGraphicsState {
    /// Number of active viewports/scissors (`1..=16`).
    pub vp_count: u8,
    /// Raw viewport bits `[x, y, width, height, min_depth, max_depth]`.
    pub viewports: [[u32; 6]; 16],
    /// Raw scissor rects per slot.
    pub scissors: [vk::Rect2D; 16],
    /// Depth bias `[constant, clamp, slope]` bits.
    pub depth_bias: [u32; 3],
    /// Whether depth bias is enabled (EDS2).
    pub depth_bias_enable: bool,
    /// Whether rasterizer discard is enabled.
    pub discard: bool,
    /// Raw `VkCullModeFlags`.
    pub cull_mode_raw: u32,
    /// Raw `VkFrontFace`.
    pub front_face_raw: i32,
    /// Raw `VkPrimitiveTopology`.
    pub topology_raw: i32,
    /// Depth test enabled (masked by depth-stencil attachment presence).
    pub depth_test: bool,
    /// Depth write enabled (masked by depth-stencil attachment presence).
    pub depth_write: bool,
    /// Raw `VkCompareOp` for depth test.
    pub depth_compare_raw: i32,
    /// Stencil test enabled (masked by depth-stencil attachment presence).
    pub stencil_test: bool,
    /// Front stencil ops `[fail, pass, depth_fail, compare]` raw.
    pub stencil_front_ops: [i32; 4],
    /// Back stencil ops `[fail, pass, depth_fail, compare]` raw.
    pub stencil_back_ops: [i32; 4],
    /// Front stencil `[compare_mask, write_mask, reference]`.
    pub stencil_front_vals: [u32; 3],
    /// Back stencil `[compare_mask, write_mask, reference]`.
    pub stencil_back_vals: [u32; 3],
    /// Primitive restart enabled (gated by topology support).
    pub primitive_restart: bool,
    /// Blend constant bits.
    pub blend_constant: [u32; 4],
}

/// Size of each persistently-mapped staging chunk (16 MiB).
const STAGING_CHUNK_SIZE: usize = 16 * 1024 * 1024;
/// Maximum single upload sub-allocated from the staging ring (8 MiB).
const STAGING_MAX_SUBALLOC: usize = STAGING_CHUNK_SIZE / 2;
/// Maximum number of idle staging chunks retained in the free pool (64 MiB cap).
const STAGING_MAX_RETAINED_CHUNKS: usize = 4;

/// A persistently-mapped `TRANSFER_SRC` staging buffer chunk recycled once its
/// highest referencing submission retires on the GPU.
struct StagingChunk {
    buffer: vk::Buffer,
    allocation: Option<gpu_allocator::vulkan::Allocation>,
    mapped_ptr: *mut u8,
    capacity: usize,
    offset: usize,
    last_used_sub_id: u64,
}

// SAFETY: `mapped_ptr` points into the persistently-mapped Vulkan allocation
// owned by `allocation`, accessed exclusively while holding `CommandRecorder`.
unsafe impl Send for StagingChunk {}

impl StagingChunk {
    fn new(device: &VulkanDevice, capacity: usize) -> Result<Self, VulkanError> {
        let (buffer, allocation) = device.create_host_buffer(
            capacity,
            vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::UNIFORM_BUFFER
                | vk::BufferUsageFlags::VERTEX_BUFFER
                | vk::BufferUsageFlags::INDEX_BUFFER
                | vk::BufferUsageFlags::STORAGE_BUFFER,
            device.host_buffer_location(),
        )?;
        let mapped_ptr = allocation
            .mapped_ptr()
            .expect("CpuToGpu staging chunk mapped")
            .as_ptr()
            .cast::<u8>();
        Ok(Self {
            buffer,
            allocation: Some(allocation),
            mapped_ptr,
            capacity,
            offset: 0,
            last_used_sub_id: 0,
        })
    }

    fn destroy(mut self, device: &VulkanDevice) {
        if let Some(alloc) = self.allocation.take() {
            device.destroy_buffer_alloc(self.buffer, alloc);
        } else {
            // SAFETY: caller ensures GPU work referencing this chunk has retired.
            unsafe { device.device().destroy_buffer(self.buffer, None) };
        }
    }
}

/// One reusable slot in [`CommandRecorder`].
struct ReservedSlot {
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    in_use: bool,
    in_flight: bool,
    submission_id: u64,
    cmd_count: u32,
    compute_count: u32,
    descriptor_pools: Vec<vk::DescriptorPool>,
    active_pool: usize,
    uab_descriptor_pools: Vec<vk::DescriptorPool>,
    active_uab_pool: usize,
    uab_reserved_descriptors: u64,
    /// Per-command-buffer cache of already-populated Set 4+ bindless array
    /// descriptor sets keyed by `(layout, array_id, array_version)`.
    cached_extra_sets: DescSetMap,
    /// Per-command-buffer cache of already-populated Set 0..3 descriptor sets
    /// keyed by `(layout, content_hash_lo, content_hash_hi)`.
    cached_inline_sets: DescSetMap,
    /// Alternate ping-pong cache slot for Set 0..3 non-persistent sets when
    /// Intel layout disturbance requires alternating two distinct handles.
    cached_inline_sets_alt: DescSetMap,
    deferred: Vec<DeferredResource>,
    deferred_byte_weight: u64,
    has_timestamp: bool,
}

/// Maximum number of cross-frame cached Set 4+ bindless descriptor sets kept
/// live simultaneously before LRU eviction.
const PERSISTENT_EXTRA_MAX_SETS: usize = 128;

/// A cross-command-buffer / cross-frame persistent Set 4+ bindless descriptor
/// set owning a dedicated 1-set `VkDescriptorPool` so stale arrays retire
/// Per-entry persistent Set 4+ bindless descriptor set owning a dedicated
/// 1-set `VkDescriptorPool` so old bindless snapshots can be retired
/// independently without fragmenting the device-global UAB heap.
#[derive(Clone, Copy)]
struct PersistentExtraSet {
    version: u64,
    var_count: Option<u32>,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    reserved_descs: u64,
    last_used_sub_id: u64,
}

type ExtraSetRefKey = (vk::DescriptorSetLayout, u64, u64);
type ExtraRefMap = HashMap<u64, Vec<ExtraSetRefKey>, BuildHasherDefault<FastDescKeyHasher>>;

static DESC_DIAG_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static DESC_ALLOC_SET0: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DESC_ALLOC_SET1: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DESC_ALLOC_SET2: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DESC_ALLOC_SET3: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DESC_ALLOC_SET4P: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DESC_PERS_RETIRE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DESC_EXTRA_EVICT_HANDLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
pub(crate) fn record_desc_alloc_set(set_idx: usize) {
    if !*DESC_DIAG_ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some()) {
        return;
    }
    let ctr = match set_idx {
        0 => &DESC_ALLOC_SET0,
        1 => &DESC_ALLOC_SET1,
        2 => &DESC_ALLOC_SET2,
        3 => &DESC_ALLOC_SET3,
        _ => &DESC_ALLOC_SET4P,
    };
    ctr.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Print per-set descriptor allocation breakdown when `RYUJINX_DIAG_STATS=1`.
pub(crate) fn dump_desc_diag_stats() {
    if !*DESC_DIAG_ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some()) {
        return;
    }
    let s0 = DESC_ALLOC_SET0.swap(0, std::sync::atomic::Ordering::Relaxed);
    let s1 = DESC_ALLOC_SET1.swap(0, std::sync::atomic::Ordering::Relaxed);
    let s2 = DESC_ALLOC_SET2.swap(0, std::sync::atomic::Ordering::Relaxed);
    let s3 = DESC_ALLOC_SET3.swap(0, std::sync::atomic::Ordering::Relaxed);
    let s4 = DESC_ALLOC_SET4P.swap(0, std::sync::atomic::Ordering::Relaxed);
    let pr = DESC_PERS_RETIRE.swap(0, std::sync::atomic::Ordering::Relaxed);
    let ee = DESC_EXTRA_EVICT_HANDLE.swap(0, std::sync::atomic::Ordering::Relaxed);
    if s0 + s1 + s2 + s3 + s4 + pr + ee > 0 {
        eprintln!(
            "[diag-desc] alloc=[s0={s0} s1={s1} s2={s2} s3={s3} s4+={s4}] pers_retire={pr} extra_evict={ee}"
        );
    }
}

/// Pending multi-draw occlusion span queued for batch GPU OR-reduction.
type PendingOccReduction = (
    std::sync::Arc<crate::queries::AsyncCounterSpan>,
    Vec<(u32, u32)>,
    u32,
);

/// Stateful batched command recorder owned by [`VulkanDevice`].
///
/// Manages the 16-slot command buffer ring, the currently recording command
/// buffer and open render pass, per-slot recycled descriptor pools, deferred
/// resource drops, and guest sync-point fence tracking.
#[allow(clippy::struct_excessive_bools)]
pub struct CommandRecorder {
    pool: vk::CommandPool,
    slots: Vec<ReservedSlot>,
    /// FIFO queue of slot indices currently in flight on the GPU queue.
    queued: VecDeque<usize>,
    /// Currently recording slot index (`None` when idle between submissions).
    active_slot: Option<usize>,
    /// Currently open render pass inside `active_slot`, if any.
    active_render_pass: Option<ActiveRenderPass>,
    /// Deferred `LOAD_OP_CLEAR` waiting to fuse with the next `begin_render_pass`
    /// on the same framebuffer (mutually exclusive with `active_render_pass`).
    pending_clear: Option<PendingRenderPassClear>,
    /// Currently bound graphics/compute pipeline inside `active_slot` (reset on flush).
    bound_graphics_pipeline: Option<vk::Pipeline>,
    /// Pipeline layout for currently tracked graphics descriptor sets.
    bound_graphics_layout: vk::PipelineLayout,
    /// Currently bound graphics descriptor sets (sets `0..8`) inside `active_slot`.
    bound_graphics_sets: [vk::DescriptorSet; 8],
    /// Last `VkDescriptorSet` handle actually passed to `vkCmdBindDescriptorSets`
    /// at each graphics set index inside `active_slot` (NOT cleared on layout change;
    /// cleared only on CB flush).
    last_vk_graphics_sets: [vk::DescriptorSet; 8],
    /// Last pushed Set 0 `(layout, hash_lo, hash_hi)` for graphics push descriptors.
    bound_graphics_push0: (vk::PipelineLayout, u64, u64),
    /// Currently active dynamic graphics state inside `active_slot`.
    bound_graphics_dyn: Option<BoundDynamicGraphicsState>,
    /// Fast-skip key `(dyn_state_gen, has_ds, topology, primitive_restart, extent)`
    /// matching `bound_graphics_dyn` so unchanged dynamic state avoids rebuilding
    /// and memcmp-ing the 720-byte `BoundDynamicGraphicsState` struct per draw.
    bound_graphics_dyn_key: Option<(u64, bool, vk::PrimitiveTopology, bool, vk::Extent2D)>,
    /// Last bound vertex buffers `(slot, vk::Buffer, offset)` in `active_slot`.
    bound_vertex_buffers: Vec<(u32, vk::Buffer, u64)>,
    /// Last bound index buffer `(vk::Buffer, offset, vk::IndexType)` in `active_slot`.
    bound_index_buffer: Option<(vk::Buffer, u64, vk::IndexType)>,
    /// Currently bound compute pipeline inside `active_slot` (reset on flush).
    bound_compute_pipeline: Option<vk::Pipeline>,
    /// Pipeline layout for currently tracked compute descriptor sets.
    bound_compute_layout: vk::PipelineLayout,
    /// Currently bound compute descriptor sets (sets `0..8`) inside `active_slot`.
    bound_compute_sets: [vk::DescriptorSet; 8],
    /// Last `VkDescriptorSet` handle actually passed to `vkCmdBindDescriptorSets`
    /// at each compute set index inside `active_slot` (NOT cleared on layout change;
    /// cleared only on CB flush).
    last_vk_compute_sets: [vk::DescriptorSet; 8],
    /// Last pushed Set 0 `(layout, hash_lo, hash_hi)` for compute push descriptors.
    bound_compute_push0: (vk::PipelineLayout, u64, u64),
    /// Monotonic counter assigned to each command buffer submission (starts at 1).
    current_submission_id: u64,
    /// Highest submission id whose fence has been confirmed signaled and retired.
    retired_submission_id: u64,
    /// Monotonic counter incremented every time the active command buffer flushes,
    /// so pipelines know to rebind dynamic state / vertex buffers / descriptor sets.
    cb_generation: u64,
    /// Guest sync id -> submission id mapping (`create_sync` / `wait_sync`).
    syncs: HashMap<u64, u64>,
    /// Highest guest sync id whose submission has been confirmed retired on
    /// the GPU (returned by [`Self::current_sync`], mirroring C#
    /// `SyncManager.GetCurrent`).
    highest_retired_sync: u64,
    /// Whether `destroy` has already run.
    destroyed: bool,
    /// Currently active bump-allocated staging chunk for texture/buffer uploads.
    active_staging: Option<StagingChunk>,
    /// Full staging chunks waiting for their referencing submission to retire.
    in_flight_staging: VecDeque<StagingChunk>,
    /// Retired staging chunks ready for immediate zero-cost reuse.
    free_staging: Vec<StagingChunk>,
    /// Whether one or more compute dispatches were recorded since the last
    /// non-compute barrier, allowing consecutive compute passes to use a narrow
    /// `COMPUTE -> COMPUTE` barrier and defer the heavy graphics/transfer
    /// post-barrier until a non-compute consumer or CB flush.
    pending_compute_post_barrier: bool,
    /// True when one or more consecutive GPU buffer uploads (`vkCmdUpdateBuffer`
    /// or staging `vkCmdCopyBuffer`) have been recorded and still need a single
    /// coalesced `TRANSFER -> stages` post-barrier before subsequent GPU commands.
    in_buffer_upload_batch: bool,
    /// Pipeline stages to release when flushing the active buffer upload batch.
    buffer_upload_stages: vk::PipelineStageFlags,
    /// Buffer byte ranges `(dst, start, end)` already written in the active
    /// upload batch (used to emit a `TRANSFER -> TRANSFER` WAW barrier ONLY
    /// when a subsequent write actually overlaps an earlier range in the same
    /// buffer, eliminating thousands of redundant WAW barriers across disjoint
    /// UBO/SSBO ring-buffer slices).
    pending_upload_ranges: Vec<(vk::Buffer, u64, u64)>,
    /// Active hardware conditional rendering predicate `(buffer, byte_offset, inverted)`
    /// applied to subsequent draws/clears until `end_host_conditional_rendering`.
    pending_conditional_render: Option<(vk::Buffer, u64, bool)>,
    /// Occlusion `VkQueryPool` tracked for batched 1:1 shadow-predicate copies.
    occ_pool: vk::QueryPool,
    /// Persistent `QUERY_POOL_SLOTS + 1` `u32` shadow predicate buffer owned by
    /// `VulkanPipeline` (slots `0..QUERY_POOL_SLOTS` mirror occlusion slots 1:1;
    /// slot `QUERY_POOL_SLOTS` holds a permanent `0u32` constant predicate).
    occ_shadow_buf: vk::Buffer,
    /// Whether the permanent `0u32` slot at `QUERY_POOL_SLOTS * 4` has been initialized.
    occ_shadow_const_zero_init: bool,
    /// Contiguous `(first_slot, count)` occlusion query ranges ended inside the
    /// active render pass that will be batch-copied into `occ_shadow_buf` when
    /// the render pass naturally closes.
    occ_pending_ranges: Vec<(u32, u32)>,
    /// 65,536-bit bitset (`1024 * 64`) marking occlusion query slots whose
    /// result has already been copied into `occ_shadow_buf` with barrier.
    occ_slot_copied: Box<[u64; 1024]>,
    /// Optional compute reducer `(pipeline, pipeline_layout, desc_set)` bound to
    /// `occ_shadow_buf` for batch-reducing multi-draw occlusion spans at render-pass end.
    occ_reducer: Option<(vk::Pipeline, vk::PipelineLayout, vk::DescriptorSet)>,
    /// Pending multi-draw occlusion spans queued inside the active prepass to be
    /// OR-reduced in one batch during [`Self::flush_pending_occ_copies`].
    occ_pending_reductions: Vec<PendingOccReduction>,
    /// Deferred staging-to-canonical `vkCmdCopyBuffer` entries `(src_staging, src_off, dst_buf, dst_off, len)`
    /// accumulated while a render pass stayed open via mid-pass buffer mirroring,
    /// drained automatically in [`Self::end_render_pass`].
    deferred_mirror_copies: Vec<(vk::Buffer, u64, vk::Buffer, u64, u64)>,
    /// Cross-frame persistent cache of immutable Set 1/2/3 (SSBO / image / sampler
    /// / texel-buffer) descriptor sets. When a referenced Vulkan handle is retired
    /// via `defer_drop`, ONLY the specific cached entries referencing that handle
    /// are evicted so long-lived scene descriptor sets remain warm across frames.
    persistent_sets: DescSetMap,
    /// Alternate 2nd-slot ping-pong cache for persistent Set 1/2/3 sets so
    /// alternating pipelines that trigger Intel `rebind_same` swap between
    /// `set_a <-> set_b` forever with zero allocations or `vkUpdateDescriptorSets`.
    persistent_sets_alt: DescSetMap,
    /// Reverse index: raw `VkImageView` -> persistent cache keys referencing it.
    persistent_ref_img_views: FastU64KeyMap,
    /// Reverse index: raw `VkBufferView` -> persistent cache keys referencing it.
    persistent_ref_buf_views: FastU64KeyMap,
    /// Reverse index: raw `VkSampler` -> persistent cache keys referencing it.
    persistent_ref_samplers: FastU64KeyMap,
    /// Reverse index: raw `VkBuffer` -> persistent cache keys referencing it.
    persistent_ref_buffers: FastU64KeyMap,
    /// Total descriptor sets allocated from the live `persistent_pools` chain
    /// (including entries individually evicted via `defer_drop`).
    persistent_allocated_count: usize,
    /// `VulkanDevice::buf_delete_gen_fast()` matching `persistent_ref_buffers`
    /// (catches whole-registry `BufferRegistry::clear` in tests/teardown).
    persistent_buf_delete_gen: u64,
    /// Standard (non-UAB) descriptor pools backing `persistent_sets`.
    persistent_pools: Vec<vk::DescriptorPool>,
    /// Active pool index inside `persistent_pools`.
    persistent_active_pool: usize,
    /// Cross-CB / cross-frame persistent Set 4+ bindless descriptor sets keyed
    /// by `(set_layout, array_id)`.
    persistent_extra_sets: HashMap<(vk::DescriptorSetLayout, u64), PersistentExtraSet>,
    /// Reverse index: raw `VkImageView` -> persistent Set 4+ `(layout, arr_id, version)` keys referencing it.
    persistent_extra_ref_img_views: ExtraRefMap,
    /// Reverse index: raw `VkBufferView` -> persistent Set 4+ `(layout, arr_id, version)` keys referencing it.
    persistent_extra_ref_buf_views: ExtraRefMap,
    /// Reverse index: raw `VkSampler` -> persistent Set 4+ `(layout, arr_id, version)` keys referencing it.
    persistent_extra_ref_samplers: ExtraRefMap,
    /// Total `UPDATE_AFTER_BIND` descriptors currently reserved inside live
    /// `persistent_extra_sets` pools.
    persistent_extra_uab_reserved: u64,
    /// Retired persistent pools `(retire_after_sub_id, pool, uab_reserved)` destroyed
    /// once their last referencing submission retires on GPU.
    persistent_retired_pools: Vec<(u64, vk::DescriptorPool, u64)>,
    /// Total `UPDATE_AFTER_BIND` descriptors held by pools awaiting retirement in
    /// `persistent_retired_pools`.
    persistent_retired_uab_reserved: u64,
    /// Optional timestamp query pool (`2 * MAX_COMMAND_BUFFERS` queries) created
    /// only when `RYUJINX_PERF_PROFILE=1` is active for zero-stall GPU timing.
    ts_query_pool: vk::QueryPool,
    /// True when any GPU draw/compute/clear/transfer command has been recorded
    /// in the active command buffer since the last full `barrier()`.
    gpu_dirty_since_full_barrier: bool,
    /// True when any GPU draw/compute/clear/transfer command has been recorded
    /// in the active command buffer since the last `barrier()` or full `texture_barrier()`.
    gpu_dirty_since_tex_barrier: bool,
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
                compute_count: 0,
                descriptor_pools: Vec::new(),
                active_pool: 0,
                uab_descriptor_pools: Vec::new(),
                active_uab_pool: 0,
                uab_reserved_descriptors: 0,
                cached_extra_sets: DescSetMap::default(),
                cached_inline_sets: DescSetMap::default(),
                cached_inline_sets_alt: DescSetMap::default(),
                deferred: Vec::new(),
                deferred_byte_weight: 0,
                has_timestamp: false,
            });
        }

        let ts_query_pool = if ryujinx_common::performance_counter::perf_prof::enabled() {
            let qp_info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(u32::try_from(MAX_COMMAND_BUFFERS * 2).unwrap_or(32));
            // SAFETY: valid query pool create info; destroyed in `destroy`.
            unsafe { device.create_query_pool(&qp_info, None) }.unwrap_or(vk::QueryPool::null())
        } else {
            vk::QueryPool::null()
        };

        Ok(Self {
            pool,
            slots,
            queued: VecDeque::with_capacity(MAX_COMMAND_BUFFERS),
            active_slot: None,
            active_render_pass: None,
            pending_clear: None,
            bound_graphics_pipeline: None,
            bound_graphics_layout: vk::PipelineLayout::null(),
            bound_graphics_sets: [vk::DescriptorSet::null(); 8],
            last_vk_graphics_sets: [vk::DescriptorSet::null(); 8],
            bound_graphics_push0: (vk::PipelineLayout::null(), 0, 0),
            bound_graphics_dyn: None,
            bound_graphics_dyn_key: None,
            bound_vertex_buffers: Vec::with_capacity(16),
            bound_index_buffer: None,
            bound_compute_pipeline: None,
            bound_compute_layout: vk::PipelineLayout::null(),
            bound_compute_sets: [vk::DescriptorSet::null(); 8],
            last_vk_compute_sets: [vk::DescriptorSet::null(); 8],
            bound_compute_push0: (vk::PipelineLayout::null(), 0, 0),
            current_submission_id: 1,
            retired_submission_id: 0,
            cb_generation: 1,
            syncs: HashMap::new(),
            highest_retired_sync: 0,
            destroyed: false,
            active_staging: None,
            in_flight_staging: VecDeque::new(),
            free_staging: Vec::new(),
            pending_compute_post_barrier: false,
            in_buffer_upload_batch: false,
            buffer_upload_stages: vk::PipelineStageFlags::empty(),
            pending_upload_ranges: Vec::new(),
            pending_conditional_render: None,
            occ_pool: vk::QueryPool::null(),
            occ_shadow_buf: vk::Buffer::null(),
            occ_shadow_const_zero_init: false,
            occ_pending_ranges: Vec::new(),
            occ_slot_copied: Box::new([0u64; 1024]),
            occ_reducer: None,
            occ_pending_reductions: Vec::new(),
            deferred_mirror_copies: Vec::new(),
            persistent_sets: DescSetMap::default(),
            persistent_sets_alt: DescSetMap::default(),
            persistent_ref_img_views: FastU64KeyMap::default(),
            persistent_ref_buf_views: FastU64KeyMap::default(),
            persistent_ref_samplers: FastU64KeyMap::default(),
            persistent_ref_buffers: FastU64KeyMap::default(),
            persistent_allocated_count: 0,
            persistent_buf_delete_gen: 0,
            persistent_pools: Vec::new(),
            persistent_active_pool: 0,
            persistent_extra_sets: HashMap::new(),
            persistent_extra_ref_img_views: ExtraRefMap::default(),
            persistent_extra_ref_buf_views: ExtraRefMap::default(),
            persistent_extra_ref_samplers: ExtraRefMap::default(),
            persistent_extra_uab_reserved: 0,
            persistent_retired_pools: Vec::new(),
            persistent_retired_uab_reserved: 0,
            ts_query_pool,
            gpu_dirty_since_full_barrier: false,
            gpu_dirty_since_tex_barrier: false,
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

    /// Number of commands recorded in the active command buffer slot (0 if none).
    #[must_use]
    pub fn active_cmd_count(&self) -> u32 {
        self.active_slot.map_or(0, |idx| self.slots[idx].cmd_count)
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

    /// Whether a command buffer is currently open for recording.
    #[must_use]
    pub const fn has_active_slot(&self) -> bool {
        self.active_slot.is_some()
    }

    /// Currently active render pass metadata, if inside a render pass.
    #[must_use]
    pub const fn active_render_pass(&self) -> Option<ActiveRenderPass> {
        self.active_render_pass
    }

    /// Active hardware conditional rendering predicate `(buffer, offset, inverted)`.
    #[must_use]
    pub const fn pending_conditional_render(&self) -> Option<(vk::Buffer, u64, bool)> {
        self.pending_conditional_render
    }

    /// Set or clear the active hardware conditional rendering predicate.
    pub const fn set_pending_conditional_render(
        &mut self,
        predicate: Option<(vk::Buffer, u64, bool)>,
    ) {
        self.pending_conditional_render = predicate;
    }

    /// Register the 1:1 occlusion query shadow predicate buffer owned by `VulkanPipeline`.
    pub fn set_occ_shadow_buffer(&mut self, pool: vk::QueryPool, buf: vk::Buffer) {
        self.occ_pool = pool;
        self.occ_shadow_buf = buf;
        self.occ_shadow_const_zero_init = false;
        self.occ_pending_ranges.clear();
        self.occ_pending_reductions.clear();
        self.occ_slot_copied.fill(0);
    }

    /// Register the compute reducer handles for batch multi-slot occlusion
    /// reduction during [`Self::flush_pending_occ_copies`].
    pub const fn set_occ_reducer(
        &mut self,
        reducer: Option<(vk::Pipeline, vk::PipelineLayout, vk::DescriptorSet)>,
    ) {
        self.occ_reducer = reducer;
    }

    /// Queue a multi-slot occlusion span for batched GPU OR-reduction into
    /// `dst_slot` when the active render pass closes (or immediately if no
    /// render pass is open).
    pub(crate) fn queue_occ_reduction(
        &mut self,
        device: &VulkanDevice,
        span: std::sync::Arc<crate::queries::AsyncCounterSpan>,
        segments: Vec<(u32, u32)>,
        dst_slot: u32,
    ) {
        if self.occ_reducer.is_none() || self.occ_shadow_buf == vk::Buffer::null() {
            return;
        }
        self.occ_pending_reductions.push((span, segments, dst_slot));
        if self.active_render_pass.is_none() {
            self.flush_pending_occ_copies(device);
        }
    }

    /// Detach the occlusion shadow predicate buffer before `VulkanPipeline` drops it.
    pub fn clear_occ_shadow_buffer(&mut self) {
        self.occ_pool = vk::QueryPool::null();
        self.occ_shadow_buf = vk::Buffer::null();
        self.occ_shadow_const_zero_init = false;
        self.occ_pending_ranges.clear();
        self.occ_pending_reductions.clear();
        self.occ_reducer = None;
        self.occ_slot_copied.fill(0);
    }

    /// Clear copied-slot bits when a chunk of occlusion queries is reset on GPU.
    pub fn note_occ_chunk_reset(&mut self, pool: vk::QueryPool, first: u32, count: u32) {
        if pool != self.occ_pool || pool == vk::QueryPool::null() {
            return;
        }
        let end = first.saturating_add(count).min(65_536);
        let first_word = (first as usize) / 64;
        let end_word = (end as usize).div_ceil(64).min(self.occ_slot_copied.len());
        if first % 64 == 0 && end % 64 == 0 {
            self.occ_slot_copied[first_word..end_word].fill(0);
        } else {
            for s in first..end {
                self.occ_slot_copied[(s as usize) >> 6] &= !(1u64 << (s & 63));
            }
        }
        self.occ_pending_ranges
            .retain(|&(r_first, r_cnt)| r_first.saturating_add(r_cnt) <= first || r_first >= end);
    }

    /// Record that occlusion query `slot` was ended inside the active render pass
    /// so it will be batch-copied to `occ_shadow_buf` at render-pass end.
    #[inline]
    pub fn note_occ_query_ended(&mut self, pool: vk::QueryPool, slot: u32) {
        if pool != self.occ_pool
            || pool == vk::QueryPool::null()
            || self.occ_shadow_buf == vk::Buffer::null()
            || slot >= 65_536
        {
            return;
        }
        self.occ_slot_copied[(slot as usize) >> 6] &= !(1u64 << (slot & 63));
        if let Some((last_first, last_cnt)) = self.occ_pending_ranges.last_mut() {
            if last_first.saturating_add(*last_cnt) == slot {
                *last_cnt += 1;
                return;
            }
        }
        self.occ_pending_ranges.push((slot, 1));
    }

    /// Whether occlusion query `(pool, slot)` has already been copied into
    /// `occ_shadow_buf` and barriered for `VK_EXT_conditional_rendering`.
    #[inline]
    #[must_use]
    pub fn is_occ_slot_copied(&self, pool: vk::QueryPool, slot: u32) -> bool {
        pool == self.occ_pool
            && pool != vk::QueryPool::null()
            && self.occ_shadow_buf != vk::Buffer::null()
            && slot < 65_536
            && (self.occ_slot_copied[(slot as usize) >> 6] & (1u64 << (slot & 63))) != 0
    }

    /// Mark `(pool, slot)` as copied into `occ_shadow_buf`.
    #[inline]
    pub fn mark_occ_slot_copied(&mut self, pool: vk::QueryPool, slot: u32) {
        if pool == self.occ_pool && pool != vk::QueryPool::null() && slot < 65_536 {
            self.occ_slot_copied[(slot as usize) >> 6] |= 1u64 << (slot & 63);
        }
    }

    /// Ensure the permanent `0u32` predicate slot in `occ_shadow_buf` has been
    /// zero-initialized once on GPU (zero render-pass breaks on all subsequent calls).
    pub fn ensure_const_zero_pred(
        &mut self,
        device: &VulkanDevice,
        pred_buf: vk::Buffer,
        offset: u64,
    ) -> bool {
        if self.occ_shadow_const_zero_init && pred_buf == self.occ_shadow_buf {
            return true;
        }
        self.end_render_pass_reason(device, 2);
        let Ok((_, cmd)) = self.ensure_recording(device) else {
            return false;
        };
        let dev = device.device();
        let barrier = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::CONDITIONAL_RENDERING_READ_EXT)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(pred_buf)
            .offset(offset)
            .size(4);
        // SAFETY: `cmd` is recording outside a render pass; `pred_buf` covers `[offset, +4)`.
        unsafe {
            dev.cmd_fill_buffer(cmd, pred_buf, offset, 4, 0);
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::CONDITIONAL_RENDERING_EXT,
                vk::DependencyFlags::empty(),
                &[],
                &[barrier],
                &[],
            );
        }
        if pred_buf == self.occ_shadow_buf {
            self.occ_shadow_const_zero_init = true;
        }
        let _ = self.note_command(device);
        true
    }

    /// Batch-copy all occlusion queries ended in the just-closed render pass into
    /// `occ_shadow_buf` and batch-reduce any queued multi-draw occlusion spans in
    /// one compute sweep with a single post-barrier (zero render-pass breaks in
    /// subsequent conditional-rendering passes).
    pub fn flush_pending_occ_copies(&mut self, device: &VulkanDevice) {
        if (self.occ_pending_ranges.is_empty() && self.occ_pending_reductions.is_empty())
            || self.occ_shadow_buf == vk::Buffer::null()
            || self.occ_pool == vk::QueryPool::null()
            || self.active_render_pass.is_some()
        {
            return;
        }
        let Some(idx) = self.active_slot else {
            self.occ_pending_ranges.clear();
            self.occ_pending_reductions.clear();
            return;
        };
        let cmd = self.slots[idx].cmd;
        let dev = device.device();
        let pool = self.occ_pool;
        let pred_buf = self.occ_shadow_buf;
        let ranges = std::mem::take(&mut self.occ_pending_ranges);
        if !ranges.is_empty() {
            for (first, count) in ranges {
                // SAFETY: `cmd` is recording outside any render pass; all slots in
                // `[first..first+count)` were ended earlier in this command buffer and
                // `pred_buf` has 1:1 `u32` storage for `0..QUERY_POOL_SLOTS`.
                unsafe {
                    dev.cmd_copy_query_pool_results(
                        cmd,
                        pool,
                        first,
                        count,
                        pred_buf,
                        u64::from(first) * 4,
                        4,
                        vk::QueryResultFlags::WAIT,
                    );
                }
                for s in first..first.saturating_add(count).min(65_536) {
                    self.occ_slot_copied[(s as usize) >> 6] |= 1u64 << (s & 63);
                }
            }
            let barrier = vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(
                    vk::AccessFlags::CONDITIONAL_RENDERING_READ_EXT | vk::AccessFlags::SHADER_READ,
                )
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(pred_buf)
                .offset(0)
                .size(u64::from(crate::queries::QUERY_POOL_SLOTS) * 4);
            // SAFETY: `cmd` is recording outside any render pass; orders copies above.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::CONDITIONAL_RENDERING_EXT
                        | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[barrier],
                    &[],
                );
            }
        }

        let reductions = std::mem::take(&mut self.occ_pending_reductions);
        if !reductions.is_empty() {
            if let Some((pipe, layout, ds)) = self.occ_reducer {
                let mut dispatched = false;
                for (span, segs, dst_slot) in reductions {
                    if segs.is_empty()
                        || segs.len() > 4
                        || !segs.iter().all(|&(first, count)| {
                            (first..first.saturating_add(count))
                                .all(|s| self.is_occ_slot_copied(pool, s))
                        })
                    {
                        continue;
                    }
                    if !dispatched {
                        // SAFETY: `cmd` is recording outside a render pass; reducer handles are live.
                        unsafe {
                            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                            dev.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                layout,
                                0,
                                &[ds],
                                &[],
                            );
                        }
                        dispatched = true;
                    }
                    let mut pc = [0u32; 9];
                    pc[0] = dst_slot;
                    for (i, &(first, count)) in segs.iter().enumerate() {
                        pc[1 + i * 2] = first;
                        pc[2 + i * 2] = count;
                    }
                    let mut pc_bytes = [0u8; 36];
                    for (i, &w) in pc.iter().enumerate() {
                        pc_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
                    }
                    // SAFETY: `cmd` is recording outside a render pass; pipeline & descriptor set bound.
                    unsafe {
                        dev.cmd_push_constants(
                            cmd,
                            layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            &pc_bytes,
                        );
                        dev.cmd_dispatch(cmd, 1, 1, 1);
                    }
                    span.set_reduced_pred_slot(dst_slot);
                }
                if dispatched {
                    let post_barrier = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::CONDITIONAL_RENDERING_READ_EXT)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(pred_buf)
                        .offset(u64::from(crate::queries::QUERY_POOL_SLOTS + 1) * 4)
                        .size(vk::WHOLE_SIZE);
                    // SAFETY: `cmd` is recording outside a render pass.
                    unsafe {
                        dev.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::CONDITIONAL_RENDERING_EXT,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[post_barrier],
                            &[],
                        );
                    }
                    self.clear_bound_compute_pipeline();
                }
            }
        }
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

    /// Clear the tracked bound graphics pipeline, descriptor sets, and dynamic
    /// state (e.g. after a helper shader binds an internal pipeline directly on
    /// the command buffer).
    pub const fn clear_bound_graphics_pipeline(&mut self) {
        self.bound_graphics_pipeline = None;
        self.bound_graphics_layout = vk::PipelineLayout::null();
        self.bound_graphics_sets = [vk::DescriptorSet::null(); 8];
        self.bound_graphics_push0 = (vk::PipelineLayout::null(), 0, 0);
        self.bound_graphics_dyn = None;
    }

    /// Clear tracked graphics descriptor sets and dynamic state while retaining
    /// the currently bound pipeline handle (used after masked-clear helper draws).
    pub fn clear_bound_graphics_state(&mut self) {
        self.bound_graphics_layout = vk::PipelineLayout::null();
        self.bound_graphics_sets = [vk::DescriptorSet::null(); 8];
        self.bound_graphics_push0 = (vk::PipelineLayout::null(), 0, 0);
        self.bound_graphics_dyn = None;
        self.bound_graphics_dyn_key = None;
        self.bound_vertex_buffers.clear();
        self.bound_index_buffer = None;
    }

    /// Currently active dynamic graphics state snapshot in the active command buffer.
    #[must_use]
    pub const fn bound_graphics_dyn(&self) -> Option<&BoundDynamicGraphicsState> {
        self.bound_graphics_dyn.as_ref()
    }

    /// Fast-skip key matching the currently active dynamic graphics state.
    #[must_use]
    pub const fn bound_graphics_dyn_key(
        &self,
    ) -> Option<(u64, bool, vk::PrimitiveTopology, bool, vk::Extent2D)> {
        self.bound_graphics_dyn_key
    }

    /// Update the tracked dynamic graphics state snapshot and fast-skip key.
    pub const fn set_bound_graphics_dyn(
        &mut self,
        dyn_state: &BoundDynamicGraphicsState,
        key: (u64, bool, vk::PrimitiveTopology, bool, vk::Extent2D),
    ) {
        self.bound_graphics_dyn = Some(*dyn_state);
        self.bound_graphics_dyn_key = Some(key);
    }

    /// Returns `true` if `vbs` differs from the currently bound vertex buffers
    /// in `active_slot`, updating the cached snapshot when different.
    pub fn should_bind_vertex_buffers(&mut self, vbs: &[(u32, vk::Buffer, u64)]) -> bool {
        if self.bound_vertex_buffers.as_slice() == vbs {
            return false;
        }
        self.bound_vertex_buffers.clear();
        self.bound_vertex_buffers.extend_from_slice(vbs);
        true
    }

    /// Returns `true` if `(buf, offset, idx_ty)` differs from the currently bound
    /// index buffer in `active_slot`, updating the cached snapshot when different.
    pub fn should_bind_index_buffer(
        &mut self,
        buf: vk::Buffer,
        offset: u64,
        idx_ty: vk::IndexType,
    ) -> bool {
        let entry = Some((buf, offset, idx_ty));
        if self.bound_index_buffer == entry {
            return false;
        }
        self.bound_index_buffer = entry;
        true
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

    /// Clear the tracked bound compute pipeline and descriptor sets (e.g. after
    /// a helper compute pass binds an internal pipeline directly on the command buffer).
    pub const fn clear_bound_compute_pipeline(&mut self) {
        self.bound_compute_pipeline = None;
        self.bound_compute_layout = vk::PipelineLayout::null();
        self.bound_compute_sets = [vk::DescriptorSet::null(); 8];
        self.bound_compute_push0 = (vk::PipelineLayout::null(), 0, 0);
    }

    /// Returns `true` if `set` is the exact `VkDescriptorSet` handle most
    /// recently bound at `(bind_point, set_idx)` in this command buffer, yet
    /// must be rebound because the pipeline layout (or a helper pipeline)
    /// disturbed the set.
    #[must_use]
    pub fn would_rebind_same_handle_after_disturb(
        &self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set_idx: usize,
        set: vk::DescriptorSet,
    ) -> bool {
        let (bound_layout, bound_sets, last_vk) = if bind_point == vk::PipelineBindPoint::COMPUTE {
            (
                self.bound_compute_layout,
                &self.bound_compute_sets,
                &self.last_vk_compute_sets,
            )
        } else {
            (
                self.bound_graphics_layout,
                &self.bound_graphics_sets,
                &self.last_vk_graphics_sets,
            )
        };
        let needs_bind =
            bound_layout != layout || set_idx >= bound_sets.len() || bound_sets[set_idx] != set;
        needs_bind && set_idx < last_vk.len() && last_vk[set_idx] == set
    }

    /// Returns `true` if `set` needs to be bound at `(bind_point, layout, set_idx)`,
    /// updating the tracked state, or `false` if the exact set is already bound.
    pub fn should_bind_descriptor_set(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set_idx: usize,
        set: vk::DescriptorSet,
    ) -> bool {
        let (bound_layout, bound_sets, bound_push0, last_vk) =
            if bind_point == vk::PipelineBindPoint::COMPUTE {
                (
                    &mut self.bound_compute_layout,
                    &mut self.bound_compute_sets,
                    &mut self.bound_compute_push0,
                    &mut self.last_vk_compute_sets,
                )
            } else {
                (
                    &mut self.bound_graphics_layout,
                    &mut self.bound_graphics_sets,
                    &mut self.bound_graphics_push0,
                    &mut self.last_vk_graphics_sets,
                )
            };
        if *bound_layout != layout {
            *bound_layout = layout;
            *bound_sets = [vk::DescriptorSet::null(); 8];
            *bound_push0 = (vk::PipelineLayout::null(), 0, 0);
        }
        if set_idx < bound_sets.len() {
            if bound_sets[set_idx] == set {
                return false;
            }
            bound_sets[set_idx] = set;
            last_vk[set_idx] = set;
            if set_idx == 0 {
                *bound_push0 = (vk::PipelineLayout::null(), 0, 0);
            }
        }
        true
    }

    /// Returns `true` if Set 0 push descriptors need to be pushed for
    /// `(bind_point, layout, h1, h2)`, updating layout disturbance and hash state.
    pub fn should_push_descriptor_set0(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        h1: u64,
        h2: u64,
    ) -> bool {
        let (bound_layout, bound_sets, bound_push0) =
            if bind_point == vk::PipelineBindPoint::COMPUTE {
                (
                    &mut self.bound_compute_layout,
                    &mut self.bound_compute_sets,
                    &mut self.bound_compute_push0,
                )
            } else {
                (
                    &mut self.bound_graphics_layout,
                    &mut self.bound_graphics_sets,
                    &mut self.bound_graphics_push0,
                )
            };
        if *bound_layout == layout && *bound_push0 == (layout, h1, h2) {
            return false;
        }
        if *bound_layout == layout {
            bound_sets[0] = vk::DescriptorSet::null();
        } else {
            *bound_layout = layout;
            *bound_sets = [vk::DescriptorSet::null(); 8];
        }
        *bound_push0 = (layout, h1, h2);
        true
    }

    /// Non-blockingly poll signaled in-flight fences and return the updated
    /// [`Self::retired_submission_id`].
    pub fn reclaim_nonblocking(&mut self, device: &VulkanDevice) -> u64 {
        let _ = self.reclaim(device, false);
        self.retired_submission_id
    }

    /// Reclaim any submitted command buffers whose fences have already signaled;
    /// if `wait_one` is true, blocks on the oldest in-flight fence.
    fn reclaim(&mut self, device: &VulkanDevice, wait_one: bool) -> Result<(), VulkanError> {
        self.reclaim_tagged(device, wait_one, 0)
    }

    /// Reclaim submitted command buffers, attributing any blocking wait to `reason`
    /// (`0=ring, 1=uab, 2=sub, 3=flush, 4=sync`) when `RYUJINX_PERF_PROFILE=1`.
    fn reclaim_tagged(
        &mut self,
        device: &VulkanDevice,
        mut wait_one: bool,
        reason: u8,
    ) -> Result<(), VulkanError> {
        let dev = device.device();
        while let Some(&idx) = self.queued.front() {
            let slot = &self.slots[idx];
            if !slot.in_flight {
                self.queued.pop_front();
                continue;
            }
            let signaled = if wait_one {
                let wait_t0 = ryujinx_common::performance_counter::perf_prof::enabled()
                    .then(std::time::Instant::now);
                // SAFETY: fence belongs to this device and was submitted.
                if let Err(err) = unsafe { dev.wait_for_fences(&[slot.fence], true, u64::MAX) } {
                    static WAIT_LOG_COUNT: std::sync::atomic::AtomicU32 =
                        std::sync::atomic::AtomicU32::new(0);
                    if WAIT_LOG_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 5 {
                        tracing::warn!(
                            ?err,
                            sub_id = slot.submission_id,
                            "Vulkan wait_for_fences failed"
                        );
                    }
                    return Err(err.into());
                }
                if let Some(t0) = wait_t0 {
                    let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    ryujinx_common::performance_counter::perf_prof::record_vk_wait_fence(ns);
                    ryujinx_common::performance_counter::perf_prof::record_vk_wait_reason(
                        reason, ns,
                    );
                }
                wait_one = false;
                true
            } else {
                // SAFETY: fence belongs to this device.
                match unsafe { dev.get_fence_status(slot.fence) } {
                    Ok(v) => v,
                    Err(err) => {
                        static STATUS_LOG_COUNT: std::sync::atomic::AtomicU32 =
                            std::sync::atomic::AtomicU32::new(0);
                        if STATUS_LOG_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 5 {
                            tracing::warn!(
                                ?err,
                                sub_id = slot.submission_id,
                                "Vulkan get_fence_status failed"
                            );
                        }
                        return Err(err.into());
                    }
                }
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
        if slot.has_timestamp && self.ts_query_pool != vk::QueryPool::null() {
            slot.has_timestamp = false;
            let period = f64::from(device.timestamp_period_ns());
            if period > 0.0 {
                let mut ts = [0u64; 2];
                let first_q = u32::try_from(idx * 2).unwrap_or(0);
                // SAFETY: fence for `slot` already signaled, so both queries completed.
                if unsafe {
                    dev.get_query_pool_results(
                        self.ts_query_pool,
                        first_q,
                        &mut ts,
                        vk::QueryResultFlags::TYPE_64,
                    )
                }
                .is_ok()
                    && ts[1] >= ts[0]
                {
                    #[allow(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        clippy::cast_precision_loss
                    )]
                    let ns = ((ts[1] - ts[0]) as f64 * period) as u64;
                    ryujinx_common::performance_counter::perf_prof::record_vk_gpu_busy(ns);
                }
            }
        }
        let finished_sub = slot.submission_id;
        if finished_sub > self.retired_submission_id {
            self.retired_submission_id = finished_sub;
            device.set_retired_submission_id_fast(finished_sub);
        }
        // SAFETY: fence is signaled and not referenced by any submit.
        unsafe { dev.reset_fences(&[slot.fence]) }?;
        if let Some(&first_dp) = slot.descriptor_pools.first() {
            // SAFETY: all command buffers referencing sets from `first_dp` have completed.
            unsafe { dev.reset_descriptor_pool(first_dp, vk::DescriptorPoolResetFlags::empty()) }?;
        }
        // Destroy any overflow standard pools beyond the primary reusable pool
        // so transient spikes do not retain excess descriptor pools across slots.
        for dp in slot
            .descriptor_pools
            .drain(1.min(slot.descriptor_pools.len())..)
        {
            // SAFETY: all command buffers referencing sets from `dp` have completed.
            unsafe { dev.destroy_descriptor_pool(dp, None) };
        }
        slot.active_pool = 0;
        // Destroy `UPDATE_AFTER_BIND` pools on slot retirement (matching C#
        // `DescriptorPoolHolder.DestroyIfDone`): drivers such as Intel Vulkan
        // allocate UAB pools out of a finite device-global bindless heap, so
        // keeping UAB pools permanently alive across all 16 CB slots exhausts
        // and fragments the global heap (`VK_ERROR_FRAGMENTATION`).
        for dp in slot.uab_descriptor_pools.drain(..) {
            // SAFETY: all command buffers referencing sets from `dp` have completed.
            unsafe { dev.destroy_descriptor_pool(dp, None) };
        }
        slot.active_uab_pool = 0;
        slot.uab_reserved_descriptors = 0;
        slot.cached_extra_sets.clear();
        slot.cached_inline_sets.clear();
        slot.cached_inline_sets_alt.clear();
        slot.cmd_count = 0;
        slot.compute_count = 0;
        slot.deferred_byte_weight = 0;
        let deferred = std::mem::take(&mut slot.deferred);
        for res in deferred {
            res.destroy(device);
        }
        self.prune_retired_syncs();
        self.reclaim_retired_persistent_pools(device);
        Ok(())
    }

    /// Destroy any retired persistent descriptor pools whose referencing
    /// submission has completed on the GPU, updating UAB heap accounting.
    fn reclaim_retired_persistent_pools(&mut self, device: &VulkanDevice) {
        let dev = device.device();
        let retired_sub = self.retired_submission_id;
        let mut i = 0;
        while i < self.persistent_retired_pools.len() {
            if self.persistent_retired_pools[i].0 <= retired_sub {
                let (_, dp, uab_res) = self.persistent_retired_pools.swap_remove(i);
                self.persistent_retired_uab_reserved =
                    self.persistent_retired_uab_reserved.saturating_sub(uab_res);
                // SAFETY: all submissions up to `retired_sub` have completed on GPU.
                unsafe { dev.destroy_descriptor_pool(dp, None) };
            } else {
                i += 1;
            }
        }
    }

    /// Flush a deferred compute-to-graphics/transfer post-barrier if one or
    /// more compute dispatches ran since the last non-compute command.
    pub fn flush_compute_post_barrier(&mut self, device: &VulkanDevice) {
        if !self.pending_compute_post_barrier {
            return;
        }
        self.pending_compute_post_barrier = false;
        if let Some(idx) = self.active_slot {
            let cmd = self.slots[idx].cmd;
            let post_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::UNIFORM_READ
                        | vk::AccessFlags::VERTEX_ATTRIBUTE_READ
                        | vk::AccessFlags::INDEX_READ
                        | vk::AccessFlags::INDIRECT_COMMAND_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                        | vk::AccessFlags::TRANSFER_READ
                        | vk::AccessFlags::TRANSFER_WRITE,
                );
            let dst_stages = vk::PipelineStageFlags::ALL_GRAPHICS
                | vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::TRANSFER
                | vk::PipelineStageFlags::DRAW_INDIRECT;
            // SAFETY: `cmd` is recording outside any render pass (`pending_compute_post_barrier`
            // is only set after compute dispatches and flushed before `begin_render_pass`).
            unsafe {
                device.device().cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    dst_stages,
                    vk::DependencyFlags::empty(),
                    &[post_barrier],
                    &[],
                    &[],
                );
            }
        }
    }

    /// Record that a compute dispatch just ran on the active command buffer so
    /// subsequent compute dispatches can elide the full graphics/transfer drain.
    #[inline]
    pub const fn mark_compute_dispatched(&mut self) {
        self.pending_compute_post_barrier = true;
    }

    /// Ensure there is an active recording command buffer for a compute
    /// dispatch: flushes any pending buffer upload batch, but preserves
    /// `pending_compute_post_barrier` and returns it as `had_prev_compute` so
    /// back-to-back compute passes emit only a narrow `COMPUTE -> COMPUTE`
    /// barrier instead of draining all graphics/transfer stages.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if renting, resetting, or beginning the command buffer fails.
    pub fn ensure_recording_for_compute(
        &mut self,
        device: &VulkanDevice,
    ) -> Result<(usize, vk::CommandBuffer, bool), VulkanError> {
        let (idx, cmd) = self.ensure_recording_raw(device)?;
        let flushed_buf = self.in_buffer_upload_batch;
        if flushed_buf {
            self.flush_buffer_upload_barrier(device);
        }
        let had_prev_compute = self.pending_compute_post_barrier && !flushed_buf;
        Ok((idx, cmd, had_prev_compute))
    }

    /// Flush the single coalesced `TRANSFER -> stages` post-barrier if one or
    /// more batched GPU buffer uploads were recorded outside a render pass.
    pub fn flush_buffer_upload_barrier(&mut self, device: &VulkanDevice) {
        if !self.in_buffer_upload_batch {
            return;
        }
        self.in_buffer_upload_batch = false;
        self.pending_upload_ranges.clear();
        let stages = self.buffer_upload_stages;
        self.buffer_upload_stages = vk::PipelineStageFlags::empty();
        if let Some(idx) = self.active_slot {
            let cmd = self.slots[idx].cmd;
            let mem_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
            // SAFETY: `cmd` is recording outside any render pass (`in_buffer_upload_batch`
            // is only entered after `end_render_pass` and flushed before `begin_render_pass`).
            unsafe {
                device.device().cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    stages,
                    vk::DependencyFlags::empty(),
                    &[mem_barrier],
                    &[],
                    &[],
                );
            }
            if ryujinx_common::performance_counter::perf_prof::enabled() {
                ryujinx_common::performance_counter::perf_prof::record_vk_barrier_buf();
            }
        }
    }

    /// Enter (or continue) a batched GPU buffer upload on the active command
    /// buffer, coalescing consecutive pre/post pipeline barriers across multiple
    /// `vkCmdUpdateBuffer` / staging `vkCmdCopyBuffer` writes.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if renting/resetting/beginning the command buffer fails.
    pub fn begin_buffer_upload_in_batch(
        &mut self,
        device: &VulkanDevice,
        dst: vk::Buffer,
        offset: u64,
        len: u64,
        stages: vk::PipelineStageFlags,
    ) -> Result<(usize, vk::CommandBuffer), VulkanError> {
        self.end_render_pass_reason(device, 1);
        let (idx, cmd) = self.ensure_recording_raw(device)?;
        self.flush_compute_post_barrier(device);
        let end = offset.saturating_add(len);
        if self.in_buffer_upload_batch {
            self.buffer_upload_stages |= stages;
            let overlaps = self.pending_upload_ranges.len() >= 256
                || self
                    .pending_upload_ranges
                    .iter()
                    .any(|&(b, s, e)| b == dst && offset < e && s < end);
            if overlaps {
                let waw_barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
                // SAFETY: `cmd` is recording outside a render pass.
                unsafe {
                    device.device().cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[waw_barrier],
                        &[],
                        &[],
                    );
                }
                self.pending_upload_ranges.clear();
            }
        } else {
            let pre_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
            // SAFETY: `cmd` is recording outside a render pass.
            unsafe {
                device.device().cmd_pipeline_barrier(
                    cmd,
                    stages,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[pre_barrier],
                    &[],
                    &[],
                );
            }
            self.in_buffer_upload_batch = true;
            self.buffer_upload_stages = stages;
            self.pending_upload_ranges.clear();
        }
        self.pending_upload_ranges.push((dst, offset, end));
        self.gpu_dirty_since_full_barrier = true;
        self.gpu_dirty_since_tex_barrier = true;
        Ok((idx, cmd))
    }

    /// Ensure there is an active recording command buffer and return
    /// `(slot_index, command_buffer)`, flushing any pending batched buffer
    /// upload post-barrier first so all subsequent draws/transfers/computes
    /// observe the uploaded data, and marking GPU work dirty for subsequent
    /// barriers.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if renting/resetting/beginning fails.
    pub fn ensure_recording(
        &mut self,
        device: &VulkanDevice,
    ) -> Result<(usize, vk::CommandBuffer), VulkanError> {
        let pair = self.ensure_recording_raw(device)?;
        self.flush_buffer_upload_barrier(device);
        self.flush_compute_post_barrier(device);
        self.gpu_dirty_since_full_barrier = true;
        self.gpu_dirty_since_tex_barrier = true;
        Ok(pair)
    }

    /// Variant of [`Self::ensure_recording`] used by `barrier()` / `texture_barrier()`
    /// so emitting a barrier does not immediately re-mark the command buffer dirty.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if renting/resetting/beginning fails.
    pub fn ensure_recording_for_barrier(
        &mut self,
        device: &VulkanDevice,
    ) -> Result<(usize, vk::CommandBuffer), VulkanError> {
        let pair = self.ensure_recording_raw(device)?;
        self.flush_buffer_upload_barrier(device);
        self.flush_compute_post_barrier(device);
        Ok(pair)
    }

    /// Variant of [`Self::ensure_recording_for_barrier`] when the caller is
    /// immediately emitting a full `ALL_GRAPHICS | COMPUTE_SHADER | TRANSFER`
    /// (`MEMORY_WRITE -> MEMORY_READ | MEMORY_WRITE`) superset barrier,
    /// subsuming any pending narrow buffer-upload or compute post-barriers
    /// without emitting duplicate GPU pipeline stalls.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if renting, resetting, or beginning the command buffer fails.
    pub fn ensure_recording_for_superset_barrier(
        &mut self,
        device: &VulkanDevice,
    ) -> Result<(usize, vk::CommandBuffer), VulkanError> {
        let pair = self.ensure_recording_raw(device)?;
        self.in_buffer_upload_batch = false;
        self.pending_upload_ranges.clear();
        self.buffer_upload_stages = vk::PipelineStageFlags::empty();
        self.pending_compute_post_barrier = false;
        Ok(pair)
    }

    /// Internal command-buffer acquisition that does not flush an active buffer
    /// upload batch.
    fn ensure_recording_raw(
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
        if self.ts_query_pool != vk::QueryPool::null() {
            let first_q = u32::try_from(idx * 2).unwrap_or(0);
            // SAFETY: `cmd` just began outside any render pass; queries `[first_q..first_q+2]` belong to idle `slot`.
            unsafe {
                dev.cmd_reset_query_pool(cmd, self.ts_query_pool, first_q, 2);
                dev.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    self.ts_query_pool,
                    first_q,
                );
            }
            self.slots[idx].has_timestamp = true;
        }

        self.slots[idx].in_use = true;
        self.slots[idx].submission_id = self.current_submission_id;
        self.slots[idx].cmd_count = 0;
        self.slots[idx].compute_count = 0;
        self.active_slot = Some(idx);
        self.active_render_pass = None;
        self.bound_graphics_pipeline = None;
        self.bound_graphics_layout = vk::PipelineLayout::null();
        self.bound_graphics_sets = [vk::DescriptorSet::null(); 8];
        self.last_vk_graphics_sets = [vk::DescriptorSet::null(); 8];
        self.bound_graphics_push0 = (vk::PipelineLayout::null(), 0, 0);
        self.bound_graphics_dyn = None;
        self.bound_graphics_dyn_key = None;
        self.bound_vertex_buffers.clear();
        self.bound_index_buffer = None;
        self.bound_compute_pipeline = None;
        self.bound_compute_layout = vk::PipelineLayout::null();
        self.bound_compute_sets = [vk::DescriptorSet::null(); 8];
        self.last_vk_compute_sets = [vk::DescriptorSet::null(); 8];
        self.bound_compute_push0 = (vk::PipelineLayout::null(), 0, 0);
        self.gpu_dirty_since_full_barrier = false;
        self.gpu_dirty_since_tex_barrier = false;
        Ok((idx, cmd))
    }

    /// Returns `true` if the active command buffer has recorded GPU work since
    /// the last full barrier (clearing both full and texture barrier dirty flags).
    /// Returns `false` when no command buffer is open or no GPU writes occurred
    /// since the last full barrier, coalescing redundant back-to-back barriers.
    #[inline]
    pub const fn consume_full_barrier_needed(&mut self) -> bool {
        if self.active_slot.is_none() {
            return false;
        }
        let needed = self.gpu_dirty_since_full_barrier
            || self.pending_compute_post_barrier
            || self.in_buffer_upload_batch;
        self.gpu_dirty_since_full_barrier = false;
        self.gpu_dirty_since_tex_barrier = false;
        needed
    }

    /// Returns `true` if the active command buffer has recorded GPU work since
    /// the last full or texture barrier. Non-tiled barriers clear
    /// `gpu_dirty_since_tex_barrier`; `BY_REGION` tiled barriers leave full
    /// barrier tracking intact while still coalescing duplicate tiled barriers
    /// with no intervening GPU work.
    #[inline]
    pub const fn consume_tex_barrier_needed(&mut self, tiled: bool) -> bool {
        if self.active_slot.is_none() {
            return false;
        }
        let needed = self.gpu_dirty_since_tex_barrier
            || self.pending_compute_post_barrier
            || self.in_buffer_upload_batch;
        if !tiled {
            self.gpu_dirty_since_tex_barrier = false;
        }
        needed
    }

    /// Record a barrier command against the active slot's command count without
    /// re-marking the command buffer dirty for subsequent back-to-back barriers.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if an auto-flush fails.
    pub fn note_barrier_command(&mut self, device: &VulkanDevice) -> Result<(), VulkanError> {
        self.note_command_inner(device, 0, false)
    }

    /// Returns the currently recording command buffer if a render pass is open.
    #[inline]
    #[must_use]
    pub fn active_cmd_in_render_pass(&self) -> Option<vk::CommandBuffer> {
        self.active_render_pass?;
        self.active_slot.map(|idx| self.slots[idx].cmd)
    }

    /// End the currently open render pass (if any) without flushing the command
    /// buffer, automatically draining any deferred mid-pass buffer mirror copies
    /// into their canonical `VkBuffer`s in one coalesced transfer batch.
    pub fn end_render_pass(&mut self, device: &VulkanDevice) {
        self.end_render_pass_reason(device, 10);
    }

    /// Execute any deferred `LOAD_OP_CLEAR` as a standalone begin+end render pass
    /// so clears with no subsequent draws on the same framebuffer are never lost.
    pub fn flush_pending_clear(&mut self, device: &VulkanDevice) {
        let Some(pc) = self.pending_clear.take() else {
            return;
        };
        let Ok(rp) = device
            .rp_cache()
            .get_or_create_render_pass(device.device(), pc.rp_key)
        else {
            return;
        };
        let Ok((_, cmd)) = self.ensure_recording(device) else {
            return;
        };
        let (packed, count) = pc.pack_clear_values();
        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(rp)
            .framebuffer(pc.framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: pc.extent,
            })
            .clear_values(&packed[..count]);
        let dev = device.device();
        // SAFETY: `cmd` is recording outside a render pass; `rp` and `framebuffer` are live.
        unsafe {
            dev.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
            dev.cmd_end_render_pass(cmd);
        }
        self.gpu_dirty_since_full_barrier = true;
        self.gpu_dirty_since_tex_barrier = true;
        if ryujinx_common::performance_counter::perf_prof::enabled() {
            ryujinx_common::performance_counter::perf_prof::record_vk_rp_begin();
            ryujinx_common::performance_counter::perf_prof::record_vk_rp_end();
            ryujinx_common::performance_counter::perf_prof::record_vk_rp_fast_clear();
        }
    }

    /// Queue a full-target color or depth/stencil clear for `LOAD_OP_CLEAR`
    /// coalescing when no render pass is currently open on `framebuffer`.
    ///
    /// Returns `true` if the clear was queued/coalesced (caller does NOT need to
    /// emit `vkCmdClearAttachments`), or `false` if a render pass is already open
    /// on the same framebuffer (caller should emit `vkCmdClearAttachments`).
    #[allow(clippy::too_many_arguments)]
    pub fn queue_render_pass_clear(
        &mut self,
        device: &VulkanDevice,
        rp_key: RenderPassKey,
        framebuffer: vk::Framebuffer,
        extent: vk::Extent2D,
        clear_bit_mask: u16,
        color_slot: Option<(usize, vk::ClearValue)>,
        ds_clear: Option<(bool, f32, bool, u32)>,
    ) -> bool {
        if let Some(active) = self.active_render_pass {
            if active.framebuffer == framebuffer
                && active.extent == extent
                && active.rp_key.compatible_key() == rp_key.compatible_key()
            {
                return false;
            }
            self.end_render_pass_reason(device, 0);
        }
        let compat = rp_key.compatible_key();
        let can_coalesce = self.pending_clear.as_ref().is_some_and(|pc| {
            pc.framebuffer == framebuffer
                && pc.extent == extent
                && pc.rp_key.compatible_key() == compat
        });
        if !can_coalesce {
            self.flush_pending_clear(device);
            self.pending_clear = Some(PendingRenderPassClear {
                rp_key: compat,
                framebuffer,
                extent,
                clear_values: [vk::ClearValue::default(); MAX_COLOR_ATTACHMENTS + 1],
            });
        }
        if let Some(pc) = self.pending_clear.as_mut() {
            pc.rp_key.clear_mask |= clear_bit_mask;
            if let Some((slot, val)) = color_slot {
                if slot < MAX_COLOR_ATTACHMENTS {
                    pc.clear_values[slot] = val;
                }
            }
            if let Some((set_d, d_val, set_s, s_val)) = ds_clear {
                // SAFETY: `depth_stencil` is always valid to read/write in the DS slot.
                let mut ds = unsafe { pc.clear_values[MAX_COLOR_ATTACHMENTS].depth_stencil };
                if set_d {
                    ds.depth = d_val;
                }
                if set_s {
                    ds.stencil = s_val;
                }
                pc.clear_values[MAX_COLOR_ATTACHMENTS] = vk::ClearValue { depth_stencil: ds };
            }
        }
        true
    }

    /// Reason-tagged variant of [`Self::end_render_pass`]
    /// (`0=rt, 1=buf, 2=cond, 3=comp, 4=batched, 5=mirror, 6=query, 7=tex_up, 8=buf_cp, 9=flush, 10=other`).
    pub fn end_render_pass_reason(&mut self, device: &VulkanDevice, reason: u8) {
        if self.pending_clear.is_some() {
            self.flush_pending_clear(device);
        }
        if let Some(active) = self.active_render_pass.take() {
            self.bound_graphics_push0 = (vk::PipelineLayout::null(), 0, 0);
            if let Some(idx) = self.active_slot {
                let cmd = self.slots[idx].cmd;
                if active.rp_key.general_subpass_mask != 0 {
                    // Order prior fragment shader reads of feedback-loop attachments
                    // before `vkCmdEndRenderPass` executes `STORE_OP_STORE` (prevents
                    // `SYNC-HAZARD-WRITE-AFTER-READ` on depth/color attachments).
                    // SAFETY: `cmd` is inside subpass 0 whose `dep_self` covers
                    // `ALL_GRAPHICS -> ALL_GRAPHICS` with `DependencyFlags::empty()`.
                    unsafe {
                        device.device().cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::FRAGMENT_SHADER,
                            vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
                                | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &[],
                        );
                    }
                }
                // SAFETY: `cmd` has an active render pass started by `begin_render_pass`.
                unsafe { device.device().cmd_end_render_pass(cmd) };
                if ryujinx_common::performance_counter::perf_prof::enabled() {
                    ryujinx_common::performance_counter::perf_prof::record_vk_rp_end();
                    ryujinx_common::performance_counter::perf_prof::record_vk_rpe_reason(reason);
                }
            }
        }
        self.flush_pending_occ_copies(device);
        if !self.deferred_mirror_copies.is_empty() {
            let copies = std::mem::take(&mut self.deferred_mirror_copies);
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
            let dev = device.device();
            for (src_buf, src_off, dst_buf, dst_off, len) in copies {
                if let Ok((_, cmd)) =
                    self.begin_buffer_upload_in_batch(device, dst_buf, dst_off, len, stages)
                {
                    let region = vk::BufferCopy::default()
                        .src_offset(src_off)
                        .dst_offset(dst_off)
                        .size(len);
                    // SAFETY: `cmd` is recording outside a render pass with batch
                    // pre-barrier emitted; `src_buf` stays alive until this submission retires.
                    unsafe { dev.cmd_copy_buffer(cmd, src_buf, dst_buf, &[region]) };
                }
            }
            device.bump_mirror_epoch();
            device.set_has_deferred_mirrors(false);
        }
    }

    /// Whether a Vulkan render pass is currently open on the active command buffer.
    #[inline]
    #[must_use]
    pub const fn has_active_render_pass(&self) -> bool {
        self.active_render_pass.is_some()
    }

    /// If a render pass is currently open and `data` fits within the mid-pass
    /// mirror limit (1 MiB), copy `data` into a 256-byte-aligned staging slice
    /// WITHOUT closing the render pass, queueing a deferred `vkCmdCopyBuffer`
    /// back to `dst` at `dst_offset` when the render pass naturally ends.
    ///
    /// Returns `Some((sub_id, staging_buf, staging_off, staging_ptr, mirror_epoch))` on success.
    pub fn try_alloc_mirror_upload(
        &mut self,
        device: &VulkanDevice,
        dst: vk::Buffer,
        dst_offset: u64,
        data: &[u8],
    ) -> Option<(u64, vk::Buffer, u64, *const u8, u64)> {
        if self.active_render_pass.is_none()
            || self.active_slot.is_none()
            || data.is_empty()
            || data.len() > 1_048_576
        {
            return None;
        }
        let (stg_buf, stg_off, dst_ptr) = self.alloc_staging(device, data.len(), 256).ok()??;
        // SAFETY: `alloc_staging` guarantees `dst_ptr` is valid and non-aliasing for `data.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), dst_ptr, data.len());
        }
        let new_len = data.len() as u64;
        let new_end = dst_offset.saturating_add(new_len);
        // Drop any earlier deferred copy completely overwritten by this newer write.
        self.deferred_mirror_copies
            .retain(|&(_, _, d, d_off, d_len)| {
                !(d == dst && dst_offset <= d_off && new_end >= d_off.saturating_add(d_len))
            });
        self.deferred_mirror_copies
            .push((stg_buf, stg_off, dst, dst_offset, new_len));
        device.set_has_deferred_mirrors(true);
        Some((
            self.current_submission_id,
            stg_buf,
            stg_off,
            dst_ptr.cast_const(),
            device.mirror_epoch_fast(),
        ))
    }

    /// Allocate a 256-byte-aligned staging slice for a read-only composite mid-pass
    /// buffer view WITHOUT queueing a deferred copy back to any canonical buffer
    /// (used when compositing a full UBO/VB/IB binding over partial mid-pass mirrors).
    pub fn try_alloc_staging_readonly(
        &mut self,
        device: &VulkanDevice,
        len: usize,
    ) -> Option<(vk::Buffer, u64, *mut u8)> {
        if self.active_render_pass.is_none()
            || self.active_slot.is_none()
            || len == 0
            || len > 262_144
        {
            return None;
        }
        self.alloc_staging(device, len, 256).ok()?
    }

    /// Begin a render pass matching `target` if not already active; if a
    /// different render pass or framebuffer is currently open, ends it first.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if renting a command buffer fails.
    ///
    /// # Panics
    ///
    /// Panics if the internal active-slot invariant is violated.
    pub fn begin_render_pass(
        &mut self,
        device: &VulkanDevice,
        target: ActiveRenderPass,
    ) -> Result<(usize, vk::CommandBuffer), VulkanError> {
        if let Some(active) = self.active_render_pass {
            let same_fb = active.framebuffer == target.framebuffer
                && active.extent == target.extent
                && active.rp_key.compatible_key() == target.rp_key.compatible_key();
            let layout_compatible = (active.rp_key.general_subpass_mask
                & target.rp_key.general_subpass_mask)
                == target.rp_key.general_subpass_mask;
            if same_fb && layout_compatible && target.rp_key.clear_mask == 0 {
                if let Some(idx) = self.active_slot {
                    return Ok((idx, self.slots[idx].cmd));
                }
            }
        }

        // Fuse a matching deferred `LOAD_OP_CLEAR` directly into this render pass
        // begin (zero extra render pass, full Intel Gen12 HiZ / CCS_E fast-clear).
        let matching_clear = self.pending_clear.as_ref().is_some_and(|pc| {
            pc.framebuffer == target.framebuffer
                && pc.extent == target.extent
                && pc.rp_key.compatible_key() == target.rp_key.compatible_key()
        });
        if matching_clear {
            let pc = self.pending_clear.take().expect("checked above");
            let mut combined_key = target.rp_key;
            combined_key.clear_mask |= pc.rp_key.clear_mask;
            let combined_rp = device
                .rp_cache()
                .get_or_create_render_pass(device.device(), combined_key)?;
            let (idx, cmd) = self.ensure_recording(device)?;
            let (packed, count) = pc.pack_clear_values();
            let rp_begin = vk::RenderPassBeginInfo::default()
                .render_pass(combined_rp)
                .framebuffer(target.framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: target.extent,
                })
                .clear_values(&packed[..count]);
            // SAFETY: `cmd` is recording outside a render pass; `combined_rp` and
            // `target.framebuffer` are cached, compatible, and live for this submission.
            unsafe {
                device
                    .device()
                    .cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
            }
            if ryujinx_common::performance_counter::perf_prof::enabled() {
                ryujinx_common::performance_counter::perf_prof::record_vk_rp_begin();
                ryujinx_common::performance_counter::perf_prof::record_vk_rp_fast_clear();
            }
            self.active_render_pass = Some(ActiveRenderPass {
                render_pass: combined_rp,
                rp_key: combined_key,
                framebuffer: target.framebuffer,
                extent: target.extent,
            });
            self.gpu_dirty_since_full_barrier = true;
            self.gpu_dirty_since_tex_barrier = true;
            return Ok((idx, cmd));
        }

        self.end_render_pass_reason(device, 0);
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
        if ryujinx_common::performance_counter::perf_prof::enabled() {
            ryujinx_common::performance_counter::perf_prof::record_vk_rp_begin();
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
        self.note_command_inner(device, 0, true)
    }

    /// Record one compute dispatch with work weight `weight` against the active
    /// slot and flush asynchronously if either the work-weighted compute budget
    /// or total command threshold is reached.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if an auto-flush fails.
    pub fn note_compute_command_weighted(
        &mut self,
        device: &VulkanDevice,
        weight: u32,
    ) -> Result<(), VulkanError> {
        self.note_command_inner(device, weight.max(1), true)
    }

    fn note_command_inner(
        &mut self,
        device: &VulkanDevice,
        compute_weight: u32,
        marks_gpu_dirty: bool,
    ) -> Result<(), VulkanError> {
        if marks_gpu_dirty {
            self.gpu_dirty_since_full_barrier = true;
            self.gpu_dirty_since_tex_barrier = true;
        }
        let uab_slot_cap =
            (device.max_uab_descriptors_in_all_pools().saturating_mul(3) / 4).max(65_536);
        let should_flush = if let Some(idx) = self.active_slot {
            self.slots[idx].cmd_count += 1;
            if compute_weight > 0 {
                self.slots[idx].compute_count =
                    self.slots[idx].compute_count.saturating_add(compute_weight);
            }
            let count = self.slots[idx].cmd_count;
            let comp_weight = self.slots[idx].compute_count;
            let cap_outside =
                count >= MAX_COMMANDS_PER_CB || comp_weight >= MAX_COMPUTE_WORK_WEIGHT_PER_CB;
            (self.active_render_pass.is_none() && cap_outside)
                || count >= MAX_COMMANDS_IN_RENDER_PASS
                || self.slots[idx].uab_reserved_descriptors >= uab_slot_cap
        } else {
            false
        };
        if should_flush {
            self.flush(device)?;
        }
        Ok(())
    }

    /// Total `UPDATE_AFTER_BIND` descriptors currently reserved across all
    /// live pools in all slots plus persistent and retiring Set 4+ pools.
    #[must_use]
    pub fn total_uab_reserved_descriptors(&self) -> u64 {
        self.slots
            .iter()
            .map(|s| s.uab_reserved_descriptors)
            .fold(0u64, u64::saturating_add)
            .saturating_add(self.persistent_extra_uab_reserved)
            .saturating_add(self.persistent_retired_uab_reserved)
    }

    /// Retire a removed [`PersistentExtraSet`], destroying its dedicated pool
    /// immediately if all referencing submissions have already retired on GPU.
    fn retire_persistent_extra_entry(&mut self, device: &VulkanDevice, entry: PersistentExtraSet) {
        self.persistent_extra_uab_reserved = self
            .persistent_extra_uab_reserved
            .saturating_sub(entry.reserved_descs);
        if entry.last_used_sub_id <= self.retired_submission_id {
            // SAFETY: all GPU work referencing `entry.pool` has already retired.
            unsafe { device.device().destroy_descriptor_pool(entry.pool, None) };
        } else {
            self.persistent_retired_uab_reserved = self
                .persistent_retired_uab_reserved
                .saturating_add(entry.reserved_descs);
            self.persistent_retired_pools.push((
                entry.last_used_sub_id,
                entry.pool,
                entry.reserved_descs,
            ));
        }
    }

    /// Evict oldest LRU `persistent_extra_sets` entries to free at least
    /// `min_free_uab` UAB descriptors (or bring set count below `max_entries`).
    /// When `idle_only` is true, evicts only entries whose GPU work already
    /// retired so descriptors return to the global UAB heap with zero stall.
    fn evict_persistent_extra_sets(
        &mut self,
        device: &VulkanDevice,
        min_free_uab: u64,
        max_entries: usize,
        idle_only: bool,
    ) -> bool {
        let mut freed_uab = 0u64;
        let mut evicted_any = false;
        let retired = self.retired_submission_id;
        loop {
            let need_uab = freed_uab < min_free_uab;
            let need_cap = self.persistent_extra_sets.len() > max_entries;
            if !need_uab && !need_cap {
                break;
            }
            let victim_key = self
                .persistent_extra_sets
                .iter()
                .filter(|(_, e)| {
                    (!idle_only || e.last_used_sub_id <= retired)
                        && (!need_uab || e.reserved_descs > 0 || need_cap)
                })
                .min_by_key(|(_, e)| (e.last_used_sub_id, std::cmp::Reverse(e.reserved_descs)))
                .map(|(&k, _)| k);
            let Some(k) = victim_key else {
                break;
            };
            if let Some(entry) = self.persistent_extra_sets.remove(&k) {
                if entry.last_used_sub_id <= retired {
                    freed_uab = freed_uab.saturating_add(entry.reserved_descs);
                }
                self.retire_persistent_extra_entry(device, entry);
                evicted_any = true;
            }
        }
        evicted_any
    }

    /// Ensure sufficient device-global `UPDATE_AFTER_BIND` descriptor heap
    /// headroom before beginning a draw or compute dispatch (must be called
    /// outside an active render pass if a flush is needed).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if flushing or reclaiming in-flight slots fails.
    pub fn ensure_uab_headroom(
        &mut self,
        device: &VulkanDevice,
        needed: u64,
    ) -> Result<(), VulkanError> {
        if needed == 0 {
            return Ok(());
        }
        let max_uab = device.max_uab_descriptors_in_all_pools().max(65_536);
        let safe_cap = (max_uab.saturating_mul(7) / 8).max(65_536);

        // Non-blocking reclaim of already finished submissions first.
        self.reclaim(device, false)?;
        self.reclaim_retired_persistent_pools(device);

        // Evict already-retired LRU persistent Set 4+ entries first (zero GPU stall).
        let total = self.total_uab_reserved_descriptors();
        if total.saturating_add(needed) > safe_cap {
            let excess = total.saturating_add(needed).saturating_sub(safe_cap);
            self.evict_persistent_extra_sets(device, excess, PERSISTENT_EXTRA_MAX_SETS, true);
        }

        // Wait on oldest in-flight submissions first before flushing the active
        // command buffer (so cached Set 4+ bindless sets stay warm when other
        // retired slots free enough room).
        while self.total_uab_reserved_descriptors().saturating_add(needed) > safe_cap
            && !self.queued.is_empty()
        {
            self.reclaim_tagged(device, true, 1)?;
            let cur = self.total_uab_reserved_descriptors();
            if cur.saturating_add(needed) > safe_cap {
                let excess = cur.saturating_add(needed).saturating_sub(safe_cap);
                self.evict_persistent_extra_sets(device, excess, PERSISTENT_EXTRA_MAX_SETS, true);
            }
        }

        // If still over cap, evict non-idle persistent Set 4+ entries and flush.
        let total = self.total_uab_reserved_descriptors();
        if total.saturating_add(needed) > safe_cap {
            let excess = total.saturating_add(needed).saturating_sub(safe_cap);
            self.evict_persistent_extra_sets(device, excess, PERSISTENT_EXTRA_MAX_SETS, false);
            if self.active_slot.is_some()
                && self.total_uab_reserved_descriptors().saturating_add(needed) > safe_cap
            {
                self.flush(device)?;
            }
            while self.total_uab_reserved_descriptors().saturating_add(needed) > safe_cap
                && !self.queued.is_empty()
            {
                self.reclaim_tagged(device, true, 1)?;
            }
            self.reclaim_retired_persistent_pools(device);
        }
        Ok(())
    }

    /// Read-only check whether a valid cross-frame Set 4+ descriptor set is
    /// already cached for `(layout, arr_id, arr_ver, var_count)`.
    #[must_use]
    pub fn has_persistent_extra_set(
        &self,
        layout: vk::DescriptorSetLayout,
        arr_id: u64,
        arr_ver: u64,
        var_count: Option<u32>,
    ) -> bool {
        self.persistent_extra_sets
            .get(&(layout, arr_id))
            .is_some_and(|e| e.version == arr_ver && e.var_count == var_count)
    }

    /// Look up a cached cross-frame Set 4+ bindless descriptor set, bumping its
    /// `last_used_sub_id` on hit so LRU eviction keeps active arrays resident.
    pub fn get_persistent_extra_set(
        &mut self,
        layout: vk::DescriptorSetLayout,
        arr_id: u64,
        arr_ver: u64,
        var_count: Option<u32>,
    ) -> Option<vk::DescriptorSet> {
        let entry = self.persistent_extra_sets.get_mut(&(layout, arr_id))?;
        if entry.version == arr_ver && entry.var_count == var_count {
            if self.current_submission_id > entry.last_used_sub_id {
                entry.last_used_sub_id = self.current_submission_id;
            }
            Some(entry.set)
        } else {
            None
        }
    }

    /// Record every live non-dummy Vulkan image view, sampler, and texel buffer
    /// view embedded into a newly populated Set 4+ persistent descriptor set so
    /// `defer_drop` evicts ONLY the specific Set 4+ entries referencing a retired
    /// handle (skipping permanent device dummy handles to avoid O(N^2) scans).
    pub fn record_persistent_extra_refs(
        &mut self,
        device: &VulkanDevice,
        key: (vk::DescriptorSetLayout, u64, u64),
        img_infos: &[vk::DescriptorImageInfo],
        texel_views: &[vk::BufferView],
    ) {
        #[inline]
        fn push_extra_ref(map: &mut ExtraRefMap, raw: u64, key: ExtraSetRefKey) {
            let entry = map.entry(raw).or_default();
            if entry.last().copied() != Some(key) {
                entry.push(key);
            }
        }
        let dummy_sampler = device.dummy_sampler();
        let dummy_bv = device.dummy_buffer_view();
        for info in img_infos {
            if !device.is_dummy_image_view(info.image_view) {
                push_extra_ref(
                    &mut self.persistent_extra_ref_img_views,
                    info.image_view.as_raw(),
                    key,
                );
            }
            if info.sampler != vk::Sampler::null() && info.sampler != dummy_sampler {
                push_extra_ref(
                    &mut self.persistent_extra_ref_samplers,
                    info.sampler.as_raw(),
                    key,
                );
            }
        }
        for &bv in texel_views {
            if bv != vk::BufferView::null() && bv != dummy_bv {
                push_extra_ref(&mut self.persistent_extra_ref_buf_views, bv.as_raw(), key);
            }
        }
    }

    /// Allocate a dedicated 1-set pool and descriptor set for a Set 4+ bindless
    /// array and register it in `persistent_extra_sets` so subsequent command
    /// buffers and frames reuse it with zero pool creation or descriptor writes.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if pool creation or descriptor allocation fails.
    #[allow(clippy::too_many_arguments)]
    pub fn allocate_persistent_extra_set(
        &mut self,
        device: &VulkanDevice,
        layout: vk::DescriptorSetLayout,
        arr_id: u64,
        arr_ver: u64,
        min_descriptors: u32,
        update_after_bind: bool,
        required_counts: &[(vk::DescriptorType, u32)],
        variable_count: Option<u32>,
    ) -> Result<vk::DescriptorSet, VulkanError> {
        let (slot_idx, _) = self.ensure_recording(device)?;
        // Retire any stale entry for the same `(layout, arr_id)` first.
        if let Some(old) = self.persistent_extra_sets.remove(&(layout, arr_id)) {
            self.retire_persistent_extra_entry(device, old);
        }
        self.reclaim_retired_persistent_pools(device);

        // Enforce entry count & UAB budget caps (50% of device UAB heap) via LRU.
        if self.persistent_extra_sets.len() >= PERSISTENT_EXTRA_MAX_SETS {
            self.evict_persistent_extra_sets(device, 0, PERSISTENT_EXTRA_MAX_SETS - 1, true);
            if self.persistent_extra_sets.len() >= PERSISTENT_EXTRA_MAX_SETS {
                self.evict_persistent_extra_sets(device, 0, PERSISTENT_EXTRA_MAX_SETS - 1, false);
            }
        }
        if update_after_bind {
            let est: u64 = required_counts
                .iter()
                .map(|&(_, c)| u64::from(c.max(1)))
                .fold(0u64, u64::saturating_add)
                .max(u64::from(min_descriptors));
            let extra_cap = (device.max_uab_descriptors_in_all_pools() / 2).max(65_536);
            if self.persistent_extra_uab_reserved.saturating_add(est) > extra_cap {
                let excess = self
                    .persistent_extra_uab_reserved
                    .saturating_add(est)
                    .saturating_sub(extra_cap);
                self.evict_persistent_extra_sets(device, excess, PERSISTENT_EXTRA_MAX_SETS, true);
                if self.persistent_extra_uab_reserved.saturating_add(est) > extra_cap {
                    let excess2 = self
                        .persistent_extra_uab_reserved
                        .saturating_add(est)
                        .saturating_sub(extra_cap);
                    self.evict_persistent_extra_sets(
                        device,
                        excess2,
                        PERSISTENT_EXTRA_MAX_SETS,
                        false,
                    );
                }
            }
        }

        let dev = device.device();
        let layouts = [layout];
        let var_counts = [variable_count.unwrap_or(0)];
        let mut exact_single = true;
        loop {
            match create_descriptor_pool(
                dev,
                min_descriptors,
                update_after_bind,
                required_counts,
                true,
            ) {
                Ok((dp, raw_reserved)) => {
                    let mut var_count_info =
                        vk::DescriptorSetVariableDescriptorCountAllocateInfo::default()
                            .descriptor_counts(&var_counts);
                    let mut alloc_info = vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(dp)
                        .set_layouts(&layouts);
                    if variable_count.is_some() {
                        alloc_info = alloc_info.push_next(&mut var_count_info);
                    }
                    // SAFETY: `dp` belongs to this device and `layout` is live.
                    match unsafe { dev.allocate_descriptor_sets(&alloc_info) } {
                        Ok(sets) => {
                            let set = sets[0];
                            let uab_res = if update_after_bind { raw_reserved } else { 0 };
                            self.persistent_extra_uab_reserved =
                                self.persistent_extra_uab_reserved.saturating_add(uab_res);
                            self.persistent_extra_sets.insert(
                                (layout, arr_id),
                                PersistentExtraSet {
                                    version: arr_ver,
                                    var_count: variable_count,
                                    pool: dp,
                                    set,
                                    reserved_descs: uab_res,
                                    last_used_sub_id: self.current_submission_id,
                                },
                            );
                            return Ok(set);
                        }
                        Err(
                            e @ (vk::Result::ERROR_OUT_OF_POOL_MEMORY
                            | vk::Result::ERROR_FRAGMENTED_POOL
                            | vk::Result::ERROR_FRAGMENTATION),
                        ) => {
                            // SAFETY: `dp` has zero allocated sets and is unused.
                            unsafe { dev.destroy_descriptor_pool(dp, None) };
                            if !self.recover_descriptor_heap(
                                device,
                                slot_idx,
                                update_after_bind,
                                &mut exact_single,
                            )? {
                                return Err(e.into());
                            }
                        }
                        Err(e) => {
                            // SAFETY: `dp` has zero allocated sets and is unused.
                            unsafe { dev.destroy_descriptor_pool(dp, None) };
                            return Err(e.into());
                        }
                    }
                }
                Err(VulkanError::Vk(
                    e @ (vk::Result::ERROR_OUT_OF_POOL_MEMORY
                    | vk::Result::ERROR_FRAGMENTED_POOL
                    | vk::Result::ERROR_FRAGMENTATION),
                )) => {
                    if !self.recover_descriptor_heap(
                        device,
                        slot_idx,
                        update_after_bind,
                        &mut exact_single,
                    )? {
                        return Err(VulkanError::Vk(e));
                    }
                }
                Err(e) => return Err(e),
            }
        }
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

    /// Look up a content-hashed Set 0..3 descriptor set cached in the currently
    /// recording command buffer slot.
    #[must_use]
    pub fn get_cached_inline_set(
        &self,
        key: (vk::DescriptorSetLayout, u64, u64),
    ) -> Option<vk::DescriptorSet> {
        let idx = self.active_slot?;
        self.slots[idx].cached_inline_sets.get(&key).copied()
    }

    /// Record a content-hashed Set 0..3 descriptor set in the active slot's cache.
    pub fn insert_cached_inline_set(
        &mut self,
        key: (vk::DescriptorSetLayout, u64, u64),
        set: vk::DescriptorSet,
    ) {
        if let Some(idx) = self.active_slot {
            self.slots[idx].cached_inline_sets.insert(key, set);
        }
    }

    /// Look up the alternate ping-pong slot for a per-CB cached inline set.
    #[must_use]
    pub fn get_cached_inline_set_alt(
        &self,
        key: (vk::DescriptorSetLayout, u64, u64),
    ) -> Option<vk::DescriptorSet> {
        let idx = self.active_slot?;
        self.slots[idx].cached_inline_sets_alt.get(&key).copied()
    }

    /// Record an alternate ping-pong slot for a per-CB cached inline set.
    pub fn insert_cached_inline_set_alt(
        &mut self,
        key: (vk::DescriptorSetLayout, u64, u64),
        set: vk::DescriptorSet,
    ) {
        if let Some(idx) = self.active_slot {
            self.slots[idx].cached_inline_sets_alt.insert(key, set);
        }
    }

    /// Catch whole-registry `BufferRegistry::clear` (which destroys buffers
    /// outside `defer_drop`) when any persistent Set 1 buffer entries exist.
    #[inline]
    pub fn sync_persistent_buf_delete_gen(&mut self, buf_delete_gen: u64) {
        if self.persistent_buf_delete_gen == buf_delete_gen {
            return;
        }
        if !self.persistent_ref_buffers.is_empty() {
            self.retire_persistent_descriptor_pools();
        }
        self.persistent_buf_delete_gen = buf_delete_gen;
    }

    /// Clear `persistent_sets` and move all live persistent pools onto the
    /// fence-tracked retirement queue.
    fn retire_persistent_descriptor_pools(&mut self) {
        if *DESC_DIAG_ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some()) {
            DESC_PERS_RETIRE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.persistent_sets.clear();
        self.persistent_sets_alt.clear();
        self.persistent_ref_img_views.clear();
        self.persistent_ref_buf_views.clear();
        self.persistent_ref_samplers.clear();
        self.persistent_ref_buffers.clear();
        self.persistent_allocated_count = 0;
        if !self.persistent_pools.is_empty() {
            let retire_sub = if self.active_slot.is_some() {
                self.current_submission_id
            } else {
                self.current_submission_id.saturating_sub(1)
            };
            for dp in self.persistent_pools.drain(..) {
                self.persistent_retired_pools.push((retire_sub, dp, 0));
            }
        }
        self.persistent_active_pool = 0;
    }

    /// Record every live non-dummy Vulkan handle embedded into a newly cached
    /// persistent set so `defer_drop` evicts ONLY the entries referencing a
    /// retired handle instead of flushing the entire persistent cache.
    pub fn record_persistent_refs(
        &mut self,
        device: &VulkanDevice,
        key: DescSetKey,
        img_infos: &[vk::DescriptorImageInfo],
        texel_views: &[vk::BufferView],
        buf_infos: &[vk::DescriptorBufferInfo],
    ) {
        #[inline]
        fn push_ref(map: &mut FastU64KeyMap, raw: u64, key: DescSetKey) {
            let entry = map.entry(raw).or_default();
            if entry.last().copied() != Some(key) {
                entry.push(key);
            }
        }
        let dummy_sampler = device.dummy_sampler();
        let dummy_bv = device.dummy_buffer_view();
        let dummy_buf = device.dummy_buffer();
        for info in img_infos {
            if !device.is_dummy_image_view(info.image_view) {
                push_ref(
                    &mut self.persistent_ref_img_views,
                    info.image_view.as_raw(),
                    key,
                );
            }
            if info.sampler != vk::Sampler::null() && info.sampler != dummy_sampler {
                push_ref(
                    &mut self.persistent_ref_samplers,
                    info.sampler.as_raw(),
                    key,
                );
            }
        }
        for &bv in texel_views {
            if bv != vk::BufferView::null() && bv != dummy_bv {
                push_ref(&mut self.persistent_ref_buf_views, bv.as_raw(), key);
            }
        }
        for info in buf_infos {
            if info.buffer != vk::Buffer::null() && info.buffer != dummy_buf {
                push_ref(&mut self.persistent_ref_buffers, info.buffer.as_raw(), key);
            }
        }
    }

    /// Look up a cached cross-frame Set 1/2/3 descriptor set.
    #[inline]
    #[must_use]
    pub fn get_persistent_set(
        &self,
        key: (vk::DescriptorSetLayout, u64, u64),
    ) -> Option<vk::DescriptorSet> {
        self.persistent_sets.get(&key).copied()
    }

    /// Insert a populated Set 1/2/3 descriptor set into the cross-frame cache.
    #[inline]
    pub fn insert_persistent_set(
        &mut self,
        key: (vk::DescriptorSetLayout, u64, u64),
        set: vk::DescriptorSet,
    ) {
        self.persistent_sets.insert(key, set);
    }

    /// Look up the alternate ping-pong slot for a cross-frame Set 1/2/3 set.
    #[inline]
    #[must_use]
    pub fn get_persistent_set_alt(
        &self,
        key: (vk::DescriptorSetLayout, u64, u64),
    ) -> Option<vk::DescriptorSet> {
        self.persistent_sets_alt.get(&key).copied()
    }

    /// Insert a populated alternate ping-pong Set 1/2/3 descriptor set.
    #[inline]
    pub fn insert_persistent_set_alt(
        &mut self,
        key: (vk::DescriptorSetLayout, u64, u64),
        set: vk::DescriptorSet,
    ) {
        self.persistent_sets_alt.insert(key, set);
    }

    /// Allocate a descriptor set from the cross-frame persistent pool chain.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if pool creation or allocation fails.
    pub fn allocate_persistent_descriptor_set(
        &mut self,
        device: &VulkanDevice,
        layout: vk::DescriptorSetLayout,
        min_descriptors: u32,
        required_counts: &[(vk::DescriptorType, u32)],
    ) -> Result<vk::DescriptorSet, VulkanError> {
        if self.persistent_allocated_count >= PERSISTENT_MAX_SETS {
            self.retire_persistent_descriptor_pools();
        }
        let dev = device.device();
        let layouts = [layout];
        while let Some(&dp) = self.persistent_pools.get(self.persistent_active_pool) {
            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(dp)
                .set_layouts(&layouts);
            // SAFETY: `dp` belongs to this device and `layout` is live.
            match unsafe { dev.allocate_descriptor_sets(&alloc_info) } {
                Ok(sets) => {
                    self.persistent_allocated_count += 1;
                    return Ok(sets[0]);
                }
                Err(
                    vk::Result::ERROR_OUT_OF_POOL_MEMORY
                    | vk::Result::ERROR_FRAGMENTED_POOL
                    | vk::Result::ERROR_FRAGMENTATION,
                ) => {
                    self.persistent_active_pool += 1;
                }
                Err(e) => return Err(e.into()),
            }
        }
        let (dp, _) = create_descriptor_pool(dev, min_descriptors, false, required_counts, false)?;
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(dp)
            .set_layouts(&layouts);
        // SAFETY: `dp` belongs to this device and `layout` is live.
        match unsafe { dev.allocate_descriptor_sets(&alloc_info) } {
            Ok(sets) => {
                self.persistent_active_pool = self.persistent_pools.len();
                self.persistent_pools.push(dp);
                self.persistent_allocated_count += 1;
                Ok(sets[0])
            }
            Err(e) => {
                // SAFETY: `dp` has zero allocated sets.
                unsafe { dev.destroy_descriptor_pool(dp, None) };
                Err(e.into())
            }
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
        variable_count: Option<u32>,
    ) -> Result<vk::DescriptorSet, VulkanError> {
        let (slot_idx, _) = self.ensure_recording(device)?;
        let dev = device.device();
        let layouts = [layout];
        let var_counts = [variable_count.unwrap_or(0)];

        // First try any existing pools already attached to the active slot.
        loop {
            let dp = {
                let slot = &self.slots[slot_idx];
                let (pools, active_pool) = if update_after_bind {
                    (&slot.uab_descriptor_pools, slot.active_uab_pool)
                } else {
                    (&slot.descriptor_pools, slot.active_pool)
                };
                pools.get(active_pool).copied()
            };
            let Some(dp) = dp else {
                break;
            };
            let mut var_count_info =
                vk::DescriptorSetVariableDescriptorCountAllocateInfo::default()
                    .descriptor_counts(&var_counts);
            let mut alloc_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(dp)
                .set_layouts(&layouts);
            if variable_count.is_some() {
                alloc_info = alloc_info.push_next(&mut var_count_info);
            }
            // SAFETY: `dp` belongs to this device and `layout` is live.
            match unsafe { dev.allocate_descriptor_sets(&alloc_info) } {
                Ok(sets) => return Ok(sets[0]),
                Err(
                    vk::Result::ERROR_OUT_OF_POOL_MEMORY
                    | vk::Result::ERROR_FRAGMENTED_POOL
                    | vk::Result::ERROR_FRAGMENTATION,
                ) => {
                    let slot = &mut self.slots[slot_idx];
                    if update_after_bind {
                        slot.active_uab_pool += 1;
                    } else {
                        slot.active_pool += 1;
                    }
                }
                Err(e) => return Err(e.into()),
            }
        }

        // No existing pool fit: create a fresh pool sized to `required_counts`.
        // On `UPDATE_AFTER_BIND` heap fragmentation (`VK_ERROR_FRAGMENTATION` /
        // `VK_ERROR_OUT_OF_POOL_MEMORY`), fall back to an exact single-set pool
        // and reclaim retired/in-flight slots to return their UAB pools to the
        // driver's global bindless descriptor heap before retrying.
        let mut exact_single = false;
        loop {
            match create_descriptor_pool(
                dev,
                min_descriptors,
                update_after_bind,
                required_counts,
                exact_single,
            ) {
                Ok((dp, reserved_descs)) => {
                    let mut var_count_info =
                        vk::DescriptorSetVariableDescriptorCountAllocateInfo::default()
                            .descriptor_counts(&var_counts);
                    let mut alloc_info = vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(dp)
                        .set_layouts(&layouts);
                    if variable_count.is_some() {
                        alloc_info = alloc_info.push_next(&mut var_count_info);
                    }
                    // SAFETY: `dp` belongs to this device and `layout` is live.
                    match unsafe { dev.allocate_descriptor_sets(&alloc_info) } {
                        Ok(sets) => {
                            let slot = &mut self.slots[slot_idx];
                            if update_after_bind {
                                slot.active_uab_pool = slot.uab_descriptor_pools.len();
                                slot.uab_descriptor_pools.push(dp);
                                slot.uab_reserved_descriptors =
                                    slot.uab_reserved_descriptors.saturating_add(reserved_descs);
                            } else {
                                slot.active_pool = slot.descriptor_pools.len();
                                slot.descriptor_pools.push(dp);
                            }
                            return Ok(sets[0]);
                        }
                        Err(
                            e @ (vk::Result::ERROR_OUT_OF_POOL_MEMORY
                            | vk::Result::ERROR_FRAGMENTED_POOL
                            | vk::Result::ERROR_FRAGMENTATION),
                        ) => {
                            // Do not leak a freshly created pool that failed allocation.
                            // SAFETY: `dp` has zero allocated sets and is unused.
                            unsafe { dev.destroy_descriptor_pool(dp, None) };
                            if !self.recover_descriptor_heap(
                                device,
                                slot_idx,
                                update_after_bind,
                                &mut exact_single,
                            )? {
                                tracing::warn!(
                                    uab = update_after_bind,
                                    ?e,
                                    "Vulkan allocate_descriptor_sets failed after heap recovery"
                                );
                                return Err(e.into());
                            }
                        }
                        Err(e) => {
                            // SAFETY: `dp` has zero allocated sets and is unused.
                            unsafe { dev.destroy_descriptor_pool(dp, None) };
                            return Err(e.into());
                        }
                    }
                }
                Err(VulkanError::Vk(
                    e @ (vk::Result::ERROR_OUT_OF_POOL_MEMORY
                    | vk::Result::ERROR_FRAGMENTED_POOL
                    | vk::Result::ERROR_FRAGMENTATION),
                )) => {
                    if !self.recover_descriptor_heap(
                        device,
                        slot_idx,
                        update_after_bind,
                        &mut exact_single,
                    )? {
                        tracing::warn!(
                            uab = update_after_bind,
                            ?e,
                            "Vulkan create_descriptor_pool failed after heap recovery"
                        );
                        return Err(VulkanError::Vk(e));
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Attempt to free descriptor-heap space after a pool creation/allocation
    /// fragmentation error. Returns `Ok(true)` if the caller should retry.
    fn recover_descriptor_heap(
        &mut self,
        device: &VulkanDevice,
        active_slot_idx: usize,
        update_after_bind: bool,
        exact_single: &mut bool,
    ) -> Result<bool, VulkanError> {
        // First retry with an exact 1-set pool so we minimize contiguous heap
        // reservation before stalling on the GPU queue.
        if update_after_bind && !*exact_single {
            *exact_single = true;
            return Ok(true);
        }
        // Destroy any pools left on idle (non-active, non-in-flight) slots.
        let dev = device.device();
        let mut freed_any = false;
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if idx == active_slot_idx || slot.in_use || slot.in_flight {
                continue;
            }
            for dp in slot.uab_descriptor_pools.drain(..) {
                // SAFETY: slot is idle and not referenced by any GPU work.
                unsafe { dev.destroy_descriptor_pool(dp, None) };
                freed_any = true;
            }
            slot.active_uab_pool = 0;
            slot.uab_reserved_descriptors = 0;
        }
        if freed_any {
            return Ok(true);
        }
        // Destroy any already-retired persistent pools or idle Set 4+ pools first.
        let before_ret = self.persistent_retired_pools.len();
        self.reclaim_retired_persistent_pools(device);
        if self.persistent_retired_pools.len() < before_ret {
            return Ok(true);
        }
        if update_after_bind
            && self.evict_persistent_extra_sets(device, 1, PERSISTENT_EXTRA_MAX_SETS, true)
        {
            return Ok(true);
        }
        // Reclaim completed in-flight slots, or wait for the oldest in-flight
        // slot to finish so its `reset_slot` destroys its UAB pools.
        let before = self.queued.len();
        self.reclaim(device, false)?;
        if self.queued.len() < before {
            return Ok(true);
        }
        if !self.queued.is_empty() {
            self.reclaim_tagged(device, true, 1)?;
            return Ok(true);
        }
        Ok(update_after_bind
            && self.evict_persistent_extra_sets(device, 1, PERSISTENT_EXTRA_MAX_SETS, false))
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
        let (evicted_keys, evicted_extra_keys) = match &resource {
            DeferredResource::ImageView(v) => {
                let raw = v.as_raw();
                (
                    self.persistent_ref_img_views.remove(&raw),
                    self.persistent_extra_ref_img_views.remove(&raw),
                )
            }
            DeferredResource::BufferView(v) => {
                let raw = v.as_raw();
                (
                    self.persistent_ref_buf_views.remove(&raw),
                    self.persistent_extra_ref_buf_views.remove(&raw),
                )
            }
            DeferredResource::Sampler(s) => {
                let raw = s.as_raw();
                (
                    self.persistent_ref_samplers.remove(&raw),
                    self.persistent_extra_ref_samplers.remove(&raw),
                )
            }
            DeferredResource::Buffer(b, _) | DeferredResource::ImportedBuffer(b, _) => {
                (self.persistent_ref_buffers.remove(&b.as_raw()), None)
            }
            _ => (None, None),
        };
        if let Some(keys) = evicted_keys {
            for key in keys {
                self.persistent_sets.remove(&key);
                self.persistent_sets_alt.remove(&key);
            }
        }
        if let Some(extra_keys) = evicted_extra_keys {
            let diag =
                *DESC_DIAG_ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some());
            for (layout, arr_id, ver) in extra_keys {
                let matches = self
                    .persistent_extra_sets
                    .get(&(layout, arr_id))
                    .is_some_and(|e| e.version == ver);
                if matches {
                    if let Some(entry) = self.persistent_extra_sets.remove(&(layout, arr_id)) {
                        if diag {
                            DESC_EXTRA_EVICT_HANDLE
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        self.retire_persistent_extra_entry(device, entry);
                    }
                }
            }
            if self.persistent_extra_sets.is_empty() {
                self.persistent_extra_ref_img_views.clear();
                self.persistent_extra_ref_buf_views.clear();
                self.persistent_extra_ref_samplers.clear();
            }
        }
        if self.destroyed {
            resource.destroy(device);
            return;
        }
        if let Some(idx) = self.active_slot {
            self.slots[idx].deferred.push(resource);
            self.slots[idx].deferred_byte_weight = self.slots[idx]
                .deferred_byte_weight
                .saturating_add(byte_weight);
            // Never auto-flush while a render pass is open: the caller is still
            // recording commands into the active command buffer.
            if self.active_render_pass.is_none()
                && self.slots[idx].deferred_byte_weight >= MIN_BYTE_WEIGHT_FOR_FLUSH
            {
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
        self.flush_with_semaphores(device, &[], &[], &[])
    }

    /// Submit the currently recording command buffer asynchronously with
    /// optional Vulkan wait/signal semaphores (used by pipelined swapchain
    /// presentation), returning its submission id.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if ending or submitting fails.
    pub fn flush_with_semaphores(
        &mut self,
        device: &VulkanDevice,
        wait_sems: &[vk::Semaphore],
        wait_stages: &[vk::PipelineStageFlags],
        signal_sems: &[vk::Semaphore],
    ) -> Result<Option<u64>, VulkanError> {
        if self.pending_clear.is_some() {
            self.flush_pending_clear(device);
        }
        let Some(idx) = self.active_slot else {
            self.reclaim(device, false)?;
            return Ok(None);
        };
        self.end_render_pass_reason(device, 9);
        self.flush_buffer_upload_barrier(device);
        self.flush_compute_post_barrier(device);

        let dev = device.device();
        let cmd = self.slots[idx].cmd;
        let fence = self.slots[idx].fence;
        let sub_id = self.slots[idx].submission_id;

        // Flush any non-coherent host staging chunks written for this submission.
        if let Some(chunk) = &self.active_staging {
            if let Some(alloc) = &chunk.allocation {
                device.flush_allocation(alloc, 0, chunk.offset as u64);
            }
        }
        for chunk in &self.in_flight_staging {
            if chunk.last_used_sub_id == sub_id {
                if let Some(alloc) = &chunk.allocation {
                    device.flush_allocation(alloc, 0, chunk.offset as u64);
                }
            }
        }

        if self.slots[idx].has_timestamp && self.ts_query_pool != vk::QueryPool::null() {
            let end_q = u32::try_from(idx * 2 + 1).unwrap_or(1);
            // SAFETY: `cmd` is recording outside any render pass; `end_q` was reset at CB begin.
            unsafe {
                dev.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    self.ts_query_pool,
                    end_q,
                );
            }
        }
        // SAFETY: `cmd` is recording and outside any render pass.
        unsafe { dev.end_command_buffer(cmd) }?;

        let cmds = [cmd];
        let timeline_sem = device.timeline_semaphore();
        let sparse_wait = device.take_pending_sparse_wait();
        let mut wait_sems_buf = [vk::Semaphore::null(); 4];
        let mut wait_stages_buf = [vk::PipelineStageFlags::empty(); 4];
        let mut wait_vals_buf = [0u64; 4];
        let mut sig_sems_buf = [vk::Semaphore::null(); 4];
        let mut sig_vals_buf = [0u64; 4];
        let mut n_wait = wait_sems.len();
        let can_attach_sparse = sparse_wait.is_some() && n_wait < wait_sems_buf.len();
        if n_wait <= wait_sems_buf.len() {
            wait_sems_buf[..n_wait].copy_from_slice(wait_sems);
            wait_stages_buf[..n_wait].copy_from_slice(wait_stages);
        }
        if can_attach_sparse {
            if let Some((s_sem, s_val)) = sparse_wait {
                wait_sems_buf[n_wait] = s_sem;
                wait_stages_buf[n_wait] = vk::PipelineStageFlags::ALL_COMMANDS;
                wait_vals_buf[n_wait] = s_val;
                n_wait += 1;
            }
        }
        let use_timeline = (timeline_sem != vk::Semaphore::null() || can_attach_sparse)
            && signal_sems.len() < sig_sems_buf.len()
            && n_wait <= wait_vals_buf.len();
        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default();
        let mut submit_info = vk::SubmitInfo::default().command_buffers(&cmds);
        if n_wait > 0 && n_wait <= wait_sems_buf.len() {
            submit_info = submit_info
                .wait_semaphores(&wait_sems_buf[..n_wait])
                .wait_dst_stage_mask(&wait_stages_buf[..n_wait]);
        } else if !wait_sems.is_empty() {
            submit_info = submit_info
                .wait_semaphores(wait_sems)
                .wait_dst_stage_mask(wait_stages);
        }
        if use_timeline {
            let mut n_sig = signal_sems.len();
            sig_sems_buf[..n_sig].copy_from_slice(signal_sems);
            if timeline_sem != vk::Semaphore::null() {
                sig_sems_buf[n_sig] = timeline_sem;
                sig_vals_buf[n_sig] = sub_id;
                n_sig += 1;
            }
            timeline_info = timeline_info
                .wait_semaphore_values(&wait_vals_buf[..n_wait])
                .signal_semaphore_values(&sig_vals_buf[..n_sig]);
            submit_info = submit_info
                .signal_semaphores(&sig_sems_buf[..n_sig])
                .push_next(&mut timeline_info);
        } else if !signal_sems.is_empty() {
            submit_info = submit_info.signal_semaphores(signal_sems);
        }
        let submit_t0 =
            ryujinx_common::performance_counter::perf_prof::enabled().then(std::time::Instant::now);
        // SAFETY: `cmd` is executable and `fence` is unsignaled.
        if let Err(err) = unsafe { dev.queue_submit(device.queue(), &[submit_info], fence) } {
            static LOG_COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if LOG_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 5 {
                tracing::warn!(?err, sub_id, "Vulkan queue_submit failed");
            }
            // `end_command_buffer(cmd)` already succeeded above, so detach the
            // ended slot to prevent cascading invalid-CB-state errors on any
            // follow-up calls.
            self.slots[idx].in_use = false;
            self.active_slot = None;
            return Err(err.into());
        }
        if let Some(t0) = submit_t0 {
            ryujinx_common::performance_counter::perf_prof::record_vk_submit(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }

        self.slots[idx].in_use = false;
        self.slots[idx].in_flight = true;
        self.active_slot = None;
        self.bound_graphics_pipeline = None;
        self.bound_graphics_layout = vk::PipelineLayout::null();
        self.bound_graphics_sets = [vk::DescriptorSet::null(); 8];
        self.last_vk_graphics_sets = [vk::DescriptorSet::null(); 8];
        self.bound_graphics_push0 = (vk::PipelineLayout::null(), 0, 0);
        self.bound_graphics_dyn = None;
        self.bound_graphics_dyn_key = None;
        self.bound_vertex_buffers.clear();
        self.bound_index_buffer = None;
        self.bound_compute_pipeline = None;
        self.bound_compute_layout = vk::PipelineLayout::null();
        self.bound_compute_sets = [vk::DescriptorSet::null(); 8];
        self.last_vk_compute_sets = [vk::DescriptorSet::null(); 8];
        self.bound_compute_push0 = (vk::PipelineLayout::null(), 0, 0);
        self.gpu_dirty_since_full_barrier = false;
        self.gpu_dirty_since_tex_barrier = false;
        self.queued.push_back(idx);
        self.current_submission_id += 1;
        device.set_current_submission_id_fast(self.current_submission_id);
        self.cb_generation += 1;

        self.reclaim(device, false)?;
        Ok(Some(sub_id))
    }

    /// Block until submission `sub_id` has retired on the GPU (no-op if already
    /// retired or `sub_id == 0`).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if waiting on a fence fails.
    pub fn wait_submission(
        &mut self,
        device: &VulkanDevice,
        sub_id: u64,
    ) -> Result<(), VulkanError> {
        if sub_id == 0 || self.retired_submission_id >= sub_id {
            return Ok(());
        }
        self.reclaim(device, false)?;
        while self.retired_submission_id < sub_id && !self.queued.is_empty() {
            self.reclaim_tagged(device, true, 2)?;
        }
        Ok(())
    }

    /// Flush the active command buffer if it owns `sub_id`, then block until
    /// `sub_id` has retired on the GPU.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if flushing or waiting on a fence fails.
    pub fn wait_or_flush_submission(
        &mut self,
        device: &VulkanDevice,
        sub_id: u64,
    ) -> Result<(), VulkanError> {
        if sub_id == 0 || self.retired_submission_id >= sub_id {
            return Ok(());
        }
        if self.active_slot.is_some() && sub_id >= self.current_submission_id {
            let _ = self.flush(device)?;
        }
        self.wait_submission(device, sub_id)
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
            self.reclaim_tagged(device, true, 3)?;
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
        self.prune_retired_syncs();
    }

    /// Prune guest sync points whose backing submission has already completed,
    /// advancing `highest_retired_sync` to the latest confirmed guest sync id.
    fn prune_retired_syncs(&mut self) {
        prune_retired_syncs_map(
            &mut self.syncs,
            self.retired_submission_id,
            &mut self.highest_retired_sync,
        );
    }

    /// Resolve guest sync `id` to a submitted GPU `sub_id` (flushing the active
    /// command buffer if needed) so the caller can wait on the timeline semaphore
    /// outside the `CommandRecorder` lock. Returns `None` if already retired.
    pub fn prepare_wait_sync(&mut self, device: &VulkanDevice, id: u64) -> Option<u64> {
        let target_sub = self.syncs.get(&id).copied()?;
        if target_sub <= self.retired_submission_id
            || target_sub <= device.retired_submission_id_fast()
        {
            self.prune_retired_syncs();
            return None;
        }
        if self.active_slot.is_some() && target_sub >= self.current_submission_id {
            let _ = self.flush(device);
        }
        (target_sub < self.current_submission_id).then_some(target_sub)
    }

    /// Wait until all commands prior to guest sync `id` have completed on the GPU
    /// (`Renderer::wait_sync`).
    ///
    /// Keeps `id` registered until its submission actually retires (instead of
    /// removing it on the first wait) so multiple buffers sharing the same
    /// guest sync point all wait for GPU completion.
    pub fn wait_sync(&mut self, device: &VulkanDevice, id: u64) {
        let Some(target_sub) = self.syncs.get(&id).copied() else {
            return;
        };
        if target_sub <= self.retired_submission_id {
            self.prune_retired_syncs();
            return;
        }
        if self.active_slot.is_some() && target_sub >= self.current_submission_id {
            let _ = self.flush(device);
        }
        let _ = self.reclaim(device, false);
        while target_sub > self.retired_submission_id && !self.queued.is_empty() {
            if self.reclaim_tagged(device, true, 4).is_err() {
                break;
            }
        }
        self.prune_retired_syncs();
    }

    /// Latest guest sync id that is guaranteed completed (or 0).
    #[must_use]
    pub const fn current_sync(&self) -> u64 {
        self.highest_retired_sync
    }

    /// Sub-allocate `byte_len` bytes (aligned to `align.max(256)`) from the
    /// persistently-mapped staging ring for the active recording submission.
    ///
    /// Caller MUST have already called [`Self::ensure_recording`] so
    /// `self.current_submission_id` matches the active command buffer.
    /// Returns `Ok(None)` when `byte_len` exceeds `STAGING_MAX_SUBALLOC`,
    /// letting the caller fall back to a dedicated one-shot staging buffer.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if allocating a fresh staging chunk fails.
    pub fn alloc_staging(
        &mut self,
        device: &VulkanDevice,
        byte_len: usize,
        align: usize,
    ) -> Result<Option<(vk::Buffer, u64, *mut u8)>, VulkanError> {
        if byte_len == 0 || byte_len > STAGING_MAX_SUBALLOC {
            return Ok(None);
        }
        let align = align.max(256).next_power_of_two();
        let align_mask = align - 1;
        let sub_id = self.current_submission_id;

        if let Some(chunk) = self.active_staging.as_mut() {
            let aligned_off = (chunk.offset + align_mask) & !align_mask;
            if aligned_off.saturating_add(byte_len) <= chunk.capacity {
                chunk.offset = aligned_off + byte_len;
                chunk.last_used_sub_id = sub_id;
                // SAFETY: `aligned_off + byte_len <= chunk.capacity`.
                let ptr = unsafe { chunk.mapped_ptr.add(aligned_off) };
                return Ok(Some((chunk.buffer, aligned_off as u64, ptr)));
            }
        }

        // Current chunk is full: move it to in-flight and reclaim retired chunks.
        if let Some(old) = self.active_staging.take() {
            self.in_flight_staging.push_back(old);
        }
        self.reclaim_staging_chunks(device);
        if self.free_staging.is_empty() && !self.in_flight_staging.is_empty() {
            let _ = self.reclaim_nonblocking(device);
            self.reclaim_staging_chunks(device);
        }

        let mut chunk = if let Some(mut recycled) = self.free_staging.pop() {
            recycled.offset = 0;
            recycled
        } else {
            StagingChunk::new(device, STAGING_CHUNK_SIZE)?
        };
        chunk.offset = byte_len;
        chunk.last_used_sub_id = sub_id;
        let res = (chunk.buffer, 0u64, chunk.mapped_ptr);
        self.active_staging = Some(chunk);
        Ok(Some(res))
    }

    /// Move any in-flight staging chunks whose referencing submission has
    /// retired into `free_staging`, destroying excess chunks beyond the cap.
    fn reclaim_staging_chunks(&mut self, device: &VulkanDevice) {
        let retired = self.retired_submission_id;
        while let Some(front) = self.in_flight_staging.front() {
            if front.last_used_sub_id <= retired {
                let chunk = self.in_flight_staging.pop_front().expect("checked");
                if self.free_staging.len() < STAGING_MAX_RETAINED_CHUNKS {
                    self.free_staging.push(chunk);
                } else {
                    chunk.destroy(device);
                }
            } else {
                break;
            }
        }
    }

    /// Destroy all idle cached staging chunks to relieve host/VRAM pressure.
    pub fn release_free_staging(&mut self, device: &VulkanDevice) {
        for chunk in self.free_staging.drain(..) {
            chunk.destroy(device);
        }
    }

    /// Drain all GPU work and destroy all command pool, fence, descriptor pool,
    /// and deferred resources. Must run before `vkDestroyDevice`.
    pub fn destroy(&mut self, device: &VulkanDevice) {
        if self.destroyed {
            return;
        }
        let _ = self.flush_and_wait(device);
        self.destroyed = true;
        if let Some(chunk) = self.active_staging.take() {
            chunk.destroy(device);
        }
        while let Some(chunk) = self.in_flight_staging.pop_front() {
            chunk.destroy(device);
        }
        for chunk in self.free_staging.drain(..) {
            chunk.destroy(device);
        }
        let dev = device.device();
        self.persistent_sets.clear();
        self.persistent_sets_alt.clear();
        self.persistent_ref_img_views.clear();
        self.persistent_ref_buf_views.clear();
        self.persistent_ref_samplers.clear();
        self.persistent_ref_buffers.clear();
        self.persistent_allocated_count = 0;
        for (_, entry) in self.persistent_extra_sets.drain() {
            // SAFETY: all GPU work completed via `flush_and_wait`.
            unsafe { dev.destroy_descriptor_pool(entry.pool, None) };
        }
        self.persistent_extra_ref_img_views.clear();
        self.persistent_extra_ref_buf_views.clear();
        self.persistent_extra_ref_samplers.clear();
        self.persistent_extra_uab_reserved = 0;
        for dp in self.persistent_pools.drain(..) {
            // SAFETY: all GPU work completed via `flush_and_wait`.
            unsafe { dev.destroy_descriptor_pool(dp, None) };
        }
        for (_, dp, _) in self.persistent_retired_pools.drain(..) {
            // SAFETY: all GPU work completed via `flush_and_wait`.
            unsafe { dev.destroy_descriptor_pool(dp, None) };
        }
        self.persistent_retired_uab_reserved = 0;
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
        if self.ts_query_pool != vk::QueryPool::null() {
            // SAFETY: all command buffers idle; query pool destroyed once.
            unsafe { dev.destroy_query_pool(self.ts_query_pool, None) };
            self.ts_query_pool = vk::QueryPool::null();
        }
        // SAFETY: all command buffers idle; pool destroyed once.
        unsafe { dev.destroy_command_pool(self.pool, None) };
    }
}

/// Compute `(max_sets, pool_sizes)` for a chunked or `UPDATE_AFTER_BIND`
/// `VkDescriptorPool`, guaranteeing every `(DescriptorType, count)` in
/// `required_counts` fits while avoiding excessive descriptor reservations on
/// drivers with a finite device-global `UPDATE_AFTER_BIND` descriptor heap.
fn compute_descriptor_pool_sizes(
    min_descriptors: u32,
    update_after_bind: bool,
    required_counts: &[(vk::DescriptorType, u32)],
    exact_single: bool,
) -> (u32, Vec<vk::DescriptorPoolSize>) {
    if update_after_bind {
        if !required_counts.is_empty() {
            let total_required: u32 = required_counts
                .iter()
                .map(|&(_, c)| c.max(1))
                .fold(0u32, u32::saturating_add);
            let max_single = required_counts
                .iter()
                .map(|&(_, c)| c.max(1))
                .max()
                .unwrap_or(1)
                .max(min_descriptors);
            let max_sets = if exact_single || total_required >= 16_384 || max_single >= 16_384 {
                1
            } else if total_required >= 4_096 {
                2
            } else if total_required >= 1_024 {
                4
            } else if total_required >= 256 {
                8
            } else {
                16
            };
            let pool_sizes = required_counts
                .iter()
                .map(|&(ty, count)| vk::DescriptorPoolSize {
                    ty,
                    descriptor_count: count.max(1).saturating_mul(max_sets),
                })
                .collect();
            return (max_sets, pool_sizes);
        }
        let max_sets = if exact_single { 1 } else { 8 };
        let floor = min_descriptors.max(1).saturating_mul(max_sets).max(64);
        let pool_sizes = vec![
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: floor,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: floor,
            },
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
        return (max_sets, pool_sizes);
    }

    let floor = min_descriptors.saturating_mul(2).max(1);
    let mut pool_sizes = vec![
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
    for &(ty, count) in required_counts {
        let needed = count.max(1).saturating_mul(2);
        if let Some(entry) = pool_sizes.iter_mut().find(|p| p.ty == ty) {
            entry.descriptor_count = entry.descriptor_count.max(needed);
        } else {
            pool_sizes.push(vk::DescriptorPoolSize {
                ty,
                descriptor_count: needed,
            });
        }
    }
    (POOL_MAX_SETS, pool_sizes)
}

/// Create a chunked or `UPDATE_AFTER_BIND` `VkDescriptorPool` sized to fit
/// `required_counts`, returning `(pool, total_reserved_descriptors)`.
fn create_descriptor_pool(
    device: &ash::Device,
    min_descriptors: u32,
    update_after_bind: bool,
    required_counts: &[(vk::DescriptorType, u32)],
    exact_single: bool,
) -> Result<(vk::DescriptorPool, u64), VulkanError> {
    let (max_sets, pool_sizes) = compute_descriptor_pool_sizes(
        min_descriptors,
        update_after_bind,
        required_counts,
        exact_single,
    );
    let reserved: u64 = pool_sizes
        .iter()
        .map(|ps| u64::from(ps.descriptor_count))
        .fold(0u64, u64::saturating_add);
    let flags = if update_after_bind {
        vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND
    } else {
        vk::DescriptorPoolCreateFlags::empty()
    };
    let info = vk::DescriptorPoolCreateInfo::default()
        .flags(flags)
        .max_sets(max_sets)
        .pool_sizes(&pool_sizes);
    // SAFETY: valid create info; pool destroyed in `reset_slot` or `CommandRecorder::destroy`.
    Ok((
        unsafe { device.create_descriptor_pool(&info, None) }?,
        reserved,
    ))
}

/// Pure helper for [`CommandRecorder::prune_retired_syncs`]: removes all guest
/// sync points whose backing submission `<= retired_submission_id` and advances
/// `*highest_retired_sync` to the highest confirmed guest sync id.
fn prune_retired_syncs_map(
    syncs: &mut HashMap<u64, u64>,
    retired_submission_id: u64,
    highest_retired_sync: &mut u64,
) {
    let mut highest = *highest_retired_sync;
    syncs.retain(|&sync_id, &mut sub_id| {
        if sub_id <= retired_submission_id {
            if sync_id > highest {
                highest = sync_id;
            }
            false
        } else {
            true
        }
    });
    *highest_retired_sync = highest;
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use ash::vk;

    use super::{compute_descriptor_pool_sizes, prune_retired_syncs_map};

    #[test]
    fn uab_pool_sizes_fit_multi_binding_sums_and_buffer_types() {
        let req = [
            (vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 3072),
            (vk::DescriptorType::UNIFORM_BUFFER, 4),
        ];
        let (max_sets, sizes) = compute_descriptor_pool_sizes(1024, true, &req, false);
        assert!(max_sets >= 1);
        let cis = sizes
            .iter()
            .find(|s| s.ty == vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .expect("COMBINED_IMAGE_SAMPLER present");
        assert!(cis.descriptor_count >= 3072);
        let ubo = sizes
            .iter()
            .find(|s| s.ty == vk::DescriptorType::UNIFORM_BUFFER)
            .expect("UNIFORM_BUFFER present");
        assert!(ubo.descriptor_count >= 4);
    }

    #[test]
    fn uab_exact_single_fallback_minimizes_heap_footprint() {
        let req = [(vk::DescriptorType::SAMPLED_IMAGE, 512)];
        let (max_sets, sizes) = compute_descriptor_pool_sizes(512, true, &req, true);
        assert_eq!(max_sets, 1);
        assert_eq!(sizes.len(), 1);
        assert_eq!(sizes[0].descriptor_count, 512);
    }

    #[test]
    fn regular_pool_sizes_grow_for_large_required_counts() {
        let req = [(vk::DescriptorType::STORAGE_IMAGE, 4096)];
        let (_max_sets, sizes) = compute_descriptor_pool_sizes(512, false, &req, false);
        let si = sizes
            .iter()
            .find(|s| s.ty == vk::DescriptorType::STORAGE_IMAGE)
            .expect("STORAGE_IMAGE present");
        assert!(si.descriptor_count >= 8192);
    }

    #[test]
    fn prune_retired_syncs_tracks_guest_sync_id_and_retains_in_flight_entries() {
        let mut syncs = HashMap::new();
        // Guest sync IDs are independent of command-buffer submission IDs.
        syncs.insert(100, 3);
        syncs.insert(101, 5);
        syncs.insert(102, 5);
        let mut highest = 0;

        // Before submission 3 retires, all entries remain present for multiple waiters.
        prune_retired_syncs_map(&mut syncs, 2, &mut highest);
        assert_eq!(highest, 0);
        assert_eq!(syncs.len(), 3);

        // Submission 3 retires -> guest sync 100 retires; 101 & 102 remain live.
        prune_retired_syncs_map(&mut syncs, 3, &mut highest);
        assert_eq!(highest, 100);
        assert!(!syncs.contains_key(&100));
        assert_eq!(syncs.get(&101), Some(&5));
        assert_eq!(syncs.get(&102), Some(&5));

        // Submission 5 retires -> guest sync advances to 102 (not submission id 5).
        prune_retired_syncs_map(&mut syncs, 5, &mut highest);
        assert_eq!(highest, 102);
        assert!(syncs.is_empty());
    }
}
